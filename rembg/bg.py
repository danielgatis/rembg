import io
import sys
import threading
from enum import Enum
from typing import Any, cast

import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    print("No onnxruntime backend found.")
    print("Please install rembg with CPU or GPU support:")
    print()
    print('    pip install "rembg[cpu]"  # for CPU')
    print('    pip install "rembg[gpu]"  # for NVIDIA/CUDA GPU')
    print()
    print(
        "For more information, see: https://github.com/danielgatis/rembg#installation"
    )
    sys.exit(1)

from PIL import Image, ImageOps, UnidentifiedImageError
from PIL.Image import Image as PILImage
from scipy.ndimage import binary_erosion, gaussian_filter, grey_opening

from .image_formats import (
    HEIF_MISSING_MESSAGE,
    is_heif_bytes,
    register_heif_support,
)
from .matting import vitmatte_alpha
from .session_factory import new_session
from .sessions import sessions, sessions_names_downloadable
from .sessions.base import BaseSession

register_heif_support()

ort.set_default_logger_severity(3)

# 3x3 cross, the same footprint as skimage.morphology.disk(1).
kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)

# numba aborts the process when two threads run its parallel code at once and
# neither TBB nor OpenMP is available, as is common on macOS.
_foreground_lock = threading.Lock()


class ReturnType(Enum):
    BYTES = 0
    PILLOW = 1
    NDARRAY = 2


def _keep_input_transparency(cutout: PILImage, img: PILImage) -> PILImage:
    """Scale the alpha of an RGBA cutout by the transparency of the input."""
    if img.has_transparency_data:
        # Pillow has no direct "La" to "RGBA" conversion.
        if img.mode == "La":
            img = img.convert("LA")
        alpha = naive_cutout(img, cutout.getchannel("A")).getchannel("A")
        cutout.putalpha(alpha)
    return cutout


def _estimate_foreground(img: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Return the 8-bit RGBA array of `img` with the background color unmixed."""
    import pymatting  # Slow to import, see alpha_matting_cutout.

    with _foreground_lock:
        foreground = pymatting.estimate_foreground_ml(img, alpha)
    cutout = pymatting.stack_images(foreground, alpha)
    # Round: the estimate is float32, so a color that has not changed can come
    # back just below its value, and astype() alone would make it one darker.
    pixels: np.ndarray = np.clip(np.rint(cutout * 255), 0, 255).astype(np.uint8)
    return pixels


def alpha_matting_cutout(
    img: PILImage,
    mask: PILImage,
    foreground_threshold: int,
    background_threshold: int,
    erode_structure_size: int,
) -> PILImage:
    """
    Perform alpha matting on an image using a given mask and threshold values.

    This function takes a PIL image `img` and a PIL image `mask` as input, along with
    the `foreground_threshold` and `background_threshold` values used to determine
    foreground and background pixels. The `erode_structure_size` parameter specifies
    the size of the erosion structure to be applied to the mask.

    The function returns a PIL image representing the cutout of the foreground object
    from the original image.
    """
    # Imported on first use: without a numba cache for this CPU, importing
    # pymatting compiles all of its functions, which takes tens of seconds.
    # Import the whole package: threads that start with different submodules
    # can deadlock.
    import pymatting

    # PyMatting expects three color channels. Pillow needs an intermediate
    # unpremultiplied mode to convert "La" to RGB.
    rgb = img.convert("LA") if img.mode == "La" else img
    if rgb.mode != "RGB":
        rgb = rgb.convert("RGB")

    img_array = np.asarray(rgb)
    mask_array = np.asarray(mask)

    is_foreground = mask_array > foreground_threshold
    is_background = mask_array < background_threshold

    structure = None
    if erode_structure_size > 0:
        structure = np.ones(
            (erode_structure_size, erode_structure_size), dtype=np.uint8
        )

    if erode_structure_size != 0:
        is_foreground = binary_erosion(is_foreground, structure=structure)
        is_background = binary_erosion(
            is_background, structure=structure, border_value=1
        )

    trimap = np.full(mask_array.shape, dtype=np.uint8, fill_value=128)
    trimap[is_foreground] = 255
    trimap[is_background] = 0

    img_normalized = img_array / 255.0
    trimap_normalized = trimap / 255.0

    if erode_structure_size == 0 and not np.any(trimap == 128):
        alpha = trimap_normalized
    else:
        alpha = pymatting.estimate_alpha_cf(img_normalized, trimap_normalized)
    cutout = _estimate_foreground(img_normalized, alpha)

    return _keep_input_transparency(Image.fromarray(cutout), img)


def naive_cutout(img: PILImage, mask: PILImage) -> PILImage:
    """
    Perform a simple cutout operation on an image using a mask.

    This function takes a PIL image `img` and a PIL image `mask` as input.
    It uses the mask to create a new image where the pixels from `img` are
    cut out based on the mask. Partially transparent pixels keep their original
    color, fully transparent ones are set to 0.

    The function returns a PIL image representing the cutout of the original
    image using the mask.
    """
    empty = Image.new("RGBA", (img.size), 0)
    # The alpha of this composite is right, including for transparent inputs, but
    # its colors are blended with the black of the empty image. Take the colors
    # from a second composite with a binary mask, which copies them unchanged.
    alpha = Image.composite(img, empty, mask).getchannel("A")
    cutout = Image.composite(img, empty, alpha.point([0] + [255] * 255))
    cutout.putalpha(alpha)
    return cutout


def decontaminate_cutout(img: PILImage, mask: PILImage) -> PILImage:
    """
    Estimate the true foreground color and apply the mask as alpha.

    Unlike naive_cutout, this recovers the unblended foreground color for
    semi-transparent pixels. A pixel on a soft edge was captured as a mix of
    the foreground and the background behind it, so simply making it
    transparent leaves the background color behind as fringing, which is most
    visible around fine details such as hair.

    Args:
        img (PILImage): The image to be modified.
        mask (PILImage): The mask to be applied as alpha.

    Returns:
        PILImage: The cutout with the background color fringing removed.
    """
    rgb = img if img.mode == "RGB" else img.convert("RGB")

    img_normalized = np.asarray(rgb) / 255.0
    alpha = np.asarray(mask.convert("L")) / 255.0

    cutout = _estimate_foreground(img_normalized, alpha)

    return _keep_input_transparency(Image.fromarray(cutout), img)


def putalpha_cutout(img: PILImage, mask: PILImage) -> PILImage:
    """
    Apply the specified mask to the image as an alpha cutout.

    Args:
        img (PILImage): The image to be modified.
        mask (PILImage): The mask to be applied.

    Returns:
        PILImage: A copy of the image with the alpha cutout applied.
    """
    # Work on a copy: remove() calls this once per mask on the same image, and
    # putalpha() modifies the image in place. Convert to RGBA like the other
    # cutouts: on an "L" or "P" image putalpha() gives "LA" or "PA", which
    # alpha_composite() rejects (and PNG cannot store "PA"). Pillow has no
    # direct "La" to "RGBA" conversion, so "La" goes through "LA".
    if img.mode == "La":
        img = img.convert("LA")
    cutout = img.convert("RGBA")
    cutout.putalpha(mask)
    return _keep_input_transparency(cutout, img)


def get_concat_v_multi(imgs: list[PILImage]) -> PILImage:
    """
    Concatenate multiple images vertically.

    Args:
        imgs (List[PILImage]): The list of images to be concatenated.

    Returns:
        PILImage: The concatenated image.
    """
    if len(imgs) == 1:
        return imgs[0]

    # Allocate the final canvas once instead of copying earlier masks again
    # each time another cutout is appended.
    dst = Image.new("RGBA", (imgs[0].width, sum(img.height for img in imgs)))
    top = 0
    for img in imgs:
        dst.paste(img, (0, top))
        top += img.height
    return dst


def get_concat_v(img1: PILImage, img2: PILImage) -> PILImage:
    """
    Concatenate two images vertically.

    Args:
        img1 (PILImage): The first image.
        img2 (PILImage): The second image to be concatenated below the first image.

    Returns:
        PILImage: The concatenated image.
    """
    return get_concat_v_multi([img1, img2])


def post_process(mask: np.ndarray) -> np.ndarray:
    """
    Post Process the mask for a smooth boundary by applying Morphological Operations
    Research based on paper:
        https://www.sciencedirect.com/science/article/pii/S2352914821000757
    args:
        mask: Binary Numpy Mask
    """
    mask = grey_opening(mask, footprint=kernel)
    mask = gaussian_filter(mask.astype(np.float64), sigma=2)
    mask = np.where(mask < 127, 0, 255).astype(np.uint8)
    return mask


def apply_background_color(img: PILImage, color: tuple[int, int, int, int]) -> PILImage:
    """
    Apply the specified background color to the image.

    Args:
        img (PILImage): The image to be modified.
        color (Tuple[int, int, int, int]): The RGBA color to be applied.

    Returns:
        PILImage: The modified image with the background color applied.
    """
    background = Image.new("RGBA", img.size, tuple(color))
    colored_image = Image.alpha_composite(background, img)

    return colored_image


def fix_image_orientation(img: PILImage) -> PILImage:
    """
    Fix the orientation of the image based on its EXIF data.

    Args:
        img (PILImage): The image to be fixed.

    Returns:
        PILImage: The fixed image.
    """
    return ImageOps.exif_transpose(img)


def download_models(models: tuple[str, ...]) -> None:
    """
    Download models for image processing.
    """
    if not models:
        print("No models specified, downloading all models")

    failed = False
    for model in models or sessions_names_downloadable:
        session = sessions.get(model)
        if session is None:
            print(f"Error: no model found: {model}")
            sys.exit(1)
        elif not session.is_local():
            print(f"Skipping {model}: remote backend, nothing to download")
        else:
            print(f"Downloading model: {model}")
            try:
                session.download_models()
            except Exception as e:
                print(f"Error downloading model: {e}")
                failed = True

    # Downloading all models is best effort. Some require a custom model path
    # or optional dependencies, but an explicitly requested model must succeed.
    if models and failed:
        sys.exit(1)


def remove(
    data: bytes | PILImage | np.ndarray,
    alpha_matting: bool = False,
    alpha_matting_foreground_threshold: int = 240,
    alpha_matting_background_threshold: int = 10,
    alpha_matting_erode_size: int = 10,
    session: BaseSession | None = None,
    only_mask: bool = False,
    post_process_mask: bool = False,
    decontaminate: bool = False,
    vitmatte: bool = False,
    vitmatte_model: str | None = None,
    bgcolor: tuple[int, int, int, int] | None = None,
    force_return_bytes: bool = False,
    *args: Any | None,
    **kwargs: Any | None,
) -> bytes | PILImage | np.ndarray:
    """
    Remove the background from an input image.

    This function takes in various parameters and returns a modified version of the
    input image with the background removed. The function can handle input data in the
    form of bytes, a PIL image, or a numpy array. The function first checks the type of
    the input data and converts it to a PIL image if necessary. It then fixes the
    orientation of the image and proceeds to perform background removal using the
    'bria-rmbg' model. The result is a list of binary masks representing the foreground
    objects in the image. These masks are post-processed and combined to create a final
    cutout image. If a background color is provided, it is applied to the cutout image.
    The function returns the resulting cutout image in the format specified by the input
    'return_type' parameter or as python bytes if force_return_bytes is true.

    Parameters:
        data (Union[bytes, PILImage, np.ndarray]): The input image data.
        alpha_matting (bool, optional): Flag indicating whether to use alpha matting.
            Defaults to False.
        alpha_matting_foreground_threshold (int, optional): Foreground threshold for
            alpha matting. Defaults to 240.
        alpha_matting_background_threshold (int, optional): Background threshold for
            alpha matting. Defaults to 10.
        alpha_matting_erode_size (int, optional): Erosion size for alpha matting and
            ViTMatte. Set to 0 to skip erosion. Defaults to 10.
        session (Optional[BaseSession], optional): A session object for the 'bria-rmbg'
            model. Defaults to None.
        only_mask (bool, optional): Flag indicating whether to return only the binary
            masks. Defaults to False.
        post_process_mask (bool, optional): Flag indicating whether to post-process the
            masks. Defaults to False.
        decontaminate (bool, optional): Flag indicating whether to remove the background
            color fringing left on soft edges. Ignored when alpha_matting is on.
            Defaults to False.
        vitmatte (bool, optional): Flag indicating whether to refine the mask with
            ViTMatte, which recovers more soft edge detail than alpha matting. Takes
            precedence over alpha_matting. Defaults to False.
        vitmatte_model (Optional[str], optional): Which ViTMatte checkpoint to use:
            small-distinctions-646 (default), small-composition-1k,
            base-distinctions-646, or base-composition-1k. Defaults to None.
        bgcolor (Optional[Tuple[int, int, int, int]], optional): Background color for
            the cutout image. Defaults to None.
        force_return_bytes (bool, optional): Flag indicating whether to return the
            cutout image as bytes. Defaults to False.
        *args (Optional[Any]): Additional positional arguments.
        **kwargs (Optional[Any]): Additional keyword arguments.

    Returns:
        Union[bytes, PILImage, np.ndarray]: The cutout image with the background
        removed.
    """
    # With force_return_bytes, a 1D array may be an encoded buffer from imencode.
    if isinstance(data, PILImage):
        return_type = ReturnType.PILLOW
        img = data
    elif isinstance(data, np.ndarray) and not (force_return_bytes and data.ndim == 1):
        return_type = ReturnType.NDARRAY
        img = Image.fromarray(data)
    elif isinstance(data, bytes) or force_return_bytes:
        return_type = ReturnType.BYTES
        raw_bytes = cast(bytes, data)
        try:
            img = Image.open(io.BytesIO(raw_bytes))
        except UnidentifiedImageError as exc:
            if not register_heif_support() and is_heif_bytes(raw_bytes):
                raise UnidentifiedImageError(HEIF_MISSING_MESSAGE) from exc
            raise
    else:
        raise ValueError(
            f"Input type {type(data)} is not supported. Try using "
            "force_return_bytes=True to force python bytes output"
        )

    if force_return_bytes:
        return_type = ReturnType.BYTES

    putalpha = kwargs.pop("putalpha", False)

    # Read before the orientation fix, which may return a copy without it.
    source_format = img.format

    # Fix image orientation
    img = fix_image_orientation(img)

    # Pillow converts 16 bit grayscale to 8 bit by clipping, not scaling, so
    # anything above 255 of 65535 would turn white. Give the session and the
    # cutouts the high byte instead, and keep the original for the no-mask case.
    # A PGM with a maxval above 255 opens as mode "I" rather than "I;16", but
    # Pillow scales it to the same 0 to 65535 range. Other "I" images have no
    # known range, so they are left as they are.
    original = img
    if img.mode in ("I;16", "I;16L", "I;16B", "I;16N") or (
        img.mode == "I" and source_format == "PPM"
    ):
        img = Image.fromarray((np.asarray(img) >> 8).astype(np.uint8))
        # Match the PNG tRNS value at full precision because distinct gray
        # levels can share the same high byte.
        transparent = original.info.get("transparency")
        if transparent is not None:
            img.putalpha(Image.fromarray(np.asarray(original) != transparent))
    elif img.mode == "La":
        # Pillow cannot convert premultiplied grayscale directly to the RGB
        # input used by the session or the RGBA output used by the cutout.
        img = img.convert("LA")

    if session is None:
        session = new_session("bria-rmbg", *args, **kwargs)

    masks = session.predict(img, *args, **kwargs)
    cutouts = []

    for mask in masks:
        if post_process_mask:
            mask = Image.fromarray(post_process(np.array(mask)))

        if only_mask:
            cutout = mask

        elif vitmatte:
            # ViTMatte predicts coverage but not colour, so the refined alpha
            # still goes through the same foreground estimation `-dc` uses.
            # Without it the recovered strands keep the old background colour.
            refined = vitmatte_alpha(
                img,
                mask,
                variant=vitmatte_model,
                foreground_threshold=alpha_matting_foreground_threshold,
                background_threshold=alpha_matting_background_threshold,
                erode_size=alpha_matting_erode_size,
            )

            if putalpha:
                cutout = putalpha_cutout(img, refined)
            else:
                cutout = decontaminate_cutout(img, refined)

        elif alpha_matting:
            try:
                cutout = alpha_matting_cutout(
                    img,
                    mask,
                    alpha_matting_foreground_threshold,
                    alpha_matting_background_threshold,
                    alpha_matting_erode_size,
                )
            except ValueError:
                # Alpha matting already unmixes the foreground color, so fall
                # back to the decontaminated cutout to keep the edges usable.
                if putalpha:
                    cutout = putalpha_cutout(img, mask)
                else:
                    cutout = decontaminate_cutout(img, mask)
        else:
            if putalpha:
                cutout = putalpha_cutout(img, mask)
            elif decontaminate:
                cutout = decontaminate_cutout(img, mask)
            else:
                cutout = naive_cutout(img, mask)

        cutouts.append(cutout)

    cutout = original
    if len(cutouts) > 0:
        cutout = get_concat_v_multi(cutouts)

    # The command line passes transparent black when no background is given. On a
    # putalpha cutout that would erase the colors it keeps under the mask.
    keep_colors = putalpha and bgcolor is not None and not any(bgcolor)
    if bgcolor is not None and not only_mask and not keep_colors:
        cutout = apply_background_color(cutout, bgcolor)

    # Keep the color profile: without it, viewers read the pixels of a Display P3
    # or Adobe RGB photo as sRGB and show the wrong colors. A gray or CMYK profile
    # does not describe the RGBA cutout, and a mask has no color.
    icc_profile = original.info.get("icc_profile")
    if icc_profile and not only_mask and original.mode in ("RGB", "RGBA", "P"):
        cutout.info["icc_profile"] = icc_profile

    if return_type == ReturnType.PILLOW:
        return cutout

    if return_type == ReturnType.NDARRAY:
        return np.asarray(cutout)

    bio = io.BytesIO()
    cutout.save(bio, "PNG")
    bio.seek(0)

    return bio.read()
