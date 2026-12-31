import io
import json
import os
import sys
from typing import Any, cast

import click
import PIL

from ..bg import remove
from ..session_factory import new_session
from ..sessions import sessions_names


@click.command(
    name="b",
    help="for a byte stream as input",
)
@click.option(
    "-m",
    "--model",
    default="bria-rmbg",
    type=click.Choice(sessions_names),
    show_default=True,
    show_choices=True,
    help="model name",
)
@click.option(
    "-a",
    "--alpha-matting",
    is_flag=True,
    show_default=True,
    help="use alpha matting",
)
@click.option(
    "-af",
    "--alpha-matting-foreground-threshold",
    default=240,
    type=int,
    show_default=True,
    help="trimap fg threshold",
)
@click.option(
    "-ab",
    "--alpha-matting-background-threshold",
    default=10,
    type=int,
    show_default=True,
    help="trimap bg threshold",
)
@click.option(
    "-ae",
    "--alpha-matting-erode-size",
    default=10,
    type=int,
    show_default=True,
    help="erode size",
)
@click.option(
    "-om",
    "--only-mask",
    is_flag=True,
    show_default=True,
    help="output only the mask",
)
@click.option(
    "-ppm",
    "--post-process-mask",
    is_flag=True,
    show_default=True,
    help="post process the mask",
)
@click.option(
    "-vm",
    "--vitmatte",
    is_flag=True,
    show_default=True,
    help="refine the edges with ViTMatte, recovering more fine detail than -a",
)
@click.option(
    "-bgc",
    "--bgcolor",
    default=(0, 0, 0, 0),
    type=(int, int, int, int),
    nargs=4,
    help="Background color (R G B A) to replace the removed background with",
)
@click.option("-x", "--extras", type=str)
@click.option(
    "-o",
    "--output_specifier",
    type=str,
    help="printf-style specifier for output filenames (e.g. 'output-%d.png'))",
)
@click.argument(
    "image_width",
    type=int,
)
@click.argument(
    "image_height",
    type=int,
)
def b_command(
    model: str,
    extras: str,
    image_width: int,
    image_height: int,
    output_specifier: str,
    **kwargs: Any,
) -> None:
    """
    Command-line interface for processing images by removing the background using a
    specified model and generating a mask.

    This CLI command takes several options and arguments to configure the background
    removal process and save the processed images.

    Parameters:
        model (str): The name of the model to use for background removal.
        extras (str): Additional options in JSON format that can be passed to customize
            the background removal process.
        image_width (int): The width of the input images in pixels.
        image_height (int): The height of the input images in pixels.
        output_specifier (str): A printf-style specifier for the output filenames. If
            specified, the processed images will be saved to the specified output
            directory with filenames generated using the specifier.
        **kwargs: Additional keyword arguments that can be used to customize the
            background removal process.

    Returns:
        None
    """
    if extras:
        try:
            kwargs.update(json.loads(extras))
        except Exception as e:
            raise click.BadParameter("extras must be a valid JSON string") from e

    if image_width < 1 or image_height < 1:
        raise click.BadParameter("image_width and image_height must be at least 1")

    if output_specifier:
        try:
            output_specifier % 0
        except (TypeError, ValueError) as e:
            raise click.BadParameter(
                "output_specifier must contain exactly one printf-style "
                "placeholder for the image index (e.g. 'output-%d.png'); "
                "escape literal percent signs as '%%'"
            ) from e

    session = new_session(model, **kwargs)
    bytes_per_img = image_width * image_height * 3

    if output_specifier:
        output_dir = os.path.dirname(
            os.path.abspath(os.path.expanduser(output_specifier))
        )

        if not os.path.isdir(output_dir):
            os.makedirs(output_dir, exist_ok=True)

    def img_to_byte_array(img: PIL.Image.Image) -> bytes:
        buff = io.BytesIO()
        img.save(buff, format="PNG")
        return buff.getvalue()

    # Plain blocking reads: asyncio's connect_read_pipe() fails on the stdin
    # handle on Windows with "OSError: [WinError 6]".
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    idx = 0
    while True:
        img_bytes = stdin.read(bytes_per_img)
        if not img_bytes:
            break
        if len(img_bytes) < bytes_per_img:
            raise click.ClickException(
                f"Incomplete frame {idx}: expected {bytes_per_img} bytes, "
                f"got {len(img_bytes)}"
            )

        img = PIL.Image.frombytes("RGB", (image_width, image_height), img_bytes)
        output = cast(PIL.Image.Image, remove(img, session=session, **kwargs))

        if output_specifier:
            output.save(os.path.expanduser(output_specifier % idx), format="PNG")
        else:
            stdout.write(img_to_byte_array(output))
            stdout.flush()

        idx += 1
