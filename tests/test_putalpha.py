import io

import numpy as np
import pytest
from PIL import Image

from rembg.bg import get_concat_v_multi, putalpha_cutout, remove


class ThreeMaskSession:
    """Returns one mask per vertical third, like multi-mask models such as u2net_cloth_seg."""

    def predict(self, img, *args, **kwargs):
        width, height = img.size
        masks = []
        for i in range(3):
            mask = np.zeros((height, width), dtype=np.uint8)
            mask[:, i * width // 3 : (i + 1) * width // 3] = 255
            masks.append(Image.fromarray(mask))
        return masks


def test_concat_uses_each_mask_height_without_consuming_the_list():
    masks = [Image.new("L", (2, h), h * 50) for h in (2, 1, 3)]

    out = get_concat_v_multi(masks)

    assert len(masks) == 3
    assert out.mode == "RGBA"
    assert out.size == (2, 6)
    assert np.asarray(out)[:, 0, 0].tolist() == [100, 100, 50, 150, 150, 150]


def test_putalpha_keeps_every_mask():
    img = Image.new("RGB", (9, 4), (200, 100, 50))

    out = remove(img, session=ThreeMaskSession(), putalpha=True)
    alpha = np.asarray(out)[:, :, 3]

    # The cutouts are stacked vertically, one 4 pixel high block per mask.
    for i in range(3):
        block = alpha[i * 4 : (i + 1) * 4]
        assert np.flatnonzero(block[0]).tolist() == [3 * i, 3 * i + 1, 3 * i + 2]


def test_putalpha_cutout_does_not_modify_input():
    img = Image.new("RGB", (4, 4), (200, 100, 50))
    mask = Image.new("L", (4, 4), 128)

    cutout = putalpha_cutout(img, mask)

    assert img.mode == "RGB"
    assert np.asarray(cutout)[:, :, 3].tolist() == np.asarray(mask).tolist()


class HalfMaskSession:
    """Keeps the left half of the image."""

    def predict(self, img, *args, **kwargs):
        width, height = img.size
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[:, : width // 2] = 255
        return [Image.fromarray(mask)]


@pytest.mark.parametrize("mode", ["L", "P", "1"])
@pytest.mark.parametrize("bgcolor", [None, (0, 0, 0, 0)])
def test_putalpha_handles_non_rgb_input(mode, bgcolor):
    img = Image.new("RGB", (8, 4), (200, 100, 50)).convert(mode)
    data = io.BytesIO()
    img.save(data, "PNG")

    out = remove(
        data.getvalue(), session=HalfMaskSession(), putalpha=True, bgcolor=bgcolor
    )
    cutout = Image.open(io.BytesIO(out))

    assert cutout.mode == "RGBA"
    assert np.asarray(cutout)[:, :, 3].tolist() == [[255] * 4 + [0] * 4] * 4


@pytest.mark.parametrize("bgcolor", [None, (0, 0, 0, 0)])
def test_putalpha_keeps_colors_without_a_background(bgcolor):
    """The command line passes (0, 0, 0, 0) when there is no --bgcolor."""
    img = Image.new("RGB", (8, 4), (200, 100, 50))

    out = remove(img, session=HalfMaskSession(), putalpha=True, bgcolor=bgcolor)

    assert out.getpixel((0, 0)) == (200, 100, 50, 255)
    assert out.getpixel((7, 0)) == (200, 100, 50, 0)


def test_putalpha_handles_16_bit_grayscale_input():
    img = Image.fromarray(np.full((4, 8), 40000, dtype=np.uint16))
    data = io.BytesIO()
    img.save(data, "PNG")

    out = remove(data.getvalue(), session=HalfMaskSession(), putalpha=True)
    cutout = Image.open(io.BytesIO(out))

    assert cutout.mode == "RGBA"
    assert np.asarray(cutout)[:, :, 3].tolist() == [[255] * 4 + [0] * 4] * 4


def test_putalpha_handles_premultiplied_grayscale_image():
    img = Image.new("LA", (8, 4), (50, 255)).convert("La")

    cutout = remove(img, session=HalfMaskSession(), putalpha=True)

    assert cutout.mode == "RGBA"
    assert np.asarray(cutout)[:, :, 3].tolist() == [[255] * 4 + [0] * 4] * 4


@pytest.mark.parametrize("mode", ["RGBA", "LA", "La"])
def test_putalpha_keeps_input_transparency(mode):
    img = Image.new("LA", (4, 1), (200, 255))
    img.putalpha(Image.frombytes("L", (4, 1), bytes([255, 128, 0, 255])))
    img = img.convert(mode)
    mask = Image.frombytes("L", (4, 1), bytes([255, 255, 255, 0]))

    cutout = putalpha_cutout(img, mask)

    assert np.asarray(cutout)[0, :, 3].tolist() == [255, 128, 0, 0]
    # Only the alpha is scaled: the color of a visible pixel is left alone.
    assert np.asarray(cutout)[0, 0, :3].tolist() == [200, 200, 200]


def test_putalpha_keeps_palette_transparency():
    img = Image.new("P", (2, 1))
    img.putpalette([200, 100, 50, 10, 20, 30])
    img.putpixel((1, 0), 1)
    img.info["transparency"] = 1

    cutout = putalpha_cutout(img, Image.new("L", img.size, 255))

    assert np.asarray(cutout)[0, :, 3].tolist() == [255, 0]
