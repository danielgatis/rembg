import io

import numpy as np
import pytest
from PIL import Image

from rembg.bg import naive_cutout, remove
from rembg.sessions.base import BaseSession

COLOR = (200, 100, 50)
MASK = bytes([255, 128, 1, 0])


def make_mask():
    return Image.frombytes("L", (4, 1), MASK)


class SoftMaskSession(BaseSession):
    """Return a mask with soft pixels, without loading a model."""

    def __init__(self):
        pass

    def predict(self, img, *args, **kwargs):
        return [make_mask()]


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "CMYK"])
def test_soft_pixels_keep_their_color(mode):
    img = Image.new("RGB", (4, 1), COLOR).convert(mode)

    cutout = naive_cutout(img, make_mask())

    assert np.asarray(cutout)[0].tolist() == [
        [*COLOR, 255],
        [*COLOR, 128],
        [*COLOR, 1],
        [0, 0, 0, 0],
    ]


@pytest.mark.parametrize("mode", ["L", "LA"])
def test_soft_pixels_keep_their_gray_level(mode):
    img = Image.new("L", (4, 1), 124).convert(mode)

    cutout = naive_cutout(img, make_mask())

    assert np.asarray(cutout)[0].tolist() == [
        [124, 124, 124, 255],
        [124, 124, 124, 128],
        [124, 124, 124, 1],
        [0, 0, 0, 0],
    ]


def test_input_transparency_is_kept():
    """Pixels that are transparent in the input must not come back (#491)."""
    img = Image.new("RGB", (4, 1), COLOR)
    img.putalpha(Image.frombytes("L", (4, 1), bytes([0, 255, 128, 255])))
    mask = Image.frombytes("L", (4, 1), bytes([255, 255, 255, 128]))

    cutout = naive_cutout(img, mask)

    assert np.asarray(cutout)[0].tolist() == [
        [0, 0, 0, 0],
        [*COLOR, 255],
        [*COLOR, 128],
        [*COLOR, 128],
    ]


def test_soft_pixels_blend_with_the_background_color():
    data = io.BytesIO()
    Image.new("RGB", (4, 1), COLOR).save(data, "PNG")

    out = remove(
        data.getvalue(), session=SoftMaskSession(), bgcolor=(255, 255, 255, 255)
    )

    pixel = np.asarray(Image.open(io.BytesIO(out)))[0, 1]
    # Half of the color and half of white.
    np.testing.assert_allclose(pixel, [227, 177, 152, 255], atol=1)
