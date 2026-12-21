import io

import pytest
from PIL import Image, ImageCms

from rembg.bg import remove

PROFILE = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


class FakeSession:
    def predict(self, img, *args, **kwargs):
        return [Image.new("L", img.size, 255)]


def remove_from_jpeg(mode="RGB", **kwargs):
    buf = io.BytesIO()
    Image.new(mode, (32, 32)).save(buf, "JPEG", icc_profile=PROFILE)
    out = remove(buf.getvalue(), session=FakeSession(), **kwargs)
    return Image.open(io.BytesIO(out)).info.get("icc_profile")


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"bgcolor": (255, 255, 255, 255)},
        {"decontaminate": True},
        {"alpha_matting": True},
        {"putalpha": True},
    ],
)
def test_cutout_keeps_the_color_profile(kwargs):
    assert remove_from_jpeg(**kwargs) == PROFILE


def test_profile_is_dropped_when_it_no_longer_matches():
    assert remove_from_jpeg(only_mask=True) is None
    assert remove_from_jpeg(mode="CMYK") is None
    assert remove_from_jpeg(mode="L") is None


def test_pillow_output_keeps_the_color_profile():
    img = Image.new("RGB", (8, 8))
    img.info["icc_profile"] = PROFILE

    assert remove(img, session=FakeSession()).info["icc_profile"] == PROFILE
