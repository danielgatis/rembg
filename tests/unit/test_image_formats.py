import io

import pytest
from PIL import Image

from helpers import FullMaskSession
from rembg import remove
from rembg.image_formats import is_heif_bytes, is_heif_extension


@pytest.mark.parametrize("brand", [b"heic", b"mif1", b"avif"])
def test_heif_brands_are_recognised(brand):
    assert is_heif_bytes(b"\0\0\0\x18ftyp" + brand)


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"\0\0\0\x18ftyphei",
        b"\0\0\0\x18ftypisom",  # an MP4 video uses the same container
        b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR",
    ],
    ids=["empty", "truncated", "mp4", "png"],
)
def test_other_data_is_not_heif(data):
    assert not is_heif_bytes(data)


@pytest.mark.parametrize(
    "filename, expected",
    [
        ("photo.heic", True),
        ("PHOTO.HEIC", True),
        ("photo.avif", True),
        ("photo.heic.png", False),
        ("heic", False),
        ("", False),
    ],
)
def test_heif_extension(filename, expected):
    assert is_heif_extension(filename) is expected


def test_heic_photo_is_processed():
    pytest.importorskip("pillow_heif")
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), "red").save(buf, format="HEIF")
    assert is_heif_bytes(buf.getvalue())

    cutout = Image.open(io.BytesIO(remove(buf.getvalue(), session=FullMaskSession())))

    assert cutout.format == "PNG"
    assert cutout.size == (64, 48)
