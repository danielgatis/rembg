from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from rembg import remove


class RightHalfMaskSession:
    def predict(self, img, *args, **kwargs):
        mask = Image.new("L", img.size)
        mask.paste(255, (img.width // 2, 0, img.width, img.height))
        return [mask]


@pytest.mark.parametrize("as_array", [False, True], ids=["pillow", "numpy"])
def test_force_return_bytes_changes_output_without_changing_input(as_array):
    image = Image.new("RGB", (4, 3), (40, 130, 220))
    data = np.asarray(image) if as_array else image
    session = RightHalfMaskSession()
    default_result = remove(data, session=session)

    assert isinstance(default_result, type(data))
    result = remove(data, session=session, force_return_bytes=True)
    assert isinstance(result, bytes)
    with Image.open(BytesIO(result)) as cutout:
        assert cutout.format == "PNG"
        assert cutout.getpixel((0, 0)) == (0, 0, 0, 0)
        assert cutout.getpixel((3, 0)) == (40, 130, 220, 255)
        np.testing.assert_array_equal(np.asarray(cutout), np.asarray(default_result))


def test_force_return_bytes_keeps_mask_values_with_background_color():
    image = Image.new("RGB", (2, 2), (40, 130, 220))
    values = bytes([0, 64, 192, 255])
    session = SimpleNamespace(
        predict=lambda img, *args, **kwargs: [Image.frombytes("L", img.size, values)]
    )

    result = remove(
        image,
        session=session,
        only_mask=True,
        bgcolor=(10, 20, 30, 255),
        force_return_bytes=True,
    )

    assert isinstance(result, bytes)
    with Image.open(BytesIO(result)) as mask:
        assert mask.format == "PNG"
        assert mask.mode == "L"
        assert mask.size == image.size
        assert mask.tobytes() == values


@pytest.mark.parametrize(
    "to_buffer",
    [
        bytes,
        bytearray,
        memoryview,
        pytest.param(lambda png: np.frombuffer(png, dtype=np.uint8), id="numpy"),
    ],
)
def test_force_return_bytes_accepts_encoded_buffers(to_buffer):
    image = Image.new("RGB", (4, 3), (40, 130, 220))
    with BytesIO() as buffer:
        image.save(buffer, format="PNG")
        png = buffer.getvalue()

    session = RightHalfMaskSession()
    result = remove(to_buffer(png), session=session, force_return_bytes=True)
    assert result == remove(png, session=session)
