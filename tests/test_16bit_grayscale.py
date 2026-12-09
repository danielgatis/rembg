import io

import numpy as np
import pytest
from PIL import Image

from rembg import remove

SAMPLES = np.array([[0, 255, 256, 32768, 40000, 65535]], dtype=np.uint16)
HIGH_BYTES = [0, 0, 1, 128, 156, 255]


class RecordingSession:
    """Keeps the whole image and records what the model was given."""

    def __init__(self):
        self.seen = None

    def predict(self, img, *args, **kwargs):
        self.seen = img.copy()
        return [Image.new("L", img.size, 255)]


class NoMaskSession:
    def predict(self, img, *args, **kwargs):
        return []


def _gray16(mode):
    dtype = ">u2" if mode == "I;16B" else "<u2"
    return Image.frombytes(mode, (6, 1), SAMPLES.astype(dtype).tobytes())


def _gray16_png():
    data = io.BytesIO()
    Image.fromarray(SAMPLES).save(data, "PNG")
    return data.getvalue()


@pytest.mark.parametrize(
    "options",
    [{}, {"decontaminate": True}, {"putalpha": True}],
    ids=["naive", "decontaminate", "putalpha"],
)
def test_16bit_png_keeps_its_tones(options):
    png = _gray16_png()
    with Image.open(io.BytesIO(png)) as img:
        assert img.mode == "I;16"

    session = RecordingSession()
    out = remove(png, session=session, **options)

    with Image.open(io.BytesIO(out)) as cutout:
        rgba = np.asarray(cutout.convert("RGBA"))

    # Foreground estimation in decontaminate may move a value by one step.
    atol = 1 if options.get("decontaminate") else 0
    np.testing.assert_allclose(rgba[0, :, 0], HIGH_BYTES, atol=atol)

    assert session.seen.mode == "L"
    assert np.asarray(session.seen)[0].tolist() == HIGH_BYTES


@pytest.mark.parametrize("mode", ["I;16", "I;16B"])
def test_16bit_pillow_image(mode):
    session = RecordingSession()
    out = remove(_gray16(mode), session=session)

    assert np.asarray(out)[0, :, 0].tolist() == HIGH_BYTES
    assert np.asarray(session.seen)[0].tolist() == HIGH_BYTES


def test_uint16_array():
    session = RecordingSession()
    out = remove(SAMPLES, session=session)

    assert out[0, :, 0].tolist() == HIGH_BYTES
    assert np.asarray(session.seen)[0].tolist() == HIGH_BYTES


@pytest.mark.parametrize("mode", ["I;16", "I;16B"])
def test_no_mask_returns_original_pillow_image(mode):
    out = remove(_gray16(mode), session=NoMaskSession())

    assert out.mode == mode
    assert np.asarray(out).tolist() == SAMPLES.tolist()


def test_no_mask_returns_original_uint16_array():
    out = remove(SAMPLES, session=NoMaskSession())

    assert out.dtype == np.uint16
    assert out.tolist() == SAMPLES.tolist()
