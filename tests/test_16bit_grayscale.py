import io

import numpy as np
import pytest
from PIL import Image

from rembg import remove


class RecordingSession:
    """Keeps the whole image and records what the model was given."""

    def __init__(self):
        self.seen = None

    def predict(self, img, *args, **kwargs):
        self.seen = np.asarray(img.convert("RGB"))
        return [Image.new("L", img.size, 255)]


def _gray16_png():
    # A 16 bit grayscale ramp from black to white, saved and loaded as a PNG.
    ramp = np.linspace(0, 65535, 16).round().astype(np.uint16)
    data = io.BytesIO()
    Image.fromarray(np.tile(ramp, (4, 1))).save(data, "PNG")
    return data.getvalue(), (ramp >> 8).astype(np.uint8)


@pytest.mark.parametrize(
    "options",
    [{}, {"decontaminate": True}, {"putalpha": True}],
    ids=["naive", "decontaminate", "putalpha"],
)
def test_16bit_grayscale_keeps_its_tones(options):
    png, expected = _gray16_png()
    with Image.open(io.BytesIO(png)) as img:
        assert img.mode == "I;16"

    session = RecordingSession()
    out = remove(png, session=session, **options)

    with Image.open(io.BytesIO(out)) as cutout:
        rgba = np.asarray(cutout.convert("RGBA"))

    np.testing.assert_allclose(rgba[0, :, 0], expected, atol=1)
    np.testing.assert_allclose(session.seen[0, :, 0], expected, atol=1)


@pytest.mark.parametrize("mode", ["I;16", "I;16B"])
def test_16bit_grayscale_pillow_and_array_input(mode):
    values = np.array([[0, 256, 32768, 65535]], dtype=np.uint16)
    img = Image.frombytes(
        mode, (4, 1), values.astype(">u2" if mode == "I;16B" else "<u2").tobytes()
    )

    out = remove(img, session=RecordingSession())
    assert np.asarray(out)[0, :, 0].tolist() == [0, 1, 128, 255]

    out = remove(values, session=RecordingSession())
    assert np.asarray(out)[0, :, 0].tolist() == [0, 1, 128, 255]
