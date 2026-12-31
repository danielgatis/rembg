import io

import numpy as np
import pytest
from PIL import Image

from helpers import HalfMaskSession
from rembg import remove


class SpeckledMaskSession:
    """Keeps a square in the middle, plus one stray pixel in a corner."""

    def predict(self, img, *args, **kwargs):
        mask = Image.new("L", img.size)
        mask.paste(255, (16, 16, 48, 48))
        mask.putpixel((2, 2), 255)
        return [mask]


def test_post_process_mask_drops_specks_and_keeps_the_subject():
    img = Image.new("RGB", (64, 64), "red")
    options = {"session": SpeckledMaskSession(), "only_mask": True}

    raw = np.asarray(remove(img, **options))
    clean = np.asarray(remove(img, post_process_mask=True, **options))

    assert raw[2, 2] == 255
    assert clean[2, 2] == 0
    assert clean[32, 32] == 255
    assert set(np.unique(clean)) == {0, 255}


def test_exif_orientation_is_applied_before_the_model_runs():
    img = Image.new("RGB", (40, 20), "red")
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90 degrees clockwise to display.
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)

    out = Image.open(io.BytesIO(remove(buf.getvalue(), session=HalfMaskSession())))

    assert out.size == (20, 40)
    alpha = np.asarray(out)[:, :, 3]
    assert np.all(alpha[:, :10] == 255)
    assert np.all(alpha[:, 10:] == 0)


@pytest.mark.parametrize("data", ["photo.jpg", None, 5])
def test_unsupported_input_type_is_rejected(data):
    with pytest.raises(ValueError, match="is not supported"):
        remove(data, session=HalfMaskSession())


@pytest.mark.parametrize("as_array", [False, True], ids=["pillow", "numpy"])
def test_output_has_the_type_of_the_input(as_array):
    img = Image.new("RGB", (8, 4), "red")

    out = remove(np.asarray(img) if as_array else img, session=HalfMaskSession())

    assert isinstance(out, np.ndarray if as_array else Image.Image)
    assert np.asarray(out).shape == (4, 8, 4)
