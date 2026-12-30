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


@pytest.mark.parametrize(
    "transparent, expected", [(0, [0, 255, 255, 255]), (32769, [255, 255, 255, 0])]
)
def test_16bit_png_matches_transparency_before_scaling(transparent, expected):
    # Each pair shares its high byte, but only the exact tRNS value is transparent.
    samples = np.array([[0, 1, 32768, 32769]], dtype=np.uint16)
    data = io.BytesIO()
    Image.fromarray(samples).save(data, "PNG", transparency=transparent)

    out = remove(data.getvalue(), session=RecordingSession())

    with Image.open(io.BytesIO(out)) as cutout:
        assert np.asarray(cutout.getchannel("A"))[0].tolist() == expected


def _gray16_pgm(maxval=65535, samples=SAMPLES):
    header = f"P5 {samples.shape[1]} {samples.shape[0]} {maxval}\n".encode()
    return header + samples.astype(">u2").tobytes()


@pytest.mark.parametrize(
    "options",
    [{}, {"decontaminate": True}, {"putalpha": True}],
    ids=["naive", "decontaminate", "putalpha"],
)
def test_16bit_pgm_keeps_its_tones(options):
    pgm = _gray16_pgm()
    with Image.open(io.BytesIO(pgm)) as img:
        # Unlike a 16-bit PNG, Pillow opens this as the 32-bit mode "I".
        assert img.mode == "I"

    session = RecordingSession()
    out = remove(pgm, session=session, **options)

    with Image.open(io.BytesIO(out)) as cutout:
        rgba = np.asarray(cutout.convert("RGBA"))

    atol = 1 if options.get("decontaminate") else 0
    np.testing.assert_allclose(rgba[0, :, 0], HIGH_BYTES, atol=atol)

    assert session.seen.mode == "L"
    assert np.asarray(session.seen)[0].tolist() == HIGH_BYTES


def test_pgm_with_smaller_maxval_uses_its_full_range():
    # Pillow scales a maxval of 1023 up to 0..65535 when it opens the file.
    samples = np.array([[0, 1, 512, 1023]], dtype=np.uint16)
    session = RecordingSession()
    remove(_gray16_pgm(1023, samples), session=session)

    assert np.asarray(session.seen)[0].tolist() == [0, 0, 128, 255]


def test_opened_pgm_pillow_image():
    session = RecordingSession()
    with Image.open(io.BytesIO(_gray16_pgm())) as img:
        out = remove(img, session=session)

    assert np.asarray(out)[0, :, 0].tolist() == HIGH_BYTES
    assert np.asarray(session.seen)[0].tolist() == HIGH_BYTES


def test_other_32bit_images_are_unchanged():
    # Mode "I" from anywhere but a PGM has no known range; 8 bit values in it
    # must keep passing through as they are.
    img = Image.fromarray(np.array([[0, 1, 128, 255]], dtype=np.int32))
    assert img.mode == "I"

    session = RecordingSession()
    out = remove(img, session=session)

    assert session.seen.mode == "I"
    assert np.asarray(out)[0, :, 0].tolist() == [0, 1, 128, 255]


def test_no_mask_returns_original_pgm():
    with Image.open(io.BytesIO(_gray16_pgm())) as img:
        out = remove(img, session=NoMaskSession())

    assert out.mode == "I"
    assert np.asarray(out).tolist() == SAMPLES.tolist()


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
