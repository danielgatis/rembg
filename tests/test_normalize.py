from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from rembg import remove
from rembg.sessions.base import BaseSession
from rembg.sessions.u2net import U2netSession


@pytest.mark.parametrize("peak", [0, 127, 255])
def test_normalize_matches_per_pixel_arithmetic(peak):
    pixels = np.arange(256, dtype=np.uint8).reshape(8, 32)
    rgb = np.stack([pixels, pixels[::-1], pixels[:, ::-1]], axis=-1).clip(0, peak)
    image = Image.fromarray(rgb)
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    expected = (rgb / max(peak, 1e-6) - mean) / std

    session = BaseSession.__new__(BaseSession)
    session.inner_session = Mock()
    session.inner_session.get_inputs.return_value = [SimpleNamespace(name="image")]
    actual = session.normalize(image, mean, std, image.size)["image"]

    assert actual.dtype == np.float32
    np.testing.assert_array_equal(
        actual, expected.transpose(2, 0, 1)[None].astype(np.float32)
    )


@pytest.mark.parametrize("options", [{}, {"putalpha": True}, {"decontaminate": True}])
def test_remove_premultiplied_grayscale(options):
    image = Image.new("LA", (8, 4), (200, 128))
    image.paste((100, 255), (4, 0, 8, 4))
    image = image.convert("La")

    # Exercise the session's RGB conversion without loading a model.
    session = U2netSession.__new__(U2netSession)
    session.inner_session = Mock()
    session.inner_session.get_inputs.return_value = [SimpleNamespace(name="image")]
    mask = np.zeros((1, 1, 4, 8), dtype=np.float32)
    mask[:, :, :, :4] = 1
    session.inner_session.run.return_value = [mask]

    expected = remove(image.convert("LA"), session=session, **options)
    expected_input = session.inner_session.run.call_args.args[1]["image"]
    actual = remove(image, session=session, **options)
    actual_input = session.inner_session.run.call_args.args[1]["image"]

    assert image.mode == "La"
    np.testing.assert_array_equal(actual_input, expected_input)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
