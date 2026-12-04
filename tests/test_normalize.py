from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from rembg.sessions.base import BaseSession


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
