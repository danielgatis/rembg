from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from rembg import remove
from rembg.sessions.sam import SamSession, warp_affine


@pytest.fixture
def session():
    """A SamSession whose decoder marks its whole 1024x684 canvas as foreground."""
    sam = SamSession.__new__(SamSession)
    sam.encoder = SimpleNamespace(
        get_inputs=lambda: [SimpleNamespace(name="input_image")],
        run=lambda *_: [np.zeros((1, 256, 64, 64), np.float32)],
    )
    masks = np.ones((1, 1, 684, 1024), np.float32)
    sam.decoder = SimpleNamespace(run=lambda *_: (masks, None, None))
    return sam


@pytest.mark.parametrize("size", [(1500, 1100), (2400, 1200)])
def test_sam_mask_reaches_the_image_edges(session, size):
    mask = remove(Image.new("RGB", size), session=session, only_mask=True)

    assert mask.getextrema() == (255, 255)


def test_warp_affine_matches_opencv_at_the_border():
    matrix = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])

    result = warp_affine(np.ones((2, 2)), matrix, (4, 4))

    # Output of cv2.warpAffine(..., flags=cv2.INTER_LINEAR) for the same input.
    np.testing.assert_allclose(result, np.outer([1, 1, 1, 0.5], [1, 1, 1, 0.5]))

    # The encoder input takes the multichannel branch.
    image = np.full((2, 2, 3), 200, np.uint8)

    result = warp_affine(image, matrix, (4, 4))

    np.testing.assert_array_equal(result[-1], [[100] * 3] * 3 + [[50] * 3])
