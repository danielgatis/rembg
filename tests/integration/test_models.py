from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.fft import dctn

from rembg import new_session, remove

HERE = Path(__file__).parent
FAILURES = HERE / "failures"

PICTURE = "anime-girl-1"
MODELS = [
    "u2net",
    "u2netp",
    "u2net_human_seg",
    "u2net_cloth_seg",
    "silueta",
    "isnet-general-use",
    "isnet-anime",
    "sam",
    "birefnet-general",
    "birefnet-general-lite",
    "birefnet-portrait",
    "birefnet-dis",
    "birefnet-hrsod",
    "birefnet-cod",
    "birefnet-massive",
    "birefnet-dynamic",
    "ben3",
    "bria-rmbg",
]
OPTIONS = {
    "sam": {"sam_prompt": [{"type": "point", "data": [400, 165], "label": 1}]},
}


def perceptual_hash(data):
    """Which low frequencies of the image are above their median."""
    image = Image.open(BytesIO(data)).convert("L")
    pixels = np.asarray(image.resize((32, 32), Image.Resampling.LANCZOS))
    low = dctn(pixels)[:8, :8]
    return low > np.median(low)


@pytest.mark.integration
@pytest.mark.parametrize("model", MODELS)
def test_cutout_matches_the_expected_result(model, request):
    image = (HERE / "fixtures" / f"{PICTURE}.jpg").read_bytes()
    expected_path = HERE / "results" / f"{PICTURE}.{model}.png"

    actual = remove(image, session=new_session(model), **OPTIONS.get(model, {}))

    if request.config.getoption("--update-results"):
        expected_path.write_bytes(actual)

    expected = expected_path.read_bytes() if expected_path.exists() else None
    if expected is not None:
        different = np.sum(perceptual_hash(actual) != perceptual_hash(expected))
        if different == 0:
            return

    # Keep both images, so that the difference can be looked at.
    FAILURES.mkdir(exist_ok=True)
    (FAILURES / f"{PICTURE}.{model}.actual.png").write_bytes(actual)
    if expected is None:
        pytest.fail(f"no expected result at {expected_path}")
    (FAILURES / f"{PICTURE}.{model}.expected.png").write_bytes(expected)
    pytest.fail(f"{different} of 64 hash bits differ, see {FAILURES}")
