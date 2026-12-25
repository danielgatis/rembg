from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from rembg.sessions.birefnet_general import BiRefNetSessionGeneral
from rembg.sessions.bria_rmbg import BriaRmBgSession
from rembg.sessions.dis_general_use import DisSession
from rembg.sessions.u2net import U2netSession
from rembg.sessions.u2net_human_seg import U2netHumanSegSession

SESSIONS = [
    BiRefNetSessionGeneral,
    BriaRmBgSession,
    DisSession,
    U2netHumanSegSession,
    U2netSession,
]


def predict(session_class, probabilities):
    """Run `predict` with a stub model that returns `probabilities`."""
    pred = np.asarray(probabilities, dtype=np.float32)[None, None]
    if session_class is BiRefNetSessionGeneral:
        # BiRefNet returns logits and applies the sigmoid in `predict`.
        pred = np.log(pred / (1 - pred))

    session = session_class.__new__(session_class)
    session.inner_session = Mock()
    session.inner_session.get_inputs.return_value = [SimpleNamespace(name="image")]
    session.inner_session.run.return_value = [pred]

    height, width = pred.shape[2:]
    (mask,) = session.predict(Image.new("RGB", (width, height), (200, 200, 200)))
    return np.asarray(mask)


@pytest.mark.parametrize("session_class", SESSIONS)
def test_mask_stays_empty_when_the_model_finds_nothing(session_class):
    mask = predict(session_class, [[0.0001, 0.02], [0.01, 0.0001]])

    assert mask.max() <= 5


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("session_class", SESSIONS)
def test_mask_stays_empty_when_the_prediction_is_constant(session_class):
    mask = predict(session_class, np.full((2, 2), 0.0001))

    assert mask.max() == 0


@pytest.mark.parametrize("session_class", SESSIONS)
def test_faint_subject_still_uses_the_full_range(session_class):
    mask = predict(session_class, [[0.01, 0.3], [0.2, 0.01]])

    assert mask.min() == 0
    assert mask.max() >= 254
