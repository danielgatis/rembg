from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from rembg.sessions.ben_custom import BenCustomSession
from rembg.sessions.birefnet_general import BiRefNetSessionGeneral
from rembg.sessions.bria_rmbg import BriaRmBgSession
from rembg.sessions.dis_anime import DisSession as DisAnimeSession
from rembg.sessions.dis_custom import DisCustomSession
from rembg.sessions.dis_general_use import DisSession
from rembg.sessions.silueta import SiluetaSession
from rembg.sessions.u2net import U2netSession
from rembg.sessions.u2net_custom import U2netCustomSession
from rembg.sessions.u2net_human_seg import U2netHumanSegSession
from rembg.sessions.u2netp import U2netpSession

CUSTOM_SESSIONS = [
    BenCustomSession,
    DisCustomSession,
    U2netCustomSession,
]

SESSIONS = [
    BiRefNetSessionGeneral,
    BriaRmBgSession,
    DisAnimeSession,
    DisSession,
    SiluetaSession,
    U2netHumanSegSession,
    U2netSession,
    U2netpSession,
    *CUSTOM_SESSIONS,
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


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("session_class", SESSIONS)
def test_constant_foreground_keeps_its_probability(session_class):
    mask = predict(session_class, np.full((2, 2), 0.75))

    assert np.all(mask == 191)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("session_class", CUSTOM_SESSIONS)
@pytest.mark.parametrize("value, expected", [(-8.0, 0), (8.0, 255)])
def test_constant_custom_output_stays_in_mask_range(session_class, value, expected):
    mask = predict(session_class, np.full((2, 2), value))

    assert np.all(mask == expected)


@pytest.mark.parametrize("session_class", SESSIONS)
def test_faint_subject_still_uses_the_full_range(session_class):
    mask = predict(session_class, [[0.01, 0.3], [0.2, 0.01]])

    assert mask.min() == 0
    assert mask.max() >= 254


@pytest.mark.parametrize("session_class", CUSTOM_SESSIONS)
def test_custom_model_logits_are_still_stretched(session_class):
    mask = predict(session_class, [[-8.0, 0.05], [-8.0, -8.0]])

    assert mask.tolist() == [[0, 255], [0, 0]]
