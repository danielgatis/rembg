import onnxruntime as ort
import pytest

from rembg.sessions.sam import SamSession


@pytest.fixture
def created(monkeypatch):
    """Record the providers of every InferenceSession SamSession builds."""
    seen = []

    def fake_inference_session(path, sess_options=None, providers=None):
        seen.append(providers)

    monkeypatch.setattr(ort, "InferenceSession", fake_inference_session)
    monkeypatch.setattr(
        SamSession,
        "download_models",
        classmethod(lambda cls, *args, **kwargs: ("encoder.onnx", "decoder.onnx")),
    )
    return seen


def test_sam_uses_the_providers_passed_in(created):
    """Without providers onnxruntime runs on CPU alone, as in #633."""
    SamSession("sam", ort.SessionOptions(), providers=["CUDAExecutionProvider"])

    assert created == [["CUDAExecutionProvider"], ["CUDAExecutionProvider"]]


def test_sam_picks_the_gpu_like_other_sessions(created, monkeypatch):
    monkeypatch.setattr(ort, "get_device", lambda: "GPU")
    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    SamSession("sam", ort.SessionOptions())

    assert created == [["CUDAExecutionProvider", "CPUExecutionProvider"]] * 2
