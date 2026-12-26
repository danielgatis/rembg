import pytest
from click.testing import CliRunner

from rembg.commands.d_command import d_command
from rembg.sessions import sessions


@pytest.mark.parametrize("models", [["bria-rmbg"], ["bria-rmbg", "u2netp"]])
def test_failed_download_sets_exit_status_and_continues(monkeypatch, models):
    attempted = []

    def fail():
        attempted.append("bria-rmbg")
        raise OSError("disk full")

    monkeypatch.setattr(sessions["bria-rmbg"], "download_models", fail)
    monkeypatch.setattr(
        sessions["u2netp"], "download_models", lambda: attempted.append("u2netp")
    )

    result = CliRunner().invoke(d_command, models)

    assert attempted == models
    assert "disk full" in result.output
    assert result.exit_code == 1


def test_cached_model_and_skipped_remote_succeed(monkeypatch, tmp_path):
    monkeypatch.setenv("U2NET_HOME", str(tmp_path))
    (tmp_path / "u2netp.onnx").touch()

    result = CliRunner().invoke(d_command, ["u2netp", "withoutbg"])

    assert result.exit_code == 0, result.output
    assert "Skipping withoutbg" in result.output


def test_download_all_tolerates_models_that_need_a_path(monkeypatch):
    monkeypatch.setattr("rembg.bg.sessions_names_downloadable", ["u2net_custom"])

    result = CliRunner().invoke(d_command, [])

    assert result.exit_code == 0, result.output
    assert "model_path is required" in result.output
