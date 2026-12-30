import importlib
import io

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image

# rembg.commands re-exports the command under the module's own name, so fetch
# the module itself to patch the names it looks up.
b_module = importlib.import_module("rembg.commands.b_command")


class HalfMaskSession:
    """Keeps the left half of the image."""

    def predict(self, img, *args, **kwargs):
        width, height = img.size
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[:, : width // 2] = 255
        return [Image.fromarray(mask)]


def read_pngs(data):
    signature = b"\x89PNG\r\n\x1a\n"
    return [
        Image.open(io.BytesIO(signature + chunk)) for chunk in data.split(signature)[1:]
    ]


def test_b_command_reads_frames_from_stdin(monkeypatch, tmp_path):
    monkeypatch.setattr(b_module, "new_session", lambda *a, **k: HalfMaskSession())
    width, height = 4, 2
    frames = [
        Image.new("RGB", (width, height), color).tobytes()
        for color in [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    ]

    result = CliRunner().invoke(
        b_module.b_command,
        [str(width), str(height), "-o", str(tmp_path / "frame-%d.png")],
        input=b"".join(frames),
    )

    assert result.exit_code == 0, result.output
    for i, color in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255)]):
        out = np.asarray(Image.open(tmp_path / f"frame-{i}.png"))
        assert out[0, 0].tolist() == [*color, 255]
        assert out[0, width - 1].tolist() == [0, 0, 0, 0]
    assert not (tmp_path / "frame-3.png").exists()


def test_b_command_expands_output_path(monkeypatch, tmp_path):
    home = tmp_path / "100% home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(b_module, "new_session", lambda *a, **k: HalfMaskSession())

    result = CliRunner().invoke(
        b_module.b_command, ["2", "2", "-o", "~/video/frame-%03d.png"], input=bytes(12)
    )

    assert result.exit_code == 0, result.exception
    with Image.open(home / "video" / "frame-000.png") as frame:
        assert frame.format == "PNG"


def test_b_command_writes_frames_to_stdout(monkeypatch):
    monkeypatch.setattr(b_module, "new_session", lambda *a, **k: HalfMaskSession())

    result = CliRunner().invoke(
        b_module.b_command,
        ["4", "2"],
        input=Image.new("RGB", (4, 2), (255, 0, 0)).tobytes() * 2,
    )

    assert result.exit_code == 0, result.output
    images = read_pngs(result.stdout_bytes)
    assert len(images) == 2
    assert np.asarray(images[1])[0, 0].tolist() == [255, 0, 0, 255]


@pytest.mark.parametrize("complete_frames", [0, 1])
def test_b_command_reports_incomplete_frame(monkeypatch, complete_frames):
    monkeypatch.setattr(b_module, "new_session", lambda *a, **k: HalfMaskSession())
    runner = CliRunner()
    frames = bytes(12 * complete_frames)

    complete = runner.invoke(b_module.b_command, ["2", "2"], input=frames)
    result = runner.invoke(b_module.b_command, ["2", "2"], input=frames + bytes(11))

    assert complete.exit_code == 0
    assert result.exit_code == 1
    assert f"Incomplete frame {complete_frames}" in result.stderr
    assert "expected 12 bytes, got 11" in result.stderr
    assert result.stdout_bytes == complete.stdout_bytes


@pytest.mark.parametrize("size", [["0", "2"], ["4", "0"], ["--", "-2", "2"]])
def test_b_command_rejects_sizes_below_one(monkeypatch, size):
    def fail(*args, **kwargs):
        raise AssertionError("the model must not be loaded")

    monkeypatch.setattr(b_module, "new_session", fail)

    result = CliRunner().invoke(b_module.b_command, size, input=b"")

    assert result.exit_code == 2
    assert "must be at least 1" in result.output


@pytest.mark.parametrize(
    "output_specifier",
    ["frame.png", "frame-%d-%d.png", "frame-%%d.png", "frame-%"],
)
def test_b_command_rejects_invalid_output_specifier_before_session(
    monkeypatch, output_specifier
):
    def fail(*args, **kwargs):
        raise AssertionError("the model must not be loaded")

    monkeypatch.setattr(b_module, "new_session", fail)

    result = CliRunner().invoke(
        b_module.b_command,
        ["2", "2", "-o", output_specifier],
        input=bytes(12),
    )

    assert result.exit_code == 2
    assert "output_specifier must contain exactly one" in result.output
