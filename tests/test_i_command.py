import importlib
import io
import sys
from unittest import mock

import pytest
from click.testing import CliRunner
from PIL import Image

i_module = importlib.import_module("rembg.commands.i_command")


class KeepLeftHalf:
    """Stands in for a model session: keeps the left half of the image."""

    def predict(self, img, *args, **kwargs):
        mask = Image.new("L", img.size, 0)
        mask.paste(255, (0, 0, img.width // 2, img.height))
        return [mask]


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "photo.png"
    Image.new("RGB", (8, 4), (200, 30, 30)).save(path)
    return path


def run(session, *args):
    with mock.patch.object(i_module, "new_session", side_effect=session):
        return CliRunner().invoke(i_module.i_command, [str(arg) for arg in args])


def test_missing_input_in_a_terminal(monkeypatch):
    # On a terminal, INPUT has no "-" default.
    param = next(p for p in i_module.i_command.params if p.name == "input")
    monkeypatch.setattr(param, "default", None)
    result = CliRunner().invoke(i_module.i_command, [])
    assert result.exit_code == 2, result.exception
    assert "Missing argument 'INPUT'" in result.output


def test_output_can_be_the_input_file(photo):
    result = run(lambda *args, **kwargs: KeepLeftHalf(), photo, photo)
    assert result.exit_code == 0, result.exception
    alpha = Image.open(photo).getchannel("A")
    assert (alpha.getpixel((0, 0)), alpha.getpixel((7, 0))) == (255, 0)


def test_failed_run_leaves_the_output_file_alone(photo, tmp_path):
    """For example when the model can't be downloaded."""
    earlier = tmp_path / "cutout.png"
    earlier.write_bytes(b"cutout of an earlier run")
    new = tmp_path / "new.png"
    for output in (earlier, new):
        assert run(OSError("no internet"), photo, output).exit_code == 1
    assert earlier.read_bytes() == b"cutout of an earlier run"
    assert not new.exists()


def test_omitted_output_with_redirected_stdin(photo, monkeypatch):
    """As under `xargs` or in a `while read` loop on a terminal."""
    stdout = io.TextIOWrapper(io.BytesIO())
    stdout.isatty = lambda: True
    monkeypatch.setattr(sys, "stdout", stdout)
    with mock.patch.object(i_module, "new_session", return_value=KeepLeftHalf()):
        i_module.i_command.main([str(photo)], standalone_mode=False)
    assert stdout.buffer.getvalue() == b""
    assert Image.open(photo.with_suffix(".out.png")).mode == "RGBA"
