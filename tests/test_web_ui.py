import importlib
from unittest import mock

import gradio as gr
import numpy as np
import pytest
from gradio.data_classes import ImageData
from PIL import Image

s_command = importlib.import_module("rembg.commands.s_command")


class FakeSession:
    def predict(self, img, *args, **kwargs):
        return [Image.new("L", img.size, 255)]


@pytest.fixture
def remove_in_ui(monkeypatch):
    """Send a file through the UI's input component and its handler."""
    captured = {}
    monkeypatch.setattr(s_command, "new_session", lambda *a, **kw: FakeSession())
    monkeypatch.setattr(
        gr, "mount_gradio_app", lambda app, ui, path: captured.update(ui=ui)
    )
    with mock.patch.object(s_command.uvicorn, "run"):
        s_command.s_command.main([], standalone_mode=False)
    ui = captured["ui"]

    def run(path):
        img = ui.input_components[0].preprocess(
            ImageData(path=str(path), orig_name=path.name)
        )
        options = (False, 240, 10, 10, False, False, False, False, "")
        return ui.fns[0].fn(img, "u2net", *options)

    return run


def test_ui_keeps_input_transparency(tmp_path, remove_in_ui):
    img = Image.new("RGBA", (8, 8), (200, 30, 30, 255))
    img.paste((255, 255, 255, 0), (0, 0, 4, 8))
    img.save(tmp_path / "logo.png")

    cutout = remove_in_ui(tmp_path / "logo.png")

    assert cutout.getpixel((0, 0))[3] == 0
    assert cutout.getpixel((6, 0)) == (200, 30, 30, 255)


def test_ui_scales_16_bit_grayscale(tmp_path, remove_in_ui):
    pixels = np.full((8, 8), 40000, dtype=np.uint16)
    pixels[:, :4] = 5000
    Image.fromarray(pixels).save(tmp_path / "scan.png")

    cutout = remove_in_ui(tmp_path / "scan.png")

    assert cutout.getpixel((0, 0)) == (19, 19, 19, 255)
    assert cutout.getpixel((6, 0)) == (156, 156, 156, 255)
