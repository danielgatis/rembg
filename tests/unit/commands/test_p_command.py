import importlib
import io
import pathlib
import sys
import threading
import time
from types import SimpleNamespace

import click
import pytest
from click.testing import CliRunner
from PIL import Image
from watchdog.events import (
    FileClosedNoWriteEvent,
    FileCreatedEvent,
    FileModifiedEvent,
    FileMovedEvent,
    FileOpenedEvent,
)

from rembg.commands.p_command import _print, p_command

# rembg.commands re-exports the command under the module's own name, so fetch
# the module itself to patch the names it looks up.
p_module = importlib.import_module("rembg.commands.p_command")


def jpeg(color):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def processed(monkeypatch):
    """Replace the model with a stub and record every input it is given."""
    calls = []

    def fake_remove(data, *args, **kwargs):
        calls.append(data)
        return b"cutout"

    monkeypatch.setattr(p_module, "new_session", lambda *args, **kwargs: None)
    monkeypatch.setattr(p_module, "remove", fake_remove)
    return calls


@pytest.fixture
def broken_image(monkeypatch, processed):
    """Make the stub fail on one input, like a truncated photo does."""
    data = jpeg("black")
    stub = p_module.remove

    def fake_remove(content, *args, **kwargs):
        if content == data:
            raise OSError("image file is truncated")
        return stub(content, *args, **kwargs)

    monkeypatch.setattr(p_module, "remove", fake_remove)
    return data


@pytest.fixture
def watch_events(monkeypatch):
    """Stand in for watchdog's Observer: once the watch starts, deliver these
    events to the handler, then stop the watch with stop.txt."""
    events = []

    class Observer:
        def schedule(self, handler, path, recursive=False):
            self.handler, self.path = handler, pathlib.Path(path)

        def start(self):
            stop = self.path / "stop.txt"
            stop.write_text("stop")
            for event in [*events, FileCreatedEvent(str(stop))]:
                if isinstance(event, FileMovedEvent):
                    pathlib.Path(event.src_path).rename(event.dest_path)
                self.handler.dispatch(event)

        def stop(self):
            pass

        def join(self):
            pass

    monkeypatch.setattr(p_module, "Observer", Observer)
    return events


def run(*args):
    return CliRunner().invoke(p_command, ["-m", "u2netp", *map(str, args)])


def test_delete_input_removes_processed_files(tmp_path, processed):
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    (src / "photo.jpg").write_bytes(jpeg("red"))

    result = run("-d", src, dst)

    assert result.exit_code == 0
    assert (dst / "photo.png").read_bytes() == b"cutout"
    assert not (src / "photo.jpg").exists()


def test_delete_input_keeps_files_whose_output_name_is_taken(tmp_path, processed):
    """in/a/photo.jpg and in/b/photo.jpg both map to out/photo.png.

    Only one of them is processed, so the other one must not be deleted.
    """
    src, dst = tmp_path / "in", tmp_path / "out"
    for folder, color in (("a", "red"), ("b", "blue")):
        (src / folder).mkdir(parents=True)
        (src / folder / "photo.jpg").write_bytes(jpeg(color))

    result = run("-d", src, dst)

    assert result.exit_code == 0
    assert len(processed) == 1
    kept = list(src.glob("*/photo.jpg"))
    assert len(kept) == 1
    assert kept[0].read_bytes() != processed[0]
    assert "input kept" in result.output


def test_delete_input_keeps_file_when_output_already_exists(tmp_path, processed):
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    dst.mkdir()
    (src / "photo.jpg").write_bytes(jpeg("red"))
    (dst / "photo.png").write_bytes(b"earlier run")

    result = run("-d", src, dst)

    assert result.exit_code == 0
    assert processed == []
    assert (src / "photo.jpg").exists()
    assert (dst / "photo.png").read_bytes() == b"earlier run"


def test_existing_output_is_skipped_quietly_without_delete_input(tmp_path, processed):
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    dst.mkdir()
    (src / "photo.jpg").write_bytes(jpeg("red"))
    (dst / "photo.png").write_bytes(b"earlier run")

    result = run(src, dst)

    assert result.exit_code == 0
    assert processed == []
    assert (src / "photo.jpg").exists()
    assert "input kept" not in result.output


def test_failed_image_is_named_and_sets_the_exit_status(
    tmp_path, processed, broken_image
):
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    (src / "a.jpg").write_bytes(jpeg("red"))
    (src / "broken.jpg").write_bytes(broken_image)
    (src / "z.jpg").write_bytes(jpeg("blue"))

    result = run("-d", src, dst)

    assert result.exit_code == 1
    assert f"failed: {src / 'broken.jpg'}" in result.output
    assert "image file is truncated" in result.output
    # The other images are still processed, and the failed input is kept.
    assert sorted(path.name for path in dst.iterdir()) == ["a.png", "z.png"]
    assert [path.name for path in src.iterdir()] == ["broken.jpg"]


def test_watch_names_failed_image_and_keeps_running(
    tmp_path, processed, broken_image, watch_events
):
    """A file still being copied fails first, so it must not end the watch."""
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    (src / "broken.jpg").write_bytes(broken_image)

    result = run("-w", src, dst)

    assert result.exit_code == 0
    assert f"failed: {src / 'broken.jpg'}" in result.output


def test_failed_image_with_unprintable_name_does_not_stop_the_batch(
    tmp_path, processed, broken_image
):
    """Output redirected on Windows is often cp1252, which has no Cyrillic."""
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    (src / "a.jpg").write_bytes(jpeg("red"))
    (src / "фото.jpg").write_bytes(broken_image)
    (src / "z.jpg").write_bytes(jpeg("blue"))

    result = CliRunner(charset="cp1252").invoke(
        p_command, ["-m", "u2netp", str(src), str(dst)]
    )

    assert "failed: " in result.output
    assert "image file is truncated" in result.output
    assert result.exit_code == 1
    assert sorted(path.name for path in dst.iterdir()) == ["a.png", "z.png"]


def test_print_escapes_undecodable_names_on_strict_utf8_stdout(monkeypatch):
    """Names with bytes that are not valid UTF-8 stay distinct in the message."""
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="utf-8", errors="strict")
    monkeypatch.setattr(sys, "stdout", stream)

    _print("failed: x\udcfe.jpg")
    _print("failed: x\udcff.jpg")
    stream.flush()

    assert buffer.getvalue().decode("utf-8").splitlines() == [
        "failed: x\\udcfe.jpg",
        "failed: x\\udcff.jpg",
    ]


def test_watch_processes_image_with_unprintable_name(tmp_path, processed, watch_events):
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    photo = src / "café.jpg"
    photo.write_bytes(jpeg("red"))

    result = CliRunner(charset="cp1251").invoke(
        p_command, ["-m", "u2netp", "-w", "-d", str(src), str(dst)]
    )

    assert result.exit_code == 0
    assert "processed: " in result.output
    assert "failed: " not in result.output
    assert (dst / "café.png").read_bytes() == b"cutout"
    assert not photo.exists()


@pytest.mark.parametrize(
    "names", [("a/photo.jpg", "b/photo.jpg"), ("photo.jpg", "photo.jpeg")]
)
def test_inputs_sharing_an_output_name_are_reported(tmp_path, processed, names):
    """Both inputs map to out/photo.png, so one of them gets no cutout."""
    src, dst = tmp_path / "in", tmp_path / "out"
    for name, color in zip(names, ("red", "blue"), strict=True):
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        (src / name).write_bytes(jpeg(color))

    result = run(src, dst)

    assert result.exit_code == 0
    assert len(processed) == 1
    assert result.output.count("skipped: ") == 1
    assert "was already made from" in result.output

    # On a rerun the output is from an earlier run, which stays quiet.
    assert "skipped: " not in run(src, dst).output


def test_watch_ignores_events_from_reading_a_kept_input(
    tmp_path, processed, watch_events
):
    # On Linux, opening the input to check it is reported back as "opened"
    # and "closed_no_write" events for the same file.
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    dst.mkdir()
    photo = src / "photo.jpg"
    photo.write_bytes(jpeg("red"))
    (dst / "photo.png").write_bytes(b"earlier run")
    watch_events.extend(
        [
            FileOpenedEvent(str(photo)),
            FileClosedNoWriteEvent(str(photo)),
            FileModifiedEvent(str(photo)),
        ]
    )

    result = run("-w", "-d", src, dst)

    assert result.exit_code == 0
    assert photo.exists()
    # Once for the initial pass and once for the modification.
    assert result.output.count("input kept") == 2


def test_watch_processes_renamed_image(tmp_path, processed, watch_events):
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    staged = src / "staged.jpg"
    photo = src / "photo.jpg"
    data = jpeg("blue")
    staged.write_bytes(data)
    watch_events.append(FileMovedEvent(str(staged), str(photo)))

    result = run("-w", src, dst)

    assert result.exit_code == 0
    assert (dst / "photo.png").is_file()
    assert processed == [data, data]  # Initial scan, then the rename.


def test_watch_processes_image_added_during_first_batch(
    tmp_path, processed, watch_events, monkeypatch
):
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    first, late = jpeg("red"), jpeg("blue")
    (src / "first.jpg").write_bytes(first)
    fake_remove = p_module.remove

    def remove_while_copying(data, *args, **kwargs):
        # The watch has not started yet, so no event reports this file.
        (src / "late.jpg").write_bytes(late)
        return fake_remove(data, *args, **kwargs)

    monkeypatch.setattr(p_module, "remove", remove_while_copying)

    result = run("-w", src, dst)

    assert result.exit_code == 0
    assert (dst / "late.png").is_file()
    assert processed == [first, late]


@pytest.mark.parametrize("output", ["out", "in/out"])
def test_watch_processes_images_in_subfolders(tmp_path, processed, output):
    src, dst = tmp_path / "in", tmp_path / output
    existing = src / "existing"
    existing.mkdir(parents=True)
    (existing / "first.jpg").write_bytes(jpeg("red"))

    def wait_for(name):
        deadline = time.monotonic() + 10
        while not (dst / name).exists() and time.monotonic() < deadline:
            time.sleep(0.05)

    def add_images():
        wait_for("first.png")
        time.sleep(0.5)  # Until the observer runs.
        (existing / "second.jpg").write_bytes(jpeg("green"))
        (existing / "stop.txt").write_text("only stops at the top")
        wait_for("second.png")
        (src / "new").mkdir()
        (src / "new" / "third.jpg").write_bytes(jpeg("blue"))
        wait_for("third.png")
        (src / "stop.txt").write_text("stop")

    # The real observer, since it decides which folders report events.
    thread = threading.Thread(target=add_images)
    thread.start()
    result = run("-w", "-d", src, dst)
    thread.join()

    assert result.exit_code == 0
    assert processed == [jpeg("red"), jpeg("green"), jpeg("blue")]
    assert {path.name for path in dst.iterdir()} == {
        "first.png",
        "second.png",
        "third.png",
    }
    assert (existing / "stop.txt").exists()
    assert "input kept" not in result.output


def test_watch_only_stops_on_exact_stop_file_name(tmp_path, processed, watch_events):
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    nonstop = src / "nonstop.txt"
    nonstop.write_text("keep me")
    watch_events.append(FileCreatedEvent(str(nonstop)))

    result = run("-w", src, dst)

    assert result.exit_code == 0
    assert nonstop.read_text() == "keep me"
    assert not (src / "stop.txt").exists()


def encoded(fmt):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "TGA", "PPM"])
def test_is_image_accepts_formats_pillow_reads(tmp_path, fmt):
    path = tmp_path / "picture"
    path.write_bytes(encoded(fmt))

    assert p_module._is_image(path)


@pytest.mark.parametrize(
    "data", [b"", b"just some notes", b"%PDF-1.7\n", b"\xff\xd8\xff"]
)
def test_is_image_rejects_files_pillow_cannot_identify(tmp_path, data):
    path = tmp_path / "file"
    path.write_bytes(data)

    assert not p_module._is_image(path)


def test_is_image_rejects_missing_file(tmp_path):
    assert not p_module._is_image(tmp_path / "gone.png")


def test_is_image_lets_other_errors_reach_remove(tmp_path, monkeypatch):
    """A decompression bomb is an image; `remove` should report it, not skip it."""
    path = tmp_path / "huge.png"
    path.write_bytes(encoded("PNG"))
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1)

    assert p_module._is_image(path)


def test_only_images_are_processed(tmp_path, processed):
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    (src / "photo.tga").write_bytes(encoded("TGA"))
    (src / "photo2.ppm").write_bytes(encoded("PPM"))
    (src / "notes.txt").write_text("not an image")
    (src / "broken.jpg").write_bytes(b"\xff\xd8\xff")

    result = run(src, dst)

    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in dst.iterdir()) == ["photo.png", "photo2.png"]
    assert len(processed) == 2


@pytest.mark.parametrize("extras", ["{not json", "nope", "5", "[1]"])
def test_invalid_extras_are_rejected(tmp_path, monkeypatch, extras):
    def fail(*args, **kwargs):
        raise AssertionError("must be rejected before the model is loaded")

    monkeypatch.setattr(p_module, "new_session", fail)
    monkeypatch.setattr(p_module, "remove", fail)
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    (src / "photo.jpg").write_bytes(jpeg("red"))

    result = run("-d", "-x", extras, src, dst)

    assert result.exit_code == 2
    assert "extras must be a valid JSON string" in result.output
    # Nothing was processed, so nothing may be deleted or created.
    assert (src / "photo.jpg").exists()
    assert not dst.exists()


def test_valid_extras_reach_the_session(tmp_path, monkeypatch):
    seen = {}

    def record_session_kwargs(model, **kwargs):
        seen.update(kwargs)
        return None

    monkeypatch.setattr(p_module, "new_session", record_session_kwargs)
    monkeypatch.setattr(p_module, "remove", lambda *args, **kwargs: b"cutout")
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()

    result = run("-x", '{"model_path": "/models/model.onnx"}', src, dst)

    assert result.exit_code == 0, result.output
    assert seen["model_path"] == "/models/model.onnx"


@pytest.fixture
def billed(monkeypatch, processed):
    """Run as a model that bills per image, without contacting it."""
    monkeypatch.setattr(p_module.sessions["u2netp"], "has_usage_cost", lambda: True)
    return processed


def test_billed_model_refuses_to_run_unattended(tmp_path, billed):
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    (src / "a.jpg").write_bytes(jpeg("red"))

    result = run(src, dst)

    assert result.exit_code == 1
    assert "--accept-usage-cost" in result.output
    assert billed == []


def test_accepted_cost_runs_and_still_warns(tmp_path, billed):
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    (src / "a.jpg").write_bytes(jpeg("red"))

    result = run("--accept-usage-cost", src, dst)

    assert result.exit_code == 0
    assert "will send 1 image to a remote service" in result.output
    assert len(billed) == 1


def test_billed_model_needs_no_confirmation_when_nothing_is_sent(tmp_path, billed):
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    (src / "notes.txt").write_text("not an image")

    result = run(src, dst)

    assert result.exit_code == 0
    assert "bills per image" not in result.output


def test_billable_count_skips_what_is_never_sent(tmp_path):
    src, dst = tmp_path / "in", tmp_path / "out"
    (src / "folder").mkdir(parents=True)
    dst.mkdir()
    (src / "notes.txt").write_text("not an image")
    for name in ("done.jpg", "new.jpg", "folder/nested.jpg"):
        (src / name).write_bytes(jpeg("red"))
    (dst / "done.png").write_bytes(b"cutout")

    assert p_module._billable_count(list(src.glob("**/*")), dst) == 2


@pytest.mark.parametrize("answer", [True, False])
def test_interactive_run_asks_before_spending(monkeypatch, tmp_path, answer):
    photo = tmp_path / "a.jpg"
    photo.write_bytes(jpeg("red"))
    terminal = SimpleNamespace(isatty=lambda: True)
    monkeypatch.setattr(p_module, "sys", SimpleNamespace(stdin=terminal))
    monkeypatch.setattr(p_module.click, "confirm", lambda *args, **kwargs: answer)

    def confirm():
        p_module._confirm_usage_cost("m", [photo], tmp_path / "out", False, False)

    if answer:
        confirm()
    else:
        with pytest.raises(click.Abort):
            confirm()


def test_watching_with_a_billed_model_warns_that_it_has_no_end(tmp_path, capsys):
    p_module._confirm_usage_cost("m", [], tmp_path, True, True)

    assert "--watch has no fixed end" in capsys.readouterr().err


HEIC_HEADER = b"\0\0\0\x18ftypheic" + b"\0" * 12


def test_heic_without_pillow_heif_warns_to_stderr_and_skips(
    tmp_path, monkeypatch, processed
):
    monkeypatch.setattr(p_module, "register_heif_support", lambda: False)
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    (src / "photo.heic").write_bytes(HEIC_HEADER)
    (src / "ok.jpg").write_bytes(jpeg("red"))

    result = run(src, dst)

    assert result.exit_code == 0
    assert processed == [jpeg("red")]
    assert [path.name for path in dst.iterdir()] == ["ok.png"]
    assert "warning: skipping 'photo.heic'" in result.stderr
    assert 'pip install "rembg[heif]"' in result.stderr
    assert "warning: skipping" not in result.stdout


@pytest.mark.parametrize("watch", [False, True])
def test_billed_model_warns_once_for_skipped_heic(
    tmp_path, monkeypatch, billed, watch_events, watch
):
    monkeypatch.setattr(p_module, "register_heif_support", lambda: False)
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    (src / "photo.heic").write_bytes(HEIC_HEADER)
    (src / "ok.jpg").write_bytes(jpeg("red"))
    if watch:
        fake_remove = p_module.remove
        late = jpeg("blue")

        def remove_while_copying(data, *args, **kwargs):
            # The watch has not started yet, so no event reports these files.
            # Use distinct stems so late.png cannot suppress the HEIC warning.
            (src / "late.jpg").write_bytes(late)
            (src / "late_photo.heic").write_bytes(HEIC_HEADER)
            return fake_remove(data, *args, **kwargs)

        monkeypatch.setattr(p_module, "remove", remove_while_copying)

    args = (
        ("-w", "--accept-usage-cost", src, dst)
        if watch
        else ("--accept-usage-cost", src, dst)
    )
    result = run(*args)

    assert result.exit_code == 0
    assert result.stderr.count("warning: skipping 'photo.heic'") == 1
    if watch:
        assert (dst / "late.png").is_file()
        assert len(billed) == 2
        assert result.stderr.count("warning: skipping 'late_photo.heic'") == 1
    else:
        assert len(billed) == 1


def test_heic_warning_with_unprintable_name_does_not_stop_the_batch(
    tmp_path, monkeypatch, processed
):
    """Output redirected on Windows is often cp1252, which has no Cyrillic."""
    monkeypatch.setattr(p_module, "register_heif_support", lambda: False)
    src, dst = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    (src / "a.jpg").write_bytes(jpeg("red"))
    (src / "фото.heic").write_bytes(HEIC_HEADER)
    (src / "z.jpg").write_bytes(jpeg("blue"))

    result = CliRunner(charset="cp1252").invoke(
        p_command, ["-m", "u2netp", str(src), str(dst)]
    )

    assert result.exit_code == 0
    assert "warning: skipping" in result.stderr
    assert 'pip install "rembg[heif]"' in result.stderr
    assert sorted(path.name for path in dst.iterdir()) == ["a.png", "z.png"]


def test_print_escapes_undecodable_names_on_strict_utf8_stderr(monkeypatch):
    """Names with bytes that are not valid UTF-8 stay distinct on stderr."""
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="utf-8", errors="strict")
    monkeypatch.setattr(sys, "stderr", stream)

    _print("warning: skipping 'x\udcfe.heic' — missing", err=True)
    _print("warning: skipping 'x\udcff.heic' — missing", err=True)
    stream.flush()

    assert buffer.getvalue().decode("utf-8").splitlines() == [
        "warning: skipping 'x\\udcfe.heic' — missing",
        "warning: skipping 'x\\udcff.heic' — missing",
    ]
