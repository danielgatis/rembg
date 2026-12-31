import os
import subprocess
import sys

import pytest


def _run_python(code: str, **env: str) -> str:
    """Run `code` in a new interpreter and return what it printed."""
    result = subprocess.run(  # noqa: S603 - runs only the code in this file
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, **env},
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def _loads_pymatting(code: str) -> bool:
    """Run `code` in a new interpreter and report whether it imported pymatting."""
    output = _run_python(f"{code}\nimport sys; print('pymatting' in sys.modules)")
    return output.split()[-1] == "True"


@pytest.mark.parametrize("module", ["rembg", "rembg.cli"])
def test_import_does_not_load_pymatting(module: str) -> None:
    # Importing pymatting compiles its numba functions when they are not cached,
    # which made every command slow to start.
    assert not _loads_pymatting(f"import {module}")


def test_cutout_without_matting_does_not_load_pymatting() -> None:
    assert not _loads_pymatting("""
from PIL import Image
from rembg.bg import naive_cutout, putalpha_cutout
img, mask = Image.new("RGB", (8, 8), "red"), Image.new("L", (8, 8), 128)
naive_cutout(img, mask)
putalpha_cutout(img, mask)
""")


@pytest.mark.parametrize(
    "call",
    ["decontaminate_cutout(img, mask)", "alpha_matting_cutout(img, mask, 240, 10, 0)"],
)
def test_matting_loads_pymatting(call: str) -> None:
    assert _loads_pymatting(f"""
from PIL import Image
from rembg.bg import alpha_matting_cutout, decontaminate_cutout
img, mask = Image.new("RGB", (8, 8), "red"), Image.new("L", (8, 8), 255)
assert {call}.getpixel((4, 4)) == (255, 0, 0, 255)
""")


def test_first_matting_calls_can_run_in_parallel() -> None:
    # Without TBB or OpenMP, numba aborts the process when two threads run its
    # parallel code at once. Force that layer to cover it on every platform.
    code = """
import threading
from PIL import Image
from rembg.bg import alpha_matting_cutout, decontaminate_cutout
img, mask = Image.new("RGB", (64, 64), "red"), Image.new("L", (64, 64), 255)
calls = [
    lambda: alpha_matting_cutout(img, mask, 240, 10, 0),
    lambda: decontaminate_cutout(img, mask),
] * 2
start, done = threading.Barrier(len(calls)), []
def run(call):
    start.wait()
    for _ in range(20):
        call()
    done.append(call)
threads = [threading.Thread(target=run, args=(call,)) for call in calls]
[t.start() for t in threads]
[t.join() for t in threads]
assert len(done) == len(calls)
"""
    _run_python(code, NUMBA_THREADING_LAYER="workqueue")


def test_server_loads_pymatting_before_accepting_requests() -> None:
    assert _loads_pymatting("""
import sys
import uvicorn
def run(*args, **kwargs):
    assert "pymatting" in sys.modules
uvicorn.run = run
from rembg.commands.s_command import s_command
s_command.main(["--no-ui"], standalone_mode=False)
""")
