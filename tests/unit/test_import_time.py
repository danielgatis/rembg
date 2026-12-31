import pytest


@pytest.fixture
def run_python(pytester):
    """Run code in a new interpreter and return the lines it printed."""

    def run(code: str) -> list[str]:
        result = pytester.runpython_c(code)
        assert result.ret == 0, result.stderr.str()
        return result.outlines

    return run


@pytest.fixture
def loads_pymatting(run_python):
    """Run code in a new interpreter and report whether it imported pymatting."""

    def run(code: str) -> bool:
        output = run_python(f"{code}\nimport sys; print('pymatting' in sys.modules)")
        return output[-1] == "True"

    return run


@pytest.mark.parametrize("module", ["rembg", "rembg.cli"])
def test_import_does_not_load_pymatting(loads_pymatting, module: str) -> None:
    # Importing pymatting compiles its numba functions when they are not cached,
    # which made every command slow to start.
    assert not loads_pymatting(f"import {module}")


def test_cutout_without_matting_does_not_load_pymatting(loads_pymatting) -> None:
    assert not loads_pymatting("""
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
def test_matting_loads_pymatting(loads_pymatting, call: str) -> None:
    assert loads_pymatting(f"""
from PIL import Image
from rembg.bg import alpha_matting_cutout, decontaminate_cutout
img, mask = Image.new("RGB", (8, 8), "red"), Image.new("L", (8, 8), 255)
assert {call}.getpixel((4, 4)) == (255, 0, 0, 255)
""")


def test_first_matting_calls_can_run_in_parallel(run_python, monkeypatch) -> None:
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
    monkeypatch.setenv("NUMBA_THREADING_LAYER", "workqueue")
    run_python(code)


def test_server_loads_pymatting_before_accepting_requests(loads_pymatting) -> None:
    assert loads_pymatting("""
import sys
import uvicorn
def run(*args, **kwargs):
    assert "pymatting" in sys.modules
uvicorn.run = run
from rembg.commands.s_command import s_command
s_command.main(["--no-ui"], standalone_mode=False)
""")
