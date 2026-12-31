import pytest

pytest_plugins = ["pytester"]


def pytest_addoption(parser):
    parser.addoption(
        "--update-results",
        action="store_true",
        help="overwrite the expected cutouts of the integration tests",
    )


@pytest.fixture
def model_home(monkeypatch, tmp_path):
    """An empty model directory, whatever the environment is set to."""
    for var in ("U2NET_HOME", "XDG_DATA_HOME", "MODEL_CHECKSUM_DISABLED"):
        monkeypatch.delenv(var, raising=False)
    home = tmp_path / "rembg"
    monkeypatch.setenv("REMBG_HOME", str(home))
    # The legacy directory is looked up under the user's home.
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    return home
