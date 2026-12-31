import re

import pytest

from rembg.sessions import (
    sessions,
    sessions_class,
    sessions_names,
    sessions_names_downloadable,
    sessions_names_no_credentials,
)

NEEDS_MODEL_PATH = {"u2net_custom", "dis_custom", "ben_custom"}
# Built from the files of birefnet-general, so it has no download of its own.
CONVERTED = {"birefnet-general-fp16"}


def test_names_are_unique():
    assert len(sessions) == len(sessions_class)


def test_registry_keys_match_the_session_names():
    assert sessions_names == [cls.name() for cls in sessions_class]


def test_the_default_model_is_registered():
    assert "bria-rmbg" in sessions


def test_remote_models_are_kept_out_of_the_default_lists():
    remote = {name for name, cls in sessions.items() if not cls.is_local()}

    assert remote == {"atlascloud", "withoutbg"}
    assert remote.isdisjoint(sessions_names_downloadable)
    assert remote.isdisjoint(sessions_names_no_credentials)


@pytest.mark.parametrize(
    "name", sorted(set(sessions_names_downloadable) - NEEDS_MODEL_PATH - CONVERTED)
)
def test_every_download_is_pinned_to_a_checksum(name, model_home, monkeypatch):
    fetched = []

    def record(url, known_hash, fname, path, **kwargs):
        fetched.append((url, known_hash, path))

    monkeypatch.setattr("rembg.download.retrieve", record)

    sessions[name].download_models()

    assert fetched
    for url, known_hash, path in fetched:
        assert url.startswith("https://")
        assert re.fullmatch(r"md5:[0-9a-f]{32}|sha256:[0-9a-f]{64}", known_hash)
        assert path == str(model_home / "models" / name)


@pytest.mark.parametrize("name", sorted(NEEDS_MODEL_PATH))
def test_custom_models_require_a_path(name, model_home):
    with pytest.raises(ValueError, match="model_path"):
        sessions[name].download_models()
