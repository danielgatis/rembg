import importlib

import pytest

s_command = importlib.import_module("rembg.commands.s_command")


@pytest.mark.parametrize(
    "host, url",
    [
        ("0.0.0.0", "http://localhost:7000"),  # noqa: S104 - only printed
        ("::", "http://localhost:7000"),
        ("0:0:0:0:0:0:0:0", "http://localhost:7000"),
        ("::1", "http://[::1]:7000"),
        ("192.168.1.5", "http://192.168.1.5:7000"),
        ("example.com", "http://example.com:7000"),
    ],
)
def test_server_url(host, url):
    assert s_command._server_url(host, 7000) == url


def test_bare_socks_proxies_are_rewritten(monkeypatch):
    # Windows ignores the case of variable names, so use one of each kind.
    for name in s_command._PROXY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ALL_PROXY", "socks://localhost:1080")
    monkeypatch.setenv("HTTPS_PROXY", "socks5h://localhost:1081")
    monkeypatch.setenv("HTTP_PROXY", "http://localhost:8080")

    s_command._fix_bare_socks_proxy_scheme()

    environ = s_command.os.environ
    assert environ["ALL_PROXY"] == "socks5://localhost:1080"
    assert environ["HTTPS_PROXY"] == "socks5h://localhost:1081"
    assert environ["HTTP_PROXY"] == "http://localhost:8080"
