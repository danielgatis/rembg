import hashlib
import http.client
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from rembg import download

PAYLOAD = b"model weights " * 1000


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def md5(data):
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


@pytest.fixture
def server():
    """A local HTTP server. Set `routes[path] = (status, body, length)`;
    `length` overrides Content-Length so a short body can be sent."""
    routes = {}
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            status, body, length = routes.get(self.path, (404, b"missing", None))
            self.send_response(status)
            self.send_header(
                "Content-Length", str(len(body) if length is None else length)
            )
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    class Server:
        def url(self, path):
            return f"http://127.0.0.1:{httpd.server_address[1]}{path}"

    srv = Server()
    srv.routes, srv.hits = routes, hits
    yield srv

    httpd.shutdown()
    httpd.server_close()


def leftovers(path):
    return [name for name in os.listdir(path) if name.endswith(".part")]


@pytest.mark.parametrize(
    "known_hash",
    [
        f"sha256:{sha256(PAYLOAD)}",
        sha256(PAYLOAD),
        f"md5:{md5(PAYLOAD)}",
        f"SHA256:{sha256(PAYLOAD).upper()}",
    ],
)
def test_downloads_and_checks_hash(server, tmp_path, known_hash):
    server.routes["/m.onnx"] = (200, PAYLOAD, None)

    target = download.retrieve(
        server.url("/m.onnx"), known_hash, fname="m.onnx", path=str(tmp_path / "d")
    )

    assert target == str(tmp_path / "d" / "m.onnx")
    with open(target, "rb") as f:
        assert f.read() == PAYLOAD
    assert leftovers(tmp_path / "d") == []


def test_downloads_without_hash(server, tmp_path):
    server.routes["/m.onnx"] = (200, PAYLOAD, None)

    target = download.retrieve(
        server.url("/m.onnx"), None, fname="m.onnx", path=str(tmp_path)
    )

    with open(target, "rb") as f:
        assert f.read() == PAYLOAD


def test_existing_file_with_matching_hash_is_not_fetched(server, tmp_path):
    (tmp_path / "m.onnx").write_bytes(PAYLOAD)

    download.retrieve(
        server.url("/m.onnx"),
        f"sha256:{sha256(PAYLOAD)}",
        fname="m.onnx",
        path=str(tmp_path),
    )

    assert server.hits == []


def test_existing_file_is_kept_when_no_hash_is_given(server, tmp_path):
    (tmp_path / "m.onnx").write_bytes(b"whatever is there")

    download.retrieve(server.url("/m.onnx"), None, fname="m.onnx", path=str(tmp_path))

    assert server.hits == []
    assert (tmp_path / "m.onnx").read_bytes() == b"whatever is there"


def test_corrupted_file_is_downloaded_again(server, tmp_path):
    server.routes["/m.onnx"] = (200, PAYLOAD, None)
    (tmp_path / "m.onnx").write_bytes(b"corrupted")

    download.retrieve(
        server.url("/m.onnx"),
        f"sha256:{sha256(PAYLOAD)}",
        fname="m.onnx",
        path=str(tmp_path),
    )

    assert server.hits == ["/m.onnx"]
    assert (tmp_path / "m.onnx").read_bytes() == PAYLOAD
    assert leftovers(tmp_path) == []


def test_hash_mismatch_leaves_no_file(server, tmp_path):
    server.routes["/m.onnx"] = (200, b"tampered", None)

    with pytest.raises(ValueError, match="does not match the known hash"):
        download.retrieve(
            server.url("/m.onnx"),
            f"sha256:{sha256(PAYLOAD)}",
            fname="m.onnx",
            path=str(tmp_path),
        )

    assert not (tmp_path / "m.onnx").exists()
    assert leftovers(tmp_path) == []


def test_hash_mismatch_keeps_the_previous_file(server, tmp_path):
    """A failed re-download must not replace what was there with bad bytes."""
    server.routes["/m.onnx"] = (200, b"tampered", None)
    (tmp_path / "m.onnx").write_bytes(b"old")

    with pytest.raises(ValueError):
        download.retrieve(
            server.url("/m.onnx"),
            f"sha256:{sha256(PAYLOAD)}",
            fname="m.onnx",
            path=str(tmp_path),
        )

    assert (tmp_path / "m.onnx").read_bytes() == b"old"
    assert leftovers(tmp_path) == []


def test_truncated_download_is_rejected(server, tmp_path):
    server.routes["/m.onnx"] = (200, PAYLOAD[:100], len(PAYLOAD))

    with pytest.raises((OSError, http.client.HTTPException)):
        download.retrieve(
            server.url("/m.onnx"), None, fname="m.onnx", path=str(tmp_path)
        )

    assert not (tmp_path / "m.onnx").exists()
    assert leftovers(tmp_path) == []


def test_http_error_leaves_no_file(server, tmp_path):
    with pytest.raises(OSError):
        download.retrieve(
            server.url("/missing.onnx"),
            f"sha256:{sha256(PAYLOAD)}",
            fname="m.onnx",
            path=str(tmp_path),
        )

    assert not (tmp_path / "m.onnx").exists()
    assert leftovers(tmp_path) == []


def test_unknown_hash_algorithm_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unsupported hash algorithm"):
        download.retrieve(
            "http://127.0.0.1:1/m.onnx", "nope:abc", fname="m.onnx", path=str(tmp_path)
        )


@pytest.fixture
def cafile_used(monkeypatch):
    """Record the cafile `_ssl_context` hands to ssl."""
    seen = {}

    def fake_context(cafile=None):
        seen["cafile"] = cafile

    for name in ("REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "SSL_CERT_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(download.ssl, "create_default_context", fake_context)
    return seen


def test_ssl_uses_certifi_by_default(cafile_used):
    import certifi

    download._ssl_context()

    assert cafile_used["cafile"] == certifi.where()


@pytest.mark.parametrize("var", ["REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"])
def test_ssl_honours_requests_style_bundle(cafile_used, monkeypatch, var):
    monkeypatch.setenv(var, "/etc/my-ca.pem")

    download._ssl_context()

    assert cafile_used["cafile"] == "/etc/my-ca.pem"


def test_ssl_leaves_ssl_cert_file_to_python(cafile_used, monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", "/etc/my-ca.pem")

    download._ssl_context()

    # None lets ssl read SSL_CERT_FILE itself.
    assert cafile_used["cafile"] is None


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://host/x", "x.onnx"])
def test_only_http_urls_are_opened(url):
    with pytest.raises(ValueError, match="Only http and https"):
        download.open_url(url, headers={}, timeout=1)
