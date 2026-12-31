import asyncio
import importlib
import io
import json
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

s_command = importlib.import_module("rembg.commands.s_command")


class FakeSession:
    def __init__(self, model_name, **kwargs):
        self.model_name = model_name
        self.kwargs = kwargs

    def predict(self, img, *args, **kwargs):
        return [Image.new("L", img.size, 255)]


@pytest.fixture
def png():
    buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def built():
    sessions = []

    def fake_new_session(model_name, **kwargs):
        session = FakeSession(model_name, **kwargs)
        sessions.append(session)
        return session

    with mock.patch.object(s_command, "new_session", fake_new_session):
        yield sessions


def make_client(*cli_args):
    captured = {}
    with mock.patch.object(
        s_command.uvicorn, "run", lambda app, **kw: captured.update(app=app)
    ):
        s_command.s_command.main(["--no-ui", *cli_args], standalone_mode=False)
    return TestClient(captured["app"], raise_server_exceptions=False)


def post(client, png, model="u2net", **params):
    return client.post(
        "/api/remove", params=params, data={"model": model}, files={"file": png}
    )


@pytest.mark.parametrize("model", ["atlascloud", "withoutbg"])
def test_remote_models_are_refused_by_default(png, built, model):
    """Cloud models would bill the server's own API key to any caller."""
    assert post(make_client(), png, model=model).status_code == 422
    assert built == []


@pytest.mark.parametrize("model", ["atlascloud", "withoutbg"])
def test_remote_models_can_be_enabled(png, built, model):
    client = make_client("--allow-remote-models")
    assert post(client, png, model=model).status_code == 200


def test_model_name_must_match_exactly(png, built):
    assert post(make_client(), png, model="zzz-u2net-zzz").status_code == 422


def test_session_cache_is_bounded(png, built):
    client = make_client("--max-sessions", "2")

    for name in ["a", "b", "c"]:
        extras = json.dumps({"model_path": name})
        assert post(client, png, extras=extras).status_code == 200

    # "a" was evicted, so asking for it again builds a new session.
    post(client, png, extras=json.dumps({"model_path": "a"}))
    assert [s.kwargs["model_path"] for s in built] == ["a", "b", "c", "a"]


@pytest.mark.parametrize("threads", [1, 2])
def test_threads_bounds_parallel_requests(png, threads):
    """Every image in progress is held in memory, so --threads has to bound them."""
    lock = threading.Lock()
    in_progress = 0
    counts = []

    class SlowSession(FakeSession):
        def predict(self, img, *args, **kwargs):
            nonlocal in_progress
            with lock:
                in_progress += 1
                counts.append(in_progress)
            time.sleep(0.1)
            with lock:
                in_progress -= 1
            return super().predict(img)

    sessions = mock.patch.object(s_command, "new_session", SlowSession)
    browser = mock.patch.object(s_command.webbrowser, "open")
    # As a context manager, the client runs the startup handler too.
    with (
        sessions,
        browser,
        make_client("--threads", str(threads)) as client,
        ThreadPoolExecutor(6) as pool,
    ):
        codes = list(pool.map(lambda _: post(client, png).status_code, range(6)))

    assert codes == [200] * 6
    assert max(counts) == threads


@pytest.mark.parametrize(
    "args, opened",
    [
        (["--no-ui"], []),
        ([], ["http://localhost:7000"]),
        (["--host", "192.168.1.5", "--port", "80"], ["http://192.168.1.5:80"]),
        (["--host", "::"], ["http://localhost:7000"]),
        (["--host", "::1"], ["http://[::1]:7000"]),
    ],
)
def test_browser_opens_the_ui_if_there_is_one(args, opened):
    """Without the UI, the page at / is only a 404."""
    captured = {}
    gradio = mock.MagicMock(mount_gradio_app=lambda app, *_, **__: app)
    run = mock.patch.object(
        s_command.uvicorn, "run", lambda app, **kw: captured.update(app=app)
    )
    open_page = mock.patch.object(s_command.webbrowser, "open")
    with mock.patch.dict(sys.modules, gradio=gradio), run, open_page as browser:
        s_command.s_command.main(args, standalone_mode=False)
        # As a context manager, the client runs the startup handler too.
        with TestClient(captured["app"]):
            pass
    assert [call.args[0] for call in browser.call_args_list] == opened


def test_predict_extras_reuse_the_cached_session(png, built):
    client = make_client()

    for i in range(5):
        extras = json.dumps({"sam_prompt": [{"type": "point", "data": [i, i]}]})
        assert post(client, png, extras=extras).status_code == 200

    assert len(built) == 1


@pytest.mark.parametrize(
    "extras",
    [
        '{"providers": ["CPUExecutionProvider"]}',
        '{"sess_opts": 1}',
        '{"session": 1}',
        '{"x": 1}',
        "not json",
        "[1, 2]",
    ],
)
def test_unsupported_extras_are_rejected(png, built, extras):
    assert post(make_client(), png, extras=extras).status_code == 400
    assert built == []


@pytest.mark.parametrize("bgc", ["abc", "1,2", "1,2,3,4,5", "0,0,0,256", "-1,0,0"])
def test_invalid_bgcolor_is_a_client_error(png, built, bgc):
    assert post(make_client(), png, bgc=bgc).status_code == 400


@pytest.mark.parametrize("bgc", ["255,255,255", "0,0,0,255"])
def test_valid_bgcolor_is_accepted(png, built, bgc):
    assert post(make_client(), png, bgc=bgc).status_code == 200


@pytest.mark.parametrize("where", ["data", "params"])
def test_upload_reads_bgcolor_and_extras(png, built, where):
    """Form fields work like the other options; the query string still works."""
    options = {"bgc": "255,0,0", "extras": json.dumps({"putalpha": True})}
    with mock.patch.object(s_command, "remove", return_value=png) as remove:
        response = make_client().post(
            "/api/remove", files={"file": png}, **{where: options}
        )

    assert response.status_code == 200
    assert remove.call_args.kwargs["bgcolor"] == (255, 0, 0, 255)
    assert remove.call_args.kwargs["putalpha"] is True


def test_erode_size_is_bounded(png, built):
    client = make_client()

    def remove(ae):
        data = {"model": "u2net", "a": "true", "ae": ae}
        return client.post("/api/remove", data=data, files={"file": png})

    assert remove("255").status_code == 200
    assert remove("100000").status_code == 422


@pytest.fixture
def small_upload_limit():
    with (
        mock.patch.object(s_command, "_MAX_IMAGE_BYTES", 1024),
        mock.patch.object(s_command, "_MAX_FORM_OVERHEAD_BYTES", 0),
    ):
        yield 1024


def test_upload_within_limit_is_accepted(png, built, small_upload_limit):
    assert post(make_client(), png).status_code == 200


def test_oversized_upload_is_rejected(built, small_upload_limit):
    big = b"\0" * (small_upload_limit * 2)
    r = make_client().post("/api/remove", data={"model": "u2net"}, files={"file": big})
    assert r.status_code == 413
    assert built == []


def test_oversized_chunked_upload_is_rejected(built, small_upload_limit):
    """A body without Content-Length is counted as it streams in."""

    def chunks():
        yield (
            b"--x\r\n"
            b'Content-Disposition: form-data; name="file"; filename="a.png"\r\n'
            b"Content-Type: image/png\r\n\r\n"
        )
        for _ in range(4):
            yield b"\0" * small_upload_limit
        yield b"\r\n--x--\r\n"

    r = make_client().post(
        "/api/remove",
        content=chunks(),
        headers={"Content-Type": "multipart/form-data; boundary=x"},
    )
    assert r.status_code == 413
    assert built == []


@pytest.fixture
def image_host():
    """A local web server. `image_host(body, send_length)` returns a URL whose body
    comes in two parts with a pause between them, like a photo over a network."""
    served = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body, send_length = served[self.path]
            self.send_response(200)
            if send_length:
                self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            middle = len(body) // 2
            self.wfile.write(body[:middle])
            time.sleep(0.1)
            self.wfile.write(body[middle:])

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def serve(body, send_length):
        served["/image"] = (body, send_length)
        return f"http://127.0.0.1:{httpd.server_address[1]}/image"

    # /api/remove refuses to fetch from internal addresses like this one.
    with mock.patch.object(s_command, "_is_blocked_ip", return_value=False):
        yield serve

    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize("send_length", [True, False])
def test_image_from_url_is_read_to_the_end(png, built, image_host, send_length):
    url = image_host(png, send_length)
    r = make_client().get("/api/remove", params={"url": url})
    assert r.status_code == 200
    assert Image.open(io.BytesIO(r.content)).size == (4, 4)


def test_oversized_image_from_url_is_rejected(built, image_host, small_upload_limit):
    """A body without Content-Length is counted as it streams in."""
    url = image_host(b"\0" * (small_upload_limit + 1), send_length=False)
    r = make_client().get("/api/remove", params={"url": url})
    assert r.status_code == 400
    assert r.json() == {"detail": "Image exceeds maximum size."}
    assert built == []


NOT_AN_IMAGE = "The file is not an image or its format is not supported."


@pytest.mark.parametrize("body", [b"<html>a web page</html>", b"<svg></svg>", b""])
def test_upload_of_another_file_is_a_client_error(built, body):
    r = post(make_client(), body)
    assert r.status_code == 400
    assert r.json() == {"detail": NOT_AN_IMAGE}


def test_url_of_a_web_page_is_a_client_error(built, image_host):
    url = image_host(b"<html>a page with the photo</html>", send_length=True)
    r = make_client().get("/api/remove", params={"url": url})
    assert r.status_code == 400
    assert r.json() == {"detail": NOT_AN_IMAGE}


def test_heic_upload_without_pillow_heif_says_what_is_missing(built):
    heic = b"\0\0\0\x18ftypheic" + b"\0" * 12
    with mock.patch("rembg.bg.register_heif_support", return_value=False):
        r = post(make_client(), heic)
    assert r.status_code == 400
    assert 'pip install "rembg[heif]"' in r.json()["detail"]


DAMAGED_IMAGE = "The image is damaged or its format is not supported."


def cut_in_half(image_format):
    """An image file that opens, but ends in the middle of its pixels."""
    buf = io.BytesIO()
    Image.effect_noise((256, 256), 50).save(buf, image_format)
    return buf.getvalue()[: buf.tell() // 2]


def png_with_a_broken_chunk():
    """Pillow raises SyntaxError, not OSError, for a chunk without a valid name."""
    buf = io.BytesIO()
    Image.effect_noise((512, 512), 50).save(buf, "PNG")
    start, first, second = buf.getvalue().split(b"IDAT", 2)
    return start + b"IDAT" + first + b"\0\0\0\0" + second


@pytest.mark.parametrize(
    "image",
    [cut_in_half("PNG"), cut_in_half("JPEG"), png_with_a_broken_chunk()],
    ids=["cut PNG", "cut JPEG", "broken PNG chunk"],
)
def test_upload_of_a_damaged_image_is_a_client_error(built, image):
    r = post(make_client(), image)
    assert r.status_code == 400
    assert r.json() == {"detail": DAMAGED_IMAGE}


def test_url_of_a_damaged_image_is_a_client_error(built, image_host):
    url = image_host(cut_in_half("JPEG"), send_length=True)
    r = make_client().get("/api/remove", params={"url": url})
    assert r.status_code == 400
    assert r.json() == {"detail": DAMAGED_IMAGE}


def test_os_error_with_an_intact_image_is_a_server_error(png, built):
    with mock.patch.object(FakeSession, "predict", side_effect=OSError("disk")) as p:
        assert post(make_client(), png).status_code == 500
    p.assert_called_once()


def test_pinned_resolver_handles_ipv6_literals(built):
    captured = {}

    class StopConnect(RuntimeError):
        pass

    def fake_connector(*, resolver):
        captured["resolver"] = resolver
        raise StopConnect

    with mock.patch.object(s_command.aiohttp, "TCPConnector", fake_connector):
        make_client().get(
            "/api/remove",
            params={"url": "http://[2606:4700:4700::1111]/image.png"},
        )

    resolver = captured["resolver"]
    results = asyncio.run(resolver.resolve("2606:4700:4700::1111", 80, socket.AF_INET))
    assert results == [
        {
            "hostname": "2606:4700:4700::1111",
            "host": "2606:4700:4700::1111",
            "port": 80,
            "family": socket.AF_INET6,
            "proto": 0,
            "flags": socket.AI_NUMERICHOST,
        }
    ]
    with pytest.raises(OSError, match="Blocked host"):
        asyncio.run(resolver.resolve("::1", 80, socket.AF_INET6))
