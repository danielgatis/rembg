import contextlib
import importlib
import io
import ipaddress
import json
import os
import re
import socket
import threading
import webbrowser
from collections import OrderedDict
from typing import Annotated, Any
from urllib.parse import urljoin, urlparse

import aiohttp
import click
import numpy as np
import uvicorn
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from starlette.responses import PlainTextResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .. import __version__
from ..bg import remove
from ..image_formats import HEIF_MISSING_MESSAGE
from ..session_factory import new_session
from ..sessions import sessions_names, sessions_names_no_credentials
from ..sessions.base import BaseSession

# 0.0.0.0: by default, the server can be reached from other computers.
_ALL_INTERFACES = str(ipaddress.IPv4Address(socket.INADDR_ANY))

_PROXY_ENV_VARS = (
    "ALL_PROXY",
    "all_proxy",
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
)


def _fix_bare_socks_proxy_scheme() -> None:
    """Rewrite a bare `socks://` proxy env var to `socks5://`.

    httpx (pulled in by gradio) only accepts `socks5`/`socks5h` proxy
    schemes and raises `ValueError: Unknown scheme for proxy URL` on
    `socks://`, which crashes `import gradio` before the server even
    starts. Many proxy tools (e.g. Clash) export `socks://` by default,
    so normalize it instead of letting the import blow up.
    """
    for name in _PROXY_ENV_VARS:
        value = os.environ.get(name)
        if value and value.startswith("socks://"):
            os.environ[name] = "socks5://" + value[len("socks://") :]


def _server_url(host: str, port: int) -> str:
    """Return the address at which a browser on this computer reaches the server."""
    with contextlib.suppress(ValueError):  # a host name, not an IP address
        if ipaddress.ip_address(host).is_unspecified:  # listens on every address
            host = "localhost"
    if ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{port}"


def _unwrap_ipv6(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Return the IPv4 address embedded in an IPv6 transition address.

    6to4 (`2002::/16`), NAT64 (`64:ff9b::/96`), Teredo and IPv4-mapped
    addresses all carry an IPv4 address inside them. Whether the wrapper
    itself is classified as private depends on the interpreter: on
    Python 3.11.9, `2002:c0a8:0101::` reports `is_private=False` even though
    it embeds 192.168.1.1, so checking only the outer address lets a request
    through to an internal host. Unwrap first, then classify.
    """
    if not isinstance(ip, ipaddress.IPv6Address):
        return ip

    if ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    if ip.sixtofour is not None:
        return ip.sixtofour
    if ip.teredo is not None:
        # (server, client); the client is the address traffic reaches.
        return ip.teredo[1]
    if ip in ipaddress.ip_network("64:ff9b::/96"):
        return ipaddress.ip_address(int(ip) & 0xFFFFFFFF)

    return ip


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    def blocked(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
        return bool(
            addr.is_private
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_reserved
            or addr.is_multicast
            or addr.is_unspecified
        )

    # Both the wrapper and what it embeds have to be public. Note that some
    # interpreters already classify whole transition ranges (6to4, NAT64) as
    # private, so those are refused outright rather than by their payload --
    # acceptable, as 6to4 is deprecated (RFC 7526) and NAT64 is operator-local.
    return blocked(ip) or blocked(_unwrap_ipv6(ip))


# Extras a remote caller may pass. Anything else (`providers`, `sess_opts`,
# `session`, ...) reaches internals the caller has no business choosing.
# Session extras pick which session is built, so they are part of its cache key;
# predict extras only steer a single call and must not build a new session.
_SESSION_EXTRAS = frozenset(
    {
        "model_path",
        "sam_model",
        "sam_quant",
        "api_key",
        "model",
        "timeout",
        "poll_timeout",
    }
)
_PREDICT_EXTRAS = frozenset(
    {"sam_prompt", "cc", "cloth_category", "vitmatte_model", "putalpha"}
)


def _parse_extras(raw: str | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split the caller's JSON extras into (session kwargs, predict kwargs).

    Raises ValueError on malformed JSON or on a key outside the allowlist.
    """
    if not raw:
        return {}, {}

    try:
        extras = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError("extras must be valid JSON.") from e

    if not isinstance(extras, dict):
        raise ValueError("extras must be a JSON object.")

    unknown = set(extras) - _SESSION_EXTRAS - _PREDICT_EXTRAS
    if unknown:
        raise ValueError(
            f"Unsupported extras: {', '.join(sorted(unknown))}. "
            f"Allowed: {', '.join(sorted(_SESSION_EXTRAS | _PREDICT_EXTRAS))}."
        )

    session_kwargs = {k: v for k, v in extras.items() if k in _SESSION_EXTRAS}
    predict_kwargs = {k: v for k, v in extras.items() if k in _PREDICT_EXTRAS}
    return session_kwargs, predict_kwargs


def _parse_bgcolor(raw: str | None) -> tuple[int, int, int, int] | None:
    """Parse `r,g,b` or `r,g,b,a` into RGBA, raising ValueError on anything else.

    A missing alpha means opaque, as Pillow does for a 3-tuple RGBA color.
    """
    if not raw:
        return None

    try:
        color = tuple(int(part) for part in raw.split(","))
    except ValueError as e:
        raise ValueError(
            "bgc must be comma separated integers, e.g. 255,255,255,255."
        ) from e

    if len(color) not in (3, 4) or not all(0 <= c <= 255 for c in color):
        raise ValueError("bgc must have 3 or 4 values between 0 and 255.")

    r, g, b, *alpha = color
    return (r, g, b, alpha[0] if alpha else 255)


def _is_unreadable_image(content: bytes) -> bool:
    """Whether Pillow fails to read the pixels of `content`."""
    try:
        with Image.open(io.BytesIO(content)) as img:
            img.load()
    except (OSError, SyntaxError):  # SyntaxError: a broken PNG chunk
        return True
    return False


# Largest image accepted, whether uploaded or fetched from a URL.
_MAX_IMAGE_BYTES = 50 * 1024 * 1024
# Room for the multipart boundaries and the form fields around the file.
_MAX_FORM_OVERHEAD_BYTES = 1024 * 1024


class _BodyTooLarge(Exception):
    pass


class _LimitUploadSize:
    """Reject POST bodies to `path` larger than `max_bytes` with a 413.

    The multipart parser reads the whole body before the endpoint runs, so the
    limit has to be enforced while the body streams in. Content-Length is
    checked up front, and the received bytes are counted for chunked bodies
    that do not declare one.
    """

    def __init__(self, app: ASGIApp, path: str, max_bytes: int) -> None:
        self.app = app
        self.path = path
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] != self.path
        ):
            await self.app(scope, receive, send)
            return

        too_large = PlainTextResponse("Image exceeds maximum size.", status_code=413)

        content_length = dict(scope["headers"]).get(b"content-length", b"")
        if content_length.isdigit() and int(content_length) > self.max_bytes:
            await too_large(scope, receive, send)
            return

        received = 0
        exceeded = False

        async def limited_receive() -> Message:
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    exceeded = True
                    raise _BodyTooLarge()
            return message

        # FastAPI turns any error raised while parsing the form into a 400, so
        # the exception never reaches this middleware. Drop whatever response
        # the app produces once the limit is hit and answer 413 instead.
        async def guarded_send(message: Message) -> None:
            if not exceeded:
                await send(message)

        with contextlib.suppress(_BodyTooLarge):
            await self.app(scope, limited_receive, guarded_send)

        if exceeded:
            await too_large(scope, receive, send)


class _PendingBuild:
    """A session being built, shared by every request that asks for its key."""

    def __init__(self) -> None:
        self.done = threading.Event()
        self.session: BaseSession | None = None
        self.error: BaseException | None = None


class _SessionCache:
    """A bounded LRU of sessions.

    Every distinct set of session extras builds a new model in memory, so an
    unbounded cache lets any caller exhaust RAM by varying them. Bounding the
    cache is not enough on its own: builds run outside the lock, and eviction
    only happens once a build finishes. So concurrent requests for the same key
    share a single build, and at most `max_size` builds run at once. Memory held
    by sessions is then bounded by `max_size` cached plus `max_size` in flight.
    """

    def __init__(self, max_size: int) -> None:
        self.max_size = max(1, max_size)
        self._sessions: OrderedDict[tuple[str, str], BaseSession] = OrderedDict()
        self._pending: dict[tuple[str, str], _PendingBuild] = {}
        self._lock = threading.Lock()
        self._builds = threading.BoundedSemaphore(self.max_size)

    def get(self, model: str, session_kwargs: dict[str, Any]) -> BaseSession:
        key = (model, json.dumps(session_kwargs, sort_keys=True, default=str))

        with self._lock:
            session = self._sessions.get(key)
            if session is not None:
                self._sessions.move_to_end(key)
                return session

            pending = self._pending.get(key)
            owner = pending is None
            if pending is None:
                pending = self._pending[key] = _PendingBuild()

        if not owner:
            pending.done.wait()
            if pending.error is not None:
                raise pending.error
            if pending.session is None:
                raise RuntimeError("The session build ended without a result.")
            return pending.session

        # Built outside the lock: loading a model can take seconds and must not
        # stall requests for sessions that are already cached.
        try:
            with self._builds:
                session = new_session(model, **session_kwargs)
        except BaseException as e:
            pending.error = e
            raise
        else:
            pending.session = session
            with self._lock:
                self._sessions[key] = session
                self._sessions.move_to_end(key)
                while len(self._sessions) > self.max_size:
                    self._sessions.popitem(last=False)
        finally:
            # A failed build is not cached, so the next request retries it.
            with self._lock:
                self._pending.pop(key, None)
            pending.done.set()

        return session


@click.command(
    name="s",
    help="for a http server",
)
@click.option(
    "-p",
    "--port",
    default=7000,
    type=int,
    show_default=True,
    help="port",
)
@click.option(
    "-h",
    "--host",
    default=_ALL_INTERFACES,
    type=str,
    show_default=True,
    help="host",
)
@click.option(
    "-l",
    "--log_level",
    default="info",
    type=str,
    show_default=True,
    help="log level",
)
@click.option(
    "-t",
    "--threads",
    default=None,
    type=click.IntRange(min=1),
    show_default=True,
    help="number of worker threads",
)
@click.option(
    "--no-ui",
    is_flag=True,
    default=False,
    show_default=True,
    help="disable the Gradio UI (reduces idle CPU usage)",
)
@click.option(
    "--allow-remote-models",
    is_flag=True,
    default=False,
    show_default=True,
    help="also serve cloud models (e.g. atlascloud, withoutbg); requests without "
    "their own api_key are billed to this server's API key environment variables",
)
@click.option(
    "--max-sessions",
    default=8,
    type=click.IntRange(min=1),
    show_default=True,
    help="maximum number of models kept loaded in memory",
)
def s_command(
    port: int,
    host: str,
    log_level: str,
    threads: int,
    no_ui: bool,
    allow_remote_models: bool,
    max_sessions: int,
) -> None:
    """
    Command-line interface for running the FastAPI web server.

    This function starts the FastAPI web server with the specified port and log level.
    If the number of worker threads is specified, it sets the thread limiter
    accordingly.
    """
    sessions = _SessionCache(max_sessions)
    url = _server_url(host, port)

    # Cloud models fall back to the API key in this server's environment, so
    # serving them by default would let anyone reaching the port spend it.
    model_names = (
        sessions_names if allow_remote_models else sessions_names_no_credentials
    )
    model_regex = r"^(" + "|".join(re.escape(n) for n in model_names) + r")$"
    tags_metadata = [
        {
            "name": "Background Removal",
            "description": "Endpoints that perform background removal with "
            "different image sources.",
            "externalDocs": {
                "description": "GitHub Source",
                "url": "https://github.com/danielgatis/rembg",
            },
        },
    ]
    app = FastAPI(
        title="Rembg",
        description="Rembg is a tool to remove images background. That is it.",
        version=__version__,
        contact={
            "name": "Daniel Gatis",
            "url": "https://github.com/danielgatis",
            "email": "danielgatis@gmail.com",
        },
        license_info={
            "name": "MIT License",
            "url": "https://github.com/danielgatis/rembg/blob/main/LICENSE.txt",
        },
        openapi_tags=tags_metadata,
        docs_url="/api",
    )

    app.add_middleware(
        _LimitUploadSize,
        path="/api/remove",
        max_bytes=_MAX_IMAGE_BYTES + _MAX_FORM_OVERHEAD_BYTES,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_credentials=False,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    class CommonQueryParams:
        def __init__(
            self,
            model: str = Query(
                description="Model to use when processing image",
                pattern=model_regex,
                default="bria-rmbg",
            ),
            a: bool = Query(default=False, description="Enable Alpha Matting"),
            af: int = Query(
                default=240,
                ge=0,
                le=255,
                description="Alpha Matting (Foreground Threshold)",
            ),
            ab: int = Query(
                default=10,
                ge=0,
                le=255,
                description="Alpha Matting (Background Threshold)",
            ),
            ae: int = Query(
                default=10,
                ge=0,
                le=255,
                description="Alpha Matting (Erode Structure Size)",
            ),
            om: bool = Query(default=False, description="Only Mask"),
            ppm: bool = Query(default=False, description="Post Process Mask"),
            dc: bool = Query(default=False, description="Decontaminate Edges"),
            vm: bool = Query(default=False, description="Refine Edges with ViTMatte"),
            bgc: str | None = Query(default=None, description="Background Color"),
            extras: str | None = Query(
                default=None, description="Extra parameters as JSON"
            ),
        ) -> None:
            self.model = model
            self.a = a
            self.af = af
            self.ab = ab
            self.ae = ae
            self.om = om
            self.ppm = ppm
            self.dc = dc
            self.vm = vm
            self.extras = extras
            try:
                self.bgc = _parse_bgcolor(bgc)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e

    class CommonQueryPostParams:
        def __init__(
            self,
            model: str = Form(
                description="Model to use when processing image",
                pattern=model_regex,
                default="bria-rmbg",
            ),
            a: bool = Form(default=False, description="Enable Alpha Matting"),
            af: int = Form(
                default=240,
                ge=0,
                le=255,
                description="Alpha Matting (Foreground Threshold)",
            ),
            ab: int = Form(
                default=10,
                ge=0,
                le=255,
                description="Alpha Matting (Background Threshold)",
            ),
            ae: int = Form(
                default=10,
                ge=0,
                le=255,
                description="Alpha Matting (Erode Structure Size)",
            ),
            om: bool = Form(default=False, description="Only Mask"),
            ppm: bool = Form(default=False, description="Post Process Mask"),
            dc: bool = Form(default=False, description="Decontaminate Edges"),
            vm: bool = Form(default=False, description="Refine Edges with ViTMatte"),
            bgc: str | None = Form(default=None, description="Background Color"),
            extras: str | None = Form(
                default=None, description="Extra parameters as JSON"
            ),
            # These two used to be read only from the query string.
            query_bgc: str | None = Query(
                default=None, alias="bgc", include_in_schema=False
            ),
            query_extras: str | None = Query(
                default=None, alias="extras", include_in_schema=False
            ),
        ) -> None:
            self.model = model
            self.a = a
            self.af = af
            self.ab = ab
            self.ae = ae
            self.om = om
            self.ppm = ppm
            self.dc = dc
            self.vm = vm
            self.extras = extras or query_extras
            try:
                self.bgc = _parse_bgcolor(bgc or query_bgc)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e)) from e

    def im_without_bg(
        content: bytes, commons: CommonQueryParams | CommonQueryPostParams
    ) -> Response:
        try:
            session_kwargs, predict_kwargs = _parse_extras(commons.extras)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        # Session extras are part of the key: a session built with one caller's
        # api_key or model_path must not be handed to a request that passed another.
        session = sessions.get(commons.model, session_kwargs)
        kwargs = {**session_kwargs, **predict_kwargs}

        try:
            cutout = remove(
                content,
                session=session,
                alpha_matting=commons.a,
                alpha_matting_foreground_threshold=commons.af,
                alpha_matting_background_threshold=commons.ab,
                alpha_matting_erode_size=commons.ae,
                only_mask=commons.om,
                post_process_mask=commons.ppm,
                decontaminate=commons.dc,
                vitmatte=commons.vm,
                bgcolor=commons.bgc,
                **kwargs,
            )
        except UnidentifiedImageError as e:
            # Pillow's own message only names a temporary buffer.
            detail = str(e)
            if detail != HEIF_MISSING_MESSAGE:
                detail = "The file is not an image or its format is not supported."
            raise HTTPException(status_code=400, detail=detail) from e
        except (OSError, SyntaxError) as e:
            # The model can raise these too, and that is not the caller's fault.
            if not _is_unreadable_image(content):
                raise
            raise HTTPException(
                status_code=400,
                detail="The image is damaged or its format is not supported.",
            ) from e

        return Response(cutout, media_type="image/png")

    @app.on_event("startup")
    def startup() -> None:
        # Without the UI there is no page at / to show.
        if not no_ui:
            with contextlib.suppress(Exception):
                webbrowser.open(url)

        if threads is not None:
            from anyio.to_thread import current_default_thread_limiter

            current_default_thread_limiter().total_tokens = threads

    def _resolve_public_ips(host: str) -> list[str]:
        """Resolve a hostname to IPs, rejecting the request if any resolved
        address is private/internal. Returns the safe IPs so the caller can
        pin the connection to them and avoid DNS-rebinding (resolve twice)."""
        try:
            resolved = socket.getaddrinfo(host, None)
        except Exception as e:
            raise ValueError("Could not resolve hostname.") from e

        ips: list[str] = []
        for item in resolved:
            addr = str(item[4][0])
            ip = ipaddress.ip_address(addr)
            if _is_blocked_ip(ip):
                raise ValueError(
                    "Requests to private/internal addresses are not allowed."
                )
            ips.append(addr)

        if not ips:
            raise ValueError("Could not resolve hostname.")
        return ips

    def _validate_url(url: str) -> list[str]:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError("Only http and https URLs are allowed.")
        if not parsed.hostname:
            raise ValueError("Invalid URL: missing hostname.")
        # If the host is a literal IP, validate it directly; otherwise resolve
        # and validate every address it maps to.
        try:
            ip = ipaddress.ip_address(parsed.hostname)
            if _is_blocked_ip(ip):
                raise ValueError(
                    "Requests to private/internal addresses are not allowed."
                )
            return [parsed.hostname]
        except ValueError as e:
            if "does not appear to be" not in str(e):
                raise
        return _resolve_public_ips(parsed.hostname)

    @app.get(
        path="/api/remove",
        tags=["Background Removal"],
        summary="Remove from URL",
        description="Removes the background from an image obtained by "
        "retrieving an URL.",
    )
    async def get_index(
        url: Annotated[
            str, Query(description="URL of the image that has to be processed.")
        ],
        commons: Annotated[CommonQueryParams, Depends()],
    ) -> Response:
        try:
            _validate_url(url)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        max_bytes = _MAX_IMAGE_BYTES

        # Pin every connection to an already-validated IP so aiohttp cannot
        # re-resolve the hostname to a private address (DNS rebinding).
        class _PinnedResolver(aiohttp.abc.AbstractResolver):
            async def resolve(
                self,
                host: str,
                port: int = 0,
                family: socket.AddressFamily = socket.AF_INET,
            ) -> list[aiohttp.abc.ResolveResult]:
                target_host = (
                    f"[{host}]" if ":" in host and not host.startswith("[") else host
                )
                try:
                    ips = _validate_url(f"http://{target_host}")
                except ValueError as e:
                    raise OSError(f"Blocked host: {host}") from e
                return [
                    {
                        "hostname": host,
                        "host": ip,
                        "port": port,
                        "family": (
                            socket.AF_INET6
                            if ipaddress.ip_address(ip).version == 6
                            else socket.AF_INET
                        ),
                        "proto": 0,
                        "flags": socket.AI_NUMERICHOST,
                    }
                    for ip in ips
                ]

            async def close(self) -> None:
                pass

        connector = aiohttp.TCPConnector(resolver=_PinnedResolver())
        async with aiohttp.ClientSession(connector=connector) as session:
            current_url = url
            for _ in range(5):
                async with session.get(current_url, allow_redirects=False) as response:
                    if response.status in (301, 302, 303, 307, 308):
                        location = response.headers.get("Location")
                        if not location:
                            raise HTTPException(
                                status_code=400,
                                detail="Redirect without Location header.",
                            )
                        current_url = urljoin(current_url, location)
                        try:
                            _validate_url(current_url)
                        except ValueError as e:
                            raise HTTPException(status_code=400, detail=str(e)) from e
                        continue

                    if response.content_length and response.content_length > max_bytes:
                        raise HTTPException(
                            status_code=400, detail="Image exceeds maximum size."
                        )

                    # content.read(n) returns as soon as any data has arrived, so
                    # one call gets only the first part of most images.
                    file = bytearray()
                    async for chunk in response.content.iter_any():
                        file += chunk
                        if len(file) > max_bytes:
                            raise HTTPException(
                                status_code=400, detail="Image exceeds maximum size."
                            )
                    return await run_in_threadpool(im_without_bg, bytes(file), commons)

            raise HTTPException(status_code=400, detail="Too many redirects.")

    @app.post(
        path="/api/remove",
        tags=["Background Removal"],
        summary="Remove from Stream",
        description="Removes the background from an image sent within the "
        "request itself.",
    )
    async def post_index(
        file: Annotated[
            bytes,
            File(description="Image file (byte stream) that has to be processed."),
        ],
        commons: Annotated[CommonQueryPostParams, Depends()],
    ) -> Response:
        return await run_in_threadpool(im_without_bg, file, commons)

    def gr_app(app: FastAPI) -> FastAPI:
        _fix_bare_socks_proxy_scheme()
        import gradio as gr

        def inference(
            input_image: Image.Image, model: str, *args: Any
        ) -> bytes | Image.Image | np.ndarray:
            a, af, ab, ae, om, ppm, dc, vm, cmd_args = args

            kwargs = {
                "alpha_matting": a,
                "alpha_matting_foreground_threshold": af,
                "alpha_matting_background_threshold": ab,
                "alpha_matting_erode_size": ae,
                "only_mask": om,
                "post_process_mask": ppm,
                "decontaminate": dc,
                "vitmatte": vm,
            }

            # The dropdown is only a hint: Gradio's API accepts any value here.
            if model not in model_names:
                raise gr.Error(f"Unsupported model: {model}")

            try:
                session_kwargs, predict_kwargs = _parse_extras(cmd_args)
            except ValueError as e:
                raise gr.Error(str(e)) from e

            kwargs.update(session_kwargs)
            kwargs.update(predict_kwargs)
            kwargs["session"] = sessions.get(model, session_kwargs)

            return remove(input_image, **kwargs)

        interface = gr.Interface(
            inference,
            [
                # Gradio converts uploads to RGB by default, which drops transparency
                # and turns 16-bit grayscale white. remove() handles every mode.
                gr.components.Image(type="pil", image_mode=None, label="Input"),
                gr.components.Dropdown(model_names, value="bria-rmbg", label="Models"),
                gr.components.Checkbox(value=True, label="Alpha matting"),
                gr.components.Slider(
                    value=240, minimum=0, maximum=255, label="Foreground threshold"
                ),
                gr.components.Slider(
                    value=10, minimum=0, maximum=255, label="Background threshold"
                ),
                gr.components.Slider(
                    value=40, minimum=0, maximum=255, label="Erosion size"
                ),
                gr.components.Checkbox(value=False, label="Only mask"),
                gr.components.Checkbox(value=True, label="Post process mask"),
                gr.components.Checkbox(value=False, label="Decontaminate edges"),
                gr.components.Checkbox(value=False, label="ViTMatte edge refinement"),
                gr.components.Textbox(label="Arguments"),
            ],
            gr.components.Image(type="pil", label="Output"),
            concurrency_limit=3,
            analytics_enabled=False,
        )

        app = gr.mount_gradio_app(app, interface, path="/")
        return app

    # Load it before accepting requests, so that the first one that needs matting
    # does not wait for numba to compile it.
    importlib.import_module("pymatting")

    print(f"To access the API documentation, go to {url}/api")
    if not no_ui:
        print(f"To access the UI, go to {url}")

    uvicorn.run(
        app if no_ui else gr_app(app), host=host, port=port, log_level=log_level
    )
