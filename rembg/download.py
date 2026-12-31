"""Fetch model files over HTTPS and check them against a known digest.

A small stand-in for `pooch.retrieve`, which is all rembg used pooch for. It
keeps the same call shape so the session classes only change their import.
"""

import contextlib
import hashlib
import os
import ssl
import sys
import tempfile
import urllib.request
from typing import IO, Any, Protocol

from tqdm import tqdm

_CHUNK_SIZE = 1024 * 1024
_TIMEOUT = 30


class _Hasher(Protocol):
    def update(self, data: bytes, /) -> object: ...


def _parse_hash(known_hash: str) -> tuple[str, str]:
    """Split `alg:digest` into its parts; a bare digest is SHA-256, as in pooch."""
    alg, sep, digest = known_hash.partition(":")
    if not sep:
        alg, digest = "sha256", alg

    alg = alg.lower()
    if alg not in hashlib.algorithms_available:
        raise ValueError(f"Unsupported hash algorithm: {alg}")

    return alg, digest.lower()


def _file_hash(path: str, alg: str) -> str:
    hasher = hashlib.new(alg)
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK_SIZE):
            hasher.update(chunk)
    return hasher.hexdigest()


def _ssl_context() -> ssl.SSLContext:
    """Verify against certifi's bundle unless the user points at their own.

    pooch went through requests, which ships certifi's CAs. Python's own default
    store is empty on some installs (python.org builds on macOS), so falling
    back to it would break downloads that used to work.
    """
    cafile = os.getenv("REQUESTS_CA_BUNDLE") or os.getenv("CURL_CA_BUNDLE")

    if cafile is None and os.getenv("SSL_CERT_FILE") is None:
        try:
            import certifi

            cafile = certifi.where()
        except ImportError:
            pass

    return ssl.create_default_context(cafile=cafile)


def _open(
    request: urllib.request.Request, timeout: float, context: ssl.SSLContext | None
) -> Any:
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=context))
    return opener.open(request, timeout=timeout)


def open_url(
    url: str,
    *,
    headers: dict[str, str],
    timeout: float,
    data: bytes | None = None,
    context: ssl.SSLContext | None = None,
) -> Any:
    """Open an HTTP(S) `url`, sending `data` as a POST body when given.

    urllib would also open file:// and other local schemes, so refuse them.
    """
    scheme, _, address = url.partition("://")
    if scheme == "https":
        request = urllib.request.Request(f"https://{address}", data, headers)
    elif scheme == "http":
        request = urllib.request.Request(f"http://{address}", data, headers)
    else:
        raise ValueError(f"Only http and https URLs can be opened: {url}")

    return _open(request, timeout, context)


def _fetch(
    url: str,
    out: IO[bytes],
    hasher: _Hasher | None,
    desc: str,
    progressbar: bool,
) -> None:
    with open_url(
        url,
        headers={"User-Agent": "rembg"},
        timeout=_TIMEOUT,
        context=_ssl_context(),
    ) as response:
        length = response.headers.get("Content-Length")
        total = int(length) if length and length.isdigit() else None
        received = 0

        with tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=desc,
            disable=not progressbar,
            file=sys.stderr,
        ) as bar:
            while chunk := response.read(_CHUNK_SIZE):
                out.write(chunk)
                if hasher is not None:
                    hasher.update(chunk)
                received += len(chunk)
                bar.update(len(chunk))

    if total is not None and received != total:
        raise OSError(
            f"Download of {url} ended early: got {received} of {total} bytes."
        )


def retrieve(
    url: str,
    known_hash: str | None,
    fname: str,
    path: str,
    progressbar: bool = True,
) -> str:
    """Return `path/fname`, downloading it from `url` if needed.

    An existing file is kept when it matches `known_hash` (or when no hash is
    given) and fetched again otherwise. The download goes to a temporary file in
    the same directory and only replaces the target once its digest checks out,
    so an interrupted or corrupted download never leaves a half-written model.
    """
    os.makedirs(path, exist_ok=True)
    target = os.path.join(path, fname)

    alg, digest = _parse_hash(known_hash) if known_hash else (None, None)

    if os.path.exists(target) and (alg is None or _file_hash(target, alg) == digest):
        return target

    if progressbar:
        print(f"Downloading data from '{url}' to file '{target}'.", file=sys.stderr)

    fd, tmp = tempfile.mkstemp(prefix=f".{fname}.", suffix=".part", dir=path)
    try:
        hasher = hashlib.new(alg) if alg else None
        with os.fdopen(fd, "wb") as out:
            _fetch(url, out, hasher, fname, progressbar)

        if hasher is not None and hasher.hexdigest() != digest:
            raise ValueError(
                f"{hasher.name.upper()} hash of downloaded file ({fname}) does not"
                f" match the known hash: expected {digest}, got {hasher.hexdigest()}."
                " The file may be corrupted or the download incomplete; try again."
            )

        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.remove(tmp)
        raise

    return target
