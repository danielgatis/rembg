"""Optional image container support (HEIC/HEIF/AVIF) via pillow-heif."""

from typing import Optional

HEIF_EXTENSIONS = frozenset({".heic", ".heif", ".heics", ".heifs", ".hif", ".avif"})

# ISO Base Media File Format brands for HEIF/HEIC/AVIF containers (bytes 4..12).
_HEIF_BRANDS = frozenset(
    {
        b"heic",
        b"heix",
        b"hevc",
        b"hevx",
        b"heim",
        b"heis",
        b"hevm",
        b"hevs",
        b"mif1",
        b"msf1",
        b"avif",
        b"avis",
    }
)

_HEIF_AVAILABLE: Optional[bool] = None

HEIF_MISSING_MESSAGE = (
    "HEIC/HEIF/AVIF input detected, but pillow-heif is not installed. "
    'Install it with: pip install "rembg[heif]" '
    '(or: uv tool install --force "rembg[cpu,cli,heif]")'
)


def register_heif_support() -> bool:
    """Register pillow-heif with Pillow if installed.

    Returns True when pillow-heif is available and registered, False otherwise.
    The result is cached after the first check.
    """
    global _HEIF_AVAILABLE
    if _HEIF_AVAILABLE is not None:
        return _HEIF_AVAILABLE

    try:
        import pillow_heif  # type: ignore[import-untyped]

        pillow_heif.register_heif_opener()
        _HEIF_AVAILABLE = True
    except ImportError:
        _HEIF_AVAILABLE = False

    return _HEIF_AVAILABLE


def reset_heif_cache() -> None:
    """Reset the cached pillow-heif availability check (primarily for tests)."""
    global _HEIF_AVAILABLE
    _HEIF_AVAILABLE = None


def is_heif_bytes(data: bytes) -> bool:
    """Return True if `data` begins with an ISO BMFF ftyp box for HEIF/HEIC/AVIF."""
    return len(data) >= 12 and data[4:8] == b"ftyp" and data[8:12] in _HEIF_BRANDS


def is_heif_extension(filename: str) -> bool:
    """Return True if `filename` has a known HEIF/HEIC/AVIF extension."""
    dot = filename.rfind(".")
    if dot == -1:
        return False
    return filename[dot:].lower() in HEIF_EXTENSIONS
