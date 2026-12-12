import io
import re
from pathlib import Path

from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_FILE_MB = 10
MAX_PIXELS = 25_000_000
MIN_SIDE = 32


def sanitize_filename(name: str) -> str:
    name = Path(str(name)).name
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return name or "upload"


def _check(fileobj, name: str, size_bytes: int) -> None:
    if Path(name).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {name}. Allowed: {sorted(ALLOWED_EXTENSIONS)}")
    if size_bytes > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"File too large (> {MAX_FILE_MB} MB): {name}")
    try:
        with Image.open(fileobj) as img:
            w, h = img.size  # reads header only
            if w * h > MAX_PIXELS:
                raise ValueError(f"Image too large ({w}x{h}): {name}")
            if min(w, h) < MIN_SIDE:
                raise ValueError(f"Image too small ({w}x{h}, min side {MIN_SIDE}): {name}")
            img.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Not a valid image: {name}") from exc


def validate_image_file(path) -> None:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"File not found: {path}")
    _check(path, path.name, path.stat().st_size)


def validate_image_bytes(data: bytes, filename: str) -> None:
    """For uploaded files (used later by the Streamlit UI)."""
    _check(io.BytesIO(data), filename, len(data))