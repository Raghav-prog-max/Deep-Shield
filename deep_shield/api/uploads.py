"""One place for every rule about files that visitors send us.

All upload routes use ``limit_upload_rate`` (as a dependency) and ``save_upload``.
Settings are read per request, so tests and operators can change them through the environment:

  DEEPSHIELD_MAX_UPLOAD_MB     largest accepted file (default 200)
  DEEPSHIELD_IMAGE_ONLY        1 = refuse video (default 0)
  DEEPSHIELD_UPLOADS_PER_HOUR  uploads per client address per hour, 0 = no limit (default 20)
  DEEPSHIELD_MAX_QUEUED_JOBS   jobs waiting or running before we answer 503 (default 20)
  DEEPSHIELD_TRUST_PROXY       1 = read the client address from X-Forwarded-For (default 0)
  DEEPSHIELD_RETENTION_HOURS   results and evidence are deleted after this time (default 1)
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from pathlib import Path

from fastapi import HTTPException, Request, UploadFile
from PIL import Image

from deep_shield.engines.deepfake.media import IMAGE_EXT, VIDEO_EXT

MAX_IMAGE_PIXELS = 40_000_000      # a small file can decode to gigabytes; 40 MP covers phone photos
IMAGE_FORMATS = ("JPEG", "PNG", "BMP", "WEBP", "TIFF")     # iPhone multi-picture files open as JPEG
_WINDOW_SECONDS = 3600

_recent: dict[str, deque[float]] = {}
_lock = threading.Lock()


def image_only() -> bool:
    return os.getenv("DEEPSHIELD_IMAGE_ONLY", "0") == "1"


def max_upload_mb() -> int:
    return int(os.getenv("DEEPSHIELD_MAX_UPLOAD_MB", "200"))


def uploads_per_hour() -> int:
    return int(os.getenv("DEEPSHIELD_UPLOADS_PER_HOUR", "20"))


def max_queued_jobs() -> int:
    return int(os.getenv("DEEPSHIELD_MAX_QUEUED_JOBS", "20"))


def retention_hours() -> float:
    return float(os.getenv("DEEPSHIELD_RETENTION_HOURS", "1"))


def _client_address(request: Request) -> str:
    # The header is only believable when our own proxy adds it. The proxy appends the address it
    # saw, so the last entry is the trustworthy one; earlier entries are written by the client.
    forwarded = request.headers.get("x-forwarded-for", "")
    if os.getenv("DEEPSHIELD_TRUST_PROXY", "0") == "1" and forwarded:
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def reset_rate_limits() -> None:
    with _lock:
        _recent.clear()


def limit_upload_rate(request: Request) -> None:
    """Sliding one-hour window per client, kept in memory (the API runs as one process)."""
    limit = uploads_per_hour()
    if limit <= 0:
        return
    now = time.monotonic()
    address = _client_address(request)
    with _lock:
        for key in [k for k, times in _recent.items() if now - times[-1] > _WINDOW_SECONDS]:
            del _recent[key]
        times = _recent.setdefault(address, deque())
        while times and now - times[0] > _WINDOW_SECONDS:
            times.popleft()
        if len(times) >= limit:
            wait = int(_WINDOW_SECONDS - (now - times[0])) + 1
            raise HTTPException(429, f"Upload limit reached ({limit} per hour). Try again later.",
                                headers={"Retry-After": str(wait)})
        times.append(now)


def _check_content(path: Path, extension: str) -> None:
    """The extension is only a claim, so look at the bytes before any engine opens the file."""
    if extension in IMAGE_EXT:
        try:
            with Image.open(path, formats=IMAGE_FORMATS) as image:   # reads the header only
                width, height = image.size
        except Image.DecompressionBombError as exc:
            raise HTTPException(413, "Image has too many pixels") from exc
        except (OSError, ValueError, SyntaxError) as exc:
            raise HTTPException(415, "File content is not a supported image") from exc
        if width * height > MAX_IMAGE_PIXELS:
            raise HTTPException(413, f"Image exceeds {MAX_IMAGE_PIXELS // 1_000_000} megapixels")
        return
    with path.open("rb") as source:
        head = source.read(12)
    is_mp4_or_mov = head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip")
    is_avi = head[:4] == b"RIFF" and head[8:12] == b"AVI "
    is_mkv_or_webm = head[:4] == b"\x1a\x45\xdf\xa3"
    if not (is_mp4_or_mov or is_avi or is_mkv_or_webm):
        raise HTTPException(415, "File content is not a supported video")


def save_upload(file: UploadFile, folder: Path, stem: str, allowed: set[str] | None = None) -> tuple[Path, str]:
    """Check and store one upload. Returns (saved path, original file name).

    Raises 400 empty, 413 too large, 415 wrong type. A rejected file is never left on disk.
    """
    name = Path((file.filename or "upload").replace("\\", "/")).name
    extension = Path(name).suffix.lower()
    if image_only() and extension in VIDEO_EXT:
        raise HTTPException(415, "This server accepts images only. Run Deep Shield locally to analyse video.")
    if extension not in (allowed or IMAGE_EXT | VIDEO_EXT):
        raise HTTPException(415, f"Unsupported file type '{extension}'")

    limit_mb = max_upload_mb()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}{extension}"
    written = 0
    try:
        with path.open("wb") as output:
            while chunk := file.file.read(1 << 20):
                written += len(chunk)
                if written > limit_mb << 20:
                    raise HTTPException(413, f"File exceeds {limit_mb} MB limit")
                output.write(chunk)
        if not written:
            raise HTTPException(400, "Empty file")
        _check_content(path, extension)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    finally:
        file.file.close()
    return path, name
