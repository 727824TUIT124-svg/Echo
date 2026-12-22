import math
from pathlib import Path
from typing import Any

from backend.utils.config import (
    AUDIO_EXTS,
    FROG_FEATURE_COUNT,
    IMAGE_EXTS,
    MAX_AUDIO_BYTES,
    MAX_IMAGE_BYTES,
    MAX_PREDICTION_LIMIT,
)


class ValidationError(ValueError):
    """Raised when incoming API payloads fail validation."""


def safe_filename(raw_name: str | None) -> str:
    """Strip directory traversal components and return a safe basename."""
    if not raw_name:
        return "upload"
    cleaned = raw_name.replace("\\", "/").split("/")[-1].strip()
    return cleaned or "upload"


def detect_extension(filename: str) -> str:
    return Path(safe_filename(filename)).suffix.lower()


def _matches_audio_magic(data: bytes, ext: str) -> bool:
    if len(data) < 12:
        return False
    head = data[:16]
    if ext == ".wav":
        return head[:4] == b"RIFF" and head[8:12] == b"WAVE"
    if ext == ".flac":
        return head[:4] == b"fLaC"
    if ext == ".ogg":
        return head[:4] == b"OggS"
    if ext == ".mp3":
        return head[:3] == b"ID3" or (head[0] == 0xFF and (head[1] & 0xE0) == 0xE0)
    if ext == ".m4a":
        return b"ftyp" in head[4:12]
    return False


def _matches_image_magic(data: bytes, ext: str) -> bool:
    if len(data) < 12:
        return False
    head = data[:16]
    if ext in (".jpg", ".jpeg"):
        return head[:3] == b"\xff\xd8\xff"
    if ext == ".png":
        return head[:8] == b"\x89PNG\r\n\x1a\n"
    if ext == ".webp":
        return head[:4] == b"RIFF" and head[8:12] == b"WEBP"
    if ext == ".bmp":
        return head[:2] == b"BM"
    return False


def validate_audio_upload(filename: str, data: bytes, content_type: str | None = None) -> tuple[str, str]:
    name = safe_filename(filename)
    ext = detect_extension(name)
    if ext not in AUDIO_EXTS:
        raise ValidationError(f"Unsupported audio format '{ext or 'unknown'}'. Allowed: {sorted(AUDIO_EXTS)}")
    if not data:
        raise ValidationError("Uploaded audio file is empty.")
    if len(data) > MAX_AUDIO_BYTES:
        raise ValidationError(f"Audio file exceeds maximum size of {MAX_AUDIO_BYTES // (1024 * 1024)} MB.")
    if content_type and content_type not in ("application/octet-stream", "video/mp4") and not content_type.startswith("audio/"):
        raise ValidationError(f"Unexpected MIME type '{content_type}' for audio upload.")
    if not _matches_audio_magic(data, ext):
        raise ValidationError(f"File signature does not match declared audio format '{ext}'.")
    return name, ext


def validate_image_upload(filename: str, data: bytes, content_type: str | None = None) -> tuple[str, str]:
    name = safe_filename(filename)
    ext = detect_extension(name)
    if ext not in IMAGE_EXTS:
        raise ValidationError(f"Unsupported image format '{ext or 'unknown'}'. Allowed: {sorted(IMAGE_EXTS)}")
    if not data:
        raise ValidationError("Uploaded image file is empty.")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValidationError(f"Image file exceeds maximum size of {MAX_IMAGE_BYTES // (1024 * 1024)} MB.")
    if content_type and content_type != "application/octet-stream" and not content_type.startswith("image/"):
        raise ValidationError(f"Unexpected MIME type '{content_type}' for image upload.")
    if not _matches_image_magic(data, ext):
        raise ValidationError(f"File signature does not match declared image format '{ext}'.")
    return name, ext


def validate_limit(raw_limit: str | None, default: int = 200) -> int:
    if raw_limit is None or raw_limit == "":
        return default
    try:
        val = int(raw_limit)
    except ValueError as exc:
        raise ValidationError("Query parameter 'limit' must be an integer.") from exc
    if val < 1 or val > MAX_PREDICTION_LIMIT:
        raise ValidationError(f"Query parameter 'limit' must be between 1 and {MAX_PREDICTION_LIMIT}.")
    return val


def validate_frog_features(payload: Any) -> list[float]:
    if not isinstance(payload, dict) or "features" not in payload:
        raise ValidationError("JSON body must contain a 'features' list of 22 numeric UCI MFCC values.")
    feats = payload["features"]
    if not isinstance(feats, list):
        raise ValidationError("'features' must be a JSON array of numbers.")
    if len(feats) != FROG_FEATURE_COUNT:
        raise ValidationError(
            f"Expected exactly {FROG_FEATURE_COUNT} ordered frog MFCC features, got {len(feats)}."
        )
    out: list[float] = []
    for idx, value in enumerate(feats):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError(f"Feature at index {idx} must be a finite number.")
        fval = float(value)
        if not math.isfinite(fval):
            raise ValidationError(f"Feature at index {idx} must be finite (not NaN or Infinity).")
        out.append(fval)
    return out
