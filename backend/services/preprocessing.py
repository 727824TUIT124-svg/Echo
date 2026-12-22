import io
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.utils.config import (
    AUDIO_SAMPLE_RATE,
    FFMPEG_TIMEOUT_S,
    MAX_AUDIO_DURATION_S,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIDE,
)
from backend.utils.validation import ValidationError

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


def decode_audio_file(path: Path) -> np.ndarray:
    """
    Safely decode an audio file to mono float32 @ 16 kHz capped at MAX_AUDIO_DURATION_S.
    Matches the exact FFmpeg command used in original features.py, adding timeout and
    clear error handling.
    """
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path.resolve()),
        "-t",
        str(MAX_AUDIO_DURATION_S),
        "-ac",
        "1",
        "-ar",
        str(AUDIO_SAMPLE_RATE),
        "-f",
        "f32le",
        "-",
    ]
    try:
        raw = subprocess.check_output(cmd, stderr=subprocess.PIPE, timeout=FFMPEG_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        raise ValidationError("Audio decoding timed out.") from exc
    except FileNotFoundError as exc:
        raise RuntimeError("FFmpeg is not installed or missing from PATH.") from exc
    except subprocess.CalledProcessError as exc:
        raise ValidationError("Audio file could not be decoded. It may be corrupted or unsupported.") from exc

    if not raw or len(raw) % 4 != 0:
        raise ValidationError("Decoded audio stream is empty or malformed.")
    samples = np.frombuffer(raw, dtype="<f4")
    if not len(samples):
        raise ValidationError("Decoded audio contains zero samples.")
    return samples


def waveform_envelope(samples: np.ndarray, bins: int = 160) -> list[float]:
    if not len(samples):
        return []
    chunk = max(1, len(samples) // bins)
    vals: list[float] = []
    for i in range(0, min(len(samples), chunk * bins), chunk):
        seg = samples[i : i + chunk]
        vals.append(float(np.sqrt(np.mean(seg * seg))))
    peak = max(vals) if vals else 1.0
    if peak <= 0.0:
        return [0.0 for _ in vals]
    return [round(v / peak, 4) for v in vals]


def preprocess_image_bytes(data: bytes) -> tuple[np.ndarray, dict[str, int]]:
    """
    Validate and preprocess image bytes using the exact DINOv2 Small pipeline
    from original features.py (EXIF transpose, RGB, 224x224 bicubic, ImageNet norm).
    """
    try:
        with Image.open(io.BytesIO(data)) as img:
            w, h = img.size
            if w <= 0 or h <= 0:
                raise ValidationError("Image has invalid dimensions.")
            if w > MAX_IMAGE_SIDE or h > MAX_IMAGE_SIDE:
                raise ValidationError(
                    f"Image dimensions ({w}x{h}) exceed maximum side length of {MAX_IMAGE_SIDE}px."
                )
            if w * h > MAX_IMAGE_PIXELS:
                raise ValidationError("Image pixel count exceeds safety limit.")
            img.load()
            normalized = ImageOps.exif_transpose(img).convert("RGB").resize(
                (224, 224), Image.Resampling.BICUBIC
            )
    except ValidationError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise ValidationError("Image file is corrupted, unreadable, or exceeds pixel safety limits.") from exc

    arr = (np.asarray(normalized, dtype=np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    tensor = arr.transpose(2, 0, 1)[None].astype(np.float32)
    return tensor, {"width": int(w), "height": int(h)}
