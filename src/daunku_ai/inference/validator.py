"""Input image validation (MIME/format, size, dimensions, and integrity)."""

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional
from PIL import Image, UnidentifiedImageError


@dataclass
class ValidationOutcome:
    is_valid: bool
    image_rgb: Optional[Image.Image] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    format_name: Optional[str] = None


def validate_image_bytes(
    raw_bytes: bytes,
    filename: Optional[str] = None,
    allowed_formats: Iterable[str] = ("JPEG", "PNG"),
    allowed_extensions: Iterable[str] = (".jpg", ".jpeg", ".png"),
    max_file_size_bytes: int = 10 * 1024 * 1024,
    min_dimension_px: int = 64,
    max_dimension_px: int = 8192,
) -> ValidationOutcome:
    if not raw_bytes:
        return ValidationOutcome(
            is_valid=False,
            error_code="EMPTY_PAYLOAD",
            error_message="File gambar kosong (0 byte).",
        )

    if len(raw_bytes) > max_file_size_bytes:
        max_mb = max_file_size_bytes / (1024 * 1024)
        return ValidationOutcome(
            is_valid=False,
            error_code="FILE_TOO_LARGE",
            error_message=f"Ukuran file melebihi batas maksimal ({max_mb:.1f} MB).",
        )

    if filename:
        ext = Path(filename).suffix.lower()
        allowed_ext_set = {e.lower() for e in allowed_extensions}
        if ext and ext not in allowed_ext_set:
            return ValidationOutcome(
                is_valid=False,
                error_code="UNSUPPORTED_EXTENSION",
                error_message=f"Ekstensi file '{ext}' tidak didukung. Gunakan JPG/JPEG atau PNG.",
            )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw_bytes)) as im:
            fmt = (im.format or "").upper()
            allowed_fmt_set = {f.upper() for f in allowed_formats}
            if fmt not in allowed_fmt_set:
                return ValidationOutcome(
                    is_valid=False,
                    error_code="UNSUPPORTED_FORMAT",
                    error_message=f"Format gambar '{fmt or 'UNKNOWN'}' tidak didukung. Gunakan JPEG atau PNG.",
                )
            w, h = im.size
            if min(w, h) < min_dimension_px:
                return ValidationOutcome(
                    is_valid=False,
                    error_code="IMAGE_TOO_SMALL",
                    error_message=f"Resolusi gambar terlalu kecil ({w}x{h}px). Minimal {min_dimension_px}x{min_dimension_px}px.",
                    width=w,
                    height=h,
                    format_name=fmt,
                )
            if max(w, h) > max_dimension_px:
                return ValidationOutcome(
                    is_valid=False,
                    error_code="IMAGE_TOO_LARGE_DIMENSIONS",
                    error_message=f"Dimensi gambar terlalu besar ({w}x{h}px). Maksimal {max_dimension_px}px.",
                    width=w,
                    height=h,
                    format_name=fmt,
                )
            rgb_img = im.convert("RGB")
            return ValidationOutcome(
                is_valid=True,
                image_rgb=rgb_img,
                width=w,
                height=h,
                format_name=fmt,
            )
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return ValidationOutcome(
            is_valid=False,
            error_code="CORRUPT_OR_INVALID_IMAGE",
            error_message=f"File gambar rusak atau tidak dapat dibaca ({type(exc).__name__}).",
        )
