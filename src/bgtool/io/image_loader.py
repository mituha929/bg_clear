"""Safe image loading and EXIF/color-mode normalization for bgtool."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from bgtool.core.contracts import (
    DiagnosticWarning,
    ImageDocument,
    ImageIOService,
    UnsupportedFormatError,
    UnsupportedFormatPolicy,
    WarningLevel,
)
from bgtool.io.naming import _to_fs_path

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
)
UNSUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".gif", ".svg", ".raw", ".cr2", ".nef", ".arw", ".dng", ".orf", ".rw2", ".heic", ".avif"}
)

_ALLOWED_PILLOW_FORMATS: frozenset[str] = frozenset({"PNG", "JPEG", "WEBP", "BMP", "TIFF"})
_STANDARD_8BIT_MODES: frozenset[str] = frozenset({"L", "LA", "P", "PA", "RGB", "RGBA", "1"})
_INT16_MODES: frozenset[str] = frozenset({"I;16", "I;16B", "I;16L", "I;16N", "I;16S"})


def _compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file without modifying it."""
    digest = hashlib.sha256()
    with open(_to_fs_path(path), "rb") as fh:
        while True:
            chunk = fh.read(1_048_576)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _detect_conversion_reason(im: Image.Image) -> str | None:
    """Return a non-empty reason string if `im` requires bit-depth or color-space conversion."""
    if im.mode not in _STANDARD_8BIT_MODES:
        return f"mode={im.mode}"

    bits = im.info.get("bits")
    if isinstance(bits, int) and bits > 8:
        return f"bits={bits}"

    tag_v2: Any = getattr(im, "tag_v2", None)
    if tag_v2 is not None:
        bps = tag_v2.get(258)
        if isinstance(bps, (tuple, list)) and any(isinstance(b, int) and b > 8 for b in bps):
            return f"BitsPerSample={bps}"
        if isinstance(bps, int) and bps > 8:
            return f"BitsPerSample={bps}"

    for tile in getattr(im, "tile", ()) or ():
        if len(tile) >= 4:
            rawmode = tile[3]
            if isinstance(rawmode, str) and (";16" in rawmode or ";32" in rawmode):
                return f"rawmode={rawmode}"

    return None


def _convert_image_to_rgba(im: Image.Image) -> Image.Image:
    """Convert any supported or convertible Pillow image mode into 8-bit RGBA."""
    if im.mode in _INT16_MODES:
        arr = np.asarray(im)
        u8 = np.clip(arr.astype(np.float64) / 257.0, 0.0, 255.0).round().astype(np.uint8)
        return Image.fromarray(u8, mode="L").convert("RGBA")

    if im.mode == "I":
        arr = np.asarray(im, dtype=np.int64)
        if arr.size > 0 and (arr.max() > 255 or arr.min() < 0):
            u8 = np.clip(arr.astype(np.float64) / 257.0, 0.0, 255.0).round().astype(np.uint8)
        else:
            u8 = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(u8, mode="L").convert("RGBA")

    if im.mode == "F":
        arr = np.asarray(im, dtype=np.float32)
        if arr.size > 0 and arr.min() >= 0.0 and arr.max() <= 1.0:
            u8 = np.clip(arr * 255.0, 0.0, 255.0).round().astype(np.uint8)
        else:
            u8 = np.clip(arr, 0.0, 255.0).round().astype(np.uint8)
        return Image.fromarray(u8, mode="L").convert("RGBA")

    return im.convert("RGBA")


class PillowImageLoader(ImageIOService):
    """Loads source images into immutable EXIF-normalized 8-bit RGBA ImageDocuments."""

    def __init__(self, max_pixels: int = 178_956_970) -> None:
        if isinstance(max_pixels, bool) or not isinstance(max_pixels, int) or max_pixels < 1:
            raise ValueError(f"max_pixels must be a positive integer, got {max_pixels!r}.")
        self.max_pixels = max_pixels

    def load(
        self,
        path: Path,
        unsupported_policy: UnsupportedFormatPolicy = UnsupportedFormatPolicy.REJECT,
    ) -> ImageDocument:
        source_path = Path(path)
        fs_path = _to_fs_path(source_path)
        if not fs_path.is_file():
            raise FileNotFoundError(f"Source image file does not exist: {source_path}")

        source_sha256 = _compute_sha256(source_path)

        ext = source_path.suffix.lower()
        if ext in UNSUPPORTED_EXTENSIONS or ext not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFormatError(
                f"Unsupported file extension '{ext or '<none>'}' for {source_path.name}."
            )

        warnings: list[DiagnosticWarning] = []

        try:
            with Image.open(fs_path) as im:
                if im.format not in _ALLOWED_PILLOW_FORMATS:
                    raise UnsupportedFormatError(
                        f"Unsupported image format '{im.format}' for {source_path.name}."
                    )

                if getattr(im, "is_animated", False) or getattr(im, "n_frames", 1) > 1:
                    raise UnsupportedFormatError(
                        f"Animated or multi-page images are not supported: {source_path.name} "
                        f"(n_frames={getattr(im, 'n_frames', 1)})."
                    )

                pixel_count = im.width * im.height
                if pixel_count > self.max_pixels:
                    raise UnsupportedFormatError(
                        f"Image pixel count ({pixel_count}) exceeds max_pixels ({self.max_pixels})."
                    )

                source_color_mode = im.mode
                conversion_reason = _detect_conversion_reason(im)
                if conversion_reason is not None:
                    if unsupported_policy != UnsupportedFormatPolicy.CONVERT_WITH_CONSENT:
                        raise UnsupportedFormatError(
                            f"CONVERSION_REQUIRED: Image requires conversion ({conversion_reason}) "
                            f"for {source_path.name}."
                        )
                    warnings.append(
                        DiagnosticWarning(
                            code="CONVERSION_APPLIED",
                            level=WarningLevel.WARNING,
                            message=(
                                f"Converted image from {conversion_reason} to 8-bit RGBA."
                            ),
                            details={
                                "source_mode": source_color_mode,
                                "reason": conversion_reason,
                            },
                        )
                    )

                raw_icc = im.info.get("icc_profile")
                icc_profile: bytes | None = raw_icc if isinstance(raw_icc, bytes) else None

                had_alpha = ("A" in im.mode) or ("transparency" in im.info)

                exif = im.getexif()
                orientation = exif.get(274, 1) if exif is not None else 1
                working_im: Image.Image = im
                if orientation != 1:
                    working_im = ImageOps.exif_transpose(working_im)

                rgba_im = _convert_image_to_rgba(working_im)
                rgba = np.ascontiguousarray(np.asarray(rgba_im, dtype=np.uint8))
                original_alpha = np.ascontiguousarray(rgba[:, :, 3].copy())
                width, height = rgba_im.size
        except UnsupportedFormatError:
            raise
        except Image.DecompressionBombError as exc:
            raise UnsupportedFormatError(
                f"Image exceeds safe pixel limit ({self.max_pixels}): {source_path.name}."
            ) from exc
        except (UnidentifiedImageError, OSError) as exc:
            raise UnsupportedFormatError(
                f"Failed to decode image file {source_path.name}: {exc}"
            ) from exc

        return ImageDocument(
            document_id=str(uuid.uuid4()),
            version=1,
            source_path=source_path,
            source_sha256=source_sha256,
            width=width,
            height=height,
            rgba=rgba,
            original_alpha=original_alpha,
            had_alpha=had_alpha,
            color_mode=source_color_mode,
            icc_profile=icc_profile,
            exif_normalized=True,
            warnings=tuple(warnings),
        )
