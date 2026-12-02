"""Unit tests for bgtool.core.contracts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bgtool.core.contracts import (
    CropRect,
    ImageDocument,
    InvalidCropError,
    Mask,
)


def test_crop_rect_valid_cases() -> None:
    """1x1 and full-image rectangles must validate and produce exact half-open boxes."""
    single_px = CropRect(x=0, y=0, width=1, height=1)
    single_px.validate_against(100, 200)
    assert single_px.as_box() == (0, 0, 1, 1)

    full = CropRect(x=0, y=0, width=1649, height=2048)
    full.validate_against(1649, 2048)
    assert full.as_box() == (0, 0, 1649, 2048)

    bottom_right = CropRect(x=1648, y=2047, width=1, height=1)
    bottom_right.validate_against(1649, 2048)
    assert bottom_right.as_box() == (1648, 2047, 1649, 2048)


@pytest.mark.parametrize(
    ("x", "y", "w", "h"),
    [
        (-1, 0, 10, 10),
        (0, -1, 10, 10),
        (0, 0, 0, 10),
        (0, 0, 10, 0),
        (0, 0, -5, 10),
        (1.5, 0, 10, 10),
        (0, 0, 10.0, 10),
        (True, 0, 10, 10),
    ],
)
def test_crop_rect_rejects_invalid_values(x: object, y: object, w: object, h: object) -> None:
    """Negative, zero, boolean, and non-integer crop fields must raise InvalidCropError."""
    with pytest.raises(InvalidCropError):
        CropRect(x=x, y=y, width=w, height=h)  # type: ignore[arg-type]


def test_crop_rect_rejects_out_of_bounds() -> None:
    """CropRect exceeding image width or height must raise InvalidCropError."""
    rect = CropRect(x=90, y=0, width=11, height=10)
    with pytest.raises(InvalidCropError):
        rect.validate_against(100, 100)

    rect_y = CropRect(x=0, y=95, width=10, height=6)
    with pytest.raises(InvalidCropError):
        rect_y.validate_against(100, 100)


def test_image_document_enforces_shape_dtype_and_immutability(tmp_path: Path) -> None:
    """ImageDocument must reject invalid shapes/dtypes and freeze source pixel arrays."""
    rgba = np.zeros((20, 10, 4), dtype=np.uint8)
    rgba[..., 3] = 255
    alpha = np.full((20, 10), 255, dtype=np.uint8)

    doc = ImageDocument(
        document_id="doc-1",
        version=1,
        source_path=tmp_path / "sample.png",
        source_sha256="0" * 64,
        width=10,
        height=20,
        rgba=rgba,
        original_alpha=alpha,
        had_alpha=False,
        color_mode="RGB",
    )

    assert doc.rgba.flags.writeable is False
    assert doc.original_alpha.flags.writeable is False

    with pytest.raises(ValueError):
        doc.rgba[0, 0, 0] = 123

    with pytest.raises(ValueError):
        doc.original_alpha[0, 0] = 0

    with pytest.raises(ValueError):
        ImageDocument(
            document_id="doc-bad-shape",
            version=1,
            source_path=tmp_path / "bad.png",
            source_sha256="0" * 64,
            width=10,
            height=20,
            rgba=np.zeros((20, 10, 3), dtype=np.uint8),
            original_alpha=alpha,
            had_alpha=False,
            color_mode="RGB",
        )

    with pytest.raises(ValueError):
        ImageDocument(
            document_id="doc-bad-dtype",
            version=1,
            source_path=tmp_path / "bad_dtype.png",
            source_sha256="0" * 64,
            width=10,
            height=20,
            rgba=np.zeros((20, 10, 4), dtype=np.float32),
            original_alpha=alpha,
            had_alpha=False,
            color_mode="RGB",
        )


def test_mask_validation() -> None:
    """Mask must be a 2D uint8 array."""
    m = Mask(data=np.zeros((16, 32), dtype=np.uint8), source="unit_test")
    assert m.height == 16
    assert m.width == 32

    with pytest.raises(ValueError):
        Mask(data=np.zeros((16, 32, 1), dtype=np.uint8), source="bad_ndim")

    with pytest.raises(ValueError):
        Mask(data=np.zeros((16, 32), dtype=np.float32), source="bad_dtype")


def test_contracts_module_does_not_import_qt() -> None:
    """bgtool.core.contracts must remain decoupled from PySide6 / Qt."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, bgtool.core.contracts; assert not any(m.startswith('PySide6') for m in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected Qt import or subprocess error: {proc.stderr}"
