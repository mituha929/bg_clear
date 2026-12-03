"""Unit tests for bgtool.core.brush (pure CPU alpha brush engine)."""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest

from bgtool.core import (
    BrushMode,
    BrushStroke,
    apply_brush_dab,
    apply_brush_stroke,
)
from bgtool.core.contracts import CropRect


def test_restore_respects_original_alpha_ceiling_and_immutability() -> None:
    """RESTORE must restore toward original_alpha without exceeding 255, 128, or 0 and never mutate inputs."""
    h, w = 80, 80
    original_alpha = np.full((h, w), 255, dtype=np.uint8)
    original_alpha[:, 25:50] = 128
    original_alpha[:, 50:] = 0

    alpha = np.zeros((h, w), dtype=np.uint8)
    alpha[5:15, 5:15] = 42  # untouched region outside stroke

    alpha_snap = alpha.copy()
    orig_snap = original_alpha.copy()

    out, dirty = apply_brush_dab(
        alpha,
        original_alpha,
        x=38.0,
        y=40.0,
        mode=BrushMode.RESTORE,
        radius=20.0,
        hardness=1.0,
        strength=1.0,
    )

    assert dirty is not None
    dirty.validate_against(w, h)
    # Input arrays never mutated
    assert np.array_equal(alpha, alpha_snap)
    assert np.array_equal(original_alpha, orig_snap)

    # Restore capped per original_alpha region
    assert out[40, 22] == 255  # inside orig=255 zone (dist ~ 16 < 20)
    assert out[40, 38] == 128  # inside orig=128 zone
    assert out[40, 53] == 0    # inside orig=0 zone

    # Outside stroke radius: bit-identical
    assert out[10, 10] == 42
    assert np.all(out <= original_alpha)


def test_erase_hardness_and_c1_cosine_falloff() -> None:
    """ERASE reduces alpha to 0 at hardness=1.0 and applies smooth C1 cosine falloff at hardness=0.0/0.5."""
    h, w = 60, 60
    original_alpha = np.full((h, w), 255, dtype=np.uint8)
    alpha = np.full((h, w), 255, dtype=np.uint8)

    # Hard erase
    out_hard, dirty_hard = apply_brush_dab(
        alpha,
        original_alpha,
        x=30.0,
        y=30.0,
        mode=BrushMode.ERASE,
        radius=10.0,
        hardness=1.0,
        strength=1.0,
    )
    assert dirty_hard is not None
    assert out_hard[30, 30] == 0
    assert out_hard[30, 39] == 0
    assert out_hard[30, 41] == 255

    # Soft cosine falloff (hardness=0.0, radius=10 -> at d=5, w = 0.5*(1+cos(pi*0.5)) = 0.5 -> alpha ~ 128)
    out_soft, _ = apply_brush_dab(
        alpha,
        original_alpha,
        x=30.0,
        y=30.0,
        mode=BrushMode.ERASE,
        radius=10.0,
        hardness=0.0,
        strength=1.0,
    )
    assert out_soft[30, 30] == 0
    assert 126 <= int(out_soft[30, 35]) <= 129
    assert out_soft[30, 40] == 255

    # Partial hardness=0.5, radius=10 -> inner=5 is 0, d=7 is 88, d=8 is 167, d>=10 is 255
    out_mid, _ = apply_brush_dab(
        alpha,
        original_alpha,
        x=30.0,
        y=30.0,
        mode=BrushMode.ERASE,
        radius=10.0,
        hardness=0.5,
        strength=1.0,
    )
    assert out_mid[30, 34] == 0
    assert out_mid[30, 37] == 88
    assert out_mid[30, 38] == 167
    assert out_mid[30, 41] == 255


def test_multipoint_polyline_gap_free_continuity() -> None:
    """Fast pointer drag across distant endpoints must produce a continuous gap-free stroke."""
    h, w = 100, 200
    original_alpha = np.full((h, w), 255, dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.uint8)

    stroke = BrushStroke(
        mode=BrushMode.RESTORE,
        points=((10.0, 20.0), (180.0, 80.0)),
        radius=5.0,
        hardness=1.0,
        strength=1.0,
    )
    out, dirty = apply_brush_stroke(alpha, original_alpha, stroke)
    assert dirty == CropRect(x=6, y=16, width=179, height=69)

    # Sample 50 points strictly along the line segment and verify zero gaps
    for t in np.linspace(0.0, 1.0, 50):
        px = int(round(10.0 + t * (180.0 - 10.0)))
        py = int(round(20.0 + t * (80.0 - 20.0)))
        assert out[py, px] == 255

    # Pixels well away from segment remain untouched (0)
    assert np.all(out[:10, :] == 0)
    assert np.all(out[90:, :] == 0)


def test_partial_strength_proportional_blending() -> None:
    """Partial strength < 1.0 must blend proportionally for both RESTORE and ERASE."""
    original_alpha = np.full((40, 40), 200, dtype=np.uint8)
    alpha_zero = np.zeros((40, 40), dtype=np.uint8)

    # RESTORE with strength=0.25 from 0 toward 200 -> 50
    out_res, _ = apply_brush_dab(
        alpha_zero,
        original_alpha,
        x=20.0,
        y=20.0,
        mode=BrushMode.RESTORE,
        radius=6.0,
        hardness=1.0,
        strength=0.25,
    )
    assert out_res[20, 20] == 50

    # ERASE with strength=0.40 from 200 toward 0 -> 120
    out_era, _ = apply_brush_dab(
        original_alpha,
        original_alpha,
        x=20.0,
        y=20.0,
        mode=BrushMode.ERASE,
        radius=6.0,
        hardness=1.0,
        strength=0.40,
    )
    assert out_era[20, 20] == 120


def test_out_of_bounds_noop_and_validation_errors() -> None:
    """Out-of-bounds strokes return (copy, None) and invalid parameters raise ValueError."""
    orig = np.full((32, 32), 255, dtype=np.uint8)
    alpha = np.full((32, 32), 100, dtype=np.uint8)

    out, dirty = apply_brush_dab(
        alpha, orig, x=200.0, y=200.0, mode=BrushMode.ERASE, radius=10.0
    )
    assert dirty is None
    assert np.array_equal(out, alpha)
    assert out is not alpha

    # No-op stroke (erasing already-0 pixels) also returns (copy, None)
    zeros = np.zeros((32, 32), dtype=np.uint8)
    out2, dirty2 = apply_brush_dab(
        zeros, orig, x=16.0, y=16.0, mode=BrushMode.ERASE, radius=5.0
    )
    assert dirty2 is None
    assert np.array_equal(out2, zeros)

    # Invalid BrushStroke parameters
    with pytest.raises(ValueError):
        BrushStroke(mode=BrushMode.RESTORE, points=(), radius=5.0)
    with pytest.raises(ValueError):
        BrushStroke(mode=BrushMode.RESTORE, points=((float("nan"), 1.0),), radius=5.0)
    with pytest.raises(ValueError):
        BrushStroke(mode=BrushMode.RESTORE, points=((1.0, float("inf")),), radius=5.0)
    with pytest.raises(ValueError):
        BrushStroke(mode=BrushMode.RESTORE, points=((1.0, 1.0),), radius=0.4)
    with pytest.raises(ValueError):
        BrushStroke(mode=BrushMode.RESTORE, points=((1.0, 1.0),), radius=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        BrushStroke(mode=BrushMode.RESTORE, points=((1.0, 1.0),), radius=5.0, hardness=-0.1)
    with pytest.raises(ValueError):
        BrushStroke(mode=BrushMode.RESTORE, points=((1.0, 1.0),), radius=5.0, hardness=1.1)
    with pytest.raises(ValueError):
        BrushStroke(mode=BrushMode.RESTORE, points=((1.0, 1.0),), radius=5.0, strength=0.0)
    with pytest.raises(ValueError):
        BrushStroke(mode=BrushMode.RESTORE, points=((1.0, 1.0),), radius=5.0, strength=1.2)
    with pytest.raises(ValueError):
        apply_brush_dab(np.zeros((32, 32), dtype=np.float32), orig, 5, 5, BrushMode.ERASE, 5.0)
    with pytest.raises(ValueError):
        apply_brush_dab(alpha, np.zeros((16, 16), dtype=np.uint8), 5, 5, BrushMode.ERASE, 5.0)


def test_large_canvas_2000x2000_performance_smoke() -> None:
    """Vectorized ROI brush stroke on a 2000x2000 canvas must finish quickly (< 50 ms)."""
    orig = np.full((2000, 2000), 255, dtype=np.uint8)
    alpha = np.zeros((2000, 2000), dtype=np.uint8)
    stroke = BrushStroke(
        mode=BrushMode.RESTORE,
        points=((400.0, 400.0), (520.0, 460.0), (680.0, 610.0), (800.0, 720.0)),
        radius=28.0,
        hardness=0.6,
        strength=1.0,
    )

    # Warm JIT/numpy cache once, then measure
    apply_brush_stroke(alpha, orig, stroke)
    t0 = time.perf_counter()
    out, dirty = apply_brush_stroke(alpha, orig, stroke)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert dirty is not None
    assert out[400, 400] == 255
    assert out[720, 800] == 255
    print(f"[Brush 2000x2000 4-pt r=28] elapsed={elapsed_ms:.2f}ms")
    assert elapsed_ms < 50.0


def test_brush_module_does_not_import_qt() -> None:
    """bgtool.core.brush must remain strictly independent of PySide6 / Qt."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, bgtool.core.brush; assert not any(m.startswith('PySide6') for m in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected Qt import or subprocess error: {proc.stderr}"
