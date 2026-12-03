"""Unit tests for bgtool.core.analysis (CIE L*a*b*, border mode clustering, flood fill)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bgtool.core.analysis import (
    LabBackgroundAnalyzer,
    build_perimeter_seed_mask,
    compute_delta_e76,
    extract_border_connected_bg,
    rgb_to_cie_lab,
)
from bgtool.core.contracts import (
    BackgroundAnalyzer,
    BackgroundType,
    ImageDocument,
    WarningLevel,
)


def _make_doc(
    rgba: np.ndarray,
    *,
    doc_id: str = "test-doc",
    had_alpha: bool = False,
) -> ImageDocument:
    h, w, _ = rgba.shape
    return ImageDocument(
        document_id=doc_id,
        version=1,
        source_path=Path(f"{doc_id}.png"),
        source_sha256="0" * 64,
        width=w,
        height=h,
        rgba=rgba,
        original_alpha=rgba[..., 3].copy(),
        had_alpha=had_alpha,
        color_mode="RGBA" if had_alpha else "RGB",
    )


def test_cie_lab_conversion_and_delta_e76() -> None:
    """True CIE L*a*b* conversion must map pure white to L=100, black to L=0, and ΔE76 accurately."""
    px = np.array([[[255, 255, 255], [0, 0, 0], [255, 0, 0]]], dtype=np.uint8)
    lab = rgb_to_cie_lab(px)
    assert lab.dtype == np.float32
    assert lab.shape == (1, 3, 3)

    # White: L=100, a≈0, b≈0
    assert lab[0, 0, 0] == pytest.approx(100.0, abs=0.1)
    assert abs(float(lab[0, 0, 1])) < 0.5
    assert abs(float(lab[0, 0, 2])) < 0.5

    # Black: L=0, a≈0, b≈0
    assert lab[0, 1, 0] == pytest.approx(0.0, abs=0.1)

    # Red: positive a* and b*
    assert lab[0, 2, 0] == pytest.approx(53.24, abs=0.5)
    assert lab[0, 2, 1] > 70.0
    assert lab[0, 2, 2] > 60.0

    # ΔE76 between pure white and pure black must be ~100.0 (never OpenCV 8-bit 255 scale).
    white_lab = (float(lab[0, 0, 0]), float(lab[0, 0, 1]), float(lab[0, 0, 2]))
    de = compute_delta_e76(lab, white_lab)
    assert de.shape == (1, 3)
    assert de[0, 0] == pytest.approx(0.0, abs=1e-4)
    assert de[0, 1] == pytest.approx(100.0, abs=0.5)
    assert de[0, 2] > 100.0


def test_protocol_conformance() -> None:
    """LabBackgroundAnalyzer must conform to BackgroundAnalyzer Protocol."""
    analyzer = LabBackgroundAnalyzer()
    assert isinstance(analyzer, BackgroundAnalyzer)


def test_solid_background_detection_and_multi_object_bboxes() -> None:
    """Solid white BG with 3 separated foreground objects must extract all 3 bboxes."""
    rgba = np.full((240, 320, 4), 255, dtype=np.uint8)
    # Three distinct objects of varying sizes and colors.
    rgba[20:100, 20:90, :3] = (200, 30, 30)
    rgba[130:210, 180:290, :3] = (30, 150, 40)
    rgba[30:60, 240:275, :3] = (20, 40, 180)

    doc = _make_doc(rgba, doc_id="multi-solid")
    res = LabBackgroundAnalyzer().analyze(doc)

    assert res.background_type == BackgroundType.SOLID
    assert len(res.color_candidates) >= 1
    assert res.color_candidates[0].rgb == (255, 255, 255)
    assert res.color_candidates[0].coverage_ratio == pytest.approx(1.0, abs=1e-4)
    assert res.color_candidates[0].delta_e_p90 <= 1.0
    assert len(res.foreground_bboxes) == 3
    for rect in res.foreground_bboxes:
        rect.validate_against(320, 240)


def test_bust_up_portrait_bottom_edge_touching_picks_white() -> None:
    """T05/YC-B01 simulation: 80% of bottom edge covered by dark torso, top/sides white."""
    h, w = 300, 240
    rgba = np.full((h, w, 4), 255, dtype=np.uint8)
    # Head inside frame
    rgba[40:140, 80:160, :3] = (230, 190, 165)
    # Wide dark torso touching bottom edge (covering 80% of bottom width)
    rgba[140:h, 24:216, :3] = (30, 35, 45)

    doc = _make_doc(rgba, doc_id="bust-up")
    res = LabBackgroundAnalyzer().analyze(doc)

    assert res.background_type == BackgroundType.SOLID
    assert res.color_candidates[0].rgb == (255, 255, 255)
    assert res.metrics["edge_bottom_bg_ratio"] < 0.50
    assert res.metrics["edge_top_bg_ratio"] > 0.90
    codes = {w_item.code for w_item in res.warnings}
    assert "FOREGROUND_TOUCHES_BORDER" in codes
    # Bottom torso must NOT be marked as border-connected background.
    assert res.border_connected_bg_mask is not None
    assert np.all(res.border_connected_bg_mask[160:h, 40:200] == 0)


def test_existing_transparency_classification() -> None:
    """Border with >= 50% alpha < 128 must classify as EXISTING_TRANSPARENCY."""
    rgba = np.zeros((160, 160, 4), dtype=np.uint8)
    rgba[40:120, 40:120] = (120, 40, 200, 255)

    doc = _make_doc(rgba, doc_id="existing-alpha", had_alpha=True)
    res = LabBackgroundAnalyzer().analyze(doc)

    assert res.background_type == BackgroundType.EXISTING_TRANSPARENCY
    assert res.metrics["opaque_border_ratio"] < 0.50
    assert len(res.foreground_bboxes) == 1


def test_near_solid_and_gradient_and_complex_classification() -> None:
    """T03: Near-solid micro-noise, smooth gradient, and complex texture classifications."""
    rng = np.random.default_rng(101)

    # 1. Near-solid with micro-noise (deltaE spread ~ 5-8)
    base = np.full((200, 200, 3), 235, dtype=np.float32)
    noise = rng.normal(0.0, 5.5, size=(200, 200, 3))
    noisy_rgb = np.clip(np.rint(base + noise), 0, 255).astype(np.uint8)
    noisy_rgba = np.dstack([noisy_rgb, np.full((200, 200), 255, dtype=np.uint8)])
    noisy_rgba[50:150, 50:150, :3] = (20, 60, 150)
    res_noisy = LabBackgroundAnalyzer().analyze(_make_doc(noisy_rgba, doc_id="near-solid"))
    assert res_noisy.background_type in (BackgroundType.NEAR_SOLID, BackgroundType.SOLID)

    # 2. Smooth gradient background
    grad_y = np.linspace(245, 110, 200, dtype=np.float32)[:, None]
    grad_r = np.broadcast_to(grad_y, (200, 200)).astype(np.uint8)
    grad_g = np.broadcast_to(np.clip(grad_y - 15, 0, 255), (200, 200)).astype(np.uint8)
    grad_b = np.full((200, 200), 230, dtype=np.uint8)
    grad_rgba = np.stack([grad_r, grad_g, grad_b, np.full((200, 200), 255, dtype=np.uint8)], axis=-1)
    grad_rgba[60:140, 60:140, :3] = (180, 30, 30)
    res_grad = LabBackgroundAnalyzer().analyze(_make_doc(grad_rgba, doc_id="gradient"))
    assert res_grad.background_type == BackgroundType.GRADIENT_OR_MULTICOLOR

    # 3. Complex random high-contrast texture
    tex_rgb = rng.integers(0, 256, size=(200, 200, 3), dtype=np.uint8)
    tex_rgba = np.dstack([tex_rgb, np.full((200, 200), 255, dtype=np.uint8)])
    res_complex = LabBackgroundAnalyzer().analyze(_make_doc(tex_rgba, doc_id="complex"))
    assert res_complex.background_type == BackgroundType.COMPLEX


@pytest.mark.parametrize(
    ("shape", "fill_rgba", "expected_code"),
    [
        ((1, 1, 4), (255, 255, 255, 255), "ALL_BACKGROUND"),
        ((2, 2, 4), (0, 0, 0, 255), "ALL_BACKGROUND"),
        ((64, 64, 4), (0, 0, 0, 0), "ALL_BACKGROUND"),
        ((64, 64, 4), (255, 255, 255, 255), "ALL_BACKGROUND"),
        ((64, 64, 4), (0, 0, 0, 255), "ALL_BACKGROUND"),
    ],
)
def test_degenerate_images_no_crash(
    shape: tuple[int, int, int],
    fill_rgba: tuple[int, int, int, int],
    expected_code: str,
) -> None:
    """T26: 1x1, 2x2, all-transparent, all-white, all-black must never crash or divide by zero."""
    rgba = np.zeros(shape, dtype=np.uint8)
    rgba[..., :] = fill_rgba
    doc = _make_doc(rgba, doc_id=f"degen-{shape[0]}x{shape[1]}", had_alpha=(fill_rgba[3] == 0))
    res = LabBackgroundAnalyzer().analyze(doc)

    assert res.border_connected_bg_mask is not None
    assert res.border_connected_bg_mask.shape == shape[:2]
    codes = {w_item.code for w_item in res.warnings}
    assert expected_code in codes


def test_build_perimeter_seed_mask_and_custom_seed_extraction() -> None:
    """build_perimeter_seed_mask must disable seeding on foreground-truncated edges and fallback when all < 0.50."""
    h, w = 100, 100
    delta_e = np.zeros((h, w), dtype=np.float32)
    orig_alpha = np.full((h, w), 255, dtype=np.uint8)

    # Bottom strip has foreground (> 60% with high deltaE), top/left/right are pure white background
    delta_e[85:h, 15:85] = 40.0
    # Bottom fold at y = h - 1 has deltaE = 8.0 (> low_de=5.0, <= high_de=12.0)
    delta_e[92:h, 40:60] = 8.0

    seed_mask = build_perimeter_seed_mask(delta_e, orig_alpha, low_de=5.0, band=4)
    assert np.any(seed_mask[0, :])
    assert np.any(seed_mask[:, 0])
    assert np.any(seed_mask[:, w - 1])
    # Bottom edge interior (excluding left/right edge corner pixels) must not be seeded
    assert not np.any(seed_mask[h - 1, 1 : w - 1])

    # With seed_mask, the deltaE=8.0 fold at bottom hem is NOT seeded or connected to top/sides
    cand = delta_e <= 12.0
    bg_mask = extract_border_connected_bg(cand, seed_mask=seed_mask)
    assert np.all(bg_mask[92:h, 40:60] == 0)

    # Fallback when all 4 edges have tight ratio < 0.50: seeds only tightest <= min(3.0, low_de)
    delta_e_all = np.full((h, w), 50.0, dtype=np.float32)
    delta_e_all[0, 0:20] = 2.0
    delta_e_all[h - 1, 40:60] = 4.0  # > 3.0, must not seed in fallback
    fb_seed = build_perimeter_seed_mask(delta_e_all, orig_alpha, low_de=5.0, band=4)
    assert np.all(fb_seed[0, 0:20])
    assert not np.any(fb_seed[h - 1, 40:60])


def test_analysis_module_does_not_import_qt() -> None:
    """bgtool.core.analysis must remain decoupled from PySide6 / Qt."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, bgtool.core.analysis; assert not any(m.startswith('PySide6') for m in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected Qt import or subprocess error: {proc.stderr}"
