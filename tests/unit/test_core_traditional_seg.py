"""Unit & Gate A synthetic GT tests for bgtool.core.segmentation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from bgtool.core.analysis import LabBackgroundAnalyzer
from bgtool.core.contracts import (
    BackgroundType,
    ImageDocument,
    JobCancelledError,
    JobRequest,
    RemovalMode,
    Segmenter,
    ShadowPolicy,
)
from bgtool.core.segmentation import TraditionalSolidSegmenter


class _StubCancelToken:
    def __init__(self, cancelled: bool = False) -> None:
        self._cancelled = cancelled

    def is_cancelled(self) -> bool:
        return self._cancelled

    def raise_if_cancelled(self) -> None:
        if self._cancelled:
            raise JobCancelledError("Cancelled in unit test.")


def _make_doc(
    rgba: np.ndarray,
    *,
    doc_id: str = "seg-doc",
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


def _make_request(
    doc: ImageDocument,
    *,
    shadow_policy: ShadowPolicy = ShadowPolicy.REMOVE_CAST_SHADOW,
    parameters: dict | None = None,
) -> JobRequest:
    return JobRequest(
        job_id=f"job-{doc.document_id}",
        document_id=doc.document_id,
        document_version=doc.version,
        mode=RemovalMode.SOLID_MANUAL,
        shadow_policy=shadow_policy,
        parameters=parameters or {},
    )


# ---------------------------------------------------------------------------
# Independent Gate A Synthetic Ground-Truth Generator
# Separate tuning seeds (1000..1009) vs validation seeds (2000..2019).
# ---------------------------------------------------------------------------


def _generate_synthetic_gt_case(
    seed: int,
    bg_rgb: tuple[int, int, int],
    *,
    width: int = 320,
    height: int = 320,
    touch_bottom: bool = False,
    touch_multi_edges: bool = False,
    add_white_interior: bool = False,
    bg_noise_sigma: float = 0.0,
) -> tuple[ImageDocument, np.ndarray]:
    """Generate a synthetic foreground/background image with exact GT binary mask.

    Returns `(ImageDocument, gt_fg_bool_mask)`.
    """
    rng = np.random.default_rng(seed)
    bg_layer = np.full((height, width, 3), bg_rgb, dtype=np.float32)
    if bg_noise_sigma > 0.0:
        bg_layer += rng.normal(0.0, bg_noise_sigma, size=(height, width, 3))
    bg_layer = np.clip(bg_layer, 0.0, 255.0)

    ss = 4
    hw, hh = width * ss, height * ss
    gt_hr = np.zeros((hh, hw), dtype=np.uint8)

    if touch_bottom:
        # Bust-up silhouette: head + wide shoulders/torso touching bottom (~75% width)
        fg_hr = np.full((hh, hw, 3), (225, 185, 160), dtype=np.uint8)
        cx = hw // 2
        cv2.circle(gt_hr, (cx, int(hh * 0.30)), int(min(hw, hh) * 0.14), 255, -1)
        cv2.circle(fg_hr, (cx, int(hh * 0.30)), int(min(hw, hh) * 0.14), (225, 185, 160), -1)

        bw = int(hw * 0.75)
        x0 = (hw - bw) // 2
        y0 = int(hh * 0.44)
        cv2.rectangle(gt_hr, (x0, y0), (x0 + bw - 1, hh - 1), 255, -1)
        cv2.rectangle(fg_hr, (x0, y0), (x0 + bw - 1, hh - 1), (45, 55, 85), -1)
    elif touch_multi_edges:
        # Subject touching top-left corner and bottom edge
        fg_hr = np.full((hh, hw, 3), (190, 60, 50), dtype=np.uint8)
        cv2.rectangle(gt_hr, (0, 0), (int(hw * 0.40), int(hh * 0.45)), 255, -1)
        cv2.rectangle(fg_hr, (0, 0), (int(hw * 0.40), int(hh * 0.45)), (190, 60, 50), -1)

        cv2.rectangle(gt_hr, (int(hw * 0.25), int(hh * 0.35)), (int(hw * 0.75), hh - 1), 255, -1)
        cv2.rectangle(fg_hr, (int(hw * 0.25), int(hh * 0.35)), (int(hw * 0.75), hh - 1), (50, 90, 160), -1)
    else:
        # Centered multi-part object separated from all edges
        cx = hw // 2 + int(rng.integers(-20, 21)) * ss
        cy = hh // 2 + int(rng.integers(-20, 21)) * ss
        r1 = int(min(hw, hh) * 0.24)
        fg_color = (
            int((bg_rgb[0] + 140) % 255),
            int((bg_rgb[1] + 95) % 255),
            int((bg_rgb[2] + 170) % 255),
        )
        if abs(fg_color[0] - bg_rgb[0]) + abs(fg_color[1] - bg_rgb[1]) + abs(fg_color[2] - bg_rgb[2]) < 150:
            fg_color = (210, 45, 60) if sum(bg_rgb) > 380 else (230, 210, 70)

        fg_hr = np.full((hh, hw, 3), fg_color, dtype=np.uint8)
        cv2.circle(gt_hr, (cx, cy), r1, 255, -1)
        cv2.circle(fg_hr, (cx, cy), r1, fg_color, -1)

        cv2.ellipse(
            gt_hr,
            (cx, cy + int(r1 * 0.8)),
            (int(r1 * 0.75), int(r1 * 0.5)),
            0,
            0,
            360,
            255,
            -1,
        )
        cv2.ellipse(
            fg_hr,
            (cx, cy + int(r1 * 0.8)),
            (int(r1 * 0.75), int(r1 * 0.5)),
            0,
            0,
            360,
            (40, 120, 190),
            -1,
        )

    if add_white_interior:
        # Pure white shirt/collar & eye whites strictly inside foreground
        cx_hr, cy_hr = hw // 2, hh // 2
        cv2.rectangle(fg_hr, (cx_hr - 28 * ss, cy_hr + 5 * ss), (cx_hr + 28 * ss, cy_hr + 45 * ss), (255, 255, 255), -1)
        cv2.rectangle(fg_hr, (cx_hr - 16 * ss, cy_hr - 22 * ss), (cx_hr - 6 * ss, cy_hr - 14 * ss), (255, 255, 255), -1)
        cv2.rectangle(fg_hr, (cx_hr + 6 * ss, cy_hr - 22 * ss), (cx_hr + 16 * ss, cy_hr - 14 * ss), (255, 255, 255), -1)

    # 4x supersampled anti-aliased compositing
    soft_alpha = (cv2.resize(gt_hr, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)[..., None]
    fg_layer = cv2.resize(fg_hr, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32)
    comp_rgb = fg_layer * soft_alpha + bg_layer * (1.0 - soft_alpha)
    rgb_u8 = np.clip(np.rint(comp_rgb), 0, 255).astype(np.uint8)
    rgba = np.dstack([rgb_u8, np.full((height, width), 255, dtype=np.uint8)])
    doc = _make_doc(rgba, doc_id=f"gt-{seed}-{bg_rgb[0]}_{bg_rgb[1]}_{bg_rgb[2]}")
    return doc, (soft_alpha[..., 0] >= 0.5)


def _compute_gate_a_metrics(pred_alpha: np.ndarray, gt_fg: np.ndarray) -> dict[str, float]:
    """Compute binary IoU, core foreground retention, and core background removal."""
    pred_fg = pred_alpha >= 128
    inter = float(np.count_nonzero(pred_fg & gt_fg))
    union = float(np.count_nonzero(pred_fg | gt_fg))
    iou = inter / union if union > 0 else 1.0

    # Core regions (eroded by 2 px so anti-aliasing ambiguity at 1px rim doesn't skew core rate)
    kernel = np.ones((5, 5), dtype=np.uint8)
    core_fg = cv2.erode(gt_fg.astype(np.uint8), kernel, iterations=1) > 0
    core_bg = cv2.erode((~gt_fg).astype(np.uint8), kernel, iterations=1) > 0

    core_fg_retention = (
        float(np.count_nonzero((pred_alpha >= 200) & core_fg)) / float(np.count_nonzero(core_fg))
        if np.any(core_fg)
        else 1.0
    )
    core_bg_removal = (
        float(np.count_nonzero((pred_alpha <= 10) & core_bg)) / float(np.count_nonzero(core_bg))
        if np.any(core_bg)
        else 1.0
    )
    return {
        "iou": iou,
        "core_fg_retention": core_fg_retention,
        "core_bg_removal": core_bg_removal,
    }


def test_protocol_conformance() -> None:
    """TraditionalSolidSegmenter must conform to Segmenter Protocol."""
    assert isinstance(TraditionalSolidSegmenter(), Segmenter)


@pytest.mark.parametrize(
    ("bg_name", "bg_rgb", "seed"),
    [
        ("white", (255, 255, 255), 2001),
        ("green", (0, 210, 40), 2002),
        ("blue", (20, 70, 230), 2003),
        ("charcoal", (36, 38, 42), 2004),
    ],
)
def test_t02_solid_separable_backgrounds_gate_a(
    bg_name: str,
    bg_rgb: tuple[int, int, int],
    seed: int,
) -> None:
    """T02 Gate A: Solid separable backgrounds must achieve IoU >= 0.99, core FG >= 0.99, core BG >= 0.99."""
    doc, gt_fg = _generate_synthetic_gt_case(seed=seed, bg_rgb=bg_rgb)
    analysis = LabBackgroundAnalyzer().analyze(doc)
    assert analysis.background_type == BackgroundType.SOLID

    res = TraditionalSolidSegmenter().segment(doc, analysis, _make_request(doc))
    assert res.models_used == ("traditional_lab_floodfill",)
    assert res.needs_review is False
    assert set(res.debug_masks.keys()) >= {
        "border_connected_bg",
        "delta_e_preview",
        "enclosed_hole_candidates",
        "cast_shadow_candidates",
    }

    metrics = _compute_gate_a_metrics(res.composite_mask.data, gt_fg)
    print(f"[GateA T02 {bg_name}] IoU={metrics['iou']:.4f} FG={metrics['core_fg_retention']:.4f} BG={metrics['core_bg_removal']:.4f}")
    assert metrics["iou"] >= 0.99
    assert metrics["core_fg_retention"] >= 0.99
    assert metrics["core_bg_removal"] >= 0.99


def test_t03_near_solid_micro_noise_and_gradient_safeguard() -> None:
    """T03: Near-solid micro-noise removes BG cleanly; gradient BG warns COMPLEX_BG_NEEDS_AI without wiping FG."""
    # Near-solid micro-noise (validation seed 2005)
    doc_ns, gt_fg_ns = _generate_synthetic_gt_case(
        seed=2005,
        bg_rgb=(242, 242, 240),
        bg_noise_sigma=2.5,
    )
    analysis_ns = LabBackgroundAnalyzer().analyze(doc_ns)
    assert analysis_ns.background_type in (BackgroundType.SOLID, BackgroundType.NEAR_SOLID)
    res_ns = TraditionalSolidSegmenter().segment(doc_ns, analysis_ns, _make_request(doc_ns))
    metrics_ns = _compute_gate_a_metrics(res_ns.composite_mask.data, gt_fg_ns)
    print(f"[GateA T03 near_solid] IoU={metrics_ns['iou']:.4f} FG={metrics_ns['core_fg_retention']:.4f} BG={metrics_ns['core_bg_removal']:.4f}")
    assert metrics_ns["iou"] >= 0.98
    assert metrics_ns["core_fg_retention"] >= 0.99

    # Smooth gradient background (validation seed 2006)
    h, w = 240, 240
    grad_y = np.linspace(250, 100, h, dtype=np.float32)[:, None]
    r_ch = np.broadcast_to(grad_y, (h, w)).astype(np.uint8)
    g_ch = np.broadcast_to(np.clip(grad_y - 20, 0, 255), (h, w)).astype(np.uint8)
    b_ch = np.full((h, w), 220, dtype=np.uint8)
    rgba = np.stack([r_ch, g_ch, b_ch, np.full((h, w), 255, dtype=np.uint8)], axis=-1)
    rgba[70:170, 70:170, :3] = (200, 40, 40)
    doc_grad = _make_doc(rgba, doc_id="t03-gradient")

    analysis_grad = LabBackgroundAnalyzer().analyze(doc_grad)
    assert analysis_grad.background_type == BackgroundType.GRADIENT_OR_MULTICOLOR

    res_grad = TraditionalSolidSegmenter().segment(doc_grad, analysis_grad, _make_request(doc_grad))
    assert res_grad.needs_review is True
    assert any(w_item.code == "COMPLEX_BG_NEEDS_AI" for w_item in res_grad.warnings)
    # Core foreground center must NOT be wiped
    assert np.all(res_grad.composite_mask.data[80:160, 80:160] == 255)


def test_t04_strict_interior_white_shirt_and_eye_whites_retained() -> None:
    """T04: Pure white shirt and eye whites inside foreground on pure white BG must stay alpha == 255."""
    doc, gt_fg = _generate_synthetic_gt_case(
        seed=2007,
        bg_rgb=(255, 255, 255),
        add_white_interior=True,
    )
    analysis = LabBackgroundAnalyzer().analyze(doc)
    res = TraditionalSolidSegmenter().segment(doc, analysis, _make_request(doc))

    alpha = res.composite_mask.data
    cx, cy = 160, 160
    # White shirt interior
    assert np.all(alpha[cy + 10 : cy + 40, cx - 22 : cx + 22] == 255)
    # Eye whites
    assert np.all(alpha[cy - 20 : cy - 16, cx - 14 : cx - 8] == 255)
    assert np.all(alpha[cy - 20 : cy - 16, cx + 8 : cx + 14] == 255)
    metrics = _compute_gate_a_metrics(alpha, gt_fg)
    print(f"[GateA T04 white_interior] IoU={metrics['iou']:.4f} FG={metrics['core_fg_retention']:.4f}")
    assert metrics["core_fg_retention"] >= 0.99


def test_t05_edge_touching_bust_up_and_multi_edge_retained() -> None:
    """T05: Bust-up touching bottom (75% width) and multi-edge touching must retain >= 0.99 foreground."""
    for label, kwargs, seed in [
        ("bust_up_bottom", {"touch_bottom": True}, 2008),
        ("multi_edge", {"touch_multi_edges": True}, 2009),
    ]:
        doc, gt_fg = _generate_synthetic_gt_case(seed=seed, bg_rgb=(255, 255, 255), **kwargs)
        analysis = LabBackgroundAnalyzer().analyze(doc)
        assert analysis.color_candidates[0].rgb == (255, 255, 255)

        res = TraditionalSolidSegmenter().segment(doc, analysis, _make_request(doc))
        metrics = _compute_gate_a_metrics(res.composite_mask.data, gt_fg)
        print(f"[GateA T05 {label}] IoU={metrics['iou']:.4f} FG={metrics['core_fg_retention']:.4f} BG={metrics['core_bg_removal']:.4f}")
        assert metrics["iou"] >= 0.99
        assert metrics["core_fg_retention"] >= 0.99
        assert metrics["core_bg_removal"] >= 0.99


def test_t06_enclosed_background_holes_default_vs_remove() -> None:
    """T06: Large enclosed arm/leg white gap + small eye-white -> default keeps both, remove removes large only."""
    h, w = 260, 260
    rgba = np.full((h, w, 4), 255, dtype=np.uint8)
    # Outer dark subject frame
    rgba[30:230, 40:220, :3] = (40, 60, 120)
    # Large enclosed pure-white gap (30x40 = 1200 px >= min_hole_area=200)
    rgba[130:170, 110:140, :3] = (255, 255, 255)
    # Small pure-white eye-white (8x8 = 64 px < min_hole_area=200)
    rgba[60:68, 90:98, :3] = (255, 255, 255)
    # Large off-white interior shirt patch (30x30, ΔE > 5 from pure white)
    rgba[75:105, 115:145, :3] = (232, 232, 238)

    doc = _make_doc(rgba, doc_id="t06-holes")
    analysis = LabBackgroundAnalyzer().analyze(doc)
    seg = TraditionalSolidSegmenter()

    # Default: remove_enclosed_holes=False -> preserves both & warns
    res_default = seg.segment(doc, analysis, _make_request(doc))
    alpha_def = res_default.composite_mask.data
    assert any(w_item.code == "ENCLOSED_BG_HOLES_DETECTED" for w_item in res_default.warnings)
    assert np.all(alpha_def[130:170, 110:140] == 255)
    assert np.all(alpha_def[60:68, 90:98] == 255)
    assert np.all(alpha_def[75:105, 115:145] == 255)
    assert np.all(res_default.debug_masks["enclosed_hole_candidates"][130:170, 110:140] == 255)
    assert np.all(res_default.debug_masks["enclosed_hole_candidates"][60:68, 90:98] == 0)

    # remove_enclosed_holes=True -> removes large pure-white gap, preserves small eye-white & off-white shirt
    res_remove = seg.segment(
        doc,
        analysis,
        _make_request(doc, parameters={"remove_enclosed_holes": True, "min_hole_area": 200}),
    )
    alpha_rem = res_remove.composite_mask.data
    assert np.all(alpha_rem[135:165, 115:135] == 0)
    assert np.all(alpha_rem[60:68, 90:98] == 255)
    assert np.all(alpha_rem[75:105, 115:145] == 255)


def test_t12_original_alpha_ceiling_enforced() -> None:
    """T12: Output alpha must never exceed document.original_alpha."""
    rgba = np.full((160, 160, 4), 255, dtype=np.uint8)
    rgba[40:120, 40:120, :3] = (180, 40, 40)
    # Semi-transparent strip across foreground
    rgba[60:80, 40:120, 3] = 90
    rgba[80:90, 40:120, 3] = 0

    doc = _make_doc(rgba, doc_id="t12-alpha", had_alpha=True)
    analysis = LabBackgroundAnalyzer().analyze(doc)
    res = TraditionalSolidSegmenter().segment(doc, analysis, _make_request(doc))

    assert np.all(res.composite_mask.data <= doc.original_alpha)
    assert np.all(res.composite_mask.data[60:80, 50:110] == 90)
    assert np.all(res.composite_mask.data[80:90, 50:110] == 0)


def test_t26_degenerate_images_segmentation_no_crash() -> None:
    """T26: 1x1, 2x2, all-transparent, all-white, all-black segment cleanly without crash."""
    analyzer = LabBackgroundAnalyzer()
    segmenter = TraditionalSolidSegmenter()

    for shape, fill in [
        ((1, 1, 4), (255, 255, 255, 255)),
        ((2, 2, 4), (0, 0, 0, 255)),
        ((48, 48, 4), (0, 0, 0, 0)),
        ((48, 48, 4), (255, 255, 255, 255)),
        ((48, 48, 4), (0, 0, 0, 255)),
    ]:
        rgba = np.zeros(shape, dtype=np.uint8)
        rgba[..., :] = fill
        doc = _make_doc(rgba, doc_id=f"seg-degen-{shape[0]}x{shape[1]}", had_alpha=(fill[3] == 0))
        analysis = analyzer.analyze(doc)
        res = segmenter.segment(doc, analysis, _make_request(doc))
        assert res.composite_mask.data.shape == shape[:2]
        assert res.composite_mask.data.dtype == np.uint8
        assert np.all(res.composite_mask.data <= doc.original_alpha)


def test_manual_bg_rgb_override_and_multi_object_naming() -> None:
    """Manual bg_rgb override must recompute against supplied RGB and extract all objects with 物件 NN names."""
    rgba = np.full((200, 240, 4), 255, dtype=np.uint8)
    # Background is pure green, but suppose user manually overrides bg_rgb=(0, 200, 0) on a mixed border
    rgba[:, :, :3] = (0, 200, 0)
    rgba[20:80, 20:90, :3] = (220, 40, 40)
    rgba[100:180, 130:220, :3] = (40, 40, 220)

    doc = _make_doc(rgba, doc_id="override-multi")
    analysis = LabBackgroundAnalyzer().analyze(doc)
    res = TraditionalSolidSegmenter().segment(
        doc,
        analysis,
        _make_request(doc, parameters={"bg_rgb": (0, 200, 0)}),
    )

    assert len(res.objects) == 2
    assert [obj.name for obj in res.objects] == ["物件 01", "物件 02"]
    assert np.all(res.composite_mask.data[0:15, :] == 0)
    assert np.all(res.composite_mask.data[30:70, 30:80] == 255)
    assert np.all(res.composite_mask.data[110:170, 140:210] == 255)


def test_cast_shadow_policy_remove_vs_keep() -> None:
    """Conservative cast shadow handling removes exterior light-gray shadow only under REMOVE_CAST_SHADOW."""
    rgba = np.full((200, 200, 4), 255, dtype=np.uint8)
    # Dark object (L < 75)
    rgba[50:120, 60:140, :3] = (30, 40, 130)
    # Light-gray neutral cast shadow adjacent to bottom of object (L ≈ 84, chroma ≈ 0, ΔE ≈ 16)
    rgba[120:145, 70:150, :3] = (210, 210, 210)

    doc = _make_doc(rgba, doc_id="cast-shadow")
    analysis = LabBackgroundAnalyzer().analyze(doc)
    seg = TraditionalSolidSegmenter()

    res_keep = seg.segment(doc, analysis, _make_request(doc, shadow_policy=ShadowPolicy.KEEP_SHADOW))
    assert np.all(res_keep.composite_mask.data[125:140, 80:140] == 255)
    assert np.all(res_keep.debug_masks["cast_shadow_candidates"] == 0)

    res_rm = seg.segment(doc, analysis, _make_request(doc, shadow_policy=ShadowPolicy.REMOVE_CAST_SHADOW))
    assert np.all(res_rm.debug_masks["cast_shadow_candidates"][125:140, 80:140] == 255)
    # Shadow attenuated significantly while dark object remains solid 255
    assert np.all(res_rm.composite_mask.data[125:140, 80:140] < 80)
    assert np.all(res_rm.composite_mask.data[60:110, 70:130] == 255)


def test_bust_up_light_shirt_preserved_under_remove_cast_shadow() -> None:
    """Regression: bust-up inner light-gray shirt touching bottom edge must stay opaque while real compact cast shadow is attenuated."""
    h, w = 320, 280
    rgba = np.full((h, w, 4), 255, dtype=np.uint8)

    # Head + neck
    rgba[40:130, 100:180, :3] = (230, 190, 165)
    # Dark jacket covering 75% of bottom width (x=35..245, y=130..320)
    rgba[130:h, 35:245, :3] = (30, 35, 50)
    # Inner light-gray shirt (RGB 220, 220, 220: L>75, chroma<8) cut off at bottom edge y = H - 1
    rgba[135:h, 95:185, :3] = (220, 220, 220)
    # Compact real cast shadow adjacent to exterior white background on left shoulder (not touching y = H - 1)
    rgba[150:190, 20:35, :3] = (215, 215, 215)

    doc = _make_doc(rgba, doc_id="bust-up-shirt-shadow")
    analysis = LabBackgroundAnalyzer().analyze(doc)
    assert analysis.metrics["edge_bottom_bg_ratio"] < 0.50

    res = TraditionalSolidSegmenter().segment(
        doc,
        analysis,
        _make_request(doc, shadow_policy=ShadowPolicy.REMOVE_CAST_SHADOW),
    )

    alpha = res.composite_mask.data
    # Inner light-gray shirt reaching y = H - 1 must remain strictly opaque (>= 240).
    assert np.all(alpha[135:h, 95:185] >= 240)
    assert np.all(res.debug_masks["cast_shadow_candidates"][135:h, 95:185] == 0)

    # Real compact cast shadow adjacent to exterior bg_bool must be detected & attenuated.
    assert np.all(res.debug_masks["cast_shadow_candidates"][150:190, 20:35] == 255)
    assert np.all(alpha[150:190, 20:35] < 120)


def test_bust_up_bottom_hem_highlight_fold_delta_e_8_preserved() -> None:
    """Regression: off-white highlight fold (ΔE ≈ 8) at y = H - 1 must not be seeded in analysis or segmentation."""
    h, w = 320, 280
    rgba = np.full((h, w, 4), 255, dtype=np.uint8)

    # Head + dark bust-up torso touching bottom edge (75% width)
    rgba[40:130, 100:180, :3] = (230, 190, 165)
    rgba[130:h, 35:245, :3] = (30, 35, 50)
    # Off-white shirt highlight fold touching bottom edge y = H - 1 (RGB 232,232,232 -> ΔE76 ≈ 8.15 from white)
    rgba[220:h, 110:170, :3] = (232, 232, 232)

    doc = _make_doc(rgba, doc_id="bust-up-hem-fold")
    analysis = LabBackgroundAnalyzer().analyze(doc)
    assert analysis.border_connected_bg_mask is not None
    assert np.all(analysis.border_connected_bg_mask[220:h, 110:170] == 0)

    seg = TraditionalSolidSegmenter()
    res_default = seg.segment(doc, analysis, _make_request(doc))
    assert np.all(res_default.composite_mask.data[220:h, 110:170] == 255)

    # Also verify with explicit bg_rgb override and custom high_delta_e
    res_override = seg.segment(
        doc,
        analysis,
        _make_request(doc, parameters={"bg_rgb": (255, 255, 255), "high_delta_e": 12.0}),
    )
    assert np.all(res_override.composite_mask.data[220:h, 110:170] == 255)


def test_cooperative_cancellation_raises_job_cancelled() -> None:
    """Cancelled CancelToken must raise JobCancelledError during segmentation."""
    rgba = np.full((64, 64, 4), 255, dtype=np.uint8)
    doc = _make_doc(rgba, doc_id="cancel-test")
    analysis = LabBackgroundAnalyzer().analyze(doc)

    with pytest.raises(JobCancelledError):
        TraditionalSolidSegmenter().segment(
            doc,
            analysis,
            _make_request(doc),
            cancel_token=_StubCancelToken(cancelled=True),
        )


def test_segmentation_module_does_not_import_qt() -> None:
    """bgtool.core.segmentation must remain decoupled from PySide6 / Qt."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, bgtool.core.segmentation; assert not any(m.startswith('PySide6') for m in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected Qt import or subprocess error: {proc.stderr}"
