"""Unit tests for v1.2 R01/R05/R07: refinement invariants, brush continuity, and multi-object ROI parity."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from bgtool.core.brush import BrushMode, BrushStroke, apply_brush_stroke
from bgtool.core.contracts import (
    CropRect,
    EdgeDecontaminationMode,
    ImageDocument,
    Mask,
    MultiObjectOutputMode,
    ObjectInstance,
)
from bgtool.core.instances import (
    DefaultInstanceService,
    build_multi_object_roi_cache,
    compose_roi_alpha_from_cache,
)
from bgtool.core.matting import apply_edge_refinement


def _make_doc(tmp_path: Path, rgba: np.ndarray, orig_alpha: np.ndarray | None = None) -> ImageDocument:
    src = tmp_path / "multi_src.png"
    Image.fromarray(rgba, mode="RGBA").save(src)
    oa = rgba[:, :, 3].copy() if orig_alpha is None else orig_alpha.copy()
    return ImageDocument(
        document_id="doc-v12",
        version=1,
        source_path=src,
        source_sha256="a" * 64,
        width=rgba.shape[1],
        height=rgba.shape[0],
        rgba=rgba.copy(),
        original_alpha=oa,
        had_alpha=True,
        color_mode="RGBA",
    )


def test_f01_f02_refinement_identity_and_20x_non_cumulative(tmp_path: Path) -> None:
    rgba = np.full((48, 48, 4), 255, dtype=np.uint8)
    rgba[12:36, 12:36, :3] = (40, 80, 120)
    raw_alpha = np.zeros((48, 48), dtype=np.uint8)
    raw_alpha[12:36, 12:36] = 255
    raw_alpha[10:38, 10:38] = np.maximum(raw_alpha[10:38, 10:38], 180)
    raw_alpha[9:39, 9:39] = np.maximum(raw_alpha[9:39, 9:39], 18)

    # F01: OFF preserves bit-identical RGB everywhere (including alpha=0)
    out_off, a_off = apply_edge_refinement(
        rgba, raw_alpha, edge_decontamination=EdgeDecontaminationMode.OFF, edge_choke_px=0.0, alpha_cutoff=0
    )
    assert np.array_equal(out_off[:, :, :3], rgba[:, :, :3])
    assert np.array_equal(a_off, raw_alpha)

    # F02: 20 recomputations from immutable (rgba, raw_alpha) match 1st result bit-identically (no cumulative drift)
    ref_rgba, ref_alpha = apply_edge_refinement(
        rgba,
        raw_alpha,
        edge_decontamination=EdgeDecontaminationMode.SEMI_TRANSPARENT_ONLY,
        edge_choke_px=1.0,
        alpha_cutoff=20,
        defringe_strength=1.0,
    )
    for _ in range(20):
        cur_rgba, cur_alpha = apply_edge_refinement(
            rgba,
            raw_alpha,
            edge_decontamination=EdgeDecontaminationMode.SEMI_TRANSPARENT_ONLY,
            edge_choke_px=1.0,
            alpha_cutoff=20,
            defringe_strength=1.0,
        )
        assert np.array_equal(cur_rgba, ref_rgba)
        assert np.array_equal(cur_alpha, ref_alpha)


def test_f03_in_place_brush_matches_immutable_reference() -> None:
    alpha = np.full((64, 64), 200, dtype=np.uint8)
    orig = np.full((64, 64), 240, dtype=np.uint8)
    orig[0:10, :] = 120

    pts = ((5.0, 5.0), (58.0, 40.0), (15.0, 55.0))
    stroke = BrushStroke(mode=BrushMode.ERASE, points=pts, radius=10.5, hardness=0.5, strength=0.75)

    ref_out, ref_dirty = apply_brush_stroke(alpha, orig, stroke, in_place=False)
    mut_buf = alpha.copy()
    mut_out, mut_dirty = apply_brush_stroke(mut_buf, orig, stroke, in_place=True)

    assert mut_out is mut_buf
    assert mut_dirty == ref_dirty
    assert np.array_equal(mut_out, ref_out)


@pytest.mark.parametrize(
    "mode,preserve_bg,selected_mask,target_idx",
    [
        (MultiObjectOutputMode.KEEP_ALL, False, (True, False, True), 0),
        (MultiObjectOutputMode.KEEP_ALL, False, (False, False, False), 1),
        (MultiObjectOutputMode.KEEP_SELECTED, False, (True, True, False), 0),
        (MultiObjectOutputMode.KEEP_SELECTED, False, (False, True, False), 0),
        (MultiObjectOutputMode.KEEP_SELECTED, False, (False, False, False), 1),
        (MultiObjectOutputMode.EXPORT_INDIVIDUAL, False, (True, False, True), 0),
        (MultiObjectOutputMode.REMOVE_SELECTED, False, (True, False, True), 1),
        (MultiObjectOutputMode.REMOVE_SELECTED, False, (True, False, True), 0),
        (MultiObjectOutputMode.REMOVE_SELECTED, True, (True, False, True), 0),
        (MultiObjectOutputMode.REMOVE_SELECTED, True, (True, False, True), 1),
        (MultiObjectOutputMode.REMOVE_SELECTED, True, (True, True, True), 2),
        (MultiObjectOutputMode.REMOVE_SELECTED, True, (False, False, False), 0),
    ],
)
def test_f07_multi_object_roi_exact_parity_across_all_modes(
    tmp_path: Path,
    mode: MultiObjectOutputMode,
    preserve_bg: bool,
    selected_mask: tuple[bool, bool, bool],
    target_idx: int,
) -> None:
    h, w = 64, 64
    rgba = np.full((h, w, 4), 200, dtype=np.uint8)
    orig_alpha = np.full((h, w), 255, dtype=np.uint8)
    orig_alpha[0:20, 0:20] = 180
    orig_alpha[45:64, 45:64] = 90
    orig_alpha[0:5, 55:64] = 0
    doc = _make_doc(tmp_path, rgba, orig_alpha=orig_alpha)

    m0 = np.zeros((h, w), dtype=np.uint8)
    m0[4:36, 4:36] = 220
    m1 = np.zeros((h, w), dtype=np.uint8)
    m1[16:50, 16:50] = 170
    m2 = np.zeros((h, w), dtype=np.uint8)
    m2[30:64, 0:40] = 255  # border-touching + overlap with m1

    base_instances = (
        ObjectInstance("obj_0", "A", CropRect(4, 4, 32, 32), Mask(m0, "m"), "m", selected=selected_mask[0]),
        ObjectInstance("obj_1", "B", CropRect(16, 16, 34, 34), Mask(m1, "m"), "m", selected=selected_mask[1]),
        ObjectInstance("obj_2", "C", CropRect(0, 30, 40, 34), Mask(m2, "m"), "m", selected=selected_mask[2]),
    )
    selected_ids = tuple(i.instance_id for i in base_instances if i.selected)
    target = base_instances[target_idx]

    svc = DefaultInstanceService()
    initial_full, _ = svc.compose_mask_with_warnings(
        doc, base_instances, mode, selected_ids, preserve_original_bg=preserve_bg
    )
    cache = build_multi_object_roi_cache(
        doc, base_instances, target.instance_id, mode, selected_ids, preserve_original_bg=preserve_bg
    )

    stroke = BrushStroke(
        mode=BrushMode.ERASE, points=((18.0, 20.0), (38.0, 42.0)), radius=9.0, hardness=0.6, strength=0.8
    )
    edited_target, dirty = apply_brush_stroke(target.mask.data, doc.original_alpha, stroke)
    assert dirty is not None

    edited_instances = tuple(
        dataclasses.replace(i, mask=Mask(edited_target, i.source_model))
        if i.instance_id == target.instance_id
        else i
        for i in base_instances
    )
    oracle_full, _ = svc.compose_mask_with_warnings(
        doc, edited_instances, mode, selected_ids, preserve_original_bg=preserve_bg
    )

    live_composed = initial_full.data.copy()
    roi_alpha = compose_roi_alpha_from_cache(cache, edited_target, doc.original_alpha, dirty)
    if roi_alpha is not None:
        x0, y0, x1, y1 = dirty.as_box()
        live_composed[y0:y1, x0:x1] = roi_alpha

    # Must match full oracle pixel-for-pixel across the entire image (and outside dirty is unchanged).
    assert np.array_equal(live_composed, oracle_full.data)
