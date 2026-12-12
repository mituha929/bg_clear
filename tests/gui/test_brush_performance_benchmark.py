"""Automated GUI regression test verifying zero hot-path full rebuilds/filters during brush drag."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

import bgtool.core.drawing as drawing_mod
import bgtool.core.matting as matting_mod
import bgtool.gui.image_canvas as canvas_mod
import bgtool.gui.main_window as mw_mod
from bgtool.core.contracts import CropRect, Mask, MultiObjectOutputMode, ObjectInstance
from bgtool.core.drawing import DrawingStyle
from bgtool.core.instances import DefaultInstanceService
from bgtool.gui.image_canvas import ImageCanvas
from bgtool.gui.main_window import MainWindow


def test_zero_hot_path_full_rebuilds_and_fast_move_latency(qtbot, tmp_path: Path, monkeypatch) -> None:
    h, w = 1024, 1024
    rgba = np.full((h, w, 4), 255, dtype=np.uint8)
    rgba[100:900, 100:900, :3] = (40, 60, 80)
    src = tmp_path / "bench_1024.png"
    Image.fromarray(rgba, mode="RGBA").save(src)

    counts = {
        "apply_edge_refinement": 0,
        "composite_rgba_over": 0,
        "_rebuild_display_image": 0,
        "_apply_view_mode": 0,
        "compose_mask_with_warnings": 0,
    }
    orig_ref = matting_mod.apply_edge_refinement
    orig_comp = drawing_mod.composite_rgba_over
    orig_reb = ImageCanvas._rebuild_display_image
    orig_view = MainWindow._apply_view_mode
    orig_cw = DefaultInstanceService.compose_mask_with_warnings

    def w_ref(*a, **kw):
        counts["apply_edge_refinement"] += 1
        return orig_ref(*a, **kw)

    def w_comp(*a, **kw):
        counts["composite_rgba_over"] += 1
        return orig_comp(*a, **kw)

    def w_reb(self, *a, **kw):
        counts["_rebuild_display_image"] += 1
        return orig_reb(self, *a, **kw)

    def w_view(self, *a, **kw):
        counts["_apply_view_mode"] += 1
        return orig_view(self, *a, **kw)

    def w_cw(self, *a, **kw):
        counts["compose_mask_with_warnings"] += 1
        return orig_cw(self, *a, **kw)

    monkeypatch.setattr(matting_mod, "apply_edge_refinement", w_ref)
    monkeypatch.setattr(mw_mod, "apply_edge_refinement", w_ref)
    monkeypatch.setattr(drawing_mod, "composite_rgba_over", w_comp)
    monkeypatch.setattr(mw_mod, "composite_rgba_over", w_comp)
    monkeypatch.setattr(ImageCanvas, "_rebuild_display_image", w_reb)
    monkeypatch.setattr(MainWindow, "_apply_view_mode", w_view)
    monkeypatch.setattr(DefaultInstanceService, "compose_mask_with_warnings", w_cw)

    win = MainWindow()
    qtbot.addWidget(win)
    win.resize(1200, 800)
    win.show()
    win.load_image(src)
    qtbot.waitUntil(lambda: win.document() is not None, timeout=5000)

    mask_arr = np.zeros((h, w), dtype=np.uint8)
    mask_arr[100:900, 100:900] = 255
    inst = ObjectInstance("obj_1", "Obj", CropRect(100, 100, 800, 800), Mask(mask_arr.copy(), "b"), "b", selected=True)
    win._instances = (inst,)
    win._edit_history.reset_for_document(win.document(), base_composite=mask_arr.copy(), base_instances=(inst,))
    win._brush_target_id = "obj_1"
    win._drawing_layer.apply_stroke([(50.0, 50.0), (150.0, 50.0)], DrawingStyle(radius=3.0))
    win.segmentation_panel.decontaminate_checkbox.setChecked(True)
    win.segmentation_panel.edge_choke_spin.setValue(1.0)
    win._bump_mask_revision()
    win._refresh_instances_and_preview()
    qtbot.waitUntil(lambda: not win._refinement_coordinator.is_running, timeout=3000)

    for view_mode in ("side_by_side", "overlay", "result_only"):
        idx = win.segmentation_panel.view_mode_combo.findData(view_mode)
        win.segmentation_panel.view_mode_combo.setCurrentIndex(idx)
        win.brush_panel.set_brush_mode("brush_erase", emit=True)
        win.brush_panel.radius_spin.setValue(24.0)

        for k in counts:
            counts[k] = 0

        win._on_brush_stroke_started(200.0, 200.0, "brush_erase")
        t0 = time.perf_counter()
        for step in range(40):
            x0 = 200.0 + step * 5.0
            win._on_brush_stroke_moved(x0, 200.0, x0 + 5.0, 200.0, "brush_erase")
            win.result_canvas.repaint() if win.result_canvas.isVisible() else None
            win.canvas.repaint() if win.canvas.isVisible() else None
        per_move_ms = (time.perf_counter() - t0) * 1000.0 / 40.0

        # Zero full-image expensive calls on drag hot path across all 3 modes!
        assert counts["apply_edge_refinement"] == 0, f"{view_mode}: {counts}"
        assert counts["composite_rgba_over"] == 0, f"{view_mode}: {counts}"
        assert counts["_rebuild_display_image"] == 0, f"{view_mode}: {counts}"
        assert counts["_apply_view_mode"] == 0, f"{view_mode}: {counts}"
        assert counts["compose_mask_with_warnings"] == 0, f"{view_mode}: {counts}"
        assert per_move_ms < 10.0, f"{view_mode} move mean too slow: {per_move_ms:.2f}ms"

        win._on_brush_stroke_finished(((200.0, 200.0), (400.0, 200.0)), "brush_erase")
        qtbot.waitUntil(lambda: not win._refinement_coordinator.is_running, timeout=3000)

    win.close()
