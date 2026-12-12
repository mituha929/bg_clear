"""Deterministic async race, cancellation, snapshot export, and memory bound tests (F04-F16)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent

from bgtool.core.contracts import CropRect, Mask, OutputConfig
from bgtool.core.drawing import DrawingStyle, DrawingTool
from bgtool.core.matting import apply_edge_refinement
from bgtool.gui.main_window import MainWindow


def _save_test_image(path: Path, w: int = 80, h: int = 80) -> Path:
    rgba = np.full((h, w, 4), 255, dtype=np.uint8)
    rgba[15:65, 15:65, :3] = (35, 50, 75)
    rgba[14:66, 14:66, :3] = np.where(rgba[14:66, 14:66, :3] == 255, 220, rgba[14:66, 14:66, :3])
    Image.fromarray(rgba, mode="RGBA").save(path)
    return path


def _load_with_mask(qtbot, win: MainWindow, path: Path) -> None:
    resolved = path.resolve()
    win.load_image(path)
    qtbot.waitUntil(
        lambda: win.document() is not None and win.document().source_path.resolve() == resolved,
        timeout=5000,
    )
    doc = win.document()
    assert doc is not None
    mask = np.zeros((doc.height, doc.width), dtype=np.uint8)
    mask[15:65, 15:65] = 255
    mask[13:67, 13:67] = np.maximum(mask[13:67, 13:67], 110)
    win._composed_mask = Mask(data=mask, source="test")
    win._edit_history.set_base_masks(mask)
    win._bump_mask_revision()
    win._apply_view_mode(win.segmentation_panel.view_mode(), force=True)


def test_f09_f10_f13_deterministic_worker_race_barrier_and_error_retry(qtbot, tmp_path: Path) -> None:
    src = _save_test_image(tmp_path / "race.png")
    win = MainWindow()
    qtbot.addWidget(win)
    win._refinement_coordinator.set_debounce_ms(0)
    _load_with_mask(qtbot, win, src)

    call_log: list[tuple[int, float]] = []
    job1_started = threading.Event()
    release_job1 = threading.Event()
    should_fail = {"flag": False}

    def controlled_refine(rgba, alpha, **kwargs):
        choke = float(kwargs.get("edge_choke_px", 0.0))
        idx = len(call_log) + 1
        call_log.append((idx, choke))
        if idx == 1:
            job1_started.set()
            assert release_job1.wait(timeout=3.0)
        if should_fail["flag"]:
            raise RuntimeError("simulated filter failure")
        return apply_edge_refinement(rgba, alpha, **kwargs)

    win._refinement_coordinator.set_refine_fn(controlled_refine)

    # Trigger job 1 (choke = 1.0)
    win.segmentation_panel.edge_choke_spin.setValue(1.0)
    assert job1_started.wait(timeout=2.0)

    # F09/F10: While job 1 is blocked in worker, start a brush stroke -> invalidates job 1!
    win.brush_panel.set_brush_mode("brush_erase", emit=True)
    win._on_brush_stroke_started(30.0, 30.0, "brush_erase")
    assert win._live_stroke_mask is not None

    # Release job 1 -> must be discarded as stale and must NOT overwrite live stroke!
    release_job1.set()
    qtbot.waitUntil(lambda: not win._refinement_coordinator.is_running, timeout=3000)
    assert win._refinement_coordinator.stale_discarded >= 1
    assert win._cached_refined_rgba is None
    assert win.result_canvas._refined_rgba is None

    # Finish stroke -> triggers job 2 with latest mask revision
    win._on_brush_stroke_finished(((30.0, 30.0),), "brush_erase")
    qtbot.waitUntil(lambda: win._cached_refined_rgba is not None, timeout=3000)
    assert win._refinement_coordinator.in_flight_max <= 1
    assert win._refinement_coordinator.pending_max <= 1

    # F14: Turning OFF discards old ON result & runs 0 new workers
    before_jobs = win._refinement_coordinator.jobs_started
    win.segmentation_panel.edge_choke_spin.setValue(0.0)
    assert win._cached_refined_rgba is None
    assert win.result_canvas._refined_rgba is None
    assert win._refinement_coordinator.jobs_started == before_jobs

    # F13: Simulated worker error keeps raw mask intact & shows clear status, then retry succeeds
    should_fail["flag"] = True
    win.segmentation_panel.edge_choke_spin.setValue(1.2)
    qtbot.waitUntil(lambda: "失敗" in win.status_msg_label.text(), timeout=3000)
    assert win._cached_refined_key is None

    should_fail["flag"] = False
    win.segmentation_panel.edge_choke_spin.setValue(1.4)
    qtbot.waitUntil(lambda: win._cached_refined_rgba is not None, timeout=3000)
    win.close()


def test_f11_cross_document_same_size_and_name_rejection(qtbot, tmp_path: Path) -> None:
    d1 = tmp_path / "dir1"
    d2 = tmp_path / "dir2"
    d1.mkdir()
    d2.mkdir()
    p1 = _save_test_image(d1 / "same.png", 64, 64)
    p2 = _save_test_image(d2 / "same.png", 64, 64)

    win = MainWindow()
    qtbot.addWidget(win)
    win._refinement_coordinator.set_debounce_ms(0)
    _load_with_mask(qtbot, win, p1)

    job_started = threading.Event()
    release_job = threading.Event()

    def slow_refine(rgba, alpha, **kwargs):
        job_started.set()
        release_job.wait(timeout=3.0)
        return apply_edge_refinement(rgba, alpha, **kwargs)

    win._refinement_coordinator.set_refine_fn(slow_refine)
    win.segmentation_panel.edge_choke_spin.setValue(1.0)
    assert job_started.wait(timeout=2.0)

    # Switch to a different document with the exact same filename and pixel dimensions!
    _load_with_mask(qtbot, win, p2)
    release_job.set()
    qtbot.waitUntil(
        lambda: not win._refinement_coordinator.is_running
        and win._refinement_coordinator.stale_discarded >= 1,
        timeout=3000,
    )
    assert win._cached_refined_rgba is None  # old doc refinement was discarded, never poisoned doc2
    assert win._refinement_coordinator.stale_discarded >= 1
    win.close()


def test_f12_export_snapshot_isolation_while_editing(qtbot, tmp_path: Path) -> None:
    src = _save_test_image(tmp_path / "exp_src.png", 64, 64)
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    win = MainWindow()
    qtbot.addWidget(win)
    _load_with_mask(qtbot, win, src)
    win.segmentation_panel.decontaminate_checkbox.setChecked(True)
    win.segmentation_panel.edge_choke_spin.setValue(1.0)

    # Trigger async export directly while edits happen immediately after!
    with qtbot.waitSignal(win.export_finished, timeout=5000) as sig:
        exp_id = win.export_image_async(output_dir=out_dir, include_mask=True)
        assert exp_id is not None
        # Mutate drawing layer immediately after snapshot was taken
        win._drawing_layer.apply_shape(
            (0.0, 0.0),
            (63.0, 63.0),
            tool=DrawingTool.RECTANGLE,
            style=DrawingStyle(color=(255, 0, 0), radius=4.0, opacity=1.0, filled=True),
        )

    out_paths = sig.args[0]
    exported_arr = np.asarray(Image.open(out_paths[0]), dtype=np.uint8)
    # The red rectangle drawn AFTER export_image_async started must NOT appear in exported file!
    assert tuple(exported_arr[32, 32, :3]) != (255, 0, 0)
    win.close()


def test_f04_f06_f16_stroke_cancellation_overlay_roi_and_50_strokes_bounded(qtbot, tmp_path: Path) -> None:
    src = _save_test_image(tmp_path / "stress.png", 128, 128)
    win = MainWindow()
    qtbot.addWidget(win)
    win.resize(900, 650)
    win.show()
    _load_with_mask(qtbot, win, src)

    # Switch to overlay mode & verify Escape cancels in-progress stroke cleanly
    win.segmentation_panel.view_mode_combo.setCurrentIndex(
        win.segmentation_panel.view_mode_combo.findData("overlay")
    )
    win.brush_panel.set_brush_mode("brush_erase", emit=True)
    win._on_brush_stroke_started(40.0, 40.0, "brush_erase")
    win.canvas._is_brushing = True
    esc_evt = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    win.canvas.keyPressEvent(esc_evt)
    assert not win.canvas._is_brushing
    assert win._live_stroke_mask is None
    assert not win._edit_history.has_manual_edits()

    # F16: 50 consecutive strokes stay bounded in threads, queues, and history capacity
    win.segmentation_panel.view_mode_combo.setCurrentIndex(
        win.segmentation_panel.view_mode_combo.findData("side_by_side")
    )
    for i in range(50):
        x = 20.0 + (i % 20) * 3.0
        y = 20.0 + (i // 20) * 5.0
        win._on_brush_stroke_started(x, y, "brush_erase")
        win._on_brush_stroke_moved(x, y, x + 2.0, y, "brush_erase")
        win._on_brush_stroke_finished(((x, y), (x + 2.0, y)), "brush_erase")

    assert win._refinement_coordinator.active_threads_count <= 1
    assert win._edit_history.undo_count() <= 50
    win.close()
