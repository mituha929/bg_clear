"""GUI integration tests for M6-03 manual brush panel, canvas painting, Undo/Redo, and T21."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, Qt

from bgtool.core.contracts import (
    BackgroundAnalysis,
    BackgroundType,
    CancellationToken,
    EdgeDecontaminationMode,
    ImageDocument,
    JobRequest,
    Mask,
    MultiObjectOutputMode,
    ObjectInstance,
    SegmentationResult,
)
from bgtool.core.instances import compute_bbox_from_alpha
from bgtool.gui.main_window import MainWindow
from bgtool.io import PillowImageLoader, PngExporter
from bgtool.services.edit_history import COMPOSITE_TARGET_ID


def _write_brush_test_png(path: Path, width: int = 48, height: int = 40) -> np.ndarray:
    """Create 8-bit RGBA PNG with opaque, semi-transparent (alpha=120), and transparent (alpha=0) zones."""
    arr = np.zeros((height, width, 4), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            if x < 10 and y < 10:
                alpha = 0
            elif 10 <= x < 20:
                alpha = 120
            else:
                alpha = 255
            arr[y, x] = ((x * 5 + 20) % 256, (y * 6 + 40) % 256, 150, alpha)
    # Distinct hidden RGB under alpha=0
    arr[4, 4] = (222, 111, 33, 0)
    Image.fromarray(arr, mode="RGBA").save(path, format="PNG", compress_level=0)
    return arr


class _BrushTestAnalyzer:
    def analyze(self, document: ImageDocument) -> BackgroundAnalysis:
        del document
        return BackgroundAnalysis(
            background_type=BackgroundType.SOLID,
            color_candidates=(),
            border_connected_bg_mask=None,
            foreground_bboxes=(),
            confidence=0.95,
        )


class _BrushTestSegmenter:
    """Configurable stub segmenter returning deterministic baseline masks and objects."""

    def __init__(self, *, fg_value: int = 255, with_instances: bool = True) -> None:
        self.fg_value = fg_value
        self.with_instances = with_instances
        self.call_count = 0

    def segment(
        self,
        document: ImageDocument,
        analysis: BackgroundAnalysis,
        request: JobRequest,
        cancel_token: CancellationToken | None = None,
    ) -> SegmentationResult:
        del request, cancel_token
        self.call_count += 1
        h, w = document.height, document.width

        if self.with_instances:
            m1 = np.zeros((h, w), dtype=np.uint8)
            m1[12:28, 12:28] = self.fg_value
            m1 = np.minimum(m1, document.original_alpha)
            b1 = compute_bbox_from_alpha(m1)
            assert b1 is not None
            inst1 = ObjectInstance(
                instance_id="obj_01",
                name="物件 01",
                bbox=b1,
                mask=Mask(data=m1, source="stub"),
                source_model="stub",
                selected=True,
            )

            m2 = np.zeros((h, w), dtype=np.uint8)
            m2[20:36, 32:44] = self.fg_value
            m2 = np.minimum(m2, document.original_alpha)
            b2 = compute_bbox_from_alpha(m2)
            assert b2 is not None
            inst2 = ObjectInstance(
                instance_id="obj_02",
                name="物件 02",
                bbox=b2,
                mask=Mask(data=m2, source="stub"),
                source_model="stub",
                selected=True,
            )
            objects = (inst1, inst2)
            comp = np.maximum(m1, m2)
        else:
            objects = ()
            comp = np.zeros((h, w), dtype=np.uint8)
            comp[10:30, 12:36] = self.fg_value
            comp = np.minimum(comp, document.original_alpha)

        return SegmentationResult(
            composite_mask=Mask(data=comp, source="stub"),
            objects=objects,
            analysis=analysis,
            models_used=("stub",),
            elapsed_seconds=0.02,
        )


def _stroke_on_canvas(
    qtbot,
    canvas,
    p1_img: tuple[float, float],
    p2_img: tuple[float, float],
) -> None:
    """Perform a left-button mouse brush stroke in image coordinates on `canvas`."""
    left, top, _, _ = canvas.mapper.image_rect()
    scale = canvas.mapper.effective_scale()
    w1 = QPointF(left + p1_img[0] * scale, top + p1_img[1] * scale).toPoint()
    w2 = QPointF(left + p2_img[0] * scale, top + p2_img[1] * scale).toPoint()
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=w1)
    qtbot.mouseMove(canvas, w2)
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=w2)


def test_target_indicator_badge_and_switching(qtbot, tmp_path: Path) -> None:
    src = tmp_path / "badge.png"
    _write_brush_test_png(src, 48, 40)

    win = MainWindow(
        loader=PillowImageLoader(),
        exporter=PngExporter(),
        analyzer=_BrushTestAnalyzer(),
        segmenter=_BrushTestSegmenter(with_instances=True),
    )
    qtbot.addWidget(win)
    win.show()

    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        win.load_image(src)
    assert "綜合遮罩" in win.brush_panel.target_indicator_label.text()

    with qtbot.waitSignal(win.segmentation_finished, timeout=5000):
        win.run_segmentation()

    idx_obj1 = win.brush_panel.target_combo.findData("obj_01")
    idx_obj2 = win.brush_panel.target_combo.findData("obj_02")
    assert idx_obj1 >= 0 and idx_obj2 >= 0

    win.brush_panel.target_combo.setCurrentIndex(idx_obj2)
    assert "物件 02 (obj_02)" in win.brush_panel.target_indicator_label.text()

    idx_comp = win.brush_panel.target_combo.findData(COMPOSITE_TARGET_ID)
    win.brush_panel.target_combo.setCurrentIndex(idx_comp)
    assert "綜合遮罩" in win.brush_panel.target_indicator_label.text()


def test_zoomed_panned_erase_restore_alpha_cap_and_undo_redo_t21(
    qtbot, tmp_path: Path
) -> None:
    src = tmp_path / "brush_t21.png"
    src_arr = _write_brush_test_png(src, 48, 40)

    win = MainWindow(
        loader=PillowImageLoader(),
        exporter=PngExporter(),
        analyzer=_BrushTestAnalyzer(),
        segmenter=_BrushTestSegmenter(with_instances=False),
    )
    qtbot.addWidget(win)
    win.resize(900, 650)
    win.show()

    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        win.load_image(src)
    with qtbot.waitSignal(win.segmentation_finished, timeout=5000):
        win.run_segmentation()

    doc = win.document()
    assert doc is not None
    baseline = win._edit_history.get_mask(COMPOSITE_TARGET_ID).copy()
    assert baseline[20, 25] == 255  # inside opaque foreground
    assert baseline[20, 35] == 255  # untouched outside stroke
    assert baseline[4, 4] == 0  # original_alpha == 0

    # Zoom & pan canvas, configure brush
    win.canvas.zoom_in(1.4)
    win.canvas._mapper.pan_x += 18.0
    win.canvas._mapper.pan_y -= 12.0

    bp = win.brush_panel
    bp.radius_spin.setValue(4.0)
    bp.hardness_spin.setValue(100)
    bp.strength_spin.setValue(100)

    # Stroke 1: Erase around (24, 20) -> removes foreground, leaves (35, 20) untouched
    bp.erase_btn.click()
    assert win.canvas.interaction_mode() == "brush_erase"
    assert win.canvas.crop_rect() is None
    _stroke_on_canvas(qtbot, win.canvas, (23.5, 20.5), (25.5, 20.5))

    after_erase = win._edit_history.get_mask(COMPOSITE_TARGET_ID)
    assert after_erase[20, 24] == 0
    assert after_erase[20, 35] == baseline[20, 35]  # untouched pixel identical
    assert doc.rgba.flags.writeable is False
    np.testing.assert_array_equal(doc.rgba, src_arr)

    # Stroke 2: Restore across semi-transparent (15, 20, orig=120) and transparent (4, 4, orig=0)
    bp.restore_btn.click()
    _stroke_on_canvas(qtbot, win.canvas, (14.5, 20.5), (15.5, 20.5))
    _stroke_on_canvas(qtbot, win.canvas, (3.5, 4.5), (4.5, 4.5))

    after_restore = win._edit_history.get_mask(COMPOSITE_TARGET_ID)
    assert after_restore[20, 15] == 120  # strictly capped by original_alpha=120!
    assert after_restore[4, 4] == 0  # strictly capped by original_alpha=0!

    # Multi-step Undo/Redo via toolbar actions & methods
    assert win.undo_action.isEnabled() is True
    win.undo_action.trigger()  # undo transparent stroke (no-op diff wasn't recorded -> undoes semi-transparent restore!)
    after_undo1 = win._edit_history.get_mask(COMPOSITE_TARGET_ID)
    assert after_undo1[20, 15] == after_erase[20, 15]

    win.undo()  # undo erase
    np.testing.assert_array_equal(
        win._edit_history.get_mask(COMPOSITE_TARGET_ID), baseline
    )
    assert win.undo_action.isEnabled() is False
    assert win.redo_action.isEnabled() is True

    win.redo_action.trigger()  # redo erase
    np.testing.assert_array_equal(
        win._edit_history.get_mask(COMPOSITE_TARGET_ID), after_erase
    )

    # Reset back to model baseline (reversible via undo!)
    bp.reset_base_btn.click()
    np.testing.assert_array_equal(
        win._edit_history.get_mask(COMPOSITE_TARGET_ID), baseline
    )
    win.undo()
    np.testing.assert_array_equal(
        win._edit_history.get_mask(COMPOSITE_TARGET_ID), after_erase
    )


def test_instance_targeted_brush_and_mode_c_export_preserves_rgb(
    qtbot, tmp_path: Path
) -> None:
    src = tmp_path / "inst_brush.png"
    src_arr = _write_brush_test_png(src, 48, 40)

    win = MainWindow(
        loader=PillowImageLoader(),
        exporter=PngExporter(),
        analyzer=_BrushTestAnalyzer(),
        segmenter=_BrushTestSegmenter(with_instances=True),
    )
    qtbot.addWidget(win)
    win.resize(900, 650)
    win.show()

    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        win.load_image(src)
    with qtbot.waitSignal(win.segmentation_finished, timeout=5000):
        win.run_segmentation()

    obj2_before = next(i for i in win.instances() if i.instance_id == "obj_02").mask.data.copy()

    # Target obj_01 explicitly and erase at (20, 20)
    idx_obj1 = win.brush_panel.target_combo.findData("obj_01")
    win.brush_panel.target_combo.setCurrentIndex(idx_obj1)
    assert "物件 01 (obj_01)" in win.brush_panel.target_indicator_label.text()

    win.brush_panel.radius_spin.setValue(3.0)
    win.brush_panel.hardness_spin.setValue(100)
    win.brush_panel.erase_btn.click()
    _stroke_on_canvas(qtbot, win.canvas, (20.5, 20.5), (21.5, 20.5))

    obj1_after = next(i for i in win.instances() if i.instance_id == "obj_01").mask.data
    obj2_after = next(i for i in win.instances() if i.instance_id == "obj_02").mask.data
    assert obj1_after[20, 20] == 0
    np.testing.assert_array_equal(obj2_after, obj2_before)  # obj_02 untouched!

    # Export in Mode C (EXPORT_INDIVIDUAL) with EdgeDecontaminationMode.OFF
    idx_c = win.object_list_panel.output_mode_combo.findData(
        MultiObjectOutputMode.EXPORT_INDIVIDUAL
    )
    win.object_list_panel.output_mode_combo.setCurrentIndex(idx_c)
    win.segmentation_panel.decontaminate_checkbox.setChecked(False)
    out_paths = win.export_image(tmp_path / "mode_c_brush")
    assert out_paths is not None and len(out_paths) == 2

    with Image.open(out_paths[0]) as exported_obj1:
        exp_arr = np.array(exported_obj1, dtype=np.uint8)
    assert exp_arr[20, 20, 3] == 0  # erased pixel alpha == 0
    # Original RGB preserved completely under EdgeDecontaminationMode.OFF
    np.testing.assert_array_equal(exp_arr[:, :, :3], src_arr[:, :, :3])


def test_rerun_segmentation_with_manual_edits_cancel_preserve_clear(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    src = tmp_path / "rerun.png"
    _write_brush_test_png(src, 48, 40)

    seg = _BrushTestSegmenter(fg_value=240, with_instances=False)
    win = MainWindow(
        loader=PillowImageLoader(),
        exporter=PngExporter(),
        analyzer=_BrushTestAnalyzer(),
        segmenter=seg,
    )
    qtbot.addWidget(win)
    win.resize(900, 650)
    win.show()

    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        win.load_image(src)
    with qtbot.waitSignal(win.segmentation_finished, timeout=5000):
        win.run_segmentation()

    # Erase pixel (25, 20) manually
    win.brush_panel.radius_spin.setValue(3.0)
    win.brush_panel.hardness_spin.setValue(100)
    win.brush_panel.erase_btn.click()
    _stroke_on_canvas(qtbot, win.canvas, (25.5, 20.5), (25.5, 20.5))
    assert win._edit_history.has_manual_edits() is True
    assert win._edit_history.get_mask(COMPOSITE_TARGET_ID)[20, 25] == 0

    # 1. Cancel re-run -> aborts without starting segmenter or altering manual edits
    monkeypatch.setattr(win, "_confirm_rerun_with_manual_edits", lambda: "cancel")
    assert win.run_segmentation() is None
    assert seg.call_count == 1
    assert win._edit_history.get_mask(COMPOSITE_TARGET_ID)[20, 25] == 0

    # 2. Preserve manual edits on re-run with updated model fg_value=200
    seg.fg_value = 200
    monkeypatch.setattr(win, "_confirm_rerun_with_manual_edits", lambda: "preserve")
    with qtbot.waitSignal(win.segmentation_finished, timeout=5000):
        win.run_segmentation()
    assert seg.call_count == 2
    preserved = win._edit_history.get_mask(COMPOSITE_TARGET_ID)
    assert preserved[20, 25] == 0  # manual erase preserved!
    assert preserved[20, 34] == 200  # untouched pixel updated to new model baseline!
    assert win._edit_history.can_undo() is True

    # 3. Clear manual edits on re-run with fg_value=180
    seg.fg_value = 180
    monkeypatch.setattr(win, "_confirm_rerun_with_manual_edits", lambda: "clear")
    with qtbot.waitSignal(win.segmentation_finished, timeout=5000):
        win.run_segmentation()
    assert seg.call_count == 3
    cleared = win._edit_history.get_mask(COMPOSITE_TARGET_ID)
    assert cleared[20, 25] == 180  # manual edit discarded, uses new baseline!
    assert win._edit_history.has_manual_edits() is False
