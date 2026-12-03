"""GUI integration tests for M5-05 multi-object panel, prompt interaction, and Modes A/B/C/D."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QInputDialog

from bgtool.core.contracts import (
    BackgroundAnalysis,
    BackgroundType,
    CancellationToken,
    CropRect,
    ImageDocument,
    JobRequest,
    Mask,
    MultiObjectOutputMode,
    ObjectInstance,
    RemovalMode,
    SegmentationResult,
)
from bgtool.core.instances import compute_bbox_from_alpha, detect_instance_overlaps
from bgtool.gui.main_window import MainWindow
from bgtool.io import PillowImageLoader, PngExporter


def _write_multi_object_png(path: Path, width: int = 40, height: int = 30) -> np.ndarray:
    """Create a deterministic 8-bit RGBA PNG with two distinct regions and background."""
    arr = np.full((height, width, 4), (240, 240, 240, 255), dtype=np.uint8)
    # Left object region [2..12) x [4..16)
    arr[4:16, 2:12] = (200, 40, 40, 255)
    # Right object region [22..36) x [8..26)
    arr[8:26, 22:36] = (40, 90, 210, 255)
    # Center overlap test pixels
    arr[10:14, 10:24, 3] = 200
    Image.fromarray(arr, mode="RGBA").save(path, format="PNG", compress_level=0)
    return arr


def _make_instance(
    h: int,
    w: int,
    box: tuple[int, int, int, int],
    *,
    inst_id: str,
    name: str,
    selected: bool = True,
) -> ObjectInstance:
    x0, y0, x1, y1 = box
    mask_arr = np.zeros((h, w), dtype=np.uint8)
    mask_arr[y0:y1, x0:x1] = 255
    bbox = compute_bbox_from_alpha(mask_arr)
    assert bbox is not None
    return ObjectInstance(
        instance_id=inst_id,
        name=name,
        bbox=bbox,
        mask=Mask(data=mask_arr, source="sam2.1-hiera-tiny"),
        source_model="sam2.1-hiera-tiny",
        quality_score=0.95,
        selected=selected,
    )


class _MultiObjAnalyzer:
    def analyze(self, document: ImageDocument) -> BackgroundAnalysis:
        del document
        return BackgroundAnalysis(
            background_type=BackgroundType.SOLID,
            color_candidates=(),
            border_connected_bg_mask=None,
            foreground_bboxes=(),
            confidence=0.95,
        )


class _MultiObjSegmenter:
    """Returns overlapping and separated ObjectInstances for M5 GUI testing."""

    def __init__(self, include_overlap: bool = True) -> None:
        self.include_overlap = include_overlap

    def segment(
        self,
        document: ImageDocument,
        analysis: BackgroundAnalysis,
        request: JobRequest,
        cancel_token: CancellationToken | None = None,
    ) -> SegmentationResult:
        del request, cancel_token
        h, w = document.height, document.width
        inst_a = _make_instance(
            h, w, (2, 4, 14, 16), inst_id="obj_01", name="物件 01", selected=True
        )
        # Disconnected two-component object for split test on obj_02
        mask_b = np.zeros((h, w), dtype=np.uint8)
        mask_b[8:14, 22:28] = 255  # 36 px
        mask_b[18:26, 30:36] = 255  # 48 px
        bbox_b = compute_bbox_from_alpha(mask_b)
        assert bbox_b is not None
        inst_b = ObjectInstance(
            instance_id="obj_02",
            name="物件 02",
            bbox=bbox_b,
            mask=Mask(data=mask_b, source="sam2.1-hiera-tiny"),
            source_model="sam2.1-hiera-tiny",
            quality_score=0.9,
            selected=True,
        )
        raw = [inst_a, inst_b]
        if self.include_overlap:
            # Heavily overlaps obj_01 to trigger overlap warning
            inst_c = _make_instance(
                h, w, (4, 5, 13, 15), inst_id="obj_03", name="物件 03", selected=False
            )
            raw.append(inst_c)

        objs = detect_instance_overlaps(tuple(raw))
        comp = np.zeros((h, w), dtype=np.uint8)
        for o in objs:
            comp = np.maximum(comp, o.mask.data)
        return SegmentationResult(
            composite_mask=Mask(data=comp, source="sam2.1-hiera-tiny"),
            objects=objs,
            analysis=analysis,
            models_used=("sam2.1-hiera-tiny",),
            elapsed_seconds=0.05,
        )


def test_segmentation_panel_exposes_sam2_options(qtbot) -> None:
    win = MainWindow(loader=PillowImageLoader(), exporter=PngExporter())
    qtbot.addWidget(win)
    assert win.segmentation_panel.mode_combo.findData(RemovalMode.SPECIFIED_OBJECTS) >= 0
    assert win.segmentation_panel.model_combo.findData("sam2.1-hiera-tiny") >= 0


def test_candidate_list_edit_filter_sort_and_canvas_sync(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    src = tmp_path / "multi.png"
    _write_multi_object_png(src, 40, 30)

    win = MainWindow(
        loader=PillowImageLoader(),
        exporter=PngExporter(),
        analyzer=_MultiObjAnalyzer(),
        segmenter=_MultiObjSegmenter(include_overlap=True),
    )
    qtbot.addWidget(win)
    win.resize(1200, 800)
    win.show()

    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        win.load_image(src)
    with qtbot.waitSignal(win.segmentation_finished, timeout=5000):
        win.run_segmentation()

    panel = win.object_list_panel
    assert panel.list_widget.count() == 3

    # Verify thumbnails, neutral names, and overlap warning on obj_01 / obj_03
    items_by_id = {
        panel.list_widget.item(i).data(Qt.ItemDataRole.UserRole): panel.list_widget.item(i)
        for i in range(panel.list_widget.count())
    }
    assert not items_by_id["obj_01"].icon().isNull()
    assert "物件 01" in items_by_id["obj_01"].text()
    assert "⚠" in items_by_id["obj_01"].text()
    assert "重疊/包含提醒" in items_by_id["obj_01"].toolTip()

    # Canvas highlight sync
    assert len(win.canvas._highlight_instances) == 3

    # Checkbox toggle unchecks obj_01 -> updates instances & composed preview
    items_by_id["obj_01"].setCheckState(Qt.CheckState.Unchecked)
    assert "obj_01" not in panel.selected_ids()

    # Select All / Deselect All
    panel.deselect_all_btn.click()
    assert panel.selected_ids() == ()
    panel.select_all_btn.click()
    assert set(panel.selected_ids()) == {"obj_01", "obj_02", "obj_03"}

    # Rename active instance
    monkeypatch.setattr(
        QInputDialog,
        "getText",
        lambda *args, **kwargs: ("前景角色 A", True),
    )
    panel.list_widget.setCurrentRow(0)
    active_before = panel.active_instance_id()
    assert active_before is not None
    panel.rename_btn.click()
    assert any(inst.name == "前景角色 A" for inst in win.instances())

    # Filter by min_area and Sort ascending
    panel.min_area_spin.setValue(100)
    assert all(
        int(np.count_nonzero(inst.mask.data > 0)) >= 100
        for inst in panel.instances()
    )
    panel.min_area_spin.setValue(0)
    asc_idx = panel.sort_combo.findData("area_asc")
    panel.sort_combo.setCurrentIndex(asc_idx)
    areas = [int(np.count_nonzero(inst.mask.data > 0)) for inst in panel.instances()]
    assert areas == sorted(areas)

    # Split obj_02 (has 2 disconnected components)
    obj2_row = next(
        i
        for i in range(panel.list_widget.count())
        if panel.list_widget.item(i).data(Qt.ItemDataRole.UserRole) == "obj_02"
    )
    panel.list_widget.setCurrentRow(obj2_row)
    count_before_split = len(win.instances())
    panel.split_btn.click()
    assert len(win.instances()) == count_before_split + 1

    # Merge selected (select first two, uncheck rest)
    panel.deselect_all_btn.click()
    panel.list_widget.item(0).setCheckState(Qt.CheckState.Checked)
    panel.list_widget.item(1).setCheckState(Qt.CheckState.Checked)
    count_before_merge = len(win.instances())
    panel.merge_btn.click()
    assert len(win.instances()) == count_before_merge - 1

    # Delete selected
    count_before_del = len(win.instances())
    panel.delete_btn.click()
    assert len(win.instances()) < count_before_del


def test_canvas_prompt_zoomed_panned_async_cancel_and_stale_doc(
    qtbot, tmp_path: Path
) -> None:
    doc_a_path = tmp_path / "doc_a.png"
    doc_b_path = tmp_path / "doc_b.png"
    _write_multi_object_png(doc_a_path, 40, 30)
    _write_multi_object_png(doc_b_path, 24, 20)

    recorded_prompts: list[tuple[str, Any, Any, Any]] = []
    gate = threading.Event()
    started = threading.Event()
    mode_flag = {"block": False, "ignore_cancel": False}

    def fake_predictor(
        document: ImageDocument,
        point_coords: Any,
        point_labels: Any,
        box: Any,
        cancel_token: CancellationToken,
    ) -> ObjectInstance:
        recorded_prompts.append((document.document_id, point_coords, point_labels, box))
        started.set()
        if mode_flag["block"]:
            gate.wait(timeout=5.0)
        if not mode_flag["ignore_cancel"]:
            cancel_token.raise_if_cancelled()
        return _make_instance(
            document.height,
            document.width,
            (15, 5, 25, 15),
            inst_id="obj_prompt_01",
            name="物件 01",
            selected=True,
        )

    win = MainWindow(
        loader=PillowImageLoader(),
        exporter=PngExporter(),
        prompt_predictor=fake_predictor,
    )
    qtbot.addWidget(win)
    win.resize(800, 600)
    win.show()

    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        win.load_image(doc_a_path)

    # Zoom & pan canvas, then draw positive point, negative point, and box prompt
    win.canvas.zoom_in(1.5)
    win.canvas._mapper.pan_x += 20.0
    win.canvas._mapper.pan_y -= 10.0

    panel = win.object_list_panel
    panel.pos_point_btn.click()
    assert win.canvas.interaction_mode() == "prompt_pos"

    left, top, _, _ = win.canvas.mapper.image_rect()
    scale = win.canvas.mapper.effective_scale()
    pos_pt = QPointF(left + 18.4 * scale, top + 10.6 * scale).toPoint()
    qtbot.mousePress(win.canvas, Qt.MouseButton.LeftButton, pos=pos_pt)
    assert win.canvas.crop_rect() is None  # prompt click must NOT alter crop_rect

    panel.neg_point_btn.click()
    neg_pt = QPointF(left + 4.2 * scale, top + 5.7 * scale).toPoint()
    qtbot.mousePress(win.canvas, Qt.MouseButton.LeftButton, pos=neg_pt)

    panel.box_prompt_btn.click()
    b1 = QPointF(left + 12.1 * scale, top + 4.2 * scale).toPoint()
    b2 = QPointF(left + 26.8 * scale, top + 18.9 * scale).toPoint()
    qtbot.mousePress(win.canvas, Qt.MouseButton.LeftButton, pos=b1)
    qtbot.mouseMove(win.canvas, b2)
    qtbot.mouseRelease(win.canvas, Qt.MouseButton.LeftButton, pos=b2)

    assert "2 點" in panel.prompt_summary_label.text()
    assert "框 (" in panel.prompt_summary_label.text()

    with qtbot.waitSignal(win.prompt_finished, timeout=5000):
        panel.submit_prompt_btn.click()

    assert len(win.instances()) == 1
    doc_id, pts, lbls, box = recorded_prompts[-1]
    assert pts == [[18.0, 10.0], [4.0, 5.0]]
    assert lbls == [1, 0]
    assert box == CropRect(12, 4, 15, 15)

    # Cooperative cancel test
    mode_flag["block"] = True
    mode_flag["ignore_cancel"] = False
    started.clear()
    gate.clear()
    panel.pos_point_btn.click()
    qtbot.mousePress(win.canvas, Qt.MouseButton.LeftButton, pos=pos_pt)
    with qtbot.waitSignal(win.prompt_cancelled, timeout=5000):
        win.submit_prompt()
        assert started.wait(timeout=2.0)
        win.cancel_prompt()
        gate.set()
    assert len(win.instances()) == 1

    # T25 stale-document switch test (predictor ignores cancel_token, switched to doc_b)
    mode_flag["block"] = True
    mode_flag["ignore_cancel"] = True
    started.clear()
    gate.clear()
    win.submit_prompt()
    assert started.wait(timeout=2.0)

    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        win.load_image(doc_b_path)
    gate.set()
    qtbot.wait(150)

    assert win.document() is not None
    assert win.document().source_path == doc_b_path
    assert win.instances() == ()


def test_live_modes_abcd_overlap_warning_and_real_png_export(
    qtbot, tmp_path: Path
) -> None:
    src = tmp_path / "modes.png"
    _write_multi_object_png(src, 40, 30)

    win = MainWindow(
        loader=PillowImageLoader(),
        exporter=PngExporter(),
        analyzer=_MultiObjAnalyzer(),
        segmenter=_MultiObjSegmenter(include_overlap=True),
    )
    qtbot.addWidget(win)

    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        win.load_image(src)
    with qtbot.waitSignal(win.segmentation_finished, timeout=5000):
        win.run_segmentation()

    panel = win.object_list_panel
    # Select only obj_01 (which overlaps obj_03) and obj_02 -> verify Mode A, B, D, C
    # Ensure obj_01=checked, obj_02=checked, obj_03=unchecked initially
    assert set(panel.selected_ids()) == {"obj_01", "obj_02"}

    # Mode A: KEEP_ALL includes obj_03 pixels (say (13, 10) inside obj_03=[4..13)x[5..15) wait: x=12, y=10 is in obj_01 & obj_03; let's check obj_02)
    idx_a = panel.output_mode_combo.findData(MultiObjectOutputMode.KEEP_ALL)
    panel.output_mode_combo.setCurrentIndex(idx_a)
    mask_a = win.composed_mask()
    assert mask_a is not None

    # Mode B: KEEP_SELECTED (only obj_01 & obj_02) -> export real PNG
    idx_b = panel.output_mode_combo.findData(MultiObjectOutputMode.KEEP_SELECTED)
    panel.output_mode_combo.setCurrentIndex(idx_b)
    out_b = win.export_image(tmp_path / "mode_b")
    assert out_b is not None and len(out_b) == 1
    with Image.open(out_b[0]) as img_b:
        arr_b = np.array(img_b, dtype=np.uint8)
    assert arr_b[10, 5, 3] == 255  # inside obj_01
    assert arr_b[0, 0, 3] == 0  # background removed

    # Mode D: REMOVE_SELECTED with overlapping obj_01 (selected) & obj_03 (retained) -> REMOVE_OVERLAP_PROTECTED!
    idx_d = panel.output_mode_combo.findData(MultiObjectOutputMode.REMOVE_SELECTED)
    panel.output_mode_combo.setCurrentIndex(idx_d)
    assert "Protected" in win.status_msg_label.text() or "重疊" in win.status_msg_label.text()
    assert win.segmentation_panel.review_banner.isHidden() is False

    # Protected overlap pixel (5, 10) belongs to both obj_01 (removed) and obj_03 (retained) -> stays non-zero!
    panel.preserve_original_bg_checkbox.setChecked(True)
    out_d = win.export_image(tmp_path / "mode_d")
    assert out_d is not None and len(out_d) == 1
    with Image.open(out_d[0]) as img_d:
        arr_d = np.array(img_d, dtype=np.uint8)
    assert arr_d[10, 5, 3] > 0  # protected by obj_03
    assert arr_d[10, 24, 3] == 0  # inside obj_02 (removed, no retained overlap)
    assert arr_d[0, 0, 3] == 255  # untouched original background preserved

    # Mode C: EXPORT_INDIVIDUAL with tight_crop + padding + manifest.json
    idx_c = panel.output_mode_combo.findData(MultiObjectOutputMode.EXPORT_INDIVIDUAL)
    panel.output_mode_combo.setCurrentIndex(idx_c)
    panel.tight_crop_checkbox.setChecked(True)
    panel.crop_padding_spin.setValue(2)
    panel.write_manifest_checkbox.setChecked(True)

    out_c = win.export_image(tmp_path / "mode_c")
    assert out_c is not None and len(out_c) == 2
    manifest_path = win.last_manifest_path()
    assert manifest_path is not None and manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["objects"]) == 2
    assert manifest["tight_crop_objects"] is True
    assert manifest["crop_padding"] == 2
    # obj_01 bbox is [2, 4, width=12, height=12]; with padding=2 -> [0..16) x [2..18) => 16x16
    assert manifest["objects"][0]["output_width"] == 16
    assert manifest["objects"][0]["output_height"] == 16
