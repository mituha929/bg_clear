"""GUI integration tests for M7-02 BatchPanel, BatchWorker, cancellation, and T17/T24/T25."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtWidgets import QApplication

from bgtool.core.contracts import (
    BackgroundAnalysis,
    BackgroundType,
    CancellationToken,
    DiagnosticWarning,
    ImageDocument,
    JobRequest,
    JobStatus,
    Mask,
    SegmentationResult,
    WarningLevel,
)
from bgtool.gui.main_window import MainWindow
from bgtool.io import PillowImageLoader, PngExporter


def _write_png(path: Path, width: int = 40, height: int = 30, color=(120, 180, 90, 255)) -> None:
    arr = np.full((height, width, 4), color, dtype=np.uint8)
    Image.fromarray(arr, mode="RGBA").save(path, format="PNG", compress_level=0)


def _write_16bit_tiff(path: Path, width: int = 20, height: int = 20) -> None:
    arr = np.full((height, width), 30000, dtype=np.uint16)
    Image.frombytes("I;16", (width, height), arr.tobytes()).save(path, format="TIFF")


class _BatchStubAnalyzer:
    def analyze(self, document: ImageDocument) -> BackgroundAnalysis:
        del document
        return BackgroundAnalysis(
            background_type=BackgroundType.SOLID,
            color_candidates=(),
            border_connected_bg_mask=None,
            foreground_bboxes=(),
            confidence=0.95,
        )


class _BatchStubSegmenter:
    """Configurable segmenter for batch UI tests (review, slow cancel, call tracking)."""

    def __init__(
        self,
        *,
        review_names: set[str] | None = None,
        gate_on_name: str | None = None,
    ) -> None:
        self.review_names = review_names or set()
        self.gate_on_name = gate_on_name
        self.gate = threading.Event()
        self.entered_gate = threading.Event()
        self.processed_names: list[str] = []

    def segment(
        self,
        document: ImageDocument,
        analysis: BackgroundAnalysis,
        request: JobRequest,
        cancel_token: CancellationToken | None = None,
    ) -> SegmentationResult:
        del request
        name = document.source_path.name
        self.processed_names.append(name)

        if self.gate_on_name == name:
            self.entered_gate.set()
            self.gate.wait(timeout=5.0)
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        h, w = document.height, document.width
        mask = np.full((h, w), 255, dtype=np.uint8)
        needs_review = name in self.review_names
        warnings = (
            (
                DiagnosticWarning(
                    code="LOW_CONFIDENCE",
                    level=WarningLevel.WARNING,
                    message="低信心結果，建議人工複核",
                ),
            )
            if needs_review
            else ()
        )
        return SegmentationResult(
            composite_mask=Mask(data=mask, source="batch_stub"),
            objects=(),
            analysis=analysis,
            models_used=("batch_stub",),
            elapsed_seconds=0.01,
            needs_review=needs_review,
            warnings=warnings,
        )


def test_mixed_valid_corrupt_16bit_retry_and_review_inspection_t24_t31(
    qtbot, tmp_path: Path
) -> None:
    valid_path = tmp_path / "valid.png"
    review_path = tmp_path / "review.png"
    corrupt_path = tmp_path / "corrupt.png"
    tiff16_path = tmp_path / "depth16.tif"
    out_dir = tmp_path / "batch_out"

    _write_png(valid_path, 32, 24)
    _write_png(review_path, 32, 24)
    corrupt_path.write_bytes(b"NOT_A_VALID_PNG_BYTES")
    _write_16bit_tiff(tiff16_path, 20, 20)

    seg = _BatchStubSegmenter(review_names={"review.png"})
    win = MainWindow(
        loader=PillowImageLoader(),
        exporter=PngExporter(),
        analyzer=_BatchStubAnalyzer(),
        segmenter=seg,
    )
    qtbot.addWidget(win)
    win.show()

    bp = win.batch_panel
    bp.add_paths([valid_path, review_path, corrupt_path, tiff16_path, valid_path])
    # Deduplicated while preserving order
    assert bp.queued_paths() == (valid_path, review_path, corrupt_path, tiff16_path)
    assert bp.queue_table.rowCount() == 4

    bp.set_output_dir(out_dir)

    with qtbot.waitSignal(win.batch_finished, timeout=10000) as sig:
        run_id = win.start_batch()
    assert run_id is not None

    summary = sig.args[0]
    assert summary.total == 4
    assert summary.succeeded == 1
    assert summary.needs_review == 1
    assert summary.failed == 2
    assert summary.cancelled == 0
    assert summary.summary_path is not None and summary.summary_path.is_file()

    # Check live table statuses and summary label
    assert bp.queue_table.item(0, 1).text() == "成功"
    assert bp.queue_table.item(1, 1).text() == "需複核"
    assert bp.queue_table.item(2, 1).text() == "失敗"
    assert bp.queue_table.item(3, 1).text() == "失敗"
    assert bp.retry_failed_btn.isEnabled() is True
    assert "失敗 2" in bp.summary_label.text()

    # Inspect NEEDS_REVIEW row via open_review_btn -> loads review.png into MainWindow
    bp.queue_table.selectRow(1)
    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        bp.open_review_btn.click()
    assert win.document() is not None
    assert win.document().source_path == review_path

    # Repair corrupt.png and retry failed items -> ONLY failed items re-run!
    seg.processed_names.clear()
    _write_png(corrupt_path, 32, 24)
    with qtbot.waitSignal(win.batch_finished, timeout=10000) as retry_sig:
        retry_id = win.retry_failed_batch()
    assert retry_id is not None

    retry_summary = retry_sig.args[0]
    assert retry_summary.succeeded == 2  # valid.png + repaired corrupt.png
    assert retry_summary.needs_review == 1
    assert retry_summary.failed == 1  # depth16.tif still rejected
    assert "valid.png" not in seg.processed_names
    assert "review.png" not in seg.processed_names
    assert "corrupt.png" in seg.processed_names


def test_batch_cooperative_cancellation_and_ui_responsiveness_t25(
    qtbot, tmp_path: Path
) -> None:
    p1 = tmp_path / "img1.png"
    p2 = tmp_path / "img2.png"
    p3 = tmp_path / "img3.png"
    out_dir = tmp_path / "cancel_out"
    for p in (p1, p2, p3):
        _write_png(p, 24, 24)

    seg = _BatchStubSegmenter(gate_on_name="img2.png")
    win = MainWindow(
        loader=PillowImageLoader(),
        exporter=PngExporter(),
        analyzer=_BatchStubAnalyzer(),
        segmenter=seg,
    )
    qtbot.addWidget(win)

    bp = win.batch_panel
    bp.add_paths([p1, p2, p3])
    bp.set_output_dir(out_dir)

    with qtbot.waitSignal(win.batch_finished, timeout=10000) as sig:
        win.start_batch()
        assert seg.entered_gate.wait(timeout=3.0)
        # UI remains responsive while worker is running
        QApplication.processEvents()
        assert bp.cancel_btn.isEnabled() is True
        assert bp.start_btn.isEnabled() is False

        win.cancel_batch()
        assert "正在取消批次" in win.status_msg_label.text()
        seg.gate.set()

    summary = sig.args[0]
    assert summary.succeeded == 1
    assert summary.cancelled == 2
    assert bp.queue_table.item(0, 1).text() == "成功"
    assert bp.queue_table.item(1, 1).text() == "已取消"
    assert bp.queue_table.item(2, 1).text() == "已取消"
    assert bp.start_btn.isEnabled() is True
    assert bp.cancel_btn.isEnabled() is False
    assert bp.retry_failed_btn.isEnabled() is True


def test_batch_fixed_crop_alignment_and_invalid_crop_blocking_t17(
    qtbot, tmp_path: Path
) -> None:
    p1 = tmp_path / "large1.png"
    p2 = tmp_path / "large2.png"
    p_small = tmp_path / "small.png"
    out_dir = tmp_path / "crop_batch_out"

    _write_png(p1, 40, 30)
    _write_png(p2, 40, 30)
    _write_png(p_small, 12, 10)  # smaller than crop [4, 4, 16, 12]

    win = MainWindow(
        loader=PillowImageLoader(),
        exporter=PngExporter(),
        analyzer=_BatchStubAnalyzer(),
        segmenter=_BatchStubSegmenter(),
    )
    qtbot.addWidget(win)

    bp = win.batch_panel
    bp.add_paths([p1, p2, p_small])
    bp.set_output_dir(out_dir)
    bp.apply_crop_checkbox.setChecked(True)

    # Set invalid crop in CropPanel -> start_batch must block cleanly
    win.crop_panel.set_image_size(40, 30)
    win.crop_panel.enable_crop_checkbox.setChecked(True)
    win.crop_panel.w_edit.setText("10.5")
    assert win.crop_panel.is_valid() is False
    assert win.start_batch() is None
    assert "阻擋" in win.status_msg_label.text()

    # Set valid fixed crop [4, 4, 16, 12]
    win.crop_panel.x_edit.setText("4")
    win.crop_panel.y_edit.setText("4")
    win.crop_panel.w_edit.setText("16")
    win.crop_panel.h_edit.setText("12")
    assert win.crop_panel.is_valid() is True

    with qtbot.waitSignal(win.batch_finished, timeout=10000) as sig:
        win.start_batch()

    summary = sig.args[0]
    assert summary.succeeded == 2
    assert summary.failed == 1
    assert summary.items[2].error_code == "INVALID_CROP"

    for idx in (0, 1):
        out_png = summary.items[idx].output_paths[0]
        with Image.open(out_png) as img:
            assert img.size == (16, 12)

    assert summary.summary_path is not None
    payload = json.loads(summary.summary_path.read_text(encoding="utf-8"))
    assert payload["config"]["crop_rect"] == {
        "x": 4,
        "y": 4,
        "width": 16,
        "height": 12,
    }
