"""GUI integration tests for M4-04 segmentation panel, dual canvases, and cancellation."""

from __future__ import annotations

import hashlib
import sys
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from bgtool.core.contracts import (
    BackgroundAnalysis,
    BackgroundType,
    CancellationToken,
    ColorCandidate,
    DiagnosticWarning,
    EdgeDecontaminationMode,
    ImageDocument,
    JobRequest,
    Mask,
    ObjectInstance,
    OutputConfig,
    RemovalMode,
    SegmentationResult,
    ShadowPolicy,
    UnsupportedFormatPolicy,
    WarningLevel,
)
from bgtool.gui.main_window import MainWindow
from bgtool.gui.segmentation_panel import SegmentationPanel


class _LocalLoader:
    """Lightweight standalone ImageIOService for GUI tests."""

    def load(
        self,
        path: Path,
        unsupported_policy: UnsupportedFormatPolicy = UnsupportedFormatPolicy.REJECT,
    ) -> ImageDocument:
        del unsupported_policy
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        with Image.open(path) as img:
            mode = img.mode
            had_alpha = "A" in img.getbands()
            arr = np.array(img.convert("RGBA"), dtype=np.uint8, copy=True)
        return ImageDocument(
            document_id=f"doc-{path.stem}-{uuid.uuid4().hex[:6]}",
            version=1,
            source_path=path,
            source_sha256=sha,
            width=arr.shape[1],
            height=arr.shape[0],
            rgba=arr,
            original_alpha=arr[:, :, 3].copy(),
            had_alpha=had_alpha,
            color_mode=mode,
            exif_normalized=True,
        )


class _RecordingExporter:
    """Test double ExportService capturing Mask and OutputConfig without reading QImage."""

    def __init__(self) -> None:
        self.calls: list[tuple[ImageDocument, Mask | None, OutputConfig]] = []

    def export(
        self,
        document: ImageDocument,
        mask: Mask | None,
        config: OutputConfig,
        instances: tuple[ObjectInstance, ...] = (),
    ) -> tuple[tuple[Path, ...], Path | None]:
        del instances
        self.calls.append((document, mask, config))
        config.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = config.output_dir / f"{document.source_path.stem}_seg.png"

        rgba = document.rgba.copy()
        if mask is not None:
            rgba[:, :, 3] = np.minimum(mask.data, document.original_alpha)
        Image.fromarray(rgba, mode="RGBA").save(out_path, format="PNG", compress_level=0)
        return ((out_path,), None)


class _StubAnalyzer:
    """Lightweight BackgroundAnalyzer returning deterministic solid/complex analysis."""

    def analyze(self, document: ImageDocument) -> BackgroundAnalysis:
        del document
        return BackgroundAnalysis(
            background_type=BackgroundType.SOLID,
            color_candidates=(
                ColorCandidate(
                    rgb=(240, 240, 240),
                    lab=(95.0, 0.0, 0.0),
                    coverage_ratio=0.75,
                    delta_e_p50=1.2,
                    delta_e_p90=2.5,
                ),
            ),
            border_connected_bg_mask=None,
            foreground_bboxes=(),
            confidence=0.92,
        )


class _StubSegmenter:
    """Configurable Segmenter test double supporting delays, cancellation, and warnings."""

    def __init__(
        self,
        *,
        needs_review: bool = False,
        warnings: tuple[DiagnosticWarning, ...] = (),
        delay_seconds: float = 0.0,
        ignore_cancel_token: bool = False,
    ) -> None:
        self.needs_review = needs_review
        self.warnings = warnings
        self.delay_seconds = delay_seconds
        self.ignore_cancel_token = ignore_cancel_token
        self.requests: list[JobRequest] = []
        self.started_event = threading.Event()
        self.finish_gate = threading.Event()
        self.use_gate = False

    def segment(
        self,
        document: ImageDocument,
        analysis: BackgroundAnalysis,
        request: JobRequest,
        cancel_token: CancellationToken | None = None,
    ) -> SegmentationResult:
        self.requests.append(request)
        self.started_event.set()

        if self.use_gate:
            self.finish_gate.wait(timeout=5.0)
        elif self.delay_seconds > 0.0:
            deadline = time.monotonic() + self.delay_seconds
            while time.monotonic() < deadline:
                if not self.ignore_cancel_token and cancel_token is not None:
                    cancel_token.raise_if_cancelled()
                time.sleep(0.01)

        if not self.ignore_cancel_token and cancel_token is not None:
            cancel_token.raise_if_cancelled()

        h, w = document.height, document.width
        fg_mask = np.zeros((h, w), dtype=np.uint8)
        fg_mask[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = 220

        disagree = np.zeros((h, w), dtype=np.uint8)
        disagree[0 : max(1, h // 5), 0 : max(1, w // 5)] = 255

        return SegmentationResult(
            composite_mask=Mask(data=fg_mask, source="stub_hybrid"),
            objects=(),
            analysis=analysis,
            models_used=(request.model_id or "birefnet-general", "birefnet-matting"),
            elapsed_seconds=0.12,
            needs_review=self.needs_review,
            warnings=self.warnings,
            debug_masks={"disagreement": disagree},
        )


def _write_png(path: Path, width: int = 24, height: int = 20) -> np.ndarray:
    arr = np.zeros((height, width, 4), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            alpha = 128 if (x == 0 or x == width // 2) else 255
            arr[y, x] = ((x * 9) % 256, (y * 11) % 256, 180, alpha)
    Image.fromarray(arr, mode="RGBA").save(path, format="PNG", compress_level=0)
    return arr


def test_mainwindow_init_does_not_import_heavy_ai(qtbot) -> None:
    win = MainWindow(loader=_LocalLoader(), exporter=_RecordingExporter())
    qtbot.addWidget(win)
    assert "torch" not in sys.modules
    assert "rembg" not in sys.modules


def test_segmentation_panel_modes_review_banner_and_view_modes(
    qtbot, tmp_path: Path
) -> None:
    src = tmp_path / "img.png"
    _write_png(src, 24, 20)

    warning = DiagnosticWarning(
        code="MODEL_DISAGREEMENT",
        level=WarningLevel.WARNING,
        message="模型 IoU 偏低 (0.78 < 0.85)，建議人工檢查邊緣。",
    )
    segmenter = _StubSegmenter(needs_review=True, warnings=(warning,))
    exporter = _RecordingExporter()
    win = MainWindow(
        loader=_LocalLoader(),
        exporter=exporter,
        analyzer=_StubAnalyzer(),
        segmenter=segmenter,
    )
    qtbot.addWidget(win)
    win.show()

    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        win.load_image(src)

    # Configure options on SegmentationPanel
    panel: SegmentationPanel = win.segmentation_panel
    assert panel.shadow_remove_checkbox.isChecked() is True
    assert panel.decontaminate_checkbox.isChecked() is False

    anime_idx = panel.mode_combo.findData(RemovalMode.ANIME)
    panel.mode_combo.setCurrentIndex(anime_idx)
    model_idx = panel.model_combo.findData("isnet-anime")
    panel.model_combo.setCurrentIndex(model_idx)
    panel.shadow_remove_checkbox.setChecked(False)
    panel.decontaminate_checkbox.setChecked(True)

    with qtbot.waitSignal(win.segmentation_finished, timeout=5000):
        job_id = win.run_segmentation()
    assert job_id is not None

    req = segmenter.requests[-1]
    assert req.mode == RemovalMode.ANIME
    assert req.model_id == "isnet-anime"
    assert req.shadow_policy == ShadowPolicy.KEEP_SHADOW

    # T30: needs_review warning banner is visible and never shows fake "準確率 99%"
    assert panel.review_banner.isHidden() is False
    assert "需人工複核" in panel.review_banner.text()
    assert "99%" not in panel.review_banner.text()
    assert "solid" in panel.bg_type_label.text().lower()
    assert "RGB(240, 240, 240)" in panel.bg_color_label.text()
    assert "isnet-anime" in panel.models_used_label.text()

    # View mode switching across all 4 modes
    for mode, left_vis, right_vis, has_overlay in (
        ("side_by_side", True, True, False),
        ("result_only", False, True, False),
        ("overlay", True, False, True),
        ("disagreement", True, False, True),
    ):
        idx = panel.view_mode_combo.findData(mode)
        panel.view_mode_combo.setCurrentIndex(idx)
        assert win.canvas.isHidden() is (not left_vis)
        assert win.result_canvas.isHidden() is (not right_vis)
        assert (win.canvas._overlay_image is not None) is has_overlay

    # Export passes SegmentationResult.composite_mask & EdgeDecontaminationMode
    out_dir = tmp_path / "export_out"
    paths = win.export_image(out_dir)
    assert paths is not None and len(paths) == 1
    doc_sent, mask_sent, cfg_sent = exporter.calls[-1]
    assert doc_sent is win.document()
    assert mask_sent is not None
    assert mask_sent.source == "stub_hybrid"
    assert cfg_sent.edge_decontamination == EdgeDecontaminationMode.SEMI_TRANSPARENT_ONLY

    # Display buffer alpha clamping check:
    # (0, 10) has mask=0 -> 0; (12, 10) has original_alpha=128 < mask=220 -> 128.
    assert win.result_canvas._display_image is not None
    assert win.result_canvas._display_image.pixelColor(0, 10).alpha() == 0
    assert win.result_canvas._display_image.pixelColor(12, 10).alpha() == 128
    assert win.result_canvas._display_image.pixelColor(10, 10).alpha() == 220


def test_cooperative_cancellation_discards_late_result(qtbot, tmp_path: Path) -> None:
    src = tmp_path / "cancel.png"
    _write_png(src, 20, 16)

    segmenter = _StubSegmenter(delay_seconds=0.35)
    win = MainWindow(
        loader=_LocalLoader(),
        exporter=_RecordingExporter(),
        analyzer=_StubAnalyzer(),
        segmenter=segmenter,
    )
    qtbot.addWidget(win)

    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        win.load_image(src)

    with qtbot.waitSignal(win.segmentation_cancelled, timeout=5000):
        win.run_segmentation()
        assert segmenter.started_event.wait(timeout=2.0)
        assert win.segmentation_panel.cancel_btn.isEnabled() is True
        win.cancel_segmentation()
        assert "正在取消" in win.status_msg_label.text()

    qtbot.wait(100)
    assert win.segmentation_result() is None
    assert win.segmentation_panel.run_btn.isEnabled() is True
    assert win.segmentation_panel.cancel_btn.isEnabled() is False


def test_stale_document_switch_rejects_late_segmentation_t25(
    qtbot, tmp_path: Path
) -> None:
    """T25: switching from doc A to doc B discards late segmentation result from doc A."""
    doc_a_path = tmp_path / "doc_a.png"
    doc_b_path = tmp_path / "doc_b.png"
    _write_png(doc_a_path, 24, 20)
    _write_png(doc_b_path, 16, 12)

    segmenter = _StubSegmenter(ignore_cancel_token=True)
    segmenter.use_gate = True

    win = MainWindow(
        loader=_LocalLoader(),
        exporter=_RecordingExporter(),
        analyzer=_StubAnalyzer(),
        segmenter=segmenter,
    )
    qtbot.addWidget(win)

    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        win.load_image(doc_a_path)
    doc_a = win.document()
    assert doc_a is not None

    # Start segmentation on doc A (blocked on finish_gate)
    win.run_segmentation()
    assert segmenter.started_event.wait(timeout=2.0)

    # Rapidly switch to doc B while doc A worker is still running
    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        win.load_image(doc_b_path)
    doc_b = win.document()
    assert doc_b is not None and doc_b.document_id != doc_a.document_id

    # Release doc A worker (even though ignore_cancel_token=True, it will emit succeeded!)
    segmenter.finish_gate.set()
    qtbot.wait(150)

    # Doc B must NOT be overwritten by doc A's late result
    assert win.document() is doc_b
    assert win.segmentation_result() is None
    assert win.segmentation_panel.models_used_label.text() == "-"
