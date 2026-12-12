"""Main PySide6 application window for bgtool."""

from __future__ import annotations

import dataclasses
import importlib
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtGui import QAction, QCloseEvent, QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QColorDialog,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from bgtool.core.brush import (
    BrushMode,
    BrushStroke,
    apply_brush_dab,
    apply_brush_stroke,
    apply_magic_erase,
)
from bgtool.core.drawing import (
    DrawingTool,
    apply_draw_stroke,
    composite_rgba_over,
)
from bgtool.core.matting import apply_edge_refinement
from bgtool.core.contracts import (
    BackgroundAnalyzer,
    BgToolError,
    CropRect,
    DevicePreference,
    DiagnosticWarning,
    EdgeDecontaminationMode,
    ExportService,
    ImageDocument,
    ImageIOService,
    JobCancelledError,
    JobRequest,
    JobStatus,
    Mask,
    ModelNotAvailableError,
    MultiObjectOutputMode,
    ObjectInstance,
    OutputConfig,
    SegmentationResult,
    Segmenter,
    UnsupportedFormatError,
    UnsupportedFormatPolicy,
)
from bgtool.core.instances import (
    DefaultInstanceService,
    MultiObjectRoiCache,
    build_multi_object_roi_cache,
    compose_roi_alpha_from_cache,
    compute_bbox_from_alpha,
    detect_instance_overlaps,
)
from bgtool.gui.batch_panel import BatchPanel
from bgtool.gui.brush_panel import BrushPanel
from bgtool.gui.crop_panel import CropPanel
from bgtool.gui.drawing_panel import DrawingPanel
from bgtool.gui.image_canvas import ImageCanvas, PreviewBackground
from bgtool.gui.object_list_panel import ObjectListPanel
from bgtool.gui.segmentation_panel import SegmentationPanel
from bgtool.services.drawing_layer import DrawingLayerService
from bgtool.services.preview_refinement import (
    PreviewRefinementCoordinator,
    RefinementKey,
    RefinementRequest,
)
from bgtool.services.batch_service import (
    BatchCancellationToken,
    BatchConfig,
    BatchItemState,
    BatchService,
    BatchSummary,
    discover_batch_paths,
)
from bgtool.services.edit_history import (
    COMPOSITE_TARGET_ID,
    EditCommand,
    EditHistoryService,
    EditTargetType,
)


class _SimpleCancellationToken:
    """Thread-safe cooperative cancellation token implementing CancellationToken."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        """Signal cooperative cancellation."""
        self._event.set()

    def is_cancelled(self) -> bool:
        """Return True if cancellation has been requested."""
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        """Raise JobCancelledError if cancellation has been requested."""
        if self._event.is_set():
            raise JobCancelledError("Job was cancelled by user.")


class _LoadWorker(QObject):
    """Background QObject worker for non-blocking ImageIOService.load."""

    succeeded = Signal(int, object)
    failed = Signal(int, object, object)
    finished = Signal()

    def __init__(
        self,
        request_id: int,
        loader: ImageIOService,
        path: Path,
        policy: UnsupportedFormatPolicy,
    ) -> None:
        super().__init__()
        self._request_id = request_id
        self._loader = loader
        self._path = path
        self._policy = policy

    @Slot()
    def run(self) -> None:
        try:
            doc = self._loader.load(self._path, unsupported_policy=self._policy)
        except Exception as exc:
            self.failed.emit(self._request_id, self._path, exc)
        else:
            self.succeeded.emit(self._request_id, doc)
        finally:
            self.finished.emit()


class _SegmentationWorker(QObject):
    """Background QObject worker running analysis and segmentation off the UI thread."""

    succeeded = Signal(str, str, int, object, object)
    failed = Signal(str, str, int, object, object)
    cancelled = Signal(str, str, int, object)
    finished = Signal()

    def __init__(
        self,
        job_id: str,
        document: ImageDocument,
        analyzer: BackgroundAnalyzer,
        segmenter: Segmenter,
        request: JobRequest,
        cancel_token: _SimpleCancellationToken,
    ) -> None:
        super().__init__()
        self._job_id = job_id
        self._doc = document
        self._analyzer = analyzer
        self._segmenter = segmenter
        self._request = request
        self._cancel_token = cancel_token

    @Slot()
    def run(self) -> None:
        doc_id = self._doc.document_id
        doc_version = self._doc.version
        try:
            self._cancel_token.raise_if_cancelled()
            analysis = self._analyzer.analyze(self._doc)
            self._cancel_token.raise_if_cancelled()
            result = self._segmenter.segment(
                self._doc, analysis, self._request, self._cancel_token
            )
            self._cancel_token.raise_if_cancelled()
        except JobCancelledError:
            self.cancelled.emit(self._job_id, doc_id, doc_version, self._cancel_token)
        except Exception as exc:
            if self._cancel_token.is_cancelled():
                self.cancelled.emit(self._job_id, doc_id, doc_version, self._cancel_token)
            else:
                self.failed.emit(
                    self._job_id, doc_id, doc_version, self._cancel_token, exc
                )
        else:
            self.succeeded.emit(
                self._job_id, doc_id, doc_version, self._cancel_token, result
            )
        finally:
            self.finished.emit()


class _PromptWorker(QObject):
    """Background QObject worker running SAM 2 prompt prediction off the UI thread."""

    succeeded = Signal(str, str, int, object, object)
    failed = Signal(str, str, int, object, object)
    cancelled = Signal(str, str, int, object)
    finished = Signal()

    def __init__(
        self,
        job_id: str,
        document: ImageDocument,
        point_coords: list[list[float]] | None,
        point_labels: list[int] | None,
        box: CropRect | None,
        cancel_token: _SimpleCancellationToken,
        predictor: Callable[..., ObjectInstance] | None,
        registry: Any,
    ) -> None:
        super().__init__()
        self._job_id = job_id
        self._doc = document
        self._point_coords = point_coords
        self._point_labels = point_labels
        self._box = box
        self._cancel_token = cancel_token
        self._predictor = predictor
        self._registry = registry

    @Slot()
    def run(self) -> None:
        doc_id = self._doc.document_id
        doc_version = self._doc.version
        try:
            self._cancel_token.raise_if_cancelled()
            if self._predictor is not None:
                inst = self._predictor(
                    self._doc,
                    self._point_coords,
                    self._point_labels,
                    self._box,
                    self._cancel_token,
                )
            else:
                adapter = self._registry.acquire_exclusive(
                    "sam2.1-hiera-tiny", device=DevicePreference.AUTO
                )
                inst = adapter.predict_prompt(
                    self._doc,
                    point_coords=self._point_coords,
                    point_labels=self._point_labels,
                    box=self._box,
                    cancel_token=self._cancel_token,
                )
            self._cancel_token.raise_if_cancelled()
        except JobCancelledError:
            self.cancelled.emit(self._job_id, doc_id, doc_version, self._cancel_token)
        except Exception as exc:
            if self._cancel_token.is_cancelled():
                self.cancelled.emit(self._job_id, doc_id, doc_version, self._cancel_token)
            else:
                self.failed.emit(
                    self._job_id, doc_id, doc_version, self._cancel_token, exc
                )
        else:
            self.succeeded.emit(
                self._job_id, doc_id, doc_version, self._cancel_token, inst
            )
        finally:
            self.finished.emit()


class _BatchWorker(QObject):
    """Background QObject worker running BatchService sequentially off the UI thread."""

    item_updated = Signal(str, int, int, object)
    succeeded = Signal(str, object)
    failed = Signal(str, object)
    finished = Signal()

    def __init__(
        self,
        batch_run_id: str,
        batch_service: BatchService,
        config: BatchConfig,
        cancel_token: BatchCancellationToken,
        paths: tuple[Path, ...] | None = None,
        previous_summary: BatchSummary | None = None,
    ) -> None:
        super().__init__()
        self._batch_run_id = batch_run_id
        self._batch_service = batch_service
        self._config = config
        self._cancel_token = cancel_token
        self._paths = paths
        self._previous_summary = previous_summary

    @Slot()
    def run(self) -> None:
        def _on_progress(idx: int, total: int, state: BatchItemState) -> None:
            self.item_updated.emit(self._batch_run_id, idx, total, state)

        try:
            if self._previous_summary is not None:
                summary = self._batch_service.retry_failed(
                    self._previous_summary,
                    self._config,
                    cancel_token=self._cancel_token,
                    progress_callback=_on_progress,
                )
            else:
                summary = self._batch_service.run_batch(
                    self._paths or (),
                    self._config,
                    cancel_token=self._cancel_token,
                    progress_callback=_on_progress,
                )
        except Exception as exc:
            self.failed.emit(self._batch_run_id, exc)
        else:
            self.succeeded.emit(self._batch_run_id, summary)
        finally:
            self.finished.emit()


class _BaseP2Worker(QObject):
    """Shared background QObject worker lifecycle for optional P2 jobs."""

    succeeded = Signal(str, str, int, object, object)
    failed = Signal(str, str, int, object, object)
    cancelled = Signal(str, str, int, object)
    finished = Signal()

    def __init__(
        self,
        job_id: str,
        document: ImageDocument,
        p2_service: Any,
        cancel_token: _SimpleCancellationToken,
    ) -> None:
        super().__init__()
        self._job_id = job_id
        self._doc = document
        self._p2_service = p2_service
        self._cancel_token = cancel_token

    def _execute(self) -> Any:
        raise NotImplementedError

    @Slot()
    def run(self) -> None:
        doc_id = self._doc.document_id
        doc_version = self._doc.version
        try:
            self._cancel_token.raise_if_cancelled()
            result = self._execute()
            self._cancel_token.raise_if_cancelled()
        except JobCancelledError:
            self.cancelled.emit(self._job_id, doc_id, doc_version, self._cancel_token)
        except Exception as exc:
            if self._cancel_token.is_cancelled():
                self.cancelled.emit(
                    self._job_id, doc_id, doc_version, self._cancel_token
                )
            else:
                self.failed.emit(
                    self._job_id, doc_id, doc_version, self._cancel_token, exc
                )
        else:
            self.succeeded.emit(
                self._job_id, doc_id, doc_version, self._cancel_token, result
            )
        finally:
            self.finished.emit()


class _TextSegmentWorker(_BaseP2Worker):
    """Background worker executing local Grounding DINO + SAM 2.1 text segmentation."""

    def __init__(
        self,
        job_id: str,
        document: ImageDocument,
        p2_service: Any,
        text_prompt: str,
        box_threshold: float,
        cancel_token: _SimpleCancellationToken,
    ) -> None:
        super().__init__(job_id, document, p2_service, cancel_token)
        self._text_prompt = text_prompt
        self._box_threshold = float(box_threshold)

    def _execute(self) -> tuple[ObjectInstance, ...]:
        return tuple(
            self._p2_service.segment_by_text(
                self._doc,
                self._text_prompt,
                box_threshold=self._box_threshold,
                cancel_token=self._cancel_token,
            )
        )


class _GeminiAssistWorker(_BaseP2Worker):
    """Background worker executing opt-in Gemini cloud preview analysis."""

    def __init__(
        self,
        job_id: str,
        document: ImageDocument,
        p2_service: Any,
        task_prompt: str,
        consent: Any,
        api_key: str,
        cancel_token: _SimpleCancellationToken,
    ) -> None:
        super().__init__(job_id, document, p2_service, cancel_token)
        self._task_prompt = task_prompt
        self._consent = consent
        self._api_key = api_key

    def _execute(self) -> Any:
        return self._p2_service.assist_with_gemini(
            self._doc,
            self._task_prompt,
            self._consent,
            api_key=self._api_key or None,
            cancel_token=self._cancel_token,
        )


class _BoxSegmentWorker(_BaseP2Worker):
    """Background worker running local SAM 2.1 segmentation on suggested boxes."""

    def __init__(
        self,
        job_id: str,
        document: ImageDocument,
        p2_service: Any,
        boxes: Sequence[Any],
        cancel_token: _SimpleCancellationToken,
    ) -> None:
        super().__init__(job_id, document, p2_service, cancel_token)
        self._boxes = tuple(boxes)

    def _execute(self) -> tuple[ObjectInstance, ...]:
        return tuple(
            self._p2_service.segment_from_boxes(
                self._doc,
                self._boxes,
                cancel_token=self._cancel_token,
            )
        )


def _resolve_symbol(module_candidates: tuple[str, ...], symbol_name: str) -> Any:
    """Lazily resolve a class/symbol across candidate module paths."""
    for mod_name in module_candidates:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, symbol_name):
            return getattr(mod, symbol_name)
    raise ModelNotAvailableError(
        f"無法載入元件 '{symbol_name}'（候選模組：{', '.join(module_candidates)}）。"
    )


class _ExportWorker(QObject):
    """Background QObject worker running authoritative lossless PNG export off GUI thread."""

    succeeded = Signal(int, object, object)
    failed = Signal(int, object)
    finished = Signal()

    def __init__(
        self,
        export_id: int,
        exporter: ExportService,
        document: ImageDocument,
        mask: Mask | None,
        config: OutputConfig,
        instances: tuple[ObjectInstance, ...],
        drawing_overlay: np.ndarray | None,
    ) -> None:
        super().__init__()
        self._export_id = int(export_id)
        self._exporter = exporter
        self._document = document
        self._mask = mask
        self._config = config
        self._instances = instances
        self._drawing_overlay = drawing_overlay

    @Slot()
    def run(self) -> None:
        kwargs: dict[str, Any] = {"instances": self._instances}
        if self._drawing_overlay is not None:
            kwargs["drawing_overlay"] = self._drawing_overlay
        try:
            output_paths, manifest_path = self._exporter.export(
                self._document, self._mask, self._config, **kwargs
            )
        except Exception as exc:
            self.failed.emit(self._export_id, exc)
        else:
            self.succeeded.emit(self._export_id, output_paths, manifest_path)
        finally:
            self.finished.emit()


class MainWindow(QMainWindow):
    """Primary desktop window integrating dual canvases, crop, AI segmentation, and multi-object tools."""

    document_loaded = Signal(object)
    load_failed = Signal(object)
    export_finished = Signal(object)
    export_failed = Signal(object)
    segmentation_finished = Signal(object)
    segmentation_failed = Signal(object)
    segmentation_cancelled = Signal()
    prompt_finished = Signal(object)
    prompt_failed = Signal(object)
    prompt_cancelled = Signal()
    batch_item_updated = Signal(object)
    batch_finished = Signal(object)
    batch_failed = Signal(object)
    text_segment_finished = Signal(object)
    text_segment_failed = Signal(object)
    text_segment_cancelled = Signal()
    gemini_assist_finished = Signal(object)
    gemini_assist_failed = Signal(object)
    gemini_assist_cancelled = Signal()
    box_segment_finished = Signal(object)
    box_segment_failed = Signal(object)
    box_segment_cancelled = Signal()

    def __init__(
        self,
        loader: ImageIOService | None = None,
        exporter: ExportService | None = None,
        analyzer: BackgroundAnalyzer | None = None,
        segmenter: Segmenter | None = None,
        prompt_predictor: Callable[..., ObjectInstance] | None = None,
        parent: QWidget | None = None,
        batch_service: BatchService | None = None,
        p2_service: Any = None,
    ) -> None:
        super().__init__(parent)
        if loader is None or exporter is None:
            from bgtool.io import PillowImageLoader, PngExporter

            if loader is None:
                loader = PillowImageLoader()
            if exporter is None:
                exporter = PngExporter()

        self._loader: ImageIOService = loader
        self._exporter: ExportService = exporter
        self._analyzer: BackgroundAnalyzer | None = analyzer
        self._segmenter: Segmenter | None = segmenter
        self._prompt_predictor: Callable[..., ObjectInstance] | None = prompt_predictor
        self._batch_service: BatchService | None = batch_service
        self._p2_service: Any = p2_service
        self._registry: Any = None

        self._document: ImageDocument | None = None
        self._document_version: int = 0
        self._segmentation_result: SegmentationResult | None = None
        self._load_request_id: int = 0
        self._active_workers: list[tuple[QThread, QObject]] = []

        self._active_seg_job_id: str | None = None
        self._active_seg_token: _SimpleCancellationToken | None = None
        self._syncing_viewports: bool = False

        # M5 Multi-object & prompt state
        self._instances: tuple[ObjectInstance, ...] = ()
        self._active_instance_id: str | None = None
        self._instance_service = DefaultInstanceService()
        self._filter_min_area: int = 0
        self._sort_by: str = "area_desc"
        self._prompt_points: list[tuple[int, int, int]] = []
        self._prompt_box: CropRect | None = None
        self._composed_mask: Mask | None = None
        self._active_prompt_job_id: str | None = None
        self._active_prompt_token: _SimpleCancellationToken | None = None
        self._last_manifest_path: Path | None = None

        # M6 Manual brush & edit history state
        self._edit_history = EditHistoryService()
        self._drawing_layer = DrawingLayerService()
        self._brush_target_id: str = COMPOSITE_TARGET_ID
        self._live_stroke_mask: np.ndarray | None = None
        self._live_stroke_before: np.ndarray | None = None
        self._live_stroke_mode: BrushMode | None = None
        self._live_stroke_dirty_rect: CropRect | None = None
        self._live_roi_cache: MultiObjectRoiCache | None = None
        self._live_composed_alpha: np.ndarray | None = None
        self._live_draw_layer: np.ndarray | None = None
        self._live_draw_dirty_rect: CropRect | None = None
        self._live_draw_points: list[tuple[float, float]] = []
        self._last_edit_domain: str = "mask"
        self._pending_preserve_manual_edits: bool = False
        self._syncing_interaction_mode: bool = False

        # v1.2 Monotonic revision, async edge refinement, and lazy canvas drawing sync
        self._mask_revision: int = 0
        self._export_seq: int = 0
        self._refinement_coordinator = PreviewRefinementCoordinator(self, debounce_ms=50)
        self._cached_refined_key: RefinementKey | None = None
        self._cached_refined_rgba: np.ndarray | None = None
        self._cached_refined_alpha: np.ndarray | None = None
        self._canvas_drawing_synced: bool = True
        self._result_canvas_drawing_synced: bool = True

        # M7 Batch state
        self._active_batch_run_id: str | None = None
        self._active_batch_token: BatchCancellationToken | None = None
        self._last_batch_summary: BatchSummary | None = None

        # M8 Optional P2 state (lazy dialog & service)
        self._optional_p2_dialog: Any = None
        self._active_p2_job_id: str | None = None
        self._active_p2_token: _SimpleCancellationToken | None = None

        self.setWindowTitle("bgtool — 智慧圖片去背與精確裁切工具")
        self.resize(1360, 860)

        self._build_canvas()
        self._build_toolbar()
        self._build_right_dock()
        self._build_status_bar()
        self._connect_signals()
        self._apply_view_mode(self.segmentation_panel.view_mode())

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_canvas(self) -> None:
        self.canvas_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.canvas = ImageCanvas(self.canvas_splitter)
        self.result_canvas = ImageCanvas(self.canvas_splitter)
        self.canvas_splitter.addWidget(self.canvas)
        self.canvas_splitter.addWidget(self.result_canvas)
        self.canvas_splitter.setStretchFactor(0, 1)
        self.canvas_splitter.setStretchFactor(1, 1)
        self.setCentralWidget(self.canvas_splitter)

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("主工具列", self)
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        self.open_action = QAction("開啟圖片", self)
        self.import_batch_action = QAction("匯入批次...", self)
        self.fit_action = QAction("適合視窗", self)
        self.actual_size_action = QAction("100%", self)
        self.zoom_in_action = QAction("放大", self)
        self.zoom_out_action = QAction("縮小", self)

        self.run_seg_action = QAction("執行去背", self)
        self.run_seg_action.setEnabled(False)
        self.cancel_seg_action = QAction("取消去背", self)
        self.cancel_seg_action.setEnabled(False)
        self.optional_p2_action = QAction("文字／雲端輔助 (P2)", self)

        self.export_action = QAction("匯出 PNG", self)
        self.export_action.setEnabled(False)

        self.undo_action = QAction("復原", self)
        self.undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        self.undo_action.setEnabled(False)

        self.redo_action = QAction("重做", self)
        self.redo_action.setShortcut(QKeySequence.StandardKey.Redo)
        self.redo_action.setEnabled(False)

        toolbar.addAction(self.open_action)
        toolbar.addAction(self.import_batch_action)
        toolbar.addSeparator()
        toolbar.addAction(self.undo_action)
        toolbar.addAction(self.redo_action)
        toolbar.addSeparator()
        toolbar.addAction(self.fit_action)
        toolbar.addAction(self.actual_size_action)
        toolbar.addAction(self.zoom_in_action)
        toolbar.addAction(self.zoom_out_action)
        toolbar.addSeparator()

        toolbar.addWidget(QLabel("預覽背景：", self))
        self.bg_combo = QComboBox(self)
        self.bg_combo.addItem("棋盤格", PreviewBackground.CHECKERBOARD)
        self.bg_combo.addItem("黑底", PreviewBackground.BLACK)
        self.bg_combo.addItem("白底", PreviewBackground.WHITE)
        self.bg_combo.addItem("自訂顏色...", PreviewBackground.CUSTOM)
        toolbar.addWidget(self.bg_combo)

        toolbar.addSeparator()
        toolbar.addAction(self.run_seg_action)
        toolbar.addAction(self.cancel_seg_action)
        toolbar.addAction(self.optional_p2_action)
        toolbar.addSeparator()
        toolbar.addAction(self.export_action)

    def _build_right_dock(self) -> None:
        self.right_dock = QDockWidget("去背、多物件、裁切與圖片資訊", self)
        self.right_dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )
        self.right_dock.setAllowedAreas(
            Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea
        )

        container = QWidget(self.right_dock)
        layout = QVBoxLayout(container)

        self.side_tabs = QTabWidget(container)
        self.segmentation_panel = SegmentationPanel(self.side_tabs)
        self.object_list_panel = ObjectListPanel(self.side_tabs)
        self.brush_panel = BrushPanel(self.side_tabs)
        self.drawing_panel = DrawingPanel(self.side_tabs)
        self.crop_panel = CropPanel(self.side_tabs)
        self.batch_panel = BatchPanel(self.side_tabs)
        self.side_tabs.addTab(self.segmentation_panel, "智慧去背")
        self.side_tabs.addTab(self.object_list_panel, "多物件管理")
        self.side_tabs.addTab(self.brush_panel, "手動修正")
        self.side_tabs.addTab(self.drawing_panel, "圖片繪畫")
        self.side_tabs.addTab(self.crop_panel, "精確裁切")
        self.side_tabs.addTab(self.batch_panel, "批次處理")
        layout.addWidget(self.side_tabs)

        info_group = QGroupBox("圖片資訊", container)
        info_form = QFormLayout(info_group)

        self.size_info_label = QLabel("-", info_group)
        self.mode_info_label = QLabel("-", info_group)
        self.exif_info_label = QLabel("-", info_group)
        self.sha_info_label = QLabel("-", info_group)
        self.warnings_info_label = QLabel("無", info_group)
        self.warnings_info_label.setWordWrap(True)

        info_form.addRow("尺寸：", self.size_info_label)
        info_form.addRow("色彩模式：", self.mode_info_label)
        info_form.addRow("EXIF 正規化：", self.exif_info_label)
        info_form.addRow("SHA-256：", self.sha_info_label)
        info_form.addRow("警告：", self.warnings_info_label)

        layout.addWidget(info_group)
        layout.addStretch(1)

        self.right_dock.setWidget(container)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.right_dock)

    def _build_status_bar(self) -> None:
        bar = self.statusBar()
        self.status_size_label = QLabel("尺寸: -", self)
        self.status_coord_label = QLabel("X: -, Y: -", self)
        self.status_rgba_label = QLabel("RGBA(-, -, -, -)", self)
        self.status_msg_label = QLabel("就緒", self)

        bar.addWidget(self.status_size_label)
        bar.addWidget(self.status_coord_label)
        bar.addWidget(self.status_rgba_label)
        bar.addPermanentWidget(self.status_msg_label, 1)

    def _connect_signals(self) -> None:
        self.open_action.triggered.connect(self.open_image_dialog)
        self.import_batch_action.triggered.connect(self.open_batch_files_dialog)
        self.fit_action.triggered.connect(self._zoom_to_fit_active)
        self.actual_size_action.triggered.connect(self._zoom_to_100_active)
        self.zoom_in_action.triggered.connect(self._zoom_in_active)
        self.zoom_out_action.triggered.connect(self._zoom_out_active)
        self.run_seg_action.triggered.connect(self.run_segmentation)
        self.cancel_seg_action.triggered.connect(self.cancel_segmentation)
        self.optional_p2_action.triggered.connect(self.open_optional_p2_dialog)
        self.undo_action.triggered.connect(self.undo)
        self.redo_action.triggered.connect(self.redo)
        self.export_action.triggered.connect(lambda: self.export_image_async())

        self.bg_combo.currentIndexChanged.connect(self._on_bg_combo_changed)
        self.bg_combo.activated.connect(self._on_bg_combo_activated)

        for canvas in (self.canvas, self.result_canvas):
            canvas.pixel_hovered.connect(self._on_pixel_hovered)
            canvas.hover_left.connect(self._on_hover_left)
            canvas.prompt_point_clicked.connect(self._on_prompt_point_clicked)
            canvas.prompt_box_drawn.connect(self._on_prompt_box_drawn)
            canvas.brush_stroke_started.connect(self._on_brush_stroke_started)
            canvas.brush_stroke_moved.connect(self._on_brush_stroke_moved)
            canvas.brush_stroke_finished.connect(self._on_brush_stroke_finished)
            canvas.brush_stroke_cancelled.connect(self._on_brush_stroke_cancelled)
            canvas.magic_erase_clicked.connect(self._on_magic_erase_clicked)
            canvas.draw_bucket_clicked.connect(self._on_draw_bucket_clicked)
            canvas.draw_text_clicked.connect(self._on_draw_text_clicked)
            canvas.draw_shape_finished.connect(self._on_draw_shape_finished)

        self.canvas.crop_rect_changed.connect(self._on_left_canvas_crop_changed)
        self.result_canvas.crop_rect_changed.connect(self._on_right_canvas_crop_changed)

        self.canvas.viewport_changed.connect(
            lambda: self._sync_canvas_viewport(self.canvas, self.result_canvas)
        )
        self.result_canvas.viewport_changed.connect(
            lambda: self._sync_canvas_viewport(self.result_canvas, self.canvas)
        )

        self.crop_panel.crop_rect_changed.connect(self._on_crop_panel_changed)
        self.crop_panel.export_requested.connect(lambda: self.export_image_async())

        self.segmentation_panel.run_requested.connect(self.run_segmentation)
        self.segmentation_panel.cancel_requested.connect(self.cancel_segmentation)
        self.segmentation_panel.view_mode_changed.connect(self._apply_view_mode)
        self.segmentation_panel.edge_refinement_changed.connect(
            self._on_edge_refinement_changed
        )

        self._refinement_coordinator.refinement_ready.connect(self._on_refinement_ready)
        self._refinement_coordinator.refinement_failed.connect(self._on_refinement_failed)

        # Multi-object & prompt panel wiring
        self.object_list_panel.active_instance_changed.connect(
            self._on_active_instance_changed
        )
        self.object_list_panel.selection_changed.connect(self._on_selection_changed)
        self.object_list_panel.filter_sort_changed.connect(self._on_filter_sort_changed)
        self.object_list_panel.select_all_requested.connect(self._on_select_all)
        self.object_list_panel.deselect_all_requested.connect(self._on_deselect_all)
        self.object_list_panel.rename_requested.connect(self._on_rename_instance)
        self.object_list_panel.merge_requested.connect(self._on_merge_instances)
        self.object_list_panel.split_requested.connect(self._on_split_instance)
        self.object_list_panel.delete_requested.connect(self._on_delete_instances)

        self.object_list_panel.prompt_mode_changed.connect(self._on_prompt_mode_changed)
        self.object_list_panel.prompt_submit_requested.connect(self.submit_prompt)
        self.object_list_panel.prompt_clear_requested.connect(self.clear_prompts)
        self.object_list_panel.output_options_changed.connect(
            self._on_output_options_changed
        )

        # Manual brush panel wiring
        self.brush_panel.brush_mode_changed.connect(self._on_brush_mode_changed)
        self.brush_panel.brush_radius_changed.connect(self._on_brush_radius_changed)
        self.brush_panel.brush_target_changed.connect(self._on_brush_target_changed)
        self.brush_panel.undo_requested.connect(self.undo)
        self.brush_panel.redo_requested.connect(self.redo)
        self.brush_panel.reset_target_requested.connect(self.reset_current_brush_target)

        # Drawing panel wiring & Ctrl+Z / Ctrl+Y shortcuts
        self.drawing_panel.tool_mode_changed.connect(self._on_drawing_mode_changed)
        self.drawing_panel.visibility_changed.connect(self._refresh_drawing_preview)
        self.drawing_panel.undo_requested.connect(self.undo_drawing)
        self.drawing_panel.redo_requested.connect(self.redo_drawing)
        self.drawing_panel.clear_requested.connect(self.clear_drawing_layer)

        self._undo_shortcut = QShortcut(QKeySequence.StandardKey.Undo, self)
        self._undo_shortcut.activated.connect(self._on_shortcut_undo)
        self._redo_shortcut = QShortcut(QKeySequence.StandardKey.Redo, self)
        self._redo_shortcut.activated.connect(self._on_shortcut_redo)

        # Batch panel wiring
        self.batch_panel.add_files_requested.connect(self.open_batch_files_dialog)
        self.batch_panel.add_folder_requested.connect(self.open_batch_folder_dialog)
        self.batch_panel.start_requested.connect(lambda: self.start_batch())
        self.batch_panel.cancel_requested.connect(self.cancel_batch)
        self.batch_panel.retry_requested.connect(lambda: self.retry_failed_batch())
        self.batch_panel.open_for_review_requested.connect(self._on_open_review_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def document(self) -> ImageDocument | None:
        """Return the currently loaded ImageDocument."""
        return self._document

    def document_version(self) -> int:
        """Return the active document version counter."""
        return self._document_version

    def segmentation_result(self) -> SegmentationResult | None:
        """Return the active SegmentationResult for the current document."""
        return self._segmentation_result

    def instances(self) -> tuple[ObjectInstance, ...]:
        """Return the current multi-object candidate list."""
        return self._instances

    def composed_mask(self) -> Mask | None:
        """Return the currently composed multi-object preview Mask, if any."""
        return self._composed_mask

    def last_manifest_path(self) -> Path | None:
        """Return the manifest.json path written by the last Mode C export, if any."""
        return self._last_manifest_path

    def set_preview_background(
        self, background: PreviewBackground, custom_color: QColor | None = None
    ) -> None:
        """Switch preview background mode programmatically on both canvases."""
        self.canvas.set_preview_background(background, custom_color)
        self.result_canvas.set_preview_background(background, custom_color)
        idx = self.bg_combo.findData(background)
        if idx >= 0 and self.bg_combo.currentIndex() != idx:
            self.bg_combo.blockSignals(True)
            self.bg_combo.setCurrentIndex(idx)
            self.bg_combo.blockSignals(False)

    def open_image_dialog(self) -> None:
        """Prompt the user to select an image file and start non-blocking load."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "開啟圖片",
            "",
            "圖片檔案 (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff);;所有檔案 (*.*)",
        )
        if file_path:
            self.load_image(Path(file_path))

    def load_image(
        self,
        path: Path,
        policy: UnsupportedFormatPolicy = UnsupportedFormatPolicy.ASK_USER,
    ) -> int:
        """Load an image asynchronously on a QThread worker; returns request_id."""
        self._load_request_id += 1
        request_id = self._load_request_id
        self.status_msg_label.setText(f"載入中：{path.name}...")

        thread = QThread(self)
        worker = _LoadWorker(request_id, self._loader, Path(path), policy)
        worker.moveToThread(thread)

        pair = (thread, worker)
        self._active_workers.append(pair)

        thread.started.connect(worker.run)
        worker.succeeded.connect(self._on_load_succeeded)
        worker.failed.connect(self._on_load_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda: self._cleanup_worker(pair))
        thread.finished.connect(thread.deleteLater)

        thread.start()
        return request_id

    def run_segmentation(self) -> str | None:
        """Start background segmentation on the active document; returns job_id."""
        if self._document is None:
            self.status_msg_label.setText("去背失敗：尚未載入圖片")
            return None

        if self._edit_history.has_manual_edits():
            choice = self._confirm_rerun_with_manual_edits()
            if choice == "cancel":
                self.status_msg_label.setText("已取消重跑去背（保留目前手動修改）")
                return None
            self._pending_preserve_manual_edits = choice == "preserve"
        else:
            self._pending_preserve_manual_edits = False

        try:
            analyzer, segmenter = self._ensure_segmentation_engine()
        except Exception as exc:
            self._pending_preserve_manual_edits = False
            QMessageBox.warning(self, "去背引擎初始化失敗", str(exc))
            self.status_msg_label.setText(f"去背引擎初始化失敗：{exc}")
            self.segmentation_failed.emit(exc)
            return None

        if self._active_seg_token is not None:
            self._active_seg_token.cancel()

        doc = self._document
        job_id = str(uuid.uuid4())
        token = _SimpleCancellationToken()
        self._active_seg_job_id = job_id
        self._active_seg_token = token

        request = JobRequest(
            job_id=job_id,
            document_id=doc.document_id,
            document_version=doc.version,
            mode=self.segmentation_panel.selected_mode(),
            model_id=self.segmentation_panel.selected_model_id(),
            shadow_policy=self.segmentation_panel.shadow_policy(),
        )

        self.segmentation_panel.set_running(True)
        self.run_seg_action.setEnabled(False)
        self.cancel_seg_action.setEnabled(True)
        self.status_msg_label.setText("去背處理中...")

        thread = QThread(self)
        worker = _SegmentationWorker(
            job_id=job_id,
            document=doc,
            analyzer=analyzer,
            segmenter=segmenter,
            request=request,
            cancel_token=token,
        )
        worker.moveToThread(thread)

        pair = (thread, worker)
        self._active_workers.append(pair)

        thread.started.connect(worker.run)
        worker.succeeded.connect(self._on_seg_succeeded)
        worker.failed.connect(self._on_seg_failed)
        worker.cancelled.connect(self._on_seg_cancelled)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda: self._cleanup_worker(pair))
        thread.finished.connect(thread.deleteLater)

        thread.start()
        return job_id

    def cancel_segmentation(self) -> None:
        """Request cooperative cancellation for the active segmentation job."""
        if self._active_seg_token is None:
            return
        self._active_seg_token.cancel()
        self.status_msg_label.setText("正在取消...")
        self.segmentation_panel.cancel_btn.setEnabled(False)
        self.cancel_seg_action.setEnabled(False)

    def submit_prompt(self) -> str | None:
        """Run non-blocking SAM 2 point/box prompt prediction to add an ObjectInstance."""
        if self._document is None:
            self.status_msg_label.setText("提示新增失敗：尚未載入圖片")
            return None
        if not self._prompt_points and self._prompt_box is None:
            self.status_msg_label.setText("請先在畫布上點選正向/負向點或框選範圍")
            return None

        if self._prompt_predictor is None:
            try:
                self._ensure_prompt_registry()
            except Exception as exc:
                QMessageBox.warning(self, "SAM 2 初始化失敗", str(exc))
                self.status_msg_label.setText(f"SAM 2 初始化失敗：{exc}")
                self.prompt_failed.emit(exc)
                return None

        if self._active_prompt_token is not None:
            self._active_prompt_token.cancel()

        doc = self._document
        job_id = str(uuid.uuid4())
        token = _SimpleCancellationToken()
        self._active_prompt_job_id = job_id
        self._active_prompt_token = token

        pts_coords = (
            [[float(x), float(y)] for x, y, _ in self._prompt_points]
            if self._prompt_points
            else None
        )
        pts_labels = (
            [int(lbl) for _, _, lbl in self._prompt_points]
            if self._prompt_points
            else None
        )
        box = self._prompt_box

        self.object_list_panel.set_prompt_running(True)
        self.status_msg_label.setText("提示物件推論中...")

        thread = QThread(self)
        worker = _PromptWorker(
            job_id=job_id,
            document=doc,
            point_coords=pts_coords,
            point_labels=pts_labels,
            box=box,
            cancel_token=token,
            predictor=self._prompt_predictor,
            registry=self._registry,
        )
        worker.moveToThread(thread)

        pair = (thread, worker)
        self._active_workers.append(pair)

        thread.started.connect(worker.run)
        worker.succeeded.connect(self._on_prompt_succeeded)
        worker.failed.connect(self._on_prompt_failed)
        worker.cancelled.connect(self._on_prompt_cancelled)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda: self._cleanup_worker(pair))
        thread.finished.connect(thread.deleteLater)

        thread.start()
        return job_id

    def cancel_prompt(self) -> None:
        """Request cooperative cancellation for the active prompt prediction job."""
        if self._active_prompt_token is None:
            return
        self._active_prompt_token.cancel()
        self.status_msg_label.setText("正在取消提示推論...")

    def clear_prompts(self) -> None:
        """Clear temporary point/box prompts on panel and canvases."""
        self._prompt_points.clear()
        self._prompt_box = None
        self._sync_prompt_ui()

    def _bump_mask_revision(self) -> int:
        self._mask_revision += 1
        return self._mask_revision

    def undo(self) -> EditCommand | None:
        """Undo the latest manual mask edit command."""
        cmd = self._edit_history.undo()
        if cmd is None:
            return None
        self._last_edit_domain = "mask"
        self._bump_mask_revision()
        self._sync_state_from_edit_history(cmd.target_id)
        self.status_msg_label.setText(f"已復原：{cmd.label}")
        return cmd

    def redo(self) -> EditCommand | None:
        """Redo the most recently undone manual mask edit command."""
        cmd = self._edit_history.redo()
        if cmd is None:
            return None
        self._last_edit_domain = "mask"
        self._bump_mask_revision()
        self._sync_state_from_edit_history(cmd.target_id)
        self.status_msg_label.setText(f"已重做：{cmd.label}")
        return cmd

    def undo_drawing(self) -> Any:
        """Undo the latest drawing overlay command."""
        cmd = self._drawing_layer.undo()
        if cmd is None:
            return None
        self._last_edit_domain = "drawing"
        self._refresh_drawing_preview()
        self.status_msg_label.setText(f"已復原繪畫：{cmd.label}")
        return cmd

    def redo_drawing(self) -> Any:
        """Redo the most recently undone drawing overlay command."""
        cmd = self._drawing_layer.redo()
        if cmd is None:
            return None
        self._last_edit_domain = "drawing"
        self._refresh_drawing_preview()
        self.status_msg_label.setText(f"已重做繪畫：{cmd.label}")
        return cmd

    def clear_drawing_layer(self) -> None:
        """Reversibly clear the drawing overlay layer."""
        if self._document is None:
            return
        cmd = self._drawing_layer.clear()
        if cmd is not None:
            self._last_edit_domain = "drawing"
            self._refresh_drawing_preview()
            self.status_msg_label.setText("已清空繪畫圖層")

    def _on_shortcut_undo(self) -> None:
        """Handle Ctrl+Z according to active mode or most recent edit domain."""
        mode = self.canvas.interaction_mode()
        if mode.startswith("draw_") and self._drawing_layer.can_undo:
            self.undo_drawing()
            return
        if self._last_edit_domain == "drawing" and self._drawing_layer.can_undo:
            self.undo_drawing()
            return
        if self._edit_history.can_undo:
            self.undo()
            return
        if self._drawing_layer.can_undo:
            self.undo_drawing()

    def _on_shortcut_redo(self) -> None:
        """Handle Ctrl+Y / Ctrl+Shift+Z according to active mode or most recent edit domain."""
        mode = self.canvas.interaction_mode()
        if mode.startswith("draw_") and self._drawing_layer.can_redo:
            self.redo_drawing()
            return
        if self._last_edit_domain == "drawing" and self._drawing_layer.can_redo:
            self.redo_drawing()
            return
        if self._edit_history.can_redo:
            self.redo()
            return
        if self._drawing_layer.can_redo:
            self.redo_drawing()

    def reset_current_brush_target(self) -> EditCommand | None:
        """Reversibly reset the active brush target mask back to its model baseline."""
        if self._document is None:
            return None
        target_id = self._ensure_brush_target_in_history(self._brush_target_id)
        cmd = self._edit_history.reset_to_base(target_id)
        if cmd is not None:
            self._bump_mask_revision()
            self._sync_state_from_edit_history(target_id)
            self.status_msg_label.setText("已重設回模型基準遮罩")
        return cmd

    def _confirm_rerun_with_manual_edits(self) -> str:
        """Prompt user when re-running segmentation while manual brush edits exist."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("重跑模型確認")
        box.setText(
            "偵測到目前有手動筆刷修改。\n重新執行去背模型時要如何處理既有手動修改？"
        )
        preserve_btn = box.addButton(
            "保留手動修改", QMessageBox.ButtonRole.AcceptRole
        )
        clear_btn = box.addButton(
            "清除並重跑", QMessageBox.ButtonRole.DestructiveRole
        )
        box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(preserve_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked is preserve_btn:
            return "preserve"
        if clicked is clear_btn:
            return "clear"
        return "cancel"

    def _finalize_pending_live_stroke(self) -> None:
        """Ensure any half-finished brush/drawing stroke is committed before snapshot capture."""
        if self._live_stroke_mask is not None:
            mode_str = (
                "brush_restore"
                if self._live_stroke_mode == BrushMode.RESTORE
                else "brush_erase"
            )
            self._on_brush_stroke_finished((), mode_str)
        elif self._live_draw_layer is not None:
            mode_str = self.drawing_panel.tool_mode()
            if mode_str not in ("draw_pen", "draw_eraser"):
                mode_str = "draw_pen"
            self._on_brush_stroke_finished(tuple(self._live_draw_points), mode_str)

    def _capture_export_snapshot(
        self,
        output_dir: Path | None,
        include_mask: bool,
    ) -> tuple[ImageDocument, Mask | None, OutputConfig, tuple[ObjectInstance, ...], np.ndarray | None] | None:
        if self._document is None:
            self.status_msg_label.setText("匯出失敗：尚未載入圖片")
            return None

        if not self.crop_panel.is_valid():
            err = self.crop_panel.validation_error() or "裁切參數無效"
            self.status_msg_label.setText(f"匯出已阻擋：{err}")
            return None

        self._finalize_pending_live_stroke()

        if output_dir is None:
            chosen = QFileDialog.getExistingDirectory(
                self,
                "選擇匯出資料夾",
                str(self._document.source_path.parent),
            )
            if not chosen:
                return None
            target_dir = Path(chosen)
        else:
            target_dir = Path(output_dir)

        crop_rect = self.crop_panel.current_crop_rect()
        mode = self.object_list_panel.multi_object_mode()
        config = OutputConfig(
            output_dir=target_dir,
            crop_rect=crop_rect,
            multi_object_mode=mode,
            tight_crop_objects=self.object_list_panel.tight_crop_objects(),
            crop_padding=self.object_list_panel.crop_padding(),
            preserve_original_bg_on_remove=self.object_list_panel.preserve_original_bg_on_remove(),
            edge_decontamination=self.segmentation_panel.edge_decontamination(),
            edge_choke_px=self.segmentation_panel.edge_choke_px(),
            alpha_cutoff=self.segmentation_panel.alpha_cutoff(),
            defringe_strength=self.segmentation_panel.defringe_strength(),
            include_drawing_layer=self.drawing_panel.include_in_export(),
            write_manifest=self.object_list_panel.write_manifest(),
        )

        if not include_mask:
            mask: Mask | None = None
            instances: tuple[ObjectInstance, ...] = ()
        elif self._instances:
            raw_mask = (
                None
                if mode == MultiObjectOutputMode.EXPORT_INDIVIDUAL
                else self._composed_mask
            )
            if raw_mask is not None:
                m_copy = np.ascontiguousarray(raw_mask.data.copy())
                m_copy.flags.writeable = False
                mask = Mask(data=m_copy, source=raw_mask.source)
            else:
                mask = None
            instances = tuple(
                dataclasses.replace(
                    inst,
                    mask=Mask(
                        data=np.ascontiguousarray(inst.mask.data.copy()),
                        source=inst.mask.source,
                    ),
                )
                for inst in self._instances
            )
        elif (
            self._segmentation_result is None
            and not self._edit_history.has_manual_edits()
        ):
            mask = None
            instances = ()
        else:
            if (
                self._edit_history.has_target(COMPOSITE_TARGET_ID)
                and self._edit_history.has_manual_edits(COMPOSITE_TARGET_ID)
            ):
                m_copy = np.ascontiguousarray(
                    self._edit_history.get_mask(COMPOSITE_TARGET_ID)
                )
                m_copy.flags.writeable = False
                mask = Mask(data=m_copy, source="manual_edit")
            elif self._segmentation_result is not None:
                m_copy = np.ascontiguousarray(
                    self._segmentation_result.composite_mask.data.copy()
                )
                m_copy.flags.writeable = False
                mask = Mask(
                    data=m_copy,
                    source=self._segmentation_result.composite_mask.source,
                )
            else:
                mask = None
            instances = ()

        if config.include_drawing_layer and self._drawing_layer.has_strokes:
            drawing_overlay = np.ascontiguousarray(self._drawing_layer.get_layer_rgba())
            drawing_overlay.flags.writeable = False
        else:
            drawing_overlay = None

        return (self._document, mask, config, instances, drawing_overlay)

    def export_image(
        self,
        output_dir: Path | None = None,
        include_mask: bool = True,
    ) -> tuple[Path, ...] | None:
        """Validate crop state and export synchronously from authoritative snapshots (never from GUI QImage)."""
        snap = self._capture_export_snapshot(output_dir, include_mask)
        if snap is None:
            return None
        document, mask, config, instances, drawing_overlay = snap

        export_kwargs: dict[str, Any] = {"instances": instances}
        if drawing_overlay is not None:
            export_kwargs["drawing_overlay"] = drawing_overlay

        try:
            output_paths, manifest_path = self._exporter.export(
                document,
                mask,
                config,
                **export_kwargs,
            )
        except BgToolError as exc:
            QMessageBox.warning(self, "匯出失敗", str(exc))
            self.status_msg_label.setText(f"匯出失敗：{exc}")
            self.export_failed.emit(exc)
            return None
        except Exception as exc:
            QMessageBox.warning(self, "匯出失敗", f"發生未預期錯誤：{exc}")
            self.status_msg_label.setText(f"匯出失敗：{exc}")
            self.export_failed.emit(exc)
            return None

        self._last_manifest_path = manifest_path
        names = ", ".join(p.name for p in output_paths)
        self.status_msg_label.setText(f"已匯出：{names}")
        self.export_finished.emit(output_paths)
        return output_paths

    def export_image_async(
        self,
        output_dir: Path | None = None,
        include_mask: bool = True,
    ) -> int | None:
        """Capture authoritative snapshot at request time and run export off the GUI thread."""
        snap = self._capture_export_snapshot(output_dir, include_mask)
        if snap is None:
            return None
        document, mask, config, instances, drawing_overlay = snap

        self._export_seq += 1
        export_id = self._export_seq
        self.status_msg_label.setText("正在準備精確匯出...")

        thread = QThread()
        worker = _ExportWorker(
            export_id,
            self._exporter,
            document,
            mask,
            config,
            instances,
            drawing_overlay,
        )
        worker.moveToThread(thread)
        pair = (thread, worker)
        self._active_workers.append(pair)

        worker.succeeded.connect(self._on_export_succeeded)
        worker.failed.connect(self._on_export_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda: self._cleanup_worker(pair))
        thread.finished.connect(thread.deleteLater)
        thread.started.connect(worker.run)
        thread.start()
        return export_id

    @Slot(int, object, object)
    def _on_export_succeeded(
        self, export_id: int, output_paths: tuple[Path, ...], manifest_path: Path | None
    ) -> None:
        del export_id
        self._last_manifest_path = manifest_path
        names = ", ".join(p.name for p in output_paths)
        self.status_msg_label.setText(f"已匯出：{names}")
        self.export_finished.emit(output_paths)

    @Slot(int, object)
    def _on_export_failed(self, export_id: int, exc: Exception) -> None:
        del export_id
        QMessageBox.warning(self, "匯出失敗", str(exc))
        self.status_msg_label.setText(f"匯出失敗：{exc}")
        self.export_failed.emit(exc)

    # ------------------------------------------------------------------
    # Lazy Engine Initialization
    # ------------------------------------------------------------------

    def _build_default_registry(self) -> Any:
        from bgtool.models.cache_manager import ModelCacheManager
        from bgtool.models.registry import ModelRegistry
        from bgtool.models.rembg_adapter import (
            REMBG_DOWNLOAD_SPECS,
            RembgModelAdapter,
        )

        cache_manager = ModelCacheManager()
        registry = ModelRegistry()
        for model_id in REMBG_DOWNLOAD_SPECS:
            registry.register_adapter(
                RembgModelAdapter(
                    model_id=model_id,
                    cache_manager=cache_manager,
                    allow_auto_download=True,
                )
            )

        matting_cls = _resolve_symbol(
            (
                "bgtool.models",
                "bgtool.models.birefnet_matting",
                "bgtool.models.birefnet_matting_adapter",
                "bgtool.models.matting_adapter",
            ),
            "BiRefNetMattingAdapter",
        )
        try:
            matting_adapter = matting_cls(cache_manager=cache_manager)
        except TypeError:
            matting_adapter = matting_cls()
        if hasattr(matting_adapter, "info"):
            registry.register_adapter(matting_adapter)

        sam2_cls = _resolve_symbol(
            ("bgtool.models", "bgtool.models.sam2_adapter"),
            "Sam2ModelAdapter",
        )
        try:
            sam2_adapter = sam2_cls(cache_manager=cache_manager)
        except TypeError:
            sam2_adapter = sam2_cls()
        if hasattr(sam2_adapter, "info"):
            registry.register_adapter(sam2_adapter)

        from bgtool.models.grounding_dino_adapter import GroundingDinoAdapter

        registry.register_adapter(GroundingDinoAdapter(cache_manager=cache_manager))

        return registry

    def _ensure_prompt_registry(self) -> Any:
        if self._registry is None:
            self._registry = self._build_default_registry()
        return self._registry

    def _ensure_p2_service(self) -> Any:
        """Lazily construct OptionalP2Service with default-disabled Gemini adapter."""
        if self._p2_service is None:
            from bgtool.models.gemini_helper import (
                GeminiAssistantAdapter,
                GeminiConfig,
            )
            from bgtool.services.optional_p2_service import OptionalP2Service

            registry = self._ensure_prompt_registry()
            self._p2_service = OptionalP2Service(
                registry=registry,
                gemini_adapter=GeminiAssistantAdapter(GeminiConfig(enabled=False)),
            )
        return self._p2_service

    def _ensure_segmentation_engine(self) -> tuple[BackgroundAnalyzer, Segmenter]:
        """Lazily instantiate default analyzer, model registry, and hybrid segmenter."""
        if self._analyzer is None:
            from bgtool.core.analysis import LabBackgroundAnalyzer

            self._analyzer = LabBackgroundAnalyzer()

        if self._segmenter is None:
            registry = self._ensure_prompt_registry()
            segmenter_cls = _resolve_symbol(
                (
                    "bgtool.core",
                    "bgtool.core.hybrid_segmenter",
                ),
                "SmartHybridSegmenter",
            )
            self._segmenter = segmenter_cls(
                registry=registry, analyzer=self._analyzer
            )

        assert self._analyzer is not None and self._segmenter is not None
        return self._analyzer, self._segmenter

    def _ensure_batch_service(self) -> BatchService:
        """Lazily construct BatchService reusing MainWindow's loader, engine, and exporter."""
        if self._batch_service is None:
            analyzer, segmenter = self._ensure_segmentation_engine()
            self._batch_service = BatchService(
                loader=self._loader,
                analyzer=analyzer,
                segmenter=segmenter,
                exporter=self._exporter,
                model_registry=self._registry,
            )
        return self._batch_service

    # ------------------------------------------------------------------
    # Batch Processing API & Slots
    # ------------------------------------------------------------------

    def open_batch_files_dialog(self) -> None:
        """Prompt user for multiple image files and add them to BatchPanel."""
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "匯入批次圖片",
            "",
            "圖片檔案 (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff);;所有檔案 (*.*)",
        )
        if paths:
            self.batch_panel.add_paths([Path(p) for p in paths])
            self.side_tabs.setCurrentWidget(self.batch_panel)

    def open_batch_folder_dialog(self) -> None:
        """Prompt user for a folder and discover image files into BatchPanel."""
        folder = QFileDialog.getExistingDirectory(self, "匯入資料夾")
        if folder:
            discovered = discover_batch_paths([Path(folder)])
            self.batch_panel.add_paths(discovered)
            self.side_tabs.setCurrentWidget(self.batch_panel)

    def _resolve_batch_config(self, target_dir: Path) -> BatchConfig | None:
        crop_rect: CropRect | None = None
        if self.batch_panel.apply_crop_enabled():
            if not self.crop_panel.is_valid():
                err = self.crop_panel.validation_error() or "裁切參數無效"
                self.status_msg_label.setText(f"批次處理已阻擋：{err}")
                return None
            crop_rect = self.crop_panel.current_crop_rect()
            if crop_rect is None:
                self.status_msg_label.setText(
                    "批次處理已阻擋：已勾選套用裁切，請先設定有效裁切範圍"
                )
                return None

        return BatchConfig(
            output_dir=target_dir,
            mode=self.segmentation_panel.selected_mode(),
            model_id=self.segmentation_panel.selected_model_id(),
            shadow_policy=self.segmentation_panel.shadow_policy(),
            crop_rect=crop_rect,
            multi_object_mode=self.batch_panel.multi_object_mode(),
            tight_crop_objects=self.object_list_panel.tight_crop_objects(),
            crop_padding=self.object_list_panel.crop_padding(),
            edge_decontamination=self.segmentation_panel.edge_decontamination(),
            skip_export_on_needs_review=self.batch_panel.skip_export_on_needs_review(),
            write_manifest=self.batch_panel.write_manifest(),
        )

    def start_batch(
        self,
        paths: Sequence[Path] | None = None,
        output_dir: Path | None = None,
    ) -> str | None:
        """Start sequential non-blocking batch processing on QThread; returns run_id."""
        if paths is not None:
            self.batch_panel.add_paths(paths)

        queued = self.batch_panel.queued_paths()
        if not queued:
            self.status_msg_label.setText("批次佇列為空，請先匯入圖片或資料夾")
            return None

        if output_dir is not None:
            target_dir = Path(output_dir)
            self.batch_panel.set_output_dir(target_dir)
        else:
            existing_dir = self.batch_panel.output_dir()
            if existing_dir is None:
                chosen = QFileDialog.getExistingDirectory(self, "選擇批次輸出資料夾")
                if not chosen:
                    return None
                target_dir = Path(chosen)
                self.batch_panel.set_output_dir(target_dir)
            else:
                target_dir = existing_dir

        config = self._resolve_batch_config(target_dir)
        if config is None:
            return None

        try:
            batch_service = self._ensure_batch_service()
        except Exception as exc:
            QMessageBox.warning(self, "批次服務初始化失敗", str(exc))
            self.status_msg_label.setText(f"批次服務初始化失敗：{exc}")
            self.batch_failed.emit(exc)
            return None

        if self._active_batch_token is not None:
            self._active_batch_token.cancel()

        run_id = str(uuid.uuid4())
        token = BatchCancellationToken()
        self._active_batch_run_id = run_id
        self._active_batch_token = token

        self.batch_panel.reset_statuses_for_run()
        self.batch_panel.set_running(True)
        self.status_msg_label.setText(f"批次處理中（共 {len(queued)} 張）...")

        thread = QThread(self)
        worker = _BatchWorker(
            batch_run_id=run_id,
            batch_service=batch_service,
            config=config,
            cancel_token=token,
            paths=queued,
        )
        worker.moveToThread(thread)

        pair = (thread, worker)
        self._active_workers.append(pair)

        thread.started.connect(worker.run)
        worker.item_updated.connect(self._on_batch_item_updated)
        worker.succeeded.connect(self._on_batch_succeeded)
        worker.failed.connect(self._on_batch_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda: self._cleanup_worker(pair))
        thread.finished.connect(thread.deleteLater)

        thread.start()
        return run_id

    def cancel_batch(self) -> None:
        """Request cooperative cancellation for the active batch run."""
        if self._active_batch_token is None:
            return
        self._active_batch_token.cancel()
        self.status_msg_label.setText("正在取消批次...")
        self.batch_panel.cancel_btn.setEnabled(False)

    def retry_failed_batch(self, output_dir: Path | None = None) -> str | None:
        """Re-run only FAILED/CANCELLED items from the previous BatchSummary."""
        prev = self._last_batch_summary
        if prev is None or (prev.failed + prev.cancelled) <= 0:
            self.status_msg_label.setText("目前沒有可重試的失敗或取消項目")
            return None

        if output_dir is not None:
            target_dir = Path(output_dir)
            self.batch_panel.set_output_dir(target_dir)
        else:
            existing_dir = self.batch_panel.output_dir()
            if existing_dir is None:
                chosen = QFileDialog.getExistingDirectory(self, "選擇批次輸出資料夾")
                if not chosen:
                    return None
                target_dir = Path(chosen)
                self.batch_panel.set_output_dir(target_dir)
            else:
                target_dir = existing_dir

        config = self._resolve_batch_config(target_dir)
        if config is None:
            return None

        try:
            batch_service = self._ensure_batch_service()
        except Exception as exc:
            QMessageBox.warning(self, "批次服務初始化失敗", str(exc))
            self.status_msg_label.setText(f"批次服務初始化失敗：{exc}")
            self.batch_failed.emit(exc)
            return None

        if self._active_batch_token is not None:
            self._active_batch_token.cancel()

        run_id = str(uuid.uuid4())
        token = BatchCancellationToken()
        self._active_batch_run_id = run_id
        self._active_batch_token = token

        retry_paths = [
            it.source_path
            for it in prev.items
            if it.status in (JobStatus.FAILED, JobStatus.CANCELLED)
        ]
        self.batch_panel.reset_statuses_for_run(retry_paths)
        self.batch_panel.set_running(True)
        self.status_msg_label.setText(f"正在重試失敗項目（{len(retry_paths)} 張）...")

        thread = QThread(self)
        worker = _BatchWorker(
            batch_run_id=run_id,
            batch_service=batch_service,
            config=config,
            cancel_token=token,
            previous_summary=prev,
        )
        worker.moveToThread(thread)

        pair = (thread, worker)
        self._active_workers.append(pair)

        thread.started.connect(worker.run)
        worker.item_updated.connect(self._on_batch_item_updated)
        worker.succeeded.connect(self._on_batch_succeeded)
        worker.failed.connect(self._on_batch_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda: self._cleanup_worker(pair))
        thread.finished.connect(thread.deleteLater)

        thread.start()
        return run_id

    @Slot(str, int, int, object)
    def _on_batch_item_updated(
        self, batch_run_id: str, idx: int, total: int, state: BatchItemState
    ) -> None:
        if batch_run_id != self._active_batch_run_id:
            return
        self.batch_panel.update_item_state(idx, total, state)
        self.batch_item_updated.emit(state)

    @Slot(str, object)
    def _on_batch_succeeded(self, batch_run_id: str, summary: BatchSummary) -> None:
        if batch_run_id != self._active_batch_run_id:
            return
        self._active_batch_run_id = None
        self._active_batch_token = None
        self._last_batch_summary = summary

        self.batch_panel.set_running(False)
        self.batch_panel.set_summary(summary)
        self.status_msg_label.setText(
            f"批次完成：成功 {summary.succeeded}、需複核 {summary.needs_review}、"
            f"失敗 {summary.failed}、取消 {summary.cancelled}"
        )
        self.batch_finished.emit(summary)

    @Slot(str, object)
    def _on_batch_failed(self, batch_run_id: str, exc: Exception) -> None:
        if batch_run_id != self._active_batch_run_id:
            return
        self._active_batch_run_id = None
        self._active_batch_token = None
        self.batch_panel.set_running(False)
        QMessageBox.warning(self, "批次處理失敗", str(exc))
        self.status_msg_label.setText(f"批次處理失敗：{exc}")
        self.batch_failed.emit(exc)

    @Slot(object)
    def _on_open_review_path(self, path: object) -> None:
        if isinstance(path, Path):
            self.load_image(path)

    # ------------------------------------------------------------------
    # Optional P2 Dialog & Workers (Local Text Detection & Gemini Assist)
    # ------------------------------------------------------------------

    def open_optional_p2_dialog(self) -> Any:
        """Lazily create and show OptionalP2Dialog synced to the active document."""
        if self._optional_p2_dialog is None:
            from bgtool.gui.optional_p2_dialog import OptionalP2Dialog

            dialog = OptionalP2Dialog(document=self._document, parent=self)
            dialog.local_text_segment_requested.connect(self.run_text_segmentation)
            dialog.gemini_assist_requested.connect(
                self._on_dialog_gemini_assist_requested
            )
            dialog.gemini_apply_boxes_requested.connect(self.run_box_segmentation)
            self._optional_p2_dialog = dialog
        else:
            self._optional_p2_dialog.set_document(self._document)
        self._optional_p2_dialog.show()
        self._optional_p2_dialog.raise_()
        self._optional_p2_dialog.activateWindow()
        return self._optional_p2_dialog

    def _on_dialog_gemini_assist_requested(
        self, task_prompt: str, consent: Any, api_key: str
    ) -> None:
        dialog = self._optional_p2_dialog
        if dialog is None or not dialog.enable_gemini_checkbox.isChecked():
            return
        try:
            p2_service = self._ensure_p2_service()
        except Exception as exc:
            QMessageBox.warning(self, "雲端輔助初始化失敗", str(exc))
            self.status_msg_label.setText(f"雲端輔助初始化失敗：{exc}")
            self.gemini_assist_failed.emit(exc)
            return

        adapter = getattr(p2_service, "gemini_adapter", None)
        if adapter is not None and hasattr(adapter, "set_config") and hasattr(adapter, "config"):
            adapter.set_config(dataclasses.replace(adapter.config, enabled=True))

        self.run_gemini_assist(task_prompt, consent, api_key=api_key)

    def _launch_p2_worker(
        self,
        worker: _BaseP2Worker,
        *,
        on_succeeded: Any,
        on_failed: Any,
        on_cancelled: Any,
    ) -> None:
        thread = QThread(self)
        worker.moveToThread(thread)

        pair = (thread, worker)
        self._active_workers.append(pair)

        thread.started.connect(worker.run)
        worker.succeeded.connect(on_succeeded)
        worker.failed.connect(on_failed)
        worker.cancelled.connect(on_cancelled)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda: self._cleanup_worker(pair))
        thread.finished.connect(thread.deleteLater)
        thread.start()

    def _is_active_p2_job(
        self,
        job_id: str,
        doc_id: str,
        doc_version: int,
        token: _SimpleCancellationToken,
        *,
        check_cancelled: bool = True,
    ) -> bool:
        if check_cancelled and token.is_cancelled():
            return False
        return (
            job_id == self._active_p2_job_id
            and self._document is not None
            and self._document.document_id == doc_id
            and self._document.version == doc_version
        )

    def _merge_p2_instances(
        self, instances: Sequence[ObjectInstance], id_prefix: str
    ) -> tuple[ObjectInstance, ...]:
        existing_ids = {inst.instance_id for inst in self._instances}
        added: list[ObjectInstance] = []
        for inst in instances:
            new_inst = inst
            if not new_inst.instance_id or new_inst.instance_id in existing_ids:
                idx = 1
                while f"{id_prefix}_{idx:02d}" in existing_ids:
                    idx += 1
                new_inst = dataclasses.replace(
                    new_inst,
                    instance_id=f"{id_prefix}_{idx:02d}",
                )
            existing_ids.add(new_inst.instance_id)
            self._instances = self._instance_service.add_instance(
                self._instances, new_inst
            )
            self._edit_history.ensure_target(
                new_inst.instance_id, new_inst.mask.data, EditTargetType.INSTANCE
            )
            added.append(new_inst)

        if added:
            self._active_instance_id = added[0].instance_id
            self._bump_mask_revision()
            self._refresh_instances_and_preview()
        return tuple(added)

    def run_text_segmentation(
        self, prompt: str, box_threshold: float = 0.30
    ) -> str | None:
        """Run local Grounding DINO + SAM 2.1 text segmentation on a worker thread."""
        if self._document is None:
            self.status_msg_label.setText("文字分割失敗：尚未載入圖片")
            return None
        cleaned = prompt.strip()
        if not cleaned:
            self.status_msg_label.setText("文字分割失敗：請輸入文字提示")
            return None

        try:
            p2_service = self._ensure_p2_service()
        except Exception as exc:
            QMessageBox.warning(self, "P2 服務初始化失敗", str(exc))
            self.status_msg_label.setText(f"P2 服務初始化失敗：{exc}")
            self.text_segment_failed.emit(exc)
            return None

        if self._active_p2_token is not None:
            self._active_p2_token.cancel()

        doc = self._document
        job_id = str(uuid.uuid4())
        token = _SimpleCancellationToken()
        self._active_p2_job_id = job_id
        self._active_p2_token = token

        if self._optional_p2_dialog is not None:
            self._optional_p2_dialog.set_running(True)
        self.status_msg_label.setText(f"本地文字偵測與分割中：{cleaned}...")

        worker = _TextSegmentWorker(
            job_id=job_id,
            document=doc,
            p2_service=p2_service,
            text_prompt=cleaned,
            box_threshold=box_threshold,
            cancel_token=token,
        )
        self._launch_p2_worker(
            worker,
            on_succeeded=self._on_text_segment_succeeded,
            on_failed=self._on_text_segment_failed,
            on_cancelled=self._on_text_segment_cancelled,
        )
        return job_id

    def run_gemini_assist(
        self, task_prompt: str, consent: Any, api_key: str = ""
    ) -> str | None:
        """Run opt-in Gemini cloud preview analysis off the UI thread."""
        if self._document is None:
            self.status_msg_label.setText("雲端輔助失敗：尚未載入圖片")
            return None

        try:
            p2_service = self._ensure_p2_service()
        except Exception as exc:
            QMessageBox.warning(self, "雲端輔助初始化失敗", str(exc))
            self.status_msg_label.setText(f"雲端輔助初始化失敗：{exc}")
            self.gemini_assist_failed.emit(exc)
            return None

        if self._active_p2_token is not None:
            self._active_p2_token.cancel()

        doc = self._document
        job_id = str(uuid.uuid4())
        token = _SimpleCancellationToken()
        self._active_p2_job_id = job_id
        self._active_p2_token = token

        if self._optional_p2_dialog is not None:
            self._optional_p2_dialog.set_running(True)
        self.status_msg_label.setText("Gemini 雲端輔助分析中...")

        worker = _GeminiAssistWorker(
            job_id=job_id,
            document=doc,
            p2_service=p2_service,
            task_prompt=task_prompt,
            consent=consent,
            api_key=api_key,
            cancel_token=token,
        )
        self._launch_p2_worker(
            worker,
            on_succeeded=self._on_gemini_assist_succeeded,
            on_failed=self._on_gemini_assist_failed,
            on_cancelled=self._on_gemini_assist_cancelled,
        )
        return job_id

    def run_box_segmentation(self, boxes: Sequence[Any]) -> str | None:
        """Run local SAM 2.1 segmentation on Gemini-suggested boxes off the UI thread."""
        if self._document is None:
            self.status_msg_label.setText("邊界框分割失敗：尚未載入圖片")
            return None
        if not boxes:
            self.status_msg_label.setText("沒有可分割的建議邊界框")
            return None

        try:
            p2_service = self._ensure_p2_service()
        except Exception as exc:
            QMessageBox.warning(self, "P2 服務初始化失敗", str(exc))
            self.status_msg_label.setText(f"P2 服務初始化失敗：{exc}")
            self.box_segment_failed.emit(exc)
            return None

        if self._active_p2_token is not None:
            self._active_p2_token.cancel()

        doc = self._document
        job_id = str(uuid.uuid4())
        token = _SimpleCancellationToken()
        self._active_p2_job_id = job_id
        self._active_p2_token = token

        if self._optional_p2_dialog is not None:
            self._optional_p2_dialog.set_running(True)
        self.status_msg_label.setText("正在以建議邊界框執行本地 SAM 2 分割...")

        worker = _BoxSegmentWorker(
            job_id=job_id,
            document=doc,
            p2_service=p2_service,
            boxes=boxes,
            cancel_token=token,
        )
        self._launch_p2_worker(
            worker,
            on_succeeded=self._on_box_segment_succeeded,
            on_failed=self._on_box_segment_failed,
            on_cancelled=self._on_box_segment_cancelled,
        )
        return job_id

    @Slot(str, str, int, object, object)
    def _on_text_segment_succeeded(
        self,
        job_id: str,
        doc_id: str,
        doc_version: int,
        token: _SimpleCancellationToken,
        instances: tuple[ObjectInstance, ...],
    ) -> None:
        if not self._is_active_p2_job(job_id, doc_id, doc_version, token):
            return
        self._active_p2_job_id = None
        self._active_p2_token = None
        if self._optional_p2_dialog is not None:
            self._optional_p2_dialog.set_running(False)

        added = self._merge_p2_instances(instances, "obj_text")
        msg = (
            f"本地文字偵測分割完成：新增 {len(added)} 個物件"
            if added
            else "本地文字偵測完成：未偵測到符合提示的物件"
        )
        self.status_msg_label.setText(msg)
        if self._optional_p2_dialog is not None:
            self._optional_p2_dialog.set_status(msg)
        self.text_segment_finished.emit(added)

    @Slot(str, str, int, object, object)
    def _on_text_segment_failed(
        self,
        job_id: str,
        doc_id: str,
        doc_version: int,
        token: _SimpleCancellationToken,
        exc: Exception,
    ) -> None:
        if not self._is_active_p2_job(job_id, doc_id, doc_version, token):
            return
        self._active_p2_job_id = None
        self._active_p2_token = None
        if self._optional_p2_dialog is not None:
            self._optional_p2_dialog.set_running(False)
            self._optional_p2_dialog.set_status(f"文字偵測分割失敗：{exc}")
        QMessageBox.warning(self, "文字偵測分割失敗", str(exc))
        self.status_msg_label.setText(f"文字偵測分割失敗：{exc}")
        self.text_segment_failed.emit(exc)

    @Slot(str, str, int, object)
    def _on_text_segment_cancelled(
        self,
        job_id: str,
        doc_id: str,
        doc_version: int,
        token: _SimpleCancellationToken,
    ) -> None:
        if not self._is_active_p2_job(
            job_id, doc_id, doc_version, token, check_cancelled=False
        ):
            return
        self._active_p2_job_id = None
        self._active_p2_token = None
        if self._optional_p2_dialog is not None:
            self._optional_p2_dialog.set_running(False)
            self._optional_p2_dialog.set_status("文字偵測分割已取消")
        self.status_msg_label.setText("文字偵測分割已取消")
        self.text_segment_cancelled.emit()

    @Slot(str, str, int, object, object)
    def _on_gemini_assist_succeeded(
        self,
        job_id: str,
        doc_id: str,
        doc_version: int,
        token: _SimpleCancellationToken,
        result: Any,
    ) -> None:
        if not self._is_active_p2_job(job_id, doc_id, doc_version, token):
            return
        self._active_p2_job_id = None
        self._active_p2_token = None
        if self._optional_p2_dialog is not None:
            self._optional_p2_dialog.set_running(False)
            self._optional_p2_dialog.show_gemini_result(result)
        scene = getattr(result, "scene_type", None) or "未提供"
        box_count = len(getattr(result, "suggested_boxes", ()))
        self.status_msg_label.setText(
            f"Gemini 雲端輔助完成（場景：{scene}，建議框 {box_count} 個；原圖未更動）"
        )
        self.gemini_assist_finished.emit(result)

    @Slot(str, str, int, object, object)
    def _on_gemini_assist_failed(
        self,
        job_id: str,
        doc_id: str,
        doc_version: int,
        token: _SimpleCancellationToken,
        exc: Exception,
    ) -> None:
        if not self._is_active_p2_job(job_id, doc_id, doc_version, token):
            return
        self._active_p2_job_id = None
        self._active_p2_token = None
        if self._optional_p2_dialog is not None:
            self._optional_p2_dialog.set_running(False)
            self._optional_p2_dialog.set_status(f"Gemini 雲端輔助失敗：{exc}")
        QMessageBox.warning(self, "Gemini 雲端輔助失敗", str(exc))
        self.status_msg_label.setText(f"Gemini 雲端輔助失敗：{exc}")
        self.gemini_assist_failed.emit(exc)

    @Slot(str, str, int, object)
    def _on_gemini_assist_cancelled(
        self,
        job_id: str,
        doc_id: str,
        doc_version: int,
        token: _SimpleCancellationToken,
    ) -> None:
        if not self._is_active_p2_job(
            job_id, doc_id, doc_version, token, check_cancelled=False
        ):
            return
        self._active_p2_job_id = None
        self._active_p2_token = None
        if self._optional_p2_dialog is not None:
            self._optional_p2_dialog.set_running(False)
            self._optional_p2_dialog.set_status("Gemini 雲端輔助已取消")
        self.status_msg_label.setText("Gemini 雲端輔助已取消")
        self.gemini_assist_cancelled.emit()

    @Slot(str, str, int, object, object)
    def _on_box_segment_succeeded(
        self,
        job_id: str,
        doc_id: str,
        doc_version: int,
        token: _SimpleCancellationToken,
        instances: tuple[ObjectInstance, ...],
    ) -> None:
        if not self._is_active_p2_job(job_id, doc_id, doc_version, token):
            return
        self._active_p2_job_id = None
        self._active_p2_token = None
        if self._optional_p2_dialog is not None:
            self._optional_p2_dialog.set_running(False)

        added = self._merge_p2_instances(instances, "obj_gemini")
        msg = (
            f"建議邊界框本地 SAM 2 分割完成：新增 {len(added)} 個物件"
            if added
            else "建議邊界框分割完成：未產生有效物件"
        )
        self.status_msg_label.setText(msg)
        if self._optional_p2_dialog is not None:
            self._optional_p2_dialog.set_status(msg)
        self.box_segment_finished.emit(added)

    @Slot(str, str, int, object, object)
    def _on_box_segment_failed(
        self,
        job_id: str,
        doc_id: str,
        doc_version: int,
        token: _SimpleCancellationToken,
        exc: Exception,
    ) -> None:
        if not self._is_active_p2_job(job_id, doc_id, doc_version, token):
            return
        self._active_p2_job_id = None
        self._active_p2_token = None
        if self._optional_p2_dialog is not None:
            self._optional_p2_dialog.set_running(False)
            self._optional_p2_dialog.set_status(f"建議邊界框分割失敗：{exc}")
        QMessageBox.warning(self, "建議邊界框分割失敗", str(exc))
        self.status_msg_label.setText(f"建議邊界框分割失敗：{exc}")
        self.box_segment_failed.emit(exc)

    @Slot(str, str, int, object)
    def _on_box_segment_cancelled(
        self,
        job_id: str,
        doc_id: str,
        doc_version: int,
        token: _SimpleCancellationToken,
    ) -> None:
        if not self._is_active_p2_job(
            job_id, doc_id, doc_version, token, check_cancelled=False
        ):
            return
        self._active_p2_job_id = None
        self._active_p2_token = None
        if self._optional_p2_dialog is not None:
            self._optional_p2_dialog.set_running(False)
            self._optional_p2_dialog.set_status("建議邊界框分割已取消")
        self.status_msg_label.setText("建議邊界框分割已取消")
        self.box_segment_cancelled.emit()

    # ------------------------------------------------------------------
    # Slots & View Helpers
    # ------------------------------------------------------------------

    @Slot(int, object)
    def _on_load_succeeded(self, request_id: int, document: ImageDocument) -> None:
        # Reject stale callbacks from superseded load requests (Spec Section 9.1).
        if request_id != self._load_request_id:
            return

        if self._active_seg_token is not None:
            self._active_seg_token.cancel()
        if self._active_prompt_token is not None:
            self._active_prompt_token.cancel()
        if self._active_p2_token is not None:
            self._active_p2_token.cancel()
        self._active_seg_job_id = None
        self._active_seg_token = None
        self._active_prompt_job_id = None
        self._active_prompt_token = None
        self._active_p2_job_id = None
        self._active_p2_token = None

        self._segmentation_result = None
        self._instances = ()
        self._active_instance_id = None
        self._composed_mask = None
        self._last_manifest_path = None
        self._prompt_points.clear()
        self._prompt_box = None
        self._live_stroke_mask = None
        self._live_stroke_before = None
        self._live_stroke_mode = None
        self._live_roi_cache = None
        self._live_composed_alpha = None
        self._pending_preserve_manual_edits = False
        self._brush_target_id = COMPOSITE_TARGET_ID

        self._refinement_coordinator.invalidate()
        self._cached_refined_key = None
        self._cached_refined_rgba = None
        self._cached_refined_alpha = None
        self._bump_mask_revision()

        self._document = document
        self._document_version += 1
        self._edit_history.reset_for_document(document)
        self._drawing_layer.reset_for_document(document)
        self._live_draw_layer = None
        self._live_draw_dirty_rect = None
        self._live_draw_points.clear()
        self._last_edit_domain = "mask"
        self._canvas_drawing_synced = False
        self._result_canvas_drawing_synced = False

        self.canvas.set_document(document)
        self.result_canvas.set_document(document)
        self.crop_panel.set_image_size(document.width, document.height)
        self.segmentation_panel.clear()
        self.segmentation_panel.set_running(False)
        self.object_list_panel.set_instances(document, (), active_id=None)
        self.object_list_panel.set_prompt_summary((), None)
        self.object_list_panel.set_prompt_running(False)
        if self._optional_p2_dialog is not None:
            self._optional_p2_dialog.set_document(document)
            self._optional_p2_dialog.set_running(False)

        self.run_seg_action.setEnabled(True)
        self.cancel_seg_action.setEnabled(False)
        self.export_action.setEnabled(True)

        self._refresh_brush_panel()
        self._refresh_drawing_preview()
        self._refresh_edge_refinement_preview()
        self._apply_view_mode(self.segmentation_panel.view_mode(), force=True)
        self._update_info_panel(document)
        self.status_size_label.setText(f"尺寸: {document.width}×{document.height}")
        self.status_coord_label.setText("X: -, Y: -")
        self.status_rgba_label.setText("RGBA(-, -, -, -)")
        self.status_msg_label.setText(f"已載入：{document.source_path.name}")
        self.document_loaded.emit(document)

    @Slot(int, object, object)
    def _on_load_failed(self, request_id: int, path: Path, exc: Exception) -> None:
        if request_id != self._load_request_id:
            return

        if isinstance(exc, UnsupportedFormatError) and "CONVERSION_REQUIRED:" in str(exc):
            answer = QMessageBox.question(
                self,
                "需要格式轉換確認",
                f"{exc}\n\n是否同意轉換為 8-bit RGBA 並載入？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.Yes:
                self.load_image(path, UnsupportedFormatPolicy.CONVERT_WITH_CONSENT)
                return
            self.status_msg_label.setText("已取消載入（未同意轉換格式）")
            self.load_failed.emit(exc)
            return

        title = "不支援的格式" if isinstance(exc, UnsupportedFormatError) else "載入失敗"
        QMessageBox.warning(self, title, str(exc))
        self.status_msg_label.setText(f"{title}：{exc}")
        self.load_failed.emit(exc)

    @Slot(str, str, int, object, object)
    def _on_seg_succeeded(
        self,
        job_id: str,
        doc_id: str,
        doc_version: int,
        token: _SimpleCancellationToken,
        result: SegmentationResult,
    ) -> None:
        # Strict T25 stale-document and cooperative cancellation guard.
        if (
            token.is_cancelled()
            or job_id != self._active_seg_job_id
            or self._document is None
            or self._document.document_id != doc_id
            or self._document.version != doc_version
        ):
            return

        self._active_seg_job_id = None
        self._active_seg_token = None
        self._segmentation_result = result
        self._instances = detect_instance_overlaps(result.objects) if result.objects else ()
        self._active_instance_id = (
            self._instances[0].instance_id if self._instances else None
        )

        preserve_edits = self._pending_preserve_manual_edits
        self._pending_preserve_manual_edits = False
        self._edit_history.set_base_masks(
            result.composite_mask.data,
            self._instances,
            preserve_manual_edits=preserve_edits,
        )
        if preserve_edits and self._instances:
            synced: list[ObjectInstance] = []
            for inst in self._instances:
                if self._edit_history.has_target(inst.instance_id):
                    edited_alpha = self._edit_history.get_mask(inst.instance_id)
                    new_bbox = compute_bbox_from_alpha(edited_alpha)
                    synced.append(
                        dataclasses.replace(
                            inst,
                            mask=Mask(data=edited_alpha, source=inst.source_model),
                            bbox=new_bbox or inst.bbox,
                        )
                    )
                else:
                    synced.append(inst)
            self._instances = detect_instance_overlaps(tuple(synced))

        if (
            self._brush_target_id != COMPOSITE_TARGET_ID
            and not self._edit_history.has_target(self._brush_target_id)
        ):
            self._brush_target_id = COMPOSITE_TARGET_ID

        self._bump_mask_revision()
        self.segmentation_panel.set_running(False)
        self.run_seg_action.setEnabled(True)
        self.cancel_seg_action.setEnabled(False)
        self.segmentation_panel.set_result(result)
        self._refresh_instances_and_preview()

        review_suffix = "（需人工複核）" if result.needs_review else ""
        self.status_msg_label.setText(
            f"去背完成：耗時 {result.elapsed_seconds:.2f} s{review_suffix}"
        )
        self.segmentation_finished.emit(result)

    @Slot(str, str, int, object, object)
    def _on_seg_failed(
        self,
        job_id: str,
        doc_id: str,
        doc_version: int,
        token: _SimpleCancellationToken,
        exc: Exception,
    ) -> None:
        if (
            token.is_cancelled()
            or job_id != self._active_seg_job_id
            or self._document is None
            or self._document.document_id != doc_id
            or self._document.version != doc_version
        ):
            return

        self._active_seg_job_id = None
        self._active_seg_token = None
        self.segmentation_panel.set_running(False)
        self.run_seg_action.setEnabled(True)
        self.cancel_seg_action.setEnabled(False)

        QMessageBox.warning(self, "去背失敗", str(exc))
        self.status_msg_label.setText(f"去背失敗：{exc}")
        self.segmentation_failed.emit(exc)

    @Slot(str, str, int, object)
    def _on_seg_cancelled(
        self,
        job_id: str,
        doc_id: str,
        doc_version: int,
        token: _SimpleCancellationToken,
    ) -> None:
        del token
        if (
            job_id != self._active_seg_job_id
            or self._document is None
            or self._document.document_id != doc_id
            or self._document.version != doc_version
        ):
            return

        self._active_seg_job_id = None
        self._active_seg_token = None
        self.segmentation_panel.set_running(False)
        self.run_seg_action.setEnabled(True)
        self.cancel_seg_action.setEnabled(False)
        self.status_msg_label.setText("去背已取消")
        self.segmentation_cancelled.emit()

    @Slot(str, str, int, object, object)
    def _on_prompt_succeeded(
        self,
        job_id: str,
        doc_id: str,
        doc_version: int,
        token: _SimpleCancellationToken,
        instance: ObjectInstance,
    ) -> None:
        if (
            token.is_cancelled()
            or job_id != self._active_prompt_job_id
            or self._document is None
            or self._document.document_id != doc_id
            or self._document.version != doc_version
        ):
            return

        self._active_prompt_job_id = None
        self._active_prompt_token = None
        self.object_list_panel.set_prompt_running(False)

        existing_ids = {inst.instance_id for inst in self._instances}
        new_inst = instance
        if new_inst.instance_id in existing_ids or not new_inst.instance_id:
            idx = 1
            while f"obj_prompt_{idx:02d}" in existing_ids:
                idx += 1
            new_inst = dataclasses.replace(
                new_inst,
                instance_id=f"obj_prompt_{idx:02d}",
                name=f"物件 {len(self._instances) + 1:02d}",
            )

        self._instances = self._instance_service.add_instance(self._instances, new_inst)
        self._edit_history.ensure_target(
            new_inst.instance_id, new_inst.mask.data, EditTargetType.INSTANCE
        )
        self._active_instance_id = new_inst.instance_id
        self.clear_prompts()
        self._bump_mask_revision()
        self._refresh_instances_and_preview()

        self.status_msg_label.setText(f"已新增提示物件：{new_inst.name}")
        self.prompt_finished.emit(new_inst)

    @Slot(str, str, int, object, object)
    def _on_prompt_failed(
        self,
        job_id: str,
        doc_id: str,
        doc_version: int,
        token: _SimpleCancellationToken,
        exc: Exception,
    ) -> None:
        if (
            token.is_cancelled()
            or job_id != self._active_prompt_job_id
            or self._document is None
            or self._document.document_id != doc_id
            or self._document.version != doc_version
        ):
            return

        self._active_prompt_job_id = None
        self._active_prompt_token = None
        self.object_list_panel.set_prompt_running(False)
        QMessageBox.warning(self, "提示推論失敗", str(exc))
        self.status_msg_label.setText(f"提示推論失敗：{exc}")
        self.prompt_failed.emit(exc)

    @Slot(str, str, int, object)
    def _on_prompt_cancelled(
        self,
        job_id: str,
        doc_id: str,
        doc_version: int,
        token: _SimpleCancellationToken,
    ) -> None:
        del token
        if (
            job_id != self._active_prompt_job_id
            or self._document is None
            or self._document.document_id != doc_id
            or self._document.version != doc_version
        ):
            return

        self._active_prompt_job_id = None
        self._active_prompt_token = None
        self.object_list_panel.set_prompt_running(False)
        self.status_msg_label.setText("提示推論已取消")
        self.prompt_cancelled.emit()

    # ------------------------------------------------------------------
    # Multi-Object & Prompt Interaction Handlers
    # ------------------------------------------------------------------

    @Slot(int, int, int)
    def _on_prompt_point_clicked(self, px: int, py: int, label: int) -> None:
        self._prompt_points.append((px, py, label))
        self._sync_prompt_ui()

    @Slot(object)
    def _on_prompt_box_drawn(self, rect: CropRect | None) -> None:
        self._prompt_box = rect
        self._sync_prompt_ui()

    @Slot(str)
    def _on_prompt_mode_changed(self, mode: str) -> None:
        if self._syncing_interaction_mode:
            return
        self._syncing_interaction_mode = True
        try:
            self.canvas.set_interaction_mode(mode)
            self.result_canvas.set_interaction_mode(mode)
            if mode in ("prompt_pos", "prompt_neg", "prompt_box"):
                self.brush_panel.set_brush_mode("crop", emit=False)
        finally:
            self._syncing_interaction_mode = False

    @Slot(str)
    def _on_brush_mode_changed(self, mode: str) -> None:
        if self._syncing_interaction_mode:
            return
        self._syncing_interaction_mode = True
        try:
            self.canvas.set_interaction_mode(mode)
            self.result_canvas.set_interaction_mode(mode)
            if mode in ("brush_restore", "brush_erase", "magic_erase"):
                self.object_list_panel.set_prompt_mode("crop")
                self.drawing_panel.set_tool_mode("crop")
                radius = self.brush_panel.brush_radius()
                self.canvas.set_brush_preview_radius(radius)
                self.result_canvas.set_brush_preview_radius(radius)
        finally:
            self._syncing_interaction_mode = False

    @Slot(str)
    def _on_drawing_mode_changed(self, mode: str) -> None:
        if self._syncing_interaction_mode:
            return
        self._syncing_interaction_mode = True
        try:
            self.canvas.set_interaction_mode(mode)
            self.result_canvas.set_interaction_mode(mode)
            if mode.startswith("draw_"):
                self.object_list_panel.set_prompt_mode("crop")
                self.brush_panel.set_brush_mode("crop")
                radius = self.drawing_panel.current_style().radius
                self.canvas.set_brush_preview_radius(radius)
                self.result_canvas.set_brush_preview_radius(radius)
        finally:
            self._syncing_interaction_mode = False

    @staticmethod
    def _union_crop_rect(a: CropRect | None, b: CropRect | None) -> CropRect | None:
        if a is None:
            return b
        if b is None:
            return a
        x0 = min(a.x, b.x)
        y0 = min(a.y, b.y)
        x1 = max(a.x + a.width, b.x + b.width)
        y1 = max(a.y + a.height, b.y + b.height)
        return CropRect(x=x0, y=y0, width=x1 - x0, height=y1 - y0)

    def _current_active_mask(self) -> Mask | None:
        if self._composed_mask is not None:
            return self._composed_mask
        if self._segmentation_result is not None:
            return self._segmentation_result.composite_mask
        return None

    def _current_refinement_key(self) -> RefinementKey | None:
        if self._document is None:
            return None
        selected_ids = tuple(inst.instance_id for inst in self._instances if inst.selected)
        return RefinementKey(
            document_id=self._document.document_id,
            document_version=self._document.version,
            mask_revision=self._mask_revision,
            edge_decontamination=self.segmentation_panel.edge_decontamination(),
            edge_choke_px=self.segmentation_panel.edge_choke_px(),
            alpha_cutoff=self.segmentation_panel.alpha_cutoff(),
            defringe_strength=self.segmentation_panel.defringe_strength(),
            multi_object_mode=self.object_list_panel.multi_object_mode(),
            preserve_original_bg=self.object_list_panel.preserve_original_bg_on_remove(),
            selected_ids=selected_ids,
        )

    def _invalidate_refined_cache(self, *, clear_canvas: bool = True) -> None:
        self._refinement_coordinator.invalidate()
        self._cached_refined_key = None
        self._cached_refined_rgba = None
        self._cached_refined_alpha = None
        if clear_canvas and self.result_canvas._refined_rgba is not None:
            self.result_canvas.set_refined_preview(None)

    def _on_edge_refinement_changed(self) -> None:
        self._refresh_edge_refinement_preview()
        self._schedule_edge_refinement(immediate=False)

    def _refresh_edge_refinement_preview(self) -> None:
        decontam = self.segmentation_panel.edge_decontamination()
        choke = self.segmentation_panel.edge_choke_px()
        cutoff = self.segmentation_panel.alpha_cutoff()
        strength = self.segmentation_panel.defringe_strength()
        self.canvas.set_edge_refinement_preview(decontam, choke, cutoff, strength)
        self.result_canvas.set_edge_refinement_preview(decontam, choke, cutoff, strength)

    def _schedule_edge_refinement(self, *, immediate: bool = False) -> None:
        self._refresh_edge_refinement_preview()
        active_mask = self._current_active_mask()
        if self._document is None or active_mask is None:
            self._invalidate_refined_cache(clear_canvas=True)
            return

        key = self._current_refinement_key()
        assert key is not None
        if not key.is_filter_active():
            self._invalidate_refined_cache(clear_canvas=True)
            return

        if self._cached_refined_key == key and self._cached_refined_rgba is not None:
            if self.result_canvas._refined_rgba is not self._cached_refined_rgba:
                self.result_canvas.set_refined_preview(self._cached_refined_rgba)
            return

        raw_alpha = np.minimum(
            active_mask.data, self._document.original_alpha
        ).astype(np.uint8, copy=True)
        raw_alpha.flags.writeable = False
        req = RefinementRequest(
            key=key,
            source_rgba=self._document.rgba,
            raw_alpha=raw_alpha,
        )
        self._refinement_coordinator.schedule(req, immediate=immediate)

    @Slot(object, object, object)
    def _on_refinement_ready(
        self,
        key: RefinementKey,
        refined_rgba: np.ndarray,
        refined_alpha: np.ndarray,
    ) -> None:
        if self._document is None or self._live_stroke_mask is not None:
            return
        cur_key = self._current_refinement_key()
        if cur_key is None or key != cur_key:
            return
        self._cached_refined_key = key
        self._cached_refined_rgba = refined_rgba
        self._cached_refined_alpha = refined_alpha
        self.result_canvas.set_refined_preview(refined_rgba)

    @Slot(object, object)
    def _on_refinement_failed(self, key: RefinementKey, exc: object) -> None:
        if self._document is None:
            return
        cur_key = self._current_refinement_key()
        if cur_key is None or key != cur_key:
            return
        self._cached_refined_key = None
        self.status_msg_label.setText(f"去白邊精確計算失敗：{exc}（已保留原始編輯資料）")

    def _refresh_drawing_preview(self) -> None:
        if self._document is None:
            self.canvas.set_drawing_overlay(None, True)
            self.result_canvas.set_drawing_overlay(None, True)
            self._canvas_drawing_synced = True
            self._result_canvas_drawing_synced = True
            self.drawing_panel.set_history_state(False, False, False)
            return

        has_content = self._live_draw_layer is not None or self._drawing_layer.has_strokes
        overlay = (
            self._live_draw_layer
            if self._live_draw_layer is not None
            else (self._drawing_layer.get_layer_rgba() if has_content else None)
        )
        visible = self.drawing_panel.is_layer_visible()
        if not self.canvas.isHidden():
            self.canvas.set_drawing_overlay(overlay, visible, has_content=has_content)
            self._canvas_drawing_synced = True
        else:
            self._canvas_drawing_synced = False
        if not self.result_canvas.isHidden():
            self.result_canvas.set_drawing_overlay(overlay, visible, has_content=has_content)
            self._result_canvas_drawing_synced = True
        else:
            self._result_canvas_drawing_synced = False

        self.drawing_panel.set_history_state(
            self._drawing_layer.can_undo,
            self._drawing_layer.can_redo,
            self._drawing_layer.has_strokes,
        )

    @Slot(float)
    def _on_brush_radius_changed(self, radius_px: float) -> None:
        self.canvas.set_brush_preview_radius(radius_px)
        self.result_canvas.set_brush_preview_radius(radius_px)

    @Slot(str)
    def _on_brush_target_changed(self, target_id: str) -> None:
        self._brush_target_id = target_id or COMPOSITE_TARGET_ID
        self._refresh_brush_panel()

    def _ensure_brush_target_in_history(self, target_id: str) -> str:
        if self._document is None:
            return COMPOSITE_TARGET_ID

        if target_id != COMPOSITE_TARGET_ID:
            match = next(
                (inst for inst in self._instances if inst.instance_id == target_id),
                None,
            )
            if match is not None:
                self._edit_history.ensure_target(
                    match.instance_id, match.mask.data, EditTargetType.INSTANCE
                )
                return match.instance_id
            target_id = COMPOSITE_TARGET_ID

        if self._composed_mask is not None:
            init_alpha = self._composed_mask.data
        elif self._segmentation_result is not None:
            init_alpha = self._segmentation_result.composite_mask.data
        else:
            init_alpha = self._document.original_alpha
        self._edit_history.ensure_target(
            COMPOSITE_TARGET_ID, init_alpha, EditTargetType.COMPOSITE
        )
        return COMPOSITE_TARGET_ID

    @Slot(float, float, str)
    def _on_brush_stroke_started(self, ix: float, iy: float, mode_str: str) -> None:
        if self._document is None:
            return
        if mode_str in ("draw_pen", "draw_eraser"):
            style = self.drawing_panel.current_style()
            self.canvas.set_brush_preview_radius(style.radius)
            self.result_canvas.set_brush_preview_radius(style.radius)
            self._live_draw_points = [(ix, iy)]
            base_layer = self._drawing_layer.get_layer_rgba()
            updated, dirty = apply_draw_stroke(
                base_layer,
                [(ix, iy)],
                style,
                eraser=(mode_str == "draw_eraser"),
                in_place=True,
            )
            self._live_draw_layer = updated
            self._live_draw_dirty_rect = dirty
            if self.drawing_panel.is_layer_visible():
                if not self.canvas.isHidden():
                    self.canvas.update_live_drawing_roi(updated, dirty)
                else:
                    self._canvas_drawing_synced = False
                if not self.result_canvas.isHidden():
                    self.result_canvas.update_live_drawing_roi(updated, dirty)
                else:
                    self._result_canvas_drawing_synced = False
            return

        # Invalidate any in-flight refinement worker so stale results cannot overwrite this stroke.
        self._refinement_coordinator.invalidate()

        target_id = self._ensure_brush_target_in_history(self._brush_target_id)
        self._brush_target_id = target_id
        base_alpha = self._edit_history.get_mask(target_id)
        self._live_stroke_before = base_alpha
        brush_mode = (
            BrushMode.RESTORE if mode_str == "brush_restore" else BrushMode.ERASE
        )
        self._live_stroke_mode = brush_mode

        if target_id != COMPOSITE_TARGET_ID and self._instances:
            selected_ids = tuple(inst.instance_id for inst in self._instances if inst.selected)
            self._live_roi_cache = build_multi_object_roi_cache(
                document=self._document,
                instances=self._instances,
                target_id=target_id,
                mode=self.object_list_panel.multi_object_mode(),
                selected_ids=selected_ids,
                preserve_original_bg=self.object_list_panel.preserve_original_bg_on_remove(),
            )
            if self._composed_mask is not None:
                self._live_composed_alpha = self._composed_mask.data.copy()
            else:
                self._live_composed_alpha = self._instance_service.compose_mask(
                    document=self._document,
                    instances=self._instances,
                    mode=self._live_roi_cache.mode,
                    selected_ids=selected_ids,
                    preserve_original_bg=self._live_roi_cache.preserve_original_bg,
                ).data.copy()
        else:
            self._live_roi_cache = None
            self._live_composed_alpha = None

        updated, dirty = apply_brush_dab(
            base_alpha,
            self._document.original_alpha,
            ix,
            iy,
            mode=brush_mode,
            radius=self.brush_panel.brush_radius(),
            hardness=self.brush_panel.brush_hardness(),
            strength=self.brush_panel.brush_strength(),
        )
        self._live_stroke_mask = updated
        self._live_stroke_dirty_rect = dirty
        self._apply_live_target_mask_preview(target_id, updated, dirty_rect=dirty)

    @Slot(float, float, float, float, str)
    def _on_brush_stroke_moved(
        self, prev_ix: float, prev_iy: float, ix: float, iy: float, mode_str: str
    ) -> None:
        if self._document is None:
            return
        if mode_str in ("draw_pen", "draw_eraser"):
            if self._live_draw_layer is None:
                return
            style = self.drawing_panel.current_style()
            self._live_draw_points.append((ix, iy))
            updated, dirty = apply_draw_stroke(
                self._live_draw_layer,
                [(prev_ix, prev_iy), (ix, iy)],
                style,
                eraser=(mode_str == "draw_eraser"),
                in_place=True,
            )
            self._live_draw_layer = updated
            self._live_draw_dirty_rect = self._union_crop_rect(
                self._live_draw_dirty_rect, dirty
            )
            if self.drawing_panel.is_layer_visible():
                if not self.canvas.isHidden():
                    self.canvas.update_live_drawing_roi(updated, dirty)
                else:
                    self._canvas_drawing_synced = False
                if not self.result_canvas.isHidden():
                    self.result_canvas.update_live_drawing_roi(updated, dirty)
                else:
                    self._result_canvas_drawing_synced = False
            return
        if self._live_stroke_mask is None:
            return
        brush_mode = self._live_stroke_mode or (
            BrushMode.RESTORE if mode_str == "brush_restore" else BrushMode.ERASE
        )
        stroke = BrushStroke(
            mode=brush_mode,
            points=((prev_ix, prev_iy), (ix, iy)),
            radius=self.brush_panel.brush_radius(),
            hardness=self.brush_panel.brush_hardness(),
            strength=self.brush_panel.brush_strength(),
        )
        updated, dirty = apply_brush_stroke(
            self._live_stroke_mask,
            self._document.original_alpha,
            stroke,
            in_place=True,
        )
        self._live_stroke_mask = updated
        self._live_stroke_dirty_rect = self._union_crop_rect(
            self._live_stroke_dirty_rect, dirty
        )
        self._apply_live_target_mask_preview(
            self._brush_target_id, updated, dirty_rect=dirty
        )

    @Slot(object, str)
    def _on_brush_stroke_finished(self, points: object, mode_str: str) -> None:
        if self._document is None:
            return
        if mode_str in ("draw_pen", "draw_eraser"):
            live_layer = self._live_draw_layer
            dirty_rect = self._live_draw_dirty_rect
            pts = (
                tuple(points)
                if isinstance(points, (list, tuple)) and points
                else tuple(self._live_draw_points)
            )
            self._live_draw_layer = None
            self._live_draw_dirty_rect = None
            self._live_draw_points.clear()

            label = "繪畫橡皮擦" if mode_str == "draw_eraser" else "自由畫筆"
            if live_layer is not None and dirty_rect is not None:
                cmd = self._drawing_layer.commit_layer_rgba(
                    live_layer, dirty_rect, label=label
                )
            elif pts:
                style = self.drawing_panel.current_style()
                cmd = self._drawing_layer.apply_stroke(
                    pts, style, eraser=(mode_str == "draw_eraser")
                )
                self._refresh_drawing_preview()
            else:
                cmd = None

            if cmd is not None:
                self._last_edit_domain = "drawing"
                if self.canvas.isHidden():
                    self._canvas_drawing_synced = False
                if self.result_canvas.isHidden():
                    self._result_canvas_drawing_synced = False
            self.drawing_panel.set_history_state(
                self._drawing_layer.can_undo,
                self._drawing_layer.can_redo,
                self._drawing_layer.has_strokes,
            )
            return

        del points
        if self._live_stroke_mask is None:
            return
        target_id = self._brush_target_id
        final_mask = self._live_stroke_mask
        stroke_dirty = self._live_stroke_dirty_rect
        live_comp = self._live_composed_alpha
        brush_mode = self._live_stroke_mode or (
            BrushMode.RESTORE if mode_str == "brush_restore" else BrushMode.ERASE
        )
        label = "恢復筆刷" if brush_mode == BrushMode.RESTORE else "擦除筆刷"

        self._live_stroke_mask = None
        self._live_stroke_before = None
        self._live_stroke_mode = None
        self._live_stroke_dirty_rect = None
        self._live_roi_cache = None
        self._live_composed_alpha = None

        cmd = self._edit_history.record_mask_change(
            target_id, final_mask, label=label, dirty_rect=stroke_dirty
        )
        if cmd is not None:
            self._last_edit_domain = "mask"
            self._bump_mask_revision()
            self._cached_refined_key = None

            if target_id != COMPOSITE_TARGET_ID and self._instances:
                prev_inst = next(
                    (i for i in self._instances if i.instance_id == target_id), None
                )
                new_bbox = compute_bbox_from_alpha(final_mask)
                erased_empty = new_bbox is None
                bbox_changed = prev_inst is None or (
                    new_bbox is not None and new_bbox != prev_inst.bbox
                )
                updated_instances = tuple(
                    dataclasses.replace(
                        inst,
                        mask=Mask(data=final_mask, source=inst.source_model),
                        bbox=new_bbox if new_bbox is not None else inst.bbox,
                    )
                    if inst.instance_id == target_id
                    else inst
                    for inst in self._instances
                )
                self._instances = detect_instance_overlaps(updated_instances)
                if live_comp is not None:
                    self._composed_mask = Mask(data=live_comp, source="manual_edit")
                if erased_empty or bbox_changed:
                    visible = self._instance_service.filter_and_sort(
                        self._instances,
                        min_area_px=self._filter_min_area,
                        sort_by=self._sort_by,
                    )
                    self.object_list_panel.set_instances(
                        self._document, visible, active_id=self._active_instance_id
                    )
                    self.canvas.set_highlight_instances(
                        visible, active_id=self._active_instance_id
                    )
                    self.result_canvas.set_highlight_instances(
                        visible, active_id=self._active_instance_id
                    )
                if erased_empty:
                    self.status_msg_label.setText(f"提示：物件 {target_id} 遮罩已被完全擦除")
                if self.object_list_panel.multi_object_mode() == MultiObjectOutputMode.REMOVE_SELECTED:
                    selected_set = {inst.instance_id for inst in self._instances if inst.selected}
                    rem_insts = [i for i in self._instances if i.instance_id in selected_set]
                    ret_insts = [i for i in self._instances if i.instance_id not in selected_set]
                    overlap_px = 0
                    if rem_insts and ret_insts:
                        rx0 = max(min(i.bbox.x for i in rem_insts), min(i.bbox.x for i in ret_insts))
                        ry0 = max(min(i.bbox.y for i in rem_insts), min(i.bbox.y for i in ret_insts))
                        rx1 = min(
                            max(i.bbox.x + i.bbox.width for i in rem_insts),
                            max(i.bbox.x + i.bbox.width for i in ret_insts),
                        )
                        ry1 = min(
                            max(i.bbox.y + i.bbox.height for i in rem_insts),
                            max(i.bbox.y + i.bbox.height for i in ret_insts),
                        )
                        if rx1 > rx0 and ry1 > ry0:
                            rem_roi = np.zeros((ry1 - ry0, rx1 - rx0), dtype=bool)
                            ret_roi = np.zeros((ry1 - ry0, rx1 - rx0), dtype=bool)
                            for inst in rem_insts:
                                rem_roi |= inst.mask.data[ry0:ry1, rx0:rx1] > 0
                            for inst in ret_insts:
                                ret_roi |= inst.mask.data[ry0:ry1, rx0:rx1] > 0
                            overlap_px = int(np.count_nonzero(rem_roi & ret_roi))
                    if overlap_px > 0:
                        msg = (
                            f"Protected {overlap_px} overlapping pixel(s) belonging to retained "
                            "objects during REMOVE_SELECTED composition."
                        )
                        self.status_msg_label.setText(f"⚠ 重疊保護提示：{msg}")
                        self.segmentation_panel.review_banner.setStyleSheet(
                            "background-color: #fff3e0; border: 1.5px solid #ef6c00; "
                            "color: #e65100; padding: 6px; border-radius: 4px; font-weight: bold;"
                        )
                        self.segmentation_panel.review_banner.setText(f"⚠ {msg}")
                        self.segmentation_panel.review_banner.setVisible(True)
            else:
                self._composed_mask = Mask(data=final_mask, source="manual_edit")

            self._refresh_brush_panel()
            self._schedule_edge_refinement(immediate=False)
        else:
            self._refresh_brush_panel()

    @Slot(str)
    def _on_brush_stroke_cancelled(self, mode_str: str) -> None:
        if self._document is None:
            return
        if mode_str in ("draw_pen", "draw_eraser"):
            if self._live_draw_layer is not None:
                self._live_draw_layer = None
                self._live_draw_dirty_rect = None
                self._live_draw_points.clear()
                self._refresh_drawing_preview()
            return
        if self._live_stroke_mask is not None:
            self._live_stroke_mask = None
            self._live_stroke_before = None
            self._live_stroke_mode = None
            self._live_roi_cache = None
            self._live_composed_alpha = None
            self._sync_state_from_edit_history(self._brush_target_id)

    @Slot(int, int)
    def _on_magic_erase_clicked(self, px: int, py: int) -> None:
        if self._document is None:
            return
        target_id = self._ensure_brush_target_in_history(self._brush_target_id)
        self._brush_target_id = target_id
        cur_alpha = self._edit_history.get_mask(target_id)
        updated, dirty = apply_magic_erase(
            self._document.rgba,
            cur_alpha,
            px,
            py,
            tolerance_de=self.brush_panel.magic_tolerance(),
        )
        if dirty is None:
            self.status_msg_label.setText("魔術橡皮擦：點擊位置已透明或無可清除區域")
            return
        self._last_edit_domain = "mask"
        self._bump_mask_revision()
        self._edit_history.record_mask_change(target_id, updated, label="魔術橡皮擦")
        self._sync_state_from_edit_history(target_id)
        self.status_msg_label.setText(f"魔術橡皮擦已清除封閉區域 ({px}, {py})")

    def _build_current_composite_rgba(self) -> np.ndarray:
        assert self._document is not None
        cur_key = self._current_refinement_key()
        if (
            cur_key is not None
            and cur_key == self._cached_refined_key
            and self._cached_refined_rgba is not None
        ):
            refined = self._cached_refined_rgba
        else:
            active_mask = self._current_active_mask()
            base_alpha = (
                active_mask.data
                if active_mask is not None
                else self._document.original_alpha
            )
            clamped = np.minimum(base_alpha, self._document.original_alpha).astype(
                np.uint8, copy=False
            )
            refined, _ = apply_edge_refinement(
                self._document.rgba,
                clamped,
                edge_decontamination=self.segmentation_panel.edge_decontamination(),
                edge_choke_px=self.segmentation_panel.edge_choke_px(),
                alpha_cutoff=self.segmentation_panel.alpha_cutoff(),
                defringe_strength=self.segmentation_panel.defringe_strength(),
            )
        return composite_rgba_over(refined, self._drawing_layer.get_layer_rgba())

    @Slot(int, int)
    def _on_draw_bucket_clicked(self, px: int, py: int) -> None:
        if self._document is None:
            return
        style = self.drawing_panel.current_style()
        ref_rgba = self._build_current_composite_rgba()
        cmd = self._drawing_layer.apply_bucket(px, py, style, reference_rgba=ref_rgba)
        if cmd is not None:
            self._last_edit_domain = "drawing"
            self._refresh_drawing_preview()
            self.status_msg_label.setText(f"顏料桶已填滿 ({px}, {py})")

    @Slot(int, int)
    def _on_draw_text_clicked(self, px: int, py: int) -> None:
        if self._document is None:
            return
        text, ok = QInputDialog.getText(self, "文字工具", "請輸入要繪製的文字：")
        if not ok or not text.strip():
            return
        style = self.drawing_panel.current_style()
        cmd = self._drawing_layer.apply_text(px, py, text, style)
        if cmd is not None:
            self._last_edit_domain = "drawing"
            self._refresh_drawing_preview()
            self.status_msg_label.setText("已繪製文字")

    @Slot(float, float, float, float, str)
    def _on_draw_shape_finished(
        self, sx: float, sy: float, ex: float, ey: float, mode_str: str
    ) -> None:
        if self._document is None:
            return
        tool_map = {
            "draw_line": DrawingTool.LINE,
            "draw_rectangle": DrawingTool.RECTANGLE,
            "draw_ellipse": DrawingTool.ELLIPSE,
        }
        tool = tool_map.get(mode_str)
        if tool is None:
            return
        style = self.drawing_panel.current_style()
        cmd = self._drawing_layer.apply_shape((sx, sy), (ex, ey), tool, style)
        if cmd is not None:
            self._last_edit_domain = "drawing"
            self._refresh_drawing_preview()
            self.status_msg_label.setText(f"已繪製{tool.value}")

    def _apply_live_target_mask_preview(
        self,
        target_id: str,
        live_alpha: np.ndarray,
        dirty_rect: CropRect | None = None,
    ) -> None:
        if self._document is None:
            return
        vm = self.segmentation_panel.view_mode()
        if target_id == COMPOSITE_TARGET_ID or not self._instances:
            preview_mask = Mask(data=live_alpha, source="manual_edit_preview")
            self._composed_mask = preview_mask
            if vm in ("side_by_side", "result_only"):
                self.result_canvas.update_live_mask_roi(preview_mask, dirty_rect)
                return
            if vm == "overlay":
                self.canvas.update_live_overlay_roi(live_alpha, dirty_rect)
                return
        elif self._live_roi_cache is not None and self._live_composed_alpha is not None:
            if dirty_rect is None or not self._live_roi_cache.target_affects_preview:
                return
            roi_alpha = compose_roi_alpha_from_cache(
                self._live_roi_cache,
                live_alpha,
                self._document.original_alpha,
                dirty_rect,
            )
            if roi_alpha is None:
                return
            x0, y0, x1, y1 = dirty_rect.as_box()
            self._live_composed_alpha[y0:y1, x0:x1] = roi_alpha
            preview_mask = Mask(data=self._live_composed_alpha, source="manual_edit_preview")
            self._composed_mask = preview_mask
            if vm in ("side_by_side", "result_only"):
                self.result_canvas.update_live_mask_roi(preview_mask, dirty_rect)
                return
            if vm == "overlay":
                self.canvas.update_live_overlay_roi(self._live_composed_alpha, dirty_rect)
                return
        else:
            temp_instances = tuple(
                dataclasses.replace(
                    inst,
                    mask=Mask(data=live_alpha, source=inst.source_model),
                )
                if inst.instance_id == target_id
                else inst
                for inst in self._instances
            )
            selected_ids = tuple(
                inst.instance_id for inst in temp_instances if inst.selected
            )
            preview_mask = self._instance_service.compose_mask(
                document=self._document,
                instances=temp_instances,
                mode=self.object_list_panel.multi_object_mode(),
                selected_ids=selected_ids,
                preserve_original_bg=self.object_list_panel.preserve_original_bg_on_remove(),
            )
            self._composed_mask = preview_mask

        self._apply_view_mode(vm, force=True)

    def _sync_state_from_edit_history(self, target_id: str) -> None:
        if self._document is None:
            return

        if target_id != COMPOSITE_TARGET_ID and self._instances:
            new_alpha = self._edit_history.get_mask(target_id)
            new_bbox = compute_bbox_from_alpha(new_alpha)
            erased_empty = new_bbox is None
            updated_instances = tuple(
                dataclasses.replace(
                    inst,
                    mask=Mask(data=new_alpha, source=inst.source_model),
                    bbox=new_bbox if new_bbox is not None else inst.bbox,
                )
                if inst.instance_id == target_id
                else inst
                for inst in self._instances
            )
            self._instances = detect_instance_overlaps(updated_instances)
            self._refresh_instances_and_preview()
            if erased_empty:
                self.status_msg_label.setText(f"提示：物件 {target_id} 遮罩已被完全擦除")
            return

        if self._edit_history.has_target(
            COMPOSITE_TARGET_ID
        ) and self._edit_history.has_manual_edits(COMPOSITE_TARGET_ID):
            self._composed_mask = Mask(
                data=self._edit_history.get_mask(COMPOSITE_TARGET_ID),
                source="manual_edit",
            )
            self._apply_view_mode(self.segmentation_panel.view_mode(), force=True)
            self._refresh_brush_panel()
            self._schedule_edge_refinement(immediate=False)
        elif self._instances:
            self._refresh_instances_and_preview()
        else:
            self._composed_mask = None
            self._apply_view_mode(self.segmentation_panel.view_mode(), force=True)
            self._refresh_brush_panel()
            self._schedule_edge_refinement(immediate=False)

    def _refresh_brush_panel(self) -> None:
        if (
            self._brush_target_id != COMPOSITE_TARGET_ID
            and not any(
                inst.instance_id == self._brush_target_id for inst in self._instances
            )
        ):
            self._brush_target_id = COMPOSITE_TARGET_ID

        self.brush_panel.set_targets(self._instances, self._brush_target_id)
        can_undo = self._edit_history.can_undo()
        can_redo = self._edit_history.can_redo()
        undo_count = self._edit_history.undo_count()

        has_target_edits = (
            self._edit_history.has_manual_edits(self._brush_target_id)
            if self._edit_history.has_target(self._brush_target_id)
            else False
        )
        has_any_edits = self._edit_history.has_manual_edits()
        target_label = self.brush_panel.target_combo.currentText() or "綜合遮罩"

        self.brush_panel.set_history_state(
            can_undo=can_undo,
            can_redo=can_redo,
            undo_count=undo_count,
            has_edits=has_target_edits or has_any_edits,
            target_label=target_label,
        )
        self.undo_action.setEnabled(can_undo)
        self.redo_action.setEnabled(can_redo)

    def _sync_prompt_ui(self) -> None:
        self.canvas.set_prompt_markers(self._prompt_points, self._prompt_box)
        self.result_canvas.set_prompt_markers(self._prompt_points, self._prompt_box)
        self.object_list_panel.set_prompt_summary(self._prompt_points, self._prompt_box)

    @Slot(str)
    def _on_active_instance_changed(self, instance_id: str) -> None:
        self._active_instance_id = instance_id
        visible = self._instance_service.filter_and_sort(
            self._instances,
            min_area_px=self._filter_min_area,
            sort_by=self._sort_by,
        )
        self.canvas.set_highlight_instances(visible, active_id=self._active_instance_id)
        self.result_canvas.set_highlight_instances(
            visible, active_id=self._active_instance_id
        )

    @Slot(tuple)
    def _on_selection_changed(self, selected_visible_ids: tuple[str, ...]) -> None:
        visible = self._instance_service.filter_and_sort(
            self._instances,
            min_area_px=self._filter_min_area,
            sort_by=self._sort_by,
        )
        visible_ids = {inst.instance_id for inst in visible}
        selected_visible_set = set(selected_visible_ids)
        final_selected = [
            inst.instance_id
            for inst in self._instances
            if (
                inst.instance_id in selected_visible_set
                if inst.instance_id in visible_ids
                else inst.selected
            )
        ]
        self._instances = self._instance_service.set_selection(
            self._instances, final_selected
        )
        self._bump_mask_revision()
        self._refresh_instances_and_preview()

    @Slot(int, str)
    def _on_filter_sort_changed(self, min_area: int, sort_by: str) -> None:
        self._filter_min_area = max(0, int(min_area))
        self._sort_by = sort_by
        self._refresh_instances_and_preview()

    @Slot()
    def _on_select_all(self) -> None:
        self._instances = self._instance_service.select_all(self._instances)
        self._bump_mask_revision()
        self._refresh_instances_and_preview()

    @Slot()
    def _on_deselect_all(self) -> None:
        self._instances = self._instance_service.deselect_all(self._instances)
        self._bump_mask_revision()
        self._refresh_instances_and_preview()

    @Slot(str, str)
    def _on_rename_instance(self, instance_id: str, new_name: str) -> None:
        try:
            self._instances = self._instance_service.rename_instance(
                self._instances, instance_id, new_name
            )
        except BgToolError as exc:
            self.status_msg_label.setText(f"重新命名失敗：{exc}")
            return
        self._refresh_instances_and_preview()

    @Slot()
    def _on_merge_instances(self) -> None:
        if self._document is None:
            return
        selected_ids = tuple(inst.instance_id for inst in self._instances if inst.selected)
        try:
            self._instances = self._instance_service.merge_instances(
                self._document, self._instances, selected_ids
            )
        except BgToolError as exc:
            self.status_msg_label.setText(f"合併失敗：{exc}")
            return
        self._active_instance_id = (
            self._instances[0].instance_id if self._instances else None
        )
        self._bump_mask_revision()
        self._refresh_instances_and_preview()

    @Slot()
    def _on_split_instance(self) -> None:
        if self._document is None:
            return
        target_id = self._active_instance_id
        if target_id is None:
            target_id = next(
                (inst.instance_id for inst in self._instances if inst.selected), None
            )
        if target_id is None:
            self.status_msg_label.setText("請先選擇要拆分的物件")
            return
        try:
            self._instances = self._instance_service.split_instance(
                self._document, self._instances, target_id
            )
        except BgToolError as exc:
            self.status_msg_label.setText(f"拆分失敗：{exc}")
            return
        if self._instances and not any(
            inst.instance_id == self._active_instance_id for inst in self._instances
        ):
            self._active_instance_id = self._instances[0].instance_id
        self._bump_mask_revision()
        self._refresh_instances_and_preview()

    @Slot()
    def _on_delete_instances(self) -> None:
        selected_ids = tuple(inst.instance_id for inst in self._instances if inst.selected)
        if not selected_ids:
            return
        self._instances = self._instance_service.delete_instances(
            self._instances, selected_ids
        )
        if not any(
            inst.instance_id == self._active_instance_id for inst in self._instances
        ):
            self._active_instance_id = (
                self._instances[0].instance_id if self._instances else None
            )
        self._bump_mask_revision()
        self._refresh_instances_and_preview()

    @Slot()
    def _on_output_options_changed(self) -> None:
        self._bump_mask_revision()
        self._refresh_instances_and_preview()

    def _refresh_instances_and_preview(self) -> None:
        visible = self._instance_service.filter_and_sort(
            self._instances,
            min_area_px=self._filter_min_area,
            sort_by=self._sort_by,
        )
        if self._active_instance_id is not None and not any(
            inst.instance_id == self._active_instance_id for inst in visible
        ):
            self._active_instance_id = visible[0].instance_id if visible else None

        self.object_list_panel.set_instances(
            self._document, visible, active_id=self._active_instance_id
        )
        self.canvas.set_highlight_instances(visible, active_id=self._active_instance_id)
        self.result_canvas.set_highlight_instances(
            visible, active_id=self._active_instance_id
        )

        overlap_warnings: tuple[DiagnosticWarning, ...] = ()
        has_manual_composite = (
            self._edit_history.has_target(COMPOSITE_TARGET_ID)
            and self._edit_history.has_manual_edits(COMPOSITE_TARGET_ID)
        )
        if has_manual_composite:
            self._composed_mask = Mask(
                data=self._edit_history.get_mask(COMPOSITE_TARGET_ID),
                source="manual_edit",
            )
        elif self._document is not None and self._instances:
            selected_ids = tuple(
                inst.instance_id for inst in self._instances if inst.selected
            )
            composed, overlap_warnings = (
                self._instance_service.compose_mask_with_warnings(
                    document=self._document,
                    instances=self._instances,
                    mode=self.object_list_panel.multi_object_mode(),
                    selected_ids=selected_ids,
                    preserve_original_bg=self.object_list_panel.preserve_original_bg_on_remove(),
                )
            )
            self._composed_mask = composed
        else:
            self._composed_mask = None

        self._apply_view_mode(self.segmentation_panel.view_mode(), force=True)
        self._refresh_brush_panel()
        self._schedule_edge_refinement(immediate=False)

        if overlap_warnings:
            msgs = "; ".join(w.message for w in overlap_warnings)
            self.status_msg_label.setText(f"⚠ 重疊保護提示：{msgs}")
            self.segmentation_panel.review_banner.setStyleSheet(
                "background-color: #fff3e0; border: 1.5px solid #ef6c00; "
                "color: #e65100; padding: 6px; border-radius: 4px; font-weight: bold;"
            )
            self.segmentation_panel.review_banner.setText(f"⚠ {msgs}")
            self.segmentation_panel.review_banner.setVisible(True)
        elif self._segmentation_result is not None:
            self.segmentation_panel.set_result(self._segmentation_result)
        else:
            self.segmentation_panel.review_banner.clear()
            self.segmentation_panel.review_banner.setVisible(False)

    @Slot(str)
    def _apply_view_mode(self, view_mode: str, *, force: bool = False) -> None:
        result = self._segmentation_result
        mask = (
            self._composed_mask
            if self._composed_mask is not None
            else (result.composite_mask if result is not None else None)
        )

        # Ensure stale refined preview from an earlier revision is not carried forward.
        cur_key = self._current_refinement_key()
        if (
            cur_key is None
            or not cur_key.is_filter_active()
            or self._cached_refined_key != cur_key
        ):
            self.result_canvas._refined_rgba = None
        elif self._cached_refined_rgba is not None:
            self.result_canvas._refined_rgba = self._cached_refined_rgba

        if view_mode == "side_by_side":
            self.canvas.setVisible(True)
            self.result_canvas.setVisible(True)
            if force or self.canvas._result_mask is not None:
                if self.canvas._result_mask is not None:
                    self.canvas.set_result_mask(None)
            if self.canvas._overlay_image is not None:
                self.canvas.set_overlay_mask(None)
            if force or self.result_canvas._result_mask is not mask:
                self.result_canvas.set_result_mask(mask)
            if self.result_canvas._overlay_image is not None:
                self.result_canvas.set_overlay_mask(None)
        elif view_mode == "result_only":
            self.canvas.setVisible(False)
            self.result_canvas.setVisible(True)
            if force or self.result_canvas._result_mask is not mask:
                self.result_canvas.set_result_mask(mask)
            if self.result_canvas._overlay_image is not None:
                self.result_canvas.set_overlay_mask(None)
        elif view_mode == "overlay":
            self.canvas.setVisible(True)
            self.result_canvas.setVisible(False)
            if self.canvas._result_mask is not None:
                self.canvas.set_result_mask(None)
            overlay_arr = (mask.data > 0).astype(np.uint8) if mask is not None else None
            self.canvas.set_overlay_mask(overlay_arr, color=(230, 50, 180, 120))
        elif view_mode == "disagreement":
            self.canvas.setVisible(True)
            self.result_canvas.setVisible(False)
            if self.canvas._result_mask is not None:
                self.canvas.set_result_mask(None)
            disagree = None
            if result is not None:
                disagree = result.debug_masks.get("disagreement")
                if disagree is None:
                    disagree = result.debug_masks.get("model_disagreement")
            self.canvas.set_overlay_mask(disagree, color=(255, 140, 0, 160))

        # Lazily sync independent drawing QImage on newly visible canvases.
        if self._document is not None and (
            (not self.canvas.isHidden() and not self._canvas_drawing_synced)
            or (not self.result_canvas.isHidden() and not self._result_canvas_drawing_synced)
        ):
            self._refresh_drawing_preview()

    @Slot(int)
    def _on_bg_combo_changed(self, index: int) -> None:
        bg = self._coerce_preview_bg(self.bg_combo.itemData(index))
        if bg is not None:
            self.canvas.set_preview_background(bg)
            self.result_canvas.set_preview_background(bg)

    @Slot(int)
    def _on_bg_combo_activated(self, index: int) -> None:
        bg = self._coerce_preview_bg(self.bg_combo.itemData(index))
        if bg == PreviewBackground.CUSTOM:
            color = QColorDialog.getColor(
                self.canvas.custom_background_color(), self, "選擇預覽背景顏色"
            )
            if color.isValid():
                self.canvas.set_preview_background(PreviewBackground.CUSTOM, color)
                self.result_canvas.set_preview_background(
                    PreviewBackground.CUSTOM, color
                )

    @staticmethod
    def _coerce_preview_bg(value: object) -> PreviewBackground | None:
        if isinstance(value, PreviewBackground):
            return value
        if isinstance(value, str):
            try:
                return PreviewBackground(value)
            except ValueError:
                return None
        return None

    @Slot(int, int, int, int, int, int)
    def _on_pixel_hovered(
        self, x: int, y: int, r: int, g: int, b: int, a: int
    ) -> None:
        self.status_coord_label.setText(f"X: {x}, Y: {y}")
        self.status_rgba_label.setText(f"RGBA({r}, {g}, {b}, {a})")

    @Slot()
    def _on_hover_left(self) -> None:
        self.status_coord_label.setText("X: -, Y: -")
        self.status_rgba_label.setText("RGBA(-, -, -, -)")

    @Slot(object)
    def _on_left_canvas_crop_changed(self, rect: CropRect | None) -> None:
        self.result_canvas.set_crop_rect(rect)
        self.crop_panel.set_crop_rect(rect)

    @Slot(object)
    def _on_right_canvas_crop_changed(self, rect: CropRect | None) -> None:
        self.canvas.set_crop_rect(rect)
        self.crop_panel.set_crop_rect(rect)

    @Slot(object)
    def _on_crop_panel_changed(self, rect: CropRect | None) -> None:
        self.canvas.set_crop_rect(rect)
        self.canvas.set_crop_enabled(rect is not None)
        self.result_canvas.set_crop_rect(rect)
        self.result_canvas.set_crop_enabled(rect is not None)

    def _sync_canvas_viewport(self, source: ImageCanvas, target: ImageCanvas) -> None:
        if self._syncing_viewports:
            return
        self._syncing_viewports = True
        try:
            target.sync_viewport_from(source)
        finally:
            self._syncing_viewports = False

    def _active_canvas(self) -> ImageCanvas:
        if not self.canvas.isVisible() and self.result_canvas.isVisible():
            return self.result_canvas
        return self.canvas

    def _zoom_to_fit_active(self) -> None:
        self._active_canvas().zoom_to_fit()

    def _zoom_to_100_active(self) -> None:
        self._active_canvas().zoom_to_100()

    def _zoom_in_active(self) -> None:
        self._active_canvas().zoom_in()

    def _zoom_out_active(self) -> None:
        self._active_canvas().zoom_out()

    def _update_info_panel(self, doc: ImageDocument) -> None:
        self.size_info_label.setText(f"{doc.width} × {doc.height} px")
        self.mode_info_label.setText(doc.color_mode)
        self.exif_info_label.setText("是" if doc.exif_normalized else "否")
        self.sha_info_label.setText(doc.source_sha256[:12])
        if doc.warnings:
            self.warnings_info_label.setText(
                "\n".join(f"[{w.level.value}] {w.message}" for w in doc.warnings)
            )
        else:
            self.warnings_info_label.setText("無")

    def _cleanup_worker(self, pair: tuple[QThread, QObject]) -> None:
        if pair in self._active_workers:
            self._active_workers.remove(pair)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._refinement_coordinator.shutdown()
        if self._active_seg_token is not None:
            self._active_seg_token.cancel()
        if self._active_prompt_token is not None:
            self._active_prompt_token.cancel()
        if self._active_batch_token is not None:
            self._active_batch_token.cancel()
        if self._active_p2_token is not None:
            self._active_p2_token.cancel()
        for thread, _worker in list(self._active_workers):
            thread.quit()
            thread.wait(3000)
        super().closeEvent(event)
