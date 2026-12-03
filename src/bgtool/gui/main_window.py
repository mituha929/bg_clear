"""Main PySide6 application window for bgtool M1."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtGui import QAction, QCloseEvent, QColor
from PySide6.QtWidgets import (
    QColorDialog,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QLabel,
    QMainWindow,
    QMessageBox,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from bgtool.core.contracts import (
    BgToolError,
    CropRect,
    ExportService,
    ImageDocument,
    ImageIOService,
    OutputConfig,
    UnsupportedFormatError,
    UnsupportedFormatPolicy,
)
from bgtool.gui.crop_panel import CropPanel
from bgtool.gui.image_canvas import ImageCanvas, PreviewBackground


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


class MainWindow(QMainWindow):
    """Primary desktop window integrating ImageCanvas, CropPanel, and safe I/O."""

    document_loaded = Signal(object)
    load_failed = Signal(object)

    def __init__(
        self,
        loader: ImageIOService | None = None,
        exporter: ExportService | None = None,
        parent: QWidget | None = None,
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
        self._document: ImageDocument | None = None
        self._document_version: int = 0
        self._load_request_id: int = 0
        self._active_workers: list[tuple[QThread, _LoadWorker]] = []

        self.setWindowTitle("bgtool — 智慧圖片去背與精確裁切工具")
        self.resize(1200, 800)

        self._build_canvas()
        self._build_toolbar()
        self._build_right_dock()
        self._build_status_bar()
        self._connect_signals()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_canvas(self) -> None:
        self.canvas = ImageCanvas(self)
        self.setCentralWidget(self.canvas)

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("主工具列", self)
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        self.open_action = QAction("開啟圖片", self)
        self.fit_action = QAction("適合視窗", self)
        self.actual_size_action = QAction("100%", self)
        self.zoom_in_action = QAction("放大", self)
        self.zoom_out_action = QAction("縮小", self)
        self.export_action = QAction("匯出 PNG", self)
        self.export_action.setEnabled(False)

        toolbar.addAction(self.open_action)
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
        toolbar.addAction(self.export_action)

    def _build_right_dock(self) -> None:
        self.right_dock = QDockWidget("裁切與圖片資訊", self)
        self.right_dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )
        self.right_dock.setAllowedAreas(
            Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea
        )

        container = QWidget(self.right_dock)
        layout = QVBoxLayout(container)

        self.crop_panel = CropPanel(container)
        layout.addWidget(self.crop_panel)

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
        self.fit_action.triggered.connect(self.canvas.zoom_to_fit)
        self.actual_size_action.triggered.connect(self.canvas.zoom_to_100)
        self.zoom_in_action.triggered.connect(lambda: self.canvas.zoom_in())
        self.zoom_out_action.triggered.connect(lambda: self.canvas.zoom_out())
        self.export_action.triggered.connect(lambda: self.export_image())

        self.bg_combo.currentIndexChanged.connect(self._on_bg_combo_changed)
        self.bg_combo.activated.connect(self._on_bg_combo_activated)

        self.canvas.pixel_hovered.connect(self._on_pixel_hovered)
        self.canvas.hover_left.connect(self._on_hover_left)
        self.canvas.crop_rect_changed.connect(self.crop_panel.set_crop_rect)

        self.crop_panel.crop_rect_changed.connect(self._on_crop_panel_changed)
        self.crop_panel.export_requested.connect(lambda: self.export_image())

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def document(self) -> ImageDocument | None:
        """Return the currently loaded ImageDocument."""
        return self._document

    def document_version(self) -> int:
        """Return the active document version counter."""
        return self._document_version

    def set_preview_background(
        self, background: PreviewBackground, custom_color: QColor | None = None
    ) -> None:
        """Switch preview background mode programmatically and update combo box."""
        self.canvas.set_preview_background(background, custom_color)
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

    def export_image(self, output_dir: Path | None = None) -> tuple[Path, ...] | None:
        """Validate crop state and export via ExportService (never from display QImage)."""
        if self._document is None:
            self.status_msg_label.setText("匯出失敗：尚未載入圖片")
            return None

        if not self.crop_panel.is_valid():
            err = self.crop_panel.validation_error() or "裁切參數無效"
            self.status_msg_label.setText(f"匯出已阻擋：{err}")
            return None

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
        config = OutputConfig(output_dir=target_dir, crop_rect=crop_rect)

        try:
            output_paths, _manifest_path = self._exporter.export(
                self._document, None, config
            )
        except BgToolError as exc:
            QMessageBox.warning(self, "匯出失敗", str(exc))
            self.status_msg_label.setText(f"匯出失敗：{exc}")
            return None
        except Exception as exc:
            QMessageBox.warning(self, "匯出失敗", f"發生未預期錯誤：{exc}")
            self.status_msg_label.setText(f"匯出失敗：{exc}")
            return None

        names = ", ".join(p.name for p in output_paths)
        self.status_msg_label.setText(f"已匯出：{names}")
        return output_paths

    # ------------------------------------------------------------------
    # Slots & Events
    # ------------------------------------------------------------------

    @Slot(int, object)
    def _on_load_succeeded(self, request_id: int, document: ImageDocument) -> None:
        # Reject stale callbacks from superseded load requests (Spec Section 9.1).
        if request_id != self._load_request_id:
            return

        self._document = document
        self._document_version += 1

        self.canvas.set_document(document)
        self.crop_panel.set_image_size(document.width, document.height)
        self.export_action.setEnabled(True)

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

    @Slot(int)
    def _on_bg_combo_changed(self, index: int) -> None:
        bg = self.bg_combo.itemData(index)
        if isinstance(bg, PreviewBackground):
            self.canvas.set_preview_background(bg)

    @Slot(int)
    def _on_bg_combo_activated(self, index: int) -> None:
        bg = self.bg_combo.itemData(index)
        if bg == PreviewBackground.CUSTOM:
            color = QColorDialog.getColor(
                self.canvas.custom_background_color(), self, "選擇預覽背景顏色"
            )
            if color.isValid():
                self.canvas.set_preview_background(PreviewBackground.CUSTOM, color)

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
    def _on_crop_panel_changed(self, rect: CropRect | None) -> None:
        self.canvas.set_crop_rect(rect)
        self.canvas.set_crop_enabled(rect is not None)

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

    def _cleanup_worker(self, pair: tuple[QThread, _LoadWorker]) -> None:
        if pair in self._active_workers:
            self._active_workers.remove(pair)

    def closeEvent(self, event: QCloseEvent) -> None:
        for thread, _worker in list(self._active_workers):
            thread.quit()
            thread.wait(3000)
        super().closeEvent(event)
