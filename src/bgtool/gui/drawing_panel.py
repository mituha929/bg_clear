"""Non-destructive drawing overlay control panel."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from bgtool.core.drawing import DrawingStyle


class DrawingPanel(QWidget):
    """Controls for non-destructive pen, eraser, bucket, shapes, text, and drawing Undo/Redo."""

    tool_mode_changed = Signal(str)
    visibility_changed = Signal(bool)
    undo_requested = Signal()
    redo_requested = Signal()
    clear_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tool_mode = "crop"
        self._color = QColor(220, 38, 38)
        self._syncing = False
        self._build_ui()
        self._connect_signals()
        self._update_color_swatch()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)

        tool_group = QGroupBox("繪畫工具（不影響原圖與去背遮罩）", self)
        tool_layout = QVBoxLayout(tool_group)

        grid = QGridLayout()
        self.tool_btn_group = QButtonGroup(tool_group)
        self.tool_btn_group.setExclusive(True)

        self.exit_btn = QPushButton("瀏覽 / 裁切", tool_group)
        self.pen_btn = QPushButton("自由畫筆", tool_group)
        self.eraser_btn = QPushButton("繪畫橡皮擦", tool_group)
        self.bucket_btn = QPushButton("顏料桶", tool_group)
        self.line_btn = QPushButton("直線", tool_group)
        self.rect_btn = QPushButton("矩形", tool_group)
        self.ellipse_btn = QPushButton("圓形 / 橢圓", tool_group)
        self.text_btn = QPushButton("文字", tool_group)

        buttons = [
            (self.exit_btn, "crop", 0, 0),
            (self.pen_btn, "draw_pen", 0, 1),
            (self.eraser_btn, "draw_eraser", 1, 0),
            (self.bucket_btn, "draw_bucket", 1, 1),
            (self.line_btn, "draw_line", 2, 0),
            (self.rect_btn, "draw_rectangle", 2, 1),
            (self.ellipse_btn, "draw_ellipse", 3, 0),
            (self.text_btn, "draw_text", 3, 1),
        ]
        for btn, mode_key, row, col in buttons:
            btn.setCheckable(True)
            btn.setProperty("draw_mode", mode_key)
            self.tool_btn_group.addButton(btn)
            grid.addWidget(btn, row, col)
        self.exit_btn.setChecked(True)
        tool_layout.addLayout(grid)

        color_row = QHBoxLayout()
        self.color_preview = QLabel("  ", tool_group)
        self.color_preview.setFixedSize(28, 22)
        self.pick_color_btn = QPushButton("選擇顏色...", tool_group)
        color_row.addWidget(self.color_preview)
        color_row.addWidget(self.pick_color_btn, 1)
        for label, rgb in (
            ("紅", (220, 38, 38)),
            ("藍", (37, 99, 235)),
            ("綠", (22, 163, 74)),
            ("黑", (17, 24, 39)),
            ("白", (255, 255, 255)),
        ):
            swatch = QPushButton(label, tool_group)
            swatch.setMaximumWidth(28)
            swatch.clicked.connect(lambda _c=False, c=rgb: self.set_color(c))
            color_row.addWidget(swatch)
        tool_layout.addLayout(color_row)

        form = QFormLayout()

        # Radius: 0.5 - 200.0 px, step 0.5, initial 2.0
        radius_row = QHBoxLayout()
        self.radius_slider = QSlider(Qt.Orientation.Horizontal, tool_group)
        self.radius_slider.setRange(1, 400)
        self.radius_slider.setValue(4)  # 4 * 0.5 = 2.0 px
        self.radius_spin = QDoubleSpinBox(tool_group)
        self.radius_spin.setRange(0.5, 200.0)
        self.radius_spin.setDecimals(1)
        self.radius_spin.setSingleStep(0.5)
        self.radius_spin.setValue(2.0)
        self.radius_spin.setSuffix(" px")
        radius_row.addWidget(self.radius_slider, 1)
        radius_row.addWidget(self.radius_spin)
        form.addRow("筆刷半徑：", radius_row)

        opacity_row = QHBoxLayout()
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal, tool_group)
        self.opacity_slider.setRange(1, 100)
        self.opacity_slider.setValue(100)
        self.opacity_spin = QSpinBox(tool_group)
        self.opacity_spin.setRange(1, 100)
        self.opacity_spin.setValue(100)
        self.opacity_spin.setSuffix(" %")
        opacity_row.addWidget(self.opacity_slider, 1)
        opacity_row.addWidget(self.opacity_spin)
        form.addRow("不透明度：", opacity_row)

        hardness_row = QHBoxLayout()
        self.hardness_slider = QSlider(Qt.Orientation.Horizontal, tool_group)
        self.hardness_slider.setRange(0, 100)
        self.hardness_slider.setValue(85)
        self.hardness_spin = QSpinBox(tool_group)
        self.hardness_spin.setRange(0, 100)
        self.hardness_spin.setValue(85)
        self.hardness_spin.setSuffix(" %")
        hardness_row.addWidget(self.hardness_slider, 1)
        hardness_row.addWidget(self.hardness_spin)
        form.addRow("筆刷硬度：", hardness_row)

        self.bucket_tolerance_spin = QSpinBox(tool_group)
        self.bucket_tolerance_spin.setRange(0, 80)
        self.bucket_tolerance_spin.setValue(16)
        form.addRow("顏料桶容許度：", self.bucket_tolerance_spin)

        self.font_size_spin = QSpinBox(tool_group)
        self.font_size_spin.setRange(8, 160)
        self.font_size_spin.setValue(28)
        self.font_size_spin.setSuffix(" px")
        form.addRow("文字大小：", self.font_size_spin)

        tool_layout.addLayout(form)

        self.filled_checkbox = QCheckBox("矩形 / 圓形填滿", tool_group)
        self.filled_checkbox.setChecked(False)
        tool_layout.addWidget(self.filled_checkbox)

        root.addWidget(tool_group)

        layer_group = QGroupBox("繪畫圖層與歷史（Ctrl+Z / Ctrl+Y）", self)
        layer_layout = QVBoxLayout(layer_group)

        self.visible_checkbox = QCheckBox("顯示繪畫圖層", layer_group)
        self.visible_checkbox.setChecked(True)
        layer_layout.addWidget(self.visible_checkbox)

        self.include_in_export_checkbox = QCheckBox(
            "匯出 PNG 時合併繪畫圖層", layer_group
        )
        self.include_in_export_checkbox.setChecked(True)
        layer_layout.addWidget(self.include_in_export_checkbox)

        hist_row = QHBoxLayout()
        self.undo_btn = QPushButton("復原 (Ctrl+Z)", layer_group)
        self.redo_btn = QPushButton("重做 (Ctrl+Y)", layer_group)
        self.clear_btn = QPushButton("清空圖層", layer_group)
        self.undo_btn.setEnabled(False)
        self.redo_btn.setEnabled(False)
        self.clear_btn.setEnabled(False)
        hist_row.addWidget(self.undo_btn)
        hist_row.addWidget(self.redo_btn)
        hist_row.addWidget(self.clear_btn)
        layer_layout.addLayout(hist_row)

        root.addWidget(layer_group)
        root.addStretch(1)

    def _connect_signals(self) -> None:
        self.tool_btn_group.buttonClicked.connect(self._on_tool_btn_clicked)
        self.pick_color_btn.clicked.connect(self._on_pick_color)

        self.radius_slider.valueChanged.connect(self._on_radius_slider_changed)
        self.radius_spin.valueChanged.connect(self._on_radius_spin_changed)

        self.opacity_slider.valueChanged.connect(self.opacity_spin.setValue)
        self.opacity_spin.valueChanged.connect(self.opacity_slider.setValue)

        self.hardness_slider.valueChanged.connect(self.hardness_spin.setValue)
        self.hardness_spin.valueChanged.connect(self.hardness_slider.setValue)

        self.visible_checkbox.toggled.connect(self.visibility_changed.emit)
        self.undo_btn.clicked.connect(self.undo_requested.emit)
        self.redo_btn.clicked.connect(self.redo_requested.emit)
        self.clear_btn.clicked.connect(self.clear_requested.emit)

    def _on_tool_btn_clicked(self, btn: QPushButton) -> None:
        mode = btn.property("draw_mode")
        if isinstance(mode, str):
            self._tool_mode = mode
            self.tool_mode_changed.emit(mode)

    def _on_pick_color(self) -> None:
        chosen = QColorDialog.getColor(self._color, self, "選擇繪畫顏色")
        if chosen.isValid():
            self._color = chosen
            self._update_color_swatch()

    def _on_radius_slider_changed(self, value: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.radius_spin.setValue(float(value) * 0.5)
        finally:
            self._syncing = False

    def _on_radius_spin_changed(self, value: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.radius_slider.setValue(max(1, min(400, int(round(value * 2.0)))))
        finally:
            self._syncing = False

    def _update_color_swatch(self) -> None:
        self.color_preview.setStyleSheet(
            f"background-color: {self._color.name()}; border: 1px solid #555;"
        )

    def set_color(self, rgb: tuple[int, int, int]) -> None:
        self._color = QColor(int(rgb[0]), int(rgb[1]), int(rgb[2]))
        self._update_color_swatch()

    def set_tool_mode(self, mode: str, emit: bool = False) -> None:
        self._tool_mode = mode
        for btn in self.tool_btn_group.buttons():
            if btn.property("draw_mode") == mode:
                btn.setChecked(True)
                break
        if emit:
            self.tool_mode_changed.emit(mode)

    def tool_mode(self) -> str:
        return self._tool_mode

    def current_style(self) -> DrawingStyle:
        return DrawingStyle(
            color=(self._color.red(), self._color.green(), self._color.blue()),
            radius=float(self.radius_spin.value()),
            opacity=float(self.opacity_spin.value()) / 100.0,
            hardness=float(self.hardness_spin.value()) / 100.0,
            filled=self.filled_checkbox.isChecked(),
            tolerance=float(self.bucket_tolerance_spin.value()),
            font_size=int(self.font_size_spin.value()),
        )

    def is_layer_visible(self) -> bool:
        return self.visible_checkbox.isChecked()

    def include_in_export(self) -> bool:
        return self.include_in_export_checkbox.isChecked()

    def set_history_state(self, can_undo: bool, can_redo: bool, has_strokes: bool) -> None:
        self.undo_btn.setEnabled(bool(can_undo))
        self.redo_btn.setEnabled(bool(can_redo))
        self.clear_btn.setEnabled(bool(has_strokes))
