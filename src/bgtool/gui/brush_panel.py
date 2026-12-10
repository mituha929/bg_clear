"""Manual alpha brush controls, explicit target badge, and Undo/Redo panel."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from bgtool.core.contracts import ObjectInstance
from bgtool.services.edit_history import COMPOSITE_TARGET_ID


class BrushPanel(QWidget):
    """Panel for localized restore/erase brush settings, edit target, and history."""

    brush_mode_changed = Signal(str)
    brush_radius_changed = Signal(float)
    brush_target_changed = Signal(str)
    undo_requested = Signal()
    redo_requested = Signal()
    reset_target_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._brush_mode: str = "crop"
        self._syncing: bool = False

        self._build_ui()
        self._connect_signals()
        self.set_history_state(
            can_undo=False,
            can_redo=False,
            undo_count=0,
            has_edits=False,
            target_label="綜合遮罩",
        )

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        # 1. Explicit Edit Target Indicator (Spec Section 9.2)
        target_group = QGroupBox("編輯目標（防止誤改其它層）", self)
        target_layout = QVBoxLayout(target_group)

        self.target_indicator_label = QLabel("目前編輯目標：綜合遮罩", target_group)
        self.target_indicator_label.setWordWrap(True)
        self.target_indicator_label.setStyleSheet(
            "background-color: #e3f2fd; border: 1.5px solid #1976d2; "
            "color: #0d47a1; padding: 6px; border-radius: 4px; font-weight: bold;"
        )
        target_layout.addWidget(self.target_indicator_label)

        target_form = QFormLayout()
        self.target_combo = QComboBox(target_group)
        self.target_combo.addItem("綜合遮罩", COMPOSITE_TARGET_ID)
        target_form.addRow("切換目標：", self.target_combo)
        target_layout.addLayout(target_form)

        root.addWidget(target_group)

        # 2. Brush Tool Selector
        tool_group = QGroupBox("筆刷工具", self)
        tool_layout = QVBoxLayout(tool_group)

        btn_row = QHBoxLayout()
        self.tool_btn_group = QButtonGroup(tool_group)
        self.tool_btn_group.setExclusive(True)

        self.crop_mode_btn = QPushButton("一般 / 裁切", tool_group)
        self.restore_btn = QPushButton("恢復筆刷", tool_group)
        self.erase_btn = QPushButton("擦除筆刷", tool_group)
        self.magic_erase_btn = QPushButton("魔術橡皮擦", tool_group)

        for btn, mode_key in (
            (self.crop_mode_btn, "crop"),
            (self.restore_btn, "brush_restore"),
            (self.erase_btn, "brush_erase"),
            (self.magic_erase_btn, "magic_erase"),
        ):
            btn.setCheckable(True)
            btn.setProperty("brush_mode", mode_key)
            self.tool_btn_group.addButton(btn)
            btn_row.addWidget(btn)

        self.crop_mode_btn.setChecked(True)
        tool_layout.addLayout(btn_row)

        # Parameters: radius, hardness, strength
        param_form = QFormLayout()

        radius_row = QHBoxLayout()
        self.radius_slider = QSlider(Qt.Orientation.Horizontal, tool_group)
        self.radius_slider.setRange(1, 200)
        self.radius_slider.setValue(24)
        self.radius_spin = QDoubleSpinBox(tool_group)
        self.radius_spin.setRange(1.0, 200.0)
        self.radius_spin.setDecimals(1)
        self.radius_spin.setSingleStep(1.0)
        self.radius_spin.setValue(24.0)
        self.radius_spin.setSuffix(" px")
        radius_row.addWidget(self.radius_slider, 1)
        radius_row.addWidget(self.radius_spin)
        param_form.addRow("筆刷半徑：", radius_row)

        hardness_row = QHBoxLayout()
        self.hardness_slider = QSlider(Qt.Orientation.Horizontal, tool_group)
        self.hardness_slider.setRange(0, 100)
        self.hardness_slider.setValue(75)
        self.hardness_spin = QSpinBox(tool_group)
        self.hardness_spin.setRange(0, 100)
        self.hardness_spin.setValue(75)
        self.hardness_spin.setSuffix(" %")
        hardness_row.addWidget(self.hardness_slider, 1)
        hardness_row.addWidget(self.hardness_spin)
        param_form.addRow("邊緣硬度：", hardness_row)

        strength_row = QHBoxLayout()
        self.strength_slider = QSlider(Qt.Orientation.Horizontal, tool_group)
        self.strength_slider.setRange(10, 100)
        self.strength_slider.setValue(100)
        self.strength_spin = QSpinBox(tool_group)
        self.strength_spin.setRange(10, 100)
        self.strength_spin.setValue(100)
        self.strength_spin.setSuffix(" %")
        strength_row.addWidget(self.strength_slider, 1)
        strength_row.addWidget(self.strength_spin)
        param_form.addRow("筆刷強度：", strength_row)

        self.magic_tolerance_spin = QSpinBox(tool_group)
        self.magic_tolerance_spin.setRange(2, 40)
        self.magic_tolerance_spin.setValue(12)
        self.magic_tolerance_spin.setSuffix(" ΔE")
        param_form.addRow("魔術容許度：", self.magic_tolerance_spin)

        tool_layout.addLayout(param_form)
        root.addWidget(tool_group)

        # 3. History Actions
        hist_group = QGroupBox("編輯歷史（局部 Undo / Redo）", self)
        hist_layout = QVBoxLayout(hist_group)

        self.history_status_label = QLabel("尚無手動修改", hist_group)
        hist_layout.addWidget(self.history_status_label)

        hist_btn_row = QHBoxLayout()
        self.undo_btn = QPushButton("復原 (Undo)", hist_group)
        self.redo_btn = QPushButton("重做 (Redo)", hist_group)
        self.undo_btn.setEnabled(False)
        self.redo_btn.setEnabled(False)
        hist_btn_row.addWidget(self.undo_btn)
        hist_btn_row.addWidget(self.redo_btn)
        hist_layout.addLayout(hist_btn_row)

        self.reset_base_btn = QPushButton("重設回模型基準遮罩", hist_group)
        self.reset_base_btn.setEnabled(False)
        hist_layout.addWidget(self.reset_base_btn)

        root.addWidget(hist_group)
        root.addStretch(1)

    def _connect_signals(self) -> None:
        self.tool_btn_group.buttonClicked.connect(self._on_tool_btn_clicked)
        self.target_combo.currentIndexChanged.connect(self._on_target_combo_changed)

        self.radius_slider.valueChanged.connect(self._on_radius_slider_changed)
        self.radius_spin.valueChanged.connect(self._on_radius_spin_changed)

        self.hardness_slider.valueChanged.connect(self.hardness_spin.setValue)
        self.hardness_spin.valueChanged.connect(self.hardness_slider.setValue)

        self.strength_slider.valueChanged.connect(self.strength_spin.setValue)
        self.strength_spin.valueChanged.connect(self.strength_slider.setValue)

        self.undo_btn.clicked.connect(self.undo_requested.emit)
        self.redo_btn.clicked.connect(self.redo_requested.emit)
        self.reset_base_btn.clicked.connect(self.reset_target_requested.emit)

    # ------------------------------------------------------------------
    # Public Getters & Setters
    # ------------------------------------------------------------------

    def brush_mode(self) -> str:
        """Return active brush mode: 'crop', 'brush_restore', or 'brush_erase'."""
        return self._brush_mode

    def set_brush_mode(self, mode: str, emit: bool = False) -> None:
        """Set active brush mode button programmatically."""
        if mode not in ("crop", "brush_restore", "brush_erase", "magic_erase"):
            raise ValueError(f"Unsupported brush mode: {mode!r}")
        self._brush_mode = mode
        for btn in self.tool_btn_group.buttons():
            if btn.property("brush_mode") == mode:
                btn.setChecked(True)
                break
        if emit:
            self.brush_mode_changed.emit(mode)

    def brush_radius(self) -> float:
        """Return brush radius in image pixels."""
        return float(self.radius_spin.value())

    def brush_hardness(self) -> float:
        """Return brush hardness in [0.0, 1.0]."""
        return float(self.hardness_spin.value()) / 100.0

    def brush_strength(self) -> float:
        """Return brush strength in [0.1, 1.0]."""
        return float(self.strength_spin.value()) / 100.0

    def magic_tolerance(self) -> float:
        """Return magic eraser CIE ΔE76 tolerance."""
        return float(self.magic_tolerance_spin.value())

    def selected_target_id(self) -> str:
        """Return selected edit target ID (COMPOSITE_TARGET_ID or instance_id)."""
        val = self.target_combo.currentData()
        return str(val) if isinstance(val, str) and val else COMPOSITE_TARGET_ID

    def set_targets(
        self,
        instances: tuple[ObjectInstance, ...],
        active_target_id: str,
    ) -> None:
        """Populate available edit targets and update explicit indicator badge."""
        self._syncing = True
        try:
            self.target_combo.clear()
            self.target_combo.addItem("綜合遮罩", COMPOSITE_TARGET_ID)
            for inst in instances:
                self.target_combo.addItem(
                    f"{inst.name} ({inst.instance_id})", inst.instance_id
                )

            idx = self.target_combo.findData(active_target_id)
            if idx < 0:
                idx = 0
            self.target_combo.setCurrentIndex(idx)
            self._update_target_indicator()
        finally:
            self._syncing = False

    def set_history_state(
        self,
        can_undo: bool,
        can_redo: bool,
        undo_count: int,
        has_edits: bool,
        target_label: str | None = None,
    ) -> None:
        """Update Undo/Redo button enablement and history status label."""
        self.undo_btn.setEnabled(bool(can_undo))
        self.redo_btn.setEnabled(bool(can_redo))
        self.reset_base_btn.setEnabled(bool(has_edits))

        if target_label is not None:
            self.target_indicator_label.setText(f"目前編輯目標：{target_label}")

        if has_edits:
            self.history_status_label.setText(
                f"手動修改中 · 可復原 {int(undo_count)} 步"
            )
        elif can_undo or can_redo:
            self.history_status_label.setText(
                f"已重設/回到基準 · 可復原 {int(undo_count)} 步"
            )
        else:
            self.history_status_label.setText("尚無手動修改")

    # ------------------------------------------------------------------
    # Internal Slots
    # ------------------------------------------------------------------

    def _on_tool_btn_clicked(self, button: QPushButton) -> None:
        mode = button.property("brush_mode")
        if isinstance(mode, str):
            self._brush_mode = mode
            self.brush_mode_changed.emit(mode)

    def _on_target_combo_changed(self, _index: int) -> None:
        self._update_target_indicator()
        if not self._syncing:
            self.brush_target_changed.emit(self.selected_target_id())

    def _update_target_indicator(self) -> None:
        label = self.target_combo.currentText() or "綜合遮罩"
        self.target_indicator_label.setText(f"目前編輯目標：{label}")

    def _on_radius_slider_changed(self, value: int) -> None:
        if abs(self.radius_spin.value() - float(value)) >= 0.5:
            self.radius_spin.blockSignals(True)
            self.radius_spin.setValue(float(value))
            self.radius_spin.blockSignals(False)
            self.brush_radius_changed.emit(float(value))

    def _on_radius_spin_changed(self, value: float) -> None:
        rounded = int(round(value))
        if self.radius_slider.value() != rounded:
            self.radius_slider.blockSignals(True)
            self.radius_slider.setValue(rounded)
            self.radius_slider.blockSignals(False)
        self.brush_radius_changed.emit(float(value))
