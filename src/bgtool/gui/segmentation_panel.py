"""Segmentation controls, view mode selector, and quality review summary panel."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from bgtool.core.contracts import (
    DiagnosticWarning,
    EdgeDecontaminationMode,
    RemovalMode,
    SegmentationResult,
    ShadowPolicy,
    WarningLevel,
)


class SegmentationPanel(QWidget):
    """Control panel for background removal options, preview modes, and review alerts."""

    run_requested = Signal()
    cancel_requested = Signal()
    view_mode_changed = Signal(str)
    edge_refinement_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._build_ui()
        self._connect_signals()
        self.set_running(False)
        self.clear()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        controls_group = QGroupBox("智慧去背設定", self)
        controls_layout = QVBoxLayout(controls_group)

        form = QFormLayout()

        self.mode_combo = QComboBox(controls_group)
        self.mode_combo.addItem("智慧自動", RemovalMode.SMART_AUTO)
        self.mode_combo.addItem("快速", RemovalMode.FAST)
        self.mode_combo.addItem("動漫角色", RemovalMode.ANIME)
        self.mode_combo.addItem("高品質 (Matting)", RemovalMode.HIGH_QUALITY)
        self.mode_combo.addItem("指定物件 (SAM 2)", RemovalMode.SPECIFIED_OBJECTS)
        self.mode_combo.addItem("純色手動", RemovalMode.SOLID_MANUAL)
        form.addRow("去背模式：", self.mode_combo)

        self.model_combo = QComboBox(controls_group)
        self.model_combo.addItem("自動選擇", None)
        self.model_combo.addItem("birefnet-general", "birefnet-general")
        self.model_combo.addItem("birefnet-general-lite", "birefnet-general-lite")
        self.model_combo.addItem("isnet-anime", "isnet-anime")
        self.model_combo.addItem("u2net", "u2net")
        self.model_combo.addItem("sam2.1-hiera-tiny", "sam2.1-hiera-tiny")
        form.addRow("指定模型：", self.model_combo)

        self.view_mode_combo = QComboBox(controls_group)
        self.view_mode_combo.addItem("並排預覽", "side_by_side")
        self.view_mode_combo.addItem("結果預覽", "result_only")
        self.view_mode_combo.addItem("遮罩疊加", "overlay")
        self.view_mode_combo.addItem("模型差異標示", "disagreement")
        form.addRow("檢視模式：", self.view_mode_combo)

        controls_layout.addLayout(form)

        self.shadow_remove_checkbox = QCheckBox("移除背景投影", controls_group)
        self.shadow_remove_checkbox.setChecked(True)
        controls_layout.addWidget(self.shadow_remove_checkbox)

        self.decontaminate_checkbox = QCheckBox(
            "半透明邊緣去色（僅修改半透明邊緣 RGB）", controls_group
        )
        self.decontaminate_checkbox.setChecked(False)
        controls_layout.addWidget(self.decontaminate_checkbox)

        edge_form = QFormLayout()
        self.edge_choke_spin = QDoubleSpinBox(controls_group)
        self.edge_choke_spin.setRange(0.0, 3.0)
        self.edge_choke_spin.setDecimals(1)
        self.edge_choke_spin.setSingleStep(0.2)
        self.edge_choke_spin.setValue(0.0)
        self.edge_choke_spin.setSuffix(" px")
        edge_form.addRow("去白邊內縮：", self.edge_choke_spin)

        self.alpha_cutoff_spin = QSpinBox(controls_group)
        self.alpha_cutoff_spin.setRange(0, 40)
        self.alpha_cutoff_spin.setSingleStep(2)
        self.alpha_cutoff_spin.setValue(0)
        edge_form.addRow("雜邊截斷門檻：", self.alpha_cutoff_spin)

        self.defringe_strength_spin = QSpinBox(controls_group)
        self.defringe_strength_spin.setRange(0, 100)
        self.defringe_strength_spin.setSingleStep(10)
        self.defringe_strength_spin.setValue(100)
        self.defringe_strength_spin.setSuffix(" %")
        edge_form.addRow("去色溢強度：", self.defringe_strength_spin)
        controls_layout.addLayout(edge_form)

        btn_row = QHBoxLayout()
        self.run_btn = QPushButton("執行去背", controls_group)
        self.cancel_btn = QPushButton("取消", controls_group)
        self.cancel_btn.setEnabled(False)
        btn_row.addWidget(self.run_btn)
        btn_row.addWidget(self.cancel_btn)
        controls_layout.addLayout(btn_row)

        root.addWidget(controls_group)

        self.review_banner = QLabel("", self)
        self.review_banner.setWordWrap(True)
        self.review_banner.setVisible(False)
        root.addWidget(self.review_banner)

        summary_group = QGroupBox("分析與品質摘要", self)
        summary_form = QFormLayout(summary_group)

        self.bg_type_label = QLabel("-", summary_group)
        self.bg_color_label = QLabel("-", summary_group)
        self.models_used_label = QLabel("-", summary_group)
        self.models_used_label.setWordWrap(True)
        self.elapsed_label = QLabel("-", summary_group)
        self.warnings_summary_label = QLabel("無", summary_group)
        self.warnings_summary_label.setWordWrap(True)

        summary_form.addRow("背景類型：", self.bg_type_label)
        summary_form.addRow("背景主色：", self.bg_color_label)
        summary_form.addRow("使用模型：", self.models_used_label)
        summary_form.addRow("處理耗時：", self.elapsed_label)
        summary_form.addRow("複核 / 警告：", self.warnings_summary_label)

        root.addWidget(summary_group)

    def _connect_signals(self) -> None:
        self.run_btn.clicked.connect(self.run_requested.emit)
        self.cancel_btn.clicked.connect(self.cancel_requested.emit)
        self.view_mode_combo.currentIndexChanged.connect(
            lambda _idx: self.view_mode_changed.emit(self.view_mode())
        )
        self.decontaminate_checkbox.toggled.connect(
            lambda _checked: self.edge_refinement_changed.emit()
        )
        self.edge_choke_spin.valueChanged.connect(
            lambda _val: self.edge_refinement_changed.emit()
        )
        self.alpha_cutoff_spin.valueChanged.connect(
            lambda _val: self.edge_refinement_changed.emit()
        )
        self.defringe_strength_spin.valueChanged.connect(
            lambda _val: self.edge_refinement_changed.emit()
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def selected_mode(self) -> RemovalMode:
        """Return the currently selected RemovalMode."""
        val = self.mode_combo.currentData()
        if isinstance(val, RemovalMode):
            return val
        if isinstance(val, str):
            try:
                return RemovalMode(val)
            except ValueError:
                pass
        return RemovalMode.SMART_AUTO

    def selected_model_id(self) -> str | None:
        """Return the explicit model override ID, or None for automatic selection."""
        val = self.model_combo.currentData()
        return str(val) if isinstance(val, str) and val else None

    def shadow_policy(self) -> ShadowPolicy:
        """Return the selected ShadowPolicy."""
        if self.shadow_remove_checkbox.isChecked():
            return ShadowPolicy.REMOVE_CAST_SHADOW
        return ShadowPolicy.KEEP_SHADOW

    def edge_decontamination(self) -> EdgeDecontaminationMode:
        """Return the selected EdgeDecontaminationMode."""
        if self.decontaminate_checkbox.isChecked():
            return EdgeDecontaminationMode.SEMI_TRANSPARENT_ONLY
        return EdgeDecontaminationMode.OFF

    def edge_choke_px(self) -> float:
        """Return inward edge choke radius in pixels (0.0 disables)."""
        return float(self.edge_choke_spin.value())

    def alpha_cutoff(self) -> int:
        """Return low-alpha cutoff threshold in [0..40]."""
        return int(self.alpha_cutoff_spin.value())

    def defringe_strength(self) -> float:
        """Return edge decontamination blend strength in [0.0..1.0]."""
        return float(self.defringe_strength_spin.value()) / 100.0

    def view_mode(self) -> str:
        """Return the active preview view mode identifier."""
        val = self.view_mode_combo.currentData()
        return str(val) if isinstance(val, str) else "side_by_side"

    def set_running(self, running: bool) -> None:
        """Toggle running state on action buttons."""
        is_running = bool(running)
        self.run_btn.setEnabled(not is_running)
        self.cancel_btn.setEnabled(is_running)

    def set_result(self, result: SegmentationResult | None) -> None:
        """Update analysis summary and quality review banner from SegmentationResult."""
        if result is None:
            self.clear()
            return

        analysis = result.analysis
        if analysis is not None:
            self.bg_type_label.setText(analysis.background_type.value)
            if analysis.color_candidates:
                rgb = analysis.color_candidates[0].rgb
                self.bg_color_label.setText(f"RGB{rgb}")
            else:
                self.bg_color_label.setText("-")
        else:
            self.bg_type_label.setText("-")
            self.bg_color_label.setText("-")

        self.models_used_label.setText(
            ", ".join(result.models_used) if result.models_used else "-"
        )
        self.elapsed_label.setText(f"{result.elapsed_seconds:.2f} s")

        warnings: list[DiagnosticWarning] = []
        if analysis is not None:
            warnings.extend(analysis.warnings)
        warnings.extend(result.warnings)

        if warnings:
            summary_lines = [f"[{w.level.value}] {w.message}" for w in warnings]
            self.warnings_summary_label.setText("\n".join(summary_lines))
        elif result.needs_review:
            self.warnings_summary_label.setText("建議人工複核結果邊緣與模型差異")
        else:
            self.warnings_summary_label.setText("無")

        if result.needs_review or warnings:
            has_error = any(w.level == WarningLevel.ERROR for w in warnings)
            if result.needs_review or has_error:
                self.review_banner.setStyleSheet(
                    "background-color: #fdecea; border: 1.5px solid #d32f2f; "
                    "color: #b71c1c; padding: 6px; border-radius: 4px; font-weight: bold;"
                )
            else:
                self.review_banner.setStyleSheet(
                    "background-color: #fff3e0; border: 1.5px solid #ef6c00; "
                    "color: #e65100; padding: 6px; border-radius: 4px; font-weight: bold;"
                )

            parts: list[str] = []
            if result.needs_review:
                parts.append("⚠ 需人工複核（模型差異偏高或信心不足）")
            for w in warnings:
                parts.append(f"• {w.message}")
            self.review_banner.setText("\n".join(parts))
            self.review_banner.setVisible(True)
        else:
            self.review_banner.clear()
            self.review_banner.setVisible(False)

    def clear(self) -> None:
        """Reset all analysis and review summary labels to idle state."""
        self.bg_type_label.setText("-")
        self.bg_color_label.setText("-")
        self.models_used_label.setText("-")
        self.elapsed_label.setText("-")
        self.warnings_summary_label.setText("無")
        self.review_banner.clear()
        self.review_banner.setVisible(False)
