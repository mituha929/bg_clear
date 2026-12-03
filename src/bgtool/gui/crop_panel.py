"""Strict integer crop input panel with bidirectional canvas synchronization."""

from __future__ import annotations

import re

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from bgtool.core.contracts import CropRect, InvalidCropError

_INT_PATTERN = re.compile(r"^[+-]?\d+$")


def _parse_strict_int(raw: str, field_name: str) -> tuple[int | None, str | None]:
    """Parse an integer string strictly without clamping or decimal truncation."""
    text = raw.strip()
    if not text:
        return None, f"{field_name} 不可為空白"
    if not _INT_PATTERN.match(text):
        return None, f"{field_name} 必須為整數（不可含小數點或非數字字元：{raw!r}）"
    return int(text, 10), None


class CropPanel(QWidget):
    """Crop parameter editor with strict validation and no silent clamping."""

    crop_rect_changed = Signal(object)
    validation_changed = Signal(bool)
    export_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._img_width: int = 0
        self._img_height: int = 0
        self._syncing: bool = False
        self._is_valid: bool = True
        self._validation_error: str | None = None
        self._current_rect: CropRect | None = None

        self._build_ui()
        self._connect_signals()
        self._apply_enabled_state()
        self._revalidate(emit_crop=False)

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        group = QGroupBox("精確裁切設定", self)
        group_layout = QVBoxLayout(group)

        self.enable_crop_checkbox = QCheckBox("啟用裁切", group)
        self.enable_crop_checkbox.setChecked(False)
        group_layout.addWidget(self.enable_crop_checkbox)

        form = QFormLayout()
        self.x_edit = QLineEdit(group)
        self.y_edit = QLineEdit(group)
        self.w_edit = QLineEdit(group)
        self.h_edit = QLineEdit(group)

        for edit in (self.x_edit, self.y_edit, self.w_edit, self.h_edit):
            edit.setPlaceholderText("整數像素")

        form.addRow("X 起點：", self.x_edit)
        form.addRow("Y 起點：", self.y_edit)
        form.addRow("寬度 W：", self.w_edit)
        form.addRow("高度 H：", self.h_edit)
        group_layout.addLayout(form)

        self.error_label = QLabel("", group)
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #d32f2f; font-weight: bold;")
        self.error_label.setVisible(False)
        group_layout.addWidget(self.error_label)

        btn_row = QHBoxLayout()
        self.reset_button = QPushButton("重設為全圖", group)
        self.clear_button = QPushButton("清除裁切", group)
        btn_row.addWidget(self.reset_button)
        btn_row.addWidget(self.clear_button)
        group_layout.addLayout(btn_row)

        self.export_button = QPushButton("匯出 PNG", group)
        self.export_button.setEnabled(False)
        group_layout.addWidget(self.export_button)

        root.addWidget(group)

    def _connect_signals(self) -> None:
        self.enable_crop_checkbox.toggled.connect(self._on_checkbox_toggled)
        for edit in (self.x_edit, self.y_edit, self.w_edit, self.h_edit):
            edit.textChanged.connect(self._on_field_text_changed)
        self.reset_button.clicked.connect(self.reset_to_full_image)
        self.clear_button.clicked.connect(self.clear_crop)
        self.export_button.clicked.connect(self.export_requested.emit)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_image_size(self, w: int, h: int) -> None:
        """Update image dimensions and initialize default fields without enabling crop."""
        self._img_width = max(0, int(w))
        self._img_height = max(0, int(h))
        has_img = self._img_width > 0 and self._img_height > 0

        self._syncing = True
        try:
            self.enable_crop_checkbox.setChecked(False)
            if has_img:
                self.x_edit.setText("0")
                self.y_edit.setText("0")
                self.w_edit.setText(str(self._img_width))
                self.h_edit.setText(str(self._img_height))
            else:
                self.x_edit.clear()
                self.y_edit.clear()
                self.w_edit.clear()
                self.h_edit.clear()
        finally:
            self._syncing = False

        self.export_button.setEnabled(has_img)
        self.reset_button.setEnabled(has_img)
        self._apply_enabled_state()
        self._revalidate(emit_crop=False)

    def set_crop_rect(self, rect: CropRect | None) -> None:
        """Synchronize panel fields from an external CropRect (e.g. canvas drag)."""
        self._syncing = True
        try:
            if rect is None:
                self.enable_crop_checkbox.setChecked(False)
            else:
                self.enable_crop_checkbox.setChecked(True)
                self.x_edit.setText(str(rect.x))
                self.y_edit.setText(str(rect.y))
                self.w_edit.setText(str(rect.width))
                self.h_edit.setText(str(rect.height))
        finally:
            self._syncing = False

        self._apply_enabled_state()
        self._revalidate(emit_crop=False)

    def current_crop_rect(self) -> CropRect | None:
        """Return validated CropRect if crop is enabled and valid, else None."""
        if not self.enable_crop_checkbox.isChecked() or not self._is_valid:
            return None
        return self._current_rect

    def is_valid(self) -> bool:
        """Return True if crop is disabled or all crop fields pass strict validation."""
        return self._is_valid

    def validation_error(self) -> str | None:
        """Return the current validation error message, or None when valid."""
        return self._validation_error

    def reset_to_full_image(self) -> None:
        """Enable crop and set rectangle to the full image bounds."""
        if self._img_width <= 0 or self._img_height <= 0:
            return
        self._syncing = True
        try:
            self.enable_crop_checkbox.setChecked(True)
            self.x_edit.setText("0")
            self.y_edit.setText("0")
            self.w_edit.setText(str(self._img_width))
            self.h_edit.setText(str(self._img_height))
        finally:
            self._syncing = False

        self._apply_enabled_state()
        self._revalidate(emit_crop=True)

    def clear_crop(self) -> None:
        """Disable crop mode and clear any active crop overlay."""
        self._syncing = True
        try:
            self.enable_crop_checkbox.setChecked(False)
        finally:
            self._syncing = False

        self._apply_enabled_state()
        self._revalidate(emit_crop=True)

    # ------------------------------------------------------------------
    # Internal validation & slots
    # ------------------------------------------------------------------

    def _on_checkbox_toggled(self, checked: bool) -> None:
        del checked
        self._apply_enabled_state()
        if not self._syncing:
            self._revalidate(emit_crop=True)

    def _on_field_text_changed(self, text: str) -> None:
        del text
        if not self._syncing:
            self._revalidate(emit_crop=True)

    def _apply_enabled_state(self) -> None:
        enabled = self.enable_crop_checkbox.isChecked()
        for edit in (self.x_edit, self.y_edit, self.w_edit, self.h_edit):
            edit.setEnabled(enabled)

    def _revalidate(self, *, emit_crop: bool) -> None:
        prev_valid = self._is_valid

        if not self.enable_crop_checkbox.isChecked():
            self._is_valid = True
            self._validation_error = None
            self._current_rect = None
            self._update_error_ui()
            if prev_valid != self._is_valid:
                self.validation_changed.emit(True)
            if emit_crop:
                self.crop_rect_changed.emit(None)
            return

        rect, err = self._validate_fields()
        if err is not None or rect is None:
            self._is_valid = False
            self._validation_error = err
            self._current_rect = None
            self._update_error_ui()
            if prev_valid != self._is_valid:
                self.validation_changed.emit(False)
            return

        self._is_valid = True
        self._validation_error = None
        self._current_rect = rect
        self._update_error_ui()
        if prev_valid != self._is_valid:
            self.validation_changed.emit(True)
        if emit_crop:
            self.crop_rect_changed.emit(rect)

    def _validate_fields(self) -> tuple[CropRect | None, str | None]:
        x, err = _parse_strict_int(self.x_edit.text(), "X")
        if err is not None:
            return None, err
        y, err = _parse_strict_int(self.y_edit.text(), "Y")
        if err is not None:
            return None, err
        w, err = _parse_strict_int(self.w_edit.text(), "寬度 W")
        if err is not None:
            return None, err
        h, err = _parse_strict_int(self.h_edit.text(), "高度 H")
        if err is not None:
            return None, err

        assert x is not None and y is not None and w is not None and h is not None

        if x < 0 or y < 0:
            return None, f"X 與 Y 不可為負數（目前為 X={x}, Y={y}）"
        if w < 1 or h < 1:
            return None, f"寬度與高度必須 >= 1（目前為 W={w}, H={h}）"

        try:
            rect = CropRect(x=x, y=y, width=w, height=h)
            if self._img_width > 0 and self._img_height > 0:
                rect.validate_against(self._img_width, self._img_height)
        except InvalidCropError as exc:
            if self._img_width > 0 and self._img_height > 0:
                return (
                    None,
                    f"裁切範圍超出圖片邊界（圖片尺寸 {self._img_width}×{self._img_height}，"
                    f"目前 X+W={x + w}, Y+H={y + h}）",
                )
            return None, str(exc)

        return rect, None

    def _update_error_ui(self) -> None:
        has_err = self._validation_error is not None
        self.error_label.setText(self._validation_error or "")
        self.error_label.setVisible(has_err)
        invalid_style = "border: 1.5px solid #d32f2f; background-color: #fff5f5;"
        style = invalid_style if (has_err and self.enable_crop_checkbox.isChecked()) else ""
        for edit in (self.x_edit, self.y_edit, self.w_edit, self.h_edit):
            edit.setStyleSheet(style)
