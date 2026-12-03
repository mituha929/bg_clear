"""Multi-object candidate management, prompt controls, and Modes A/B/C/D options."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from bgtool.core.contracts import (
    CropRect,
    ImageDocument,
    MultiObjectOutputMode,
    ObjectInstance,
)


def _render_instance_thumbnail(
    document: ImageDocument | None,
    inst: ObjectInstance,
    size: int = 36,
) -> QIcon:
    """Create a display-only RGB+Alpha thumbnail icon for a candidate instance."""
    pixmap = QPixmap(size, size)
    light = QColor(235, 235, 235)
    dark = QColor(195, 195, 195)
    pixmap.fill(light)

    painter = QPainter(pixmap)
    half = size // 2
    painter.fillRect(half, 0, size - half, half, dark)
    painter.fillRect(0, half, half, size - half, dark)

    if document is not None:
        x0, y0, x1, y1 = inst.bbox.as_box()
        crop_rgba = np.array(document.rgba[y0:y1, x0:x1, :], dtype=np.uint8, copy=True)
        crop_mask = inst.mask.data[y0:y1, x0:x1]
        crop_orig_alpha = document.original_alpha[y0:y1, x0:x1]
        crop_rgba[:, :, 3] = np.minimum(crop_mask, crop_orig_alpha)

        h, w = crop_rgba.shape[:2]
        if w > 0 and h > 0:
            qimg = QImage(
                crop_rgba.data,
                w,
                h,
                w * 4,
                QImage.Format.Format_RGBA8888,
            ).copy()
            scaled = qimg.scaled(
                size - 2,
                size - 2,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            dx = (size - scaled.width()) // 2
            dy = (size - scaled.height()) // 2
            painter.drawImage(dx, dy, scaled)

    painter.end()
    return QIcon(pixmap)


class ObjectListPanel(QWidget):
    """Panel for managing multi-object candidates, interactive prompts, and Modes A/B/C/D."""

    active_instance_changed = Signal(str)
    selection_changed = Signal(tuple)
    filter_sort_changed = Signal(int, str)

    select_all_requested = Signal()
    deselect_all_requested = Signal()
    rename_requested = Signal(str, str)
    merge_requested = Signal()
    split_requested = Signal()
    delete_requested = Signal()

    prompt_mode_changed = Signal(str)
    prompt_submit_requested = Signal()
    prompt_clear_requested = Signal()

    output_options_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._instances: tuple[ObjectInstance, ...] = ()
        self._syncing: bool = False
        self._prompt_mode: str = "crop"

        self._build_ui()
        self._connect_signals()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        # 1. Filter & Sort Bar
        filter_group = QGroupBox("篩選與排序", self)
        filter_form = QFormLayout(filter_group)

        self.min_area_spin = QSpinBox(filter_group)
        self.min_area_spin.setRange(0, 10_000_000)
        self.min_area_spin.setValue(0)
        self.min_area_spin.setSuffix(" px")
        filter_form.addRow("最小面積：", self.min_area_spin)

        self.sort_combo = QComboBox(filter_group)
        self.sort_combo.addItem("面積由大到小", "area_desc")
        self.sort_combo.addItem("面積由小到大", "area_asc")
        self.sort_combo.addItem("由左到右", "left_to_right")
        self.sort_combo.addItem("由上到下", "top_to_bottom")
        self.sort_combo.addItem("物件 ID", "id")
        filter_form.addRow("排序方式：", self.sort_combo)

        root.addWidget(filter_group)

        # 2. Candidate List
        list_group = QGroupBox("候選物件清單", self)
        list_layout = QVBoxLayout(list_group)

        self.list_widget = QListWidget(list_group)
        self.list_widget.setIconSize(QSize(36, 36))
        self.list_widget.setMinimumHeight(140)
        list_layout.addWidget(self.list_widget)

        row1 = QHBoxLayout()
        self.select_all_btn = QPushButton("全選", list_group)
        self.deselect_all_btn = QPushButton("取消全選", list_group)
        self.rename_btn = QPushButton("重新命名", list_group)
        row1.addWidget(self.select_all_btn)
        row1.addWidget(self.deselect_all_btn)
        row1.addWidget(self.rename_btn)
        list_layout.addLayout(row1)

        row2 = QHBoxLayout()
        self.merge_btn = QPushButton("合併已選", list_group)
        self.split_btn = QPushButton("拆分目前物件", list_group)
        self.delete_btn = QPushButton("刪除已選", list_group)
        row2.addWidget(self.merge_btn)
        row2.addWidget(self.split_btn)
        row2.addWidget(self.delete_btn)
        list_layout.addLayout(row2)

        root.addWidget(list_group)

        # 3. Prompt Tool Group
        prompt_group = QGroupBox("互動提示新增物件 (SAM 2)", self)
        prompt_layout = QVBoxLayout(prompt_group)

        mode_row = QHBoxLayout()
        self.prompt_btn_group = QButtonGroup(prompt_group)
        self.prompt_btn_group.setExclusive(True)

        self.crop_tool_btn = QPushButton("預設/裁切", prompt_group)
        self.pos_point_btn = QPushButton("+ 正向點", prompt_group)
        self.neg_point_btn = QPushButton("- 負向點", prompt_group)
        self.box_prompt_btn = QPushButton("□ 框選", prompt_group)

        for btn, mode_key in (
            (self.crop_tool_btn, "crop"),
            (self.pos_point_btn, "prompt_pos"),
            (self.neg_point_btn, "prompt_neg"),
            (self.box_prompt_btn, "prompt_box"),
        ):
            btn.setCheckable(True)
            btn.setProperty("prompt_mode", mode_key)
            self.prompt_btn_group.addButton(btn)
            mode_row.addWidget(btn)

        self.crop_tool_btn.setChecked(True)
        prompt_layout.addLayout(mode_row)

        self.prompt_summary_label = QLabel("目前提示：0 點 / 無框", prompt_group)
        prompt_layout.addWidget(self.prompt_summary_label)

        action_row = QHBoxLayout()
        self.submit_prompt_btn = QPushButton("以提示新增物件", prompt_group)
        self.clear_prompt_btn = QPushButton("清除提示", prompt_group)
        action_row.addWidget(self.submit_prompt_btn)
        action_row.addWidget(self.clear_prompt_btn)
        prompt_layout.addLayout(action_row)

        root.addWidget(prompt_group)

        # 4. Multi-Object Output Mode Group
        out_group = QGroupBox("多物件輸出模式 (A/B/C/D)", self)
        out_layout = QVBoxLayout(out_group)

        out_form = QFormLayout()
        self.output_mode_combo = QComboBox(out_group)
        self.output_mode_combo.addItem("A：保留所有物件", MultiObjectOutputMode.KEEP_ALL)
        self.output_mode_combo.addItem(
            "B：僅保留指定多物件", MultiObjectOutputMode.KEEP_SELECTED
        )
        self.output_mode_combo.addItem(
            "C：各物件獨立輸出 PNG", MultiObjectOutputMode.EXPORT_INDIVIDUAL
        )
        self.output_mode_combo.addItem(
            "D：移除指定物件（不補畫）", MultiObjectOutputMode.REMOVE_SELECTED
        )
        out_form.addRow("輸出模式：", self.output_mode_combo)

        self.crop_padding_spin = QSpinBox(out_group)
        self.crop_padding_spin.setRange(0, 512)
        self.crop_padding_spin.setValue(0)
        self.crop_padding_spin.setSuffix(" px")
        out_form.addRow("留白 px：", self.crop_padding_spin)

        out_layout.addLayout(out_form)

        self.tight_crop_checkbox = QCheckBox("模式 C 緊密裁切", out_group)
        self.tight_crop_checkbox.setChecked(False)
        out_layout.addWidget(self.tight_crop_checkbox)

        self.write_manifest_checkbox = QCheckBox(
            "輸出座標清單 (manifest.json)", out_group
        )
        self.write_manifest_checkbox.setChecked(True)
        out_layout.addWidget(self.write_manifest_checkbox)

        self.preserve_original_bg_checkbox = QCheckBox(
            "模式 D 只移除物件、保留其餘原圖背景", out_group
        )
        self.preserve_original_bg_checkbox.setChecked(False)
        out_layout.addWidget(self.preserve_original_bg_checkbox)

        root.addWidget(out_group)

    def _connect_signals(self) -> None:
        self.list_widget.currentItemChanged.connect(self._on_current_item_changed)
        self.list_widget.itemChanged.connect(self._on_item_changed)

        self.min_area_spin.valueChanged.connect(self._emit_filter_sort)
        self.sort_combo.currentIndexChanged.connect(self._emit_filter_sort)

        self.select_all_btn.clicked.connect(self.select_all_requested.emit)
        self.deselect_all_btn.clicked.connect(self.deselect_all_requested.emit)
        self.rename_btn.clicked.connect(self._on_rename_clicked)
        self.merge_btn.clicked.connect(self.merge_requested.emit)
        self.split_btn.clicked.connect(self.split_requested.emit)
        self.delete_btn.clicked.connect(self.delete_requested.emit)

        self.prompt_btn_group.buttonClicked.connect(self._on_prompt_mode_btn_clicked)
        self.submit_prompt_btn.clicked.connect(self.prompt_submit_requested.emit)
        self.clear_prompt_btn.clicked.connect(self.prompt_clear_requested.emit)

        self.output_mode_combo.currentIndexChanged.connect(
            lambda _idx: self.output_options_changed.emit()
        )
        self.tight_crop_checkbox.toggled.connect(
            lambda _chk: self.output_options_changed.emit()
        )
        self.crop_padding_spin.valueChanged.connect(
            lambda _val: self.output_options_changed.emit()
        )
        self.write_manifest_checkbox.toggled.connect(
            lambda _chk: self.output_options_changed.emit()
        )
        self.preserve_original_bg_checkbox.toggled.connect(
            lambda _chk: self.output_options_changed.emit()
        )

    # ------------------------------------------------------------------
    # Public Helpers
    # ------------------------------------------------------------------

    def instances(self) -> tuple[ObjectInstance, ...]:
        """Return currently displayed candidate instances."""
        return self._instances

    def selected_ids(self) -> tuple[str, ...]:
        """Return checked instance IDs in display order."""
        out: list[str] = []
        for idx in range(self.list_widget.count()):
            item = self.list_widget.item(idx)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                inst_id = item.data(Qt.ItemDataRole.UserRole)
                if isinstance(inst_id, str) and inst_id:
                    out.append(inst_id)
        return tuple(out)

    def active_instance_id(self) -> str | None:
        """Return the currently highlighted/active instance ID, if any."""
        item = self.list_widget.currentItem()
        if item is None:
            return None
        inst_id = item.data(Qt.ItemDataRole.UserRole)
        return str(inst_id) if isinstance(inst_id, str) and inst_id else None

    def set_instances(
        self,
        document: ImageDocument | None,
        instances: tuple[ObjectInstance, ...],
        active_id: str | None = None,
    ) -> None:
        """Populate candidate rows with thumbnails, bbox/area, and overlap warnings."""
        self._instances = tuple(instances)
        self._syncing = True
        try:
            self.list_widget.clear()
            target_row = -1
            for idx, inst in enumerate(self._instances):
                area = int(np.count_nonzero(inst.mask.data > 0))
                warn_badge = "  ⚠ 重疊/包含提醒" if inst.overlap_warnings else ""
                label = (
                    f"{inst.name} ({inst.instance_id}){warn_badge}\n"
                    f"[{inst.bbox.x},{inst.bbox.y} {inst.bbox.width}×{inst.bbox.height}] "
                    f"· {area} px · {inst.source_model}"
                )
                item = QListWidgetItem(
                    _render_instance_thumbnail(document, inst), label
                )
                item.setData(Qt.ItemDataRole.UserRole, inst.instance_id)
                item.setFlags(
                    item.flags()
                    | Qt.ItemFlag.ItemIsUserCheckable
                    | Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                )
                item.setCheckState(
                    Qt.CheckState.Checked if inst.selected else Qt.CheckState.Unchecked
                )
                if inst.overlap_warnings:
                    item.setToolTip(
                        "⚠ 重疊/包含提醒\n" + "\n".join(inst.overlap_warnings)
                    )
                self.list_widget.addItem(item)
                if active_id is not None and inst.instance_id == active_id:
                    target_row = idx

            if target_row >= 0:
                self.list_widget.setCurrentRow(target_row)
            elif self.list_widget.count() > 0 and active_id is None:
                self.list_widget.setCurrentRow(0)
        finally:
            self._syncing = False

    def min_area(self) -> int:
        """Return minimum pixel area filter value."""
        return int(self.min_area_spin.value())

    def sort_by(self) -> str:
        """Return active sort key string."""
        val = self.sort_combo.currentData()
        return str(val) if isinstance(val, str) else "area_desc"

    def set_prompt_summary(
        self,
        points: Sequence[tuple[int, int, int]],
        box: CropRect | None,
    ) -> None:
        """Update prompt summary label showing point count and box status."""
        box_txt = (
            f"框 ({box.x},{box.y},{box.width}×{box.height})"
            if box is not None
            else "無框"
        )
        self.prompt_summary_label.setText(f"目前提示：{len(points)} 點 / {box_txt}")

    def set_prompt_mode(self, mode: str) -> None:
        """Select prompt interaction mode button programmatically without re-emitting."""
        self._prompt_mode = mode
        for btn in self.prompt_btn_group.buttons():
            if btn.property("prompt_mode") == mode:
                btn.setChecked(True)
                break

    def prompt_mode(self) -> str:
        """Return active prompt interaction mode string."""
        return self._prompt_mode

    def set_prompt_running(self, running: bool) -> None:
        """Disable/enable prompt submission controls while SAM 2 prompt inference runs."""
        is_running = bool(running)
        self.submit_prompt_btn.setEnabled(not is_running)
        self.clear_prompt_btn.setEnabled(not is_running)

    def multi_object_mode(self) -> MultiObjectOutputMode:
        """Return selected MultiObjectOutputMode."""
        val = self.output_mode_combo.currentData()
        if isinstance(val, MultiObjectOutputMode):
            return val
        if isinstance(val, str):
            try:
                return MultiObjectOutputMode(val)
            except ValueError:
                pass
        return MultiObjectOutputMode.KEEP_ALL

    def tight_crop_objects(self) -> bool:
        """Return whether Mode C tight object cropping is enabled."""
        return bool(self.tight_crop_checkbox.isChecked())

    def crop_padding(self) -> int:
        """Return Mode C padding in pixels."""
        return int(self.crop_padding_spin.value())

    def write_manifest(self) -> bool:
        """Return whether manifest.json should be written on Mode C export."""
        return bool(self.write_manifest_checkbox.isChecked())

    def preserve_original_bg_on_remove(self) -> bool:
        """Return whether Mode D preserves non-removed background pixels."""
        return bool(self.preserve_original_bg_checkbox.isChecked())

    # ------------------------------------------------------------------
    # Internal Slots
    # ------------------------------------------------------------------

    def _on_current_item_changed(
        self, current: QListWidgetItem | None, previous: QListWidgetItem | None
    ) -> None:
        del previous
        if self._syncing or current is None:
            return
        inst_id = current.data(Qt.ItemDataRole.UserRole)
        if isinstance(inst_id, str) and inst_id:
            self.active_instance_changed.emit(inst_id)

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        del item
        if self._syncing:
            return
        self.selection_changed.emit(self.selected_ids())

    def _emit_filter_sort(self, *_args: object) -> None:
        self.filter_sort_changed.emit(self.min_area(), self.sort_by())

    def _on_rename_clicked(self) -> None:
        inst_id = self.active_instance_id()
        if inst_id is None:
            return
        current_name = next(
            (inst.name for inst in self._instances if inst.instance_id == inst_id),
            "",
        )
        new_name, ok = QInputDialog.getText(
            self,
            "重新命名物件",
            "請輸入新的物件名稱：",
            text=current_name,
        )
        if ok and new_name.strip():
            self.rename_requested.emit(inst_id, new_name.strip())

    def _on_prompt_mode_btn_clicked(self, button: QPushButton) -> None:
        mode = button.property("prompt_mode")
        if isinstance(mode, str):
            self._prompt_mode = mode
            self.prompt_mode_changed.emit(mode)
