"""Batch processing queue, configuration, live progress, and review panel."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from bgtool.core.contracts import JobStatus, MultiObjectOutputMode
from bgtool.services.batch_service import BatchItemState, BatchSummary

_STATUS_BADGES: dict[JobStatus, tuple[str, str, str]] = {
    JobStatus.PENDING: ("待處理", "#455a64", "#eceff1"),
    JobStatus.RUNNING: ("處理中", "#1565c0", "#e3f2fd"),
    JobStatus.CANCELLING: ("取消中", "#ef6c00", "#fff3e0"),
    JobStatus.SUCCESS: ("成功", "#2e7d32", "#e8f5e9"),
    JobStatus.NEEDS_REVIEW: ("需複核", "#e65100", "#fff3e0"),
    JobStatus.FAILED: ("失敗", "#c62828", "#ffebee"),
    JobStatus.CANCELLED: ("已取消", "#616161", "#f5f5f5"),
}

_TERMINAL_STATUSES = frozenset(
    {
        JobStatus.SUCCESS,
        JobStatus.NEEDS_REVIEW,
        JobStatus.FAILED,
        JobStatus.CANCELLED,
    }
)


def _canonical_key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(str(Path(path).resolve(strict=False))))


class BatchPanel(QWidget):
    """Queue management, batch options, live status table, and review trigger."""

    add_files_requested = Signal()
    add_folder_requested = Signal()
    start_requested = Signal()
    cancel_requested = Signal()
    retry_requested = Signal()
    open_for_review_requested = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._running: bool = False
        self._last_summary: BatchSummary | None = None

        self._build_ui()
        self._connect_signals()
        self.set_summary(None)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        # 1. Queue Controls & Table
        queue_group = QGroupBox("批次處理佇列", self)
        queue_layout = QVBoxLayout(queue_group)

        btn_row1 = QHBoxLayout()
        self.add_files_btn = QPushButton("匯入多張圖片", queue_group)
        self.add_folder_btn = QPushButton("匯入資料夾", queue_group)
        btn_row1.addWidget(self.add_files_btn)
        btn_row1.addWidget(self.add_folder_btn)
        queue_layout.addLayout(btn_row1)

        btn_row2 = QHBoxLayout()
        self.remove_selected_btn = QPushButton("移除選取", queue_group)
        self.clear_btn = QPushButton("清空佇列", queue_group)
        btn_row2.addWidget(self.remove_selected_btn)
        btn_row2.addWidget(self.clear_btn)
        queue_layout.addLayout(btn_row2)

        self.queue_table = QTableWidget(0, 4, queue_group)
        self.queue_table.setHorizontalHeaderLabels(
            ["檔名", "狀態", "耗時", "輸出 / 訊息"]
        )
        self.queue_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.queue_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.queue_table.horizontalHeader().setStretchLastSection(True)
        self.queue_table.setMinimumHeight(160)
        queue_layout.addWidget(self.queue_table)

        root.addWidget(queue_group)

        # 2. Output Directory & Batch Options
        opt_group = QGroupBox("輸出目錄與批次設定", self)
        opt_layout = QVBoxLayout(opt_group)

        dir_row = QHBoxLayout()
        self.output_dir_edit = QLineEdit(opt_group)
        self.output_dir_edit.setPlaceholderText("請選擇輸出資料夾...")
        self.browse_output_btn = QPushButton("瀏覽...", opt_group)
        dir_row.addWidget(self.output_dir_edit, 1)
        dir_row.addWidget(self.browse_output_btn)
        opt_layout.addLayout(dir_row)

        opt_form = QFormLayout()
        self.multi_object_mode_combo = QComboBox(opt_group)
        self.multi_object_mode_combo.addItem(
            "A：保留所有物件", MultiObjectOutputMode.KEEP_ALL
        )
        self.multi_object_mode_combo.addItem(
            "C：各物件獨立輸出 PNG", MultiObjectOutputMode.EXPORT_INDIVIDUAL
        )
        opt_form.addRow("物件輸出：", self.multi_object_mode_combo)
        opt_layout.addLayout(opt_form)

        self.apply_crop_checkbox = QCheckBox(
            "套用目前裁切矩形 (固定像素對齊)", opt_group
        )
        self.apply_crop_checkbox.setChecked(False)
        opt_layout.addWidget(self.apply_crop_checkbox)

        self.skip_review_export_checkbox = QCheckBox(
            "低信心項目跳過匯出", opt_group
        )
        self.skip_review_export_checkbox.setChecked(False)
        opt_layout.addWidget(self.skip_review_export_checkbox)

        self.write_manifest_checkbox = QCheckBox(
            "輸出批次摘要 (batch_summary.json)", opt_group
        )
        self.write_manifest_checkbox.setChecked(True)
        opt_layout.addWidget(self.write_manifest_checkbox)

        root.addWidget(opt_group)

        # 3. Execution & Review Controls
        exec_group = QGroupBox("執行與複核", self)
        exec_layout = QVBoxLayout(exec_group)

        run_row = QHBoxLayout()
        self.start_btn = QPushButton("開始批次處理", exec_group)
        self.cancel_btn = QPushButton("取消批次", exec_group)
        self.cancel_btn.setEnabled(False)
        run_row.addWidget(self.start_btn)
        run_row.addWidget(self.cancel_btn)
        exec_layout.addLayout(run_row)

        rev_row = QHBoxLayout()
        self.retry_failed_btn = QPushButton("重試失敗項目", exec_group)
        self.retry_failed_btn.setEnabled(False)
        self.open_review_btn = QPushButton("載入選取項目進行複核", exec_group)
        rev_row.addWidget(self.retry_failed_btn)
        rev_row.addWidget(self.open_review_btn)
        exec_layout.addLayout(rev_row)

        self.progress_bar = QProgressBar(exec_group)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        exec_layout.addWidget(self.progress_bar)

        self.summary_label = QLabel("", exec_group)
        self.summary_label.setWordWrap(True)
        exec_layout.addWidget(self.summary_label)

        root.addWidget(exec_group)
        root.addStretch(1)

    def _connect_signals(self) -> None:
        self.add_files_btn.clicked.connect(self.add_files_requested.emit)
        self.add_folder_btn.clicked.connect(self.add_folder_requested.emit)
        self.remove_selected_btn.clicked.connect(self.remove_selected)
        self.clear_btn.clicked.connect(self.clear_queue)
        self.browse_output_btn.clicked.connect(self._on_browse_output)

        self.start_btn.clicked.connect(self.start_requested.emit)
        self.cancel_btn.clicked.connect(self.cancel_requested.emit)
        self.retry_failed_btn.clicked.connect(self.retry_requested.emit)
        self.open_review_btn.clicked.connect(self._on_open_review_clicked)
        self.queue_table.itemDoubleClicked.connect(self._on_row_double_clicked)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_paths(self, paths: Sequence[Path]) -> tuple[Path, ...]:
        """Append unique canonical paths to queue_table while preserving order."""
        existing_keys = {_canonical_key(p) for p in self.queued_paths()}
        added: list[Path] = []
        for raw in paths:
            p = Path(raw)
            key = _canonical_key(p)
            if key in existing_keys:
                continue
            existing_keys.add(key)
            added.append(p)
            self._append_row(p)
        self._refresh_counts_from_table()
        return tuple(added)

    def remove_selected(self) -> None:
        """Remove currently selected rows from the batch queue."""
        selected_rows = sorted(
            {idx.row() for idx in self.queue_table.selectedIndexes()},
            reverse=True,
        )
        for row in selected_rows:
            self.queue_table.removeRow(row)
        self._refresh_counts_from_table()

    def clear_queue(self) -> None:
        """Remove all rows and reset batch summary state."""
        self.queue_table.setRowCount(0)
        self.set_summary(None)

    def queued_paths(self) -> tuple[Path, ...]:
        """Return ordered source Paths currently in the queue."""
        out: list[Path] = []
        for row in range(self.queue_table.rowCount()):
            item = self.queue_table.item(row, 0)
            if item is not None:
                val = item.data(Qt.ItemDataRole.UserRole)
                if isinstance(val, Path):
                    out.append(val)
                elif isinstance(val, str) and val:
                    out.append(Path(val))
        return tuple(out)

    def output_dir(self) -> Path | None:
        """Return configured batch output directory, or None if blank."""
        text = self.output_dir_edit.text().strip()
        return Path(text) if text else None

    def set_output_dir(self, path: Path | str | None) -> None:
        """Set the output directory text field."""
        self.output_dir_edit.setText("" if path is None else str(path))

    def apply_crop_enabled(self) -> bool:
        """Return whether the shared CropPanel rectangle should be applied."""
        return bool(self.apply_crop_checkbox.isChecked())

    def multi_object_mode(self) -> MultiObjectOutputMode:
        """Return selected batch MultiObjectOutputMode."""
        val = self.multi_object_mode_combo.currentData()
        if isinstance(val, MultiObjectOutputMode):
            return val
        if isinstance(val, str):
            try:
                return MultiObjectOutputMode(val)
            except ValueError:
                pass
        return MultiObjectOutputMode.KEEP_ALL

    def skip_export_on_needs_review(self) -> bool:
        """Return whether low-confidence / needs_review items skip export."""
        return bool(self.skip_review_export_checkbox.isChecked())

    def write_manifest(self) -> bool:
        """Return whether batch_summary.json should be written."""
        return bool(self.write_manifest_checkbox.isChecked())

    def selected_item_path(self) -> Path | None:
        """Return the source Path of the currently selected queue row, if any."""
        row = self.queue_table.currentRow()
        if row < 0:
            selected = self.queue_table.selectedIndexes()
            if selected:
                row = selected[0].row()
        if row < 0:
            return None
        item = self.queue_table.item(row, 0)
        if item is None:
            return None
        val = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(val, Path):
            return val
        return Path(val) if isinstance(val, str) and val else None

    def set_running(self, running: bool) -> None:
        """Toggle UI controls while a batch worker is running."""
        self._running = bool(running)
        idle = not self._running
        self.add_files_btn.setEnabled(idle)
        self.add_folder_btn.setEnabled(idle)
        self.remove_selected_btn.setEnabled(idle)
        self.clear_btn.setEnabled(idle)
        self.start_btn.setEnabled(idle)
        self.cancel_btn.setEnabled(self._running)

        can_retry = (
            idle
            and self._last_summary is not None
            and (self._last_summary.failed + self._last_summary.cancelled) > 0
        )
        self.retry_failed_btn.setEnabled(can_retry)

    def reset_statuses_for_run(self, paths: Sequence[Path] | None = None) -> None:
        """Reset all (or specified) queue rows to PENDING before starting a run."""
        target_keys = (
            {_canonical_key(p) for p in paths} if paths is not None else None
        )
        for row in range(self.queue_table.rowCount()):
            item0 = self.queue_table.item(row, 0)
            if item0 is None:
                continue
            row_path = item0.data(Qt.ItemDataRole.UserRole)
            if target_keys is not None and isinstance(row_path, Path):
                if _canonical_key(row_path) not in target_keys:
                    continue
            self._apply_row_status(row, JobStatus.PENDING, "-", "")
        self.progress_bar.setValue(0)
        self._refresh_counts_from_table()

    def update_item_state(
        self, index: int, total: int, state: BatchItemState
    ) -> None:
        """Update queue_table row, progress_bar, and live summary from BatchItemState."""
        row = index if 0 <= index < self.queue_table.rowCount() else -1
        if row < 0:
            target_key = _canonical_key(state.source_path)
            for r in range(self.queue_table.rowCount()):
                item0 = self.queue_table.item(r, 0)
                if item0 is not None:
                    p = item0.data(Qt.ItemDataRole.UserRole)
                    if isinstance(p, Path) and _canonical_key(p) == target_key:
                        row = r
                        break

        if row >= 0:
            elapsed_txt = (
                f"{state.elapsed_seconds:.2f} s"
                if state.status in _TERMINAL_STATUSES
                and state.status != JobStatus.CANCELLED
                else "-"
            )
            detail = self._format_state_detail(state)
            self._apply_row_status(row, state.status, elapsed_txt, detail)

        denom = max(1, int(total), self.queue_table.rowCount())
        finished = self._count_terminal_rows()
        pct = min(100, int(round(100.0 * float(finished) / float(denom))))
        self.progress_bar.setValue(pct)
        self._refresh_counts_from_table()

    def set_summary(self, summary: BatchSummary | None) -> None:
        """Update summary_label, progress_bar, and retry button from BatchSummary."""
        self._last_summary = summary
        if summary is None:
            total = self.queue_table.rowCount()
            self.summary_label.setText(
                f"總計 {total} · 成功 0 · 需複核 0 · 失敗 0 · 取消 0"
            )
            self.progress_bar.setValue(0)
            self.retry_failed_btn.setEnabled(False)
            return

        self.summary_label.setText(
            f"總計 {summary.total} · 成功 {summary.succeeded} · "
            f"需複核 {summary.needs_review} · 失敗 {summary.failed} · "
            f"取消 {summary.cancelled}"
        )
        if summary.total > 0:
            done = (
                summary.succeeded
                + summary.needs_review
                + summary.failed
                + summary.cancelled
            )
            self.progress_bar.setValue(
                min(100, int(round(100.0 * float(done) / float(summary.total))))
            )
        can_retry = (not self._running) and (
            summary.failed + summary.cancelled > 0
        )
        self.retry_failed_btn.setEnabled(can_retry)

    # ------------------------------------------------------------------
    # Internal Helpers & Slots
    # ------------------------------------------------------------------

    def _append_row(self, path: Path) -> None:
        row = self.queue_table.rowCount()
        self.queue_table.insertRow(row)

        name_item = QTableWidgetItem(path.name)
        name_item.setData(Qt.ItemDataRole.UserRole, path)
        name_item.setToolTip(str(path))
        self.queue_table.setItem(row, 0, name_item)

        self.queue_table.setItem(row, 1, QTableWidgetItem(""))
        self.queue_table.setItem(row, 2, QTableWidgetItem("-"))
        self.queue_table.setItem(row, 3, QTableWidgetItem(""))
        self._apply_row_status(row, JobStatus.PENDING, "-", "")

    def _apply_row_status(
        self,
        row: int,
        status: JobStatus,
        elapsed_txt: str,
        detail_txt: str,
    ) -> None:
        label, fg_hex, bg_hex = _STATUS_BADGES.get(
            status, (status.value, "#333333", "#ffffff")
        )
        status_item = self.queue_table.item(row, 1)
        if status_item is None:
            status_item = QTableWidgetItem()
            self.queue_table.setItem(row, 1, status_item)
        status_item.setText(label)
        status_item.setData(Qt.ItemDataRole.UserRole, status.value)
        status_item.setForeground(QBrush(QColor(fg_hex)))
        status_item.setBackground(QBrush(QColor(bg_hex)))

        elapsed_item = self.queue_table.item(row, 2)
        if elapsed_item is None:
            elapsed_item = QTableWidgetItem()
            self.queue_table.setItem(row, 2, elapsed_item)
        elapsed_item.setText(elapsed_txt)

        detail_item = self.queue_table.item(row, 3)
        if detail_item is None:
            detail_item = QTableWidgetItem()
            self.queue_table.setItem(row, 3, detail_item)
        detail_item.setText(detail_txt)
        if detail_txt:
            detail_item.setToolTip(detail_txt)

    @staticmethod
    def _format_state_detail(state: BatchItemState) -> str:
        if state.status == JobStatus.FAILED:
            prefix = f"[{state.error_code}] " if state.error_code else ""
            return f"{prefix}{state.error_message or '處理失敗'}"
        if state.status == JobStatus.CANCELLED:
            return state.error_message or "已取消"
        if state.output_paths:
            names = ", ".join(p.name for p in state.output_paths)
            if state.needs_review:
                return f"⚠ 需複核 · {names}"
            return names
        if state.needs_review:
            warn = "; ".join(w.message for w in state.warnings)
            return f"⚠ 需複核（未匯出）{': ' + warn if warn else ''}"
        return ""

    def _count_terminal_rows(self) -> int:
        count = 0
        for row in range(self.queue_table.rowCount()):
            item = self.queue_table.item(row, 1)
            if item is None:
                continue
            val = item.data(Qt.ItemDataRole.UserRole)
            if isinstance(val, str):
                try:
                    st = JobStatus(val)
                except ValueError:
                    continue
                if st in _TERMINAL_STATUSES:
                    count += 1
        return count

    def _refresh_counts_from_table(self) -> None:
        total = self.queue_table.rowCount()
        counts = {
            JobStatus.SUCCESS: 0,
            JobStatus.NEEDS_REVIEW: 0,
            JobStatus.FAILED: 0,
            JobStatus.CANCELLED: 0,
        }
        for row in range(total):
            item = self.queue_table.item(row, 1)
            if item is None:
                continue
            val = item.data(Qt.ItemDataRole.UserRole)
            if isinstance(val, str):
                try:
                    st = JobStatus(val)
                except ValueError:
                    continue
                if st in counts:
                    counts[st] += 1
        self.summary_label.setText(
            f"總計 {total} · 成功 {counts[JobStatus.SUCCESS]} · "
            f"需複核 {counts[JobStatus.NEEDS_REVIEW]} · "
            f"失敗 {counts[JobStatus.FAILED]} · "
            f"取消 {counts[JobStatus.CANCELLED]}"
        )

    def _on_browse_output(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "選擇批次輸出資料夾",
            self.output_dir_edit.text().strip(),
        )
        if chosen:
            self.set_output_dir(chosen)

    def _on_open_review_clicked(self) -> None:
        path = self.selected_item_path()
        if path is not None:
            self.open_for_review_requested.emit(path)

    def _on_row_double_clicked(self, item: QTableWidgetItem) -> None:
        row = item.row()
        item0 = self.queue_table.item(row, 0)
        if item0 is None:
            return
        val = item0.data(Qt.ItemDataRole.UserRole)
        if isinstance(val, Path):
            self.open_for_review_requested.emit(val)
        elif isinstance(val, str) and val:
            self.open_for_review_requested.emit(Path(val))
