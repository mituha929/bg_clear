"""Optional P2 dialog for local text-grounded segmentation and opt-in Gemini assist."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from bgtool.core.contracts import ImageDocument
from bgtool.models.gemini_helper import (
    GeminiAssistResult,
    GeminiSuggestedBox,
    GeminiUploadConsent,
)


class OptionalP2Dialog(QDialog):
    """Dialog separating offline Grounding DINO + SAM 2 from opt-in Gemini cloud assist."""

    local_text_segment_requested = Signal(str, float)
    gemini_assist_requested = Signal(str, object, str)
    gemini_apply_boxes_requested = Signal(object)

    def __init__(
        self,
        document: ImageDocument | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._document: ImageDocument | None = None
        self._running: bool = False
        self._last_suggested_boxes: tuple[GeminiSuggestedBox, ...] = ()

        self.setWindowTitle("選用進階工具：本地文字偵測與 Gemini 雲端輔助 (P2)")
        self.resize(560, 580)

        self._build_ui()
        self._connect_signals()
        self.set_document(document)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        self.doc_info_label = QLabel("目前圖片：尚未載入", self)
        root.addWidget(self.doc_info_label)

        # Section 1: Local offline Grounding DINO + SAM 2.1
        local_group = QGroupBox(
            "本地文字偵測與分割 (Grounding DINO + SAM 2.1)", self
        )
        local_layout = QVBoxLayout(local_group)

        local_notice = QLabel(
            "完全在本機離線執行，不會上傳圖片或消耗 API 費用",
            local_group,
        )
        local_notice.setWordWrap(True)
        local_notice.setStyleSheet("color: #2e7d32; font-weight: bold;")
        local_layout.addWidget(local_notice)

        local_form = QFormLayout()
        self.text_prompt_edit = QLineEdit(local_group)
        self.text_prompt_edit.setPlaceholderText("例如：cat, jar, person")
        local_form.addRow("物件文字提示：", self.text_prompt_edit)

        self.box_threshold_spin = QDoubleSpinBox(local_group)
        self.box_threshold_spin.setRange(0.10, 0.90)
        self.box_threshold_spin.setSingleStep(0.05)
        self.box_threshold_spin.setDecimals(2)
        self.box_threshold_spin.setValue(0.30)
        local_form.addRow("偵測信心門檻：", self.box_threshold_spin)
        local_layout.addLayout(local_form)

        self.run_text_seg_btn = QPushButton(
            "本地文字偵測並以 SAM 2 分割", local_group
        )
        local_layout.addWidget(self.run_text_seg_btn)
        root.addWidget(local_group)

        # Section 2: Optional Gemini Cloud Assist (disabled by default)
        cloud_group = QGroupBox("選用 Gemini 雲端輔助（預設關閉）", self)
        cloud_layout = QVBoxLayout(cloud_group)

        self.enable_gemini_checkbox = QCheckBox(
            "啟用選用 Gemini 雲端輔助（預設關閉）", cloud_group
        )
        self.enable_gemini_checkbox.setChecked(False)
        cloud_layout.addWidget(self.enable_gemini_checkbox)

        cloud_form = QFormLayout()
        self.api_key_edit = QLineEdit(cloud_group)
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText(
            "請輸入執行期 GEMINI_API_KEY（不寫入檔案或 Git）"
        )
        cloud_form.addRow("API Key：", self.api_key_edit)

        self.gemini_prompt_edit = QLineEdit(cloud_group)
        self.gemini_prompt_edit.setText(
            "分析圖片類型、建議主要前景物件邊界框與去背複核建議"
        )
        cloud_form.addRow("分析指示：", self.gemini_prompt_edit)
        cloud_layout.addLayout(cloud_form)

        self.key_privacy_label = QLabel(
            "金鑰僅留存於本次記憶體，絕不寫入設定檔或 Git；"
            "圖片僅用於輔助辨識與複核，絕不重繪或替換原圖 RGB。",
            cloud_group,
        )
        self.key_privacy_label.setWordWrap(True)
        self.key_privacy_label.setStyleSheet("color: #555555;")
        cloud_layout.addWidget(self.key_privacy_label)

        cloud_btn_row = QHBoxLayout()
        self.run_gemini_btn = QPushButton(
            "執行雲端輔助（需先確認上傳與費用）", cloud_group
        )
        self.run_gemini_btn.setEnabled(False)
        self.apply_boxes_btn = QPushButton(
            "以建議邊界框執行本地 SAM 2 分割", cloud_group
        )
        self.apply_boxes_btn.setEnabled(False)
        cloud_btn_row.addWidget(self.run_gemini_btn)
        cloud_btn_row.addWidget(self.apply_boxes_btn)
        cloud_layout.addLayout(cloud_btn_row)
        root.addWidget(cloud_group)

        # Result summary area
        result_group = QGroupBox("分析結果與狀態", self)
        result_layout = QVBoxLayout(result_group)
        self.status_label = QLabel("就緒", result_group)
        self.status_label.setWordWrap(True)
        result_layout.addWidget(self.status_label)

        self.result_text_edit = QTextEdit(result_group)
        self.result_text_edit.setReadOnly(True)
        result_layout.addWidget(self.result_text_edit)
        root.addWidget(result_group, 1)

        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        button_box.rejected.connect(self.close)
        root.addWidget(button_box)

    def _connect_signals(self) -> None:
        self.enable_gemini_checkbox.toggled.connect(self._on_gemini_toggled)
        self.run_text_seg_btn.clicked.connect(self._on_run_text_clicked)
        self.run_gemini_btn.clicked.connect(self._on_run_gemini_clicked)
        self.apply_boxes_btn.clicked.connect(self._on_apply_boxes_clicked)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_document(self, document: ImageDocument | None) -> None:
        """Bind active ImageDocument and reset stale Gemini suggestions on switch."""
        prev_id = self._document.document_id if self._document is not None else None
        new_id = document.document_id if document is not None else None
        self._document = document

        if document is None:
            self.doc_info_label.setText("目前圖片：尚未載入")
        else:
            self.doc_info_label.setText(
                f"目前圖片：{document.source_path.name} ({document.width}×{document.height})"
            )

        if document is None or new_id != prev_id:
            self._last_suggested_boxes = ()
            self.result_text_edit.clear()

        self._update_button_states()

    def set_running(self, running: bool) -> None:
        """Enable or disable execution controls while a P2 worker is active."""
        self._running = bool(running)
        self._update_button_states()

    def set_status(self, message: str) -> None:
        """Update the dialog status summary label."""
        self.status_label.setText(message)

    def show_gemini_result(self, result: GeminiAssistResult) -> None:
        """Render GeminiAssistResult summary and enable box-to-SAM2 if boxes exist."""
        self._last_suggested_boxes = tuple(result.suggested_boxes)
        lines: list[str] = [
            f"模型：{result.model_name}",
            f"場景類型：{result.scene_type or '未提供'}",
            "",
            f"建議物件邊界框（共 {len(result.suggested_boxes)} 個）：",
        ]
        if result.suggested_boxes:
            for idx, box in enumerate(result.suggested_boxes, start=1):
                r = box.bbox
                lines.append(
                    f"  {idx}. {box.label} — [x={r.x}, y={r.y}, w={r.width}, h={r.height}]"
                )
        else:
            lines.append("  （無建議邊界框）")

        lines.append("")
        lines.append("複核建議：")
        if result.review_notes:
            for note in result.review_notes:
                lines.append(f"  • {note}")
        else:
            lines.append("  （無）")

        if result.warnings:
            lines.append("")
            lines.append("警告：")
            for warn in result.warnings:
                lines.append(f"  ⚠ [{warn.code}] {warn.message}")

        self.result_text_edit.setPlainText("\n".join(lines))
        self.status_label.setText(
            "Gemini 輔助分析完成（僅輔助辨識與複核，未更動原圖 RGB）"
        )
        self._update_button_states()

    def confirm_cloud_upload(
        self, document: ImageDocument, purpose: str
    ) -> GeminiUploadConsent | None:
        """Prompt explicit modal consent before any Gemini preview upload."""
        if not self._prompt_upload_consent(document, purpose):
            return None
        return GeminiUploadConsent(
            document_id=document.document_id,
            source_filename=document.source_path.name,
            purpose=purpose,
            approved=True,
            cost_notice_acknowledged=True,
        )

    def _prompt_upload_consent(self, document: ImageDocument, purpose: str) -> bool:
        """Show modal QMessageBox displaying filename, resolution, purpose, and cost warning."""
        message = (
            f"檔案名稱：{document.source_path.name}\n"
            f"圖片解析度：{document.width}×{document.height}\n"
            f"分析用途：{purpose}\n\n"
            "將縮放預覽圖上傳至 Google Gemini API 進行分析（可能產生 API 費用）；"
            "絕不會生成替代去背圖或更動原圖 RGB。是否確定上傳？"
        )
        answer = QMessageBox.question(
            self,
            "雲端上傳與費用確認",
            message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    # ------------------------------------------------------------------
    # Slots & Internal Helpers
    # ------------------------------------------------------------------

    def _update_button_states(self) -> None:
        idle = not self._running
        self.run_text_seg_btn.setEnabled(idle)
        self.enable_gemini_checkbox.setEnabled(idle)
        self.run_gemini_btn.setEnabled(
            idle and self.enable_gemini_checkbox.isChecked()
        )
        self.apply_boxes_btn.setEnabled(
            idle
            and self._document is not None
            and bool(self._last_suggested_boxes)
        )

    def _on_gemini_toggled(self, checked: bool) -> None:
        del checked
        self._update_button_states()

    def _on_run_text_clicked(self) -> None:
        if self._document is None:
            self.status_label.setText("請先載入圖片再執行文字偵測與分割")
            return
        prompt = self.text_prompt_edit.text().strip()
        if not prompt:
            self.status_label.setText("請輸入物件文字提示（例如：cat, jar）")
            return
        threshold = float(self.box_threshold_spin.value())
        self.status_label.setText(f"正在本機執行文字偵測與分割：{prompt}...")
        self.local_text_segment_requested.emit(prompt, threshold)

    def _on_run_gemini_clicked(self) -> None:
        if self._document is None:
            self.status_label.setText("請先載入圖片再執行雲端輔助")
            return
        if not self.enable_gemini_checkbox.isChecked():
            self.status_label.setText("選用 Gemini 雲端輔助目前為關閉狀態")
            return
        purpose = (
            self.gemini_prompt_edit.text().strip()
            or "分析圖片類型、建議主要前景物件邊界框與去背複核建議"
        )
        consent = self.confirm_cloud_upload(self._document, purpose)
        if consent is None:
            self.status_label.setText("已取消雲端上傳（未取得上傳與費用同意）")
            return
        api_key = self.api_key_edit.text().strip()
        self.status_label.setText("正在執行 Gemini 雲端輔助分析...")
        self.gemini_assist_requested.emit(purpose, consent, api_key)

    def _on_apply_boxes_clicked(self) -> None:
        if self._document is None or not self._last_suggested_boxes:
            return
        self.status_label.setText("正在以建議邊界框執行本地 SAM 2 分割...")
        self.gemini_apply_boxes_requested.emit(self._last_suggested_boxes)
