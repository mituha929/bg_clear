"""Offscreen GUI tests for M8-03 OptionalP2Dialog, Gemini T28 guardrails, and T25 stale guard."""

from __future__ import annotations

import hashlib
import sys
import threading
import uuid
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
from PySide6.QtWidgets import QLineEdit, QMessageBox

from bgtool.core.contracts import (
    CancellationToken,
    CropRect,
    DevicePreference,
    ImageDocument,
    Mask,
    ObjectInstance,
    OutputConfig,
    UnsupportedFormatPolicy,
)
from bgtool.core.instances import compute_bbox_from_alpha
from bgtool.gui import MainWindow, OptionalP2Dialog
from bgtool.models.gemini_helper import (
    GeminiAssistResult,
    GeminiSuggestedBox,
    GeminiUploadConsent,
)


class _LocalLoader:
    """Lightweight standalone ImageIOService for P2 GUI tests."""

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


class _NoopExporter:
    """Minimal ExportService double for MainWindow construction."""

    def export(
        self,
        document: ImageDocument,
        mask: Mask | None,
        config: OutputConfig,
        instances: tuple[ObjectInstance, ...] = (),
    ) -> tuple[tuple[Path, ...], Path | None]:
        del document, mask, config, instances
        return ((), None)


def _write_sample_png(path: Path, width: int = 40, height: int = 30) -> np.ndarray:
    arr = np.full((height, width, 4), (235, 235, 235, 255), dtype=np.uint8)
    arr[4:16, 6:18] = (210, 70, 50, 255)
    arr[10:26, 20:36] = (40, 120, 220, 255)
    Image.fromarray(arr, mode="RGBA").save(path, format="PNG", compress_level=0)
    return arr


def _make_instance(
    doc: ImageDocument,
    box: CropRect,
    *,
    inst_id: str,
    name: str,
    source_model: str = "sam2.1-hiera-tiny",
) -> ObjectInstance:
    mask_arr = np.zeros((doc.height, doc.width), dtype=np.uint8)
    mask_arr[box.y : box.y + box.height, box.x : box.x + box.width] = 255
    bbox = compute_bbox_from_alpha(mask_arr) or box
    return ObjectInstance(
        instance_id=inst_id,
        name=name,
        bbox=bbox,
        mask=Mask(data=mask_arr, source=source_model),
        source_model=source_model,
        quality_score=0.92,
        selected=True,
    )


class _StubP2Service:
    """Configurable test double for OptionalP2Service tracking worker threads."""

    def __init__(self) -> None:
        self.text_calls: list[tuple[str, float, int]] = []
        self.gemini_calls: list[tuple[str, GeminiUploadConsent | None, str | None, int]] = []
        self.box_calls: list[tuple[tuple[GeminiSuggestedBox, ...], int]] = []
        self.text_started = threading.Event()
        self.text_gate = threading.Event()
        self.use_text_gate = False
        self.ignore_cancel_token = False

    def segment_by_text(
        self,
        document: ImageDocument,
        text_prompt: str,
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
        device: DevicePreference = DevicePreference.AUTO,
        cancel_token: CancellationToken | None = None,
    ) -> tuple[ObjectInstance, ...]:
        del text_threshold, device
        self.text_calls.append(
            (text_prompt, box_threshold, threading.get_ident())
        )
        self.text_started.set()
        if self.use_text_gate:
            self.text_gate.wait(timeout=5.0)
        if not self.ignore_cancel_token and cancel_token is not None:
            cancel_token.raise_if_cancelled()

        box = CropRect(
            x=2,
            y=2,
            width=min(12, document.width - 2),
            height=min(10, document.height - 2),
        )
        return (
            _make_instance(
                document,
                box,
                inst_id="obj_text_01",
                name=f"{text_prompt} (01)",
            ),
        )

    def assist_with_gemini(
        self,
        document: ImageDocument,
        task_prompt: str,
        consent: GeminiUploadConsent | None,
        api_key: str | None = None,
        cancel_token: CancellationToken | None = None,
        client_factory: Any = None,
    ) -> GeminiAssistResult:
        del client_factory
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        self.gemini_calls.append(
            (task_prompt, consent, api_key, threading.get_ident())
        )
        box = CropRect(
            x=4,
            y=4,
            width=min(14, document.width - 4),
            height=min(12, document.height - 4),
        )
        return GeminiAssistResult(
            scene_type="studio_product",
            suggested_boxes=(GeminiSuggestedBox(label="cat", bbox=box),),
            review_notes=("注意邊緣毛髮細節", "建議確認底部陰影"),
            model_name="gemini-2.5-flash",
        )

    def segment_from_boxes(
        self,
        document: ImageDocument,
        boxes: Sequence[GeminiSuggestedBox],
        device: DevicePreference = DevicePreference.AUTO,
        cancel_token: CancellationToken | None = None,
    ) -> tuple[ObjectInstance, ...]:
        del device
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        box_tuple = tuple(boxes)
        self.box_calls.append((box_tuple, threading.get_ident()))
        return tuple(
            _make_instance(
                document,
                item.bbox,
                inst_id=f"obj_gemini_{idx:02d}",
                name=f"{item.label} ({idx:02d})",
            )
            for idx, item in enumerate(box_tuple, start=1)
        )


def test_t28_gemini_disabled_and_consent_guardrails(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    src = tmp_path / "scene.png"
    _write_sample_png(src, 40, 30)

    p2_service = _StubP2Service()
    win = MainWindow(
        loader=_LocalLoader(),
        exporter=_NoopExporter(),
        p2_service=p2_service,
    )
    qtbot.addWidget(win)

    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        win.load_image(src)
    doc = win.document()
    assert doc is not None
    rgba_before = doc.rgba.copy()

    dialog = win.open_optional_p2_dialog()
    assert isinstance(dialog, OptionalP2Dialog)

    # T28 defaults: Gemini disabled, run button disabled, password echo mode
    assert dialog.enable_gemini_checkbox.isChecked() is False
    assert dialog.run_gemini_btn.isEnabled() is False
    assert dialog.apply_boxes_btn.isEnabled() is False
    assert dialog.api_key_edit.echoMode() == QLineEdit.EchoMode.Password

    # Enabling checkbox unlocks button, but declining upload consent blocks backend call
    dialog.enable_gemini_checkbox.setChecked(True)
    assert dialog.run_gemini_btn.isEnabled() is True
    dialog.api_key_edit.setText("AIza-ephemeral-runtime-key")

    monkeypatch.setattr(dialog, "_prompt_upload_consent", lambda _doc, _p: False)
    dialog.run_gemini_btn.click()
    qtbot.wait(50)
    assert len(p2_service.gemini_calls) == 0

    # Verify QMessageBox consent modal displays filename, resolution, and purpose
    captured_prompts: list[tuple[str, str]] = []

    def _fake_question(_parent, title: str, text: str, *_args) -> QMessageBox.StandardButton:
        captured_prompts.append((title, text))
        return QMessageBox.StandardButton.Yes

    monkeypatch.undo()
    monkeypatch.setattr(QMessageBox, "question", _fake_question)

    main_tid = threading.get_ident()
    with qtbot.waitSignal(win.gemini_assist_finished, timeout=5000):
        dialog.run_gemini_btn.click()

    assert len(captured_prompts) == 1
    modal_text = captured_prompts[0][1]
    assert doc.source_path.name in modal_text
    assert f"{doc.width}×{doc.height}" in modal_text
    assert dialog.gemini_prompt_edit.text() in modal_text

    assert len(p2_service.gemini_calls) == 1
    _prompt, consent, key_sent, worker_tid = p2_service.gemini_calls[0]
    assert worker_tid != main_tid
    assert key_sent == "AIza-ephemeral-runtime-key"
    assert consent is not None
    assert consent.approved is True
    assert consent.cost_notice_acknowledged is True
    assert consent.document_id == doc.document_id
    assert consent.source_filename == doc.source_path.name

    # Result summary rendered & document RGB untouched
    summary_text = dialog.result_text_edit.toPlainText()
    assert "studio_product" in summary_text
    assert "注意邊緣毛髮細節" in summary_text
    assert "cat" in summary_text
    assert np.array_equal(doc.rgba, rgba_before)
    assert dialog.apply_boxes_btn.isEnabled() is True

    # Apply suggested boxes via local SAM 2 worker
    with qtbot.waitSignal(win.box_segment_finished, timeout=5000):
        dialog.apply_boxes_btn.click()

    assert len(p2_service.box_calls) == 1
    assert p2_service.box_calls[0][1] != main_tid
    assert len(win.instances()) == 1
    assert win.instances()[0].name == "cat (01)"
    assert win.composed_mask() is not None


def test_local_text_segmentation_async_and_t25_stale_guard(
    qtbot, tmp_path: Path
) -> None:
    doc_a_path = tmp_path / "doc_a.png"
    doc_b_path = tmp_path / "doc_b.png"
    _write_sample_png(doc_a_path, 40, 30)
    _write_sample_png(doc_b_path, 28, 22)

    p2_service = _StubP2Service()
    win = MainWindow(
        loader=_LocalLoader(),
        exporter=_NoopExporter(),
        p2_service=p2_service,
    )
    qtbot.addWidget(win)

    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        win.load_image(doc_a_path)
    doc_a = win.document()
    assert doc_a is not None

    main_tid = threading.get_ident()
    with qtbot.waitSignal(win.text_segment_finished, timeout=5000):
        job_id = win.run_text_segmentation("cat", 0.30)
    assert job_id is not None
    assert len(p2_service.text_calls) == 1
    assert p2_service.text_calls[0][0] == "cat"
    assert p2_service.text_calls[0][1] == 0.30
    assert p2_service.text_calls[0][2] != main_tid
    assert len(win.instances()) == 1
    assert win.composed_mask() is not None

    # Running again dedupes instance IDs cleanly
    with qtbot.waitSignal(win.text_segment_finished, timeout=5000):
        win.run_text_segmentation("jar", 0.35)
    assert len(win.instances()) == 2
    assert len({inst.instance_id for inst in win.instances()}) == 2

    # T25: switch from doc A to doc B while slow _TextSegmentWorker ignores cancel
    p2_service.use_text_gate = True
    p2_service.ignore_cancel_token = True
    p2_service.text_started.clear()
    p2_service.text_gate.clear()

    win.run_text_segmentation("person", 0.40)
    assert p2_service.text_started.wait(timeout=2.0)

    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        win.load_image(doc_b_path)
    doc_b = win.document()
    assert doc_b is not None and doc_b.document_id != doc_a.document_id
    assert win.instances() == ()

    # Release stale worker for doc A and verify doc B stays clean
    p2_service.text_gate.set()
    qtbot.wait(150)

    assert win.document() is doc_b
    assert win.instances() == ()
    assert win.composed_mask() is None


def test_p2_lazy_registry_registers_grounding_dino_without_init_bloat(
    qtbot,
) -> None:
    win = MainWindow(loader=_LocalLoader(), exporter=_NoopExporter())
    qtbot.addWidget(win)
    assert "torch" not in sys.modules
    assert "rembg" not in sys.modules

    registry = win._build_default_registry()
    info = registry.get_info("grounding-dino-tiny")
    assert info.model_id == "grounding-dino-tiny"
    assert info.is_optional_p2 is True
