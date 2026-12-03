"""Unit tests for Gemini guardrails and OptionalP2Service (T28)."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from bgtool.core.contracts import (
    BgToolError,
    CancellationToken,
    CropRect,
    DevicePreference,
    ImageDocument,
    JobCancelledError,
    Mask,
    ModelCapability,
    ModelInferenceError,
    ModelInfo,
    ModelNotAvailableError,
    ObjectInstance,
    WarningLevel,
)
from bgtool.models.gemini_helper import (
    GeminiAssistantAdapter,
    GeminiConfig,
    GeminiSuggestedBox,
    GeminiUploadConsent,
    parse_gemini_box_2d,
    redact_secret,
)
from bgtool.models.registry import ModelRegistry
from bgtool.services.batch_service import BatchCancellationToken
from bgtool.services.optional_p2_service import OptionalP2Service


def _make_doc(tmp_path: Path, width: int = 200, height: int = 100) -> ImageDocument:
    rng = np.random.default_rng(28)
    rgba = rng.integers(0, 256, size=(height, width, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    rgba[:10, :10, 3] = 100
    return ImageDocument(
        document_id="doc-gemini-1",
        version=1,
        source_path=tmp_path / "scene.png",
        source_sha256="d" * 64,
        width=width,
        height=height,
        rgba=rgba,
        original_alpha=rgba[:, :, 3].copy(),
        had_alpha=True,
        color_mode="RGBA",
    )


def _valid_consent(doc: ImageDocument) -> GeminiUploadConsent:
    return GeminiUploadConsent(
        document_id=doc.document_id,
        source_filename=doc.source_path.name,
        purpose="Locate target object boxes",
        approved=True,
        cost_notice_acknowledged=True,
    )


def test_qt_is_not_imported_by_gemini_or_optional_p2() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, bgtool.models.gemini_helper, bgtool.services.optional_p2_service; "
            "assert not any(m.startswith('PySide6') for m in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_t28_disabled_by_default_blocks_before_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-fake-key-123456")
    doc = _make_doc(tmp_path)
    adapter = GeminiAssistantAdapter()
    assert adapter.config.enabled is False

    calls = 0

    def _fail_factory(_key: str) -> Any:
        nonlocal calls
        calls += 1
        raise AssertionError("client_factory must never be called when disabled")

    with pytest.raises(ModelNotAvailableError):
        adapter.analyze_with_consent(
            doc,
            "find cup",
            _valid_consent(doc),
            api_key="AIza-fake-key-123456",
            client_factory=_fail_factory,
        )
    assert calls == 0


def test_t28_missing_key_and_invalid_consents_block_before_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    doc = _make_doc(tmp_path)
    adapter = GeminiAssistantAdapter(GeminiConfig(enabled=True))

    calls = 0

    def _never_factory(_key: str) -> Any:
        nonlocal calls
        calls += 1
        raise AssertionError("client_factory must not be invoked on failed guardrails")

    # Consent violations -> CLOUD_CONSENT_REQUIRED
    bad_consents = [
        None,
        GeminiUploadConsent(doc.document_id, "scene.png", "p", approved=False, cost_notice_acknowledged=True),
        GeminiUploadConsent(doc.document_id, "scene.png", "p", approved=True, cost_notice_acknowledged=False),
        GeminiUploadConsent("other-doc-id", "scene.png", "p", approved=True, cost_notice_acknowledged=True),
    ]
    for bad in bad_consents:
        with pytest.raises(BgToolError) as exc_info:
            adapter.analyze_with_consent(
                doc, "find cup", bad, api_key="fake-key", client_factory=_never_factory
            )
        assert exc_info.value.error_code == "CLOUD_CONSENT_REQUIRED"

    # Missing runtime API key -> ModelNotAvailableError
    with pytest.raises(ModelNotAvailableError):
        adapter.analyze_with_consent(
            doc,
            "find cup",
            _valid_consent(doc),
            api_key=None,
            client_factory=_never_factory,
        )
    assert calls == 0


def test_secret_redaction_in_error_messages(tmp_path: Path) -> None:
    secret = "AIzaSySecretFakeKey_987654321"
    assert redact_secret(f"Bad request with key={secret}!", secret) == "Bad request with key=[REDACTED]!"

    doc = _make_doc(tmp_path)
    adapter = GeminiAssistantAdapter(GeminiConfig(enabled=True))

    class _ExplodingModels:
        def generate_content(self, **_kwargs: Any) -> Any:
            raise RuntimeError(f"HTTP 403 rejected api_key={secret} on endpoint")

    def _factory(_key: str) -> Any:
        return SimpleNamespace(models=_ExplodingModels())

    with pytest.raises(ModelInferenceError) as exc_info:
        adapter.analyze_with_consent(
            doc,
            "find object",
            _valid_consent(doc),
            api_key=secret,
            client_factory=_factory,
        )
    msg = str(exc_info.value)
    assert secret not in msg
    assert "[REDACTED]" in msg
    assert exc_info.value.__cause__ is None


def test_timeout_and_cancellation(tmp_path: Path) -> None:
    doc = _make_doc(tmp_path)

    class _SlowModels:
        def generate_content(self, **_kwargs: Any) -> Any:
            time.sleep(0.5)
            return SimpleNamespace(text="{}")

    # Timeout
    adapter = GeminiAssistantAdapter(GeminiConfig(enabled=True, timeout_seconds=0.1))
    with pytest.raises(ModelInferenceError, match="逾時"):
        adapter.analyze_with_consent(
            doc,
            "find cup",
            _valid_consent(doc),
            api_key="fake-key-timeout",
            client_factory=lambda _k: SimpleNamespace(models=_SlowModels()),
        )

    # Cooperative cancellation during slow call
    token = BatchCancellationToken()
    adapter_long = GeminiAssistantAdapter(GeminiConfig(enabled=True, timeout_seconds=5.0))

    def _cancelling_models_factory(_key: str) -> Any:
        class _CancelSoonModels:
            def generate_content(self, **_kwargs: Any) -> Any:
                token.cancel()
                time.sleep(0.3)
                return SimpleNamespace(text="{}")

        return SimpleNamespace(models=_CancelSoonModels())

    with pytest.raises(JobCancelledError):
        adapter_long.analyze_with_consent(
            doc,
            "find cup",
            _valid_consent(doc),
            api_key="fake-key-cancel",
            cancel_token=token,
            client_factory=_cancelling_models_factory,
        )


def test_parse_gemini_box_2d_and_valid_response_mapping(tmp_path: Path) -> None:
    assert parse_gemini_box_2d([100, 200, 500, 800], 1000, 500) == CropRect(
        x=200, y=50, width=600, height=200
    )
    assert parse_gemini_box_2d([0, 0, 1000, 1000], 200, 100) == CropRect(
        x=0, y=0, width=200, height=100
    )
    assert parse_gemini_box_2d([-100, 0, 500, 500], 200, 100) is None
    assert parse_gemini_box_2d([0, 0, 1100, 500], 200, 100) is None
    assert parse_gemini_box_2d([float("nan"), 0, 500, 500], 200, 100) is None
    assert parse_gemini_box_2d([500, 500, 500, 700], 200, 100) is None
    assert parse_gemini_box_2d([True, 0, 500, 500], 200, 100) is None

    # Oversized document (1600x800) must encode downscaled JPEG <= 512px and preserve document.rgba
    doc = _make_doc(tmp_path, width=1600, height=800)
    rgba_before = doc.rgba.copy()
    captured_contents: list[Any] = []

    payload = {
        "scene_type": "product_studio",
        "suggested_boxes": [
            {"label": "coffee_cup", "box_2d": [100, 250, 600, 750]},
            {"label": "bad_oob", "box_2d": [0, 0, 1500, 500]},
            {"label": "bad_nan", "box_2d": [float("nan"), 0, 500, 500]},
        ],
        "review_notes": ["Check handle edge"],
    }

    class _MockModels:
        def generate_content(self, **kwargs: Any) -> Any:
            captured_contents.extend(kwargs["contents"])
            return SimpleNamespace(text=f"```json\n{json.dumps(payload)}\n```")

    adapter = GeminiAssistantAdapter(
        GeminiConfig(enabled=True, max_upload_edge=512, timeout_seconds=5.0)
    )
    result = adapter.analyze_with_consent(
        doc,
        "locate cup",
        _valid_consent(doc),
        api_key="fake-key-valid",
        client_factory=lambda _k: SimpleNamespace(models=_MockModels()),
    )

    assert np.array_equal(doc.rgba, rgba_before)
    assert result.scene_type == "product_studio"
    assert result.review_notes == ("Check handle edge",)
    assert len(result.suggested_boxes) == 1
    assert result.suggested_boxes[0] == GeminiSuggestedBox(
        label="coffee_cup",
        bbox=CropRect(x=400, y=80, width=800, height=400),
    )
    assert len(result.warnings) == 2
    assert all(
        w.code == "GEMINI_INVALID_BOX" and w.level == WarningLevel.WARNING
        for w in result.warnings
    )

    # Verify uploaded preview JPEG was downscaled to max_upload_edge=512
    img_part = captured_contents[1]
    jpeg_bytes = img_part.inline_data.data
    with Image.open(io.BytesIO(jpeg_bytes)) as preview_im:
        assert max(preview_im.size) <= 512


@dataclass(frozen=True)
class _FakeBox:
    label: str
    score: float
    bbox: CropRect


class _FakeDinoAdapter:
    def __init__(self, registry: ModelRegistry, events: list[str]) -> None:
        self._loaded = False
        self._registry = registry
        self._events = events

    def info(self) -> ModelInfo:
        return ModelInfo(
            model_id="grounding-dino-tiny",
            display_name="Fake DINO",
            backend="fake",
            source_url="",
            revision="r1",
            license_name="Apache 2.0",
            sha256=None,
            capabilities=ModelCapability(supports_text_prompt=True),
            is_optional_p2=True,
        )

    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, device: DevicePreference = DevicePreference.AUTO) -> None:
        del device
        self._loaded = True
        self._events.append("dino:load")

    def unload(self) -> None:
        self._loaded = False
        self._events.append("dino:unload")

    def predict_mask(self, document: ImageDocument, cancel_token: CancellationToken | None = None, **kwargs: Any) -> Mask:
        raise NotImplementedError

    def detect_boxes(
        self,
        document: ImageDocument,
        text_prompt: str,
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
        cancel_token: CancellationToken | None = None,
    ) -> tuple[_FakeBox, ...]:
        del document, text_prompt, box_threshold, text_threshold, cancel_token
        assert self._registry.loaded_model_ids() == ("grounding-dino-tiny",)
        self._events.append("dino:detect")
        return (
            _FakeBox(label="cup", score=0.9, bbox=CropRect(x=5, y=5, width=30, height=30)),
            _FakeBox(label="bad", score=0.8, bbox=CropRect(x=50, y=50, width=20, height=20)),
        )


class _FakeSamAdapter:
    def __init__(self, registry: ModelRegistry, events: list[str]) -> None:
        self._loaded = False
        self._registry = registry
        self._events = events

    def info(self) -> ModelInfo:
        return ModelInfo(
            model_id="sam2.1-hiera-tiny",
            display_name="Fake SAM2",
            backend="fake",
            source_url="",
            revision="r1",
            license_name="Apache 2.0",
            sha256=None,
            capabilities=ModelCapability(supports_multi_object=True, supports_prompts=True),
        )

    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, device: DevicePreference = DevicePreference.AUTO) -> None:
        del device
        self._loaded = True
        self._events.append("sam:load")

    def unload(self) -> None:
        self._loaded = False
        self._events.append("sam:unload")

    def predict_mask(self, document: ImageDocument, cancel_token: CancellationToken | None = None, **kwargs: Any) -> Mask:
        raise NotImplementedError

    def predict_prompt(
        self,
        document: ImageDocument,
        box: CropRect,
        instance_id: str,
        name: str,
        cancel_token: CancellationToken | None = None,
    ) -> ObjectInstance:
        del cancel_token
        # Verify Grounding DINO was unloaded before SAM 2.1 loaded
        assert self._registry.loaded_model_ids() == ("sam2.1-hiera-tiny",)
        self._events.append(f"sam:predict:{instance_id}")
        if name.startswith("bad"):
            raise ModelInferenceError("Single box failed")
        alpha = np.zeros((document.height, document.width), dtype=np.uint8)
        x0, y0, x1, y1 = box.as_box()
        alpha[y0:y1, x0:x1] = 255
        return ObjectInstance(
            instance_id=instance_id,
            name=name,
            bbox=box,
            mask=Mask(data=alpha, source="sam2.1-hiera-tiny"),
            source_model="sam2.1-hiera-tiny",
        )


def test_optional_p2_service_single_active_model_handoff_and_box_segmentation(
    tmp_path: Path,
) -> None:
    doc = _make_doc(tmp_path, width=100, height=80)
    events: list[str] = []
    registry = ModelRegistry()
    dino = _FakeDinoAdapter(registry, events)
    sam = _FakeSamAdapter(registry, events)
    registry.register_adapter(dino)
    registry.register_adapter(sam)

    svc = OptionalP2Service(registry)
    instances = svc.segment_by_text(doc, "cup")

    assert events == [
        "dino:load",
        "dino:detect",
        "dino:unload",
        "sam:load",
        "sam:predict:obj_text_01",
        "sam:predict:obj_text_02",
    ]
    assert dino.is_loaded() is False
    assert sam.is_loaded() is True
    assert len(instances) == 1
    assert instances[0].instance_id == "obj_text_01"
    assert np.all(instances[0].mask.data <= doc.original_alpha)

    # segment_from_boxes also runs SAM2 cleanly and clamps original_alpha
    from_boxes = svc.segment_from_boxes(
        doc,
        [GeminiSuggestedBox(label="cup", bbox=CropRect(x=0, y=0, width=20, height=20))],
    )
    assert len(from_boxes) == 1
    assert from_boxes[0].instance_id == "obj_gemini_01"
    assert np.all(from_boxes[0].mask.data <= doc.original_alpha)
    assert np.all(from_boxes[0].mask.data[:10, :10] == 100)
