"""Opt-in Gemini cloud assistance adapter with strict consent and secret redaction guardrails."""

from __future__ import annotations

import io
import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

from bgtool.core.contracts import (
    BgToolError,
    CancellationToken,
    CropRect,
    DiagnosticWarning,
    ImageDocument,
    JobCancelledError,
    ModelInferenceError,
    ModelNotAvailableError,
    WarningLevel,
)

_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class GeminiUploadConsent:
    """Explicit per-document user consent for optional cloud preview upload."""

    document_id: str
    source_filename: str
    purpose: str
    approved: bool
    cost_notice_acknowledged: bool = False


@dataclass(frozen=True)
class GeminiConfig:
    """Configuration for optional Gemini assistance (disabled by default)."""

    enabled: bool = False
    model_name: str = "gemini-2.5-flash"
    timeout_seconds: float = 20.0
    max_upload_edge: int = 1024

    def __post_init__(self) -> None:
        if not self.model_name or not self.model_name.strip():
            raise ValueError("GeminiConfig.model_name must be non-empty.")
        if self.timeout_seconds <= 0:
            raise ValueError(
                f"GeminiConfig.timeout_seconds must be > 0, got {self.timeout_seconds}."
            )
        if (
            isinstance(self.max_upload_edge, bool)
            or not isinstance(self.max_upload_edge, int)
            or self.max_upload_edge < 1
        ):
            raise ValueError(
                f"GeminiConfig.max_upload_edge must be a positive int, got {self.max_upload_edge!r}."
            )


@dataclass(frozen=True)
class GeminiSuggestedBox:
    """Normalized-to-pixel bounding box suggestion returned by Gemini."""

    label: str
    bbox: CropRect


@dataclass(frozen=True)
class GeminiAssistResult:
    """Structured non-generative scene analysis & box suggestions from Gemini."""

    scene_type: str | None
    suggested_boxes: tuple[GeminiSuggestedBox, ...]
    review_notes: tuple[str, ...]
    model_name: str
    warnings: tuple[DiagnosticWarning, ...] = ()


def redact_secret(text: str, secret: str | None) -> str:
    """Replace any occurrence of `secret` inside `text` with `[REDACTED]`."""
    if not text or not secret:
        return text
    sanitized = text.replace(secret, "[REDACTED]")
    stripped = secret.strip()
    if stripped and stripped != secret:
        sanitized = sanitized.replace(stripped, "[REDACTED]")
    return sanitized


def parse_gemini_box_2d(
    box_2d: Sequence[float],
    width: int,
    height: int,
) -> CropRect | None:
    """Map Gemini `[ymin, xmin, ymax, xmax]` (0..1000) to a valid integer CropRect."""
    if width < 1 or height < 1:
        return None
    if isinstance(box_2d, (str, bytes)) or not isinstance(box_2d, Sequence):
        return None
    if len(box_2d) != 4:
        return None

    coords: list[float] = []
    for raw in box_2d:
        if isinstance(raw, bool):
            return None
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(val) or val < -50.0 or val > 1050.0:
            return None
        coords.append(val)

    ymin, xmin, ymax, xmax = coords
    if ymin >= ymax or xmin >= xmax:
        return None

    clamped_ymin = max(0.0, min(1000.0, ymin))
    clamped_xmin = max(0.0, min(1000.0, xmin))
    clamped_ymax = max(0.0, min(1000.0, ymax))
    clamped_xmax = max(0.0, min(1000.0, xmax))

    x0 = max(0, min(width, int(round((clamped_xmin / 1000.0) * width))))
    y0 = max(0, min(height, int(round((clamped_ymin / 1000.0) * height))))
    x1 = max(0, min(width, int(round((clamped_xmax / 1000.0) * width))))
    y1 = max(0, min(height, int(round((clamped_ymax / 1000.0) * height))))

    if x1 <= x0 or y1 <= y0:
        return None

    rect = CropRect(x=x0, y=y0, width=x1 - x0, height=y1 - y0)
    rect.validate_against(width, height)
    return rect


def _strip_json_fences(raw_text: str) -> str:
    match = _JSON_FENCE_RE.match(raw_text)
    if match:
        return match.group(1).strip()
    return raw_text.strip()


def _encode_preview_jpeg(document: ImageDocument, max_upload_edge: int) -> bytes:
    rgb = np.array(document.rgba[:, :, :3], dtype=np.uint8, copy=True)
    pil_im = Image.fromarray(rgb, mode="RGB")
    if max(pil_im.width, pil_im.height) > max_upload_edge:
        pil_im.thumbnail((max_upload_edge, max_upload_edge), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil_im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _build_analysis_prompt(task_prompt: str) -> str:
    return (
        "You are an image segmentation assistant. Analyze the provided preview image ONLY.\n"
        "NEVER generate a new image or replace/edit cutout pixels.\n"
        f"User task description: {task_prompt.strip()}\n\n"
        "Respond strictly with valid JSON matching this schema:\n"
        "{\n"
        '  "scene_type": "<short scene category string>",\n'
        '  "suggested_boxes": [\n'
        '    {"label": "<object label>", "box_2d": [ymin, xmin, ymax, xmax]}\n'
        "  ],\n"
        '  "review_notes": ["<short review note>"]\n'
        "}\n"
        "Coordinates in box_2d MUST be integers normalized to [0, 1000] as [ymin, xmin, ymax, xmax]."
    )


class GeminiAssistantAdapter:
    """Opt-in cloud assistant that strictly enforces consent, timeout, and key redaction."""

    def __init__(self, config: GeminiConfig | None = None) -> None:
        self._config = config or GeminiConfig()

    @property
    def config(self) -> GeminiConfig:
        """Return active GeminiConfig."""
        return self._config

    def set_config(self, config: GeminiConfig) -> None:
        """Update active GeminiConfig."""
        self._config = config

    def analyze_with_consent(
        self,
        document: ImageDocument,
        task_prompt: str,
        consent: GeminiUploadConsent | None,
        api_key: str | None = None,
        cancel_token: CancellationToken | None = None,
        client_factory: Callable[[str], Any] | None = None,
    ) -> GeminiAssistResult:
        """Analyze a downscaled preview ONLY after verifying enablement, consent, and key."""
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        if not self._config.enabled:
            raise ModelNotAvailableError(
                "選用 Gemini 輔助預設關閉，請先明確啟用後再執行。"
            )

        if (
            consent is None
            or not consent.approved
            or not consent.cost_notice_acknowledged
            or consent.document_id != document.document_id
        ):
            raise BgToolError(
                "未取得明確圖片上傳與費用同意，已阻擋雲端傳輸。",
                error_code="CLOUD_CONSENT_REQUIRED",
            )

        resolved_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not resolved_key:
            raise ModelNotAvailableError(
                "未提供執行期 Gemini API Key，且系統不允許自動建立或儲存金鑰。"
            )

        jpeg_bytes = _encode_preview_jpeg(document, self._config.max_upload_edge)
        prompt = _build_analysis_prompt(task_prompt)

        result_box: list[Any] = []
        error_box: list[BaseException] = []

        def _invoke() -> None:
            try:
                from google import genai
                from google.genai import types

                client = (
                    client_factory(resolved_key)
                    if client_factory is not None
                    else genai.Client(api_key=resolved_key)
                )
                image_part = types.Part.from_bytes(
                    data=jpeg_bytes, mime_type="image/jpeg"
                )
                response = client.models.generate_content(
                    model=self._config.model_name,
                    contents=[prompt, image_part],
                )
                result_box.append(response)
            except BaseException as exc:  # pragma: no cover - captured cleanly for main thread
                error_box.append(exc)

        deadline = time.monotonic() + self._config.timeout_seconds
        worker = threading.Thread(target=_invoke, daemon=True)
        worker.start()

        while worker.is_alive():
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            if time.monotonic() >= deadline:
                raise ModelInferenceError(
                    f"Gemini 輔助請求逾時（超過 {self._config.timeout_seconds:.1f} 秒）。"
                )
            worker.join(timeout=0.05)

        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        if error_box:
            exc = error_box[0]
            if isinstance(exc, JobCancelledError):
                raise exc
            safe_msg = redact_secret(str(exc), resolved_key)
            raise ModelInferenceError(f"Gemini 輔助呼叫失敗：{safe_msg}") from None

        response = result_box[0] if result_box else None
        raw_text = getattr(response, "text", None)
        if raw_text is None:
            raw_text = "" if response is None else str(response)
        cleaned = _strip_json_fences(str(raw_text))

        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            safe_preview = redact_secret(cleaned[:200], resolved_key)
            raise ModelInferenceError(
                f"Gemini 回傳非有效 JSON 格式：{safe_preview}"
            ) from None

        if not isinstance(payload, dict):
            raise ModelInferenceError("Gemini 回傳 JSON 根節點必須為物件 (dict)。")

        raw_scene = payload.get("scene_type")
        scene_type = str(raw_scene) if raw_scene is not None else None

        raw_notes = payload.get("review_notes", [])
        review_notes = (
            tuple(str(item) for item in raw_notes if item is not None)
            if isinstance(raw_notes, list)
            else ()
        )

        suggested_boxes: list[GeminiSuggestedBox] = []
        warnings: list[DiagnosticWarning] = []
        raw_boxes = payload.get("suggested_boxes", [])
        if isinstance(raw_boxes, list):
            for entry in raw_boxes:
                if not isinstance(entry, dict):
                    warnings.append(
                        DiagnosticWarning(
                            code="GEMINI_INVALID_BOX",
                            level=WarningLevel.WARNING,
                            message=f"略過格式無效的 Gemini 建議框：{entry!r}",
                        )
                    )
                    continue
                bbox = parse_gemini_box_2d(
                    entry.get("box_2d"),  # type: ignore[arg-type]
                    document.width,
                    document.height,
                )
                if bbox is None:
                    warnings.append(
                        DiagnosticWarning(
                            code="GEMINI_INVALID_BOX",
                            level=WarningLevel.WARNING,
                            message=f"略過無效或越界的 Gemini 建議框：{entry!r}",
                        )
                    )
                    continue
                label = str(entry.get("label") or "object").strip() or "object"
                suggested_boxes.append(GeminiSuggestedBox(label=label, bbox=bbox))

        return GeminiAssistResult(
            scene_type=scene_type,
            suggested_boxes=tuple(suggested_boxes),
            review_notes=review_notes,
            model_name=self._config.model_name,
            warnings=tuple(warnings),
        )
