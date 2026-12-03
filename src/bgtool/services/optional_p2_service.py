"""Qt-free orchestration service for optional P2 text-prompt & Gemini-assisted workflows."""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Sequence

import numpy as np

from bgtool.core.contracts import (
    CancellationToken,
    CropRect,
    DevicePreference,
    ImageDocument,
    Mask,
    ModelInferenceError,
    ObjectInstance,
)
from bgtool.core.instances import detect_instance_overlaps
from bgtool.models.gemini_helper import (
    GeminiAssistantAdapter,
    GeminiAssistResult,
    GeminiSuggestedBox,
    GeminiUploadConsent,
)
from bgtool.models.registry import ModelRegistry


def _clamp_instance_alpha(
    inst: ObjectInstance,
    original_alpha: np.ndarray,
) -> ObjectInstance:
    clamped = np.minimum(inst.mask.data, original_alpha).astype(np.uint8, copy=False)
    if np.array_equal(clamped, inst.mask.data):
        return inst
    return dataclasses.replace(
        inst,
        mask=Mask(data=clamped, source=inst.mask.source),
    )


def _run_sam_on_labeled_boxes(
    sam_adapter: Any,
    document: ImageDocument,
    items: Sequence[tuple[str, CropRect]],
    id_prefix: str,
    cancel_token: CancellationToken | None,
) -> tuple[ObjectInstance, ...]:
    instances: list[ObjectInstance] = []
    last_error: ModelInferenceError | None = None

    for idx, (label, bbox) in enumerate(items, start=1):
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        bbox.validate_against(document.width, document.height)
        try:
            inst = sam_adapter.predict_prompt(
                document,
                box=bbox,
                instance_id=f"{id_prefix}_{idx:02d}",
                name=f"{label} ({idx:02d})",
                cancel_token=cancel_token,
            )
        except ModelInferenceError as exc:
            last_error = exc
            continue
        instances.append(_clamp_instance_alpha(inst, document.original_alpha))

    if not instances and last_error is not None:
        raise last_error

    return detect_instance_overlaps(tuple(instances))


class OptionalP2Service:
    """Coordinates optional P2 text-grounded SAM 2.1 segmentation and opt-in Gemini assist."""

    def __init__(
        self,
        registry: ModelRegistry,
        gemini_adapter: GeminiAssistantAdapter | None = None,
    ) -> None:
        self._registry = registry
        self._gemini_adapter = (
            gemini_adapter if gemini_adapter is not None else GeminiAssistantAdapter()
        )

    @property
    def gemini_adapter(self) -> GeminiAssistantAdapter:
        """Return the configured GeminiAssistantAdapter."""
        return self._gemini_adapter

    def segment_by_text(
        self,
        document: ImageDocument,
        text_prompt: str,
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
        device: DevicePreference = DevicePreference.AUTO,
        cancel_token: CancellationToken | None = None,
    ) -> tuple[ObjectInstance, ...]:
        """Detect boxes with Grounding DINO, unload it, then segment each box with SAM 2.1."""
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        dino = self._registry.acquire_exclusive("grounding-dino-tiny", device=device)
        detections = dino.detect_boxes(
            document,
            text_prompt=text_prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            cancel_token=cancel_token,
        )

        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        if not detections:
            return ()

        sam = self._registry.acquire_exclusive("sam2.1-hiera-tiny", device=device)
        labeled_boxes = [(det.label, det.bbox) for det in detections]
        return _run_sam_on_labeled_boxes(
            sam_adapter=sam,
            document=document,
            items=labeled_boxes,
            id_prefix="obj_text",
            cancel_token=cancel_token,
        )

    def assist_with_gemini(
        self,
        document: ImageDocument,
        task_prompt: str,
        consent: GeminiUploadConsent | None,
        api_key: str | None = None,
        cancel_token: CancellationToken | None = None,
        client_factory: Callable[[str], Any] | None = None,
    ) -> GeminiAssistResult:
        """Delegate opt-in Gemini cloud analysis to the guarded GeminiAssistantAdapter."""
        return self._gemini_adapter.analyze_with_consent(
            document=document,
            task_prompt=task_prompt,
            consent=consent,
            api_key=api_key,
            cancel_token=cancel_token,
            client_factory=client_factory,
        )

    def segment_from_boxes(
        self,
        document: ImageDocument,
        boxes: Sequence[GeminiSuggestedBox],
        device: DevicePreference = DevicePreference.AUTO,
        cancel_token: CancellationToken | None = None,
    ) -> tuple[ObjectInstance, ...]:
        """Validate suggested boxes locally and segment them exclusively via SAM 2.1."""
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        if not boxes:
            return ()

        for item in boxes:
            item.bbox.validate_against(document.width, document.height)

        sam = self._registry.acquire_exclusive("sam2.1-hiera-tiny", device=device)
        labeled_boxes = [(item.label, item.bbox) for item in boxes]
        return _run_sam_on_labeled_boxes(
            sam_adapter=sam,
            document=document,
            items=labeled_boxes,
            id_prefix="obj_gemini",
            cancel_token=cancel_token,
        )
