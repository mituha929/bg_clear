"""Unit tests for GroundingDinoAdapter, prompt formatting, box clamping, cancellation, and Qt independence."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bgtool.core.contracts import (
    CropRect,
    DevicePreference,
    ImageDocument,
    JobCancelledError,
    ModelAdapter,
    ModelNotAvailableError,
)
from bgtool.models import (
    GROUNDING_DINO_REVISION,
    GROUNDING_DINO_WEIGHTS_SHA256,
    GroundingDinoAdapter,
    ModelCacheManager,
    TextDetectionBox,
    format_grounding_dino_prompt,
)
from bgtool.models.grounding_dino_adapter import clamp_detection_boxes


class _StubCancelToken:
    def __init__(self, cancelled: bool = False) -> None:
        self._cancelled = cancelled

    def is_cancelled(self) -> bool:
        return self._cancelled

    def raise_if_cancelled(self) -> None:
        if self._cancelled:
            raise JobCancelledError("Cancelled in unit test.")


def _make_doc(rgba: np.ndarray, *, doc_id: str = "gdino-doc") -> ImageDocument:
    h, w, _ = rgba.shape
    return ImageDocument(
        document_id=doc_id,
        version=1,
        source_path=Path(f"{doc_id}.png"),
        source_sha256="0" * 64,
        width=w,
        height=h,
        rgba=rgba,
        original_alpha=rgba[..., 3].copy(),
        had_alpha=True,
        color_mode="RGBA",
    )


def test_format_grounding_dino_prompt() -> None:
    """Prompt formatting must normalize separators, lowercase phrases, append dots, and reject empty inputs."""
    assert format_grounding_dino_prompt("cat, dog") == "cat. dog."
    assert format_grounding_dino_prompt("  Red Cup ;  Coffee Mug 、Hat. ") == (
        "red cup. coffee mug. hat."
    )
    assert format_grounding_dino_prompt("cat.") == "cat."

    for bad in ("", "   ", ",,,...", " ; 、 "):
        with pytest.raises(ValueError, match="non-empty"):
            format_grounding_dino_prompt(bad)


@pytest.mark.parametrize("isolated_worker", [True, False])
def test_t22_missing_or_corrupted_snapshot_raises_offline(
    tmp_path: Path,
    isolated_worker: bool,
) -> None:
    """T22: Missing or SHA-256-mismatched Grounding DINO snapshot must raise ModelNotAvailableError."""
    cache = ModelCacheManager(tmp_path / "cache")
    adapter = GroundingDinoAdapter(
        cache, offline_only=True, isolated_worker=isolated_worker
    )
    assert isinstance(adapter, ModelAdapter)
    assert adapter.info().revision == GROUNDING_DINO_REVISION
    assert adapter.info().sha256 == GROUNDING_DINO_WEIGHTS_SHA256
    assert adapter.info().is_optional_p2 is True
    assert adapter.info().local_path is None

    # Missing directory
    with pytest.raises(ModelNotAvailableError, match="directory missing"):
        adapter.load(DevicePreference.CPU)

    # Missing model.safetensors
    snap = adapter.snapshot_dir()
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ModelNotAvailableError, match="Missing Grounding DINO weights"):
        adapter.load(DevicePreference.CPU)

    # Corrupted model.safetensors
    (snap / "model.safetensors").write_bytes(b"corrupted-gdino-weights")
    with pytest.raises(ModelNotAvailableError, match="SHA-256 verification failed"):
        adapter.load(DevicePreference.CPU)


def test_clamp_detection_boxes_and_predict_mask_alpha_ceiling(tmp_path: Path) -> None:
    """Box clamping must enforce bounds, drop degenerate boxes, sort by score, and clamp predict_mask."""
    clamped = clamp_detection_boxes(
        raw_boxes=[
            [-5.2, 10.1, 45.6, 80.9],
            [20.0, 20.0, 20.0, 50.0],  # zero width -> skipped
            [float("nan"), 1.0, 10.0, 10.0],  # non-finite -> skipped
            [50.0, 50.0, 150.0, 130.0],  # extends beyond 100x80 -> clamped
        ],
        raw_scores=[0.65, 0.99, 0.90, 0.88],
        raw_labels=["cat", "degenerate", "nan", "dog"],
        width=100,
        height=80,
        max_detections=2,
    )
    assert len(clamped) == 2
    assert clamped[0] == TextDetectionBox(
        label="dog", score=0.88, bbox=CropRect(x=50, y=50, width=50, height=30)
    )
    assert clamped[1] == TextDetectionBox(
        label="cat", score=0.65, bbox=CropRect(x=0, y=10, width=46, height=70)
    )

    rgba = np.full((80, 100, 4), 255, dtype=np.uint8)
    rgba[60:80, 60:100, 3] = 100
    rgba[10:20, 0:10, 3] = 0
    doc = _make_doc(rgba)

    cache = ModelCacheManager(tmp_path / "cache")
    adapter = GroundingDinoAdapter(cache, offline_only=True, isolated_worker=True)
    with pytest.raises(ValueError, match="text_prompt"):
        adapter.predict_mask(doc)

    # Verify predict_mask uses detect_boxes and enforces original_alpha ceiling
    adapter.detect_boxes = lambda *a, **kw: clamped  # type: ignore[method-assign]
    mask = adapter.predict_mask(doc, text_prompt="cat, dog")
    assert mask.source == "grounding-dino-tiny"
    assert mask.data[70, 70] == 100  # clamped by original_alpha=100
    assert mask.data[15, 5] == 0  # clamped by original_alpha=0
    assert mask.data[30, 20] == 255
    assert np.all(mask.data <= doc.original_alpha)


def test_cooperative_cancellation_and_worker_poll_cancel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelled token aborts before inference and terminates isolated worker cleanly."""
    cache = ModelCacheManager(tmp_path / "cache")
    adapter = GroundingDinoAdapter(cache, offline_only=True, isolated_worker=True)
    doc = _make_doc(np.full((64, 64, 4), 255, dtype=np.uint8))

    with pytest.raises(JobCancelledError):
        adapter.detect_boxes(doc, "cat", cancel_token=_StubCancelToken(cancelled=True))

    # Mid-poll worker termination fault injection
    class _DelayedCancelToken:
        def __init__(self) -> None:
            self.calls = 0

        def is_cancelled(self) -> bool:
            self.calls += 1
            return self.calls >= 2

        def raise_if_cancelled(self) -> None:
            if self.calls >= 2:
                raise JobCancelledError("Mid-worker cancelled.")

    class _FakePopen:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.returncode = None
            self.terminated = False

        def poll(self) -> int | None:
            return None if not self.terminated else -15

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.terminated = True

        def wait(self, timeout: float | None = None) -> int:
            return -15

    monkeypatch.setattr("subprocess.Popen", _FakePopen)
    adapter._loaded = True  # type: ignore[attr-defined]
    with pytest.raises(JobCancelledError, match="Mid-worker"):
        adapter.detect_boxes(doc, "cat", cancel_token=_DelayedCancelToken())
    assert not list((cache.hf_dir / "_worker_tmp").glob("*"))


def test_grounding_dino_module_does_not_import_qt() -> None:
    """bgtool.models.grounding_dino_adapter must remain strictly independent of PySide6 / Qt."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, bgtool.models.grounding_dino_adapter; assert not any(m.startswith('PySide6') for m in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected Qt import or subprocess error: {proc.stderr}"
