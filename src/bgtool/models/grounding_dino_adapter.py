"""Offline-capable local Grounding DINO Tiny adapter with isolated-worker support."""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from bgtool.core.contracts import (
    CancellationToken,
    CropRect,
    DevicePreference,
    ImageDocument,
    Mask,
    ModelInferenceError,
    ModelInfo,
    ModelNotAvailableError,
)
from bgtool.models.cache_manager import ModelCacheManager
from bgtool.models.registry import BUILTIN_MODELS

GROUNDING_DINO_REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
GROUNDING_DINO_WEIGHTS_SHA256 = (
    "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"
)


@dataclass(frozen=True)
class TextDetectionBox:
    """Detected text-grounded bounding box in source image pixel coordinates."""

    label: str
    score: float
    bbox: CropRect


def format_grounding_dino_prompt(raw_prompt: str) -> str:
    """Normalize user text prompt into Grounding DINO dot-separated lowercase format."""
    if not isinstance(raw_prompt, str):
        raise ValueError("text_prompt must be a string.")
    parts = re.split(r"[,;、.]+", raw_prompt)
    phrases = [p.strip().lower() for p in parts if p.strip()]
    if not phrases:
        raise ValueError("Text prompt must contain at least one non-empty phrase.")
    return " ".join(f"{phrase}." for phrase in phrases)


def clamp_detection_boxes(
    raw_boxes: Sequence[Sequence[float]] | np.ndarray,
    raw_scores: Sequence[float] | np.ndarray,
    raw_labels: Sequence[str],
    width: int,
    height: int,
    max_detections: int = 16,
) -> tuple[TextDetectionBox, ...]:
    """Clamp raw float `(x0, y0, x1, y1)` detections into validated `TextDetectionBox`es."""
    detections: list[TextDetectionBox] = []
    for box_vals, score_val, label_val in zip(raw_boxes, raw_scores, raw_labels):
        if len(box_vals) != 4:
            continue
        x0_f, y0_f, x1_f, y1_f = (
            float(box_vals[0]),
            float(box_vals[1]),
            float(box_vals[2]),
            float(box_vals[3]),
        )
        score_f = float(score_val)
        if not (
            math.isfinite(x0_f)
            and math.isfinite(y0_f)
            and math.isfinite(x1_f)
            and math.isfinite(y1_f)
            and math.isfinite(score_f)
        ):
            continue

        ix0 = max(0, min(width, int(math.floor(x0_f))))
        iy0 = max(0, min(height, int(math.floor(y0_f))))
        ix1 = max(0, min(width, int(math.ceil(x1_f))))
        iy1 = max(0, min(height, int(math.ceil(y1_f))))
        bw = ix1 - ix0
        bh = iy1 - iy0
        if bw < 1 or bh < 1:
            continue

        rect = CropRect(x=ix0, y=iy0, width=bw, height=bh)
        rect.validate_against(width, height)
        detections.append(
            TextDetectionBox(
                label=str(label_val).strip(),
                score=score_f,
                bbox=rect,
            )
        )

    detections.sort(key=lambda item: item.score, reverse=True)
    return tuple(detections[: max(1, int(max_detections))])


def _check_cancel(cancel_token: CancellationToken | None) -> None:
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()


def _validate_threshold(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a float in (0, 1), got bool {val!r}.")
    fval = float(val)
    if not (math.isfinite(fval) and 0.0 < fval < 1.0):
        raise ValueError(f"{name} must be in (0, 1), got {val!r}.")
    return fval


class GroundingDinoAdapter:
    """Offline SHA-256-verified local Grounding DINO Tiny adapter."""

    def __init__(
        self,
        cache_manager: ModelCacheManager,
        offline_only: bool = True,
        isolated_worker: bool = True,
    ) -> None:
        self._cache = cache_manager
        self._offline_only = bool(offline_only)
        self._isolated_worker = bool(isolated_worker)
        self._loaded: bool = False
        self._device_pref: DevicePreference = DevicePreference.AUTO
        self._processor: Any = None
        self._model: Any = None
        self._torch_device: str = "cpu"
        self.last_worker_stats: dict[str, float] | None = None

    def snapshot_dir(self) -> Path:
        """Return local Grounding DINO snapshot directory inside `cache_manager.hf_dir`."""
        return self._cache.hf_dir / "grounding_dino_tiny"

    def info(self) -> ModelInfo:
        """Return `ModelInfo` populated with pinned revision, SHA-256, and `local_path`."""
        base = BUILTIN_MODELS["grounding-dino-tiny"]
        snap = self.snapshot_dir()
        return dataclasses.replace(
            base,
            revision=GROUNDING_DINO_REVISION,
            sha256=GROUNDING_DINO_WEIGHTS_SHA256,
            local_path=(snap if (snap / "config.json").is_file() else None),
        )

    def is_loaded(self) -> bool:
        """Return True if the adapter is loaded (or model/processor are resident)."""
        if self._isolated_worker:
            return self._loaded
        return self._model is not None and self._processor is not None

    def _verify_snapshot(self) -> Path:
        snap = self.snapshot_dir()
        if not snap.is_dir():
            raise ModelNotAvailableError(
                f"Grounding DINO snapshot directory missing: {snap}"
            )

        cfg = snap / "config.json"
        weights = snap / "model.safetensors"
        if not cfg.is_file():
            raise ModelNotAvailableError(
                f"Missing Grounding DINO config.json at {cfg}"
            )
        if not weights.is_file():
            raise ModelNotAvailableError(
                f"Missing Grounding DINO weights at {weights}"
            )

        actual_sha = self._cache.compute_sha256(weights).lower()
        if actual_sha != GROUNDING_DINO_WEIGHTS_SHA256.lower():
            raise ModelNotAvailableError(
                f"SHA-256 verification failed for Grounding DINO model.safetensors at {weights}: "
                f"expected {GROUNDING_DINO_WEIGHTS_SHA256}, got {actual_sha}."
            )
        return snap

    def load(self, device: DevicePreference = DevicePreference.AUTO) -> None:
        """Verify local snapshot SHA-256 and prepare worker or in-process model."""
        self._cache.apply_process_env()
        snap = self._verify_snapshot()

        if self._isolated_worker:
            self._device_pref = device
            self._loaded = True
            return

        if self._model is not None and self._processor is not None:
            return

        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        torch_device = (
            "cpu"
            if (device == DevicePreference.CPU or not torch.cuda.is_available())
            else "cuda"
        )
        processor = AutoProcessor.from_pretrained(str(snap), local_files_only=True)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(snap), local_files_only=True
        )
        model.to(dtype=torch.float32, device=torch_device)
        model.eval()

        self._processor = processor
        self._model = model
        self._torch_device = torch_device
        self._loaded = True

    def unload(self) -> None:
        """Release model/processor references and reclaim memory."""
        self._loaded = False
        self._model = None
        self._processor = None
        gc.collect()
        if "torch" in sys.modules:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _detect_in_process(
        self,
        rgb: np.ndarray,
        formatted_prompt: str,
        box_threshold: float,
        text_threshold: float,
    ) -> tuple[list[list[float]], list[float], list[str]]:
        import torch

        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        pil_img = Image.fromarray(rgb, mode="RGB")

        try:
            inputs = self._processor(
                images=pil_img, text=formatted_prompt, return_tensors="pt"
            )
            inputs_dev = {
                k: (v.to(self._torch_device) if hasattr(v, "to") else v)
                for k, v in inputs.items()
            }
            with torch.no_grad():
                outputs = self._model(**inputs_dev)
            results = self._processor.post_process_grounded_object_detection(
                outputs,
                input_ids=inputs_dev["input_ids"],
                threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=[(h, w)],
            )
        except Exception as exc:
            raise ModelInferenceError(
                f"Grounding DINO inference failed: {exc}"
            ) from exc

        if not results:
            return [], [], []
        res0 = results[0]
        boxes = res0["boxes"].detach().cpu().tolist()
        scores = res0["scores"].detach().cpu().tolist()
        raw_labels = res0.get("text_labels")
        if raw_labels is None:
            raw_labels = res0.get("labels", [])
        labels = [str(lbl) for lbl in raw_labels]
        return boxes, scores, labels

    def _detect_in_worker(
        self,
        document: ImageDocument,
        formatted_prompt: str,
        box_threshold: float,
        text_threshold: float,
        cancel_token: CancellationToken | None,
    ) -> tuple[list[list[float]], list[float], list[str]]:
        ipc_dir = self._cache.hf_dir / "_worker_tmp" / uuid.uuid4().hex
        ipc_dir.mkdir(parents=True, exist_ok=True)
        rgb_path = ipc_dir / "input_rgb.npy"
        req_path = ipc_dir / "request.json"
        out_path = ipc_dir / "detections.json"
        stats_path = ipc_dir / "worker_stats.json"

        np.save(rgb_path, np.array(document.rgba[..., :3], dtype=np.uint8, copy=True))
        with open(req_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "formatted_prompt": formatted_prompt,
                    "box_threshold": box_threshold,
                    "text_threshold": text_threshold,
                },
                fh,
            )

        src_root = str(Path(__file__).resolve().parents[2])
        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        if src_root not in existing_pp.split(os.pathsep):
            env["PYTHONPATH"] = (
                f"{src_root}{os.pathsep}{existing_pp}" if existing_pp else src_root
            )

        cmd = [
            sys.executable,
            "-m",
            "bgtool.models.grounding_dino_adapter",
            "--worker",
            "--cache-root",
            str(self._cache.cache_root),
            "--device",
            self._device_pref.value,
            "--input-rgb",
            str(rgb_path),
            "--request-json",
            str(req_path),
            "--output-json",
            str(out_path),
            "--stats-json",
            str(stats_path),
        ]

        proc: subprocess.Popen[str] | None = None
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            while proc.poll() is None:
                if cancel_token is not None and cancel_token.is_cancelled():
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    cancel_token.raise_if_cancelled()
                time.sleep(0.1)

            stdout, stderr = proc.communicate()
            if proc.returncode != 0:
                detail = (stderr or stdout or "").strip()
                raise ModelInferenceError(
                    f"Grounding DINO worker failed (rc={proc.returncode}): {detail}"
                )

            _check_cancel(cancel_token)
            if not out_path.is_file():
                raise ModelInferenceError(
                    "Grounding DINO worker exited without writing detections.json."
                )

            with open(out_path, "r", encoding="utf-8") as fh:
                det_payload = json.load(fh)

            if stats_path.is_file():
                with open(stats_path, "r", encoding="utf-8") as fh:
                    self.last_worker_stats = json.load(fh)
            else:
                self.last_worker_stats = None

            return (
                det_payload.get("boxes", []),
                det_payload.get("scores", []),
                det_payload.get("labels", []),
            )
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2.0)
            shutil.rmtree(ipc_dir, ignore_errors=True)

    def detect_boxes(
        self,
        document: ImageDocument,
        text_prompt: str,
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
        max_detections: int = 16,
        cancel_token: CancellationToken | None = None,
    ) -> tuple[TextDetectionBox, ...]:
        """Detect text-grounded object boxes clamped to `document` bounds."""
        _check_cancel(cancel_token)
        b_thresh = _validate_threshold(box_threshold, "box_threshold")
        t_thresh = _validate_threshold(text_threshold, "text_threshold")
        if isinstance(max_detections, bool) or int(max_detections) < 1:
            raise ValueError(f"max_detections must be >= 1, got {max_detections!r}.")
        max_det = int(max_detections)
        formatted_prompt = format_grounding_dino_prompt(text_prompt)

        if not self.is_loaded():
            raise ModelNotAvailableError(
                "Grounding DINO model is not loaded. Call load() first."
            )

        if self._isolated_worker:
            raw_boxes, raw_scores, raw_labels = self._detect_in_worker(
                document, formatted_prompt, b_thresh, t_thresh, cancel_token
            )
        else:
            rgb_copy = np.array(document.rgba[..., :3], dtype=np.uint8, copy=True)
            raw_boxes, raw_scores, raw_labels = self._detect_in_process(
                rgb_copy, formatted_prompt, b_thresh, t_thresh
            )
            _check_cancel(cancel_token)

        return clamp_detection_boxes(
            raw_boxes,
            raw_scores,
            raw_labels,
            width=document.width,
            height=document.height,
            max_detections=max_det,
        )

    def predict_mask(
        self,
        document: ImageDocument,
        cancel_token: CancellationToken | None = None,
        **kwargs: Any,
    ) -> Mask:
        """Implement `ModelAdapter.predict_mask` returning union of detected box rectangles."""
        _check_cancel(cancel_token)
        text_prompt = kwargs.get("text_prompt")
        if text_prompt is None or not isinstance(text_prompt, str):
            raise ValueError("GroundingDinoAdapter.predict_mask requires `text_prompt` in kwargs.")

        boxes = self.detect_boxes(
            document,
            text_prompt=text_prompt,
            box_threshold=kwargs.get("box_threshold", 0.25),
            text_threshold=kwargs.get("text_threshold", 0.25),
            max_detections=kwargs.get("max_detections", 16),
            cancel_token=cancel_token,
        )
        mask = np.zeros((document.height, document.width), dtype=np.uint8)
        for det in boxes:
            x0, y0, x1, y1 = det.bbox.as_box()
            mask[y0:y1, x0:x1] = 255
        mask = np.minimum(mask, document.original_alpha).astype(np.uint8, copy=False)
        return Mask(data=mask, source="grounding-dino-tiny")


def _run_worker_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated Grounding DINO Tiny worker.")
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--device", type=str, default=DevicePreference.AUTO.value)
    parser.add_argument("--input-rgb", type=Path, required=True)
    parser.add_argument("--request-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--stats-json", type=Path, required=True)
    args = parser.parse_args(argv)

    cache = ModelCacheManager(args.cache_root)
    cache.apply_process_env()

    rgb = np.load(args.input_rgb)
    with open(args.request_json, "r", encoding="utf-8") as fh:
        req = json.load(fh)

    adapter = GroundingDinoAdapter(cache, offline_only=True, isolated_worker=False)
    t_load0 = time.perf_counter()
    adapter.load(DevicePreference(args.device))
    load_s = time.perf_counter() - t_load0

    t_inf0 = time.perf_counter()
    boxes, scores, labels = adapter._detect_in_process(
        rgb,
        formatted_prompt=str(req["formatted_prompt"]),
        box_threshold=float(req["box_threshold"]),
        text_threshold=float(req["text_threshold"]),
    )
    infer_s = time.perf_counter() - t_inf0

    with open(args.output_json, "w", encoding="utf-8") as fh:
        json.dump({"boxes": boxes, "scores": scores, "labels": labels}, fh)

    worker_rss_mb = 0.0
    worker_priv_mb = 0.0
    try:
        import psutil

        mi = psutil.Process(os.getpid()).memory_info()
        worker_rss_mb = round(mi.rss / (1024 * 1024), 2)
        worker_priv_mb = round(getattr(mi, "private", mi.rss) / (1024 * 1024), 2)
    except Exception:
        pass

    stats = {
        "load_s": round(load_s, 3),
        "infer_s": round(infer_s, 3),
        "worker_rss_mb": worker_rss_mb,
        "worker_private_mb": worker_priv_mb,
    }
    with open(args.stats_json, "w", encoding="utf-8") as fh:
        json.dump(stats, fh)

    adapter.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_worker_cli())
