"""Offline-capable SAM 2.1 Hiera Tiny adapter with isolated-worker reclamation."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from bgtool.core.contracts import (
    CancellationToken,
    CropRect,
    DevicePreference,
    ImageDocument,
    Mask,
    ModelInferenceError,
    ModelInfo,
    ModelNotAvailableError,
    ObjectInstance,
)
from bgtool.core.instances import compute_bbox_from_alpha, detect_instance_overlaps
from bgtool.models.cache_manager import ModelCacheManager
from bgtool.models.registry import BUILTIN_MODELS

SAM2_CONFIG_NAME = "configs/sam2.1/sam2.1_hiera_t.yaml"
SAM2_CHECKPOINT_FILENAME = "sam2.1_hiera_tiny.pt"
SAM2_CHECKPOINT_SHA256 = (
    "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"
)


def _check_cancel(cancel_token: CancellationToken | None) -> None:
    """Cooperatively abort if `cancel_token` has been cancelled."""
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()


def _validate_prompt_inputs(
    width: int,
    height: int,
    point_coords: Sequence[Sequence[float]] | np.ndarray | None,
    point_labels: Sequence[int] | np.ndarray | None,
    box: Sequence[float] | CropRect | np.ndarray | None,
    multimask_output: bool | None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, bool]:
    """Validate and normalize point/box prompts in source image coordinates."""
    if point_coords is None and box is None:
        raise ValueError("At least one of `point_coords` or `box` must be provided.")

    pts_arr: np.ndarray | None = None
    lbl_arr: np.ndarray | None = None
    if point_coords is not None:
        pts_arr = np.asarray(point_coords, dtype=np.float32)
        if pts_arr.ndim != 2 or pts_arr.shape[1] != 2 or pts_arr.shape[0] < 1:
            raise ValueError(
                f"point_coords must have shape (N, 2) with N >= 1, got {pts_arr.shape}."
            )
        if not np.all(np.isfinite(pts_arr)):
            raise ValueError("point_coords must contain finite numbers.")
        if np.any(pts_arr[:, 0] < 0.0) or np.any(pts_arr[:, 0] > float(width)):
            raise ValueError(f"point_coords x must lie within [0, {width}].")
        if np.any(pts_arr[:, 1] < 0.0) or np.any(pts_arr[:, 1] > float(height)):
            raise ValueError(f"point_coords y must lie within [0, {height}].")

        if point_labels is None:
            lbl_arr = np.ones((pts_arr.shape[0],), dtype=np.int32)
        else:
            lbl_arr = np.asarray(point_labels, dtype=np.int32)
            if lbl_arr.shape != (pts_arr.shape[0],):
                raise ValueError(
                    f"point_labels shape {lbl_arr.shape} must match ({pts_arr.shape[0]},)."
                )
            if not np.all((lbl_arr == 0) | (lbl_arr == 1)):
                raise ValueError("point_labels values must be 0 (negative) or 1 (positive).")

    box_arr: np.ndarray | None = None
    if box is not None:
        if isinstance(box, CropRect):
            box.validate_against(width, height)
            x1, y1, x2, y2 = box.as_box()
            box_arr = np.array([x1, y1, x2, y2], dtype=np.float32)
        else:
            raw_box = np.asarray(box, dtype=np.float32)
            if raw_box.shape != (4,) or not np.all(np.isfinite(raw_box)):
                raise ValueError(
                    f"box must be a 4-element (x1, y1, x2, y2) sequence, got {raw_box!r}."
                )
            x1, y1, x2, y2 = (
                float(raw_box[0]),
                float(raw_box[1]),
                float(raw_box[2]),
                float(raw_box[3]),
            )
            if not (0.0 <= x1 < x2 <= float(width) and 0.0 <= y1 < y2 <= float(height)):
                raise ValueError(
                    f"box ({x1}, {y1}, {x2}, {y2}) exceeds image bounds ({width}x{height})."
                )
            box_arr = raw_box

    if multimask_output is None:
        use_multimask = bool(pts_arr is not None and pts_arr.shape[0] == 1 and box_arr is None)
    else:
        use_multimask = bool(multimask_output)

    return pts_arr, lbl_arr, box_arr, use_multimask


def _remove_small_specks(mask_bool: np.ndarray, min_area: int) -> np.ndarray:
    """Clean small isolated connected specks via CPU OpenCV (avoids SAM2 `_C` dependency)."""
    if min_area <= 1 or not np.any(mask_bool):
        return mask_bool
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_bool.astype(np.uint8), connectivity=8
    )
    if num_cc <= 1:
        return mask_bool
    keep = np.zeros(num_cc, dtype=bool)
    for lbl in range(1, num_cc):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area:
            keep[lbl] = True
    return keep[labels]


def _build_candidate_instances(
    raw_masks: Sequence[np.ndarray] | np.ndarray,
    raw_scores: Sequence[float] | np.ndarray,
    document: ImageDocument,
    max_candidates: int,
) -> tuple[ObjectInstance, ...]:
    """Filter full-canvas backgrounds, clean specks, near-dedup (IoU>=0.95), and build ObjectInstances."""
    h, w = document.height, document.width
    min_area = max(16, int(0.0002 * h * w)) if (h * w > 4096) else 1

    fg_entries: list[tuple[float, int, np.ndarray]] = []
    bg_fallback: list[tuple[float, int, np.ndarray]] = []

    for seg_raw, score_raw in zip(raw_masks, raw_scores):
        clean_bool = _remove_small_specks(np.asarray(seg_raw, dtype=bool), min_area)
        area = int(np.count_nonzero(clean_bool))
        if area < min_area:
            continue

        area_ratio = float(area) / float(max(1, h * w))
        edges_touched = (
            int(np.any(clean_bool[0, :]))
            + int(np.any(clean_bool[-1, :]))
            + int(np.any(clean_bool[:, 0]))
            + int(np.any(clean_bool[:, -1]))
        )
        score = float(score_raw)
        if area_ratio > 0.85 and edges_touched >= 3:
            bg_fallback.append((score, area, clean_bool))
        else:
            fg_entries.append((score, area, clean_bool))

    pool = fg_entries if fg_entries else bg_fallback
    pool.sort(key=lambda item: (item[0], item[1]), reverse=True)

    # Deduplicate only near-identical masks (IoU >= 0.95); preserve overlapping/nested parts.
    kept: list[tuple[float, np.ndarray]] = []
    for score, area, cand_bool in pool:
        is_dup = False
        for _, prev_bool in kept:
            inter = int(np.count_nonzero(cand_bool & prev_bool))
            if inter == 0:
                continue
            union = area + int(np.count_nonzero(prev_bool)) - inter
            if union > 0 and (float(inter) / float(union)) >= 0.95:
                is_dup = True
                break
        if not is_dup:
            kept.append((score, cand_bool))
            if len(kept) >= max_candidates:
                break

    instances: list[ObjectInstance] = []
    next_idx = 1
    for score, seg_bool in kept:
        alpha = np.where(seg_bool, np.uint8(255), np.uint8(0))
        alpha = np.minimum(alpha, document.original_alpha).astype(np.uint8, copy=False)
        bbox = compute_bbox_from_alpha(alpha)
        if bbox is None:
            continue
        bbox.validate_against(w, h)
        instances.append(
            ObjectInstance(
                instance_id=f"obj_{next_idx:02d}",
                name=f"物件 {next_idx:02d}",
                bbox=bbox,
                mask=Mask(data=alpha, source="sam2.1-hiera-tiny"),
                source_model="sam2.1-hiera-tiny",
                quality_score=float(score),
                selected=True,
            )
        )
        next_idx += 1

    return detect_instance_overlaps(tuple(instances))


class Sam2ModelAdapter:
    """Offline SHA-256-verified SAM 2.1 Hiera Tiny adapter implementing `ModelAdapter`."""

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
        self._model: Any = None
        self._predictor: Any = None
        self._torch_device: str = "cpu"
        self.last_worker_stats: dict[str, float] | None = None

    def checkpoint_path(self) -> Path:
        """Return expected local checkpoint path inside `cache_manager.sam2_dir`."""
        return self._cache.sam2_dir / SAM2_CHECKPOINT_FILENAME

    def info(self) -> ModelInfo:
        """Return `ModelInfo` for `sam2.1-hiera-tiny` with resolved `local_path`."""
        base = BUILTIN_MODELS["sam2.1-hiera-tiny"]
        ckpt = self.checkpoint_path()
        return ModelInfo(
            model_id=base.model_id,
            display_name=base.display_name,
            backend=base.backend,
            source_url=base.source_url,
            revision=base.revision,
            license_name=base.license_name,
            sha256=base.sha256,
            capabilities=base.capabilities,
            local_path=ckpt if ckpt.is_file() else None,
            is_optional_p2=base.is_optional_p2,
        )

    def is_loaded(self) -> bool:
        """Return True if the adapter is marked loaded (or SAM2 model is resident)."""
        if self._isolated_worker:
            return self._loaded
        return self._model is not None

    def _verify_checkpoint(self) -> Path:
        ckpt = self.checkpoint_path()
        if not ckpt.is_file():
            raise ModelNotAvailableError(
                f"SAM 2.1 checkpoint missing at {ckpt}. "
                "Place or import sam2.1_hiera_tiny.pt before loading."
            )
        actual_sha = self._cache.compute_sha256(ckpt).lower()
        if actual_sha != SAM2_CHECKPOINT_SHA256.lower():
            raise ModelNotAvailableError(
                f"SHA-256 verification failed for '{SAM2_CHECKPOINT_FILENAME}' at {ckpt}: "
                f"expected {SAM2_CHECKPOINT_SHA256}, got {actual_sha}."
            )
        return ckpt

    def load(self, device: DevicePreference = DevicePreference.AUTO) -> None:
        """Verify checkpoint SHA-256 and prepare either isolated worker or in-process SAM 2."""
        self._cache.apply_process_env()
        ckpt = self._verify_checkpoint()

        if self._isolated_worker:
            self._device_pref = device
            self._loaded = True
            return

        if self._model is not None:
            return

        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        torch_device = (
            "cpu"
            if (device == DevicePreference.CPU or not torch.cuda.is_available())
            else "cuda"
        )
        model = build_sam2(
            SAM2_CONFIG_NAME,
            str(ckpt),
            device=torch_device,
            mode="eval",
        )
        model.to(dtype=torch.float32, device=torch_device)
        self._model = model
        self._predictor = SAM2ImagePredictor(model)
        self._torch_device = torch_device
        self._loaded = True

    def unload(self) -> None:
        """Release SAM 2 predictor/model references and trigger garbage collection."""
        self._loaded = False
        self._predictor = None
        self._model = None
        gc.collect()
        if "torch" in sys.modules:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _run_worker(
        self,
        document: ImageDocument,
        request_payload: dict[str, Any],
        cancel_token: CancellationToken | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        ipc_dir = self._cache.sam2_dir / "_worker_tmp" / uuid.uuid4().hex
        ipc_dir.mkdir(parents=True, exist_ok=True)
        rgb_path = ipc_dir / "input_rgb.npy"
        req_path = ipc_dir / "request.json"
        npz_path = ipc_dir / "output_masks.npz"
        stats_path = ipc_dir / "worker_stats.json"

        np.save(rgb_path, np.array(document.rgba[..., :3], dtype=np.uint8, copy=True))
        with open(req_path, "w", encoding="utf-8") as fh:
            json.dump(request_payload, fh)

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
            "bgtool.models.sam2_adapter",
            "--worker",
            "--cache-root",
            str(self._cache.cache_root),
            "--device",
            self._device_pref.value,
            "--input-rgb",
            str(rgb_path),
            "--request-json",
            str(req_path),
            "--output-npz",
            str(npz_path),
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
                    f"SAM 2.1 worker failed (rc={proc.returncode}): {detail}"
                )

            _check_cancel(cancel_token)
            if not npz_path.is_file():
                raise ModelInferenceError(
                    "SAM 2.1 worker exited without writing output masks."
                )

            with np.load(npz_path) as data:
                masks_arr = np.array(data["masks"], copy=True)
                scores_arr = np.array(data["scores"], copy=True)

            if stats_path.is_file():
                with open(stats_path, "r", encoding="utf-8") as fh:
                    self.last_worker_stats = json.load(fh)
            else:
                self.last_worker_stats = None

            return masks_arr, scores_arr
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2.0)
            shutil.rmtree(ipc_dir, ignore_errors=True)

    def _generate_raw_candidates_in_process(
        self,
        rgb: np.ndarray,
        points_per_side: int,
        pred_iou_thresh: float,
        stability_score_thresh: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        import torch
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

        auto_gen = SAM2AutomaticMaskGenerator(
            self._model,
            points_per_side=points_per_side,
            pred_iou_thresh=pred_iou_thresh,
            stability_score_thresh=stability_score_thresh,
            min_mask_region_area=0,  # Avoid Windows missing `_C` UserWarning
        )
        try:
            with torch.no_grad():
                raw = auto_gen.generate(rgb)
        except Exception as exc:
            raise ModelInferenceError(
                f"SAM 2.1 automatic mask generation failed: {exc}"
            ) from exc

        if not raw:
            h, w = rgb.shape[:2]
            return np.zeros((0, h, w), dtype=bool), np.zeros((0,), dtype=np.float32)

        masks_arr = np.stack(
            [np.asarray(item["segmentation"], dtype=bool) for item in raw], axis=0
        )
        scores_arr = np.array(
            [float(item.get("predicted_iou", 0.0)) for item in raw], dtype=np.float32
        )
        return masks_arr, scores_arr

    def _predict_prompt_in_process(
        self,
        rgb: np.ndarray,
        point_coords: np.ndarray | None,
        point_labels: np.ndarray | None,
        box: np.ndarray | None,
        multimask_output: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        import torch

        try:
            with torch.no_grad():
                self._predictor.set_image(rgb)
                masks, scores, _ = self._predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    box=box,
                    multimask_output=multimask_output,
                )
        except Exception as exc:
            raise ModelInferenceError(
                f"SAM 2.1 prompt prediction failed: {exc}"
            ) from exc

        best_idx = int(np.argmax(scores)) if len(scores) > 1 else 0
        best_mask = (np.asarray(masks[best_idx]) > 0)[None, ...]
        best_score = np.array([float(scores[best_idx])], dtype=np.float32)
        return best_mask, best_score

    def generate_candidates(
        self,
        document: ImageDocument,
        points_per_side: int = 12,
        pred_iou_thresh: float = 0.70,
        stability_score_thresh: float = 0.80,
        max_candidates: int = 32,
        cancel_token: CancellationToken | None = None,
    ) -> tuple[ObjectInstance, ...]:
        """Generate multi-object foreground candidates using SAM 2.1 automatic mask generator."""
        _check_cancel(cancel_token)
        if not self.is_loaded():
            raise ModelNotAvailableError(
                "SAM 2.1 model is not loaded. Call load() first."
            )

        if self._isolated_worker:
            masks_arr, scores_arr = self._run_worker(
                document,
                {
                    "mode": "candidates",
                    "points_per_side": int(points_per_side),
                    "pred_iou_thresh": float(pred_iou_thresh),
                    "stability_score_thresh": float(stability_score_thresh),
                },
                cancel_token,
            )
        else:
            rgb_copy = np.array(document.rgba[..., :3], dtype=np.uint8, copy=True)
            masks_arr, scores_arr = self._generate_raw_candidates_in_process(
                rgb_copy,
                points_per_side=int(points_per_side),
                pred_iou_thresh=float(pred_iou_thresh),
                stability_score_thresh=float(stability_score_thresh),
            )
            _check_cancel(cancel_token)

        return _build_candidate_instances(
            masks_arr,
            scores_arr,
            document=document,
            max_candidates=max(1, int(max_candidates)),
        )

    def predict_prompt(
        self,
        document: ImageDocument,
        point_coords: Sequence[Sequence[float]] | np.ndarray | None = None,
        point_labels: Sequence[int] | np.ndarray | None = None,
        box: Sequence[float] | CropRect | np.ndarray | None = None,
        multimask_output: bool | None = None,
        instance_id: str = "obj_prompt_01",
        name: str = "物件 01",
        cancel_token: CancellationToken | None = None,
    ) -> ObjectInstance:
        """Predict a single foreground `ObjectInstance` from point and/or box prompts."""
        _check_cancel(cancel_token)
        pts_arr, lbl_arr, box_arr, use_multimask = _validate_prompt_inputs(
            width=document.width,
            height=document.height,
            point_coords=point_coords,
            point_labels=point_labels,
            box=box,
            multimask_output=multimask_output,
        )
        if not self.is_loaded():
            raise ModelNotAvailableError(
                "SAM 2.1 model is not loaded. Call load() first."
            )

        if self._isolated_worker:
            masks_arr, scores_arr = self._run_worker(
                document,
                {
                    "mode": "prompt",
                    "point_coords": pts_arr.tolist() if pts_arr is not None else None,
                    "point_labels": lbl_arr.tolist() if lbl_arr is not None else None,
                    "box": box_arr.tolist() if box_arr is not None else None,
                    "multimask_output": use_multimask,
                },
                cancel_token,
            )
        else:
            rgb_copy = np.array(document.rgba[..., :3], dtype=np.uint8, copy=True)
            masks_arr, scores_arr = self._predict_prompt_in_process(
                rgb_copy,
                point_coords=pts_arr,
                point_labels=lbl_arr,
                box=box_arr,
                multimask_output=use_multimask,
            )
            _check_cancel(cancel_token)

        if masks_arr.shape[0] == 0:
            raise ModelInferenceError("SAM 2.1 prompt prediction returned no masks.")

        alpha = np.where(masks_arr[0] > 0, np.uint8(255), np.uint8(0))
        alpha = np.minimum(alpha, document.original_alpha).astype(np.uint8, copy=False)
        bbox = compute_bbox_from_alpha(alpha)
        if bbox is None:
            raise ModelInferenceError(
                "SAM 2.1 prompt produced an empty mask after original_alpha clamping."
            )
        bbox.validate_against(document.width, document.height)
        return ObjectInstance(
            instance_id=instance_id,
            name=name,
            bbox=bbox,
            mask=Mask(data=alpha, source="sam2.1-hiera-tiny"),
            source_model="sam2.1-hiera-tiny",
            quality_score=float(scores_arr[0]),
            selected=True,
        )

    def predict_mask(
        self,
        document: ImageDocument,
        cancel_token: CancellationToken | None = None,
        **kwargs: Any,
    ) -> Mask:
        """Implement `ModelAdapter.predict_mask` for prompted or automatic candidate fusion."""
        _check_cancel(cancel_token)
        if "point_coords" in kwargs or "box" in kwargs:
            inst = self.predict_prompt(
                document,
                point_coords=kwargs.get("point_coords"),
                point_labels=kwargs.get("point_labels"),
                box=kwargs.get("box"),
                multimask_output=kwargs.get("multimask_output"),
                cancel_token=cancel_token,
            )
            return inst.mask

        candidates = self.generate_candidates(
            document,
            points_per_side=int(kwargs.get("points_per_side", 12)),
            pred_iou_thresh=float(kwargs.get("pred_iou_thresh", 0.70)),
            stability_score_thresh=float(kwargs.get("stability_score_thresh", 0.80)),
            max_candidates=int(kwargs.get("max_candidates", 32)),
            cancel_token=cancel_token,
        )
        if not candidates:
            return Mask(
                data=np.zeros((document.height, document.width), dtype=np.uint8),
                source="sam2.1-hiera-tiny",
            )
        acc = np.zeros((document.height, document.width), dtype=np.uint8)
        for inst in candidates:
            acc = np.maximum(acc, inst.mask.data)
        acc = np.minimum(acc, document.original_alpha).astype(np.uint8, copy=False)
        return Mask(data=acc, source="sam2.1-hiera-tiny")


def _run_worker_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated SAM 2.1 inference worker.")
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--device", type=str, default=DevicePreference.AUTO.value)
    parser.add_argument("--input-rgb", type=Path, required=True)
    parser.add_argument("--request-json", type=Path, required=True)
    parser.add_argument("--output-npz", type=Path, required=True)
    parser.add_argument("--stats-json", type=Path, required=True)
    args = parser.parse_args(argv)

    cache = ModelCacheManager(args.cache_root)
    cache.apply_process_env()

    rgb = np.load(args.input_rgb)
    with open(args.request_json, "r", encoding="utf-8") as fh:
        req = json.load(fh)

    adapter = Sam2ModelAdapter(cache, offline_only=True, isolated_worker=False)
    t_load0 = time.perf_counter()
    adapter.load(DevicePreference(args.device))
    load_s = time.perf_counter() - t_load0

    t_inf0 = time.perf_counter()
    if req["mode"] == "candidates":
        masks_arr, scores_arr = adapter._generate_raw_candidates_in_process(
            rgb,
            points_per_side=int(req.get("points_per_side", 12)),
            pred_iou_thresh=float(req.get("pred_iou_thresh", 0.70)),
            stability_score_thresh=float(req.get("stability_score_thresh", 0.80)),
        )
    elif req["mode"] == "prompt":
        pts = (
            np.asarray(req["point_coords"], dtype=np.float32)
            if req.get("point_coords") is not None
            else None
        )
        lbls = (
            np.asarray(req["point_labels"], dtype=np.int32)
            if req.get("point_labels") is not None
            else None
        )
        box = (
            np.asarray(req["box"], dtype=np.float32)
            if req.get("box") is not None
            else None
        )
        masks_arr, scores_arr = adapter._predict_prompt_in_process(
            rgb,
            point_coords=pts,
            point_labels=lbls,
            box=box,
            multimask_output=bool(req.get("multimask_output", True)),
        )
    else:
        raise ValueError(f"Unknown SAM2 worker mode: {req.get('mode')!r}")
    infer_s = time.perf_counter() - t_inf0

    np.savez(args.output_npz, masks=masks_arr.astype(bool, copy=False), scores=scores_arr)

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
