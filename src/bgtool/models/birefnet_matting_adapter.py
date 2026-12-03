"""Audited local-snapshot adapter for ZhengPeng7/BiRefNet-matting (no trust_remote_code)."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from bgtool.core.contracts import (
    CancellationToken,
    DevicePreference,
    ImageDocument,
    Mask,
    ModelInferenceError,
    ModelInfo,
    ModelNotAvailableError,
)
from bgtool.models.cache_manager import ModelCacheManager
from bgtool.models.registry import BUILTIN_MODELS

BIREFNET_MATTING_REVISION = "eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9"

AUDITED_FILES_SHA256: dict[str, str] = {
    "BiRefNet_config.py": "e7b8c2a74f6cea6a59553d517f71d47f2c1d90e670a13416af17c25fe2f3dc52",
    "config.json": "b2b235983b80fbff325976ca517bb7eda25e915b84a97b150eca41266cf8a13b",
    "birefnet.py": "2a45b4e0ece72d7c4212bca1a988e7d7e52bfe9f98ec59c58b8809c8a8b7a831",
    "model.safetensors": "a9875de5b1e6c8eb5fdaa8c727a82927ce442cdc87ba3abee6a77e6fa46c25bb",
}

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _check_cancel(cancel_token: CancellationToken | None) -> None:
    """Cooperatively abort if `cancel_token` has been cancelled."""
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()


class BiRefNetMattingAdapter:
    """Offline SHA-256-verified PyTorch adapter for BiRefNet-matting.

    When `isolated_worker=True` (default), `predict_mask()` executes inference in a
    short-lived child process so PyTorch's CPU allocator heap is 100% reclaimed by the
    OS upon exit rather than remaining pinned in the main process.
    """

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
        self._torch_device: str = "cpu"
        self._loaded_modules: list[str] = []
        self.last_worker_stats: dict[str, float] | None = None

    def snapshot_dir(self) -> Path:
        """Return audited local snapshot directory inside `cache_manager.hf_dir`."""
        return (
            self._cache.hf_dir
            / "birefnet_matting_audit"
            / BIREFNET_MATTING_REVISION
        )

    def info(self) -> ModelInfo:
        """Return `ModelInfo` for `birefnet-matting` with resolved `local_path`."""
        base = BUILTIN_MODELS["birefnet-matting"]
        snap = self.snapshot_dir()
        return ModelInfo(
            model_id=base.model_id,
            display_name=base.display_name,
            backend=base.backend,
            source_url=base.source_url,
            revision=base.revision,
            license_name=base.license_name,
            sha256=base.sha256,
            capabilities=base.capabilities,
            local_path=snap if snap.is_dir() else None,
            is_optional_p2=base.is_optional_p2,
        )

    def is_loaded(self) -> bool:
        """Return True if the adapter is marked loaded (or PyTorch model is resident)."""
        if self._isolated_worker:
            return self._loaded
        return self._model is not None

    def _verify_audited_snapshot(self) -> Path:
        """Verify all 4 audited files exist and match their pinned SHA-256 digests."""
        snap = self.snapshot_dir()
        if not snap.is_dir():
            raise ModelNotAvailableError(
                f"Audited BiRefNet-matting snapshot directory missing: {snap}"
            )

        for rel_name, expected_sha in AUDITED_FILES_SHA256.items():
            file_path = snap / rel_name
            if not file_path.is_file():
                raise ModelNotAvailableError(
                    f"Missing audited BiRefNet-matting file: {file_path}"
                )
            actual_sha = self._cache.compute_sha256(file_path).lower()
            if actual_sha != expected_sha.lower():
                raise ModelNotAvailableError(
                    f"SHA-256 verification failed for '{rel_name}' at {file_path}: "
                    f"expected {expected_sha}, got {actual_sha}."
                )
        return snap

    def load(self, device: DevicePreference = DevicePreference.AUTO) -> None:
        """Verify audited snapshot SHA-256s and prepare either worker or in-process model."""
        self._cache.apply_process_env()
        snap = self._verify_audited_snapshot()

        if self._isolated_worker:
            self._device_pref = device
            self._loaded = True
            return

        if self._model is not None:
            return

        import torch
        from safetensors.torch import load_file

        pkg_name = f"_audited_birefnet_matting_{uuid.uuid4().hex[:8]}"
        registered: list[str] = []
        try:
            init_file = snap / "__init__.py"
            entry_file = init_file if init_file.is_file() else (snap / "BiRefNet_config.py")
            pkg_spec = importlib.util.spec_from_file_location(
                pkg_name,
                str(entry_file),
                submodule_search_locations=[str(snap)],
            )
            if pkg_spec is None:
                raise ModelNotAvailableError(
                    "Failed to create package spec for BiRefNet-matting."
                )
            pkg_mod = importlib.util.module_from_spec(pkg_spec)
            pkg_mod.__path__ = [str(snap)]  # type: ignore[attr-defined]
            sys.modules[pkg_name] = pkg_mod
            registered.append(pkg_name)

            cfg_name = f"{pkg_name}.BiRefNet_config"
            cfg_spec = importlib.util.spec_from_file_location(
                cfg_name, str(snap / "BiRefNet_config.py")
            )
            if cfg_spec is None or cfg_spec.loader is None:
                raise ModelNotAvailableError("Failed to load BiRefNet_config.py spec.")
            cfg_mod = importlib.util.module_from_spec(cfg_spec)
            sys.modules[cfg_name] = cfg_mod
            registered.append(cfg_name)
            cfg_spec.loader.exec_module(cfg_mod)

            mdl_name = f"{pkg_name}.birefnet"
            mdl_spec = importlib.util.spec_from_file_location(
                mdl_name, str(snap / "birefnet.py")
            )
            if mdl_spec is None or mdl_spec.loader is None:
                raise ModelNotAvailableError("Failed to load birefnet.py spec.")
            mdl_mod = importlib.util.module_from_spec(mdl_spec)
            sys.modules[mdl_name] = mdl_mod
            registered.append(mdl_name)
            mdl_spec.loader.exec_module(mdl_mod)

            cfg = cfg_mod.BiRefNetConfig(bb_pretrained=False)
            model = mdl_mod.BiRefNet(bb_pretrained=False, config=cfg)
            state_dict = load_file(str(snap / "model.safetensors"), device="cpu")
            model.load_state_dict(state_dict, strict=True)

            torch_device = (
                "cpu"
                if (device == DevicePreference.CPU or not torch.cuda.is_available())
                else "cuda"
            )
            model.to(dtype=torch.float32, device=torch_device)
            model.eval()

            self._model = model
            self._torch_device = torch_device
            self._loaded_modules = registered
            self._loaded = True
        except Exception:
            for mod_name in reversed(registered):
                sys.modules.pop(mod_name, None)
            raise

    def unload(self) -> None:
        """Release PyTorch model, drop temporary module entries, and collect garbage."""
        self._loaded = False
        self._model = None
        for mod_name in reversed(self._loaded_modules):
            sys.modules.pop(mod_name, None)
        self._loaded_modules.clear()
        gc.collect()
        if "torch" in sys.modules:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _predict_in_process(
        self,
        document: ImageDocument,
        cancel_token: CancellationToken | None,
    ) -> Mask:
        import torch

        rgb_copy = np.array(document.rgba[..., :3], dtype=np.uint8, copy=True)
        pil_resized = Image.fromarray(rgb_copy, mode="RGB").resize(
            (1024, 1024), Image.Resampling.BILINEAR
        )
        rgb_f32 = np.asarray(pil_resized, dtype=np.float32) / 255.0
        norm_hwc = (rgb_f32 - _IMAGENET_MEAN) / _IMAGENET_STD
        norm_chw = np.ascontiguousarray(norm_hwc.transpose((2, 0, 1)))
        inp = (
            torch.from_numpy(norm_chw)
            .unsqueeze(0)
            .to(dtype=torch.float32, device=self._torch_device)
        )

        try:
            with torch.no_grad():
                pred = self._model(inp)[-1].sigmoid()[0, 0].detach().cpu().numpy()
        except Exception as exc:
            raise ModelInferenceError(
                f"BiRefNet-matting inference failed: {exc}"
            ) from exc

        _check_cancel(cancel_token)

        resized = cv2.resize(
            pred.astype(np.float32, copy=False),
            (document.width, document.height),
            interpolation=cv2.INTER_LINEAR,
        )
        alpha = np.clip(np.rint(resized * 255.0), 0.0, 255.0).astype(np.uint8)
        alpha = np.minimum(alpha, document.original_alpha).astype(np.uint8, copy=False)
        return Mask(data=alpha, source="birefnet-matting")

    def _predict_in_worker(
        self,
        document: ImageDocument,
        cancel_token: CancellationToken | None,
    ) -> Mask:
        ipc_dir = self._cache.hf_dir / "_worker_tmp" / uuid.uuid4().hex
        ipc_dir.mkdir(parents=True, exist_ok=True)
        rgb_path = ipc_dir / "input_rgb.npy"
        mask_path = ipc_dir / "output_mask.npy"
        stats_path = ipc_dir / "worker_stats.json"

        np.save(rgb_path, np.array(document.rgba[..., :3], dtype=np.uint8, copy=True))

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
            "bgtool.models.birefnet_matting_adapter",
            "--worker",
            "--cache-root",
            str(self._cache.cache_root),
            "--device",
            self._device_pref.value,
            "--input-rgb",
            str(rgb_path),
            "--output-mask",
            str(mask_path),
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
                    f"BiRefNet-matting worker failed (rc={proc.returncode}): {detail}"
                )

            _check_cancel(cancel_token)
            if not mask_path.is_file():
                raise ModelInferenceError(
                    "BiRefNet-matting worker exited without writing output mask."
                )

            alpha = np.load(mask_path).astype(np.uint8, copy=False)
            if stats_path.is_file():
                with open(stats_path, "r", encoding="utf-8") as fh:
                    self.last_worker_stats = json.load(fh)
            else:
                self.last_worker_stats = None

            alpha = np.minimum(alpha, document.original_alpha).astype(np.uint8, copy=False)
            return Mask(data=alpha, source="birefnet-matting")
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2.0)
            shutil.rmtree(ipc_dir, ignore_errors=True)

    def predict_mask(
        self,
        document: ImageDocument,
        cancel_token: CancellationToken | None = None,
        **kwargs: Any,
    ) -> Mask:
        """Run BiRefNet-matting inference and return an 8-bit Mask clamped by original_alpha."""
        _check_cancel(cancel_token)
        if not self.is_loaded():
            raise ModelNotAvailableError(
                "BiRefNet-matting model is not loaded. Call load() first."
            )

        if self._isolated_worker:
            return self._predict_in_worker(document, cancel_token)
        return self._predict_in_process(document, cancel_token)


def _run_worker_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated BiRefNet-matting inference worker.")
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--device", type=str, default=DevicePreference.AUTO.value)
    parser.add_argument("--input-rgb", type=Path, required=True)
    parser.add_argument("--output-mask", type=Path, required=True)
    parser.add_argument("--stats-json", type=Path, required=True)
    args = parser.parse_args(argv)

    cache = ModelCacheManager(args.cache_root)
    cache.apply_process_env()

    rgb = np.load(args.input_rgb)
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    rgba = np.dstack([rgb.astype(np.uint8, copy=False), np.full((h, w), 255, dtype=np.uint8)])
    doc = ImageDocument(
        document_id="worker-doc",
        version=1,
        source_path=args.input_rgb,
        source_sha256="0" * 64,
        width=w,
        height=h,
        rgba=rgba,
        original_alpha=rgba[..., 3].copy(),
        had_alpha=False,
        color_mode="RGB",
    )

    adapter = BiRefNetMattingAdapter(cache, offline_only=True, isolated_worker=False)
    t_load0 = time.perf_counter()
    adapter.load(DevicePreference(args.device))
    load_s = time.perf_counter() - t_load0

    t_inf0 = time.perf_counter()
    mask = adapter.predict_mask(doc)
    infer_s = time.perf_counter() - t_inf0

    np.save(args.output_mask, mask.data)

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
