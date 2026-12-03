"""Offline-capable rembg ONNX model adapter implementing ModelAdapter."""

from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from bgtool.core.contracts import (
    CancellationToken,
    DevicePreference,
    ImageDocument,
    Mask,
    ModelDownloadError,
    ModelInferenceError,
    ModelInfo,
    ModelNotAvailableError,
)
from bgtool.models.cache_manager import ModelCacheManager
from bgtool.models.registry import BUILTIN_MODELS

REMBG_DOWNLOAD_SPECS: dict[str, dict[str, str]] = {
    "birefnet-general": {
        "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx",
        "md5": "7a35a0141cbbc80de11d9c9a28f52697",
        "filename": "birefnet-general.onnx",
        "license": "MIT",
    },
    "birefnet-general-lite": {
        "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        "md5": "4fab47adc4ff364be1713e97b7e66334",
        "filename": "birefnet-general-lite.onnx",
        "license": "MIT",
    },
    "isnet-anime": {
        "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-anime.onnx",
        "md5": "6f184e756bb3bd901c8849220a83e38e",
        "filename": "isnet-anime.onnx",
        "license": "Apache 2.0 / MIT",
    },
    "u2net": {
        "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx",
        "md5": "60024c5c889badc19c04ad937298a77b",
        "filename": "u2net.onnx",
        "license": "Apache 2.0",
    },
}


def _check_cancel(cancel_token: CancellationToken | None) -> None:
    """Cooperatively abort if `cancel_token` has been cancelled."""
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()


def _rembg_package_version() -> str:
    """Return installed rembg package version string."""
    try:
        return importlib.metadata.version("rembg")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


class RembgModelAdapter:
    """Adapter wrapping a rembg ONNX session with local cache & checksum enforcement."""

    def __init__(
        self,
        model_id: str,
        cache_manager: ModelCacheManager,
        offline_only: bool = False,
        allow_auto_download: bool = False,
    ) -> None:
        if model_id not in REMBG_DOWNLOAD_SPECS:
            raise ModelNotAvailableError(
                f"Unsupported rembg model_id '{model_id}'. Supported: {sorted(REMBG_DOWNLOAD_SPECS)}"
            )
        self._model_id = model_id
        self._cache = cache_manager
        self._offline_only = bool(offline_only)
        self._allow_auto_download = bool(allow_auto_download)
        self._session: Any = None

    def expected_onnx_path(self) -> Path:
        """Return expected local `.onnx` file path inside `cache_manager.rembg_dir`."""
        return self._cache.rembg_dir / f"{self._model_id}.onnx"

    def info(self) -> ModelInfo:
        """Return `ModelInfo` populated with current `local_path` if present."""
        base = BUILTIN_MODELS[self._model_id]
        onnx_path = self.expected_onnx_path()
        local_path = onnx_path if onnx_path.is_file() else None
        manifest = self._cache.load_manifest()
        entry = manifest.get("models", {}).get(self._model_id)
        sha256 = str(entry["sha256"]) if isinstance(entry, dict) and entry.get("sha256") else base.sha256
        return ModelInfo(
            model_id=base.model_id,
            display_name=base.display_name,
            backend=base.backend,
            source_url=base.source_url,
            revision=base.revision,
            license_name=base.license_name,
            sha256=sha256,
            capabilities=base.capabilities,
            local_path=local_path,
            is_optional_p2=base.is_optional_p2,
        )

    def is_loaded(self) -> bool:
        """Return True when the underlying ONNX session is loaded in memory."""
        return self._session is not None

    def download_if_needed(self, force: bool = False) -> Path:
        """Download `.onnx` weight into cache via temp file, verify MD5, and record SHA-256."""
        target = self.expected_onnx_path()
        spec = REMBG_DOWNLOAD_SPECS[self._model_id]
        expected_md5 = spec["md5"].lower()

        if self._offline_only:
            if not force and target.is_file() and self._cache.compute_md5(target).lower() == expected_md5:
                return target
            raise ModelDownloadError(
                f"Cannot download '{self._model_id}' while offline_only=True. "
                f"Import a local .onnx weight into {target}."
            )

        self._cache.ensure_dirs()
        if not force and target.is_file():
            actual_md5 = self._cache.compute_md5(target).lower()
            if actual_md5 == expected_md5:
                manifest = self._cache.load_manifest()
                if self._model_id not in manifest.get("models", {}):
                    self._cache.record_model_artifact(
                        model_id=self._model_id,
                        backend="rembg",
                        package_version=_rembg_package_version(),
                        source_url=spec["url"],
                        revision=BUILTIN_MODELS[self._model_id].revision,
                        file_path=target,
                        license_name=spec["license"],
                        cpu_supported=True,
                    )
                return target

        tmp_path: Path | None = None
        md5_hash = hashlib.md5()
        try:
            with tempfile.NamedTemporaryFile(
                dir=target.parent,
                prefix=f".tmp_{self._model_id}_",
                suffix=".onnx",
                delete=False,
            ) as tmp_fh:
                tmp_path = Path(tmp_fh.name)
                with urllib.request.urlopen(spec["url"], timeout=60) as resp:
                    while True:
                        chunk = resp.read(1_048_576)
                        if not chunk:
                            break
                        tmp_fh.write(chunk)
                        md5_hash.update(chunk)
                tmp_fh.flush()
                os.fsync(tmp_fh.fileno())
        except Exception as exc:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise ModelDownloadError(
                f"Failed to download '{self._model_id}' from {spec['url']}: {exc}. "
                f"Retry later or import local .onnx weight into {target}."
            ) from exc

        actual_md5 = md5_hash.hexdigest().lower()
        if actual_md5 != expected_md5:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise ModelDownloadError(
                f"MD5 verification failed for '{self._model_id}': "
                f"expected {expected_md5}, got {actual_md5}. "
                f"Retry download or import a verified local .onnx weight into {target}."
            )

        os.replace(tmp_path, target)
        self._cache.record_model_artifact(
            model_id=self._model_id,
            backend="rembg",
            package_version=_rembg_package_version(),
            source_url=spec["url"],
            revision=BUILTIN_MODELS[self._model_id].revision,
            file_path=target,
            license_name=spec["license"],
            cpu_supported=True,
        )
        return target

    def load(self, device: DevicePreference = DevicePreference.AUTO) -> None:
        """Verify local weight, configure U2NET_HOME, and load the rembg ONNX session."""
        if self._session is not None:
            return

        self._cache.apply_process_env()
        onnx_path = self.expected_onnx_path()

        if not onnx_path.is_file():
            if self._offline_only or not self._allow_auto_download:
                raise ModelNotAvailableError(
                    f"Model weights for '{self._model_id}' are missing at {onnx_path}. "
                    "Enable download or import local .onnx weight."
                )
            onnx_path = self.download_if_needed()

        manifest = self._cache.load_manifest()
        entry = manifest.get("models", {}).get(self._model_id)
        if isinstance(entry, dict) and entry.get("sha256"):
            expected_sha = str(entry["sha256"]).lower()
            actual_sha = self._cache.compute_sha256(onnx_path).lower()
            if actual_sha != expected_sha:
                raise ModelNotAvailableError(
                    f"Corrupted local weight for '{self._model_id}' at {onnx_path}: "
                    f"expected SHA-256 {expected_sha}, got {actual_sha}."
                )

        import onnxruntime as ort
        from rembg.sessions import sessions as rembg_sessions

        if self._model_id not in rembg_sessions:
            raise ModelNotAvailableError(
                f"rembg does not provide session '{self._model_id}'."
            )

        available_providers = ort.get_available_providers()
        if device == DevicePreference.CPU or "CUDAExecutionProvider" not in available_providers:
            providers = ["CPUExecutionProvider"]
        else:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        sess_opts = ort.SessionOptions()
        sess_opts.enable_cpu_mem_arena = False
        sess_opts.enable_mem_pattern = False
        sess_opts.intra_op_num_threads = min(8, max(1, os.cpu_count() or 4))
        sess_opts.inter_op_num_threads = 1
        session_cls = rembg_sessions[self._model_id]
        self._session = session_cls(
            model_name=self._model_id,
            sess_opts=sess_opts,
            providers=providers,
        )

    def unload(self) -> None:
        """Release the ONNX InferenceSession and trigger garbage collection."""
        if self._session is not None:
            if hasattr(self._session, "inner_session"):
                self._session.inner_session = None
            self._session = None
        gc.collect()

    def predict_mask(
        self,
        document: ImageDocument,
        cancel_token: CancellationToken | None = None,
        **kwargs: Any,
    ) -> Mask:
        """Run rembg segmentation and return an 8-bit Mask clamped by original_alpha."""
        _check_cancel(cancel_token)
        if self._session is None:
            raise ModelNotAvailableError(
                f"Model '{self._model_id}' is not loaded. Call load() before predict_mask()."
            )

        rgb_copy = np.array(document.rgba[..., :3], dtype=np.uint8, copy=True)
        pil_rgb = Image.fromarray(rgb_copy, mode="RGB")

        try:
            outputs = self._session.predict(pil_rgb)
        except Exception as exc:
            raise ModelInferenceError(
                f"Inference failed for '{self._model_id}': {exc}"
            ) from exc

        _check_cancel(cancel_token)

        if not outputs:
            raise ModelInferenceError(
                f"Model '{self._model_id}' returned no output masks."
            )

        mask_img = outputs[0]
        if mask_img.mode != "L":
            mask_img = mask_img.convert("L")
        if mask_img.size != (document.width, document.height):
            mask_img = mask_img.resize(
                (document.width, document.height),
                Image.Resampling.LANCZOS,
            )

        alpha = np.asarray(mask_img, dtype=np.uint8)
        alpha = np.minimum(alpha, document.original_alpha).astype(np.uint8, copy=False)
        return Mask(data=alpha, source=self._model_id)
