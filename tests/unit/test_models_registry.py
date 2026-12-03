"""Unit tests for bgtool.models (cache manager, registry, and rembg adapter contracts)."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import urllib.error
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bgtool.core.contracts import (
    DevicePreference,
    ImageDocument,
    JobCancelledError,
    Mask,
    ModelAdapter,
    ModelCapability,
    ModelDownloadError,
    ModelInfo,
    ModelNotAvailableError,
)
from bgtool.models import (
    BUILTIN_MODELS,
    REMBG_DOWNLOAD_SPECS,
    ModelCacheManager,
    ModelRegistry,
    RembgModelAdapter,
    get_default_cache_root,
)


class _StubCancelToken:
    def __init__(self, cancelled: bool = False) -> None:
        self._cancelled = cancelled

    def is_cancelled(self) -> bool:
        return self._cancelled

    def raise_if_cancelled(self) -> None:
        if self._cancelled:
            raise JobCancelledError("Cancelled in unit test.")


class _FakeAdapter:
    """In-memory ModelAdapter stub solely for testing ModelRegistry exclusive loading."""

    def __init__(self, model_id: str, events: list[str]) -> None:
        self._model_id = model_id
        self._loaded = False
        self._events = events

    def info(self) -> ModelInfo:
        return BUILTIN_MODELS[self._model_id]

    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, device: DevicePreference = DevicePreference.AUTO) -> None:
        self._loaded = True
        self._events.append(f"load:{self._model_id}:{device.value}")

    def unload(self) -> None:
        if self._loaded:
            self._loaded = False
            self._events.append(f"unload:{self._model_id}")

    def predict_mask(
        self,
        document: ImageDocument,
        cancel_token: Any = None,
        **kwargs: Any,
    ) -> Mask:
        return Mask(data=document.original_alpha.copy(), source=self._model_id)


def _make_doc(width: int = 32, height: int = 32) -> ImageDocument:
    rgba = np.full((height, width, 4), 255, dtype=np.uint8)
    return ImageDocument(
        document_id="unit-doc",
        version=1,
        source_path=Path("unit-doc.png"),
        source_sha256="0" * 64,
        width=width,
        height=height,
        rgba=rgba,
        original_alpha=rgba[..., 3].copy(),
        had_alpha=False,
        color_mode="RGB",
    )


def test_default_cache_root_and_env_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cache root must honor BGTOOL_MODELS_DIR and isolate U2NET_HOME, HF_HOME, TORCH_HOME."""
    override = tmp_path / "custom_models"
    monkeypatch.setenv("BGTOOL_MODELS_DIR", str(override))
    assert get_default_cache_root() == override.resolve()

    monkeypatch.delenv("BGTOOL_MODELS_DIR", raising=False)
    fake_local = tmp_path / "localappdata"
    monkeypatch.setenv("LOCALAPPDATA", str(fake_local))
    assert get_default_cache_root() == (fake_local / "bgtool" / "models").resolve()

    cache_root = tmp_path / "isolated_cache"
    mgr = ModelCacheManager(cache_root)
    assert not mgr.rembg_dir.exists()

    env_map = mgr.apply_process_env()
    assert mgr.rembg_dir.is_dir()
    assert mgr.hf_dir.is_dir()
    assert mgr.torch_dir.is_dir()
    assert mgr.sam2_dir.is_dir()
    assert os.environ["U2NET_HOME"] == str(mgr.rembg_dir)
    assert os.environ["HF_HOME"] == str(mgr.hf_dir)
    assert os.environ["TORCH_HOME"] == str(mgr.torch_dir)
    assert env_map["U2NET_HOME"] == str(mgr.rembg_dir)


def test_manifest_persistence_and_local_weight_import(tmp_path: Path) -> None:
    """import_local_weight must verify checksums, copy atomically, and update manifest.json."""
    mgr = ModelCacheManager(tmp_path / "cache")
    src_weight = tmp_path / "source_weight.onnx"
    payload = b"dummy-onnx-bytes-for-checksum-verification-123456"
    src_weight.write_bytes(payload)

    expected_sha = hashlib.sha256(payload).hexdigest()
    expected_md5 = hashlib.md5(payload).hexdigest()

    # Checksum mismatch rejections
    with pytest.raises(ModelDownloadError):
        mgr.import_local_weight(
            model_id="isnet-anime",
            src_path=src_weight,
            backend="rembg",
            target_rel_path="rembg/isnet-anime.onnx",
            expected_sha256="0" * 64,
        )

    with pytest.raises(ModelDownloadError):
        mgr.import_local_weight(
            model_id="isnet-anime",
            src_path=src_weight,
            backend="rembg",
            target_rel_path="rembg/isnet-anime.onnx",
            expected_md5="0" * 32,
        )

    # Path traversal rejection
    with pytest.raises(ModelDownloadError):
        mgr.import_local_weight(
            model_id="isnet-anime",
            src_path=src_weight,
            backend="rembg",
            target_rel_path="../escape.onnx",
        )

    # Valid import
    dest = mgr.import_local_weight(
        model_id="isnet-anime",
        src_path=src_weight,
        backend="rembg",
        target_rel_path="rembg/isnet-anime.onnx",
        license_name="Apache 2.0 / MIT",
        expected_sha256=expected_sha,
        expected_md5=expected_md5,
    )
    assert dest == (mgr.rembg_dir / "isnet-anime.onnx").resolve()
    assert dest.read_bytes() == payload

    manifest = mgr.load_manifest()
    entry = manifest["models"]["isnet-anime"]
    assert entry["sha256"] == expected_sha
    assert entry["size_bytes"] == len(payload)
    assert entry["relative_path"] == "rembg/isnet-anime.onnx"
    assert entry["license_name"] == "Apache 2.0 / MIT"
    # Atomic save leaves no temp files
    assert list(mgr.cache_root.glob(".manifest_*.tmp")) == []


def test_builtin_models_catalog_and_registry_exclusive_loading() -> None:
    """BUILTIN_MODELS must cover all 8 models and acquire_exclusive must unload prior adapters."""
    expected_ids = {
        "birefnet-general",
        "birefnet-general-lite",
        "isnet-anime",
        "u2net",
        "birefnet-matting",
        "sam2.1-hiera-tiny",
        "grounding-dino-tiny",
        "gemini-api",
    }
    assert set(BUILTIN_MODELS.keys()) == expected_ids
    assert BUILTIN_MODELS["birefnet-matting"].revision == "eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9"
    assert (
        BUILTIN_MODELS["birefnet-matting"].sha256
        == "a9875de5b1e6c8eb5fdaa8c727a82927ce442cdc87ba3abee6a77e6fa46c25bb"
    )
    assert BUILTIN_MODELS["sam2.1-hiera-tiny"].revision == "2b90b9f5ceec907a1c18123530e92e794ad901a4"
    assert (
        BUILTIN_MODELS["sam2.1-hiera-tiny"].sha256
        == "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"
    )
    assert BUILTIN_MODELS["grounding-dino-tiny"].is_optional_p2 is True
    assert BUILTIN_MODELS["gemini-api"].is_optional_p2 is True

    events: list[str] = []
    reg = ModelRegistry()
    a1 = _FakeAdapter("birefnet-general-lite", events)
    a2 = _FakeAdapter("isnet-anime", events)
    assert isinstance(a1, ModelAdapter)

    reg.register_adapter(a1)
    reg.register_adapter(a2)

    reg.acquire_exclusive("birefnet-general-lite", DevicePreference.CPU)
    assert reg.loaded_model_ids() == ("birefnet-general-lite",)

    reg.acquire_exclusive("isnet-anime", DevicePreference.CPU)
    assert reg.loaded_model_ids() == ("isnet-anime",)
    assert events == [
        "load:birefnet-general-lite:cpu",
        "unload:birefnet-general-lite",
        "load:isnet-anime:cpu",
    ]

    reg.unload_all()
    assert reg.loaded_model_ids() == ()


def test_rembg_adapter_offline_missing_corrupted_and_cancellation(tmp_path: Path) -> None:
    """RembgModelAdapter must fail cleanly when missing/corrupted offline and honor CancelToken."""
    mgr = ModelCacheManager(tmp_path / "cache")
    adapter = RembgModelAdapter("birefnet-general-lite", mgr, offline_only=True)
    assert isinstance(adapter, ModelAdapter)
    assert set(REMBG_DOWNLOAD_SPECS.keys()) == {
        "birefnet-general",
        "birefnet-general-lite",
        "isnet-anime",
        "u2net",
    }

    # Missing weight in offline mode
    with pytest.raises(ModelNotAvailableError):
        adapter.load(DevicePreference.CPU)

    # Corrupted weight vs manifest SHA-256
    src = tmp_path / "good.onnx"
    src.write_bytes(b"valid-bytes")
    dest = mgr.import_local_weight(
        model_id="birefnet-general-lite",
        src_path=src,
        backend="rembg",
        target_rel_path="rembg/birefnet-general-lite.onnx",
    )
    dest.write_bytes(b"corrupted-bytes")
    with pytest.raises(ModelNotAvailableError, match="Corrupted local weight"):
        adapter.load(DevicePreference.CPU)

    # predict_mask before load
    with pytest.raises(ModelNotAvailableError):
        adapter.predict_mask(_make_doc())

    # Cooperative cancellation before inference
    with pytest.raises(JobCancelledError):
        adapter.predict_mask(_make_doc(), cancel_token=_StubCancelToken(cancelled=True))


def test_rembg_adapter_download_fault_injection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[Fault Injection] Simulated network/checksum failure must raise ModelDownloadError cleanly."""
    mgr = ModelCacheManager(tmp_path / "cache")
    adapter = RembgModelAdapter(
        "u2net",
        mgr,
        offline_only=False,
        allow_auto_download=True,
    )

    def _failing_urlopen(*args: Any, **kwargs: Any) -> Any:
        raise urllib.error.URLError("simulated offline network failure")

    monkeypatch.setattr("urllib.request.urlopen", _failing_urlopen)
    with pytest.raises(ModelDownloadError, match="Failed to download 'u2net'"):
        adapter.download_if_needed()
    assert not adapter.expected_onnx_path().exists()
    assert list(mgr.rembg_dir.glob(".tmp_*")) == []

    # Simulated MD5 mismatch response
    class _FakeResp:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self._pos = 0

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self, n: int = -1) -> bytes:
            if self._pos >= len(self._data):
                return b""
            chunk = self._data[self._pos : self._pos + n]
            self._pos += len(chunk)
            return chunk

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: _FakeResp(b"bad-md5-payload"))
    with pytest.raises(ModelDownloadError, match="MD5 verification failed"):
        adapter.download_if_needed()
    assert not adapter.expected_onnx_path().exists()
    assert list(mgr.rembg_dir.glob(".tmp_*")) == []


def test_models_module_does_not_import_qt() -> None:
    """bgtool.models package must remain strictly independent of PySide6 / Qt."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, bgtool.models; assert not any(m.startswith('PySide6') for m in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected Qt import or subprocess error: {proc.stderr}"
