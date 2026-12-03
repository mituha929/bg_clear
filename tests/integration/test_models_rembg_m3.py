"""Real non-mock offline CPU integration tests for RembgModelAdapter & ModelRegistry."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import psutil
import pytest

from bgtool.core.contracts import DevicePreference
from bgtool.io import PillowImageLoader
from bgtool.models import ModelCacheManager, ModelRegistry, RembgModelAdapter

_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
_MODELS_CACHE = _WORKSPACE_ROOT / "models_cache"
_FIXTURES_DIR = _WORKSPACE_ROOT / "tests" / "fixtures" / "user"

_MODEL_IDS = ("birefnet-general-lite", "isnet-anime", "birefnet-general")
_FIXTURE_RELS = ("YC/YC-B01.jpg", "YC/YC-F01.jpg", "ZW/ZW-F01.jpg")


def _rss_and_private_mb(proc: psutil.Process) -> tuple[float, float]:
    mem = proc.memory_info()
    rss_mb = mem.rss / (1024 * 1024)
    private_bytes = getattr(mem, "private", mem.rss)
    private_mb = private_bytes / (1024 * 1024)
    return rss_mb, private_mb


@pytest.mark.parametrize("model_id", _MODEL_IDS)
def test_rembg_offline_cpu_inference_real_fixtures(model_id: str) -> None:
    """T23: Offline CPU inference using cached .onnx weights must preserve RGB and match dimensions."""
    cache = ModelCacheManager(_MODELS_CACHE)
    adapter = RembgModelAdapter(model_id, cache, offline_only=True)
    onnx_path = adapter.expected_onnx_path()
    if not onnx_path.is_file():
        pytest.skip(f"Local weight not yet present at {onnx_path}; skipping offline integration test.")

    loader = PillowImageLoader()
    proc = psutil.Process(os.getpid())

    rss_before, priv_before = _rss_and_private_mb(proc)
    t_load0 = time.perf_counter()
    adapter.load(DevicePreference.CPU)
    load_s = time.perf_counter() - t_load0
    assert adapter.is_loaded() is True

    try:
        for idx, rel in enumerate(_FIXTURE_RELS):
            img_path = _FIXTURES_DIR / rel
            assert img_path.is_file(), f"Missing fixture {img_path}"
            doc = loader.load(img_path)
            rgba_snapshot = doc.rgba.copy()

            t0 = time.perf_counter()
            mask = adapter.predict_mask(doc)
            elapsed = time.perf_counter() - t0
            tag = "cold" if idx == 0 else "warm"
            print(f"[{model_id}][{rel}][{tag}] load={load_s:.2f}s infer={elapsed:.2f}s")

            assert mask.data.shape == (doc.height, doc.width)
            assert mask.data.dtype == np.uint8
            assert mask.source == model_id
            assert np.all(mask.data <= doc.original_alpha)
            assert np.array_equal(doc.rgba, rgba_snapshot)

            fg_ratio = float(np.count_nonzero(mask.data >= 128)) / float(doc.width * doc.height)
            assert 0.05 <= fg_ratio <= 0.95, f"Unexpected fg_ratio={fg_ratio:.4f} on {rel}"
    finally:
        adapter.unload()
        assert adapter.is_loaded() is False
        rss_after, priv_after = _rss_and_private_mb(proc)
        print(
            f"[{model_id}][mem] RSS before={rss_before:.1f}MB after_unload={rss_after:.1f}MB | "
            f"Private before={priv_before:.1f}MB after_unload={priv_after:.1f}MB"
        )


def test_sequential_acquire_exclusive_switching_t32() -> None:
    """T32: Sequential acquire_exclusive across cached rembg models must keep only 1 model loaded."""
    cache = ModelCacheManager(_MODELS_CACHE)
    available = [
        m_id for m_id in _MODEL_IDS if (cache.rembg_dir / f"{m_id}.onnx").is_file()
    ]
    if len(available) < 2:
        pytest.skip(
            f"Need >= 2 cached .onnx weights in {cache.rembg_dir} for T32 switching test; found {available}."
        )

    reg = ModelRegistry()
    for m_id in available:
        reg.register_adapter(RembgModelAdapter(m_id, cache, offline_only=True))

    loader = PillowImageLoader()
    doc = loader.load(_FIXTURES_DIR / "YC/YC-B01.jpg")
    proc = psutil.Process(os.getpid())

    try:
        for m_id in available:
            t0 = time.perf_counter()
            adapter = reg.acquire_exclusive(m_id, DevicePreference.CPU)
            t_switch = time.perf_counter() - t0
            assert reg.loaded_model_ids() == (m_id,)

            t1 = time.perf_counter()
            mask = adapter.predict_mask(doc)
            t_infer = time.perf_counter() - t1
            rss_mb, priv_mb = _rss_and_private_mb(proc)
            print(
                f"[T32 switch->{m_id}] switch_load={t_switch:.2f}s infer={t_infer:.2f}s "
                f"RSS={rss_mb:.1f}MB Private={priv_mb:.1f}MB"
            )
            assert mask.data.shape == (doc.height, doc.width)
    finally:
        reg.unload_all()
        assert reg.loaded_model_ids() == ()
        rss_end, priv_end = _rss_and_private_mb(proc)
        print(f"[T32 after unload_all] RSS={rss_end:.1f}MB Private={priv_end:.1f}MB")
