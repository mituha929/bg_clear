"""Real non-mock offline CPU integration tests for BiRefNetMattingAdapter (isolated worker) and SmartHybridSegmenter."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import psutil
import pytest

from bgtool.core import (
    LabBackgroundAnalyzer,
    LocalEdgeMattingRefiner,
    SmartHybridSegmenter,
)
from bgtool.core.contracts import DevicePreference, JobRequest, RemovalMode
from bgtool.io import PillowImageLoader
from bgtool.models import (
    BiRefNetMattingAdapter,
    ModelCacheManager,
    ModelRegistry,
    RembgModelAdapter,
)

_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
_MODELS_CACHE = _WORKSPACE_ROOT / "models_cache"
_USER_FIXTURES = _WORKSPACE_ROOT / "tests" / "fixtures" / "user"
_OPEN_FIXTURES = _WORKSPACE_ROOT / "tests" / "fixtures" / "open_diverse"

_FIXTURES: tuple[tuple[str, Path], ...] = (
    ("YC/YC-B01.jpg", _USER_FIXTURES / "YC" / "YC-B01.jpg"),
    ("ZW/ZW-F01.jpg", _USER_FIXTURES / "ZW" / "ZW-F01.jpg"),
    ("open_person_complex.jpg", _OPEN_FIXTURES / "open_person_complex.jpg"),
)

_RSS_BUDGET_MB = 10_240.0  # Spec Section 14.4: < 10 GB RSS target


def _mem_mb() -> tuple[float, float]:
    mi = psutil.Process(os.getpid()).memory_info()
    rss = mi.rss / (1024 * 1024)
    priv = getattr(mi, "private", mi.rss) / (1024 * 1024)
    return rss, priv


def _build_offline_registry(cache: ModelCacheManager) -> tuple[ModelRegistry, BiRefNetMattingAdapter]:
    reg = ModelRegistry()
    for m_id in ("birefnet-general-lite", "isnet-anime", "birefnet-general"):
        if (cache.rembg_dir / f"{m_id}.onnx").is_file():
            reg.register_adapter(RembgModelAdapter(m_id, cache, offline_only=True))
    mat_adapter = BiRefNetMattingAdapter(cache, offline_only=True, isolated_worker=True)
    reg.register_adapter(mat_adapter)
    return reg, mat_adapter


def _require_m4_weights(cache: ModelCacheManager) -> None:
    mat_adapter = BiRefNetMattingAdapter(cache, offline_only=True, isolated_worker=True)
    if not mat_adapter.snapshot_dir().is_dir():
        pytest.skip(f"Missing BiRefNet-matting audited snapshot at {mat_adapter.snapshot_dir()}")
    for m_id in ("birefnet-general-lite", "isnet-anime", "birefnet-general"):
        if not (cache.rembg_dir / f"{m_id}.onnx").is_file():
            pytest.skip(f"Missing rembg weight {m_id}.onnx in {cache.rembg_dir}")


def test_birefnet_matting_adapter_offline_cpu_real_fixtures() -> None:
    """Real non-mock offline CPU inference with BiRefNetMattingAdapter (isolated_worker=True)."""
    cache = ModelCacheManager(_MODELS_CACHE)
    adapter = BiRefNetMattingAdapter(cache, offline_only=True, isolated_worker=True)
    if not (adapter.snapshot_dir() / "model.safetensors").is_file():
        pytest.skip(f"Missing BiRefNet-matting weights in {adapter.snapshot_dir()}")

    loader = PillowImageLoader()
    rss0, priv0 = _mem_mb()
    t_load0 = time.perf_counter()
    adapter.load(DevicePreference.CPU)
    load_s = time.perf_counter() - t_load0
    assert adapter.is_loaded()

    try:
        for idx, (label, path) in enumerate(_FIXTURES):
            if not path.is_file():
                pytest.skip(f"Fixture not found: {path}")
            doc = loader.load(path)
            rgba_before = doc.rgba.copy()

            t0 = time.perf_counter()
            mask = adapter.predict_mask(doc)
            total_s = time.perf_counter() - t0
            rss_now, priv_now = _mem_mb()
            wstats = adapter.last_worker_stats or {}
            w_rss = float(wstats.get("worker_rss_mb", 0.0))
            w_priv = float(wstats.get("worker_private_mb", 0.0))
            tag = "first" if idx == 0 else "repeat"
            print(
                f"[birefnet-matting worker][{label}][{tag}] verify_load={load_s:.2f}s "
                f"total={total_s:.2f}s worker_stats={wstats} "
                f"main_RSS={rss_now:.1f}MB main_Priv={priv_now:.1f}MB "
                f"combined_RSS={rss_now + w_rss:.1f}MB combined_Priv={priv_now + w_priv:.1f}MB"
            )

            assert mask.data.shape == (doc.height, doc.width)
            assert mask.data.dtype == np.uint8
            assert mask.source == "birefnet-matting"
            assert np.all(mask.data <= doc.original_alpha)
            assert np.array_equal(doc.rgba, rgba_before)
            assert w_rss > 0.0
            assert rss_now < _RSS_BUDGET_MB
            assert (rss_now + w_rss) < _RSS_BUDGET_MB
            fg_ratio = float(np.count_nonzero(mask.data >= 128)) / float(doc.width * doc.height)
            assert 0.05 <= fg_ratio <= 0.95
    finally:
        adapter.unload()
        assert not adapter.is_loaded()
        assert not list((cache.hf_dir / "_worker_tmp").glob("*"))
        rss_end, priv_end = _mem_mb()
        print(
            f"[birefnet-matting worker][unload] main_RSS before={rss0:.1f}MB after={rss_end:.1f}MB | "
            f"main_Priv before={priv0:.1f}MB after={priv_end:.1f}MB"
        )


def test_smart_hybrid_segmenter_modes_real_cpu_offline() -> None:
    """Real non-mock offline CPU tests for SMART_AUTO, ANIME, and HIGH_QUALITY keeping RSS < 10 GB."""
    cache = ModelCacheManager(_MODELS_CACHE)
    _require_m4_weights(cache)

    reg, mat_adapter = _build_offline_registry(cache)
    analyzer = LabBackgroundAnalyzer()
    refiner = LocalEdgeMattingRefiner(reg, device=DevicePreference.CPU, edge_band_radius=16)
    hybrid = SmartHybridSegmenter(reg, analyzer=analyzer, matting_refiner=refiner)
    loader = PillowImageLoader()

    rss0, priv0 = _mem_mb()
    peak_main_rss = rss0
    cases: tuple[tuple[RemovalMode, str, Path], ...] = (
        (RemovalMode.SMART_AUTO, "YC/YC-B01.jpg", _USER_FIXTURES / "YC" / "YC-B01.jpg"),
        (RemovalMode.ANIME, "ZW/ZW-F01.jpg", _USER_FIXTURES / "ZW" / "ZW-F01.jpg"),
        (
            RemovalMode.HIGH_QUALITY,
            "open_person_complex.jpg",
            _OPEN_FIXTURES / "open_person_complex.jpg",
        ),
    )

    try:
        for mode, label, path in cases:
            if not path.is_file():
                pytest.skip(f"Fixture not found: {path}")
            doc = loader.load(path)
            rgba_before = doc.rgba.copy()
            analysis = analyzer.analyze(doc)
            req = JobRequest(
                job_id=f"m4-{mode.value}",
                document_id=doc.document_id,
                document_version=doc.version,
                mode=mode,
                device_preference=DevicePreference.CPU,
            )

            t0 = time.perf_counter()
            res = hybrid.segment(doc, analysis, req)
            elapsed = time.perf_counter() - t0
            rss_now, priv_now = _mem_mb()
            peak_main_rss = max(peak_main_rss, rss_now)

            extra = ""
            if mode == RemovalMode.HIGH_QUALITY:
                wstats = mat_adapter.last_worker_stats or {}
                w_rss = float(wstats.get("worker_rss_mb", 0.0))
                combined_rss = rss_now + w_rss
                extra = f" worker_stats={wstats} combined_RSS={combined_rss:.1f}MB"
                assert w_rss > 0.0
                assert combined_rss < _RSS_BUDGET_MB

            print(
                f"[Hybrid {mode.value}][{label}] elapsed={elapsed:.2f}s models={res.models_used} "
                f"objs={len(res.objects)} needs_review={res.needs_review} "
                f"main_RSS={rss_now:.1f}MB main_Priv={priv_now:.1f}MB{extra}"
            )

            assert res.composite_mask.data.shape == (doc.height, doc.width)
            assert res.composite_mask.data.dtype == np.uint8
            assert np.all(res.composite_mask.data <= doc.original_alpha)
            assert np.array_equal(doc.rgba, rgba_before)
            assert len(res.objects) >= 1
            assert len(reg.loaded_model_ids()) <= 1
            assert rss_now < _RSS_BUDGET_MB
    finally:
        reg.unload_all()
        assert reg.loaded_model_ids() == ()
        rss_end, priv_end = _mem_mb()
        peak_main_rss = max(peak_main_rss, rss_end)
        print(
            f"[Hybrid unload_all] peak_main_RSS={peak_main_rss:.1f}MB | "
            f"main_RSS before={rss0:.1f}MB after={rss_end:.1f}MB | "
            f"main_Priv before={priv0:.1f}MB after={priv_end:.1f}MB"
        )
        assert peak_main_rss < _RSS_BUDGET_MB
