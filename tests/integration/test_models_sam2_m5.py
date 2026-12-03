"""Real non-mock offline CPU FP32 integration tests for Sam2ModelAdapter & SPECIFIED_OBJECTS."""

from __future__ import annotations

import os
import time
import warnings
from pathlib import Path

import numpy as np
import psutil
import pytest

from bgtool.core import LabBackgroundAnalyzer, SmartHybridSegmenter
from bgtool.core.contracts import DevicePreference, JobRequest, RemovalMode
from bgtool.io import PillowImageLoader
from bgtool.models import ModelCacheManager, ModelRegistry, Sam2ModelAdapter

_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
_MODELS_CACHE = _WORKSPACE_ROOT / "models_cache"
_OPEN_FIXTURES = _WORKSPACE_ROOT / "tests" / "fixtures" / "open_diverse"

_RSS_BUDGET_MB = 10_240.0  # Spec Section 14.4: < 10 GB RSS


def _mem_mb() -> tuple[float, float]:
    mi = psutil.Process(os.getpid()).memory_info()
    rss = mi.rss / (1024 * 1024)
    priv = getattr(mi, "private", mi.rss) / (1024 * 1024)
    return rss, priv


def _require_sam2_ckpt(cache: ModelCacheManager) -> Sam2ModelAdapter:
    adapter = Sam2ModelAdapter(cache, offline_only=True, isolated_worker=True)
    if not adapter.checkpoint_path().is_file():
        pytest.skip(f"Missing SAM 2.1 checkpoint at {adapter.checkpoint_path()}")
    return adapter


def test_sam2_multi_separated_candidates_and_hybrid_specified_objects() -> None:
    """Real offline CPU SAM2 candidate generation (>= 3 objects) & SmartHybridSegmenter SPECIFIED_OBJECTS."""
    cache = ModelCacheManager(_MODELS_CACHE)
    adapter = _require_sam2_ckpt(cache)
    img_path = _OPEN_FIXTURES / "open_multi_separated_jars.jpg"
    if not img_path.is_file():
        pytest.skip(f"Missing fixture: {img_path}")

    loader = PillowImageLoader()
    doc = loader.load(img_path)
    rgba_snap = doc.rgba.copy()

    reg = ModelRegistry()
    reg.register_adapter(adapter)
    analyzer = LabBackgroundAnalyzer()
    hybrid = SmartHybridSegmenter(reg, analyzer=analyzer)
    analysis = analyzer.analyze(doc)

    rss0, priv0 = _mem_mb()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        res = hybrid.segment(
            doc,
            analysis,
            JobRequest(
                job_id="m5-sam2-jars",
                document_id=doc.document_id,
                document_version=doc.version,
                mode=RemovalMode.SPECIFIED_OBJECTS,
                device_preference=DevicePreference.CPU,
                parameters={"points_per_side": 12, "max_candidates": 24},
            ),
        )
        elapsed = time.perf_counter() - t0

    assert not any("_C" in str(w.message) for w in caught), (
        f"Unexpected SAM2 _C UserWarning: {[str(w.message) for w in caught]}"
    )

    rss_now, priv_now = _mem_mb()
    wstats = adapter.last_worker_stats or {}
    w_rss = float(wstats.get("worker_rss_mb", 0.0))
    print(
        f"[SAM2 jars candidates] elapsed={elapsed:.2f}s count={len(res.objects)} "
        f"main_RSS={rss_now:.1f}MB main_Priv={priv_now:.1f}MB "
        f"worker_stats={wstats} combined_RSS={rss_now + w_rss:.1f}MB"
    )

    assert len(res.objects) >= 3
    assert all(obj.name.startswith("物件 ") for obj in res.objects)
    assert res.composite_mask.data.shape == (doc.height, doc.width)
    assert np.all(res.composite_mask.data <= doc.original_alpha)
    assert np.array_equal(doc.rgba, rgba_snap)
    assert w_rss > 0.0
    assert (rss_now + w_rss) < _RSS_BUDGET_MB
    assert not list((cache.sam2_dir / "_worker_tmp").glob("*"))

    reg.unload_all()
    rss_end, priv_end = _mem_mb()
    print(f"[SAM2 jars unload] main_RSS before={rss0:.1f}MB after={rss_end:.1f}MB main_Priv={priv_end:.1f}MB")


def test_sam2_prompted_cat_touching_chess_and_transparent_penguin() -> None:
    """Real offline CPU SAM2 point+negative prompt (cats), box prompt (chess), and alpha ceiling (penguin)."""
    cache = ModelCacheManager(_MODELS_CACHE)
    adapter = _require_sam2_ckpt(cache)
    loader = PillowImageLoader()

    adapter.load(DevicePreference.CPU)
    try:
        # 1. open_cat_fur.jpg: positive on small kitten (450, 260), negative on mother cat (880, 420)
        cat_path = _OPEN_FIXTURES / "open_cat_fur.jpg"
        cat_doc = loader.load(cat_path)
        t0 = time.perf_counter()
        kitten = adapter.predict_prompt(
            cat_doc,
            point_coords=[[450.0, 260.0], [880.0, 420.0]],
            point_labels=[1, 0],
        )
        t_cat = time.perf_counter() - t0
        w_cat = adapter.last_worker_stats or {}
        cat_area = int(np.count_nonzero(kitten.mask.data > 0))
        cat_ratio = float(cat_area) / float(cat_doc.width * cat_doc.height)
        print(
            f"[SAM2 cat prompt] elapsed={t_cat:.2f}s area={cat_area} ({cat_ratio:.3f}) "
            f"score={kitten.quality_score:.3f} worker_stats={w_cat}"
        )
        assert kitten.mask.data[260, 450] == 255
        assert kitten.mask.data[420, 880] == 0
        assert 0.02 <= cat_ratio <= 0.45

        # 2. open_touching_chess_pieces.jpg: box prompt on front white king (E1)
        chess_path = _OPEN_FIXTURES / "open_touching_chess_pieces.jpg"
        chess_doc = loader.load(chess_path)
        t1 = time.perf_counter()
        king = adapter.predict_prompt(
            chess_doc,
            box=(625, 445, 745, 655),
        )
        t_chess = time.perf_counter() - t1
        w_chess = adapter.last_worker_stats or {}
        king_area = int(np.count_nonzero(king.mask.data > 0))
        king_ratio = float(king_area) / float(chess_doc.width * chess_doc.height)
        print(
            f"[SAM2 chess box] elapsed={t_chess:.2f}s area={king_area} ({king_ratio:.3f}) "
            f"score={king.quality_score:.3f} worker_stats={w_chess}"
        )
        assert king.mask.data[550, 685] == 255
        assert 0.005 <= king_ratio <= 0.10

        # 3. open_existing_transparent_penguin.png: original_alpha ceiling enforced
        penguin_path = _OPEN_FIXTURES / "open_existing_transparent_penguin.png"
        penguin_doc = loader.load(penguin_path)
        t2 = time.perf_counter()
        penguin_inst = adapter.predict_prompt(
            penguin_doc,
            point_coords=[[256.0, 256.0]],
            point_labels=[1],
        )
        t_peng = time.perf_counter() - t2
        w_peng = adapter.last_worker_stats or {}
        print(
            f"[SAM2 penguin ceiling] elapsed={t_peng:.2f}s score={penguin_inst.quality_score:.3f} "
            f"worker_stats={w_peng}"
        )
        assert np.all(penguin_inst.mask.data <= penguin_doc.original_alpha)
        assert np.any(penguin_inst.mask.data > 0)

        rss_now, _ = _mem_mb()
        for st in (w_cat, w_chess, w_peng):
            assert (rss_now + float(st.get("worker_rss_mb", 0.0))) < _RSS_BUDGET_MB
    finally:
        adapter.unload()
        assert not list((cache.sam2_dir / "_worker_tmp").glob("*"))
