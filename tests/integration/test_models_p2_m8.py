"""Real non-mock offline CPU FP32 integration tests for GroundingDinoAdapter + Sam2ModelAdapter."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import psutil
import pytest

from bgtool.core.contracts import DevicePreference
from bgtool.io import PillowImageLoader
from bgtool.models import (
    GroundingDinoAdapter,
    ModelCacheManager,
    ModelRegistry,
    Sam2ModelAdapter,
)

_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
_MODELS_CACHE = _WORKSPACE_ROOT / "models_cache"
_OPEN_FIXTURES = _WORKSPACE_ROOT / "tests" / "fixtures" / "open_diverse"

_RSS_BUDGET_MB = 10_240.0  # Spec Section 14.4: < 10 GB RSS


def _mem_mb() -> tuple[float, float]:
    mi = psutil.Process(os.getpid()).memory_info()
    rss = mi.rss / (1024 * 1024)
    priv = getattr(mi, "private", mi.rss) / (1024 * 1024)
    return rss, priv


def _require_p2_weights(cache: ModelCacheManager) -> tuple[GroundingDinoAdapter, Sam2ModelAdapter]:
    gdino = GroundingDinoAdapter(cache, offline_only=True, isolated_worker=True)
    sam2 = Sam2ModelAdapter(cache, offline_only=True, isolated_worker=True)
    if not (gdino.snapshot_dir() / "model.safetensors").is_file():
        pytest.skip(f"Missing Grounding DINO snapshot at {gdino.snapshot_dir()}")
    if not sam2.checkpoint_path().is_file():
        pytest.skip(f"Missing SAM 2.1 checkpoint at {sam2.checkpoint_path()}")
    return gdino, sam2


@pytest.mark.parametrize(
    ("fixture_name", "prompt", "box_thresh"),
    [
        ("open_cat_fur.jpg", "cat", 0.25),
        ("open_touching_chess_pieces.jpg", "chess piece", 0.20),
    ],
)
def test_grounding_dino_plus_sam2_offline_cpu_pipeline(
    fixture_name: str,
    prompt: str,
    box_thresh: float,
) -> None:
    """Real offline CPU pipeline: GroundingDinoAdapter -> sequential acquire_exclusive -> Sam2ModelAdapter."""
    cache = ModelCacheManager(_MODELS_CACHE)
    gdino, sam2 = _require_p2_weights(cache)

    img_path = _OPEN_FIXTURES / fixture_name
    if not img_path.is_file():
        pytest.skip(f"Missing fixture: {img_path}")

    loader = PillowImageLoader()
    doc = loader.load(img_path)
    rgba_snap = doc.rgba.copy()

    reg = ModelRegistry()
    reg.register_adapter(gdino)
    reg.register_adapter(sam2)

    rss0, priv0 = _mem_mb()
    try:
        # Step 1: Grounding DINO box detection
        gdino_loaded = reg.acquire_exclusive("grounding-dino-tiny", DevicePreference.CPU)
        assert reg.loaded_model_ids() == ("grounding-dino-tiny",)
        t0 = time.perf_counter()
        boxes = gdino_loaded.detect_boxes(
            doc, text_prompt=prompt, box_threshold=box_thresh, text_threshold=box_thresh
        )
        t_gdino = time.perf_counter() - t0
        gdino_stats = gdino.last_worker_stats or {}
        rss_after_gdino, priv_after_gdino = _mem_mb()
        gdino_w_rss = float(gdino_stats.get("worker_rss_mb", 0.0))

        print(
            f"[GroundingDINO][{fixture_name}][prompt={prompt!r}] elapsed={t_gdino:.2f}s "
            f"detections={len(boxes)} top={boxes[0] if boxes else None} "
            f"main_RSS={rss_after_gdino:.1f}MB worker_stats={gdino_stats} "
            f"combined_RSS={rss_after_gdino + gdino_w_rss:.1f}MB"
        )

        assert len(boxes) >= 1
        for det in boxes:
            det.bbox.validate_against(doc.width, doc.height)
            assert det.score >= box_thresh
        assert gdino_w_rss > 0.0
        assert (rss_after_gdino + gdino_w_rss) < _RSS_BUDGET_MB
        assert not list((cache.hf_dir / "_worker_tmp").glob("*"))

        # Step 2: Sequential switch to SAM 2.1 with top detected bounding box
        sam2_loaded = reg.acquire_exclusive("sam2.1-hiera-tiny", DevicePreference.CPU)
        assert reg.loaded_model_ids() == ("sam2.1-hiera-tiny",)
        t1 = time.perf_counter()
        inst = sam2_loaded.predict_prompt(doc, box=boxes[0].bbox)
        t_sam2 = time.perf_counter() - t1
        sam2_stats = sam2.last_worker_stats or {}
        rss_after_sam2, priv_after_sam2 = _mem_mb()
        sam2_w_rss = float(sam2_stats.get("worker_rss_mb", 0.0))

        fg_px = int(np.count_nonzero(inst.mask.data > 0))
        print(
            f"[SAM2 box-prompt][{fixture_name}] elapsed={t_sam2:.2f}s fg_px={fg_px} "
            f"score={inst.quality_score:.3f} main_RSS={rss_after_sam2:.1f}MB "
            f"worker_stats={sam2_stats} combined_RSS={rss_after_sam2 + sam2_w_rss:.1f}MB"
        )

        assert fg_px > 0
        assert inst.mask.data.shape == (doc.height, doc.width)
        assert np.all(inst.mask.data <= doc.original_alpha)
        assert np.array_equal(doc.rgba, rgba_snap)
        assert sam2_w_rss > 0.0
        assert (rss_after_sam2 + sam2_w_rss) < _RSS_BUDGET_MB
        assert not list((cache.sam2_dir / "_worker_tmp").glob("*"))
    finally:
        reg.unload_all()
        assert reg.loaded_model_ids() == ()
        rss_end, priv_end = _mem_mb()
        print(
            f"[P2 cleanup][{fixture_name}] main_RSS before={rss0:.1f}MB after={rss_end:.1f}MB | "
            f"main_Priv before={priv0:.1f}MB after={priv_end:.1f}MB"
        )
