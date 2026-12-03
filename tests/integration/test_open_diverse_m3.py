"""Offline CPU integration tests on CC0 diverse real fixtures (M3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bgtool.core.contracts import DevicePreference
from bgtool.io import PillowImageLoader
from bgtool.models import BUILTIN_MODELS, ModelCacheManager, ModelRegistry, RembgModelAdapter


ROOT = Path(__file__).resolve().parents[2]
OPEN_DIR = ROOT / "tests" / "fixtures" / "open_diverse"
CACHE_DIR = ROOT / "models_cache"


def _collect_open_images() -> list[Path]:
    if not OPEN_DIR.exists():
        return []
    return sorted(
        p for p in OPEN_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )


OPEN_IMAGES = _collect_open_images()


@pytest.mark.skipif(
    not OPEN_IMAGES or not (CACHE_DIR / "rembg" / "birefnet-general-lite.onnx").exists(),
    reason="open_diverse fixtures or offline birefnet-general-lite.onnx missing",
)
def test_open_diverse_offline_birefnet_lite_and_alpha_ceiling() -> None:
    """Run offline CPU inference on all 6 CC0 diverse scenes and verify T12/T18/T23."""
    cache = ModelCacheManager(CACHE_DIR)
    registry = ModelRegistry()
    registry.register_adapter(
        RembgModelAdapter("birefnet-general-lite", cache, offline_only=True, allow_auto_download=False),
    )

    loader = PillowImageLoader()
    adapter = registry.acquire_exclusive("birefnet-general-lite", device=DevicePreference.CPU)
    try:
        for img_path in OPEN_IMAGES:
            doc = loader.load(img_path)
            rgb_before = doc.rgba[:, :, :3].copy()
            mask = adapter.predict_mask(doc)

            assert mask.data.shape == (doc.height, doc.width)
            assert mask.data.dtype == np.uint8
            assert np.array_equal(doc.rgba[:, :, :3], rgb_before)
            assert np.all(mask.data <= doc.original_alpha)

            fg_ratio = float((mask.data > 127).mean())
            assert 0.02 <= fg_ratio <= 0.95, f"Unexpected fg_ratio={fg_ratio} on {img_path.name}"
    finally:
        registry.unload_all()
