"""Integration tests for M7 sequential batch processing (T17, T24, T31, T32)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from bgtool.core.analysis import LabBackgroundAnalyzer
from bgtool.core.contracts import (
    CropRect,
    DevicePreference,
    EdgeDecontaminationMode,
    JobStatus,
    RemovalMode,
)
from bgtool.core.hybrid_segmenter import SmartHybridSegmenter
from bgtool.core.segmentation import TraditionalSolidSegmenter
from bgtool.io.exporter import PngExporter
from bgtool.io.image_loader import PillowImageLoader
from bgtool.models import ModelCacheManager, ModelRegistry, RembgModelAdapter
from bgtool.services.batch_service import BatchConfig, BatchService

ROOT = Path(__file__).resolve().parents[2]
YC_DIR = ROOT / "tests" / "fixtures" / "user" / "YC"
OPEN_DIR = ROOT / "tests" / "fixtures" / "open_diverse"
CACHE_DIR = ROOT / "models_cache"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_m7_real_mixed_user_batch_crop_and_isolation(tmp_path: Path) -> None:
    """T17 + T24 + T31: 5 YC-F images + corrupt + 16-bit TIFF + 400x400 out-of-bounds PNG."""
    yc_files = [YC_DIR / f"YC-F0{i}.jpg" for i in range(1, 6)]
    for p in yc_files:
        assert p.is_file(), f"Missing fixture: {p}"

    yc_sha_before = {p: _sha256(p) for p in yc_files}

    corrupt_file = tmp_path / "corrupt_input.jpg"
    corrupt_file.write_bytes(b"corrupted-jpeg-data")

    tiff_16bit = tmp_path / "depth16.tiff"
    Image.fromarray(np.full((64, 64), 40000, dtype=np.uint16)).save(
        tiff_16bit, format="TIFF"
    )

    small_png = tmp_path / "small_400x400.png"
    Image.new("RGB", (400, 400), (240, 240, 240)).save(small_png, format="PNG")

    batch_inputs = [*yc_files, corrupt_file, tiff_16bit, small_png]
    crop = CropRect(x=248, y=80, width=1200, height=2360)

    out_dir = tmp_path / "yc_batch_out"
    svc = BatchService(
        PillowImageLoader(),
        LabBackgroundAnalyzer(),
        TraditionalSolidSegmenter(),
        PngExporter(),
    )
    cfg = BatchConfig(
        output_dir=out_dir,
        mode=RemovalMode.SOLID_MANUAL,
        crop_rect=crop,
        edge_decontamination=EdgeDecontaminationMode.OFF,
        min_free_disk_bytes=10 * 1024 * 1024,
        write_manifest=True,
    )

    summary = svc.run_batch(batch_inputs, cfg)

    assert summary.total == 8
    assert summary.succeeded == 5
    assert summary.failed == 3
    assert summary.cancelled == 0
    assert summary.summary_path is not None and summary.summary_path.exists()

    loader = PillowImageLoader()
    x0, y0, x1, y1 = crop.as_box()
    for idx, src_path in enumerate(yc_files):
        item = summary.items[idx]
        assert item.status == JobStatus.SUCCESS
        assert len(item.output_paths) == 1
        out_path = item.output_paths[0]
        assert out_path.exists()

        with Image.open(out_path) as out_im:
            assert out_im.mode == "RGBA"
            assert out_im.size == (1200, 2360)
            out_arr = np.asarray(out_im, dtype=np.uint8)

        src_doc = loader.load(src_path)
        assert np.array_equal(out_arr[:, :, :3], src_doc.rgba[y0:y1, x0:x1, :3])
        assert _sha256(src_path) == yc_sha_before[src_path]

    # Isolated failures for corrupt, 16-bit TIFF, and out-of-bounds crop
    assert summary.items[5].status == JobStatus.FAILED
    assert summary.items[5].error_code == "UNSUPPORTED_FORMAT"
    assert summary.items[5].output_paths == ()

    assert summary.items[6].status == JobStatus.FAILED
    assert summary.items[6].error_code == "UNSUPPORTED_FORMAT"
    assert summary.items[6].output_paths == ()

    assert summary.items[7].status == JobStatus.FAILED
    assert summary.items[7].error_code == "INVALID_CROP"
    assert summary.items[7].output_paths == ()

    summary_data = json.loads(summary.summary_path.read_text(encoding="utf-8"))
    assert summary_data["counts"]["total"] == 8
    assert summary_data["counts"]["succeeded"] == 5
    assert summary_data["counts"]["failed"] == 3
    assert len(summary_data["items"]) == 8


OPEN_AI_IMAGES = [
    OPEN_DIR / "open_person_complex.jpg",
    OPEN_DIR / "open_product_coffee_cup.jpg",
    OPEN_DIR / "open_multi_separated_jars.jpg",
]


@pytest.mark.skipif(
    not all(p.is_file() for p in OPEN_AI_IMAGES)
    or not (CACHE_DIR / "rembg" / "birefnet-general-lite.onnx").is_file(),
    reason="open_diverse fixtures or offline birefnet-general-lite.onnx missing",
)
def test_m7_real_offline_ai_sequential_batch_and_memory_ceiling(tmp_path: Path) -> None:
    """T32: Sequential offline birefnet-general-lite batch across 3 open_diverse images."""
    cache = ModelCacheManager(CACHE_DIR)
    registry = ModelRegistry()
    registry.register_adapter(
        RembgModelAdapter(
            "birefnet-general-lite",
            cache,
            offline_only=True,
            allow_auto_download=False,
        )
    )

    out_dir = tmp_path / "ai_batch_out"
    loader = PillowImageLoader()
    analyzer = LabBackgroundAnalyzer()
    segmenter = SmartHybridSegmenter(registry, analyzer=analyzer)
    svc = BatchService(loader, analyzer, segmenter, PngExporter())

    cfg = BatchConfig(
        output_dir=out_dir,
        mode=RemovalMode.SMART_AUTO,
        model_id="birefnet-general-lite",
        device_preference=DevicePreference.CPU,
        edge_decontamination=EdgeDecontaminationMode.OFF,
        min_free_disk_bytes=10 * 1024 * 1024,
        write_manifest=True,
    )

    try:
        summary = svc.run_batch(OPEN_AI_IMAGES, cfg)
    finally:
        registry.unload_all()

    assert summary.total == 3
    assert summary.succeeded + summary.needs_review == 3
    assert summary.failed == 0
    assert summary.peak_rss_mb < 10_240.0
    assert summary.summary_path is not None and summary.summary_path.exists()

    seen_shapes: list[tuple[int, int]] = []
    seen_fg_ratios: list[float] = []
    for src_path, item in zip(OPEN_AI_IMAGES, summary.items, strict=True):
        assert len(item.output_paths) == 1
        out_path = item.output_paths[0]
        assert out_path.exists()
        assert "birefnet-general-lite" in item.models_used

        src_doc = loader.load(src_path)
        with Image.open(out_path) as out_im:
            assert out_im.mode == "RGBA"
            assert out_im.size == (src_doc.width, src_doc.height)
            out_arr = np.asarray(out_im, dtype=np.uint8)

        assert np.array_equal(out_arr[:, :, :3], src_doc.rgba[:, :, :3])
        fg_ratio = float((out_arr[:, :, 3] > 127).mean())
        assert 0.02 <= fg_ratio <= 0.95
        seen_shapes.append((src_doc.width, src_doc.height))
        seen_fg_ratios.append(fg_ratio)

    assert len(set(seen_shapes)) >= 2
    assert len({round(r, 4) for r in seen_fg_ratios}) >= 2
