"""Integration tests for M2 traditional background analysis & removal on the 16 user fixtures."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from bgtool.core import LabBackgroundAnalyzer, TraditionalSolidSegmenter
from bgtool.core.contracts import (
    BackgroundType,
    EdgeDecontaminationMode,
    JobRequest,
    OutputConfig,
    RemovalMode,
    ShadowPolicy,
)
from bgtool.io import PillowImageLoader, PngExporter


USER_FIXTURES_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "user"


def _sha256_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_user_images() -> list[Path]:
    if not USER_FIXTURES_DIR.exists():
        return []
    return sorted(
        p
        for p in USER_FIXTURES_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )


USER_IMAGES = _collect_user_images()
REPRESENTATIVE_EXPORT_SAMPLES = [
    p for p in USER_IMAGES
    if p.relative_to(USER_FIXTURES_DIR).as_posix() in {
        "YC/YC-B01.jpg",
        "YC/YC-F01.jpg",
        "POL/PO-B01.jpg",
        "XY/XY-B01.png",
    }
]


@pytest.mark.skipif(not USER_IMAGES, reason="user fixture images not present")
@pytest.mark.parametrize("img_path", USER_IMAGES, ids=lambda p: str(p.relative_to(USER_FIXTURES_DIR)))
def test_m2_traditional_analysis_and_segmentation_on_user_images(img_path: Path) -> None:
    """Verify M2 classifies white background, protects bottom torso, and respects alpha ceiling."""
    loader = PillowImageLoader()
    analyzer = LabBackgroundAnalyzer()
    segmenter = TraditionalSolidSegmenter()

    doc = loader.load(img_path)
    analysis = analyzer.analyze(doc)

    assert analysis.background_type in (BackgroundType.SOLID, BackgroundType.NEAR_SOLID)
    assert len(analysis.color_candidates) >= 1
    top_rgb = analysis.color_candidates[0].rgb
    assert all(c >= 245 for c in top_rgb), f"Unexpected background RGB {top_rgb} for {img_path.name}"

    req = JobRequest(
        job_id=f"m2-{img_path.stem}",
        document_id=doc.document_id,
        document_version=doc.version,
        mode=RemovalMode.SOLID_MANUAL,
        shadow_policy=ShadowPolicy.REMOVE_CAST_SHADOW,
    )
    seg = segmenter.segment(doc, analysis, req)
    alpha = seg.composite_mask.data

    assert alpha.shape == (doc.height, doc.width)
    assert alpha.dtype == np.uint8
    assert np.all(alpha <= doc.original_alpha)

    fg_ratio = float((alpha > 127).mean())
    assert 0.15 <= fg_ratio <= 0.85, f"Unexpected fg_ratio={fg_ratio:.4f} for {img_path.name}"

    # Bust-up portraits touch the bottom edge: ensure non-white bottom character pixels stay opaque.
    if "-B" in img_path.stem:
        bot_rgb = doc.rgba[-20:, :, :3].astype(np.int16)
        nonwhite_bot = np.abs(bot_rgb - 255).max(axis=2) > 25
        assert nonwhite_bot.any()
        bot_alpha = alpha[-20:, :][nonwhite_bot]
        retention = float((bot_alpha >= 240).mean())
        assert retention >= 0.95, f"Bottom torso retention too low ({retention:.3f}) for {img_path.name}"


@pytest.mark.skipif(not REPRESENTATIVE_EXPORT_SAMPLES, reason="representative user fixtures not present")
@pytest.mark.parametrize(
    "img_path",
    REPRESENTATIVE_EXPORT_SAMPLES,
    ids=lambda p: str(p.relative_to(USER_FIXTURES_DIR)),
)
def test_m2_lossless_export_preserves_full_canvas_rgb_and_sha256(img_path: Path, tmp_path: Path) -> None:
    """Verify M2 bg-removed export keeps ALL RGB pixels (including Alpha=0) identical & source SHA-256 unchanged."""
    before_sha = _sha256_bytes(img_path)
    loader = PillowImageLoader()
    analyzer = LabBackgroundAnalyzer()
    segmenter = TraditionalSolidSegmenter()
    exporter = PngExporter()

    doc = loader.load(img_path)
    analysis = analyzer.analyze(doc)
    req = JobRequest(
        job_id=f"m2-exp-{img_path.stem}",
        document_id=doc.document_id,
        document_version=doc.version,
        mode=RemovalMode.SOLID_MANUAL,
    )
    seg = segmenter.segment(doc, analysis, req)

    out_paths, _ = exporter.export(
        doc,
        seg.composite_mask,
        OutputConfig(
            output_dir=tmp_path / "m2_out",
            edge_decontamination=EdgeDecontaminationMode.OFF,
        ),
    )
    assert len(out_paths) == 1
    with Image.open(out_paths[0]) as im:
        assert im.format == "PNG"
        assert im.mode == "RGBA"
        assert im.size == (doc.width, doc.height)
        out_arr = np.asarray(im, dtype=np.uint8)
        assert np.array_equal(out_arr[:, :, :3], doc.rgba[:, :, :3])
        assert np.array_equal(out_arr[:, :, 3], np.minimum(seg.composite_mask.data, doc.original_alpha))

    assert _sha256_bytes(img_path) == before_sha
