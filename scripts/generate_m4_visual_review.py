"""Generate Gate B visual review comparisons for M4 (SmartHybridSegmenter & BiRefNet-Matting)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from bgtool.core import (
    LabBackgroundAnalyzer,
    LocalEdgeMattingRefiner,
    SmartHybridSegmenter,
    decontaminate_semi_transparent_edges,
)
from bgtool.core.contracts import DevicePreference, JobRequest, RemovalMode
from bgtool.io import PillowImageLoader
from bgtool.models import (
    BiRefNetMattingAdapter,
    ModelCacheManager,
    ModelRegistry,
    RembgModelAdapter,
)


ROOT = Path(__file__).resolve().parents[1]
USER_DIR = ROOT / "tests" / "fixtures" / "user"
OPEN_DIR = ROOT / "tests" / "fixtures" / "open_diverse"
CACHE_DIR = ROOT / "models_cache"
OUT_DIR = ROOT / "debug_outputs" / "m4_visual_review"


def _make_checkerboard(w: int, h: int, cell: int = 16) -> np.ndarray:
    yy, xx = np.indices((h, w))
    grid = ((xx // cell) + (yy // cell)) % 2
    bg = np.empty((h, w, 3), dtype=np.uint8)
    bg[grid == 0] = (230, 230, 230)
    bg[grid == 1] = (180, 180, 180)
    return bg


def _composite_rgb(rgb: np.ndarray, alpha: np.ndarray, bg_rgb: np.ndarray | tuple[int, int, int]) -> np.ndarray:
    a = alpha.astype(np.float32)[..., None] / 255.0
    if isinstance(bg_rgb, tuple):
        bg = np.empty_like(rgb, dtype=np.float32)
        bg[..., 0], bg[..., 1], bg[..., 2] = bg_rgb
    else:
        bg = bg_rgb.astype(np.float32)
    out = rgb.astype(np.float32) * a + bg * (1.0 - a)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _save_matting_sheet(doc, coarse_a: np.ndarray, refined_a: np.ndarray, decontam_rgba: np.ndarray, out_path: Path, thumb_h: int = 560) -> None:
    rgb = doc.rgba[:, :, :3]
    checker = _make_checkerboard(doc.width, doc.height)
    p_orig = rgb
    p_coarse = _composite_rgb(rgb, coarse_a, checker)
    p_refined = _composite_rgb(rgb, refined_a, checker)
    p_decontam = _composite_rgb(decontam_rgba[:, :, :3], decontam_rgba[:, :, 3], (20, 20, 20))
    p_alpha = np.repeat(refined_a[:, :, None], 3, axis=2)

    panels = [p_orig, p_coarse, p_refined, p_alpha, p_decontam]
    scale = thumb_h / float(doc.height)
    thumb_w = max(1, int(round(doc.width * scale)))
    resized = [
        Image.fromarray(p, mode="RGB").resize((thumb_w, thumb_h), Image.Resampling.BILINEAR)
        for p in panels
    ]
    sheet = Image.new("RGB", (thumb_w * len(resized), thumb_h))
    for i, im in enumerate(resized):
        sheet.paste(im, (i * thumb_w, 0))
    sheet.save(out_path, format="PNG")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = ModelCacheManager(CACHE_DIR)
    reg = ModelRegistry()
    for mid in ("birefnet-general-lite", "isnet-anime", "birefnet-general"):
        reg.register_adapter(RembgModelAdapter(mid, cache, offline_only=True, allow_auto_download=False))
    reg.register_adapter(BiRefNetMattingAdapter(cache, offline_only=True, isolated_worker=True))

    analyzer = LabBackgroundAnalyzer()
    refiner = LocalEdgeMattingRefiner(reg, device=DevicePreference.CPU, edge_band_radius=16)
    hybrid = SmartHybridSegmenter(reg, analyzer=analyzer, matting_refiner=refiner)
    loader = PillowImageLoader()

    jobs = [
        ("open_person_complex", OPEN_DIR / "open_person_complex.jpg", RemovalMode.HIGH_QUALITY),
        ("open_cat_fur", OPEN_DIR / "open_cat_fur.jpg", RemovalMode.HIGH_QUALITY),
        ("user_YC_B01_hq", USER_DIR / "YC" / "YC-B01.jpg", RemovalMode.HIGH_QUALITY),
        ("user_YC_B01_auto", USER_DIR / "YC" / "YC-B01.jpg", RemovalMode.SMART_AUTO),
        ("user_ZW_F01_anime", USER_DIR / "ZW" / "ZW-F01.jpg", RemovalMode.ANIME),
        ("user_YC_F01_anime", USER_DIR / "YC" / "YC-F01.jpg", RemovalMode.ANIME),
    ]

    summary = []
    try:
        for tag, path, mode in jobs:
            doc = loader.load(path)
            analysis = analyzer.analyze(doc)
            req = JobRequest(
                job_id=f"m4-{tag}",
                document_id=doc.document_id,
                document_version=doc.version,
                mode=mode,
                device_preference=DevicePreference.CPU,
            )
            t0 = time.perf_counter()
            res = hybrid.segment(doc, analysis, req)
            elapsed = round(time.perf_counter() - t0, 3)

            alpha = res.composite_mask.data
            decontam = decontaminate_semi_transparent_edges(doc.rgba, alpha)
            decontam[:, :, 3] = alpha
            coarse = res.debug_masks.get("coarse_mask", alpha)
            _save_matting_sheet(doc, coarse, alpha, decontam, OUT_DIR / f"{tag}_review.png")

            summary.append(
                {
                    "tag": tag,
                    "mode": mode.value,
                    "models_used": list(res.models_used),
                    "needs_review": res.needs_review,
                    "warnings": [w.code for w in res.warnings],
                    "fg_ratio": round(float((alpha > 127).mean()), 4),
                    "semi_transp_ratio": round(float(((alpha > 0) & (alpha < 255)).mean()), 4),
                    "elapsed_s": elapsed,
                }
            )
    finally:
        reg.unload_all()

    (OUT_DIR / "m4_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
