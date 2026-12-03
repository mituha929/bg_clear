"""Generate Gate B visual review composites and metrics for M2 across all 16 user images."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from bgtool.core import LabBackgroundAnalyzer, TraditionalSolidSegmenter
from bgtool.core.contracts import JobRequest, RemovalMode, ShadowPolicy
from bgtool.io import PillowImageLoader


ROOT = Path(__file__).resolve().parents[1]
USER_DIR = ROOT / "tests" / "fixtures" / "user"
OUT_DIR = ROOT / "debug_outputs" / "m2_visual_review"

VISUAL_REVIEW_SET = {
    "YC/YC-B01.jpg",
    "YC/YC-F01.jpg",
    "POL/PO-B01.jpg",
    "XY/XY-B01.png",
    "YT/YT-F01.jpg",
    "ZW/ZW-F01.jpg",
}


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


def _save_review_sheet(doc, alpha: np.ndarray, out_path: Path, thumb_h: int = 640) -> None:
    rgb = doc.rgba[:, :, :3]
    checker = _composite_rgb(rgb, alpha, _make_checkerboard(doc.width, doc.height))
    black = _composite_rgb(rgb, alpha, (0, 0, 0))
    white = _composite_rgb(rgb, alpha, (255, 255, 255))
    alpha_vis = np.repeat(alpha[:, :, None], 3, axis=2)

    panels = [rgb, checker, alpha_vis, black, white]
    scale = thumb_h / float(doc.height)
    thumb_w = max(1, int(round(doc.width * scale)))
    resized = [
        Image.fromarray(p, mode="RGB").resize((thumb_w, thumb_h), Image.Resampling.BILINEAR)
        for p in panels
    ]
    sheet = Image.new("RGB", (thumb_w * len(resized), thumb_h))
    for idx, im in enumerate(resized):
        sheet.paste(im, (idx * thumb_w, 0))
    sheet.save(out_path, format="PNG")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    loader = PillowImageLoader()
    analyzer = LabBackgroundAnalyzer()
    segmenter = TraditionalSolidSegmenter()

    images = sorted(
        p for p in USER_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )

    records = []
    for p in images:
        rel = p.relative_to(USER_DIR).as_posix()
        doc = loader.load(p)
        analysis = analyzer.analyze(doc)
        req = JobRequest(
            job_id=f"review-{p.stem}",
            document_id=doc.document_id,
            document_version=doc.version,
            mode=RemovalMode.SOLID_MANUAL,
            shadow_policy=ShadowPolicy.REMOVE_CAST_SHADOW,
        )
        seg = segmenter.segment(doc, analysis, req)
        alpha = seg.composite_mask.data

        holes_mask = seg.debug_masks.get("enclosed_hole_candidates")
        holes_px = int((holes_mask > 0).sum()) if holes_mask is not None else 0
        shadow_mask = seg.debug_masks.get("cast_shadow_candidates")
        shadow_px = int((shadow_mask > 0).sum()) if shadow_mask is not None else 0

        bot_ret = None
        if "-B" in p.stem:
            bot_rgb = doc.rgba[-20:, :, :3].astype(np.int16)
            nonwhite = np.abs(bot_rgb - 255).max(axis=2) > 25
            bot_ret = round(float((alpha[-20:, :][nonwhite] >= 240).mean()), 4)

        rec = {
            "file": rel,
            "size": f"{doc.width}x{doc.height}",
            "bg_type": analysis.background_type.value,
            "top_rgb": list(analysis.color_candidates[0].rgb),
            "coverage": round(analysis.color_candidates[0].coverage_ratio, 3),
            "fg_ratio": round(float((alpha > 127).mean()), 4),
            "bottom_retention": bot_ret,
            "enclosed_holes_px": holes_px,
            "cast_shadow_px": shadow_px,
            "objects": len(seg.objects),
            "elapsed_s": round(seg.elapsed_seconds, 3),
            "warnings": [w.code for w in seg.warnings],
        }
        records.append(rec)

        if rel in VISUAL_REVIEW_SET:
            safe_name = rel.replace("/", "_").rsplit(".", 1)[0] + "_review.png"
            _save_review_sheet(doc, alpha, OUT_DIR / safe_name)

    (OUT_DIR / "m2_metrics.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(records, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
