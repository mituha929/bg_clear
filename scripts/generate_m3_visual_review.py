"""Compare M3 offline AI models (isnet-anime, birefnet-general-lite, birefnet-general) on user + CC0 fixtures."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from bgtool.core.contracts import DevicePreference
from bgtool.io import PillowImageLoader
from bgtool.models import BUILTIN_MODELS, ModelCacheManager, ModelRegistry, RembgModelAdapter


ROOT = Path(__file__).resolve().parents[1]
USER_DIR = ROOT / "tests" / "fixtures" / "user"
OPEN_DIR = ROOT / "tests" / "fixtures" / "open_diverse"
CACHE_DIR = ROOT / "models_cache"
OUT_DIR = ROOT / "debug_outputs" / "m3_visual_review"

USER_VISUAL_SET = {
    "YC/YC-B01.jpg",
    "YC/YC-F01.jpg",
    "ZW/ZW-F01.jpg",
    "POL/PO-B01.jpg",
    "XY/XY-B01.png",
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


def _binary_iou_and_diff(m1: np.ndarray, m2: np.ndarray) -> tuple[float, float]:
    b1 = m1 > 127
    b2 = m2 > 127
    inter = int(np.count_nonzero(b1 & b2))
    union = int(np.count_nonzero(b1 | b2))
    if union == 0:
        return 1.0, 0.0
    diff = int(np.count_nonzero(b1 ^ b2))
    return round(inter / union, 4), round(diff / union, 4)


def _save_comparison_sheet(
    doc,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    out_path: Path,
    thumb_h: int = 560,
) -> None:
    rgb = doc.rgba[:, :, :3]
    checker = _make_checkerboard(doc.width, doc.height)
    panel_orig = rgb
    panel_a = _composite_rgb(rgb, mask_a, checker)
    panel_b = _composite_rgb(rgb, mask_b, checker)
    # Diff highlight: green=only A, magenta=only B, white=both
    b_a = mask_a > 127
    b_b = mask_b > 127
    diff_vis = np.zeros_like(rgb)
    diff_vis[b_a & b_b] = (240, 240, 240)
    diff_vis[b_a & ~b_b] = (50, 220, 90)
    diff_vis[~b_a & b_b] = (230, 60, 200)
    panel_black = _composite_rgb(rgb, mask_b, (0, 0, 0))

    panels = [panel_orig, panel_a, panel_b, diff_vis, panel_black]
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
    registry = ModelRegistry()
    for mid in ("isnet-anime", "birefnet-general-lite", "birefnet-general"):
        registry.register_adapter(
            RembgModelAdapter(mid, cache, offline_only=True, allow_auto_download=False),
        )

    loader = PillowImageLoader()

    user_paths = sorted(
        p for p in USER_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    open_paths = sorted(
        p for p in OPEN_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )

    all_items: list[tuple[str, str, object]] = []
    for p in user_paths:
        all_items.append(("user", p.relative_to(USER_DIR).as_posix(), loader.load(p)))
    for p in open_paths:
        all_items.append(("open", p.name, loader.load(p)))

    masks_by_model: dict[str, dict[str, np.ndarray]] = {}
    timings: dict[str, dict[str, float]] = {}

    # Run sequentially per model (single active high-load model in RAM)
    for mid in ("isnet-anime", "birefnet-general-lite", "birefnet-general"):
        t_load0 = time.perf_counter()
        adapter = registry.acquire_exclusive(mid, device=DevicePreference.CPU)
        load_s = round(time.perf_counter() - t_load0, 3)
        masks_by_model[mid] = {}
        timings[mid] = {"load_s": load_s}
        for group, rel, doc in all_items:
            t0 = time.perf_counter()
            mask = adapter.predict_mask(doc)
            dt = round(time.perf_counter() - t0, 3)
            masks_by_model[mid][f"{group}:{rel}"] = mask.data
            timings[mid][f"{group}:{rel}"] = dt
            # Update manifest artifact record cleanly
            if rel == user_paths[0].relative_to(USER_DIR).as_posix() and group == "user":
                onnx_p = cache.rembg_dir / f"{mid}.onnx"
                info = adapter.info()
                cache.record_model_artifact(
                    model_id=mid,
                    backend="rembg",
                    package_version="2.0.69",
                    source_url=info.source_url,
                    revision=info.revision,
                    file_path=onnx_p,
                    license_name=info.license_name,
                    cpu_supported=True,
                )
    registry.unload_all()

    report_rows = []
    for group, rel, doc in all_items:
        key = f"{group}:{rel}"
        m_anime = masks_by_model["isnet-anime"][key]
        m_lite = masks_by_model["birefnet-general-lite"][key]
        m_gen = masks_by_model["birefnet-general"][key]

        iou_ag, diff_ag = _binary_iou_and_diff(m_anime, m_gen)
        iou_lg, diff_lg = _binary_iou_and_diff(m_lite, m_gen)

        row = {
            "group": group,
            "file": rel,
            "size": f"{doc.width}x{doc.height}",
            "anime_fg_ratio": round(float((m_anime > 127).mean()), 4),
            "lite_fg_ratio": round(float((m_lite > 127).mean()), 4),
            "general_fg_ratio": round(float((m_gen > 127).mean()), 4),
            "iou_anime_vs_general": iou_ag,
            "diff_anime_vs_general": diff_ag,
            "iou_lite_vs_general": iou_lg,
            "diff_lite_vs_general": diff_lg,
            "time_anime_s": timings["isnet-anime"][key],
            "time_lite_s": timings["birefnet-general-lite"][key],
            "time_general_s": timings["birefnet-general"][key],
        }
        report_rows.append(row)

        if group == "open":
            safe_name = f"open_{rel.rsplit('.', 1)[0]}_review.png"
            _save_comparison_sheet(doc, m_lite, m_gen, OUT_DIR / safe_name)
        elif rel in USER_VISUAL_SET:
            safe_name = "user_" + rel.replace("/", "_").rsplit(".", 1)[0] + "_review.png"
            _save_comparison_sheet(doc, m_anime, m_gen, OUT_DIR / safe_name)

    summary = {"timings_summary": {k: {"load_s": v["load_s"]} for k, v in timings.items()}, "rows": report_rows}
    (OUT_DIR / "m3_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
