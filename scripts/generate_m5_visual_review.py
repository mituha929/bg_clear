"""Generate Gate B visual review & metrics for M5 (SAM 2.1 Multi-Object & Modes A/B/C/D)."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import psutil
from PIL import Image, ImageDraw

from bgtool.core import DefaultInstanceService, LabBackgroundAnalyzer, SmartHybridSegmenter
from bgtool.core.contracts import (
    CropRect,
    DevicePreference,
    JobRequest,
    MultiObjectOutputMode,
    OutputConfig,
    RemovalMode,
)
from bgtool.io import PillowImageLoader, PngExporter
from bgtool.models import ModelCacheManager, ModelRegistry, Sam2ModelAdapter


ROOT = Path(__file__).resolve().parents[1]
OPEN_DIR = ROOT / "tests" / "fixtures" / "open_diverse"
CACHE_DIR = ROOT / "models_cache"
OUT_DIR = ROOT / "debug_outputs" / "m5_visual_review"

_PALETTE = [
    (255, 80, 80),
    (60, 200, 90),
    (60, 150, 255),
    (255, 190, 40),
    (200, 90, 255),
    (50, 210, 210),
]


def _make_checkerboard(w: int, h: int, cell: int = 16) -> np.ndarray:
    yy, xx = np.indices((h, w))
    grid = ((xx // cell) + (yy // cell)) % 2
    bg = np.empty((h, w, 3), dtype=np.uint8)
    bg[grid == 0] = (232, 232, 232)
    bg[grid == 1] = (182, 182, 182)
    return bg


def _composite_rgb(
    rgb: np.ndarray, alpha: np.ndarray, bg_rgb: np.ndarray | tuple[int, int, int]
) -> np.ndarray:
    a = alpha.astype(np.float32)[..., None] / 255.0
    if isinstance(bg_rgb, tuple):
        bg = np.empty_like(rgb, dtype=np.float32)
        bg[..., 0], bg[..., 1], bg[..., 2] = bg_rgb
    else:
        bg = bg_rgb.astype(np.float32)
    out = rgb.astype(np.float32) * a + bg * (1.0 - a)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _render_instance_boxes(doc_rgb: np.ndarray, instances) -> np.ndarray:
    im = Image.fromarray(doc_rgb.copy(), mode="RGB")
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for idx, inst in enumerate(instances):
        r, g, b = _PALETTE[idx % len(_PALETTE)]
        tint = np.zeros((doc_rgb.shape[0], doc_rgb.shape[1], 4), dtype=np.uint8)
        fg = inst.mask.data > 0
        tint[fg] = (r, g, b, 70)
        tint_im = Image.fromarray(tint, mode="RGBA")
        overlay = Image.alpha_composite(overlay, tint_im)
        draw = ImageDraw.Draw(overlay)
        x0, y0, x1, y1 = inst.bbox.as_box()
        draw.rectangle([x0, y0, max(x0, x1 - 1), max(y0, y1 - 1)], outline=(r, g, b, 240), width=3)
    combined = Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")
    return np.asarray(combined, dtype=np.uint8)


def _save_review_sheet(
    panels: list[np.ndarray], w: int, h: int, out_path: Path, thumb_h: int = 440
) -> None:
    scale = thumb_h / float(h)
    thumb_w = max(1, int(round(w * scale)))
    resized = [
        Image.fromarray(p, mode="RGB").resize((thumb_w, thumb_h), Image.Resampling.BILINEAR)
        for p in panels
    ]
    sheet = Image.new("RGB", (thumb_w * len(resized), thumb_h))
    for i, im in enumerate(resized):
        sheet.paste(im, (i * thumb_w, 0))
    sheet.save(out_path, format="PNG")


def _mem_info() -> dict[str, float]:
    mi = psutil.Process(os.getpid()).memory_info()
    vm = psutil.virtual_memory()
    return {
        "main_rss_mb": round(mi.rss / (1024 * 1024), 2),
        "main_private_mb": round(getattr(mi, "private", mi.rss) / (1024 * 1024), 2),
        "sys_avail_ram_gb": round(vm.available / (1024**3), 3),
    }


def main() -> int:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cache = ModelCacheManager(CACHE_DIR)
    sam2 = Sam2ModelAdapter(cache, offline_only=True, isolated_worker=True)
    reg = ModelRegistry()
    reg.register_adapter(sam2)

    analyzer = LabBackgroundAnalyzer()
    hybrid = SmartHybridSegmenter(reg, analyzer=analyzer)
    inst_service = DefaultInstanceService()
    loader = PillowImageLoader()
    exporter = PngExporter()

    metrics: dict[str, object] = {"scenes": {}}

    try:
        # 1. open_multi_separated_jars.jpg: auto candidates + Modes A/B/C/D + tight-crop manifest check
        jars_doc = loader.load(OPEN_DIR / "open_multi_separated_jars.jpg")
        jars_analysis = analyzer.analyze(jars_doc)
        t0 = time.perf_counter()
        jars_res = hybrid.segment(
            jars_doc,
            jars_analysis,
            JobRequest(
                job_id="m5-jars-auto",
                document_id=jars_doc.document_id,
                document_version=jars_doc.version,
                mode=RemovalMode.SPECIFIED_OBJECTS,
                device_preference=DevicePreference.CPU,
                parameters={"points_per_side": 12, "max_candidates": 24},
            ),
        )
        jars_auto_s = round(time.perf_counter() - t0, 3)
        jars_auto_stats = dict(sam2.last_worker_stats or {})

        # Pick 3 widest candidates (skipping bottom scale/ruler if desired, or first 3)
        sorted_cands = inst_service.filter_and_sort(jars_res.objects, min_area_px=500, sort_by="left_to_right")
        sel_ids = tuple(c.instance_id for c in sorted_cands[:3])
        updated_jars = inst_service.set_selection(jars_res.objects, sel_ids)

        mode_a = inst_service.compose_mask(jars_doc, updated_jars, MultiObjectOutputMode.KEEP_ALL, sel_ids)
        mode_b = inst_service.compose_mask(jars_doc, updated_jars, MultiObjectOutputMode.KEEP_SELECTED, sel_ids)
        mode_d_mask, d_warns = inst_service.compose_mask_with_warnings(
            jars_doc, updated_jars, MultiObjectOutputMode.REMOVE_SELECTED, sel_ids, preserve_original_bg=True
        )

        # Export Mode C tight-cropped + verify zero-shift reconstruction
        jars_exp_dir = OUT_DIR / "jars_mode_c"
        out_paths, manifest_path = exporter.export(
            jars_doc,
            None,
            OutputConfig(
                output_dir=jars_exp_dir,
                multi_object_mode=MultiObjectOutputMode.EXPORT_INDIVIDUAL,
                tight_crop_objects=True,
                crop_padding=6,
                write_manifest=True,
            ),
            instances=updated_jars,
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Verify zero-shift reconstruction on the first selected object
        first_sel = next(i for i in updated_jars if i.selected)
        first_meta = manifest["objects"][0]
        with Image.open(jars_exp_dir / first_meta["filename"]) as obj_im:
            obj_arr = np.asarray(obj_im, dtype=np.uint8)
        recon = np.zeros((jars_doc.height, jars_doc.width, 4), dtype=np.uint8)
        ox, oy = first_meta["offset_x"], first_meta["offset_y"]
        ow, oh = first_meta["output_width"], first_meta["output_height"]
        recon[oy : oy + oh, ox : ox + ow] = obj_arr
        expected_obj = jars_doc.rgba.copy()
        expected_obj[:, :, 3] = np.minimum(first_sel.mask.data, jars_doc.original_alpha)
        fg_visible = expected_obj[:, :, 3] > 0
        zero_shift_ok = bool(
            np.array_equal(recon[:, :, 3], expected_obj[:, :, 3])
            and np.array_equal(
                recon[oy : oy + oh, ox : ox + ow],
                expected_obj[oy : oy + oh, ox : ox + ow],
            )
            and np.array_equal(recon[fg_visible], expected_obj[fg_visible])
        )

        checker_j = _make_checkerboard(jars_doc.width, jars_doc.height)
        _save_review_sheet(
            [
                jars_doc.rgba[:, :, :3],
                _render_instance_boxes(jars_doc.rgba[:, :, :3], jars_res.objects),
                _composite_rgb(jars_doc.rgba[:, :, :3], mode_a.data, checker_j),
                _composite_rgb(jars_doc.rgba[:, :, :3], mode_b.data, checker_j),
                _composite_rgb(jars_doc.rgba[:, :, :3], mode_d_mask.data, checker_j),
            ],
            jars_doc.width,
            jars_doc.height,
            OUT_DIR / "jars_modes_review.png",
        )

        metrics["scenes"]["open_multi_separated_jars"] = {
            "elapsed_s": jars_auto_s,
            "worker_stats": jars_auto_stats,
            "host_mem_after": _mem_info(),
            "candidate_count": len(jars_res.objects),
            "overlap_warnings": [
                {"id": i.instance_id, "warnings": list(i.overlap_warnings)}
                for i in jars_res.objects
                if i.overlap_warnings
            ],
            "mode_c_files": [p.name for p in out_paths],
            "manifest_file": manifest_path.name,
            "zero_shift_reconstruction_exact": zero_shift_ok,
            "mode_d_warnings": [w.code for w in d_warns],
        }

        # 2. open_cat_fur.jpg: auto + positive/negative point prompt separating the two touching cats
        cat_doc = loader.load(OPEN_DIR / "open_cat_fur.jpg")
        cat_analysis = analyzer.analyze(cat_doc)
        t0 = time.perf_counter()
        cat_auto = hybrid.segment(
            cat_doc,
            cat_analysis,
            JobRequest(
                job_id="m5-cat-auto",
                document_id=cat_doc.document_id,
                document_version=cat_doc.version,
                mode=RemovalMode.SPECIFIED_OBJECTS,
                device_preference=DevicePreference.CPU,
                parameters={"points_per_side": 10, "max_candidates": 16},
            ),
        )
        cat_auto_s = round(time.perf_counter() - t0, 3)
        cat_auto_stats = dict(sam2.last_worker_stats or {})

        t1 = time.perf_counter()
        cat_prompt_res = hybrid.segment(
            cat_doc,
            cat_analysis,
            JobRequest(
                job_id="m5-cat-prompt",
                document_id=cat_doc.document_id,
                document_version=cat_doc.version,
                mode=RemovalMode.SPECIFIED_OBJECTS,
                device_preference=DevicePreference.CPU,
                parameters={
                    "point_coords": [[450, 260], [880, 420]],
                    "point_labels": [1, 0],
                },
            ),
        )
        cat_prompt_s = round(time.perf_counter() - t1, 3)
        cat_prompt_stats = dict(sam2.last_worker_stats or {})

        cat_inst = cat_prompt_res.objects[0]
        checker_c = _make_checkerboard(cat_doc.width, cat_doc.height)
        _save_review_sheet(
            [
                cat_doc.rgba[:, :, :3],
                _render_instance_boxes(cat_doc.rgba[:, :, :3], cat_auto.objects),
                _composite_rgb(cat_doc.rgba[:, :, :3], cat_inst.mask.data, checker_c),
                _composite_rgb(cat_doc.rgba[:, :, :3], cat_inst.mask.data, (20, 20, 20)),
                np.repeat(cat_inst.mask.data[:, :, None], 3, axis=2),
            ],
            cat_doc.width,
            cat_doc.height,
            OUT_DIR / "cat_prompt_review.png",
        )
        metrics["scenes"]["open_cat_fur"] = {
            "auto_elapsed_s": cat_auto_s,
            "auto_worker_stats": cat_auto_stats,
            "auto_candidate_count": len(cat_auto.objects),
            "prompt_elapsed_s": cat_prompt_s,
            "prompt_worker_stats": cat_prompt_stats,
            "prompt_score": cat_inst.quality_score,
            "prompt_area_px": int(np.count_nonzero(cat_inst.mask.data > 0)),
            "host_mem_after": _mem_info(),
        }

        # 3. open_touching_chess_pieces.jpg: auto + box prompt isolating one touching piece
        chess_doc = loader.load(OPEN_DIR / "open_touching_chess_pieces.jpg")
        chess_analysis = analyzer.analyze(chess_doc)
        t0 = time.perf_counter()
        chess_auto = hybrid.segment(
            chess_doc,
            chess_analysis,
            JobRequest(
                job_id="m5-chess-auto",
                document_id=chess_doc.document_id,
                document_version=chess_doc.version,
                mode=RemovalMode.SPECIFIED_OBJECTS,
                device_preference=DevicePreference.CPU,
                parameters={"points_per_side": 10, "max_candidates": 16},
            ),
        )
        chess_auto_s = round(time.perf_counter() - t0, 3)
        chess_auto_stats = dict(sam2.last_worker_stats or {})

        box_crop = CropRect(x=625, y=445, width=120, height=210)
        t1 = time.perf_counter()
        chess_box_res = hybrid.segment(
            chess_doc,
            chess_analysis,
            JobRequest(
                job_id="m5-chess-box",
                document_id=chess_doc.document_id,
                document_version=chess_doc.version,
                mode=RemovalMode.SPECIFIED_OBJECTS,
                device_preference=DevicePreference.CPU,
                parameters={"box": box_crop},
            ),
        )
        chess_box_s = round(time.perf_counter() - t1, 3)
        chess_box_stats = dict(sam2.last_worker_stats or {})

        chess_inst = chess_box_res.objects[0]
        checker_ch = _make_checkerboard(chess_doc.width, chess_doc.height)
        _save_review_sheet(
            [
                chess_doc.rgba[:, :, :3],
                _render_instance_boxes(chess_doc.rgba[:, :, :3], chess_auto.objects),
                _composite_rgb(chess_doc.rgba[:, :, :3], chess_inst.mask.data, checker_ch),
                _composite_rgb(chess_doc.rgba[:, :, :3], chess_inst.mask.data, (255, 255, 255)),
                np.repeat(chess_inst.mask.data[:, :, None], 3, axis=2),
            ],
            chess_doc.width,
            chess_doc.height,
            OUT_DIR / "chess_box_review.png",
        )
        metrics["scenes"]["open_touching_chess_pieces"] = {
            "auto_elapsed_s": chess_auto_s,
            "auto_worker_stats": chess_auto_stats,
            "auto_candidate_count": len(chess_auto.objects),
            "box_prompt_elapsed_s": chess_box_s,
            "box_prompt_worker_stats": chess_box_stats,
            "box_prompt_score": chess_inst.quality_score,
            "box_prompt_area_px": int(np.count_nonzero(chess_inst.mask.data > 0)),
            "host_mem_after": _mem_info(),
        }

    finally:
        reg.unload_all()

    metrics["final_host_mem"] = _mem_info()
    (OUT_DIR / "m5_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
