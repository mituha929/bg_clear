"""Generate Gate B visual review & metrics for M6 (Manual Alpha Brush & Edit History T21)."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

from bgtool.core import (
    BrushMode,
    BrushStroke,
    LabBackgroundAnalyzer,
    TraditionalSolidSegmenter,
    apply_brush_stroke,
)
from bgtool.core.contracts import (
    CropRect,
    EdgeDecontaminationMode,
    JobRequest,
    Mask,
    OutputConfig,
    RemovalMode,
)
from bgtool.io import PillowImageLoader, PngExporter
from bgtool.services import COMPOSITE_TARGET_ID, EditHistoryService


ROOT = Path(__file__).resolve().parents[1]
USER_DIR = ROOT / "tests" / "fixtures" / "user"
OPEN_DIR = ROOT / "tests" / "fixtures" / "open_diverse"
OUT_DIR = ROOT / "debug_outputs" / "m6_visual_review"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1_048_576), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _save_sheet(
    panels: list[np.ndarray], w: int, h: int, out_path: Path, thumb_h: int = 512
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


def main() -> int:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    loader = PillowImageLoader()
    exporter = PngExporter()
    analyzer = LabBackgroundAnalyzer()
    trad = TraditionalSolidSegmenter()
    history = EditHistoryService()

    metrics: dict[str, object] = {}

    # 1. Existing transparency specimen: erase -> restore (must respect original_alpha ceiling!) -> undo -> redo
    penguin_path = OPEN_DIR / "open_existing_transparent_penguin.png"
    penguin_sha_before = _sha256_file(penguin_path)
    penguin_doc = loader.load(penguin_path)
    history.reset_for_document(penguin_doc, base_composite=penguin_doc.original_alpha)

    t0 = time.perf_counter()
    erased_alpha, erase_dirty = apply_brush_stroke(
        history.get_mask(COMPOSITE_TARGET_ID),
        penguin_doc.original_alpha,
        BrushStroke(
            mode=BrushMode.ERASE,
            points=((180.0, 220.0), (330.0, 300.0)),
            radius=48.0,
            hardness=0.5,
            strength=1.0,
        ),
    )
    history.record_mask_change(COMPOSITE_TARGET_ID, erased_alpha, label="擦除筆刷")

    restored_alpha, restore_dirty = apply_brush_stroke(
        history.get_mask(COMPOSITE_TARGET_ID),
        penguin_doc.original_alpha,
        BrushStroke(
            mode=BrushMode.RESTORE,
            points=((60.0, 60.0), (320.0, 280.0)),
            radius=64.0,
            hardness=0.6,
            strength=1.0,
        ),
    )
    history.record_mask_change(COMPOSITE_TARGET_ID, restored_alpha, label="恢復筆刷")
    penguin_stroke_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    alpha_ceiling_ok = bool(np.all(restored_alpha <= penguin_doc.original_alpha))
    transparent_stay_zero = bool(
        np.all(restored_alpha[penguin_doc.original_alpha == 0] == 0)
    )

    history.undo()
    after_undo_matches_erased = bool(
        np.array_equal(history.get_mask(COMPOSITE_TARGET_ID), erased_alpha)
    )
    history.undo()
    after_second_undo_clean = not history.has_manual_edits()
    history.redo()
    history.redo()
    after_redo_matches_restored = bool(
        np.array_equal(history.get_mask(COMPOSITE_TARGET_ID), restored_alpha)
    )

    # Export with crop & verify original RGB exact preservation
    crop_p = CropRect(x=64, y=64, width=384, height=384)
    exp_dir = OUT_DIR / "exports"
    out_paths, _ = exporter.export(
        penguin_doc,
        Mask(data=history.get_mask(COMPOSITE_TARGET_ID), source="manual_edit"),
        OutputConfig(
            output_dir=exp_dir,
            crop_rect=crop_p,
            edge_decontamination=EdgeDecontaminationMode.OFF,
        ),
    )
    with Image.open(out_paths[0]) as exp_im:
        exp_arr = np.asarray(exp_im, dtype=np.uint8)
    expected_rgb_slice = penguin_doc.rgba[64 : 64 + 384, 64 : 64 + 384, :3]
    penguin_rgb_exact = bool(np.array_equal(exp_arr[:, :, :3], expected_rgb_slice))
    penguin_sha_after = _sha256_file(penguin_path)

    chk_p = _make_checkerboard(penguin_doc.width, penguin_doc.height)
    _save_sheet(
        [
            _composite_rgb(penguin_doc.rgba[:, :, :3], penguin_doc.original_alpha, chk_p),
            _composite_rgb(penguin_doc.rgba[:, :, :3], erased_alpha, chk_p),
            _composite_rgb(penguin_doc.rgba[:, :, :3], restored_alpha, chk_p),
            np.repeat(restored_alpha[:, :, None], 3, axis=2),
        ],
        penguin_doc.width,
        penguin_doc.height,
        OUT_DIR / "penguin_brush_review.png",
    )

    metrics["open_existing_transparent_penguin"] = {
        "source_sha256_unchanged": penguin_sha_before == penguin_sha_after,
        "two_strokes_total_ms": penguin_stroke_ms,
        "erase_dirty_rect": erase_dirty.as_box() if erase_dirty else None,
        "restore_dirty_rect": restore_dirty.as_box() if restore_dirty else None,
        "original_alpha_ceiling_ok": alpha_ceiling_ok,
        "transparent_bg_stays_zero": transparent_stay_zero,
        "undo_redo_exact": (
            after_undo_matches_erased
            and after_second_undo_clean
            and after_redo_matches_restored
        ),
        "exported_file": out_paths[0].name,
        "exported_rgb_pixel_exact": penguin_rgb_exact,
    }

    # 2. High-res character portrait YC-B01.jpg (1856x2304): traditional solid base -> erase/restore -> export
    yc_path = USER_DIR / "YC" / "YC-B01.jpg"
    yc_sha_before = _sha256_file(yc_path)
    yc_doc = loader.load(yc_path)
    yc_analysis = analyzer.analyze(yc_doc)
    yc_res = trad.segment(
        yc_doc,
        yc_analysis,
        JobRequest(
            job_id="m6-yc-base",
            document_id=yc_doc.document_id,
            document_version=yc_doc.version,
            mode=RemovalMode.SOLID_MANUAL,
        ),
    )
    base_mask = yc_res.composite_mask.data
    history.reset_for_document(yc_doc, base_composite=base_mask)

    t1 = time.perf_counter()
    yc_edited, yc_dirty = apply_brush_stroke(
        history.get_mask(COMPOSITE_TARGET_ID),
        yc_doc.original_alpha,
        BrushStroke(
            mode=BrushMode.ERASE,
            points=((650.0, 1450.0), (1180.0, 1750.0)),
            radius=90.0,
            hardness=0.5,
            strength=1.0,
        ),
    )
    yc_stroke_ms = round((time.perf_counter() - t1) * 1000.0, 2)
    history.record_mask_change(COMPOSITE_TARGET_ID, yc_edited, label="擦除測試")

    # Simulate re-run model preserving manual edits
    history.set_base_masks(base_mask, preserve_manual_edits=True)
    preserved_ok = bool(np.array_equal(history.get_mask(COMPOSITE_TARGET_ID), yc_edited))
    history.undo()
    undone_to_new_base_ok = bool(
        np.array_equal(history.get_mask(COMPOSITE_TARGET_ID), base_mask)
        and not history.has_manual_edits()
    )
    history.redo()

    yc_out_paths, _ = exporter.export(
        yc_doc,
        Mask(data=history.get_mask(COMPOSITE_TARGET_ID), source="manual_edit"),
        OutputConfig(
            output_dir=exp_dir,
            crop_rect=CropRect(x=200, y=100, width=1400, height=2000),
            edge_decontamination=EdgeDecontaminationMode.OFF,
        ),
    )
    with Image.open(yc_out_paths[0]) as yc_exp:
        yc_exp_arr = np.asarray(yc_exp, dtype=np.uint8)
    yc_rgb_exact = bool(
        np.array_equal(
            yc_exp_arr[:, :, :3], yc_doc.rgba[100 : 100 + 2000, 200 : 200 + 1400, :3]
        )
    )
    yc_sha_after = _sha256_file(yc_path)

    chk_y = _make_checkerboard(yc_doc.width, yc_doc.height)
    _save_sheet(
        [
            yc_doc.rgba[:, :, :3],
            _composite_rgb(yc_doc.rgba[:, :, :3], base_mask, chk_y),
            _composite_rgb(yc_doc.rgba[:, :, :3], yc_edited, chk_y),
            np.repeat(yc_edited[:, :, None], 3, axis=2),
        ],
        yc_doc.width,
        yc_doc.height,
        OUT_DIR / "yc_b01_brush_review.png",
    )

    metrics["user_YC_B01"] = {
        "dimensions": [yc_doc.width, yc_doc.height],
        "source_sha256_unchanged": yc_sha_before == yc_sha_after,
        "highres_stroke_ms": yc_stroke_ms,
        "dirty_rect": yc_dirty.as_box() if yc_dirty else None,
        "rerun_preserve_and_undo_to_base_ok": preserved_ok and undone_to_new_base_ok,
        "exported_file": yc_out_paths[0].name,
        "exported_rgb_pixel_exact": yc_rgb_exact,
    }

    (OUT_DIR / "m6_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
