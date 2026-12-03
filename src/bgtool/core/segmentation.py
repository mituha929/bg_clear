"""Traditional CIE L*a*b* perimeter-seeded background removal segmenter."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from bgtool.core.analysis import (
    build_perimeter_seed_mask,
    compute_delta_e76,
    extract_border_connected_bg,
    rgb_to_cie_lab,
)
from bgtool.core.contracts import (
    BackgroundAnalysis,
    BackgroundType,
    CancellationToken,
    CropRect,
    DiagnosticWarning,
    ImageDocument,
    JobRequest,
    Mask,
    ObjectInstance,
    SegmentationResult,
    ShadowPolicy,
    WarningLevel,
)

_MODEL_NAME = "traditional_lab_floodfill"


def _check_cancel(cancel_token: CancellationToken | None) -> None:
    """Cooperatively abort if `cancel_token` has been cancelled."""
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()


def _parse_rgb_override(value: Any) -> tuple[int, int, int] | None:
    """Validate optional manual background RGB tuple from request parameters."""
    if value is None:
        return None
    if len(value) != 3:
        raise ValueError(f"bg_rgb must have 3 channels, got {value!r}.")
    return (
        int(np.clip(int(value[0]), 0, 255)),
        int(np.clip(int(value[1]), 0, 255)),
        int(np.clip(int(value[2]), 0, 255)),
    )


def _compute_ramp(delta_e: np.ndarray, low_de: float, high_de: float) -> np.ndarray:
    """Compute linear alpha ramp [0..255] between `low_de` and `high_de`."""
    span = max(1e-6, high_de - low_de)
    scaled = 255.0 * (delta_e - low_de) / span
    return np.clip(np.rint(scaled), 0.0, 255.0).astype(np.uint8)


class TraditionalSolidSegmenter:
    """CIE ΔE76 perimeter-seeded flood-fill segmenter with soft anti-aliased edges."""

    def segment(
        self,
        document: ImageDocument,
        analysis: BackgroundAnalysis,
        request: JobRequest,
        cancel_token: CancellationToken | None = None,
    ) -> SegmentationResult:
        """Segment `document` using `analysis` and `request.parameters`."""
        t0 = time.perf_counter()
        _check_cancel(cancel_token)

        params = request.parameters or {}
        bg_rgb_override = _parse_rgb_override(params.get("bg_rgb"))

        low_de = (
            float(params["low_delta_e"])
            if params.get("low_delta_e") is not None
            else float(analysis.metrics.get("low_delta_e", 5.0))
        )
        high_de = (
            float(params["high_delta_e"])
            if params.get("high_delta_e") is not None
            else float(analysis.metrics.get("high_delta_e", 12.0))
        )
        if high_de < low_de:
            high_de = low_de

        remove_enclosed_holes = bool(params.get("remove_enclosed_holes", False))
        min_hole_area = max(1, int(params.get("min_hole_area", 200)))

        h, w = document.height, document.width
        rgb = document.rgba[..., :3]
        orig_alpha = document.original_alpha
        lab_img = rgb_to_cie_lab(rgb)

        _check_cancel(cancel_token)

        min_dim = min(h, w)
        band = max(1, min(min_dim // 4, int(round(min_dim * 0.02))))

        use_color_removal = True
        ref_lab: tuple[float, float, float] | None = None

        if bg_rgb_override is not None:
            ref_px = np.array([[list(bg_rgb_override)]], dtype=np.uint8)
            ref_lab_arr = rgb_to_cie_lab(ref_px)[0, 0]
            ref_lab = (float(ref_lab_arr[0]), float(ref_lab_arr[1]), float(ref_lab_arr[2]))
            delta_e = compute_delta_e76(lab_img, ref_lab)
            seed_mask = build_perimeter_seed_mask(delta_e, orig_alpha, low_de, band)
            candidate_bg = (delta_e <= high_de) | (orig_alpha < 128)
            border_bg_mask = extract_border_connected_bg(candidate_bg, seed_mask=seed_mask)
        elif analysis.background_type == BackgroundType.EXISTING_TRANSPARENCY:
            use_color_removal = False
            delta_e = np.full((h, w), 255.0, dtype=np.float32)
            if analysis.border_connected_bg_mask is not None:
                border_bg_mask = analysis.border_connected_bg_mask.copy()
            else:
                border_bg_mask = extract_border_connected_bg(orig_alpha < 128)
        elif analysis.color_candidates:
            ref_lab = analysis.color_candidates[0].lab
            delta_e = compute_delta_e76(lab_img, ref_lab)
            if (
                analysis.border_connected_bg_mask is not None
                and params.get("high_delta_e") is None
                and params.get("low_delta_e") is None
            ):
                border_bg_mask = analysis.border_connected_bg_mask.copy()
            else:
                seed_mask = build_perimeter_seed_mask(delta_e, orig_alpha, low_de, band)
                candidate_bg = (delta_e <= high_de) | (orig_alpha < 128)
                border_bg_mask = extract_border_connected_bg(candidate_bg, seed_mask=seed_mask)
        else:
            use_color_removal = False
            delta_e = np.full((h, w), 255.0, dtype=np.float32)
            border_bg_mask = extract_border_connected_bg(orig_alpha < 128)

        _check_cancel(cancel_token)

        alpha = np.full((h, w), 255, dtype=np.uint8)
        bg_bool = border_bg_mask > 0
        kernel = np.ones((3, 3), dtype=np.uint8)
        ramp = _compute_ramp(delta_e, low_de, high_de)

        if use_color_removal:
            # Smooth transition inside border-connected background mask.
            bg_alpha = np.where(delta_e <= low_de, np.uint8(0), ramp)
            alpha[bg_bool] = bg_alpha[bg_bool]

            # 2-px exterior boundary band for anti-aliased foreground edges.
            dilated_bg = cv2.dilate(border_bg_mask, kernel, iterations=2) > 0
            ext_band = dilated_bg & (~bg_bool) & (delta_e < high_de)
            if np.any(ext_band):
                alpha[ext_band] = np.minimum(alpha[ext_band], ramp[ext_band])
        else:
            alpha[bg_bool] = 0

        _check_cancel(cancel_token)

        warnings: list[DiagnosticWarning] = list(analysis.warnings)
        needs_review = False

        if (
            analysis.background_type
            in (
                BackgroundType.COMPLEX,
                BackgroundType.GRADIENT_OR_MULTICOLOR,
                BackgroundType.UNCERTAIN,
            )
            and bg_rgb_override is None
        ):
            warnings.append(
                DiagnosticWarning(
                    code="COMPLEX_BG_NEEDS_AI",
                    level=WarningLevel.WARNING,
                    message=(
                        f"Background classified as '{analysis.background_type.value}'; "
                        "traditional ΔE76 segmentation may be incomplete and needs review or AI model."
                    ),
                    details={"background_type": analysis.background_type.value},
                )
            )
            needs_review = True

        # Enclosed background hole detection (strictly non-border-connected interior).
        enclosed_holes_mask = np.zeros((h, w), dtype=np.uint8)
        if use_color_removal:
            hole_thresh = min(3.5, low_de)
            interior_cand = (delta_e <= hole_thresh) & (~bg_bool) & (orig_alpha >= 128)
            num_holes, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(
                interior_cand.astype(np.uint8), connectivity=4
            )
            if num_holes > 1:
                keep_hole = np.zeros(num_holes, dtype=bool)
                hole_count = 0
                total_hole_pixels = 0
                for lbl in range(1, num_holes):
                    area = int(h_stats[lbl, cv2.CC_STAT_AREA])
                    if area >= min_hole_area:
                        keep_hole[lbl] = True
                        hole_count += 1
                        total_hole_pixels += area

                if hole_count > 0:
                    enclosed_holes_mask = np.where(
                        keep_hole[h_labels], np.uint8(255), np.uint8(0)
                    )
                    warnings.append(
                        DiagnosticWarning(
                            code="ENCLOSED_BG_HOLES_DETECTED",
                            level=WarningLevel.INFO,
                            message=(
                                f"Detected {hole_count} enclosed background hole candidate(s) "
                                f"with area >= {min_hole_area} px."
                            ),
                            details={
                                "hole_count": hole_count,
                                "total_hole_pixels": total_hole_pixels,
                                "min_hole_area": min_hole_area,
                                "removed": remove_enclosed_holes,
                            },
                        )
                    )

                    if remove_enclosed_holes:
                        hole_bool = enclosed_holes_mask > 0
                        alpha[hole_bool] = 0
                        hole_dilated = cv2.dilate(enclosed_holes_mask, kernel, iterations=2) > 0
                        hole_perim = hole_dilated & (~hole_bool) & (delta_e < high_de)
                        if np.any(hole_perim):
                            alpha[hole_perim] = np.minimum(alpha[hole_perim], ramp[hole_perim])

        _check_cancel(cancel_token)

        # Conservative cast shadow handling on bright backgrounds.
        cast_shadow_mask = np.zeros((h, w), dtype=np.uint8)
        if (
            use_color_removal
            and request.shadow_policy == ShadowPolicy.REMOVE_CAST_SHADOW
            and ref_lab is not None
            and ref_lab[0] > 90.0
        ):
            chroma = np.hypot(lab_img[..., 1], lab_img[..., 2])
            l_chan = lab_img[..., 0]
            shadow_thresh = max(28.0, high_de * 2.2)
            shadow_pix = (
                (chroma < 8.0)
                & (l_chan > 75.0)
                & (delta_e <= shadow_thresh)
                & (~bg_bool)
                & (orig_alpha >= 128)
            )
            if np.any(shadow_pix):
                num_sh, sh_labels, sh_stats, _ = cv2.connectedComponentsWithStats(
                    shadow_pix.astype(np.uint8), connectivity=4
                )
                if num_sh > 1:
                    bg_adj = cv2.dilate(border_bg_mask, kernel, iterations=1) > 0
                    adj_labels = np.unique(sh_labels[bg_adj & shadow_pix])
                    adj_labels = adj_labels[adj_labels > 0]

                    top_trunc = float(analysis.metrics.get("edge_top_bg_ratio", 1.0)) < 0.50
                    bottom_trunc = float(analysis.metrics.get("edge_bottom_bg_ratio", 1.0)) < 0.50
                    left_trunc = float(analysis.metrics.get("edge_left_bg_ratio", 1.0)) < 0.50
                    right_trunc = float(analysis.metrics.get("edge_right_bg_ratio", 1.0)) < 0.50
                    max_shadow_area = max(5000, int(0.025 * h * w))

                    keep_sh = np.zeros(num_sh, dtype=bool)
                    for lbl in adj_labels:
                        area = int(sh_stats[lbl, cv2.CC_STAT_AREA])
                        if area > max_shadow_area:
                            continue
                        sx = int(sh_stats[lbl, cv2.CC_STAT_LEFT])
                        sy = int(sh_stats[lbl, cv2.CC_STAT_TOP])
                        sw = int(sh_stats[lbl, cv2.CC_STAT_WIDTH])
                        sh = int(sh_stats[lbl, cv2.CC_STAT_HEIGHT])
                        if (
                            (top_trunc and sy == 0)
                            or (bottom_trunc and sy + sh == h)
                            or (left_trunc and sx == 0)
                            or (right_trunc and sx + sw == w)
                        ):
                            continue
                        keep_sh[lbl] = True

                    exterior_shadow = keep_sh[sh_labels]
                    if np.any(exterior_shadow):
                        cast_shadow_mask = np.where(exterior_shadow, np.uint8(255), np.uint8(0))
                        s_span = max(1e-6, shadow_thresh - high_de)
                        norm_de = np.clip((delta_e - high_de) / s_span, 0.0, 1.0)
                        shadow_alpha = np.clip(
                            np.rint(160.0 * (norm_de ** 1.5)), 0.0, 160.0
                        ).astype(np.uint8)
                        alpha[exterior_shadow] = np.minimum(
                            alpha[exterior_shadow], shadow_alpha[exterior_shadow]
                        )

        # Original alpha ceiling (T12): never resurrect pre-existing transparency.
        alpha = np.minimum(alpha, orig_alpha).astype(np.uint8, copy=False)

        _check_cancel(cancel_token)

        # Extract ObjectInstance list from remaining foreground components.
        fg_binary = (alpha > 0).astype(np.uint8)
        min_area = max(4, int(0.00005 * h * w)) if (h * w > 4096) else 1
        num_obj, obj_labels, obj_stats, _ = cv2.connectedComponentsWithStats(
            fg_binary, connectivity=8
        )

        comp_records: list[tuple[int, int, CropRect]] = []
        for lbl in range(1, num_obj):
            area = int(obj_stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x = int(obj_stats[lbl, cv2.CC_STAT_LEFT])
            y = int(obj_stats[lbl, cv2.CC_STAT_TOP])
            bw = int(obj_stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(obj_stats[lbl, cv2.CC_STAT_HEIGHT])
            rect = CropRect(x=x, y=y, width=bw, height=bh)
            rect.validate_against(w, h)
            comp_records.append((area, lbl, rect))

        comp_records.sort(key=lambda item: (-item[0], item[2].y, item[2].x))

        instances: list[ObjectInstance] = []
        for idx, (_, lbl, rect) in enumerate(comp_records, start=1):
            inst_mask_data = np.where(obj_labels == lbl, alpha, np.uint8(0))
            instances.append(
                ObjectInstance(
                    instance_id=f"obj_{idx:02d}",
                    name=f"物件 {idx:02d}",
                    bbox=rect,
                    mask=Mask(data=inst_mask_data, source=_MODEL_NAME),
                    source_model=_MODEL_NAME,
                    quality_score=None,
                    selected=True,
                )
            )

        delta_e_preview = (
            np.clip(np.rint(delta_e * (255.0 / 100.0)), 0.0, 255.0).astype(np.uint8)
            if use_color_removal
            else np.zeros((h, w), dtype=np.uint8)
        )
        debug_masks = {
            "border_connected_bg": border_bg_mask,
            "delta_e_preview": delta_e_preview,
            "enclosed_hole_candidates": enclosed_holes_mask,
            "cast_shadow_candidates": cast_shadow_mask,
        }

        elapsed = time.perf_counter() - t0
        return SegmentationResult(
            composite_mask=Mask(data=alpha, source=_MODEL_NAME),
            objects=tuple(instances),
            analysis=analysis,
            models_used=(_MODEL_NAME,),
            parameters=dict(params),
            elapsed_seconds=elapsed,
            needs_review=needs_review,
            warnings=tuple(warnings),
            debug_masks=debug_masks,
        )
