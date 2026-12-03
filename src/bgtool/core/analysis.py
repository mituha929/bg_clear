"""Pre-segmentation background and foreground candidate analysis in CIE L*a*b*."""

from __future__ import annotations

import cv2
import numpy as np

from bgtool.core.contracts import (
    BackgroundAnalysis,
    BackgroundType,
    ColorCandidate,
    CropRect,
    DiagnosticWarning,
    ImageDocument,
    WarningLevel,
)


def rgb_to_cie_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB (..., 3) to true CIE L*a*b* float32 (L in [0, 100], a/b in [-127, 127])."""
    arr = np.asarray(rgb_u8)
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(f"Expected array with trailing RGB channel of size 3, got shape {arr.shape}.")
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float32)

    orig_shape = arr.shape
    flat = arr.reshape(-1, 1, 3).astype(np.float32) / 255.0
    lab_flat = cv2.cvtColor(flat, cv2.COLOR_RGB2LAB)
    return lab_flat.reshape(orig_shape).astype(np.float32, copy=False)


def compute_delta_e76(lab_img: np.ndarray, ref_lab: tuple[float, float, float]) -> np.ndarray:
    """Compute Euclidean CIE ΔE76 distance from `ref_lab` over trailing Lab axis."""
    lab_arr = np.asarray(lab_img, dtype=np.float32)
    if lab_arr.ndim < 1 or lab_arr.shape[-1] != 3:
        raise ValueError(f"Expected Lab array with trailing axis 3, got shape {lab_arr.shape}.")
    ref = np.asarray(ref_lab, dtype=np.float32)
    diff = lab_arr - ref
    return np.sqrt(np.sum(diff * diff, axis=-1)).astype(np.float32, copy=False)


def extract_border_connected_bg(
    candidate_bg: np.ndarray,
    seed_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Keep only 4-connected components of `candidate_bg` touching `seed_mask` (or outer 1-px frame)."""
    h, w = candidate_bg.shape
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=np.uint8)

    num_labels, labels = cv2.connectedComponents(candidate_bg.astype(np.uint8), connectivity=4)
    if num_labels <= 1:
        return np.zeros((h, w), dtype=np.uint8)

    if seed_mask is None:
        perimeter_labels = np.concatenate(
            [labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]
        )
        border_ids = np.unique(perimeter_labels)
    else:
        seed_bool = np.asarray(seed_mask, dtype=bool)
        if not np.any(seed_bool):
            return np.zeros((h, w), dtype=np.uint8)
        border_ids = np.unique(labels[seed_bool])

    border_ids = border_ids[border_ids > 0]
    if border_ids.size == 0:
        return np.zeros((h, w), dtype=np.uint8)

    lut = np.zeros(num_labels, dtype=bool)
    lut[border_ids] = True
    return np.where(lut[labels], np.uint8(255), np.uint8(0))


def build_perimeter_seed_mask(
    delta_e: np.ndarray,
    orig_alpha: np.ndarray,
    low_de: float,
    band: int,
) -> np.ndarray:
    """Build 1-px perimeter seed mask only on edges whose tight background coverage >= 0.50."""
    h, w = delta_e.shape
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=bool)

    band_clamped = max(1, min(band, min(h, w)))
    tight = (delta_e <= low_de) | (orig_alpha < 128)

    top_ratio = float(np.mean(tight[:band_clamped, :]))
    bottom_ratio = float(np.mean(tight[h - band_clamped :, :]))
    left_ratio = float(np.mean(tight[:, :band_clamped]))
    right_ratio = float(np.mean(tight[:, w - band_clamped :]))

    seed_mask = np.zeros((h, w), dtype=bool)
    any_edge = False
    if top_ratio >= 0.50:
        seed_mask[0, :] = tight[0, :]
        any_edge = True
    if bottom_ratio >= 0.50:
        seed_mask[h - 1, :] = tight[h - 1, :]
        any_edge = True
    if left_ratio >= 0.50:
        seed_mask[:, 0] = tight[:, 0]
        any_edge = True
    if right_ratio >= 0.50:
        seed_mask[:, w - 1] = tight[:, w - 1]
        any_edge = True

    if not any_edge:
        fallback_tight = (delta_e <= min(3.0, low_de)) | (orig_alpha < 128)
        seed_mask[0, :] = fallback_tight[0, :]
        seed_mask[h - 1, :] = fallback_tight[h - 1, :]
        seed_mask[:, 0] = fallback_tight[:, 0]
        seed_mask[:, w - 1] = fallback_tight[:, w - 1]

    return seed_mask


def _cluster_border_colors(
    border_lab: np.ndarray,
    border_rgb: np.ndarray,
    max_candidates: int = 3,
    cluster_radius: float = 8.0,
) -> tuple[ColorCandidate, ...]:
    """Extract up to `max_candidates` mode-clustered colors separated by ΔE76 > `cluster_radius`."""
    n_pixels = int(border_lab.shape[0])
    if n_pixels == 0:
        return ()

    # Deterministic stride subsample for fast histogram mode finding on huge images.
    step = max(1, n_pixels // 50_000)
    sample_lab = border_lab[::step]
    remaining = np.ones(sample_lab.shape[0], dtype=bool)

    bin_size = 4.0
    raw_candidates: list[ColorCandidate] = []
    max_probes = max_candidates + 4

    for _ in range(max_probes):
        if not np.any(remaining):
            break

        rem_lab = sample_lab[remaining]
        quantized = np.round(rem_lab / bin_size).astype(np.int32)
        unique_bins, counts = np.unique(quantized, axis=0, return_counts=True)
        top_bin = unique_bins[int(np.argmax(counts))]

        in_top_bin = np.all(quantized == top_bin, axis=1)
        seed_med = np.median(rem_lab[in_top_bin], axis=0)
        seed_lab = (float(seed_med[0]), float(seed_med[1]), float(seed_med[2]))

        rem_dists = compute_delta_e76(rem_lab, seed_lab)
        in_seed_cluster = rem_dists <= cluster_radius
        if np.any(in_seed_cluster):
            ref_med = np.median(rem_lab[in_seed_cluster], axis=0)
            refined_lab = (float(ref_med[0]), float(ref_med[1]), float(ref_med[2]))
        else:
            refined_lab = seed_lab

        # Remove pixels within cluster radius of refined center from remaining pool.
        sample_dists = compute_delta_e76(sample_lab, refined_lab)
        remaining &= sample_dists > cluster_radius

        if any(
            float(np.linalg.norm(np.asarray(refined_lab) - np.asarray(c.lab))) <= cluster_radius
            for c in raw_candidates
        ):
            continue

        all_dists = compute_delta_e76(border_lab, refined_lab)
        in_cluster = all_dists <= cluster_radius
        if not np.any(in_cluster):
            continue

        final_lab_arr = np.median(border_lab[in_cluster], axis=0)
        final_lab = (float(final_lab_arr[0]), float(final_lab_arr[1]), float(final_lab_arr[2]))

        # Re-evaluate against final median Lab so coverage and percentiles match `candidate.lab`.
        final_dists = compute_delta_e76(border_lab, final_lab)
        in_final = final_dists <= cluster_radius
        if not np.any(in_final):
            in_final = in_cluster
            final_dists_in = all_dists[in_cluster]
        else:
            final_dists_in = final_dists[in_final]

        if any(
            float(np.linalg.norm(np.asarray(final_lab) - np.asarray(c.lab))) <= cluster_radius
            for c in raw_candidates
        ):
            continue

        med_rgb_arr = np.median(border_rgb[in_final], axis=0)
        final_rgb = (
            int(np.clip(round(float(med_rgb_arr[0])), 0, 255)),
            int(np.clip(round(float(med_rgb_arr[1])), 0, 255)),
            int(np.clip(round(float(med_rgb_arr[2])), 0, 255)),
        )
        coverage = float(np.count_nonzero(in_final)) / float(n_pixels)
        p50 = float(np.percentile(final_dists_in, 50))
        p90 = float(np.percentile(final_dists_in, 90))

        raw_candidates.append(
            ColorCandidate(
                rgb=final_rgb,
                lab=final_lab,
                coverage_ratio=coverage,
                delta_e_p50=p50,
                delta_e_p90=p90,
            )
        )

    raw_candidates.sort(key=lambda c: c.coverage_ratio, reverse=True)
    return tuple(raw_candidates[:max_candidates])


def _compute_l_gradient(lab_img: np.ndarray) -> np.ndarray:
    """Compute per-pixel CIE L* finite-difference gradient magnitude."""
    h, w = lab_img.shape[:2]
    if h < 2 or w < 2:
        return np.zeros((h, w), dtype=np.float32)
    l_chan = lab_img[..., 0]
    gx = np.abs(np.diff(l_chan, axis=1, prepend=l_chan[:, :1]))
    gy = np.abs(np.diff(l_chan, axis=0, prepend=l_chan[:1, :]))
    return np.hypot(gx, gy).astype(np.float32, copy=False)


class LabBackgroundAnalyzer:
    """Analyzes border color modes, CIE ΔE76 spread, and exterior connectivity."""

    def analyze(self, document: ImageDocument) -> BackgroundAnalysis:
        """Analyze `document` and produce a `BackgroundAnalysis`."""
        h, w = document.height, document.width
        rgb = document.rgba[..., :3]
        orig_alpha = document.original_alpha
        lab_img = rgb_to_cie_lab(rgb)

        min_dim = min(h, w)
        band = max(1, min(min_dim // 4, int(round(min_dim * 0.02))))

        border_mask = np.zeros((h, w), dtype=bool)
        border_mask[:band, :] = True
        border_mask[h - band :, :] = True
        border_mask[:, :band] = True
        border_mask[:, w - band :] = True

        opaque_mask = orig_alpha >= 128
        border_total = int(np.count_nonzero(border_mask))
        opaque_border_mask = border_mask & opaque_mask
        opaque_border_count = int(np.count_nonzero(opaque_border_mask))
        opaque_border_ratio = float(opaque_border_count) / float(max(1, border_total))

        warnings: list[DiagnosticWarning] = []
        grad_map = _compute_l_gradient(lab_img)

        if opaque_border_ratio < 0.50:
            bg_type = BackgroundType.EXISTING_TRANSPARENCY
            candidates: tuple[ColorCandidate, ...] = ()
            low_de = 5.0
            high_de = 12.0
            candidate_bg = orig_alpha < 128
            border_connected_bg_mask = extract_border_connected_bg(candidate_bg)
            if opaque_border_count > 0:
                border_grad_p90 = float(np.percentile(grad_map[opaque_border_mask], 90))
            else:
                border_grad_p90 = 0.0
            confidence = 0.95
        else:
            border_lab = lab_img[opaque_border_mask]
            border_rgb = rgb[opaque_border_mask]
            candidates = _cluster_border_colors(border_lab, border_rgb, max_candidates=3, cluster_radius=8.0)

            if not candidates:
                bg_type = BackgroundType.UNCERTAIN
                low_de = 5.0
                high_de = 12.0
                border_connected_bg_mask = extract_border_connected_bg(orig_alpha < 128)
                border_grad_p90 = float(np.percentile(grad_map[opaque_border_mask], 90))
                confidence = 0.20
            else:
                primary = candidates[0]
                p90 = primary.delta_e_p90
                low_de = float(np.clip(5.0 + 0.45 * p90, 3.5, 8.0))
                high_de = float(np.clip(12.0 + 1.1 * p90, 10.0, 22.0))
                if high_de < low_de + 3.0:
                    high_de = float(np.clip(low_de + 3.0, 10.0, 22.0))

                # Evaluate border gradient on the primary cluster's border pixels so
                # foreground touching one edge (e.g. bust-up torso) does not inflate texture.
                primary_border_dists = compute_delta_e76(border_lab, primary.lab)
                in_primary_border = primary_border_dists <= 8.0
                if np.any(in_primary_border):
                    border_grad_p90 = float(
                        np.percentile(grad_map[opaque_border_mask][in_primary_border], 90)
                    )
                else:
                    border_grad_p90 = float(np.percentile(grad_map[opaque_border_mask], 90))

                sig_clusters = [c for c in candidates if c.coverage_ratio >= 0.15]
                if primary.coverage_ratio >= 0.65 and p90 <= 4.0 and border_grad_p90 <= 2.5:
                    bg_type = BackgroundType.SOLID
                    confidence = float(np.clip(primary.coverage_ratio, 0.75, 0.99))
                elif len(sig_clusters) >= 2 and primary.coverage_ratio < 0.65:
                    if border_grad_p90 <= 4.0:
                        bg_type = BackgroundType.GRADIENT_OR_MULTICOLOR
                        confidence = 0.45
                    else:
                        bg_type = BackgroundType.COMPLEX
                        confidence = 0.20
                elif primary.coverage_ratio >= 0.45 and p90 <= 12.0:
                    if border_grad_p90 <= 6.0:
                        bg_type = BackgroundType.NEAR_SOLID
                        confidence = float(np.clip(0.55 + 0.30 * primary.coverage_ratio, 0.55, 0.85))
                    else:
                        bg_type = BackgroundType.COMPLEX
                        confidence = 0.20
                elif primary.coverage_ratio >= 0.35 and border_grad_p90 <= 3.0:
                    bg_type = BackgroundType.GRADIENT_OR_MULTICOLOR
                    confidence = 0.45
                else:
                    bg_type = BackgroundType.COMPLEX
                    confidence = 0.20

                delta_e_map = compute_delta_e76(lab_img, primary.lab)
                seed_mask = build_perimeter_seed_mask(delta_e_map, orig_alpha, low_de, band)
                candidate_bg = (delta_e_map <= high_de) | (orig_alpha < 128)
                border_connected_bg_mask = extract_border_connected_bg(
                    candidate_bg, seed_mask=seed_mask
                )

        bg_bool = border_connected_bg_mask > 0
        edge_top_bg_ratio = float(np.mean(bg_bool[:band, :]))
        edge_bottom_bg_ratio = float(np.mean(bg_bool[h - band :, :]))
        edge_left_bg_ratio = float(np.mean(bg_bool[:, :band]))
        edge_right_bg_ratio = float(np.mean(bg_bool[:, w - band :]))

        if min(edge_top_bg_ratio, edge_bottom_bg_ratio, edge_left_bg_ratio, edge_right_bg_ratio) < 0.50:
            warnings.append(
                DiagnosticWarning(
                    code="FOREGROUND_TOUCHES_BORDER",
                    level=WarningLevel.INFO,
                    message="Foreground subject touches one or more image borders.",
                    details={
                        "edge_top_bg_ratio": edge_top_bg_ratio,
                        "edge_bottom_bg_ratio": edge_bottom_bg_ratio,
                        "edge_left_bg_ratio": edge_left_bg_ratio,
                        "edge_right_bg_ratio": edge_right_bg_ratio,
                    },
                )
            )

        fg_binary = (~bg_bool) & (orig_alpha > 0)
        fg_ratio = float(np.count_nonzero(fg_binary)) / float(max(1, h * w))

        if fg_ratio < 0.005:
            warnings.append(
                DiagnosticWarning(
                    code="ALL_BACKGROUND",
                    level=WarningLevel.WARNING,
                    message="Image appears to be almost entirely background or transparent.",
                    details={"fg_ratio": fg_ratio},
                )
            )
        elif fg_ratio > 0.995:
            warnings.append(
                DiagnosticWarning(
                    code="ALL_FOREGROUND",
                    level=WarningLevel.WARNING,
                    message="Image appears to be almost entirely foreground without separable border background.",
                    details={"fg_ratio": fg_ratio},
                )
            )

        min_area = max(4, int(0.00005 * h * w)) if (h * w > 4096) else 1
        num_fg, _, fg_stats, _ = cv2.connectedComponentsWithStats(
            fg_binary.astype(np.uint8), connectivity=8
        )
        bboxes_with_area: list[tuple[int, CropRect]] = []
        for lbl in range(1, num_fg):
            area = int(fg_stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x = int(fg_stats[lbl, cv2.CC_STAT_LEFT])
            y = int(fg_stats[lbl, cv2.CC_STAT_TOP])
            bw = int(fg_stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(fg_stats[lbl, cv2.CC_STAT_HEIGHT])
            rect = CropRect(x=x, y=y, width=bw, height=bh)
            rect.validate_against(w, h)
            bboxes_with_area.append((area, rect))

        bboxes_with_area.sort(key=lambda item: (-item[0], item[1].y, item[1].x))
        foreground_bboxes = tuple(rect for _, rect in bboxes_with_area)

        metrics = {
            "edge_top_bg_ratio": edge_top_bg_ratio,
            "edge_bottom_bg_ratio": edge_bottom_bg_ratio,
            "edge_left_bg_ratio": edge_left_bg_ratio,
            "edge_right_bg_ratio": edge_right_bg_ratio,
            "opaque_border_ratio": opaque_border_ratio,
            "low_delta_e": low_de,
            "high_delta_e": high_de,
            "fg_ratio": fg_ratio,
            "border_texture_grad_p90": border_grad_p90,
        }

        return BackgroundAnalysis(
            background_type=bg_type,
            color_candidates=candidates,
            border_connected_bg_mask=border_connected_bg_mask,
            foreground_bboxes=foreground_bboxes,
            confidence=confidence,
            metrics=metrics,
            warnings=tuple(warnings),
        )
