"""Local edge matting refinement and semi-transparent edge color decontamination."""

from __future__ import annotations

import cv2
import numpy as np

from bgtool.core.contracts import (
    CancellationToken,
    DevicePreference,
    EdgeDecontaminationMode,
    ImageDocument,
    Mask,
)
from bgtool.models.registry import ModelRegistry


def compute_local_edge_band(coarse_alpha: np.ndarray, radius_px: int = 16) -> np.ndarray:
    """Compute a 2D bool band around semi-transparent and silhouette boundary pixels."""
    h, w = coarse_alpha.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=bool)

    transition = (coarse_alpha > 10) & (coarse_alpha < 245)
    radius = max(0, int(radius_px))
    if radius == 0:
        return transition

    fg_bin = (coarse_alpha >= 128).astype(np.uint8)
    ksize = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    dilated = cv2.dilate(fg_bin, kernel) > 0
    eroded = cv2.erode(fg_bin, kernel) > 0
    return (dilated ^ eroded) | transition


class LocalEdgeMattingRefiner:
    """Refines only the local edge band of a coarse mask using `birefnet-matting`."""

    def __init__(
        self,
        registry: ModelRegistry,
        device: DevicePreference = DevicePreference.AUTO,
        edge_band_radius: int = 16,
    ) -> None:
        self._registry = registry
        self._device = device
        self._edge_band_radius = max(0, int(edge_band_radius))

    def refine(
        self,
        document: ImageDocument,
        coarse_mask: Mask,
        cancel_token: CancellationToken | None = None,
    ) -> Mask:
        """Replace only `compute_local_edge_band(coarse_mask)` with BiRefNet-matting predictions."""
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        adapter = self._registry.acquire_exclusive(
            "birefnet-matting", device=self._device
        )
        mat_mask = adapter.predict_mask(document, cancel_token=cancel_token)

        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        band = compute_local_edge_band(
            coarse_mask.data, radius_px=self._edge_band_radius
        )
        out = coarse_mask.data.copy()
        out[band] = mat_mask.data[band]
        out = np.minimum(out, document.original_alpha).astype(np.uint8, copy=False)
        return Mask(data=out, source=f"{coarse_mask.source}+birefnet-matting")


def decontaminate_semi_transparent_edges(
    rgba: np.ndarray,
    alpha: np.ndarray,
    radius: int = 15,
    upper_alpha: int = 245,
    strength: float = 1.0,
) -> np.ndarray:
    """Estimate clean foreground RGB exclusively at semi-transparent edge pixels (`5 <= alpha <= upper_alpha` on edge band).

    Strictly preserves bit-identical RGB at `alpha > upper_alpha` and `alpha < 5` pixels.
    """
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError(f"Expected uint8 (H, W, 4) rgba, got {rgba.shape} {rgba.dtype}.")
    if alpha.shape != rgba.shape[:2] or alpha.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 {rgba.shape[:2]} alpha, got {alpha.shape} {alpha.dtype}."
        )

    strength_clamped = float(np.clip(strength, 0.0, 1.0))
    out = rgba.copy()
    if strength_clamped <= 0.0:
        return out

    upper = int(np.clip(upper_alpha, 5, 254))
    edge_band = compute_local_edge_band(alpha, radius_px=max(4, int(radius)))
    semi = (alpha >= 5) & (alpha <= upper) & edge_band
    if not np.any(semi):
        return out

    fg_solid = alpha > upper
    if not np.any(fg_solid):
        return out

    h, w = alpha.shape
    ksize = max(3, int(radius) * 2 + 1)
    pad = ksize

    # Restrict Gaussian blur strictly to padded bbox of semi pixels (bit-identical to full-image blur).
    row_any = np.any(semi, axis=1)
    col_any = np.any(semi, axis=0)
    sy0 = max(0, int(np.argmax(row_any)) - pad)
    sy1 = min(h, int(len(row_any) - np.argmax(row_any[::-1])) + pad)
    sx0 = max(0, int(np.argmax(col_any)) - pad)
    sx1 = min(w, int(len(col_any) - np.argmax(col_any[::-1])) + pad)

    fg_roi = fg_solid[sy0:sy1, sx0:sx1]
    semi_roi = semi[sy0:sy1, sx0:sx1]
    rgb_roi_f = rgba[sy0:sy1, sx0:sx1, :3].astype(np.float32)
    fg_weight_roi = fg_roi.astype(np.float32)

    weighted_rgb = rgb_roi_f * fg_weight_roi[..., None]
    blur_rgb = cv2.GaussianBlur(weighted_rgb, (ksize, ksize), 0)
    blur_w = cv2.GaussianBlur(fg_weight_roi, (ksize, ksize), 0)

    valid_w_roi = blur_w > 1e-4
    target_roi = semi_roi & valid_w_roi
    if np.any(target_roi):
        est_rgb_f = np.clip(blur_rgb / (blur_w[..., None] + 1e-5), 0.0, 255.0)
        if strength_clamped < 1.0:
            blended = rgb_roi_f * (1.0 - strength_clamped) + est_rgb_f * strength_clamped
            est_rgb = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
        else:
            est_rgb = np.rint(est_rgb_f).astype(np.uint8)
        out[sy0:sy1, sx0:sx1, :3][target_roi] = est_rgb[target_roi]

    # Nearest solid foreground fallback if a semi-transparent pixel is farther than `radius`.
    fallback_roi = semi_roi & (~valid_w_roi)
    if np.any(fallback_roi):
        fallback_target = np.zeros((h, w), dtype=bool)
        fallback_target[sy0:sy1, sx0:sx1] = fallback_roi
        inv_mask = np.where(fg_solid, np.uint8(0), np.uint8(255))
        _, labels = cv2.distanceTransformWithLabels(
            inv_mask, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
        )
        fg_ys, fg_xs = np.where(fg_solid)
        # distanceTransformWithLabels assigns 1-based labels to zero-pixels in scan order.
        if fg_ys.size > 0:
            lbls = labels[fallback_target] - 1
            valid_lbl = (lbls >= 0) & (lbls < fg_ys.size)
            fb_ys, fb_xs = np.where(fallback_target)
            sel_y = fb_ys[valid_lbl]
            sel_x = fb_xs[valid_lbl]
            src_idx = lbls[valid_lbl]
            src_rgb = rgba[fg_ys[src_idx], fg_xs[src_idx], :3]
            if strength_clamped < 1.0:
                orig_rgb = rgba[sel_y, sel_x, :3].astype(np.float32)
                blended_fb = orig_rgb * (1.0 - strength_clamped) + src_rgb.astype(np.float32) * strength_clamped
                out[sel_y, sel_x, :3] = np.clip(np.rint(blended_fb), 0.0, 255.0).astype(np.uint8)
            else:
                out[sel_y, sel_x, :3] = src_rgb

    return out


def apply_edge_refinement(
    rgba: np.ndarray,
    alpha: np.ndarray,
    *,
    edge_decontamination: EdgeDecontaminationMode = EdgeDecontaminationMode.OFF,
    edge_choke_px: float = 0.0,
    alpha_cutoff: int = 0,
    defringe_strength: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply non-destructive edge halo refinement (cutoff, subpixel inward choke, and defringe).

    When all parameters are at defaults (`OFF`, `edge_choke_px=0.0`, `alpha_cutoff=0`),
    returns bit-identical RGB and alpha without modification.
    """
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError(f"Expected uint8 (H, W, 4) rgba, got {rgba.shape} {rgba.dtype}.")
    if alpha.shape != rgba.shape[:2] or alpha.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 {rgba.shape[:2]} alpha, got {alpha.shape} {alpha.dtype}."
        )

    refined_alpha = alpha.copy()

    cutoff = int(np.clip(alpha_cutoff, 0, 254))
    if cutoff > 0:
        refined_alpha[refined_alpha < cutoff] = 0

    choke = float(max(0.0, edge_choke_px))
    if choke > 0.0 and np.any(refined_alpha > 0):
        fg_binary = (refined_alpha > 0).astype(np.uint8)
        dist = cv2.distanceTransform(fg_binary, cv2.DIST_L2, 5)
        band = (refined_alpha > 0) & (dist < choke + 1.0)
        if np.any(band):
            scale = np.clip(dist[band] - choke, 0.0, 1.0)
            refined_alpha[band] = np.clip(
                np.rint(refined_alpha[band].astype(np.float32) * scale),
                0.0,
                255.0,
            ).astype(np.uint8)

    if edge_decontamination == EdgeDecontaminationMode.SEMI_TRANSPARENT_ONLY:
        out_rgba = decontaminate_semi_transparent_edges(
            rgba,
            refined_alpha,
            radius=15,
            upper_alpha=254,
            strength=defringe_strength,
        )
    else:
        out_rgba = rgba.copy()

    out_rgba[:, :, 3] = refined_alpha
    return out_rgba, refined_alpha
