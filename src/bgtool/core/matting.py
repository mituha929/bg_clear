"""Local edge matting refinement and semi-transparent edge color decontamination."""

from __future__ import annotations

import cv2
import numpy as np

from bgtool.core.contracts import (
    CancellationToken,
    DevicePreference,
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
) -> np.ndarray:
    """Estimate clean foreground RGB exclusively at semi-transparent edge pixels (`5 <= alpha <= 245` on edge band).

    Strictly preserves bit-identical RGB at `alpha > 245` (including 254..255) and `alpha < 5` (including 0..4) pixels.
    """
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError(f"Expected uint8 (H, W, 4) rgba, got {rgba.shape} {rgba.dtype}.")
    if alpha.shape != rgba.shape[:2] or alpha.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 {rgba.shape[:2]} alpha, got {alpha.shape} {alpha.dtype}."
        )

    out = rgba.copy()
    edge_band = compute_local_edge_band(alpha, radius_px=max(4, int(radius)))
    semi = (alpha >= 5) & (alpha <= 245) & edge_band
    if not np.any(semi):
        return out

    fg_solid = alpha > 245
    if not np.any(fg_solid):
        return out

    fg_weight = fg_solid.astype(np.float32)
    rgb_f = rgba[..., :3].astype(np.float32)
    ksize = max(3, int(radius) * 2 + 1)

    weighted_rgb = rgb_f * fg_weight[..., None]
    blur_rgb = cv2.GaussianBlur(weighted_rgb, (ksize, ksize), 0)
    blur_w = cv2.GaussianBlur(fg_weight, (ksize, ksize), 0)

    valid_w = blur_w > 1e-4
    target = semi & valid_w
    if np.any(target):
        est_rgb = np.clip(
            np.rint(blur_rgb / (blur_w[..., None] + 1e-5)), 0.0, 255.0
        ).astype(np.uint8)
        out[target, :3] = est_rgb[target]

    # Nearest solid foreground fallback if a semi-transparent pixel is farther than `radius`.
    fallback_target = semi & (~valid_w)
    if np.any(fallback_target):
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
            out[sel_y, sel_x, :3] = rgba[fg_ys[src_idx], fg_xs[src_idx], :3]

    return out
