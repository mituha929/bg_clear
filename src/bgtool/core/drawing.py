"""Pure CPU non-destructive RGBA drawing engine (pen, eraser, bucket, shapes, text)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bgtool.core.contracts import CropRect


class DrawingTool(str, Enum):
    """Supported non-destructive drawing tools."""

    PEN = "pen"
    ERASER = "eraser"
    BUCKET = "bucket"
    LINE = "line"
    RECTANGLE = "rectangle"
    ELLIPSE = "ellipse"
    TEXT = "text"


@dataclass(frozen=True)
class DrawingStyle:
    """Validated drawing parameters."""

    color: tuple[int, int, int] = (255, 0, 0)
    radius: float = 2.0
    opacity: float = 1.0
    hardness: float = 0.85
    filled: bool = False
    tolerance: float = 16.0
    font_size: int = 24

    def __post_init__(self) -> None:
        if len(self.color) != 3:
            raise ValueError(f"DrawingStyle.color must have 3 channels, got {self.color!r}.")
        r, g, b = (int(self.color[0]), int(self.color[1]), int(self.color[2]))
        if not (0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255):
            raise ValueError(f"DrawingStyle.color channels must be in [0, 255], got {self.color!r}.")
        if not (0.5 <= float(self.radius) <= 200.0):
            raise ValueError(f"DrawingStyle.radius must be in [0.5, 200.0], got {self.radius!r}.")
        if not (0.0 <= float(self.opacity) <= 1.0):
            raise ValueError(f"DrawingStyle.opacity must be in [0.0, 1.0], got {self.opacity!r}.")
        if not (0.0 <= float(self.hardness) <= 1.0):
            raise ValueError(f"DrawingStyle.hardness must be in [0.0, 1.0], got {self.hardness!r}.")
        if float(self.tolerance) < 0.0:
            raise ValueError(f"DrawingStyle.tolerance must be >= 0, got {self.tolerance!r}.")
        if int(self.font_size) < 6:
            raise ValueError(f"DrawingStyle.font_size must be >= 6, got {self.font_size!r}.")


def _validate_rgba_layer(layer_rgba: np.ndarray) -> None:
    if not isinstance(layer_rgba, np.ndarray) or layer_rgba.ndim != 3 or layer_rgba.shape[2] != 4:
        raise ValueError("Expected 3D (H, W, 4) RGBA ndarray.")
    if layer_rgba.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGBA ndarray, got {layer_rgba.dtype}.")


def _compute_dirty_rect(before: np.ndarray, after: np.ndarray) -> CropRect | None:
    diff = np.any(before != after, axis=2)
    ys, xs = np.where(diff)
    if ys.size == 0:
        return None
    return CropRect(
        x=int(xs.min()),
        y=int(ys.min()),
        width=int(xs.max() - xs.min() + 1),
        height=int(ys.max() - ys.min() + 1),
    )


def _blend_source_over_roi(
    dst_roi: np.ndarray,
    src_rgb: tuple[int, int, int],
    src_alpha_map: np.ndarray,
) -> np.ndarray:
    """Blend uniform `src_rgb` with per-pixel `src_alpha_map` (0..1) over `dst_roi` (straight RGBA)."""
    sa = np.clip(src_alpha_map.astype(np.float32), 0.0, 1.0)
    da = dst_roi[:, :, 3].astype(np.float32) / 255.0
    out_a = sa + da * (1.0 - sa)

    out_rgb = np.zeros_like(dst_roi[:, :, :3], dtype=np.float32)
    dst_rgb = dst_roi[:, :, :3].astype(np.float32)
    sr, sg, sb = (float(src_rgb[0]), float(src_rgb[1]), float(src_rgb[2]))

    nonzero = out_a > 1e-6
    if np.any(nonzero):
        inv_oa = np.zeros_like(out_a)
        inv_oa[nonzero] = 1.0 / out_a[nonzero]
        for idx, chan in enumerate((sr, sg, sb)):
            num = chan * sa + dst_rgb[:, :, idx] * da * (1.0 - sa)
            out_rgb[:, :, idx] = num * inv_oa

    result = dst_roi.copy()
    result[nonzero, :3] = np.clip(np.rint(out_rgb[nonzero]), 0.0, 255.0).astype(np.uint8)
    result[:, :, 3] = np.clip(np.rint(out_a * 255.0), 0.0, 255.0).astype(np.uint8)
    return result


def composite_rgba_over(base_rgba: np.ndarray, overlay_rgba: np.ndarray) -> np.ndarray:
    """Composite straight RGBA `overlay_rgba` over `base_rgba` using Porter-Duff source-over."""
    _validate_rgba_layer(base_rgba)
    _validate_rgba_layer(overlay_rgba)
    if base_rgba.shape != overlay_rgba.shape:
        raise ValueError(
            f"Shape mismatch: base={base_rgba.shape}, overlay={overlay_rgba.shape}."
        )
    if not np.any(overlay_rgba[:, :, 3] > 0):
        return base_rgba.copy()

    sa = overlay_rgba[:, :, 3:4].astype(np.float32) / 255.0
    da = base_rgba[:, :, 3:4].astype(np.float32) / 255.0
    out_a = sa + da * (1.0 - sa)

    src_rgb = overlay_rgba[:, :, :3].astype(np.float32)
    dst_rgb = base_rgba[:, :, :3].astype(np.float32)
    num = src_rgb * sa + dst_rgb * da * (1.0 - sa)

    out_rgb = np.zeros_like(src_rgb)
    nonzero = out_a[:, :, 0] > 1e-6
    out_rgb[nonzero] = num[nonzero] / out_a[nonzero]

    out = np.zeros_like(base_rgba, dtype=np.uint8)
    out[:, :, :3] = np.clip(np.rint(out_rgb), 0.0, 255.0).astype(np.uint8)
    out[:, :, 3] = np.clip(np.rint(out_a[:, :, 0] * 255.0), 0.0, 255.0).astype(np.uint8)
    return out


def apply_draw_stroke(
    layer_rgba: np.ndarray,
    points: Iterable[tuple[float, float]],
    style: DrawingStyle,
    *,
    eraser: bool = False,
    in_place: bool = False,
) -> tuple[np.ndarray, CropRect | None]:
    """Render a continuous anti-aliased stroke (supporting radius down to 0.5 px) onto `layer_rgba`."""
    _validate_rgba_layer(layer_rgba)
    pts = [(float(x), float(y)) for x, y in points]
    if not pts:
        return layer_rgba.copy(), None

    h, w = layer_rgba.shape[:2]
    r = float(style.radius)
    aa_pad = 0.5
    pad = int(math.ceil(r + aa_pad)) + 1

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = max(0, int(math.floor(min(xs))) - pad)
    y0 = max(0, int(math.floor(min(ys))) - pad)
    x1 = min(w, int(math.ceil(max(xs))) + pad + 1)
    y1 = min(h, int(math.ceil(max(ys))) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return layer_rgba.copy(), None

    roi_h, roi_w = y1 - y0, x1 - x0
    gx = np.arange(x0, x1, dtype=np.float32)[None, :]
    gy = np.arange(y0, y1, dtype=np.float32)[:, None]
    min_d2 = np.full((roi_h, roi_w), np.inf, dtype=np.float32)

    segments = [(pts[0], pts[0])] if len(pts) == 1 else list(zip(pts[:-1], pts[1:]))
    for (ax, ay), (bx, by) in segments:
        sx0 = max(x0, int(math.floor(min(ax, bx))) - pad)
        sy0 = max(y0, int(math.floor(min(ay, by))) - pad)
        sx1 = min(x1, int(math.ceil(max(ax, bx))) + pad + 1)
        sy1 = min(y1, int(math.ceil(max(ay, by))) + pad + 1)
        if sx1 <= sx0 or sy1 <= sy0:
            continue
        rx0, ry0, rx1, ry1 = sx0 - x0, sy0 - y0, sx1 - x0, sy1 - y0
        px = gx[:, rx0:rx1]
        py = gy[ry0:ry1, :]
        dx, dy = float(bx - ax), float(by - ay)
        seg_len2 = dx * dx + dy * dy
        if seg_len2 <= 1e-12:
            d2 = (px - np.float32(ax)) ** 2 + (py - np.float32(ay)) ** 2
        else:
            t = np.clip(
                ((px - np.float32(ax)) * np.float32(dx) + (py - np.float32(ay)) * np.float32(dy))
                / np.float32(seg_len2),
                np.float32(0.0),
                np.float32(1.0),
            )
            proj_x = np.float32(ax) + t * np.float32(dx)
            proj_y = np.float32(ay) + t * np.float32(dy)
            d2 = (px - proj_x) ** 2 + (py - proj_y) ** 2
        min_d2[ry0:ry1, rx0:rx1] = np.minimum(min_d2[ry0:ry1, rx0:rx1], d2)

    d = np.sqrt(min_d2)
    outer = r + aa_pad
    inside = d < outer
    if not np.any(inside):
        return layer_rgba.copy(), None

    inner = float(style.hardness) * r
    weight = np.zeros_like(d, dtype=np.float32)
    weight[d <= inner] = 1.0
    if outer > inner:
        falloff = (d > inner) & inside
        if np.any(falloff):
            weight[falloff] = 0.5 * (
                1.0 + np.cos(np.pi * (d[falloff] - inner) / (outer - inner))
            )

    eff = np.clip(weight * float(style.opacity), 0.0, 1.0)
    cur_roi = layer_rgba[y0:y1, x0:x1]
    if eraser:
        new_roi = cur_roi.copy()
        new_roi[:, :, 3] = np.clip(
            np.rint(cur_roi[:, :, 3].astype(np.float32) * (1.0 - eff)), 0.0, 255.0
        ).astype(np.uint8)
        new_roi[new_roi[:, :, 3] == 0, :3] = 0
    else:
        new_roi = _blend_source_over_roi(cur_roi, style.color, eff)

    dirty = _compute_dirty_rect(cur_roi, new_roi)
    if dirty is None:
        return (layer_rgba if in_place else layer_rgba.copy()), None

    out = layer_rgba if in_place else layer_rgba.copy()
    out[y0:y1, x0:x1] = new_roi
    return out, CropRect(
        x=x0 + dirty.x, y=y0 + dirty.y, width=dirty.width, height=dirty.height
    )


def apply_draw_shape(
    layer_rgba: np.ndarray,
    start_pt: tuple[float, float],
    end_pt: tuple[float, float],
    tool: DrawingTool,
    style: DrawingStyle,
) -> tuple[np.ndarray, CropRect | None]:
    """Render a geometric shape (`LINE`, `RECTANGLE`, `ELLIPSE`) onto `layer_rgba`."""
    _validate_rgba_layer(layer_rgba)
    if tool not in (DrawingTool.LINE, DrawingTool.RECTANGLE, DrawingTool.ELLIPSE):
        raise ValueError(f"Unsupported shape tool: {tool!r}")

    h, w = layer_rgba.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    thickness = -1 if (style.filled and tool != DrawingTool.LINE) else max(
        1, int(round(style.radius * 2.0))
    )
    p0 = (int(round(start_pt[0])), int(round(start_pt[1])))
    p1 = (int(round(end_pt[0])), int(round(end_pt[1])))

    if tool == DrawingTool.LINE:
        cv2.line(mask, p0, p1, 255, thickness=thickness, lineType=cv2.LINE_AA)
    elif tool == DrawingTool.RECTANGLE:
        cv2.rectangle(mask, p0, p1, 255, thickness=thickness, lineType=cv2.LINE_AA)
    else:
        cx = int(round((p0[0] + p1[0]) * 0.5))
        cy = int(round((p0[1] + p1[1]) * 0.5))
        rx = max(1, abs(p1[0] - p0[0]) // 2)
        ry = max(1, abs(p1[1] - p0[1]) // 2)
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0.0, 0.0, 360.0, 255, thickness=thickness, lineType=cv2.LINE_AA)

    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return layer_rgba.copy(), None

    x0, y0 = int(xs.min()), int(ys.min())
    x1, y1 = int(xs.max()) + 1, int(ys.max()) + 1
    alpha_map = (mask[y0:y1, x0:x1].astype(np.float32) / 255.0) * float(style.opacity)
    cur_roi = layer_rgba[y0:y1, x0:x1]
    new_roi = _blend_source_over_roi(cur_roi, style.color, alpha_map)

    dirty = _compute_dirty_rect(cur_roi, new_roi)
    if dirty is None:
        return layer_rgba.copy(), None
    out = layer_rgba.copy()
    out[y0:y1, x0:x1] = new_roi
    return out, CropRect(
        x=x0 + dirty.x, y=y0 + dirty.y, width=dirty.width, height=dirty.height
    )


def apply_paint_bucket(
    layer_rgba: np.ndarray,
    seed_x: int,
    seed_y: int,
    style: DrawingStyle,
    *,
    reference_rgba: np.ndarray | None = None,
) -> tuple[np.ndarray, CropRect | None]:
    """Flood-fill a 4-connected region on `layer_rgba` (bounded by `reference_rgba` if supplied)."""
    _validate_rgba_layer(layer_rgba)
    h, w = layer_rgba.shape[:2]
    sx, sy = int(seed_x), int(seed_y)
    if sx < 0 or sx >= w or sy < 0 or sy >= h:
        raise ValueError(f"Seed ({sx}, {sy}) is outside bounds ({w}x{h}).")

    ref = reference_rgba if reference_rgba is not None else layer_rgba
    _validate_rgba_layer(ref)
    if ref.shape != layer_rgba.shape:
        raise ValueError("reference_rgba shape must match layer_rgba shape.")

    seed_px = ref[sy, sx].astype(np.float32)
    diff = np.sqrt(np.sum((ref.astype(np.float32) - seed_px) ** 2, axis=2))
    tol = float(style.tolerance) * 2.0
    candidate = diff <= tol
    candidate[sy, sx] = True

    _, labels = cv2.connectedComponents(candidate.astype(np.uint8), connectivity=4)
    seed_lbl = int(labels[sy, sx])
    region = labels == seed_lbl
    ys, xs = np.where(region)
    if ys.size == 0:
        return layer_rgba.copy(), None

    x0, y0 = int(xs.min()), int(ys.min())
    x1, y1 = int(xs.max()) + 1, int(ys.max()) + 1
    alpha_map = np.where(region[y0:y1, x0:x1], float(style.opacity), 0.0).astype(np.float32)
    cur_roi = layer_rgba[y0:y1, x0:x1]
    new_roi = _blend_source_over_roi(cur_roi, style.color, alpha_map)

    dirty = _compute_dirty_rect(cur_roi, new_roi)
    if dirty is None:
        return layer_rgba.copy(), None
    out = layer_rgba.copy()
    out[y0:y1, x0:x1] = new_roi
    return out, CropRect(
        x=x0 + dirty.x, y=y0 + dirty.y, width=dirty.width, height=dirty.height
    )


def _load_truetype_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/msjh.ttc"),
        Path("C:/Windows/Fonts/msjhbd.ttc"),
        Path("C:/Windows/Fonts/mingliu.ttc"),
        Path("C:/Windows/Fonts/arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=int(font_size))
            except OSError:
                continue
    return ImageFont.load_default()


def apply_draw_text(
    layer_rgba: np.ndarray,
    x: int,
    y: int,
    text: str,
    style: DrawingStyle,
) -> tuple[np.ndarray, CropRect | None]:
    """Render text onto `layer_rgba` at `(x, y)` without altering underlying document pixels."""
    _validate_rgba_layer(layer_rgba)
    cleaned = text.strip("\r")
    if not cleaned:
        return layer_rgba.copy(), None

    h, w = layer_rgba.shape[:2]
    font = _load_truetype_font(style.font_size)
    mask_img = Image.new("L", (w, h), 0)
    drawer = ImageDraw.Draw(mask_img)
    drawer.text((int(x), int(y)), cleaned, fill=255, font=font)
    mask = np.asarray(mask_img, dtype=np.uint8)

    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return layer_rgba.copy(), None

    x0, y0 = int(xs.min()), int(ys.min())
    x1, y1 = int(xs.max()) + 1, int(ys.max()) + 1
    alpha_map = (mask[y0:y1, x0:x1].astype(np.float32) / 255.0) * float(style.opacity)
    cur_roi = layer_rgba[y0:y1, x0:x1]
    new_roi = _blend_source_over_roi(cur_roi, style.color, alpha_map)

    dirty = _compute_dirty_rect(cur_roi, new_roi)
    if dirty is None:
        return layer_rgba.copy(), None
    out = layer_rgba.copy()
    out[y0:y1, x0:x1] = new_roi
    return out, CropRect(
        x=x0 + dirty.x, y=y0 + dirty.y, width=dirty.width, height=dirty.height
    )
