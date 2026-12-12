"""Pure CPU alpha brush engine for localized restore and erase strokes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable

import cv2
import numpy as np

from bgtool.core.analysis import compute_delta_e76, rgb_to_cie_lab
from bgtool.core.contracts import CropRect


class BrushMode(str, Enum):
    """Alpha brush operation mode."""

    RESTORE = "restore"
    ERASE = "erase"


def _to_finite_float(value: Any, field_name: str) -> float:
    """Convert non-bool numeric value to a finite float or raise ValueError."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite number, got bool {value!r}.")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be numeric, got {value!r}.") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{field_name} must be finite, got {value!r}.")
    return fval


def _coerce_points(points: Iterable[Any]) -> tuple[tuple[float, float], ...]:
    """Validate and normalize an iterable of (x, y) coordinates into finite float pairs."""
    if isinstance(points, (str, bytes)):
        raise ValueError("BrushStroke.points must be a sequence of (x, y) coordinates.")
    coerced: list[tuple[float, float]] = []
    for pt in points:
        if isinstance(pt, (str, bytes)):
            raise ValueError(f"Invalid brush point: {pt!r}")
        try:
            items = list(pt)
        except TypeError as exc:
            raise ValueError(f"Brush point must be an (x, y) pair, got {pt!r}.") from exc
        if len(items) != 2:
            raise ValueError(f"Brush point must have length 2, got {pt!r}.")
        coerced.append(
            (
                _to_finite_float(items[0], "point.x"),
                _to_finite_float(items[1], "point.y"),
            )
        )
    if not coerced:
        raise ValueError("BrushStroke.points must contain at least 1 coordinate.")
    return tuple(coerced)


@dataclass(frozen=True)
class BrushStroke:
    """Immutable specification of a localized alpha brush polyline stroke."""

    mode: BrushMode
    points: tuple[tuple[float, float], ...]
    radius: float
    hardness: float = 0.75
    strength: float = 1.0

    def __post_init__(self) -> None:
        try:
            mode_val = (
                self.mode if isinstance(self.mode, BrushMode) else BrushMode(self.mode)
            )
        except ValueError as exc:
            raise ValueError(f"Invalid BrushMode: {self.mode!r}") from exc
        object.__setattr__(self, "mode", mode_val)

        pts = _coerce_points(self.points)
        object.__setattr__(self, "points", pts)

        r = _to_finite_float(self.radius, "radius")
        if r < 0.5:
            raise ValueError(f"BrushStroke.radius must be >= 0.5, got {r}.")
        object.__setattr__(self, "radius", r)

        h = _to_finite_float(self.hardness, "hardness")
        if not (0.0 <= h <= 1.0):
            raise ValueError(f"BrushStroke.hardness must be in [0.0, 1.0], got {h}.")
        object.__setattr__(self, "hardness", h)

        s = _to_finite_float(self.strength, "strength")
        if not (0.0 < s <= 1.0):
            raise ValueError(f"BrushStroke.strength must be in (0.0, 1.0], got {s}.")
        object.__setattr__(self, "strength", s)


def apply_brush_stroke(
    alpha: np.ndarray,
    original_alpha: np.ndarray,
    stroke: BrushStroke,
    *,
    in_place: bool = False,
) -> tuple[np.ndarray, CropRect | None]:
    """Apply `stroke` to a copy of `alpha`, clamped by `original_alpha`, returning `(out, dirty_rect)`."""
    if not isinstance(alpha, np.ndarray) or alpha.ndim != 2 or alpha.dtype != np.uint8:
        raise ValueError("alpha must be a 2D uint8 numpy ndarray.")
    if (
        not isinstance(original_alpha, np.ndarray)
        or original_alpha.dtype != np.uint8
        or original_alpha.shape != alpha.shape
    ):
        raise ValueError(
            f"original_alpha must be a uint8 numpy ndarray of shape {alpha.shape}."
        )

    h, w = alpha.shape
    if h == 0 or w == 0:
        return alpha.copy(), None

    xs = [p[0] for p in stroke.points]
    ys = [p[1] for p in stroke.points]
    pad = math.ceil(stroke.radius) + 1

    x0 = max(0, int(math.floor(min(xs))) - pad)
    y0 = max(0, int(math.floor(min(ys))) - pad)
    x1 = min(w, int(math.ceil(max(xs))) + pad + 1)
    y1 = min(h, int(math.ceil(max(ys))) + pad + 1)

    if x1 <= x0 or y1 <= y0:
        return alpha.copy(), None

    roi_h = y1 - y0
    roi_w = x1 - x0
    gx = np.arange(x0, x1, dtype=np.float32)[None, :]
    gy = np.arange(y0, y1, dtype=np.float32)[:, None]

    min_d2 = np.full((roi_h, roi_w), np.inf, dtype=np.float32)
    pts = stroke.points
    segments = (
        [(pts[0], pts[0])]
        if len(pts) == 1
        else [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    )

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

        dx = float(bx - ax)
        dy = float(by - ay)
        seg_len2 = dx * dx + dy * dy
        if seg_len2 <= 1e-12:
            d2 = (px - np.float32(ax)) ** 2 + (py - np.float32(ay)) ** 2
        else:
            t = (
                (px - np.float32(ax)) * np.float32(dx)
                + (py - np.float32(ay)) * np.float32(dy)
            ) / np.float32(seg_len2)
            t = np.clip(t, np.float32(0.0), np.float32(1.0))
            proj_x = np.float32(ax) + t * np.float32(dx)
            proj_y = np.float32(ay) + t * np.float32(dy)
            d2 = (px - proj_x) ** 2 + (py - proj_y) ** 2

        min_d2[ry0:ry1, rx0:rx1] = np.minimum(min_d2[ry0:ry1, rx0:rx1], d2)

    d = np.sqrt(min_d2)
    r = float(stroke.radius)
    inside = d < r
    if not np.any(inside):
        return alpha.copy(), None

    inner = float(stroke.hardness) * r
    weight = np.zeros_like(d, dtype=np.float32)
    weight[d <= inner] = 1.0
    if r > inner:
        falloff = (d > inner) & inside
        if np.any(falloff):
            weight[falloff] = 0.5 * (
                1.0 + np.cos(np.pi * (d[falloff] - inner) / (r - inner))
            )

    eff = np.clip(weight * float(stroke.strength), 0.0, 1.0)
    cur_roi = alpha[y0:y1, x0:x1]
    orig_roi = original_alpha[y0:y1, x0:x1]
    cur_f = cur_roi.astype(np.float32)
    orig_f = orig_roi.astype(np.float32)

    if stroke.mode == BrushMode.RESTORE:
        updated_f = cur_f + eff * np.maximum(0.0, orig_f - cur_f)
    else:
        updated_f = cur_f * (1.0 - eff)

    new_roi = np.clip(np.rint(updated_f), 0.0, 255.0).astype(np.uint8)
    new_roi = np.minimum(new_roi, orig_roi).astype(np.uint8, copy=False)
    new_roi = np.where(inside, new_roi, cur_roi)

    diff_y, diff_x = np.where(new_roi != cur_roi)
    if diff_y.size == 0:
        return (alpha if in_place else alpha.copy()), None

    dirty_rect = CropRect(
        x=x0 + int(diff_x.min()),
        y=y0 + int(diff_y.min()),
        width=int(diff_x.max() - diff_x.min() + 1),
        height=int(diff_y.max() - diff_y.min() + 1),
    )
    out = alpha if in_place else alpha.copy()
    out[y0:y1, x0:x1] = new_roi
    return out, dirty_rect


def apply_brush_dab(
    alpha: np.ndarray,
    original_alpha: np.ndarray,
    x: float,
    y: float,
    mode: BrushMode,
    radius: float,
    hardness: float = 0.75,
    strength: float = 1.0,
) -> tuple[np.ndarray, CropRect | None]:
    """Apply a single circular brush dab at `(x, y)`."""
    stroke = BrushStroke(
        mode=mode,
        points=((x, y),),
        radius=radius,
        hardness=hardness,
        strength=strength,
    )
    return apply_brush_stroke(alpha, original_alpha, stroke)


def apply_magic_erase(
    rgba: np.ndarray,
    alpha: np.ndarray,
    seed_x: int,
    seed_y: int,
    *,
    tolerance_de: float = 12.0,
    feather_px: float = 1.0,
) -> tuple[np.ndarray, CropRect | None]:
    """Erase a single 4-connected, color-similar opaque region starting at `(seed_x, seed_y)`.

    Uses CIE L*a*b* ΔE76 distance from the seed pixel and restricts expansion strictly to
    currently visible (`alpha > 0`) pixels so enclosed holes (e.g. between hair and shoulders)
    are removed without affecting white clothing or eye whites across dark/colored boundaries.
    """
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError(f"Expected uint8 (H, W, 4) rgba, got {rgba.shape} {rgba.dtype}.")
    if alpha.shape != rgba.shape[:2] or alpha.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 {rgba.shape[:2]} alpha, got {alpha.shape} {alpha.dtype}."
        )

    h, w = alpha.shape
    sx = int(seed_x)
    sy = int(seed_y)
    if sx < 0 or sx >= w or sy < 0 or sy >= h:
        raise ValueError(f"Seed ({sx}, {sy}) is outside image bounds ({w}x{h}).")

    if alpha[sy, sx] == 0:
        return alpha.copy(), None

    tol = float(max(0.5, _to_finite_float(tolerance_de, "tolerance_de")))
    lab = rgb_to_cie_lab(rgba[:, :, :3])
    seed_lab = lab[sy, sx].astype(np.float32)
    delta_e = compute_delta_e76(lab, seed_lab)

    candidate = (alpha > 0) & (delta_e <= tol)
    if not candidate[sy, sx]:
        candidate[sy, sx] = True

    _, labels = cv2.connectedComponents(candidate.astype(np.uint8), connectivity=4)
    seed_label = int(labels[sy, sx])
    if seed_label <= 0:
        return alpha.copy(), None

    region = labels == seed_label
    out = alpha.copy()
    out[region] = 0

    if feather_px > 0.0:
        # Soften immediate 1-px outer neighbors that are still close in color to avoid harsh stair-stepping.
        kernel = np.ones((3, 3), dtype=np.uint8)
        dilated = cv2.dilate(region.astype(np.uint8), kernel, iterations=1) > 0
        rim = dilated & (~region) & (out > 0) & (delta_e <= tol + 4.0)
        if np.any(rim):
            ramp = np.clip((delta_e[rim] - tol) / 4.0, 0.0, 1.0)
            out[rim] = np.clip(
                np.rint(out[rim].astype(np.float32) * ramp), 0.0, 255.0
            ).astype(np.uint8)

    diff_y, diff_x = np.where(out != alpha)
    if diff_y.size == 0:
        return alpha.copy(), None

    dirty_rect = CropRect(
        x=int(diff_x.min()),
        y=int(diff_y.min()),
        width=int(diff_x.max() - diff_x.min() + 1),
        height=int(diff_y.max() - diff_y.min() + 1),
    )
    return out, dirty_rect
