"""Qt-free non-destructive drawing overlay layer service with Patch Undo/Redo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from bgtool.core.contracts import BgToolError, CropRect, ImageDocument
from bgtool.core.drawing import (
    DrawingStyle,
    DrawingTool,
    apply_draw_shape,
    apply_draw_stroke,
    apply_draw_text,
    apply_paint_bucket,
)


@dataclass(frozen=True)
class DrawingCommand:
    """Reversible minimal bounding-box RGBA patch command for the drawing overlay."""

    dirty_rect: CropRect
    before_patch: np.ndarray
    after_patch: np.ndarray
    label: str = ""


class DrawingLayerService:
    """Manages an independent RGBA drawing layer with bounded Patch Undo/Redo history."""

    def __init__(self, max_history: int = 50) -> None:
        self._max_history = max(1, int(max_history))
        self._document_id: str | None = None
        self._width: int = 0
        self._height: int = 0
        self._layer_rgba: np.ndarray | None = None
        self._undo_stack: list[DrawingCommand] = []
        self._redo_stack: list[DrawingCommand] = []

    def reset_for_document(self, document: ImageDocument) -> None:
        """Allocate a blank transparent RGBA drawing layer matching `document` dimensions."""
        self._document_id = document.document_id
        self._width = document.width
        self._height = document.height
        self._layer_rgba = np.zeros((document.height, document.width, 4), dtype=np.uint8)
        self._undo_stack.clear()
        self._redo_stack.clear()

    def _require_layer(self) -> np.ndarray:
        if self._layer_rgba is None:
            raise BgToolError(
                "No active document loaded in DrawingLayerService.",
                error_code="NO_ACTIVE_DOCUMENT",
            )
        return self._layer_rgba

    @property
    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    @property
    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    @property
    def has_strokes(self) -> bool:
        if self._layer_rgba is None:
            return False
        return bool(np.any(self._layer_rgba[:, :, 3] > 0))

    def get_layer_rgba(self) -> np.ndarray:
        """Return a writable copy of the current drawing layer RGBA."""
        return self._require_layer().copy()

    def _commit_new_layer(
        self, new_layer: np.ndarray, dirty_rect: CropRect | None, label: str
    ) -> DrawingCommand | None:
        cur = self._require_layer()
        if dirty_rect is None:
            return None
        x0, y0, x1, y1 = dirty_rect.as_box()
        cmd = DrawingCommand(
            dirty_rect=dirty_rect,
            before_patch=cur[y0:y1, x0:x1].copy(),
            after_patch=new_layer[y0:y1, x0:x1].copy(),
            label=label,
        )
        self._layer_rgba = new_layer
        self._undo_stack.append(cmd)
        if len(self._undo_stack) > self._max_history:
            del self._undo_stack[: len(self._undo_stack) - self._max_history]
        self._redo_stack.clear()
        return cmd

    def apply_stroke(
        self,
        points: Iterable[tuple[float, float]],
        style: DrawingStyle,
        *,
        eraser: bool = False,
    ) -> DrawingCommand | None:
        cur = self._require_layer()
        new_layer, dirty = apply_draw_stroke(cur, points, style, eraser=eraser)
        return self._commit_new_layer(
            new_layer, dirty, "Drawing Eraser" if eraser else "Drawing Pen"
        )

    def commit_layer_rgba(
        self,
        new_layer: np.ndarray,
        dirty_rect: CropRect | None,
        label: str,
    ) -> DrawingCommand | None:
        """Commit a pre-rendered live drawing buffer using its accumulated `dirty_rect`."""
        cur = self._require_layer()
        if dirty_rect is None:
            return None
        if new_layer.shape != cur.shape or new_layer.dtype != np.uint8:
            raise ValueError(
                f"Expected uint8 {cur.shape} layer, got {new_layer.shape} {new_layer.dtype}."
            )
        return self._commit_new_layer(new_layer, dirty_rect, label)

    def apply_shape(
        self,
        start_pt: tuple[float, float],
        end_pt: tuple[float, float],
        tool: DrawingTool,
        style: DrawingStyle,
    ) -> DrawingCommand | None:
        cur = self._require_layer()
        new_layer, dirty = apply_draw_shape(cur, start_pt, end_pt, tool, style)
        return self._commit_new_layer(new_layer, dirty, f"Shape {tool.value}")

    def apply_bucket(
        self,
        seed_x: int,
        seed_y: int,
        style: DrawingStyle,
        *,
        reference_rgba: np.ndarray | None = None,
    ) -> DrawingCommand | None:
        cur = self._require_layer()
        new_layer, dirty = apply_paint_bucket(
            cur, seed_x, seed_y, style, reference_rgba=reference_rgba
        )
        return self._commit_new_layer(new_layer, dirty, "Paint Bucket")

    def apply_text(
        self,
        x: int,
        y: int,
        text: str,
        style: DrawingStyle,
    ) -> DrawingCommand | None:
        cur = self._require_layer()
        new_layer, dirty = apply_draw_text(cur, x, y, text, style)
        return self._commit_new_layer(new_layer, dirty, "Drawing Text")

    def clear(self) -> DrawingCommand | None:
        cur = self._require_layer()
        if not np.any(cur[:, :, 3] > 0):
            return None
        ys, xs = np.where(cur[:, :, 3] > 0)
        dirty = CropRect(
            x=int(xs.min()),
            y=int(ys.min()),
            width=int(xs.max() - xs.min() + 1),
            height=int(ys.max() - ys.min() + 1),
        )
        blank = np.zeros_like(cur)
        return self._commit_new_layer(blank, dirty, "Clear Drawing Layer")

    def undo(self) -> DrawingCommand | None:
        if not self._undo_stack:
            return None
        layer = self._require_layer()
        cmd = self._undo_stack.pop()
        x0, y0, x1, y1 = cmd.dirty_rect.as_box()
        layer[y0:y1, x0:x1] = cmd.before_patch
        self._redo_stack.append(cmd)
        return cmd

    def redo(self) -> DrawingCommand | None:
        if not self._redo_stack:
            return None
        layer = self._require_layer()
        cmd = self._redo_stack.pop()
        x0, y0, x1, y1 = cmd.dirty_rect.as_box()
        layer[y0:y1, x0:x1] = cmd.after_patch
        self._undo_stack.append(cmd)
        return cmd
