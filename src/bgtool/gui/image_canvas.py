"""Interactive image preview canvas and pure-math coordinate mapper."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from enum import Enum

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from bgtool.core.contracts import (
    CropRect,
    EdgeDecontaminationMode,
    ImageDocument,
    Mask,
    ObjectInstance,
)


class PreviewBackground(str, Enum):
    """Supported non-destructive preview backgrounds for transparent images."""

    CHECKERBOARD = "checkerboard"
    BLACK = "black"
    WHITE = "white"
    CUSTOM = "custom"


@dataclass
class CoordinateMapper:
    """Pure-math coordinate mapper between logical widget space and source pixels.

    This class never inspects or depends on any display QImage/QPixmap buffer.
    All widget inputs and returned rectangles use Qt logical widget coordinates.
    """

    image_width: int = 0
    image_height: int = 0
    viewport_width: float = 1.0
    viewport_height: float = 1.0
    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0
    device_pixel_ratio: float = 1.0

    def has_image(self) -> bool:
        """Return True if both image and viewport have positive dimensions."""
        return (
            self.image_width > 0
            and self.image_height > 0
            and self.viewport_width > 0.0
            and self.viewport_height > 0.0
        )

    def base_scale(self) -> float:
        """Return the fit-to-viewport base scale factor in logical pixels."""
        if not self.has_image():
            return 1.0
        return min(
            self.viewport_width / float(self.image_width),
            self.viewport_height / float(self.image_height),
        )

    def effective_scale(self) -> float:
        """Return total image-to-logical-widget scale factor."""
        safe_zoom = max(1e-6, float(self.zoom))
        return max(1e-9, self.base_scale() * safe_zoom)

    def zoom_for_actual_pixels(self) -> float:
        """Return the relative zoom value that yields 1:1 image-to-logical-pixel scale."""
        base = self.base_scale()
        if base <= 0.0:
            return 1.0
        return 1.0 / base

    def image_rect(self) -> tuple[float, float, float, float]:
        """Return (left, top, width, height) of the rendered image in logical widget coords."""
        if not self.has_image():
            return (0.0, 0.0, 0.0, 0.0)
        scale = self.effective_scale()
        w = float(self.image_width) * scale
        h = float(self.image_height) * scale
        left = (float(self.viewport_width) - w) / 2.0 + float(self.pan_x)
        top = (float(self.viewport_height) - h) / 2.0 + float(self.pan_y)
        return (left, top, w, h)

    def widget_to_image_float(self, wx: float, wy: float) -> tuple[float, float]:
        """Map logical widget coordinates (wx, wy) to unbounded source image float coords."""
        left, top, w, h = self.image_rect()
        if w <= 0.0 or h <= 0.0:
            return (0.0, 0.0)
        scale = self.effective_scale()
        return ((float(wx) - left) / scale, (float(wy) - top) / scale)

    def widget_to_pixel_clamped(self, wx: float, wy: float) -> tuple[int, int] | None:
        """Map logical widget coords to integer pixel [0, W-1] x [0, H-1], or None if outside."""
        if not self.has_image():
            return None
        left, top, w, h = self.image_rect()
        if w <= 0.0 or h <= 0.0:
            return None
        if wx < left or wx > left + w or wy < top or wy > top + h:
            return None

        ix, iy = self.widget_to_image_float(wx, wy)
        px = min(self.image_width - 1, max(0, math.floor(ix)))
        py = min(self.image_height - 1, max(0, math.floor(iy)))
        return (px, py)

    def drag_to_crop_rect(
        self, x1: float, y1: float, x2: float, y2: float
    ) -> CropRect | None:
        """Convert a widget-space drag rectangle into a clamped integer CropRect.

        Supports reverse dragging (x2 < x1 or y2 < y1), clamps to [0, W] x [0, H],
        uses floor on top-left and ceil on bottom-right, and guarantees width >= 1,
        height >= 1. Returns None if the drag does not intersect the image.
        """
        if not self.has_image():
            return None

        wx_min, wx_max = (x1, x2) if x1 <= x2 else (x2, x1)
        wy_min, wy_max = (y1, y2) if y1 <= y2 else (y2, y1)

        ix1, iy1 = self.widget_to_image_float(wx_min, wy_min)
        ix2, iy2 = self.widget_to_image_float(wx_max, wy_max)

        w_f = float(self.image_width)
        h_f = float(self.image_height)

        # Reject drags completely outside the image (allow single-point click on [0, W] x [0, H]).
        is_point = ix1 == ix2 and iy1 == iy2
        if is_point:
            if ix1 < 0.0 or ix1 > w_f or iy1 < 0.0 or iy1 > h_f:
                return None
        else:
            if ix2 <= 0.0 or ix1 >= w_f or iy2 <= 0.0 or iy1 >= h_f:
                return None

        cx1 = max(0.0, min(w_f, ix1))
        cy1 = max(0.0, min(h_f, iy1))
        cx2 = max(0.0, min(w_f, ix2))
        cy2 = max(0.0, min(h_f, iy2))

        left = math.floor(cx1)
        top = math.floor(cy1)
        right = math.ceil(cx2)
        bottom = math.ceil(cy2)

        if right <= left:
            if left < self.image_width:
                right = left + 1
            else:
                left = self.image_width - 1
                right = self.image_width

        if bottom <= top:
            if top < self.image_height:
                bottom = top + 1
            else:
                top = self.image_height - 1
                bottom = self.image_height

        return CropRect(x=left, y=top, width=right - left, height=bottom - top)

    def image_to_widget_float(self, ix: float, iy: float) -> tuple[float, float]:
        """Convert continuous source-image coords (ix, iy) to logical widget coords."""
        if not self.has_image():
            return (0.0, 0.0)
        left, top, _, _ = self.image_rect()
        scale = self.effective_scale()
        return (left + float(ix) * scale, top + float(iy) * scale)

    def crop_rect_to_widget_rect(
        self, rect: CropRect
    ) -> tuple[float, float, float, float]:
        """Convert an image-pixel CropRect to (wx, wy, ww, wh) in logical widget coords."""
        if not self.has_image():
            return (0.0, 0.0, 0.0, 0.0)
        left, top, _, _ = self.image_rect()
        scale = self.effective_scale()
        return (
            left + float(rect.x) * scale,
            top + float(rect.y) * scale,
            float(rect.width) * scale,
            float(rect.height) * scale,
        )


def _create_checkerboard_tile(tile_size: int = 12) -> QPixmap:
    """Create a seamless 2x2 checkerboard tile QPixmap."""
    pixmap = QPixmap(tile_size * 2, tile_size * 2)
    light = QColor(242, 242, 242)
    dark = QColor(202, 202, 202)
    pixmap.fill(light)
    painter = QPainter(pixmap)
    painter.fillRect(tile_size, 0, tile_size, tile_size, dark)
    painter.fillRect(0, tile_size, tile_size, tile_size, dark)
    painter.end()
    return pixmap


class ImageCanvas(QWidget):
    """Interactive HiDPI-aware canvas displaying an ImageDocument with zoom, pan, and crop."""

    pixel_hovered = Signal(int, int, int, int, int, int)
    hover_left = Signal()
    crop_rect_changed = Signal(object)
    zoom_changed = Signal(float)
    viewport_changed = Signal()
    prompt_point_clicked = Signal(int, int, int)
    prompt_box_drawn = Signal(object)
    brush_stroke_started = Signal(float, float, str)
    brush_stroke_moved = Signal(float, float, float, float, str)
    brush_stroke_finished = Signal(object, str)
    brush_stroke_cancelled = Signal(str)
    magic_erase_clicked = Signal(int, int)
    draw_bucket_clicked = Signal(int, int)
    draw_text_clicked = Signal(int, int)
    draw_shape_finished = Signal(float, float, float, float, str)

    _MIN_ZOOM = 0.05
    _MAX_ZOOM = 40.0
    _VALID_INTERACTION_MODES = (
        "crop",
        "prompt_pos",
        "prompt_neg",
        "prompt_box",
        "brush_restore",
        "brush_erase",
        "magic_erase",
        "draw_pen",
        "draw_eraser",
        "draw_bucket",
        "draw_line",
        "draw_rectangle",
        "draw_ellipse",
        "draw_text",
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(200, 200)

        self._document: ImageDocument | None = None
        self._display_image: QImage | None = None
        self._result_mask: Mask | None = None
        self._overlay_image: QImage | None = None
        self._mapper = CoordinateMapper(
            viewport_width=float(self.width()),
            viewport_height=float(self.height()),
            device_pixel_ratio=float(self.devicePixelRatioF()),
        )

        self._preview_bg = PreviewBackground.CHECKERBOARD
        self._custom_bg_color = QColor(0, 177, 64)
        self._checker_tile = _create_checkerboard_tile()

        self._crop_rect: CropRect | None = None
        self._crop_mode_enabled = False
        self._interaction_mode = "crop"

        self._prompt_points: tuple[tuple[int, int, int], ...] = ()
        self._prompt_box: CropRect | None = None
        self._highlight_instances: tuple[ObjectInstance, ...] = ()
        self._active_instance_id: str | None = None

        self._brush_preview_radius: float = 24.0
        self._hover_widget_pos: QPointF | None = None
        self._last_cursor_rect: QRect = QRect()
        self._last_hover_emit_ts: float = 0.0
        self._is_brushing: bool = False
        self._brush_points: list[tuple[float, float]] = []
        self._brush_last_img_pos: tuple[float, float] | None = None

        self._edge_decontamination = EdgeDecontaminationMode.OFF
        self._edge_choke_px: float = 0.0
        self._alpha_cutoff: int = 0
        self._defringe_strength: float = 1.0
        self._refined_rgba: np.ndarray | None = None

        self._drawing_overlay_rgba: np.ndarray | None = None
        self._drawing_overlay_visible: bool = True
        self._drawing_qimage: QImage | None = None
        self._drawing_has_content: bool = False
        self._is_dragging_shape: bool = False
        self._shape_start_img_pos: tuple[float, float] | None = None
        self._shape_end_img_pos: tuple[float, float] | None = None

        self._space_pressed = False
        self._is_panning = False
        self._pan_last_pos = QPointF()

        self._is_dragging_crop = False
        self._is_dragging_prompt_box = False
        self._drag_start_pos = QPointF()
        self._drag_current_pos = QPointF()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def mapper(self) -> CoordinateMapper:
        """Expose the underlying CoordinateMapper (read/inspect in tests)."""
        self._sync_mapper_viewport()
        return self._mapper

    def document(self) -> ImageDocument | None:
        """Return the active ImageDocument, if any."""
        return self._document

    def set_document(self, document: ImageDocument | None) -> None:
        """Load an ImageDocument into the display-only QImage buffer and reset view."""
        self._document = document
        self._result_mask = None
        self._refined_rgba = None
        self._overlay_image = None
        self._drawing_overlay_rgba = None
        self._drawing_qimage = None
        self._drawing_has_content = False
        self._crop_rect = None
        self._prompt_points = ()
        self._prompt_box = None
        self._highlight_instances = ()
        self._active_instance_id = None
        self._is_dragging_crop = False
        self._is_dragging_prompt_box = False
        self._is_dragging_shape = False
        self._is_brushing = False
        self._brush_points.clear()
        self._brush_last_img_pos = None
        self._hover_widget_pos = None
        self._last_cursor_rect = QRect()
        self._is_panning = False

        if document is None:
            self._display_image = None
            self._mapper.image_width = 0
            self._mapper.image_height = 0
        else:
            self._mapper.image_width = document.width
            self._mapper.image_height = document.height
            self._rebuild_display_image()

        self._sync_mapper_viewport()
        self.zoom_to_fit()

    def set_result_mask(self, mask: Mask | None) -> None:
        """Apply a display-only segmentation alpha mask without touching source pixels.

        NEVER used as an export source.
        """
        if mask is not None and self._document is not None:
            if (mask.height, mask.width) != (self._document.height, self._document.width):
                raise ValueError(
                    f"Mask shape ({mask.height}, {mask.width}) does not match "
                    f"document shape ({self._document.height}, {self._document.width})."
                )
        self._result_mask = mask
        self._rebuild_display_image()
        self.update()

    def set_overlay_mask(
        self,
        overlay: np.ndarray | None,
        color: tuple[int, int, int, int] = (230, 50, 180, 120),
    ) -> None:
        """Render a semi-transparent colored overlay where overlay > 0."""
        if overlay is None or self._document is None:
            self._overlay_image = None
            self.update()
            return

        arr = np.asarray(overlay)
        if arr.shape != (self._document.height, self._document.width):
            raise ValueError(
                f"Overlay shape {arr.shape} does not match "
                f"document shape ({self._document.height}, {self._document.width})."
            )

        rgba_overlay = np.zeros(
            (self._document.height, self._document.width, 4), dtype=np.uint8
        )
        rgba_overlay[arr > 0] = np.array(color, dtype=np.uint8)
        self._overlay_image = QImage(
            rgba_overlay.data,
            self._document.width,
            self._document.height,
            self._document.width * 4,
            QImage.Format.Format_RGBA8888,
        ).copy()
        self.update()

    def sync_viewport_from(self, other: ImageCanvas) -> None:
        """Mirror zoom and pan state from another ImageCanvas without re-emitting signals."""
        self._sync_mapper_viewport()
        self._mapper.zoom = other._mapper.zoom
        self._mapper.pan_x = other._mapper.pan_x
        self._mapper.pan_y = other._mapper.pan_y
        self.update()

    def set_edge_refinement_preview(
        self,
        edge_decontamination: EdgeDecontaminationMode,
        edge_choke_px: float,
        alpha_cutoff: int,
        defringe_strength: float,
    ) -> None:
        """Store current edge refinement parameters without blocking the GUI thread."""
        self._edge_decontamination = edge_decontamination
        self._edge_choke_px = float(edge_choke_px)
        self._alpha_cutoff = int(alpha_cutoff)
        self._defringe_strength = float(defringe_strength)
        if (
            edge_decontamination == EdgeDecontaminationMode.OFF
            and self._edge_choke_px <= 0.0
            and self._alpha_cutoff <= 0
            and self._refined_rgba is not None
        ):
            self._refined_rgba = None
            self._rebuild_display_image()
            self.update()

    def set_refined_preview(self, refined_rgba: np.ndarray | None) -> None:
        """Apply a precomputed refined RGBA preview buffer (computed off the GUI thread)."""
        self._refined_rgba = refined_rgba
        self._rebuild_display_image()
        self.update()

    def set_drawing_overlay(
        self,
        overlay_rgba: np.ndarray | None,
        visible: bool = True,
        has_content: bool | None = None,
    ) -> None:
        """Update the independent drawing overlay QImage without rebuilding the base cutout."""
        self._drawing_overlay_rgba = overlay_rgba
        self._drawing_overlay_visible = bool(visible)
        if overlay_rgba is None or self._document is None:
            self._drawing_qimage = None
            self._drawing_has_content = False
        else:
            non_empty = (
                bool(has_content)
                if has_content is not None
                else bool(np.any(overlay_rgba[:, :, 3] > 0))
            )
            self._drawing_has_content = non_empty
            if not non_empty:
                self._drawing_qimage = None
            else:
                contig = np.ascontiguousarray(overlay_rgba, dtype=np.uint8)
                self._drawing_qimage = QImage(
                    contig.data,
                    self._document.width,
                    self._document.height,
                    self._document.width * 4,
                    QImage.Format.Format_RGBA8888,
                ).copy()
        self.update()

    def _rebuild_display_image(self) -> None:
        """Rebuild the display-only QImage from document.rgba, raw mask, or async refined cache."""
        if self._document is None:
            self._display_image = None
            return

        # Display buffer only: NEVER runs heavy full-image filters synchronously and NEVER used for export.
        if self._result_mask is None:
            rgba = np.ascontiguousarray(self._document.rgba)
        elif (
            self._refined_rgba is not None
            and self._refined_rgba.shape == self._document.rgba.shape
        ):
            rgba = np.ascontiguousarray(self._refined_rgba)
        else:
            rgba = np.array(self._document.rgba, dtype=np.uint8, copy=True)
            rgba[:, :, 3] = np.minimum(
                self._result_mask.data, self._document.original_alpha
            )

        self._display_image = QImage(
            rgba.data,
            self._document.width,
            self._document.height,
            self._document.width * 4,
            QImage.Format.Format_RGBA8888,
        ).copy()

    @staticmethod
    def _qimage_rgba_view(qimg: QImage | None, width: int, height: int) -> np.ndarray | None:
        if qimg is None or qimg.isNull() or qimg.width() != width or qimg.height() != height:
            return None
        if qimg.format() != QImage.Format.Format_RGBA8888:
            return None
        bpl = qimg.bytesPerLine()
        expected_stride = width * 4
        if bpl < expected_stride:
            return None
        buf = np.frombuffer(qimg.bits(), dtype=np.uint8, count=height * bpl)
        return buf.reshape((height, bpl))[:, :expected_stride].reshape((height, width, 4))

    def _display_image_view(self) -> np.ndarray | None:
        if self._document is None:
            return None
        return self._qimage_rgba_view(
            self._display_image, self._document.width, self._document.height
        )

    def _image_rect_to_widget_qrect(self, rect: CropRect, pad_px: int = 3) -> QRect:
        self._sync_mapper_viewport()
        sx, sy = self._mapper.image_to_widget_float(float(rect.x), float(rect.y))
        ex, ey = self._mapper.image_to_widget_float(
            float(rect.x + rect.width), float(rect.y + rect.height)
        )
        x0 = max(0, int(math.floor(min(sx, ex))) - pad_px)
        y0 = max(0, int(math.floor(min(sy, ey))) - pad_px)
        x1 = min(self.width(), int(math.ceil(max(sx, ex))) + pad_px)
        y1 = min(self.height(), int(math.ceil(max(sy, ey))) + pad_px)
        if x1 <= x0 or y1 <= y0:
            return QRect()
        return QRect(x0, y0, x1 - x0, y1 - y0)

    def _cursor_widget_qrect(self, pos: QPointF | None) -> QRect:
        if (
            pos is None
            or self._document is None
            or self._interaction_mode
            not in ("brush_restore", "brush_erase", "draw_pen", "draw_eraser")
        ):
            return QRect()
        r = max(1.0, self._brush_preview_radius * self._mapper.effective_scale())
        pad = int(math.ceil(r)) + 6
        cx = int(round(pos.x()))
        cy = int(round(pos.y()))
        return QRect(cx - pad, cy - pad, pad * 2 + 1, pad * 2 + 1).intersected(
            self.rect()
        )

    def _update_cursor_region(self, extra_rect: QRect | None = None) -> None:
        new_cursor = self._cursor_widget_qrect(self._hover_widget_pos)
        dirty = self._last_cursor_rect.united(new_cursor)
        if extra_rect is not None and not extra_rect.isEmpty():
            dirty = dirty.united(extra_rect)
        self._last_cursor_rect = new_cursor
        if not dirty.isEmpty():
            self.update(dirty)

    def _update_image_roi(self, dirty_rect: CropRect | None) -> None:
        if dirty_rect is None:
            self._update_cursor_region()
            return
        roi_wrect = self._image_rect_to_widget_qrect(dirty_rect)
        self._update_cursor_region(roi_wrect)

    def update_live_mask_roi(self, mask: Mask, dirty_rect: CropRect | None) -> None:
        """Fast partial-ROI update during live brush drag (retains untouched refined pixels)."""
        self._result_mask = mask
        if self._document is None:
            return
        if dirty_rect is None:
            self._update_cursor_region()
            return
        view = self._display_image_view()
        if view is None:
            self._rebuild_display_image()
            self.update()
            return

        x0, y0, x1, y1 = dirty_rect.as_box()
        view[y0:y1, x0:x1, :3] = self._document.rgba[y0:y1, x0:x1, :3]
        view[y0:y1, x0:x1, 3] = np.minimum(
            mask.data[y0:y1, x0:x1], self._document.original_alpha[y0:y1, x0:x1]
        )
        self._update_image_roi(dirty_rect)

    def update_live_overlay_roi(
        self,
        mask_data: np.ndarray,
        dirty_rect: CropRect | None,
        color: tuple[int, int, int, int] = (230, 50, 180, 120),
    ) -> None:
        """Fast partial-ROI update for overlay mask view mode during brush drag."""
        if self._document is None:
            return
        view = self._qimage_rgba_view(
            self._overlay_image, self._document.width, self._document.height
        )
        if view is None:
            self.set_overlay_mask((mask_data > 0).astype(np.uint8), color=color)
            return
        if dirty_rect is None:
            self._update_cursor_region()
            return

        x0, y0, x1, y1 = dirty_rect.as_box()
        roi_mask = mask_data[y0:y1, x0:x1] > 0
        roi_view = view[y0:y1, x0:x1]
        roi_view[:] = 0
        if np.any(roi_mask):
            roi_view[roi_mask] = np.array(color, dtype=np.uint8)
        self._update_image_roi(dirty_rect)

    def update_live_drawing_roi(
        self, overlay_rgba: np.ndarray, dirty_rect: CropRect | None
    ) -> None:
        """Fast partial-ROI update onto independent `_drawing_qimage` without touching base cutout."""
        self._drawing_overlay_rgba = overlay_rgba
        if self._document is None:
            return
        if not self._drawing_overlay_visible:
            return
        if dirty_rect is None:
            self._update_cursor_region()
            return

        if (
            self._drawing_qimage is None
            or self._drawing_qimage.width() != self._document.width
            or self._drawing_qimage.height() != self._document.height
        ):
            self._drawing_qimage = QImage(
                self._document.width,
                self._document.height,
                QImage.Format.Format_RGBA8888,
            )
            self._drawing_qimage.fill(Qt.GlobalColor.transparent)

        view = self._qimage_rgba_view(
            self._drawing_qimage, self._document.width, self._document.height
        )
        if view is None:
            self.set_drawing_overlay(overlay_rgba, visible=True)
            return

        x0, y0, x1, y1 = dirty_rect.as_box()
        view[y0:y1, x0:x1] = overlay_rgba[y0:y1, x0:x1]
        self._drawing_has_content = True
        self._update_image_roi(dirty_rect)

    def set_preview_background(
        self, background: PreviewBackground, custom_color: QColor | None = None
    ) -> None:
        """Set the preview background mode (does not alter document or export pixels)."""
        self._preview_bg = background
        if custom_color is not None and custom_color.isValid():
            self._custom_bg_color = QColor(custom_color)
        self.update()

    def preview_background(self) -> PreviewBackground:
        """Return the current preview background mode."""
        return self._preview_bg

    def custom_background_color(self) -> QColor:
        """Return the current custom background color."""
        return QColor(self._custom_bg_color)

    def set_crop_enabled(self, enabled: bool) -> None:
        """Toggle explicit crop mode cursor/hint."""
        self._crop_mode_enabled = bool(enabled)
        self._update_cursor()

    def is_crop_enabled(self) -> bool:
        """Return whether explicit crop mode is active."""
        return self._crop_mode_enabled

    def set_crop_rect(self, rect: CropRect | None) -> None:
        """Set the active crop rectangle overlay without emitting crop_rect_changed."""
        if rect is not None and self._document is not None:
            rect.validate_against(self._document.width, self._document.height)
        self._crop_rect = rect
        self.update()

    def crop_rect(self) -> CropRect | None:
        """Return the active crop rectangle, if any."""
        return self._crop_rect

    def set_interaction_mode(self, mode: str) -> None:
        """Set left-mouse interaction mode: 'crop', 'prompt_pos', 'prompt_neg', 'prompt_box'."""
        if mode not in self._VALID_INTERACTION_MODES:
            raise ValueError(
                f"Unsupported interaction mode {mode!r}; expected one of {self._VALID_INTERACTION_MODES}."
            )
        if self._is_brushing:
            prev_mode = self._interaction_mode
            self._cancel_active_interactions(emit_brush_cancel=True, cancelled_mode=prev_mode)
        else:
            self._cancel_active_interactions(emit_brush_cancel=False)
        self._interaction_mode = mode
        self._update_cursor()
        self.update()

    def _cancel_active_interactions(
        self, *, emit_brush_cancel: bool = True, cancelled_mode: str | None = None
    ) -> None:
        was_brushing = self._is_brushing
        mode_to_emit = cancelled_mode if cancelled_mode is not None else self._interaction_mode
        self._is_dragging_crop = False
        self._is_dragging_prompt_box = False
        self._is_dragging_shape = False
        self._shape_start_img_pos = None
        self._shape_end_img_pos = None
        self._is_brushing = False
        self._brush_points.clear()
        self._brush_last_img_pos = None
        self._is_panning = False
        if emit_brush_cancel and was_brushing:
            self.brush_stroke_cancelled.emit(mode_to_emit)

    def interaction_mode(self) -> str:
        """Return the active left-mouse interaction mode."""
        return self._interaction_mode

    def set_brush_preview_radius(self, radius_px: float) -> None:
        """Set brush cursor preview radius in source image pixels (>= 0.5)."""
        self._brush_preview_radius = max(0.5, float(radius_px))
        self.update()

    def brush_preview_radius(self) -> float:
        """Return brush cursor preview radius in source image pixels."""
        return self._brush_preview_radius

    def set_prompt_markers(
        self,
        points: list[tuple[int, int, int]] | tuple[tuple[int, int, int], ...],
        box: CropRect | None,
    ) -> None:
        """Set display-only prompt points ((x, y, label), ...) and optional prompt box."""
        self._prompt_points = tuple((int(px), int(py), int(lbl)) for px, py, lbl in points)
        self._prompt_box = box
        self.update()

    def set_highlight_instances(
        self,
        instances: tuple[ObjectInstance, ...],
        active_id: str | None = None,
    ) -> None:
        """Set display-only multi-object bounding boxes and highlight active instance."""
        self._highlight_instances = tuple(instances)
        self._active_instance_id = active_id
        self.update()

    def zoom_to_fit(self) -> None:
        """Reset pan and zoom so the image fits centered in the viewport."""
        self._sync_mapper_viewport()
        self._mapper.zoom = 1.0
        self._mapper.pan_x = 0.0
        self._mapper.pan_y = 0.0
        self.zoom_changed.emit(self._mapper.effective_scale())
        self.viewport_changed.emit()
        self.update()

    def zoom_to_100(self) -> None:
        """Set zoom so 1 source pixel equals 1 logical widget pixel."""
        self._sync_mapper_viewport()
        self._mapper.zoom = self._clamp_zoom(self._mapper.zoom_for_actual_pixels())
        self._mapper.pan_x = 0.0
        self._mapper.pan_y = 0.0
        self.zoom_changed.emit(self._mapper.effective_scale())
        self.viewport_changed.emit()
        self.update()

    def zoom_in(self, factor: float = 1.25) -> None:
        """Zoom in around the viewport center."""
        center = QPointF(self.width() / 2.0, self.height() / 2.0)
        self._apply_zoom_at(self._mapper.zoom * factor, center)

    def zoom_out(self, factor: float = 1.25) -> None:
        """Zoom out around the viewport center."""
        center = QPointF(self.width() / 2.0, self.height() / 2.0)
        self._apply_zoom_at(self._mapper.zoom / factor, center)

    def effective_zoom(self) -> float:
        """Return current effective image-to-logical-widget scale."""
        self._sync_mapper_viewport()
        return self._mapper.effective_scale()

    # ------------------------------------------------------------------
    # Qt Events
    # ------------------------------------------------------------------

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._sync_mapper_viewport()
        self.update()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_pressed = True
            self._update_cursor()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and (
            self._is_brushing or self._is_dragging_shape or self._is_dragging_prompt_box or self._is_dragging_crop
        ):
            self._cancel_active_interactions(emit_brush_cancel=True)
            self._update_cursor()
            self.update()
            event.accept()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event) -> None:  # type: ignore[override]
        self._space_pressed = False
        if self._is_brushing or self._is_panning or self._is_dragging_shape:
            self._cancel_active_interactions(emit_brush_cancel=True)
            self._update_cursor()
            self.update()
        super().focusOutEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_pressed = False
            self._update_cursor()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._document is None:
            super().wheelEvent(event)
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        self._apply_zoom_at(self._mapper.zoom * factor, event.position())
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._sync_mapper_viewport()
        pos = event.position()

        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton and self._space_pressed
        ):
            self._is_panning = True
            self._pan_last_pos = pos
            self._update_cursor()
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton and self._document is not None:
            if self._interaction_mode in ("prompt_pos", "prompt_neg"):
                coords = self._mapper.widget_to_pixel_clamped(pos.x(), pos.y())
                if coords is not None:
                    px, py = coords
                    label = 1 if self._interaction_mode == "prompt_pos" else 0
                    self.prompt_point_clicked.emit(px, py, label)
                event.accept()
                return

            if self._interaction_mode == "prompt_box":
                self._is_dragging_prompt_box = True
                self._drag_start_pos = pos
                self._drag_current_pos = pos
                self.update()
                event.accept()
                return

            if self._interaction_mode in ("brush_restore", "brush_erase", "draw_pen", "draw_eraser"):
                ix, iy = self._mapper.widget_to_image_float(pos.x(), pos.y())
                self._is_brushing = True
                self._brush_points = [(ix, iy)]
                self._brush_last_img_pos = (ix, iy)
                self._hover_widget_pos = pos
                self._emit_hover_pixel(pos, force=True)
                self.brush_stroke_started.emit(ix, iy, self._interaction_mode)
                self._update_cursor_region()
                event.accept()
                return

            if self._interaction_mode == "magic_erase":
                coords = self._mapper.widget_to_pixel_clamped(pos.x(), pos.y())
                if coords is not None:
                    self.magic_erase_clicked.emit(coords[0], coords[1])
                event.accept()
                return

            if self._interaction_mode == "draw_bucket":
                coords = self._mapper.widget_to_pixel_clamped(pos.x(), pos.y())
                if coords is not None:
                    self.draw_bucket_clicked.emit(coords[0], coords[1])
                event.accept()
                return

            if self._interaction_mode == "draw_text":
                coords = self._mapper.widget_to_pixel_clamped(pos.x(), pos.y())
                if coords is not None:
                    self.draw_text_clicked.emit(coords[0], coords[1])
                event.accept()
                return

            if self._interaction_mode in ("draw_line", "draw_rectangle", "draw_ellipse"):
                ix, iy = self._mapper.widget_to_image_float(pos.x(), pos.y())
                self._is_dragging_shape = True
                self._shape_start_img_pos = (ix, iy)
                self._shape_end_img_pos = (ix, iy)
                self.update()
                event.accept()
                return

            self._is_dragging_crop = True
            self._drag_start_pos = pos
            self._drag_current_pos = pos
            rect = self._mapper.drag_to_crop_rect(pos.x(), pos.y(), pos.x(), pos.y())
            if rect is not None:
                self._crop_rect = rect
                self.crop_rect_changed.emit(rect)
            self.update()
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._sync_mapper_viewport()
        pos = event.position()
        self._hover_widget_pos = pos

        if self._is_panning:
            delta = pos - self._pan_last_pos
            self._pan_last_pos = pos
            self._mapper.pan_x += delta.x()
            self._mapper.pan_y += delta.y()
            self.viewport_changed.emit()
            self.update()
            event.accept()
            return

        if self._is_brushing and self._document is not None:
            ix, iy = self._mapper.widget_to_image_float(pos.x(), pos.y())
            prev_x, prev_y = (
                self._brush_last_img_pos
                if self._brush_last_img_pos is not None
                else (ix, iy)
            )
            self._brush_points.append((ix, iy))
            self._brush_last_img_pos = (ix, iy)
            self.brush_stroke_moved.emit(
                prev_x, prev_y, ix, iy, self._interaction_mode
            )
            self._update_cursor_region()
        elif self._is_dragging_shape and self._document is not None:
            self._shape_end_img_pos = self._mapper.widget_to_image_float(pos.x(), pos.y())
            self.update()
        elif self._is_dragging_prompt_box and self._document is not None:
            self._drag_current_pos = pos
            self.update()
        elif self._is_dragging_crop and self._document is not None:
            self._drag_current_pos = pos
            rect = self._mapper.drag_to_crop_rect(
                self._drag_start_pos.x(),
                self._drag_start_pos.y(),
                pos.x(),
                pos.y(),
            )
            if rect is not None:
                self._crop_rect = rect
                self.crop_rect_changed.emit(rect)
            self.update()
        elif (
            self._interaction_mode in ("brush_restore", "brush_erase", "draw_pen", "draw_eraser")
            and self._document is not None
        ):
            self._update_cursor_region()

        self._emit_hover_pixel(pos, force=not self._is_brushing)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._sync_mapper_viewport()
        pos = event.position()

        if self._is_panning and event.button() in (
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.LeftButton,
        ):
            self._is_panning = False
            self._update_cursor()
            event.accept()
            return

        if self._is_brushing and event.button() == Qt.MouseButton.LeftButton:
            ix, iy = self._mapper.widget_to_image_float(pos.x(), pos.y())
            prev_x, prev_y = (
                self._brush_last_img_pos
                if self._brush_last_img_pos is not None
                else (ix, iy)
            )
            if (ix, iy) != (prev_x, prev_y):
                self._brush_points.append((ix, iy))
                self.brush_stroke_moved.emit(
                    prev_x, prev_y, ix, iy, self._interaction_mode
                )
            points_tuple = tuple(self._brush_points)
            self._is_brushing = False
            self._brush_points.clear()
            self._brush_last_img_pos = None
            self._emit_hover_pixel(pos, force=True)
            self.brush_stroke_finished.emit(points_tuple, self._interaction_mode)
            self._update_cursor_region()
            event.accept()
            return

        if self._is_dragging_shape and event.button() == Qt.MouseButton.LeftButton:
            self._is_dragging_shape = False
            end_pt = self._mapper.widget_to_image_float(pos.x(), pos.y())
            start_pt = self._shape_start_img_pos or end_pt
            self._shape_start_img_pos = None
            self._shape_end_img_pos = None
            self.draw_shape_finished.emit(
                start_pt[0], start_pt[1], end_pt[0], end_pt[1], self._interaction_mode
            )
            self.update()
            event.accept()
            return

        if self._is_dragging_prompt_box and event.button() == Qt.MouseButton.LeftButton:
            self._is_dragging_prompt_box = False
            rect = self._mapper.drag_to_crop_rect(
                self._drag_start_pos.x(),
                self._drag_start_pos.y(),
                pos.x(),
                pos.y(),
            )
            if rect is not None:
                self.prompt_box_drawn.emit(rect)
            self.update()
            event.accept()
            return

        if self._is_dragging_crop and event.button() == Qt.MouseButton.LeftButton:
            self._is_dragging_crop = False
            rect = self._mapper.drag_to_crop_rect(
                self._drag_start_pos.x(),
                self._drag_start_pos.y(),
                pos.x(),
                pos.y(),
            )
            if rect is not None:
                self._crop_rect = rect
                self.crop_rect_changed.emit(rect)
            self.update()
            event.accept()
            return

        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        self._hover_widget_pos = None
        if self._interaction_mode in ("brush_restore", "brush_erase", "draw_pen", "draw_eraser"):
            self._update_cursor_region()
        self.hover_left.emit()
        super().leaveEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        self._sync_mapper_viewport()

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.fillRect(self.rect(), QColor(38, 38, 38))

        if self._display_image is None or self._document is None:
            painter.setPen(QColor(180, 180, 180))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "請開啟圖片（PNG / JPG / WebP / BMP / TIFF）",
            )
            painter.end()
            return

        left, top, w, h = self._mapper.image_rect()
        img_qrect = QRectF(left, top, w, h)

        self._paint_preview_background(painter, img_qrect)

        # Draw display-only QImage onto logical widget rect.
        painter.drawImage(img_qrect, self._display_image)

        if (
            self._drawing_overlay_visible
            and self._drawing_has_content
            and self._drawing_qimage is not None
        ):
            painter.drawImage(img_qrect, self._drawing_qimage)

        if self._overlay_image is not None:
            painter.drawImage(img_qrect, self._overlay_image)

        # Crisp 1px image frame
        painter.setPen(QPen(QColor(100, 100, 100), 1.0))
        painter.drawRect(img_qrect)

        if self._highlight_instances:
            self._paint_instance_highlights(painter)

        if self._crop_rect is not None:
            self._paint_crop_overlay(painter, img_qrect, self._crop_rect)

        if self._prompt_points or self._prompt_box is not None or self._is_dragging_prompt_box:
            self._paint_prompt_markers(painter)

        if (
            self._is_dragging_shape
            and self._shape_start_img_pos is not None
            and self._shape_end_img_pos is not None
        ):
            self._paint_shape_preview(painter)

        if (
            self._interaction_mode in ("brush_restore", "brush_erase", "draw_pen", "draw_eraser")
            and self._hover_widget_pos is not None
        ):
            self._paint_brush_cursor(painter, self._hover_widget_pos)

        painter.end()

    def _paint_shape_preview(self, painter: QPainter) -> None:
        if self._shape_start_img_pos is None or self._shape_end_img_pos is None:
            return
        sx, sy = self._mapper.image_to_widget_float(*self._shape_start_img_pos)
        ex, ey = self._mapper.image_to_widget_float(*self._shape_end_img_pos)
        painter.save()
        painter.setPen(QPen(QColor(255, 80, 80, 220), 2.0, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if self._interaction_mode == "draw_line":
            painter.drawLine(QPointF(sx, sy), QPointF(ex, ey))
        else:
            rect = QRectF(QPointF(sx, sy), QPointF(ex, ey)).normalized()
            if self._interaction_mode == "draw_rectangle":
                painter.drawRect(rect)
            else:
                painter.drawEllipse(rect)
        painter.restore()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sync_mapper_viewport(self) -> None:
        self._mapper.viewport_width = float(max(1, self.width()))
        self._mapper.viewport_height = float(max(1, self.height()))
        self._mapper.device_pixel_ratio = float(self.devicePixelRatioF())

    def _clamp_zoom(self, zoom: float) -> float:
        return max(self._MIN_ZOOM, min(self._MAX_ZOOM, float(zoom)))

    def _apply_zoom_at(self, new_zoom: float, anchor: QPointF) -> None:
        self._sync_mapper_viewport()
        clamped = self._clamp_zoom(new_zoom)
        if not self._mapper.has_image():
            self._mapper.zoom = clamped
            self.zoom_changed.emit(self._mapper.effective_scale())
            return

        ix, iy = self._mapper.widget_to_image_float(anchor.x(), anchor.y())
        self._mapper.zoom = clamped
        left, top, _, _ = self._mapper.image_rect()
        scale = self._mapper.effective_scale()
        new_wx = left + ix * scale
        new_wy = top + iy * scale
        self._mapper.pan_x += anchor.x() - new_wx
        self._mapper.pan_y += anchor.y() - new_wy

        self.zoom_changed.emit(scale)
        self.viewport_changed.emit()
        self.update()

    def _emit_hover_pixel(self, pos: QPointF, *, force: bool = True) -> None:
        if self._document is None:
            return
        if not force:
            now = time.monotonic()
            if (now - self._last_hover_emit_ts) < 0.065:
                return
            self._last_hover_emit_ts = now
        else:
            self._last_hover_emit_ts = time.monotonic()
        coords = self._mapper.widget_to_pixel_clamped(pos.x(), pos.y())
        if coords is None:
            self.hover_left.emit()
            return
        px, py = coords
        r, g, b, a = (int(v) for v in self._document.rgba[py, px])
        self.pixel_hovered.emit(px, py, r, g, b, a)

    def _update_cursor(self) -> None:
        if self._is_panning or self._space_pressed:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        elif self._crop_mode_enabled or self._document is not None:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.unsetCursor()

    def _paint_preview_background(self, painter: QPainter, target: QRectF) -> None:
        if self._preview_bg == PreviewBackground.CHECKERBOARD:
            painter.save()
            painter.setClipRect(target)
            painter.drawTiledPixmap(target, self._checker_tile)
            painter.restore()
        elif self._preview_bg == PreviewBackground.BLACK:
            painter.fillRect(target, QColor(0, 0, 0))
        elif self._preview_bg == PreviewBackground.WHITE:
            painter.fillRect(target, QColor(255, 255, 255))
        elif self._preview_bg == PreviewBackground.CUSTOM:
            painter.fillRect(target, self._custom_bg_color)

    def _paint_crop_overlay(
        self, painter: QPainter, img_qrect: QRectF, rect: CropRect
    ) -> None:
        cx, cy, cw, ch = self._mapper.crop_rect_to_widget_rect(rect)
        crop_qrect = QRectF(cx, cy, cw, ch)

        outer_path = QPainterPath()
        outer_path.addRect(img_qrect)
        inner_path = QPainterPath()
        inner_path.addRect(crop_qrect)
        dim_path = outer_path.subtracted(inner_path)

        painter.save()
        painter.fillPath(dim_path, QColor(0, 0, 0, 125))

        # Dual-contrast border for visibility on both light and dark images.
        painter.setPen(QPen(QColor(255, 255, 255), 1.5))
        painter.drawRect(crop_qrect)
        pen_accent = QPen(QColor(0, 174, 255), 1.5, Qt.PenStyle.DashLine)
        painter.setPen(pen_accent)
        painter.drawRect(crop_qrect)

        # Corner and midpoint handles.
        handle_r = 3.5
        points = [
            crop_qrect.topLeft(),
            QPointF(crop_qrect.center().x(), crop_qrect.top()),
            crop_qrect.topRight(),
            QPointF(crop_qrect.right(), crop_qrect.center().y()),
            crop_qrect.bottomRight(),
            QPointF(crop_qrect.center().x(), crop_qrect.bottom()),
            crop_qrect.bottomLeft(),
            QPointF(crop_qrect.left(), crop_qrect.center().y()),
        ]
        painter.setBrush(QColor(0, 174, 255))
        painter.setPen(QPen(QColor(255, 255, 255), 1.0))
        for pt in points:
            painter.drawRect(
                QRectF(
                    pt.x() - handle_r,
                    pt.y() - handle_r,
                    handle_r * 2.0,
                    handle_r * 2.0,
                )
            )
        painter.restore()

    def _paint_instance_highlights(self, painter: QPainter) -> None:
        painter.save()
        for inst in self._highlight_instances:
            is_active = inst.instance_id == self._active_instance_id
            if not inst.selected and not is_active:
                continue

            bx, by, bw, bh = self._mapper.crop_rect_to_widget_rect(inst.bbox)
            box_rect = QRectF(bx, by, bw, bh)

            if is_active:
                border_color = QColor(255, 193, 7)
                fill_color = QColor(255, 193, 7, 36)
                pen_w = 2.5
            else:
                border_color = QColor(0, 200, 150)
                fill_color = QColor(0, 200, 150, 24)
                pen_w = 1.5

            painter.setBrush(fill_color)
            painter.setPen(QPen(border_color, pen_w))
            painter.drawRect(box_rect)

            tag_rect = QRectF(bx, max(0.0, by - 18.0), max(56.0, len(inst.name) * 11.0 + 10.0), 18.0)
            painter.fillRect(tag_rect, QColor(20, 20, 20, 190))
            painter.setPen(border_color)
            painter.drawText(tag_rect.adjusted(4.0, 0.0, -4.0, 0.0), Qt.AlignmentFlag.AlignVCenter, inst.name)
        painter.restore()

    def _paint_prompt_markers(self, painter: QPainter) -> None:
        painter.save()

        if self._prompt_box is not None:
            bx, by, bw, bh = self._mapper.crop_rect_to_widget_rect(self._prompt_box)
            painter.setBrush(QColor(0, 229, 255, 25))
            painter.setPen(QPen(QColor(0, 229, 255), 2.0, Qt.PenStyle.DashLine))
            painter.drawRect(QRectF(bx, by, bw, bh))

        if self._is_dragging_prompt_box:
            drag_rect = QRectF(self._drag_start_pos, self._drag_current_pos).normalized()
            painter.setBrush(QColor(0, 229, 255, 25))
            painter.setPen(QPen(QColor(0, 229, 255), 2.0, Qt.PenStyle.DashLine))
            painter.drawRect(drag_rect)

        left, top, _, _ = self._mapper.image_rect()
        scale = self._mapper.effective_scale()
        radius = 6.0
        for px, py, label in self._prompt_points:
            wx = left + (float(px) + 0.5) * scale
            wy = top + (float(py) + 0.5) * scale
            color = QColor(0, 230, 64) if label == 1 else QColor(255, 45, 45)
            painter.setBrush(color)
            painter.setPen(QPen(QColor(255, 255, 255), 1.5))
            painter.drawEllipse(QPointF(wx, wy), radius, radius)

            painter.setPen(QPen(QColor(255, 255, 255), 1.5))
            painter.drawLine(QPointF(wx - 3.0, wy), QPointF(wx + 3.0, wy))
            if label == 1:
                painter.drawLine(QPointF(wx, wy - 3.0), QPointF(wx, wy + 3.0))

        painter.restore()

    def _paint_brush_cursor(self, painter: QPainter, pos: QPointF) -> None:
        painter.save()
        r = max(1.0, self._brush_preview_radius * self._mapper.effective_scale())
        inner_color = (
            QColor(0, 220, 90)
            if self._interaction_mode == "brush_restore"
            else QColor(255, 65, 65)
        )
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(255, 255, 255, 220), 2.5))
        painter.drawEllipse(pos, r, r)
        painter.setPen(QPen(inner_color, 1.5))
        painter.drawEllipse(pos, r, r)
        painter.restore()
