"""Interactive image preview canvas and pure-math coordinate mapper."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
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

from bgtool.core.contracts import CropRect, ImageDocument, Mask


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

    _MIN_ZOOM = 0.05
    _MAX_ZOOM = 40.0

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

        self._space_pressed = False
        self._is_panning = False
        self._pan_last_pos = QPointF()

        self._is_dragging_crop = False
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
        self._overlay_image = None
        self._crop_rect = None
        self._is_dragging_crop = False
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

    def _rebuild_display_image(self) -> None:
        """Rebuild the display-only QImage from document.rgba and optional result mask."""
        if self._document is None:
            self._display_image = None
            return

        # Display buffer only: NEVER used for export.
        if self._result_mask is None:
            rgba = np.ascontiguousarray(self._document.rgba)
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
        super().keyPressEvent(event)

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

        if self._is_panning:
            delta = pos - self._pan_last_pos
            self._pan_last_pos = pos
            self._mapper.pan_x += delta.x()
            self._mapper.pan_y += delta.y()
            self.viewport_changed.emit()
            self.update()
            event.accept()
            return

        if self._is_dragging_crop and self._document is not None:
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

        self._emit_hover_pixel(pos)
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

        if self._overlay_image is not None:
            painter.drawImage(img_qrect, self._overlay_image)

        # Crisp 1px image frame
        painter.setPen(QPen(QColor(100, 100, 100), 1.0))
        painter.drawRect(img_qrect)

        if self._crop_rect is not None:
            self._paint_crop_overlay(painter, img_qrect, self._crop_rect)

        painter.end()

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

    def _emit_hover_pixel(self, pos: QPointF) -> None:
        if self._document is None:
            return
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
