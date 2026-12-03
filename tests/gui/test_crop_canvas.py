"""Unit and widget tests for CoordinateMapper, ImageCanvas, and CropPanel."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor

from bgtool.core.contracts import CropRect, ImageDocument
from bgtool.gui.crop_panel import CropPanel
from bgtool.gui.image_canvas import CoordinateMapper, ImageCanvas, PreviewBackground


def _make_test_document(width: int = 20, height: int = 16) -> ImageDocument:
    """Create a deterministic ImageDocument with semi-transparent and alpha=0 pixels."""
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            rgba[y, x] = (
                (x * 11) % 256,
                (y * 15) % 256,
                ((x + y) * 7) % 256,
                50 if (x + y) % 2 == 0 else 255,
            )
    # Explicit alpha=0 pixel with non-zero RGB to verify straight RGBA preservation.
    rgba[0, 0] = (123, 45, 67, 0)
    rgba[2, 3] = (200, 100, 50, 40)
    return ImageDocument(
        document_id="doc-test-1",
        version=1,
        source_path=Path("dummy.png"),
        source_sha256="a" * 64,
        width=width,
        height=height,
        rgba=rgba,
        original_alpha=rgba[:, :, 3].copy(),
        had_alpha=True,
        color_mode="RGBA",
        exif_normalized=True,
    )


class TestCoordinateMapper:
    """Pure-math coordinate mapping tests across zoom, pan, HiDPI, and edge rounding."""

    @pytest.mark.parametrize("zoom", [0.5, 1.0, 2.5])
    def test_zoom_levels_and_round_trip(self, zoom: float) -> None:
        mapper = CoordinateMapper(
            image_width=200,
            image_height=100,
            viewport_width=400.0,
            viewport_height=400.0,
            zoom=zoom,
            pan_x=0.0,
            pan_y=0.0,
            device_pixel_ratio=1.0,
        )
        # Base fit scale = min(400/200, 400/100) = 2.0
        assert mapper.base_scale() == pytest.approx(2.0)
        assert mapper.effective_scale() == pytest.approx(2.0 * zoom)

        left, top, w, h = mapper.image_rect()
        assert w == pytest.approx(200.0 * 2.0 * zoom)
        assert h == pytest.approx(100.0 * 2.0 * zoom)
        assert left == pytest.approx((400.0 - w) / 2.0)
        assert top == pytest.approx((400.0 - h) / 2.0)

        rect = CropRect(x=25, y=10, width=50, height=30)
        wx, wy, ww, wh = mapper.crop_rect_to_widget_rect(rect)
        ix1, iy1 = mapper.widget_to_image_float(wx, wy)
        ix2, iy2 = mapper.widget_to_image_float(wx + ww, wy + wh)
        assert (ix1, iy1) == pytest.approx((25.0, 10.0))
        assert (ix2, iy2) == pytest.approx((75.0, 40.0))

    def test_pan_offsets(self) -> None:
        mapper = CoordinateMapper(
            image_width=100,
            image_height=100,
            viewport_width=200.0,
            viewport_height=200.0,
            zoom=1.0,
            pan_x=30.0,
            pan_y=-15.0,
        )
        left, top, w, h = mapper.image_rect()
        # Base scale 2.0 -> image 200x200 centered at (0, 0) + pan (30, -15)
        assert (left, top, w, h) == pytest.approx((30.0, -15.0, 200.0, 200.0))
        # Pixel (0, 0) starts at (30, -15); pixel (10, 20) starts at (50, 25)
        assert mapper.widget_to_pixel_clamped(50.5, 25.5) == (10, 20)

    def test_hidpi_device_pixel_ratio_invariance(self) -> None:
        mapper_1x = CoordinateMapper(
            image_width=100,
            image_height=80,
            viewport_width=400.0,
            viewport_height=320.0,
            zoom=1.5,
            pan_x=12.0,
            pan_y=-8.0,
            device_pixel_ratio=1.0,
        )
        mapper_2x = CoordinateMapper(
            image_width=100,
            image_height=80,
            viewport_width=400.0,
            viewport_height=320.0,
            zoom=1.5,
            pan_x=12.0,
            pan_y=-8.0,
            device_pixel_ratio=2.0,
        )
        assert mapper_2x.image_rect() == pytest.approx(mapper_1x.image_rect())
        assert mapper_2x.widget_to_pixel_clamped(180.0, 150.0) == mapper_1x.widget_to_pixel_clamped(
            180.0, 150.0
        )
        assert mapper_2x.drag_to_crop_rect(50.0, 60.0, 200.0, 190.0) == mapper_1x.drag_to_crop_rect(
            50.0, 60.0, 200.0, 190.0
        )

    def test_max_pixel_clamped_to_w_minus_1_h_minus_1(self) -> None:
        """Verify fix for test.HTML's W / H off-by-one bug at the bottom-right edge."""
        mapper = CoordinateMapper(
            image_width=100,
            image_height=80,
            viewport_width=100.0,
            viewport_height=80.0,
            zoom=1.0,
        )
        left, top, w, h = mapper.image_rect()
        assert mapper.widget_to_pixel_clamped(left, top) == (0, 0)
        assert mapper.widget_to_pixel_clamped(left + w, top + h) == (99, 79)
        assert mapper.widget_to_pixel_clamped(left + w - 0.01, top + h - 0.01) == (99, 79)

        # Outside bounds returns None.
        assert mapper.widget_to_pixel_clamped(left - 0.1, top) is None
        assert mapper.widget_to_pixel_clamped(left, top - 0.1) is None
        assert mapper.widget_to_pixel_clamped(left + w + 0.1, top) is None
        assert mapper.widget_to_pixel_clamped(left, top + h + 0.1) is None

    def test_reverse_drag_floor_ceil_and_1x1_crop(self) -> None:
        mapper = CoordinateMapper(
            image_width=100,
            image_height=100,
            viewport_width=100.0,
            viewport_height=100.0,
            zoom=1.0,
        )
        # Forward drag: (10.7, 20.9) -> (30.2, 40.1) => floor(10.7)=10, ceil(30.2)=31
        fwd = mapper.drag_to_crop_rect(10.7, 20.9, 30.2, 40.1)
        assert fwd == CropRect(x=10, y=20, width=21, height=21)

        # Reverse drag (x2 < x1 and y2 < y1) yields the exact same rect.
        rev = mapper.drag_to_crop_rect(30.2, 40.1, 10.7, 20.9)
        assert rev == fwd

        # 1x1 crop inside a single pixel (5.2, 7.3) -> (5.8, 7.9)
        one_by_one = mapper.drag_to_crop_rect(5.8, 7.9, 5.2, 7.3)
        assert one_by_one == CropRect(x=5, y=7, width=1, height=1)

        # Exact integer point click inside image still yields >= 1x1
        point_click = mapper.drag_to_crop_rect(99.0, 99.0, 99.0, 99.0)
        assert point_click == CropRect(x=99, y=99, width=1, height=1)

        # Partial out-of-bounds drag clamps to [0, W] x [0, H]
        clamped = mapper.drag_to_crop_rect(-15.0, 90.3, 12.1, 130.0)
        assert clamped == CropRect(x=0, y=90, width=13, height=10)

        # Completely outside image returns None
        assert mapper.drag_to_crop_rect(-20.0, -10.0, -1.0, -2.0) is None
        assert mapper.drag_to_crop_rect(105.0, 10.0, 120.0, 30.0) is None


class TestImageCanvas:
    """Widget tests for ImageCanvas display, hover RGBA, drag crop, and backgrounds."""

    def test_hover_reads_unpremultiplied_source_rgba(self, qtbot) -> None:
        doc = _make_test_document(20, 16)
        canvas = ImageCanvas()
        qtbot.addWidget(canvas)
        canvas.resize(200, 160)
        canvas.set_document(doc)
        canvas.show()

        hovered: list[tuple[int, int, int, int, int, int]] = []
        canvas.pixel_hovered.connect(lambda x, y, r, g, b, a: hovered.append((x, y, r, g, b, a)))

        left, top, w, h = canvas.mapper.image_rect()
        scale = canvas.mapper.effective_scale()
        # Move mouse onto pixel (3, 2) which has RGBA (200, 100, 50, 40)
        target_x = left + 3.5 * scale
        target_y = top + 2.5 * scale
        qtbot.mouseMove(canvas, QPointF(target_x, target_y).toPoint())

        assert hovered
        assert hovered[-1] == (3, 2, 200, 100, 50, 40)
        # Ensure ImageDocument.rgba remains immutable and unchanged
        assert doc.rgba.flags.writeable is False
        assert tuple(int(v) for v in doc.rgba[2, 3]) == (200, 100, 50, 40)

    def test_drag_crop_and_background_modes(self, qtbot) -> None:
        doc = _make_test_document(40, 40)
        canvas = ImageCanvas()
        qtbot.addWidget(canvas)
        canvas.resize(400, 400)
        canvas.set_document(doc)

        rects: list[CropRect | None] = []
        canvas.crop_rect_changed.connect(rects.append)

        left, top, _, _ = canvas.mapper.image_rect()
        scale = canvas.mapper.effective_scale()
        p1 = QPointF(left + 30.2 * scale, top + 25.8 * scale).toPoint()
        p2 = QPointF(left + 10.7 * scale, top + 5.1 * scale).toPoint()

        qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=p1)
        qtbot.mouseMove(canvas, p2)
        qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=p2)

        assert rects
        assert canvas.crop_rect() is not None
        assert canvas.crop_rect().width >= 1
        assert canvas.crop_rect().height >= 1

        # Background switching does not alter document
        for bg in (
            PreviewBackground.CHECKERBOARD,
            PreviewBackground.BLACK,
            PreviewBackground.WHITE,
        ):
            canvas.set_preview_background(bg)
            assert canvas.preview_background() == bg
        canvas.set_preview_background(PreviewBackground.CUSTOM, QColor(0, 255, 0))
        assert canvas.preview_background() == PreviewBackground.CUSTOM
        assert canvas.custom_background_color() == QColor(0, 255, 0)

        # Zoom controls emit zoom_changed
        zooms: list[float] = []
        canvas.zoom_changed.connect(zooms.append)
        canvas.zoom_in()
        canvas.zoom_to_100()
        canvas.zoom_to_fit()
        assert len(zooms) == 3


class TestCropPanel:
    """Strict integer validation and bidirectional sync tests for CropPanel."""

    def test_default_unchecked_and_strict_validation(self, qtbot) -> None:
        panel = CropPanel()
        qtbot.addWidget(panel)
        panel.set_image_size(100, 80)

        # Spec Section 9.3 item 5: unchecked by default
        assert panel.enable_crop_checkbox.isChecked() is False
        assert panel.is_valid() is True
        assert panel.current_crop_rect() is None

        # Enable crop -> full image is initially valid
        panel.enable_crop_checkbox.setChecked(True)
        assert panel.is_valid() is True
        assert panel.current_crop_rect() == CropRect(0, 0, 100, 80)

        validation_events: list[bool] = []
        panel.validation_changed.connect(validation_events.append)

        # Negative value "-1" rejected WITHOUT silently clamping input text
        panel.x_edit.setText("-1")
        assert panel.is_valid() is False
        assert panel.x_edit.text() == "-1"
        assert panel.validation_error() is not None
        assert panel.error_label.isHidden() is False
        assert validation_events[-1] is False

        # Restore valid X (w_edit is still 100, so X=0 is valid; or shrink W first)
        panel.x_edit.setText("0")
        assert panel.is_valid() is True
        assert validation_events[-1] is True

        panel.w_edit.setText("50")
        panel.h_edit.setText("40")
        panel.x_edit.setText("10")
        assert panel.is_valid() is True

        # Decimal "10.5" rejected WITHOUT truncation
        panel.y_edit.setText("10.5")
        assert panel.is_valid() is False
        assert panel.y_edit.text() == "10.5"

        # Empty string "" rejected
        panel.y_edit.setText("")
        assert panel.is_valid() is False
        assert panel.y_edit.text() == ""

        # Restore valid Y
        panel.y_edit.setText("10")
        assert panel.is_valid() is True

        # Zero width "0" rejected
        panel.w_edit.setText("0")
        assert panel.is_valid() is False
        assert panel.w_edit.text() == "0"

        # Out-of-bounds width (10 + 91 > 100) rejected without clamping
        panel.w_edit.setText("91")
        assert panel.is_valid() is False
        assert panel.w_edit.text() == "91"
        assert panel.current_crop_rect() is None

        # Reset button restores valid full image
        panel.reset_button.click()
        assert panel.is_valid() is True
        assert panel.current_crop_rect() == CropRect(0, 0, 100, 80)

        # Clear button unchecks crop
        panel.clear_button.click()
        assert panel.enable_crop_checkbox.isChecked() is False
        assert panel.current_crop_rect() is None
        assert panel.is_valid() is True

    def test_set_crop_rect_does_not_reemit_loop(self, qtbot) -> None:
        panel = CropPanel()
        qtbot.addWidget(panel)
        panel.set_image_size(100, 80)

        emitted: list[CropRect | None] = []
        panel.crop_rect_changed.connect(emitted.append)

        rect = CropRect(12, 8, 30, 20)
        panel.set_crop_rect(rect)

        assert emitted == []
        assert panel.enable_crop_checkbox.isChecked() is True
        assert panel.current_crop_rect() == rect
        assert (
            panel.x_edit.text(),
            panel.y_edit.text(),
            panel.w_edit.text(),
            panel.h_edit.text(),
        ) == ("12", "8", "30", "20")
