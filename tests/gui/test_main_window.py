"""Integration tests for MainWindow using standalone local I/O helpers."""

from __future__ import annotations

import hashlib
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QMessageBox

from bgtool.core.contracts import (
    BgToolError,
    CropRect,
    ImageDocument,
    Mask,
    ObjectInstance,
    OutputConfig,
    UnsupportedFormatError,
    UnsupportedFormatPolicy,
)
from bgtool.gui.image_canvas import PreviewBackground
from bgtool.gui.main_window import MainWindow


class LocalTestImageIOService:
    """Standalone test ImageIOService backed by Pillow."""

    def __init__(self, delay_by_name: dict[str, float] | None = None, require_consent: set[str] | None = None) -> None:
        self.delay_by_name = delay_by_name or {}
        self.require_consent = require_consent or set()
        self.calls: list[tuple[Path, UnsupportedFormatPolicy]] = []

    def load(
        self,
        path: Path,
        unsupported_policy: UnsupportedFormatPolicy = UnsupportedFormatPolicy.REJECT,
    ) -> ImageDocument:
        self.calls.append((path, unsupported_policy))
        delay = self.delay_by_name.get(path.name, 0.0)
        if delay > 0.0:
            time.sleep(delay)

        if (
            path.name in self.require_consent
            and unsupported_policy != UnsupportedFormatPolicy.CONVERT_WITH_CONSENT
        ):
            raise UnsupportedFormatError(
                f"CONVERSION_REQUIRED: {path.name} is CMYK/16-bit and requires conversion."
            )

        raw_bytes = path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        with Image.open(path) as img:
            mode = img.mode
            had_alpha = "A" in img.getbands()
            rgba_img = img.convert("RGBA")
            arr = np.array(rgba_img, dtype=np.uint8, copy=True)

        return ImageDocument(
            document_id=str(uuid.uuid4()),
            version=1,
            source_path=path,
            source_sha256=sha,
            width=arr.shape[1],
            height=arr.shape[0],
            rgba=arr,
            original_alpha=arr[:, :, 3].copy(),
            had_alpha=had_alpha,
            color_mode=mode,
            exif_normalized=True,
        )


class LocalTestExportService:
    """Standalone test ExportService writing uncompressed 8-bit RGBA PNG (compress_level=0)."""

    def __init__(self) -> None:
        self.export_calls: list[OutputConfig] = []

    def export(
        self,
        document: ImageDocument,
        mask: Mask | None,
        config: OutputConfig,
        instances: tuple[ObjectInstance, ...] = (),
    ) -> tuple[tuple[Path, ...], Path | None]:
        del instances
        self.export_calls.append(config)

        rgba = document.rgba.copy()
        if mask is not None:
            rgba[:, :, 3] = mask.data

        if config.crop_rect is not None:
            config.crop_rect.validate_against(document.width, document.height)
            x, y, w, h = (
                config.crop_rect.x,
                config.crop_rect.y,
                config.crop_rect.width,
                config.crop_rect.height,
            )
            rgba = rgba[y : y + h, x : x + w, :]

        config.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = config.output_dir / f"{document.source_path.stem}_out.png"
        Image.fromarray(rgba, mode="RGBA").save(out_path, format="PNG", compress_level=0)
        return ((out_path,), None)


def _write_sample_png(path: Path, width: int = 32, height: int = 24) -> np.ndarray:
    """Create a sample 8-bit RGBA PNG containing semi-transparent and Alpha=0 RGB pixels."""
    arr = np.zeros((height, width, 4), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            arr[y, x] = (
                (x * 7 + 10) % 256,
                (y * 9 + 20) % 256,
                ((x + y) * 5 + 30) % 256,
                0 if (x < 6 and y < 6) else (90 if (x + y) % 3 == 0 else 255),
            )
    # Distinct hidden RGB under Alpha=0 to catch premultiplication or background bleed.
    if width > 1 and height > 1:
        arr[1, 1] = (211, 123, 77, 0)
    if width > 12 and height > 10:
        arr[10, 12] = (200, 100, 50, 80)
    Image.fromarray(arr, mode="RGBA").save(path, format="PNG", compress_level=0)
    return arr


def test_load_preview_crop_block_and_export_pixel_exact(qtbot, tmp_path: Path) -> None:
    src_path = tmp_path / "sample.png"
    src_arr = _write_sample_png(src_path, 32, 24)

    loader = LocalTestImageIOService()
    exporter = LocalTestExportService()
    win = MainWindow(loader=loader, exporter=exporter)
    qtbot.addWidget(win)
    win.resize(900, 700)
    win.show()

    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        win.load_image(src_path)

    doc = win.document()
    assert doc is not None
    assert doc.width == 32 and doc.height == 24
    assert win.size_info_label.text() == "32 × 24 px"
    assert win.sha_info_label.text() == doc.source_sha256[:12]
    assert win.crop_panel.enable_crop_checkbox.isChecked() is False

    # Hover updates status bar with exact unpremultiplied RGBA
    left, top, _, _ = win.canvas.mapper.image_rect()
    scale = win.canvas.mapper.effective_scale()
    hover_pt = QPointF(left + 12.5 * scale, top + 10.5 * scale).toPoint()
    qtbot.mouseMove(win.canvas, hover_pt)
    assert win.status_coord_label.text() == "X: 12, Y: 10"
    assert win.status_rgba_label.text() == "RGBA(200, 100, 50, 80)"

    # Toggle preview backgrounds including vivid green CUSTOM — must NOT affect export
    win.set_preview_background(PreviewBackground.BLACK)
    win.set_preview_background(PreviewBackground.WHITE)
    win.set_preview_background(PreviewBackground.CUSTOM, QColor(0, 255, 0))
    assert win.canvas.preview_background() == PreviewBackground.CUSTOM

    # Uncropped export
    out_dir_full = tmp_path / "out_full"
    full_paths = win.export_image(out_dir_full)
    assert full_paths is not None and len(full_paths) == 1
    with Image.open(full_paths[0]) as exported_full:
        assert exported_full.mode == "RGBA"
        exported_full_arr = np.array(exported_full, dtype=np.uint8)
    np.testing.assert_array_equal(exported_full_arr, src_arr)

    # Canvas drag updates CropPanel bidirectionally
    p1 = QPointF(left + 2.2 * scale, top + 3.4 * scale).toPoint()
    p2 = QPointF(left + 14.8 * scale, top + 15.1 * scale).toPoint()
    qtbot.mousePress(win.canvas, Qt.MouseButton.LeftButton, pos=p1)
    qtbot.mouseMove(win.canvas, p2)
    qtbot.mouseRelease(win.canvas, Qt.MouseButton.LeftButton, pos=p2)
    assert win.crop_panel.enable_crop_checkbox.isChecked() is True
    drag_rect = win.crop_panel.current_crop_rect()
    assert drag_rect is not None

    # Numeric invalid input blocks export without writing files
    win.crop_panel.w_edit.setText("10.5")
    assert win.crop_panel.is_valid() is False
    out_dir_blocked = tmp_path / "out_blocked"
    assert win.export_image(out_dir_blocked) is None
    assert not out_dir_blocked.exists()

    # Numeric valid crop (including Alpha=0 pixel (1, 1)!) -> exact slice export
    win.crop_panel.x_edit.setText("1")
    win.crop_panel.y_edit.setText("1")
    win.crop_panel.w_edit.setText("16")
    win.crop_panel.h_edit.setText("12")
    assert win.crop_panel.is_valid() is True
    assert win.canvas.crop_rect() == CropRect(1, 1, 16, 12)

    out_dir_crop = tmp_path / "out_crop"
    crop_paths = win.export_image(out_dir_crop)
    assert crop_paths is not None and len(crop_paths) == 1
    with Image.open(crop_paths[0]) as exported_crop:
        assert exported_crop.mode == "RGBA"
        assert exported_crop.size == (16, 12)
        exported_crop_arr = np.array(exported_crop, dtype=np.uint8)

    np.testing.assert_array_equal(exported_crop_arr, src_arr[1:13, 1:17, :])
    # Verify Alpha=0 pixel RGB and non-bleed of custom green (0, 255, 0) preview background
    assert tuple(int(v) for v in exported_crop_arr[0, 0]) == (211, 123, 77, 0)


def test_stale_load_callback_is_rejected(qtbot, tmp_path: Path) -> None:
    slow_path = tmp_path / "slow.png"
    fast_path = tmp_path / "fast.png"
    _write_sample_png(slow_path, 20, 20)
    _write_sample_png(fast_path, 10, 10)

    loader = LocalTestImageIOService(delay_by_name={"slow.png": 0.25, "fast.png": 0.01})
    exporter = LocalTestExportService()
    win = MainWindow(loader=loader, exporter=exporter)
    qtbot.addWidget(win)

    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        win.load_image(slow_path)
        win.load_image(fast_path)

    # Wait long enough for slow.png worker to finish and verify it was rejected as stale
    qtbot.wait(350)
    doc = win.document()
    assert doc is not None
    assert doc.source_path == fast_path
    assert doc.width == 10 and doc.height == 10
    assert win.document_version() == 1


def test_conversion_consent_and_error_handling(qtbot, tmp_path: Path, monkeypatch) -> None:
    cmyk_path = tmp_path / "cmyk.png"
    _write_sample_png(cmyk_path, 12, 12)

    loader = LocalTestImageIOService(require_consent={"cmyk.png"})
    exporter = LocalTestExportService()
    win = MainWindow(loader=loader, exporter=exporter)
    qtbot.addWidget(win)

    # First deny conversion -> emits load_failed, document stays None
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args, **kwargs: QMessageBox.StandardButton.No,
    )
    with qtbot.waitSignal(win.load_failed, timeout=5000):
        win.load_image(cmyk_path)
    assert win.document() is None

    # Next approve conversion -> retries with CONVERT_WITH_CONSENT and succeeds
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args, **kwargs: QMessageBox.StandardButton.Yes,
    )
    with qtbot.waitSignal(win.document_loaded, timeout=5000):
        win.load_image(cmyk_path)
    assert win.document() is not None
    assert loader.calls[-1][1] == UnsupportedFormatPolicy.CONVERT_WITH_CONSENT

    # Generic BgToolError triggers QMessageBox.warning without crashing
    warnings_shown: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, text, *args, **kwargs: warnings_shown.append(f"{title}: {text}")
        or QMessageBox.StandardButton.Ok,
    )

    class _FailingLoader:
        def load(self, path: Path, unsupported_policy: UnsupportedFormatPolicy = UnsupportedFormatPolicy.REJECT) -> ImageDocument:
            raise BgToolError("corrupted file")

    win2 = MainWindow(loader=_FailingLoader(), exporter=exporter)
    qtbot.addWidget(win2)
    with qtbot.waitSignal(win2.load_failed, timeout=5000):
        win2.load_image(cmyk_path)
    assert warnings_shown and "corrupted file" in warnings_shown[0]
