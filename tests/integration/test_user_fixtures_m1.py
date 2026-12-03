"""Integration tests for M1 against the user's real fixtures in tests/fixtures/user/."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import Qt

from bgtool.core.contracts import CropRect, OutputConfig
from bgtool.gui.main_window import MainWindow
from bgtool.io import PillowImageLoader, PngExporter


USER_FIXTURES_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "user"
EXPECTED_TEST_HTML_SHA256 = "373f158f14026c4533d7b87c132efb36b19f65b31ecd99bbd56d2260a5b59708"


def _sha256_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_user_images() -> list[Path]:
    if not USER_FIXTURES_DIR.exists():
        return []
    return sorted(
        p
        for p in USER_FIXTURES_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )


USER_IMAGES = _collect_user_images()


@pytest.mark.skipif(not (USER_FIXTURES_DIR / "test.HTML").exists(), reason="user test.HTML not present")
def test_user_test_html_exact_hash() -> None:
    """Verify the user-supplied test.HTML matches Spec v1.1 Section 3 SHA-256."""
    html_path = USER_FIXTURES_DIR / "test.HTML"
    assert html_path.stat().st_size == 10454
    assert _sha256_bytes(html_path) == EXPECTED_TEST_HTML_SHA256


@pytest.mark.skipif(not USER_IMAGES, reason="user fixture images not present")
@pytest.mark.parametrize("img_path", USER_IMAGES, ids=lambda p: str(p.relative_to(USER_FIXTURES_DIR)))
def test_user_image_load_and_lossless_export(img_path: Path, tmp_path: Path) -> None:
    """Load each of the 16 user images, export uncropped + 1x1 crop, verify RGB & SHA-256."""
    before_sha = _sha256_bytes(img_path)
    loader = PillowImageLoader()
    exporter = PngExporter()

    doc = loader.load(img_path)
    assert doc.source_sha256 == before_sha
    assert doc.rgba.flags.writeable is False

    # Verify expected dimensions by bust-up (-B01) vs full-body (-F01..F05) naming
    if "-B" in img_path.stem:
        assert (doc.width, doc.height) == (1856, 2304)
    elif "-F" in img_path.stem:
        assert (doc.width, doc.height) == (1696, 2528)

    out_dir = tmp_path / "out"

    # 1. Uncropped lossless export
    paths_full, _ = exporter.export(doc, None, OutputConfig(output_dir=out_dir))
    assert len(paths_full) == 1
    out_full = paths_full[0]
    with Image.open(out_full) as im_full:
        assert im_full.format == "PNG"
        assert im_full.mode == "RGBA"
        assert im_full.size == (doc.width, doc.height)
        assert np.array_equal(np.asarray(im_full, dtype=np.uint8), doc.rgba)

    # 2. Exact 1x1 bottom-right corner crop (verifies boundary off-by-one fix)
    corner_crop = CropRect(x=doc.width - 1, y=doc.height - 1, width=1, height=1)
    paths_1px, _ = exporter.export(doc, None, OutputConfig(output_dir=out_dir, crop_rect=corner_crop))
    with Image.open(paths_1px[0]) as im_1px:
        assert im_1px.mode == "RGBA"
        assert im_1px.size == (1, 1)
        assert np.array_equal(
            np.asarray(im_1px, dtype=np.uint8),
            doc.rgba[doc.height - 1 : doc.height, doc.width - 1 : doc.width, :],
        )

    # 3. Duplicate export creates non-conflicting path without overwriting
    paths_dup, _ = exporter.export(doc, None, OutputConfig(output_dir=out_dir))
    assert paths_dup[0] != out_full
    assert paths_dup[0].exists() and out_full.exists()

    # Source file byte integrity unchanged
    assert _sha256_bytes(img_path) == before_sha


@pytest.mark.skipif(
    not (USER_FIXTURES_DIR / "YC" / "YC-F01.jpg").exists(),
    reason="YC differential series not present",
)
def test_yc_differential_series_shared_crop_rect(tmp_path: Path) -> None:
    """T17: Apply identical pixel crop rect across YC-F01..YC-F05 character differentials."""
    loader = PillowImageLoader()
    exporter = PngExporter()
    shared_crop = CropRect(x=200, y=100, width=1200, height=2000)
    out_dir = tmp_path / "yc_diff"

    yc_paths = sorted((USER_FIXTURES_DIR / "YC").glob("YC-F*.jpg"))
    assert len(yc_paths) == 5

    for p in yc_paths:
        doc = loader.load(p)
        exported, _ = exporter.export(doc, None, OutputConfig(output_dir=out_dir, crop_rect=shared_crop))
        with Image.open(exported[0]) as im:
            assert im.mode == "RGBA"
            assert im.size == (1200, 2000)
            expected = doc.rgba[100:2100, 200:1400, :]
            assert np.array_equal(np.asarray(im, dtype=np.uint8), expected)


@pytest.mark.skipif(
    not (USER_FIXTURES_DIR / "YC" / "YC-B01.jpg").exists(),
    reason="YC-B01.jpg not present",
)
def test_mainwindow_real_user_image_crop_and_export(qtbot, tmp_path: Path) -> None:
    """End-to-end GUI integration using real PillowImageLoader + PngExporter on YC-B01.jpg."""
    src = USER_FIXTURES_DIR / "YC" / "YC-B01.jpg"
    win = MainWindow()
    qtbot.addWidget(win)
    win.show()

    with qtbot.waitSignal(win.document_loaded, timeout=10000):
        win.load_image(src)

    doc = win.document()
    assert doc is not None
    assert (doc.width, doc.height) == (1856, 2304)

    win.crop_panel.enable_crop_checkbox.setChecked(True)
    win.crop_panel.x_edit.setText("300")
    win.crop_panel.y_edit.setText("150")
    win.crop_panel.w_edit.setText("800")
    win.crop_panel.h_edit.setText("1000")
    assert win.crop_panel.is_valid()

    out_dir = tmp_path / "gui_out"
    exported = win.export_image(output_dir=out_dir)
    assert exported is not None
    with Image.open(exported[0]) as im:
        assert im.mode == "RGBA"
        assert im.size == (800, 1000)
        assert np.array_equal(np.asarray(im, dtype=np.uint8), doc.rgba[150:1150, 300:1100, :])
