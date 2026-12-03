"""Unit tests for bgtool.io.naming and bgtool.io.exporter (T01, T14, T15, T18, T19, T20, T31)."""

from __future__ import annotations

import hashlib
import os
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageCms

from bgtool.core.contracts import (
    BgToolError,
    CropRect,
    EdgeDecontaminationMode,
    ExportService,
    ImageDocument,
    InvalidCropError,
    Mask,
    OutputConfig,
)
from bgtool.io.exporter import PngExporter
from bgtool.io.image_loader import PillowImageLoader
from bgtool.io.naming import (
    build_bgremoved_filename,
    build_crop_filename,
    build_object_filename,
    build_output_filename,
    resolve_non_conflicting_path,
)


def _extract_idat_bytes(png_bytes: bytes) -> bytes:
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    idat = bytearray()
    while pos < len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        chunk_type = png_bytes[pos + 4 : pos + 8]
        chunk_data = png_bytes[pos + 8 : pos + 8 + length]
        if chunk_type == b"IDAT":
            idat.extend(chunk_data)
        pos += 12 + length
    return bytes(idat)


def _make_sample_document(
    source_path: Path,
    rgba: np.ndarray,
    icc_profile: bytes | None = None,
) -> ImageDocument:
    h, w, _ = rgba.shape
    return ImageDocument(
        document_id="doc-test",
        version=1,
        source_path=source_path,
        source_sha256="a" * 64,
        width=w,
        height=h,
        rgba=rgba,
        original_alpha=rgba[:, :, 3].copy(),
        had_alpha=True,
        color_mode="RGBA",
        icc_profile=icc_profile,
        exif_normalized=True,
    )


def test_exporter_implements_protocol() -> None:
    assert isinstance(PngExporter(), ExportService)


def test_naming_builders() -> None:
    src = Path("C:/images/中文 照片.jpg")
    assert build_output_filename(src, "_export") == "中文 照片_export.png"
    assert build_output_filename(src, "_custom", ext="webp") == "中文 照片_custom.webp"
    assert build_bgremoved_filename(src) == "中文 照片_bgremoved.png"
    assert build_object_filename(src, 0) == "中文 照片_obj000.png"
    assert build_object_filename(src, 12) == "中文 照片_obj012.png"

    rect = CropRect(x=10, y=20, width=300, height=400)
    assert build_crop_filename(src, rect, bg_removed=False) == "中文 照片_crop_10_20_300_400.png"
    assert (
        build_crop_filename(src, rect, bg_removed=True)
        == "中文 照片_bgremoved_crop_10_20_300_400.png"
    )

    with pytest.raises(ValueError):
        build_object_filename(src, -1)


def test_resolve_non_conflicting_path_and_source_protection(tmp_path: Path) -> None:
    out_dir = tmp_path / "輸出 目錄"
    source = out_dir / "photo.png"
    out_dir.mkdir(parents=True)
    source.write_bytes(b"original")

    # Must not collide with source_path even if requested filename == source.name
    first = resolve_non_conflicting_path(out_dir, "photo.png", source_path=source)
    assert first == out_dir / "photo_001.png"
    first.write_bytes(b"existing-1")

    second = resolve_non_conflicting_path(out_dir, "photo.png", source_path=source)
    assert second == out_dir / "photo_002.png"


def test_resolve_non_conflicting_path_long_windows_path(tmp_path: Path) -> None:
    deep_dir = tmp_path / ("a" * 90) / ("b" * 90) / ("中文目錄_" + "c" * 70)
    resolved = resolve_non_conflicting_path(deep_dir, "測試 輸出_bgremoved.png")
    assert resolved.name == "測試 輸出_bgremoved.png"
    assert resolved.parent == deep_dir


def test_export_uncompressed_zlib_stored_block_and_strict_rgb_preservation(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    rgba = rng.integers(0, 256, size=(10, 12, 4), dtype=np.uint8)
    # Mix opaque, semi-transparent, and zero original alpha
    rgba[:, :, 3] = 255
    rgba[0, 0, 3] = 64
    rgba[1, 1, 3] = 0

    src_path = tmp_path / "input.png"
    Image.fromarray(rgba, mode="RGBA").save(src_path, format="PNG")
    doc = PillowImageLoader().load(src_path)

    mask_data = np.full((10, 12), 200, dtype=np.uint8)
    mask_data[:5, :] = 0  # Zeroed alpha region must still keep exact original RGB!
    mask_data[6, 6] = 255
    mask = Mask(data=mask_data, source="test-model")

    out_dir = tmp_path / "exports"
    config = OutputConfig(
        output_dir=out_dir,
        edge_decontamination=EdgeDecontaminationMode.OFF,
    )

    paths, manifest = PngExporter().export(doc, mask, config)
    assert manifest is None
    assert len(paths) == 1
    out_path = paths[0]
    assert out_path == out_dir / "input_bgremoved.png"

    raw_bytes = out_path.read_bytes()
    idat = _extract_idat_bytes(raw_bytes)
    # zlib CMF=0x78 (deflate 32K window), FLG=0x01 (FLEVEL=0 fastest/uncompressed, FCHECK ok)
    assert idat[0] == 0x78
    assert idat[1] == 0x01
    # First deflate block header bits 1..2 == BTYPE=00 (stored / uncompressed)
    btype = (idat[2] >> 1) & 0x03
    assert btype == 0

    with Image.open(out_path) as reloaded:
        assert reloaded.mode == "RGBA"
        assert reloaded.size == (12, 10)
        out_arr = np.asarray(reloaded, dtype=np.uint8)

    # All RGB channels (even where Alpha == 0) must match source 100%
    assert np.array_equal(out_arr[:, :, :3], doc.rgba[:, :, :3])
    expected_alpha = np.minimum(mask_data, doc.original_alpha)
    assert np.array_equal(out_arr[:, :, 3], expected_alpha)
    assert out_arr[0, 0, 3] == 0
    assert out_arr[6, 6, 3] == 255


def test_export_pixel_exact_crop_and_invalid_crop_rejected_early(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    rgba = rng.integers(0, 256, size=(15, 20, 4), dtype=np.uint8)
    doc = _make_sample_document(tmp_path / "crop_src.png", rgba)
    exporter = PngExporter()

    # Invalid crop must fail BEFORE creating output_dir or temp files
    bad_out = tmp_path / "should_not_exist"
    with pytest.raises(InvalidCropError):
        exporter.export(
            doc,
            None,
            OutputConfig(output_dir=bad_out, crop_rect=CropRect(x=15, y=0, width=6, height=5)),
        )
    assert not bad_out.exists()

    # Crop only (mask=None)
    rect = CropRect(x=3, y=4, width=8, height=6)
    out_dir = tmp_path / "crop_out"
    paths_crop, _ = exporter.export(doc, None, OutputConfig(output_dir=out_dir, crop_rect=rect))
    assert paths_crop[0] == out_dir / "crop_src_crop_3_4_8_6.png"
    with Image.open(paths_crop[0]) as im_crop:
        assert np.array_equal(np.asarray(im_crop, dtype=np.uint8), rgba[4:10, 3:11, :])

    # Crop + bgremoved
    mask = Mask(data=np.full((15, 20), 128, dtype=np.uint8), source="test")
    paths_both, _ = exporter.export(doc, mask, OutputConfig(output_dir=out_dir, crop_rect=rect))
    assert paths_both[0] == out_dir / "crop_src_bgremoved_crop_3_4_8_6.png"
    with Image.open(paths_both[0]) as im_both:
        arr_both = np.asarray(im_both, dtype=np.uint8)
        assert arr_both.shape == (6, 8, 4)
        assert np.array_equal(arr_both[:, :, :3], rgba[4:10, 3:11, :3])
        assert np.array_equal(arr_both[:, :, 3], np.minimum(128, rgba[4:10, 3:11, 3]))


def test_export_preserves_icc_profile_and_strips_sensitive_exif(tmp_path: Path) -> None:
    srgb_profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    rgb = np.full((8, 8, 3), 99, dtype=np.uint8)
    src_im = Image.fromarray(rgb, mode="RGB")
    exif = src_im.getexif()
    exif[271] = "SecretCameraMake"
    exif[272] = "SecretCameraModel"
    exif[274] = 6  # Orientation
    exif[34853] = {1: "N", 2: (25.0, 2.0, 3.0)}  # GPSInfo

    src_path = tmp_path / "sensitive.jpg"
    src_im.save(src_path, format="JPEG", exif=exif.tobytes(), icc_profile=srgb_profile)

    doc = PillowImageLoader().load(src_path)
    out_paths, _ = PngExporter().export(doc, None, OutputConfig(output_dir=tmp_path / "out"))

    with Image.open(out_paths[0]) as exported:
        assert exported.info.get("icc_profile") == srgb_profile
        exported_exif = exported.getexif()
        assert 271 not in exported_exif
        assert 272 not in exported_exif
        assert 274 not in exported_exif
        assert 34853 not in exported_exif


def test_same_name_from_different_dirs_never_overwrite_and_source_unmodified(tmp_path: Path) -> None:
    dir_a = tmp_path / "資料夾 A"
    dir_b = tmp_path / "資料夾 B"
    dir_a.mkdir()
    dir_b.mkdir()

    src_a = dir_a / "產品照.png"
    src_b = dir_b / "產品照.png"
    Image.new("RGBA", (6, 6), (255, 0, 0, 255)).save(src_a, format="PNG")
    Image.new("RGBA", (6, 6), (0, 255, 0, 255)).save(src_b, format="PNG")

    sha_a = hashlib.sha256(src_a.read_bytes()).hexdigest()
    sha_b = hashlib.sha256(src_b.read_bytes()).hexdigest()

    loader = PillowImageLoader()
    exporter = PngExporter()
    out_dir = tmp_path / "同目錄 輸出"

    doc_a = loader.load(src_a)
    doc_b = loader.load(src_b)
    mask = Mask(data=np.full((6, 6), 255, dtype=np.uint8), source="m")

    out_a, _ = exporter.export(doc_a, mask, OutputConfig(output_dir=out_dir))
    out_b, _ = exporter.export(doc_b, mask, OutputConfig(output_dir=out_dir))

    assert out_a[0] == out_dir / "產品照_bgremoved.png"
    assert out_b[0] == out_dir / "產品照_bgremoved_001.png"
    assert out_a[0] != out_b[0]
    assert np.asarray(Image.open(out_a[0]))[0, 0, 0] == 255
    assert np.asarray(Image.open(out_b[0]))[0, 0, 1] == 255

    # Source files remain untouched
    assert hashlib.sha256(src_a.read_bytes()).hexdigest() == sha_a
    assert hashlib.sha256(src_b.read_bytes()).hexdigest() == sha_b


def test_temp_file_cleanup_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rgba = np.full((8, 8, 4), 180, dtype=np.uint8)
    doc = _make_sample_document(tmp_path / "fail_case.png", rgba)
    out_dir = tmp_path / "out_fail"
    exporter = PngExporter()

    def boom_replace(src: object, dst: object) -> None:
        raise OSError("Simulated atomic rename failure")

    monkeypatch.setattr(os, "replace", boom_replace)

    with pytest.raises(OSError, match="Simulated atomic rename failure"):
        exporter.export(doc, None, OutputConfig(output_dir=out_dir))

    leftovers = list(out_dir.glob("*"))
    assert leftovers == []


def test_insufficient_disk_space_raises_before_creating_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rgba = np.full((10, 10, 4), 200, dtype=np.uint8)
    doc = _make_sample_document(tmp_path / "disk_test.png", rgba)
    out_dir = tmp_path / "new_output_dir"

    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _path: shutil._ntuple_diskusage(total=10_000_000, used=9_999_900, free=100),
    )

    with pytest.raises(BgToolError) as exc_info:
        PngExporter().export(doc, None, OutputConfig(output_dir=out_dir))

    assert exc_info.value.error_code == "INSUFFICIENT_DISK_SPACE"
    assert not out_dir.exists()


def test_mask_shape_mismatch_and_verification_failure_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rgba = np.full((8, 10, 4), 200, dtype=np.uint8)
    doc = _make_sample_document(tmp_path / "verify_test.png", rgba)
    out_dir = tmp_path / "out_verify"

    bad_mask = Mask(data=np.zeros((4, 5), dtype=np.uint8), source="bad")
    with pytest.raises(ValueError, match="does not match"):
        PngExporter().export(doc, bad_mask, OutputConfig(output_dir=out_dir))
    assert not out_dir.exists()

    monkeypatch.setattr(np, "array_equal", lambda _a, _b: False)
    with pytest.raises(BgToolError) as exc_info:
        PngExporter().export(doc, None, OutputConfig(output_dir=out_dir))
    assert exc_info.value.error_code == "EXPORT_VERIFICATION_FAILED"
    assert list(out_dir.glob("*")) == []


def test_edge_decontamination_semi_transparent_only_vs_off(tmp_path: Path) -> None:
    rgba = np.zeros((12, 12, 4), dtype=np.uint8)
    rgba[:, :5, :] = [0, 255, 0, 255]        # Background green (alpha -> 0)
    rgba[:, 5, :] = [128, 128, 0, 255]       # Contaminated boundary (0 < alpha < 255)
    rgba[:, 6:, :] = [255, 0, 0, 255]        # Foreground red (alpha -> 255)

    doc = _make_sample_document(tmp_path / "decontam.png", rgba)
    doc_rgba_snapshot = doc.rgba.copy()
    assert doc.rgba.flags.writeable is False

    mask_arr = np.zeros((12, 12), dtype=np.uint8)
    mask_arr[:, 5] = 128
    mask_arr[:, 6:] = 255
    mask = Mask(data=mask_arr, source="matting")

    exporter = PngExporter()
    out_dir = tmp_path / "decontam_out"

    # Mode: SEMI_TRANSPARENT_ONLY
    paths_on, _ = exporter.export(
        doc,
        mask,
        OutputConfig(
            output_dir=out_dir,
            edge_decontamination=EdgeDecontaminationMode.SEMI_TRANSPARENT_ONLY,
        ),
    )
    with Image.open(paths_on[0]) as im_on:
        arr_on = np.asarray(im_on, dtype=np.uint8)

    assert np.array_equal(arr_on[:, :, 3], mask_arr)
    # Opaque (alpha == 255) and fully transparent (alpha == 0) RGB must stay bit-identical
    assert np.array_equal(arr_on[:, 6:, :3], doc_rgba_snapshot[:, 6:, :3])
    assert np.array_equal(arr_on[:, :5, :3], doc_rgba_snapshot[:, :5, :3])
    # Semi-transparent boundary (0 < alpha < 255) must have background green bleed reduced toward red
    assert not np.array_equal(arr_on[:, 5, :3], doc_rgba_snapshot[:, 5, :3])
    assert np.all(arr_on[:, 5, 0] > 200)
    assert np.all(arr_on[:, 5, 1] < 50)

    # Mode: OFF must keep ALL RGB pixels 100% bit-identical across the entire image
    paths_off, _ = exporter.export(
        doc,
        mask,
        OutputConfig(
            output_dir=out_dir,
            edge_decontamination=EdgeDecontaminationMode.OFF,
        ),
    )
    with Image.open(paths_off[0]) as im_off:
        arr_off = np.asarray(im_off, dtype=np.uint8)

    assert np.array_equal(arr_off[:, :, :3], doc_rgba_snapshot[:, :, :3])
    assert np.array_equal(arr_off[:, :, 3], mask_arr)
    # Document pixels in memory remain completely untouched
    assert np.array_equal(doc.rgba, doc_rgba_snapshot)


