"""Unit tests for bgtool.io.image_loader (T13, T14, T18, T19, T20, T27, T29, T31)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageCms, ImageOps

from bgtool.core.contracts import (
    ImageIOService,
    UnsupportedFormatError,
    UnsupportedFormatPolicy,
    WarningLevel,
)
from bgtool.io.image_loader import PillowImageLoader


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_loader_implements_protocol() -> None:
    loader = PillowImageLoader()
    assert isinstance(loader, ImageIOService)


def test_load_supported_formats_and_preserve_source_sha256(tmp_path: Path) -> None:
    loader = PillowImageLoader()
    rng = np.random.default_rng(42)
    rgb = rng.integers(0, 256, size=(12, 16, 3), dtype=np.uint8)
    rgba = np.dstack([rgb, np.full((12, 16), 200, dtype=np.uint8)])

    png_path = tmp_path / "sample.png"
    Image.fromarray(rgba, mode="RGBA").save(png_path, format="PNG")
    expected_sha = _sha256_bytes(png_path)
    before_bytes = png_path.read_bytes()

    doc = loader.load(png_path)

    assert doc.source_path == png_path
    assert doc.source_sha256 == expected_sha
    assert png_path.read_bytes() == before_bytes
    assert doc.width == 16
    assert doc.height == 12
    assert doc.had_alpha is True
    assert doc.color_mode == "RGBA"
    assert doc.exif_normalized is True
    assert doc.rgba.dtype == np.uint8
    assert doc.rgba.flags.c_contiguous is True
    assert doc.rgba.flags.writeable is False
    assert doc.original_alpha.flags.writeable is False
    assert np.array_equal(doc.rgba, rgba)
    assert np.array_equal(doc.original_alpha, rgba[:, :, 3])

    for ext, fmt in [(".jpg", "JPEG"), (".webp", "WEBP"), (".bmp", "BMP"), (".tif", "TIFF")]:
        p = tmp_path / f"sample{ext}"
        Image.fromarray(rgb, mode="RGB").save(p, format=fmt)
        d = loader.load(p)
        assert d.width == 16
        assert d.height == 12
        assert d.had_alpha is False
        assert np.all(d.original_alpha == 255)


def test_load_palette_png_with_transparency_marks_had_alpha(tmp_path: Path) -> None:
    rgba = np.zeros((8, 8, 4), dtype=np.uint8)
    rgba[:4, :, :] = [255, 0, 0, 255]
    rgba[4:, :, :] = [0, 0, 0, 0]
    p_im = Image.fromarray(rgba, mode="RGBA").convert("P", palette=Image.ADAPTIVE)
    p_path = tmp_path / "palette_trans.png"
    p_im.save(p_path, format="PNG", transparency=0)

    doc = PillowImageLoader().load(p_path)
    assert doc.had_alpha is True
    assert doc.color_mode == "P"


def test_exif_orientation_6_lossless_transpose(tmp_path: Path) -> None:
    # 6x3 landscape pixels; orientation 6 rotates 90 deg CW -> 3x6 portrait.
    arr = np.zeros((3, 6, 3), dtype=np.uint8)
    arr[0, 0] = [255, 0, 0]
    arr[2, 5] = [0, 255, 0]

    im = Image.fromarray(arr, mode="RGB")
    exif = im.getexif()
    exif[274] = 6  # Rotate 90 CW

    jpg_path = tmp_path / "rotated.jpg"
    im.save(jpg_path, format="JPEG", quality=100, subsampling=0, exif=exif.tobytes())

    with Image.open(jpg_path) as raw_im:
        expected = np.asarray(ImageOps.exif_transpose(raw_im).convert("RGBA"), dtype=np.uint8)

    doc = PillowImageLoader().load(jpg_path)
    assert doc.exif_normalized is True
    assert (doc.width, doc.height) == (3, 6)
    assert np.array_equal(doc.rgba, expected)


def test_icc_profile_preserved_on_load(tmp_path: Path) -> None:
    srgb_profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    rgb = np.full((6, 6, 3), 120, dtype=np.uint8)
    path = tmp_path / "with_icc.png"
    Image.fromarray(rgb, mode="RGB").save(path, format="PNG", icc_profile=srgb_profile)

    doc = PillowImageLoader().load(path)
    assert doc.icc_profile == srgb_profile


@pytest.mark.parametrize(
    "ext",
    [".gif", ".svg", ".raw", ".cr2", ".nef", ".arw", ".dng", ".orf", ".rw2", ".heic", ".avif", ".txt"],
)
def test_rejects_unsupported_extensions(tmp_path: Path, ext: str) -> None:
    bad_path = tmp_path / f"sample{ext}"
    bad_path.write_bytes(b"placeholder-bytes")
    with pytest.raises(UnsupportedFormatError):
        PillowImageLoader().load(bad_path)


def test_rejects_disguised_gif_with_png_extension(tmp_path: Path) -> None:
    disguised = tmp_path / "actually_gif.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(disguised, format="GIF")
    with pytest.raises(UnsupportedFormatError):
        PillowImageLoader().load(disguised)


def test_rejects_animated_webp_and_multipage_tiff(tmp_path: Path) -> None:
    loader = PillowImageLoader()

    f1 = Image.new("RGBA", (8, 8), (255, 0, 0, 255))
    f2 = Image.new("RGBA", (8, 8), (0, 255, 0, 255))

    webp_path = tmp_path / "anim.webp"
    f1.save(webp_path, format="WEBP", save_all=True, append_images=[f2], duration=100)
    with pytest.raises(UnsupportedFormatError):
        loader.load(webp_path)

    tiff_path = tmp_path / "multi.tiff"
    f1.convert("RGB").save(tiff_path, format="TIFF", save_all=True, append_images=[f2.convert("RGB")])
    with pytest.raises(UnsupportedFormatError):
        loader.load(tiff_path)


def test_16bit_and_cmyk_policy_handling(tmp_path: Path) -> None:
    loader = PillowImageLoader()

    # 16-bit grayscale PNG
    arr16 = np.array([[0, 32768], [16384, 65535]], dtype=np.uint16)
    png16_path = tmp_path / "gray16.png"
    Image.fromarray(arr16).save(png16_path, format="PNG")

    for policy in (UnsupportedFormatPolicy.REJECT, UnsupportedFormatPolicy.ASK_USER):
        with pytest.raises(UnsupportedFormatError, match="CONVERSION_REQUIRED"):
            loader.load(png16_path, unsupported_policy=policy)

    doc16 = loader.load(png16_path, unsupported_policy=UnsupportedFormatPolicy.CONVERT_WITH_CONSENT)
    assert doc16.rgba.dtype == np.uint8
    assert doc16.rgba[0, 0, 0] == 0
    assert doc16.rgba[0, 1, 0] in (127, 128)
    assert doc16.rgba[1, 1, 0] == 255
    assert any(
        w.code == "CONVERSION_APPLIED" and w.level == WarningLevel.WARNING for w in doc16.warnings
    )

    # 16-bit RGB PNG (Pillow exposes RGB mode with ;16B tile rawmode)
    rgb16 = np.full((4, 4, 3), 65535, dtype=np.uint16)
    ok, enc = cv2.imencode(".png", rgb16)
    assert ok
    rgb16_path = tmp_path / "rgb16.png"
    rgb16_path.write_bytes(enc.tobytes())
    with pytest.raises(UnsupportedFormatError, match="CONVERSION_REQUIRED"):
        loader.load(rgb16_path, unsupported_policy=UnsupportedFormatPolicy.REJECT)
    doc_rgb16 = loader.load(rgb16_path, unsupported_policy=UnsupportedFormatPolicy.CONVERT_WITH_CONSENT)
    assert doc_rgb16.rgba.dtype == np.uint8
    assert np.all(doc_rgb16.rgba[:, :, :3] == 255)
    assert any(w.code == "CONVERSION_APPLIED" for w in doc_rgb16.warnings)

    # CMYK JPEG
    cmyk_path = tmp_path / "cmyk.jpg"
    Image.new("CMYK", (6, 6), (0, 255, 255, 0)).save(cmyk_path, format="JPEG")
    with pytest.raises(UnsupportedFormatError, match="CONVERSION_REQUIRED"):
        loader.load(cmyk_path, unsupported_policy=UnsupportedFormatPolicy.ASK_USER)

    doc_cmyk = loader.load(cmyk_path, unsupported_policy=UnsupportedFormatPolicy.CONVERT_WITH_CONSENT)
    assert doc_cmyk.color_mode == "CMYK"
    assert doc_cmyk.rgba.shape == (6, 6, 4)
    assert any(w.code == "CONVERSION_APPLIED" for w in doc_cmyk.warnings)


def test_max_pixels_rejection_without_downscale(tmp_path: Path) -> None:
    loader = PillowImageLoader(max_pixels=100)

    ok_path = tmp_path / "ok_10x10.png"
    Image.new("RGB", (10, 10), (1, 2, 3)).save(ok_path, format="PNG")
    doc = loader.load(ok_path)
    assert (doc.width, doc.height) == (10, 10)

    too_big_path = tmp_path / "big_20x20.png"
    Image.new("RGB", (20, 20), (1, 2, 3)).save(too_big_path, format="PNG")
    with pytest.raises(UnsupportedFormatError):
        loader.load(too_big_path)


def test_unicode_chinese_space_paths_and_errors(tmp_path: Path) -> None:
    loader = PillowImageLoader()
    unicode_dir = tmp_path / "中文 資料夾 (測試)"
    unicode_dir.mkdir(parents=True)
    img_path = unicode_dir / "去背 原圖 01.png"
    Image.new("RGB", (5, 7), (40, 80, 120)).save(img_path, format="PNG")

    doc = loader.load(img_path)
    assert doc.source_path == img_path
    assert (doc.width, doc.height) == (5, 7)

    with pytest.raises(FileNotFoundError):
        loader.load(unicode_dir / "不存在.png")

    corrupt_path = unicode_dir / "corrupt.png"
    corrupt_path.write_bytes(b"not a valid png payload")
    with pytest.raises(UnsupportedFormatError):
        loader.load(corrupt_path)
