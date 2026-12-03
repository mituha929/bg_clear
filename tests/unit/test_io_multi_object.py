"""Unit tests for multi-object Modes A/B/C/D export and manifest (T09, T10, T11)."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from bgtool.core.contracts import (
    BgToolError,
    CropRect,
    EdgeDecontaminationMode,
    ImageDocument,
    InvalidCropError,
    Mask,
    MultiObjectOutputMode,
    ObjectInstance,
    OutputConfig,
)
from bgtool.io.exporter import PngExporter
from bgtool.io.image_loader import PillowImageLoader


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


def _make_doc(
    source_path: Path,
    rgba: np.ndarray,
    sha256: str = "b" * 64,
) -> ImageDocument:
    h, w, _ = rgba.shape
    return ImageDocument(
        document_id="doc-multi",
        version=1,
        source_path=source_path,
        source_sha256=sha256,
        width=w,
        height=h,
        rgba=rgba,
        original_alpha=rgba[:, :, 3].copy(),
        had_alpha=True,
        color_mode="RGBA",
        icc_profile=None,
        exif_normalized=True,
    )


def _make_instance(
    instance_id: str,
    name: str,
    alpha: np.ndarray,
    selected: bool = True,
    source_model: str = "test-seg",
) -> ObjectInstance:
    ys, xs = np.where(alpha > 0)
    bbox = CropRect(
        x=int(xs.min()),
        y=int(ys.min()),
        width=int(xs.max() - xs.min() + 1),
        height=int(ys.max() - ys.min() + 1),
    )
    return ObjectInstance(
        instance_id=instance_id,
        name=name,
        bbox=bbox,
        mask=Mask(data=alpha.astype(np.uint8, copy=False), source=source_model),
        source_model=source_model,
        selected=selected,
    )


def test_t09_keep_selected_and_keep_all_merge_fractional_alpha_and_preserve_rgb(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(109)
    rgba = rng.integers(0, 256, size=(20, 24, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    # Cap original_alpha below 255 on a strip to verify ceiling enforcement
    rgba[2:18, 6:10, 3] = 140
    doc = _make_doc(tmp_path / "scene.png", rgba)

    m1 = np.zeros((20, 24), dtype=np.uint8)
    m1[2:10, 2:10] = 180
    m1[4:8, 4:8] = 255

    m2 = np.zeros((20, 24), dtype=np.uint8)
    m2[4:12, 6:14] = 200  # Overlaps m1 in [4:10, 6:10]

    m3 = np.zeros((20, 24), dtype=np.uint8)
    m3[12:18, 14:22] = 230  # Unselected

    instances = (
        _make_instance("obj-1", "一號物件", m1, selected=True),
        _make_instance("obj-2", "二號物件", m2, selected=True),
        _make_instance("obj-3", "三號物件", m3, selected=False),
    )

    exporter = PngExporter()
    out_dir = tmp_path / "out_t09"

    # Mode B: KEEP_SELECTED (only obj-1 & obj-2)
    paths_b, manifest_b = exporter.export(
        doc,
        None,
        OutputConfig(
            output_dir=out_dir,
            multi_object_mode=MultiObjectOutputMode.KEEP_SELECTED,
            edge_decontamination=EdgeDecontaminationMode.OFF,
        ),
        instances=instances,
    )
    assert manifest_b is None
    assert len(paths_b) == 1
    with Image.open(paths_b[0]) as im_b:
        arr_b = np.asarray(im_b, dtype=np.uint8)

    expected_b_alpha = np.minimum(np.maximum(m1, m2), doc.original_alpha)
    assert np.array_equal(arr_b[:, :, :3], doc.rgba[:, :, :3])
    assert np.array_equal(arr_b[:, :, 3], expected_b_alpha)
    assert np.all(arr_b[12:18, 14:22, 3] == 0)  # Unselected obj-3 excluded
    assert np.all(arr_b[4:8, 6:8, 3] == 140)  # Clamped to original_alpha ceiling (140)

    # Mode A: KEEP_ALL (includes obj-3 despite selected=False)
    paths_a, manifest_a = exporter.export(
        doc,
        None,
        OutputConfig(
            output_dir=out_dir,
            multi_object_mode=MultiObjectOutputMode.KEEP_ALL,
            edge_decontamination=EdgeDecontaminationMode.OFF,
        ),
        instances=instances,
    )
    assert manifest_a is None
    with Image.open(paths_a[0]) as im_a:
        arr_a = np.asarray(im_a, dtype=np.uint8)

    expected_a_alpha = np.minimum(np.maximum(np.maximum(m1, m2), m3), doc.original_alpha)
    assert np.array_equal(arr_a[:, :, :3], doc.rgba[:, :, :3])
    assert np.array_equal(arr_a[:, :, 3], expected_a_alpha)


def test_t10_export_individual_full_canvas_and_manifest(tmp_path: Path) -> None:
    rng = np.random.default_rng(110)
    rgba = rng.integers(0, 256, size=(16, 20, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    src_path = tmp_path / "產品 合照.png"
    Image.fromarray(rgba, mode="RGBA").save(src_path, format="PNG")
    src_sha_before = hashlib.sha256(src_path.read_bytes()).hexdigest()

    doc = PillowImageLoader().load(src_path)

    m1 = np.zeros((16, 20), dtype=np.uint8)
    m1[2:7, 3:9] = 255
    m2 = np.zeros((16, 20), dtype=np.uint8)
    m2[8:14, 10:18] = 190
    m3 = np.zeros((16, 20), dtype=np.uint8)
    m3[1:4, 15:18] = 255  # Unselected

    instances = (
        _make_instance("id-a", "杯子", m1, selected=True, source_model="birefnet"),
        _make_instance("id-b", "盤子", m2, selected=False, source_model="birefnet"),
        _make_instance("id-c", "湯匙", m3, selected=True, source_model="sam2"),
    )
    # Flip selection so cup & plate selected, spoon unselected
    instances = (
        instances[0],
        _make_instance("id-b", "盤子", m2, selected=True, source_model="birefnet"),
        _make_instance("id-c", "湯匙", m3, selected=False, source_model="sam2"),
    )

    out_dir = tmp_path / "individual_full"
    cfg = OutputConfig(
        output_dir=out_dir,
        multi_object_mode=MultiObjectOutputMode.EXPORT_INDIVIDUAL,
        tight_crop_objects=False,
        edge_decontamination=EdgeDecontaminationMode.OFF,
        write_manifest=True,
    )

    paths, manifest_path = PngExporter().export(doc, None, cfg, instances=instances)
    assert len(paths) == 2
    assert paths[0] == out_dir / "產品 合照_obj001.png"
    assert paths[1] == out_dir / "產品 合照_obj002.png"
    assert manifest_path == out_dir / "產品 合照_objects_manifest.json"
    assert manifest_path.exists()

    # Check zlib stored block (compress_level=0) & full-canvas pixel accuracy
    for p, expected_mask in zip(paths, (m1, m2), strict=True):
        idat = _extract_idat_bytes(p.read_bytes())
        assert idat[0] == 0x78 and idat[1] == 0x01
        assert ((idat[2] >> 1) & 0x03) == 0
        with Image.open(p) as im:
            assert im.size == (20, 16)
            arr = np.asarray(im, dtype=np.uint8)
        assert np.array_equal(arr[:, :, :3], doc.rgba[:, :, :3])
        assert np.array_equal(arr[:, :, 3], expected_mask)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["source_filename"] == "產品 合照.png"
    assert manifest["source_sha256"] == src_sha_before
    assert manifest["canvas_width"] == 20
    assert manifest["canvas_height"] == 16
    assert manifest["multi_object_mode"] == "export_individual"
    assert manifest["tight_crop_objects"] is False
    assert manifest["crop_padding"] == 0
    assert manifest["edge_decontamination"] == "off"
    assert len(manifest["objects"]) == 2
    assert manifest["objects"][0]["instance_id"] == "id-a"
    assert manifest["objects"][0]["name"] == "杯子"
    assert manifest["objects"][0]["filename"] == "產品 合照_obj001.png"
    assert manifest["objects"][0]["offset_x"] == 0
    assert manifest["objects"][0]["offset_y"] == 0
    assert manifest["objects"][0]["output_width"] == 20
    assert manifest["objects"][0]["output_height"] == 16

    # Source file completely untouched
    assert hashlib.sha256(src_path.read_bytes()).hexdigest() == src_sha_before


def test_t10_tight_crop_padding_and_zero_shift_reconstruction(tmp_path: Path) -> None:
    rng = np.random.default_rng(202)
    rgba = rng.integers(0, 256, size=(24, 30, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    doc = _make_doc(tmp_path / "tight_test.png", rgba)

    # Object 1 near top-left edge so padding=4 clamps at 0
    m1 = np.zeros((24, 30), dtype=np.uint8)
    m1[1:6, 2:8] = 255

    # Object 2 near bottom-right edge so padding=4 clamps at (30, 24)
    m2 = np.zeros((24, 30), dtype=np.uint8)
    m2[18:23, 22:29] = 175

    instances = (
        _make_instance("o1", "左上方", m1, selected=True),
        _make_instance("o2", "右下方", m2, selected=True),
    )

    out_dir = tmp_path / "tight_out"
    cfg = OutputConfig(
        output_dir=out_dir,
        multi_object_mode=MultiObjectOutputMode.EXPORT_INDIVIDUAL,
        tight_crop_objects=True,
        crop_padding=4,
        edge_decontamination=EdgeDecontaminationMode.OFF,
        write_manifest=True,
    )

    paths, manifest_path = PngExporter().export(doc, None, cfg, instances=instances)
    assert manifest_path is not None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Verify exact clamped padded bounding boxes
    obj0, obj1 = manifest["objects"]
    assert (obj0["offset_x"], obj0["offset_y"]) == (0, 0)
    assert (obj0["output_width"], obj0["output_height"]) == (12, 10)  # x: 0..12, y: 0..10
    assert (obj1["offset_x"], obj1["offset_y"]) == (18, 14)  # x: 22-4=18..30, y: 18-4=14..24
    assert (obj1["output_width"], obj1["output_height"]) == (12, 10)

    # Zero-shift canvas reconstruction verification for every object
    for obj_meta, mask_arr in zip(manifest["objects"], (m1, m2), strict=True):
        exported_path = out_dir / obj_meta["filename"]
        with Image.open(exported_path) as im:
            crop_arr = np.asarray(im, dtype=np.uint8)

        ox = obj_meta["offset_x"]
        oy = obj_meta["offset_y"]
        ow = obj_meta["output_width"]
        oh = obj_meta["output_height"]
        assert crop_arr.shape == (oh, ow, 4)

        reconstructed = np.zeros((manifest["canvas_height"], manifest["canvas_width"], 4), dtype=np.uint8)
        reconstructed[oy : oy + oh, ox : ox + ow, :] = crop_arr

        # Inside the pasted region, exact pixel-for-pixel equality with full-canvas masked RGBA
        full_expected = doc.rgba.copy()
        full_expected[:, :, 3] = np.minimum(mask_arr, doc.original_alpha)
        assert np.array_equal(
            reconstructed[oy : oy + oh, ox : ox + ow, :],
            full_expected[oy : oy + oh, ox : ox + ow, :],
        )
        # Reconstructed foreground alpha everywhere on canvas matches full-canvas mask
        assert np.array_equal(reconstructed[:, :, 3], full_expected[:, :, 3])

    # Running export a second time in the same output_dir must never overwrite PNGs or manifest
    paths_2, manifest_path_2 = PngExporter().export(doc, None, cfg, instances=instances)
    assert manifest_path_2 is not None
    assert paths_2[0] == out_dir / "tight_test_obj001_001.png"
    assert paths_2[1] == out_dir / "tight_test_obj002_001.png"
    assert manifest_path_2 == out_dir / "tight_test_objects_manifest_001.json"


def test_t10_individual_edge_cases_and_failure_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rgba = np.full((12, 16, 4), 220, dtype=np.uint8)
    doc = _make_doc(tmp_path / "edge.png", rgba)
    m_valid = np.zeros((12, 16), dtype=np.uint8)
    m_valid[2:6, 3:8] = 255

    inst_unselected = _make_instance("u1", "未選", m_valid, selected=False)
    exporter = PngExporter()

    # Empty selection -> NO_SELECTED_OBJECTS
    with pytest.raises(BgToolError) as exc_none:
        exporter.export(
            doc,
            None,
            OutputConfig(
                output_dir=tmp_path / "err1",
                multi_object_mode=MultiObjectOutputMode.EXPORT_INDIVIDUAL,
            ),
            instances=(inst_unselected,),
        )
    assert exc_none.value.error_code == "NO_SELECTED_OBJECTS"
    assert not (tmp_path / "err1").exists()

    # Invalid crop_padding (negative & bool) -> InvalidCropError
    inst_sel = _make_instance("s1", "已選", m_valid, selected=True)
    for bad_pad in (-1, True):
        with pytest.raises(InvalidCropError):
            exporter.export(
                doc,
                None,
                OutputConfig(
                    output_dir=tmp_path / "err_pad",
                    multi_object_mode=MultiObjectOutputMode.EXPORT_INDIVIDUAL,
                    tight_crop_objects=True,
                    crop_padding=bad_pad,  # type: ignore[arg-type]
                ),
                instances=(inst_sel,),
            )

    # Empty mask after clamping to original_alpha -> EMPTY_OBJECT_MASK before creating dir
    rgba_zero = rgba.copy()
    rgba_zero[2:6, 3:8, 3] = 0
    doc_zero = _make_doc(tmp_path / "edge_zero.png", rgba_zero)
    with pytest.raises(BgToolError) as exc_empty:
        exporter.export(
            doc_zero,
            None,
            OutputConfig(
                output_dir=tmp_path / "err_empty",
                multi_object_mode=MultiObjectOutputMode.EXPORT_INDIVIDUAL,
                tight_crop_objects=True,
            ),
            instances=(inst_sel,),
        )
    assert exc_empty.value.error_code == "EMPTY_OBJECT_MASK"
    assert not (tmp_path / "err_empty").exists()

    # write_manifest=False returns manifest_path=None
    out_nomani = tmp_path / "no_manifest"
    paths_nm, mani_nm = exporter.export(
        doc,
        None,
        OutputConfig(
            output_dir=out_nomani,
            multi_object_mode=MultiObjectOutputMode.EXPORT_INDIVIDUAL,
            write_manifest=False,
        ),
        instances=(inst_sel,),
    )
    assert len(paths_nm) == 1
    assert mani_nm is None
    assert list(out_nomani.glob("*.json")) == []

    # Mid-export os.replace failure cleans up temp files
    out_fail = tmp_path / "mid_fail"
    monkeypatch.setattr(os, "replace", lambda _s, _d: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(OSError, match="boom"):
        exporter.export(
            doc,
            None,
            OutputConfig(
                output_dir=out_fail,
                multi_object_mode=MultiObjectOutputMode.EXPORT_INDIVIDUAL,
            ),
            instances=(inst_sel,),
        )
    assert list(out_fail.glob(".bgtool_tmp_*")) == []


def test_t11_remove_selected_overlap_protection_and_preserve_bg(tmp_path: Path) -> None:
    rng = np.random.default_rng(303)
    rgba = rng.integers(0, 256, size=(18, 22, 4), dtype=np.uint8)
    rgba[:, :, 3] = 220
    doc = _make_doc(tmp_path / "remove_test.png", rgba)

    # Removed object covers [2:10, 2:10]
    m_remove = np.zeros((18, 22), dtype=np.uint8)
    m_remove[2:10, 2:10] = 255

    # Retained object covers [6:14, 6:14], overlapping m_remove on [6:10, 6:10]
    m_keep = np.zeros((18, 22), dtype=np.uint8)
    m_keep[6:14, 6:14] = 210

    instances = (
        _make_instance("rm", "要移除", m_remove, selected=True),
        _make_instance("kp", "保留物件", m_keep, selected=False),
    )

    exporter = PngExporter()
    out_dir = tmp_path / "remove_out"

    # Case 1: preserve_original_bg_on_remove=False (default)
    paths_default, mani_default = exporter.export(
        doc,
        None,
        OutputConfig(
            output_dir=out_dir,
            multi_object_mode=MultiObjectOutputMode.REMOVE_SELECTED,
            preserve_original_bg_on_remove=False,
            edge_decontamination=EdgeDecontaminationMode.OFF,
        ),
        instances=instances,
    )
    assert mani_default is None
    with Image.open(paths_default[0]) as im_def:
        arr_def = np.asarray(im_def, dtype=np.uint8)

    # RGB completely untouched
    assert np.array_equal(arr_def[:, :, :3], doc.rgba[:, :, :3])
    # Non-overlapping part of removed object becomes 0
    assert np.all(arr_def[2:6, 2:6, 3] == 0)
    # Overlapping region [6:10, 6:10] protected by retained object (210, zero notching!)
    assert np.all(arr_def[6:10, 6:10, 3] == 210)
    assert np.all(arr_def[10:14, 10:14, 3] == 210)

    # Case 2: preserve_original_bg_on_remove=True
    paths_bg, mani_bg = exporter.export(
        doc,
        None,
        OutputConfig(
            output_dir=out_dir,
            multi_object_mode=MultiObjectOutputMode.REMOVE_SELECTED,
            preserve_original_bg_on_remove=True,
            edge_decontamination=EdgeDecontaminationMode.OFF,
        ),
        instances=instances,
    )
    assert mani_bg is None
    with Image.open(paths_bg[0]) as im_bg:
        arr_bg = np.asarray(im_bg, dtype=np.uint8)

    # RGB still untouched
    assert np.array_equal(arr_bg[:, :, :3], doc.rgba[:, :, :3])
    # Pure background outside removed object preserves original_alpha (220)
    assert np.all(arr_bg[0:2, 0:2, 3] == 220)
    # Non-overlapping part of removed object attenuated to 0
    assert np.all(arr_bg[2:6, 2:6, 3] == 0)
    # Overlapping part protected by retained object (210)
    assert np.all(arr_bg[6:10, 6:10, 3] == 210)
