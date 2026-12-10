"""Unit tests for v1.1.0 features: edge halo refinement, magic eraser, and drawing layer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from bgtool.core.brush import apply_magic_erase
from bgtool.core.contracts import EdgeDecontaminationMode, ImageDocument, Mask, OutputConfig
from bgtool.core.drawing import DrawingStyle, DrawingTool, composite_rgba_over
from bgtool.core.matting import apply_edge_refinement
from bgtool.io.exporter import PngExporter
from bgtool.services.drawing_layer import DrawingLayerService


def _make_doc(tmp_path: Path, rgba: np.ndarray) -> ImageDocument:
    src = tmp_path / "sample.png"
    Image.fromarray(rgba, mode="RGBA").save(src)
    return ImageDocument(
        document_id="doc-1",
        version=1,
        source_path=src,
        source_sha256="0" * 64,
        width=rgba.shape[1],
        height=rgba.shape[0],
        rgba=rgba,
        original_alpha=rgba[:, :, 3].copy(),
        had_alpha=True,
        color_mode="RGBA",
    )


def test_apply_edge_refinement_defaults_preserve_bit_exact() -> None:
    rgba = np.full((32, 32, 4), 255, dtype=np.uint8)
    rgba[8:24, 8:24, :3] = (30, 40, 50)
    alpha = np.zeros((32, 32), dtype=np.uint8)
    alpha[8:24, 8:24] = 255
    alpha[7:25, 7:25] = np.maximum(alpha[7:25, 7:25], 20)

    out_rgba, out_alpha = apply_edge_refinement(
        rgba,
        alpha,
        edge_decontamination=EdgeDecontaminationMode.OFF,
        edge_choke_px=0.0,
        alpha_cutoff=0,
    )
    assert np.array_equal(out_alpha, alpha)
    assert np.array_equal(out_rgba[:, :, :3], rgba[:, :, :3])


def test_apply_edge_refinement_choke_cutoff_and_defringe() -> None:
    rgba = np.full((40, 40, 4), 255, dtype=np.uint8)
    rgba[10:30, 10:30, :3] = (20, 30, 40)
    alpha = np.zeros((40, 40), dtype=np.uint8)
    alpha[10:30, 10:30] = 255
    alpha[9:31, 9:31] = np.maximum(alpha[9:31, 9:31], 250)  # bright anti-aliased rim
    alpha[8:32, 8:32] = np.maximum(alpha[8:32, 8:32], 15)  # faint white fog

    out_rgba, out_alpha = apply_edge_refinement(
        rgba,
        alpha,
        edge_decontamination=EdgeDecontaminationMode.SEMI_TRANSPARENT_ONLY,
        edge_choke_px=1.0,
        alpha_cutoff=20,
        defringe_strength=1.0,
    )
    # Fog < 20 removed, outer rim choked inward, solid interior preserved bit-identically.
    assert out_alpha[8, 8] == 0
    assert out_alpha[9, 9] == 0
    assert out_alpha[20, 20] == 255
    assert tuple(out_rgba[20, 20, :3]) == (20, 30, 40)


def test_magic_erase_removes_enclosed_hole_without_touching_white_shirt() -> None:
    rgba = np.full((60, 60, 4), 255, dtype=np.uint8)
    # Dark hair/outline ring around enclosed white hole at [10:25, 10:25]
    rgba[8:27, 8:27, :3] = (30, 25, 25)
    rgba[11:24, 11:24, :3] = (252, 252, 252)  # enclosed white hole
    # Separate white shirt area at [35:55, 15:45]
    rgba[35:55, 15:45, :3] = (254, 254, 254)
    alpha = np.full((60, 60), 255, dtype=np.uint8)

    updated, dirty = apply_magic_erase(rgba, alpha, 15, 15, tolerance_de=12.0)
    assert dirty is not None
    assert updated[15, 15] == 0
    assert updated[35, 30] == 255  # white shirt untouched!
    assert updated[9, 15] == 255  # dark hair untouched!


def test_drawing_layer_tools_undo_redo_and_export(tmp_path: Path) -> None:
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[10:54, 10:54] = (240, 240, 240, 255)
    doc = _make_doc(tmp_path, rgba)

    svc = DrawingLayerService()
    svc.reset_for_document(doc)

    # Minimum radius 0.5 px stroke on transparent area
    style = DrawingStyle(color=(255, 0, 0), radius=0.5, opacity=1.0)
    cmd1 = svc.apply_stroke([(2.0, 2.0), (10.0, 2.0)], style)
    assert cmd1 is not None
    assert svc.get_layer_rgba()[2, 5, 3] > 0

    # Rectangle + Paint bucket inside rectangle
    rect_style = DrawingStyle(color=(0, 0, 255), radius=1.0, opacity=1.0, filled=False)
    svc.apply_shape((20.0, 20.0), (40.0, 40.0), DrawingTool.RECTANGLE, rect_style)
    bucket_style = DrawingStyle(color=(0, 255, 0), radius=2.0, opacity=1.0, tolerance=10.0)
    ref = composite_rgba_over(doc.rgba, svc.get_layer_rgba())
    svc.apply_bucket(30, 30, bucket_style, reference_rgba=ref)
    assert tuple(svc.get_layer_rgba()[30, 30, :3]) == (0, 255, 0)

    # Text tool
    text_cmd = svc.apply_text(4, 45, "Hi", DrawingStyle(color=(0, 0, 0), font_size=14))
    assert text_cmd is not None

    # Undo/Redo
    assert svc.can_undo
    svc.undo()
    assert svc.can_redo
    svc.redo()

    # Export with and without drawing layer
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    exporter = PngExporter()
    mask = Mask(data=doc.original_alpha, source="test")

    p_with, _ = exporter.export(
        doc,
        mask,
        OutputConfig(output_dir=out_dir, include_drawing_layer=True),
        drawing_overlay=svc.get_layer_rgba(),
    )
    arr_with = np.asarray(Image.open(p_with[0]), dtype=np.uint8)
    assert tuple(arr_with[30, 30, :3]) == (0, 255, 0)

    p_without, _ = exporter.export(
        doc,
        mask,
        OutputConfig(output_dir=out_dir, include_drawing_layer=False),
        drawing_overlay=svc.get_layer_rgba(),
    )
    arr_without = np.asarray(Image.open(p_without[0]), dtype=np.uint8)
    assert tuple(arr_without[30, 30, :3]) == (240, 240, 240)
