"""GUI tests for v1.1.0 features: DrawingPanel, edge refinement, magic eraser, Ctrl+Z."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from bgtool.core.contracts import EdgeDecontaminationMode
from bgtool.gui.main_window import MainWindow


def test_drawing_panel_defaults_and_controls(qtbot) -> None:
    win = MainWindow()
    qtbot.addWidget(win)

    dp = win.drawing_panel
    assert dp.radius_spin.minimum() == 0.5
    assert dp.radius_spin.singleStep() == 0.5
    assert dp.radius_spin.value() == 2.0
    assert dp.include_in_export() is True

    sp = win.segmentation_panel
    assert sp.edge_choke_spin.value() == 0.0
    assert sp.alpha_cutoff_spin.value() == 0

    sp.decontaminate_checkbox.setChecked(True)
    sp.edge_choke_spin.setValue(1.2)
    sp.alpha_cutoff_spin.setValue(18)
    assert sp.edge_decontamination() == EdgeDecontaminationMode.SEMI_TRANSPARENT_ONLY
    assert win.canvas._edge_choke_px == 1.2
    assert win.canvas._alpha_cutoff == 18


def test_drawing_and_magic_erase_with_ctrl_z(qtbot, tmp_path: Path) -> None:
    rgba = np.full((48, 48, 4), 255, dtype=np.uint8)
    rgba[10:30, 10:30, :3] = (20, 20, 20)
    rgba[14:26, 14:26, :3] = (250, 250, 250)
    src = tmp_path / "test_char.png"
    Image.fromarray(rgba, mode="RGBA").save(src)

    win = MainWindow()
    qtbot.addWidget(win)
    win.load_image(src)
    qtbot.waitUntil(lambda: win.document() is not None, timeout=5000)

    # Test Drawing pen stroke + Ctrl+Z / Ctrl+Y shortcut handlers
    win.drawing_panel.set_tool_mode("draw_pen", emit=True)
    win._on_brush_stroke_started(5.0, 5.0, "draw_pen")
    win._on_brush_stroke_moved(5.0, 5.0, 10.0, 5.0, "draw_pen")
    win._on_brush_stroke_finished(((5.0, 5.0), (10.0, 5.0)), "draw_pen")
    assert win._drawing_layer.has_strokes
    assert win._drawing_layer.can_undo

    win._on_shortcut_undo()
    assert not win._drawing_layer.has_strokes
    win._on_shortcut_redo()
    assert win._drawing_layer.has_strokes

    # Test Magic Eraser on enclosed white hole + Undo
    win.brush_panel.set_brush_mode("magic_erase", emit=True)
    win._on_magic_erase_clicked(18, 18)
    assert win._edit_history.has_manual_edits()
    win._on_shortcut_undo()
    assert not win._edit_history.has_manual_edits()
