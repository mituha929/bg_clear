"""Unit tests for bgtool.services.edit_history (M6-01)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bgtool.core.contracts import (
    BgToolError,
    CropRect,
    ImageDocument,
    Mask,
    ObjectInstance,
)
from bgtool.services import (
    COMPOSITE_TARGET_ID,
    EditCommand,
    EditHistoryService,
    EditTargetType,
)


def _make_doc(
    tmp_path: Path,
    height: int = 12,
    width: int = 16,
    original_alpha: np.ndarray | None = None,
) -> ImageDocument:
    rgba = np.full((height, width, 4), 180, dtype=np.uint8)
    if original_alpha is None:
        alpha = np.full((height, width), 255, dtype=np.uint8)
    else:
        alpha = original_alpha.astype(np.uint8, copy=True)
    rgba[:, :, 3] = alpha
    return ImageDocument(
        document_id="doc-hist",
        version=1,
        source_path=tmp_path / "sample.png",
        source_sha256="c" * 64,
        width=width,
        height=height,
        rgba=rgba,
        original_alpha=alpha,
        had_alpha=True,
        color_mode="RGBA",
    )


def _make_instance(
    instance_id: str,
    alpha: np.ndarray,
    name: str = "物件",
) -> ObjectInstance:
    ys, xs = np.where(alpha > 0)
    bbox = (
        CropRect(
            x=int(xs.min()),
            y=int(ys.min()),
            width=int(xs.max() - xs.min() + 1),
            height=int(ys.max() - ys.min() + 1),
        )
        if ys.size > 0
        else CropRect(x=0, y=0, width=1, height=1)
    )
    return ObjectInstance(
        instance_id=instance_id,
        name=name,
        bbox=bbox,
        mask=Mask(data=alpha.astype(np.uint8, copy=False), source="test"),
        source_model="test",
    )


def test_qt_is_not_imported_by_edit_history() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, bgtool.services.edit_history; "
            "assert not any(m.startswith('PySide6') for m in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_multi_step_undo_redo_and_redo_clear_and_max_history(tmp_path: Path) -> None:
    doc = _make_doc(tmp_path, height=10, width=12)
    base = np.zeros((10, 12), dtype=np.uint8)
    base[2:8, 2:10] = 200

    svc = EditHistoryService(max_history=3)
    svc.reset_for_document(doc, base_composite=base)

    assert svc.has_target(COMPOSITE_TARGET_ID)
    assert not svc.can_undo()
    assert not svc.can_redo()
    assert not svc.has_manual_edits()

    # Step 1
    m1 = svc.get_mask(COMPOSITE_TARGET_ID)
    m1[0:2, 0:3] = 255
    cmd1 = svc.record_mask_change(COMPOSITE_TARGET_ID, m1, label="第一筆")
    assert isinstance(cmd1, EditCommand)
    assert cmd1.dirty_rect == CropRect(x=0, y=0, width=3, height=2)
    assert cmd1.before_patch.flags.writeable is False
    assert cmd1.after_patch.flags.writeable is False

    # No-op returns None and does not push stack
    assert svc.record_mask_change(COMPOSITE_TARGET_ID, m1) is None
    assert svc.undo_count() == 1

    # Step 2
    m2 = svc.get_mask(COMPOSITE_TARGET_ID)
    m2[8:10, 9:12] = 150
    svc.record_mask_change(COMPOSITE_TARGET_ID, m2, label="第二筆")

    # Step 3
    m3 = svc.get_mask(COMPOSITE_TARGET_ID)
    m3[4:6, 4:6] = 0
    svc.record_mask_change(COMPOSITE_TARGET_ID, m3, label="第三筆")

    assert svc.undo_count() == 3
    assert svc.has_manual_edits(COMPOSITE_TARGET_ID)

    # Undo all 3 -> bit-exact restoration back to base
    assert svc.undo() is not None
    assert np.array_equal(svc.get_mask(COMPOSITE_TARGET_ID), m2)
    assert svc.undo() is not None
    assert np.array_equal(svc.get_mask(COMPOSITE_TARGET_ID), m1)
    assert svc.undo() is not None
    assert np.array_equal(svc.get_mask(COMPOSITE_TARGET_ID), base)
    assert svc.undo() is None
    assert not svc.can_undo()
    assert svc.redo_count() == 3
    assert not svc.has_manual_edits()

    # Redo 2 steps, then record new edit -> clears remaining redo stack
    assert svc.redo() is not None
    assert np.array_equal(svc.get_mask(COMPOSITE_TARGET_ID), m1)
    assert svc.redo() is not None
    assert np.array_equal(svc.get_mask(COMPOSITE_TARGET_ID), m2)
    assert svc.redo_count() == 1

    m_branch = svc.get_mask(COMPOSITE_TARGET_ID)
    m_branch[1, 1] = 77
    svc.record_mask_change(COMPOSITE_TARGET_ID, m_branch, label="分支編輯")
    assert not svc.can_redo()
    assert svc.redo_count() == 0

    # Push 2 more steps -> max_history=3 evicts oldest entries cleanly
    m_extra1 = svc.get_mask(COMPOSITE_TARGET_ID)
    m_extra1[0, 5] = 99
    svc.record_mask_change(COMPOSITE_TARGET_ID, m_extra1, label="溢出1")
    m_extra2 = svc.get_mask(COMPOSITE_TARGET_ID)
    m_extra2[0, 6] = 88
    svc.record_mask_change(COMPOSITE_TARGET_ID, m_extra2, label="溢出2")

    assert svc.undo_count() == 3
    labels = []
    while (undone := svc.undo()) is not None:
        labels.append(undone.label)
    assert labels == ["溢出2", "溢出1", "分支編輯"]


def test_original_alpha_ceiling_enforced_everywhere(tmp_path: Path) -> None:
    orig_alpha = np.full((8, 10), 120, dtype=np.uint8)
    orig_alpha[0:4, 0:5] = 0
    doc = _make_doc(tmp_path, height=8, width=10, original_alpha=orig_alpha)

    over_comp = np.full((8, 10), 255, dtype=np.uint8)
    over_inst = np.full((8, 10), 230, dtype=np.uint8)
    inst = _make_instance("i1", over_inst)

    svc = EditHistoryService()
    svc.reset_for_document(doc, base_composite=over_comp, base_instances=(inst,))

    assert np.array_equal(svc.get_mask(COMPOSITE_TARGET_ID), orig_alpha)
    assert np.array_equal(svc.get_mask("i1"), orig_alpha)

    # ensure_target clamps <= original_alpha
    svc.ensure_target("i2", np.full((8, 10), 250, dtype=np.uint8))
    assert np.array_equal(svc.get_mask("i2"), orig_alpha)

    # record_mask_change clamps <= original_alpha
    attempt = np.full((8, 10), 255, dtype=np.uint8)
    attempt[5, 5] = 40
    cmd = svc.record_mask_change("i2", attempt)
    assert cmd is not None
    cur = svc.get_mask("i2")
    assert cur[5, 5] == 40
    assert np.all(cur[0:4, 0:5] == 0)
    assert cur[6, 6] == 120

    # set_base_masks clamps <= original_alpha
    svc.set_base_masks(
        base_composite=None,
        base_instances=(_make_instance("i1", np.full((8, 10), 255, dtype=np.uint8)),),
        preserve_manual_edits=False,
    )
    assert np.array_equal(svc.get_base_mask(COMPOSITE_TARGET_ID), orig_alpha)
    assert np.array_equal(svc.get_base_mask("i1"), orig_alpha)


def test_set_base_masks_preserve_manual_edits_and_undo_to_new_base(tmp_path: Path) -> None:
    doc = _make_doc(tmp_path, height=10, width=10)
    old_comp = np.zeros((10, 10), dtype=np.uint8)
    old_comp[2:6, 2:6] = 200

    old_inst_alpha = np.zeros((10, 10), dtype=np.uint8)
    old_inst_alpha[2:6, 2:6] = 200
    old_inst = _make_instance("obj-1", old_inst_alpha)

    svc = EditHistoryService()
    svc.reset_for_document(doc, base_composite=old_comp, base_instances=(old_inst,))

    # User manually paints (0, 0) to 255 on composite, and erases (5, 5) to 0 on obj-1
    comp_edit = svc.get_mask(COMPOSITE_TARGET_ID)
    comp_edit[0, 0] = 255
    svc.record_mask_change(COMPOSITE_TARGET_ID, comp_edit)

    inst_edit = svc.get_mask("obj-1")
    inst_edit[5, 5] = 0
    svc.record_mask_change("obj-1", inst_edit)

    # New model run shifts object to [4:8, 4:8] with alpha 220
    new_comp = np.zeros((10, 10), dtype=np.uint8)
    new_comp[4:8, 4:8] = 220
    new_inst = _make_instance("obj-1", new_comp.copy())

    svc.set_base_masks(
        base_composite=new_comp,
        base_instances=(new_inst,),
        preserve_manual_edits=True,
    )

    cur_comp = svc.get_mask(COMPOSITE_TARGET_ID)
    assert cur_comp[0, 0] == 255          # Manual stroke preserved
    assert cur_comp[6, 6] == 220          # New AI base applied on untouched pixels
    assert cur_comp[2, 2] == 0            # Old AI base pixels replaced by new AI base

    cur_inst = svc.get_mask("obj-1")
    assert cur_inst[5, 5] == 0            # Manual erase preserved
    assert cur_inst[6, 6] == 220          # New AI base applied
    assert svc.has_manual_edits(COMPOSITE_TARGET_ID)
    assert svc.has_manual_edits("obj-1")

    # Undo all preserved-edit commands -> reverts cleanly to the NEW model base!
    assert svc.undo_count() == 2
    while svc.can_undo():
        svc.undo()

    assert np.array_equal(svc.get_mask(COMPOSITE_TARGET_ID), new_comp)
    assert np.array_equal(svc.get_mask("obj-1"), new_comp)
    assert not svc.has_manual_edits()

    # preserve_manual_edits=False wipes edits and stacks cleanly
    comp_edit2 = svc.get_mask(COMPOSITE_TARGET_ID)
    comp_edit2[1, 1] = 111
    svc.record_mask_change(COMPOSITE_TARGET_ID, comp_edit2)
    assert svc.has_manual_edits()

    svc.set_base_masks(
        base_composite=old_comp,
        base_instances=(old_inst,),
        preserve_manual_edits=False,
    )
    assert not svc.can_undo()
    assert not svc.can_redo()
    assert not svc.has_manual_edits()
    assert np.array_equal(svc.get_mask(COMPOSITE_TARGET_ID), old_comp)


def test_separate_target_tracking_and_reset_to_base_reversibility(tmp_path: Path) -> None:
    doc = _make_doc(tmp_path, height=8, width=8)
    comp = np.full((8, 8), 100, dtype=np.uint8)
    inst1_a = np.zeros((8, 8), dtype=np.uint8)
    inst1_a[1:4, 1:4] = 255
    inst2_a = np.zeros((8, 8), dtype=np.uint8)
    inst2_a[4:7, 4:7] = 200

    svc = EditHistoryService()
    svc.reset_for_document(
        doc,
        base_composite=comp,
        base_instances=(_make_instance("a", inst1_a), _make_instance("b", inst2_a)),
    )

    # Edit only target "a"
    edited_a = svc.get_mask("a")
    edited_a[0, 0] = 180
    svc.record_mask_change("a", edited_a)

    assert svc.has_manual_edits("a") is True
    assert svc.has_manual_edits("b") is False
    assert svc.has_manual_edits(COMPOSITE_TARGET_ID) is False
    assert svc.has_manual_edits() is True

    # Reset target "a" to base -> reversible via Undo
    reset_cmd = svc.reset_to_base("a")
    assert reset_cmd is not None
    assert reset_cmd.label == "重設回基準遮罩"
    assert svc.has_manual_edits("a") is False
    assert np.array_equal(svc.get_mask("a"), inst1_a)

    # Resetting again when already at base is a no-op
    assert svc.reset_to_base("a") is None

    # Undo the reset brings back the edited mask
    svc.undo()
    assert svc.has_manual_edits("a") is True
    assert np.array_equal(svc.get_mask("a"), edited_a)

    # get_mask returns writeable copy without mutating internal state
    copy_m = svc.get_mask("b")
    copy_m[0, 0] = 42
    assert svc.get_mask("b")[0, 0] == 0


def test_error_guards_for_missing_document_unknown_target_and_bad_shapes(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        EditHistoryService(max_history=0)
    with pytest.raises(ValueError):
        EditHistoryService(max_history=True)  # type: ignore[arg-type]

    svc = EditHistoryService()
    with pytest.raises(BgToolError) as exc_no_doc:
        svc.get_mask(COMPOSITE_TARGET_ID)
    assert exc_no_doc.value.error_code == "NO_ACTIVE_DOCUMENT"

    doc = _make_doc(tmp_path, height=6, width=8)
    svc.reset_for_document(doc)

    with pytest.raises(BgToolError) as exc_unknown:
        svc.record_mask_change("missing", np.zeros((6, 8), dtype=np.uint8))
    assert exc_unknown.value.error_code == "UNKNOWN_EDIT_TARGET"

    with pytest.raises(ValueError):
        svc.ensure_target("bad_shape", np.zeros((4, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        svc.ensure_target("bad_dtype", np.zeros((6, 8), dtype=np.float32))
