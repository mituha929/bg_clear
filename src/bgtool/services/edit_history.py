"""Qt-free non-destructive mask edit history with Undo/Redo and base mask preservation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from bgtool.core.contracts import BgToolError, CropRect, ImageDocument, ObjectInstance

COMPOSITE_TARGET_ID = "__composite__"


class EditTargetType(str, Enum):
    """Kind of alpha mask tracked by EditHistoryService."""

    COMPOSITE = "composite"
    INSTANCE = "instance"


@dataclass(frozen=True)
class EditCommand:
    """Reversible local patch edit targeting a composite or object instance mask."""

    target_id: str
    target_type: EditTargetType
    dirty_rect: CropRect
    before_patch: np.ndarray
    after_patch: np.ndarray
    label: str

    def __post_init__(self) -> None:
        expected_shape = (self.dirty_rect.height, self.dirty_rect.width)
        for name, arr in (
            ("before_patch", self.before_patch),
            ("after_patch", self.after_patch),
        ):
            if not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.dtype != np.uint8:
                raise ValueError(
                    f"EditCommand.{name} must be a 2D uint8 numpy ndarray, got {type(arr)}."
                )
            if arr.shape != expected_shape:
                raise ValueError(
                    f"EditCommand.{name} shape {arr.shape} does not match dirty_rect {expected_shape}."
                )
        before_ro = np.ascontiguousarray(self.before_patch.copy())
        after_ro = np.ascontiguousarray(self.after_patch.copy())
        before_ro.flags.writeable = False
        after_ro.flags.writeable = False
        object.__setattr__(self, "before_patch", before_ro)
        object.__setattr__(self, "after_patch", after_ro)


class EditHistoryService:
    """Manages non-destructive brush/mask edits with patch-level Undo/Redo stacks."""

    def __init__(self, max_history: int = 100) -> None:
        if isinstance(max_history, bool) or not isinstance(max_history, int) or max_history < 1:
            raise ValueError(f"max_history must be an integer >= 1, got {max_history!r}.")
        self._max_history = max_history
        self._document_id: str | None = None
        self._document_version: int = 0
        self._width: int = 0
        self._height: int = 0
        self._original_alpha: np.ndarray | None = None
        self._base_masks: dict[str, np.ndarray] = {}
        self._current_masks: dict[str, np.ndarray] = {}
        self._target_types: dict[str, EditTargetType] = {}
        self._undo_stack: list[EditCommand] = []
        self._redo_stack: list[EditCommand] = []

    def _require_document(self) -> np.ndarray:
        if self._original_alpha is None or self._document_id is None:
            raise BgToolError(
                "No active document is loaded in EditHistoryService.",
                error_code="NO_ACTIVE_DOCUMENT",
            )
        return self._original_alpha

    def _validate_and_clamp_alpha(self, alpha: np.ndarray) -> np.ndarray:
        orig = self._require_document()
        if not isinstance(alpha, np.ndarray) or alpha.ndim != 2:
            raise ValueError("Alpha mask must be a 2D numpy ndarray (H, W).")
        if alpha.dtype != np.uint8:
            raise ValueError(f"Alpha mask dtype must be uint8, got {alpha.dtype}.")
        if alpha.shape != (self._height, self._width):
            raise ValueError(
                f"Alpha mask shape {alpha.shape} does not match document ({self._height}, {self._width})."
            )
        return np.minimum(alpha, orig).astype(np.uint8, copy=True)

    def _require_target(self, target_id: str) -> None:
        if target_id not in self._current_masks:
            raise BgToolError(
                f"Unknown edit target: {target_id!r}",
                error_code="UNKNOWN_EDIT_TARGET",
            )

    def reset_for_document(
        self,
        document: ImageDocument,
        base_composite: np.ndarray | None = None,
        base_instances: tuple[ObjectInstance, ...] = (),
    ) -> None:
        """Reset all tracked masks and history stacks for a loaded `ImageDocument`."""
        self._document_id = document.document_id
        self._document_version = document.version
        self._width = document.width
        self._height = document.height

        orig = np.ascontiguousarray(document.original_alpha.copy())
        orig.flags.writeable = False
        self._original_alpha = orig

        self._base_masks.clear()
        self._current_masks.clear()
        self._target_types.clear()
        self._undo_stack.clear()
        self._redo_stack.clear()

        comp_base = (
            orig.copy()
            if base_composite is None
            else self._validate_and_clamp_alpha(base_composite)
        )
        self._base_masks[COMPOSITE_TARGET_ID] = comp_base.copy()
        self._current_masks[COMPOSITE_TARGET_ID] = comp_base.copy()
        self._target_types[COMPOSITE_TARGET_ID] = EditTargetType.COMPOSITE

        for inst in base_instances:
            inst_base = self._validate_and_clamp_alpha(inst.mask.data)
            self._base_masks[inst.instance_id] = inst_base.copy()
            self._current_masks[inst.instance_id] = inst_base.copy()
            self._target_types[inst.instance_id] = EditTargetType.INSTANCE

    def ensure_target(
        self,
        target_id: str,
        initial_alpha: np.ndarray,
        target_type: EditTargetType = EditTargetType.INSTANCE,
    ) -> None:
        """Register `target_id` with `initial_alpha` (clamped <= original_alpha) if untracked."""
        self._require_document()
        clamped = self._validate_and_clamp_alpha(initial_alpha)
        if target_id not in self._base_masks:
            self._base_masks[target_id] = clamped.copy()
            self._current_masks[target_id] = clamped.copy()
            self._target_types[target_id] = target_type

    def set_base_masks(
        self,
        base_composite: np.ndarray | None,
        base_instances: tuple[ObjectInstance, ...] = (),
        preserve_manual_edits: bool = False,
    ) -> None:
        """Replace base masks after model inference, optionally preserving manual edits."""
        orig = self._require_document()

        new_bases: dict[str, np.ndarray] = {}
        new_types: dict[str, EditTargetType] = {}

        if base_composite is not None:
            comp = self._validate_and_clamp_alpha(base_composite)
        elif base_instances:
            acc = np.zeros((self._height, self._width), dtype=np.uint8)
            for inst in base_instances:
                acc = np.maximum(acc, self._validate_and_clamp_alpha(inst.mask.data))
            comp = np.minimum(acc, orig).astype(np.uint8, copy=True)
        else:
            comp = orig.copy()

        new_bases[COMPOSITE_TARGET_ID] = comp
        new_types[COMPOSITE_TARGET_ID] = EditTargetType.COMPOSITE

        for inst in base_instances:
            new_bases[inst.instance_id] = self._validate_and_clamp_alpha(inst.mask.data)
            new_types[inst.instance_id] = EditTargetType.INSTANCE

        merged_targets: list[tuple[str, EditTargetType, np.ndarray]] = []
        if preserve_manual_edits:
            for tid, new_base in new_bases.items():
                if tid in self._base_masks and tid in self._current_masks:
                    old_base = self._base_masks[tid]
                    old_current = self._current_masks[tid]
                    changed = old_current != old_base
                    if np.any(changed):
                        merged = np.minimum(
                            np.where(changed, old_current, new_base),
                            orig,
                        ).astype(np.uint8, copy=True)
                        merged_targets.append((tid, new_types[tid], merged))

        self._base_masks = {tid: arr.copy() for tid, arr in new_bases.items()}
        self._current_masks = {tid: arr.copy() for tid, arr in new_bases.items()}
        self._target_types = dict(new_types)
        self._undo_stack.clear()
        self._redo_stack.clear()

        for tid, ttype, merged in merged_targets:
            self.record_mask_change(
                tid,
                merged,
                label="保留手動修改",
                target_type=ttype,
            )

    def record_mask_change(
        self,
        target_id: str,
        new_alpha: np.ndarray,
        label: str = "筆刷編輯",
        target_type: EditTargetType | None = None,
        dirty_rect: CropRect | None = None,
    ) -> EditCommand | None:
        """Record a patch diff from current mask to clamped `new_alpha`; returns None on no-op."""
        orig = self._require_document()
        if target_id not in self._current_masks:
            if target_id == COMPOSITE_TARGET_ID:
                self.ensure_target(
                    COMPOSITE_TARGET_ID, orig, EditTargetType.COMPOSITE
                )
            else:
                raise BgToolError(
                    f"Unknown edit target: {target_id!r}",
                    error_code="UNKNOWN_EDIT_TARGET",
                )

        cur = self._current_masks[target_id]
        if dirty_rect is not None:
            if (
                not isinstance(new_alpha, np.ndarray)
                or new_alpha.ndim != 2
                or new_alpha.dtype != np.uint8
                or new_alpha.shape != (self._height, self._width)
            ):
                raise ValueError(
                    f"Expected uint8 ({self._height}, {self._width}) mask, got {getattr(new_alpha, 'shape', None)}."
                )
            rx0, ry0, rx1, ry1 = dirty_rect.as_box()
            clamped_roi = np.minimum(
                new_alpha[ry0:ry1, rx0:rx1], orig[ry0:ry1, rx0:rx1]
            ).astype(np.uint8, copy=False)
            cur_roi = cur[ry0:ry1, rx0:rx1]
            diff_roi = clamped_roi != cur_roi
            if not np.any(diff_roi):
                return None
            row_any = np.any(diff_roi, axis=1)
            col_any = np.any(diff_roi, axis=0)
            ly0 = int(np.argmax(row_any))
            ly1 = int(len(row_any) - 1 - np.argmax(row_any[::-1]))
            lx0 = int(np.argmax(col_any))
            lx1 = int(len(col_any) - 1 - np.argmax(col_any[::-1]))
            x0, y0, x1, y1 = rx0 + lx0, ry0 + ly0, rx0 + lx1, ry0 + ly1
            tight_rect = CropRect(x=x0, y=y0, width=x1 - x0 + 1, height=y1 - y0 + 1)
            before_patch = cur[y0 : y1 + 1, x0 : x1 + 1].copy()
            after_patch = clamped_roi[ly0 : ly1 + 1, lx0 : lx1 + 1].copy()
            cur[y0 : y1 + 1, x0 : x1 + 1] = after_patch
        else:
            clamped = self._validate_and_clamp_alpha(new_alpha)
            diff = clamped != cur
            if not np.any(diff):
                return None
            row_any = np.any(diff, axis=1)
            col_any = np.any(diff, axis=0)
            y0 = int(np.argmax(row_any))
            y1 = int(len(row_any) - 1 - np.argmax(row_any[::-1]))
            x0 = int(np.argmax(col_any))
            x1 = int(len(col_any) - 1 - np.argmax(col_any[::-1]))
            tight_rect = CropRect(x=x0, y=y0, width=x1 - x0 + 1, height=y1 - y0 + 1)
            before_patch = cur[y0 : y1 + 1, x0 : x1 + 1].copy()
            after_patch = clamped[y0 : y1 + 1, x0 : x1 + 1].copy()
            self._current_masks[target_id] = clamped

        resolved_type = (
            target_type if target_type is not None else self._target_types[target_id]
        )

        cmd = EditCommand(
            target_id=target_id,
            target_type=resolved_type,
            dirty_rect=tight_rect,
            before_patch=before_patch,
            after_patch=after_patch,
            label=label,
        )

        self._undo_stack.append(cmd)
        if len(self._undo_stack) > self._max_history:
            del self._undo_stack[: len(self._undo_stack) - self._max_history]
        self._redo_stack.clear()
        return cmd

    def undo(self) -> EditCommand | None:
        """Revert the latest edit command and push it onto the redo stack."""
        if not self._undo_stack:
            return None
        orig = self._require_document()
        cmd = self._undo_stack.pop()
        x0, y0, x1, y1 = cmd.dirty_rect.as_box()
        self._current_masks[cmd.target_id][y0:y1, x0:x1] = np.minimum(
            cmd.before_patch, orig[y0:y1, x0:x1]
        )
        self._redo_stack.append(cmd)
        return cmd

    def redo(self) -> EditCommand | None:
        """Re-apply the most recently undone command and push it onto the undo stack."""
        if not self._redo_stack:
            return None
        orig = self._require_document()
        cmd = self._redo_stack.pop()
        x0, y0, x1, y1 = cmd.dirty_rect.as_box()
        self._current_masks[cmd.target_id][y0:y1, x0:x1] = np.minimum(
            cmd.after_patch, orig[y0:y1, x0:x1]
        )
        self._undo_stack.append(cmd)
        return cmd

    def reset_to_base(self, target_id: str) -> EditCommand | None:
        """Record a reversible reset of `target_id` back to its base mask."""
        self._require_document()
        self._require_target(target_id)
        return self.record_mask_change(
            target_id,
            self._base_masks[target_id],
            label="重設回基準遮罩",
        )

    def get_mask(self, target_id: str) -> np.ndarray:
        """Return a writeable copy of the current alpha mask for `target_id`."""
        self._require_document()
        self._require_target(target_id)
        return self._current_masks[target_id].copy()

    def get_base_mask(self, target_id: str) -> np.ndarray:
        """Return a writeable copy of the base alpha mask for `target_id`."""
        self._require_document()
        self._require_target(target_id)
        return self._base_masks[target_id].copy()

    def has_target(self, target_id: str) -> bool:
        """Return True if `target_id` is currently tracked."""
        return target_id in self._current_masks

    def can_undo(self) -> bool:
        """Return True if at least one command is on the undo stack."""
        return bool(self._undo_stack)

    def can_redo(self) -> bool:
        """Return True if at least one command is on the redo stack."""
        return bool(self._redo_stack)

    def undo_count(self) -> int:
        """Return the number of commands currently on the undo stack."""
        return len(self._undo_stack)

    def redo_count(self) -> int:
        """Return the number of commands currently on the redo stack."""
        return len(self._redo_stack)

    def has_manual_edits(self, target_id: str | None = None) -> bool:
        """Return True if current mask differs from base mask for `target_id` or any target."""
        if target_id is not None:
            self._require_document()
            self._require_target(target_id)
            return bool(
                np.any(self._current_masks[target_id] != self._base_masks[target_id])
            )
        return any(
            bool(np.any(self._current_masks[tid] != self._base_masks[tid]))
            for tid in self._current_masks
        )
