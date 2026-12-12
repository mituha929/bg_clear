"""Multi-object candidate management, overlap detection, merge/split, and composite masks."""

from __future__ import annotations

import dataclasses
from typing import Iterable, Sequence

import cv2
import numpy as np

from bgtool.core.contracts import (
    BgToolError,
    CropRect,
    DiagnosticWarning,
    ImageDocument,
    Mask,
    MultiObjectOutputMode,
    ObjectInstance,
    WarningLevel,
)


def compute_bbox_from_alpha(alpha: np.ndarray) -> CropRect | None:
    """Compute tight integer CropRect enclosing all pixels with `alpha > 0`."""
    if alpha.ndim != 2:
        raise ValueError(f"Expected 2D alpha mask, got shape {alpha.shape}.")
    nonzero = alpha > 0
    row_any = np.any(nonzero, axis=1)
    if not np.any(row_any):
        return None
    col_any = np.any(nonzero, axis=0)
    y0 = int(np.argmax(row_any))
    y1 = int(len(row_any) - 1 - np.argmax(row_any[::-1]))
    x0 = int(np.argmax(col_any))
    x1 = int(len(col_any) - 1 - np.argmax(col_any[::-1]))
    return CropRect(x=x0, y=y0, width=x1 - x0 + 1, height=y1 - y0 + 1)


@dataclasses.dataclass(frozen=True)
class MultiObjectRoiCache:
    """Precomputed non-target alpha cache for O(ROI) brush preview parity with `compose_mask_with_warnings`."""

    target_id: str
    mode: MultiObjectOutputMode
    preserve_original_bg: bool
    target_selected: bool
    target_affects_preview: bool
    other_retained_alpha: np.ndarray
    other_remove_alpha: np.ndarray


def build_multi_object_roi_cache(
    document: ImageDocument,
    instances: tuple[ObjectInstance, ...],
    target_id: str,
    mode: MultiObjectOutputMode,
    selected_ids: tuple[str, ...],
    preserve_original_bg: bool = False,
) -> MultiObjectRoiCache:
    """Precompute non-target alpha planes once on brush press matching `compose_mask_with_warnings`."""
    h, w = document.height, document.width
    selected_set = set(selected_ids)
    target_selected = target_id in selected_set

    other_retained = np.zeros((h, w), dtype=np.uint8)
    other_remove = np.zeros((h, w), dtype=np.uint8)

    if mode == MultiObjectOutputMode.KEEP_ALL:
        for inst in instances:
            if inst.instance_id != target_id:
                other_retained = np.maximum(other_retained, inst.mask.data)
        target_affects = any(inst.instance_id == target_id for inst in instances)
    elif mode in (
        MultiObjectOutputMode.KEEP_SELECTED,
        MultiObjectOutputMode.EXPORT_INDIVIDUAL,
    ):
        for inst in instances:
            if inst.instance_id != target_id and inst.instance_id in selected_set:
                other_retained = np.maximum(other_retained, inst.mask.data)
        target_affects = target_selected and any(
            inst.instance_id == target_id for inst in instances
        )
    elif mode == MultiObjectOutputMode.REMOVE_SELECTED:
        for inst in instances:
            if inst.instance_id == target_id:
                continue
            if inst.instance_id in selected_set:
                other_remove = np.maximum(other_remove, inst.mask.data)
            else:
                other_retained = np.maximum(other_retained, inst.mask.data)
        target_exists = any(inst.instance_id == target_id for inst in instances)
        target_affects = target_exists and (preserve_original_bg or not target_selected)
    else:
        raise ValueError(f"Unsupported MultiObjectOutputMode: {mode!r}")

    return MultiObjectRoiCache(
        target_id=target_id,
        mode=mode,
        preserve_original_bg=bool(preserve_original_bg),
        target_selected=target_selected,
        target_affects_preview=target_affects,
        other_retained_alpha=other_retained,
        other_remove_alpha=other_remove,
    )


def compose_roi_alpha_from_cache(
    cache: MultiObjectRoiCache,
    target_alpha: np.ndarray,
    original_alpha: np.ndarray,
    dirty_rect: CropRect,
) -> np.ndarray | None:
    """Compute exact ROI composed alpha [y0:y1, x0:x1] equivalent to `compose_mask_with_warnings`."""
    if not cache.target_affects_preview:
        return None

    x0, y0, x1, y1 = dirty_rect.as_box()
    orig_roi = original_alpha[y0:y1, x0:x1]
    tgt_roi = target_alpha[y0:y1, x0:x1]

    if cache.mode in (
        MultiObjectOutputMode.KEEP_ALL,
        MultiObjectOutputMode.KEEP_SELECTED,
        MultiObjectOutputMode.EXPORT_INDIVIDUAL,
    ):
        acc = np.maximum(cache.other_retained_alpha[y0:y1, x0:x1], tgt_roi)
        return np.minimum(acc, orig_roi).astype(np.uint8, copy=False)

    other_ret_roi = cache.other_retained_alpha[y0:y1, x0:x1]
    if not cache.preserve_original_bg:
        ret = np.maximum(other_ret_roi, tgt_roi)
        return np.minimum(ret, orig_roi).astype(np.uint8, copy=False)

    other_rem_roi = cache.other_remove_alpha[y0:y1, x0:x1]
    if cache.target_selected:
        rem = np.maximum(other_rem_roi, tgt_roi)
        ret = other_ret_roi
    else:
        rem = other_rem_roi
        ret = np.maximum(other_ret_roi, tgt_roi)

    ret_clamped = np.minimum(ret, orig_roi).astype(np.uint8, copy=False)
    attenuated = np.clip(
        np.rint(orig_roi.astype(np.float32) * (1.0 - rem.astype(np.float32) / 255.0)),
        0.0,
        255.0,
    ).astype(np.uint8)
    acc = np.maximum(attenuated, ret_clamped)
    return np.minimum(acc, orig_roi).astype(np.uint8, copy=False)


def detect_instance_overlaps(
    instances: tuple[ObjectInstance, ...],
    iou_warn_threshold: float = 0.30,
    containment_warn_threshold: float = 0.70,
) -> tuple[ObjectInstance, ...]:
    """Detect pairwise IoU and directional containment overlaps across `instances`."""
    n = len(instances)
    if n == 0:
        return ()
    if n == 1:
        return (dataclasses.replace(instances[0], overlap_warnings=()),)

    bin_masks = [inst.mask.data > 0 for inst in instances]
    areas = [int(np.count_nonzero(bm)) for bm in bin_masks]
    boxes = [inst.bbox.as_box() for inst in instances]
    warns: list[list[str]] = [[] for _ in range(n)]

    for i in range(n):
        if areas[i] == 0:
            continue
        ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, n):
            if areas[j] == 0:
                continue
            bx0, by0, bx1, by1 = boxes[j]
            if ax0 >= bx1 or bx0 >= ax1 or ay0 >= by1 or by0 >= ay1:
                continue

            inter = int(np.count_nonzero(bin_masks[i] & bin_masks[j]))
            if inter == 0:
                continue

            union = areas[i] + areas[j] - inter
            iou = float(inter) / float(union) if union > 0 else 0.0
            contain_ij = float(inter) / float(areas[i])
            contain_ji = float(inter) / float(areas[j])
            max_contain = max(contain_ij, contain_ji)

            if iou >= iou_warn_threshold or max_contain >= containment_warn_threshold:
                warns[i].append(
                    f"與「{instances[j].name}」({instances[j].instance_id}) 重疊 "
                    f"(IoU={iou:.2f}, 包含率={max_contain:.2f})"
                )
                warns[j].append(
                    f"與「{instances[i].name}」({instances[i].instance_id}) 重疊 "
                    f"(IoU={iou:.2f}, 包含率={max_contain:.2f})"
                )

    return tuple(
        dataclasses.replace(inst, overlap_warnings=tuple(warns[idx]))
        for idx, inst in enumerate(instances)
    )


def _next_unique_id(existing_ids: set[str], prefix: str) -> str:
    idx = 1
    while True:
        cand = f"{prefix}_{idx:02d}"
        if cand not in existing_ids:
            return cand
        idx += 1


class DefaultInstanceService:
    """Immutable candidate management and Modes A/B/C/D mask composition."""

    def add_instance(
        self,
        instances: tuple[ObjectInstance, ...],
        instance: ObjectInstance,
    ) -> tuple[ObjectInstance, ...]:
        """Append a new `ObjectInstance` and recompute overlap warnings."""
        if any(item.instance_id == instance.instance_id for item in instances):
            raise BgToolError(
                f"Duplicate instance_id: {instance.instance_id!r}",
                error_code="DUPLICATE_INSTANCE_ID",
            )
        return detect_instance_overlaps((*instances, instance))

    def delete_instances(
        self,
        instances: tuple[ObjectInstance, ...],
        instance_ids: Iterable[str],
    ) -> tuple[ObjectInstance, ...]:
        """Remove instances matching `instance_ids` and recompute overlap warnings."""
        drop = set(instance_ids)
        remaining = tuple(inst for inst in instances if inst.instance_id not in drop)
        return detect_instance_overlaps(remaining)

    def rename_instance(
        self,
        instances: tuple[ObjectInstance, ...],
        instance_id: str,
        new_name: str,
    ) -> tuple[ObjectInstance, ...]:
        """Rename `instance_id` to `new_name` without altering masks."""
        cleaned = new_name.strip()
        if not cleaned:
            raise BgToolError(
                "Instance name cannot be empty.", error_code="INVALID_INSTANCE_NAME"
            )
        found = False
        updated: list[ObjectInstance] = []
        for inst in instances:
            if inst.instance_id == instance_id:
                found = True
                updated.append(dataclasses.replace(inst, name=cleaned))
            else:
                updated.append(inst)
        if not found:
            raise BgToolError(
                f"Instance not found: {instance_id!r}",
                error_code="INSTANCE_NOT_FOUND",
            )
        return tuple(updated)

    def set_selection(
        self,
        instances: tuple[ObjectInstance, ...],
        selected_ids: Iterable[str],
    ) -> tuple[ObjectInstance, ...]:
        """Mark instances in `selected_ids` as `selected=True` and others `False`."""
        selected_set = set(selected_ids)
        return tuple(
            dataclasses.replace(inst, selected=(inst.instance_id in selected_set))
            for inst in instances
        )

    def select_all(
        self, instances: tuple[ObjectInstance, ...]
    ) -> tuple[ObjectInstance, ...]:
        """Mark all instances as selected."""
        return tuple(dataclasses.replace(inst, selected=True) for inst in instances)

    def deselect_all(
        self, instances: tuple[ObjectInstance, ...]
    ) -> tuple[ObjectInstance, ...]:
        """Mark all instances as deselected."""
        return tuple(dataclasses.replace(inst, selected=False) for inst in instances)

    def merge_instances(
        self,
        document: ImageDocument,
        instances: tuple[ObjectInstance, ...],
        instance_ids: Iterable[str],
        new_name: str | None = None,
    ) -> tuple[ObjectInstance, ...]:
        """Merge >= 2 instances via pixelwise max clamped <= original_alpha."""
        target_set = set(instance_ids)
        to_merge = [inst for inst in instances if inst.instance_id in target_set]
        if len(to_merge) < 2:
            raise BgToolError(
                "At least 2 instances must be selected to merge.",
                error_code="MERGE_REQUIRES_TWO",
            )

        merged_alpha = np.zeros((document.height, document.width), dtype=np.uint8)
        for inst in to_merge:
            merged_alpha = np.maximum(merged_alpha, inst.mask.data)
        merged_alpha = np.minimum(merged_alpha, document.original_alpha).astype(
            np.uint8, copy=False
        )

        bbox = compute_bbox_from_alpha(merged_alpha)
        if bbox is None:
            raise BgToolError(
                "Merged instance mask is empty.", error_code="EMPTY_INSTANCE"
            )
        bbox.validate_against(document.width, document.height)

        remaining = [inst for inst in instances if inst.instance_id not in target_set]
        existing_ids = {inst.instance_id for inst in remaining}
        merged_id = _next_unique_id(existing_ids, "obj_merged")
        resolved_name = (
            new_name.strip()
            if (new_name is not None and new_name.strip())
            else to_merge[0].name
        )

        merged_inst = ObjectInstance(
            instance_id=merged_id,
            name=resolved_name,
            bbox=bbox,
            mask=Mask(data=merged_alpha, source=to_merge[0].source_model),
            source_model=to_merge[0].source_model,
            quality_score=to_merge[0].quality_score,
            selected=any(inst.selected for inst in to_merge),
        )

        first_idx = next(
            idx
            for idx, inst in enumerate(instances)
            if inst.instance_id in target_set
        )
        out_list: list[ObjectInstance] = []
        inserted = False
        for idx, inst in enumerate(instances):
            if idx == first_idx:
                out_list.append(merged_inst)
                inserted = True
            if inst.instance_id not in target_set:
                out_list.append(inst)
        if not inserted:
            out_list.append(merged_inst)
        return detect_instance_overlaps(tuple(out_list))

    def split_instance(
        self,
        document: ImageDocument,
        instances: tuple[ObjectInstance, ...],
        instance_id: str,
        split_masks: Sequence[np.ndarray] | None = None,
    ) -> tuple[ObjectInstance, ...]:
        """Split an instance by explicit `split_masks` or 8-connected components."""
        target_idx = next(
            (idx for idx, inst in enumerate(instances) if inst.instance_id == instance_id),
            None,
        )
        if target_idx is None:
            raise BgToolError(
                f"Instance not found: {instance_id!r}",
                error_code="INSTANCE_NOT_FOUND",
            )
        target = instances[target_idx]
        existing_ids = {
            inst.instance_id for inst in instances if inst.instance_id != instance_id
        }

        new_masks: list[np.ndarray] = []
        if split_masks is not None:
            for raw in split_masks:
                arr = np.asarray(raw, dtype=np.uint8)
                if arr.shape != (document.height, document.width):
                    raise ValueError(
                        f"Split mask shape {arr.shape} does not match ({document.height}, {document.width})."
                    )
                clamped = np.minimum(arr, document.original_alpha).astype(
                    np.uint8, copy=False
                )
                if np.any(clamped > 0):
                    new_masks.append(clamped)
            if not new_masks:
                raise BgToolError(
                    f"Provided split_masks for '{instance_id}' are all empty.",
                    error_code="INSTANCE_INDIVISIBLE",
                )
        else:
            binary = (target.mask.data > 0).astype(np.uint8)
            num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(
                binary, connectivity=8
            )
            comps: list[tuple[int, int, int, int]] = []
            for lbl in range(1, num_cc):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                if area < 1:
                    continue
                comps.append(
                    (
                        area,
                        int(stats[lbl, cv2.CC_STAT_TOP]),
                        int(stats[lbl, cv2.CC_STAT_LEFT]),
                        lbl,
                    )
                )
            if len(comps) <= 1:
                raise BgToolError(
                    f"Instance '{instance_id}' cannot be split into multiple connected components without prompts.",
                    error_code="INSTANCE_INDIVISIBLE",
                )
            comps.sort(key=lambda item: (-item[0], item[1], item[2]))
            for _, _, _, lbl in comps:
                part = np.where(labels == lbl, target.mask.data, np.uint8(0))
                part = np.minimum(part, document.original_alpha).astype(
                    np.uint8, copy=False
                )
                if np.any(part > 0):
                    new_masks.append(part)

        split_items: list[ObjectInstance] = []
        for part_idx, part_alpha in enumerate(new_masks, start=1):
            bbox = compute_bbox_from_alpha(part_alpha)
            if bbox is None:
                continue
            bbox.validate_against(document.width, document.height)
            new_id = _next_unique_id(existing_ids, f"{target.instance_id}_part")
            existing_ids.add(new_id)
            split_items.append(
                ObjectInstance(
                    instance_id=new_id,
                    name=f"{target.name} ({part_idx})",
                    bbox=bbox,
                    mask=Mask(data=part_alpha, source=target.source_model),
                    source_model=target.source_model,
                    quality_score=target.quality_score,
                    selected=target.selected,
                )
            )

        out_list = (
            list(instances[:target_idx])
            + split_items
            + list(instances[target_idx + 1 :])
        )
        return detect_instance_overlaps(tuple(out_list))

    def filter_and_sort(
        self,
        instances: tuple[ObjectInstance, ...],
        min_area_px: int = 0,
        sort_by: str = "area_desc",
    ) -> tuple[ObjectInstance, ...]:
        """Filter instances by minimum pixel area and sort deterministically."""
        filtered = [
            inst
            for inst in instances
            if int(np.count_nonzero(inst.mask.data > 0)) >= min_area_px
        ]

        if sort_by == "area_desc":
            filtered.sort(
                key=lambda i: (
                    -int(np.count_nonzero(i.mask.data > 0)),
                    i.bbox.y,
                    i.bbox.x,
                )
            )
        elif sort_by == "area_asc":
            filtered.sort(
                key=lambda i: (
                    int(np.count_nonzero(i.mask.data > 0)),
                    i.bbox.y,
                    i.bbox.x,
                )
            )
        elif sort_by == "left_to_right":
            filtered.sort(key=lambda i: (i.bbox.x, i.bbox.y, i.instance_id))
        elif sort_by == "top_to_bottom":
            filtered.sort(key=lambda i: (i.bbox.y, i.bbox.x, i.instance_id))
        elif sort_by == "id":
            filtered.sort(key=lambda i: i.instance_id)
        else:
            raise ValueError(f"Unsupported sort_by key: {sort_by!r}")

        return tuple(filtered)

    def compose_mask_with_warnings(
        self,
        document: ImageDocument,
        instances: tuple[ObjectInstance, ...],
        mode: MultiObjectOutputMode,
        selected_ids: tuple[str, ...],
        preserve_original_bg: bool = False,
    ) -> tuple[Mask, tuple[DiagnosticWarning, ...]]:
        """Compose final 8-bit alpha mask for Modes A/B/C/D with overlap protection."""
        h, w = document.height, document.width
        orig_alpha = document.original_alpha
        selected_set = set(selected_ids)
        warnings: list[DiagnosticWarning] = []

        if mode == MultiObjectOutputMode.KEEP_ALL:
            acc = np.zeros((h, w), dtype=np.uint8)
            for inst in instances:
                acc = np.maximum(acc, inst.mask.data)
            acc = np.minimum(acc, orig_alpha).astype(np.uint8, copy=False)

        elif mode in (
            MultiObjectOutputMode.KEEP_SELECTED,
            MultiObjectOutputMode.EXPORT_INDIVIDUAL,
        ):
            acc = np.zeros((h, w), dtype=np.uint8)
            for inst in instances:
                if inst.instance_id in selected_set:
                    acc = np.maximum(acc, inst.mask.data)
            acc = np.minimum(acc, orig_alpha).astype(np.uint8, copy=False)

        elif mode == MultiObjectOutputMode.REMOVE_SELECTED:
            remove_alpha = np.zeros((h, w), dtype=np.uint8)
            retained_alpha = np.zeros((h, w), dtype=np.uint8)
            for inst in instances:
                if inst.instance_id in selected_set:
                    remove_alpha = np.maximum(remove_alpha, inst.mask.data)
                else:
                    retained_alpha = np.maximum(retained_alpha, inst.mask.data)

            overlap = (retained_alpha > 0) & (remove_alpha > 0)
            if np.any(overlap):
                overlap_px = int(np.count_nonzero(overlap))
                warnings.append(
                    DiagnosticWarning(
                        code="REMOVE_OVERLAP_PROTECTED",
                        level=WarningLevel.WARNING,
                        message=(
                            f"Protected {overlap_px} overlapping pixel(s) belonging to retained "
                            "objects during REMOVE_SELECTED composition."
                        ),
                        details={"overlap_pixels": overlap_px},
                    )
                )

            retained_clamped = np.minimum(retained_alpha, orig_alpha).astype(
                np.uint8, copy=False
            )
            if not preserve_original_bg:
                acc = retained_clamped
            else:
                attenuated = np.clip(
                    np.rint(
                        orig_alpha.astype(np.float32)
                        * (1.0 - remove_alpha.astype(np.float32) / 255.0)
                    ),
                    0.0,
                    255.0,
                ).astype(np.uint8)
                acc = np.maximum(attenuated, retained_clamped)
                acc = np.minimum(acc, orig_alpha).astype(np.uint8, copy=False)
        else:
            raise ValueError(f"Unsupported MultiObjectOutputMode: {mode!r}")

        return (
            Mask(data=acc, source=f"instances:{mode.value}"),
            tuple(warnings),
        )

    def compose_mask(
        self,
        document: ImageDocument,
        instances: tuple[ObjectInstance, ...],
        mode: MultiObjectOutputMode,
        selected_ids: tuple[str, ...],
        preserve_original_bg: bool = False,
    ) -> Mask:
        """Implement `InstanceService.compose_mask`."""
        mask, _ = self.compose_mask_with_warnings(
            document=document,
            instances=instances,
            mode=mode,
            selected_ids=selected_ids,
            preserve_original_bg=preserve_original_bg,
        )
        return mask
