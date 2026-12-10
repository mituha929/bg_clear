"""Lossless uncompressed 8-bit RGBA PNG export with atomic commit and file protection."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from bgtool.core.contracts import (
    BgToolError,
    EdgeDecontaminationMode,
    ExportService,
    FileProtectionError,
    ImageDocument,
    InvalidCropError,
    Mask,
    MultiObjectOutputMode,
    ObjectInstance,
    OutputConfig,
)
from bgtool.core.drawing import composite_rgba_over
from bgtool.core.instances import DefaultInstanceService, compute_bbox_from_alpha
from bgtool.core.matting import apply_edge_refinement
from bgtool.io.naming import (
    _paths_match,
    _to_fs_path,
    build_bgremoved_filename,
    build_crop_filename,
    build_object_filename,
    build_output_filename,
    resolve_non_conflicting_path,
)


def _find_disk_usage_probe(target_dir: Path) -> Path:
    """Return `target_dir` or its closest existing ancestor for disk space checks."""
    probe = Path(target_dir).resolve(strict=False)
    while not _to_fs_path(probe).exists():
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    return _to_fs_path(probe)


def _check_disk_space(output_dir: Path, required_bytes: int) -> None:
    """Verify sufficient free disk space before creating output directories or files."""
    disk_probe = _find_disk_usage_probe(output_dir)
    usage = shutil.disk_usage(disk_probe)
    if usage.free < required_bytes:
        raise BgToolError(
            f"Insufficient disk space: {usage.free} bytes free, {required_bytes} bytes required.",
            error_code="INSUFFICIENT_DISK_SPACE",
        )


def _validate_mask_for_document(mask: Mask, document: ImageDocument) -> None:
    """Validate that `mask` matches `document` dimensions and uint8 dtype."""
    if mask.data.shape != (document.height, document.width):
        raise ValueError(
            f"Mask shape {mask.data.shape} does not match document ({document.height}, {document.width})."
        )
    if mask.data.dtype != np.uint8:
        raise ValueError(f"Mask dtype must be uint8, got {mask.data.dtype}.")


def _apply_mask_to_rgba(
    document: ImageDocument,
    alpha_mask: np.ndarray,
    config: OutputConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Clamp `alpha_mask` to `document.original_alpha` and apply configurable edge refinement."""
    final_alpha = np.minimum(alpha_mask, document.original_alpha).astype(np.uint8, copy=False)
    return apply_edge_refinement(
        document.rgba,
        final_alpha,
        edge_decontamination=config.edge_decontamination,
        edge_choke_px=config.edge_choke_px,
        alpha_cutoff=config.alpha_cutoff,
        defringe_strength=config.defringe_strength,
    )


def _commit_temp_file(
    fs_tmp: Path,
    output_dir: Path,
    filename: str,
    source_path: Path,
    final_path: Path,
) -> Path:
    """Atomically move `fs_tmp` to a collision-free `final_path` without overwriting anything."""
    fs_final = _to_fs_path(final_path)
    if (
        fs_final.exists()
        or fs_final.is_symlink()
        or _paths_match(final_path, source_path)
    ):
        final_path = resolve_non_conflicting_path(
            output_dir,
            filename,
            source_path=source_path,
        )
        fs_final = _to_fs_path(final_path)

    if fs_final.exists() or fs_final.is_symlink():
        raise FileProtectionError(f"Refusing to overwrite existing file: {final_path}")
    if _paths_match(final_path, source_path):
        raise FileProtectionError(f"Refusing to overwrite source file: {source_path}")

    os.replace(fs_tmp, fs_final)
    return final_path


def _write_png_atomic(
    out_rgba: np.ndarray,
    out_w: int,
    out_h: int,
    output_dir: Path,
    filename: str,
    source_path: Path,
    icc_profile: bytes | None,
) -> Path:
    """Write an uncompressed 8-bit RGBA PNG atomically and verify exact pixel roundtrip."""
    final_path = resolve_non_conflicting_path(
        output_dir,
        filename,
        source_path=source_path,
    )
    tmp_path = output_dir / f".bgtool_tmp_{uuid.uuid4().hex}.png"
    fs_tmp = _to_fs_path(tmp_path)

    try:
        save_kwargs: dict[str, Any] = {
            "format": "PNG",
            "compress_level": 0,
            "optimize": False,
        }
        if icc_profile is not None:
            save_kwargs["icc_profile"] = icc_profile

        Image.fromarray(out_rgba, mode="RGBA").save(fs_tmp, **save_kwargs)

        with Image.open(fs_tmp) as reloaded:
            if reloaded.mode != "RGBA" or reloaded.size != (out_w, out_h):
                raise BgToolError(
                    f"Exported PNG verification mismatch: mode={reloaded.mode}, size={reloaded.size}.",
                    error_code="EXPORT_VERIFICATION_FAILED",
                )
            reloaded_arr = np.asarray(reloaded, dtype=np.uint8)
            if not np.array_equal(reloaded_arr, out_rgba):
                raise BgToolError(
                    "Exported PNG pixel verification failed.",
                    error_code="EXPORT_VERIFICATION_FAILED",
                )

        return _commit_temp_file(fs_tmp, output_dir, filename, source_path, final_path)
    finally:
        try:
            if fs_tmp.exists():
                fs_tmp.unlink()
        except OSError:
            pass


def _write_json_atomic(
    payload: dict[str, Any],
    output_dir: Path,
    filename: str,
    source_path: Path,
) -> Path:
    """Write a UTF-8 JSON manifest atomically without overwriting existing or source files."""
    final_path = resolve_non_conflicting_path(
        output_dir,
        filename,
        source_path=source_path,
    )
    tmp_path = output_dir / f".bgtool_tmp_{uuid.uuid4().hex}.json"
    fs_tmp = _to_fs_path(tmp_path)

    try:
        encoded = json.dumps(payload, ensure_ascii=False, indent=2)
        fs_tmp.write_text(encoded, encoding="utf-8")
        return _commit_temp_file(fs_tmp, output_dir, filename, source_path, final_path)
    finally:
        try:
            if fs_tmp.exists():
                fs_tmp.unlink()
        except OSError:
            pass


@dataclass(frozen=True)
class _PreparedObjectExport:
    """Validated per-object slice geometry before disk writes begin."""

    instance: ObjectInstance
    final_alpha: np.ndarray
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def out_w(self) -> int:
        return self.x1 - self.x0

    @property
    def out_h(self) -> int:
        return self.y1 - self.y0


class PngExporter(ExportService):
    """Exports pixel-exact, uncompressed (zlib level 0) 8-bit RGBA PNG files."""

    def export(
        self,
        document: ImageDocument,
        mask: Mask | None,
        config: OutputConfig,
        instances: tuple[ObjectInstance, ...] = (),
        drawing_overlay: np.ndarray | None = None,
    ) -> tuple[tuple[Path, ...], Path | None]:
        if drawing_overlay is not None:
            if drawing_overlay.shape != (document.height, document.width, 4) or drawing_overlay.dtype != np.uint8:
                raise BgToolError(
                    f"drawing_overlay must be uint8 ({document.height}, {document.width}, 4), got {drawing_overlay.shape} {drawing_overlay.dtype}.",
                    error_code="INVALID_DRAWING_OVERLAY",
                )

        if config.multi_object_mode == MultiObjectOutputMode.EXPORT_INDIVIDUAL:
            return self._export_individual(
                document, config, instances, drawing_overlay=drawing_overlay
            )

        if config.crop_rect is not None:
            config.crop_rect.validate_against(document.width, document.height)
            out_w, out_h = config.crop_rect.width, config.crop_rect.height
        else:
            out_w, out_h = document.width, document.height

        active_mask: Mask | None
        if mask is not None:
            _validate_mask_for_document(mask, document)
            active_mask = mask
        elif instances:
            selected_ids = tuple(inst.instance_id for inst in instances if inst.selected)
            active_mask = DefaultInstanceService().compose_mask(
                document=document,
                instances=instances,
                mode=config.multi_object_mode,
                selected_ids=selected_ids,
                preserve_original_bg=config.preserve_original_bg_on_remove,
            )
        else:
            active_mask = None

        _check_disk_space(config.output_dir, out_w * out_h * 4 + 1_048_576)

        if active_mask is not None:
            out_rgba, _ = _apply_mask_to_rgba(
                document, active_mask.data, config
            )
        else:
            out_rgba = document.rgba.copy()

        if config.include_drawing_layer and drawing_overlay is not None:
            out_rgba = composite_rgba_over(out_rgba, drawing_overlay)

        if config.crop_rect is not None:
            x, y, r, b = config.crop_rect.as_box()
            out_rgba = np.ascontiguousarray(out_rgba[y:b, x:r, :])

        if config.crop_rect is not None:
            filename = build_crop_filename(
                document.source_path,
                config.crop_rect,
                bg_removed=active_mask is not None,
            )
        elif active_mask is not None:
            filename = build_bgremoved_filename(document.source_path)
        else:
            filename = build_output_filename(document.source_path, "_export")

        final_path = _write_png_atomic(
            out_rgba=out_rgba,
            out_w=out_w,
            out_h=out_h,
            output_dir=config.output_dir,
            filename=filename,
            source_path=document.source_path,
            icc_profile=document.icc_profile,
        )
        return ((final_path,), None)

    def _export_individual(
        self,
        document: ImageDocument,
        config: OutputConfig,
        instances: tuple[ObjectInstance, ...],
        drawing_overlay: np.ndarray | None = None,
    ) -> tuple[tuple[Path, ...], Path | None]:
        selected = tuple(inst for inst in instances if inst.selected)
        if not selected:
            raise BgToolError(
                "No objects selected for individual export.",
                error_code="NO_SELECTED_OBJECTS",
            )

        if (
            isinstance(config.crop_padding, bool)
            or not isinstance(config.crop_padding, int)
            or config.crop_padding < 0
        ):
            raise InvalidCropError(
                f"crop_padding must be a non-negative integer, got {config.crop_padding!r}."
            )

        if not config.tight_crop_objects and config.crop_rect is not None:
            config.crop_rect.validate_against(document.width, document.height)

        prepared: list[_PreparedObjectExport] = []
        for inst in selected:
            _validate_mask_for_document(inst.mask, document)
            final_alpha = np.minimum(inst.mask.data, document.original_alpha).astype(
                np.uint8, copy=False
            )

            if config.tight_crop_objects:
                tight_rect = compute_bbox_from_alpha(final_alpha)
                if tight_rect is None:
                    raise BgToolError(
                        f"Object '{inst.instance_id}' mask is empty after clamping.",
                        error_code="EMPTY_OBJECT_MASK",
                    )
                x0 = max(0, tight_rect.x - config.crop_padding)
                y0 = max(0, tight_rect.y - config.crop_padding)
                x1 = min(
                    document.width,
                    tight_rect.x + tight_rect.width + config.crop_padding,
                )
                y1 = min(
                    document.height,
                    tight_rect.y + tight_rect.height + config.crop_padding,
                )
            elif config.crop_rect is not None:
                x0, y0, x1, y1 = config.crop_rect.as_box()
            else:
                x0, y0, x1, y1 = 0, 0, document.width, document.height

            prepared.append(
                _PreparedObjectExport(
                    instance=inst,
                    final_alpha=final_alpha,
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                )
            )

        total_rgba_bytes = sum(item.out_w * item.out_h * 4 for item in prepared)
        _check_disk_space(config.output_dir, total_rgba_bytes + 1_048_576)

        written_paths: list[Path] = []
        manifest_objects: list[dict[str, Any]] = []

        for idx, item in enumerate(prepared, start=1):
            out_rgba, _ = _apply_mask_to_rgba(
                document, item.final_alpha, config
            )
            if config.include_drawing_layer and drawing_overlay is not None:
                out_rgba = composite_rgba_over(out_rgba, drawing_overlay)
            sliced_rgba = np.ascontiguousarray(
                out_rgba[item.y0 : item.y1, item.x0 : item.x1, :]
            )
            filename = build_object_filename(document.source_path, idx)
            out_path = _write_png_atomic(
                out_rgba=sliced_rgba,
                out_w=item.out_w,
                out_h=item.out_h,
                output_dir=config.output_dir,
                filename=filename,
                source_path=document.source_path,
                icc_profile=document.icc_profile,
            )
            written_paths.append(out_path)

            inst = item.instance
            manifest_objects.append(
                {
                    "instance_id": inst.instance_id,
                    "name": inst.name,
                    "filename": out_path.name,
                    "source_model": inst.source_model,
                    "bbox": {
                        "x": inst.bbox.x,
                        "y": inst.bbox.y,
                        "width": inst.bbox.width,
                        "height": inst.bbox.height,
                    },
                    "offset_x": item.x0,
                    "offset_y": item.y0,
                    "output_width": item.out_w,
                    "output_height": item.out_h,
                }
            )

        manifest_path: Path | None = None
        if config.write_manifest:
            manifest_payload: dict[str, Any] = {
                "schema_version": 1,
                "source_filename": document.source_path.name,
                "source_sha256": document.source_sha256,
                "canvas_width": document.width,
                "canvas_height": document.height,
                "multi_object_mode": config.multi_object_mode.value,
                "tight_crop_objects": bool(config.tight_crop_objects),
                "crop_padding": int(config.crop_padding),
                "edge_decontamination": config.edge_decontamination.value,
                "objects": manifest_objects,
            }
            manifest_filename = build_output_filename(
                document.source_path, "_objects_manifest", ext=".json"
            )
            manifest_path = _write_json_atomic(
                payload=manifest_payload,
                output_dir=config.output_dir,
                filename=manifest_filename,
                source_path=document.source_path,
            )

        return (tuple(written_paths), manifest_path)
