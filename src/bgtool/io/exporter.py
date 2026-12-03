"""Lossless uncompressed 8-bit RGBA PNG export with atomic commit and file protection."""

from __future__ import annotations

import os
import shutil
import uuid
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
    Mask,
    ObjectInstance,
    OutputConfig,
)
from bgtool.core.matting import decontaminate_semi_transparent_edges
from bgtool.io.naming import (
    _paths_match,
    _to_fs_path,
    build_bgremoved_filename,
    build_crop_filename,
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


class PngExporter(ExportService):
    """Exports pixel-exact, uncompressed (zlib level 0) 8-bit RGBA PNG files."""

    def export(
        self,
        document: ImageDocument,
        mask: Mask | None,
        config: OutputConfig,
        instances: tuple[ObjectInstance, ...] = (),
    ) -> tuple[tuple[Path, ...], Path | None]:
        del instances  # Reserved for multi-object export modes in later milestones.

        if config.crop_rect is not None:
            config.crop_rect.validate_against(document.width, document.height)
            out_w, out_h = config.crop_rect.width, config.crop_rect.height
        else:
            out_w, out_h = document.width, document.height

        required_bytes = out_w * out_h * 4 + 1_048_576
        disk_probe = _find_disk_usage_probe(config.output_dir)
        usage = shutil.disk_usage(disk_probe)
        if usage.free < required_bytes:
            raise BgToolError(
                f"Insufficient disk space: {usage.free} bytes free, {required_bytes} bytes required.",
                error_code="INSUFFICIENT_DISK_SPACE",
            )

        out_rgba = document.rgba.copy()

        if mask is not None:
            if mask.data.shape != (document.height, document.width):
                raise ValueError(
                    f"Mask shape {mask.data.shape} does not match document ({document.height}, {document.width})."
                )
            if mask.data.dtype != np.uint8:
                raise ValueError(f"Mask dtype must be uint8, got {mask.data.dtype}.")

            final_alpha = np.minimum(mask.data, document.original_alpha)
            if config.edge_decontamination == EdgeDecontaminationMode.SEMI_TRANSPARENT_ONLY:
                out_rgba = decontaminate_semi_transparent_edges(out_rgba, final_alpha)
            out_rgba[:, :, 3] = final_alpha

        if config.crop_rect is not None:
            x, y, r, b = config.crop_rect.as_box()
            out_rgba = np.ascontiguousarray(out_rgba[y:b, x:r, :])

        if config.crop_rect is not None:
            filename = build_crop_filename(
                document.source_path,
                config.crop_rect,
                bg_removed=mask is not None,
            )
        elif mask is not None:
            filename = build_bgremoved_filename(document.source_path)
        else:
            filename = build_output_filename(document.source_path, "_export")

        final_path = resolve_non_conflicting_path(
            config.output_dir,
            filename,
            source_path=document.source_path,
        )

        tmp_path = config.output_dir / f".bgtool_tmp_{uuid.uuid4().hex}.png"
        fs_tmp = _to_fs_path(tmp_path)

        try:
            save_kwargs: dict[str, Any] = {
                "format": "PNG",
                "compress_level": 0,
                "optimize": False,
            }
            if document.icc_profile is not None:
                save_kwargs["icc_profile"] = document.icc_profile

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

            fs_final = _to_fs_path(final_path)
            if (
                fs_final.exists()
                or fs_final.is_symlink()
                or _paths_match(final_path, document.source_path)
            ):
                final_path = resolve_non_conflicting_path(
                    config.output_dir,
                    filename,
                    source_path=document.source_path,
                )
                fs_final = _to_fs_path(final_path)

            if fs_final.exists() or fs_final.is_symlink():
                raise FileProtectionError(f"Refusing to overwrite existing file: {final_path}")
            if _paths_match(final_path, document.source_path):
                raise FileProtectionError(f"Refusing to overwrite source file: {document.source_path}")

            os.replace(fs_tmp, fs_final)
        finally:
            try:
                if fs_tmp.exists():
                    fs_tmp.unlink()
            except OSError:
                pass

        return ((final_path,), None)
