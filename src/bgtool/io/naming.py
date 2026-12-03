"""Output filename builders and collision-safe path resolution for bgtool."""

from __future__ import annotations

import os
from pathlib import Path

from bgtool.core.contracts import CropRect


def _to_fs_path(path: Path) -> Path:
    """Return an OS-safe Path, adding the Windows extended-length prefix when needed."""
    if os.name != "nt":
        return path
    abs_str = os.path.abspath(str(path))
    if abs_str.startswith("\\\\?\\"):
        return Path(abs_str)
    if len(abs_str) >= 248:
        if abs_str.startswith("\\\\"):
            return Path("\\\\?\\UNC\\" + abs_str[2:])
        return Path("\\\\?\\" + abs_str)
    return path


def _strip_win_prefix(path_str: str) -> str:
    """Strip Windows extended-length prefix for canonical path comparison."""
    if path_str.startswith("\\\\?\\UNC\\"):
        return "\\\\" + path_str[8:]
    if path_str.startswith("\\\\?\\"):
        return path_str[4:]
    return path_str


def _paths_match(path_a: Path, path_b: Path) -> bool:
    """Return True if two paths refer to the same filesystem location."""
    fs_a = _to_fs_path(path_a)
    fs_b = _to_fs_path(path_b)
    try:
        if fs_a.exists() and fs_b.exists():
            return os.path.samefile(fs_a, fs_b)
    except OSError:
        pass

    norm_a = os.path.normcase(os.path.abspath(_strip_win_prefix(str(fs_a.resolve(strict=False)))))
    norm_b = os.path.normcase(os.path.abspath(_strip_win_prefix(str(fs_b.resolve(strict=False)))))
    return norm_a == norm_b


def build_output_filename(source_path: Path, suffix: str, ext: str = ".png") -> str:
    """Build an output filename from the source stem, suffix, and extension."""
    src = Path(source_path)
    normalized_ext = ext if (not ext or ext.startswith(".")) else f".{ext}"
    return f"{src.stem}{suffix}{normalized_ext}"


def build_bgremoved_filename(source_path: Path) -> str:
    """Build `<stem>_bgremoved.png` filename."""
    return build_output_filename(source_path, "_bgremoved", ext=".png")


def build_object_filename(source_path: Path, index: int) -> str:
    """Build `<stem>_obj{index:03d}.png` filename."""
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError(f"Object index must be a non-negative integer, got {index!r}.")
    return build_output_filename(source_path, f"_obj{index:03d}", ext=".png")


def build_crop_filename(
    source_path: Path,
    crop_rect: CropRect,
    bg_removed: bool = False,
) -> str:
    """Build `<stem>_crop_{x}_{y}_{w}_{h}.png` or `<stem>_bgremoved_crop_{x}_{y}_{w}_{h}.png`."""
    prefix = "_bgremoved_crop_" if bg_removed else "_crop_"
    suffix = f"{prefix}{crop_rect.x}_{crop_rect.y}_{crop_rect.width}_{crop_rect.height}"
    return build_output_filename(source_path, suffix, ext=".png")


def resolve_non_conflicting_path(
    output_dir: Path,
    filename: str,
    source_path: Path | None = None,
) -> Path:
    """Return a non-existing path inside `output_dir` that never matches `source_path`."""
    out_dir = Path(output_dir)
    _to_fs_path(out_dir).mkdir(parents=True, exist_ok=True)

    base = Path(filename)
    stem = base.stem
    suffix = base.suffix

    def _is_available(candidate: Path) -> bool:
        fs_cand = _to_fs_path(candidate)
        if fs_cand.exists() or fs_cand.is_symlink():
            return False
        if source_path is not None and _paths_match(candidate, Path(source_path)):
            return False
        return True

    first_candidate = out_dir / filename
    if _is_available(first_candidate):
        return first_candidate

    counter = 1
    while True:
        candidate = out_dir / f"{stem}_{counter:03d}{suffix}"
        if _is_available(candidate):
            return candidate
        counter += 1
