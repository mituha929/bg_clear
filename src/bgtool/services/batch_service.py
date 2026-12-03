"""Qt-free sequential batch processing service with error isolation, retry, and cancellation."""

from __future__ import annotations

import gc
import json
import os
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import psutil
from PIL import Image

from bgtool.core.contracts import (
    BackgroundAnalyzer,
    BgToolError,
    CancellationToken,
    CropRect,
    DevicePreference,
    DiagnosticWarning,
    EdgeDecontaminationMode,
    ExportService,
    ImageDocument,
    ImageIOService,
    JobCancelledError,
    JobRequest,
    JobStatus,
    MultiObjectOutputMode,
    OutputConfig,
    RemovalMode,
    SegmentationResult,
    Segmenter,
    ShadowPolicy,
    UnsupportedFormatPolicy,
)
from bgtool.io.naming import _to_fs_path, resolve_non_conflicting_path

_SKIP_DISCOVERY_SUFFIXES: frozenset[str] = frozenset(
    {".json", ".md", ".txt", ".html", ".htm"}
)


class BatchCancellationToken:
    """Thread-safe cooperative CancellationToken backed by threading.Event."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        """Signal cooperative cancellation."""
        self._event.set()

    def is_cancelled(self) -> bool:
        """Return True once cancellation has been requested."""
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        """Raise JobCancelledError if cancellation has been requested."""
        if self._event.is_set():
            raise JobCancelledError("Batch job was cancelled.")


@dataclass(frozen=True)
class BatchConfig:
    """Configuration applied to all items in a sequential batch run."""

    output_dir: Path
    mode: RemovalMode = RemovalMode.SMART_AUTO
    model_id: str | None = None
    device_preference: DevicePreference = DevicePreference.AUTO
    shadow_policy: ShadowPolicy = ShadowPolicy.REMOVE_CAST_SHADOW
    crop_rect: CropRect | None = None
    multi_object_mode: MultiObjectOutputMode = MultiObjectOutputMode.KEEP_ALL
    tight_crop_objects: bool = False
    crop_padding: int = 0
    edge_decontamination: EdgeDecontaminationMode = EdgeDecontaminationMode.OFF
    skip_export_on_needs_review: bool = False
    write_manifest: bool = True
    save_debug_masks: bool = False
    debug_output_dir: Path | None = None
    min_free_disk_bytes: int = 50 * 1024 * 1024
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BatchItemState:
    """Immutable per-item execution snapshot and result metadata."""

    item_id: str
    source_path: Path
    status: JobStatus
    output_paths: tuple[Path, ...] = ()
    manifest_path: Path | None = None
    models_used: tuple[str, ...] = ()
    model_revisions: dict[str, str] = field(default_factory=dict)
    object_ids: tuple[str, ...] = ()
    elapsed_seconds: float = 0.0
    error_code: str | None = None
    error_message: str | None = None
    warnings: tuple[DiagnosticWarning, ...] = ()
    needs_review: bool = False
    width: int | None = None
    height: int | None = None
    debug_dir: Path | None = None


@dataclass(frozen=True)
class BatchSummary:
    """Aggregate summary for a completed, failed, or cancelled batch run."""

    batch_id: str
    items: tuple[BatchItemState, ...]
    total: int
    succeeded: int
    needs_review: int
    failed: int
    cancelled: int
    pending: int
    elapsed_seconds: float
    summary_path: Path | None
    peak_rss_mb: float
    peak_private_mb: float


def _canonical_path_key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(str(path.resolve(strict=False))))


def discover_batch_paths(
    inputs: Sequence[Path],
    recursive: bool = False,
) -> tuple[Path, ...]:
    """Deterministically discover batch files from directories and explicit file paths.

    Explicitly supplied file paths are always preserved (even if corrupt or unsupported)
    so the batch runner reports isolated per-item errors rather than silently dropping them.
    """
    discovered: list[Path] = []
    seen_keys: set[str] = set()

    def _add(path: Path) -> None:
        key = _canonical_path_key(path)
        if key not in seen_keys:
            seen_keys.add(key)
            discovered.append(path)

    for raw_input in inputs:
        p = Path(raw_input)
        fs_p = _to_fs_path(p)
        if fs_p.is_dir():
            iterator = p.rglob("*") if recursive else p.iterdir()
            candidates: list[tuple[str, Path]] = []
            for child in iterator:
                fs_child = _to_fs_path(child)
                if fs_child.is_dir():
                    continue
                if child.name.startswith("."):
                    continue
                if child.suffix.lower() in _SKIP_DISCOVERY_SUFFIXES:
                    continue
                rel_key = child.relative_to(p).as_posix().lower()
                candidates.append((rel_key, child))
            candidates.sort(key=lambda item: (item[0], item[1].as_posix()))
            for _, child in candidates:
                _add(child)
        else:
            _add(p)

    return tuple(discovered)


def _find_disk_probe(target_dir: Path) -> Path:
    probe = Path(target_dir).resolve(strict=False)
    while not _to_fs_path(probe).exists():
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    return _to_fs_path(probe)


def _check_batch_disk_space(output_dir: Path, required_bytes: int) -> None:
    usage = shutil.disk_usage(_find_disk_probe(output_dir))
    if usage.free < required_bytes:
        raise BgToolError(
            f"Insufficient disk space: {usage.free} bytes free, {required_bytes} bytes required.",
            error_code="INSUFFICIENT_DISK_SPACE",
        )


def _sample_memory(
    process: psutil.Process,
    peak_rss_mb: float,
    peak_private_mb: float,
) -> tuple[float, float]:
    mem = process.memory_info()
    rss_mb = mem.rss / (1024.0 * 1024.0)
    private_bytes = getattr(mem, "private", mem.rss)
    private_mb = private_bytes / (1024.0 * 1024.0)
    return max(peak_rss_mb, rss_mb), max(peak_private_mb, private_mb)


def _rel_or_posix(path: Path, base_dir: Path) -> str:
    try:
        return path.resolve(strict=False).relative_to(base_dir.resolve(strict=False)).as_posix()
    except ValueError:
        return path.as_posix()


def _sanitize_debug_name(name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in name)
    return cleaned or "debug_mask"


def _save_debug_masks(
    debug_masks: dict[str, np.ndarray],
    item_id: str,
    config: BatchConfig,
) -> Path | None:
    if not config.save_debug_masks or not debug_masks:
        return None
    root_dir = config.debug_output_dir or (config.output_dir / "debug_masks")
    item_dir = root_dir / item_id
    _to_fs_path(item_dir).mkdir(parents=True, exist_ok=True)
    for key, arr in debug_masks.items():
        arr_u8 = np.asarray(arr)
        if arr_u8.dtype != np.uint8:
            arr_u8 = np.clip(arr_u8, 0, 255).astype(np.uint8)
        out_path = resolve_non_conflicting_path(
            item_dir, f"{_sanitize_debug_name(key)}.png"
        )
        Image.fromarray(arr_u8).save(_to_fs_path(out_path), format="PNG", compress_level=0)
    return item_dir


def _write_summary_json(
    summary: BatchSummary,
    config: BatchConfig,
    filename: str = "batch_summary.json",
) -> Path:
    final_path = resolve_non_conflicting_path(config.output_dir, filename)
    tmp_path = config.output_dir / f".bgtool_tmp_{uuid.uuid4().hex}.json"
    fs_tmp = _to_fs_path(tmp_path)

    payload: dict[str, Any] = {
        "schema_version": 1,
        "batch_id": summary.batch_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "mode": config.mode.value,
            "model_id": config.model_id,
            "device_preference": config.device_preference.value,
            "shadow_policy": config.shadow_policy.value,
            "crop_rect": (
                {
                    "x": config.crop_rect.x,
                    "y": config.crop_rect.y,
                    "width": config.crop_rect.width,
                    "height": config.crop_rect.height,
                }
                if config.crop_rect is not None
                else None
            ),
            "multi_object_mode": config.multi_object_mode.value,
            "tight_crop_objects": bool(config.tight_crop_objects),
            "crop_padding": int(config.crop_padding),
            "edge_decontamination": config.edge_decontamination.value,
            "skip_export_on_needs_review": bool(config.skip_export_on_needs_review),
        },
        "counts": {
            "total": summary.total,
            "succeeded": summary.succeeded,
            "needs_review": summary.needs_review,
            "failed": summary.failed,
            "cancelled": summary.cancelled,
            "pending": summary.pending,
        },
        "elapsed_seconds": round(summary.elapsed_seconds, 6),
        "peak_rss_mb": round(summary.peak_rss_mb, 3),
        "peak_private_mb": round(summary.peak_private_mb, 3),
        "items": [
            {
                "item_id": item.item_id,
                "source_path": item.source_path.as_posix(),
                "status": item.status.value,
                "output_paths": [
                    _rel_or_posix(p, config.output_dir) for p in item.output_paths
                ],
                "manifest_path": (
                    _rel_or_posix(item.manifest_path, config.output_dir)
                    if item.manifest_path is not None
                    else None
                ),
                "dimensions": (
                    {"width": item.width, "height": item.height}
                    if item.width is not None and item.height is not None
                    else None
                ),
                "models_used": list(item.models_used),
                "model_revisions": dict(item.model_revisions),
                "crop_rect": (
                    {
                        "x": config.crop_rect.x,
                        "y": config.crop_rect.y,
                        "width": config.crop_rect.width,
                        "height": config.crop_rect.height,
                    }
                    if config.crop_rect is not None
                    else None
                ),
                "object_ids": list(item.object_ids),
                "warnings": [
                    {
                        "code": w.code,
                        "level": w.level.value,
                        "message": w.message,
                        "details": w.details,
                    }
                    for w in item.warnings
                ],
                "needs_review": item.needs_review,
                "error_code": item.error_code,
                "error_message": item.error_message,
                "elapsed_seconds": round(item.elapsed_seconds, 6),
                "debug_dir": (
                    _rel_or_posix(item.debug_dir, config.output_dir)
                    if item.debug_dir is not None
                    else None
                ),
            }
            for item in summary.items
        ],
    }

    try:
        fs_tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if _to_fs_path(final_path).exists():
            final_path = resolve_non_conflicting_path(config.output_dir, filename)
        os.replace(fs_tmp, _to_fs_path(final_path))
    finally:
        try:
            if fs_tmp.exists():
                fs_tmp.unlink()
        except OSError:
            pass

    return final_path


class BatchService:
    """Sequential, memory-bounded batch processor with error isolation and retry."""

    def __init__(
        self,
        loader: ImageIOService,
        analyzer: BackgroundAnalyzer,
        segmenter: Segmenter,
        exporter: ExportService,
        model_registry: Any = None,
        unload_models_between_items: bool = True,
    ) -> None:
        self._loader = loader
        self._analyzer = analyzer
        self._segmenter = segmenter
        self._exporter = exporter
        self._model_registry = model_registry
        self._unload_models_between_items = bool(unload_models_between_items)

    def _run_indices(
        self,
        items: list[BatchItemState],
        indices_to_run: Sequence[int],
        config: BatchConfig,
        cancel_token: CancellationToken | None,
        progress_callback: Callable[[int, int, BatchItemState], None] | None,
        summary_filename: str = "batch_summary.json",
    ) -> BatchSummary:
        t_batch = time.perf_counter()
        batch_id = uuid.uuid4().hex[:12]
        total = len(items)
        process = psutil.Process()
        peak_rss_mb, peak_private_mb = _sample_memory(process, 0.0, 0.0)

        def _mark_remaining_cancelled(start_pos: int) -> None:
            for pos in range(start_pos, len(indices_to_run)):
                rem_idx = indices_to_run[pos]
                prev = items[rem_idx]
                cancelled_state = BatchItemState(
                    item_id=prev.item_id,
                    source_path=prev.source_path,
                    status=JobStatus.CANCELLED,
                    error_code="JOB_CANCELLED",
                    error_message="Batch job was cancelled.",
                )
                items[rem_idx] = cancelled_state
                if progress_callback is not None:
                    progress_callback(rem_idx, total, cancelled_state)

        for pos, idx in enumerate(indices_to_run):
            src_path = Path(items[idx].source_path)
            item_id = items[idx].item_id

            if cancel_token is not None and cancel_token.is_cancelled():
                _mark_remaining_cancelled(pos)
                break

            running_state = BatchItemState(
                item_id=item_id,
                source_path=src_path,
                status=JobStatus.RUNNING,
            )
            items[idx] = running_state
            if progress_callback is not None:
                progress_callback(idx, total, running_state)

            t_item = time.perf_counter()
            doc: ImageDocument | None = None
            analysis: Any = None
            res: SegmentationResult | None = None

            try:
                if cancel_token is not None:
                    cancel_token.raise_if_cancelled()

                doc = self._loader.load(
                    src_path,
                    unsupported_policy=UnsupportedFormatPolicy.REJECT,
                )

                if cancel_token is not None:
                    cancel_token.raise_if_cancelled()

                if config.crop_rect is not None:
                    config.crop_rect.validate_against(doc.width, doc.height)

                analysis = self._analyzer.analyze(doc)
                req = JobRequest(
                    job_id=f"{batch_id}:{item_id}",
                    document_id=doc.document_id,
                    document_version=doc.version,
                    mode=config.mode,
                    model_id=config.model_id,
                    device_preference=config.device_preference,
                    shadow_policy=config.shadow_policy,
                    parameters=dict(config.parameters),
                )
                res = self._segmenter.segment(
                    doc,
                    analysis,
                    req,
                    cancel_token=cancel_token,
                )

                if cancel_token is not None:
                    cancel_token.raise_if_cancelled()

                out_w, out_h = (
                    (config.crop_rect.width, config.crop_rect.height)
                    if config.crop_rect is not None
                    else (doc.width, doc.height)
                )
                est_bytes = out_w * out_h * 4
                if (
                    config.multi_object_mode == MultiObjectOutputMode.EXPORT_INDIVIDUAL
                    and res.objects
                ):
                    est_bytes *= max(1, sum(1 for obj in res.objects if obj.selected))
                _check_batch_disk_space(
                    config.output_dir,
                    max(int(config.min_free_disk_bytes), est_bytes),
                )

                debug_dir = _save_debug_masks(res.debug_masks, item_id, config)

                all_warnings = doc.warnings + res.warnings
                out_paths: tuple[Path, ...] = ()
                manifest_path: Path | None = None

                if not (res.needs_review and config.skip_export_on_needs_review):
                    out_cfg = OutputConfig(
                        output_dir=config.output_dir,
                        crop_rect=config.crop_rect,
                        multi_object_mode=config.multi_object_mode,
                        tight_crop_objects=config.tight_crop_objects,
                        crop_padding=config.crop_padding,
                        edge_decontamination=config.edge_decontamination,
                        write_manifest=config.write_manifest,
                    )
                    mask_to_export = (
                        None
                        if config.multi_object_mode
                        == MultiObjectOutputMode.EXPORT_INDIVIDUAL
                        else res.composite_mask
                    )
                    out_paths, manifest_path = self._exporter.export(
                        doc,
                        mask_to_export,
                        out_cfg,
                        instances=res.objects,
                    )

                final_status = (
                    JobStatus.NEEDS_REVIEW if res.needs_review else JobStatus.SUCCESS
                )
                done_state = BatchItemState(
                    item_id=item_id,
                    source_path=src_path,
                    status=final_status,
                    output_paths=out_paths,
                    manifest_path=manifest_path,
                    models_used=res.models_used,
                    model_revisions=dict(res.model_revisions),
                    object_ids=tuple(obj.instance_id for obj in res.objects),
                    elapsed_seconds=time.perf_counter() - t_item,
                    warnings=all_warnings,
                    needs_review=res.needs_review,
                    width=doc.width,
                    height=doc.height,
                    debug_dir=debug_dir,
                )
                items[idx] = done_state
                if progress_callback is not None:
                    progress_callback(idx, total, done_state)

            except JobCancelledError:
                _mark_remaining_cancelled(pos)
                break
            except BgToolError as exc:
                failed_state = BatchItemState(
                    item_id=item_id,
                    source_path=src_path,
                    status=JobStatus.FAILED,
                    elapsed_seconds=time.perf_counter() - t_item,
                    error_code=exc.error_code,
                    error_message=str(exc),
                    warnings=doc.warnings if doc is not None else (),
                    width=doc.width if doc is not None else None,
                    height=doc.height if doc is not None else None,
                )
                items[idx] = failed_state
                if progress_callback is not None:
                    progress_callback(idx, total, failed_state)
            except Exception as exc:
                if cancel_token is not None and cancel_token.is_cancelled():
                    _mark_remaining_cancelled(pos)
                    break
                failed_state = BatchItemState(
                    item_id=item_id,
                    source_path=src_path,
                    status=JobStatus.FAILED,
                    elapsed_seconds=time.perf_counter() - t_item,
                    error_code=type(exc).__name__,
                    error_message=str(exc),
                    warnings=doc.warnings if doc is not None else (),
                    width=doc.width if doc is not None else None,
                    height=doc.height if doc is not None else None,
                )
                items[idx] = failed_state
                if progress_callback is not None:
                    progress_callback(idx, total, failed_state)
            finally:
                peak_rss_mb, peak_private_mb = _sample_memory(
                    process, peak_rss_mb, peak_private_mb
                )
                doc = None
                analysis = None
                res = None
                if self._unload_models_between_items:
                    reg = self._model_registry or getattr(
                        self._segmenter, "_registry", None
                    )
                    if reg is not None and hasattr(reg, "unload_all"):
                        reg.unload_all()
                gc.collect()
                peak_rss_mb, peak_private_mb = _sample_memory(
                    process, peak_rss_mb, peak_private_mb
                )

        succeeded = sum(1 for it in items if it.status == JobStatus.SUCCESS)
        needs_review_count = sum(1 for it in items if it.status == JobStatus.NEEDS_REVIEW)
        failed = sum(1 for it in items if it.status == JobStatus.FAILED)
        cancelled = sum(1 for it in items if it.status == JobStatus.CANCELLED)
        pending = sum(1 for it in items if it.status == JobStatus.PENDING)
        elapsed = time.perf_counter() - t_batch

        draft_summary = BatchSummary(
            batch_id=batch_id,
            items=tuple(items),
            total=total,
            succeeded=succeeded,
            needs_review=needs_review_count,
            failed=failed,
            cancelled=cancelled,
            pending=pending,
            elapsed_seconds=elapsed,
            summary_path=None,
            peak_rss_mb=peak_rss_mb,
            peak_private_mb=peak_private_mb,
        )

        summary_path: Path | None = None
        if config.write_manifest:
            summary_path = _write_summary_json(
                draft_summary, config, filename=summary_filename
            )

        return BatchSummary(
            batch_id=draft_summary.batch_id,
            items=draft_summary.items,
            total=draft_summary.total,
            succeeded=draft_summary.succeeded,
            needs_review=draft_summary.needs_review,
            failed=draft_summary.failed,
            cancelled=draft_summary.cancelled,
            pending=draft_summary.pending,
            elapsed_seconds=draft_summary.elapsed_seconds,
            summary_path=summary_path,
            peak_rss_mb=draft_summary.peak_rss_mb,
            peak_private_mb=draft_summary.peak_private_mb,
        )

    def run_batch(
        self,
        source_paths: Sequence[Path],
        config: BatchConfig,
        cancel_token: CancellationToken | None = None,
        progress_callback: Callable[[int, int, BatchItemState], None] | None = None,
    ) -> BatchSummary:
        """Process `source_paths` strictly sequentially with isolated error handling."""
        items = [
            BatchItemState(
                item_id=f"item_{idx + 1:03d}",
                source_path=Path(src),
                status=JobStatus.PENDING,
            )
            for idx, src in enumerate(source_paths)
        ]
        return self._run_indices(
            items=items,
            indices_to_run=list(range(len(items))),
            config=config,
            cancel_token=cancel_token,
            progress_callback=progress_callback,
            summary_filename="batch_summary.json",
        )

    def retry_failed(
        self,
        previous: BatchSummary,
        config: BatchConfig,
        cancel_token: CancellationToken | None = None,
        progress_callback: Callable[[int, int, BatchItemState], None] | None = None,
    ) -> BatchSummary:
        """Re-run only FAILED/CANCELLED items from `previous`, preserving prior successes."""
        items = list(previous.items)
        retry_indices = [
            idx
            for idx, it in enumerate(items)
            if it.status in (JobStatus.FAILED, JobStatus.CANCELLED)
        ]
        return self._run_indices(
            items=items,
            indices_to_run=retry_indices,
            config=config,
            cancel_token=cancel_token,
            progress_callback=progress_callback,
            summary_filename="batch_summary.json",
        )
