"""Unit tests for bgtool.services.batch_service (T24, T27, T29, T31)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from bgtool.core.analysis import LabBackgroundAnalyzer
from bgtool.core.contracts import (
    BackgroundAnalysis,
    BackgroundType,
    CancellationToken,
    CropRect,
    DevicePreference,
    DiagnosticWarning,
    ImageDocument,
    JobCancelledError,
    JobRequest,
    JobStatus,
    Mask,
    ObjectInstance,
    RemovalMode,
    SegmentationResult,
    WarningLevel,
)
from bgtool.core.segmentation import TraditionalSolidSegmenter
from bgtool.io.exporter import PngExporter
from bgtool.io.image_loader import PillowImageLoader
from bgtool.services.batch_service import (
    BatchCancellationToken,
    BatchConfig,
    BatchItemState,
    BatchService,
    discover_batch_paths,
)


class _DummyAnalyzer:
    def analyze(self, document: ImageDocument) -> BackgroundAnalysis:
        return BackgroundAnalysis(
            background_type=BackgroundType.SOLID,
            color_candidates=(),
            border_connected_bg_mask=None,
            foreground_bboxes=(),
            confidence=1.0,
        )


class _PatternSegmenter:
    """Produces a unique per-image mask derived from image dimensions & pixel mean."""

    def __init__(
        self,
        *,
        needs_review: bool = False,
        cancel_on_call: int | None = None,
        cancel_token_to_trigger: BatchCancellationToken | None = None,
        include_debug_masks: bool = False,
    ) -> None:
        self.calls: list[str] = []
        self._needs_review = needs_review
        self._cancel_on_call = cancel_on_call
        self._cancel_token = cancel_token_to_trigger
        self._include_debug = include_debug_masks

    def segment(
        self,
        document: ImageDocument,
        analysis: BackgroundAnalysis,
        request: JobRequest,
        cancel_token: CancellationToken | None = None,
    ) -> SegmentationResult:
        del analysis, request
        call_idx = len(self.calls) + 1
        self.calls.append(document.source_path.name)

        if self._cancel_on_call == call_idx and self._cancel_token is not None:
            self._cancel_token.cancel()
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        # Unique mask value per image (never constant or reused across images)
        h, w = document.height, document.width
        alpha = np.zeros((h, w), dtype=np.uint8)
        fill_val = int(120 + (int(document.rgba[:, :, 0].mean()) % 120))
        alpha[1 : max(2, h - 1), 1 : max(2, w - 1)] = fill_val
        alpha = np.minimum(alpha, document.original_alpha).astype(np.uint8)

        debug_masks = (
            {"disagreement": np.full((h, w), 255, dtype=np.uint8)}
            if self._include_debug
            else {}
        )
        warnings = (
            (
                DiagnosticWarning(
                    code="MODEL_DISAGREEMENT",
                    level=WarningLevel.WARNING,
                    message="Simulated disagreement",
                ),
            )
            if self._needs_review
            else ()
        )
        return SegmentationResult(
            composite_mask=Mask(data=alpha, source="pattern"),
            objects=(
                ObjectInstance(
                    instance_id="obj_01",
                    name="物件 01",
                    bbox=CropRect(x=0, y=0, width=w, height=h),
                    mask=Mask(data=alpha, source="pattern"),
                    source_model="pattern",
                ),
            ),
            analysis=None,
            models_used=("pattern-v1",),
            model_revisions={"pattern-v1": "r1"},
            needs_review=self._needs_review,
            warnings=warnings,
            debug_masks=debug_masks,
        )


def test_qt_is_not_imported_by_batch_service() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, bgtool.services.batch_service; "
            "assert not any(m.startswith('PySide6') for m in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_discover_batch_paths_deterministic_and_keeps_explicit_corrupt(
    tmp_path: Path,
) -> None:
    root_dir = tmp_path / "batch_in"
    sub_dir = root_dir / "nested"
    sub_dir.mkdir(parents=True)

    (root_dir / "b.png").write_bytes(b"png")
    (root_dir / "a.jpg").write_bytes(b"jpg")
    (root_dir / "notes.txt").write_bytes(b"skip")
    (root_dir / "batch_summary.json").write_bytes(b"{}")
    (root_dir / "README.md").write_bytes(b"# skip")
    (root_dir / ".hidden.png").write_bytes(b"skip")
    (sub_dir / "c.webp").write_bytes(b"webp")

    explicit_corrupt = tmp_path / "corrupt.bin"
    explicit_corrupt.write_bytes(b"broken")

    non_rec = discover_batch_paths(
        [root_dir, explicit_corrupt, root_dir / "a.jpg"], recursive=False
    )
    assert non_rec == (root_dir / "a.jpg", root_dir / "b.png", explicit_corrupt)

    rec = discover_batch_paths([root_dir], recursive=True)
    assert rec == (root_dir / "a.jpg", root_dir / "b.png", sub_dir / "c.webp")


def test_t24_mixed_valid_corrupt_isolation_and_retry_failed(tmp_path: Path) -> None:
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    valid_png = in_dir / "valid.png"
    valid_jpg = in_dir / "valid.jpg"
    corrupt_png = in_dir / "corrupt.png"
    missing_png = in_dir / "missing.png"

    Image.new("RGB", (12, 10), (255, 10, 10)).save(valid_png, format="PNG")
    Image.new("RGB", (14, 12), (10, 255, 10)).save(valid_jpg, format="JPEG")
    corrupt_png.write_bytes(b"corrupt-not-an-image")

    out_dir = tmp_path / "outputs"
    svc = BatchService(
        PillowImageLoader(),
        _DummyAnalyzer(),
        _PatternSegmenter(),
        PngExporter(),
    )
    cfg = BatchConfig(
        output_dir=out_dir,
        mode=RemovalMode.SMART_AUTO,
        min_free_disk_bytes=1024,
    )

    events: list[tuple[int, int, JobStatus]] = []
    summary = svc.run_batch(
        [valid_png, corrupt_png, valid_jpg, missing_png],
        cfg,
        progress_callback=lambda i, n, st: events.append((i, n, st.status)),
    )

    assert summary.total == 4
    assert summary.succeeded == 2
    assert summary.failed == 2
    assert summary.needs_review == 0
    assert summary.cancelled == 0
    assert summary.pending == 0
    assert summary.summary_path is not None and summary.summary_path.exists()
    assert summary.peak_rss_mb > 0.0

    assert summary.items[0].status == JobStatus.SUCCESS
    assert summary.items[1].status == JobStatus.FAILED
    assert summary.items[1].error_code == "UNSUPPORTED_FORMAT"
    assert summary.items[1].output_paths == ()
    assert summary.items[2].status == JobStatus.SUCCESS
    assert summary.items[3].status == JobStatus.FAILED
    assert summary.items[3].error_code == "FileNotFoundError"

    # Progress callbacks fired RUNNING + terminal status for each item
    assert (0, 4, JobStatus.RUNNING) in events
    assert (0, 4, JobStatus.SUCCESS) in events
    assert (1, 4, JobStatus.FAILED) in events

    # Fix corrupt file and retry ONLY failed items; prior SUCCESS files untouched!
    valid_out_0 = summary.items[0].output_paths[0]
    valid_out_2 = summary.items[2].output_paths[0]
    sha_0 = hashlib.sha256(valid_out_0.read_bytes()).hexdigest()
    sha_2 = hashlib.sha256(valid_out_2.read_bytes()).hexdigest()

    Image.new("RGB", (10, 10), (30, 60, 240)).save(corrupt_png, format="PNG")
    retried = svc.retry_failed(summary, cfg)

    assert retried.total == 4
    assert retried.succeeded == 3
    assert retried.failed == 1
    assert retried.items[0].output_paths == (valid_out_0,)
    assert retried.items[2].output_paths == (valid_out_2,)
    assert hashlib.sha256(valid_out_0.read_bytes()).hexdigest() == sha_0
    assert hashlib.sha256(valid_out_2.read_bytes()).hexdigest() == sha_2
    assert retried.items[1].status == JobStatus.SUCCESS
    assert retried.items[1].output_paths[0].exists()
    assert retried.items[3].status == JobStatus.FAILED
    assert retried.summary_path is not None and retried.summary_path != summary.summary_path


def test_t31_batch_auto_rejects_16bit_cmyk_gif_without_prompt(tmp_path: Path) -> None:
    p_ok = tmp_path / "ok.png"
    p_16 = tmp_path / "img16.png"
    p_cmyk = tmp_path / "cmyk.jpg"
    p_gif = tmp_path / "anim.gif"

    Image.new("RGB", (10, 10), (200, 100, 50)).save(p_ok, format="PNG")
    Image.fromarray(np.full((8, 8), 65535, dtype=np.uint16)).save(p_16, format="PNG")
    Image.new("CMYK", (8, 8), (0, 255, 255, 0)).save(p_cmyk, format="JPEG")
    Image.new("RGB", (8, 8), (0, 0, 255)).save(p_gif, format="GIF")

    svc = BatchService(
        PillowImageLoader(),
        _DummyAnalyzer(),
        _PatternSegmenter(),
        PngExporter(),
    )
    summary = svc.run_batch(
        [p_16, p_cmyk, p_gif, p_ok],
        BatchConfig(output_dir=tmp_path / "out_t31", min_free_disk_bytes=1024),
    )

    assert summary.total == 4
    assert summary.succeeded == 1
    assert summary.failed == 3
    for idx in (0, 1, 2):
        assert summary.items[idx].status == JobStatus.FAILED
        assert summary.items[idx].error_code == "UNSUPPORTED_FORMAT"
        assert summary.items[idx].output_paths == ()
    assert summary.items[3].status == JobStatus.SUCCESS


def test_t29_same_filename_across_subdirs_never_overwrites(tmp_path: Path) -> None:
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()

    src_a = dir_a / "img.png"
    src_b = dir_b / "img.png"
    Image.new("RGB", (8, 8), (255, 0, 0)).save(src_a, format="PNG")
    Image.new("RGB", (8, 8), (0, 255, 0)).save(src_b, format="PNG")

    svc = BatchService(
        PillowImageLoader(),
        _DummyAnalyzer(),
        _PatternSegmenter(),
        PngExporter(),
    )
    out_dir = tmp_path / "out_t29"
    summary = svc.run_batch(
        [src_a, src_b],
        BatchConfig(output_dir=out_dir, min_free_disk_bytes=1024),
    )

    assert summary.succeeded == 2
    out_a = summary.items[0].output_paths[0]
    out_b = summary.items[1].output_paths[0]
    assert out_a != out_b
    assert out_a == out_dir / "img_bgremoved.png"
    assert out_b == out_dir / "img_bgremoved_001.png"
    assert np.asarray(Image.open(out_a))[4, 4, 0] == 255
    assert np.asarray(Image.open(out_b))[4, 4, 1] == 255


def test_t27_disk_exhaustion_and_permission_error_do_not_write_cutout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "pic.png"
    Image.new("RGB", (10, 10), (100, 150, 200)).save(src, format="PNG")

    svc = BatchService(
        PillowImageLoader(),
        _DummyAnalyzer(),
        _PatternSegmenter(),
        PngExporter(),
    )

    # Low disk space mocked
    out_disk = tmp_path / "out_disk"
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(total=1_000_000, used=999_900, free=100),
    )
    summary_disk = svc.run_batch(
        [src],
        BatchConfig(output_dir=out_disk, write_manifest=False),
    )
    assert summary_disk.failed == 1
    assert summary_disk.items[0].error_code == "INSUFFICIENT_DISK_SPACE"
    assert not out_disk.exists()

    # PermissionError from exporter
    monkeypatch.undo()
    out_perm = tmp_path / "out_perm"

    class _PermExporter:
        def export(self, document, mask, config, instances=()):  # type: ignore[no-untyped-def]
            raise PermissionError("Read-only target directory")

    svc_perm = BatchService(
        PillowImageLoader(),
        _DummyAnalyzer(),
        _PatternSegmenter(),
        _PermExporter(),
    )
    summary_perm = svc_perm.run_batch(
        [src],
        BatchConfig(output_dir=out_perm, min_free_disk_bytes=1024, write_manifest=False),
    )
    assert summary_perm.failed == 1
    assert summary_perm.items[0].error_code == "PermissionError"
    assert summary_perm.items[0].output_paths == ()
    assert not list(out_perm.glob("*.png")) if out_perm.exists() else True


def test_needs_review_and_skip_export_flag(tmp_path: Path) -> None:
    src = tmp_path / "review.png"
    Image.new("RGB", (10, 10), (80, 90, 100)).save(src, format="PNG")

    svc = BatchService(
        PillowImageLoader(),
        _DummyAnalyzer(),
        _PatternSegmenter(needs_review=True),
        PngExporter(),
    )

    # skip_export_on_needs_review=False -> marks NEEDS_REVIEW and still exports PNG
    out_keep = tmp_path / "review_keep"
    s1 = svc.run_batch(
        [src],
        BatchConfig(
            output_dir=out_keep,
            skip_export_on_needs_review=False,
            min_free_disk_bytes=1024,
        ),
    )
    assert s1.succeeded == 0
    assert s1.needs_review == 1
    assert s1.items[0].status == JobStatus.NEEDS_REVIEW
    assert s1.items[0].needs_review is True
    assert len(s1.items[0].output_paths) == 1
    assert s1.items[0].output_paths[0].exists()

    # skip_export_on_needs_review=True -> marks NEEDS_REVIEW and writes NO PNG
    out_skip = tmp_path / "review_skip"
    s2 = svc.run_batch(
        [src],
        BatchConfig(
            output_dir=out_skip,
            skip_export_on_needs_review=True,
            min_free_disk_bytes=1024,
        ),
    )
    assert s2.succeeded == 0
    assert s2.needs_review == 1
    assert s2.items[0].status == JobStatus.NEEDS_REVIEW
    assert s2.items[0].output_paths == ()
    assert list(out_skip.glob("*.png")) == []


def test_per_image_distinct_masks_debug_isolation_and_cancel(tmp_path: Path) -> None:
    p1 = tmp_path / "one.png"
    p2 = tmp_path / "two.png"
    p3 = tmp_path / "three.png"
    Image.new("RGB", (10, 10), (20, 20, 20)).save(p1, format="PNG")
    Image.new("RGB", (10, 10), (100, 100, 100)).save(p2, format="PNG")
    Image.new("RGB", (10, 10), (200, 200, 200)).save(p3, format="PNG")

    # 1) Distinct masks + debug_masks isolated to separate dir
    out_dbg = tmp_path / "out_dbg"
    svc_dbg = BatchService(
        PillowImageLoader(),
        _DummyAnalyzer(),
        _PatternSegmenter(include_debug_masks=True),
        PngExporter(),
    )
    s_dbg = svc_dbg.run_batch(
        [p1, p2],
        BatchConfig(
            output_dir=out_dbg,
            save_debug_masks=True,
            min_free_disk_bytes=1024,
        ),
    )
    assert s_dbg.succeeded == 2
    a1 = np.asarray(Image.open(s_dbg.items[0].output_paths[0]))[:, :, 3]
    a2 = np.asarray(Image.open(s_dbg.items[1].output_paths[0]))[:, :, 3]
    assert not np.array_equal(a1, a2)
    assert s_dbg.items[0].debug_dir == out_dbg / "debug_masks" / "item_001"
    assert (s_dbg.items[0].debug_dir / "disagreement.png").exists()

    # 2) Cooperative mid-batch cancellation during item 2
    token = BatchCancellationToken()
    out_cancel = tmp_path / "out_cancel"
    svc_cancel = BatchService(
        PillowImageLoader(),
        _DummyAnalyzer(),
        _PatternSegmenter(cancel_on_call=2, cancel_token_to_trigger=token),
        PngExporter(),
    )
    s_cancel = svc_cancel.run_batch(
        [p1, p2, p3],
        BatchConfig(output_dir=out_cancel, min_free_disk_bytes=1024),
        cancel_token=token,
    )
    assert s_cancel.succeeded == 1
    assert s_cancel.cancelled == 2
    assert s_cancel.items[0].status == JobStatus.SUCCESS
    assert s_cancel.items[0].output_paths[0].exists()
    assert s_cancel.items[1].status == JobStatus.CANCELLED
    assert s_cancel.items[1].output_paths == ()
    assert s_cancel.items[2].status == JobStatus.CANCELLED
    assert s_cancel.items[2].output_paths == ()
    assert list(out_cancel.glob(".bgtool_tmp_*")) == []
    assert s_cancel.summary_path is not None
    summary_json = json.loads(s_cancel.summary_path.read_text(encoding="utf-8"))
    assert summary_json["counts"]["cancelled"] == 2
