"""Single-flight / latest-wins asynchronous edge refinement coordinator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from PySide6.QtCore import QObject, QThread, QTimer, Signal, Slot

from bgtool.core.contracts import EdgeDecontaminationMode, MultiObjectOutputMode
from bgtool.core.matting import apply_edge_refinement


@dataclass(frozen=True)
class RefinementKey:
    """Immutable cache and staleness key covering document, raw mask, filter, and composition state."""

    document_id: str
    document_version: int
    mask_revision: int
    edge_decontamination: EdgeDecontaminationMode
    edge_choke_px: float
    alpha_cutoff: int
    defringe_strength: float
    multi_object_mode: MultiObjectOutputMode
    preserve_original_bg: bool
    selected_ids: tuple[str, ...] = ()

    def is_filter_active(self) -> bool:
        """Return True if any non-identity edge refinement operation is enabled."""
        return (
            self.edge_decontamination != EdgeDecontaminationMode.OFF
            or float(self.edge_choke_px) > 0.0
            or int(self.alpha_cutoff) > 0
        )


@dataclass(frozen=True)
class RefinementRequest:
    """Isolated read-only snapshot submitted to the background refinement worker."""

    key: RefinementKey
    source_rgba: np.ndarray
    raw_alpha: np.ndarray

    def __post_init__(self) -> None:
        # Ensure worker never shares mutable memory with GUI live stroke buffers.
        if self.raw_alpha.flags.writeable:
            snap = np.ascontiguousarray(self.raw_alpha.copy())
            snap.flags.writeable = False
            object.__setattr__(self, "raw_alpha", snap)
        if self.source_rgba.flags.writeable:
            src_snap = np.ascontiguousarray(self.source_rgba.copy())
            src_snap.flags.writeable = False
            object.__setattr__(self, "source_rgba", src_snap)


class _RefinementWorker(QObject):
    """Runs `apply_edge_refinement` off the GUI thread on an immutable snapshot."""

    succeeded = Signal(object, int, object, object)
    failed = Signal(object, int, object)
    finished = Signal()

    def __init__(
        self,
        request: RefinementRequest,
        generation: int,
        refine_fn: Callable[..., tuple[np.ndarray, np.ndarray]],
    ) -> None:
        super().__init__()
        self._request = request
        self._generation = int(generation)
        self._refine_fn = refine_fn

    @Slot()
    def run(self) -> None:
        req = self._request
        try:
            refined_rgba, refined_alpha = self._refine_fn(
                req.source_rgba,
                req.raw_alpha,
                edge_decontamination=req.key.edge_decontamination,
                edge_choke_px=req.key.edge_choke_px,
                alpha_cutoff=req.key.alpha_cutoff,
                defringe_strength=req.key.defringe_strength,
            )
        except Exception as exc:
            self.failed.emit(req.key, self._generation, exc)
        else:
            self.succeeded.emit(req.key, self._generation, refined_rgba, refined_alpha)
        finally:
            self.finished.emit()


class PreviewRefinementCoordinator(QObject):
    """Single-flight, latest-wins background scheduler for edge refinement preview."""

    refinement_ready = Signal(object, object, object)
    refinement_failed = Signal(object, object)
    busy_changed = Signal(bool)

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        debounce_ms: int = 60,
        refine_fn: Callable[..., tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        super().__init__(parent)
        self._debounce_ms = max(0, int(debounce_ms))
        self._refine_fn: Callable[..., tuple[np.ndarray, np.ndarray]] = (
            refine_fn if refine_fn is not None else apply_edge_refinement
        )

        self._debounce_timer = QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.timeout.connect(self._on_debounce_timeout)

        self._generation: int = 0
        self._latest_expected_key: RefinementKey | None = None
        self._last_completed_key: RefinementKey | None = None
        self._pending_request: RefinementRequest | None = None

        self._running_thread: QThread | None = None
        self._running_worker: _RefinementWorker | None = None
        self._running_key: RefinementKey | None = None
        self._zombie_threads: set[QThread] = set()
        self._shutting_down: bool = False

        # Instrumentation counters for P4 validation and race tests
        self.jobs_started: int = 0
        self.jobs_completed: int = 0
        self.stale_discarded: int = 0
        self.duplicate_skipped: int = 0
        self.in_flight_max: int = 0
        self.pending_max: int = 0

    def set_debounce_ms(self, ms: int) -> None:
        self._debounce_ms = max(0, int(ms))

    def set_refine_fn(
        self, refine_fn: Callable[..., tuple[np.ndarray, np.ndarray]] | None
    ) -> None:
        self._refine_fn = refine_fn if refine_fn is not None else apply_edge_refinement

    @property
    def is_running(self) -> bool:
        return self._running_thread is not None

    @property
    def has_pending(self) -> bool:
        return self._pending_request is not None or self._debounce_timer.isActive()

    @property
    def active_threads_count(self) -> int:
        return (1 if self._running_thread is not None else 0) + len(self._zombie_threads)

    def invalidate(self) -> None:
        """Invalidate any in-flight or pending preview requests (e.g. new stroke or doc switch)."""
        self._generation += 1
        self._latest_expected_key = None
        self._last_completed_key = None
        self._pending_request = None
        self._debounce_timer.stop()

    def schedule(self, request: RefinementRequest, *, immediate: bool = False) -> bool:
        """Queue `request` under single-flight + latest-wins policy.

        Returns True if work was queued/started, False if filter is inactive or duplicate was skipped.
        """
        if self._shutting_down:
            return False

        if not request.key.is_filter_active():
            self.invalidate()
            self._latest_expected_key = request.key
            return False

        if (
            self._running_thread is None
            and self._pending_request is None
            and self._last_completed_key == request.key
        ):
            self.duplicate_skipped += 1
            return False

        if self._running_key == request.key and self._pending_request is None:
            self._latest_expected_key = request.key
            self.duplicate_skipped += 1
            return False

        self._generation += 1
        self._latest_expected_key = request.key
        self._pending_request = request
        self.pending_max = max(self.pending_max, 1)

        if immediate or self._debounce_ms == 0:
            self._debounce_timer.stop()
            self._dispatch_pending()
        else:
            self._debounce_timer.start(self._debounce_ms)
        return True

    @Slot()
    def _on_debounce_timeout(self) -> None:
        self._dispatch_pending()

    def _dispatch_pending(self) -> None:
        if self._shutting_down or self._running_thread is not None:
            return
        req = self._pending_request
        if req is None:
            return
        if req.key != self._latest_expected_key or not req.key.is_filter_active():
            self._pending_request = None
            return

        self._pending_request = None
        gen = self._generation
        thread = QThread()
        worker = _RefinementWorker(req, gen, self._refine_fn)
        worker.moveToThread(thread)

        self._running_thread = thread
        self._running_worker = worker
        self._running_key = req.key
        self.jobs_started += 1
        self.in_flight_max = max(self.in_flight_max, 1)
        self.busy_changed.emit(True)

        worker.succeeded.connect(self._on_worker_succeeded)
        worker.failed.connect(self._on_worker_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(lambda t=thread: self._on_thread_finished(t))
        thread.finished.connect(thread.deleteLater)
        thread.started.connect(worker.run)
        thread.start()

    @Slot(object, int, object, object)
    def _on_worker_succeeded(
        self,
        key: RefinementKey,
        generation: int,
        refined_rgba: np.ndarray,
        refined_alpha: np.ndarray,
    ) -> None:
        self.jobs_completed += 1
        if (
            self._shutting_down
            or generation != self._generation
            or key != self._latest_expected_key
        ):
            self.stale_discarded += 1
            return
        self._last_completed_key = key
        self.refinement_ready.emit(key, refined_rgba, refined_alpha)

    @Slot(object, int, object)
    def _on_worker_failed(
        self, key: RefinementKey, generation: int, exc: object
    ) -> None:
        self.jobs_completed += 1
        if (
            self._shutting_down
            or generation != self._generation
            or key != self._latest_expected_key
        ):
            self.stale_discarded += 1
            return
        self.refinement_failed.emit(key, exc)

    def _on_thread_finished(self, thread: QThread) -> None:
        if thread is self._running_thread:
            self._running_thread = None
            self._running_worker = None
            self._running_key = None
        self._zombie_threads.discard(thread)

        if (
            not self._shutting_down
            and self._pending_request is not None
            and not self._debounce_timer.isActive()
        ):
            self._dispatch_pending()

        if self._running_thread is None and not self.has_pending:
            self.busy_changed.emit(False)

    def shutdown(self, timeout_ms: int = 3000) -> None:
        """Stop timers, discard pending work, and wait cleanly for active worker threads."""
        self._shutting_down = True
        self.invalidate()
        threads: list[QThread] = []
        if self._running_thread is not None:
            threads.append(self._running_thread)
        threads.extend(self._zombie_threads)
        for t in threads:
            t.quit()
            t.wait(int(timeout_ms))
        self._running_thread = None
        self._running_worker = None
        self._running_key = None
        self._zombie_threads.clear()
