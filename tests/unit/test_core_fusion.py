"""Unit tests for BiRefNetMattingAdapter, LocalEdgeMattingRefiner, SmartHybridSegmenter, and edge decontamination."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bgtool.core.analysis import LabBackgroundAnalyzer
from bgtool.core.contracts import (
    DevicePreference,
    ImageDocument,
    JobCancelledError,
    JobRequest,
    Mask,
    MattingRefiner,
    ModelAdapter,
    ModelInfo,
    ModelNotAvailableError,
    RemovalMode,
    Segmenter,
    WarningLevel,
)
from bgtool.core.hybrid_segmenter import SmartHybridSegmenter, compute_mask_agreement
from bgtool.core.matting import (
    LocalEdgeMattingRefiner,
    compute_local_edge_band,
    decontaminate_semi_transparent_edges,
)
from bgtool.models import (
    AUDITED_FILES_SHA256,
    BIREFNET_MATTING_REVISION,
    BUILTIN_MODELS,
    BiRefNetMattingAdapter,
    ModelCacheManager,
    ModelRegistry,
)


class _StubCancelToken:
    def __init__(self, cancelled: bool = False) -> None:
        self._cancelled = cancelled

    def is_cancelled(self) -> bool:
        return self._cancelled

    def raise_if_cancelled(self) -> None:
        if self._cancelled:
            raise JobCancelledError("Cancelled in unit test.")


class _FixedMaskAdapter:
    """Lightweight deterministic ModelAdapter stub for unit-testing fusion/routing logic."""

    def __init__(
        self,
        model_id: str,
        mask_fn: Any,
        active_log: list[str] | None = None,
    ) -> None:
        self._model_id = model_id
        self._mask_fn = mask_fn
        self._loaded = False
        self._active_log = active_log

    def info(self) -> ModelInfo:
        return BUILTIN_MODELS[self._model_id]

    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, device: DevicePreference = DevicePreference.AUTO) -> None:
        self._loaded = True
        if self._active_log is not None:
            self._active_log.append(f"load:{self._model_id}")

    def unload(self) -> None:
        if self._loaded:
            self._loaded = False
            if self._active_log is not None:
                self._active_log.append(f"unload:{self._model_id}")

    def predict_mask(
        self,
        document: ImageDocument,
        cancel_token: Any = None,
        **kwargs: Any,
    ) -> Mask:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        arr = self._mask_fn(document).astype(np.uint8, copy=False)
        arr = np.minimum(arr, document.original_alpha)
        return Mask(data=arr, source=self._model_id)


def _make_doc(
    rgba: np.ndarray,
    *,
    doc_id: str = "fusion-doc",
    had_alpha: bool = False,
) -> ImageDocument:
    h, w, _ = rgba.shape
    return ImageDocument(
        document_id=doc_id,
        version=1,
        source_path=Path(f"{doc_id}.png"),
        source_sha256="0" * 64,
        width=w,
        height=h,
        rgba=rgba,
        original_alpha=rgba[..., 3].copy(),
        had_alpha=had_alpha,
        color_mode="RGBA" if had_alpha else "RGB",
    )


def _make_req(
    doc: ImageDocument,
    mode: RemovalMode,
    *,
    model_id: str | None = None,
) -> JobRequest:
    return JobRequest(
        job_id=f"job-{mode.value}",
        document_id=doc.document_id,
        document_version=doc.version,
        mode=mode,
        model_id=model_id,
    )


def test_compute_mask_agreement_and_local_edge_band() -> None:
    """compute_mask_agreement and compute_local_edge_band handle identical, disjoint, and 1x1 masks."""
    a = np.zeros((40, 40), dtype=np.uint8)
    a[10:30, 10:30] = 255
    b = a.copy()
    iou, diff, dis = compute_mask_agreement(a, b)
    assert iou == pytest.approx(1.0)
    assert diff == pytest.approx(0.0)
    assert np.all(dis == 0)

    c = np.zeros((40, 40), dtype=np.uint8)
    c[15:35, 15:35] = 255
    iou2, diff2, dis2 = compute_mask_agreement(a, c)
    assert iou2 < 0.85
    assert diff2 > 0.15
    assert np.any(dis2 == 255)

    band = compute_local_edge_band(a, radius_px=4)
    assert band.dtype == bool
    assert band[10, 10]  # rim
    assert not band[20, 20]  # deep interior
    assert not band[0, 0]  # deep background

    # Tiny 1x1 and 2x2 safety
    tiny1 = np.array([[255]], dtype=np.uint8)
    tiny2 = np.array([[255, 0], [0, 255]], dtype=np.uint8)
    assert compute_local_edge_band(tiny1, radius_px=16).shape == (1, 1)
    assert compute_local_edge_band(tiny2, radius_px=16).shape == (2, 2)


def test_decontaminate_semi_transparent_edges_strict_rgb_invariant() -> None:
    """RGB at alpha==255/254 interior and alpha==0/1 background MUST remain 100% bit-identical while edge alpha==128 is decontaminated."""
    rng = np.random.default_rng(42)
    h, w = 80, 80
    rgba = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    rgba[..., 3] = 255
    # Solid red foreground core (with an interior alpha=254 quantized patch, e.g. face/glasses)
    rgba[20:60, 20:60, :3] = (210, 30, 40)
    rgba[32:44, 32:44, :3] = (50, 200, 220)  # distinct interior color that must NOT be blurred
    # White-contaminated semi-transparent halo at rim
    rgba[18:20, 20:60, :3] = (240, 190, 195)
    # Pure white background outside (with quantized alpha=1 patch)
    rgba[:18, :, :3] = (255, 255, 255)
    rgba[2:10, 2:10, :3] = (250, 245, 240)

    alpha = np.zeros((h, w), dtype=np.uint8)
    alpha[20:60, 20:60] = 255
    alpha[32:44, 32:44] = 254  # sigmoid quantization inside solid interior
    alpha[18:20, 20:60] = 128  # genuine semi-transparent edge halo
    alpha[2:10, 2:10] = 1      # sigmoid quantization in deep background

    out = decontaminate_semi_transparent_edges(rgba, alpha, radius=15)
    assert out.dtype == np.uint8
    assert out.shape == rgba.shape

    opaque_mask = alpha == 255
    quantized_fg_mask = alpha == 254
    bg_mask = alpha <= 4
    semi_mask = alpha == 128

    # Strict bit-identical invariant on opaque foreground (255 & 254) and background (0 & 1)
    assert np.array_equal(out[opaque_mask, :3], rgba[opaque_mask, :3])
    assert np.array_equal(out[quantized_fg_mask, :3], rgba[quantized_fg_mask, :3])
    assert np.array_equal(out[bg_mask, :3], rgba[bg_mask, :3])

    # Semi-transparent boundary halo (alpha==128) should be decontaminated toward red foreground (~210, 30, 40)
    assert np.mean(out[semi_mask, 0]) > 195
    assert np.mean(out[semi_mask, 1]) < 60
    assert np.mean(out[semi_mask, 2]) < 70

    # No semi-transparent pixels -> returns exact copy
    hard_alpha = np.where(alpha >= 128, np.uint8(255), np.uint8(0))
    assert np.array_equal(decontaminate_semi_transparent_edges(rgba, hard_alpha), rgba)


def test_smart_auto_t04_t06_t12_and_disagreement_t30() -> None:
    """Verify SMART_AUTO white interior retention (T04), AI-verified enclosed hole removal (T06), alpha ceiling (T12), and MODEL_DISAGREEMENT (T30)."""
    h, w = 240, 240
    rgba = np.full((h, w, 4), 255, dtype=np.uint8)
    # Dark outer subject body
    rgba[30:210, 40:200, :3] = (35, 55, 130)
    # T04: White shirt inside foreground (must stay 255)
    rgba[60:100, 90:150, :3] = (255, 255, 255)
    # T06: Large enclosed arm gap (must be removed ONLY when AI agrees <= 64)
    rgba[130:175, 100:140, :3] = (255, 255, 255)
    # T12: Semi-transparent slice inside foreground
    rgba[45:55, 60:180, 3] = 110

    doc = _make_doc(rgba, doc_id="smart-auto-fusion", had_alpha=True)
    analysis = LabBackgroundAnalyzer().analyze(doc)

    # AI agrees on foreground body + white shirt (255), marks enclosed arm gap as background (0)
    def _agreeing_ai(d: ImageDocument) -> np.ndarray:
        m = np.zeros((d.height, d.width), dtype=np.uint8)
        m[30:210, 40:200] = 255
        m[130:175, 100:140] = 0
        return m

    reg = ModelRegistry()
    reg.register_adapter(_FixedMaskAdapter("birefnet-general-lite", _agreeing_ai))
    seg = SmartHybridSegmenter(reg)
    assert isinstance(seg, Segmenter)

    res = seg.segment(doc, analysis, _make_req(doc, RemovalMode.SMART_AUTO))
    alpha = res.composite_mask.data

    # T04: white shirt preserved
    assert np.all(alpha[60:100, 90:150] == 255)
    # T06: enclosed arm gap verified by AI and removed
    assert np.all(alpha[135:170, 105:135] == 0)
    # T12: original alpha ceiling respected
    assert np.all(alpha <= doc.original_alpha)
    assert np.all(alpha[45:55, 60:180] == 110)

    # T30: Large disagreement (IoU < 0.85 / diff > 0.15) triggers needs_review + MODEL_DISAGREEMENT
    def _disagreeing_ai(d: ImageDocument) -> np.ndarray:
        m = np.zeros((d.height, d.width), dtype=np.uint8)
        m[30:110, 40:200] = 255  # misses bottom half of body
        return m

    reg2 = ModelRegistry()
    reg2.register_adapter(_FixedMaskAdapter("birefnet-general-lite", _disagreeing_ai))
    res_dis = SmartHybridSegmenter(reg2).segment(
        doc, analysis, _make_req(doc, RemovalMode.SMART_AUTO)
    )
    assert res_dis.needs_review is True
    assert any(
        w_item.code == "MODEL_DISAGREEMENT" and w_item.level == WarningLevel.WARNING
        for w_item in res_dis.warnings
    )
    assert "disagreement" in res_dis.debug_masks
    assert np.any(res_dis.debug_masks["disagreement"] == 255)


def test_anime_and_high_quality_sequential_exclusive_loading() -> None:
    """ANIME and HIGH_QUALITY must load/unload heavy models strictly sequentially via acquire_exclusive."""
    h, w = 160, 160
    rgba = np.full((h, w, 4), 255, dtype=np.uint8)
    rgba[30:130, 40:120, :3] = (40, 70, 160)
    rgba[60:80, 60:100, :3] = (255, 255, 255)  # white interior
    rgba[95:115, 65:95, :3] = (255, 255, 255)  # enclosed hole

    doc = _make_doc(rgba, doc_id="seq-test")
    analysis = LabBackgroundAnalyzer().analyze(doc)
    events: list[str] = []

    def _anime_fn(d: ImageDocument) -> np.ndarray:
        m = np.zeros((d.height, d.width), dtype=np.uint8)
        m[30:130, 40:120] = 255
        # Suppose anime missed white interior (sets 20), and also sees enclosed hole as 0
        m[60:80, 60:100] = 20
        m[95:115, 65:95] = 0
        return m

    def _general_fn(d: ImageDocument) -> np.ndarray:
        m = np.zeros((d.height, d.width), dtype=np.uint8)
        m[30:130, 40:120] = 255
        # General protects white interior (255), agrees enclosed hole is 0
        m[95:115, 65:95] = 0
        return m

    def _matting_fn(d: ImageDocument) -> np.ndarray:
        m = np.zeros((d.height, d.width), dtype=np.uint8)
        m[30:130, 40:120] = 240
        # Core interior has different value (10) to prove LocalEdgeMattingRefiner ONLY updates edge band!
        m[45:115, 55:105] = 10
        return m

    reg = ModelRegistry()
    reg.register_adapter(_FixedMaskAdapter("isnet-anime", _anime_fn, events))
    reg.register_adapter(_FixedMaskAdapter("birefnet-general", _general_fn, events))
    reg.register_adapter(_FixedMaskAdapter("birefnet-matting", _matting_fn, events))

    refiner = LocalEdgeMattingRefiner(reg, edge_band_radius=4)
    assert isinstance(refiner, MattingRefiner)
    seg = SmartHybridSegmenter(reg, matting_refiner=refiner)

    # ANIME mode: sequential load -> unload -> load
    res_anime = seg.segment(doc, analysis, _make_req(doc, RemovalMode.ANIME))
    assert res_anime.models_used == ("isnet-anime", "birefnet-general")
    # White interior protected by secondary general >= 192; enclosed hole (both <= 64) removed
    assert np.all(res_anime.composite_mask.data[60:80, 60:100] == 255)
    assert np.all(res_anime.composite_mask.data[95:115, 65:95] == 0)

    # HIGH_QUALITY mode: reuses loaded birefnet-general, then unloads it before loading birefnet-matting
    res_hq = seg.segment(doc, analysis, _make_req(doc, RemovalMode.HIGH_QUALITY))
    assert res_hq.models_used == ("birefnet-general", "birefnet-matting")
    # Core interior [45:88, 55:105] (away from outer rim and [95:115] hole) must stay coarse 255
    assert np.all(res_hq.composite_mask.data[45:88, 55:105] == 255)
    # Local edge rim at y=30 must get matting's 240
    assert res_hq.composite_mask.data[30, 80] == 240

    # Verify strict sequential non-overlapping loads (reusing already-loaded birefnet-general)
    assert events == [
        "load:isnet-anime",
        "unload:isnet-anime",
        "load:birefnet-general",
        "unload:birefnet-general",
        "load:birefnet-matting",
    ]
    assert len(reg.loaded_model_ids()) == 1


@pytest.mark.parametrize("isolated_worker", [True, False])
def test_birefnet_matting_adapter_rejects_missing_or_tampered_sha256(
    tmp_path: Path,
    isolated_worker: bool,
) -> None:
    """T32/Security: BiRefNetMattingAdapter must reject missing or tampered audited files before exec_module."""
    cache = ModelCacheManager(tmp_path / "cache")
    adapter = BiRefNetMattingAdapter(
        cache, offline_only=True, isolated_worker=isolated_worker
    )
    assert isinstance(adapter, ModelAdapter)
    assert adapter.info().revision == BIREFNET_MATTING_REVISION

    # Missing snapshot dir
    with pytest.raises(ModelNotAvailableError, match="snapshot directory missing"):
        adapter.load(DevicePreference.CPU)

    # Create snapshot dir with tampered birefnet.py
    snap = adapter.snapshot_dir()
    snap.mkdir(parents=True, exist_ok=True)
    for fname in AUDITED_FILES_SHA256:
        (snap / fname).write_bytes(b"tampered-content")

    with pytest.raises(ModelNotAvailableError, match="SHA-256 verification failed"):
        adapter.load(DevicePreference.CPU)

    # predict_mask before load and cooperative cancel
    doc = _make_doc(np.full((32, 32, 4), 255, dtype=np.uint8))
    with pytest.raises(ModelNotAvailableError):
        adapter.predict_mask(doc)
    with pytest.raises(JobCancelledError):
        adapter.predict_mask(doc, cancel_token=_StubCancelToken(cancelled=True))


def test_core_matting_hybrid_and_adapter_do_not_import_qt() -> None:
    """M4 core & model modules must remain strictly independent of PySide6 / Qt."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, bgtool.core.matting, bgtool.core.hybrid_segmenter, "
                "bgtool.models.birefnet_matting_adapter; "
                "assert not any(m.startswith('PySide6') for m in sys.modules)"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected Qt import or subprocess error: {proc.stderr}"
