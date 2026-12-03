"""Unit tests for DefaultInstanceService, overlap detection, hybrid SPECIFIED_OBJECTS, and Sam2ModelAdapter contracts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bgtool.core.analysis import LabBackgroundAnalyzer
from bgtool.core.contracts import (
    BgToolError,
    CropRect,
    DevicePreference,
    ImageDocument,
    InstanceService,
    JobCancelledError,
    JobRequest,
    Mask,
    ModelAdapter,
    ModelInfo,
    ModelNotAvailableError,
    MultiObjectOutputMode,
    ObjectInstance,
    RemovalMode,
    WarningLevel,
)
from bgtool.core.hybrid_segmenter import SmartHybridSegmenter
from bgtool.core.instances import (
    DefaultInstanceService,
    compute_bbox_from_alpha,
    detect_instance_overlaps,
)
from bgtool.models import (
    BUILTIN_MODELS,
    SAM2_CHECKPOINT_SHA256,
    SAM2_CONFIG_NAME,
    ModelCacheManager,
    ModelRegistry,
    Sam2ModelAdapter,
)


class _StubCancelToken:
    def __init__(self, cancelled: bool = False) -> None:
        self._cancelled = cancelled

    def is_cancelled(self) -> bool:
        return self._cancelled

    def raise_if_cancelled(self) -> None:
        if self._cancelled:
            raise JobCancelledError("Cancelled in unit test.")


def _make_doc(
    rgba: np.ndarray,
    *,
    doc_id: str = "inst-doc",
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


def _make_inst(
    inst_id: str,
    name: str,
    alpha: np.ndarray,
    *,
    selected: bool = True,
    source_model: str = "sam2.1-hiera-tiny",
) -> ObjectInstance:
    bbox = compute_bbox_from_alpha(alpha)
    assert bbox is not None
    return ObjectInstance(
        instance_id=inst_id,
        name=name,
        bbox=bbox,
        mask=Mask(data=alpha.astype(np.uint8, copy=False), source=source_model),
        source_model=source_model,
        quality_score=0.95,
        selected=selected,
    )


def test_t07_candidate_management_filter_sort_and_protocol() -> None:
    """T07: Add, delete, rename, select/deselect, filter, and sort immutable ObjectInstances."""
    svc = DefaultInstanceService()
    assert isinstance(svc, InstanceService)

    h, w = 80, 100
    a1 = np.zeros((h, w), dtype=np.uint8)
    a1[10:40, 50:90] = 255  # 30x40 = 1200 px, right side
    a2 = np.zeros((h, w), dtype=np.uint8)
    a2[20:40, 5:25] = 255  # 20x20 = 400 px, left side
    a3 = np.zeros((h, w), dtype=np.uint8)
    a3[5:10, 10:15] = 255  # 5x5 = 25 px, small speck

    inst1 = _make_inst("obj_01", "物件 01", a1)
    inst2 = _make_inst("obj_02", "物件 02", a2)
    inst3 = _make_inst("obj_03", "物件 03", a3)

    items = svc.add_instance((), inst1)
    items = svc.add_instance(items, inst2)
    items = svc.add_instance(items, inst3)
    assert len(items) == 3

    with pytest.raises(BgToolError):
        svc.add_instance(items, inst1)

    items = svc.rename_instance(items, "obj_02", "左側小杯")
    assert next(i for i in items if i.instance_id == "obj_02").name == "左側小杯"
    with pytest.raises(BgToolError):
        svc.rename_instance(items, "obj_02", "   ")
    with pytest.raises(BgToolError):
        svc.rename_instance(items, "missing", "valid")

    items = svc.set_selection(items, ("obj_02",))
    assert [i.selected for i in items] == [False, True, False]
    items = svc.select_all(items)
    assert all(i.selected for i in items)
    items = svc.deselect_all(items)
    assert not any(i.selected for i in items)

    filtered = svc.filter_and_sort(items, min_area_px=100, sort_by="left_to_right")
    assert [i.instance_id for i in filtered] == ["obj_02", "obj_01"]
    assert [i.instance_id for i in svc.filter_and_sort(filtered, sort_by="area_desc")] == [
        "obj_01",
        "obj_02",
    ]
    assert [i.instance_id for i in svc.filter_and_sort(filtered, sort_by="area_asc")] == [
        "obj_02",
        "obj_01",
    ]
    assert [i.instance_id for i in svc.filter_and_sort(filtered, sort_by="top_to_bottom")] == [
        "obj_01",
        "obj_02",
    ]

    deleted = svc.delete_instances(items, ("obj_03",))
    assert [i.instance_id for i in deleted] == ["obj_01", "obj_02"]


def test_t08_modes_a_b_c_d_and_preserve_original_bg() -> None:
    """T08: Compose masks for Modes A/B/C/D preserving fractional alpha, original_alpha ceiling, and Mode D preserve_original_bg."""
    h, w = 80, 80
    rgba = np.full((h, w, 4), 255, dtype=np.uint8)
    rgba[5:20, 5:20, 3] = 100  # pre-existing semi-transparent region
    rgba[60:75, 60:75, 3] = 0  # pre-existing transparent region
    doc = _make_doc(rgba, doc_id="modes-abcd", had_alpha=True)
    rgba_snap = doc.rgba.copy()

    a1 = np.zeros((h, w), dtype=np.uint8)
    a1[10:40, 10:35] = 200  # fractional alpha
    a2 = np.zeros((h, w), dtype=np.uint8)
    a2[45:75, 45:75] = 255

    inst1 = _make_inst("obj_01", "物件 01", a1)
    inst2 = _make_inst("obj_02", "物件 02", a2)
    instances = (inst1, inst2)
    svc = DefaultInstanceService()

    # Mode A: KEEP_ALL
    m_all = svc.compose_mask(doc, instances, MultiObjectOutputMode.KEEP_ALL, ())
    assert m_all.data[25, 25] == 200
    assert m_all.data[50, 50] == 255
    assert np.all(m_all.data <= doc.original_alpha)
    assert m_all.data[12, 12] == 100  # clamped by original_alpha=100
    assert m_all.data[65, 65] == 0  # clamped by original_alpha=0

    # Mode B: KEEP_SELECTED
    m_sel = svc.compose_mask(doc, instances, MultiObjectOutputMode.KEEP_SELECTED, ("obj_01",))
    assert m_sel.data[25, 25] == 200
    assert m_sel.data[50, 50] == 0

    # Mode C: EXPORT_INDIVIDUAL preview composite
    m_ind = svc.compose_mask(doc, instances, MultiObjectOutputMode.EXPORT_INDIVIDUAL, ("obj_02",))
    assert m_ind.data[25, 25] == 0
    assert m_ind.data[50, 50] == 255
    assert m_ind.data[65, 65] == 0

    # Mode D: REMOVE_SELECTED (preserve_original_bg=False -> transparent background + retained obj_02)
    m_rem_bg_off = svc.compose_mask(
        doc, instances, MultiObjectOutputMode.REMOVE_SELECTED, ("obj_01",), preserve_original_bg=False
    )
    assert m_rem_bg_off.data[25, 25] == 0
    assert m_rem_bg_off.data[50, 50] == 255
    assert m_rem_bg_off.data[0, 0] == 0

    # Mode D: REMOVE_SELECTED (preserve_original_bg=True -> original background preserved, obj_01 attenuated by 200/255)
    m_rem_bg_on = svc.compose_mask(
        doc, instances, MultiObjectOutputMode.REMOVE_SELECTED, ("obj_01",), preserve_original_bg=True
    )
    assert m_rem_bg_on.data[25, 25] == 55  # round(255 * (1 - 200/255))
    assert m_rem_bg_on.data[50, 50] == 255
    assert m_rem_bg_on.data[0, 0] == 255
    assert m_rem_bg_on.data[6, 6] == 100
    assert np.all(m_rem_bg_on.data <= doc.original_alpha)
    assert np.array_equal(doc.rgba, rgba_snap)


def test_t09_overlap_detection_protection_and_hybrid_review() -> None:
    """T09: Detect pairwise IoU/containment overlaps, protect retained pixels on Mode D, and flag SPECIFIED_OBJECTS review."""
    h, w = 100, 100
    rgba = np.full((h, w, 4), 255, dtype=np.uint8)
    doc = _make_doc(rgba, doc_id="overlap-test")

    # inst1 and inst2 overlap heavily (IoU > 0.30, containment > 0.70)
    a1 = np.zeros((h, w), dtype=np.uint8)
    a1[20:70, 20:70] = 255
    a2 = np.zeros((h, w), dtype=np.uint8)
    a2[30:65, 30:65] = 255  # completely contained inside a1!
    a3 = np.zeros((h, w), dtype=np.uint8)
    a3[75:95, 75:95] = 255  # disjoint

    raw_instances = (
        _make_inst("obj_01", "大物體", a1),
        _make_inst("obj_02", "內含物體", a2),
        _make_inst("obj_03", "獨立物體", a3),
    )
    flagged = detect_instance_overlaps(raw_instances)
    assert len(flagged[0].overlap_warnings) == 1
    assert len(flagged[1].overlap_warnings) == 1
    assert flagged[2].overlap_warnings == ()

    # REMOVE_SELECTED removing obj_01 MUST protect overlapping pixels of retained obj_02
    svc = DefaultInstanceService()
    mask, warnings = svc.compose_mask_with_warnings(
        doc,
        flagged,
        MultiObjectOutputMode.REMOVE_SELECTED,
        selected_ids=("obj_01",),
        preserve_original_bg=False,
    )
    assert np.all(mask.data[30:65, 30:65] == 255)  # protected obj_02 pixels!
    assert np.all(mask.data[20:28, 20:28] == 0)  # non-overlapping part of obj_01 removed
    assert any(
        w_item.code == "REMOVE_OVERLAP_PROTECTED" and w_item.level == WarningLevel.WARNING
        for w_item in warnings
    )

    # SmartHybridSegmenter SPECIFIED_OBJECTS with overlapping adapter candidates flags INSTANCE_OVERLAP
    class _OverlappingSamStub:
        def info(self) -> ModelInfo:
            return BUILTIN_MODELS["sam2.1-hiera-tiny"]

        def is_loaded(self) -> bool:
            return True

        def load(self, device: DevicePreference = DevicePreference.AUTO) -> None:
            return None

        def unload(self) -> None:
            return None

        def generate_candidates(
            self, document: ImageDocument, **kwargs: Any
        ) -> tuple[ObjectInstance, ...]:
            return raw_instances

        def predict_mask(
            self, document: ImageDocument, cancel_token: Any = None, **kwargs: Any
        ) -> Mask:
            return Mask(data=a1, source="sam2.1-hiera-tiny")

    reg = ModelRegistry()
    reg.register_adapter(_OverlappingSamStub())
    seg = SmartHybridSegmenter(reg)
    analysis = LabBackgroundAnalyzer().analyze(doc)
    res = seg.segment(
        doc,
        analysis,
        JobRequest(
            job_id="spec-overlap",
            document_id=doc.document_id,
            document_version=doc.version,
            mode=RemovalMode.SPECIFIED_OBJECTS,
        ),
    )
    assert res.needs_review is True
    assert any(w_item.code == "INSTANCE_OVERLAP" for w_item in res.warnings)
    assert len(res.objects) == 3


def test_t11_merge_and_split_instances() -> None:
    """T11: Merge multiple instances and split by connected components or explicit prompt masks."""
    h, w = 100, 100
    rgba = np.full((h, w, 4), 255, dtype=np.uint8)
    rgba[0:10, 0:10, 3] = 120
    doc = _make_doc(rgba, doc_id="merge-split", had_alpha=True)

    a1 = np.zeros((h, w), dtype=np.uint8)
    a1[15:35, 15:35] = 255
    a2 = np.zeros((h, w), dtype=np.uint8)
    a2[55:80, 55:80] = 255
    # Disconnected two-part instance
    a_two = np.zeros((h, w), dtype=np.uint8)
    a_two[15:30, 60:80] = 255
    a_two[65:85, 15:35] = 255

    svc = DefaultInstanceService()
    items = (
        _make_inst("obj_01", "左物", a1),
        _make_inst("obj_02", "右物", a2),
        _make_inst("obj_03", "雙塊", a_two),
    )

    merged = svc.merge_instances(doc, items, ("obj_01", "obj_02"), new_name="合併物件")
    assert len(merged) == 2
    assert merged[0].name == "合併物件"
    assert merged[0].bbox == CropRect(x=15, y=15, width=65, height=65)
    assert merged[0].mask.data[20, 20] == 255
    assert merged[0].mask.data[65, 65] == 255

    # Split connected components
    split_cc = svc.split_instance(doc, merged, "obj_03")
    assert len(split_cc) == 3  # merged + 2 split parts

    # Indivisible instance without split_masks raises BgToolError(INSTANCE_INDIVISIBLE)
    with pytest.raises(BgToolError) as exc_info:
        svc.split_instance(doc, split_cc, split_cc[1].instance_id)
    assert exc_info.value.error_code == "INSTANCE_INDIVISIBLE"

    # Prompt-guided split_masks works even on a single connected mask
    m_top = np.zeros((h, w), dtype=np.uint8)
    m_top[15:30, 15:35] = 255
    m_bot = np.zeros((h, w), dtype=np.uint8)
    m_bot[55:80, 55:80] = 255
    split_prompted = svc.split_instance(
        doc, merged, merged[0].instance_id, split_masks=[m_top, m_bot]
    )
    assert len(split_prompted) == 3


@pytest.mark.parametrize("isolated_worker", [True, False])
def test_sam2_adapter_contract_checksum_prompt_validation_and_cancel(
    tmp_path: Path,
    isolated_worker: bool,
) -> None:
    """Sam2ModelAdapter enforces SHA-256 verification, prompt validation, and cooperative cancellation."""
    cache = ModelCacheManager(tmp_path / "cache")
    adapter = Sam2ModelAdapter(cache, offline_only=True, isolated_worker=isolated_worker)
    assert isinstance(adapter, ModelAdapter)
    assert adapter.info().sha256 == SAM2_CHECKPOINT_SHA256
    assert SAM2_CONFIG_NAME == "configs/sam2.1/sam2.1_hiera_t.yaml"

    # Missing checkpoint
    with pytest.raises(ModelNotAvailableError, match="checkpoint missing"):
        adapter.load(DevicePreference.CPU)

    # Tampered checkpoint
    cache.sam2_dir.mkdir(parents=True, exist_ok=True)
    adapter.checkpoint_path().write_bytes(b"corrupted-sam2-checkpoint")
    with pytest.raises(ModelNotAvailableError, match="SHA-256 verification failed"):
        adapter.load(DevicePreference.CPU)

    doc = _make_doc(np.full((64, 64, 4), 255, dtype=np.uint8))
    with pytest.raises(ModelNotAvailableError):
        adapter.generate_candidates(doc)
    with pytest.raises(JobCancelledError):
        adapter.predict_mask(doc, cancel_token=_StubCancelToken(cancelled=True))

    # Prompt validation tests (with loaded flag simulated on isolated_worker=True after valid state)
    adapter._loaded = True  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="point_coords"):
        adapter.predict_prompt(doc)
    with pytest.raises(ValueError, match="within"):
        adapter.predict_prompt(doc, point_coords=[[120.0, 20.0]], point_labels=[1])
    with pytest.raises(ValueError, match="0 \\(negative\\) or 1 \\(positive\\)"):
        adapter.predict_prompt(doc, point_coords=[[10.0, 10.0]], point_labels=[2])
    with pytest.raises(ValueError, match="exceeds image bounds"):
        adapter.predict_prompt(doc, box=(10, 10, 90, 50))


def test_instances_and_sam2_modules_do_not_import_qt() -> None:
    """bgtool.core.instances and bgtool.models.sam2_adapter must remain Qt-independent."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, bgtool.core.instances, bgtool.models.sam2_adapter; "
                "assert not any(m.startswith('PySide6') for m in sys.modules)"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected Qt import or subprocess error: {proc.stderr}"
