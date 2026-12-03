"""Hybrid routing, sequential model fusion, and disagreement review signaling."""

from __future__ import annotations

import time
from typing import Iterable

import cv2
import numpy as np

from bgtool.core.analysis import LabBackgroundAnalyzer
from bgtool.core.contracts import (
    BackgroundAnalysis,
    BackgroundAnalyzer,
    BackgroundType,
    CancellationToken,
    CropRect,
    DiagnosticWarning,
    ImageDocument,
    JobRequest,
    Mask,
    MattingRefiner,
    ModelNotAvailableError,
    MultiObjectOutputMode,
    ObjectInstance,
    RemovalMode,
    SegmentationResult,
    Segmenter,
    WarningLevel,
)
from bgtool.core.instances import DefaultInstanceService, detect_instance_overlaps
from bgtool.core.matting import LocalEdgeMattingRefiner, compute_local_edge_band
from bgtool.core.segmentation import TraditionalSolidSegmenter
from bgtool.models.registry import ModelRegistry


def compute_mask_agreement(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """Compute binary IoU, XOR-over-union diff ratio, and uint8 (0/255) disagreement map."""
    b1 = mask_a > 127
    b2 = mask_b > 127
    inter = int(np.count_nonzero(b1 & b2))
    union = int(np.count_nonzero(b1 | b2))
    xor = int(np.count_nonzero(b1 ^ b2))
    iou = float(inter) / float(union) if union > 0 else 1.0
    diff_ratio = float(xor) / float(union) if union > 0 else 0.0
    disagreement_u8 = np.where(b1 ^ b2, np.uint8(255), np.uint8(0))
    return iou, diff_ratio, disagreement_u8


def _check_cancel(cancel_token: CancellationToken | None) -> None:
    if cancel_token is not None:
        cancel_token.raise_if_cancelled()


def _dedup_warnings(warnings: Iterable[DiagnosticWarning]) -> tuple[DiagnosticWarning, ...]:
    seen: set[tuple[str, str]] = set()
    ordered: list[DiagnosticWarning] = []
    for item in warnings:
        key = (item.code, item.message)
        if key not in seen:
            seen.add(key)
            ordered.append(item)
    return tuple(ordered)


def _extract_object_instances(
    alpha: np.ndarray,
    source_model: str,
) -> tuple[ObjectInstance, ...]:
    h, w = alpha.shape
    fg_binary = (alpha > 0).astype(np.uint8)
    min_area = max(4, int(0.00005 * h * w)) if (h * w > 4096) else 1
    num_obj, obj_labels, obj_stats, _ = cv2.connectedComponentsWithStats(
        fg_binary, connectivity=8
    )

    records: list[tuple[int, int, CropRect]] = []
    for lbl in range(1, num_obj):
        area = int(obj_stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(obj_stats[lbl, cv2.CC_STAT_LEFT])
        y = int(obj_stats[lbl, cv2.CC_STAT_TOP])
        bw = int(obj_stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(obj_stats[lbl, cv2.CC_STAT_HEIGHT])
        rect = CropRect(x=x, y=y, width=bw, height=bh)
        rect.validate_against(w, h)
        records.append((area, lbl, rect))

    records.sort(key=lambda item: (-item[0], item[2].y, item[2].x))
    instances: list[ObjectInstance] = []
    for idx, (_, lbl, rect) in enumerate(records, start=1):
        inst_mask_data = np.where(obj_labels == lbl, alpha, np.uint8(0))
        instances.append(
            ObjectInstance(
                instance_id=f"obj_{idx:02d}",
                name=f"物件 {idx:02d}",
                bbox=rect,
                mask=Mask(data=inst_mask_data, source=source_model),
                source_model=source_model,
                quality_score=None,
                selected=True,
            )
        )
    return tuple(instances)


class SmartHybridSegmenter:
    """Routes RemovalMode requests across traditional, ONNX AI, and matting refinement."""

    def __init__(
        self,
        registry: ModelRegistry,
        analyzer: BackgroundAnalyzer | None = None,
        traditional: Segmenter | None = None,
        matting_refiner: MattingRefiner | None = None,
        iou_review_threshold: float = 0.85,
        diff_review_threshold: float = 0.15,
    ) -> None:
        self._registry = registry
        self._analyzer = analyzer if analyzer is not None else LabBackgroundAnalyzer()
        self._traditional = (
            traditional if traditional is not None else TraditionalSolidSegmenter()
        )
        self._matting_refiner = (
            matting_refiner
            if matting_refiner is not None
            else LocalEdgeMattingRefiner(registry)
        )
        self._iou_threshold = float(iou_review_threshold)
        self._diff_threshold = float(diff_review_threshold)

    def _check_disagreement(
        self,
        mask_a: np.ndarray,
        mask_b: np.ndarray,
        label_a: str,
        label_b: str,
        warnings: list[DiagnosticWarning],
    ) -> tuple[bool, np.ndarray]:
        iou, diff_ratio, disagreement = compute_mask_agreement(mask_a, mask_b)
        flagged = iou < self._iou_threshold or diff_ratio > self._diff_threshold
        if flagged:
            warnings.append(
                DiagnosticWarning(
                    code="MODEL_DISAGREEMENT",
                    level=WarningLevel.WARNING,
                    message=(
                        f"Disagreement between {label_a} and {label_b}: "
                        f"IoU={iou:.3f}, diff={diff_ratio:.3f}."
                    ),
                    details={
                        "model_a": label_a,
                        "model_b": label_b,
                        "iou": iou,
                        "diff_ratio": diff_ratio,
                    },
                )
            )
        return flagged, disagreement

    def segment(
        self,
        document: ImageDocument,
        analysis: BackgroundAnalysis,
        request: JobRequest,
        cancel_token: CancellationToken | None = None,
    ) -> SegmentationResult:
        """Segment `document` according to `request.mode` using sequential exclusive loading."""
        t0 = time.perf_counter()
        _check_cancel(cancel_token)

        if analysis is None:
            analysis = self._analyzer.analyze(document)

        mode = request.mode
        device = request.device_preference

        if mode == RemovalMode.SOLID_MANUAL:
            return self._traditional.segment(
                document, analysis, request, cancel_token=cancel_token
            )

        warnings: list[DiagnosticWarning] = list(analysis.warnings)
        debug_masks: dict[str, np.ndarray] = {}
        models_used: list[str] = []
        model_revisions: dict[str, str] = {}
        needs_review = False
        explicit_instances: tuple[ObjectInstance, ...] | None = None

        if mode == RemovalMode.FAST:
            if analysis.background_type in (
                BackgroundType.SOLID,
                BackgroundType.NEAR_SOLID,
            ):
                return self._traditional.segment(
                    document, analysis, request, cancel_token=cancel_token
                )
            model_id = request.model_id or "birefnet-general-lite"
            adapter = self._registry.acquire_exclusive(model_id, device=device)
            ai_mask = adapter.predict_mask(document, cancel_token=cancel_token)
            models_used.append(model_id)
            model_revisions[model_id] = adapter.info().revision
            final_alpha = ai_mask.data

        elif mode == RemovalMode.ANIME:
            anime_adapter = self._registry.acquire_exclusive("isnet-anime", device=device)
            anime_mask = anime_adapter.predict_mask(document, cancel_token=cancel_token)
            models_used.append("isnet-anime")
            model_revisions["isnet-anime"] = anime_adapter.info().revision

            sec_id = (
                "birefnet-general"
                if request.model_id in (None, "isnet-anime")
                else request.model_id
            )
            sec_adapter = self._registry.acquire_exclusive(sec_id, device=device)
            sec_mask = sec_adapter.predict_mask(document, cancel_token=cancel_token)
            models_used.append(sec_id)
            model_revisions[sec_id] = sec_adapter.info().revision

            flagged, disagreement = self._check_disagreement(
                anime_mask.data, sec_mask.data, "isnet-anime", sec_id, warnings
            )
            needs_review = needs_review or flagged
            debug_masks["anime_primary"] = anime_mask.data
            debug_masks["secondary_reference"] = sec_mask.data
            debug_masks["disagreement"] = disagreement

            # Conservative anime fusion:
            # - Start from anime_mask
            # - Protect interior where either strongly predicts FG (>= 192) unless both agree BG (<= 64)
            # - Remove enclosed holes where BOTH agree BG (<= 64)
            fused = anime_mask.data.copy()
            both_bg = (anime_mask.data <= 64) & (sec_mask.data <= 64)
            protect_from_sec = (sec_mask.data >= 192) & (~both_bg)
            fused[protect_from_sec] = np.maximum(
                fused[protect_from_sec], sec_mask.data[protect_from_sec]
            )
            fused[both_bg] = np.minimum(anime_mask.data[both_bg], sec_mask.data[both_bg])

            if (
                analysis.background_type
                in (BackgroundType.SOLID, BackgroundType.NEAR_SOLID)
                and analysis.border_connected_bg_mask is not None
            ):
                trad_req = JobRequest(
                    job_id=request.job_id,
                    document_id=request.document_id,
                    document_version=request.document_version,
                    mode=RemovalMode.SOLID_MANUAL,
                    shadow_policy=request.shadow_policy,
                    parameters=request.parameters,
                )
                trad_res = self._traditional.segment(
                    document, analysis, trad_req, cancel_token=cancel_token
                )
                trad_flagged, trad_disagree = self._check_disagreement(
                    trad_res.composite_mask.data,
                    fused,
                    "traditional_lab_floodfill",
                    "anime_fused",
                    warnings,
                )
                needs_review = needs_review or trad_flagged
                debug_masks["traditional_vs_fused_disagreement"] = trad_disagree

            final_alpha = fused

        elif mode == RemovalMode.HIGH_QUALITY:
            base_id = request.model_id or "birefnet-general"
            base_adapter = self._registry.acquire_exclusive(base_id, device=device)
            coarse_mask = base_adapter.predict_mask(document, cancel_token=cancel_token)
            models_used.append(base_id)
            model_revisions[base_id] = base_adapter.info().revision

            refined_mask = self._matting_refiner.refine(
                document, coarse_mask, cancel_token=cancel_token
            )
            models_used.append("birefnet-matting")
            model_revisions["birefnet-matting"] = self._registry.get_info(
                "birefnet-matting"
            ).revision

            flagged, disagreement = self._check_disagreement(
                coarse_mask.data,
                refined_mask.data,
                base_id,
                "birefnet-matting",
                warnings,
            )
            needs_review = needs_review or flagged
            debug_masks["coarse_mask"] = coarse_mask.data
            debug_masks["disagreement"] = disagreement
            final_alpha = refined_mask.data

        elif (
            mode == RemovalMode.SMART_AUTO
            and analysis.background_type
            in (BackgroundType.SOLID, BackgroundType.NEAR_SOLID)
        ):
            trad_req = JobRequest(
                job_id=request.job_id,
                document_id=request.document_id,
                document_version=request.document_version,
                mode=RemovalMode.SOLID_MANUAL,
                shadow_policy=request.shadow_policy,
                parameters=request.parameters,
            )
            trad_res = self._traditional.segment(
                document, analysis, trad_req, cancel_token=cancel_token
            )
            models_used.extend(trad_res.models_used)
            warnings.extend(trad_res.warnings)
            debug_masks.update(trad_res.debug_masks)

            ai_id = request.model_id or "birefnet-general-lite"
            ai_adapter = self._registry.acquire_exclusive(ai_id, device=device)
            ai_mask = ai_adapter.predict_mask(document, cancel_token=cancel_token)
            models_used.append(ai_id)
            model_revisions[ai_id] = ai_adapter.info().revision

            flagged, disagreement = self._check_disagreement(
                trad_res.composite_mask.data,
                ai_mask.data,
                "traditional_lab_floodfill",
                ai_id,
                warnings,
            )
            needs_review = needs_review or flagged
            debug_masks["ai_reference"] = ai_mask.data
            debug_masks["disagreement"] = disagreement

            # Start from traditional result so white interiors (T04) & edge-touching torso (T05) stay protected.
            fused = trad_res.composite_mask.data.copy()
            holes_mask = trad_res.debug_masks.get("enclosed_hole_candidates")
            if holes_mask is not None and np.any(holes_mask > 0):
                # Remove enclosed hole candidates ONLY where AI agrees background (<= 64) (T06).
                verified_holes = (holes_mask > 0) & (ai_mask.data <= 64)
                if np.any(verified_holes):
                    fused[verified_holes] = 0
                    hole_rim = compute_local_edge_band(
                        np.where(verified_holes, np.uint8(0), np.uint8(255)),
                        radius_px=2,
                    )
                    rim_update = hole_rim & (~verified_holes) & (ai_mask.data < fused)
                    fused[rim_update] = ai_mask.data[rim_update]

            final_alpha = fused

        elif mode == RemovalMode.SPECIFIED_OBJECTS:
            target_id = request.model_id or "sam2.1-hiera-tiny"
            params = request.parameters or {}
            if self._registry.has_adapter(target_id):
                adapter = self._registry.acquire_exclusive(target_id, device=device)
                models_used.append(target_id)
                model_revisions[target_id] = adapter.info().revision

                has_prompt = (
                    params.get("point_coords") is not None
                    or params.get("box") is not None
                )
                if has_prompt and hasattr(adapter, "predict_prompt"):
                    inst = adapter.predict_prompt(
                        document,
                        point_coords=params.get("point_coords"),
                        point_labels=params.get("point_labels"),
                        box=params.get("box"),
                        multimask_output=params.get("multimask_output"),
                        cancel_token=cancel_token,
                    )
                    explicit_instances = (inst,)
                elif hasattr(adapter, "generate_candidates"):
                    cand_kwargs = {
                        k: params[k]
                        for k in (
                            "points_per_side",
                            "pred_iou_thresh",
                            "stability_score_thresh",
                            "max_candidates",
                        )
                        if k in params and params[k] is not None
                    }
                    explicit_instances = adapter.generate_candidates(
                        document, **cand_kwargs, cancel_token=cancel_token
                    )
                else:
                    ai_mask = adapter.predict_mask(
                        document, cancel_token=cancel_token, **params
                    )
                    explicit_instances = _extract_object_instances(
                        ai_mask.data, source_model=target_id
                    )
            elif analysis.background_type in (
                BackgroundType.SOLID,
                BackgroundType.NEAR_SOLID,
            ):
                trad_res = self._traditional.segment(
                    document, analysis, request, cancel_token=cancel_token
                )
                models_used.extend(trad_res.models_used)
                warnings.extend(trad_res.warnings)
                debug_masks.update(trad_res.debug_masks)
                explicit_instances = trad_res.objects
            else:
                raise ModelNotAvailableError(
                    f"Model '{target_id}' is not registered for SPECIFIED_OBJECTS mode."
                )

            explicit_instances = detect_instance_overlaps(explicit_instances)
            overlapping_ids = [
                inst.instance_id
                for inst in explicit_instances
                if inst.overlap_warnings
            ]
            if overlapping_ids:
                warnings.append(
                    DiagnosticWarning(
                        code="INSTANCE_OVERLAP",
                        level=WarningLevel.WARNING,
                        message=(
                            f"Detected overlap across {len(overlapping_ids)} object candidate(s); "
                            "review candidate selection before export."
                        ),
                        details={"overlapping_instance_ids": overlapping_ids},
                    )
                )
                needs_review = True

            selected_ids = tuple(inst.instance_id for inst in explicit_instances)
            final_alpha = (
                DefaultInstanceService()
                .compose_mask(
                    document,
                    explicit_instances,
                    MultiObjectOutputMode.KEEP_ALL,
                    selected_ids=selected_ids,
                )
                .data
            )

        else:
            # SMART_AUTO on non-solid (COMPLEX, GRADIENT_OR_MULTICOLOR, UNCERTAIN, EXISTING_TRANSPARENCY)
            # or fallback for other modes when routed here.
            ai_id = request.model_id or "birefnet-general"
            ai_adapter = self._registry.acquire_exclusive(ai_id, device=device)
            ai_mask = ai_adapter.predict_mask(document, cancel_token=cancel_token)
            models_used.append(ai_id)
            model_revisions[ai_id] = ai_adapter.info().revision
            final_alpha = ai_mask.data

        _check_cancel(cancel_token)

        # Original alpha ceiling (T12)
        final_alpha = np.minimum(final_alpha, document.original_alpha).astype(
            np.uint8, copy=False
        )
        source_label = "+".join(models_used) if models_used else "hybrid"
        instances = (
            explicit_instances
            if explicit_instances is not None
            else _extract_object_instances(final_alpha, source_model=source_label)
        )

        elapsed = time.perf_counter() - t0
        return SegmentationResult(
            composite_mask=Mask(data=final_alpha, source=source_label),
            objects=instances,
            analysis=analysis,
            models_used=tuple(models_used),
            model_revisions=model_revisions,
            parameters=dict(request.parameters or {}),
            elapsed_seconds=elapsed,
            needs_review=needs_review,
            warnings=_dedup_warnings(warnings),
            debug_masks=debug_masks,
        )
