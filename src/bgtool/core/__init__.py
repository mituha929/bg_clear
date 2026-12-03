"""Core domain algorithms, contracts, and protocols for bgtool."""

from bgtool.core.analysis import (
    LabBackgroundAnalyzer,
    compute_delta_e76,
    rgb_to_cie_lab,
)
from bgtool.core.brush import (
    BrushMode,
    BrushStroke,
    apply_brush_dab,
    apply_brush_stroke,
)
from bgtool.core.hybrid_segmenter import (
    SmartHybridSegmenter,
    compute_mask_agreement,
)
from bgtool.core.instances import (
    DefaultInstanceService,
    compute_bbox_from_alpha,
    detect_instance_overlaps,
)
from bgtool.core.matting import (
    LocalEdgeMattingRefiner,
    compute_local_edge_band,
    decontaminate_semi_transparent_edges,
)
from bgtool.core.segmentation import TraditionalSolidSegmenter

__all__ = [
    "BrushMode",
    "BrushStroke",
    "DefaultInstanceService",
    "LabBackgroundAnalyzer",
    "LocalEdgeMattingRefiner",
    "SmartHybridSegmenter",
    "TraditionalSolidSegmenter",
    "apply_brush_dab",
    "apply_brush_stroke",
    "compute_bbox_from_alpha",
    "compute_delta_e76",
    "compute_local_edge_band",
    "compute_mask_agreement",
    "decontaminate_semi_transparent_edges",
    "detect_instance_overlaps",
    "rgb_to_cie_lab",
]
