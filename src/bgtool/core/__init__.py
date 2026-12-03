"""Core domain algorithms, contracts, and protocols for bgtool."""

from bgtool.core.analysis import (
    LabBackgroundAnalyzer,
    compute_delta_e76,
    rgb_to_cie_lab,
)
from bgtool.core.hybrid_segmenter import (
    SmartHybridSegmenter,
    compute_mask_agreement,
)
from bgtool.core.matting import (
    LocalEdgeMattingRefiner,
    compute_local_edge_band,
    decontaminate_semi_transparent_edges,
)
from bgtool.core.segmentation import TraditionalSolidSegmenter

__all__ = [
    "LabBackgroundAnalyzer",
    "LocalEdgeMattingRefiner",
    "SmartHybridSegmenter",
    "TraditionalSolidSegmenter",
    "compute_delta_e76",
    "compute_local_edge_band",
    "compute_mask_agreement",
    "decontaminate_semi_transparent_edges",
    "rgb_to_cie_lab",
]
