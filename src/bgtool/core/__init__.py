"""Core domain algorithms, contracts, and protocols for bgtool."""

from bgtool.core.analysis import (
    LabBackgroundAnalyzer,
    compute_delta_e76,
    rgb_to_cie_lab,
)
from bgtool.core.segmentation import TraditionalSolidSegmenter

__all__ = [
    "LabBackgroundAnalyzer",
    "TraditionalSolidSegmenter",
    "compute_delta_e76",
    "rgb_to_cie_lab",
]
