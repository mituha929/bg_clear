"""Shared data contracts, enums, exceptions, and service protocols for bgtool.

This module sits at the core boundary and MUST remain strictly independent
of any GUI framework (e.g. PySide6/Qt) or specific model inference libraries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class BackgroundType(str, Enum):
    """Classification result from background analysis."""

    SOLID = "solid"
    NEAR_SOLID = "near_solid"
    GRADIENT_OR_MULTICOLOR = "gradient_or_multicolor"
    COMPLEX = "complex"
    EXISTING_TRANSPARENCY = "existing_transparency"
    UNCERTAIN = "uncertain"


class RemovalMode(str, Enum):
    """User-selectable background removal strategies (Spec Section 7)."""

    SMART_AUTO = "smart_auto"
    FAST = "fast"
    ANIME = "anime"
    HIGH_QUALITY = "high_quality"
    SPECIFIED_OBJECTS = "specified_objects"
    SOLID_MANUAL = "solid_manual"


class MultiObjectOutputMode(str, Enum):
    """Multi-object export operation modes (Spec Section 8.1)."""

    KEEP_ALL = "keep_all"  # Mode A
    KEEP_SELECTED = "keep_selected"  # Mode B
    EXPORT_INDIVIDUAL = "export_individual"  # Mode C
    REMOVE_SELECTED = "remove_selected"  # Mode D


class JobStatus(str, Enum):
    """Execution status of a processing job."""

    PENDING = "pending"
    RUNNING = "running"
    CANCELLING = "cancelling"
    SUCCESS = "success"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"
    CANCELLED = "cancelled"


class WarningLevel(str, Enum):
    """Severity of diagnostic warnings."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class ShadowPolicy(str, Enum):
    """How cast shadows on the background should be handled."""

    REMOVE_CAST_SHADOW = "remove_cast_shadow"
    KEEP_SHADOW = "keep_shadow"


class UnsupportedFormatPolicy(str, Enum):
    """Policy for non-8-bit, CMYK, animated, or multi-page inputs."""

    ASK_USER = "ask_user"
    REJECT = "reject"
    CONVERT_WITH_CONSENT = "convert_with_consent"


class EdgeDecontaminationMode(str, Enum):
    """Edge color decontamination policy (Spec Section 2)."""

    OFF = "off"  # Default: strictly preserve all original RGB pixels
    SEMI_TRANSPARENT_ONLY = "semi_transparent_only"


class DevicePreference(str, Enum):
    """Compute device preference for model inference."""

    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class BgToolError(Exception):
    """Base exception for all bgtool domain errors."""

    def __init__(self, message: str, error_code: str = "BGTOOL_ERROR") -> None:
        super().__init__(message)
        self.error_code = error_code


class UnsupportedFormatError(BgToolError):
    """Raised when an input file format, bit depth, or color mode is unsupported."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="UNSUPPORTED_FORMAT")


class InvalidCropError(BgToolError):
    """Raised when a crop rectangle violates integer or image boundary constraints."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="INVALID_CROP")


class ModelNotAvailableError(BgToolError):
    """Raised when a required model or its local weights are missing."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="MODEL_NOT_AVAILABLE")


class ModelDownloadError(BgToolError):
    """Raised when downloading model weights fails."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="MODEL_DOWNLOAD_FAILED")


class ModelInferenceError(BgToolError):
    """Raised when model inference fails at runtime."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="MODEL_INFERENCE_FAILED")


class FileProtectionError(BgToolError):
    """Raised when an operation would violate source file or overwrite protection."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="FILE_PROTECTION_VIOLATION")


class JobCancelledError(BgToolError):
    """Raised when a background job is cooperatively cancelled."""

    def __init__(self, message: str = "Job was cancelled.") -> None:
        super().__init__(message, error_code="JOB_CANCELLED")


class StaleResultError(BgToolError):
    """Raised when a job result does not match the active document ID/version."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="STALE_RESULT")


# ---------------------------------------------------------------------------
# Core Data Structures
# ---------------------------------------------------------------------------


def _is_strict_int(value: Any) -> bool:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class CropRect:
    """Half-open integer rectangle [x, x + width) x [y, y + height) in source image pixels."""

    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if not (
            _is_strict_int(self.x)
            and _is_strict_int(self.y)
            and _is_strict_int(self.width)
            and _is_strict_int(self.height)
        ):
            raise InvalidCropError(
                f"CropRect fields must be integers, got ({self.x!r}, {self.y!r}, {self.width!r}, {self.height!r})."
            )
        if self.x < 0 or self.y < 0:
            raise InvalidCropError(f"CropRect origin must be >= 0, got ({self.x}, {self.y}).")
        if self.width < 1 or self.height < 1:
            raise InvalidCropError(f"CropRect dimensions must be >= 1, got ({self.width}, {self.height}).")

    def validate_against(self, img_w: int, img_h: int) -> None:
        """Verify that this rectangle fits strictly inside an image of size (img_w, img_h)."""
        if not (_is_strict_int(img_w) and _is_strict_int(img_h)) or img_w < 1 or img_h < 1:
            raise InvalidCropError(f"Invalid image dimensions: ({img_w!r}, {img_h!r}).")
        if self.x + self.width > img_w or self.y + self.height > img_h:
            raise InvalidCropError(
                f"CropRect [x={self.x}, y={self.y}, w={self.width}, h={self.height}] "
                f"exceeds image bounds ({img_w}x{img_h})."
            )

    def as_box(self) -> tuple[int, int, int, int]:
        """Return (left, top, right, bottom) half-open box coordinates."""
        return (self.x, self.y, self.x + self.width, self.y + self.height)


@dataclass(frozen=True)
class DiagnosticWarning:
    """Structured warning or review signal produced during analysis/segmentation/I/O."""

    code: str
    level: WarningLevel
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ImageDocument:
    """Immutable source image document after EXIF-orientation normalization."""

    document_id: str
    version: int
    source_path: Path
    source_sha256: str
    width: int
    height: int
    rgba: np.ndarray
    original_alpha: np.ndarray
    had_alpha: bool
    color_mode: str
    icc_profile: bytes | None = None
    exif_normalized: bool = True
    warnings: tuple[DiagnosticWarning, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.rgba, np.ndarray) or self.rgba.dtype != np.uint8:
            raise ValueError("ImageDocument.rgba must be a uint8 numpy ndarray.")
        if self.rgba.shape != (self.height, self.width, 4):
            raise ValueError(
                f"ImageDocument.rgba shape {self.rgba.shape} does not match ({self.height}, {self.width}, 4)."
            )
        if not isinstance(self.original_alpha, np.ndarray) or self.original_alpha.dtype != np.uint8:
            raise ValueError("ImageDocument.original_alpha must be a uint8 numpy ndarray.")
        if self.original_alpha.shape != (self.height, self.width):
            raise ValueError(
                f"ImageDocument.original_alpha shape {self.original_alpha.shape} does not match ({self.height}, {self.width})."
            )
        # Lock source arrays to guarantee pixel immutability across modules.
        self.rgba.flags.writeable = False
        self.original_alpha.flags.writeable = False


@dataclass(frozen=True)
class ColorCandidate:
    """Estimated background color cluster candidate."""

    rgb: tuple[int, int, int]
    lab: tuple[float, float, float]
    coverage_ratio: float
    delta_e_p50: float
    delta_e_p90: float


@dataclass(frozen=True)
class BackgroundAnalysis:
    """Result of pre-segmentation background & foreground candidate analysis."""

    background_type: BackgroundType
    color_candidates: tuple[ColorCandidate, ...]
    border_connected_bg_mask: np.ndarray | None
    foreground_bboxes: tuple[CropRect, ...]
    confidence: float
    metrics: dict[str, float] = field(default_factory=dict)
    warnings: tuple[DiagnosticWarning, ...] = ()


@dataclass(frozen=True)
class Mask:
    """Single-channel 8-bit alpha mask in source image coordinates (H x W)."""

    data: np.ndarray
    source: str

    def __post_init__(self) -> None:
        if not isinstance(self.data, np.ndarray) or self.data.ndim != 2:
            raise ValueError("Mask.data must be a 2D numpy ndarray (H, W).")
        if self.data.dtype != np.uint8:
            raise ValueError(f"Mask.data dtype must be uint8 (0..255), got {self.data.dtype}.")

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        return int(self.data.shape[1])


@dataclass(frozen=True)
class ObjectInstance:
    """Detected or user-prompted foreground object candidate."""

    instance_id: str
    name: str
    bbox: CropRect
    mask: Mask
    source_model: str
    quality_score: float | None = None
    selected: bool = True
    overlap_warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class SegmentationResult:
    """Complete segmentation output for a single image document."""

    composite_mask: Mask
    objects: tuple[ObjectInstance, ...]
    analysis: BackgroundAnalysis | None
    models_used: tuple[str, ...]
    model_revisions: dict[str, str] = field(default_factory=dict)
    parameters: dict[str, Any] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    needs_review: bool = False
    warnings: tuple[DiagnosticWarning, ...] = ()
    debug_masks: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class OutputConfig:
    """Export configuration without altering segmentation logic."""

    output_dir: Path
    crop_rect: CropRect | None = None
    multi_object_mode: MultiObjectOutputMode = MultiObjectOutputMode.KEEP_ALL
    tight_crop_objects: bool = False
    crop_padding: int = 0
    preserve_original_bg_on_remove: bool = False
    edge_decontamination: EdgeDecontaminationMode = EdgeDecontaminationMode.OFF
    edge_choke_px: float = 0.0
    alpha_cutoff: int = 0
    defringe_strength: float = 1.0
    include_drawing_layer: bool = True
    write_manifest: bool = True


@dataclass(frozen=True)
class JobRequest:
    """Work item submitted by GUI or batch queue to Application Service."""

    job_id: str
    document_id: str
    document_version: int
    mode: RemovalMode = RemovalMode.SMART_AUTO
    model_id: str | None = None
    selected_object_ids: tuple[str, ...] = ()
    output_config: OutputConfig | None = None
    device_preference: DevicePreference = DevicePreference.AUTO
    shadow_policy: ShadowPolicy = ShadowPolicy.REMOVE_CAST_SHADOW
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class JobResult:
    """Outcome of executing a JobRequest."""

    job_id: str
    document_id: str
    document_version: int
    status: JobStatus
    segmentation: SegmentationResult | None = None
    output_paths: tuple[Path, ...] = ()
    manifest_path: Path | None = None
    error_code: str | None = None
    error_message: str | None = None
    elapsed_seconds: float = 0.0
    warnings: tuple[DiagnosticWarning, ...] = ()


@dataclass(frozen=True)
class ModelCapability:
    """Declared capabilities of a segmentation or matting model adapter."""

    supports_general_fg: bool = False
    supports_anime: bool = False
    supports_matting: bool = False
    supports_multi_object: bool = False
    supports_prompts: bool = False
    supports_text_prompt: bool = False
    supports_cpu: bool = True
    supports_cuda: bool = False


@dataclass(frozen=True)
class ModelInfo:
    """Metadata, provenance, and licensing entry for a registered model."""

    model_id: str
    display_name: str
    backend: str
    source_url: str
    revision: str
    license_name: str
    sha256: str | None
    capabilities: ModelCapability
    local_path: Path | None = None
    is_optional_p2: bool = False


# ---------------------------------------------------------------------------
# Service & Adapter Protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class CancellationToken(Protocol):
    """Cooperative cancellation handle checked during long-running jobs."""

    def is_cancelled(self) -> bool:
        ...

    def raise_if_cancelled(self) -> None:
        ...


@runtime_checkable
class BackgroundAnalyzer(Protocol):
    """Analyzes background colors, border connectivity, and foreground regions."""

    def analyze(self, document: ImageDocument) -> BackgroundAnalysis:
        ...


@runtime_checkable
class ModelAdapter(Protocol):
    """Lifecycle and inference contract for a local or optional model backend."""

    def info(self) -> ModelInfo:
        ...

    def is_loaded(self) -> bool:
        ...

    def load(self, device: DevicePreference = DevicePreference.AUTO) -> None:
        ...

    def unload(self) -> None:
        ...

    def predict_mask(
        self,
        document: ImageDocument,
        cancel_token: CancellationToken | None = None,
        **kwargs: Any,
    ) -> Mask:
        ...


@runtime_checkable
class Segmenter(Protocol):
    """Produces foreground segmentation from an ImageDocument and BackgroundAnalysis."""

    def segment(
        self,
        document: ImageDocument,
        analysis: BackgroundAnalysis,
        request: JobRequest,
        cancel_token: CancellationToken | None = None,
    ) -> SegmentationResult:
        ...


@runtime_checkable
class MattingRefiner(Protocol):
    """Refines hair/fur/semi-transparent edges on an existing segmentation mask."""

    def refine(
        self,
        document: ImageDocument,
        coarse_mask: Mask,
        cancel_token: CancellationToken | None = None,
    ) -> Mask:
        ...


@runtime_checkable
class InstanceService(Protocol):
    """Manages multi-object candidates, selection, merge/split, and composite masks."""

    def compose_mask(
        self,
        document: ImageDocument,
        instances: tuple[ObjectInstance, ...],
        mode: MultiObjectOutputMode,
        selected_ids: tuple[str, ...],
        preserve_original_bg: bool = False,
    ) -> Mask:
        ...


@runtime_checkable
class ImageIOService(Protocol):
    """Loads source images safely while protecting original bytes."""

    def load(
        self,
        path: Path,
        unsupported_policy: UnsupportedFormatPolicy = UnsupportedFormatPolicy.REJECT,
    ) -> ImageDocument:
        ...


@runtime_checkable
class ExportService(Protocol):
    """Applies pixel-exact crop and lossless uncompressed 8-bit RGBA PNG export."""

    def export(
        self,
        document: ImageDocument,
        mask: Mask | None,
        config: OutputConfig,
        instances: tuple[ObjectInstance, ...] = (),
    ) -> tuple[tuple[Path, ...], Path | None]:
        ...
