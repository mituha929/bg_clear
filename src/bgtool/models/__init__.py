"""Model cache management, provenance registry, and inference adapters."""

from bgtool.models.birefnet_matting_adapter import (
    AUDITED_FILES_SHA256,
    BIREFNET_MATTING_REVISION,
    BiRefNetMattingAdapter,
)
from bgtool.models.cache_manager import ModelCacheManager, get_default_cache_root
from bgtool.models.grounding_dino_adapter import (
    GROUNDING_DINO_REVISION,
    GROUNDING_DINO_WEIGHTS_SHA256,
    GroundingDinoAdapter,
    TextDetectionBox,
    format_grounding_dino_prompt,
)
from bgtool.models.registry import BUILTIN_MODELS, ModelRegistry
from bgtool.models.rembg_adapter import REMBG_DOWNLOAD_SPECS, RembgModelAdapter
from bgtool.models.sam2_adapter import (
    SAM2_CHECKPOINT_SHA256,
    SAM2_CONFIG_NAME,
    Sam2ModelAdapter,
)

__all__ = [
    "AUDITED_FILES_SHA256",
    "BIREFNET_MATTING_REVISION",
    "BUILTIN_MODELS",
    "BiRefNetMattingAdapter",
    "GROUNDING_DINO_REVISION",
    "GROUNDING_DINO_WEIGHTS_SHA256",
    "GroundingDinoAdapter",
    "ModelCacheManager",
    "ModelRegistry",
    "REMBG_DOWNLOAD_SPECS",
    "RembgModelAdapter",
    "SAM2_CHECKPOINT_SHA256",
    "SAM2_CONFIG_NAME",
    "Sam2ModelAdapter",
    "TextDetectionBox",
    "format_grounding_dino_prompt",
    "get_default_cache_root",
]
