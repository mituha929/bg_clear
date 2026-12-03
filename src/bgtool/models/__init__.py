"""Model cache management, provenance registry, and inference adapters."""

from bgtool.models.cache_manager import ModelCacheManager, get_default_cache_root
from bgtool.models.registry import BUILTIN_MODELS, ModelRegistry
from bgtool.models.rembg_adapter import REMBG_DOWNLOAD_SPECS, RembgModelAdapter

__all__ = [
    "BUILTIN_MODELS",
    "ModelCacheManager",
    "ModelRegistry",
    "REMBG_DOWNLOAD_SPECS",
    "RembgModelAdapter",
    "get_default_cache_root",
]
