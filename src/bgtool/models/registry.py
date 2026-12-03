"""Model provenance catalog and single-active-model exclusive registry."""

from __future__ import annotations

import gc

from bgtool.core.contracts import (
    DevicePreference,
    ModelAdapter,
    ModelCapability,
    ModelInfo,
    ModelNotAvailableError,
)

BUILTIN_MODELS: dict[str, ModelInfo] = {
    "birefnet-general": ModelInfo(
        model_id="birefnet-general",
        display_name="BiRefNet General (rembg)",
        backend="rembg",
        source_url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx",
        revision="v0.0.0",
        license_name="MIT",
        sha256=None,
        capabilities=ModelCapability(supports_general_fg=True, supports_cpu=True),
    ),
    "birefnet-general-lite": ModelInfo(
        model_id="birefnet-general-lite",
        display_name="BiRefNet General Lite (rembg)",
        backend="rembg",
        source_url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
        revision="v0.0.0",
        license_name="MIT",
        sha256=None,
        capabilities=ModelCapability(supports_general_fg=True, supports_cpu=True),
    ),
    "isnet-anime": ModelInfo(
        model_id="isnet-anime",
        display_name="ISNet Anime (rembg)",
        backend="rembg",
        source_url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-anime.onnx",
        revision="v0.0.0",
        license_name="Apache 2.0 / MIT",
        sha256=None,
        capabilities=ModelCapability(supports_anime=True, supports_cpu=True),
    ),
    "u2net": ModelInfo(
        model_id="u2net",
        display_name="U2-Net (rembg)",
        backend="rembg",
        source_url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx",
        revision="v0.0.0",
        license_name="Apache 2.0",
        sha256=None,
        capabilities=ModelCapability(supports_general_fg=True, supports_cpu=True),
    ),
    "birefnet-matting": ModelInfo(
        model_id="birefnet-matting",
        display_name="BiRefNet Matting (PyTorch Local Snapshot)",
        backend="pytorch_local_snapshot",
        source_url="https://huggingface.co/ZhengPeng7/BiRefNet-matting",
        revision="eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9",
        license_name="MIT",
        sha256="a9875de5b1e6c8eb5fdaa8c727a82927ce442cdc87ba3abee6a77e6fa46c25bb",
        capabilities=ModelCapability(
            supports_matting=True,
            supports_cpu=True,
            supports_cuda=True,
        ),
    ),
    "sam2.1-hiera-tiny": ModelInfo(
        model_id="sam2.1-hiera-tiny",
        display_name="SAM 2.1 Hiera Tiny",
        backend="sam2",
        source_url="https://huggingface.co/facebook/sam2.1-hiera-tiny",
        revision="2b90b9f5ceec907a1c18123530e92e794ad901a4",
        license_name="Apache 2.0",
        sha256="7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69",
        capabilities=ModelCapability(
            supports_multi_object=True,
            supports_prompts=True,
            supports_cpu=True,
            supports_cuda=True,
        ),
    ),
    "grounding-dino-tiny": ModelInfo(
        model_id="grounding-dino-tiny",
        display_name="Grounding DINO Tiny (Optional P2)",
        backend="transformers",
        source_url="https://huggingface.co/IDEA-Research/grounding-dino-tiny",
        revision="main",
        license_name="Apache 2.0",
        sha256=None,
        capabilities=ModelCapability(supports_text_prompt=True, supports_cpu=True),
        is_optional_p2=True,
    ),
    "gemini-api": ModelInfo(
        model_id="gemini-api",
        display_name="Gemini API (Optional P2)",
        backend="google-genai",
        source_url="https://ai.google.dev/",
        revision="cloud-api",
        license_name="Proprietary API",
        sha256=None,
        capabilities=ModelCapability(supports_text_prompt=True, supports_cpu=True),
        is_optional_p2=True,
    ),
}


class ModelRegistry:
    """Registry of ModelInfo entries and ModelAdapter instances with exclusive loading."""

    def __init__(self, initial_models: dict[str, ModelInfo] | None = None) -> None:
        self._infos: dict[str, ModelInfo] = dict(
            BUILTIN_MODELS if initial_models is None else initial_models
        )
        self._adapters: dict[str, ModelAdapter] = {}

    def register_info(self, info: ModelInfo) -> None:
        """Register or update metadata for a model."""
        self._infos[info.model_id] = info

    def register_adapter(self, adapter: ModelAdapter) -> None:
        """Register a `ModelAdapter` instance keyed by `adapter.info().model_id`."""
        info = adapter.info()
        self._infos[info.model_id] = info
        self._adapters[info.model_id] = adapter

    def get_info(self, model_id: str) -> ModelInfo:
        """Return `ModelInfo` for `model_id` or raise `ModelNotAvailableError`."""
        if model_id not in self._infos:
            raise ModelNotAvailableError(f"Unknown model_id: {model_id!r}")
        return self._infos[model_id]

    def list_models(self) -> tuple[ModelInfo, ...]:
        """Return all registered `ModelInfo` entries."""
        return tuple(self._infos.values())

    def has_adapter(self, model_id: str) -> bool:
        """Return True if an adapter instance is registered for `model_id`."""
        return model_id in self._adapters

    def get_adapter(self, model_id: str) -> ModelAdapter:
        """Return registered `ModelAdapter` for `model_id` or raise `ModelNotAvailableError`."""
        if model_id not in self._adapters:
            raise ModelNotAvailableError(
                f"No model adapter registered for '{model_id}'."
            )
        return self._adapters[model_id]

    def loaded_model_ids(self) -> tuple[str, ...]:
        """Return IDs of all adapters currently reporting `is_loaded() == True`."""
        return tuple(
            model_id for model_id, adapter in self._adapters.items() if adapter.is_loaded()
        )

    def acquire_exclusive(
        self,
        model_id: str,
        device: DevicePreference = DevicePreference.AUTO,
    ) -> ModelAdapter:
        """Unload any other loaded adapter (+ gc.collect), then load and return `model_id`."""
        target = self.get_adapter(model_id)

        unloaded_any = False
        for other_id, adapter in self._adapters.items():
            if other_id != model_id and adapter.is_loaded():
                adapter.unload()
                unloaded_any = True

        if unloaded_any:
            gc.collect()

        if not target.is_loaded():
            target.load(device=device)
        return target

    def unload_all(self) -> None:
        """Unload all loaded adapters and trigger garbage collection."""
        unloaded_any = False
        for adapter in self._adapters.values():
            if adapter.is_loaded():
                adapter.unload()
                unloaded_any = True
        if unloaded_any:
            gc.collect()
