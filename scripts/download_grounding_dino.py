"""Controlled download & manifest registration for IDEA-Research/grounding-dino-tiny (Apache 2.0)."""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from bgtool.models.cache_manager import ModelCacheManager

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "models_cache"
REPO_ID = "IDEA-Research/grounding-dino-tiny"


def main() -> int:
    cache = ModelCacheManager(CACHE_DIR)
    cache.apply_process_env()
    target_dir = cache.hf_dir / "grounding_dino_tiny"
    target_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    info = api.model_info(REPO_ID)
    revision = str(info.sha or "main")

    snapshot_download(
        repo_id=REPO_ID,
        revision=revision,
        local_dir=str(target_dir),
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "preprocessor_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
        ],
    )

    weights = target_dir / "model.safetensors"
    entry = cache.record_model_artifact(
        model_id="grounding-dino-tiny",
        backend="transformers",
        package_version=__import__("transformers").__version__,
        source_url=f"https://huggingface.co/{REPO_ID}",
        revision=revision,
        file_path=weights,
        license_name="Apache 2.0",
        cpu_supported=True,
        code_audit_status="PURE_PYTORCH_TRANSFORMERS_NO_REMOTE_CODE",
    )
    print(json.dumps(entry, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
