"""Local model cache directory isolation, atomic manifest, and weight import."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bgtool.core.contracts import ModelDownloadError, ModelNotAvailableError


def get_default_cache_root() -> Path:
    """Return the resolved model cache root from BGTOOL_MODELS_DIR or LOCALAPPDATA."""
    override = os.environ.get("BGTOOL_MODELS_DIR")
    if override:
        return Path(override).resolve()

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data).resolve() / "bgtool" / "models"
    return (Path.home() / "AppData" / "Local").resolve() / "bgtool" / "models"


class ModelCacheManager:
    """Manages isolated local cache directories, checksums, and manifest.json."""

    def __init__(self, cache_root: Path | None = None) -> None:
        self.cache_root: Path = (
            Path(cache_root) if cache_root is not None else get_default_cache_root()
        ).resolve()
        self.rembg_dir: Path = self.cache_root / "rembg"
        self.hf_dir: Path = self.cache_root / "huggingface"
        self.torch_dir: Path = self.cache_root / "torch"
        self.sam2_dir: Path = self.cache_root / "sam2"
        self.manifest_path: Path = self.cache_root / "manifest.json"

    def ensure_dirs(self) -> None:
        """Create cache root and backend subdirectories if they do not exist."""
        for directory in (
            self.cache_root,
            self.rembg_dir,
            self.hf_dir,
            self.torch_dir,
            self.sam2_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def apply_process_env(self) -> dict[str, str]:
        """Set U2NET_HOME, HF_HOME, and TORCH_HOME to the isolated cache subdirectories."""
        self.ensure_dirs()
        env_map = {
            "U2NET_HOME": str(self.rembg_dir),
            "HF_HOME": str(self.hf_dir),
            "TORCH_HOME": str(self.torch_dir),
        }
        os.environ.update(env_map)
        return env_map

    @staticmethod
    def compute_sha256(path: Path) -> str:
        """Compute lowercase hex SHA-256 digest of a file."""
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1_048_576), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def compute_md5(path: Path) -> str:
        """Compute lowercase hex MD5 digest of a file."""
        digest = hashlib.md5()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1_048_576), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def load_manifest(self) -> dict[str, Any]:
        """Load manifest.json or return an empty manifest schema."""
        if not self.manifest_path.is_file():
            return {"schema_version": 1, "models": {}}

        with open(self.manifest_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return {"schema_version": 1, "models": {}}
        data.setdefault("schema_version", 1)
        if not isinstance(data.get("models"), dict):
            data["models"] = {}
        return data

    def save_manifest(self, data: dict[str, Any]) -> None:
        """Atomically persist `data` to manifest.json via a same-directory temp file."""
        self.cache_root.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.cache_root,
                prefix=".manifest_",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                json.dump(data, fh, indent=2, ensure_ascii=False, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.manifest_path)
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def record_model_artifact(
        self,
        model_id: str,
        backend: str,
        package_version: str,
        source_url: str,
        revision: str,
        file_path: Path,
        license_name: str,
        cpu_supported: bool | None = None,
        code_audit_status: str = "N/A",
    ) -> dict[str, Any]:
        """Record file metadata and SHA-256 in manifest.json."""
        resolved = Path(file_path).resolve()
        if not resolved.is_file():
            raise ModelNotAvailableError(f"Model artifact does not exist: {resolved}")

        try:
            rel_path = resolved.relative_to(self.cache_root).as_posix()
        except ValueError:
            rel_path = str(resolved)

        entry: dict[str, Any] = {
            "model_id": model_id,
            "backend": backend,
            "package_version": package_version,
            "source_url": source_url,
            "revision": revision,
            "relative_path": rel_path,
            "size_bytes": resolved.stat().st_size,
            "sha256": self.compute_sha256(resolved),
            "license_name": license_name,
            "cpu_supported": cpu_supported,
            "code_audit_status": code_audit_status,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        manifest = self.load_manifest()
        manifest["models"][model_id] = entry
        self.save_manifest(manifest)
        return entry

    def import_local_weight(
        self,
        model_id: str,
        src_path: Path,
        backend: str,
        target_rel_path: str,
        source_url: str = "local_import",
        revision: str = "local",
        license_name: str = "unknown",
        expected_sha256: str | None = None,
        expected_md5: str | None = None,
    ) -> Path:
        """Verify checksums of `src_path`, copy atomically into cache, and record manifest."""
        source = Path(src_path).resolve()
        if not source.is_file():
            raise ModelDownloadError(f"Local weight source file not found: {source}")

        dest_path = (self.cache_root / target_rel_path).resolve()
        if not dest_path.is_relative_to(self.cache_root):
            raise ModelDownloadError(
                f"Target relative path escapes cache root: {target_rel_path!r}"
            )

        if expected_sha256 is not None:
            actual_sha = self.compute_sha256(source)
            if actual_sha.lower() != expected_sha256.strip().lower():
                raise ModelDownloadError(
                    f"SHA-256 mismatch for '{model_id}': expected {expected_sha256}, got {actual_sha}."
                )

        if expected_md5 is not None:
            actual_md5 = self.compute_md5(source)
            if actual_md5.lower() != expected_md5.strip().lower():
                raise ModelDownloadError(
                    f"MD5 mismatch for '{model_id}': expected {expected_md5}, got {actual_md5}."
                )

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=dest_path.parent,
                prefix=f".import_{model_id}_",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
            shutil.copyfile(source, tmp_path)
            os.replace(tmp_path, dest_path)
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

        try:
            pkg_version = importlib.metadata.version(backend)
        except importlib.metadata.PackageNotFoundError:
            pkg_version = "local"

        self.record_model_artifact(
            model_id=model_id,
            backend=backend,
            package_version=pkg_version,
            source_url=source_url,
            revision=revision,
            file_path=dest_path,
            license_name=license_name,
            cpu_supported=True,
        )
        return dest_path
