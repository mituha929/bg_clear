"""Unit tests for M9 delivery scripts, documentation, clean startup, and pip check."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

_REQUIRED_FILES = (
    ROOT / "scripts" / "run_bgtool.bat",
    ROOT / "scripts" / "setup_venv_windows.ps1",
    ROOT / "scripts" / "verify_clean_startup.py",
    ROOT / "README.md",
    ROOT / "docs" / "INSTALL_AND_MODELS_ZH.md",
    ROOT / "docs" / "USER_GUIDE_ZH.md",
    ROOT / "docs" / "THIRD_PARTY_LICENSES.md",
    ROOT / "requirements-lock.txt",
)


def _read_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig")


@pytest.mark.parametrize("target_path", _REQUIRED_FILES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_delivery_files_exist_and_non_empty(target_path: Path) -> None:
    assert target_path.is_file(), f"Missing deliverable: {target_path}"
    assert target_path.stat().st_size > 0, f"Empty deliverable: {target_path}"


def test_scripts_and_docs_contain_required_contracts() -> None:
    bat_text = _read_text_auto(ROOT / "scripts" / "run_bgtool.bat")
    assert ".venv\\Scripts\\python.exe" in bat_text
    assert "BGTOOL_MODELS_DIR" in bat_text
    assert "models_cache" in bat_text
    assert "bgtool.gui.app" in bat_text

    ps1_text = _read_text_auto(ROOT / "scripts" / "setup_venv_windows.ps1")
    assert "SAM2_BUILD_CUDA" in ps1_text
    assert "struct.calcsize('P') * 8" in ps1_text
    assert "verify_clean_startup.py" in ps1_text
    assert "[switch]$CpuOnly" in ps1_text
    assert "[switch]$IncludeOptionalP2" in ps1_text
    assert "[string]$PythonExe" in ps1_text

    readme_text = _read_text_auto(ROOT / "README.md")
    assert "BLOCKED" in readme_text
    assert "docs/INSTALL_AND_MODELS_ZH.md" in readme_text
    assert "docs/USER_GUIDE_ZH.md" in readme_text
    assert "docs/THIRD_PARTY_LICENSES.md" in readme_text

    install_text = _read_text_auto(ROOT / "docs" / "INSTALL_AND_MODELS_ZH.md")
    assert "Python311-32" in install_text
    assert "import_local_weight" in install_text
    assert "opencv-python-headless" in install_text

    user_guide_text = _read_text_auto(ROOT / "docs" / "USER_GUIDE_ZH.md")
    for keyword in (
        "SMART_AUTO",
        "SPECIFIED_OBJECTS",
        "EXPORT_INDIVIDUAL",
        "SEMI_TRANSPARENT_ONLY",
        "compress_level=0",
        "CLOUD_CONSENT_REQUIRED",
    ):
        assert keyword in user_guide_text

    licenses_text = _read_text_auto(ROOT / "docs" / "THIRD_PARTY_LICENSES.md")
    for entry in (
        "birefnet-general",
        "birefnet-general-lite",
        "isnet-anime",
        "u2net",
        "BiRefNet-matting",
        "sam2.1_hiera_tiny",
        "grounding-dino-tiny",
        "Gemini API",
        "PySide6",
        "onnxruntime",
        "rembg",
        "SAM-2",
        "transformers",
        "google-genai",
    ):
        assert entry in licenses_text


def test_verify_clean_startup_isolated_subprocess(tmp_path: Path) -> None:
    models_dir = (tmp_path / "isolated_models").resolve()
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["BGTOOL_MODELS_DIR"] = str(models_dir)

    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_clean_startup.py")],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

    report = json.loads(proc.stdout)
    assert report["ok"] is True
    assert report["is_64bit"] is True
    assert report["is_py311"] is True
    assert report["heavy_ai_imported_at_init"] is False
    assert report["loaded_heavy_packages"] == []
    assert report["window_closed"] is True
    assert report["env_isolated"] is True
    assert Path(report["cache_root"]).resolve() == models_dir
    assert Path(report["env_map"]["U2NET_HOME"]).resolve() == models_dir / "rembg"
    assert Path(report["env_map"]["HF_HOME"]).resolve() == models_dir / "huggingface"
    assert Path(report["env_map"]["TORCH_HOME"]).resolve() == models_dir / "torch"


def test_venv_pip_check_has_no_conflicts() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"pip check failed:\n{proc.stdout}\n{proc.stderr}"
