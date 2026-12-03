"""Clean-startup, lazy AI import, and isolated cache routing verifier for bgtool."""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

_HEAVY_AI_PACKAGES = ("torch", "rembg", "sam2", "transformers")


def _find_loaded_heavy_packages() -> list[str]:
    loaded: list[str] = []
    for pkg in _HEAVY_AI_PACKAGES:
        if pkg in sys.modules or any(name.startswith(f"{pkg}.") for name in sys.modules):
            loaded.append(pkg)
    return loaded


def main() -> int:
    """Verify 64-bit Python 3.11, lazy MainWindow init, and ModelCacheManager env routing."""
    pointer_bits = struct.calcsize("P") * 8
    is_64bit = pointer_bits == 64
    is_py311 = sys.version_info[:2] == (3, 11)

    if not is_64bit or not is_py311:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": f"Requires 64-bit Python 3.11, got {sys.version_info[:3]} ({pointer_bits}-bit).",
                    "is_64bit": is_64bit,
                    "is_py311": is_py311,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1

    import bgtool.core  # noqa: F401
    import bgtool.core.contracts  # noqa: F401
    import bgtool.io  # noqa: F401
    import bgtool.services  # noqa: F401
    from PySide6.QtWidgets import QApplication
    from bgtool.gui.main_window import MainWindow

    app = QApplication.instance()
    if app is None:
        app = QApplication([])

    window = MainWindow()
    loaded_heavy = _find_loaded_heavy_packages()
    closed = window.close()
    app.processEvents()

    from bgtool.models.cache_manager import ModelCacheManager

    cache_mgr = ModelCacheManager()
    env_map = cache_mgr.apply_process_env()

    home_dir = Path.home().resolve()
    forbidden_u2net = (home_dir / ".u2net").resolve()
    forbidden_hf = (home_dir / ".cache").resolve()

    cache_root = cache_mgr.cache_root.resolve()
    u2net_path = Path(env_map["U2NET_HOME"]).resolve()
    hf_path = Path(env_map["HF_HOME"]).resolve()
    torch_path = Path(env_map["TORCH_HOME"]).resolve()

    env_isolated = (
        u2net_path == cache_mgr.rembg_dir.resolve()
        and hf_path == cache_mgr.hf_dir.resolve()
        and torch_path == cache_mgr.torch_dir.resolve()
        and u2net_path.is_relative_to(cache_root)
        and hf_path.is_relative_to(cache_root)
        and torch_path.is_relative_to(cache_root)
        and u2net_path != forbidden_u2net
        and not hf_path.is_relative_to(forbidden_hf)
        and not torch_path.is_relative_to(forbidden_hf)
    )

    heavy_ai_imported_at_init = bool(loaded_heavy)
    ok = is_64bit and is_py311 and (not heavy_ai_imported_at_init) and env_isolated

    report = {
        "ok": ok,
        "python_version": ".".join(str(x) for x in sys.version_info[:3]),
        "pointer_bits": pointer_bits,
        "is_64bit": is_64bit,
        "is_py311": is_py311,
        "qt_platform": os.environ.get("QT_QPA_PLATFORM", ""),
        "window_closed": bool(closed),
        "heavy_ai_imported_at_init": heavy_ai_imported_at_init,
        "loaded_heavy_packages": loaded_heavy,
        "cache_root": str(cache_root),
        "env_isolated": env_isolated,
        "env_map": env_map,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
