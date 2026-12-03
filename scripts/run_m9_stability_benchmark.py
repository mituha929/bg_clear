"""M9 Stability & Performance Benchmark (Spec v1.1 Section 14.4).

Runs:
1. Benchmark 1: 3 consecutive rounds of model switching across SMART_AUTO, ANIME,
   HIGH_QUALITY (BiRefNet-Matting isolated worker), and SPECIFIED_OBJECTS (SAM 2.1
   isolated worker) + unload_all().
2. Benchmark 2: 22-image sequential real batch (16 user originals + 6 CC0 open_diverse)
   via BatchService under offline CPU FAST mode with EdgeDecontaminationMode.OFF.

Records hardware/OS/package versions, per-step RSS, worker RSS, Private Bytes,
system available RAM, elapsed seconds, and PNG output sizes to
`debug_outputs/m9_benchmark/m9_stability_metrics.json`.
"""

from __future__ import annotations

import gc
import importlib.metadata
import json
import os
import platform
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any

import psutil

from bgtool.core import (
    LabBackgroundAnalyzer,
    LocalEdgeMattingRefiner,
    SmartHybridSegmenter,
)
from bgtool.core.contracts import (
    DevicePreference,
    EdgeDecontaminationMode,
    JobRequest,
    RemovalMode,
)
from bgtool.io import PillowImageLoader, PngExporter
from bgtool.models import (
    BiRefNetMattingAdapter,
    ModelCacheManager,
    ModelRegistry,
    RembgModelAdapter,
    Sam2ModelAdapter,
)
from bgtool.services import BatchConfig, BatchService


ROOT = Path(__file__).resolve().parents[1]
USER_DIR = ROOT / "tests" / "fixtures" / "user"
OPEN_DIR = ROOT / "tests" / "fixtures" / "open_diverse"
CACHE_DIR = ROOT / "models_cache"
OUT_DIR = ROOT / "debug_outputs" / "m9_benchmark"


def _mem_snapshot() -> dict[str, float]:
    mi = psutil.Process(os.getpid()).memory_info()
    vm = psutil.virtual_memory()
    priv = getattr(mi, "private", mi.rss)
    return {
        "main_rss_mb": round(mi.rss / (1024.0 * 1024.0), 2),
        "main_private_mb": round(priv / (1024.0 * 1024.0), 2),
        "sys_avail_ram_gb": round(vm.available / (1024.0**3), 3),
    }


def _collect_env_info() -> dict[str, Any]:
    pkgs = (
        "PySide6",
        "Pillow",
        "opencv-python-headless",
        "numpy",
        "scipy",
        "psutil",
        "onnxruntime",
        "rembg",
        "torch",
        "torchvision",
        "SAM-2",
        "transformers",
        "safetensors",
        "google-genai",
        "pytest",
    )
    versions: dict[str, str] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"

    vm = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "total_ram_gb": round(vm.total / (1024.0**3), 2),
        "python_version": platform.python_version(),
        "python_bits": struct.calcsize("P") * 8,
        "packages": versions,
    }


def _collect_22_real_images() -> list[Path]:
    user_imgs = sorted(
        [
            p
            for p in USER_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        ],
        key=lambda p: p.as_posix(),
    )
    open_imgs = sorted(
        [
            p
            for p in OPEN_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        ],
        key=lambda p: p.as_posix(),
    )
    return user_imgs + open_imgs


def main() -> int:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cache = ModelCacheManager(CACHE_DIR)
    reg = ModelRegistry()
    for mid in ("birefnet-general-lite", "isnet-anime", "birefnet-general"):
        reg.register_adapter(
            RembgModelAdapter(mid, cache, offline_only=True, allow_auto_download=False)
        )
    matting_adapter = BiRefNetMattingAdapter(
        cache, offline_only=True, isolated_worker=True
    )
    sam2_adapter = Sam2ModelAdapter(cache, offline_only=True, isolated_worker=True)
    reg.register_adapter(matting_adapter)
    reg.register_adapter(sam2_adapter)

    analyzer = LabBackgroundAnalyzer()
    refiner = LocalEdgeMattingRefiner(reg, device=DevicePreference.CPU, edge_band_radius=16)
    hybrid = SmartHybridSegmenter(reg, analyzer=analyzer, matting_refiner=refiner)
    loader = PillowImageLoader()
    exporter = PngExporter()

    report: dict[str, Any] = {
        "environment": _collect_env_info(),
        "baseline_mem": _mem_snapshot(),
        "model_switching_3_rounds": [],
        "batch_22_images": {},
    }

    switch_jobs = [
        ("smart_auto", USER_DIR / "YC" / "YC-B01.jpg", RemovalMode.SMART_AUTO, {}),
        ("anime", USER_DIR / "YC" / "YC-F01.jpg", RemovalMode.ANIME, {}),
        (
            "high_quality",
            OPEN_DIR / "open_person_complex.jpg",
            RemovalMode.HIGH_QUALITY,
            {},
        ),
        (
            "specified_objects",
            OPEN_DIR / "open_multi_separated_jars.jpg",
            RemovalMode.SPECIFIED_OBJECTS,
            {"points_per_side": 10, "max_candidates": 16},
        ),
    ]

    try:
        # Benchmark 1: 3 consecutive rounds of model switching + unload_all
        max_combined_rss_gb = 0.0
        for round_idx in range(1, 4):
            round_steps: list[dict[str, Any]] = []
            for label, img_path, mode, params in switch_jobs:
                doc = loader.load(img_path)
                analysis = analyzer.analyze(doc)
                req = JobRequest(
                    job_id=f"m9-r{round_idx}-{label}",
                    document_id=doc.document_id,
                    document_version=doc.version,
                    mode=mode,
                    device_preference=DevicePreference.CPU,
                    parameters=dict(params),
                )
                t0 = time.perf_counter()
                res = hybrid.segment(doc, analysis, req)
                elapsed = round(time.perf_counter() - t0, 3)

                mem = _mem_snapshot()
                worker_rss_mb = 0.0
                worker_priv_mb = 0.0
                if mode == RemovalMode.HIGH_QUALITY and matting_adapter.last_worker_stats:
                    worker_rss_mb = float(
                        matting_adapter.last_worker_stats.get("worker_rss_mb", 0.0)
                    )
                    worker_priv_mb = float(
                        matting_adapter.last_worker_stats.get("worker_private_mb", 0.0)
                    )
                elif mode == RemovalMode.SPECIFIED_OBJECTS and sam2_adapter.last_worker_stats:
                    worker_rss_mb = float(
                        sam2_adapter.last_worker_stats.get("worker_rss_mb", 0.0)
                    )
                    worker_priv_mb = float(
                        sam2_adapter.last_worker_stats.get("worker_private_mb", 0.0)
                    )

                combined_rss_gb = round(
                    (mem["main_rss_mb"] + worker_rss_mb) / 1024.0, 3
                )
                max_combined_rss_gb = max(max_combined_rss_gb, combined_rss_gb)

                round_steps.append(
                    {
                        "step": label,
                        "image": img_path.name,
                        "dimensions": [doc.width, doc.height],
                        "models_used": list(res.models_used),
                        "elapsed_s": elapsed,
                        "main_rss_mb": mem["main_rss_mb"],
                        "main_private_mb": mem["main_private_mb"],
                        "worker_rss_mb": worker_rss_mb,
                        "worker_private_mb": worker_priv_mb,
                        "combined_rss_gb": combined_rss_gb,
                        "sys_avail_ram_gb": mem["sys_avail_ram_gb"],
                    }
                )
                del doc, analysis, res
                gc.collect()

            reg.unload_all()
            gc.collect()
            end_mem = _mem_snapshot()
            report["model_switching_3_rounds"].append(
                {
                    "round": round_idx,
                    "steps": round_steps,
                    "after_unload_mem": end_mem,
                }
            )

        report["model_switching_peak_combined_rss_gb"] = max_combined_rss_gb

        # Benchmark 2: 22-image sequential batch (16 user originals + 6 open_diverse)
        all_22 = _collect_22_real_images()
        batch_out_dir = OUT_DIR / "batch_22_out"
        batch_svc = BatchService(
            loader=loader,
            analyzer=analyzer,
            segmenter=hybrid,
            exporter=exporter,
            model_registry=reg,
            unload_models_between_items=False,
        )
        batch_cfg = BatchConfig(
            output_dir=batch_out_dir,
            mode=RemovalMode.FAST,
            device_preference=DevicePreference.CPU,
            edge_decontamination=EdgeDecontaminationMode.OFF,
            write_manifest=True,
        )
        t_b0 = time.perf_counter()
        summary = batch_svc.run_batch(all_22, batch_cfg)
        batch_total_s = round(time.perf_counter() - t_b0, 3)

        reg.unload_all()
        gc.collect()
        after_batch_mem = _mem_snapshot()

        item_rows = []
        for it in summary.items:
            out_bytes = sum(p.stat().st_size for p in it.output_paths if p.is_file())
            item_rows.append(
                {
                    "item_id": it.item_id,
                    "source": it.source_path.name,
                    "dimensions": [it.width, it.height],
                    "status": it.status.value,
                    "models_used": list(it.models_used),
                    "elapsed_s": round(it.elapsed_seconds, 3),
                    "output_bytes": out_bytes,
                }
            )

        report["batch_22_images"] = {
            "total": summary.total,
            "succeeded": summary.succeeded,
            "needs_review": summary.needs_review,
            "failed": summary.failed,
            "cancelled": summary.cancelled,
            "total_elapsed_s": batch_total_s,
            "peak_rss_mb": round(summary.peak_rss_mb, 2),
            "peak_rss_gb": round(summary.peak_rss_mb / 1024.0, 3),
            "peak_private_mb": round(summary.peak_private_mb, 2),
            "after_batch_unload_mem": after_batch_mem,
            "summary_path": str(summary.summary_path) if summary.summary_path else None,
            "items": item_rows,
        }
    finally:
        reg.unload_all()
        gc.collect()

    out_json = OUT_DIR / "m9_stability_metrics.json"
    out_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
