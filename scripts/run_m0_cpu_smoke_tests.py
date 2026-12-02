"""Controlled M0 CPU FP32 smoke tests for BiRefNet-matting and SAM 2.1 tiny.

Per Spec v1.1 Section 4.3 & 4.4:
- Configures unified dev cache subdirectories inside <workspace>/models_cache
- Runs each model in an isolated subprocess on CPU (FP32, no CUDA autocast)
- Measures cold load, warm inference, RSS, Private Bytes, available RAM, and mask outputs
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import time
import warnings

import numpy as np
import psutil


ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE_ROOT = ROOT / "models_cache"
BIREFNET_SHA = "eccde0a8cbdce7ac5fecfeb06340fe7b949e85d9"
BIREFNET_DIR = CACHE_ROOT / "huggingface" / "birefnet_matting_audit" / BIREFNET_SHA
SAM2_CKPT = CACHE_ROOT / "sam2" / "sam2.1_hiera_tiny.pt"


def _configure_cache_env() -> dict[str, str]:
    sub = {
        "rembg": CACHE_ROOT / "rembg",
        "huggingface": CACHE_ROOT / "huggingface",
        "torch": CACHE_ROOT / "torch",
        "sam2": CACHE_ROOT / "sam2",
    }
    for p in sub.values():
        p.mkdir(parents=True, exist_ok=True)
    os.environ["U2NET_HOME"] = str(sub["rembg"])
    os.environ["HF_HOME"] = str(sub["huggingface"])
    os.environ["TORCH_HOME"] = str(sub["torch"])
    return {k: str(v) for k, v in sub.items()}


def _mem_snapshot_gib() -> dict[str, float]:
    proc = psutil.Process()
    mi = proc.memory_info()
    vm = psutil.virtual_memory()
    private_bytes = getattr(mi, "private", None)
    if private_bytes is None:
        private_bytes = getattr(mi, "vms", 0)
    return {
        "rss_gib": round(mi.rss / (1024**3), 4),
        "private_gib": round(private_bytes / (1024**3), 4),
        "sys_avail_ram_gib": round(vm.available / (1024**3), 4),
        "sys_total_ram_gib": round(vm.total / (1024**3), 4),
    }


def _make_synthetic_multi_object_rgb(size: int = 512) -> np.ndarray:
    img = np.full((size, size, 3), 250, dtype=np.uint8)
    yy, xx = np.ogrid[:size, :size]
    # Object 1: dark blue circle
    c1 = ((xx - 140) ** 2 + (yy - 160) ** 2) <= 55**2
    img[c1] = (30, 70, 180)
    # Object 2: crimson square
    img[110:220, 290:400] = (190, 35, 50)
    # Object 3: forest green rectangle at bottom
    img[310:440, 160:360] = (35, 140, 65)
    return img


def run_birefnet_matting_cpu() -> dict[str, object]:
    _configure_cache_env()
    import torch
    from safetensors.torch import load_file
    from torchvision import transforms
    from PIL import Image

    if not BIREFNET_DIR.exists():
        raise FileNotFoundError(f"Audited BiRefNet-matting dir missing: {BIREFNET_DIR}")

    # Load audited local package modules without calling transformers trust_remote_code
    pkg_name = "_audited_birefnet_matting"
    pkg_spec = importlib.util.spec_from_file_location(
        pkg_name,
        str(BIREFNET_DIR / "__init__.py") if (BIREFNET_DIR / "__init__.py").exists() else str(BIREFNET_DIR / "BiRefNet_config.py"),
        submodule_search_locations=[str(BIREFNET_DIR)],
    )
    assert pkg_spec is not None
    pkg_mod = importlib.util.module_from_spec(pkg_spec)
    pkg_mod.__path__ = [str(BIREFNET_DIR)]  # type: ignore[attr-defined]
    sys.modules[pkg_name] = pkg_mod

    cfg_spec = importlib.util.spec_from_file_location(f"{pkg_name}.BiRefNet_config", str(BIREFNET_DIR / "BiRefNet_config.py"))
    assert cfg_spec and cfg_spec.loader
    cfg_mod = importlib.util.module_from_spec(cfg_spec)
    sys.modules[f"{pkg_name}.BiRefNet_config"] = cfg_mod
    cfg_spec.loader.exec_module(cfg_mod)

    mdl_spec = importlib.util.spec_from_file_location(f"{pkg_name}.birefnet", str(BIREFNET_DIR / "birefnet.py"))
    assert mdl_spec and mdl_spec.loader
    mdl_mod = importlib.util.module_from_spec(mdl_spec)
    sys.modules[f"{pkg_name}.birefnet"] = mdl_mod
    mdl_spec.loader.exec_module(mdl_mod)

    safetensors_path = BIREFNET_DIR / "model.safetensors"
    if not safetensors_path.exists():
        raise FileNotFoundError(f"Weights missing: {safetensors_path}")

    t0 = time.perf_counter()
    cfg = cfg_mod.BiRefNetConfig(bb_pretrained=False)
    model = mdl_mod.BiRefNet(bb_pretrained=False, config=cfg)
    state_dict = load_file(str(safetensors_path), device="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.to(dtype=torch.float32, device="cpu")
    model.eval()
    cold_load_s = time.perf_counter() - t0

    rgb = _make_synthetic_multi_object_rgb(512)
    pil_img = Image.fromarray(rgb)
    tfm = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    inp = tfm(pil_img).unsqueeze(0).to(dtype=torch.float32, device="cpu")

    with torch.no_grad():
        t1 = time.perf_counter()
        out1 = model(inp)[-1].sigmoid()
        cold_infer_s = time.perf_counter() - t1

        t2 = time.perf_counter()
        out2 = model(inp)[-1].sigmoid()
        warm_infer_s = time.perf_counter() - t2

    mask_np = (out2[0, 0].numpy() * 255.0).clip(0, 255).astype(np.uint8)
    mem = _mem_snapshot_gib()
    return {
        "model": "ZhengPeng7/BiRefNet-matting",
        "revision": BIREFNET_SHA,
        "device": "cpu",
        "dtype": "float32",
        "input_tensor_shape": list(inp.shape),
        "cold_load_s": round(cold_load_s, 3),
        "cold_infer_s": round(cold_infer_s, 3),
        "warm_infer_s": round(warm_infer_s, 3),
        "output_shape": list(mask_np.shape),
        "output_dtype": str(mask_np.dtype),
        "output_min": int(mask_np.min()),
        "output_max": int(mask_np.max()),
        "fg_ratio_gt127": round(float((mask_np > 127).mean()), 4),
        "memory": mem,
    }


def run_sam2_cpu() -> dict[str, object]:
    _configure_cache_env()
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    if not SAM2_CKPT.exists():
        raise FileNotFoundError(f"SAM 2.1 checkpoint missing: {SAM2_CKPT}")

    captured_warnings: list[str] = []
    with warnings.catch_warnings(record=True) as wlog:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        model = build_sam2(
            "configs/sam2.1/sam2.1_hiera_t.yaml",
            str(SAM2_CKPT),
            device="cpu",
            mode="eval",
        )
        model.to(dtype=torch.float32, device="cpu")
        predictor = SAM2ImagePredictor(model)
        auto_gen = SAM2AutomaticMaskGenerator(
            model,
            points_per_side=8,  # smoke-test grid size
            pred_iou_thresh=0.7,
            stability_score_thresh=0.8,
        )
        cold_load_s = time.perf_counter() - t0

        rgb = _make_synthetic_multi_object_rgb(512)

        # Prompted inference: set_image + positive/negative point + box
        t1 = time.perf_counter()
        predictor.set_image(rgb)
        masks_pt, scores_pt, _ = predictor.predict(
            point_coords=np.array([[140, 160], [345, 165]], dtype=np.float32),
            point_labels=np.array([1, 0], dtype=np.int32),
            multimask_output=True,
        )
        masks_box, scores_box, _ = predictor.predict(
            box=np.array([285, 105, 405, 225], dtype=np.float32),
            multimask_output=False,
        )
        prompt_infer_s = time.perf_counter() - t1

        # Warm repeat prompt
        t2 = time.perf_counter()
        masks_pt2, scores_pt2, _ = predictor.predict(
            point_coords=np.array([[260, 375]], dtype=np.float32),
            point_labels=np.array([1], dtype=np.int32),
            multimask_output=False,
        )
        warm_prompt_s = time.perf_counter() - t2

        # Automatic mask generator (8x8 grid for smoke test)
        t3 = time.perf_counter()
        auto_masks = auto_gen.generate(rgb)
        auto_infer_s = time.perf_counter() - t3

        for w in wlog:
            captured_warnings.append(f"{w.category.__name__}: {w.message}")

    mem = _mem_snapshot_gib()
    return {
        "model": "sam2.1_hiera_tiny",
        "config": "configs/sam2.1/sam2.1_hiera_t.yaml",
        "device": "cpu",
        "dtype": "float32",
        "image_shape": list(rgb.shape),
        "cold_load_s": round(cold_load_s, 3),
        "first_set_image_and_prompt_s": round(prompt_infer_s, 3),
        "warm_prompt_only_s": round(warm_prompt_s, 3),
        "auto_mask_gen_8x8_s": round(auto_infer_s, 3),
        "point_masks_shape": list(masks_pt.shape),
        "point_best_score": round(float(np.max(scores_pt)), 4),
        "box_mask_shape": list(masks_box.shape),
        "box_score": round(float(scores_box[0]), 4),
        "auto_mask_count": len(auto_masks),
        "auto_mask_areas": sorted([int(m["area"]) for m in auto_masks], reverse=True)[:10],
        "warnings": captured_warnings,
        "memory": mem,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["birefnet", "sam2", "all"], default="all")
    args = parser.parse_args()

    if args.target == "birefnet":
        print(json.dumps(run_birefnet_matting_cpu(), indent=2, ensure_ascii=False))
        return 0
    if args.target == "sam2":
        print(json.dumps(run_sam2_cpu(), indent=2, ensure_ascii=False))
        return 0

    results = {}
    for tgt in ("birefnet", "sam2"):
        proc = subprocess.run(
            [sys.executable, str(pathlib.Path(__file__).resolve()), "--target", tgt],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            results[tgt] = {"status": "FAIL", "returncode": proc.returncode, "stderr": proc.stderr, "stdout": proc.stdout}
        else:
            results[tgt] = json.loads(proc.stdout)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
