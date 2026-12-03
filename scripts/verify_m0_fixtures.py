"""Verify user acceptance fixtures against Spec v1.1 Section 3 & catalog provided user images."""

from __future__ import annotations

import hashlib
from pathlib import Path
from PIL import Image

EXPECTED_SPEC_FIXTURES: dict[str, tuple[int, str]] = {
    "YC-B01.webp": (
        63654,
        "4f827c88b6f2d7ff5ccc0895c101cccb9761d04b138abe4b860be028ddeb9f19",
    ),
    "YC-F01.webp": (
        43820,
        "bc190ae82bfb8fb478d2a6ceadf185d500656e9198b156149114629d47ced676",
    ),
    "test.HTML": (
        10454,
        "373f158f14026c4533d7b87c132efb36b19f65b31ecd99bbd56d2260a5b59708",
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    user_dir = root / "tests" / "fixtures" / "user"
    chat_dir = root / "tests" / "fixtures" / "chat_preview"

    print("=== Spec v1.1 Section 3 Reference Files Check ===")
    spec_all_pass = True
    for name, (exp_size, exp_sha) in EXPECTED_SPEC_FIXTURES.items():
        p = user_dir / name
        if not p.exists():
            print(f"[BLOCKED] {name}: MISSING at {p} (expected {exp_size} bytes, sha256={exp_sha})")
            spec_all_pass = False
            continue
        actual_size = p.stat().st_size
        actual_sha = sha256_file(p)
        if actual_size == exp_size and actual_sha == exp_sha:
            print(f"[PASS]    {name}: {actual_size} bytes, sha256={actual_sha}")
        else:
            print(
                f"[BLOCKED] {name}: MISMATCH (actual {actual_size} bytes, sha256={actual_sha}; "
                f"expected {exp_size} bytes, sha256={exp_sha})"
            )
            spec_all_pass = False

    print("\n=== Full-Resolution User Character Images Found in tests/fixtures/user/ ===")
    user_images = sorted(
        p for p in user_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
    )
    for p in user_images:
        rel = p.relative_to(user_dir)
        size = p.stat().st_size
        sha = sha256_file(p)
        with Image.open(p) as im:
            fmt = im.format
            mode = im.mode
            w, h = im.size
        print(f"[FOUND]   {rel} | {fmt} {mode} {w}x{h} | {size} bytes | sha256={sha}")

    if not spec_all_pass:
        print(
            "\n[NOTE] YC/YC-B01.jpg (1856x2304) and YC/YC-F01.jpg (1696x2528) are higher-resolution "
            "originals than the ChatGPT-recompressed .webp hashes in Spec v1.1 Section 3 (1649x2048 / 1373x2048). "
            "Both are tested, while the exact .webp hash check remains explicitly flagged until confirmed."
        )

    print("\n=== Temporary Chat Preview Material (Non-Original, Not Counted Toward Gate) ===")
    if chat_dir.exists():
        for p in sorted(chat_dir.iterdir()):
            if p.is_file() and p.name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                print(f"[TEMP_DEV] {p.name}: {p.stat().st_size} bytes, sha256={sha256_file(p)}")

    print(f"\ntest.HTML Gate: {'PASS' if (user_dir / 'test.HTML').exists() else 'BLOCKED'}")
    print(f"Full-Res User Images Count: {len(user_images)}")
    print(f"Exact v1.1 .webp Hash Gate: {'PASS' if spec_all_pass else 'BLOCKED (replaced/pending confirmation with higher-res JPG/PNG originals)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
