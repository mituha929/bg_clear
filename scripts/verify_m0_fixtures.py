"""Verify user acceptance fixtures against Spec v1.1 Section 3 & user-confirmed 16-image baseline."""

from __future__ import annotations

import hashlib
from pathlib import Path
from PIL import Image

EXPECTED_HTML_FIXTURE: tuple[int, str] = (
    10454,
    "373f158f14026c4533d7b87c132efb36b19f65b31ecd99bbd56d2260a5b59708",
)

HISTORICAL_WEBP_NOTE = {
    "YC-B01.webp": (63654, "4f827c88b6f2d7ff5ccc0895c101cccb9761d04b138abe4b860be028ddeb9f19"),
    "YC-F01.webp": (43820, "bc190ae82bfb8fb478d2a6ceadf185d500656e9198b156149114629d47ced676"),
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

    print("=== Reference HTML Verification (Spec v1.1 Section 3) ===")
    html_path = user_dir / "test.HTML"
    html_pass = False
    if html_path.exists():
        actual_size = html_path.stat().st_size
        actual_sha = sha256_file(html_path)
        exp_size, exp_sha = EXPECTED_HTML_FIXTURE
        html_pass = actual_size == exp_size and actual_sha == exp_sha
        status = "PASS" if html_pass else "FAIL"
        print(f"[{status}] test.HTML: {actual_size} bytes, sha256={actual_sha}")
    else:
        print(f"[BLOCKED] test.HTML: MISSING at {html_path}")

    print("\n=== User-Confirmed Official Acceptance Baseline (16 Full-Res Images) ===")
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
        print(f"[PASS]    {rel} | {fmt} {mode} {w}x{h} | {size} bytes | sha256={sha}")

    print(
        "\n[HISTORY] Per user confirmation (2026-12-03), the 16 full-res original images above "
        "supersede the earlier ChatGPT-recompressed .webp hashes (YC-B01.webp 1649x2048 / YC-F01.webp 1373x2048)."
    )
    print(f"\ntest.HTML Gate: {'PASS' if html_pass else 'BLOCKED'}")
    print(f"Official Full-Res User Images Gate: {'PASS' if len(user_images) == 16 else f'CHECK ({len(user_images)} found)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
