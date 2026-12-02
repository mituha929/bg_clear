"""Verify user acceptance fixtures against Spec v1.1 Section 3 exact sizes & SHA-256."""

from __future__ import annotations

import hashlib
from pathlib import Path

EXPECTED_USER_FIXTURES: dict[str, tuple[int, str]] = {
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

    print("=== User Acceptance Fixtures Check (Spec v1.1 Section 3) ===")
    all_pass = True
    for name, (exp_size, exp_sha) in EXPECTED_USER_FIXTURES.items():
        p = user_dir / name
        if not p.exists():
            print(f"[BLOCKED] {name}: MISSING at {p} (expected {exp_size} bytes, sha256={exp_sha})")
            all_pass = False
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
            all_pass = False

    print("\n=== Temporary Chat Preview Material (Non-Original, Not Counted Toward Gate) ===")
    if chat_dir.exists():
        for p in sorted(chat_dir.iterdir()):
            if p.is_file() and p.name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                print(f"[TEMP_DEV] {p.name}: {p.stat().st_size} bytes, sha256={sha256_file(p)}")

    print(f"\nOverall Original Fixture Gate Status: {'PASS' if all_pass else 'BLOCKED'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
