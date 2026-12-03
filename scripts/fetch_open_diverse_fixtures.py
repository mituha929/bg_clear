"""Curate openly licensed (CC0) diverse real test images from Wikimedia Commons.

Strictly for local testing only — never used for AI training and never committed to Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "tests" / "fixtures" / "open_diverse"
UA = {"User-Agent": "bgtool-test-fixture-curator/0.1 (https://commons.wikimedia.org/; local-testing-only)"}

DEFAULT_QUERIES = {
    "person_complex": "portrait outdoor person incategory:CC-Zero",
    "fur_cat": "cat filetype:bitmap incategory:CC-Zero",
    "product_cup": "coffee cup ceramic incategory:CC-Zero",
    "multi_separated": "apple orange banana filetype:bitmap incategory:CC-Zero",
    "objects_table": "bottles OR cups table filetype:bitmap incategory:CC-Zero",
    "transparent_png": "filetype:bitmap png icon OR object incategory:CC-Zero",
}

CURATED_COMMONS_FILES = [
    {
        "sample_id": "OPEN-PERSON-01",
        "commons_title": "File:Outdoor portrait (Unsplash).jpg",
        "local_name": "open_person_complex.jpg",
        "category": "general_person_complex_bg",
        "use_thumb_1280": True,
    },
    {
        "sample_id": "OPEN-ANIMAL-01",
        "commons_title": "File:A mother cat of Meitei domestic cat breed (Meitei house cat variety) suckling her only little newborn baby kitten 06.jpg",
        "local_name": "open_cat_fur.jpg",
        "category": "fur_and_fine_edges",
        "use_thumb_1280": True,
    },
    {
        "sample_id": "OPEN-PRODUCT-01",
        "commons_title": "File:Coffee Cup on Modern Table.jpg",
        "local_name": "open_product_coffee_cup.jpg",
        "category": "product_complex_table",
        "use_thumb_1280": True,
    },
    {
        "sample_id": "OPEN-MULTI-01",
        "commons_title": "File:Fruits jam variants.jpg",
        "local_name": "open_multi_separated_jars.jpg",
        "category": "multi_separated_objects",
        "use_thumb_1280": True,
    },
    {
        "sample_id": "OPEN-TOUCH-01",
        "commons_title": "File:Chess game Staunton No. 6.jpg",
        "local_name": "open_touching_chess_pieces.jpg",
        "category": "touching_and_occluded_objects",
        "use_thumb_1280": True,
    },
    {
        "sample_id": "OPEN-TRANS-01",
        "commons_title": "File:Icon Pinguin 2 512x512.png",
        "local_name": "open_existing_transparent_penguin.png",
        "category": "existing_transparency",
        "use_thumb_1280": False,
    },
]


def search_commons(query: str, limit: int = 8) -> list[dict]:
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": query,
        "gsrnamespace": 6,
        "gsrlimit": limit,
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": 1280,
    }
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    pages = list((data.get("query") or {}).get("pages", {}).values())
    results = []
    for p in pages:
        ii = (p.get("imageinfo") or [{}])[0]
        meta = ii.get("extmetadata") or {}
        lic = (meta.get("LicenseShortName") or {}).get("value", "")
        results.append(
            {
                "title": p.get("title", ""),
                "mime": ii.get("mime", ""),
                "width": ii.get("width", 0),
                "height": ii.get("height", 0),
                "license": lic,
                "url": ii.get("thumburl") or ii.get("url") or "",
                "orig_url": ii.get("url") or "",
                "description_url": ii.get("descriptionurl") or "",
            }
        )
    return results


def fetch_title_metadata(title: str) -> dict:
    params = {
        "action": "query",
        "format": "json",
        "titles": title,
        "prop": "imageinfo",
        "iiprop": "url|size|mime|extmetadata",
        "iiurlwidth": 1280,
    }
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    pages = list((data.get("query") or {}).get("pages", {}).values())
    if not pages or "imageinfo" not in pages[0]:
        raise RuntimeError(f"Could not resolve Commons file: {title}")
    ii = pages[0]["imageinfo"][0]
    meta = ii.get("extmetadata") or {}
    return {
        "title": pages[0].get("title", title),
        "license": (meta.get("LicenseShortName") or {}).get("value", ""),
        "artist": (meta.get("Artist") or {}).get("value", ""),
        "thumb_url": ii.get("thumburl") or ii.get("url") or "",
        "orig_url": ii.get("url") or "",
        "description_url": ii.get("descriptionurl") or "",
    }


def download_curated() -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for item in CURATED_COMMONS_FILES:
        meta = fetch_title_metadata(item["commons_title"])
        lic = meta["license"].strip()
        if "CC0" not in lic and "Public domain" not in lic:
            raise RuntimeError(f"Unexpected non-CC0/PD license for {item['commons_title']}: {lic!r}")
        dl_url = meta["thumb_url"] if item["use_thumb_1280"] else meta["orig_url"]
        dst = OUT_DIR / item["local_name"]
        if not dst.exists():
            req = urllib.request.Request(dl_url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as resp:
                dst.write_bytes(resp.read())

        raw = dst.read_bytes()
        sha256 = hashlib.sha256(raw).hexdigest()
        with Image.open(dst) as im:
            fmt = im.format
            mode = im.mode
            w, h = im.size
            arr = np.array(im)
            has_transp = bool(arr.ndim == 3 and arr.shape[2] == 4 and np.any(arr[..., 3] < 255))

        records.append(
            {
                "sample_id": item["sample_id"],
                "local_file": item["local_name"],
                "category": item["category"],
                "commons_title": meta["title"],
                "license": lic,
                "description_url": meta["description_url"],
                "download_url": dl_url,
                "format": fmt,
                "mode": mode,
                "width": w,
                "height": h,
                "size_bytes": len(raw),
                "sha256": sha256,
                "has_real_transparency": has_transp,
                "purpose": "local_testing_only_never_training",
            }
        )
        print(f"OK {item['local_name']} | {fmt} {mode} {w}x{h} | lic={lic} | transp={has_transp}")

    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-only", action="store_true")
    args = parser.parse_args()

    if args.search_only:
        for cat, q in DEFAULT_QUERIES.items():
            hits = search_commons(q)
            print(f"=== {cat} ({len(hits)} hits) ===")
            for h in hits[:5]:
                print(
                    f"  {h['title']} | {h['mime']} {h['width']}x{h['height']} "
                    f"| lic={h['license']} | url={h['url']}"
                )
        return 0

    download_curated()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
