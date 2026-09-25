"""Download product images into the cache that `stage5_embed` reads.

stage5_embed never downloads anything itself. It expects one file per product
at <image_cache.dir>/<row_idx>.jpg, where row_idx is the product's row in the
cleaned catalog written by stage4_clean. This script fills that cache from the
`image_url` column.

    python download_images.py --config config.yaml --limit 100000
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
import yaml
from tqdm import tqdm


def main() -> None:
    parser = argparse.ArgumentParser(prog="download_images.py")
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=None, help="only the first N products of the cleaned catalog")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    s5 = cfg.get("stage5", {}) or {}
    clean_path = Path(s5.get("input_clean_path", "data/processed/products_base_clean.parquet"))
    cache_cfg = s5.get("image_cache", {}) or {}
    cache_dir = Path(cache_cfg.get("dir", "data/raw/image_cache"))
    pattern = str(cache_cfg.get("pattern", "{row_idx}.jpg"))

    if not clean_path.exists():
        raise SystemExit(f"Missing {clean_path}. Run stage4_clean first.")

    urls = pd.read_parquet(clean_path, columns=["image_url"])["image_url"]
    if args.limit is not None:
        urls = urls.head(args.limit)
    cache_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()

    def fetch(item) -> str:
        row_idx, url = item
        path = cache_dir / pattern.format(row_idx=row_idx)
        if path.exists() and path.stat().st_size > 0:
            return "cached"
        if not isinstance(url, str) or not url.strip():
            return "no_url"
        try:
            r = session.get(url, timeout=args.timeout)
            r.raise_for_status()
            path.write_bytes(r.content)
            return "downloaded"
        except Exception:
            return "failed"

    counts = {"downloaded": 0, "cached": 0, "no_url": 0, "failed": 0}
    items = list(enumerate(urls.tolist()))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for status in tqdm(pool.map(fetch, items), total=len(items), desc="Downloading images"):
            counts[status] += 1

    print(f"✅ Image cache: {cache_dir}")
    for k, v in counts.items():
        print(f" - {k}: {v}")


if __name__ == "__main__":
    main()
