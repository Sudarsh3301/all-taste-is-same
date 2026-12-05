"""Stream Amazon Reviews 2023 item metadata without saving the raw file.

Keeps only items that appear in the local 5-core rating file, and only a few fields.
Output: data/amazon2023/meta_stripped/<Category>.parquet
Run from the repo root: python scripts/amazon_meta_stream.py Beauty_and_Personal_Care Clothing_Shoes_and_Jewelry
"""
import sys
import time
import urllib.request
from pathlib import Path

import orjson
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "amazon2023"
URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/meta_{}.jsonl"
DATE_KEYS = ("Date First Available", "Release date", "Publication date")


def keep(d):
    det = d.get("details") or {}
    return dict(
        parent_asin=d.get("parent_asin"), title=d.get("title"), main_category=d.get("main_category"),
        store=d.get("store"), price=d.get("price"),
        categories=" > ".join(d.get("categories") or []),
        department=det.get("Department"),
        date=next((det[k] for k in DATE_KEYS if det.get(k)), None),
        rating_number=d.get("rating_number"), average_rating=d.get("average_rating"))


def stream(cat):
    asins = set(pd.read_csv(DATA / "benchmark/5core/rating_only" / f"{cat}.csv",
                            usecols=["parent_asin"], engine="pyarrow")["parent_asin"].astype(str))
    rows, seen, n_bytes, t0 = [], 0, 0, time.time()
    with urllib.request.urlopen(URL.format(cat), timeout=60) as resp:
        for line in resp:
            seen += 1
            n_bytes += len(line)
            d = orjson.loads(line)
            if d.get("parent_asin") in asins:
                rows.append(keep(d))
            if seen % 500_000 == 0:
                print(f"{cat}: {seen:,} lines, {n_bytes / 1e9:.2f} GB, kept {len(rows):,}, "
                      f"{n_bytes / 1e6 / (time.time() - t0):.0f} MB/s", flush=True)
    df = pd.DataFrame(rows)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    out = DATA / "meta_stripped"
    out.mkdir(exist_ok=True)
    df.to_parquet(out / f"{cat}.parquet", index=False)
    cov = {c: round(float(df[c].notna().mean()), 3) for c in ("title", "store", "price", "department", "date")}
    print(f"DONE {cat}: {seen:,} lines, kept {len(df):,} of {len(asins):,} 5-core items, "
          f"{(time.time() - t0) / 60:.1f} min, field coverage {cov}", flush=True)


if __name__ == "__main__":
    for cat in sys.argv[1:]:
        for attempt in range(3):  # ponytail: restart the whole category on a dropped stream; add byte-range resume if this repeats
            try:
                stream(cat)
                break
            except Exception as e:  # noqa: BLE001
                print(f"{cat}: attempt {attempt + 1} failed: {e!r}", flush=True)
