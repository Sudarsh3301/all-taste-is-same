"""Stream Amazon Books metadata and keep description and features for the anchor books only.

Output: data/anchors/book_descriptions.parquet (parent_asin, title, description)
With --all: every 5-core Books item, text cut to 1,500 characters,
  output data/amazon2023/meta_stripped/Books_descriptions.parquet
Run from the repo root: python scripts/books_desc_stream.py [--all]
"""
import sys
import time
import urllib.request
from pathlib import Path

import orjson
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
URL = ("https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/"
       "raw/meta_categories/meta_Books.jsonl")


def main():
    every = "--all" in sys.argv
    if every:
        asins = set(pd.read_csv(DATA / "amazon2023/benchmark/5core/rating_only/Books.csv", usecols=["parent_asin"],
                                engine="pyarrow")["parent_asin"].astype(str))
        out = DATA / "amazon2023" / "meta_stripped" / "Books_descriptions.parquet"
    else:
        a = pd.read_csv(DATA / "anchors" / "anchors.csv")
        asins = {x for s in a["book_asins"] for x in s.split(";")}
        out = DATA / "anchors" / "book_descriptions.parquet"
    rows, t0 = [], time.time()
    with urllib.request.urlopen(URL, timeout=60) as r:
        for i, line in enumerate(r):
            d = orjson.loads(line)
            if d.get("parent_asin") in asins:
                text = " ".join((d.get("description") or []) + (d.get("features") or []))
                rows.append(dict(parent_asin=d["parent_asin"], title=d.get("title"),
                                 description=text[:1500] if every else text))
            if i % 1_000_000 == 0:
                print(f"{i:,} lines, kept {len(rows):,}, {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    print(f"DONE kept {len(df):,} of {len(asins):,}; non-empty description "
          f"{(df['description'].str.len() > 0).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
