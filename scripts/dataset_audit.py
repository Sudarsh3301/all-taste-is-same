"""Audit candidate datasets for the disposition-transfer test.

Criterion: the same users choose in two partitions that share no items,
with enough history on each side. Prints one markdown table.
Run from anywhere: python scripts/dataset_audit.py
"""
import json
import re
from itertools import combinations
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
FILM_MIN = 20   # ratings per side for a usable film user
AMZ_MIN = 5     # 5-core files already guarantee 5 per category


def film_rows(name, df):
    """df columns: user, genres (tuple of str), year (float)."""
    has = lambda g: df["genres"].map(lambda gs: g in gs)
    anim, doc, horror, romance = has("Animation"), has("Documentary"), has("Horror"), has("Romance")
    parts = {
        "animation vs live-action fiction": (anim, ~anim & ~doc),
        "documentary vs fiction": (doc, ~doc & ~anim),
        "pre-1970 vs 2000+": (df["year"] < 1970, df["year"] >= 2000),
        "horror vs romance (films in both dropped)": (horror & ~romance, romance & ~horror),
    }
    rows = []
    for label, (a, b) in parts.items():
        ca, cb = df[a].groupby("user").size(), df[b].groupby("user").size()
        users = ca[ca >= FILM_MIN].index.intersection(cb[cb >= FILM_MIN].index)
        rows.append([name, label, int(a.sum()), int(b.sum()), len(users)])
    return rows


def letterboxd():
    meta = {}
    with open(DATA / "letterboxd_films/full_dump.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            slug = d["url"].rstrip("/").rsplit("/", 1)[-1]
            year = int(d["year"]) if str(d.get("year", "")).isdigit() else None
            g = d.get("genres") or ""
            genres = tuple(g) if isinstance(g, list) else tuple(re.findall(r"'([^']+)'", g))
            meta[slug] = (genres, year)
    r = pd.read_parquet(DATA / "letterboxd_10m/train.parquet", columns=["user", "title"])
    found = r["title"].map(meta)
    print(f"letterboxd: {len(r):,} ratings, {r['user'].nunique():,} users; "
          f"{found.notna().mean():.1%} of ratings join to film metadata")
    r = r[found.notna()].assign(genres=found.dropna().str[0], year=found.dropna().str[1].astype(float))
    return film_rows("Letterboxd 10M", r)


def movielens():
    root = next((DATA / "movielens").glob("ml-32m"))
    m = pd.read_csv(root / "movies.csv")
    m["genres"] = m["genres"].str.split("|").map(tuple)
    m["year"] = m["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    r = pd.read_csv(root / "ratings.csv", usecols=["userId", "movieId"], dtype="int32")
    r = r.merge(m[["movieId", "genres", "year"]], on="movieId").rename(columns={"userId": "user"})
    print(f"movielens: {len(r):,} ratings, {r['user'].nunique():,} users")
    return film_rows("MovieLens 32M", r)


def amazon():
    files = sorted((DATA / "amazon2023").rglob("rating_only/*.csv"))
    users = {}
    for f in files:
        counts = pd.Series(dtype="int64")
        for chunk in pd.read_csv(f, usecols=["user_id"], chunksize=5_000_000):
            counts = counts.add(chunk["user_id"].value_counts(), fill_value=0)
        users[f.stem] = set(counts[counts >= AMZ_MIN].index)
        print(f"amazon {f.stem}: {len(users[f.stem]):,} users")
    return [["Amazon 2023 (5-core)", f"{a} vs {b}", len(users[a]), len(users[b]),
             len(users[a] & users[b])] for a, b in combinations(sorted(users), 2)]


if __name__ == "__main__":
    rows = []
    for source in (letterboxd, movielens, amazon):
        try:
            rows += source()
        except (FileNotFoundError, StopIteration) as e:
            print(f"skipped {source.__name__}: {e}")
    print("\n| Dataset | Partition pair | Side A size | Side B size | Usable shared users |")
    print("|---|---|---|---|---|")
    for row in rows:
        print("| " + " | ".join(f"{v:,}" if isinstance(v, int) else str(v) for v in row) + " |")
