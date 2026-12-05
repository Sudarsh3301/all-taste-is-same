"""Match Wikidata book -> film adaptation pairs to Letterboxd films and Amazon Books items.

Film match: normalised title equal and release year within 1 year (Letterboxd film dump).
Book match: normalised core title equal (text before "(" or ":") and an author surname
appears in the Amazon "store" field. All matching editions of a work are kept.
Output: data/anchors/anchors.csv (one row per film-work pair)
Run from the repo root: python scripts/anchors_match.py
"""
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"&", " and ", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"^(the|a|an) ", "", s)


def core(title):
    return norm(re.split(r"[(:\[]", str(title))[0])


def main():
    wd = pd.read_csv(DATA / "anchors" / "wikidata_adaptations.csv")
    wd = wd[~wd["filmLabel"].str.match(r"^Q\d+$", na=True) & ~wd["workLabel"].str.match(r"^Q\d+$", na=True)]
    pairs = wd.groupby(["film", "work"]).agg(
        film_title=("filmLabel", "first"), film_year=("filmYear", "min"), work_title=("workLabel", "first"),
        authors=("authorLabel", lambda a: sorted({x for x in a.dropna() if not re.match(r"^Q\d+$", x)}))).reset_index()

    # Letterboxd films: (norm title, year) -> slug
    lb = defaultdict(list)
    seen = set()
    with open(DATA / "letterboxd_films" / "full_dump.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            slug = d["url"].rstrip("/").rsplit("/", 1)[-1]
            y = d.get("year")
            if slug in seen or not y or not str(y).isdigit():
                continue
            seen.add(slug)
            lb[(norm(d.get("title")), int(y))].append(slug)

    def film_slug(r):
        if pd.isna(r.film_year):
            return None
        for dy in (0, -1, 1):
            hit = lb.get((norm(r.film_title), int(r.film_year) + dy))
            if hit:
                return hit[0] if len(hit) == 1 else None  # ambiguous title-year: skip
        return None

    pairs["film_slug"] = [film_slug(r) for r in pairs.itertuples()]

    books = pd.read_parquet(DATA / "amazon2023" / "meta_stripped" / "Books.parquet",
                            columns=["parent_asin", "title", "store"])
    books["core"] = books["title"].map(core)
    books["store_l"] = books["store"].fillna("").str.lower()
    by_core = books.groupby("core")

    def book_asins(r):
        c = norm(r.work_title)
        if not c or c not in by_core.groups or not r.authors:
            return ""
        cand = books.loc[by_core.groups[c]]
        surnames = [norm(a).split(" ")[-1] for a in r.authors if norm(a)]
        ok = cand[cand["store_l"].map(lambda s: any(n and n in s for n in surnames))]
        return ";".join(ok["parent_asin"])

    pairs["book_asins"] = [book_asins(r) for r in pairs.itertuples()]
    pairs["authors"] = pairs["authors"].map("; ".join)
    m = pairs[pairs["film_slug"].notna() & (pairs["book_asins"] != "")]
    m.to_csv(DATA / "anchors" / "anchors.csv", index=False)
    print(f"wikidata pairs {len(pairs):,}; film matched {pairs['film_slug'].notna().sum():,}; "
          f"book matched {(pairs['book_asins'] != '').sum():,}; both {len(m):,} "
          f"({m['film_slug'].nunique():,} films, {m['work'].nunique():,} works)")
    print(m.sample(min(10, len(m)), random_state=0)[["film_title", "film_year", "work_title", "authors",
                                                       "film_slug", "book_asins"]].to_string())


if __name__ == "__main__":
    main()
