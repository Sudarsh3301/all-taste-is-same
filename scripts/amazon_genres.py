"""Two genre tests on Amazon Reviews 2023 (5-core, rating only, plus stripped metadata).

Test A (within Books): does obscurity transfer across book-genre partitions that share no items?
Test B (Books vs Movies_and_TV): does a user's genre share in Books predict it in Movies?
   This is content overlap (the same genre label on both sides), used as a yardstick
   for the size of the obscurity correlation on the same users.
Same hash split as amazon_axes.py: test users = hash(user_id) % 5 == 0.
Run from the repo root: python scripts/amazon_genres.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from amazon_axes import DATA, SRC, YEAR_MS, category, pair, pct, resid, sp  # noqa: E402

META = DATA / "amazon2023" / "meta_stripped"
FICTION = ["Literature & Fiction", "Mystery, Thriller & Suspense", "Science Fiction & Fantasy", "Romance",
           "Teen & Young Adult"]
NONFICTION = ["Biographies & Memoirs", "History", "Politics & Social Sciences", "Business & Money",
              "Science & Math", "Self-Help", "Religion & Spirituality", "Health, Fitness & Dieting",
              "Cookbooks, Food & Wine", "Travel", "Crafts, Hobbies & Home"]
SPLITS = {
    "fiction vs nonfiction": (FICTION, NONFICTION),
    "mystery-thriller vs scifi-fantasy+romance": (["Mystery, Thriller & Suspense"],
                                                  ["Science Fiction & Fantasy", "Romance"]),
}
# genre -> (pattern on the Books path, pattern on the Movies path)
GENRES = {
    "mystery_thriller": (r"Mystery, Thriller & Suspense", r"Mystery & Thrillers"),
    "scifi_fantasy": (r"Science Fiction & Fantasy", r"Science Fiction|Fantasy"),
    "romance": (r"> Romance", r"Romance"),
    "kids": (r"Children's Books", r"Kids & Family"),
    "nonfiction_doc": (r"Biographies & Memoirs|> History|Politics & Social Sciences|Science & Math", r"Documentary"),
    "comedy": (r"Humor & Entertainment|Humor & Satire", r"Comedy"),
    "horror": (r"Horror", r"Horror"),
    "fitness": (r"Health, Fitness & Dieting", r"Exercise & Fitness"),
}


def load(cat):
    df = pd.read_csv(SRC / f"{cat}.csv", engine="pyarrow")
    df["test"] = (pd.util.hash_pandas_object(df["user_id"], index=False).to_numpy() % 5) == 0
    meta = pd.read_parquet(META / f"{cat}.parquet", columns=["parent_asin", "categories"])
    return df.merge(meta, on="parent_asin", how="left")


def user_side(df, mask):
    """Per test user on one side: controls and obscurity (percentile within the side, fit users only)."""
    d = df[mask]
    fit = d[~d["test"]]
    cnt = fit.groupby("parent_asin").size()
    ref = np.sort(cnt.to_numpy())
    t = d[d["test"]].copy()
    t["pop"] = pct(ref, t["parent_asin"].map(cnt).fillna(0).to_numpy())
    t["ts"] = t["timestamp"] / YEAR_MS
    g = t.groupby("user_id")
    return pd.DataFrame({"count": np.log(g.size()), "mean": g["rating"].mean(), "spread": g["rating"].std(ddof=0),
                         "first": g["ts"].min(), "last": g["ts"].max(), "obscurity": 1 - g["pop"].mean(),
                         "n": g.size()})


def split_half_obscurity(df, mask, seed=0):
    d = df[mask]
    cnt = d[~d["test"]].groupby("parent_asin").size()
    ref = np.sort(cnt.to_numpy())
    t = d[d["test"]].sample(frac=1, random_state=seed)
    t["pop"] = pct(ref, t["parent_asin"].map(cnt).fillna(0).to_numpy())
    t["half"] = t.groupby("user_id").cumcount() % 2
    h = t.groupby(["user_id", "half"])["pop"].mean().unstack()
    r = sp(1 - h[0].to_numpy(), 1 - h[1].to_numpy())
    return 2 * r / (1 + r)


def test_a(books, min_side):
    top = books["categories"].fillna("").str.split(" > ").str[1]
    out = {}
    for name, (ga, gb) in SPLITS.items():
        ma, mb = top.isin(ga), top.isin(gb)
        A, B = user_side(books, ma), user_side(books, mb)
        j = A.join(B, how="inner", lsuffix="_A", rsuffix="_B")
        j = j[(j["n_A"] >= min_side) & (j["n_B"] >= min_side)]
        xa, xb = j["obscurity_A"].to_numpy(), j["obscurity_B"].to_numpy()
        Z = j[["count_A", "mean_A", "spread_A", "first_A", "last_A"]].to_numpy()
        ra, rb = split_half_obscurity(books, ma), split_half_obscurity(books, mb)
        raw = sp(xa, xb)
        out[name] = dict(n_users=len(j), r_raw=raw, rel_A=ra, rel_B=rb,
                         r_corrected=raw / np.sqrt(ra * rb) if ra > 0 and rb > 0 else None,
                         r_partial_dates=sp(resid(xa, Z), resid(xb, Z)))
    return out


def genre_shares(df, which):
    t = df[df["test"]]
    path = t["categories"].fillna("")
    hits = pd.DataFrame({g: path.str.contains(p[which], regex=True) for g, p in GENRES.items()})
    labelled = hits.any(axis=1)
    h = hits[labelled].astype(float)
    h["user_id"] = t.loc[labelled, "user_id"].to_numpy()
    g = h.groupby("user_id")
    shares = g.mean()
    shares["n_lab"] = g.size()
    return shares


def test_b(books, movies, min_items, min_lab):
    sb, sm = genre_shares(books, 0), genre_shares(movies, 1)
    j = sb.join(sm, how="inner", lsuffix="_A", rsuffix="_B")
    j = j[(j["n_lab_A"] >= min_lab) & (j["n_lab_B"] >= min_lab)]
    # controls and obscurity on the same users, from the standard pipeline
    A, _ = category("Books", min_items, 0)
    B, _ = category("Movies_and_TV", min_items, 0)
    users = j.index.intersection(A.index).intersection(B.index)
    j = j.loc[users]
    Z = A.loc[users, ["count", "mean", "spread", "first", "last"]].to_numpy()
    res = {"n_users": len(users)}
    for g in GENRES:
        xa, xb = j[f"{g}_A"].to_numpy(), j[f"{g}_B"].to_numpy()
        res[g] = dict(r_raw=sp(xa, xb), r_partial_dates=sp(resid(xa, Z), resid(xb, Z)),
                      share_A=float(xa.mean()), share_B=float(xb.mean()))
    ob = pair(A.loc[users], B.loc[users])["obscurity"]
    res["obscurity_same_users"] = dict(r_raw=ob["r_raw"], r_partial_dates=ob["r_partial_dates"],
                                       r_partial_unique=ob["r_partial_unique"])
    perm = np.random.default_rng(0).permutation(len(j))
    res["null_shuffled_mean_abs_r"] = float(np.mean([abs(sp(j[f"{g}_A"].to_numpy(), j[f"{g}_B"].to_numpy()[perm]))
                                                     for g in GENRES]))
    return res


def main():
    books = load("Books")
    movies = load("Movies_and_TV")
    a = test_a(books, min_side=5)
    b = test_b(books, movies, min_items=10, min_lab=5)
    (DATA / "results" / "amazon_genres_seed0.json").write_text(json.dumps(dict(test_a=a, test_b=b), indent=2))
    f = lambda v: "n/a" if v is None else f"{v:.3f}"
    print("Test A: obscurity across book genres (>= 5 items per side)\n")
    print("| Split | n | r_raw | rel_A | rel_B | r_corrected | r_partial_dates |\n|---|---|---|---|---|---|---|")
    for k, v in a.items():
        print(f"| {k} | {v['n_users']:,} | " + " | ".join(f(v[c]) for c in
              ("r_raw", "rel_A", "rel_B", "r_corrected", "r_partial_dates")) + " |")
    print(f"\nTest B: genre share, Books vs Movies_and_TV (>= 10 items, >= 5 genre-labelled per side), "
          f"n = {b['n_users']:,}\n")
    print("| Genre | share Books | share Movies | r_raw | r_partial_dates |\n|---|---|---|---|---|")
    for g in GENRES:
        v = b[g]
        print(f"| {g} | {v['share_A']:.3f} | {v['share_B']:.3f} | {v['r_raw']:.3f} | {v['r_partial_dates']:.3f} |")
    o = b["obscurity_same_users"]
    print(f"| obscurity (same users) | | | {o['r_raw']:.3f} | {o['r_partial_dates']:.3f} |")
    print(f"\nnull (shuffled users), mean |r| over genres: {b['null_shuffled_mean_abs_r']:.3f}")


if __name__ == "__main__":
    main()
