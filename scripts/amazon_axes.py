"""Cross-category taste axes on Amazon Reviews 2023 (5-core, rating only).

For each category pair, keep test users with >= MIN items in both categories.
Per user and category:
  obscurity  = 1 - mean popularity percentile of the user's items (within the category)
  contrarian = mean of (user rating - item mean rating)
Item statistics come from fit users only. The fit/test split is a hash of user_id,
so a user is in the same split in every category.
Run from the repo root: python scripts/amazon_axes.py [--min 10] [--seed 0]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DATA = Path(__file__).resolve().parent.parent / "data"
SRC = DATA / "amazon2023" / "benchmark" / "5core" / "rating_only"
PAIRS = [("Books", "Movies_and_TV"), ("CDs_and_Vinyl", "Movies_and_TV"),
         ("Books", "Clothing_Shoes_and_Jewelry"), ("Beauty_and_Personal_Care", "Clothing_Shoes_and_Jewelry")]
AXES = ("obscurity", "contrarian")
YEAR_MS = 365.25 * 86400 * 1000


def pct(ref_sorted, v):
    return (np.searchsorted(ref_sorted, v, "left") + np.searchsorted(ref_sorted, v, "right")) / (2 * len(ref_sorted))


def axes(u, pop, dev, n):
    cnt = np.bincount(u, minlength=n)
    k = ~np.isnan(dev)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"obscurity": 1 - np.bincount(u, pop, n) / cnt,
                "contrarian": np.bincount(u[k], dev[k], n) / np.bincount(u[k], minlength=n)}


def category(cat, min_items, seed):
    df = pd.read_csv(SRC / f"{cat}.csv", engine="pyarrow")
    test = (pd.util.hash_pandas_object(df["user_id"], index=False).to_numpy() % 5) == 0
    item, _ = pd.factorize(df["parent_asin"])
    r = df["rating"].to_numpy(np.float64)
    fit = ~test
    cnt = np.bincount(item[fit], minlength=item.max() + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        imean = np.bincount(item[fit], r[fit], len(cnt)) / cnt
    imean[cnt == 0] = np.nan
    pop = pct(np.sort(cnt[cnt > 0]), cnt[item])
    dev = r - imean[item]

    t = df.loc[test, ["user_id", "timestamp"]].reset_index(drop=True)
    pop, dev, r = pop[test], dev[test], r[test]
    u, users = pd.factorize(t["user_id"])
    n = len(users)
    c = np.bincount(u, minlength=n)
    mean = np.bincount(u, r, n) / c
    spread = np.sqrt(np.maximum(np.bincount(u, r * r, n) / c - mean**2, 0))
    ts = t["timestamp"].to_numpy() / YEAR_MS
    first = pd.Series(ts).groupby(u).min().to_numpy()
    last = pd.Series(ts).groupby(u).max().to_numpy()
    out = pd.DataFrame({"count": np.log(c), "mean": mean, "spread": spread, "first": first, "last": last},
                       index=users)
    out = out.assign(**axes(u, pop, dev, n))
    meta = DATA / "amazon2023" / "meta_stripped" / f"{cat}.parquet"
    if cat == "Clothing_Shoes_and_Jewelry" and meta.exists():
        # gender proxy: share of the user's gendered items that are women's/girls'
        dep = pd.read_parquet(meta, columns=["parent_asin", "department"])
        dep = dep.set_index("parent_asin")["department"].str.lower()
        gmap = {"womens": 1.0, "women": 1.0, "girls": 1.0, "baby-girls": 1.0,
                "mens": 0.0, "men": 0.0, "boys": 0.0, "baby-boys": 0.0}
        g = df.loc[test, "parent_asin"].map(dep).map(gmap).to_numpy(float)
        k = ~np.isnan(g)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["women_share"] = np.bincount(u[k], g[k], n) / np.bincount(u[k], minlength=n)
    # split-half: shuffle rows, alternate within each user
    rng = np.random.default_rng(seed)
    o = np.lexsort((rng.random(len(u)), u))
    start = np.r_[0, np.cumsum(c)[:-1]]
    half = np.empty(len(u), int)
    half[o] = (np.arange(len(u)) - start[u[o]]) % 2
    for h in (0, 1):
        m = half == h
        for a, v in axes(u[m], pop[m], dev[m], n).items():
            out[f"{a}_h{h}"] = v
    stats = dict(rows_test=int(len(r)), share_5star=float((r == 5).mean()),
                 users_test=int(n), users_test_min=int((c >= min_items).sum()),
                 share_zero_spread_min=float((spread[c >= min_items] == 0).mean()))
    return out[c >= min_items], stats


def sp(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[m], b[m])[0])


def resid(y, Z):
    Z = np.column_stack([np.ones(len(Z)), Z])
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


def pair(A, B):
    j = A.join(B, how="inner", lsuffix="_A", rsuffix="_B")
    res = {"n_users": len(j)}
    for a in AXES:
        other = [x for x in AXES if x != a][0]
        xa, xb = j[f"{a}_A"].to_numpy(), j[f"{a}_B"].to_numpy()
        rel = {}
        for s in "AB":
            rh = sp(j[f"{a}_h0_{s}"].to_numpy(), j[f"{a}_h1_{s}"].to_numpy())
            rel[s] = 2 * rh / (1 + rh)
        raw = sp(xa, xb)
        cov = j[["count_A", "mean_A", "spread_A"]].to_numpy()
        dates = j[["count_A", "mean_A", "spread_A", "first_A", "last_A"]].to_numpy()
        m = np.isfinite(xa) & np.isfinite(xb) & np.isfinite(j[f"{other}_A"]) & np.isfinite(j[f"{other}_B"])
        oa, ob = j[f"{other}_A"].to_numpy(), j[f"{other}_B"].to_numpy()
        res[a] = dict(
            r_raw=raw, rel_A=rel["A"], rel_B=rel["B"],
            r_corrected=raw / np.sqrt(rel["A"] * rel["B"]) if rel["A"] > 0 and rel["B"] > 0 else None,
            r_partial=sp(resid(xa[m], cov[m]), resid(xb[m], cov[m])),
            r_partial_dates=sp(resid(xa[m], dates[m]), resid(xb[m], dates[m])),
            r_partial_unique=sp(resid(xa[m], np.column_stack([dates[m], oa[m]])),
                                resid(xb[m], np.column_stack([dates[m], ob[m]]))))
        gcol = next((c for c in ("women_share_A", "women_share_B", "women_share") if c in j), None)
        if gcol:
            g = j[gcol].to_numpy()
            mg = m & np.isfinite(g)
            Z = np.column_stack([dates[mg], oa[mg], g[mg]])
            Zb = np.column_stack([dates[mg], ob[mg], g[mg]])
            res[a]["r_partial_unique_gender"] = sp(resid(xa[mg], Z), resid(xb[mg], Zb))
            res[a]["n_gender"] = int(mg.sum())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    cats, stats = {}, {}
    for c in sorted({x for p in PAIRS for x in p}):
        cats[c], stats[c] = category(c, a.min, a.seed)
        print(c, stats[c], flush=True)
    res = {f"{x} vs {y}": pair(cats[x], cats[y]) for x, y in PAIRS}
    # null: pair each A user with a random other user's B; r should be about 0
    x, y = PAIRS[0]
    j = cats[x].join(cats[y], how="inner", lsuffix="_A", rsuffix="_B")
    perm = np.random.default_rng(a.seed).permutation(len(j))
    null = {ax: sp(j[f"{ax}_A"].to_numpy(), j[f"{ax}_B"].to_numpy()[perm]) for ax in AXES}
    out = dict(min_items=a.min, seed=a.seed, category_stats=stats, pairs=res,
               null_shuffled_first_pair=null, runtime_seconds=round(time.time() - t0, 1))
    print(f"\nmin {a.min} items per side; null (shuffled, {x} vs {y}): {null}\n")
    print("| Pair | n | Axis | r_raw | rel_A | rel_B | r_corrected | r_partial | r_partial_dates | r_partial_unique | r_unique_gender |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    f = lambda v: "n/a" if v is None else f"{v:.3f}"
    for p, v in res.items():
        for ax in AXES:
            d = v[ax]
            print(f"| {p} | {v['n_users']:,} | {ax} | " + " | ".join(f(d.get(k)) for k in
                  ("r_raw", "rel_A", "rel_B", "r_corrected", "r_partial", "r_partial_dates", "r_partial_unique",
                   "r_partial_unique_gender")) + " |")
    (DATA / "results").mkdir(exist_ok=True)
    (DATA / "results" / f"amazon_axes_min{a.min}_seed{a.seed}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
