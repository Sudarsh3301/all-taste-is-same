"""User taste transfer, books -> films, through the 3 routes. 1-of-40 user retrieval.

Users: Amazon users with >= MIN liked (rating >= 4) Books items and >= MIN liked Movies_and_TV
items that map to Letterboxd films. Amazon movie titles are matched to Letterboxd by cleaned
title; ambiguous titles are kept only if the top film has >= 3x the ratings of the next.
Given a user's books, pick their film profile out of 40 users' film profiles.

semantic     mean book text (title + genre path) vs mean film synopsis embedding; no fitting
plato_orth   rotation fit on adaptation anchors only (no users): book taste -> film taste
hybrid       book taste -> text -> film taste, maps fit on non-anchor items (no users, no anchors)
supervised   ridge book taste -> film taste fit on other users (EMCDR-style ceiling)
Controls: shuffled (user pairs permuted), popularity (mean log popularity only).
Distractors: matched on the decile of the number of mapped films, or random.
Run from the repo root: python scripts/user_transfer.py
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import orthogonal_procrustes
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchors_match import norm  # noqa: E402
from three_routes import load_anchors, prep, ranks, unit  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
SRC = DATA / "amazon2023" / "benchmark" / "5core" / "rating_only"
MIN, N_CAND, SEEDS = 5, 40, (0, 1, 2)


def clean(t):
    t = re.sub(r"[\[(].*?[\])]", " ", str(t))
    t = re.sub(r"\b(dvd|blu ?ray|vhs|4k|uhd|widescreen|special edition|collector s edition)\b", " ", t, flags=re.I)
    return norm(t)


def movie_map(films):
    """Amazon Movies_and_TV parent_asin -> film-space index."""
    slug_title = {}
    with open(DATA / "letterboxd_films" / "full_dump.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            slug = d["url"].rstrip("/").rsplit("/", 1)[-1]
            slug_title.setdefault(slug, d.get("title") or "")
    by_title = defaultdict(list)
    for i, s in enumerate(films["ids"]):
        by_title[norm(slug_title.get(s, ""))].append(i)
    pick = {}
    for t, idx in by_title.items():
        idx = sorted(idx, key=lambda i: -films["pop"][i])
        if len(idx) == 1 or films["pop"][idx[0]] >= 3 * films["pop"][idx[1]]:
            pick[t] = idx[0]
    meta = pd.read_parquet(DATA / "amazon2023" / "meta_stripped" / "Movies_and_TV.parquet",
                           columns=["parent_asin", "title"]).dropna()
    m = {a: pick[c] for a, c in zip(meta["parent_asin"], meta["title"].map(clean)) if c in pick}
    print(f"Amazon movies with a title: {len(meta):,}; mapped to Letterboxd films: {len(m):,} "
          f"({len(set(m.values())):,} distinct films)", flush=True)
    return m


def user_matrix(path, item_index, n_items):
    r = pd.read_csv(path, engine="pyarrow")
    r = r[r["rating"] >= 4]
    idx = r["parent_asin"].map(item_index)
    r = r[idx.notna()]
    u, users = pd.factorize(r["user_id"])
    M = sparse.csr_matrix((np.ones(len(u)), (u, idx[idx.notna()].astype(int).to_numpy())),
                          shape=(len(users), n_items))
    M.data[:] = 1.0
    return users, M


def main():
    films = dict(np.load(DATA / "spaces" / "films.npz", allow_pickle=True))
    books = dict(np.load(DATA / "spaces" / "books.npz", allow_pickle=True))
    Fv, Bv = prep(films["vec"]), prep(books["vec"])

    # rotation from anchors only; hybrid maps from non-anchor items only
    rows = load_anchors(films, books, need_text=False)
    w = [books["pop"][r["b"]] for r in rows]
    Ba = unit(np.stack([(Bv[r["b"]] * ww[:, None]).sum(0) for r, ww in zip(rows, w)]))
    Fa = Fv[np.array([r["f"] for r in rows])]
    R, _ = orthogonal_procrustes(Ba, Fa)
    anchor_b = {x for r in rows for x in r["b"]}
    mb = np.array([i not in anchor_b for i in range(len(Bv))])
    mf = films["has_text"].astype(bool).copy()
    mf[[r["f"] for r in rows]] = False
    b2t = Ridge(alpha=1.0).fit(Bv[mb], books["text"][mb])
    t2f = Ridge(alpha=1.0).fit(films["text"][mf], Fv[mf])

    bmap = {a: i for i, a in enumerate(books["ids"])}
    mmap = movie_map(films)
    ub, MB = user_matrix(SRC / "Books.csv", bmap, len(Bv))
    uf, MF = user_matrix(SRC / "Movies_and_TV.csv", mmap, len(Fv))
    nb = np.asarray(MB.sum(1)).ravel()
    nf = np.asarray(MF.sum(1)).ravel()
    common = pd.Index(ub[nb >= MIN]).intersection(pd.Index(uf[nf >= MIN]))
    ib, jf = pd.Index(ub).get_indexer(common), pd.Index(uf).get_indexer(common)
    MB, MF, nf = MB[ib], MF[jf], nf[jf]
    n = len(common)
    print(f"users with >= {MIN} liked books and >= {MIN} liked mapped films: {n:,}", flush=True)

    mean = lambda M, V: unit(np.asarray(M @ V) / np.asarray(M.sum(1)))
    b_taste, f_taste = mean(MB, Bv), mean(MF, Fv)
    b_text = mean(MB, books["text"])
    f_text = mean(MF, unit(films["text"]))
    b_pop = np.asarray(MB @ np.log(books["pop"])[:, None]).ravel() / np.asarray(MB.sum(1)).ravel()
    f_pop = np.asarray(MF @ np.log(films["pop"])[:, None]).ravel() / nf

    hyb = unit(t2f.predict(unit(b2t.predict(b_taste))))
    pla = unit(b_taste @ R)
    dec = np.argsort(np.argsort(nf)) * 10 // n

    names = ("semantic", "plato_orth", "hybrid", "supervised", "semantic+plato", "semantic+supervised",
             "shuffled", "popularity")
    res = {k: [] for k in names}
    res_r = {k: [] for k in names}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        fold = rng.permutation(n) % 5
        for k in range(5):
            tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            sup = unit(Ridge(alpha=1.0).fit(b_taste[tr], f_taste[tr]).predict(b_taste[te]))
            pfit = np.polyfit(b_pop[tr], f_pop[tr], 1)
            perm = rng.permutation(len(te))
            z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)
            ft = f_taste[te]
            scores = {
                "semantic": b_text[te] @ f_text[te].T,
                "plato_orth": pla[te] @ ft.T,
                "hybrid": hyb[te] @ ft.T,
                "supervised": sup @ ft.T,
                "semantic+plato": z(b_text[te] @ f_text[te].T) + z(pla[te] @ ft.T),
                "semantic+supervised": z(b_text[te] @ f_text[te].T) + z(sup @ ft.T),
                "shuffled": (pla[te] @ ft.T)[perm],
                "popularity": -np.abs(np.polyval(pfit, b_pop[te])[:, None] - f_pop[te][None, :]),
            }
            m, d = len(te), dec[te]
            cm, cr = np.empty((m, N_CAND), int), np.empty((m, N_CAND), int)
            for i in range(m):
                others = np.delete(np.arange(m), i)
                same = others[d[others] == d[i]]
                cm[i] = [i, *rng.choice(same if len(same) >= N_CAND - 1 else others, N_CAND - 1, replace=False)]
                cr[i] = [i, *rng.choice(others, N_CAND - 1, replace=False)]
            for name, s in scores.items():
                res[name].append(ranks(s, cm))
                res_r[name].append(ranks(s, cr))
    out = {}
    print(f"\n1-of-{N_CAND} user retrieval, {len(SEEDS)} seeds x 5 folds, n = {n:,} users; chance = {1 / N_CAND:.3f}\n")
    print("| Route | top-1 matched on #films | top-1 random | MRR matched |\n|---|---|---|---|")
    for name in names:
        a, b = np.concatenate(res[name]), np.concatenate(res_r[name])
        out[name] = dict(top1=float((a == 1).mean()), top1_random=float((b == 1).mean()), mrr=float((1 / a).mean()))
        print(f"| {name} | {out[name]['top1']:.3f} | {out[name]['top1_random']:.3f} | {out[name]['mrr']:.3f} |")
    (DATA / "results" / "user_transfer.json").write_text(json.dumps(dict(n_users=n, routes=out), indent=2))


if __name__ == "__main__":
    main()
