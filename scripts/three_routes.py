"""Book -> film adaptation retrieval through 3 routes, 1-of-40, 5-fold CV over anchors.

semantic      cos(book description, film synopsis) in 1 text space (titles removed); no fitting
plato_orth    orthogonal Procrustes, book taste space -> film taste space, fit on train anchors
plato_ridge   general linear map, same data
hybrid        book taste -> text -> film taste; maps fit on all non-anchor items; zero anchors
semantic+plato  z-scored sum of the semantic and plato_orth scores
Controls: plato_shuffled (rotation fit on shuffled train pairs), popularity (log-popularity only).
Candidates: the true film + 39 films of other test-fold anchors, random or popularity-matched.
Run from the repo root: python scripts/three_routes.py
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from sklearn.linear_model import Ridge

DATA = Path(__file__).resolve().parent.parent / "data"
N_CAND, FOLDS, SEEDS = 40, 5, (0, 1, 2)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def prep(v):
    return unit(v - v.mean(0))


def load_anchors(films, books, need_text=True):
    fid = {s: i for i, s in enumerate(films["ids"])}
    bid = {s: i for i, s in enumerate(books["ids"])}
    desc = (pd.read_parquet(DATA / "anchors" / "book_descriptions.parquet").set_index("parent_asin")["description"]
            if need_text else pd.Series(dtype=str))
    a = pd.read_csv(DATA / "anchors" / "anchors.csv")
    rows = []
    for work, g in a.groupby("work"):
        fs = [fid[s] for s in g["film_slug"] if s in fid and films["has_text"][fid[s]]]
        asins = sorted({x for s in g["book_asins"] for x in s.split(";") if x in bid})
        if not fs or not asins:
            continue
        texts = [desc.get(x, "") or "" for x in asins]
        t = max(texts, key=len)
        if not t and need_text:
            continue
        title = g["work_title"].iloc[0]
        t = re.sub(re.escape(title), "", t, flags=re.I)
        rows.append(dict(work=work, f=max(fs, key=lambda i: films["pop"][i]),
                         b=[bid[x] for x in asins], text=t, title=title))
    return rows


def ranks(score, cand):
    """score: (n, n_items) or callable; cand: (n, 40) indices, column 0 = true."""
    s = np.take_along_axis(score, cand, 1)
    return 1 + (s[:, 1:] >= s[:, [0]]).sum(1)


def main():
    import sys
    need_text = "--no-text" not in sys.argv
    films = dict(np.load(DATA / "spaces" / "films.npz", allow_pickle=True))
    books = dict(np.load(DATA / "spaces" / "books.npz", allow_pickle=True))
    rows = load_anchors(films, books, need_text)
    n = len(rows)
    print(f"anchors usable: {n:,}", flush=True)

    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("BAAI/bge-small-en-v1.5")
    tb = enc.encode([r["text"] or "-" for r in rows], normalize_embeddings=True, batch_size=128)

    Fv, Bv = prep(films["vec"]), prep(books["vec"])
    fi = np.array([r["f"] for r in rows])
    w = [books["pop"][r["b"]] for r in rows]
    B = unit(np.stack([(Bv[r["b"]] * ww[:, None]).sum(0) for r, ww in zip(rows, w)]))
    bpop = np.log(np.array([ww.sum() for ww in w]))
    F, tf = Fv[fi], films["text"][fi]
    fpop = np.log(films["pop"][fi])

    # hybrid maps, fit on non-anchor items only
    anchor_b = {x for r in rows for x in r["b"]}
    mb = np.array([i not in anchor_b for i in range(len(Bv))])
    mf = films["has_text"].astype(bool).copy()
    mf[fi] = False
    b2t = Ridge(alpha=1.0).fit(Bv[mb], books["text"][mb])
    t2f = Ridge(alpha=1.0).fit(films["text"][mf], Fv[mf])
    hyb = unit(t2f.predict(unit(b2t.predict(B))))

    res = {k: [] for k in ("semantic", "plato_orth", "plato_ridge", "hybrid", "semantic+plato",
                           "plato_shuffled", "popularity")}
    res_pm = {k: [] for k in res}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        fold = rng.permutation(n) % FOLDS
        for k in range(FOLDS):
            tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            R, _ = orthogonal_procrustes(B[tr], F[tr])
            Rs, _ = orthogonal_procrustes(B[tr], F[rng.permutation(tr)])
            lin = Ridge(alpha=1.0).fit(B[tr], F[tr])
            pfit = np.polyfit(bpop[tr], fpop[tr], 1)
            Ft, tft = F[te], tf[te]
            z = lambda m: (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-9)
            sem = tb[te] @ tft.T
            pla = unit(B[te] @ R) @ Ft.T
            scores = {
                "semantic": sem, "plato_orth": pla,
                "plato_ridge": unit(lin.predict(B[te])) @ Ft.T,
                "hybrid": hyb[te] @ Ft.T,
                "semantic+plato": z(sem) + z(pla),
                "plato_shuffled": unit(B[te] @ Rs) @ Ft.T,
                "popularity": -np.abs(np.polyval(pfit, bpop[te])[:, None] - fpop[te][None, :]),
            }
            m = len(te)
            dec = np.argsort(np.argsort(fpop[te])) * 10 // m
            cand_r, cand_p = np.empty((m, N_CAND), int), np.empty((m, N_CAND), int)
            for i in range(m):
                others = np.delete(np.arange(m), i)
                cand_r[i] = [i, *rng.choice(others, N_CAND - 1, replace=False)]
                same = others[dec[others] == dec[i]]
                pool = same if len(same) >= N_CAND - 1 else others[np.argsort(np.abs(fpop[te][others] - fpop[te][i]))[:N_CAND - 1]]
                cand_p[i] = [i, *rng.choice(pool, N_CAND - 1, replace=False)]
            for name, s in scores.items():
                res[name].append(ranks(s, cand_r))
                res_pm[name].append(ranks(s, cand_p))

    out = {}
    print(f"\n1-of-{N_CAND}, {len(SEEDS)} seeds x {FOLDS} folds, n = {n:,} anchors; chance top-1 = {1 / N_CAND:.3f}\n")
    print("| Route | top-1 random distractors | top-1 popularity-matched | MRR random |\n|---|---|---|---|")
    for name in res:
        if not need_text and name.startswith("semantic"):
            continue
        a, p = np.concatenate(res[name]), np.concatenate(res_pm[name])
        out[name] = dict(top1=float((a == 1).mean()), top1_popmatched=float((p == 1).mean()),
                         mrr=float((1 / a).mean()))
        print(f"| {name} | {out[name]['top1']:.3f} | {out[name]['top1_popmatched']:.3f} | {out[name]['mrr']:.3f} |")
    (DATA / "results").mkdir(exist_ok=True)
    (DATA / "results" / ("three_routes.json" if need_text else "three_routes_notext.json")).write_text(json.dumps(dict(n_anchors=n, routes=out), indent=2))


if __name__ == "__main__":
    main()
