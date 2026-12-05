"""Niche users (Q5): does the Qwen3-1.7B layer-22 content route beat popularity?

Same users, folds, candidates, Recall@20 and Q5 definition as item_level.py (Q5 = most niche
fifth by mean log popularity of the user's liked films). Only Q5 users are scored.
Input per user: up to 10 liked books (random, seed 0), to keep the encoding to about 37k books.
Book text: title. By author. genre path. description; cut to 128 tokens. Film text:
title (year). synopsis. Both encoded as in personal_books.py and mapped with its layer_space.
Success rule (fixed before the run): llm Recall@20 above popularity, paired bootstrap 95% CI
of the difference above 0.
Run from the repo root: python scripts/q5_llm.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import personal_books as pb  # noqa: E402
from item_level import load_all, topk_metrics  # noqa: E402
from three_routes import unit  # noqa: E402

DATA = pb.DATA
pb.MAX_TOK["book"] = 128
CACHE = DATA / "spaces" / "q5_books_qwen17b_L22.npz"


def book_texts(ids):
    meta = pd.read_parquet(DATA / "amazon2023/meta_stripped/Books.parquet",
                           columns=["parent_asin", "title", "store", "categories"]).set_index("parent_asin").reindex(ids)
    desc = pd.read_parquet(DATA / "amazon2023/meta_stripped/Books_descriptions.parquet").set_index("parent_asin")["description"].reindex(ids)
    out = []
    for t, s, c, d in zip(meta["title"], meta["store"], meta["categories"], desc):
        a = re.sub(r"\(.*?\)|Format:.*$", "", str(s or "")).strip(" ,")
        out.append(f"{t or ''}. By {a}. {c or ''}. {str(d or '')[:800]}")
    return out


def boot(x, rng, n=2000):
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main():
    d = load_all()
    n, MB, MF, b_items, f_items, u_d, fe = (d[k] for k in ("n", "MB", "MF", "b_items", "f_items", "u_d", "fe"))
    lp = np.log1p(np.asarray(MF.sum(0)).ravel())
    niche = -(np.asarray(MF @ lp[:, None]).ravel() / np.asarray(MF.sum(1)).ravel())
    q5 = np.argsort(np.argsort(niche)) * 5 // n == 4
    fold = np.random.default_rng(0).permutation(n) % 5  # same folds as item_level.py

    # up to 10 liked books per Q5 user
    rng = np.random.default_rng(0)
    pick = {u: rng.choice(MB[u].indices, min(10, MB[u].nnz), replace=False) for u in np.flatnonzero(q5)}
    cols = np.unique(np.concatenate(list(pick.values())))
    books = dict(np.load(DATA / "spaces" / "books.npz", allow_pickle=True))
    films = dict(np.load(DATA / "spaces" / "films.npz", allow_pickle=True))
    print(f"Q5 users {q5.sum():,}; books to encode {len(cols):,}; candidate films {len(f_items):,}", flush=True)

    tok, model = pb.load_encoder()
    if CACHE.exists() and np.array_equal(np.load(CACHE)["cols"], cols):
        Braw = np.load(CACHE)["vecs"]
    else:
        Braw = pb.encode(book_texts(books["ids"][b_items[cols]]), ["book"] * len(cols), tok, model)
        np.savez(CACHE, cols=cols, vecs=Braw)
    dump = pb.load_dump()
    slugs = films["ids"][f_items]
    have = np.array([s in dump for s in slugs])
    print(f"films with text {have.sum():,} of {len(slugs):,}", flush=True)
    space = pb.layer_space()
    Fs = np.zeros((len(slugs), 64), np.float32)
    Fs[have] = space(pb.film_space(list(slugs[have]), dump, tok, model))
    Bs = space(Braw)
    row = {c: i for i, c in enumerate(cols)}
    U = np.zeros((n, 64), np.float32)
    for u, bs in pick.items():
        U[u] = unit(Bs[[row[b] for b in bs]].mean(0))

    rec = {m: np.full(n, np.nan) for m in ("popularity", "llm", "bge_desc")}
    for k in range(5):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero((fold == k) & q5)
        pop = np.log1p(np.asarray(MF[tr].sum(0)).ravel())
        fns = {"popularity": lambda u: np.repeat(pop[None, :], len(u), 0),
               "llm": lambda u: np.where(have, U[u] @ Fs.T, -9.0),
               "bge_desc": lambda u: u_d[u] @ fe.T}
        for m, fn in fns.items():
            rec[m][te] = topk_metrics(fn, te, MF)[0]
        print(f"fold {k} done", flush=True)

    users = np.flatnonzero(q5)
    brng = np.random.default_rng(1)
    out = {m: dict(recall20=float(np.nanmean(r[users])), ci95=boot(r[users], brng)) for m, r in rec.items()}
    out["llm_minus_popularity"] = dict(diff=float(np.mean(rec["llm"][users] - rec["popularity"][users])),
                                       ci95=boot(rec["llm"][users] - rec["popularity"][users], brng))
    out["note"] = "llm uses <= 10 books per user; bge_desc uses all liked books (as in item_level.py)"
    print(json.dumps(out, indent=2))
    (DATA / "results" / "q5_llm.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
