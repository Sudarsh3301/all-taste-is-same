"""Niche users (Q5): the LLM content route against EASE, a trained item-item recommender.

EASE (Steck 2019) on 1 joint matrix: the 10,000 books most liked by training users + all
14,812 candidate films, fit on the training users of each fold (it needs users who rated
both). Only the book -> film block is used: a test user's books score the films.
Lambda picked on fold 0 with 2,000 held-out training users (all niche levels), then fixed.
Solve: Cholesky of the Gram matrix on the CPU, film columns of its inverse on the GPU in
chunks (falls back to the CPU on out-of-memory).
LLM scores are rebuilt from q5_llm.py's caches (same 10-book sample), so the comparison is
paired per user. Same users, folds, candidates and Recall@20 as item_level.py.
Run from the repo root after q5_llm.py: python scripts/q5_ease.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import personal_books as pb  # noqa: E402
from item_level import load_all, topk_metrics  # noqa: E402
from q5_llm import CACHE, boot  # noqa: E402
from three_routes import unit  # noqa: E402

DATA = pb.DATA
N_BOOKS, LAMBDAS = 10000, (250.0, 1000.0, 4000.0)


def ease_book_to_film(Xb, Xf, lam):
    """B[books, films] of EASE fit on [Xb | Xf] (binary user x item)."""
    X = sp.hstack([Xb, Xf]).tocsr().astype(np.float32)
    nb = Xb.shape[1]
    G = (X.T @ X).toarray()
    G[np.diag_indices_from(G)] += lam
    L = sla.cholesky(G, lower=True, overwrite_a=True, check_finite=False)
    del G
    films = np.arange(nb, X.shape[1])
    Pbf = np.empty((nb, len(films)), np.float32)
    dP = np.empty(len(films), np.float32)
    try:
        Lg = torch.from_numpy(L).cuda()
        for s in range(0, len(films), 3000):
            c = films[s:s + 3000]
            E = torch.zeros((L.shape[0], len(c)), device="cuda")
            E[torch.from_numpy(c).cuda(), torch.arange(len(c), device="cuda")] = 1
            P = torch.cholesky_solve(E, Lg)
            Pbf[:, s:s + len(c)] = P[:nb].cpu().numpy()
            dP[s:s + len(c)] = P[torch.from_numpy(c).cuda(), torch.arange(len(c), device="cuda")].cpu().numpy()
            del E, P
        del Lg
        torch.cuda.empty_cache()
    except torch.cuda.OutOfMemoryError:
        print("GPU out of memory; solving on the CPU", flush=True)
        torch.cuda.empty_cache()
        E = np.zeros((L.shape[0], len(films)), np.float32)
        E[films, np.arange(len(films))] = 1
        P = sla.cho_solve((L, True), E, check_finite=False)
        Pbf, dP = P[:nb], P[films, np.arange(len(films))]
    return -Pbf / dP[None, :]


def main():
    d = load_all()
    n, MB, MF, f_items = (d[k] for k in ("n", "MB", "MF", "f_items"))
    MB, MF = (MB > 0).astype(np.float32).tocsr(), (MF > 0).astype(np.float32).tocsr()
    lp = np.log1p(np.asarray(MF.sum(0)).ravel())
    niche = -(np.asarray(MF @ lp[:, None]).ravel() / np.asarray(MF.sum(1)).ravel())
    q5 = np.argsort(np.argsort(niche)) * 5 // n == 4
    fold = np.random.default_rng(0).permutation(n) % 5  # same folds as item_level.py

    # LLM user and film vectors from q5_llm.py's caches (same 10-book sample, seed 0)
    rng = np.random.default_rng(0)
    pick = {u: rng.choice(MB[u].indices, min(10, MB[u].nnz), replace=False) for u in np.flatnonzero(q5)}
    c = np.load(CACHE)
    assert np.array_equal(c["cols"], np.unique(np.concatenate(list(pick.values())))), "rerun q5_llm.py"
    space = pb.layer_space()
    Bs, row = space(c["vecs"]), {b: i for i, b in enumerate(c["cols"])}
    U = np.zeros((n, 64), np.float32)
    for u, bs in pick.items():
        U[u] = unit(Bs[[row[b] for b in bs]].mean(0))
    films = dict(np.load(DATA / "spaces" / "films.npz", allow_pickle=True))
    dump = pb.load_dump()
    slugs = films["ids"][f_items]
    have = np.array([s in dump for s in slugs])
    Fs = np.zeros((len(slugs), 64), np.float32)
    Fs[have] = space(pb.film_space(list(slugs[have]), dump, None, None))

    def top_books(tr):
        return np.argsort(-np.asarray(MB[tr].sum(0)).ravel())[:N_BOOKS]

    # lambda: fold 0, 2,000 held-out training users
    tr0 = np.flatnonzero(fold != 0)
    tune = np.random.default_rng(1).choice(tr0, 2000, replace=False)
    fit = np.setdiff1d(tr0, tune)
    tb = top_books(fit)
    scores = {}
    for lam in LAMBDAS:
        Bbf = ease_book_to_film(MB[fit][:, tb], MF[fit], lam)
        scores[lam] = float(topk_metrics(lambda u: np.asarray(MB[u][:, tb] @ Bbf), tune, MF)[0].mean())
        print(f"lambda {lam:g}: tune Recall@20 {scores[lam]:.4f}", flush=True)
    lam = max(scores, key=scores.get)

    rec = {m: np.full(n, np.nan) for m in ("popularity", "ease", "llm")}
    no_books = 0
    for k in range(5):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero((fold == k) & q5)
        tb = top_books(tr)
        Bbf = ease_book_to_film(MB[tr][:, tb], MF[tr], lam)
        no_books += int((MB[te][:, tb].getnnz(1) == 0).sum())
        pop = np.log1p(np.asarray(MF[tr].sum(0)).ravel())
        fns = {"popularity": lambda u: np.repeat(pop[None, :], len(u), 0),
               # ties (users with none of the 10,000 books) broken by popularity
               "ease": lambda u: np.asarray(MB[u][:, tb] @ Bbf) + 1e-6 * pop[None, :],
               "llm": lambda u: np.where(have, U[u] @ Fs.T, -9.0)}
        for m, fn in fns.items():
            rec[m][te] = topk_metrics(fn, te, MF)[0]
        print(f"fold {k} done", flush=True)

    users = np.flatnonzero(q5)
    br = np.random.default_rng(1)
    out = {"lambda": lam, "tune_recall20": scores, "q5_users": len(users),
           "q5_users_with_none_of_the_books": no_books}
    out.update({m: dict(recall20=float(r[users].mean()), ci95=boot(r[users], br)) for m, r in rec.items()})
    for a, b in (("llm", "ease"), ("ease", "popularity")):
        dif = rec[a][users] - rec[b][users]
        out[f"{a}_minus_{b}"] = dict(diff=float(dif.mean()), ci95=boot(dif, br))
    print(json.dumps(out, indent=2))
    np.savez(DATA / "results" / "q5_ease_per_user.npz", users=users, **rec)
    (DATA / "results" / "q5_ease.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
