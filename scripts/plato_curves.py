"""Plato's Key curves for the book -> film taste-space rotation.

1. Anchor count: rotation fit on m anchors (m = 10 ... 1000, 10 draws each), tested on held-out anchors.
2. Convergence: both taste spaces rebuilt at k = 16 ... 256 dimensions from 10%, 30%, 100% of users;
   rotation tested on a fixed anchor set valid in every variant.
Spaces use the same recipe as taste_spaces.py (binary, popularity^-0.5 columns, L2 rows), but a
randomized SVD on the GPU (torch.svd_lowrank), so every variant uses the same method.
Metric: 1-of-40 top-1, random and film-popularity-matched distractors, 5-fold CV over anchors.
Run from the repo root: python scripts/plato_curves.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.linalg import orthogonal_procrustes

sys.path.insert(0, str(Path(__file__).resolve().parent))
from three_routes import load_anchors, prep, ranks, unit  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
N_CAND = 40
DIMS, FRACS = (16, 32, 64, 128, 256), (0.1, 0.3, 1.0)
SIZES, DRAWS = (10, 25, 50, 100, 250, 500, 1000), 10


def gpu_space(u, i, n_items, k, seed=0):
    key = np.unique(u.astype(np.int64) * n_items + i)
    u, i = key // n_items, key % n_items
    pop = np.bincount(i, minlength=n_items).astype(np.float64)
    v = 1 / np.sqrt(np.maximum(pop[i], 1))
    uu, u = np.unique(u, return_inverse=True)
    v = v / np.sqrt(np.bincount(u, v * v))[u]
    X = torch.sparse_coo_tensor(torch.from_numpy(np.vstack([u, i])), torch.from_numpy(v).float(),
                                (len(uu), n_items), device="cuda").coalesce()
    torch.manual_seed(seed)
    _, s, V = torch.svd_lowrank(X, q=k + 16, niter=4)
    vec = (V[:, :k] * s[:k].sqrt()).cpu().numpy()
    del X, V
    torch.cuda.empty_cache()
    return vec, pop


def anchor_matrices(rows, fvec, bvec, bpop_full):
    F = prep(fvec)[[r["f"] for r in rows]]
    Bv = prep(bvec)
    B = np.stack([(Bv[r["b"]] * bpop_full[r["b"]][:, None]).sum(0) for r in rows])
    return unit(B), F


def candidates(fpop, rng):
    m = len(fpop)
    dec = np.argsort(np.argsort(fpop)) * 10 // m
    cr, cp = np.empty((m, N_CAND), int), np.empty((m, N_CAND), int)
    for j in range(m):
        others = np.delete(np.arange(m), j)
        cr[j] = [j, *rng.choice(others, N_CAND - 1, replace=False)]
        same = others[dec[others] == dec[j]]
        pool = same if len(same) >= N_CAND - 1 else others[np.argsort(np.abs(fpop[others] - fpop[j]))[:N_CAND - 1]]
        cp[j] = [j, *rng.choice(pool, N_CAND - 1, replace=False)]
    return cr, cp


def cv_rotation(B, F, fpop, seeds=(0, 1, 2)):
    a, p = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        fold = rng.permutation(len(B)) % 5
        for k in range(5):
            tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            R, _ = orthogonal_procrustes(B[tr], F[tr])
            s = unit(B[te] @ R) @ F[te].T
            cr, cp = candidates(fpop[te], rng)
            a.append(ranks(s, cr))
            p.append(ranks(s, cp))
    a, p = np.concatenate(a), np.concatenate(p)
    return dict(top1=float((a == 1).mean()), top1_popmatched=float((p == 1).mean()), mrr=float((1 / a).mean()))


def main():
    t0 = time.time()
    films = dict(np.load(DATA / "spaces" / "films.npz", allow_pickle=True))
    books = dict(np.load(DATA / "spaces" / "books.npz", allow_pickle=True))
    rows = load_anchors(films, books, need_text=False)
    fpop_full = np.log(films["pop"][[r["f"] for r in rows]])

    lb = pd.read_parquet(DATA / "letterboxd_10m" / "train.parquet", columns=["user", "title"])
    fi = pd.Index(films["ids"]).get_indexer(lb["title"])
    lu = lb["user"].to_numpy()[fi >= 0].astype(np.int64)
    fi = fi[fi >= 0]
    bk = pd.read_csv(DATA / "amazon2023" / "benchmark" / "5core" / "rating_only" / "Books.csv",
                     usecols=["user_id", "parent_asin"], engine="pyarrow")
    bi = pd.Index(books["ids"]).get_indexer(bk["parent_asin"])
    bu = pd.factorize(bk["user_id"])[0].astype(np.int64)
    print(f"loaded in {time.time() - t0:.0f}s; anchors {len(rows):,}", flush=True)

    # 1. anchor-count curve on k = 64, all users
    fvec, _ = gpu_space(lu, fi, len(films["ids"]), 64)
    bvec, _ = gpu_space(bu, bi, len(books["ids"]), 64)
    B, F = anchor_matrices(rows, fvec, bvec, books["pop"])
    full = cv_rotation(B, F, fpop_full)
    print(f"k=64 all users, all training anchors: {full}", flush=True)
    rng = np.random.default_rng(0)
    fold = rng.permutation(len(B)) % 5
    curve = {}
    for m in SIZES:
        a, p = [], []
        for k in range(5):
            tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            cr, cp = candidates(fpop_full[te], rng)
            for _ in range(DRAWS):
                sub = rng.choice(tr, min(m, len(tr)), replace=False)
                R, _ = orthogonal_procrustes(B[sub], F[sub])
                s = unit(B[te] @ R) @ F[te].T
                a.append(ranks(s, cr))
                p.append(ranks(s, cp))
        a, p = np.concatenate(a), np.concatenate(p)
        curve[m] = dict(top1=float((a == 1).mean()), top1_popmatched=float((p == 1).mean()))
        print(f"anchors {m}: {curve[m]}", flush=True)

    # 2. convergence: dims x user fraction
    variants = {}
    for frac in FRACS:
        keep_l = np.random.default_rng(1).random(lu.max() + 1) < frac
        keep_b = np.random.default_rng(2).random(bu.max() + 1) < frac
        ml, mb = keep_l[lu], keep_b[bu]
        for kdim in DIMS:
            fv, fp = gpu_space(lu[ml], fi[ml], len(films["ids"]), kdim)
            bv, bp = gpu_space(bu[mb], bi[mb], len(books["ids"]), kdim)
            variants[(frac, kdim)] = (fv, fp, bv, bp)
            print(f"built frac={frac} k={kdim} ({time.time() - t0:.0f}s)", flush=True)
    ok = np.ones(len(rows), bool)
    for fv, fp, bv, bp in variants.values():
        ok &= np.array([fp[r["f"]] > 0 and bp[r["b"]].sum() > 0 for r in rows])
    keep_rows = [r for r, o in zip(rows, ok) if o]
    print(f"anchors valid in every variant: {len(keep_rows):,}", flush=True)
    conv = {}
    for (frac, kdim), (fv, fp, bv, bp) in variants.items():
        B, F = anchor_matrices(keep_rows, fv, bv, books["pop"])
        conv[f"{frac}|{kdim}"] = cv_rotation(B, F, fpop_full[ok])
        print(f"users {frac:.0%}, k={kdim}: {conv[f'{frac}|{kdim}']}", flush=True)

    out = dict(n_anchors=len(rows), full_k64=full, anchor_curve=curve,
               n_anchors_convergence=len(keep_rows), convergence=conv,
               runtime_min=round((time.time() - t0) / 60, 1))
    (DATA / "results" / "plato_curves.json").write_text(json.dumps(out, indent=2))
    print("\n| Anchors | top-1 | top-1 pop-matched |\n|---|---|---|")
    for m, v in curve.items():
        print(f"| {m} | {v['top1']:.3f} | {v['top1_popmatched']:.3f} |")
    print("\n| Users | " + " | ".join(f"k={d}" for d in DIMS) + " |\n|---|" + "---|" * len(DIMS))
    for frac in FRACS:
        print(f"| {frac:.0%} | " + " | ".join(f"{conv[f'{frac}|{d}']['top1']:.3f}" for d in DIMS) + " |")


if __name__ == "__main__":
    main()
