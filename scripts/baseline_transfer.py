"""Boring-variable baseline and model-free axis correlation across two item partitions.

Side A = Animation films. Side B = films with genres but no Animation or Documentary.
Part 1: predict a user's side-B summary variables from side-A ones, test with 1-of-40 retrieval.
Part 2: correlate per-user taste axes between the two sides, with reliability correction.
Run from the repo root: python scripts/baseline_transfer.py --dataset movielens --seed 0
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import chisquare, spearmanr
from sklearn.linear_model import Ridge

DATA = Path(__file__).resolve().parent.parent / "data"
MIN_SIDE = 20
YEAR_S = 365.25 * 86400
N_CAND = 40
N_BOOT = 1000
AXES = ("obscurity", "era", "contrarian", "breadth")


# ---------------------------------------------------------------- loading
def load_movielens():
    root = DATA / "movielens" / "ml-32m"
    mv = pd.read_csv(root / "movies.csv")
    r = pd.read_csv(root / "ratings.csv", usecols=["userId", "movieId", "rating", "timestamp"],
                    dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"})
    year = pd.to_numeric(mv["title"].str.extract(r"\((\d{4})\)\s*$")[0]).to_numpy(float)
    genres = [() if g == "(no genres listed)" else tuple(g.split("|")) for g in mv["genres"]]
    fi = pd.Index(mv["movieId"]).get_indexer(r["movieId"])  # -1 = no join
    return dict(u=r["userId"].to_numpy(), fi=fi, r=r["rating"].to_numpy(), ts=r["timestamp"].to_numpy(),
                genres=genres, year=year)


def load_letterboxd():
    r = pd.read_parquet(DATA / "letterboxd_10m" / "train.parquet", columns=["user", "title", "rating"])
    meta = {}
    with open(DATA / "letterboxd_films" / "full_dump.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            slug = d["url"].rstrip("/").rsplit("/", 1)[-1]
            if slug in meta:  # keep the first occurrence
                continue
            g = d.get("genres") or []
            g = tuple(g) if isinstance(g, list) else tuple(re.findall(r"'([^']+)'", g))
            y = d.get("year")
            meta[slug] = (g, float(y) if y is not None and str(y).isdigit() else np.nan)
    codes, uniq = pd.factorize(r["title"])
    found = np.array([t in meta for t in uniq])
    genres = [meta[t][0] if ok else () for t, ok in zip(uniq, found)]
    year = np.array([meta[t][1] if ok else np.nan for t, ok in zip(uniq, found)])
    fi = np.where(found[codes], codes, -1)
    return dict(u=r["user"].to_numpy(), fi=fi, r=r["rating"].to_numpy(), ts=None, genres=genres, year=year)


# ---------------------------------------------------------------- helpers
def pct(ref_sorted, v):
    """Mid-rank percentile of v among a sorted reference array, in [0, 1]."""
    return (np.searchsorted(ref_sorted, v, "left") + np.searchsorted(ref_sorted, v, "right")) / (2 * len(ref_sorted))


def side_vars(ui, fi, r, ts, n, film_count):
    """Part-1 variables for one side: log count, mean, spread, popularity (+ first, last)."""
    cnt = np.bincount(ui, minlength=n)
    mean = np.bincount(ui, r, n) / cnt
    spread = np.sqrt(np.maximum(np.bincount(ui, r * r, n) / cnt - mean**2, 0))
    pop = np.bincount(ui, np.log1p(film_count[fi]), n) / cnt
    cols = [np.log(cnt), mean, spread, pop]
    if ts is not None:
        o = np.argsort(ui, kind="stable")
        starts = np.r_[0, np.cumsum(cnt)[:-1]]
        cols += [np.minimum.reduceat(ts[o], starts) / YEAR_S, np.maximum.reduceat(ts[o], starts) / YEAR_S]
    return np.column_stack(cols)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def pools_by_decile(count, n_dec=10):
    """Eligible distractor pool for each user: own count decile, widened by the 2 nearest if < 40."""
    dec = np.empty(len(count), int)
    dec[np.argsort(count, kind="stable")] = np.arange(len(count)) * n_dec // len(count)
    members = [np.flatnonzero(dec == d) for d in range(n_dec)]
    pools = []
    for d in range(n_dec):
        p = members[d]
        if len(p) < N_CAND:
            near = sorted((k for k in range(n_dec) if k != d), key=lambda k: (abs(k - d), k))[:2]
            p = np.concatenate([p] + [members[k] for k in near])
        pools.append(p)
    return dec, pools


def draw_distractors(true, dec, pools, rng):
    n = len(true)
    out = np.empty((n, N_CAND - 1), int)
    for u in range(n):
        p = pools[dec[u]]
        p = p[(p != u) & (p != true[u])]
        if len(p) < N_CAND - 1:  # tiny samples only
            p = np.setdiff1d(np.arange(n), [u, true[u]])
        out[u] = rng.choice(p, N_CAND - 1, replace=False)
    return out


def retrieval_ranks(pred, XB, true, dist):
    cand = np.concatenate([true[:, None], dist], axis=1)
    s = np.einsum("ik,ijk->ij", unit(pred), unit(XB)[cand])
    return 1 + (s[:, 1:] >= s[:, [0]]).sum(1)  # ties count against the true candidate


def summarise(rank, rng):
    top1, rr = (rank == 1).astype(float), 1.0 / rank
    boots = np.array([[top1[i].mean(), rr[i].mean()] for i in (rng.integers(0, len(rank), len(rank)) for _ in range(N_BOOT))])
    ci = lambda c: [float(np.percentile(boots[:, c], 2.5)), float(np.percentile(boots[:, c], 97.5))]
    return dict(top1=float(top1.mean()), top1_ci=ci(0), mrr=float(rr.mean()), mrr_ci=ci(1))


def sp(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[m], b[m])[0])


def residuals(y, Z):
    Z = np.column_stack([np.ones(len(Z)), Z])
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


# ---------------------------------------------------------------- main
def run(args):
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    d = (load_movielens if args.dataset == "movielens" else load_letterboxd)()
    genres, year = d["genres"], d["year"]
    nf = len(genres)

    ok = d["fi"] >= 0
    n_dropped = int((~ok).sum())
    u, fi, r = d["u"][ok], d["fi"][ok], d["r"][ok]
    ts = d["ts"][ok] if d["ts"] is not None else None

    side_f = np.zeros(nf, np.int8)  # 0 = neither, 1 = A, 2 = B
    for i, g in enumerate(genres):
        if "Animation" in g:
            side_f[i] = 1
        elif g and "Documentary" not in g:
            side_f[i] = 2
    side = side_f[fi]
    n_other = int((side == 0).sum())
    u, fi, r, ts, side = u[side > 0], fi[side > 0], r[side > 0], (ts[side > 0] if ts is not None else None), side[side > 0]

    uc, _ = pd.factorize(u)
    per = np.bincount(uc * 2 + (side - 1), minlength=2 * (uc.max() + 1)).reshape(-1, 2)
    kept = np.flatnonzero((per >= MIN_SIDE).all(axis=1))
    if args.sample and len(kept) > args.sample:
        kept = rng.choice(kept, args.sample, replace=False)
    perm = rng.permutation(kept)
    n = len(perm)
    n_fit = int(0.8 * n)
    n_test = n - n_fit
    pos = np.full(per.shape[0], -1)
    pos[perm] = np.arange(n)
    ui = pos[uc]
    keep = ui >= 0
    ui, fi, r, side = ui[keep], fi[keep], r[keep], side[keep]
    ts = ts[keep] if ts is not None else None
    fit_row = ui < n_fit

    # film statistics from fit users only
    film_count = np.bincount(fi[fit_row], minlength=nf)
    with np.errstate(invalid="ignore", divide="ignore"):
        film_mean = np.bincount(fi[fit_row], r[fit_row], nf) / film_count
    film_mean[film_count == 0] = np.nan

    # ---- Part 1
    X = []
    for s in (1, 2):
        m = side == s
        X.append(side_vars(ui[m], fi[m], r[m], ts[m] if ts is not None else None, n, film_count))
    XA, XB = X
    for M in (XA, XB):
        mu, sd = M[:n_fit].mean(0), M[:n_fit].std(0)
        M -= mu
        M /= np.where(sd == 0, 1, sd)
    ridge = Ridge(alpha=1.0).fit(XA[:n_fit], XB[:n_fit])
    hat, XAt, XBt = ridge.predict(XA[n_fit:]), XA[n_fit:], XB[n_fit:]
    dec, pools = pools_by_decile(XAt[:, 0])
    all_pool = [np.arange(n_test)]
    ident, other = np.arange(n_test), (np.arange(n_test) + rng.integers(1, n_test, n_test)) % n_test
    # extra null: the swapped-in true B comes from the same pool as the distractors, so chance is exactly 1/40
    other_pool = np.array([rng.choice(pools[dec[i]][pools[dec[i]] != i]) for i in range(n_test)])
    runs = {
        "baseline_matched": (hat, ident, dec, pools),
        "baseline_random": (hat, ident, np.zeros(n_test, int), all_pool),
        "shuffled_matched": (hat, other, dec, pools),
        "shuffled_pooled": (hat, other_pool, dec, pools),
        "identity_matched": (XAt, ident, dec, pools),
    }
    part1, ranks = {}, {}
    for name, (pred, true, dc, pl) in runs.items():
        ranks[name] = retrieval_ranks(pred, XBt, true, draw_distractors(true, dc, pl, rng))
        part1[name] = summarise(ranks[name], rng)

    # ---- Part 2
    ngen, gid = 0, {}
    rows, cols = [], []
    for i, g in enumerate(genres):
        for x in g:
            rows.append(i)
            cols.append(gid.setdefault(x, len(gid)))
    G = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(nf, len(gid)))
    ref = {}
    for s in (1, 2):
        rated = (side_f == s) & (film_count > 0)
        ref[s] = dict(cnt=np.sort(film_count[rated]), yr=np.sort(year[rated & ~np.isnan(year)]),
                      ngen=int((G[side_f == s].sum(0) > 0).sum()))

    def axes(ti, f, rr, s):
        cnt = np.bincount(ti, minlength=n_test)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = {"obscurity": 1 - np.bincount(ti, pct(ref[s]["cnt"], film_count[f]), n_test) / cnt}
            y = year[f]
            k = ~np.isnan(y)
            out["era"] = np.bincount(ti[k], pct(ref[s]["yr"], y[k]), n_test) / np.bincount(ti[k], minlength=n_test)
            cm = film_mean[f]
            k = ~np.isnan(cm)
            out["contrarian"] = np.bincount(ti[k], (rr - cm)[k], n_test) / np.bincount(ti[k], minlength=n_test)
            M = sparse.csr_matrix((np.ones(len(ti)), (ti, f)), shape=(n_test, nf))
            out["breadth"] = (M @ G > 0).sum(1).A1 / ref[s]["ngen"]
        return out

    test = ~fit_row
    T = {}
    for s in (1, 2):
        m = test & (side == s)
        T[s] = (ui[m] - n_fit, fi[m], r[m])
    full = {s: axes(*T[s], s) for s in (1, 2)}

    rel = {}
    for s in (1, 2):
        ti, f, rr = T[s]
        o = np.lexsort((rng.random(len(ti)), ti))
        start = np.r_[0, np.cumsum(np.bincount(ti, minlength=n_test))[:-1]]
        half = (np.arange(len(o)) - start[ti[o]]) % 2
        h = [axes(ti[o][half == k], f[o][half == k], rr[o][half == k], s) for k in (0, 1)]
        rel[s] = {a: (lambda c: 2 * c / (1 + c))(sp(h[0][a], h[1][a])) for a in AXES}

    cnt_a = np.bincount(T[1][0], minlength=n_test)
    mean_a = np.bincount(T[1][0], T[1][2], n_test) / cnt_a
    sd_a = np.sqrt(np.maximum(np.bincount(T[1][0], T[1][2] ** 2, n_test) / cnt_a - mean_a**2, 0))
    cov = np.column_stack([np.log(cnt_a), mean_a, sd_a])
    part2 = {}
    for a in AXES:
        xa, xb = full[1][a], full[2][a]
        raw = sp(xa, xb)
        ra, rb = rel[1][a], rel[2][a]
        corr = raw / np.sqrt(ra * rb) if ra > 0 and rb > 0 else float("nan")
        m = np.isfinite(xa) & np.isfinite(xb)
        part = float(spearmanr(residuals(xa[m], cov[m]), residuals(xb[m], cov[m]))[0])
        part2[a] = dict(r_raw=raw, rel_A=ra, rel_B=rb, r_corrected=float(corr), r_partial=part)

    fu = {}
    if args.followup:
        # which side-A variable carries the baseline: refit without each one, same distractors
        names = ["count", "mean", "spread", "popularity", "first", "last"][:XA.shape[1]]
        dist = draw_distractors(ident, dec, pools, rng)
        abl = {"none_dropped": float((retrieval_ranks(hat, XBt, ident, dist) == 1).mean())}
        for j, nm in enumerate(names):
            k = [c for c in range(XA.shape[1]) if c != j]
            h = Ridge(alpha=1.0).fit(XA[:n_fit][:, k], XB[:n_fit]).predict(XAt[:, k])
            abl["drop_" + nm] = float((retrieval_ranks(h, XBt, ident, dist) == 1).mean())
        fu["part1_ablation_top1"] = abl
        # null check: 20 fresh draws of the pooled shuffle; ranks must be uniform on 1..40
        nr = []
        for _ in range(20):
            op = np.array([rng.choice(pools[dec[i]][pools[dec[i]] != i]) for i in range(n_test)])
            nr.append(retrieval_ranks(hat, XBt, op, draw_distractors(op, dec, pools, rng)))
        nr = np.concatenate(nr)
        hist = np.bincount(nr, minlength=N_CAND + 1)[1:]
        fu["null_pooled_x20"] = dict(top1=float((nr == 1).mean()), n=int(len(nr)),
                                     chi2_p=float(chisquare(hist)[1]), rank_hist=hist.tolist())
        # part 2: add rating dates (MovieLens) and the other 3 axes as controls
        tcov = np.column_stack([cov, XAt[:, 4:6]]) if XAt.shape[1] >= 6 else cov
        fu["obscurity_era_spearman"] = {f"side_{s}": sp(full[s]["obscurity"], full[s]["era"]) for s in (1, 2)}
        p2 = {}
        for a in AXES:
            xa, xb = full[1][a], full[2][a]
            oa = np.column_stack([full[1][b] for b in AXES if b != a])
            ob = np.column_stack([full[2][b] for b in AXES if b != a])
            m = np.isfinite(xa) & np.isfinite(xb) & np.isfinite(oa).all(1) & np.isfinite(ob).all(1)
            p2[a] = dict(
                r_partial_dates=float(spearmanr(residuals(xa[m], tcov[m]), residuals(xb[m], tcov[m]))[0]),
                r_partial_unique=float(spearmanr(residuals(xa[m], np.column_stack([tcov[m], oa[m]])),
                                                 residuals(xb[m], np.column_stack([tcov[m], ob[m]])))[0]))
        fu["part2_extra"] = p2

    res = dict(dataset=args.dataset, seed=args.seed, n_users_kept=n, n_fit=n_fit, n_test=n_test,
               n_ratings_dropped_no_join=n_dropped, n_ratings_in_neither_side=n_other,
               part1=part1, part2=part2, runtime_seconds=round(time.time() - t0, 1))

    if fu:
        res["followup"] = fu
    if args.selfcheck:
        top1 = part1["shuffled_matched"]["top1"]
        assert 0.01 <= top1 <= 0.05, f"shuffled_matched top1 {top1}"
        assert not set(fi[side == 1]) & set(fi[side == 2]), "sides share a film"
        assert not set(perm[:n_fit]) & set(perm[n_fit:]), "fit and test overlap"
        assert film_count.sum() == fit_row.sum(), "film counts include non-fit rows"
        only_test = np.setdiff1d(fi[test], fi[fit_row])
        assert (film_count[only_test] == 0).all() and np.isnan(film_mean[only_test]).all()
        print("selfcheck ok")
    return res


def show(res):
    print(f"\n{res['dataset']} seed {res['seed']}: kept {res['n_users_kept']:,} users "
          f"(fit {res['n_fit']:,}, test {res['n_test']:,}); dropped {res['n_ratings_dropped_no_join']:,} ratings (no join); "
          f"{res['n_ratings_in_neither_side']:,} ratings in neither side; {res['runtime_seconds']} s\n")
    print("| Condition | top-1 | top-1 95% CI | MRR | MRR 95% CI |\n|---|---|---|---|---|")
    for k, v in res["part1"].items():
        print(f"| {k} | {v['top1']:.4f} | {v['top1_ci'][0]:.4f} to {v['top1_ci'][1]:.4f} | "
              f"{v['mrr']:.4f} | {v['mrr_ci'][0]:.4f} to {v['mrr_ci'][1]:.4f} |")
    print("\n| Axis | r_raw | rel_A | rel_B | r_corrected | r_partial |\n|---|---|---|---|---|---|")
    for k, v in res["part2"].items():
        print(f"| {k} | " + " | ".join(f"{v[c]:.3f}" for c in ("r_raw", "rel_A", "rel_B", "r_corrected", "r_partial")) + " |")
    if "followup" in res:
        f = dict(res["followup"])
        f["null_pooled_x20"] = {k: v for k, v in f["null_pooled_x20"].items() if k != "rank_hist"}
        print("\nfollowup:", json.dumps(f, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["movielens", "letterboxd"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample", type=int)
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--followup", action="store_true", help="ablation, repeated null, extra partial correlations")
    a = ap.parse_args()
    if a.selfcheck and not a.sample:
        a.sample = 1000
    res = run(a)
    show(res)
    if not a.selfcheck:  # a sampled check must not overwrite a real result
        out = DATA / "results"
        out.mkdir(parents=True, exist_ok=True)
        clean = lambda o: None if isinstance(o, float) and np.isnan(o) else o
        (out / f"baseline_{a.dataset}_seed{a.seed}{'_followup' if a.followup else ''}.json").write_text(
            json.dumps(res, indent=2, default=clean).replace("NaN", "null"))
