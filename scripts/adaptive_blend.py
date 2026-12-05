"""Adaptive blend: pick the blend weights per user group, using input-side signals only.

score = ws * z(semantic) + wm * z(user-fit map) + wp * z(log popularity), ws + wm + wp = 1
Gates (known before recommending):
  book_obscurity  quintile of the mean log popularity of the user's books
  agreement       quintile of corr(user's semantic scores, popularity) over candidate films
Weights (ws, wm, wp) on a 0.05 grid are picked per gate quintile on training users; "global" picks 1 pair for all.
Evaluated per film-niche quintile (target side, evaluation only). Same users and folds as item_level.py.
Run from the repo root: python scripts/adaptive_blend.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item_level import DATA, K, load_all  # noqa: E402
from three_routes import unit  # noqa: E402

GRID = [(a / 20, b / 20, (20 - a - b) / 20) for a in range(21) for b in range(21 - a)]
TUNE = 1000


def z(x):
    return (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)


def recall(score, T, k=K):
    top = np.argpartition(-score, k, axis=1)[:, :k]
    return np.take_along_axis(T, top, 1).sum(1) / np.minimum(k, T.sum(1))


def quintile(v, ref):
    edges = np.quantile(ref, [0.2, 0.4, 0.6, 0.8])
    return np.searchsorted(edges, v)


def main():
    d = load_all()
    n, MB, MF, fe, u_d, Fc, u_b, u_f = (d[k] for k in ("n", "MB", "MF", "fe", "u_d", "Fc", "u_b", "u_f"))
    lp = lambda M: np.log1p(np.asarray(M.sum(0)).ravel())
    book_obs = -(np.asarray(MB @ lp(MB)[:, None]).ravel() / np.asarray(MB.sum(1)).ravel())
    film_niche = -(np.asarray(MF @ lp(MF)[:, None]).ravel() / np.asarray(MF.sum(1)).ravel())
    q_eval = np.argsort(np.argsort(film_niche)) * 5 // n

    rng = np.random.default_rng(0)
    fold = rng.permutation(n) % 5
    methods = ("popularity", "semantic", "global", "adaptive_book_obscurity", "adaptive_agreement")
    per_user = {m: np.full(n, np.nan) for m in methods}
    picked = {m: [] for m in methods[2:]}
    for k in range(5):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        pop = np.log1p(np.asarray(MF[tr].sum(0)).ravel())
        sup = Ridge(alpha=1.0).fit(u_b[tr], u_f[tr])
        zp = (pop - pop.mean()) / pop.std()

        def parts(u):
            sem = u_d[u] @ fe.T
            agree = np.array([np.corrcoef(s, pop)[0, 1] for s in sem])
            return z(sem), z(unit(sup.predict(u_b[u])) @ Fc.T), agree

        def best_weights(u):
            s, m, _ = parts(u)
            T = MF[u].toarray()
            return max(GRID, key=lambda w: recall(w[0] * s + w[1] * m + w[2] * zp, T).mean())

        tune = rng.choice(tr, min(len(tr), 5 * TUNE), replace=False)
        _, _, agree_tune = parts(tune)
        gates = {"adaptive_book_obscurity": (book_obs[tune], None), "adaptive_agreement": (agree_tune, None)}
        weights = {"global": best_weights(tune[:TUNE])}
        for g, (v, _) in gates.items():
            q = quintile(v, v)
            weights[g] = {i: best_weights(tune[q == i][:TUNE]) for i in range(5)}
            gates[g] = (v, np.quantile(v, [0.2, 0.4, 0.6, 0.8]))
        for m in picked:
            picked[m].append(weights[m])

        for s0 in range(0, len(te), 1000):
            u = te[s0:s0 + 1000]
            s, mm, agree = parts(u)
            T = MF[u].toarray()
            per_user["popularity"][u] = recall(np.repeat(zp[None, :], len(u), 0), T)
            per_user["semantic"][u] = recall(s, T)
            ws, wm, wp = weights["global"]
            per_user["global"][u] = recall(ws * s + wm * mm + wp * zp, T)
            for g, v in (("adaptive_book_obscurity", book_obs[u]), ("adaptive_agreement", agree)):
                q = np.searchsorted(gates[g][1], v)
                w = np.array([weights[g][i] for i in q])
                per_user[g][u] = recall(w[:, :1] * s + w[:, 1:2] * mm + w[:, 2:] * zp, T)
        print(f"fold {k} done; global {weights['global']}; agreement {weights['adaptive_agreement']}", flush=True)

    out = {"overall": {m: float(np.nanmean(v)) for m, v in per_user.items()},
           "by_film_niche_quintile": {m: [float(np.nanmean(v[q_eval == i])) for i in range(5)] for m, v in per_user.items()},
           "weights_per_fold": {m: [str(w) for w in ws] for m, ws in picked.items()}}
    (DATA / "results" / "adaptive_blend.json").write_text(json.dumps(out, indent=2))
    print("\n| Method | overall | Q1 | Q2 | Q3 | Q4 | Q5 |\n|---|---|---|---|---|---|---|")
    for m in methods:
        print(f"| {m} | {out['overall'][m]:.4f} | " + " | ".join(f"{x:.4f}" for x in out["by_film_niche_quintile"][m]) + " |")


if __name__ == "__main__":
    main()
