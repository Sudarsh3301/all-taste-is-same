"""Architecture upgrades for the zero-shared-user taste route, tested on 2 data sets.

Route: Qwen3-1.7B layer 22 (mean-pooled) -> PCA -> per-domain alignment -> user = mean of liked
items -> cosine with candidates. No user data is used to fit anything. Domain statistics come
from the llm_hidden item samples (10,000 films, 10,000 books, plus the adaptation anchors).
Alignment variants:
  diag      per-domain centre + per-dimension scale (current best)
  rank      per-domain quantile -> normal scores per dimension (the thesis rule: position
            relative to what the category offers, as a percentile)
  coral     per-domain full-covariance whitening (ZCA; CORAL, arXiv 1511.05547)
  abtt2     per-domain centre, remove the top 2 principal directions, then diag scale
            (all-but-the-top, arXiv 1702.01417)
  cca16/32  coral, then the top 16/32 directions shared by books and films, found by CCA on the
            1,436 adaptation anchors (shared dispositions; content pairs only, no users)
Each at PCA 64 and 128 where it applies.
Tests: (1) Q5 niche users, Recall@20 (q5_llm.py sample; EASE reference 0.0120, popularity 0.0060);
(2) the user's own library: AUC of owned books, popularity-matched AUC, and the mean AUC of
30 random film-fan profiles.
Run from the repo root after q5_llm.py: python scripts/arch_upgrades.py [PCA dims, default 64 128] [raw=<npz from encoder_swap.py>]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import personal_books as pb  # noqa: E402
from anchors_match import core  # noqa: E402
from item_level import load_all, topk_metrics  # noqa: E402
from personal_library_eval import auc  # noqa: E402
from q5_llm import CACHE, boot  # noqa: E402
from three_routes import unit  # noqa: E402

DATA, ROOT = pb.DATA, pb.ROOT


def inv_sqrt(C, eps=1e-3):
    w, V = np.linalg.eigh(C + eps * np.eye(len(C)))
    return V @ np.diag(w ** -0.5) @ V.T


def aligners(Ph, isf, isb, anchors):
    """Return {name: (book_fn, film_fn)} acting on PCA-space vectors."""
    Fd, Bd = Ph[isf], Ph[isb]
    fm, bm, fs, bs = Fd.mean(0), Bd.mean(0), Fd.std(0), Bd.std(0)
    out = {"diag": (lambda X: (X - bm) / bs, lambda X: (X - fm) / fs)}
    qb = QuantileTransformer(n_quantiles=1000, output_distribution="normal").fit(Bd)
    qf = QuantileTransformer(n_quantiles=1000, output_distribution="normal").fit(Fd)
    out["rank"] = (qb.transform, qf.transform)
    Wb, Wf = inv_sqrt(np.cov(Bd.T)), inv_sqrt(np.cov(Fd.T))
    cb, cf = (lambda X: (X - bm) @ Wb), (lambda X: (X - fm) @ Wf)
    out["coral"] = (cb, cf)

    def abtt(D, m, k=2):
        V = PCA(k).fit(D - m).components_
        r = (D - m) - (D - m) @ V.T @ V
        s = r.std(0) + 1e-6
        return lambda X: ((X - m) - (X - m) @ V.T @ V) / s
    out["abtt2"] = (abtt(Bd, bm), abtt(Fd, fm))
    ab, af = anchors
    Xb, Xf = cb(Ph[ab]), cf(Ph[af])
    Xb, Xf = Xb - Xb.mean(0), Xf - Xf.mean(0)
    U, S, Vt = np.linalg.svd(Xb.T @ Xf / len(ab))
    for k in (16, 32):
        out[f"cca{k}"] = ((lambda X, k=k: cb(X) @ U[:, :k]), (lambda X, k=k: cf(X) @ Vt.T[:, :k]))
    return out


def main():
    # data set 1: Q5 niche users (same sample as q5_llm.py)
    d = load_all()
    n, MB, MF, f_items = (d[k] for k in ("n", "MB", "MF", "f_items"))
    lp = np.log1p(np.asarray(MF.sum(0)).ravel())
    niche = -(np.asarray(MF @ lp[:, None]).ravel() / np.asarray(MF.sum(1)).ravel())
    users = np.flatnonzero(np.argsort(np.argsort(niche)) * 5 // n == 4)
    rng = np.random.default_rng(0)
    pick = {u: rng.choice(MB[u].indices, min(10, MB[u].nnz), replace=False) for u in users}
    c = np.load(CACHE)
    assert np.array_equal(c["cols"], np.unique(np.concatenate(list(pick.values())))), "rerun q5_llm.py"
    row = {b: i for i, b in enumerate(c["cols"])}
    rows = [[row[b] for b in pick[u]] for u in users]
    films = dict(np.load(DATA / "spaces" / "films.npz", allow_pickle=True))
    dump = pb.load_dump()
    slugs = films["ids"][f_items]
    have = np.array([s in dump for s in slugs])
    q5_films = np.zeros((len(slugs), c["vecs"].shape[1]), np.float32)
    q5_films[have] = pb.film_space(list(slugs[have]), dump, None, None)
    mask = np.where(have, 0.0, -9.0)[None, :]

    # data set 2: the user's own library
    cat = pb.catalogue()
    keep = ~np.array([bool(pb.NOT_BOOK.search(t)) for t in cat["titles"]])
    owned = pb.owned_mask(cat, pb.read_library(ROOT / "my_taste" / "book_collection.md")) & keep
    first = {}
    for j in np.flatnonzero(owned):
        k = core(cat["titles"][j])
        if k not in first or cat["pop"][j] > cat["pop"][first[k]]:
            first[k] = j
    pos = np.zeros(len(owned), bool)
    pos[list(first.values())] = True
    keep &= ~(owned & ~pos)
    clp = np.log1p(cat["pop"])
    bins = np.zeros(len(clp), int)
    bins[keep] = np.argsort(np.argsort(clp[keep])) * 10 // keep.sum()
    cat_raw = pb.catalogue_space(cat)
    fc = dict(np.load(DATA / "spaces" / f"films_qwen17b_L{pb.LAYER}_cache.npz", allow_pickle=True))
    fcm = dict(zip(fc["slugs"], fc["vecs"]))
    my_films = np.stack([fcm[s] for s in pb.liked_slugs(ROOT / "user_kafka01", dump)])

    # domain samples
    items = pd.read_parquet(DATA / "llm_hidden" / "items.parquet")
    layers = json.load(open(DATA / "llm_hidden" / "Qwen3-1.7B_layers.json"))["layers"]
    H = np.asarray(np.load(DATA / "llm_hidden" / "Qwen3-1.7B_title_mean.npy", mmap_mode="r")[:, layers.index(pb.LAYER)], np.float32)
    kind = items["kind"].to_numpy().astype(str)
    isf, isb = np.char.find(kind, "film") >= 0, np.char.find(kind, "book") >= 0
    ab, af = np.flatnonzero(kind == "anchor_book"), np.flatnonzero(kind == "anchor_film")
    assert (items["work"].to_numpy()[ab] == items["work"].to_numpy()[af]).all()
    r0 = np.random.default_rng(0)
    fit = np.concatenate([ix[r0.permutation(len(ix))[: int(0.8 * len(ix))]]
                          for ix in (np.flatnonzero(kind == "film"), np.flatnonzero(kind == "book"))])
    mu, sd = H[fit].mean(0), H[fit].std(0) + 1e-6
    rand_idx = [np.random.default_rng(s).choice(np.flatnonzero(kind == "film"), len(my_films), replace=False) for s in range(30)]

    args = [a for a in sys.argv[1:] if not a.startswith("raw=")]
    raw = [a[4:] for a in sys.argv[1:] if a.startswith("raw=")]
    q5b_raw = c["vecs"]
    if raw:  # another encoder: arrays with keys q5b, q5f, cat, mine, H, same rows as here
        R = np.load(raw[0])
        q5b_raw, q5_films, cat_raw, my_films, H = R["q5b"], R["q5f"], R["cat"], R["mine"], R["H"]
        mu, sd = H[fit].mean(0), H[fit].std(0) + 1e-6
    br = np.random.default_rng(1)
    results, base_rec = {}, None
    dims = [int(x) for x in args] or [64, 128]
    for dim in dims:
        pca = PCA(dim, random_state=0).fit((H[fit] - mu) / sd)
        proj = lambda X: pca.transform((X - mu) / sd)
        Ph = proj(H)
        al = aligners(Ph, isf, isb, (ab, af))
        if dim == 64:
            sc = Ph[fit].mean(0)
            al = {"naive": (lambda X: X - sc, lambda X: X - sc), **al}
        P = dict(q5b=proj(q5b_raw), q5f=proj(q5_films), cat=proj(cat_raw), mine=proj(my_films), H=Ph)
        for name, (fb, ff) in al.items():
            if dim != 64 and name.startswith("cca"):
                continue
            key = f"{name}@{dim}"
            Bq, Fq = unit(fb(P["q5b"])), unit(ff(P["q5f"]))
            U = np.stack([unit(Bq[r].mean(0)) for r in rows])
            pos_u = {u: i for i, u in enumerate(users)}
            rec = topk_metrics(lambda uu: U[[pos_u[u] for u in uu]] @ Fq.T + mask, users, MF)[0]
            if base_rec is None:
                base_rec = rec
            Bc = unit(fb(P["cat"]))
            s = Bc @ unit(unit(ff(P["mine"])).mean(0))
            a, ci = auc(s[keep], pos[keep], np.random.default_rng(0))
            am, _ = auc(s[keep], pos[keep], np.random.default_rng(0), matched_bins=bins[keep])
            rnd = np.mean([auc((Bc @ unit(unit(ff(P["H"][i])).mean(0)))[keep], pos[keep], np.random.default_rng(0), n_boot=1)[0]
                           for i in rand_idx])
            results[key] = dict(q5_recall20=float(rec.mean()), q5_ci95=boot(rec, br), rec=rec,
                                library_auc=a, library_auc_ci=ci, library_auc_popmatched=am, random_profile_auc=float(rnd))
            print(f"{key:10s} Q5 {rec.mean():.4f} ({results[key]['q5_ci95'][0]:.4f}-{results[key]['q5_ci95'][1]:.4f})  "
                  f"library AUC {a:.3f} popmatched {am:.3f} random {rnd:.3f}", flush=True)
    for key, r in results.items():
        r["q5_minus_first_ci95"] = boot(r.pop("rec") - base_rec, br)
    print(json.dumps({k: v["q5_minus_first_ci95"] for k, v in results.items()}, indent=1))
    (DATA / "results" / f"arch_upgrades{''.join('_' + Path(a).stem for a in raw)}{'_' + '_'.join(args) if args else ''}.json").write_text(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
