"""Taste geometry inside LLM layers: layer search (E1), LLM as hub (E2), convergence (E3).

Inputs: data/llm_hidden/* from llm_hidden.py; taste spaces rebuilt with plato_curves.gpu_space (k=64).
Mapping: z-score each layer dimension, 1 PCA (64) fit on the union of film and book training
items, then orthogonal Procrustes (the "key"); ridge from the full z-scored layer (ceiling).
Metric: 1-of-40 top-1 on held-out items, distractors matched on popularity decile, 3 draws.
Run from the repo root: python scripts/llm_key.py Qwen3-0.6B [Qwen3-1.7B]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plato_curves import candidates, gpu_space  # noqa: E402
from three_routes import prep, ranks, unit  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
HID = DATA / "llm_hidden"
K = 64


def top1(pred, T, pop, test, seeds=(0, 1, 2)):
    s = unit(pred) @ T[test].T
    out = []
    for sd in seeds:
        cr, cp = candidates(pop[test], np.random.default_rng(sd))
        out.append((ranks(s, cp) == 1).mean())
    return float(np.mean(out))


def zfit(X, tr):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    return (X - mu) / sd


def pca_space(X, fit_rows):
    p = PCA(K, random_state=0).fit(X[fit_rows])
    return p.transform(X)


def orth_eval(S, T, pop, tr, te, null=False, rng=None):
    S = unit(S - S[tr].mean(0))
    src = S[tr] if not null else S[rng.permutation(tr)]
    R, _ = orthogonal_procrustes(src, T[tr])
    return top1(S[te] @ R, T, pop, te), R


def ridge_eval(X, T, pop, tr, te):
    m = Ridge(alpha=10.0).fit(X[tr], T[tr])
    return top1(m.predict(X[te]), T, pop, te)


def metadata(items, films_meta, books_meta, pop):
    """genre multi-hot + year + log popularity (films); genre path one-hot + log popularity (books)."""
    feats = []
    for kind, idx in zip(items["kind"], items["idx"]):
        feats.append(films_meta[idx[0]] if "film" in kind else books_meta[idx[0]])
    keys = sorted({k for f in feats for k in f})
    col = {k: j for j, k in enumerate(keys)}
    M = np.zeros((len(feats), len(keys) + 1), np.float32)
    for i, f in enumerate(feats):
        for k, v in f.items():
            M[i, col[k]] = v
    M[:, -1] = np.log1p(pop)
    return M


def main():
    models = sys.argv[1:] or ["Qwen3-0.6B"]
    items = pd.read_parquet(HID / "items.parquet")
    films = dict(np.load(DATA / "spaces" / "films.npz", allow_pickle=True))
    books = dict(np.load(DATA / "spaces" / "books.npz", allow_pickle=True))

    # taste spaces (all users, k = 64), same recipe as plato_curves.py
    lb = pd.read_parquet(DATA / "letterboxd_10m" / "train.parquet", columns=["user", "title"])
    fi = pd.Index(films["ids"]).get_indexer(lb["title"])
    lu, fi = lb["user"].to_numpy()[fi >= 0].astype(np.int64), fi[fi >= 0]
    bk = pd.read_csv(DATA / "amazon2023/benchmark/5core/rating_only/Books.csv", usecols=["user_id", "parent_asin"], engine="pyarrow")
    bi = pd.Index(books["ids"]).get_indexer(bk["parent_asin"])
    bu = pd.factorize(bk["user_id"])[0].astype(np.int64)

    def taste(fvec, bvec):
        Fp, Bp = prep(fvec), prep(bvec)
        T = np.zeros((len(items), K), np.float32)
        for r, (kind, idx) in enumerate(zip(items["kind"], items["idx"])):
            if "film" in kind:
                T[r] = Fp[idx[0]]
            else:
                w = books["pop"][list(idx)]
                T[r] = (Bp[list(idx)] * w[:, None]).sum(0)
        return unit(T)

    fvec, _ = gpu_space(lu, fi, len(films["ids"]), K)
    bvec, _ = gpu_space(bu, bi, len(books["ids"]), K)
    T = taste(fvec, bvec)
    pop = np.array([films["pop"][i[0]] if "film" in k else books["pop"][list(i)].sum()
                    for k, i in zip(items["kind"], items["idx"])], float)

    # metadata features
    fg = {}
    with open(DATA / "letterboxd_films" / "full_dump.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            fg.setdefault(d["url"].rstrip("/").rsplit("/", 1)[-1], (d.get("genres") or [], d.get("year")))
    films_meta = {}
    for i in {x[0] for k, x in zip(items["kind"], items["idx"]) if "film" in k}:
        g, y = fg.get(films["ids"][i], ([], None))
        films_meta[i] = {**{f"fg:{x}": 1.0 for x in g}, "year": (float(y) - 1990) / 30 if str(y).isdigit() else 0.0}
    cats = pd.read_parquet(DATA / "amazon2023/meta_stripped/Books.parquet", columns=["parent_asin", "categories"]).set_index("parent_asin")["categories"]
    books_meta = {}
    for i in {x[0] for k, x in zip(items["kind"], items["idx"]) if "book" in k}:
        c = str(cats.get(books["ids"][i], "") or "").split(" > ")
        books_meta[i] = {f"b1:{c[1] if len(c) > 1 else ''}": 1.0, f"b2:{' > '.join(c[1:3])}": 1.0}
    META = metadata(items, films_meta, books_meta, pop)

    kind = items["kind"].to_numpy()
    dom = {"film": np.flatnonzero(kind == "film"), "book": np.flatnonzero(kind == "book")}
    rng = np.random.default_rng(0)
    split = {d: (lambda p: (ix[p[: int(0.8 * len(ix))]], ix[p[int(0.8 * len(ix)):]]))(rng.permutation(len(ix)))
             for d, ix in dom.items()}
    fit_rows = np.concatenate([split["film"][0], split["book"][0]])

    # residualised taste targets: regress out metadata (genre, year, popularity), fit on training items
    Tres = T.copy()
    for d, (tr, te) in split.items():
        ix = dom[d]
        lr = LinearRegression().fit(META[tr], T[tr])
        Tres[ix] = T[ix] - lr.predict(META[ix])
    Tres = unit(Tres)

    def baseline_block(X, name):
        Xz = zfit(X, fit_rows)
        P = pca_space(Xz, fit_rows) if Xz.shape[1] > K else np.pad(Xz, ((0, 0), (0, K - Xz.shape[1])))
        row = {}
        for d, (tr, te) in split.items():
            row[f"{d}_orth"] = orth_eval(P, T, pop, tr, te)[0]
            row[f"{d}_ridge"] = ridge_eval(Xz, T, pop, tr, te)
            row[f"{d}_orth_resid"] = orth_eval(P, Tres, pop, tr, te)[0]
        print(f"baseline {name}: " + ", ".join(f"{k} {v:.3f}" for k, v in row.items()), flush=True)
        return row

    results = {"baselines": {}, "e1": {}, "e2": {}, "e3": {}}
    results["baselines"]["metadata"] = baseline_block(META, "metadata")
    tf = TfidfVectorizer(max_features=50000, sublinear_tf=True, stop_words="english").fit_transform(items["notitle_text"])
    results["baselines"]["tfidf_svd64"] = baseline_block(TruncatedSVD(K, random_state=0).fit_transform(tf), "tfidf")

    for model in models:
        layers = json.load(open(HID / f"{model}_layers.json"))["layers"]
        for pool in ("mean", "last"):
            for variant in ("title", "notitle"):
                H = np.load(HID / f"{model}_{variant}_{pool}.npy", mmap_mode="r")
                curve = []
                for c, layer in enumerate(layers):
                    X = zfit(np.asarray(H[:, c], np.float32), fit_rows)
                    P = pca_space(X, fit_rows)
                    row = dict(layer=layer)
                    for d, (tr, te) in split.items():
                        row[f"{d}_orth"] = orth_eval(P, T, pop, tr, te)[0]
                        row[f"{d}_null"] = orth_eval(P, T, pop, tr, te, null=True, rng=rng)[0]
                        row[f"{d}_orth_resid"] = orth_eval(P, Tres, pop, tr, te)[0]
                        if pool == "mean":
                            row[f"{d}_ridge"] = ridge_eval(X, T, pop, tr, te)
                    curve.append(row)
                    print(f"{model} {pool} {variant} L{layer}: " + ", ".join(
                        f"{k} {v:.3f}" for k, v in row.items() if k != "layer"), flush=True)
                results["e1"][f"{model}|{pool}|{variant}"] = curve

        # best configuration: mean of film_orth and book_orth on the title variant
        cand_cfg = [(cfg, r) for cfg, cv in results["e1"].items() if cfg.startswith(model) and cfg.endswith("|title") for r in cv]
        cfg, best = max(cand_cfg, key=lambda x: x[1]["film_orth"] + x[1]["book_orth"])
        _, pool, _ = cfg.split("|")
        c = layers.index(best["layer"])
        print(f"{model}: best layer {best['layer']} ({pool} pooling)", flush=True)
        out = {"best_layer": best["layer"], "pool": pool}
        for variant in ("title", "notitle"):
            H = np.load(HID / f"{model}_{variant}_{pool}.npy", mmap_mode="r")
            P = pca_space(zfit(np.asarray(H[:, c], np.float32), fit_rows), fit_rows)
            # by popularity band (quintiles of test items), distractors from the same band
            bands = {}
            for d, (tr, te) in split.items():
                S = unit(P - P[tr].mean(0))
                R, _ = orthogonal_procrustes(S[tr], T[tr])
                q = np.argsort(np.argsort(pop[te])) * 5 // len(te)
                bands[d] = [top1(S[te[q == b]] @ R, T, pop, te[q == b]) for b in range(5)]
            out[f"by_pop_band_{variant}"] = bands
            # fitting-items curve
            curve = {}
            for d, (tr, te) in split.items():
                S = unit(P - P[tr].mean(0))
                for m in (100, 300, 1000, 3000, len(tr)):
                    vals = []
                    for _ in range(5 if m < len(tr) else 1):
                        sub = rng.choice(tr, m, replace=False)
                        R, _ = orthogonal_procrustes(S[sub], T[sub])
                        vals.append(top1(S[te] @ R, T, pop, te, seeds=(0,)))
                    curve[f"{d}_{m}"] = float(np.mean(vals))
            out[f"fit_curve_{variant}"] = curve
            print(f"{model} best layer, {variant}: bands {bands}; fit curve {curve}", flush=True)

        # E2: LLM layer as hub, no anchors used anywhere in the maps
        H = np.load(HID / f"{model}_title_{pool}.npy", mmap_mode="r")
        P = pca_space(zfit(np.asarray(H[:, c], np.float32), fit_rows), fit_rows)
        allf, allb = dom["film"], dom["book"]
        S = unit(P - P[fit_rows].mean(0))
        Rf, _ = orthogonal_procrustes(S[allf], T[allf])
        Rb, _ = orthogonal_procrustes(S[allb], T[allb])
        af, ab = np.flatnonzero(kind == "anchor_film"), np.flatnonzero(kind == "anchor_book")
        assert (items["work"].to_numpy()[af] == items["work"].to_numpy()[ab]).all()
        Bh = T[ab] @ Rb.T @ Rf  # book taste -> layer -> film taste
        Fa, apop = T[af], pop[af]
        res = []
        for sd in (0, 1, 2):
            cr, cp = candidates(apop, np.random.default_rng(sd))
            s = unit(Bh) @ Fa.T
            res.append(((ranks(s, cr) == 1).mean(), (ranks(s, cp) == 1).mean()))
        sem = unit(S[ab]) @ unit(S[af]).T  # the layer itself as a content encoder (title variant)
        sres = [(ranks(sem, candidates(apop, np.random.default_rng(sd))[0]) == 1).mean() for sd in (0, 1, 2)]
        out["e2"] = dict(hub_top1=float(np.mean([r[0] for r in res])), hub_top1_popmatched=float(np.mean([r[1] for r in res])),
                         layer_as_content_encoder_top1=float(np.mean(sres)), n_anchors=len(af),
                         threshold="beats 0.043 and >= 0.10 (direct anchor rotation 0.139)")
        print(f"{model} E2: {out['e2']}", flush=True)
        results["e2"][model] = out

        # E3: users axis at k = 64, split-half ceiling, metadata comparison (films and books)
        e3 = {}
        Xbest = zfit(np.asarray(np.load(HID / f"{model}_title_{pool}.npy", mmap_mode="r")[:, c], np.float32), fit_rows)
        Pbest = pca_space(Xbest, fit_rows)
        Mz = zfit(META, fit_rows)
        Pmeta = np.pad(Mz, ((0, 0), (0, max(0, K - Mz.shape[1]))))[:, :K] if Mz.shape[1] <= K else pca_space(Mz, fit_rows)
        for frac in (0.1, 0.3, 1.0):
            ul = np.random.default_rng(1).random(lu.max() + 1)
            ub = np.random.default_rng(2).random(bu.max() + 1)
            ml, mb = ul[lu] < frac, ub[bu] < frac
            Tf = taste(gpu_space(lu[ml], fi[ml], len(films["ids"]), K)[0], gpu_space(bu[mb], bi[mb], len(books["ids"]), K)[0])
            # split-half: 2 disjoint halves of the sampled users
            h1l, h1b = ml & (ul[lu] < frac / 2), mb & (ub[bu] < frac / 2)
            h2l, h2b = ml & ~h1l, mb & ~h1b
            T1 = taste(gpu_space(lu[h1l], fi[h1l], len(films["ids"]), K)[0], gpu_space(bu[h1b], bi[h1b], len(books["ids"]), K)[0])
            T2 = taste(gpu_space(lu[h2l], fi[h2l], len(films["ids"]), K)[0], gpu_space(bu[h2b], bi[h2b], len(books["ids"]), K)[0])
            row = {}
            for d, (tr, te) in split.items():
                row[f"{d}_llm"] = orth_eval(Pbest, Tf, pop, tr, te)[0]
                row[f"{d}_meta"] = orth_eval(Pmeta, Tf, pop, tr, te)[0]
                row[f"{d}_split_half"] = orth_eval(T1, T2, pop, tr, te)[0]
            e3[str(frac)] = row
            print(f"{model} E3 users {frac:.0%}: " + ", ".join(f"{k} {v:.3f}" for k, v in row.items()), flush=True)
        results["e3"][model] = e3

    (DATA / "results" / "llm_key.json").write_text(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
