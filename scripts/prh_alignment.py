"""Map-free alignment tests in the language of the Platonic Representation Hypothesis.

No fitted map between spaces. Mutual kNN (k = 10, local) and linear CKA (global), each against a
shuffled-pairing null (5 draws). Uses only cached arrays.

Films (the 6,000 films of stream_layers.py): Letterboxd taste vectors (behaviour only) against
  Qwen3-1.7B layer 22, Gemma 4 12B layer 40 (both z-score + PCA 128 fitted on these films, no
  labels), genre + year, and log popularity alone; also Qwen vs Gemma. N = 1,000 / 3,000 / 6,000.
Adaptation pairs (1,441 works): book text vs film text (Qwen3-1.7B layer 22, PCA 128) with
  1 shared centre vs per-domain percentile; Amazon book taste vs Letterboxd film taste; and
  book-text -> film-text 1-of-40 retrieval for reference.
Output: data/results/prh_alignment.json
Run from the repo root: python scripts/prh_alignment.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arch_upgrades import aligners  # noqa: E402
from plato_curves import candidates  # noqa: E402
from stream_layers import HID, film_subset, taste_targets  # noqa: E402
from three_routes import prep, ranks, unit  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
K, DIM, NULLS = 10, 128, 5


def t(x):
    return torch.as_tensor(np.asarray(x, np.float32), device=DEV)


def knn(X, k=K):
    X = torch.nn.functional.normalize(X, dim=1) if X.shape[1] > 1 else X
    S = X @ X.T if X.shape[1] > 1 else -(X - X.T).abs()  # 1-D: nearest by absolute difference
    S.fill_diagonal_(-float("inf"))
    return S.topk(k, dim=1).indices


def mknn(A, B, k=K):
    na, nb = knn(A, k), knn(B, k)
    hit = (na[:, :, None] == nb[:, None, :]).any(2).float()
    return float(hit.mean())


def cka(A, B):
    A, B = A - A.mean(0), B - B.mean(0)
    return float((A.T @ B).norm() ** 2 / ((A.T @ A).norm() * (B.T @ B).norm()))


def score(A, B, rng):
    A, B = t(A), t(B)
    obs = dict(mknn=mknn(A, B), cka=cka(A, B))
    nulls = [(mknn(A, B[p]), cka(A, B[p])) for p in (torch.as_tensor(rng.permutation(len(B)), device=DEV) for _ in range(NULLS))]
    obs["mknn_null"] = float(np.mean([x[0] for x in nulls]))
    obs["cka_null"] = float(np.mean([x[1] for x in nulls]))
    return obs


def pca(X, rows=None):
    X = np.asarray(X, np.float32)
    rows = np.arange(len(X)) if rows is None else rows
    mu, sd = X[rows].mean(0), X[rows].std(0) + 1e-6
    p = PCA(DIM, random_state=0).fit((X[rows] - mu) / sd)
    return p.transform((X - mu) / sd)


def main():
    rng = np.random.default_rng(0)
    out = {"k": K, "pca": DIM, "nulls": NULLS}

    # films: behaviour-only taste vs text representations
    items, rows, fit, test = film_subset()
    T, pop = taste_targets(items, rows)
    layers = json.load(open(HID / "Qwen3-1.7B_layers.json"))["layers"]
    Hq = np.load(HID / "Qwen3-1.7B_title_mean.npy", mmap_mode="r")
    Q = pca(Hq[rows, layers.index(22)])
    G = pca(np.load(HID / "gemma-4-12B_films6k_mean_L40.npy"))
    films = dict(np.load(DATA / "spaces" / "films.npz", allow_pickle=True))
    slugs = {films["ids"][items["idx"].iloc[r][0]] for r in rows}
    meta = {}
    with open(DATA / "letterboxd_films" / "full_dump.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            s = d["url"].rstrip("/").rsplit("/", 1)[-1]
            if s in slugs and s not in meta:
                meta[s] = (d.get("genres") or [], d.get("year"))
    fs = [films["ids"][items["idx"].iloc[r][0]] for r in rows]
    genres = sorted({g for s in fs for g in meta.get(s, ([], None))[0]})
    M = np.zeros((len(fs), len(genres) + 1), np.float32)
    for i, s in enumerate(fs):
        g, y = meta.get(s, ([], None))
        M[i, [genres.index(x) for x in g]] = 1
        M[i, -1] = (float(y) - 1990) / 30 if str(y).isdigit() else 0.0
    reps = {"qwen3_1.7b_L22": Q, "gemma4_12b_L40": G, "genre_year": M, "log_popularity": np.log1p(pop)[:, None]}
    films_out = {}
    for n in (1000, 3000, 6000):
        draws = [np.arange(len(rows))] if n == len(rows) else [rng.choice(len(rows), n, replace=False) for _ in range(5)]
        row = {}
        for name, R in list(reps.items()) + [("qwen_vs_gemma", None)]:
            vals = [score(Q[d], G[d], rng) if R is None else score(R[d], T[d], rng) for d in draws]
            row[name] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
        films_out[str(n)] = row
        print(f"films N={n}: " + "; ".join(f"{k} mkNN {v['mknn']:.3f} (null {v['mknn_null']:.3f}) CKA {v['cka']:.3f} (null {v['cka_null']:.3f})"
                                         for k, v in row.items()), flush=True)
    out["films_text_vs_taste"] = films_out

    # adaptation pairs: book vs film, text and behaviour
    kind = items["kind"].to_numpy().astype(str)
    ab, af = np.flatnonzero(kind == "anchor_book"), np.flatnonzero(kind == "anchor_film")
    assert (items["work"].to_numpy()[ab] == items["work"].to_numpy()[af]).all()
    H = np.asarray(Hq[:, layers.index(22)], np.float32)
    isf, isb = np.char.find(kind, "film") >= 0, np.char.find(kind, "book") >= 0
    r0 = np.random.default_rng(0)
    fitr = np.concatenate([ix[r0.permutation(len(ix))[: int(0.8 * len(ix))]]
                           for ix in (np.flatnonzero(kind == "film"), np.flatnonzero(kind == "book"))])
    Ph = pca(H, fitr)
    shared = Ph[fitr].mean(0)
    fb, ff = aligners(Ph, isf, isb, (ab, af))["rank"]
    books = dict(np.load(DATA / "spaces" / "books.npz", allow_pickle=True))
    Fv, Bv = prep(films["vec"]), prep(books["vec"])
    ft = unit(np.stack([Fv[items["idx"].iloc[i][0]] for i in af]))
    bt = unit(np.stack([(Bv[list(items["idx"].iloc[i])] * books["pop"][list(items["idx"].iloc[i])][:, None]).sum(0) for i in ab]))
    fpop = films["pop"][[items["idx"].iloc[i][0] for i in af]].astype(float)
    pairs = {"text_shared_centre": (Ph[ab] - shared, Ph[af] - shared),
             "text_per_domain_percentile": (fb(Ph[ab]), ff(Ph[af])),
             "behaviour_book_taste_vs_film_taste": (bt, ft)}
    anchors_out = {}
    for name, (A, B) in pairs.items():
        s = score(A, B, rng)
        if name.startswith("text"):
            sim = unit(A) @ unit(B).T
            s["retrieval_top1_popmatched"] = float(np.mean([(ranks(sim, candidates(fpop, np.random.default_rng(sd))[1]) == 1).mean() for sd in (0, 1, 2)]))
        anchors_out[name] = s
        print(f"anchors {name}: " + ", ".join(f"{k} {v:.3f}" for k, v in s.items()), flush=True)
    out["adaptation_pairs"] = dict(n=len(ab), **anchors_out)
    (DATA / "results" / "prh_alignment.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
