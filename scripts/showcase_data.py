"""Export the small, real data behind the showcase visuals (rendered elsewhere; no model run).

1. Rotation lock: the Qwen3-1.7B layer-22 key onto the Letterboxd taste space, exactly as in
   llm_key.py (z-score, PCA-64, orthogonal Procrustes on the film training split). For the 8
   most-watched held-out films: taste vectors, layer vectors before the key, after the key, and
   after a key fitted on shuffled pairs (the null). Projected to 3D with a PCA of the 8 taste
   vectors; the real key stays 64-dimensional.
2. Bookshelf: percentile rank of each owned book among the catalogue (adaptations removed),
   for the LLM route, bge-small and popularity, as in personal_library_eval.py.
Output: data/results/showcase_points.json, data/results/showcase_library.json
Run from the repo root: python scripts/showcase_data.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchors_match import core, norm  # noqa: E402
from llm_key import pca_space, top1, zfit  # noqa: E402
from personal_books import (NOT_BOOK, catalogue, catalogue_space, film_space, layer_space,  # noqa: E402
                            liked_slugs, load_dump, owned_mask, read_library)
from plato_curves import candidates, gpu_space  # noqa: E402
from scale_semantic import encode as st_encode  # noqa: E402
from three_routes import prep, ranks, unit  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
HID = DATA / "llm_hidden"
K = 64


def rotation_points(dump):
    items = pd.read_parquet(HID / "items.parquet")
    films = dict(np.load(DATA / "spaces" / "films.npz", allow_pickle=True))
    lb = pd.read_parquet(DATA / "letterboxd_10m" / "train.parquet", columns=["user", "title"])
    fi = pd.Index(films["ids"]).get_indexer(lb["title"])
    lu, fi = lb["user"].to_numpy()[fi >= 0].astype(np.int64), fi[fi >= 0]
    Fp = prep(gpu_space(lu, fi, len(films["ids"]), K)[0])

    kind = items["kind"].to_numpy()
    rng = np.random.default_rng(0)  # same split as llm_key.py: film permutation first, then book
    split = {d: (lambda p: (ix[p[: int(0.8 * len(ix))]], ix[p[int(0.8 * len(ix)):]]))(rng.permutation(len(ix)))
             for d, ix in {"film": np.flatnonzero(kind == "film"), "book": np.flatnonzero(kind == "book")}.items()}
    fit_rows = np.concatenate([split["film"][0], split["book"][0]])
    tr, te = split["film"]
    fidx = np.array([i[0] if "film" in k else 0 for k, i in zip(kind, items["idx"])])
    T = np.zeros((len(items), K), np.float32)
    T[kind == "film"] = Fp[fidx[kind == "film"]]
    T = unit(T)
    pop = np.where(kind == "film", films["pop"][fidx], 0.0).astype(float)

    layers = json.load(open(HID / "Qwen3-1.7B_layers.json"))["layers"]
    H = np.asarray(np.load(HID / "Qwen3-1.7B_title_mean.npy", mmap_mode="r")[:, layers.index(22)], np.float32)
    P = pca_space(zfit(H, fit_rows), fit_rows)
    S = unit(P - P[tr].mean(0))
    R, _ = orthogonal_procrustes(S[tr], T[tr])
    Rn, _ = orthogonal_procrustes(S[np.random.default_rng(7).permutation(tr)], T[tr])
    check = top1(S[te] @ R, T, pop, te)  # must match llm_key.json film_orth (0.526)
    print(f"film 1-of-40 top-1 with this key: {check:.3f}", flush=True)

    # rank of each held-out film's own taste vector among 40 popularity-matched candidates (seed 0)
    cr, cp = candidates(pop[te], np.random.default_rng(0))
    hit = ranks(unit(S[te] @ R) @ T[te].T, cp) == 1
    order = te[np.argsort(-pop[te])][:8]
    is_hit = hit[np.searchsorted(te, order)] if (np.diff(te) > 0).all() else \
        np.array([hit[np.flatnonzero(te == o)[0]] for o in order])
    # constellation of taste regions: k-means on held-out taste vectors, 1 point per cluster mean
    km = KMeans(8, n_init=10, random_state=0).fit(T[te])
    cl = {k: unit(np.stack([X[km.labels_ == c].mean(0) for c in range(8)]))
          for k, X in {"taste": T[te], "before": S[te], "after": S[te] @ R, "null": S[te] @ Rn}.items()}
    Bc = PCA(3, random_state=0).fit(cl["taste"]).components_.T
    match = lambda A: float((np.argmax(A @ cl["taste"].T, 1) == np.arange(8)).mean())
    labels = []
    for c in range(8):
        m = te[km.labels_ == c]
        m = m[np.argsort(-pop[m])][:3]
        labels.append([dump.get(films["ids"][fidx[o]], {}).get("title", films["ids"][fidx[o]]) for o in m])
    clusters = dict(sizes=np.bincount(km.labels_).tolist(), labels=labels,
                    match_after=match(cl["after"]), match_null=match(cl["null"]),
                    cos_after=(cl["after"] * cl["taste"]).sum(1).tolist(), cos_null=(cl["null"] * cl["taste"]).sum(1).tolist(),
                    **{k: unit(v @ Bc).tolist() for k, v in cl.items()})
    print(f"clusters: nearest-centroid match after {clusters['match_after']:.2f}, null {clusters['match_null']:.2f}", flush=True)
    B = PCA(3, random_state=0).fit(T[order]).components_.T
    to3 = lambda X: unit(X @ B)
    names = [f"{dump.get(films['ids'][fidx[o]], {}).get('title', films['ids'][fidx[o]])}" for o in order]
    return dict(check_top1=check, clusters=clusters, names=names, hit=is_hit.tolist(),
                taste=to3(T[order]).tolist(), before=to3(S[order]).tolist(),
                after=to3(S[order] @ R).tolist(), null=to3(S[order] @ Rn).tolist(),
                cos_after=[float(x) for x in (unit(S[order] @ R) * T[order]).sum(1)],
                cos_null=[float(x) for x in (unit(S[order] @ Rn) * T[order]).sum(1)])


def library_points(dump, folder):
    library = read_library(ROOT / "my_taste" / "book_collection.md")
    slugs = liked_slugs(folder, dump)
    cat = catalogue()
    keep = ~np.array([bool(NOT_BOOK.search(t)) for t in cat["titles"]])
    owned = owned_mask(cat, library) & keep
    first = {}
    for j in np.flatnonzero(owned):  # 1 positive per title: the most-read edition
        k = core(cat["titles"][j])
        if k not in first or cat["pop"][j] > cat["pop"][first[k]]:
            first[k] = j
    pos = np.zeros(len(owned), bool)
    pos[list(first.values())] = True
    keep &= ~(owned & ~pos)
    film_titles = {norm(t) for t in pd.read_csv(folder / "watched.csv")["Name"]}
    keep &= ~np.array([core(t) in film_titles for t in cat["titles"]])  # adaptations removed

    space = layer_space()  # cached vectors only: no model is loaded
    Bs, Fs = space(catalogue_space(cat)), space(film_space(slugs, dump, None, None))
    km = KMeans(4, n_init=10, random_state=0).fit(Fs)
    cents = unit(np.stack([Fs[km.labels_ == c].mean(0) for c in range(4)]))
    fb = st_encode("BAAI/bge-small-en-v1.5", [dump[s].get("synopsis") or "-" for s in slugs])
    lp = np.log1p(cat["pop"])
    scores = {"llm": (Bs @ cents.T).max(1),
              "bge": np.load(DATA / "spaces" / "books_bge_desc_all.npy")[cat["idx"]] @ unit(fb.mean(0)),
              "popularity": lp}
    bins = np.zeros(len(lp), int)
    bins[keep] = np.argsort(np.argsort(lp[keep])) * 10 // keep.sum()
    neg = np.flatnonzero(keep & ~pos)
    out = {"positives": int((pos & keep).sum()), "catalogue": int(keep.sum())}
    for name, s in scores.items():
        raw, matched = [], []
        for i in np.flatnonzero(pos & keep):
            raw.append(float((s[neg] < s[i]).mean()))
            nb = neg[bins[neg] == bins[i]]
            matched.append(float((s[nb] < s[i]).mean()))
        out[name] = dict(pct=raw, pct_popmatched=matched, auc=float(np.mean(raw)), auc_popmatched=float(np.mean(matched)))
        print(f"{name}: AUC {np.mean(raw):.3f}, popularity-matched {np.mean(matched):.3f}", flush=True)
    return out


def main():
    dump = load_dump()
    if "--skip-library" not in sys.argv:
        lib = library_points(dump, ROOT / "user_kafka01")
        (DATA / "results" / "showcase_library.json").write_text(json.dumps(lib))
    rot = rotation_points(dump)
    (DATA / "results" / "showcase_points.json").write_text(json.dumps(rot, indent=1))
    print(json.dumps({k: v for k, v in rot.items() if k in ("names", "hit", "cos_after", "cos_null")}, indent=1))


if __name__ == "__main__":
    main()
