"""Export 3D point clouds for the showcase films (no model run; cached vectors only).

Concept 1 (two maps): 2,000 held-out films; taste vectors and layer-22 text vectors after the
key (as in showcase_data.py), both projected with 1 PCA-3 fitted on the taste vectors.
Concept 2 (your taste travels): the layer-22 space itself (where the book picks are made: no key):
film items, 30k catalogue books, the user's liked films and owned books. Projection: PCA-3 of the
user's 4 taste-cluster centroids (the view "from the user's taste").
Output: data/results/showcase_3d.npz
Run from the repo root: python scripts/showcase_3d.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchors_match import core, norm  # noqa: E402
from llm_key import pca_space, zfit  # noqa: E402
from personal_books import (NOT_BOOK, catalogue, catalogue_space, film_space, layer_space,  # noqa: E402
                            liked_slugs, load_dump, owned_mask, read_library)
from plato_curves import gpu_space  # noqa: E402
from three_routes import prep, unit  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
HID = DATA / "llm_hidden"
K = 64


def two_maps(dump):
    items = pd.read_parquet(HID / "items.parquet")
    films = dict(np.load(DATA / "spaces" / "films.npz", allow_pickle=True))
    lb = pd.read_parquet(DATA / "letterboxd_10m" / "train.parquet", columns=["user", "title"])
    fi = pd.Index(films["ids"]).get_indexer(lb["title"])
    lu, fi = lb["user"].to_numpy()[fi >= 0].astype(np.int64), fi[fi >= 0]
    Fp = prep(gpu_space(lu, fi, len(films["ids"]), K)[0])
    kind = items["kind"].to_numpy()
    rng = np.random.default_rng(0)  # same split as llm_key.py
    split = {d: (lambda p: (ix[p[: int(0.8 * len(ix))]], ix[p[int(0.8 * len(ix)):]]))(rng.permutation(len(ix)))
             for d, ix in {"film": np.flatnonzero(kind == "film"), "book": np.flatnonzero(kind == "book")}.items()}
    fit_rows = np.concatenate([split["film"][0], split["book"][0]])
    tr, te = split["film"]
    fidx = np.array([i[0] if "film" in k else 0 for k, i in zip(kind, items["idx"])])
    T = np.zeros((len(items), K), np.float32)
    T[kind == "film"] = Fp[fidx[kind == "film"]]
    T = unit(T)
    layers = __import__("json").load(open(HID / "Qwen3-1.7B_layers.json"))["layers"]
    H = np.asarray(np.load(HID / "Qwen3-1.7B_title_mean.npy", mmap_mode="r")[:, layers.index(22)], np.float32)
    P = pca_space(zfit(H, fit_rows), fit_rows)
    S = unit(P - P[tr].mean(0))
    R, _ = orthogonal_procrustes(S[tr], T[tr])
    Rn, _ = orthogonal_procrustes(S[np.random.default_rng(7).permutation(tr)], T[tr])
    B = PCA(3, random_state=0).fit(T[te]).components_.T
    km = KMeans(8, n_init=10, random_state=0).fit(T[te])
    pop = films["pop"][fidx[te]]
    titles = np.array([dump.get(films["ids"][fidx[o]], {}).get("title", films["ids"][fidx[o]]) for o in te])
    return dict(m1_taste=T[te] @ B, m1_text=unit(S[te] @ R) @ B, m1_null=unit(S[te] @ Rn) @ B,
                m1_cluster=km.labels_, m1_pop=pop, m1_title=titles)


def taste_travels(dump, folder):
    library = read_library(ROOT / "my_taste" / "book_collection.md")
    slugs = liked_slugs(folder, dump)
    cat = catalogue()
    keep = ~np.array([bool(NOT_BOOK.search(t)) for t in cat["titles"]])
    owned = owned_mask(cat, library) & keep
    film_titles = {norm(t) for t in pd.read_csv(folder / "watched.csv")["Name"]}
    adapt = np.array([core(t) in film_titles for t in cat["titles"]])
    space = layer_space()
    Bs, Fs = space(catalogue_space(cat)), space(film_space(slugs, dump, None, None))
    items = pd.read_parquet(HID / "items.parquet")
    layers = __import__("json").load(open(HID / "Qwen3-1.7B_layers.json"))["layers"]
    H = np.asarray(np.load(HID / "Qwen3-1.7B_title_mean.npy", mmap_mode="r")[:, layers.index(22)], np.float32)
    Fall = space(H[items["kind"].to_numpy() == "film"])
    km = KMeans(4, n_init=10, random_state=0).fit(Fs)
    cents = unit(np.stack([Fs[km.labels_ == c].mean(0) for c in range(4)]))
    mu = Bs[keep].mean(0)
    B = PCA(3, random_state=0).fit(np.vstack([cents - mu, -(cents - mu)])).components_.T  # centred on books
    score = (Bs @ cents.T).max(1)
    sector = (Bs @ cents.T).argmax(1)  # which of the user's 4 taste clusters is nearest
    return dict(m2_books=(Bs - mu) @ B, m2_films=(Fall - mu) @ B, m2_liked=(Fs - mu) @ B,
                m2_liked_cluster=km.labels_, m2_cents=(cents - mu) @ B, m2_score=score, m2_sector=sector, m2_keep=keep,
                m2_owned=owned, m2_adapt=adapt, m2_pop=cat["pop"], m2_title=np.array(cat["titles"]),
                m2_liked_title=np.array([dump[s].get("title") for s in slugs]))


def main():
    dump = load_dump()
    out = {**two_maps(dump), **taste_travels(dump, ROOT / "user_kafka01")}
    np.savez_compressed(DATA / "results" / "showcase_3d.npz", **out)
    print({k: np.shape(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
