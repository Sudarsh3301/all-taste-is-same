"""Niche users (Q5): upgrades to the zero-shared-user LLM route, scored on the q5_llm.py sample.

All variants use no user who rated both books and films. Variants:
  base          centroid of the user's book vectors vs film vectors (= q5_llm.py)
  domcenter     each domain centred on its own mean before the cosine (domain-bias correction)
  domwhiten     domcenter + each PCA dimension scaled to unit variance per domain
  multi3        domcenter; k-means (3) over the user's books, score = max over the 3 centroids
  top3          domcenter; score = mean of the 3 highest per-book similarities
  tastemap      domcenter; ridge map film layer -> Letterboxd film taste space (AlphaRec-style,
                fit on film items only, other platform); user and candidates scored in taste space
  dom+taste     z(domcenter) + z(tastemap)
Reference (not recomputed): EASE trained on ~20,000 shared users, Q5 Recall@20 0.0120.
Run from the repo root after q5_llm.py: python scripts/q5_upgrades.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
import personal_books as pb  # noqa: E402
from item_level import load_all, topk_metrics  # noqa: E402
from q5_llm import CACHE, boot  # noqa: E402
from three_routes import prep, unit  # noqa: E402

DATA = pb.DATA


def main():
    d = load_all()
    n, MB, MF, f_items = (d[k] for k in ("n", "MB", "MF", "f_items"))
    lp = np.log1p(np.asarray(MF.sum(0)).ravel())
    niche = -(np.asarray(MF @ lp[:, None]).ravel() / np.asarray(MF.sum(1)).ravel())
    q5 = np.argsort(np.argsort(niche)) * 5 // n == 4
    users = np.flatnonzero(q5)

    # same 10-book sample as q5_llm.py
    rng = np.random.default_rng(0)
    pick = {u: rng.choice(MB[u].indices, min(10, MB[u].nnz), replace=False) for u in users}
    c = np.load(CACHE)
    assert np.array_equal(c["cols"], np.unique(np.concatenate(list(pick.values())))), "rerun q5_llm.py"
    row = {b: i for i, b in enumerate(c["cols"])}

    # layer-22 PCA space without the shared centring (as personal_books.layer_space, minus centre)
    items = pd.read_parquet(DATA / "llm_hidden" / "items.parquet")
    layers = json.load(open(DATA / "llm_hidden" / "Qwen3-1.7B_layers.json"))["layers"]
    H = np.asarray(np.load(DATA / "llm_hidden" / "Qwen3-1.7B_title_mean.npy", mmap_mode="r")[:, layers.index(pb.LAYER)], np.float32)
    kind = items["kind"].to_numpy()
    r0 = np.random.default_rng(0)
    fit_rows = np.concatenate([ix[r0.permutation(len(ix))[: int(0.8 * len(ix))]]
                               for ix in (np.flatnonzero(kind == "film"), np.flatnonzero(kind == "book"))])
    mu, sd = H[fit_rows].mean(0), H[fit_rows].std(0) + 1e-6
    pca = PCA(64, random_state=0).fit((H[fit_rows] - mu) / sd)
    proj = lambda X: pca.transform((X - mu) / sd)
    Ph = proj(H)
    is_film = np.char.find(kind.astype(str), "film") >= 0
    is_book = np.char.find(kind.astype(str), "book") >= 0
    shared_c = Ph[fit_rows].mean(0)
    fm, fs = Ph[is_film].mean(0), Ph[is_film].std(0)
    bm, bs = Ph[is_book].mean(0), Ph[is_book].std(0)

    Braw = proj(c["vecs"])
    films = dict(np.load(DATA / "spaces" / "films.npz", allow_pickle=True))
    dump = pb.load_dump()
    slugs = films["ids"][f_items]
    have = np.array([s in dump for s in slugs])
    Fraw = np.zeros((len(slugs), 64), np.float32)
    Fraw[have] = proj(pb.film_space(list(slugs[have]), dump, None, None))

    spaces = {"base": (unit(Braw - shared_c), unit(Fraw - shared_c)),
              "domcenter": (unit(Braw - bm), unit(Fraw - fm)),
              "domwhiten": (unit((Braw - bm) / bs), unit((Fraw - fm) / fs))}

    # AlphaRec-style map, film items only: film layer vector -> Letterboxd taste vector
    fv = prep(films["vec"])
    fid = items.loc[is_film, "idx"].map(lambda x: x[0]).to_numpy()
    rd = Ridge(alpha=10.0).fit(Ph[is_film] - fm, fv[fid])
    Ft = fv[f_items]  # candidates by their behaviour-learned taste vectors

    def user_vec(B, u):
        return unit(B[[row[b] for b in pick[u]]].mean(0))

    Bd, Fd = spaces["domcenter"]
    U = {name: np.stack([user_vec(B, u) for u in users]) for name, (B, _) in spaces.items()}
    Ut = unit(rd.predict(np.stack([(Braw[[row[b] for b in pick[u]]] - bm).mean(0) for u in users])))
    mask = np.where(have, 0.0, -9.0)[None, :]
    z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)

    def multi(u, B=Bd, F=Fd):
        V = B[[row[b] for b in pick[u]]]
        if len(V) <= 3:
            return (V @ F.T).max(0)
        km = KMeans(3, n_init=3, random_state=0).fit(V)
        return (unit(km.cluster_centers_) @ F.T).max(0)

    def top3(u, B=Bd, F=Fd):
        s = B[[row[b] for b in pick[u]]] @ F.T
        return np.sort(s, 0)[-3:].mean(0)

    Bw, Fw = spaces["domwhiten"]

    pos = {u: i for i, u in enumerate(users)}
    fns = {name: (lambda uu, name=name: U[name][[pos[u] for u in uu]] @ spaces[name][1].T + mask) for name in spaces}
    fns["multi3"] = lambda uu: np.stack([multi(u) for u in uu]) + mask
    fns["top3"] = lambda uu: np.stack([top3(u) for u in uu]) + mask
    fns["whiten+multi3"] = lambda uu: np.stack([multi(u, Bw, Fw) for u in uu]) + mask
    fns["whiten+top3"] = lambda uu: np.stack([top3(u, Bw, Fw) for u in uu]) + mask
    fns["tastemap"] = lambda uu: Ut[[pos[u] for u in uu]] @ Ft.T
    fns["dom+taste"] = lambda uu: z(U["domcenter"][[pos[u] for u in uu]] @ Fd.T) + z(Ut[[pos[u] for u in uu]] @ Ft.T) + mask

    br = np.random.default_rng(1)
    rec, out = {}, {"q5_users": len(users), "ease_reference": 0.0120}
    for name, fn in fns.items():
        rec[name] = topk_metrics(fn, users, MF)[0]
        out[name] = dict(recall20=float(rec[name].mean()), ci95=boot(rec[name], br))
        if name != "base":
            out[name]["minus_base_ci95"] = boot(rec[name] - rec["base"], br)
        print(f"{name}: {out[name]}", flush=True)
    np.savez(DATA / "results" / "q5_upgrades_per_user.npz", users=users, **rec)
    (DATA / "results" / "q5_upgrades.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
