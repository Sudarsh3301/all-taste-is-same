"""Item-level cross-domain recommendation: from a user's liked books, rank films.

Same 25,144 users as user_transfer.py. Candidates: the 14,812 films liked by any of them.
Target: all of the user's liked mapped films (books are the only input: cross-domain cold start).
5-fold CV over users (seed 0). Metrics: Recall@20 (denominator min(20, #liked)), NDCG@20.

popularity      number of training users who liked the film
cooc            book -> film co-occurrence among training users, cosine-normalised (user-supervised)
semantic_title  bge-small: mean of book (title + genre path) vs film synopsis
semantic_desc   same, book text adds description + features (first 1,500 characters)
plato           rotation fit on adaptation anchors only, book taste -> film taste
supervised      ridge book taste -> film taste, fit on training users
X+pop           z(X) + lambda * z(log popularity); lambda picked on 2,000 training users
Also reports 1-of-40 user identification for semantic_desc (same protocol as user_transfer.py).
Run from the repo root: python scripts/item_level.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scale_semantic import encode, texts_for  # noqa: E402
from three_routes import load_anchors, prep, ranks, unit  # noqa: E402
from user_transfer import MIN, N_CAND, SEEDS, SRC, movie_map, user_matrix  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
K, LAMBDAS = 20, (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


def topk_metrics(score_fn, users, MF, k=K, batch=1000):
    rec, ndcg = [], []
    disc = 1 / np.log2(np.arange(2, k + 2))
    for s in range(0, len(users), batch):
        u = users[s:s + batch]
        sc = score_fn(u)
        top = np.argpartition(-sc, k, axis=1)[:, :k]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sc, top, 1), axis=1), 1)
        T = MF[u].toarray()
        hit = np.take_along_axis(T, top, 1)
        n_rel = T.sum(1)
        rec.append(hit.sum(1) / np.minimum(k, n_rel))
        ideal = np.array([disc[:int(min(k, r))].sum() for r in n_rel])
        ndcg.append((hit * disc).sum(1) / ideal)
    return np.concatenate(rec), np.concatenate(ndcg)


def row_mean(M, V):
    return unit(np.asarray(M @ V) / np.asarray(M.sum(1)))


def load_all():
    """Users, interaction matrices, text embeddings, taste spaces and the anchor rotation."""
    films = dict(np.load(DATA / "spaces" / "films.npz", allow_pickle=True))
    books = dict(np.load(DATA / "spaces" / "books.npz", allow_pickle=True))
    Fv, Bv = prep(films["vec"]), prep(books["vec"])
    bmap = {a: i for i, a in enumerate(books["ids"])}
    mmap = movie_map(films)
    ub, MB = user_matrix(SRC / "Books.csv", bmap, len(Bv))
    uf, MF = user_matrix(SRC / "Movies_and_TV.csv", mmap, len(Fv))
    nb, nf = np.asarray(MB.sum(1)).ravel(), np.asarray(MF.sum(1)).ravel()
    common = pd.Index(ub[nb >= MIN]).intersection(pd.Index(uf[nf >= MIN]))
    MB = MB[pd.Index(ub).get_indexer(common)]
    MF = MF[pd.Index(uf).get_indexer(common)]
    n = len(common)
    b_items = np.flatnonzero(np.asarray(MB.sum(0)).ravel() > 0)
    f_items = np.flatnonzero(np.asarray(MF.sum(0)).ravel() > 0)
    MB, MF = MB[:, b_items].tocsr(), MF[:, f_items].tocsr()
    print(f"users {n:,}; books {len(b_items):,}; candidate films {len(f_items):,}", flush=True)

    # text
    ft, bt = texts_for(films, books, f_items, b_items)
    desc = pd.read_parquet(DATA / "amazon2023" / "meta_stripped" / "Books_descriptions.parquet")
    desc = desc.set_index("parent_asin")["description"].reindex(books["ids"][b_items]).fillna("").tolist()
    bt_desc = [f"{a} {d}".strip() for a, d in zip(bt, desc)]
    enc = "BAAI/bge-small-en-v1.5"
    cache = DATA / "spaces" / "item_level_text_cache.npz"
    if cache.exists():
        c = np.load(cache)
        fe, be_t, be_d = c["fe"], c["be_t"], c["be_d"]
    else:
        fe, be_t, be_d = encode(enc, ft), encode(enc, bt), encode(enc, bt_desc)
        np.savez(cache, fe=fe, be_t=be_t, be_d=be_d)
    u_t, u_d = row_mean(MB, be_t), row_mean(MB, be_d)

    # taste spaces, rotation from anchors only
    rows = load_anchors(films, books, need_text=False)
    w = [books["pop"][r["b"]] for r in rows]
    Ba = unit(np.stack([(Bv[r["b"]] * ww[:, None]).sum(0) for r, ww in zip(rows, w)]))
    R, _ = orthogonal_procrustes(Ba, Fv[np.array([r["f"] for r in rows])])
    Fc, Bc = Fv[f_items], Bv[b_items]
    u_b = row_mean(MB, Bc)
    u_f = row_mean(MF, Fc)
    return dict(n=n, b_items=b_items, MB=MB, MF=MF, fe=fe, u_t=u_t, u_d=u_d, R=R, Fc=Fc, u_b=u_b, u_f=u_f, f_items=f_items)


def main():
    d = load_all()
    n, MB, MF, fe, u_t, u_d, R, Fc, u_b, u_f, f_items = (d[k] for k in "n, MB, MF, fe, u_t, u_d, R, Fc, u_b, u_f, f_items".split(", "))

    rng = np.random.default_rng(0)
    fold = rng.permutation(n) % 5
    z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)
    res, per_user = {}, {}
    for k in range(5):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        pop = np.log1p(np.asarray(MF[tr].sum(0)).ravel())
        cnt_b = np.asarray(MB[tr].sum(0)).ravel()
        S = (MB[tr].T @ MF[tr]).tocsr()
        S = S.multiply(1 / np.sqrt(np.maximum(cnt_b, 1))[:, None]).multiply(1 / np.sqrt(np.expm1(pop) + 1)[None, :]).tocsr()
        sup = Ridge(alpha=1.0).fit(u_b[tr], u_f[tr])
        base = {
            "popularity": lambda u: np.repeat(pop[None, :], len(u), 0),
            "cooc": lambda u: np.asarray((MB[u] @ S).todense()),
            "semantic_title": lambda u: u_t[u] @ fe.T,
            "semantic_desc": lambda u: u_d[u] @ fe.T,
            "plato": lambda u: unit(u_b[u] @ R) @ Fc.T,
            "supervised": lambda u: unit(sup.predict(u_b[u])) @ Fc.T,
        }
        tune = rng.choice(tr, 2000, replace=False)
        for name, fn in list(base.items()):
            if name == "popularity":
                continue
            best = max(LAMBDAS, key=lambda lam: topk_metrics(
                lambda u, fn=fn, lam=lam: z(fn(u)) + lam * z(np.repeat(pop[None, :], len(u), 0)), tune, MF)[0].mean())
            base[f"{name}+pop"] = (lambda u, fn=fn, lam=best: z(fn(u)) + lam * z(np.repeat(pop[None, :], len(u), 0)))
            res.setdefault(f"{name}+pop_lambda", []).append(best)
        for name, fn in base.items():
            r, g = topk_metrics(fn, te, MF)
            res.setdefault(name, []).append((r.mean(), g.mean()))
            per_user.setdefault(name, np.full(n, np.nan))[te] = r
        print(f"fold {k} done", flush=True)

    out = {}
    print(f"\nItem-level, {n:,} users, {len(f_items):,} candidate films, 5 folds\n")
    print("| Method | Recall@20 | NDCG@20 |\n|---|---|---|")
    for name, v in res.items():
        if name.endswith("_lambda"):
            out[name] = v
            continue
        a = np.array(v)
        out[name] = dict(recall20=float(a[:, 0].mean()), ndcg20=float(a[:, 1].mean()))
        print(f"| {name} | {out[name]['recall20']:.4f} | {out[name]['ndcg20']:.4f} |")
    print("\nlambda per fold:", {k: v for k, v in out.items() if k.endswith("_lambda")})

    # who gains: users split into quintiles by how niche their taste is
    lp = lambda M: np.log1p(np.asarray(M.sum(0)).ravel())
    niche = {"films": -(np.asarray(MF @ lp(MF)[:, None]).ravel() / np.asarray(MF.sum(1)).ravel()),
             "books": -(np.asarray(MB @ lp(MB)[:, None]).ravel() / np.asarray(MB.sum(1)).ravel())}
    show = ["popularity", "supervised", "plato", "semantic_desc", "supervised+pop", "plato+pop", "semantic_desc+pop"]
    out["by_niche_quintile"] = {}
    for basis, v in niche.items():
        q = np.argsort(np.argsort(v)) * 5 // n  # 0 = most mainstream, 4 = most niche
        tab = {m: [float(np.nanmean(per_user[m][q == i])) for i in range(5)] for m in show}
        out["by_niche_quintile"][basis] = tab
        print(f"\nRecall@20 by niche quintile, niche measured on {basis} (Q1 mainstream -> Q5 niche)\n")
        print("| Method | Q1 | Q2 | Q3 | Q4 | Q5 |\n|---|---|---|---|---|---|")
        for m in show:
            print(f"| {m} | " + " | ".join(f"{x:.4f}" for x in tab[m]) + " |")

    # step 1 in the original metric: 1-of-40 user identification with descriptions
    nf_u = np.asarray(MF.sum(1)).ravel()
    dec = np.argsort(np.argsort(nf_u)) * 10 // n
    fu = row_mean(MF, fe)
    ident = {}
    for name, bu in (("semantic_title", u_t), ("semantic_desc", u_d)):
        rk = []
        for seed in SEEDS:
            rr = np.random.default_rng(seed)
            fo = rr.permutation(n) % 5
            for kk in range(5):
                te = np.flatnonzero(fo == kk)
                rr.permutation(len(te))
                m, d = len(te), dec[te]
                cm = np.empty((m, N_CAND), int)
                for i in range(m):
                    others = np.delete(np.arange(m), i)
                    same = others[d[others] == d[i]]
                    cm[i] = [i, *rr.choice(same if len(same) >= N_CAND - 1 else others, N_CAND - 1, replace=False)]
                    rr.choice(others, N_CAND - 1, replace=False)
                rk.append(ranks(bu[te] @ fu[te].T, cm))
        a = np.concatenate(rk)
        ident[name] = dict(top1=float((a == 1).mean()), mrr=float((1 / a).mean()))
        print(f"1-of-40 identification, {name}: top-1 {ident[name]['top1']:.3f}, MRR {ident[name]['mrr']:.3f}")
    out["identification_1of40"] = ident
    (DATA / "results" / "item_level.json").write_text(json.dumps(dict(n_users=n, results=out), indent=2))


if __name__ == "__main__":
    main()
