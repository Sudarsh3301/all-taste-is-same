"""User as 1 text query vs user as the mean of item vectors (Qwen3-1.7B layer 22).

Query: "A reader loved these books: T1; T2; ..." + "Films this reader would love are about:"
(library test: the user's liked film titles -> books). The query is a third domain: its
alignment statistics come from synthetic queries built from random item sets of the domain
samples (no user data). Then PCA 128 + per-domain alignment (rank, diag), as arch_upgrades.py.
Compared paired with the mean-of-items route at the same settings.
Run from the repo root after q5_llm.py: python scripts/text_query.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
import personal_books as pb  # noqa: E402
from anchors_match import core  # noqa: E402
from arch_upgrades import aligners  # noqa: E402
from item_level import load_all, topk_metrics  # noqa: E402
from personal_library_eval import auc  # noqa: E402
from q5_llm import CACHE, boot  # noqa: E402
from three_routes import unit  # noqa: E402

DATA, ROOT = pb.DATA, pb.ROOT
pb.MAX_TOK.update(q_film=320, q_book=900)
pb.PROMPT.update(q_film="\nFilms this reader would love are about:", q_book="\nBooks this viewer would love are about:")
DIM, N_SYN = 128, 2000


def main():
    d = load_all()
    n, MB, MF, f_items, b_items = (d[k] for k in ("n", "MB", "MF", "f_items", "b_items"))
    lp = np.log1p(np.asarray(MF.sum(0)).ravel())
    niche = -(np.asarray(MF @ lp[:, None]).ravel() / np.asarray(MF.sum(1)).ravel())
    users = np.flatnonzero(np.argsort(np.argsort(niche)) * 5 // n == 4)
    rng = np.random.default_rng(0)
    pick = {u: rng.choice(MB[u].indices, min(10, MB[u].nnz), replace=False) for u in users}
    c = np.load(CACHE)
    assert np.array_equal(c["cols"], np.unique(np.concatenate(list(pick.values())))), "rerun q5_llm.py"
    row = {b: i for i, b in enumerate(c["cols"])}
    books = dict(np.load(DATA / "spaces" / "books.npz", allow_pickle=True))
    films = dict(np.load(DATA / "spaces" / "films.npz", allow_pickle=True))
    btitle = pd.read_parquet(DATA / "amazon2023/meta_stripped/Books.parquet", columns=["parent_asin", "title"]).set_index("parent_asin")["title"]
    dump = pb.load_dump()
    ft = lambda s: f"{dump[s].get('title')} ({dump[s].get('year')})"
    bq = lambda ids: "A reader loved these books: " + "; ".join(str(btitle.get(a, "")) for a in ids) + "."
    fq = lambda sl: "A viewer loved these films: " + "; ".join(ft(s) for s in sl) + "."

    items = pd.read_parquet(DATA / "llm_hidden" / "items.parquet")
    kind = items["kind"].to_numpy().astype(str)
    hb, hf = np.flatnonzero(kind == "book"), np.flatnonzero(kind == "film")
    my = pb.liked_slugs(ROOT / "user_kafka01", dump)
    sr = np.random.default_rng(2)
    syn_b = [books["ids"][[items["idx"][i][0] for i in sr.choice(hb, 10, replace=False)]] for _ in range(N_SYN)]
    syn_f = [films["ids"][[items["idx"][i][0] for i in sr.choice(hf, len(my), replace=False)]] for _ in range(500)]
    syn_f = [[s for s in sl if s in dump] for sl in syn_f]

    tok, model = pb.load_encoder()
    q5_q = [bq(books["ids"][b_items[pick[u]]]) for u in users]
    Q = pb.encode(q5_q + [bq(x) for x in syn_b], ["q_film"] * (len(q5_q) + N_SYN), tok, model)
    L = pb.encode([fq(my)] + [fq(x) for x in syn_f], ["q_book"] * (1 + len(syn_f)), tok, model)
    np.savez(DATA / "spaces" / "text_query_cache.npz", Q=Q, L=L)
    del model

    # same PCA and domain samples as arch_upgrades.py
    layers = json.load(open(DATA / "llm_hidden" / "Qwen3-1.7B_layers.json"))["layers"]
    H = np.asarray(np.load(DATA / "llm_hidden" / "Qwen3-1.7B_title_mean.npy", mmap_mode="r")[:, layers.index(pb.LAYER)], np.float32)
    isf, isb = np.char.find(kind, "film") >= 0, np.char.find(kind, "book") >= 0
    ab, af = np.flatnonzero(kind == "anchor_book"), np.flatnonzero(kind == "anchor_film")
    r0 = np.random.default_rng(0)
    fit = np.concatenate([ix[r0.permutation(len(ix))[: int(0.8 * len(ix))]] for ix in (hf, hb)])
    mu, sd = H[fit].mean(0), H[fit].std(0) + 1e-6
    pca = PCA(DIM, random_state=0).fit((H[fit] - mu) / sd)
    proj = lambda X: pca.transform((X - mu) / sd)
    Ph = proj(H)
    al = aligners(Ph, isf, isb, (ab, af))
    # query domain: fit the same aligners with the synthetic queries in the "book" slot
    Pq5, Plib = proj(Q), proj(L)
    syn_q5, syn_lib = Pq5[len(users):], Plib[1:]

    sl = films["ids"][f_items]
    have = np.array([s in dump for s in sl])
    F = np.zeros((len(sl), H.shape[1]), np.float32)
    F[have] = pb.film_space(list(sl[have]), dump, None, None)
    PF, PB = proj(F), proj(c["vecs"])
    mask = np.where(have, 0.0, -9.0)[None, :]
    pos_u = {u: i for i, u in enumerate(users)}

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
    PC = proj(pb.catalogue_space(cat))
    fc = dict(np.load(DATA / "spaces" / f"films_qwen17b_L{pb.LAYER}_cache.npz", allow_pickle=True))
    fcm = dict(zip(fc["slugs"], fc["vecs"]))
    PM = proj(np.stack([fcm[s] for s in my]))

    br = np.random.default_rng(1)
    out = {}
    for name in ("rank", "diag"):
        fb, ff = al[name]
        # query alignment = the chosen method fitted on the synthetic queries
        qfit = aligners(np.vstack([syn_q5, Ph]), np.r_[np.zeros(len(syn_q5), bool), isf],
                        np.r_[np.ones(len(syn_q5), bool), np.zeros(len(Ph), bool)], (ab + len(syn_q5), af + len(syn_q5)))[name][0]
        lfit = aligners(np.vstack([syn_lib, Ph]), np.r_[np.zeros(len(syn_lib), bool), isf],
                        np.r_[np.ones(len(syn_lib), bool), np.zeros(len(Ph), bool)], (ab + len(syn_lib), af + len(syn_lib)))[name][0]
        Fq = unit(ff(PF))
        Uq = unit(qfit(Pq5[: len(users)]))
        Bq = unit(fb(PB))
        Um = np.stack([unit(Bq[[row[b] for b in pick[u]]].mean(0)) for u in users])
        rq = topk_metrics(lambda uu: Uq[[pos_u[u] for u in uu]] @ Fq.T + mask, users, MF)[0]
        rm = topk_metrics(lambda uu: Um[[pos_u[u] for u in uu]] @ Fq.T + mask, users, MF)[0]
        Bc = unit(fb(PC))
        res = dict(q5_query=float(rq.mean()), q5_mean=float(rm.mean()), q5_query_minus_mean_ci95=boot(rq - rm, br))
        for lab, s in (("library_query", Bc @ unit(lfit(Plib[:1]))[0]), ("library_mean", Bc @ unit(unit(ff(PM)).mean(0)))):
            res[lab] = auc(s[keep], pos[keep], np.random.default_rng(0))[0]
            res[lab + "_popmatched"] = auc(s[keep], pos[keep], np.random.default_rng(0), matched_bins=bins[keep])[0]
        res["library_query_random_profiles"] = float(np.mean(
            [auc((Bc @ unit(lfit(syn_lib[i: i + 1]))[0])[keep], pos[keep], np.random.default_rng(0), n_boot=1)[0] for i in range(30)]))
        out[f"{name}@{DIM}"] = res
        print(name, json.dumps(res), flush=True)
    (DATA / "results" / "text_query.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
