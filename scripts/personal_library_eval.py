"""Check film-to-book picks against the user's real book library.

Question: does the user's film taste rank the books he owns above other books?
Catalogue: the 30,000 described books of personal_books.py. Positives: catalogue entries
that match a book in my_taste/book_collection.md (owned; treated as read/liked).
Routes, all from liked films only (4-5 stars after re-rating):
  llm_clusters   max over 4 k-means centroids, Qwen3-1.7B layer-22 space
  llm_mean       1 centroid, same space
  bge_mean       1 centroid, bge-small (film synopses vs book title + genre + description)
  popularity     log number of Amazon ratings
  llm+pop        z(llm_clusters) + z(popularity)
Adaptation control: a second pass drops every catalogue book whose core title equals the
title of a film the user watched (a film and its source book share the story).
Metrics: AUC (owned vs not owned), popularity-matched AUC (within popularity deciles),
recall of owned books in the top 100 / 500. 95% CI by bootstrap over owned books.
Run from the repo root: python scripts/personal_library_eval.py user_kafka01
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchors_match import core, norm  # noqa: E402
from personal_books import (DATA, NOT_BOOK, ROOT, catalogue, catalogue_space, film_space, layer_space,  # noqa: E402
                            liked_slugs, load_dump, load_encoder, owned_mask, read_library)
from scale_semantic import encode as st_encode  # noqa: E402
from three_routes import unit  # noqa: E402


def auc(score, pos, rng, matched_bins=None, n_boot=500):
    def one(p_idx):
        neg = np.flatnonzero(~pos)
        if matched_bins is None:
            s_neg = np.sort(score[neg])
            return np.mean([np.searchsorted(s_neg, score[i]) / len(s_neg) for i in p_idx])
        vals = []
        for i in p_idx:
            nb = neg[matched_bins[neg] == matched_bins[i]]
            vals.append((score[nb] < score[i]).mean())
        return float(np.mean(vals))
    p = np.flatnonzero(pos)
    point = one(p)
    boots = [one(rng.choice(p, len(p))) for _ in range(n_boot if matched_bins is None else 100)]
    return float(point), [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def main():
    folder = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "user_kafka01")
    user = folder.name.replace("user_", "")
    library = read_library(ROOT / "my_taste" / "book_collection.md")
    dump = load_dump()
    slugs = liked_slugs(folder, dump)
    cat = catalogue()
    keep = ~np.array([bool(NOT_BOOK.search(t)) for t in cat["titles"]])

    # coverage: how many library books exist anywhere in the Amazon 5-core Books data
    books = dict(np.load(DATA / "spaces" / "books.npz", allow_pickle=True))
    meta = pd.read_parquet(DATA / "amazon2023/meta_stripped/Books.parquet", columns=["parent_asin", "title", "store"])
    all_cores = {}
    for t, s in zip(meta["title"].fillna(""), meta["store"].fillna("")):
        all_cores.setdefault(core(t), []).append(norm(s))
    anywhere = sum(1 for t, a in library if core(t) and core(t) in all_cores and
                   (not a or any(norm(a).split(" ")[-1] in s for s in all_cores[core(t)])))
    owned = owned_mask(cat, library) & keep
    # 1 positive per library title (several editions can match): keep the most-read edition
    first = {}
    for j in np.flatnonzero(owned):
        k = core(cat["titles"][j])
        if k not in first or cat["pop"][j] > cat["pop"][first[k]]:
            first[k] = j
    pos = np.zeros(len(owned), bool)
    pos[list(first.values())] = True
    dup = owned & ~pos  # other editions of owned books: leave out of negatives too
    keep &= ~dup
    print(f"library {len(library)}; found anywhere in Amazon 5-core {anywhere}; "
          f"in the 30k catalogue {int(pos.sum())} titles", flush=True)

    tok, model = load_encoder()
    space = layer_space()
    Bs = space(catalogue_space(cat, tok, model))
    Fs = space(film_space(slugs, dump, tok, model))
    km = KMeans(4, n_init=10, random_state=0).fit(Fs)
    cents = unit(np.stack([Fs[km.labels_ == c].mean(0) for c in range(4)]))
    bge_all = np.load(DATA / "spaces" / "books_bge_desc_all.npy")
    Bb = bge_all[cat["idx"]]
    fb = st_encode("BAAI/bge-small-en-v1.5", [dump[s].get("synopsis") or "-" for s in slugs])

    lp = np.log1p(cat["pop"])
    z = lambda x: (x - x[keep].mean()) / (x[keep].std() + 1e-9)
    llm_c = (Bs @ cents.T).max(1)
    scores = {
        "llm_clusters": llm_c,
        "llm_mean": Bs @ unit(Fs.mean(0)),
        "bge_mean": Bb @ unit(fb.mean(0)),
        "popularity": lp,
        "llm+pop": z(llm_c) + z(lp),
    }
    watched = pd.read_csv(folder / "watched.csv")
    film_titles = {norm(t) for t in watched["Name"]}
    adapt = np.array([core(t) in film_titles for t in cat["titles"]])
    passes = {"all": keep, "no_adaptations": keep & ~adapt}
    res, lines = {}, []
    for pname, kp in passes.items():
      rng = np.random.default_rng(0)
      bins = np.zeros(len(lp), int)
      bins[kp] = np.argsort(np.argsort(lp[kp])) * 10 // kp.sum()
      lines.append(f"| **{pname}** ({int(pos[kp].sum())} owned of {int(kp.sum()):,}) | | | | |")
      for name, s in scores.items():
        s = s[kp]
        p = pos[kp]
        a, ci = auc(s, p, rng)
        am, cim = auc(s, p, rng, matched_bins=bins[kp])
        order = np.argsort(-s)
        r100 = float(p[order[:100]].sum() / p.sum())
        r500 = float(p[order[:500]].sum() / p.sum())
        res[f"{pname}|{name}"] = dict(auc=a, auc_ci=ci, auc_popmatched=am, auc_popmatched_ci=cim, recall100=r100, recall500=r500)
        lines.append(f"| {name} | {a:.3f} ({ci[0]:.3f}-{ci[1]:.3f}) | {am:.3f} ({cim[0]:.3f}-{cim[1]:.3f}) | {r100:.3f} | {r500:.3f} |")
    hits = {}
    for name in ("llm_clusters", "llm+pop"):
        s = np.where(passes["no_adaptations"], scores[name], -1e9)
        hits[name] = [cat["titles"][j] for j in np.argsort(-s)[:500] if pos[j]][:20]
    out = dict(user=user, library=len(library), found_anywhere=anywhere, positives=int(pos.sum()),
               catalogue=int(keep.sum()), liked_films=len(slugs), routes=res, owned_in_top500=hits)
    (DATA / "results" / f"library_eval_{user}.json").write_text(json.dumps(out, indent=2))
    print(f"\npositives {int(pos.sum())} of {int(keep.sum()):,} catalogue books; chance AUC 0.5\n")
    print("| Route | AUC (95% CI) | AUC popularity-matched (95% CI) | recall@100 | recall@500 |\n|---|---|---|---|---|")
    print("\n".join(lines))
    print("\nowned books in the top 500:", json.dumps(hits, indent=1))


if __name__ == "__main__":
    main()
