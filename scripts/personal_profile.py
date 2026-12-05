"""Personal taste profile for one Letterboxd export, using the project's tested pieces.

1. Niche position vs the 6,519 users of Letterboxd 10M: obscurity, era, contrarian.
2. Nostalgia drift: old ratings vs blind re-ratings (my_taste/taste_log.csv).
3. Taste through the key: the user's vector in the Letterboxd taste space (GPU SVD, k=64),
   rotated into Qwen3-1.7B layer 22 (mean pooling); nearest unseen films and books there.
4. Books from film taste, semantic route: mean bge-small embedding of the user's film
   synopses vs all Amazon Books (title + genre + description), next to the popularity route.
Output: data/results/personal_<user>.json and docs/research/2026-12-03-<user>-profile.md
Run from the repo root: python scripts/personal_profile.py user_kafka01
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchors_match import norm  # noqa: E402
from llm_key import pca_space, zfit  # noqa: E402
from plato_curves import gpu_space  # noqa: E402
from scale_semantic import encode  # noqa: E402
from three_routes import prep, unit  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODEL, LAYER = "Qwen3-1.7B", 22


def pct_rank(values, x):
    """Share of users with a value below x."""
    return float((np.asarray(values) < x).mean())


def main():
    folder = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "user_kafka01")
    user = folder.name.replace("user_", "")
    watched = pd.read_csv(folder / "watched.csv")
    rated = pd.read_csv(folder / "ratings.csv")

    dump = {}
    with open(DATA / "letterboxd_films" / "full_dump.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            slug = d["url"].rstrip("/").rsplit("/", 1)[-1]
            if slug not in dump:
                dump[slug] = d
    by_key = {}
    for slug, d in dump.items():
        by_key.setdefault((norm(d.get("title")), str(d.get("year"))), slug)
    key = lambda n, y: by_key.get((norm(n), str(int(y)) if pd.notna(y) else ""))
    watched["slug"] = [key(n, y) for n, y in zip(watched["Name"], watched["Year"])]
    rated["slug"] = [key(n, y) for n, y in zip(rated["Name"], rated["Year"])]
    out = {"user": user, "watched": len(watched), "watched_matched": int(watched["slug"].notna().sum()),
           "rated": len(rated)}

    # 1. niche position vs Letterboxd users
    r = pd.read_parquet(DATA / "letterboxd_10m" / "train.parquet", columns=["user", "title", "rating"])
    cnt = r["title"].value_counts()
    fmean = r.groupby("title")["rating"].mean()
    year = {s: float(d["year"]) for s, d in dump.items() if str(d.get("year", "")).isdigit()}
    r["lp"] = np.log1p(r["title"].map(cnt).to_numpy())
    r["yr"] = r["title"].map(year)
    r["dev"] = r["rating"] - r["title"].map(fmean)
    g = r.groupby("user")
    users = pd.DataFrame({"lp": g["lp"].mean(), "yr": g["yr"].mean(), "dev": g["dev"].mean(), "n": g.size()})
    w = watched[watched["slug"].isin(cnt.index)]
    me_lp = float(np.log1p(cnt[w["slug"]]).mean())
    me_yr = float(np.nanmean([year.get(s, np.nan) for s in w["slug"]]))
    rr = rated[rated["slug"].isin(fmean.index)]
    me_dev = float((rr["Rating"].to_numpy() - fmean[rr["slug"]].to_numpy()).mean())
    q_edges = np.quantile(-users["lp"], [0.2, 0.4, 0.6, 0.8])
    out["niche"] = dict(
        obscurity_pct=pct_rank(-users["lp"], -me_lp),
        era_pct_older_than=float((users["yr"] > me_yr).mean()), mean_year=me_yr,
        contrarian=me_dev, contrarian_pct=pct_rank(users["dev"], me_dev),
        n_films_pct=pct_rank(users["n"], len(watched)),
        niche_quintile=int(np.searchsorted(q_edges, -me_lp)) + 1)

    # 2. nostalgia drift
    log_path = ROOT / "my_taste" / "taste_log.csv"
    if log_path.exists():
        t = pd.read_csv(log_path, dtype=str)
        t = t[t["new_rating"].str.match(r"^[0-9.]+$", na=False) & t["old_rating"].str.match(r"^[0-9.]+$", na=False)]
        t = t.drop_duplicates("key", keep="first")
        old, new = t["old_rating"].astype(float), t["new_rating"].astype(float)
        diff = new - old
        t = t.assign(change=diff)
        out["drift"] = dict(n=len(t), mean_change=float(diff.mean()), share_up=float((diff > 0).mean()),
                            share_down=float((diff < 0).mean()), spearman=float(spearmanr(old, new)[0]),
                            biggest=t.reindex(diff.abs().sort_values(ascending=False).index)[
                                ["name", "old_rating", "new_rating"]].head(8).values.tolist(),
                            reviews=t[t["review"].fillna("").str.len() > 0][["name", "new_rating", "review"]].values.tolist())

    # 3. taste through the key
    films = dict(np.load(DATA / "spaces" / "films.npz", allow_pickle=True))
    fid = {s: i for i, s in enumerate(films["ids"])}
    lb = pd.read_parquet(DATA / "letterboxd_10m" / "train.parquet", columns=["user", "title"])
    fi = pd.Index(films["ids"]).get_indexer(lb["title"])
    fvec, _ = gpu_space(lb["user"].to_numpy()[fi >= 0].astype(np.int64), fi[fi >= 0], len(films["ids"]), 64)
    F = prep(fvec)
    rating = dict(zip(rated["slug"], rated["Rating"]))
    mine = [s for s in watched["slug"] if s in fid]
    wts = np.array([max(rating[s] - 2.5, 0.25) if s in rating and pd.notna(rating[s]) else 1.0 for s in mine])
    me = unit((F[[fid[s] for s in mine]] * wts[:, None]).sum(0))
    seen = set(mine)

    items = pd.read_parquet(DATA / "llm_hidden" / "items.parquet")
    layers = json.load(open(DATA / "llm_hidden" / f"{MODEL}_layers.json"))["layers"]
    H = np.load(DATA / "llm_hidden" / f"{MODEL}_title_mean.npy", mmap_mode="r")[:, layers.index(LAYER)]
    kind = items["kind"].to_numpy()
    rng = np.random.default_rng(0)
    fit_rows = []
    for d in ("film", "book"):
        ix = np.flatnonzero(kind == d)
        fit_rows.append(ix[rng.permutation(len(ix))[: int(0.8 * len(ix))]])
    fit_rows = np.concatenate(fit_rows)
    P = pca_space(zfit(np.asarray(H, np.float32), fit_rows), fit_rows)
    S = unit(P - P[fit_rows].mean(0))
    film_rows = np.flatnonzero(np.isin(kind, ["film", "anchor_film"]))
    f_idx = np.array([items["idx"].iloc[i][0] for i in film_rows])
    R, _ = orthogonal_procrustes(S[film_rows], F[f_idx])
    u = me @ R.T  # the user's taste, expressed in the LLM layer
    slug_of = lambda i: films["ids"][i]
    title_of = lambda s: (f"{dump[s].get('title')} ({dump[s].get('year', '')})" if s in dump
                          else s.replace("-", " ").title())  # films missing from the dump: readable slug
    sc = S[film_rows] @ u
    order = [film_rows[j] for j in np.argsort(-sc) if slug_of(f_idx[j]) not in seen][:15]
    out["key_films"] = [title_of(slug_of(items["idx"].iloc[i][0])) for i in order]
    sc_t = F @ me
    out["taste_space_films"] = [title_of(slug_of(i)) for i in np.argsort(-sc_t) if slug_of(i) not in seen][:15]
    book_rows = np.flatnonzero(np.isin(kind, ["book", "anchor_book"]))
    sb = S[book_rows] @ u
    out["key_books"] = [re.split(r"\. By ", items["title_text"].iloc[book_rows[j]])[0][:90] for j in np.argsort(-sb)[:15]]

    # 4. books from film taste, semantic route (all 5-core books)
    books = dict(np.load(DATA / "spaces" / "books.npz", allow_pickle=True))
    cache = DATA / "spaces" / "books_bge_desc_all.npy"
    meta = pd.read_parquet(DATA / "amazon2023" / "meta_stripped" / "Books.parquet",
                           columns=["parent_asin", "title", "categories"]).set_index("parent_asin").reindex(books["ids"])
    if cache.exists():
        be = np.load(cache)
    else:
        desc = pd.read_parquet(DATA / "amazon2023" / "meta_stripped" / "Books_descriptions.parquet").set_index("parent_asin")["description"].reindex(books["ids"]).fillna("")
        texts = (meta["title"].fillna("") + ". " + meta["categories"].fillna("") + " " + desc).tolist()
        be = encode("BAAI/bge-small-en-v1.5", texts)
        np.save(cache, be)
    syn = [(dump[s].get("synopsis") or "") for s in mine]
    fe = encode("BAAI/bge-small-en-v1.5", [x or "-" for x in syn])
    q = unit((fe * wts[:, None]).sum(0))
    s_sem = be @ q
    top = np.argsort(-s_sem)[:15]
    out["semantic_books"] = [str(meta["title"].iloc[i])[:90] for i in top]
    out["semantic_books_popularity_pct"] = [float((books["pop"] < books["pop"][i]).mean()) for i in top]
    pop_top = np.argsort(-books["pop"])[:15]
    out["popular_books"] = [str(meta["title"].iloc[i])[:90] for i in pop_top]

    (DATA / "results" / f"personal_{user}.json").write_text(json.dumps(out, indent=2))
    n = out["niche"]
    lines = [f"# Taste profile: {user} (2026-12-03)", "",
             "Generated by `scripts/personal_profile.py`. Numbers are [measured] on the local data.", "",
             f"Export: {out['watched']} watched films ({out['watched_matched']} matched), {out['rated']} rated.", "",
             "## 1. Niche position among 6,519 Letterboxd users", "",
             "| Measure | Value |", "|---|---|",
             f"| obscurity: share of users more mainstream | {n['obscurity_pct']:.0%} |",
             f"| niche group (1 mainstream - 5 most niche) | Q{n['niche_quintile']} |",
             f"| mean release year of watched films | {n['mean_year']:.0f} |",
             f"| share of users who watch older films on average | {n['era_pct_older_than']:.0%} |",
             f"| contrarian: mean (your rating - crowd mean) | {n['contrarian']:+.2f} |",
             f"| share of users less contrarian (lower) | {n['contrarian_pct']:.0%} |",
             f"| share of users who logged fewer films | {n['n_films_pct']:.0%} |", ""]
    if "drift" in out:
        d = out["drift"]
        lines += ["## 2. Nostalgia drift (blind re-ratings)", "",
                  f"{d['n']} films re-rated. Mean change {d['mean_change']:+.2f} stars; "
                  f"{d['share_up']:.0%} went up, {d['share_down']:.0%} went down; Spearman old vs new {d['spearman']:.2f}.", "",
                  "| Film | Old | New |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in d["biggest"]] + [""]
    lines += ["## 3. Your taste through the key (Letterboxd taste space -> Qwen3-1.7B layer 22)", "",
              "| Unseen films nearest in the taste space | Unseen films nearest through the LLM key |", "|---|---|"]
    lines += [f"| {a} | {b} |" for a, b in zip(out["taste_space_films"], out["key_films"])]
    lines += ["", "Books nearest to your taste in the LLM layer (from the 11,441 extracted books):", ""]
    lines += [f"- {b}" for b in out["key_books"]]
    lines += ["", "## 4. Books from your film taste", "",
              "| Meaning route (your film synopses vs book descriptions) | book popularity percentile | Popularity route |", "|---|---|---|"]
    lines += [f"| {a} | {p:.0%} | {c} |" for a, p, c in zip(out["semantic_books"], out["semantic_books_popularity_pct"], out["popular_books"])]
    (ROOT / "docs" / "research" / f"2026-12-03-{user}-profile.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
