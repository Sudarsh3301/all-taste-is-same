"""Build 2 independently learned taste spaces and text embeddings for their items.

Film space: Letterboxd 10M ratings. Book space: Amazon Books 5-core ratings.
Same recipe on both: binary user-item matrix, columns scaled by popularity^-0.5,
rows L2-normalised, truncated SVD (k=64). Item vector = V * sqrt(S).
Text: films = Letterboxd synopsis with the title removed; books = title + genre path.
Encoder: BAAI/bge-small-en-v1.5 (384-d), on GPU if available.
Output: data/spaces/{films,books}.npz
Run from the repo root: python scripts/taste_spaces.py
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds
from sklearn.preprocessing import normalize

DATA = Path(__file__).resolve().parent.parent / "data"
OUT = DATA / "spaces"
K = 64
MIN_FILM_RATINGS = 20
ENCODER = "BAAI/bge-small-en-v1.5"


def svd_space(users, items):
    u, _ = pd.factorize(users)
    i, ids = pd.factorize(items)
    X = sparse.csr_matrix((np.ones(len(u), np.float32), (u, i)), shape=(u.max() + 1, len(ids)))
    X.data[:] = 1.0  # duplicates -> binary
    pop = np.asarray(X.sum(0)).ravel()
    X = normalize(X @ sparse.diags(1 / np.sqrt(pop)), norm="l2", axis=1)
    _, s, vt = svds(X.astype(np.float64), k=K, random_state=0)
    order = np.argsort(-s)
    vec = (vt[order].T * np.sqrt(s[order])).astype(np.float32)
    return np.asarray(ids), vec, pop.astype(np.float32), s[order]


def encode(texts):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(ENCODER)
    return m.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)


def main():
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    # films
    r = pd.read_parquet(DATA / "letterboxd_10m" / "train.parquet", columns=["user", "title"])
    cnt = r["title"].value_counts()
    r = r[r["title"].isin(cnt[cnt >= MIN_FILM_RATINGS].index)]
    ids, vec, pop, s = svd_space(r["user"].to_numpy(), r["title"].to_numpy())
    syn = {}
    with open(DATA / "letterboxd_films" / "full_dump.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            slug = d["url"].rstrip("/").rsplit("/", 1)[-1]
            if slug not in syn:
                t, txt = d.get("title") or "", d.get("synopsis") or ""
                if t:
                    txt = re.sub(re.escape(t), "", txt, flags=re.I)
                syn[slug] = txt.strip()
    texts = [syn.get(x, "") for x in ids]
    print(f"films: {len(ids):,} items, synopsis non-empty {np.mean([bool(t) for t in texts]):.3f}, "
          f"top singular values {np.round(s[:5], 2)}", flush=True)
    np.savez(OUT / "films.npz", ids=ids, vec=vec, pop=pop, text=encode(texts),
             has_text=np.array([bool(t) for t in texts]))
    # books
    b = pd.read_csv(DATA / "amazon2023" / "benchmark" / "5core" / "rating_only" / "Books.csv",
                    usecols=["user_id", "parent_asin"], engine="pyarrow")
    ids, vec, pop, s = svd_space(b["user_id"].to_numpy(), b["parent_asin"].to_numpy())
    meta = pd.read_parquet(DATA / "amazon2023" / "meta_stripped" / "Books.parquet",
                           columns=["parent_asin", "title", "categories"]).set_index("parent_asin")
    meta = meta.reindex(ids)
    texts = (meta["title"].fillna("") + ". " + meta["categories"].fillna("")).tolist()
    print(f"books: {len(ids):,} items, top singular values {np.round(s[:5], 2)}", flush=True)
    np.savez(OUT / "books.npz", ids=ids, vec=vec, pop=pop, text=encode(texts))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
