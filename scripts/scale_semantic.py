"""Scale test, semantic route: same user-transfer task, stronger text encoders.

Users, folds, seeds and distractors are identical to user_transfer.py.
Only the encoder for book text (title + genre path) and film text (synopsis, title removed) changes.
Only items liked by the evaluated users are encoded.
Run from the repo root: python scripts/scale_semantic.py
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from three_routes import ranks, unit  # noqa: E402
from user_transfer import MIN, N_CAND, SEEDS, SRC, movie_map, user_matrix  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
ENCODERS = ["BAAI/bge-small-en-v1.5", "google/embeddinggemma-300m", "Qwen/Qwen3-Embedding-0.6B"]


def texts_for(films, books, f_items, b_items):
    syn = {}
    with open(DATA / "letterboxd_films" / "full_dump.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            slug = d["url"].rstrip("/").rsplit("/", 1)[-1]
            if slug not in syn:
                t, txt = d.get("title") or "", d.get("synopsis") or ""
                syn[slug] = (re.sub(re.escape(t), "", txt, flags=re.I) if t else txt).strip()
    ft = [syn.get(films["ids"][i], "") or "-" for i in f_items]
    meta = pd.read_parquet(DATA / "amazon2023" / "meta_stripped" / "Books.parquet",
                           columns=["parent_asin", "title", "categories"]).set_index("parent_asin")
    meta = meta.reindex(books["ids"][b_items])
    bt = (meta["title"].fillna("") + ". " + meta["categories"].fillna("")).tolist()
    return ft, bt


def encode(name, texts):
    import torch
    from sentence_transformers import SentenceTransformer
    dtype = torch.bfloat16 if "gemma" in name.lower() else torch.float16  # Gemma overflows in float16
    m = SentenceTransformer(name, device="cuda", model_kwargs={"torch_dtype": dtype})
    m.max_seq_length = 256
    order = np.argsort([len(t) for t in texts])  # length-sorted batches are faster
    out = m.encode([texts[i] for i in order], batch_size=64, normalize_embeddings=True,
                   show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    emb = np.empty_like(out)
    emb[order] = out
    del m
    torch.cuda.empty_cache()
    return emb


def main():
    films = dict(np.load(DATA / "spaces" / "films.npz", allow_pickle=True))
    books = dict(np.load(DATA / "spaces" / "books.npz", allow_pickle=True))
    bmap = {a: i for i, a in enumerate(books["ids"])}
    mmap = movie_map(films)
    ub, MB = user_matrix(SRC / "Books.csv", bmap, len(books["ids"]))
    uf, MF = user_matrix(SRC / "Movies_and_TV.csv", mmap, len(films["ids"]))
    nb, nf = np.asarray(MB.sum(1)).ravel(), np.asarray(MF.sum(1)).ravel()
    common = pd.Index(ub[nb >= MIN]).intersection(pd.Index(uf[nf >= MIN]))
    MB = MB[pd.Index(ub).get_indexer(common)]
    MF = MF[pd.Index(uf).get_indexer(common)]
    nf = np.asarray(MF.sum(1)).ravel()
    n = len(common)
    b_items = np.flatnonzero(np.asarray(MB.sum(0)).ravel() > 0)
    f_items = np.flatnonzero(np.asarray(MF.sum(0)).ravel() > 0)
    MBs, MFs = MB[:, b_items], MF[:, f_items]
    ft, bt = texts_for(films, books, f_items, b_items)
    print(f"users {n:,}; books to encode {len(bt):,}; films to encode {len(ft):,}", flush=True)
    dec = np.argsort(np.argsort(nf)) * 10 // n

    out_path = DATA / "results" / "scale_semantic.json"
    results = json.loads(out_path.read_text())["encoders"] if out_path.exists() else {}
    for name in (sys.argv[1:] or ENCODERS):
        t0 = time.time()
        try:
            fe, be = encode(name, ft), encode(name, bt)
        except Exception as e:  # noqa: BLE001
            print(f"{name}: failed: {e!r}", flush=True)
            continue
        bu = unit(np.asarray(MBs @ be) / np.asarray(MBs.sum(1)))
        fu = unit(np.asarray(MFs @ fe) / np.asarray(MFs.sum(1)))
        rk = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            fold = rng.permutation(n) % 5
            for k in range(5):
                tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
                rng.permutation(len(te))  # keep the rng stream aligned with user_transfer.py
                m, d = len(te), dec[te]
                cm = np.empty((m, N_CAND), int)
                for i in range(m):
                    others = np.delete(np.arange(m), i)
                    same = others[d[others] == d[i]]
                    cm[i] = [i, *rng.choice(same if len(same) >= N_CAND - 1 else others, N_CAND - 1, replace=False)]
                    rng.choice(others, N_CAND - 1, replace=False)
                rk.append(ranks(bu[te] @ fu[te].T, cm))
        a = np.concatenate(rk)
        results[name] = dict(top1=float((a == 1).mean()), mrr=float((1 / a).mean()),
                             minutes=round((time.time() - t0) / 60, 1))
        print(f"{name}: top-1 {results[name]['top1']:.3f}, MRR {results[name]['mrr']:.3f}, "
              f"{results[name]['minutes']} min", flush=True)
    out_path.write_text(json.dumps(dict(n_users=n, encoders=results), indent=2))


if __name__ == "__main__":
    main()
