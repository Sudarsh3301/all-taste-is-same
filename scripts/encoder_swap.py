"""Encode the same items with another encoder, for arch_upgrades.py (raw=<npz>).

Encoders (argv[1]):
  emb06b   Qwen3-Embedding-0.6B through sentence-transformers (last-token pooling, as the model
           card specifies)
  qwen06b  Qwen3-0.6B layer 22, same pooling and prompts as personal_books.py (scale check
           against the 1.7B route) Items and rows match arch_upgrades.py: Q5 book sample (q5b), candidate films
(q5f), the 30,000-book catalogue (cat), the user's liked films (mine), the llm_hidden domain
samples (H). Texts match the LLM route; no prompt suffix.
All items are encoded as documents (no query instruction): an instruction on the source side
would need separate domain statistics per test (left out).
Output: data/spaces/raw_<encoder>.npz
Run from the repo root after q5_llm.py: python scripts/encoder_swap.py emb06b|qwen06b
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import personal_books as pb  # noqa: E402
from item_level import load_all  # noqa: E402
from q5_llm import CACHE, book_texts  # noqa: E402

DATA, ROOT = pb.DATA, pb.ROOT
MODEL = "Qwen/Qwen3-Embedding-0.6B"


def main():
    d = load_all()
    b_items, f_items = d["b_items"], d["f_items"]
    cols = np.load(CACHE)["cols"]
    books = dict(np.load(DATA / "spaces" / "books.npz", allow_pickle=True))
    films = dict(np.load(DATA / "spaces" / "films.npz", allow_pickle=True))
    dump = pb.load_dump()
    ftext = lambda s: f"{dump[s].get('title')} ({dump[s].get('year')}). {dump[s].get('synopsis') or ''}"
    slugs = films["ids"][f_items]
    have = np.array([s in dump for s in slugs])
    items = pd.read_parquet(DATA / "llm_hidden" / "items.parquet")
    texts = dict(q5b=book_texts(books["ids"][b_items[cols]]),
                 q5f=[ftext(s) if h else "-" for s, h in zip(slugs, have)],
                 cat=pb.catalogue()["texts"],
                 mine=[ftext(s) for s in pb.liked_slugs(ROOT / "user_kafka01", dump)],
                 H=items["title_text"].tolist())
    which = sys.argv[1] if len(sys.argv) > 1 else "emb06b"
    if which == "emb06b":
        m = SentenceTransformer(MODEL, device="cuda", model_kwargs={"torch_dtype": "float16"})
        m.max_seq_length = 256
        enc = lambda t, dom: m.encode(t, batch_size=32, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    else:
        pb.MODEL = "Qwen/Qwen3-0.6B"
        tok, model = pb.load_encoder()
        enc = lambda t, dom: pb.encode(t, dom, tok, model)
    kind = items["kind"].to_numpy().astype(str)
    doms = dict(q5b=["book"] * len(texts["q5b"]), q5f=["film"] * len(texts["q5f"]), cat=["book"] * len(texts["cat"]),
                mine=["film"] * len(texts["mine"]), H=["film" if "film" in k else "book" for k in kind])
    raw = {}
    for k, t in texts.items():
        raw[k] = enc(t, doms[k])
        print(f"encoded {k}: {len(t):,}", flush=True)
    np.savez(DATA / "spaces" / f"raw_{which}.npz", **raw)
    print("done", flush=True)


if __name__ == "__main__":
    main()
