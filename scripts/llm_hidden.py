"""Extract per-layer hidden states of Qwen3 models for film and book items.

Items (saved to data/llm_hidden/items.parquet):
  film         10,000 most-rated Letterboxd films with a synopsis, no anchor films
  book         10,000 Amazon Books items, 1,000 per popularity decile, no anchor books
  anchor_film  the adaptation film of each usable anchor work
  anchor_book  the same works; text from the edition with the longest description
Text variants: "title" (title + year / author + text) and "notitle" (title, author removed).
Every text ends with a prompt ("This film is about:"), so 1 forward pass gives both
  mean  masked mean over tokens, first token dropped (attention sink)
  last  hidden state of the final prompt token
Saved for every 2nd layer (2, 4, ..., n). bf16 compute, float16 storage.
Output: data/llm_hidden/<model>_<variant>_{mean,last}.npy, shape [items, layers, hidden]
Run from the repo root: python scripts/llm_hidden.py Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from three_routes import load_anchors  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
OUT = DATA / "llm_hidden"
MAX_TOK = {"film": 128, "book": 192}
PROMPT = {"film": "\nThis film is about:", "book": "\nThis book is about:"}


def strip(text, *names):
    for nm in names:
        if nm and len(nm) > 2:
            text = re.sub(re.escape(nm), "", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def build_items():
    films = dict(np.load(DATA / "spaces" / "films.npz", allow_pickle=True))
    books = dict(np.load(DATA / "spaces" / "books.npz", allow_pickle=True))
    a = pd.read_csv(DATA / "anchors" / "anchors.csv")
    anchor_slugs = set(a["film_slug"])
    anchor_asins = {x for s in a["book_asins"] for x in s.split(";")}

    lb = {}
    with open(DATA / "letterboxd_films" / "full_dump.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            slug = d["url"].rstrip("/").rsplit("/", 1)[-1]
            lb.setdefault(slug, (d.get("title") or "", d.get("year") or "", d.get("synopsis") or ""))
    meta = pd.read_parquet(DATA / "amazon2023" / "meta_stripped" / "Books.parquet",
                           columns=["parent_asin", "title", "store", "categories"]).set_index("parent_asin")
    desc = pd.read_parquet(DATA / "amazon2023" / "meta_stripped" / "Books_descriptions.parquet").set_index("parent_asin")["description"]

    def film_texts(i):
        t, y, s = lb.get(films["ids"][i], ("", "", ""))
        return f"{t} ({y}). {s}".strip(), strip(s, t)

    def book_texts(asin):
        m = meta.loc[asin] if asin in meta.index else None
        title = "" if m is None or pd.isna(m["title"]) else str(m["title"])
        author = "" if m is None or pd.isna(m["store"]) else re.sub(r"\(.*?\)", "", str(m["store"])).strip(" ,")
        cats = "" if m is None or pd.isna(m["categories"]) else str(m["categories"])
        d = str(desc.get(asin, "") or "")
        return f"{title}. By {author}. {cats}. {d}", strip(f"{cats}. {d}", title, author, *author.split(","))

    rows = []
    pop = films["pop"].astype(float)
    cand = [i for i in np.argsort(-pop) if films["has_text"][i] and films["ids"][i] not in anchor_slugs]
    for i in cand[:10000]:
        t1, t0 = film_texts(i)
        rows.append(dict(kind="film", idx=[int(i)], title_text=t1, notitle_text=t0))
    bpop = books["pop"].astype(float)
    ok = np.array([x not in anchor_asins for x in books["ids"]])
    dec = np.full(len(bpop), -1)
    dec[ok] = np.argsort(np.argsort(bpop[ok])) * 10 // ok.sum()
    rng = np.random.default_rng(0)
    for d_ in range(10):
        for i in rng.choice(np.flatnonzero(dec == d_), 1000, replace=False):
            t1, t0 = book_texts(books["ids"][i])
            rows.append(dict(kind="book", idx=[int(i)], title_text=t1, notitle_text=t0))
    for r in load_anchors(films, books, need_text=False):
        t1, t0 = film_texts(r["f"])
        rows.append(dict(kind="anchor_film", idx=[int(r["f"])], title_text=t1, notitle_text=t0, work=r["work"]))
        best = max(r["b"], key=lambda j: len(str(desc.get(books["ids"][j], "") or "")))
        t1, t0 = book_texts(books["ids"][best])
        rows.append(dict(kind="anchor_book", idx=[int(j) for j in r["b"]], title_text=t1, notitle_text=t0, work=r["work"]))
    items = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    items.to_parquet(OUT / "items.parquet", index=False)
    print(items["kind"].value_counts().to_dict(), flush=True)
    return items


@torch.no_grad()
def extract(model_name, items, variant):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    n_layers = model.config.num_hidden_layers
    save = list(range(2, n_layers + 1, 2))
    H = model.config.hidden_size
    seqs = []
    for kind, text in zip(items["kind"], items[f"{variant}_text"]):
        dom = "film" if "film" in kind else "book"
        ids = tok(text, add_special_tokens=False)["input_ids"][:MAX_TOK[dom]]
        seqs.append(ids + tok(PROMPT[dom], add_special_tokens=False)["input_ids"])
    order = np.argsort([len(s) for s in seqs])
    mean = np.zeros((len(seqs), len(save), H), np.float16)
    last = np.zeros((len(seqs), len(save), H), np.float16)
    bs = 32 if H <= 1024 else 16
    t0 = time.time()
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        L = max(len(seqs[i]) for i in idx)
        x = torch.full((len(idx), L), tok.pad_token_id or 0, dtype=torch.long)
        m = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, :len(seqs[i])] = torch.tensor(seqs[i])
            m[r, :len(seqs[i])] = 1
        x, m = x.cuda(), m.cuda()
        hs = model(input_ids=x, attention_mask=m, output_hidden_states=True).hidden_states
        w = m.clone().float()
        w[:, 0] = 0  # drop the first token
        lens = m.sum(1) - 1
        for c, layer in enumerate(save):
            h = hs[layer].float()
            mp = (h * w[:, :, None]).sum(1) / w.sum(1, keepdim=True)
            lt = h[torch.arange(len(idx)), lens]
            mean[idx, c] = mp.cpu().numpy().astype(np.float16)
            last[idx, c] = lt.cpu().numpy().astype(np.float16)
    bad = int((~np.isfinite(mean)).sum() + (~np.isfinite(last)).sum())
    tag = model_name.split("/")[-1]
    np.save(OUT / f"{tag}_{variant}_mean.npy", mean)
    np.save(OUT / f"{tag}_{variant}_last.npy", last)
    json.dump(dict(layers=save, hidden=H), open(OUT / f"{tag}_layers.json", "w"))
    print(f"{tag} {variant}: {len(seqs):,} items, {(time.time() - t0) / 60:.1f} min, non-finite values {bad}", flush=True)
    del model
    torch.cuda.empty_cache()


def main():
    items = pd.read_parquet(OUT / "items.parquet") if (OUT / "items.parquet").exists() else build_items()
    for name in sys.argv[1:] or ["Qwen/Qwen3-0.6B"]:
        for variant in ("title", "notitle"):
            extract(name, items, variant)


if __name__ == "__main__":
    main()
