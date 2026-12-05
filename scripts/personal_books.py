"""Book recommendations from film taste, through the Qwen3-1.7B layer-22 content space.

- Taste from liked films only: rated >= 4 in ratings.csv, overridden by blind re-ratings
  in my_taste/taste_log.csv (dropped below 4 -> removed; raised to >= 4 -> added).
- Liked films are clustered (k-means) so 1 average does not blur several tastes.
- Films and books are encoded the same way as llm_hidden.py (text + prompt, masked mean
  pooling without the first token) at layer 22 (pre-norm), then mapped with the same
  z-score + PCA-64 fitted on the extracted items: the space that scored 0.492 on adaptations.
- Catalogue: the 30,000 most-read Amazon 5-core books with a description of >= 200 characters.
- Books the user already owns (my_taste/book_collection.md, if present) are left out.
- Ranking: z(cluster similarity) + 0.3 x z(log popularity): popularity filters obscure
  genre fiction without flattening the clusters; picks per cluster with maximal marginal relevance.
- Film encodings are cached per film, so clusters are stable across runs.
Output: docs/research/2026-12-03-<user>-books.md, data/results/personal_books_<user>.json
Run from the repo root: python scripts/personal_books.py user_kafka01
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anchors_match import core, norm  # noqa: E402
from three_routes import unit  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODEL, LAYER, N_BOOKS, K_CLUSTERS, PICKS = "Qwen/Qwen3-1.7B", 22, 30000, 4, 6
# a 1:1 mix ranks the whole library best (AUC) but fills every top-6 with the same bestsellers
POP_WEIGHT = 0.3
MAX_TOK = {"film": 128, "book": 192}
PROMPT = {"film": "\nThis film is about:", "book": "\nThis book is about:"}
NOT_BOOK = re.compile(r"Blu-ray|DVD|Digital Copy|VHS", re.I)


def load_dump():
    dump = {}
    with open(DATA / "letterboxd_films" / "full_dump.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            dump.setdefault(d["url"].rstrip("/").rsplit("/", 1)[-1], d)
    return dump


def liked_slugs(folder, dump):
    by_key = {}
    for slug, d in dump.items():
        by_key.setdefault((norm(d.get("title")), str(d.get("year"))), slug)
    rated = pd.read_csv(folder / "ratings.csv")
    liked = {(r.Name, int(r.Year)) for r in rated.itertuples() if r.Rating >= 4 and pd.notna(r.Year)}
    log = ROOT / "my_taste" / "taste_log.csv"
    if log.exists():
        t = pd.read_csv(log, dtype=str)
        t = t[t["new_rating"].str.match(r"^[0-9.]+$", na=False)].drop_duplicates("key", keep="last")
        for r in t.itertuples():
            (liked.add if float(r.new_rating) >= 4 else liked.discard)((r.name, int(r.year)))
    slugs = [by_key.get((norm(n), str(y))) for n, y in liked]
    return [s for s in slugs if s in dump]


def catalogue():
    """Most-read books with a real description; returns book-space indices, texts, titles, authors."""
    books = dict(np.load(DATA / "spaces" / "books.npz", allow_pickle=True))
    meta = pd.read_parquet(DATA / "amazon2023/meta_stripped/Books.parquet",
                           columns=["parent_asin", "title", "store", "categories"]).set_index("parent_asin")
    desc = pd.read_parquet(DATA / "amazon2023/meta_stripped/Books_descriptions.parquet").set_index("parent_asin")["description"]
    cat = []
    for i in np.argsort(-books["pop"]):
        a = books["ids"][i]
        if len(str(desc.get(a, "") or "")) >= 200 and a in meta.index:
            cat.append(i)
        if len(cat) == N_BOOKS:
            break
    texts, titles, authors = [], [], []
    for i in cat:
        m = meta.loc[books["ids"][i]]
        author = re.sub(r"\(.*?\)|Format:.*$", "", str(m["store"] or "")).strip(" ,")
        author = re.sub(r"\s*,\s*", ", ", author)
        texts.append(f"{m['title']}. By {author}. {m['categories'] or ''}. {desc.get(books['ids'][i], '')}")
        titles.append(str(m["title"]))
        authors.append(author)
    return dict(idx=np.array(cat), texts=texts, titles=titles, authors=authors, pop=books["pop"][cat])


def load_encoder():
    """Qwen3-1.7B cut after layer 22, final norm removed (= hidden_states[22] of the full model)."""
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.layers = model.layers[:LAYER]
    model.norm = torch.nn.Identity()
    return tok, model.cuda().eval()


@torch.no_grad()
def encode(texts, doms, tok, model, bs=16):
    seqs = [tok(t, add_special_tokens=False)["input_ids"][:MAX_TOK[d]] + tok(PROMPT[d], add_special_tokens=False)["input_ids"]
            for t, d in zip(texts, doms)]
    order = np.argsort([len(s) for s in seqs])
    out = np.zeros((len(seqs), model.config.hidden_size), np.float32)
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        L = max(len(seqs[i]) for i in idx)
        x = torch.zeros((len(idx), L), dtype=torch.long)
        m = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            x[r, :len(seqs[i])] = torch.tensor(seqs[i])
            m[r, :len(seqs[i])] = 1
        h = model(input_ids=x.cuda(), attention_mask=m.cuda()).last_hidden_state.float()
        w = m.cuda().float()
        w[:, 0] = 0
        out[idx] = ((h * w[:, :, None]).sum(1) / w.sum(1, keepdim=True)).cpu().numpy()
        if b % (bs * 200) == 0:
            print(f"  encoded {b:,}/{len(order):,}", flush=True)
    return out


def layer_space():
    """The z-score + PCA-64 of layer 22, fitted on the extracted items (as in llm_key.py)."""
    items = pd.read_parquet(DATA / "llm_hidden" / "items.parquet")
    layers = json.load(open(DATA / "llm_hidden" / "Qwen3-1.7B_layers.json"))["layers"]
    H = np.asarray(np.load(DATA / "llm_hidden" / "Qwen3-1.7B_title_mean.npy", mmap_mode="r")[:, layers.index(LAYER)], np.float32)
    kind = items["kind"].to_numpy()
    rng = np.random.default_rng(0)
    fit_rows = np.concatenate([ix[rng.permutation(len(ix))[: int(0.8 * len(ix))]]
                               for ix in (np.flatnonzero(kind == "film"), np.flatnonzero(kind == "book"))])
    mu, sd = H[fit_rows].mean(0), H[fit_rows].std(0) + 1e-6
    pca = PCA(64, random_state=0).fit((H[fit_rows] - mu) / sd)
    center = pca.transform((H[fit_rows] - mu) / sd).mean(0)
    return lambda X: unit(pca.transform((X - mu) / sd) - center)


def catalogue_space(cat, tok=None, model=None):
    cache = DATA / "spaces" / f"books_qwen17b_L{LAYER}_top{N_BOOKS}.npy"
    if cache.exists():
        return np.load(cache)
    B = encode(cat["texts"], ["book"] * len(cat["texts"]), tok, model)
    np.save(cache, B)
    return B


def film_space(slugs, dump, tok, model):
    cache = DATA / "spaces" / f"films_qwen17b_L{LAYER}_cache.npz"
    known = dict(np.load(cache, allow_pickle=True)) if cache.exists() else {}
    known = dict(zip(known.get("slugs", []), known.get("vecs", [])))
    new = [s for s in slugs if s not in known]
    if new:
        texts = [f"{dump[s].get('title')} ({dump[s].get('year')}). {dump[s].get('synopsis') or ''}" for s in new]
        known.update(zip(new, encode(texts, ["film"] * len(texts), tok, model)))
        np.savez(cache, slugs=np.array(list(known)), vecs=np.stack(list(known.values())))
    return np.stack([known[s] for s in slugs])


def read_library(path):
    """Lines like '12. Title — Author' -> list of (title, author)."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*\d+\.\s+(.*?)(?:\s+—\s+(.*))?$", line)
        if m:
            out.append((re.sub(r"\s*\(\d+ copies\)", "", m.group(1)).strip(), (m.group(2) or "").strip()))
    return out


def owned_mask(cat, library):
    """Catalogue items whose core title matches a library title (and author surname, if given)."""
    lib = {}
    for t, a in library:
        if not core(t):  # titles in non-Latin script normalise to "" and would match anything
            continue
        lib.setdefault(core(t), []).append(norm(a).split(" ")[-1] if a else "")
    mask = np.zeros(len(cat["titles"]), bool)
    for j, (t, a) in enumerate(zip(cat["titles"], cat["authors"])):
        surnames = lib.get(core(t))
        if surnames is not None and any(s == "" or s in norm(a) for s in surnames):
            mask[j] = True
    return mask


def mmr(cands, scores, vecs, k, lam=0.7):
    chosen = []
    while len(chosen) < k and len(chosen) < len(cands):
        best, best_v = None, -1e9
        for j, c in enumerate(cands):
            if c in chosen:
                continue
            red = max((float(vecs[c] @ vecs[x]) for x in chosen), default=0.0)
            v = lam * scores[j] - (1 - lam) * red
            if v > best_v:
                best, best_v = c, v
        chosen.append(best)
    return chosen


def main():
    folder = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "user_kafka01")
    user = folder.name.replace("user_", "")
    dump = load_dump()
    slugs = liked_slugs(folder, dump)
    print(f"liked films with text: {len(slugs)}", flush=True)
    cat = catalogue()
    tok, model = load_encoder()
    space = layer_space()
    Bs = space(catalogue_space(cat, tok, model))
    Fs = space(film_space(slugs, dump, tok, model))
    exclude = np.array([bool(NOT_BOOK.search(t)) for t in cat["titles"]])
    lib_path = ROOT / "my_taste" / "book_collection.md"
    owned = owned_mask(cat, read_library(lib_path)) if lib_path.exists() else np.zeros(len(exclude), bool)
    exclude |= owned

    lp = np.log1p(cat["pop"])
    km = KMeans(K_CLUSTERS, n_init=10, random_state=0).fit(Fs)
    out = {"user": user, "liked_films": len(slugs), "owned_in_catalogue": int(owned.sum()), "clusters": []}
    lines = [f"# Book picks from film taste: {user} (2026-12-03)", "",
             f"Generated by `scripts/personal_books.py`. {len(slugs)} liked films (4-5 stars after re-rating), "
             f"{K_CLUSTERS} taste clusters, Qwen3-1.7B layer {LAYER} content space blended with popularity, catalogue: "
             f"{len(cat['titles']):,} most-read Amazon books with a description; "
             f"{int(owned.sum())} catalogue entries matching books you own are left out.", ""]
    for c in range(K_CLUSTERS):
        members = np.flatnonzero(km.labels_ == c)
        centroid = unit(Fs[members].mean(0))
        core_f = members[np.argsort(-(Fs[members] @ centroid))][:6]
        sim = Bs @ centroid
        sc = (sim - sim.mean()) / sim.std() + POP_WEIGHT * (lp - lp.mean()) / lp.std()
        sc[exclude] = -99
        top = np.argsort(-sc)[:200]
        pick = mmr(list(top), sc[top], Bs, PICKS)
        films = [f"{dump[slugs[i]].get('title')} ({dump[slugs[i]].get('year')})" for i in core_f]
        picks = [(cat["titles"][j], cat["authors"][j]) for j in pick]
        out["clusters"].append(dict(size=int(len(members)), films=films, books=picks))
        lines += [f"## Cluster {c + 1} ({len(members)} films)", "", "Core films: " + "; ".join(films), "",
                  "| Book | Author |", "|---|---|"] + [f"| {a} | {b} |" for a, b in picks] + [""]
    (DATA / "results" / f"personal_books_{user}.json").write_text(json.dumps(out, indent=2))
    (ROOT / "docs" / "research" / f"2026-12-03-{user}-books.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
