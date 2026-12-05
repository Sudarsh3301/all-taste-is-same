"""Layer-streamed hidden states: 1 decoder layer at a time is fetched (byte ranges from the Hub, or the local
cache), run on the GPU for all texts, and freed. Full bf16, no quantisation, no CPU offload of the forward pass.

Films only, same text recipe as llm_hidden.py (title text cut at 128 tokens + "\\nThis film is about:", masked
mean pooling with the first token dropped; Gemma gets its BOS first, which that drop removes).
Films: the 2,000 held-out test films of llm_key.py's film split + its first 4,000 fitting films.
At every 2nd layer the text->taste key (z-score, PCA-64, orthogonal Procrustes) is fitted on the 4,000 and
scored on the 2,000 (1-of-40, popularity-matched, 3 draws); the same is done for the stored Qwen3-1.7B layers.
Stops when the score has not improved for 12 layers past half depth, at 85% depth, or if the projected run
exceeds the time limit.
Run from the repo root:
  python scripts/stream_layers.py --verify            (Qwen3-1.7B, 300 films vs stored hidden states)
  python scripts/stream_layers.py google/gemma-4-12B  (the film test)
"""
import json
import sys
import time
from collections import UserDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
from huggingface_hub import get_safetensors_metadata, get_token, hf_hub_url, try_to_load_from_cache
from safetensors import safe_open
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_key import orth_eval, pca_space, zfit  # noqa: E402
from plato_curves import gpu_space  # noqa: E402
from three_routes import prep, unit  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
HID = DATA / "llm_hidden"
K, MAX_TOK, PROMPT = 64, 128, "\nThis film is about:"
DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
LIMIT_MIN, MAX_DEPTH, PATIENCE = 60, 0.85, 12


class Weights:
    """Tensors by name, from the local Hugging Face cache if the file is there, else by HTTP byte range."""

    def __init__(self, rid):
        self.rid, self.s = rid, requests.Session()
        if get_token():
            self.s.headers["Authorization"] = f"Bearer {get_token()}"
        md = get_safetensors_metadata(rid)
        self.where = {t: (f, ti) for f, fm in md.files_metadata.items() for t, ti in fm.tensors.items()}
        self.local = {f: try_to_load_from_cache(rid, f) for f in md.files_metadata}
        self.start = {}

    def _data_start(self, f):
        if f not in self.start:
            r = self.s.get(hf_hub_url(self.rid, f), headers={"Range": "bytes=0-7"}, timeout=60)
            self.start[f] = 8 + int.from_bytes(r.content[:8], "little")
        return self.start[f]

    def _range(self, f, a, b):
        for attempt in range(5):
            try:
                r = self.s.get(hf_hub_url(self.rid, f), headers={"Range": f"bytes={a}-{b - 1}"}, timeout=120)
                if r.status_code == 206 and len(r.content) == b - a:
                    return r.content
            except requests.RequestException:
                pass
            time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"range {a}-{b} of {f} failed")

    def get(self, names):
        out, by_file = {}, {}
        for n in names:
            by_file.setdefault(self.where[n][0], []).append(n)
        for f, ns in by_file.items():
            if isinstance(self.local[f], str):
                with safe_open(self.local[f], "pt") as h:
                    out.update({n: h.get_tensor(n) for n in ns})
                continue
            base = self._data_start(f)
            offs = {n: self.where[n][1].data_offsets for n in ns}
            lo, hi = min(o[0] for o in offs.values()), max(o[1] for o in offs.values())
            spans = [(lo, hi, ns)] if hi - lo <= 1.2 * sum(o[1] - o[0] for o in offs.values()) else \
                [(offs[n][0], offs[n][1], [n]) for n in ns]
            for a, b, group in spans:
                buf = self._range(f, base + a, base + b)
                for n in group:
                    ti = self.where[n][1]
                    raw = bytearray(buf[offs[n][0] - a: offs[n][1] - a])
                    out[n] = torch.frombuffer(raw, dtype=DT[ti.dtype]).reshape(ti.shape)
        return out


class Stream:
    """The text stack on the meta device; layers are materialised on the GPU 1 at a time."""

    def __init__(self, rid):
        cfg = AutoConfig.from_pretrained(rid)
        self.tc = getattr(cfg, "text_config", cfg)
        self.tc._attn_implementation = "sdpa"
        torch.set_default_dtype(torch.bfloat16)  # parameters in bf16, as a normal bf16 load
        with torch.device("meta"):
            self.tm = AutoModel.from_config(self.tc)
        torch.set_default_dtype(torch.float32)
        self.w = Weights(rid)
        emb = next(n for n in self.w.where if n.endswith("embed_tokens.weight") and "vision" not in n and "audio" not in n)
        self.prefix = emb[: -len("embed_tokens.weight")]
        self.n = self.tc.num_hidden_layers
        self.types = list(getattr(self.tc, "layer_types", None) or ["full_attention"] * self.n)
        try:
            self.rotary = type(self.tm.rotary_emb)(config=self.tc, device="cuda")
        except TypeError:  # Qwen3: no device argument
            self.rotary = type(self.tm.rotary_emb)(config=self.tc).to("cuda")
        self.tok = AutoTokenizer.from_pretrained(rid)
        self.emb_name = emb

    def embed(self, ids):
        """Token embeddings (CPU, bf16), with the model's own embedding module and scale."""
        e = self.tm.embed_tokens
        e.to_empty(device="cpu")
        w = self.w.get([self.emb_name])[self.emb_name]
        e.weight.data.copy_(w)
        if hasattr(e, "embed_scale"):  # Gemma: sqrt(hidden_size), as in the model's own __init__
            e.embed_scale.fill_(self.tc.hidden_size ** 0.5)
        with torch.no_grad():
            out = [e(x).to(torch.bfloat16) for x in ids]
        e.to_empty(device="meta")
        return out

    def layer_names(self, i):
        p = f"{self.prefix}layers.{i}."
        return [n for n in self.w.where if n.startswith(p)]

    def load(self, i, tensors):
        lay = self.tm.layers[i]
        lay.to_empty(device="cuda")
        p = f"{self.prefix}layers.{i}."
        lay.load_state_dict({k[len(p):]: v for k, v in tensors.items()}, strict=True)
        return lay

    def ctx(self, h, mask):
        """Masks and rotary embeddings for 1 batch, per layer type, as the model's own forward builds them."""
        pos = torch.arange(h.shape[1], device="cuda")[None]
        kw = dict(config=self.tc, inputs_embeds=h, attention_mask=mask, past_key_values=None, position_ids=pos)
        masks, pe = {}, {}
        for t in set(self.types):
            masks[t] = create_sliding_window_causal_mask(**kw) if t == "sliding_attention" else create_causal_mask(**kw)
            try:
                pe[t] = self.rotary(h, pos, t)
            except TypeError:
                pe[t] = self.rotary(h, pos)
        return pos, masks, pe

    @torch.no_grad()
    def run_layer(self, lay, i, h, mask):
        pos, masks, pe = self.ctx(h, mask)
        t = self.types[i]
        out = lay(h, shared_kv_states=UserDict(), position_embeddings=pe[t], attention_mask=masks[t], position_ids=pos)
        return out[0] if isinstance(out, tuple) else out


def film_subset():
    """llm_key.py's film split (rng seed 0, film permutation drawn first): 2,000 test + first 4,000 fitting films."""
    items = pd.read_parquet(HID / "items.parquet")
    kind = items["kind"].to_numpy()
    f_all = np.flatnonzero(kind == "film")
    p = np.random.default_rng(0).permutation(len(f_all))
    tr, te = f_all[p[: int(0.8 * len(f_all))]], f_all[p[int(0.8 * len(f_all)):]]
    rows = np.concatenate([tr[:4000], te])
    return items, rows, np.arange(4000), np.arange(4000, len(rows))


def taste_targets(items, rows):
    films = dict(np.load(DATA / "spaces" / "films.npz", allow_pickle=True))
    lb = pd.read_parquet(DATA / "letterboxd_10m" / "train.parquet", columns=["user", "title"])
    fi = pd.Index(films["ids"]).get_indexer(lb["title"])
    lu, fi = lb["user"].to_numpy()[fi >= 0].astype(np.int64), fi[fi >= 0]
    Fp = prep(gpu_space(lu, fi, len(films["ids"]), K)[0])
    fidx = np.array([items["idx"].iloc[r][0] for r in rows])
    return unit(Fp[fidx]).astype(np.float32), films["pop"][fidx].astype(float)


def score(X, T, pop, fit, test):
    """The key on 1 layer: z-score and PCA-64 fitted on the fitting films, orthogonal Procrustes, 1-of-40 on test."""
    X = zfit(np.asarray(X, np.float32), fit)
    return orth_eval(pca_space(X, fit), T, pop, fit, test)[0]


def batches(seqs, max_tokens=12000):
    order = np.argsort([len(s) for s in seqs])
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * len(seqs[i]) > max_tokens:
            out.append(cur)
            cur = []
        cur.append(int(i))
    return out + [cur]


@torch.no_grad()
def stream(rid, texts, save_every=2, max_depth=MAX_DEPTH, on_layer=None, limit_min=LIMIT_MIN):
    """Run texts through the model 1 layer at a time; returns {layer: mean-pooled [n, hidden] float32}."""
    t0 = time.time()
    st = Stream(rid)
    bos = [st.tok.bos_token_id] if st.tc.model_type.startswith("gemma") and st.tok.bos_token_id is not None else []
    prompt = st.tok(PROMPT, add_special_tokens=False)["input_ids"]
    seqs = [bos + st.tok(t, add_special_tokens=False)["input_ids"][:MAX_TOK] + prompt for t in texts]
    groups = batches(seqs)
    ids, masks = [], []
    for g in groups:
        L = max(len(seqs[i]) for i in g)
        x = torch.zeros((len(g), L), dtype=torch.long)
        m = torch.zeros((len(g), L), dtype=torch.long)
        for r, i in enumerate(g):
            x[r, : len(seqs[i])] = torch.tensor(seqs[i])
            m[r, : len(seqs[i])] = 1
        ids.append(x)
        masks.append(m)
    n_tok = sum(len(s) for s in seqs)
    print(f"{rid}: {len(seqs):,} texts, {n_tok / 1e6:.2f} M tokens, {len(groups)} batches", flush=True)
    hs = st.embed(ids)
    t_emb = (time.time() - t0) / 60
    print(f"embeddings ready at {t_emb * 60:.0f} s", flush=True)
    last = max(2, int(round(max_depth * st.n)))
    pool = ThreadPoolExecutor(1)
    nxt = pool.submit(st.w.get, st.layer_names(0))
    out = {}
    for i in range(last):
        tl = time.time()
        tensors = nxt.result()
        t_dl = time.time() - tl
        if i + 1 < last:
            nxt = pool.submit(st.w.get, st.layer_names(i + 1))
        lay = st.load(i, tensors)
        del tensors
        tc = time.time()
        for b in range(len(hs)):
            h = st.run_layer(lay, i, hs[b].cuda(non_blocking=True), masks[b].cuda())
            hs[b] = h.to("cpu", torch.bfloat16)
        torch.cuda.synchronize()
        lay.to_empty(device="meta")
        torch.cuda.empty_cache()
        t_c = time.time() - tc
        layer = i + 1  # hidden_states index: output of decoder layer i
        if layer % save_every == 0:
            pooled = np.zeros((len(seqs), st.tc.hidden_size), np.float32)
            for g, h, m in zip(groups, hs, masks):
                w = m.clone().float()
                w[:, 0] = 0
                pooled[g] = ((h.float() * w[:, :, None]).sum(1) / w.sum(1, keepdim=True)).numpy()
            out[layer] = pooled
        el = (time.time() - t0) / 60
        proj = t_emb + (el - t_emb) / (i + 1) * last
        print(f"layer {layer:>2}/{st.n}: wait {t_dl:5.1f} s, compute {t_c:5.1f} s, elapsed {el:5.1f} min, "
              f"projected {proj:5.1f} min", flush=True)
        if i == 1 and proj > limit_min:
            print(f"STOP: projected {proj:.0f} min > {limit_min} min limit", flush=True)
            break
        if layer in out and on_layer is not None and on_layer(layer, out[layer], st.n) == "stop":
            break
    pool.shutdown(cancel_futures=True)
    return out, st.n


def verify():
    """Qwen3-1.7B through the streamer vs the stored llm_hidden.py states (same items, same recipe)."""
    items, rows, _, _ = film_subset()
    sub = rows[:300]
    texts = items["title_text"].iloc[sub].astype(str).tolist()
    out, _ = stream("Qwen/Qwen3-1.7B", texts, save_every=2, max_depth=22 / 28, limit_min=10)
    layers = json.load(open(HID / "Qwen3-1.7B_layers.json"))["layers"]
    H = np.load(HID / "Qwen3-1.7B_title_mean.npy", mmap_mode="r")
    for layer in (2, 12, 22):
        ref = np.asarray(H[sub, layers.index(layer)], np.float32)
        cos = (unit(out[layer]) * unit(ref)).sum(1)
        print(f"VERIFY layer {layer}: cosine to stored states min {cos.min():.4f}, mean {cos.mean():.5f}", flush=True)


def main():
    if "--verify" in sys.argv:
        return verify()
    rid = next(a for a in sys.argv[1:] if not a.startswith("--"))
    tag = rid.split("/")[-1]
    items, rows, fit, test = film_subset()
    T, pop = taste_targets(items, rows)
    layers = json.load(open(HID / "Qwen3-1.7B_layers.json"))["layers"]
    H = np.load(HID / "Qwen3-1.7B_title_mean.npy", mmap_mode="r")
    base = {l: score(H[rows, c], T, pop, fit, test) for c, l in enumerate(layers)}
    bl = max(base, key=base.get)
    print(f"Qwen3-1.7B on the same 6,000 films: best layer {bl} ({bl / 28:.0%} depth) = {base[bl]:.3f}", flush=True)
    res = {"films_fit": len(fit), "films_test": len(test), "qwen3_1.7b": {str(k): v for k, v in base.items()}, tag: {}}
    best = [0.0, 0]

    def on_layer(layer, X, n):
        s = score(X, T, pop, fit, test)
        res[tag][str(layer)] = s
        if s > best[0]:
            best[:] = [s, layer]
        print(f"   {tag} layer {layer} ({layer / n:.0%} depth): key {s:.3f} | best {best[0]:.3f} at {best[1]} "
              f"| Qwen3-1.7B best {base[bl]:.3f}", flush=True)
        (DATA / "results" / f"stream_{tag}.json").write_text(json.dumps(res, indent=1))
        if layer / n >= 0.5 and layer - best[1] >= PATIENCE:
            print(f"STOP: no gain for {PATIENCE} layers", flush=True)
            return "stop"

    texts = items["title_text"].iloc[rows].astype(str).tolist()
    t0 = time.time()
    out, n = stream(rid, texts, on_layer=on_layer)
    res["minutes"] = (time.time() - t0) / 60
    res["best"] = {"layer": best[1], "depth": best[1] / n, "key": best[0]}
    (DATA / "results" / f"stream_{tag}.json").write_text(json.dumps(res, indent=1))
    np.save(HID / f"{tag}_films6k_mean_L{best[1]}.npy", out[best[1]].astype(np.float16))
    print(f"DONE {tag}: best layer {best[1]} ({best[1] / n:.0%}) key {best[0]:.3f} vs Qwen3-1.7B {base[bl]:.3f}; "
          f"{res['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
