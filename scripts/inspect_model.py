"""Print a Hub model's text config and weight-name layout, and measure range-download speed.
Run: python scripts/inspect_model.py google/gemma-4-12B"""
import json
import re
import sys
import time
from collections import Counter

import requests
import transformers
from huggingface_hub import get_token, hf_hub_download, hf_hub_url

rid = sys.argv[1] if len(sys.argv) > 1 else "google/gemma-4-12B"
print("transformers", transformers.__version__)
cfg = json.load(open(hf_hub_download(rid, "config.json")))
tc = cfg.get("text_config", cfg)
keys = ["model_type", "num_hidden_layers", "hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim",
        "intermediate_size", "sliding_window", "num_kv_shared_layers", "hidden_size_per_layer_input",
        "vocab_size_per_layer_input", "final_logit_softcapping", "tie_word_embeddings", "attention_k_eq_v"]
print("top model_type:", cfg.get("model_type"), "| architectures:", cfg.get("architectures"))
print({k: tc.get(k) for k in keys if k in tc})
lt = tc.get("layer_types")
if lt:
    print("layer_types:", Counter(lt), "first 12:", lt[:12])
print("other text_config keys:", sorted(set(tc) - set(keys) - {"layer_types"}))
from huggingface_hub import get_safetensors_metadata  # noqa: E402

md = get_safetensors_metadata(rid)
idx = {t: f for f, fm in md.files_metadata.items() for t in fm.tensors}
groups = Counter(re.sub(r"\.\d+\.", ".N.", k).rsplit(".", 2)[0] for k in idx)
print("weight groups:", len(idx), "tensors")
for g, n in sorted(groups.items()):
    if "vision" not in g and "audio" not in g:
        print(f"  {g}  x{n}")
print("layer-0 tensors:", sorted(k for k in idx if re.search(r"layers\.0\.", k) and "vision" not in k and "audio" not in k))
print("files:", sorted(set(idx.values())))
try:
    import importlib
    for mod in ("gemma4", "gemma4_unified"):
        try:
            g4 = importlib.import_module(f"transformers.models.{mod}")
            print(f"transformers has {mod}:", [n for n in dir(g4) if "Model" in n or "Layer" in n][:14])
        except Exception as e:
            print(f"no {mod}:", type(e).__name__)
except Exception as e:
    print("no gemma4 module:", e)

# download speed: 256 MB range of the first shard
url = hf_hub_url(rid, sorted(set(idx.values()))[0])
h = {"Range": "bytes=0-268435455"}
tok = get_token()
if tok:
    h["Authorization"] = f"Bearer {tok}"
t = time.time()
n = 0
with requests.get(url, headers=h, stream=True, timeout=60) as r:
    print("range status", r.status_code)
    for c in r.iter_content(1 << 20):
        n += len(c)
print(f"download: {n / 1e6:.0f} MB in {time.time() - t:.1f} s = {n / 1e6 / (time.time() - t):.1f} MB/s")
