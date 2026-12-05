"""Build a model's text stack on the meta device and print what a 1-layer streamer must handle.
Run: python scripts/probe_arch.py google/gemma-4-12B"""
import inspect
import sys

import torch
from transformers import AutoConfig, AutoModel

rid = sys.argv[1] if len(sys.argv) > 1 else "google/gemma-4-12B"
cfg = AutoConfig.from_pretrained(rid)
tc = getattr(cfg, "text_config", cfg)
with torch.device("meta"):
    tm = AutoModel.from_config(tc)
print("class:", type(tm).__name__)
for name, m in tm.named_children():
    extra = f" len={len(m)}" if isinstance(m, torch.nn.ModuleList) else ""
    bufs = [b for b, _ in m.named_buffers(recurse=False)]
    print(f"  child {name}: {type(m).__name__}{extra} buffers={bufs}")
    if name not in ("layers",):
        print("     init:", inspect.signature(type(m).__init__))
l0 = tm.layers[0]
print("layer0:", type(l0).__name__, "attention_type:", getattr(l0, "attention_type", None),
      "| layer buffers:", [b for b, _ in l0.named_buffers()])
print("layer0 params:", [n for n, _ in l0.named_parameters()])
print("layer forward:", inspect.signature(type(l0).forward))
src = inspect.getsource(type(tm).forward)
print("---- text model forward ----")
print(src[:6000])
