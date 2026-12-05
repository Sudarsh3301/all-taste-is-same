"""How many bytes of a Hub model a layer-streamed run needs, from the published safetensors headers
(nothing is downloaded). Run: python scripts/model_bytes.py [search-term] [depth-fraction]"""
import collections
import re
import sys

from huggingface_hub import HfApi, get_safetensors_metadata

term = sys.argv[1] if len(sys.argv) > 1 else "gemma-4"
depth = float(sys.argv[2]) if len(sys.argv) > 2 else 0.85
BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1, "I8": 1}
ids = [m.id for m in HfApi().list_models(author="google", search=term, limit=80)]
print("found:", ids)
for rid in ids:
    if not re.search(r"(31b|12b)", rid, re.I) or re.search(r"gguf|qat|int4|fp8|awq|unified", rid, re.I):
        continue
    try:
        md = get_safetensors_metadata(rid)
    except Exception as e:  # gated or missing
        print(f"{rid}: {type(e).__name__} {str(e)[:100]}")
        continue
    size = collections.Counter()
    for fm in md.files_metadata.values():
        for name, ti in fm.tensors.items():
            n = 1
            for s in ti.shape:
                n *= s
            b = n * BYTES.get(ti.dtype, 2)
            m = re.search(r"layers\.(\d+)\.", name)
            if re.search(r"vision|audio|mtp|draft", name):
                size["vision/audio/draft"] += b
            elif m:
                size[int(m.group(1))] += b
            elif "embed" in name:
                size["embed"] += b
            else:
                size["other"] += b
    layers = sorted(k for k in size if isinstance(k, int))
    per = sum(size[k] for k in layers) / len(layers)
    cut = round(depth * len(layers))
    need = sum(size[k] for k in layers[:cut]) + size["embed"] + size["other"]
    print(f"{rid}: total {sum(size.values()) / 1e9:.1f} GB; {len(layers)} text layers x {per / 1e9:.2f} GB; "
          f"embed {size['embed'] / 1e9:.1f} GB; vision/audio/draft {size['vision/audio/draft'] / 1e9:.1f} GB; "
          f"needed to {depth:.0%} depth: {need / 1e9:.1f} GB")
