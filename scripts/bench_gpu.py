"""Measure what a layer-streamed run costs on this machine: GPU bf16 matmul speed, real token counts,
and disk read speed. Run from the repo root: python scripts/bench_gpu.py"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

DATA = Path(__file__).resolve().parent.parent / "data"

# 1. matmul speed, the shape of a 27B MLP (5120 -> 17408) on a batch of 4096 tokens
for n, k, m in ((4096, 5120, 17408), (4096, 2048, 6144)):
    a = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(k, m, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(20):
        a @ b
    torch.cuda.synchronize()
    print(f"bf16 matmul {n}x{k}x{m}: {2 * n * k * m * 20 / (time.time() - t) / 1e12:.1f} TFLOPS", flush=True)

# 2. token counts of the texts we would encode (same tokenizer family)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
items = pd.read_parquet(DATA / "llm_hidden" / "items.parquet")
col = "text" if "text" in items.columns else items.columns[-1]
lens = np.array([len(x) for x in tok(items[col].astype(str).tolist(), add_special_tokens=False)["input_ids"]])
print(f"items ({col}): n={len(lens)}, mean {lens.mean():.0f}, p50 {np.median(lens):.0f}, p90 {np.percentile(lens, 90):.0f}, "
      f"tokens total {lens.sum() / 1e6:.2f} M, capped at 128: {np.minimum(lens, 128).sum() / 1e6:.2f} M", flush=True)
print("items columns:", list(items.columns))

# 3. disk read speed on the C: cache (largest existing safetensors shard)
blobs = sorted(Path.home().joinpath(".cache/huggingface/hub").rglob("*.safetensors"), key=lambda p: -p.stat().st_size)
if blobs:
    p = blobs[0].resolve()
    t, n = time.time(), 0
    with open(p, "rb") as f:
        while chunk := f.read(64 << 20):
            n += len(chunk)
            if n > 3 << 30:
                break
    print(f"disk read {p.name}: {n / (time.time() - t) / 1e9:.2f} GB/s (may be cached)", flush=True)
