# Gemma 4 12B, layer-streamed: text -> taste key on films (2026-12-04)

Script: `scripts/stream_layers.py google/gemma-4-12B` (results `data/results/stream_gemma-4-12B.json`,
log `.log`, best-layer states `data/llm_hidden/gemma-4-12B_films6k_mean_L40.npy`).

## Setup
- 6,000 films from llm_key.py's film split: 4,000 fitting films, 2,000 held-out test films.
- Same text recipe as llm_hidden.py (title text cut at 128 tokens + "This film is about:", mean pooling,
  first token dropped; Gemma gets BOS first). Pre-trained checkpoint, bf16, no quantisation.
- Streaming: 1 decoder layer fetched by HTTP byte range, run on the GPU for all texts, freed. Verified:
  Qwen3-1.7B through the streamer vs stored states, cosine 0.9999-1.0000 (layers 2, 12, 22); byte-range
  tensors identical to the local file (12/12).
- Key: z-score + PCA-64 fitted on the 4,000, orthogonal Procrustes, 1-of-40 popularity-matched, 3 draws.
- Run: 29.5 min (41 of 48 layers; stopped at the 85% depth cap). Download 14.7 MB/s, GPU 17 TFLOPS bf16.

## Observations [measured]
| Layer (depth) | 2 | 10 | 16 | 20 | 22 | 28 | 32 | 36 | 40 (83%) |
|---|---|---|---|---|---|---|---|---|---|
| Gemma 4 12B | 0.282 | 0.353 | 0.502 | 0.588 | 0.712 | 0.711 | 0.614 | 0.743 | 0.752 |

- Qwen3-1.7B on the same films: best 0.516 at layer 22 of 28 (79%).
- Gemma 4 12B: best 0.752 at layer 40 of 48 (83%); shuffled-pair key at layer 40: 0.019 / 0.033 / 0.038.
- The Gemma curve was still rising at the depth cap; layers 42-48 were not run.

## Hypotheses, open
- Scale: a larger model's middle-to-late layers sit closer to viewer taste (Qwen 0.6B 0.42 -> 1.7B 0.53
  -> Gemma 12B 0.75). But size, family and base-vs-post-trained all changed at once here.
- Title knowledge: the title variant lets a model use what it knows about a named film (including how it
  is talked about online). The no-title variant would separate content from title recall. Not run.
- The depth cap may hide a higher score in the last 7 layers.

## Popularity bands (added 2026-12-04)

Same 2,000 test films, the saved layer-40 states and Qwen3-1.7B layer 22, 1-of-40 top-1 with
distractors from the same popularity fifth [measured]:

| Model | All | Obscure | 2 | 3 | 4 | Popular |
|---|---|---|---|---|---|---|
| Qwen3-1.7B layer 22 | 0.516 | 0.482 | 0.475 | 0.557 | 0.537 | 0.532 |
| Gemma 4 12B layer 40 | 0.752 | 0.682 | 0.715 | 0.780 | 0.795 | 0.752 |

- The gain holds in the most obscure fifth (+0.20) and is a little larger in the popular
  fifths (+0.22 to +0.26). "Obscure" here is relative to the 10,000 most-rated Letterboxd films.
- This is the within-film key (film text -> Letterboxd taste). The cross-domain route of
  `2026-12-03-niche-route-architecture.md` (book text vs film text, per-domain alignment) was
  not tested with Gemma.
