# Current models to build on (researched 2026-12-02)

> Status (2026-12-03): the scale test ran (findings summary section 3); Qwen3-1.7B layers were used in sections 8-9.

Context: `2026-12-02-findings-summary.md`. The semantic route won with a small encoder
(bge-small); the rotation route used small SVD taste spaces. The next step is a scale test
on both routes, then the fashion (image) leg. Hardware: RTX 3050, 6 GB.

## 1. Text encoders (semantic route; also the hub for the hybrid route)

| Model | Size | Notes | Fits 6 GB |
|---|---|---|---|
| EmbeddingGemma-300M | 300M | #1 under 500M on MTEB multilingual, English and code [source: arXiv 2509.20354] | yes |
| Qwen3-Embedding-0.6B | 0.6B | Top under 1B before EmbeddingGemma [source: same] | yes |
| jina-embeddings-v5-text-small | 677M | MTEB English v2 71.7; built on Qwen3-0.6B-Base, distilled from Qwen3-Embedding-4B [source: HF card]; licence CC BY-NC 4.0 [source: jina.ai] | yes |
| KaLM-Embedding-V2.5 (mini) | <1B | Best or second-best on many MTEB eng tasks under 1B [source: arXiv 2506.20923] | yes |
| Qwen3-Embedding-4B / 8B | 4B / 8B | 8B was #1 on MTEB multilingual (June 2025) [source: surrealdb comparison] | 4B only quantised [unverified] |
| BLaIR | base/large | Sentence encoders pretrained on Amazon Reviews 2023 review-metadata pairs, for recommendation [source: arXiv 2403.03952] | yes |

BLaIR-Bench (ACL 2026) benchmarks LLMs as semantic encoders for recommendation, because
general text-embedding benchmarks do not match what recommendation needs
[source: ACL 2026.acl-long.147].

Leakage risk: BLaIR was pretrained on the same Amazon 2023 data as our user test. Use it
as a ceiling, not as the headline result.

## 2. Image / multimodal encoders (fashion leg)

| Model | Size | Notes | Fits 6 GB |
|---|---|---|---|
| Qwen3-VL-Embedding-2B / 8B | 2B / 8B | Text, image, document and video in 1 space; 8B 77.8 on MMEB-V2 [source: arXiv 2601.04720, BeyondCLIP guide] | 2B yes [unverified] |
| SigLIP 2 | ~0.4B-1B | CLIP-style dual tower, strong for plain photo retrieval [source: BeyondCLIP guide] | yes |
| jina-embeddings-v4 | 3.8B | Unified text-image space, built on Qwen2.5-VL-3B [source: arXiv 2506.18902] | quantised only [unverified] |

## 3. Stronger behaviour models (rotation route)

| Model | Notes |
|---|---|
| SASRec / HSTU-style sequential models | Trainable on 1 consumer GPU at this data size [unverified] |
| OpenOneRec-Foundation (1.7B, 8B) | Open generative recommendation foundation model; reports cross-domain transfer and +26.8% Recall@10 over baselines on 10 Amazon datasets [source: arXiv 2512.24762] |
| RecBase | Domain-agnostic pretrained recommender for zero-shot and cross-domain use [source: arXiv 2509.03131] |

## 4. Cross-domain methods built on semantic IDs

- GenCDR (AAAI 2026): semantic IDs from text so cross-domain recommendation does not need
  shared user or item IDs [source: arXiv 2511.08006].
- NEO (Spotify, 2026): 1 language model that mixes natural language with typed semantic IDs
  for search and recommendation [source: arXiv 2603.17533].
- GRID: open framework for generative recommendation with semantic IDs [source: arXiv 2507.22224].
- These treat item meaning (text) as the transferable part. That matches our finding that
  the semantic route wins.

## 5. Alignment methods (for the rotation route)

- vec2vec: translation between text-embedding spaces with no paired data [source: arXiv 2505.12540].
- Relative representations with learned anchors and whitened inner products (2026)
  [source: arXiv 2605.30596].
- AlphaRec: linear map from language space to behaviour space [source: arXiv 2407.05441].

## 6. Proposed scale test

Same user-transfer task (25,144 users, 1-of-40), only the models change.

1. Semantic route: bge-small -> EmbeddingGemma-300M -> Qwen3-Embedding-0.6B ->
   Qwen3-Embedding-4B (quantised). Also BLaIR as a leaky ceiling.
2. Rotation route: SVD k=64 -> k=256 -> a SASRec item space trained on each platform.
3. Plot top-1 against model strength for both routes. If the rotation route gains more
   per step, Plato's Key matters at scale; if not, the semantic route is the product.
