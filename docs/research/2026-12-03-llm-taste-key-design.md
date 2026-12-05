# Design: taste geometry inside LLM layers (Plato's Key, part 2) (2026-12-03)

Status: run on 2026-12-03 (with the review revision below). Results: sections 8 and 9 of
`2026-12-02-findings-summary.md`; `data/results/llm_key_qwen3-0.6b.json`, `llm_key_qwen3-1.7b.json`.
Original status: draft for review. Builds on `2026-12-02-findings-summary.md` (sections 2 and 7).

## Aim

The author's earlier Plato's Key result found a rotation between a specific layer of one
pretrained model (Krea 2, block 10) and a specific layer of another (Qwen VL, layer 6).
Here the question is whether taste spaces learned only from behaviour (who rated what)
align with a specific layer of a frozen LLM, and whether that layer can serve as a
universal key between platforms.

## Prior work that shapes the design

- Intermediate LLM layers often beat the final layer on embedding tasks (Skean et al.,
  ICML 2025). A mid-layer peak on text tasks is expected; the new part is alignment with
  behaviour-learned taste.
- AlphaRec (ICLR 2025): a linear map from final LM embeddings to behaviour space works.
  Layer-wise analysis of this is not covered there.
- PRH critiques: alignment scores are confounded by model scale and must be calibrated
  against randomly paired inputs (Groger et al., 2026); alignment measured on ~1K samples
  degrades at large sample sizes (arXiv 2604.18572).

## Models and data (all local)

- LLMs: Qwen3-1.7B (28 layers, primary), Qwen3-0.6B (28 layers), Qwen3.5-2B (24 layers,
  optional). Weights are in the local Hugging Face cache.
- Taste spaces: Letterboxd film space and Amazon Books space, GPU randomized SVD, 15
  variants (users 10/30/100% x k 16..256) from `plato_curves.py`.
- Items: the 20,000 most-rated Letterboxd films with a synopsis; 30,000 Amazon books
  sampled by popularity strata, plus all anchor books.
- Item text: films = title + year + synopsis; books = title + author + genre path +
  description (first 1,500 characters). Titles are kept on purpose: the LLM's knowledge
  of the item is part of what is being tested.
- Hidden states: mean-pooled over tokens, every 2nd layer plus the last, float16 on disk.

## E1. Layer search

For each LLM and each layer L, for each domain separately (films; books):
1. Reduce the layer to k = 64 dims with PCA fit on training items (dimension-matched to the
   taste space).
2. Fit an orthogonal rotation (with scale) from layer L to the taste space on 80% of items.
3. On held-out items: 1-of-40 retrieval of the item's taste vector, distractors matched on
   popularity decile. Also mutual-kNN (k = 10) on 10,000 held-out items.
Controls per layer: (a) shuffled item pairing (null; report score minus null);
(b) the same architecture with random weights (is it pretrained knowledge or architecture?);
(c) bge-small and Qwen3-Embedding-0.6B final embeddings (purpose-built encoders).
Output: alignment vs layer depth (as % of depth), per model and per domain.

## E2. Master key: the LLM layer as a hub, no cross-domain anchors

Using the best layer from E1 (chosen on films and books training items only):
- book taste -> layer (inverse of the book rotation) -> film taste (film rotation).
- No adaptation anchors and no shared users are used to fit anything.
Evaluate on (i) the 1,436 adaptation anchors (1-of-40) and (ii) the 25,144-user transfer
task (1-of-40 users). Compare with: direct anchor rotation (0.139 at k = 64, GPU spaces),
text hub via bge-small (0.043 anchors / 0.040 users), semantic (0.473 / 0.086),
user-fit map (0.062 users).

## E3. Convergence toward the LLM

- For each of the 15 taste-space variants, measure E1 alignment to the best layer of each LLM.
- Report the users axis at fixed k (cleanest), and k at fixed users, both null-calibrated.
- Also LLM size: Qwen3-0.6B vs Qwen3-1.7B at the same taste variant.
- Claim to test: behaviour models trained only on ratings align better with an LLM's
  representation as they get stronger, and larger LLMs align better.

## Risks

- Mean pooling may be a weak readout; last-token pooling is the alternative (test on 1 layer).
- Famous items dominate what the LLM knows; popularity-matched distractors and a
  per-popularity-decile breakdown address this.
- PCA to 64 dims can discard the aligned directions; check k = 128 for the best layer.

## Cost (RTX 3050 6 GB)

Forward pass of ~50,000 items through Qwen3-1.7B (float16) at 256 tokens: about 30-60 min
[unverified]. Storage: ~14 layers x 50,000 x 2,048 x 2 bytes = about 2.9 GB.
Rotations and evaluation: minutes.

## Revision after independent review (2026-12-03)

The review's main criticisms, checked against the design:
- E1 as first written is a layer-wise supervised probe (an AlphaRec-style map per layer),
  not a "key". It risks measuring how much popularity, genre and fame each layer holds.
- E2 as specified does not compose: PCA was fit per domain, so the 2 rotations land in
  different subspaces. Anchor books were in the item set (leakage).
- E3 cannot separate convergence from less noise, and the k axis changes the LLM side too.
- "with scale" is irrelevant: vectors are unit-normalised before cosine.

### Changes

Extraction
- bf16 (not fp16); masked mean pooling that drops the first token (attention sink);
  last-token pooling with a prompt ("... This film is about:") tested on 3 layers.
- 2 text variants: with titles and without titles.
- Book text truncation raised to 384 tokens, or descriptions cut to ~1,000 characters.

E1 (layer -> taste space, per domain)
- Z-score each layer dimension, then 1 PCA per layer fit on the union of film and book
  training items (shared space for E2).
- Report per layer: orthogonal map (the key), ridge from the full hidden state (ceiling),
  and their ratio.
- Baselines mapped the same way: metadata (genre multi-hot + year + log popularity),
  TF-IDF/SVD-64, bge-small.
- Residualised taste vectors (popularity, genre, year regressed out) as a second target.
- Results by popularity decile; the claim requires alignment in the bottom deciles
  without titles.
- Fitting-items curve: rotation fit on 100 / 1,000 / 16,000 items. A key needs few pairs.
- Mutual-kNN at N = 1k, 5k, 10k, each with a shuffled-pairing null.

E2 (LLM layer as hub)
- All 1,436 anchor films and books excluded from every map.
- Pre-registered success threshold: beats the text hub (0.043) and reaches >= 0.10 on
  adaptation anchors (direct anchor rotation: 0.139). Paired bootstrap CIs.

E3 (convergence toward the LLM)
- Users axis only (10/30/100%) at fixed k = 64; 1 fixed item set valid in all variants.
- Split-half ceiling per variant: 2 spaces from disjoint user halves, aligned with each
  other (reliability r); report LLM alignment / sqrt(r).
- Same variants against the metadata/TF-IDF target: the LLM must rise faster to count.
- The LLM-size claim (0.6B vs 1.7B) is dropped unless a third model is added.

Bridge to the main result
- Use the best layer as the encoder of the semantic route and measure Recall@20 for the
  most niche users (Q5), against bge-small (0.0078) and popularity (0.0060).

Dropped: random-weights control (TF-IDF is the more informative baseline); Qwen3.5-2B
(may need fragile kernels on Windows [unverified]).
