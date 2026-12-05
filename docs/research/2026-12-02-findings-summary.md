# Findings so far (2026-12-02)

> Updated 2026-12-03 (sections 1-10). Overview and file index: `README.md` in this folder.

One-page summary of the day's experiments. Details are in the linked notes.
All numbers are [measured] on local data unless marked otherwise.

## The question

Can a person's taste carry from one domain to another (films, books, clothing), and
through what: hand-made dispositions, learned behaviour spaces, or shared content meaning?

## 1. Hand-made dispositions (obscurity, era, contrarian, breadth)

Notes: `2026-12-02-baseline-results.md`, `2026-12-02-amazon-axes-results.md`,
`2026-12-02-amazon-selectivity-genres-results.md`.

- A rating-habit baseline (count, mean, spread, popularity, dates) already finds a user's
  other-side profile 1-of-40 at 0.36 (MovieLens) and 0.18 (Letterboxd). Most of it is
  rating mean and spread. Any method must beat this.
- Within films, obscurity, era and contrarian taste carry across partitions after all
  controls (r about 0.34-0.72). Era is partly rating date on MovieLens (0.87 -> 0.57).
- Across Amazon categories, only obscurity carries (r 0.05-0.47). It forms 2 clusters:
  media (Books, Kindle, Movies, CDs; about 0.26-0.33) and physical goods (0.27-0.47), with
  weak transfer between them (0.05-0.16). Physical-goods obscurity looks like a price or
  no-name-brand habit.
- Contrarian taste across categories is mostly rating habit (0.6 -> about 0.13).
- A Clothing-based gender proxy does not explain the obscurity transfer.
- Books -> Movies: obscurity (r 0.33) carries as strongly as the best genre overlap (0.30-0.38).

## 2. Three routes for cross-domain transfer (books -> films)

Notes: `2026-12-02-platos-key-realignment.md`, `2026-12-02-three-routes-results.md`.

Spaces: film taste space from Letterboxd ratings only; book taste space from Amazon Books
ratings only (other platform, other users); 1 text encoder (bge-small) for content.
Anchors: 1,436 book -> film adaptations from Wikidata.

| Route | Adaptation retrieval, 1-of-40 | User transfer, 1-of-40 (25,144 users) |
|---|---|---|
| Semantic: 1 text space, no fitting | 0.473 | 0.086 |
| Plato's Key: rotation between taste spaces, anchors only | 0.119 | 0.055 |
| Map fitted on about 20,000 users (EMCDR-style) | n/a | 0.062 |
| Hybrid: taste -> text -> taste, no anchors | 0.043 | 0.040 |
| Semantic + rotation | 0.390 | 0.081 |
| Controls (shuffled, popularity) | 0.025-0.028 | 0.024-0.026 |

Chance = 0.025.

## What the evidence says

1. Semantic matching across domains is the strongest route. It needs no users and no
   anchors, and beats a map fitted on 20,000 users.
2. Independently learned taste spaces share geometry: a rotation fitted on public anchors
   only reaches about 90% of a user-fitted map. Two private behaviour models can be linked
   without sharing users.
3. On this evidence the rotation adds nothing on top of semantic matching.
4. Hand-made dispositions transfer within media, not between media and physical goods.

## Limits

- Models are small: SVD (k = 64) taste spaces, bge-small encoder. The convergence
  hypothesis predicts stronger alignment with stronger models; untested here.
- Book text is title + genre path for users; part of the semantic signal is genre overlap.
- Amazon user IDs can be households; Amazon ratings are 63-70% 5-star.
- The fashion example (casual wear -> other wear) is not tested yet.

## Open next steps

Superseded by "Path forward" at the end of this note.

## 3. Scale test, semantic route (added 2026-12-02)

Script: `scripts/scale_semantic.py`. Output: `data/results/scale_semantic.json`.
Same 25,144 users, folds, seeds and distractors as the user-transfer test; only the encoder
changes. Encoded: 242,556 liked books (title + genre path), 14,812 liked films (synopsis).

| Encoder | Size | top-1 | MRR | Encode time |
|---|---|---|---|---|
| bge-small-en-v1.5 | 33M | 0.086 | 0.200 | 2.0 min |
| Qwen3-Embedding-0.6B | 0.6B | 0.087 | 0.205 | 22.8 min |
| EmbeddingGemma-300M (bfloat16, no task prompt) | 300M | 0.078 | 0.195 | 13.7 min |

bge-small reproduced the earlier 0.086 exactly, so the pipeline is unchanged.

EmbeddingGemma was run without its recommended task prompts, which may lower its score [unverified].

Observation: a much stronger encoder gives almost no gain. The limit is not the encoder.
It is the input (short book text: title + genre path) or the amount of film taste that
book taste carries at all.

## Path forward (proposed 2026-12-02)

State: the semantic route is best (top-1 about 0.086) and does not improve with a stronger
encoder (33M -> 600M). The anchor-only rotation reaches 0.055 with no user data.

1. Book descriptions (about 1 hour). Re-run the semantic route with descriptions instead of
   title + genre path. A rise means the input was the limit; no rise means about 0.09 is near
   the ceiling of what book taste says about film taste in this data.
2. Item-level metric. Replace 1-of-40 user identification with recommendation: from a user's
   books, rank held-out films (Recall@20, NDCG@20) against a popularity baseline. This is the
   number a product needs and the one papers report.
3. Fashion leg. Image encoder (Qwen3-VL-Embedding-2B or SigLIP 2) on sampled Clothing items;
   test whether image-space taste in one garment type predicts another. This is the domain
   the thesis started from, and where text is weakest.
4. Rotation at scale (SVD 256, then SASRec), only if 1-3 leave room for it.
5. Demo: a cross-domain taste profile for `kafka01` (films -> books), built on the best route.

## 4. Book descriptions and item-level recommendation (added 2026-12-02)

Script: `scripts/item_level.py`. Output: `data/results/item_level.json`
(first run with a capped blend grid kept as `item_level_grid4.json`).
Descriptions: `scripts/books_desc_stream.py --all`, all 495,063 Books items, 98.1% non-empty,
cut to 1,500 characters. Encoder: bge-small.

### Step 1: does richer book text help? [measured]

| Book text | 1-of-40 top-1 | MRR | Recall@20 alone |
|---|---|---|---|
| title + genre path | 0.086 | 0.200 | 0.0053 |
| title + genre path + description | 0.093 | 0.208 | 0.0065 |

Descriptions help a little (+8% on identification). The input is a minor limit, not the main one.

### Step 2: item-level recommendation [measured]

From a user's liked books, rank 14,812 candidate films; target = all their liked mapped films.
25,144 users, 5-fold CV. "+pop" = z-scored method + lambda x z-scored log popularity,
lambda picked on 2,000 training users per fold (picked 4-8; grid up to 32).

| Method | Recall@20 | NDCG@20 |
|---|---|---|
| popularity | 0.0345 | 0.0298 |
| supervised (ridge, user-fit) | 0.0163 | 0.0135 |
| plato (anchor-only rotation) | 0.0085 | 0.0069 |
| semantic, descriptions | 0.0065 | 0.0059 |
| cooc (cosine item-kNN, user-fit) | 0.0056 | 0.0045 |
| semantic, title + genre | 0.0053 | 0.0046 |
| supervised + pop | 0.0375 | 0.0302 |
| semantic (title) + pop | 0.0361 | 0.0305 |
| plato + pop | 0.0360 | 0.0302 |
| semantic (desc) + pop | 0.0359 | 0.0299 |
| cooc + pop | 0.0312 | 0.0255 |

### Observations

1. Popularity dominates. No transfer method alone reaches half of it.
2. Adding book-based taste to popularity lifts Recall@20 by 4-9% (best: supervised + pop,
   +8.7%; semantic + pop and plato + pop, about +4.5%).
3. The 1-of-40 identification metric made transfer look larger than its value as a
   recommender on this data.
4. Ranking of routes changes with the metric: alone, the user-fit map > rotation > semantic.
5. The cosine item-kNN baseline is weak alone (it favours rare films); it is not a tuned
   co-occurrence baseline.

### Caveats

- Amazon Movies_and_TV "likes" are purchases with ratings >= 4: popular DVDs, gifts,
  households. This target rewards popularity.
- The average user's lift hides who gains. Transfer may matter most for users whom
  popularity serves badly (niche users), the question this project started from.

## 5. Who gains: results by niche quintile (added 2026-12-03)

Same run as section 4 (`scripts/item_level.py`, `by_niche_quintile` in `item_level.json`).
Users split into 5 equal groups by mean log popularity of their liked items
(Q1 = most mainstream, Q5 = most niche). Recall@20 [measured].

### Niche measured on the user's films (who popularity serves badly)

| Method | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|
| popularity | 0.0911 | 0.0384 | 0.0226 | 0.0142 | 0.0060 |
| supervised | 0.0289 | 0.0212 | 0.0167 | 0.0100 | 0.0048 |
| plato | 0.0136 | 0.0093 | 0.0085 | 0.0067 | 0.0044 |
| semantic (desc) | 0.0057 | 0.0060 | 0.0058 | 0.0074 | 0.0078 |
| supervised + pop | 0.0966 | 0.0428 | 0.0263 | 0.0153 | 0.0067 |
| plato + pop | 0.0913 | 0.0415 | 0.0252 | 0.0156 | 0.0067 |
| semantic (desc) + pop | 0.0925 | 0.0394 | 0.0249 | 0.0158 | 0.0068 |

### Niche measured on the user's books (input side only)

| Method | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|
| popularity | 0.0385 | 0.0368 | 0.0362 | 0.0327 | 0.0281 |
| supervised | 0.0232 | 0.0181 | 0.0168 | 0.0127 | 0.0109 |
| plato | 0.0148 | 0.0097 | 0.0079 | 0.0063 | 0.0039 |
| semantic (desc) | 0.0069 | 0.0056 | 0.0068 | 0.0076 | 0.0058 |
| supervised + pop | 0.0433 | 0.0406 | 0.0392 | 0.0344 | 0.0302 |
| plato + pop | 0.0412 | 0.0388 | 0.0379 | 0.0328 | 0.0295 |
| semantic (desc) + pop | 0.0404 | 0.0379 | 0.0377 | 0.0340 | 0.0295 |

### Observations

1. Popularity fails niche users: Recall@20 falls 15x from Q1 (0.091) to Q5 (0.006) by film niche.
2. The collaborative routes (user-fit map, anchor rotation) decay the same way: they carry
   popularity structure.
3. The semantic route is the only one that does not decay. It rises slightly with niche
   (0.0057 -> 0.0078). In Q5 it beats popularity alone (0.0078 vs 0.0060, +30%) and every
   other method, including all blends.
4. The blends use 1 global weight tuned mostly on mainstream users, so in Q5 they
   (0.0067-0.0068) fall below semantic alone. A blend weight that depends on the user
   could keep the mainstream gain and the niche gain.
5. Niche measured on books shows a much weaker gradient: book-side obscurity is only a
   partial signal of film-side obscurity.

### Open next step

- Adaptive blend: choose the popularity weight per user from an input-side signal
  (book obscurity, or the user's own semantic-vs-popularity agreement), and test whether
  it beats the global blend in every quintile.

## 6. Adaptive blend (added 2026-12-03)

Script: `scripts/adaptive_blend.py` (setup shared with `item_level.py` through `load_all()`).
Output: `data/results/adaptive_blend.json`.

score = ws x z(semantic, descriptions) + wm x z(user-fit map) + wp x z(log popularity),
ws + wm + wp = 1, 0.05 grid (231 mixes). Weights picked on 1,000 training users per group.
Gates use input-side signals only:
- book obscurity quintile (mean log popularity of the user's books);
- agreement quintile (correlation between the user's semantic scores and film popularity).
"global" = 1 mix for all users. Recall@20 by film-niche quintile [measured]:

| Method | overall | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|---|
| popularity | 0.0345 | 0.0911 | 0.0384 | 0.0226 | 0.0142 | 0.0060 |
| semantic alone | 0.0065 | 0.0057 | 0.0060 | 0.0058 | 0.0074 | 0.0078 |
| global 3-way mix | 0.0378 | 0.0955 | 0.0431 | 0.0271 | 0.0164 | 0.0069 |
| adaptive, book obscurity | 0.0381 | 0.0952 | 0.0446 | 0.0273 | 0.0165 | 0.0070 |
| adaptive, agreement | 0.0380 | 0.0958 | 0.0436 | 0.0268 | 0.0168 | 0.0072 |

Global mixes picked per fold: about 0-5% semantic, 15-25% user-fit map, 70-80% popularity.

### Observations

1. Adaptive gating gives at most +0.0003 overall and +0.0003 in Q5 over the global mix.
   These gaps are small enough to be noise (no paired test run).
2. In Q5, every mix (0.0069-0.0072) is still below semantic alone (0.0078).
3. The weights picked per group change from fold to fold: 1,000 users per group is a noisy
   tuning set, and the gates separate niche users only weakly.
4. Input-side signals do not find the users for whom semantic transfer is the better choice.

### Open questions

- Oracle bound: weights picked per film-niche quintile (target side, not usable in a
  product) would show how much a perfect gate could gain.
- Better gates: a model that predicts "popularity will fail this user" from all input-side
  features, trained on the training folds.

## 7. Plato's Key curves (added 2026-12-03)

Script: `scripts/plato_curves.py`. Output: `data/results/plato_curves.json` (runtime about 5 min).
Both taste spaces rebuilt with a randomized SVD on the GPU (`torch.svd_lowrank`), same recipe
as before. Task: book -> film adaptation retrieval through an orthogonal rotation, 1-of-40,
5-fold CV over anchors. Chance = 0.025. At k = 64 with all users the GPU spaces give 0.139
(the earlier scipy SVD gave 0.115).

### Anchor count (k = 64, all users; 10 random anchor draws per size) [measured]

| Anchors used to fit the rotation | top-1 | top-1, popularity-matched |
|---|---|---|
| 10 | 0.044 | 0.039 |
| 25 | 0.060 | 0.054 |
| 50 | 0.070 | 0.059 |
| 100 | 0.092 | 0.074 |
| 250 | 0.110 | 0.097 |
| 500 | 0.125 | 0.113 |
| 1,000 | 0.143 | 0.127 |

### Convergence: model capacity (k) x training users (1,280 anchors valid in every variant) [measured]

| Users | k=16 | k=32 | k=64 | k=128 | k=256 |
|---|---|---|---|---|---|
| 10% | 0.059 | 0.062 | 0.074 | 0.086 | 0.107 |
| 30% | 0.065 | 0.088 | 0.105 | 0.124 | 0.151 |
| 100% | 0.068 | 0.105 | 0.136 | 0.159 | 0.168 |

Popularity-matched values follow the same pattern (0.040 -> 0.161).

### Observations

1. Alignment rises with both axes: more users and more dimensions. From the weakest pair of
   taste models (10% users, k=16) to the strongest (all users, k=256): 0.059 -> 0.168,
   about 2.9x, or 6.7x chance.
2. The rise with users at fixed k is the cleaner evidence: the same model size trained on
   more data aligns better (k=64: 0.074 -> 0.105 -> 0.136).
3. Neither curve has flattened at the largest setting tested.
4. 100 anchors already give 3.7x chance; 1,000 give 5.7x. The anchor curve is still rising.

### Alternative explanations to keep open

- A higher k keeps more information per item, which can make retrieval easier without any
  "convergence". The users axis at fixed k is less exposed to this.
- More users also reduce noise in item vectors. "Converge" and "less noisy" are hard to
  separate with this design.

## 8. Taste geometry inside an LLM (Qwen3-0.6B) (added 2026-12-03)

Design: `2026-12-03-llm-taste-key-design.md` (with the review revision).
Scripts: `scripts/llm_hidden.py` (extraction), `scripts/llm_key.py` (analysis).
Output: `data/results/llm_key_qwen3-0.6b.json`.
Items: 10,000 Letterboxd films (most rated, no anchors), 10,000 Amazon books (1,000 per
popularity decile, no anchors), 1,441 anchor pairs. Text with and without titles.
Masked mean pooling (first token dropped) or last prompt token, every 2nd layer, bf16.
Map: z-score, 1 shared PCA (64), orthogonal rotation (the key); ridge from the full layer
(ceiling). 1-of-40 top-1 on held-out items, popularity-matched distractors. Chance 0.025.

### E1. Layer curves, films (mean pooling) [measured]

| Layer | 2 | 4 | 10 | 16 | 22 | 28 |
|---|---|---|---|---|---|---|
| rotation, with titles | 0.297 | 0.351 | 0.384 | 0.301 | 0.411 | 0.423 |
| rotation, no titles | 0.239 | 0.256 | 0.287 | 0.236 | 0.326 | 0.350 |
| rotation, metadata removed from taste (titles) | 0.155 | 0.194 | 0.198 | 0.154 | 0.216 | 0.236 |
| ridge ceiling (titles) | 0.496 | 0.529 | 0.550 | 0.522 | 0.565 | 0.521 |
| shuffled-pair null | 0.025 | 0.035 | 0.029 | 0.026 | 0.042 | 0.021 |

Baselines, films (rotation / ridge / rotation on residual taste):
metadata 0.228 / 0.378 / 0.059; TF-IDF-SVD 0.160 / 0.181 / 0.091.

Books (rotation, titles): 0.10-0.14 across layers (best 0.137 at L28); metadata 0.095,
TF-IDF 0.124. On residual taste, TF-IDF (0.106) beats the LLM (0.089).
Last-token pooling is weaker than mean pooling at every layer except L28.

### Best layer (L28, mean pooling)

| Popularity band (test items) | Q1 (obscure) | Q2 | Q3 | Q4 | Q5 (popular) |
|---|---|---|---|---|---|
| films, titles | 0.408 | 0.423 | 0.465 | 0.448 | 0.405 |
| films, no titles | 0.338 | 0.360 | 0.395 | 0.383 | 0.328 |
| books, titles | 0.098 | 0.118 | 0.138 | 0.150 | 0.230 |

| Items used to fit the rotation | 100 | 300 | 1,000 | 3,000 | 8,000 |
|---|---|---|---|---|---|
| films, titles | 0.218 | 0.305 | 0.372 | 0.400 | 0.414 |
| films, no titles | 0.171 | 0.233 | 0.299 | 0.325 | 0.348 |
| books, titles | 0.082 | 0.103 | 0.113 | 0.132 | 0.136 |

### E2. LLM layer as hub (no anchors in any map)

Book taste -> L28 -> film taste, on 1,441 anchors: top-1 0.062 (popularity-matched 0.066).
Pre-registered threshold (>= 0.10) not met; it beats the bge text hub (0.043) and stays
below the direct anchor rotation (0.139). The same layer used as a content encoder
(book text vs film text) gives 0.447 (bge-small semantic: 0.473).

### E3. Convergence toward the LLM (users axis, k = 64)

| Users | film: LLM | film: metadata | film: split-half | book: LLM | book: metadata | book: split-half |
|---|---|---|---|---|---|---|
| 10% | 0.321 | 0.186 | 0.504 | 0.076 | 0.059 | 0.019 |
| 30% | 0.394 | 0.215 | 0.858 | 0.114 | 0.086 | 0.058 |
| 100% | 0.423 | 0.228 | 0.986 | 0.137 | 0.095 | 0.150 |

Split-half = 2 spaces from disjoint halves of the sampled users, aligned with each other
(so it measures reliability at half the users).

### Observations

1. Films: a frozen LLM's film representation maps onto a behaviour-only taste space
   through a near-rotation: 0.423 top-1 (17x chance), about 81% of the ridge ceiling
   (0.521) at L28. The relation is close to a rotation.
2. It is not metadata or word overlap: the LLM beats metadata (0.228) and TF-IDF (0.160),
   and keeps 0.236 after metadata is regressed out of the taste vectors (metadata 0.059,
   TF-IDF 0.091).
3. Titles help but are not the main source: without titles 0.350. The film result is flat
   across popularity bands, with and without titles: it is not a fame effect.
4. A few hundred film pairs give most of the alignment (100 -> 0.218, 300 -> 0.305).
5. The layer curve has 2 peaks (L10 and L22-28) with a dip around L16; the rotation is
   best at the last layer, the ridge ceiling at L22.
6. Books: weak and fame-dependent (0.098 obscure -> 0.230 popular), about level with
   TF-IDF. The Amazon book taste space is itself unreliable (split-half 0.150 at 100%).
7. E2 fails its threshold: the LLM hub does not replace adaptation anchors.
8. E3: film alignment rises with users (0.321 -> 0.423), but the taste space's own
   reliability rises much faster (0.504 -> 0.986). The rise is explained by less noise,
   not by convergence toward the LLM. The LLM rises a little faster than metadata
   (LLM/metadata 1.73 -> 1.86). This also weakens the convergence reading of section 7.

## 9. Same tests on Qwen3-1.7B (added 2026-12-03)

Output: `data/results/llm_key_qwen3-1.7b.json`. Extraction: 25.6 min (titles), 31.5 min
(no titles), no non-finite values. Same items, splits and metrics as section 8.

### Films, mean pooling, rotation [measured]

| Layer | 2 | 4 | 10 | 16 | 22 | 28 |
|---|---|---|---|---|---|---|
| rotation, titles | 0.317 | 0.394 | 0.488 | 0.388 | 0.526 | 0.512 |
| rotation, no titles | 0.247 | 0.252 | 0.347 | 0.285 | 0.376 | 0.390 |
| rotation, metadata removed (titles) | 0.182 | 0.209 | 0.256 | 0.201 | 0.288 | 0.287 |
| ridge ceiling, titles | 0.503 | 0.539 | 0.621 | 0.601 | 0.641 | 0.622 |
| ridge, no titles | 0.265 | 0.289 | 0.349 | 0.329 | 0.367 | 0.360 |

Books (rotation, titles): 0.11-0.16 (best 0.162 at L28).

### 0.6B vs 1.7B, best configuration

| Measure | Qwen3-0.6B | Qwen3-1.7B |
|---|---|---|
| best layer (rotation, titles) | 28 of 28 | 22 of 28 |
| films, rotation, titles | 0.423 | 0.526 |
| films, rotation, no titles | 0.350 | 0.390 |
| films, metadata removed, titles | 0.236 | 0.288 |
| films, rotation fit on 100 pairs | 0.218 | 0.294 |
| films, popularity bands (titles), Q1 -> Q5 | 0.41-0.47 | 0.47-0.55 |
| books, rotation, titles | 0.137 | 0.162 |
| E2 hub (anchors, popularity-matched) | 0.066 | 0.086 |
| layer as content encoder (anchors) | 0.447 | 0.492 |
| E3 film LLM / split-half, users 10% -> 100% | 0.64 -> 0.43 | 0.74 -> 0.53 |

### Observations

1. The larger model aligns better on every film measure (0.423 -> 0.526 with titles,
   0.350 -> 0.390 without). 2 models only: a trend, not a scaling law.
2. Both models show the same 2-peak depth profile: a first peak near 36% depth (L10), a
   dip near 57% (L16), and the best region from about 79% depth (L22) on.
3. Without titles, the rotation matches or beats the ridge map (1.7B: 0.390 vs 0.360 at
   L28): the relation between the LLM's film space and the taste space is essentially a
   rotation.
4. The larger model gains more with titles (+0.10) than without (+0.04): part of the gain
   is knowledge tied to the specific film.
5. E2 rises with model size (0.066 -> 0.086) but still misses the pre-registered 0.10.
6. The 1.7B layer as a content encoder (0.492) beats bge-small (0.473) on adaptations.
7. E3 again: the LLM/split-half ratio falls as users increase. The rise with users is
   explained by a more reliable taste space, not by convergence toward the LLM.

## 10. Zero-shared-user route on niche users (added 2026-12-03)

Full note: `2026-12-03-niche-route-architecture.md`. Summary [measured]:

- Control for the library result: the user's 85 films give AUC 0.713; 200 random 85-film
  profiles give 0.533 on average (max 0.588).
- Q5 niche users (5,028), books -> films, Recall@20: popularity 0.0060; naive Qwen3-1.7B
  layer-22 route 0.0090; EASE fit on ~20,000 shared users 0.0120.
- Reading each item relative to its own domain (per-domain centre + scale, percentile, or
  CORAL) lifts the route to about 0.014 on Q5 (above EASE, paired CI +0.0003 to +0.0037) and
  the library AUC to 0.83-0.85. Selected on the test sets.
- Shared book-film directions only (CCA on adaptations), the Letterboxd taste map and
  multi-interest scoring did not add to it. PCA 128 is the best space size for the library
  test; Q5 does not change between 64 and 2,048.
