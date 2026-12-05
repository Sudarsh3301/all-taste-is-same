# Realignment: taste transfer through converged representations (2026-12-02)

> Status (2026-12-03): Q1-Q2 run (`2026-12-02-three-routes-results.md`); the LLM version is in `2026-12-03-llm-taste-key-design.md`.

This note replaces the hand-axis and collaborative-embedding direction as the main line.
Those results stay as baselines (section 6).

## 1. Aim

A person's taste is a region or direction in a pretrained model's representation of items.
If pretrained representations of different domains converge on a shared structure
(the Platonic Representation Hypothesis), a near-isometric map can carry taste from one
domain's space to another's. The map comes from the models' geometry, not from users who
bought in both domains.

The edge: transfer with no shared users. Collaborative cross-domain recommendation
(EMCDR and its successors) needs overlapping users and hits a ceiling set by co-purchase
data. This route does not need them.

## 2. Prior work that sets the ground

| Work | What it shows | What it leaves open |
|---|---|---|
| Platonic Representation Hypothesis (Huh et al., ICML 2024) | Representations of different models and modalities are converging | Evidence is contested: alignment metrics are confounded by scale (Groger et al., 2026) and depend on the evaluation regime (arXiv 2604.18572) |
| vec2vec (Jha et al., NeurIPS 2025) | Text embeddings translate between models with no paired data; cosine up to 0.92 | Same kind of input on both sides (text); not taste, not different domains |
| Relative representations (Moschella et al., ICLR 2023) | Angles to a small anchor set align independently trained spaces zero-shot | Needs anchors that exist in both spaces |
| AlphaRec (Sheng et al., ICLR 2025) | A linear map from LM title embeddings to behaviour space beats ID-based CF; zero-shot to new datasets | Map is learned from users of that domain; one domain at a time |
| NineRec / PixelRec (Westlake) | Benchmarks for transferable recommendation from raw text and images | Cross-platform transfer, not the same users across domains |
| Master Key (arXiv 2604.06377) | A linear map W between model spaces transfers dormant capabilities | Capabilities, not user taste |
| Own result (Plato's Key) | Krea 2 block 10 -> Qwen VL layer 6, rotation + scale: 68% top-1 of 40 vs 2.5% chance; raw pixels 22% | Same input on both sides |

The open gap: carry a user's taste between the item spaces of different domains
(and different modalities) with a map learned without users.

## 3. Questions, in order

1. Geometry: do frozen-model item spaces of 2 domains share structure?
   Test: fit a rotation on anchor pairs (the same story or entity in both domains), then
   retrieve held-out anchors 1-of-40. This is the Plato's Key protocol, applied across domains.
2. Taste: does a user's taste vector survive the map?
   Test: map a user's book-taste vector into film space with the anchor-fitted rotation;
   retrieve their true film-taste vector 1-of-40. No user data is used to fit the map.
3. No anchors: can the map be learned from the 2 distributions alone (vec2vec style)?
4. Across modality: text-domain taste (books, films) -> image-domain taste (clothing).
5. Within fashion, no hand axes: a user's image-space taste in casual wear predicts their
   choices in another garment type (the original ethnic-wear example).

## 4. Data, by role

| Role | Source | Notes |
|---|---|---|
| Anchors, books <-> films | Wikidata "based on" links (film -> source work) | Free; count [unverified] |
| Anchors, books <-> films | Title match between Amazon Books and Movies_and_TV metadata | Already on disk |
| Film content | Letterboxd film dump (synopsis, genres, reviews) | Already on disk |
| Book content | Amazon Books metadata (title, genre path) | Already on disk; descriptions not kept, 1 re-stream if needed |
| Users in both domains | Amazon Books / Kindle vs Movies_and_TV | 6,561 users with >= 10 each [measured]; used only for evaluation in Q2 |
| Clothing images | Amazon Clothing metadata image URLs, sampled | Needs 1 re-stream keeping `images`; ~50k images |
| Fashion sub-categories with images | H&M Personalized Fashion (Kaggle) | 1 retailer, many garment types, the same customers [unverified, from memory]; images are large |
| No-shared-user transfer benchmark | NineRec, PixelRec | Raw text and cover images; for Q3 sanity checks |

## 5. Models (frozen, fit a 6 GB GPU)

- Text: a small sentence encoder, and an intermediate layer of a small LLM (to mirror the
  Plato's Key layer search).
- Image: a SigLIP/CLIP-class encoder, and an intermediate layer of a 2B VLM.
- Layer search is part of the method: the Plato's Key result came from specific layers.

## 6. Baselines and controls (from the earlier work)

- Rating-habit baseline: 1-of-40 top-1 0.36 (MovieLens), 0.18 (Letterboxd).
- Obscurity transfer, Books -> Movies, same users: r 0.33.
- Genre-share transfer, Books -> Movies: r up to 0.38.
- Every test also reports: shuffled anchors, random rotation, raw-feature map, and a map
  fitted on users (AlphaRec/EMCDR-style) as the supervised ceiling.

## 7. First experiment

Books <-> films, text on both sides, anchors from adaptations.
1. Build the anchor set (Wikidata + title match).
2. Embed both sides with 2-3 frozen encoders and several layers.
3. Q1: Procrustes on 80% of anchors, 1-of-40 on the rest, per layer pair.
4. Q2: with the best layer pair, map Amazon users' book-taste into film space, 1-of-40
   against their film-taste. Compare with the baselines in section 6.

Kill criterion: if held-out anchors retrieve near chance at every layer pair, the
cross-domain geometry is not shared at this scale, and Q2-Q5 stop.
