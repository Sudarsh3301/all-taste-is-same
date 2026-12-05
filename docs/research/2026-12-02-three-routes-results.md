# Three routes, book -> film adaptation retrieval: results (2026-12-02)

Scripts: `anchors_wikidata.py`, `anchors_match.py`, `books_desc_stream.py`, `taste_spaces.py`,
`three_routes.py`. Output: `data/results/three_routes.json`, `three_routes_notext.json`.

## Setup [measured]

- Anchors: Wikidata film "based on" written work (14,205 films, 9,914 works), matched to
  Letterboxd films (title + year within 1) and Amazon Books items (core title + author
  surname in the store field): 3,546 pairs, 2,132 works. One film per work (most rated in
  Letterboxd). Usable with both taste vectors and both texts: 1,436 works.
- Film taste space: Letterboxd 10M, films with >= 20 ratings (41,960), binary matrix,
  columns scaled by popularity^-0.5, rows L2-normalised, SVD k = 64.
- Book taste space: Amazon Books 5-core (495,063 items), same recipe. Other platform,
  other users. A work's vector is the popularity-weighted mean of its editions.
- Text: BAAI/bge-small-en-v1.5. Films: Letterboxd synopsis, title removed. Books: Amazon
  description + features (96.1% non-empty), title removed.
- Evaluation: 1-of-40, 5-fold CV over anchors, 3 seeds. Distractors are other test-fold
  anchors' films, random or matched on film popularity decile.

## Results (chance top-1 = 0.025)

| Route | top-1 random | top-1 popularity-matched | MRR |
|---|---|---|---|
| semantic (shared text encoder, no fitting) | 0.473 | 0.466 | 0.573 |
| plato_orth (rotation between taste spaces) | 0.119 | 0.097 | 0.240 |
| plato_ridge (general linear map) | 0.128 | 0.110 | 0.260 |
| hybrid (taste -> text -> taste, zero anchors) | 0.043 | 0.049 | 0.142 |
| semantic + plato (z-scored sum) | 0.390 | 0.398 | 0.519 |
| control: rotation on shuffled pairs | 0.028 | 0.024 | 0.112 |
| control: popularity only | 0.025 | 0.003 | 0.111 |

Run without the text requirement (1,441 anchors): plato_orth 0.115, plato_ridge 0.130,
hybrid 0.050, shuffled 0.027.

## Observations

1. Two taste spaces learned separately, on different platforms, users and domains, align
   under a rotation at about 4-5x chance. Shuffled pairs and popularity are at chance.
2. Semantic matching is far stronger on this task (0.47). Adaptation retrieval asks
   "which film tells this story", and the synopsis and book description share plot and
   character names. The task favours content matching by construction.
3. Adding the rotation score to the semantic score lowers accuracy (0.39).
4. The zero-anchor hybrid route is above chance (about 2x) but weak.

## What this does and does not answer

- It answers Q1 of the realignment note: the taste geometries share structure.
- It does not answer which route carries a person's taste. That needs users who appear in
  both domains (Q2). On that task the semantic route has no shared plot to exploit.

## User transfer, books -> films (2026-12-02, same day)

Script: `scripts/user_transfer.py`. Output: `data/results/user_transfer.json`.

Setup [measured]: Amazon Movies_and_TV items with a title (115,103) matched to Letterboxd
films by cleaned title: 38,499 items -> 15,817 distinct films (ambiguous titles kept only if
the top film has >= 3x the ratings of the next). Users with >= 5 liked (rating >= 4) books
and >= 5 liked mapped films: 25,144. Task: given a user's books, pick their film profile out
of 40 users' film profiles; distractors matched on the decile of the number of films.
5-fold CV, 3 seeds.

| Route | Uses users? | Uses anchors? | top-1 | MRR |
|---|---|---|---|---|
| semantic (book title + genre text vs film synopsis text) | no | no | 0.086 | 0.200 |
| supervised ridge, book taste -> film taste | yes | no | 0.062 | 0.176 |
| plato_orth, rotation fit on adaptation anchors | no | yes | 0.055 | 0.165 |
| hybrid, taste -> text -> taste | no | no | 0.040 | 0.137 |
| semantic + plato (z-scored sum) | no | yes | 0.081 | 0.201 |
| semantic + supervised | yes | no | 0.085 | 0.207 |
| control: shuffled users | | | 0.024 | 0.107 |
| control: popularity only | | | 0.026 | 0.111 |

Chance = 0.025. Random distractors give the same values within 0.004.

### Observations

1. The semantic route is the strongest for users too (3.4x chance), without users or anchors.
   It beats a map fitted on about 20,000 users.
2. The anchor-only rotation reaches 2.2x chance and about 90% of the user-fitted map
   (0.055 vs 0.062), with no user data.
3. Adding the rotation or the user-fitted map to the semantic route adds almost nothing
   (MRR 0.200 -> 0.201 / 0.207).
4. Both taste spaces here are small (SVD, k = 64) and the encoder is small (bge-small).

### Open questions

- Scale: the convergence hypothesis predicts better alignment from stronger models.
  Neither the behaviour models nor the encoder here are strong.
- The semantic route's book text is title + genre path. Part of its signal is genre
  overlap, which the earlier tests measured directly.
