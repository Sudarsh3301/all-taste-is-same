# Baseline results: boring variables and model-free axes (2026-12-02)

Script: `scripts/baseline_transfer.py`. Raw output: `data/results/baseline_<dataset>_seed<seed>.json` (gitignored).
Grades: [measured] = produced by the script in this run. [source] = taken from the spec. [unverified] = reasoning or guess, not tested.

## 1. Setup

- Side A = Animation films. Side B = films with at least 1 genre and no Animation or Documentary. [source]
- Users need 20 or more ratings on each side. Split 80/20 by seeded shuffle. [source]
- Candidates: 1 true B vector plus 39 distractors. Chance top-1 = 0.025. [source]

| Item | MovieLens 32M | Letterboxd 10M |
|---|---|---|
| Users kept | 29,735 (fit 23,788, test 5,947) [measured] | 5,720 (fit 4,576, test 1,144) [measured] |
| Ratings dropped, no film metadata join | 0 [measured] | 547,013 of 10,462,257 = 5.2% [measured] |
| Ratings in neither side (no genre, or Documentary only) | 479,750 [measured] | 449,001 [measured] |
| Variables in Part 1 | 6 (with first, last) | 4 (no timestamps) |
| Runs | seeds 0, 1, 2 | seed 0 |

The kept-user counts equal the counts expected in the spec (29,735 and 5,720). The spec said they would be "a little lower". They are not. [measured]

## 2. Part 1: boring-variable baseline

### MovieLens, mean over seeds 0, 1, 2 (range in brackets)

| Condition | top-1 | MRR |
|---|---|---|
| baseline_matched | 0.361 (0.357 to 0.368) | 0.534 (0.530 to 0.539) |
| baseline_random | 0.410 (0.404 to 0.419) | 0.580 (0.575 to 0.586) |
| shuffled_matched | 0.021 (0.020 to 0.023) | 0.094 (0.093 to 0.096) |
| shuffled_pooled (extra) | 0.025 (0.024 to 0.027) | 0.108 (0.107 to 0.110) |
| identity_matched | 0.347 (0.340 to 0.350) | 0.508 (0.504 to 0.511) |

The 95% bootstrap CI for one seed is about +/- 0.012 on top-1. The seed range is smaller than the CI. [measured]

### Letterboxd, seed 0

| Condition | top-1 [95% CI] | MRR [95% CI] |
|---|---|---|
| baseline_matched | 0.181 [0.160, 0.201] | 0.339 [0.320, 0.358] |
| baseline_random | 0.239 [0.213, 0.263] | 0.410 [0.389, 0.431] |
| shuffled_matched | 0.011 [0.005, 0.018] | 0.080 [0.073, 0.088] |
| shuffled_pooled (extra) | 0.012 [0.006, 0.019] | 0.094 [0.086, 0.102] |
| identity_matched | 0.170 [0.149, 0.192] | 0.326 [0.307, 0.345] |

## 3. Part 2: model-free axes (test users)

### MovieLens, mean over seeds 0, 1, 2 (range in brackets)

| Axis | r_raw | r_corrected | r_partial |
|---|---|---|---|
| obscurity | 0.578 (0.574 to 0.584) | 0.641 (0.635 to 0.648) | 0.522 (0.508 to 0.532) |
| era | 0.876 (0.872 to 0.879) | 0.902 (0.897 to 0.905) | 0.872 (0.869 to 0.875) |
| contrarian | 0.768 (0.764 to 0.775) | 0.807 (0.802 to 0.813) | 0.386 (0.378 to 0.392) |
| breadth | 0.331 (0.318 to 0.343) | 0.465 (0.446 to 0.480) | 0.226 (0.204 to 0.238) |

Reliability on MovieLens (seed 0): rel_A 0.84 / 0.95 / 0.92 / 0.65 and rel_B 0.97 / 0.99 / 0.98 / 0.76 for obscurity / era / contrarian / breadth. [measured]

### Letterboxd, seed 0

| Axis | r_raw | rel_A | rel_B | r_corrected | r_partial |
|---|---|---|---|---|---|
| obscurity | 0.651 | 0.914 | 0.983 | 0.687 | 0.621 |
| era | 0.788 | 0.942 | 0.993 | 0.815 | 0.762 |
| contrarian | 0.799 | 0.948 | 0.989 | 0.826 | 0.548 |
| breadth | 0.367 | 0.877 | 0.622 | 0.496 | 0.006 |

## 4. Observations

1. Boring variables alone retrieve the true side-B vector far above chance. MovieLens top-1 is 0.36 against 0.025 (about 14 times). Letterboxd top-1 is 0.18 (about 7 times). Any embedding map must beat these numbers, not chance. [measured]
2. Activity does part of the work. Random distractors raise top-1 by 0.05 (MovieLens) and 0.06 (Letterboxd) over matched distractors. [measured]
3. Copying the side-A variables (`identity_matched`) gets within 0.014 (MovieLens) and 0.011 (Letterboxd) top-1 of the Ridge map. The Ridge map adds little over identity. [measured]
4. The shuffled controls sit near chance, so the retrieval code has no obvious leak. [measured] See section 6 for the small differences from 0.025.
5. Obscurity is not the only axis that keeps a large `r_partial`. Era keeps 0.87 (MovieLens) and 0.76 (Letterboxd). Obscurity keeps 0.52 and 0.62. [measured]
6. Contrarian drops from 0.77 to 0.39 (MovieLens) and from 0.80 to 0.55 (Letterboxd) after the control for count, mean and spread. Part of that axis comes from the rating habit. [measured]
7. Breadth is the weakest axis. On Letterboxd, `r_partial` is 0.006. Count explains all of its raw correlation there. [measured]
8. On Letterboxd, `rel_B` for breadth is 0.62. The corrected value 0.496 divides by a low reliability and is the least certain number in the tables. [measured for rel_B; the uncertainty claim is [unverified]]
9. These results are within one set of films. They do not show transfer across domains. [source]

## 5. Open hypotheses and alternatives

| Hypothesis | Alternative | Test not yet run |
|---|---|---|
| MovieLens top-1 is high because `first` and `last` timestamps carry most of the signal. | The same is true of the other four variables. Letterboxd is lower for other reasons (user pool, rating scale use). | Drop `first` and `last` on MovieLens and repeat. [unverified] |
| Era transfers because it is a stable user trait. | Era reflects when the user joined and what the site showed them. A recent user rates recent films on both sides. | Control era for the first-rating date. [unverified] |
| Era `r_partial` stays high because era is independent of count, mean and spread. | Era is tied to popularity, which the partial does not control for. | Add the obscurity score to the partial controls. [unverified] |
| The 14 times lift comes from many variables that each add a little. | One variable (for example `mean`) gives most of the lift. | Run Ridge on one variable at a time. [unverified] |

## 6. Deviations and caveats

- Extra condition `shuffled_pooled`. In `shuffled_matched`, the swapped-in true vector comes from any test user. The distractors come from the decile of user u. The two sets have different distributions. A model that predicts count then scores the distractors above the true vector. This fits the MovieLens top-1 of 0.021 (below 0.025). In `shuffled_pooled` the swapped-in vector comes from the same pool as the distractors. MovieLens top-1 there is 0.025. [measured for the values; the explanation is [unverified]]
- Letterboxd shuffled top-1 is 0.011 to 0.012. The CI upper bounds (0.018, 0.019) are below 0.025. A debug rerun with a different random stream gave top-1 0.017, mean rank 20.6 (uniform is 20.5), no ties and no NaN. I did not find a cause. Sampling noise is the likely cause. [measured for the debug run; the cause is [unverified]]
- `identity_matched` uses side-A variables standardised with side-A fit statistics. It does not use side-B statistics. [measured design choice]
- Film statistics count only ratings on side A and side B. Ratings of films in neither side are not used. [measured design choice]
- Breadth for Letterboxd uses the genres of the films that appear in the parquet file. It does not use the full dump. [measured design choice]
- `--selfcheck` writes no JSON file. A sampled run must not overwrite a full result. [measured design choice]
- Selfcheck (MovieLens, 1,000 users) passed on the final script. Its shuffled top-1 asserts used 200 test users, so that assert has a wide margin of noise. [measured]

## Follow-up (2026-12-02, same day)

Command: `python scripts\baseline_transfer.py --dataset <ds> --seed 0 --followup`.
JSON: `data/results/baseline_<ds>_seed0_followup.json`. The original Part 1 and Part 2
numbers reproduced exactly [measured].

### Which side-A variable carries the Part 1 baseline (top-1 after the variable is dropped)

| Dropped | MovieLens | Letterboxd |
|---|---|---|
| none | 0.369 | 0.161 |
| count | 0.356 | 0.149 |
| mean | 0.247 | 0.095 |
| spread | 0.259 | 0.087 |
| popularity | 0.306 | 0.118 |
| first date | 0.290 | n/a |
| last date | 0.287 | n/a |

Single distractor draw; the 95% CI is about +/-0.012 (MovieLens) and +/-0.02 (Letterboxd).

### Repeated null (pooled shuffle, 20 draws)

| | MovieLens | Letterboxd |
|---|---|---|
| top-1 | 0.0251 (n = 118,940) | 0.0243 (n = 22,880) |
| chi-square p, ranks uniform on 1..40 | 0.15 | 0.052 |

### Part 2 with more controls (Spearman)

`dates` = count, mean and spread, plus first and last rating date (MovieLens only).
`unique` = `dates` controls plus the other 3 axes on the same side.

| Axis | r_partial (before) ML / LB | r_partial_dates ML / LB | r_partial_unique ML / LB |
|---|---|---|---|
| obscurity | 0.526 / 0.621 | 0.582 / 0.621 | 0.522 / 0.593 |
| era | 0.873 / 0.762 | 0.574 / 0.762 | 0.527 / 0.723 |
| contrarian | 0.392 / 0.548 | 0.400 / 0.548 | 0.341 / 0.509 |
| breadth | 0.238 / 0.006 | 0.217 / 0.006 | 0.177 / 0.002 |

Obscurity-era Spearman within a side: MovieLens 0.22 (A), -0.04 (B); Letterboxd -0.12 (A), -0.23 (B).

### Observations

1. Rating dates explain a large part of the MovieLens era correlation: 0.873 -> 0.574.
   Letterboxd has no dates, so its era value (0.76) has no such control.
2. Obscurity, era and contrarian keep r about 0.34-0.72 after all controls, on both
   datasets. Breadth does not carry across on Letterboxd.
3. Obscurity and era are only weakly linked within a side, so they are not one axis.
4. The Part 1 baseline rests mostly on rating mean and spread (a rating-scale habit),
   then on dates and popularity. Activity (count) adds little once distractors match on it.
5. The single-draw Letterboxd null of 0.012 was not reproduced: 20 draws give 0.0243.
   Uniformity is borderline (p = 0.052) and not fully settled.

### Open hypotheses

- H-f1: An embedding map trained on raw ratings learns mostly the rating-scale habit.
  Alternative: centring ratings per user per side removes it, and the map then tracks
  the axes above.
- H-f2: Letterboxd era is partly a "watch new releases" habit. It cannot be separated
  without timestamps (the Letterboxd diary export has dates for one user only).
- H-f3: These axes carry across film partitions; this says nothing yet about other domains.
