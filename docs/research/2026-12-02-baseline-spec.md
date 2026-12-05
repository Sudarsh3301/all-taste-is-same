# Spec: boring-variable baseline and model-free axis correlation (2026-12-02)

> Status: executed. Results in `2026-12-02-baseline-results.md`.

This spec is self-contained. A new coding session with no chat history must be able
to execute it. Read all of it before you write code.

## 0. Context in 6 lines

- Project: `D:\repo\taste-transfer` on a Windows desktop (standalone; no other repository
  is involved).
- Research question: does a person's taste carry from one item partition to another
  as "dispositions" (obscurity, era, contrarianism, breadth), not as items?
- Background: `docs/research/2026-12-01-portable-dispositions-thesis.md`,
  `docs/research/2026-12-02-dataset-audit.md`.
- Risk found in review: "transfer" can come from boring variables (activity, rating
  habit, popularity) that are not dispositions. This task measures that risk.
- Any later embedding map must beat the number this task produces, not chance (2.5%).
- This task does NOT train embeddings. CPU only.

## 1. Environment [measured 2026-12-02]

- Windows, PowerShell. Python 3.11.6 is `python` on PATH. RAM 23.7 GB.
- Installed: numpy 2.3.5, pandas 2.3.3, pyarrow 21.0.0, scikit-learn 1.8.0, scipy 1.17.0.
- Do not install other packages. Do not use the GPU.
- Run from the repo root: `python scripts\baseline_transfer.py --dataset movielens --seed 0`
- `data\` is gitignored. Do not commit anything under it.

## 2. Data (all paths relative to the repo root)

### MovieLens 32M (primary run)

- `data/movielens/ml-32m/ratings.csv`, header `userId,movieId,rating,timestamp`.
  32,000,204 rows, 200,948 users. Ratings 0.5-5.0 in 0.5 steps. Timestamp = Unix seconds.
  Load with `usecols` and dtypes int32 / float32 / int64.
- `data/movielens/ml-32m/movies.csv`, header `movieId,title,genres`.
  - Title ends with the year, for example `Toy Story (1995)`. Parse it with
    `r"\((\d{4})\)\s*$"`. Some titles have no year: keep NaN.
  - Genres are pipe-separated, for example `Adventure|Animation|Children`.
    `(no genres listed)` means no genres.
- NOT in ml-32m: runtime, language, Tag Genome. Do not use them.

### Letterboxd (second run, same code)

- `data/letterboxd_10m/train.parquet`, columns `user` (uint16), `movie_id` (uint32),
  `title` (str), `rating` (float32). 10,462,257 rows, 6,519 users. No timestamps.
  `title` is the Letterboxd URL slug (for example `zootopia-2`), not a display title.
  Only this file exists locally. Whether the source has another split is [unverified].
- `data/letterboxd_films/full_dump.jsonl`: 847,209 lines, 1 JSON object per line.
  - Join key: `url.rstrip("/").rsplit("/", 1)[-1]` equals the parquet `title`.
  - 29,404 slugs appear more than once [measured]. Keep the first occurrence.
  - `genres`: a list of str, or null (208,352 nulls) [measured].
  - `year`: a str such as `"1985"`, or null (76,417 nulls) [measured].
  - `rating` (crowd average): a str such as `"4.62 out of 5"`, or null. Do not use it.
    Compute the film mean from fit users instead (section 4).
  - 94.8% of ratings join [measured]. Drop the ratings that do not join, and report
    how many you drop.
- For Letterboxd, drop the `first` and `last` variables (no timestamps).

## 3. Partition

- Side A: films whose genres contain `Animation`.
- Side B: films whose genres do not contain `Animation` or `Documentary`, and that
  have at least 1 genre.
- Films with no genres are in neither side.
- Keep users with at least 20 ratings on side A AND at least 20 on side B.
  Expected: about 29,735 users (MovieLens), about 5,720 (Letterboxd) [measured in the
  audit, which kept no-genre films on side B; your count will be a little lower].

## 4. Split and film statistics

- Shuffle the kept users with `numpy.random.default_rng(seed)`. First 80% = fit,
  last 20% = test.
- Film statistics come from fit users only, over all their ratings on both sides:
  - `film_count`: number of fit-user ratings of the film.
  - `film_mean`: mean fit-user rating of the film.
- If a test user rates a film that no fit user rated: `film_count` = 0 and
  `film_mean` = NaN. Use `log1p(film_count)`. Skip NaN in the contrarian mean.

## 5. Part 1: boring-variable baseline (1-of-40 retrieval)

Per user, per side, compute:

| Name | Definition |
|---|---|
| count | `log(number of ratings on the side)` |
| mean | mean rating |
| spread | population std of ratings (0 if all equal) |
| popularity | mean of `log1p(film_count)` over the user's films on the side |
| first | first timestamp on the side, in years (MovieLens only) |
| last | last timestamp on the side, in years (MovieLens only) |

Steps:

1. Build `XA` (side-A variables) and `XB` (side-B variables) for all kept users.
2. Standardise each column with the mean and std of fit users. Apply them to test users.
3. Fit `sklearn.linear_model.Ridge(alpha=1.0)` from XA to XB on fit users.
4. Predict `XB_hat` for test users.
5. Retrieval for each test user u:
   - Candidates are the true `XB[u]` plus 39 other test users' `XB`.
   - Matched distractors: draw the 39 from test users in the same decile of
     side-A count as u. The deciles come from test users. If a decile has fewer than
     40 users, draw from the 2 nearest deciles.
   - Score is the cosine similarity between `XB_hat[u]` and each candidate.
   - Rank: 1 + the number of candidates with a strictly higher score than the true
     one. Count ties against the true one (pessimistic).
6. Metrics: top-1 accuracy, MRR. 95% CI from 1,000 bootstrap resamples of test users.
   Use the same `rng` (seeded).

Run 4 conditions and report each:

| Condition | Prediction | Distractors |
|---|---|---|
| `baseline_matched` | Ridge | matched by count decile |
| `baseline_random` | Ridge | random test users |
| `shuffled_matched` | Ridge, but the true B of u is replaced by the B of a random other test user | matched |
| `identity_matched` | `XB_hat = XA` (no fit; same variables on both sides) | matched |

## 6. Part 2: model-free axes, per-user correlation across sides

Per user, per side, compute these scores. "Percentile" means the rank of the film's
value among all films on that side that fit users rated, scaled to [0, 1].

| Axis | Definition |
|---|---|
| obscurity | 1 - mean popularity percentile (by `film_count`) of the user's films |
| era | mean release-year percentile of the user's films (skip films with no year) |
| contrarian | mean of (user rating - `film_mean`) |
| breadth | distinct genres the user rated on the side / distinct genres on the side |

Steps, on test users only:

1. `r_raw`: Spearman correlation of the axis between side A and side B.
2. Reliability: split each user's side-A films at random (seeded) into 2 halves.
   Compute the axis on each half. Correlate across users. Apply Spearman-Brown:
   `rel = 2r / (1 + r)`. Do the same for side B.
3. `r_corrected = r_raw / sqrt(rel_A * rel_B)`. If either rel <= 0, report NaN.
4. `r_partial`: regress each side's axis on side-A count, mean and spread (OLS).
   Take the residuals. Spearman-correlate the residuals.

## 7. Outputs

- `scripts/baseline_transfer.py`: 1 file. Flags: `--dataset {movielens,letterboxd}`,
  `--seed INT` (default 0), `--sample INT` (optional: keep only this many users,
  for quick runs), `--selfcheck`.
- `data/results/baseline_<dataset>_seed<seed>.json`. Create the folder if missing.
  Keys:
  - `dataset`, `seed`, `n_users_kept`, `n_fit`, `n_test`, `n_ratings_dropped_no_join`
  - `part1`: for each condition, `{top1, top1_ci, mrr, mrr_ci}`
  - `part2`: for each axis, `{r_raw, rel_A, rel_B, r_corrected, r_partial}`
  - `runtime_seconds`
- Print the same numbers as 2 markdown tables to stdout.

## 8. Acceptance checks (all must pass)

1. `python scripts\baseline_transfer.py --dataset movielens --selfcheck` runs on
   `--sample 1000` and asserts:
   - `shuffled_matched` top-1 is between 0.01 and 0.05.
   - Side A and side B share no movieId.
   - Fit and test users do not overlap.
   - Film statistics use no test-user rating (assert on the row counts).
2. Full MovieLens run with seeds 0, 1 and 2. Report the spread across seeds.
3. Full Letterboxd run with seed 0.
4. No file outside `scripts/`, `data/results/` and `docs/research/` changes.

## 9. Interpretation (record observations; do not pick an outcome in advance)

- `baseline_matched` close to `shuffled_matched`: boring variables carry little.
  The 1-of-40 embedding test is worth building.
- `baseline_matched` well above chance: this number is the bar for any embedding map.
- `baseline_random` much higher than `baseline_matched`: activity alone does a lot
  of the work.
- Only obscurity keeps a large `r_partial`: the thesis is at risk of reducing to
  mainstreaminess.
- Several axes keep `r_corrected` and `r_partial` high: support for the strong
  (percentile-identity) form, within films only. This does NOT show cross-domain transfer.

## 10. Report

Write `docs/research/2026-12-0X-baseline-results.md` (use the run date). Include:
the tables, the seed spread, the dropped-row counts, observations, and open hypotheses
with alternatives. Grade every claim [measured], [source] or [unverified].
Do not write a plan that assumes one direction.

## 11. Rules for the executing session

- Show every file you create or change (a diff or the full new file).
- Do not commit unless the user asks. Commit messages must not mention this spec,
  and must not add a Co-Authored-By line or a session link.
- Code comments must not reference this spec.
- Do not edit the thesis, the design document or the audit note.
- If a measured count differs a lot from the expected counts in sections 2-3, stop
  and report it before you continue.

## 12. Out of scope

- Embedding maps (CCA, ridge, MLP) on learned user vectors. That is the next task.
- Amazon: blocked until the item metadata download (needed for the gender control).
- The test of the taste passport against text memory.
