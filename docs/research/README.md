# Taste transfer research (2026-12-01 to 2026-12-03)

Question: can a person's taste carry from one domain to another (films, books, products),
and through what? All numbers are [measured] on local data; details in the linked notes.

## Headline results

| Claim | Evidence | Note |
|---|---|---|
| Through the Platonic Representation Hypothesis: taste behaviour shares local structure with LLM text, and books share it with films; absolute geometry is not shared | Map-free mutual kNN (k = 10, shuffled null): Gemma 4 12B vs Letterboxd taste 0.116 (null 0.002) at 6,000 films, above genre + year (0.074); Qwen3-1.7B 0.061. Book text vs film text 0.098 (null 0.006) with or without per-domain alignment; the alignment lifts cross-domain retrieval 0.542 -> 0.714 | `2026-12-05-prh-lens.md` |
| A route with zero shared users serves niche users at least as well as a trained recommender | Q5 niche users, books -> films, Recall@20: popularity 0.0060; Qwen3-1.7B layer 22 with per-domain alignment 0.0140-0.0147; EASE fit on ~20,000 shared users 0.0120 (paired difference +0.0003 to +0.0037). Selected on the test set; EASE not tuned past lambda 4,000 | `niche-route-architecture` §4-6 |
| Reading each item relative to its own domain is the step that carries the gain | Naive route 0.0090 -> about 0.014 on Q5; own library AUC 0.713 -> 0.83-0.85. The literal thesis rule (percentile inside each category) is as good as CORAL or whitening. Keeping only book-film shared directions loses signal | `niche-route-architecture` §5-6 |
| It works for one real person, and is specific to him | 85 liked films rank the user's own books: AUC 0.853 (PCA 128, percentile), 0.836 within popularity deciles; random film-fan profiles 0.437. Adaptations kept (removing them moved the naive result by less than 0.01) | `niche-route-architecture` §3, §6 |
| Only content routes do not depend on popularity | Recall@20 by niche quintile: popularity 0.091 -> 0.006; behaviour routes drop with it; content routes stay flat (true largely by construction) | findings summary §5 |
| A frozen LLM layer predicts a behaviour-only taste space, within one domain | Qwen3-1.7B layer 22 -> Letterboxd taste space, near-linear map: 0.526 top-1 of 40 (chance 0.025); 0.390 without titles; 100 pairs give 0.294; beats genre/year/popularity (0.228) and TF-IDF (0.160). Same area as AlphaRec | §8-9 |
| A larger general LLM reads film taste much better | Within-film key, same 6,000 films and split: Gemma 4 12B layer 40 0.752 vs Qwen3-1.7B layer 22 0.516; the gain holds for the most obscure fifth (0.682 vs 0.482). Size, family and training changed together; titles included | `2026-12-04-gemma-stream-results.md` |
| Raw LLM layers beat a retrieval-trained embedding model on this route | PCA 128 + percentile: Qwen3-1.7B layer 22 vs Qwen3-Embedding-0.6B: Q5 0.0141 vs 0.0126; own library AUC 0.853 vs 0.728 | `niche-route-architecture` §7a |
| A larger LLM layer lifts the route | Same pipeline, layer 22 of 28: Qwen3-0.6B vs Qwen3-1.7B: Q5 0.0108 vs 0.0141 (CIs do not overlap); own library AUC 0.786 vs 0.853. 2 models of 1 family | `niche-route-architecture` §7b |
| Separate platforms' taste spaces align | Letterboxd films <-> Amazon books, rotation fit on public adaptation anchors only: 5-7x chance; ~90% of a user-fit map | §2, §7 |

Metric note: on 1-of-40 identification the content route beats a user-fit map (0.086 vs 0.062);
on Recall@20 over all users the user-fit map wins (0.0163 vs 0.0065). Both are in §2 and §4.

Did not hold: LLM layer as a zero-anchor hub between platforms (0.086 < 0.10 threshold);
"taste models converge toward the LLM" (explained by less noise); hand-made dispositions
across media and physical goods; adaptive popularity gating; mapping book content into the
Letterboxd taste space for the Amazon target; multi-interest scoring after alignment;
the user written as 1 text query instead of the mean of item vectors.

## Documents

| File | What | Status |
|---|---|---|
| `2026-12-05-prh-lens.md` | The project as a position on the Platonic Representation Hypothesis: map-free alignment tests | current |
| `2026-12-03-niche-route-architecture.md` | Zero-shared-user route: controls, Q5 vs EASE, alignment and architecture tests, review | current, start here |
| `2026-12-02-findings-summary.md` | All results, sections 1-10 | current |
| `2026-12-04-gemma-stream-results.md` | Gemma 4 12B layer-streamed film key, popularity bands | current |
| `2026-12-03-llm-taste-key-design.md` | LLM-layer design + review revision | executed (§8-9) |
| `2026-12-03-kafka01-library-eval.md` | Film taste vs the user's own book library | private, not published |
| `2026-12-03-kafka01-profile.md` | Niche position, re-rating drift, taste-space picks | private, not published |
| `2026-12-03-kafka01-books.md` | Book picks per taste cluster | private, not published |
| `2026-12-02-three-routes-results.md` | Semantic vs rotation vs hybrid; user transfer | current |
| `2026-12-02-platos-key-realignment.md` | Aim and plan after moving to representations | partly superseded |
| `2026-12-02-sota-models.md` | Encoders, multimodal, rec foundation models | reference |
| `2026-12-02-baseline-spec.md`, `-baseline-results.md` | Rating-habit baseline, model-free axes (films) | done |
| `2026-12-02-amazon-axes-results.md`, `-amazon-selectivity-genres-results.md` | Axes across Amazon categories, book genres | done |
| `2026-12-02-dataset-audit.md` | Which datasets support the test | done |
| `2026-12-01-portable-dispositions-thesis.md` | Original thesis | superseded in part |
| `2026-12-02-taste-extractor-design.md` | Personal data instrument (only `rerate.py` built) | parked |

## Scripts (run from the project root `D:\repo\taste-transfer`, in this order)

| Step | Script | Produces |
|---|---|---|
| Data | `amazon_meta_stream.py <Category...>`, `books_desc_stream.py --all` | stripped Amazon metadata (no raw files saved) |
| Baselines | `dataset_audit.py`, `baseline_transfer.py`, `amazon_axes.py`, `amazon_selectivity.py`, `amazon_genres.py` | §1 tables |
| Anchors + spaces | `anchors_wikidata.py`, `anchors_match.py`, `books_desc_stream.py`, `taste_spaces.py` | `data/anchors/`, `data/spaces/` |
| Routes | `three_routes.py`, `user_transfer.py`, `scale_semantic.py`, `item_level.py`, `adaptive_blend.py` | §2-6 |
| Plato's Key | `plato_curves.py`, `llm_hidden.py <models>`, `llm_key.py <models>` | §7-9 |
| Personal | `personal_profile.py user_<name>`, `personal_books.py user_<name>`, `personal_library_eval.py user_<name>` | `kafka01-*` notes |
| PRH lens | `prh_alignment.py` | `prh-lens` note |
| Niche route | `q5_llm.py`, `q5_ease.py`, `q5_upgrades.py`, `arch_upgrades.py [dims] [raw=...]`, `encoder_swap.py emb06b or qwen06b`, `text_query.py` | `niche-route-architecture` note |

Also in the project root: `rerate.py` (Streamlit app for blind re-rating; log in `my_taste/`).
Dependencies: `requirements-research.txt`. GPU: tested on an RTX 3050 (6 GB).

## Data (gitignored, about 11 GB)

| Folder | Contents |
|---|---|
| `data/letterboxd_10m/`, `data/letterboxd_films/` | Letterboxd 10M ratings (6,519 users), film dump (847k films) |
| `data/movielens/ml-32m/` | MovieLens 32M |
| `data/amazon2023/` | 5-core rating files (12 categories), stripped metadata |
| `data/anchors/` | Wikidata adaptations, matched anchors, anchor book descriptions |
| `data/spaces/` | Taste spaces, text-embedding caches |
| `data/llm_hidden/` | Qwen3-1.7B layer states kept for the book picks (1.3 GB); rerun `llm_hidden.py` for the rest |
| `data/results/` | JSON results and logs |

Private, gitignored: `user_*/` (Letterboxd exports), `my_taste/` (re-rating log, book library).
