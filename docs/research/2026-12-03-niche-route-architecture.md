# The zero-shared-user taste route: niche users, controls and architecture (2026-12-03)

Status: observations and hypotheses. Not a plan.
All numbers are [measured] on local data unless marked otherwise. Sources are marked [source].

## 1. Question

Can a route that uses no user who rated both domains carry a person's taste from one domain
to another (books -> films, films -> books)? How does it compare with popularity and with a
trained recommender, for the users that popularity serves worst? Which parts of the route
carry the gain?

## 2. Test sets

| Test | What | Metric | Scripts |
|---|---|---|---|
| Q5 niche users | 5,028 Amazon users (most niche fifth by mean log popularity of their liked films). Input: up to 10 liked books (random, seed 0). Rank 14,812 films. Same users, folds and targets as `item_level.py`. | Recall@20, paired bootstrap 95% CI | `q5_llm.py`, `q5_ease.py`, `q5_upgrades.py`, `arch_upgrades.py` |
| Own library | Input: the user's 85 liked Letterboxd films. Rank a 30,000-book Amazon catalogue; positives = 111 owned books. | AUC, AUC within popularity deciles, mean AUC of random 85-film profiles | `personal_library_eval.py`, `arch_upgrades.py` |

Known limits of the Q5 set:
- The target is Amazon DVD purchases rated 4-5. Purchases carry household, gift and tie-in
  signals, not only taste.
- Q5 is defined from the target side (film popularity). A product cannot select these users
  that way. An input-side split was not run.
- The variants below were selected on the same 2 test sets (winner's curse risk; the margins
  between the top variants are inside the noise).

## 3. Control: is the library result the user's taste, or a generic film profile?

Same space and positives as `personal_library_eval.py` (naive route, all books):

| Profile | AUC |
|---|---|
| The user's 85 liked films | 0.713 |
| Mean of all 10,000 Letterboxd films in the domain sample | 0.538 |
| 85 random films, 200 draws | mean 0.533, 5-95% 0.499-0.567, max 0.588 |

Observation: the user's profile is above every random profile. The signal is specific to the
user, not to "a film lover".

## 4. Q5: naive LLM route, popularity and EASE

| Route (Q5, 5,028 users) | Recall@20 | 95% CI |
|---|---|---|
| Popularity | 0.0060 | 0.0053-0.0068 |
| bge-small content route (all liked books) | 0.0078 | 0.0069-0.0088 |
| Qwen3-1.7B layer 22, naive (centroid cosine, 1 shared centre) | 0.0090 | 0.0079-0.0101 |
| EASE on 1 joint matrix (10,000 books + 14,812 films), fit on ~20,000 shared users | 0.0120 | 0.0108-0.0133 |

- Naive LLM minus popularity: +0.0030 (CI +0.0017 to +0.0042).
- Naive LLM minus EASE: -0.0030 (CI -0.0046 to -0.0013).
- EASE caveats: lambda 4,000 was the top of the grid and the tuning score was still rising
  (250: 0.0230, 1,000: 0.0251, 4,000: 0.0263); 1,071 of 5,028 Q5 users had none of the
  10,000 books in the EASE matrix. EASE was not tuned further on purpose: the aim of this work
  is the zero-shared-user route, and EASE is a reference point only.

## 5. The upgrade that carries the gain: per-domain alignment

Book texts and film texts occupy different regions of the LLM space. The naive route centres
both domains on 1 shared mean, so a domain offset enters every cosine. LLM-RecG (2025) calls
this "domain semantic bias" and trains a loss against it [source: arXiv 2501.19232].
Here the correction uses only item statistics of each domain (no users, no training).

Q5, paired with the same users and book samples (`q5_upgrades.py`):

| Variant (all zero shared users) | Recall@20 | Minus EASE, 95% CI |
|---|---|---|
| Naive | 0.0090 | -0.0046 to -0.0015 |
| Centre each domain on its own mean | 0.0123 | -0.0014 to +0.0019 |
| Centre + scale each dimension per domain | 0.0140 | +0.0003 to +0.0037 |
| + mean of the 3 best-matching books | 0.0143 | +0.0006 to +0.0040 |
| + max over 3 k-means interests | 0.0141 | +0.0004 to +0.0037 |
| Map into the Letterboxd taste space (AlphaRec-style ridge, film items only) | 0.0095 | (vs naive: -0.0009 to +0.0020) |
| Centre per domain + taste map, z-sum | 0.0132 | n/a |

Library test, same correction (`arch_upgrades.py`, PCA 64): AUC 0.713 -> 0.828,
popularity-matched 0.720 -> 0.786. After the correction, random film profiles score below
chance (mean about 0.41): the user's library is far from what a generic film profile predicts.

Observations:
1. The per-domain correction gives the main gain on both test sets.
2. Multi-interest scoring adds little on Q5 (inside the noise) and loses on the library test
   (whitened mean 0.828; 4 clusters 0.779; top 3 0.746).
3. The behaviour-learned Letterboxd map does not help on the Amazon target. Hypothesis: a map
   learned from Letterboxd taste does not match Amazon purchase behaviour [unverified].

## 6. Alignment method and space size

`arch_upgrades.py`. Domain statistics from the `llm_hidden` domain samples (10,000 films,
10,000 books, 1,441 anchor pairs). Q5 EASE reference 0.0120, popularity 0.0060.

| Alignment, per domain | PCA | Q5 Recall@20 | Library AUC | Pop.-matched | Random profiles |
|---|---|---|---|---|---|
| Naive (shared centre) | 64 | 0.0090 | 0.713 | 0.720 | 0.538 |
| Centre + scale | 64 | 0.0140 | 0.828 | 0.786 | 0.411 |
| Percentile per dimension (quantile -> normal) | 64 | 0.0136 | 0.834 | 0.795 | 0.419 |
| Full covariance (CORAL) | 64 | 0.0141 | 0.826 | 0.785 | 0.428 |
| Remove top 2 directions, then scale (all-but-the-top) | 64 | 0.0130 | 0.832 | 0.800 | 0.424 |
| CORAL, then 16 shared book-film directions (CCA on adaptations) | 64 | 0.0098 | 0.727 | 0.689 | 0.392 |
| CORAL, then 32 shared directions | 64 | 0.0132 | 0.779 | 0.737 | 0.392 |
| Centre + scale | 128 | 0.0145 | 0.849 | 0.831 | 0.429 |
| Percentile per dimension | 128 | 0.0141 | 0.853 | 0.836 | 0.437 |
| CORAL | 128 | 0.0141 | 0.822 | 0.801 | 0.442 |
| All-but-the-top | 128 | 0.0136 | 0.858 | 0.844 | 0.433 |
| Centre + scale | 256 | 0.0147 | 0.806 | 0.789 | 0.462 |
| Percentile per dimension | 256 | 0.0144 | 0.808 | 0.791 | 0.464 |
| CORAL | 256 | 0.0147 | 0.795 | 0.774 | 0.469 |
| Centre + scale | 2,048 (no reduction) | 0.0141 | 0.679 | 0.673 | 0.500 |
| Percentile per dimension | 2,048 | 0.0139 | 0.679 | 0.675 | 0.500 |
| CORAL | 2,048 | 0.0146 | 0.708 | 0.698 | 0.501 |

(The percentile row at PCA 128 differs by 0.0001-0.001 between 2 runs: the quantile transform
subsamples.)

Observations:
1. The 4 per-domain methods give about the same result. The literal thesis rule (position as
   a percentile inside each category) is as good as the statistical methods.
2. Keeping only the directions that books and films share (CCA on adaptations) loses signal,
   most at 16 directions. Taste did not pass through a small shared axis set here; it passed
   through the full meaning space read relative to each domain.
3. On Q5, the space size does not matter between 64 and 2,048 dimensions (all inside the
   noise). On the library test, 128 is best and the full space is much worse (0.68).
   Hypothesis: with 85 films and a 30,000-book catalogue, small high-variance directions add
   noise to a single-user profile; Q5 averages that noise over 5,028 users [unverified].

Current route: Qwen3-1.7B layer 22 -> PCA 128 -> per-domain percentile (or centre + scale)
-> user = mean of liked items -> cosine. No user data is used to fit any step.

## 7. Encoder and query form

### 7a. Qwen3-Embedding-0.6B in place of the Qwen3-1.7B layer

`encoder_swap.py emb06b`, then `arch_upgrades.py 128 256 raw=data/spaces/raw_qwen3emb06b.npz`.
Same items, texts, domain samples and tests; all items encoded as documents (no query
instruction). Not paired with the 1.7B rows (different runs), same users and positives.

| Encoder, alignment | PCA | Q5 Recall@20 | Library AUC | Pop.-matched | Random profiles |
|---|---|---|---|---|---|
| Qwen3-1.7B layer 22, percentile | 128 | 0.0141 | 0.853 | 0.836 | 0.437 |
| Qwen3-1.7B layer 22, centre + scale | 128 | 0.0145 | 0.849 | 0.831 | 0.429 |
| Qwen3-Embedding-0.6B, percentile | 128 | 0.0126 | 0.728 | 0.717 | 0.497 |
| Qwen3-Embedding-0.6B, centre + scale | 128 | 0.0127 | 0.726 | 0.715 | 0.496 |
| Qwen3-Embedding-0.6B, CORAL | 128 | 0.0130 | 0.739 | 0.730 | 0.501 |
| Qwen3-Embedding-0.6B, all-but-the-top | 128 | 0.0119 | 0.744 | 0.744 | 0.488 |
| Qwen3-Embedding-0.6B, centre + scale | 256 | 0.0139 | 0.717 | 0.704 | 0.490 |
| Qwen3-Embedding-0.6B, CORAL | 256 | 0.0138 | 0.736 | 0.725 | 0.495 |

Observations:
1. The purpose-built embedding model is below the raw LLM layer on both tests. The gap is
   small on Q5 (about 0.013-0.014 vs 0.014-0.015) and large on the library test (0.72-0.74
   vs 0.85).
2. Random film profiles score near 0.5 with the embedding model and near 0.43 with the LLM
   layer. Hypothesis: the LLM layer separates this user's taste from a generic film profile
   more sharply, and the retrieval-trained embedding flattens it [unverified].
3. The query instruction recommended by the model card was not used; the card reports a
   1-5% loss without it [source: Qwen3-Embedding-0.6B model card].

### 7b. Scale on the route: Qwen3-0.6B layer 22

`encoder_swap.py qwen06b`, then `arch_upgrades.py 128 raw=data/spaces/raw_qwen06b.npz`.
Same texts, prompts, pooling, layer index (22 of 28) and pipeline as the 1.7B route.

| Model, PCA 128 | Alignment | Q5 Recall@20 (95% CI) | Library AUC | Pop.-matched | Random profiles |
|---|---|---|---|---|---|
| Qwen3-1.7B | percentile | 0.0141 (0.0127-0.0154) | 0.853 | 0.836 | 0.437 |
| Qwen3-1.7B | centre + scale | 0.0145 (0.0131-0.0159) | 0.849 | 0.831 | 0.429 |
| Qwen3-0.6B | percentile | 0.0108 (0.0096-0.0119) | 0.786 | 0.764 | 0.460 |
| Qwen3-0.6B | centre + scale | 0.0106 (0.0095-0.0116) | 0.789 | 0.769 | 0.458 |
| Qwen3-0.6B | CORAL | 0.0110 (0.0099-0.0122) | 0.787 | 0.765 | 0.471 |
| Qwen3-0.6B | all-but-the-top | 0.0104 (0.0093-0.0115) | 0.790 | 0.775 | 0.462 |

Observations:
1. The larger model is better on both tests after the same alignment: Q5 about 0.011 -> 0.014
   (the confidence intervals do not overlap) and library AUC about 0.79 -> 0.85.
2. The 0.6B route still beats popularity on Q5 (0.0060) but falls below EASE (0.0120).
3. Two models of 1 family: a direction, not a scaling law. Together with the Gemma film key
   (7d), the evidence points to the encoder size as the lever that remains open.

### 7c. The user as 1 text query

`text_query.py`: "A reader loved these books: T1; ...; T10." + "Films this reader would love
are about:" (library: the user's 85 liked film titles -> books), encoded by Qwen3-1.7B layer 22.
The query is aligned as a third domain, with statistics from 2,000 (Q5) or 500 (library)
synthetic queries of random items (no user data). PCA 128. Compared paired with the
mean-of-items user on the same users.

| Alignment | User form | Q5 Recall@20 | Query minus mean, 95% CI | Library AUC | Pop.-matched | Random profiles |
|---|---|---|---|---|---|---|
| percentile | mean of items | 0.0142 | n/a | 0.855 | 0.838 | n/a |
| percentile | 1 text query | 0.0131 | -0.0024 to +0.0001 | 0.816 | 0.801 | 0.508 |
| centre + scale | mean of items | 0.0145 | n/a | 0.849 | 0.831 | n/a |
| centre + scale | 1 text query | 0.0131 | -0.0026 to -0.0001 | 0.839 | 0.821 | 0.509 |

Observations:
1. Writing the user's items as 1 text query is not better than the mean of the item vectors.
   It is lower on both tests, and significantly lower on Q5 with centre + scale.
2. The query works well above chance (library AUC 0.82-0.84), so the LLM can combine a list of
   titles. The mean of separately encoded items keeps more of each item.
3. Random-profile queries score about 0.51, close to chance; the mean-of-items random profiles
   scored about 0.43 (section 6). The 2 controls are not on the same scale.

### 7d. Gemma 4 12B (other note)

Within-film key only: `2026-12-04-gemma-stream-results.md`. Gemma 4 12B layer 40 maps film
text to Letterboxd taste at 0.752 vs 0.516 for Qwen3-1.7B on the same films; the gain holds
in the most obscure fifth (0.682 vs 0.482). Not yet tested on this route.

Observations across 7a and 7d: the route's remaining lever is the encoder. A retrieval-trained
embedding model is worse than a raw LLM layer; a larger general LLM is much better on the
within-film key. Hypothesis: a larger general LLM layer, with the same per-domain alignment,
also lifts the cross-domain route [unverified].

## 8. Review of the path forward (independent agent, research)

Points from a separate review that read the repo and the literature [source: links below]:
- Not new: content-based cross-domain recommendation with LLM embeddings (ZESRec,
  UniSRec, LLM-RecG, AlphaRec). New enough to state: a route with no interaction data at all,
  domain alignment from item text statistics only, and the niche-user split.
- LLM-RecG's inter-domain compactness loss is a trained relative of the per-domain centring
  here.
- Text-embedding routes beat LLM rerankers for training-free cold start, and rerankers
  concentrate recommendations on few items [source: arXiv 2512.13001, 2604.16318].
- Amazon Reviews 2023 has no formal licence; the maintainers endorse non-commercial research
  use [source: HF discussion]. A commercial demo should run on exports that users upload.
- Douban (movie/book) exists through RecBole-CDR, but releases may be ID-only and no licence
  is stated [unverified]. No public data set links Goodreads users to film users was found.
- A crossover curve (EASE trained on 0 ... 20,000 shared users vs the route) was proposed as
  the single result a reviewer would ask for.

## 9. Open questions

- Does the route keep its margin over EASE on users that the selection never saw (Q4), and on
  a niche split defined from the input side (book popularity)?
- Does it hold on taste data (ratings, not purchases): rated 5 vs rated 1-2 on the same users,
  or Letterboxd + Goodreads exports from more people?
- Does a larger general LLM (Gemma 4 12B layer 40) lift the cross-domain route after the
  per-domain alignment, and how much of its within-film gain is title recall?

Sources: [LLM-RecG](https://arxiv.org/abs/2501.19232),
[AlphaRec](https://arxiv.org/abs/2407.05441), [CORAL](https://arxiv.org/abs/1511.05547),
[all-but-the-top](https://arxiv.org/abs/1702.01417), [WhitenRec](https://arxiv.org/abs/2402.10602),
[ZESRec](https://arxiv.org/abs/2105.08318),
[LLM rerankers in cold start](https://arxiv.org/abs/2512.13001),
[Amazon Reviews 2023 licence discussion](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/discussions/1),
[Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B),
multi-interest max scoring ([Weston et al., RecSys 2013](https://research.google.com/pubs/pub41535.html)).
