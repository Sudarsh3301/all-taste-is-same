# All taste is the same

**One choice in one domain tells you about every other domain.** Read through a frozen AI
model, a film you loved, a book you own and a shirt you picked are points in one shared
space. Measure each point relative to its own domain, and a person's taste moves between
domains, including domains that people would never connect. No data about the person in
the target domain is needed.

![My film taste, in a galaxy of 29,716 books](showcase/my_taste_galaxy.png)

The AI saw only my films. 55% of the books on my real shelf land in its top quarter of
29,716 books (25% by chance).

## The thesis

AI models trained on different data are converging on one shared picture of the world (the
Platonic Representation Hypothesis). Human taste is part of that picture. So a single data
point, item X in domain Y, carries information far beyond Y: a transformation in the shared
representation carries it to other domains, also to domains that are not linked from a
human point of view.

The key is relative position. Raw positions of books and films sit apart; the relations
among items are shared. Read each item relative to what its own domain offers, and one
person's choices become comparable across all domains.

## What the results show

| Claim | Result |
|---|---|
| Text knows taste | From a film's description alone, a frozen LLM finds its real audience among 40 equally popular films: 53% with Qwen3-1.7B, 75% with Gemma 4 12B (guessing: 2.5%; genre, year and popularity: 23%) |
| The structure is shared, without any fitted map | Gemma 4 12B's neighbourhoods of films agree with viewers' taste neighbourhoods 58 times more than chance, more than genre and year do. Books and films share their neighbourhood structure at 16 times chance |
| Relative reading moves taste across domains | Matching a book to its film adaptation: 54% -> 71% of 40 after each domain is read relative to itself |
| It works for a real person | My 85 liked films rank the books I own above other books 85 times out of 100. A random film fan's taste: 44 |
| It serves the people that recommenders fail | For the most niche fifth of 5,028 users (books -> films), the route finds more than twice as many of their films as a bestseller list, and beats a recommender trained on 20,000 users who rated both (Recall@20 0.0140 vs 0.0120). It uses no such users at all |
| Bigger models know taste better | Same pipeline: Qwen3-0.6B -> 1.7B raises the shelf score from 79 to 85 out of 100 |

![A bigger AI matches people's film taste better](showcase/bigger_ai.png)

## How it works

1. **Read every item with a frozen LLM.** Qwen3-1.7B, layer 22, mean of the token states.
2. **Read each item relative to its own domain.** PCA to 128 dimensions, then each dimension
   as a percentile among the items of the same domain.
3. **A person is the mean of what they chose.** Rank any other domain by cosine similarity.

No user data is used to fit any step.

## Next

The links tested so far are between media. Next: distant pairs from the same 12 Amazon
categories (books -> clothing, books -> beauty, films -> beauty), against a need-driven
control (books -> grocery). The thesis predicts transfer where people express themselves,
and none where they only meet needs.

## Repository

| Path | What |
|---|---|
| `docs/research/` | All notes and results; start with `README.md`, then `2026-12-05-prh-lens.md` and `2026-12-03-niche-route-architecture.md` |
| `scripts/` | All experiments; run from the repo root |
| `showcase/` | Figures and the scripts that render them |
| `rerate.py` | Streamlit app for blind re-rating of your own Letterboxd films |

```
pip install -r requirements-research.txt   # install torch with CUDA separately
python scripts/arch_upgrades.py 128        # the route on niche users and on a personal library
python scripts/prh_alignment.py            # map-free alignment tests
```

Datasets (not in the repo): Letterboxd 10M ratings, MovieLens 32M, Amazon Reviews 2023
(non-commercial research use). Tested on an RTX 3050 (6 GB).

Proof of concept · 1 behaviour dataset per domain, 3 models, 1 personal library · Method and
all numbers: [`docs/research`](docs/research/README.md)
