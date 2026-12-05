# All taste is the same

A film you rate, a book you keep and a shirt you buy are read by a language model into one
shared space. My claim: a single choice of item X in domain Y predicts choices in other
domains, including domains that a person would never link to Y. The transfer needs no data
about you in the target domain. It needs one step: read every item relative to its own
domain.

![My film taste, in a galaxy of 29,716 books](showcase/my_taste_galaxy.png)

The model saw 85 films that I rated highly and nothing about my reading. 55% of the books I
own land in its top quarter of 29,716 books, against 25% by chance.

## The idea

Huh et al. (2024) argue that models trained on different data and modalities are converging
on one statistical picture of the world, the Platonic Representation Hypothesis. They tested
images and text. I test human taste.

If taste is part of that picture, a person's choices are positions in a space that every
domain shares. Raw positions differ between domains: books sit in one region of the space,
films in another. The relations among items are what the domains share. So I measure each
item as a percentile among the items of its own domain, the way you would say "bold for a
saree" or "dark for a novel". After that step, a position learned from one domain can be read
in any other.

This matches the critique of Gröger et al. (2026): across models, local neighbourhoods
converge while global geometry does not. In my data the same holds across domains of taste.

## Evidence

### A language model already holds film taste

From a film's text alone, its hidden states
find the film with the same audience out of 40 equally popular films 53% of the time
(Qwen3-1.7B). Audiences come from 10 million Letterboxd ratings that the model never saw.
Gemma 4 12B reaches 75% on a 6,000-film subset where Qwen3-1.7B scores 52%.

![From text alone, a language model picks the film with the same audience](showcase/text_reads_taste.png)

### The structure is shared, with no fitted map

Gemma 4 12B's ten nearest films agree with
the ten nearest films by audience 58 times more often than chance, more than genre and year
do. Book texts and film texts share their neighbourhoods at 16 times chance. Reading each
domain relative to itself raises book-to-film adaptation matching from 54% to 71% (1 of 40).

### It serves the people that recommenders fail

For the most niche fifth of 5,028 Amazon
users, the route works from up to 10 liked books and ranks 14,812 films. It finds more than
twice as many of their films as a bestseller list, and more than EASE, a recommender trained
on 20,000 people who rated both books and films. The route uses none of those people.

![For niche readers, meaning beats overlap](showcase/niche_vs_ease.png)

### It works for one real person, and it is specific to me

My liked films rank a book I own
above a random catalogue book 85 times out of 100. A random film fan's profile scores 44.

### Larger models do it better

With the same pipeline, Qwen3-0.6B scores 79 out of 100 on my
shelf and Qwen3-1.7B scores 85.

## Method

1. Encode every item's text with a frozen language model: Qwen3-1.7B, layer 22, mean of the
   token states.
2. Reduce to 128 dimensions with PCA. Convert each dimension to a percentile within the item's
   own domain.
3. A person is the mean of the items they chose. Rank any other domain by cosine similarity.

No user data is fitted at any step.

## Next: domains a person would not connect

So far the tested domains are media: books and films. The same Amazon users bought in 12
categories, so the next test uses pairs with no obvious link: books to clothing, books to
beauty, films to beauty. Need-driven categories such as grocery serve as the control. The
thesis predicts transfer where people express taste, and little where they buy to meet a need.

## Repository

| Path | Contents |
|---|---|
| `docs/research/` | Every experiment, with numbers and dates. Start at `README.md`, then `2026-12-05-prh-lens.md` |
| `scripts/` | All experiments; run from the repo root |
| `showcase/` | The figures and the scripts that draw them |
| `rerate.py` | Streamlit app to re-rate your own Letterboxd films blind |

```
pip install -r requirements-research.txt   # install torch with CUDA separately
python scripts/arch_upgrades.py 128        # niche users and the personal shelf
python scripts/prh_alignment.py            # neighbourhood agreement, no fitted map
```

Data, not included: Letterboxd 10M ratings, MovieLens 32M, Amazon Reviews 2023 (research
use). Runs on an RTX 3050 with 6 GB.

## References

- Huh, Cheung, Wang and Isola. The Platonic Representation Hypothesis. ICML 2024.
  [arXiv 2405.07987](https://arxiv.org/abs/2405.07987)
- Gröger, Wen and Brbić. Revisiting the Platonic Representation Hypothesis: An Aristotelian
  View. ICML 2026. [arXiv 2602.14486](https://arxiv.org/abs/2602.14486)
- Koepke, Zverev, Ginosar and Efros. Back into Plato's Cave. 2026.
  [arXiv 2604.18572](https://arxiv.org/abs/2604.18572)
- Steck. Embarrassingly Shallow Autoencoders for Sparse Data (EASE). WWW 2019.

Proof of concept: 1 behaviour dataset per domain, 3 models, 1 personal library.
