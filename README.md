# All taste is the same

**A language model can carry your taste from one domain to another, with no data about you in
the new one.**

I gave an off-the-shelf language model the films I liked. Without seeing my bookshelf, it ranked a
book I own above a random book 85 times out of 100. I call this the LLM taste match. With it, a
store could personalise a new category on your first visit, from taste you already show somewhere
else.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="showcase/shelf_scoreboard-dark.png">
  <img alt="Out of 100 pairs of a book I own and a random book: my film taste picks mine 85 times, a coin flip 50" src="showcase/shelf_scoreboard-light.png">
</picture>

### For readers with niche taste, it finds more than twice what a bestseller list finds

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="showcase/niche_vs_ease-dark.png">
  <img alt="Share of liked films found in the top 20: LLM taste match 1.4%, EASE 1.2%, bestseller list 0.6%" src="showcase/niche_vs_ease-light.png">
</picture>

From their books alone, it also edges past EASE, a recommender trained on about 20,000 people who
rated both books and films. The LLM taste match uses none of them.

### A language model's reading of a film predicts who watches it

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="showcase/text_reads_taste-dark.png">
  <img alt="Pick the film with the same audience out of 40: Qwen3-1.7B 64%, Qwen3-0.6B 56%, genre, year and popularity 38%, chance 2.5%" src="showcase/text_reads_taste-light.png">
</picture>

The model's reading of a film's description beats its genre, year and popularity at finding the
film's audience, and the larger model does better.

### What this means

Any service can personalise a new category from the first visit, by reading the taste a person
already shows somewhere else. It needs no shared customers and no training on users.

Proof of concept · books and films so far · [How it was tested](docs/research/README.md)

---

## The thesis

One choice of an item in one domain carries information about a person's choices in other
domains, including domains that people do not link to it. The information moves through a shared
representation that language models already hold.

Huh et al. (2024) argue that models trained on different data and modalities converge on one
statistical picture of the world, the Platonic Representation Hypothesis. They tested images and
text. This project tests human taste.

Books and films sit in different regions of a model's space, so their raw positions cannot be
compared. The relations among items are what the domains share. So every item is read relative to
its own domain, the way you would say "bold for a saree" or "dark for a novel". After that step, a
person's position in one domain can be read in another. Gröger et al. (2026) find the same pattern
across models: local neighbourhoods converge while global geometry does not.

## More evidence

**Relative reading is the step that works.** Matching a novel to the film made from it, out of 40
films, rises from 54% to 71% once each domain is read relative to itself. For the niche readers,
the same step lifts the LLM taste match from 0.9% to 1.4%.

**Larger models hold more taste.** On the niche readers, Qwen3-0.6B finds 1.06% and Qwen3-1.7B
1.45% with the same pipeline. On 6,000 films, Gemma 4 12B finds a film's audience 75% of the time
where Qwen3-1.7B finds it 52% (same split, one rotation each). With no fitted map at all, Gemma's 10
nearest films share 11.6% of each film's 10 nearest by audience, more than genre and year (7.4%);
Qwen3-1.7B does not clear that bar (6.1%).

**It is specific to the person.** On my shelf, the profiles of 30 random film fans score 44 out of
100, against my 85. My books are far from what a generic film profile predicts.

The niche readers are the 5,028 of 25,144 Amazon users whose liked films are least popular. EASE
(Steck, 2019) is a standard trained recommender. All experiments, variants and numbers are in
[`docs/research`](docs/research/README.md).

## How the LLM taste match works

1. Encode each item's description with a language model, unchanged: Qwen3-1.7B, layer 22, mean of
   the token states.
2. Reduce to 128 dimensions with PCA. Standardise each dimension within the item's own domain, as
   a percentile or as centre and scale; both give the same results.
3. A person is the mean of the items they chose. Rank another domain by cosine similarity.

The LLM taste match fits nothing on user data. The audience test above fits one linear map per row, to
measure what the model's reading holds.

## Next: domains that people do not connect

The same Amazon users bought in 12 categories. The next test uses pairs with no obvious link:
books to clothing, books to beauty, films to beauty. Need-driven categories such as grocery are
the control. The thesis predicts transfer where people express taste, and little where they buy to
meet a need.

## Repository

| Path | Contents |
|---|---|
| `docs/research/` | Every experiment, with numbers and dates; start at `README.md` |
| `scripts/` | All experiments; run from the repo root |
| `showcase/` | Figures and the scripts that draw them (`render_readme_charts.py`) |
| `rerate.py` | Streamlit app to re-rate your own Letterboxd films blind |

```
pip install -r requirements-research.txt   # install torch with CUDA separately
python scripts/arch_upgrades.py 128        # niche readers and the personal shelf
python scripts/prh_alignment.py            # neighbourhood agreement, no fitted map
```

Data, not included: Letterboxd 10M ratings, MovieLens 32M, Amazon Reviews 2023 (research use).
Runs on an RTX 3050 with 6 GB.

## References

- Huh, Cheung, Wang and Isola. The Platonic Representation Hypothesis. ICML 2024.
  [arXiv 2405.07987](https://arxiv.org/abs/2405.07987)
- Gröger, Wen and Brbić. Revisiting the Platonic Representation Hypothesis: An Aristotelian View.
  ICML 2026. [arXiv 2602.14486](https://arxiv.org/abs/2602.14486)
- Koepke, Zverev, Ginosar and Efros. Back into Plato's Cave. 2026.
  [arXiv 2604.18572](https://arxiv.org/abs/2604.18572)
- Steck. Embarrassingly Shallow Autoencoders for Sparse Data (EASE). WWW 2019.
