# All taste is the same

**A language model carries a person's taste from films to books, with no data about them on the book side.**

I gave a small, off-the-shelf language model the 85 films I rated 4 or 5 stars. It never saw my
bookshelf, yet it ranked a book I own above a random catalogue book 85 times out of 100.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="showcase/shelf_scoreboard-dark.png">
  <img alt="Out of 100 pairs of a book I own and a random book, my film taste picks mine 85 times; a coin flip picks it 50 times" src="showcase/shelf_scoreboard-light.png">
</picture>

### Readers with niche taste get more than twice what a bestseller list gives them

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="showcase/niche_vs_ease-dark.png">
  <img alt="Share of liked films found in the top 20: LLM taste match 1.4%, EASE 1.2%, bestseller list 0.6%" src="showcase/niche_vs_ease-light.png">
</picture>

From up to 10 books each, it also finds more of these readers' films than EASE, a recommender
trained on about 20,000 people who rated both books and films, while using none of them.

### The model's reading of a film knows who watches it

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="showcase/text_reads_taste-dark.png">
  <img alt="Pick the film with the same audience out of 40: Qwen3-1.7B 64%, Qwen3-0.6B 56%, genre, year and popularity 38%, chance 2.5%" src="showcase/text_reads_taste-light.png">
</picture>

From a film's title and description alone, the model picks the film that shares its audience
far more often than genre, year and popularity do, and the larger model picks it more often.

### What this means

A store can personalise a category on a customer's first visit to it, from the taste they
already show in another category. It needs no customers shared between the two and no training
on user data.

Proof of concept on books and films · [How each number was measured](docs/research/README.md)

---

## Why it works

Huh et al. (2024) showed that models trained on different data and modalities drift toward one
shared picture of the world, which they called the Platonic Representation Hypothesis. They
tested images and text. Human taste turns out to be part of that picture too: on 6,000 films,
films that a language model places near each other tend to share an audience on Letterboxd,
with no fitted map between the two.

The shared part is relative position. Books and films sit in different regions of the model's
space, so a book's raw coordinates say little about a film. Inside each domain, though, the
model arranges items the same way: for novels and the films made from them, which novels sit near
which agrees with which films sit near which. Read every item relative to its own domain, and a
position in one becomes a position in the other. Gröger, Wen and Brbić (2026) report the same
across models: local neighbourhoods agree, global geometry does not.

Nothing in that step is specific to books and films. If taste is carried by where an item sits
among its peers, a liked novel should also say something about a jacket or a perfume, in
categories that no shopper would think to connect.

## More evidence

Reading each domain relative to itself is the step that makes transfer work. Matching a novel to
the film made from it, out of 40 films, rises from 54% to 71% after that step. Book and film
neighbourhoods agree just as much before it as after (0.098 mutual nearest-neighbour overlap
both times), so the step fixes the offset between the domains and leaves their structure alone.
For niche readers, the same step lifts the share of liked films found from 0.9% to 1.4%.

Larger models carry more taste. On niche readers, Qwen3-0.6B finds 1.06% and Qwen3-1.7B 1.45%
with the same pipeline. On my shelf the smaller model scores 79 out of 100, the larger 85. On a
separate set of 6,000 films, Gemma 4 12B finds a film's audience 75% of the time where
Qwen3-1.7B finds it 52%. With no fitted map at all, 11.6% of each film's 10 nearest films in
Gemma's space are also among its 10 nearest by audience, against 7.4% for genre and year, 6.1%
for Qwen3-1.7B and 0.7% for popularity alone.

The result is personal. Profiles built from 30 random film fans score 44 on my shelf, against my
85. Matching on popularity does not explain it: inside each popularity band the score is 84.

The edge over EASE is small and holds up. On the same readers, the language model finds 0.2 points more
liked films on average, with a 95% interval of +0.03 to +0.37.

Terms used above:

- **Niche readers**: the 5,028 of 25,144 Amazon users whose liked films are the least popular.
  From up to 10 liked books each, every method ranks 14,812 films; the score is the share of
  their liked films that land in the top 20.
- **EASE** (Steck, 2019): a standard recommender trained on who rated what, here on about
  20,000 users who rated both books and films.
- **My shelf**: 111 books I own in a 30,000-book catalogue, ranked from the 85 films I rated 4 or
  5 stars in a blind re-rating.
- **Audience test**: one linear map fitted on 8,000 films, then for each of 2,000 held-out films,
  pick the one with the same Letterboxd audience out of 40 equally popular films.

Every experiment, including the ones that failed, is in [`docs/research`](docs/research/README.md).

## How the LLM taste match works

1. Read each item's description with an unchanged language model (Qwen3-1.7B) and average its
   token states at layer 22.
2. Reduce to 128 dimensions with PCA, then standardise each dimension within the item's own
   domain. Percentiles and centre-and-scale give the same results.
3. Represent a person as the average of the items they chose, and rank the other domain by cosine
   similarity.

Nothing is fitted on user data. The audience test is the only place a map is fitted, and it is
there to measure what the model's reading contains.

## Next test: categories nobody connects

The same Amazon users bought in 12 categories. The next run takes pairs with no obvious link,
books to clothing, books to beauty and films to beauty, with grocery as the control. Groceries
are bought to meet a need, so transfer there should be weak; clothing and beauty are where people
show taste, so transfer there should hold.

## Repository

| Path | Contents |
|---|---|
| `docs/research/` | Every experiment with its numbers and date; start at `README.md` |
| `scripts/` | All experiments; run from the repo root |
| `showcase/` | The figures and the scripts that draw them |
| `rerate.py` | Streamlit app for re-rating your own Letterboxd films blind |

```
pip install -r requirements-research.txt   # install torch with CUDA separately
python scripts/arch_upgrades.py 128        # niche readers and the personal shelf
python scripts/prh_alignment.py            # neighbourhood overlap, no fitted map
```

## Data not included

Letterboxd 10M ratings, MovieLens 32M and Amazon Reviews 2023 (research use). Download them
separately. Everything runs on an RTX 3050 with 6 GB.

## References

- Huh, Cheung, Wang and Isola. The Platonic Representation Hypothesis. ICML 2024.
  [arXiv 2405.07987](https://arxiv.org/abs/2405.07987)
- Gröger, Wen and Brbić. Revisiting the Platonic Representation Hypothesis: An Aristotelian View.
  ICML 2026. [arXiv 2602.14486](https://arxiv.org/abs/2602.14486)
- Koepke, Zverev, Ginosar and Efros. Back into Plato's Cave. 2026.
  [arXiv 2604.18572](https://arxiv.org/abs/2604.18572)
- Steck. Embarrassingly Shallow Autoencoders for Sparse Data. WWW 2019.
