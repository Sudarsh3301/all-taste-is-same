# All Taste Is the Same

** Expanding on Plato's Key hypothesis that Taste lives in this sort of shared high dimensional space , but the trasnformation to take the taste of say books into finding what kinda films you like requires a trasfornation or rotation in the hyperplane.**

## The idea

Imagine a friend who dresses simply. You take them to buy a wedding outfit. You have never seen them buy wedding clothes, but you can still guess: they will probably choose one of the simpler outfits in the shop.

You do not compare wedding clothes with everyday clothes. You ask where each choice sits among the other options in its own shop. Your friend picks from the quiet end of every shop. This is a more bare bones analogy given data when passed through deep neural nets latent spaces can yield more detailed and nuance then statndard hand coded logic i.e the bitter lesson . 

> **Standard Recommendation Systems ground excessively on product category or genre, not to the taste that leads the user to buy it. If you know where someone's choices sit in one category, you can predict where they sit or influences in another.**

If this is true, a store could personalise a new category from a customer's first visit, using what they chose somewhere else , a "taste passport" of sorts. It would need no shared customers and no training on user data.

## How it works, in one paragraph

A language model builds an internal map of everything it reads. that map is called the **representation space**. Each item becomes a vector, hence taste becomes a *specific* direction to query against in any given catalogue of products regardless of category . For example this method places a person's films in that space, measures each item only against the other items in its own category, and then looks for the books that sit in the same relative position.

## What I tested

### 1. My bookshelf, predicted from my films

I gave the method the 85 films I rated 4 or 5 stars. It never saw my bookshelf. It ranked 30,000 books, and I own only 111 of them. In **85 of 100** pairs of a book I own and a random book, it ranked my book higher.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="showcase/shelf_scoreboard-dark.png">
  <img alt="Out of 100 pairs of a book I own and a random book, my film taste picks mine 85 times; a coin flip picks it 50 times" src="showcase/shelf_scoreboard-light.png">
</picture>

The result is about my taste, not about popularity or about liking films in general. When the book I own is compared only with books of the same popularity, the score is 84. Sets of 85 random films score 44. Some of my books are the source books of films I liked, which is the easy case (see the limits below).

### 2. For readers with unusual taste, it matches a trained recommendation system model without any shared customers

This test is hard. I took the 5,028 of 25,144 Amazon readers whose liked films are the least popular. From up to 10 books each reader liked, the method ranked 14,812 films and kept the top 20. A random guess puts about 0.14% of a reader's liked films in those 20 slots.

The method puts **1.4%** there: 10 times a random guess and 2.3 times a bestseller list (0.6%). In plain terms: for every 100 films these readers liked, about 1.4 appear in their top 20. A bestseller list finds 0.6.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="showcase/niche_vs_ease-dark.png">
  <img alt="Share of liked films found in the top 20: LLM taste match 1.4%, EASE 1.2%, bestseller list 0.6%, random guess 0.14%" src="showcase/niche_vs_ease-light.png">
</picture>

EASE is a standard recommender trained on about 20,000 people who rated both books and films. It puts 1.2% there. The method uses none of those people and is level with EASE or slightly ahead of it.

### 3. Films that sit close together in the representation space tend to have the same fans

For each of 2,000 films, I gave Qwen3-1.7B the title and description. Out of 40 films of equal popularity, it picked the one with the same Letterboxd fans **64%** of the time. The smaller Qwen3-0.6B scored 56%. Genre, year and popularity scored 38%. Chance is 2.5%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="showcase/text_reads_taste-dark.png">
  <img alt="Pick the film with the same fans out of 40: Qwen3-1.7B 64%, Qwen3-0.6B 56%, Qwen3-1.7B without the title 37%, genre, year and popularity 38%, chance 2.5%" src="showcase/text_reads_taste-light.png">
</picture>

Without the title, the model scores 37%, about the same as genre, year and popularity. Much of this signal comes from what the model already knows about named films. This test uses one linear map fitted on 8,000 other films, to measure how much fan information the representation space holds.

## Why it might work

*For technical readers. The results above stand without this section.*

Models trained on different data tend to build similar representation spaces (Huh et al., 2024). Later work finds that this holds for local neighbourhoods more than for the overall shape (Gröger et al., 2026; Koepke et al., 2026). This project asks whether human taste is part of that shared structure. Test 3 suggests that it is, at least for films.

## How the method works

*For technical readers. The results above stand without this section.*

1. Give each item's title and description to Qwen3-1.7B, an off-the-shelf model. Average its internal states at layer 22.
2. Reduce each item to 128 numbers with PCA (a standard way to keep the most informative directions). Then convert each number to a percentile within the item's own category, so that each item is read against its own shop.
3. Represent a person as the average of the items they chose.
4. Rank the other category by cosine similarity (how closely two lists of numbers point the same way) to that average.

No step is fitted on user data. Centring and scaling each category in place of percentiles gives the same results.

## Why each category is measured against itself

Books and films sit in different regions of the representation space. Step 2 moves the two categories into line. It does not change how items sit inside each category.

Matching a book to the film made from it, out of 40 films, rises from 54% to 71% after this step. I also tried full whitening (CORAL) and removing the top directions. All give about the same result.

## What is not proven yet

- **The settings were chosen on the same tests.** I picked the layer, the 128 numbers and the alignment step by their scores on tests 1 and 2. Without the alignment step, the method is 0.3 percentage points *below* EASE. The lead over EASE is not yet confirmed on readers that the choice never saw.
- **EASE is under-tuned.** Its best setting was the largest I tried, and its score was still rising. It also had none of the books for 1,071 of the 5,028 readers.
- **The reader group in test 2 is chosen by the films they liked.** A store cannot see those films in advance. The "liked films" are also DVD purchases rated 4 or 5, which include gifts and household purchases.
- **Books and films both tell stories**, so they are the easy case. I have not tested unrelated categories yet.
- **Titles.** Part of the result can come from the model knowing famous titles. I have not yet run tests 1 and 2 without titles.
- **One person.** The shelf result is mine only, and my shelf includes books whose films I liked.

## Next tests

1. Unrelated categories: books to clothing, books to beauty and films to beauty, with groceries as the control. The hypothesis is that people buy groceries from need and clothes and beauty products to express themselves, so transfer should be weak for groceries and strong for the other two.
2. Tests 1 and 2 without titles.
3. Readers that the setting choice never saw, a better-tuned EASE, and more people than me.

Every experiment, including the ones that failed, is in [`docs/research`](docs/research/README.md).

## Repository

| Path | Contents |
|---|---|
| `docs/research/` | Every experiment with its numbers and date; start at `README.md` |
| `scripts/` | All experiments; run from the repository root |
| `showcase/` | The figures and the scripts that draw them |
| `rerate.py` | Streamlit app for re-rating your own Letterboxd films blind |

```bash
pip install -r requirements-research.txt   # install PyTorch with CUDA separately
python scripts/q5_llm.py                   # builds the cache the next script needs
python scripts/arch_upgrades.py 128        # tests 1 and 2 (the rank@128 row)
python scripts/prh_alignment.py            # neighbourhood overlap with no fitted map
```

The shelf test needs your own Letterboxd export in `user_<name>/` and your book list in `my_taste/book_collection.md`.

## Data and hardware

The datasets are not included: Letterboxd 10M ratings, MovieLens 32M and Amazon Reviews 2023 (research use). Download them separately and follow their terms. Everything runs on an RTX 3050 with 6 GB.

## References

- Huh, Cheung, Wang and Isola. *The Platonic Representation Hypothesis*. ICML 2024. [arXiv:2405.07987](https://arxiv.org/abs/2405.07987)
- Gröger, Wen and Brbić. *Revisiting the Platonic Representation Hypothesis: An Aristotelian View*. ICML 2026. [arXiv:2602.14486](https://arxiv.org/abs/2602.14486)
- Koepke, Zverev, Ginosar and Efros. *Back into Plato's Cave*. 2026. [arXiv:2604.18572](https://arxiv.org/abs/2604.18572)
- Steck. *Embarrassingly Shallow Autoencoders for Sparse Data*. WWW 2019.
