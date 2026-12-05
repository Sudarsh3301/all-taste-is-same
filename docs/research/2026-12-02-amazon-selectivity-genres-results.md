# Amazon: selectivity matrix and book-genre tests (2026-12-02)

Scripts: `scripts/amazon_selectivity.py`, `scripts/amazon_genres.py`.
Output: `data/results/amazon_selectivity_min10.txt`, `data/results/amazon_genres.txt` (+ JSON).
Split and controls are the same as in `2026-12-02-amazon-axes-results.md`.
New data: 7 more 5-core rating files (Health_and_Household, Tools_and_Home_Improvement,
Office_Products, Grocery_and_Gourmet_Food, Kindle_Store, Video_Games, Toys_and_Games) and
stripped metadata for Books (98.2% have a category path) and Movies_and_TV (58.1%).

## Test 1: obscurity across all category pairs [measured]

Groups were fixed in the script before the run: media (Books, Kindle, Movies, CDs, Video_Games),
style (Clothing, Beauty), routine (Health, Tools, Office, Grocery), ambiguous (Toys).
Books-Kindle was excluded (same titles in 2 formats). 45 pairs had >= 1,000 shared users;
20 pairs (most with Video_Games or CDs) were skipped.

| Block | pairs | mean r_unique | min | max |
|---|---|---|---|---|
| taste-taste | 12 | 0.191 | 0.075 | 0.332 |
| taste-routine | 19 | 0.221 | 0.049 | 0.467 |
| routine-routine | 6 | 0.382 | 0.273 | 0.474 |
| ambiguous (Toys) | 8 | 0.327 | 0.179 | 0.436 |

The pre-set grouping is not supported: routine-routine is the highest block.

The pair table shows a different structure (post hoc, not pre-registered):

- Among physical goods (Beauty, Health, Tools, Office, Toys, Clothing, Grocery): mostly 0.27-0.47.
- Among media (Books, Kindle, Movies, CDs): 0.26-0.33.
- Media vs physical goods: 0.05-0.16 (for example Movies-Tools 0.049, Books-Clothing 0.115).

## Test 2: obscurity across book genres, within Books (>= 5 items per side)

| Split | n | r_raw | rel_A | rel_B | r_corrected | r_partial_dates |
|---|---|---|---|---|---|---|
| fiction vs nonfiction | 5,930 | 0.292 | 0.686 | 0.346 | 0.600 | 0.291 |
| mystery-thriller vs scifi-fantasy+romance | 1,081 | 0.289 | 0.703 | 0.551 | 0.465 | 0.332 |

For comparison, Books vs Movies_and_TV (>= 10 per side): r_raw 0.334, r_corrected 0.443.
Films within one domain: r_corrected 0.65 (MovieLens), 0.69 (Letterboxd).

## Test 3: genre share, Books vs Movies_and_TV (yardstick), n = 1,883

| Genre | share Books | share Movies | r_raw | r_partial_dates |
|---|---|---|---|---|
| kids | 0.248 | 0.150 | 0.384 | 0.394 |
| nonfiction / documentary | 0.358 | 0.115 | 0.366 | 0.332 |
| scifi / fantasy | 0.104 | 0.227 | 0.298 | 0.296 |
| mystery / thriller | 0.193 | 0.044 | 0.174 | 0.176 |
| comedy | 0.084 | 0.372 | 0.081 | 0.081 |
| romance | 0.010 | 0.015 | -0.007 | 0.313 |
| horror | 0.001 | 0.076 | 0.016 | 0.153 |
| fitness | 0.022 | 0.030 | 0.168 | -0.107 |
| obscurity, same users | | | 0.326 | 0.315 |

Null (users shuffled), mean |r| over genres: 0.021.
Romance, horror and fitness have shares near 0, so their r values are not stable
(romance and fitness change sign between raw and partial). Ignore them.

## Observations

1. Obscurity has 2 clusters on Amazon: physical goods and media. It transfers within each
   cluster and only weakly between them.
2. Within physical goods, the routine categories transfer most. This fits a shopping
   habit (generic or no-name brands, price) better than a taste.
3. Within media, obscurity transfers at about 0.3 raw across book genres, Books-Movies,
   Kindle-Movies and CDs-Movies. Crossing from one book genre to another costs about as
   much as crossing from Books to Movies.
4. On the same users, obscurity (0.33) transfers about as strongly as the best stable
   genre overlaps (kids 0.38, nonfiction/documentary 0.37, scifi/fantasy 0.30), and more
   strongly than mystery/thriller (0.17) or comedy (0.08).
5. The "kids" genre transfer likely reflects a household with children (life stage),
   not taste.

## Open hypotheses

- H-s1: Physical-goods obscurity is price sensitivity. Testable: price is in the stripped
  metadata for Books (86%), Beauty (58%), Clothing (54%).
- H-s2: Media obscurity is a taste for less-known works. Alternative: it is a habit of
  buying used or older editions (lower listing counts), not a taste.
- H-s3: The low media-physical transfer means "obscurity" is 2 different dispositions
  that share a name. Alternative: 1 disposition, expressed differently.
- H-s4: The film-to-film value (about 0.65 corrected) is higher because films are
  logged as watched, not bought, so shopping habits do not dilute it.
