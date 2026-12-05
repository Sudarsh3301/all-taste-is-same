# Amazon cross-category axes: results (2026-12-02)

Command: `python scripts\amazon_axes.py --min 10 --seed 0`.
Output: `data/results/amazon_axes_min10.txt`, `data/results/amazon_axes_min10_seed0.json`.
Data: Amazon Reviews 2023, 5-core, rating only. Test users = 20% by a hash of user_id.
Item popularity and item mean rating come from the other 80% only.

## Axes

- obscurity = 1 - mean popularity percentile of the user's items, within the category.
- contrarian = mean of (user rating - item mean rating).
- Controls (side A): log count, mean rating, rating spread; `dates` adds first and last
  rating date; `unique` adds the other axis on the same side.

## Results [measured]

| Pair | n | Axis | r_raw | r_corrected | r_partial | r_partial_dates | r_partial_unique |
|---|---|---|---|---|---|---|---|
| Books vs Movies_and_TV | 6,561 | obscurity | 0.334 | 0.443 | 0.333 | 0.324 | 0.324 |
| Books vs Movies_and_TV | 6,561 | contrarian | 0.600 | 0.748 | 0.104 | 0.135 | 0.133 |
| CDs_and_Vinyl vs Movies_and_TV | 2,332 | obscurity | 0.292 | 0.375 | 0.279 | 0.265 | 0.269 |
| CDs_and_Vinyl vs Movies_and_TV | 2,332 | contrarian | 0.667 | 0.817 | 0.086 | 0.131 | 0.124 |
| Books vs Clothing | 8,286 | obscurity | 0.138 | 0.239 | 0.127 | 0.112 | 0.115 |
| Books vs Clothing | 8,286 | contrarian | 0.514 | 0.680 | 0.142 | 0.143 | 0.142 |
| Beauty vs Clothing | 17,219 | obscurity | 0.320 | 0.611 | 0.311 | 0.326 | 0.324 |
| Beauty vs Clothing | 17,219 | contrarian | 0.624 | 0.855 | 0.161 | 0.163 | 0.164 |

Null (Books vs Movies_and_TV, B shuffled across users): obscurity 0.016, contrarian -0.001.
Split-half reliability per side: 0.47-0.81 (lowest for Clothing obscurity in the Books pair).

Rating habits in test rows: 63-70% of ratings are 5 stars. Among users with >= 10 items,
8-19% have zero rating spread in a category.

## Observations

1. Obscurity carries across categories after all controls: about 0.32 (Books-Movies,
   Beauty-Clothing), 0.27 (CDs-Movies), 0.11 (Books-Clothing).
2. Contrarian is mostly rating habit across categories: r_raw 0.51-0.67 falls to
   0.09-0.16 once the mean rating is controlled. In films it kept 0.34-0.51.
3. The pair ordering does not follow a simple "taste pairs strong, need pairs weak"
   rule: Beauty-Clothing is as strong as Books-Movies, and Books-Clothing is the weakest.
4. Only 6,561 users have >= 10 items in both Books and Movies_and_TV, far fewer than
   the 127,188 with >= 5 in the audit.

## Open hypotheses

- H-a1: Cross-category obscurity is a disposition (appetite for less-known items).
- H-a2: It is a shopping habit: deep search, niche sellers, buying from long-tail
  listings. Alternative: it reflects which marketplace region or era of the account.
- H-a3: Beauty-Clothing strength comes from shared gender structure, not taste.
  Not testable until a gender proxy exists (item titles, metadata).
- H-a4: Books-Clothing is weak because Clothing popularity tracks fit and price,
  not taste.
- The film-only result for era cannot be tested here: no release dates without metadata.

## Gender control (2026-12-02, same day)

Metadata: streamed with `scripts/amazon_meta_stream.py`. Raw files were not saved.
Stripped output: `data/amazon2023/meta_stripped/` (Beauty 20.6 MB, Clothing 53.9 MB).
Every 5-core item was found in the metadata. Clothing `department` coverage is 89.3%
(womens 369,061; mens 148,189; unisex-adult 30,166; girls 23,525; boys 19,619 items).
Beauty `department` coverage is 6.4%, so the proxy comes from Clothing only.

Proxy: `women_share` = share of a user's gendered Clothing items that are womens,
women, girls or baby-girls (vs mens, men, boys, baby-boys). It is a household
proxy, not a person's gender.

Test users in Clothing with >= 10 items: 136,533, all with a proxy value.
Distribution of women_share: [0, 0.1) 10,080; [0.1, 0.4) 15,869; [0.4, 0.6) 11,036;
[0.6, 0.9) 51,963; [0.9, 1.0] 47,585 [measured].
Spearman(women_share, obscurity) within Clothing: -0.013 [measured].

| Pair | Axis | r_partial_unique | + women_share |
|---|---|---|---|
| Books vs Clothing | obscurity | 0.115 | 0.122 |
| Books vs Clothing | contrarian | 0.142 | 0.142 |
| Beauty vs Clothing | obscurity | 0.324 | 0.324 |
| Beauty vs Clothing | contrarian | 0.164 | 0.161 |

### Observations

1. The gender proxy does not explain the cross-category obscurity correlation.
   H-a3 (Beauty-Clothing strength comes from gender) is not supported by this proxy.
2. About 27,000 users (20%) have a mixed share (0.1 to 0.6), which fits shared
   household accounts or gift buying. The proxy is weaker for them.

### Open hypotheses

- H-a3b: A better gender proxy (Beauty titles, Clothing sizes) changes the result.
  Alternative: gender is simply not linked to item popularity in these categories.
- H-a2 (shopping habit vs taste) is still open; this control does not touch it.
