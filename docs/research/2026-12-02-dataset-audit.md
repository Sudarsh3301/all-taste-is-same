# Dataset audit for the disposition-transfer test (2026-12-02)

Script: `scripts/dataset_audit.py`. Raw output: `data/audit_out.txt`.

## Criterion

The test needs the same users to choose in 2 partitions that share no items.
"Usable shared user" means:

- Film data: at least 20 ratings on each side.
- Amazon data: at least 5 ratings on each side. The 5-core files already apply this
  filter inside each category.

The gate from the plan was 1,000 usable shared users in at least 2 pairs.

## Results [measured]

| Dataset | Partition pair | Usable shared users |
|---|---|---|
| Letterboxd 10M | animation vs live-action fiction | 5,720 |
| Letterboxd 10M | documentary vs fiction | 3,286 |
| Letterboxd 10M | pre-1970 vs 2000+ | 2,432 |
| Letterboxd 10M | horror vs romance (films in both dropped) | 6,122 |
| MovieLens 32M | animation vs live-action fiction | 29,735 |
| MovieLens 32M | documentary vs fiction | 3,809 |
| MovieLens 32M | pre-1970 vs 2000+ | 17,441 |
| MovieLens 32M | horror vs romance (films in both dropped) | 23,986 |
| Amazon 2023 | Books vs Movies_and_TV | 127,188 |
| Amazon 2023 | Clothing vs Movies_and_TV | 178,398 |
| Amazon 2023 | Books vs Clothing | 207,877 |
| Amazon 2023 | Beauty vs Clothing | 401,674 |
| Amazon 2023 | CDs_and_Vinyl vs Movies_and_TV | 38,769 |
| Amazon 2023 | Beauty vs Books | 85,202 |

All 18 pairs pass the gate. The full table is in `data/audit_out.txt`.

Other measurements:

- Letterboxd 10M: 10,462,257 ratings, 6,519 users. 94.8% of ratings join to the
  pkchwy film dump by URL slug.
- MovieLens 32M: 32,000,204 ratings, 200,948 users.

## Observations

1. Size is not the limit. Each dataset passes the gate within film partitions.
   Amazon also passes across product categories.
2. The datasets differ on 3 other things:

| | Letterboxd 10M | MovieLens 32M | Amazon 2023 |
|---|---|---|---|
| Same-domain partitions | yes | yes | yes, inside a category |
| Cross-category users | no | no | yes |
| Content attributes | genres, cast, synopsis, crowd review text | genres, Tag Genome (1,084 tags) | item metadata files (not downloaded yet) |
| User population | Letterboxd users, close to the subject (`kafka01`) | general film raters, 1995 to 2023 | general shoppers |
| Licence | CC-BY-NC-SA 4.0 [source] | research use, no commercial use [source] | research use [unverified: terms not read yet] |

3. Amazon 5-core gives a minimum of 5 items per side, not 20. A user with 5 items
   gives a weak target for a 1-out-of-40 retrieval. The count at 20 items per side
   is not measured.
4. Amazon "rating" means a review of a purchase. It is not a free choice from an
   offered set in the same way as a film rating. This can change what "taste" means
   in the test.
5. Correction (review, 2026-12-02): the film partitions share no items. The script
   builds each side as a set and its complement. The real leak is semantic: horror vs
   romance and pre-1970 vs 2000+ split on a taste axis. The 20-per-side filter then
   also selects users on that axis.
6. "Fiction" means every film that is not animation and not documentary. This
   includes films with no genre tags. So the animation pair and the documentary pair
   use the same side B (8,594,431 ratings on Letterboxd, 29,361,390 on MovieLens).
   They are not independent pairs.
7. The "Side A size" and "Side B size" columns in `data/audit_out.txt` use 2 units:
   film rows count ratings, Amazon rows count users.
8. The Amazon user counts equal the official 5-core statistics. So the 5-per-side
   filter does nothing. The 5-core filter applies per category. Amazon user IDs are
   shared across category files: 55% of Beauty users also appear in Clothing.
   Whether 1 ID is 1 person (household accounts) is [unverified].

## Hypotheses (open)

- H-a: Within-film transfer (Letterboxd, MovieLens) is a weaker test of the thesis,
  because the two sides share one domain. A positive result there does not show
  cross-domain transfer.
- H-b: Cross-category transfer on Amazon is the direct test of the thesis.
  Alternative: purchase noise (gifts, household accounts) hides any signal.
- H-c: MovieLens and Letterboxd give the same result on the same partition. If they
  do not, the user population is a factor.
- H-d: Results change with the history threshold (5 vs 20). This is measurable now.

## Not measured yet

- Amazon users with 20 or more items on each side.
- Amazon metadata join rate.
- Douban (shared users across movie, book and music, about 1.6K to 2.7K overlap
  [source: earlier research]). Not downloaded.
