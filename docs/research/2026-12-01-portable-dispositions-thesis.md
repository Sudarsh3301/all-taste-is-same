# Portable dispositions: taste carries across categories as dispositions, not items

> Status (2026-12-03): superseded in part. Hand-made dispositions carry within media but not to physical goods; the thesis now runs through meaning and LLM representations. See `2026-12-02-findings-summary.md`.

Status: thesis and open hypotheses. Not a plan. Date: 2026-12-01.

## 1. The thesis in one example

If you know which casual wear a person buys, you can infer their choices in ethnic wear:
how patterned, how bright, how ornate, how flashy. The two categories share no garment types,
and the items are never worn together. What carries over is the person, not the item.

## 2. The thesis, domain-agnostic

A person's choices in any category come from two sources:

1. **Item-specific preference.** This film, this shirt, this dish. It does not carry over.
2. **Dispositions.** Stable positions of the person on expressive axes, such as intensity,
   ornament, novelty-seeking or tradition versus modernity. These show up in every category
   the person chooses from.

**Claim:** Dispositions can be estimated from choices in one category and projected onto
choices in a different category, including categories that share no item types and are
never consumed together.

## 3. What this is not

| Not this | Why it is different |
|---|---|
| Complementarity ("complete the look", "bought together") | Predicts which item fits *with* an item. Needs co-consumption. |
| Co-occurrence collaborative filtering | Learns item-item links from shared users. Fails when the target category has no history. |
| Cross-domain item mapping (EMCDR-style) | Maps item or user embeddings. Does not say *which part* of taste transfers. |
| Population trends | Predicts what everyone buys. Dispositions are per person. |

## 4. Definitions

- **Category:** a partition of items with no shared item types (casual wear, ethnic wear;
  films, books; restaurants, groceries).
- **Disposition axis:** a semantic dimension that every category can express, each in its own
  way (for example "intensity": loud prints in casual wear, heavy embroidery in ethnic wear,
  graphic violence in films, chilli heat in food).
- **Item score:** the position of an item on an axis, measured inside its own category.
- **Person disposition:** where the person's choices sit on an axis, **relative to what the
  category offered them**.

### The key measurement rule

Measure dispositions **as percentiles inside each category**, not as raw values.
Ethnic wear is more ornate than casual wear on average, so a raw ornament score mixes the
person with the category. The thesis predicts that a person at the 80th percentile of
flashiness in casual wear sits near a high percentile of flashiness in ethnic wear.

Strong form: the map between categories is the identity in percentile space.
Weak form: the map is linear (fit on shared users).
Null: no map beats the target category's population average.

## 5. Candidate axes (to confirm per domain)

| Axis | Meaning |
|---|---|
| Intensity / boldness | Loud versus quiet expression |
| Ornament / complexity | Plain versus detailed |
| Novelty / obscurity tolerance | Familiar and popular versus new and rare |
| Breadth | Narrow versus wide range of styles |
| Atypicality | Usual versus unusual combinations |
| Tradition versus modernity | Classic forms versus current forms |
| Price / quality posture | Value versus premium |

The data decides how many independent axes exist (check correlations across people).

## 6. Hypotheses (all open)

- **H1 Existence.** Inside one category, a person's axis positions are stable over time
  (split their history by time and compare).
- **H2 Transfer.** Axis positions in category A predict axis positions in category B, above
  the target population average, for categories with no shared item types.
- **H3 Selectivity.** Some axes transfer (personal dispositions) and some do not
  (occasion- or need-driven axes, for example formality).
- **H4 Distance.** Transfer weakens as the target category becomes more need-driven.
  A need-driven pair is the negative control.
- **H5 Niche.** Transfer strength differs between niche and mainstream people. Direction unknown.
- **H0 Null.** No axis transfers better than the target population average.
- **H6 Structure beats text.** For prediction across categories, a structured disposition
  profile beats textual agent memory (item-level facts written as text), and the gap is
  largest for categories that share no item types. Reasons to expect it: text memory stores
  facts, not percentiles relative to what was offered; it is retrieved by similarity to the
  request, so a fact from another category is often not retrieved; it anchors on details that
  do not transfer (brand, fabric, size); it carries no confidence. Test: same candidates, same
  ranker, three arms (text memory, disposition profile, both).

## 7. Criteria for choosing a domain

A domain is a good test bed if:

1. The same people choose in **2 or more categories with no shared item types**.
2. Items carry **expressive attributes** that can be measured (metadata, images, text).
3. Choice is driven by **taste more than by need**.
4. Each category offers **enough variety** on each axis for percentiles to mean something.
5. Data at the level of a person is **available** for research.

### Candidate domains (not yet checked against criterion 5 unless noted)

| Domain | Category pair examples | Example axes | Notes |
|---|---|---|---|
| Fashion | casual -> ethnic / party / modest wear | pattern, colour boldness, ornament, flashiness | H&M has person-level data and images (non-commercial licence, checked) |
| Home and decor | furniture -> textiles -> wall art | minimalism, colour boldness, tradition vs modern | |
| Food | restaurants -> groceries / recipes | spice level, adventurousness, cuisine novelty | |
| Media | films -> books -> music | darkness, pace, complexity, obscurity | Amazon 2023 and Douban have shared users across media |
| Beauty | makeup -> fragrance -> nails | boldness, novelty | |
| Travel | hotels -> activities -> dining | luxury, adventure, novelty | |

## 8. How it would be measured (domain-agnostic)

1. **Score items on axes** inside each category: metadata where it exists; otherwise a
   vision-language or language model with fixed axis descriptions; check against a small
   hand-labelled set.
2. **Estimate each person's percentile** on each axis from category A.
3. **Predict** their percentile, and then their item ranking, in category B.
4. **Floor:** category B population average. **Ceiling:** the person's own history in B.
5. **Report** the share of the floor-to-ceiling gap closed, as a matrix:
   axes x category pairs. This matrix is the main result.
6. **Controls:** shuffled people; a need-driven category pair; time-split to rule out
   simultaneous purchases.

## 9. Link to the taste passport

If H2 and H3 hold, a portable taste profile does not need item lists. It needs the
person's percentile on each transferable axis, with a confidence per axis. Such a profile is
small, readable and editable by the person, and readable by any store that can score its own
items on the same axes. Where a store uses its own embedding space, one rotation fitted on
its own catalogue maps the profile into that space.

## 10. Observations from prior work (sources, not results of this project)

- Entertainment preferences across music, film, books and TV share five dimensions
  (Rentfrow, Goldberg and Zilca, 2011).
- Preference for harmony is one factor across colour, shape, spatial layout and music
  (Palmer and Griscom, 2013).
- Omnivorous taste overlaps only partly across cultural domains (Voronin, 2025).
- Persona-level transfer between distant domains (gaming -> literature) does not
  systematically underperform near domains (2026 preprint, arXiv 2606.01783).
- Some customers systematically buy products that fail ("harbingers", Anderson et al. 2015);
  others systematically adopt future hits ("discoverers", 2016).
- One orthogonal rotation plus a scale aligned a generative image model (Krea 2, block 10)
  with a vision encoder (Qwen vision, layer 6): 68% exact match out of 40 unseen images,
  chance 2.5% (own experiment, 29 Nov 2026; small sample).

## 11. Open questions

- How many independent axes exist, and are they the same across domains?
- Is the map between categories closer to identity (strong form) or to a learned linear map?
- Do dispositions move with life events, season or occasion, and how fast?
- Which axes can be scored reliably from images or text alone?
