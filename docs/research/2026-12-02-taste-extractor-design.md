# The taste extractor: one instrument, designed from the thesis

> Status (2026-12-03): not built beyond `rerate.py` (blind re-rating, 51 films logged). The review findings and the axis-free change were never written in; the research moved to cross-domain transfer. See `README.md` in this folder.

Status: design. Date: 2026-12-02. Companion to `2026-12-01-portable-dispositions-thesis.md`.

## 1. The cohesive idea in one paragraph

A person's taste has two layers: item-specific preferences, which stay inside a category,
and dispositions, which are positions on expressive axes (intensity, pace, darkness,
novelty, return versus novelty...) measured relative to what the person was offered.
Dispositions carry across categories and across stores. Text memory and star ratings
capture them badly: ratings are noisy and inflated by nostalgia, and text stores facts,
not positions. The extractor is a short, designed set of questions that measures the
dispositions directly, separates them from noise, nostalgia and occasion, and writes a
portable, readable profile. Run on one person (me) it is the case study; run as a
5-minute flow on anyone it is the onboarding for the taste passport.

## 2. What the extractor must measure

Each construct exists because the thesis needs it.

| # | Construct | Why the thesis needs it | Signal |
|---|---|---|---|
| C1 | Current preference | Old ratings mix taste with history | Blind re-rating |
| C2 | Noise floor | Sets the best possible accuracy for this person | Blind repeat of 10 films after 3+ days |
| C3 | Nostalgia | Separates past attachment from present taste | Old minus new rating, against times watched and time since last watch |
| C4 | Attachment type | Admiration (rated high, not rewatched) versus comfort (rewatched) | Times watched, last watched |
| C5 | Revealed axis positions | The dispositions themselves | Contrast pairs (section 4) |
| C6 | Stated axis positions | Stated versus revealed gap is a finding | 10 short self-report items |
| C7 | Reasons and dislikes | Gives the "why" and the negative space that ratings lack | Review paragraph, own words |
| C8 | Occasion | Separates axes that are personal from axes driven by occasion (H3) | "When would you choose this?" |
| C9 | Avoidance and unlogged history | What the person never chose is part of the taste | Sweep of well-known films: seen / want / not interested |
| C10 | Second category | Needed to test transfer (H2) on this person | Same axis probes in books, music or clothing |

## 3. Rules that keep the signals clean

1. Hide the earlier rating and the crowd rating until the session ends.
2. Random order inside each module, never diary order.
3. Write reviews before reading any other review. No LLM polishing.
4. Mark memory (clearly / partly / barely) for every rated film.
5. Append only. Never overwrite an answer. Every answer is one event.
6. Record which module and which position showed each item (for later bias checks).

## 4. Contrast pairs: the core of the instrument

Ratings are noisy (people repeat their own ratings with RMSE about 0.56 to 0.82 stars,
Amatriain et al. 2009). Pairwise choices are more robust. A **contrast pair** is two films
of similar crowd quality and similar genre that differ mainly on one axis. Choosing one
reveals the person's position on that axis, with quality held roughly constant.

- 3 to 4 pairs per axis, with the direction randomised (left / right).
- "No preference" is allowed and recorded.
- First version: pairs built from axes that need no model (era, popularity, runtime,
  language). Later version: pairs built from axis scores taken from crowd reviews
  (the 847K-film dataset) once those scores are checked against hand labels.
- Later still: choose the next pair where the profile is most uncertain (active selection).

## 5. Modules and order

| Module | Constructs | Items | Time |
|---|---|---|---|
| M1 Self-report | C6 | 10 Likert items, one per axis | 2 min |
| M2 Seen sweep | C9 | 60 well-known films not in the log | 5 min |
| M3 Re-rate + history | C1, C3, C4 | 40 films (high old ratings, crowd-disagreement, random) | 20 min |
| M4 Reviews | C7, C8 | 15 films: 5 top, 5 bottom, 5 biggest nostalgia change | 20 min |
| M5 Contrast pairs | C5 | 30 to 40 pairs | 10 min |
| M6 Repeat | C2 | 10 films from M3, 3+ days later | 5 min |
| M7 Second category | C10 | 15 items in one other category + same axis probes | 15 min |

Session 1: M1, M2, M3. Session 2 (3+ days later): M6, M5, M4. Session 3: M7.
Self-report comes first so that the later modules cannot shape it.

## 6. What the extractor produces

The profile, recomputed after each session:

- Per axis: revealed percentile, confidence, stated position, and the gap between them.
- Nostalgia: mean rating change, and how it depends on times watched and time since.
- Noise floor: repeat RMSE.
- Attachment split: comfort films versus admired films.
- Occasion map: which axes move with occasion.
- Avoidance: what the person says no to.
- A short readable summary generated from the numbers (the readable passport),
  never from free text alone.

## 7. Data model

One append-only event log. Each row: timestamp, module, item, signal type, value,
memory, position, free text. Signal types: `stated_axis`, `seen_sweep`, `rerating`,
`history`, `review`, `occasion`, `pair_choice`, `repeat`, `second_category`.
The current `rerate.py` covers M3 and the history fields; the other modules are to build.

## 8. Dependencies and open choices

- M5 beyond the model-free axes needs axis scores per film (crowd reviews + a model,
  checked against my own labels from M4).
- M2 needs a list of well-known films (crowd dataset, top by popularity).
- M3's "crowd-disagreement" sampling needs crowd ratings (same dataset).
- Which second category for M7: books, music or clothing. Decided by which one I have
  real history in.
- Open: does the extractor generalise as a 5-minute onboarding? Test by running only
  M1 + M5 on other people and comparing to their full history.
