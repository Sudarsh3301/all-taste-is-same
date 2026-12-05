# Showcase visuals (2026-12-03)

| File | What it shows | Data |
|---|---|---|
| `rotation_lock.mp4`, `.gif` | 14 s. 8 taste regions (k-means means of 2,000 held-out films) in the Qwen3-1.7B layer-22 text space and in the Letterboxd taste space; 1 rotation locks them: 8 of 8 nearest-region matches, shuffled key 2 of 8 | `clusters.json` |
| `remove_the_cheats.png` | Left: film 1-of-40 top-1 for the key and its controls. Right: books → films Recall@20 by user niche quintile | values copied from `data/results/llm_key_qwen3-1.7b.json` and `item_level.json` |
| `bookshelf.png` | kafka01's 100 owned books (adaptations removed), percentile within popularity decile, among 29,716 books: Qwen3 key 0.74, popularity 0.54, bge-small 0.45 | `lib_pm.json` |

How the points were made: `scripts/showcase_data.py` (run from the repo root; writes
`data/results/showcase_points.json` and `showcase_library.json`; its key reproduces 0.526).

Notes:
- The film is a 3D view (PCA of the 8 taste-region means) of a 64-dimensional key. The text
  constellation is the real text-space shape after the key; the film starts it at an arbitrary
  orientation and turns it rigidly into place.
- Single films do not lock visibly in 3D (the 8 most-watched held-out films: mean 57° after the
  key vs 63° shuffled); region means do. That is why the film uses regions.
- Rendering needs matplotlib, scipy and ffmpeg (`render_rotation.py`, `render_charts.py`).

## Public set, after 2 reader reviews (2026-12-03)

| File | Use | Data |
|---|---|---|
| `my_taste_galaxy.png` | Hero image. 29,716 books around "me"; distance = the AI's rank for the book among books of the same popularity decile; wedge = nearest of my 4 film-taste clusters. 55% of my 100 owned books (adaptations removed) sit inside the top-quarter ring, 25% by chance | `scripts/showcase_3d.py` → `data/results/showcase_3d.npz`; `render_stills.py` |
| `shelf_scoreboard-{dark,light}.png` | My shelf: a book I own ranks above a random book 85 of 100 times (coin flip 50) | `arch_upgrades_128_256_2048.json` rank@128 |
| `text_reads_taste-{dark,light}.png` | Pick the film with the same audience out of 40, one linear (ridge) map per row, layer 22: Qwen3-1.7B 64%, Qwen3-0.6B 56%, genre/year/popularity 38%, chance 2.5% | `llm_key_qwen3-*.json` film_ridge |
| `niche_vs_ease-{dark,light}.png` | 5,028 niche Amazon users, books -> films, Recall@20: LLM taste match 1.4%, EASE 1.2%, bestseller list 0.6%; ahead of EASE by 0.2 points (95% CI 0.03 to 0.37) | `q5_upgrades.json`, `q5_ease.json`, per-user `.npz` |

All README charts: `render_readme_charts.py` (dark and light versions; the claim is the README heading).
| `evidence/two_maps.mp4`, `.gif` | For the "how it was tested" page only. Readers saw the left (AI) map as still mixed after the rotation: region means match, single films only loosely (3D: 45% nearest own region; shuffled 19%; taste vs itself 76%) | `showcase_3d.npz`; `render_maps_anim.py` |

Not for public posts: `rotation_lock.*`, `stills/convergence_draft.png` (the right panel shows the taste
map agreeing with itself far more than the key closes in), `remove_the_cheats.png`, `bookshelf.png`.

Note: the book picks are made in the shared Qwen3 layer-22 space, not through the rotation key; the key
is the evidence that this layer's geometry matches viewer taste.
