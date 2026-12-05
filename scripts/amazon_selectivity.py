"""Selectivity test: does obscurity transfer more among taste categories than toward routine ones?

Groups are fixed here, before any result is seen.
Uses category() and pair() from amazon_axes.py (same split, same controls).
Run from the repo root: python scripts/amazon_selectivity.py [--min 10] [--min-pair 1000]
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from amazon_axes import DATA, category, pair  # noqa: E402

GROUPS = {
    "media": ["Books", "Kindle_Store", "Movies_and_TV", "CDs_and_Vinyl", "Video_Games"],
    "style": ["Clothing_Shoes_and_Jewelry", "Beauty_and_Personal_Care"],
    "routine": ["Health_and_Household", "Tools_and_Home_Improvement", "Office_Products", "Grocery_and_Gourmet_Food"],
    "ambiguous": ["Toys_and_Games"],  # often bought as gifts for children
}
# Books and Kindle_Store sell the same titles in 2 formats: content overlap, so excluded from block means
CONTENT_OVERLAP = {frozenset(["Books", "Kindle_Store"])}


def group_of(c):
    return next(g for g, cs in GROUPS.items() if c in cs)


def block(g1, g2):
    taste = {"media", "style"}
    if "ambiguous" in (g1, g2):
        return "ambiguous"
    if g1 in taste and g2 in taste:
        return "taste-taste"
    if g1 == g2 == "routine":
        return "routine-routine"
    return "taste-routine"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min", type=int, default=10)
    ap.add_argument("--min-pair", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cats = [c for cs in GROUPS.values() for c in cs]
    data = {}
    for c in cats:
        data[c], st = category(c, a.min, a.seed)
        print(c, st, flush=True)
    rows = []
    for x, y in combinations(cats, 2):
        n = len(data[x].index.intersection(data[y].index))
        if n < a.min_pair:
            rows.append(dict(a=x, b=y, n=n, skipped=True))
            continue
        r = pair(data[x], data[y])["obscurity"]
        z = np.arctanh(r["r_partial_unique"])
        se = 1 / np.sqrt(n - 3)
        rows.append(dict(a=x, b=y, n=n, block=block(group_of(x), group_of(y)),
                         overlap=frozenset([x, y]) in CONTENT_OVERLAP,
                         r_raw=r["r_raw"], r_unique=r["r_partial_unique"],
                         ci=[float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))],
                         r_unique_gender=r.get("r_partial_unique_gender")))
    used = [r for r in rows if not r.get("skipped") and not r["overlap"]]
    blocks = {}
    for b in ("taste-taste", "taste-routine", "routine-routine", "ambiguous"):
        v = [r["r_unique"] for r in used if r["block"] == b]
        blocks[b] = dict(n_pairs=len(v), mean=float(np.mean(v)) if v else None,
                         min=float(np.min(v)) if v else None, max=float(np.max(v)) if v else None)
    out = dict(min_items=a.min, min_pair=a.min_pair, seed=a.seed, groups=GROUPS, blocks=blocks, pairs=rows)
    (DATA / "results" / f"amazon_selectivity_min{a.min}_seed{a.seed}.json").write_text(json.dumps(out, indent=2))
    print("\n| Block | pairs | mean r_unique | min | max |\n|---|---|---|---|---|")
    for b, v in blocks.items():
        f = lambda t: "n/a" if t is None else f"{t:.3f}"
        print(f"| {b} | {v['n_pairs']} | {f(v['mean'])} | {f(v['min'])} | {f(v['max'])} |")
    print("\n| A | B | n | block | r_raw | r_unique | 95% CI |\n|---|---|---|---|---|---|---|")
    for r in sorted(used, key=lambda r: -r["r_unique"]):
        print(f"| {r['a']} | {r['b']} | {r['n']:,} | {r['block']} | {r['r_raw']:.3f} | {r['r_unique']:.3f} | "
              f"{r['ci'][0]:.3f} to {r['ci'][1]:.3f} |")
    skipped = [f"{r['a']}-{r['b']} (n={r['n']})" for r in rows if r.get("skipped")]
    print(f"\nskipped (n < {a.min_pair}): {len(skipped)}: {', '.join(skipped)}")


if __name__ == "__main__":
    main()
