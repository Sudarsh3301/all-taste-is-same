"""The 3 README charts (the claim is the README heading, so images carry no title), each in a dark and a light version (GitHub <picture> sources).

Values, all from data/results/:
  shelf      arch_upgrades_128_256_2048.json rank@128: library_auc 0.853
  text       llm_key_qwen3-1.7b.json / -0.6b.json, e1 mean|title layer 22 film_ridge 0.641 / 0.565;
             baselines.metadata.film_ridge 0.378; chance 1/40. Same films, split and map for every bar.
  niche      arch_upgrades_128_256_2048.json rank@128 0.0141 (same setup as the shelf); q5_ease.json EASE 0.0120, popularity 0.0060;
             paired difference from the per-user .npz files, 2,000 bootstraps: +0.0003 to +0.0037.
Run: python showcase/render_readme_charts.py  (needs matplotlib and the Inter font)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in Path("/usr/share/fonts/opentype/inter").glob("Inter-*.otf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Inter"})
OUT = Path(__file__).parent
THEMES = {
    "dark": dict(bg="#0d1117", txt="#e6edf3", txt2="#9198a1", accent="#f0883e", ref="#8b949e", ref2="#656c76"),
    "light": dict(bg="#ffffff", txt="#1f2328", txt2="#59636e", accent="#d4622a", ref="#8c959f", ref2="#c8d1da"),
}
CHARTS = {
    "shelf_scoreboard": dict(
        sub="Out of 100 pairs (a book I own, a random book), how often it ranks mine higher. It never saw my shelf.",
        foot="85 films I rated 4 or 5 stars. 111 books I own, inside a catalogue of 30,000 books.",
        rows=[("My film taste", 85, "accent"), ("Coin flip", 50, "ref2")],
        xmax=100, fmt=lambda v: f"{v:.0f}", left=0.2, h=3.4),
    "text_reads_taste": dict(
        sub="Pick the film with the same fans out of 40 equally popular films, from each film's title and description.",
        foot="Fans from 10M Letterboxd ratings. One linear map per row, fitted on 8,000 films, tested on 2,000 others. Both models at layer 22.",
        rows=[("Qwen3-1.7B", 0.641, "accent"), ("Qwen3-0.6B", 0.565, "ref"), ("Qwen3-1.7B, no title", 0.367, "ref"),
              ("Genre, year and popularity", 0.378, "ref"), ("Chance", 0.025, "ref2")],
        xmax=0.75, fmt=lambda v: f"{v * 100:.1f}%" if v < 0.05 else f"{v * 100:.0f}%", left=0.25, h=4.9),
    "niche_vs_ease": dict(
        sub="From up to 10 books a person liked, rank 14,812 films. Share of their liked films found in the top 20.",
        foot="5,028 Amazon users whose liked films are least popular. A random guess gets 20 of 14,812 films, so it finds 0.14%.",
        rows=[("LLM taste match\nno shared customers", 0.0141, "accent"),
              ("EASE, a trained recommender\n~20,000 shared customers", 0.0120, "ref"),
              ("Bestseller list", 0.0060, "ref2"), ("Random guess", 20 / 14812, "ref2")],
        xmax=0.0165, fmt=lambda v: f"{v * 100:.2f}%" if v < 0.002 else f"{v * 100:.1f}%", left=0.31, h=4.4),
}

for name, c in CHARTS.items():
    for theme, t in THEMES.items():
        fig, ax = plt.subplots(figsize=(12, c["h"]), dpi=150, facecolor=t["bg"])
        fig.subplots_adjust(left=c["left"], right=0.93, top=1 - 0.8 / c["h"], bottom=0.66 / c["h"])
        ax.set_facecolor(t["bg"])
        for s in ax.spines.values():
            s.set_visible(False)
        y = list(range(len(c["rows"])))[::-1]
        for yi, (lab, v, col) in zip(y, c["rows"]):
            ax.barh(yi, v, color=t[col], height=0.6, zorder=3)
            ax.text(v + c["xmax"] * 0.012, yi, c["fmt"](v), va="center", fontsize=15, color=t["txt"],
                    fontweight="semibold")
        ax.set_yticks(y, [r[0] for r in c["rows"]], fontsize=13, color=t["txt"])
        ax.set_xlim(0, c["xmax"])
        ax.set_xticks([])
        ax.tick_params(length=0)
        x0 = -c["left"] / (0.93 - c["left"]) + 0.02
        ax.text(x0, 1 + 0.45 / (c["h"] - 1.46), c["sub"], transform=ax.transAxes, fontsize=13.5, color=t["txt2"])
        ax.text(x0, -0.5 / (c["h"] - 1.46), c["foot"], transform=ax.transAxes, fontsize=12, color=t["txt2"])
        fig.savefig(OUT / f"{name}-{theme}.png", facecolor=t["bg"])
        plt.close(fig)
