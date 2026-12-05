"""Niche users, books -> films. Values: data/results/q5_upgrades.json (domwhiten = per-domain
centre + scale, PCA 64), q5_ease.json (EASE, lambda 4000, ~20,000 shared users; popularity).
Paired difference route - EASE: q5_upgrades_per_user.npz vs q5_ease_per_user.npz, 2,000 bootstraps."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in Path("/usr/share/fonts/opentype/inter").glob("Inter-*.otf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Inter"})
BG, TXT, TXT2 = "#0f1115", "#efefef", "#9c9c9c"
ACCENT, GRAY = "#f08a4b", "#6b707a"

rows = [("Meaning route\n0 users who rated both", 0.0140, ACCENT, 1.0),
        ("EASE recommender\ntrained on ~20,000 users who rated both", 0.0120, GRAY, 1.0),
        ("Bestseller list", 0.0060, GRAY, 0.6)]
fig, ax = plt.subplots(figsize=(12, 5.4), dpi=150, facecolor=BG)
fig.subplots_adjust(left=0.31, right=0.93, top=0.72, bottom=0.14)
ax.set_facecolor(BG)
for s in ("top", "right", "left", "bottom"):
    ax.spines[s].set_visible(False)
y = list(range(len(rows)))[::-1]
for yi, (lab, v, c, a) in zip(y, rows):
    ax.barh(yi, v, color=c, alpha=a, height=0.6, zorder=3)
    ax.text(v + 0.0002, yi, f"{v * 100:.1f}%", va="center", fontsize=15, color=TXT, fontweight="semibold")
ax.set_yticks(y, [r[0] for r in rows], fontsize=13, color=TXT)
ax.set_xlim(0, 0.0165)
ax.set_xticks([])
ax.tick_params(length=0)
ax.set_title("For niche readers, meaning beats overlap", loc="left", x=-0.45, fontsize=20,
             fontweight="semibold", pad=58, color=TXT)
ax.text(-0.45, 1.1, "From up to 10 books a person liked, rank 14,812 films. Share of their liked films found in the top 20.",
        transform=ax.transAxes, fontsize=12.5, color=TXT2)
ax.text(-0.45, -0.16, "Most niche fifth of 5,028 Amazon users. Meaning route minus EASE, same users: +0.2 points (95% CI +0.03 to +0.37).",
        transform=ax.transAxes, fontsize=11, color=TXT2)
fig.savefig(Path(__file__).with_name("niche_vs_ease.png"), facecolor=BG)
