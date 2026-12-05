"""Text -> film taste chart. Values: llm_key_qwen3-1.7b.json / -0.6b.json (e1 mean|title, best layer
film_orth) and baselines.metadata.film_orth; chance = 1/40. Same films and split for every bar."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for f in Path("/usr/share/fonts/opentype/inter").glob("Inter-*.otf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Inter"})
BG, TXT, TXT2 = "#0f1115", "#efefef", "#9c9c9c"
BLUE, GRAY = "#338ced", "#6b707a"

rows = [("Qwen3-1.7B, layer 22", 0.526, BLUE, 1.0), ("Qwen3-0.6B, layer 28", 0.423, BLUE, 0.55),
        ("Genre, year and popularity", 0.228, GRAY, 1.0), ("Chance", 0.025, GRAY, 0.6)]
fig, ax = plt.subplots(figsize=(12, 5.4), dpi=150, facecolor=BG)
fig.subplots_adjust(left=0.24, right=0.93, top=0.72, bottom=0.14)
ax.set_facecolor(BG)
for s in ("top", "right", "left", "bottom"):
    ax.spines[s].set_visible(False)
y = list(range(len(rows)))[::-1]
for yi, (lab, v, c, a) in zip(y, rows):
    ax.barh(yi, v, color=c, alpha=a, height=0.6, zorder=3)
    ax.text(v + 0.01, yi, f"{v * 100:.1f}%" if v < 0.05 else f"{v * 100:.0f}%", va="center",
            fontsize=15, color=TXT, fontweight="semibold")
ax.set_yticks(y, [r[0] for r in rows], fontsize=13, color=TXT)
ax.set_xlim(0, 0.62)
ax.set_xticks([])
ax.tick_params(length=0)
ax.set_title("A language model's reading of a film predicts who watches it", loc="left", x=-0.31,
             fontsize=20, fontweight="semibold", pad=58, color=TXT)
ax.text(-0.31, 1.1, "From the film's text alone, pick the film with the same audience out of 40 equally popular films.",
        transform=ax.transAxes, fontsize=12.5, color=TXT2)
ax.text(-0.31, -0.16, "Audiences come from 10M Letterboxd ratings. Films held out from fitting. The models were never trained on ratings.",
        transform=ax.transAxes, fontsize=11, color=TXT2)
fig.savefig(Path(__file__).with_name("text_reads_taste.png"), facecolor=BG)
