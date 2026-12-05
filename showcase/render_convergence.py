"""Draft convergence chart: values copied from llm_key_qwen3-0.6b.json / -1.7b.json (e1 mean|title, e3)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for f in Path("/usr/share/fonts/opentype/inter").glob("Inter-*.otf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Inter", "text.color": "#efefef", "xtick.color": "#9c9c9c",
                     "ytick.color": "#9c9c9c", "axes.labelcolor": "#9c9c9c"})
BG, TXT, TXT2, GRID = "#0f1115", "#efefef", "#9c9c9c", "#2c3038"
BLUE, ORANGE, AQUA, GRAY = "#338ced", "#e76624", "#00a888", "#6b707a"
layers = np.arange(2, 29, 2)
small = [0.297, 0.351, 0.333, 0.348, 0.384, 0.335, 0.305, 0.301, 0.3, 0.323, 0.411, 0.416, 0.418, 0.423]
big = [0.317, 0.394, 0.378, 0.445, 0.488, 0.419, 0.401, 0.388, 0.395, 0.425, 0.526, 0.509, 0.515, 0.512]
null_ = [0.032, 0.036, 0.038, 0.022, 0.032, 0.036, 0.04, 0.026, 0.033, 0.024, 0.041, 0.028, 0.027, 0.022]
users = [10, 30, 100]
key, meta, ceil = [0.375, 0.478, 0.526], [0.186, 0.215, 0.228], [0.504, 0.858, 0.986]


def style(ax):
    ax.set_facecolor(BG)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#3a3f4b")
    ax.tick_params(length=0, labelsize=10)
    ax.yaxis.grid(True, color=GRID, lw=0.8)


fig, (a, b) = plt.subplots(1, 2, figsize=(14, 6.2), dpi=150, facecolor=BG, gridspec_kw=dict(wspace=0.5))
fig.subplots_adjust(left=0.06, right=0.8, top=0.76, bottom=0.14)
style(a)
a.plot(layers, big, color=BLUE, lw=2.4, marker="o", ms=6, mec=BG, mew=1.5)
a.plot(layers, small, color=BLUE, lw=2, alpha=0.45, marker="o", ms=5, mec=BG, mew=1.5)
a.plot(layers, null_, color=GRAY, lw=1.5, ls=(0, (3, 3)))
a.text(28.6, big[-1] + 0.012, "Qwen3-1.7B", color=TXT, fontsize=11, va="center")
a.text(28.6, small[-1] - 0.012, "Qwen3-0.6B", color=TXT2, fontsize=11, va="center")
a.text(28.6, null_[-1], "shuffled key", color=TXT2, fontsize=10, va="center")
a.annotate("0.526 at layer 22", (22, 0.526), (14.5, 0.585), color=TXT, fontsize=10.5,
           arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.8))
a.set_xlim(1, 28)
a.set_ylim(0, 0.62)
a.set_xticks([2, 8, 14, 20, 28], ["2", "8", "14", "20", "28 (last)"])
a.set_xlabel("Layer depth (both models have 28)", fontsize=10)
a.set_ylabel("Text → taste, 1-of-40 top-1", fontsize=10)
a.set_title("The bigger model is closer to human taste at every depth", loc="left", fontsize=14.5,
            fontweight="semibold", pad=30, color=TXT)
a.text(0, 1.05, "Held-out films: 14 of 14 layers higher for 1.7B than for 0.6B", transform=a.transAxes,
       fontsize=10, color=TXT2)

style(b)
x = np.arange(3)
b.fill_between(x, key, ceil, color=BLUE, alpha=0.08, lw=0)
b.plot(x, ceil, color=TXT, lw=2, marker="o", ms=6, mec=BG, mew=1.5)
b.plot(x, key, color=BLUE, lw=2.4, marker="o", ms=6, mec=BG, mew=1.5)
b.plot(x, meta, color=GRAY, lw=2, marker="o", ms=5, mec=BG, mew=1.5)
for v, lab, col in ((ceil, "taste map vs itself\n(2 halves of the users)", TXT), (key, "LLM key", BLUE),
                    (meta, "genre, year, popularity", TXT2)):
    b.text(2.12, v[-1], f"{v[-1]:.3f}  {lab}", color=col if col != BLUE else TXT, fontsize=10.5, va="center")
b.text(1.35, 0.72, "gap the text\nmodel has not closed", color=TXT2, fontsize=10, ha="center")
b.set_xticks(x, ["10% of users", "30%", "100%"])
b.set_xlim(-0.15, 2.1)
b.set_ylim(0, 1.05)
b.set_ylabel("1-of-40 top-1, held-out films", fontsize=10)
b.set_title("More viewers sharpen taste faster than the key closes in", loc="left", fontsize=14.5,
            fontweight="semibold", pad=30, color=TXT)
b.text(0, 1.05, "At full data the key reaches about half of what taste agrees with itself", transform=b.transAxes,
       fontsize=10, color=TXT2)
fig.savefig("convergence_draft.png", facecolor=BG)
