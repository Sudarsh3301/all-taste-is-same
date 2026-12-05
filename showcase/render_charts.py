"""Render the 2 static charts from stored results (values copied from data/results/*.json)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

for f in Path("/usr/share/fonts/opentype/inter").glob("Inter-*.otf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Inter", "text.color": "#efefef", "axes.labelcolor": "#9c9c9c",
                     "xtick.color": "#9c9c9c", "ytick.color": "#9c9c9c", "axes.edgecolor": "#3a3f4b"})
BG, TXT, TXT2, GRID = "#191919", "#efefef", "#9c9c9c", "#2c3038"
BLUE, ORANGE, AQUA, GRAY = "#338ced", "#e76624", "#00a888", "#6b707a"
HERE = Path(__file__).parent


def style(ax):
    ax.set_facecolor(BG)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, labelsize=10)


def cheats():
    # llm_key_qwen3-1.7b.json: e1 layer 22 (mean, title / notitle), baselines; chance 1/40
    rows = [("Qwen3 key", 0.526, BLUE), ("…titles removed", 0.376, BLUE),
            ("…genre, year, popularity\nregressed out", 0.288, BLUE),
            ("Metadata: genre, year,\npopularity", 0.228, GRAY), ("TF-IDF on descriptions", 0.160, GRAY),
            ("Key learned on\nshuffled pairs", 0.041, GRAY)]
    # item_level.json by_niche_quintile.films (Recall@20, books -> films, 25,144 users)
    lines = [("Popularity", [0.0911, 0.0384, 0.0226, 0.0142, 0.0060], AQUA),
             ("Supervised user-taste map", [0.0289, 0.0212, 0.0167, 0.0100, 0.0048], ORANGE),
             ("Text meaning (bge-small)", [0.0057, 0.0060, 0.0058, 0.0074, 0.0078], BLUE)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 6.4), dpi=150, facecolor=BG,
                               gridspec_kw=dict(width_ratios=[1.05, 1], wspace=0.42))
    fig.subplots_adjust(left=0.16, right=0.9, top=0.78, bottom=0.17)
    style(a)
    y = np.arange(len(rows))[::-1]
    a.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.62, zorder=3)
    for yi, (lab, v, c) in zip(y, rows):
        a.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=11, color=TXT)
    a.set_yticks(y, [r[0] for r in rows], fontsize=11, color=TXT)
    a.axvline(0.025, color=TXT2, ls=(0, (3, 3)), lw=1, zorder=4)
    a.text(0.03, y[0] + 0.55, "chance 0.025", fontsize=9.5, color=TXT2)
    a.set_xlim(0, 0.6)
    a.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    a.set_xlabel("Top-1 accuracy, 1 of 40", fontsize=10)
    a.set_title("The key is not titles, genres or popularity", loc="left", x=-0.27, fontsize=15,
                fontweight="semibold", pad=34, color=TXT)
    a.text(-0.27, 1.06, "Held-out films: find the film's own taste vector among 40, matched on popularity",
           transform=a.transAxes, fontsize=10, color=TXT2)
    a.text(-0.27, -0.2, "After the same regression, metadata alone scores 0.059.", transform=a.transAxes,
           fontsize=9.5, color=TXT2)

    style(b)
    b.spines["left"].set_visible(False)
    x = np.arange(5)
    for lab, v, c in lines:
        b.plot(x, v, color=c, lw=2, marker="o", ms=7, mec=BG, mew=2, zorder=3, label=lab)
        b.text(4.15, v[-1], f"{v[-1]:.4f}", va="center", fontsize=10, color=TXT)
    b.set_yscale("log")
    b.set_ylim(0.003, 0.15)
    b.set_yticks([0.005, 0.01, 0.02, 0.05, 0.1], ["0.005", "0.01", "0.02", "0.05", "0.1"])
    b.minorticks_off()
    b.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    b.set_xticks(x, ["Q1\nmainstream", "Q2", "Q3", "Q4", "Q5\nniche"], fontsize=10)
    b.set_xlim(-0.2, 4.6)
    b.set_ylabel("Recall@20 (log scale)", fontsize=10)
    b.set_xlabel("Users by how niche their film taste is", fontsize=10)
    b.legend(loc="upper right", frameon=False, fontsize=10, labelcolor=TXT)
    b.set_title("For niche users, popularity collapses; meaning holds", loc="left", fontsize=15,
                fontweight="semibold", pad=34, color=TXT)
    b.text(0, 1.06, "From a user's liked books, rank films · 25,144 users", transform=b.transAxes,
           fontsize=10, color=TXT2)
    fig.savefig(HERE / "remove_the_cheats.png", facecolor=BG)


def bookshelf():
    # showcase_library.json: percentile of each owned book among catalogue books of the same
    # popularity decile (adaptations of watched films removed); mean = popularity-matched AUC
    d = json.load(open(HERE / "lib_pm.json"))
    rows = [("Qwen3 key,\nfrom your liked films", d["llm"], BLUE), ("Popularity", d["popularity"], AQUA),
            ("Text match\n(bge-small)", d["bge"], GRAY)]
    fig, ax = plt.subplots(figsize=(12, 5.6), dpi=150, facecolor=BG)
    fig.subplots_adjust(left=0.17, right=0.88, top=0.72, bottom=0.15)
    style(ax)
    rng = np.random.default_rng(0)
    for k, (lab, v, c) in enumerate(rows):
        yk = 2 - k
        v = np.array(v) * 100
        ax.scatter(v, yk + rng.uniform(-0.22, 0.22, len(v)), s=34, color=c, alpha=0.85, ec=BG, lw=0.8, zorder=3)
        m = np.median(v)
        ax.plot([m, m], [yk - 0.32, yk + 0.32], color=TXT, lw=2.2, zorder=4)
        ax.text(102.5, yk, f"AUC {np.mean(v) / 100:.2f}", va="center", fontsize=12, color=TXT, fontweight="semibold")
    ax.set_yticks([2, 1, 0], [r[0] for r in rows], fontsize=11.5, color=TXT)
    ax.axvline(50, color=TXT2, ls=(0, (3, 3)), lw=1, zorder=2)
    ax.text(50.8, 2.48, "chance", fontsize=9.5, color=TXT2)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.55, 2.6)
    ax.set_xticks([0, 25, 50, 75, 100], ["bottom", "25", "50", "75", "top"])
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_xlabel("Rank of each owned book among books of similar popularity (percentile)", fontsize=10)
    ax.set_title("Your film taste finds your bookshelf", loc="left", x=-0.17, fontsize=16,
                 fontweight="semibold", pad=64, color=TXT)
    ax.text(-0.17, 1.08, "100 books you own, each ranked against the books of its own popularity decile, out of 29,716 "
            "Amazon books.\nBooks adapted into films you watched are removed. White tick = median.",
            transform=ax.transAxes, fontsize=10, color=TXT2, va="bottom")
    fig.savefig(HERE / "bookshelf.png", facecolor=BG)


if __name__ == "__main__":
    cheats()
    bookshelf()
