"""Two maps of the same 2,000 films, before and after 1 rotation (MP4 + GIF frames).

Points are real (showcase_3d.npz). The AI map shown is the real text-space shape after the key;
it starts at an arbitrary orientation and is turned rigidly into place, so no point moves
relative to another.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from render_stills import BG, PAL, REGION, TXT, TXT2, canvas, cloud, d, project

FPS, DUR = 30, 11.0
SHOW = [2, 4, 6]  # labelled regions, far apart on both maps: modern horror, recent hits, classics
EX = {2: "The Babadook", 4: "Knives Out", 6: "Rear Window", 3: "Mars Attacks!"}

T, X, cl = d["m1_taste"], d["m1_text"], d["m1_cluster"]
T, X = T - T.mean(0), X - X.mean(0)
T = T / np.percentile(np.linalg.norm(T, axis=1), 90)
X = X / np.percentile(np.linalg.norm(X, axis=1), 90)
cols = [PAL[k] for k in cl]
START = Rotation.from_rotvec(np.deg2rad(140) * np.array([0.3, 0.8, 0.5]) / np.linalg.norm([0.3, 0.8, 0.5]))
turn = Slerp([0, 1], Rotation.concatenate([START, Rotation.identity()]))


def seg(t, a, b):
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def labels(ax, P, V, c, s, alpha):
    for k in SHOW:
        x, y, _ = project(P[cl == k].mean(0)[None], V, c, s)
        ax.text(x[0], y[0] + 6, REGION[k], fontsize=12, color=TXT, ha="center", va="bottom",
                fontweight="semibold", alpha=alpha, zorder=20)
        ax.text(x[0], y[0] - 2, EX[k], fontsize=9.5, color=TXT2, ha="center", va="top", style="italic",
                alpha=alpha, zorder=20)


def frame(t, path):
    fig, ax = canvas()
    V = Rotation.from_euler("xy", [-18, 30 + 2.5 * t], degrees=True).as_matrix()
    fade, mv, lab = seg(t, 0, 0.8), seg(t, 1.6, 5.6), seg(t, 5.8, 6.4)
    cL, cR, s = (330, 360), (950, 360), 200
    P = X @ turn(mv).as_matrix().T
    cloud(ax, P, cols, V, cL, s, alpha=0.75 * fade)
    cloud(ax, T, cols, V, cR, s, alpha=0.75 * fade)
    if lab > 0:
        labels(ax, P, V, cL, s, lab)
        labels(ax, T, V, cR, s, lab)
    ax.text(cL[0], 672, "How an AI groups films", fontsize=19, color=TXT, ha="center", fontweight="semibold", alpha=fade)
    ax.text(cL[0], 646, "by what they are about", fontsize=13, color=TXT2, ha="center", alpha=fade)
    ax.text(cR[0], 672, "How viewers group films", fontsize=19, color=TXT, ha="center", fontweight="semibold", alpha=fade)
    ax.text(cR[0], 646, "by what they watch together", fontsize=13, color=TXT2, ha="center", alpha=fade)
    caps = [(0.8, 1.9, "2,000 films. Each dot is a film, coloured by its viewer group."),
            (1.9, 5.7, "Turn the AI's map once…"),
            (5.7, 99, "…and the groups line up: horror on horror, classics on classics.")]
    for a, b, txt in caps:
        al = seg(t, a, a + 0.3) * (1 - seg(t, b - 0.25, b))
        if al > 0:
            ax.text(640, 118, txt, fontsize=17, color=TXT, ha="center", alpha=al)
    x0 = 75  # legend: every colour named
    for k in range(8):
        ax.scatter(x0, 50, s=60, color=PAL[k], alpha=fade, lw=0)
        ax.text(x0 + 11, 50, REGION[k], fontsize=10.5, color=TXT2, va="center", alpha=fade)
        x0 += 30 + 7.1 * len(REGION[k])
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "maps_frames")
    out.mkdir(exist_ok=True)
    only = [float(x) for x in sys.argv[2:]]
    for i, t in enumerate(only or [i / FPS for i in range(int(DUR * FPS))]):
        frame(t, out / (f"t{t:05.2f}.png" if only else f"f{i:04d}.png"))
