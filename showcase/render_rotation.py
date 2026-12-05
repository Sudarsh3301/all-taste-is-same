"""Render the rotation-lock film (MP4 + GIF frames) from real cluster points in clusters.json."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.transform import Rotation, Slerp

for f in Path("/usr/share/fonts/opentype/inter").glob("Inter-*.otf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams["font.family"] = "Inter"

BG, DISC, RIM, GRID = "#191919", "#20242c", "#3a3f4b", "#4a505c"
TXT, TXT2 = "#efefef", "#9c9c9c"
BLUE, ORANGE, GRAY = "#338ced", "#e76624", "#8a8f98"
W, H, FPS, DUR = 1280, 720, 30, 14.0

d = json.load(open(Path(__file__).with_name("clusters.json")))
taste, before, after, null = (np.array(d[k]) for k in ("taste", "before", "after", "null"))
labels = [x[0] for x in d["labels"]]
# start = the real text constellation (after the key) at an arbitrary orientation; a rotation
# changes orientation only, so every frame shows the same real shape
START = Rotation.from_rotvec(np.deg2rad(140) * np.array([0.3, 0.8, 0.5]) / np.linalg.norm([0.3, 0.8, 0.5]))
slerp = Slerp([0, 1], Rotation.concatenate([START, Rotation.identity()]))

# closed tour over the taste points (nearest neighbour), same order in both spaces
tour, left = [0], set(range(1, 8))
while left:
    nxt = max(left, key=lambda j: taste[tour[-1]] @ taste[j])
    tour.append(nxt)
    left.remove(nxt)
tour.append(0)


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def seg(t, a, b):
    return ease((t - a) / (b - a))


def view(t):
    return Rotation.from_euler("xy", [-22, 25 + 9 * t], degrees=True).as_matrix()


def unitv(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def arc(p, q, n=24):
    w = np.linspace(0, 1, n)[:, None]
    return unitv((1 - w) * p + w * q + 1e-9)


def proj(P, V, c, r):
    Q3 = P @ V.T
    return c[0] + r * Q3[:, 0], c[1] + r * Q3[:, 1], Q3[:, 2]


def sphere(ax, c, r, V, alpha=1.0):
    if alpha <= 0:
        return
    ax.add_patch(plt.Circle(c, r, color=DISC, alpha=alpha, zorder=1))
    ax.add_patch(plt.Circle(c, r, fill=False, ec=RIM, lw=1.2, alpha=alpha, zorder=2))
    th = np.linspace(0, 2 * np.pi, 120)
    for ring in (np.c_[np.cos(th), np.zeros_like(th), np.sin(th)],
                 np.c_[np.cos(th), np.sin(th), np.zeros_like(th)],
                 np.c_[np.zeros_like(th), np.cos(th), np.sin(th)]):
        x, y, z = proj(ring, V, c, r)
        front = z > 0
        ax.plot(np.where(front, x, np.nan), np.where(front, y, np.nan), color=GRID, lw=0.7, alpha=0.55 * alpha, zorder=2)
        ax.plot(np.where(~front, x, np.nan), np.where(~front, y, np.nan), color=GRID, lw=0.6, alpha=0.2 * alpha, ls=(0, (2, 3)), zorder=2)


def constellation(ax, P, V, c, r, color, alpha=1.0, z0=5):
    if alpha <= 0:
        return
    for a, b in zip(tour[:-1], tour[1:]):
        x, y, z = proj(arc(P[a], P[b]), V, c, r)
        for k in range(len(x) - 1):
            dep = 0.25 + 0.75 * (z[k] + 1) / 2
            ax.plot(x[k:k + 2], y[k:k + 2], color=color, lw=2, alpha=alpha * dep, solid_capstyle="round", zorder=z0)
    x, y, z = proj(P, V, c, r)
    dep = 0.3 + 0.7 * (z + 1) / 2
    for i in range(len(x)):
        ax.scatter(x[i], y[i], s=70 + 50 * dep[i], color=color, alpha=alpha * dep[i], ec=BG, lw=2, zorder=z0 + 1 + dep[i])


def text(ax, x, y, s, size, color=TXT, alpha=1.0, weight="regular", ha="center"):
    if alpha > 0:
        ax.text(x, y, s, fontsize=size, color=color, alpha=alpha, fontweight=weight, ha=ha, va="center", zorder=30)


def frame(t, path):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    V = view(t)
    R0, cL, cR, cC = 190, np.array([360.0, 390.0]), np.array([920.0, 390.0]), np.array([640.0, 390.0])
    fade_in, move = seg(t, 0, 0.8), seg(t, 3.0, 6.8)
    labels_on = seg(t, 7.2, 7.8) * (1 - seg(t, 9.8, 10.2))
    shuffle, card = seg(t, 10.2, 11.0), seg(t, 12.3, 12.9)
    scene = fade_in * (1 - seg(t, 11.7, 12.2))

    # where the text constellation is, and how it is turned
    cx = cL + (cC - cL) * move
    ct = cR + (cC - cR) * move
    P = after @ slerp(move).as_matrix().T
    if shuffle > 0:
        P = unitv((1 - shuffle) * after + shuffle * null)

    sphere(ax, ct, R0, V, scene)
    sphere(ax, cx, R0, V, scene * (1 - move))
    constellation(ax, taste, V, ct, R0, ORANGE, scene)
    constellation(ax, P, V, cx, R0, GRAY if shuffle > 0.5 else BLUE, scene * (0.85 if move > 0.9 else 1), z0=8)

    # headers
    hdr = scene * (1 - seg(t, 2.6, 3.2))
    text(ax, cL[0], 660, "What the film's text says", 19, alpha=hdr, weight="semibold")
    text(ax, cL[0], 632, "Qwen3-1.7B, layer 22", 13, TXT2, hdr)
    text(ax, cR[0], 660, "Who loves the film", 19, alpha=hdr, weight="semibold")
    text(ax, cR[0], 632, "Letterboxd co-watching taste space", 13, TXT2, hdr)
    for x0, col in ((cL[0], BLUE), (cR[0], ORANGE)):
        if hdr > 0:
            ax.add_patch(plt.Rectangle((x0 - 30, 610), 60, 4, color=col, alpha=hdr))

    # region labels once locked
    if labels_on > 0:
        x, y, z = proj(taste, V, ct, R0)
        placed = []
        for i in np.argsort(-z):  # front first; skip a label that would collide with a placed one
            dx, dy = x[i] - ct[0], y[i] - ct[1]
            n = max(np.hypot(dx, dy), 1)
            lx, ly = ct[0] + (R0 + 18) * dx / n, ct[1] + (R0 + 14) * dy / n
            if z[i] < -0.3 or any(abs(ly - py) < 22 and (lx > ct[0]) == (px > ct[0]) for px, py in placed):
                continue
            placed.append((lx, ly))
            ax.plot([x[i], lx], [y[i], ly], color=GRID, lw=0.8, alpha=labels_on * scene, zorder=29)
            text(ax, lx + (6 if dx > 0 else -6), ly, labels[i], 12, TXT2, labels_on * scene, ha="left" if dx > 0 else "right")

    # captions
    caps = [(0.8, 2.9, "8 taste regions, 2,000 held-out films. The same 8 regions sit in both spaces."),
            (3.2, 7.0, "1 rotation, learned on other films, turns one space onto the other."),
            (7.2, 10.0, "All 8 regions land nearest their own region: 8 of 8."),
            (10.3, 11.9, "Rotation learned on shuffled pairs: 2 of 8.")]
    for a, b, s in caps:
        al = seg(t, a, a + 0.4) * (1 - seg(t, b - 0.3, b)) * scene
        text(ax, W / 2, 105, s, 18, alpha=al)
    if 7.2 <= t < 12.0:
        legend = scene * seg(t, 7.2, 7.6)
        for k, (col, s) in enumerate(((ORANGE, "taste space"),
                                      (GRAY if shuffle > 0.5 else BLUE, "text space after the rotation"))):
            ax.scatter(1010, 660 - 26 * k, s=60, color=col, alpha=legend, zorder=30)
            text(ax, 1026, 660 - 26 * k, s, 12, TXT2, legend, ha="left")

    # final card
    if card > 0:
        text(ax, W / 2, 400, "One rotation maps what a film says", 34, alpha=card, weight="semibold")
        text(ax, W / 2, 350, "onto who loves it.", 34, alpha=card, weight="semibold")
        text(ax, W / 2, 270, "Held-out films, 1-of-40 retrieval: 0.526   ·   shuffled key 0.041   ·   chance 0.025",
             15, TXT2, card)
        text(ax, W / 2, 60, "3D view of a 64-dimensional rotation. Points: real cluster means, not drawn by hand.",
             11, TXT2, card * 0.8)
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "frames")
    out.mkdir(exist_ok=True)
    only = [float(x) for x in sys.argv[2:]]
    times = only or [i / FPS for i in range(int(DUR * FPS))]
    for i, t in enumerate(times):
        frame(t, out / (f"t{t:05.2f}.png" if only else f"f{i:04d}.png"))
