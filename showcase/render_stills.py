"""3 still frames for the 3D film concepts, from real points in showcase_3d.npz."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.spatial.transform import Rotation

for f in Path("/usr/share/fonts/opentype/inter").glob("Inter-*.otf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams["font.family"] = "Inter"
BG, TXT, TXT2 = "#0f1115", "#efefef", "#9c9c9c"
# dark categorical slots 1-8 in fixed order; regions also carry direct name labels
PAL = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
REGION = ["Recent prestige", "Blockbuster sci-fi", "Modern horror", "Cult comedy",
          "Recent hits", "80s slashers", "Classics", "Indie"]
EXAMPLE = ["Spencer", "Star Trek", "The Babadook", "Mars Attacks!", "Knives Out", "Halloween II",
           "Rear Window", "Carol"]
d = np.load(Path(__file__).with_name("showcase_3d.npz"), allow_pickle=True)
HERE = Path(__file__).parent


def project(X, V, c, s):
    Y = X @ V.T
    return c[0] + s * Y[:, 0], c[1] + s * Y[:, 1], Y[:, 2]


def cloud(ax, X, colors, V, c, s, size=7, alpha=0.75):
    x, y, z = project(X, V, c, s)
    o = np.argsort(z)
    dep = (z[o] - z.min()) / (np.ptp(z) + 1e-9)
    cols = np.array(colors)[o] if isinstance(colors, (list, np.ndarray)) and len(colors) == len(X) else colors
    ax.scatter(x[o], y[o], s=size * 5, c=cols, alpha=alpha * 0.07, lw=0)  # glow
    ax.scatter(x[o], y[o], s=size * (0.5 + dep), c=cols, alpha=alpha * (0.35 + 0.65 * dep), lw=0)


def region_labels(ax, X, clusters, V, c, s, alpha=1.0):
    for k in range(8):
        m = X[clusters == k].mean(0)
        x, y, _ = project(m[None], V, c, s)
        ax.text(x[0], y[0], f"{REGION[k]}\n", fontsize=10.5, color=TXT, ha="center", va="bottom",
                fontweight="semibold", alpha=alpha)
        ax.text(x[0], y[0] - 4, EXAMPLE[k], fontsize=9, color=TXT2, ha="center", va="top", style="italic", alpha=alpha)


def canvas():
    fig = plt.figure(figsize=(12.8, 7.2), dpi=150, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1280)
    ax.set_ylim(0, 720)
    ax.axis("off")
    return fig, ax


def still_maps(after, path):
    fig, ax = canvas()
    T, X, N, cl = d["m1_taste"], d["m1_text"], d["m1_null"], d["m1_cluster"]
    T, X = T - T.mean(0), X - X.mean(0)
    T = T / np.percentile(np.linalg.norm(T, axis=1), 90)  # each map scaled to fit; scale does not
    X = X / np.percentile(np.linalg.norm(X, axis=1), 90)  # change cosine similarity
    V = Rotation.from_euler("xy", [-18, 30], degrees=True).as_matrix()
    start = Rotation.from_rotvec(np.deg2rad(140) * np.array([0.3, 0.8, 0.5]) / np.linalg.norm([0.3, 0.8, 0.5])).as_matrix()
    Xv = X if after else X @ start.T
    cols = [PAL[k] for k in cl]
    cL, cR, s = (330, 335), (950, 335), 215
    cloud(ax, Xv, cols, V, cL, s)
    cloud(ax, T, cols, V, cR, s)
    if after:
        region_labels(ax, Xv, cl, V, cL, s)
        region_labels(ax, T, cl, V, cR, s)
    ax.text(cL[0], 655, "What the films are about", fontsize=18, color=TXT, ha="center", fontweight="semibold")
    ax.text(cL[0], 628, "Qwen3-1.7B, layer 22", fontsize=12, color=TXT2, ha="center")
    ax.text(cR[0], 655, "Who watches them", fontsize=18, color=TXT, ha="center", fontweight="semibold")
    ax.text(cR[0], 628, "Letterboxd taste space", fontsize=12, color=TXT2, ha="center")
    cap = ("After 1 rotation, the taste regions sit in the same arrangement on both maps." if after else
           "2,000 films the key never saw. Colour = the film's taste region. The left map faces another way.")
    ax.text(640, 48, cap, fontsize=15, color=TXT, ha="center")
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


SECTOR = ["Bittersweet & offbeat", "Crime & dark drama", "History & true stories", "Action & spectacle"]
SECTOR_FILMS = ["Spirited Away · Juno · La La Land", "Pulp Fiction · Taxi Driver · Gone Girl",
                "Oppenheimer · Chernobyl · The Imitation Game", "Mad Max · Sicario · Akira"]


def still_travel(path):
    """Radius = the model's rank for the book (centre = most like your films); sector = nearest taste cluster."""
    fig, ax = canvas()
    keep = d["m2_keep"] & ~d["m2_adapt"]
    idx = np.flatnonzero(keep)
    sc, sec, owned, title = d["m2_score"][idx], d["m2_sector"][idx], d["m2_owned"][idx], d["m2_title"][idx]
    # rank of each book among books of the same popularity decile (0 = best), as in personal_library_eval.py
    lp = np.log1p(d["m2_pop"][idx])
    dec = np.argsort(np.argsort(lp)) * 10 // len(lp)
    pm = np.zeros(len(idx))
    for b in range(10):
        m = dec == b
        pm[m] = (np.argsort(np.argsort(-sc[m])) + 0.5) / m.sum()
    r = np.sqrt(pm)  # equal-area rings: background density stays even
    share = np.bincount(sec, minlength=4) / len(idx)
    a0 = np.r_[0, np.cumsum(share)][:-1] * 2 * np.pi + np.pi / 2
    rng = np.random.default_rng(0)
    ang = a0[sec] + rng.uniform(0.02, 0.98, len(idx)) * share[sec] * 2 * np.pi
    cx, cy, R, tilt = 540, 345, 300, 0.62
    x, y = cx + R * r * np.cos(ang), cy + R * tilt * r * np.sin(ang)
    o = np.argsort(-np.sin(ang))
    ax.scatter(x[o], y[o], s=2.2, c="#6b707a", alpha=0.45, lw=0)
    for k in range(4):  # sector borders and names
        for a in (a0[k],):
            ax.plot([cx, cx + R * np.cos(a)], [cy, cy + R * tilt * np.sin(a)], color="#2c3038", lw=1)
        am = a0[k] + share[k] * np.pi
        lx, ly = cx + (R + 25) * np.cos(am), cy + (R * tilt + 40) * np.sin(am)
        ha = "left" if np.cos(am) > 0.2 else "right" if np.cos(am) < -0.2 else "center"
        ax.text(lx, ly + 9, SECTOR[k], fontsize=12.5, color="#f4b38f", ha=ha, fontweight="semibold")
        ax.text(lx, ly - 11, SECTOR_FILMS[k], fontsize=9.5, color=TXT2, ha=ha, style="italic")
    for rad, a in ((0.32, 0.10), (0.2, 0.12), (0.1, 0.16)):  # warm core
        ax.add_patch(matplotlib.patches.Ellipse((cx, cy), 2 * R * rad, 2 * R * tilt * rad, color="#e76624", alpha=a, lw=0))
    ax.add_patch(matplotlib.patches.Ellipse((cx, cy), R, R * tilt, fill=False, ec="#f4b38f", lw=1.2, ls=(0, (4, 4)), zorder=6))
    ax.text(cx + R * 0.5 * 0.72, cy - R * tilt * 0.5 * 0.72 - 6, "the AI's top quarter", fontsize=10, color="#f4b38f", zorder=7)
    ax.text(cx, cy, "me", fontsize=12, color=TXT, ha="center", va="center", fontweight="semibold")
    ow, best = np.flatnonzero(owned), {}
    pop = d["m2_pop"][idx]
    for i in ow:  # 1 point per owned title: its most-read edition (as personal_library_eval.py)
        k = title[i].lower().split(":")[0].split("(")[0].strip()
        if k not in best or pop[i] > pop[best[k]]:
            best[k] = i
    ow = np.array(sorted(best.values()))
    ax.scatter(x[ow], y[ow], s=26, c="#efefef", alpha=0.95, lw=0.8, ec="#0f1115", zorder=5)
    seen, picks = set(), []
    for i in ow[np.argsort(pm[ow])]:
        k = title[i].split(":")[0].split("(")[0].strip()
        if k not in seen:
            seen.add(k)
            picks.append((k, i))
    for n, (k, i) in enumerate(picks[:5]):
        ty = 560 - 30 * n
        ax.plot([x[i], 1005], [y[i], ty], color="#4a505c", lw=0.7, zorder=4)
        ax.text(1012, ty, k if len(k) <= 22 else k[:21] + "…", fontsize=11, color=TXT, va="center")
        ax.text(1250, ty, f"top {max(pm[i] * 100, 1):.0f}%", fontsize=11, color=TXT2, va="center", ha="right")
    inner = (pm[ow] < 0.25).mean()
    ax.text(40, 672, "My film taste, in a galaxy of 29,716 books", fontsize=21, color=TXT, fontweight="semibold")
    ax.text(40, 640, "Closer to the centre = the AI thinks I would like the book more. White = books I own. "
            "Each wedge = 1 of my 4 film tastes.", fontsize=12.5, color=TXT2)
    ax.text(40, 616, "Each book is compared only with books that are equally popular, so bestsellers get no head start.",
            fontsize=12.5, color=TXT2)
    ax.text(1012, 600, "My 5 best-ranked books", fontsize=11.5, color=TXT2)
    ax.text(40, 48, f"If the AI were guessing, a quarter of my books would sit inside the dashed ring. {inner:.0%} do. "
            "It saw only my films.", fontsize=13.5, color=TXT)
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return inner


if __name__ == "__main__":
    still_maps(False, HERE / "still_1_two_maps.png")
    still_maps(True, HERE / "still_2_rotated.png")
    print("inner quarter share", still_travel(HERE / "still_3_your_taste.png"))
