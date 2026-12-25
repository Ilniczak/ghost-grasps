"""Look at one episode: what the sensor recorded against what the camera saw.

    python -m ghostgrasps.check mid-train/bottle_water 97
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import hub, reader
from .repair import smooth

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def draw(task, ep, hand, recorded, i, pictures, seen, path):
    fig = plt.figure(figsize=(11, 4.6), facecolor="white")
    grid = fig.add_gridspec(2, 6, height_ratios=[1, 1.25], hspace=0.28, wspace=0.04, left=0.06, right=0.88, top=0.88, bottom=0.12)
    pick = np.linspace(0.06, 0.94, 6)
    for c, q in enumerate(pick):
        k = int(q * (len(i) - 1))
        ax = fig.add_subplot(grid[0, c])
        ax.imshow(pictures[k])
        ax.set_title(f"{i[k] / hub.FPS:.1f} s", fontsize=9, color=MUTED, pad=3)
        ax.axis("off")
    ax = fig.add_subplot(grid[1, :])
    t = np.arange(len(recorded)) / hub.FPS
    for y, colour, name in ((recorded, ORANGE, "sensor"), (seen, BLUE, "camera")):
        ax.plot(t, y, color=colour, lw=2, solid_capstyle="round")
        ax.annotate(name, (t[-1], y[-1]), (6, 0), textcoords="offset points", va="center", color=INK, fontsize=10)
    ax.set(ylim=(-0.03, 1.06), xlim=(0, t[-1]), xlabel="seconds", ylabel="jaw opening", yticks=[0, 0.5, 1])
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[:].set_visible(False)
    fig.suptitle(f"{task}, episode {ep}, {hand} hand", x=0.06, ha="left", color=INK, fontsize=12)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task")
    p.add_argument("episode", type=int)
    p.add_argument("--hand", choices=hub.HANDS, default="right")
    p.add_argument("--out", default="check.png")
    a = p.parse_args()
    recorded = hub.table(a.task)[a.episode][:, hub.JAW[a.hand]]
    _, i, pictures = next(hub.clips(a.task, a.hand, [a.episode]))
    seen = smooth(i, reader.read(reader.load(), pictures), len(recorded))
    dead, moved = len(np.unique(recorded)) == 1, reader.moved(seen)
    verdict = {(True, True): "GHOST GRASP: the hand moves and the sensor does not", (True, False): "dead sensor on an idle hand",
               (False, True): f"sensor and camera differ by {np.abs(recorded - seen).mean():.3f} on average", (False, False): "idle hand, live sensor"}
    print(verdict[(dead, moved)])
    draw(a.task, a.episode, a.hand, recorded, i, pictures, seen, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
