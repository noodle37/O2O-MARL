#!/usr/bin/env python3
# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Render the Controlled Beacon task so the report can be read without code.

The experiment isolates one factor, the number of jointly acting agents M.  The
picture shows what that factor changes: the per-agent task is identical at every
M (same grid, same action set, same distance to the goal), but the *team* only
scores when every agent stands on its own goal at the same time, and the joint
action space grows as 5^M.

Usage:
  python scripts/plot_grid_sync_task.py --out logs/grid_sync_m/figures/grid_sync_task.png
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.grid_sync import GridSync  # noqa: E402


def draw(ax, m: int, seed: int = 0, title: str = "") -> None:
    env = GridSync(f"m{m}", seed=seed)
    env.reset()
    inner = env._environment
    positions = inner.positions
    goals = inner.goals

    ax.set_xlim(-0.5, inner.grid_size - 0.5)
    ax.set_ylim(-0.5, inner.grid_size - 0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("0.8")
    ax.set_facecolor("white")

    for i in range(m):
        ax.plot(
            [positions[i][0], goals[i][0]],
            [positions[i][1], goals[i][1]],
            color="0.75",
            lw=1.0,
            ls=":",
            zorder=1,
        )
        ax.scatter(
            goals[i][0], goals[i][1], marker="*", s=150, color="tab:green",
            edgecolors="black", linewidths=0.5, zorder=3,
        )
        ax.scatter(
            positions[i][0], positions[i][1], marker="o", s=80, color="tab:blue",
            edgecolors="black", linewidths=0.5, zorder=4,
        )
        ax.text(
            positions[i][0], positions[i][1] + 0.34, f"{i}", fontsize=6,
            ha="center", va="bottom", color="tab:blue",
        )
    ax.set_title(title, fontsize=9)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="logs/grid_sync_m/figures/grid_sync_task.png")
    args = parser.parse_args()

    agents = [1, 2, 4, 8]
    fig, axes = plt.subplots(1, len(agents), figsize=(3.0 * len(agents), 3.5))
    for ax, m in zip(np.atleast_1d(axes), agents):
        title = f"M = {m}\njoint actions = 5^{m} = {5 ** m}"
        if m == 1:
            title += "\n(single-agent O2O RL)"
        draw(ax, m, title=title)
    fig.suptitle(
        "Controlled Beacon: the team scores only when every agent is on its own goal at the same time",
        fontsize=10,
    )
    fig.text(
        0.5, 0.015,
        "blue circle = agent, green star = its goal, dotted line = the path it has to walk "
        "(identical per-agent difficulty at every M)",
        ha="center", fontsize=8, color="0.3",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    out_path = os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=160)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
