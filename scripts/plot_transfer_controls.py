#!/usr/bin/env python3
"""Training-curve figure for the two completed control arms (crp, dskt).

Writes logs/transfer_family_5m_vs_6m_20261117_0050/figures/control_arms_curves.png
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("checkpoints/transfer_family_5m_vs_6m_20261117_0050")
OUT = ROOT / "figures"
ARMS = [("crp", "#1f77b4"), ("dskt", "#d62728")]
LABELS = {"crp": "CRP (role profile)", "dskt": "DSKT (action ranking)"}


def load(arm):
    p = ROOT / arm / "seed1" / "online.jsonl"
    return [json.loads(l) for l in p.open() if l.strip()]


def smooth(xs, ys, k=15):
    """Centred moving average."""
    if len(ys) < k:
        return ys
    out = []
    half = k // 2
    for i in range(len(ys)):
        lo, hi = max(0, i - half), min(len(ys), i + half + 1)
        out.append(sum(ys[lo:hi]) / (hi - lo))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    for arm, color in ARMS:
        rows = load(arm)
        t = [r["t_env"] for r in rows]
        ret = [r.get("evaluation/mean_episode_return", float("nan")) for r in rows]
        win = [r.get("evaluation/win_rate", float("nan")) for r in rows]
        q = [r.get("evaluation/mean_q_tot", float("nan")) for r in rows]

        axes[0].plot(t, smooth(t, ret), color=color, lw=1.4, label=LABELS[arm])
        axes[1].plot(t, smooth(t, win), color=color, lw=1.4, label=LABELS[arm])
        axes[2].plot(t, smooth(t, q), color=color, lw=1.4, label=LABELS[arm])

    # teacher-init reference line
    base = load("crp")[0]
    for ax, key in zip(axes, ["evaluation/mean_episode_return", "evaluation/win_rate",
                              "evaluation/mean_q_tot"]):
        ax.axhline(base[key], color="0.5", ls="--", lw=1.0,
                   label="teacher init (t=0)" if ax is axes[0] else None)

    axes[0].set_ylabel("mean episode return")
    axes[1].set_ylabel("win rate")
    axes[2].set_ylabel("mean $Q_{tot}$")
    for ax in axes:
        ax.set_xlabel("env steps")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_title("5m_vs_6m (Medium), online 3M steps, seed 1")

    fig.tight_layout()
    path = OUT / "control_arms_curves.png"
    fig.savefig(path, dpi=130)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
