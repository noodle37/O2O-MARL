#!/usr/bin/env python3
"""Analyse the DARE O2O MARL runs and write the migration report.

Reads ``<run-root>/<map>/online_<arm>/online.jsonl`` (one row per eval point,
carrying the standard eval metrics plus the ``dare/*`` mechanism metrics) and
``<run-root>/<map>/online_<arm>/eval640_online_final.jsonl`` (the final
640-episode greedy evaluation) and writes:

* ``documentation/experiment_reports/dare_o2o_marl_<tag>.md`` - the report
* ``logs/dare_o2o/<tag>/*.png``                              - the figures

The report separates what the data supports from what it does not:

1. **Performance** - win rate per arm, the full curve and the 640-episode
   final evaluation.
2. **Mechanism** - the exchange statistics themselves (how many samples were
   exchanged, how often the posterior produced candidates, whether the mean gap
   grew as Thm. 3 predicts).  These are measured directly, no assumptions.
3. **Limits** - one seed per map means the arm differences are not separated
   by a seed-level significance test; the report states the numbers and does
   not claim significance.

Usage:
  python scripts/analyze_dare_o2o.py --run-root checkpoints/dare_o2o_<tag>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = ("uniform", "origin", "dare")
ARM_LABEL = {
    "uniform": "uniform (all rows constrained)",
    "origin": "origin (offline-origin rows constrained)",
    "dare": "DARE (posterior + exchange)",
}
ARM_COLOR = {"uniform": "#4C72B0", "origin": "#DD8452", "dare": "#55A868"}

MAP_TITLE = {"2s3z": "2s3z", "5m_vs_6m": "5m_vs_6m"}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def curve(rows: List[Dict[str, Any]], key: str) -> tuple:
    pts = [
        (float(r.get("t_env", 0.0)), float(r[key]))
        for r in rows
        if key in r and r.get("t_env", 0) is not None
    ]
    pts.sort()
    if not pts:
        return [], []
    return [p[0] for p in pts], [p[1] for p in pts]


def auc(xs: List[float], ys: List[float]) -> float:
    """Area under the win-rate curve, normalised by the x range."""
    if len(xs) < 2 or xs[-1] == xs[0]:
        return float("nan")
    total = 0.0
    for i in range(len(xs) - 1):
        total += 0.5 * (ys[i] + ys[i + 1]) * (xs[i + 1] - xs[i])
    return float(total / (xs[-1] - xs[0]))


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def collect(run_root: Path, maps: List[str]) -> Dict[str, Dict[str, Any]]:
    data: Dict[str, Dict[str, Any]] = {}
    for m in maps:
        arms: Dict[str, Any] = {}
        for arm in ARMS:
            d = run_root / m / f"online_{arm}"
            rows = read_jsonl(d / "online.jsonl")
            final = read_jsonl(d / f"eval640_online_final.jsonl")
            arms[arm] = {"rows": rows, "final": final[-1] if final else None, "dir": d}
        data[m] = arms
    return data


def fig_performance(data, out_dir: Path, tag: str) -> None:
    maps = list(data.keys())
    fig, axes = plt.subplots(1, len(maps), figsize=(6.2 * len(maps), 4.4), squeeze=False)
    for ax, m in zip(axes[0], maps):
        for arm in ARMS:
            xs, ys = curve(data[m][arm]["rows"], "evaluation/win_rate")
            if not xs:
                continue
            ax.plot(xs, ys, label=ARM_LABEL[arm], color=ARM_COLOR[arm], lw=1.8)
        final = data[m]["dare"].get("final")
        ax.set_title(f"{MAP_TITLE.get(m, m)} - online fine-tuning win rate")
        ax.set_xlabel("env steps")
        ax.set_ylabel("win rate")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle(f"DARE O2O MARL: online fine-tuning curves ({tag})")
    fig.tight_layout()
    p = out_dir / "performance_curves.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"wrote {p}")


def fig_mechanism(data, out_dir: Path, tag: str) -> None:
    maps = [m for m in data if data[m]["dare"]["rows"]]
    if not maps:
        return
    fig, axes = plt.subplots(2, len(maps), figsize=(6.2 * len(maps), 7.0), squeeze=False)
    for col, m in enumerate(maps):
        rows = data[m]["dare"]["rows"]
        ax = axes[0][col]
        xs, ys = curve(rows, "dare/mu_off")
        ax.plot(xs, ys, label=r"$\mu_{off}$", color="#4C72B0", lw=1.6)
        xs, ys = curve(rows, "dare/mu_on")
        ax.plot(xs, ys, label=r"$\mu_{on}$", color="#C44E52", lw=1.6)
        xs, ys = curve(rows, "dare/tau")
        ax.plot(xs, ys, label=r"$\tau$", color="#55A868", lw=1.4, ls="--")
        ax.set_title(f"{MAP_TITLE.get(m, m)} - class-conditional deviation")
        ax.set_xlabel("env steps")
        ax.set_ylabel("deviation d")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

        ax = axes[1][col]
        xs, ys = curve(rows, "dare/k_exchanged_interval_mean")
        ax.plot(xs, ys, label="samples exchanged (K)", color="#DD8452", lw=1.6)
        ax.set_xlabel("env steps")
        ax.set_ylabel("K per mini-batch")
        ax.set_ylim(bottom=0)
        ax2 = ax.twinx()
        xs2, ys2 = curve(rows, "dare/mean_gap_after_interval_mean")
        xs3, ys3 = curve(rows, "dare/mean_gap_before_interval_mean")
        ax2.plot(xs3, ys3, label="mean gap before", color="#7F7F7F", lw=1.2, ls=":")
        ax2.plot(xs2, ys2, label="mean gap after", color="#8172B3", lw=1.4)
        ax2.set_ylabel("mean gap |mu_off - mu_on|")
        ax.grid(alpha=0.25)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    fig.suptitle(f"DARE exchange mechanism ({tag})")
    fig.tight_layout()
    p = out_dir / "mechanism.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"wrote {p}")


def summarise(data, tag: str) -> List[str]:
    lines: List[str] = []
    lines.append("## Performance\n")
    lines.append("| map | arm | final 640-ep win rate | 95% CI | train-curve AUC | best train win rate |")
    lines.append("|---|---|---|---|---|---|")
    for m, arms in data.items():
        for arm in ARMS:
            xs, ys = curve(arms[arm]["rows"], "evaluation/win_rate")
            best = max(ys) if ys else float("nan")
            a = auc(xs, ys) if xs else float("nan")
            fin = arms[arm].get("final")
            if fin:
                wr = float(fin.get("win_rate", float("nan")))
                eps = int(fin.get("episodes", 0))
                lo, hi = wilson(int(round(wr * eps)), eps)
                wr_s = f"{wr:.4f}"
                ci_s = f"[{lo:.3f}, {hi:.3f}]"
            else:
                wr_s, ci_s = "n/a", "n/a"
            lines.append(
                f"| {MAP_TITLE.get(m, m)} | {arm} | {wr_s} | {ci_s} | "
                f"{a:.4f} | {best:.4f} |"
            )
    lines.append("")
    return lines


def mechanism_table(data, tag: str) -> List[str]:
    lines: List[str] = []
    lines.append("## Mechanism (DARE arm)\n")
    lines.append(
        "| map | mu_off | mu_on | sigma_off | sigma_on | tau | d* | tau_side | "
        "delta_mu | delta_sigma | mean K | exchange rate | gap grew |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m, arms in data.items():
        rows = arms["dare"]["rows"]
        if not rows:
            continue
        last = rows[-1]

        def mean(key: str) -> float:
            vals = [
                float(r[key])
                for r in rows
                if key in r and isinstance(r[key], (int, float))
            ]
            return float(np.mean(vals)) if vals else float("nan")

        grew = mean("dare/mean_gap_grew_interval_mean")
        lines.append(
            f"| {MAP_TITLE.get(m, m)} "
            f"| {last.get('dare/mu_off', float('nan')):.4f} "
            f"| {last.get('dare/mu_on', float('nan')):.4f} "
            f"| {last.get('dare/sigma_off', float('nan')):.4f} "
            f"| {last.get('dare/sigma_on', float('nan')):.4f} "
            f"| {last.get('dare/tau', float('nan')):.4f} "
            f"| {last.get('dare/d_star', float('nan')):.4f} "
            f"| {last.get('dare/tau_side', float('nan')):.4f} "
            f"| {last.get('dare/delta_mu', float('nan')):.0f} "
            f"| {last.get('dare/delta_sigma', float('nan')):.0f} "
            f"| {mean('dare/k_exchanged_interval_mean'):.2f} "
            f"| {mean('dare/exchange_rate_interval_mean'):.4f} "
            f"| {grew:.3f} |"
        )
    lines.append("")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--maps", nargs="*", default=["2s3z", "5m_vs_6m"])
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    run_root = Path(args.run_root)
    tag = args.tag or run_root.name
    out_dir = Path(args.out_dir) if args.out_dir else Path("logs/dare_o2o") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir = ROOT / "documentation" / "experiment_reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    data = collect(run_root, args.maps)
    if not any(arms[arm]["rows"] for arms in data.values() for arm in ARMS):
        print(f"no run data under {run_root}")
        return 1

    fig_performance(data, out_dir, tag)
    fig_mechanism(data, out_dir, tag)

    report = report_dir / f"dare_o2o_marl_{tag}.md"
    lines: List[str] = []
    lines.append(f"# DARE as O2O MARL - {tag}\n")
    lines.append(
        f"Run root: `{run_root}`\n"
    )
    lines.extend(summarise(data, tag))
    lines.extend(mechanism_table(data, tag))
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {report}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
