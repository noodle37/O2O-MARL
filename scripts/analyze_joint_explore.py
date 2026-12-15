#!/usr/bin/env python3
"""Learning curves and exploration statistics of the joint-action exploration.

Reads the online logs of the arms launched by
scripts/launch_sage_joint_explore.sh and of the independent eps/N control of
the 2026-12-12 experiment 3, and reports for every arm:

* the budget-normalised area of the greedy win rate curve (the trapezoid over
  the env steps divided by the span of the curve), paired by evaluation index;
* the mean win rate over the first and over the last 500,000 env steps;
* the share of the evaluation points that reach the win rate of the frozen
  offline teacher;
* the exploration statistics the joint arms record: the share of the steps that
  trigger the exploration, the share of the steps on which the team leaves its
  greedy joint action, the mean number of agents that change their action and
  the mean size of the candidate set.

Usage:
  python scripts/analyze_joint_explore.py
  python scripts/analyze_joint_explore.py --root checkpoints --out logs/sage_joint_explore
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np

WIN = "evaluation/win_rate"

# arm | directory under the checkpoint root | map
ARMS: List[Tuple[str, str, str]] = [
    ("joint_3s_vs_5z", "joint_3s_vs_5z", "3s_vs_5z"),
    ("uniform_3s_vs_5z", "exp3_base_3s_vs_5z", "3s_vs_5z"),
    ("joint_5m_vs_6m", "joint_5m_vs_6m", "5m_vs_6m"),
    ("uniform_5m_vs_6m", "uniform_5m_vs_6m", "5m_vs_6m"),
]

EXPLORE_KEYS = [
    "explore/joint_triggered",
    "explore/joint_deviated",
    "explore/joint_n_changed",
    "explore/joint_candidates",
    "explore/joint_entropy",
    "explore/joint_uncertainty",
    "explore/joint_qtot_spread",
    "explore/joint_fallback",
]


def load_rows(path: str) -> List[dict]:
    rows: List[dict] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def curve_points(rows: List[dict], metric: str) -> Tuple[np.ndarray, np.ndarray]:
    times: List[float] = []
    values: List[float] = []
    for row in rows:
        if metric not in row:
            continue
        times.append(float(row.get("t_env", 0.0)))
        values.append(float(row[metric]))
    order = np.argsort(np.asarray(times), kind="stable")
    t = np.asarray(times, dtype=np.float64)[order]
    v = np.asarray(values, dtype=np.float64)[order]
    if t.size == 0:
        return t, v
    keep = np.concatenate([[True], np.diff(t) > 0])
    return t[keep], v[keep]


def normalised_area(t: np.ndarray, v: np.ndarray) -> float:
    if t.size < 2:
        return float("nan")
    span = float(t[-1] - t[0])
    if span <= 0.0:
        return float("nan")
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapz(v, t) / span)


def mean_in_window(t: np.ndarray, v: np.ndarray, lo: float, hi: float) -> float:
    mask = (t >= lo) & (t <= hi)
    if not bool(mask.any()):
        return float("nan")
    return float(v[mask].mean())


def arm_seed_files(root: str) -> Dict[str, Dict[int, str]]:
    out: Dict[str, Dict[int, str]] = {}
    for arm, directory, _ in ARMS:
        base = os.path.join(root, directory)
        if not os.path.isdir(base):
            continue
        seeds: Dict[int, str] = {}
        for name in sorted(os.listdir(base)):
            if not name.startswith("seed"):
                continue
            path = os.path.join(base, name, "online.jsonl")
            if os.path.isfile(path):
                seeds[int(name.replace("seed", ""))] = path
        if seeds:
            out[arm] = seeds
    return out


def explore_means(rows: List[dict]) -> Dict[str, float]:
    sums: Dict[str, float] = {}
    count = 0
    for row in rows:
        if not any(key in row for key in EXPLORE_KEYS):
            continue
        count += 1
        for key in EXPLORE_KEYS:
            if key in row:
                sums[key] = sums.get(key, 0.0) + float(row[key])
    if count == 0:
        return {}
    return {key: value / count for key, value in sums.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="checkpoints")
    parser.add_argument("--out", default="logs/sage_joint_explore")
    parser.add_argument("--metric", default=WIN)
    args = parser.parse_args()

    files = arm_seed_files(args.root)
    if not files:
        raise SystemExit("no curves found under " + args.root)

    curves: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = {}
    raw: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = {}
    explore: Dict[str, Dict[int, Dict[str, float]]] = {}
    counts: List[int] = []
    for arm, seed_map in files.items():
        curves[arm] = {}
        raw[arm] = {}
        explore[arm] = {}
        for seed, path in seed_map.items():
            rows = load_rows(path)
            t, v = curve_points(rows, args.metric)
            if t.size >= 2:
                curves[arm][seed] = (t, v)
                counts.append(int(t.size))
            raw[arm][seed] = (t, v)
            explore[arm][seed] = explore_means(rows)
    common = min(counts) if counts else 0

    per_arm: Dict[str, Dict[int, Dict[str, float]]] = {}
    for arm, seed_map in curves.items():
        per_arm[arm] = {}
        for seed, (t, v) in seed_map.items():
            tc, vc = t[:common], v[:common]
            full_t, full_v = raw[arm][seed]
            entry = {
                "area": normalised_area(tc, vc),
                "first_500k": mean_in_window(full_t, full_v, 0.0, 500000.0),
                "last_500k": mean_in_window(full_t, full_v, 500000.0, 1000000.0),
                "start": float(full_v[0]) if full_v.size else float("nan"),
                "best": float(full_v.max()) if full_v.size else float("nan"),
                "last": float(full_v[-1]) if full_v.size else float("nan"),
                "points": int(full_t.size),
                "t_end": float(full_t[-1]) if full_t.size else float("nan"),
                "reach_teacher": float((full_v >= full_v[0]).mean())
                if full_v.size
                else float("nan"),
            }
            per_arm[arm][seed] = entry

    report: Dict[str, object] = {
        "common_points": common,
        "per_arm": per_arm,
        "explore": explore,
        "paired": {},
    }

    lines: List[str] = []
    lines.append("evaluation points paired across arms: %d" % common)
    lines.append("")
    lines.append(
        "%-20s%5s%9s%11s%10s%8s%8s%8s%8s%5s"
        % ("arm", "seed", "area", "first500k", "last500k", "start", "best", "last", "reach", "pts")
    )
    for arm in sorted(per_arm):
        for seed in sorted(per_arm[arm]):
            e = per_arm[arm][seed]
            lines.append(
                "%-20s%5d%9.4f%11.4f%10.4f%8.4f%8.4f%8.4f%8.3f%5d"
                % (
                    arm,
                    seed,
                    e["area"],
                    e["first_500k"],
                    e["last_500k"],
                    e["start"],
                    e["best"],
                    e["last"],
                    e["reach_teacher"],
                    e["points"],
                )
            )

    lines.append("")
    lines.append("paired differences (same map, same seed)")
    arm_map = dict((name, map_name) for name, _, map_name in ARMS)
    for map_name in ("3s_vs_5z", "5m_vs_6m"):
        arms = [a for a in sorted(per_arm) if arm_map.get(a) == map_name]
        joint = next((a for a in arms if a.startswith("joint")), None)
        base = next((a for a in arms if a.startswith("uniform")), None)
        if joint is None or base is None:
            continue
        seeds = sorted(set(per_arm[joint]) & set(per_arm[base]))
        if not seeds:
            continue
        diffs = [per_arm[joint][s]["area"] - per_arm[base][s]["area"] for s in seeds]
        report["paired"][map_name] = {
            "joint": joint,
            "base": base,
            "seeds": seeds,
            "area_diff": diffs,
            "area_diff_mean": float(np.mean(diffs)),
        }
        detail = ", ".join("seed%d: %+.4f" % (s, d) for s, d in zip(seeds, diffs))
        lines.append(
            "%-12s%s - %s: %s | mean %+.4f"
            % (map_name, joint, base, detail, float(np.mean(diffs)))
        )

    lines.append("")
    lines.append("exploration statistics (mean over the recorded windows)")
    lines.append(
        "%-20s%5s" % ("arm", "seed")
        + "".join("%13s" % k.replace("explore/joint_", "") for k in EXPLORE_KEYS)
    )
    for arm in sorted(explore):
        for seed in sorted(explore[arm]):
            stats = explore[arm][seed]
            if not stats:
                continue
            row = "%-20s%5d" % (arm, seed)
            for key in EXPLORE_KEYS:
                row += "%13.4f" % stats.get(key, float("nan"))
            lines.append(row)

    text = "\n".join(lines) + "\n"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "joint_explore_summary.txt"), "w", encoding="utf-8") as handle:
        handle.write(text)
    with open(os.path.join(args.out, "joint_explore_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=float)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
