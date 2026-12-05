#!/usr/bin/env python3
"""Analysis for the SAGE partition-semantics control experiment (plan 5.1-5.5).

Primary endpoint: the evaluation/win_rate series of the three arms, aligned by
evaluation index (the arms drift by 10-200 steps in t_env), paired inside the
pre-registered window [600000, 2000000].

Usage:
    /home/jxy/miniconda3/envs/marlr/bin/python scripts/analyze_partition_control.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]

WINDOW = (600_000, 2_000_000)
SEGMENTS = [
    (0, 500_000),
    (500_000, 1_000_000),
    (1_000_000, 1_500_000),
    (1_500_000, 2_000_000),
]
SMOOTH = 11
THRESHOLDS = (0.3, 0.4, 0.5)

DEFAULT_ARMS = {
    "A": "checkpoints/sage_partA_5m_vs_6m/seed1/online.jsonl",
    "B": "checkpoints/sage_partB_5m_vs_6m/seed1/online.jsonl",
    "C": "checkpoints/sage_partC_5m_vs_6m/seed1/online.jsonl",
}
FALLBACK_A = "checkpoints/sage_val_uniform_5m_vs_6m/seed1/online.jsonl"


def load_rows(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def eval_series(rows: list[dict]) -> list[dict]:
    series = [
        row
        for row in rows
        if "evaluation/win_rate" in row and not str(row.get("phase", "")).endswith("_final")
    ]
    series.sort(key=lambda row: float(row["t_env"]))
    return series


def window_slice(series: list[dict], lo: int, hi: int) -> list[dict]:
    return [row for row in series if lo <= float(row["t_env"]) <= hi]


def paired(series_x: list[dict], series_y: list[dict]) -> dict:
    n = min(len(series_x), len(series_y))
    x = np.array([float(r["evaluation/win_rate"]) for r in series_x[:n]])
    y = np.array([float(r["evaluation/win_rate"]) for r in series_y[:n]])
    tx = np.array([float(r["t_env"]) for r in series_x[:n]])
    ty = np.array([float(r["t_env"]) for r in series_y[:n]])
    return {
        "n": int(n),
        "x": x,
        "y": y,
        "t_x": tx,
        "t_y": ty,
        "d": x - y,
        "t_env_gap": float(np.max(np.abs(tx - ty))),
    }


def paired_t(d: np.ndarray) -> dict:
    n = int(d.size)
    if n < 2:
        return {"n": n}
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    t = mean / se if se > 0 else float("nan")
    p = float(2.0 * stats.t.sf(abs(t), n - 1)) if se > 0 else float("nan")
    crit = float(stats.t.ppf(0.975, n - 1))
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "t": float(t),
        "p": p,
        "ci95_lo": mean - crit * se,
        "ci95_hi": mean + crit * se,
    }


def acf(d: np.ndarray, lags=(1, 2, 3, 5, 10)) -> dict:
    out = {}
    d = d - d.mean()
    denom = float((d * d).sum())
    for lag in lags:
        out[f"lag{lag}"] = float((d[:-lag] * d[lag:]).sum() / denom) if denom > 0 else float("nan")
    total = 1.0
    for lag in range(1, min(len(d), 100)):
        value = float((d[:-lag] * d[lag:]).sum() / denom) if denom > 0 else 0.0
        if value <= 0:
            break
        total += 2.0 * value
    out["tau_integrated"] = float(total)
    return out


def smooth(values: np.ndarray, window: int = SMOOTH) -> np.ndarray:
    if len(values) < window:
        return values.copy()
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def slope_per_step(t_env: np.ndarray, values: np.ndarray, window: int = SMOOTH) -> float:
    if len(values) < window:
        return float("nan")
    smoothed = smooth(values, window)
    times = t_env[window - 1 :]
    if len(smoothed) < 3:
        return float("nan")
    res = stats.linregress(times, smoothed)
    return float(res.slope)


def crossing_time(series: list[dict], threshold: float) -> float:
    values = np.array([float(r["evaluation/win_rate"]) for r in series])
    times = np.array([float(r["t_env"]) for r in series])
    smoothed = smooth(values)
    if len(smoothed) == 0:
        return float("nan")
    offsets = np.arange(SMOOTH - 1)
    for index, value in enumerate(smoothed):
        if value >= threshold:
            return float(times[offsets[index]])
    return float("nan")


def segment_table(series: list[dict], key: str) -> dict:
    out = {}
    for lo, hi in SEGMENTS:
        rows = [row for row in series if lo <= float(row["t_env"]) < hi]
        values = [float(row[key]) for row in rows if key in row]
        out[f"{lo}-{hi}"] = {
            "n": len(values),
            "mean": float(np.mean(values)) if values else float("nan"),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
        }
    return out


def z_distribution(rows: list[dict], prefix: str, n_skills: int = 16) -> dict:
    per_z = {}
    for z in range(n_skills):
        values = [
            float(row[f"{prefix}{z}"])
            for row in rows
            if f"{prefix}{z}" in row
        ]
        if not values:
            continue
        per_z[f"z{z}"] = {
            "n": len(values),
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }
    return per_z


def effective_skills_per_batch(rows: list[dict]) -> dict:
    values = []
    for row in rows:
        mass = [
            float(row[f"sage/replay_mass_z{z}"])
            for z in range(16)
            if f"sage/replay_mass_z{z}" in row
        ]
        if not mass:
            continue
        total = sum(mass)
        if total <= 0:
            continue
        p = np.array(mass) / total
        values.append(1.0 / float((p ** 2).sum()))
    if not values:
        return {}
    return {
        "n_batches": len(values),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
    }


def bootstrap_lead_time(
    pair: dict, n_boot: int = 2000, seed: int = 20261205
) -> dict:
    d = pair["d"]
    n = d.size
    if n < 10:
        return {}
    rng = np.random.default_rng(seed)
    mean_diff = float(pair["d"].mean())
    leader = pair["x"] if pair["x"].mean() >= pair["y"].mean() else pair["y"]
    times = pair["t_x"]
    slope = slope_per_step(times, leader)
    if not np.isfinite(slope) or slope == 0:
        return {}
    lead = mean_diff / slope
    samples = []
    for _ in range(n_boot):
        index = rng.integers(0, n, size=n)
        sub = pair["d"][index]
        if sub.size < 2:
            continue
        sub_mean = float(sub.mean())
        sub_slope = slope_per_step(times, leader[index])
        if not np.isfinite(sub_slope) or sub_slope == 0:
            continue
        samples.append(sub_mean / sub_slope)
    if not samples:
        return {}
    return {
        "delta_w": mean_diff,
        "slope_per_step": float(slope),
        "lead_steps": float(lead),
        "lead_steps_se": float(np.std(samples, ddof=1)),
        "bootstrap_n": len(samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm-a", default=None)
    parser.add_argument("--arm-b", default=DEFAULT_ARMS["B"])
    parser.add_argument("--arm-c", default=DEFAULT_ARMS["C"])
    parser.add_argument("--out", default="checkpoints/sage_partB_5m_vs_6m/partition_control_analysis.json")
    args = parser.parse_args()

    arm_a_path = args.arm_a or DEFAULT_ARMS["A"]
    if not (ROOT / arm_a_path).is_file():
        arm_a_path = FALLBACK_A
    paths = {"A": arm_a_path, "B": args.arm_b, "C": args.arm_c}
    print("=== inputs ===")
    for name, path in paths.items():
        print(f"arm {name}: {path}")

    series = {}
    rows_by_arm = {}
    for name, path in paths.items():
        rows = load_rows(ROOT / path)
        rows_by_arm[name] = rows
        series[name] = eval_series(rows)
        print(
            f"arm {name}: {len(series[name])} eval points, "
            f"t_env {series[name][0]['t_env']:.0f}..{series[name][-1]['t_env']:.0f}"
        )

    window = {name: window_slice(series[name], *WINDOW) for name in ("A", "B", "C")}
    for name in ("A", "B", "C"):
        print(
            f"arm {name}: {len(window[name])} points inside window "
            f"[{WINDOW[0]}, {WINDOW[1]}]"
        )

    comparisons = {}
    for label, (left, right) in {
        "A-C": ("A", "C"),
        "A-B": ("A", "B"),
        "B-C": ("B", "C"),
    }.items():
        pair = paired(window[left], window[right])
        test = paired_t(pair["d"])
        test["max_t_env_gap"] = pair["t_env_gap"]
        test["autocorrelation"] = acf(pair["d"])
        test["mean_left"] = float(pair["x"].mean())
        test["mean_right"] = float(pair["y"].mean())
        comparisons[label] = test
        print(
            f"{label}: mean={test['mean']:+.4f} +/- {test['se']:.4f} "
            f"t={test['t']:+.2f} p={test['p']:.4f} n={test['n']} "
            f"CI95=[{test['ci95_lo']:+.4f}, {test['ci95_hi']:+.4f}] "
            f"max_t_gap={test['max_t_env_gap']:.0f}"
        )
        print(
            f"     ACF {test['autocorrelation']} "
            f"mean_left={test['mean_left']:.4f} mean_right={test['mean_right']:.4f}"
        )

    segments = {}
    for label, (left, right) in {
        "A-C": ("A", "C"),
        "A-B": ("A", "B"),
        "B-C": ("B", "C"),
    }.items():
        entry = {}
        for lo, hi in SEGMENTS:
            lx = window_slice(series[left], lo, hi)
            ly = window_slice(series[right], lo, hi)
            pair = paired(lx, ly)
            test = paired_t(pair["d"])
            entry[f"{lo}-{hi}"] = {
                "n": test["n"],
                "mean": test.get("mean", float("nan")),
                "se": test.get("se", float("nan")),
                "t": test.get("t", float("nan")),
            }
            print(
                f"  {label} [{lo}-{hi}]: mean={test.get('mean', float('nan')):+.4f} "
                f"t={test.get('t', float('nan')):+.2f} n={test['n']}"
            )
        segments[label] = entry

    leads = {}
    for label, (left, right) in {
        "A-C": ("A", "C"),
        "A-B": ("A", "B"),
        "B-C": ("B", "C"),
    }.items():
        pair = paired(window[left], window[right])
        leads[label] = bootstrap_lead_time(pair)
        if leads[label]:
            print(
                f"lead {label}: {leads[label]['lead_steps'] / 1000:+.1f}k +/- "
                f"{leads[label]['lead_steps_se'] / 1000:.1f}k steps "
                f"(slope={leads[label]['slope_per_step']:.3e}/step)"
            )

    thresholds = {}
    for name in ("A", "B", "C"):
        entry = {}
        for threshold in THRESHOLDS:
            value = crossing_time(series[name], threshold)
            entry[f"{threshold}"] = value
        thresholds[name] = entry
        print(
            f"arm {name} crossing: "
            + ", ".join(
                f"{k}={v / 1000:.1f}k" if np.isfinite(v) else f"{k}=never"
                for k, v in entry.items()
            )
        )

    per_arm = {}
    for name in ("A", "B", "C"):
        rows = rows_by_arm[name]
        window_rows = [
            row
            for row in rows
            if WINDOW[0] <= float(row.get("t_env", -1)) <= WINDOW[1]
        ]
        entry = {
            "replay_mass_z_window": z_distribution(window_rows, "sage/replay_mass_z"),
            "protection_kl_z_window": z_distribution(window_rows, "sage/protection_kl_z"),
            "effective_skills_per_batch_window": effective_skills_per_batch(window_rows),
            "effective_skills_per_batch_run": effective_skills_per_batch(rows),
            "segments": {
                key: segment_table(series[name], key)
                for key in (
                    "sage/protection_weight",
                    "sage/offline_fraction",
                    "sage/protection_kl",
                    "evaluation/q_bias",
                    "evaluation/joint_action_match_rate",
                    "evaluation/greedy_action_disagree_rate",
                    "sage/replay_offline_fraction",
                    "sage/lambda_base",
                )
            },
        }
        per_arm[name] = entry
        eff = entry["effective_skills_per_batch_window"]
        if eff:
            print(f"arm {name} effective skills per batch (window): {eff['mean']:.3f}")

    power = {}
    for label, test in comparisons.items():
        sd = test["sd"]
        spacing = 10_100.0
        for target in (0.04, 0.03, 0.02, 0.01):
            need = (2.8 * sd / target) ** 2 if target > 0 else float("inf")
            power[f"{label}_delta_{target:.2f}"] = {
                "points_needed": float(need),
                "steps_needed": float(need * spacing),
                "achievable_in_window": bool(need <= test["n"]),
            }
    print("\n=== 5.4 power ===")
    for label in comparisons:
        entry = power[f"{label}_delta_0.03"]
        print(
            f"{label}: delta=0.03 needs {entry['points_needed']:.0f} points "
            f"({entry['steps_needed'] / 1e6:.2f}M steps), window has {comparisons[label]['n']} points"
        )

    payload = {
        "window": list(WINDOW),
        "inputs": paths,
        "eval_points": {name: len(series[name]) for name in ("A", "B", "C")},
        "window_points": {name: len(window[name]) for name in ("A", "B", "C")},
        "comparisons": comparisons,
        "segments": segments,
        "leads": leads,
        "thresholds": thresholds,
        "per_arm": per_arm,
        "power": power,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=float)
    print(f"\n[saved] {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
