#!/usr/bin/env python3
"""Analysis for the SAGE partition-semantics control experiment.

Two conditions are compared:
  teammate  : the existing SAGE partition (labels from held-out teammate
              action prediction).
  obskmeans : k-means over the joint local observations, with a calibrated
              noise level on the clustering features.

Primary endpoint: the evaluation/win_rate series of the two conditions,
aligned by evaluation index (the runs drift by 10-200 steps in t_env),
paired inside the pre-registered window [600000, 2000000].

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

DEFAULT_PATHS = {
    "teammate": "checkpoints/sage_partition_teammate_5m_vs_6m/seed1/online.jsonl",
    "obskmeans": "checkpoints/sage_partition_obskmeans_5m_vs_6m/seed1/online.jsonl",
}
TEAMMATE_FALLBACK = "checkpoints/sage_val_uniform_5m_vs_6m/seed1/online.jsonl"
POINT_SPACING = 10_100.0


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
    gap = float(np.max(np.abs(tx - ty))) if n else float("nan")
    return {
        "n": int(n),
        "x": x,
        "y": y,
        "t_x": tx,
        "t_y": ty,
        "d": x - y,
        "t_env_gap": gap,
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
        out[f"lag{lag}"] = (
            float((d[:-lag] * d[lag:]).sum() / denom) if denom > 0 else float("nan")
        )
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
    return float(stats.linregress(times, smoothed).slope)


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
        values = [float(row[f"{prefix}{z}"]) for row in rows if f"{prefix}{z}" in row]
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


def bootstrap_lead_time(pair: dict, n_boot: int = 2000, seed: int = 20261205) -> dict:
    d = pair["d"]
    n = d.size
    if n < 10:
        return {}
    rng = np.random.default_rng(seed)
    mean_diff = float(d.mean())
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
        sub_slope = slope_per_step(times, leader[index])
        if not np.isfinite(sub_slope) or sub_slope == 0:
            continue
        samples.append(float(sub.mean()) / sub_slope)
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
    parser.add_argument("--teammate", default=None)
    parser.add_argument("--obskmeans", default=DEFAULT_PATHS["obskmeans"])
    parser.add_argument(
        "--out",
        default="checkpoints/sage_partition_obskmeans_5m_vs_6m/partition_control_analysis.json",
    )
    args = parser.parse_args()

    teammate_path = args.teammate or DEFAULT_PATHS["teammate"]
    if not (ROOT / teammate_path).is_file():
        teammate_path = TEAMMATE_FALLBACK
    paths = {"teammate": teammate_path, "obskmeans": args.obskmeans}
    print("=== inputs ===")
    for name, path in paths.items():
        print(f"{name}: {path}")

    series = {}
    rows_by_arm = {}
    for name, path in paths.items():
        rows = load_rows(ROOT / path)
        rows_by_arm[name] = rows
        series[name] = eval_series(rows)
        print(
            f"{name}: {len(series[name])} eval points, "
            f"t_env {series[name][0]['t_env']:.0f}..{series[name][-1]['t_env']:.0f}"
        )

    window = {name: window_slice(series[name], *WINDOW) for name in paths}
    for name in paths:
        print(
            f"{name}: {len(window[name])} points inside window "
            f"[{WINDOW[0]}, {WINDOW[1]}]"
        )

    pair = paired(window["teammate"], window["obskmeans"])
    test = paired_t(pair["d"])
    if pair["n"] < 2:
        raise SystemExit("not enough paired evaluation points inside the window")
    test["max_t_env_gap"] = pair["t_env_gap"]
    test["autocorrelation"] = acf(pair["d"])
    test["mean_teammate"] = float(pair["x"].mean())
    test["mean_obskmeans"] = float(pair["y"].mean())
    print(
        f"teammate - obskmeans: mean={test['mean']:+.4f} +/- {test['se']:.4f} "
        f"t={test['t']:+.2f} p={test['p']:.4f} n={test['n']} "
        f"CI95=[{test['ci95_lo']:+.4f}, {test['ci95_hi']:+.4f}] "
        f"max_t_gap={test['max_t_env_gap']:.0f}"
    )
    print(f"     ACF {test['autocorrelation']}")
    print(
        f"     mean win rate: teammate={test['mean_teammate']:.4f} "
        f"obskmeans={test['mean_obskmeans']:.4f}"
    )

    segments = {}
    for lo, hi in SEGMENTS:
        lx = window_slice(series["teammate"], lo, hi)
        ly = window_slice(series["obskmeans"], lo, hi)
        sub = paired(lx, ly)
        result = paired_t(sub["d"])
        segments[f"{lo}-{hi}"] = {
            "n": result["n"],
            "mean": result.get("mean", float("nan")),
            "se": result.get("se", float("nan")),
            "t": result.get("t", float("nan")),
        }
        print(
            f"  segment [{lo}-{hi}]: mean={result.get('mean', float('nan')):+.4f} "
            f"t={result.get('t', float('nan')):+.2f} n={result['n']}"
        )

    lead = bootstrap_lead_time(pair)
    if lead:
        print(
            f"lead: {lead['lead_steps'] / 1000:+.1f}k +/- {lead['lead_steps_se'] / 1000:.1f}k steps "
            f"(slope={lead['slope_per_step']:.3e}/step)"
        )

    thresholds = {}
    for name in paths:
        entry = {f"{t}": crossing_time(series[name], t) for t in THRESHOLDS}
        thresholds[name] = entry
        print(
            f"{name} crossing: "
            + ", ".join(
                f"{k}={v / 1000:.1f}k" if np.isfinite(v) else f"{k}=never"
                for k, v in entry.items()
            )
        )

    per_condition = {}
    for name in paths:
        rows = rows_by_arm[name]
        window_rows = [
            row for row in rows if WINDOW[0] <= float(row.get("t_env", -1)) <= WINDOW[1]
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
        per_condition[name] = entry
        eff = entry["effective_skills_per_batch_window"]
        if eff:
            print(f"{name} effective skills per batch (window): {eff['mean']:.3f}")

    power = {}
    for target in (0.04, 0.03, 0.02, 0.01):
        need = (2.8 * test["sd"] / target) ** 2 if target > 0 else float("inf")
        power[f"delta_{target:.2f}"] = {
            "points_needed": float(need),
            "steps_needed": float(need * POINT_SPACING),
            "achievable_in_window": bool(need <= test["n"]),
        }
    print("\n=== detectable effect sizes ===")
    for target in (0.04, 0.03, 0.02, 0.01):
        entry = power[f"delta_{target:.2f}"]
        print(
            f"delta={target:.2f}: needs {entry['points_needed']:.0f} points "
            f"({entry['steps_needed'] / 1e6:.2f}M steps); window has {test['n']} points"
        )

    curve = []
    grid = list(range(0, 2_000_001, 100_000))
    for target in grid:
        left = min(window_slice(series["teammate"], target, target + 100_000), key=lambda r: abs(float(r["t_env"]) - target), default=None)
        right = min(window_slice(series["obskmeans"], target, target + 100_000), key=lambda r: abs(float(r["t_env"]) - target), default=None)
        if left is None or right is None:
            continue
        curve.append({
            "t_env_target": target,
            "teammate_t_env": float(left["t_env"]),
            "teammate_win_rate": float(left["evaluation/win_rate"]),
            "obskmeans_t_env": float(right["t_env"]),
            "obskmeans_win_rate": float(right["evaluation/win_rate"]),
        })
    print("\n=== win rate curve ===")
    for row in curve:
        print(
            f"~{row['t_env_target']:>9,}: teammate {row['teammate_win_rate']:.4f} "
            f"(t={row['teammate_t_env']:.0f})  obskmeans {row['obskmeans_win_rate']:.4f} "
            f"(t={row['obskmeans_t_env']:.0f})"
        )

    payload = {
        "window": list(WINDOW),
        "curve": curve,
        "inputs": paths,
        "eval_points": {name: len(series[name]) for name in paths},
        "window_points": {name: len(window[name]) for name in paths},
        "comparison": test,
        "segments": segments,
        "lead": lead,
        "thresholds": thresholds,
        "per_condition": per_condition,
        "power": power,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=float)
    print(f"\n[saved] {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
