#!/usr/bin/env python3
"""Summary for the GPU 1 posterior-value joint exploration online runs.

Maps: 3s_vs_5z and 5m_vs_6m (seed 1, configs/posterior_joint_*.yaml).
Writes summary.txt and summary.json under logs/posterior_gpu1/analysis by default.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, List

import numpy as np

WIN = "evaluation/win_rate"
MAPS = [
    ("3s_vs_5z", "checkpoints/posterior_joint_3s_vs_5z/seed1/online.jsonl",
     [(0, 250_000), (250_000, 500_000), (500_000, 750_000), (750_000, 10**12)]),
    ("5m_vs_6m", "checkpoints/posterior_joint_5m_vs_6m/seed1/online.jsonl",
     [(0, 500_000), (500_000, 1_000_000), (1_000_000, 1_500_000),
      (1_500_000, 2_000_000), (2_000_000, 2_500_000), (2_500_000, 3_000_210)]),
]
SCALARS = [
    ("evaluation/win_rate", "win_rate"),
    ("evaluation/mean_episode_return", "mean_episode_return"),
    ("evaluation/joint_action_match_rate", "joint_action_match_rate"),
    ("evaluation/greedy_action_disagree_rate", "greedy_action_disagree_rate"),
    ("evaluation/q_bias", "q_bias"),
    ("evaluation/q_bias_median", "q_bias_median"),
    ("evaluation/q_overestimate_rate", "q_overestimate_rate"),
    ("evaluation/q_kendall_tau", "q_kendall_tau"),
    ("sage/lambda_total", "lambda_total"),
    ("sage/replay_offline_fraction", "replay_offline_fraction"),
]


def load_rows(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def eval_rows(rows: List[dict]) -> List[dict]:
    out = [r for r in rows if WIN in r]
    out.sort(key=lambda r: float(r.get("t_env", 0.0)))
    return out


def mean(rows: List[dict], key: str) -> float:
    vals = [float(r[key]) for r in rows if key in r]
    return float(np.mean(vals)) if vals else float("nan")


def area(t: np.ndarray, v: np.ndarray) -> float:
    if t.size < 2 or t[-1] <= t[0]:
        return float("nan")
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapz(v, t) / (t[-1] - t[0]))


def explore_stats(rows: List[dict]) -> Dict[str, float]:
    exp = [r for r in rows if "explore/posterior_steps" in r]
    if not exp:
        return {}
    w_sum = sum(float(r["explore/posterior_steps"]) for r in exp)
    if w_sum <= 0:
        return {}
    out = {"decisions": w_sum}
    for suffix in ("triggered", "deviated", "n_changed", "fallback", "candidates"):
        key = f"explore/posterior_{suffix}"
        out[suffix] = sum(float(r[key]) * float(r["explore/posterior_steps"]) for r in exp) / w_sum
    out["n_changed_per_triggered"] = (
        out["n_changed"] / out["triggered"] if out["triggered"] > 0 else float("nan")
    )
    return out


def summarize(ev: List[dict], windows: List[tuple]) -> Dict[str, object]:
    t = np.asarray([float(r["t_env"]) for r in ev], dtype=np.float64)
    v = np.asarray([float(r[WIN]) for r in ev], dtype=np.float64)
    early = t <= 250_000.0
    late = t >= 0.75 * t[-1]
    early_v = v[early]
    peak = -float("inf")
    max_dd = 0.0
    for val in early_v:
        peak = max(peak, float(val))
        max_dd = max(max_dd, peak - float(val))
    best_idx = int(v.argmax())
    out: Dict[str, object] = {
        "n_eval": int(t.size),
        "t_end": float(t[-1]),
        "start_win": float(v[0]),
        "best_win": float(v[best_idx]),
        "best_win_t": float(t[best_idx]),
        "final_win": float(v[-1]),
        "area_full": area(t, v),
        "mean_win_all": float(v.mean()),
        "early_min_win_250k": float(early_v.min()),
        "early_drop_from_start_250k": float(v[0] - early_v.min()),
        "early_max_drawdown_250k": float(max_dd),
        "trigger_rate": float("nan"),
        "deviated_rate": float("nan"),
        "changed_agents_per_step": float("nan"),
        "changed_agents_per_triggered_step": float("nan"),
        "fallback_rate": float("nan"),
        "candidates_per_step": float("nan"),
    }
    ex = explore_stats(ev)
    if ex:
        out["trigger_rate"] = ex["triggered"]
        out["deviated_rate"] = ex["deviated"]
        out["changed_agents_per_step"] = ex["n_changed"]
        out["changed_agents_per_triggered_step"] = ex["n_changed_per_triggered"]
        out["fallback_rate"] = ex["fallback"]
        out["candidates_per_step"] = ex["candidates"]
    for key, label in SCALARS:
        early_rows = [r for r in ev if float(r["t_env"]) <= 250_000.0 and key in r]
        late_rows = [r for r in ev if float(r["t_env"]) >= 0.75 * float(t[-1]) and key in r]
        out[f"{label}_all"] = mean(ev, key)
        out[f"{label}_early"] = mean(early_rows, key)
        out[f"{label}_late"] = mean(late_rows, key)
        out[f"{label}_final"] = float(ev[-1][key]) if key in ev[-1] else float("nan")
    out["offline_per_agent_agreement_all"] = (
        1.0 - out["greedy_action_disagree_rate_all"]
        if math.isfinite(out["greedy_action_disagree_rate_all"]) else float("nan")
    )
    win_rows = []
    for lo, hi in windows:
        rows = [r for r in ev if lo <= float(r["t_env"]) <= hi]
        if not rows:
            continue
        row = {
            "lo": lo, "hi": hi, "n": len(rows),
            "t_first": float(rows[0]["t_env"]), "t_last": float(rows[-1]["t_env"]),
        }
        for key, label in SCALARS:
            row[label] = mean(rows, key)
        ex_w = explore_stats(rows)
        for suffix in ("triggered", "deviated", "n_changed", "n_changed_per_triggered", "candidates"):
            row[f"exp_{suffix}"] = ex_w.get(suffix, float("nan"))
        win_rows.append(row)
    out["windows"] = win_rows
    return out


def fmt(v: float) -> str:
    if isinstance(v, float) and math.isnan(v):
        return "-"
    return f"{v:.4f}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="logs/posterior_gpu1/analysis")
    args = parser.parse_args()
    results = {}
    lines = ["Posterior-value joint exploration online runs (GPU 1), seed 1"]
    for label, path, windows in MAPS:
        ev = eval_rows(load_rows(path))
        summary = summarize(ev, windows)
        results[label] = summary
        lines.append("")
        lines.append(f"== {label} ==")
        lines.append(f"eval points: {summary['n_eval']}, last t_env: {summary['t_end']:.0f}")
        lines.append(
            "win_rate: start=%.5f best=%.5f at t_env=%.0f final=%.5f "
            "area=%.5f mean=%.5f early_min=%.5f early_drop=%.5f early_max_dd=%.5f"
            % (
                summary["start_win"], summary["best_win"], summary["best_win_t"],
                summary["final_win"], summary["area_full"], summary["mean_win_all"],
                summary["early_min_win_250k"], summary["early_drop_from_start_250k"],
                summary["early_max_drawdown_250k"],
            )
        )
        lines.append(
            "explore: trigger=%.4f deviated=%.4f changed/step=%.4f "
            "changed/triggered=%.4f fallback=%.4f candidates=%.4f"
            % (
                summary["trigger_rate"], summary["deviated_rate"],
                summary["changed_agents_per_step"], summary["changed_agents_per_triggered_step"],
                summary["fallback_rate"], summary["candidates_per_step"],
            )
        )
        lines.append("")
        lines.append("%-32s%12s%12s%12s%12s" % ("metric", "early", "late", "all", "final"))
        for _, label_key in SCALARS:
            lines.append(
                "%-32s%12s%12s%12s%12s" % (
                    label_key,
                    fmt(summary[f"{label_key}_early"]),
                    fmt(summary[f"{label_key}_late"]),
                    fmt(summary[f"{label_key}_all"]),
                    fmt(summary[f"{label_key}_final"]),
                )
            )
        for key in ("trigger_rate", "deviated_rate", "changed_agents_per_step",
                    "changed_agents_per_triggered_step", "candidates_per_step"):
            lines.append("%-32s%12s" % (key, fmt(summary[key])))
        lines.append("")
        lines.append("windows")
        lines.append(
            "%-22s%5s%10s%10s%10s%10s%10s%10s%10s%10s%10s%10s"
            % ("range", "n", "win", "ret", "match", "disagree", "q_bias", "q_over", "tau",
               "lambda", "offline", "changed/trig")
        )
        for row in summary["windows"]:
            rng = f"{row['lo']}-{row['hi'] if row['hi'] < 10**11 else 'end'}"
            lines.append(
                "%-22s%5d%10s%10s%10s%10s%10s%10s%10s%10s%10s%10s"
                % (
                    rng, row["n"], fmt(row["win_rate"]), fmt(row["mean_episode_return"]),
                    fmt(row["joint_action_match_rate"]), fmt(row["greedy_action_disagree_rate"]),
                    fmt(row["q_bias"]), fmt(row["q_overestimate_rate"]),
                    fmt(row["q_kendall_tau"]), fmt(row["lambda_total"]),
                    fmt(row["replay_offline_fraction"]), fmt(row["exp_n_changed_per_triggered"]),
                )
            )
        lines.append("")
        lines.append("exploration windows")
        lines.append("%-22s%10s%10s%10s%10s%10s%10s" % (
            "range", "trig", "deviated", "changed/step", "changed/trig", "candidates", "fallback"))
        for row in summary["windows"]:
            rng = f"{row['lo']}-{row['hi'] if row['hi'] < 10**11 else 'end'}"
            lines.append(
                "%-22s%10s%10s%10s%10s%10s%10s"
                % (
                    rng, fmt(row["exp_triggered"]), fmt(row["exp_deviated"]),
                    fmt(row["exp_n_changed"]), fmt(row["exp_n_changed_per_triggered"]),
                    fmt(row["exp_candidates"]), fmt(0.0),
                )
            )
    os.makedirs(args.out, exist_ok=True)
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as handle:
        handle.write(text)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, default=float)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
