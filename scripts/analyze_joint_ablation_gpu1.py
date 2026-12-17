#!/usr/bin/env python3
"""Summary for the two GPU 1 arms of joint_ablation_20261217 on 3s_vs_5z.

Arms (seed 1, t_max=1,000,000, eval_env_seed=424242):
  joint_u_3s_vs_5z             joint exploration, q_weight=0, unc_mode=disagree,
                               unc_beta=0.5
  matched_random_count_3s_vs_5z random_within_count=true, q_weight=1.0,
                               unc_mode=disagree, unc_beta=0.5
Both use kl_mode=global, explore_mode=joint.

Writes summary.txt and summary.json under logs/joint_ablation_20261217/analysis.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, List

import numpy as np

WIN = "evaluation/win_rate"
ARMS = [
    ("joint_u", "joint_u_3s_vs_5z"),
    ("matched_random_count", "matched_random_count_3s_vs_5z"),
]
WINDOWS = [(0.0, 250_000.0), (250_000.0, 500_000.0), (500_000.0, 750_000.0), (750_000.0, 1_000_000.0)]
WINDOW_LABELS = ["0-250k", "250k-500k", "500k-750k", "750k-1M"]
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
TRAIN_SCALARS = [
    ("sage/td_loss", "sage/td_loss"),
    ("sage/protection_kl", "sage/protection_kl"),
    ("sage/protection_kl_global", "sage/protection_kl_global"),
    ("sage/protection_weight", "sage/protection_weight"),
    ("sage/offline_fraction", "sage/offline_fraction"),
    ("sage/replay_offline_fraction", "sage/replay_offline_fraction"),
    ("grad_norm", "grad_norm"),
    ("mean_chosen_q_values", "mean_chosen_q_values"),
    ("online_updates", "online_updates"),
    ("cql_loss", "cql_loss"),
    ("loss", "loss"),
]


def load_rows(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def eval_rows(rows: List[dict]) -> List[dict]:
    out = [r for r in rows if WIN in r]
    out.sort(key=lambda r: float(r.get("t_env", 0.0)))
    return out


def train_rows(rows: List[dict]) -> List[dict]:
    out = [r for r in rows if "sage/td_loss" in r]
    out.sort(key=lambda r: float(r.get("t_env", 0.0)))
    return out


def mean(rows: List[dict], key: str) -> float:
    vals = [float(r[key]) for r in rows if key in r]
    return float(np.mean(vals)) if vals else float("nan")


def normalised_area(t: np.ndarray, v: np.ndarray) -> float:
    if t.size < 2:
        return float("nan")
    span = float(t[-1] - t[0])
    if span <= 0.0:
        return float("nan")
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapz(v, t) / span)


def explore_stats(rows: List[dict]) -> Dict[str, float]:
    exp = [r for r in rows if "explore/joint_steps" in r]
    if not exp:
        return {}
    w_sum = sum(float(r["explore/joint_steps"]) for r in exp)
    if w_sum <= 0:
        return {}
    out: Dict[str, float] = {"decisions": w_sum}
    for suffix in ("triggered", "deviated", "n_changed", "fallback", "candidates"):
        key = f"explore/joint_{suffix}"
        out[suffix] = sum(float(r[key]) * float(r["explore/joint_steps"]) for r in exp) / w_sum
    out["n_changed_per_triggered"] = (
        out["n_changed"] / out["triggered"] if out["triggered"] > 0 else float("nan")
    )
    return out


def summarize_arm(rows: List[dict]) -> Dict[str, object]:
    ev = eval_rows(rows)
    tr = train_rows(rows)
    t = np.asarray([float(r.get("t_env", 0.0)) for r in ev], dtype=np.float64)
    v = np.asarray([float(r[WIN]) for r in ev], dtype=np.float64)
    early = t <= 250_000.0
    late = (t >= 750_000.0) & (t <= 1_000_000.0)
    early_v = v[early]
    peak = -float("inf")
    max_dd = 0.0
    for val in early_v:
        peak = max(peak, float(val))
        max_dd = max(max_dd, peak - float(val))
    best_idx = int(v.argmax())
    best_t = float(t[best_idx])
    out: Dict[str, object] = {
        "n_eval": int(t.size),
        "t_end": float(t[-1]),
        "start_win": float(v[0]),
        "best_win": float(v[best_idx]),
        "best_win_t": best_t,
        "best_win_t_all": [float(t[i]) for i in range(t.size) if v[i] == v[best_idx]],
        "final_win": float(v[-1]),
        "area_full": normalised_area(t, v),
        "area_0_250k": normalised_area(t[early], v[early]),
        "area_0_250k_exact": normalised_area(t, v),  # placeholder overwritten below
        "mean_win_all": float(v.mean()),
        "mean_win_0_250k": float(v[early].mean()),
        "mean_win_250k_500k": float(v[(t >= 250_000.0) & (t <= 500_000.0)].mean()),
        "mean_win_500k_750k": float(v[(t >= 500_000.0) & (t <= 750_000.0)].mean()),
        "mean_win_750k_1m": float(v[late].mean()),
        "early_min_win_250k": float(early_v.min()),
        "early_min_win_250k_t": float(t[early][int(early_v.argmin())]),
        "early_drop_from_start_250k": float(v[0] - early_v.min()),
        "early_max_drawdown_250k": float(max_dd),
    }
    del out["area_0_250k_exact"]
    ex = explore_stats(ev)
    out.update({
        "trigger_rate": ex.get("triggered", float("nan")),
        "deviated_rate": ex.get("deviated", float("nan")),
        "changed_agents_per_step": ex.get("n_changed", float("nan")),
        "changed_agents_per_triggered_step": ex.get("n_changed_per_triggered", float("nan")),
        "fallback_rate": ex.get("fallback", float("nan")),
        "candidates_per_step": ex.get("candidates", float("nan")),
        "explore_decisions": ex.get("decisions", float("nan")),
    })
    for key, label in SCALARS:
        out[f"{label}_all"] = mean(ev, key)
        out[f"{label}_early"] = mean([r for r in ev if float(r["t_env"]) <= 250_000.0], key)
        out[f"{label}_late"] = mean([r for r in ev if 750_000.0 <= float(r["t_env"]) <= 1_000_000.0], key)
        out[f"{label}_final"] = float(ev[-1][key]) if key in ev[-1] else float("nan")
    disagree_all = out["greedy_action_disagree_rate_all"]
    out["offline_per_agent_agreement_all"] = (
        1.0 - disagree_all if math.isfinite(disagree_all) else float("nan")
    )
    win_rows = []
    for (lo, hi), label in zip(WINDOWS, WINDOW_LABELS):
        rows_w = [r for r in ev if lo <= float(r["t_env"]) <= hi]
        if not rows_w:
            continue
        row: Dict[str, object] = {
            "label": label, "lo": lo, "hi": hi, "n": len(rows_w),
            "t_first": float(rows_w[0]["t_env"]), "t_last": float(rows_w[-1]["t_env"]),
        }
        for key, name in SCALARS:
            row[name] = mean(rows_w, key)
        ex_w = explore_stats(rows_w)
        for suffix in ("triggered", "deviated", "n_changed", "n_changed_per_triggered",
                       "candidates", "fallback"):
            row[f"exp_{suffix}"] = ex_w.get(suffix, float("nan"))
        win_rows.append(row)
    out["windows"] = win_rows
    # Training log rows.
    out["n_train"] = len(tr)
    out["train_t_min"] = float(tr[0]["t_env"]) if tr else float("nan")
    out["train_t_max"] = float(tr[-1]["t_env"]) if tr else float("nan")
    for key, name in TRAIN_SCALARS:
        out[f"train_{name}_mean"] = mean(tr, key)
    train_win = []
    for (lo, hi), label in zip(WINDOWS, WINDOW_LABELS):
        rows_w = [r for r in tr if lo <= float(r["t_env"]) <= hi]
        if not rows_w:
            continue
        row = {
            "label": label, "n": len(rows_w),
            "t_first": float(rows_w[0]["t_env"]), "t_last": float(rows_w[-1]["t_env"]),
        }
        for key, name in TRAIN_SCALARS:
            row[name] = mean(rows_w, key)
        train_win.append(row)
    out["train_windows"] = train_win
    out["_ev"] = ev
    return out


def paired_difference(a_rows: List[dict], b_rows: List[dict], key: str) -> Dict[str, object]:
    n = min(len(a_rows), len(b_rows))
    a = np.asarray([float(r.get(key, float("nan"))) for r in a_rows[:n]], dtype=np.float64)
    b = np.asarray([float(r.get(key, float("nan"))) for r in b_rows[:n]], dtype=np.float64)
    d = a - b
    t = np.asarray([float(r.get("t_env", 0.0)) for r in a_rows[:n]], dtype=np.float64)
    m = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    tt = m / se if se and math.isfinite(se) and se > 0 else float("nan")
    out = {
        "n": int(n), "mean": m, "se": se, "t": tt,
        "positive": int((d > 0).sum()),
        "negative": int((d < 0).sum()),
        "equal": int((d == 0).sum()),
    }
    out["mean_0_250k"] = float(d[t <= 250_000.0].mean()) if bool((t <= 250_000.0).any()) else float("nan")
    out["mean_750k_1m"] = float(d[(t >= 750_000.0) & (t <= 1_000_000.0)].mean()) if bool(((t >= 750_000.0) & (t <= 1_000_000.0)).any()) else float("nan")
    return out


def fmt(value: object) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "-"
        return f"{value:.4f}"
    return str(value)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="checkpoints/joint_ablation_20261217")
    parser.add_argument("--out", default="logs/joint_ablation_20261217/analysis")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    arms: Dict[str, Dict[str, object]] = {}
    for tag, directory in ARMS:
        path = os.path.join(args.root, directory, f"seed{args.seed}", "online.jsonl")
        arms[tag] = summarize_arm(load_rows(path))
    tags = [tag for tag, _ in ARMS]

    lines: List[str] = []
    lines.append("Joint exploration ablation, GPU 1 arms, 3s_vs_5z, seed %d" % args.seed)
    lines.append("joint_u: kl_mode=global explore_mode=joint q_weight=0 unc_mode=disagree unc_beta=0.5")
    lines.append("matched_random_count: kl_mode=global explore_mode=joint random_within_count=true q_weight=1.0 unc_mode=disagree unc_beta=0.5")
    lines.append("")
    lines.append("run status")
    for tag in tags:
        s = arms[tag]
        lines.append("  %-24s eval=%d t_end=%.0f start=%.5f best=%.5f best_t=%.0f final=%.5f area=%.5f mean=%.5f"
                     % (tag, s["n_eval"], s["t_end"], s["start_win"], s["best_win"],
                        s["best_win_t"], s["final_win"], s["area_full"], s["mean_win_all"]))
        lines.append("  %-24s train_rows=%d train_t=%.0f-%.0f"
                     % (tag, s["n_train"], s["train_t_min"], s["train_t_max"]))

    scalar_keys = [
        ("area_full", "full win-rate area (normalized)"),
        ("area_0_250k", "area 0-250k"),
        ("mean_win_all", "mean win rate all evaluations"),
        ("mean_win_0_250k", "mean win rate 0-250k"),
        ("mean_win_250k_500k", "mean win rate 250k-500k"),
        ("mean_win_500k_750k", "mean win rate 500k-750k"),
        ("mean_win_750k_1m", "mean win rate 750k-1M"),
        ("final_win", "final win rate"),
        ("best_win", "best win rate"),
        ("best_win_t", "best win t_env"),
        ("early_min_win_250k", "min win rate 0-250k"),
        ("early_drop_from_start_250k", "early drop: start - min(0-250k)"),
        ("early_max_drawdown_250k", "early max drawdown 0-250k"),
        ("mean_episode_return_early", "mean_episode_return 0-250k"),
        ("mean_episode_return_late", "mean_episode_return 750k-1M"),
        ("mean_episode_return_all", "mean_episode_return all"),
        ("mean_episode_return_final", "mean_episode_return final"),
        ("joint_action_match_rate_early", "joint_action_match_rate 0-250k"),
        ("joint_action_match_rate_late", "joint_action_match_rate 750k-1M"),
        ("joint_action_match_rate_all", "joint_action_match_rate all"),
        ("joint_action_match_rate_final", "joint_action_match_rate final"),
        ("greedy_action_disagree_rate_early", "greedy_action_disagree_rate 0-250k"),
        ("greedy_action_disagree_rate_late", "greedy_action_disagree_rate 750k-1M"),
        ("greedy_action_disagree_rate_all", "greedy_action_disagree_rate all"),
        ("offline_per_agent_agreement_all", "1 - greedy_action_disagree_rate all"),
        ("q_bias_early", "q_bias 0-250k"),
        ("q_bias_late", "q_bias 750k-1M"),
        ("q_bias_all", "q_bias all"),
        ("q_bias_final", "q_bias final"),
        ("q_bias_median_all", "q_bias_median all"),
        ("q_overestimate_rate_all", "q_overestimate_rate all"),
        ("q_kendall_tau_all", "q_kendall_tau all"),
        ("lambda_total_early", "lambda_total 0-250k"),
        ("lambda_total_late", "lambda_total 750k-1M"),
        ("lambda_total_final", "lambda_total final"),
        ("replay_offline_fraction_all", "replay_offline_fraction all"),
        ("trigger_rate", "explore trigger rate"),
        ("deviated_rate", "explore deviated rate"),
        ("changed_agents_per_step", "changed agents per step"),
        ("changed_agents_per_triggered_step", "changed agents per triggered step"),
        ("candidates_per_step", "candidates per step"),
        ("fallback_rate", "explore fallback rate"),
    ]
    lines.append("")
    lines.append("per-arm scalar metrics")
    lines.append("%-46s%16s%16s" % ("metric", *tags))
    for key, label in scalar_keys:
        lines.append("%-46s%16s%16s" % (label, fmt(arms[tags[0]][key]), fmt(arms[tags[1]][key])))

    lines.append("")
    lines.append("windows (evaluation rows)")
    header = "%-12s%4s%10s%10s%10s%10s%10s%10s%10s%10s%10s%10s%10s%10s" % (
        "window", "n", "win", "ret", "match", "disagree", "q_bias", "q_bias_med",
        "q_over", "tau", "lambda", "offline", "trig", "chg/trig")
    for tag in tags:
        lines.append("== %s ==" % tag)
        lines.append("%-12s%4s%12s%12s" % ("range", "n", "t_first", "t_last"))
        for row in arms[tag]["windows"]:
            lines.append("%-12s%4d%12.0f%12.0f" % (row["label"], row["n"], row["t_first"], row["t_last"]))
        lines.append(header)
        for row in arms[tag]["windows"]:
            lines.append("%-12s%4d%10s%10s%10s%10s%10s%10s%10s%10s%10s%10s%10s%10s" % (
                row["label"], row["n"], fmt(row["win_rate"]), fmt(row["mean_episode_return"]),
                fmt(row["joint_action_match_rate"]), fmt(row["greedy_action_disagree_rate"]),
                fmt(row["q_bias"]), fmt(row["q_bias_median"]), fmt(row["q_overestimate_rate"]),
                fmt(row["q_kendall_tau"]), fmt(row["lambda_total"]), fmt(row["replay_offline_fraction"]),
                fmt(row["exp_triggered"]), fmt(row["exp_n_changed_per_triggered"])))
        lines.append("exploration window counts")
        lines.append("%-12s%10s%10s%10s%10s%10s%10s" % (
            "window", "triggered", "deviated", "changed/step", "changed/trig", "candidates", "fallback"))
        for row in arms[tag]["windows"]:
            lines.append("%-12s%10s%10s%10s%10s%10s%10s" % (
                row["label"], fmt(row["exp_triggered"]), fmt(row["exp_deviated"]),
                fmt(row["exp_n_changed"]), fmt(row["exp_n_changed_per_triggered"]),
                fmt(row["exp_candidates"]), fmt(row["exp_fallback"])))
        lines.append("")

    lines.append("training log rows (t_env window means)")
    lines.append("%-46s%16s%16s" % ("metric", *tags))
    for key, name in TRAIN_SCALARS:
        lines.append("%-46s%16s%16s" % (name, fmt(arms[tags[0]][f"train_{name}_mean"]),
                                        fmt(arms[tags[1]][f"train_{name}_mean"])))
    for tag in tags:
        lines.append("== %s ==" % tag)
        lines.append("%-12s%4s%10s%10s%10s%10s%10s%10s%10s%10s%10s%10s%10s%10s" % (
            "window", "n", "td_loss", "prot_kl", "prot_klg", "prot_w", "offl", "replay",
            "grad", "q", "updates", "cql", "loss", "t_last"))
        for row in arms[tag]["train_windows"]:
            lines.append("%-12s%4d%10s%10s%10s%10s%10s%10s%10s%10s%10s%10s%10s%10.0f" % (
                row["label"], row["n"], fmt(row["sage/td_loss"]), fmt(row["sage/protection_kl"]),
                fmt(row["sage/protection_kl_global"]), fmt(row["sage/protection_weight"]),
                fmt(row["sage/offline_fraction"]), fmt(row["sage/replay_offline_fraction"]),
                fmt(row["grad_norm"]), fmt(row["mean_chosen_q_values"]), fmt(row["online_updates"]),
                fmt(row["cql_loss"]), fmt(row["loss"]), row["t_last"]))

    lines.append("")
    lines.append("paired per-evaluation-index differences: joint_u minus matched_random_count")
    diff_keys = [
        ("evaluation/win_rate", "win_rate"),
        ("evaluation/mean_episode_return", "mean_episode_return"),
        ("evaluation/joint_action_match_rate", "joint_action_match_rate"),
        ("evaluation/greedy_action_disagree_rate", "greedy_action_disagree_rate"),
        ("evaluation/q_bias", "q_bias"),
        ("evaluation/q_overestimate_rate", "q_overestimate_rate"),
        ("evaluation/q_kendall_tau", "q_kendall_tau"),
    ]
    diff_results = {}
    lines.append("%-36s%4s%10s%10s%9s%8s%8s%8s%12s%12s" % (
        "metric", "n", "mean", "se", "t", "pos", "neg", "eq", "0-250k", "750k-1M"))
    for key, label in diff_keys:
        d = paired_difference(arms[tags[0]]["_ev"], arms[tags[1]]["_ev"], key)
        diff_results[label] = d
        lines.append("%-36s%4d%10s%10s%9s%8d%8d%8d%12s%12s" % (
            label, d["n"], fmt(d["mean"]), fmt(d["se"]), fmt(d["t"]),
            d["positive"], d["negative"], d["equal"],
            fmt(d["mean_0_250k"]), fmt(d["mean_750k_1m"])))
    # Also exploration diff can't be paired by eval index alone due to varying counts;
    # report per-window difference of weighted means instead.
    lines.append("")
    lines.append("window differences (joint_u minus matched_random_count) for weighted exploration means")
    for ia, ib in zip(arms[tags[0]]["windows"], arms[tags[1]]["windows"]):
        lines.append("  %-12s trigger=%+.4f deviated=%+.4f changed/step=%+.4f changed/trig=%+.4f candidates=%+.4f" % (
            ia["label"], ia["exp_triggered"] - ib["exp_triggered"],
            ia["exp_deviated"] - ib["exp_deviated"],
            ia["exp_n_changed"] - ib["exp_n_changed"],
            ia["exp_n_changed_per_triggered"] - ib["exp_n_changed_per_triggered"],
            ia["exp_candidates"] - ib["exp_candidates"]))

    report = {
        "arm_order": tags,
        "arms": {tag: {k: v for k, v in arms[tag].items() if k != "_ev"} for tag in tags},
        "paired_differences": diff_results,
    }
    os.makedirs(args.out, exist_ok=True)
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as handle:
        handle.write(text)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=float)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
