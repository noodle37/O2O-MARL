#!/usr/bin/env python3
"""2x2 factorial summary for Global KL x Joint Boltzmann on 3s_vs_5z.

Arms (seed 1, 1,000,000 env steps, offline start best.pt):
  A  kl_mode=none    explore_mode=uniform   (Global KL off, Joint off)
  B  kl_mode=global  explore_mode=uniform   (Global KL on,  Joint off)
  C  kl_mode=none    explore_mode=joint     (Global KL off, Joint on)
  D  kl_mode=global  explore_mode=joint     (Global KL on,  Joint on)

Reported per arm:
  * win-rate curve: start, best, final, full normalized area, window means,
    early drop (0-250k minimum vs start, and max drawdown 0-250k);
  * evaluation/joint_action_match_rate (offline joint action agreement) and
    1 - evaluation/greedy_action_disagree_rate (per-agent agreement);
  * exploration: trigger rate, changed agents per step, changed agents
    conditional on a triggered step (weighted by recorded decision counts);
  * evaluation/q_bias (mean over all evaluations, early, late, final).

Interaction effect for any scalar J:
    I = (J_D - J_B) - (J_C - J_A)

Usage:
  python scripts/analyze_kl_joint_factorial_3s_vs_5z.py
  python scripts/analyze_kl_joint_factorial_3s_vs_5z.py --root checkpoints/factorial_kl_joint_3s_vs_5z --out logs/factorial_kl_joint_3s_vs_5z/analysis
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

ARMS: Dict[str, Tuple[str, str]] = {
    "A": ("armA_kl_off_joint_off", "kl_off_joint_off"),
    "B": ("armB_kl_on_joint_off", "kl_on_joint_off"),
    "C": ("armC_kl_off_joint_on", "kl_off_joint_on"),
    "D": ("armD_kl_on_joint_on", "kl_on_joint_on"),
}
ORDER = ["A", "B", "C", "D"]
WIN = "evaluation/win_rate"


def load_rows(path: str) -> List[dict]:
    rows: List[dict] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def eval_rows(rows: List[dict]) -> List[dict]:
    out = [r for r in rows if WIN in r]
    out.sort(key=lambda r: float(r.get("t_env", 0.0)))
    return out


def normalised_area(t: np.ndarray, v: np.ndarray) -> float:
    if t.size < 2:
        return float("nan")
    span = float(t[-1] - t[0])
    if span <= 0.0:
        return float("nan")
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapz(v, t) / span)


def window_mean(t: np.ndarray, v: np.ndarray, lo: float, hi: float) -> float:
    mask = (t >= lo) & (t <= hi)
    if not bool(mask.any()):
        return float("nan")
    return float(v[mask].mean())


def metric_mean(rows: List[dict], key: str, lo: Optional[float] = None, hi: Optional[float] = None) -> float:
    vals = []
    for r in rows:
        if key not in r:
            continue
        t = float(r.get("t_env", 0.0))
        if lo is not None and t < lo:
            continue
        if hi is not None and t > hi:
            continue
        vals.append(float(r[key]))
    return float(np.mean(vals)) if vals else float("nan")


def exploration_summary(rows: List[dict]) -> Dict[str, float]:
    """Use the evaluation window rows, where the learner writes explore/* stats."""
    prefix = None
    for r in rows:
        if "explore/joint_triggered" in r:
            prefix = "joint"
            break
        if "explore/agent_triggered" in r:
            prefix = "agent"
            break
    if prefix is None:
        return {}
    trig_key = f"explore/{prefix}_triggered"
    dev_key = f"explore/{prefix}_deviated"
    chg_key = f"explore/{prefix}_n_changed"
    steps_key = f"explore/{prefix}_steps"
    w_sum = trig_sum = dev_sum = chg_sum = 0.0
    for r in rows:
        if trig_key not in r:
            continue
        w = float(r.get(steps_key, 1.0) or 1.0)
        trig = float(r.get(trig_key, 0.0))
        dev = float(r.get(dev_key, 0.0))
        chg = float(r.get(chg_key, 0.0))
        w_sum += w
        trig_sum += w * trig
        dev_sum += w * dev
        chg_sum += w * chg
    if w_sum <= 0.0:
        return {}
    trigger_rate = trig_sum / w_sum
    return {
        "explore_prefix": prefix,
        "trigger_rate": trigger_rate,
        "deviated_rate": dev_sum / w_sum,
        "changed_agents_per_step": chg_sum / w_sum,
        "changed_agents_per_triggered_step": (chg_sum / trig_sum) if trig_sum > 0 else float("nan"),
    }


def summarise_arm(rows: List[dict]) -> Dict[str, object]:
    ev = eval_rows(rows)
    if not ev:
        return {}
    t = np.asarray([float(r.get("t_env", 0.0)) for r in ev], dtype=np.float64)
    v = np.asarray([float(r[WIN]) for r in ev], dtype=np.float64)
    start = float(v[0])
    early_mask = t <= 250_000.0
    early_v = v[early_mask]
    early_t = t[early_mask]
    early_min = float(early_v.min()) if early_v.size else float("nan")
    early_min_t = float(early_t[int(early_v.argmin())]) if early_v.size else float("nan")
    peak = -float("inf")
    max_dd = 0.0
    for val in early_v:
        peak = max(peak, float(val))
        max_dd = max(max_dd, peak - float(val))
    best_idx = int(v.argmax())
    exp = exploration_summary(ev)
    out: Dict[str, object] = {
        "n_eval": int(t.size),
        "t_end": float(t[-1]),
        "start_win": start,
        "best_win": float(v[best_idx]),
        "best_win_t": float(t[best_idx]),
        "final_win": float(v[-1]),
        "area_full": normalised_area(t, v),
        "area_0_250k": normalised_area(t[early_mask], v[early_mask]),
        "mean_win_all": float(v.mean()),
        "mean_win_0_250k": window_mean(t, v, 0.0, 250_000.0),
        "mean_win_250k_500k": window_mean(t, v, 250_000.0, 500_000.0),
        "mean_win_500k_1m": window_mean(t, v, 500_000.0, 1_000_000.0),
        "mean_win_last_500k": window_mean(t, v, 500_000.0, 1_000_000.0),
        "early_min_win_250k": early_min,
        "early_min_win_250k_t": early_min_t,
        "early_drop_from_start_250k": start - early_min,
        "early_max_drawdown_250k": float(max_dd),
        "offline_joint_agreement_all": metric_mean(ev, "evaluation/joint_action_match_rate"),
        "offline_joint_agreement_early": metric_mean(ev, "evaluation/joint_action_match_rate", 0.0, 250_000.0),
        "offline_joint_agreement_late": metric_mean(ev, "evaluation/joint_action_match_rate", 750_000.0, 1_000_000.0),
        "offline_joint_agreement_final": float(ev[-1].get("evaluation/joint_action_match_rate", float("nan"))),
        "q_bias_all": metric_mean(ev, "evaluation/q_bias"),
        "q_bias_early": metric_mean(ev, "evaluation/q_bias", 0.0, 250_000.0),
        "q_bias_late": metric_mean(ev, "evaluation/q_bias", 750_000.0, 1_000_000.0),
        "q_bias_final": float(ev[-1].get("evaluation/q_bias", float("nan"))),
        "q_overestimate_rate_all": metric_mean(ev, "evaluation/q_overestimate_rate"),
    }
    disagree = metric_mean(ev, "evaluation/greedy_action_disagree_rate")
    out["offline_per_agent_agreement_all"] = 1.0 - disagree if math.isfinite(disagree) else float("nan")
    out.update(exp)
    out["_win_curve"] = {"t": t, "win": v}
    return out


def fmt(value: object) -> str:
    if isinstance(value, float):
        if not math.isfinite(value):
            return "nan"
        return f"{value:.4f}"
    return str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="checkpoints/factorial_kl_joint_3s_vs_5z")
    parser.add_argument("--out", default="logs/factorial_kl_joint_3s_vs_5z/analysis")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    arms: Dict[str, Dict[str, object]] = {}
    for tag in ORDER:
        directory, _label = ARMS[tag]
        path = os.path.join(args.root, directory, f"seed{args.seed}", "online.jsonl")
        if not os.path.isfile(path):
            continue
        rows = load_rows(path)
        summary = summarise_arm(rows)
        if summary:
            arms[tag] = summary

    lines: List[str] = []
    lines.append("2x2 factorial: Global KL x Joint Boltzmann, 3s_vs_5z, seed %d" % args.seed)
    lines.append("A: KL off / Joint off; B: KL on / Joint off; C: KL off / Joint on; D: KL on / Joint on")
    lines.append("")

    scalar_keys = [
        ("area_full", "full win-rate area (normalized)"),
        ("mean_win_all", "mean win rate over all evaluations"),
        ("final_win", "final win rate"),
        ("early_min_win_250k", "min win rate in 0-250k"),
        ("early_drop_from_start_250k", "early drop: start - min(0-250k)"),
        ("early_max_drawdown_250k", "early max drawdown in 0-250k"),
        ("offline_joint_agreement_all", "offline joint action agreement (all)"),
        ("offline_joint_agreement_early", "offline joint action agreement (0-250k)"),
        ("offline_joint_agreement_late", "offline joint action agreement (750k-1M)"),
        ("offline_per_agent_agreement_all", "offline per-agent agreement (all)"),
        ("changed_agents_per_step", "changed agents per step"),
        ("changed_agents_per_triggered_step", "changed agents per triggered step"),
        ("trigger_rate", "team trigger rate"),
        ("q_bias_all", "q_bias (all)"),
        ("q_bias_early", "q_bias (0-250k)"),
        ("q_bias_late", "q_bias (750k-1M)"),
        ("q_bias_final", "q_bias (final)"),
        ("q_overestimate_rate_all", "q_overestimate_rate (all)"),
    ]

    lines.append("per-arm scalar metrics")
    header = "%-44s" % "metric" + "".join("%12s" % tag for tag in ORDER)
    lines.append(header)
    scalar_interactions: Dict[str, Optional[float]] = {}
    for key, label in scalar_keys:
        row = "%-44s" % label
        vals = []
        for tag in ORDER:
            val = arms.get(tag, {}).get(key, float("nan"))
            if not isinstance(val, float):
                val = float("nan")
            vals.append(val)
            row += "%12s" % fmt(val)
        if all(tag in arms for tag in ORDER):
            a, b, c, d = vals
            inter = (d - b) - (c - a)
            scalar_interactions[key] = inter
            row += "    I=%+.4f" % inter
        lines.append(row)

    lines.append("")
    lines.append("factor effects (single seed)")
    lines.append("%-44s%14s%14s%14s%14s%14s" % (
        "metric", "KL|joint_off", "KL|joint_on", "joint|KL_off", "joint|KL_on", "interaction I"))
    for key, label in scalar_keys:
        if not all(tag in arms for tag in ORDER):
            continue
        a = float(arms["A"].get(key, float("nan")))
        b = float(arms["B"].get(key, float("nan")))
        c = float(arms["C"].get(key, float("nan")))
        d = float(arms["D"].get(key, float("nan")))
        lines.append("%-44s%14s%14s%14s%14s%14s" % (
            label, fmt(b - a), fmt(d - c), fmt(c - a), fmt(d - b), fmt((d - b) - (c - a)),
        ))

    lines.append("")
    lines.append("per-arm win-rate curve summary")
    curve_keys = [
        ("n_eval", "eval points"),
        ("t_end", "last t_env"),
        ("start_win", "start win"),
        ("best_win", "best win"),
        ("best_win_t", "best win at t_env"),
        ("final_win", "final win"),
        ("area_full", "area (normalized)"),
        ("area_0_250k", "area 0-250k"),
        ("mean_win_0_250k", "mean 0-250k"),
        ("mean_win_250k_500k", "mean 250k-500k"),
        ("mean_win_500k_1m", "mean 500k-1M"),
    ]
    lines.append("%-44s" % "metric" + "".join("%12s" % tag for tag in ORDER))
    for key, label in curve_keys:
        row = "%-44s" % label
        for tag in ORDER:
            val = arms.get(tag, {}).get(key, float("nan"))
            if key == "n_eval":
                row += "%12s" % ("-" if tag not in arms else str(val))
            else:
                row += "%12s" % fmt(val if isinstance(val, float) else float("nan"))
        lines.append(row)

    curve_interactions: Dict[str, object] = {}
    if all(tag in arms for tag in ORDER):
        curves = {tag: arms[tag]["_win_curve"] for tag in ORDER}
        vD = curves["D"]["win"]
        vB = curves["B"]["win"]
        vC = curves["C"]["win"]
        vA = curves["A"]["win"]
        n = min(vD.size, vB.size, vC.size, vA.size)
        t_ref = curves["A"]["t"][:n]
        inter = (vD[:n] - vB[:n]) - (vC[:n] - vA[:n])
        mean = float(inter.mean())
        se = float(inter.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
        t_stat = mean / se if se and math.isfinite(se) and se > 0 else float("nan")
        pairs = {
            "I_D_minus_B_minus_C_plus_A": inter,
            "KL_effect_joint_off_B_minus_A": vB[:n] - vA[:n],
            "KL_effect_joint_on_D_minus_C": vD[:n] - vC[:n],
            "joint_effect_KL_off_C_minus_A": vC[:n] - vA[:n],
            "joint_effect_KL_on_D_minus_B": vD[:n] - vB[:n],
        }
        curve_interactions["n_points"] = int(n)
        for name, arr in pairs.items():
            m = float(arr.mean())
            s = float(arr.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
            tt = m / s if s and math.isfinite(s) and s > 0 else float("nan")
            curve_interactions[name] = {
                "mean": m, "se": s, "t": tt,
                "positive": int((arr > 0).sum()),
                "negative": int((arr < 0).sum()),
                "equal": int((arr == 0).sum()),
            }
        late = t_ref >= 750_000.0
        early = t_ref <= 250_000.0
        for name, arr in pairs.items():
            if bool(early.any()):
                curve_interactions[name]["mean_0_250k"] = float(arr[early].mean())
            if bool(late.any()):
                curve_interactions[name]["mean_750k_1m"] = float(arr[late].mean())
        lines.append("")
        lines.append("paired contrasts per evaluation point (win rate, n=%d)" % n)
        lines.append("%-36s%10s%10s%9s%10s%10s%10s%14s%14s" % (
            "contrast", "mean", "se", "t", "pos", "neg", "eq", "mean_0_250k", "mean_750k_1m"))
        for name in pairs:
            e = curve_interactions[name]
            lines.append("%-36s%10s%10s%9s%10d%10d%10d%14s%14s" % (
                name, fmt(e["mean"]), fmt(e["se"]), fmt(e["t"]),
                e["positive"], e["negative"], e["equal"],
                fmt(e.get("mean_0_250k", float("nan"))),
                fmt(e.get("mean_750k_1m", float("nan"))),
            ))

    lines.append("")
    lines.append("interaction I = (J_D - J_B) - (J_C - J_A)")
    for key, label in scalar_keys:
        if key in scalar_interactions and scalar_interactions[key] is not None:
            lines.append("  %-44s I=%+.4f" % (label, scalar_interactions[key]))

    report = {
        "arm_order": ORDER,
        "arms": {
            tag: {k: v for k, v in summary.items() if k != "_win_curve"}
            for tag, summary in arms.items()
        },
        "curve_points": {tag: summary["_win_curve"] for tag, summary in arms.items()},
        "scalar_interactions": scalar_interactions,
        "curve_contrasts": curve_interactions,
    }

    os.makedirs(args.out, exist_ok=True)
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as handle:
        handle.write(text)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else float(x))
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
