#!/usr/bin/env python3
"""Summarise every global-KL online run (SAGE variant globalkl, kl_mode global).

Reads the online.jsonl of each run and prints one JSON object with, per run:
evaluation count and coverage, t0 / final / best / last30 / tail statistics,
fixed 0.5M and 0.25M window means, evaluation-side companions and the
training-side protection quantities.

Usage:  python3 scripts/analyze_global_kl_runs.py [run-key ...]
"""
import json
import os
import sys

RUNS = [
    ("A", "global", "3s_vs_5z", "checkpoints/sage_val_global_3s_vs_5z/seed1/online.jsonl"),
    ("A", "global", "5m_vs_6m", "checkpoints/sage_val_global_5m_vs_6m/seed1/online.jsonl"),
    ("A", "global", "6h_vs_8z", "checkpoints/sage_val_global_6h_vs_8z/seed1/online.jsonl"),
    ("B", "global_se", "3s_vs_5z", "checkpoints/sage_val_global_se_3s_vs_5z/seed1/online.jsonl"),
    ("B", "global_se", "5m_vs_6m", "checkpoints/sage_val_global_se_5m_vs_6m/seed1/online.jsonl"),
    ("B", "global_se", "6h_vs_8z", "checkpoints/sage_val_global_se_6h_vs_8z/seed1/online.jsonl"),
    ("C", "globalkl_1207", "3s_vs_5z", "logs/online_20261207/globalkl_3s_vs_5z/online.jsonl"),
    ("C", "globalkl_1207", "5m_vs_6m", "logs/online_20261207/globalkl_5m_vs_6m/online.jsonl"),
    ("C", "globalkl_1207", "6h_vs_8z", "logs/online_20261207/globalkl_6h_vs_8z/online.jsonl"),
    ("D", "globalkl_1210", "3s_vs_5z", "logs/online_20261210/globalkl_epsn_3s_vs_5z/online.jsonl"),
    ("D", "globalkl_1210", "5m_vs_6m", "logs/online_20261210/globalkl_epsn_5m_vs_6m/online.jsonl"),
    ("N", "none", "5m_vs_6m", "checkpoints/sage_val_none_5m_vs_6m/seed1/online.jsonl"),
    ("N", "none", "6h_vs_8z", "checkpoints/sage_val_none_6h_vs_8z/seed1/online.jsonl"),
]

EVAL_KEYS = [
    "greedy_action_disagree_rate",
    "joint_action_match_rate",
    "live_minus_offline_q",
    "min_episode_return",
    "max_episode_return",
    "q_kendall_tau",
    "q_bias",
    "q_std",
]
TRAIN_KEYS = [
    "sage/td_loss",
    "sage/protection_kl_global",
    "sage/protection_weight",
    "sage/offline_fraction",
    "loss",
]


def load(path):
    evals, trains, cfg = [], [], None
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "evaluation/win_rate" in rec:
                evals.append(rec)
            elif "data/n_agents" in rec:
                cfg = rec
            elif "sage/td_loss" in rec:
                trains.append(rec)
    return cfg, evals, trains


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def summarise(path):
    cfg, evals, trains = load(path)
    evals.sort(key=lambda r: r["t_env"])
    t = [r["t_env"] for r in evals]
    win = [r.get("evaluation/win_rate") for r in evals]
    ret = [r.get("evaluation/mean_episode_return") for r in evals]

    out = {
        "path": path,
        "n_evals": len(evals),
        "t_last": t[-1],
        "sequential_explore": (cfg or {}).get("sage_param/sequential_explore"),
        "kl_mode": (cfg or {}).get("sage_param/kl_mode"),
        "variant": (cfg or {}).get("sage_param/variant"),
        "t0_win": win[0],
        "t0_ret": round(ret[0], 4),
        "final_win": win[-1],
        "final_ret": round(ret[-1], 4),
        "last30_win": mean(win[-30:]),
        "last30_ret": mean(ret[-30:]),
        "all_win": mean(win),
        "all_ret": mean(ret),
    }
    bi = max(range(len(win)), key=lambda i: win[i])
    ri = max(range(len(ret)), key=lambda i: ret[i])
    out["best_win"] = win[bi]
    out["best_win_t"] = round(t[bi])
    out["best_ret"] = round(ret[ri], 4)

    half_win, half_ret = {}, {}
    for k in range(6):
        lo, hi = k * 500000, (k + 1) * 500000
        idx = [i for i in range(len(evals)) if lo <= t[i] < hi]
        half_win[f"{lo // 1000}k"] = [mean([win[i] for i in idx]), len(idx)]
        half_ret[f"{lo // 1000}k"] = [mean([ret[i] for i in idx]), len(idx)]
    out["win_0.5M"] = half_win
    out["ret_0.5M"] = half_ret

    quarter = {}
    for k in range(12):
        lo, hi = k * 250000, (k + 1) * 250000
        idx = [i for i in range(len(evals)) if lo <= t[i] < hi]
        quarter[f"{lo // 1000}k"] = mean([win[i] for i in idx])
    out["win_0.25M"] = quarter

    tail_lo = t[-1] - 500000
    tail = [i for i in range(len(evals)) if t[i] >= tail_lo]
    early = [i for i in range(len(evals)) if t[i] < 500000]
    out["tail_win"] = mean([win[i] for i in tail])
    out["tail_ret"] = mean([ret[i] for i in tail])
    out["tail_lo"] = round(tail_lo)
    out["tail_n"] = len(tail)
    for key in EVAL_KEYS:
        out["e_" + key] = [
            mean([evals[i].get("evaluation/" + key) for i in early]),
            mean([evals[i].get("evaluation/" + key) for i in tail]),
        ]

    trains.sort(key=lambda r: r["t_env"])
    if trains:
        tt = [r["t_env"] for r in trains]
        tr_early = [i for i in range(len(trains)) if tt[i] < 500000]
        tr_tail = [i for i in range(len(trains)) if tt[i] >= tt[-1] - 500000]
        out["tr_n"] = len(trains)
        out["tr_t_last"] = round(tt[-1])
        for key in TRAIN_KEYS:
            out[key.replace("sage/", "s_")] = [
                mean([trains[i].get(key) for i in tr_early]),
                mean([trains[i].get(key) for i in tr_tail]),
            ]
        out["ratio_pct"] = [
            _ratio(out["s_protection_weight"][0], out["s_protection_kl_global"][0], out["s_td_loss"][0]),
            _ratio(out["s_protection_weight"][1], out["s_protection_kl_global"][1], out["s_td_loss"][1]),
        ]
    return out


def _ratio(eta, kl, td):
    try:
        return round(100.0 * eta * kl / td, 3)
    except (TypeError, ZeroDivisionError):
        return None


def main(argv):
    wanted = set(argv)
    result = {}
    for group, tag, smac_map, path in RUNS:
        key = f"{group}|{tag}|{smac_map}"
        if wanted and key not in wanted:
            continue
        if not os.path.exists(path):
            result[key] = {"missing": True, "path": path}
            continue
        result[key] = summarise(path)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
