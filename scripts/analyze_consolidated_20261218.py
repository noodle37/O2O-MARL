#!/usr/bin/env python3
"""Consolidated analysis for the 2026-12-18 experiment data organization.

Covers:
  1. New boundary_joint algorithm runs (online_20261218_kl_boundary) on
     5m_vs_6m (complete, 3M) and 3s_vs_5z (incomplete, ~450k).
  2. Six 3s_vs_5z joint-exploration ablation arms (seed 1, 1M).
  3. matched_random_count vs state_independent_count count controls on both
     3s_vs_5z and 5m_vs_6m, plus the 3s_vs_5z armD reference.

All eval points are paired by nearest t_env (tolerance 10k) so that runs with
49 vs 50 eval points are still aligned by time, not raw index.
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIN = "evaluation/win_rate"
TOL = 10_000.0

RUNS = {
    # boundary_joint new algorithm
    "boundary_3s": "logs/online_20261218_kl_boundary/3s_vs_5z_interrupted_20261218_0345/online.jsonl",
    "boundary_5m": "logs/online_20261218_kl_boundary/5m_vs_6m/online.jsonl",
    # six ablation arms on 3s_vs_5z
    "indep_uniform_3s": "checkpoints/factorial_kl_joint_3s_vs_5z/armB_kl_on_joint_off/seed1/online.jsonl",
    "indep_top2_3s": "checkpoints/joint_ablation_20261217/indep_top2_3s_vs_5z/seed1/online.jsonl",
    "joint_top2_uniform_3s": "checkpoints/joint_ablation_20261217/joint_noguide_3s_vs_5z/seed1/online.jsonl",
    "joint_q_3s": "checkpoints/joint_ablation_20261217/joint_q_3s_vs_5z/seed1/online.jsonl",
    "joint_u_3s": "checkpoints/joint_ablation_20261217/joint_u_3s_vs_5z/seed1/online.jsonl",
    "joint_qu_3s": "checkpoints/factorial_kl_joint_3s_vs_5z/armD_kl_on_joint_on/seed1/online.jsonl",
    # count controls
    "matched_count_3s": "checkpoints/joint_ablation_20261217/matched_random_count_3s_vs_5z/seed1/online.jsonl",
    "state_indep_3s": "checkpoints/joint_count_control_20261218/state_independent_count_3s_vs_5z/seed1/online.jsonl",
    "matched_count_5m": "checkpoints/joint_count_control_20261218/matched_random_count_5m_vs_6m/seed1/online.jsonl",
    "state_indep_5m": "checkpoints/joint_count_control_20261218/state_independent_count_5m_vs_6m/seed1/online.jsonl",
    # extra reference arms
    "armA_kl_off_uniform_3s": "checkpoints/factorial_kl_joint_3s_vs_5z/armA_kl_off_joint_off/seed1/online.jsonl",
    "probe_matched_5m": "checkpoints/joint_count_control_20261218/probe_matched_count_5m_vs_6m/seed1/online.jsonl",
}

EVAL_SCALARS = [
    "evaluation/win_rate",
    "evaluation/mean_episode_return",
    "evaluation/joint_action_match_rate",
    "evaluation/greedy_action_disagree_rate",
    "evaluation/q_bias",
    "evaluation/q_bias_median",
    "evaluation/q_overestimate_rate",
    "evaluation/q_kendall_tau",
    "evaluation/mean_q_tot",
]

TRAIN_SCALARS = [
    "sage/td_loss",
    "sage/protection_kl",
    "sage/protection_kl_global",
    "sage/protection_weight",
    "sage/offline_fraction",
    "sage/replay_offline_fraction",
    "grad_norm",
    "mean_chosen_q_values",
    "online_updates",
    "loss",
]

WINDOWS_1M = [
    ("0-250k", 0.0, 250_000.0),
    ("250k-500k", 250_000.0, 500_000.0),
    ("500k-750k", 500_000.0, 750_000.0),
    ("750k-1M", 750_000.0, 1_000_000.0),
]

WINDOWS_3M = [
    ("0-500k", 0.0, 500_000.0),
    ("500k-1M", 500_000.0, 1_000_000.0),
    ("1M-1.5M", 1_000_000.0, 1_500_000.0),
    ("1.5M-2M", 1_500_000.0, 2_000_000.0),
    ("2M-2.5M", 2_000_000.0, 2_500_000.0),
    ("2.5M-3M", 2_500_000.0, 3_000_000.0),
]


def load_rows(rel: str) -> List[dict]:
    path = os.path.join(ROOT, rel)
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def eval_rows(rows: List[dict]) -> List[dict]:
    out = [r for r in rows if WIN in r]
    out.sort(key=lambda r: float(r.get("t_env", 0.0)))
    return out


def train_rows(rows: List[dict]) -> List[dict]:
    out = [r for r in rows if "sage/td_loss" in r]
    out.sort(key=lambda r: float(r.get("t_env", 0.0)))
    return out


def config_dict(rows: List[dict]) -> Dict[str, object]:
    for r in rows:
        if "sage_param/explore_mode" in r or "sage_param/kl_mode" in r:
            return {k: v for k, v in r.items() if "/" in k and k.startswith(("sage_param/", "system_param/"))}
    return {}


def mean_val(rows: Sequence[dict], key: str) -> float:
    vals = [float(r[key]) for r in rows if key in r and r[key] is not None]
    return float(np.mean(vals)) if vals else float("nan")


def normalised_area(t: np.ndarray, v: np.ndarray) -> float:
    if t.size < 2:
        return float("nan")
    span = float(t[-1] - t[0])
    if span <= 0:
        return float("nan")
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapz(v, t) / span)


def explore_stats(eval_rs: List[dict], max_k: int = 5) -> Dict[str, object]:
    has_joint = any("explore/joint_steps" in r for r in eval_rs)
    prefix = "joint" if has_joint else ("agent" if any("explore/agent_steps" in r for r in eval_rs) else None)
    if prefix is None:
        return {}
    sel = [r for r in eval_rs if f"explore/{prefix}_steps" in r]

    def wsum(key: str) -> float:
        return sum(
            float(r.get(f"explore/{prefix}_steps", 0.0) or 0.0)
            * float(r.get(key, 0.0) or 0.0)
            for r in sel
        )

    steps = sum(float(r.get(f"explore/{prefix}_steps", 0.0) or 0.0) for r in sel)
    if steps <= 0:
        return {"mode": prefix}

    out: Dict[str, object] = {"mode": prefix, "decisions": steps}
    names = ["triggered", "deviated", "n_changed", "candidates", "entropy", "fallback", "uncertainty", "qtot_spread", "eligible", "greedy_hit", "agents_triggered"]
    for name in names:
        key = f"explore/{prefix}_{name}"
        if any(key in r for r in sel):
            out[name] = wsum(key) / steps
    trig = float(out.get("triggered", float("nan")))
    chg = float(out.get("n_changed", float("nan")))
    if math.isfinite(trig) and trig > 0 and math.isfinite(chg):
        out["n_changed_per_triggered"] = chg / trig
    if prefix == "joint":
        trig_mass = wsum("explore/joint_triggered")
        hist = {}
        for k in range(1, max_k + 1):
            key = f"explore/joint_n_changed_eq_{k}"
            if any(key in r for r in sel):
                mass = wsum(key)
                hist[f"k{k}"] = mass / trig_mass if trig_mass > 0 else float("nan")
        if hist:
            out["count_histogram"] = hist
    return out


def summarize_run(rel: str, tmax: float) -> Dict[str, object]:
    rows = load_rows(rel)
    ev = eval_rows(rows)
    tr = train_rows(rows)
    cfg = config_dict(rows)
    if not ev:
        return {"path": rel, "n_eval": 0, "config": cfg}
    t = np.asarray([float(r.get("t_env", 0.0)) for r in ev], dtype=np.float64)
    v = np.asarray([float(r[WIN]) for r in ev], dtype=np.float64)
    windows = WINDOWS_3M if tmax >= 2_500_000 else WINDOWS_1M
    best_i = int(v.argmax())
    out: Dict[str, object] = {
        "path": rel,
        "t_max_budget": tmax,
        "n_eval": int(t.size),
        "t_start": float(t[0]),
        "t_end": float(t[-1]),
        "last_phase": ev[-1].get("phase"),
        "config": cfg,
        "start_win": float(v[0]),
        "best_win": float(v[best_i]),
        "best_win_t": float(t[best_i]),
        "best_win_t_all": [float(t[i]) for i in range(t.size) if v[i] == v[best_i]],
        "final_win": float(v[-1]),
        "area_full": normalised_area(t, v),
        "mean_win_all": float(v.mean()),
        "eval_means": {},
        "windows": {},
        "explore_all": explore_stats(ev),
        "training": {},
    }
    for key in EVAL_SCALARS:
        label = key.replace("evaluation/", "")
        out["eval_means"][label] = {
            "all": mean_val(ev, key),
            "final": float(ev[-1].get(key, float("nan"))),
        }
    # Window summaries. Half-open [lo, hi) except last explicit final point.
    for label, lo, hi in windows:
        idx = [i for i in range(t.size) if lo <= t[i] < hi]
        ent: Dict[str, object] = {"lo": lo, "hi": hi, "n": len(idx)}
        if idx:
            ent["t_min"] = float(t[idx[0]])
            ent["t_max"] = float(t[idx[-1]])
            ent["win_mean"] = float(v[idx].mean())
            for key in EVAL_SCALARS:
                ent[key.replace("evaluation/", "")] = mean_val([ev[i] for i in idx], key)
            ent["explore"] = explore_stats([ev[i] for i in idx])
        out["windows"][label] = ent
    # Early-window diagnostics for 1M protocol (same convention as prior reports).
    early = [i for i in range(t.size) if t[i] < 250_000.0]
    if early:
        ev_early = v[early]
        peak = -float("inf")
        max_dd = 0.0
        for x in ev_early:
            peak = max(peak, float(x))
            max_dd = max(max_dd, peak - float(x))
        out["early_0_250k"] = {
            "n": len(early),
            "mean_win": float(ev_early.mean()),
            "min_win": float(ev_early.min()),
            "min_win_t": float(t[early[int(ev_early.argmin())]]),
            "drop_from_start": float(v[0] - ev_early.min()),
            "max_drawdown": float(max_dd),
            "area": normalised_area(t[early], v[early]),
        }
    # First-1M-only view for 3M runs (for cross-protocol reference).
    if t.max() > 1_200_000.0:
        idx = [i for i in range(t.size) if t[i] <= 1_000_000.0]
        if len(idx) >= 2:
            out["first_1m"] = {
                "n": len(idx),
                "t_last": float(t[idx[-1]]),
                "area": normalised_area(t[idx], v[idx]),
                "mean_win": float(v[idx].mean()),
                "best_win": float(v[idx].max()),
                "best_win_t": float(t[idx[int(v[idx].argmax())]]),
                "final_win": float(v[idx[-1]]),
                "windows": {},
            }
            for label, lo, hi in WINDOWS_1M:
                w_idx = [i for i in idx if lo <= t[i] < hi]
                if w_idx:
                    out["first_1m"]["windows"][label] = {
                        "n": len(w_idx),
                        "mean_win": float(v[w_idx].mean()),
                    }
    # Training summary.
    if tr:
        out["training"] = {
            "n_train": len(tr),
            "t_min": float(tr[0].get("t_env", 0.0)),
            "t_max": float(tr[-1].get("t_env", 0.0)),
            "means": {key.replace("sage/", ""): mean_val(tr, key) for key in TRAIN_SCALARS},
        }
    return out


def pair_evals(rows_a: List[dict], rows_b: List[dict], tol: float = TOL, method: str = "index") -> List[Tuple[int, int, float]]:
    """Pair eval rows. Same 20k-grid arms are paired by evaluation ordinal
    (the convention used by the existing reports); cross-grid boundary runs
    are paired by nearest t_env."""
    ea, eb = eval_rows(rows_a), eval_rows(rows_b)
    pairs = []
    if method == "index":
        for i in range(min(len(ea), len(eb))):
            ta = float(ea[i].get("t_env", 0.0))
            tb = float(eb[i].get("t_env", 0.0))
            pairs.append((i, i, abs(ta - tb)))
        return pairs
    # Time-based greedy monotonic pairing.
    i = j = 0
    while i < len(ea) and j < len(eb):
        ta = float(ea[i].get("t_env", 0.0))
        tb = float(eb[j].get("t_env", 0.0))
        dt = ta - tb
        if abs(dt) <= tol:
            pairs.append((i, j, abs(dt)))
            i += 1
            j += 1
        elif dt < -tol:
            i += 1
        else:
            j += 1
    return pairs


def paired_diff(rows_a: List[dict], rows_b: List[dict], key: str = WIN, method: str = "index") -> Dict[str, object]:
    ea, eb = eval_rows(rows_a), eval_rows(rows_b)
    pairs = pair_evals(rows_a, rows_b, method=method)
    if not pairs:
        return {"n_pairs": 0}
    d = []
    ts = []
    dts = []
    for i, j, dt in pairs:
        va, vb = ea[i].get(key), eb[j].get(key)
        if va is None or vb is None:
            continue
        d.append(float(va) - float(vb))
        ts.append(float(ea[i].get("t_env", 0.0)))
        dts.append(dt)
    if not d:
        return {"n_pairs": 0}
    arr = np.asarray(d, dtype=np.float64)
    tarr = np.asarray(ts, dtype=np.float64)
    m = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else float("nan")
    out: Dict[str, object] = {
        "metric": key,
        "n_pairs": int(arr.size),
        "mean_diff": m,
        "se": se,
        "t": (m / se) if math.isfinite(se) and se > 0 else float("nan"),
        "positive": int((arr > 0).sum()),
        "negative": int((arr < 0).sum()),
        "equal": int((arr == 0).sum()),
        "max_abs_t_env_mismatch": float(np.max(dts)),
        "by_window": {},
    }
    for label, lo, hi in WINDOWS_1M:
        mask = (tarr >= lo) & (tarr < hi)
        if bool(mask.any()):
            sub = arr[mask]
            sm = float(sub.mean())
            sse = float(sub.std(ddof=1) / math.sqrt(sub.size)) if sub.size > 1 else float("nan")
            out["by_window"][label] = {
                "n": int(sub.size), "mean_diff": sm, "se": sse,
                "t": (sm / sse) if math.isfinite(sse) and sse > 0 else float("nan"),
                "positive": int((sub > 0).sum()), "negative": int((sub < 0).sum()), "equal": int((sub == 0).sum()),
            }
    return out


def joint_factorial_interaction(baseline_rows, q_rows, u_rows, qu_rows, key: str = WIN) -> Dict[str, object]:
    """Per-eval interaction = QU - Q - U + baseline on common eval ordinals."""
    base = eval_rows(baseline_rows)
    q = eval_rows(q_rows)
    u = eval_rows(u_rows)
    qu = eval_rows(qu_rows)
    n = min(len(base), len(q), len(u), len(qu))
    vals = []
    ts = []
    for i in range(n):
        try:
            vb, vq, vu, vqu = float(base[i][key]), float(q[i][key]), float(u[i][key]), float(qu[i][key])
        except (KeyError, TypeError):
            continue
        vals.append(vqu - vq - vu + vb)
        ts.append(float(base[i].get("t_env", 0.0)))
    arr = np.asarray(vals, dtype=np.float64)
    tarr = np.asarray(ts, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}
    m = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else float("nan")
    out = {
        "n": int(arr.size), "mean_interaction": m, "se": se,
        "t": (m / se) if math.isfinite(se) and se > 0 else float("nan"),
        "positive": int((arr > 0).sum()), "negative": int((arr < 0).sum()), "equal": int((arr == 0).sum()),
        "by_window": {},
    }
    for label, lo, hi in WINDOWS_1M:
        mask = (tarr >= lo) & (tarr < hi)
        if bool(mask.any()):
            sub = arr[mask]
            out["by_window"][label] = {"n": int(sub.size), "mean_interaction": float(sub.mean())}
    return out


def probe_q_distribution(rel: str) -> Dict[str, object]:
    rows = load_rows(rel)
    ev = eval_rows(rows)
    sel = [r for r in ev if "explore/joint_steps" in r]
    if not sel:
        return {}
    out = {}
    # The probe writes one eval row after each 20k window; the row at t_env~20k
    # summarizes steps 0-20k, etc.
    label_list = ["0-20k", "20k-40k", "40k-60k"]
    windows = [(label_list[i], [sel[i]]) for i in range(min(len(sel), 3))]
    windows.append(("all", sel))
    for label, sub in windows:
        if not sub:
            continue
        steps = sum(float(r.get("explore/joint_steps", 0.0)) for r in sub)
        trig = sum(float(r.get("explore/joint_steps", 0.0)) * float(r.get("explore/joint_triggered", 0.0)) for r in sub)
        ent = {"trigger_rate": trig / steps if steps else float("nan")}
        for k in range(1, 6):
            mass = sum(float(r.get("explore/joint_steps", 0.0)) * float(r.get(f"explore/joint_n_changed_eq_{k}", 0.0)) for r in sub)
            ent[f"k{k}"] = mass / trig if trig > 0 else float("nan")
        out[label] = ent
    return out


def main() -> None:
    tmax = {
        "boundary_3s": 1_000_000.0,  # run stopped at 449,805; use 250k windows
        "boundary_5m": 3_000_000.0,
    }
    summaries = {}
    for name, rel in RUNS.items():
        summaries[name] = summarize_run(rel, tmax.get(name, 1_000_000.0))

    comparisons = {}
    def add_cmp(name, a, b, key=WIN):
        comparisons[name] = paired_diff(load_rows(RUNS[a]), load_rows(RUNS[b]), key=key)

    # Six-arm key comparisons on 3s_vs_5z.
    six = ["indep_uniform_3s", "indep_top2_3s", "joint_top2_uniform_3s", "joint_q_3s", "joint_u_3s", "joint_qu_3s"]
    for i, a in enumerate(six):
        for b in six[i + 1:]:
            add_cmp(f"{a}_minus_{b}", a, b)
    # Extra armD/matched comparisons on 3s.
    for a, b in [("matched_count_3s", "joint_qu_3s"), ("matched_count_3s", "joint_u_3s"),
                 ("state_indep_3s", "joint_qu_3s"), ("state_indep_3s", "matched_count_3s"),
                 ("matched_count_3s", "state_indep_3s"),
                 ("joint_u_3s", "joint_top2_uniform_3s")]:
        add_cmp(f"{a}_minus_{b}", a, b)
    # Count controls on both maps.
    add_cmp("matched_count_5m_minus_state_indep_5m", "matched_count_5m", "state_indep_5m")
    # Boundary reference comparisons (cross-grid: pair by nearest t_env).
    comparisons["boundary_5m_minus_matched_count_5m"] = paired_diff(
        load_rows(RUNS["boundary_5m"]), load_rows(RUNS["matched_count_5m"]), method="time")
    comparisons["boundary_3s_minus_joint_qu_3s"] = paired_diff(
        load_rows(RUNS["boundary_3s"]), load_rows(RUNS["joint_qu_3s"]), method="time")

    # Metric-specific comparisons for matched vs state-independent.
    metric_cmps = {}
    for map_tag in ["3s", "5m"]:
        a = f"matched_count_{map_tag}"
        b = f"state_indep_{map_tag}"
        metric_cmps[map_tag] = {}
        for key in ["evaluation/win_rate", "evaluation/mean_episode_return",
                    "evaluation/joint_action_match_rate", "evaluation/greedy_action_disagree_rate",
                    "evaluation/q_bias", "evaluation/q_kendall_tau"]:
            metric_cmps[map_tag][key] = paired_diff(load_rows(RUNS[a]), load_rows(RUNS[b]), key=key)

    # 3s matched vs armD / state-indep vs armD selected metrics.
    for a, b, tag in [("matched_count_3s", "joint_qu_3s", "matched_minus_armD_3s"),
                      ("state_indep_3s", "joint_qu_3s", "state_indep_minus_armD_3s")]:
        metric_cmps[tag] = {key: paired_diff(load_rows(RUNS[a]), load_rows(RUNS[b]), key=key)
                            for key in ["evaluation/win_rate", "evaluation/mean_episode_return",
                                        "evaluation/joint_action_match_rate", "evaluation/q_bias", "evaluation/q_kendall_tau"]}

    # 2x2 interaction for Q/U among joint arms (base = joint_top2_uniform).
    interactions = {}
    for key in ["evaluation/win_rate", "evaluation/mean_episode_return",
                "evaluation/joint_action_match_rate", "evaluation/q_bias", "evaluation/q_kendall_tau"]:
        interactions[key] = joint_factorial_interaction(
            load_rows(RUNS["joint_top2_uniform_3s"]),
            load_rows(RUNS["joint_q_3s"]),
            load_rows(RUNS["joint_u_3s"]),
            load_rows(RUNS["joint_qu_3s"]),
            key=key,
        )

    payload = {
        "note": "seed 1 descriptive summaries; paired eval points come from the same training run, not independent seeds",
        "runs": summaries,
        "paired_win_rate_diffs": comparisons,
        "metric_paired_diffs": metric_cmps,
        "joint_qu_interactions": interactions,
        "probe_matched_5m": probe_q_distribution(RUNS["probe_matched_5m"]),
    }
    outdir = os.path.join(ROOT, "logs/consolidated_analysis_20261218")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "summary.json")
    with open(outpath, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True, ensure_ascii=False)
    print(f"wrote {outpath}")

    # Compact one-row-per-run CSV for quick sorting/filtering.
    import csv
    csv_path = os.path.join(outdir, "runs_summary.csv")
    cols = [
        "run", "n_eval", "t_end", "start_win", "best_win", "best_win_t", "final_win",
        "area_full", "mean_win_all", "win_0_250k", "win_250k_500k", "win_500k_750k", "win_750k_1m",
        "mean_episode_return_all", "joint_action_match_rate_all", "greedy_action_disagree_rate_all",
        "q_bias_all", "q_kendall_tau_all", "explore_trigger_rate", "explore_changed_per_step",
        "explore_changed_per_triggered", "explore_k1", "explore_k2", "explore_k3",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for name, s in summaries.items():
            if not s.get("n_eval"):
                continue
            win = s.get("windows", {})
            if "0-250k" not in win and s.get("first_1m"):
                win = s["first_1m"].get("windows", {})
            ex = s.get("explore_all", {})
            hist = ex.get("count_histogram", {})
            em = s.get("eval_means", {})
            row = {
                "run": name,
                "n_eval": s["n_eval"],
                "t_end": round(s["t_end"]),
                "start_win": round(s["start_win"], 4),
                "best_win": round(s["best_win"], 4),
                "best_win_t": round(s["best_win_t"]),
                "final_win": round(s["final_win"], 4),
                "area_full": round(s["area_full"], 4),
                "mean_win_all": round(s["mean_win_all"], 4),
                "win_0_250k": round(win.get("0-250k", {}).get("win_mean", win.get("0-250k", {}).get("mean_win", float("nan"))), 4),
                "win_250k_500k": round(win.get("250k-500k", {}).get("win_mean", win.get("250k-500k", {}).get("mean_win", float("nan"))), 4),
                "win_500k_750k": round(win.get("500k-750k", {}).get("win_mean", win.get("500k-750k", {}).get("mean_win", float("nan"))), 4),
                "win_750k_1m": round(win.get("750k-1M", {}).get("win_mean", win.get("750k-1M", {}).get("mean_win", float("nan"))), 4),
                "mean_episode_return_all": round(em.get("mean_episode_return", {}).get("all", float("nan")), 4),
                "joint_action_match_rate_all": round(em.get("joint_action_match_rate", {}).get("all", float("nan")), 4),
                "greedy_action_disagree_rate_all": round(em.get("greedy_action_disagree_rate", {}).get("all", float("nan")), 4),
                "q_bias_all": round(em.get("q_bias", {}).get("all", float("nan")), 4),
                "q_kendall_tau_all": round(em.get("q_kendall_tau", {}).get("all", float("nan")), 4),
                "explore_trigger_rate": round(ex.get("triggered", float("nan")), 4),
                "explore_changed_per_step": round(ex.get("n_changed", float("nan")), 4),
                "explore_changed_per_triggered": round(ex.get("n_changed_per_triggered", float("nan")), 4),
                "explore_k1": round(hist.get("k1", float("nan")), 4),
                "explore_k2": round(hist.get("k2", float("nan")), 4),
                "explore_k3": round(hist.get("k3", float("nan")), 4),
            }
            w.writerow(row)
    print(f"wrote {csv_path}")

    # Compact terminal summary.
    for name in ["boundary_5m", "boundary_3s", "indep_uniform_3s", "indep_top2_3s",
                 "joint_top2_uniform_3s", "joint_q_3s", "joint_u_3s", "joint_qu_3s",
                 "matched_count_3s", "state_indep_3s", "matched_count_5m", "state_indep_5m"]:
        s = summaries[name]
        print(f"{name:24s} n={s['n_eval']:3d} t_end={s['t_end']:.0f} start={s['start_win']:.4f} "
              f"best={s['best_win']:.4f}@{s['best_win_t']:.0f} final={s['final_win']:.4f} "
              f"area={s['area_full']:.4f} mean={s['mean_win_all']:.4f}")
    print("--- paired win-rate diffs (selected) ---")
    for k in ["matched_count_5m_minus_state_indep_5m", "matched_count_3s_minus_state_indep_3s",
              "joint_top2_uniform_3s_minus_joint_qu_3s", "joint_top2_uniform_3s_minus_joint_q_3s",
              "joint_top2_uniform_3s_minus_joint_u_3s", "indep_uniform_3s_minus_indep_top2_3s",
              "indep_top2_3s_minus_joint_top2_uniform_3s", "matched_count_3s_minus_joint_qu_3s",
              "boundary_5m_minus_matched_count_5m", "boundary_3s_minus_joint_qu_3s"]:
        r = comparisons[k]
        print(f"{k:50s} n={r.get('n_pairs')} mean={r.get('mean_diff', float('nan')):+.4f} "
              f"SE={r.get('se', float('nan')):.4f} t={r.get('t', float('nan')):+.2f} "
              f"{r.get('positive')}/{r.get('negative')}/{r.get('equal')}")
    print("--- interaction QU - Q - U + base ---")
    for key, r in interactions.items():
        print(f"{key:45s} n={r.get('n')} mean={r.get('mean_interaction', float('nan')):+.4f} "
              f"SE={r.get('se', float('nan')):.4f} t={r.get('t', float('nan')):+.2f} "
              f"{r.get('positive')}/{r.get('negative')}/{r.get('equal')}")


if __name__ == "__main__":
    main()
