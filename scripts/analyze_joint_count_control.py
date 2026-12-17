#!/usr/bin/env python3
"""Single-seed comparison: state_independent_count vs matched_random_count.

Also includes the completed armD (full joint Boltzmann + global KL) run as the
third point of the seed-1 gradient.  All runs are seed 1, 3s_vs_5z, 1M steps,
eval_env_seed=424242.  The comparison is descriptive for a single training
seed; evaluation points come from the same training run and are not treated as
independent seeds.
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

WIN = "evaluation/win_rate"
WINDOWS = [
    ("0-250k", 0.0, 250_000.0),
    ("250k-500k", 250_000.0, 500_000.0),
    ("500k-750k", 500_000.0, 750_000.0),
    ("750k-1M", 750_000.0, 1_000_001.0),
]
TARGET_SCHEDULE = {
    "0-250k": (0.8371, 0.1475, 0.0154),
    "250k-500k": (0.8227, 0.1609, 0.0164),
    "500k-750k": (0.7662, 0.2105, 0.0233),
    "750k-1M": (0.7401, 0.2294, 0.0305),
}
DEFAULT_ARMS = {
    "matched_random_count": "checkpoints/joint_ablation_20261217/matched_random_count_3s_vs_5z/seed1/online.jsonl",
    "state_independent_count": "checkpoints/joint_count_control_20261218/state_independent_count_3s_vs_5z/seed1/online.jsonl",
    "armD": "checkpoints/factorial_kl_joint_3s_vs_5z/armD_kl_on_joint_on/seed1/online.jsonl",
}


def load_rows(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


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


def in_window(t: float, lo: float, hi: float) -> bool:
    return float(lo) <= float(t) < float(hi)


def explore_summary(rows: List[dict], lo: Optional[float] = None, hi: Optional[float] = None) -> Dict[str, object]:
    selected = []
    for r in rows:
        if "explore/joint_steps" not in r:
            continue
        t = float(r.get("t_env", 0.0))
        if lo is not None and t < lo:
            continue
        if hi is not None and t >= hi:
            continue
        selected.append(r)
    if not selected:
        return {}
    steps = sum(float(r.get("explore/joint_steps", 0.0)) for r in selected)
    if steps <= 0.0:
        return {}
    trig_mass = sum(float(r.get("explore/joint_steps", 0.0)) * float(r.get("explore/joint_triggered", 0.0)) for r in selected)
    chg_mass = sum(float(r.get("explore/joint_steps", 0.0)) * float(r.get("explore/joint_n_changed", 0.0)) for r in selected)
    hist = {}
    for k in (1, 2, 3):
        key = f"explore/joint_n_changed_eq_{k}"
        mass = sum(float(r.get("explore/joint_steps", 0.0)) * float(r.get(key, 0.0)) for r in selected)
        hist[f"k{k}"] = (mass / trig_mass) if trig_mass > 0 else float("nan")
    return {
        "decisions": steps,
        "trigger_rate": trig_mass / steps,
        "changed_per_step": chg_mass / steps,
        "changed_per_triggered": (chg_mass / trig_mass) if trig_mass > 0 else float("nan"),
        "n_changed_conditional": hist,
    }


def arm_summary(rows: List[dict]) -> Dict[str, object]:
    ev = eval_rows(rows)
    if not ev:
        return {"n_eval": 0}
    t = np.asarray([float(r.get("t_env", 0.0)) for r in ev], dtype=np.float64)
    v = np.asarray([float(r[WIN]) for r in ev], dtype=np.float64)
    out: Dict[str, object] = {
        "n_eval": int(t.size),
        "t_end": float(t[-1]),
        "start_win": float(v[0]),
        "best_win": float(v.max()),
        "best_win_t": float(t[int(v.argmax())]),
        "final_win": float(v[-1]),
        "area_full": normalised_area(t, v),
        "mean_win_all": float(v.mean()),
    }
    for label, lo, hi in WINDOWS:
        mask = np.asarray([in_window(x, lo, hi) for x in t], dtype=bool)
        out[f"mean_win_{label}"] = float(v[mask].mean()) if bool(mask.any()) else float("nan")
        out[f"explore_{label}"] = explore_summary(rows, lo, hi)
    out["explore_all"] = explore_summary(rows)
    return out


def paired_diff(rows_a: List[dict], rows_b: List[dict]) -> Dict[str, object]:
    ev_a, ev_b = eval_rows(rows_a), eval_rows(rows_b)
    n = min(len(ev_a), len(ev_b))
    diffs: List[float] = []
    t_diffs: List[float] = []
    for i in range(n):
        ta, tb = float(ev_a[i].get("t_env", 0.0)), float(ev_b[i].get("t_env", 0.0))
        if abs(ta - tb) > 20_000.0:
            continue
        diffs.append(float(ev_a[i][WIN]) - float(ev_b[i][WIN]))
        t_diffs.append(ta - tb)
    if not diffs:
        return {"n_pairs": 0}
    arr = np.asarray(diffs, dtype=np.float64)
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else float("nan")
    return {
        "n_pairs": int(arr.size),
        "mean_win_diff": mean,
        "se_eval_points_descriptive": se,
        "t_eval_points_descriptive": (mean / se) if math.isfinite(se) and se > 0 else float("nan"),
        "positive_points": int((arr > 0).sum()),
        "negative_points": int((arr < 0).sum()),
        "zero_points": int((arr == 0).sum()),
        "max_abs_t_env_mismatch": float(np.max(np.abs(t_diffs))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matched", default=DEFAULT_ARMS["matched_random_count"])
    parser.add_argument("--state-ind", default=DEFAULT_ARMS["state_independent_count"])
    parser.add_argument("--armd", default=DEFAULT_ARMS["armD"])
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    data = {}
    for name, path in (
        ("matched_random_count", args.matched),
        ("state_independent_count", args.state_ind),
        ("armD", args.armd),
    ):
        rows = load_rows(path)
        data[name] = {"path": path, "rows": rows, "summary": arm_summary(rows)}
        print(f"[loaded] {name}: {data[name]['summary'].get('n_eval', 0)} eval rows from {path}")

    print("\n=== single-seed arm summaries ===")
    for name in ("matched_random_count", "state_independent_count", "armD"):
        s = data[name]["summary"]
        if s.get("n_eval", 0) == 0:
            print(f"{name}: no eval rows")
            continue
        print(
            f"{name}: n_eval={s['n_eval']} t_end={s['t_end']:.0f} "
            f"area_full={s['area_full']:.4f} mean={s['mean_win_all']:.4f} "
            f"final={s['final_win']:.4f} best={s['best_win']:.4f}@{s['best_win_t']:.0f} "
            f"windows=[0-250k {s['mean_win_0-250k']:.4f}, 250-500k {s['mean_win_250k-500k']:.4f}, "
            f"500-750k {s['mean_win_500k-750k']:.4f}, 750k-1M {s['mean_win_750k-1M']:.4f}]"
        )
        ex = s.get("explore_all", {})
        if ex:
            print(
                f"  explore: trigger={ex['trigger_rate']:.4f} "
                f"changed/step={ex['changed_per_step']:.4f} "
                f"changed/triggered={ex['changed_per_triggered']:.4f} "
                f"hist={ {k: round(v, 4) for k, v in ex['n_changed_conditional'].items()} }"
            )

    print("\n=== conditional changed-count distribution by window ===")
    for name in ("matched_random_count", "state_independent_count"):
        s = data[name]["summary"]
        if s.get("n_eval", 0) == 0:
            continue
        print(name)
        for label, _, _ in WINDOWS:
            ex = (s.get(f"explore_{label}") or {})
            if not ex:
                print(f"  {label}: (no explore rows yet)")
                continue
            hist = ex["n_changed_conditional"]
            target = TARGET_SCHEDULE[label]
            print(
                f"  {label}: trigger={ex['trigger_rate']:.4f} "
                f"cond_mean={ex['changed_per_triggered']:.4f} "
                f"k1={hist['k1']:.4f} (target {target[0]:.4f}) "
                f"k2={hist['k2']:.4f} (target {target[1]:.4f}) "
                f"k3={hist['k3']:.4f} (target {target[2]:.4f})"
            )

    print("\n=== paired eval-point differences (descriptive, same seed 1 training) ===")
    comparisons = [
        ("matched_random_count", "state_independent_count"),
        ("matched_random_count", "armD"),
        ("state_independent_count", "armD"),
    ]
    pair_out = {}
    for a, b in comparisons:
        res = paired_diff(data[a]["rows"], data[b]["rows"])
        pair_out[f"{a}_minus_{b}"] = res
        if res.get("n_pairs", 0) == 0:
            print(f"{a} - {b}: no paired eval rows yet")
            continue
        print(
            f"{a} - {b}: n={res['n_pairs']} mean_diff={res['mean_win_diff']:+.4f} "
            f"SE={res['se_eval_points_descriptive']:.4f} "
            f"t={res['t_eval_points_descriptive']:+.2f} "
            f"pos/neg={res['positive_points']}/{res['negative_points']}"
        )
    print("\nNote: single seed (seed 1) descriptive comparison; eval-point SE/t are not seed-level inference.")

    if args.out:
        payload = {
            "arms": {name: data[name]["summary"] for name in data},
            "paired_eval_diffs": pair_out,
            "note": "single seed 1 descriptive comparison; eval points are not independent seeds",
        }
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
