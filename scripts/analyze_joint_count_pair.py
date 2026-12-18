#!/usr/bin/env python3
"""Single-seed paired comparison of matched_random_count vs state_independent_count.

Works for 3s_vs_5z (1M protocol) and 5m_vs_6m (1M protocol).  All eval points
are paired by evaluation index with a t_env tolerance.  The comparison is
descriptive: both runs use seed 1, so evaluation points are not independent
training seeds.
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Dict, List

import numpy as np

WIN = "evaluation/win_rate"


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


def explore_summary(rows: List[dict], lo: float, hi: float, max_k: int) -> Dict[str, object]:
    selected = []
    for r in rows:
        if "explore/joint_steps" not in r:
            continue
        t = float(r.get("t_env", 0.0))
        if t < lo or t >= hi:
            continue
        selected.append(r)
    if not selected:
        return {}
    steps = sum(float(r.get("explore/joint_steps", 0.0) or 0.0) for r in selected)
    if steps <= 0.0:
        return {}
    trig_mass = sum(
        float(r.get("explore/joint_steps", 0.0) or 0.0)
        * float(r.get("explore/joint_triggered", 0.0) or 0.0)
        for r in selected
    )
    chg_mass = sum(
        float(r.get("explore/joint_steps", 0.0) or 0.0)
        * float(r.get("explore/joint_n_changed", 0.0) or 0.0)
        for r in selected
    )
    key_mass = 0.0
    for r in selected:
        key_mass += float(r.get("explore/joint_steps", 0.0) or 0.0) * float(
            r.get("explore/joint_triggered", 0.0) or 0.0
        )
    hist = {}
    for k in range(1, max_k + 1):
        key = f"explore/joint_n_changed_eq_{k}"
        mass = sum(
            float(r.get("explore/joint_steps", 0.0) or 0.0)
            * float(r.get(key, 0.0) or 0.0)
            for r in selected
        )
        hist[f"k{k}"] = (mass / trig_mass) if trig_mass > 0 else float("nan")
    # Candidate statistics
    def weighted(key: str) -> float:
        return sum(
            float(r.get("explore/joint_steps", 0.0) or 0.0)
            * float(r.get(key, 0.0) or 0.0)
            for r in selected
        ) / steps

    return {
        "decisions": steps,
        "trigger_rate": trig_mass / steps,
        "changed_per_step": chg_mass / steps,
        "changed_per_triggered": (chg_mass / trig_mass) if trig_mass > 0 else float("nan"),
        "n_changed_conditional": hist,
        "candidates_per_step": weighted("explore/joint_candidates"),
        "entropy_per_step": weighted("explore/joint_entropy"),
        "fallback_per_step": weighted("explore/joint_fallback"),
    }


def arm_summary(rows: List[dict], tmax: float, max_k: int) -> Dict[str, object]:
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
    n_win = int(round(tmax / 250_000.0))
    for i in range(n_win):
        lo, hi = float(i * 250_000), float((i + 1) * 250_000 + (1.0 if i == n_win - 1 else 0.0))
        label = f"{int(lo/1000)}k-{int((hi)/1000)}k"
        mask = (t >= lo) & (t < hi)
        out[f"mean_win_{label}"] = float(v[mask].mean()) if bool(mask.any()) else float("nan")
        out[f"n_eval_{label}"] = int(mask.sum())
        ex = explore_summary(rows, lo, float((i + 1) * 250_000), max_k)
        if i == n_win - 1:
            ex = explore_summary(rows, lo, 10**18, max_k)
        out[f"explore_{label}"] = ex
    out["explore_all"] = explore_summary(rows, 0.0, 10**18, max_k)
    return out


def paired_diff(rows_a: List[dict], rows_b: List[dict]) -> Dict[str, object]:
    ev_a, ev_b = eval_rows(rows_a), eval_rows(rows_b)
    n = min(len(ev_a), len(ev_b))
    diffs: List[float] = []
    ts: List[float] = []
    t_diffs: List[float] = []
    for i in range(n):
        ta, tb = float(ev_a[i].get("t_env", 0.0)), float(ev_b[i].get("t_env", 0.0))
        if abs(ta - tb) > 20_000.0:
            continue
        diffs.append(float(ev_a[i][WIN]) - float(ev_b[i][WIN]))
        ts.append(ta)
        t_diffs.append(ta - tb)
    if not diffs:
        return {"n_pairs": 0}
    arr = np.asarray(diffs, dtype=np.float64)
    tarr = np.asarray(ts, dtype=np.float64)
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else float("nan")
    result = {
        "n_pairs": int(arr.size),
        "mean_win_diff": mean,
        "se_eval_points_descriptive": se,
        "t_eval_points_descriptive": (mean / se) if math.isfinite(se) and se > 0 else float("nan"),
        "positive_points": int((arr > 0).sum()),
        "negative_points": int((arr < 0).sum()),
        "zero_points": int((arr == 0).sum()),
        "max_abs_t_env_mismatch": float(np.max(np.abs(t_diffs))),
    }
    windows = {}
    n_win = int(round((max(tarr.max(), 1.0)) / 250_000.0)) or 1
    for i in range(n_win):
        lo, hi = i * 250_000.0, (i + 1) * 250_000.0 + 1.0
        mask = (tarr >= lo) & (tarr < hi)
        if mask.any():
            sub = arr[mask]
            sub_mean = float(sub.mean())
            sub_se = float(sub.std(ddof=1) / math.sqrt(sub.size)) if sub.size > 1 else float("nan")
            windows[f"{int(lo/1000)}k-{int((hi + (0 if i < n_win - 1 else -1))/1000)}k"] = {
                "n": int(sub.size),
                "mean_win_diff": sub_mean,
                "se": sub_se,
                "t": (sub_mean / sub_se) if math.isfinite(sub_se) and sub_se > 0 else float("nan"),
                "pos": int((sub > 0).sum()),
                "neg": int((sub < 0).sum()),
                "zero": int((sub == 0).sum()),
            }
    result["by_window"] = windows
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matched", required=True)
    ap.add_argument("--state-ind", required=True)
    ap.add_argument("--name-matched", default="matched_random_count")
    ap.add_argument("--name-state-ind", default="state_independent_count")
    ap.add_argument("--tmax", type=float, default=1_000_000.0)
    ap.add_argument("--max-k", type=int, default=5)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    arms = {
        args.name_matched: load_rows(args.matched),
        args.name_state_ind: load_rows(args.state_ind),
    }
    summaries = {name: arm_summary(rows, args.tmax, args.max_k) for name, rows in arms.items()}
    a, b = args.name_matched, args.name_state_ind
    pair = {
        f"{a}_minus_{b}": paired_diff(arms[a], arms[b]),
        f"{b}_minus_{a}": paired_diff(arms[b], arms[a]),
    }
    payload = {"paths": {"matched": args.matched, "state_ind": args.state_ind},
               "arms": summaries, "paired_eval_diffs": pair,
               "note": "single seed 1 descriptive comparison; eval points are not independent seeds"}

    for name, s in summaries.items():
        if s.get("n_eval", 0) == 0:
            print(f"{name}: no eval rows")
            continue
        print(f"=== {name} ===")
        print(f"n_eval={s['n_eval']} t_end={s['t_end']:.0f} area_full={s['area_full']:.4f} "
              f"mean={s['mean_win_all']:.4f} final={s['final_win']:.4f} "
              f"best={s['best_win']:.4f}@{s['best_win_t']:.0f} start={s['start_win']:.4f}")
        win_labels = [k.replace("mean_win_", "") for k in s if k.startswith("mean_win_") and k != "mean_win_all"]
        print("windows: " + ", ".join(f"{w}={s['mean_win_'+w]:.4f}(n={s.get('n_eval_'+w)})" for w in win_labels))
        ex = s.get("explore_all", {})
        if ex:
            print(f"explore: trigger={ex['trigger_rate']:.4f} changed/step={ex['changed_per_step']:.4f} "
                  f"changed/trig={ex['changed_per_triggered']:.4f} cand/step={ex['candidates_per_step']:.4f} "
                  f"entropy/step={ex['entropy_per_step']:.4f} fallback={ex['fallback_per_step']:.4f}")
            print("  hist: " + ", ".join(f"{k}={v:.4f}" for k, v in ex["n_changed_conditional"].items()))
        for k in win_labels:
            exw = s.get("explore_" + k) or {}
            if exw:
                print(f"  [{k}] trigger={exw['trigger_rate']:.4f} changed/trig={exw['changed_per_triggered']:.4f} "
                      + " ".join(f"{kk}={vv:.4f}" for kk, vv in exw["n_changed_conditional"].items()))
    for key, res in pair.items():
        if res.get("n_pairs", 0) == 0:
            print(f"{key}: no pairs")
            continue
        print(f"=== {key} === n={res['n_pairs']} mean={res['mean_win_diff']:+.4f} "
              f"SE={res['se_eval_points_descriptive']:.4f} t={res['t_eval_points_descriptive']:+.2f} "
              f"pos/neg/zero={res['positive_points']}/{res['negative_points']}/{res['zero_points']}")
        for w, r in res.get("by_window", {}).items():
            print(f"  {w}: n={r['n']} mean={r['mean_win_diff']:+.4f} SE={r['se']:.4f} t={r['t']:+.2f} "
                  f"pos/neg/zero={r['pos']}/{r['neg']}/{r['zero']}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
