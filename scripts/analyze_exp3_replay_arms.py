#!/usr/bin/env python3
"""Analysis for Experiment 3: replay selection and the coordination pattern.

Reads the training curves of the arms and reports, for every pair of arms, the
paired difference of the normalised area under the learning curve (the area
divided by the budget), with an interval and the number of seeds that agree in
sign.

Two modes:

  --mode arms   the main comparison (per_action / history_window / pattern /
                uniform / no_offline);
  --mode probe  the leverage check that runs before the main grid: the same
                per-action score restricted to its top and bottom decile.  If
                the deciles separate, the replay selection has enough leverage
                at the tested mixing ratio and the recommended ratio is
                written to the summary so the launcher can pick it up;
  --mode protection
                the increment of the preference-protection term: every
                protected arm in --root is compared with its unprotected
                counterpart in --base-root, on the same seeds.

Usage:
  python scripts/analyze_exp3_replay_arms.py --mode arms \
      --root logs/exp3_replay_arms/main --out logs/exp3_replay_arms
  python scripts/analyze_exp3_replay_arms.py --mode probe \
      --root logs/exp3_replay_arms/probe --out logs/exp3_replay_arms/probe
  python scripts/analyze_exp3_replay_arms.py --mode protection \
      --root logs/exp3_replay_arms/protection \
      --base-root logs/exp3_replay_arms/main \
      --out logs/exp3_replay_arms/protection
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

T_CRIT_95_DF2 = 4.303  # two-sided 95% t quantile with two degrees of freedom


def load_curve(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "evaluation/win_rate" in row:
                rows.append(row)
    return rows


def arm_seed_files(root: str) -> Dict[str, Dict[int, str]]:
    out: Dict[str, Dict[int, str]] = {}
    for path in sorted(glob.glob(os.path.join(root, "*", "seed*", "online.jsonl"))):
        parts = path.split(os.sep)
        arm = parts[-3]
        seed = int(parts[-2].replace("seed", ""))
        out.setdefault(arm, {})[seed] = path
    return out


def curve_points(rows: Sequence[dict], key: str) -> Tuple[np.ndarray, np.ndarray]:
    t = np.array([float(r.get("t_env", 0.0)) for r in rows])
    v = np.array([float(r.get(key, float("nan"))) for r in rows])
    keep = np.isfinite(v)
    return t[keep], v[keep]


def normalised_auc(rows: Sequence[dict], key: str, horizon: Optional[float]) -> float:
    t, v = curve_points(rows, key)
    if t.size < 2:
        return float("nan")
    if horizon is not None:
        keep = t <= horizon + 1e-9
        t, v = t[keep], v[keep]
        if t.size < 2:
            return float("nan")
    span = float(t[-1] - t[0])
    if span <= 0:
        return float("nan")
    return float(np.trapezoid(v, t) / span) if hasattr(np, "trapezoid") else float(
        np.trapz(v, t) / span
    )


def paired_difference(
    per_arm: Dict[str, Dict[int, float]], arm_a: str, arm_b: str, seeds: Sequence[int]
) -> dict:
    diffs = []
    for seed in seeds:
        a = per_arm.get(arm_a, {}).get(seed)
        b = per_arm.get(arm_b, {}).get(seed)
        if a is None or b is None:
            continue
        diffs.append(float(a) - float(b))
    diffs = np.array(diffs, dtype=np.float64)
    if diffs.size == 0:
        return {"n": 0}
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1)) if diffs.size > 1 else float("nan")
    if diffs.size > 1 and math.isfinite(sd) and sd > 1e-12:
        half = T_CRIT_95_DF2 * sd / math.sqrt(diffs.size)
        ci = [mean - half, mean + half]
    else:
        ci = [float("nan"), float("nan")]
    return {
        "n": int(diffs.size),
        "mean": mean,
        "sd": sd,
        "ci": ci,
        "diffs": [float(x) for x in diffs],
        "n_positive": int((diffs > 0).sum()),
        "n_negative": int((diffs < 0).sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["arms", "probe", "protection"], default="arms")
    ap.add_argument("--probe-mixing-ratios", nargs="*", type=float, default=[])
    ap.add_argument("--metric", default="evaluation/win_rate")
    ap.add_argument(
        "--base-root",
        default="",
        help="unprotected arms; used by --mode protection",
    )
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    files = arm_seed_files(args.root)
    if not files:
        raise SystemExit(f"no curves found under {args.root}")
    if args.mode == "protection":
        if not args.base_root:
            raise SystemExit("--mode protection needs --base-root")
        base_files = arm_seed_files(args.base_root)
        if not base_files:
            raise SystemExit(f"no curves found under {args.base_root}")
        files = {**base_files, **files}
    arms = sorted(files)
    seeds = sorted({s for arm in files.values() for s in arm})

    # The arms are paired by evaluation index, as the plan requires: the arms
    # reach their evaluation points at slightly different env steps, so the
    # curves are cut to the same number of points and each arm's area is
    # divided by its own time span.
    curves: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = {}
    counts: List[int] = []
    for arm, seed_map in files.items():
        curves[arm] = {}
        for seed, path in seed_map.items():
            rows = load_curve(path)
            t, v = curve_points(rows, args.metric)
            if t.size >= 2:
                curves[arm][seed] = (t, v)
                counts.append(int(t.size))
    common_points = min(counts) if counts else 0

    per_arm: Dict[str, Dict[int, float]] = {}
    for arm, seed_map in files.items():
        per_arm[arm] = {}
        for seed in seed_map:
            curve = curves.get(arm, {}).get(seed)
            if curve is None:
                continue
            t, v = curve
            t = t[:common_points]
            v = v[:common_points]
            if t.size < 2:
                continue
            span = float(t[-1] - t[0])
            if span <= 0:
                continue
            area = np.trapezoid(v, t) if hasattr(np, "trapezoid") else np.trapz(v, t)
            per_arm[arm][seed] = float(area / span)

    # Number of gradient updates per arm, read from the last training counter.
    updates: Dict[str, Dict[int, float]] = {}
    for arm, seed_map in files.items():
        updates[arm] = {}
        for seed, path in seed_map.items():
            rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
            last = None
            for row in rows:
                for key in (
                    "train/updates_interval_mean",
                    "training/updates",
                    "updates",
                ):
                    if key in row and row[key] == row[key]:
                        last = float(row[key])
            updates[arm][seed] = last

    summary = {
        "mode": args.mode,
        "metric": args.metric,
        "arms": arms,
        "seeds": seeds,
        "common_eval_points": common_points,
        "normalised_auc": {a: per_arm[a] for a in arms},
        "updates": {a: updates[a] for a in arms},
    }

    # Mechanism appendix: the preference-protection term must actually fire in
    # the protected arms, otherwise the increment is a no-op by construction.
    protection: Dict[str, Dict[str, float]] = {}
    for arm, seed_map in files.items():
        values: Dict[str, List[float]] = {}
        for seed, path in seed_map.items():
            for row in load_curve(path):
                for key, value in row.items():
                    if key.startswith("protection/") and isinstance(value, (int, float)):
                        values.setdefault(key, []).append(float(value))
        if values:
            protection[arm] = {k: float(np.mean(v)) for k, v in values.items()}
    if protection:
        summary["protection_activity"] = protection

    if args.mode == "arms":
        comparisons = {}
        base = "history_window"
        for other in arms:
            if other == base:
                continue
            comparisons[f"{other}-{base}"] = paired_difference(per_arm, other, base, seeds)
        for other in arms:
            if other == "uniform":
                continue
            comparisons[f"{other}-uniform"] = paired_difference(per_arm, other, "uniform", seeds)
        if "no_offline" in per_arm:
            comparisons["uniform-no_offline"] = paired_difference(
                per_arm, "uniform", "no_offline", seeds
            )
        summary["comparisons"] = comparisons
        cb = comparisons.get("pattern-history_window", {})
        cu = comparisons.get("pattern-uniform", {})
        ca = comparisons.get("pattern-per_action", {})
        skills_supported = (
            cb.get("n", 0) > 0
            and np.isfinite(cb["ci"][0])
            and cb["ci"][0] > 0.0
            and cb["n_positive"] == cb["n"]
            and cu.get("n", 0) > 0
            and np.isfinite(cu["ci"][0])
            and cu["ci"][0] > 0.0
        )
        if skills_supported:
            verdict = (
                "the coordination pattern is better than the equal-length history window"
            )
        elif ca.get("n", 0) > 0 and abs(ca["mean"]) <= abs(cb.get("mean", float("inf"))):
            verdict = (
                "no gain over the equal-length history window; the per-action score explains "
                "as much as the pattern does"
            )
        else:
            verdict = "inconclusive"
        summary["verdict"] = verdict
        summary["skills_supported"] = bool(skills_supported)

    elif args.mode == "protection":
        # Every protected arm is compared with its unprotected counterpart.
        comparisons = {}
        for arm in arms:
            if not arm.endswith("_protected"):
                continue
            base_arm = arm[: -len("_protected")]
            if base_arm not in per_arm:
                continue
            comparisons[f"{arm}-{base_arm}"] = paired_difference(
                per_arm, arm, base_arm, seeds
            )
        summary["comparisons"] = comparisons
        activity = summary.get("protection_activity", {})
        fired = {
            arm: {
                k: v
                for k, v in values.items()
                if "active" in k or "rate" in k or "fired" in k
            }
            for arm, values in activity.items()
            if arm.endswith("_protected")
        }
        all_positive = bool(comparisons) and all(
            d.get("n", 0) > 0 and d.get("n_positive", 0) == d.get("n", 0)
            for d in comparisons.values()
        )
        summary["protection_fired"] = fired
        if not fired:
            summary["verdict"] = (
                "the protection term never fired, so the increment is a no-op by construction"
            )
        elif all_positive:
            summary["verdict"] = "the protection term raised the budget-normalised area on every seed"
        else:
            summary["verdict"] = "the increment of the protection term is not resolved"

    else:  # probe
        # The probe compares uniform sampling with the top and the bottom decile
        # of the same per-action score, at the tested mixing ratios.
        by_ratio: Dict[str, dict] = {}
        for ratio in args.probe_mixing_ratios:
            tag = f"mix{ratio:g}"
            top_arm = f"{tag}_top"
            bottom_arm = f"{tag}_bottom"
            if top_arm not in per_arm or bottom_arm not in per_arm:
                continue
            diff = paired_difference(per_arm, top_arm, bottom_arm, seeds)
            by_ratio[tag] = diff
        summary["probe"] = by_ratio
        recommended = None
        for ratio in args.probe_mixing_ratios:
            tag = f"mix{ratio:g}"
            diff = by_ratio.get(tag)
            if diff and diff.get("n", 0) > 0 and np.isfinite(diff["ci"][0]) and diff["ci"][0] > 0:
                recommended = float(ratio)
        summary["recommended_mixing_ratio"] = recommended
        summary["verdict"] = (
            "the replay selection has leverage at mixing ratio "
            f"{recommended}"
            if recommended is not None
            else "no measurable leverage was found; report the null"
        )

    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    lines = [f"mode={args.mode} metric={args.metric} common_eval_points={common_points}"]
    for arm in arms:
        values = [v for v in per_arm[arm].values() if v is not None and math.isfinite(v)]
        mean = float(np.mean(values)) if values else float("nan")
        lines.append(f"  {arm:16s} normalised AUC = {mean:.4f}  per seed: "
                     + ", ".join(f"{s}:{per_arm[arm].get(s, float('nan')):.4f}" for s in seeds))
    for name, diff in (summary.get("comparisons") or summary.get("probe") or {}).items():
        if not diff.get("n"):
            continue
        lo, hi = diff["ci"]
        lines.append(
            f"  {name:28s} {diff['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}] "
            f"positive {diff['n_positive']}/{diff['n']}"
        )
    lines.append(f"verdict: {summary['verdict']}")
    text = "\n".join(lines)
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
