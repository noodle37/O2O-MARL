#!/usr/bin/env python3
"""Auxiliary readings for Experiment 3.

The main analysis (``scripts/analyze_exp3_replay_arms.py``) reports the
budget-normalised area of the learning curve.  This script adds the auxiliary
readings that the plan lists for the same curves: the endpoint values, the area
over the first million environment steps, the slope of the curve, and the
mechanism numbers that describe how the offline fragments were picked.

It reads the same curves and the same weight files, and writes
``aux_metrics.json`` and ``aux_metrics.txt``.

Usage:
  python scripts/analyze_exp3_aux_metrics.py \
      --root logs/exp3_replay_arms/main \
      --weights logs/exp3_replay_arms/weights \
      --out logs/exp3_replay_arms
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
WIN = "evaluation/win_rate"
RET = "evaluation/mean_episode_return"


def load_curve(path: str) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if WIN in row:
                rows.append(row)
    return rows


def arm_seed_files(root: str) -> Dict[str, Dict[int, str]]:
    out: Dict[str, Dict[int, str]] = {}
    for path in sorted(glob.glob(os.path.join(root, "*", "seed*", "online.jsonl"))):
        parts = path.split(os.sep)
        out.setdefault(parts[-3], {})[int(parts[-2].replace("seed", ""))] = path
    return out


def normalised_area(t: np.ndarray, v: np.ndarray) -> float:
    if t.size < 2:
        return float("nan")
    span = float(t[-1] - t[0])
    if span <= 0:
        return float("nan")
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapz(v, t) / span)


def slope_per_million(t: np.ndarray, v: np.ndarray) -> float:
    if t.size < 2:
        return float("nan")
    coef = np.polyfit(t / 1e6, v, 1)
    return float(coef[0])


def paired(pa: Dict[int, float], pb: Dict[int, float]) -> dict:
    """Paired difference a - b over the seeds that both dicts contain."""
    seeds = sorted(set(pa) & set(pb))
    diffs = []
    for seed in seeds:
        va, vb = pa[seed], pb[seed]
        if math.isfinite(va) and math.isfinite(vb):
            diffs.append(float(va) - float(vb))
    diffs = np.asarray(diffs, dtype=np.float64)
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


# --------------------------------------------------------------------------- #
# Mechanism: what the weight vectors do to the offline fragment pool.
# --------------------------------------------------------------------------- #
def gini(w: np.ndarray) -> float:
    x = np.sort(np.asarray(w, dtype=np.float64))
    n = x.size
    if n == 0:
        return float("nan")
    total = float(x.sum())
    if total <= 0:
        return float("nan")
    index = np.arange(1, n + 1)
    return float((2.0 * float((index * x).sum())) / (n * total) - (n + 1.0) / n)


def reach(w: np.ndarray, n_draws: int, draw_size: int) -> dict:
    """Expected use of the fragment pool under weighted sampling without replacement.

    ``p`` is the probability that a fragment enters one draw, the draw size
    being ``draw_size`` fragments out of the pool.  The probability that a
    fragment is never used over ``n_draws`` draws is approximated by
    ``(1 - p) ** (n_draws * draw_size)``.
    """
    w = np.asarray(w, dtype=np.float64)
    total = float(w.sum())
    if total <= 0:
        return {}
    p = w / total
    never = (1.0 - p) ** float(n_draws * draw_size)
    used_once = np.clip(1.0 - never, 0.0, 1.0)
    return {
        "n_fragments": int(w.size),
        "weight_min": float(w.min()),
        "weight_max": float(w.max()),
        "weight_mean": float(w.mean()),
        "weight_std": float(w.std()),
        "top10_share": float(np.sort(p)[::-1][: int(0.1 * p.size)].sum()),
        "gini": gini(w),
        "effective_n": float(1.0 / float((p ** 2).sum())),
        "expected_never_used": float(never.mean()),
        "expected_used": float(used_once.mean()),
    }


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = math.sqrt(float((ra ** 2).sum()) * float((rb ** 2).sum()))
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--protection-root", default="")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    files = arm_seed_files(args.root)
    if not files:
        raise SystemExit(f"no curves found under {args.root}")

    curves: Dict[str, Dict[int, dict]] = {}
    counts: List[int] = []
    for arm, seed_map in files.items():
        curves[arm] = {}
        for seed, path in seed_map.items():
            rows = load_curve(path)
            if len(rows) < 2:
                continue
            t = np.array([float(r["t_env"]) for r in rows])
            win = np.array([float(r[WIN]) for r in rows])
            ret = np.array([float(r[RET]) for r in rows])
            match = np.array([float(r.get("evaluation/joint_action_match_rate", float("nan")))
                              for r in rows])
            updates = None
            for row in rows:
                if "train/updates_interval_mean" in row:
                    updates = float(row["train/updates_interval_mean"])
            curves[arm][seed] = {
                "t": t, "win": win, "ret": ret, "match": match,
                "n_points": int(t.size), "t_last": float(t[-1]),
                "updates": updates,
                "rows": rows,
            }
            counts.append(int(t.size))
    common = min(counts)

    early_limit = 1_000_000.0
    metrics: Dict[str, Dict[int, Dict[str, float]]] = {}
    for arm, seed_map in curves.items():
        metrics[arm] = {}
        for seed, c in seed_map.items():
            t, win, ret = c["t"][:common], c["win"][:common], c["ret"][:common]
            m = c["match"][:common]
            keep = t <= early_limit + 1e-9
            metrics[arm][seed] = {
                "auc_win": normalised_area(t, win),
                "auc_ret": normalised_area(t, ret),
                "auc_win_early": normalised_area(t[keep], win[keep]),
                "auc_ret_early": normalised_area(t[keep], ret[keep]),
                "slope_win_per_million": slope_per_million(t, win),
                "slope_ret_per_million": slope_per_million(t, ret),
                "endpoint_win": float(win[-1]),
                "endpoint_ret": float(ret[-1]),
                "last5_win": float(win[-5:].mean()),
                "last5_ret": float(ret[-5:].mean()),
                "peak_win": float(win.max()),
                "peak_ret": float(ret.max()),
                "joint_match_first": float(m[:common][0]),
                "joint_match_last": float(m[:common][-1]),
                "joint_match_last5_mean": float(np.nanmean(m[:common][-5:])),
                "t_last": float(t[-1]),
                "n_points": int(common),
                "updates": c["updates"],
            }

    pairs = [
        ("pattern", "history_window"),
        ("pattern", "uniform"),
        ("pattern", "per_action"),
        ("per_action", "history_window"),
        ("per_action", "uniform"),
        ("history_window", "uniform"),
        ("uniform", "no_offline"),
        ("no_offline", "uniform"),
    ]
    compared = [
        "auc_win", "auc_ret", "auc_win_early", "auc_ret_early",
        "endpoint_win", "endpoint_ret", "last5_win", "last5_ret",
    ]
    comparisons: Dict[str, dict] = {}
    for a, b in pairs:
        for key in compared:
            pa = {s: v[key] for s, v in metrics.get(a, {}).items()}
            pb = {s: v[key] for s, v in metrics.get(b, {}).items()}
            comparisons[f"{a}-{b}:{key}"] = paired(pa, pb)

    # ---- mechanism ------------------------------------------------------- #
    mechanism: Dict[str, dict] = {}
    n_draws = int(np.median([v["updates"] for m in metrics.values() for v in m.values()
                             if v.get("updates")]))
    draw_size = 64  # mixing_ratio 0.5 x batch_size 128
    mechanism["n_updates_median"] = float(n_draws)
    mechanism["offline_draws_per_update"] = draw_size

    weights = {}
    for name in ("per_action", "history_window"):
        path = os.path.join(args.weights, f"{name}.npz")
        if os.path.isfile(path):
            payload = np.load(path)
            w = payload["weights"]
            s = payload["scores"]
            weights[name] = w
            entry = reach(w, n_draws, draw_size)
            entry["score_mean"] = float(s.mean())
            entry["score_std"] = float(s.std())
            entry["score_min"] = float(s.min())
            entry["score_max"] = float(s.max())
            mechanism[name] = entry
    for name in ("per_action_top10", "per_action_bottom10"):
        path = os.path.join(args.weights, f"{name}.npz")
        if os.path.isfile(path):
            payload = np.load(path)
            selected = payload["selected"]
            entry = reach(payload["weights"], n_draws, draw_size)
            entry["selected"] = int(selected.size)
            if "scores" in payload.files:
                entry["selected_score_mean"] = float(payload["scores"][selected].mean())
                entry["n_distinct_scores"] = int(np.unique(payload["scores"]).size)
            mechanism[name] = entry

    if "per_action" in weights and "history_window" in weights:
        mechanism["spearman_per_action_vs_history_window"] = spearman(
            weights["per_action"], weights["history_window"]
        )

    pattern_ids_path = os.path.join(args.weights, "pattern_ids.npz")
    if os.path.isfile(pattern_ids_path):
        payload = np.load(pattern_ids_path)
        ids = payload["pattern_ids"]
        counts_p = payload["counts"]
        mechanism["pattern"] = {
            "n_fragments": int(ids.size),
            "k": int(counts_p.size),
            "cluster_sizes": counts_p.tolist(),
            "largest_cluster_share": float(counts_p.max() / counts_p.sum()),
            "n_fragments_in_largest_cluster": int(counts_p.max()),
            "window": int(np.load(os.path.join(args.weights, "pattern.npz"))["window"][0]),
            "silhouette_heldout": float(
                np.load(os.path.join(args.weights, "pattern.npz"))["silhouette"][0]
            ),
        }
        if "per_action" in weights:
            mechanism["pattern"]["spearman_pattern_id_vs_per_action_weight"] = spearman(
                ids.astype(np.float64), weights["per_action"]
            )

    # The logged weight statistics of the selected fragments, per arm and seed.
    weight_logs: Dict[str, Dict[int, dict]] = {}
    for arm, seed_map in files.items():
        weight_logs[arm] = {}
        for seed, path in seed_map.items():
            rows = []
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    rows.append(json.loads(line))
            means = [float(r["replay_selection/mean_weight"]) for r in rows
                     if "replay_selection/mean_weight" in r]
            maxes = [float(r["replay_selection/max_weight"]) for r in rows
                     if "replay_selection/max_weight" in r]
            if not means:
                means = [float(r["replay_selection/mean_weight_interval_mean"]) for r in rows
                         if "replay_selection/mean_weight_interval_mean" in r]
                maxes = [float(r["replay_selection/max_weight_interval_mean"]) for r in rows
                         if "replay_selection/max_weight_interval_mean" in r]
            if not means:
                continue
            weight_logs[arm][seed] = {
                "mean_weight_first": means[0],
                "mean_weight_median": float(np.median(means)),
                "mean_weight_last": means[-1],
                "max_weight_first": maxes[0],
                "max_weight_median": float(np.median(maxes)),
                "max_weight_last": maxes[-1],
                "n_records": len(means),
            }
    mechanism["logged_selected_weight"] = weight_logs

    # ---- protection arms ------------------------------------------------- #
    protection: Dict[str, dict] = {}
    if args.protection_root and os.path.isdir(args.protection_root):
        prot_files = arm_seed_files(args.protection_root)
        prot_curves: Dict[str, Dict[int, dict]] = {}
        for arm, seed_map in prot_files.items():
            prot_curves[arm] = {}
            for seed, path in seed_map.items():
                rows = load_curve(path)
                if len(rows) < 2:
                    continue
                t = np.array([float(r["t_env"]) for r in rows])
                prot_curves[arm][seed] = {
                    "t": t,
                    "win": np.array([float(r[WIN]) for r in rows]),
                    "ret": np.array([float(r[RET]) for r in rows]),
                    "rows": rows,
                }
        all_counts = [c["t"].size for m in prot_curves.values() for c in m.values()]
        prot_common = min(all_counts) if all_counts else 0
        protection["common_eval_points"] = int(prot_common)
        protection["arms"] = {}
        # The unprotected counterparts of the protected arms come from the main
        # grid; they are cut to the same number of evaluation points.
        for arm in ("pattern", "uniform"):
            for seed, c in curves.get(arm, {}).items():
                t, win, ret = c["t"][:prot_common], c["win"][:prot_common], c["ret"][:prot_common]
                protection["arms"].setdefault(arm, {})[seed] = {
                    "auc_win": normalised_area(t, win),
                    "auc_ret": normalised_area(t, ret),
                    "endpoint_win": float(win[-1]),
                    "endpoint_ret": float(ret[-1]),
                    "t_last": float(t[-1]),
                    "n_points": int(prot_common),
                }
        for arm, seed_map in prot_curves.items():
            protection["arms"][arm] = {}
            for seed, c in seed_map.items():
                t, win, ret = c["t"][:prot_common], c["win"][:prot_common], c["ret"][:prot_common]
                entry = {
                    "auc_win": normalised_area(t, win),
                    "auc_ret": normalised_area(t, ret),
                    "endpoint_win": float(win[-1]),
                    "endpoint_ret": float(ret[-1]),
                    "t_last": float(t[-1]),
                    "n_points": int(prot_common),
                }
                activity = {}
                for key in ("protection/hinge_interval_mean",
                            "protection/active_frac_interval_mean",
                            "protection/weight_interval_mean"):
                    values = [float(r[key]) for r in c["rows"] if key in r]
                    if values:
                        activity[key] = float(np.mean(values))
                if activity:
                    entry["activity"] = activity
                protection["arms"][arm][seed] = entry

        def prot_metric(arm: str, key: str) -> Dict[int, float]:
            return {s: v[key] for s, v in protection["arms"].get(arm, {}).items()}

        cells = {}
        for arm in ("pattern_protected", "uniform_protected"):
            base = arm[: -len("_protected")]
            for key in ("auc_win", "auc_ret"):
                cells[f"{arm}-{base}:{key}"] = paired(
                    prot_metric(arm, key), prot_metric(base, key)
                )
        protection["comparisons"] = cells

        # The 2x2 interaction: the increment of the protection term under the
        # pattern arm minus the increment under the uniform arm.
        for key in ("auc_win", "auc_ret"):
            inc_pattern = {}
            inc_uniform = {}
            for seed in sorted(set(protection["arms"].get("pattern_protected", {}))):
                pp = protection["arms"]["pattern_protected"].get(seed, {}).get(key)
                pb = protection["arms"].get("pattern", {}).get(seed, {}).get(key)
                up = protection["arms"].get("uniform_protected", {}).get(seed, {}).get(key)
                ub = protection["arms"].get("uniform", {}).get(seed, {}).get(key)
                if None in (pp, pb, up, ub):
                    continue
                if not (math.isfinite(pp) and math.isfinite(pb)
                        and math.isfinite(up) and math.isfinite(ub)):
                    continue
                inc_pattern[seed] = pp - pb
                inc_uniform[seed] = up - ub
            interaction = {}
            for seed in sorted(set(inc_pattern) & set(inc_uniform)):
                interaction[seed] = inc_pattern[seed] - inc_uniform[seed]
            values = np.array(list(interaction.values()), dtype=np.float64)
            entry = {
                "increment_pattern": {str(k): v for k, v in inc_pattern.items()},
                "increment_uniform": {str(k): v for k, v in inc_uniform.items()},
                "interaction": {str(k): v for k, v in interaction.items()},
            }
            if values.size > 1:
                mean = float(values.mean())
                sd = float(values.std(ddof=1))
                half = T_CRIT_95_DF2 * sd / math.sqrt(values.size)
                entry["interaction_mean"] = mean
                entry["interaction_ci"] = [mean - half, mean + half]
            protection[f"two_by_two_{key}"] = entry

    summary = {
        "common_eval_points": int(common),
        "early_window_limit": early_limit,
        "per_arm": metrics,
        "comparisons": comparisons,
        "mechanism": mechanism,
        "protection": protection,
    }
    with open(os.path.join(args.out, "aux_metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    lines: List[str] = []
    lines.append(f"common_eval_points={common}  early_window_limit={early_limit:.0f}")
    for arm in sorted(metrics):
        for seed in sorted(metrics[arm]):
            v = metrics[arm][seed]
            lines.append(
                f"  {arm:16s} seed{seed}  auc_win={v['auc_win']:.4f} auc_ret={v['auc_ret']:.4f} "
                f"auc_win_1M={v['auc_win_early']:.4f} auc_ret_1M={v['auc_ret_early']:.4f} "
                f"end_win={v['endpoint_win']:.4f} end_ret={v['endpoint_ret']:.3f} "
                f"slope_win={v['slope_win_per_million']:+.4f}/M slope_ret={v['slope_ret_per_million']:+.4f}/M "
                f"t_last={v['t_last']:.0f} updates={v['updates']} "
                f"joint_match={v['joint_match_last5_mean']:.4f}"
            )
    lines.append("--- paired differences ---")
    for name, diff in comparisons.items():
        if not diff.get("n"):
            continue
        lo, hi = diff["ci"]
        lines.append(
            f"  {name:34s} {diff['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}] "
            f"positive {diff['n_positive']}/{diff['n']}"
        )
    lines.append("--- mechanism ---")
    for name in ("per_action", "history_window", "per_action_top10", "per_action_bottom10"):
        if name in mechanism:
            e = mechanism[name]
            lines.append(
                f"  {name:22s} weight[{e['weight_min']:.4f}, {e['weight_max']:.4f}] "
                f"mean={e['weight_mean']:.4f} top10_share={e['top10_share']:.4f} "
                f"gini={e['gini']:.4f} effective_n={e['effective_n']:.1f} "
                f"expected_never_used={e['expected_never_used']:.4f}"
            )
    if "pattern" in mechanism:
        p = mechanism["pattern"]
        lines.append(
            f"  pattern               k={p['k']} window={p['window']} "
            f"silhouette={p['silhouette_heldout']:.4f} "
            f"largest_cluster={p['largest_cluster_share']:.4f}"
        )
    for arm, seed_map in weight_logs.items():
        for seed, e in seed_map.items():
            lines.append(
                f"  logged {arm:16s} seed{seed} mean_weight "
                f"{e['mean_weight_first']:.4f}->{e['mean_weight_median']:.4f}->{e['mean_weight_last']:.4f} "
                f"max_weight {e['max_weight_first']:.4f}->{e['max_weight_last']:.4f}"
            )
    if protection:
        lines.append("--- protection ---")
        lines.append(f"  common_eval_points={protection['common_eval_points']}")
        for name, diff in protection["comparisons"].items():
            if not diff.get("n"):
                continue
            lo, hi = diff["ci"]
            lines.append(
                f"  {name:38s} {diff['mean']:+.4f} [{lo:+.4f}, {hi:+.4f}] "
                f"positive {diff['n_positive']}/{diff['n']}"
            )
        for key in ("auc_win", "auc_ret"):
            entry = protection.get(f"two_by_two_{key}")
            if not entry:
                continue
            lines.append(f"  2x2 {key}: interaction={entry.get('interaction')}")
    text = "\n".join(lines)
    with open(os.path.join(args.out, "aux_metrics.txt"), "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
