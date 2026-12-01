#!/usr/bin/env python3
"""Analysis for Experiment 2: can the critic's judgement guide what is kept?

Reads the per-state records of run_exp2_critic_release.py and reports, for the
offline critic and for the current critic:

  * the concordance between the predicted value difference and the measured
    one (same sign counts as agreement, ties are listed separately),
  * the calibration of the measured difference on the predicted difference
    (slope, intercept, explained variance) with a cluster-robust interval,
  * the equivalence check that turns "no significant difference" into a
    positive statement: if the slope interval lies inside [-0.25, 0.25], or the
    concordance interval lies inside [0.45, 0.55], the critic carries no
    information at this scale.

The primary subset is the "release" states, where the current critic prefers
the current action while the teacher still prefers its own.

Usage:
  python scripts/analyze_exp2_critic_release.py \
      --raw logs/exp2_critic_release/raw.jsonl \
      --out logs/exp2_critic_release
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np

BOOT = 4000
SLOPE_BAND = 0.25
CONC_BAND = (0.45, 0.55)
CONC_TARGET = 0.60


def load_rows(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return float("nan")
    xc = x - x.mean()
    denom = float((xc * xc).sum())
    if denom <= 1e-12:
        return float("nan")
    return float((xc * (y - y.mean())).sum() / denom)


def cluster_bootstrap_slope(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, rng: np.random.Generator
) -> Tuple[float, float, float]:
    uniq = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in uniq}
    slopes = np.empty(BOOT, dtype=np.float64)
    for b in range(BOOT):
        pick = rng.integers(0, uniq.size, size=uniq.size)
        idx = np.concatenate([index[uniq[p]] for p in pick])
        slopes[b] = ols_slope(x[idx], y[idx])
    slopes = slopes[np.isfinite(slopes)]
    if slopes.size == 0:
        return float("nan"), float("nan"), float("nan")
    lo, hi = np.percentile(slopes, [2.5, 97.5])
    return float(np.median(slopes)), float(lo), float(hi)


def cluster_bootstrap_rate(
    values: np.ndarray, groups: np.ndarray, rng: np.random.Generator
) -> Tuple[float, float, float]:
    uniq = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in uniq}
    means = np.empty(BOOT, dtype=np.float64)
    for b in range(BOOT):
        pick = rng.integers(0, uniq.size, size=uniq.size)
        idx = np.concatenate([index[uniq[p]] for p in pick])
        means[b] = values[idx].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def analyse_subset(
    rows: Sequence[dict], pred_key: str, rng: np.random.Generator
) -> dict:
    pred = np.array([float(r[pred_key]) for r in rows])
    meas = np.array([float(r["dg"]) for r in rows])
    groups = np.array([int(r["state_id"]) for r in rows])
    if pred.size == 0:
        return {"n": 0}
    same = np.sign(pred) == np.sign(meas)
    ties = (pred == 0.0) | (meas == 0.0)
    conc = float(same[~ties].mean()) if (~ties).any() else float("nan")
    conc_mean, conc_lo, conc_hi = cluster_bootstrap_rate(
        same[~ties].astype(np.float64), groups[~ties], rng
    )
    slope, slope_lo, slope_hi = cluster_bootstrap_slope(pred, meas, groups, rng)
    denom = float(((meas - meas.mean()) ** 2).sum())
    r2 = float(1.0 - ((meas - (slope * pred + (meas.mean() - slope * pred.mean()))) ** 2).sum() / denom) if denom > 1e-12 else float("nan")
    order_p = np.argsort(np.argsort(pred))
    order_m = np.argsort(np.argsort(meas))
    rho = float(np.corrcoef(order_p, order_m)[0, 1]) if pred.size > 2 else float("nan")
    slope_uninformative = (
        np.isfinite(slope_lo) and slope_lo >= -SLOPE_BAND and slope_hi <= SLOPE_BAND
    )
    conc_uninformative = (
        np.isfinite(conc_lo) and conc_lo >= CONC_BAND[0] and conc_hi <= CONC_BAND[1]
    )
    informative = (
        np.isfinite(conc_lo) and conc_lo > CONC_TARGET and np.isfinite(slope_hi) and slope_hi > 0
        and not (slope_lo >= -SLOPE_BAND and slope_hi <= SLOPE_BAND)
    )
    if informative:
        verdict = "informative: the critic can guide the release decision"
    elif slope_uninformative or conc_uninformative:
        verdict = "uninformative at this scale (equivalence condition met)"
    else:
        verdict = "inconclusive"
    return {
        "n": int(pred.size),
        "concordance": conc_mean,
        "concordance_ci": [conc_lo, conc_hi],
        "n_ties": int(ties.sum()),
        "slope": slope,
        "slope_ci": [slope_lo, slope_hi],
        "r2": r2,
        "spearman_rho": rho,
        "slope_uninformative": bool(slope_uninformative),
        "concordance_uninformative": bool(conc_uninformative),
        "verdict": verdict,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_dir = args.out or os.path.dirname(os.path.abspath(args.raw))
    os.makedirs(out_dir, exist_ok=True)
    rows = load_rows(args.raw)
    if not rows:
        raise SystemExit("no records in the raw file")
    rng = np.random.default_rng(20261128)

    subsets = {
        "all_conflicts": rows,
        "release_states": [r for r in rows if r.get("release")],
        "teacher_undecided": [r for r in rows if abs(float(r["dq_offline"])) <= 1e-6],
    }
    results = {}
    for name, subset in subsets.items():
        results[name] = {
            "offline_critic": analyse_subset(subset, "dq_offline", rng),
            "current_critic": analyse_subset(subset, "dq_online", rng),
        }

    summary = {
        "n_records": len(rows),
        "n_release": len(subsets["release_states"]),
        "equivalence_band": {
            "slope": [-SLOPE_BAND, SLOPE_BAND],
            "concordance": list(CONC_BAND),
        },
        "subsets": results,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    lines = []
    for name in subsets:
        for critic in ("offline_critic", "current_critic"):
            item = results[name][critic]
            if item["n"] == 0:
                lines.append(f"{name} / {critic}: no states")
                continue
            lines.append(
                f"{name} / {critic}: n={item['n']} "
                f"concordance={item['concordance']:.3f} "
                f"[{item['concordance_ci'][0]:.3f}, {item['concordance_ci'][1]:.3f}] "
                f"slope={item['slope']:.3f} "
                f"[{item['slope_ci'][0]:.3f}, {item['slope_ci'][1]:.3f}] "
                f"r2={item['r2']:.3f} -> {item['verdict']}"
            )
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    print(text)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        pred = np.array([float(r["dq_online"]) for r in rows])
        meas = np.array([float(r["dg"]) for r in rows])
        release = np.array([bool(r.get("release")) for r in rows])
        fig, ax = plt.subplots(figsize=(5.4, 5.0))
        lim = [
            min(float(pred.min()), float(meas.min())) - 0.5,
            max(float(pred.max()), float(meas.max())) + 0.5,
        ]
        ax.plot(lim, lim, "--", color="0.4", linewidth=1.0, label="y = x")
        ax.scatter(pred[~release], meas[~release], s=18, alpha=0.65, color="#1f77b4",
                   label="other conflict states")
        if release.any():
            ax.scatter(pred[release], meas[release], s=26, alpha=0.9, color="#d62728",
                       label="release states (current critic says release)")
        if pred.size > 2:
            slope = ols_slope(pred, meas)
            intercept = meas.mean() - slope * pred.mean()
            xs = np.linspace(lim[0], lim[1], 50)
            ax.plot(xs, slope * xs + intercept, color="black", linewidth=1.2,
                    label=f"fit (slope {slope:.2f})")
        ax.set_xlabel("predicted difference  (current critic)")
        ax.set_ylabel("measured difference  (branch return)")
        ax.set_title("Critic prediction against the measured value difference")
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        path = os.path.join(out_dir, "pred_vs_measured.png")
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print(f"[exp2] figure written to {path}")
    except Exception as exc:
        print(f"[exp2] figure skipped: {exc!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
