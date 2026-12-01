#!/usr/bin/env python3
"""Analysis for Experiment 1: the teammate change and the relative payoff of an old action.

Reads the per-branch records written by run_exp1_teammate_action_swap.py and
reports, per probe state,

    Delta_off = R(a_off; offline teammates) - R(a_alt; offline teammates)
    Delta_on  = R(a_off; fine-tuned teammates) - R(a_alt; fine-tuned teammates)
    I         = Delta_on - Delta_off        (the two actions changed their order)
    M         = mean(R(.; fine-tuned)) - mean(R(.; offline))   (the whole team weakened)

with cluster-robust intervals (the cluster is the probe state, because the
branches of one state share a prefix and are not independent).

The decision rule is the one registered in the plan:
  * "the two actions changed their order" is supported when the interval of
    mean(I) excludes 0, |mean(I)| >= 0.8, and the interval of the reversal
    rate has an upper bound below 0.55;
  * "the whole team weakened" alone is supported when the interval of mean(M)
    excludes 0 with M < 0 while the interval of mean(I) contains 0.

Usage:
  python scripts/analyze_exp1_teammate_action_swap.py \
      --raw logs/exp1_teammate_action_swap/raw.jsonl \
      --out logs/exp1_teammate_action_swap
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np

BOOT = 4000
MDE = 0.8
FLIP_UPPER = 0.55


def load_rows(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def per_state(rows: Sequence[dict]) -> Dict[int, dict]:
    cells: Dict[int, Dict[Tuple[str, str], List[float]]] = {}
    for row in rows:
        key = (row["team"], row["action_key"])
        cells.setdefault(int(row["state_id"]), {}).setdefault(key, []).append(float(row["return"]))
    out: Dict[int, dict] = {}
    for state_id, cell in cells.items():
        needed = {
            ("offline_team", "a_off"),
            ("offline_team", "a_alt"),
            ("online_team", "a_off"),
            ("online_team", "a_alt"),
        }
        if not needed.issubset(set(cell.keys())):
            continue
        mean = {k: float(np.mean(cell[k])) for k in needed}
        delta_off = mean[("offline_team", "a_off")] - mean[("offline_team", "a_alt")]
        delta_on = mean[("online_team", "a_off")] - mean[("online_team", "a_alt")]
        out[state_id] = {
            "delta_off": delta_off,
            "delta_on": delta_on,
            "I": delta_on - delta_off,
            "M": 0.5
            * (
                mean[("online_team", "a_off")]
                + mean[("online_team", "a_alt")]
                - mean[("offline_team", "a_off")]
                - mean[("offline_team", "a_alt")]
            ),
            "n_rep": min(len(cell[k]) for k in needed),
        }
    return out


def cluster_bootstrap(values: np.ndarray, rng: np.random.Generator) -> Tuple[float, float, float]:
    """Percentile interval of the mean, resampling whole clusters (states)."""
    n = values.shape[0]
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    means = np.empty(BOOT, dtype=np.float64)
    for b in range(BOOT):
        idx = rng.integers(0, n, size=n)
        means[b] = values[idx].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_dir = args.out or os.path.dirname(os.path.abspath(args.raw))
    os.makedirs(out_dir, exist_ok=True)
    rows = load_rows(args.raw)
    states = per_state(rows)
    if not states:
        raise SystemExit("no complete probe states in the raw file")

    ids = sorted(states)
    delta_off = np.array([states[i]["delta_off"] for i in ids])
    delta_on = np.array([states[i]["delta_on"] for i in ids])
    inter = np.array([states[i]["I"] for i in ids])
    main_eff = np.array([states[i]["M"] for i in ids])
    # A reversal: the old action was better with the old teammates and is worse
    # with the new ones.
    reversal = ((delta_off > 0) & (delta_on < 0)).astype(np.float64)
    still_better = (delta_on > 0).astype(np.float64)
    n = len(ids)

    rng = np.random.default_rng(20261128)
    stats = {}
    for name, values in (
        ("delta_off", delta_off),
        ("delta_on", delta_on),
        ("I", inter),
        ("M", main_eff),
        ("reversal_rate", reversal),
        ("still_better_rate", still_better),
    ):
        mean, lo, hi = cluster_bootstrap(values, rng)
        stats[name] = {"mean": mean, "ci_lo": lo, "ci_hi": hi}

    se_I = float(np.std(inter, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    mde_I = 1.96 * se_I

    ci_I = stats["I"]
    ci_M = stats["M"]
    ci_rev = stats["reversal_rate"]
    swap_supported = (
        ci_I["ci_lo"] > 0.0 or ci_I["ci_hi"] < 0.0
    ) and abs(ci_I["mean"]) >= MDE and ci_rev["ci_hi"] < FLIP_UPPER
    weak_only = (
        (ci_M["ci_hi"] < 0.0) and (ci_I["ci_lo"] <= 0.0 <= ci_I["ci_hi"])
    )

    if swap_supported and weak_only:
        verdict = "both: the team weakened and the two actions changed their order"
    elif swap_supported:
        verdict = "the two actions changed their order (relative payoff of the old action changed)"
    elif weak_only:
        verdict = "the whole team weakened; the relative order of the two actions did not change"
    else:
        verdict = "inconclusive"

    summary = {
        "n_states": n,
        "n_rows": len(rows),
        "stats": stats,
        "se_I": se_I,
        "min_detectable_I_95": mde_I,
        "registered_thresholds": {"MDE": MDE, "flip_rate_upper": FLIP_UPPER},
        "verdict": verdict,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    lines = [
        f"probe states: {n}   rows: {len(rows)}",
        f"Delta_off (offline teammates): {stats['delta_off']['mean']:+.3f} "
        f"[{stats['delta_off']['ci_lo']:+.3f}, {stats['delta_off']['ci_hi']:+.3f}]",
        f"Delta_on  (fine-tuned teammates): {stats['delta_on']['mean']:+.3f} "
        f"[{stats['delta_on']['ci_lo']:+.3f}, {stats['delta_on']['ci_hi']:+.3f}]",
        f"I = Delta_on - Delta_off: {stats['I']['mean']:+.3f} "
        f"[{stats['I']['ci_lo']:+.3f}, {stats['I']['ci_hi']:+.3f}]",
        f"M (whole team): {stats['M']['mean']:+.3f} "
        f"[{stats['M']['ci_lo']:+.3f}, {stats['M']['ci_hi']:+.3f}]",
        f"reversal rate: {stats['reversal_rate']['mean']:.3f} "
        f"[{stats['reversal_rate']['ci_lo']:.3f}, {stats['reversal_rate']['ci_hi']:.3f}]",
        f"old action still better rate: {stats['still_better_rate']['mean']:.3f} "
        f"[{stats['still_better_rate']['ci_lo']:.3f}, {stats['still_better_rate']['ci_hi']:.3f}]",
        f"minimum detectable |I| at 95%: {mde_I:.3f}",
        f"verdict: {verdict}",
    ]
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    print(text)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.2, 5.0))
        lim = [
            min(float(delta_off.min()), float(delta_on.min())) - 0.5,
            max(float(delta_off.max()), float(delta_on.max())) + 0.5,
        ]
        ax.plot(lim, lim, "--", color="0.4", linewidth=1.0, label="y = x")
        ax.scatter(delta_off, delta_on, s=18, alpha=0.75, color="#1f77b4")
        ax.set_xlabel("Delta_off  (offline teammates)")
        ax.set_ylabel("Delta_on  (fine-tuned teammates)")
        ax.set_title("Old action's relative payoff under two teammate sets")
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "figures", "delta_off_vs_delta_on.png")
                    if os.path.isdir(os.path.join(out_dir, "figures"))
                    else os.path.join(out_dir, "delta_off_vs_delta_on.png"), dpi=160)
        plt.close(fig)
    except Exception as exc:  # figures are optional
        print(f"[exp1] figure skipped: {exc!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
