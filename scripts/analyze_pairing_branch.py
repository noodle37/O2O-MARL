#!/usr/bin/env python3
"""Analysis of the four-condition branch games.

For every examined state the four conditions are

    s1 = {(a, b), (a', b')}      s2 = {(a, b'), (a', b)}

and the quantity of interest is

    Delta = 1/2 [ G(a,b) + G(a',b') - G(a,b') - G(a',b) ]

with G the mean discounted return of a condition from the examined step
onwards.  Delta > 0 means the pairing the rule selected is the better one on
average; a wrong prediction keeps its negative value.

Intervals resample whole episodes: the states of one episode share a prefix
and are not independent.

The mismatched control reuses the same states and the same branch returns and
only replaces the predicted pairing by the prediction another state with the
same candidate actions received, so its number of examined states and its
distribution of support gaps match the real rule while the pairing no longer
belongs to the state it is applied to.

Usage:

    python scripts/analyze_pairing_branch.py \
        --raw logs/pairing_branch/raw.jsonl --out logs/pairing_branch
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

BOOT = 4000
CELLS = ("s1_first", "s1_second", "s2_first", "s2_second")


def load_rows(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def per_state(rows: List[dict]) -> Dict[int, dict]:
    grouped: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    meta: Dict[int, dict] = {}
    for row in rows:
        sid = int(row["state_id"])
        grouped[sid][row["cell"]].append(float(row["return"]))
        meta.setdefault(sid, row)
    out: Dict[int, dict] = {}
    for sid, cells in grouped.items():
        if any(cell not in cells for cell in CELLS):
            continue
        g = {cell: float(np.mean(cells[cell])) for cell in CELLS}
        raw = 0.5 * (g["s1_first"] + g["s1_second"] - g["s2_first"] - g["s2_second"])
        row = meta[sid]
        sign = 1.0 if row["predicted"] == "s1" else -1.0
        out[sid] = {
            "seed": int(row["seed"]),
            "probe_t": int(row["probe_t"]),
            "episode_length": int(row["episode_length"]),
            "delta_raw": raw,
            "delta": sign * raw,
            "predicted": row["predicted"],
            "support_s1": int(row["support_s1"]),
            "support_s2": int(row["support_s2"]),
            "support_gap": abs(int(row["support_s1"]) - int(row["support_s2"])),
            "n_neighbors": int(row["n_neighbors"]),
            "mean_distance": float(row["mean_distance"]),
            "n_changed_max": max(int(r["n_changed"]) for r in rows if int(r["state_id"]) == sid),
            "candidate_key": (int(row["a"]), int(row["a_alt"]), int(row["b"]), int(row["b_alt"])),
            "n_rep": min(len(cells[cell]) for cell in CELLS),
            "g": g,
        }
    return out


def cluster_bootstrap(
    values: np.ndarray, clusters: np.ndarray, rng: np.random.Generator
) -> Tuple[float, float, float]:
    """Percentile interval of the mean, resampling whole clusters."""
    if values.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    unique = np.unique(clusters)
    index_of = {int(c): i for i, c in enumerate(unique)}
    buckets = [np.flatnonzero(clusters == c) for c in unique]
    means = np.empty(BOOT, dtype=np.float64)
    for b in range(BOOT):
        picked = rng.integers(0, len(unique), size=len(unique))
        idx = np.concatenate([buckets[int(p)] for p in picked])
        means[b] = values[idx].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def mismatch_control(states: Dict[int, dict]) -> Dict[int, int]:
    """Partner state for every state: same candidate actions, another state."""
    groups: Dict[tuple, List[int]] = defaultdict(list)
    for sid, s in states.items():
        groups[s["candidate_key"]].append(sid)
    partner: Dict[int, int] = {}
    for key, members in groups.items():
        if len(members) < 2:
            continue
        members = sorted(members)
        for pos, sid in enumerate(members):
            partner[sid] = members[(pos + 1) % len(members)]
    return partner


def bins_report(states: List[dict], key: str) -> List[dict]:
    values = np.array([s[key] for s in states], dtype=np.float64)
    if values.size == 0:
        return []
    med = float(np.median(values))
    out = []
    for name, mask in (("low", values <= med), ("high", values > med)):
        if not mask.any():
            continue
        sel = [s for s, m in zip(states, mask) if m]
        deltas = np.array([s["delta"] for s in sel])
        out.append({
            "bin": f"{key}:{name}",
            "n": int(mask.sum()),
            "mean_delta": float(deltas.mean()),
            "share_negative": float((deltas < 0).mean()),
        })
    return out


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
        raise SystemExit("no state with all four conditions in the raw file")

    ids = sorted(states)
    ordered = [states[i] for i in ids]
    delta = np.array([s["delta"] for s in ordered])
    clusters = np.array([s["seed"] for s in ordered])
    rng = np.random.default_rng(20261212)

    mean_delta, lo, hi = cluster_bootstrap(delta, clusters, rng)
    accuracy, acc_lo, acc_hi = cluster_bootstrap((delta > 0).astype(float), clusters, rng)

    partner = mismatch_control(states)
    ctrl_ids = [i for i in ids if i in partner]
    ctrl_delta = np.array([
        states[i]["delta"] if states[partner[i]]["predicted"] == states[i]["predicted"]
        else -states[i]["delta"]
        for i in ctrl_ids
    ])
    ctrl_clusters = np.array([states[i]["seed"] for i in ctrl_ids])
    ctrl_mean, ctrl_lo, ctrl_hi = cluster_bootstrap(ctrl_delta, ctrl_clusters, rng)
    diff = ctrl_delta  # real - control per state, since control = +-real
    real_for_ctrl = np.array([states[i]["delta"] for i in ctrl_ids])
    diff_values = real_for_ctrl - ctrl_delta
    diff_mean, diff_lo, diff_hi = cluster_bootstrap(diff_values, ctrl_clusters, rng)

    negatives = [s for s in ordered if s["delta"] < 0]
    error_bins = []
    for key in ("n_neighbors", "support_gap", "mean_distance", "n_changed_max"):
        error_bins.extend(bins_report(ordered, key))

    run_summary = {}
    summary_path = os.path.join(out_dir, "summary.json")
    if os.path.isfile(summary_path):
        with open(summary_path, "r", encoding="utf-8") as handle:
            run_summary = json.load(handle)

    result = {
        "n_states": len(ids),
        "n_episodes": int(len(np.unique(clusters))),
        "mean_delta": {"mean": mean_delta, "ci_lo": lo, "ci_hi": hi},
        "accuracy": {"mean": accuracy, "ci_lo": acc_lo, "ci_hi": acc_hi},
        "mismatch_control": {
            "n_states_with_partner": len(ctrl_ids),
            "mean_delta": {"mean": ctrl_mean, "ci_lo": ctrl_lo, "ci_hi": ctrl_hi},
            "real_minus_control": {"mean": diff_mean, "ci_lo": diff_lo, "ci_hi": diff_hi},
        },
        "n_negative": len(negatives),
        "error_bins": error_bins,
        "coverage": run_summary.get("coverage"),
        "n_discarded": run_summary.get("n_discarded"),
        "n_steps_examined": run_summary.get("n_steps_examined"),
        "abstain_reasons": run_summary.get("abstain_reasons"),
    }
    with open(os.path.join(out_dir, "analysis.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)

    lines = [
        f"states: {len(ids)}   episodes: {result['n_episodes']}",
        f"mean Delta: {mean_delta:+.4f} [{lo:+.4f}, {hi:+.4f}]",
        f"accuracy (Delta > 0): {accuracy:.3f} [{acc_lo:.3f}, {acc_hi:.3f}]",
        f"mismatched control: n={len(ctrl_ids)} mean Delta {ctrl_mean:+.4f} "
        f"[{ctrl_lo:+.4f}, {ctrl_hi:+.4f}]",
        f"real - control: {diff_mean:+.4f} [{diff_lo:+.4f}, {diff_hi:+.4f}]",
        f"states with Delta < 0: {len(negatives)}",
    ]
    if result["coverage"] is not None:
        lines.append(f"coverage: {result['coverage']:.4f} "
                     f"({run_summary.get('n_steps_predicted')}/{result['n_steps_examined']} steps)")
    for item in error_bins:
        lines.append(f"  {item['bin']}: n={item['n']} mean Delta {item['mean_delta']:+.4f} "
                     f"share negative {item['share_negative']:.3f}")
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "analysis.txt"), "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
