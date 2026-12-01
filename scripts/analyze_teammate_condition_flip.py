#!/usr/bin/env python3
"""Analysis of the teammate-conditioned action preference measurement.

Reads the shards written by ``scripts/probe_teammate_condition_flip.py`` and
reports:

  * the flip rate -- how often the better action for one agent changes when
    the teammates switch from the offline policy to the online policy -- with
    a trajectory-clustered 95% interval;
  * the same rate for a control in which the old teammates are replaced by a
    second checkpoint of the same offline training.  That replacement barely
    changes how the team plays, so the rate measured there is what the
    procedure produces when the team has not really changed; the real rate has
    to be clearly above it;
  * how often the old action stays the better one under each team condition;
  * the size of the cost of keeping the old action under each condition;
  * what the mixed team costs compared with the pure online team;
  * the same readings split by whether the teammates disagreed at that very
    step, by phase of the episode, by agent, and by how large the offline
    policy's preference for its own action was;
  * the relation between how far the two team conditions drift apart and the
    flip rate.

Usage
-----
    python scripts/analyze_teammate_condition_flip.py \
        --in logs/tcf_shard0.json --in logs/tcf_shard1.json \
        --out-md logs/tcf_report.md --out-json logs/tcf_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def clustered_rate(flags: Sequence[bool], clusters: Sequence[str]) -> Dict[str, Any]:
    """Mean over trajectory clusters and a cluster-robust 95% interval.

    Points inside one episode share their history, so the episode is the
    independent unit and the rate is averaged per episode first.
    """
    per: Dict[str, List[bool]] = defaultdict(list)
    for flag, cluster in zip(flags, clusters):
        per[cluster].append(bool(flag))
    means = np.array([float(np.mean(v)) for v in per.values() if v], dtype=np.float64)
    n = int(means.size)
    if n == 0:
        return {"n": 0, "n_clusters": 0, "rate": None, "se": None, "ci95": None}
    mean = float(means.mean())
    if n < 2:
        return {"n": int(len(flags)), "n_clusters": n, "rate": mean, "se": None, "ci95": None}
    se = float(means.std(ddof=1) / math.sqrt(n))
    return {
        "n": int(len(flags)),
        "n_clusters": n,
        "rate": mean,
        "se": se,
        "ci95": [mean - 1.96 * se, mean + 1.96 * se],
    }


def clustered_mean(values: Sequence[float], clusters: Sequence[str]) -> Dict[str, Any]:
    per: Dict[str, List[float]] = defaultdict(list)
    for value, cluster in zip(values, clusters):
        per[cluster].append(float(value))
    means = np.array([float(np.mean(v)) for v in per.values() if v], dtype=np.float64)
    n = int(means.size)
    if n == 0:
        return {"n": 0, "n_clusters": 0, "mean": None, "se": None, "ci95": None}
    mean = float(means.mean())
    if n < 2:
        return {"n": int(len(values)), "n_clusters": n, "mean": mean, "se": None, "ci95": None}
    se = float(means.std(ddof=1) / math.sqrt(n))
    return {
        "n": int(len(values)),
        "n_clusters": n,
        "mean": mean,
        "se": se,
        "ci95": [mean - 1.96 * se, mean + 1.96 * se],
    }


def pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = min(len(xs), len(ys))
    if n < 3:
        return None
    x = np.asarray(xs[:n], dtype=np.float64)
    y = np.asarray(ys[:n], dtype=np.float64)
    if x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def fmt_ci(entry: Optional[Dict[str, Any]], scale: float = 100.0, digits: int = 1) -> str:
    if not entry or entry.get("rate") is None:
        return "n/a"
    rate = entry["rate"]
    ci = entry.get("ci95")
    if ci is None:
        return f"{rate * scale:.{digits}f}%"
    return (
        f"{rate * scale:.{digits}f}% [{ci[0] * scale:+.{digits}f}, {ci[1] * scale:+.{digits}f}]"
    )


def fmt_mean(entry: Optional[Dict[str, Any]], digits: int = 3) -> str:
    if not entry or entry.get("mean") is None:
        return "n/a"
    ci = entry.get("ci95")
    if ci is None:
        return f"{entry['mean']:+.{digits}f}"
    return (
        f"{entry['mean']:+.{digits}f} [{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]"
    )


# --------------------------------------------------------------------------- #
# record handling
# --------------------------------------------------------------------------- #
def branch_g(record: Dict[str, Any], kind: str, team: str, action: str, rep: int = 0) -> Optional[float]:
    branches = record.get("branches") or {}
    entry = branches.get(f"{kind}|{team}|{action}|{rep}")
    if not entry:
        return None
    return float(entry["g"])


def teammate_divergence(record: Dict[str, Any], kind: str, team_a: str, team_b: str,
                        action: str) -> Optional[float]:
    """Share of steps after the probe step where the two conditions' teammates
    took different actions."""
    branches = record.get("branches") or {}
    left = branches.get(f"{kind}|{team_a}|{action}|0") or {}
    right = branches.get(f"{kind}|{team_b}|{action}|0") or {}
    seq_a = left.get("teammate_actions") or []
    seq_b = right.get("teammate_actions") or []
    if not seq_a or not seq_b:
        return None
    n = min(len(seq_a), len(seq_b))
    if n == 0:
        return None
    diff = sum(1 for i in range(n) if list(seq_a[i]) != list(seq_b[i]))
    return diff / n


def probe_step_divergence(record: Dict[str, Any]) -> Optional[float]:
    """Share of teammates whose greedy action at the probe step differs between
    the offline and the online policy.

    This is the first manipulation check: if the two team conditions pick the
    same actions at the probe step, the conditions are not actually different
    there and nothing can flip.
    """
    branches = record.get("branches") or {}
    entry = branches.get("main|online|old|0") or branches.get("main|online|new|0")
    if not entry:
        return None
    probe = entry.get("probe_actions") or {}
    off = probe.get("offline")
    on = probe.get("online")
    if not off or not on or len(off) != len(on):
        return None
    focal = int(record["agent"])
    others = [i for i in range(len(off)) if i != focal]
    if not others:
        return None
    return sum(1 for i in others if off[i] != on[i]) / len(others)


def load_records(paths: Sequence[str]) -> List[Dict[str, Any]]:
    """Read the shards and put the branches of one state back together.

    The shards split the branches of a state between them, so the records of
    the same state have to be merged before anything can be computed on them.
    """
    merged: Dict[Tuple[int, str, int, int], Dict[str, Any]] = {}
    order: List[Tuple[int, str, int, int]] = []
    meta: Dict[str, Any] = {}
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for key in ("config", "offline_ckpt", "online_ckpt", "placebo_ckpt",
                    "gamma", "eps", "eps_reps", "fractions", "waves", "seeds"):
            meta.setdefault(key, payload.get(key))
        for rec in payload.get("records") or []:
            key = (int(rec["seed"]), str(rec["wave"]), int(rec["probe_t"]), int(rec["agent"]))
            if key not in merged:
                merged[key] = {k: v for k, v in rec.items() if k != "branches"}
                merged[key]["branches"] = {}
                order.append(key)
            merged[key]["branches"].update(rec.get("branches") or {})
    return [merged[k] for k in order], meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inputs", action="append", required=True)
    ap.add_argument("--margin", type=float, default=0.05, help="decidable threshold on |Delta|")
    ap.add_argument(
        "--archive",
        default="logs/tcf_archive.json",
        help="archive of the stored states; holds the denominators of the sample",
    )
    ap.add_argument("--out-md", default="logs/tcf_report.md")
    ap.add_argument("--out-json", default="logs/tcf_summary.json")
    args = ap.parse_args()

    records, meta = load_records(args.inputs)
    states = {(r["seed"], r["wave"], r["probe_t"]) for r in records}
    n_agents = max((len(r["greedy_offline"]) for r in records), default=0)
    meta["n_states"] = len(states)
    meta["n_pairs"] = len(states) * n_agents
    archive_path = Path(args.archive)
    if archive_path.is_file():
        archive = json.loads(archive_path.read_text(encoding="utf-8"))
        if archive.get("n_states"):
            meta["n_states"] = int(archive["n_states"])
            meta["n_pairs"] = int(archive.get("n_pairs", meta["n_states"] * n_agents))
            meta["n_agents"] = int(archive.get("n_agents", n_agents))
    meta["n_jobs"] = sum(len(r.get("branches") or {}) for r in records)
    meta["n_dropped"] = sum(
        1 for r in records for v in (r.get("branches") or {}).values() if v is None
    )
    margin = float(args.margin)

    rows: List[Dict[str, Any]] = []
    n_incomplete = 0
    for rec in records:
        g_off_old = branch_g(rec, "main", "offline", "old")
        g_off_new = branch_g(rec, "main", "offline", "new")
        g_on_old = branch_g(rec, "main", "online", "old")
        g_on_new = branch_g(rec, "main", "online", "new")
        if None in (g_off_old, g_off_new, g_on_old, g_on_new):
            n_incomplete += 1
            continue
        row = {
            "cluster": f"{rec['seed']}:{rec['wave']}",
            "seed": rec["seed"],
            "wave": rec["wave"],
            "probe_t": rec["probe_t"],
            "agent": rec["agent"],
            "frac": rec.get("frac"),
            "teammate_disagree": bool(rec.get("teammate_disagree")),
            "q_gap": rec.get("q_gap"),
            "delta_off": g_off_new - g_off_old,
            "delta_on": g_on_new - g_on_old,
            "g_off_old": g_off_old,
            "g_off_new": g_off_new,
            "g_on_old": g_on_old,
            "g_on_new": g_on_new,
        }
        g_pl_old = branch_g(rec, "placebo", "placebo", "old")
        g_pl_new = branch_g(rec, "placebo", "placebo", "new")
        if None not in (g_pl_old, g_pl_new):
            row["delta_placebo"] = g_pl_new - g_pl_old
        g_b_off = branch_g(rec, "baseline", "offline", "free")
        g_b_on = branch_g(rec, "baseline", "online", "free")
        if None not in (g_b_off, g_b_on):
            row["mixed_cost"] = g_b_off - g_b_on
        div = teammate_divergence(rec, "main", "offline", "online", "old")
        if div is not None:
            row["team_divergence"] = div
        pdiv = probe_step_divergence(rec)
        if pdiv is not None:
            row["probe_divergence"] = pdiv
        rows.append(row)

    decided = [r for r in rows if abs(r["delta_off"]) > margin and abs(r["delta_on"]) > margin]
    ties = len(rows) - len(decided)
    clusters = [r["cluster"] for r in decided]
    flips = [r["delta_off"] * r["delta_on"] < 0 for r in decided]
    old_wins_off = [r["delta_off"] < 0 for r in decided]
    old_wins_on = [r["delta_on"] < 0 for r in decided]

    flip_rate = clustered_rate(flips, clusters)
    old_rate_off = clustered_rate(old_wins_off, clusters)
    old_rate_on = clustered_rate(old_wins_on, clusters)

    # 同一个读数的两种口径：以全部考察时刻为分母（打平算旧动作没有占优），
    # 以及只看两个动作有明确差别的时刻。两者的分母不同，报告里必须写清楚。
    all_clusters = [r["cluster"] for r in rows]

    def three_way(key: str) -> Dict[str, Any]:
        """旧动作明显更好 / 新动作明显更好 / 没差别，各占多少考察时刻。"""
        counts = {"old_better": 0, "new_better": 0, "tie": 0}
        for r in rows:
            d = r[key]
            if abs(d) <= margin:
                counts["tie"] += 1
            elif d < 0:
                counts["old_better"] += 1
            else:
                counts["new_better"] += 1
        n = max(1, len(rows))
        return {
            "n": len(rows),
            "old_better": counts["old_better"],
            "new_better": counts["new_better"],
            "tie": counts["tie"],
            "old_better_share": counts["old_better"] / n,
            "new_better_share": counts["new_better"] / n,
            "tie_share": counts["tie"] / n,
        }

    split_off = three_way("delta_off")
    split_on = three_way("delta_on")
    old_rate_off_all = clustered_rate(
        [r["delta_off"] < -margin for r in rows], all_clusters
    )
    old_rate_on_all = clustered_rate(
        [r["delta_on"] < -margin for r in rows], all_clusters
    )
    per_cluster_old: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for r in rows:
        per_cluster_old[r["cluster"]].append(
            (
                1.0 if r["delta_off"] < -margin else 0.0,
                1.0 if r["delta_on"] < -margin else 0.0,
            )
        )
    if per_cluster_old:
        _a = np.array([float(np.mean([x[0] for x in v])) for v in per_cluster_old.values()])
        _b = np.array([float(np.mean([x[1] for x in v])) for v in per_cluster_old.values()])
        _d = _a - _b
        _se = float(_d.std(ddof=1) / math.sqrt(_d.size)) if _d.size > 1 else 0.0
        old_rate_paired = {
            "n_points": len(rows),
            "n_clusters": int(_d.size),
            "diff": float(_d.mean()),
            "se": _se,
            "ci95": [float(_d.mean() - 1.96 * _se), float(_d.mean() + 1.96 * _se)],
        }
    else:
        old_rate_paired = {"n_points": 0, "n_clusters": 0}

    placebo_rows = [r for r in rows if "delta_placebo" in r]
    placebo_decided = [
        r for r in placebo_rows
        if abs(r["delta_off"]) > margin and abs(r["delta_placebo"]) > margin
    ]
    placebo_flips = [
        r["delta_off"] * r["delta_placebo"] < 0 for r in placebo_decided
    ]
    placebo_rate = clustered_rate(
        placebo_flips, [r["cluster"] for r in placebo_decided]
    )

    cost_off = clustered_mean([abs(r["delta_off"]) for r in decided], clusters)
    cost_on = clustered_mean([abs(r["delta_on"]) for r in decided], clusters)
    cost_shift = clustered_mean(
        [abs(r["delta_on"]) - abs(r["delta_off"]) for r in decided], clusters
    )
    mixed_rows = [r for r in rows if "mixed_cost" in r]
    mixed_cost = clustered_mean(
        [r["mixed_cost"] for r in mixed_rows], [r["cluster"] for r in mixed_rows]
    )

    # ----- subgroup readings ------------------------------------------------ #
    def subgroup(predicate) -> Dict[str, Any]:
        subset = [r for r in decided if predicate(r)]
        if not subset:
            return {"n": 0}
        sub_clusters = [r["cluster"] for r in subset]
        sub_flips = [r["delta_off"] * r["delta_on"] < 0 for r in subset]
        return {
            "n": len(subset),
            "flip": clustered_rate(sub_flips, sub_clusters),
            "old_wins_off": clustered_rate([r["delta_off"] < 0 for r in subset], sub_clusters),
            "old_wins_on": clustered_rate([r["delta_on"] < 0 for r in subset], sub_clusters),
            "cost_off": clustered_mean([abs(r["delta_off"]) for r in subset], sub_clusters),
            "cost_on": clustered_mean([abs(r["delta_on"]) for r in subset], sub_clusters),
        }

    subgroups = {
        "a teammate disagrees at this position": subgroup(lambda r: r["teammate_disagree"]),
        "no teammate disagrees at this position": subgroup(
            lambda r: not r["teammate_disagree"]
        ),
        "teammate actions differ at the stored position": subgroup(
            lambda r: r.get("probe_divergence", 0.0) > 0.0
        ),
        "teammate actions identical at the stored position": subgroup(
            lambda r: r.get("probe_divergence", 1.0) == 0.0
        ),
    }
    for agent in sorted({r["agent"] for r in decided}):
        subgroups[f"evaluated agent {agent}"] = subgroup(
            lambda r, a=agent: r["agent"] == a
        )
    for wave in sorted({r["wave"] for r in decided}):
        label = "greedy rollout" if wave == "greedy" else "noisy rollout"
        subgroups[f"rollout mode: {label}"] = subgroup(lambda r, w=wave: r["wave"] == w)
    fracs = np.array([r["frac"] for r in decided], dtype=np.float64)
    if fracs.size:
        edges = np.quantile(fracs, [0.0, 0.25, 0.5, 0.75, 1.0])
        for i in range(4):
            lo, hi = edges[i], edges[i + 1]
            name = f"episode progress quartile {i + 1} [{lo:.2f}, {hi:.2f}]"
            subgroups[name] = subgroup(
                lambda r, lo=lo, hi=hi, i=i: (
                    (r["frac"] >= lo and r["frac"] <= hi)
                    if i == 3 else (r["frac"] >= lo and r["frac"] < hi)
                )
            )
    gaps = np.array(
        [r["q_gap"] for r in decided if r.get("q_gap") is not None], dtype=np.float64
    )
    if gaps.size:
        edges = np.quantile(gaps, [0.0, 0.25, 0.5, 0.75, 1.0])
        for i in range(4):
            lo, hi = edges[i], edges[i + 1]
            name = f"offline preference margin quartile {i + 1} [{lo:.3f}, {hi:.3f}]"
            subgroups[name] = subgroup(
                lambda r, lo=lo, hi=hi, i=i: (
                    r.get("q_gap") is not None
                    and (r["q_gap"] >= lo and r["q_gap"] <= hi)
                    if i == 3 else (
                        r.get("q_gap") is not None
                        and r["q_gap"] >= lo and r["q_gap"] < hi
                    )
                )
            )

    # ----- dose response ---------------------------------------------------- #
    div_rows = [r for r in decided if r.get("team_divergence") is not None]
    div_x = [r["team_divergence"] for r in div_rows]
    div_y = [1.0 if r["delta_off"] * r["delta_on"] < 0 else 0.0 for r in div_rows]
    div_r = pearson(div_x, div_y)
    div_bins: List[Dict[str, Any]] = []
    if div_x:
        arr = np.asarray(div_x, dtype=np.float64)
        edges = np.quantile(arr, [0.0, 0.25, 0.5, 0.75, 1.0])
        for i in range(4):
            lo, hi = edges[i], edges[i + 1]
            sel = [
                r for r in div_rows
                if lo <= r["team_divergence"] <= hi if i == 3
            ] if i == 3 else [
                r for r in div_rows if lo <= r["team_divergence"] < hi
            ]
            if not sel:
                continue
            div_bins.append(
                {
                    "bin": f"[{lo:.3f},{hi:.3f}]",
                    "n": len(sel),
                    "flip": clustered_rate(
                        [r["delta_off"] * r["delta_on"] < 0 for r in sel],
                        [r["cluster"] for r in sel],
                    ),
                }
            )

    # ----- noisy continuations ---------------------------------------------- #
    rep_spread: List[float] = []
    rep_flip_agree: List[bool] = []
    for rec in records:
        branches = rec.get("branches") or {}
        reps = sorted({k.split("|")[-1] for k in branches if k.startswith("repeat|")})
        if len(reps) < 2:
            continue
        deltas_off = []
        deltas_on = []
        for rep in reps:
            g1 = branch_g(rec, "repeat", "offline", "old", int(rep))
            g2 = branch_g(rec, "repeat", "offline", "new", int(rep))
            g3 = branch_g(rec, "repeat", "online", "old", int(rep))
            g4 = branch_g(rec, "repeat", "online", "new", int(rep))
            if None in (g1, g2, g3, g4):
                continue
            deltas_off.append(g2 - g1)
            deltas_on.append(g4 - g3)
        if len(deltas_off) < 2:
            continue
        rep_spread.append(float(np.std(deltas_off + deltas_on, ddof=1)))
        rep_flip_agree.append(
            bool(np.sign(deltas_off[0]) * np.sign(deltas_on[0]) < 0)
            == bool(np.sign(deltas_off[1]) * np.sign(deltas_on[1]) < 0)
        )

    # ----- paired comparison against the control ----------------------------- #
    # The main comparison and the control share the same offline-teammate
    # side, so they have to be compared on the same states and paired.
    triple = [
        r for r in rows
        if "delta_placebo" in r
        and abs(r["delta_off"]) > margin
        and abs(r["delta_on"]) > margin
        and abs(r["delta_placebo"]) > margin
    ]
    per_cluster: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for r in triple:
        main_flip = 1.0 if r["delta_off"] * r["delta_on"] < 0 else 0.0
        ctl_flip = 1.0 if r["delta_off"] * r["delta_placebo"] < 0 else 0.0
        per_cluster[r["cluster"]].append((main_flip, ctl_flip))
    if per_cluster:
        main_means = np.array([float(np.mean([x[0] for x in v])) for v in per_cluster.values()])
        ctl_means = np.array([float(np.mean([x[1] for x in v])) for v in per_cluster.values()])
        diff = main_means - ctl_means
        n_clusters = int(diff.size)
        diff_mean = float(diff.mean())
        diff_se = float(diff.std(ddof=1) / math.sqrt(n_clusters)) if n_clusters > 1 else 0.0
        paired = {
            "n_points": len(triple),
            "n_clusters": n_clusters,
            "main_flip": float(main_means.mean()),
            "control_flip": float(ctl_means.mean()),
            "diff": diff_mean,
            "se": diff_se,
            "ci95": [diff_mean - 1.96 * diff_se, diff_mean + 1.96 * diff_se],
        }
    else:
        paired = {"n_points": 0, "n_clusters": 0}

    # Which way does a flip point?  "old got worse" means the old action was
    # better next to the old team and worse next to the new one.
    main_worse = sum(1 for r in triple if r["delta_off"] < 0 and r["delta_on"] > 0)
    main_better = sum(1 for r in triple if r["delta_off"] > 0 and r["delta_on"] < 0)
    ctl_worse = sum(1 for r in triple if r["delta_off"] < 0 and r["delta_placebo"] > 0)
    ctl_better = sum(1 for r in triple if r["delta_off"] > 0 and r["delta_placebo"] < 0)
    directions = {
        "net_old_worse": main_worse - ctl_worse,
        "net_old_better": main_better - ctl_better,
        "unchanged": len(triple) - main_worse - main_better,
        "main_old_worse": main_worse,
        "main_old_better": main_better,
        "main_total": main_worse + main_better,
        "control_old_worse": ctl_worse,
        "control_old_better": ctl_better,
        "control_total": ctl_worse + ctl_better,
    }

    summary = {
        "margin": margin,
        "n_records": len(records),
        "n_rows": len(rows),
        "n_incomplete": n_incomplete,
        "n_decided": len(decided),
        "n_ties": ties,
        "n_clusters": len(set(clusters)),
        "flip_rate": flip_rate,
        "placebo_flip_rate": placebo_rate,
        "old_wins_offline": old_rate_off,
        "old_wins_online": old_rate_on,
        "old_wins_offline_all_points": old_rate_off_all,
        "old_wins_online_all_points": old_rate_on_all,
        "three_way_offline": split_off,
        "three_way_online": split_on,
        "old_wins_paired_difference": old_rate_paired,
        "cost_offline": cost_off,
        "cost_online": cost_on,
        "cost_shift": cost_shift,
        "mixed_team_cost": mixed_cost,
        "probe_step_divergence_mean": (
            float(np.mean([r["probe_divergence"] for r in rows if "probe_divergence" in r]))
            if any("probe_divergence" in r for r in rows) else None
        ),
        "share_probe_step_teammates_differ": (
            float(np.mean([1.0 for r in rows if r.get("probe_divergence", 0.0) > 0.0]))
            if any("probe_divergence" in r for r in rows) else None
        ),
        "team_divergence_mean": (
            float(np.mean([r["team_divergence"] for r in rows if "team_divergence" in r]))
            if any("team_divergence" in r for r in rows) else None
        ),
        "divergence_flip_r": div_r,
        "divergence_bins": div_bins,
        "subgroups": subgroups,
        "repeat_spread_median": float(np.median(rep_spread)) if rep_spread else None,
        "repeat_flip_agreement": (
            float(np.mean(rep_flip_agree)) if rep_flip_agree else None
        ),
        "paired_vs_control": paired,
        "flip_directions": directions,
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ----- report ----------------------------------------------------------- #
    lines: List[str] = []
    w = lines.append
    w("# Teammate-conditioned action preference: protocol and results")
    w("")
    w("## 1. Setup")
    w("")
    w("| Item | Value |")
    w("|---|---|")
    w("| Task | SMAC v1, 5m_vs_6m, 5 agents, 12 legal actions |")
    w(f"| Offline policy (check point) | `{meta.get('offline_ckpt')}` |")
    w(f"| Online policy (check point) | `{meta.get('online_ckpt')}` |")
    w(f"| Control policy (check point) | `{meta.get('placebo_ckpt')}` |")
    w(f"| Discount | {meta.get('gamma')} |")
    w(f"| Exploration rate in the noisy continuation | {meta.get('eps')} |")
    w(f"| Environment seeds | {meta.get('seeds')} |")
    w(f"| Rollout modes | {', '.join(meta.get('waves') or [])} |")
    w(f"| Archive positions (fraction of episode) | {', '.join(str(f) for f in (meta.get('fractions') or []))} |")
    w(f"| Repetitions per main branch with a noisy continuation | {meta.get('eps_reps')} |")
    w("")
    w("## 2. State sampling and selection")
    w("")
    w("Episodes were generated by the online policy. Two rollout modes were used: greedy "
      "(every step takes the greedy legal action) and noisy (at each step every agent takes a "
      "uniformly random legal action with probability 0.3). At four positions of every episode "
      "(20%, 40%, 60% and 80% of the episode length) the state, the legal action sets, the "
      "actions executed so far, and the greedy action of every policy for every agent were "
      "stored.")
    w("")
    w("The offline policy was evaluated at those stored states on the same observation and "
      "action history as the online policy. A measurement point is a pair (state, agent) at "
      "which the greedy action of the offline policy and the greedy action of the online "
      "policy differ.")
    w("")
    w("| Item | Value |")
    w("|---|---|")
    w(f"| Archived states | {int(meta.get('n_states', 0))} |")
    w(f"| (state, agent) pairs | {int(meta.get('n_pairs', 0))} |")
    w(f"| Measurement points (disagreement) | {len(records)} |")
    w(f"| Share of pairs with a disagreement | "
      f"{len(records) / max(1, int(meta.get('n_pairs', 1))) * 100:.1f}% |")
    w(f"| Trajectories (seed, rollout mode) | {len(set(clusters))} |")
    w("")
    w("## 3. Branch protocol")
    w("")
    w("Every branch is a fresh environment instance built from the same environment seed. "
      "The stored actions are replayed one by one up to the stored position; the state vector "
      "at that position is then compared with the stored one, and the branch is discarded if "
      "the two differ in any bit. All branches of a measurement point share the same stored "
      "position, the same environment seed, the same prefix and the same continuation policy "
      "of the evaluated agent.")
    w("")
    w("| Branch set | Teammates at and after the stored position | Evaluated agent at the stored position | Evaluated agent afterwards |")
    w("|---|---|---|---|")
    w("| Main | offline policy | old action | online policy |")
    w("| Main | offline policy | new action | online policy |")
    w("| Main | online policy | old action | online policy |")
    w("| Main | online policy | new action | online policy |")
    w("| Control | control policy | old action | online policy |")
    w("| Control | control policy | new action | online policy |")
    w("| Baseline | offline policy | no forced action | online policy |")
    w("| Baseline | online policy | no forced action | online policy |")
    w("| Repetitions | offline / online policy | old / new action | online policy, noisy continuation |")
    w("")
    w("The old action is the greedy action of the offline policy at the stored position, the "
      "new action is the greedy action of the online policy at the same position. The control "
      "branches replace the offline teammates by a second check point of the same offline "
      "training run; the offline-teammate side of the control comparison is the same "
      "pair of main branches. In the repetitions the continuation uses exploration with "
      "probability 0.3 and common random numbers across the four conditions of one repetition.")
    w("")
    w(f"Branch counts: {int(meta.get('n_jobs', 0))} branch replays in total; "
      f"{int(meta.get('n_dropped', 0))} branches were discarded by the bitwise state check.")
    w("")
    w("## 4. Measured quantities")
    w("")
    w("G_T(s, i, a) is the team discounted return from the stored position to the end of the "
      "episode when the evaluated agent i executes action a at the stored position and the "
      "teammates follow policy T; the reward of a step is the mean over agents and the "
      "discount is 0.99. Delta_T = G_T(new action) - G_T(old action). A measurement point is "
      "decided when both |Delta_offline| and |Delta_online| exceed 0.05; otherwise it is a tie. "
      "A flip is a decided point where the signs of Delta_offline and Delta_online differ. "
      "The cost of an action choice is |Delta|. The baseline difference is "
      "G(offline teammates, no forced action) - G(online teammates, no forced action). "
      "Teammate divergence is the share of steps after the stored position where the teammates "
      "take different actions in the two team conditions; probe-step divergence is the share of "
      "teammates whose greedy action at the stored position differs between the offline and the "
      "online policy.")
    w("")
    w("All rates and means are computed per trajectory (seed, rollout mode) and then across "
      "trajectories; the 95% intervals are computed from the standard deviation of the "
      "trajectory-level values. The main comparison and the control comparison are paired on "
      "the measurement points at which all three Delta values are decided.")
    w("")
    w("## 5. Results")
    w("")
    w("### 5.1 Sample")
    w("")
    w("| Item | Value |")
    w("|---|---|")
    w(f"| Measurement points | {len(rows)} |")
    w(f"| Decided | {len(decided)} |")
    w(f"| Ties | {ties} |")
    w(f"| Trajectories | {len(set(clusters))} |")
    w(f"| Measurement points where main, control and baseline are all available | {len(triple)} |")
    w("")
    w("### 5.2 Which action is better")
    w("")
    w("| Teammates | Old action clearly better | New action clearly better | No difference |")
    w("|---|---|---|---|")
    for name, sp in (("offline", split_off), ("online", split_on)):
        w(f"| {name} policy | {sp['old_better']} ({sp['old_better_share'] * 100:.1f}%) | "
          f"{sp['new_better']} ({sp['new_better_share'] * 100:.1f}%) | "
          f"{sp['tie']} ({sp['tie_share'] * 100:.1f}%) |")
    w("")
    w("| Reading | Value | 95% interval | n |")
    w("|---|---|---|---|")
    w(f"| Share of points where the old action is clearly better, offline teammates | "
      f"{fmt_ci(old_rate_off_all)} | — | {old_rate_off_all.get('n')} |")
    w(f"| Share of points where the old action is clearly better, online teammates | "
      f"{fmt_ci(old_rate_on_all)} | — | {old_rate_on_all.get('n')} |")
    w(f"| Share of points where the old action is clearly better, decided points only, offline teammates | "
      f"{fmt_ci(old_rate_off)} | — | {old_rate_off.get('n')} |")
    w(f"| Share of points where the old action is clearly better, decided points only, online teammates | "
      f"{fmt_ci(old_rate_on)} | — | {old_rate_on.get('n')} |")
    if old_rate_paired.get("ci95"):
        w(f"| Paired difference of the old-action share (online minus offline teammates) | "
          f"{old_rate_paired['diff'] * 100:+.1f}% | "
          f"[{old_rate_paired['ci95'][0] * 100:+.1f}, {old_rate_paired['ci95'][1] * 100:+.1f}] | "
          f"{old_rate_paired['n_points']} |")
    w("")
    w("### 5.3 Flip rate")
    w("")
    w("| Reading | Value | 95% interval | n |")
    w("|---|---|---|---|")
    w(f"| Flip rate, offline teammates against online teammates | {fmt_ci(flip_rate)} | — | "
      f"{flip_rate.get('n')} |")
    w(f"| Flip rate, control (offline teammates against the control policy) | "
      f"{fmt_ci(placebo_rate)} | — | {placebo_rate.get('n')} |")
    if paired.get("n_points"):
        w(f"| Flip rate on the paired set, offline teammates against online teammates | "
          f"{paired['main_flip'] * 100:.1f}% | — | {paired['n_points']} |")
        w(f"| Flip rate on the paired set, control | {paired['control_flip'] * 100:.1f}% | — | "
          f"{paired['n_points']} |")
        w(f"| Paired difference | {paired['diff'] * 100:+.1f}% | "
          f"[{paired['ci95'][0] * 100:+.1f}, {paired['ci95'][1] * 100:+.1f}] | "
          f"{paired['n_clusters']} trajectories |")
    w("")
    d = directions
    w("| Accounting of the paired set | Count |")
    w("|---|---|")
    w(f"| Points at which the sign of Delta is unchanged | {d.get('unchanged', 0)} |")
    w(f"| Points at which the old action loses under the online teammates | "
      f"{d['main_old_worse']} |")
    w(f"| Points at which the old action gains under the online teammates | "
      f"{d['main_old_better']} |")
    w(f"| Points at which the old action loses under the control policy | "
      f"{d['control_old_worse']} |")
    w(f"| Points at which the old action gains under the control policy | "
      f"{d['control_old_better']} |")
    w(f"| Difference in the count of losses (online teammates minus control) | "
      f"{d.get('net_old_worse', 0)} |")
    w(f"| Difference in the count of gains (online teammates minus control) | "
      f"{d.get('net_old_better', 0)} |")
    w("")
    w("### 5.4 Magnitudes")
    w("")
    w("| Reading | Value |")
    w("|---|---|")
    w(f"| Median |Delta| with offline teammates | {cost_off.get('mean', float('nan')):.3f} |")
    w(f"| Median |Delta| with online teammates | {cost_on.get('mean', float('nan')):.3f} |")
    w(f"| Mean of |Delta_online| - |Delta_offline| (paired) | {fmt_mean(cost_shift)} |")
    w(f"| Team return of the mixed team minus the team return of the pure online team | "
      f"{fmt_mean(mixed_cost)} |")
    w("")
    w("### 5.5 Differences between the two team conditions")
    w("")
    w("| Reading | Value |")
    w("|---|---|")
    w(f"| Points at which the teammates take different actions at the stored position | "
      f"{summary['share_probe_step_teammates_differ']} |")
    w(f"| Mean share of teammates whose action differs at the stored position | "
      f"{summary['probe_step_divergence_mean']:.4f} |")
    w(f"| Mean share of steps after the stored position with different teammate actions | "
      f"{summary['team_divergence_mean']:.4f} |")
    w(f"| Pearson correlation between the teammate divergence and the flip indicator | "
      f"{summary['divergence_flip_r'] if summary['divergence_flip_r'] is None else round(summary['divergence_flip_r'], 3)} |")
    w("")
    if div_bins:
        w("| Teammate divergence bin | n | Flip rate |")
        w("|---|---|---|")
        for entry in div_bins:
            w(f"| {entry['bin']} | {entry['n']} | {fmt_ci(entry['flip'])} |")
        w("")
    w("### 5.6 Repetitions with a noisy continuation")
    w("")
    w("| Reading | Value |")
    w("|---|---|")
    w(f"| Median standard deviation of Delta across repetitions | "
      f"{summary['repeat_spread_median']:.4f} |")
    w(f"| Share of repetition pairs that give the same flip verdict | "
      f"{summary['repeat_flip_agreement']:.3f} |")
    w("")
    w("### 5.7 Subgroups")
    w("")
    w("The grouping variables are: whether at least one teammate other than the evaluated "
      "agent takes a different action under the offline and the online policy at the stored "
      "position; the evaluated agent index; the rollout mode in which the state was archived; "
      "the position of the stored state in the episode, expressed as the fraction of the "
      "episode length; and the preference margin of the offline policy, that is the gap "
      "between the offline utility of the old action and the offline utility of the new "
      "action at the stored position. The last two are grouped into quartiles of the "
      "decided measurement points.")
    w("")
    w("| Subgroup | n | Flip rate | Old action better, offline teammates | Old action better, online teammates |")
    w("|---|---|---|---|---|")
    for name, entry in subgroups.items():
        if not entry.get("n"):
            continue
        w(f"| {name} | {entry['n']} | {fmt_ci(entry['flip'])} | "
          f"{fmt_ci(entry['old_wins_off'])} | {fmt_ci(entry['old_wins_on'])} |")
    w("")
    w("## 6. Coverage")
    w("")
    w("The measurement covers one map, one offline training run and one online fine-tuning "
      "run of the published OVMSE recipe on that run. The second seed of the matched-protocol "
      "runs reaches 1M environment steps, so no endpoint at 3M steps is available for it. "
      "The states are the ones visited by the online policy on 64 environment seeds, two "
      "rollout modes and four positions per episode.")
    w("")
    w("## 7. Reproduction")
    w("")
    w("```")
    w("python scripts/probe_teammate_condition_flip.py --n-seeds 64 "
      "--waves greedy,epsgreedy --fractions 0.2,0.4,0.6,0.8 --eps-reps 2 "
      "--workers 48 --shard 0/2 --archive-in logs/tcf_archive.json "
      "--out logs/tcf_shard0.json")
    w("python scripts/probe_teammate_condition_flip.py --n-seeds 64 "
      "--waves greedy,epsgreedy --fractions 0.2,0.4,0.6,0.8 --eps-reps 2 "
      "--workers 48 --shard 1/2 --archive-in logs/tcf_archive.json "
      "--out logs/tcf_shard1.json")
    w("python scripts/analyze_teammate_condition_flip.py --in logs/tcf_shard0.json "
      "--in logs/tcf_shard1.json --out-md logs/tcf_report.md --out-json logs/tcf_summary.json")
    w("```")
    w("")
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[out] {args.out_md}\n[out] {args.out_json}")


if __name__ == "__main__":
    main()
