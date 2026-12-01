#!/usr/bin/env python3
"""Turn the raw records of the offline-preference experiment into readouts.

What comes out of here is what the plan asks for:

  * the advantage of the offline preference over the other candidates, under
    each teammate setting, and how much of it is left once the teammates have
    moved on;
  * how often the verdict reverses, and how large the differences are;
  * the cost to the team as a whole;
  * whether the offline network's own ordering still agrees with what the team
    actually gets.

All intervals are resampling intervals over whole episodes, because the
moments inside one episode are not independent of each other.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# The four candidate actions, in the order the plan lists them.
CANDIDATE_ORDER = ("off_greedy", "on_greedy", "off_second", "random")


def load_points(paths: Sequence[str]) -> List[Dict]:
    """Read the moment records.

    A seed that StarCraft II crashed on is tried again, so the same moment can
    appear more than once.  Only the last record of a moment is kept.
    """
    latest: Dict[Tuple, Dict] = {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    latest[point_key(rec)] = rec
    return list(latest.values())


def load_branches(paths: Sequence[str]) -> List[Dict]:
    """Read the branch records, keeping the last record of each branch."""
    latest: Dict[Tuple, Dict] = {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    key = (
                        rec["seed"], rec["wave"], rec["point_index"], rec["focal"],
                        rec["setting"], rec["candidate"], rec["rep"], rec["eps"],
                    )
                    latest[key] = rec
    return list(latest.values())


def point_key(rec: Dict) -> Tuple:
    return (rec["seed"], rec["wave"], rec["point_index"], rec["focal"])


def build_table(
    points: List[Dict], branches: List[Dict]
) -> Dict[Tuple, Dict[str, Dict[str, float]]]:
    """g[point][setting][candidate] -> the team return of that branch."""
    table: Dict[Tuple, Dict[str, Dict[str, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for rec in branches:
        if rec["discarded"] or rec["g"] is None:
            continue
        if rec["rep"] != 0 or rec["eps"] != 0.0:
            continue  # the deterministic branches are the ones we compare
        key = point_key(rec)
        table[key][rec["setting"]][rec["candidate"]] = float(rec["g"])
    return table


def clustered_ci(
    values: Sequence[float],
    clusters: Sequence[str],
    n_boot: int = 2000,
    seed: int = 12345,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Mean with a bootstrap interval that resamples whole episodes."""
    values = list(values)
    clusters = list(clusters)
    if not values:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    by_cluster: Dict[str, List[float]] = defaultdict(list)
    for value, cluster in zip(values, clusters):
        by_cluster[cluster].append(value)
    keys = sorted(by_cluster)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        sample: List[float] = []
        for i in pick:
            sample.extend(by_cluster[keys[i]])
        means[b] = float(np.mean(sample)) if sample else float("nan")
    means = means[np.isfinite(means)]
    # A two-sided p-value read off the same bootstrap: how often the resampled
    # mean lands on the other side of zero.  Used for the Holm correction.
    if means.size:
        p = 2.0 * min(float(np.mean(means <= 0.0)), float(np.mean(means >= 0.0)))
        p = float(min(max(p, 1.0 / means.size), 1.0))
    else:
        p = float("nan")
    return {
        "mean": float(np.mean(values)),
        "lo": float(np.percentile(means, 100 * alpha / 2)),
        "hi": float(np.percentile(means, 100 * (1 - alpha / 2))),
        "p": p,
        "n": len(values),
        "n_clusters": len(keys),
    }


def spearman(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    """Spearman rank correlation with average ranks for ties."""
    if len(a) < 3:
        return None
    ra = _ranks(a)
    rb = _ranks(b)
    sa, sb = float(np.std(ra)), float(np.std(rb))
    if sa == 0 or sb == 0:
        return None
    return float(np.mean((ra - np.mean(ra)) * (rb - np.mean(rb))) / (sa * sb))


def _ranks(x: Sequence[float]) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    order = np.argsort(arr)
    ranks = np.empty(len(arr), dtype=np.float64)
    i = 0
    while i < len(arr):
        j = i
        while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def analyse(points: List[Dict], branches: List[Dict], threshold: float = 0.05) -> Dict:
    table = build_table(points, branches)
    by_key = {point_key(p): p for p in points}

    rows: List[Dict] = []
    for key, settings in table.items():
        point = by_key.get(key)
        if point is None:
            continue
        off = settings.get("offline", {})
        ctl = settings.get("control", {})
        on = settings.get("online", {})
        if "off_greedy" not in off or "off_greedy" not in on:
            continue
        if "on_greedy" not in off or "on_greedy" not in on:
            continue
        row = {
            "seed": key[0],
            "wave": key[1],
            "point_index": key[2],
            "focal": key[3],
            # the cluster is the episode: the moments inside one episode are
            # not independent, so they have to be resampled together
            "episode": f"{key[0]}:{key[1]}",
            "off_margin": point.get("off_margin"),
            "teammate_diff_at_step": point.get("teammate_diff_at_step"),
            "teammate_diff_over_episode": point.get("teammate_diff_over_episode"),
            "off_rank_of_off_choice": point.get("off_rank_of_off_choice"),
            "off_rank_of_on_choice": point.get("off_rank_of_on_choice"),
        }
        for name, setting in (("off", off), ("ctl", ctl), ("on", on)):
            others = [
                setting[c]
                for c in ("on_greedy", "off_second", "random")
                if c in setting
            ]
            if "off_greedy" in setting and others:
                row[f"A_{name}"] = setting["off_greedy"] - float(np.mean(others))
                row[f"n_others_{name}"] = len(others)
            else:
                row[f"A_{name}"] = None
            row[f"d_{name}"] = (
                setting["off_greedy"] - setting["on_greedy"]
                if "off_greedy" in setting and "on_greedy" in setting
                else None
            )
            row[f"g_off_{name}"] = setting.get("off_greedy")
            row[f"g_on_{name}"] = setting.get("on_greedy")
        if row.get("A_off") is not None and row.get("A_on") is not None:
            row["S"] = row["A_on"] - row["A_off"]
        else:
            row["S"] = None
        if row.get("d_off") is not None and row.get("d_on") is not None:
            decided_off = abs(row["d_off"]) > threshold
            decided_on = abs(row["d_on"]) > threshold
            row["decided"] = bool(decided_off and decided_on)
            row["flip"] = bool(decided_off and decided_on and (row["d_off"] > 0) != (row["d_on"] > 0))
        else:
            row["decided"] = False
            row["flip"] = False
        rows.append(row)

    out: Dict = {"n_points": len(rows)}
    if not rows:
        return out

    clusters = [r["episode"] for r in rows]
    for field in ("A_off", "A_ctl", "A_on", "S", "d_off", "d_on"):
        vals = [r[field] for r in rows if r.get(field) is not None]
        cls = [c for r, c in zip(rows, clusters) if r.get(field) is not None]
        out[field] = clustered_ci(vals, cls)

    # H0: can the measurement tell a real change from noise?
    #
    # There are two ways of swapping the teammates.  Swapping the original
    # offline archive for a second archive of the *same* offline run changes
    # almost nothing, so that difference is the noise floor of a swap.
    # Swapping it for the current team is the real change.  The placebo check
    # asks whether the two can be told apart, i.e. whether the real change
    # (A_on - A_off) is larger than the noise floor (A_ctl - A_off), which is
    # the same as asking whether A_on - A_ctl leaves zero out.
    ctl_minus_off = [
        r["A_ctl"] - r["A_off"]
        for r in rows
        if r.get("A_ctl") is not None and r.get("A_off") is not None
    ]
    ctl_clusters = [
        c
        for r, c in zip(rows, clusters)
        if r.get("A_ctl") is not None and r.get("A_off") is not None
    ]
    out["A_ctl_minus_A_off"] = clustered_ci(ctl_minus_off, ctl_clusters)

    on_minus_ctl = [
        r["A_on"] - r["A_ctl"]
        for r in rows
        if r.get("A_on") is not None and r.get("A_ctl") is not None
    ]
    on_clusters = [
        c
        for r, c in zip(rows, clusters)
        if r.get("A_on") is not None and r.get("A_ctl") is not None
    ]
    out["A_on_minus_A_ctl"] = clustered_ci(on_minus_ctl, on_clusters)

    # the baseline comparison: the same team with different teammates and no
    # forced action, which is what the mixed team costs
    base = defaultdict(dict)
    for rec in branches:
        if rec["discarded"] or rec["g"] is None:
            continue
        if rec["candidate"] != "none" or rec["rep"] != 0 or rec["eps"] != 0.0:
            continue
        base[(rec["seed"], rec["wave"], rec["point_index"])][rec["setting"]] = float(rec["g"])
    diffs, cls = [], []
    for key, settings in base.items():
        if "offline" in settings and "online" in settings:
            diffs.append(settings["offline"] - settings["online"])
            cls.append(f"{key[0]}:{key[1]}")
    out["team_cost_offline_minus_online"] = clustered_ci(diffs, cls)

    # A descriptive reading, not one of the pre-registered hypotheses: the
    # two teammate settings do not have the same size of team return (see the
    # team cost above), so the same difference of team returns can look bigger
    # simply because the episode is worth more.  Dividing by the team's own
    # return at that point shows how much of the advantage is scale.
    base_by_point = {
        key: settings for key, settings in base.items()
    }
    for r in rows:
        b = base_by_point.get((r["seed"], r["wave"], r["point_index"]), {})
        for tag, name in (("off", "offline"), ("on", "online")):
            ref = b.get(name)
            a = r.get(f"A_{tag}")
            if ref is None or a is None or abs(ref) < 1e-9:
                r[f"A_{tag}_norm"] = None
            else:
                r[f"A_{tag}_norm"] = a / abs(ref)
        if r.get("A_off_norm") is not None and r.get("A_on_norm") is not None:
            r["S_norm"] = r["A_on_norm"] - r["A_off_norm"]
        else:
            r["S_norm"] = None
    out["A_off_norm"] = clustered_ci(
        [r["A_off_norm"] for r in rows if r.get("A_off_norm") is not None],
        [c for r, c in zip(rows, clusters) if r.get("A_off_norm") is not None],
    )
    out["A_on_norm"] = clustered_ci(
        [r["A_on_norm"] for r in rows if r.get("A_on_norm") is not None],
        [c for r, c in zip(rows, clusters) if r.get("A_on_norm") is not None],
    )
    out["S_norm"] = clustered_ci(
        [r["S_norm"] for r in rows if r.get("S_norm") is not None],
        [c for r, c in zip(rows, clusters) if r.get("S_norm") is not None],
    )

    # how often the verdict reverses, and the placebo setting for comparison
    def rate(flag: str, subset: Optional[List[Dict]] = None) -> Dict:
        use = subset if subset is not None else rows
        decided = [r for r in use if r["decided"]]
        flips = [r for r in decided if r["flip"]]
        return {
            "decided_points": len(decided),
            "flip_rate": (len(flips) / len(decided)) if decided else float("nan"),
            "n_flips": len(flips),
        }

    out["flip_offline_vs_online"] = rate("flip")
    out["abs_delta_median_offline"] = float(
        np.median([abs(r["d_off"]) for r in rows if r.get("d_off") is not None])
    ) if any(r.get("d_off") is not None for r in rows) else float("nan")
    out["abs_delta_median_online"] = float(
        np.median([abs(r["d_on"]) for r in rows if r.get("d_on") is not None])
    ) if any(r.get("d_on") is not None for r in rows) else float("nan")

    # The offline network's own ordering against what the team really gets.
    #
    # The ordering is the one the offline network gives over the four
    # candidate actions; the "truth" is the team return those same four
    # actions actually produced.  A rank correlation between the two needs at
    # least three actions, so the four candidates are used, not just the two
    # that the offline and the current team happen to pick.
    agree = {"offline": [], "online": []}
    top1 = {"offline": [], "online": []}
    margins: Dict[str, List[Dict]] = defaultdict(list)
    paired_rho: List[Tuple[float, str]] = []  # (rho_on - rho_off, episode)
    for r in rows:
        point = by_key.get((r["seed"], r["wave"], r["point_index"], r["focal"]))
        if point is None or "q_off_legal" not in point:
            continue
        q_legal = point["q_off_legal"]
        row_rho: Dict[str, Optional[float]] = {}
        for tag, setting_name in (("off", "offline"), ("on", "online")):
            measured = table.get(
                (r["seed"], r["wave"], r["point_index"], r["focal"]), {}
            ).get(setting_name, {})
            actions = []
            q_vals = []
            g_vals = []
            for name in CANDIDATE_ORDER:
                gv = measured.get(name)
                act = point["candidates"].get(name)
                if gv is None or act is None:
                    continue
                if act >= len(q_legal) or q_legal[act] is None:
                    continue
                actions.append(act)
                q_vals.append(float(q_legal[act]))
                g_vals.append(float(gv))
            if len(actions) < 3:
                row_rho[tag] = None
                continue
            rho = spearman(q_vals, g_vals)
            row_rho[tag] = rho
            if rho is not None:
                agree["offline" if tag == "off" else "online"].append(rho)
            # does the offline network's favourite of the four also win in the
            # team return?
            by_q = int(np.argmax(q_vals))
            by_g = int(np.argmax(g_vals))
            hit = 1.0 if by_q == by_g else 0.0
            top1["offline" if tag == "off" else "online"].append(hit)
            if r.get("off_margin") is not None:
                margins[tag].append({"margin": r["off_margin"], "hit": hit, "rho": rho})
        # the paired version: the same moment measured under the two teammate
        # settings, so the difference of the two agreements is a paired read
        if row_rho.get("off") is not None and row_rho.get("on") is not None:
            paired_rho.append((row_rho["on"] - row_rho["off"], r["episode"]))

    out["rank_agreement_offline_teammates"] = (
        float(np.mean(agree["offline"])) if agree["offline"] else float("nan")
    )
    out["rank_agreement_online_teammates"] = (
        float(np.mean(agree["online"])) if agree["online"] else float("nan")
    )
    out["rank_agreement_paired_difference"] = (
        float(np.mean(np.array(agree["online"]) - np.array(agree["offline"])))
        if agree["online"] and agree["offline"] and len(agree["online"]) == len(agree["offline"])
        else float("nan")
    )
    # the same difference, but with an interval that resamples whole episodes
    out["rank_agreement_paired_difference_ci"] = clustered_ci(
        [v for v, _ in paired_rho], [c for _, c in paired_rho]
    )
    out["top1_hit_rate_offline_teammates"] = (
        float(np.mean(top1["offline"])) if top1["offline"] else float("nan")
    )
    out["top1_hit_rate_online_teammates"] = (
        float(np.mean(top1["online"])) if top1["online"] else float("nan")
    )

    # How noisy is one single measurement?  The same moment was measured twice
    # with a noisy continuation; the two answers give a direct handle on how
    # large a difference has to be before it means anything.
    repeat_gap: Dict[Tuple, Dict[int, float]] = defaultdict(dict)
    for rec in branches:
        if rec["discarded"] or rec["g"] is None:
            continue
        if rec["rep"] == 0 or float(rec["eps"]) == 0.0:
            continue
        key = (rec["seed"], rec["wave"], rec["point_index"], rec["focal"],
               rec["setting"], rec["candidate"])
        repeat_gap[key][int(rec["rep"])] = float(rec["g"])
    gaps = [abs(v[1] - v[2]) for v in repeat_gap.values() if 1 in v and 2 in v]
    out["repeat_gap_mean"] = float(np.mean(gaps)) if gaps else float("nan")
    out["repeat_gap_median"] = float(np.median(gaps)) if gaps else float("nan")
    out["repeat_gap_n"] = len(gaps)

    # the same thing, split by how large the offline network's margin was
    out["by_margin"] = {}
    for tag in ("off", "on"):
        entries = margins.get(tag, [])
        if not entries:
            continue
        edges = [0.0, 0.03, 0.08, 0.19, float("inf")]
        buckets = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = [e for e in entries if lo <= e["margin"] < hi]
            if not sel:
                continue
            rhos = [e["rho"] for e in sel if e["rho"] is not None]
            buckets.append(
                {
                    "margin_lo": lo,
                    "margin_hi": None if hi == float("inf") else hi,
                    "n": len(sel),
                    "top1_hit_rate": float(np.mean([e["hit"] for e in sel])),
                    "rank_agreement": float(np.mean(rhos)) if rhos else float("nan"),
                }
            )
        out["by_margin"][tag] = buckets

    out["rows"] = rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--points", nargs="+", required=True)
    ap.add_argument("--branches", nargs="+", required=True)
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args()

    points = load_points(args.points)
    branches = load_branches(args.branches)
    result = analyse(points, branches, threshold=args.threshold)

    printable = {k: v for k, v in result.items() if k != "rows"}
    printable["n_rows_written"] = len(result.get("rows", []))
    print(json.dumps(printable, indent=2, ensure_ascii=False))

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    if args.out_md:
        lines = [
            "# 离线动作偏好在队友变化后的读数",
            "",
            f"考察点 {result.get('n_points', 0)} 个。",
            "",
            "| 读数 | 值 | 95% 区间 |",
            "|---|---:|---|",
        ]
        for field, label in (
            ("A_off", "离线偏好动作的优势（队友用离线策略）"),
            ("A_ctl", "离线偏好动作的优势（队友用对照存档）"),
            ("A_on", "离线偏好动作的优势（队友用在线策略）"),
            ("S", "队友变化后优势的减少量"),
            ("d_off", "离线动作减在线动作（队友用离线策略）"),
            ("d_on", "离线动作减在线动作（队友用在线策略）"),
            ("team_cost_offline_minus_online", "混合队相对纯在线队的整队回报差"),
            ("A_ctl_minus_A_off", "对照设定与真正替换的差值（流程可信度检查）"),
        ):
            entry = result.get(field)
            if isinstance(entry, dict):
                lines.append(
                    f"| {label} | {entry['mean']:.4f} | [{entry['lo']:.4f}, {entry['hi']:.4f}] |"
                )
        flip = result.get("flip_offline_vs_online", {})
        lines += [
            "",
            f"可判定考察点 {flip.get('decided_points', 0)} 个，方向反过来的比例 "
            f"{flip.get('flip_rate', float('nan')):.3f}。",
            "",
            f"局部排序与团队收益的一致程度：队友用离线策略 "
            f"{result.get('rank_agreement_offline_teammates', float('nan')):.3f}，"
            f"队友用在线策略 {result.get('rank_agreement_online_teammates', float('nan')):.3f}。",
            "",
            f"离线网络的首选同时也是团队收益的首选的比例：队友用离线策略 "
            f"{result.get('top1_hit_rate_offline_teammates', float('nan')):.3f}，"
            f"队友用在线策略 {result.get('top1_hit_rate_online_teammates', float('nan')):.3f}。",
        ]
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
