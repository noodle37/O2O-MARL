"""Ground-truth ordering flip between continuation policies (5m_vs_6m).

Question this answers: if the team (teammates + own continuation) changes, does
the *true* ordering of a fixed pair of joint actions flip?

Why a separate script: `scripts/analyze_rank_temporal.py` reports a "flip rate"
that is the flip of the *concordance verdict* (teacher ranking vs ground truth),
i.e. "is the teacher right under this arm". That is not the same quantity as
"did the better action change". This script computes the latter directly:

    GT ordering sign(r) = sign(g_a - g_b)   (discounted return of the two
    forced joint actions under the arm's continuation policy)

and counts how often that sign differs between two arms on the same
(state, action-pair) key.

Causality note: SMAC v1 is deterministic and each forced branch is replayed
once, so a flip is not Monte-Carlo noise -- it is the deterministic consequence
of changing the continuation policy. But the continuation policy governs the
*whole team* after the probe step (including the evaluated agent's own future
actions), so this measures team-condition sensitivity, not teammate-only
sensitivity.

Usage:
    python scripts/analyze_gt_order_flip.py \
        --in logs/rank_temporal_batch1.json \
        --in logs/rank_temporal_batch2.json \
        --out logs/gt_order_flip_analysis.txt
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

# Arms in chronological order (offline teacher first, then the online lineage).
ARM_ORDER = ["A", "B", "t0", "fork1M", "cont3M", "off3M", "decay3M",
              "main500k", "main1M", "main1M5", "main2M", "main2M5", "main3M"]


def load_records(paths: list[str]) -> list[dict]:
    out: list[dict] = []
    for p in paths:
        doc = json.loads(Path(p).read_text(encoding="utf-8"))
        for v in doc.values():
            if isinstance(v, list) and v and isinstance(v[0], dict) and "joint_a" in v[0]:
                out.extend(v)
                break
    return out


def pair_key(r: dict) -> tuple:
    # Same identity rule as scripts/analyze_rank_temporal.py::_pair_key.
    return (r["cluster"], r["t"], r["kind"], tuple(r["joint_a"]), tuple(r["joint_b"]))


def gt_sign(r: dict) -> int:
    """Sign of the true ordering (which forced joint action actually pays off)."""
    d = r["g_a"] - r["g_b"]
    return (d > 0) - (d < 0)


def teacher_sign(r: dict) -> int:
    """Teacher's (offline, frozen) preference between the two joint actions."""
    d = r["q_a"] - r["q_b"]
    return (d > 0) - (d < 0)


def flip_stats(arms: dict[str, dict], a: str, b: str) -> dict | None:
    """Flip rate of the ground-truth ordering between two arms, clustered by trajectory."""
    common = [k for k in arms[a].keys() & arms[b].keys()
              if gt_sign(arms[a][k]) != 0 and gt_sign(arms[b][k]) != 0]
    if not common:
        return None
    per: dict[str, list[int]] = defaultdict(list)
    for k in common:
        per[k[0]].append(1 if gt_sign(arms[a][k]) != gt_sign(arms[b][k]) else 0)
    means = [sum(c) / len(c) for c in per.values()]
    m = sum(means) / len(means)
    se = math.sqrt(sum((x - m) ** 2 for x in means) / (len(means) - 1) / len(means))
    flipped = [k for k in common if gt_sign(arms[a][k]) != gt_sign(arms[b][k])]
    # Teacher correctness switch: right under one arm, wrong under the other.
    switched = sum(1 for k in common
                   if (teacher_sign(arms[a][k]) == gt_sign(arms[a][k]))
                   != (teacher_sign(arms[b][k]) == gt_sign(arms[b][k])))
    # How far the two teams' outcomes diverge on the same forced branch.
    divergence = st.median([abs(arms[a][k]["g_a"] - arms[b][k]["g_a"]) for k in common])
    margin_flip = st.median([abs(arms[a][k]["g_a"] - arms[a][k]["g_b"]) for k in flipped]) if flipped else float("nan")
    margin_keep = st.median([abs(arms[a][k]["g_a"] - arms[a][k]["g_b"])
                             for k in common if k not in set(flipped)])
    return {"n": len(common), "flip": m, "se": se,
            "ci": [m - 1.96 * se, m + 1.96 * se],
            "n_flip": len(flipped), "switch": switched / len(common),
            "divergence": divergence,
            "margin_flip": margin_flip, "margin_keep": margin_keep}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", action="append", required=True)
    ap.add_argument("--out", default="logs/gt_order_flip_analysis.txt")
    ap.add_argument("--kind", default="algorithm",
                    help="pair kind to restrict to (default: algorithm); 'all' = every kind")
    args = ap.parse_args()

    records = load_records(args.inputs)
    if args.kind != "all":
        records = [r for r in records if r.get("kind") == args.kind]
    arms: dict[str, dict] = {}
    for r in records:
        arms.setdefault(r["cont"], {})[pair_key(r)] = r
    present = [a for a in ARM_ORDER if a in arms]
    present += [a for a in arms if a not in present]

    lines: list[str] = []
    w = lines.append
    w("== GT ordering flip between continuation arms (kind=%s) ==" % args.kind)
    w("   flip = sign(g_a - g_b) differs between the two arms on the same (state, pair)")
    w("   SE clustered by trajectory (seed:wave);  n = decided pairs with non-zero |dG| in both arms")
    w("")
    w("%-20s %6s %8s %20s %14s %14s %10s" %
      ("arm pair", "n", "flip", "95% CI", "divergence", "margin(flip)", "teacher switch"))
    rows = []
    for i, a in enumerate(present):
        for b in present[i + 1:]:
            s = flip_stats(arms, a, b)
            if s is None:
                continue
            rows.append((f"{a}->{b}", s))
    for name, s in sorted(rows, key=lambda x: -x[1]["flip"]):
        w("%-20s %6d %7.1f%%   [%+.3f,%+.3f] %14.2f %14.2f %9.1f%%" %
          (name, s["n"], 100 * s["flip"], s["ci"][0], s["ci"][1],
           s["divergence"], s["margin_flip"], 100 * s["switch"]))
    w("")
    w("== dose-response: divergence from arm A vs flip rate ==")
    pts = []
    for b in present:
        if b == "A" or "A" not in arms:
            continue
        s = flip_stats(arms, "A", b)
        if s:
            pts.append((s["divergence"], s["flip"], b))
    for div, flip, b in sorted(pts):
        w("  divergence %5.2f   flip %5.1f%%   (A vs %s)" % (div, 100 * flip, b))
    if len(pts) > 2:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
        w("  Pearson r(divergence, flip) = %+.3f over %d arms" % (num / den, len(pts)))

    text = "\n".join(lines) + "\n"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
