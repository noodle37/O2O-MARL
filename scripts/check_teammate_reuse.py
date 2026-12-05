#!/usr/bin/env python3
"""Check whether the current workspace reproduces the earlier teammate run.

The earlier run (checkpoints/sage_val_uniform_5m_vs_6m/seed1/online.jsonl) was
produced before the workspace changed. A short run with the current code and
the same partition has to reproduce its evaluation points, otherwise the
earlier log cannot be reused as the teammate condition.

Usage:
    /home/jxy/miniconda3/envs/marlr/bin/python scripts/check_teammate_reuse.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REFERENCE_LOG = "checkpoints/sage_val_uniform_5m_vs_6m/seed1/online.jsonl"
RECHECK_LOG = "checkpoints/sage_partition_teammate_reuse_check/seed1/online.jsonl"


def eval_points(path: Path) -> list[tuple[int, float]]:
    points = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "evaluation/win_rate" in row:
                points.append((int(float(row["t_env"])), float(row["evaluation/win_rate"])))
    points.sort()
    return points


def main() -> None:
    reference = eval_points(ROOT / REFERENCE_LOG)
    recheck = eval_points(ROOT / RECHECK_LOG)
    n = min(len(reference), len(recheck))
    same_t = [reference[i][0] == recheck[i][0] for i in range(n)]
    same_w = [reference[i][1] == recheck[i][1] for i in range(n)]
    print(f"reference points: {len(reference)}, recheck points: {len(recheck)}, compared: {n}")
    print(f"identical t_env: {sum(same_t)}/{n}")
    print(f"identical win_rate: {sum(same_w)}/{n}")
    mismatches = [
        (i, reference[i], recheck[i])
        for i in range(n)
        if reference[i] != recheck[i]
    ]
    for index, ref, new in mismatches[:10]:
        print(f"  mismatch at index {index}: reference={ref} recheck={new}")
    result = {
        "reference_points": len(reference),
        "recheck_points": len(recheck),
        "compared": n,
        "identical_t_env": int(sum(same_t)),
        "identical_win_rate": int(sum(same_w)),
        "mismatches": mismatches,
    }
    out_path = ROOT / "checkpoints" / "sage_partition_teammate_reuse_check" / "reuse_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(f"[saved] {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
