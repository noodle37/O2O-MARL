#!/usr/bin/env python3
"""How the answer moves as the teammates of 5m_vs_6m move further away.

The formal collection measures one "current team" per arm: the team at the end
of the online run.  This script repeats the same measurement with the current
team taken from earlier points of the very same online run, so that the
degrees of change can be lined up against each other.  This is the only place
where degrees of change may be compared, because it is the same map, the same
recipe and the same training trajectory; across maps only the direction may be
compared.

The rules are the ones written down before the collection started
(documentation/experiment_reports/offline_preference_teammate_validity_plan.md):
  * ``S`` is how much smaller the advantage of the offline preference is once
    the teammates have moved on;
  * ``A_on - A_ctl`` has to leave zero out before anything else may be read,
    because it says whether the measurement can tell a real change from noise;
  * intervals come from resampling whole episodes.

Usage:
    python scripts/analyze_prefval_stages.py \
        --root checkpoints/prefval \
        --out-json logs/prefval/stages.json --out-md logs/prefval/stages.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_prefval import (  # noqa: E402
    analyse,
    load_branches,
    load_points,
)

# The stages of the matched-protocol run, in the order the teammates moved.
STAGES = ["t500000", "t1000000", "t1500000", "t2000000", "t2500000"]
ARMS = ["ovmse", "pure_online"]


def condition_dir(root: Path, arm: str, stage: str) -> Path:
    """Where the data of one (arm, stage) lives."""
    if stage == "final":
        return root / f"main_5m_vs_6m_{arm}"
    return root / f"stage_5m_vs_6m_{arm}_{stage}"


def read_condition(directory: Path) -> Optional[Dict]:
    points_files = sorted(str(p) for p in directory.glob("points_*.jsonl"))
    branches_files = sorted(str(p) for p in directory.glob("branches_*.jsonl"))
    if not points_files or not branches_files:
        return None

    points = load_points(points_files)
    branches = load_branches(branches_files)
    result = analyse(points, branches)
    rows = result.get("rows", [])

    # How far the teammates really moved, measured rather than assumed.
    diff_step = [
        p["teammate_diff_at_step"]
        for p in points
        if p.get("teammate_diff_at_step") is not None
    ]
    diff_episode = [
        p["teammate_diff_over_episode"]
        for p in points
        if p.get("teammate_diff_over_episode") is not None
    ]
    flips = [r for r in rows if r.get("decided")]

    return {
        "n_points": len(rows),
        "n_episodes": result.get("S", {}).get("n_clusters", 0),
        "A_off": result.get("A_off"),
        "A_ctl": result.get("A_ctl"),
        "A_on": result.get("A_on"),
        "S": result.get("S"),
        "noise_floor_A_ctl_minus_A_off": result.get("A_ctl_minus_A_off"),
        "h0_entry_A_on_minus_A_ctl": result.get("A_on_minus_A_ctl"),
        "team_cost_offline_minus_online": result.get("team_cost_offline_minus_online"),
        "rank_agreement_offline_teammates": result.get("rank_agreement_offline_teammates"),
        "rank_agreement_online_teammates": result.get("rank_agreement_online_teammates"),
        "flip_fraction": (sum(1 for r in flips if r.get("flip")) / len(flips)) if flips else None,
        "teammate_diff_at_step": float(np.mean(diff_step)) if diff_step else None,
        "teammate_diff_over_episode": float(np.mean(diff_episode)) if diff_episode else None,
    }


def fmt(entry: Optional[Dict]) -> str:
    if not entry or entry.get("n", 0) == 0:
        return "—"
    return f"{entry['mean']:+.4f} [{entry['lo']:+.4f}, {entry['hi']:+.4f}]"


def fmt_pct(value: Optional[float]) -> str:
    if value is None or value != value:
        return "—"
    return f"{value * 100:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="checkpoints/prefval")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    out: Dict[str, Dict] = {"5m_vs_6m": {}}

    for arm in ARMS:
        out["5m_vs_6m"][arm] = {}
        for stage in STAGES + ["final"]:
            directory = condition_dir(root, arm, stage)
            if not directory.is_dir():
                continue
            result = read_condition(directory)
            if result is None:
                continue
            result["directory"] = str(directory)
            out["5m_vs_6m"][arm][stage] = result

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(
            json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    lines: List[str] = []
    lines.append("# 5m_vs_6m：队友走得越远，离线偏好的好处变了多少")
    lines.append("")
    lines.append(
        "每一行都是同一套测量，只是把“现在的队伍”换成同一条在线训练轨迹上更早的档位。"
    )
    lines.append(
        "区间由按局分组的重抽样给出。**在 `A_on - A_ctl` 这一列不成立之前，下面的读数都不能解读**"
        "（方案第四节的 H0）。"
    )
    lines.append("")

    header = (
        "| 队伍所处档位 | 时刻数 | 分歧度(当步) | 分歧度(整局) | "
        "A(离线队友) | A(对照) | A(在线队友) | S | A_on - A_ctl (H0) | 方向反过来 |"
    )
    lines.append(header)
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for arm in ARMS:
        stages = out["5m_vs_6m"].get(arm, {})
        if not stages:
            continue
        lines.append("")
        lines.append(f"**{arm}**")
        lines.append("")
        for stage in STAGES + ["final"]:
            row = stages.get(stage)
            if not row:
                continue
            h0 = row.get("h0_entry_A_on_minus_A_ctl") or {}
            h0_ok = h0.get("n", 0) > 0 and (h0.get("lo", 0) > 0.0 or h0.get("hi", 0) < 0.0)
            h0_text = fmt(h0) + (" ✓" if h0_ok else " ✗")
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    stage,
                    row.get("n_points", 0),
                    fmt_pct(row.get("teammate_diff_at_step")),
                    fmt_pct(row.get("teammate_diff_over_episode")),
                    fmt(row.get("A_off")),
                    fmt(row.get("A_ctl")),
                    fmt(row.get("A_on")),
                    fmt(row.get("S")),
                    h0_text,
                    fmt_pct(row.get("flip_fraction")),
                )
            )

    lines.append("")
    lines.append("说明：")
    lines.append("")
    lines.append(
        "- `S` 是队友变了之后离线偏好的好处变化量，负值表示好处变小（方案第 3.5 节的 H1 看的是它的上界是否小于 0）。"
    )
    lines.append(
        "- `分歧度` 是队友在干预当步、以及从干预当步到整局结束，执行的动作与离线策略不同的比例。"
    )
    lines.append(
        "- `A_on - A_ctl` 检验的是“真换队友”与“换一个几乎一样的存档”能不能分开；它不成立时，"
        "整张表都只能列数，不能下结论。"
    )
    lines.append(
        "- `final` 一行的种子数是正式采集的 192，其余档位是阶段对比的 96；两者的口径在各自的一行里是齐的。"
    )

    text = "\n".join(lines) + "\n"
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
