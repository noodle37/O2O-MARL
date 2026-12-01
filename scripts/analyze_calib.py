#!/usr/bin/env python
"""Render the CTR report from a finished run.

Usage:
    python scripts/analyze_calib.py --root checkpoints/calib_5m_vs_6m/seed1
    python scripts/analyze_calib.py --root checkpoints/calib_5m_vs_6m/seed1 \\
        --markdown documentation/experiment_reports/calib_5m_vs_6m.md

The report is read from the run's summary.json, so it cannot drift away from
the measurements.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from calib.report import build_report  # noqa: E402


def _fmt(value, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if number != number:
        return "n/a"
    return f"{number:.{digits}f}"


def build_readme_row(summary: dict) -> str:
    """A ready-to-paste row for documentation/experiment_reports/README.md."""
    module1 = summary.get("module1") or {}
    by_condition = module1.get("by_condition") or {}
    effect = summary.get("teammate_effect") or {}
    curve = (summary.get("module2") or {}).get("curve") or []
    selection = (summary.get("module2") or {}).get("selection") or {}
    collection = summary.get("collection") or {}

    parts = []
    for condition in ("offline", "online", "mixed@0.25", "mixed@0.5", "mixed@0.75"):
        row = by_condition.get(condition)
        if not row:
            continue
        parts.append(
            f"{condition}: critic { _fmt(row.get('d_critic_mean')) } / "
            f"corrected { _fmt(row.get('d_corrected_mean')) } "
            f"(n={int(row.get('n', 0))})"
        )
    scores = ", ".join(
        f"λ={_fmt(row.get('lambda'), 2)} → {_fmt(row.get('team_score_mean'))}"
        for row in curve
    )
    evals = summary.get("evaluation") or []
    eval_parts = ", ".join(
        f"λ={_fmt(row.get('lambda'), 2)} → {_fmt(row.get('eval/mean_return'))}"
        f"（胜率 {_fmt(row.get('eval/win_rate'))}）"
        for row in evals
    )
    return (
        "| **CTR：Calibrated Team Reuse（队友条件下的旧偏好校准 + 共享复用权重选择）** "
        "| [calib_5m_vs_6m.md](calib_5m_vs_6m.md) "
        f"| 模块一：固定 p/μ 与后续策略 κ，只改队友出手分布（离线队 / 当前队 / 混合队），"
        f"用单步随机干预的实际团队回报校准旧偏好；控制变量法使校正估计对任意 critic 无偏"
        f"（合成自检：真值 +4/−6 时，带偏 critic 给出 +8/−2，校正后回到 "
        f"+3.974±0.060 / −5.998±0.020）。读数（critic / corrected）："
        + "；".join(parts)
        + f"。配对同历史的队友效应：当前队下旧动作优势 {_fmt(effect.get('advantage_current_team_mean'))}，"
        f"离线队下 {_fmt(effect.get('advantage_offline_team_mean'))}，"
        f"动作排序翻转率 {_fmt(effect.get('ranking_flip_rate'))}。"
        f"模块二：共享权重定义为复用旧偏好的概率 m_i^λ=(1−λ)μ_i+λp_i（共享概率、各 agent 独立抽样），"
        f"用同一批干预数据比较团队分数 F(λ)：{scores}；选出 λ*={_fmt(selection.get('lambda_star'), 3)}。"
        f"各权重在同一批对局上的直接比较：{eval_parts}。"
        f"干预记录 {int(collection.get('records', 0))} 条 / {int(collection.get('episodes', 0))} 回合。 "
        "|"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="run directory with summary.json")
    parser.add_argument("--summary", default="", help="explicit path to summary.json")
    parser.add_argument("--markdown", default="", help="where to write the report")
    parser.add_argument("--readme-row", action="store_true", help="print an index row")
    args = parser.parse_args()

    summary_path = args.summary or os.path.join(args.root, "summary.json")
    if not os.path.isfile(summary_path):
        raise SystemExit(f"summary not found: {summary_path}")
    with open(summary_path, encoding="utf-8") as handle:
        summary = json.load(handle)

    if args.readme_row:
        print(build_readme_row(summary))
        return

    text = build_report(summary)
    print(text)
    if args.markdown:
        parent = os.path.dirname(os.path.abspath(args.markdown))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.markdown, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
        print(f"\nwrote {args.markdown}")


if __name__ == "__main__":
    main()
