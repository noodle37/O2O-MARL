#!/usr/bin/env python3
"""Put the readouts of every condition side by side and apply the rules.

The rules were written down before the formal collection started; they are in
``documentation/experiment_reports/offline_preference_teammate_validity_plan.md``.
This script only carries them out, so nothing can be changed after seeing the
numbers.

  H0  the placebo setting (another archive of the same offline run) against the
      real replacement (the current team): if the two cannot be told apart,
      the measurement cannot separate a real change from ordinary noise, and
      nothing below may be interpreted.
  H1  the advantage of the offline preference is smaller once the teammates
      have moved on: the interval of S must lie below zero.
  H2  the offline network's own ordering agrees less well with what the team
      really gets: the paired difference of the two agreements must be negative
      and its interval must leave zero out.
  H3  the degradation is worse in the arm that uses no offline mechanism in the
      online phase: the difference of S between the two arms must leave zero
      out.

Every interval comes from resampling whole episodes, because the moments
inside one episode are not independent.  The main tests are corrected with the
Holm procedure, which is the standard way of keeping a family of tests from
producing false alarms.

Usage:
    python scripts/summarize_prefval.py \
        --condition 5m_vs_6m:ovmse:checkpoints/prefval/main_5m_vs_6m_ovmse \
        --condition 5m_vs_6m:pure_online:checkpoints/prefval/main_5m_vs_6m_pure_online \
        --out-json logs/prefval/summary.json --out-md logs/prefval/summary.md
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_prefval import analyse, load_branches, load_points  # noqa: E402

N_BOOT = 2000


def two_sample_diff(
    vals_a: Sequence[float],
    cls_a: Sequence[str],
    vals_b: Sequence[float],
    cls_b: Sequence[str],
    n_boot: int = N_BOOT,
    seed: int = 20260921,
) -> Dict[str, float]:
    """Difference of two means that live in different sets of episodes.

    The two arms of one map do not share episodes -- the two teams play
    differently, so they visit different moments -- so the two samples are
    independent and each side is resampled on its own.
    """
    by_a: Dict[str, List[float]] = defaultdict(list)
    by_b: Dict[str, List[float]] = defaultdict(list)
    for v, c in zip(vals_a, cls_a):
        by_a[c].append(v)
    for v, c in zip(vals_b, cls_b):
        by_b[c].append(v)
    keys_a, keys_b = sorted(by_a), sorted(by_b)
    if not keys_a or not keys_b:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "p": float("nan"), "n_a": len(vals_a), "n_b": len(vals_b)}
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        pick_a = rng.integers(0, len(keys_a), len(keys_a))
        pick_b = rng.integers(0, len(keys_b), len(keys_b))
        sa: List[float] = []
        sb: List[float] = []
        for j in pick_a:
            sa.extend(by_a[keys_a[j]])
        for j in pick_b:
            sb.extend(by_b[keys_b[j]])
        means[i] = float(np.mean(sa)) - float(np.mean(sb))
    means = means[np.isfinite(means)]
    p = 2.0 * min(float(np.mean(means <= 0.0)), float(np.mean(means >= 0.0)))
    p = float(min(max(p, 1.0 / means.size), 1.0))
    return {
        "mean": float(np.mean(vals_a)) - float(np.mean(vals_b)),
        "lo": float(np.percentile(means, 2.5)),
        "hi": float(np.percentile(means, 97.5)),
        "p": p,
        "n_a": len(vals_a),
        "n_b": len(vals_b),
    }


def holm(pvalues: Dict[str, float], alpha: float = 0.05) -> Dict[str, Dict]:
    """The Holm step-down procedure: the family is corrected, not each test."""
    items = [(k, v) for k, v in pvalues.items() if v == v]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, Dict] = {}
    for i, (key, p) in enumerate(items):
        threshold = alpha / (m - i)
        out[key] = {
            "p_raw": p,
            "threshold": threshold,
            "reject": bool(p <= threshold),
            "p_holm": float(min(1.0, p * (m - i))),
        }
    for key in pvalues:
        if key not in out:
            out[key] = {"p_raw": pvalues[key], "threshold": float("nan"),
                        "reject": False, "p_holm": float("nan")}
    return out


def load_condition(out_dir: str) -> Tuple[Dict, List[Dict]]:
    out = Path(out_dir)
    points = load_points(sorted(str(p) for p in out.glob("points_*.jsonl")))
    branches = load_branches(sorted(str(p) for p in out.glob("branches_*.jsonl")))
    return analyse(points, branches), points


def fmt_ci(entry: Optional[Dict]) -> str:
    if not entry or entry.get("mean") != entry.get("mean"):
        return "—"
    return f"{entry['mean']:+.4f} [{entry['lo']:+.4f}, {entry['hi']:+.4f}]"


def fmt_p(entry: Optional[Dict]) -> str:
    if not entry or entry.get("p") != entry.get("p"):
        return "—"
    return f"{entry['p']:.4f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--condition", action="append", required=True,
        help="map:arm:directory, repeated for every condition",
    )
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    conditions: Dict[Tuple[str, str], Dict] = {}
    for spec in args.condition:
        map_name, arm, directory = spec.split(":", 2)
        result, points = load_condition(directory)
        result.pop("rows", None)
        conditions[(map_name, arm)] = {
            "dir": directory,
            "result": result,
            "n_points": len(points),
        }

    # ---- H0: can the measurement tell a real change from noise? -------------
    h0: Dict[str, Dict] = {}
    for (map_name, arm), info in conditions.items():
        entry = info["result"].get("A_on_minus_A_ctl")
        noise = info["result"].get("A_ctl_minus_A_off")
        if not entry or entry.get("n", 0) == 0:
            continue
        h0[f"{map_name}/{arm}"] = {
            "entry": entry,
            "noise_floor": noise,
            "holds": bool(entry["lo"] > 0.0 or entry["hi"] < 0.0),
        }

    # ---- H1: is the advantage of the offline preference smaller? -----------
    h1: Dict[str, Dict] = {}
    for (map_name, arm), info in conditions.items():
        entry = info["result"].get("S")
        if not entry or entry.get("n", 0) == 0:
            continue
        h1[f"{map_name}/{arm}"] = {
            "entry": entry,
            "holds": bool(entry["hi"] < 0.0),
        }

    # ---- H2: does the offline ordering agree less well? --------------------
    h2: Dict[str, Dict] = {}
    for (map_name, arm), info in conditions.items():
        entry = info["result"].get("rank_agreement_paired_difference_ci")
        if not entry or entry.get("n", 0) == 0:
            continue
        h2[f"{map_name}/{arm}"] = {
            "entry": entry,
            "holds": bool(entry["hi"] < 0.0 and entry["lo"] < 0.0),
        }

    # ---- H3: is the degradation worse without the offline mechanism? --------
    h3: Dict[str, Dict] = {}
    maps = sorted({m for m, _ in conditions})
    for map_name in maps:
        ovmse = conditions.get((map_name, "ovmse"))
        pure = conditions.get((map_name, "pure_online"))
        if not ovmse or not pure:
            continue
        # re-read the rows for the two sides so the two samples stay separate
        rows_o = analyse(
            load_points(sorted(str(p) for p in Path(ovmse["dir"]).glob("points_*.jsonl"))),
            load_branches(sorted(str(p) for p in Path(ovmse["dir"]).glob("branches_*.jsonl"))),
        ).get("rows", [])
        rows_p = analyse(
            load_points(sorted(str(p) for p in Path(pure["dir"]).glob("points_*.jsonl"))),
            load_branches(sorted(str(p) for p in Path(pure["dir"]).glob("branches_*.jsonl"))),
        ).get("rows", [])
        vo = [r["S"] for r in rows_o if r.get("S") is not None]
        co = [r["episode"] for r in rows_o if r.get("S") is not None]
        vp = [r["S"] for r in rows_p if r.get("S") is not None]
        cp = [r["episode"] for r in rows_p if r.get("S") is not None]
        diff = two_sample_diff(vp, cp, vo, co)
        h3[map_name] = {
            "entry": diff,
            "holds": bool(diff["lo"] > 0.0 or diff["hi"] < 0.0),
            "direction": "pure_online 退化更多" if diff["mean"] < 0 else "ovmse 退化更多",
        }

    # ---- Holm correction over the main tests --------------------------------
    family: Dict[str, float] = {}
    for key, item in h1.items():
        family[f"H1 {key}"] = item["entry"].get("p", float("nan"))
    for key, item in h2.items():
        family[f"H2 {key}"] = item["entry"].get("p", float("nan"))
    for key, item in h3.items():
        family[f"H3 {key}"] = item["entry"].get("p", float("nan"))
    corrected = holm(family, alpha=args.alpha)

    # the placebo check is not part of the corrected family: it is a check on
    # the measurement itself, not one of the scientific hypotheses
    for key, item in h1.items():
        item["holm"] = corrected.get(f"H1 {key}")
        item["holds_after_correction"] = bool(
            item["holds"] and item["holm"] and item["holm"]["reject"]
        )
    for key, item in h2.items():
        item["holm"] = corrected.get(f"H2 {key}")
        item["holds_after_correction"] = bool(
            item["holds"] and item["holm"] and item["holm"]["reject"]
        )
    for key, item in h3.items():
        item["holm"] = corrected.get(f"H3 {key}")
        item["holds_after_correction"] = bool(
            item["holds"] and item["holm"] and item["holm"]["reject"]
        )

    h0_all = [v["holds"] for v in h0.values()]
    out = {
        "conditions": {f"{m}/{a}": v for (m, a), v in conditions.items()},
        "H0_placebo": h0,
        "H1_advantage_shrinks": h1,
        "H2_rank_agreement_drops": h2,
        "H3_pure_online_worse": h3,
        "holm": corrected,
        "interpretation_possible": bool(h0_all and all(h0_all)),
    }

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(
            json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    lines: List[str] = []
    lines.append("# 离线动作偏好在队友变化后的判读")
    lines.append("")
    if out["interpretation_possible"]:
        lines.append("流程可信度检查通过：对照设定与真正换掉队友能被区分，下面的读数可以解读。")
    else:
        lines.append(
            "**流程可信度检查未通过**（对照设定与真正换掉队友分不开）。"
            "按事先写定的规则，下面的读数暂不解读，先修流程。"
        )
    lines.append("")

    lines.append("## 一、每个条件的读数")
    lines.append("")
    lines.append("| 地图 / 算法臂 | 考察点 | 离线优势（队友=离线） | 离线优势（队友=在线） | 优势减少量 S | S 的 p 值 | 局部排序一致的配对差 | 整队代价（离线队友−在线队友） |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for (map_name, arm), info in conditions.items():
        r = info["result"]
        s = r.get("S")
        rho = r.get("rank_agreement_paired_difference_ci")
        cost = r.get("team_cost_offline_minus_online")
        lines.append(
            f"| {map_name} / {arm} | {info['n_points']} | "
            f"{fmt_ci(r.get('A_off'))} | {fmt_ci(r.get('A_on'))} | "
            f"{fmt_ci(s)} | {fmt_p(s)} | {fmt_ci(rho)} | {fmt_ci(cost)} |"
        )
    lines.append("")
    lines.append(
        "「整队代价」是同一个队伍分别配上离线队友和在线队友、但不强行改动作时的团队回报之差。"
        "它是背景读数：它说明两队友设定下整局的量级并不相同。"
    )
    lines.append("")
    lines.append("下面是同一批数据的**归一化**版本（把优势除以该设定下队伍自己的回报），用来排除量级差异的影响。它是描述性读数，不参与事先写定的检验。")
    lines.append("")
    lines.append("| 地图 / 算法臂 | 归一化后 队友=离线 | 归一化后 队友=在线 | 归一化后的 S | p 值 |")
    lines.append("|---|---:|---:|---:|---:|")
    for (map_name, arm), info in conditions.items():
        r = info["result"]
        sn = r.get("S_norm")
        lines.append(
            f"| {map_name} / {arm} | {fmt_ci(r.get('A_off_norm'))} | "
            f"{fmt_ci(r.get('A_on_norm'))} | {fmt_ci(sn)} | {fmt_p(sn)} |"
        )
    lines.append("")

    lines.append("## 二、按事先写定的规则逐条判读")
    lines.append("")
    lines.append("### H0：对照设定与真正替换能不能分开")
    lines.append("")
    lines.append(
        "真正换掉队友带来的变化（A_on − A_ctl）要与只换一个几乎一样的存档带来的变化"
        "（A_ctl − A_off，即噪声底）分得开。前者的区间跨过 0，说明这套测量分不清"
        "“队友变了”和随机波动。"
    )
    lines.append("")
    lines.append("| 地图 / 算法臂 | 真正换队友的差值 | p 值 | 噪声底（换存档） | 噪声底 95% 区间 | 结论 |")
    lines.append("|---|---:|---:|---:|---|---|")
    for key, item in h0.items():
        nf = item.get("noise_floor") or {}
        lines.append(
            f"| {key} | {fmt_ci(item['entry'])} | {fmt_p(item['entry'])} | "
            f"{fmt_ci(nf)} | | {'成立' if item['holds'] else '不成立'} |"
        )
    lines.append("")

    lines.append("### H1：队友换成在线策略后，离线偏好的优势是否变小")
    lines.append("")
    lines.append("| 地图 / 算法臂 | S | 95% 区间 | p 值 | Holm 门槛 | 校正后 | 结论 |")
    lines.append("|---|---:|---|---:|---:|---|---|")
    for key, item in h1.items():
        h = item.get("holm") or {}
        lines.append(
            f"| {key} | {fmt_ci(item['entry'])} | {fmt_p(item['entry'])} | "
            f"{h.get('threshold', float('nan')):.4f} | "
            f"{'成立' if item.get('holds_after_correction') else '不成立'} |"
        )
    lines.append("")

    lines.append("### H2：离线局部排序与团队收益的一致程度是否下降")
    lines.append("")
    lines.append("| 地图 / 算法臂 | 配对差 | 95% 区间 | p 值 | Holm 门槛 | 校正后 | 结论 |")
    lines.append("|---|---:|---|---:|---:|---|---|")
    for key, item in h2.items():
        h = item.get("holm") or {}
        lines.append(
            f"| {key} | {fmt_ci(item['entry'])} | {fmt_p(item['entry'])} | "
            f"{h.get('threshold', float('nan')):.4f} | "
            f"{'成立' if item.get('holds_after_correction') else '不成立'} |"
        )
    lines.append("")

    lines.append("### H3：纯在线臂的退化是否比 OVMSE 臂更严重")
    lines.append("")
    lines.append("| 地图 | S(纯在线) − S(OVMSE) | 95% 区间 | p 值 | Holm 门槛 | 校正后 | 结论 |")
    lines.append("|---|---:|---|---:|---:|---|---|")
    for key, item in h3.items():
        h = item.get("holm") or {}
        lines.append(
            f"| {key} | {fmt_ci(item['entry'])} | {fmt_p(item['entry'])} | "
            f"{h.get('threshold', float('nan')):.4f} | "
            f"{'成立' if item.get('holds_after_correction') else '不成立'} |"
        )
    lines.append("")
    lines.append(
        "区间跨过 0 的一律写成“证据不足”，不写成“没有差别”。"
    )

    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
