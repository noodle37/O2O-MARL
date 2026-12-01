#!/usr/bin/env python3
"""Consolidate the H1/H2 retention artifacts into a report-ready summary.

H3 has its own TXT writer (scripts/analyze_mode_diversity.py). Nothing is
recomputed from raw records; use scripts/verify_retention_insight.py --merge-dir
for that.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

GLOBAL_PAIR_REFERENCE = 0.614


def _num(value, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _rate(entry: dict | None, digits: int = 3) -> str:
    if not entry or entry.get("concordance") is None:
        n = 0 if not entry else entry.get("n_decided", 0)
        return f"n/a (n={n})"
    text = f"{_num(entry['concordance'], digits)}"
    ci = entry.get("ci95")
    if ci:
        text += f" [{_num(ci[0], digits)}, {_num(ci[1], digits)}]"
    return text + f" (n={entry.get('n_decided', entry.get('n_pairs', 0))}, clusters={entry.get('n_clusters', 0)})"


def _mean(entry: dict | None, digits: int = 3) -> str:
    if not entry or entry.get("mean") is None:
        return "n/a"
    text = f"{_num(entry['mean'], digits)}"
    ci = entry.get("ci95")
    if ci:
        text += f" [{_num(ci[0], digits)}, {_num(ci[1], digits)}]"
    return text + f" (clusters={entry.get('n_clusters', 0)})"


def _diff(entry: dict | None, digits: int = 3) -> str:
    if not entry or entry.get("mean_diff") is None:
        return "n/a"
    ci = entry.get("ci95")
    if ci:
        text += f" [{_num(ci[0], digits)}, {_num(ci[1], digits)}]"
    return text + f" (clusters={entry.get('n_clusters', 0)})"


def section_retention(path: Path) -> list[str]:
    if not path.is_file():
        return [f"[H1/H2] missing {path}"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    s = payload.get("summary", {})
    lines = [
        "[H1/H2] counterfactual deviation + candidate selectability",
        f"  episodes={s.get('n_episodes')} wins={s.get('n_wins')} "
        f"states={s.get('n_states')} deviations={s.get('n_deviations')} "
        f"random_pairs={s.get('n_random_pairs')} global_pairs={s.get('n_global_pairs')} "
        f"candidate_sets={s.get('n_selectability_sets')} candidate_pairs={s.get('n_candidate_pairs')}",
        f"  frozen={payload.get('frozen_checkpoint')} base_replay_gap_max={_num(s.get('base_replay_gap_max'), 4)}",
        "",
        "  H1: deviation ranking vs random joint pairs",
        f"    random pairs        {_rate(s.get('random_pairs'))}",
        f"    global diagnostic   {_rate(s.get('global_diag'))}",
    ]
    for kind, entry in (s.get("deviation_by_kind") or {}).items():
        counts = (s.get("deviation_effect_counts") or {}).get(kind, {})
        lines.append(
            f"    deviation {kind:<8} {_rate(entry)}  "
            f"dev_better/worse/same={counts.get('dev_better')}/{counts.get('dev_worse')}/{counts.get('same')} "
            f"mean_signed={_num(counts.get('mean_signed'))}"
        )
    lines += [
        f"    deviation - random  {_diff(s.get('deviation_minus_random'))}",
        f"    deviation - global  {_diff(s.get('deviation_minus_global_diag'))}",
        f"    negative knowledge  {_rate(s.get('negative_knowledge'))}  (deviation strictly worse)",
        f"    positive knowledge  {_rate(s.get('positive_knowledge'))}  (deviation strictly better)",
        f"    signed effect       {_mean(s.get('deviation_signed_effect'))}",
        f"    abs effect          {_mean(s.get('deviation_abs_effect'))}",
        "",
        f"  H2: offline-Q top-1 inside a candidate set (global-pair reference {GLOBAL_PAIR_REFERENCE:.3f})",
    ]
    sel = s.get("selectability_by_set") or {}
    for set_name, entry in sel.items():
        lines.append(
            f"    {set_name:<13} sets={entry.get('n_sets')} k={_num(entry.get('mean_k'), 1)} "
            f"top1={_rate(entry.get('top1_accuracy'))} chance={_num(entry.get('top1_chance_mean'))}"
        )
        lines.append(
            f"                  top1-chance={_mean(entry.get('top1_minus_chance'))} "
            f"regret={_mean(entry.get('regret'))} p50={_num(entry.get('regret_p50'))} "
            f"p90={_num(entry.get('regret_p90'))}"
        )
        lines.append(
            f"                  pair_concordance={_rate(entry.get('pair_concordance'))} "
            f"true_best_qrank={_mean(entry.get('true_best_qrank'))} "
            f"q_top1_truerank={_mean(entry.get('q_top1_truerank'))}"
        )
        lines.append(
            f"                  - global={_diff((s.get('selectability_minus_global') or {}).get(set_name))} "
            f"- random={_diff((s.get('selectability_minus_random') or {}).get(set_name))}"
        )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retention", default="logs/retention_insight.json")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    lines = section_retention(Path(args.retention))
    lines += ["", "[H3] see logs/mode_diversity.txt (13 policies, 20 seeds)"]
    text = "\n".join(lines)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"text": text}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
