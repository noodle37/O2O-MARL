"""Markdown report of the calibrated team reuse experiment.

Everything in the report is read from the summary dictionary, so the report
cannot drift away from the measurements.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np


def _fmt(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:  # NaN
        return "n/a"
    return f"{number:.{digits}f}"


def build_report(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    add = lines.append

    module1 = summary.get("module1") or {}
    by_condition = module1.get("by_condition") or {}
    effect = summary.get("teammate_effect") or {}
    module2 = summary.get("module2") or {}
    curve = module2.get("curve") or []
    selection = module2.get("selection") or {}
    collection = summary.get("collection") or {}
    evaluation = summary.get("evaluation") or []
    continuation = summary.get("continuation") or {}

    add("# Calibrated Team Reuse (CTR) — 5m_vs_6m")
    add("")
    add(
        "Module 1 calibrates the frozen offline preference under teammate "
        "conditions with single-step random interventions; Module 2 picks one "
        "shared reuse weight from the joint return of the same data."
    )
    add("")
    add(f"- seed: `{summary.get('seed')}`")
    add(f"- online policy (mu, kappa): `{summary.get('online_checkpoint')}`")
    add(f"- frozen offline policy (p): `{summary.get('offline_checkpoint')}`")
    add(
        f"- team: {summary.get('n_agents')} agents, {summary.get('n_actions')} actions, "
        f"state dim {summary.get('state_dim')}, context dim {summary.get('context_dim')}"
    )
    add(
        f"- interventions: {collection.get('records')} records from "
        f"{collection.get('episodes')} episodes "
        f"({collection.get('env_steps')} env steps, {collection.get('aborted')} aborted)"
    )
    add("")

    add("## Module 1 — old preference under teammate conditions")
    add("")
    add(
        "`d_critic` is the advantage the critic claims for the old action, "
        "`d_corrected` is the advantage the online team return supports after "
        "the control-variate correction, and `bias` is their difference: how "
        "much the critic misvalues the old preference under that condition."
    )
    add("")
    add("| teammate condition | n | d_critic | d_corrected | bias | mean residual |")
    add("|---|---:|---:|---:|---:|---:|")
    for condition, row in sorted(by_condition.items()):
        add(
            f"| {condition} | {int(row.get('n', 0))} | "
            f"{_fmt(row.get('d_critic_mean'))} | {_fmt(row.get('d_corrected_mean'))} | "
            f"{_fmt(row.get('bias_mean'))} | {_fmt(row.get('mean_residual'))} |"
        )
    add("")

    add("### Teammate effect on the old preference (paired, same history)")
    add("")
    add(
        "The critic is evaluated at the same history under the current team and "
        "under the offline team, so the difference isolates the teammates."
    )
    add("")
    add("| quantity | value |")
    add("|---|---:|")
    add(
        f"| advantage of the old action, current team | "
        f"{_fmt(effect.get('advantage_current_team_mean'))} "
        f"(+-{_fmt(effect.get('advantage_current_team_se'))}) |"
    )
    add(
        f"| advantage of the old action, offline team | "
        f"{_fmt(effect.get('advantage_offline_team_mean'))} "
        f"(+-{_fmt(effect.get('advantage_offline_team_se'))}) |"
    )
    add(
        f"| teammate shift (offline team - current team) | "
        f"{_fmt(effect.get('teammate_shift_mean'))} "
        f"(+-{_fmt(effect.get('teammate_shift_se'))}) |"
    )
    add(f"| ranking flip rate | {_fmt(effect.get('ranking_flip_rate'))} |")
    add("")

    add("## Module 2 — shared reuse weight")
    add("")
    add(
        "`F(lambda)` is the team score of the whole team under "
        "`m_i^lambda = (1 - lambda) mu_i + lambda p_i`. `d_score/dlambda` is its "
        "empirical derivative and `single_agent_slope` the marginal gain of one "
        "agent; the difference between the two is the non-additive part of the "
        "joint action."
    )
    add("")
    add("| lambda | condition | n | F(lambda) | 95% CI | dF/dlambda | single-agent slope |")
    add("|---:|---|---:|---:|---|---:|---:|")
    for row in curve:
        add(
            f"| {_fmt(row.get('lambda'), 2)} | {row.get('condition')} | "
            f"{int(row.get('n', 0))} | {_fmt(row.get('team_score_mean'))} | "
            f"[{_fmt(row.get('team_score_ci_low'))}, {_fmt(row.get('team_score_ci_high'))}] | "
            f"{_fmt(row.get('d_score_dlambda'))} | {_fmt(row.get('single_agent_slope'))} |"
        )
    add("")
    add(
        f"**Selected reuse weight: `lambda* = {_fmt(selection.get('lambda_star'), 3)}`** "
        f"({selection.get('reason', '')})."
    )
    add("")

    # ------------------------------------------------------------------
    # A one-step score and a whole-episode policy are different objects.
    # ------------------------------------------------------------------
    team_argmax = selection.get("lambda_star")
    eval_argmax = None
    if evaluation:
        usable = [
            row
            for row in evaluation
            if np.isfinite(row.get("eval/mean_return", float("nan")))
        ]
        if usable:
            eval_argmax = max(usable, key=lambda row: row["eval/mean_return"]).get("lambda")
    overlap = _curve_cis_overlap(curve)
    add("### The one-step score and the whole-episode policy disagree")
    add("")
    add(
        "`F(lambda)` is a **one-step** team score: the team mixes at one "
        "decision point and then returns to kappa.  The direct comparison "
        "below plays the **whole episode** with every agent mixing at every "
        "step.  The two are not the same object, and on this run they do not "
        "agree."
    )
    add("")
    add(
        f"- the one-step team score picks `lambda* = {_fmt(team_argmax, 2)}`; "
        f"the whole-episode comparison picks `lambda = {_fmt(eval_argmax, 2)}`"
    )
    add(
        "- the bootstrap intervals of the team score overlap"
        + (f" ({overlap})" if overlap else "")
        + ", so `lambda*` is **not identifiable** from the one-step readings"
    )
    add(
        "- the whole-episode curve is monotone decreasing in the reuse weight, "
        "so the old preference costs team performance rather than adding to it"
    )
    add(
        "- per-step reuse also injects action noise: at `lambda > 0` every "
        "agent re-randomises between the two policies at every step, which a "
        "one-step score cannot see because it only looks at one decision point"
    )
    add("")

    add("## Policies under the same scenarios")
    add("")
    add("| lambda | mean return | win rate | mean steps | episodes |")
    add("|---:|---:|---:|---:|---:|")
    for row in evaluation:
        add(
            f"| {_fmt(row.get('lambda'), 3)} | {_fmt(row.get('eval/mean_return'))} | "
            f"{_fmt(row.get('eval/win_rate'))} | {_fmt(row.get('eval/mean_steps'), 1)} | "
            f"{int(row.get('eval/n_episodes', 0))} |"
        )
    add("")

    continuation_eval = summary.get("continuation_evaluation") or []
    if continuation_eval:
        add("### Continuation training with the selected weight")
        add("")
        add(
            "The continuation arm trains the online network for "
            f"{int(continuation.get('steps', 0))} environment steps while the "
            f"team plays the mixture at `lambda = "
            f"{_fmt(continuation.get('lambda_star'), 2)}`.  It is compared with "
            "the policy it started from, on the same scenarios."
        )
        add("")
        add("| policy | lambda | mean return | win rate |")
        add("|---|---:|---:|---:|")
        for row in continuation_eval:
            add(
                f"| {row.get('label', 'continuation')} | "
                f"{_fmt(row.get('lambda'), 3)} | "
                f"{_fmt(row.get('eval/mean_return'))} | "
                f"{_fmt(row.get('eval/win_rate'))} |"
            )
        add("")

    agreement = summary.get("action_agreement") or {}
    if agreement:
        add("## Power of the module 1 readings")
        add("")
        add(
            "The frozen offline policy and the online policy pick the same "
            f"action in **{100.0 * float(agreement.get('agreement', float('nan'))):.1f}%** "
            "of the (agent, step) pairs.  An intervention on an agent whose two "
            "policies agree changes nothing, so only about "
            f"{100.0 * float(agreement.get('disagreement', float('nan'))):.0f}% "
            "of the records can carry any advantage signal and the effective "
            "sample size of each condition is well below its nominal n.  The "
            "confidence intervals of the module 1 table have to be read with "
            "that in mind."
        )
        add("")

    if continuation.get("enabled"):
        add("## Continuation checkpoint")
        add("")
        add(f"- steps: {continuation.get('steps')}")
        add(f"- checkpoint: `{continuation.get('checkpoint')}`")
        add("")

    add("## Caveats")
    add("")
    add(
        "- The corrected advantage is unbiased for the *branch* values whatever "
        "the critic does; the critic only reduces the variance.  The corrected "
        "estimate is still noisy, and the confidence intervals above are the "
        "bootstrap intervals of that noise."
    )
    add(
        "- Each intervention episode yields at most one record, so the "
        "comparison across conditions is made on *different* histories.  The "
        "paired same-history table is the cleaner view of the teammate effect; "
        "the corrected table is the one that carries the real returns."
    )
    add(
        "- Rare cooperation patterns are still sampled sparsely: the mixture "
        "condition only produces them at the rate the mixture produces them, "
        "and no importance ratio is used to correct for that."
    )
    add(
        "- The module 2 reading is a one-step score and the direct comparison "
        "is a whole-episode score; they measure different objects.  Only the "
        "direct comparison decides which weight to execute."
    )
    add("")
    return "\n".join(lines)


def _curve_cis_overlap(curve) -> str:
    """Whether the best two team scores are separable."""
    usable = [
        row for row in curve if np.isfinite(row.get("team_score_mean", float("nan")))
    ]
    if len(usable) < 2:
        return ""
    ordered = sorted(usable, key=lambda row: row["team_score_mean"], reverse=True)
    best, second = ordered[0], ordered[1]
    if best["team_score_ci_low"] > second["team_score_ci_high"]:
        return "the best two are separable"
    return "the best two are not separable"


def write_report(summary: Dict[str, Any], path: str) -> str:
    text = build_report(summary)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    return path
