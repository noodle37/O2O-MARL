#!/usr/bin/env python3
"""Mechanism checks of the joint-action exploration.

Checks the pieces of qmix/joint_explore.py that the online rollout relies on:

1.  the candidate set holds the greedy joint action and the joint actions in
    which several agents change their action at the same time;
2.  the mixing network is monotone in every agent Q, so the greedy joint action
    is the maximum of Q_tot over the candidate set;
3.  the Boltzmann distribution over the candidates concentrates on the high
    Q_tot candidates when the temperature goes down;
4.  the candidate set falls back to random joint perturbations when the
    product of the per-agent lists is larger than max_candidates.

Usage:
    python scripts/verify_joint_explore.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qmix.joint_explore import (  # noqa: E402
    JointExploreSettings,
    boltzmann_sample,
    build_joint_candidates,
    exclude_greedy_action,
    joint_scores,
)
from qmix.networks import QMixer  # noqa: E402


def make_inputs(n_agents: int, n_actions: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    q = torch.randn(n_agents, n_actions, generator=generator)
    legal = torch.ones(n_agents, n_actions, dtype=torch.bool)
    legal[:, 0] = False  # one illegal action per agent
    q_masked = q.masked_fill(~legal, -1e9)
    return q_masked, legal


def check_candidate_set() -> None:
    q_masked, legal = make_inputs(3, 6, seed=0)
    settings = JointExploreSettings(top_k=2)
    cand_actions, cand_qs, greedy_index, mode = build_joint_candidates(
        q_masked, legal, settings
    )
    assert mode == "topk_product", mode
    assert int(cand_actions.shape[0]) == 8, cand_actions.shape
    greedy = q_masked.argmax(dim=1)
    assert torch.equal(cand_actions[greedy_index], greedy), "greedy row mismatch"
    n_changed = (cand_actions != greedy.unsqueeze(0)).sum(dim=1)
    assert int(n_changed.max()) == 3, "no joint action changes every agent"
    assert int((n_changed == 0).sum()) == 1, "the greedy action must be unique"
    print(
        f"[ok] candidate set: {cand_actions.shape[0]} joint actions, "
        f"agents changed per candidate {sorted(set(n_changed.tolist()))}"
    )


def check_monotone_mixer() -> None:
    torch.manual_seed(0)
    n_agents, n_actions, state_dim = 5, 14, 21
    mixer = QMixer(n_agents, state_dim)
    q_masked, legal = make_inputs(n_agents, n_actions, seed=1)
    settings = JointExploreSettings(top_k=2)
    cand_actions, cand_qs, greedy_index, _ = build_joint_candidates(
        q_masked, legal, settings
    )
    state = torch.randn(1, 1, state_dim)
    n_cand = int(cand_actions.shape[0])
    q_tot = mixer(cand_qs.unsqueeze(0), state.expand(1, n_cand, -1)).reshape(-1)
    best = int(q_tot.argmax().item())
    assert best == greedy_index, (
        f"the greedy joint action must maximise Q_tot, got {best} "
        f"instead of {greedy_index}"
    )
    print(
        f"[ok] monotone mixer: the greedy joint action is the argmax of Q_tot "
        f"over {n_cand} candidates (Q_tot {q_tot.min():.4f} .. {q_tot.max():.4f})"
    )


def check_boltzmann() -> None:
    scores = torch.tensor([2.0, 1.0, 0.0, -1.0])
    settings = JointExploreSettings(temperature=1.0, unc_mode="none", unc_beta=0.0)
    hot = joint_scores(scores, None, settings)
    cold = joint_scores(scores, None, JointExploreSettings(
        temperature=0.1, unc_mode="none", unc_beta=0.0
    ))
    _, probs_hot = boltzmann_sample(hot, 1.0)
    _, probs_cold = boltzmann_sample(cold, 0.1)
    assert int(probs_hot.argmax()) == int(probs_cold.argmax()) == 0
    assert float(probs_cold.max()) > float(probs_hot.max())
    assert float(probs_cold[0]) > 0.9, float(probs_cold[0])
    print(
        f"[ok] Boltzmann: max prob {float(probs_hot.max()):.4f} at T=1 -> "
        f"{float(probs_cold.max()):.4f} at T=0.1"
    )


def check_perturbation_fallback() -> None:
    q_masked, legal = make_inputs(6, 14, seed=2)
    settings = JointExploreSettings(top_k=3, max_candidates=64)
    cand_actions, _, _, mode = build_joint_candidates(q_masked, legal, settings)
    assert mode == "perturb", mode
    assert int(cand_actions.shape[0]) <= 64, cand_actions.shape
    greedy = q_masked.argmax(dim=1)
    changed = (cand_actions != greedy.unsqueeze(0)).any(dim=1).sum(dim=0)
    assert int(changed) > 0, "no perturbed candidate differs from the greedy one"
    print(
        f"[ok] fallback: 3**6 product replaced by {int(cand_actions.shape[0])} "
        f"joint perturbations, {int(changed)} of them differ from greedy"
    )


def check_uncertainty_bonus() -> None:
    q_tot = torch.tensor([1.0, 1.0, 1.0, 1.0])
    uncertainty = torch.tensor([0.0, 0.0, 0.0, 1.0])
    settings = JointExploreSettings(unc_mode="disagree", unc_beta=1.0)
    scores = joint_scores(q_tot, uncertainty, settings)
    assert int(scores.argmax()) == 3, scores
    print("[ok] uncertainty bonus: the disagreeing candidate gets the largest score")


def check_greedy_exclusion() -> None:
    settings = JointExploreSettings(temperature=1.0, unc_mode="none", unc_beta=0.0)
    q_masked, legal = make_inputs(3, 6, seed=3)
    cand_actions, cand_qs, greedy_index, _ = build_joint_candidates(
        q_masked, legal, settings
    )
    scores = joint_scores(
        torch.arange(float(cand_actions.shape[0])), None, settings
    )
    masked = exclude_greedy_action(scores, greedy_index)
    _, probs = boltzmann_sample(masked, settings.temperature)
    assert float(probs[greedy_index]) == 0.0, float(probs[greedy_index])
    assert float(probs.sum()) == 1.0, float(probs.sum())
    # the relative weights of the remaining candidates are unchanged
    _, plain = boltzmann_sample(scores, settings.temperature)
    keep = [i for i in range(len(scores)) if i != greedy_index]
    ratio = (plain[keep[0]] / plain[keep[1]])
    ratio_masked = (probs[keep[0]] / probs[keep[1]])
    assert abs(float(ratio) - float(ratio_masked)) < 1e-5, (ratio, ratio_masked)
    print(
        "[ok] greedy exclusion: the greedy joint action gets zero mass and the "
        "other candidates keep their relative weights"
    )


def check_score_decomposition() -> None:
    """The joint value and the offline divergence can be switched off alone."""
    q_tot = torch.tensor([3.0, 1.0, 2.0, 0.0])
    uncertainty = torch.tensor([0.0, 0.0, 0.0, 1.0])

    both = joint_scores(
        q_tot,
        uncertainty,
        JointExploreSettings(unc_mode="disagree", unc_beta=0.5, q_weight=1.0),
    )
    value_only = joint_scores(
        q_tot, uncertainty, JointExploreSettings(unc_mode="disagree", unc_beta=0.0)
    )
    divergence_only = joint_scores(
        q_tot,
        uncertainty,
        JointExploreSettings(unc_mode="disagree", unc_beta=1.0, q_weight=0.0),
    )
    unguided = joint_scores(
        q_tot,
        uncertainty,
        JointExploreSettings(unc_mode="none", unc_beta=0.0, q_weight=0.0),
    )
    # the value term alone ranks the candidates by Q_tot
    assert int(value_only.argmax()) == 0, value_only
    # the divergence term alone ranks the disagreeing candidate first
    assert int(divergence_only.argmax()) == 3, divergence_only
    # with both terms the two rankings are summed
    assert int(both.argmax()) == 0, both
    # without any term every candidate gets the same score, so the draw is
    # uniform over the candidate set
    assert float(unguided.max() - unguided.min()) == 0.0, unguided
    _, probs = boltzmann_sample(unguided, 1.0)
    assert abs(float(probs.max()) - float(probs.min())) < 1e-6, probs
    print(
        "[ok] score decomposition: value only, divergence only, both and "
        "unguided give the expected rankings"
    )


def check_topk_sampling() -> None:
    """The per-agent draw can be restricted to the agent's own top-k actions."""
    from qmix.policy import EvalPolicyMixin

    q_masked, legal = make_inputs(3, 6, seed=4)
    q_values = q_masked.clone()
    q_values[0, 0] = -1e9  # keep action 0 illegal but give the others values

    class _Stub:
        explore_top_k = 2

    stub = _Stub()
    legal_idx = torch.nonzero(legal[0], as_tuple=False).squeeze(-1)
    top2 = set(
        legal_idx[torch.topk(q_values[0][legal_idx], 2).indices].tolist()
    )
    for _ in range(200):
        action, n_options = EvalPolicyMixin._sample_explore_action(
            stub, q_values[0], legal[0]
        )
        assert action in top2, (action, sorted(top2))
        assert n_options == 2, n_options
    stub.explore_top_k = 0
    seen = set()
    for _ in range(200):
        action, n_options = EvalPolicyMixin._sample_explore_action(
            stub, q_values[0], legal[0]
        )
        assert n_options == int(legal[0].sum()), n_options
        seen.add(action)
    assert len(seen) == int(legal[0].sum()), sorted(seen)
    print(
        "[ok] top-k sampling: the per-agent draw stays inside the agent's own "
        "top-2 legal actions, the unrestricted draw covers all legal actions"
    )


def check_exclude_greedy_sampling() -> None:
    """Excluding the greedy action makes every triggered draw change the action."""
    from qmix.policy import EvalPolicyMixin

    q_masked, legal = make_inputs(3, 6, seed=5)
    q_values = q_masked.clone()
    q_values[0, 0] = -1e9
    legal_idx = torch.nonzero(legal[0], as_tuple=False).squeeze(-1)
    greedy = int(legal_idx[torch.argmax(q_values[0][legal_idx])].item())
    top2 = set(
        legal_idx[torch.topk(q_values[0][legal_idx], 2).indices].tolist()
    )
    expected_top2 = top2 - {greedy}

    class _Stub:
        explore_top_k = 2
        explore_exclude_greedy = True

    stub = _Stub()
    for _ in range(200):
        action, n_options = EvalPolicyMixin._sample_explore_action(
            stub, q_values[0], legal[0]
        )
        assert action in expected_top2, (action, sorted(expected_top2))
        assert action != greedy, action
        assert n_options == 1, n_options
    stub.explore_top_k = 0
    seen = set()
    for _ in range(400):
        action, n_options = EvalPolicyMixin._sample_explore_action(
            stub, q_values[0], legal[0]
        )
        assert action != greedy, action
        assert n_options == int(legal[0].sum()) - 1, n_options
        seen.add(action)
    assert seen == set(legal_idx.tolist()) - {greedy}, (seen, greedy)
    print(
        "[ok] exclude-greedy sampling: triggered top-k and full-legal draws "
        "never return the greedy action"
    )


def main() -> int:
    check_candidate_set()
    check_monotone_mixer()
    check_boltzmann()
    check_perturbation_fallback()
    check_uncertainty_bonus()
    check_greedy_exclusion()
    check_score_decomposition()
    check_topk_sampling()
    check_exclude_greedy_sampling()
    print("all joint exploration checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
