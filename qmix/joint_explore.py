# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Joint-action directed exploration for the online rollout.

The rollout of this codebase explores with a per-agent rule: every agent
replaces its greedy action by a uniform draw over its own legal actions with
probability eps/N, independently of the other agents.  The joint action the
team executes is therefore the product of N independent per-agent noises.  A
coordinated joint action has to be hit by chance under that rule, and the
probability of a specific N-agent combination decays with the number of
agents that deviate.

This module defines the alternative used by the joint exploration mode.  The
exploration is defined on the joint action space instead of on the individual
action spaces:

1.  A small candidate set C_t of joint actions is built from the top-k legal
    actions of every agent.  The product of the per-agent top-k lists contains
    the greedy joint action and every combination in which several agents
    change their action at the same time.
2.  Every candidate is scored with the centralised mixing network,
    Q_tot(s, a), plus an optional uncertainty bonus U(s, a).
3.  The executed joint action is drawn from a Boltzmann distribution over the
    candidates, so the team deviates as a unit and in the direction the joint
    value function points to.

The global state and the mixer are only used while the training rollout
collects data.  The evaluation rollouts keep running the decentralised argmax
policy, so the execution of the learned policy stays decentralised.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

NEG_INF = -1e9


@dataclass(frozen=True)
class JointExploreSettings:
    """Parameters of the joint-action exploration.

    top_k             legal actions kept per agent, so the candidate set holds
                      at most top_k ** n_agents joint actions.
    max_candidates    the candidate set is never larger than this; when the
                      product of the per-agent lists is larger the exploration
                      falls back to random joint perturbations.
    candidate_mode    "topk_product" (cartesian product) or "perturb".
    perturb_samples   number of random joint perturbations drawn in the
                      "perturb" mode.
    temperature       temperature of the Boltzmann distribution over C_t.
    score_norm        "zscore" standardises the candidate scores before the
                      softmax, "none" keeps the raw values.
    unc_mode          "none", "disagree" (absolute difference between the
                      online Q_tot and the Q_tot of the frozen offline
                      reference on the same joint action) or "ref_logprob"
                      (negative log probability of the joint action under the
                      frozen offline reference).
    unc_beta          weight of the uncertainty bonus.
    ref_temperature   temperature of the reference policy used by the
                      "ref_logprob" uncertainty.
    exclude_greedy    when true, an exploratory step never executes the greedy
                      joint action, so the team leaves its greedy joint action
                      with probability eps.  When false the greedy joint action
                      stays in the support of the Boltzmann distribution and
                      the team deviates with probability eps * P(pi_exp is not
                      the greedy action).
    q_weight          weight of the joint value term.  With q_weight = 1 the
                      score is zscore(Q_tot) + unc_beta * zscore(U); with
                      q_weight = 0 the score is driven by the uncertainty term
                      alone, and with q_weight = 0 and unc_beta = 0 every
                      candidate gets the same score, so the draw is uniform
                      over the candidate set.
    random_within_count
                      when true, the candidate count-group probabilities are
                      computed from the same Boltzmann scores, one count k is
                      drawn from the group probabilities, and the executed
                      joint action is then drawn uniformly among candidates
                      that change exactly k agents.
    """

    top_k: int = 2
    max_candidates: int = 512
    candidate_mode: str = "topk_product"
    perturb_samples: int = 16
    temperature: float = 1.0
    score_norm: str = "zscore"
    unc_mode: str = "disagree"
    unc_beta: float = 0.5
    ref_temperature: float = 1.0
    exclude_greedy: bool = True
    q_weight: float = 1.0
    random_within_count: bool = False

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError(f"joint_top_k must be >= 1, got {self.top_k}")
        if self.max_candidates < 1:
            raise ValueError(
                f"joint_max_candidates must be >= 1, got {self.max_candidates}"
            )
        if self.candidate_mode not in ("topk_product", "perturb"):
            raise ValueError(
                f"unknown joint_candidate_mode {self.candidate_mode!r}"
            )
        if self.score_norm not in ("zscore", "none"):
            raise ValueError(f"unknown joint_score_norm {self.score_norm!r}")
        if self.unc_mode not in ("none", "disagree", "ref_logprob"):
            raise ValueError(f"unknown joint_unc_mode {self.unc_mode!r}")
        if self.temperature <= 0.0:
            raise ValueError(
                f"joint_temperature must be positive, got {self.temperature}"
            )
        if self.q_weight < 0.0:
            raise ValueError(f"joint_q_weight must be >= 0, got {self.q_weight}")

    @classmethod
    def from_config(cls, block: Optional[Dict[str, Any]]) -> "JointExploreSettings":
        """Build the settings from the sage block of a config."""
        block = block or {}
        return cls(
            top_k=int(block.get("joint_top_k", 2)),
            max_candidates=int(block.get("joint_max_candidates", 512)),
            candidate_mode=str(block.get("joint_candidate_mode", "topk_product")),
            perturb_samples=int(block.get("joint_perturb_samples", 16)),
            temperature=float(block.get("joint_temperature", 1.0)),
            score_norm=str(block.get("joint_score_norm", "zscore")),
            unc_mode=str(block.get("joint_unc_mode", "disagree")),
            unc_beta=float(block.get("joint_unc_beta", 0.5)),
            ref_temperature=float(block.get("joint_ref_temperature", 1.0)),
            exclude_greedy=bool(block.get("joint_exclude_greedy", True)),
            q_weight=float(block.get("joint_q_weight", 1.0)),
            random_within_count=bool(block.get("joint_random_within_count", False)),
        )


class JointExploreStats:
    """Windowed counters of the joint exploration.

    report() returns the means over the decisions recorded since the previous
    call and clears the accumulator, so the online loop writes one row per
    evaluation.
    """

    def __init__(self, prefix: str = "joint") -> None:
        self._prefix = str(prefix)
        self._sums: Dict[str, float] = {}
        self._count = 0

    def record(self, **values: float) -> None:
        for key, value in values.items():
            self._sums[key] = self._sums.get(key, 0.0) + float(value)
        self._count += 1

    def report(self) -> Dict[str, float]:
        count = float(self._count)
        if count <= 0.0:
            return {}
        out = {
            f"explore/{self._prefix}_{key}": value / count
            for key, value in self._sums.items()
        }
        out[f"explore/{self._prefix}_steps"] = count
        self._sums = {}
        self._count = 0
        return out


def zscore(values: torch.Tensor) -> torch.Tensor:
    """Standardise a 1-D tensor; a constant vector maps to zeros."""
    if values.numel() < 2:
        return torch.zeros_like(values)
    std = float(values.std(unbiased=False).item())
    if not std > 0.0:
        return torch.zeros_like(values)
    return (values - values.mean()) / std


def topk_options(
    q_masked: torch.Tensor, legal: torch.Tensor, top_k: int
) -> List[torch.Tensor]:
    """Indices of the best legal actions of every agent, best first.

    q_masked is [n_agents, n_actions] with the illegal actions set to NEG_INF,
    legal is the boolean mask of the same shape.
    """
    options: List[torch.Tensor] = []
    for i in range(q_masked.shape[0]):
        n_legal = int(legal[i].sum().item())
        k = max(1, min(int(top_k), n_legal))
        _, index = torch.topk(q_masked[i], k)
        options.append(index)
    return options


def _perturbation_candidates(
    options: List[torch.Tensor], greedy: torch.Tensor, n_samples: int
) -> torch.Tensor:
    """Random joint perturbations of the greedy joint action.

    Every sample changes a random number of agents (at least one), and every
    changed agent draws from its own top-k list.  The greedy joint action is
    kept as one of the rows.
    """
    n_agents = int(greedy.numel())
    rows = [greedy]
    for _ in range(int(n_samples)):
        n_changed = int(np.random.randint(1, n_agents + 1))
        changed = np.random.choice(n_agents, size=n_changed, replace=False)
        row = greedy.clone()
        for index in changed:
            option = options[int(index)]
            row[int(index)] = option[int(np.random.randint(option.numel()))]
        rows.append(row)
    return torch.unique(torch.stack(rows, dim=0), dim=0)


def build_joint_candidates(
    q_masked: torch.Tensor,
    legal: torch.Tensor,
    settings: JointExploreSettings,
) -> Tuple[torch.Tensor, torch.Tensor, int, str]:
    """Build the candidate set C_t of the current decision point.

    Returns the candidate joint actions [n_candidates, n_agents], the matching
    per-agent Q values [n_candidates, n_agents], the index of the greedy joint
    action and the mode the candidate set was built with.
    """
    n_agents = int(q_masked.shape[0])
    options = topk_options(q_masked, legal, settings.top_k)
    greedy = torch.stack([option[0] for option in options])
    size = 1
    for option in options:
        size *= int(option.numel())
    if settings.candidate_mode == "topk_product" and size <= settings.max_candidates:
        # cartesian_prod varies the last agent fastest, so row 0 holds the
        # first option of every agent, i.e. the greedy joint action.
        cand_actions = torch.cartesian_prod(*options)
        mode = "topk_product"
    else:
        cand_actions = _perturbation_candidates(
            options, greedy, settings.perturb_samples
        )
        mode = "perturb"
    cand_qs = torch.stack(
        [q_masked[i][cand_actions[:, i]] for i in range(n_agents)], dim=1
    )
    match = (cand_actions == greedy.unsqueeze(0)).all(dim=1).nonzero()
    greedy_index = int(match.reshape(-1)[0].item()) if match.numel() > 0 else 0
    return cand_actions, cand_qs, greedy_index, mode


def joint_scores(
    q_tot: torch.Tensor,
    uncertainty: Optional[torch.Tensor],
    settings: JointExploreSettings,
) -> torch.Tensor:
    """Combine the joint value and the uncertainty bonus into one score."""
    if settings.score_norm == "zscore":
        score = settings.q_weight * zscore(q_tot)
    else:
        score = settings.q_weight * q_tot
    if uncertainty is not None and settings.unc_beta != 0.0:
        bonus = zscore(uncertainty) if settings.score_norm == "zscore" else uncertainty
        score = score + settings.unc_beta * bonus
    return score


def exclude_greedy_action(scores: torch.Tensor, greedy_index: int) -> torch.Tensor:
    """Remove the greedy joint action from the support of the scores.

    The epsilon gate of the joint exploration is the probability of leaving the
    greedy joint action, so on an exploratory step the greedy candidate is
    given zero mass and the team always deviates.  The remaining candidates
    keep their relative Boltzmann weights.
    """
    if scores.numel() < 2:
        return scores
    masked = scores.clone()
    masked[int(greedy_index)] = float("-inf")
    return masked


def boltzmann_sample(
    scores: torch.Tensor, temperature: float
) -> Tuple[int, torch.Tensor]:
    """Draw one candidate from the Boltzmann distribution over the scores."""
    probs = torch.softmax(scores / max(float(temperature), 1e-6), dim=0)
    index = int(torch.multinomial(probs, 1).item())
    return index, probs


def matched_count_sample(
    scores: torch.Tensor,
    cand_actions: torch.Tensor,
    greedy_actions: torch.Tensor,
    temperature: float,
) -> Tuple[int, torch.Tensor]:
    """Draw k by the candidate-count mass then draw uniformly inside that k.

    The group probabilities of the number of changed agents are computed from
    the Boltzmann distribution over the candidate scores; the executed joint
    action is then uniform over the candidates with the drawn number of
    changed agents.
    """
    probs = torch.softmax(scores / max(float(temperature), 1e-6), dim=0)
    counts = (cand_actions != greedy_actions.unsqueeze(0)).sum(dim=1)
    n_agents = int(cand_actions.shape[1])
    group = torch.zeros(n_agents + 1, dtype=probs.dtype, device=probs.device)
    group.scatter_add_(0, counts.to(dtype=torch.long), probs)
    total = group.sum()
    if float(total.item()) <= 0.0:
        group = torch.full_like(group, 1.0 / float(group.numel()))
    else:
        group = group / total
    k = int(torch.multinomial(group, 1).item())
    members = torch.nonzero(counts == k, as_tuple=False).squeeze(-1)
    if int(members.numel()) == 0:
        index = int(torch.argmax(probs).item())
    else:
        pick = int(torch.randint(members.numel(), (1,), device=probs.device).item())
        index = int(members[pick].item())
    final_probs = torch.zeros_like(probs)
    for value in torch.unique(counts):
        mask = counts == value
        size = int(mask.sum().item())
        if size > 0:
            final_probs[mask] = group[int(value.item())] / float(size)
    return index, final_probs
