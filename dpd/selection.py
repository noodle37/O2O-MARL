# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Dual-level selection for DPD-QMIX: how much of the offline knowledge to reuse.

Both levels answer the same question at two granularities -- "is this offline
knowledge still valid for the live policy?" -- but they answer it on
*distributions* rather than on *orderings*:

* **confidence** -- how sharply does the offline network prefer what it
  prefers?  The offline Boltzmann distribution over the legal actions is
  turned into an inverse normalised entropy ``C``.  A point mass means the
  offline network had a clear preference, a flat distribution means it was
  indifferent, so its preference is noise that should not be transferred.
  With a single legal action there is no preference at all and ``C`` takes
  the neutral value 0.5.
* **relevance** -- does the live policy still agree with it?  The
  Bhattacharyya coefficient ``R`` between the offline and the online
  distribution measures the overlap of the two policies over the whole
  action set.  It falls as the live policy drifts, and it falls
  *gradually*: a drift that only reshuffles the tail of the distribution
  costs less relevance than a drift that swaps the two most likely actions.

This is where DPD and DSKT-QMIX part ways.  DSKT reads two scalars off the
same two networks: the offline top-two margin and the online probability of
the offline greedy action.  Both summarise a *ranking*, so they cannot see
how the probability mass is spread over the remaining actions, and they
treat "the online policy likes action 2 slightly more than action 1" the
same as "the online policy is certain about it".  DPD reads the whole
distribution, so a disagreement that only affects the tail is visible to
DPD and invisible to DSKT.

Neither level introduces a parameter: both are read off the frozen teacher
and the live network that already exist, and both are detached so that the
selection never back-propagates into either network.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch

from qmix.candidates import (
    bhattacharyya,
    coordination_joint_actions,
    legal_count,
    masked_argmax,
    masked_second_argmax,
    mix_joint_actions,
    normalized_entropy,
    standardized_q,
)

NEG_INF = -1e9


def _legal_softmax(
    q_std: torch.Tensor, avail: torch.Tensor, temp: float
) -> torch.Tensor:
    """Softmax over the legal slots only. [B, T, N, A] -> [B, T, N, A]"""
    logits = (q_std / max(float(temp), 1e-6)).masked_fill(~avail, NEG_INF)
    return torch.softmax(logits, dim=-1)


def _legal_log_softmax(
    q_std: torch.Tensor, avail: torch.Tensor, temp: float
) -> torch.Tensor:
    """log of the legal softmax, with 0 on the illegal slots.

    The illegal slots carry zero probability, so their log value never
    reaches the loss.  Zeroing them keeps ``-inf`` (and its gradient) out
    of the graph instead of letting it poison the illegal actions.
    """
    logits = (q_std / max(float(temp), 1e-6)).masked_fill(~avail, NEG_INF)
    return torch.log_softmax(logits, dim=-1).masked_fill(~avail, 0.0)


def _entropy_confidence(
    probs: torch.Tensor, n_support: torch.Tensor
) -> torch.Tensor:
    """Inverse normalised entropy of ``probs``, measured against ``n_support``.

    ``normalized_entropy`` divides the entropy by ``log(K)`` with ``K`` the
    length of the probability vector, but the confidence of a *preference*
    has to be measured against the number of actions the agent could
    actually have chosen: a distribution that is uniform over two legal
    actions carries no preference at all, even though it looks peaked when
    it is read against the full action set.  The helper's value is
    therefore rescaled from ``log(A)`` to ``log(n_support)``.
    """
    n_dim = float(probs.shape[-1])
    inv_entropy = normalized_entropy(probs, dim=-1)  # 1 - H / log(A)
    entropy = (1.0 - inv_entropy) * math.log(n_dim)
    log_support = n_support.clamp(min=2.0).log()
    conf = 1.0 - entropy / log_support
    # A single legal action leaves nothing to prefer: no preference means no
    # knowledge to transfer, so the neutral value is used instead.
    conf = torch.where(n_support > 1, conf, torch.full_like(conf, 0.5))
    return conf.clamp(0.0, 1.0)


# ----------------------------------------------------------------------
# Individual level
# ----------------------------------------------------------------------
def individual_distribution(
    off_q: torch.Tensor,
    on_q: torch.Tensor,
    avail: torch.Tensor,
    temp: float,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Boltzmann action distributions of the teacher and of the online network.

    The Q values are standardised over the legal actions *before* the
    softmax: the two networks have unrelated output scales, and without the
    standardisation the softmax of whichever network happens to output
    larger numbers would dominate the comparison.

    ``off_q``/``on_q``/``avail``: [B, T, N, A].  Returns two [B, T, N, A]
    probability tensors; the offline one is detached because the teacher is
    frozen and must never receive a gradient.
    """
    p_off = _legal_softmax(
        standardized_q(off_q.detach(), avail, eps), avail, temp
    )
    p_on = _legal_softmax(standardized_q(on_q, avail, eps), avail, temp)
    return p_off, p_on


def individual_log_distribution(
    on_q: torch.Tensor,
    avail: torch.Tensor,
    temp: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """log of the online action distribution; keeps the gradient.

    ``on_q``/``avail``: [B, T, N, A] -> [B, T, N, A].
    """
    return _legal_log_softmax(standardized_q(on_q, avail, eps), avail, temp)


def individual_selection(
    off_q: torch.Tensor,
    on_q: torch.Tensor,
    avail: torch.Tensor,
    temp: float,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Individual reuse weight ``w_i = sg[C_i * R_i]``.

    ``C_i`` is the confidence of the offline preference (the inverse
    normalised entropy of the offline distribution over the legal actions)
    and ``R_i`` is the relevance of that preference to the live policy (the
    Bhattacharyya coefficient between the two distributions).

    The result is [B, T, N] and is fully detached: deciding what to reuse
    never back-propagates into either network.
    """
    with torch.no_grad():
        p_off, p_on = individual_distribution(off_q, on_q, avail, temp, eps)
        conf = _entropy_confidence(p_off, legal_count(avail).to(p_off.dtype))
        relev = bhattacharyya(p_off, p_on, dim=-1)
        weight = (conf * relev).detach()
    return weight, {
        "conf": conf,
        "relev": relev,
        "p_off": p_off,
        "p_on": p_on,
    }


# ----------------------------------------------------------------------
# Team level
# ----------------------------------------------------------------------
@dataclass
class TeamCandidates:
    """The joint-action candidates of the team level and their team values.

    ``joint_actions``: [B, T, C, N] -- the candidate joint actions.
    ``q_tot_off``/``q_tot_on``: [B, T, C] -- the offline and the online team
    value of every candidate.  The offline one is detached (the teacher is
    frozen), the online one keeps the graph.
    ``valid``: [B, T, C] -- which candidates are usable.  A candidate that
    repeats an earlier one and a candidate that contains an illegal action
    are dropped, so the softmax below never sees the same joint action
    twice and never mixes an illegal action into the team value.
    """

    joint_actions: torch.Tensor
    q_tot_off: torch.Tensor
    q_tot_on: torch.Tensor
    valid: torch.Tensor


def _legal_joint_mask(joints: torch.Tensor, avail: torch.Tensor) -> torch.Tensor:
    """True where every action of the joint action is legal. [B, T, C]"""
    b, t, c, n = joints.shape
    a_dim = avail.shape[-1]
    expanded = avail.unsqueeze(-3).expand(b, t, c, n, a_dim)
    picked = torch.gather(expanded, -1, joints.unsqueeze(-1))  # [B, T, C, N, 1]
    return picked.squeeze(-1).all(dim=-1)  # [B, T, C]


def _unique_joint_mask(joints: torch.Tensor) -> torch.Tensor:
    """Drop a candidate that repeats an earlier one. [B, T, C]

    A repeated joint action would occupy two slots of the softmax, which
    would silently give it double the probability mass.
    """
    b, t, c, n = joints.shape
    keep = torch.ones(b, t, c, dtype=torch.bool, device=joints.device)
    for i in range(1, c):
        same = (joints[:, :, i].unsqueeze(-2) == joints[:, :, :i]).all(dim=-1)
        keep[:, :, i] = ~same.any(dim=-1)
    return keep


def build_team_candidates(
    off_q: torch.Tensor,
    on_q: torch.Tensor,
    avail: torch.Tensor,
    states: torch.Tensor,
    offline_mixer,
    online_mixer,
    n_coord_cand: int,
) -> TeamCandidates:
    """Build the team-level candidate set and its offline/online team values.

    The candidate set is

        C(s) = { a^off, a^on, a^coord_1, ..., a^coord_K }

    where ``a^off`` and ``a^on`` are the offline and the online greedy joint
    actions and ``a^coord_k`` moves a rotating window of agents from their
    offline greedy action to their offline runner-up.  The coordination
    candidates are what makes this a *team* level: a single-agent
    counterfactual would only repeat what the individual level already
    measures, while a candidate in which several agents move together
    encodes a coordination pattern that neither level can see on its own.

    ``off_q``/``on_q``/``avail``: [B, T, N, A]; ``states``: [B, T, S].
    """
    a_off = masked_argmax(off_q, avail)  # [B, T, N]
    a_on = masked_argmax(on_q, avail)  # [B, T, N]
    # The runner-up only exists when the agent has more than one legal
    # action; where it does not, the coordination candidate it takes part in
    # is dropped below because it contains an illegal action.
    a_second = masked_second_argmax(off_q, avail, a_off)
    coord = coordination_joint_actions(a_off, a_second, n_coord_cand)  # [B, T, K, N]
    joints = torch.cat(
        [a_off.unsqueeze(-2), a_on.unsqueeze(-2), coord], dim=-2
    )  # [B, T, C, N]

    valid = _legal_joint_mask(joints, avail) & _unique_joint_mask(joints)
    # The offline greedy joint action is the reference of the set and is
    # always kept, so the candidate set can never become empty.
    valid[:, :, 0] = True

    q_tot_off = mix_joint_actions(
        offline_mixer, off_q.detach(), joints, states
    ).squeeze(-1)
    q_tot_on = mix_joint_actions(online_mixer, on_q, joints, states).squeeze(-1)
    return TeamCandidates(
        joint_actions=joints,
        q_tot_off=q_tot_off,
        q_tot_on=q_tot_on,
        valid=valid,
    )


def _standardize_candidates(
    q_tot: torch.Tensor, valid: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Zero-mean unit-variance team value over the candidate set. [B, T, C]

    The standardisation happens *inside* the candidate set: the two mixers
    have unrelated output scales, and only the relative order of the
    candidates is meaningful.
    """
    q4 = q_tot.unsqueeze(-2)  # [B, T, 1, C]
    avail4 = valid.unsqueeze(-2)  # [B, T, 1, C]
    return standardized_q(q4, avail4, eps).squeeze(-2)


def team_distribution(
    cand: TeamCandidates, temp: float, eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Boltzmann distributions over the candidate set. [B, T, C]

    The offline and the online team values are standardised inside the
    candidate set and turned into a distribution over the candidates, so
    that the two can be compared as distributions.
    """
    t = max(float(temp), 1e-6)
    q_std_off = _standardize_candidates(cand.q_tot_off, cand.valid, eps)
    q_std_on = _standardize_candidates(cand.q_tot_on, cand.valid, eps)
    p_off = _candidate_softmax(q_std_off, cand.valid, t)
    p_on = _candidate_softmax(q_std_on, cand.valid, t)
    return p_off, p_on


def team_log_distribution(
    cand: TeamCandidates, temp: float, eps: float = 1e-6
) -> torch.Tensor:
    """log of the online candidate distribution; keeps the gradient."""
    q_std_on = _standardize_candidates(cand.q_tot_on, cand.valid, eps)
    return _candidate_log_softmax(q_std_on, cand.valid, max(float(temp), 1e-6))


def _candidate_softmax(
    q_std: torch.Tensor, valid: torch.Tensor, temp: float
) -> torch.Tensor:
    """Softmax over the valid candidates only. [B, T, C]"""
    logits = (q_std / max(float(temp), 1e-6)).masked_fill(~valid, NEG_INF)
    return torch.softmax(logits, dim=-1)


def _candidate_log_softmax(
    q_std: torch.Tensor, valid: torch.Tensor, temp: float
) -> torch.Tensor:
    """log of the candidate softmax, with 0 on the invalid candidates."""
    logits = (q_std / max(float(temp), 1e-6)).masked_fill(~valid, NEG_INF)
    return torch.log_softmax(logits, dim=-1).masked_fill(~valid, 0.0)


def team_selection(
    cand: TeamCandidates, temp: float, eps: float = 1e-6
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Team reuse weight ``w_team = sg[C_team * R_team]``.

    The confidence is the inverse normalised entropy of the offline
    distribution over the candidates: the offline team value has to tell
    the coordination patterns apart clearly, otherwise there is no team
    preference worth transferring.  The relevance is the Bhattacharyya
    coefficient between the offline and the online distribution over the
    same candidates.

    Returns the weight shaped [B, T] and its diagnostics.
    """
    with torch.no_grad():
        p_off, p_on = team_distribution(cand, temp, eps)
        n_valid = cand.valid.sum(dim=-1).to(p_off.dtype)
        conf = _entropy_confidence(p_off, n_valid)
        relev = bhattacharyya(p_off, p_on, dim=-1)
        weight = (conf * relev).detach()
    return weight, {
        "conf": conf,
        "relev": relev,
        "n_valid": n_valid,
        "p_off": p_off,
        "p_on": p_on,
    }
