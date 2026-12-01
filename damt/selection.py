# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Dual-level margin selection: how strongly the offline preference was stated.

DAMT-QMIX transfers the **margin** of an offline preference, not the
preference itself.  DSKT-QMIX asks the online network to reproduce the offline
*ordering* ("action 0 beats action 2") and uses the offline confidence only to
weight that request.  DAMT-QMIX asks a different question: it measures the gap
the offline network leaves between its best action and its runner-up, and asks
the online network to keep a gap at least as wide.  What moves across the
offline-to-online boundary is therefore the *strength* with which the ordering
was expressed, not the ordering's identity -- DSKT asks "is the offline
ordering still correct?", DAMT asks "is the offline ordering still as decisive
as it was?".

Both levels answer that question the same way, from the same two quantities:

* the **offline margin** -- how far the offline teacher separates its best
  action from its runner-up, standardised by the spread of its own Q values.
  A wide gap means the teacher had a real preference; a gap near zero means
  the preference was arbitrary and reproducing it would reproduce noise;
* the **online margin** -- the *same* pair of actions measured on the online
  network.  Measuring the same pair is what makes the two numbers comparable;
  re-deriving the online runner-up would compare two different comparisons.

The reuse weight is the product of the two sigmoids, so it is bounded in
[0, 1] and carries no gradient: the selection reads the two networks, it never
writes to them.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch

from qmix.candidates import (
    NEG_INF,
    coordination_joint_actions,
    greedy_per_agent_q,
    legal_count,
    masked_argmax,
    masked_second_argmax,
    mix_joint_actions,
    standardized_q,
)


def individual_margins(
    off_q: torch.Tensor,
    on_q: torch.Tensor,
    avail: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Top-1/runner-up action pair and the standardised margins on both sides.

    The action pair comes from the *offline* teacher: ``a_top`` is its greedy
    legal action and ``a_second`` its best legal runner-up.  The online margin
    is then measured on that very pair, so "the offline preference" and "the
    online preference" refer to the same two actions.

    ``off_q``/``on_q``/``avail``: [B, T, N, A].  Returns ``(a_top, a_second,
    margin_off, margin_on, valid)``; the actions are [B, T, N] long tensors,
    the margins are [B, T, N] and ``valid`` marks the agents that have a
    runner-up to compare against at all.

    An agent with a single legal action has no runner-up, so its margin is
    undefined.  It is reported as the neutral 0 (which reads as a confidence of
    one half) and flagged as invalid, and the caller keeps it out of the loss.
    """
    a_top = masked_argmax(off_q, avail)
    a_second = masked_second_argmax(off_q, avail, a_top)
    valid = legal_count(avail) > 1

    # Standardising by the spread of the legal Q values makes the two margins
    # comparable: the offline and the online networks put their Q values on
    # different scales, and a raw gap would be dominated by whichever network
    # happens to output larger numbers.
    z_off = standardized_q(off_q.detach(), avail, eps)
    z_on = standardized_q(on_q, avail, eps)
    margin_off = greedy_per_agent_q(z_off, a_top) - greedy_per_agent_q(z_off, a_second)
    margin_on = greedy_per_agent_q(z_on, a_top) - greedy_per_agent_q(z_on, a_second)

    zero = torch.zeros_like(margin_off)
    margin_off = torch.where(valid, margin_off, zero).detach()
    margin_on = torch.where(valid, margin_on, zero)
    return a_top, a_second, margin_off, margin_on, valid


def individual_selection(
    off_q: torch.Tensor,
    on_q: torch.Tensor,
    avail: torch.Tensor,
    conf_temp: float,
    rank_temp: float,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Individual reuse weight ``w_i = sg[sigmoid(m_off/T_c) * sigmoid(m_on/T_r)]``.

    The first factor says how decisive the offline preference was; the second
    says whether the online network still recognises that preference.  Both
    are needed: a wide offline gap that the online network no longer shares
    would drag the live policy back to a stale preference, and a narrow
    offline gap carries no information worth dragging anything towards.

    ``off_q``/``on_q``/``avail``: [B, T, N, A].  Returns the weight [B, T, N]
    and a dictionary of diagnostics.
    """
    a_top, a_second, margin_off, margin_on, valid = individual_margins(
        off_q, on_q, avail, eps
    )
    conf = torch.sigmoid(margin_off / max(float(conf_temp), 1e-6))
    agree = torch.sigmoid(margin_on / max(float(rank_temp), 1e-6))
    weight = (conf * agree).detach()
    return weight, {
        "a_top": a_top,
        "a_second": a_second,
        "margin_off": margin_off,
        "margin_on": margin_on,
        "valid": valid,
        "conf": conf.detach(),
        "agree": agree.detach(),
    }


def team_candidates(
    off_q: torch.Tensor,
    on_q: torch.Tensor,
    avail: torch.Tensor,
    n_cand: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The joint-action candidate set and the mask of its usable members.

    The candidate set is

        C(s) = { a^off, a^on, a^coord_1, ..., a^coord_K }

    where the coordination candidates move *several* agents away from the
    offline joint action at once.  That is the point of the team level: a
    single-agent deviation is exactly what the individual level already
    measures, so a team level built from single-agent counterfactuals would
    only repeat it.  A joint deviation asks whether the team value survives a
    *coordination* pattern breaking, which no single agent can answer alone.

    ``a_second`` is the offline runner-up of each agent; an agent with a single
    legal action has none and therefore keeps its own action, so a
    coordination candidate never proposes an illegal joint action.

    ``off_q``/``on_q``/``avail``: [B, T, N, A].  Returns the joint actions
    [B, T, C, N], their validity mask [B, T, C], the offline joint action
    [B, T, N] and the online joint action [B, T, N].  The pivot ``a^off`` is
    always candidate 0.
    """
    a_off = masked_argmax(off_q, avail)
    a_on = masked_argmax(on_q, avail)

    n_legal = legal_count(avail)
    a_second = masked_second_argmax(off_q, avail, a_off)
    a_second = torch.where(n_legal > 1, a_second, a_off)

    coord = coordination_joint_actions(a_off, a_second, n_cand)  # [B, T, K, N]
    joint = torch.cat(
        [a_off.unsqueeze(-2), a_on.unsqueeze(-2), coord], dim=-2
    )  # [B, T, 1 + 1 + K, N]

    valid = torch.ones(joint.shape[:-1], dtype=torch.bool, device=joint.device)
    # The online joint action is dropped when it coincides with the pivot:
    # it would otherwise be counted twice in a set that is meant to be a set.
    valid[..., 1] = ~(a_on == a_off).all(dim=-1)
    # A coordination candidate that reproduces the pivot is not a competitor
    # either; keeping it would put the pivot into its own competitor set.
    valid[..., 2:] = ~(coord == a_off.unsqueeze(-2)).all(dim=-1)
    return joint, valid, a_off, a_on


def _team_margin(
    q_tot: torch.Tensor, valid: torch.Tensor, eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Team margin of a candidate set: (pivot - best competitor) / std_C.

    ``q_tot``: [B, T, C, 1] the team value of every candidate; ``valid``:
    [B, T, C].  Returns the margin [B, T] and a flag [B, T] that is false when
    the candidate set holds no competitor at all, in which case the margin is
    undefined and reported as the neutral 0.
    """
    w = valid.to(q_tot.dtype).unsqueeze(-1)  # [B, T, C, 1]
    count = w.sum(dim=-2, keepdim=True).clamp(min=1.0)  # [B, T, 1, 1]
    mean = (q_tot * w).sum(dim=-2, keepdim=True) / count
    var = (((q_tot - mean) ** 2) * w).sum(dim=-2, keepdim=True) / count
    # The variance is floored before the square root: a candidate set that
    # holds a single member has a variance of exactly zero, and the
    # derivative of ``sqrt`` at zero is infinite, so the backward pass would
    # turn the (finite) forward value into a NaN gradient that then spreads
    # through the optimiser into every parameter.
    std = (var.clamp(min=0) + eps * eps).sqrt()  # [B, T, 1, 1]

    pivot = q_tot[:, :, 0:1]  # [B, T, 1, 1]
    competitor = valid.clone()
    competitor[:, :, 0] = False
    best = q_tot.masked_fill(
        ~competitor.unsqueeze(-1), NEG_INF
    ).max(dim=-2, keepdim=True).values  # [B, T, 1, 1]
    has_competitor = competitor.any(dim=-1, keepdim=True).unsqueeze(-1)  # [B, T, 1, 1]

    margin = torch.where(
        has_competitor,
        (pivot - best) / (std + eps),
        torch.zeros_like(pivot),
    )
    b_dim, t_dim = q_tot.shape[0], q_tot.shape[1]
    return margin.reshape(b_dim, t_dim), has_competitor.reshape(b_dim, t_dim)


def team_selection(
    off_q: torch.Tensor,
    on_q: torch.Tensor,
    avail: torch.Tensor,
    states: torch.Tensor,
    offline_mixer,
    online_mixer,
    conf_temp: float,
    rank_temp: float,
    n_cand: int,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Team reuse weight ``w_T = sg[sigmoid(m_T^off/T_c) * sigmoid(m_T^on/T_r)]``.

    The team margin is the gap between the offline joint action and the best
    competitor in the coordination candidate set, measured on the *same*
    candidate set with the offline mixer and with the online mixer.  The
    offline mixer says how much the team value would lose if the offline
    coordination broke; the online mixer says whether the live team still
    loses that much.

    ``off_q``/``on_q``/``avail``: [B, T, N, A]; ``states``: [B, T, S].  Returns
    the weight [B, T] and a dictionary of diagnostics.  The online margin
    keeps its graph so the team transfer loss can shape the live mixer.
    """
    joint, valid, a_off, a_on = team_candidates(off_q, on_q, avail, n_cand)
    with torch.no_grad():
        q_off = mix_joint_actions(offline_mixer, off_q.detach(), joint, states)
    q_on = mix_joint_actions(online_mixer, on_q, joint, states)

    margin_off, has_competitor = _team_margin(q_off, valid, eps)
    margin_on, _ = _team_margin(q_on, valid, eps)

    conf = torch.sigmoid(margin_off / max(float(conf_temp), 1e-6))
    agree = torch.sigmoid(margin_on / max(float(rank_temp), 1e-6))
    weight = (conf * agree).detach()
    return weight, {
        "margin_off": margin_off,
        "margin_on": margin_on,
        "valid": has_competitor,
        "conf": conf.detach(),
        "agree": agree.detach(),
        "n_candidates": valid.sum(dim=-1),
        "joint_actions": joint,
        "a_off": a_off,
        "a_on": a_on,
    }
