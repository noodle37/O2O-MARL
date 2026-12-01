# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Preference-distribution distillation: move the offline *distribution*.

The two losses below are the DPD counterpart of DSKT's relative preference
transfer, and the difference is the whole point of the comparison between
the two algorithms:

* DSKT transfers a **ranking**.  For every agent the offline greedy action
  becomes the pivot and the online network is asked to keep it above the
  other legal actions.  The relation that moves is "a is better than b".
* DPD transfers a **distribution**.  The offline Boltzmann distribution over
  the legal actions is the target and the online one is the student: the
  loss is ``KL(P_off || P_on)``, so the online network has to put its
  probability mass where the offline network put it, and by how much.

The practical consequence is that DPD constrains the *shape* of the online
policy and not only its first place.  An offline network that spreads its
mass over several actions and one that concentrates it on a single action
produce different targets, and DPD keeps that difference while DSKT cannot
express it at all.

As in DSKT the offline side is detached (the teacher is frozen) and only
the online distribution carries a gradient, and as in DSKT no absolute
offline Q value is ever copied: only the shape of the online distribution
is constrained, so the online network keeps its own value scale.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch

from dpd.selection import (
    TeamCandidates,
    individual_distribution,
    individual_log_distribution,
    team_distribution,
    team_log_distribution,
)


def individual_preference_loss(
    off_q: torch.Tensor,
    on_q: torch.Tensor,
    avail: torch.Tensor,
    weight: torch.Tensor,
    mask: torch.Tensor,
    temp: float,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Individual preference-distribution distillation loss.

    ``KL(P_off || P_on) = sum_a P_off(a) * (log P_off(a) - log P_on(a))``
    is taken over the legal actions, with the offline distribution detached
    and the online one keeping the gradient.  The divergence is weighted by
    the agent's reuse weight ``w_i``, so an agent whose offline preference
    is not worth reusing contributes little.

    The loss is averaged over the valid timesteps of the batch and summed
    over the agents: the individual level is about the team *as a whole*
    adopting each agent's preference, so a longer horizon must not make the
    per-timestep term smaller.

    ``off_q``/``on_q``/``avail``: [B, T, N, A]; ``weight``: [B, T, N];
    ``mask``: [B, T].
    """
    p_off, _ = individual_distribution(off_q, on_q, avail, temp, eps)
    p_off = p_off.detach()
    log_p_off = torch.log(p_off.clamp(min=1e-12))
    log_p_on = individual_log_distribution(on_q, avail, temp, eps)

    kl = (p_off * (log_p_off - log_p_on)).sum(dim=-1)  # [B, T, N]
    step_mask = mask.unsqueeze(-1)  # [B, T, 1]
    per_agent = weight * kl
    loss = (per_agent * step_mask).sum() / step_mask.sum().clamp(min=1.0)
    return loss, {"kl": kl.detach(), "weight": weight.detach()}


def team_preference_loss(
    cand: TeamCandidates,
    weight: torch.Tensor,
    mask: torch.Tensor,
    temp: float,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Team preference-distribution distillation loss.

    The offline distribution over the *joint-action candidates* is the
    target and the online one is the student: the online mixer has to put
    its probability mass on the same candidates, with the same relative
    weights, as the offline mixer did.  Because the candidate set contains
    multi-agent coordination patterns, this is a team-level statement and
    does not repeat what the individual level already measures.

    The loss is averaged over the valid timesteps of the batch.

    ``weight``: [B, T]; ``mask``: [B, T].
    """
    p_off, _ = team_distribution(cand, temp, eps)
    p_off = p_off.detach()
    log_p_off = torch.log(p_off.clamp(min=1e-12))
    log_p_on = team_log_distribution(cand, temp, eps)

    kl = (p_off * (log_p_off - log_p_on)).sum(dim=-1)  # [B, T]
    per_step = weight * kl
    loss = (per_step * mask).sum() / mask.sum().clamp(min=1.0)
    return loss, {"kl": kl.detach(), "weight": weight.detach()}
