# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Adaptive margin transfer: keep the offline *gap* as wide as it was.

The transfer loss is a hinge on the margin itself, not on the ordering.  For
every agent the offline teacher left a gap between its best action and its
runner-up; the online network is asked to leave a gap at least as wide:

    L_ind = E[ sum_i w_i * softplus( ( min(m_i^off, m_max) - m_i^on ) / T_m ) ]

and the same at the team level over the coordination candidate set:

    L_team = E[ w_T * softplus( ( min(m_T^off, m_max) - m_T^on ) / T_m ) ]

Three properties make this different from DSKT-QMIX's pairwise ranking loss:

* the quantity that is penalised is the *size* of the preference, so an
  ordering the offline network was lukewarm about is reproduced only weakly,
  while an ordering it was decisive about is reproduced strongly;
* ``min(m^off, m_max)`` caps the target.  Without the cap a single extreme
  offline gap would demand an extreme online gap, and the online network
  would be pulled towards a margin no live decision supports;
* the target ``min(m^off, m_max)`` is a constant of the offline teacher and is
  detached, so the gradient reaches the online network through the online
  margin only.  The online network keeps its own value scale; no offline Q
  value is ever copied into it.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def _margin_target(
    margin_off: torch.Tensor, margin_cap: float
) -> torch.Tensor:
    """The constant the online margin is asked to reach: ``min(m_off, m_max)``.

    The offline side is detached twice over: the teacher is frozen, and a
    target must never be something the optimiser can lower by moving the
    offline network.
    """
    return torch.clamp(margin_off.detach(), max=float(margin_cap))


def individual_margin_loss(
    margin_off: torch.Tensor,
    margin_on: torch.Tensor,
    weight: torch.Tensor,
    mask: torch.Tensor,
    valid: torch.Tensor,
    margin_temp: float = 1.0,
    margin_cap: float = 4.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Individual adaptive margin loss.

    ``margin_off``/``margin_on``: [B, T, N]; ``weight``: [B, T, N]; ``mask``:
    [B, T]; ``valid``: [B, T, N] flags the agents that have a runner-up at
    all.  The loss is the expectation over the valid steps of the sum over the
    valid agents of the weighted hinge.

    The gradient flows through ``margin_on`` alone: the target is a detached
    constant, and ``weight`` carries no gradient either.
    """
    temp = max(float(margin_temp), 1e-6)
    target = _margin_target(margin_off, margin_cap)
    per_agent = F.softplus((target - margin_on) / temp)  # [B, T, N]

    agent_mask = mask.unsqueeze(-1) * valid.to(per_agent.dtype)  # [B, T, N]
    per_step = (weight * per_agent * agent_mask).sum(dim=-1)  # [B, T]
    loss = (per_step * mask).sum() / mask.sum().clamp(min=1.0)

    return loss, {
        "per_agent": per_agent.detach(),
        "target": target,
        "per_step": per_step.detach(),
    }


def team_margin_loss(
    margin_off: torch.Tensor,
    margin_on: torch.Tensor,
    weight: torch.Tensor,
    mask: torch.Tensor,
    valid: torch.Tensor,
    margin_temp: float = 1.0,
    margin_cap: float = 4.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Team adaptive margin loss over the coordination candidate set.

    ``margin_off``/``margin_on``/``weight``/``valid``: [B, T]; ``mask``:
    [B, T].  The loss is the expectation over the valid steps of the weighted
    hinge on the team margin.
    """
    temp = max(float(margin_temp), 1e-6)
    target = _margin_target(margin_off, margin_cap)
    per_step = F.softplus((target - margin_on) / temp)  # [B, T]
    per_step = weight * per_step * valid.to(per_step.dtype) * mask

    loss = per_step.sum() / mask.sum().clamp(min=1.0)
    return loss, {
        "per_step": per_step.detach(),
        "target": target,
    }
