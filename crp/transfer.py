# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""CRP-QMIX transfer losses.

The individual loss keeps the offline action preference alive, weighted by the
individual reuse weight.  The team loss does something different: it pulls the
online *contribution profile* towards the offline one, weighted by the team
reuse weight.

Neither loss moves an absolute Q value.  The individual loss compares actions,
and the team loss compares how the team value is split across the agents --
both are relations, so the online network keeps its own value scale.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from qmix.candidates import js_divergence

NEG_INF = -1e9


def individual_preference_loss(
    on_q: torch.Tensor,
    avail: torch.Tensor,
    a_off: torch.Tensor,
    weight: torch.Tensor,
    mask: torch.Tensor,
    rank_temp: float,
    off_q: torch.Tensor | None = None,
    conf_temp: float = 1.0,
    gap_weighted: bool = False,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Individual action ranking loss.

    For every agent the offline greedy action is the pivot: the online
    network is asked to keep that action above every other legal action, and
    the request is weighted by the agent's reuse weight ``w_i``.

    ``on_q``/``off_q``/``avail``: [B, T, N, A]; ``a_off``/``weight``: [B, T, N];
    ``mask``: [B, T].
    """
    temp = max(float(rank_temp), 1e-6)
    q_on_at_off = torch.gather(on_q, -1, a_off.unsqueeze(-1)).squeeze(-1)
    delta_on = q_on_at_off.unsqueeze(-1) - on_q  # [B, T, N, A]
    soft = F.softplus(-delta_on / temp)

    actions = torch.arange(on_q.shape[-1], device=on_q.device).view(1, 1, 1, -1)
    valid = avail & (actions != a_off.unsqueeze(-1))
    num = (valid * soft).sum(dim=-1)  # [B, T, N]
    den = valid.sum(dim=-1)

    if gap_weighted and off_q is not None:
        # Optional refinement: weight each comparison by how far below the
        # offline pivot the teacher itself put that action.
        q_off_at_off = torch.gather(off_q, -1, a_off.unsqueeze(-1)).squeeze(-1)
        delta_off = q_off_at_off.unsqueeze(-1) - off_q
        wgt = torch.sigmoid(delta_off / max(float(conf_temp), 1e-6))
        num = (valid * wgt * soft).sum(dim=-1)
        den = (valid * wgt).sum(dim=-1)

    per_agent = num / den.clamp(min=1.0)
    step_mask = mask.unsqueeze(-1)  # [B, T, 1]
    weighted = weight * per_agent * step_mask
    n_agents = on_q.shape[2]
    loss = weighted.sum() / (step_mask.sum() * n_agents).clamp(min=1.0)

    return loss, {
        "per_agent_loss": per_agent.detach(),
        "weight": weight.detach(),
    }


def role_transfer_loss(
    profile_off: torch.Tensor,
    profile_on: torch.Tensor,
    weight: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Contribution-profile transfer loss.

    ``L_role = E[ w_team * D_JS(rho^off || rho^on) ]``.

    The divergence appears twice: once inside the reuse weight, where it
    decides *whether* the old role structure is still worth preserving, and
    once in the loss, where it says *how far* the online profile still is
    from the offline one.  The weight is detached, so the gradient only
    reshapes the online profile.
    """
    div = js_divergence(profile_off, profile_on, dim=-1)  # [B, T]
    per_step = weight * div * mask
    loss = per_step.sum() / mask.sum().clamp(min=1.0)
    return loss, {
        "role_div": div.detach(),
        "weight": weight.detach(),
    }
