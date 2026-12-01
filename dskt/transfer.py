# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Relative preference transfer: move the offline *ordering*, never its scale.

Neither loss copies an offline Q value into the online network.  What is
transferred is a relation -- "the offline action is better than this other
action" -- and the relation is weighted by how much that comparison is worth
trusting:

* the individual loss says: keep the offline agent's action preference;
* the team loss says: keep the offline joint action preference.

Because only the ordering moves, the online network stays free to set its own
value scale, and a comparison the offline network was not confident about
contributes little even when it is transferred at all.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from dskt.candidates import counterfactual_masks, online_joint_is_reference
from qmix.candidates import JointCandidates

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
    ``mask``: [B, T].  Returns the loss and per-agent diagnostics.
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
        # offline pivot the offline network itself put that action, so a
        # comparison the teacher was indifferent about counts for less.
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

    stats = {
        "per_agent_loss": per_agent.detach(),
        "weight": weight.detach(),
    }
    return loss, stats


def team_preference_loss(
    cand: JointCandidates,
    avail: torch.Tensor,
    weight: torch.Tensor,
    mask: torch.Tensor,
    rank_temp: float,
    conf_temp: float,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Team joint-action ranking loss.

    The candidate set is the offline joint action (the pivot), the online
    joint action, and the single-agent counterfactuals of the offline joint
    action.  Each candidate is compared against the pivot with the *offline*
    mixer's value -- that comparison is what makes the loss a transfer of the
    offline team preference rather than a second TD term -- and the online
    mixer is asked to reproduce the same ordering.

    ``weight``: [B, T]; ``mask``: [B, T].  Returns the loss and diagnostics.
    """
    temp = max(float(rank_temp), 1e-6)
    ctemp = max(float(conf_temp), 1e-6)
    n_actions = avail.shape[-1]

    # Counterfactual candidates: one agent deviates from the offline joint
    # action.  Each is weighted by the offline team's own confidence in that
    # comparison.  The reference is unsqueezed to [B, T, 1, 1] so it
    # broadcasts against the [B, T, N, A] candidate block.
    delta_off_cf = cand.q_tot_off_ref.unsqueeze(-1) - cand.q_tot_off_cf  # [B, T, N, A]
    delta_on_cf = cand.q_tot_on_ref.unsqueeze(-1) - cand.q_tot_on_cf
    conf_cf = torch.sigmoid(delta_off_cf / ctemp)
    soft_cf = F.softplus(-delta_on_cf / temp)
    usable, _ = counterfactual_masks(cand, avail, n_actions)
    num_cf = (usable * conf_cf * soft_cf).sum(dim=(-2, -1))  # [B, T]
    den_cf = usable.sum(dim=(-2, -1)).to(usable.dtype)  # [B, T]

    # The online joint action is a candidate of its own, unless it coincides
    # with the pivot -- then the comparison is vacuous and is dropped.
    delta_off_on = (cand.q_tot_off_ref - cand.q_tot_off_on).squeeze(-1)  # [B, T]
    delta_on_on = (cand.q_tot_on_ref - cand.q_tot_on_on).squeeze(-1)
    conf_on = torch.sigmoid(delta_off_on / ctemp)
    soft_on = F.softplus(-delta_on_on / temp)
    keep_on = (~online_joint_is_reference(cand)).to(avail.dtype)  # [B, T]
    num_on = keep_on * conf_on * soft_on
    den_on = keep_on

    num = num_cf + num_on
    den = den_cf + den_on
    per_step = weight * num / den.clamp(min=1.0)
    loss = (per_step * mask).sum() / mask.sum().clamp(min=1.0)

    stats = {
        "n_candidates": den.detach(),
        "weight": weight.detach(),
        "conf_on": conf_on.detach(),
    }
    return loss, stats
