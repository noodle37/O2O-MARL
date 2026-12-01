# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""CRP-QMIX: Coordination Role Profile Transfer.

Two networks, no extra trainable module:

* a **frozen offline QMIX**, the teacher;
* a **trainable online QMIX**, the only network that acts.

The individual level migrates the offline action preference.  The team level
migrates something the individual level cannot express: the *contribution
profile* -- how the offline team value was split across the agents at a given
state, and whether the online team still splits it the same way.

The objective is

    L = L_TD^on + lambda_I * L_ind + lambda_T * L_role

The profile is read off the mixer through a single-agent counterfactual: the
team value drop when agent ``i`` plays its runner-up action instead of its
greedy one.  Under QMIX's monotonicity that drop is never negative, and its
normalised version is a state-dependent role assignment.

Everything that defines the algorithm -- the reuse weights and the two
losses -- lives in ``crp/selection.py`` and ``crp/transfer.py``.
"""

from __future__ import annotations

from typing import Dict

import torch

from crp.selection import (
    contribution_profile,
    individual_selection,
    team_selection,
)
from crp.transfer import individual_preference_loss, role_transfer_loss
from qmix.dual_level import DualLevelTransferLearner


class CRPLearner(DualLevelTransferLearner):
    """Online QMIX that selectively reuses the offline role structure."""

    checkpoint_stem = "crp"

    def __init__(
        self,
        n_agents: int,
        n_actions: int,
        obs_dim: int,
        state_dim: int,
        *,
        role_temp: float = 1.0,
        eps: float = 1e-6,
        ind_gap_weighted: bool = False,
        **kwargs,
    ):
        super().__init__(n_agents, n_actions, obs_dim, state_dim, **kwargs)
        # Temperature of the role-similarity term exp(-D_role / T_r).
        self.role_temp = float(role_temp)
        self.eps = float(eps)
        self.ind_gap_weighted = bool(ind_gap_weighted)

    def _knowledge_transfer(
        self, offline_batch: Dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        """The individual ranking loss and the role-profile loss."""
        self._require_teacher()
        off_q = self._teacher_unroll(offline_batch)
        on_q = self._forward_qs(offline_batch, target=False)
        avail = offline_batch["avail_actions"]
        states = offline_batch["state"]
        off_q = off_q[:, :-1]
        on_q = on_q[:, :-1]
        avail = avail[:, :-1]
        states = states[:, :-1]
        mask = offline_batch["filled"][:, :-1].float().squeeze(-1)  # [B, T]

        # Individual level: the offline action preference.
        w_ind, ind_stats = individual_selection(
            off_q, on_q, avail, self.conf_temp, self.behav_temp
        )

        # Team level: the contribution profile of each network.
        drop_off, profile_off, off_info = contribution_profile(
            off_q, avail, states, self.offline_mixer, self.eps, grad=False
        )
        drop_on, profile_on, _ = contribution_profile(
            on_q, avail, states, self.mixer, self.eps, grad=True
        )
        w_team, team_stats = team_selection(
            drop_off,
            profile_off,
            profile_on,
            off_info["q_tot_ref"],
            off_info["q_tot_cf"],
            self.conf_temp,
            self.role_temp,
            self.eps,
        )

        loss_ind = torch.zeros((), device=self.device)
        loss_role = torch.zeros((), device=self.device)
        if self.lambda_ind > 0.0:
            loss_ind, _ = individual_preference_loss(
                on_q,
                avail,
                ind_stats["a_off"],
                w_ind,
                mask,
                self.rank_temp,
                off_q=off_q,
                conf_temp=self.conf_temp,
                gap_weighted=self.ind_gap_weighted,
            )
        if self.lambda_team > 0.0:
            loss_role, _ = role_transfer_loss(
                profile_off, profile_on, w_team, mask
            )

        m_ind = mask.unsqueeze(-1)
        m_team = mask
        n_agents = off_q.shape[2]
        # The individual stats are means over (step, agent) pairs, so the
        # denominator has to carry the agent factor too.
        n_ind = m_ind.sum().clamp(min=1.0).item() * n_agents
        n_team = m_team.sum().clamp(min=1.0).item()
        stats = {
            "crp/loss_ind": float(loss_ind.detach().item()),
            "crp/loss_role": float(loss_role.detach().item()),
            "crp/w_ind_mean": float((w_ind * m_ind).sum().item() / n_ind),
            "crp/w_team_mean": float((w_team * m_team).sum().item() / n_team),
            "crp/conf_ind_mean": float((ind_stats["conf"] * m_ind).sum().item() / n_ind),
            "crp/relev_ind_mean": float(
                (ind_stats["relev"] * m_ind).sum().item() / n_ind
            ),
            "crp/conf_team_mean": float((team_stats["conf"] * m_team).sum().item() / n_team),
            "crp/role_div_mean": float(
                (team_stats["role_div"] * m_team).sum().item() / n_team
            ),
            "crp/drop_off_mean": float((drop_off * m_ind).sum().item() / n_ind),
            "crp/drop_on_mean": float((drop_on * m_ind).sum().item() / n_ind),
            "crp/profile_off_entropy": float(
                (-(profile_off * profile_off.clamp(min=1e-12).log()).sum(-1) * m_team)
                .sum()
                .item()
                / n_team
            ),
        }
        total = self.lambda_ind * loss_ind + self.lambda_team * loss_role
        return total, stats
