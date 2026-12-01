# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""DSKT-QMIX: Dual-level Selective Knowledge Transfer.

The algorithm keeps exactly two networks:

* a **frozen offline QMIX**, the knowledge teacher, and
* a **trainable online QMIX**, the only network that acts and the only one
  that receives gradients.

No selector network, no critic, no gate parameter and no ensemble is
introduced.  What decides *how much* offline knowledge is reused are two
non-parametric weights computed from quantities the two networks already
produce: ``w_i`` per agent and ``w_team`` for the team.

The optimisation objective is

    L = L_TD^on + lambda_I * L_ind + lambda_T * L_team

where ``L_TD^on`` is the ordinary QMIX TD loss on online experience only,
and the two transfer losses move the offline *ordering* of actions
(individually and jointly) into the online network, weighted by the reuse
weights.

Two deliberate choices:

* the TD loss never sees an offline transition.  The offline buffer is used
  only as a source of comparisons, not as a source of Bellman supervision, so
  a stale transition cannot keep pushing the online team through a
  distribution the other agents have already left;
* no absolute offline Q value is ever copied.  Only orderings move, so the
  online network keeps its own value scale.

The network plumbing, the TD loss and the training step live in
``qmix/dual_level.py``; everything that defines this algorithm -- the reuse
weights and the two ranking losses -- lives in ``dskt/selection.py`` and
``dskt/transfer.py``.
"""

from __future__ import annotations

from typing import Dict

import torch

from dskt.selection import individual_selection, team_selection
from dskt.transfer import individual_preference_loss, team_preference_loss
from qmix.candidates import build_joint_candidates
from qmix.dual_level import DualLevelTransferLearner


class DSKTLearner(DualLevelTransferLearner):
    """Online QMIX with dual-level selective transfer of offline *rankings*."""

    checkpoint_stem = "dskt"

    def __init__(
        self,
        n_agents: int,
        n_actions: int,
        obs_dim: int,
        state_dim: int,
        *,
        ind_gap_weighted: bool = False,
        **kwargs,
    ):
        super().__init__(n_agents, n_actions, obs_dim, state_dim, **kwargs)
        # Optional refinement of the individual loss: weight each comparison
        # by how far below the pivot the teacher itself put that action.
        self.ind_gap_weighted = bool(ind_gap_weighted)

    def _knowledge_transfer(
        self, offline_batch: Dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        """Both ranking losses on a batch of offline trajectories."""
        self._require_teacher()
        off_q = self._teacher_unroll(offline_batch)
        on_q = self._forward_qs(offline_batch, target=False)
        avail = offline_batch["avail_actions"]
        states = offline_batch["state"]
        # Work on the transition range so the mask lines up with the TD loss.
        off_q = off_q[:, :-1]
        on_q = on_q[:, :-1]
        avail = avail[:, :-1]
        states = states[:, :-1]
        mask = offline_batch["filled"][:, :-1].float().squeeze(-1)  # [B, T]

        cand = build_joint_candidates(
            off_q, on_q, avail, states, self.offline_mixer, self.mixer
        )
        w_ind, ind_stats = individual_selection(
            off_q, on_q, avail, self.conf_temp, self.behav_temp
        )
        w_team, team_stats = team_selection(
            cand, on_q, avail, self.conf_temp, self.behav_temp
        )

        loss_ind = torch.zeros((), device=self.device)
        loss_team = torch.zeros((), device=self.device)
        if self.lambda_ind > 0.0:
            loss_ind, _ = individual_preference_loss(
                on_q,
                avail,
                cand.a_off,
                w_ind,
                mask,
                self.rank_temp,
                off_q=off_q,
                conf_temp=self.conf_temp,
                gap_weighted=self.ind_gap_weighted,
            )
        if self.lambda_team > 0.0:
            loss_team, _ = team_preference_loss(
                cand, avail, w_team, mask, self.rank_temp, self.conf_temp
            )

        m_ind = mask.unsqueeze(-1)
        m_team = mask
        n_agents = off_q.shape[2]
        # The individual stats are means over (step, agent) pairs, so the
        # denominator has to carry the agent factor too.
        n_ind = m_ind.sum().clamp(min=1.0).item() * n_agents
        n_team = m_team.sum().clamp(min=1.0).item()
        stats = {
            "dskt/loss_ind": float(loss_ind.detach().item()),
            "dskt/loss_team": float(loss_team.detach().item()),
            "dskt/w_ind_mean": float((w_ind * m_ind).sum().item() / n_ind),
            "dskt/w_team_mean": float((w_team * m_team).sum().item() / n_team),
            "dskt/conf_ind_mean": float(
                (ind_stats["conf"] * m_ind).sum().item() / n_ind
            ),
            "dskt/relev_ind_mean": float(
                (ind_stats["relev"] * m_ind).sum().item() / n_ind
            ),
            "dskt/conf_team_mean": float(
                (team_stats["conf"] * m_team).sum().item() / n_team
            ),
            "dskt/relev_team_mean": float(
                (team_stats["relev"] * m_team).sum().item() / n_team
            ),
            "dskt/margin_ind_mean": float(
                (ind_stats["margin"] * m_ind).sum().item() / n_ind
            ),
            "dskt/margin_team_mean": float(
                (team_stats["margin"] * m_team).sum().item() / n_team
            ),
            "dskt/action_agreement": float(
                (cand.a_on == cand.a_off).to(torch.float32).mean().item()
            ),
        }
        total = self.lambda_ind * loss_ind + self.lambda_team * loss_team
        return total, stats
