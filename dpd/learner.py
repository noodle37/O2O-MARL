# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""DPD-QMIX: Dual-level Preference Distribution Distillation QMIX.

The algorithm keeps exactly two networks:

* a **frozen offline QMIX**, the knowledge teacher, and
* a **trainable online QMIX**, the only network that acts and the only one
  that receives gradients.

No selector network, no critic, no gate parameter and no ensemble is
introduced.  What decides *how much* offline knowledge is reused are two
non-parametric weights computed from the distributions the two networks
already produce: ``w_i`` per agent and ``w_team`` for the team.

The optimisation objective is

    L = L_TD^on + lambda_I * L_ind + lambda_T * L_team

where ``L_TD^on`` is the ordinary QMIX TD loss on online experience only,
and the two transfer losses distil the offline *action distribution*
(individually and jointly) into the online network, weighted by the reuse
weights.

**How DPD differs from DSKT-QMIX.**  Both algorithms use the same two
networks and the same two-level structure, and they answer the same
question -- how much of the offline preference is still worth reusing -- but
they read the answer off the networks differently:

* DSKT transfers a **ranking**.  It measures the offline preference by the
  top-two margin, measures the relevance by the online probability of the
  offline greedy action, and moves the relation "a is better than b" into
  the online network with a pairwise hinge.
* DPD transfers a **distribution**.  It measures the offline preference by
  the inverse normalised entropy of the offline Boltzmann distribution,
  measures the relevance by the Bhattacharyya coefficient between the
  offline and the online distributions, and moves the whole distribution
  into the online network with a KL divergence.

The two therefore make different research claims, and they can be compared
directly because the plumbing (the networks, the TD loss, the batch layout)
is identical.  DSKT only constrains the first place of the online policy,
while DPD also constrains how much probability mass the online policy puts
on the rest of the actions; DSKT's confidence is blind to how the offline
mass is spread, while DPD's is not.

Two deliberate choices are shared with DSKT:

* the TD loss never sees an offline transition.  The offline buffer is a
  source of *distributions to imitate*, not a source of Bellman
  supervision, so a stale transition cannot keep pushing the online team
  through a distribution the other agents have already left;
* no absolute offline Q value is ever copied.  Only the shape of the
  distribution moves, so the online network keeps its own value scale.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from dpd.selection import (
    build_team_candidates,
    individual_selection,
    team_selection,
)
from dpd.transfer import individual_preference_loss, team_preference_loss
from qmix.dual_level import DualLevelTransferLearner


class DPDLearner(DualLevelTransferLearner):
    """Online QMIX that distils the offline preference *distributions*.

    Extra hyper-parameters on top of :class:`DualLevelTransferLearner`:

    ``distill_temp``
        Temperature ``T_i`` of the individual Boltzmann distribution.  The
        Q values are standardised over the legal actions first, so the
        temperature decides how peaked the target distribution is: a small
        temperature distils a near-deterministic offline policy, a large
        one distils a softer, more exploratory one.  Default 1.0.
    ``team_temp``
        Temperature ``T_T`` of the team Boltzmann distribution over the
        joint-action candidates, with the same meaning at the team level.
        Default 1.0.
    ``n_coord_cand``
        Number ``K`` of multi-agent coordination candidates in the team
        candidate set.  Each candidate moves a rotating window of agents
        from their offline greedy action to their offline runner-up, so the
        window holds ``ceil(N/2)`` agents and the team level needs ``K``
        candidates to cover the agents.  Default: the number of agents.
    ``eps``
        Numerical protection of the standardisations and of the logarithms.
        Default 1e-6.
    """

    checkpoint_stem = "dpd"

    def __init__(
        self,
        n_agents: int,
        n_actions: int,
        obs_dim: int,
        state_dim: int,
        *,
        distill_temp: float = 1.0,
        team_temp: float = 1.0,
        n_coord_cand: Optional[int] = None,
        eps: float = 1e-6,
        **kwargs,
    ):
        super().__init__(n_agents, n_actions, obs_dim, state_dim, **kwargs)
        self.distill_temp = float(distill_temp)
        self.team_temp = float(team_temp)
        # One coordination candidate per agent covers every agent's window.
        self.n_coord_cand = int(n_agents) if n_coord_cand is None else int(n_coord_cand)
        self.eps = float(eps)

    def _knowledge_transfer(
        self, offline_batch: Dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        """Both distillation losses on a batch of offline trajectories.

        The returned loss already carries the ``lambda_ind`` / ``lambda_team``
        weighting, because the base class adds it to the TD loss as it is.
        """
        self._require_teacher()
        off_q = self._teacher_unroll(offline_batch)  # [B, T, N, A], no grad
        on_q = self._forward_qs(offline_batch, target=False)  # [B, T, N, A]
        avail = offline_batch["avail_actions"]
        states = offline_batch["state"]
        # The transfer compares states, so the work happens on the transition
        # range, where the mask lines up with the TD loss.
        off_q = off_q[:, :-1]
        on_q = on_q[:, :-1]
        avail = avail[:, :-1]
        states = states[:, :-1]
        mask = offline_batch["filled"][:, :-1].float().squeeze(-1)  # [B, T]

        # Individual level: distil the per-agent action distribution.
        w_ind, ind_stats = individual_selection(
            off_q, on_q, avail, self.distill_temp, self.eps
        )
        loss_ind, ind_loss_stats = individual_preference_loss(
            off_q, on_q, avail, w_ind, mask, self.distill_temp, self.eps
        )

        # Team level: distil the distribution over the joint-action
        # candidates, which contain multi-agent coordination patterns.
        cand = build_team_candidates(
            off_q,
            on_q,
            avail,
            states,
            self.offline_mixer,
            self.mixer,
            self.n_coord_cand,
        )
        w_team, team_stats = team_selection(cand, self.team_temp, self.eps)
        loss_team, team_loss_stats = team_preference_loss(
            cand, w_team, mask, self.team_temp, self.eps
        )

        m_ind = mask.unsqueeze(-1)
        m_team = mask
        # The individual statistics are per agent, so they are averaged over
        # the valid (batch, timestep, agent) triples and not over the
        # timesteps alone.
        n_ind = float(m_ind.expand_as(w_ind).sum().item())
        n_team = float(m_team.sum().item())
        n_ind = max(n_ind, 1.0)
        n_team = max(n_team, 1.0)
        stats = {
            "dpd/loss_ind": float(loss_ind.detach().item()),
            "dpd/loss_team": float(loss_team.detach().item()),
            "dpd/w_ind_mean": float((w_ind * m_ind).sum().item() / n_ind),
            "dpd/w_team_mean": float((w_team * m_team).sum().item() / n_team),
            "dpd/conf_ind_mean": float(
                (ind_stats["conf"] * m_ind).sum().item() / n_ind
            ),
            "dpd/relev_ind_mean": float(
                (ind_stats["relev"] * m_ind).sum().item() / n_ind
            ),
            "dpd/conf_team_mean": float(
                (team_stats["conf"] * m_team).sum().item() / n_team
            ),
            "dpd/relev_team_mean": float(
                (team_stats["relev"] * m_team).sum().item() / n_team
            ),
            "dpd/kl_ind_mean": float(
                (ind_loss_stats["kl"] * m_ind).sum().item() / n_ind
            ),
            "dpd/kl_team_mean": float(
                (team_loss_stats["kl"] * m_team).sum().item() / n_team
            ),
            "dpd/n_cand_mean": float(
                (cand.valid.sum(dim=-1).to(m_team.dtype) * m_team).sum().item() / n_team
            ),
        }
        return self.lambda_ind * loss_ind + self.lambda_team * loss_team, stats
