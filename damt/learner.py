# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""DAMT-QMIX: Dual-level Adaptive Margin Transfer.

The algorithm keeps exactly two networks, the same as every other learner in
this framework:

* a **frozen offline QMIX**, the knowledge teacher, and
* a **trainable online QMIX**, the only network that acts and the only one
  that receives gradients.

No selector network, no critic, no gate parameter and no ensemble is
introduced.  What decides *how much* offline knowledge is reused are two
non-parametric weights computed from quantities the two networks already
produce: ``w_i`` per agent and ``w_T`` for the team.

The objective is

    L = L_TD^on + lambda_ind * L_ind + lambda_team * L_team

where ``L_TD^on`` is the ordinary QMIX TD loss on online experience only, and
the two transfer losses move the offline *margin* into the online network:

* the individual loss asks each agent to keep a gap between the offline top
  action and the offline runner-up at least as wide as the offline gap was;
* the team loss asks the same of the team value over a set of coordination
  candidates in which several agents deviate at once.

How DAMT differs from DSKT-QMIX, which also runs on the same two networks:

* DSKT transfers the offline **ordering** -- it asks the online network to
  rank the offline pivot above the alternatives, and uses the offline
  confidence only as a weight on that request;
* DAMT transfers the **margin** of the offline preference -- it asks the
  online network to reproduce the *width* of the offline gap, and the width
  itself is what the loss penalises.  DSKT asks "is the offline ordering
  still correct?", DAMT asks "is the offline ordering still as decisive as it
  was?".

Because only a gap moves across the boundary, the online network keeps its own
value scale, and the TD loss never sees an offline transition: the offline
buffer is a source of comparisons, not a source of Bellman supervision.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from damt.selection import individual_selection, team_selection
from damt.transfer import individual_margin_loss, team_margin_loss
from qmix.dual_level import DualLevelTransferLearner


class DAMTLearner(DualLevelTransferLearner):
    """Online QMIX with dual-level adaptive margin transfer.

    Extra hyper-parameters on top of the shared :class:`DualLevelTransferLearner`
    arguments:

    Args:
        margin_temp: temperature ``T_m`` of the margin hinge.  Small values
            make the hinge switch sharply between "the online gap is wide
            enough" and "it is not"; large values soften it into a smooth
            pull.
        margin_cap: the upper bound ``m_max`` on the margin the online network
            is asked to reproduce.  It stops one extreme offline gap from
            demanding an extreme online gap that no live decision supports.
        n_coord_cand: number ``K`` of coordination candidates in the team
            candidate set.  ``None`` (the default) means ``n_agents``.
        eps: numerical floor added to the standard deviations and to the
            temperature divisors.

    ``conf_temp`` (``T_c``) and ``rank_temp`` (``T_r``) come from the base
    class and temperature the two sigmoids of the reuse weights.  The base
    class also exposes ``behav_temp``; DAMT does not use it, because DAMT
    measures agreement through the margin rather than through a Boltzmann
    policy.
    """

    checkpoint_stem = "damt"

    def __init__(
        self,
        n_agents: int,
        n_actions: int,
        obs_dim: int,
        state_dim: int,
        *,
        linear_layer_dim: int = 64,
        recurrent_layer_dim: int = 64,
        mixer_embed_dim: int = 32,
        mixer_hyper_dim: int = 64,
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        td_lambda: float = 0.6,
        grad_norm_clip: float = 10.0,
        target_update_interval: int = 200,
        batch_size_run: int = 1,
        add_agent_id_to_obs: bool = True,
        lambda_ind: float = 1.0,
        lambda_team: float = 1.0,
        conf_temp: float = 1.0,
        behav_temp: float = 1.0,
        rank_temp: float = 1.0,
        margin_temp: float = 1.0,
        margin_cap: float = 4.0,
        n_coord_cand: Optional[int] = None,
        eps: float = 1e-6,
        transfer_batch_size: int = 16,
        device: str = "cuda",
    ):
        super().__init__(
            n_agents,
            n_actions,
            obs_dim,
            state_dim,
            linear_layer_dim=linear_layer_dim,
            recurrent_layer_dim=recurrent_layer_dim,
            mixer_embed_dim=mixer_embed_dim,
            mixer_hyper_dim=mixer_hyper_dim,
            learning_rate=learning_rate,
            gamma=gamma,
            td_lambda=td_lambda,
            grad_norm_clip=grad_norm_clip,
            target_update_interval=target_update_interval,
            batch_size_run=batch_size_run,
            add_agent_id_to_obs=add_agent_id_to_obs,
            lambda_ind=lambda_ind,
            lambda_team=lambda_team,
            conf_temp=conf_temp,
            behav_temp=behav_temp,
            rank_temp=rank_temp,
            transfer_batch_size=transfer_batch_size,
            device=device,
        )
        self.margin_temp = float(margin_temp)
        self.margin_cap = float(margin_cap)
        self.n_coord_cand = (
            int(n_coord_cand) if n_coord_cand is not None else int(n_agents)
        )
        self.eps = float(eps)

    # ------------------------------------------------------------------
    # Algorithm hook
    # ------------------------------------------------------------------
    def _knowledge_transfer(
        self, offline_batch: Dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        """Both adaptive margin losses on a batch of offline trajectories.

        The returned loss already carries the ``lambda_ind``/``lambda_team``
        weights, because the base class adds it to the TD loss as it stands.
        """
        self._require_teacher()

        off_q = self._teacher_unroll(offline_batch)  # [B, T, N, A], frozen
        on_q = self._forward_qs(offline_batch, target=False)  # [B, T, N, A]

        # Work on the transition range so the mask lines up with the TD loss.
        off_q = off_q[:, :-1]
        on_q = on_q[:, :-1]
        avail = offline_batch["avail_actions"][:, :-1]
        states = offline_batch["state"][:, :-1]
        mask = offline_batch["filled"][:, :-1].float().squeeze(-1)  # [B, T]

        w_ind, ind_stats = individual_selection(
            off_q, on_q, avail, self.conf_temp, self.rank_temp, self.eps
        )
        w_team, team_stats = team_selection(
            off_q,
            on_q,
            avail,
            states,
            self.offline_mixer,
            self.mixer,
            self.conf_temp,
            self.rank_temp,
            self.n_coord_cand,
            self.eps,
        )

        loss_ind, _ = individual_margin_loss(
            ind_stats["margin_off"],
            ind_stats["margin_on"],
            w_ind,
            mask,
            ind_stats["valid"],
            self.margin_temp,
            self.margin_cap,
        )
        loss_team, _ = team_margin_loss(
            team_stats["margin_off"],
            team_stats["margin_on"],
            w_team,
            mask,
            team_stats["valid"],
            self.margin_temp,
            self.margin_cap,
        )

        loss = self.lambda_ind * loss_ind + self.lambda_team * loss_team
        return loss, self._transfer_stats(
            loss_ind, loss_team, w_ind, w_team, mask, ind_stats, team_stats
        )

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------
    def _transfer_stats(
        self,
        loss_ind: torch.Tensor,
        loss_team: torch.Tensor,
        w_ind: torch.Tensor,
        w_team: torch.Tensor,
        mask: torch.Tensor,
        ind_stats: Dict[str, torch.Tensor],
        team_stats: Dict[str, torch.Tensor],
    ) -> Dict[str, float]:
        """Masked means of the transfer diagnostics, as plain floats."""
        ind_mask = mask.unsqueeze(-1) * ind_stats["valid"].to(mask.dtype)
        ind_den = ind_mask.sum().clamp(min=1.0)
        team_mask = mask * team_stats["valid"].to(mask.dtype)
        team_den = team_mask.sum().clamp(min=1.0)

        def ind_mean(x: torch.Tensor) -> float:
            return float((x * ind_mask).sum().item() / ind_den.item())

        def team_mean(x: torch.Tensor) -> float:
            return float((x * team_mask).sum().item() / team_den.item())

        stats = {
            "damt/loss_ind": float(loss_ind.detach().item()),
            "damt/loss_team": float(loss_team.detach().item()),
            "damt/w_ind_mean": ind_mean(w_ind),
            "damt/w_team_mean": team_mean(w_team),
            "damt/margin_ind_off_mean": ind_mean(ind_stats["margin_off"]),
            "damt/margin_ind_on_mean": ind_mean(ind_stats["margin_on"]),
            "damt/margin_team_off_mean": team_mean(team_stats["margin_off"]),
            "damt/margin_team_on_mean": team_mean(team_stats["margin_on"]),
            "damt/conf_ind_mean": ind_mean(ind_stats["conf"]),
            "damt/agree_ind_mean": ind_mean(ind_stats["agree"]),
            "damt/conf_team_mean": team_mean(team_stats["conf"]),
            "damt/agree_team_mean": team_mean(team_stats["agree"]),
            "damt/n_cand_team_mean": team_mean(team_stats["n_candidates"]),
            "damt/action_agreement": float(
                (team_stats["a_on"] == team_stats["a_off"]).to(torch.float32).mean().item()
            ),
        }
        return stats
