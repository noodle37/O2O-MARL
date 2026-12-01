# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Behavioural deviation d(s, a) for the DARE exchange rule in discrete MARL.

The paper (arXiv:2511.03828) measures the behavioural deviation of a sample as

    d(s, a) = dist(a, a_b(s)),

the distance between the executed action and the reference action produced by a
behaviour model pi_b trained on the offline dataset.  Its experiments use an
energy-guided diffusion model; Appendix I additionally reports the online
policy actor as an alternative reference.

In this framework actions are discrete and multi-agent, so the L2 distance
against a deterministic reference action collapses to a near-binary
match/mismatch statistic and carries almost no information about *how far* a
sample is from the offline behaviour.  The discrete analogue used here is the
negative log-likelihood of the executed joint action under the reference
behaviour policy,

    d(s, a) = -(1/N) sum_i log pi_b,i(a_i | tau_i),

averaged over the agents of the joint action.  This is the standard
behavioural-deviation surrogate for a stochastic reference model, it degrades
continuously towards 0 as the executed joint action becomes more reference-like,
and it is already the deviation notion the framework uses for its support gate
(``ovmse.ovm.OVMMixin._offline_support_dev``), so the DARE machinery and the
existing support machinery measure the same quantity.

Three reference models are supported:

``bc``             a behaviour-cloning network trained on the offline dataset.
                   This is the paper-faithful instantiation: the behaviour
                   reference is fitted on the offline data only.
``offline_policy`` the policy implied by the frozen offline QMIX network, i.e.
                   the old team's own policy.  Free to evaluate and always
                   available.
``online_policy``  the live online policy (Appendix I of the paper).
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from qmix.networks import MarlcRNN

BEHAVIOUR_REF_MODES = ("bc", "offline_policy", "online_policy")


def ensure_behaviour_reference(
    learner,
    dataset,
    cache_path: Optional[str] = None,
    batch_size: int = 128,
    max_filled_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Make sure the learner owns a trained behaviour-cloning reference.

    The framework only builds the behaviour network when ``moderate_lambda`` is
    on (the CFCQL behaviour prior).  DARE needs an offline behaviour reference
    regardless of that flag, so a network is created here when it is missing.
    The trained weights are cached per run directory so the online phase does
    not repeat the offline behaviour-cloning cost.
    """
    created = False
    if getattr(learner, "behaviour_network", None) is None:
        obs_in = learner.obs_dim + learner.n_actions
        if learner.add_agent_id_to_obs:
            obs_in += learner.n_agents
        learner.behaviour_network = MarlcRNN(
            obs_in, learner.hidden_dim, learner.n_actions
        ).to(learner.device)
        learner.behaviour_optimizer = torch.optim.Adam(
            learner.behaviour_network.parameters(), lr=float(learner.learning_rate)
        )
        created = True

    previous_budget = learner.max_behaviour_filled_steps
    if max_filled_steps is not None:
        learner.max_behaviour_filled_steps = int(max_filled_steps)
    try:
        learner.train_behaviour(dataset, cache_path=cache_path, batch_size=batch_size)
    finally:
        learner.max_behaviour_filled_steps = previous_budget
    return {
        "created_network": created,
        "cached": bool(cache_path) and os.path.isdir(str(cache_path)),
    }


class BehaviourDeviation:
    """Computes d(s, a) for a batch of episodes under a fixed reference model."""

    def __init__(self, learner, mode: str = "bc", temperature: float = 1.0) -> None:
        mode = str(mode).strip().lower()
        if mode not in BEHAVIOUR_REF_MODES:
            raise ValueError(
                f"unknown behaviour reference mode {mode!r}; expected one of "
                f"{BEHAVIOUR_REF_MODES}"
            )
        self.learner = learner
        self.mode = mode
        self.temperature = max(float(temperature), 1e-6)

    # ------------------------------------------------------------- references

    def _bc_logits(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        learner = self.learner
        if getattr(learner, "behaviour_network", None) is None:
            raise RuntimeError(
                "behaviour reference 'bc' requested but no behaviour network exists"
            )
        obs = learner._augment_obs(batch["obs"], batch["actions"])
        resets = learner._resets_from_batch(batch)
        logits = learner._unroll(learner.behaviour_network, obs, resets)
        return logits.masked_fill(~batch["avail_actions"], -1e5)

    def _offline_logits(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        learner = self.learner
        if getattr(learner, "offline_q_network", None) is None:
            raise RuntimeError(
                "behaviour reference 'offline_policy' requested but no frozen "
                "offline network is loaded (enable transfer.load_offline_nets)"
            )
        out = learner._offline_unroll(batch)
        return out.masked_fill(~batch["avail_actions"], -1e5)

    def _online_logits(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        learner = self.learner
        with torch.no_grad():
            out = learner._forward_qs(batch, target=False)
        return out.masked_fill(~batch["avail_actions"], -1e5)

    def _logits(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.mode == "bc":
            return self._bc_logits(batch)
        if self.mode == "offline_policy":
            return self._offline_logits(batch)
        return self._online_logits(batch)

    # -------------------------------------------------------------- deviation

    @torch.no_grad()
    def step_deviation(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Per-step deviation d(s_t, a_t), shape [B, T-1]."""
        logits = self._logits(batch)[:, :-1]
        logits = logits / self.temperature
        avail = batch["avail_actions"][:, :-1].bool()
        logits = logits.masked_fill(~avail, -1e9)
        logp = torch.log_softmax(logits, dim=-1)
        actions = batch["actions"][:, :-1].long()
        chosen = torch.gather(logp, 3, actions).squeeze(-1)
        # Joint action log-likelihood, averaged over the agents.
        return (-chosen).mean(dim=-1)

    @torch.no_grad()
    def row_deviation(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Episode-level deviation: the mean of d over the valid steps.

        The paper exchanges individual state-action samples.  Here a PyMARL
        episode is the atomic unit of the recurrent agent's hidden state, so
        the exchange operates on whole episodes and the deviation of an episode
        is the mean of its per-step deviations.  The same statistic is used for
        the buffer-level statistics, which keeps the thresholds and the rule
        consistent with each other.
        """
        step = self.step_deviation(batch)
        mask = batch["filled"][:, :-1].float()
        if mask.shape[-1] != 1:
            mask = mask[..., :1]
        mask = mask.squeeze(-1)
        mask = mask[:, : step.shape[1]]
        total = (step * mask).sum(dim=1)
        count = mask.sum(dim=1).clamp(min=1.0)
        return total / count

    @torch.no_grad()
    def reference_stats(
        self, batch: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """Mean / std of the per-step deviation over the valid steps."""
        step = self.step_deviation(batch)
        mask = batch["filled"][:, :-1].float()
        if mask.shape[-1] != 1:
            mask = mask[..., :1]
        mask = mask.squeeze(-1)[:, : step.shape[1]]
        values = step[mask > 0.5]
        if values.numel() == 0:
            return {"mean": 0.0, "std": 1.0, "n": 0.0}
        return {
            "mean": float(values.mean().item()),
            "std": float(values.std().item()) if values.numel() > 1 else 1.0,
            "n": float(values.numel()),
        }
