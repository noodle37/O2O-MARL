# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Plumbing for learners that learn online and transfer offline *preferences*.

The base class provides the two networks (a trainable online QMIX and a frozen
offline teacher), the ordinary QMIX TD loss, and the training step that adds
the algorithm-specific transfer losses to it.

Subclasses implement ``_knowledge_transfer(offline_batch)`` and return
``(loss, stats)``.  Everything that defines an algorithm -- how the reuse
weights are computed and what the transfer loss is -- lives in the
subclass' own package, so no algorithm overrides or shadows another one.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

import torch

from ovmse.targets import build_td_lambda_targets, td_step_mask_from_batch
from qmix.core import QMIXBase
from qmix.networks import MarlcRNN, QMixer


class DualLevelTransferLearner(QMIXBase):
    """Online QMIX + a frozen offline teacher, with a pluggable transfer loss."""

    checkpoint_stem = "dual_level"
    # No conservative objective of its own; the offline phase reads this
    # attribute when it calls train_on_batch.
    cql_weight = 0.0
    online_cql_weight = 0.0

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
        transfer_batch_size: int = 16,
        device: str = "cuda",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.learning_rate = float(learning_rate)
        self.gamma = float(gamma)
        self.td_lambda = float(td_lambda)
        self.grad_norm_clip = float(grad_norm_clip)
        self.target_update_interval = int(target_update_interval)
        self.batch_size_run = int(batch_size_run)
        self.add_agent_id_to_obs = bool(add_agent_id_to_obs)
        self.lambda_ind = float(lambda_ind)
        self.lambda_team = float(lambda_team)
        self.conf_temp = float(conf_temp)
        self.behav_temp = float(behav_temp)
        self.rank_temp = float(rank_temp)
        # How many offline episodes each step uses for the transfer loss.
        self.transfer_batch_size = int(transfer_batch_size)

        self.obs_dim = obs_dim
        self.hidden_dim = recurrent_layer_dim
        obs_in = obs_dim + n_actions
        if add_agent_id_to_obs:
            obs_in += n_agents

        self.q_network = MarlcRNN(obs_in, recurrent_layer_dim, n_actions).to(self.device)
        self.target_q_network = copy.deepcopy(self.q_network).to(self.device)
        self.mixer = QMixer(n_agents, state_dim, mixer_embed_dim, mixer_hyper_dim).to(
            self.device
        )
        self.target_mixer = copy.deepcopy(self.mixer).to(self.device)

        # The frozen teacher: never written to, never receives a gradient.
        self.offline_q_network: Optional[MarlcRNN] = None
        self.offline_mixer: Optional[QMixer] = None

        params = list(self.q_network.parameters()) + list(self.mixer.parameters())
        self.optimizer = torch.optim.Adam(params, lr=self.learning_rate)

        self.episode_counter = 0
        self.last_target_update_episode = 0
        self.t_env = 0
        self.training_step_ctr = 0
        self.eval_rnn: Dict[str, torch.Tensor] = {}
        self.eval_last_actions: Dict[str, Optional[int]] = {}
        self.eval_offline_rnn = None
        self.eval_offline_last_actions = None

    # ------------------------------------------------------------------
    # Frozen teacher
    # ------------------------------------------------------------------
    def load_offline_teacher(self, path: str) -> None:
        """Load the frozen offline QMIX that plays the teacher role."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.offline_q_network = copy.deepcopy(self.q_network)
        self.offline_mixer = copy.deepcopy(self.mixer)
        self.offline_q_network.load_state_dict(ckpt["q_network"])
        self.offline_mixer.load_state_dict(ckpt["mixer"])
        self.offline_q_network.eval()
        self.offline_mixer.eval()
        for p in self.offline_q_network.parameters():
            p.requires_grad = False
        for p in self.offline_mixer.parameters():
            p.requires_grad = False

    def load_offline_for_ovm(self, path: str) -> None:
        """Framework hook for "load the frozen offline reference networks".

        These learners do not use the offline value memory; the same hook
        loads the frozen teacher instead.
        """
        self.load_offline_teacher(path)

    def _teacher_unroll(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Frozen teacher per-agent utilities over a batch. [B, T, N, A]"""
        with torch.no_grad():
            return self._unroll(
                self.offline_q_network,
                self._augment_obs(batch["obs"], batch["actions"]),
                self._resets_from_batch(batch),
            )

    def _require_teacher(self) -> None:
        if self.offline_q_network is None or self.offline_mixer is None:
            raise RuntimeError(
                f"{type(self).__name__} needs the frozen offline teacher; "
                "enable transfer.load_offline_nets"
            )

    # ------------------------------------------------------------------
    # Ordinary QMIX TD loss
    # ------------------------------------------------------------------
    def td_loss(
        self, batch: Dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Ordinary QMIX TD loss on an online batch."""
        actions = batch["actions"]
        avail = batch["avail_actions"]
        states = batch["state"]
        rewards = batch["reward"]
        terminated = batch["terminated"]
        filled = batch["filled"]

        term = terminated[:, :-1].float()
        if term.dim() == 3 and term.shape[2] > 1:
            term = term.max(dim=2, keepdim=True)[0]
        mask = filled[:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1.0 - term[:, :-1])
        td_step_mask = td_step_mask_from_batch(batch, mask, term)

        with torch.no_grad():
            target_mac_out = self._forward_qs(batch, target=True)
        mac_out = self._forward_qs(batch, target=False)

        chosen_q = torch.gather(mac_out, 3, actions.long())
        mac_sel = torch.where(avail, mac_out, torch.tensor(-9999999.0, device=self.device))
        max_actions = torch.argmax(mac_sel, dim=3, keepdim=True)
        target_max_q = torch.gather(target_mac_out, 3, max_actions)

        chosen_tot, target_max_tot, mixed_rew = self._mixing(
            chosen_q, target_max_q, states, rewards
        )
        td_targets = build_td_lambda_targets(
            mixed_rew[:, :-1],
            terminated[:, :-1].max(dim=2, keepdim=True)[0],
            mask,
            target_max_tot,
            self.gamma,
            self.td_lambda,
            td_mask=td_step_mask,
        ).detach()
        td_err = 0.5 * (chosen_tot[:, :-1] - td_targets) ** 2
        loss = (td_err * td_step_mask).sum() / td_step_mask.sum().clamp(min=1.0)
        return loss, mask, chosen_tot

    # ------------------------------------------------------------------
    # Algorithm hook
    # ------------------------------------------------------------------
    def _knowledge_transfer(
        self, offline_batch: Dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        """Return the algorithm's transfer loss and its statistics."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement _knowledge_transfer"
        )

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------
    def train_on_batch(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        offline_batch: Optional[Dict[str, torch.Tensor]] = None,
        cql_weight: Optional[float] = None,
        use_ovm: Optional[bool] = None,
        t_env: Optional[int] = None,
        episode_delta: int = 1,
        td_row_mask: Optional[torch.Tensor] = None,
        conservative_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """One gradient step: online TD plus the algorithm's transfer loss.

        `batch` carries the online experience the TD loss learns from.
        `offline_batch` carries the offline trajectories the transfer loss
        compares on; the offline phase passes nothing, so the teacher is
        trained as a plain QMIX.
        """
        del cql_weight, use_ovm, td_row_mask, conservative_mask
        t_env = self.t_env if t_env is None else t_env

        td_loss, _, chosen_tot = self.td_loss(batch)
        loss = td_loss
        xfer_stats: Dict[str, float] = {}
        if offline_batch is not None:
            xfer_loss, xfer_stats = self._knowledge_transfer(offline_batch)
            loss = loss + xfer_loss

        self.training_step_ctr += 1
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.tensor(0.0, device=self.device)
        if self.grad_norm_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                list(self.q_network.parameters()) + list(self.mixer.parameters()),
                self.grad_norm_clip,
            )
        self.optimizer.step()

        self.episode_counter += int(episode_delta)
        if (
            self.episode_counter - self.last_target_update_episode
        ) / self.target_update_interval >= 1.0:
            self.target_q_network.load_state_dict(self.q_network.state_dict())
            self.target_mixer.load_state_dict(self.mixer.state_dict())
            self.last_target_update_episode = self.episode_counter

        return {
            "loss": float(loss.detach().item()),
            "td_loss": float(td_loss.detach().item()),
            "grad_norm": float(grad_norm.detach().item()),
            "mean_chosen_q_values": float(chosen_tot.detach().mean().item()),
            "lambda_memory": 0.0,
            **xfer_stats,
        }

    def state_dicts(self) -> Dict[str, Any]:
        return {
            "q_network": self.q_network.state_dict(),
            "mixer": self.mixer.state_dict(),
            "target_q_network": self.target_q_network.state_dict(),
            "target_mixer": self.target_mixer.state_dict(),
        }
