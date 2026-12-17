"""Multi-head posterior-value online fine-tuning with KL-supported joint exploration.

Architecture
  * Shared recurrent encoder (fc1 + GRUCell) with K independently parameterised
    action-value heads per agent, starting from the offline checkpoint head plus
    independent small noise and a fixed non-trainable per-head prior buffer.
  * K QMIX mixing heads, one per value head.
  * Frozen offline teacher (single-head QMIX copied from the offline checkpoint)
    and target networks copied from the online networks every
    target_update_interval episodes.

Training objective
  L = mean_k TD(lambda)_k + eta(t) * KL_offline(pi_ref || pi_cur)
  where pi_cur uses the mean over the K heads and pi_ref is the frozen offline
  Boltzmann policy (alpha = 1.0).

Exploration
  With probability 1-eps execute the greedy joint action under the mean Q heads;
  with probability eps:
    1. build per-agent proposal q_i = (1-gamma) * pi_cur_i + gamma / |A_leg|;
    2. draw M iid joint candidates from prod_i q_i;
    3. draw k ~ Uniform{1..K}, execute argmax over candidates of Q_tot^(k).
  Evaluation (eps=0) executes the greedy action of the mean heads per agent.
"""

from __future__ import annotations

import copy
import os
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ovmse.targets import build_td_lambda_targets
from qmix.core import QMIXBase
from qmix.joint_explore import JointExploreStats
from qmix.networks import MarlcRNN, QMixer
from qmix.tensor_utils import (
    expand_batch_and_agent_dim_of_time_major_sequence,
    merge_batch_and_agent_dim_of_time_major_sequence,
    switch_two_leading_dims,
)
from sage.envelope import SAGEEnvelope
from sage.runner import _envelope, _log_params, _seed
from data.vault_dataset import print_dataset_stats
from training.evaluation import evaluate
from training.factory import load_vault_dataset, make_env, make_logger
from training.rollout import collect_parallel, merge_offline_online, stack_episodes
from utils.checkpoint import save_qmix_checkpoint
from utils.paths import resolve_path


class PosteriorMarlcRNN(nn.Module):
    """Shared recurrent encoder with K independently parameterised Q heads."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        n_actions: int,
        num_heads: int = 5,
        head_prior_scale: float = 0.05,
        prior_seed: int = 0,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.n_actions = int(n_actions)
        self.num_heads = int(num_heads)
        if self.num_heads < 1:
            raise ValueError("num_heads must be >= 1")
        self.fc1 = nn.Linear(input_dim, self.hidden_dim)
        self.rnn = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        self.heads = nn.ModuleList(
            [nn.Linear(self.hidden_dim, self.n_actions) for _ in range(self.num_heads)]
        )
        generator = torch.Generator().manual_seed(int(prior_seed))
        prior = torch.randn(self.num_heads, self.n_actions, generator=generator)
        prior = prior * float(head_prior_scale)
        self.register_buffer("head_prior", prior)

    def initial_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.hidden_dim, device=device, dtype=dtype)

    def _encode(
        self, x: torch.Tensor, hidden_state: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, bool]:
        squeeze_time = x.dim() == 3
        if squeeze_time:
            x = x.squeeze(0)
        if hidden_state is None:
            hidden_state = self.initial_state(x.shape[0], x.device, dtype=x.dtype)
        hidden = hidden_state.reshape(x.shape[0], self.hidden_dim).to(x.dtype)
        hidden = self.rnn(F.relu(self.fc1(x)), hidden)
        return hidden, squeeze_time

    def forward_with_heads(
        self, x: torch.Tensor, hidden_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (mean_q [B,A], q_heads [B,A,K], new_hidden [1,B,H])."""
        hidden, squeeze_time = self._encode(x, hidden_state)
        # [B, K, A] -> [B, A, K]
        per_head = torch.stack(
            [head(hidden) for head in self.heads], dim=1
        ).transpose(1, 2)
        per_head = per_head + self.head_prior.transpose(0, 1).unsqueeze(0)
        mean_q = per_head.mean(dim=-1)
        new_hidden = hidden.unsqueeze(0)
        if squeeze_time:
            mean_q = mean_q.unsqueeze(0)
            per_head = per_head.unsqueeze(0)
        return mean_q, per_head, new_hidden

    def forward(
        self, x: torch.Tensor, hidden_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mean_q, _, new_hidden = self.forward_with_heads(x, hidden_state)
        return mean_q, new_hidden

    def load_offline_weights(
        self, state_dict: Dict[str, torch.Tensor], noise_std: float = 0.0, seed: int = 0
    ) -> None:
        fc1_sd = {k[len("fc1."):]: v for k, v in state_dict.items() if k.startswith("fc1.")}
        rnn_sd = {k[len("rnn."):]: v for k, v in state_dict.items() if k.startswith("rnn.")}
        device = self.fc1.weight.device
        self.fc1.load_state_dict(
            {k: v.to(device) for k, v in fc1_sd.items()}
        )
        self.rnn.load_state_dict(
            {k: v.to(device) for k, v in rnn_sd.items()}
        )
        weight = state_dict["fc2.weight"].detach().to(device)
        bias = state_dict["fc2.bias"].detach().to(device)
        for index, head in enumerate(self.heads):
            with torch.no_grad():
                head.weight.copy_(weight)
                head.bias.copy_(bias)
                if noise_std > 0.0:
                    generator = torch.Generator().manual_seed(
                        int(seed) * 100003 + index * 7919 + 17
                    )
                    dw = torch.randn(head.weight.shape, generator=generator) * float(noise_std)
                    db = torch.randn(head.bias.shape, generator=generator) * float(noise_std)
                    head.weight.add_(dw.to(head.weight.device))
                    head.bias.add_(db.to(head.bias.device))


class PosteriorLearner(QMIXBase):
    """K-head posterior value learner with KL distillation and joint Thompson search."""

    def __init__(
        self,
        *,
        n_agents: int,
        n_actions: int,
        obs_dim: int,
        state_dim: int,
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
        num_heads: int = 5,
        alpha: float = 1.0,
        proposal_gamma: float = 0.1,
        candidate_count: int = 32,
        head_prior_scale: float = 0.05,
        head_init_noise: float = 0.01,
        seed: int = 1,
        device: str = "cuda",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.gamma = float(gamma)
        self.td_lambda = float(td_lambda)
        self.grad_norm_clip = float(grad_norm_clip)
        self.target_update_interval = int(target_update_interval)
        self.batch_size_run = int(batch_size_run)
        self.add_agent_id_to_obs = bool(add_agent_id_to_obs)
        self.hidden_dim = int(recurrent_layer_dim)
        self.mixer_embed_dim = int(mixer_embed_dim)
        self.mixer_hyper_dim = int(mixer_hyper_dim)
        self.num_heads = int(num_heads)
        self.alpha = float(alpha)
        self.proposal_gamma = float(proposal_gamma)
        if not 0.0 < self.proposal_gamma < 1.0:
            raise ValueError("proposal_gamma must be in (0, 1)")
        self.candidate_count = int(candidate_count)
        if self.candidate_count < 1:
            raise ValueError("candidate_count must be >= 1")
        self.head_prior_scale = float(head_prior_scale)
        self.head_init_noise = float(head_init_noise)
        self.seed = int(seed)
        self.explore_mode = "posterior"
        self.sequential_explore = False

        obs_in = self.obs_dim + self.n_actions
        if self.add_agent_id_to_obs:
            obs_in += self.n_agents
        self.obs_input_dim = obs_in
        self.q_network = PosteriorMarlcRNN(
            obs_in,
            self.hidden_dim,
            self.n_actions,
            num_heads=self.num_heads,
            head_prior_scale=self.head_prior_scale,
            prior_seed=self.seed + 20261217,
        ).to(self.device)
        self.target_q_network = copy.deepcopy(self.q_network).to(self.device)
        self.mixers = nn.ModuleList(
            [
                QMixer(
                    self.n_agents,
                    self.state_dim,
                    self.mixer_embed_dim,
                    self.mixer_hyper_dim,
                ).to(self.device)
                for _ in range(self.num_heads)
            ]
        )
        self.target_mixers = copy.deepcopy(self.mixers).to(self.device)
        # Compatibility aliases used by checkpoint helpers and shared utilities.
        self.mixer = self.mixers
        self.target_mixer = self.target_mixers
        self.optimizer = torch.optim.Adam(
            self.parameters(), lr=float(learning_rate)
        )
        self.offline_q_network: Optional[MarlcRNN] = None
        self.offline_mixer: Optional[QMixer] = None
        self.episode_counter = 0
        self.last_target_update_episode = 0
        self.training_step_ctr = 0
        self.t_env = 0
        self.posterior_stats = JointExploreStats("posterior")

    def parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = list(self.q_network.parameters())
        for mixer in self.mixers:
            params.extend(mixer.parameters())
        return params

    def load_offline_checkpoint(self, payload: Dict[str, Any]) -> None:
        if "q_network" not in payload or "mixer" not in payload:
            raise KeyError("offline checkpoint must contain q_network and mixer")
        q_sd = payload["q_network"]
        m_sd = payload["mixer"]
        self.q_network.load_offline_weights(
            q_sd, noise_std=self.head_init_noise, seed=self.seed
        )
        self.target_q_network.load_state_dict(self.q_network.state_dict())
        for mixer in self.mixers:
            mixer.load_state_dict(m_sd)
        for target_mixer, mixer in zip(self.target_mixers, self.mixers):
            target_mixer.load_state_dict(mixer.state_dict())
        self.offline_q_network = MarlcRNN(
            self.obs_input_dim, self.hidden_dim, self.n_actions
        ).to(self.device)
        self.offline_q_network.load_state_dict(q_sd)
        self.offline_mixer = QMixer(
            self.n_agents,
            self.state_dim,
            self.mixer_embed_dim,
            self.mixer_hyper_dim,
        ).to(self.device)
        self.offline_mixer.load_state_dict(m_sd)
        for network in (self.offline_q_network, self.offline_mixer):
            network.eval()
            for parameter in network.parameters():
                parameter.requires_grad_(False)

    def freeze_reference(self) -> None:
        # The frozen teacher is loaded directly from the offline checkpoint.
        if self.offline_q_network is None or self.offline_mixer is None:
            raise RuntimeError("offline teacher has not been loaded")

    def describe(self) -> Dict[str, float]:
        return dict(self.posterior_stats.report())

    def state_dicts(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if self.offline_q_network is not None:
            out["offline_q_network"] = self.offline_q_network.state_dict()
        if self.offline_mixer is not None:
            out["offline_mixer"] = self.offline_mixer.state_dict()
        return out

    def load_offline_state(self, payload: Dict[str, Any]) -> None:
        if "offline_q_network" in payload and self.offline_q_network is not None:
            self.offline_q_network.load_state_dict(payload["offline_q_network"])
        if "offline_mixer" in payload and self.offline_mixer is not None:
            self.offline_mixer.load_state_dict(payload["offline_mixer"])

    def _forward_all_heads(
        self, batch: Dict[str, torch.Tensor], target: bool = False
    ) -> torch.Tensor:
        net = self.target_q_network if target else self.q_network
        obs = self._augment_obs(batch["obs"], batch["actions"])
        b, t, n, _ = obs.shape
        resets = self._resets_from_batch(batch).expand(b, t, n)
        obs_tm = merge_batch_and_agent_dim_of_time_major_sequence(
            switch_two_leading_dims(obs)
        )
        resets_tm = merge_batch_and_agent_dim_of_time_major_sequence(
            switch_two_leading_dims(resets)
        )
        time_steps, merged = obs_tm.shape[:2]
        hidden = net.initial_state(merged, self.device)
        outputs: List[torch.Tensor] = []
        for step in range(time_steps):
            reset_mask = resets_tm[step].unsqueeze(0).unsqueeze(-1)
            hidden = torch.where(
                reset_mask, net.initial_state(merged, self.device), hidden
            )
            _, heads, hidden = net.forward_with_heads(obs_tm[step], hidden)
            outputs.append(heads)
        stacked = torch.stack(outputs, dim=0)  # [T, B*N, A, K]
        expanded = expand_batch_and_agent_dim_of_time_major_sequence(
            stacked, b, n
        )  # [T, B, N, A, K]
        return switch_two_leading_dims(expanded)  # [B, T, N, A, K]

    def _reference_values(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.offline_q_network is None:
            raise RuntimeError("offline teacher network is not loaded")
        obs = self._augment_obs(batch["obs"], batch["actions"])
        with torch.no_grad():
            return self._unroll(
                self.offline_q_network, obs, self._resets_from_batch(batch)
            )

    def _distill_loss(
        self,
        batch: Dict[str, torch.Tensor],
        mask: torch.Tensor,
        q_cur_mean: torch.Tensor,
        offline_bs: int,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        zero = q_cur_mean.sum() * 0.0
        if offline_bs <= 0 or self.offline_q_network is None:
            return zero, {}
        q_ref = self._reference_values(batch)
        avail = batch["avail_actions"]
        current_log = F.log_softmax(
            q_cur_mean.masked_fill(~avail, -1e9).float() / self.alpha, dim=-1
        )
        reference_log = F.log_softmax(
            q_ref.masked_fill(~avail, -1e9).float() / self.alpha, dim=-1
        ).detach()
        reference_prob = reference_log.exp().detach()
        kl_per_agent = (
            reference_prob * (reference_log - current_log).masked_fill(~avail, 0.0)
        ).sum(dim=-1)
        kl = kl_per_agent.sum(dim=-1)  # [B, T]
        offline_rows = torch.zeros(
            batch["obs"].shape[0], device=self.device
        )
        offline_rows[:offline_bs] = 1.0
        base_mask = mask[..., 0] * offline_rows.unsqueeze(1)
        loss = (kl[:, :-1] * base_mask).sum() / base_mask.sum().clamp(min=1.0)
        stats = {
            "posterior/distill_kl": float(loss.detach().item()),
            "posterior/distill_rows": float(base_mask.sum().detach().item()),
        }
        return loss, stats

    def train_on_batch(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        t_env: Optional[int] = None,
        episode_delta: int = 1,
        offline_bs: int = 0,
        eta: Optional[float] = None,
        protection_weight: Optional[float] = None,
        **_: Any,
    ) -> Dict[str, float]:
        del t_env
        actions = batch["actions"].long()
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

        with torch.no_grad():
            target_heads = self._forward_all_heads(batch, target=True)
        current_heads = self._forward_all_heads(batch, target=False)
        q_cur_mean = current_heads.mean(dim=-1)  # [B, T, N, A]

        td_losses: List[torch.Tensor] = []
        chosen_tots: List[torch.Tensor] = []
        head_td_stats: Dict[str, float] = {}
        for head_index in range(self.num_heads):
            q_head = current_heads[..., head_index]
            chosen_q = torch.gather(q_head, 3, actions).squeeze(-1)
            chosen_tot = self.mixers[head_index](chosen_q, states)
            masked_q = torch.where(
                avail, q_head, torch.tensor(-9999999.0, device=self.device)
            )
            max_actions = torch.argmax(masked_q, dim=3, keepdim=True)
            target_max_q = torch.gather(
                target_heads[..., head_index], 3, max_actions
            ).squeeze(-1)
            with torch.no_grad():
                target_max_tot = self.target_mixers[head_index](
                    target_max_q, states
                )
                td_targets = build_td_lambda_targets(
                    rewards[:, :-1],
                    terminated[:, :-1].max(dim=2, keepdim=True)[0],
                    mask,
                    target_max_tot,
                    self.gamma,
                    self.td_lambda,
                ).detach()
            td_error = 0.5 * (chosen_tot[:, :-1] - td_targets) ** 2
            head_loss = (td_error * mask).sum() / mask.sum().clamp(min=1.0)
            td_losses.append(head_loss)
            chosen_tots.append(chosen_tot[:, :-1])
            head_td_stats[
                f"posterior/td_loss_head{head_index}"
            ] = float(head_loss.detach().item())

        td_loss = torch.stack(td_losses).mean()
        distill_loss, distill_stats = self._distill_loss(
            batch, mask, q_cur_mean, offline_bs
        )
        eta_value = (
            self.posterior_eta
            if eta is None and protection_weight is None
            else float(eta if eta is not None else protection_weight)
        )
        loss = td_loss + eta_value * distill_loss

        self.training_step_ctr += 1
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.tensor(0.0, device=self.device)
        if self.grad_norm_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.parameters(), self.grad_norm_clip
            )
        self.optimizer.step()
        self.episode_counter += int(episode_delta)
        if (
            self.episode_counter - self.last_target_update_episode
        ) / self.target_update_interval >= 1.0:
            self.target_q_network.load_state_dict(self.q_network.state_dict())
            for target_mixer, mixer in zip(self.target_mixers, self.mixers):
                target_mixer.load_state_dict(mixer.state_dict())
            self.last_target_update_episode = self.episode_counter

        stacked_chosen = torch.stack(chosen_tots, dim=0).detach()
        return {
            "loss": float(loss.detach().item()),
            "sage/td_loss": float(td_loss.detach().item()),
            "posterior/distill_kl": float(distill_loss.detach().item()),
            "posterior/eta": float(eta_value),
            "cql_loss": 0.0,
            "sage/offline_fraction": float(
                offline_bs / max(batch["obs"].shape[0], 1)
            ),
            "grad_norm": float(grad_norm.detach().item()),
            "mean_chosen_q_values": float(stacked_chosen.mean().item()),
            "posterior/chosen_q_head_std": float(
                stacked_chosen.std(dim=0, unbiased=False).mean().item()
            ),
            **head_td_stats,
            **distill_stats,
        }

    @torch.no_grad()
    def mix_agent_qs(
        self,
        agent_qs: List[float],
        state: np.ndarray,
        *,
        offline: bool = False,
        execution_embedding: Optional[np.ndarray] = None,
    ) -> float:
        if offline:
            return super().mix_agent_qs(agent_qs, state, offline=True)
        qs = torch.tensor(agent_qs, dtype=torch.float32, device=self.device).view(
            1, 1, -1
        )
        st = torch.as_tensor(
            np.asarray(state, dtype=np.float32), device=self.device
        ).view(1, 1, -1)
        values = [
            float(mixer(qs, st).reshape(-1)[0].item()) for mixer in self.mixers
        ]
        return float(sum(values) / len(values))

    @torch.no_grad()
    def select_actions_eval(
        self,
        observations: Dict[str, np.ndarray],
        legals: Dict[str, np.ndarray],
        eps: float,
        state: Optional[Dict[str, Any]] = None,
        trace: Optional[Dict[str, Any]] = None,
        env_state=None,
    ) -> Dict[str, int]:
        if state is None:
            rnn_state = self.eval_rnn
            last_actions = self.eval_last_actions
        else:
            rnn_state = state["rnn"]
            last_actions = state["last"]
        agents = sorted(observations.keys())
        n_agents = len(agents)
        mean_qs: List[torch.Tensor] = []
        head_qs: List[torch.Tensor] = []
        legal_tensors: List[torch.Tensor] = []
        greedy_actions: List[int] = []
        for index, agent in enumerate(agents):
            obs = torch.from_numpy(observations[agent]).float().to(self.device)
            last_idx = last_actions.get(agent)
            if last_idx is None:
                last_oh = torch.zeros(self.n_actions, device=self.device)
            else:
                last_oh = F.one_hot(
                    torch.tensor(int(last_idx), device=self.device),
                    self.n_actions,
                ).float()
            pieces = [obs, last_oh]
            if self.add_agent_id_to_obs:
                pieces.append(
                    F.one_hot(
                        torch.tensor(index, device=self.device), self.n_agents
                    ).float()
                )
            obs_in = torch.cat(pieces, dim=-1).unsqueeze(0)
            q_mean, q_heads, rnn_state[agent] = self.q_network.forward_with_heads(
                obs_in, rnn_state.get(agent)
            )
            legal = torch.from_numpy(legals[agent]).bool().to(self.device)
            q_mean = q_mean[0].masked_fill(~legal, -1e9)
            q_heads = q_heads[0].masked_fill(~legal.unsqueeze(-1), -1e9)
            mean_qs.append(q_mean)
            head_qs.append(q_heads)
            legal_tensors.append(legal)
            greedy_actions.append(int(torch.argmax(q_mean).item()))

        triggered = bool(eps > 0.0 and np.random.rand() < float(eps))
        n_changed = 0
        selected_head = -1
        fallback = False
        if triggered and env_state is not None:
            candidate_columns: List[torch.Tensor] = []
            for index in range(n_agents):
                legal = legal_tensors[index]
                n_legal = int(legal.sum().item())
                probs = F.softmax(mean_qs[index] / self.alpha, dim=-1)
                probs = probs * legal.float()
                probs = probs / probs.sum().clamp_min(1e-12)
                uniform = legal.float() / max(n_legal, 1)
                proposal = (1.0 - self.proposal_gamma) * probs + self.proposal_gamma * uniform
                proposal = proposal / proposal.sum().clamp_min(1e-12)
                samples = torch.multinomial(
                    proposal, self.candidate_count, replacement=True
                )
                candidate_columns.append(samples)
            candidates = torch.stack(candidate_columns, dim=1)  # [M, N]
            selected_head = int(np.random.randint(self.num_heads))
            agent_q = torch.stack(
                [
                    head_qs[i][:, selected_head][candidates[:, i]]
                    for i in range(n_agents)
                ],
                dim=1,
            )
            state_tensor = torch.as_tensor(
                np.asarray(env_state, dtype=np.float32), device=self.device
            ).view(1, 1, -1)
            candidate_states = state_tensor.expand(1, self.candidate_count, -1)
            q_tot = (
                self.mixers[selected_head](agent_q.unsqueeze(0), candidate_states)
                .reshape(-1)
            )
            best = int(torch.argmax(q_tot).item())
            chosen = candidates[best]
            actions = {
                agent: int(chosen[i].item()) for i, agent in enumerate(agents)
            }
            n_changed = sum(
                int(choices != greedy_actions[i])
                for i, choices in enumerate(actions.values())
            )
        elif triggered:
            fallback = True
            actions = {
                agent: greedy_actions[i] for i, agent in enumerate(agents)
            }
        else:
            actions = {
                agent: greedy_actions[i] for i, agent in enumerate(agents)
            }

        score_offline = (
            trace is not None
            and state is None
            and getattr(self, "offline_q_network", None) is not None
            and getattr(self, "eval_offline_rnn", None) is not None
        )
        chosen_q: List[float] = []
        offline_chosen_q: List[float] = []
        n_disagree = 0
        for index, agent in enumerate(agents):
            action = int(actions[agent])
            last_actions[agent] = action
            if trace is not None:
                chosen_q.append(float(mean_qs[index][action].item()))
                if score_offline:
                    off_q, off_a = self._offline_q_and_greedy(
                        agent,
                        index,
                        observations[agent],
                        legal_tensors[index],
                        action,
                    )
                    offline_chosen_q.append(off_q)
                    n_disagree += int(off_a != action)

        if trace is not None:
            trace["chosen_q"] = chosen_q
            trace["n_disagree"] = n_disagree
            trace["n_agents"] = n_agents
            if score_offline:
                trace["offline_chosen_q"] = offline_chosen_q
        if state is not None:
            state["explored"] = [bool(triggered and n_changed > 0)] * n_agents
        if eps > 0.0:
            self.posterior_stats.record(
                steps=1.0,
                triggered=1.0 if triggered else 0.0,
                fallback=1.0 if fallback else 0.0,
                deviated=1.0 if (triggered and n_changed > 0) else 0.0,
                n_changed=float(n_changed),
                candidates=float(self.candidate_count) if triggered else 0.0,
                selected_head=float(selected_head) if selected_head >= 0 else -1.0,
                entropy=0.0,
            )
        return actions


def build_posterior_learner(cfg: Dict[str, Any], dataset) -> PosteriorLearner:
    system = cfg["system"]
    block = cfg.get("sage") or {}
    stats = dataset.stats
    return PosteriorLearner(
        n_agents=stats.n_agents,
        n_actions=stats.n_actions,
        obs_dim=stats.obs_dim,
        state_dim=stats.state_dim,
        recurrent_layer_dim=int(system.get("recurrent_layer_dim", 64)),
        mixer_embed_dim=int(system.get("mixer_embed_dim", 32)),
        mixer_hyper_dim=int(system.get("mixer_hyper_dim", 64)),
        learning_rate=float(system.get("learning_rate", 1e-3)),
        gamma=float(system.get("discount", 0.99)),
        td_lambda=float(system.get("td_lambda", 0.6)),
        grad_norm_clip=float(system.get("grad_norm_clip", 10.0)),
        target_update_interval=int(system.get("target_update_interval", 200)),
        batch_size_run=int(cfg.get("batch_size_run", 1)),
        add_agent_id_to_obs=bool(system.get("add_agent_id_to_obs", True)),
        num_heads=int(block.get("num_heads", 5)),
        alpha=float(block.get("alpha", 1.0)),
        proposal_gamma=float(block.get("proposal_gamma", 0.1)),
        candidate_count=int(block.get("candidate_count", 32)),
        head_prior_scale=float(block.get("head_prior_scale", 0.05)),
        head_init_noise=float(block.get("head_init_noise", 0.01)),
        seed=int(cfg["seed"]),
        device=str(system.get("device", "cuda")),
    )


def run_posterior_online(cfg: Dict[str, Any]) -> None:
    _seed(int(cfg["seed"]))
    dataset = load_vault_dataset(cfg)
    print_dataset_stats(dataset, label="sage_posterior_offline_vault")
    logger = make_logger(cfg)
    _log_params(cfg, logger, dataset, None, phase="sage_posterior_params_online")
    learner = build_posterior_learner(cfg, dataset)
    checkpoint = str(resolve_path(cfg.get("checkpoint_path")))
    payload = torch.load(checkpoint, map_location=learner.device, weights_only=False)
    learner.load_offline_checkpoint(payload)
    print(
        f"[sage-posterior] online checkpoint={checkpoint} "
        f"heads={learner.num_heads} gamma={learner.proposal_gamma} "
        f"candidates={learner.candidate_count} alpha={learner.alpha} "
        f"prior_scale={learner.head_prior_scale} "
        f"head_init_noise={learner.head_init_noise}",
        flush=True,
    )
    logger.write(
        {
            "phase": "sage_posterior_config",
            "t_env": 0,
            "sage/explore_mode": "posterior",
            "posterior/num_heads": float(learner.num_heads),
            "posterior/proposal_gamma": float(learner.proposal_gamma),
            "posterior/candidate_count": float(learner.candidate_count),
            "posterior/alpha": float(learner.alpha),
            "posterior/head_prior_scale": float(learner.head_prior_scale),
            "posterior/head_init_noise": float(learner.head_init_noise),
            "posterior/offline_checkpoint": checkpoint,
        },
        force=True,
    )

    block = cfg.get("sage") or {}
    batch_size = int(cfg.get("batch_size", 128))
    batch_size_run = int(cfg.get("batch_size_run", 1))
    envs = [make_env(cfg, seed=int(cfg["seed"]) + i) for i in range(batch_size_run)]
    eval_env_seed = int(cfg.get("eval_env_seed", 0) or 0)
    eval_env = make_env(cfg, seed=eval_env_seed) if eval_env_seed > 0 else envs[0]
    rng = np.random.default_rng(int(cfg["seed"]) + 1)
    online_buffer = deque(maxlen=int(cfg.get("buffer_size", 5000)))
    t_max = int(cfg["t_max"])
    test_interval = int(cfg.get("test_interval", 20_000))
    num_eval = int(cfg.get("num_eval_episodes", 32))
    eps_start = float(cfg["system"].get("eps_start", 1.0))
    eps_min = float(cfg["system"].get("eps_min", 0.05))
    eps_decay = float(cfg["system"].get("eps_decay_steps", 100_000))
    t_env = 0
    online_updates = 0
    last_test_t = -test_interval
    best_return = float("-inf")
    checkpoint_dir = resolve_path(cfg.get("checkpoint_dir"))
    learner.batch_size_run = batch_size_run
    envelope = _envelope(block)
    eta_floor = float(block.get("protection_weight_end", 0.1))
    learner.posterior_eta = eta_floor

    def run_evaluation(phase: str) -> None:
        nonlocal best_return
        evaluation = evaluate(eval_env, learner, num_eval, t_env, cfg)
        logger.write(
            evaluation
            | learner.describe()
            | {
                "t_env": t_env,
                "phase": phase,
                "transfer/mode": "sage_posterior",
                "sage/lambda_base": envelope.base_protection(t_env, t_max),
                "sage/lambda_total": envelope.protection_weight(t_env, t_max),
                "sage/replay_offline_fraction": envelope.offline_fraction(
                    t_env, t_max
                ),
            },
            force=True,
        )
        mean_return = float(evaluation["evaluation/mean_episode_return"])
        if checkpoint_dir and mean_return > best_return:
            best_return = mean_return
            save_qmix_checkpoint(
                checkpoint_dir,
                learner,
                include_optimizer=True,
                extra={
                    "seed": int(cfg["seed"]),
                    "t_env": t_env,
                    "phase": phase,
                },
                default_name=f"sage_posterior_online_seed{cfg['seed']}_best.pt",
            )

    while t_env < t_max:
        if test_interval > 0 and t_env - last_test_t >= test_interval:
            last_test_t = t_env
            run_evaluation("sage_posterior_online")
        epsilon = learner.linear_epsilon(t_env, eps_start, eps_min, eps_decay)
        episodes = collect_parallel(envs, learner, epsilon)
        for episode in episodes:
            online_buffer.append(episode)
            t_env += int(episode["length"])
            learner.t_env = t_env
        if len(online_buffer) < batch_size:
            continue
        fraction = envelope.offline_fraction(t_env, t_max)
        offline_bs = int(round(batch_size * fraction))
        offline_bs = min(max(offline_bs, 0), batch_size - 1)
        online_bs = batch_size - offline_bs
        picked = rng.choice(len(online_buffer), size=online_bs, replace=False)
        online_episodes = [online_buffer[int(index)] for index in picked]
        online_batch = stack_episodes(
            online_episodes,
            dataset.stats.max_seq_length,
            learner.device,
        )
        if offline_bs > 0:
            offline_batch = dataset.sample(
                offline_bs, rng, device=learner.device
            )
            train_batch = merge_offline_online(
                offline_batch, online_batch, fraction
            )
        else:
            train_batch = online_batch
        eta = envelope.protection_weight(t_env, t_max)
        logs = learner.train_on_batch(
            train_batch,
            t_env=t_env,
            episode_delta=batch_size_run,
            offline_bs=offline_bs,
            eta=eta,
        )
        online_updates += 1
        row = logs | {
            "t_env": t_env,
            "online_buffer": len(online_buffer),
            "online_updates": online_updates,
            "sage/replay_offline_fraction": float(fraction),
            "sage/lambda_total": float(eta),
            "phase": "sage_posterior_online",
            "transfer/mode": "sage_posterior",
        }
        force_log = online_updates % 50 == 0
        logger.write(row, force=force_log)
        if online_updates % 50 == 0:
            print(
                f"[sage-posterior] online t_env={t_env} updates={online_updates} "
                f"offline={offline_bs}/{batch_size} "
                f"td={logs['sage/td_loss']:.4f} "
                f"kl={logs['posterior/distill_kl']:.4f} eta={eta:.4f}",
                flush=True,
            )
    if test_interval > 0:
        run_evaluation("sage_posterior_online_final")
    if checkpoint_dir:
        save_qmix_checkpoint(
            checkpoint_dir,
            learner,
            include_optimizer=True,
            extra={
                "seed": int(cfg["seed"]),
                "t_env": t_env,
                "phase": "sage_posterior_online",
            },
            default_name=f"sage_posterior_online_seed{cfg['seed']}.pt",
        )
    print(
        f"[sage-posterior] online complete t_env={t_env} "
        f"best_return={best_return}",
        flush=True,
    )
