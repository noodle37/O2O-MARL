"""MaPEX: frozen offline joint policy, new actor, and transferred QMIX critic."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ovmse.learner import PaperQMIXLearner
from qmix.actor import CategoricalActor, masked_log_probs, sample_actions, soft_agent_values


class MaPEXLearner(PaperQMIXLearner):
    checkpoint_stem = "mapex"
    load_offline_optimizer = False

    def __init__(
        self,
        *args,
        actor_learning_rate: float = 3e-4,
        entropy_alpha: float = 0.01,
        pex_temperature: float = 0.1,
        actor_init: str = "scratch",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.actor = CategoricalActor(
            self.n_agents,
            self.n_actions,
            self.obs_dim,
            self.hidden_dim,
            self.add_agent_id_to_obs,
            self.device,
        )
        self.actor_optimizer = torch.optim.Adam(self.actor.net.parameters(), lr=actor_learning_rate)
        self.entropy_alpha = float(entropy_alpha)
        self.pex_temperature = float(pex_temperature)
        if self.pex_temperature <= 0:
            raise ValueError("pex_temperature must be positive")
        self.actor_init = str(actor_init)
        if self.actor_init not in ("scratch", "offline"):
            raise ValueError("actor_init must be scratch or offline")
        self._pex_eval_state: Optional[Dict[str, Any]] = None

    def prepare_online_start(self) -> None:
        if self.actor_init == "offline":
            self.actor.net.load_state_dict(self.q_network.state_dict())
        self.offline_q_network.eval()
        self.offline_mixer.eval()

    def train_on_batch(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        t_env: Optional[int] = None,
        episode_delta: int = 1,
        cql_weight: float = 0.0,
        use_ovm: bool = False,
        **_: Any,
    ) -> Dict[str, float]:
        del t_env
        if cql_weight > 0 or use_ovm:
            raise RuntimeError("MaPEX online learning uses discrete SAC, not CQL or OVM")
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

        actor_logits = self.actor.forward(batch)
        with torch.no_grad():
            target_mac_out = self._forward_qs(batch, target=True)
            next_actions = sample_actions(actor_logits[:, 1:].masked_fill(~avail[:, 1:], -1e9))
            next_logp = masked_log_probs(actor_logits[:, 1:], avail[:, 1:])
            next_logp = torch.gather(next_logp, 3, next_actions).sum(dim=2)
            target_next_q = torch.gather(target_mac_out[:, 1:], 3, next_actions).squeeze(-1)
            target_next_tot = self.target_mixer(target_next_q, states[:, 1:])
            td_targets = rewards[:, :-1] + self.gamma * (1.0 - term) * (
                target_next_tot - self.entropy_alpha * next_logp
            )

        mac_out = self._forward_qs(batch, target=False)
        chosen_q = torch.gather(mac_out[:, :-1], 3, actions[:, :-1].long()).squeeze(-1)
        chosen_tot = self.mixer(chosen_q, states[:, :-1])
        td_loss = (0.5 * (chosen_tot - td_targets) ** 2 * mask).sum() / mask.sum().clamp(min=1.0)
        self.optimizer.zero_grad()
        td_loss.backward()
        critic_grad = torch.nn.utils.clip_grad_norm_(
            list(self.q_network.parameters()) + list(self.mixer.parameters()),
            self.grad_norm_clip,
        )
        self.optimizer.step()

        with torch.no_grad():
            critic_q = self._forward_qs(batch, target=False)
        soft_q, entropy, _ = soft_agent_values(
            actor_logits[:, :-1], critic_q[:, :-1], avail[:, :-1]
        )
        critic_params = list(self.q_network.parameters()) + list(self.mixer.parameters())
        previous_requires_grad = [p.requires_grad for p in critic_params]
        for param in critic_params:
            param.requires_grad_(False)
        try:
            soft_tot = self.mixer(soft_q, states[:, :-1])
            actor_objective = -soft_tot - self.entropy_alpha * entropy.sum(dim=2, keepdim=True)
            actor_loss = (actor_objective * mask).sum() / mask.sum().clamp(min=1.0)
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_grad = torch.nn.utils.clip_grad_norm_(
                self.actor.net.parameters(), self.grad_norm_clip
            )
            self.actor_optimizer.step()
        finally:
            for param, required in zip(critic_params, previous_requires_grad):
                param.requires_grad_(required)

        self.training_step_ctr += 1
        self.episode_counter += int(episode_delta)
        if (
            self.episode_counter - self.last_target_update_episode
        ) / self.target_update_interval >= 1.0:
            self.target_q_network.load_state_dict(self.q_network.state_dict())
            self.target_mixer.load_state_dict(self.mixer.state_dict())
            self.last_target_update_episode = self.episode_counter
        return {
            "loss": float((td_loss.detach() + actor_loss.detach()).item()),
            "td_loss": float(td_loss.detach().item()),
            "actor_loss": float(actor_loss.detach().item()),
            "actor_entropy": float(entropy.detach().sum(dim=2).mean().item()),
            "critic_grad_norm": float(critic_grad.detach().item()),
            "actor_grad_norm": float(actor_grad.detach().item()),
            "grad_norm": float(critic_grad.detach().item()),
            "mean_chosen_q_values": float(chosen_tot.detach().mean().item()),
            "mapex/entropy_alpha": self.entropy_alpha,
            "mapex/temperature": self.pex_temperature,
        }

    def new_episode_state(self) -> Dict[str, Any]:
        if self.offline_q_network is None:
            raise RuntimeError("MaPEX requires the frozen offline policy before rollout")
        return {
            "actor_rnn": {
                f"agent_{i}": self.actor.initial_state(1) for i in range(self.n_agents)
            },
            "critic_rnn": {
                f"agent_{i}": self.q_network.initial_state(1, self.device)
                for i in range(self.n_agents)
            },
            "offline_rnn": {
                f"agent_{i}": self.offline_q_network.initial_state(1, self.device)
                for i in range(self.n_agents)
            },
            "last": {},
        }

    def reset_eval_hidden(self) -> None:
        self._pex_eval_state = self.new_episode_state()

    @torch.inference_mode()
    def select_actions_eval(
        self,
        observations: Dict[str, np.ndarray],
        legals: Dict[str, np.ndarray],
        eps: float,
        state: Optional[Dict[str, Any]] = None,
        trace: Optional[Dict[str, Any]] = None,
        env_state=None,
    ) -> Dict[str, int]:
        del eps
        if env_state is None:
            raise ValueError("MaPEX joint-action scoring requires the global environment state")
        current = self._pex_eval_state if state is None else state
        if current is None:
            raise RuntimeError("reset_eval_hidden must be called before MaPEX evaluation")
        deterministic = state is None
        offline_actions: Dict[str, int] = {}
        online_actions: Dict[str, int] = {}
        offline_utilities = []
        online_utilities = []
        critic_q_by_agent: Dict[str, torch.Tensor] = {}
        for i, agent in enumerate(sorted(observations.keys())):
            last_idx = current["last"].get(agent)
            if last_idx is None:
                last_oh = torch.zeros(self.n_actions, device=self.device)
            else:
                last_oh = F.one_hot(
                    torch.tensor(int(last_idx), device=self.device), self.n_actions
                ).float()
            pieces = [torch.from_numpy(observations[agent]).float().to(self.device), last_oh]
            if self.add_agent_id_to_obs:
                pieces.append(
                    F.one_hot(torch.tensor(i, device=self.device), self.n_agents).float()
                )
            obs_in = torch.cat(pieces, dim=-1).unsqueeze(0)
            actor_logits, current["actor_rnn"][agent] = self.actor.net(
                obs_in, current["actor_rnn"].get(agent)
            )
            critic_q, current["critic_rnn"][agent] = self.q_network(
                obs_in, current["critic_rnn"].get(agent)
            )
            offline_q, current["offline_rnn"][agent] = self.offline_q_network(
                obs_in, current["offline_rnn"].get(agent)
            )
            if legals is None:
                legal = torch.ones(self.n_actions, dtype=torch.bool, device=self.device)
            else:
                legal = torch.from_numpy(legals[agent]).bool().to(self.device)
            actor_logits = actor_logits[0].masked_fill(~legal, -1e9)
            critic_q = critic_q[0].masked_fill(~legal, -1e9)
            offline_q = offline_q[0].masked_fill(~legal, -1e9)
            offline_action = int(offline_q.argmax().item())
            online_action = int(
                sample_actions(actor_logits.unsqueeze(0), deterministic=deterministic)[0, 0].item()
            )
            offline_actions[agent] = offline_action
            online_actions[agent] = online_action
            offline_utilities.append(float(critic_q[offline_action].item()))
            online_utilities.append(float(critic_q[online_action].item()))
            critic_q_by_agent[agent] = critic_q

        st = torch.as_tensor(env_state, dtype=torch.float32, device=self.device).view(1, 1, -1)
        off_q = torch.tensor(offline_utilities, device=self.device).view(1, 1, -1)
        on_q = torch.tensor(online_utilities, device=self.device).view(1, 1, -1)
        off_score = self.mixer(off_q, st).reshape(-1)[0]
        on_score = self.mixer(on_q, st).reshape(-1)[0]
        probabilities = torch.softmax(
            torch.stack([off_score, on_score]) / self.pex_temperature, dim=0
        )
        arm = int(probabilities.argmax().item()) if deterministic else int(
            torch.distributions.Categorical(probs=probabilities).sample().item()
        )
        actions = offline_actions if arm == 0 else online_actions
        if trace is not None:
            trace["chosen_q"] = [
                float(critic_q_by_agent[agent][action].item())
                for agent, action in actions.items()
            ]
            trace["q_tot"] = float((off_score if arm == 0 else on_score).item())
            trace["mapex/offline_probability"] = float(probabilities[0].item())
            trace["mapex/online_arm"] = float(arm)
        for agent, action in actions.items():
            current["last"][agent] = action
        if state is not None:
            state["explored"] = [False] * len(actions)
        return actions

    def state_dicts(self) -> Dict[str, Any]:
        return {
            **super().state_dicts(),
            "mapex_actor": self.actor.net.state_dict(),
            "mapex_actor_optimizer": self.actor_optimizer.state_dict(),
            "mapex_actor_init": self.actor_init,
        }

    def load_offline_state(self, payload: Dict[str, Any]) -> None:
        if "mapex_actor" in payload:
            self.actor.net.load_state_dict(payload["mapex_actor"])
        if "mapex_actor_optimizer" in payload:
            self.actor_optimizer.load_state_dict(payload["mapex_actor_optimizer"])
