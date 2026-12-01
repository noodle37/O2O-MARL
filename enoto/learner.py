"""MaENOTO: independent QMIX ensembles with discrete SAC and SUNRISE."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import torch

from enoto.networks import make_member
from enoto.targets import sunrise_confidence, weighted_min_pair
from ovmse.learner import PaperQMIXLearner
from qmix.actor import CategoricalActor, masked_log_probs, sample_actions, soft_agent_values


class ENOTOLearner(PaperQMIXLearner):
    checkpoint_stem = "enoto"

    def __init__(
        self,
        *args,
        ensemble_size: int = 10,
        actor_learning_rate: float = 3e-4,
        entropy_alpha: float = 0.01,
        sunrise_temperature: float = 1.0,
        ucb_lambda: float = 1.0,
        bootstrap_p: float = 0.5,
        candidate_count: Optional[int] = None,
        seed: int = 1,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.ensemble_size = int(ensemble_size)
        if self.ensemble_size < 2:
            raise ValueError("ENOTO requires at least two independent Q members")
        state_dim = self.mixer.hyper_w_1[0].in_features
        q_members = [self.q_network]
        mixer_members = [self.mixer]
        target_q_members = [self.target_q_network]
        target_mixer_members = [self.target_mixer]
        for _ in range(1, self.ensemble_size):
            q, mixer = make_member(
                self.obs_dim,
                self.n_agents,
                self.n_actions,
                state_dim,
                self.hidden_dim,
                self.mixer.embed_dim,
                self.mixer.hypernet_embed,
                self.add_agent_id_to_obs,
                self.device,
            )
            target_q, target_mixer = make_member(
                self.obs_dim,
                self.n_agents,
                self.n_actions,
                state_dim,
                self.hidden_dim,
                self.mixer.embed_dim,
                self.mixer.hypernet_embed,
                self.add_agent_id_to_obs,
                self.device,
            )
            target_q.load_state_dict(q.state_dict())
            target_mixer.load_state_dict(mixer.state_dict())
            q_members.append(q)
            mixer_members.append(mixer)
            target_q_members.append(target_q)
            target_mixer_members.append(target_mixer)
        self.q_networks = torch.nn.ModuleList(q_members)
        self.mixers = torch.nn.ModuleList(mixer_members)
        self.target_q_networks = torch.nn.ModuleList(target_q_members)
        self.target_mixers = torch.nn.ModuleList(target_mixer_members)
        self.optimizer = torch.optim.Adam(self.critic_parameters, lr=self.optimizer.param_groups[0]["lr"])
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
        self.sunrise_temperature = float(sunrise_temperature)
        self.ucb_lambda = float(ucb_lambda)
        self.bootstrap_p = float(bootstrap_p)
        if not 0.0 < self.bootstrap_p <= 1.0:
            raise ValueError("bootstrap_p must be in (0, 1]")
        self.candidate_count = int(candidate_count or self.ensemble_size)
        if self.candidate_count < 1:
            raise ValueError("candidate_count must be positive")
        self.enoto_online = False
        self._enoto_rng = np.random.default_rng(int(seed) + 10_607)
        self._enoto_eval_state: Optional[Dict[str, Any]] = None

    @property
    def critic_parameters(self) -> list[torch.nn.Parameter]:
        params = []
        for q, mixer in zip(self.q_networks, self.mixers):
            params.extend(q.parameters())
            params.extend(mixer.parameters())
        return params

    def prepare_online_start(self) -> None:
        self.enoto_online = True

    def register_episode(self, episode: Dict[str, Any]) -> None:
        for step in episode["steps"]:
            step["enoto_bootstrap"] = (
                self._enoto_rng.random(self.ensemble_size) < self.bootstrap_p
            ).astype(np.float32)

    def _member_forward(self, index: int, batch, augmented, resets, target: bool = False):
        net = self.target_q_networks[index] if target else self.q_networks[index]
        return self._unroll(net, augmented, resets)

    def _member_cql(self, index: int, mac_out, batch, chosen_tot, mask) -> torch.Tensor:
        original_mixer = self.mixer
        self.mixer = self.mixers[index]
        try:
            if self.raw_cql:
                return self._compute_macql_loss(mac_out, batch, chosen_tot, mask)
            return self._compute_cfcql_loss(mac_out, batch, chosen_tot, mask)
        finally:
            self.mixer = original_mixer

    def train_on_batch(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        t_env: Optional[int] = None,
        episode_delta: int = 1,
        cql_weight: Optional[float] = None,
        use_ovm: bool = False,
        **_: Any,
    ) -> Dict[str, float]:
        del t_env
        if use_ovm:
            raise RuntimeError("ENOTO does not use OVM")
        if self.enoto_online and cql_weight is not None and cql_weight > 0:
            raise RuntimeError("ENOTO removes the original conservative term online")
        conservative_weight = self.cql_weight if cql_weight is None else float(cql_weight)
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
        augmented = self._augment_obs(batch["obs"], actions)
        resets = self._resets_from_batch(batch)
        actor_logits = self.actor.forward(batch)
        with torch.no_grad():
            next_actions = sample_actions(actor_logits[:, 1:].masked_fill(~avail[:, 1:], -1e9))
            next_logp = masked_log_probs(actor_logits[:, 1:], avail[:, 1:])
            next_logp = torch.gather(next_logp, 3, next_actions).sum(dim=2)
            target_totals = []
            for index in range(self.ensemble_size):
                target_mac = self._member_forward(index, batch, augmented, resets, target=True)
                next_q = torch.gather(target_mac[:, 1:], 3, next_actions).squeeze(-1)
                target_totals.append(self.target_mixers[index](next_q, states[:, 1:]))
            target_stack = torch.stack(target_totals, dim=0)
            if self.enoto_online:
                next_value = weighted_min_pair(target_stack, dim=0)
                confidence, target_std = sunrise_confidence(
                    target_stack, self.sunrise_temperature, dim=0
                )
            else:
                next_value = target_stack.min(dim=0).values
                confidence = torch.ones_like(next_value)
                target_std = target_stack.std(dim=0, unbiased=False)
            td_targets = rewards[:, :-1] + self.gamma * (1.0 - term) * (
                next_value - self.entropy_alpha * next_logp
            )
            if self.enoto_online:
                if "enoto_bootstrap" not in batch:
                    raise RuntimeError("online ENOTO episodes are missing persistent bootstrap masks")
                bootstrap = batch["enoto_bootstrap"][:, :-1].permute(2, 0, 1).unsqueeze(-1)
            else:
                bootstrap = torch.ones(
                    self.ensemble_size,
                    mask.shape[0],
                    mask.shape[1],
                    1,
                    device=self.device,
                )

        chosen_totals = []
        chosen_cql_totals = []
        current_outputs = []
        for index in range(self.ensemble_size):
            mac_out = self._member_forward(index, batch, augmented, resets)
            current_outputs.append(mac_out)
            chosen_q = torch.gather(mac_out, 3, actions.long()).squeeze(-1)
            chosen_full_tot = self.mixers[index](chosen_q, states)
            chosen_cql_totals.append(chosen_full_tot)
            chosen_totals.append(chosen_full_tot[:, :-1])

        member_losses = []
        cql_values = []
        for index, chosen_tot in enumerate(chosen_totals):
            member_mask = mask * bootstrap[index]
            td_error = 0.5 * (chosen_tot - td_targets) ** 2
            member_loss = (td_error * confidence * member_mask).sum() / member_mask.sum().clamp(min=1.0)
            if not self.enoto_online and conservative_weight > 0:
                cql_loss = torch.utils.checkpoint.checkpoint(
                    self._member_cql,
                    index,
                    current_outputs[index],
                    batch,
                    chosen_cql_totals[index],
                    mask,
                    use_reentrant=False,
                )
                member_loss = member_loss + conservative_weight * cql_loss
                cql_values.append(float(cql_loss.detach().item()))
            member_losses.append(member_loss)
        critic_loss = torch.stack(member_losses).mean()
        self.optimizer.zero_grad()
        critic_loss.backward()
        critic_grad = torch.nn.utils.clip_grad_norm_(self.critic_parameters, self.grad_norm_clip)
        self.optimizer.step()

        soft_totals = []
        with torch.no_grad():
            updated_outputs = [
                self._member_forward(index, batch, augmented, resets)
                for index in range(self.ensemble_size)
            ]
        soft_values = []
        for mac_out in updated_outputs:
            values, entropy, _ = soft_agent_values(
                actor_logits[:, :-1], mac_out[:, :-1], avail[:, :-1]
            )
            soft_values.append(values)
        previous_requires_grad = [p.requires_grad for p in self.critic_parameters]
        for param in self.critic_parameters:
            param.requires_grad_(False)
        try:
            for index, values in enumerate(soft_values):
                soft_totals.append(self.mixers[index](values, states[:, :-1]))
            soft_min = torch.stack(soft_totals, dim=0).min(dim=0).values
            actor_objective = -soft_min - self.entropy_alpha * entropy.sum(dim=2, keepdim=True)
            actor_loss = (actor_objective * mask).sum() / mask.sum().clamp(min=1.0)
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_grad = torch.nn.utils.clip_grad_norm_(
                self.actor.net.parameters(), self.grad_norm_clip
            )
            self.actor_optimizer.step()
        finally:
            for param, required in zip(self.critic_parameters, previous_requires_grad):
                param.requires_grad_(required)

        self.training_step_ctr += 1
        self.episode_counter += int(episode_delta)
        if (
            self.episode_counter - self.last_target_update_episode
        ) / self.target_update_interval >= 1.0:
            for index in range(self.ensemble_size):
                self.target_q_networks[index].load_state_dict(self.q_networks[index].state_dict())
                self.target_mixers[index].load_state_dict(self.mixers[index].state_dict())
            self.last_target_update_episode = self.episode_counter
        return {
            "loss": float((critic_loss.detach() + actor_loss.detach()).item()),
            "td_loss": float(critic_loss.detach().item()),
            "actor_loss": float(actor_loss.detach().item()),
            "cql_loss": float(np.mean(cql_values)) if cql_values else 0.0,
            "actor_entropy": float(entropy.detach().sum(dim=2).mean().item()),
            "critic_grad_norm": float(critic_grad.detach().item()),
            "actor_grad_norm": float(actor_grad.detach().item()),
            "grad_norm": float(critic_grad.detach().item()),
            "mean_chosen_q_values": float(torch.stack(chosen_totals).detach().mean().item()),
            "enoto/ensemble_size": float(self.ensemble_size),
            "enoto/target_std": float(target_std.detach().mean().item()),
            "enoto/confidence": float(confidence.detach().mean().item()),
            "enoto/bootstrap_fraction": float(bootstrap.detach().float().mean().item()),
            "enoto/ucb_lambda": self.ucb_lambda,
        }

    def new_episode_state(self) -> Dict[str, Any]:
        return {
            "actor_rnn": {
                f"agent_{i}": self.actor.initial_state(1) for i in range(self.n_agents)
            },
            "critic_rnn": [
                {
                    f"agent_{i}": q.initial_state(1, self.device)
                    for i in range(self.n_agents)
                }
                for q in self.q_networks
            ],
            "last": {},
        }

    def reset_eval_hidden(self) -> None:
        self._enoto_eval_state = self.new_episode_state()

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
            raise ValueError("ENOTO joint-action scoring requires the global environment state")
        current = self._enoto_eval_state if state is None else state
        if current is None:
            raise RuntimeError("reset_eval_hidden must be called before ENOTO evaluation")
        deterministic = state is None
        agents = sorted(observations.keys())
        actor_logits_by_agent: Dict[str, torch.Tensor] = {}
        critic_qs: list[Dict[str, torch.Tensor]] = [dict() for _ in range(self.ensemble_size)]
        greedy: Dict[str, int] = {}
        for i, agent in enumerate(agents):
            last_idx = current["last"].get(agent)
            if last_idx is None:
                last_oh = torch.zeros(self.n_actions, device=self.device)
            else:
                last_oh = torch.nn.functional.one_hot(
                    torch.tensor(int(last_idx), device=self.device), self.n_actions
                ).float()
            pieces = [torch.from_numpy(observations[agent]).float().to(self.device), last_oh]
            if self.add_agent_id_to_obs:
                pieces.append(
                    torch.nn.functional.one_hot(
                        torch.tensor(i, device=self.device), self.n_agents
                    ).float()
                )
            obs_in = torch.cat(pieces, dim=-1).unsqueeze(0)
            actor_logits, current["actor_rnn"][agent] = self.actor.net(
                obs_in, current["actor_rnn"].get(agent)
            )
            if legals is None:
                legal = torch.ones(self.n_actions, dtype=torch.bool, device=self.device)
            else:
                legal = torch.from_numpy(legals[agent]).bool().to(self.device)
            actor_logits = actor_logits[0].masked_fill(~legal, -1e9)
            actor_logits_by_agent[agent] = actor_logits
            greedy[agent] = int(actor_logits.argmax().item())
            for member in range(self.ensemble_size):
                q, current["critic_rnn"][member][agent] = self.q_networks[member](
                    obs_in, current["critic_rnn"][member][agent]
                )
                critic_qs[member][agent] = q[0].masked_fill(~legal, -1e9)

        candidates = [greedy]
        if not deterministic:
            for _ in range(1, self.candidate_count):
                candidates.append(
                    {
                        agent: int(
                            sample_actions(actor_logits_by_agent[agent].unsqueeze(0))[0, 0].item()
                        )
                        for agent in agents
                    }
                )
        st = torch.as_tensor(env_state, dtype=torch.float32, device=self.device).view(1, 1, -1)
        member_totals = []
        batch_state = st.expand(len(candidates), 1, -1)
        for member in range(self.ensemble_size):
            utilities = torch.tensor(
                [
                    [critic_qs[member][agent][candidate[agent]].item() for agent in agents]
                    for candidate in candidates
                ],
                device=self.device,
            ).unsqueeze(1)
            member_totals.append(self.mixers[member](utilities, batch_state).reshape(-1))
        ensemble_values = torch.stack(member_totals, dim=0)
        candidate_means = ensemble_values.mean(dim=0).unbind()
        candidate_stds = ensemble_values.std(dim=0, unbiased=False).unbind()
        mean_values = ensemble_values.mean(dim=0)
        candidate_scores = (
            mean_values
            if deterministic
            else mean_values + self.ucb_lambda * ensemble_values.std(dim=0, unbiased=False)
        ).unbind()
        selected = int(torch.stack(candidate_scores).argmax().item())
        actions = candidates[selected]
        if trace is not None:
            trace["chosen_q"] = [
                float(
                    torch.stack(
                        [critic_qs[m][agent][actions[agent]] for m in range(self.ensemble_size)]
                    ).mean().item()
                )
                for agent in agents
            ]
            trace["q_tot"] = float(candidate_means[selected].item())
            trace["enoto/q_std"] = float(candidate_stds[selected].item())
            trace["enoto/ucb_score"] = float(candidate_scores[selected].item())
            trace["enoto/candidate_index"] = float(selected)
        for agent, action in actions.items():
            current["last"][agent] = action
        if state is not None:
            state["explored"] = [False] * len(actions)
        return actions

    def state_dicts(self) -> Dict[str, Any]:
        return {
            **super().state_dicts(),
            "enoto_q_networks": [q.state_dict() for q in self.q_networks],
            "enoto_mixers": [mixer.state_dict() for mixer in self.mixers],
            "enoto_target_q_networks": [q.state_dict() for q in self.target_q_networks],
            "enoto_target_mixers": [mixer.state_dict() for mixer in self.target_mixers],
            "enoto_actor": self.actor.net.state_dict(),
            "enoto_actor_optimizer": self.actor_optimizer.state_dict(),
            "enoto_online": self.enoto_online,
        }

    def load_offline_state(self, payload: Dict[str, Any]) -> None:
        for key, modules in (
            ("enoto_q_networks", self.q_networks),
            ("enoto_mixers", self.mixers),
            ("enoto_target_q_networks", self.target_q_networks),
            ("enoto_target_mixers", self.target_mixers),
        ):
            if key in payload:
                if len(payload[key]) != self.ensemble_size:
                    raise ValueError(f"checkpoint {key} has the wrong ensemble size")
                for module, state in zip(modules, payload[key]):
                    module.load_state_dict(state)
        if "enoto_actor" in payload:
            self.actor.net.load_state_dict(payload["enoto_actor"])
        if "enoto_actor_optimizer" in payload:
            self.actor_optimizer.load_state_dict(payload["enoto_actor_optimizer"])
        self.enoto_online = bool(payload.get("enoto_online", False))
