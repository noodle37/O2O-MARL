"""Conditioned QMIX with CMC-guided replay and validity-weighted KL protection."""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ovmse.behaviour import BehaviourCloningMixin
from ovmse.cql import CQLLossMixin
from ovmse.targets import build_td_lambda_targets
from qmix.core import QMIXBase
from qmix.networks import MarlcRNN
from sage.discovery import SkillDiscovery
from sage.networks import ConditionedQMixer, SkillEmbedding


class SAGELearner(QMIXBase, CQLLossMixin, BehaviourCloningMixin):
    def __init__(
        self,
        *,
        n_agents: int,
        n_actions: int,
        obs_dim: int,
        state_dim: int,
        discovery: SkillDiscovery,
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
        raw_cql: bool = False,
        moderate_lambda: bool = True,
        cql_weight: float = 50.0,
        num_ood_actions: int = 100,
        softmax_temp: float = 0.5,
        max_behaviour_filled_steps: int = 500_000,
        alpha: float = 1.0,
        protection_weight: float = 0.1,
        validity_ema: float = 0.1,
        validity_epsilon: float = 1e-6,
        validity_interval: int = 100,
        device: str = "cuda",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.n_skills = int(discovery.n_skills)
        self.skill_dim = int(discovery.embedding_dim)
        self.gamma = float(gamma)
        self.td_lambda = float(td_lambda)
        self.grad_norm_clip = float(grad_norm_clip)
        self.target_update_interval = int(target_update_interval)
        self.batch_size_run = int(batch_size_run)
        self.add_agent_id_to_obs = bool(add_agent_id_to_obs)
        self.raw_cql = bool(raw_cql)
        self.moderate_lambda = bool(moderate_lambda)
        self.cql_weight = float(cql_weight)
        self.num_ood_actions = int(num_ood_actions)
        self.softmax_temp = float(softmax_temp)
        self.max_behaviour_filled_steps = int(max_behaviour_filled_steps)
        self.alpha = float(alpha)
        self.protection_weight = float(protection_weight)
        self.validity_ema = float(validity_ema)
        self.validity_epsilon = float(validity_epsilon)
        self.validity_interval = max(1, int(validity_interval))
        self.hidden_dim = int(recurrent_layer_dim)
        self.sequential_explore = False

        obs_in = self.obs_dim + self.n_actions
        if self.add_agent_id_to_obs:
            obs_in += self.n_agents
        self.q_network = MarlcRNN(
            obs_in + self.skill_dim, self.hidden_dim, self.n_actions
        ).to(self.device)
        self.target_q_network = copy.deepcopy(self.q_network).to(self.device)
        self.mixer = ConditionedQMixer(
            self.n_agents,
            self.state_dim,
            self.skill_dim,
            mixer_embed_dim,
            mixer_hyper_dim,
        ).to(self.device)
        self.target_mixer = copy.deepcopy(self.mixer).to(self.device)
        self.skill_embedding = SkillEmbedding(discovery.quantizer.embedding.weight).to(self.device)
        self.local_encoder = copy.deepcopy(discovery.local_encoder).to(self.device)
        for parameter in self.local_encoder.parameters():
            parameter.requires_grad_(False)
        self.local_encoder.eval()

        self.offline_q_network: Optional[MarlcRNN] = None
        self.offline_mixer: Optional[ConditionedQMixer] = None
        parameters = (
            list(self.q_network.parameters())
            + list(self.mixer.parameters())
            + [self.skill_embedding.null]
        )
        self.optimizer = torch.optim.Adam(parameters, lr=float(learning_rate))
        self.behaviour_network: Optional[MarlcRNN] = None
        self.behaviour_optimizer: Optional[torch.optim.Adam] = None
        if self.moderate_lambda:
            self.behaviour_network = MarlcRNN(obs_in, self.hidden_dim, self.n_actions).to(
                self.device
            )
            self.behaviour_optimizer = torch.optim.Adam(
                self.behaviour_network.parameters(), lr=float(learning_rate)
            )
        self._behaviour_trained = False
        self.validity = torch.ones(self.n_skills, device=self.device)
        self.cmc_baseline: Optional[torch.Tensor] = None
        self.last_cmc = torch.zeros(self.n_skills, device=self.device)
        self.last_validity_update = 0
        self.episode_counter = 0
        self.last_target_update_episode = 0
        self.training_step_ctr = 0
        self.t_env = 0
        self.eval_current_skill = 0
        self.eval_rnn: Dict[str, torch.Tensor] = {}
        self.eval_last_actions: Dict[str, Optional[int]] = {}

    def _skills(
        self, batch: Dict[str, torch.Tensor], skill_override: Optional[int] = None
    ) -> torch.Tensor:
        b, t = batch["obs"].shape[:2]
        if skill_override is None:
            skills = batch["skills"].long()
        else:
            skills = torch.full(
                (b, t), int(skill_override), dtype=torch.long, device=self.device
            )
        if skills.dim() == 1:
            skills = skills.unsqueeze(1).expand(b, t)
        return skills

    def _forward_qs(
        self,
        batch: Dict[str, torch.Tensor],
        target: bool = False,
        reference: bool = False,
        skill_override: Optional[int] = None,
    ) -> torch.Tensor:
        if reference:
            if self.offline_q_network is None:
                raise RuntimeError("The frozen SAGE reference policy is not loaded")
            net = self.offline_q_network
        else:
            net = self.target_q_network if target else self.q_network
        obs = self._augment_obs(batch["obs"], batch["actions"])
        skills = self._skills(batch, skill_override)
        vectors = self.skill_embedding(skills)
        b, t, n, _ = obs.shape
        obs = torch.cat([obs, vectors.unsqueeze(2).expand(b, t, n, self.skill_dim)], dim=-1)
        return self._unroll(net, obs, self._resets_from_batch(batch))

    def _mix_tot(
        self,
        agent_qs: torch.Tensor,
        states: torch.Tensor,
        skills: torch.Tensor,
        *,
        target: bool = False,
        reference: bool = False,
    ) -> torch.Tensor:
        mixer = self.mixer
        if reference:
            if self.offline_mixer is None:
                raise RuntimeError("The frozen SAGE reference mixer is not loaded")
            mixer = self.offline_mixer
        elif target:
            mixer = self.target_mixer
        return mixer(agent_qs, states, self.skill_embedding(skills))

    def _compute_macql_loss(
        self,
        mac_out: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        chosen_qtotals: torch.Tensor,
        mask: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        sample_n = self.num_ood_actions
        actions = batch["actions"]
        avail = batch["avail_actions"]
        states = batch["state"]
        skills = self._skills(batch)[:, :-1]
        bs, ts, n_agents, n_actions = mac_out.shape
        repeat_avail = avail[:, :-1].unsqueeze(0).expand(sample_n, -1, -1, -1, -1)
        chosen_if_avail = torch.gather(
            repeat_avail,
            dim=-1,
            index=torch.randint(0, n_actions, (sample_n, bs, ts - 1, n_agents, 1), device=self.device),
        ).min(-2)[0]
        repeat_mac = mac_out[:, :-1].unsqueeze(0).expand(sample_n, -1, -1, -1, -1)
        random_actions = torch.randint(
            0, n_actions, (sample_n, bs, ts - 1, n_agents, 1), device=self.device
        )
        random_q = torch.gather(repeat_mac, dim=-1, index=random_actions).squeeze(-1)
        repeat_state = states[:, :-1].unsqueeze(0).expand(sample_n, -1, -1, -1)
        random_q = random_q.reshape(sample_n * bs, ts - 1, n_agents)
        repeat_state = repeat_state.reshape(sample_n * bs, ts - 1, repeat_state.shape[-1])
        repeat_skills = skills.unsqueeze(0).expand(sample_n, -1, -1)
        repeat_skills = repeat_skills.reshape(sample_n * bs, ts - 1)
        random_qtotal = self._mix_tot(random_q, repeat_state, repeat_skills).view(
            sample_n, bs, ts - 1, 1
        )
        negative = torch.logsumexp(random_qtotal * chosen_if_avail, dim=0)
        dataset_expec = chosen_qtotals[:, :-1]
        w = mask if weight is None else mask * weight
        cql_term = (negative - dataset_expec) * w
        return cql_term.sum() / w.sum().clamp(min=1e-6)

    def _compute_cfcql_loss(
        self,
        mac_out: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        chosen_qtotals: torch.Tensor,
        mask: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        actions = batch["actions"]
        avail = batch["avail_actions"]
        states = batch["state"]
        skills = self._skills(batch)[:, :-1]
        b, t, n, a = mac_out.shape
        qs = mac_out[:, :-1]
        st = states[:, :-1]
        dataset_actions = actions[:, :-1].long()
        legals = avail[:, :-1]
        negative_terms = []
        ratio_terms = []
        for agent_idx in range(n):
            dataset_q = torch.gather(qs, dim=3, index=dataset_actions).squeeze(-1)
            agent_q_cf = dataset_q.unsqueeze(2).expand(b, t - 1, a, n).clone()
            agent_q_cf[:, :, :, agent_idx] = qs[:, :, agent_idx, :]
            st_exp = st.unsqueeze(2).expand(b, t - 1, a, st.shape[-1])
            skill_exp = skills.unsqueeze(2).expand(b, t - 1, a)
            q_in = agent_q_cf.reshape(b * (t - 1) * a, n)
            s_in = st_exp.reshape(b * (t - 1) * a, st.shape[-1])
            z_in = skill_exp.reshape(b * (t - 1) * a, 1)
            q_tot = self._mix_tot(q_in.unsqueeze(1), s_in.unsqueeze(1), z_in).reshape(
                b, t - 1, a
            )
            legal_agent = legals[:, :, agent_idx, :]
            q_tot = torch.where(legal_agent, q_tot, torch.tensor(-1e10, device=self.device))
            negative_terms.append(torch.logsumexp(q_tot, dim=2, keepdim=True))
            if self.moderate_lambda and self.behaviour_network is not None:
                mu_prob = F.softmax(q_tot, dim=2)
                beta_prob = self._behaviour_probs_for_agent(batch, agent_idx)[:, :-1]
                kl = F.kl_div(
                    torch.log(beta_prob + 1e-5),
                    mu_prob + 1e-5,
                    reduction="none",
                )
                kl = (kl * legal_agent.float()).sum(dim=2, keepdim=True)
                ratio_terms.append(kl)
        negative_sampling = torch.cat(negative_terms, dim=-1)
        if self.moderate_lambda and ratio_terms:
            ratio = torch.cat(ratio_terms, dim=-1)
            if self.softmax_temp >= 100:
                lambda_mask = F.one_hot(torch.argmax(ratio, dim=-1), num_classes=n).float()
            else:
                lambda_mask = F.softmax(ratio * self.softmax_temp, dim=-1).detach()
            negative_sampling = (negative_sampling * lambda_mask).sum(dim=-1, keepdim=True)
        else:
            negative_sampling = negative_sampling.mean(dim=-1, keepdim=True)
        w = mask if weight is None else mask * weight
        cql_term = (negative_sampling - chosen_qtotals[:, :-1]) * w
        return cql_term.sum() / w.sum().clamp(min=1e-6)

    def _protection_loss(
        self,
        batch: Dict[str, torch.Tensor],
        mac_out: torch.Tensor,
        mask: torch.Tensor,
        offline_bs: int,
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        zero = mac_out.sum() * 0.0
        if offline_bs <= 0 or self.offline_q_network is None:
            return zero, {}
        with torch.no_grad():
            reference_out = self._forward_qs(batch, reference=True)
        avail = batch["avail_actions"]
        current_log = F.log_softmax(
            mac_out.masked_fill(~avail, -1e9).float() / self.alpha, dim=-1
        )
        reference_log = F.log_softmax(
            reference_out.masked_fill(~avail, -1e9).float() / self.alpha, dim=-1
        )
        reference_prob = reference_log.exp()
        kl = (reference_prob * (reference_log - current_log)).sum(dim=-1).sum(dim=-1)
        offline_rows = torch.zeros(batch["obs"].shape[0], device=self.device)
        offline_rows[:offline_bs] = 1.0
        base_mask = mask[..., 0] * offline_rows.unsqueeze(1)
        skills = batch["skills"][:, :-1].long()
        loss = zero
        active = 0
        for skill in range(self.n_skills):
            skill_mask = base_mask * (skills == skill)
            if not bool(skill_mask.any()):
                continue
            skill_kl = (kl[:, :-1] * skill_mask).sum() / skill_mask.sum().clamp(min=1.0)
            loss = loss + self.validity[skill] * skill_kl
            active += 1
        return loss, {"sage/protection_active_skills": float(active)}

    def train_on_batch(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        t_env: Optional[int] = None,
        episode_delta: int = 1,
        offline_bs: int = 0,
        protection_weight: Optional[float] = None,
        cql_weight: Optional[float] = None,
        **_: Any,
    ) -> Dict[str, float]:
        del t_env
        actions = batch["actions"]
        avail = batch["avail_actions"]
        states = batch["state"]
        rewards = batch["reward"]
        terminated = batch["terminated"]
        filled = batch["filled"]
        skills = self._skills(batch)
        term = terminated[:, :-1].float()
        if term.dim() == 3 and term.shape[2] > 1:
            term = term.max(dim=2, keepdim=True)[0]
        mask = filled[:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1.0 - term[:, :-1])

        with torch.no_grad():
            target_mac_out = self._forward_qs(batch, target=True)
        mac_out = self._forward_qs(batch)
        chosen_q = torch.gather(mac_out, 3, actions.long())
        mac_sel = torch.where(avail, mac_out, torch.tensor(-9999999.0, device=self.device))
        max_actions = torch.argmax(mac_sel, dim=3, keepdim=True)
        target_max_q = torch.gather(target_mac_out, 3, max_actions)
        chosen_tot = self._mix_tot(chosen_q, states, skills)
        with torch.no_grad():
            target_max_tot = self._mix_tot(target_max_q, states, skills, target=True)
            td_targets = build_td_lambda_targets(
                rewards[:, :-1],
                terminated[:, :-1].max(dim=2, keepdim=True)[0],
                mask,
                target_max_tot,
                self.gamma,
                self.td_lambda,
            ).detach()
        td_error = 0.5 * (chosen_tot[:, :-1] - td_targets) ** 2
        td_loss = (td_error * mask).sum() / mask.sum().clamp(min=1.0)

        cql_w = self.cql_weight if cql_weight is None else float(cql_weight)
        cql_loss_val = 0.0
        cql_loss = chosen_tot.sum() * 0.0
        if cql_w > 0.0:
            if self.raw_cql:
                cql_loss = self._compute_macql_loss(mac_out, batch, chosen_tot, mask)
            else:
                cql_loss = self._compute_cfcql_loss(mac_out, batch, chosen_tot, mask)
            cql_loss_val = float(cql_loss.detach().item())

        protection, protection_stats = self._protection_loss(batch, mac_out, mask, offline_bs)
        eta = self.protection_weight if protection_weight is None else float(protection_weight)
        loss = td_loss + cql_w * cql_loss + eta * protection
        self.training_step_ctr += 1
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.tensor(0.0, device=self.device)
        if self.grad_norm_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                list(self.q_network.parameters())
                + list(self.mixer.parameters())
                + [self.skill_embedding.null],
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
            "sage/td_loss": float(td_loss.detach().item()),
            "cql_loss": cql_loss_val,
            "sage/protection_kl": float(protection.detach().item()),
            "sage/protection_weight": float(eta),
            "sage/offline_fraction": float(offline_bs / max(batch["obs"].shape[0], 1)),
            "grad_norm": float(grad_norm.detach().item()),
            "mean_chosen_q_values": float(chosen_tot.detach().mean().item()),
            **protection_stats,
        }

    def freeze_reference(self) -> None:
        self.offline_q_network = copy.deepcopy(self.q_network).to(self.device)
        self.offline_mixer = copy.deepcopy(self.mixer).to(self.device)
        for network in (self.offline_q_network, self.offline_mixer):
            network.eval()
            for parameter in network.parameters():
                parameter.requires_grad_(False)

    @torch.no_grad()
    def _cmc_for_skill(self, replay, skill: int) -> float:
        batch = replay.probe_batch(skill, self.device)
        if batch is None:
            return 0.0
        values = []
        for condition in (skill, self.n_skills):
            agent_qs = self._forward_qs(batch, skill_override=condition)
            rows = torch.arange(agent_qs.shape[0], device=self.device)
            times = batch["probe_times"]
            qs = agent_qs[rows, times]
            legal = batch["avail_actions"][rows, times]
            max_qs = qs.masked_fill(~legal, -1e9).max(dim=-1).values.unsqueeze(1)
            state = batch["state"][rows, times].unsqueeze(1)
            skills = torch.full(
                (agent_qs.shape[0], 1), condition, dtype=torch.long, device=self.device
            )
            total = self._mix_tot(max_qs, state, skills)
            values.append(total.reshape(-1).mean())
        return float((values[0] - values[1]).item())

    @torch.no_grad()
    def update_validity(self, replay, *, force: bool = False) -> Dict[str, float]:
        if not force and self.training_step_ctr - self.last_validity_update < self.validity_interval:
            return {}
        cmc = torch.tensor(
            [self._cmc_for_skill(replay, skill) for skill in range(self.n_skills)],
            device=self.device,
        )
        available = torch.tensor(
            [len(pool) > 0 for pool in replay.transition_pools], device=self.device
        )
        if self.cmc_baseline is None:
            self.cmc_baseline = cmc.clone()
        normalized = (cmc / (self.cmc_baseline + self.validity_epsilon)).clamp(0.0, 1.0)
        self.validity = (
            (1.0 - self.validity_ema) * self.validity + self.validity_ema * normalized
        )
        self.validity = torch.where(available, self.validity, torch.zeros_like(self.validity))
        self.last_cmc = cmc
        self.last_validity_update = self.training_step_ctr
        logs = {
            "sage/cmc_mean": float(cmc[available].mean().item()) if bool(available.any()) else 0.0,
            "sage/validity_mean": float(self.validity.mean().item()),
            "sage/validity_min": float(self.validity.min().item()),
        }
        for skill in range(self.n_skills):
            logs[f"sage/cmc_z{skill}"] = float(cmc[skill].item())
            logs[f"sage/validity_z{skill}"] = float(self.validity[skill].item())
        return logs

    def describe(self) -> Dict[str, float]:
        return {
            "sage/validity_mean": float(self.validity.mean().item()),
            "sage/validity_min": float(self.validity.min().item()),
            "sage/cmc_mean": float(self.last_cmc.mean().item()),
        }

    def state_dicts(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "local_encoder": self.local_encoder.state_dict(),
            "skill_null": self.skill_embedding.null.detach().cpu(),
            "sage_validity": self.validity.detach().cpu(),
            "sage_cmc": self.last_cmc.detach().cpu(),
        }
        if self.cmc_baseline is not None:
            payload["sage_cmc_baseline"] = self.cmc_baseline.detach().cpu()
        if self.offline_q_network is not None:
            payload["offline_q_network"] = self.offline_q_network.state_dict()
        if self.offline_mixer is not None:
            payload["offline_mixer"] = self.offline_mixer.state_dict()
        return payload

    def load_offline_state(self, payload: Dict[str, Any]) -> None:
        if "local_encoder" in payload:
            self.local_encoder.load_state_dict(payload["local_encoder"])
        if "skill_null" in payload:
            self.skill_embedding.null.data.copy_(payload["skill_null"].to(self.device))
        if "sage_validity" in payload:
            self.validity = payload["sage_validity"].to(self.device)
        if "sage_cmc" in payload:
            self.last_cmc = payload["sage_cmc"].to(self.device)
        if "sage_cmc_baseline" in payload:
            self.cmc_baseline = payload["sage_cmc_baseline"].to(self.device)
        if "offline_q_network" in payload or "offline_mixer" in payload:
            self.freeze_reference()
            if "offline_q_network" in payload:
                self.offline_q_network.load_state_dict(payload["offline_q_network"])
            if "offline_mixer" in payload:
                self.offline_mixer.load_state_dict(payload["offline_mixer"])

    def new_episode_state(self) -> Dict[str, Any]:
        state = super().new_episode_state()
        state["local_rnn"] = {
            f"agent_{i}": self.local_encoder.initial_state(1, self.device)
            for i in range(self.n_agents)
        }
        return state

    def reset_eval_hidden(self) -> None:
        super().reset_eval_hidden()
        self.eval_local_rnn = {
            f"agent_{i}": self.local_encoder.initial_state(1, self.device)
            for i in range(self.n_agents)
        }
        self.eval_current_skill = 0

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
            local_rnn = self.eval_local_rnn
        else:
            rnn_state = state["rnn"]
            last_actions = state["last"]
            local_rnn = state["local_rnn"]
        agents = sorted(observations.keys())
        local_logits = []
        augmented = []
        for i, agent in enumerate(agents):
            obs = torch.from_numpy(observations[agent]).float().to(self.device)
            last_idx = last_actions.get(agent)
            if last_idx is None:
                last_one_hot = torch.zeros(self.n_actions, device=self.device)
            else:
                last_one_hot = F.one_hot(
                    torch.tensor(int(last_idx), device=self.device), self.n_actions
                ).float()
            pieces = [obs, last_one_hot]
            if self.add_agent_id_to_obs:
                pieces.append(
                    F.one_hot(torch.tensor(i, device=self.device), self.n_agents).float()
                )
            obs_in = torch.cat(pieces, dim=-1).unsqueeze(0)
            logits, local_rnn[agent] = self.local_encoder(obs_in, local_rnn.get(agent))
            local_logits.append(logits[0])
            augmented.append(obs_in)
        with torch.no_grad():
            joint_logits = torch.stack(local_logits).log_softmax(dim=-1).mean(dim=0)
            skill = int(joint_logits.argmax().item())
        self.eval_current_skill = skill
        skill_tensor = torch.tensor(skill, device=self.device, dtype=torch.long)
        skill_vector = self.skill_embedding(skill_tensor)
        epsilon_dec = 0.0 if eps <= 0.0 else eps / self.n_agents
        sequential = bool(self.sequential_explore) and eps > 0.0
        explorer = int(np.random.randint(self.n_agents)) if sequential else -1
        actions = {}
        chosen_q = []
        explored = []
        for i, (agent, obs_in) in enumerate(zip(agents, augmented)):
            conditioned = torch.cat([obs_in, skill_vector.unsqueeze(0)], dim=-1)
            q, rnn_state[agent] = self.q_network(conditioned, rnn_state.get(agent))
            legal = torch.from_numpy(legals[agent]).bool().to(self.device)
            q = q[0].masked_fill(~legal, -1e9)
            if sequential:
                explore_here = i == explorer and np.random.rand() < eps
            else:
                explore_here = np.random.rand() < epsilon_dec
            if explore_here:
                legal_indices = torch.nonzero(legal, as_tuple=False).squeeze(-1)
                action = int(legal_indices[torch.randint(legal_indices.numel(), (1,))].item())
            else:
                action = int(q.argmax().item())
            actions[agent] = action
            last_actions[agent] = action
            chosen_q.append(float(q[action].item()))
            explored.append(bool(explore_here))
        if trace is not None:
            trace["chosen_q"] = chosen_q
            trace["skill"] = skill
            trace["n_disagree"] = 0
            trace["n_agents"] = len(agents)
            if env_state is not None:
                qs = torch.tensor(chosen_q, device=self.device).view(1, 1, self.n_agents)
                global_state = torch.as_tensor(
                    env_state, dtype=torch.float32, device=self.device
                ).view(1, 1, -1)
                skills = skill_tensor.view(1, 1)
                trace["q_tot"] = float(self._mix_tot(qs, global_state, skills).item())
        if state is not None:
            state["skill"] = skill
            state["explored"] = explored
        return actions

    @torch.no_grad()
    def mix_agent_qs(
        self,
        agent_qs: list[float],
        state: np.ndarray,
        *,
        offline: bool = False,
        skill: Optional[int] = None,
    ) -> float:
        qs = torch.tensor(agent_qs, dtype=torch.float32, device=self.device).view(1, 1, -1)
        global_state = torch.as_tensor(state, dtype=torch.float32, device=self.device).view(1, 1, -1)
        skill = self.eval_current_skill if skill is None else int(skill)
        skills = torch.tensor([[skill]], dtype=torch.long, device=self.device)
        return float(self._mix_tot(qs, global_state, skills, reference=offline).item())
