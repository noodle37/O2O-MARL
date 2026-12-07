"""Soft-conditioned CFCQL with insertion-time contradiction-guided retention."""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ovmse.behaviour import BehaviourCloningMixin
from ovmse.cql import CQLLossMixin
from ovmse.targets import build_td_lambda_targets, td_step_mask_from_batch
from qmix.core import QMIXBase
from qmix.networks import MarlcRNN
from sage.contradiction import ContradictionSignal
from sage.discovery import SkillDiscovery
from sage.envelope import SAGEEnvelope
from sage.networks import ConditionedQMixer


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
        ema_rate: float = 0.1,
        rho_min: float = 0.01,
        shrinkage_count: int = 1000,
        envelope: Optional[SAGEEnvelope] = None,
        device: str = "cuda",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.n_skills = int(discovery.n_skills)
        self.skill_dim = int(discovery.latent_dim)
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
        self.hidden_dim = int(recurrent_layer_dim)
        self.sequential_explore = False

        self.discovery = discovery
        self.discovery.freeze()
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
        self.skill_embedding = torch.nn.Embedding(self.n_skills, self.skill_dim).to(self.device)
        self.skill_embedding.weight.data.copy_(discovery.skill_embedding.weight.detach())
        self.skill_embedding.weight.requires_grad_(False)
        self.local_encoder = copy.deepcopy(discovery.local_encoder).to(self.device)
        for parameter in self.local_encoder.parameters():
            parameter.requires_grad_(False)
        self.local_encoder.eval()

        self.offline_q_network: Optional[MarlcRNN] = None
        self.offline_mixer: Optional[ConditionedQMixer] = None
        self.optimizer = torch.optim.Adam(
            list(self.q_network.parameters()) + list(self.mixer.parameters()),
            lr=float(learning_rate),
        )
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

        self.signal = ContradictionSignal(
            self.n_skills,
            ema_rate=ema_rate,
            rho_min=rho_min,
            shrinkage_count=shrinkage_count,
        )
        self.skill_weights = torch.ones(self.n_skills, device=self.device)
        self.envelope = envelope or SAGEEnvelope(protection_start=protection_weight)
        self.td_baselines_ready = False
        self.td_baseline_skills = torch.ones(self.n_skills, device=self.device)
        self.episode_counter = 0
        self.last_target_update_episode = 0
        self.training_step_ctr = 0
        self.t_env = 0
        self.eval_execution_embedding: Optional[torch.Tensor] = None

    def _embeddings(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if "execution_embeddings" not in batch:
            raise KeyError("SAGE batches require per-transition execution_embeddings")
        embeddings = batch["execution_embeddings"].float()
        expected = (*batch["obs"].shape[:2], self.skill_dim)
        if tuple(embeddings.shape) != expected:
            raise ValueError(
                f"Execution embeddings have shape {tuple(embeddings.shape)}, expected {expected}"
            )
        return embeddings

    def _forward_qs(
        self,
        batch: Dict[str, torch.Tensor],
        target: bool = False,
        reference: bool = False,
    ) -> torch.Tensor:
        if reference:
            if self.offline_q_network is None:
                raise RuntimeError("The frozen SAGE reference policy is not loaded")
            net = self.offline_q_network
        else:
            net = self.target_q_network if target else self.q_network
        obs = self._augment_obs(batch["obs"], batch["actions"])
        vectors = self._embeddings(batch)
        b, t, n, _ = obs.shape
        obs = torch.cat([obs, vectors.unsqueeze(2).expand(b, t, n, self.skill_dim)], dim=-1)
        return self._unroll(net, obs, self._resets_from_batch(batch))

    def _mix_tot(
        self,
        agent_qs: torch.Tensor,
        states: torch.Tensor,
        embeddings: torch.Tensor,
        *,
        target: bool = False,
        reference: bool = False,
    ) -> torch.Tensor:
        if reference:
            if self.offline_mixer is None:
                raise RuntimeError("The frozen SAGE reference mixer is not loaded")
            mixer = self.offline_mixer
        else:
            mixer = self.target_mixer if target else self.mixer
        return mixer(agent_qs, states, embeddings)

    def _compute_macql_loss(
        self,
        mac_out: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        chosen_qtotals: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        sample_n = self.num_ood_actions
        avail = batch["avail_actions"]
        states = batch["state"]
        embeddings = self._embeddings(batch)[:, :-1]
        bs, ts, n_agents, n_actions = mac_out.shape
        repeat_avail = avail[:, :-1].unsqueeze(0).expand(sample_n, -1, -1, -1, -1)
        chosen_if_avail = torch.gather(
            repeat_avail,
            dim=-1,
            index=torch.randint(
                0, n_actions, (sample_n, bs, ts - 1, n_agents, 1), device=self.device
            ),
        ).min(-2)[0]
        repeat_mac = mac_out[:, :-1].unsqueeze(0).expand(sample_n, -1, -1, -1, -1)
        random_actions = torch.randint(
            0, n_actions, (sample_n, bs, ts - 1, n_agents, 1), device=self.device
        )
        random_q = torch.gather(repeat_mac, dim=-1, index=random_actions).squeeze(-1)
        repeat_state = states[:, :-1].unsqueeze(0).expand(sample_n, -1, -1, -1)
        random_q = random_q.reshape(sample_n * bs, ts - 1, n_agents)
        repeat_state = repeat_state.reshape(sample_n * bs, ts - 1, repeat_state.shape[-1])
        repeat_embeddings = embeddings.unsqueeze(0).expand(sample_n, -1, -1, -1)
        repeat_embeddings = repeat_embeddings.reshape(
            sample_n * bs, ts - 1, self.skill_dim
        )
        random_qtotal = self._mix_tot(random_q, repeat_state, repeat_embeddings).view(
            sample_n, bs, ts - 1, 1
        )
        negative = torch.logsumexp(random_qtotal * chosen_if_avail, dim=0)
        cql_term = (negative - chosen_qtotals[:, :-1]) * mask
        return cql_term.sum() / mask.sum().clamp(min=1e-6)

    def _compute_cfcql_loss(
        self,
        mac_out: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        chosen_qtotals: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        actions = batch["actions"]
        avail = batch["avail_actions"]
        states = batch["state"]
        embeddings = self._embeddings(batch)[:, :-1]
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
            embedding_exp = embeddings.unsqueeze(2).expand(b, t - 1, a, self.skill_dim)
            q_in = agent_q_cf.reshape(b * (t - 1) * a, n)
            s_in = st_exp.reshape(b * (t - 1) * a, st.shape[-1])
            e_in = embedding_exp.reshape(b * (t - 1) * a, self.skill_dim)
            q_tot = self._mix_tot(q_in.unsqueeze(1), s_in.unsqueeze(1), e_in).reshape(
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
        cql_term = (negative_sampling - chosen_qtotals[:, :-1]) * mask
        return cql_term.sum() / mask.sum().clamp(min=1e-6)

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
        logs: Dict[str, float] = {}
        for skill in range(self.n_skills):
            skill_mask = base_mask * (skills == skill)
            if not bool(skill_mask.any()):
                continue
            skill_kl = (kl[:, :-1] * skill_mask).sum() / skill_mask.sum().clamp(min=1.0)
            loss = loss + self.skill_weights[skill] * skill_kl
            logs[f"sage/protection_kl_z{skill}"] = float(skill_kl.detach().item())
        return loss, logs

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
        embeddings = self._embeddings(batch)
        term = terminated[:, :-1].float()
        if term.dim() == 3 and term.shape[2] > 1:
            term = term.max(dim=2, keepdim=True)[0]
        mask = filled[:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1.0 - term[:, :-1])
        td_step_mask = td_step_mask_from_batch(batch, mask, term)

        with torch.no_grad():
            target_mac_out = self._forward_qs(batch, target=True)
        mac_out = self._forward_qs(batch)
        chosen_q = torch.gather(mac_out, 3, actions.long())
        mac_sel = torch.where(avail, mac_out, torch.tensor(-9999999.0, device=self.device))
        max_actions = torch.argmax(mac_sel, dim=3, keepdim=True)
        target_max_q = torch.gather(target_mac_out, 3, max_actions)
        chosen_tot = self._mix_tot(chosen_q, states, embeddings)
        with torch.no_grad():
            target_max_tot = self._mix_tot(target_max_q, states, embeddings, target=True)
            td_targets = build_td_lambda_targets(
                rewards[:, :-1],
                terminated[:, :-1].max(dim=2, keepdim=True)[0],
                mask,
                target_max_tot,
                self.gamma,
                self.td_lambda,
                td_mask=td_step_mask,
            ).detach()
        td_error = 0.5 * (chosen_tot[:, :-1] - td_targets) ** 2
        td_loss = (td_error * td_step_mask).sum() / td_step_mask.sum().clamp(min=1.0)

        cql_w = self.cql_weight if cql_weight is None else float(cql_weight)
        cql_loss = chosen_tot.sum() * 0.0
        if cql_w > 0.0:
            if self.raw_cql:
                cql_loss = self._compute_macql_loss(mac_out, batch, chosen_tot, mask)
            else:
                cql_loss = self._compute_cfcql_loss(mac_out, batch, chosen_tot, mask)
        protection, protection_stats = self._protection_loss(batch, mac_out, mask, offline_bs)
        eta = self.protection_weight if protection_weight is None else float(protection_weight)
        loss = td_loss + cql_w * cql_loss + eta * protection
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
            "sage/td_loss": float(td_loss.detach().item()),
            "cql_loss": float(cql_loss.detach().item()),
            "sage/protection_kl": float(protection.detach().item()),
            "sage/protection_weight": float(eta),
            "sage/offline_fraction": float(offline_bs / max(batch["obs"].shape[0], 1)),
            "grad_norm": float(grad_norm.detach().item()),
            "mean_chosen_q_values": float(chosen_tot.detach().mean().item()),
            **protection_stats,
        }

    @torch.no_grad()
    def insertion_td2(
        self, batch: Dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mac_out = self._forward_qs(batch)
        target_out = self._forward_qs(batch, target=True)
        actions = batch["actions"].long()
        chosen_q = torch.gather(mac_out[:, :-1], 3, actions[:, :-1])
        next_legal = batch["avail_actions"][:, 1:]
        next_actions = target_out[:, 1:].masked_fill(~next_legal, -1e9).argmax(
            dim=3, keepdim=True
        )
        next_q = torch.gather(target_out[:, 1:], 3, next_actions)
        embeddings = self._embeddings(batch)
        chosen_tot = self._mix_tot(
            chosen_q, batch["state"][:, :-1], embeddings[:, :-1]
        )
        next_tot = self._mix_tot(
            next_q, batch["state"][:, 1:], embeddings[:, 1:], target=True
        )
        terminated = batch["terminated"][:, :-1]
        if terminated.dim() == 3 and terminated.shape[2] > 1:
            terminated = terminated.max(dim=2, keepdim=True)[0]
        bootstrap = 1.0 - terminated.float()
        target = batch["reward"][:, :-1] + self.gamma * bootstrap * next_tot
        td2 = (target - chosen_tot).pow(2).squeeze(-1)
        mask = batch["filled"][:, :-1, 0] > 0.5
        return td2, mask, batch["skills"][:, :-1].long()

    @torch.no_grad()
    def calibrate_td_baselines(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        td2, mask, skills = self.insertion_td2(batch)
        values = td2[mask]
        labels = skills[mask]
        if values.numel() == 0:
            raise RuntimeError("Cannot calibrate SAGE on an empty offline batch")
        baselines = []
        logs: Dict[str, float] = {}
        for skill in range(self.n_skills):
            selected = values[labels == skill]
            if selected.numel() == 0:
                raise RuntimeError(f"TD calibration batch has no transitions for skill {skill}")
            baseline = float(selected.mean().item())
            if not np.isfinite(baseline) or baseline <= 1e-12:
                raise RuntimeError(f"Invalid TD baseline for skill {skill}: {baseline}")
            baselines.append(baseline)
            logs[f"sage/td_baseline_z{skill}"] = baseline
        self.td_baseline_skills = torch.tensor(baselines, device=self.device)
        self.signal.set_baselines(np.asarray(baselines))
        self.td_baselines_ready = True
        return logs

    def record_insertions(self, skills: torch.Tensor, td2: torch.Tensor) -> int:
        return int(
            self.signal.insert(
                skills.detach().cpu().numpy(), td2.detach().cpu().numpy()
            )
        )

    def update_decision_weights(self) -> Dict[str, float]:
        self.signal.update_weights()
        self.skill_weights = torch.tensor(
            self.signal.weights, dtype=torch.float32, device=self.device
        )
        logs = {
            "sage/sigma_mean": float(self.signal.sigma.mean()),
            "sage/skill_weight_mean": float(self.signal.weights.mean()),
            "sage/skill_weight_min": float(self.signal.weights.min()),
            "sage/contradiction_denominator": float(self.signal.denominator),
        }
        for skill in range(self.n_skills):
            logs[f"sage/sigma_z{skill}"] = float(self.signal.sigma[skill])
            logs[f"sage/skill_weight_z{skill}"] = float(self.signal.weights[skill])
            logs[f"sage/insertion_count_z{skill}"] = float(self.signal.counts[skill])
        return logs

    def reset_online_state(self) -> None:
        if not self.td_baselines_ready:
            raise RuntimeError("SAGE online requires calibrated offline TD baselines")
        self.signal.reset()
        self.skill_weights = torch.ones(self.n_skills, device=self.device)
        self.envelope.reset()

    def freeze_reference(self) -> None:
        self.offline_q_network = copy.deepcopy(self.q_network).to(self.device)
        self.offline_mixer = copy.deepcopy(self.mixer).to(self.device)
        for network in (self.offline_q_network, self.offline_mixer):
            network.eval()
            for parameter in network.parameters():
                parameter.requires_grad_(False)

    def describe(self) -> Dict[str, float]:
        logs = {
            "sage/sigma_mean": float(self.signal.sigma.mean()),
            "sage/skill_weight_mean": float(self.signal.weights.mean()),
            "sage/skill_weight_min": float(self.signal.weights.min()),
            "sage/contradiction_denominator": float(self.signal.denominator),
            "sage/envelope_gain": float(self.envelope.gain),
            "sage/eval_delta": float(self.envelope.last_delta),
        }
        for skill in range(self.n_skills):
            logs[f"sage/sigma_z{skill}"] = float(self.signal.sigma[skill])
            logs[f"sage/skill_weight_z{skill}"] = float(self.signal.weights[skill])
        return logs

    def state_dicts(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "local_encoder": self.local_encoder.state_dict(),
            "skill_embeddings": self.skill_embedding.weight.detach().cpu(),
            "sage_contradiction": self.signal.state_dict(),
            "sage_envelope": self.envelope.state_dict(),
            "sage_td_baselines_ready": bool(self.td_baselines_ready),
            "sage_td_baseline_skills": self.td_baseline_skills.detach().cpu(),
        }
        if self.offline_q_network is not None:
            payload["offline_q_network"] = self.offline_q_network.state_dict()
        if self.offline_mixer is not None:
            payload["offline_mixer"] = self.offline_mixer.state_dict()
        return payload

    def load_offline_state(self, payload: Dict[str, Any]) -> None:
        if "local_encoder" in payload:
            self.local_encoder.load_state_dict(payload["local_encoder"])
        if "skill_embeddings" in payload:
            self.skill_embedding.weight.data.copy_(payload["skill_embeddings"].to(self.device))
        if "offline_q_network" in payload or "offline_mixer" in payload:
            self.freeze_reference()
            if "offline_q_network" in payload:
                self.offline_q_network.load_state_dict(payload["offline_q_network"])
            if "offline_mixer" in payload:
                self.offline_mixer.load_state_dict(payload["offline_mixer"])
        if "sage_td_baseline_skills" in payload:
            self.td_baseline_skills = payload["sage_td_baseline_skills"].to(self.device)
        self.td_baselines_ready = bool(payload.get("sage_td_baselines_ready", False))
        if "sage_contradiction" in payload:
            self.signal.load_state_dict(payload["sage_contradiction"])
            self.skill_weights = torch.tensor(
                self.signal.weights, dtype=torch.float32, device=self.device
            )
        if "sage_envelope" in payload:
            self.envelope.load_state_dict(payload["sage_envelope"])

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
        self.eval_execution_embedding = None

    def _execution_condition(
        self,
        observations: Dict[str, np.ndarray],
        last_actions: Dict[str, Optional[int]],
        local_rnn: Dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        agents = sorted(observations.keys())
        local_probs = []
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
            local_probs.append(F.softmax(logits.float(), dim=-1))
            augmented.append(obs_in)
        joint_probs = torch.stack(local_probs).mean(dim=0)
        embedding = joint_probs @ self.skill_embedding.weight
        return embedding, augmented

    @torch.no_grad()
    def execution_embedding(
        self, observations: Dict[str, np.ndarray], state: Dict[str, Any]
    ) -> np.ndarray:
        embedding, _ = self._execution_condition(
            observations, state["last"], state["local_rnn"]
        )
        state["execution_embedding"] = embedding[0].detach().cpu().numpy()
        return state["execution_embedding"]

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
        skill_vector, augmented = self._execution_condition(
            observations, last_actions, local_rnn
        )
        self.eval_execution_embedding = skill_vector.detach()
        if state is not None:
            state["execution_embedding"] = skill_vector[0].detach().cpu().numpy()
        epsilon_dec = 0.0 if eps <= 0.0 else eps / self.n_agents
        sequential = bool(self.sequential_explore) and eps > 0.0
        explorer = int(np.random.randint(self.n_agents)) if sequential else -1
        actions = {}
        chosen_q = []
        explored = []
        for i, (agent, obs_in) in enumerate(zip(agents, augmented)):
            conditioned = torch.cat([obs_in, skill_vector], dim=-1)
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
            trace["n_disagree"] = 0
            trace["n_agents"] = len(agents)
            if env_state is not None:
                qs = torch.tensor(chosen_q, device=self.device).view(1, 1, self.n_agents)
                global_state = torch.as_tensor(
                    env_state, dtype=torch.float32, device=self.device
                ).view(1, 1, -1)
                trace["q_tot"] = float(
                    self._mix_tot(qs, global_state, skill_vector.unsqueeze(1)).item()
                )
        if state is not None:
            state["explored"] = explored
        return actions

    @torch.no_grad()
    def mix_agent_qs(
        self,
        agent_qs: list[float],
        state: np.ndarray,
        *,
        offline: bool = False,
        execution_embedding: Optional[np.ndarray] = None,
    ) -> float:
        qs = torch.tensor(agent_qs, dtype=torch.float32, device=self.device).view(1, 1, -1)
        global_state = torch.as_tensor(state, dtype=torch.float32, device=self.device).view(1, 1, -1)
        if execution_embedding is not None:
            embedding = torch.as_tensor(
                execution_embedding, dtype=torch.float32, device=self.device
            ).view(1, 1, -1)
        elif self.eval_execution_embedding is not None:
            embedding = self.eval_execution_embedding.unsqueeze(1)
        else:
            raise RuntimeError("No SAGE execution embedding is available for Q_tot")
        return float(self._mix_tot(qs, global_state, embedding, reference=offline).item())
