"""SAGE simplification variants.

decouple: plain decentralized QMIX base, offline global-encoder skill labels,
insertion TD contradiction weights, skill-weighted replay and the original
envelope (execution conditioning removed).

teammate: plain QMIX base, no discovery and no TD statistics; the offline KL
protection is gated per transition and agent by how far the current teammates
have moved from the offline reference policy.
"""

from __future__ import annotations

import atexit
import copy
import os
from collections import deque
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from ovmse.cql import CQLLossMixin
from ovmse.targets import build_td_lambda_targets
from qmix.core import QMIXBase
from qmix.networks import MarlcRNN, QMixer
from qmix.prior_mix import PriorMixStats
from sage.contradiction import ContradictionSignal
from sage.envelope import SAGEEnvelope
from sage.runner import (
    _envelope,
    _insert_episodes,
    _log_params,
    _prepare_discovery,
    _replay_mass,
    _sample_uniform_offline,
    _seed,
)
from data.vault_dataset import EpisodeDataset, print_dataset_stats
from qmix.joint_explore import (
    BoundaryExploreSettings,
    DATop2Settings,
    JointExploreSettings,
    JointExploreStats,
)
from training.evaluation import evaluate
from training.factory import load_vault_dataset, make_env, make_logger
from training.rollout import collect_parallel, merge_offline_online, stack_episodes
from utils.checkpoint import (
    load_qmix_checkpoint,
    load_resume_state,
    save_qmix_checkpoint,
    save_resume_state,
)
from utils.paths import resolve_path


class _PlainBase(QMIXBase, CQLLossMixin):
    """Unconditioned QMIX with the SAGE TD-lambda training step."""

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
        raw_cql: bool = False,
        moderate_lambda: bool = True,
        cql_weight: float = 50.0,
        num_ood_actions: int = 100,
        softmax_temp: float = 0.5,
        alpha: float = 1.0,
        protection_weight: float = 0.1,
        sequential_explore: bool = False,
        explore_mode: str = "uniform",
        explore_top_k: int = 0,
        explore_exclude_greedy: bool = False,
        prior_mix_beta_start: float = 0.5,
        prior_mix_beta_end: float = 0.0,
        prior_mix_beta_decay_fraction: float = 1.0,
        prior_mix_alpha_exp: float = 1.0,
        prior_mix_alpha_ref: Optional[float] = None,
        prior_mix_w_base: float = 0.3,
        prior_mix_use_entropy: bool = False,
        prior_mix_q_norm: str = "none",
        prior_mix_gate_normalize: str = "none",
        joint_top_k: int = 2,
        joint_max_candidates: int = 512,
        joint_candidate_mode: str = "topk_product",
        joint_perturb_samples: int = 16,
        joint_temperature: float = 1.0,
        joint_score_norm: str = "zscore",
        joint_unc_mode: str = "disagree",
        joint_unc_beta: float = 0.5,
        joint_ref_temperature: float = 1.0,
        joint_exclude_greedy: bool = True,
        joint_q_weight: float = 1.0,
        joint_random_within_count: bool = False,
        joint_state_independent_count: bool = False,
        joint_count_schedule: Optional[Any] = None,
        boundary_top_k: int = 3,
        boundary_max_agents: int = 2,
        boundary_count_probs: Optional[Any] = None,
        boundary_beta: float = 1.0,
        da_top2_metric: str = "norm_entropy",
        da_top2_temp: float = 1.0,
        da_top2_floor: float = 0.05,
        da_top2_gamma: float = 1.0,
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
        self.raw_cql = bool(raw_cql)
        self.moderate_lambda = bool(moderate_lambda)
        self.cql_weight = float(cql_weight)
        self.num_ood_actions = int(num_ood_actions)
        self.softmax_temp = float(softmax_temp)
        self.alpha = float(alpha)
        self.protection_weight = float(protection_weight)
        self.hidden_dim = int(recurrent_layer_dim)
        self.sequential_explore = bool(sequential_explore)

        obs_in = self.obs_dim + self.n_actions
        if self.add_agent_id_to_obs:
            obs_in += self.n_agents
        self.q_network = MarlcRNN(obs_in, self.hidden_dim, self.n_actions).to(self.device)
        self.target_q_network = copy.deepcopy(self.q_network).to(self.device)
        self.mixer = QMixer(
            self.n_agents, self.state_dim, mixer_embed_dim, mixer_hyper_dim
        ).to(self.device)
        self.target_mixer = copy.deepcopy(self.mixer).to(self.device)
        self.offline_q_network: Optional[MarlcRNN] = None
        self.offline_mixer: Optional[QMixer] = None
        self.optimizer = torch.optim.Adam(
            list(self.q_network.parameters()) + list(self.mixer.parameters()),
            lr=float(learning_rate),
        )
        self.behaviour_network = None
        self.behaviour_optimizer = None
        self._behaviour_trained = False
        self.episode_counter = 0
        self.last_target_update_episode = 0
        self.training_step_ctr = 0
        self.t_env = 0

        # Prior-guided exploration.  explore_mode="uniform" keeps the original
        # uniform-over-legal-actions epsilon rule; "prior_mix" replaces it with
        # a mixture of the trained policy and the frozen offline reference.
        self.explore_mode = str(explore_mode)
        # explore_top_k = 0 keeps the uniform-over-legal-actions draw; a
        # positive value restricts the per-agent draw to the k legal actions
        # with the highest Q value.
        self.explore_top_k = int(explore_top_k)
        # When true the per-agent draw drops the greedy action from the
        # candidate list, so an exploratory step always changes the action.
        self.explore_exclude_greedy = bool(explore_exclude_greedy)
        self.prior_mix_beta_start = float(prior_mix_beta_start)
        self.prior_mix_beta_end = float(prior_mix_beta_end)
        self.prior_mix_beta_decay_fraction = float(prior_mix_beta_decay_fraction)
        self.prior_mix_alpha_exp = float(prior_mix_alpha_exp)
        # The reference temperature defaults to the temperature the global KL
        # protection uses, so the exploration prior and the protection term
        # describe the same reference policy.
        self.prior_mix_alpha_ref = float(
            self.alpha if prior_mix_alpha_ref is None else prior_mix_alpha_ref
        )
        self.prior_mix_w_base = float(prior_mix_w_base)
        self.prior_mix_use_entropy = bool(prior_mix_use_entropy)
        self.prior_mix_q_norm = str(prior_mix_q_norm)
        self.prior_mix_gate_normalize = str(prior_mix_gate_normalize)
        self.prior_mix_beta_horizon = 0.0
        self.prior_mix_stats = PriorMixStats()

        # Joint-action directed exploration.  The candidate set of the joint
        # action space, its Q_tot scores and the uncertainty bonus are
        # configured by the sage block; the settings are read by the
        # "joint" exploration mode of qmix/policy.py.
        self.joint_settings = JointExploreSettings(
            top_k=int(joint_top_k),
            max_candidates=int(joint_max_candidates),
            candidate_mode=str(joint_candidate_mode),
            perturb_samples=int(joint_perturb_samples),
            temperature=float(joint_temperature),
            score_norm=str(joint_score_norm),
            unc_mode=str(joint_unc_mode),
            unc_beta=float(joint_unc_beta),
            ref_temperature=float(joint_ref_temperature),
            exclude_greedy=bool(joint_exclude_greedy),
            q_weight=float(joint_q_weight),
            random_within_count=bool(joint_random_within_count),
            state_independent_count=bool(joint_state_independent_count),
            count_schedule=joint_count_schedule,
        )
        self.joint_explore_stats = JointExploreStats()
        # KL-support-boundary de-teacherized joint exploration settings, read
        # by the "boundary_joint" mode of qmix/policy.py.
        self.boundary_settings = BoundaryExploreSettings(
            top_k=int(boundary_top_k),
            max_agents=int(boundary_max_agents),
            count_probs=boundary_count_probs,
            beta=float(boundary_beta),
        )
        # Decision-aware independent Top-2 exploration settings, read by the
        # "da_indep_top2" mode of qmix/policy.py.
        self.da_top2_settings = DATop2Settings(
            metric=str(da_top2_metric),
            temperature=float(da_top2_temp),
            floor=float(da_top2_floor),
            gamma=float(da_top2_gamma),
        )
        self.da_top2_stats = JointExploreStats("da_top2")
        # Statistics of the per-agent rule, so the uniform and the top-k arms
        # record the same quantities as the joint arm.
        self.agent_explore_stats = JointExploreStats("agent")

    def describe(self) -> Dict[str, float]:
        """Numbers the online loop writes next to every evaluation row."""
        out = dict(self.prior_mix_stats.report())
        out.update(self.joint_explore_stats.report())
        out.update(self.agent_explore_stats.report())
        out.update(self.da_top2_stats.report())
        pairing = getattr(self, "pairing_stats", None)
        if pairing is not None:
            out.update(pairing.report())
        return out

    def freeze_reference(self) -> None:
        self.offline_q_network = copy.deepcopy(self.q_network).to(self.device)
        self.offline_mixer = copy.deepcopy(self.mixer).to(self.device)
        for network in (self.offline_q_network, self.offline_mixer):
            network.eval()
            for parameter in network.parameters():
                parameter.requires_grad_(False)

    def _reference_out(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.offline_q_network is None:
            raise RuntimeError("The frozen offline reference network is not loaded")
        with torch.no_grad():
            return self._unroll(
                self.offline_q_network,
                self._augment_obs(batch["obs"], batch["actions"]),
                self._resets_from_batch(batch),
            )

    def _protection_loss(
        self,
        batch: Dict[str, torch.Tensor],
        mac_out: torch.Tensor,
        mask: torch.Tensor,
        offline_bs: int,
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        raise NotImplementedError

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
        chosen_tot = self.mixer(chosen_q, states)
        with torch.no_grad():
            target_max_tot = self.target_mixer(target_max_q, states)
            td_targets = build_td_lambda_targets(
                rewards[:, :-1],
                terminated[:, :-1].max(dim=2, keepdim=True)[0],
                mask,
                target_max_tot,
                self.gamma,
                self.td_lambda,
            ).detach()
        signed_td = chosen_tot[:, :-1] - td_targets
        td_error = 0.5 * signed_td ** 2
        td_loss = (td_error * mask).sum() / mask.sum().clamp(min=1.0)
        td_stats = {}
        if getattr(self, "instrument_td", False):
            from sage.se_probe import td_error_stats
            td_stats = td_error_stats(signed_td.detach(), mask, offline_bs)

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
            **td_stats,
        }


class DecoupledSAGELearner(_PlainBase):
    """Direction 1: skill partitions and contradiction weights on a plain base."""

    def __init__(self, *, discovery, ema_rate: float = 0.1, rho_min: float = 0.01,
                 shrinkage_count: int = 1000, envelope: Optional[SAGEEnvelope] = None,
                 weight_mode: str = "real", shuffle_seed: int = 0,
                 **kwargs: Any):
        super().__init__(**kwargs)
        if weight_mode not in ("real", "uniform", "shuffle"):
            raise ValueError(f"Unknown SAGE weight_mode: {weight_mode}")
        self.weight_mode = weight_mode
        self.shuffle_seed = int(shuffle_seed)
        self.discovery = discovery
        self.discovery.freeze()
        self.n_skills = int(discovery.n_skills)
        self.weight_permutation = torch.as_tensor(
            np.random.default_rng(self.shuffle_seed).permutation(self.n_skills),
            dtype=torch.long,
        )
        self.signal = ContradictionSignal(
            self.n_skills,
            ema_rate=ema_rate,
            rho_min=rho_min,
            shrinkage_count=shrinkage_count,
        )
        self.skill_weights = torch.ones(self.n_skills, device=self.device)
        self.envelope = envelope or SAGEEnvelope(protection_start=self.protection_weight)
        self.td_baselines_ready = False
        self.td_baseline_skills = torch.ones(self.n_skills, device=self.device)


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
        reference_out = self._reference_out(batch)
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
        present_ids: list[int] = []
        present_kls: list[torch.Tensor] = []
        for skill in range(self.n_skills):
            skill_mask = base_mask * (skills == skill)
            if not bool(skill_mask.any()):
                continue
            skill_kl = (kl[:, :-1] * skill_mask).sum() / skill_mask.sum().clamp(min=1.0)
            logs[f"sage/protection_kl_z{skill}"] = float(skill_kl.detach().item())
            if self.weight_mode == "real":
                loss = loss + self.skill_weights[skill] * skill_kl
            else:
                present_ids.append(skill)
                present_kls.append(skill_kl)
        if present_kls:
            kl_vec = torch.stack(present_kls)
            ids = torch.as_tensor(present_ids, device=self.device)
            real_w = self.skill_weights.index_select(0, ids)
            if self.weight_mode == "uniform":
                used_w = torch.ones_like(real_w)
            else:
                perm = self.weight_permutation.to(self.device)
                used_w = self.skill_weights.index_select(0, perm.index_select(0, ids))
            real_sum = (real_w * kl_vec).sum()
            used_sum = (used_w * kl_vec).sum()
            # detached rescale keeps total protection strength equal to the real
            # arm batch-by-batch; only the distribution across skills differs
            scale = (real_sum / used_sum.clamp(min=1e-12)).detach()
            loss = scale * used_sum
            logs["sage/weight_scale"] = float(scale.item())
            logs["sage/weight_used_mean"] = float(used_w.mean().item())
            logs["sage/weight_used_min"] = float(used_w.min().item())
        return loss, logs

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
        chosen_tot = self.mixer(chosen_q, batch["state"][:, :-1])
        next_tot = self.target_mixer(next_q, batch["state"][:, 1:])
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
            self.signal.insert(skills.detach().cpu().numpy(), td2.detach().cpu().numpy())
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
            raise RuntimeError("Decoupled SAGE online requires calibrated offline TD baselines")
        self.signal.reset()
        self.skill_weights = torch.ones(self.n_skills, device=self.device)
        self.envelope.reset()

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
        logs.update(super().describe())
        return logs

    def state_dicts(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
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


class TeammateGateLearner(_PlainBase):
    """Direction 3: per-transition teammate-consistency gate on the offline KL."""

    def __init__(self, *, gate_beta: float = 1.0, **kwargs: Any):
        super().__init__(**kwargs)
        self.gate_beta = float(gate_beta)
        self._last_gate_stats: Dict[str, float] = {}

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
        avail = batch["avail_actions"][:, :-1]
        reference_out = self._reference_out(batch)[:, :-1]
        with torch.no_grad():
            target_out = self._forward_qs(batch, target=True)[:, :-1]
            reference_log = F.log_softmax(
                reference_out.masked_fill(~avail, -1e9).float() / self.alpha, dim=-1
            )
            target_log = F.log_softmax(
                target_out.masked_fill(~avail, -1e9).float() / self.alpha, dim=-1
            )
            reference_prob = reference_log.exp()
            teammate_kl = (reference_prob * (reference_log - target_log)).sum(dim=-1)
            agent_valid = avail.any(dim=-1).float()
            valid_kl = teammate_kl * agent_valid
            total = valid_kl.sum(dim=-1, keepdim=True)
            count = agent_valid.sum(dim=-1, keepdim=True)
            others_mean = (total - valid_kl) / (count - agent_valid).clamp(min=1.0)
            gate = torch.exp(-self.gate_beta * others_mean)
        current_log = F.log_softmax(
            mac_out[:, :-1].masked_fill(~avail, -1e9).float() / self.alpha, dim=-1
        )
        kl_self = (reference_prob * (reference_log - current_log)).sum(dim=-1)
        offline_rows = torch.zeros(batch["obs"].shape[0], device=self.device)
        offline_rows[:offline_bs] = 1.0
        weight = mask[..., 0].unsqueeze(-1) * offline_rows.view(-1, 1, 1) * agent_valid
        denom = weight.sum().clamp(min=1.0)
        loss = (gate * kl_self * weight).sum() / denom
        with torch.no_grad():
            stats = {
                "sage/gate_mean": float((gate * weight).sum().item() / denom.item()),
                "sage/gate_min": float(gate[weight > 0.5].min().item())
                if bool((weight > 0.5).any())
                else 1.0,
                "sage/teammate_kl_mean": float((valid_kl * weight).sum().item() / denom.item()),
                "sage/protection_kl_raw": float((kl_self * weight).sum().item() / denom.item()),
            }
        self._last_gate_stats = stats
        return loss, stats

    def describe(self) -> Dict[str, float]:
        stats = dict(self._last_gate_stats)
        stats.update(super().describe())
        return stats


def _offline_trajectory_weights(
    dataset: EpisodeDataset,
    *,
    gamma: float,
    beta: float,
    min_w: float,
    max_w: float,
    device: torch.device,
) -> torch.Tensor:
    """Trajectory-level Quality-Aware Forward KL weights.

    G_tau is the discounted initial return of each offline trajectory.  The
    exponential weights are clipped to [min_w, max_w] and normalised so that
    their mean over the full dataset is 1.
    """
    reward = dataset.reward[..., 0].float()
    filled = dataset.filled[..., 0].float()
    horizon = int(reward.shape[1])
    discounts = torch.pow(
        torch.tensor(float(gamma), dtype=torch.float32, device=reward.device),
        torch.arange(horizon, dtype=torch.float32, device=reward.device),
    )
    returns = (reward * filled * discounts).sum(dim=1)
    mu = returns.mean()
    sigma = (
        returns.std(unbiased=False)
        if int(returns.numel()) > 1
        else torch.zeros_like(mu)
    )
    centred = (returns - mu) / (
        float(beta) * torch.clamp(sigma, min=1e-6)
    )
    weights = torch.exp(centred).clamp(min=float(min_w), max=float(max_w))
    weights = weights / weights.mean().clamp(min=1e-12)
    return weights.to(device=device, dtype=torch.float32)


class GlobalKLLearner(_PlainBase):
    """Skill-free CFCQL base with a global offline-KL protection.

    No discovery, no skill replay, no contradiction signal. The protection is a
    single masked mean of the reference KL over all offline transitions; kl_mode
    "none" disables it entirely.  With kl_quality_weight=True the offline
    transitions are weighted by their trajectory return weight.
    """

    def __init__(
        self,
        *,
        kl_mode: str = "global",
        reference_mode: str = "teacher",
        kl_quality_weight: bool = False,
        kl_quality_beta: float = 1.0,
        kl_quality_min_w: float = 0.1,
        kl_quality_max_w: float = 3.0,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        if kl_mode not in ("global", "none"):
            raise ValueError(f"Unknown GlobalKLLearner kl_mode: {kl_mode}")
        if reference_mode not in ("teacher", "uniform"):
            raise ValueError(f"Unknown GlobalKLLearner reference_mode: {reference_mode}")
        self.kl_mode = kl_mode
        # "teacher" is the frozen offline network; "uniform" spreads the
        # reference mass evenly over the legal actions of each agent.
        self.reference_mode = reference_mode
        self.kl_quality_weight = bool(kl_quality_weight)
        self.kl_quality_beta = float(kl_quality_beta)
        self.kl_quality_min_w = float(kl_quality_min_w)
        self.kl_quality_max_w = float(kl_quality_max_w)
        self.offline_trajectory_weights: Optional[torch.Tensor] = None
        self._last_protection_stats: Dict[str, float] = {}

    def _protection_loss(
        self,
        batch: Dict[str, torch.Tensor],
        mac_out: torch.Tensor,
        mask: torch.Tensor,
        offline_bs: int,
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        zero = mac_out.sum() * 0.0
        if self.kl_mode == "none" or offline_bs <= 0:
            self._last_protection_stats = {}
            return zero, {}
        avail = batch["avail_actions"]
        current_log = F.log_softmax(
            mac_out.masked_fill(~avail, -1e9).float() / self.alpha, dim=-1
        )
        if self.reference_mode == "uniform":
            counts = avail.sum(dim=-1, keepdim=True).clamp(min=1).float()
            reference_prob = avail.float() / counts
            reference_log = reference_prob.clamp_min(1e-12).log()
        else:
            if self.offline_q_network is None:
                self._last_protection_stats = {}
                return zero, {}
            reference_out = self._reference_out(batch)
            reference_log = F.log_softmax(
                reference_out.masked_fill(~avail, -1e9).float() / self.alpha, dim=-1
            )
            reference_prob = reference_log.exp()
        kl = (reference_prob * (reference_log - current_log)).sum(dim=-1).sum(dim=-1)
        offline_rows = torch.zeros(batch["obs"].shape[0], device=self.device)
        offline_rows[:offline_bs] = 1.0
        base_mask = mask[..., 0] * offline_rows.unsqueeze(1)
        offline_weight = batch.get("offline_weight")
        if self.kl_quality_weight and offline_weight is not None:
            w = offline_weight.to(device=kl.device, dtype=kl.dtype).view(-1, 1)
            loss = (kl[:, :-1] * base_mask * w).sum() / base_mask.sum().clamp(
                min=1.0
            )
            weight_cpu = offline_weight.detach().float()
            stats = {
                "sage/protection_kl_global": float(loss.detach().item()),
                "sage/qfkl_weight_mean": float(weight_cpu.mean().item()),
                "sage/qfkl_weight_std": float(
                    weight_cpu.std(unbiased=False).item()
                ),
            }
        else:
            loss = (kl[:, :-1] * base_mask).sum() / base_mask.sum().clamp(min=1.0)
            stats = {"sage/protection_kl_global": float(loss.detach().item())}
        self._last_protection_stats = stats
        return loss, stats

    def describe(self) -> Dict[str, float]:
        stats = dict(self._last_protection_stats)
        stats.update(super().describe())
        return stats

    def state_dicts(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        if self.offline_q_network is not None:
            payload["offline_q_network"] = self.offline_q_network.state_dict()
        if self.offline_mixer is not None:
            payload["offline_mixer"] = self.offline_mixer.state_dict()
        return payload

    def load_offline_state(self, payload: Dict[str, Any]) -> None:
        if "offline_q_network" in payload or "offline_mixer" in payload:
            self.freeze_reference()
            if "offline_q_network" in payload:
                self.offline_q_network.load_state_dict(payload["offline_q_network"])
            if "offline_mixer" in payload:
                self.offline_mixer.load_state_dict(payload["offline_mixer"])


def _attach_pairing(learner, cfg: Dict[str, Any], dataset) -> None:
    """Give the learner the frozen offline pairing rule when it explores with it."""
    block = cfg.get("sage") or {}
    mode = str(block.get("explore_mode", "uniform"))
    if not mode.startswith("pairing"):
        return
    from qmix.policy import PairingStats
    from scripts.pairing_rule import PairingRule

    rule, info = PairingRule.from_dataset(
        dataset,
        split="design",
        test_frac=float(block.get("pairing_test_frac", 0.2)),
        k=int(block.get("pairing_k", 32)),
        min_neighbors=int(block.get("pairing_min_neighbors", 8)),
        min_support=int(block.get("pairing_min_support", 4)),
        margin=int(block.get("pairing_margin", 1)),
    )
    pair = block.get("pairing_agents", [0, 1])
    learner.pairing_rule = rule
    learner.pairing_agents = (int(pair[0]), int(pair[1]))
    learner.pairing_interval = int(block.get("pairing_interval", 10))
    learner.pairing_stats = PairingStats()
    print(
        f"[sage-pairing] mode={mode} agents={learner.pairing_agents} "
        f"interval={learner.pairing_interval} rule={info}",
        flush=True,
    )


def _variant_learner(
    cfg: Dict[str, Any],
    dataset: EpisodeDataset,
    variant: str,
    discovery=None,
) -> _PlainBase:
    system = cfg["system"]
    block = cfg.get("sage") or {}
    stats = dataset.stats
    common = dict(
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
        raw_cql=bool(system.get("raw_cql", False)),
        moderate_lambda=bool(system.get("moderate_lambda", True)),
        cql_weight=float(system.get("cql_weight", 50.0)),
        num_ood_actions=int(system.get("num_ood_actions", 100)),
        softmax_temp=float(system.get("softmax_temp", 0.5)),
        alpha=float(block.get("alpha", 1.0)),
        protection_weight=float(block.get("protection_weight_start", 0.1)),
        sequential_explore=bool(block.get("sequential_explore", False)),
        explore_mode=str(block.get("explore_mode", "uniform")),
        explore_top_k=int(block.get("explore_top_k", 0)),
        explore_exclude_greedy=bool(block.get("explore_exclude_greedy", False)),
        prior_mix_beta_start=float(block.get("prior_mix_beta_start", 0.5)),
        prior_mix_beta_end=float(block.get("prior_mix_beta_end", 0.0)),
        prior_mix_beta_decay_fraction=float(
            block.get("prior_mix_beta_decay_fraction", 1.0)
        ),
        prior_mix_alpha_exp=float(
            block.get("prior_mix_alpha_exp", block.get("alpha", 1.0))
        ),
        prior_mix_alpha_ref=(
            float(block["prior_mix_alpha_ref"])
            if block.get("prior_mix_alpha_ref") is not None
            else None
        ),
        prior_mix_w_base=float(block.get("prior_mix_w_base", 0.3)),
        prior_mix_use_entropy=bool(block.get("prior_mix_use_entropy", False)),
        prior_mix_q_norm=str(block.get("prior_mix_q_norm", "none")),
        prior_mix_gate_normalize=str(
            block.get("prior_mix_gate_normalize", "none")
        ),
        joint_top_k=int(block.get("joint_top_k", 2)),
        joint_max_candidates=int(block.get("joint_max_candidates", 512)),
        joint_candidate_mode=str(block.get("joint_candidate_mode", "topk_product")),
        joint_perturb_samples=int(block.get("joint_perturb_samples", 16)),
        joint_temperature=float(block.get("joint_temperature", 1.0)),
        joint_score_norm=str(block.get("joint_score_norm", "zscore")),
        joint_unc_mode=str(block.get("joint_unc_mode", "disagree")),
        joint_unc_beta=float(block.get("joint_unc_beta", 0.5)),
        joint_ref_temperature=float(block.get("joint_ref_temperature", 1.0)),
        joint_exclude_greedy=bool(block.get("joint_exclude_greedy", True)),
        joint_q_weight=float(block.get("joint_q_weight", 1.0)),
        joint_random_within_count=bool(
            block.get("joint_random_within_count", False)
        ),
        joint_state_independent_count=bool(
            block.get("joint_state_independent_count", False)
        ),
        joint_count_schedule=block.get("joint_count_schedule"),
        boundary_top_k=int(block.get("boundary_top_k", 3)),
        boundary_max_agents=int(block.get("boundary_max_agents", 2)),
        boundary_count_probs=block.get("boundary_count_probs"),
        boundary_beta=float(block.get("boundary_beta", 1.0)),
        da_top2_metric=str(block.get("da_top2_metric", "norm_entropy")),
        da_top2_temp=float(block.get("da_top2_temp", 1.0)),
        da_top2_floor=float(block.get("da_top2_floor", 0.05)),
        da_top2_gamma=float(block.get("da_top2_gamma", 1.0)),
        device=str(system.get("device", "cuda")),
    )
    if variant == "decouple":
        learner = DecoupledSAGELearner(
            discovery=discovery,
            ema_rate=float(block.get("ema_rate", 0.1)),
            rho_min=float(block.get("rho_min", 0.01)),
            shrinkage_count=int(block.get("shrinkage_count", 1000)),
            envelope=_envelope(block),
            weight_mode=str(block.get("weight_mode", "real")),
            shuffle_seed=int(block.get("shuffle_seed", int(cfg.get("seed", 0)) + 1000)),
            **common,
        )
    elif variant == "teammate":
        learner = TeammateGateLearner(
            gate_beta=float(block.get("gate_beta", 1.0)),
            **common,
        )
    elif variant == "globalkl":
        learner = GlobalKLLearner(
            kl_mode=str(block.get("kl_mode", "global")),
            reference_mode=str(block.get("reference_mode", "teacher")),
            kl_quality_weight=bool(block.get("kl_quality_weight", False)),
            kl_quality_beta=float(block.get("kl_quality_beta", 1.0)),
            kl_quality_min_w=float(block.get("kl_quality_min_w", 0.1)),
            kl_quality_max_w=float(block.get("kl_quality_max_w", 3.0)),
            **common,
        )
        if learner.kl_quality_weight and learner.kl_mode != "none":
            learner.offline_trajectory_weights = _offline_trajectory_weights(
                dataset,
                gamma=learner.gamma,
                beta=learner.kl_quality_beta,
                min_w=learner.kl_quality_min_w,
                max_w=learner.kl_quality_max_w,
                device=learner.device,
            )
            w = learner.offline_trajectory_weights
            print(
                f"[sage-globalkl] QFKL weights: beta={learner.kl_quality_beta} "
                f"min_w={learner.kl_quality_min_w} "
                f"max_w={learner.kl_quality_max_w} "
                f"mean={float(w.mean().item()):.4f} "
                f"std={float(w.std(unbiased=False).item()):.4f} "
                f"min={float(w.min().item()):.4f} "
                f"max={float(w.max().item()):.4f}",
                flush=True,
            )
    else:
        raise ValueError(f"Unknown SAGE variant: {variant}")
    _attach_pairing(learner, cfg, dataset)
    return learner


def run_variant_online(cfg: Dict[str, Any], variant: str) -> None:
    if variant not in ("decouple", "teammate", "globalkl"):
        raise ValueError(f"Unknown SAGE variant: {variant}")
    _seed(int(cfg["seed"]))
    dataset = load_vault_dataset(cfg)
    print_dataset_stats(dataset, label=f"sage_{variant}_offline_vault")
    logger = make_logger(cfg)
    discovery = None
    replay = None
    if variant == "decouple":
        discovery, replay = _prepare_discovery(cfg, dataset, logger)
    _log_params(cfg, logger, dataset, replay, phase=f"sage_{variant}_params_online")
    learner = _variant_learner(cfg, dataset, variant, discovery)
    checkpoint = str(resolve_path(cfg.get("checkpoint_path")))
    load_qmix_checkpoint(checkpoint, learner, load_optimizer=False)
    learner.target_q_network.load_state_dict(learner.q_network.state_dict())
    learner.target_mixer.load_state_dict(learner.mixer.state_dict())
    if learner.offline_q_network is None or learner.offline_mixer is None:
        learner.freeze_reference()
    online_cql = float(cfg["system"].get("online_cql_weight", 0.0))
    if online_cql > 0.0:
        raise ValueError("SAGE variants require online_cql_weight=0 (no behaviour prior)")

    block = cfg.get("sage") or {}
    rho_min = float(block.get("rho_min", 0.01))
    signal_interval = int(block.get("signal_interval", 100))
    batch_size = int(cfg.get("batch_size", 128))
    batch_size_run = int(cfg.get("batch_size_run", 1))
    envs = [make_env(cfg, seed=int(cfg["seed"]) + i) for i in range(batch_size_run)]
    eval_env_seed = int(cfg.get("eval_env_seed", 0) or 0)
    eval_env = make_env(cfg, seed=eval_env_seed) if eval_env_seed > 0 else envs[0]
    tracked_envs = envs + ([eval_env] if eval_env is not envs[0] else [])
    envs_closed = False

    def _close_envs() -> None:
        nonlocal envs_closed
        if envs_closed:
            return
        envs_closed = True
        for env in tracked_envs:
            close = getattr(env, "close", None)
            if close is None:
                continue
            try:
                close()
            except Exception:
                pass

    atexit.register(_close_envs)
    rng = np.random.default_rng(int(cfg["seed"]) + 1)
    online_buffer = deque(maxlen=int(cfg.get("buffer_size", 5000)))
    instrument = bool(block.get("instrument", False))
    learner.instrument_td = instrument
    harvest = None
    accumulator = None
    episode_score = None
    if instrument:
        from sage.se_probe import WindowAccumulator, episode_score as _episode_score
        episode_score = _episode_score
        accumulator = WindowAccumulator(
            low_return_threshold=float(block.get("low_return_threshold", 10.0))
        )
        harvest_path = block.get("harvest_path")
        if harvest_path:
            from sage.se_probe import HarvestWriter
            harvest = HarvestWriter(
                str(resolve_path(harvest_path)), learner.gamma,
                reservoir_size=int(block.get("harvest_reservoir", 2000)),
                snapshot_every=int(block.get("harvest_snapshot_every", 500000)),
                seed=int(cfg["seed"]),
            )
    inject_pool = None
    inject_fraction = 0.0
    inject_cfg = block.get("inject") or {}
    if inject_cfg.get("path"):
        from sage.se_probe import InjectionPool
        inject_pool = InjectionPool(
            str(resolve_path(inject_cfg["path"])),
            str(inject_cfg.get("mode", "corrective")),
            seed=int(inject_cfg.get("seed", 0)),
        )
        max_seq = dataset.stats.max_seq_length
        inject_pool.episodes = [e for e in inject_pool.episodes if len(e["steps"]) < max_seq]
        inject_fraction = float(inject_cfg.get("fraction", 0.25))
        print(
            f"[sage-{variant}] inject mode={inject_pool.mode} pool={len(inject_pool)} "
            f"fraction={inject_fraction}", flush=True,
        )
    ckpt_every = int(block.get("ckpt_every", 0) or 0)
    last_ckpt_t = 0
    t_max = int(cfg["t_max"])
    # Optional early stop that only bounds the training loop. It is never passed
    # to the envelope, so the offline-fraction and protection-weight schedules
    # keep using t_max and the run stays comparable with a full t_max run that
    # was cut at the same point.
    stop_at = cfg.get("stop_at")
    stop_at = int(stop_at) if stop_at else None
    test_interval = int(cfg.get("test_interval", 10_000))
    num_eval = int(cfg.get("num_eval_episodes", 32))
    count_updates = bool(cfg.get("count_updates", False))
    eps_start = float(cfg["system"].get("eps_start", 1.0))
    eps_min = float(cfg["system"].get("eps_min", 0.05))
    eps_decay = float(cfg["system"].get("eps_decay_steps", 100_000))
    t_env = 0
    online_updates = 0
    last_test_t = -test_interval
    best_return = float("-inf")
    checkpoint_dir = resolve_path(cfg.get("checkpoint_dir"))
    resume_enabled = bool(cfg.get("resume", True))
    resume_path = (
        os.path.join(
            checkpoint_dir,
            f"sage_{variant}_online_seed{cfg['seed']}_last.pt",
        )
        if checkpoint_dir
        else ""
    )
    resume_every = int(block.get("resume_every_steps", 0) or 0)
    if resume_every <= 0:
        resume_every = test_interval if test_interval > 0 else 10_000
    learner.batch_size_run = batch_size_run
    envelope = learner.envelope if variant == "decouple" else _envelope(block)
    if variant == "teammate":
        envelope.feedback = False
    constant_protection = float(block.get("protection_weight_start", 0.1))
    if str(getattr(learner, "explore_mode", "uniform")) == "prior_mix":
        horizon = max(
            float(learner.prior_mix_beta_decay_fraction) * float(t_max), 1.0
        )
        learner.prior_mix_beta_horizon = horizon
        print(
            f"[sage-{variant}] prior-mix exploration: beta "
            f"{learner.prior_mix_beta_start}->{learner.prior_mix_beta_end} over "
            f"{horizon:.0f} steps, alpha_exp={learner.prior_mix_alpha_exp}, "
            f"alpha_ref={learner.prior_mix_alpha_ref}, "
            f"w_base={learner.prior_mix_w_base}",
            flush=True,
        )
        logger.write(
            {
                "phase": "sage_explore_mode",
                "t_env": 0,
                "sage/explore_mode": learner.explore_mode,
                "sage/prior_mix_beta_start": learner.prior_mix_beta_start,
                "sage/prior_mix_beta_end": learner.prior_mix_beta_end,
                "sage/prior_mix_beta_horizon": horizon,
                "sage/prior_mix_alpha_exp": learner.prior_mix_alpha_exp,
                "sage/prior_mix_alpha_ref": learner.prior_mix_alpha_ref,
                "sage/prior_mix_w_base": learner.prior_mix_w_base,
                "sage/prior_mix_use_entropy": float(learner.prior_mix_use_entropy),
            },
            force=True,
        )

    if variant == "decouple":
        calibration_size = int(block.get("calibration_batch_size", 128))
        calibration_rng = np.random.default_rng(int(cfg["seed"]) + 73)
        calibration_probabilities = replay.probabilities(
            torch.ones(learner.n_skills, device=learner.device), 0.0
        )
        calibration_batch = replay.sample(
            calibration_size,
            calibration_probabilities,
            calibration_rng,
            learner.device,
            ensure_each_skill=True,
        )
        baseline_logs = learner.calibrate_td_baselines(calibration_batch)
        logger.write(
            baseline_logs | {"t_env": 0, "phase": "sage_td_calibration"}, force=True
        )
        learner.reset_online_state()
    print(
        f"[sage-{variant}] online checkpoint={checkpoint} "
        f"signal_interval={signal_interval}",
        flush=True,
    )
    if variant == "decouple":
        print(
            f"[sage-decouple] weight_mode={learner.weight_mode} "
            f"shuffle_seed={learner.shuffle_seed} "
            f"permutation={learner.weight_permutation.tolist()}",
            flush=True,
        )
        logger.write(
            {
                "phase": "sage_weight_mode",
                "t_env": 0,
                "sage/weight_mode": learner.weight_mode,
                "sage/shuffle_seed": learner.shuffle_seed,
                "sage/weight_permutation": learner.weight_permutation.tolist(),
            },
            force=True,
        )
    if variant == "decouple":
        print(
            f"[sage-decouple] sequential_explore={learner.sequential_explore}",
            flush=True,
        )
    if variant == "globalkl":
        print(
            f"[sage-globalkl] kl_mode={learner.kl_mode} "
            f"kl_quality_weight={learner.kl_quality_weight} "
            f"kl_quality_beta={learner.kl_quality_beta} "
            f"kl_quality_min_w={learner.kl_quality_min_w} "
            f"kl_quality_max_w={learner.kl_quality_max_w}",
            flush=True,
        )
        logger.write(
            {
                "phase": "sage_kl_mode",
                "t_env": 0,
                "sage/kl_mode": learner.kl_mode,
                "sage/kl_quality_weight": float(learner.kl_quality_weight),
                "sage/kl_quality_beta": learner.kl_quality_beta,
                "sage/kl_quality_min_w": learner.kl_quality_min_w,
                "sage/kl_quality_max_w": learner.kl_quality_max_w,
            },
            force=True,
        )
    if str(getattr(learner, "explore_mode", "uniform")) == "joint":
        joint = learner.joint_settings
        print(
            f"[sage-globalkl] joint exploration: top_k={joint.top_k} "
            f"max_candidates={joint.max_candidates} "
            f"candidate_mode={joint.candidate_mode} "
            f"temperature={joint.temperature} score_norm={joint.score_norm} "
            f"unc_mode={joint.unc_mode} unc_beta={joint.unc_beta} "
            f"ref_temperature={joint.ref_temperature} "
            f"exclude_greedy={joint.exclude_greedy} "
            f"random_within_count={joint.random_within_count} "
            f"state_independent_count={joint.state_independent_count}",
            flush=True,
        )
        if joint.state_independent_count:
            print(
                "[sage-globalkl] fixed count schedule: "
                + str(
                    [
                        [int(start), [float(p) for p in probs]]
                        for start, probs in joint.count_schedule
                    ]
                ),
                flush=True,
            )
        logger.write(
            {
                "phase": "sage_joint_explore",
                "t_env": 0,
                "sage/explore_mode": "joint",
                "sage/joint_top_k": joint.top_k,
                "sage/joint_max_candidates": joint.max_candidates,
                "sage/joint_candidate_mode": joint.candidate_mode,
                "sage/joint_temperature": joint.temperature,
                "sage/joint_score_norm": joint.score_norm,
                "sage/joint_unc_mode": joint.unc_mode,
                "sage/joint_unc_beta": joint.unc_beta,
                "sage/joint_ref_temperature": joint.ref_temperature,
                "sage/joint_exclude_greedy": float(joint.exclude_greedy),
                "sage/joint_q_weight": joint.q_weight,
                "sage/joint_random_within_count": float(joint.random_within_count),
                "sage/joint_state_independent_count": float(
                    joint.state_independent_count
                ),
                "sage/joint_count_schedule": str(
                    [
                        [int(start), [float(p) for p in probs]]
                        for start, probs in joint.count_schedule
                    ]
                ),
                "sage/explore_top_k": float(learner.explore_top_k),
                "sage/explore_exclude_greedy": float(learner.explore_exclude_greedy),
            },
            force=True,
        )
    elif str(getattr(learner, "explore_mode", "uniform")) == "da_indep_top2":
        da = learner.da_top2_settings
        print(
            f"[sage-globalkl] DA-Top2 exploration: metric={da.metric} "
            f"temp={da.temperature} floor={da.floor} gamma={da.gamma}",
            flush=True,
        )
        logger.write(
            {
                "phase": "sage_da_top2_explore",
                "t_env": 0,
                "sage/explore_mode": "da_indep_top2",
                "sage/da_top2_metric": da.metric,
                "sage/da_top2_temp": da.temperature,
                "sage/da_top2_floor": da.floor,
                "sage/da_top2_gamma": da.gamma,
                "sage/da_top2_p_min": da.p_min,
                "sage/da_top2_p_max": da.p_max,
            },
            force=True,
        )
    elif str(getattr(learner, "explore_mode", "uniform")) == "boundary_joint":
        boundary = learner.boundary_settings
        print(
            f"[sage-globalkl] boundary joint exploration: top_k={boundary.top_k} "
            f"max_agents={boundary.max_agents} beta={boundary.beta} "
            f"count_probs={list(boundary.count_probs)}",
            flush=True,
        )
        logger.write(
            {
                "phase": "sage_boundary_explore",
                "t_env": 0,
                "sage/explore_mode": "boundary_joint",
                "sage/boundary_top_k": boundary.top_k,
                "sage/boundary_max_agents": boundary.max_agents,
                "sage/boundary_beta": boundary.beta,
                "sage/boundary_count_probs": str(list(boundary.count_probs)),
            },
            force=True,
        )
    else:
        print(
            f"[sage-globalkl] exploration: mode={learner.explore_mode} "
            f"top_k={learner.explore_top_k} "
            f"exclude_greedy={learner.explore_exclude_greedy}",
            flush=True,
        )
        logger.write(
            {
                "phase": "sage_explore_config",
                "t_env": 0,
                "sage/explore_mode": learner.explore_mode,
                "sage/explore_top_k": float(learner.explore_top_k),
                "sage/explore_exclude_greedy": float(learner.explore_exclude_greedy),
            },
            force=True,
        )

    def _capture_rng_state() -> Dict[str, Any]:
        extra_rng: Dict[str, Any] = {
            "np_global_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state().cpu(),
        }
        if torch.cuda.is_available():
            extra_rng["cuda_rng_state_all"] = [
                state.cpu() for state in torch.cuda.get_rng_state_all()
            ]
        return extra_rng

    def _restore_rng_state(extra_rng: Dict[str, Any]) -> None:
        np_state = extra_rng.get("np_global_rng_state")
        if np_state is not None:
            np.random.set_state(np_state)
        torch_state = extra_rng.get("torch_rng_state")
        if torch_state is not None:
            torch.set_rng_state(torch_state.to("cpu", torch.uint8))
        cuda_state = extra_rng.get("cuda_rng_state_all")
        if cuda_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(
                [state.to("cpu", torch.uint8) for state in cuda_state]
            )

    if resume_enabled and resume_path and os.path.isfile(resume_path):
        state = load_resume_state(resume_path, learner, map_location=learner.device)
        t_env = int(state["t_env"])
        learner.t_env = t_env
        resume_extra = state.get("extra") or {}
        online_updates = int(resume_extra.get("online_updates", online_updates))
        last_test_t = int(resume_extra.get("last_test_t", t_env))
        best_return = float(resume_extra.get("best_return", best_return))
        last_ckpt_t = int(resume_extra.get("last_ckpt_t", last_ckpt_t))
        if state.get("rng") is not None:
            rng = state["rng"]
        if resume_extra.get("envelope"):
            envelope.load_state_dict(resume_extra["envelope"])
        _restore_rng_state(resume_extra)
        print(
            f"[sage-{variant}] online resumes from {resume_path} at t_env={t_env} "
            f"updates={online_updates} best_return={best_return}",
            flush=True,
        )
        logger.write(
            {
                "phase": f"sage_{variant}_online_resume",
                "t_env": t_env,
                "transfer/mode": f"sage_{variant}",
                "sage/resume_t_env": float(t_env),
            },
            force=True,
        )
    last_resume_t = t_env

    def save_resume(phase: str) -> None:
        if not (resume_enabled and resume_path):
            return
        extra: Dict[str, Any] = {
            "seed": int(cfg["seed"]),
            "variant": variant,
            "phase": phase,
            "best_return": float(best_return),
            "online_updates": int(online_updates),
            "last_test_t": int(last_test_t),
            "last_ckpt_t": int(last_ckpt_t),
            "envelope": envelope.state_dict(),
        }
        extra.update(_capture_rng_state())
        save_resume_state(
            resume_path,
            learner,
            t_env=t_env,
            rng=rng,
            extra=extra,
        )

    def protection_at(t: int) -> float:
        if variant == "teammate":
            return constant_protection
        return envelope.protection_weight(t, t_max)

    def run_evaluation(phase: str) -> None:
        nonlocal best_return, last_resume_t
        evaluation = evaluate(eval_env, learner, num_eval, t_env, cfg)
        envelope.update(float(evaluation["evaluation/win_rate"]), t_env, t_max)
        logger.write(
            evaluation
            | learner.describe()
            | {
                "t_env": t_env,
                "phase": phase,
                "transfer/mode": f"sage_{variant}",
                "sage/lambda_base": envelope.base_protection(t_env, t_max),
                "sage/lambda_total": protection_at(t_env),
                "sage/replay_offline_fraction": envelope.offline_fraction(t_env, t_max),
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
                extra={"seed": int(cfg["seed"]), "t_env": t_env, "phase": phase},
                default_name=f"sage_{variant}_online_seed{cfg['seed']}_best.pt",
            )
        if resume_enabled and resume_path:
            save_resume(phase)
            last_resume_t = t_env

    while t_env < t_max and (stop_at is None or t_env < stop_at):
        if test_interval > 0 and t_env - last_test_t >= test_interval:
            last_test_t = t_env
            run_evaluation(f"sage_{variant}_online")
        epsilon = learner.linear_epsilon(t_env, eps_start, eps_min, eps_decay)
        episodes = collect_parallel(
            envs,
            learner,
            epsilon,
            instrument=instrument,
            store_next=(variant == "decouple"),
        )
        if variant == "decouple":
            inserted = _insert_episodes(learner, episodes, dataset.stats.max_seq_length)
            if inserted == 0:
                raise RuntimeError("Collected episodes contained no insertion transitions")
        for episode in episodes:
            online_buffer.append(episode)
            if not count_updates:
                t_env += int(episode["length"])
            learner.t_env = t_env
        if instrument:
            for episode in episodes:
                score = episode_score(episode, learner.gamma)
                accumulator.add_episode(score)
                if harvest is not None:
                    harvest.add(episode, t_env)
        if len(online_buffer) < batch_size:
            continue
        fraction = envelope.offline_fraction(t_env, t_max)
        offline_bs = int(round(batch_size * fraction))
        offline_bs = min(max(offline_bs, 0), batch_size - 1)
        online_bs = batch_size - offline_bs
        picked = rng.choice(len(online_buffer), size=online_bs, replace=False)
        online_episodes = [online_buffer[int(index)] for index in picked]
        if inject_pool is not None and inject_fraction > 0 and len(inject_pool) > 0:
            inject_bs = min(int(round(online_bs * inject_fraction)), online_bs)
            if inject_bs > 0:
                online_episodes = (
                    online_episodes[: online_bs - inject_bs] + inject_pool.draw(inject_bs)
                )
        online_batch = stack_episodes(
            online_episodes,
            dataset.stats.max_seq_length,
            learner.device,
        )
        if offline_bs > 0:
            if variant == "decouple":
                if bool(block.get("uniform_replay", False)):
                    offline_batch = _sample_uniform_offline(
                        dataset, replay, offline_bs, rng, learner.device
                    )
                else:
                    probabilities = replay.probabilities(learner.skill_weights, rho_min)
                    offline_batch = replay.sample(offline_bs, probabilities, rng, learner.device)
            else:
                trajectory_weights = getattr(
                    learner, "offline_trajectory_weights", None
                )
                if trajectory_weights is not None:
                    n_draw = min(offline_bs, dataset.n_episodes)
                    idx = rng.choice(
                        dataset.n_episodes, size=n_draw, replace=False
                    )
                    offline_batch = dataset.sample_indices(
                        idx, device=learner.device
                    )
                    weight_idx = torch.as_tensor(
                        idx, device=trajectory_weights.device, dtype=torch.long
                    )
                    offline_batch["offline_weight"] = trajectory_weights[
                        weight_idx
                    ].to(learner.device)
                else:
                    offline_batch = dataset.sample(
                        offline_bs, rng, device=learner.device
                    )
            train_batch = merge_offline_online(offline_batch, online_batch, fraction)
        else:
            train_batch = online_batch
        logs = learner.train_on_batch(
            train_batch,
            t_env=t_env,
            episode_delta=batch_size_run,
            offline_bs=offline_bs,
            protection_weight=protection_at(t_env),
            cql_weight=online_cql,
        )
        online_updates += 1
        if count_updates:
            t_env += 1
            learner.t_env = t_env
        if instrument:
            accumulator.add_td(logs)
        signal_logs = {}
        if variant == "decouple" and online_updates % signal_interval == 0:
            signal_logs = learner.update_decision_weights()
        replay_mass = _replay_mass(train_batch, offline_bs) if variant == "decouple" else {}
        row = logs | signal_logs | replay_mass | {
            "t_env": t_env,
            "online_buffer": len(online_buffer),
            "online_updates": online_updates,
            "sage/replay_offline_fraction": float(fraction),
            "sage/envelope_gain": float(envelope.gain),
            "phase": f"sage_{variant}_online",
            "transfer/mode": f"sage_{variant}",
        }
        force_log = bool(signal_logs) or online_updates % 50 == 0
        if instrument and force_log:
            row = row | accumulator.summary()
            accumulator.reset()
        logger.write(row, force=force_log)
        if (
            resume_enabled
            and resume_path
            and resume_every > 0
            and t_env - last_resume_t >= resume_every
        ):
            save_resume(f"sage_{variant}_online")
            last_resume_t = t_env
        if ckpt_every > 0 and checkpoint_dir and t_env - last_ckpt_t >= ckpt_every:
            last_ckpt_t = t_env
            save_qmix_checkpoint(
                checkpoint_dir,
                learner,
                include_optimizer=True,
                extra={"seed": int(cfg["seed"]), "t_env": t_env, "phase": f"sage_{variant}_online"},
                default_name=f"sage_{variant}_online_seed{cfg['seed']}_t{t_env}.pt",
            )
        if online_updates % 50 == 0:
            if variant == "decouple":
                extra = f"weight_mean={learner.skill_weights.mean().item():.4f}"
            elif variant == "teammate":
                extra = f"gate_mean={learner._last_gate_stats.get('sage/gate_mean', 1.0):.4f}"
            else:
                extra = f"protection_kl={learner._last_protection_stats.get('sage/protection_kl_global', 0.0):.4f}"
            print(
                f"[sage-{variant}] online t_env={t_env} updates={online_updates} "
                f"offline={offline_bs}/{batch_size} {extra}",
                flush=True,
            )
    if test_interval > 0:
        run_evaluation(f"sage_{variant}_online_final")
    if checkpoint_dir:
        save_qmix_checkpoint(
            checkpoint_dir,
            learner,
            include_optimizer=True,
            extra={
                "seed": int(cfg["seed"]),
                "t_env": t_env,
                "phase": f"sage_{variant}_online",
            },
            default_name=f"sage_{variant}_online_seed{cfg['seed']}.pt",
        )
    if resume_enabled and resume_path:
        save_resume(f"sage_{variant}_online_final")
    if harvest is not None:
        path = harvest.save()
        print(f"[sage-{variant}] harvest saved: {path} ({harvest.seen} episodes seen)", flush=True)
    _close_envs()
    print(
        f"[sage-{variant}] online complete t_env={t_env} best_return={best_return}",
        flush=True,
    )
