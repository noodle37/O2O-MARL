"""Offline CFCQL + JEPA pretraining and online QMIX + Global KL + Adaptive JEPA."""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from jepa.networks import AdaptiveTeamJEPA
from jepa.planner import LatentDynamicsPlanner
from ovmse.learner import PaperQMIXLearner
from ovmse.targets import build_td_lambda_targets, td_step_mask_from_batch
from qmix.networks import MarlcRNN, QMixer


class JEPAKLLearner(PaperQMIXLearner):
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
        jepa_learning_rate: float = 1e-3,
        gamma: float = 0.99,
        td_lambda: float = 0.6,
        grad_norm_clip: float = 10.0,
        target_update_interval: int = 200,
        batch_size_run: int = 1,
        add_agent_id_to_obs: bool = True,
        raw_cql: bool = False,
        moderate_lambda: bool = False,
        cql_weight: float = 50.0,
        num_ood_actions: int = 100,
        softmax_temp: float = 0.5,
        max_behaviour_filled_steps: int = 500_000,
        kl_temperature: float = 1.0,
        lambda_j: float = 1.0,
        beta: float = 1.0,
        value_detach_state: bool = True,
        jepa_cfg: Optional[Dict[str, Any]] = None,
        planner_cfg: Optional[Dict[str, Any]] = None,
        device: str = "cuda",
    ):
        super().__init__(
            n_agents=n_agents,
            n_actions=n_actions,
            obs_dim=obs_dim,
            state_dim=state_dim,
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
            raw_cql=raw_cql,
            moderate_lambda=moderate_lambda,
            cql_weight=cql_weight,
            online_cql_weight=0.0,
            num_ood_actions=num_ood_actions,
            softmax_temp=softmax_temp,
            max_behaviour_filled_steps=max_behaviour_filled_steps,
            use_ovm=False,
            device=device,
        )
        self.state_dim = int(state_dim)
        self.kl_temperature = float(kl_temperature)
        self.lambda_j = float(lambda_j)
        self.beta = float(beta)
        self.value_detach_state = bool(value_detach_state)
        self.use_planner = bool((planner_cfg or {}).get("enabled", True))
        self.planner_in_eval = False
        self.sequential_explore = False

        self.ref_q_network: Optional[MarlcRNN] = None
        self.ref_mixer: Optional[QMixer] = None

        jcfg = jepa_cfg or {}
        self.jepa = AdaptiveTeamJEPA(
            self.state_dim,
            self.n_agents,
            self.n_actions,
            latent_dim=int(jcfg.get("latent_dim", 64)),
            encoder_hidden_dim=int(jcfg.get("encoder_hidden_dim", 128)),
            action_embed_dim=int(jcfg.get("action_embed_dim", 16)),
            action_hidden_dim=int(jcfg.get("action_hidden_dim", 128)),
            predictor_hidden_dim=int(jcfg.get("predictor_hidden_dim", 128)),
            value_hidden_dim=int(jcfg.get("value_hidden_dim", 128)),
            tau_ema=float(jcfg.get("tau_ema", 0.995)),
        ).to(self.device)

        pcfg = planner_cfg or {}
        self.planner = LatentDynamicsPlanner(
            jepa=self.jepa,
            gamma=self.gamma,
            alpha=float(pcfg.get("alpha", 0.3)),
            top_k=int(pcfg.get("top_k", 3)),
            beam_width=int(pcfg.get("beam_width", 8)),
            n_diverse=int(pcfg.get("n_diverse", 8)),
            normalize=bool(pcfg.get("normalize", True)),
        )

        self.jepa_optimizer = torch.optim.Adam(
            list(self.jepa.encoder.parameters())
            + list(self.jepa.action_encoder.parameters())
            + list(self.jepa.predictor.parameters())
            + list(self.jepa.value_head.parameters()),
            lr=float(jepa_learning_rate),
        )
        self._planner_agree_sum = 0.0
        self._planner_steps = 0

    def pop_planner_agreement(self) -> float:
        rate = self._planner_agree_sum / max(self._planner_steps, 1)
        self._planner_agree_sum = 0.0
        self._planner_steps = 0
        return float(rate)

    def load_offline_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.q_network.load_state_dict(ckpt["q_network"])
        self.mixer.load_state_dict(ckpt["mixer"])
        self.target_q_network.load_state_dict(ckpt.get("target_q_network", ckpt["q_network"]))
        self.target_mixer.load_state_dict(ckpt.get("target_mixer", ckpt["mixer"]))
        self.ref_q_network = copy.deepcopy(self.q_network).to(self.device)
        self.ref_mixer = copy.deepcopy(self.mixer).to(self.device)
        for net in (self.ref_q_network, self.ref_mixer):
            net.eval()
            for param in net.parameters():
                param.requires_grad_(False)

    def _ref_unroll(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.ref_q_network is None:
            raise RuntimeError("Frozen reference policy is not loaded")
        with torch.no_grad():
            return self._unroll(
                self.ref_q_network,
                self._augment_obs(batch["obs"], batch["actions"]),
                self._resets_from_batch(batch),
            )

    def _td_terms(self, batch: Dict[str, torch.Tensor], *, with_online: bool = True):
        actions = batch["actions"]
        avail = batch["avail_actions"]
        states = batch["state"]
        rewards = batch["reward"]
        terminated = batch["terminated"]
        filled = batch["filled"]

        term = terminated[:, :-1].float()
        if term.dim() == 3 and term.shape[2] > 1:
            term = term.max(dim=2, keepdim=True)[0]
        mask = filled[:, :-1].float().clone()
        mask[:, 1:] = mask[:, 1:] * (1.0 - term[:, :-1])
        td_step_mask = td_step_mask_from_batch(batch, mask, term)

        with torch.no_grad():
            target_mac_out = self._forward_qs(batch, target=True)
        if with_online:
            mac_out = self._forward_qs(batch, target=False)
        else:
            mac_out = target_mac_out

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
            td_mask=td_step_mask,
        ).detach()
        return mac_out, chosen_tot[:, :-1], td_targets, mask, td_step_mask

    def global_forward_kl(
        self,
        batch: Dict[str, torch.Tensor],
        mac_out: torch.Tensor,
        mask: torch.Tensor,
        offline_bs: int,
    ) -> torch.Tensor:
        zero = mac_out.sum() * 0.0
        if self.ref_q_network is None or offline_bs <= 0:
            return zero
        reference_out = self._ref_unroll(batch)
        avail = batch["avail_actions"]
        temp = max(self.kl_temperature, 1e-6)
        current_log = F.log_softmax(
            mac_out.masked_fill(~avail, -1e9).float() / temp, dim=-1
        )
        reference_log = F.log_softmax(
            reference_out.masked_fill(~avail, -1e9).float() / temp, dim=-1
        )
        reference_prob = reference_log.exp()
        kl = (reference_prob * (reference_log - current_log)).sum(dim=-1).sum(dim=-1)
        offline_rows = torch.zeros(batch["obs"].shape[0], device=self.device)
        offline_rows[:offline_bs] = 1.0
        base_mask = mask[..., 0] * offline_rows.unsqueeze(1)
        return (kl[:, :-1] * base_mask).sum() / base_mask.sum().clamp(min=1.0)

    def jepa_losses(
        self, batch: Dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        states = batch["state"]
        actions = batch["actions"][:, :-1, :, 0]
        mask = batch["filled"][:, :-1, 0].float().clone()

        z_t = self.jepa.encoder(states[:, :-1])
        e_joint = self.jepa.action_encoder(actions)
        z_pred = self.jepa.predictor(z_t, e_joint)
        with torch.no_grad():
            z_target = self.jepa.target_encoder(states[:, 1:])
        pred_dist = self.jepa.prediction_loss(z_pred, z_target)
        loss_pred = (pred_dist * mask).sum() / mask.sum().clamp(min=1.0)

        with torch.no_grad():
            _, _, td_targets, _, _ = self._td_terms(batch, with_online=False)
        v_input = z_t.detach() if self.value_detach_state else z_t
        v_pred = self.jepa.value_head(v_input).squeeze(-1)
        value_err = (v_pred - td_targets.squeeze(-1)) ** 2
        loss_value = (value_err * mask).sum() / mask.sum().clamp(min=1.0)
        return loss_pred, loss_value, pred_dist

    def jepa_train_step(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        lambda_j: Optional[float] = None,
        beta: Optional[float] = None,
    ) -> Dict[str, float]:
        lj = self.lambda_j if lambda_j is None else float(lambda_j)
        b = self.beta if beta is None else float(beta)
        loss_pred, loss_value, pred_dist = self.jepa_losses(batch)
        jepa_loss = loss_pred + b * loss_value
        self.jepa_optimizer.zero_grad(set_to_none=True)
        (lj * jepa_loss).backward()
        jepa_params = (
            list(self.jepa.encoder.parameters())
            + list(self.jepa.action_encoder.parameters())
            + list(self.jepa.predictor.parameters())
            + list(self.jepa.value_head.parameters())
        )
        jepa_grad_norm = torch.nn.utils.clip_grad_norm_(jepa_params, 10.0)
        self.jepa_optimizer.step()
        self.jepa.ema_update()
        jmask = batch["filled"][:, :-1, 0] > 0.5
        return {
            "train/jepa_pred_loss": float(loss_pred.detach().item()),
            "train/jepa_value_loss": float(loss_value.detach().item()),
            "train/jepa_loss": float(jepa_loss.detach().item()),
            "train/jepa_grad_norm": float(jepa_grad_norm.detach().item()),
            "train/lambda_j": float(lj),
            "train/beta": float(b),
            "train/jepa_cos_sim": float((1.0 - pred_dist[jmask]).mean().item())
            if bool(jmask.any())
            else 0.0,
        }

    def save_offline_jepa(self, path: str, *, seed: int, t_env: int) -> str:
        payload = {
            "jepa": self.jepa.state_dict(),
            "jepa_optimizer": self.jepa_optimizer.state_dict(),
            "tau_ema": float(self.jepa.tau_ema),
            "extra": {"seed": int(seed), "t_env": int(t_env), "phase": "offline_jepa"},
        }
        torch.save(payload, path)
        print(f"Saved Offline JEPA checkpoint to {path}", flush=True)
        return path

    def load_offline_jepa(self, path: str, *, load_optimizer: bool = False) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.jepa.load_state_dict(payload["jepa"])
        if load_optimizer and "jepa_optimizer" in payload:
            self.jepa_optimizer.load_state_dict(payload["jepa_optimizer"])
        print(f"Loaded Offline JEPA checkpoint from {path}", flush=True)

    def train_on_batch(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        jepa_batch: Optional[Dict[str, torch.Tensor]] = None,
        offline_bs: int = 0,
        eta: float = 1.0,
        lambda_j: Optional[float] = None,
        beta: Optional[float] = None,
        episode_delta: int = 1,
        **_: Any,
    ) -> Dict[str, float]:
        mac_out, chosen_tot, td_targets, mask, td_step_mask = self._td_terms(batch)
        td_err = 0.5 * (chosen_tot - td_targets) ** 2
        loss_td = (td_err * td_step_mask).sum() / td_step_mask.sum().clamp(min=1.0)

        loss_kl = self.global_forward_kl(batch, mac_out, mask, offline_bs)
        qmix_loss = loss_td + float(eta) * loss_kl

        self.optimizer.zero_grad(set_to_none=True)
        qmix_loss.backward()
        qmix_params = list(self.q_network.parameters()) + list(self.mixer.parameters())
        if self.grad_norm_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(qmix_params, self.grad_norm_clip)
        else:
            grad_norm = torch.tensor(0.0, device=self.device)
        self.optimizer.step()

        lj = self.lambda_j if lambda_j is None else float(lambda_j)
        b = self.beta if beta is None else float(beta)
        jepa_logs: Dict[str, float] = {}
        if jepa_batch is not None:
            jepa_logs = self.jepa_train_step(jepa_batch, lambda_j=lj, beta=b)

        self.training_step_ctr += 1
        self.episode_counter += int(episode_delta)
        if (
            self.episode_counter - self.last_target_update_episode
        ) / self.target_update_interval >= 1.0:
            self.target_q_network.load_state_dict(self.q_network.state_dict())
            self.target_mixer.load_state_dict(self.mixer.state_dict())
            self.last_target_update_episode = self.episode_counter

        return {
            "loss": float(qmix_loss.detach().item()),
            "train/td_loss": float(loss_td.detach().item()),
            "train/distill_kl": float(loss_kl.detach().item()),
            "train/eta": float(eta),
            "train/lambda_j": float(lj),
            "train/beta": float(b),
            "grad_norm": float(grad_norm.detach().item()),
            "mean_chosen_q_values": float(chosen_tot.detach().mean().item()),
            "train/updates": float(self.training_step_ctr),
            **jepa_logs,
        }

    def select_actions_eval(
        self,
        observations: Dict[str, np.ndarray],
        legals: Dict[str, np.ndarray],
        eps: float,
        state: Optional[Dict[str, Any]] = None,
        trace: Optional[Dict[str, Any]] = None,
        env_state=None,
    ) -> Dict[str, int]:
        use_plan = (
            self.use_planner
            and env_state is not None
            and (state is not None or self.planner_in_eval)
        )
        if not use_plan:
            return super().select_actions_eval(
                observations, legals, eps, state=state, trace=trace, env_state=env_state
            )

        if state is None:
            rnn_state = self.eval_rnn
            last_actions = self.eval_last_actions
        else:
            rnn_state = state["rnn"]
            last_actions = state["last"]

        agents = sorted(observations.keys())
        q_list = []
        legal_tensors = []
        greedy_joint = []
        for i, agent in enumerate(agents):
            obs = torch.from_numpy(observations[agent]).float().to(self.device)
            last_idx = last_actions.get(agent)
            last_oh = (
                torch.zeros(self.n_actions, device=self.device)
                if last_idx is None
                else F.one_hot(
                    torch.tensor(int(last_idx), device=self.device), self.n_actions
                ).float()
            )
            pieces = [obs, last_oh]
            if self.add_agent_id_to_obs:
                pieces.append(
                    F.one_hot(torch.tensor(i, device=self.device), self.n_agents).float()
                )
            obs_in = torch.cat(pieces, dim=-1).unsqueeze(0)
            q, rnn_state[agent] = self.q_network(obs_in, rnn_state.get(agent))
            q = q[0]
            legal = torch.from_numpy(legals[agent]).bool().to(self.device)
            q_list.append(q)
            legal_tensors.append(legal)
            greedy_joint.append(int(q.masked_fill(~legal, -1e9).argmax().item()))

        agent_qs = torch.stack(q_list, dim=0)
        legal_mat = torch.stack(legal_tensors, dim=0)
        state_tensor = torch.as_tensor(env_state, dtype=torch.float32, device=self.device)
        joint, plan_info = self.planner.plan(agent_qs, legal_mat, state_tensor, self.mixer)
        if state is not None:
            self._planner_agree_sum += plan_info["greedy_agreement"]
            self._planner_steps += 1

        epsilon_dec = 0.0 if eps <= 0.0 else eps / self.n_agents
        sequential = bool(self.sequential_explore) and eps > 0.0
        explorer = int(np.random.randint(self.n_agents)) if sequential else -1
        actions: Dict[str, int] = {}
        explored_flags = []
        chosen_q = []
        for i, agent in enumerate(agents):
            explore_here = (
                (i == explorer and np.random.rand() < eps)
                if sequential
                else (np.random.rand() < epsilon_dec)
            )
            legal = legal_tensors[i]
            if explore_here:
                legal_idx = torch.nonzero(legal, as_tuple=False).squeeze(-1)
                a = int(legal_idx[torch.randint(legal_idx.numel(), (1,))].item())
            else:
                a = int(joint[i].item())
            explored_flags.append(bool(explore_here))
            last_actions[agent] = a
            actions[agent] = a
            if trace is not None:
                chosen_q.append(float(agent_qs[i, a].item()))

        if trace is not None:
            trace["chosen_q"] = chosen_q
            trace["n_disagree"] = sum(
                int(int(joint[i].item()) != greedy_joint[i]) for i in range(self.n_agents)
            )
            trace["n_agents"] = self.n_agents
            trace["planner_n_candidates"] = plan_info["n_candidates"]
            trace["planner_q_tot"] = plan_info["q_tot"]
            trace["planner_q_jepa"] = plan_info["q_jepa"]
            trace["planner_greedy_agreement"] = plan_info["greedy_agreement"]
        if state is not None:
            state["explored"] = explored_flags
        return actions

    def state_dicts(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "jepa": self.jepa.state_dict(),
            "jepa_optimizer": self.jepa_optimizer.state_dict(),
            "episode_counter": int(self.episode_counter),
            "last_target_update_episode": int(self.last_target_update_episode),
        }
        if self.ref_q_network is not None:
            payload["ref_q_network"] = self.ref_q_network.state_dict()
        if self.ref_mixer is not None:
            payload["ref_mixer"] = self.ref_mixer.state_dict()
        return payload

    def load_offline_state(self, payload: Dict[str, Any]) -> None:
        if "jepa" in payload:
            self.jepa.load_state_dict(payload["jepa"])
        if "jepa_optimizer" in payload:
            self.jepa_optimizer.load_state_dict(payload["jepa_optimizer"])
        if "episode_counter" in payload:
            self.episode_counter = int(payload["episode_counter"])
        if "last_target_update_episode" in payload:
            self.last_target_update_episode = int(payload["last_target_update_episode"])
        if "ref_q_network" in payload and self.ref_q_network is not None:
            self.ref_q_network.load_state_dict(payload["ref_q_network"])
        if "ref_mixer" in payload and self.ref_mixer is not None:
            self.ref_mixer.load_state_dict(payload["ref_mixer"])
