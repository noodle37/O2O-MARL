"""MaDARE-CQL: DARE's sample-role exchange on the existing QMIX CQL learner."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np
import torch

from dare.exchange import ExchangeStatistics, balanced_exchange_roles
from dare.reference import behaviour_distances, reference_nll
from ovmse.learner import PaperQMIXLearner
from pv.behaviour import (
    BehaviourModelConfig,
    JointBehaviourModel,
    fit_behaviour_model,
    load_behaviour_model,
    save_behaviour_model,
    split_episodes,
)
from training.rollout import stack_episodes


class DareLearner(PaperQMIXLearner):
    checkpoint_stem = "dare_cql"

    def __init__(
        self,
        *args,
        reference_hidden_dim: int = 64,
        reference_max_updates: int = 20_000,
        reference_patience: int = 5,
        reference_eval_every: int = 1000,
        stats_interval: int = 1000,
        stats_samples: int = 10_000,
        stats_batch_size: int = 256,
        max_exchanges: int = 0,
        seed: int = 1,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.reference_max_updates = int(reference_max_updates)
        self.reference_patience = int(reference_patience)
        self.reference_eval_every = int(reference_eval_every)
        self.dare_stats_interval = max(1, int(stats_interval))
        self.dare_stats_samples = max(2, int(stats_samples))
        self.dare_stats_batch_size = max(1, int(stats_batch_size))
        self.dare_max_exchanges = max(0, int(max_exchanges))
        self.dare_reference = JointBehaviourModel(
            BehaviourModelConfig(
                n_agents=self.n_agents,
                n_actions=self.n_actions,
                obs_dim=self.obs_dim,
                hidden_dim=int(reference_hidden_dim),
                add_agent_id_to_obs=self.add_agent_id_to_obs,
            ),
            device=str(self.device),
        )
        self.dare_reference_optimizer = torch.optim.Adam(
            self.dare_reference.net.parameters(), lr=kwargs.get("learning_rate", 1e-3)
        )
        self.dare_reference_trained = False
        self.dare_stats: Optional[ExchangeStatistics] = None
        self.dare_next_stats_update = 0
        self._dare_reference_generator = torch.Generator().manual_seed(int(seed) + 7919)
        self._dare_exchange_rng = np.random.default_rng(int(seed) + 7927)

    def train_dare_reference(
        self, dataset, cache_path: Optional[str], batch_size: int = 128
    ) -> None:
        if self.dare_reference_trained:
            return
        if cache_path and os.path.isfile(cache_path):
            self.dare_reference = load_behaviour_model(cache_path, device=str(self.device))
        else:
            train_idx, val_idx = split_episodes(dataset.n_episodes, seed=0)
            model, report = fit_behaviour_model(
                dataset,
                train_indices=train_idx,
                val_indices=val_idx,
                n_agents=self.n_agents,
                n_actions=self.n_actions,
                obs_dim=self.obs_dim,
                hidden_dim=self.dare_reference.cfg.hidden_dim,
                max_updates=self.reference_max_updates,
                batch_size=batch_size,
                lr=self.dare_reference_optimizer.param_groups[0]["lr"],
                eval_every=self.reference_eval_every,
                patience=self.reference_patience,
                device=str(self.device),
                seed=0,
            )
            self.dare_reference = model
            if cache_path:
                save_behaviour_model(
                    cache_path,
                    model,
                    meta={"updates": report.updates, "best_val_nll": report.best_val_nll},
                )
        self.dare_reference_optimizer = torch.optim.Adam(
            self.dare_reference.net.parameters(),
            lr=self.dare_reference_optimizer.param_groups[0]["lr"],
        )
        self.dare_reference.net.eval()
        self.dare_reference_trained = True

    def prepare_online_start(self) -> None:
        self.dare_next_stats_update = int(self.training_step_ctr)
        self.dare_reference.net.eval()

    def train_on_batch(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        offline_bs: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, float]:
        if offline_bs is None:
            return super().train_on_batch(batch, **kwargs)
        if not self.dare_reference_trained:
            raise RuntimeError("MaDARE-CQL requires a trained joint behaviour reference")
        if offline_bs <= 0 or offline_bs >= batch["obs"].shape[0]:
            raise ValueError("MaDARE-CQL online training requires both offline and online episodes")

        ref_nll = reference_nll(
            self.dare_reference,
            self.dare_reference_optimizer,
            batch,
            self._dare_reference_generator,
            self.grad_norm_clip,
        )
        distance, valid = behaviour_distances(self.dare_reference, batch)
        term = batch["terminated"][:, :-1].float()
        if term.dim() == 3 and term.shape[2] > 1:
            term = term.max(dim=2, keepdim=True)[0]
        valid = valid.clone()
        valid[:, 1:] &= term[:, :-1, 0] < 0.5
        b = batch["obs"].shape[0]
        origin = torch.arange(b, device=self.device) < int(offline_bs)
        origin = origin.view(b, 1).expand_as(distance)
        if self.dare_stats is None:
            roles = origin.cpu().numpy()
            exchange_info = {"dare/exchanged": 0.0}
        else:
            roles, exchange_info = balanced_exchange_roles(
                distance.detach().cpu().numpy(),
                origin.cpu().numpy(),
                valid.cpu().numpy(),
                self.dare_stats,
                self._dare_exchange_rng,
                self.dare_max_exchanges,
            )
        role_tensor = torch.from_numpy(roles).to(self.device)
        kwargs["cql_weight_map"] = role_tensor.float().unsqueeze(-1)
        logs = super().train_on_batch(batch, **kwargs)
        valid_np = valid.cpu().numpy()
        logs.update(exchange_info)
        logs.update(
            {
                "dare/reference_nll": ref_nll,
                "dare/conservative_fraction": float(role_tensor[valid].float().mean().item())
                if valid.any()
                else 0.0,
                "dare/distance_offline": float(distance[origin & valid].mean().item())
                if (origin & valid).any()
                else 0.0,
                "dare/distance_online": float(distance[~origin & valid].mean().item())
                if (~origin & valid).any()
                else 0.0,
                "dare/valid_transitions": float(valid_np.sum()),
            }
        )
        if self.dare_stats is not None:
            logs.update({f"dare/{k}": v for k, v in self.dare_stats.to_dict().items()})
        return logs

    @torch.no_grad()
    def _reference_distances(self, offline_data, online_buffer, rng, offline: bool) -> np.ndarray:
        chunks = []
        total = 0
        for _ in range(12):
            if offline:
                batch = offline_data.sample(
                    self.dare_stats_batch_size, rng, device=self.device
                )
            else:
                count = min(self.dare_stats_batch_size, len(online_buffer))
                picked = rng.choice(len(online_buffer), size=count, replace=False)
                batch = stack_episodes(
                    [online_buffer[int(i)] for i in picked],
                    offline_data.stats.max_seq_length,
                    self.device,
                )
            distance, valid = behaviour_distances(self.dare_reference, batch)
            values = distance[valid].detach().cpu().numpy().reshape(-1)
            if values.size:
                chunks.append(values)
                total += values.size
            if total >= self.dare_stats_samples:
                break
        if not chunks:
            return np.empty(0, dtype=np.float64)
        values = np.concatenate(chunks)
        if values.size > self.dare_stats_samples:
            values = values[rng.choice(values.size, self.dare_stats_samples, replace=False)]
        return values

    def maybe_update_dare_statistics(self, offline_data, online_buffer, rng) -> Dict[str, float]:
        if self.training_step_ctr < self.dare_next_stats_update:
            return {}
        self.dare_next_stats_update = self.training_step_ctr + self.dare_stats_interval
        off = self._reference_distances(offline_data, online_buffer, rng, offline=True)
        on = self._reference_distances(offline_data, online_buffer, rng, offline=False)
        if off.size < 2 or on.size < 2:
            return {"dare/statistics_ready": 0.0}
        self.dare_stats = ExchangeStatistics(
            mu0=float(off.mean()),
            sigma0=float(off.std(ddof=1)),
            mu1=float(on.mean()),
            sigma1=float(on.std(ddof=1)),
        )
        return {
            **{f"dare/{key}": value for key, value in self.dare_stats.to_dict().items()},
            "dare/statistics_ready": 1.0,
            "dare/statistics_offline_n": float(off.size),
            "dare/statistics_online_n": float(on.size),
        }

    def state_dicts(self) -> Dict[str, Any]:
        return {
            **super().state_dicts(),
            "dare_reference": self.dare_reference.net.state_dict(),
            "dare_reference_optimizer": self.dare_reference_optimizer.state_dict(),
            "dare_reference_trained": self.dare_reference_trained,
            "dare_statistics": self.dare_stats.to_dict() if self.dare_stats else None,
            "dare_next_stats_update": self.dare_next_stats_update,
        }

    def load_offline_state(self, payload: Dict[str, Any]) -> None:
        if "dare_reference" in payload:
            self.dare_reference.net.load_state_dict(payload["dare_reference"])
            self.dare_reference_trained = bool(payload.get("dare_reference_trained", True))
        if "dare_reference_optimizer" in payload:
            self.dare_reference_optimizer.load_state_dict(payload["dare_reference_optimizer"])
        if payload.get("dare_statistics"):
            self.dare_stats = ExchangeStatistics.from_dict(payload["dare_statistics"])
        self.dare_next_stats_update = int(payload.get("dare_next_stats_update", 0))
