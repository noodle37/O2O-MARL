# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""DARE controller: buffer-level statistics, exchange operation, diagnostics.

This is the online-phase controller of the DARE migration (arXiv:2511.03828).
It owns

  * the behavioural reference model used to score the deviation d(s, a),
  * the buffer-level class-conditional statistics (mu_c, sigma_c) that induce
    the exchange thresholds, refreshed periodically the way the paper refreshes
    them (Appendix D.1: every 1000 training steps, from a dedicated reference
    set drawn from the offline dataset and the online replay buffer), and
  * the exchange operation itself, applied to the mini-batch.

Four modes are exposed, one per experimental arm:

``uniform``   no per-sample split at all: the conservative objective is applied
              to the whole batch.  This is the framework's existing default
              and the analogue of Cal-QL in the paper.
``origin``    static, origin-based assignment: offline-origin rows keep the
              conservative objective, online-origin rows are relaxed.  This is
              the "static constraints" baseline the paper argues against and
              the analogue of EDIS.
``dare``      the paper's method: the exchange rule selects the rows whose
              behaviour makes them look like the other class and swaps them,
              so the conservative role is carried by behaviourally
              offline-like rows rather than by origin.
``posterior`` the ablation: roles are assigned from the Bayes-optimal posterior
              alone, without the exchange operation.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from dare.behaviour import BehaviourDeviation, ensure_behaviour_reference
from dare.exchange import (
    ExchangeParams,
    build_exchange_permutation,
)
from training.rollout import stack_episodes

DARE_MODES = ("uniform", "origin", "dare", "posterior")


class DareController:
    """Owns the DARE statistics and the exchange operation for one run."""

    def __init__(
        self,
        learner,
        cfg: Dict[str, Any],
        offline_data,
        *,
        seed: int = 0,
    ) -> None:
        block = dict(cfg.get("dare") or {})
        self.learner = learner
        self.offline_data = offline_data
        self.mode = str(block.get("mode", "dare")).strip().lower()
        if self.mode not in DARE_MODES:
            raise ValueError(
                f"unknown dare.mode {self.mode!r}; expected one of {DARE_MODES}"
            )
        self.behaviour_ref = str(block.get("behaviour_ref", "bc")).strip().lower()
        self.temperature = float(block.get("temperature", 1.0))
        self.stats_refresh_steps = int(block.get("stats_refresh_steps", 200))
        self.stats_source = str(block.get("stats_source", "reference")).lower()
        self.ref_episodes = int(block.get("ref_episodes", 64))
        self.k_max = int(block.get("k_max", 32))
        self.select = str(block.get("select", "random")).lower()
        self.reverse = bool(block.get("reverse", False))
        self.rho_off = float(block.get("rho_off", 0.5))
        self.rho_on = float(block.get("rho_on", 0.5))
        self.posterior_threshold = float(block.get("posterior_threshold", 0.5))

        self.deviation = BehaviourDeviation(
            learner, mode=self.behaviour_ref, temperature=self.temperature
        )
        self.rng = np.random.default_rng(int(seed) + 977)
        self.torch_gen = torch.Generator(device="cpu")
        self.torch_gen.manual_seed(int(seed) + 977)

        self.params: Optional[ExchangeParams] = None
        self.stats_steps = 0
        self._since_refresh = 0
        self._acc: Dict[str, List[float]] = {}
        self.last_stats: Dict[str, float] = {}
        self.exchange_log: deque = deque(maxlen=64)

    # ------------------------------------------------------------------ stats

    def _reference_batches(
        self, online_buffer: List[Dict[str, Any]]
    ) -> Tuple[Optional[Dict[str, torch.Tensor]], Optional[Dict[str, torch.Tensor]]]:
        """Offline / online reference sets for the buffer-level statistics."""
        max_seq = int(self.offline_data.stats.max_seq_length)
        off = self.offline_data.sample(
            self.ref_episodes, self.rng, device=self.learner.device
        )
        n_on = min(self.ref_episodes, len(online_buffer))
        if n_on <= 0:
            return off, None
        picked = self.rng.choice(len(online_buffer), size=n_on, replace=False)
        on = stack_episodes(
            [online_buffer[int(i)] for i in picked], max_seq, self.learner.device
        )
        return off, on

    def refresh_stats(
        self,
        online_buffer: List[Dict[str, Any]],
        *,
        off_batch: Optional[Dict[str, torch.Tensor]] = None,
        on_batch: Optional[Dict[str, torch.Tensor]] = None,
    ) -> ExchangeParams:
        """Recompute (mu_c, sigma_c) and the thresholds they induce.

        The statistics are estimated separately per source, exactly as in the
        paper: the offline class comes from the offline dataset, the online
        class from the online replay buffer.
        """
        if off_batch is None or on_batch is None:
            off_batch, on_batch = self._reference_batches(online_buffer)
        if on_batch is None:
            raise RuntimeError(
                "DARE cannot refresh its statistics before the online buffer has "
                "any episode"
            )

        d_off = self.deviation.row_deviation(off_batch).double()
        d_on = self.deviation.row_deviation(on_batch).double()
        mu_off = float(d_off.mean().item())
        sigma_off = float(d_off.std().item()) if d_off.numel() > 1 else 1.0
        mu_on = float(d_on.mean().item())
        sigma_on = float(d_on.std().item()) if d_on.numel() > 1 else 1.0

        self.params = ExchangeParams.from_stats(
            mu_off,
            sigma_off,
            mu_on,
            sigma_on,
            rho_off=self.rho_off,
            rho_on=self.rho_on,
        )
        self.last_stats = {
            **self.params.to_dict(),
            "dare/ref_episodes_off": float(d_off.numel()),
            "dare/ref_episodes_on": float(d_on.numel()),
            "dare/mean_gap": float(mu_on - mu_off),
        }
        return self.params

    def maybe_refresh(
        self,
        t_env: int,
        online_buffer: List[Dict[str, Any]],
        *,
        force: bool = False,
    ) -> None:
        """Refresh the statistics on the configured cadence."""
        self.stats_steps += 1
        if not force and self.stats_refresh_steps > 0:
            if self.stats_steps % self.stats_refresh_steps != 0:
                return
        if not online_buffer:
            return
        self.refresh_stats(online_buffer)

    # --------------------------------------------------------------- exchange

    def _needs_deviation(self) -> bool:
        """Only the behaviour-driven modes score the deviation."""
        return self.mode in ("dare", "posterior")

    def apply(
        self,
        batch: Dict[str, torch.Tensor],
        n_off: int,
        n_on: int,
        online_buffer: List[Dict[str, Any]],
        *,
        t_env: int,
    ) -> Tuple[Dict[str, torch.Tensor], Optional[torch.Tensor], Dict[str, float]]:
        """Return the (possibly exchanged) batch and the conservative-row mask.

        The conservative-row mask marks the rows that keep the conservative
        objective.  It is ``None`` in ``uniform`` mode, where the objective is
        applied to the whole batch as before.
        """
        mode_id = {"uniform": 0, "origin": 1, "dare": 2, "posterior": 3}[self.mode]
        info: Dict[str, float] = {"dare/mode": float(mode_id)}
        device = batch["obs"].device
        if self.mode == "uniform" or n_off == 0 or n_on == 0:
            if self.mode == "uniform":
                info["dare/conservative_frac"] = 1.0
                return batch, None, info
            # Without both pools there is nothing to exchange; fall back to the
            # origin-based assignment.
            mask = torch.zeros(n_off + n_on, dtype=torch.bool, device=device)
            mask[:n_off] = True
            info["dare/conservative_frac"] = float(n_off / max(n_off + n_on, 1))
            return batch, mask, info

        if self.mode == "origin":
            mask = torch.zeros(n_off + n_on, dtype=torch.bool, device=device)
            mask[:n_off] = True
            info["dare/conservative_frac"] = float(n_off / max(n_off + n_on, 1))
            self._log_exchange(info)
            return batch, mask, info

        # The buffer-level statistics are refreshed on the configured cadence
        # (the paper refreshes them every 1000 training steps).
        self._since_refresh += 1
        if self.params is None or (
            self.stats_refresh_steps > 0 and self._since_refresh >= self.stats_refresh_steps
        ):
            self.refresh_stats(online_buffer)
            self._since_refresh = 0

        d = self.deviation.row_deviation(batch).double()
        d_off = d[:n_off]
        d_on = d[n_off:]

        if self.mode == "posterior":
            post = self.params.posterior_offline(d)
            mask = (post >= self.posterior_threshold).to(torch.bool)
            info["dare/posterior_mean_off"] = float(post[:n_off].mean().item())
            info["dare/posterior_mean_on"] = float(post[n_off:].mean().item())
            info["dare/conservative_frac"] = float(mask.float().mean().item())
            info["dare/mean_d_off"] = float(d_off.mean().item())
            info["dare/mean_d_on"] = float(d_on.mean().item())
            self._log_exchange(info)
            return batch, mask, info

        # ---- dare: the exchange operation of Sec. 5.4
        perm, exch_info = build_exchange_permutation(
            d_off,
            d_on,
            self.params,
            k_max=self.k_max if self.k_max > 0 else None,
            select=self.select,
            generator=self.torch_gen,
            reverse=self.reverse,
        )
        exchanged = {key: value[perm] for key, value in batch.items()}
        mask = torch.zeros(n_off + n_on, dtype=torch.bool, device=device)
        mask[:n_off] = True
        info.update(exch_info)
        info["dare/conservative_frac"] = float(n_off / max(n_off + n_on, 1))
        info["dare/mean_d_off"] = float(d_off.mean().item())
        info["dare/mean_d_on"] = float(d_on.mean().item())
        info["dare/exchange_rate"] = float(
            exch_info.get("dare/k_exchanged", 0.0) / max(n_off + n_on, 1)
        )
        # Direct empirical check of Thm. 3 on the mini-batch: the mean gap
        # between the two pools must grow after the exchange.
        pooled = torch.cat([d_off, d_on])
        gap_before = abs(float(d_off.mean().item()) - float(d_on.mean().item()))
        gap_after = abs(
            float(pooled[perm][:n_off].mean().item())
            - float(pooled[perm][n_off:].mean().item())
        )
        info["dare/mean_gap_before"] = gap_before
        info["dare/mean_gap_after"] = gap_after
        info["dare/mean_gap_grew"] = float(gap_after > gap_before)
        self._log_exchange(info)
        return exchanged, mask, info

    def _log_exchange(self, info: Dict[str, float]) -> None:
        self.exchange_log.append(dict(info))
        for key, value in info.items():
            if key == "dare/mode":
                continue
            slot = self._acc.setdefault(key, [0.0, 0])
            slot[0] += float(value)
            slot[1] += 1

    def flush_stats(self) -> Dict[str, float]:
        """Interval summary of the exchange, written on the eval row.

        The per-step rows are not persisted by the JSONL logger (only forced
        eval rows are), so the controller keeps its own running aggregates.
        """
        out: Dict[str, float] = {}
        for key, (total, count) in self._acc.items():
            if count <= 0:
                continue
            out[f"{key}_interval_mean"] = float(total / count)
            out[f"{key}_total"] = float(total)
            out[f"{key}_n"] = float(count)
        self._acc = {}
        return out

    # --------------------------------------------------------------- reporting

    def state_dict(self) -> Dict[str, Any]:
        params = self.params
        return {
            "mode": self.mode,
            "stats_steps": self.stats_steps,
            "params": params.to_dict() if params is not None else None,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.stats_steps = int(state.get("stats_steps", 0))


def build_dare_controller(
    cfg: Dict[str, Any],
    learner,
    offline_data,
    *,
    seed: int = 0,
) -> Optional[DareController]:
    """Create the DARE controller for this run, or None when it is disabled.

    The behaviour reference is prepared here: the modes that score the
    deviation need a behaviour model fitted on the offline data, and that model
    has to exist before the first exchange.
    """
    block = dict(cfg.get("dare") or {})
    mode = str(block.get("mode", "off")).strip().lower()
    if mode in ("off", "none", "disabled", ""):
        return None
    controller = DareController(learner, cfg, offline_data, seed=seed)

    if controller._needs_deviation():
        ref = controller.behaviour_ref
        if ref == "bc":
            cache = block.get("behaviour_cache_dir") or cfg.get("behaviour_cache_dir")
            info = ensure_behaviour_reference(
                learner,
                offline_data,
                cache_path=str(cache) if cache else None,
                batch_size=int(cfg.get("batch_size", 128)),
                max_filled_steps=int(block.get("max_behaviour_filled_steps", 200_000)),
            )
            print(
                f"[dare] behaviour reference 'bc' ready "
                f"(cache={cache}, created_network={info['created_network']})",
                flush=True,
            )
        elif ref == "offline_policy" and getattr(learner, "offline_q_network", None) is None:
            raise RuntimeError(
                "dare.behaviour_ref='offline_policy' needs the frozen offline "
                "network; enable transfer.load_offline_nets"
            )
    print(
        f"[dare] mode={controller.mode} ref={controller.behaviour_ref} "
        f"stats_refresh={controller.stats_refresh_steps} k_max={controller.k_max} "
        f"select={controller.select} reverse={controller.reverse}",
        flush=True,
    )
    return controller
