# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""DARE exchange utilities.

This module carries two independent DARE implementations that share the
``dare`` package:

* Upstream (``ExchangeStatistics`` / ``posterior_thresholds`` /
  ``balanced_exchange_roles``) -- posterior-induced balanced exchange for the
  ``dare.learner`` learner, independent of tensor frameworks.
* Local (``ExchangeParams`` / ``select_exchange_candidates`` /
  ``build_exchange_permutation``) -- the exchange rule of Sec. 5 of
  arXiv:2511.03828 for the ``dare.controller`` controller.  The paper works in
  a continuous single-agent setting where the behavioural deviation is
  d(s, a) = ||a - a_b(s)||_2 measured against a behaviour model trained on the
  offline dataset.  This implementation keeps the paper's statistics and
  decision rule verbatim and only changes the units:

    * the deviation is supplied by the caller (see ``dare.behaviour``), and
    * the samples that carry a deviation are episodes rather than single
      transitions, because a PyMARL episode is the atomic unit of the
      recurrent agent's state.

  Notation follows the paper:
    class 0 = offline samples  (mu0, sigma0, rho0)
    class 1 = online samples   (mu1, sigma1, rho1)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Upstream: posterior-induced balanced exchange (dare.learner)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExchangeStatistics:
    mu0: float
    sigma0: float
    mu1: float
    sigma1: float

    def to_dict(self) -> dict[str, float]:
        return {
            "mu0": float(self.mu0),
            "sigma0": float(self.sigma0),
            "mu1": float(self.mu1),
            "sigma1": float(self.sigma1),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ExchangeStatistics":
        return cls(**{key: float(payload[key]) for key in ("mu0", "sigma0", "mu1", "sigma1")})


def posterior_thresholds(stats: ExchangeStatistics, eps: float = 1e-8) -> dict[str, float] | None:
    if min(stats.sigma0, stats.sigma1) < 0.0:
        raise ValueError("class standard deviations must be non-negative")
    delta_mu = float(np.sign(stats.mu0 - stats.mu1))
    delta_sigma = float(np.sign(stats.sigma0 - stats.sigma1))
    if delta_mu == 0.0 or delta_sigma == 0.0:
        return None
    var0 = max(stats.sigma0**2, eps)
    var1 = max(stats.sigma1**2, eps)
    denominator = 1.0 / var1 - 1.0 / var0
    if abs(denominator) < eps:
        return None
    d_star = (stats.mu1 / var1 - stats.mu0 / var0) / denominator
    tau = 0.5 * (stats.mu0 + stats.mu1)
    tau_side = 2.0 * d_star - tau
    if not np.isfinite([d_star, tau, tau_side]).all():
        return None
    return {
        "delta_mu": delta_mu,
        "delta_sigma": delta_sigma,
        "d_star": float(d_star),
        "tau": float(tau),
        "tau_side": float(tau_side),
    }


def balanced_exchange_roles(
    distances: np.ndarray,
    offline_origin: np.ndarray,
    valid: np.ndarray,
    stats: ExchangeStatistics,
    rng: np.random.Generator,
    max_exchanges: int = 0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Return the conservative-role mask; samples and trajectories never move."""
    d = np.asarray(distances, dtype=np.float64)
    origin = np.asarray(offline_origin, dtype=bool)
    valid = np.asarray(valid, dtype=bool)
    if d.shape != origin.shape or d.shape != valid.shape:
        raise ValueError(f"shape mismatch: d={d.shape}, origin={origin.shape}, valid={valid.shape}")
    roles = origin.copy()
    info: dict[str, float] = {
        "dare/exchanged": 0.0,
        "dare/candidates_off_to_on": 0.0,
        "dare/candidates_on_to_off": 0.0,
    }
    thresholds = posterior_thresholds(stats)
    if thresholds is None:
        return roles, info
    dm = thresholds["delta_mu"]
    ds = thresholds["delta_sigma"]
    tau = thresholds["tau"]
    side = thresholds["tau_side"]
    side_region = dm * ds * (d - side) > 0.0
    off_to_on = valid & origin & side_region & (dm * (d - tau) < 0.0)
    on_to_off = valid & ~origin & side_region & (dm * (d - tau) > 0.0)
    off_indices = np.flatnonzero(off_to_on)
    on_indices = np.flatnonzero(on_to_off)
    count = min(off_indices.size, on_indices.size)
    if max_exchanges > 0:
        count = min(count, int(max_exchanges))
    info.update(
        {
            "dare/exchanged": float(count),
            "dare/candidates_off_to_on": float(off_indices.size),
            "dare/candidates_on_to_off": float(on_indices.size),
            "dare/tau": float(tau),
            "dare/tau_side": float(side),
            "dare/d_star": float(thresholds["d_star"]),
            "dare/delta_mu": float(dm),
            "dare/delta_sigma": float(ds),
        }
    )
    if count:
        off_selected = rng.choice(off_indices, size=count, replace=False)
        on_selected = rng.choice(on_indices, size=count, replace=False)
        roles.flat[off_selected] = False
        roles.flat[on_selected] = True
    info["dare/conservative_fraction"] = float(roles[valid].mean()) if valid.any() else 0.0
    return roles, info


# ---------------------------------------------------------------------------
# Local: sample-level constraint relaxation exchange rule (dare.controller)
# ---------------------------------------------------------------------------

_EPS = 1e-12


def _sign(x: float) -> float:
    """Three-valued sign, matching the paper's delta_mu / delta_sigma."""
    if x > 0:
        return 1.0
    if x < 0:
        return -1.0
    return 0.0


@dataclass(frozen=True)
class ExchangeParams:
    """Buffer-level statistics and the thresholds they induce (Sec. 5.2).

    ``tau`` is the midpoint of the class means, ``d_star`` the stationary point
    of the posterior's quadratic term and ``tau_side`` its reflection of ``tau``
    about ``d_star``.  ``side_sign`` is the effective multiplier of the
    variance-dominated side condition; it differs from
    ``delta_mu * delta_sigma`` only in the degenerate case where the two class
    variances coincide (see ``from_stats``).
    """

    mu_off: float
    sigma_off: float
    mu_on: float
    sigma_on: float
    rho_off: float
    rho_on: float
    tau: float
    d_star: float
    tau_side: float
    delta_mu: float
    delta_sigma: float
    side_sign: float
    degenerate_sigma: bool

    @classmethod
    def from_stats(
        cls,
        mu_off: float,
        sigma_off: float,
        mu_on: float,
        sigma_on: float,
        rho_off: float = 0.5,
        rho_on: float = 0.5,
        rel_eps: float = 1e-6,
    ) -> "ExchangeParams":
        """Induce tau, d_star and tau_side from the class-conditional stats.

        Follows Eqs. 5-7 of the paper.  The stationary point of the posterior's
        quadratic term is

            d* = (mu1 / sigma1^2 - mu0 / sigma0^2) / (1 / sigma1^2 - 1 / sigma0^2),

        which Thm. 2 shows never lies inside (mu0, mu1), so the posterior stays
        strictly monotone there and any threshold in that interval separates
        the two classes consistently.  The paper therefore takes the symmetric
        midpoint tau and reflects it about d* to get tau_side.
        """
        s0 = max(float(sigma_off), _EPS)
        s1 = max(float(sigma_on), _EPS)
        m0 = float(mu_off)
        m1 = float(mu_on)
        tau = 0.5 * (m0 + m1)
        delta_mu = _sign(m0 - m1)

        scale = max(s0, s1)
        degenerate = abs(s0 - s1) <= rel_eps * scale

        if degenerate:
            # sigma0 == sigma1 makes the posterior's quadratic term vanish, so
            # the posterior is monotone everywhere and there is no
            # variance-dominated side region.  The paper's rule then degenerates
            # to plain mean-midpoint separation, which is what the side
            # condition has to encode here: it must hold for every d >= 0.
            # side_sign = +1 with tau_side = -inf gives +inf > 0 for every
            # finite d, i.e. the side condition is vacuously satisfied.
            d_star = math.inf
            tau_side = -math.inf
            delta_sigma = 0.0
            side_sign = 1.0
        else:
            delta_sigma = _sign(s0 - s1)
            inv0 = 1.0 / (s0 * s0)
            inv1 = 1.0 / (s1 * s1)
            denom = inv1 - inv0
            d_star = (m1 * inv1 - m0 * inv0) / denom
            tau_side = 2.0 * d_star - tau
            side_sign = delta_mu * delta_sigma

        return cls(
            mu_off=m0,
            sigma_off=s0,
            mu_on=m1,
            sigma_on=s1,
            rho_off=float(rho_off),
            rho_on=float(rho_on),
            tau=tau,
            d_star=d_star,
            tau_side=tau_side,
            delta_mu=delta_mu,
            delta_sigma=delta_sigma,
            side_sign=side_sign,
            degenerate_sigma=degenerate,
        )

    # ------------------------------------------------------------------ poster

    def posterior_offline(self, d: torch.Tensor) -> torch.Tensor:
        """P(C = 0 | D = d): the Bayes-optimal posterior of Eq. 3.

        C = 0 is the offline class, so a large value means "this sample looks
        offline-like and should keep the conservative constraint".
        """
        d = torch.as_tensor(d, dtype=torch.float64)
        s0 = max(self.sigma_off, _EPS)
        s1 = max(self.sigma_on, _EPS)
        ratio = (self.rho_on * s0) / max(self.rho_off * s1, _EPS)
        exponent = -(d - self.mu_on) ** 2 / (2.0 * s1**2) + (d - self.mu_off) ** 2 / (
            2.0 * s0**2
        )
        return 1.0 / (1.0 + ratio * torch.exp(exponent))

    # ------------------------------------------------------------ exchange rule

    def _side_ok(self, d: torch.Tensor) -> torch.Tensor:
        """Variance-dominated side condition of Sec. 5.3."""
        return self.side_sign * (d - self.tau_side) > 0

    def offline_to_online_mask(self, d: torch.Tensor) -> torch.Tensor:
        """Offline-class samples that must be re-labelled as online-like.

        Sec. 5.3: an element of class C = 0 is exchanged to class C = 1 iff
        delta_mu * delta_sigma * (d - tau_side) > 0 and delta_mu * (d - tau) < 0.
        """
        d = torch.as_tensor(d, dtype=torch.float64)
        if self.delta_mu == 0.0:
            return torch.zeros_like(d, dtype=torch.bool)
        return (self.delta_mu * (d - self.tau) < 0) & self._side_ok(d)

    def online_to_offline_mask(self, d: torch.Tensor) -> torch.Tensor:
        """Online-class samples that must be re-labelled as offline-like.

        Sec. 5.3: an element of class C = 1 is exchanged to class C = 0 iff
        delta_mu * delta_sigma * (d - tau_side) > 0 and delta_mu * (d - tau) > 0.
        """
        d = torch.as_tensor(d, dtype=torch.float64)
        if self.delta_mu == 0.0:
            return torch.zeros_like(d, dtype=torch.bool)
        return (self.delta_mu * (d - self.tau) > 0) & self._side_ok(d)

    # ------------------------------------------------------------------ report

    def to_dict(self) -> Dict[str, float]:
        return {
            "dare/mu_off": float(self.mu_off),
            "dare/sigma_off": float(self.sigma_off),
            "dare/mu_on": float(self.mu_on),
            "dare/sigma_on": float(self.sigma_on),
            "dare/tau": float(self.tau),
            "dare/d_star": float(self.d_star),
            "dare/tau_side": float(self.tau_side),
            "dare/delta_mu": float(self.delta_mu),
            "dare/delta_sigma": float(self.delta_sigma),
            "dare/side_sign": float(self.side_sign),
            "dare/degenerate_sigma": float(self.degenerate_sigma),
        }


def select_exchange_candidates(
    cand: torch.Tensor,
    values: torch.Tensor,
    k: int,
    *,
    select: str = "random",
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Pick ``k`` candidate indices out of the boolean mask ``cand``.

    Sec. 5.4: "only K samples are selected from that pool, either randomly or
    according to the ordering of the behavioral distance d".
    """
    idx = torch.nonzero(cand, as_tuple=False).flatten()
    n = int(idx.numel())
    if k <= 0 or n == 0:
        return idx[:0]
    k = min(k, n)
    if select == "extreme":
        # The most deviant candidates of the pool.
        order = torch.argsort(values[idx])
        return idx[order[-k:]]
    if select == "conservative":
        # The least deviant candidates of the pool.
        order = torch.argsort(values[idx])
        return idx[order[:k]]
    # The random draw runs on the CPU generator so the exchange stream stays
    # reproducible and independent of the device the batch lives on.
    perm = torch.randperm(n, generator=generator, device="cpu")[:k].to(idx.device)
    return idx[perm]


def build_exchange_permutation(
    d_off: torch.Tensor,
    d_on: torch.Tensor,
    params: ExchangeParams,
    *,
    k_max: Optional[int] = None,
    select: str = "random",
    generator: Optional[torch.Generator] = None,
    reverse: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Apply the DARE exchange operation to a mini-batch split into two pools.

    Args:
        d_off: per-sample deviation of the offline-origin pool, shape [n_off].
        d_on: per-sample deviation of the online-origin pool, shape [n_on].
        params: buffer-level exchange parameters.
        k_max: optional cap on the number of swapped samples per direction.
        select: "random" | "extreme" | "conservative".
        reverse: curiosity-style assignment (Sec. 7.6): swap the two candidate
            pools so that online-like samples are made conservative and
            offline-like samples are made adaptive.

    Returns:
        ``(perm, info)`` where ``perm`` is a permutation of
        ``arange(n_off + n_on)`` such that ``merged[perm]`` holds the exchanged
        batch: the first ``n_off`` positions are the offline-like pool and the
        rest the online-like pool.
    """
    n_off = int(d_off.numel())
    n_on = int(d_on.numel())
    device = d_off.device
    perm = torch.arange(n_off + n_on, dtype=torch.long, device=device)
    info: Dict[str, float] = {
        "dare/cand_off_to_on": 0.0,
        "dare/cand_on_to_off": 0.0,
        "dare/k_exchanged": 0.0,
    }
    if n_off == 0 or n_on == 0:
        return perm, info

    if not reverse:
        cand_off = params.offline_to_online_mask(d_off)
        cand_on = params.online_to_offline_mask(d_on)
    else:
        # Reversed assignment: the roles of the two pools are exchanged.
        cand_off = params.online_to_offline_mask(d_off)
        cand_on = params.offline_to_online_mask(d_on)

    n_cand_off = int(cand_off.sum().item())
    n_cand_on = int(cand_on.sum().item())
    info["dare/cand_off_to_on"] = float(n_cand_off)
    info["dare/cand_on_to_off"] = float(n_cand_on)

    k = min(n_cand_off, n_cand_on)
    if k_max is not None and k_max > 0:
        k = min(k, int(k_max))
    if k <= 0:
        return perm, info

    sel_off = select_exchange_candidates(
        cand_off, d_off, k, select=select, generator=generator
    )
    sel_on = select_exchange_candidates(
        cand_on, d_on, k, select=select, generator=generator
    )
    k = int(sel_off.numel())
    if k == 0:
        return perm, info

    # Swap the two selected sets: every selected offline row is replaced by a
    # selected online row and vice versa.  The result is a permutation, so no
    # sample is duplicated and the batch keeps its size.
    perm[sel_off] = n_off + sel_on
    perm[n_off + sel_on] = sel_off
    info["dare/k_exchanged"] = float(k)
    return perm, info
