"""Posterior-induced balanced exchange from DARE, independent of tensor frameworks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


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
