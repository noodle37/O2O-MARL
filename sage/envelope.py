"""Aggregate offline-replay and protection schedules for SAGE."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


class SAGEEnvelope:
    def __init__(
        self,
        *,
        offline_start: float = 0.5,
        offline_end: float = 0.1,
        early_fraction: float = 0.2,
        protection_start: float = 0.1,
        protection_end: float = 0.01,
        late_fraction: float = 0.5,
        degrading_delta: float = -0.02,
        plateau_delta: float = 0.005,
        feedback: bool = True,
    ):
        self.offline_start = float(offline_start)
        self.offline_end = float(offline_end)
        self.early_fraction = float(early_fraction)
        self.protection_start = float(protection_start)
        self.protection_end = float(protection_end)
        self.late_fraction = float(late_fraction)
        self.degrading_delta = float(degrading_delta)
        self.plateau_delta = float(plateau_delta)
        self.feedback = bool(feedback)
        self.reset()

    def reset(self) -> None:
        self.gain = 1.0
        self.win_rates: List[float] = []
        self.last_delta = 0.0
        self.trend_ready = False

    def offline_fraction(self, t_env: int, t_max: int) -> float:
        horizon = max(float(t_max) * self.early_fraction, 1.0)
        fraction = min(max(float(t_env) / horizon, 0.0), 1.0)
        return self.offline_start + (self.offline_end - self.offline_start) * fraction

    def base_protection(self, t_env: int, t_max: int) -> float:
        fraction = min(max(float(t_env) / max(float(t_max), 1.0), 0.0), 1.0)
        return self.protection_start + (
            self.protection_end - self.protection_start
        ) * fraction

    def protection_weight(self, t_env: int, t_max: int) -> float:
        return self.base_protection(t_env, t_max) * self.gain

    def update(self, win_rate: float, t_env: int, t_max: int) -> None:
        self.win_rates.append(float(win_rate))
        if len(self.win_rates) < 10:
            return
        recent = float(np.mean(self.win_rates[-5:]))
        previous = float(np.mean(self.win_rates[-10:-5]))
        self.last_delta = recent - previous
        self.trend_ready = True
        if not self.feedback:
            return
        if t_env < self.early_fraction * t_max:
            if self.last_delta < self.degrading_delta:
                self.gain = min(1.5 * self.gain, 2.0)
        elif t_env >= self.late_fraction * t_max:
            if abs(self.last_delta) <= self.plateau_delta:
                self.gain = max(0.8 * self.gain, 0.1)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "gain": float(self.gain),
            "win_rates": list(self.win_rates),
            "last_delta": float(self.last_delta),
            "trend_ready": bool(self.trend_ready),
            "feedback": bool(self.feedback),
        }

    def load_state_dict(self, payload: Dict[str, Any]) -> None:
        self.gain = float(payload["gain"])
        self.win_rates = [float(value) for value in payload["win_rates"]]
        self.last_delta = float(payload["last_delta"])
        self.trend_ready = bool(payload["trend_ready"])
        # feedback is a config-level setting; a checkpoint must not override it.
