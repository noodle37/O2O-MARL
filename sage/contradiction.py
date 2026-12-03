"""Insertion-time TD statistics and per-skill contradiction weights."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


class ContradictionSignal:
    def __init__(
        self,
        n_skills: int,
        *,
        ema_rate: float = 0.1,
        rho_min: float = 0.01,
        shrinkage_count: int = 1000,
    ):
        self.n_skills = int(n_skills)
        self.ema_rate = float(ema_rate)
        self.rho_min = float(rho_min)
        self.shrinkage_count = int(shrinkage_count)
        self.skill_baselines = np.ones(self.n_skills, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self.skill_emas = np.full(self.n_skills, np.nan, dtype=np.float64)
        self.counts = np.zeros(self.n_skills, dtype=np.int64)
        self.sigma = np.ones(self.n_skills, dtype=np.float64)
        self.weights = np.ones(self.n_skills, dtype=np.float64)
        self.denominator = 1.0
        self._counts_at_update = np.zeros(self.n_skills, dtype=np.int64)

    def set_baselines(
        self, skill_baselines: np.ndarray, global_baseline: float | None = None
    ) -> None:
        del global_baseline
        values = np.asarray(skill_baselines, dtype=np.float64)
        if values.shape != (self.n_skills,):
            raise ValueError(f"Expected {self.n_skills} TD baselines, got {values.shape}")
        if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
            raise ValueError("Every per-skill TD baseline must be finite and positive")
        self.skill_baselines = values.copy()

    @staticmethod
    def _ema(previous: float, value: float, rate: float) -> float:
        if not np.isfinite(previous):
            return float(value)
        return float((1.0 - rate) * previous + rate * value)

    def insert(self, skills: np.ndarray, td2: np.ndarray) -> int:
        labels = np.asarray(skills, dtype=np.int64).reshape(-1)
        values = np.asarray(td2, dtype=np.float64).reshape(-1)
        if labels.shape != values.shape:
            raise ValueError("Skill labels and insertion TD errors must have the same shape")
        for skill, value in zip(labels, values):
            if not np.isfinite(value):
                raise ValueError("Insertion TD errors must be finite")
            skill = int(skill)
            if skill < 0 or skill >= self.n_skills:
                raise ValueError(f"Invalid skill label: {skill}")
            self.skill_emas[skill] = self._ema(
                self.skill_emas[skill], float(value), self.ema_rate
            )
            self.counts[skill] += 1
        return int(labels.size)

    def update_weights(self) -> None:
        active = self.counts > 0
        if not np.any(active):
            self.denominator = 1.0
            return
        frequencies = self.counts[active].astype(np.float64)
        frequencies /= frequencies.sum()
        ratios = self.skill_emas[active] / self.skill_baselines[active]
        self.denominator = float(np.sum(frequencies * ratios))
        for skill in range(self.n_skills):
            count = int(self.counts[skill])
            if count == 0:
                self.sigma[skill] = 1.0
                self.weights[skill] = 1.0
                continue
            if count == int(self._counts_at_update[skill]):
                continue
            numerator = self.skill_emas[skill] / self.skill_baselines[skill]
            sigma = numerator / max(float(self.denominator), 1e-12)
            self.sigma[skill] = float(sigma)
            raw = float(np.clip(1.0 / max(sigma, 1e-12), self.rho_min, 1.0))
            prior = float(self.shrinkage_count)
            self.weights[skill] = (count * raw + prior) / (count + prior)
            self._counts_at_update[skill] = count

    def state_dict(self) -> Dict[str, Any]:
        return {
            "skill_baselines": self.skill_baselines.copy(),
            "skill_emas": self.skill_emas.copy(),
            "counts": self.counts.copy(),
            "sigma": self.sigma.copy(),
            "weights": self.weights.copy(),
            "denominator": float(self.denominator),
            "counts_at_update": self._counts_at_update.copy(),
        }

    def load_state_dict(self, payload: Dict[str, Any]) -> None:
        self.set_baselines(payload["skill_baselines"])
        self.skill_emas = np.asarray(payload["skill_emas"], dtype=np.float64).copy()
        self.counts = np.asarray(payload["counts"], dtype=np.int64).copy()
        self.sigma = np.asarray(payload["sigma"], dtype=np.float64).copy()
        self.weights = np.asarray(payload["weights"], dtype=np.float64).copy()
        self.denominator = float(payload.get("denominator", 1.0))
        self._counts_at_update = np.asarray(
            payload["counts_at_update"], dtype=np.int64
        ).copy()
