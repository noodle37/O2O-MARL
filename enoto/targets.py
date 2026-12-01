"""Ensemble target reductions used by ENOTO and SUNRISE."""

from __future__ import annotations

import torch


def weighted_min_pair(values: torch.Tensor, dim: int = 0) -> torch.Tensor:
    count = values.shape[dim]
    if count < 2:
        raise ValueError("WeightedMinPair requires at least two ensemble members")
    pairs = [
        torch.minimum(values.select(dim, i), values.select(dim, j))
        for i in range(count - 1)
        for j in range(i + 1, count)
    ]
    return torch.stack(pairs, dim=0).mean(dim=0)


def sunrise_confidence(
    target_values: torch.Tensor, temperature: float, dim: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    if temperature <= 0:
        raise ValueError("SUNRISE temperature must be positive")
    std = target_values.std(dim=dim, unbiased=False)
    return torch.sigmoid(-std * temperature) + 0.5, std
