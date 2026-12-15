# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Prior-guided exploration distributions for the online rollout.

At every decision point the rollout already holds two distributions over the
legal actions of one agent, and neither of them needs a new network:

    pi_cur = masked softmax of the per-agent Q of the policy being trained
    pi_ref = masked softmax of the per-agent Q of the frozen offline reference

Both live on the same support (the legal actions of that agent), so their
divergence is meaningful.  The divergence is used as a bounded gate on the
exploration probability: the Jensen-Shannon divergence is used because it
lives in [0, ln 2] by construction, so no truncation threshold is needed and
the gate cannot saturate.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch

LOG2 = math.log(2.0)
TINY = 1e-12


def masked_softmax(
    q: torch.Tensor, legal: torch.Tensor, temperature: float
) -> torch.Tensor:
    """Softmax over the legal actions only; illegal actions get zero mass."""
    if not temperature > 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    logits = (q / float(temperature)).masked_fill(~legal, -1e9)
    return torch.softmax(logits, dim=-1)


def js_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon divergence of two distributions, in [0, ln 2]."""
    m = 0.5 * (p + q)
    kl_pm = (p * (p.clamp_min(TINY).log() - m.clamp_min(TINY).log())).sum(dim=-1)
    kl_qm = (q * (q.clamp_min(TINY).log() - m.clamp_min(TINY).log())).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm)


def normalised_js(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon divergence rescaled to [0, 1]."""
    return (js_divergence(p, q) / LOG2).clamp(0.0, 1.0)


def normalised_entropy(p: torch.Tensor, n_legal: torch.Tensor) -> torch.Tensor:
    """Entropy of p over its support, rescaled by ln(n_legal) into [0, 1]."""
    entropy = -(p.clamp_min(TINY) * p.clamp_min(TINY).log()).sum(dim=-1)
    denominator = torch.log(n_legal.clamp(min=2).to(p.dtype))
    return (entropy / denominator.clamp(min=1e-8)).clamp(0.0, 1.0)


def sample_action(probs: torch.Tensor) -> int:
    """Categorical sample over the action axis of a single-agent distribution."""
    values = probs.detach().float().cpu().numpy()
    total = float(values.sum())
    if not total > 0.0:
        return int(np.argmax(values))
    draw = float(np.random.rand()) * total
    index = int(np.searchsorted(np.cumsum(values), draw))
    return min(index, values.size - 1)


class PriorMixStats:
    """Running sums of the quantities the prior-mix exploration produces.

    The report is windowed: report() returns the means over the decisions
    recorded since the previous call and clears the accumulator, so the online
    loop can write one row per evaluation.
    """

    def __init__(self) -> None:
        self._sums: Dict[str, float] = {}
        self._count = 0

    def record(self, **values: float) -> None:
        for key, value in values.items():
            self._sums[key] = self._sums.get(key, 0.0) + float(value)
        self._count += 1

    def report(self) -> Dict[str, float]:
        count = float(self._count)
        if count <= 0.0:
            return {}
        out = {
            f"sage/prior_mix_{key}_mean": value / count
            for key, value in self._sums.items()
        }
        out["sage/prior_mix_decisions"] = count
        self._sums = {}
        self._count = 0
        return out
