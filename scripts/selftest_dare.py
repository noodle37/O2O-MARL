#!/usr/bin/env python3
"""Numerical checks for MaDARE-CQL."""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dare.exchange import ExchangeStatistics, balanced_exchange_roles, posterior_thresholds
from dare.learner import DareLearner

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'PASS' if condition else 'FAIL'}] {name}{' -- ' + detail if detail else ''}")
    if not condition:
        FAILURES.append(name)


def test_exchange() -> None:
    for mu0, mu1 in ((0.0, 1.0), (1.0, 0.0)):
        for sigma0, sigma1 in ((0.5, 1.5), (1.5, 0.5)):
            stats = ExchangeStatistics(mu0, sigma0, mu1, sigma1)
            thresholds = posterior_thresholds(stats)
            check("thresholds exist", thresholds is not None, str(stats))
            if thresholds is not None:
                lo, hi = sorted((mu0, mu1))
                check(
                    "stationary point lies outside class means",
                    not lo < thresholds["d_star"] < hi,
                    f"d_star={thresholds['d_star']:.4f}",
                )
    stats = ExchangeStatistics(1.0, 0.5, 0.0, 2.0)
    distances = np.linspace(-5.0, 5.0, 1001)
    origin = np.arange(1001) < 500
    valid = np.ones(1001, dtype=bool)
    roles, info = balanced_exchange_roles(
        distances, origin, valid, stats, np.random.default_rng(7), max_exchanges=7
    )
    check("balanced exchange obeys cap", info["dare/exchanged"] <= 7, str(info))
    changed = int((roles != origin).sum())
    check(
        "exchange changes two roles per swap",
        changed == 2 * int(info["dare/exchanged"]),
        f"changed={changed} info={info}",
    )
    degenerate = ExchangeStatistics(0.0, 1.0, 1.0, 1.0)
    same, no_exchange = balanced_exchange_roles(
        distances, origin, valid, degenerate, np.random.default_rng(7)
    )
    check("equal variances disable exchange", np.array_equal(same, origin))
    check("equal-variance count is zero", no_exchange["dare/exchanged"] == 0.0)


def synthetic_batch(b: int = 4, t: int = 6, n: int = 3, a: int = 5, obs_dim: int = 6):
    actions = torch.randint(0, 3, (b, t, n, 1))
    avail = torch.ones(b, t, n, a, dtype=torch.bool)
    avail[..., 3:] = False
    filled = torch.ones(b, t, 1)
    filled[:, -1] = 0.0
    terminated = torch.zeros(b, t, 1)
    terminated[:, -2] = 1.0
    return {
        "obs": torch.randn(b, t, n, obs_dim),
        "actions": actions,
        "state": torch.randn(b, t, 8),
        "avail_actions": avail,
        "reward": torch.randn(b, t, 1),
        "terminated": terminated,
        "filled": filled,
    }


def test_learner() -> None:
    learner = DareLearner(
        n_agents=3,
        n_actions=5,
        obs_dim=6,
        state_dim=8,
        raw_cql=True,
        moderate_lambda=False,
        num_ood_actions=3,
        cql_weight=0.1,
        online_cql_weight=0.1,
        device="cpu",
        stats_samples=32,
        stats_batch_size=4,
        reference_max_updates=1,
    )
    learner.dare_reference_trained = True
    captured: list[torch.Tensor | None] = []
    original = learner._compute_macql_loss

    def capture(mac_out, batch, chosen_tot, mask, weight=None):
        captured.append(weight)
        return original(mac_out, batch, chosen_tot, mask, weight)

    learner._compute_macql_loss = capture
    logs = learner.train_on_batch(
        synthetic_batch(), cql_weight=0.1, use_ovm=False, offline_bs=2, t_env=0
    )
    check("DARE loss is finite", np.isfinite(logs["loss"]), str(logs["loss"]))
    check("reference NLL is finite", np.isfinite(logs["dare/reference_nll"]))
    check("CQL role mask was passed", len(captured) == 1 and captured[0] is not None)
    if captured and captured[0] is not None:
        weights = captured[0]
        check("CQL role mask shape", tuple(weights.shape) == (4, 5, 1), str(weights.shape))
        check(
            "origin fallback keeps only offline CQL",
            bool((weights[:2] == 1).all() and (weights[2:] == 0).all()),
        )
    payload = learner.state_dicts()
    check("reference is checkpointed", "dare_reference" in payload)
    check("statistics interval remains configurable", learner.dare_stats_interval == 1000)


if __name__ == "__main__":
    test_exchange()
    test_learner()
    if FAILURES:
        raise SystemExit("DARE selftest failed: " + ", ".join(FAILURES))
    print("All DARE selftests passed")
