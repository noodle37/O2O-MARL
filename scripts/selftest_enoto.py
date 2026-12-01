#!/usr/bin/env python3
"""Numerical and state-management checks for MaENOTO."""

from __future__ import annotations

import copy
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from enoto.learner import ENOTOLearner
from enoto.targets import sunrise_confidence, weighted_min_pair
from training.rollout import stack_episodes

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'PASS' if condition else 'FAIL'}] {name}{' -- ' + detail if detail else ''}")
    if not condition:
        FAILURES.append(name)


def make_batch(b: int = 3, t: int = 6, n: int = 3, a: int = 5, ensemble: int = 3):
    avail = torch.ones(b, t, n, a, dtype=torch.bool)
    avail[..., 3:] = False
    filled = torch.ones(b, t, 1)
    filled[:, -1] = 0.0
    terminated = torch.zeros(b, t, 1)
    terminated[:, -2] = 1.0
    return {
        "obs": torch.randn(b, t, n, 6),
        "actions": torch.randint(0, 3, (b, t, n, 1)),
        "state": torch.randn(b, t, 8),
        "avail_actions": avail,
        "reward": torch.randn(b, t, 1),
        "terminated": terminated,
        "filled": filled,
        "enoto_bootstrap": (torch.rand(b, t, ensemble) > 0.25).float(),
    }


def test_targets() -> None:
    values = torch.tensor([1.0, 3.0, 5.0])
    wmp = weighted_min_pair(values)
    check("WeightedMinPair matches hand calculation", torch.allclose(wmp, torch.tensor(5.0 / 3.0)), str(wmp))
    pair = weighted_min_pair(torch.tensor([2.0, 7.0]))
    check("two-member WMP equals MinQ", torch.allclose(pair, torch.tensor(2.0)))
    weights, std = sunrise_confidence(values, temperature=2.0)
    check("SUNRISE weights stay in [0.5, 1]", 0.5 <= float(weights) <= 1.0, str(weights))
    zero_weight, zero_std = sunrise_confidence(torch.ones(3), temperature=2.0)
    check("zero disagreement has unit confidence", torch.allclose(zero_weight, torch.tensor(1.0)))
    check("zero disagreement has zero std", torch.allclose(zero_std, torch.tensor(0.0)))


def main() -> None:
    test_targets()
    torch.manual_seed(23)
    learner = ENOTOLearner(
        n_agents=3,
        n_actions=5,
        obs_dim=6,
        state_dim=8,
        ensemble_size=3,
        candidate_count=3,
        raw_cql=True,
        moderate_lambda=False,
        cql_weight=0.1,
        num_ood_actions=2,
        target_update_interval=1,
        device="cpu",
        bootstrap_p=0.5,
    )
    check(
        "members have independent initialization",
        any(
            not torch.equal(learner.q_networks[0].fc1.weight, learner.q_networks[i].fc1.weight)
            for i in range(1, learner.ensemble_size)
        ),
    )
    before = [copy.deepcopy(q.state_dict()) for q in learner.q_networks]
    offline_logs = learner.train_on_batch(make_batch(), cql_weight=0.1, episode_delta=1)
    check("offline ensemble loss is finite", np.isfinite(offline_logs["loss"]), str(offline_logs))
    check("offline CQL is active", offline_logs["cql_loss"] != 0.0)
    check(
        "all members train",
        all(
            any(not torch.equal(before[i][k], learner.q_networks[i].state_dict()[k]) for k in before[i])
            for i in range(learner.ensemble_size)
        ),
    )
    check(
        "all target members synchronize",
        all(
            torch.equal(learner.q_networks[i].fc1.weight, learner.target_q_networks[i].fc1.weight)
            for i in range(learner.ensemble_size)
        ),
    )
    learner.prepare_online_start()
    online_logs = learner.train_on_batch(make_batch(), cql_weight=0.0, episode_delta=1)
    check("online ensemble loss is finite", np.isfinite(online_logs["loss"]), str(online_logs))
    check("online CQL is removed", online_logs["cql_loss"] == 0.0)
    check(
        "online SUNRISE confidence is bounded",
        0.5 <= online_logs["enoto/confidence"] <= 1.0,
    )

    episode = {
        "length": 2,
        "steps": [
            {
                "obs": np.random.randn(3, 6).astype(np.float32),
                "actions": np.zeros(3, dtype=np.int64),
                "state": np.random.randn(8).astype(np.float32),
                "reward": 0.1,
                "terminated": 0.0,
                "legals": np.ones((3, 5), dtype=np.float32),
            }
            for _ in range(2)
        ],
    }
    learner.register_episode(episode)
    stacked = stack_episodes([episode], 6, torch.device("cpu"))
    check("persistent bootstrap reaches batch", tuple(stacked["enoto_bootstrap"].shape) == (1, 6, 3))
    check(
        "episode mask is preserved exactly",
        np.array_equal(stacked["enoto_bootstrap"][0, 0].numpy(), episode["steps"][0]["enoto_bootstrap"]),
    )

    observations = {f"agent_{i}": np.random.randn(6).astype(np.float32) for i in range(3)}
    legals = {f"agent_{i}": np.array([1, 1, 1, 0, 0], dtype=np.float32) for i in range(3)}
    env_state = np.random.randn(8).astype(np.float32)
    rollout_state = learner.new_episode_state()
    trace: dict = {}
    actions = learner.select_actions_eval(
        observations, legals, 0.0, state=rollout_state, trace=trace, env_state=env_state
    )
    check("UCB rollout returns legal joint actions", all(0 <= a < 3 for a in actions.values()))
    check("UCB diagnostics are finite", np.isfinite(trace["enoto/ucb_score"]))
    check("UCB uses configured candidate set", 0 <= trace["enoto/candidate_index"] < 3)
    check(
        "ensemble RNNs use executed history",
        all(rollout_state["last"][agent] == action for agent, action in actions.items()),
    )
    learner.reset_eval_hidden()
    eval_trace: dict = {}
    learner.select_actions_eval(observations, legals, 0.0, trace=eval_trace, env_state=env_state)
    check("evaluation uses the greedy candidate", eval_trace["enoto/candidate_index"] == 0.0)
    payload = learner.state_dicts()
    check("checkpoint stores every member", len(payload["enoto_q_networks"]) == 3)
    check("checkpoint stores actor", "enoto_actor" in payload)


if __name__ == "__main__":
    main()
    if FAILURES:
        raise SystemExit("ENOTO selftest failed: " + ", ".join(FAILURES))
    print("All ENOTO selftests passed")
