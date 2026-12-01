#!/usr/bin/env python3
# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Find out whether the online collection loop leaks threads.

Both CFPA runs grew their thread count roughly linearly with the number of
collection iterations, which points at ``training.rollout.collect_parallel``
rather than at the counterfactual evaluation.  This micro-test calls the
collection loop repeatedly against a stub environment and prints the process
thread count after each round.

Usage:
    python scripts/probe_collect_threads.py [iterations]
"""

from __future__ import annotations

import os
import sys
import threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.rollout import collect_parallel


class StubEnv:
    """Minimal environment: a fixed observation and an immediate termination."""

    def __init__(self, n_agents: int, obs_dim: int, state_dim: int, length: int) -> None:
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.length = length

    def reset(self):
        obs = {f"agent_{i}": np.zeros(self.obs_dim, dtype=np.float32) for i in range(self.n_agents)}
        info = {
            "legals": {
                f"agent_{i}": np.ones(14, dtype=np.float32) for i in range(self.n_agents)
            },
            "state": np.zeros(self.state_dim, dtype=np.float32),
        }
        return obs, info

    def step(self, actions):
        obs, info = self.reset()
        rewards = {f"agent_{i}": np.array(0.0, "float32") for i in range(self.n_agents)}
        terminal = {f"agent_{i}": np.array(True) for i in range(self.n_agents)}
        trunc = {f"agent_{i}": np.array(False) for i in range(self.n_agents)}
        return obs, rewards, terminal, trunc, info


class StubLearner:
    """The bits of the learner API that ``collect_parallel`` actually uses."""

    def __init__(self, n_agents: int, n_actions: int) -> None:
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.device = "cpu"

    def new_episode_state(self):
        return {"rnn": {}, "last": {}}

    def select_actions_eval(self, observations, legals, eps, state=None, **kwargs):
        return {agent: 0 for agent in observations}


def main() -> int:
    iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    envs = [StubEnv(5, 80, 120, 3) for _ in range(8)]
    learner = StubLearner(5, 14)
    print(f"start threads={threading.active_count()}")
    for i in range(iterations):
        collect_parallel(envs, learner, 0.0)
        if i % 5 == 0 or i == iterations - 1:
            print(f"after {i + 1:>3} iterations: threads={threading.active_count()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
