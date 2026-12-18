#!/usr/bin/env python3
"""Numerical checks for the KL-support-boundary joint exploration."""

from __future__ import annotations

import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qmix.joint_explore import (
    BoundaryExploreSettings,
    JointExploreStats,
    boundary_action_support,
    boundary_teacher_inverse_probs,
)
from qmix.policy import EvalPolicyMixin

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'PASS' if condition else 'FAIL'}] {name}{' -- ' + detail if detail else ''}")
    if not condition:
        FAILURES.append(name)


class FixedQ(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.register_buffer("table", torch.tensor(table, dtype=torch.float32))
        self.n_agents = int(self.table.shape[0])

    def initial_state(self, batch_size, device):
        return torch.zeros(batch_size, 1, device=device)

    def forward(self, obs_in, hidden):
        agent_idx = int(obs_in[0, -self.n_agents:].argmax().item())
        return self.table[agent_idx].unsqueeze(0), hidden


class StubBoundaryPolicy(EvalPolicyMixin):
    def __init__(self, q_table, ref_table, settings, alpha=1.0):
        self.device = torch.device("cpu")
        self.n_agents = int(np.asarray(q_table).shape[0])
        self.n_actions = int(np.asarray(q_table).shape[1])
        self.add_agent_id_to_obs = True
        self.alpha = float(alpha)
        self.explore_mode = "boundary_joint"
        self.sequential_explore = False
        self.q_network = FixedQ(q_table)
        self.offline_q_network = FixedQ(ref_table)
        self.boundary_settings = settings
        self.joint_explore_stats = JointExploreStats()

    def reset_eval(self):
        self.eval_rnn = {
            f"agent_{i}": self.q_network.initial_state(1, self.device)
            for i in range(self.n_agents)
        }
        self.eval_last_actions = {}
        self.eval_offline_rnn = {
            f"agent_{i}": self.offline_q_network.initial_state(1, self.device)
            for i in range(self.n_agents)
        }
        self.eval_offline_last_actions = {}
        self.eval_frozen_rnn = {
            f"agent_{i}": self.offline_q_network.initial_state(1, self.device)
            for i in range(self.n_agents)
        }


def main() -> None:
    torch.manual_seed(0)
    np.random.seed(0)

    # 1. Settings validation and probability normalisation.
    for kwargs in ({"top_k": 2}, {"beta": -0.1}, {"max_agents": 0}):
        try:
            BoundaryExploreSettings(**kwargs)
            ok = False
        except ValueError:
            ok = True
        check(f"reject invalid settings {kwargs}", ok)
    spec = BoundaryExploreSettings(max_agents=3, count_probs=(1.0, 2.0, 1.0))
    check(
        "count_probs normalised",
        np.allclose(spec.count_probs, (0.25, 0.5, 0.25)),
        str(spec.count_probs),
    )
    sliced = spec.count_probs_for(2)
    check(
        "count_probs sliced and renormalised to available agents",
        np.allclose(sliced, (1.0 / 3.0, 2.0 / 3.0)),
        str(sliced),
    )
    zero_tail = BoundaryExploreSettings(max_agents=2, count_probs=(0.0, 1.0))
    check(
        "zero-mass tail falls back to uniform when sliced",
        np.allclose(zero_tail.count_probs_for(1), (1.0,)),
        str(zero_tail.count_probs_for(1)),
    )
    check("no eligible agents yields empty probs", zero_tail.count_probs_for(0) == ())

    # 2. Support excludes the greedy action and keeps top-k.
    legal = torch.ones(5, dtype=torch.bool)
    pi_cur = torch.tensor([0.6, 0.25, 0.1, 0.04, 0.01])
    support = boundary_action_support(pi_cur, legal, greedy_action=0, top_k=3)
    check(
        "top-3 support after excluding greedy",
        sorted(support.tolist()) == [1, 2],
        str(support.tolist()),
    )
    support4 = boundary_action_support(pi_cur, legal, greedy_action=0, top_k=4)
    check(
        "top-4 support after excluding greedy",
        sorted(support4.tolist()) == [1, 2, 3],
        str(support4.tolist()),
    )

    # 3. Inverse-teacher weights.
    ref = torch.tensor([0.6, 0.3, 0.1])
    uniform = boundary_teacher_inverse_probs(ref, 0.0)
    check("beta=0 gives uniform support weights", torch.allclose(uniform, torch.tensor([1 / 3, 1 / 3, 1 / 3])))
    expected = torch.tensor([0.4, 0.7, 0.9])
    expected = expected / expected.sum()
    beta1 = boundary_teacher_inverse_probs(ref, 1.0)
    check(
        "beta=1 follows (1-pi_ref)",
        torch.allclose(beta1, expected),
        str(beta1.tolist()),
    )
    check("lower teacher probability gets larger weight", bool(beta1[2] > beta1[0] > 0.0))

    # 4. Controlled m-agent deviation through the policy mixin.
    q_table = torch.tensor(
        [
            [4.0, 3.0, 2.0, 1.0, 0.0],
            [0.0, 5.0, 4.0, 3.0, 2.0],
            [1.0, 0.0, 3.0, 4.0, 2.0],
            [2.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    ref_table = torch.tensor(
        [
            [0.0, 1.0, 2.0, 3.0, 4.0],
            [4.0, 3.0, 2.0, 1.0, 0.0],
            [0.0, 1.0, 2.0, 3.0, 4.0],
            [0.0, 1.0, 2.0, 3.0, 4.0],
        ]
    )
    obs = {f"agent_{i}": np.zeros(3, dtype=np.float32) for i in range(4)}
    legals = {
        "agent_0": np.ones(5, dtype=bool),
        "agent_1": np.ones(5, dtype=bool),
        "agent_2": np.ones(5, dtype=bool),
        "agent_3": np.array([True, False, False, False, False]),
    }
    eligible = [0, 1, 2]
    greedy = q_table.argmax(dim=1).tolist()
    supports = {}
    for i in eligible:
        order = torch.argsort(q_table[i], descending=True).tolist()[:3]
        supports[i] = {a for a in order if a != greedy[i]}

    for target_m, probs in ((1, (1.0, 0.0)), (2, (0.0, 1.0))):
        settings = BoundaryExploreSettings(
            top_k=3, max_agents=2, count_probs=probs, beta=1.0
        )
        stub = StubBoundaryPolicy(q_table, ref_table, settings)
        ok_count = True
        ok_support = True
        ok_eligible = True
        for _ in range(40):
            stub.reset_eval()
            state = stub.new_episode_state()
            actions = stub.select_actions_eval(obs, legals, eps=1.0, state=state)
            changed = [i for i in range(4) if actions[f"agent_{i}"] != greedy[i]]
            if len(changed) != target_m:
                ok_count = False
            if any(i not in eligible for i in changed):
                ok_eligible = False
            if any(actions[f"agent_{i}"] not in supports[i] for i in changed):
                ok_support = False
        check(f"m={target_m} exactly {target_m} agents deviate", ok_count)
        check(f"m={target_m} only eligible agents deviate", ok_eligible)
        check(f"m={target_m} deviations stay in top-3 minus greedy", ok_support)

    # 5. Teacher-inverse sampling frequency in a controlled support.
    q_one = [[1.0, 0.9, 0.1, 0.0]]
    ref_one = [[0.2, 1.5, 0.0, 0.0]]
    settings = BoundaryExploreSettings(
        top_k=3, max_agents=1, count_probs=(1.0,), beta=2.0
    )
    stub = StubBoundaryPolicy(q_one, ref_one, settings)
    obs_one = {"agent_0": np.zeros(3, dtype=np.float32)}
    legal_one = {"agent_0": np.ones(4, dtype=bool)}
    counts = {1: 0, 2: 0}
    trials = 1200
    for _ in range(trials):
        stub.reset_eval()
        state = stub.new_episode_state()
        action = stub.select_actions_eval(obs_one, legal_one, eps=1.0, state=state)["agent_0"]
        if action in counts:
            counts[action] += 1
    empirical = counts[2] / max(sum(counts.values()), 1)
    ref_probs = torch.softmax(torch.tensor(ref_one[0]), dim=-1)
    expected_p2 = float(
        boundary_teacher_inverse_probs(ref_probs[torch.tensor([1, 2])], 2.0)[1].item()
    )
    check(
        "teacher-inverse empirical frequency matches expectation",
        abs(empirical - expected_p2) < 0.07,
        f"empirical={empirical:.3f} expected={expected_p2:.3f}",
    )
    check("only support actions sampled", counts[1] + counts[2] == trials, str(counts))

    if FAILURES:
        raise SystemExit("Boundary exploration checks failed: " + ", ".join(FAILURES))
    print("All boundary exploration checks passed")


if __name__ == "__main__":
    main()
