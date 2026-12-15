"""Checks for the prior-guided exploration path.

Run with:
    python scripts/test_prior_mix.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qmix.networks import MarlcRNN
from qmix.policy import EvalPolicyMixin
from qmix.prior_mix import (
    masked_softmax,
    normalised_entropy,
    normalised_js,
    PriorMixStats,
)

OBS, N_ACTIONS, N_AGENTS = 9, 4, 3
INPUT_DIM = OBS + N_ACTIONS + N_AGENTS


class Stub(EvalPolicyMixin):
    """Minimal host for the evaluation policy mixin."""

    def __init__(self, with_explore_mode: bool = True, sequential: bool = False):
        self.device = torch.device("cpu")
        self.n_agents = N_AGENTS
        self.n_actions = N_ACTIONS
        self.add_agent_id_to_obs = True
        self.q_network = MarlcRNN(INPUT_DIM, 16, N_ACTIONS)
        self.offline_q_network = MarlcRNN(INPUT_DIM, 16, N_ACTIONS)
        self.sequential_explore = sequential
        self.prior_mix_alpha_exp = 1.0
        self.prior_mix_alpha_ref = 1.0
        self.prior_mix_w_base = 0.3
        self.prior_mix_use_entropy = False
        self.prior_mix_q_norm = "none"
        self.prior_mix_gate_normalize = "none"
        self.prior_mix_beta_start = 0.5
        self.prior_mix_beta_end = 0.0
        self.prior_mix_beta_horizon = 1000.0
        self.t_env = 0
        self.prior_mix_stats = PriorMixStats()
        if with_explore_mode:
            self.explore_mode = "prior_mix"
        self.reset_eval_hidden()


def _observations() -> dict:
    return {
        f"agent_{i}": np.random.randn(OBS).astype(np.float32)
        for i in range(N_AGENTS)
    }


def _legals() -> dict:
    return {
        f"agent_{i}": np.array([True, True, False, True])
        for i in range(N_AGENTS)
    }


def _greedy_action(stub: Stub, agent: str, obs: dict) -> int:
    index = int(agent.split("_")[1])
    obs_in = torch.cat(
        [
            torch.from_numpy(obs[agent]).float().unsqueeze(0),
            torch.zeros(1, N_ACTIONS),
            F.one_hot(torch.tensor([index]), N_AGENTS).float(),
        ],
        dim=-1,
    )
    q = stub.q_network(obs_in, None)[0][0]
    return int(q.argmax())


def test_masked_softmax() -> None:
    legal = torch.tensor([True, True, False, True])
    q = torch.tensor([1.0, 0.5, 9.0, -0.2])
    probs = masked_softmax(q, legal, 1.0)
    assert abs(float(probs.sum()) - 1.0) < 1e-6, probs
    assert float(probs[2]) == 0.0, probs
    assert float(probs[0]) > float(probs[1]) > float(probs[3]), probs


def test_normalised_js() -> None:
    p = torch.tensor([0.5, 0.5, 0.0])
    assert abs(float(normalised_js(p, p))) < 1e-6
    disjoint = normalised_js(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]))
    assert abs(float(disjoint) - 1.0) < 1e-6, disjoint


def test_normalised_entropy() -> None:
    legal = torch.tensor([True, True, True, False])
    uniform = normalised_entropy(masked_softmax(torch.zeros(4), legal, 1.0), legal.sum(-1))
    assert abs(float(uniform) - 1.0) < 1e-6, uniform
    one_hot = normalised_entropy(torch.tensor([1.0, 0.0, 0.0, 0.0]), legal.sum(-1))
    assert abs(float(one_hot)) < 1e-6, one_hot


def test_prior_mix_selection() -> None:
    stub = Stub()
    obs = _observations()
    legals = _legals()
    state = stub.new_episode_state()
    np.random.seed(0)
    actions = stub.select_actions_eval(obs, legals, 0.05, state)
    assert set(actions) == set(obs)
    for agent, action in actions.items():
        assert legals[agent][action], (agent, action)
    assert len(state["explored"]) == N_AGENTS
    report = stub.prior_mix_stats.report()
    assert report["sage/prior_mix_decisions"] == N_AGENTS
    assert 0.0 <= report["sage/prior_mix_js_mean"] <= 1.0
    assert 0.0 <= report["sage/prior_mix_eps_mean"] <= 0.05 / N_AGENTS
    assert abs(report["sage/prior_mix_beta_mean"] - 0.5) < 1e-9


def test_beta_schedule() -> None:
    stub = Stub()
    stub.t_env = 500.0
    assert abs(stub._prior_mix_beta() - 0.25) < 1e-9, stub._prior_mix_beta()
    stub.t_env = 1000.0
    assert abs(stub._prior_mix_beta()) < 1e-9, stub._prior_mix_beta()


def test_zero_epsilon_is_argmax() -> None:
    stub = Stub()
    obs = _observations()
    legals = _legals()
    np.random.seed(1)
    actions = stub.select_actions_eval(obs, legals, 0.0, stub.new_episode_state())
    for agent, action in actions.items():
        assert action == _greedy_action(stub, agent, obs), (agent, action)


def test_sequential_is_rejected() -> None:
    stub = Stub(sequential=True)
    try:
        stub.select_actions_eval(
            _observations(), _legals(), 0.05, stub.new_episode_state()
        )
    except RuntimeError:
        return
    raise AssertionError("sequential_explore should have been rejected")


def test_zscore_makes_the_temperature_scale_free() -> None:
    legal = torch.tensor([True, True, True, False])
    raw = torch.tensor([1.0, 1.2, 1.4, -1e9])
    plain = masked_softmax(raw, legal, 1.0)
    scaled = masked_softmax(
        EvalPolicyMixin._prior_mix_standardise(raw, legal, "zscore"), legal, 1.0
    )
    # The raw spread of 0.4 leaves the policy almost uniform, the z-scored
    # one concentrates on the best action.
    assert float(plain.max()) < 0.45, plain
    assert float(scaled.max()) > 0.45, scaled
    assert float(scaled[2]) > float(scaled[1]) > float(scaled[0]), scaled


def test_team_mean_gate_keeps_the_budget() -> None:
    stub = Stub()
    stub.prior_mix_q_norm = "zscore"
    stub.prior_mix_gate_normalize = "team_mean"
    obs = _observations()
    legals = _legals()
    state = stub.new_episode_state()
    np.random.seed(3)
    stub.select_actions_eval(obs, legals, 0.06, state)
    report = stub.prior_mix_stats.report()
    # The mean gate is 1 after the team mean normalisation, so the mean
    # per-agent exploration rate is the scheduled eps/N.
    assert abs(report["sage/prior_mix_gate_mean"] - 1.0) < 1e-6, report


def test_default_mode_is_unchanged() -> None:
    stub = Stub(with_explore_mode=False)
    np.random.seed(2)
    actions = stub.select_actions_eval(
        _observations(), _legals(), 0.05, stub.new_episode_state()
    )
    assert set(actions) == {f"agent_{i}" for i in range(N_AGENTS)}


def main() -> None:
    tests = [
        test_masked_softmax,
        test_normalised_js,
        test_normalised_entropy,
        test_prior_mix_selection,
        test_beta_schedule,
        test_zero_epsilon_is_argmax,
        test_sequential_is_rejected,
        test_zscore_makes_the_temperature_scale_free,
        test_team_mean_gate_keeps_the_budget,
        test_default_mode_is_unchanged,
    ]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print("ALL PRIOR-MIX CHECKS PASSED")


if __name__ == "__main__":
    main()
