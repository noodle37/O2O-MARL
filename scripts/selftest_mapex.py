#!/usr/bin/env python3
"""Mechanics checks for MaPEX."""

from __future__ import annotations

import copy
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pex.learner import MaPEXLearner

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'PASS' if condition else 'FAIL'}] {name}{' -- ' + detail if detail else ''}")
    if not condition:
        FAILURES.append(name)


def batch(b: int = 4, t: int = 6, n: int = 3, a: int = 5):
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
    }


def state_dict_changed(before, after) -> bool:
    return any(not torch.equal(before[k], after[k]) for k in before)


def main() -> None:
    torch.manual_seed(11)
    learner = MaPEXLearner(
        n_agents=3,
        n_actions=5,
        obs_dim=6,
        state_dim=8,
        moderate_lambda=False,
        raw_cql=True,
        target_update_interval=1,
        device="cpu",
        entropy_alpha=0.02,
        pex_temperature=0.2,
    )
    actor_before = copy.deepcopy(learner.actor.net.state_dict())
    critic_before = copy.deepcopy(learner.q_network.state_dict())
    check(
        "online actor starts independently from critic",
        state_dict_changed(critic_before, actor_before),
    )
    learner.offline_q_network = copy.deepcopy(learner.q_network).eval()
    learner.offline_mixer = copy.deepcopy(learner.mixer).eval()
    for param in learner.offline_q_network.parameters():
        param.requires_grad_(False)
    for param in learner.offline_mixer.parameters():
        param.requires_grad_(False)
    frozen_before = copy.deepcopy(learner.offline_q_network.state_dict())
    frozen_mixer_before = copy.deepcopy(learner.offline_mixer.state_dict())
    logs = learner.train_on_batch(batch(), episode_delta=1)
    check("MaPEX losses are finite", np.isfinite(logs["loss"]), str(logs))
    check("masked TD target has a sane scale", logs["td_loss"] < 1e6, str(logs["td_loss"]))
    check(
        "frozen offline agent network is unchanged",
        not state_dict_changed(frozen_before, learner.offline_q_network.state_dict()),
    )
    check(
        "frozen offline mixer is unchanged",
        not state_dict_changed(frozen_mixer_before, learner.offline_mixer.state_dict()),
    )
    check(
        "online actor is trained",
        state_dict_changed(actor_before, learner.actor.net.state_dict()),
    )
    check(
        "online critic is trained",
        state_dict_changed(critic_before, learner.q_network.state_dict()),
    )
    check(
        "target critic follows online critic",
        all(
            torch.equal(v, learner.target_q_network.state_dict()[k])
            for k, v in learner.q_network.state_dict().items()
        ),
    )

    observations = {f"agent_{i}": np.random.randn(6).astype(np.float32) for i in range(3)}
    legals = {f"agent_{i}": np.array([1, 1, 1, 0, 0], dtype=np.float32) for i in range(3)}
    env_state = np.random.randn(8).astype(np.float32)
    rollout_state = learner.new_episode_state()
    trace: dict = {}
    actions = learner.select_actions_eval(
        observations, legals, 0.0, state=rollout_state, trace=trace, env_state=env_state
    )
    check("composition returns one action per agent", len(actions) == 3)
    check("composition chooses a joint arm", trace["mapex/online_arm"] in (0.0, 1.0))
    probability = trace["mapex/offline_probability"]
    check("composition probability is valid", 0.0 <= probability <= 1.0, str(probability))
    check(
        "all RNNs record the executed action",
        all(rollout_state["last"][agent] == action for agent, action in actions.items()),
    )
    check("chosen joint Q is finite", np.isfinite(trace["q_tot"]))

    eval_actions = []
    eval_arms = []
    for _ in range(2):
        learner.reset_eval_hidden()
        eval_trace: dict = {}
        eval_actions.append(
            learner.select_actions_eval(
                observations, legals, 0.0, trace=eval_trace, env_state=env_state
            )
        )
        eval_arms.append(eval_trace["mapex/online_arm"])
    check("evaluation composition is deterministic", eval_actions[0] == eval_actions[1])
    check("evaluation arm is deterministic", eval_arms[0] == eval_arms[1])
    payload = learner.state_dicts()
    check("actor and optimizer are checkpointed", "mapex_actor" in payload and "mapex_actor_optimizer" in payload)


if __name__ == "__main__":
    main()
    if FAILURES:
        raise SystemExit("MaPEX selftest failed: " + ", ".join(FAILURES))
    print("All MaPEX selftests passed")
