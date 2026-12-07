"""Regression checks for the TD target at the last step of an episode.

Online: the trajectory goes through training.rollout.collect_parallel and
training.rollout.stack_episodes, then through ovmse.targets.build_td_lambda_targets
the way the learners call it.  A timeout has to give r + gamma * V(B) with B the
observation stored after the last action, whatever amount of padding follows it;
a true termination has to give the last reward only.

Offline: the vault stores no frame after the last action of a timed-out episode,
so the last step carries no TD target and the step before it bootstraps from the
last real observation A.

Run with:  PYTHONPATH=. python scripts/probe_last_step_td.py
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from ovmse.targets import build_td_lambda_targets, td_step_mask_from_batch
from training.rollout import collect_parallel, stack_episodes

GAMMA = 0.99
TD_LAMBDA = 0.6
V_B = 9.0  # value of the true successor B (position LIMIT)
V_OTHER = 1.0  # value of every other position, including A (position LIMIT - 1)
LIMIT = 4
DEVICE = torch.device("cpu")
TOL = 1e-5

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'PASS' if condition else 'FAIL'}] {name}{' -- ' + detail if detail else ''}")
    if not condition:
        FAILURES.append(name)


class FakeEnv:
    """One agent walking along a line; position is the first obs entry."""

    def __init__(self, limit: int = LIMIT, timeout: bool = True) -> None:
        self.limit = limit
        self.timeout = timeout
        self.t = 0

    def _obs(self, pos: float):
        obs = {"a": np.array([pos, 0.0], dtype=np.float32)}
        info = {
            "state": np.array([pos, 0.0], dtype=np.float32),
            "legals": {"a": np.array([1.0, 1.0], dtype=np.float32)},
        }
        return obs, info

    def reset(self):
        self.t = 0
        return self._obs(0.0)

    def step(self, actions):
        del actions
        self.t += 1
        obs, info = self._obs(float(self.t))
        end = self.t >= self.limit
        rewards = {"a": np.array(0.0, dtype=np.float32)}
        terminals = {"a": np.array(bool(end))}
        truncations = {"a": np.array(False)}
        info["episode_limit"] = bool(end and self.timeout)
        return obs, rewards, terminals, truncations, info


class FakeLearner:
    def new_episode_state(self):
        return {}

    def select_actions_eval(self, obs, legals, eps, state=None, env_state=None):
        del legals, eps, state, env_state
        return {agent: 0 for agent in obs}


def value_of_batch(obs: torch.Tensor) -> torch.Tensor:
    """Stub Q_tot: 9 at position B, 1 everywhere else."""
    pos = obs[..., 0]
    return torch.where(pos == float(LIMIT), V_B, V_OTHER).unsqueeze(-1)


def learner_masks(batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """The term / mask pair the learners build before calling the target."""
    terminated = batch["terminated"]
    term = terminated[:, :-1].max(dim=2, keepdim=True)[0]
    mask = batch["filled"][:, :-1].float()
    mask[:, 1:] = mask[:, 1:] * (1.0 - term[:, :-1])
    return term, mask


def last_step_target(episodes, max_seq: int) -> dict:
    batch = stack_episodes(episodes, max_seq, DEVICE)
    term, mask = learner_masks(batch)
    targets = build_td_lambda_targets(
        batch["reward"][:, :-1],
        term,
        mask,
        value_of_batch(batch["obs"]),
        GAMMA,
        TD_LAMBDA,
    )
    length = len(episodes[0]["steps"])
    return {
        "target": float(targets[0, length - 1, 0].item()),
        "slot_pos": float(batch["obs"][0, length, 0, 0].item()),
        "terminated": float(batch["terminated"][0, length - 1, 0].item()),
        "td_filled_last": float(batch["td_filled"][0, length - 1, 0].item()),
    }


def collect(timeout: bool):
    return collect_parallel([FakeEnv(LIMIT, timeout)], FakeLearner(), 0.0)


def online_checks() -> None:
    for max_seq in (LIMIT + 1, LIMIT + 3):
        res = last_step_target(collect(True), max_seq)
        check(
            f"timeout max_seq={max_seq} target is r + gamma * V(B)",
            abs(res["target"] - GAMMA * V_B) < TOL,
            f"target={res['target']:.5f} expected={GAMMA * V_B:.5f}",
        )
        check(
            f"timeout max_seq={max_seq} bootstrap slot holds B",
            abs(res["slot_pos"] - float(LIMIT)) < TOL,
            f"slot_pos={res['slot_pos']}",
        )
        check(
            f"timeout max_seq={max_seq} terminated flag is 0",
            res["terminated"] == 0.0,
            f"terminated={res['terminated']}",
        )
        check(
            f"timeout max_seq={max_seq} last step keeps its TD mask",
            res["td_filled_last"] == 1.0,
            f"td_filled={res['td_filled_last']}",
        )
    for max_seq in (LIMIT + 1, LIMIT + 3):
        res = last_step_target(collect(False), max_seq)
        check(
            f"true termination max_seq={max_seq} target is the last reward",
            abs(res["target"]) < TOL,
            f"target={res['target']:.5f}",
        )
        check(
            f"true termination max_seq={max_seq} terminated flag is 1",
            res["terminated"] == 1.0,
            f"terminated={res['terminated']}",
        )


def padding_check() -> None:
    episodes = collect(True)
    try:
        stack_episodes(episodes, LIMIT, DEVICE)
    except ValueError as exc:
        check("a trajectory of length L needs L + 1 positions", True, str(exc))
    else:
        check("a trajectory of length L needs L + 1 positions", False, "no error raised")


def offline_batch(length: int = LIMIT) -> dict:
    """A timed-out vault row: the slot repeats A and the vault has no frame after it."""
    max_seq = length + 1
    obs = torch.zeros(1, max_seq, 1, 2)
    for t in range(length):
        obs[0, t, 0, 0] = float(t)
    obs[0, length, 0, 0] = float(length - 1)  # slot copies A
    filled = torch.zeros(1, max_seq, 1)
    filled[0, :length] = 1.0
    td_filled = filled.clone()
    td_filled[0, length - 1] = 0.0  # no successor observation for the last step
    terminated = torch.zeros(1, max_seq, 1)
    terminated[0, length - 1] = 1.0  # vault sets terminals and truncations together
    terminated[0, length] = 1.0
    return {
        "obs": obs,
        "reward": torch.zeros(1, max_seq, 1),
        "terminated": terminated,
        "filled": filled,
        "td_filled": td_filled,
    }


def offline_checks() -> None:
    batch = offline_batch()
    term, mask = learner_masks(batch)
    td_step_mask = td_step_mask_from_batch(batch, mask, term)
    targets = build_td_lambda_targets(
        batch["reward"][:, :-1],
        term,
        mask,
        value_of_batch(batch["obs"]),
        GAMMA,
        TD_LAMBDA,
        td_mask=td_step_mask,
    )
    check(
        "offline timeout drops only the last step from the TD mask",
        float(td_step_mask[0, LIMIT - 1, 0]) == 0.0
        and float(td_step_mask[0, : LIMIT - 1, 0].min()) == 1.0,
        f"td_mask={td_step_mask[0, :, 0].tolist()}",
    )
    check(
        "offline timeout leaves the trajectory mask untouched",
        float(mask[0, LIMIT - 1, 0]) == 1.0,
        f"mask={mask[0, :, 0].tolist()}",
    )
    check(
        "offline timeout: the step before bootstraps from A",
        abs(float(targets[0, LIMIT - 2, 0]) - GAMMA * V_OTHER) < TOL,
        f"target={float(targets[0, LIMIT - 2, 0]):.5f} expected={GAMMA * V_OTHER:.5f}",
    )
    check(
        "offline timeout: the dropped step carries no target",
        abs(float(targets[0, LIMIT - 1, 0])) < TOL,
        f"target={float(targets[0, LIMIT - 1, 0]):.5f}",
    )


if __name__ == "__main__":
    online_checks()
    padding_check()
    offline_checks()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed: {FAILURES}")
        sys.exit(1)
    print("all checks passed")
