"""Running an episode and archiving the states that are worth measuring.

One episode is played under the acting policy of one arm.  Every step is
recorded, and afterwards the steps at a few fixed fractions of the episode are
picked out as the moments to measure.  Recording everything and choosing later
is what makes the chosen positions well defined: the episode length is only
known once the episode is over.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from prefval.env import episode_done, mean_reward, relaunch
from prefval.policy import PolicyBank, legal_tensor


def probe_positions(length: int, fractions: Sequence[float]) -> List[int]:
    """The steps to measure, given the length of the episode.

    The positions are fractions of the episode, so they land in comparable
    places in short and long episodes.
    """
    if length <= 0:
        return []
    picks = []
    for frac in fractions:
        idx = int(round(frac * (length - 1)))
        idx = max(0, min(length - 1, idx))
        if idx not in picks:
            picks.append(idx)
    return sorted(picks)


def collect_episode(
    env,
    bank: PolicyBank,
    acting_key: str,
    eps: float,
    rng: np.random.Generator,
    fractions: Sequence[float],
) -> Dict:
    """Play one episode under ``acting_key`` and archive the whole trajectory.

    ``eps`` is the probability that the team explores at a step.  When it
    does, *every* agent takes a uniformly random legal action, not one agent
    at a time: a team that moves together reaches states that neither the
    offline nor the online policy would ever produce on its own, and those are
    the states where the two policies disagree most often.  With ``eps = 0``
    the team plays the greedy policy.

    Returns the steps of the episode and the moments that were picked out for
    measuring.
    """
    names = bank.names
    state = bank.new_state()
    obs, info = relaunch(env)
    steps: List[Dict] = []
    rewards: List[float] = []
    won: Optional[bool] = None
    t = 0
    while True:
        legal = legal_tensor(info["legals"], names, bank.n_actions, bank.device)
        greeds, qs = bank.step_greedy(state, obs, legal)

        explore = eps > 0 and rng.random() < eps
        actions: Dict[str, int] = {}
        for i, agent in enumerate(names):
            if explore:
                options = np.flatnonzero(np.asarray(info["legals"][agent]).astype(bool))
                actions[agent] = int(rng.choice(options)) if options.size else 0
            else:
                actions[agent] = int(greeds[acting_key][i])

        steps.append(
            {
                "t": t,
                "state": np.asarray(info["state"], dtype=np.float32).copy(),
                "legals": legal.detach().cpu().numpy().copy(),
                "obs": {a: np.asarray(obs[a], dtype=np.float32).copy() for a in names},
                "actions": {a: int(actions[a]) for a in names},
                "greedy": {k: list(v) for k, v in greeds.items()},
                "q": {k: v.detach().cpu().numpy().copy() for k, v in qs.items()},
            }
        )

        bank.commit(state, actions)
        obs, rew, terminals, truncations, info = env.step(actions)
        rewards.append(mean_reward(rew))
        if "battle_won" in info:
            won = bool(info["battle_won"])
        if episode_done(terminals, truncations):
            break
        t += 1

    length = len(steps)
    picks = probe_positions(length, fractions)
    prefix: List[List[int]] = []
    for step in steps:
        prefix.append([int(step["actions"][a]) for a in names])

    points = []
    for idx in picks:
        step = steps[idx]
        points.append(
            {
                "probe_t": idx,
                "state": step["state"],
                "legals": step["legals"],
                "obs": step["obs"],
                "prefix": prefix[:idx],
                "greedy": step["greedy"],
                "q": step["q"],
            }
        )

    return {
        "length": length,
        "rewards": rewards,
        "total_return": float(sum(rewards)),
        "won": won,
        "points": points,
        "probe_positions": picks,
    }
