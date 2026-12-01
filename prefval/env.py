"""SMAC environment helpers.

The experiment has to arrive at the *same* game state over and over, changing
only one thing each time.  SMAC v1 allows that, but only if the map is
relaunched with the same seed: the seed is handed to StarCraft II when the game
is created, so an in-place ``reset()`` (which kills the units and lets the map
trigger a new round) draws a different opening and is *not* a copy of the
previous episode.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from envs.smacv1 import SMACv1


def make_env(map_name: str, seed: int) -> SMACv1:
    """A SMAC v1 environment whose opening is fixed by ``seed``."""
    return SMACv1(map_name, seed=seed)


def relaunch(env: SMACv1) -> Tuple[dict, dict]:
    """Start an episode that reproduces the seed's opening exactly.

    The StarCraft II process is closed and started again, the episode counter is
    put back to zero so that SMAC launches a fresh map instead of restarting the
    current one, and ``max_reward`` is restored because SMAC adds the enemy
    health and shields to it while the episode counter is zero.
    """
    inner = env._environment
    if inner._sc2_proc is not None:
        inner._sc2_proc.close()
        inner._sc2_proc = None
        inner._controller = None
    inner._episode_count = 0
    inner.max_reward = inner.n_enemies * inner.reward_death_value + inner.reward_win
    return env.reset()


def set_seed(env: SMACv1, seed: int) -> None:
    """Point the environment at another seed.

    SMAC passes the seed to StarCraft II when the game is created, so changing
    it and relaunching gives the opening of that seed.  This lets one
    environment instance serve many seeds without the cost of starting a new
    StarCraft II process every time.
    """
    env._environment._seed = int(seed)


def close_env(env: Optional[SMACv1]) -> None:
    """Shut the StarCraft II process down."""
    if env is None:
        return
    inner = getattr(env, "_environment", None)
    close = getattr(inner, "close", None)
    if close is not None:
        close()


def mean_reward(rewards: dict) -> float:
    """The team reward of one step, averaged over the agents.

    SMAC gives every agent the same team reward, so the average equals that
    reward; taking the average keeps the definition independent of how many
    agents a map has.
    """
    return float(np.mean([float(np.asarray(r)) for r in rewards.values()]))


def episode_done(terminals: dict, truncations: dict) -> bool:
    return all(bool(np.asarray(v)) for v in terminals.values()) or all(
        bool(np.asarray(v)) for v in truncations.values()
    )
