# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Wrapper for the Cooperative Beacon (grid_sync) environment."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from envs.base import BaseEnvironment, ResetReturn, StepReturn
from envs.custom.grid_sync.grid_sync import N_ACTIONS, GridSyncEnv, parse_scenario


class GridSync(BaseEnvironment):
    """Cooperative Beacon with a tunable number of agents M.

    The scenario string carries the agent count, e.g. ``m1``, ``m2``, ``m4``,
    ``m8``.  Optional suffixes override the grid size (``g11``) and the episode
    limit (``l60``).
    """

    def __init__(self, scenario: str, seed: Optional[int] = None):
        params = parse_scenario(scenario)
        self._environment = GridSyncEnv(
            n_agents=params["n_agents"],
            grid_size=params.get("grid_size", 11),
            episode_limit=params.get("episode_limit", 60),
            seed=0 if seed is None else int(seed),
        )
        self.agents = [f"agent_{n}" for n in range(self._environment.n_agents)]
        self.num_agents = len(self.agents)
        self.num_actions = N_ACTIONS
        self.observation_shape = (self._environment.observations().shape[1],)

    def reset(self) -> ResetReturn:
        obs, state, info = self._environment.reset()
        observations = {agent: obs[i] for i, agent in enumerate(self.agents)}
        legals = {agent: np.asarray(info["legals"][i]) for i, agent in enumerate(self.agents)}
        return observations, {"legals": legals, "state": state}

    def step(self, actions: Dict[str, np.ndarray]) -> StepReturn:
        ordered = [int(np.asarray(actions[agent]).reshape(-1)[0]) for agent in self.agents]
        out = self._environment.step(np.asarray(ordered, dtype=np.int64))

        observations = {agent: out["obs"][i] for i, agent in enumerate(self.agents)}
        rewards = {agent: np.array(out["reward"][i], "float32") for i, agent in enumerate(self.agents)}
        terminals = {agent: np.array(out["terminated"][i]) for i, agent in enumerate(self.agents)}
        truncations = {
            agent: np.array(out["truncated"][i]) for i, agent in enumerate(self.agents)
        }
        legals = {
            agent: np.asarray(out["info"]["legals"][i]) for i, agent in enumerate(self.agents)
        }
        info = {
            "legals": legals,
            "state": out["state"],
            "battle_won": bool(out["info"]["battle_won"]),
            "episode_limit": bool(out["info"]["episode_limit"]),
        }
        return observations, rewards, terminals, truncations, info
