# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Cooperative Beacon: a discrete cooperative grid task with a tunable agent count M.

This environment exists to isolate the effect of the number of agents ``M`` on an
offline-to-online (O2O) pipeline.  It is deliberately built so that ``M`` is the
*only* thing that changes between runs:

* **Identical per-agent task.**  Agent ``i`` must reach its own goal cell.  The
  per-agent difficulty (grid distance, action set, observation content) does not
  depend on ``M``.
* **Purely joint objective.**  The team only scores when *all* agents stand on
  their own goals at the same time ("sync event").  The single-agent case
  (``M = 1``) therefore degenerates to ordinary single-agent RL, which gives the
  O2O-RL control arm inside the very same code path.
* **Exponential joint action space.**  ``|A| = 5`` discrete actions, so the
  joint action space is ``5^M``.  A fixed offline budget therefore covers a
  vanishing fraction of it as ``M`` grows.
* **Learnable at every M.**  The reward is potential-based shaped (Ng et al.,
  1999) around the per-agent distance, so a learner can discover the approach
  behaviour from scratch at any ``M`` while the *objective* stays purely joint.
  Potential-based shaping leaves the optimal policy unchanged, so the shaping is
  a learning aid, not a second objective.

Rewards are per agent; the team reward used by the training code is the mean
over agents (same convention as the OG-MARL vault loader).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

N_ACTIONS = 5
UP, DOWN, LEFT, RIGHT, STAY = 0, 1, 2, 3, 4

# (dx, dy) per action; index == action id.
_DELTAS = np.array(
    [[0, 1], [0, -1], [-1, 0], [1, 0], [0, 0]],
    dtype=np.int64,
)

OBS_DIM = 11
GAMMA_SHAPING = 0.99
SHAPING_COEF = 0.5
STEP_COST = 0.01
SYNC_BONUS = 1.0


class GridSyncEnv:
    """Cooperative Beacon environment (pure numpy, no external simulator)."""

    def __init__(
        self,
        n_agents: int,
        grid_size: int = 11,
        episode_limit: int = 60,
        seed: int = 0,
    ) -> None:
        if n_agents < 1:
            raise ValueError("n_agents must be >= 1")
        self.n_agents = int(n_agents)
        self.grid_size = int(grid_size)
        self.episode_limit = int(episode_limit)
        self.n_actions = N_ACTIONS
        self.max_dist = float(2 * (self.grid_size - 1))
        self.rng = np.random.default_rng(seed)

        self.positions = np.zeros((self.n_agents, 2), dtype=np.int64)
        self.goals = np.zeros((self.n_agents, 2), dtype=np.int64)
        self.t = 0
        self.done = False
        self.success = False

    # ------------------------------------------------------------------ utils
    def _cells(self) -> np.ndarray:
        g = self.grid_size
        return np.array([(x, y) for x in range(g) for y in range(g)], dtype=np.int64)

    def _distance(self, positions: np.ndarray, goals: np.ndarray) -> np.ndarray:
        return np.abs(positions - goals).sum(axis=1).astype(np.float64)

    def _potential(self, positions: np.ndarray) -> np.ndarray:
        """Per-agent potential phi_i = -dist_i / max_dist (a cost-like potential)."""
        return -self._distance(positions, self.goals) / self.max_dist

    # ------------------------------------------------------------------ resets
    def reset(self) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
        cells = self._cells()
        n_cells = cells.shape[0]
        if 2 * self.n_agents > n_cells:
            raise ValueError("grid too small for the requested agent count")
        pick = self.rng.permutation(n_cells)[: 2 * self.n_agents]
        self.positions = cells[pick[: self.n_agents]].copy()
        self.goals = cells[pick[self.n_agents :]].copy()
        self.t = 0
        self.done = False
        self.success = False
        return self.observations(), self.state(), self.info()

    # ------------------------------------------------------------ observations
    def observations(self) -> np.ndarray:
        """Per-agent observations, shape [n_agents, OBS_DIM]."""
        pos = self.positions
        goals = self.goals
        dist = self._distance(pos, goals)
        on_goal = (dist == 0).astype(np.float64)
        frac_on_goal = float(on_goal.mean())
        if self.n_agents > 1:
            pair = np.abs(pos[:, None, :] - pos[None, :, :]).sum(axis=2)
            pair = pair + np.eye(self.n_agents) * 1e6
            nearest_other = pair.min(axis=1)
        else:
            nearest_other = np.full(self.n_agents, self.max_dist)
        size = max(self.grid_size - 1, 1)
        obs = np.zeros((self.n_agents, OBS_DIM), dtype=np.float32)
        obs[:, 0] = pos[:, 0] / size
        obs[:, 1] = pos[:, 1] / size
        obs[:, 2] = goals[:, 0] / size
        obs[:, 3] = goals[:, 1] / size
        obs[:, 4] = (goals[:, 0] - pos[:, 0]) / self.max_dist
        obs[:, 5] = (goals[:, 1] - pos[:, 1]) / self.max_dist
        obs[:, 6] = dist / self.max_dist
        obs[:, 7] = on_goal
        obs[:, 8] = frac_on_goal
        obs[:, 9] = nearest_other / self.max_dist
        obs[:, 10] = self.t / self.episode_limit
        return obs

    def state(self) -> np.ndarray:
        """Global state for the mixer, shape [4 * n_agents + 2]."""
        size = max(self.grid_size - 1, 1)
        dist = self._distance(self.positions, self.goals)
        on_goal = (dist == 0).astype(np.float64)
        state = np.zeros(4 * self.n_agents + 2, dtype=np.float32)
        state[: self.n_agents] = self.positions[:, 0] / size
        state[self.n_agents : 2 * self.n_agents] = self.positions[:, 1] / size
        state[2 * self.n_agents : 3 * self.n_agents] = self.goals[:, 0] / size
        state[3 * self.n_agents : 4 * self.n_agents] = self.goals[:, 1] / size
        state[-2] = float(on_goal.mean())
        state[-1] = self.t / self.episode_limit
        return state

    def info(self) -> Dict[str, object]:
        return {
            "legals": np.ones((self.n_agents, N_ACTIONS), dtype=np.float32),
            "state": self.state(),
            "battle_won": bool(self.success),
            "episode_limit": bool(self.done and not self.success),
        }

    # ------------------------------------------------------------------- steps
    def step(self, actions: np.ndarray) -> Dict[str, object]:
        """Apply one joint action (array of M ints) and return the transition."""
        if self.done:
            raise RuntimeError("step() called on a finished episode")
        acts = np.asarray(actions, dtype=np.int64).reshape(-1)
        if acts.shape[0] != self.n_agents:
            raise ValueError(f"expected {self.n_agents} actions, got {acts.shape[0]}")

        old_potential = self._potential(self.positions)
        deltas = _DELTAS[acts]
        targets = self.positions + deltas
        inside = (targets[:, 0] >= 0) & (targets[:, 0] < self.grid_size) & (
            targets[:, 1] >= 0
        ) & (targets[:, 1] < self.grid_size)
        self.positions = np.where(inside[:, None], targets, self.positions)

        new_potential = self._potential(self.positions)
        dist = self._distance(self.positions, self.goals)
        on_goal = dist == 0
        self.success = bool(on_goal.all())
        self.t += 1

        rewards = SHAPING_COEF * (GAMMA_SHAPING * new_potential - old_potential) - STEP_COST
        if self.success:
            rewards = rewards + SYNC_BONUS
        self.done = bool(self.success or self.t >= self.episode_limit)

        return {
            "obs": self.observations(),
            "state": self.state(),
            "reward": rewards.astype(np.float32),
            "terminated": np.full(self.n_agents, self.success, dtype=np.float32),
            "truncated": np.full(
                self.n_agents, bool(self.done and not self.success), dtype=np.float32
            ),
            "info": self.info(),
        }

    # -------------------------------------------------------- scripted policy
    def scripted_actions(self, rng: np.random.Generator, deviation: float = 0.25) -> np.ndarray:
        """Skill-aligned behaviour policy: greedy path to the goal plus noise.

        The policy is identical for every ``M``: each agent walks a Manhattan
        shortest path towards its own goal, deviates with probability
        ``deviation`` (a uniformly random legal action), and stays put once it
        has reached its goal.  Only the *joint* outcome differs across ``M``:
        the sync event needs every agent to be home at the same time.
        """
        acts = np.zeros(self.n_agents, dtype=np.int64)
        for i in range(self.n_agents):
            dx = int(self.goals[i, 0] - self.positions[i, 0])
            dy = int(self.goals[i, 1] - self.positions[i, 1])
            if dx == 0 and dy == 0:
                acts[i] = STAY
                continue
            greedy: List[int] = []
            if abs(dx) >= abs(dy):
                if dx != 0:
                    greedy.append(RIGHT if dx > 0 else LEFT)
                if dy != 0:
                    greedy.append(UP if dy > 0 else DOWN)
            else:
                if dy != 0:
                    greedy.append(UP if dy > 0 else DOWN)
                if dx != 0:
                    greedy.append(RIGHT if dx > 0 else LEFT)
            # Random tie-break on the axis order keeps the joint action spread wide.
            choice = int(rng.integers(len(greedy))) if len(greedy) > 1 else 0
            acts[i] = greedy[choice]
            if rng.random() < deviation:
                acts[i] = int(rng.integers(N_ACTIONS))
        return acts

    # ------------------------------------------------------------- diagnostics
    def snapshot(self) -> Dict[str, object]:
        return {
            "positions": self.positions.copy(),
            "goals": self.goals.copy(),
            "t": self.t,
            "success": bool(self.success),
        }


def parse_scenario(scenario: str) -> Dict[str, int]:
    """Parse a scenario string such as ``m4``, ``m8_g11_l60``."""
    parts = str(scenario).split("_")
    if not parts or not parts[0].startswith("m"):
        raise ValueError(
            f"grid_sync scenario must look like 'm4' or 'm4_g11_l60', got {scenario!r}"
        )
    out: Dict[str, int] = {"n_agents": int(parts[0][1:])}
    for part in parts[1:]:
        if part.startswith("g"):
            out["grid_size"] = int(part[1:])
        elif part.startswith("l"):
            out["episode_limit"] = int(part[1:])
    return out
