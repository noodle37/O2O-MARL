#!/usr/bin/env python3
# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Generate offline data for the Cooperative Beacon (grid_sync) task.

The offline data is produced by a scripted behaviour policy that is *identical*
for every agent count M: each agent walks a Manhattan shortest path towards its
own goal, deviates with probability ``--deviation`` and stays put once it has
arrived.  What changes with M is only the *joint* outcome: the team scores the
sync bonus when every agent is home at the same time, and the joint action
space grows as ``5^M``.

Two properties are checked and written to the stats file, because the whole
experiment rests on them:

* **Skill alignment** - the per-agent competence (distance to goal, fraction of
  steps at home) must not change with M.  Only the joint coverage may.
* **Joint coverage** - the share of the joint action space that the fixed
  offline budget actually visits must shrink with M.

Usage:
    python scripts/gen_grid_sync_offline.py --n-agents 1 2 4 8 --episodes 512
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from typing import Dict, List

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.custom.grid_sync.grid_sync import N_ACTIONS, GridSyncEnv
from utils.paths import PROJECT_ROOT, resolve_path


def build_episode(
    env: GridSyncEnv, rng: np.random.Generator, deviation: float
) -> Dict[str, np.ndarray]:
    """Run one scripted episode and return it in the padded [T, ...] layout."""
    max_seq = env.episode_limit + 1
    obs, state, _ = env.reset()

    obs_buf = np.zeros((max_seq, env.n_agents, obs.shape[1]), dtype=np.float32)
    act_buf = np.zeros((max_seq, env.n_agents, 1), dtype=np.int64)
    state_buf = np.zeros((max_seq, state.shape[0]), dtype=np.float32)
    avail_buf = np.ones((max_seq, env.n_agents, N_ACTIONS), dtype=np.float32)
    rew_buf = np.zeros((max_seq, 1), dtype=np.float32)
    term_buf = np.zeros((max_seq, 1), dtype=np.float32)
    fill_buf = np.zeros((max_seq, 1), dtype=np.float32)

    n_steps = 0
    dist_sum = 0.0
    on_goal_steps = 0
    initial_dist = float(np.abs(env.positions - env.goals).sum(axis=1).mean())
    arrival_step = np.full(env.n_agents, -1, dtype=np.int64)
    while not env.done:
        obs_buf[n_steps] = obs
        state_buf[n_steps] = state
        actions = env.scripted_actions(rng, deviation=deviation)
        act_buf[n_steps, :, 0] = actions

        dist = np.abs(env.positions - env.goals).sum(axis=1)
        dist_sum += float(dist.mean())
        on_goal_steps += int((dist == 0).sum())

        out = env.step(actions)
        # Arrival is recorded *after* the transition, so an agent that reaches its
        # goal on the final step of the episode still counts as arrived.
        new_dist = np.abs(env.positions - env.goals).sum(axis=1)
        just_arrived = (new_dist == 0) & (arrival_step < 0)
        arrival_step[just_arrived] = n_steps
        rew_buf[n_steps, 0] = float(out["reward"].mean())
        term_buf[n_steps, 0] = float(out["terminated"][0])
        fill_buf[n_steps, 0] = 1.0
        obs, state = out["obs"], out["state"]
        n_steps += 1

    length = n_steps
    # Bootstrap slot: copy the last observation/state, mark terminated, filled = 0.
    obs_buf[length] = obs_buf[length - 1]
    state_buf[length] = state_buf[length - 1]
    avail_buf[length] = avail_buf[length - 1]
    term_buf[length] = 1.0
    fill_buf[length] = 0.0

    arrived = arrival_step >= 0
    return {
        "obs": obs_buf,
        "actions": act_buf,
        "state": state_buf,
        "avail_actions": avail_buf,
        "reward": rew_buf,
        "terminated": term_buf,
        "filled": fill_buf,
        "length": np.int64(length),
        "success": np.float64(1.0 if env.success else 0.0),
        "initial_dist": np.float64(initial_dist),
        "arrival_rate": np.float64(float(arrived.mean())),
        "steps_to_arrive": np.float64(
            float(arrival_step[arrived].mean()) if arrived.any() else -1.0
        ),
        "mean_dist": np.float64(dist_sum / max(length, 1)),
        "on_goal_frac": np.float64(on_goal_steps / max(length * env.n_agents, 1)),
    }


def joint_action_stats(actions: np.ndarray, filled: np.ndarray, n_agents: int) -> Dict[str, float]:
    """Coverage of the joint action space by the generated data."""
    rows = []
    for ep in range(actions.shape[0]):
        for t in range(actions.shape[1] - 1):
            if filled[ep, t, 0] <= 0.5:
                continue
            rows.append(actions[ep, t, :, 0])
    if not rows:
        return {}
    joint = np.asarray(rows, dtype=np.int64)
    # Encode the joint action as a single integer in base |A|.
    codes = np.zeros(joint.shape[0], dtype=np.int64)
    for i in range(n_agents):
        codes = codes * N_ACTIONS + joint[:, i]
    counter = Counter(codes.tolist())
    total = float(codes.shape[0])
    counts = np.asarray(list(counter.values()), dtype=np.float64)
    probs = counts / counts.sum()
    entropy = float(-(probs * np.log(probs)).sum())
    space = float(N_ACTIONS ** n_agents)
    return {
        "n_joint_transitions": int(total),
        "n_distinct_joint_actions": int(len(counter)),
        "joint_space_size": space,
        "joint_action_coverage": float(len(counter) / space),
        "effective_joint_coverage": float(np.exp(entropy)),
        "effective_joint_coverage_frac": float(np.exp(entropy) / space),
        "joint_action_entropy_nats": entropy,
    }


def generate(
    n_agents: int,
    episodes: int,
    grid_size: int,
    episode_limit: int,
    deviation: float,
    seed: int,
    out_dir: str,
) -> Dict[str, object]:
    env = GridSyncEnv(
        n_agents=n_agents,
        grid_size=grid_size,
        episode_limit=episode_limit,
        seed=seed,
    )
    rng = np.random.default_rng(seed)

    ep_obs: List[np.ndarray] = []
    ep_act: List[np.ndarray] = []
    ep_state: List[np.ndarray] = []
    ep_avail: List[np.ndarray] = []
    ep_rew: List[np.ndarray] = []
    ep_term: List[np.ndarray] = []
    ep_fill: List[np.ndarray] = []
    lengths: List[int] = []
    successes: List[float] = []
    mean_dists: List[float] = []
    on_goal_fracs: List[float] = []
    initial_dists: List[float] = []
    arrival_rates: List[float] = []
    steps_to_arrive: List[float] = []

    for _ in range(episodes):
        ep = build_episode(env, rng, deviation)
        ep_obs.append(ep["obs"])
        ep_act.append(ep["actions"])
        ep_state.append(ep["state"])
        ep_avail.append(ep["avail_actions"])
        ep_rew.append(ep["reward"])
        ep_term.append(ep["terminated"])
        ep_fill.append(ep["filled"])
        lengths.append(int(ep["length"]))
        successes.append(float(ep["success"]))
        mean_dists.append(float(ep["mean_dist"]))
        on_goal_fracs.append(float(ep["on_goal_frac"]))
        initial_dists.append(float(ep["initial_dist"]))
        arrival_rates.append(float(ep["arrival_rate"]))
        steps_to_arrive.append(float(ep["steps_to_arrive"]))

    dataset = {
        "obs": np.stack(ep_obs),
        "actions": np.stack(ep_act),
        "state": np.stack(ep_state),
        "avail_actions": np.stack(ep_avail),
        "reward": np.stack(ep_rew),
        "terminated": np.stack(ep_term),
        "filled": np.stack(ep_fill),
    }

    os.makedirs(out_dir, exist_ok=True)
    npz_path = os.path.join(out_dir, "offline.npz")
    np.savez_compressed(npz_path, **dataset)

    stats: Dict[str, object] = {
        "n_agents": n_agents,
        "n_episodes": episodes,
        "grid_size": grid_size,
        "episode_limit": episode_limit,
        "deviation": deviation,
        "seed": seed,
        "npz_path": npz_path,
        # --- skill alignment (per agent; must not drift with M) ---
        "skill_initial_dist_mean": float(np.mean(initial_dists)),
        "skill_agent_arrival_rate": float(np.mean(arrival_rates)),
        "skill_steps_to_arrive_mean": float(np.mean(steps_to_arrive)),
        "skill_mean_dist_to_goal": float(np.mean(mean_dists)),
        "skill_on_goal_step_frac": float(np.mean(on_goal_fracs)),
        "skill_mean_episode_length": float(np.mean(lengths)),
        # --- joint outcome (this is what changes with M) ---
        "sync_episode_rate": float(np.mean(successes)),
        "joint_mean_episode_length": float(np.mean(lengths)),
    }
    stats.update(joint_action_stats(dataset["actions"], dataset["filled"], n_agents))

    stats_path = os.path.join(out_dir, "offline_stats.json")
    with open(stats_path, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)

    print(json.dumps(stats, indent=2))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-agents", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--grid-size", type=int, default=11)
    parser.add_argument("--episode-limit", type=int, default=60)
    parser.add_argument("--deviation", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--out-dir",
        default=str(PROJECT_ROOT / "data" / "grid_sync"),
        help="Root directory for the generated datasets.",
    )
    args = parser.parse_args()

    out_root = resolve_path(args.out_dir)
    assert out_root is not None
    all_stats = []
    for n_agents in args.n_agents:
        out_dir = os.path.join(out_root, f"m{n_agents}")
        all_stats.append(
            generate(
                n_agents=n_agents,
                episodes=args.episodes,
                grid_size=args.grid_size,
                episode_limit=args.episode_limit,
                deviation=args.deviation,
                seed=args.seed,
                out_dir=out_dir,
            )
        )

    summary_path = os.path.join(out_root, "offline_stats.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(all_stats, handle, indent=2)
    print(f"\nWrote {summary_path}")


if __name__ == "__main__":
    main()
