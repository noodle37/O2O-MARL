#!/usr/bin/env python3
"""Cost of one action selection and of one training update.

The rollout of this repository steps eight environments in parallel but
selects the actions serially, in one python process, one environment after
the other.  For the joint exploration every agent needs the online Q network
and the frozen offline reference, so one selection of one environment costs
two recurrent forward passes per agent.

This script times

* one selection of one environment (the cost the rollout pays per env step),
* one training update (the cost the loop pays once per batch of episodes),

for the configuration that is given on the command line.

Usage:
  python scripts/profile_step_costs.py --config configs/sage_val_global_joint_3s_vs_5z_3m.yaml
  python scripts/profile_step_costs.py --config configs/sage_val_global_joint_6h_vs_8z.yaml
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from collections import deque

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf  # noqa: E402

from sage.variants import _variant_learner  # noqa: E402
from training.factory import load_vault_dataset, make_env  # noqa: E402
from training.rollout import legals_from_info, merge_offline_online, stack_episodes  # noqa: E402
from utils.checkpoint import load_qmix_checkpoint  # noqa: E402
from utils.paths import resolve_path  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/sage_val_global_joint_3s_vs_5z_3m.yaml",
    )
    parser.add_argument("--selections", type=int, default=60)
    parser.add_argument("--updates", type=int, default=3)
    args = parser.parse_args()

    cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    dataset = load_vault_dataset(cfg)
    learner = _variant_learner(cfg, dataset, "globalkl")
    load_qmix_checkpoint(
        str(resolve_path(cfg.get("checkpoint_path"))), learner, load_optimizer=False
    )
    learner.target_q_network.load_state_dict(learner.q_network.state_dict())
    learner.target_mixer.load_state_dict(learner.mixer.state_dict())
    if learner.offline_q_network is None or learner.offline_mixer is None:
        learner.freeze_reference()

    env = make_env(cfg, seed=int(cfg["seed"]))
    state = learner.new_episode_state()
    obs, info = env.reset()
    agents = sorted(obs.keys())
    legals = legals_from_info(info, agents)
    eps = float(cfg["system"].get("eps_min", 0.05))

    # one warm-up selection, the first one pays the cudnn autotune
    learner.select_actions_eval(obs, legals, eps, state, env_state=info.get("state"))

    start = time.perf_counter()
    for _ in range(args.selections):
        learner.select_actions_eval(
            obs, legals, eps, state, env_state=info.get("state")
        )
    selection = (time.perf_counter() - start) / args.selections

    batch_size = int(cfg.get("batch_size", 128))
    offline_bs = int(round(batch_size * 0.5))
    rng = np.random.default_rng(0)
    buffer = deque(maxlen=int(cfg.get("buffer_size", 5000)))
    updates = []
    for index in range(args.updates):
        offline_batch = dataset.sample(offline_bs, rng, device=learner.device)
        online_batch = stack_episodes(
            [], dataset.stats.max_seq_length, learner.device
        ) if False else None
        train_batch = merge_offline_online(
            offline_batch,
            _fake_online_batch(dataset, batch_size - offline_bs, learner.device),
            0.5,
        )
        start = time.perf_counter()
        learner.train_on_batch(
            train_batch,
            t_env=index * 2000,
            episode_delta=int(cfg.get("batch_size_run", 8)),
            offline_bs=offline_bs,
            protection_weight=0.1,
            cql_weight=0.0,
        )
        updates.append(time.perf_counter() - start)

    n_agents = dataset.stats.n_agents
    n_envs = int(cfg.get("batch_size_run", 8))
    episode_len = int(dataset.stats.median_episode_length)
    steps_per_iteration = n_envs * episode_len
    per_iteration = steps_per_iteration * selection * n_envs / n_envs
    print(f"config: {args.config}")
    print(f"agents: {n_agents}  envs in parallel: {n_envs}  median episode: {episode_len}")
    print(f"one selection of one env: {1000 * selection:.2f} ms")
    print(f"one training update: {np.mean(updates):.2f} s")
    iterations = 3_000_000 / steps_per_iteration
    total = iterations * (steps_per_iteration * selection + np.mean(updates))
    print(
        f"one iteration = {steps_per_iteration} env steps; "
        f"{1000 * steps_per_iteration * selection / 1000:.1f} s of selection + "
        f"{np.mean(updates):.1f} s of update"
    )
    print(
        f"3,000,000 steps = {iterations:.0f} iterations = "
        f"{total / 3600:.1f} h -> {steps_per_iteration / (total / iterations) * 3600:.0f} steps/s"
    )
    return 0


def _fake_online_batch(dataset, n, device):
    """An online batch of the right shape, built from the offline rows."""
    import torch

    stats = dataset.stats
    obs = torch.zeros(n, stats.max_seq_length, stats.n_agents, stats.obs_dim, device=device)
    actions = torch.zeros(n, stats.max_seq_length, stats.n_agents, 1, dtype=torch.long, device=device)
    state = torch.zeros(n, stats.max_seq_length, stats.state_dim, device=device)
    avail = torch.zeros(n, stats.max_seq_length, stats.n_agents, stats.n_actions, dtype=torch.bool, device=device)
    reward = torch.zeros(n, stats.max_seq_length, 1, device=device)
    term = torch.zeros(n, stats.max_seq_length, 1, device=device)
    filled = torch.zeros(n, stats.max_seq_length, 1, device=device)
    return {
        "obs": obs,
        "actions": actions,
        "state": state,
        "avail_actions": avail,
        "reward": reward,
        "terminated": term,
        "filled": filled,
        "next_obs": obs,
        "next_actions": actions,
        "next_state": state,
        "next_avail_actions": avail,
        "next_reward": reward,
        "next_terminated": term,
        "next_filled": filled,
    }


if __name__ == "__main__":
    raise SystemExit(main())
