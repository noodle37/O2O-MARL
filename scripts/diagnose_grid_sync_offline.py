#!/usr/bin/env python3
# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Diagnose what an offline checkpoint actually learned on the Controlled Beacon.

The offline success rate alone cannot say *why* a large-M prior fails: the
learner may never have learned to walk to the goal at all (a generic learning
failure), or it may walk to the goal but never treat "everybody is home at the
same time" as valuable (a joint-value failure, i.e. the coverage problem).

This script replays the greedy policy of a saved checkpoint and reports, per
step:

* the mean distance of the agents to their goal (does the prior still teach the
  per-agent approach?),
* the fraction of agents that are home (does it teach arriving?),
* whether the joint sync event ever fires (does it certify the joint value?).

Usage:
  python scripts/diagnose_grid_sync_offline.py --run-root checkpoints/grid_sync_m
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.local_dataset import load_episode_dataset_from_npz  # noqa: E402
from envs.grid_sync import GridSync  # noqa: E402
from ovmse.learner import PaperQMIXLearner  # noqa: E402
from utils.checkpoint import load_qmix_checkpoint  # noqa: E402


def build_learner(n_agents: int, n_actions: int, obs_dim: int, state_dim: int, device: str):
    return PaperQMIXLearner(
        n_agents=n_agents,
        n_actions=n_actions,
        obs_dim=obs_dim,
        state_dim=state_dim,
        linear_layer_dim=64,
        recurrent_layer_dim=64,
        mixer_embed_dim=32,
        mixer_hyper_dim=64,
        learning_rate=1e-3,
        gamma=0.99,
        td_lambda=0.6,
        grad_norm_clip=10.0,
        target_update_interval=200,
        batch_size_run=1,
        add_agent_id_to_obs=True,
        raw_cql=False,
        moderate_lambda=False,
        cql_weight=1.0,
        online_cql_weight=0.0,
        num_ood_actions=32,
        softmax_temp=0.5,
        max_behaviour_filled_steps=200_000,
        use_ovm=False,
        mixing_ratio=0.0,
        lambda_memory_end=0.1,
        lambda_anneal_steps=0,
        device=device,
    )


def diagnose(
    ckpt_path: str,
    n_agents: int,
    n_episodes: int,
    device: str,
    seed: int = 0,
) -> Dict[str, float]:
    env = GridSync(f"m{n_agents}", seed=seed)
    obs_dim = env.observation_shape[0]
    state_dim = len(env.reset()[1]["state"])
    learner = build_learner(n_agents, env.num_actions, obs_dim, state_dim, device)
    load_qmix_checkpoint(ckpt_path, learner, load_optimizer=False)

    dist_curves: List[List[float]] = []
    home_curves: List[List[float]] = []
    successes: List[float] = []
    lengths: List[int] = []
    final_dists: List[float] = []
    final_home: List[float] = []

    for ep in range(n_episodes):
        obs, info = env.reset()
        learner.reset_eval_hidden()
        dists: List[float] = []
        homes: List[float] = []
        done = False
        while not done:
            agents = sorted(obs.keys())
            actions = learner.select_actions_eval(
                obs,
                {a: np.ones(env.num_actions, dtype=np.float32) for a in agents},
                0.0,
                env_state=info.get("state"),
            )
            dist = np.abs(env._environment.positions - env._environment.goals).sum(axis=1)
            dists.append(float(dist.mean()))
            homes.append(float((dist == 0).mean()))
            obs, _rewards, terminal, trunc, info = env.step(actions)
            done = bool(terminal["agent_0"]) or bool(trunc["agent_0"])
        dist_curves.append(dists)
        home_curves.append(homes)
        successes.append(1.0 if env._environment.success else 0.0)
        lengths.append(len(dists))
        final_dists.append(dists[-1])
        final_home.append(homes[-1])

    max_len = max(len(c) for c in dist_curves)
    dist_mat = np.full((len(dist_curves), max_len), np.nan)
    home_mat = np.full((len(home_curves), max_len), np.nan)
    for i, c in enumerate(dist_curves):
        dist_mat[i, : len(c)] = c
    for i, c in enumerate(home_curves):
        home_mat[i, : len(c)] = c

    return {
        "n_agents": n_agents,
        "n_episodes": n_episodes,
        "sync_rate": float(np.mean(successes)),
        "mean_episode_length": float(np.mean(lengths)),
        "mean_dist_curve": np.nanmean(dist_mat, axis=0).tolist(),
        "mean_home_curve": np.nanmean(home_mat, axis=0).tolist(),
        "final_mean_dist": float(np.mean(final_dists)),
        "final_mean_home_frac": float(np.mean(final_home)),
        "min_mean_dist_over_episode": float(np.nanmean(np.nanmin(dist_mat, axis=1))),
        "max_mean_home_frac_over_episode": float(np.nanmean(np.nanmax(home_mat, axis=1))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", default="checkpoints/grid_sync_m")
    parser.add_argument("--agents", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--ckpt-subdir",
        default="offline",
        help="Checkpoint sub-directory: 'offline' (fixed budget) or 'offline_long'.",
    )
    parser.add_argument("--out", default="logs/grid_sync_m/offline_policy_diagnostic.json")
    args = parser.parse_args()

    run_root = os.path.join(ROOT, args.run_root)
    out: List[Dict[str, float]] = []
    for m in args.agents:
        for seed in args.seeds:
            ckpt = os.path.join(
                run_root, f"m{m}", f"seed{seed}", args.ckpt_subdir, f"ovmse_paper_seed{seed}_best.pt"
            )
            if not os.path.isfile(ckpt):
                print(f"[skip] {ckpt} missing")
                continue
            stats = diagnose(ckpt, m, args.episodes, args.device, seed=seed)
            stats["seed"] = seed
            stats["ckpt_subdir"] = args.ckpt_subdir
            out.append(stats)
            print(
                f"M={m} seed={seed} [{args.ckpt_subdir}]: sync={stats['sync_rate']:.3f} "
                f"final_dist={stats['final_mean_dist']:.2f} "
                f"best_dist={stats['min_mean_dist_over_episode']:.2f} "
                f"max_home={stats['max_mean_home_frac_over_episode']:.3f}",
                flush=True,
            )

    out_path = os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
