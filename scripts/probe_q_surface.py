#!/usr/bin/env python3
# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Measure how well the frozen offline Q is calibrated off the data's joint-action manifold.

The offline coverage numbers say how many joint actions the *dataset* contains.
They say nothing about the frozen offline *Q function*, which is what the OVM
target (``max(offline_Q, td_target)``) actually reads during online fine-tuning.

This script answers one question per state: how does ``Q_tot`` of the joint
action the dataset contains compare with ``Q_tot`` of joint actions the dataset
never contains?  If the offline Q is inflated on the off-manifold joint
actions, then every online transition that executes such an action inherits an
inflated OVM target, and the live Q is trained upward at exactly the points
the online policy is about to visit.  That is the mechanism by which a large M
can turn an offline prior into a liability.

The measurement is training-free: it only reads the saved offline checkpoint.

Usage:
  python scripts/probe_q_surface.py --agents 1 2 4 8 --seeds 1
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
        use_ovm=True,
        mixing_ratio=0.0,
        lambda_memory_end=0.1,
        lambda_anneal_steps=0,
        device=device,
    )


def probe(
    ckpt_path: str,
    npz_path: str,
    n_agents: int,
    n_states: int,
    n_random: int,
    device: str,
    seed: int = 0,
) -> Dict[str, float]:
    env = GridSync(f"m{n_agents}", seed=seed)
    obs_dim = env.observation_shape[0]
    state_dim = len(env.reset()[1]["state"])
    n_actions = env.num_actions

    learner = build_learner(n_agents, n_actions, obs_dim, state_dim, device)
    load_qmix_checkpoint(ckpt_path, learner, load_optimizer=False)
    # Frozen reference copy: the same weights, but read-only, exactly as the
    # online phase uses it for the OVM target.
    learner.load_offline_for_ovm(ckpt_path)

    data = load_episode_dataset_from_npz(npz_path, device=device)
    b = min(32, data.obs.shape[0])
    t = data.obs.shape[1]
    batch = {
        "obs": data.obs[:b].to(device),
        "actions": data.actions[:b].to(device),
        "state": data.state[:b].to(device),
        "avail_actions": data.avail_actions[:b].to(device),
        "reward": data.reward[:b].to(device),
        "terminated": data.terminated[:b].to(device),
        "filled": data.filled[:b].to(device),
    }

    rng = np.random.default_rng(1234)
    with torch.no_grad():
        utils = learner._offline_unroll(batch)  # [B, T, N, A] frozen offline utilities

    # Pick filled (episode, step) positions.
    filled = batch["filled"][:, :, 0].cpu().numpy() > 0.5
    positions = [(int(i), int(ti)) for i in range(b) for ti in range(t) if filled[i, ti]]
    if not positions:
        raise RuntimeError("no filled positions")
    pick = rng.choice(len(positions), size=min(n_states, len(positions)), replace=False)

    q_data: List[float] = []
    q_greedy: List[float] = []
    q_rand: List[float] = []
    frac_rand_above_data: List[float] = []
    per_agent_gap: List[float] = []

    for pi in pick:
        bi, ti = positions[int(pi)]
        u = utils[bi, ti]  # [N, A]
        state = batch["state"][bi, ti]
        data_actions = batch["actions"][bi, ti, :, 0].long()
        greedy_actions = u.argmax(dim=1)

        qd = torch.gather(u, 1, data_actions.unsqueeze(1)).squeeze(1)
        qg = torch.gather(u, 1, greedy_actions.unsqueeze(1)).squeeze(1)
        tot_data = float(learner.offline_mixer(qd.unsqueeze(0).unsqueeze(0), state.unsqueeze(0).unsqueeze(0)).reshape(-1)[0])
        tot_greedy = float(learner.offline_mixer(qg.unsqueeze(0).unsqueeze(0), state.unsqueeze(0).unsqueeze(0)).reshape(-1)[0])
        q_data.append(tot_data)
        q_greedy.append(tot_greedy)

        rand_actions = torch.from_numpy(
            rng.integers(0, n_actions, size=(n_random, n_agents))
        ).long().to(u.device)
        u_rand = torch.gather(
            u.unsqueeze(0).expand(n_random, -1, -1), 2, rand_actions.unsqueeze(-1)
        ).squeeze(-1)  # [K, N]
        state_rep = state.unsqueeze(0).expand(n_random, -1)
        tot_rand = learner.offline_mixer(u_rand.unsqueeze(1), state_rep.unsqueeze(1)).reshape(-1)
        q_rand.extend([float(x) for x in tot_rand.cpu().numpy()])
        frac_rand_above_data.append(float((tot_rand > tot_data).float().mean().item()))
        # Per-agent spread: how much does the frozen Q vary over the actions of
        # a single agent, holding the others at the data action?
        spread = float((u.max(dim=1).values - u.min(dim=1).values).mean().item())
        per_agent_gap.append(spread)

    q_data_arr = np.asarray(q_data)
    q_rand_arr = np.asarray(q_rand)
    return {
        "n_agents": n_agents,
        "n_states": len(q_data),
        "n_random_per_state": n_random,
        "q_tot_data_action_mean": float(q_data_arr.mean()),
        "q_tot_data_action_std": float(q_data_arr.std()),
        "q_tot_greedy_action_mean": float(np.mean(q_greedy)),
        "q_tot_random_mean": float(q_rand_arr.mean()),
        "q_tot_random_max": float(q_rand_arr.max()),
        "q_tot_random_p99": float(np.percentile(q_rand_arr, 99)),
        "excess_random_minus_data": float(q_rand_arr.mean() - q_data_arr.mean()),
        "frac_random_above_data_action": float(np.mean(frac_rand_above_data)),
        "per_agent_q_spread_mean": float(np.mean(per_agent_gap)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", default="checkpoints/grid_sync_m")
    parser.add_argument("--data-root", default="data/grid_sync")
    parser.add_argument("--agents", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--n-states", type=int, default=256)
    parser.add_argument("--n-random", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default="logs/grid_sync_m/q_surface.json")
    args = parser.parse_args()

    run_root = os.path.join(ROOT, args.run_root)
    data_root = os.path.join(ROOT, args.data_root)
    out: List[Dict[str, float]] = []
    for m in args.agents:
        for seed in args.seeds:
            ckpt = os.path.join(
                run_root, f"m{m}", f"seed{seed}", "offline", f"ovmse_paper_seed{seed}_best.pt"
            )
            npz = os.path.join(data_root, f"m{m}", "offline.npz")
            if not (os.path.isfile(ckpt) and os.path.isfile(npz)):
                print(f"[skip] M={m} seed={seed}: {ckpt if not os.path.isfile(ckpt) else npz} missing")
                continue
            stats = probe(
                ckpt, npz, m, args.n_states, args.n_random, args.device, seed=seed
            )
            stats["seed"] = seed
            out.append(stats)
            print(
                f"M={m} seed={seed}: Q(data)={stats['q_tot_data_action_mean']:.3f} "
                f"Q(random)={stats['q_tot_random_mean']:.3f} "
                f"Q(random max)={stats['q_tot_random_max']:.3f} "
                f"excess={stats['excess_random_minus_data']:+.3f} "
                f"frac_rand>q_data={stats['frac_random_above_data_action']:.3f}",
                flush=True,
            )

    out_path = os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
