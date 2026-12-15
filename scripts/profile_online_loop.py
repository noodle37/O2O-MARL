#!/usr/bin/env python3
"""Wall-clock of one rollout iteration of the online loop.

The loop alternates between collecting batch_size_run episodes in parallel
and running one gradient update.  This script times both parts the way the
loop runs them, and reports the resulting rate for the given budget.

Usage:
  python scripts/profile_online_loop.py --config configs/sage_val_global_joint_3s_vs_5z_3m.yaml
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
from training.rollout import collect_parallel, merge_offline_online, stack_episodes  # noqa: E402
from utils.checkpoint import load_qmix_checkpoint  # noqa: E402
from utils.paths import resolve_path  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/sage_val_global_joint_3s_vs_5z_3m.yaml",
    )
    parser.add_argument("--iterations", type=int, default=3)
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

    batch_size_run = int(cfg.get("batch_size_run", 8))
    envs = [make_env(cfg, seed=int(cfg["seed"]) + i) for i in range(batch_size_run)]
    buffer = deque(maxlen=int(cfg.get("buffer_size", 5000)))
    batch_size = int(cfg.get("batch_size", 128))
    offline_bs = int(round(batch_size * 0.5))
    rng = np.random.default_rng(int(cfg["seed"]) + 1)

    rollout_total = 0.0
    update_total = 0.0
    steps_total = 0
    lengths = []
    for iteration in range(args.iterations):
        start = time.perf_counter()
        episodes = collect_parallel(envs, learner, 0.05)
        rollout = time.perf_counter() - start
        for episode in episodes:
            buffer.append(episode)
        steps = int(sum(int(ep["length"]) for ep in episodes))
        lengths.extend(int(ep["length"]) for ep in episodes)

        start = time.perf_counter()
        n_online = batch_size - offline_bs
        if len(buffer) >= n_online:
            picked = rng.choice(len(buffer), size=n_online, replace=False)
        else:
            # the real loop skips the update until the buffer holds
            # batch_size episodes; for the timing the same number of rows is
            # sampled with replacement
            picked = rng.choice(len(buffer), size=n_online, replace=True)
        online_batch = stack_episodes(
            [buffer[int(i)] for i in picked],
            dataset.stats.max_seq_length,
            learner.device,
        )
        offline_batch = dataset.sample(offline_bs, rng, device=learner.device)
        train_batch = merge_offline_online(offline_batch, online_batch, 0.5)
        learner.train_on_batch(
            train_batch,
            t_env=iteration * steps,
            episode_delta=batch_size_run,
            offline_bs=offline_bs,
            protection_weight=0.1,
            cql_weight=0.0,
        )
        update = time.perf_counter() - start

        rollout_total += rollout
        update_total += update
        steps_total += steps
        print(
            f"iter {iteration}: {steps} steps, episode lengths "
            f"{sorted(int(ep['length']) for ep in episodes)} | rollout {rollout:6.2f}s "
            f"| update {update:5.2f}s"
        )

    total = rollout_total + update_total
    rate = steps_total / total
    print()
    print(f"config: {args.config}")
    print(f"envs in parallel: {batch_size_run}  episode length min/median/max: "
          f"{min(lengths)}/{int(np.median(lengths))}/{max(lengths)}")
    print(f"rollout {rollout_total:.1f}s ({100 * rollout_total / total:.0f}%), "
          f"update {update_total:.1f}s ({100 * update_total / total:.0f}%)")
    print(f"rate: {rate:.1f} env steps/s -> "
          f"{3_000_000 / rate / 3600:.1f} h for 3,000,000 steps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
