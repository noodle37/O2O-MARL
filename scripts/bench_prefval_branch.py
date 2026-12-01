#!/usr/bin/env python3
"""Measure where the time of one branch goes.

A branch costs a few seconds and the experiment needs hundreds of thousands of
them, so it is worth knowing which part is expensive: starting StarCraft II
again, replaying the prefix, or playing the rest of the episode.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("SC2PATH", "/home/jxy/StarCraftII")
torch.set_num_threads(1)

from prefval.collect import collect_episode  # noqa: E402
from prefval.env import close_env, make_env, relaunch, set_seed  # noqa: E402
from prefval.policy import legal_tensor  # noqa: E402
from prefval.registry import MAPS, online_path  # noqa: E402
from prefval.replay import run_branch  # noqa: E402
from scripts.run_prefval import build_bank  # noqa: E402


def main() -> None:
    map_name = sys.argv[1] if len(sys.argv) > 1 else "5m_vs_6m"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5

    env = make_env(map_name, 20000)
    device = torch.device("cpu")
    bank = build_bank(map_name, "ovmse", "final", env, device)

    t0 = time.time()
    relaunch(env)
    t_launch = time.time() - t0
    print(f"first relaunch (includes process start): {t_launch:.2f}s")

    t0 = time.time()
    for _ in range(n):
        relaunch(env)
    t_relaunch = (time.time() - t0) / n
    print(f"relaunch: {t_relaunch:.3f}s each")

    set_seed(env, 20000)
    rng = np.random.default_rng(0)
    t0 = time.time()
    episode = collect_episode(env, bank, "online", 0.0, rng, [0.2, 0.4, 0.6, 0.8])
    t_collect = time.time() - t0
    print(f"collect one episode ({episode['length']} steps): {t_collect:.2f}s "
          f"({t_collect / max(episode['length'], 1):.3f}s per step)")

    point = episode["points"][1]
    focal = bank.names[0]
    assignment = {a: "online" for a in bank.names}
    t0 = time.time()
    for _ in range(n):
        res = run_branch(env, bank, assignment, point, 3, focal, 0.99)
    t_branch = (time.time() - t0) / n
    print(f"one branch: {t_branch:.3f}s each (probe_t={point['probe_t']})")
    print(f"  -> relaunch is {t_relaunch / t_branch * 100:.0f}% of a branch")

    close_env(env)


if __name__ == "__main__":
    main()
