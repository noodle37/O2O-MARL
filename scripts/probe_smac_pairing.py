#!/usr/bin/env python3
# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Probe SMAC v1 episode pairing semantics for the CFPA counterfactual evaluation.

CFPA compares an all-online rollout against N rollouts in which one agent at a
time is replaced by the frozen offline policy.  For that comparison to be
*paired*, the baseline and every branch must start from the same scenario.

Two candidate implementations are possible:

  A. ``fresh``  -- one environment instance per (scenario, branch), all created
     with the same seed, each performing exactly one reset.
  B. ``reset``  -- one environment instance per scenario, reset between the
     baseline and every branch.

This script measures which of them actually reproduces the same initial state,
and how long an environment instance costs to build.

Usage:
    SC2PATH=/path/to/StarCraftII python scripts/probe_smac_pairing.py \
        --scenario 5m_vs_6m --steps 20
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np

from envs import get_environment


def _state(env) -> np.ndarray:
    obs, info = env.reset()
    return np.asarray(info["state"], dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="5m_vs_6m")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--steps", type=int, default=20, help="actions per episode")
    parser.add_argument("--reps", type=int, default=3, help="branches per scenario")
    args = parser.parse_args()

    seed = int(args.seed)

    # --- A. fresh instances, same seed, one reset each ------------------------
    t0 = time.perf_counter()
    envs = [get_environment("cfcql", "smac_v1", args.scenario, seed=seed) for _ in range(args.reps + 1)]
    build_s = time.perf_counter() - t0
    states = []
    for env in envs:
        obs, info = env.reset()
        states.append(np.asarray(info["state"], dtype=np.float64))
    same_fresh = all(np.allclose(states[0], s) for s in states[1:])
    print(f"[fresh ] build={build_s:.2f}s for {len(envs)} envs "
          f"({build_s / max(len(envs), 1):.2f}s/env)  identical_initial_state={same_fresh}")
    del envs

    # --- B. one instance, reset between branches ------------------------------
    env = get_environment("cfcql", "smac_v1", args.scenario, seed=seed)
    t0 = time.perf_counter()
    s1 = _state(env)
    s2 = _state(env)
    reset_s = time.perf_counter() - t0
    print(f"[reset] two resets in {reset_s:.2f}s  identical_initial_state={np.allclose(s1, s2)}")
    print(f"        max|state1-state2| = {np.abs(s1 - s2).max():.6f}")
    del env

    # --- C. does an *identical action sequence* reproduce the scenario? ------
    env_a = get_environment("cfcql", "smac_v1", args.scenario, seed=seed)
    env_b = get_environment("cfcql", "smac_v1", args.scenario, seed=seed)
    obs_a, info_a = env_a.reset()
    obs_b, info_b = env_b.reset()
    same_obs = all(np.allclose(obs_a[k], obs_b[k]) for k in obs_a)
    print(f"[pair ] two fresh envs, same seed -> identical observations={same_obs}")
    for _ in range(args.steps):
        actions = {k: 0 for k in obs_a}
        obs_a, _, term_a, _, info_a = env_a.step(actions)
        obs_b, _, term_b, _, info_b = env_b.step(actions)
    same_state = np.allclose(
        np.asarray(info_a["state"], dtype=np.float64),
        np.asarray(info_b["state"], dtype=np.float64),
    )
    print(f"[pair ] after {args.steps} identical steps -> identical states={same_state}")
    del env_a, env_b


if __name__ == "__main__":
    main()
