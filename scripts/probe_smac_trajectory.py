#!/usr/bin/env python3
# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Probe SMAC v1 trajectory-level pairing semantics for CFPA.

CFPA compares an all-online rollout against N rollouts in which one agent at a
time plays the frozen offline policy.  The comparison is only *paired* if the
baseline and every branch face the same environment stochasticity.

This script measures, for a fixed legal action sequence:

  1. two resets of the *same* env instance vs. the same seed;
  2. two *fresh* env instances with the same seed.

If (1) reproduces the trajectory exactly, one env per scenario suffices and the
baseline/branches can reuse it via ``reset()``; otherwise each branch needs its
own instance.

Usage:
    SC2PATH=/path/to/StarCraftII python scripts/probe_smac_trajectory.py \
        --scenario 5m_vs_6m --steps 40
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from envs import get_environment


def legal_action(legals: dict, agent: str, rng: np.random.Generator) -> int:
    options = np.nonzero(np.asarray(legals[agent]) > 0)[0]
    if options.size == 0:
        return 0
    return int(rng.choice(options))


def rollout(env, steps: int, rng: np.random.Generator):
    """Run one episode with a seeded random-legal policy; return the state trace."""
    obs, info = env.reset()
    trace = [np.asarray(info["state"], dtype=np.float64).copy()]
    total_reward = 0.0
    for _ in range(steps):
        actions = {a: legal_action(info["legals"], a, rng) for a in sorted(obs.keys())}
        obs, rewards, terminal, trunc, info = env.step(actions)
        total_reward += float(np.mean(list(rewards.values())))
        trace.append(np.asarray(info["state"], dtype=np.float64).copy())
        if all(terminal.values()) or all(trunc.values()):
            break
    return np.asarray(trace), total_reward


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="5m_vs_6m")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()

    seed = int(args.seed)

    # --- A. same instance, two resets ---------------------------------------
    env = get_environment("cfcql", "smac_v1", args.scenario, seed=seed)
    t0 = time.perf_counter()
    trace_a, ret_a = rollout(env, args.steps, np.random.default_rng(7))
    t_a = time.perf_counter() - t0
    t0 = time.perf_counter()
    trace_b, ret_b = rollout(env, args.steps, np.random.default_rng(7))
    t_b = time.perf_counter() - t0
    len_a, len_b = len(trace_a), len(trace_b)
    n = min(len_a, len_b)
    diff = float(np.abs(trace_a[:n] - trace_b[:n]).max()) if n else float("nan")
    print(
        f"[reset-same-env] ep1 len={len_a} ret={ret_a:.4f} ({t_a:.1f}s) | "
        f"ep2 len={len_b} ret={ret_b:.4f} ({t_b:.1f}s) | "
        f"identical_trace={np.allclose(trace_a[:n], trace_b[:n])} max|diff|={diff:.6f}"
    )
    del env

    # --- B. two fresh instances, same seed ----------------------------------
    env_x = get_environment("cfcql", "smac_v1", args.scenario, seed=seed)
    env_y = get_environment("cfcql", "smac_v1", args.scenario, seed=seed)
    t0 = time.perf_counter()
    trace_x, ret_x = rollout(env_x, args.steps, np.random.default_rng(7))
    trace_y, ret_y = rollout(env_y, args.steps, np.random.default_rng(7))
    t_pair = time.perf_counter() - t0
    n = min(len(trace_x), len(trace_y))
    diff = float(np.abs(trace_x[:n] - trace_y[:n]).max()) if n else float("nan")
    print(
        f"[fresh-pair     ] ep len={len(trace_x)}/{len(trace_y)} "
        f"ret={ret_x:.4f}/{ret_y:.4f} ({t_pair:.1f}s for 2) | "
        f"identical_trace={np.allclose(trace_x[:n], trace_y[:n])} max|diff|={diff:.6f}"
    )
    del env_x, env_y


if __name__ == "__main__":
    main()
