#!/usr/bin/env python3
"""Step 1 of the plan: check that a seeded episode can be reproduced bit for bit.

The whole experiment rests on one assumption: starting a fresh episode with the
same seed and replaying the same actions lands on exactly the same state.  If
that is not true, branches are not comparable and nothing else matters.

This script checks the assumption two ways for every map:

  fresh   a new environment instance with the same seed, relaunched, replaying
          the recorded actions
  reuse   the same environment instance, reset twice

The second one is expected to fail; it is included so the difference between
"relaunch with the seed" and "reset in place" is on record.

Usage:
    python scripts/verify_prefval_reproduction.py --maps 2s3z,5m_vs_6m,6h_vs_8z \
        --seeds 3 --steps 40 --out logs/prefval/reproduction.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("SC2PATH", "/home/jxy/StarCraftII")

from prefval.env import close_env, episode_done, make_env, mean_reward, relaunch  # noqa: E402


def run_and_record(env, seed, steps):
    """Play one episode of random legal actions; record states, actions, rewards."""
    rng = np.random.default_rng(seed)
    obs, info = relaunch(env)
    names = sorted(info["legals"].keys())
    states = [np.asarray(info["state"], dtype=np.float32).copy()]
    actions_log = []
    rewards = []
    for _ in range(steps):
        actions = {}
        for agent in names:
            options = np.flatnonzero(np.asarray(info["legals"][agent]).astype(bool))
            actions[agent] = int(rng.choice(options)) if options.size else 0
        actions_log.append(actions)
        obs, rew, terminals, truncations, info = env.step(actions)
        states.append(np.asarray(info["state"], dtype=np.float32).copy())
        rewards.append(mean_reward(rew))
        if episode_done(terminals, truncations):
            break
    return states, actions_log, rewards, names


def replay_and_compare(env, seed, states, actions_log, names, in_place=False):
    """Replay the recorded actions and compare every state along the way.

    ``in_place=True`` resets the same environment instance instead of starting
    a fresh one, which is the alternative the experiment must not use.
    """
    if in_place:
        obs, info = env.reset()
    else:
        obs, info = relaunch(env)

    first_bad = None
    max_diff = 0.0
    replayed_rewards = []
    initial_diff = float(
        np.max(
            np.abs(
                np.asarray(info["state"], dtype=np.float32).astype(np.float64)
                - states[0].astype(np.float64)
            )
        )
    )
    if not np.array_equal(np.asarray(info["state"], dtype=np.float32), states[0]):
        first_bad = -1  # the opening itself already differs

    for t, actions in enumerate(actions_log):
        try:
            obs, rew, terminals, truncations, info = env.step(actions)
        except Exception as exc:  # noqa: BLE001 - the point of the in-place check
            return {
                "steps": len(actions_log),
                "first_mismatch_step": t,
                "max_abs_state_diff": max_diff,
                "max_abs_opening_diff": initial_diff,
                "bitwise_identical": False,
                "replayed_return": float(sum(replayed_rewards)),
                "error": f"{type(exc).__name__}: {exc}",
            }
        replayed_rewards.append(mean_reward(rew))
        got = np.asarray(info["state"], dtype=np.float32)
        want = states[t + 1]
        diff = float(np.max(np.abs(got.astype(np.float64) - want.astype(np.float64))))
        max_diff = max(max_diff, diff)
        if first_bad is None and not np.array_equal(got, want):
            first_bad = t
        if episode_done(terminals, truncations):
            break
    return {
        "steps": len(actions_log),
        "first_mismatch_step": first_bad,
        "max_abs_state_diff": max_diff,
        "max_abs_opening_diff": initial_diff,
        "bitwise_identical": first_bad is None,
        "replayed_return": float(sum(replayed_rewards)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--maps", default="2s3z,5m_vs_6m,6h_vs_8z")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--out", default="logs/prefval/reproduction.json")
    args = ap.parse_args()

    maps = [m.strip() for m in args.maps.split(",") if m.strip()]
    results = []
    ok = True

    for map_name in maps:
        for s in range(args.seeds):
            seed = 1000 + s
            env = make_env(map_name, seed)
            try:
                states, actions_log, rewards, names = run_and_record(env, seed, args.steps)
                fresh = replay_and_compare(env, seed, states, actions_log, names)
                reuse = replay_and_compare(
                    env, seed, states, actions_log, names, in_place=True
                )
                record = {
                    "map": map_name,
                    "seed": seed,
                    "episode_length": len(actions_log),
                    "episode_return": float(sum(rewards)),
                    "fresh_instance": fresh,
                    "in_place_reset": reuse,
                }
                ok = ok and fresh["bitwise_identical"]
                results.append(record)
                print(
                    f"[{map_name} seed={seed}] fresh: identical={fresh['bitwise_identical']} "
                    f"first_mismatch={fresh['first_mismatch_step']} "
                    f"max_diff={fresh['max_abs_state_diff']:.3e} | "
                    f"in-place reset: identical={reuse['bitwise_identical']} "
                    f"first_mismatch={reuse['first_mismatch_step']} "
                    f"max_diff={reuse['max_abs_state_diff']:.3e}"
                    + (f" error={reuse['error']}" if "error" in reuse else ""),
                    flush=True,
                )
            finally:
                close_env(env)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"all_fresh_identical": ok, "records": results}, indent=2),
        encoding="utf-8",
    )
    print(f"\nALL FRESH INSTANCES BITWISE IDENTICAL: {ok}")
    print(f"written: {out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
