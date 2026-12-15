#!/usr/bin/env python3
"""Four-condition branch games for the offline pairing rule.

For every examined state the two chosen agents each get two candidate
actions, which gives four conditions:

    (a, b)   (a, b')   (a', b)   (a', b')

Each condition is forced for exactly one step from the same state; the other
agents take the same action in all four conditions, and all four then
continue with the same fixed policy.  The recorded return is the discounted
return from that step onwards.

The examined states come from greedy games of the fixed checkpoint, which is
where the rule would be triggered during online training.  Coverage is the
share of steps in those games on which the rule gives a prediction.

Usage:

    python scripts/run_pairing_branch.py \
        --config configs/ovmse_online_3s_vs_5z.yaml \
        --ckpt checkpoints/cfcql_offline_3s_vs_5z/seed1/ovmse_paper_seed1_best.pt \
        --pair 0,1 --n-states 96 --states-per-episode 2 --reps 8 \
        --workers 8 --eps 0.05 --out logs/pairing_branch/raw.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.exp_common import (  # noqa: E402
    BranchRunner,
    branch_return,
    build_measurement_setup,
    make_policy,
    rollout,
)
from scripts.pairing_rule import PairingRule  # noqa: E402


def greedy_joint(q, legal) -> Tuple[int, ...]:
    return tuple(int(x) for x in q.masked_fill(~legal, -1e9).argmax(dim=-1))


def pick_evenly(indices: List[int], n: int) -> List[int]:
    """Up to n evenly spaced entries of a sorted index list."""
    if n <= 0 or not indices:
        return []
    if len(indices) <= n:
        return list(indices)
    # interior points, so that the first and the last predicted step of a game
    # are not the ones that get examined
    positions = np.linspace(0, len(indices) - 1, num=n + 2)[1:-1].round().astype(int)
    return [indices[int(p)] for p in positions]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/ovmse_online_3s_vs_5z.yaml")
    ap.add_argument("--ckpt", required=True, help="the fixed checkpoint the branches continue with")
    ap.add_argument("--pair", default="0,1", help="the two examined agents")
    ap.add_argument("--n-states", type=int, default=96)
    ap.add_argument("--states-per-episode", type=int, default=2)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eps", type=float, default=0.05, help="exploration noise of the continuation")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--noise-seed", type=int, default=20261128)
    ap.add_argument("--seed-start", type=int, default=1000)
    ap.add_argument("--max-episodes", type=int, default=400)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--min-neighbors", type=int, default=8)
    ap.add_argument("--min-support", type=int, default=4)
    ap.add_argument("--margin", type=int, default=1)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    from training.factory import load_vault_dataset

    cfg, learner, env, nets, meta = build_measurement_setup(
        args.config, args.ckpt, None, device=args.device, overrides=args.overrides
    )
    n_agents, n_actions = meta["n_agents"], meta["n_actions"]
    agent_i, agent_j = (int(x) for x in args.pair.split(","))
    if max(agent_i, agent_j) >= n_agents or agent_i == agent_j:
        raise SystemExit(f"--pair must name two different agents below {n_agents}")

    dataset = load_vault_dataset(cfg)
    rule, rule_info = PairingRule.from_dataset(
        dataset,
        split="design",
        test_frac=args.test_frac,
        k=args.k,
        min_neighbors=args.min_neighbors,
        min_support=args.min_support,
        margin=args.margin,
    )
    print(f"[pairing] rule built on {rule_info}", flush=True)

    policy = make_policy(nets, ["offline"] * n_agents, meta)

    n_wanted = 2 if args.smoke else int(args.n_states)
    workers = 2 if args.smoke else max(1, int(args.workers))
    reps = 2 if args.smoke else int(args.reps)
    per_episode = 1 if args.smoke else max(1, int(args.states_per_episode))
    max_episodes = 4 if args.smoke else int(args.max_episodes)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    sink = open(args.out, "w", encoding="utf-8")

    n_steps = 0
    n_predicted = 0
    abstain_reasons: Dict[str, int] = {}
    n_states = 0
    n_records = 0
    n_discarded = 0
    n_episodes = 0
    started = time.time()

    seed = int(args.seed_start)
    while n_states < n_wanted and n_episodes < max_episodes:
        runner = BranchRunner(cfg, seed=seed, workers=workers)
        try:
            index, base_env = runner.env_for()
            try:
                rec = rollout(
                    base_env,
                    policy,
                    shadow_sources=["offline"],
                    eps=0.0,
                    episode_index=seed,
                )
            finally:
                runner.release(index)
            n_episodes += 1
            steps = rec["steps"]
            length = len(steps)

            candidates: List[int] = []
            for t, step in enumerate(steps):
                if t < 1 or t > length - 2:
                    continue
                n_steps += 1
                legal = step["legal"].numpy()
                pred = rule.predict(step["state"], legal, agent_i, agent_j)
                if pred.abstain:
                    abstain_reasons[pred.reason] = abstain_reasons.get(pred.reason, 0) + 1
                    continue
                n_predicted += 1
                candidates.append(t)

            for t_probe in pick_evenly(candidates, per_episode):
                if n_states >= n_wanted:
                    break
                step = steps[t_probe]
                legal = step["legal"]
                q_off = step["q_shadow"]["offline"]
                base = list(greedy_joint(q_off, legal))
                pred = rule.predict(step["state"], legal.numpy(), agent_i, agent_j)
                if pred.abstain:
                    continue

                cells = pred.cells()
                forced = {}
                for key, (act_i, act_j) in cells.items():
                    joint = list(base)
                    joint[agent_i] = int(act_i)
                    joint[agent_j] = int(act_j)
                    forced[key] = joint
                prefix = [s["action"] for s in steps[: t_probe + 1]]

                keys: List[Tuple[str, int]] = []
                jobs = []
                for key in cells:
                    for rep in range(reps):
                        keys.append((key, rep))
                        jobs.append(
                            lambda env, key=key, rep=rep: branch_return(
                                env,
                                policy,
                                prefix,
                                t_probe,
                                forced[key],
                                step["state"],
                                gamma=args.gamma,
                                eps=args.eps,
                                noise_seed=args.noise_seed,
                                episode_index=rep,
                            )
                        )
                results = runner.run_jobs(jobs)

                for (key, rep), (value, status) in zip(keys, results):
                    if status != "ok" or value is None:
                        n_discarded += 1
                        continue
                    act_i, act_j = cells[key]
                    record = {
                        "state_id": n_states,
                        "seed": seed,
                        "probe_t": t_probe,
                        "episode_length": length,
                        "cell": key,
                        "act_i": int(act_i),
                        "act_j": int(act_j),
                        "rep": rep,
                        "return": float(value),
                        "a": pred.a,
                        "a_alt": pred.a_alt,
                        "b": pred.b,
                        "b_alt": pred.b_alt,
                        "support_s1": pred.support_s1,
                        "support_s2": pred.support_s2,
                        "predicted": pred.predicted,
                        "n_neighbors": pred.n_neighbors,
                        "mean_distance": pred.mean_distance,
                        "greedy_i": int(base[agent_i]),
                        "greedy_j": int(base[agent_j]),
                        "n_changed": int(act_i != base[agent_i]) + int(act_j != base[agent_j]),
                    }
                    sink.write(json.dumps(record) + "\n")
                    sink.flush()
                    n_records += 1
                n_states += 1
                print(
                    f"[pairing] state {n_states}/{n_wanted} seed={seed} t={t_probe} "
                    f"records={n_records} discarded={n_discarded} "
                    f"elapsed={time.time() - started:.0f}s",
                    flush=True,
                )
            seed += 1
        finally:
            runner.close()

    sink.close()
    summary = {
        "rule": rule_info,
        "pair": [agent_i, agent_j],
        "n_episodes": n_episodes,
        "n_steps_examined": n_steps,
        "n_steps_predicted": n_predicted,
        "coverage": (n_predicted / n_steps) if n_steps else float("nan"),
        "abstain_reasons": abstain_reasons,
        "n_states": n_states,
        "n_records": n_records,
        "n_discarded": n_discarded,
        "reps": reps,
        "eps": args.eps,
        "gamma": args.gamma,
        "noise_seed": args.noise_seed,
        "seed_start": int(args.seed_start),
        "elapsed_s": round(time.time() - started, 1),
    }
    with open(os.path.join(out_dir or ".", "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
