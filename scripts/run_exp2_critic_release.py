#!/usr/bin/env python3
"""Experiment 2: can the critic's judgement guide what is kept?

Measurement only, no parameter update.

At every probe state taken from a successful offline-teacher episode we force
one joint action and then continue with the current team policy:

    branch A: force the all-offline greedy joint action a_off
    branch B: force the current team's greedy joint action a_cur
    both branches continue with the same current team policy

The measured difference is G(a_off) - G(a_cur). The predicted difference comes
from a critic: Q_critic(s, a_off) - Q_critic(s, a_cur). Two critics are
recorded, because they answer different questions:

    offline critic  the frozen teacher -- the judgement a retention rule reads
    current critic  the fine-tuned net -- the judgement that would trigger a release

States where the current critic prefers the current action while the teacher
still prefers its own are the "release" states and are the primary analysis
set.

Usage:
  python scripts/run_exp2_critic_release.py \
      --config configs/5m_vs_6m.yaml \
      --offline-ckpt checkpoints/dare_o2o_20261115/5m_vs_6m/offline/ovmse_paper_seed1_best.pt \
      --online-ckpt checkpoints/exp_teammate_5m_vs_6m/seed1/ovmse_paper_online_ovmse_seed1.pt \
      --n-states 96 --reps 8 --out logs/exp2_critic_release/raw.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.exp_common import (
    BranchRunner,
    build_measurement_setup,
    make_policy,
    mix_joint_q,
    rollout,
    branch_return,
)


def greedy_joint(q: torch.Tensor, legal: torch.Tensor) -> tuple:
    return tuple(int(x) for x in q.masked_fill(~legal, -1e9).argmax(dim=-1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/5m_vs_6m.yaml")
    ap.add_argument("--offline-ckpt", required=True)
    ap.add_argument("--online-ckpt", required=True)
    ap.add_argument("--n-states", type=int, default=96)
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--noise-seed", type=int, default=20261128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg, learner, env, nets, meta = build_measurement_setup(
        args.config,
        args.offline_ckpt,
        args.online_ckpt,
        device=args.device,
        overrides=args.overrides,
    )
    n_agents = meta["n_agents"]
    teacher_policy = make_policy(nets, ["offline"] * n_agents, meta)
    current_policy = make_policy(nets, ["online"] * n_agents, meta)

    n_wanted = 2 if args.smoke else int(args.n_states)
    workers = 2 if args.smoke else max(1, int(args.workers))
    reps = 2 if args.smoke else int(args.reps)

    records: List[dict] = []
    discarded = 0
    conflicts = 0
    n_states = 0
    n_seen = 0
    seed = int(args.seed_start)
    started = time.time()

    # The records are written as they are produced: a measurement that is
    # interrupted must not throw away the states it has already measured.
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    sink = open(args.out, "w", encoding="utf-8")
    while n_states < n_wanted and seed < args.seed_start + 40 * n_wanted:
        runner = BranchRunner(cfg, seed=seed, workers=workers)
        try:
            index, base_env = runner.env_for()
            try:
                rec = rollout(
                    base_env,
                    teacher_policy,
                    shadow_sources=["offline", "online"],
                    eps=0.0,
                    rng=np.random.default_rng(seed),
                    episode_index=seed,
                )
            finally:
                runner.release(index)
            n_seen += 1
            if not rec["won"]:
                seed += 1
                continue
            steps = rec["steps"]
            length = len(steps)
            for frac in (0.3, 0.7):
                if n_states >= n_wanted:
                    break
                t_probe = max(1, min(length - 2, int(round(frac * (length - 1)))))
                step = steps[t_probe]
                legal = step["legal"]
                q_off = step["q_shadow"]["offline"]
                q_on = step["q_shadow"]["online"]
                a_off = greedy_joint(q_off, legal)
                a_cur = greedy_joint(q_on, legal)
                if a_off == a_cur:
                    continue
                conflicts += 1
                dq_off = mix_joint_q(
                    nets["offline"].mixer, q_off, a_off, step["state"]
                ) - mix_joint_q(nets["offline"].mixer, q_off, a_cur, step["state"])
                dq_on = mix_joint_q(
                    nets["online"].mixer, q_on, a_off, step["state"]
                ) - mix_joint_q(nets["online"].mixer, q_on, a_cur, step["state"])
                prefix = [s["action"] for s in steps[: t_probe + 1]]
                jobs = []
                keys = []
                for joint_key, joint in (("a_off", list(a_off)), ("a_cur", list(a_cur))):
                    for rep in range(reps):
                        keys.append((joint_key, rep))
                        jobs.append(
                            lambda env, joint=joint, rep=rep: branch_return(
                                env,
                                current_policy,
                                prefix,
                                t_probe,
                                joint,
                                step["state"],
                                gamma=args.gamma,
                                eps=args.eps,
                                noise_seed=args.noise_seed,
                                episode_index=rep,
                            )
                        )
                results = runner.run_jobs(jobs)
                per_key = {"a_off": [], "a_cur": []}
                for (joint_key, rep), (value, status) in zip(keys, results):
                    if status != "ok" or value is None:
                        discarded += 1
                        continue
                    per_key[joint_key].append(float(value))
                if not per_key["a_off"] or not per_key["a_cur"]:
                    continue
                g_off = float(np.mean(per_key["a_off"]))
                g_cur = float(np.mean(per_key["a_cur"]))
                record = {
                    "state_id": n_states,
                    "seed": seed,
                    "probe_t": t_probe,
                    "dq_offline": float(dq_off),
                    "dq_online": float(dq_on),
                    "g_a_off": g_off,
                    "g_a_cur": g_cur,
                    "dg": g_off - g_cur,
                    "n_rep": min(len(per_key["a_off"]), len(per_key["a_cur"])),
                    "release": bool(dq_on < 0.0 and dq_off > 0.0),
                    "conflict_only": bool(dq_off > 0.0 and dq_on < 0.0),
                }
                records.append(record)
                sink.write(json.dumps(record) + "\n")
                sink.flush()
                n_states += 1
                print(
                    f"[exp2] state {n_states}/{n_wanted} seed={seed} "
                    f"conflicts={conflicts} discarded={discarded} "
                    f"elapsed={time.time() - started:.0f}s",
                    flush=True,
                )
            seed += 1
        finally:
            runner.close()

    sink.close()
    summary = {
        "n_probe_states": n_states,
        "n_episodes_seen": n_seen,
        "n_conflicts": conflicts,
        "n_records": len(records),
        "n_discarded": discarded,
        "reps": reps,
        "workers": workers,
        "eps": args.eps,
        "gamma": args.gamma,
        "elapsed_s": round(time.time() - started, 1),
    }
    with open(os.path.splitext(args.out)[0] + "_setup.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(f"[exp2] wrote {len(records)} records to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
