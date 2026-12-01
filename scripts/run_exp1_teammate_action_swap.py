#!/usr/bin/env python3
"""Experiment 1: does the teammate change alter the *relative* payoff of an old action?

Measurement only, no parameter update.

For every probe state taken from a successful offline-teacher episode we run a
2x2 matrix of branch games:

    teammate in {offline, fine-tuned}  x  focal agent's first action in
    {offline-preferred, one alternative}

The focal agent keeps the same continuation policy in all four cells, so the
difference of differences isolates the teammate change:

    Delta_off = R(a_off; offline teammates) - R(a_alt; offline teammates)
    Delta_on  = R(a_off; fine-tuned teammates) - R(a_alt; fine-tuned teammates)
    I         = Delta_on - Delta_off     (the two actions changed their order)
    M         = mean(R(.; fine-tuned)) - mean(R(.; offline))   (the whole team weakened)

Every seed gets its own set of environments, all created with that seed, so
the branches of one state start from the same map layout and the forced action
lands in the same state in every condition.

Usage:
  python scripts/run_exp1_teammate_action_swap.py \
      --config configs/5m_vs_6m.yaml \
      --offline-ckpt checkpoints/dare_o2o_20261115/5m_vs_6m/offline/ovmse_paper_seed1_best.pt \
      --online-ckpt checkpoints/exp_teammate_5m_vs_6m/seed1/ovmse_paper_online_ovmse_seed1.pt \
      --n-states 96 --reps 8 --out logs/exp1_teammate_action_swap/raw.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.exp_common import (
    BranchRunner,
    build_measurement_setup,
    make_policy,
    rollout,
    branch_return,
)
from scripts.verify_rank_reliability import SupportIndex


CELLS = (
    ("offline_team", "a_off"),
    ("offline_team", "a_alt"),
    ("online_team", "a_off"),
    ("online_team", "a_alt"),
)


def greedy_joint(q: torch.Tensor, legal: torch.Tensor) -> Tuple[int, ...]:
    return tuple(int(x) for x in q.masked_fill(~legal, -1e9).argmax(dim=-1))


def pick_alternative(
    focal: int,
    a_off: int,
    q_row: torch.Tensor,
    legal: torch.Tensor,
    near_counts: Optional[np.ndarray],
    mode: str,
) -> Tuple[Optional[int], str]:
    """The alternative action for the focal agent.

    supported : highest offline Q among the legal actions the offline data
                actually shows for this agent near this state;
    hard      : highest offline Q among all legal alternatives.
    """
    legal_row = legal[focal].detach().cpu().numpy()
    alts = [a for a in range(len(legal_row)) if bool(legal_row[a]) and a != a_off]
    if not alts:
        return None, "no_alternative"
    kind = mode
    if mode == "supported" and near_counts is not None:
        restricted = [a for a in alts if int(near_counts[a]) > 0]
        if restricted:
            alts = restricted
        else:
            kind = "supported_fallback"
    best = max(alts, key=lambda a: (float(q_row[a]), -a))
    return int(best), kind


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
    ap.add_argument("--focal", type=int, default=0)
    ap.add_argument("--alt-mode", choices=["supported", "hard"], default="supported")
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
    n_actions = meta["n_actions"]
    focal = int(args.focal)
    if focal >= n_agents:
        raise SystemExit(f"--focal must be < {n_agents}")

    from training.factory import load_vault_dataset

    dataset = load_vault_dataset(cfg)
    support = SupportIndex(dataset, k_near=64)

    teacher_policy = make_policy(nets, ["offline"] * n_agents, meta)
    offline_all = ["offline"] * n_agents
    focal_offline = list(offline_all)

    n_wanted = 2 if args.smoke else int(args.n_states)
    workers = 2 if args.smoke else max(1, int(args.workers))
    reps = 2 if args.smoke else int(args.reps)

    records: List[dict] = []
    discarded = 0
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
                a_cur_online = greedy_joint(q_on, legal)
                near = support.nearest(step["state"])
                near_counts = np.bincount(near[:, focal].astype(np.int64), minlength=n_actions)
                a_alt, alt_kind = pick_alternative(
                    focal, a_off[focal], q_off[focal], legal, near_counts, args.alt_mode
                )
                if a_alt is None:
                    continue
                joint_off = list(a_off)
                joint_on = list(a_cur_online)
                forced = {
                    ("offline_team", "a_off"): joint_off,
                    ("offline_team", "a_alt"): [
                        a_alt if i == focal else a_off[i] for i in range(n_agents)
                    ],
                    ("online_team", "a_off"): joint_on,
                    ("online_team", "a_alt"): [
                        a_alt if i == focal else a_cur_online[i] for i in range(n_agents)
                    ],
                }
                policies = {
                    "offline_team": make_policy(nets, focal_offline, meta),
                    "online_team": make_policy(
                        nets,
                        [focal_offline[i] if i == focal else "online" for i in range(n_agents)],
                        meta,
                    ),
                }
                jobs = []
                keys = []
                for team, action_key in CELLS:
                    for rep in range(reps):
                        keys.append((team, action_key, rep))
                        jobs.append(
                            lambda env, team=team, action_key=action_key, rep=rep: branch_return(
                                env,
                                policies[team],
                                [s["action"] for s in steps[: t_probe + 1]],
                                t_probe,
                                forced[(team, action_key)],
                                step["state"],
                                gamma=args.gamma,
                                eps=args.eps,
                                noise_seed=args.noise_seed,
                                episode_index=rep,
                            )
                        )
                results = runner.run_jobs(jobs)
                for (team, action_key, rep), (value, status) in zip(keys, results):
                    if status != "ok" or value is None:
                        discarded += 1
                        continue
                    record = {
                        "state_id": n_states,
                        "seed": seed,
                        "probe_t": t_probe,
                        "team": team,
                        "action_key": action_key,
                        "rep": rep,
                        "return": float(value),
                        "a_off": int(a_off[focal]),
                        "a_alt": int(a_alt),
                        "alt_kind": alt_kind,
                        "a_cur_online": int(a_cur_online[focal]),
                    }
                    records.append(record)
                    sink.write(json.dumps(record) + "\n")
                    sink.flush()
                n_states += 1
                print(
                    f"[exp1] state {n_states}/{n_wanted} seed={seed} "
                    f"rows={len(records)} discarded={discarded} "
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
        "n_records": len(records),
        "n_discarded": discarded,
        "focal_agent": focal,
        "alt_mode": args.alt_mode,
        "reps": reps,
        "workers": workers,
        "eps": args.eps,
        "gamma": args.gamma,
        "elapsed_s": round(time.time() - started, 1),
    }
    with open(os.path.splitext(args.out)[0] + "_setup.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(f"[exp1] wrote {len(records)} rows to {args.out} (discarded {discarded})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
