#!/usr/bin/env python
"""Evaluate a checkpoint under a reuse weight, on a fixed set of scenarios.

The continuation arm of the calibrated team reuse experiment produces a
checkpoint that was trained while the team played the mixture
``m^lambda``.  To ask whether that training helped, the checkpoint has to be
evaluated under the *same* mixture and on the *same* scenarios as the policy
it started from.

Usage:
    python scripts/eval_calib_ckpt.py --config configs/calib_5m_vs_6m.yaml \\
        --checkpoint checkpoints/calib_5m_vs_6m/seed1/calib_continuation_lambda0.5_seed1.pt \\
        --lambda 0.5 --episodes 64
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.paths import ensure_project_root  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--lambda", dest="reuse_lambda", type=float, required=True
    )
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--env-seed", type=int, default=0)
    parser.add_argument(
        "--rng-seed",
        type=int,
        default=506,
        help="seed of the mixture coin flips; 506 matches the runner's "
        "evaluation so the comparison is paired",
    )
    parser.add_argument("--out", default="")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    ensure_project_root()
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    cfg = OmegaConf.to_container(cfg, resolve=True)

    from calib.collect import evaluate_policy
    from calib.policy import DualTrackPolicy
    from training.factory import build_learner, load_vault_dataset, make_env
    from utils.checkpoint import load_qmix_checkpoint

    dataset = load_vault_dataset(cfg)
    learner = build_learner(cfg, dataset)
    load_qmix_checkpoint(
        args.checkpoint,
        learner,
        load_optimizer=False,
        map_location=learner.device,
    )
    learner.load_offline_for_ovm(str(cfg["offline_checkpoint"]))
    learner.q_network.eval()
    learner.offline_q_network.eval()

    policy = DualTrackPolicy(
        learner, learner.offline_q_network, rng=np.random.default_rng(int(args.rng_seed))
    )
    seed = int(args.env_seed or cfg.get("eval_env_seed", 0) or 0)
    env = make_env(cfg, seed=seed)
    try:
        row = evaluate_policy(
            env,
            policy,
            n_episodes=int(args.episodes),
            lam=float(args.reuse_lambda),
            rng=np.random.default_rng(int(args.rng_seed)),
        )
    finally:
        try:
            env.close()
        except Exception:
            pass
    row["lambda"] = float(args.reuse_lambda)
    row["checkpoint"] = args.checkpoint
    row["env_seed"] = seed
    print(json.dumps(row, indent=2))
    if args.out:
        parent = os.path.dirname(os.path.abspath(args.out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(row, handle, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
