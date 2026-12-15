#!/usr/bin/env python3
"""Wall-clock of one evaluation of the online loop.

Every test_interval steps the loop runs an evaluation: 32 greedy episodes on
a separate environment, plus the q-metrics summary over the traces of those
episodes.  This script times the two parts.

Usage:
  python scripts/profile_evaluation.py --config configs/sage_val_global_joint_3s_vs_5z_3m.yaml
"""

from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf  # noqa: E402

from sage.variants import _variant_learner  # noqa: E402
from training.evaluation import evaluate  # noqa: E402
from training.factory import load_vault_dataset, make_env  # noqa: E402
from utils.checkpoint import load_qmix_checkpoint  # noqa: E402
from utils.paths import resolve_path  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/sage_val_global_joint_3s_vs_5z_3m.yaml",
    )
    parser.add_argument("--episodes", type=int, default=32)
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

    env = make_env(cfg, seed=0)
    start = time.perf_counter()
    logs = evaluate(env, learner, args.episodes, 0, cfg)
    elapsed = time.perf_counter() - start
    print(f"config: {args.config}")
    print(f"episodes: {args.episodes}")
    print(f"one evaluation: {elapsed:.1f} s")
    print(f"win_rate: {logs.get('evaluation/win_rate')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
