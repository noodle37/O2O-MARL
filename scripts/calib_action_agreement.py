#!/usr/bin/env python
"""How often do the frozen offline policy and the online policy disagree?

This is the power limit of the whole experiment.  When the two policies pick
the same action, an intervention on that agent changes nothing, so the record
contributes nothing to the advantage estimate.  The effective number of
records is therefore ``n * (1 - agreement)``, and the confidence intervals
of the module 1 readings have to be read with that in mind.

Usage:
    python scripts/calib_action_agreement.py --config configs/calib_5m_vs_6m.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.paths import ensure_project_root  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--out", default="")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    ensure_project_root()
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    cfg = OmegaConf.to_container(cfg, resolve=True)

    from calib.collect import collect_team_episodes
    from calib.policy import DualTrackPolicy
    from training.factory import build_learner, load_vault_dataset, make_env
    from utils.checkpoint import load_qmix_checkpoint

    dataset = load_vault_dataset(cfg)
    learner = build_learner(cfg, dataset)
    load_qmix_checkpoint(
        str(cfg["online_checkpoint"]), learner, load_optimizer=False, map_location=learner.device
    )
    learner.load_offline_for_ovm(str(cfg["offline_checkpoint"]))
    learner.q_network.eval()
    learner.offline_q_network.eval()

    policy = DualTrackPolicy(
        learner, learner.offline_q_network, rng=np.random.default_rng(7)
    )
    env = make_env(cfg, seed=12321)
    same = 0
    total = 0
    per_agent = np.zeros(learner.n_agents, dtype=np.int64)
    per_agent_total = 0
    try:
        for _ in range(int(args.episodes)):
            obs, info = env.reset()
            state = policy.new_episode_state()
            done = False
            while not done:
                agents = sorted(obs.keys())
                from training.rollout_helpers import legals_from_info

                online_actions, offline_actions = policy.candidate_actions(
                    state, obs, legals_from_info(info, agents)
                )
                for index, agent in enumerate(agents):
                    total += 1
                    per_agent_total += 1
                    if int(online_actions[agent]) == int(offline_actions[agent]):
                        same += 1
                        per_agent[index] += 1
                policy.commit(state, online_actions)
                obs, rewards, terminal, trunc, info = env.step(online_actions)
                done = all(bool(v) for v in terminal.values()) or all(
                    bool(v) for v in trunc.values()
                )
    finally:
        try:
            env.close()
        except Exception:
            pass

    out = {
        "steps": int(total),
        "agreement": float(same / total) if total else float("nan"),
        "disagreement": float(1.0 - same / total) if total else float("nan"),
        "per_agent_agreement": [
            float(per_agent[i] / per_agent_total) if per_agent_total else float("nan")
            for i in range(learner.n_agents)
        ],
    }
    print(json.dumps(out, indent=2))
    if args.out:
        parent = os.path.dirname(os.path.abspath(args.out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(out, handle, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
