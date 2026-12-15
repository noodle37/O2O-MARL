#!/usr/bin/env python
"""Footprint of the timed-out-episode TD change on online data.

Collects episodes with one checkpoint at one exploration rate, then builds the
TD(lambda) targets for the same episodes twice:

  * new pipeline: successor frame in the bootstrap slot, per-row last valid
    column, td_filled mask;
  * old pipeline: bootstrap slot filled with the last recorded frame, padded
    batch's last column, filled mask only (the code before 2026-12-07).

Reports how many episodes end at the time limit, and how much the two target
sets differ, plus the OVM activation rate (share of steps where the frozen
offline Q_tot exceeds the TD target) under each.

Usage:
    python scripts/measure_timeout_footprint.py \
        --config configs/online_20261207_ovmse_se_5m_vs_6m.yaml \
        --checkpoint checkpoints/cfcql_offline_rerun_20261207/5m_vs_6m/seed1/offline/ovmse_paper_seed1.pt \
        --eps 1.0 --episodes 32
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.paths import ensure_project_root  # noqa: E402


def old_td_lambda_targets(rewards, terminated, mask, target_qs, gamma, td_lambda):
    """build_td_lambda_targets as it was before the 2026-12-07 change."""
    ret = target_qs.new_zeros(*target_qs.shape)
    ret[:, -1] = target_qs[:, -1] * (1.0 - terminated.sum(dim=1).clamp(max=1.0))
    for t in range(ret.shape[1] - 2, -1, -1):
        ret[:, t] = td_lambda * gamma * ret[:, t + 1] + mask[:, t] * (
            rewards[:, t]
            + (1.0 - td_lambda) * gamma * target_qs[:, t + 1] * (1.0 - terminated[:, t])
        )
    return ret[:, :-1]


def target_totals(learner, batch):
    with torch.no_grad():
        tmac = learner._forward_qs(batch, target=True)
        mac = learner._forward_qs(batch, target=False)
        avail = batch["avail_actions"]
        mac_sel = torch.where(avail, mac, torch.tensor(-9999999.0, device=learner.device))
        max_actions = torch.argmax(mac_sel, dim=3, keepdim=True)
        tmax_q = torch.gather(tmac, 3, max_actions)
        chosen_q = torch.gather(mac, 3, batch["actions"].long())
        _, target_max_tot, _ = learner._mixing(
            chosen_q, tmax_q, batch["state"], batch["reward"]
        )
    return target_max_tot


def old_style_batch(batch, lengths):
    """Bootstrap slot holds a copy of the last recorded frame (pre-change)."""
    old = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
    for i, length in enumerate(lengths):
        old["obs"][i, length] = old["obs"][i, length - 1]
        old["state"][i, length] = old["state"][i, length - 1]
        if "avail_actions" in old:
            old["avail_actions"][i, length] = old["avail_actions"][i, length - 1]
    old.pop("td_filled", None)
    return old


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--eps", type=float, default=1.0)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--sequential-explore", type=int, default=-1)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    ensure_project_root()
    from omegaconf import OmegaConf

    from training.factory import build_learner, load_vault_dataset, make_env
    from training.rollout import collect_parallel, stack_episodes
    from ovmse.targets import build_td_lambda_targets, td_step_mask_from_batch
    from utils.checkpoint import load_qmix_checkpoint

    cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    dataset = load_vault_dataset(cfg)
    max_seq = int(dataset.stats.max_seq_length)
    learner = build_learner(cfg, dataset)
    load_qmix_checkpoint(args.checkpoint, learner, load_optimizer=False)
    learner.target_q_network.load_state_dict(learner.q_network.state_dict())
    learner.target_mixer.load_state_dict(learner.mixer.state_dict())
    learner.load_offline_for_ovm(args.checkpoint)
    learner.q_network.eval()
    learner.target_q_network.eval()
    seq = (
        bool(cfg["system"].get("sequential_explore", False))
        if args.sequential_explore < 0
        else bool(args.sequential_explore)
    )
    learner.sequential_explore = seq

    n_parallel = int(cfg.get("batch_size_run", 8))
    envs = [make_env(cfg, seed=int(cfg["seed"]) + i) for i in range(n_parallel)]

    episodes: List[Dict[str, Any]] = []
    while len(episodes) < args.episodes:
        episodes.extend(collect_parallel(envs, learner, args.eps))
    episodes = episodes[: args.episodes]

    lengths = [len(ep["steps"]) for ep in episodes]
    timeouts = [float(ep["steps"][-1]["terminated"]) < 0.5 for ep in episodes]
    batch = stack_episodes(episodes, max_seq, learner.device)
    old_batch = old_style_batch(batch, lengths)

    term = batch["terminated"][:, :-1].float()
    if term.dim() == 3 and term.shape[2] > 1:
        term = term.max(dim=2, keepdim=True)[0]
    mask = batch["filled"][:, :-1].float()
    mask[:, 1:] = mask[:, 1:] * (1.0 - term[:, :-1])
    td_step_mask = td_step_mask_from_batch(batch, mask, term)
    terminated_arg = batch["terminated"][:, :-1].max(dim=2, keepdim=True)[0]

    with torch.no_grad():
        tq_new = target_totals(learner, batch)
        tq_old = target_totals(learner, old_batch)
        new_targets = build_td_lambda_targets(
            batch["reward"][:, :-1],
            terminated_arg,
            mask,
            tq_new,
            learner.gamma,
            learner.td_lambda,
            td_mask=td_step_mask,
        )
        old_targets = old_td_lambda_targets(
            batch["reward"][:, :-1],
            terminated_arg,
            mask,
            tq_old,
            learner.gamma,
            learner.td_lambda,
        )
        off_tot = learner._offline_chosen_tot(batch, batch["actions"], batch["state"])

    valid = mask > 0.5
    diff = (new_targets - old_targets).abs()
    last_col = torch.zeros_like(mask, dtype=torch.bool)
    for i, length in enumerate(lengths):
        if length - 1 < last_col.shape[1]:
            last_col[i, length - 1, 0] = True
    act_new = (off_tot > new_targets)[valid].float().mean().item()
    act_old = (off_tot > old_targets)[valid].float().mean().item()

    out = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "eps": args.eps,
        "sequential_explore": seq,
        "episodes": len(episodes),
        "episode_limit": max_seq - 1,
        "mean_length": float(np.mean(lengths)),
        "max_length": int(np.max(lengths)),
        "timeout_episodes": int(np.sum(timeouts)),
        "steps": int(valid.sum().item()),
        "target_abs_diff_mean": float(diff[valid].mean().item()),
        "target_abs_diff_max": float(diff[valid].max().item()),
        "target_share_changed": float((diff[valid] > 1e-4).float().mean().item()),
        "last_step_abs_diff_mean": float(diff[last_col].mean().item()),
        "last_step_abs_diff_max": float(diff[last_col].max().item()),
        "last_step_share_changed": float((diff[last_col] > 1e-4).float().mean().item()),
        "timeout_last_step_abs_diff_mean": float(
            diff[last_col & torch.tensor(timeouts, device=diff.device).view(-1, 1, 1)].mean().item()
        )
        if any(timeouts)
        else 0.0,
        "new_target_mean": float(new_targets[valid].mean().item()),
        "old_target_mean": float(old_targets[valid].mean().item()),
        "offline_q_tot_mean": float(off_tot[valid].mean().item()),
        "ovm_activation_new": act_new,
        "ovm_activation_old": act_old,
    }
    print(json.dumps(out, indent=2), flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(out, handle, indent=2)


if __name__ == "__main__":
    main()
