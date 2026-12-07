#!/usr/bin/env python3
"""Measure how often the last-step TD target is affected, and by how much.

For one (config, checkpoint) pair this script

* collects online episodes with the checkpoint's own policy,
* counts the episodes that reach episode_limit, how many of those end with
  terminated = 0, and how many of those still have padding columns after the
  column that holds the true successor,
* on those episodes compares the TD target before and after the change with the
  same checkpoint,
* does the same on the offline vault rows whose length equals episode_limit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.vault_dataset import SMAC_EPISODE_LIMIT
from ovmse.targets import build_td_lambda_targets, td_step_mask_from_batch
from training.factory import build_learner, load_vault_dataset, make_env
from training.rollout import collect_parallel, stack_episodes
from utils.checkpoint import load_qmix_checkpoint
from utils.paths import ensure_project_root, resolve_path


class _NullLogger:
    def write(self, row: Dict[str, float], force: bool = False) -> None:
        del row, force


def legacy_targets(rewards, terminated, mask, target_qs, gamma, td_lambda):
    """The target construction this repository used before the change."""
    ret = target_qs.new_zeros(*target_qs.shape)
    ret[:, -1] = target_qs[:, -1] * (1.0 - terminated.sum(dim=1).clamp(max=1.0))
    for t in range(ret.shape[1] - 2, -1, -1):
        ret[:, t] = td_lambda * gamma * ret[:, t + 1] + mask[:, t] * (
            rewards[:, t]
            + (1.0 - td_lambda) * gamma * target_qs[:, t + 1] * (1.0 - terminated[:, t])
        )
    return ret[:, :-1]


def learner_masks(batch: Dict[str, torch.Tensor]):
    """The term / mask pair the learners build before calling the target."""
    term = batch['terminated'][:, :-1].float()
    if term.dim() == 3 and term.shape[2] > 1:
        term = term.max(dim=2, keepdim=True)[0]
    mask = batch['filled'][:, :-1].float()
    mask[:, 1:] = mask[:, 1:] * (1.0 - term[:, :-1])
    return term, mask


def target_totals(learner, batch: Dict[str, torch.Tensor]):
    """Target Q_tot and the reward the target uses, for whichever arm."""
    with torch.no_grad():
        target_mac = learner._forward_qs(batch, target=True)
        mac = learner._forward_qs(batch, target=False)
        avail = batch['avail_actions']
        mac_sel = torch.where(avail, target_mac, torch.tensor(-1e9, device=learner.device))
        max_actions = torch.argmax(mac_sel, dim=3, keepdim=True)
        target_max_q = torch.gather(target_mac, 3, max_actions)
        chosen_q = torch.gather(mac, 3, batch['actions'].long())
        states = batch['state']
        rewards = batch['reward']
        if hasattr(learner, '_mix_tot'):
            embeddings = learner._embeddings(batch)
            target_max_tot = learner._mix_tot(target_max_q, states, embeddings, target=True)
        else:
            _, target_max_tot, rewards = learner._mixing(chosen_q, target_max_q, states, rewards)
    return target_max_tot, rewards


def old_and_new(learner, batch: Dict[str, torch.Tensor]):
    """TD target before and after the change, from the same forward pass."""
    term, mask = learner_masks(batch)
    target_max_tot, rewards = target_totals(learner, batch)
    old = legacy_targets(
        rewards[:, :-1], term, mask, target_max_tot, learner.gamma, learner.td_lambda
    )
    new = build_td_lambda_targets(
        rewards[:, :-1],
        term,
        mask,
        target_max_tot,
        learner.gamma,
        learner.td_lambda,
        td_mask=td_step_mask_from_batch(batch, mask, term),
    )
    return old, new, term, mask, target_max_tot


def _mean(values: List[float]) -> Optional[float]:
    return float(np.mean(values)) if values else None


def row_stats(old, new, mask, lengths: List[int]) -> Dict[str, Any]:
    """Per-row comparison at the last step and over the whole row."""
    last_old, last_new, row_abs, row_max = [], [], [], []
    for row, length in enumerate(lengths):
        t = length - 1
        if t < 0 or t >= old.shape[1]:
            continue
        last_old.append(float(old[row, t, 0]))
        last_new.append(float(new[row, t, 0]))
        diff = (new[row, :, 0] - old[row, :, 0]).abs()
        valid = mask[row, :, 0] > 0.5
        if bool(valid.any()):
            row_abs.append(float(diff[valid].mean()))
            row_max.append(float(diff[valid].max()))
    return {
        'rows': len(last_old),
        'last_step_old_mean': _mean(last_old),
        'last_step_new_mean': _mean(last_new),
        'last_step_abs_diff_mean': _mean(
            [abs(a - b) for a, b in zip(last_old, last_new)]
        ),
        'row_abs_diff_mean': _mean(row_abs),
        'row_abs_diff_max': _mean(row_max),
    }


def build_arm(cfg: Dict[str, Any], dataset, arm: str, variant: str):
    if arm == 'ovmse':
        return build_learner(cfg, dataset), None
    from sage.runner import _discovery, _learner, _prepare_discovery
    from sage.variants import _variant_learner
    discovery = None
    replay = None
    if arm == 'variant':
        if variant == 'decouple':
            # The measurement only reads the networks, so the skill discovery is
            # constructed and frozen instead of loaded or refitted.
            discovery = _discovery(cfg, dataset)
            discovery.freeze()
        return _variant_learner(cfg, dataset, variant, discovery), replay
    if arm == 'sage':
        discovery, replay = _prepare_discovery(cfg, dataset, _NullLogger())
        return _learner(cfg, dataset, discovery), replay
    raise ValueError(f'unknown arm {arm!r}')


def collect_episodes(cfg, learner, n_episodes: int, eps: float, seed: int):
    n_parallel = int(cfg.get('batch_size_run', 8))
    envs = [make_env(cfg, seed=seed + i) for i in range(n_parallel)]
    episodes: List[Dict[str, Any]] = []
    try:
        while len(episodes) < n_episodes:
            episodes.extend(collect_parallel(envs, learner, eps))
    finally:
        for env in envs:
            try:
                env.close()
            except Exception:
                pass
    return episodes[:n_episodes]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--arm', choices=('ovmse', 'variant', 'sage'), required=True)
    parser.add_argument('--variant', default='globalkl')
    parser.add_argument('--episodes', type=int, default=64)
    parser.add_argument('--offline-rows', type=int, default=64)
    parser.add_argument('--eps', type=float, default=0.0)
    parser.add_argument('--env-seed', type=int, default=90210)
    parser.add_argument('--device', default='')
    parser.add_argument('--tag', required=True)
    parser.add_argument('--out', default='logs/last_step_td')
    parser.add_argument('--overrides', nargs='*', default=[])
    args = parser.parse_args()

    ensure_project_root()
    cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    if args.overrides:
        cfg = OmegaConf.to_container(
            OmegaConf.merge(OmegaConf.create(cfg), OmegaConf.from_dotlist(list(args.overrides))),
            resolve=True,
        )
    if args.device:
        cfg['system']['device'] = args.device
    dataset = load_vault_dataset(cfg)
    scenario = str(cfg['task']['scenario'])
    limit = int(SMAC_EPISODE_LIMIT[scenario])
    max_seq = int(dataset.stats.max_seq_length)

    learner, replay = build_arm(cfg, dataset, args.arm, args.variant)
    load_qmix_checkpoint(str(resolve_path(args.ckpt)), learner, map_location=learner.device)

    episodes = collect_episodes(cfg, learner, args.episodes, args.eps, args.env_seed)
    lengths = [len(ep['steps']) for ep in episodes]
    at_limit = [i for i, length in enumerate(lengths) if length >= limit]
    timeout_rows = [
        i for i in at_limit if float(episodes[i]['steps'][-1]['terminated']) < 0.5
    ]
    padded_rows = [i for i in timeout_rows if max_seq - (lengths[i] + 1) > 0]

    result: Dict[str, Any] = {
        'tag': args.tag,
        'config': args.config,
        'ckpt': args.ckpt,
        'arm': args.arm,
        'variant': args.variant if args.arm == 'variant' else '',
        'scenario': scenario,
        'episode_limit': limit,
        'max_seq': max_seq,
        'online': {
            'episodes': len(episodes),
            'steps': int(sum(lengths)),
            'at_limit': len(at_limit),
            'at_limit_terminated_zero': len(timeout_rows),
            'at_limit_terminated_zero_with_padding': len(padded_rows),
            'timeout_steps': int(sum(lengths[i] for i in timeout_rows)),
        },
    }

    if at_limit:
        # What the last-step target of these rows would be if the environment
        # reported the time limit: the same rows, with terminated = 0 at the
        # last step, so the target bootstraps from the stored successor.
        at_limit_batch = stack_episodes(
            [episodes[i] for i in at_limit], max_seq, learner.device
        )
        at_limit_lengths = [lengths[i] for i in at_limit]
        at_term, at_mask = learner_masks(at_limit_batch)
        at_target, at_rewards = target_totals(learner, at_limit_batch)
        at_term_flag = at_term.clone()
        for row, length in enumerate(at_limit_lengths):
            at_term_flag[row, length - 1, 0] = 0.0
        flagged = build_td_lambda_targets(
            at_rewards[:, :-1],
            at_term_flag,
            at_mask,
            at_target,
            learner.gamma,
            learner.td_lambda,
        )
        result['online']['if_timeout_flagged'] = {
            'rows': len(at_limit),
            'last_step_target_mean': _mean(
                [
                    float(flagged[row, length - 1, 0])
                    for row, length in enumerate(at_limit_lengths)
                ]
            ),
            'last_step_reward_mean': _mean(
                [
                    float(at_rewards[row, length - 1, 0])
                    for row, length in enumerate(at_limit_lengths)
                ]
            ),
            'successor_value_mean': _mean(
                [
                    float(at_target[row, length, 0])
                    for row, length in enumerate(at_limit_lengths)
                ]
            ),
        }

    if timeout_rows:
        batch = stack_episodes(
            [episodes[i] for i in timeout_rows], max_seq, learner.device
        )
        old, new, term, mask, target_max_tot = old_and_new(learner, batch)
        result['online']['targets'] = row_stats(
            old, new, mask, [lengths[i] for i in timeout_rows]
        )
        result['online']['targets']['successor_value_mean'] = _mean(
            [float(target_max_tot[row, length, 0]) for row, length in enumerate(
                [lengths[i] for i in timeout_rows]
            )]
        )

    dropped = (dataset.filled != dataset.td_filled).any(dim=(1, 2)).cpu().numpy()
    rows = np.flatnonzero(dropped)
    result['offline'] = {
        'episodes': int(dataset.n_episodes),
        'timeout_episodes': int(dataset.stats.n_timeout_episodes),
        'td_dropped_steps': int(dataset.stats.n_td_dropped_steps),
    }
    if rows.size:
        rng = np.random.default_rng(int(cfg['seed']) + 17)
        take = rng.choice(rows, size=min(args.offline_rows, rows.size), replace=False)
        batch = dataset.sample_indices(take, device=learner.device)
        if replay is not None and hasattr(learner, '_mix_tot'):
            idx = torch.as_tensor(take, device=dataset.device, dtype=torch.long)
            batch['execution_embeddings'] = replay.execution_embeddings.index_select(
                0, idx
            ).to(learner.device)
        old, new, term, mask, target_max_tot = old_and_new(learner, batch)
        offline_lengths = [limit] * len(take)
        stats = row_stats(old, new, mask, offline_lengths)
        prev_old = [float(old[row, limit - 2, 0]) for row in range(len(take))]
        prev_new = [float(new[row, limit - 2, 0]) for row in range(len(take))]
        stats['previous_step_old_mean'] = _mean(prev_old)
        stats['previous_step_new_mean'] = _mean(prev_new)
        stats['last_step_reward_mean'] = _mean(
            [float(batch['reward'][row, limit - 1, 0]) for row in range(len(take))]
        )
        stats['last_observation_value_mean'] = _mean(
            [float(target_max_tot[row, limit - 1, 0]) for row in range(len(take))]
        )
        result['offline']['targets'] = stats

    os.makedirs(str(resolve_path(args.out)), exist_ok=True)
    path = os.path.join(str(resolve_path(args.out)), f'{args.tag}.json')
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f'wrote {path}')


if __name__ == '__main__':
    main()
