#!/usr/bin/env python3
"""Compute the replay-selection artefacts for Experiment 3.

Three artefacts are written, all from the same offline fragments:

  per_action.npz       the teacher's decision margin at the executed action,
                       averaged over the whole fragment;
  history_window.npz   the same margin averaged over the equal-length window
                       at the end of the fragment (the window the pattern arm
                       also sees);
  pattern.npz          the learned coordination patterns (clustering of the
                       window features) and the pattern id of every fragment.

The teacher's margin is q(executed action) minus the best legal alternative:
a large margin means the teacher's preference at that action was decisive.

Usage:
  python scripts/compute_replay_weights.py \
      --config configs/5m_vs_6m.yaml \
      --offline-ckpt checkpoints/dare_o2o_20261115/5m_vs_6m/offline/ovmse_paper_seed1_best.pt \
      --out-dir logs/exp3_replay_arms/weights --window 10 --patterns 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.replay_selection import (
    PatternArtifact,
    assign_patterns,
    dataset_window_features,
    fit_patterns,
    joint_vocabulary,
    shifted_linear_weights,
)
from scripts.exp_common import load_config
from training.factory import build_learner, load_vault_dataset
from utils.checkpoint import load_qmix_checkpoint
from utils.paths import ensure_project_root, resolve_path


def episode_margins(learner, dataset, batch_size: int = 64) -> np.ndarray:
    """Teacher decision margin at the executed action, per step and agent."""
    n_episodes = int(dataset.n_episodes)
    out = np.zeros((n_episodes, dataset.stats.max_seq_length, dataset.stats.n_agents),
                   dtype=np.float32)
    device = learner.device
    for start in range(0, n_episodes, batch_size):
        end = min(start + batch_size, n_episodes)
        idx = torch.arange(start, end, device=dataset.device, dtype=torch.long)
        batch = {
            "obs": dataset.obs.index_select(0, idx).to(device),
            "actions": dataset.actions.index_select(0, idx).to(device),
            "state": dataset.state.index_select(0, idx).to(device),
            "avail_actions": dataset.avail_actions.index_select(0, idx).to(device),
            "reward": dataset.reward.index_select(0, idx).to(device),
            "terminated": dataset.terminated.index_select(0, idx).to(device),
            "filled": dataset.filled.index_select(0, idx).to(device),
        }
        with torch.no_grad():
            q = learner._unroll(
                learner.offline_q_network,
                learner._augment_obs(batch["obs"], batch["actions"]),
                learner._resets_from_batch(batch),
            )  # [B, T, N, A]
        actions = batch["actions"][..., 0].long()  # [B, T, N]
        legal = batch["avail_actions"]
        chosen = torch.gather(q, 3, actions.unsqueeze(-1)).squeeze(-1)  # [B, T, N]
        masked = q.masked_fill(~legal, -1e9)
        # exclude the executed action to obtain the best legal alternative
        alt_src = masked.scatter(3, actions.unsqueeze(-1), torch.full_like(masked, -1e9))
        best_alt = alt_src.max(dim=3).values
        has_alt = (legal.sum(dim=3) > 1)
        margin = torch.where(has_alt, chosen - best_alt, torch.zeros_like(chosen))
        out[start:end] = margin.detach().cpu().numpy()
        print(f"[weights] margin batch {start}:{end}/{n_episodes}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/5m_vs_6m.yaml")
    ap.add_argument("--offline-ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--patterns", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    ensure_project_root()
    cfg = load_config(args.config, args.overrides)
    cfg["system"]["device"] = args.device
    dataset = load_vault_dataset(cfg)
    learner = build_learner(cfg, dataset)
    teacher_path = str(resolve_path(args.offline_ckpt))
    if not os.path.isfile(teacher_path):
        raise SystemExit(f"teacher checkpoint missing: {teacher_path}")
    load_qmix_checkpoint(teacher_path, learner, load_optimizer=False)
    # The frozen teacher is the network the margin is measured with.
    learner.load_offline_for_ovm(teacher_path)
    learner.offline_q_network.eval()
    learner.offline_mixer.eval()

    n_agents = int(dataset.stats.n_agents)
    n_actions = int(dataset.stats.n_actions)
    os.makedirs(args.out_dir, exist_ok=True)

    # --- per-action margin ------------------------------------------------ #
    margins = episode_margins(learner, dataset, batch_size=args.batch_size)
    filled = dataset.filled.detach().cpu().numpy()
    filled = filled[:, :, 0] if filled.ndim == 3 else filled.squeeze(-1)
    valid = filled > 0.5  # [E, T]
    lengths = valid.sum(axis=1)
    window = int(args.window)

    score_all = np.zeros(len(lengths), dtype=np.float64)
    score_win = np.zeros(len(lengths), dtype=np.float64)
    for e in range(len(lengths)):
        length = int(lengths[e])
        if length == 0:
            continue
        start = max(0, length - window)
        score_all[e] = float(margins[e, :length].mean())
        score_win[e] = float(margins[e, start:length].mean())

    w_per_action = shifted_linear_weights(score_all)
    w_history = shifted_linear_weights(score_win)
    np.savez(os.path.join(args.out_dir, "per_action.npz"), weights=w_per_action, scores=score_all)
    np.savez(
        os.path.join(args.out_dir, "history_window.npz"), weights=w_history, scores=score_win
    )

    # --- coordination patterns --------------------------------------------- #
    vocab = joint_vocabulary(
        dataset.actions.detach().cpu().numpy(), dataset.filled.detach().cpu().numpy(), top_k=16
    )
    features = dataset_window_features(
        dataset.actions.detach().cpu().numpy(),
        dataset.filled.detach().cpu().numpy(),
        window,
        vocab,
        n_agents,
        n_actions,
    )
    artifact = fit_patterns(
        features, k=args.patterns, seed=args.seed, vocab=vocab, window=window
    )
    ids = assign_patterns(features, artifact)
    artifact.save(os.path.join(args.out_dir, "pattern.npz"))
    np.savez(
        os.path.join(args.out_dir, "pattern_ids.npz"),
        pattern_ids=ids,
        counts=np.bincount(ids, minlength=artifact.k),
    )

    meta = {
        "n_episodes": int(dataset.n_episodes),
        "window": window,
        "patterns": int(artifact.k),
        "silhouette_heldout": float(artifact.silhouette),
        "vocab_size": int(vocab.shape[0]),
        "feature_dim": int(features.shape[1]),
        "pattern_counts": np.bincount(ids, minlength=artifact.k).tolist(),
        "score_per_action_mean": float(score_all.mean()),
        "score_per_action_std": float(score_all.std()),
        "score_history_mean": float(score_win.mean()),
        "score_history_std": float(score_win.std()),
    }

    # Decile-restricted versions of the per-action score, used by the leverage
    # check: they differ only in the direction, so a separation between them
    # shows that the replay selection has an effect at all.
    n = len(score_all)
    order = np.argsort(score_all)
    top_idx = order[int(0.9 * n) :]
    bottom_idx = order[: int(0.1 * n)]
    for name, keep in (("per_action_top10.npz", top_idx), ("per_action_bottom10.npz", bottom_idx)):
        w = np.full(n, 1e-9, dtype=np.float64)
        w[keep] = 1.0
        np.savez(os.path.join(args.out_dir, name), weights=w, selected=keep.astype(np.int64))

    with open(os.path.join(args.out_dir, "weights_meta.json"), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
