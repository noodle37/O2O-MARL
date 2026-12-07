# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Load locally generated episodes (npz) into the shared EpisodeDataset layout.

The OG-MARL vault files are the usual source of offline data, but they only exist
for the environments that upstream released.  Controlled experiments (for
example the ``grid_sync`` task used to isolate the effect of the agent count M)
need offline data that is generated locally with a known behaviour policy, so
this module reads the same padded ``[B, T, N, ...]`` tensors from an npz file.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from data.vault_dataset import EpisodeDataset, EpisodeDatasetStats


def load_episode_dataset_from_npz(
    path: str,
    device: str = "cuda",
    action_mode: str = "discrete",
) -> EpisodeDataset:
    """Load a local episode file produced by ``scripts/gen_*_offline.py``."""
    payload = np.load(path)
    obs = payload["obs"].astype(np.float32)
    actions = payload["actions"].astype(np.int64)
    state = payload["state"].astype(np.float32)
    avail = payload["avail_actions"].astype(np.float32)
    reward = payload["reward"].astype(np.float32)
    terminated = payload["terminated"].astype(np.float32)
    filled = payload["filled"].astype(np.float32)
    # Files written before td_filled existed keep every recorded step in the TD
    # mask, which is the behaviour they were generated with.
    td_filled = (
        payload["td_filled"].astype(np.float32) if "td_filled" in payload else filled
    )

    n_ep, max_seq, n_agents, obs_dim = obs.shape
    state_dim = state.shape[-1]
    n_actions = avail.shape[-1]
    continuous = str(action_mode).lower() == "continuous"

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    lengths = filled[:, :-1].sum(axis=1)
    dataset = EpisodeDataset(
        obs=torch.from_numpy(obs).to(dev),
        actions=torch.from_numpy(actions).to(dev),
        state=torch.from_numpy(state).to(dev),
        avail_actions=torch.from_numpy(avail).bool().to(dev),
        reward=torch.from_numpy(reward).to(dev),
        terminated=torch.from_numpy(terminated).to(dev),
        filled=torch.from_numpy(filled).to(dev),
        td_filled=torch.from_numpy(td_filled).to(dev),
        stats=EpisodeDatasetStats(
            n_episodes=n_ep,
            max_seq_length=max_seq,
            total_filled_steps=int(lengths.sum()),
            median_episode_length=float(np.median(lengths)) if n_ep else 0.0,
            n_agents=n_agents,
            obs_dim=obs_dim,
            state_dim=state_dim,
            n_actions=n_actions,
            act_dim=1,
            action_continuous=continuous,
        ),
    )
    return dataset


def save_episode_dataset_npz(
    path: str,
    *,
    obs: np.ndarray,
    actions: np.ndarray,
    state: np.ndarray,
    avail_actions: np.ndarray,
    reward: np.ndarray,
    terminated: np.ndarray,
    filled: np.ndarray,
) -> None:
    """Write the padded episode tensors to an npz file."""
    np.savez_compressed(
        path,
        obs=obs,
        actions=actions,
        state=state,
        avail_actions=avail_actions,
        reward=reward,
        terminated=terminated,
        filled=filled,
    )


__all__ = ["load_episode_dataset_from_npz", "save_episode_dataset_npz"]
