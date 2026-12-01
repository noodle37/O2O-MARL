"""Skill-labelled offline replay and permanently frozen probe indices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch

from data.vault_dataset import EpisodeDataset
from sage.discovery import SkillDiscovery


def take_episodes(
    dataset: EpisodeDataset, indices: torch.Tensor, device: Optional[torch.device] = None
) -> Dict[str, torch.Tensor]:
    indices = indices.to(dataset.device, dtype=torch.long)
    batch = {
        "obs": dataset.obs.index_select(0, indices),
        "actions": dataset.actions.index_select(0, indices),
        "state": dataset.state.index_select(0, indices),
        "avail_actions": dataset.avail_actions.index_select(0, indices),
        "reward": dataset.reward.index_select(0, indices),
        "terminated": dataset.terminated.index_select(0, indices),
        "filled": dataset.filled.index_select(0, indices),
    }
    if device is not None and batch["obs"].device != device:
        batch = {key: value.to(device) for key, value in batch.items()}
    return batch


@dataclass
class SkillData:
    episode_skills: torch.Tensor
    probe_indices: List[torch.Tensor]

    def state_dict(self) -> Dict[str, object]:
        return {
            "episode_skills": self.episode_skills.cpu(),
            "probe_indices": [index.cpu() for index in self.probe_indices],
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "SkillData":
        return cls(
            episode_skills=payload["episode_skills"].long(),
            probe_indices=[index.long() for index in payload["probe_indices"]],
        )


@torch.no_grad()
def build_skill_data(
    dataset: EpisodeDataset,
    discovery: SkillDiscovery,
    *,
    n_skills: int,
    probe_size: int,
    seed: int,
    batch_size: int = 64,
) -> SkillData:
    labels = []
    for start in range(0, dataset.n_episodes, batch_size):
        indices = torch.arange(
            start, min(start + batch_size, dataset.n_episodes), device=dataset.device
        )
        labels.append(discovery.label(take_episodes(dataset, indices)).cpu())
    partial = torch.cat(labels, dim=0).long()
    episode_skills = partial.new_zeros(dataset.n_episodes, dataset.stats.max_seq_length)
    episode_skills[:, :-1] = partial
    episode_skills[:, -1] = partial[:, -1]
    filled = dataset.filled.cpu()
    for row in range(dataset.n_episodes):
        length = int(filled[row, :-1, 0].sum().item())
        if length > 0 and length < episode_skills.shape[1]:
            episode_skills[row, length:] = episode_skills[row, length - 1]
    rng = np.random.default_rng(seed)
    probe_indices = []
    valid_np = (filled[:, :-1, 0] > 0.5).numpy()
    labels_np = episode_skills[:, :-1].numpy()
    for skill in range(n_skills):
        rows, times = np.nonzero(valid_np & (labels_np == skill))
        count = len(rows)
        if count:
            selected = rng.choice(count, size=probe_size, replace=count < probe_size)
            rows = rows[selected]
            times = times[selected]
        probe_indices.append(torch.from_numpy(np.stack([rows, times], axis=1)).long())
    return SkillData(episode_skills=episode_skills, probe_indices=probe_indices)


class SkillReplay:
    def __init__(self, dataset: EpisodeDataset, skill_data: SkillData, n_skills: int):
        self.dataset = dataset
        self.skill_data = skill_data
        self.n_skills = int(n_skills)
        self.episode_skills = skill_data.episode_skills.to(dataset.device)
        valid = dataset.filled[:, :-1, 0].detach().cpu().numpy() > 0.5
        labels = self.episode_skills[:, :-1].detach().cpu().numpy()
        self.transition_pools = []
        for skill in range(self.n_skills):
            rows, times = np.nonzero(valid & (labels == skill))
            self.transition_pools.append(np.stack([rows, times], axis=1).astype(np.int64))

    def probabilities(self, validity: torch.Tensor, rho_min: float) -> np.ndarray:
        weights = np.maximum(validity.detach().cpu().numpy(), float(rho_min))
        available = np.asarray([len(pool) > 0 for pool in self.transition_pools])
        weights = weights * available
        if weights.sum() <= 0:
            weights = available.astype(np.float64)
        return weights / weights.sum()

    def sample(
        self,
        batch_size: int,
        probabilities: np.ndarray,
        rng: np.random.Generator,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        chosen_skills = rng.choice(self.n_skills, size=batch_size, p=probabilities)
        episode_indices = np.empty(batch_size, dtype=np.int64)
        for skill in range(self.n_skills):
            rows = np.nonzero(chosen_skills == skill)[0]
            if not len(rows):
                continue
            pool = self.transition_pools[skill]
            selected = rng.integers(0, len(pool), size=len(rows))
            episode_indices[rows] = pool[selected, 0]
        indices = torch.as_tensor(episode_indices, device=self.dataset.device, dtype=torch.long)
        batch = take_episodes(self.dataset, indices, device=device)
        batch["skills"] = self.episode_skills.index_select(0, indices).to(device)
        return batch

    @torch.no_grad()
    def probe_batch(self, skill: int, device: torch.device) -> Optional[Dict[str, torch.Tensor]]:
        probes = self.skill_data.probe_indices[skill]
        if probes.numel() == 0:
            return None
        episode_indices = probes[:, 0].to(self.dataset.device)
        batch = take_episodes(self.dataset, episode_indices, device=device)
        batch["probe_times"] = probes[:, 1].to(device)
        return batch

    def skill_counts(self) -> List[int]:
        return [int(len(pool)) for pool in self.transition_pools]
