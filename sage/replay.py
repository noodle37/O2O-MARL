"""Skill-labelled offline replay with full-episode recurrent samples."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch

from data.vault_dataset import EpisodeDataset
from sage.discovery import SkillDiscovery


_VERSION = "sage_categorical_soft_v1"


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
        "td_filled": dataset.td_filled.index_select(0, indices),
    }
    if device is not None and batch["obs"].device != device:
        batch = {key: value.to(device) for key, value in batch.items()}
    return batch


@dataclass
class SkillData:
    episode_skills: torch.Tensor
    episode_resp: torch.Tensor
    execution_embeddings: torch.Tensor

    def state_dict(self) -> Dict[str, object]:
        return {
            "version": _VERSION,
            "episode_skills": self.episode_skills.cpu(),
            "episode_resp": self.episode_resp.cpu(),
            "execution_embeddings": self.execution_embeddings.cpu(),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "SkillData":
        return cls(
            episode_skills=payload["episode_skills"].long(),
            episode_resp=payload["episode_resp"].float(),
            execution_embeddings=payload["execution_embeddings"].float(),
        )


@torch.no_grad()
def build_skill_data(
    dataset: EpisodeDataset,
    discovery: SkillDiscovery,
    *,
    batch_size: int = 64,
) -> SkillData:
    labels = []
    resps = []
    embeddings = []
    for start in range(0, dataset.n_episodes, batch_size):
        indices = torch.arange(
            start, min(start + batch_size, dataset.n_episodes), device=dataset.device
        )
        batch = take_episodes(dataset, indices, device=discovery.device)
        skills, resp = discovery.label(batch)
        labels.append(skills.cpu())
        resps.append(resp.cpu())
        embeddings.append(discovery.execution_embeddings(batch).cpu())
    partial = torch.cat(labels, dim=0).long()
    partial_resp = torch.cat(resps, dim=0).float()
    max_seq = dataset.stats.max_seq_length
    episode_skills = partial.new_zeros(dataset.n_episodes, max_seq)
    episode_skills[:, :-1] = partial
    episode_skills[:, -1] = partial[:, -1]
    episode_resp = partial_resp.new_zeros(dataset.n_episodes, max_seq)
    episode_resp[:, :-1] = partial_resp
    episode_resp[:, -1] = partial_resp[:, -1]
    execution_embeddings = torch.cat(embeddings, dim=0).float()
    filled = dataset.filled.cpu()
    for row in range(dataset.n_episodes):
        length = int(filled[row, :-1, 0].sum().item())
        if length > 0 and length < max_seq:
            episode_skills[row, length:] = episode_skills[row, length - 1]
            episode_resp[row, length:] = episode_resp[row, length - 1]
        if length + 1 < max_seq:
            execution_embeddings[row, length + 1 :] = execution_embeddings[
                row, length
            ].unsqueeze(0)
    return SkillData(
        episode_skills=episode_skills,
        episode_resp=episode_resp,
        execution_embeddings=execution_embeddings,
    )


class SkillReplay:
    def __init__(self, dataset: EpisodeDataset, skill_data: SkillData, n_skills: int):
        self.dataset = dataset
        self.skill_data = skill_data
        self.n_skills = int(n_skills)
        self.episode_skills = skill_data.episode_skills.to(dataset.device)
        self.episode_resp = skill_data.episode_resp.to(dataset.device)
        self.execution_embeddings = skill_data.execution_embeddings.to(dataset.device)
        valid = dataset.filled[:, :-1, 0].detach().cpu().numpy() > 0.5
        labels = self.episode_skills[:, :-1].detach().cpu().numpy()
        self.transition_pools = []
        for skill in range(self.n_skills):
            rows, times = np.nonzero(valid & (labels == skill))
            self.transition_pools.append(np.stack([rows, times], axis=1).astype(np.int64))

    def probabilities(self, weights: torch.Tensor, rho_min: float) -> np.ndarray:
        values = np.maximum(weights.detach().cpu().numpy(), float(rho_min))
        available = np.asarray([len(pool) > 0 for pool in self.transition_pools])
        values = values * available
        if values.sum() <= 0:
            values = available.astype(np.float64)
        if values.sum() <= 0:
            raise RuntimeError("SAGE replay has no labelled offline transitions")
        return values / values.sum()

    def sample(
        self,
        batch_size: int,
        probabilities: np.ndarray,
        rng: np.random.Generator,
        device: torch.device,
        *,
        ensure_each_skill: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if ensure_each_skill and batch_size < self.n_skills:
            raise ValueError("Stratified calibration needs at least one anchor per skill")
        chosen_skills = rng.choice(self.n_skills, size=batch_size, p=probabilities)
        if ensure_each_skill:
            chosen_skills[: self.n_skills] = rng.permutation(self.n_skills)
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
        batch["execution_embeddings"] = self.execution_embeddings.index_select(0, indices).to(
            device
        )
        return batch

    def skill_counts(self) -> List[int]:
        return [int(len(pool)) for pool in self.transition_pools]
