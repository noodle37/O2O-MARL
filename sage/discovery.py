"""Global/local skill discovery with a frozen discrete codebook."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sage.networks import (
    GlobalSkillEncoder,
    LocalSkillEncoder,
    SkillDecoder,
    VectorQuantizer,
    augment_observations,
    unroll_cell,
)


class SkillDiscovery(nn.Module):
    def __init__(
        self,
        *,
        n_agents: int,
        n_actions: int,
        obs_dim: int,
        state_dim: int,
        n_skills: int,
        embedding_dim: int,
        hidden_dim: int,
        segment_length: int,
        commitment_weight: float,
        distillation_weight: float,
        add_agent_id: bool,
        device: str,
    ):
        super().__init__()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.n_skills = int(n_skills)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.segment_length = int(segment_length)
        self.distillation_weight = float(distillation_weight)
        self.add_agent_id = bool(add_agent_id)
        local_input = self.obs_dim + self.n_actions
        if self.add_agent_id:
            local_input += self.n_agents
        self.global_encoder = GlobalSkillEncoder(
            self.state_dim + self.n_agents * self.n_actions,
            self.hidden_dim,
            self.embedding_dim,
        )
        self.local_encoder = LocalSkillEncoder(local_input, self.hidden_dim, self.n_skills)
        self.quantizer = VectorQuantizer(
            self.n_skills, self.embedding_dim, commitment_weight=commitment_weight
        )
        self.decoder = SkillDecoder(
            local_input + self.embedding_dim, self.hidden_dim, self.n_actions
        )
        self.to(self.device)

    def _window_inputs(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, list[tuple[int, int, int]]]:
        b, t = batch["state"].shape[:2]
        t = t - 1
        actions = batch["actions"][:, :t, :, 0].long()
        joint_actions = F.one_hot(actions, self.n_actions).float().flatten(start_dim=2)
        global_inputs = torch.cat([batch["state"][:, :t], joint_actions], dim=-1)
        windows = []
        masks = []
        locations = []
        for row in range(b):
            length = int(batch["filled"][row, :t, 0].sum().item())
            for start in range(0, length, self.segment_length):
                end = min(start + self.segment_length, length)
                window = global_inputs.new_zeros(self.segment_length, global_inputs.shape[-1])
                mask = global_inputs.new_zeros(self.segment_length)
                window[: end - start] = global_inputs[row, start:end]
                mask[: end - start] = 1.0
                windows.append(window)
                masks.append(mask)
                locations.append((row, start, end))
        if not windows:
            raise ValueError("Skill discovery received a batch without valid transitions")
        return torch.stack(windows), torch.stack(masks), locations

    def _encode(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        windows, masks, locations = self._window_inputs(batch)
        encoded = self.global_encoder(windows, masks)
        quantized, indices, logits, vq_loss = self.quantizer(encoded)
        b = batch["obs"].shape[0]
        t = batch["obs"].shape[1] - 1
        skills = indices.new_zeros(b, t)
        probabilities = logits.new_zeros(b, t, self.n_skills)
        vectors = quantized.new_zeros(b, t, self.embedding_dim)
        probabilities = probabilities.softmax(dim=-1)
        soft_probabilities = logits.softmax(dim=-1)
        for window_index, (row, start, end) in enumerate(locations):
            skills[row, start:end] = indices[window_index]
            probabilities[row, start:end] = soft_probabilities[window_index]
            vectors[row, start:end] = quantized[window_index]
        return skills, probabilities, vectors, vq_loss

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        _, global_probabilities, skill_vectors, vq_loss = self._encode(batch)
        obs = batch["obs"][:, :-1]
        actions = batch["actions"][:, :-1]
        augmented = augment_observations(obs, actions, self.n_actions, self.add_agent_id)
        local_logits = unroll_cell(self.local_encoder, augmented)
        b, t, n, _ = augmented.shape
        decoder_inputs = torch.cat(
            [augmented, skill_vectors.unsqueeze(2).expand(b, t, n, self.embedding_dim)],
            dim=-1,
        )
        action_logits = unroll_cell(self.decoder, decoder_inputs)
        valid = batch["filled"][:, :-1, 0] > 0.5
        token_mask = valid.unsqueeze(-1).expand(b, t, n)
        reconstruction = F.cross_entropy(
            action_logits.reshape(-1, self.n_actions),
            actions[..., 0].long().reshape(-1),
            reduction="none",
        ).reshape(b, t, n)
        reconstruction = (reconstruction * token_mask).sum() / token_mask.sum().clamp(min=1)
        local_log_probs = F.log_softmax(local_logits.float(), dim=-1)
        target = global_probabilities.detach().unsqueeze(2).expand(b, t, n, self.n_skills)
        distillation = F.kl_div(local_log_probs, target, reduction="none").sum(dim=-1)
        distillation = (distillation * token_mask).sum() / token_mask.sum().clamp(min=1)
        loss = reconstruction + vq_loss + self.distillation_weight * distillation
        return {
            "loss": loss,
            "reconstruction": reconstruction.detach(),
            "vq": vq_loss.detach(),
            "distillation": distillation.detach(),
        }

    @torch.no_grad()
    def label(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        skills, _, _, _ = self._encode(batch)
        return skills

    def freeze(self) -> None:
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)
