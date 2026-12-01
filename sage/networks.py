"""Conditioned QMIX and VQ-VAE networks used by SAGE."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from qmix.networks import MarlcRNN, QMixer


def augment_observations(
    obs: torch.Tensor,
    actions: torch.Tensor,
    n_actions: int,
    add_agent_id: bool,
) -> torch.Tensor:
    b, t, n, _ = obs.shape
    last = obs.new_zeros(b, t, n, n_actions)
    if t > 1:
        previous = actions[:, :-1, :, 0].long().clamp(0, n_actions - 1)
        last[:, 1:] = F.one_hot(previous, n_actions).float()
    parts = [obs, last]
    if add_agent_id:
        eye = torch.eye(n, device=obs.device, dtype=obs.dtype)
        parts.append(eye.view(1, 1, n, n).expand(b, t, n, n))
    return torch.cat(parts, dim=-1)


def unroll_cell(net: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    b, t, n, d = inputs.shape
    flat = inputs.permute(1, 0, 2, 3).reshape(t, b * n, d)
    hidden = net.initial_state(b * n, inputs.device, inputs.dtype)
    outputs = []
    for step in range(t):
        output, hidden = net(flat[step], hidden)
        outputs.append(output)
    result = torch.stack(outputs, dim=1)
    return result.reshape(b, n, t, result.shape[-1]).permute(0, 2, 1, 3)


class VectorQuantizer(nn.Module):
    def __init__(self, n_skills: int, embedding_dim: int, commitment_weight: float = 0.25):
        super().__init__()
        self.n_skills = int(n_skills)
        self.embedding_dim = int(embedding_dim)
        self.commitment_weight = float(commitment_weight)
        self.embedding = nn.Embedding(self.n_skills, self.embedding_dim)
        nn.init.uniform_(self.embedding.weight, -1.0 / self.n_skills, 1.0 / self.n_skills)

    def distances(self, encoded: torch.Tensor) -> torch.Tensor:
        return (
            encoded.pow(2).sum(dim=-1, keepdim=True)
            - 2.0 * encoded @ self.embedding.weight.t()
            + self.embedding.weight.pow(2).sum(dim=-1)
        )

    def forward(self, encoded: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        distances = self.distances(encoded)
        indices = distances.argmin(dim=-1)
        quantized = self.embedding(indices)
        codebook_loss = F.mse_loss(quantized, encoded.detach())
        commitment_loss = F.mse_loss(quantized.detach(), encoded)
        loss = codebook_loss + self.commitment_weight * commitment_loss
        quantized = encoded + (quantized - encoded).detach()
        return quantized, indices, -distances, loss


class GlobalSkillEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, embedding_dim: int):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.gru(inputs)
        weights = mask.unsqueeze(-1).to(outputs.dtype)
        pooled = (outputs * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        return self.output(pooled)


class LocalSkillEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, n_skills: int):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.rnn = nn.GRUCell(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_skills)

    def initial_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.hidden_dim, device=device, dtype=dtype)

    def forward(
        self, inputs: torch.Tensor, hidden_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if hidden_state is None:
            hidden_state = self.initial_state(inputs.shape[0], inputs.device, inputs.dtype)
        hidden = hidden_state.reshape(inputs.shape[0], self.hidden_dim).to(inputs.dtype)
        hidden = self.rnn(F.relu(self.fc1(inputs)), hidden)
        return self.fc2(hidden), hidden.unsqueeze(0)


class ConditionedQMixer(nn.Module):
    def __init__(
        self,
        n_agents: int,
        state_dim: int,
        skill_dim: int,
        embed_dim: int,
        hypernet_embed: int,
    ):
        super().__init__()
        self.mixer = QMixer(n_agents, state_dim + skill_dim, embed_dim, hypernet_embed)

    def forward(
        self,
        agent_qs: torch.Tensor,
        states: torch.Tensor,
        skill_vectors: torch.Tensor,
    ) -> torch.Tensor:
        if skill_vectors.dim() == 2:
            skill_vectors = skill_vectors.unsqueeze(1)
        if skill_vectors.shape[1] != states.shape[1]:
            skill_vectors = skill_vectors.expand(-1, states.shape[1], -1)
        return self.mixer(agent_qs, torch.cat([states, skill_vectors], dim=-1))


class SkillEmbedding(nn.Module):
    def __init__(self, codebook: torch.Tensor):
        super().__init__()
        self.register_buffer("codebook", codebook.detach().clone())
        self.null = nn.Parameter(torch.zeros(codebook.shape[-1], dtype=codebook.dtype))

    @property
    def n_skills(self) -> int:
        return int(self.codebook.shape[0])

    def forward(self, skills: torch.Tensor) -> torch.Tensor:
        null_mask = skills == self.n_skills
        indices = skills.clamp(0, self.n_skills - 1).long()
        vectors = self.codebook[indices]
        return torch.where(null_mask.unsqueeze(-1), self.null.expand_as(vectors), vectors)


class SkillDecoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, n_actions: int):
        super().__init__()
        self.network = MarlcRNN(input_dim, hidden_dim, n_actions)

    def initial_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        return self.network.initial_state(batch_size, device, dtype)

    def forward(
        self, inputs: torch.Tensor, hidden_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.network(inputs, hidden_state)
