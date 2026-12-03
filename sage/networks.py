"""Networks for held-out-teammate skill discovery and conditioned QMIX."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from qmix.networks import MarlcRNN, QMixer

LOGVAR_MIN = -8.0
LOGVAR_MAX = 8.0
_LOG_2PI = math.log(2.0 * math.pi)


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


def diag_gaussian_log_prob(
    z: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor
) -> torch.Tensor:
    return -0.5 * (_LOG_2PI + logvar + (z - mu).pow(2) / logvar.exp()).sum(dim=-1)


def diag_gaussian_kl(
    mu1: torch.Tensor,
    logvar1: torch.Tensor,
    mu2: torch.Tensor,
    logvar2: torch.Tensor,
) -> torch.Tensor:
    return 0.5 * (
        logvar2
        - logvar1
        + (logvar1.exp() + (mu1 - mu2).pow(2)) / logvar2.exp()
        - 1.0
    ).sum(dim=-1)


def gmm_responsibilities(
    points: torch.Tensor,
    means: torch.Tensor,
    logvars: torch.Tensor,
    logits: torch.Tensor,
) -> torch.Tensor:
    log_pi = F.log_softmax(logits.float(), dim=0)
    diff = points.unsqueeze(-2) - means
    log_prob = -0.5 * (
        _LOG_2PI + logvars + diff.pow(2) / logvars.exp()
    ).sum(dim=-1)
    return F.softmax(log_pi + log_prob, dim=-1)


class GlobalSkillEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(
        self, inputs: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        outputs, _ = self.gru(inputs)
        weights = mask.unsqueeze(-1).to(outputs.dtype)
        pooled = (outputs * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        mu = self.mu(pooled)
        logvar = self.logvar(pooled).clamp(LOGVAR_MIN, LOGVAR_MAX)
        return pooled, mu, logvar


class GaussianMixturePrior(nn.Module):
    def __init__(self, n_skills: int, latent_dim: int):
        super().__init__()
        self.n_skills = int(n_skills)
        self.latent_dim = int(latent_dim)
        self.means = nn.Parameter(torch.randn(self.n_skills, self.latent_dim) * 0.5)
        self.logvars = nn.Parameter(torch.zeros(self.n_skills, self.latent_dim))
        self.logits = nn.Parameter(torch.zeros(self.n_skills))

    def clamped_logvars(self) -> torch.Tensor:
        return self.logvars.clamp(LOGVAR_MIN, LOGVAR_MAX)

    def log_prob(self, z: torch.Tensor) -> torch.Tensor:
        log_pi = F.log_softmax(self.logits.float(), dim=0)
        logvar = self.clamped_logvars()
        diff = z.unsqueeze(1) - self.means.unsqueeze(0)
        log_prob = -0.5 * (
            _LOG_2PI + logvar.unsqueeze(0) + diff.pow(2) / logvar.exp().unsqueeze(0)
        ).sum(dim=-1)
        return torch.logsumexp(log_pi.unsqueeze(0) + log_prob, dim=1)

    def responsibilities(self, points: torch.Tensor) -> torch.Tensor:
        return gmm_responsibilities(
            points, self.means, self.clamped_logvars(), self.logits
        )


class LocalSkillEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.rnn = nn.GRUCell(hidden_dim, hidden_dim)
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)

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
        mu = self.mu(hidden)
        logvar = self.logvar(hidden).clamp(LOGVAR_MIN, LOGVAR_MAX)
        return torch.cat([mu, logvar], dim=-1), hidden.unsqueeze(0)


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


class MixtureEmbedding(nn.Module):
    def __init__(self, means: torch.Tensor, logvars: torch.Tensor):
        super().__init__()
        self.means = nn.Parameter(means.detach().clone())
        self.register_buffer("logvars", logvars.detach().clone())

    @property
    def n_skills(self) -> int:
        return int(self.means.shape[0])

    def forward(self, skills: torch.Tensor) -> torch.Tensor:
        return self.means[skills.long()]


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
