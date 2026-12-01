"""Shared recurrent categorical actor for discrete actor-critic QMIX variants."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F

from qmix.core import QMIXCoreMixin
from qmix.networks import MarlcRNN


class CategoricalActor(QMIXCoreMixin):
    def __init__(
        self,
        n_agents: int,
        n_actions: int,
        obs_dim: int,
        hidden_dim: int,
        add_agent_id_to_obs: bool,
        device: torch.device,
    ):
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.obs_dim = int(obs_dim)
        self.hidden_dim = int(hidden_dim)
        self.add_agent_id_to_obs = bool(add_agent_id_to_obs)
        self.device = device
        obs_in = self.obs_dim + self.n_actions
        if self.add_agent_id_to_obs:
            obs_in += self.n_agents
        self.net = MarlcRNN(obs_in, self.hidden_dim, self.n_actions).to(device)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        obs = self._augment_obs(batch["obs"], batch["actions"])
        return self._unroll(self.net, obs, self._resets_from_batch(batch))

    def initial_state(self, batch_size: int = 1) -> torch.Tensor:
        return self.net.initial_state(batch_size, self.device)


def masked_log_probs(logits: torch.Tensor, avail: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(logits.masked_fill(~avail, -1e9).float(), dim=-1)


def sample_actions(logits: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
    if deterministic:
        return logits.argmax(dim=-1, keepdim=True)
    return torch.distributions.Categorical(logits=logits).sample().unsqueeze(-1)


def soft_agent_values(
    logits: torch.Tensor, agent_qs: torch.Tensor, avail: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logp = masked_log_probs(logits, avail)
    probs = logp.exp()
    values = (probs * agent_qs.detach()).sum(dim=-1)
    entropy = -(probs * logp.masked_fill(~avail, 0.0)).sum(dim=-1)
    return values, entropy, logp
