"""Team-level JEPA networks: state encoder, joint action encoder, predictor and value head."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class TeamStateEncoder(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int = 128, latent_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(state_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(latent_dim)),
            nn.LayerNorm(int(latent_dim)),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class JointActionEncoder(nn.Module):
    def __init__(
        self,
        n_agents: int,
        n_actions: int,
        action_embed_dim: int = 16,
        hidden_dim: int = 128,
        latent_dim: int = 64,
    ):
        super().__init__()
        self.n_agents = int(n_agents)
        self.action_embed_dim = int(action_embed_dim)
        self.embed = nn.Embedding(int(n_actions), int(action_embed_dim))
        self.mlp = nn.Sequential(
            nn.Linear(self.n_agents * self.action_embed_dim, int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(latent_dim)),
        )

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        emb = self.embed(actions.long())
        return self.mlp(emb.flatten(start_dim=-2))


class JEPAPredictor(nn.Module):
    def __init__(self, latent_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * int(latent_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), int(latent_dim)),
        )

    def forward(self, z: torch.Tensor, e_joint: torch.Tensor) -> torch.Tensor:
        return z + self.mlp(torch.cat([z, e_joint], dim=-1))


class LatentValueHead(nn.Module):
    def __init__(self, latent_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(int(latent_dim), int(hidden_dim)),
            nn.ReLU(),
            nn.Linear(int(hidden_dim), 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.mlp(z)


class AdaptiveTeamJEPA(nn.Module):
    def __init__(
        self,
        state_dim: int,
        n_agents: int,
        n_actions: int,
        *,
        latent_dim: int = 64,
        encoder_hidden_dim: int = 128,
        action_embed_dim: int = 16,
        action_hidden_dim: int = 128,
        predictor_hidden_dim: int = 128,
        value_hidden_dim: int = 128,
        tau_ema: float = 0.995,
    ):
        super().__init__()
        self.tau_ema = float(tau_ema)
        self.encoder = TeamStateEncoder(state_dim, encoder_hidden_dim, latent_dim)
        self.target_encoder = copy.deepcopy(self.encoder)
        self.action_encoder = JointActionEncoder(
            n_agents, n_actions, action_embed_dim, action_hidden_dim, latent_dim
        )
        self.predictor = JEPAPredictor(latent_dim, predictor_hidden_dim)
        self.value_head = LatentValueHead(latent_dim, value_hidden_dim)
        self.target_encoder.eval()
        for param in self.target_encoder.parameters():
            param.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    @torch.no_grad()
    def ema_update(self) -> None:
        for target_param, online_param in zip(
            self.target_encoder.parameters(), self.encoder.parameters()
        ):
            target_param.lerp_(online_param, 1.0 - self.tau_ema)

    def forward_predict(self, state: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        z = self.encoder(state)
        e_joint = self.action_encoder(actions)
        return self.predictor(z, e_joint)

    @staticmethod
    def prediction_loss(z_pred: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
        return 1.0 - F.cosine_similarity(z_pred, z_target, dim=-1)
