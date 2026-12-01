"""Independent QMIX members used by ENOTO."""

from __future__ import annotations

import torch

from qmix.networks import MarlcRNN, QMixer


def make_member(
    obs_dim: int,
    n_agents: int,
    n_actions: int,
    state_dim: int,
    hidden_dim: int,
    mixer_embed_dim: int,
    mixer_hyper_dim: int,
    add_agent_id_to_obs: bool,
    device: torch.device,
) -> tuple[MarlcRNN, QMixer]:
    obs_in = obs_dim + n_actions + (n_agents if add_agent_id_to_obs else 0)
    return (
        MarlcRNN(obs_in, hidden_dim, n_actions).to(device),
        QMixer(n_agents, state_dim, mixer_embed_dim, mixer_hyper_dim).to(device),
    )
