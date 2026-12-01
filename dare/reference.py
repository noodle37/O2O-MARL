"""Discrete joint-behaviour reference used by MaDARE-CQL."""

from __future__ import annotations

import torch

from pv.behaviour import JointBehaviourModel, random_order


def reference_nll(
    model: JointBehaviourModel,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    generator: torch.Generator,
    grad_norm_clip: float = 10.0,
) -> float:
    model.net.train()
    order = random_order(batch["obs"].shape[0], model.n_agents, generator).to(model.device)
    logp, _ = model.forward_logp(batch, order)
    mask = model._filled_mask(batch)
    loss = -(logp[mask].sum() / (mask.sum() * model.n_agents).clamp(min=1.0))
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.net.parameters(), grad_norm_clip)
    optimizer.step()
    model.net.eval()
    return float(loss.detach().item())


@torch.no_grad()
def behaviour_distances(
    model: JointBehaviourModel, batch: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    distance = -model.team_logp(batch) / model.n_agents
    valid = batch["filled"][:, :-1, 0] > 0.5
    return distance[:, :-1], valid
