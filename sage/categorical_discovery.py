"""Categorical skill discovery with held-out teammate action prediction."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sage.networks import SkillDecoder, augment_observations, unroll_cell


class CategoricalGlobalEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, n_skills: int):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.logits = nn.Linear(hidden_dim, n_skills)

    def forward(self, inputs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.gru(inputs)
        weights = mask.unsqueeze(-1).to(outputs.dtype)
        pooled = (outputs * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        return self.logits(pooled)


class CategoricalLocalEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, n_skills: int):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.rnn = nn.GRUCell(hidden_dim, hidden_dim)
        self.logits = nn.Linear(hidden_dim, n_skills)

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
        return self.logits(hidden), hidden.unsqueeze(0)


class CategoricalSkillDiscovery(nn.Module):
    def __init__(
        self,
        *,
        n_agents: int,
        n_actions: int,
        obs_dim: int,
        state_dim: int,
        n_skills: int,
        latent_dim: int,
        hidden_dim: int,
        segment_length: int,
        beta: float,
        usage_weight: float,
        lambda_local: float,
        temperature: float,
        add_agent_id: bool,
        device: str,
        local_objective: str = "kl",
    ):
        super().__init__()
        if n_agents < 2:
            raise ValueError("Held-out teammate discovery requires at least two agents")
        if local_objective not in {"kl", "hard"}:
            raise ValueError(f"Unknown local objective: {local_objective}")
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.n_skills = int(n_skills)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.segment_length = int(segment_length)
        self.beta = float(beta)
        self.usage_weight = float(usage_weight)
        self.lambda_local = float(lambda_local)
        self.temperature = float(temperature)
        self.add_agent_id = bool(add_agent_id)
        self.local_objective = str(local_objective)
        local_input = self.obs_dim + self.n_actions
        if self.add_agent_id:
            local_input += self.n_agents
        self.local_input_dim = local_input
        self.global_encoder = CategoricalGlobalEncoder(
            self.state_dim + self.n_agents * self.n_actions,
            self.hidden_dim,
            self.n_skills,
        )
        self.local_encoder = CategoricalLocalEncoder(
            local_input, self.hidden_dim, self.n_skills
        )
        self.skill_embedding = nn.Embedding(self.n_skills, self.latent_dim)
        self.decoder = SkillDecoder(
            local_input + self.latent_dim, self.hidden_dim, self.n_actions
        )
        self.to(self.device)

    def _window_inputs(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int, int]]]:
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

    def _encode_windows(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, List[Tuple[int, int, int]], torch.Tensor]:
        windows, masks, locations = self._window_inputs(batch)
        return masks, locations, self.global_encoder(windows, masks)

    def _pair_inputs(
        self,
        batch: Dict[str, torch.Tensor],
        locations: List[Tuple[int, int, int]],
    ) -> Tuple[torch.Tensor, ...]:
        obs = batch["obs"][:, :-1]
        actions = batch["actions"][:, :-1, :, 0].long()
        augmented = augment_observations(
            obs, batch["actions"][:, :-1], self.n_actions, self.add_agent_id
        )
        n_windows = len(locations)
        rows = torch.tensor([item[0] for item in locations], device=self.device)
        starts = torch.tensor([item[1] for item in locations], device=self.device)
        source_agents = torch.randint(self.n_agents, (n_windows,), device=self.device)
        target_agents = (
            source_agents
            + torch.randint(1, self.n_agents, (n_windows,), device=self.device)
        ) % self.n_agents
        times = starts.unsqueeze(1) + torch.arange(self.segment_length, device=self.device)
        times = times.clamp(max=obs.shape[1] - 1)
        gather_rows = rows.unsqueeze(1).expand_as(times)
        gather_sources = source_agents.unsqueeze(1).expand_as(times)
        gather_targets = target_agents.unsqueeze(1).expand_as(times)
        source = augmented[gather_rows, times, gather_sources]
        target_actions = actions[gather_rows, times, gather_targets]
        return (
            augmented,
            source,
            target_actions,
            gather_rows,
            times,
            gather_sources,
            source_agents,
            target_agents,
        )

    def _reconstruction(
        self,
        source: torch.Tensor,
        embedding: torch.Tensor,
        target_actions: torch.Tensor,
        masks: torch.Tensor,
    ) -> torch.Tensor:
        decoder_inputs = torch.cat(
            [source, embedding.unsqueeze(1).expand(-1, self.segment_length, -1)], dim=-1
        )
        action_logits = unroll_cell(self.decoder, decoder_inputs.unsqueeze(2)).squeeze(2)
        n_windows = source.shape[0]
        reconstruction = F.cross_entropy(
            action_logits.reshape(-1, self.n_actions),
            target_actions.reshape(-1),
            reduction="none",
        ).reshape(n_windows, self.segment_length)
        return (reconstruction * masks).sum() / masks.sum().clamp(min=1.0)

    def forward(
        self, batch: Dict[str, torch.Tensor], *, diagnostic: bool = False
    ) -> Dict[str, torch.Tensor]:
        masks, locations, logits = self._encode_windows(batch)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        probs = log_probs.exp()
        z = F.gumbel_softmax(logits, tau=self.temperature, hard=True)
        embedding = z @ self.skill_embedding.weight
        (
            augmented,
            source,
            target_actions,
            gather_rows,
            times,
            gather_sources,
            source_agents,
            target_agents,
        ) = self._pair_inputs(batch, locations)
        reconstruction = self._reconstruction(source, embedding, target_actions, masks)

        prior = (probs * (log_probs + math.log(self.n_skills))).sum(dim=-1).mean()
        marginal = probs.mean(dim=0)
        usage = (marginal * (marginal.log() + math.log(self.n_skills))).sum()
        local_logits = unroll_cell(self.local_encoder, augmented)
        selected_local = local_logits[gather_rows, times, gather_sources]
        local_log_probs = F.log_softmax(selected_local.float(), dim=-1)
        assignment = probs.argmax(dim=-1)
        hard_targets = assignment.detach().unsqueeze(1).expand(-1, self.segment_length)
        hard_nll = -local_log_probs.gather(
            dim=-1, index=hard_targets.unsqueeze(-1)
        ).squeeze(-1)
        if self.local_objective == "hard":
            local_per_token = hard_nll
        else:
            local_per_token = (
                probs.detach().unsqueeze(1)
                * (log_probs.detach().unsqueeze(1) - local_log_probs)
            ).sum(dim=-1)
        local_loss = (local_per_token * masks).sum() / masks.sum().clamp(min=1.0)
        hard_nll = (hard_nll * masks).sum() / masks.sum().clamp(min=1.0)
        local_accuracy = (
            (selected_local.argmax(dim=-1) == hard_targets).float() * masks
        ).sum() / masks.sum().clamp(min=1.0)
        local_max = selected_local.softmax(dim=-1).max(dim=-1).values
        local_mean_max = (local_max * masks).sum() / masks.sum().clamp(min=1.0)
        loss = (
            reconstruction
            + self.beta * prior
            + self.usage_weight * usage
            + self.lambda_local * local_loss
        )

        counts = torch.stack(
            [(assignment == skill).sum() for skill in range(self.n_skills)]
        )
        posterior_entropy = -(probs * log_probs).sum(dim=-1).mean()
        marginal_entropy = -(marginal * marginal.log()).sum()
        result = {
            "loss": loss,
            "reconstruction": reconstruction.detach(),
            "prior": prior.detach(),
            "usage": usage.detach(),
            "local_loss": local_loss.detach(),
            "local_hard_nll": hard_nll.detach(),
            "local_accuracy": local_accuracy.detach(),
            "local_mean_max": local_mean_max.detach(),
            "valid_tokens": masks.sum().detach(),
            "skill_counts": counts.detach(),
            "responsibility_mass": probs.detach().sum(dim=0),
            "hard_max_fraction": counts.max().float() / counts.sum().clamp(min=1),
            "posterior_entropy": posterior_entropy.detach(),
            "marginal_entropy": marginal_entropy.detach(),
            "source_agents": source_agents,
            "target_agents": target_agents,
            "z": z.detach(),
        }
        if diagnostic:
            permutation = torch.randperm(embedding.shape[0], device=self.device)
            shuffled = self._reconstruction(
                source, embedding[permutation], target_actions, masks
            )
            result["reconstruction_shuffled"] = shuffled.detach()
            result["latent_nll_gap"] = (shuffled - reconstruction).detach()
        return result

    @torch.no_grad()
    def execution_embeddings(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        augmented = augment_observations(
            batch["obs"], batch["actions"], self.n_actions, self.add_agent_id
        )
        local_logits = unroll_cell(self.local_encoder, augmented)
        local_probs = F.softmax(local_logits.float(), dim=-1)
        joint_probs = local_probs.mean(dim=2)
        return joint_probs @ self.skill_embedding.weight

    @torch.no_grad()
    def label(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        _, locations, logits = self._encode_windows(batch)
        probs = F.softmax(logits.float(), dim=-1)
        indices = probs.argmax(dim=-1)
        prob_max = probs.max(dim=-1).values
        b, t = batch["obs"].shape[:2]
        t = t - 1
        skills = indices.new_zeros(b, t)
        responsibilities = prob_max.new_zeros(b, t)
        for window_index, (row, start, end) in enumerate(locations):
            skills[row, start:end] = indices[window_index]
            responsibilities[row, start:end] = prob_max[window_index]
        return skills, responsibilities

    def freeze(self) -> None:
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)
