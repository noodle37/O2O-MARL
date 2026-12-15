"""Centralized latent-dynamics joint-action planner (Top-K + beam + diverse candidates)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from jepa.networks import AdaptiveTeamJEPA


class LatentDynamicsPlanner:
    def __init__(
        self,
        *,
        jepa: AdaptiveTeamJEPA,
        gamma: float = 0.99,
        alpha: float = 0.3,
        top_k: int = 3,
        beam_width: int = 8,
        n_diverse: int = 8,
        normalize: bool = True,
    ):
        self.jepa = jepa
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.top_k = max(1, int(top_k))
        self.beam_width = max(1, int(beam_width))
        self.n_diverse = max(0, int(n_diverse))
        self.normalize = bool(normalize)
        self.q_tot_mean: Optional[torch.Tensor] = None
        self.q_tot_std: Optional[torch.Tensor] = None
        self.q_jepa_mean: Optional[torch.Tensor] = None
        self.q_jepa_std: Optional[torch.Tensor] = None

    def set_normalization(
        self,
        *,
        q_tot_mean: float,
        q_tot_std: float,
        q_jepa_mean: float,
        q_jepa_std: float,
    ) -> None:
        device = next(self.jepa.parameters()).device
        self.q_tot_mean = torch.tensor(float(q_tot_mean), device=device)
        self.q_tot_std = torch.tensor(max(float(q_tot_std), 1e-6), device=device)
        self.q_jepa_mean = torch.tensor(float(q_jepa_mean), device=device)
        self.q_jepa_std = torch.tensor(max(float(q_jepa_std), 1e-6), device=device)

    def normalization_state(self) -> Dict[str, float]:
        if not self.normalize or self.q_tot_mean is None:
            return {"planner/normalized": 0.0}
        return {
            "planner/normalized": 1.0,
            "planner/q_tot_mean": float(self.q_tot_mean.item()),
            "planner/q_tot_std": float(self.q_tot_std.item()),
            "planner/q_jepa_mean": float(self.q_jepa_mean.item()),
            "planner/q_jepa_std": float(self.q_jepa_std.item()),
        }

    @torch.no_grad()
    def score_candidates(
        self,
        candidates: torch.Tensor,
        masked_q: torch.Tensor,
        state: torch.Tensor,
        mixer: torch.nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_cand = candidates.shape[0]
        n_agents = masked_q.shape[0]
        agent_idx = torch.arange(n_agents, device=masked_q.device).unsqueeze(0)
        agent_qs = masked_q[agent_idx, candidates].view(n_cand, 1, n_agents)
        states = state.view(1, 1, -1).expand(n_cand, 1, -1)
        q_tot = mixer(agent_qs, states).reshape(-1)

        z_t = self.jepa.encoder(state.view(1, -1)).expand(n_cand, -1)
        e_joint = self.jepa.action_encoder(candidates)
        z_next = self.jepa.predictor(z_t, e_joint)
        q_jepa = self.gamma * self.jepa.value_head(z_next).reshape(-1)

        if self.normalize and self.q_tot_mean is not None:
            q_tot_s = (q_tot - self.q_tot_mean) / self.q_tot_std
            q_jepa_s = (q_jepa - self.q_jepa_mean) / self.q_jepa_std
        else:
            q_tot_s, q_jepa_s = q_tot, q_jepa
        scores = (1.0 - self.alpha) * q_tot_s + self.alpha * q_jepa_s
        return scores, q_tot, q_jepa

    @torch.no_grad()
    def plan(
        self,
        agent_qs: torch.Tensor,
        legals: torch.Tensor,
        state: torch.Tensor,
        mixer: torch.nn.Module,
    ) -> tuple[torch.Tensor, Dict[str, Any]]:
        masked_q = agent_qs.masked_fill(~legals, -1e9)
        n_agents, n_actions = masked_q.shape
        device = masked_q.device
        greedy_joint = masked_q.argmax(dim=-1)

        k = min(self.top_k, n_actions)
        topk_actions = masked_q.topk(k, dim=-1).indices

        beams = greedy_joint.unsqueeze(0)
        for i in range(n_agents):
            legal_choices = topk_actions[i][legals[i, topk_actions[i]]]
            if legal_choices.numel() == 0:
                legal_choices = greedy_joint[i].unsqueeze(0)
            expanded = beams.unsqueeze(1).expand(-1, legal_choices.numel(), -1).clone()
            expanded[:, :, i] = legal_choices.view(1, -1)
            flat = expanded.reshape(-1, n_agents)
            scores, _, _ = self.score_candidates(flat, masked_q, state, mixer)
            keep = min(self.beam_width, flat.shape[0])
            keep_idx = scores.topk(keep).indices
            beams = flat.index_select(0, keep_idx)

        diverse_parts = [greedy_joint.unsqueeze(0)]
        if self.n_diverse > 0:
            legal_float = legals.float()
            sampled = torch.stack(
                [
                    torch.multinomial(legal_float[i], self.n_diverse, replacement=True)
                    for i in range(n_agents)
                ],
                dim=1,
            )
            diverse_parts.append(sampled)
        diverse = torch.cat(diverse_parts, dim=0)

        candidates = torch.cat([beams, diverse], dim=0)
        candidates = torch.unique(candidates, dim=0)
        scores, q_tot, q_jepa = self.score_candidates(candidates, masked_q, state, mixer)
        best_idx = int(scores.argmax().item())
        chosen = candidates[best_idx]
        info = {
            "n_candidates": float(candidates.shape[0]),
            "q_tot": float(q_tot[best_idx].item()),
            "q_jepa": float(q_jepa[best_idx].item()),
            "score": float(scores[best_idx].item()),
            "greedy_agreement": float((chosen == greedy_joint).all().item()),
        }
        return chosen, info
