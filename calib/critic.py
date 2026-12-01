"""Centralized critic that consumes the joint action explicitly.

The calibration has to separate two effects: how much the frozen offline
preference is *misvalued* by the critic, and how much the old collaboration
is worth *less* once the teammates have changed.  Both need a team value
whose ranking of one agent's actions may flip when the teammates change.

A QMIX mixer constrains ``Q_tot`` to be monotone in each agent's Q value.
That pins the team ranking of an agent's actions to the per-agent Q ordering
and hides exactly the effect the calibration is meant to measure.  This module
therefore feeds the joint action into the network directly and imposes no
monotonicity constraint at all, so

    Q(x, a_i, a_{-i})  vs  Q(x, a_i', a_{-i})

may order ``a_i`` and ``a_i'`` differently for different ``a_{-i}``.

The critic is trained by TD(lambda) on the team return of the frozen
continuation team kappa, so it estimates ``Q^kappa``: the value of a joint
action followed by kappa for the rest of the episode.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class JointActionCritic(nn.Module):
    """Team value ``Q(x, a)`` with the joint action fed into the network.

    Args:
        n_agents: number of agents in the team.
        n_actions: number of discrete actions per agent.
        state_dim: dimension of the global state.
        context_dim: dimension of the optional history context ``h``.  Zero
            disables it and the critic sees the state and the joint action
            only.
        hidden_dim: width of the hidden layers.
        n_layers: number of hidden layers.
    """

    def __init__(
        self,
        n_agents: int,
        n_actions: int,
        state_dim: int,
        *,
        context_dim: int = 0,
        hidden_dim: int = 256,
        n_layers: int = 2,
        device: str = "cuda",
    ) -> None:
        super().__init__()
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.context_dim = int(context_dim)
        in_dim = int(state_dim) + self.n_agents * self.n_actions + self.context_dim
        layers: List[nn.Module] = []
        dim = in_dim
        for _ in range(max(1, int(n_layers))):
            layers += [nn.Linear(dim, int(hidden_dim)), nn.ReLU()]
            dim = int(hidden_dim)
        self.trunk = nn.Sequential(*layers)
        self.q_head = nn.Linear(dim, 1)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

    def to(self, *args, **kwargs):  # type: ignore[override]
        out = super().to(*args, **kwargs)
        try:
            self.device = torch.device(out.weight.device)
        except Exception:  # pragma: no cover - defensive
            pass
        return out

    def forward(
        self,
        states: torch.Tensor,
        joint_onehot: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Team value of a joint action.

        Args:
            states: ``[B, S]`` global states.
            joint_onehot: ``[B, N, A]`` one-hot joint actions.
            context: ``[B, C]`` history context, required when
                ``context_dim > 0``.

        Returns:
            ``[B]`` team values.
        """
        batch = states.shape[0]
        parts = [states, joint_onehot.reshape(batch, -1)]
        if self.context_dim:
            if context is None:
                raise ValueError("critic was built with a context but none was given")
            parts.append(context)
        hidden = self.trunk(torch.cat(parts, dim=-1))
        return self.q_head(hidden).squeeze(-1)

    @torch.no_grad()
    def value(
        self,
        states: torch.Tensor,
        joint_onehot: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.forward(states, joint_onehot, context)


@dataclass
class CriticEpisode:
    """One trajectory of the frozen team, in the shape the critic needs.

    Attributes:
        state: ``[T+1, S]`` global states.  The last row is the state *after*
            the final action, used as the bootstrap row.
        context: ``[T+1, C]`` history contexts, same layout as ``state``.
        action: ``[T, N]`` executed joint actions.
        reward: ``[T]`` team reward received after each action.
        terminated: True when the episode ended in a real terminal (the value
            after the last action is then zero) and False when it was cut by
            the step limit (the value is bootstrapped).
    """

    state: np.ndarray
    context: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    terminated: bool

    @property
    def length(self) -> int:
        return int(self.action.shape[0])


class CriticTrainer:
    """Trains a :class:`JointActionCritic` by TD(lambda) on team returns.

    The targets are the lambda-returns of the *executed* greedy actions,
    which are kappa's own actions because the trajectories are collected with
    kappa acting greedily and without exploration.  The bootstrap therefore
    evaluates ``Q^kappa`` rather than an optimistic maximum over the joint
    action space, which is not enumerable here.
    """

    def __init__(
        self,
        critic: JointActionCritic,
        *,
        gamma: float = 0.99,
        td_lambda: float = 0.6,
        learning_rate: float = 1e-3,
        grad_norm_clip: float = 10.0,
        target_update_interval: int = 200,
        device: str = "cuda",
    ) -> None:
        self.critic = critic
        self.target = copy.deepcopy(critic).to(device)
        self.target.eval()
        for param in self.target.parameters():
            param.requires_grad = False
        self.gamma = float(gamma)
        self.td_lambda = float(td_lambda)
        self.grad_norm_clip = float(grad_norm_clip)
        self.target_update_interval = max(1, int(target_update_interval))
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.critic.to(self.device)
        self.optimizer = torch.optim.Adam(critic.parameters(), lr=float(learning_rate))
        self.step = 0

    def _pack(self, episodes: Sequence[CriticEpisode]) -> Dict[str, torch.Tensor]:
        if not episodes:
            raise ValueError("no episodes to train on")
        lengths = [e.length for e in episodes]
        max_len = max(lengths)
        n_agents = int(episodes[0].action.shape[1])
        n_actions = int(self.critic.n_actions)
        state_dim = int(episodes[0].state.shape[1])
        context_dim = int(episodes[0].context.shape[1]) if episodes[0].context.ndim == 2 else 0

        batch = len(episodes)
        state = torch.zeros(batch, max_len + 1, state_dim, device=self.device)
        context = torch.zeros(batch, max_len + 1, context_dim, device=self.device)
        action = torch.zeros(batch, max_len, n_agents, dtype=torch.long, device=self.device)
        reward = torch.zeros(batch, max_len, device=self.device)
        filled = torch.zeros(batch, max_len, device=self.device)
        # 1.0 means "no bootstrap", i.e. the episode ended in a real terminal.
        no_bootstrap = torch.ones(batch, device=self.device)
        for i, episode in enumerate(episodes):
            length = episode.length
            state[i, : length + 1] = torch.from_numpy(
                np.asarray(episode.state, dtype=np.float32)
            ).to(self.device)
            if context_dim:
                context[i, : length + 1] = torch.from_numpy(
                    np.asarray(episode.context, dtype=np.float32)
                ).to(self.device)
            action[i, :length] = torch.from_numpy(
                np.asarray(episode.action, dtype=np.int64)
            ).to(self.device)
            reward[i, :length] = torch.from_numpy(
                np.asarray(episode.reward, dtype=np.float32)
            ).to(self.device)
            filled[i, :length] = 1.0
            no_bootstrap[i] = 0.0 if episode.terminated else 1.0
        return {
            "state": state,
            "context": context,
            "action": action,
            "reward": reward,
            "filled": filled,
            "no_bootstrap": no_bootstrap,
            "max_len": torch.tensor(max_len, device=self.device),
        }

    def _targets(
        self, packed: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Lambda-returns of the executed greedy actions."""
        max_len = int(packed["max_len"].item())
        state = packed["state"]
        context = packed["context"]
        action = packed["action"]
        reward = packed["reward"]
        filled = packed["filled"]
        no_bootstrap = packed["no_bootstrap"]

        onehot = F.one_hot(action, self.critic.n_actions).float()
        batch = state.shape[0]
        state_dim = state.shape[2]
        context_dim = context.shape[2]
        with torch.no_grad():
            q_exec = self.target(
                state[:, :max_len].reshape(-1, state_dim),
                onehot.reshape(-1, self.critic.n_agents, self.critic.n_actions),
                context[:, :max_len].reshape(-1, context_dim)
                if self.critic.context_dim
                else None,
            ).reshape(batch, max_len)
            final_onehot = F.one_hot(action[:, max_len - 1], self.critic.n_actions).float()
            q_final = self.target(
                state[:, max_len],
                final_onehot,
                context[:, max_len] if self.critic.context_dim else None,
            )

        ret = torch.zeros_like(reward)
        ret[:, max_len - 1] = reward[:, max_len - 1] + self.gamma * no_bootstrap * q_final
        for t in range(max_len - 2, -1, -1):
            ret[:, t] = reward[:, t] + self.gamma * (
                (1.0 - self.td_lambda) * q_exec[:, t + 1] + self.td_lambda * ret[:, t + 1]
            )
        return ret * filled

    def train_on_episodes(
        self,
        episodes: Sequence[CriticEpisode],
        *,
        epochs: int = 1,
        batch_size: int = 32,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, float]:
        """Run ``epochs`` passes of gradient updates over ``episodes``."""
        if not episodes:
            return {"critic/steps": 0.0}
        rng = rng if rng is not None else np.random.default_rng()
        order = np.arange(len(episodes))
        last: Dict[str, float] = {}
        for _ in range(max(1, int(epochs))):
            rng.shuffle(order)
            for start in range(0, len(order), max(1, int(batch_size))):
                chunk = [episodes[int(i)] for i in order[start : start + int(batch_size)]]
                packed = self._pack(chunk)
                max_len = int(packed["max_len"].item())
                onehot = F.one_hot(packed["action"], self.critic.n_actions).float()
                batch = packed["state"].shape[0]
                q = self.critic(
                    packed["state"][:, :max_len].reshape(-1, packed["state"].shape[2]),
                    onehot.reshape(-1, self.critic.n_agents, self.critic.n_actions),
                    packed["context"][:, :max_len].reshape(-1, packed["context"].shape[2])
                    if self.critic.context_dim
                    else None,
                ).reshape(batch, max_len)
                target = self._targets(packed)
                filled = packed["filled"]
                err = (q - target) ** 2
                loss = (err * filled).sum() / filled.sum().clamp(min=1.0)

                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = torch.tensor(0.0, device=self.device)
                if self.grad_norm_clip > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.critic.parameters(), self.grad_norm_clip
                    )
                self.optimizer.step()

                self.step += 1
                if self.step % self.target_update_interval == 0:
                    self.target.load_state_dict(self.critic.state_dict())
                last = {
                    "critic/loss": float(loss.detach().item()),
                    "critic/grad_norm": float(grad_norm.detach().item()),
                    "critic/steps": float(self.step),
                }
        return last

    def save(self, path: str) -> str:
        torch.save(
            {
                "critic": self.critic.state_dict(),
                "target": self.target.state_dict(),
                "step": self.step,
            },
            path,
        )
        return path
