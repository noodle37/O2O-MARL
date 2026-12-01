"""Several frozen agent networks used side by side inside one episode.

The experiment puts two or three different policies in the same episode at the
same time (the teammates follow one policy, the measured agent may follow
another).  Each network therefore needs its own recurrent state, and each of
them has to be advanced exactly once per environment step: advancing a network
twice in one step would move its hidden state two steps forward.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from qmix.networks import MarlcRNN


def load_agent_net(
    path: str,
    n_agents: int,
    n_actions: int,
    obs_dim: int,
    hidden_dim: Optional[int] = None,
    add_agent_id: bool = True,
    device: Optional[torch.device] = None,
) -> MarlcRNN:
    """Load the agent network of a QMIX checkpoint and freeze it.

    ``hidden_dim`` is taken from the checkpoint when it is not given.
    """
    device = device or torch.device("cpu")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["q_network"]
    in_dim = int(state["fc1.weight"].shape[1])
    out_dim = int(state["fc2.weight"].shape[0])
    if hidden_dim is None:
        hidden_dim = int(state["fc1.weight"].shape[0])
    expected = obs_dim + n_actions + (n_agents if add_agent_id else 0)
    if out_dim != n_actions or in_dim != expected:
        raise RuntimeError(
            f"{path}: network expects input {in_dim} / output {out_dim}, "
            f"the map gives observation {obs_dim} / actions {n_actions} / agents {n_agents}"
        )
    net = MarlcRNN(in_dim, hidden_dim, n_actions)
    net.load_state_dict(state)
    net.to(device)
    net.eval()
    for param in net.parameters():
        param.requires_grad_(False)
    return net


class PolicyBank:
    """Holds one agent network per policy and evaluates them together.

    ``nets`` maps a name to a network.  The names are used later to say which
    agent plays which policy.
    """

    def __init__(
        self,
        nets: Dict[str, MarlcRNN],
        n_agents: int,
        n_actions: int,
        add_agent_id: bool,
        device: torch.device,
    ) -> None:
        self.nets = nets
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.add_agent_id = bool(add_agent_id)
        self.device = device
        self.names: List[str] = [f"agent_{i}" for i in range(self.n_agents)]

    def new_state(self) -> Dict[str, Dict]:
        """A fresh recurrent state for one episode."""
        return {
            "hidden": {
                key: {
                    agent: net.initial_state(1, self.device) for agent in self.names
                }
                for key, net in self.nets.items()
            },
            "last": {key: {} for key in self.nets},
        }

    def _inputs(
        self, state: Dict[str, Dict], key: str, observations: Dict[str, np.ndarray]
    ) -> torch.Tensor:
        """The network input for every agent at this step.

        The input is the observation, the one-hot of the action the agent last
        executed, and the one-hot of the agent's own index.  This is the same
        construction the learner uses, so the greedy actions taken here are the
        actions the trained policy would take.
        """
        rows = []
        for i, agent in enumerate(self.names):
            obs = torch.from_numpy(
                np.asarray(observations[agent], dtype=np.float32)
            ).to(self.device)
            last_idx = state["last"][key].get(agent)
            if last_idx is None:
                last_oh = torch.zeros(self.n_actions, device=self.device)
            else:
                last_oh = F.one_hot(
                    torch.tensor(int(last_idx), device=self.device), self.n_actions
                ).float()
            pieces = [obs, last_oh]
            if self.add_agent_id:
                pieces.append(
                    F.one_hot(
                        torch.tensor(i, device=self.device), self.n_agents
                    ).float()
                )
            rows.append(torch.cat(pieces, dim=-1))
        return torch.stack(rows, dim=0)

    def forward(
        self, state: Dict[str, Dict], key: str, observations: Dict[str, np.ndarray]
    ) -> torch.Tensor:
        """Q values of one policy, shape [n_agents, n_actions].  Advances its state."""
        net = self.nets[key]
        obs_in = self._inputs(state, key, observations)
        hidden = state["hidden"][key]
        stacked = torch.cat(
            [hidden[agent] for agent in self.names], dim=1
        )  # [1, n_agents, hidden_dim]
        q, new_hidden = net(obs_in, stacked)
        for i, agent in enumerate(self.names):
            hidden[agent] = new_hidden[:, i : i + 1, :]
        return q

    def commit(self, state: Dict[str, Dict], actions: Dict[str, int]) -> None:
        """Record the executed action as the last action of every policy."""
        for key in self.nets:
            for agent, action in actions.items():
                state["last"][key][agent] = int(action)

    def greedy_actions(
        self,
        q: torch.Tensor,
        legal: torch.Tensor,
    ) -> List[int]:
        """The best legal action of every agent, given the Q values."""
        masked = q.masked_fill(~legal, -1e9)
        return [int(a) for a in masked.argmax(dim=-1).tolist()]

    def step_greedy(
        self,
        state: Dict[str, Dict],
        observations: Dict[str, np.ndarray],
        legal: torch.Tensor,
    ) -> tuple[Dict[str, List[int]], Dict[str, torch.Tensor]]:
        """Advance every policy once and read off their greedy actions.

        Every network is advanced exactly once per environment step.  Advancing
        a network twice would move its recurrent state two steps in one
        environment step.
        """
        greeds: Dict[str, List[int]] = {}
        qs: Dict[str, torch.Tensor] = {}
        for key in self.nets:
            with torch.no_grad():
                q = self.forward(state, key, observations)
            qs[key] = q
            greeds[key] = self.greedy_actions(q, legal)
        return greeds, qs


def legal_tensor(
    legals: Dict[str, np.ndarray],
    names: Sequence[str],
    n_actions: int,
    device: torch.device,
) -> torch.Tensor:
    """The legal-action masks of every agent as one bool tensor."""
    rows = []
    for agent in names:
        row = np.asarray(legals[agent]).astype(bool)
        if row.shape != (n_actions,):
            raise RuntimeError(f"legal mask for {agent} has shape {row.shape}")
        rows.append(torch.from_numpy(row))
    return torch.stack(rows, dim=0).to(device)
