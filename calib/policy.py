"""Two-track rollout policy: the online team (kappa / mu) and the frozen
offline prior (p) are unrolled on the *same* executed trajectory.

Why both tracks share the executed actions
-------------------------------------------
The calibration compares the old preference under different teammate
conditions.  For that comparison to be a controlled experiment, the history
that reaches the intervention step has to be the same for every condition;
otherwise a difference between conditions would be confounded with a
difference in *where* the episode happened to be.

Both tracks therefore consume the same executed joint actions.  They differ
only in which network processes that history, so the online track holds the
representation of the current team and the offline track holds the
representation the frozen prior would have of the same history.  The
pre-intervention history distribution is then identical across conditions,
and the teammate condition can be assigned at random *after* the history is
drawn -- which is exactly what makes the assignment a valid experiment.

The offline track is a shadow of the *actual* trajectory, not a separate
offline rollout: feeding the prior its own actions would give the two
conditions different histories and break the pairing.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


class DualTrackPolicy:
    """Computes the online and the offline greedy action for every agent.

    The policy never chooses by itself which source an agent uses; the caller
    decides per agent and per step (see :mod:`calib.intervention`).
    """

    def __init__(
        self,
        learner,
        offline_net,
        *,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        if offline_net is None:
            raise ValueError("DualTrackPolicy needs a frozen offline network")
        self.learner = learner
        self.offline_net = offline_net
        self.n_agents = int(learner.n_agents)
        self.n_actions = int(learner.n_actions)
        self.device = learner.device
        self.add_agent_id = bool(getattr(learner, "add_agent_id_to_obs", True))
        self.rng = rng if rng is not None else np.random.default_rng()

    # ------------------------------------------------------------------
    # episode state
    # ------------------------------------------------------------------
    def new_episode_state(self) -> Dict[str, Any]:
        device = self.device
        return {
            "online_rnn": {
                f"agent_{i}": self.learner.q_network.initial_state(1, device)
                for i in range(self.n_agents)
            },
            "offline_rnn": {
                f"agent_{i}": self.offline_net.initial_state(1, device)
                for i in range(self.n_agents)
            },
            "online_last": {},
            "offline_last": {},
        }

    # ------------------------------------------------------------------
    # forward passes
    # ------------------------------------------------------------------
    def _agent_input(
        self, observation: np.ndarray, last_action: Optional[int], agent_index: int
    ) -> torch.Tensor:
        pieces = [torch.from_numpy(np.asarray(observation)).float().to(self.device)]
        if last_action is None:
            pieces.append(torch.zeros(self.n_actions, device=self.device))
        else:
            pieces.append(
                F.one_hot(
                    torch.tensor(int(last_action), device=self.device), self.n_actions
                ).float()
            )
        if self.add_agent_id:
            pieces.append(
                F.one_hot(
                    torch.tensor(agent_index, device=self.device), self.n_agents
                ).float()
            )
        return torch.cat(pieces, dim=-1).unsqueeze(0)

    def _legal_mask(self, legals: Optional[Dict[str, np.ndarray]], agent: str) -> torch.Tensor:
        if legals is None or agent not in legals:
            return torch.ones(self.n_actions, dtype=torch.bool, device=self.device)
        return torch.from_numpy(np.asarray(legals[agent])).bool().to(self.device)

    def _forward_track(
        self,
        net,
        rnn: Dict[str, torch.Tensor],
        last: Dict[str, int],
        observations: Dict[str, np.ndarray],
        legals: Optional[Dict[str, np.ndarray]],
    ) -> Dict[str, torch.Tensor]:
        """Masked Q values per agent; advances the track's hidden state."""
        qs: Dict[str, torch.Tensor] = {}
        for index, agent in enumerate(sorted(observations.keys())):
            legal = self._legal_mask(legals, agent)
            usable = legal if bool(legal.any()) else torch.ones_like(legal)
            inputs = self._agent_input(observations[agent], last.get(agent), index)
            with torch.inference_mode():
                q, rnn[agent] = net(inputs, rnn.get(agent))
            qs[agent] = q.reshape(-1).masked_fill(~usable, -1e9)
        return qs

    def context(self, state: Dict[str, Any]) -> np.ndarray:
        """History context of the online track *before* the current decision.

        This is the hidden state that the online team uses to pick its action
        at this step, i.e. the representation of the history up to the
        previous step.  It is the ``h`` of ``x = (t, s, h)``.
        """
        agents = sorted(self._online_rnn_agents(state))
        pieces = [
            state["online_rnn"][agent].reshape(-1).detach().cpu().numpy()
            for agent in agents
        ]
        return np.concatenate(pieces).astype(np.float32)

    @staticmethod
    def _online_rnn_agents(state: Dict[str, Any]) -> List[str]:
        return list(state["online_rnn"].keys())

    def candidate_actions(
        self,
        state: Dict[str, Any],
        observations: Dict[str, np.ndarray],
        legals: Optional[Dict[str, np.ndarray]],
    ) -> Tuple[Dict[str, int], Dict[str, int]]:
        """Greedy actions of both tracks and the history context.

        Both hidden states are advanced by this call, so it must be made
        exactly once per environment step.
        """
        context = self.context(state)
        q_on = self._forward_track(
            self.learner.q_network,
            state["online_rnn"],
            state["online_last"],
            observations,
            legals,
        )
        q_off = self._forward_track(
            self.offline_net,
            state["offline_rnn"],
            state["offline_last"],
            observations,
            legals,
        )
        on = {agent: int(torch.argmax(q).item()) for agent, q in q_on.items()}
        off = {agent: int(torch.argmax(q).item()) for agent, q in q_off.items()}
        state["context"] = context
        return on, off

    def commit(self, state: Dict[str, Any], actions: Dict[str, int]) -> None:
        """Both tracks record the executed action, so their histories agree."""
        for agent, action in actions.items():
            state["online_last"][agent] = int(action)
            state["offline_last"][agent] = int(action)

    def final_state_row(
        self,
        state: Dict[str, Any],
        observations: Dict[str, np.ndarray],
        legals: Optional[Dict[str, np.ndarray]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """State and context of the row *after* the last action.

        One extra forward pass at the final observation yields the bootstrap
        context ``h_T`` and kappa's action there, which the TD(lambda) target
        needs when the episode was cut by the step limit.
        """
        context = self.context(state)
        q_on = self._forward_track(
            self.learner.q_network,
            state["online_rnn"],
            state["online_last"],
            observations,
            legals,
        )
        action = {agent: int(torch.argmax(q).item()) for agent, q in q_on.items()}
        self.commit(state, action)
        return context, np.asarray([action[a] for a in sorted(action)], dtype=np.int64)

    # ------------------------------------------------------------------
    # action sources
    # ------------------------------------------------------------------
    def sample_mixture(
        self,
        online_actions: Dict[str, int],
        offline_actions: Dict[str, int],
        lam: float,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, int]:
        """Sample from ``m_i^lambda = (1 - lambda) mu_i + lambda p_i``.

        The weight is shared by the whole team but every agent draws its own
        coin, so ``lambda = 0.5`` produces mixed old/new joint actions.
        """
        rng = rng if rng is not None else self.rng
        lam = float(lam)
        out: Dict[str, int] = {}
        for agent, online_action in online_actions.items():
            offline_action = offline_actions[agent]
            if lam <= 0.0:
                out[agent] = int(online_action)
            elif lam >= 1.0:
                out[agent] = int(offline_action)
            elif offline_action == online_action:
                out[agent] = int(online_action)
            else:
                out[agent] = int(offline_action if rng.random() < lam else online_action)
        return out


class MixtureRolloutPolicy:
    """Drives the standard rollout machinery with the reuse weight.

    Every agent independently samples from ``m_i^lambda = (1 - lambda) mu_i +
    lambda p_i``; the weight itself is shared by the whole team.  The
    interface matches ``qmix.policy.EvalPolicyMixin.select_actions_eval`` so
    the policy can be handed to ``training.rollout.collect_parallel``.
    """

    def __init__(
        self,
        learner,
        offline_net,
        *,
        lam: float,
        rng: Optional[np.random.Generator] = None,
        explore_eps: float = 0.0,
    ) -> None:
        self.policy = DualTrackPolicy(learner, offline_net, rng=rng)
        self.learner = learner
        self.offline_net = offline_net
        self.lam = float(lam)
        self.explore_eps = float(explore_eps)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.n_actions = int(learner.n_actions)
        self.n_agents = int(learner.n_agents)

    def new_episode_state(self) -> Dict[str, Any]:
        return self.policy.new_episode_state()

    def select_actions_eval(
        self,
        observations: Dict[str, np.ndarray],
        legals: Optional[Dict[str, np.ndarray]],
        eps: float,
        state: Optional[Dict[str, Any]] = None,
        trace: Optional[Dict[str, Any]] = None,
        env_state=None,
    ) -> Dict[str, int]:
        del env_state
        if state is None:
            raise ValueError("mixture rollout needs an episode state")
        online_actions, offline_actions = self.policy.candidate_actions(
            state, observations, legals
        )
        actions = self.policy.sample_mixture(
            online_actions, offline_actions, self.lam, self.rng
        )
        explored: List[bool] = []
        eps_dec = 0.0 if eps <= 0.0 else eps / self.n_agents
        for agent in sorted(actions.keys()):
            if eps_dec > 0.0 and float(self.rng.random()) < eps_dec:
                mask = self.policy._legal_mask(legals, agent)
                legal_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                if legal_idx.numel():
                    pick = int(self.rng.integers(legal_idx.numel()))
                    actions[agent] = int(legal_idx[pick].item())
                    explored.append(True)
                    continue
            explored.append(False)
        self.policy.commit(state, actions)
        state["explored"] = explored
        if trace is not None:
            trace["reuse_lambda"] = self.lam
        return actions

    def stats(self, *, reset: bool = False) -> Dict[str, float]:
        return {"calib/lambda": self.lam}

    def __getattr__(self, name: str):
        return getattr(self.learner, name)
