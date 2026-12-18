# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Epsilon-greedy action selection during environment rollouts."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from qmix.joint_explore import (
    BoundaryExploreSettings,
    DATop2Settings,
    JointExploreSettings,
    boltzmann_sample,
    boundary_action_support,
    boundary_teacher_inverse_probs,
    build_joint_candidates,
    exclude_greedy_action,
    joint_scores,
    matched_count_sample,
    state_independent_count_sample,
)
from qmix.prior_mix import (
    masked_softmax,
    normalised_entropy,
    normalised_js,
    sample_action,
)



class PairingStats:
    """Windowed counts of the pairing exploration.

    report() returns the sums recorded since the previous call and clears the
    accumulator, so the online loop writes one row per evaluation.
    """

    def __init__(self) -> None:
        self._sums: Dict[str, float] = {}

    def record(self, **values: float) -> None:
        for key, value in values.items():
            self._sums[key] = self._sums.get(key, 0.0) + float(value)

    def report(self) -> Dict[str, float]:
        if not self._sums:
            return {}
        out = {f"explore/pairing_{key}": value for key, value in self._sums.items()}
        self._sums = {}
        return out


def _pairing_select_actions(  # noqa: C901 - one pass over the agents, as in the uniform path
    host,
    observations: Dict[str, np.ndarray],
    legals: Dict[str, np.ndarray],
    eps: float,
    state: Optional[Dict[str, Any]],
    trace: Optional[Dict[str, Any]],
    env_state,
) -> Dict[str, int]:
    """Pairing exploration driven by the frozen offline rule.

    Every `pairing_interval` steps the rule is asked whether it can predict a
    pairing for the two configured agents.  When it can, those two agents
    execute one cell of the predicted diagonal; `pairing_shuffle` executes a
    cell of the other diagonal instead, which keeps the per-agent candidate
    actions identical and changes only how the two actions are combined.  All
    other agents keep the independent epsilon/N rule, and so does the whole
    team on the steps where the rule abstains.
    """
    rule = getattr(host, "pairing_rule", None)
    if rule is None:
        raise RuntimeError("pairing exploration needs pairing_rule on the learner")
    agent_i, agent_j = getattr(host, "pairing_agents", (0, 1))
    interval = max(1, int(getattr(host, "pairing_interval", 10)))
    mode = str(getattr(host, "explore_mode", "pairing"))
    stats = getattr(host, "pairing_stats", None)

    if state is None:
        rnn_state = host.eval_rnn
        last_actions = host.eval_last_actions
    else:
        rnn_state = state["rnn"]
        last_actions = state["last"]

    agents = sorted(observations.keys())
    legal_rows: Dict[str, torch.Tensor] = {}
    greedy: Dict[str, int] = {}
    chosen_q: List[float] = []
    for i, agent in enumerate(agents):
        obs = torch.from_numpy(observations[agent]).float().to(host.device)
        last_idx = last_actions.get(agent)
        if last_idx is None:
            last_oh = torch.zeros(host.n_actions, device=host.device)
        else:
            last_oh = F.one_hot(
                torch.tensor(int(last_idx), device=host.device), host.n_actions
            ).float()
        pieces = [obs, last_oh]
        if host.add_agent_id_to_obs:
            pieces.append(
                F.one_hot(torch.tensor(i, device=host.device), host.n_agents).float()
            )
        obs_in = torch.cat(pieces, dim=-1).unsqueeze(0)
        q, rnn_state[agent] = host.q_network(obs_in, rnn_state.get(agent))
        legal = torch.from_numpy(legals[agent]).bool().to(host.device)
        q_masked = q[0].masked_fill(~legal, -1e9)
        legal_rows[agent] = legal
        greedy[agent] = int(q_masked.argmax().item())
        chosen_q.append(float(q_masked[greedy[agent]].item()))

    step = 0 if state is None else int(state.get("pairing_step", 0))
    if state is not None:
        state["pairing_step"] = step + 1

    pairing_actions: Optional[Dict[str, int]] = None
    checked = 0.0
    if env_state is not None and step % interval == 0:
        checked = 1.0
        legal_matrix = np.stack([np.asarray(legals[a], dtype=bool) for a in agents])
        prediction = rule.predict(
            np.asarray(env_state, dtype=np.float32), legal_matrix, agent_i, agent_j
        )
        if not prediction.abstain:
            cells = prediction.cells()
            diagonal = prediction.predicted
            if mode == "pairing_shuffle":
                diagonal = "s2" if diagonal == "s1" else "s1"
            first = cells[f"{diagonal}_first"]
            second = cells[f"{diagonal}_second"]
            cell = first if np.random.rand() < 0.5 else second
            pairing_actions = {
                agents[agent_i]: int(cell[0]),
                agents[agent_j]: int(cell[1]),
            }

    epsilon_dec = 0.0 if eps <= 0.0 else eps / host.n_agents
    actions: Dict[str, int] = {}
    explored_flags: List[bool] = []
    n_changed = 0
    for agent in agents:
        if pairing_actions is not None and agent in pairing_actions:
            action = pairing_actions[agent]
            explore_here = True
            n_changed += int(action != greedy[agent])
        else:
            explore_here = bool(np.random.rand() < epsilon_dec)
            if explore_here:
                legal_idx = torch.nonzero(legal_rows[agent], as_tuple=False).squeeze(-1)
                if legal_idx.numel():
                    action = int(legal_idx[torch.randint(legal_idx.numel(), (1,))].item())
                else:
                    action = 0
            else:
                action = greedy[agent]
        explored_flags.append(bool(explore_here))
        last_actions[agent] = action
        actions[agent] = action

    if stats is not None:
        stats.record(
            steps=1.0,
            checks=checked,
            triggers=1.0 if pairing_actions is not None else 0.0,
            n_changed=float(n_changed) if pairing_actions is not None else 0.0,
            changed_0=1.0 if pairing_actions is not None and n_changed == 0 else 0.0,
            changed_1=1.0 if pairing_actions is not None and n_changed == 1 else 0.0,
            changed_2=1.0 if pairing_actions is not None and n_changed == 2 else 0.0,
            independent_explores=float(
                sum(1 for flag in explored_flags if flag)
                - (2 if pairing_actions is not None else 0)
            ),
        )
    if trace is not None:
        trace["chosen_q"] = chosen_q
        trace["n_disagree"] = 0
        trace["n_agents"] = len(agents)
    if state is not None:
        state["explored"] = explored_flags
    return actions


class EvalPolicyMixin:
    """Requires host: n_agents, n_actions, add_agent_id_to_obs, device, q_network."""

    @staticmethod
    def linear_epsilon(t_env: int, eps_start: float, eps_min: float, decay_steps: int) -> float:
        """Linear decay eps_start -> eps_min over decay_steps, clamped at eps_min."""
        if decay_steps <= 0 or t_env >= decay_steps:
            return eps_min
        return eps_start + (eps_min - eps_start) * (t_env / decay_steps)


    def new_episode_state(self) -> Dict[str, Any]:
        state = {
            "rnn": {
                f"agent_{i}": self.q_network.initial_state(1, self.device)
                for i in range(self.n_agents)
            },
            "last": {},
        }
        # The frozen offline prior may drive a subset of the agents (the
        # "cooperative team" ablation), so it needs its own hidden state.
        offline_net = getattr(self, "offline_q_network", None)
        if offline_net is not None:
            state["offline_rnn"] = {
                f"agent_{i}": offline_net.initial_state(1, self.device)
                for i in range(self.n_agents)
            }
        return state

    def reset_eval_hidden(self) -> None:
        state = self.new_episode_state()
        self.eval_rnn = state["rnn"]
        self.eval_last_actions = state["last"]
        self.eval_offline_rnn = None
        self.eval_offline_last_actions = None
        # Hidden state of the frozen offline prior when it drives a subset of
        # the agents.  It is kept apart from ``eval_offline_rnn`` so that the
        # offline diagnostics below can unroll the prior a second time.
        self.eval_frozen_rnn = None
        offline_net = getattr(self, "offline_q_network", None)
        if offline_net is not None:
            self.eval_offline_rnn = {
                f"agent_{i}": offline_net.initial_state(1, self.device)
                for i in range(self.n_agents)
            }
            self.eval_offline_last_actions = {}
            self.eval_frozen_rnn = {
                f"agent_{i}": offline_net.initial_state(1, self.device)
                for i in range(self.n_agents)
            }

    def select_actions_eval(
        self,
        observations: Dict[str, np.ndarray],
        legals: Dict[str, np.ndarray],
        eps: float,
        state: Optional[Dict[str, Any]] = None,
        trace: Optional[Dict[str, Any]] = None,
        env_state=None,
    ) -> Dict[str, int]:
        explore_mode = str(getattr(self, "explore_mode", "uniform"))
        if eps > 0.0 and explore_mode in ("pairing", "pairing_shuffle"):
            return _pairing_select_actions(
                self, observations, legals, eps, state, trace, env_state
            )
        if eps > 0.0 and explore_mode == "joint":
            return self._select_actions_joint(
                observations, legals, eps, state, trace, env_state
            )
        if eps > 0.0 and explore_mode == "boundary_joint":
            return self._select_actions_boundary(
                observations, legals, eps, state, trace, env_state
            )
        if eps > 0.0 and explore_mode == "da_indep_top2":
            return self._select_actions_da_top2(
                observations, legals, eps, state, trace
            )
        del env_state
        # The evaluation rollouts run with eps=0 and must stay a pure argmax
        # over the trained policy, so the prior-mix path is only taken when the
        # run is actually exploring.
        if eps > 0.0 and explore_mode == "prior_mix":
            return self._select_actions_prior_mix(
                observations, legals, eps, state, trace
            )
        if state is None:
            rnn_state = self.eval_rnn
            last_actions = self.eval_last_actions
            offline_rnn_state = getattr(self, "eval_frozen_rnn", None)
        else:
            rnn_state = state["rnn"]
            last_actions = state["last"]
            offline_rnn_state = state.get("offline_rnn")
        # Default: decentralized ε/N (each agent explores with probability ε/N).
        # With independent_eps (the "no SE" ablation), each agent independently
        # explores with probability ε, without dividing by the number of agents.
        if eps <= 0.0:
            epsilon_dec = 0.0
        elif bool(getattr(self, "independent_eps", False)):
            epsilon_dec = eps
        else:
            epsilon_dec = eps / self.n_agents
        # Sequential exploration (OVMSE paper style): at each step exactly one
        # agent explores with the scheduled epsilon, all others act greedily.
        # With eps <= 0 this degenerates to the plain greedy policy.
        sequential = bool(getattr(self, "sequential_explore", False)) and eps > 0.0
        explorer = int(np.random.randint(self.n_agents)) if sequential else -1
        # Teammate-cooperation condition: the listed agents keep playing the
        # frozen offline prior instead of the online policy, so the offline
        # joint action no longer describes the team that is being trained.
        frozen_agents = getattr(self, "coop_frozen_set", frozenset())
        offline_net = getattr(self, "offline_q_network", None)
        use_frozen = bool(frozen_agents) and offline_net is not None and offline_rnn_state is not None
        actions = {}
        chosen_q: List[float] = []
        offline_chosen_q: List[float] = []
        explored_flags: List[bool] = []
        agents_triggered = 0
        agents_changed = 0
        entropy_sum = 0.0
        n_disagree = 0
        score_offline = (
            trace is not None
            and state is None
            and getattr(self, "offline_q_network", None) is not None
            and getattr(self, "eval_offline_rnn", None) is not None
        )
        for i, agent in enumerate(sorted(observations.keys())):
            obs = torch.from_numpy(observations[agent]).float().to(self.device)
            last_idx = last_actions.get(agent)
            if last_idx is None:
                last_oh = torch.zeros(self.n_actions, device=self.device)
            else:
                last_oh = F.one_hot(
                    torch.tensor(int(last_idx), device=self.device), self.n_actions
                ).float()
            pieces = [obs, last_oh]
            if self.add_agent_id_to_obs:
                pieces.append(F.one_hot(torch.tensor(i, device=self.device), self.n_agents).float())
            obs_in = torch.cat(pieces, dim=-1).unsqueeze(0)
            q, rnn_state[agent] = self.q_network(obs_in, rnn_state.get(agent))
            legal = torch.from_numpy(legals[agent]).bool().to(self.device)
            q = q[0].masked_fill(~legal, -1e9)
            greedy = int(torch.argmax(q).item())
            if sequential:
                explore_here = i == explorer and np.random.rand() < eps
            else:
                explore_here = np.random.rand() < epsilon_dec
            n_options = 0
            if use_frozen and i in frozen_agents:
                # The agent keeps playing the frozen offline prior.  The
                # exploration rate is unchanged, so the noise level of the team
                # matches the cooperative condition.
                with torch.no_grad():
                    q_frozen, offline_rnn_state[agent] = offline_net(
                        obs_in, offline_rnn_state.get(agent)
                    )
                    q_frozen = q_frozen[0].masked_fill(~legal, -1e9)
                if explore_here:
                    legal_idx = torch.nonzero(legal, as_tuple=False).squeeze(-1)
                    a = int(legal_idx[torch.randint(legal_idx.numel(), (1,))].item())
                    n_options = int(legal_idx.numel())
                else:
                    a = int(torch.argmax(q_frozen).item())
            elif explore_here:
                a, n_options = self._sample_explore_action(q, legal)
            else:
                a = greedy
            if explore_here:
                agents_triggered += 1
                agents_changed += int(a != greedy)
                entropy_sum += float(np.log(max(n_options, 1)))
            explored_flags.append(bool(explore_here))
            last_actions[agent] = a
            actions[agent] = a
            if trace is not None:
                chosen_q.append(float(q[a].item()))
                if score_offline:
                    off_q, off_a = self._offline_q_and_greedy(
                        agent, i, observations[agent], legal, a
                    )
                    offline_chosen_q.append(off_q)
                    n_disagree += int(off_a != a)
        if trace is not None:
            trace["chosen_q"] = chosen_q
            trace["n_disagree"] = n_disagree
            trace["n_agents"] = len(chosen_q)
            if score_offline:
                trace["offline_chosen_q"] = offline_chosen_q
        if state is not None:
            # Consumed by collect_parallel; marks steps whose online action was
            # exploratory so ROAD can keep them out of Delta_on.
            state["explored"] = explored_flags
        stats = getattr(self, "agent_explore_stats", None)
        if stats is not None and eps > 0.0:
            # The evaluation rollouts run with eps = 0, so they are not part of
            # the exploration statistics.
            stats.record(
                steps=1.0,
                triggered=1.0 if agents_triggered > 0 else 0.0,
                deviated=1.0 if agents_changed > 0 else 0.0,
                n_changed=float(agents_changed),
                entropy=entropy_sum,
                agents_triggered=float(agents_triggered),
                candidates=0.0,
                qtot_spread=0.0,
                uncertainty=0.0,
                fallback=0.0,
            )
        return actions

    def _sample_explore_action(
        self, q: torch.Tensor, legal: torch.Tensor
    ) -> Tuple[int, int]:
        """Draw the exploratory action of one agent.

        With explore_top_k = 0 the draw is uniform over the legal actions,
        which is the original per-agent eps/N rule.  With explore_top_k = k the
        draw is uniform over the k legal actions with the highest Q value, so
        the agent explores only inside its own top-k list and never leaves the
        actions the online policy ranks first.  The returned pair is the
        action and the number of actions the draw was uniform over.
        """
        legal_idx = torch.nonzero(legal, as_tuple=False).squeeze(-1)
        top_k = int(getattr(self, "explore_top_k", 0))
        if top_k > 0 and int(legal_idx.numel()) > top_k:
            best = torch.topk(q[legal_idx], top_k).indices
            legal_idx = legal_idx[best]
        exclude_greedy = bool(getattr(self, "explore_exclude_greedy", False))
        if exclude_greedy and int(legal_idx.numel()) > 1:
            greedy_local = int(torch.argmax(q[legal_idx]).item())
            greedy_action = legal_idx[greedy_local]
            keep = legal_idx[legal_idx != greedy_action]
            if int(keep.numel()) > 0:
                legal_idx = keep
        action = int(legal_idx[torch.randint(legal_idx.numel(), (1,))].item())
        return action, int(legal_idx.numel())

    def _select_actions_da_top2(
        self,
        observations: Dict[str, np.ndarray],
        legals: Dict[str, np.ndarray],
        eps: float,
        state: Optional[Dict[str, Any]],
        trace: Optional[Dict[str, Any]],
    ) -> Dict[str, int]:
        """Decision-aware independent Top-2 exploration.

        Each agent independently decides whether to deviate with probability
        p_i = eps * g_i / sum_j g_j, where g_i = (u_i + floor) ** gamma and u_i
        is the local decision ambiguity (normalised entropy of the legal-action
        softmax over online Q_i, or exp(-margin / temp)).  Because the g_i are
        normalised by their sum over eligible agents, the expected number of
        triggered agents per step stays eps.  A triggered agent plays its
        second-highest-Q legal action; every other agent plays the greedy one.
        """
        settings = getattr(self, "da_top2_settings", None)
        if not isinstance(settings, DATop2Settings):
            raise RuntimeError(
                "da_indep_top2 exploration needs da_top2_settings on the learner"
            )
        if bool(getattr(self, "sequential_explore", False)):
            raise RuntimeError(
                "da_indep_top2 exploration cannot be combined with "
                "sequential_explore"
            )
        stats = getattr(self, "da_top2_stats", None)
        if state is None:
            rnn_state = self.eval_rnn
            last_actions = self.eval_last_actions
        else:
            rnn_state = state["rnn"]
            last_actions = state["last"]
        agents = sorted(observations.keys())
        n_agents = len(agents)
        q_rows: List[torch.Tensor] = []
        greedy_list: List[int] = []
        second_list: List[int] = []
        u_list: List[float] = []
        eligible: List[int] = []
        with torch.no_grad():
            for i, agent in enumerate(agents):
                obs = torch.from_numpy(observations[agent]).float().to(self.device)
                last_idx = last_actions.get(agent)
                if last_idx is None:
                    last_oh = torch.zeros(self.n_actions, device=self.device)
                else:
                    last_oh = F.one_hot(
                        torch.tensor(int(last_idx), device=self.device),
                        self.n_actions,
                    ).float()
                pieces = [obs, last_oh]
                if self.add_agent_id_to_obs:
                    pieces.append(
                        F.one_hot(
                            torch.tensor(i, device=self.device), self.n_agents
                        ).float()
                    )
                obs_in = torch.cat(pieces, dim=-1).unsqueeze(0)
                q, rnn_state[agent] = self.q_network(obs_in, rnn_state.get(agent))
                legal = torch.from_numpy(legals[agent]).bool().to(self.device)
                q_masked = q[0].masked_fill(~legal, -1e9)
                greedy = int(q_masked.argmax().item())
                legal_idx = torch.nonzero(legal, as_tuple=False).squeeze(-1)
                n_legal = int(legal_idx.numel())
                other = legal_idx[legal_idx != greedy]
                if n_legal >= 2 and int(other.numel()) > 0:
                    second = int(
                        other[
                            torch.argmax(q_masked.index_select(0, other))
                        ].item()
                    )
                    if settings.metric == "norm_entropy":
                        legal_q = q_masked.index_select(0, legal_idx)
                        probs = F.softmax(
                            legal_q.float() / settings.temperature, dim=-1
                        )
                        safe = probs.clamp_min(1e-12)
                        entropy = float((-(safe * safe.log()).sum()).item())
                        u = entropy / float(np.log(n_legal))
                    else:
                        margin = float(
                            (q_masked[greedy] - q_masked[second]).item()
                        )
                        u = float(np.exp(-margin / settings.temperature))
                    u = min(max(u, 0.0), 1.0)
                    eligible.append(i)
                else:
                    u = 0.0
                    second = greedy
                second_list.append(second)
                u_list.append(u)
                q_rows.append(q_masked)
                greedy_list.append(greedy)

            p = [0.0] * n_agents
            if eps > 0.0 and eligible:
                g = [
                    (u_list[i] + float(settings.floor))
                    ** float(settings.gamma)
                    for i in eligible
                ]
                total_g = float(sum(g)) + 1e-8
                for k, i in enumerate(eligible):
                    value = float(eps) * g[k] / total_g
                    p[i] = min(max(value, settings.p_min), settings.p_max)

            actions: Dict[str, int] = {}
            explored_flags: List[bool] = [False] * n_agents
            n_changed = 0
            for i, agent in enumerate(agents):
                triggered = bool(np.random.rand() < p[i])
                if triggered:
                    a = second_list[i]
                    explored_flags[i] = True
                else:
                    a = greedy_list[i]
                if a != greedy_list[i]:
                    n_changed += 1
                last_actions[agent] = a
                actions[agent] = a
        if state is not None:
            state["explored"] = explored_flags
        if stats is not None and eps > 0.0:
            u_valid = [u_list[i] for i in eligible]
            u_mean = float(np.mean(u_valid)) if u_valid else 0.0
            u_std = float(np.std(u_valid)) if u_valid else 0.0
            stats.record(
                triggered=1.0 if n_changed > 0 else 0.0,
                n_changed=float(n_changed),
                u_mean=u_mean,
                u_std=u_std,
                k0_frac=1.0 if n_changed == 0 else 0.0,
                k1_frac=1.0 if n_changed == 1 else 0.0,
                k2_frac=1.0 if n_changed == 2 else 0.0,
                k3p_frac=1.0 if n_changed >= 3 else 0.0,
            )
        if trace is not None:
            trace["chosen_q"] = [
                float(q_rows[i][actions[agent]].item())
                for i, agent in enumerate(agents)
            ]
            trace["n_disagree"] = 0
            trace["n_agents"] = n_agents
        return actions

    def _offline_q_and_greedy(
        self,
        agent: str,
        agent_index: int,
        observation: np.ndarray,
        legal: torch.Tensor,
        executed_action: int,
    ) -> tuple[float, int]:
        """Q and greedy action of the frozen offline net on the executed trajectory."""
        last_actions = self.eval_offline_last_actions
        last_idx = last_actions.get(agent)
        if last_idx is None:
            last_oh = torch.zeros(self.n_actions, device=self.device)
        else:
            last_oh = F.one_hot(
                torch.tensor(int(last_idx), device=self.device), self.n_actions
            ).float()
        pieces = [torch.from_numpy(observation).float().to(self.device), last_oh]
        if self.add_agent_id_to_obs:
            pieces.append(
                F.one_hot(torch.tensor(agent_index, device=self.device), self.n_agents).float()
            )
        obs_in = torch.cat(pieces, dim=-1).unsqueeze(0)
        q, self.eval_offline_rnn[agent] = self.offline_q_network(
            obs_in, self.eval_offline_rnn.get(agent)
        )
        q = q[0].masked_fill(~legal, -1e9)
        greedy = int(torch.argmax(q).item())
        last_actions[agent] = executed_action
        return float(q[executed_action].item()), greedy

    @staticmethod
    def _prior_mix_standardise(
        q: torch.Tensor, legal: torch.Tensor, mode: str
    ) -> torch.Tensor:
        """Rescale the legal action values so that the temperature is scale free.

        The per-agent Q of this codebase has a small spread across the legal
        actions, so a fixed temperature on the raw values yields an almost
        uniform policy.  The zscore mode standardises the legal values before
        the softmax, which keeps the temperature meaningful and makes it robust
        against the drift of the Q scale during training.
        """
        if mode == "none":
            return q
        if mode != "zscore":
            raise ValueError(f"unknown prior_mix_q_norm {mode!r}")
        values = q[legal]
        if values.numel() < 2:
            return q
        std = float(values.std(unbiased=False).item())
        if not std > 0.0:
            return q
        return (q - values.mean()) / std

    def _prior_mix_beta(self) -> float:
        """Current weight of the offline prior inside the exploration mixture."""
        start = float(getattr(self, "prior_mix_beta_start", 0.5))
        end = float(getattr(self, "prior_mix_beta_end", 0.0))
        horizon = max(float(getattr(self, "prior_mix_beta_horizon", 0.0)), 1.0)
        fraction = min(max(float(getattr(self, "t_env", 0)) / horizon, 0.0), 1.0)
        return start + (end - start) * fraction

    def _select_actions_prior_mix(
        self,
        observations: Dict[str, np.ndarray],
        legals: Dict[str, np.ndarray],
        eps: float,
        state: Optional[Dict[str, Any]],
        trace: Optional[Dict[str, Any]],
    ) -> Dict[str, int]:
        """Prior-guided epsilon exploration.

        The exploration rate of an agent is the scheduled epsilon divided by
        the number of agents, scaled by a gate built from the Jensen-Shannon
        divergence between the policy being trained and the frozen offline
        reference.  When an agent does explore, the action is drawn from the
        mixture of the two policies instead of uniformly over the legal
        actions.
        """
        if state is None:
            rnn_state = self.eval_rnn
            last_actions = self.eval_last_actions
            offline_rnn_state = getattr(self, "eval_frozen_rnn", None)
        else:
            rnn_state = state["rnn"]
            last_actions = state["last"]
            offline_rnn_state = state.get("offline_rnn")
        offline_net = getattr(self, "offline_q_network", None)
        if offline_net is None or offline_rnn_state is None:
            raise RuntimeError(
                "prior-mix exploration needs the frozen offline reference "
                "(offline_q_network) and its per-agent rollout state"
            )
        if bool(getattr(self, "sequential_explore", False)):
            raise RuntimeError(
                "prior-mix exploration uses the per-agent epsilon/N schedule "
                "and cannot be combined with sequential_explore"
            )
        if getattr(self, "coop_frozen_set", frozenset()):
            raise RuntimeError(
                "prior-mix exploration does not support the cooperative frozen "
                "agent condition"
            )
        epsilon_dec = eps / self.n_agents
        beta = self._prior_mix_beta()
        alpha_exp = float(getattr(self, "prior_mix_alpha_exp", 1.0))
        alpha_ref = float(getattr(self, "prior_mix_alpha_ref", 1.0))
        w_base = float(getattr(self, "prior_mix_w_base", 0.3))
        use_entropy = bool(getattr(self, "prior_mix_use_entropy", False))
        q_norm = str(getattr(self, "prior_mix_q_norm", "none"))
        gate_norm = str(getattr(self, "prior_mix_gate_normalize", "none"))
        stats = getattr(self, "prior_mix_stats", None)
        agents = sorted(observations.keys())
        prepared: List[Dict[str, Any]] = []
        for i, agent in enumerate(agents):
            obs = torch.from_numpy(observations[agent]).float().to(self.device)
            last_idx = last_actions.get(agent)
            if last_idx is None:
                last_oh = torch.zeros(self.n_actions, device=self.device)
            else:
                last_oh = F.one_hot(
                    torch.tensor(int(last_idx), device=self.device), self.n_actions
                ).float()
            pieces = [obs, last_oh]
            if self.add_agent_id_to_obs:
                pieces.append(
                    F.one_hot(torch.tensor(i, device=self.device), self.n_agents).float()
                )
            obs_in = torch.cat(pieces, dim=-1).unsqueeze(0)
            q, rnn_state[agent] = self.q_network(obs_in, rnn_state.get(agent))
            legal = torch.from_numpy(legals[agent]).bool().to(self.device)
            q_masked = q[0].masked_fill(~legal, -1e9)
            with torch.no_grad():
                q_ref, offline_rnn_state[agent] = offline_net(
                    obs_in, offline_rnn_state.get(agent)
                )
                q_ref_masked = q_ref[0].masked_fill(~legal, -1e9)
                pi_cur = masked_softmax(
                    self._prior_mix_standardise(q_masked, legal, q_norm),
                    legal,
                    alpha_exp,
                )
                pi_ref = masked_softmax(
                    self._prior_mix_standardise(q_ref_masked, legal, q_norm),
                    legal,
                    alpha_ref,
                )
                divergence = normalised_js(pi_ref, pi_cur)
                if use_entropy:
                    n_legal = legal.sum(dim=-1)
                    divergence = torch.maximum(
                        divergence, normalised_entropy(pi_cur, n_legal)
                    )
            gate = w_base + (1.0 - w_base) * float(divergence.item())
            prepared.append(
                {
                    "agent": agent,
                    "legal": legal,
                    "q_masked": q_masked,
                    "pi_cur": pi_cur,
                    "pi_ref": pi_ref,
                    "divergence": float(divergence.item()),
                    "gate": gate,
                }
            )
        # The gate redistributes the exploration budget over the agents.  With
        # the team mean normalisation the total budget stays where the epsilon
        # schedule put it, so only the allocation changes.
        if gate_norm == "team_mean" and prepared:
            mean_gate = sum(item["gate"] for item in prepared) / len(prepared)
            if mean_gate > 0.0:
                for item in prepared:
                    item["gate"] = item["gate"] / mean_gate
        elif gate_norm not in ("none", "team_mean"):
            raise ValueError(f"unknown prior_mix_gate_normalize {gate_norm!r}")
        actions: Dict[str, int] = {}
        chosen_q: List[float] = []
        explored_flags: List[bool] = []
        for item in prepared:
            agent = item["agent"]
            q_masked = item["q_masked"]
            gate = item["gate"]
            eps_i = epsilon_dec * gate
            explore_here = bool(np.random.rand() < eps_i)
            if explore_here:
                pi_exp = (1.0 - beta) * item["pi_cur"] + beta * item["pi_ref"]
                action = sample_action(pi_exp)
            else:
                action = int(torch.argmax(q_masked).item())
            explored_flags.append(bool(explore_here))
            last_actions[agent] = action
            actions[agent] = action
            chosen_q.append(float(q_masked[action].item()))
            if stats is not None:
                legal_q = q_masked[item["legal"]]
                if legal_q.numel() > 0:
                    gap = float((legal_q.max() - legal_q.mean()).item())
                else:
                    gap = 0.0
                stats.record(
                    js=item["divergence"],
                    q_gap=gap,
                    eps=eps_i,
                    explored=1.0 if explore_here else 0.0,
                    beta=beta,
                    gate=gate,
                )
        if trace is not None:
            trace["chosen_q"] = chosen_q
            trace["n_disagree"] = 0
            trace["n_agents"] = len(chosen_q)
        if state is not None:
            state["explored"] = explored_flags
        return actions

    def _select_actions_boundary(
        self,
        observations: Dict[str, np.ndarray],
        legals: Dict[str, np.ndarray],
        eps: float,
        state: Optional[Dict[str, Any]],
        trace: Optional[Dict[str, Any]],
        env_state,
    ) -> Dict[str, int]:
        """KL-support-boundary de-teacherized joint exploration (O(N)).

        With probability eps the training rollout deviates from the greedy
        joint action on a small set of agents.  The number of deviating agents
        is drawn from the preset distribution p(m), the agents are drawn
        uniformly without replacement from the agents with at least two legal
        actions, each deviating agent samples from the top-k pi_cur actions
        (with the greedy action removed) and the sampling weights are
        proportional to (1 - pi_ref)^beta.  No Q_tot scoring and no joint
        candidate enumeration are used.
        """
        del env_state
        settings = getattr(self, "boundary_settings", None)
        if not isinstance(settings, BoundaryExploreSettings):
            raise RuntimeError(
                "boundary_joint exploration needs boundary_settings on the learner"
            )
        if bool(getattr(self, "sequential_explore", False)):
            raise RuntimeError(
                "boundary_joint exploration cannot be combined with "
                "sequential_explore"
            )
        offline_net = getattr(self, "offline_q_network", None)
        if state is None:
            rnn_state = self.eval_rnn
            last_actions = self.eval_last_actions
            offline_rnn_state = getattr(self, "eval_frozen_rnn", None)
        else:
            rnn_state = state["rnn"]
            last_actions = state["last"]
            offline_rnn_state = state.get("offline_rnn")
        if offline_net is None or offline_rnn_state is None:
            raise RuntimeError(
                "boundary_joint exploration needs the frozen offline teacher"
            )
        stats = getattr(self, "joint_explore_stats", None)
        agents = sorted(observations.keys())
        n_agents = len(agents)
        q_rows: List[torch.Tensor] = []
        legal_rows: List[torch.Tensor] = []
        reference_rows: List[torch.Tensor] = []
        greedy_list: List[int] = []

        with torch.no_grad():
            for i, agent in enumerate(agents):
                obs = torch.from_numpy(observations[agent]).float().to(self.device)
                last_idx = last_actions.get(agent)
                if last_idx is None:
                    last_oh = torch.zeros(self.n_actions, device=self.device)
                else:
                    last_oh = F.one_hot(
                        torch.tensor(int(last_idx), device=self.device),
                        self.n_actions,
                    ).float()
                pieces = [obs, last_oh]
                if self.add_agent_id_to_obs:
                    pieces.append(
                        F.one_hot(
                            torch.tensor(i, device=self.device), self.n_agents
                        ).float()
                    )
                obs_in = torch.cat(pieces, dim=-1).unsqueeze(0)
                q, rnn_state[agent] = self.q_network(obs_in, rnn_state.get(agent))
                legal = torch.from_numpy(legals[agent]).bool().to(self.device)
                q_masked = q[0].masked_fill(~legal, -1e9)
                q_ref, offline_rnn_state[agent] = offline_net(
                    obs_in, offline_rnn_state.get(agent)
                )
                q_ref_masked = q_ref[0].masked_fill(~legal, -1e9)
                q_rows.append(q_masked)
                legal_rows.append(legal)
                reference_rows.append(q_ref_masked)
                greedy_list.append(int(q_masked.argmax().item()))

            greedy_actions = torch.tensor(
                greedy_list, dtype=torch.long, device=self.device
            )
            chosen = greedy_actions.clone()
            triggered = bool(np.random.rand() < eps)
            eligible = [
                i for i in range(n_agents) if int(legal_rows[i].sum().item()) >= 2
            ]
            entropy_values: List[float] = []
            if triggered and eligible:
                probs_m = settings.count_probs_for(len(eligible))
                m = int(
                    torch.multinomial(
                        torch.tensor(
                            probs_m, dtype=torch.float32, device=self.device
                        ),
                        1,
                    ).item()
                ) + 1
                selected = np.random.choice(
                    np.asarray(eligible, dtype=np.int64), size=m, replace=False
                )
                alpha = float(getattr(self, "alpha", 1.0))
                for index in selected:
                    i = int(index)
                    legal = legal_rows[i]
                    pi_cur = masked_softmax(q_rows[i], legal, alpha)
                    candidates = boundary_action_support(
                        pi_cur, legal, greedy_list[i], settings.top_k
                    )
                    if int(candidates.numel()) == 0:
                        continue
                    if float(settings.beta) <= 0.0:
                        probs = torch.full(
                            (int(candidates.numel()),),
                            1.0 / float(candidates.numel()),
                            dtype=torch.float32,
                            device=self.device,
                        )
                    else:
                        pi_ref = masked_softmax(reference_rows[i], legal, alpha)
                        ref_probs = pi_ref.index_select(0, candidates)
                        probs = boundary_teacher_inverse_probs(
                            ref_probs, settings.beta
                        )
                    local = int(torch.multinomial(probs, 1).item())
                    chosen[i] = int(candidates[local].item())
                    entropy_values.append(
                        float(
                            (
                                -(probs * probs.clamp_min(1e-12).log()).sum()
                            ).item()
                        )
                    )

        actions = {agent: int(chosen[i]) for i, agent in enumerate(agents)}
        n_changed = int((chosen != greedy_actions).sum().item())
        for agent, action in actions.items():
            last_actions[agent] = action
        if state is not None:
            state["explored"] = [n_changed > 0] * n_agents
        if stats is not None:
            changed_hist = {
                f"n_changed_eq_{k}": 1.0 if n_changed == k else 0.0
                for k in range(1, n_agents + 1)
            }
            stats.record(
                steps=1.0,
                triggered=1.0 if triggered else 0.0,
                fallback=1.0 if (triggered and not eligible) else 0.0,
                eligible=float(len(eligible)),
                candidates=float(n_changed),
                n_changed=float(n_changed),
                deviated=1.0 if n_changed > 0 else 0.0,
                entropy=float(np.mean(entropy_values)) if entropy_values else 0.0,
                qtot_spread=0.0,
                uncertainty=0.0,
                product_mode=0.0,
                greedy_hit=0.0,
                **changed_hist,
            )
        if trace is not None:
            trace["chosen_q"] = [
                float(q_rows[i][int(chosen[i])].item()) for i in range(n_agents)
            ]
            trace["n_disagree"] = self._reference_disagreement(
                reference_rows, chosen, n_agents, True
            )
            trace["n_agents"] = n_agents
        return actions

    def _select_actions_joint(
        self,
        observations: Dict[str, np.ndarray],
        legals: Dict[str, np.ndarray],
        eps: float,
        state: Optional[Dict[str, Any]],
        trace: Optional[Dict[str, Any]],
        env_state,
    ) -> Dict[str, int]:
        """Directed exploration on the joint action space.

        The team leaves its greedy joint action with the scheduled probability
        eps, which is the same team level deviation rate the independent
        eps/N rule reaches.  On a deviating step the executed joint action is
        drawn from a Boltzmann distribution over a small candidate set of joint
        actions, scored with the centralised mixing network Q_tot(s, a) and an
        optional uncertainty bonus.  The candidate set is built from the top-k
        legal actions of every agent, so it contains the combinations in which
        several agents change their action at the same time.

        The global state and the mixer are used here only while the training
        rollout collects data; the evaluation rollout keeps running the
        decentralised argmax policy.
        """
        settings = getattr(self, "joint_settings", None)
        if not isinstance(settings, JointExploreSettings):
            raise RuntimeError(
                "joint exploration needs a joint_settings object on the learner"
            )
        if bool(getattr(self, "sequential_explore", False)):
            raise RuntimeError(
                "joint exploration cannot be combined with sequential_explore"
            )
        if settings.state_independent_count and not settings.exclude_greedy:
            raise RuntimeError(
                "state-independent count exploration requires "
                "joint_exclude_greedy=true"
            )
        stats = getattr(self, "joint_explore_stats", None)
        if state is None:
            rnn_state = self.eval_rnn
            last_actions = self.eval_last_actions
            offline_rnn_state = getattr(self, "eval_frozen_rnn", None)
        else:
            rnn_state = state["rnn"]
            last_actions = state["last"]
            offline_rnn_state = state.get("offline_rnn")
        agents = sorted(observations.keys())
        n_agents = len(agents)
        mixer = getattr(self, "mixer", None)
        offline_net = getattr(self, "offline_q_network", None)
        offline_mixer = getattr(self, "offline_mixer", None)
        need_reference = (
            offline_net is not None
            and offline_mixer is not None
            and offline_rnn_state is not None
            and (settings.unc_mode != "none" or trace is not None)
        )
        q_rows: List[torch.Tensor] = []
        legal_rows: List[torch.Tensor] = []
        reference_rows: List[torch.Tensor] = []
        with torch.no_grad():
            for i, agent in enumerate(agents):
                obs = torch.from_numpy(observations[agent]).float().to(self.device)
                last_idx = last_actions.get(agent)
                if last_idx is None:
                    last_oh = torch.zeros(self.n_actions, device=self.device)
                else:
                    last_oh = F.one_hot(
                        torch.tensor(int(last_idx), device=self.device), self.n_actions
                    ).float()
                pieces = [obs, last_oh]
                if self.add_agent_id_to_obs:
                    pieces.append(
                        F.one_hot(
                            torch.tensor(i, device=self.device), self.n_agents
                        ).float()
                    )
                obs_in = torch.cat(pieces, dim=-1).unsqueeze(0)
                q, rnn_state[agent] = self.q_network(obs_in, rnn_state.get(agent))
                legal = torch.from_numpy(legals[agent]).bool().to(self.device)
                q_rows.append(q[0].masked_fill(~legal, -1e9))
                legal_rows.append(legal)
                if need_reference:
                    q_ref, offline_rnn_state[agent] = offline_net(
                        obs_in, offline_rnn_state.get(agent)
                    )
                    reference_rows.append(q_ref[0].masked_fill(~legal, -1e9))
            q_masked = torch.stack(q_rows, dim=0)
            legal_tensor = torch.stack(legal_rows, dim=0)
            greedy_actions = q_masked.argmax(dim=1)

            triggered = bool(np.random.rand() < eps)
            usable = env_state is not None and mixer is not None
            if not triggered or not usable:
                actions = {
                    agent: int(greedy_actions[i]) for i, agent in enumerate(agents)
                }
                for agent, action in actions.items():
                    last_actions[agent] = action
                if state is not None:
                    state["explored"] = [False] * n_agents
                if stats is not None:
                    stats.record(
                        steps=1.0,
                        triggered=1.0 if triggered else 0.0,
                        fallback=1.0 if (triggered and not usable) else 0.0,
                        candidates=0.0,
                        n_changed=0.0,
                        deviated=0.0,
                        entropy=0.0,
                        qtot_spread=0.0,
                        uncertainty=0.0,
                        product_mode=0.0,
                    )
                if trace is not None:
                    trace["chosen_q"] = [
                        float(q_rows[i][int(greedy_actions[i])].item())
                        for i in range(n_agents)
                    ]
                    trace["n_disagree"] = self._reference_disagreement(
                        reference_rows, greedy_actions, n_agents, need_reference
                    )
                    trace["n_agents"] = n_agents
                return actions

            cand_actions, cand_qs, greedy_index, cand_mode = build_joint_candidates(
                q_masked, legal_tensor, settings
            )
            n_cand = int(cand_actions.shape[0])
            state_tensor = torch.as_tensor(
                np.asarray(env_state, dtype=np.float32), device=self.device
            ).view(1, 1, -1)
            cand_states = state_tensor.expand(1, n_cand, -1)
            q_tot = mixer(cand_qs.unsqueeze(0), cand_states).reshape(-1)
            uncertainty: Optional[torch.Tensor] = None
            if need_reference and settings.unc_mode == "disagree":
                reference_qs = torch.stack(
                    [
                        reference_rows[i][cand_actions[:, i]]
                        for i in range(n_agents)
                    ],
                    dim=1,
                )
                reference_tot = offline_mixer(
                    reference_qs.unsqueeze(0), cand_states
                ).reshape(-1)
                uncertainty = (q_tot - reference_tot).abs()
            elif need_reference and settings.unc_mode == "ref_logprob":
                log_prob_sum = torch.zeros(n_cand, device=self.device)
                for i in range(n_agents):
                    log_prob = F.log_softmax(
                        reference_rows[i] / max(settings.ref_temperature, 1e-6), dim=-1
                    )
                    log_prob_sum = log_prob_sum + log_prob[cand_actions[:, i]]
                uncertainty = -log_prob_sum
            scores = joint_scores(q_tot, uncertainty, settings)
            if settings.exclude_greedy:
                # The epsilon gate is the probability of leaving the greedy
                # joint action, so the greedy candidate is removed from the
                # support of the exploratory distribution.
                scores = exclude_greedy_action(scores, greedy_index)
            if settings.state_independent_count:
                # The number of changed agents is drawn from a fixed
                # time-window distribution that does not use the state or the
                # candidate scores; the concrete joint action is then uniform
                # among the non-greedy candidates with that count.
                count_probs = settings.count_probs(
                    int(getattr(self, "t_env", 0))
                )
                index, probs = state_independent_count_sample(
                    cand_actions, greedy_actions, count_probs
                )
            elif settings.random_within_count:
                index, probs = matched_count_sample(
                    scores, cand_actions, greedy_actions, settings.temperature
                )
            else:
                index, probs = boltzmann_sample(scores, settings.temperature)
            chosen = cand_actions[index]
            actions = {agent: int(chosen[i]) for i, agent in enumerate(agents)}
            n_changed = int((chosen != greedy_actions).sum().item())
            for agent, action in actions.items():
                last_actions[agent] = action
            if state is not None:
                state["explored"] = [n_changed > 0] * n_agents
            if stats is not None:
                safe = probs.clamp_min(1e-12)
                entropy = float((-(safe * safe.log()).sum()).item())
                changed_hist = {
                    f"n_changed_eq_{k}": 1.0 if n_changed == k else 0.0
                    for k in range(1, n_agents + 1)
                }
                stats.record(
                    steps=1.0,
                    triggered=1.0,
                    fallback=0.0,
                    candidates=float(n_cand),
                    n_changed=float(n_changed),
                    deviated=1.0 if n_changed > 0 else 0.0,
                    entropy=entropy,
                    qtot_spread=float(q_tot.std(unbiased=False).item())
                    if n_cand > 1
                    else 0.0,
                    uncertainty=float(uncertainty.mean().item())
                    if uncertainty is not None
                    else 0.0,
                    product_mode=1.0 if cand_mode == "topk_product" else 0.0,
                    greedy_hit=1.0 if index == greedy_index else 0.0,
                    **changed_hist,
                )
            if trace is not None:
                trace["chosen_q"] = [
                    float(q_rows[i][int(chosen[i])].item()) for i in range(n_agents)
                ]
                trace["n_disagree"] = self._reference_disagreement(
                    reference_rows, chosen, n_agents, need_reference
                )
                trace["n_agents"] = n_agents
        return actions

    @staticmethod
    def _reference_disagreement(
        reference_rows: List[torch.Tensor],
        actions: torch.Tensor,
        n_agents: int,
        available: bool,
    ) -> int:
        """How many agents play an action the offline reference would not."""
        if not available or len(reference_rows) != n_agents:
            return 0
        count = 0
        for i in range(n_agents):
            reference_greedy = int(reference_rows[i].argmax().item())
            count += int(reference_greedy != int(actions[i]))
        return count
