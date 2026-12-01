"""Single-step random interventions on top of a frozen team.

What one intervention episode does
----------------------------------
1. The team plays the frozen continuation policy ``kappa`` (greedy, no
   exploration noise) up to a decision moment.
2. At that moment one agent ``i`` is drawn, one teammate condition is drawn
   and one branch ``Z`` in {p_i, mu_i} is drawn.  All three are drawn
   *before* the decision moment is reached, so they are independent of the
   state the intervention happens in.
3. Agent ``i`` acts from its branch, the teammates act from the assigned
   condition, one joint action is executed and the whole team immediately
   returns to ``kappa`` for the rest of the episode.
4. The discounted team return from the intervention step onwards is recorded,
   together with the known assignment probabilities.

Because the teammate condition is assigned at random *after* the history is
drawn, and because both policy tracks consume the same executed actions, the
pre-intervention history distribution is identical for every condition.  A
difference between conditions is therefore a difference in cooperation, not a
difference in where the episode happened to be.

Choosing the decision moment
----------------------------
The decision moment has to be uniform over the decision points of the
episode.  Sampling a moment up front cannot work, because the episode length
is unknown before the episode is played, and a fixed uniform draw would be
conditioned on the length.  Instead the moment is drawn with a hazard

    p_t = 1 / (max(L_max - t, 0) + 1)

which gives ``P(intervene at t) = 1 / (L_max + 1)`` for every ``t`` before
the episode ends.  Conditional on an intervention happening, the moment is
uniform over ``{0, ..., L-1}``, the decision points of the realised episode
of length ``L`` -- exactly the wanted distribution, from a single rollout.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from calib.critic import CriticEpisode
from calib.policy import DualTrackPolicy
from training.rollout_helpers import legals_from_info


@dataclass(frozen=True)
class TeammateCondition:
    """One teammate condition ``nu_{-i}``.

    Attributes:
        id: identifier used in the logs and in the report.
        kind: ``"offline"`` (the whole team plays the frozen prior),
            ``"online"`` (the whole team plays kappa) or ``"mixed"`` (every
            teammate independently plays the prior with probability
            ``lam``).
        lam: the mixture weight, only used by the ``"mixed"`` kind.
    """

    id: str
    kind: str
    lam: float = 0.0


@dataclass
class InterventionRecord:
    """One intervention episode."""

    episode: int
    step: int
    agent: int
    branch: str
    e_branch: float
    condition: str
    e_condition: float
    state: np.ndarray
    context: np.ndarray
    joint_action: np.ndarray
    online_actions: np.ndarray
    offline_actions: np.ndarray
    reward: float
    ret: float
    episode_return: float
    steps_after: int


@dataclass
class CollectionStats:
    episodes: int = 0
    records: int = 0
    aborted: int = 0
    env_steps: int = 0
    branch_counts: Dict[str, int] = field(default_factory=dict)
    condition_counts: Dict[str, int] = field(default_factory=dict)
    agent_counts: Dict[str, int] = field(default_factory=dict)


class InterventionCollector:
    """Runs the intervention episodes and returns the records."""

    def __init__(
        self,
        learner,
        policy: DualTrackPolicy,
        *,
        conditions: Sequence[TeammateCondition],
        branches: Sequence[str] = ("p", "mu"),
        gamma: float = 0.99,
        max_episode_steps: int = 70,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        if not conditions:
            raise ValueError("at least one teammate condition is required")
        if not branches:
            raise ValueError("at least one branch is required")
        self.learner = learner
        self.policy = policy
        self.conditions = list(conditions)
        self.branches = list(branches)
        self.gamma = float(gamma)
        self.max_episode_steps = int(max_episode_steps)
        self.rng = rng if rng is not None else np.random.default_rng()
        self.n_agents = int(learner.n_agents)

    # ------------------------------------------------------------------
    def _teammate_action(
        self,
        condition: TeammateCondition,
        online_action: int,
        offline_action: int,
    ) -> int:
        if condition.kind == "offline":
            return int(offline_action)
        if condition.kind == "online":
            return int(online_action)
        if condition.kind == "mixed":
            lam = float(condition.lam)
            if lam <= 0.0:
                return int(online_action)
            if lam >= 1.0:
                return int(offline_action)
            if offline_action == online_action:
                return int(online_action)
            return int(
                offline_action if self.rng.random() < lam else online_action
            )
        raise ValueError(f"unknown teammate condition kind {condition.kind!r}")

    # ------------------------------------------------------------------
    def _run_episode(self, env, episode_id: int) -> Tuple[Optional[InterventionRecord], Optional[CriticEpisode], Dict[str, Any]]:
        state = self.policy.new_episode_state()
        obs, info = env.reset()
        agents = sorted(obs.keys())

        # The three assignments are drawn before the decision moment, so they
        # do not depend on the state the intervention happens in.
        focal_index = int(self.rng.integers(self.n_agents))
        focal = agents[focal_index]
        condition = self.conditions[int(self.rng.integers(len(self.conditions)))]
        branch = self.branches[int(self.rng.integers(len(self.branches)))]
        e_branch = 1.0 / len(self.branches)
        e_condition = 1.0 / len(self.conditions)

        rewards: List[float] = []
        record: Optional[InterventionRecord] = None
        reward_pending = False
        step = 0
        finished = False
        aborted = False
        traj_state: List[np.ndarray] = []
        traj_context: List[np.ndarray] = []
        traj_action: List[np.ndarray] = []

        while not finished and step < self.max_episode_steps:
            legals = legals_from_info(info, agents)
            online_actions, offline_actions = self.policy.candidate_actions(
                state, obs, legals
            )

            actions = dict(online_actions)
            if record is None:
                hazard = 1.0 / (max(self.max_episode_steps - step, 0) + 1)
                if float(self.rng.random()) < hazard:
                    legal = legals.get(focal) if legals is not None else None
                    if legal is None or bool(np.any(legal)):
                        for agent in agents:
                            if agent == focal:
                                actions[agent] = (
                                    int(offline_actions[agent])
                                    if branch == "p"
                                    else int(online_actions[agent])
                                )
                            else:
                                actions[agent] = self._teammate_action(
                                    condition,
                                    int(online_actions[agent]),
                                    int(offline_actions[agent]),
                                )
                        record = InterventionRecord(
                            episode=episode_id,
                            step=step,
                            agent=focal_index,
                            branch=branch,
                            e_branch=e_branch,
                            condition=condition.id,
                            e_condition=e_condition,
                            state=np.asarray(info["state"], dtype=np.float32),
                            context=np.asarray(state["context"], dtype=np.float32),
                            joint_action=np.asarray(
                                [actions[a] for a in agents], dtype=np.int64
                            ),
                            online_actions=np.asarray(
                                [online_actions[a] for a in agents], dtype=np.int64
                            ),
                            offline_actions=np.asarray(
                                [offline_actions[a] for a in agents], dtype=np.int64
                            ),
                            reward=0.0,
                            ret=0.0,
                            episode_return=0.0,
                            steps_after=0,
                        )
                        reward_pending = True
                    else:
                        # The focal unit is dead: intervening on it has no
                        # effect, so the episode cannot produce a record.
                        aborted = True
                        break
            else:
                # The team resumes kappa right after the intervention step.
                actions = dict(online_actions)

            self.policy.commit(state, actions)
            traj_state.append(np.asarray(info["state"], dtype=np.float32))
            traj_context.append(np.asarray(state["context"], dtype=np.float32))
            traj_action.append(
                np.asarray([actions[a] for a in agents], dtype=np.int64)
            )
            obs, rewards_map, terminal, trunc, info = env.step(actions)
            reward = float(np.mean(list(rewards_map.values())))
            rewards.append(reward)
            if reward_pending:
                record.reward = reward
                reward_pending = False
            step += 1
            finished = all(bool(v) for v in terminal.values()) or all(
                bool(v) for v in trunc.values()
            )

        info_row = {
            "aborted": aborted,
            "env_steps": step,
            "episode_return": float(np.sum(rewards)) if rewards else 0.0,
        }
        if record is None:
            return None, None, info_row

        # Discounted team return from the intervention step onwards.
        acc = 0.0
        for k in range(len(rewards) - 1, record.step - 1, -1):
            acc = rewards[k] + self.gamma * acc
        record.ret = float(acc)
        record.episode_return = float(np.sum(rewards))
        record.steps_after = int(len(rewards) - record.step - 1)

        # The trajectory of the episode is kept as well: it contains the
        # joint action of the intervention step, so training the critic on it
        # teaches the critic the value of the *counterfactual* focal actions
        # that the estimator asks about.
        terminated = bool(
            all(bool(v) for v in terminal.values())
            and not bool(info.get("episode_limit", False))
        )
        context_t, action_t = self.policy.final_state_row(
            state,
            obs,
            legals_from_info(info, sorted(obs.keys())),
        )
        episode = CriticEpisode(
            state=np.stack(traj_state + [np.asarray(info["state"], dtype=np.float32)]),
            context=np.stack(traj_context + [context_t]),
            action=np.stack(traj_action),
            reward=np.asarray(rewards, dtype=np.float32),
            terminated=terminated,
        )
        return record, episode, info_row

    # ------------------------------------------------------------------
    def collect(
        self, envs: Sequence[Any], n_records: int
    ) -> Tuple[List[InterventionRecord], List[CriticEpisode], CollectionStats]:
        """Collect ``n_records`` interventions.

        Episodes are run in parallel over ``envs``; episodes in which the
        hazard never fires produce no record but are still valid trajectories
        of the team.
        """
        stats = CollectionStats()
        records: List[InterventionRecord] = []
        episodes: List[CriticEpisode] = []
        episode_id = 0
        pool = ThreadPoolExecutor(max_workers=max(1, len(envs)))

        def step_one(i: int):
            return self._run_episode(envs[i], episode_id + i)

        try:
            max_episodes = max(64, int(n_records) * 40)
            while len(records) < int(n_records) and stats.episodes < max_episodes:
                # Always keep every environment busy: near the end the hazard
                # fires in only a fraction of the episodes, so shrinking the
                # batch would slow the collection down instead of speeding it
                # up.
                results = list(pool.map(step_one, range(len(envs))))
                for record, episode, row in results:
                    stats.episodes += 1
                    stats.env_steps += int(row["env_steps"])
                    if row["aborted"]:
                        stats.aborted += 1
                        continue
                    if record is None:
                        continue
                    records.append(record)
                    if episode is not None:
                        episodes.append(episode)
                    stats.records += 1
                    stats.branch_counts[record.branch] = (
                        stats.branch_counts.get(record.branch, 0) + 1
                    )
                    stats.condition_counts[record.condition] = (
                        stats.condition_counts.get(record.condition, 0) + 1
                    )
                    key = str(record.agent)
                    stats.agent_counts[key] = stats.agent_counts.get(key, 0) + 1
                episode_id += len(envs)
                if int(n_records) > 0 and stats.records % 250 < len(envs):
                    print(
                        f"[calib] interventions: {stats.records}/{int(n_records)} "
                        f"records from {stats.episodes} episodes",
                        flush=True,
                    )
        finally:
            pool.shutdown(wait=True)
        return records, episodes, stats
