"""Trajectory collection for the calibrated team reuse experiment.

Two routines live here:

* :func:`collect_team_episodes` runs the frozen continuation team ``kappa``
  and returns the trajectories the critic is trained on.
* :func:`evaluate_policy` scores a reuse weight by playing the corresponding
  mixture policy, with the intervention machinery and the exploration noise
  switched off.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from calib.critic import CriticEpisode
from calib.policy import DualTrackPolicy
from training.rollout import td_terminated_flag
from training.rollout_helpers import legals_from_info


def _episode_over(terminal: Dict[str, np.ndarray], trunc: Dict[str, np.ndarray]) -> bool:
    return all(bool(v) for v in terminal.values()) or all(bool(v) for v in trunc.values())


def collect_team_episodes(
    envs: Sequence[Any],
    policy: DualTrackPolicy,
    *,
    max_steps: int = 200,
) -> List[CriticEpisode]:
    """Run one greedy ``kappa`` episode per environment and record it.

    The trajectories carry the state, the history context of the online track,
    the executed joint action and the team reward, which is everything the
    TD(lambda) target of the joint-action critic needs.
    """
    n = len(envs)
    states = [policy.new_episode_state() for _ in range(n)]
    obs_info = [env.reset() for env in envs]
    done = [False] * n
    pool = ThreadPoolExecutor(max_workers=max(1, n))

    records: List[List[Dict[str, Any]]] = [[] for _ in range(n)]
    finals: List[Optional[Dict[str, Any]]] = [None] * n

    def step_one(i: int, actions):
        if done[i]:
            return None
        return envs[i].step(actions)

    try:
        while not all(done):
            actions = [None] * n
            for i in range(n):
                if done[i]:
                    continue
                obs, info = obs_info[i]
                agents = sorted(obs.keys())
                online_actions, _ = policy.candidate_actions(
                    states[i], obs, legals_from_info(info, agents)
                )
                actions[i] = online_actions
            results = list(pool.map(lambda i: step_one(i, actions[i]), range(n)))
            for i, result in enumerate(results):
                if result is None:
                    continue
                obs, info = obs_info[i]
                agents = sorted(obs.keys())
                next_obs, rewards, terminal, trunc, next_info = result
                policy.commit(states[i], actions[i])
                records[i].append(
                    {
                        "state": np.asarray(info["state"], dtype=np.float32),
                        "context": states[i]["context"],
                        "action": np.asarray(
                            [actions[i][a] for a in agents], dtype=np.int64
                        ),
                        "reward": float(np.mean(list(rewards.values()))),
                    }
                )
                obs_info[i] = (next_obs, next_info)
                if _episode_over(terminal, trunc):
                    done[i] = True
                    # One extra forward at the final observation gives the
                    # bootstrap context and kappa's action there.
                    context_t, action_t = policy.final_state_row(
                        states[i],
                        next_obs,
                        legals_from_info(next_info, sorted(next_obs.keys())),
                    )
                    finals[i] = {
                        "state": np.asarray(next_info["state"], dtype=np.float32),
                        "context": context_t,
                        "action": action_t,
                        "terminated": bool(td_terminated_flag(terminal, next_info)),
                    }
    finally:
        pool.shutdown(wait=True)

    episodes: List[CriticEpisode] = []
    for i in range(n):
        rows = records[i]
        if not rows or finals[i] is None:
            continue
        episodes.append(
            CriticEpisode(
                state=np.stack([r["state"] for r in rows] + [finals[i]["state"]]),
                context=np.stack([r["context"] for r in rows] + [finals[i]["context"]]),
                action=np.stack([r["action"] for r in rows]),
                reward=np.asarray([r["reward"] for r in rows], dtype=np.float32),
                terminated=bool(finals[i]["terminated"]),
            )
        )
    return episodes


def evaluate_policy(
    env,
    policy: DualTrackPolicy,
    *,
    n_episodes: int,
    lam: float,
    rng: Optional[np.random.Generator] = None,
    max_steps: int = 200,
) -> Dict[str, float]:
    """Play the team under ``m^lambda`` and report the team score.

    ``lam = 0`` is the current team, ``lam = 1`` is the frozen offline team.
    No intervention and no exploration noise is applied, so the numbers are
    directly comparable across weights.
    """
    rng = rng if rng is not None else np.random.default_rng()
    returns: List[float] = []
    wins: List[float] = []
    steps: List[int] = []
    for _ in range(int(n_episodes)):
        state = policy.new_episode_state()
        obs, info = env.reset()
        total = 0.0
        count = 0
        won: Optional[bool] = None
        finished = False
        while not finished and count < int(max_steps):
            agents = sorted(obs.keys())
            online_actions, offline_actions = policy.candidate_actions(
                state, obs, legals_from_info(info, agents)
            )
            actions = policy.sample_mixture(online_actions, offline_actions, lam, rng)
            policy.commit(state, actions)
            obs, rewards, terminal, trunc, info = env.step(actions)
            total += float(np.mean(list(rewards.values())))
            count += 1
            if "battle_won" in info:
                won = bool(info["battle_won"])
            finished = _episode_over(terminal, trunc)
        returns.append(total)
        steps.append(count)
        if won is not None:
            wins.append(float(won))
    out: Dict[str, float] = {
        "eval/mean_return": float(np.mean(returns)) if returns else float("nan"),
        "eval/std_return": float(np.std(returns)) if returns else float("nan"),
        "eval/mean_steps": float(np.mean(steps)) if steps else float("nan"),
        "eval/n_episodes": float(len(returns)),
    }
    if wins:
        out["eval/win_rate"] = float(np.mean(wins))
    return out
