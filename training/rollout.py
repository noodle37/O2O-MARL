# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Online episode collection and batch stacking (PyMARL tensor layout)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List

import numpy as np
import torch

from qmix.core import QMIXBase
from training.rollout_helpers import actions_to_step_array, legals_from_info


def td_terminated_flag(terminal: Dict[str, np.ndarray], info: Dict[str, Any]) -> float:
    """1.0 only for true episode termination; 0.0 on SMAC timeout (episode_limit)."""
    if not all(terminal.values()):
        return 0.0
    if info.get("episode_limit", False):
        return 0.0
    return 1.0


def collect_parallel(envs, learner: QMIXBase, eps: float) -> List[Dict[str, Any]]:
    n = len(envs)
    states = [learner.new_episode_state() for _ in range(n)]
    episodes = [{"steps": [], "length": 0} for _ in range(n)]
    obs_info = [env.reset() for env in envs]
    done = [False] * n
    pool = ThreadPoolExecutor(max_workers=n)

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
                actions[i] = learner.select_actions_eval(
                    obs,
                    legals_from_info(info, agents),
                    eps,
                    states[i],
                    env_state=info.get("state"),
                )
            results = list(pool.map(lambda i: step_one(i, actions[i]), range(n)))
            for i, result in enumerate(results):
                if result is None:
                    continue
                obs, info = obs_info[i]
                next_obs, rewards, terminal, trunc, next_info = result
                agents = sorted(obs.keys())
                step: Dict[str, Any] = {
                    "obs": np.stack([obs[a] for a in agents]),
                    "actions": actions_to_step_array(actions[i], agents),
                    "state": info["state"],
                    "reward": float(np.mean(list(rewards.values()))),
                    "terminated": td_terminated_flag(terminal, next_info),
                    "explored": np.asarray(
                        states[i].pop("explored", [False] * len(agents)), dtype=bool
                    ),
                }
                execution = states[i].get("execution_embedding")
                if execution is not None:
                    step["execution_embedding"] = execution
                    if episodes[i]["steps"]:
                        episodes[i]["steps"][-1]["next_execution_embedding"] = execution
                legals = legals_from_info(info, agents)
                if legals is not None:
                    step["legals"] = np.stack([legals[a] for a in agents])
                if "skill" in states[i]:
                    step["skill"] = int(states[i]["skill"])
                if all(terminal.values()) or all(trunc.values()):
                    step["next_obs"] = np.stack([next_obs[a] for a in agents])
                    step["next_state"] = next_info["state"]
                    next_legals = legals_from_info(next_info, agents)
                    if next_legals is not None:
                        step["next_legals"] = np.stack([next_legals[a] for a in agents])
                    if hasattr(learner, "execution_embedding"):
                        step["next_execution_embedding"] = learner.execution_embedding(
                            next_obs, states[i]
                        )
                episodes[i]["steps"].append(step)
                obs_info[i] = (next_obs, next_info)
                if all(terminal.values()) or all(trunc.values()):
                    done[i] = True
                    episodes[i]["length"] = len(episodes[i]["steps"])
    finally:
        pool.shutdown(wait=True)
    return episodes


def collect_episode(env, learner: QMIXBase, eps: float) -> Dict[str, Any]:
    learner.reset_eval_hidden()
    obs, info = env.reset()
    steps = []
    done = False
    while not done:
        agents = sorted(obs.keys())
        actions = learner.select_actions_eval(
            obs, legals_from_info(info, agents), eps, env_state=info.get("state")
        )
        next_obs, rewards, terminal, trunc, next_info = env.step(actions)
        step: Dict[str, Any] = {
            "obs": np.stack([obs[a] for a in agents]),
            "actions": actions_to_step_array(actions, agents),
            "state": info["state"],
            "reward": float(np.mean(list(rewards.values()))),
            "terminated": td_terminated_flag(terminal, next_info),
        }
        legals = legals_from_info(info, agents)
        if legals is not None:
            step["legals"] = np.stack([legals[a] for a in agents])
        if all(terminal.values()) or all(trunc.values()):
            step["next_obs"] = np.stack([next_obs[a] for a in agents])
            step["next_state"] = next_info["state"]
            next_legals = legals_from_info(next_info, agents)
            if next_legals is not None:
                step["next_legals"] = np.stack([next_legals[a] for a in agents])
        steps.append(step)
        obs, info = next_obs, next_info
        done = all(terminal.values()) or all(trunc.values())
    return {"steps": steps, "length": len(steps)}


def stack_episodes(episodes, max_seq: int, device: torch.device) -> Dict[str, torch.Tensor]:
    n = len(episodes)
    if n == 0:
        raise ValueError("empty episode list")
    n_agents = episodes[0]["steps"][0]["obs"].shape[0]
    obs_dim = episodes[0]["steps"][0]["obs"].shape[1]
    state_dim = episodes[0]["steps"][0]["state"].shape[0]
    sample_act = episodes[0]["steps"][0]["actions"]
    continuous = sample_act.ndim == 2
    has_legals = "legals" in episodes[0]["steps"][0]
    n_actions = episodes[0]["steps"][0]["legals"].shape[1] if has_legals else 1
    act_dim = int(sample_act.shape[1]) if continuous else 1
    obs = torch.zeros(n, max_seq, n_agents, obs_dim, device=device)
    if continuous:
        actions = torch.zeros(n, max_seq, n_agents, act_dim, device=device)
    else:
        actions = torch.zeros(n, max_seq, n_agents, 1, dtype=torch.long, device=device)
    state = torch.zeros(n, max_seq, state_dim, device=device)
    avail = (
        torch.zeros(n, max_seq, n_agents, n_actions, dtype=torch.bool, device=device)
        if has_legals
        else None
    )
    reward = torch.zeros(n, max_seq, 1, device=device)
    term = torch.zeros(n, max_seq, 1, device=device)
    filled = torch.zeros(n, max_seq, 1, device=device)
    td_filled = torch.zeros(n, max_seq, 1, device=device)
    has_explored = "explored" in episodes[0]["steps"][0]
    explored = torch.zeros(n, max_seq, 1, device=device) if has_explored else None
    has_skill = "skill" in episodes[0]["steps"][0]
    skills = torch.zeros(n, max_seq, dtype=torch.long, device=device) if has_skill else None
    has_execution = "execution_embedding" in episodes[0]["steps"][0]
    execution_dim = (
        int(np.asarray(episodes[0]["steps"][0]["execution_embedding"]).size)
        if has_execution
        else 0
    )
    execution_embeddings = (
        torch.zeros(n, max_seq, execution_dim, device=device) if has_execution else None
    )
    has_bootstrap = "enoto_bootstrap" in episodes[0]["steps"][0]
    ensemble_size = episodes[0]["steps"][0]["enoto_bootstrap"].size if has_bootstrap else 0
    bootstrap = (
        torch.zeros(n, max_seq, ensemble_size, device=device) if has_bootstrap else None
    )
    for i, ep in enumerate(episodes):
        length = len(ep["steps"])
        if length >= max_seq:
            # A trajectory of length L needs L + 1 positions: the step itself
            # plus the column that holds the observation it bootstraps from.
            raise ValueError(
                f"episode of length {length} needs at least {length + 1} positions "
                f"in the batch, got max_seq={max_seq}"
            )
        for t, st in enumerate(ep["steps"]):
            obs[i, t] = torch.from_numpy(st["obs"]).float()
            if continuous:
                actions[i, t] = torch.from_numpy(st["actions"]).float()
            else:
                actions[i, t, :, 0] = torch.from_numpy(st["actions"]).long()
            state[i, t] = torch.from_numpy(st["state"]).float()
            if avail is not None and "legals" in st:
                avail[i, t] = torch.from_numpy(st["legals"]).bool()
            reward[i, t, 0] = st["reward"]
            term[i, t, 0] = st["terminated"]
            filled[i, t, 0] = 1.0
            td_filled[i, t, 0] = 1.0
            if explored is not None and "explored" in st:
                explored[i, t, 0] = float(np.any(st["explored"]))
            if bootstrap is not None:
                bootstrap[i, t] = torch.from_numpy(st["enoto_bootstrap"]).float()
            if skills is not None:
                skills[i, t] = int(st["skill"])
            if execution_embeddings is not None:
                execution_embeddings[i, t] = torch.as_tensor(
                    st["execution_embedding"], dtype=torch.float32, device=device
                )
        if length < max_seq:
            # Bootstrap slot: the true successor when the collector stored it,
            # otherwise the last obs/state; mark terminated, zero filled on pad step.
            last = ep["steps"][-1]
            if "next_obs" in last:
                obs[i, length] = torch.from_numpy(last["next_obs"]).float()
            else:
                obs[i, length] = obs[i, length - 1]
            if "next_state" in last:
                state[i, length] = torch.from_numpy(last["next_state"]).float()
            else:
                state[i, length] = state[i, length - 1]
            if avail is not None:
                if "next_legals" in last:
                    avail[i, length] = torch.from_numpy(last["next_legals"]).bool()
                else:
                    avail[i, length] = avail[i, length - 1]
            term[i, length, 0] = 1.0
            filled[i, length, 0] = 0.0
            if "next_obs" not in last and float(last["terminated"]) < 0.5:
                # A timeout whose successor frame was never stored has nothing
                # to bootstrap from; the step leaves the TD update only.
                td_filled[i, length - 1, 0] = 0.0
            if skills is not None:
                skills[i, length] = skills[i, length - 1]
            if execution_embeddings is not None:
                next_execution = ep["steps"][-1].get(
                    "next_execution_embedding", ep["steps"][-1]["execution_embedding"]
                )
                execution_embeddings[i, length] = torch.as_tensor(
                    next_execution, dtype=torch.float32, device=device
                )
    batch = {
        "obs": obs,
        "actions": actions,
        "state": state,
        "reward": reward,
        "terminated": term,
        "filled": filled,
        "td_filled": td_filled,
    }
    if avail is not None:
        batch["avail_actions"] = avail
    else:
        batch["avail_actions"] = torch.ones(
            n, max_seq, n_agents, 1, dtype=torch.bool, device=device
        )
    if explored is not None:
        batch["explored"] = explored
    if bootstrap is not None:
        batch["enoto_bootstrap"] = bootstrap
    if skills is not None:
        batch["skills"] = skills
    if execution_embeddings is not None:
        batch["execution_embeddings"] = execution_embeddings
    return batch


def merge_offline_online(
    off: Dict[str, torch.Tensor], on: Dict[str, torch.Tensor], mixing_ratio: float
) -> Dict[str, torch.Tensor]:
    max_t = min(off["obs"].shape[1], on["obs"].shape[1])
    merged = {}
    for key in off:
        if key not in on:
            continue
        o = off[key][:, :max_t]
        n = on[key][:, :max_t]
        merged[key] = torch.cat([o, n], dim=0)
    return merged
