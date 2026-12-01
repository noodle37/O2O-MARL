"""Re-running an archived state with one thing changed.

A branch does the following:

1.  start a fresh episode with the seed of the archived one,
2.  replay the recorded actions to get back to the archived moment,
3.  check that the state now is bit for bit the archived state,
4.  play on, with the measured agent taking a chosen action at that moment and
    the teammates following a chosen policy.

Steps 1 to 3 are what make the comparison a paired one: every branch faces the
same state, the same history and the same behaviour of the measured agent
before the moment.  The only thing that differs between branches is what the
measured agent does at that moment and which policy the teammates follow.
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from prefval.env import episode_done, mean_reward, relaunch
from prefval.policy import PolicyBank, legal_tensor


def discounted_from(rewards: Sequence[float], start: int, gamma: float) -> float:
    """The discounted return from ``start`` to the end of the episode."""
    acc = 0.0
    for value in reversed(list(rewards[start:])):
        acc = float(value) + gamma * acc
    return acc


def crn_legal_action(
    base_seed: int, rep: int, step: int, agent: str, legal: np.ndarray
) -> int:
    """A random legal action whose draw is keyed by (rep, step, agent).

    Keying the draw rather than taking it from a running stream keeps the noise
    identical in branches that are in the same state, which is what pairs the
    branches together.
    """
    options = np.flatnonzero(np.asarray(legal).astype(bool))
    if options.size == 0:
        return 0
    digest = hashlib.blake2b(
        f"{base_seed}|{rep}|{step}|{agent}".encode(), digest_size=8
    ).digest()
    rng = np.random.default_rng(int.from_bytes(digest, "little"))
    return int(options[rng.integers(options.size)])


def run_branch(
    env,
    bank: PolicyBank,
    assignment: Dict[str, str],
    point: Dict,
    forced_action: Optional[int],
    focal_agent: str,
    gamma: float,
    eps: float = 0.0,
    rep: int = 0,
    base_seed: int = 0,
) -> Optional[Dict]:
    """Replay the episode up to the archived moment, force one action, finish.

    ``assignment`` says which policy every agent plays.  The measured agent is
    forced for exactly one step and then continues with the policy it was
    assigned.

    Returns ``None`` when the branch cannot be used: either the episode ended
    before the archived moment, or the replayed state is not bit for bit the
    archived one.
    """
    names = bank.names
    state = bank.new_state()
    obs, info = relaunch(env)
    probe_t = int(point["probe_t"])
    prefix = point["prefix"]
    rewards: List[float] = []
    teammate_actions: List[List[int]] = []

    for t in range(probe_t):
        actions = {names[i]: int(prefix[t][i]) for i in range(len(names))}
        legal = legal_tensor(info["legals"], names, bank.n_actions, bank.device)
        bank.step_greedy(state, obs, legal)
        bank.commit(state, actions)
        obs, rew, terminals, truncations, info = env.step(actions)
        rewards.append(mean_reward(rew))
        if episode_done(terminals, truncations):
            return {"discarded": "episode_ended"}

    replayed = np.asarray(info["state"], dtype=np.float32)
    if not np.array_equal(replayed, np.asarray(point["state"], dtype=np.float32)):
        return {"discarded": "state_mismatch"}

    legal = legal_tensor(info["legals"], names, bank.n_actions, bank.device)
    greeds, _ = bank.step_greedy(state, obs, legal)

    t = probe_t
    chosen = [int(greeds[assignment[names[i]]][i]) for i in range(len(names))]
    if eps > 0 and team_explores(base_seed, rep, t, eps):
        for i, agent in enumerate(names):
            chosen[i] = crn_legal_action(
                base_seed, rep, t, agent, info["legals"][agent]
            )
    if forced_action is not None:
        chosen[focal_agent_index(names, focal_agent)] = int(forced_action)
    actions = {names[i]: int(chosen[i]) for i in range(len(names))}
    bank.commit(state, actions)
    obs, rew, terminals, truncations, info = env.step(actions)
    rewards.append(mean_reward(rew))
    won = bool(info.get("battle_won", False))
    probe_actions = {k: list(v) for k, v in greeds.items()}

    t = probe_t
    while not episode_done(terminals, truncations):
        legal = legal_tensor(info["legals"], names, bank.n_actions, bank.device)
        greeds, _ = bank.step_greedy(state, obs, legal)
        picked = [int(greeds[assignment[names[i]]][i]) for i in range(len(names))]
        if eps > 0 and team_explores(base_seed, rep, t, eps):
            for i, agent in enumerate(names):
                picked[i] = crn_legal_action(
                    base_seed, rep, t, agent, info["legals"][agent]
                )
        actions = {names[i]: int(picked[i]) for i in range(len(names))}
        bank.commit(state, actions)
        teammate_actions.append(
            [int(picked[i]) for i in range(len(names)) if names[i] != focal_agent]
        )
        obs, rew, terminals, truncations, info = env.step(actions)
        rewards.append(mean_reward(rew))
        won = bool(info.get("battle_won", False))
        t += 1

    return {
        "g": discounted_from(rewards, probe_t, gamma),
        "total": float(sum(rewards)),
        "len": len(rewards),
        "won": won,
        "teammate_actions": teammate_actions,
        "probe_actions": probe_actions,
        "discarded": None,
    }


def focal_agent_index(names: Sequence[str], focal_agent: str) -> int:
    return list(names).index(focal_agent)


def team_explores(base_seed: int, rep: int, step: int, eps: float) -> bool:
    """Whether the whole team explores at this step.

    The decision is keyed, not drawn from a running stream, so that two
    branches that are in the same state explore in the same way.  The team
    explores together: either everyone takes a random legal action or nobody
    does.
    """
    digest = hashlib.blake2b(
        f"explore|{base_seed}|{rep}|{step}".encode(), digest_size=8
    ).digest()
    value = int.from_bytes(digest, "little")
    return (value % 1_000_000) < int(round(eps * 1_000_000))
