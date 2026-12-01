#!/usr/bin/env python3
# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Measure how much of the joint action space the offline data actually covers.

This is the data-level half of the "what does M cost an O2O pipeline" question.
For every offline dataset (the OG-MARL SMAC vaults and the locally generated
``grid_sync`` data) it reports:

* ``marginal_coverage`` - the share of each agent's own action space that the
  data visits.  This is what a per-agent (single-agent style) learner needs.
* ``joint_coverage`` - the share of the *joint* action space ``|A|^M`` that the
  data visits.
* ``effective_joint_coverage`` - ``exp(H(joint action))``: the number of joint
  behaviours the data really distinguishes, which is far below the number of
  distinct tuples it happens to contain.
* ``state_conditioned_joint_entropy`` - the joint uncertainty that remains once
  the state is known, i.e. how much of the joint behaviour is *unpinned* by the
  data at the states the learner actually visits.

The point of the last two is that they do not depend on the size of the action
space: they measure how much the data actually says about the joint behaviour.

Usage:
  python scripts/measure_joint_coverage.py
  python scripts/measure_joint_coverage.py --sources smac grid
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.paths import PROJECT_ROOT, resolve_path

SMAC_SCENARIOS = [
    # scenario, dataset, controlled agents (recorded in the vault), enemies in the map
    ("2s3z", "Medium", 5, 3),
    ("5m_vs_6m", "Medium", 5, 6),
    ("6h_vs_8z", "Medium", 6, 8),
]


def _load_smac_tensors(source: str, env_name: str, scenario: str, dataset: str) -> Dict[str, np.ndarray]:
    """Read the action/state tensors of one vault dataset without building obs."""
    from flashbax.vault import Vault

    import jax

    jax.config.update("jax_platform_name", "cpu")
    buffer_state = Vault(
        vault_name=f"{source}/{env_name}/{scenario}.vlt",
        vault_uid=dataset,
        rel_dir=str(PROJECT_ROOT / "vaults"),
    ).read()
    raw = jax.tree.map(lambda x: np.asarray(x), buffer_state.experience)
    del buffer_state
    return {
        "actions": np.asarray(raw["actions"][0]),
        "states": np.asarray(raw["infos"]["state"][0]),
        "terminals": np.asarray(raw["terminals"][0]),
        "truncations": np.asarray(raw["truncations"][0]),
    }


def _episode_slices(terminals: np.ndarray, truncations: np.ndarray) -> List[Tuple[int, int]]:
    end_flags = (terminals.max(axis=-1) > 0.5) | (truncations.max(axis=-1) > 0.5)
    ends = np.flatnonzero(end_flags)
    starts = np.concatenate([[0], ends[:-1] + 1])
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def coverage_stats(
    episodes: List[Tuple[np.ndarray, np.ndarray]],
    n_agents: int,
    n_actions: int,
) -> Dict[str, float]:
    """Joint vs marginal coverage of one dataset.

    ``episodes`` is a list of ``(actions, states)`` pairs, one per episode, each
    shaped ``[T, n_agents]`` and ``[T, state_dim]``.
    """
    joint_counter: Counter = Counter()
    marginal_counters = [Counter() for _ in range(n_agents)]
    state_joint: Dict[bytes, Counter] = defaultdict(Counter)
    state_counts: Counter = Counter()
    n_transitions = 0
    subset_coverage: List[Dict[str, float]] = []

    for actions, states in episodes:
        for t in range(actions.shape[0]):
            joint = actions[t].reshape(-1).astype(np.int64)
            if joint.shape[0] != n_agents:
                continue
            code = 0
            for i in range(n_agents):
                code = code * n_actions + int(joint[i])
            joint_counter[code] += 1
            for i in range(n_agents):
                marginal_counters[i][int(joint[i])] += 1
            key = np.ascontiguousarray(states[t]).tobytes()
            state_joint[key][code] += 1
            state_counts[key] += 1
            n_transitions += 1

    if n_transitions == 0:
        return {}

    counts = np.asarray(list(joint_counter.values()), dtype=np.float64)
    probs = counts / counts.sum()
    entropy = float(-(probs * np.log(probs)).sum())
    space = float(n_actions ** n_agents)

    marginal_coverages = []
    for counter in marginal_counters:
        total = sum(counter.values())
        marginal_coverages.append(len(counter) / float(n_actions) if total else 0.0)

    # State-conditioned joint uncertainty: only over states seen at least twice,
    # because a state seen once carries no information about the joint behaviour.
    cond_entropies: List[float] = []
    cond_support: List[int] = []
    for key, counter in state_joint.items():
        if state_counts[key] < 2:
            continue
        c = np.asarray(list(counter.values()), dtype=np.float64)
        p = c / c.sum()
        cond_entropies.append(float(-(p * np.log(p)).sum()))
        cond_support.append(len(counter))

    return {
        "n_agents": n_agents,
        "n_actions": n_actions,
        "n_transitions": int(n_transitions),
        "joint_space_size": space,
        "n_distinct_joint_actions": int(len(joint_counter)),
        "joint_coverage": float(len(joint_counter) / space),
        "joint_action_entropy_nats": entropy,
        "effective_joint_coverage": float(np.exp(entropy)),
        "effective_joint_coverage_frac": float(np.exp(entropy) / space),
        "marginal_coverage_mean": float(np.mean(marginal_coverages)) if marginal_coverages else 0.0,
        "marginal_coverage_min": float(np.min(marginal_coverages)) if marginal_coverages else 0.0,
        "n_states_repeated": int(len(cond_entropies)),
        "state_conditioned_joint_entropy_mean": (
            float(np.mean(cond_entropies)) if cond_entropies else 0.0
        ),
        "state_conditioned_joint_entropy_max": (
            float(np.max(cond_entropies)) if cond_entropies else 0.0
        ),
        "state_conditioned_joint_support_mean": (
            float(np.mean(cond_support)) if cond_support else 0.0
        ),
        "state_conditioned_joint_support_max": (
            float(np.max(cond_support)) if cond_support else 0.0
        ),
        "subset_coverage": subset_coverage,
    }


def subset_coverage_curve(
    episodes: List[Tuple[np.ndarray, np.ndarray]], n_agents: int, n_actions: int
) -> List[Dict[str, float]]:
    """Coverage of the joint action space of the *first k* agents, k = 1..n_agents.

    Taking nested subsets of the agents of one dataset isolates the effect of the
    agent count from every other property of the task: the episodes, the states
    and the behaviour policy are exactly the same for every k.
    """
    counters: List[Counter] = [Counter() for _ in range(n_agents)]
    for actions, _states in episodes:
        for t in range(actions.shape[0]):
            joint = actions[t].reshape(-1).astype(np.int64)
            if joint.shape[0] != n_agents:
                continue
            for k in range(1, n_agents + 1):
                code = 0
                for i in range(k):
                    code = code * n_actions + int(joint[i])
                counters[k - 1][code] += 1
    out = []
    for k in range(1, n_agents + 1):
        counter = counters[k - 1]
        counts = np.asarray(list(counter.values()), dtype=np.float64)
        probs = counts / counts.sum()
        entropy = float(-(probs * np.log(probs)).sum())
        space = float(n_actions ** k)
        out.append(
            {
                "k_agents": k,
                "n_distinct": int(len(counter)),
                "space": space,
                "coverage": float(len(counter) / space),
                "effective": float(np.exp(entropy)),
                "effective_frac": float(np.exp(entropy) / space),
                "entropy_nats": entropy,
            }
        )
    return out


def smac_stats(dataset: str = "Medium") -> List[Dict[str, float]]:
    out = []
    for scenario, ds, expected_agents, n_enemies in SMAC_SCENARIOS:
        print(f"[smac] loading {scenario}/{ds} ...", flush=True)
        tensors = _load_smac_tensors("cfcql", "smac_v1", scenario, ds)
        slices = _episode_slices(tensors["terminals"], tensors["truncations"])
        n_agents = int(tensors["actions"].shape[1])
        n_actions = int(tensors["actions"].max()) + 1
        episodes = [
            (tensors["actions"][s : e + 1], tensors["states"][s : e + 1]) for s, e in slices
        ]
        stats = coverage_stats(episodes, n_agents, n_actions)
        stats["subset_coverage"] = subset_coverage_curve(episodes, n_agents, n_actions)
        stats.update(
            {
                "source": "smac_v1",
                "scenario": scenario,
                "dataset": ds,
                "n_controlled_agents": n_agents,
                "n_enemy_agents": n_enemies,
                "team_size": n_agents + n_enemies,
                "expected_agents_match": bool(n_agents == expected_agents),
            }
        )
        print(json.dumps({k: v for k, v in stats.items() if k != "subset_coverage"}, indent=2), flush=True)
        out.append(stats)
        del tensors, episodes
    return out


def grid_stats(root: str) -> List[Dict[str, float]]:
    out = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name, "offline.npz")
        if not os.path.isfile(path):
            continue
        payload = np.load(path)
        actions = payload["actions"]
        filled = payload["filled"]
        n_agents = actions.shape[2]
        n_actions = int(actions[filled[..., 0] > 0.5].max()) + 1
        episodes = []
        for i in range(actions.shape[0]):
            length = int(filled[i, :-1, 0].sum())
            episodes.append((actions[i, :length], payload["state"][i, :length]))
        stats = coverage_stats(episodes, n_agents, n_actions)
        stats["subset_coverage"] = subset_coverage_curve(episodes, n_agents, n_actions)
        stats.update({"source": "grid_sync", "scenario": name, "dataset": "scripted"})
        out.append(stats)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", default=["smac", "grid"])
    parser.add_argument("--out", default=str(PROJECT_ROOT / "logs" / "grid_sync_m" / "joint_coverage.json"))
    args = parser.parse_args()

    all_stats: List[Dict[str, float]] = []
    if "smac" in args.sources:
        all_stats.extend(smac_stats())
    if "grid" in args.sources:
        all_stats.extend(grid_stats(str(PROJECT_ROOT / "data" / "grid_sync")))

    out_path = resolve_path(args.out)
    assert out_path is not None
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(all_stats, handle, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
