#!/usr/bin/env python3
"""Numerical checks for SAGE skill discovery, replay, CMC, and protection."""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.vault_dataset import EpisodeDataset, EpisodeDatasetStats
from sage.discovery import SkillDiscovery
from sage.learner import SAGELearner
from sage.replay import SkillReplay, build_skill_data

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'PASS' if condition else 'FAIL'}] {name}{' -- ' + detail if detail else ''}")
    if not condition:
        FAILURES.append(name)


def synthetic_dataset() -> EpisodeDataset:
    torch.manual_seed(7)
    episodes, length, agents, actions, obs_dim, state_dim = 8, 8, 3, 5, 6, 9
    obs = torch.randn(episodes, length, agents, obs_dim)
    action = torch.randint(0, actions, (episodes, length, agents, 1))
    state = torch.randn(episodes, length, state_dim)
    filled = torch.zeros(episodes, length, 1)
    filled[:, :6] = 1.0
    terminated = torch.zeros(episodes, length, 1)
    terminated[:, 5:] = 1.0
    return EpisodeDataset(
        obs=obs,
        actions=action,
        state=state,
        avail_actions=torch.ones(episodes, length, agents, actions, dtype=torch.bool),
        reward=torch.randn(episodes, length, 1),
        terminated=terminated,
        filled=filled,
        stats=EpisodeDatasetStats(
            n_episodes=episodes,
            max_seq_length=length,
            total_filled_steps=episodes * 6,
            median_episode_length=6.0,
            n_agents=agents,
            obs_dim=obs_dim,
            state_dim=state_dim,
            n_actions=actions,
        ),
    )


def main() -> None:
    dataset = synthetic_dataset()
    stats = dataset.stats
    discovery = SkillDiscovery(
        n_agents=stats.n_agents,
        n_actions=stats.n_actions,
        obs_dim=stats.obs_dim,
        state_dim=stats.state_dim,
        n_skills=4,
        embedding_dim=6,
        hidden_dim=12,
        segment_length=3,
        commitment_weight=0.25,
        distillation_weight=1.0,
        add_agent_id=True,
        device="cpu",
    )
    optimizer = torch.optim.Adam(discovery.parameters(), lr=1e-3)
    batch = dataset.sample(4, np.random.default_rng(1), device="cpu")
    losses = discovery(batch)
    check("discovery loss is finite", bool(torch.isfinite(losses["loss"])), str(losses))
    optimizer.zero_grad()
    losses["loss"].backward()
    check(
        "discovery gradients reach global and local encoders",
        any(p.grad is not None for p in discovery.global_encoder.parameters())
        and any(p.grad is not None for p in discovery.local_encoder.parameters()),
    )
    optimizer.step()
    discovery.freeze()
    skill_data = build_skill_data(
        dataset, discovery, n_skills=4, probe_size=5, seed=3, batch_size=3
    )
    replay = SkillReplay(dataset, skill_data, n_skills=4)
    probabilities = replay.probabilities(torch.ones(4), rho_min=0.05)
    check("replay probabilities are normalized", np.isclose(probabilities.sum(), 1.0), str(probabilities))
    check(
        "replay probabilities respect the floor on nonempty skills",
        all(probabilities[z] > 0 for z, pool in enumerate(replay.transition_pools) if len(pool)),
        str(replay.skill_counts()),
    )
    skill_batch = replay.sample(4, probabilities, np.random.default_rng(4), torch.device("cpu"))
    check(
        "sampled labels match the padded batch",
        skill_batch["skills"].shape == skill_batch["obs"].shape[:2],
        str(skill_batch["skills"].shape),
    )
    learner = SAGELearner(
        n_agents=stats.n_agents,
        n_actions=stats.n_actions,
        obs_dim=stats.obs_dim,
        state_dim=stats.state_dim,
        discovery=discovery,
        recurrent_layer_dim=12,
        mixer_embed_dim=8,
        mixer_hyper_dim=12,
        learning_rate=1e-3,
        cql_weight=0.0,
        max_behaviour_filled_steps=128,
        validity_interval=1,
        device="cpu",
    )
    initial = learner.train_on_batch(
        skill_batch, offline_bs=0, protection_weight=0.0, cql_weight=0.0
    )
    check("conditioned TD-lambda update is finite", np.isfinite(initial["loss"]), str(initial))
    learner.train_behaviour(dataset, cache_path=None, batch_size=4)
    cql_logs = learner.train_on_batch(
        skill_batch, offline_bs=0, protection_weight=0.0, cql_weight=0.1
    )
    check("conditioned CFCQL loss is finite", np.isfinite(cql_logs["cql_loss"]), str(cql_logs))
    learner.freeze_reference()
    with torch.no_grad():
        mac_out = learner._forward_qs(skill_batch)
        mask = skill_batch["filled"][:, :-1].float()
        protection_before, _ = learner._protection_loss(skill_batch, mac_out, mask, 2)
        for parameter in learner.mixer.parameters():
            parameter.mul_(3.0)
        protection_after, _ = learner._protection_loss(skill_batch, mac_out, mask, 2)
    check(
        "policy KL is independent of mixer scaling",
        torch.allclose(protection_before, protection_after),
        f"before={protection_before.item()} after={protection_after.item()}",
    )
    protected = learner.train_on_batch(
        skill_batch, offline_bs=2, protection_weight=0.1, cql_weight=0.0
    )
    check("validity-weighted KL update is finite", np.isfinite(protected["loss"]), str(protected))
    raw_learner = SAGELearner(
        n_agents=stats.n_agents,
        n_actions=stats.n_actions,
        obs_dim=stats.obs_dim,
        state_dim=stats.state_dim,
        discovery=discovery,
        recurrent_layer_dim=12,
        mixer_embed_dim=8,
        mixer_hyper_dim=12,
        raw_cql=True,
        moderate_lambda=False,
        cql_weight=0.1,
        num_ood_actions=4,
        device="cpu",
    )
    raw_logs = raw_learner.train_on_batch(skill_batch, protection_weight=0.0)
    check("conditioned raw CQL loss is finite", np.isfinite(raw_logs["cql_loss"]), str(raw_logs))
    validity = learner.update_validity(replay, force=True)
    check("CMC update returns every skill", all(f"sage/cmc_z{z}" in validity for z in range(4)))
    check(
        "validity stays in [0, 1]",
        bool(((learner.validity >= 0) & (learner.validity <= 1)).all()),
        str(learner.validity),
    )
    observations = {f"agent_{i}": np.random.randn(stats.obs_dim).astype(np.float32) for i in range(3)}
    legals = {f"agent_{i}": np.ones(stats.n_actions, dtype=np.int64) for i in range(3)}
    rollout_state = learner.new_episode_state()
    chosen = learner.select_actions_eval(observations, legals, 0.0, state=rollout_state)
    check("decentralized inference emits one shared skill", isinstance(rollout_state.get("skill"), int))
    check("decentralized actions are legal", len(chosen) == 3 and all(0 <= a < 5 for a in chosen.values()))
    payload = learner.state_dicts()
    check("reference and validity are checkpointed", "offline_q_network" in payload and "sage_validity" in payload)
    if FAILURES:
        raise SystemExit("SAGE selftest failed: " + ", ".join(FAILURES))
    print("All SAGE selftests passed")


if __name__ == "__main__":
    main()
