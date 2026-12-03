#!/usr/bin/env python3
"""Numerical checks for SAGE skill-guided retention."""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.vault_dataset import EpisodeDataset, EpisodeDatasetStats
from sage.contradiction import ContradictionSignal
from sage.discovery import SkillDiscovery
from sage.envelope import SAGEEnvelope
from sage.learner import SAGELearner
from sage.replay import SkillReplay, build_skill_data, take_episodes

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'PASS' if condition else 'FAIL'}] {name}{' -- ' + detail if detail else ''}")
    if not condition:
        FAILURES.append(name)


def synthetic_dataset() -> EpisodeDataset:
    torch.manual_seed(7)
    episodes, length, agents, actions, obs_dim, state_dim = 8, 9, 3, 5, 6, 10
    obs = torch.randn(episodes, length, agents, obs_dim)
    action = torch.randint(0, actions, (episodes, length, agents, 1))
    state = torch.randn(episodes, length, state_dim)
    filled = torch.zeros(episodes, length, 1)
    filled[:, :7] = 1.0
    terminated = torch.zeros(episodes, length, 1)
    terminated[:, 6:] = 1.0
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
            total_filled_steps=episodes * 7,
            median_episode_length=7.0,
            n_agents=agents,
            obs_dim=obs_dim,
            state_dim=state_dim,
            n_actions=actions,
        ),
    )


def make_discovery(stats) -> SkillDiscovery:
    return SkillDiscovery(
        n_agents=stats.n_agents,
        n_actions=stats.n_actions,
        obs_dim=stats.obs_dim,
        state_dim=stats.state_dim,
        n_skills=4,
        latent_dim=6,
        hidden_dim=12,
        segment_length=3,
        beta=0.0,
        usage_weight=0.01,
        lambda_local=1.0,
        temperature=1.0,
        add_agent_id=True,
        device="cpu",
        local_objective="kl",
    )


def make_learner(stats, discovery, **overrides) -> SAGELearner:
    kwargs = dict(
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
        device="cpu",
    )
    kwargs.update(overrides)
    return SAGELearner(**kwargs)


def check_contradiction() -> None:
    initial = ContradictionSignal(2)
    check(
        "zero insertions leave full retention and unit denominator",
        bool((initial.weights == 1.0).all()) and initial.denominator == 1.0,
    )
    initial.set_baselines(np.array([1.0, 4.0]))
    initial.insert(np.array([0, 1, 1, 1]), np.array([2.0, 8.0, 8.0, 8.0]))
    initial.update_weights()
    check(
        "frequency-weighted null gives sigma one for unequal skill frequencies",
        np.allclose(initial.sigma, 1.0) and np.isclose(initial.denominator, 2.0),
        f"sigma={initial.sigma} denominator={initial.denominator}",
    )

    signal = ContradictionSignal(2, ema_rate=0.1, shrinkage_count=1000)
    signal.set_baselines(np.ones(2))
    for _ in range(100):
        signal.insert(np.array([0, 1]), np.array([100.0, 1.0]))
    signal.update_weights()
    check(
        "contradicted skill is demoted and uncontradicted skill is retained",
        signal.weights[0] < 1.0 and signal.weights[1] == 1.0,
        f"sigma={signal.sigma} weights={signal.weights}",
    )
    held = float(signal.weights[0])
    signal.insert(np.array([1]), np.array([1.0]))
    signal.update_weights()
    check("non-firing skill holds its last weight", signal.weights[0] == held)
    for _ in range(1000):
        signal.insert(np.array([0]), np.array([1.0]))
    signal.update_weights()
    check("fresh low-error samples re-promote a demoted skill", signal.weights[0] > held)
    restored = ContradictionSignal(2)
    restored.load_state_dict(signal.state_dict())
    check(
        "contradiction state round-trips",
        np.allclose(restored.weights, signal.weights)
        and np.array_equal(restored.counts, signal.counts)
        and np.isclose(restored.denominator, signal.denominator),
    )


def check_envelope() -> None:
    envelope = SAGEEnvelope()
    check(
        "offline fraction follows the front-loaded schedule",
        envelope.offline_fraction(0, 1000) == 0.5
        and np.isclose(envelope.offline_fraction(200, 1000), 0.1)
        and np.isclose(envelope.offline_fraction(1000, 1000), 0.1),
    )
    check(
        "base protection decays over the full horizon",
        envelope.base_protection(0, 1000) == 0.1
        and np.isclose(envelope.base_protection(1000, 1000), 0.01),
    )
    for index in range(10):
        envelope.update(1.0 if index < 5 else 0.0, 50, 1000)
    check("early degradation raises the feedback gain", np.isclose(envelope.gain, 1.5))
    plateau = SAGEEnvelope()
    for _ in range(10):
        plateau.update(0.5, 600, 1000)
    check("late plateau lowers the feedback gain", np.isclose(plateau.gain, 0.8))


def main() -> None:
    torch.manual_seed(7)
    dataset = synthetic_dataset()
    stats = dataset.stats
    discovery = make_discovery(stats)
    optimizer = torch.optim.Adam(discovery.parameters(), lr=1e-3)
    batch = dataset.sample(4, np.random.default_rng(1), device="cpu")
    losses = discovery(batch, diagnostic=True)
    check("categorical discovery loss is finite", bool(torch.isfinite(losses["loss"])))
    check(
        "decoder samples ordered held-out teammate pairs",
        bool((losses["source_agents"] != losses["target_agents"]).all()),
    )
    check(
        "Gumbel-ST produces one-hot skills",
        bool(((losses["z"] == 0) | (losses["z"] == 1)).all())
        and bool((losses["z"].sum(dim=-1) == 1).all()),
    )
    check(
        "soft local distillation remains probabilistic",
        bool(torch.isfinite(losses["local_loss"]))
        and 0.0 <= float(losses["local_mean_max"]) <= 1.0,
    )
    optimizer.zero_grad()
    losses["loss"].backward()
    check(
        "discovery gradients reach both encoders, decoder and embeddings",
        any(p.grad is not None for p in discovery.global_encoder.parameters())
        and any(p.grad is not None for p in discovery.local_encoder.parameters())
        and any(p.grad is not None for p in discovery.decoder.parameters())
        and discovery.skill_embedding.weight.grad is not None,
    )
    optimizer.step()
    discovery.freeze()
    embeddings = discovery.execution_embeddings(batch)
    check(
        "execution embeddings are agent-averaged convex combinations",
        embeddings.shape == (4, stats.max_seq_length, discovery.latent_dim)
        and bool(torch.isfinite(embeddings).all()),
    )
    skill_data = build_skill_data(dataset, discovery, batch_size=3)
    replay = SkillReplay(dataset, skill_data, n_skills=4)
    probabilities = replay.probabilities(torch.ones(4), rho_min=0.05)
    check("replay probabilities are normalized", np.isclose(probabilities.sum(), 1.0))
    check(
        "replay respects the floor for nonempty skills",
        all(probabilities[z] > 0 for z, pool in enumerate(replay.transition_pools) if len(pool)),
    )
    skill_batch = replay.sample(4, probabilities, np.random.default_rng(4), torch.device("cpu"))
    check(
        "offline replay carries labels and soft execution conditions",
        skill_batch["skills"].shape == skill_batch["obs"].shape[:2]
        and skill_batch["execution_embeddings"].shape
        == (4, stats.max_seq_length, discovery.latent_dim),
    )

    learner = make_learner(stats, discovery)
    check("skill embeddings are frozen", not learner.skill_embedding.weight.requires_grad)
    initial = learner.train_on_batch(
        skill_batch, offline_bs=0, protection_weight=0.0, cql_weight=0.0
    )
    check("soft-conditioned TD-lambda update is finite", np.isfinite(initial["loss"]))
    learner.train_behaviour(dataset, cache_path=None, batch_size=4)
    cql_logs = learner.train_on_batch(
        skill_batch, offline_bs=0, protection_weight=0.0, cql_weight=0.1
    )
    check("soft-conditioned CFCQL loss is finite", np.isfinite(cql_logs["cql_loss"]))

    td2, insertion_mask, insertion_skills = learner.insertion_td2(skill_batch)
    check(
        "insertion TD has one value per valid transition",
        td2.shape == insertion_skills.shape
        and int(insertion_mask.sum()) == 4 * 7
        and bool(torch.isfinite(td2[insertion_mask]).all()),
    )
    relabelled = dict(skill_batch)
    relabelled["skills"] = (skill_batch["skills"] + 1) % 4
    relabelled_td2, _, _ = learner.insertion_td2(relabelled)
    check(
        "global retention labels do not alter execution-conditioned TD",
        torch.equal(td2, relabelled_td2),
    )
    shifted = dict(skill_batch)
    shifted["execution_embeddings"] = skill_batch["execution_embeddings"].clone()
    shifted["execution_embeddings"][:, 1:] += 0.25
    shifted_td2, _, _ = learner.insertion_td2(shifted)
    check(
        "insertion TD uses next-state execution embeddings",
        not torch.allclose(td2[:, 0], shifted_td2[:, 0]),
    )
    inserted = learner.record_insertions(insertion_skills[insertion_mask], td2[insertion_mask])
    check("insertion statistics count each transition once", inserted == 28)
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
    )
    protected = learner.train_on_batch(
        skill_batch, offline_bs=2, protection_weight=0.1, cql_weight=0.0
    )
    check("soft-conditioned weighted KL update is finite", np.isfinite(protected["loss"]))

    raw_learner = make_learner(
        stats,
        discovery,
        raw_cql=True,
        moderate_lambda=False,
        cql_weight=0.1,
        num_ood_actions=4,
    )
    raw_logs = raw_learner.train_on_batch(skill_batch, protection_weight=0.0)
    check("soft-conditioned raw CQL loss is finite", np.isfinite(raw_logs["cql_loss"]))

    calibration = take_episodes(dataset, torch.arange(dataset.n_episodes))
    calibration["execution_embeddings"] = replay.execution_embeddings
    calibration["skills"] = replay.episode_skills.clone()
    calibration["skills"][:, :-1] = (
        torch.arange(stats.max_seq_length - 1).unsqueeze(0) % 4
    )
    baseline_logs = learner.calibrate_td_baselines(calibration)
    learner.reset_online_state()
    check(
        "offline calibration covers every skill and resets online weights",
        learner.td_baselines_ready
        and len(baseline_logs) == 4
        and bool((learner.skill_weights == 1.0).all()),
    )

    observations = {
        f"agent_{i}": np.random.randn(stats.obs_dim).astype(np.float32) for i in range(3)
    }
    legals = {f"agent_{i}": np.ones(stats.n_actions, dtype=np.int64) for i in range(3)}
    rollout_state = learner.new_episode_state()
    conditioned_inputs = []

    def capture_input(_, inputs, __):
        conditioned_inputs.append(inputs[0][:, -learner.skill_dim :].detach().clone())

    handle = learner.q_network.register_forward_hook(capture_input)
    chosen = learner.select_actions_eval(observations, legals, 0.0, state=rollout_state)
    handle.remove()
    check(
        "decentralized inference stores a continuous execution embedding",
        rollout_state["execution_embedding"].shape == (learner.skill_dim,),
    )
    check(
        "decentralized actions are legal",
        len(chosen) == 3 and all(0 <= a < 5 for a in chosen.values()),
    )
    check(
        "every agent network uses the same soft execution embedding",
        len(conditioned_inputs) == 3
        and all(torch.equal(conditioned_inputs[0], value) for value in conditioned_inputs[1:]),
    )
    payload = learner.state_dicts()
    check(
        "reference, baselines, contradiction and envelope are checkpointed",
        "offline_q_network" in payload
        and "sage_td_baseline_skills" in payload
        and "sage_contradiction" in payload
        and "sage_envelope" in payload
        and "skill_embeddings" in payload,
    )
    check_contradiction()
    check_envelope()
    if FAILURES:
        raise SystemExit("SAGE selftest failed: " + ", ".join(FAILURES))
    print("All SAGE selftests passed")


if __name__ == "__main__":
    main()
