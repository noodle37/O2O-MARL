"""Offline discovery/pretraining and online fine-tuning for SAGE."""

from __future__ import annotations

import os
from collections import deque
from typing import Any, Dict, Optional

import numpy as np
import torch

from data.vault_dataset import EpisodeDataset, print_dataset_stats
from sage.discovery import SkillDiscovery
from sage.envelope import SAGEEnvelope
from sage.learner import SAGELearner
from sage.replay import SkillData, SkillReplay, build_skill_data, take_episodes
from training.evaluation import evaluate
from training.factory import load_vault_dataset, make_env, make_logger
from training.rollout import collect_parallel, merge_offline_online, stack_episodes
from utils.checkpoint import (
    load_qmix_checkpoint,
    load_resume_state,
    save_qmix_checkpoint,
    save_resume_state,
)
from utils.paths import resolve_path

_VERSION = "sage_categorical_soft_v1"


def _seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _discovery(cfg: Dict[str, Any], dataset: EpisodeDataset) -> SkillDiscovery:
    block = cfg.get("sage") or {}
    system = cfg["system"]
    stats = dataset.stats
    return SkillDiscovery(
        n_agents=stats.n_agents,
        n_actions=stats.n_actions,
        obs_dim=stats.obs_dim,
        state_dim=stats.state_dim,
        n_skills=int(block.get("n_skills", 16)),
        latent_dim=int(block.get("latent_dim", 32)),
        hidden_dim=int(block.get("discovery_hidden_dim", 64)),
        segment_length=int(block.get("segment_length", 10)),
        beta=float(block.get("beta", 0.0)),
        usage_weight=float(block.get("usage_weight", 0.01)),
        lambda_local=float(block.get("lambda_local", 1.0)),
        temperature=float(block.get("temperature", 1.0)),
        add_agent_id=bool(system.get("add_agent_id_to_obs", True)),
        device=str(system.get("device", "cuda")),
        local_objective="kl",
    )


def _artifact_paths(cfg: Dict[str, Any]) -> tuple[str, str]:
    block = cfg.get("sage") or {}
    directory = resolve_path(cfg.get("checkpoint_dir"))
    discovery = resolve_path(block.get("discovery_path"))
    skill_data = resolve_path(block.get("skill_data_path"))
    discovery = discovery or os.path.join(
        directory, f"sage_categorical_discovery_seed{cfg['seed']}.pt"
    )
    skill_data = skill_data or os.path.join(
        directory, f"sage_categorical_skill_data_seed{cfg['seed']}.pt"
    )
    return discovery, skill_data


def _log_params(
    cfg: Dict[str, Any],
    logger,
    dataset: EpisodeDataset,
    replay: Optional[SkillReplay],
    *,
    phase: str,
) -> None:
    block = cfg.get("sage") or {}
    system = cfg.get("system") or {}
    row: Dict[str, Any] = {"phase": phase, "t_env": 0.0, "sage_param/version": _VERSION}
    for key, value in sorted(block.items()):
        if isinstance(value, (int, float, bool)):
            row[f"sage_param/{key}"] = float(value)
        else:
            row[f"sage_param/{key}"] = str(value)
    for key in (
        "learning_rate",
        "recurrent_layer_dim",
        "mixer_embed_dim",
        "mixer_hyper_dim",
        "discount",
        "td_lambda",
        "target_update_interval",
        "grad_norm_clip",
        "raw_cql",
        "moderate_lambda",
        "cql_weight",
        "online_cql_weight",
        "num_ood_actions",
        "softmax_temp",
        "mixing_ratio",
        "eps_start",
        "eps_min",
        "eps_decay_steps",
    ):
        if key in system:
            value = system[key]
            row[f"system_param/{key}"] = (
                float(value) if isinstance(value, (int, float, bool)) else str(value)
            )
    stats = dataset.stats
    row["data/n_episodes"] = float(stats.n_episodes)
    row["data/total_filled_steps"] = float(stats.total_filled_steps)
    row["data/n_agents"] = float(stats.n_agents)
    row["data/n_actions"] = float(stats.n_actions)
    row["data/obs_dim"] = float(stats.obs_dim)
    row["data/state_dim"] = float(stats.state_dim)
    if replay is not None:
        for skill, count in enumerate(replay.skill_counts()):
            row[f"sage_param/transitions_z{skill}"] = float(count)
    logger.write(row, force=True)


def _prepare_discovery(
    cfg: Dict[str, Any], dataset: EpisodeDataset, logger
) -> tuple[SkillDiscovery, SkillReplay]:
    block = cfg.get("sage") or {}
    discovery_path, skill_data_path = _artifact_paths(cfg)
    os.makedirs(os.path.dirname(discovery_path), exist_ok=True)
    os.makedirs(os.path.dirname(skill_data_path), exist_ok=True)
    model = _discovery(cfg, dataset)
    if os.path.isfile(discovery_path):
        payload = torch.load(discovery_path, map_location=model.device, weights_only=False)
        if payload.get("version") != _VERSION:
            raise ValueError(f"Discovery artifact is not {_VERSION}: {discovery_path}")
        model.load_state_dict(payload["model"])
        print(f"[sage] loaded discovery {discovery_path}", flush=True)
    else:
        updates = int(block.get("discovery_updates", 5000))
        batch_size = int(block.get("discovery_batch_size", 64))
        optimizer = torch.optim.Adam(
            model.parameters(), lr=float(block.get("discovery_learning_rate", 5e-4))
        )
        rng = np.random.default_rng(int(cfg["seed"]) + 31)
        model.train()
        for update in range(updates):
            batch = dataset.sample(batch_size, rng, device=model.device)
            optimizer.zero_grad()
            losses = model(batch)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            if update % 100 == 0 or update + 1 == updates:
                row = {
                    f"sage_discovery/{key}": float(value.item())
                    for key, value in losses.items()
                    if value.dim() == 0
                }
                row["sage_discovery/update"] = float(update + 1)
                mass = losses["responsibility_mass"]
                counts = losses["skill_counts"]
                for skill in range(model.n_skills):
                    row[f"sage_discovery/resp_mass_z{skill}"] = float(mass[skill].item())
                    row[f"sage_discovery/skill_count_z{skill}"] = float(counts[skill].item())
                logger.write(row, force=True)
                print(f"[sage] discovery update={update + 1}/{updates} {row}", flush=True)
        torch.save(
            {
                "version": _VERSION,
                "model": model.state_dict(),
                "n_skills": model.n_skills,
                "segment_length": model.segment_length,
            },
            discovery_path,
        )
        print(f"[sage] saved discovery {discovery_path}", flush=True)
    model.freeze()
    if os.path.isfile(skill_data_path):
        payload = torch.load(skill_data_path, map_location="cpu", weights_only=False)
        if payload.get("version") != _VERSION:
            raise ValueError(f"Skill data artifact is not {_VERSION}: {skill_data_path}")
        skill_data = SkillData.from_dict(payload)
        expected = (dataset.n_episodes, dataset.stats.max_seq_length)
        if tuple(skill_data.episode_skills.shape) != expected:
            raise ValueError(
                f"SAGE skill labels have shape {tuple(skill_data.episode_skills.shape)}, "
                f"expected {expected}"
            )
        expected_embeddings = (*expected, model.latent_dim)
        if tuple(skill_data.execution_embeddings.shape) != expected_embeddings:
            raise ValueError(
                "SAGE execution embeddings have shape "
                f"{tuple(skill_data.execution_embeddings.shape)}, expected {expected_embeddings}"
            )
        print(f"[sage] loaded skill data {skill_data_path}", flush=True)
    else:
        skill_data = build_skill_data(
            dataset,
            model,
            batch_size=int(block.get("label_batch_size", 64)),
        )
        torch.save(skill_data.state_dict(), skill_data_path)
        print(f"[sage] saved skill data {skill_data_path}", flush=True)
    replay = SkillReplay(dataset, skill_data, model.n_skills)
    counts = replay.skill_counts()
    print(f"[sage] transition counts per skill={counts}", flush=True)
    empty = [skill for skill, count in enumerate(counts) if count == 0]
    if empty:
        raise RuntimeError(f"Discovery produced empty skills without TD baselines: {empty}")
    return model, replay


def _envelope(block: Dict[str, Any]) -> SAGEEnvelope:
    return SAGEEnvelope(
        offline_start=float(block.get("offline_fraction_start", 0.5)),
        offline_end=float(block.get("offline_fraction_end", 0.1)),
        early_fraction=float(block.get("early_fraction", 0.2)),
        protection_start=float(block.get("protection_weight_start", 0.1)),
        protection_end=float(block.get("protection_weight_end", 0.01)),
        late_fraction=float(block.get("late_fraction", 0.5)),
        degrading_delta=float(block.get("degrading_delta", -0.02)),
        plateau_delta=float(block.get("plateau_delta", 0.005)),
        feedback=bool(block.get("eval_feedback", True)),
    )


def _learner(
    cfg: Dict[str, Any], dataset: EpisodeDataset, discovery: SkillDiscovery
) -> SAGELearner:
    system = cfg["system"]
    block = cfg.get("sage") or {}
    stats = dataset.stats
    return SAGELearner(
        n_agents=stats.n_agents,
        n_actions=stats.n_actions,
        obs_dim=stats.obs_dim,
        state_dim=stats.state_dim,
        discovery=discovery,
        recurrent_layer_dim=int(system.get("recurrent_layer_dim", 64)),
        mixer_embed_dim=int(system.get("mixer_embed_dim", 32)),
        mixer_hyper_dim=int(system.get("mixer_hyper_dim", 64)),
        learning_rate=float(system.get("learning_rate", 1e-3)),
        gamma=float(system.get("discount", 0.99)),
        td_lambda=float(system.get("td_lambda", 0.6)),
        grad_norm_clip=float(system.get("grad_norm_clip", 10.0)),
        target_update_interval=int(system.get("target_update_interval", 200)),
        batch_size_run=int(cfg.get("batch_size_run", 1)),
        add_agent_id_to_obs=bool(system.get("add_agent_id_to_obs", True)),
        raw_cql=bool(system.get("raw_cql", False)),
        moderate_lambda=bool(system.get("moderate_lambda", True)),
        cql_weight=float(system.get("cql_weight", 50.0)),
        num_ood_actions=int(system.get("num_ood_actions", 100)),
        softmax_temp=float(system.get("softmax_temp", 0.5)),
        max_behaviour_filled_steps=int(system.get("max_behaviour_filled_steps", 500_000)),
        alpha=float(block.get("alpha", 1.0)),
        protection_weight=float(block.get("protection_weight_start", 0.1)),
        ema_rate=float(block.get("ema_rate", 0.1)),
        rho_min=float(block.get("rho_min", 0.01)),
        shrinkage_count=int(block.get("shrinkage_count", 1000)),
        envelope=_envelope(block),
        device=str(system.get("device", "cuda")),
    )


def _sample_uniform_with_skills(
    dataset: EpisodeDataset,
    replay: SkillReplay,
    batch_size: int,
    rng: np.random.Generator,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    n = min(batch_size, dataset.n_episodes)
    indices = rng.choice(dataset.n_episodes, size=n, replace=False)
    index_tensor = torch.as_tensor(indices, device=dataset.device, dtype=torch.long)
    batch = take_episodes(dataset, index_tensor, device=device)
    batch["skills"] = replay.episode_skills.index_select(0, index_tensor).to(device)
    batch["execution_embeddings"] = replay.execution_embeddings.index_select(
        0, index_tensor
    ).to(device)
    return batch


def _sample_uniform_offline(
    dataset: EpisodeDataset,
    replay: SkillReplay,
    batch_size: int,
    rng: np.random.Generator,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    indices = torch.as_tensor(
        rng.integers(0, dataset.n_episodes, size=batch_size),
        device=dataset.device,
        dtype=torch.long,
    )
    batch = take_episodes(dataset, indices, device=device)
    batch["skills"] = replay.episode_skills.index_select(0, indices).to(device)
    batch["execution_embeddings"] = replay.execution_embeddings.index_select(
        0, indices
    ).to(device)
    return batch


def run_sage_offline(cfg: Dict[str, Any]) -> str:
    _seed(int(cfg["seed"]))
    dataset = load_vault_dataset(cfg)
    print_dataset_stats(dataset, label="sage_offline")
    logger = make_logger(cfg)
    discovery, replay = _prepare_discovery(cfg, dataset, logger)
    _log_params(cfg, logger, dataset, replay, phase="sage_params_offline")
    learner = _learner(cfg, dataset, discovery)
    if learner.moderate_lambda:
        learner.train_behaviour(
            dataset,
            cache_path=str(resolve_path(cfg.get("behaviour_cache_dir"))),
            batch_size=int(cfg.get("batch_size", 128)),
        )
    env = make_env(cfg, seed=int(cfg["seed"]))
    rng = np.random.default_rng(int(cfg["seed"]) + 1)
    t_max = int(cfg["t_max"])
    batch_size = int(cfg.get("batch_size", 128))
    test_interval = int(cfg.get("test_interval", 10_000))
    num_eval = int(cfg.get("num_eval_episodes", 32))
    count_updates = bool(cfg.get("count_updates", False))
    checkpoint_dir = resolve_path(cfg.get("checkpoint_dir"))
    save_best = bool(cfg.get("save_best_checkpoint", True))
    best_return = float("-inf")
    best_path: Optional[str] = None
    t_env = 0
    last_test_t = -test_interval

    # Restart support: an interrupted offline phase continues from the last
    # saved state instead of replaying the whole dataset.
    resume_enabled = bool(cfg.get("resume", True))
    resume_path = (
        os.path.join(checkpoint_dir, f"sage_seed{cfg['seed']}_last.pt")
        if checkpoint_dir
        else ""
    )
    if resume_enabled and resume_path and os.path.isfile(resume_path):
        state = load_resume_state(resume_path, learner, map_location=learner.device)
        t_env = int(state["t_env"])
        learner.t_env = t_env
        last_test_t = t_env
        best_return = float(state["extra"].get("best_return", best_return))
        if state.get("rng") is not None:
            rng = state["rng"]
        print(f"[sage] offline resumes from {resume_path} at t_env={t_env}", flush=True)

    while t_env < t_max:
        if test_interval > 0 and t_env - last_test_t >= test_interval:
            last_test_t = t_env
            evaluation = evaluate(env, learner, num_eval, t_env, cfg)
            logger.write(evaluation | {"t_env": t_env, "phase": "sage_offline"}, force=True)
            mean_return = float(evaluation["evaluation/mean_episode_return"])
            if save_best and checkpoint_dir and mean_return > best_return:
                best_return = mean_return
                best_path = save_qmix_checkpoint(
                    checkpoint_dir,
                    learner,
                    include_optimizer=True,
                    extra={"seed": int(cfg["seed"]), "t_env": t_env, "phase": "sage_offline"},
                    default_name=f"sage_seed{cfg['seed']}_best.pt",
                )
            if resume_enabled and resume_path:
                save_resume_state(
                    resume_path,
                    learner,
                    t_env=t_env,
                    rng=rng,
                    extra={
                        "seed": int(cfg["seed"]),
                        "best_return": best_return,
                        "phase": "sage_offline",
                    },
                )
        batch = _sample_uniform_with_skills(dataset, replay, batch_size, rng, learner.device)
        logs = learner.train_on_batch(
            batch,
            t_env=t_env,
            episode_delta=int(cfg.get("batch_size_run", 1)),
            offline_bs=0,
            protection_weight=0.0,
            cql_weight=learner.cql_weight,
        )
        filled = int(batch["filled"][:, :-1].sum().item())
        t_env += 1 if count_updates else filled
        learner.t_env = t_env
        log_every_50 = learner.training_step_ctr % 50 == 0
        logger.write(logs | {"t_env": t_env, "phase": "sage_offline"}, force=log_every_50)
        if log_every_50:
            print(
                f"[sage] offline t_env={t_env} updates={learner.training_step_ctr} "
                f"td={logs['sage/td_loss']:.6g} cql={logs['cql_loss']:.6g}",
                flush=True,
            )
    if test_interval > 0:
        evaluation = evaluate(env, learner, num_eval, t_env, cfg)
        logger.write(evaluation | {"t_env": t_env, "phase": "sage_offline"}, force=True)
        mean_return = float(evaluation["evaluation/mean_episode_return"])
        if save_best and checkpoint_dir and mean_return > best_return:
            best_return = mean_return
            best_path = save_qmix_checkpoint(
                checkpoint_dir,
                learner,
                include_optimizer=True,
                extra={"seed": int(cfg["seed"]), "t_env": t_env, "phase": "sage_offline"},
                default_name=f"sage_seed{cfg['seed']}_best.pt",
            )
    learner.freeze_reference()
    calibration_size = int((cfg.get("sage") or {}).get("calibration_batch_size", 512))
    calibration_rng = np.random.default_rng(int(cfg["seed"]) + 73)
    calibration_probabilities = replay.probabilities(
        torch.ones(learner.n_skills, device=learner.device), 0.0
    )
    calibration_batch = replay.sample(
        calibration_size,
        calibration_probabilities,
        calibration_rng,
        learner.device,
        ensure_each_skill=True,
    )
    baseline_logs = learner.calibrate_td_baselines(calibration_batch)
    logger.write(
        baseline_logs | {"t_env": t_env, "phase": "sage_td_calibration"}, force=True
    )
    final_path = save_qmix_checkpoint(
        checkpoint_dir,
        learner,
        include_optimizer=True,
        extra={"seed": int(cfg["seed"]), "t_env": t_env, "phase": "sage_offline_final"},
        default_name=f"sage_seed{cfg['seed']}.pt",
    )
    print(f"[sage] offline complete t_env={t_env} best={best_path} final={final_path}", flush=True)
    return final_path


def _offline_checkpoint(cfg: Dict[str, Any]) -> str:
    directory = resolve_path(cfg.get("checkpoint_dir"))
    candidates = [
        resolve_path(cfg.get("checkpoint_path")),
        os.path.join(directory, f"sage_seed{cfg['seed']}.pt"),
    ]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f"SAGE online final checkpoint not found; tried {candidates}")


def _stack_insertion_episodes(
    episodes, max_seq: int, device: torch.device
) -> Dict[str, torch.Tensor]:
    batch = stack_episodes(episodes, max_seq, device)
    for row, episode in enumerate(episodes):
        length = len(episode["steps"])
        last = episode["steps"][-1]
        if length >= max_seq or "next_obs" not in last:
            raise ValueError("SAGE insertion batches require the true terminal next state")
        batch["obs"][row, length] = torch.from_numpy(last["next_obs"]).float()
        batch["state"][row, length] = torch.from_numpy(last["next_state"]).float()
        if "next_legals" in last:
            batch["avail_actions"][row, length] = torch.from_numpy(
                last["next_legals"]
            ).bool()
    return batch


def _insert_episodes(learner: SAGELearner, episodes, max_seq: int) -> int:
    if any(
        "insertion_td2_computed" in step
        for episode in episodes
        for step in episode["steps"]
    ):
        raise RuntimeError("Insertion TD was requested for an already inserted transition")
    batch = _stack_insertion_episodes(episodes, max_seq, learner.device)
    partial_skills, confidence = learner.discovery.label(batch)
    skills = partial_skills.new_zeros(batch["obs"].shape[:2])
    skills[:, :-1] = partial_skills
    skills[:, -1] = partial_skills[:, -1]
    for row, episode in enumerate(episodes):
        length = len(episode["steps"])
        if length < max_seq:
            skills[row, length:] = skills[row, length - 1]
    batch["skills"] = skills
    td2, mask, skills = learner.insertion_td2(batch)
    td2_np = td2.detach().cpu().numpy()
    skills_np = skills.detach().cpu().numpy()
    confidence_np = confidence.detach().cpu().numpy()
    for row, episode in enumerate(episodes):
        for index, step in enumerate(episode["steps"]):
            step["skill"] = int(skills_np[row, index])
            step["insertion_global_confidence"] = float(confidence_np[row, index])
            step["insertion_td2"] = float(td2_np[row, index])
            step["insertion_td2_computed"] = True
    return learner.record_insertions(skills[mask], td2[mask])


def _replay_mass(batch: Dict[str, torch.Tensor], offline_bs: int) -> Dict[str, float]:
    if offline_bs <= 0:
        return {}
    mask = batch["filled"][:offline_bs, :-1, 0] > 0.5
    skills = batch["skills"][:offline_bs, :-1]
    total = int(mask.sum().item())
    if total == 0:
        return {}
    return {
        f"sage/replay_mass_z{skill}": float(((skills == skill) & mask).sum().item() / total)
        for skill in range(int(batch["skills"].max().item()) + 1)
    }


def run_sage_online(cfg: Dict[str, Any], offline_ckpt: Optional[str] = None) -> None:
    _seed(int(cfg["seed"]))
    dataset = load_vault_dataset(cfg)
    print_dataset_stats(dataset, label="sage_online_offline_vault")
    logger = make_logger(cfg)
    discovery, replay = _prepare_discovery(cfg, dataset, logger)
    _log_params(cfg, logger, dataset, replay, phase="sage_params_online")
    learner = _learner(cfg, dataset, discovery)
    checkpoint = str(resolve_path(offline_ckpt)) if offline_ckpt else _offline_checkpoint(cfg)
    load_qmix_checkpoint(
        checkpoint,
        learner,
        load_optimizer=bool((cfg.get("sage") or {}).get("load_offline_optimizer", False)),
    )
    learner.target_q_network.load_state_dict(learner.q_network.state_dict())
    learner.target_mixer.load_state_dict(learner.mixer.state_dict())
    learner.reset_online_state()
    if learner.offline_q_network is None or learner.offline_mixer is None:
        raise RuntimeError("SAGE online requires the frozen offline reference networks")
    online_cql = float(cfg["system"].get("online_cql_weight", 0.0))
    if online_cql > 0.0 and learner.moderate_lambda and not learner._behaviour_trained:
        learner.train_behaviour(
            dataset,
            cache_path=str(resolve_path(cfg.get("behaviour_cache_dir"))),
            batch_size=int(cfg.get("batch_size", 128)),
        )

    block = cfg.get("sage") or {}
    rho_min = float(block.get("rho_min", 0.01))
    signal_interval = int(block.get("signal_interval", 100))
    uniform_replay = bool(block.get("uniform_replay", False))
    batch_size = int(cfg.get("batch_size", 128))
    batch_size_run = int(cfg.get("batch_size_run", 1))
    envs = [make_env(cfg, seed=int(cfg["seed"]) + i) for i in range(batch_size_run)]
    eval_env_seed = int(cfg.get("eval_env_seed", 0) or 0)
    eval_env = make_env(cfg, seed=eval_env_seed) if eval_env_seed > 0 else envs[0]
    rng = np.random.default_rng(int(cfg["seed"]) + 1)
    online_buffer = deque(maxlen=int(cfg.get("buffer_size", 5000)))
    t_max = int(cfg["t_max"])
    test_interval = int(cfg.get("test_interval", 10_000))
    num_eval = int(cfg.get("num_eval_episodes", 32))
    count_updates = bool(cfg.get("count_updates", False))
    eps_start = float(cfg["system"].get("eps_start", 1.0))
    eps_min = float(cfg["system"].get("eps_min", 0.05))
    eps_decay = float(cfg["system"].get("eps_decay_steps", 100_000))
    t_env = 0
    online_updates = 0
    last_test_t = -test_interval
    best_return = float("-inf")
    checkpoint_dir = resolve_path(cfg.get("checkpoint_dir"))
    learner.batch_size_run = batch_size_run

    # Restart support: the online phase continues from the last saved state.
    # The live replay buffer is not part of that state, so it refills from
    # fresh rollouts after a restart.
    resume_enabled = bool(cfg.get("resume", True))
    resume_path = (
        os.path.join(checkpoint_dir, f"sage_online_seed{cfg['seed']}_last.pt")
        if checkpoint_dir
        else ""
    )
    if resume_enabled and resume_path and os.path.isfile(resume_path):
        state = load_resume_state(resume_path, learner, map_location=learner.device)
        t_env = int(state["t_env"])
        learner.t_env = t_env
        last_test_t = t_env
        best_return = float(state["extra"].get("best_return", best_return))
        if state.get("rng") is not None:
            rng = state["rng"]
        print(f"[sage] online resumes from {resume_path} at t_env={t_env}", flush=True)
    print(
        f"[sage] online checkpoint={checkpoint} rho_min={rho_min} "
        f"signal_interval={signal_interval} uniform_replay={uniform_replay} "
        f"envelope_feedback={learner.envelope.feedback}",
        flush=True,
    )

    def run_evaluation(phase: str) -> None:
        nonlocal best_return
        evaluation = evaluate(eval_env, learner, num_eval, t_env, cfg)
        learner.envelope.update(float(evaluation["evaluation/win_rate"]), t_env, t_max)
        logger.write(
            evaluation
            | learner.describe()
            | {
                "t_env": t_env,
                "phase": phase,
                "transfer/mode": "sage",
                "sage/lambda_base": learner.envelope.base_protection(t_env, t_max),
                "sage/lambda_total": learner.envelope.protection_weight(t_env, t_max),
                "sage/replay_offline_fraction": learner.envelope.offline_fraction(t_env, t_max),
            },
            force=True,
        )
        mean_return = float(evaluation["evaluation/mean_episode_return"])
        if checkpoint_dir and mean_return > best_return:
            best_return = mean_return
            save_qmix_checkpoint(
                checkpoint_dir,
                learner,
                include_optimizer=True,
                extra={"seed": int(cfg["seed"]), "t_env": t_env, "phase": "sage_online_best"},
                default_name=f"sage_online_seed{cfg['seed']}_best.pt",
            )
        if resume_enabled and resume_path:
            save_resume_state(
                resume_path,
                learner,
                t_env=t_env,
                rng=rng,
                extra={
                    "seed": int(cfg["seed"]),
                    "best_return": best_return,
                    "phase": "sage_online",
                },
            )

    while t_env < t_max:
        if test_interval > 0 and t_env - last_test_t >= test_interval:
            last_test_t = t_env
            run_evaluation("sage_online")
        epsilon = learner.linear_epsilon(t_env, eps_start, eps_min, eps_decay)
        episodes = collect_parallel(envs, learner, epsilon, store_next=True)
        inserted = _insert_episodes(learner, episodes, dataset.stats.max_seq_length)
        if inserted == 0:
            raise RuntimeError("Collected episodes contained no insertion transitions")
        for episode in episodes:
            online_buffer.append(episode)
            if not count_updates:
                t_env += int(episode["length"])
            learner.t_env = t_env
        if len(online_buffer) < batch_size:
            continue
        fraction = learner.envelope.offline_fraction(t_env, t_max)
        offline_bs = int(round(batch_size * fraction))
        offline_bs = min(max(offline_bs, 0), batch_size - 1)
        online_bs = batch_size - offline_bs
        picked = rng.choice(len(online_buffer), size=online_bs, replace=False)
        online_batch = stack_episodes(
            [online_buffer[int(index)] for index in picked],
            dataset.stats.max_seq_length,
            learner.device,
        )
        if offline_bs > 0:
            if uniform_replay:
                offline_batch = _sample_uniform_offline(
                    dataset, replay, offline_bs, rng, learner.device
                )
            else:
                probabilities = replay.probabilities(learner.skill_weights, rho_min)
                offline_batch = replay.sample(offline_bs, probabilities, rng, learner.device)
            train_batch = merge_offline_online(offline_batch, online_batch, fraction)
        else:
            train_batch = online_batch
        logs = learner.train_on_batch(
            train_batch,
            t_env=t_env,
            episode_delta=batch_size_run,
            offline_bs=offline_bs,
            protection_weight=learner.envelope.protection_weight(t_env, t_max),
            cql_weight=online_cql,
        )
        online_updates += 1
        if count_updates:
            t_env += 1
            learner.t_env = t_env
        signal_logs = {}
        if online_updates % signal_interval == 0:
            signal_logs = learner.update_decision_weights()
        row = logs | signal_logs | _replay_mass(train_batch, offline_bs) | {
            "t_env": t_env,
            "online_buffer": len(online_buffer),
            "online_updates": online_updates,
            "sage/replay_offline_fraction": float(fraction),
            "sage/envelope_gain": float(learner.envelope.gain),
            "phase": "sage_online",
            "transfer/mode": "sage",
        }
        force_log = bool(signal_logs) or online_updates % 50 == 0
        logger.write(row, force=force_log)
        if online_updates % 50 == 0:
            print(
                f"[sage] online t_env={t_env} updates={online_updates} "
                f"offline={offline_bs}/{batch_size} "
                f"weight_mean={learner.skill_weights.mean().item():.4f}",
                flush=True,
            )
    if test_interval > 0:
        run_evaluation("sage_online_final")
    if checkpoint_dir:
        save_qmix_checkpoint(
            checkpoint_dir,
            learner,
            include_optimizer=True,
            extra={"seed": int(cfg["seed"]), "t_env": t_env, "phase": "sage_online"},
            default_name=f"sage_online_seed{cfg['seed']}.pt",
        )
    print(f"[sage] online complete t_env={t_env} best_return={best_return}", flush=True)
