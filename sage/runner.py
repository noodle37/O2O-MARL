"""Offline discovery/pretraining and online fine-tuning entry points for SAGE."""

from __future__ import annotations

import os
from collections import deque
from typing import Any, Dict, Optional

import numpy as np
import torch

from data.vault_dataset import EpisodeDataset, print_dataset_stats
from sage.discovery import SkillDiscovery
from sage.learner import SAGELearner
from sage.replay import SkillData, SkillReplay, build_skill_data, take_episodes
from training.evaluation import evaluate
from training.factory import load_vault_dataset, make_env, make_logger
from training.rollout import collect_parallel, merge_offline_online, stack_episodes
from utils.checkpoint import load_qmix_checkpoint, save_qmix_checkpoint
from utils.paths import resolve_path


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
        embedding_dim=int(block.get("embedding_dim", 32)),
        hidden_dim=int(block.get("discovery_hidden_dim", 64)),
        segment_length=int(block.get("segment_length", 10)),
        commitment_weight=float(block.get("commitment_weight", 0.25)),
        distillation_weight=float(block.get("distillation_weight", 1.0)),
        add_agent_id=bool(system.get("add_agent_id_to_obs", True)),
        device=str(system.get("device", "cuda")),
    )


def _artifact_paths(cfg: Dict[str, Any]) -> tuple[str, str]:
    block = cfg.get("sage") or {}
    directory = resolve_path(cfg.get("checkpoint_dir"))
    discovery = resolve_path(block.get("discovery_path"))
    skill_data = resolve_path(block.get("skill_data_path"))
    discovery = discovery or os.path.join(directory, f"sage_discovery_seed{cfg['seed']}.pt")
    skill_data = skill_data or os.path.join(directory, f"sage_skill_data_seed{cfg['seed']}.pt")
    return discovery, skill_data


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
                row = {f"sage_discovery/{key}": float(value.item()) for key, value in losses.items()}
                row["sage_discovery/update"] = float(update + 1)
                logger.write(row, force=True)
                print(f"[sage] discovery update={update + 1}/{updates} {row}", flush=True)
        torch.save(
            {
                "model": model.state_dict(),
                "n_skills": model.n_skills,
                "segment_length": model.segment_length,
            },
            discovery_path,
        )
        print(f"[sage] saved discovery {discovery_path}", flush=True)
    model.freeze()
    if os.path.isfile(skill_data_path):
        skill_data = SkillData.from_dict(
            torch.load(skill_data_path, map_location="cpu", weights_only=False)
        )
        expected = (dataset.n_episodes, dataset.stats.max_seq_length)
        if tuple(skill_data.episode_skills.shape) != expected:
            raise ValueError(
                f"SAGE skill labels have shape {tuple(skill_data.episode_skills.shape)}, expected {expected}"
            )
        print(f"[sage] loaded skill data {skill_data_path}", flush=True)
    else:
        skill_data = build_skill_data(
            dataset,
            model,
            n_skills=model.n_skills,
            probe_size=int(block.get("probe_size", 32)),
            seed=int(cfg["seed"]) + 47,
            batch_size=int(block.get("label_batch_size", 64)),
        )
        torch.save(skill_data.state_dict(), skill_data_path)
        print(f"[sage] saved skill data {skill_data_path}", flush=True)
    replay = SkillReplay(dataset, skill_data, model.n_skills)
    print(f"[sage] transition counts per skill={replay.skill_counts()}", flush=True)
    return model, replay


def _learner(cfg: Dict[str, Any], dataset: EpisodeDataset, discovery: SkillDiscovery) -> SAGELearner:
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
        protection_weight=float(block.get("protection_weight", 0.1)),
        validity_ema=float(block.get("validity_ema", 0.1)),
        validity_epsilon=float(block.get("validity_epsilon", 1e-6)),
        validity_interval=int(block.get("validity_interval", 100)),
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
    return batch


def run_sage_offline(cfg: Dict[str, Any]) -> str:
    _seed(int(cfg["seed"]))
    dataset = load_vault_dataset(cfg)
    print_dataset_stats(dataset, label="sage_offline")
    logger = make_logger(cfg)
    discovery, replay = _prepare_discovery(cfg, dataset, logger)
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
    final_path = ""
    if checkpoint_dir:
        final_path = save_qmix_checkpoint(
            checkpoint_dir,
            learner,
            include_optimizer=True,
            extra={"seed": int(cfg["seed"]), "t_env": t_env, "phase": "sage_offline_final"},
            default_name=f"sage_seed{cfg['seed']}.pt",
        )
    print(f"[sage] offline complete t_env={t_env} best={best_path} final={final_path}", flush=True)
    return best_path or final_path


def _offline_checkpoint(cfg: Dict[str, Any]) -> str:
    directory = resolve_path(cfg.get("checkpoint_dir"))
    candidates = [
        resolve_path(cfg.get("checkpoint_path")),
        os.path.join(directory, f"sage_seed{cfg['seed']}_best.pt"),
        os.path.join(directory, f"sage_seed{cfg['seed']}.pt"),
    ]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f"SAGE online checkpoint not found; tried {candidates}")


def _offline_fraction(cfg: Dict[str, Any], t_env: int) -> float:
    block = cfg.get("sage") or {}
    start = float(block.get("offline_fraction_start", cfg["system"].get("mixing_ratio", 0.5)))
    end = float(block.get("offline_fraction_end", start))
    steps = int(block.get("offline_fraction_anneal_steps", 0))
    if steps <= 0:
        return end
    fraction = min(max(t_env / steps, 0.0), 1.0)
    return start + (end - start) * fraction


def run_sage_online(cfg: Dict[str, Any], offline_ckpt: Optional[str] = None) -> None:
    _seed(int(cfg["seed"]))
    dataset = load_vault_dataset(cfg)
    print_dataset_stats(dataset, label="sage_online_offline_vault")
    logger = make_logger(cfg)
    discovery, replay = _prepare_discovery(cfg, dataset, logger)
    learner = _learner(cfg, dataset, discovery)
    checkpoint = str(resolve_path(offline_ckpt)) if offline_ckpt else _offline_checkpoint(cfg)
    load_qmix_checkpoint(
        checkpoint,
        learner,
        load_optimizer=bool((cfg.get("sage") or {}).get("load_offline_optimizer", False)),
    )
    learner.freeze_reference()
    online_cql = float(cfg["system"].get("online_cql_weight", 0.0))
    if online_cql > 0.0 and learner.moderate_lambda and not learner._behaviour_trained:
        learner.train_behaviour(
            dataset,
            cache_path=str(resolve_path(cfg.get("behaviour_cache_dir"))),
            batch_size=int(cfg.get("batch_size", 128)),
        )
    learner.cmc_baseline = None
    learner.validity = torch.ones_like(learner.validity)
    validity_logs = learner.update_validity(replay, force=True)
    logger.write({"t_env": 0, "phase": "sage_validity_init"} | validity_logs, force=True)

    block = cfg.get("sage") or {}
    rho_min = float(block.get("rho_min", 0.01))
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
    eps_decay = int(cfg["system"].get("eps_decay_steps", 100_000))
    t_env = 0
    last_test_t = -test_interval
    best_return = float("-inf")
    checkpoint_dir = resolve_path(cfg.get("checkpoint_dir"))
    learner.batch_size_run = batch_size_run
    print(
        f"[sage] online checkpoint={checkpoint} rho_min={rho_min} "
        f"protection={learner.protection_weight} alpha={learner.alpha}",
        flush=True,
    )
    while t_env < t_max:
        if test_interval > 0 and t_env - last_test_t >= test_interval:
            last_test_t = t_env
            evaluation = evaluate(eval_env, learner, num_eval, t_env, cfg)
            logger.write(
                evaluation
                | learner.describe()
                | {"t_env": t_env, "phase": "sage_online", "transfer/mode": "sage"},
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
        epsilon = learner.linear_epsilon(t_env, eps_start, eps_min, eps_decay)
        for episode in collect_parallel(envs, learner, epsilon):
            online_buffer.append(episode)
            if not count_updates:
                t_env += int(episode["length"])
            learner.t_env = t_env
        if len(online_buffer) < batch_size:
            continue
        validity_logs = learner.update_validity(replay)
        probabilities = replay.probabilities(learner.validity, rho_min)
        fraction = _offline_fraction(cfg, t_env)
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
            offline_batch = replay.sample(offline_bs, probabilities, rng, learner.device)
            train_batch = merge_offline_online(offline_batch, online_batch, fraction)
        else:
            train_batch = online_batch
        logs = learner.train_on_batch(
            train_batch,
            t_env=t_env,
            episode_delta=batch_size_run,
            offline_bs=offline_bs,
            cql_weight=online_cql,
        )
        if count_updates:
            t_env += 1
            learner.t_env = t_env
        row = logs | validity_logs | {
            "t_env": t_env,
            "online_buffer": len(online_buffer),
            "sage/replay_offline_fraction": float(fraction),
            "sage/validity_mean": float(learner.validity.mean().item()),
            "phase": "sage_online",
            "transfer/mode": "sage",
        }
        logger.write(row, force=bool(validity_logs))
        if learner.training_step_ctr % 50 == 0:
            print(
                f"[sage] online t_env={t_env} updates={learner.training_step_ctr} "
                f"offline={offline_bs}/{batch_size} validity={learner.validity.mean().item():.4f}",
                flush=True,
            )
    if test_interval > 0:
        evaluation = evaluate(eval_env, learner, num_eval, t_env, cfg)
        logger.write(
            evaluation
            | learner.describe()
            | {"t_env": t_env, "phase": "sage_online_final", "transfer/mode": "sage"},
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
    if checkpoint_dir:
        save_qmix_checkpoint(
            checkpoint_dir,
            learner,
            include_optimizer=True,
            extra={"seed": int(cfg["seed"]), "t_env": t_env, "phase": "sage_online"},
            default_name=f"sage_online_seed{cfg['seed']}.pt",
        )
    print(f"[sage] online complete t_env={t_env} best_return={best_return}", flush=True)
