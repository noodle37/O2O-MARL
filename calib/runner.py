"""Entry point of the calibrated team reuse (CTR) experiment.

The run has four stages.

1. *Critic*.  A joint-action critic ``Q^kappa`` is trained on trajectories of
   the frozen continuation team, so that it values a joint action under the
   team that is actually running.
2. *Interventions*.  Single-step random interventions are collected: one
   agent, one teammate condition and one branch are drawn before the
   decision moment, one joint action is executed, and the discounted team
   return from that moment is recorded.
3. *Module 1*.  The corrected advantage ``D_i(x; nu_{-i})`` is estimated per
   teammate condition and compared with the advantage the critic claims, so
   that a misvalued old preference can be told apart from a collaboration
   that stopped paying off.
4. *Module 2*.  The same data scores the shared reuse weight ``lambda``
   through the team score ``F_x(lambda)``, and the best weight is selected.

Optionally the run then continues the online training with the selected
weight, so the calibration ends in a policy and not only in a number.
"""

from __future__ import annotations

import json
import os
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from calib.collect import collect_team_episodes, evaluate_policy
from calib.critic import CriticTrainer, JointActionCritic
from calib.estimator import (
    aggregate_by_condition,
    evaluate_records,
    select_reuse_weight,
    team_score_curve,
    teammate_effect,
)
from calib.intervention import InterventionCollector, TeammateCondition
from calib.policy import DualTrackPolicy, MixtureRolloutPolicy
from calib.report import write_report
from training.factory import build_learner, load_vault_dataset, make_env
from training.rollout import collect_parallel, stack_episodes
from utils.checkpoint import load_qmix_checkpoint, save_qmix_checkpoint
from utils.logger import JsonlLogger
from utils.paths import resolve_path


def build_conditions(lambdas: Sequence[float]) -> Tuple[List[TeammateCondition], Dict[float, str]]:
    """Teammate conditions and the weight each of them realises.

    The two extreme weights are served by the two pure conditions, so the
    offline team and the current team are each collected exactly once, and
    the interior weights by the mixtures ``m^lambda_{-i}``.
    """
    conditions: List[TeammateCondition] = [
        TeammateCondition(id="offline", kind="offline"),
        TeammateCondition(id="online", kind="online"),
    ]
    condition_map: Dict[float, str] = {0.0: "online", 1.0: "offline"}
    for lam in sorted(float(x) for x in lambdas):
        if lam <= 0.0 or lam >= 1.0:
            continue
        condition = f"mixed@{lam:g}"
        conditions.append(TeammateCondition(id=condition, kind="mixed", lam=lam))
        condition_map[lam] = condition
    return conditions, condition_map


def _close(env) -> None:
    try:
        env.close()
    except Exception:
        pass


def _record_to_dict(record) -> Dict[str, Any]:
    return {
        "episode": int(record.episode),
        "step": int(record.step),
        "agent": int(record.agent),
        "branch": str(record.branch),
        "e_branch": float(record.e_branch),
        "condition": str(record.condition),
        "e_condition": float(record.e_condition),
        "state": np.asarray(record.state, dtype=np.float32).tolist(),
        "context": np.asarray(record.context, dtype=np.float32).tolist(),
        "joint_action": np.asarray(record.joint_action, dtype=np.int64).tolist(),
        "online_actions": np.asarray(record.online_actions, dtype=np.int64).tolist(),
        "offline_actions": np.asarray(record.offline_actions, dtype=np.int64).tolist(),
        "reward": float(record.reward),
        "ret": float(record.ret),
        "episode_return": float(record.episode_return),
        "steps_after": int(record.steps_after),
    }


def run(cfg: Dict[str, Any]) -> Dict[str, Any]:
    calib_cfg = dict(cfg.get("calib") or {})
    seed = int(cfg.get("seed", 1))
    sys_cfg = dict(cfg.get("system") or {})
    device = str(sys_cfg.get("device", "cuda"))

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    run_dir = str(resolve_path(cfg.get("checkpoint_dir")) or "checkpoints/calib")
    os.makedirs(run_dir, exist_ok=True)
    logger = JsonlLogger(str(resolve_path(cfg.get("log_path")) or os.path.join(run_dir, "calib.jsonl")))

    gamma = float(sys_cfg.get("discount", 0.99))
    td_lambda = float(sys_cfg.get("td_lambda", 0.6))
    max_episode_steps = int(calib_cfg.get("max_episode_steps", 70))
    n_envs = int(calib_cfg.get("parallel_envs", 8))
    lambdas = [float(x) for x in calib_cfg.get("lambdas", [0.0, 0.25, 0.5, 0.75, 1.0])]
    branches = [str(x) for x in calib_cfg.get("branches", ["p", "mu"])]

    # ------------------------------------------------------------------
    # learners and frozen policies
    # ------------------------------------------------------------------
    dataset = load_vault_dataset(cfg)
    learner = build_learner(cfg, dataset)
    learner.sequential_explore = False
    learner.use_ovm = False
    if hasattr(learner, "ovm_diag_train_stats"):
        learner.ovm_diag_train_stats = False

    online_ckpt = str(resolve_path(cfg["online_checkpoint"]))
    offline_ckpt = str(resolve_path(cfg["offline_checkpoint"]))
    load_qmix_checkpoint(online_ckpt, learner, load_optimizer=False, map_location=learner.device)
    learner.load_offline_for_ovm(offline_ckpt)
    offline_net = learner.offline_q_network
    if offline_net is None:
        raise RuntimeError("the frozen offline network was not loaded")

    # p and mu are frozen for the whole calibration: kappa has to stay the
    # same team from the critic's training data to the interventions and to
    # the final evaluation, otherwise the measured advantage would not be a
    # property of the team but of the training drift.
    for param in learner.q_network.parameters():
        param.requires_grad_(False)
    learner.q_network.eval()
    offline_net.eval()

    n_agents = int(learner.n_agents)
    n_actions = int(learner.n_actions)
    state_dim = int(dataset.stats.state_dim)

    policy = DualTrackPolicy(learner, offline_net, rng=np.random.default_rng(seed + 101))

    print(
        f"[calib] seed={seed} agents={n_agents} actions={n_actions} state={state_dim} "
        f"online_ckpt={online_ckpt} offline_ckpt={offline_ckpt}",
        flush=True,
    )

    envs = [make_env(cfg, seed=seed + 1000 + i) for i in range(n_envs)]

    # ------------------------------------------------------------------
    # stage 1: team trajectories
    # ------------------------------------------------------------------
    n_critic_episodes = int(calib_cfg.get("n_critic_episodes", 400))
    episodes = []
    while len(episodes) < n_critic_episodes:
        episodes.extend(
            collect_team_episodes(envs, policy, max_steps=max_episode_steps)
        )
    episodes = episodes[:n_critic_episodes]
    mean_len = float(np.mean([e.length for e in episodes])) if episodes else float("nan")
    print(f"[calib] team data: {len(episodes)} episodes, mean length {mean_len:.1f}", flush=True)

    # ------------------------------------------------------------------
    # stage 2: interventions
    # ------------------------------------------------------------------
    conditions, condition_map = build_conditions(lambdas)
    collector = InterventionCollector(
        learner,
        policy,
        conditions=conditions,
        branches=branches,
        gamma=gamma,
        max_episode_steps=max_episode_steps,
        rng=np.random.default_rng(seed + 303),
    )
    n_interventions = int(calib_cfg.get("n_interventions", 2000))
    records, intervention_episodes, collection = collector.collect(envs, n_interventions)
    print(
        f"[calib] interventions: {collection.records} records from {collection.episodes} "
        f"episodes ({collection.env_steps} env steps, {collection.aborted} aborted)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # stage 3: the joint-action critic
    #
    # The critic is trained on the team trajectories *and* on the intervention
    # trajectories.  The latter matter: they are the only rows in which the
    # joint action differs from what kappa would have played, so they are
    # what teach the critic the value of the counterfactual focal actions
    # that the estimator asks about.
    # ------------------------------------------------------------------
    use_context = bool(calib_cfg.get("use_context", True))
    context_dim = n_agents * int(sys_cfg.get("recurrent_layer_dim", 64)) if use_context else 0
    critic = JointActionCritic(
        n_agents,
        n_actions,
        state_dim,
        context_dim=context_dim,
        hidden_dim=int(calib_cfg.get("critic_hidden_dim", 256)),
        n_layers=int(calib_cfg.get("critic_layers", 2)),
        device=device,
    )
    trainer = CriticTrainer(
        critic,
        gamma=gamma,
        td_lambda=td_lambda,
        learning_rate=float(calib_cfg.get("critic_lr", 1e-3)),
        grad_norm_clip=float(sys_cfg.get("grad_norm_clip", 10.0)),
        target_update_interval=int(calib_cfg.get("critic_target_interval", 100)),
        device=device,
    )
    critic_episodes = list(episodes) + list(intervention_episodes)
    critic_stats = trainer.train_on_episodes(
        critic_episodes,
        epochs=int(calib_cfg.get("critic_epochs", 4)),
        batch_size=int(calib_cfg.get("critic_batch_size", 32)),
        rng=np.random.default_rng(seed + 202),
    )
    trainer.save(os.path.join(run_dir, "critic.pt"))
    print(
        f"[calib] critic trained on {len(critic_episodes)} trajectories: {critic_stats}",
        flush=True,
    )

    evaluations = evaluate_records(records, critic, device=critic.device)

    # The records are the expensive artefact of this experiment: they are
    # what every downstream reading is computed from, and re-collecting them
    # costs a full intervention sweep.  They are therefore kept on disk.
    records_path = os.path.join(run_dir, "intervention_records.json")
    with open(records_path, "w", encoding="utf-8") as handle:
        json.dump([_record_to_dict(record) for record in records], handle)
    print(f"[calib] intervention records written to {records_path}", flush=True)

    # ------------------------------------------------------------------
    # stage 3: module 1
    # ------------------------------------------------------------------
    analysis_rng = np.random.default_rng(seed + 404)
    module1 = aggregate_by_condition(records, evaluations, rng=analysis_rng)
    effect = teammate_effect(records, evaluations)
    print(
        f"[calib] module 1: critic advantage vs corrected advantage, "
        f"ranking flip rate {effect['ranking_flip_rate']:.3f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # stage 4: module 2
    # ------------------------------------------------------------------
    curve = team_score_curve(
        records,
        evaluations,
        lambdas,
        condition_map=condition_map,
        rng=analysis_rng,
    )
    selection = select_reuse_weight(curve)
    lambda_star = float(selection.get("lambda_star", float("nan")))
    print(
        "[calib] module 2 team score: "
        + ", ".join(
            f"lambda={row['lambda']:g}:{row['team_score_mean']:.3f}" for row in curve
        ),
        flush=True,
    )
    print(f"[calib] selected reuse weight lambda* = {lambda_star}", flush=True)

    # ------------------------------------------------------------------
    # stage 5: the policies under the same scenarios
    # ------------------------------------------------------------------
    eval_env_seed = int(cfg.get("eval_env_seed", 0) or 0)
    eval_episodes = int(calib_cfg.get("eval_episodes", 32))
    evaluated: List[Dict[str, Any]] = []
    eval_lambdas = sorted(set([0.0, 1.0] + [x for x in lambdas if np.isfinite(x)] + ([lambda_star] if np.isfinite(lambda_star) else [])))
    for lam in eval_lambdas:
        env = make_env(cfg, seed=eval_env_seed if eval_env_seed > 0 else seed + 9999)
        try:
            row = evaluate_policy(
                env,
                policy,
                n_episodes=eval_episodes,
                lam=lam,
                rng=np.random.default_rng(seed + 505),
            )
        finally:
            _close(env)
        row["lambda"] = lam
        evaluated.append(row)
        print(
            f"[calib] eval lambda={lam:g}: return {row['eval/mean_return']:.3f} "
            f"win_rate {row.get('eval/win_rate', float('nan')):.3f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # stage 6: optional continuation with the selected weight
    #
    # The summary is written *before* this stage, so that the readings of
    # module 1 and module 2 are on disk even if the continuation is still
    # running when the job is stopped.
    # ------------------------------------------------------------------
    summary: Dict[str, Any] = {
        "seed": seed,
        "run_dir": run_dir,
        "online_checkpoint": online_ckpt,
        "offline_checkpoint": offline_ckpt,
        "n_agents": n_agents,
        "n_actions": n_actions,
        "state_dim": state_dim,
        "context_dim": context_dim,
        "max_episode_steps": max_episode_steps,
        "lambdas": lambdas,
        "branches": branches,
        "conditions": [
            {"id": c.id, "kind": c.kind, "lam": c.lam} for c in conditions
        ],
        "critic": critic_stats | {"n_episodes": len(episodes), "mean_episode_length": mean_len},
        "collection": {
            "episodes": collection.episodes,
            "records": collection.records,
            "aborted": collection.aborted,
            "env_steps": collection.env_steps,
            "branch_counts": collection.branch_counts,
            "condition_counts": collection.condition_counts,
            "agent_counts": collection.agent_counts,
        },
        "module1": module1,
        "teammate_effect": effect,
        "module2": {"curve": curve, "selection": selection},
        "evaluation": evaluated,
    }

    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, default=float)

    report_path = str(resolve_path(cfg.get("report_path")) or os.path.join(run_dir, "report.md"))
    write_report(summary, report_path)

    logger.write(
        {
            "phase": "calib_readings",
            "t_env": 0,
            "calib/lambda_star": lambda_star,
            "calib/n_records": float(collection.records),
            "calib/ranking_flip_rate": float(effect["ranking_flip_rate"]),
            "calib/team_score_best": float(selection.get("team_score_mean", float("nan"))),
        },
        force=True,
    )
    print(f"[calib] report written to {report_path}", flush=True)

    continuation = _continue_training(
        cfg,
        calib_cfg,
        learner,
        offline_net,
        lambda_star,
        run_dir,
        logger,
        seed=seed,
        max_seq=int(dataset.stats.max_seq_length),
    )
    summary["continuation"] = continuation
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, default=float)
    write_report(summary, report_path)

    logger.write(
        {
            "phase": "calib_complete",
            "t_env": 0,
            "calib/lambda_star": lambda_star,
            "calib/n_records": float(collection.records),
            "calib/ranking_flip_rate": float(effect["ranking_flip_rate"]),
            "calib/team_score_best": float(selection.get("team_score_mean", float("nan"))),
            "calib/continuation_steps": float(continuation.get("steps", 0.0)),
        },
        force=True,
    )

    for env in envs:
        _close(env)
    print(f"[calib] report written to {report_path}", flush=True)
    return summary


def _continue_training(
    cfg: Dict[str, Any],
    calib_cfg: Dict[str, Any],
    learner,
    offline_net,
    lambda_star: float,
    run_dir: str,
    logger,
    *,
    seed: int,
    max_seq: int,
) -> Dict[str, Any]:
    """Continue the online training with the selected reuse weight."""
    continuation_cfg = dict(calib_cfg.get("continue_training") or {})
    steps = int(continuation_cfg.get("steps", 0))
    if not bool(continuation_cfg.get("enabled", False)) or steps <= 0:
        return {"enabled": False, "steps": 0}

    if not np.isfinite(lambda_star):
        print("[calib] continuation skipped: no usable reuse weight", flush=True)
        return {"enabled": True, "steps": 0, "reason": "no usable reuse weight"}

    sys_cfg = dict(cfg.get("system") or {})
    for param in learner.q_network.parameters():
        param.requires_grad_(True)
    learner.q_network.train()

    n_envs = int(continuation_cfg.get("parallel_envs", cfg.get("batch_size_run", 8)))
    envs = [make_env(cfg, seed=seed + 2000 + i) for i in range(n_envs)]
    rollout_policy = MixtureRolloutPolicy(
        learner,
        offline_net,
        lam=lambda_star,
        rng=np.random.default_rng(seed + 606),
    )
    buffer = deque(maxlen=int(cfg.get("buffer_size", 5000)))
    batch_size = int(cfg.get("batch_size", 128))
    batch_rng = np.random.default_rng(seed + 707)

    eps_start = float(sys_cfg.get("eps_start", 1.0))
    eps_min = float(sys_cfg.get("eps_min", 0.05))
    eps_decay = int(sys_cfg.get("eps_decay_steps", 100000))
    eval_episodes = int(continuation_cfg.get("eval_episodes", 32))
    eval_every = int(continuation_cfg.get("eval_every", 50000))

    t_env = 0
    last_eval = -eval_every
    logs: List[Dict[str, Any]] = []
    while t_env < steps:
        eps = learner.linear_epsilon(t_env, eps_start, eps_min, eps_decay)
        episodes = collect_parallel(envs, rollout_policy, eps)
        for episode in episodes:
            buffer.append(episode)
            t_env += int(episode["length"])
        learner.t_env = t_env
        if len(buffer) < batch_size:
            continue
        picked = batch_rng.choice(len(buffer), size=batch_size, replace=False)
        batch = stack_episodes(
            [buffer[int(i)] for i in picked], max_seq, learner.device
        )
        row = learner.train_on_batch(
            batch,
            cql_weight=float(sys_cfg.get("online_cql_weight", 0.0)),
            use_ovm=False,
            t_env=t_env,
            episode_delta=n_envs,
        )
        logs.append(row)
        if t_env - last_eval >= eval_every:
            last_eval = t_env
            logger.write(
                {
                    "phase": "calib_continuation",
                    "t_env": t_env,
                    "calib/lambda": float(lambda_star),
                    **{k: float(v) for k, v in row.items() if isinstance(v, (int, float))},
                },
                force=True,
            )

    final_path = save_qmix_checkpoint(
        run_dir,
        learner,
        include_optimizer=False,
        extra={"phase": "calib_continuation", "lambda_star": float(lambda_star), "t_env": t_env},
        default_name=f"calib_continuation_lambda{lambda_star:g}_seed{seed}.pt",
    )
    for env in envs:
        _close(env)
    print(f"[calib] continuation done: {t_env} steps -> {final_path}", flush=True)
    return {
        "enabled": True,
        "steps": t_env,
        "checkpoint": final_path,
        "lambda_star": float(lambda_star),
        "n_train_steps": len(logs),
    }
