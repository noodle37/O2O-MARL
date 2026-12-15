"""Offline (CFCQL + JEPA) and online (QMIX + Global KL + Adaptive JEPA) runners."""

from __future__ import annotations

import os
from collections import deque
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from data.vault_dataset import EpisodeDataset, print_dataset_stats
from jepa.learner import JEPAKLLearner
from ovmse.learner import PaperQMIXLearner
from training.evaluation import evaluate
from training.factory import load_vault_dataset, make_env, make_logger
from training.rollout import collect_parallel, merge_offline_online, stack_episodes
from utils.checkpoint import load_resume_state, save_qmix_checkpoint, save_resume_state
from utils.paths import resolve_path


def _seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_learner(
    cfg: Dict[str, Any],
    dataset: EpisodeDataset,
    *,
    planner_enabled: bool = True,
) -> JEPAKLLearner:
    system = cfg["system"]
    jepa_cfg = cfg.get("jepa") or {}
    planner_cfg = dict(cfg.get("planner") or {})
    if not planner_enabled:
        planner_cfg["enabled"] = False
    stats = dataset.stats
    return JEPAKLLearner(
        n_agents=stats.n_agents,
        n_actions=stats.n_actions,
        obs_dim=stats.obs_dim,
        state_dim=stats.state_dim,
        linear_layer_dim=int(system.get("linear_layer_dim", 64)),
        recurrent_layer_dim=int(system.get("recurrent_layer_dim", 64)),
        mixer_embed_dim=int(system.get("mixer_embed_dim", 32)),
        mixer_hyper_dim=int(system.get("mixer_hyper_dim", 64)),
        learning_rate=float(system.get("learning_rate", 1e-3)),
        jepa_learning_rate=float(jepa_cfg.get("learning_rate", system.get("learning_rate", 1e-3))),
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
        kl_temperature=float(jepa_cfg.get("kl_temperature", 1.0)),
        lambda_j=float(jepa_cfg.get("lambda_j", 1.0)),
        beta=float(jepa_cfg.get("beta", 1.0)),
        value_detach_state=bool(jepa_cfg.get("value_detach_state", True)),
        jepa_cfg=jepa_cfg,
        planner_cfg=planner_cfg,
        device=str(system.get("device", "cuda")),
    )


def run_jepa_offline(cfg: Dict[str, Any]) -> str:
    _seed(int(cfg["seed"]))
    dataset = load_vault_dataset(cfg)
    print_dataset_stats(dataset, label="jepa_offline")
    learner = _build_learner(cfg, dataset, planner_enabled=False)

    jepa_cfg = cfg.get("jepa") or {}
    cfcql_init = jepa_cfg.get("init_cfcql_from")
    if cfcql_init:
        path = str(resolve_path(cfcql_init))
        payload = torch.load(path, map_location=learner.device, weights_only=False)
        learner.q_network.load_state_dict(payload["q_network"])
        learner.mixer.load_state_dict(payload["mixer"])
        learner.target_q_network.load_state_dict(
            payload.get("target_q_network", payload["q_network"])
        )
        learner.target_mixer.load_state_dict(payload.get("target_mixer", payload["mixer"]))
        print(f"[jepa-offline] initialized CFCQL from {path}", flush=True)
    elif learner.moderate_lambda:
        cache = resolve_path(cfg.get("behaviour_cache_dir"))
        learner.train_behaviour(
            dataset, cache_path=cache, batch_size=int(cfg.get("batch_size", 128))
        )

    env = make_env(cfg, seed=int(cfg["seed"]))
    logger = make_logger(cfg)
    t_max = int(cfg["t_max"])
    batch_size = int(cfg.get("batch_size", 128))
    test_interval = int(cfg.get("test_interval", 10_000))
    num_eval = int(cfg.get("num_eval_episodes", 32))
    ckpt_dir = resolve_path(cfg.get("checkpoint_dir"))
    save_best = bool(cfg.get("save_best_checkpoint", True))
    rng = np.random.default_rng(int(cfg["seed"]))
    seed = int(cfg["seed"])
    jepa_stem = f"jepa_offline_seed{seed}"
    cfcql_stem = f"ovmse_paper_seed{seed}"

    best_return = float("-inf")
    t_env = 0
    learner.t_env = 0
    last_test_t = -test_interval
    episode_delta = int(cfg.get("batch_size_run", 1))
    resume_path = os.path.join(ckpt_dir, f"{jepa_stem}_last.pt") if ckpt_dir else ""
    if resume_path and bool(cfg.get("resume", True)) and os.path.isfile(resume_path):
        state = load_resume_state(resume_path, learner, map_location=learner.device)
        t_env = int(state["t_env"])
        learner.t_env = t_env
        last_test_t = t_env
        best_return = float(state["extra"].get("best_return", best_return))
        if state.get("rng") is not None:
            rng = state["rng"]
        print(f"[resume] jepa offline continues from {resume_path} at t_env={t_env}", flush=True)

    def run_eval(phase: str) -> None:
        nonlocal best_return
        eval_logs = evaluate(env, learner, num_eval, t_env, cfg)
        logger.write(
            eval_logs
            | {
                "evaluation/training_steps": t_env,
                "t_env": t_env,
                "phase": phase,
            },
            force=True,
        )
        mean_ret = float(eval_logs.get("evaluation/mean_episode_return", float("-inf")))
        if save_best and ckpt_dir and mean_ret > best_return:
            best_return = mean_ret
            save_qmix_checkpoint(
                ckpt_dir,
                learner,
                include_optimizer=True,
                extra={"seed": seed, "best_eval_return": mean_ret, "t_env": t_env, "phase": phase},
                default_name=f"{cfcql_stem}_best.pt",
            )
            learner.save_offline_jepa(
                os.path.join(ckpt_dir, f"{jepa_stem}_best.pt"), seed=seed, t_env=t_env
            )
        if resume_path:
            save_resume_state(
                resume_path,
                learner,
                t_env=t_env,
                rng=rng,
                extra={"seed": seed, "best_return": best_return, "phase": phase},
            )

    print(
        f"[jepa-offline] start t_max={t_max} batch={batch_size} "
        f"beta={learner.beta} tau_ema={learner.jepa.tau_ema}",
        flush=True,
    )
    while t_env < t_max:
        if test_interval > 0 and t_env - last_test_t >= test_interval:
            last_test_t = t_env
            run_eval("jepa_offline")

        batch = dataset.sample(batch_size, rng, device=learner.device)
        jepa_logs = learner.jepa_train_step(batch)
        cfcql_logs = PaperQMIXLearner.train_on_batch(
            learner,
            batch,
            cql_weight=learner.cql_weight,
            use_ovm=False,
            t_env=t_env,
            episode_delta=episode_delta,
        )
        filled = int(batch["filled"][:, :-1].sum().item())
        t_env += filled
        learner.t_env = t_env
        row = {
            "loss_cfcql": cfcql_logs["loss"],
            "loss_jepa": jepa_logs["train/jepa_loss"],
            "t_env": t_env,
            "training_sps": 0.0,
        }
        logger.write(row)
        if learner.training_step_ctr % 50 == 0:
            print(
                f"[jepa-offline] t_env={t_env} cfcql={cfcql_logs['loss']:.4f} "
                f"pred={jepa_logs['train/jepa_pred_loss']:.4f} "
                f"val={jepa_logs['train/jepa_value_loss']:.4f} "
                f"cos={jepa_logs['train/jepa_cos_sim']:.4f}",
                flush=True,
            )

    if test_interval > 0:
        run_eval("jepa_offline_final")
    final_jepa = ""
    if ckpt_dir:
        final_cfcql = save_qmix_checkpoint(
            ckpt_dir,
            learner,
            include_optimizer=True,
            extra={"seed": seed, "t_env": t_env, "phase": "offline_final"},
            default_name=f"{cfcql_stem}.pt",
        )
        final_jepa = learner.save_offline_jepa(
            os.path.join(ckpt_dir, f"{jepa_stem}.pt"), seed=seed, t_env=t_env
        )
        print(
            f"[jepa-offline] complete t_env={t_env} cfcql={final_cfcql} jepa={final_jepa}",
            flush=True,
        )
    return final_jepa


@torch.no_grad()
def _calibrate_planner_stats(
    learner: JEPAKLLearner,
    dataset: EpisodeDataset,
    *,
    n_batches: int = 4,
    batch_size: int = 64,
    seed: int = 0,
) -> None:
    if not learner.planner.normalize:
        return
    rng = np.random.default_rng(int(seed) + 991)
    tot_vals: List[torch.Tensor] = []
    jepa_vals: List[torch.Tensor] = []
    for _ in range(max(1, n_batches)):
        batch = dataset.sample(batch_size, rng, device=learner.device)
        mac_out = learner._forward_qs(batch, target=False)
        avail = batch["avail_actions"]
        mac_sel = torch.where(avail, mac_out, torch.tensor(-1e9, device=learner.device))
        best_a = mac_sel.argmax(dim=-1)
        q_tot = learner.mixer(torch.gather(mac_out, 3, best_a.unsqueeze(-1)), batch["state"])
        mask = batch["filled"][..., 0] > 0.5
        tot_vals.append(q_tot[mask].detach())

        z_t = learner.jepa.encoder(batch["state"][:, :-1][mask[:, :-1]])
        e_joint = learner.jepa.action_encoder(batch["actions"][:, :-1, :, 0][mask[:, :-1]])
        z_next = learner.jepa.predictor(z_t, e_joint)
        q_jepa = learner.gamma * learner.jepa.value_head(z_next).reshape(-1)
        jepa_vals.append(q_jepa.detach())
    tot_all = torch.cat(tot_vals)
    jepa_all = torch.cat(jepa_vals)
    learner.planner.set_normalization(
        q_tot_mean=float(tot_all.mean().item()),
        q_tot_std=float(tot_all.std().item()),
        q_jepa_mean=float(jepa_all.mean().item()),
        q_jepa_std=float(jepa_all.std().item()),
    )


def _mean_stats(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = {k for r in rows for k in r}
    out: Dict[str, float] = {}
    for key in keys:
        vals = [float(r[key]) for r in rows if key in r and r[key] == r[key]]
        if vals:
            out[f"{key}_interval_mean"] = float(sum(vals) / len(vals))
    out["train/n_steps"] = float(len(rows))
    return out


def run_jepa_online(cfg: Dict[str, Any], offline_ckpt: Optional[str] = None) -> None:
    _seed(int(cfg["seed"]))
    dataset = load_vault_dataset(cfg)
    print_dataset_stats(dataset, label="jepa_online_vault")
    learner = _build_learner(cfg, dataset)

    ckpt = str(resolve_path(offline_ckpt or cfg.get("checkpoint_path")))
    if not ckpt or not os.path.isfile(ckpt):
        raise FileNotFoundError(f"JEPA online requires offline CFCQL checkpoint: {ckpt}")
    learner.load_offline_checkpoint(ckpt)

    jepa_cfg = cfg.get("jepa") or {}
    default_jepa_ckpt = os.path.join(
        os.path.dirname(ckpt), f"jepa_offline_seed{int(cfg['seed'])}.pt"
    )
    jepa_ckpt = str(resolve_path(jepa_cfg.get("checkpoint_path") or default_jepa_ckpt))
    if not os.path.isfile(jepa_ckpt):
        if not bool(jepa_cfg.get("allow_random_init", False)):
            raise FileNotFoundError(
                f"JEPA online requires the Offline JEPA checkpoint Theta_J^0: {jepa_ckpt}. "
                "Run phase=offline first (or set jepa.allow_random_init=true)."
            )
        print(f"[jepa] WARNING: {jepa_ckpt} missing; using random JEPA init", flush=True)
    else:
        learner.load_offline_jepa(jepa_ckpt)
    _calibrate_planner_stats(learner, dataset, seed=int(cfg["seed"]))

    planner_cfg = cfg.get("planner") or {}
    batch_size = int(cfg.get("batch_size", 128))
    batch_size_run = int(cfg.get("batch_size_run", 8))
    buffer_size = int(cfg.get("buffer_size", 5000))
    t_max = int(cfg["t_max"])
    test_interval = int(cfg.get("test_interval", 10_000))
    num_eval = int(cfg.get("num_eval_episodes", 32))
    planner_eval_episodes = int(planner_cfg.get("eval_episodes", 0))
    planner_eval_every = max(1, int(planner_cfg.get("eval_every", 5)))

    mix_start = float(jepa_cfg.get("offline_fraction_start", cfg["system"].get("mixing_ratio", 0.1)))
    mix_end = float(jepa_cfg.get("offline_fraction_end", mix_start))
    mix_early = float(jepa_cfg.get("early_fraction", 0.2))
    eta_start = float(jepa_cfg.get("eta_start", 1.0))
    eta_end = float(jepa_cfg.get("eta_end", 0.1))
    eta_anneal = int(jepa_cfg.get("eta_anneal_steps", 0))

    jepa_bs = int(jepa_cfg.get("batch_size", 64))
    jepa_off_frac = float(jepa_cfg.get("offline_fraction", 0.5))
    jepa_off_bs = min(max(int(round(jepa_bs * jepa_off_frac)), 0), jepa_bs)
    jepa_on_bs = jepa_bs - jepa_off_bs

    envs = [make_env(cfg, seed=int(cfg["seed"]) + i) for i in range(batch_size_run)]
    eval_env_seed = int(cfg.get("eval_env_seed", 0) or 0)
    eval_env = make_env(cfg, seed=eval_env_seed) if eval_env_seed > 0 else envs[0]
    logger = make_logger(cfg)
    rng = np.random.default_rng(int(cfg["seed"]) + 1)
    online_buffer = deque(maxlen=buffer_size)

    checkpoint_dir = resolve_path(cfg.get("checkpoint_dir"))
    resume_path = (
        os.path.join(checkpoint_dir, f"online_seed{cfg['seed']}_last.pt")
        if checkpoint_dir
        else ""
    )
    t_env = 0
    last_test_t = -test_interval
    best_return = float("-inf")
    if resume_path and bool(cfg.get("resume", True)) and os.path.isfile(resume_path):
        state = load_resume_state(resume_path, learner, map_location=learner.device)
        t_env = int(state["t_env"])
        learner.t_env = t_env
        last_test_t = t_env
        if state.get("rng") is not None:
            rng = state["rng"]
        print(f"[resume] jepa online continues from {resume_path} at t_env={t_env}", flush=True)

    learner.batch_size_run = batch_size_run
    eps_start = float(cfg["system"].get("eps_start", 1.0))
    eps_min = float(cfg["system"].get("eps_min", 0.05))
    eps_decay = int(cfg["system"].get("eps_decay_steps", 100_000))
    count_updates = bool(cfg.get("count_updates", False))

    def mix_at(t: int) -> float:
        horizon = max(float(t_max) * mix_early, 1.0)
        frac = min(max(float(t) / horizon, 0.0), 1.0)
        return mix_start + (mix_end - mix_start) * frac

    def eta_at(t: int) -> float:
        if eta_anneal <= 0:
            return eta_start
        frac = min(max(float(t) / float(eta_anneal), 0.0), 1.0)
        return eta_start + (eta_end - eta_start) * frac

    print(
        f"[jepa] online checkpoint={ckpt} jepa_init={jepa_ckpt} "
        f"batch={batch_size} jepa_batch={jepa_bs} (off={jepa_off_bs}/on={jepa_on_bs}) "
        f"mix={mix_start}->{mix_end} eta={eta_start}->{eta_end} "
        f"planner={learner.use_planner} {learner.planner.normalization_state()}",
        flush=True,
    )

    eval_count = 0
    train_stats: List[Dict[str, float]] = []

    def run_eval(phase: str) -> None:
        nonlocal best_return, eval_count
        planner_agree = learner.pop_planner_agreement()
        learner.planner_in_eval = False
        eval_logs = evaluate(eval_env, learner, num_eval, t_env, cfg)
        row = (
            eval_logs
            | _mean_stats(train_stats)
            | {
                "evaluation/training_steps": t_env,
                "t_env": t_env,
                "phase": phase,
                "transfer/mode": "jepa_globalkl",
                "jepa/offline_fraction": mix_at(t_env),
                "jepa/jepa_offline_fraction": jepa_off_frac,
                "planner/greedy_agreement_rate": planner_agree,
            }
            | learner.planner.normalization_state()
        )
        train_stats.clear()
        if planner_eval_episodes > 0 and eval_count % planner_eval_every == 0:
            learner.planner_in_eval = True
            plan_logs = evaluate(eval_env, learner, planner_eval_episodes, t_env, cfg)
            row |= {
                f"planner_eval/{k.split('/', 1)[1]}": v
                for k, v in plan_logs.items()
                if k.startswith("evaluation/")
            }
        learner.planner_in_eval = False
        logger.write(row, force=True)
        mean_ret = float(eval_logs.get("evaluation/mean_episode_return", float("-inf")))
        if checkpoint_dir and mean_ret > best_return:
            best_return = mean_ret
            save_qmix_checkpoint(
                checkpoint_dir,
                learner,
                include_optimizer=True,
                extra={"seed": int(cfg["seed"]), "t_env": t_env, "phase": phase},
                default_name=f"jepa_online_seed{cfg['seed']}_best.pt",
            )
        if resume_path:
            save_resume_state(
                resume_path,
                learner,
                t_env=t_env,
                rng=rng,
                extra={"seed": int(cfg["seed"]), "phase": phase},
            )
        eval_count += 1

    while t_env < t_max:
        if test_interval > 0 and t_env - last_test_t >= test_interval:
            last_test_t = t_env
            run_eval("jepa_online")

        epsilon = learner.linear_epsilon(t_env, eps_start, eps_min, eps_decay)
        episodes = collect_parallel(envs, learner, epsilon)
        for ep in episodes:
            online_buffer.append(ep)
            if not count_updates:
                t_env += int(ep["length"])
            learner.t_env = t_env

        if len(online_buffer) < batch_size:
            continue

        fraction = mix_at(t_env)
        offline_bs = int(round(batch_size * fraction))
        offline_bs = min(max(offline_bs, 0), batch_size - 1)
        online_bs = batch_size - offline_bs

        picked = rng.choice(len(online_buffer), size=online_bs, replace=False)
        online_batch = stack_episodes(
            [online_buffer[int(i)] for i in picked],
            dataset.stats.max_seq_length,
            learner.device,
        )
        if offline_bs > 0:
            offline_batch = dataset.sample(offline_bs, rng, device=learner.device)
            train_batch = merge_offline_online(offline_batch, online_batch, fraction)
        else:
            train_batch = online_batch

        if jepa_on_bs > 0 and len(online_buffer) >= max(jepa_on_bs, batch_size):
            j_picked = rng.choice(len(online_buffer), size=jepa_on_bs, replace=False)
            jepa_on = stack_episodes(
                [online_buffer[int(i)] for i in j_picked],
                dataset.stats.max_seq_length,
                learner.device,
            )
        else:
            jepa_on = online_batch[:jepa_on_bs] if jepa_on_bs > 0 else None
        if jepa_off_bs > 0:
            jepa_off = dataset.sample(jepa_off_bs, rng, device=learner.device)
            jepa_batch = (
                merge_offline_online(jepa_off, jepa_on, jepa_off_frac)
                if jepa_on is not None
                else jepa_off
            )
        else:
            jepa_batch = jepa_on

        logs = learner.train_on_batch(
            train_batch,
            jepa_batch=jepa_batch,
            offline_bs=offline_bs,
            eta=eta_at(t_env),
            episode_delta=batch_size_run,
        )
        if count_updates:
            t_env += 1
            learner.t_env = t_env
        train_stats.append(logs)
        if learner.training_step_ctr % 50 == 0:
            logger.write(
                logs
                | {
                    "t_env": t_env,
                    "online_buffer": len(online_buffer),
                    "transfer/mode": "jepa_globalkl",
                }
            )
            print(
                f"[jepa] online t_env={t_env} updates={learner.training_step_ctr} "
                f"td={logs['train/td_loss']:.4f} kl={logs['train/distill_kl']:.4f} "
                f"pred={logs.get('train/jepa_pred_loss', 0.0):.4f} "
                f"val={logs.get('train/jepa_value_loss', 0.0):.4f} "
                f"cos={logs.get('train/jepa_cos_sim', 0.0):.4f}",
                flush=True,
            )

    if test_interval > 0:
        run_eval("jepa_online_final")
    if checkpoint_dir:
        save_qmix_checkpoint(
            checkpoint_dir,
            learner,
            include_optimizer=True,
            extra={"seed": int(cfg["seed"]), "t_env": t_env, "phase": "jepa_online_final"},
            default_name=f"jepa_online_seed{cfg['seed']}.pt",
        )
    print(f"[jepa] online complete t_env={t_env} best_return={best_return}", flush=True)
