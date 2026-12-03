#!/usr/bin/env python3
"""Train and evaluate categorical SAGE skill discovery without O2O training."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sage.categorical_discovery import CategoricalSkillDiscovery
from training.factory import load_vault_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", nargs="+", default=["2s3z", "5m_vs_6m", "6h_vs_8z"])
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--n-skills", type=int, default=16)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--segment-length", type=int, default=10)
    parser.add_argument("--beta", type=float, default=0.001)
    parser.add_argument("--usage-weight", type=float, default=0.01)
    parser.add_argument("--lambda-local", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--local-objective", choices=["kl", "hard"], default="kl")
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default="checkpoints/sage_discovery_tests")
    parser.add_argument("--log-dir", default="logs/sage_discovery_tests")
    return parser.parse_args()


def evaluate(model, dataset, indices: np.ndarray, batch_size: int) -> dict[str, float]:
    model.eval()
    totals = {
        "tokens": 0.0,
        "windows": 0.0,
        "reconstruction": 0.0,
        "reconstruction_shuffled": 0.0,
        "posterior_entropy": 0.0,
        "local_hard_nll": 0.0,
        "local_accuracy": 0.0,
        "local_mean_max": 0.0,
    }
    counts = torch.zeros(model.n_skills, dtype=torch.float64)
    mass = torch.zeros(model.n_skills, dtype=torch.float64)
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            batch = dataset.sample_indices(selected, device=model.device)
            output = model(batch, diagnostic=True)
            tokens = float(output["valid_tokens"].item())
            windows = float(output["skill_counts"].sum().item())
            totals["tokens"] += tokens
            totals["windows"] += windows
            totals["reconstruction"] += float(output["reconstruction"].item()) * tokens
            totals["reconstruction_shuffled"] += (
                float(output["reconstruction_shuffled"].item()) * tokens
            )
            totals["posterior_entropy"] += float(output["posterior_entropy"].item()) * windows
            totals["local_hard_nll"] += float(output["local_hard_nll"].item()) * tokens
            totals["local_accuracy"] += float(output["local_accuracy"].item()) * tokens
            totals["local_mean_max"] += float(output["local_mean_max"].item()) * tokens
            counts += output["skill_counts"].detach().cpu().double()
            mass += output["responsibility_mass"].detach().cpu().double()
    reconstruction = totals["reconstruction"] / max(totals["tokens"], 1.0)
    shuffled = totals["reconstruction_shuffled"] / max(totals["tokens"], 1.0)
    hard = counts / counts.sum().clamp(min=1.0)
    marginal = mass / mass.sum().clamp(min=1e-12)
    entropy = -(marginal * marginal.clamp(min=1e-12).log()).sum()
    return {
        "reconstruction": reconstruction,
        "reconstruction_shuffled": shuffled,
        "latent_nll_gap": shuffled - reconstruction,
        "latent_relative_gain": (shuffled - reconstruction) / max(shuffled, 1e-12),
        "hard_max_fraction": float(hard.max().item()),
        "hard_nonempty_skills": float((counts > 0).sum().item()),
        "hard_min_count": float(counts.min().item()),
        "hard_marginal_entropy": float(entropy.item()),
        "posterior_entropy": totals["posterior_entropy"] / max(totals["windows"], 1.0),
        "local_hard_nll": totals["local_hard_nll"] / max(totals["tokens"], 1.0),
        "local_accuracy": totals["local_accuracy"] / max(totals["tokens"], 1.0),
        "local_mean_max": totals["local_mean_max"] / max(totals["tokens"], 1.0),
        "usage_kl": float(
            (marginal * (marginal.clamp(min=1e-12).log() + math.log(model.n_skills))).sum().item()
        ),
        "eval_windows": totals["windows"],
        **{f"count_z{k}": float(counts[k].item()) for k in range(model.n_skills)},
    }


def run_map(args: argparse.Namespace, map_name: str) -> dict[str, float]:
    cfg = OmegaConf.to_container(
        OmegaConf.load(f"configs/sage_{map_name}.yaml"), resolve=True
    )
    cfg["system"]["device"] = args.device
    cfg["system"]["data_device"] = args.device
    dataset = load_vault_dataset(cfg)
    stats = dataset.stats
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = CategoricalSkillDiscovery(
        n_agents=stats.n_agents,
        n_actions=stats.n_actions,
        obs_dim=stats.obs_dim,
        state_dim=stats.state_dim,
        n_skills=args.n_skills,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        segment_length=args.segment_length,
        beta=args.beta,
        usage_weight=args.usage_weight,
        lambda_local=args.lambda_local,
        temperature=args.temperature,
        add_agent_id=bool(cfg["system"].get("add_agent_id_to_obs", True)),
        device=str(device),
        local_objective=args.local_objective,
    )
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    split_rng = np.random.default_rng(args.seed + 101)
    permutation = split_rng.permutation(dataset.n_episodes)
    n_validation = max(1, int(round(0.1 * dataset.n_episodes)))
    validation = np.sort(permutation[:n_validation])
    training = np.sort(permutation[n_validation:])
    rng = np.random.default_rng(args.seed + 31)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    log_dir = Path(args.log_dir)
    output_dir = Path(args.output_dir) / map_name
    log_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{map_name}.jsonl"
    model.train()
    for update in range(1, args.updates + 1):
        selected = rng.choice(training, size=min(args.batch_size, len(training)), replace=False)
        batch = dataset.sample_indices(selected, device=model.device)
        optimizer.zero_grad()
        output = model(batch)
        output["loss"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        if update % 100 == 0 or update == args.updates:
            row = {
                "map": map_name,
                "update": update,
                "loss": float(output["loss"].item()),
                "reconstruction": float(output["reconstruction"].item()),
                "prior": float(output["prior"].item()),
                "usage": float(output["usage"].item()),
                "local_loss": float(output["local_loss"].item()),
                "local_accuracy": float(output["local_accuracy"].item()),
                "local_mean_max": float(output["local_mean_max"].item()),
                "grad_norm": float(grad_norm.item()),
                "hard_max_fraction": float(output["hard_max_fraction"].item()),
                "posterior_entropy": float(output["posterior_entropy"].item()),
                "marginal_entropy": float(output["marginal_entropy"].item()),
            }
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            print(f"[{map_name}] {json.dumps(row)}", flush=True)
        if args.eval_interval > 0 and update % args.eval_interval == 0:
            metrics = evaluate(model, dataset, validation[: args.eval_batch_size], args.eval_batch_size)
            row = {"map": map_name, "update": update, "phase": "periodic_eval", **metrics}
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            model.train()
    metrics = evaluate(model, dataset, validation, args.eval_batch_size)
    payload = {
        "map": map_name,
        "seed": args.seed,
        "updates": args.updates,
        "n_skills": args.n_skills,
        "latent_dim": args.latent_dim,
        "beta": args.beta,
        "usage_weight": args.usage_weight,
        "lambda_local": args.lambda_local,
        "temperature": args.temperature,
        "local_objective": args.local_objective,
        "training_episodes": len(training),
        "validation_episodes": len(validation),
        "model": model.state_dict(),
        "metrics": metrics,
    }
    torch.save(payload, output_dir / "model.pt")
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(f"[{map_name}] FINAL {json.dumps(metrics)}", flush=True)
    return metrics


def main() -> None:
    args = parse_args()
    for map_name in args.maps:
        run_map(args, map_name)


if __name__ == "__main__":
    main()
