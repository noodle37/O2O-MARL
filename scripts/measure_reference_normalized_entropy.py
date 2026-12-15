#!/usr/bin/env python
"""Normalized entropy of the global-KL reference distribution.

scripts/measure_reference_shape.py prints the reference side per agent and
joint entropy, but its entropy is measured over the masked action set.  The
plan quotes a normalized entropy near 0.992 for the teacher distribution;
that number is the one obtained without masking the illegal actions.  This
script reports both readings side by side:

  masked      H / ln(n_avail), the distribution the protection term uses
  unmasked    H / ln(n_actions), over every action of the action set

It also reports the per-agent distance between the teacher and the uniform
distribution over the legal actions, which is the gap closed by the
"legal-action uniform reference" arm of the KL attribution.

Usage:
    python scripts/measure_reference_normalized_entropy.py \\
        --config configs/sage_val_global_3s_vs_5z.yaml \\
        --batches 20 --batch-size 128
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def measure(cfg: Dict[str, Any], batches: int, batch_size: int, seed: int) -> Dict[str, Any]:
    from sage.variants import _variant_learner
    from training.factory import load_vault_dataset
    from utils.checkpoint import load_qmix_checkpoint
    from utils.paths import resolve_path

    dataset = load_vault_dataset(cfg)
    learner = _variant_learner(cfg, dataset, "globalkl", None)
    load_qmix_checkpoint(str(resolve_path(cfg["checkpoint_path"])), learner, load_optimizer=False)
    if learner.offline_q_network is None:
        learner.freeze_reference()
    learner.q_network.eval()
    learner.offline_q_network.eval()

    rng = np.random.default_rng(seed)
    masked: List[float] = []
    unmasked: List[float] = []
    entropies: List[float] = []
    legal: List[float] = []
    top1: List[float] = []
    n_actions = 0
    alpha = float(cfg["sage"]["alpha"])
    for _ in range(batches):
        batch = dataset.sample(batch_size, rng, device=learner.device)
        with torch.no_grad():
            q = learner._reference_out(batch).float()
        avail = batch["avail_actions"][:, :-1]
        valid = (batch["filled"][:, :-1, 0] > 0.5) & avail.any(dim=-1).all(dim=-1)
        q = q[:, :-1]
        n_actions = q.shape[-1]

        logp = torch.log_softmax(q / alpha, dim=-1)
        ent = -(logp.exp() * logp).sum(-1)
        unmasked.append((ent / float(np.log(n_actions)))[valid].mean().item())

        logp = torch.log_softmax(q.masked_fill(~avail, -1e9) / alpha, dim=-1)
        p = logp.exp()
        ent = -(p * logp).sum(-1)
        n_legal = avail.sum(-1).float()
        max_ent = torch.log(n_legal.clamp(min=1.0001))
        masked.append((ent / max_ent)[valid].mean().item())
        entropies.append(ent[valid].mean().item())
        legal.append(n_legal[valid].mean().item())
        top1.append(p.max(-1).values[valid].mean().item())

    mean_ent = float(np.mean(entropies))
    mean_legal = float(np.mean(legal))
    return {
        "scenario": str(cfg["task"]["scenario"]),
        "checkpoint": str(cfg["checkpoint_path"]),
        "alpha": alpha,
        "n_actions": n_actions,
        "mean_legal_actions_per_agent": mean_legal,
        "mean_agent_entropy_nats": mean_ent,
        "normalized_entropy_masked": float(np.mean(masked)),
        "normalized_entropy_unmasked": float(np.mean(unmasked)),
        "mean_top1_probability_mass": float(np.mean(top1)),
        "mean_kl_teacher_to_uniform_per_agent_nats": float(np.log(mean_legal) - mean_ent),
        "batches": batches,
        "batch_size": batch_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", required=True)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--out", default=os.path.join(ROOT, "logs", "reference_shape", "normalized_entropy.json")
    )
    args = parser.parse_args()

    from omegaconf import OmegaConf

    from utils.paths import ensure_project_root

    ensure_project_root()
    rows = []
    for config_path in args.config:
        cfg = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
        seed = int(cfg["seed"]) if args.seed is None else args.seed
        row = measure(cfg, args.batches, args.batch_size, seed)
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)
    print("Wrote " + args.out)


if __name__ == "__main__":
    main()