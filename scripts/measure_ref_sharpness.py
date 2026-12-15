#!/usr/bin/env python
"""Sharpness of the frozen offline reference distribution pi_ref.

For one offline checkpoint per map, on batches drawn from the offline vault:

  * the action gap of Q_ref over legal actions (max - second max) and the
    legal-action Q range (max - min), over agent-steps with at least two legal
    actions,
  * at alpha = 1.0 the entropy H(pi_ref), H / log(n_legal), the largest action
    probability max_a pi_ref(a), the mass on the action the data took and the
    argmax agreement with it,
  * the same entropy / top-1 readings across a temperature sweep, which is what
    a sampling temperature T_0 would see.

Agent-steps with a single legal action are counted separately: there the
reference distribution is a point mass whatever the temperature.

Usage:
    python scripts/measure_ref_sharpness.py \
        --config configs/sage_val_global_3s_vs_5z.yaml \
        --config configs/sage_val_global_5m_vs_6m.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.paths import ensure_project_root  # noqa: E402


def _quantiles(values: np.ndarray) -> Dict[str, float]:
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "q10": float(np.quantile(values, 0.10)),
        "q90": float(np.quantile(values, 0.90)),
    }


def measure(learner, dataset, temps: List[float], batches: int, batch_size: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    device = learner.device
    gaps, ranges, legal_counts = [], [], []
    per_temp: Dict[float, Dict[str, List[np.ndarray]]] = {t: defaultdict(list) for t in temps}
    alpha_stats: Dict[str, List[np.ndarray]] = defaultdict(list)

    for _ in range(batches):
        batch = dataset.sample(batch_size, rng, device=device)
        with torch.no_grad():
            q = learner._reference_out(batch).float()[:, :-1]
        avail = batch["avail_actions"][:, :-1].bool()
        actions = batch["actions"][:, :-1, :, 0].long()
        valid = (batch["filled"][:, :-1, 0] > 0.5) & avail.any(dim=-1).all(dim=-1)
        if not bool(valid.any()):
            continue
        q = q[valid]
        avail = avail[valid]
        actions = actions[valid]

        q_masked = q.masked_fill(~avail, -1e9)
        legal = avail.sum(dim=-1)
        multi = legal >= 2
        top2 = torch.topk(q_masked, k=2, dim=-1).values
        gap = (top2[:, :, 0] - top2[:, :, 1])[multi].cpu().numpy()
        q_min = q.masked_fill(~avail, 1e9).min(dim=-1).values
        q_range = (top2[:, :, 0] - q_min)[multi].cpu().numpy()
        gaps.append(gap)
        ranges.append(q_range)
        legal_counts.append(legal.flatten().cpu().numpy().astype(np.float64))

        for temp in temps:
            logp = torch.log_softmax(q_masked / temp, dim=-1)
            p = logp.exp()
            ent = -(p * logp).sum(dim=-1)
            top1 = p.max(dim=-1).values
            per_temp[temp]["entropy"].append(ent.flatten().cpu().numpy())
            per_temp[temp]["top1"].append(top1.flatten().cpu().numpy())
            per_temp[temp]["joint_entropy"].append(ent.sum(dim=-1).cpu().numpy())
            per_temp[temp]["joint_top1"].append(top1.prod(dim=-1).cpu().numpy())
            per_temp[temp]["expected_deviations"].append((1.0 - top1).sum(dim=-1).cpu().numpy())
            if abs(temp - 1.0) < 1e-12:
                data_p = p.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
                alpha_stats["mass_on_data_action"].append(data_p.flatten().cpu().numpy())
                alpha_stats["agent_argmax_match"].append(
                    (p.argmax(dim=-1) == actions).float().flatten().cpu().numpy()
                )
                alpha_stats["joint_argmax_match"].append(
                    ((p.argmax(dim=-1) == actions).all(dim=-1)).float().cpu().numpy()
                )
                alpha_stats["mass_on_data_joint"].append(data_p.prod(dim=-1).cpu().numpy())

    gap_arr = np.concatenate(gaps)
    range_arr = np.concatenate(ranges)
    legal_arr = np.concatenate(legal_counts)
    multi_mask = legal_arr >= 2

    out: Dict[str, Any] = {
        "n_agent_samples": int(legal_arr.size),
        "share_single_legal_action": float((~multi_mask).mean()),
        "n_legal_actions": _quantiles(legal_arr),
        "n_legal_actions_multi": _quantiles(legal_arr[multi_mask]),
        "q_gap_top1_top2_multi": _quantiles(gap_arr),
        "q_gap_share_below_multi": {
            "0.1": float((gap_arr < 0.1).mean()),
            "0.3": float((gap_arr < 0.3).mean()),
            "1.0": float((gap_arr < 1.0).mean()),
        },
        "q_range_max_min_multi": _quantiles(range_arr),
        "uniform_top1_multi": float((1.0 / legal_arr[multi_mask]).mean()),
        "uniform_entropy_multi": float(np.log(legal_arr[multi_mask]).mean()),
        "alpha_1.0": {key: _quantiles(np.concatenate(value)) for key, value in alpha_stats.items()},
        "temperatures": {},
    }
    for temp in temps:
        ent = np.concatenate(per_temp[temp]["entropy"])
        top1 = np.concatenate(per_temp[temp]["top1"])
        joint_ent = np.concatenate(per_temp[temp]["joint_entropy"])
        joint_top1 = np.concatenate(per_temp[temp]["joint_top1"])
        dev = np.concatenate(per_temp[temp]["expected_deviations"])
        ent_m, top1_m = ent[multi_mask], top1[multi_mask]
        out["temperatures"][str(temp)] = {
            "entropy_mean": float(ent.mean()),
            "entropy_median": float(np.median(ent)),
            "entropy_mean_multi": float(ent_m.mean()),
            "entropy_over_log_legal_multi": float((ent_m / np.log(legal_arr[multi_mask])).mean()),
            "top1_mean": float(top1.mean()),
            "top1_median": float(np.median(top1)),
            "top1_mean_multi": float(top1_m.mean()),
            "top1_median_multi": float(np.median(top1_m)),
            "top1_q10_multi": float(np.quantile(top1_m, 0.10)),
            "top1_q90_multi": float(np.quantile(top1_m, 0.90)),
            "top1_share_above_0.9_multi": float((top1_m > 0.9).mean()),
            "top1_share_below_0.3_multi": float((top1_m < 0.3).mean()),
            "joint_entropy_mean": float(joint_ent.mean()),
            "effective_joint_support": float(np.exp(joint_ent.mean())),
            "joint_argmax_mass_mean": float(joint_top1.mean()),
            "expected_agents_off_argmax": float(dev.mean()),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", required=True)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--temps", type=float, nargs="+", default=[1.0, 0.5, 0.3, 0.2, 0.1, 0.05])
    parser.add_argument("--out", default=os.path.join(ROOT, "logs", "reference_shape", "ref_sharpness.json"))
    args = parser.parse_args()

    ensure_project_root()
    from omegaconf import OmegaConf

    from training.factory import load_vault_dataset
    from utils.checkpoint import load_qmix_checkpoint
    from utils.paths import resolve_path

    results = []
    for config_path in args.config:
        cfg = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
        dataset = load_vault_dataset(cfg)
        stats = dataset.stats
        print(
            f"[{config_path}] episodes={stats.n_episodes} agents={stats.n_agents} "
            f"actions={stats.n_actions} obs={stats.obs_dim}",
            flush=True,
        )
        from sage.variants import _variant_learner

        learner = _variant_learner(cfg, dataset, "globalkl", None)
        load_qmix_checkpoint(str(resolve_path(cfg["checkpoint_path"])), learner, load_optimizer=False)
        if learner.offline_q_network is None:
            learner.freeze_reference()
        learner.q_network.eval()
        learner.offline_q_network.eval()

        row = measure(learner, dataset, args.temps, args.batches, args.batch_size, int(cfg["seed"]))
        entry = {
            "config": config_path,
            "scenario": str(cfg["task"]["scenario"]),
            "dataset": str(cfg["task"]["dataset"]),
            "checkpoint": str(cfg["checkpoint_path"]),
            "alpha": float((cfg.get("sage") or {}).get("alpha", 1.0)),
            "n_agents": int(stats.n_agents),
            "n_actions": int(stats.n_actions),
            "batches": args.batches,
            "batch_size": args.batch_size,
            "measurement": row,
        }
        print(json.dumps(entry, indent=2), flush=True)
        results.append(entry)
        del learner, dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
