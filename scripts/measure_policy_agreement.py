#!/usr/bin/env python
"""Agreement between the frozen offline policy and the online policy on offline states.

For each (map, arm) pair of the skill-free KL ablation this loads the frozen
offline reference and the final online checkpoint of the arm, then on offline
replay batches reports

* per-agent and joint argmax agreement between the two policies,
* the same agreement against the joint action the data actually took,
* the reference distribution's mass on the online policy's joint argmax.

Usage:
    python scripts/measure_policy_agreement.py \
        --pair configs/sage_val_global_6h_vs_8z.yaml:checkpoints/sage_val_global_6h_vs_8z/seed1/sage_globalkl_online_seed1.pt \
        --pair configs/sage_val_none_6h_vs_8z.yaml:checkpoints/sage_val_none_6h_vs_8z/seed1/sage_globalkl_online_seed1.pt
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

from utils.paths import ensure_project_root  # noqa: E402


def measure(learner, dataset, batches: int, batch_size: int, seed: int) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    rows: Dict[str, List[float]] = {
        "online_vs_offline_agent": [],
        "online_vs_offline_joint": [],
        "offline_vs_data_agent": [],
        "offline_vs_data_joint": [],
        "online_vs_data_agent": [],
        "online_vs_data_joint": [],
        "ref_mass_on_online_joint": [],
        "ref_mass_on_data_joint": [],
    }
    for _ in range(batches):
        batch = dataset.sample(batch_size, rng, device=learner.device)
        with torch.no_grad():
            q_off = learner._reference_out(batch).float()
            q_on = learner._forward_qs(batch).float()
        avail = batch["avail_actions"]
        actions = batch["actions"][..., 0].long()
        valid = (batch["filled"][..., 0] > 0.5) & avail.any(dim=-1).all(dim=-1)
        a_off = q_off.masked_fill(~avail, -1e9).argmax(dim=-1)
        a_on = q_on.masked_fill(~avail, -1e9).argmax(dim=-1)
        p_off = torch.softmax(q_off.masked_fill(~avail, -1e9), dim=-1)

        def rate(a, b):
            return (a == b).float()

        rows["online_vs_offline_agent"].append(float(rate(a_on, a_off)[valid].mean().item()))
        rows["online_vs_offline_joint"].append(float(rate(a_on, a_off).min(dim=-1).values[valid].mean().item()))
        rows["offline_vs_data_agent"].append(float(rate(a_off, actions)[valid].mean().item()))
        rows["offline_vs_data_joint"].append(float(rate(a_off, actions).min(dim=-1).values[valid].mean().item()))
        rows["online_vs_data_agent"].append(float(rate(a_on, actions)[valid].mean().item()))
        rows["online_vs_data_joint"].append(float(rate(a_on, actions).min(dim=-1).values[valid].mean().item()))
        mass_on = p_off.gather(-1, a_on.unsqueeze(-1)).squeeze(-1).prod(dim=-1)
        mass_data = p_off.gather(-1, actions.unsqueeze(-1)).squeeze(-1).prod(dim=-1)
        rows["ref_mass_on_online_joint"].append(float(mass_on[valid].mean().item()))
        rows["ref_mass_on_data_joint"].append(float(mass_data[valid].mean().item()))
    return {k: float(np.mean(v)) for k, v in rows.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", action="append", required=True, help="config.yaml:online_checkpoint.pt")
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out", default=os.path.join(ROOT, "logs", "reference_shape", "policy_agreement.json"))
    args = parser.parse_args()

    ensure_project_root()
    from omegaconf import OmegaConf

    from sage.variants import _variant_learner
    from training.factory import load_vault_dataset
    from utils.checkpoint import load_qmix_checkpoint
    from utils.paths import resolve_path

    results = []
    for pair in args.pair:
        config_path, online_ckpt = pair.split(":", 1)
        cfg = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
        dataset = load_vault_dataset(cfg)
        learner = _variant_learner(cfg, dataset, "globalkl", None)
        load_qmix_checkpoint(str(resolve_path(cfg["checkpoint_path"])), learner, load_optimizer=False)
        if learner.offline_q_network is None:
            learner.freeze_reference()
        load_qmix_checkpoint(str(resolve_path(online_ckpt)), learner, load_optimizer=False)
        learner.q_network.eval()
        learner.offline_q_network.eval()
        row = measure(learner, dataset, args.batches, args.batch_size, int(cfg["seed"]))
        print(f"[{config_path}] {online_ckpt}", flush=True)
        print(json.dumps(row, indent=2), flush=True)
        results.append({"config": config_path, "online_checkpoint": online_ckpt, **row})
        del learner, dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
