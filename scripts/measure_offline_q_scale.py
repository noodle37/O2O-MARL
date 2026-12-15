#!/usr/bin/env python
"""Q_tot scale of an offline checkpoint and the OVM activation it implies at t=0.

On vault batches, with the checkpoint used both as the online network and as
the frozen offline memory (the state an online run starts from):

  * Q_tot of the executed joint action (chosen_tot),
  * the TD(lambda) target built from the checkpoint's own target network,
  * the share of steps where the offline Q_tot exceeds the TD target, i.e. the
    OVM activation rate, and the mean gap off_tot - td_target.

Usage:
    python scripts/measure_offline_q_scale.py \
        --config configs/ovmse_offline_5m_vs_6m_medium.yaml \
        --checkpoint checkpoints/dare_o2o_20261115/5m_vs_6m/offline/ovmse_paper_seed1_best.pt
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--batches", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    ensure_project_root()
    from omegaconf import OmegaConf

    from ovmse.targets import build_td_lambda_targets, td_step_mask_from_batch
    from training.factory import build_learner, load_vault_dataset
    from utils.checkpoint import load_qmix_checkpoint

    cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    dataset = load_vault_dataset(cfg)
    rng = np.random.default_rng(int(cfg["seed"]))

    results: List[Dict[str, Any]] = []
    for ckpt in args.checkpoint:
        learner = build_learner(cfg, dataset)
        load_qmix_checkpoint(ckpt, learner, load_optimizer=False)
        learner.target_q_network.load_state_dict(learner.q_network.state_dict())
        learner.target_mixer.load_state_dict(learner.mixer.state_dict())
        learner.load_offline_for_ovm(ckpt)
        learner.q_network.eval()
        learner.target_q_network.eval()

        chosen, targets, gaps, acts = [], [], [], []
        for _ in range(args.batches):
            batch = dataset.sample(args.batch_size, rng, device=learner.device)
            term = batch["terminated"][:, :-1].float()
            if term.dim() == 3 and term.shape[2] > 1:
                term = term.max(dim=2, keepdim=True)[0]
            mask = batch["filled"][:, :-1].float()
            mask[:, 1:] = mask[:, 1:] * (1.0 - term[:, :-1])
            td_mask = td_step_mask_from_batch(batch, mask, term)
            with torch.no_grad():
                tmac = learner._forward_qs(batch, target=True)
                mac = learner._forward_qs(batch, target=False)
                avail = batch["avail_actions"]
                mac_sel = torch.where(avail, mac, torch.tensor(-9999999.0, device=learner.device))
                max_actions = torch.argmax(mac_sel, dim=3, keepdim=True)
                tmax_q = torch.gather(tmac, 3, max_actions)
                chosen_q = torch.gather(mac, 3, batch["actions"].long())
                chosen_tot, target_max_tot, _ = learner._mixing(
                    chosen_q, tmax_q, batch["state"], batch["reward"]
                )
                td_targets = build_td_lambda_targets(
                    batch["reward"][:, :-1],
                    batch["terminated"][:, :-1].max(dim=2, keepdim=True)[0],
                    mask,
                    target_max_tot,
                    learner.gamma,
                    learner.td_lambda,
                    td_mask=td_mask,
                )
                off_tot = learner._offline_chosen_tot(batch, batch["actions"], batch["state"])
            valid = td_mask > 0.5
            chosen.append(chosen_tot[:, :-1][valid].cpu().numpy())
            targets.append(td_targets[valid].cpu().numpy())
            gaps.append((off_tot - td_targets)[valid].cpu().numpy())
            acts.append((off_tot > td_targets)[valid].cpu().numpy())

        c = np.concatenate(chosen)
        t = np.concatenate(targets)
        g = np.concatenate(gaps)
        a = np.concatenate(acts)
        row = {
            "checkpoint": ckpt,
            "steps": int(c.size),
            "chosen_q_tot_mean": float(c.mean()),
            "chosen_q_tot_median": float(np.median(c)),
            "chosen_q_tot_std": float(c.std()),
            "td_target_mean": float(t.mean()),
            "td_target_median": float(np.median(t)),
            "off_minus_td_mean": float(g.mean()),
            "off_minus_td_median": float(np.median(g)),
            "ovm_activation_rate": float(a.mean()),
        }
        print(json.dumps(row, indent=2), flush=True)
        results.append(row)
        del learner
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)


if __name__ == "__main__":
    main()
