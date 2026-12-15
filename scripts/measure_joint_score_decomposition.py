#!/usr/bin/env python3
"""How much does each score term move the joint exploration distribution?

The joint exploration draws the executed joint action from a Boltzmann
distribution over the candidate set C_t.  The score of a candidate is

    s(a) = zscore(Q_tot(s, a)) + beta * zscore(U(s, a)),

with U the absolute difference between the joint value of the online network
and the joint value of the frozen offline reference on the same joint action.
This script measures what each of the two terms does to that distribution on
the states of the offline data:

* the KL divergence between the distribution of the full score and the
  distribution of the joint value alone, and between the full score and the
  divergence term alone;
* how often the term changes the candidate the distribution puts most mass on;
* the expected number of agents that change their action under each
  distribution;
* the probability mass the distribution puts on the candidates in which two or
  more agents change their action at the same time.

The networks are the ones of a finished online run, so the measurement
describes the policy that produced the result under analysis.

Usage:
  python scripts/measure_joint_score_decomposition.py
  python scripts/measure_joint_score_decomposition.py --episodes 200
  python scripts/measure_joint_score_decomposition.py --config <cfg> --checkpoint <ckpt>
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf  # noqa: E402

from qmix.joint_explore import (  # noqa: E402
    JointExploreSettings,
    build_joint_candidates,
    exclude_greedy_action,
    joint_scores,
)
from sage.variants import _variant_learner  # noqa: E402
from training.factory import load_vault_dataset  # noqa: E402
from utils.checkpoint import load_qmix_checkpoint  # noqa: E402
from utils.paths import resolve_path  # noqa: E402


def kl(p: torch.Tensor, q: torch.Tensor) -> float:
    """KL(p || q) in nats, both already normalised."""
    p_safe = p.clamp_min(1e-12)
    q_safe = q.clamp_min(1e-12)
    return float((p_safe * (p_safe.log() - q_safe.log())).sum().item())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/sage_val_global_joint_3s_vs_5z.yaml",
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/joint_3s_vs_5z/seed1/sage_globalkl_online_seed1.pt",
    )
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--out", default="logs/joint_explore_analysis")
    args = parser.parse_args()

    cfg = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    dataset = load_vault_dataset(cfg)
    learner = _variant_learner(cfg, dataset, "globalkl")
    load_qmix_checkpoint(str(resolve_path(args.checkpoint)), learner, load_optimizer=False)
    if learner.offline_q_network is None or learner.offline_mixer is None:
        learner.freeze_reference()
    n_agents = dataset.stats.n_agents
    n_actions = dataset.stats.n_actions
    obs = dataset.obs
    actions = dataset.actions
    legals = dataset.avail_actions
    states = dataset.state
    filled = dataset.filled

    settings_full = JointExploreSettings(
        top_k=args.top_k, unc_mode="disagree", unc_beta=args.beta,
        temperature=args.temperature, q_weight=1.0,
    )
    settings_value = JointExploreSettings(
        top_k=args.top_k, unc_mode="disagree", unc_beta=0.0,
        temperature=args.temperature, q_weight=1.0,
    )
    settings_div = JointExploreSettings(
        top_k=args.top_k, unc_mode="disagree", unc_beta=1.0,
        temperature=args.temperature, q_weight=0.0,
    )

    n_ep = min(int(args.episodes), int(obs.shape[0]))
    totals = {
        "steps": 0,
        "candidates": 0.0,
        "kl_full_value": 0.0,
        "kl_full_div": 0.0,
        "kl_value_div": 0.0,
        "argmax_changed_by_div": 0,
        "argmax_changed_by_value": 0,
        "changed_full": 0.0,
        "changed_value": 0.0,
        "changed_div": 0.0,
        "mass_multi_full": 0.0,
        "mass_multi_value": 0.0,
        "mass_multi_div": 0.0,
        "argmax_full_multi": 0,
        "argmax_value_multi": 0,
        "argmax_div_multi": 0,
        "entropy_full": 0.0,
        "entropy_value": 0.0,
        "entropy_div": 0.0,
        "uncertainty": 0.0,
        "qtot_spread": 0.0,
    }

    with torch.no_grad():
        for ep in range(n_ep):
            rnn_state = None
            ref_state = None
            last_action = [None] * n_agents
            for t in range(int(obs.shape[1])):
                if float(filled[ep, t, 0]) <= 0.0:
                    break
                q_rows = []
                ref_rows = []
                legal_rows = []
                for i in range(n_agents):
                    pieces = [obs[ep, t, i]]
                    if last_action[i] is None:
                        last_oh = torch.zeros(n_actions)
                    else:
                        last_oh = F.one_hot(
                            torch.tensor(int(last_action[i])),
                            n_actions,
                        ).float()
                    pieces.append(last_oh)
                    if learner.add_agent_id_to_obs:
                        pieces.append(
                            F.one_hot(torch.tensor(i), n_agents).float()
                        )
                    obs_in = (
                        torch.cat(pieces, dim=-1).unsqueeze(0).to(learner.device)
                    )
                    q, rnn_state = learner.q_network(obs_in, rnn_state)
                    legal = legals[ep, t, i].bool().to(learner.device)
                    q_rows.append(q[0].masked_fill(~legal, -1e9))
                    legal_rows.append(legal)
                    q_ref, ref_state = learner.offline_q_network(obs_in, ref_state)
                    ref_rows.append(q_ref[0].masked_fill(~legal, -1e9))
                    last_action[i] = int(actions[ep, t, i, 0])
                q_masked = torch.stack(q_rows, dim=0)
                legal_tensor = torch.stack(legal_rows, dim=0)
                cand_actions, cand_qs, greedy_index, _ = build_joint_candidates(
                    q_masked, legal_tensor, settings_full
                )
                n_cand = int(cand_actions.shape[0])
                if n_cand < 2:
                    continue
                state_tensor = (
                    states[ep, t].view(1, 1, -1).expand(1, n_cand, -1).to(learner.device)
                )
                q_tot = learner.mixer(cand_qs.unsqueeze(0), state_tensor).reshape(-1)
                reference_qs = torch.stack(
                    [ref_rows[i][cand_actions[:, i]] for i in range(n_agents)],
                    dim=1,
                )
                ref_tot = learner.offline_mixer(
                    reference_qs.unsqueeze(0), state_tensor
                ).reshape(-1)
                uncertainty = (q_tot - ref_tot).abs()

                s_full = joint_scores(q_tot, uncertainty, settings_full)
                s_value = joint_scores(q_tot, uncertainty, settings_value)
                s_div = joint_scores(q_tot, uncertainty, settings_div)
                p_full = torch.softmax(
                    exclude_greedy_action(s_full, greedy_index) / args.temperature, dim=0
                )
                p_value = torch.softmax(
                    exclude_greedy_action(s_value, greedy_index) / args.temperature, dim=0
                )
                p_div = torch.softmax(
                    exclude_greedy_action(s_div, greedy_index) / args.temperature, dim=0
                )

                greedy = q_masked.argmax(dim=1)
                n_changed = (cand_actions != greedy.unsqueeze(0)).sum(dim=1).float()

                totals["steps"] += 1
                totals["candidates"] += n_cand
                totals["kl_full_value"] += kl(p_full, p_value)
                totals["kl_full_div"] += kl(p_full, p_div)
                totals["kl_value_div"] += kl(p_value, p_div)
                totals["argmax_changed_by_div"] += int(
                    int(p_full.argmax()) != int(p_value.argmax())
                )
                totals["argmax_changed_by_value"] += int(
                    int(p_full.argmax()) != int(p_div.argmax())
                )
                totals["changed_full"] += float((p_full * n_changed).sum())
                totals["changed_value"] += float((p_value * n_changed).sum())
                totals["changed_div"] += float((p_div * n_changed).sum())
                multi = (n_changed >= 2).float()
                totals["mass_multi_full"] += float((p_full * multi).sum())
                totals["mass_multi_value"] += float((p_value * multi).sum())
                totals["mass_multi_div"] += float((p_div * multi).sum())
                totals["argmax_full_multi"] += int(float(multi[int(p_full.argmax())]) > 0)
                totals["argmax_value_multi"] += int(float(multi[int(p_value.argmax())]) > 0)
                totals["argmax_div_multi"] += int(float(multi[int(p_div.argmax())]) > 0)
                totals["entropy_full"] += float(
                    (-(p_full.clamp_min(1e-12) * p_full.clamp_min(1e-12).log()).sum())
                )
                totals["entropy_value"] += float(
                    (-(p_value.clamp_min(1e-12) * p_value.clamp_min(1e-12).log()).sum())
                )
                totals["entropy_div"] += float(
                    (-(p_div.clamp_min(1e-12) * p_div.clamp_min(1e-12).log()).sum())
                )
                totals["uncertainty"] += float(uncertainty.mean())
                totals["qtot_spread"] += float(q_tot.std(unbiased=False))

    steps = max(totals["steps"], 1)
    result = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "episodes": n_ep,
        "steps": totals["steps"],
        "candidates_mean": totals["candidates"] / steps,
        "beta": args.beta,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "kl_full_vs_value": totals["kl_full_value"] / steps,
        "kl_full_vs_divergence": totals["kl_full_div"] / steps,
        "kl_value_vs_divergence": totals["kl_value_div"] / steps,
        "argmax_changed_by_divergence": totals["argmax_changed_by_div"] / steps,
        "argmax_changed_by_value": totals["argmax_changed_by_value"] / steps,
        "expected_changed_agents_full": totals["changed_full"] / steps,
        "expected_changed_agents_value": totals["changed_value"] / steps,
        "expected_changed_agents_divergence": totals["changed_div"] / steps,
        "mass_multi_agent_full": totals["mass_multi_full"] / steps,
        "mass_multi_agent_value": totals["mass_multi_value"] / steps,
        "mass_multi_agent_divergence": totals["mass_multi_div"] / steps,
        "argmax_multi_agent_full": totals["argmax_full_multi"] / steps,
        "argmax_multi_agent_value": totals["argmax_value_multi"] / steps,
        "argmax_multi_agent_divergence": totals["argmax_div_multi"] / steps,
        "entropy_full": totals["entropy_full"] / steps,
        "entropy_value": totals["entropy_value"] / steps,
        "entropy_divergence": totals["entropy_div"] / steps,
        "uncertainty_mean": totals["uncertainty"] / steps,
        "qtot_spread_mean": totals["qtot_spread"] / steps,
    }
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "joint_score_decomposition.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    for key, value in result.items():
        print(f"{key:36s} {value}")
    print(f"written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
