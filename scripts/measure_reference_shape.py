#!/usr/bin/env python
"""Shape of the global-KL reference distribution and of the data's joint support.

Two independent readings on one offline checkpoint + one vault dataset:

1. Data side.  How many distinct joint actions does the offline data carry at
   (near-)repeated states?  The existing coverage measurement keys states on
   exact byte equality of the state vector.  The vaults store every trajectory
   several times, so this script reports the raw reading, de-duplicates whole
   episodes, and repeats the measurement with nearest neighbours in state
   space on the de-duplicated data.

2. Reference side.  For the frozen offline policy used by the global-KL
   protection: per-agent entropy, joint entropy, effective joint support, the
   probability mass on the joint action the data actually took, and the argmax
   agreement with the data joint action - all as a function of the protection
   temperature alpha (the code uses alpha = 1.0).

Usage:
    python scripts/measure_reference_shape.py \
        --config configs/sage_val_global_5m_vs_6m.yaml \
        --config configs/sage_val_global_6h_vs_8z.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.paths import ensure_project_root  # noqa: E402


def _joint_codes(actions: np.ndarray, n_actions: int) -> np.ndarray:
    code = np.zeros(actions.shape[0], dtype=np.int64)
    for i in range(actions.shape[1]):
        code = code * n_actions + actions[:, i].astype(np.int64)
    return code


def _episode_hashes(state_np: np.ndarray, act_np: np.ndarray, valid: np.ndarray):
    hashes, state_only = [], []
    for ep in range(state_np.shape[0]):
        ts = np.flatnonzero(valid[ep])
        if ts.size == 0:
            hashes.append(None)
            state_only.append(None)
            continue
        s = np.ascontiguousarray(state_np[ep, ts]).tobytes()
        a = np.ascontiguousarray(act_np[ep, ts]).tobytes()
        hashes.append(hash(s + a))
        state_only.append(hash(s))
    return hashes, state_only


def data_side(dataset, n_actions: int, device: torch.device, queries: int, seed: int) -> Dict[str, Any]:
    state = dataset.state
    actions = dataset.actions
    filled = dataset.filled[..., 0]
    n_ep = state.shape[0]
    valid = (filled[:, :-1] > 0.5).cpu().numpy()
    state_np = state[:, :-1].cpu().numpy()
    act_np = actions[:, :-1, :, 0].cpu().numpy()

    ep_idx, t_idx = np.nonzero(valid)
    flat_states = state_np[ep_idx, t_idx]
    flat_actions = act_np[ep_idx, t_idx]
    codes = _joint_codes(flat_actions, n_actions)
    keys = [np.ascontiguousarray(row).tobytes() for row in flat_states]

    raw_counts = Counter(keys)
    raw_joint: Dict[bytes, Counter] = defaultdict(Counter)
    for key, code in zip(keys, codes):
        raw_joint[key][int(code)] += 1
    raw_support = [len(raw_joint[k]) for k, c in raw_counts.items() if c >= 2]

    ep_hashes, ep_state_hashes = _episode_hashes(state_np, act_np, valid)
    ep_counter = Counter(h for h in ep_hashes if h is not None)
    ep_state_counter = Counter(h for h in ep_state_hashes if h is not None)
    seen = set()
    keep_ep = np.zeros(n_ep, dtype=bool)
    for ep, h in enumerate(ep_hashes):
        if h is None or h in seen:
            continue
        seen.add(h)
        keep_ep[ep] = True

    raw_summary = {
        "n_transitions": int(len(keys)),
        "n_distinct_states": int(len(raw_counts)),
        "transitions_in_repeated_states": int(sum(c for c in raw_counts.values() if c >= 2)),
        "exact_repeat_joint_support_mean": float(np.mean(raw_support)) if raw_support else 0.0,
        "exact_repeat_joint_support_max": int(np.max(raw_support)) if raw_support else 0,
        "n_episodes": int(sum(1 for h in ep_hashes if h is not None)),
        "n_duplicated_episodes": int(sum(v - 1 for v in ep_counter.values() if v > 1)),
        "n_duplicated_state_sequences": int(sum(v - 1 for v in ep_state_counter.values() if v > 1)),
        "n_unique_episodes": int(keep_ep.sum()),
    }

    # ---- de-duplicated reading -------------------------------------------
    keep_trans = keep_ep[ep_idx]
    ep_idx, t_idx = ep_idx[keep_trans], t_idx[keep_trans]
    flat_states = flat_states[keep_trans]
    flat_actions = flat_actions[keep_trans]
    codes = codes[keep_trans]
    keys = [np.ascontiguousarray(row).tobytes() for row in flat_states]

    key_counts = Counter(keys)
    key_joint: Dict[bytes, Counter] = defaultdict(Counter)
    for key, code in zip(keys, codes):
        key_joint[key][int(code)] += 1
    n_trans = len(keys)
    dup_mask = np.asarray([key_counts[k] >= 2 for k in keys])
    support = [len(key_joint[k]) for k, c in key_counts.items() if c >= 2]

    x = torch.as_tensor(flat_states, dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    q_idx = rng.choice(n_trans, size=min(queries, n_trans), replace=False)
    ep_of = torch.as_tensor(ep_idx, dtype=torch.long, device=device)
    codes_t = torch.as_tensor(codes, dtype=torch.long, device=device)
    acts_t = torch.as_tensor(flat_actions.astype(np.int64), device=device)

    nn1_joint, nn1_agent, nn1_dist = [], [], []
    nn10_support, nn10_entropy, nn10_agent = [], [], []
    chunk = 128
    for start in range(0, len(q_idx), chunk):
        idx = torch.as_tensor(q_idx[start : start + chunk], dtype=torch.long, device=device)
        d = torch.cdist(x[idx], x)
        same_ep = ep_of[idx].unsqueeze(1) == ep_of.unsqueeze(0)
        d = d.masked_fill(same_ep, float("inf"))
        k = min(10, d.shape[1] - 1)
        dist, nbr = torch.topk(d, k=k, dim=1, largest=False)
        nn1_dist.append(dist[:, 0].cpu().numpy())
        nn1_joint.append((codes_t[nbr[:, 0]] == codes_t[idx]).float().cpu().numpy())
        nn1_agent.append((acts_t[nbr[:, 0]] == acts_t[idx]).float().mean(dim=1).cpu().numpy())
        nbr_acts = acts_t[nbr]
        nn10_agent.append((nbr_acts == acts_t[idx].unsqueeze(1)).float().mean(dim=(1, 2)).cpu().numpy())
        for row in codes_t[nbr].cpu().numpy():
            counts = np.bincount(row)
            counts = counts[counts > 0].astype(np.float64)
            p = counts / counts.sum()
            nn10_support.append(len(counts))
            nn10_entropy.append(float(-(p * np.log(p)).sum()))

    rand_a = rng.choice(n_trans, size=min(queries, n_trans), replace=False)
    rand_b = rng.choice(n_trans, size=min(queries, n_trans), replace=False)
    nn1_dist_arr = np.concatenate(nn1_dist)
    nn1_joint_arr = np.concatenate(nn1_joint)
    close = nn1_dist_arr <= np.quantile(nn1_dist_arr, 0.25)

    return {
        "raw_with_duplicates": raw_summary,
        "dedup": {
            "n_transitions": int(n_trans),
            "n_distinct_states": int(len(key_counts)),
            "n_states_repeated": int(sum(1 for c in key_counts.values() if c >= 2)),
            "transitions_in_repeated_states": int(dup_mask.sum()),
            "share_in_repeated_states": float(dup_mask.mean()),
            "exact_repeat_joint_support_mean": float(np.mean(support)) if support else 0.0,
            "exact_repeat_joint_support_max": int(np.max(support)) if support else 0,
            "nn1_joint_match": float(nn1_joint_arr.mean()),
            "nn1_agent_match": float(np.concatenate(nn1_agent).mean()),
            "nn1_joint_match_closest_quartile": float(nn1_joint_arr[close].mean()),
            "nn1_distance_median": float(np.median(nn1_dist_arr)),
            "nn1_distance_q25": float(np.quantile(nn1_dist_arr, 0.25)),
            "nn10_joint_support_mean": float(np.mean(nn10_support)),
            "nn10_joint_entropy_mean": float(np.mean(nn10_entropy)),
            "nn10_agent_match_mean": float(np.concatenate(nn10_agent).mean()),
            "random_pair_joint_match": float((codes[rand_a] == codes[rand_b]).mean()),
            "random_pair_agent_match": float((flat_actions[rand_a] == flat_actions[rand_b]).mean()),
            "n_queries": int(len(q_idx)),
        },
    }


def reference_side(learner, dataset, alphas: List[float], batches: int, batch_size: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    acc: Dict[float, Dict[str, List[float]]] = {a: defaultdict(list) for a in alphas}
    for _ in range(batches):
        batch = dataset.sample(batch_size, rng, device=learner.device)
        with torch.no_grad():
            q = learner._reference_out(batch).float()
        avail = batch["avail_actions"][:, :-1]
        actions = batch["actions"][:, :-1, :, 0].long()
        valid = (batch["filled"][:, :-1, 0] > 0.5) & avail.any(dim=-1).all(dim=-1)
        q = q[:, :-1]
        for alpha in alphas:
            logp = torch.log_softmax(q.masked_fill(~avail, -1e9) / alpha, dim=-1)
            p = logp.exp()
            ent = -(p * logp).sum(dim=-1)
            joint_ent = ent.sum(dim=-1)
            data_p = p.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            joint_p = data_p.prod(dim=-1)
            agent_match = (p.argmax(dim=-1) == actions).float()
            joint_match = (agent_match.min(dim=-1).values > 0.5).float()
            v = valid
            acc[alpha]["agent_entropy"].append(float(ent[v].mean().item()))
            acc[alpha]["joint_entropy"].append(float(joint_ent[v].mean().item()))
            acc[alpha]["mass_on_data_joint"].append(float(joint_p[v].mean().item()))
            acc[alpha]["mass_on_data_joint_median"].append(float(joint_p[v].median().item()))
            acc[alpha]["joint_argmax_match"].append(float(joint_match[v].mean().item()))
            acc[alpha]["agent_argmax_match"].append(float(agent_match[v].mean().item()))
            acc[alpha]["top1_mass"].append(float(p.max(dim=-1).values.mean().item()))
    out = {}
    for alpha in alphas:
        row = {k: float(np.mean(v)) for k, v in acc[alpha].items()}
        row["effective_joint_support"] = float(np.exp(row["joint_entropy"]))
        row["alpha"] = alpha
        out[str(alpha)] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", required=True)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--queries", type=int, default=1500)
    parser.add_argument("--alphas", type=float, nargs="+", default=[1.0, 0.5, 0.25, 0.1])
    parser.add_argument("--skip-reference", action="store_true")
    parser.add_argument("--out", default=os.path.join(ROOT, "logs", "reference_shape", "measurement.json"))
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
            f"actions={stats.n_actions} state={stats.state_dim}",
            flush=True,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        data = data_side(dataset, stats.n_actions, device, args.queries, int(cfg["seed"]))
        print(json.dumps(data, indent=2), flush=True)

        entry = {
            "config": config_path,
            "scenario": str(cfg["task"]["scenario"]),
            "checkpoint": str(cfg["checkpoint_path"]),
            "data": data,
        }
        if not args.skip_reference:
            from sage.variants import _variant_learner

            learner = _variant_learner(cfg, dataset, "globalkl", None)
            load_qmix_checkpoint(str(resolve_path(cfg["checkpoint_path"])), learner, load_optimizer=False)
            if learner.offline_q_network is None:
                learner.freeze_reference()
            learner.q_network.eval()
            learner.offline_q_network.eval()
            ref = reference_side(learner, dataset, args.alphas, args.batches, args.batch_size, int(cfg["seed"]))
            print(json.dumps(ref, indent=2), flush=True)
            entry["reference"] = ref
            del learner
        results.append(entry)
        del dataset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
