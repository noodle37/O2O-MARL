#!/usr/bin/env python3
"""Operational check for the SAGE partition-semantics control arms (plan 3.3).

For every arm a decoder f(local observation of agent i, own previous action,
e_z) -> teammate action is trained with the same structure and budget as the
SAGE discovery stage: windows of segment_length steps, one source agent and
one different target agent per window, a SkillDecoder unrolled over the
window, cross entropy against the teammate action.

The only difference between the arms is the label partition that produces e_z.
A lower held-out reconstruction loss means the partition carries more
collaboration semantics.

Usage:
    /home/jxy/miniconda3/envs/marlr/bin/python scripts/check_partition_semantics.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sage.networks import SkillDecoder, augment_observations, unroll_cell  # noqa: E402

ARM_A_SKILL_DATA = "checkpoints/sage_partA_5m_vs_6m/skill_data.pt"
ARM_B_SKILL_DATA = "checkpoints/sage_partB_5m_vs_6m/skill_data.pt"
ARM_C_SKILL_DATA = "checkpoints/sage_partC_5m_vs_6m/skill_data.pt"

N_SKILLS = 16
LATENT_DIM = 32
HIDDEN_DIM = 64
SEGMENT_LENGTH = 10
UPDATES = 5000
BATCH_SIZE = 64
LEARNING_RATE = 5e-4
EVAL_EVERY = 100
EVAL_BATCHES = 8
HOLDOUT_FRACTION = 0.1
SEED = 20261205

DATASET_CFG = {
    "task": {
        "source": "cfcql",
        "env": "smac_v1",
        "scenario": "5m_vs_6m",
        "dataset": "Medium",
    },
    "system": {"device": "cuda", "data_device": "cuda"},
}


def load_dataset():
    from training.factory import load_vault_dataset

    return load_vault_dataset(DATASET_CFG)


def build_windows(dataset, indices, labels, device, rng, add_agent_id):
    """Windows of SEGMENT_LENGTH steps with a random source/target agent pair."""
    batch = dataset.sample_indices(indices, device=device)
    n_agents = int(dataset.stats.n_agents)
    n_actions = int(dataset.stats.n_actions)
    actions = batch["actions"][:, :-1, :, 0].long()
    augmented = augment_observations(
        batch["obs"][:, :-1], batch["actions"][:, :-1], n_actions, add_agent_id
    )
    rows, starts, ends = [], [], []
    for row in range(len(indices)):
        length = int(batch["filled"][row, :-1, 0].sum().item())
        for start in range(0, length, SEGMENT_LENGTH):
            rows.append(row)
            starts.append(start)
            ends.append(min(start + SEGMENT_LENGTH, length))
    rows_t = torch.tensor(rows, device=device, dtype=torch.long)
    starts_t = torch.tensor(starts, device=device, dtype=torch.long)
    ends_t = torch.tensor(ends, device=device, dtype=torch.long)
    times = starts_t.unsqueeze(1) + torch.arange(SEGMENT_LENGTH, device=device)
    times = torch.minimum(times, ends_t.unsqueeze(1) - 1)
    mask = (torch.arange(SEGMENT_LENGTH, device=device).unsqueeze(0) < (ends_t - starts_t).unsqueeze(1)).float()
    source_agents = torch.tensor(
        rng.integers(0, n_agents, size=len(rows)), device=device, dtype=torch.long
    )
    offset = torch.tensor(
        rng.integers(1, n_agents, size=len(rows)), device=device, dtype=torch.long
    )
    target_agents = (source_agents + offset) % n_agents
    source = augmented[rows_t.unsqueeze(1), times, source_agents.unsqueeze(1)]
    target_actions = actions[rows_t.unsqueeze(1), times, target_agents.unsqueeze(1)]
    # Per-transition labels. For arm A the labels are constant inside a
    # window, so this reproduces the discovery objective exactly; for arms B
    # and C every transition carries its own label.
    label = labels[rows_t.unsqueeze(1), times]
    return source, target_actions, label, mask


def reconstruction_loss(decoder, embedding, source, target_actions, label, mask, use_label=True):
    if use_label:
        vectors = embedding(label)
        inputs = torch.cat([source, vectors], dim=-1)
    else:
        inputs = source
    logits = unroll_cell(decoder, inputs.unsqueeze(2)).squeeze(2)
    n_actions = logits.shape[-1]
    loss = F.cross_entropy(
        logits.reshape(-1, n_actions), target_actions.reshape(-1), reduction="none"
    ).reshape(label.shape)
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


def run_arm(name, skill_data_path, dataset, labels, add_agent_id, device, use_label=True):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    n_episodes = dataset.n_episodes
    holdout_rng = np.random.default_rng(SEED)
    holdout = holdout_rng.choice(n_episodes, size=int(HOLDOUT_FRACTION * n_episodes), replace=False)
    train_pool = np.setdiff1d(np.arange(n_episodes), holdout)

    embedding = nn.Embedding(N_SKILLS, LATENT_DIM).to(device)
    input_dim = dataset.stats.obs_dim + dataset.stats.n_actions + dataset.stats.n_agents
    if use_label:
        input_dim += LATENT_DIM
    decoder = SkillDecoder(
        input_dim,
        HIDDEN_DIM,
        dataset.stats.n_actions,
    ).to(device)
    optimizer = torch.optim.Adam(
        list(embedding.parameters()) + list(decoder.parameters()), lr=LEARNING_RATE
    )
    eval_rng = np.random.default_rng(SEED + 1)
    eval_indices = holdout[: EVAL_BATCHES * BATCH_SIZE]
    history = []
    for update in range(UPDATES):
        picks = rng.choice(train_pool, size=BATCH_SIZE, replace=False)
        source, target_actions, label, mask = build_windows(
            dataset, picks, labels, device, rng, add_agent_id
        )
        loss = reconstruction_loss(decoder, embedding, source, target_actions, label, mask, use_label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (update + 1) % EVAL_EVERY == 0 or update == 0:
            with torch.no_grad():
                values = []
                for start in range(0, len(eval_indices), BATCH_SIZE):
                    chunk = eval_indices[start : start + BATCH_SIZE]
                    if len(chunk) == 0:
                        continue
                    s, t, lb, m = build_windows(
                        dataset, chunk, labels, device, eval_rng, add_agent_id
                    )
                    values.append(
                        float(
                            reconstruction_loss(decoder, embedding, s, t, lb, m, use_label).item()
                        )
                    )
            history.append({"update": update + 1, "train": float(loss.item()), "holdout": float(np.mean(values))})
            if (update + 1) % 500 == 0 or update == 0:
                print(
                    f"[{name}] update={update + 1}/{UPDATES} train={loss.item():.4f} "
                    f"holdout={history[-1]['holdout']:.4f}",
                    flush=True,
                )
    tail = [row["holdout"] for row in history[-50:]]
    result = {
        "arm": name,
        "final_holdout": history[-1]["holdout"],
        "last50_holdout_mean": float(np.mean(tail)),
        "first_holdout": history[0]["holdout"],
        "history": history,
    }
    print(
        f"[{name}] held-out reconstruction: last50_mean={result['last50_holdout_mean']:.4f} "
        f"final={result['final_holdout']:.4f}",
        flush=True,
    )
    return result


def label_action_mi(dataset, labels, device) -> dict:
    """Mutual information between the label and the teammate actions.

    This isolates how much action information the partition itself carries,
    without the observation that the decoder also receives.
    """
    filled = dataset.filled[:, :-1, 0].detach().cpu() > 0.5
    actions = dataset.actions[:, :-1, :, 0].detach().cpu().long()
    n_agents = int(dataset.stats.n_agents)
    n_actions = int(dataset.stats.n_actions)
    labels_cpu = labels.detach().cpu()
    counts = torch.zeros(N_SKILLS, n_actions, dtype=torch.float64)
    for row in range(labels_cpu.shape[0]):
        valid = filled[row]
        if not bool(valid.any()):
            continue
        z = labels_cpu[row][:-1][valid]
        act = actions[row][valid]
        for agent in range(n_agents):
            others = torch.cat([act[:, :agent], act[:, agent + 1 :]], dim=1).reshape(-1)
            repeated = z.repeat_interleave(n_agents - 1)
            counts.index_put_(
                (repeated, others),
                torch.ones_like(repeated, dtype=torch.float64),
                accumulate=True,
            )
    total = counts.sum()
    conditional = counts / counts.sum(dim=1, keepdim=True).clamp(min=1)
    marginal = counts.sum(dim=0) / total
    log_conditional = float((counts * torch.log(conditional.clamp(min=1e-12))).sum() / total)
    log_marginal = float((counts * torch.log(marginal.clamp(min=1e-12)).unsqueeze(0)).sum() / total)
    return {
        "neg_log_lik_given_label": -log_conditional,
        "neg_log_lik_marginal": -log_marginal,
        "mutual_information_nats": log_conditional - log_marginal,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = load_dataset()
    add_agent_id = True
    results = []
    mutual_information = {}
    for name, path in (("A", ARM_A_SKILL_DATA), ("B", ARM_B_SKILL_DATA), ("C", ARM_C_SKILL_DATA)):
        payload = torch.load(ROOT / path, map_location="cpu", weights_only=False)
        labels = payload["episode_skills"].long().to(device)
        print(f"[{name}] labels {tuple(labels.shape)} from {path}", flush=True)
        mutual_information[name] = label_action_mi(dataset, labels, device)
        print(f"[{name}] label/teammate-action MI = {mutual_information[name]}", flush=True)
        results.append(run_arm(name, path, dataset, labels, add_agent_id, device))

    baseline = run_arm(
        "obs_only",
        ARM_A_SKILL_DATA,
        dataset,
        torch.load(ROOT / ARM_A_SKILL_DATA, map_location="cpu", weights_only=False)["episode_skills"].long().to(device),
        add_agent_id,
        device,
        use_label=False,
    )
    results.append(baseline)

    order = {row["arm"]: row["last50_holdout_mean"] for row in results}
    print("\n=== 3.3 operational check (held-out reconstruction loss, lower = more semantics) ===")
    for name in ("A", "B", "C", "obs_only"):
        print(f"arm {name}: {order[name]:.4f} (final {results[[r['arm'] for r in results].index(name)]['final_holdout']:.4f})")
    print(
        "expected ordering A < B < C: "
        f"{'holds' if order['A'] < order['B'] < order['C'] else 'does not hold'}"
    )
    print("\n=== label / teammate-action mutual information ===")
    for name in ("A", "B", "C"):
        entry = mutual_information[name]
        print(
            f"arm {name}: MI={entry['mutual_information_nats']:.4f} nats "
            f"(-log p(a|z)={entry['neg_log_lik_given_label']:.4f}, "
            f"-log p(a)={entry['neg_log_lik_marginal']:.4f})"
        )
    out_path = ROOT / "checkpoints" / "sage_partB_5m_vs_6m" / "semantics_check.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(
            {"arms": {row["arm"]: row for row in results}, "mutual_information": mutual_information},
            handle,
            indent=2,
        )
    print(f"[saved] {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
