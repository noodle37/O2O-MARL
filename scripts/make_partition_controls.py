#!/usr/bin/env python3
"""Build the SAGE partition-semantics control arms.

Arm A (teammate):  existing labels from held-out teammate action prediction.
Arm B (obs k-means): local-observation k-means labels, k=16, no action
                      information in the features, so no collaboration
                      semantics.
Arm C (permuted):   arm A labels permuted inside the set of valid
                      transitions, so the marginal distribution is bit-for-bit
                      identical to arm A and only the membership changes.

Arms B and C reuse arm A's episode_resp and execution_embeddings unchanged,
and keep the last label column (episode_skills[:, 70]) untouched, so
episode_skills is the only channel through which the partition can influence
training.

The script also prints the pre-registered marginal-distribution table
(plan section 3.2) and writes it next to the artifacts.

Usage:
    /home/jxy/miniconda3/envs/marlr/bin/python scripts/make_partition_controls.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARM_A_SKILL_DATA = "checkpoints/sage_5m_vs_6m/seed1/sage_categorical_skill_data_seed1.pt"
ARM_B_SKILL_DATA = "checkpoints/sage_partB_5m_vs_6m/skill_data.pt"
ARM_C_SKILL_DATA = "checkpoints/sage_partC_5m_vs_6m/skill_data.pt"

N_SKILLS = 16
PERM_SEED = 20261205
KMEANS_SEED = 20261205
T_MAX = 3_000_000
BATCH_SIZE = 128
N_BATCHES = 279
OFFLINE_START = 0.5
OFFLINE_END = 0.1
EARLY_FRACTION = 0.2

DATASET_CFG = {
    "task": {
        "source": "cfcql",
        "env": "smac_v1",
        "scenario": "5m_vs_6m",
        "dataset": "Medium",
    },
    "system": {"device": "cpu", "data_device": "cpu"},
}


def load_dataset():
    from training.factory import load_vault_dataset

    return load_vault_dataset(DATASET_CFG)


def load_arm_a() -> dict:
    payload = torch.load(ROOT / ARM_A_SKILL_DATA, map_location="cpu", weights_only=False)
    return payload


def valid_mask(dataset) -> torch.Tensor:
    """(n_episodes, max_seq - 1) bool: the transitions every consumer uses."""
    return dataset.filled[:, :-1, 0].detach().cpu() > 0.5


def build_arm_c(src: dict, valid: torch.Tensor) -> dict:
    """Global label permutation restricted to the valid transitions."""
    skills = src["episode_skills"].clone().long()
    block = skills[:, :-1].clone()
    flat = block[valid]
    generator = torch.Generator().manual_seed(PERM_SEED)
    permutation = torch.randperm(flat.numel(), generator=generator)
    block[valid] = flat[permutation]
    skills[:, :-1] = block
    out = dict(src)
    out["episode_skills"] = skills
    return out


def build_arm_b(src: dict, dataset, valid: torch.Tensor) -> dict:
    """k-means over the joint local observations of one timestep."""
    from sklearn.cluster import KMeans

    n_episodes, max_seq = src["episode_skills"].shape
    obs = dataset.obs.detach().cpu()
    feat = obs[:, :-1].reshape(n_episodes, max_seq - 1, -1)
    features = feat[valid].numpy().astype(np.float64)
    mu = features.mean(axis=0)
    sd = features.std(axis=0) + 1e-8
    features = (features - mu) / sd
    print(f"[armB] features shape={features.shape} dim={features.shape[1]}", flush=True)
    model = KMeans(
        n_clusters=N_SKILLS,
        init="k-means++",
        n_init=10,
        random_state=KMEANS_SEED,
    )
    labels = model.fit_predict(features)
    print(f"[armB] k-means inertia={model.inertia_:.6g}", flush=True)

    skills = src["episode_skills"].clone().long()
    block = skills[:, :-1].clone()
    block[valid] = torch.from_numpy(labels).long()
    skills[:, :-1] = block
    out = dict(src)
    out["episode_skills"] = skills
    return out


def offline_fraction(t_env: int) -> float:
    horizon = max(float(T_MAX) * EARLY_FRACTION, 1.0)
    fraction = min(max(float(t_env) / horizon, 0.0), 1.0)
    return OFFLINE_START + (OFFLINE_END - OFFLINE_START) * fraction


def marginal(skills: torch.Tensor, valid: torch.Tensor) -> dict:
    counts = torch.bincount(skills[:, :-1][valid].long(), minlength=N_SKILLS).double()
    p = counts / counts.sum()
    return {
        "counts": counts.tolist(),
        "p": p.tolist(),
        "effective_skills": float(1.0 / (p ** 2).sum()),
        "p_max": float(p.max()),
        "p_min": float(p.min()),
    }


def marginal_all_entries(skills: torch.Tensor) -> dict:
    counts = torch.bincount(skills.long().reshape(-1), minlength=N_SKILLS).double()
    p = counts / counts.sum()
    return {
        "effective_skills": float(1.0 / (p ** 2).sum()),
        "p_max": float(p.max()),
        "p_min": float(p.min()),
    }


def marginal_pooled_batches(
    skills: torch.Tensor, filled: torch.Tensor, n_episodes: int, seed: int = PERM_SEED
) -> dict:
    """Replay-mass marginal, pooled over batches drawn the way the online run draws them."""
    rng = np.random.default_rng(seed)
    labels = skills[:, :-1].long()
    totals = torch.zeros(N_SKILLS, dtype=torch.float64)
    for index in range(N_BATCHES):
        t_env = int(index * T_MAX / max(N_BATCHES - 1, 1))
        offline_bs = int(round(BATCH_SIZE * offline_fraction(t_env)))
        offline_bs = min(max(offline_bs, 0), BATCH_SIZE - 1)
        if offline_bs == 0:
            continue
        picks = rng.integers(0, n_episodes, size=offline_bs)
        mask = filled[picks][:, :-1, 0] > 0.5
        selected = labels[picks][mask]
        totals += torch.bincount(selected, minlength=N_SKILLS).double()
    p = totals / totals.sum()
    return {
        "effective_skills": float(1.0 / (p ** 2).sum()),
        "p_max": float(p.max()),
        "p_min": float(p.min()),
        "n_batches": N_BATCHES,
    }


def per_batch_effective_mean(
    skills: torch.Tensor,
    filled: torch.Tensor,
    n_episodes: int,
    seed: int = PERM_SEED,
) -> dict:
    """Mean over batches of the per-batch effective skill count 1 / sum_z p_z^2.

    This mirrors the quantity the online run reports through
    sage/replay_mass_z*: one batch of offline transitions, normalised per
    batch, then the effective count averaged over batches.
    """
    rng = np.random.default_rng(seed)
    labels = skills[:, :-1].long()
    values = []
    for index in range(N_BATCHES):
        t_env = int(index * T_MAX / max(N_BATCHES - 1, 1))
        offline_bs = int(round(BATCH_SIZE * offline_fraction(t_env)))
        offline_bs = min(max(offline_bs, 0), BATCH_SIZE - 1)
        if offline_bs == 0:
            continue
        picks = rng.integers(0, n_episodes, size=offline_bs)
        mask = filled[picks][:, :-1, 0] > 0.5
        selected = labels[picks][mask]
        if selected.numel() == 0:
            continue
        counts = torch.bincount(selected, minlength=N_SKILLS).double()
        p = counts / counts.sum()
        values.append(float(1.0 / (p ** 2).sum()))
    array = np.asarray(values, dtype=np.float64)
    return {
        "effective_skills": float(array.mean()),
        "effective_skills_median": float(np.median(array)),
        "n_batches": int(array.size),
    }


def main() -> None:
    dataset = load_dataset()
    valid = valid_mask(dataset)
    filled = dataset.filled.detach().cpu()
    n_episodes = int(dataset.n_episodes)
    print(f"[data] episodes={n_episodes} valid_transitions={int(valid.sum())}", flush=True)

    arm_a = load_arm_a()
    arm_b = build_arm_b(arm_a, dataset, valid)
    arm_c = build_arm_c(arm_a, valid)

    for name, payload in (("B", arm_b), ("C", arm_c)):
        path = ROOT / f"checkpoints/sage_part{name}_5m_vs_6m" / "skill_data.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)
        print(f"[arm{name}] saved {path.relative_to(ROOT)}", flush=True)

    print("\n=== 3.1 shapes and fields ===", flush=True)
    reference = {
        key: (tuple(value.shape), str(value.dtype))
        for key, value in arm_a.items()
        if isinstance(value, torch.Tensor)
    }
    for name, payload in (("A", arm_a), ("B", arm_b), ("C", arm_c)):
        fields = {
            key: (tuple(value.shape), str(value.dtype))
            for key, value in payload.items()
            if isinstance(value, torch.Tensor)
        }
        same = fields == reference
        skills = payload["episode_skills"]
        in_range = bool(((skills >= 0) & (skills < N_SKILLS)).all())
        print(
            f"arm {name}: fields_match_A={same} version={payload.get('version')!r} "
            f"in_range_0_15={in_range}",
            flush=True,
        )
        if not same:
            print(f"   A={reference}\n   {name}={fields}", flush=True)

    counts_a = torch.bincount(arm_a["episode_skills"][:, :-1][valid].long(), minlength=N_SKILLS)
    counts_c = torch.bincount(arm_c["episode_skills"][:, :-1][valid].long(), minlength=N_SKILLS)
    print(
        f"arm C per-skill valid counts identical to A: {bool(torch.equal(counts_a, counts_c))}",
        flush=True,
    )
    print(
        "arm C last column unchanged: "
        f"{bool(torch.equal(arm_a['episode_skills'][:, -1], arm_c['episode_skills'][:, -1]))}",
        flush=True,
    )
    print(
        "arm B last column unchanged: "
        f"{bool(torch.equal(arm_a['episode_skills'][:, -1], arm_b['episode_skills'][:, -1]))}",
        flush=True,
    )
    print(
        "arm B episode_resp identical to A: "
        f"{bool(torch.equal(arm_a['episode_resp'], arm_b['episode_resp']))}",
        flush=True,
    )
    print(
        "arm B execution_embeddings identical to A: "
        f"{bool(torch.equal(arm_a['execution_embeddings'], arm_b['execution_embeddings']))}",
        flush=True,
    )
    print(
        "arm C episode_resp identical to A: "
        f"{bool(torch.equal(arm_a['episode_resp'], arm_c['episode_resp']))}",
        flush=True,
    )
    print(
        "arm C execution_embeddings identical to A: "
        f"{bool(torch.equal(arm_a['execution_embeddings'], arm_c['execution_embeddings']))}",
        flush=True,
    )

    print("\n=== 3.2 marginal distributions ===", flush=True)
    summary = {}
    for name, payload in (("A", arm_a), ("B", arm_b), ("C", arm_c)):
        skills = payload["episode_skills"]
        entry = {
            "valid": marginal(skills, valid),
            "all_entries": marginal_all_entries(skills),
            "pooled_batches": marginal_pooled_batches(skills, filled, n_episodes),
            "per_batch": per_batch_effective_mean(skills, filled, n_episodes),
        }
        summary[name] = entry
        v = entry["valid"]
        a = entry["all_entries"]
        b = entry["pooled_batches"]
        print(
            f"arm {name}: valid  eff={v['effective_skills']:.3f} "
            f"p_max={v['p_max']:.4f} p_min={v['p_min']:.6f}",
            flush=True,
        )
        print(
            f"        all   eff={a['effective_skills']:.3f} "
            f"p_max={a['p_max']:.4f} p_min={a['p_min']:.6f}",
            flush=True,
        )
        print(
            f"        batch eff={b['effective_skills']:.3f} "
            f"p_max={b['p_max']:.4f} p_min={b['p_min']:.6f} ({b['n_batches']} batches)",
            flush=True,
        )
        pb = entry["per_batch"]
        print(
            f"        per-batch eff(mean)={pb['effective_skills']:.3f} "
            f"median={pb['effective_skills_median']:.3f} ({pb['n_batches']} batches)",
            flush=True,
        )

    # The plan anchors the band on two reference numbers for arm A: 9.43 (mean
    # per-batch effective count over 279 logged batches) and 8.62 (effective count
    # over all 355000 entries, padding included). Both estimators are therefore
    # evaluated, and the band has to hold for arm A and arm B on each of them.
    def eff(name, key):
        return summary[name][key]["effective_skills"]

    def pmin(name, key):
        return summary[name][key]["p_min"]

    eff_a_all, eff_b_all = eff("A", "all_entries"), eff("B", "all_entries")
    eff_a_batch, eff_b_batch = eff("A", "per_batch"), eff("B", "per_batch")
    ratio_all = (pmin("B", "all_entries") / pmin("A", "all_entries")) if pmin("A", "all_entries") > 0 else float("inf")
    ratio_batch = (pmin("B", "valid") / pmin("A", "valid")) if pmin("A", "valid") > 0 else float("inf")
    same_c = (
        summary["C"]["valid"]["counts"] == summary["A"]["valid"]["counts"]
        and summary["C"]["all_entries"]["effective_skills"]
        == summary["A"]["all_entries"]["effective_skills"]
        and summary["C"]["valid"]["effective_skills"]
        == summary["A"]["valid"]["effective_skills"]
    )
    checks = {
        "A_effective_all_entries_in_[7.0,11.0]": bool(7.0 <= eff_a_all <= 11.0),
        "B_effective_all_entries_in_[7.0,11.0]": bool(7.0 <= eff_b_all <= 11.0),
        "A_effective_per_batch_in_[7.0,11.0]": bool(7.0 <= eff_a_batch <= 11.0),
        "B_effective_per_batch_in_[7.0,11.0]": bool(7.0 <= eff_b_batch <= 11.0),
        "B_pmin_ratio_all_entries_in_[0.1,10.0]": bool(0.1 <= ratio_all <= 10.0),
        "B_pmin_ratio_valid_in_[0.1,10.0]": bool(0.1 <= ratio_batch <= 10.0),
        "C_identical_to_A": bool(same_c),
    }
    print("\n=== 3.2 pass conditions ===", flush=True)
    for key, value in checks.items():
        print(f"{key}: {value}", flush=True)
    print(
        f"B effective: all_entries={eff_b_all:.4f} per_batch={eff_b_batch:.4f} "
        f"valid={eff('B', 'valid'):.4f}",
        flush=True,
    )
    print(f"A effective: all_entries={eff_a_all:.4f} per_batch={eff_a_batch:.4f}", flush=True)
    print(f"B p_min ratio: all_entries={ratio_all:.4f} valid={ratio_batch:.4f}", flush=True)

    out_path = ROOT / "checkpoints" / "sage_partB_5m_vs_6m" / "partition_controls.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump({"summary": summary, "checks": checks}, handle, indent=2)
    print(f"[saved] {out_path.relative_to(ROOT)}", flush=True)

    if not all(checks.values()):
        raise SystemExit("Pre-check 3.2 failed; do not start the online runs.")


if __name__ == "__main__":
    main()
