#!/usr/bin/env python3
"""Build the SAGE partition-semantics control condition.

Conditions
----------
teammate : the existing SAGE partition. Its labels come from the discovery
    stage, which was trained to predict held-out teammate actions.
obskmeans : k-means (k=16) over the joint local observations of one timestep
    (all agents concatenated, 275 dims). The features contain no action
    information. A noise level can be applied to the z-scored features before
    clustering, which degrades how faithfully the 16 groups follow the
    observation configurations while keeping the partition derived from the
    observations and free of action information.

Both conditions keep the same episode_resp and execution_embeddings and the
same last label column, so episode_skills is the only channel through which
the partition can influence training.

The script prints the marginal-distribution table for both conditions and
writes it next to the artifacts.

Usage:
    /home/jxy/miniconda3/envs/marlr/bin/python scripts/make_partition_controls.py --calibrate
    /home/jxy/miniconda3/envs/marlr/bin/python scripts/make_partition_controls.py --noise-sigma 1.5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEAMMATE_SKILL_DATA = "checkpoints/sage_5m_vs_6m/seed1/sage_categorical_skill_data_seed1.pt"
CONDITIONS = {
    "teammate": "checkpoints/sage_partition_teammate_5m_vs_6m/skill_data.pt",
    "obskmeans": "checkpoints/sage_partition_obskmeans_5m_vs_6m/skill_data.pt",
}

N_SKILLS = 16
KMEANS_SEED = 20261205
T_MAX = 3_000_000
BATCH_SIZE = 128
N_BATCHES = 279
OFFLINE_START = 0.5
OFFLINE_END = 0.1
EARLY_FRACTION = 0.2

# Noise ladder for the observation control. The selection rule is fixed before
# the sweep is run: take the smallest sigma whose label/teammate-action mutual
# information falls at or below TARGET_MI_NATS, i.e. clearly below the
# teammate partition, while the marginal-distribution checks still hold.
SIGMA_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
TARGET_MI_NATS = 0.25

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


def load_teammate() -> dict:
    return torch.load(ROOT / TEAMMATE_SKILL_DATA, map_location="cpu", weights_only=False)


def valid_mask(dataset) -> torch.Tensor:
    """(n_episodes, max_seq - 1) bool: the transitions every consumer uses."""
    return dataset.filled[:, :-1, 0].detach().cpu() > 0.5


def _scramble_features(
    features: np.ndarray, dataset, valid: torch.Tensor, within_episode: bool
) -> np.ndarray:
    """Break the link between a transition and its own observation.

    Each valid transition receives the observation of a different transition,
    so the groups the clustering produces describe a configuration that does
    not belong to the transition they are attached to. The feature values are
    still real local observations, only their alignment with the transition is
    destroyed. With within_episode the source transition comes from the same
    episode, so the episode keeps its own units and their states.
    """
    rng = np.random.default_rng(KMEANS_SEED)
    if not within_episode:
        return features[rng.permutation(len(features))]
    filled = dataset.filled[:, :-1, 0].detach().cpu() > 0.5
    source = np.empty(len(features), dtype=np.int64)
    cursor = 0
    for episode in range(int(dataset.n_episodes)):
        index = torch.nonzero(filled[episode], as_tuple=False).reshape(-1).numpy()
        if len(index) == 0:
            continue
        if len(index) == 1:
            shifted = index
        else:
            shift = int(rng.integers(1, len(index)))
            shifted = np.roll(index, shift)
        source[cursor : cursor + len(index)] = shifted
        cursor += len(index)
    return features[source]


def observation_features(
    dataset, valid: torch.Tensor, feature_mode: str = "joint"
) -> np.ndarray:
    """Z-scored local observations of one timestep.

    joint             : all agents concatenated (n_agents * obs_dim).
    scramble_episode  : the joint features, each transition carrying the
                        observation of another transition of the same episode.
    scramble_global   : the joint features, each transition carrying the
                        observation of a random transition.
    agent_perm        : the joint features with the agent order reshuffled
                        independently for every transition.
    single_agent      : the observation of agent 0 only.
    """
    n_episodes, max_seq = dataset.obs.shape[0], dataset.obs.shape[1]
    n_agents = int(dataset.stats.n_agents)
    obs_dim = int(dataset.stats.obs_dim)
    obs = dataset.obs.detach().cpu()
    feat = obs[:, :-1].reshape(n_episodes, max_seq - 1, -1)
    features = feat[valid].numpy().astype(np.float64)
    features = features.reshape(len(features), n_agents, obs_dim)
    if feature_mode in ("scramble_episode", "scramble_global"):
        features = _scramble_features(
            features, dataset, valid, within_episode=(feature_mode == "scramble_episode")
        )
        features = features.reshape(len(features), n_agents * obs_dim)
    elif feature_mode == "joint":
        features = features.reshape(len(features), n_agents * obs_dim)
    elif feature_mode == "agent_perm":
        rng = np.random.default_rng(KMEANS_SEED)
        keys = rng.random((len(features), n_agents))
        order = np.argsort(keys, axis=1)
        features = np.take_along_axis(features, order[:, :, None], axis=1)
        features = features.reshape(len(features), n_agents * obs_dim)
    elif feature_mode == "single_agent":
        features = features[:, 0, :].reshape(len(features), obs_dim)
    else:
        raise ValueError(f"Unknown feature_mode: {feature_mode}")
    mu = features.mean(axis=0)
    sd = features.std(axis=0) + 1e-8
    return (features - mu) / sd


def build_obs_kmeans(
    src: dict,
    dataset,
    valid: torch.Tensor,
    noise_sigma: float = 0.0,
    feature_mode: str = "joint",
) -> dict:
    """k-means over the local observations of one timestep."""
    from sklearn.cluster import KMeans

    features = observation_features(dataset, valid, feature_mode)
    if noise_sigma > 0.0:
        rng = np.random.default_rng(KMEANS_SEED)
        features = features + rng.normal(0.0, noise_sigma, size=features.shape)
    print(
        f"[obskmeans] features shape={features.shape} dim={features.shape[1]} "
        f"noise_sigma={noise_sigma} feature_mode={feature_mode}",
        flush=True,
    )
    model = KMeans(
        n_clusters=N_SKILLS,
        init="k-means++",
        n_init=10,
        random_state=KMEANS_SEED,
    )
    labels = model.fit_predict(features)
    print(f"[obskmeans] k-means inertia={model.inertia_:.6g}", flush=True)

    skills = src["episode_skills"].clone().long()
    block = skills[:, :-1].clone()
    block[valid] = torch.from_numpy(labels).long()
    skills[:, :-1] = block
    out = dict(src)
    out["episode_skills"] = skills
    return out


def label_action_mi(dataset, labels: torch.Tensor) -> dict:
    """Mutual information between the label and the teammate actions.

    The label alone has to carry the information; the observation that a
    decoder also receives is deliberately left out.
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
    log_marginal = float(
        (counts * torch.log(marginal.clamp(min=1e-12)).unsqueeze(0)).sum() / total
    )
    return {
        "neg_log_lik_given_label": -log_conditional,
        "neg_log_lik_marginal": -log_marginal,
        "mutual_information_nats": log_conditional - log_marginal,
    }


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
    skills: torch.Tensor, filled: torch.Tensor, n_episodes: int, seed: int = KMEANS_SEED
) -> dict:
    """Replay-mass marginal, pooled over batches drawn the way the run draws them."""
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
    seed: int = KMEANS_SEED,
) -> dict:
    """Mean over batches of the per-batch effective skill count 1 / sum_z p_z^2."""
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


def condition_stats(dataset, valid, filled, n_episodes, payload) -> dict:
    skills = payload["episode_skills"]
    return {
        "valid": marginal(skills, valid),
        "all_entries": marginal_all_entries(skills),
        "pooled_batches": marginal_pooled_batches(skills, filled, n_episodes),
        "per_batch": per_batch_effective_mean(skills, filled, n_episodes),
        "mutual_information": label_action_mi(dataset, skills),
    }


def print_stats(name: str, entry: dict) -> None:
    v = entry["valid"]
    a = entry["all_entries"]
    b = entry["pooled_batches"]
    pb = entry["per_batch"]
    mi = entry["mutual_information"]
    print(
        f"{name}: valid  eff={v['effective_skills']:.3f} "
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
    print(
        f"        per-batch eff(mean)={pb['effective_skills']:.3f} "
        f"median={pb['effective_skills_median']:.3f} ({pb['n_batches']} batches)",
        flush=True,
    )
    print(
        f"        MI(label; teammate action) = {mi['mutual_information_nats']:.4f} nats "
        f"(-log p(a|z)={mi['neg_log_lik_given_label']:.4f}, "
        f"-log p(a)={mi['neg_log_lik_marginal']:.4f})",
        flush=True,
    )


def calibrate(dataset, valid, filled, n_episodes, teammate) -> dict:
    """Sweep the noise level and pick one with the fixed selection rule."""
    rows = []
    for sigma in SIGMA_GRID:
        payload = build_obs_kmeans(teammate, dataset, valid, noise_sigma=sigma)
        entry = condition_stats(dataset, valid, filled, n_episodes, payload)
        rows.append({"noise_sigma": sigma, **entry})
        print(
            f"sigma={sigma:.2f} MI={entry['mutual_information']['mutual_information_nats']:.4f} "
            f"eff_all={entry['all_entries']['effective_skills']:.3f} "
            f"p_max={entry['all_entries']['p_max']:.4f} "
            f"p_min={entry['all_entries']['p_min']:.6f}",
            flush=True,
        )
    teammate_mi = label_action_mi(dataset, teammate["episode_skills"])["mutual_information_nats"]
    eligible = [
        row
        for row in rows
        if row["mutual_information"]["mutual_information_nats"] <= TARGET_MI_NATS
    ]
    chosen = min(eligible, key=lambda row: row["noise_sigma"])["noise_sigma"] if eligible else None
    print(f"\nteammate MI = {teammate_mi:.4f} nats", flush=True)
    print(f"target MI <= {TARGET_MI_NATS} nats; selected noise_sigma = {chosen}", flush=True)
    return {
        "teammate_mutual_information_nats": teammate_mi,
        "target_mi_nats": TARGET_MI_NATS,
        "sigma_grid": list(SIGMA_GRID),
        "rows": rows,
        "selected_sigma": chosen,
    }


def marginal_checks(teammate_entry: dict, control_entry: dict) -> dict:
    """Marginal-distribution comparability between the two conditions."""

    def eff(entry, key):
        return entry[key]["effective_skills"]

    def pmin(entry, key):
        return entry[key]["p_min"]

    ratio_all = (
        pmin(control_entry, "all_entries") / pmin(teammate_entry, "all_entries")
        if pmin(teammate_entry, "all_entries") > 0
        else float("inf")
    )
    ratio_valid = (
        pmin(control_entry, "valid") / pmin(teammate_entry, "valid")
        if pmin(teammate_entry, "valid") > 0
        else float("inf")
    )
    return {
        "teammate_effective_all_entries_in_[7.0,11.0]": bool(
            7.0 <= eff(teammate_entry, "all_entries") <= 11.0
        ),
        "control_effective_all_entries_in_[7.0,11.0]": bool(
            7.0 <= eff(control_entry, "all_entries") <= 11.0
        ),
        "teammate_effective_per_batch_in_[7.0,11.0]": bool(
            7.0 <= eff(teammate_entry, "per_batch") <= 11.0
        ),
        "control_effective_per_batch_in_[7.0,11.0]": bool(
            7.0 <= eff(control_entry, "per_batch") <= 11.0
        ),
        "control_pmin_ratio_all_entries_in_[0.1,10.0]": bool(0.1 <= ratio_all <= 10.0),
        "control_pmin_ratio_valid_in_[0.1,10.0]": bool(0.1 <= ratio_valid <= 10.0),
    }


def evaluate_candidates(dataset, valid, filled, n_episodes, teammate) -> dict:
    """Compare the observation feature modes and apply the selection rule.

    The rule is fixed before the evaluation: a candidate is eligible when its
    label/teammate-action mutual information is at or below TARGET_MI_NATS,
    i.e. clearly below the teammate partition, and its marginal distribution
    still passes the comparability checks. Among the eligible candidates the
    one with the highest mutual information is taken, so the control is
    degraded as little as the target allows.
    """
    teammate_entry = condition_stats(dataset, valid, filled, n_episodes, teammate)
    rows = []
    for mode in ("joint", "scramble_episode", "scramble_global", "agent_perm", "single_agent"):
        payload = build_obs_kmeans(teammate, dataset, valid, feature_mode=mode)
        entry = condition_stats(dataset, valid, filled, n_episodes, payload)
        checks = marginal_checks(teammate_entry, entry)
        mi = entry["mutual_information"]["mutual_information_nats"]
        rows.append({"feature_mode": mode, "mutual_information_nats": mi, "checks": checks, **entry})
        print(
            f"mode={mode:14s} MI={mi:.4f} eff_all={entry['all_entries']['effective_skills']:.3f} "
            f"p_max={entry['all_entries']['p_max']:.4f} p_min={entry['all_entries']['p_min']:.6f} "
            f"checks_pass={all(v for v in checks.values() if isinstance(v, bool))}",
            flush=True,
        )
    teammate_mi = teammate_entry["mutual_information"]["mutual_information_nats"]
    eligible = [
        row
        for row in rows
        if row["mutual_information_nats"] <= TARGET_MI_NATS
        and all(v for v in row["checks"].values() if isinstance(v, bool))
    ]
    selected = (
        max(eligible, key=lambda row: row["mutual_information_nats"])["feature_mode"]
        if eligible
        else None
    )
    print(f"\nteammate MI = {teammate_mi:.4f} nats", flush=True)
    print(f"target MI <= {TARGET_MI_NATS} nats; selected feature_mode = {selected}", flush=True)
    return {
        "teammate_mutual_information_nats": teammate_mi,
        "target_mi_nats": TARGET_MI_NATS,
        "rows": rows,
        "selected_feature_mode": selected,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--candidates", action="store_true")
    parser.add_argument("--noise-sigma", type=float, default=None)
    parser.add_argument("--feature-mode", default="joint")
    parser.add_argument(
        "--allow-marginal-exception",
        action="store_true",
        help="report the marginal-distribution checks without aborting the run",
    )
    args = parser.parse_args()

    dataset = load_dataset()
    valid = valid_mask(dataset)
    filled = dataset.filled.detach().cpu()
    n_episodes = int(dataset.n_episodes)
    print(f"[data] episodes={n_episodes} valid_transitions={int(valid.sum())}", flush=True)
    teammate = load_teammate()

    if args.candidates:
        report = evaluate_candidates(dataset, valid, filled, n_episodes, teammate)
        out_path = ROOT / "checkpoints" / "sage_partition_obskmeans_5m_vs_6m" / "feature_mode_candidates.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, default=float)
        print(f"[saved] {out_path.relative_to(ROOT)}", flush=True)
        return

    if args.calibrate:
        report = calibrate(dataset, valid, filled, n_episodes, teammate)
        out_path = ROOT / "checkpoints" / "sage_partition_obskmeans_5m_vs_6m" / "noise_calibration.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, default=float)
        print(f"[saved] {out_path.relative_to(ROOT)}", flush=True)
        return

    sigma = 0.0 if args.noise_sigma is None else float(args.noise_sigma)
    obskmeans = build_obs_kmeans(
        teammate, dataset, valid, noise_sigma=sigma, feature_mode=args.feature_mode
    )
    path = ROOT / CONDITIONS["obskmeans"]
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obskmeans, path)
    print(f"[obskmeans] saved {path.relative_to(ROOT)}", flush=True)

    print("\n=== shapes and fields ===", flush=True)
    reference = {
        key: (tuple(value.shape), str(value.dtype))
        for key, value in teammate.items()
        if isinstance(value, torch.Tensor)
    }
    for name, payload in (("teammate", teammate), ("obskmeans", obskmeans)):
        fields = {
            key: (tuple(value.shape), str(value.dtype))
            for key, value in payload.items()
            if isinstance(value, torch.Tensor)
        }
        skills = payload["episode_skills"]
        in_range = bool(((skills >= 0) & (skills < N_SKILLS)).all())
        print(
            f"{name}: fields_match_teammate={fields == reference} "
            f"version={payload.get('version')!r} in_range_0_15={in_range}",
            flush=True,
        )

    print(
        "obskmeans last column unchanged: "
        f"{bool(torch.equal(teammate['episode_skills'][:, -1], obskmeans['episode_skills'][:, -1]))}",
        flush=True,
    )
    print(
        "obskmeans episode_resp identical to teammate: "
        f"{bool(torch.equal(teammate['episode_resp'], obskmeans['episode_resp']))}",
        flush=True,
    )
    print(
        "obskmeans execution_embeddings identical to teammate: "
        f"{bool(torch.equal(teammate['execution_embeddings'], obskmeans['execution_embeddings']))}",
        flush=True,
    )

    print("\n=== marginal distributions ===", flush=True)
    summary = {
        "teammate": condition_stats(dataset, valid, filled, n_episodes, teammate),
        "obskmeans": condition_stats(dataset, valid, filled, n_episodes, obskmeans),
    }
    for name, entry in summary.items():
        print_stats(name, entry)

    def eff(name, key):
        return summary[name][key]["effective_skills"]

    def pmin(name, key):
        return summary[name][key]["p_min"]

    ratio_all = (
        pmin("obskmeans", "all_entries") / pmin("teammate", "all_entries")
        if pmin("teammate", "all_entries") > 0
        else float("inf")
    )
    ratio_valid = (
        pmin("obskmeans", "valid") / pmin("teammate", "valid")
        if pmin("teammate", "valid") > 0
        else float("inf")
    )
    checks = {
        "teammate_effective_all_entries_in_[7.0,11.0]": bool(
            7.0 <= eff("teammate", "all_entries") <= 11.0
        ),
        "obskmeans_effective_all_entries_in_[7.0,11.0]": bool(
            7.0 <= eff("obskmeans", "all_entries") <= 11.0
        ),
        "teammate_effective_per_batch_in_[7.0,11.0]": bool(
            7.0 <= eff("teammate", "per_batch") <= 11.0
        ),
        "obskmeans_effective_per_batch_in_[7.0,11.0]": bool(
            7.0 <= eff("obskmeans", "per_batch") <= 11.0
        ),
        "obskmeans_pmin_ratio_all_entries_in_[0.1,10.0]": bool(0.1 <= ratio_all <= 10.0),
        "obskmeans_pmin_ratio_valid_in_[0.1,10.0]": bool(0.1 <= ratio_valid <= 10.0),
    }
    print("\n=== pass conditions ===", flush=True)
    for key, value in checks.items():
        print(f"{key}: {value}", flush=True)
    print(
        f"obskmeans effective: all_entries={eff('obskmeans', 'all_entries'):.4f} "
        f"per_batch={eff('obskmeans', 'per_batch'):.4f} "
        f"valid={eff('obskmeans', 'valid'):.4f}",
        flush=True,
    )
    print(
        f"obskmeans p_min ratio: all_entries={ratio_all:.4f} valid={ratio_valid:.4f}",
        flush=True,
    )

    out_path = ROOT / "checkpoints" / "sage_partition_obskmeans_5m_vs_6m" / "partition_controls.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "noise_sigma": sigma,
                "feature_mode": args.feature_mode,
                "summary": summary,
                "checks": checks,
            },
            handle,
            indent=2,
            default=float,
        )
    print(f"[saved] {out_path.relative_to(ROOT)}", flush=True)

    failed = [key for key, value in checks.items() if not value]
    if failed:
        message = "marginal-distribution checks failed: " + ", ".join(failed)
        if args.allow_marginal_exception:
            print(f"[warning] {message}", flush=True)
        else:
            raise SystemExit(message + "; do not start the online runs.")


if __name__ == "__main__":
    main()
