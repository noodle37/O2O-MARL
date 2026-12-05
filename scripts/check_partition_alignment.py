#!/usr/bin/env python3
"""Group-level alignment between two partitions of the same transitions.

The KL protection groups the per-transition KL by skill label, so what the
grouping can express is the alignment between a partition's groups and the
action regimes. The teammate partition is the regime partition itself: its
labels are the held-out teammate action prediction labels, constant inside a
10 step window. For any other partition the script reports

  H(regime | label)     how much the regime is uncertain once the label is known
  H(regime)             the marginal entropy of the regime
  alignment             1 - H(regime | label) / H(regime)

alignment is 1 for the teammate partition, 0 for a partition whose groups mix
the regimes uniformly, and the window label consistency is the fraction of
transitions inside a 10 step window that share their label.

Usage:
    /home/jxy/miniconda3/envs/marlr/bin/python scripts/check_partition_alignment.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEAMMATE_SKILL_DATA = "checkpoints/sage_5m_vs_6m/seed1/sage_categorical_skill_data_seed1.pt"
CONTROL_SKILL_DATA = "checkpoints/sage_partition_obskmeans_5m_vs_6m/skill_data.pt"
SEGMENT_LENGTH = 10


def entropy(counts: np.ndarray) -> float:
    total = counts.sum()
    if total <= 0:
        return float("nan")
    p = counts / total
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def alignment(regime: np.ndarray, label: np.ndarray) -> dict:
    joint = np.zeros((16, 16), dtype=np.float64)
    np.add.at(joint, (regime, label), 1.0)
    marginal_regime = joint.sum(axis=1)
    conditional = joint / np.maximum(joint.sum(axis=1, keepdims=True), 1.0)
    h_regime = entropy(marginal_regime)
    h_regime_given_label = 0.0
    for z in range(16):
        mass = joint[:, z].sum()
        if mass <= 0:
            continue
        h_regime_given_label += (mass / joint.sum()) * entropy(joint[:, z])
    value = 1.0 - h_regime_given_label / h_regime if h_regime > 0 else float("nan")
    return {
        "h_regime_nats": h_regime,
        "h_regime_given_label_nats": float(h_regime_given_label),
        "alignment": float(value),
    }


def window_consistency(labels: np.ndarray, filled: np.ndarray) -> float:
    same = 0
    total = 0
    for episode in range(labels.shape[0]):
        index = np.nonzero(filled[episode])[0]
        for start in range(0, len(index), SEGMENT_LENGTH):
            window = index[start : start + SEGMENT_LENGTH]
            if len(window) < 2:
                continue
            values = labels[episode, window]
            counts = np.bincount(values, minlength=16)
            same += int(counts.max())
            total += len(window)
    return float(same / total) if total else float("nan")


def main() -> None:
    from training.factory import load_vault_dataset

    dataset = load_vault_dataset(
        {
            "task": {
                "source": "cfcql",
                "env": "smac_v1",
                "scenario": "5m_vs_6m",
                "dataset": "Medium",
            },
            "system": {"device": "cpu", "data_device": "cpu"},
        }
    )
    filled = (dataset.filled[:, :-1, 0].detach().cpu() > 0.5).numpy()
    teammate = torch.load(ROOT / TEAMMATE_SKILL_DATA, map_location="cpu", weights_only=False)
    control = torch.load(ROOT / CONTROL_SKILL_DATA, map_location="cpu", weights_only=False)

    regime = teammate["episode_skills"][:, :-1].long().numpy()
    label = control["episode_skills"][:, :-1].long().numpy()
    mask = filled
    result = {
        "teammate": {
            "alignment_vs_teammate": alignment(regime[mask], regime[mask]),
            "window_label_consistency": window_consistency(regime, filled),
        },
        "control": {
            "alignment_vs_teammate": alignment(regime[mask], label[mask]),
            "window_label_consistency": window_consistency(label, filled),
        },
    }
    for name, entry in result.items():
        print(
            f"{name}: alignment={entry['alignment_vs_teammate']['alignment']:.4f} "
            f"H(regime|label)={entry['alignment_vs_teammate']['h_regime_given_label_nats']:.4f} nats "
            f"H(regime)={entry['alignment_vs_teammate']['h_regime_nats']:.4f} nats "
            f"window_label_consistency={entry['window_label_consistency']:.4f}"
        )
    out_path = ROOT / "checkpoints" / "sage_partition_obskmeans_5m_vs_6m" / "partition_alignment.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(f"[saved] {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
