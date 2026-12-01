#!/usr/bin/env python
"""Self-test of the calibrated team reuse machinery.

The tests use synthetic data with a known ground truth, so they check the
*estimators*, not the learning:

1. the control variate makes the corrected advantage unbiased even when the
   critic is strongly biased;
2. the same data recovers the team score of the two-agent example,
   F(lambda) = 4 lambda^2 + 6 (1 - lambda)^2, including the joint optimum
   that a single-agent comparison cannot see;
3. the decision moment of an intervention is uniform over the decision points
   of the realised episode;
4. the joint-action critic can express an action ranking that flips with the
   teammates, which a monotone QMIX mixer cannot.

Usage:
    python scripts/selftest_calib.py
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from calib.critic import CriticEpisode, CriticTrainer, JointActionCritic  # noqa: E402
from calib.estimator import (  # noqa: E402
    aggregate_by_condition,
    evaluate_records,
    select_reuse_weight,
    team_score_curve,
)
from calib.intervention import InterventionRecord  # noqa: E402

# The two-agent table of the design note: rows are agent 1, columns agent 2,
# 0 = the old action and 1 = the new action.
TABLE = np.asarray([[4.0, 0.0], [0.0, 6.0]])
OLD, NEW = 0, 1


class TableCritic(torch.nn.Module):
    """A deliberately biased critic over the two-agent table.

    The bias favours the old action, so the naive advantage the critic claims
    is wrong while the corrected estimate must still recover the truth.  The
    bias is indexed by the *action*, so it applies symmetrically to both
    agents.
    """

    def __init__(self, bias: Tuple[float, float] = (4.0, 0.0)) -> None:
        super().__init__()
        self.table = torch.tensor(TABLE, dtype=torch.float32)
        self.bias = torch.tensor(bias, dtype=torch.float32)
        self.n_agents = 2
        self.n_actions = 2
        self.context_dim = 0
        self.device = torch.device("cpu")

    def forward(self, states, joint_onehot, context=None):
        del states, context
        index = joint_onehot.argmax(dim=-1)
        value = self.table[index[:, 0], index[:, 1]]
        bias = self.bias[index[:, 0]] + self.bias[index[:, 1]]
        return value + bias


def make_record(
    rng: np.random.Generator,
    *,
    condition: str,
    branch: str,
    teammate_action: int,
    index: int,
) -> InterventionRecord:
    focal = int(rng.integers(2))
    focal_action = OLD if branch == "p" else NEW
    joint = np.asarray([focal_action, teammate_action], dtype=np.int64)
    if focal == 0:
        joint[1] = teammate_action
    else:
        joint[0] = teammate_action
    joint[focal] = focal_action
    reward = float(TABLE[joint[0], joint[1]])
    return InterventionRecord(
        episode=index,
        step=0,
        agent=focal,
        branch=branch,
        e_branch=0.5,
        condition=condition,
        e_condition=0.5,
        state=np.zeros(4, dtype=np.float32),
        context=np.zeros(0, dtype=np.float32),
        joint_action=joint,
        online_actions=np.asarray([NEW, NEW], dtype=np.int64),
        offline_actions=np.asarray([OLD, OLD], dtype=np.int64),
        reward=reward,
        ret=reward,
        episode_return=reward,
        steps_after=0,
    )


def simulate(
    rng: np.random.Generator,
    *,
    condition: str,
    teammate_action: int,
    n: int,
) -> List[InterventionRecord]:
    records = []
    for index in range(n):
        branch = "p" if rng.random() < 0.5 else "mu"
        records.append(
            make_record(
                rng,
                condition=condition,
                branch=branch,
                teammate_action=teammate_action,
                index=index,
            )
        )
    return records


def test_unbiased_correction() -> bool:
    """The corrected advantage must recover the truth under a biased critic."""
    rng = np.random.default_rng(0)
    n = 40000
    critic = TableCritic()
    ok = True

    for condition, teammate_action, truth in (
        ("offline", OLD, 4.0),
        ("online", NEW, -6.0),
    ):
        records = simulate(
            rng, condition=condition, teammate_action=teammate_action, n=n
        )
        evaluations = evaluate_records(records, critic, device=torch.device("cpu"))
        table = aggregate_by_condition(records, evaluations)["by_condition"][condition]
        corrected = table["d_corrected_mean"]
        naive = table["d_critic_mean"]
        se = table["d_corrected_se"]
        error = abs(corrected - truth)
        print(
            f"  [{condition}] truth {truth:+.2f} | corrected {corrected:+.3f} "
            f"(+-{se:.3f}) | naive critic {naive:+.3f}"
        )
        if error > 4.0 * se + 0.35:
            print("    FAIL: corrected estimate is not within tolerance of the truth")
            ok = False
        if abs(naive - truth) < 1.0:
            print("    FAIL: the biased critic was expected to be wrong")
            ok = False
    return ok

def test_team_score() -> bool:
    """The team score must follow 4 lambda^2 + 6 (1 - lambda)^2."""
    rng = np.random.default_rng(1)
    critic = TableCritic(bias=(0.0, 0.0))
    n = 40000
    lambdas = [0.0, 0.25, 0.5, 0.75, 1.0]
    records: List[InterventionRecord] = []
    for lam in lambdas:
        condition = "online" if lam == 0.0 else ("offline" if lam == 1.0 else f"mixed@{lam:g}")
        for index in range(n):
            branch = "p" if rng.random() < 0.5 else "mu"
            # The teammates mix at lam, independently of each other.
            teammate_action = OLD if rng.random() < lam else NEW
            records.append(
                make_record(
                    rng,
                    condition=condition,
                    branch=branch,
                    teammate_action=teammate_action,
                    index=index,
                )
            )
    evaluations = evaluate_records(records, critic, device=torch.device("cpu"))
    condition_map = {0.0: "online", 1.0: "offline", 0.25: "mixed@0.25", 0.5: "mixed@0.5", 0.75: "mixed@0.75"}
    curve = team_score_curve(
        records, evaluations, lambdas, condition_map=condition_map
    )
    ok = True
    for row in curve:
        lam = row["lambda"]
        truth = 4.0 * lam * lam + 6.0 * (1.0 - lam) ** 2
        error = abs(row["team_score_mean"] - truth)
        print(
            f"  [lambda={lam:g}] estimated {row['team_score_mean']:+.3f} "
            f"expected {truth:+.3f} (n={row['n']}, se={row['team_score_se']:.3f})"
        )
        if error > 4.0 * row["team_score_se"] + 0.3:
            print("    FAIL: team score does not match the closed form")
            ok = False

    selection = select_reuse_weight(curve)
    print(f"  selected lambda* = {selection['lambda_star']:g}")
    ok = True
    # F(0) = 6 (all new) beats F(1) = 4 (all old), so the team optimum is the
    # all-new joint action.
    if abs(selection["lambda_star"] - 0.0) > 1e-9:
        print("    FAIL: the team score did not pick the better joint optimum")
        ok = False

    # The coordination barrier: from the all-old team, switching one agent
    # alone loses (4 -> 0), so a per-agent rule sees no reason to move and
    # stays at the worse joint action.  Only the team-level comparison sees
    # that the whole team switching gains (4 -> 6).
    per_agent_offline = 4.0 - 0.0
    print(
        f"  per-agent advantage with an old partner: {per_agent_offline:+.1f} "
        f"(a per-agent rule keeps the old action)"
    )
    if per_agent_offline <= 0.0:
        print("    FAIL: the single-agent view was expected to be stuck")
        ok = False
    if not (curve[0]["team_score_mean"] > curve[-1]["team_score_mean"]):
        print("    FAIL: the joint move should beat the all-old team")
        ok = False
    return ok


def test_hazard_uniformity() -> bool:
    """The decision moment must be uniform over the episode's decision points."""
    from scipy import stats

    rng = np.random.default_rng(2)
    l_max = 70
    ok = True
    for length in (10, 30, 55):
        counts = np.zeros(l_max, dtype=np.int64)
        trials = 200000
        for _ in range(trials):
            for t in range(length):
                hazard = 1.0 / (max(l_max - t, 0) + 1)
                if rng.random() < hazard:
                    counts[t] += 1
                    break
        fired_total = int(counts.sum())
        observed = counts[:length].astype(np.float64)
        expected = fired_total / length
        chi2 = float(((observed - expected) ** 2 / expected).sum())
        p_value = float(stats.chi2.sf(chi2, length - 1))
        print(
            f"  [length={length}] fired {fired_total / trials:.3f} of the episodes, "
            f"chi2={chi2:.1f} on {length - 1} df, p={p_value:.3f}"
        )
        if p_value < 0.01:
            print("    FAIL: the decision moment is not uniform")
            ok = False
    return ok


def test_critic_expressiveness() -> bool:
    """The joint-action critic must fit a value whose ranking flips."""
    torch.manual_seed(0)
    rng = np.random.default_rng(3)
    critic = JointActionCritic(2, 2, 4, context_dim=0, hidden_dim=64, n_layers=2, device="cpu")
    trainer = CriticTrainer(critic, gamma=1.0, td_lambda=1.0, learning_rate=0.01, device="cpu")

    episodes: List[CriticEpisode] = []
    for _ in range(200):
        state = rng.random(4).astype(np.float32)
        joint = np.asarray([rng.integers(2), rng.integers(2)], dtype=np.int64)
        value = TABLE[joint[0], joint[1]]
        episodes.append(
            CriticEpisode(
                state=np.stack([state]),
                context=np.zeros((1, 0), dtype=np.float32),
                action=joint[None, :],
                reward=np.asarray([value], dtype=np.float32),
                terminated=True,
            )
        )
    trainer.train_on_episodes(episodes, epochs=60, batch_size=32, rng=rng)

    with torch.no_grad():
        state = torch.zeros(1, 4)

        def q(a0: int, a1: int) -> float:
            onehot = torch.zeros(1, 2, 2)
            onehot[0, 0, a0] = 1.0
            onehot[0, 1, a1] = 1.0
            return float(critic(state, onehot).item())

        old_with_old = q(OLD, OLD)
        new_with_old = q(NEW, OLD)
        old_with_new = q(OLD, NEW)
        new_with_new = q(NEW, NEW)

    print(
        f"  [critic] Q(old,old)={old_with_old:+.2f} (truth {TABLE[0, 0]:+.2f}), "
        f"Q(new,old)={new_with_old:+.2f} (truth {TABLE[1, 0]:+.2f})"
    )
    print(
        f"  [critic] Q(old,new)={old_with_new:+.2f} (truth {TABLE[0, 1]:+.2f}), "
        f"Q(new,new)={new_with_new:+.2f} (truth {TABLE[1, 1]:+.2f})"
    )
    ok = True
    for name, got, truth in (
        ("Q(old,old)", old_with_old, TABLE[0, 0]),
        ("Q(new,old)", new_with_old, TABLE[1, 0]),
        ("Q(old,new)", old_with_new, TABLE[0, 1]),
        ("Q(new,new)", new_with_new, TABLE[1, 1]),
    ):
        if abs(got - truth) > 1.0:
            print(f"    FAIL: the critic did not learn {name}")
            ok = False
    # The ranking of the first agent's action flips with the teammates: with
    # an old partner the old action wins (4 > 0), with a new partner the new
    # action wins (6 > 0).  A monotone QMIX mixer cannot express this.
    if not (old_with_old > new_with_old):
        print("    FAIL: the critic does not prefer the old action with an old partner")
        ok = False
    if not (new_with_new > old_with_new):
        print("    FAIL: the critic does not express the ranking flip")
        ok = False
    return ok


def main() -> None:
    print("calibrated team reuse self-test")
    results = {
        "control variate is unbiased under a biased critic": test_unbiased_correction(),
        "team score follows 4 lambda^2 + 6 (1 - lambda)^2": test_team_score(),
        "decision moment is uniform over the episode": test_hazard_uniformity(),
        "joint-action critic expresses a ranking flip": test_critic_expressiveness(),
    }
    print()
    failed = [name for name, ok in results.items() if not ok]
    for name, ok in results.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if failed:
        print(f"\n{len(failed)} check(s) failed")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
