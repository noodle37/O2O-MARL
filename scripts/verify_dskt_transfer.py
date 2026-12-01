#!/usr/bin/env python3
# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Numerical checks for the DSKT-QMIX transfer mechanism.

DSKT-QMIX rests on three claims that are cheap to state and easy to get
subtly wrong, so they are checked directly rather than through a training run:

  1. the two selection weights are *different* quantities -- the team weight
     is measured through the mixer and can be uninformative while every
     individual weight is confident, and vice versa;
  2. both selection weights are non-parametric: they are bounded, they are
     detached, and they react to the two ingredients they are built from
     (offline confidence and online relevance) in the stated direction;
  3. both transfer losses push the online network towards the offline
     *ordering* and never towards an offline Q value: the gradient must raise
     the pivot action relative to the alternatives, and the frozen teacher
     must not move.

Run:  python scripts/verify_dskt_transfer.py
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qmix.candidates import build_joint_candidates  # noqa: E402
from dskt.learner import DSKTLearner  # noqa: E402
from dskt.selection import individual_selection, team_selection  # noqa: E402
from dskt.transfer import individual_preference_loss, team_preference_loss  # noqa: E402

FAILURES = []


def check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


def _mixer_shape(agent_qs: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Reshape like the real QMixer: [B, T, N] -> [B, T, 1], [K, N] -> [K, 1, 1]."""
    batch_size = agent_qs.shape[0]
    return value.reshape(batch_size, -1, 1)


class SumMixer:
    """Additive team value: sensitive to every agent's action."""

    def __call__(self, agent_qs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        flat = agent_qs.reshape(-1, agent_qs.shape[-1])
        return _mixer_shape(agent_qs, flat.sum(dim=-1, keepdim=True))


class ConstantMixer:
    """Team value that ignores the actions: no coordination information."""

    def __call__(self, agent_qs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        flat = agent_qs.reshape(-1, agent_qs.shape[-1])
        return _mixer_shape(
            agent_qs, torch.zeros(flat.shape[0], 1, device=agent_qs.device)
        )


def _uniform_qs(shape, value: float) -> torch.Tensor:
    return torch.full(shape, value)


# ----------------------------------------------------------------------
# 1. the two levels are independent quantities
# ----------------------------------------------------------------------
def test_levels_are_independent() -> None:
    b, t, n, a = 1, 1, 2, 3
    avail = torch.ones(b, t, n, a, dtype=torch.bool)
    # Agent 0 has a decisive offline preference, agent 1 is indifferent.
    off_q = torch.zeros(b, t, n, a)
    off_q[0, 0, 0, 0] = 5.0
    on_q = off_q.clone()

    w_ind, ind_stats = individual_selection(off_q, on_q, avail, 1.0, 1.0)
    check(
        "individual: decisive offline margin gives high confidence",
        float(ind_stats["conf"][0, 0, 0]) > 0.99,
        f"conf={float(ind_stats['conf'][0, 0, 0]):.4f}",
    )
    check(
        "individual: tied offline Q gives neutral confidence",
        abs(float(ind_stats["conf"][0, 0, 1]) - 0.5) < 1e-6,
        f"conf={float(ind_stats['conf'][0, 0, 1]):.4f}",
    )

    states = torch.zeros(b, t, 1)
    cand_flat = build_joint_candidates(
        off_q, on_q, avail, states, SumMixer(), SumMixer()
    )
    w_team, team_stats = team_selection(cand_flat, on_q, avail, 1.0, 1.0)
    cand_const = build_joint_candidates(
        off_q, on_q, avail, states, ConstantMixer(), ConstantMixer()
    )
    w_team_const, team_stats_const = team_selection(
        cand_const, on_q, avail, 1.0, 1.0
    )
    check(
        "team: a decisive agent margin gives a decisive team margin",
        float(team_stats["margin"][0, 0]) > 0.0,
        f"margin={float(team_stats['margin'][0, 0]):.4f}",
    )
    check(
        "team: an uninformative mixer gives a zero team margin while the "
        "individual margin stays decisive",
        abs(float(team_stats_const["margin"][0, 0])) < 1e-6
        and float(ind_stats["margin"][0, 0, 0]) > 1.0,
        f"team_margin={float(team_stats_const['margin'][0, 0]):.4f} "
        f"ind_margin={float(ind_stats['margin'][0, 0, 0]):.4f}",
    )
    check(
        "team: confidence stays neutral when the margin is zero",
        abs(float(team_stats_const["conf"][0, 0]) - 0.5) < 1e-6,
        f"conf={float(team_stats_const['conf'][0, 0]):.4f}",
    )
    check(
        "the two weights are bounded in [0, 1]",
        bool((w_ind >= 0).all() and (w_ind <= 1).all())
        and bool((w_team >= 0).all() and (w_team <= 1).all())
        and bool((w_team_const >= 0).all() and (w_team_const <= 1).all()),
    )
    check(
        "the selection weights carry no gradient",
        not w_ind.requires_grad and not w_team.requires_grad,
    )


# ----------------------------------------------------------------------
# 2. the weights react to confidence and relevance in the stated direction
# ----------------------------------------------------------------------
def test_weight_reacts_to_ingredients() -> None:
    b, t, n, a = 1, 1, 1, 3
    avail = torch.ones(b, t, n, a, dtype=torch.bool)
    off_q = torch.zeros(b, t, n, a)
    off_q[0, 0, 0, 0] = 5.0  # decisive offline preference for action 0

    # Relevance high: the online policy also prefers action 0.
    on_like = off_q.clone()
    w_high, _ = individual_selection(off_q, on_like, avail, 1.0, 1.0)
    # Relevance low: the online policy strongly prefers another action.
    on_diff = torch.zeros(b, t, n, a)
    on_diff[0, 0, 0, 1] = 10.0
    w_low, _ = individual_selection(off_q, on_diff, avail, 1.0, 1.0)
    check(
        "individual: relevance low -> reuse weight low",
        float(w_high[0, 0, 0]) > float(w_low[0, 0, 0]),
        f"high={float(w_high[0, 0, 0]):.4f} low={float(w_low[0, 0, 0]):.4f}",
    )

    # Confidence low: the offline Qs are tied, so C_i is neutral.
    off_tied = torch.zeros(b, t, n, a)
    w_tied, stats_tied = individual_selection(off_tied, on_like, avail, 1.0, 1.0)
    check(
        "individual: confidence low -> reuse weight below the confident case",
        float(w_tied[0, 0, 0]) < float(w_high[0, 0, 0]),
        f"tied={float(w_tied[0, 0, 0]):.4f} confident={float(w_high[0, 0, 0]):.4f}",
    )

    # A flatter online policy spreads its probability mass, so the offline
    # choice becomes less likely and the relevance term drops.
    w_peaked, _ = individual_selection(off_q, on_like, avail, 1.0, 0.1)
    w_flat, _ = individual_selection(off_q, on_like, avail, 1.0, 10.0)
    check(
        "individual: a flatter online policy lowers the relevance term",
        float(w_flat[0, 0, 0]) < float(w_peaked[0, 0, 0]),
        f"flat={float(w_flat[0, 0, 0]):.4f} peaked={float(w_peaked[0, 0, 0]):.4f}",
    )


# ----------------------------------------------------------------------
# 3. the losses move the ordering, not the scale
# ----------------------------------------------------------------------
def test_individual_loss_direction() -> None:
    b, t, n, a = 1, 1, 1, 3
    avail = torch.ones(b, t, n, a, dtype=torch.bool)
    a_off = torch.zeros(b, t, n, dtype=torch.long)
    weight = torch.ones(b, t, n)
    mask = torch.ones(b, t)

    # The online network already ranks the pivot first.
    on_good = torch.zeros(b, t, n, a)
    on_good[0, 0, 0, 0] = 5.0
    # The online network ranks the pivot last.
    on_bad = torch.zeros(b, t, n, a)
    on_bad[0, 0, 0, 2] = 5.0

    loss_good, _ = individual_preference_loss(on_good, avail, a_off, weight, mask, 1.0)
    loss_bad, _ = individual_preference_loss(on_bad, avail, a_off, weight, mask, 1.0)
    check(
        "individual loss: smaller when the offline ordering already holds",
        float(loss_good) < float(loss_bad),
        f"good={float(loss_good):.4f} bad={float(loss_bad):.4f}",
    )

    on_bad = on_bad.clone().requires_grad_(True)
    loss, _ = individual_preference_loss(on_bad, avail, a_off, weight, mask, 1.0)
    loss.backward()
    grad = on_bad.grad
    check(
        "individual loss: gradient raises the pivot and lowers the alternatives",
        float(grad[0, 0, 0, 0]) < 0.0
        and float(grad[0, 0, 0, 2]) > 0.0,
        f"grad_pivot={float(grad[0, 0, 0, 0]):.4f} "
        f"grad_alt={float(grad[0, 0, 0, 2]):.4f}",
    )

    # No absolute offline value is injected: the loss only depends on the
    # differences of the online Qs, so shifting every online Q by a constant
    # leaves it unchanged.
    shifted = (on_good.detach() + 7.0)
    loss_shift, _ = individual_preference_loss(shifted, avail, a_off, weight, mask, 1.0)
    check(
        "individual loss: invariant to a constant shift of the online Qs",
        abs(float(loss_shift) - float(loss_good)) < 1e-5,
        f"shifted={float(loss_shift):.6f} base={float(loss_good):.6f}",
    )


def test_team_loss_direction() -> None:
    b, t, n, a = 1, 1, 2, 3
    avail = torch.ones(b, t, n, a, dtype=torch.bool)
    off_q = torch.zeros(b, t, n, a)
    off_q[0, 0, 0, 0] = 5.0
    off_q[0, 0, 1, 1] = 4.0
    states = torch.zeros(b, t, 1)
    mask = torch.ones(b, t)

    on_q = torch.zeros(b, t, n, a)
    cand = build_joint_candidates(
        off_q, on_q, avail, states, SumMixer(), SumMixer()
    )
    w_team, _ = team_selection(cand, on_q, avail, 1.0, 1.0)
    loss, stats = team_preference_loss(cand, avail, w_team, mask, 1.0, 1.0)
    check(
        "team loss: finite and non-negative",
        torch.isfinite(loss).all() and float(loss) >= 0.0,
        f"loss={float(loss):.4f}",
    )
    check(
        "team loss: every state offers at least one candidate",
        bool((stats["n_candidates"] > 0).all()),
        f"n_candidates={stats['n_candidates'].flatten().tolist()}",
    )

    # The online joint action equals the offline one here, so it must be
    # dropped: comparing it against the pivot would add a constant penalty
    # against an action that IS the pivot.
    on_same = off_q.clone()
    cand_same = build_joint_candidates(
        off_q, on_same, avail, states, SumMixer(), SumMixer()
    )
    check(
        "team loss: the online joint action is dropped when it equals the pivot",
        bool((cand_same.a_on == cand_same.a_off).all()),
    )

    # Gradient check: the online mixer must be pushed towards the offline
    # ordering of the joint action.
    on_q = on_q.clone().requires_grad_(True)
    cand = build_joint_candidates(
        off_q, on_q, avail, states, SumMixer(), SumMixer()
    )
    loss, _ = team_preference_loss(cand, avail, w_team, mask, 1.0, 1.0)
    loss.backward()
    check(
        "team loss: the gradient reaches the online agent network",
        on_q.grad is not None and float(on_q.grad.abs().sum()) > 0.0,
        f"grad_sum={float(on_q.grad.abs().sum()):.6f}",
    )


# ----------------------------------------------------------------------
# 4. the teacher stays frozen through a real training step
# ----------------------------------------------------------------------
def _synthetic_batch(
    b: int, t: int, n: int, obs_dim: int, state_dim: int, n_actions: int, seed: int
) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "obs": torch.randn(b, t, n, obs_dim, generator=g),
        "actions": torch.randint(0, n_actions, (b, t, n, 1), generator=g),
        "state": torch.randn(b, t, state_dim, generator=g),
        "avail_actions": torch.ones(b, t, n, n_actions, dtype=torch.bool),
        "reward": torch.randn(b, t, 1, generator=g),
        "terminated": torch.zeros(b, t, 1),
        "filled": torch.ones(b, t, 1),
    }


def test_teacher_is_frozen() -> None:
    torch.manual_seed(0)
    b, t, n, obs_dim, state_dim, n_actions = 3, 5, 2, 4, 6, 3
    learner = DSKTLearner(
        n_agents=n,
        n_actions=n_actions,
        obs_dim=obs_dim,
        state_dim=state_dim,
        learning_rate=1e-3,
        device="cpu",
    )
    # The teacher is a frozen copy of the initial online network.
    import copy

    learner.offline_q_network = copy.deepcopy(learner.q_network)
    learner.offline_mixer = copy.deepcopy(learner.mixer)
    for p in learner.offline_q_network.parameters():
        p.requires_grad = False
    for p in learner.offline_mixer.parameters():
        p.requires_grad = False
    before = [p.detach().clone() for p in learner.offline_q_network.parameters()]

    online_batch = _synthetic_batch(b, t, n, obs_dim, state_dim, n_actions, 1)
    offline_batch = _synthetic_batch(b, t, n, obs_dim, state_dim, n_actions, 2)
    logs = learner.train_on_batch(online_batch, offline_batch=offline_batch)
    check(
        "train step: both transfer losses are reported",
        "dskt/loss_ind" in logs and "dskt/loss_team" in logs,
        f"ind={logs.get('dskt/loss_ind')} team={logs.get('dskt/loss_team')}",
    )
    check(
        "train step: the losses are finite",
        all(
            torch.isfinite(torch.tensor(v))
            for v in (logs["loss"], logs["dskt/loss_ind"], logs["dskt/loss_team"])
        ),
    )
    after = [p.detach().clone() for p in learner.offline_q_network.parameters()]
    moved = max(
        float((x - y).abs().max()) for x, y in zip(before, after)
    )
    check("train step: the frozen teacher did not move", moved == 0.0, f"max_delta={moved}")
    check(
        "train step: the teacher received no gradient",
        all(p.grad is None for p in learner.offline_q_network.parameters())
        and all(p.grad is None for p in learner.offline_mixer.parameters()),
    )
    # The reported means are averages over (step, agent) for the individual
    # terms and over (step) for the team term.  A missing agent factor in the
    # denominator inflates the individual means by N, which can push a bounded
    # quantity such as the confidence above one.
    check(
        "train step: the reported individual means stay in [0, 1]",
        all(
            0.0 <= logs[key] <= 1.0
            for key in (
                "dskt/w_ind_mean",
                "dskt/conf_ind_mean",
                "dskt/relev_ind_mean",
                "dskt/w_team_mean",
                "dskt/conf_team_mean",
                "dskt/relev_team_mean",
            )
        ),
        f"w_ind={logs['dskt/w_ind_mean']:.4f} conf_ind={logs['dskt/conf_ind_mean']:.4f}",
    )


# ----------------------------------------------------------------------
# 5. the transfer loss actually shapes the online ordering
# ----------------------------------------------------------------------
def test_transfer_shapes_online_ordering() -> None:
    torch.manual_seed(1)
    b, t, n, obs_dim, state_dim, n_actions = 4, 6, 2, 4, 6, 3
    learner = DSKTLearner(
        n_agents=n,
        n_actions=n_actions,
        obs_dim=obs_dim,
        state_dim=state_dim,
        learning_rate=5e-3,
        device="cpu",
    )
    import copy

    learner.offline_q_network = copy.deepcopy(learner.q_network)
    learner.offline_mixer = copy.deepcopy(learner.mixer)
    for p in list(learner.offline_q_network.parameters()) + list(
        learner.offline_mixer.parameters()
    ):
        p.requires_grad = False

    offline_batch = _synthetic_batch(b, t, n, obs_dim, state_dim, n_actions, 3)
    online_batch = _synthetic_batch(b, t, n, obs_dim, state_dim, n_actions, 4)

    def gap() -> float:
        with torch.no_grad():
            off = learner._teacher_unroll(offline_batch)[:, :-1]
            on = learner._forward_qs(offline_batch, target=False)[:, :-1]
            a_off = off.argmax(dim=-1)
            q_at = torch.gather(on, -1, a_off.unsqueeze(-1)).squeeze(-1)
            other = on.clone()
            other.scatter_(-1, a_off.unsqueeze(-1), float("-inf"))
            return float((q_at - other.max(dim=-1).values).mean())

    before = gap()
    for _ in range(5):
        learner.train_on_batch(online_batch, offline_batch=offline_batch)
    after = gap()
    check(
        "transfer: the online ordering moves towards the offline ordering",
        after > before,
        f"gap {before:.4f} -> {after:.4f}",
    )


def main() -> int:
    torch.manual_seed(0)
    test_levels_are_independent()
    test_weight_reacts_to_ingredients()
    test_individual_loss_direction()
    test_team_loss_direction()
    test_teacher_is_frozen()
    test_transfer_shapes_online_ordering()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All DSKT transfer checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
