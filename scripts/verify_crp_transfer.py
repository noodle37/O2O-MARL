#!/usr/bin/env python3
# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Numerical checks for the CRP-QMIX transfer mechanism.

CRP-QMIX transfers two different kinds of knowledge: the offline *action
preference* (individual level) and the offline *contribution profile* (team
level).  The claims worth checking are:

  1. the contribution profile is well formed -- it splits the team value
     across the agents, and QMIX's monotonicity guarantees a non-negative
     contribution;
  2. the team reuse weight reacts to the two things it is built from: how
     decisive the offline role structure was, and how far the online role
     structure has drifted away from it;
  3. the role loss pulls the online profile towards the offline one, and the
     frozen teacher never moves.

Run:  python scripts/verify_crp_transfer.py
"""

from __future__ import annotations

import copy
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crp.learner import CRPLearner  # noqa: E402
from crp.selection import (  # noqa: E402
    contribution_profile,
    individual_selection,
    team_selection,
)
from crp.transfer import individual_preference_loss, role_transfer_loss  # noqa: E402

FAILURES = []


def check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


class SumMixer:
    """Additive team value: every agent contributes independently."""

    def __call__(self, agent_qs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        batch_size = agent_qs.shape[0]
        flat = agent_qs.reshape(-1, agent_qs.shape[-1])
        value = flat.sum(dim=-1, keepdim=True)
        return value.reshape(batch_size, -1, 1)


def _mixer_shape(agent_qs: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    batch_size = agent_qs.shape[0]
    return value.reshape(batch_size, -1, 1)


# ----------------------------------------------------------------------
# 1. the contribution profile is well formed
# ----------------------------------------------------------------------
def test_profile_shape() -> None:
    b, t, n, a = 2, 3, 3, 4
    avail = torch.ones(b, t, n, a, dtype=torch.bool)
    q = torch.randn(b, t, n, a)
    states = torch.randn(b, t, 5)
    drop, profile, info = contribution_profile(
        q, avail, states, SumMixer(), 1e-6, grad=False
    )
    check(
        "profile: sums to one over the agents",
        torch.allclose(profile.sum(dim=-1), torch.ones(b, t), atol=1e-5),
        f"sum={profile.sum(dim=-1).flatten().tolist()}",
    )
    check(
        "profile: every contribution is non-negative",
        bool((drop >= -1e-6).all()),
        f"min_drop={float(drop.min()):.6f}",
    )
    check(
        "profile: the runner-up action really is worse",
        bool((info["a_second"] != info["a_greedy"]).all()),
    )


# ----------------------------------------------------------------------
# 2. the team weight reacts to role confidence and role drift
# ----------------------------------------------------------------------
def test_team_weight_reacts() -> None:
    b, t, n = 1, 1, 3
    eps = 1e-6
    # Two agents contribute a lot, one contributes nothing.
    drop = torch.tensor([[[4.0, 4.0, 0.0]]])
    profile_off = (drop + eps) / (drop + eps).sum(-1, keepdim=True)
    profile_same = profile_off.clone()
    profile_diff = torch.tensor([[[0.34, 0.33, 0.33]]])
    q_ref = torch.zeros(b, t, 1)
    q_cf = torch.zeros(b, t, n, 1)

    w_same, stats_same = team_selection(
        drop, profile_off, profile_same, q_ref, q_cf, 1.0, 1.0, eps
    )
    w_diff, stats_diff = team_selection(
        drop, profile_off, profile_diff, q_ref, q_cf, 1.0, 1.0, eps
    )
    check(
        "team weight: identical profiles give a zero role divergence",
        abs(float(stats_same["role_div"][0, 0])) < 1e-6,
        f"D_role={float(stats_same['role_div'][0, 0]):.6f}",
    )
    check(
        "team weight: a drifted profile gives a positive role divergence",
        float(stats_diff["role_div"][0, 0]) > 0.0,
        f"D_role={float(stats_diff['role_div'][0, 0]):.6f}",
    )
    check(
        "team weight: role drift lowers the reuse weight",
        float(w_same[0, 0]) > float(w_diff[0, 0]),
        f"same={float(w_same[0, 0]):.4f} drift={float(w_diff[0, 0]):.4f}",
    )
    check(
        "team weight: bounded in [0, 1] and detached",
        bool((w_same >= 0).all() and (w_same <= 1).all()) and not w_same.requires_grad,
    )

    # A flat offline role structure (all contributions equal) is less
    # informative than a peaked one.
    flat_drop = torch.tensor([[[1.0, 1.0, 1.0]]])
    flat_profile = (flat_drop + eps) / (flat_drop + eps).sum(-1, keepdim=True)
    q_cf_peaked = torch.zeros(b, t, n, 1)
    w_peaked, _ = team_selection(
        drop, profile_off, profile_same, q_ref, q_cf_peaked, 1.0, 1.0, eps
    )
    q_cf_flat = torch.full((b, t, n, 1), 2.0)
    w_flat, _ = team_selection(
        flat_drop, flat_profile, flat_profile, q_ref, q_cf_flat, 1.0, 1.0, eps
    )
    check(
        "team weight: a peaked offline role structure is trusted more than a flat one",
        float(w_peaked[0, 0]) > float(w_flat[0, 0]),
        f"peaked={float(w_peaked[0, 0]):.4f} flat={float(w_flat[0, 0]):.4f}",
    )


# ----------------------------------------------------------------------
# 3. the role loss pulls the online profile towards the offline one
# ----------------------------------------------------------------------
def test_role_loss_direction() -> None:
    b, t, n = 1, 1, 3
    eps = 1e-6
    profile_off = torch.tensor([[[0.6, 0.3, 0.1]]])
    profile_same = torch.tensor([[[0.6, 0.3, 0.1]]])
    profile_diff = torch.tensor([[[0.1, 0.3, 0.6]]])
    weight = torch.ones(b, t)
    mask = torch.ones(b, t)

    loss_same, _ = role_transfer_loss(profile_off, profile_same, weight, mask)
    loss_diff, _ = role_transfer_loss(profile_off, profile_diff, weight, mask)
    check(
        "role loss: smaller when the profiles already agree",
        float(loss_same) < float(loss_diff),
        f"same={float(loss_same):.6f} diff={float(loss_diff):.6f}",
    )

    # Gradient check: the loss must move the online profile towards the
    # offline one.
    profile_on = profile_diff.clone().requires_grad_(True)
    loss, _ = role_transfer_loss(profile_off, profile_on, weight, mask)
    loss.backward()
    grad = profile_on.grad
    check(
        "role loss: the gradient pushes the online profile towards the offline one",
        float(grad[0, 0, 0]) < 0.0 and float(grad[0, 0, 2]) > 0.0,
        f"grad_off_agent0={float(grad[0, 0, 0]):.6f} "
        f"grad_off_agent2={float(grad[0, 0, 2]):.6f}",
    )


# ----------------------------------------------------------------------
# 4. the individual level still behaves like the DSKT design
# ----------------------------------------------------------------------
def test_individual_level() -> None:
    b, t, n, a = 1, 1, 2, 3
    avail = torch.ones(b, t, n, a, dtype=torch.bool)
    off_q = torch.zeros(b, t, n, a)
    off_q[0, 0, 0, 0] = 5.0
    on_like = off_q.clone()
    on_diff = torch.zeros(b, t, n, a)
    on_diff[0, 0, 0, 1] = 10.0

    w_high, _ = individual_selection(off_q, on_like, avail, 1.0, 1.0)
    w_low, _ = individual_selection(off_q, on_diff, avail, 1.0, 1.0)
    check(
        "individual: an online policy that disagrees lowers the reuse weight",
        float(w_high[0, 0, 0]) > float(w_low[0, 0, 0]),
        f"agree={float(w_high[0, 0, 0]):.4f} disagree={float(w_low[0, 0, 0]):.4f}",
    )
    check(
        "individual: the weight is bounded and detached",
        bool((w_high >= 0).all() and (w_high <= 1).all()) and not w_high.requires_grad,
    )

    a_off = torch.zeros(b, t, n, dtype=torch.long)
    weight = torch.ones(b, t, n)
    mask = torch.ones(b, t)
    on_good = torch.zeros(b, t, n, a)
    on_good[0, 0, 0, 0] = 5.0
    on_bad = torch.zeros(b, t, n, a)
    on_bad[0, 0, 0, 2] = 5.0
    loss_good, _ = individual_preference_loss(on_good, avail, a_off, weight, mask, 1.0)
    loss_bad, _ = individual_preference_loss(on_bad, avail, a_off, weight, mask, 1.0)
    check(
        "individual loss: smaller when the offline ordering already holds",
        float(loss_good) < float(loss_bad),
        f"good={float(loss_good):.4f} bad={float(loss_bad):.4f}",
    )


# ----------------------------------------------------------------------
# 5. a real training step keeps the teacher frozen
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
    learner = CRPLearner(
        n_agents=n,
        n_actions=n_actions,
        obs_dim=obs_dim,
        state_dim=state_dim,
        learning_rate=1e-3,
        device="cpu",
    )
    learner.offline_q_network = copy.deepcopy(learner.q_network)
    learner.offline_mixer = copy.deepcopy(learner.mixer)
    for p in list(learner.offline_q_network.parameters()) + list(
        learner.offline_mixer.parameters()
    ):
        p.requires_grad = False
    before = [p.detach().clone() for p in learner.offline_q_network.parameters()]

    online_batch = _synthetic_batch(b, t, n, obs_dim, state_dim, n_actions, 1)
    offline_batch = _synthetic_batch(b, t, n, obs_dim, state_dim, n_actions, 2)
    logs = learner.train_on_batch(online_batch, offline_batch=offline_batch)
    check(
        "train step: both CRP losses are reported",
        "crp/loss_ind" in logs and "crp/loss_role" in logs,
        f"ind={logs.get('crp/loss_ind')} role={logs.get('crp/loss_role')}",
    )
    check(
        "train step: the losses are finite",
        all(
            torch.isfinite(torch.tensor(v))
            for v in (logs["loss"], logs["crp/loss_ind"], logs["crp/loss_role"])
        ),
    )
    after = [p.detach().clone() for p in learner.offline_q_network.parameters()]
    moved = max(float((x - y).abs().max()) for x, y in zip(before, after))
    check("train step: the frozen teacher did not move", moved == 0.0, f"max_delta={moved}")
    check(
        "train step: the teacher received no gradient",
        all(p.grad is None for p in learner.offline_q_network.parameters())
        and all(p.grad is None for p in learner.offline_mixer.parameters()),
    )


# ----------------------------------------------------------------------
# 6. the role transfer actually moves the online profile
# ----------------------------------------------------------------------
def test_role_transfer_moves_profile() -> None:
    torch.manual_seed(1)
    b, t, n, obs_dim, state_dim, n_actions = 4, 6, 3, 4, 6, 3
    learner = CRPLearner(
        n_agents=n,
        n_actions=n_actions,
        obs_dim=obs_dim,
        state_dim=state_dim,
        learning_rate=5e-3,
        device="cpu",
    )
    learner.offline_q_network = copy.deepcopy(learner.q_network)
    learner.offline_mixer = copy.deepcopy(learner.mixer)
    for p in list(learner.offline_q_network.parameters()) + list(
        learner.offline_mixer.parameters()
    ):
        p.requires_grad = False
    # The teacher is the initial network, so at this point the online and the
    # offline profiles agree exactly.  Push the online network away from it
    # first: that is the situation the role transfer exists for.
    with torch.no_grad():
        learner.q_network.fc2.weight.add_(0.5 * torch.randn_like(learner.q_network.fc2.weight))
        learner.q_network.fc2.bias.add_(0.5 * torch.randn_like(learner.q_network.fc2.bias))

    offline_batch = _synthetic_batch(b, t, n, obs_dim, state_dim, n_actions, 3)

    def role_gap() -> float:
        with torch.no_grad():
            off_q = learner._teacher_unroll(offline_batch)[:, :-1]
            on_q = learner._forward_qs(offline_batch, target=False)[:, :-1]
            avail = offline_batch["avail_actions"][:, :-1]
            states = offline_batch["state"][:, :-1]
            _, p_off, _ = contribution_profile(
                off_q, avail, states, learner.offline_mixer, 1e-6, grad=False
            )
            _, p_on, _ = contribution_profile(
                on_q, avail, states, learner.mixer, 1e-6, grad=False
            )
            return float((p_off - p_on).abs().mean())

    before = role_gap()
    check(
        "role transfer: the perturbed online profile differs from the offline one",
        before > 0.0,
        f"gap={before:.6f}",
    )
    # Apply the transfer loss on its own, so the TD loss cannot be what moves
    # the profile.
    for _ in range(5):
        loss, _ = learner._knowledge_transfer(offline_batch)
        learner.optimizer.zero_grad()
        loss.backward()
        learner.optimizer.step()
    after = role_gap()
    check(
        "role transfer: the online profile moves towards the offline profile",
        after < before,
        f"gap {before:.6f} -> {after:.6f}",
    )


def main() -> int:
    torch.manual_seed(0)
    test_profile_shape()
    test_team_weight_reacts()
    test_role_loss_direction()
    test_individual_level()
    test_teacher_is_frozen()
    test_role_transfer_moves_profile()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All CRP transfer checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
