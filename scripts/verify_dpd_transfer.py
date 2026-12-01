#!/usr/bin/env python3
# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Numerical checks for the DPD-QMIX transfer mechanism.

DPD-QMIX rests on four claims that are cheap to state and easy to get
subtly wrong, so they are checked directly rather than through a training
run:

  1. the two reuse weights are non-parametric: they are bounded, they carry
     no gradient, and they are built from a *distribution* -- the confidence
     follows the entropy of the offline distribution and the relevance
     follows the overlap of the offline and the online distribution;
  2. the transfer loss is a distribution distillation: the KL is zero when
     the two distributions agree and grows as they drift apart;
  3. the team candidate set really carries multi-agent coordination
     patterns -- candidates in which several agents move at once -- and it
     never holds the same joint action twice;
  4. the frozen teacher does not move and does not receive a gradient, and
     the online distribution really moves towards the offline one.

Run:  python scripts/verify_dpd_transfer.py
"""

from __future__ import annotations

import copy
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dpd.learner import DPDLearner  # noqa: E402
from dpd.selection import (  # noqa: E402
    build_team_candidates,
    individual_distribution,
    individual_selection,
    team_selection,
)
from dpd.transfer import (  # noqa: E402
    individual_preference_loss,
    team_preference_loss,
)

FAILURES = []

# A temperature well below 1 turns the standardised Q into a sharp
# distribution, which makes the confidence and the relevance easy to read
# off the numbers.
SHARP_TEMP = 0.25


def check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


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


def _make_learner(
    n: int = 2,
    n_actions: int = 3,
    obs_dim: int = 4,
    state_dim: int = 6,
    seed: int = 0,
    teacher_shift: float = 0.3,
    **kwargs,
) -> DPDLearner:
    """A learner whose frozen teacher is *not* a copy of the online network.

    With a teacher that equals the online network the two distributions
    coincide, the KL is zero and nothing can be learned from the check, so
    the teacher is perturbed away from the online weights.
    """
    torch.manual_seed(seed)
    learner = DPDLearner(
        n_agents=n,
        n_actions=n_actions,
        obs_dim=obs_dim,
        state_dim=state_dim,
        device="cpu",
        **kwargs,
    )
    teacher_q = copy.deepcopy(learner.q_network)
    teacher_m = copy.deepcopy(learner.mixer)
    with torch.no_grad():
        for p in teacher_q.parameters():
            p.add_(torch.randn_like(p) * teacher_shift)
        for p in teacher_m.parameters():
            p.add_(torch.randn_like(p) * teacher_shift)
    learner.offline_q_network = teacher_q
    learner.offline_mixer = teacher_m
    for p in list(teacher_q.parameters()) + list(teacher_m.parameters()):
        p.requires_grad = False
    return learner


# ----------------------------------------------------------------------
# 1. the weights are bounded and detached
# ----------------------------------------------------------------------
def test_weights_are_bounded_and_detached() -> None:
    b, t, n, a = 2, 3, 2, 4
    learner = _make_learner(n=n, n_actions=a, state_dim=5)
    avail = torch.ones(b, t, n, a, dtype=torch.bool)
    off_q = torch.randn(b, t, n, a)
    on_q = torch.randn(b, t, n, a)
    states = torch.randn(b, t, 5)

    w_ind, ind_stats = individual_selection(off_q, on_q, avail, 1.0, 1e-6)
    cand = build_team_candidates(
        off_q, on_q, avail, states, learner.offline_mixer, learner.mixer, n
    )
    w_team, team_stats = team_selection(cand, 1.0, 1e-6)

    check(
        "individual weight: bounded in [0, 1]",
        bool((w_ind >= 0).all() and (w_ind <= 1).all()),
        f"min={float(w_ind.min()):.4f} max={float(w_ind.max()):.4f}",
    )
    check(
        "team weight: bounded in [0, 1]",
        bool((w_team >= 0).all() and (w_team <= 1).all()),
        f"min={float(w_team.min()):.4f} max={float(w_team.max()):.4f}",
    )
    check(
        "the selection weights carry no gradient",
        not w_ind.requires_grad and not w_team.requires_grad,
    )
    check(
        "the confidence and the relevance are themselves in [0, 1]",
        bool((ind_stats["conf"] >= 0).all() and (ind_stats["conf"] <= 1).all())
        and bool((ind_stats["relev"] >= 0).all() and (ind_stats["relev"] <= 1).all())
        and bool((team_stats["conf"] >= 0).all() and (team_stats["conf"] <= 1).all())
        and bool((team_stats["relev"] >= 0).all() and (team_stats["relev"] <= 1).all()),
    )


# ----------------------------------------------------------------------
# 2. the confidence follows the entropy of the offline distribution
# ----------------------------------------------------------------------
def test_confidence_follows_entropy() -> None:
    b, t, n, a = 1, 1, 1, 3
    avail = torch.ones(b, t, n, a, dtype=torch.bool)

    # A clear offline preference: one action well above the others.
    peaked = torch.zeros(b, t, n, a)
    peaked[0, 0, 0, 0] = 8.0
    # A flat offline preference: the teacher was indifferent.
    flat = torch.zeros(b, t, n, a)

    _, stats_peaked = individual_selection(peaked, peaked, avail, SHARP_TEMP, 1e-6)
    _, stats_flat = individual_selection(flat, flat, avail, SHARP_TEMP, 1e-6)
    conf_peaked = float(stats_peaked["conf"][0, 0, 0])
    conf_flat = float(stats_flat["conf"][0, 0, 0])
    check(
        "individual: a peaked offline preference gives a high confidence",
        conf_peaked > 0.9,
        f"conf={conf_peaked:.4f}",
    )
    check(
        "individual: a flat offline preference gives a low confidence",
        conf_flat < 0.05,
        f"conf={conf_flat:.4f}",
    )
    check(
        "individual: the confidence falls as the entropy rises",
        conf_peaked > conf_flat,
        f"peaked={conf_peaked:.4f} flat={conf_flat:.4f}",
    )

    # Only one legal action: there is no preference to transfer at all, so
    # the confidence must be the neutral value.
    single_avail = torch.zeros(b, t, n, a, dtype=torch.bool)
    single_avail[0, 0, 0, 0] = True
    _, stats_single = individual_selection(
        peaked, peaked, single_avail, SHARP_TEMP, 1e-6
    )
    check(
        "individual: a single legal action gives the neutral confidence",
        abs(float(stats_single["conf"][0, 0, 0]) - 0.5) < 1e-6,
        f"conf={float(stats_single['conf'][0, 0, 0]):.4f}",
    )


# ----------------------------------------------------------------------
# 3. the relevance follows the overlap of the two distributions
# ----------------------------------------------------------------------
def test_relevance_follows_agreement() -> None:
    b, t, n, a = 1, 1, 1, 3
    avail = torch.ones(b, t, n, a, dtype=torch.bool)
    off_q = torch.zeros(b, t, n, a)
    off_q[0, 0, 0, 0] = 8.0
    on_same = off_q.clone()
    on_other = torch.zeros(b, t, n, a)
    on_other[0, 0, 0, 2] = 8.0

    _, stats_same = individual_selection(off_q, on_same, avail, SHARP_TEMP, 1e-6)
    _, stats_diff = individual_selection(off_q, on_other, avail, SHARP_TEMP, 1e-6)
    relev_same = float(stats_same["relev"][0, 0, 0])
    relev_diff = float(stats_diff["relev"][0, 0, 0])
    check(
        "individual: identical distributions give a relevance of one",
        abs(relev_same - 1.0) < 1e-4,
        f"relev={relev_same:.4f}",
    )
    check(
        "individual: a drifted distribution gives a low relevance",
        relev_diff < 0.2,
        f"relev={relev_diff:.4f}",
    )
    check(
        "individual: the relevance falls as the distributions drift apart",
        relev_same > relev_diff,
        f"same={relev_same:.4f} drifted={relev_diff:.4f}",
    )

    # The team relevance answers the same question at the team level.
    # The same mixer is used on both sides here on purpose: the two mixers
    # have independent weights, so even identical agent Qs would produce
    # two different team values.  That is a property of the algorithm, and
    # isolating it keeps this check about the distribution comparison.
    bb, tt, nn, aa = 1, 1, 2, 3
    learner = _make_learner(n=nn, n_actions=aa, state_dim=4)
    mixer = learner.mixer
    avail_t = torch.ones(bb, tt, nn, aa, dtype=torch.bool)
    states = torch.randn(bb, tt, 4)
    off_t = torch.zeros(bb, tt, nn, aa)
    off_t[0, 0, 0, 0] = 8.0
    off_t[0, 0, 1, 1] = 8.0
    on_t_same = off_t.clone()
    on_t_diff = torch.zeros(bb, tt, nn, aa)
    on_t_diff[0, 0, 0, 2] = 8.0
    on_t_diff[0, 0, 1, 2] = 8.0

    cand_same = build_team_candidates(
        off_t, on_t_same, avail_t, states, mixer, mixer, nn
    )
    cand_diff = build_team_candidates(
        off_t, on_t_diff, avail_t, states, mixer, mixer, nn
    )
    _, team_same = team_selection(cand_same, SHARP_TEMP, 1e-6)
    _, team_diff = team_selection(cand_diff, SHARP_TEMP, 1e-6)
    check(
        "team: identical candidate distributions give a relevance of one",
        abs(float(team_same["relev"][0, 0]) - 1.0) < 1e-4,
        f"relev={float(team_same['relev'][0, 0]):.4f}",
    )
    check(
        "team: a drifted candidate distribution gives a low relevance",
        float(team_diff["relev"][0, 0]) < float(team_same["relev"][0, 0]),
        f"same={float(team_same['relev'][0, 0]):.4f} "
        f"drifted={float(team_diff['relev'][0, 0]):.4f}",
    )


# ----------------------------------------------------------------------
# 4. the loss is a distillation: it is zero when the distributions agree
# ----------------------------------------------------------------------
def test_kl_loss_follows_the_disagreement() -> None:
    b, t, n, a = 1, 1, 1, 3
    avail = torch.ones(b, t, n, a, dtype=torch.bool)
    mask = torch.ones(b, t)
    weight = torch.ones(b, t, n)
    off_q = torch.zeros(b, t, n, a)
    off_q[0, 0, 0, 0] = 8.0
    on_same = off_q.clone()
    on_other = torch.zeros(b, t, n, a)
    on_other[0, 0, 0, 2] = 8.0

    loss_same, _ = individual_preference_loss(
        off_q, on_same, avail, weight, mask, SHARP_TEMP, 1e-6
    )
    loss_diff, _ = individual_preference_loss(
        off_q, on_other, avail, weight, mask, SHARP_TEMP, 1e-6
    )
    check(
        "individual loss: zero when the two distributions agree",
        abs(float(loss_same.detach())) < 1e-6,
        f"loss={float(loss_same.detach()):.3e}",
    )
    check(
        "individual loss: larger when the two distributions disagree",
        float(loss_diff.detach()) > float(loss_same.detach()),
        f"same={float(loss_same.detach()):.4f} "
        f"different={float(loss_diff.detach()):.4f}",
    )

    # The gradient must pull the online distribution towards the offline
    # one: the action the offline network prefers gains probability mass.
    on_bad = on_other.clone().requires_grad_(True)
    loss, _ = individual_preference_loss(
        off_q, on_bad, avail, weight, mask, SHARP_TEMP, 1e-6
    )
    loss.backward()
    p_before = torch.softmax(on_other[0, 0, 0], dim=-1)
    stepped = (on_bad[0, 0, 0] - 5.0 * on_bad.grad[0, 0, 0]).detach()
    p_after = torch.softmax(stepped, dim=-1)
    check(
        "individual loss: the gradient moves the online mass towards the "
        "offline preference",
        float(p_after[0]) > float(p_before[0]),
        f"p_off_action {float(p_before[0]):.4f} -> {float(p_after[0]):.4f}",
    )

    # The team loss behaves the same way at the team level.  As above, the
    # two sides share one mixer so that the check isolates the comparison
    # of the two candidate distributions.
    bb, tt, nn, aa = 1, 1, 2, 3
    learner = _make_learner(n=nn, n_actions=aa, state_dim=4)
    mixer = learner.mixer
    avail_t = torch.ones(bb, tt, nn, aa, dtype=torch.bool)
    states = torch.randn(bb, tt, 4)
    mask_t = torch.ones(bb, tt)
    off_t = torch.zeros(bb, tt, nn, aa)
    off_t[0, 0, 0, 0] = 8.0
    off_t[0, 0, 1, 1] = 8.0
    on_t_same = off_t.clone()
    on_t_diff = torch.zeros(bb, tt, nn, aa)
    on_t_diff[0, 0, 0, 2] = 8.0
    on_t_diff[0, 0, 1, 2] = 8.0

    cand_same = build_team_candidates(
        off_t, on_t_same, avail_t, states, mixer, mixer, nn
    )
    cand_diff = build_team_candidates(
        off_t, on_t_diff, avail_t, states, mixer, mixer, nn
    )
    w_same = torch.ones(bb, tt)
    loss_same_t, _ = team_preference_loss(cand_same, w_same, mask_t, SHARP_TEMP)
    loss_diff_t, _ = team_preference_loss(cand_diff, w_same, mask_t, SHARP_TEMP)
    check(
        "team loss: zero when the two candidate distributions agree",
        abs(float(loss_same_t.detach())) < 1e-6,
        f"loss={float(loss_same_t.detach()):.3e}",
    )
    check(
        "team loss: larger when the two candidate distributions disagree",
        float(loss_diff_t.detach()) > float(loss_same_t.detach()),
        f"same={float(loss_same_t.detach()):.4f} "
        f"different={float(loss_diff_t.detach()):.4f}",
    )


# ----------------------------------------------------------------------
# 5. the team candidates carry multi-agent coordination
# ----------------------------------------------------------------------
def test_team_candidates_carry_coordination() -> None:
    b, t, n, a = 2, 3, 3, 4
    learner = _make_learner(n=n, n_actions=a, state_dim=5)
    avail = torch.ones(b, t, n, a, dtype=torch.bool)
    states = torch.randn(b, t, 5)
    off_q = torch.randn(b, t, n, a)
    on_q = torch.randn(b, t, n, a)
    cand = build_team_candidates(
        off_q, on_q, avail, states, learner.offline_mixer, learner.mixer, n
    )

    joints = cand.joint_actions  # [B, T, C, N]
    reference = joints[:, :, 0:1]  # the offline greedy joint action
    deviations = (joints != reference).sum(dim=-1)  # [B, T, C]
    valid = cand.valid
    multi = ((deviations >= 2) & valid).any(dim=-1)
    check(
        "team: the candidate set contains multi-agent coordination patterns",
        bool(multi.all()),
        f"max deviation over the valid candidates: "
        f"{int(deviations[valid].max()) if bool(valid.any()) else 0}",
    )

    # A joint action must not occupy two slots of the candidate set.
    duplicated = False
    for c in range(1, joints.shape[2]):
        same = (joints[:, :, c].unsqueeze(-2) == joints[:, :, :c]).all(dim=-1).any(-1)
        duplicated = duplicated or bool((same & cand.valid[:, :, c]).any())
    check(
        "team: the candidate set never holds the same joint action twice",
        not duplicated,
    )

    # When the online joint action equals the offline one it is dropped.
    on_same = off_q.clone()
    cand_same = build_team_candidates(
        off_q, on_same, avail, states, learner.offline_mixer, learner.mixer, n
    )
    n_with_dup = int(cand.valid.sum(dim=-1).max())
    n_without = int(cand_same.valid.sum(dim=-1).max())
    check(
        "team: the duplicated online joint action is dropped",
        n_without < n_with_dup,
        f"{n_with_dup} valid candidates with a different online action, "
        f"{n_without} without",
    )


# ----------------------------------------------------------------------
# 6. the teacher stays frozen through a real training step
# ----------------------------------------------------------------------
def test_teacher_is_frozen() -> None:
    b, t, n, obs_dim, state_dim, n_actions = 3, 5, 2, 4, 6, 3
    learner = _make_learner(
        n=n,
        n_actions=n_actions,
        obs_dim=obs_dim,
        state_dim=state_dim,
        seed=0,
    )
    before = [p.detach().clone() for p in learner.offline_q_network.parameters()]
    before_m = [p.detach().clone() for p in learner.offline_mixer.parameters()]

    online_batch = _synthetic_batch(b, t, n, obs_dim, state_dim, n_actions, 1)
    offline_batch = _synthetic_batch(b, t, n, obs_dim, state_dim, n_actions, 2)
    logs = learner.train_on_batch(online_batch, offline_batch=offline_batch)
    check(
        "train step: both distillation losses are reported",
        "dpd/loss_ind" in logs and "dpd/loss_team" in logs,
        f"ind={logs.get('dpd/loss_ind')} team={logs.get('dpd/loss_team')}",
    )
    check(
        "train step: the losses are finite",
        all(
            torch.isfinite(torch.tensor(v))
            for v in (logs["loss"], logs["dpd/loss_ind"], logs["dpd/loss_team"])
        ),
    )
    after = [p.detach().clone() for p in learner.offline_q_network.parameters()]
    after_m = [p.detach().clone() for p in learner.offline_mixer.parameters()]
    moved = max(
        float((x - y).abs().max()) for x, y in zip(before, after)
    )
    moved_m = max(
        float((x - y).abs().max()) for x, y in zip(before_m, after_m)
    )
    check(
        "train step: the frozen teacher did not move",
        moved == 0.0 and moved_m == 0.0,
        f"max_delta_q={moved} max_delta_mixer={moved_m}",
    )
    check(
        "train step: the teacher received no gradient",
        all(p.grad is None for p in learner.offline_q_network.parameters())
        and all(p.grad is None for p in learner.offline_mixer.parameters()),
    )
    check(
        "train step: the reported weights are inside [0, 1]",
        0.0 <= logs["dpd/w_ind_mean"] <= 1.0
        and 0.0 <= logs["dpd/w_team_mean"] <= 1.0,
        f"w_ind={logs['dpd/w_ind_mean']:.4f} w_team={logs['dpd/w_team_mean']:.4f}",
    )


# ----------------------------------------------------------------------
# 7. the distillation moves the online distribution towards the offline one
# ----------------------------------------------------------------------
def test_transfer_moves_online_distribution() -> None:
    b, t, n, obs_dim, state_dim, n_actions = 4, 6, 2, 4, 6, 3
    learner = _make_learner(
        n=n,
        n_actions=n_actions,
        obs_dim=obs_dim,
        state_dim=state_dim,
        seed=1,
        learning_rate=1e-2,
    )
    offline_batch = _synthetic_batch(b, t, n, obs_dim, state_dim, n_actions, 3)
    online_batch = _synthetic_batch(b, t, n, obs_dim, state_dim, n_actions, 4)

    def divergence() -> tuple[float, float]:
        with torch.no_grad():
            off_q = learner._teacher_unroll(offline_batch)[:, :-1]
            on_q = learner._forward_qs(offline_batch, target=False)[:, :-1]
        avail = offline_batch["avail_actions"][:, :-1]
        p_off, p_on = individual_distribution(
            off_q, on_q, avail, learner.distill_temp, learner.eps
        )
        kl = float(
            (
                p_off
                * (p_off.clamp(min=1e-12).log() - p_on.clamp(min=1e-12).log())
            )
            .sum(-1)
            .mean()
        )
        overlap = float(
            (p_off.clamp(min=1e-12).sqrt() * p_on.clamp(min=1e-12).sqrt())
            .sum(-1)
            .mean()
        )
        return kl, overlap

    kl_before, overlap_before = divergence()
    for _ in range(30):
        learner.train_on_batch(online_batch, offline_batch=offline_batch)
    kl_after, overlap_after = divergence()
    check(
        "transfer: the online distribution moves towards the offline one",
        kl_after < kl_before,
        f"KL {kl_before:.4f} -> {kl_after:.4f}",
    )
    check(
        "transfer: the overlap with the offline distribution grows",
        overlap_after > overlap_before,
        f"Bhattacharyya {overlap_before:.4f} -> {overlap_after:.4f}",
    )


def main() -> int:
    torch.manual_seed(0)
    test_weights_are_bounded_and_detached()
    test_confidence_follows_entropy()
    test_relevance_follows_agreement()
    test_kl_loss_follows_the_disagreement()
    test_team_candidates_carry_coordination()
    test_teacher_is_frozen()
    test_transfer_moves_online_distribution()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All DPD transfer checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
