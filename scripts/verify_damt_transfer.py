#!/usr/bin/env python3
# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Numerical checks for the DAMT-QMIX transfer mechanism.

DAMT-QMIX rests on four claims that are cheap to state and easy to get
subtly wrong, so they are checked directly rather than through a training run:

  1. the two reuse weights are bounded, detached, and built from the two
     margins they are supposed to be built from: a wide offline gap and an
     online network that still endorses it give a high weight, a narrow
     offline gap or an online network that has moved on give a low one;
  2. the two levels measure different things -- the team level is measured
     through the mixer over a candidate set in which several agents deviate
     at once, so it is not a repeat of the individual level;
  3. the margin loss is a hinge on the *width* of the preference: it is
     small when the online gap already matches the offline gap, and the
     target it asks for is capped, so one extreme offline gap cannot demand
     an extreme online gap;
  4. the transfer really moves the online margin towards the offline one,
     and the frozen teacher neither moves nor receives a gradient.

Run:  python scripts/verify_damt_transfer.py
"""

from __future__ import annotations

import copy
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from damt.learner import DAMTLearner  # noqa: E402
from damt.selection import (  # noqa: E402
    individual_margins,
    individual_selection,
    team_candidates,
    team_selection,
)
from damt.transfer import individual_margin_loss, team_margin_loss  # noqa: E402

FAILURES = []


def check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


class SumMixer:
    """Additive team value: every agent's action moves the team value."""

    def __call__(self, agent_qs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        batch_size = agent_qs.shape[0]
        flat = agent_qs.reshape(-1, agent_qs.shape[-1])
        return flat.sum(dim=-1, keepdim=True).reshape(batch_size, -1, 1)


def _decisive_q(b: int, t: int, n: int, a: int, value: float) -> torch.Tensor:
    """Q with one clearly preferred action per agent."""
    q = torch.zeros(b, t, n, a)
    q[..., 0] = value
    return q


# ----------------------------------------------------------------------
# 1. the weights are bounded, detached and react to the two margins
# ----------------------------------------------------------------------
def test_weights_are_bounded_and_detached() -> None:
    b, t, n, a = 2, 3, 2, 4
    avail = torch.ones(b, t, n, a, dtype=torch.bool)
    off_q = _decisive_q(b, t, n, a, 5.0)
    on_q = off_q.clone()
    states = torch.zeros(b, t, 3)

    w_ind, ind_stats = individual_selection(off_q, on_q, avail, 1.0, 1.0)
    w_team, team_stats = team_selection(
        off_q, on_q, avail, states, SumMixer(), SumMixer(), 1.0, 1.0, n
    )
    check(
        "individual weight: bounded in [0, 1]",
        bool((w_ind >= 0.0).all() and (w_ind <= 1.0).all()),
        f"min={float(w_ind.min()):.4f} max={float(w_ind.max()):.4f}",
    )
    check(
        "team weight: bounded in [0, 1]",
        bool((w_team >= 0.0).all() and (w_team <= 1.0).all()),
        f"min={float(w_team.min()):.4f} max={float(w_team.max()):.4f}",
    )
    check(
        "the weights carry no gradient",
        not w_ind.requires_grad
        and not w_team.requires_grad
        and w_ind.grad_fn is None
        and w_team.grad_fn is None,
    )
    check(
        "the individual margin is reported on both sides",
        ind_stats["margin_off"].shape == (b, t, n)
        and ind_stats["margin_on"].shape == (b, t, n),
    )
    check(
        "the team margin is reported on both sides",
        team_stats["margin_off"].shape == (b, t)
        and team_stats["margin_on"].shape == (b, t),
    )


def test_offline_margin_drives_the_weight() -> None:
    """A wide offline gap is worth reusing; a narrow one is not."""
    b, t, n, a = 1, 1, 1, 3
    avail = torch.ones(b, t, n, a, dtype=torch.bool)
    states = torch.zeros(b, t, 2)

    decisive = _decisive_q(b, t, n, a, 5.0)  # top action far above the runner-up
    tied = torch.zeros(b, t, n, a)  # all actions equal: no preference at all
    near_tied = torch.zeros(b, t, n, a)
    near_tied[0, 0, 0, 0] = 1.0
    near_tied[0, 0, 0, 1] = 1.05  # the top two are practically equal

    w_decisive, stats_decisive = individual_selection(
        decisive, decisive.clone(), avail, 1.0, 1.0
    )
    w_tied, _ = individual_selection(tied, tied.clone(), avail, 1.0, 1.0)
    w_near, _ = individual_selection(near_tied, near_tied.clone(), avail, 1.0, 1.0)
    check(
        "individual: a wide offline margin gives a high weight",
        float(w_decisive[0, 0, 0]) > 0.7
        and float(w_decisive[0, 0, 0]) > 3.0 * float(w_tied[0, 0, 0]),
        f"w={float(w_decisive[0, 0, 0]):.4f} "
        f"m_off={float(stats_decisive['margin_off'][0, 0, 0]):.4f} "
        f"tied={float(w_tied[0, 0, 0]):.4f}",
    )
    check(
        "individual: a tied offline margin gives a low weight",
        float(w_tied[0, 0, 0]) < 0.3,
        f"w={float(w_tied[0, 0, 0]):.4f}",
    )
    check(
        "individual: a near-tied offline margin gives a lower weight than a wide one",
        float(w_near[0, 0, 0]) < float(w_decisive[0, 0, 0]),
        f"near={float(w_near[0, 0, 0]):.4f} decisive={float(w_decisive[0, 0, 0]):.4f}",
    )

    # The same story at the team level: the offline team value must lose
    # something when the joint action breaks.
    n_agents = 2
    off_dec = torch.zeros(b, t, n_agents, a)
    off_dec[0, 0, 0, 0] = 5.0
    off_dec[0, 0, 1, 1] = 4.0
    off_tied = torch.zeros(b, t, n_agents, a)
    w_team_dec, team_dec = team_selection(
        off_dec, off_dec.clone(), avail, states, SumMixer(), SumMixer(), 1.0, 1.0, 2
    )
    w_team_tied, team_tied = team_selection(
        off_tied, off_tied.clone(), avail, states, SumMixer(), SumMixer(), 1.0, 1.0, 2
    )
    check(
        "team: a wide offline team margin gives a high weight",
        float(w_team_dec[0, 0]) > 0.5,
        f"w={float(w_team_dec[0, 0]):.4f} "
        f"m_off={float(team_dec['margin_off'][0, 0]):.4f}",
    )
    check(
        "team: a tied offline team margin gives a low weight",
        float(w_team_tied[0, 0]) < 0.3,
        f"w={float(w_team_tied[0, 0]):.4f}",
    )


def test_online_margin_drives_the_weight() -> None:
    """An online network that no longer endorses the pair releases the weight."""
    b, t, n, a = 1, 1, 1, 3
    avail = torch.ones(b, t, n, a, dtype=torch.bool)
    states = torch.zeros(b, t, 2)

    off_q = _decisive_q(b, t, n, a, 5.0)
    on_same = off_q.clone()  # the online network still prefers the same action
    on_other = torch.zeros(b, t, n, a)
    on_other[0, 0, 0, 1] = 5.0  # the online network prefers the runner-up

    w_same, _ = individual_selection(off_q, on_same, avail, 1.0, 1.0)
    w_other, stats_other = individual_selection(off_q, on_other, avail, 1.0, 1.0)
    check(
        "individual: an online margin that matches the offline one keeps the weight",
        float(w_same[0, 0, 0]) > 0.7
        and float(w_same[0, 0, 0]) > 3.0 * float(w_other[0, 0, 0]),
        f"w={float(w_same[0, 0, 0]):.4f} rejected={float(w_other[0, 0, 0]):.4f}",
    )
    check(
        "individual: an online network that rejects the pair releases the weight",
        float(w_other[0, 0, 0]) < 0.1,
        f"w={float(w_other[0, 0, 0]):.4f} "
        f"m_on={float(stats_other['margin_on'][0, 0, 0]):.4f}",
    )

    n_agents = 2
    off_dec = torch.zeros(b, t, n_agents, a)
    off_dec[0, 0, 0, 0] = 5.0
    off_dec[0, 0, 1, 1] = 4.0
    on_same = off_dec.clone()
    on_swapped = torch.zeros(b, t, n_agents, a)
    on_swapped[0, 0, 0, 1] = 5.0
    on_swapped[0, 0, 1, 0] = 4.0
    w_team_same, _ = team_selection(
        off_dec, on_same, avail, states, SumMixer(), SumMixer(), 1.0, 1.0, 2
    )
    w_team_swapped, team_swapped = team_selection(
        off_dec, on_swapped, avail, states, SumMixer(), SumMixer(), 1.0, 1.0, 2
    )
    check(
        "team: an online team margin that matches the offline one keeps the weight",
        float(w_team_same[0, 0]) > 0.5,
        f"w={float(w_team_same[0, 0]):.4f}",
    )
    check(
        "team: an online team value that rejects the pair releases the weight",
        float(w_team_swapped[0, 0]) < float(w_team_same[0, 0]),
        f"swapped={float(w_team_swapped[0, 0]):.4f} "
        f"same={float(w_team_same[0, 0]):.4f} "
        f"m_on={float(team_swapped['margin_on'][0, 0]):.4f}",
    )


# ----------------------------------------------------------------------
# 2. the team level is a coordination level, not a repeat of the individual one
# ----------------------------------------------------------------------
def test_team_candidates_are_coordinations() -> None:
    b, t, n, a = 1, 1, 3, 3
    avail = torch.ones(b, t, n, a, dtype=torch.bool)
    off_q = torch.zeros(b, t, n, a)
    for i in range(n):
        off_q[0, 0, i, i] = 5.0
    on_q = off_q.clone()

    joint, valid, a_off, a_on = team_candidates(off_q, on_q, avail, n)
    check(
        "the candidate set holds the offline joint action, the online joint "
        "action and the coordination candidates",
        joint.shape == (b, t, 2 + n, n),
        f"shape={tuple(joint.shape)}",
    )
    check(
        "the online joint action is dropped when it equals the offline one",
        bool((a_on == a_off).all()) and not bool(valid[0, 0, 1]),
    )
    changed = [
        (joint[0, 0, k] != a_off[0, 0]).sum().item() for k in range(2, 2 + n)
    ]
    check(
        "every coordination candidate moves more than one agent",
        all(c > 1 for c in changed),
        f"agents changed per candidate: {changed}",
    )
    check(
        "the candidate set keeps at least one competitor",
        bool(valid[0, 0, 2:].any()),
    )


def test_margin_uses_the_same_action_pair() -> None:
    """The online margin must be measured on the offline action pair."""
    b, t, n, a = 1, 1, 1, 3
    avail = torch.ones(b, t, n, a, dtype=torch.bool)
    off_q = _decisive_q(b, t, n, a, 5.0)
    # The online network likes a *third* action best.  If the online margin
    # were measured on the online pair it would be large; measured on the
    # offline pair (action 0 against action 1) it is small.
    on_q = torch.zeros(b, t, n, a)
    on_q[0, 0, 0, 0] = 1.0
    on_q[0, 0, 0, 2] = 9.0

    a_top, a_second, m_off, m_on, valid = individual_margins(off_q, on_q, avail)
    check(
        "the action pair comes from the offline network",
        int(a_top[0, 0, 0]) == 0 and int(a_second[0, 0, 0]) == 1,
        f"a_top={int(a_top[0, 0, 0])} a_second={int(a_second[0, 0, 0])}",
    )
    std = float(on_q[0, 0, 0].std(unbiased=False))
    expected = float((on_q[0, 0, 0, 0] - on_q[0, 0, 0, 1]) / (std + 1e-6))
    online_pair = float(
        (on_q[0, 0, 0, 2] - on_q[0, 0, 0, 1]) / (std + 1e-6)
    )
    check(
        "the online margin is the gap on that very pair, not on the online pair",
        abs(float(m_on[0, 0, 0]) - expected) < 1e-4
        and abs(float(m_on[0, 0, 0]) - online_pair) > 1e-2,
        f"m_on={float(m_on[0, 0, 0]):.4f} pair_gap={expected:.4f} "
        f"online_pair_gap={online_pair:.4f}",
    )

    # An agent with a single legal action has no runner-up: its margin is
    # the neutral 0 and it is flagged as unusable.
    avail_single = torch.zeros(b, t, n, a, dtype=torch.bool)
    avail_single[..., 0] = True
    _, _, m_single, on_single, valid_single = individual_margins(
        off_q, on_q, avail_single
    )
    check(
        "an agent with a single legal action has no margin and is flagged",
        not bool(valid_single[0, 0, 0])
        and abs(float(m_single[0, 0, 0])) < 1e-8
        and abs(float(on_single[0, 0, 0])) < 1e-8,
        f"valid={bool(valid_single[0, 0, 0])} "
        f"m_off={float(m_single[0, 0, 0]):.4f} m_on={float(on_single[0, 0, 0]):.4f}",
    )


# ----------------------------------------------------------------------
# 3. the loss is a hinge on the width of the preference
# ----------------------------------------------------------------------
def test_margin_loss_is_smaller_when_the_target_is_met() -> None:
    b, t, n = 1, 1, 2
    mask = torch.ones(b, t)
    valid = torch.ones(b, t, n, dtype=torch.bool)
    weight = torch.ones(b, t, n)

    margin_off = torch.full((b, t, n), 2.0)
    met = torch.full((b, t, n), 2.0)
    unmet = torch.full((b, t, n), -2.0)
    loss_met, _ = individual_margin_loss(margin_off, met, weight, mask, valid, 1.0, 4.0)
    loss_unmet, _ = individual_margin_loss(
        margin_off, unmet, weight, mask, valid, 1.0, 4.0
    )
    check(
        "individual loss: smaller when the online margin already matches",
        float(loss_met) < float(loss_unmet),
        f"met={float(loss_met):.4f} unmet={float(loss_unmet):.4f}",
    )

    # The cap: an extreme offline margin asks for m_max, not for the extreme.
    huge_off = torch.full((b, t, n), 10.0)
    _, stats = individual_margin_loss(
        huge_off, torch.zeros(b, t, n), weight, mask, valid, 1.0, 4.0
    )
    check(
        "individual loss: the target is capped at m_max",
        bool(torch.allclose(stats["target"], torch.full((b, t, n), 4.0))),
        f"target={stats['target'].flatten().tolist()}",
    )

    # The team hinge behaves the same way.
    weight_team = torch.ones(b, t)
    valid_team = torch.ones(b, t, dtype=torch.bool)
    t_off = torch.full((b, t), 2.0)
    t_met, _ = team_margin_loss(
        t_off, torch.full((b, t), 2.0), weight_team, mask, valid_team, 1.0, 4.0
    )
    t_unmet, _ = team_margin_loss(
        t_off, torch.full((b, t), -2.0), weight_team, mask, valid_team, 1.0, 4.0
    )
    check(
        "team loss: smaller when the online team margin already matches",
        float(t_met) < float(t_unmet),
        f"met={float(t_met):.4f} unmet={float(t_unmet):.4f}",
    )
    check(
        "the losses are finite and non-negative",
        torch.isfinite(loss_met)
        and torch.isfinite(loss_unmet)
        and float(loss_met) >= 0.0
        and float(t_met) >= 0.0,
    )


def test_loss_gradient_pulls_the_margin_up() -> None:
    """One gradient step on the online margin must widen the gap."""
    b, t, n, a = 1, 1, 1, 3
    avail = torch.ones(b, t, n, a, dtype=torch.bool)
    off_q = _decisive_q(b, t, n, a, 5.0)
    on_q = torch.zeros(b, t, n, a)
    on_q[0, 0, 0, 0] = 0.5  # a gap that is too narrow
    on_q = on_q.clone().requires_grad_(True)

    w, stats = individual_selection(off_q, on_q, avail, 1.0, 1.0)
    loss, _ = individual_margin_loss(
        stats["margin_off"],
        stats["margin_on"],
        w,
        torch.ones(b, t),
        stats["valid"],
        1.0,
        4.0,
    )
    loss.backward()
    check(
        "the gradient reaches the online Q values",
        on_q.grad is not None and float(on_q.grad.abs().sum()) > 0.0,
        f"grad_sum={float(on_q.grad.abs().sum()):.6f}",
    )
    check(
        "the gradient raises the offline top action and lowers the runner-up",
        float(on_q.grad[0, 0, 0, 0]) < 0.0 and float(on_q.grad[0, 0, 0, 1]) > 0.0,
        f"grad_top={float(on_q.grad[0, 0, 0, 0]):.6f} "
        f"grad_runner_up={float(on_q.grad[0, 0, 0, 1]):.6f}",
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


def _make_learner(
    b: int,
    t: int,
    n: int,
    obs_dim: int,
    state_dim: int,
    n_actions: int,
    lr: float = 1e-3,
    flatten_online: float = 0.0,
) -> DAMTLearner:
    torch.manual_seed(0)
    learner = DAMTLearner(
        n_agents=n,
        n_actions=n_actions,
        obs_dim=obs_dim,
        state_dim=state_dim,
        learning_rate=lr,
        device="cpu",
    )
    # The teacher is a frozen copy of the initial online network.
    learner.offline_q_network = copy.deepcopy(learner.q_network)
    learner.offline_mixer = copy.deepcopy(learner.mixer)
    learner.offline_q_network.eval()
    learner.offline_mixer.eval()
    for p in list(learner.offline_q_network.parameters()) + list(
        learner.offline_mixer.parameters()
    ):
        p.requires_grad = False
    if flatten_online > 0.0:
        # Flatten the *online* network so that its margin is narrower than
        # the teacher's: the transfer then has something to close, and the
        # direction of the movement is unambiguous.
        generator = torch.Generator().manual_seed(7)
        with torch.no_grad():
            for p in learner.q_network.parameters():
                p.add_(torch.randn(p.shape, generator=generator) * flatten_online)
    return learner


def test_teacher_is_frozen() -> None:
    b, t, n, obs_dim, state_dim, n_actions = 3, 5, 2, 4, 6, 3
    learner = _make_learner(b, t, n, obs_dim, state_dim, n_actions)
    before = [p.detach().clone() for p in learner.offline_q_network.parameters()]

    online_batch = _synthetic_batch(b, t, n, obs_dim, state_dim, n_actions, 1)
    offline_batch = _synthetic_batch(b, t, n, obs_dim, state_dim, n_actions, 2)
    logs = learner.train_on_batch(online_batch, offline_batch=offline_batch)

    expected_keys = [
        "damt/loss_ind",
        "damt/loss_team",
        "damt/w_ind_mean",
        "damt/w_team_mean",
        "damt/margin_ind_off_mean",
        "damt/margin_ind_on_mean",
        "damt/margin_team_off_mean",
        "damt/margin_team_on_mean",
    ]
    check(
        "train step: every damt/ statistic is reported",
        all(k in logs for k in expected_keys),
        f"missing={[k for k in expected_keys if k not in logs]}",
    )
    check(
        "train step: every damt/ statistic is a plain float",
        all(
            isinstance(logs[k], float)
            for k in logs
            if k.startswith("damt/")
        ),
        f"types={ {k: type(logs[k]).__name__ for k in logs if k.startswith('damt/')} }",
    )
    check(
        "train step: the losses are finite",
        all(
            torch.isfinite(torch.tensor(logs[k]))
            for k in ("loss", "td_loss", "damt/loss_ind", "damt/loss_team")
        ),
        f"loss={logs['loss']:.4f} ind={logs['damt/loss_ind']:.4f} "
        f"team={logs['damt/loss_team']:.4f}",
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
# 5. the transfer moves the online margin towards the offline one
# ----------------------------------------------------------------------
def _mean_margins(learner: DAMTLearner, offline_batch: dict) -> tuple[float, float]:
    with torch.no_grad():
        off_q = learner._teacher_unroll(offline_batch)[:, :-1]
        on_q = learner._forward_qs(offline_batch, target=False)[:, :-1]
    avail = offline_batch["avail_actions"][:, :-1]
    _, _, m_off, m_on, valid = individual_margins(off_q, on_q, avail, learner.eps)
    sel = valid & (offline_batch["filled"][:, :-1].float().squeeze(-1) > 0.5).unsqueeze(-1)
    return float(m_off[sel].mean()), float(m_on[sel].mean())


def test_transfer_moves_the_online_margin() -> None:
    b, t, n, obs_dim, state_dim, n_actions = 4, 6, 2, 4, 6, 3
    # The online network is flattened so that its margin starts *below* the
    # teacher's: the transfer then has a gap to close and the direction of
    # the movement is unambiguous.
    learner = _make_learner(
        b, t, n, obs_dim, state_dim, n_actions, lr=1e-3, flatten_online=0.1
    )
    offline_batch = _synthetic_batch(b, t, n, obs_dim, state_dim, n_actions, 3)

    m_off_before, m_on_before = _mean_margins(learner, offline_batch)
    check(
        "transfer: the online margin starts below the offline one",
        m_on_before < m_off_before,
        f"m_on={m_on_before:.4f} m_off={m_off_before:.4f}",
    )

    # Transfer only: the TD loss is left out on purpose, so the check
    # measures the margin transfer and nothing else.
    loss_before, _ = learner._knowledge_transfer(offline_batch)
    learner.optimizer.zero_grad()
    loss_before.backward()
    learner.optimizer.step()

    m_off_after, m_on_after = _mean_margins(learner, offline_batch)
    check(
        "transfer: the online margin moves towards the offline margin",
        m_on_after > m_on_before and m_on_after - m_on_before > 0.0,
        f"m_on {m_on_before:.4f} -> {m_on_after:.4f} (offline {m_off_before:.4f})",
    )
    check(
        "transfer: the distance to the offline margin shrinks",
        abs(m_off_after - m_on_after) < abs(m_off_before - m_on_before),
        f"distance {abs(m_off_before - m_on_before):.4f} -> "
        f"{abs(m_off_after - m_on_after):.4f}",
    )

    # The hinge keeps working over several rounds: the margin keeps widening
    # and the transfer loss keeps falling.  The hinge is one-sided by
    # design (it asks for m_on >= m_off), so the margin may pass the offline
    # value instead of settling exactly on it.
    loss_after = None
    for _ in range(5):
        loss_after, _ = learner._knowledge_transfer(offline_batch)
        learner.optimizer.zero_grad()
        loss_after.backward()
        learner.optimizer.step()
    m_off_late, m_on_late = _mean_margins(learner, offline_batch)
    check(
        "transfer: the margin keeps widening over several rounds",
        m_on_late > m_on_after,
        f"m_on {m_on_after:.4f} -> {m_on_late:.4f}",
    )
    check(
        "transfer: the transfer loss falls as the hinge is satisfied",
        float(loss_after.detach()) < float(loss_before.detach()),
        f"loss {float(loss_before.detach()):.4f} -> {float(loss_after.detach()):.4f}",
    )


def main() -> int:
    torch.manual_seed(0)
    test_weights_are_bounded_and_detached()
    test_offline_margin_drives_the_weight()
    test_online_margin_drives_the_weight()
    test_team_candidates_are_coordinations()
    test_margin_uses_the_same_action_pair()
    test_margin_loss_is_smaller_when_the_target_is_met()
    test_loss_gradient_pulls_the_margin_up()
    test_teacher_is_frozen()
    test_transfer_moves_the_online_margin()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All DAMT transfer checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
