# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""CRP-QMIX: reuse weights for the individual and the team level.

The individual level mirrors the DSKT-QMIX design -- the offline margin says
how decisive the teacher's own action preference was, and the online policy's
probability of that action says whether it is still relevant -- so this module
re-implements it rather than importing it, keeping the algorithms independent.

The team level is where CRP differs.  It does not ask "which joint action did
the offline mixer prefer?" but "how much did each agent contribute to the
offline team value, and does the online team still assign the contributions
the same way?"  That is a *role profile*: a state-dependent split of the
team value across the agents.

The two questions answer different things, which is the point.  A joint
action ranking can be reconstructed from per-agent preferences under QMIX's
monotonicity, so ranking-based team transfer risks re-transferring what the
individual level already carries.  A contribution profile is not: it is
produced by the mixer and reflects the state-dependent structure of the team.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch

from qmix.candidates import (
    JointCandidates,
    greedy_per_agent_q,
    js_divergence,
    masked_argmax,
    masked_second_argmax,
    mix_agent_replacements,
    mix_chosen,
)

NEG_INF = -1e9


def _offline_greedy_and_margin(
    off_q: torch.Tensor, avail: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Offline greedy action, its Q value, and the margin over the runner-up."""
    a_off = masked_argmax(off_q, avail)
    q_at_off = greedy_per_agent_q(off_q, a_off)
    without = off_q.scatter(-1, a_off.unsqueeze(-1), NEG_INF).masked_fill(~avail, NEG_INF)
    q_second = without.max(dim=-1).values
    n_legal = avail.sum(dim=-1)
    margin = torch.where(
        n_legal > 1, q_at_off - q_second, torch.zeros_like(q_at_off)
    )
    return a_off, q_at_off, margin


def individual_selection(
    off_q: torch.Tensor,
    on_q: torch.Tensor,
    avail: torch.Tensor,
    conf_temp: float,
    behav_temp: float,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Individual reuse weight ``w_i = sg[C_i * R_i]``."""
    with torch.no_grad():
        a_off, _, margin = _offline_greedy_and_margin(off_q, avail)
        conf = torch.sigmoid(margin / max(float(conf_temp), 1e-6))
        logits = (on_q / max(float(behav_temp), 1e-6)).masked_fill(~avail, NEG_INF)
        log_pi = torch.log_softmax(logits, dim=-1)
        log_relev = torch.gather(log_pi, -1, a_off.unsqueeze(-1)).squeeze(-1)
        relev = torch.exp(log_relev)
        weight = (conf * relev).detach()
    return weight, {
        "conf": conf,
        "relev": relev,
        "margin": margin,
        "a_off": a_off,
    }


def contribution_profile(
    q: torch.Tensor,
    avail: torch.Tensor,
    states: torch.Tensor,
    mixer,
    eps: float,
    grad: bool,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Per-agent counterfactual contribution and its normalised profile.

    For every agent the runner-up legal action replaces its greedy action in
    the joint action, and the drop in the team value is that agent's
    contribution at this state.  QMIX's mixer is monotonic in every agent
    Q, so the drop is never negative.

    ``grad`` selects whether the team values keep their graph: the offline
    profile is a teacher answer and must not carry a gradient, the online one
    must.
    """
    a_greedy = masked_argmax(q, avail)
    a_second = masked_second_argmax(q, avail, a_greedy)
    ref_qs = greedy_per_agent_q(q, a_greedy)
    rep_qs = greedy_per_agent_q(q, a_second)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        q_tot_ref = mix_chosen(mixer, ref_qs, states)  # [B, T, 1]
        q_tot_cf = mix_agent_replacements(mixer, ref_qs, rep_qs, states)  # [B, T, N, 1]
        # The reference value is broadcast over the agents.
        drop = (q_tot_ref.unsqueeze(-1) - q_tot_cf).squeeze(-1)  # [B, T, N]
    profile = (drop + eps) / (drop + eps).sum(dim=-1, keepdim=True)
    return drop, profile, {
        "a_greedy": a_greedy,
        "a_second": a_second,
        "q_tot_ref": q_tot_ref,
        "q_tot_cf": q_tot_cf,
    }


def team_selection(
    drop_off: torch.Tensor,
    profile_off: torch.Tensor,
    profile_on: torch.Tensor,
    q_tot_off_ref: torch.Tensor,
    q_tot_off_cf: torch.Tensor,
    conf_temp: float,
    role_temp: float,
    eps: float,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Team reuse weight ``w_team = sg[C_team * exp(-D_role / T_r)]``.

    ``C_team`` asks how decisive the offline role structure was: the mean
    counterfactual contribution, normalised by how spread out the team values
    are over the candidate set.  ``exp(-D_role/T_r)`` asks whether that role
    structure still applies, measured by the Jensen-Shannon divergence
    between the offline and the online contribution profiles.

    Returns ``(w_team, stats)`` with the weight shaped [B, T].
    """
    with torch.no_grad():
        role_div = js_divergence(profile_off, profile_on, dim=-1)  # [B, T]
        # Spread of the offline team values over {a^off} U {a~_i^off}: a
        # contribution is meaningful only relative to how much the team value
        # moves at all.
        cand_q = torch.cat(
            [q_tot_off_ref, q_tot_off_cf.squeeze(-1)], dim=-1
        )  # [B, T, N+1]
        spread = cand_q.std(dim=-1)  # [B, T]
        mean_drop = drop_off.mean(dim=-1)  # [B, T]
        conf = torch.sigmoid(mean_drop / (max(float(conf_temp), 1e-6) * (spread + eps)))
        weight = (conf * torch.exp(-role_div / max(float(role_temp), 1e-6))).detach()
    return weight, {
        "conf": conf,
        "role_div": role_div,
        "mean_drop": mean_drop,
        "spread": spread,
    }
