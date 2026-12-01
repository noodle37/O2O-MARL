# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Dual-level knowledge selection: how much offline knowledge is still worth reusing.

Both levels answer the same question at different granularities -- "is this
offline knowledge still valid for the live policy?" -- and they answer it with
the same two ingredients:

* **confidence** -- is the offline knowledge itself decisive?  A margin that is
  large means the offline network had a clear preference, so its ranking is
  worth reading; a margin near zero means the preference was arbitrary and
  transferring it would transfer noise.
* **relevance** -- does the live policy still agree with it?  A Boltzmann
  policy over the online Qs gives the probability the online policy assigns
  to the offline choice.  As the online policy moves away, relevance drops
  and the offline knowledge is released.

The product is the reuse weight.  It is a plain product of two bounded terms,
so it needs no extra network, no gate parameter and no separate training
signal -- everything is read off the frozen teacher and the live network that
already exist.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch

from qmix.candidates import JointCandidates, masked_argmax

NEG_INF = -1e9


def _offline_greedy_and_margin(
    off_q: torch.Tensor, avail: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Offline greedy action, its Q value, and the margin over the runner-up.

    ``off_q``/``avail``: [B, T, N, A].  Returns ``(a_off, q_at_off, margin)``
    with shapes [B, T, N].  Where only one action is legal there is no
    preference to transfer, so the margin is defined as 0 (neutral
    confidence) instead of an arbitrary large number.
    """
    a_off = masked_argmax(off_q, avail)
    q_at_off = torch.gather(off_q, -1, a_off.unsqueeze(-1)).squeeze(-1)
    # Drop the greedy action, then take the best of what is left.
    without = off_q.scatter(-1, a_off.unsqueeze(-1), NEG_INF)
    without = without.masked_fill(~avail, NEG_INF)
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
    """Individual reuse weight ``w_i = sg[C_i * R_i]``.

    ``C_i`` is the offline confidence of agent ``i``'s own action preference,
    ``R_i`` is how much the live policy still likes that action.  The result
    is [B, T, N] and is fully detached: the selection never back-propagates
    into either network.
    """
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


def team_selection(
    cand: JointCandidates,
    on_q: torch.Tensor,
    avail: torch.Tensor,
    conf_temp: float,
    behav_temp: float,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Team reuse weight ``w_team = sg[C_team * R_team]``.

    The confidence side is a counterfactual margin measured by the *offline*
    mixer: how much the offline team value drops when a single agent deviates
    from the offline joint action.  A large drop means the offline joint
    action encodes a robust coordination preference; a small drop means the
    team value barely noticed the deviation, so there is little coordination
    knowledge to preserve.

    The relevance side is the geometric mean of the online policy's
    probability of each agent's offline choice, which under the agent-wise
    factorisation is the joint probability of the offline joint action raised
    to ``1/N``.

    Returns ``(w_team, stats)`` with the weight shaped [B, T].
    """
    with torch.no_grad():
        b, t, n, a_dim = avail.shape
        actions = torch.arange(a_dim, device=avail.device).view(1, 1, 1, -1)
        # The margin uses every legal deviation, including the ones that
        # happen to reproduce the online joint action: the question is how
        # sensitive the offline team value is to a deviation, not whether the
        # online policy agrees with it.
        deviation = avail & (actions != cand.a_off.unsqueeze(-1))
        cf_masked = cand.q_tot_off_cf.masked_fill(~deviation, NEG_INF)
        best_cf = cf_masked.max(dim=-1).values  # [B, T, N]
        has_cf = deviation.any(dim=-1)  # [B, T, N]
        margins = cand.q_tot_off_ref - best_cf
        margins = torch.where(has_cf, margins, torch.zeros_like(margins))
        n_valid = has_cf.sum(dim=-1).clamp(min=1)
        margin_team = (margins * has_cf).sum(dim=-1) / n_valid  # [B, T]
        conf = torch.sigmoid(margin_team / max(float(conf_temp), 1e-6))

        logits = (on_q / max(float(behav_temp), 1e-6)).masked_fill(~avail, NEG_INF)
        log_pi = torch.log_softmax(logits, dim=-1)
        log_relev = torch.gather(log_pi, -1, cand.a_off.unsqueeze(-1)).squeeze(-1)
        relev = torch.exp(log_relev.mean(dim=-1))  # [B, T]

        weight = (conf * relev).detach()
    return weight, {
        "conf": conf,
        "relev": relev,
        "margin": margin_team,
    }
