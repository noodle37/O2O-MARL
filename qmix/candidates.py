# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Joint-action candidate machinery shared by the transfer learners.

Pure mechanics only: masking, argmax, the runner-up action, counterfactual
joint actions, multi-agent coordination perturbations and batched mixer
queries.  No algorithm lives here -- the selection weights and the transfer
losses are defined by each algorithm package, which keeps the algorithms
independent of one another.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch

NEG_INF = -1e9


@dataclass
class JointCandidates:
    """A joint-action candidate set with its team values.

    Shapes are ``[B, T, ...]``.  ``q_tot_*_cf`` is indexed ``[B, T, N, A]``:
    the counterfactual that replaces agent ``i``'s action with action ``a``
    while every other agent keeps the reference action.
    """

    a_off: torch.Tensor
    a_on: torch.Tensor
    q_tot_off_ref: torch.Tensor
    q_tot_on_ref: torch.Tensor
    q_tot_off_cf: torch.Tensor
    q_tot_on_cf: torch.Tensor
    q_tot_off_on: torch.Tensor
    q_tot_on_on: torch.Tensor


def build_joint_candidates(
    off_q: torch.Tensor,
    on_q: torch.Tensor,
    avail: torch.Tensor,
    states: torch.Tensor,
    offline_mixer,
    online_mixer,
) -> JointCandidates:
    """Build the counterfactual candidate set from offline and online agent Qs.

    ``off_q``/``on_q``/``avail``: [B, T, N, A]; ``states``: [B, T, S].
    The offline mixer is used under ``no_grad`` because the offline network is
    the frozen teacher; the online mixer keeps the graph so a team preference
    loss can shape the live mixer.
    """
    a_off = masked_argmax(off_q, avail)
    a_on = masked_argmax(on_q, avail)

    ref_off_qs = greedy_per_agent_q(off_q, a_off)
    ref_on_qs = greedy_per_agent_q(on_q, a_off)
    with torch.no_grad():
        q_tot_off_ref = mix_chosen(offline_mixer, ref_off_qs, states)
        q_tot_off_on = mix_chosen(
            offline_mixer, greedy_per_agent_q(off_q, a_on), states
        )
        cf_off = mix_counterfactuals(offline_mixer, off_q, a_off, states)
    q_tot_on_ref = mix_chosen(online_mixer, ref_on_qs, states)
    q_tot_on_on = mix_chosen(online_mixer, greedy_per_agent_q(on_q, a_on), states)
    cf_on = mix_counterfactuals(online_mixer, on_q, a_off, states)
    return JointCandidates(
        a_off=a_off,
        a_on=a_on,
        q_tot_off_ref=q_tot_off_ref,
        q_tot_on_ref=q_tot_on_ref,
        q_tot_off_cf=cf_off,
        q_tot_on_cf=cf_on,
        q_tot_off_on=q_tot_off_on,
        q_tot_on_on=q_tot_on_on,
    )


def masked_argmax(q: torch.Tensor, avail: torch.Tensor) -> torch.Tensor:
    """argmax over legal actions. ``q``/``avail``: [B, T, N, A] -> [B, T, N]."""
    return q.masked_fill(~avail, NEG_INF).argmax(dim=-1)


def masked_second_argmax(
    q: torch.Tensor, avail: torch.Tensor, exclude: torch.Tensor
) -> torch.Tensor:
    """Best legal action other than ``exclude``. [B, T, N, A] + [B, T, N] -> [B, T, N]

    With a single legal action the result is not a legal action; callers must
    check the legal count before using it.
    """
    masked = q.masked_fill(~avail, NEG_INF)
    masked = masked.scatter(-1, exclude.unsqueeze(-1), NEG_INF)
    return masked.argmax(dim=-1)


def legal_count(avail: torch.Tensor) -> torch.Tensor:
    """Number of legal actions per agent. [B, T, N, A] -> [B, T, N]."""
    return avail.sum(dim=-1)


def greedy_per_agent_q(q: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Per-agent Q of the given actions. [B,T,N,A] + [B,T,N] -> [B,T,N]."""
    return torch.gather(q, -1, actions.unsqueeze(-1)).squeeze(-1)


def counterfactual_joint_qs(
    agent_qs: torch.Tensor, ref_actions: torch.Tensor
) -> torch.Tensor:
    """Per-agent Q vectors of the single-agent counterfactuals.

    ``out[b, t, i, a, j]`` is agent ``j``'s Q when agent ``i`` plays action
    ``a`` and every other agent plays its reference action.  Shape:
    [B, T, N, A, N].
    """
    b, t, n, a_dim = agent_qs.shape
    device = agent_qs.device
    base = greedy_per_agent_q(agent_qs, ref_actions)  # [B, T, N]
    base = base.unsqueeze(-1).unsqueeze(-1).expand(b, t, n, a_dim, n)
    slot = torch.arange(n, device=device).view(1, 1, 1, 1, n)
    changed = torch.arange(n, device=device).view(1, 1, n, 1, 1)
    replace = slot == changed  # [1, 1, N, A, N]
    values = agent_qs.unsqueeze(-1).expand(b, t, n, a_dim, n)
    return torch.where(replace, values, base)


def coordination_joint_actions(
    a_ref: torch.Tensor, a_second: torch.Tensor, n_cand: int
) -> torch.Tensor:
    """Multi-agent joint deviations of a reference joint action.

    Candidate ``k`` moves a rotating window of agents from their reference
    action to their runner-up action.  Unlike a single-agent counterfactual,
    several agents change at once, so the candidate encodes a *coordination*
    pattern rather than one agent's individual preference.

    The window is at least two agents wide whenever there are at least two
    agents: with a one-agent window the coordination candidates would be
    single-agent counterfactuals, which is exactly what the individual level
    already measures, and the team level would lose its independence.

    ``a_ref``/``a_second``: [B, T, N].  Returns [B, T, K, N].
    """
    b, t, n = a_ref.shape
    k = max(1, int(n_cand))
    device = a_ref.device
    idx = torch.arange(n, device=device)
    offsets = (idx.view(1, n) - torch.arange(k, device=device).view(k, 1)) % n
    window = min(n, max(2, (n + 1) // 2))
    in_window = offsets.view(k, 1, n) < window  # [K, 1, N]
    in_window = in_window.view(1, 1, k, n).expand(b, t, k, n)
    joint = torch.where(in_window, a_second.unsqueeze(-2), a_ref.unsqueeze(-2))
    return joint


def mix_joint_actions(
    mixer,
    agent_qs: torch.Tensor,
    joint_actions: torch.Tensor,
    states: torch.Tensor,
) -> torch.Tensor:
    """Q_tot of a set of joint actions. Returns [B, T, C, 1].

    ``agent_qs``: [B, T, N, A]; ``joint_actions``: [B, T, C, N];
    ``states``: [B, T, S].
    """
    b, t, c, n = joint_actions.shape
    a_dim = agent_qs.shape[-1]
    s_dim = states.shape[-1]
    expanded = agent_qs.unsqueeze(-3).expand(b, t, c, n, a_dim)
    qs = torch.gather(expanded, -1, joint_actions.unsqueeze(-1)).squeeze(-1)
    flat_qs = qs.reshape(-1, n)
    flat_states = (
        states[:, :, None, :].expand(b, t, c, s_dim).reshape(-1, 1, s_dim)
    )
    mixed = mixer(flat_qs, flat_states)  # [B*T*C, 1, 1]
    return mixed.reshape(b, t, c, 1)


def mix_chosen(mixer, agent_qs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
    """Q_tot of per-agent Q vectors. [B, T, N] + [B, T, S] -> [B, T, 1]."""
    return mixer(agent_qs, states)


def mix_counterfactuals(
    mixer, agent_qs: torch.Tensor, ref_actions: torch.Tensor, states: torch.Tensor
) -> torch.Tensor:
    """Q_tot of every single-agent counterfactual. Returns [B, T, N, A].

    ``agent_qs``: [B, T, N, A]; ``ref_actions``: [B, T, N]; ``states``: [B, T, S].
    """
    b, t, n, a_dim = agent_qs.shape
    s_dim = states.shape[-1]
    joint_qs = counterfactual_joint_qs(agent_qs, ref_actions)  # [B,T,N,A,N]
    flat_qs = joint_qs.reshape(-1, n)
    flat_states = (
        states[:, :, None, None, :]
        .expand(b, t, n, a_dim, s_dim)
        .reshape(-1, 1, s_dim)
    )
    mixed = mixer(flat_qs, flat_states)  # [K, 1, 1]
    return mixed.reshape(b, t, n, a_dim)


def mix_agent_replacements(
    mixer, ref_qs: torch.Tensor, replace_qs: torch.Tensor, states: torch.Tensor
) -> torch.Tensor:
    """Q_tot of N joint actions, one per agent, that agent replaced.

    ``ref_qs``: [B, T, N] the per-agent Q of the reference joint action;
    ``replace_qs``: [B, T, N] the per-agent Q when that agent plays its
    replacement action.  Returns [B, T, N, 1].
    """
    b, t, n = ref_qs.shape
    s_dim = states.shape[-1]
    device = ref_qs.device
    slot = torch.arange(n, device=device).view(1, 1, n, 1)
    agent = torch.arange(n, device=device).view(1, 1, 1, n)
    replace_mask = slot == agent  # [1, 1, N, N]
    base = ref_qs.unsqueeze(-2).expand(b, t, n, n)
    repl = replace_qs.unsqueeze(-1).expand(b, t, n, n)
    joint = torch.where(replace_mask, repl, base)
    flat_qs = joint.reshape(-1, n)
    flat_states = (
        states[:, :, None, :].expand(b, t, n, s_dim).reshape(-1, 1, s_dim)
    )
    mixed = mixer(flat_qs, flat_states)  # [B*T*N, 1, 1]
    return mixed.reshape(b, t, n, 1)


def normalized_entropy(probs: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """1 - H(p)/log(K), the inverse of the normalised entropy.

    ``probs`` is a probability vector; the result is 1 for a point mass and 0
    for the uniform distribution.  A single-element vector has no spread to
    measure, so the neutral value 0.5 is returned.
    """
    k = probs.shape[dim]
    if k <= 1:
        return torch.full_like(probs.select(dim, 0), 0.5)
    ent = -(probs.clamp(min=1e-12) * probs.clamp(min=1e-12).log()).sum(dim=dim)
    return 1.0 - ent / float(torch.log(torch.tensor(float(k))))


def bhattacharyya(p: torch.Tensor, q: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Bhattacharyya coefficient sum_a sqrt(p_a q_a), in [0, 1]."""
    return (p.clamp(min=0).sqrt() * q.clamp(min=0).sqrt()).sum(dim=dim)


def js_divergence(p: torch.Tensor, q: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Jensen-Shannon divergence, in [0, ln 2]."""
    m = 0.5 * (p + q)
    kl_pm = (p * (p.clamp(min=1e-12).log() - m.clamp(min=1e-12).log())).sum(dim=dim)
    kl_qm = (q * (q.clamp(min=1e-12).log() - m.clamp(min=1e-12).log())).sum(dim=dim)
    return 0.5 * kl_pm + 0.5 * kl_qm


def standardized_q(
    q: torch.Tensor, avail: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Zero-mean unit-variance Q over the legal actions, per agent.

    Without this the offline and the online networks contribute on different
    scales to a softmax, and the comparison between them would be dominated
    by whichever network happens to output larger numbers.

    The variance is floored *before* the square root.  An agent with fewer
    than two legal actions has a variance of exactly zero, and the
    derivative of ``sqrt`` at zero is infinite, so the backward pass would
    turn the (finite) forward value into a NaN gradient.  Such rows are
    common in SMAC -- a dead agent has no legal action at all -- and the NaN
    then spreads through the optimiser into every parameter.
    """
    masked = q.masked_fill(~avail, 0.0)
    count = avail.sum(dim=-1, keepdim=True).clamp(min=1).to(q.dtype)
    mean = masked.sum(dim=-1, keepdim=True) / count
    var = (((masked - mean) ** 2) * avail).sum(dim=-1, keepdim=True) / count
    std = (var.clamp(min=0) + eps * eps).sqrt()
    out = (q - mean) / (std + eps)
    return out.masked_fill(~avail, 0.0)


def top_two_margin(
    q: torch.Tensor, avail: torch.Tensor, a_top: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """(Q(top) - Q(runner-up)) / std over the legal actions. [B, T, N]

    The runner-up is the best legal action other than ``a_top``.
    """
    a_second = masked_second_argmax(q, avail, a_top)
    q_top = greedy_per_agent_q(q, a_top)
    q_second = greedy_per_agent_q(q, a_second)
    masked = q.masked_fill(~avail, 0.0)
    count = avail.sum(dim=-1, keepdim=True).clamp(min=1).to(q.dtype)
    mean = masked.sum(dim=-1, keepdim=True) / count
    var = (((masked - mean) ** 2) * avail).sum(dim=-1, keepdim=True) / count
    std = (var.clamp(min=0) + eps * eps).sqrt()
    return (q_top - q_second) / (std + eps)
