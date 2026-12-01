# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""DSKT-specific rules for the joint-action candidate set.

The mechanical parts (argmax, counterfactual Qs, mixer queries) live in
``qmix/candidates.py``.  What is left here is the rule DSKT-QMIX uses to pick
which candidates enter the team ranking loss: the online joint action must not
be counted twice, and it must be dropped when it coincides with the pivot.
"""

from __future__ import annotations

from typing import Tuple

import torch

from qmix.candidates import JointCandidates


def counterfactual_masks(
    cand: JointCandidates, avail: torch.Tensor, n_actions: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Which counterfactuals are usable, and which duplicate ``a^on``.

    Returns ``(usable, duplicated)``, both [B, T, N, A].  A counterfactual is
    usable when the action is legal and differs from that agent's offline
    greedy action.  It is *duplicated* when the resulting joint action is
    exactly ``a^on``; those rows are dropped from the candidate set so the
    online joint action is not counted twice.
    """
    device = avail.device
    actions = torch.arange(n_actions, device=device).view(1, 1, 1, -1)
    differs = actions != cand.a_off.unsqueeze(-1)  # [B, T, N, A]
    usable = avail & differs

    on_eq_off = cand.a_on == cand.a_off  # [B, T, N]
    n_match = on_eq_off.sum(dim=-1, keepdim=True)  # [B, T, 1]
    # "Every other agent already agrees with the offline joint action", so the
    # counterfactual that replaces agent i reproduces a^on exactly.
    others_match = (n_match - on_eq_off.long()) == (cand.a_off.shape[-1] - 1)
    same_action = actions == cand.a_on.unsqueeze(-1)  # [B, T, N, A]
    duplicated = same_action & others_match.unsqueeze(-1)
    return usable & ~duplicated, duplicated


def online_joint_is_reference(cand: JointCandidates) -> torch.Tensor:
    """True where ``a^on`` equals ``a^off``. [B, T]

    Such a state carries no information about a changed team preference, and
    including it would add a constant ranking penalty against an action that
    is already the pivot.
    """
    return (cand.a_on == cand.a_off).all(dim=-1)
