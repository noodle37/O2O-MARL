# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""TD-lambda target construction (PyMARL-style, backward pass along time)."""

import torch


def td_step_mask_from_batch(batch, mask: torch.Tensor, term: torch.Tensor) -> torch.Tensor:
    """Mask used for the TD update only.

    ``filled`` stays the trajectory mask, so the CQL / behaviour-cloning / KL
    terms keep seeing every recorded step.  A step whose successor observation
    is missing from the data is dropped here, and only here: the offline vaults
    do not store the frame after the last action of a timed-out episode.
    """
    td_filled = batch.get("td_filled")
    if td_filled is None:
        return mask
    td_mask = td_filled[:, :-1].to(mask.dtype).clone()
    if td_mask.dim() == 2:
        td_mask = td_mask.unsqueeze(-1)
    td_mask[:, 1:] = td_mask[:, 1:] * (1.0 - term[:, :-1])
    return td_mask


def build_td_lambda_targets(
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    mask: torch.Tensor,
    target_qs: torch.Tensor,
    gamma: float,
    td_lambda: float,
    td_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute λ-returns from team rewards and bootstrapped target Q_tot.

    The last valid step of every row is handled on its own: the row's own last
    step, not the last column of the padded batch.  A row that ends in a true
    termination gets the last reward only; a row that ends in a timeout
    bootstraps from the observation stored in the column right after it.
    Columns beyond that step never contribute, so the target does not depend on
    how much padding follows it.

    ``td_mask`` is the mask used for the TD update.  It defaults to ``mask``;
    the offline loader passes a mask that drops the step whose successor
    observation is missing from the dataset.
    """
    eff = mask if td_mask is None else td_mask
    ret = target_qs.new_zeros(*target_qs.shape)
    valid = eff.reshape(eff.shape[0], -1) > 0.5
    n_cols = valid.shape[1]
    idx = torch.arange(n_cols, device=eff.device).unsqueeze(0).expand_as(valid)
    last = torch.where(valid, idx, torch.full_like(idx, -1)).max(dim=1)[0]
    for t in range(n_cols - 1, -1, -1):
        is_last = (last == t).view(-1, 1)
        recurse = td_lambda * gamma * ret[:, t + 1] + eff[:, t] * (
            rewards[:, t]
            + (1.0 - td_lambda) * gamma * target_qs[:, t + 1] * (1.0 - terminated[:, t])
        )
        final = rewards[:, t] + gamma * target_qs[:, t + 1] * (1.0 - terminated[:, t])
        ret[:, t] = torch.where(is_last, final, recurse)
    return ret[:, :-1]
