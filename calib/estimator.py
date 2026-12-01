"""The estimators of the calibrated team reuse experiment.

Module 1 -- calibration under a teammate condition
--------------------------------------------------
For a record taken at the decision point ``x = (t, s, h)`` with the teammates
playing ``nu_{-i}`` and the focal agent ``i`` playing branch ``Z``, the
frozen critic gives

    q_hat_z(x, a_{-i}) = E_{a_i ~ z} Q_hat(x, a_i, a_{-i})

for the two branches ``z`` in {p_i, mu_i}.  The critic is only a control
variate, never the estimand: the corrected value

    q_tilde_z = q_hat_z(x, a_{-i})
                + 1{Z = z} / e_Z * (G - Q_hat(x, a))

satisfies, for *any* critic,

    E[q_tilde_z] = E_{a_{-i}} E_{a_i ~ z}[ G ]

because the critic term of the branch expectation and the critic term of the
residual cancel exactly.  So the difference ``q_tilde_p - q_tilde_mu``
estimates the counterfactual team advantage

    D_i(x; nu_{-i}) = E_{a_{-i} ~ nu_{-i}} [ E_{a_i ~ p_i} Q^kappa - E_{a_i ~ mu_i} Q^kappa ]

even when the critic is biased.  What the critic contributes is the variance,
not the validity.

Module 2 -- the shared reuse weight
-----------------------------------
With the reuse weight defined as the probability that an agent reuses the
offline preference,

    m_i^lambda = (1 - lambda) mu_i + lambda p_i,   m^lambda = prod_i m_i^lambda

the team score of a fixed history is

    F_x(lambda) = E_{a ~ m^lambda} Q^kappa(x, a)

and its derivative is the sum of the per-agent marginal team gains,

    dF_x(lambda) / dlambda = sum_i D_i(x; m^lambda_{-i}).

The same intervention data estimates the score directly: when the sampled
teammate condition *is* ``m^lambda_{-i}``, then

    F_tilde_x(lambda) = (1 - lambda) q_tilde_mu + lambda q_tilde_p

is one unbiased estimate of ``F_x(lambda)``, because the teammates already
mix at ``lambda`` inside the observed joint action and the focal agent's own
mixing is integrated out analytically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from calib.intervention import InterventionRecord


@dataclass
class RecordEvaluation:
    """Corrected branch values of one intervention record."""

    index: int
    condition: str
    agent: int
    branch: str
    q_exec: float
    q_branch_p: float
    q_branch_mu: float
    q_tilde_p: float
    q_tilde_mu: float
    residual: float
    # Paired, same-history comparison of the two teammate conditions.
    q_p_online_team: float
    q_mu_online_team: float
    q_p_offline_team: float
    q_mu_offline_team: float


def _onehot(actions: np.ndarray, n_actions: int, device) -> torch.Tensor:
    index = torch.from_numpy(np.asarray(actions, dtype=np.int64)).to(device)
    return F.one_hot(index, n_actions).float().unsqueeze(0)


def _with_focal(
    joint: np.ndarray, focal: int, focal_action: int
) -> np.ndarray:
    out = np.array(joint, dtype=np.int64, copy=True)
    out[focal] = int(focal_action)
    return out


@torch.no_grad()
def evaluate_records(
    records: Sequence[InterventionRecord],
    critic,
    *,
    device=None,
    batch_size: int = 256,
) -> List[RecordEvaluation]:
    """Evaluate the critic and the corrected values for every record."""
    if not records:
        return []
    device = device if device is not None else critic.device
    n_actions = int(critic.n_actions)
    out: List[RecordEvaluation] = []

    for start in range(0, len(records), max(1, int(batch_size))):
        chunk = records[start : start + max(1, int(batch_size))]
        states = torch.from_numpy(
            np.stack([r.state for r in chunk])
        ).float().to(device)
        contexts = torch.from_numpy(
            np.stack([r.context for r in chunk])
        ).float().to(device)

        def value(joints: List[np.ndarray]) -> torch.Tensor:
            onehot = torch.cat(
                [_onehot(j, n_actions, device) for j in joints], dim=0
            )
            return critic(states, onehot, contexts if critic.context_dim else None)

        executed = [r.joint_action for r in chunk]
        focal_p = [
            _with_focal(r.joint_action, r.agent, int(r.offline_actions[r.agent]))
            for r in chunk
        ]
        focal_mu = [
            _with_focal(r.joint_action, r.agent, int(r.online_actions[r.agent]))
            for r in chunk
        ]
        online_team_p = [
            _with_focal(r.online_actions, r.agent, int(r.offline_actions[r.agent]))
            for r in chunk
        ]
        online_team_mu = [
            _with_focal(r.online_actions, r.agent, int(r.online_actions[r.agent]))
            for r in chunk
        ]
        offline_team_p = [
            _with_focal(r.offline_actions, r.agent, int(r.offline_actions[r.agent]))
            for r in chunk
        ]
        offline_team_mu = [
            _with_focal(r.offline_actions, r.agent, int(r.online_actions[r.agent]))
            for r in chunk
        ]

        q_exec = value(executed)
        q_p = value(focal_p)
        q_mu = value(focal_mu)
        q_p_on = value(online_team_p)
        q_mu_on = value(online_team_mu)
        q_p_off = value(offline_team_p)
        q_mu_off = value(offline_team_mu)

        for offset, record in enumerate(chunk):
            residual = float(record.ret) - float(q_exec[offset].item())
            e = float(record.e_branch)
            q_tilde_p = float(q_p[offset].item())
            q_tilde_mu = float(q_mu[offset].item())
            if record.branch == "p":
                q_tilde_p += residual / e
            elif record.branch == "mu":
                q_tilde_mu += residual / e
            else:
                raise ValueError(f"unknown branch {record.branch!r}")
            out.append(
                RecordEvaluation(
                    index=start + offset,
                    condition=record.condition,
                    agent=int(record.agent),
                    branch=record.branch,
                    q_exec=float(q_exec[offset].item()),
                    q_branch_p=float(q_p[offset].item()),
                    q_branch_mu=float(q_mu[offset].item()),
                    q_tilde_p=q_tilde_p,
                    q_tilde_mu=q_tilde_mu,
                    residual=residual,
                    q_p_online_team=float(q_p_on[offset].item()),
                    q_mu_online_team=float(q_mu_on[offset].item()),
                    q_p_offline_team=float(q_p_off[offset].item()),
                    q_mu_offline_team=float(q_mu_off[offset].item()),
                )
            )
    return out


# ----------------------------------------------------------------------
# aggregation helpers
# ----------------------------------------------------------------------
def _mean_se(values: Sequence[float]) -> Tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return float("nan"), float("nan")
    mean = float(array.mean())
    if array.size < 2:
        return mean, float("nan")
    return mean, float(array.std(ddof=1) / np.sqrt(array.size))


def _bootstrap_ci(
    values: Sequence[float],
    *,
    samples: int = 2000,
    rng: Optional[np.random.Generator] = None,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size < 2:
        return float("nan"), float("nan")
    rng = rng if rng is not None else np.random.default_rng(0)
    draws = np.empty(int(samples), dtype=np.float64)
    for i in range(int(samples)):
        picks = rng.integers(0, array.size, size=array.size)
        draws[i] = array[picks].mean()
    low, high = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)


def aggregate_by_condition(
    records: Sequence[InterventionRecord],
    evaluations: Sequence[RecordEvaluation],
    *,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Module 1: the corrected advantage per teammate condition and agent.

    For every condition the table holds three quantities:

    * ``d_critic``  -- the advantage the critic claims, ``q_hat_p - q_hat_mu``;
    * ``d_corrected`` -- the advantage the online return supports;
    * ``bias`` -- their difference, i.e. how much the critic misvalues the
      old preference under that teammate condition.
    """
    by_condition: Dict[str, List[int]] = {}
    for index, record in enumerate(records):
        by_condition.setdefault(record.condition, []).append(index)

    table: Dict[str, Any] = {}
    for condition, indices in sorted(by_condition.items()):
        d_critic = [
            evaluations[i].q_branch_p - evaluations[i].q_branch_mu for i in indices
        ]
        d_corrected = [
            evaluations[i].q_tilde_p - evaluations[i].q_tilde_mu for i in indices
        ]
        bias = [c - k for c, k in zip(d_corrected, d_critic)]
        critic_mean, critic_se = _mean_se(d_critic)
        corrected_mean, corrected_se = _mean_se(d_corrected)
        bias_mean, bias_se = _mean_se(bias)
        low, high = _bootstrap_ci(d_corrected, rng=rng)
        table[condition] = {
            "n": len(indices),
            "d_critic_mean": critic_mean,
            "d_critic_se": critic_se,
            "d_corrected_mean": corrected_mean,
            "d_corrected_se": corrected_se,
            "d_corrected_ci_low": low,
            "d_corrected_ci_high": high,
            "bias_mean": bias_mean,
            "bias_se": bias_se,
            "mean_residual": float(np.mean([evaluations[i].residual for i in indices])),
        }

    # The same table, split by the focal agent.
    per_agent: Dict[str, Any] = {}
    for condition, indices in sorted(by_condition.items()):
        agents = sorted({int(records[i].agent) for i in indices})
        per_agent[condition] = {}
        for agent in agents:
            picked = [i for i in indices if int(records[i].agent) == agent]
            d_critic = [
                evaluations[i].q_branch_p - evaluations[i].q_branch_mu for i in picked
            ]
            d_corrected = [
                evaluations[i].q_tilde_p - evaluations[i].q_tilde_mu for i in picked
            ]
            critic_mean, critic_se = _mean_se(d_critic)
            corrected_mean, corrected_se = _mean_se(d_corrected)
            per_agent[condition][str(agent)] = {
                "n": len(picked),
                "d_critic_mean": critic_mean,
                "d_critic_se": critic_se,
                "d_corrected_mean": corrected_mean,
                "d_corrected_se": corrected_se,
                "bias_mean": corrected_mean - critic_mean,
            }
    return {"by_condition": table, "by_condition_agent": per_agent}


def teammate_effect(
    records: Sequence[InterventionRecord],
    evaluations: Sequence[RecordEvaluation],
) -> Dict[str, Any]:
    """Paired, same-history comparison of the two teammate conditions.

    The critic is evaluated at the *same* history under the current team and
    under the offline team, so the difference isolates the effect of the
    teammates on the ranking of the old preference without any difference in
    where the episode was.
    """
    current = [
        e.q_p_online_team - e.q_mu_online_team for e in evaluations
    ]
    offline = [
        e.q_p_offline_team - e.q_mu_offline_team for e in evaluations
    ]
    flips = [
        1.0 if (c > 0) != (o > 0) else 0.0 for c, o in zip(current, offline)
    ]
    current_mean, current_se = _mean_se(current)
    offline_mean, offline_se = _mean_se(offline)
    shift_mean, shift_se = _mean_se([o - c for c, o in zip(current, offline)])
    return {
        "n": len(evaluations),
        "advantage_current_team_mean": current_mean,
        "advantage_current_team_se": current_se,
        "advantage_offline_team_mean": offline_mean,
        "advantage_offline_team_se": offline_se,
        "teammate_shift_mean": shift_mean,
        "teammate_shift_se": shift_se,
        "ranking_flip_rate": float(np.mean(flips)) if flips else float("nan"),
    }


# ----------------------------------------------------------------------
# Module 2: the shared reuse weight
# ----------------------------------------------------------------------
def team_score_curve(
    records: Sequence[InterventionRecord],
    evaluations: Sequence[RecordEvaluation],
    lambdas: Sequence[float],
    *,
    condition_map: Optional[Dict[float, str]] = None,
    mixed_prefix: str = "mixed@",
    rng: Optional[np.random.Generator] = None,
) -> List[Dict[str, Any]]:
    """Module 2: the team score ``F(lambda)`` from the same intervention data.

    A candidate weight ``lambda`` is read off the records whose teammate
    condition is the mixture ``m^lambda_{-i}``.  For those records

        F_tilde(lambda) = (1 - lambda) q_tilde_mu + lambda q_tilde_p

    is an unbiased estimate of the team score of the whole team under
    ``m^lambda``: the teammates mix inside the observed joint action and the
    focal agent's own mixing is integrated out analytically.

    ``condition_map`` maps a weight to the condition that realises it; the
    pure weights are served by the pure conditions (``0`` by the current
    team, ``1`` by the frozen offline team) so that no condition is
    collected twice.
    """
    curve: List[Dict[str, Any]] = []
    for lam in lambdas:
        lam = float(lam)
        if condition_map is not None and lam in condition_map:
            condition = condition_map[lam]
        else:
            condition = f"{mixed_prefix}{lam:g}"
        picked = [
            index
            for index, record in enumerate(records)
            if record.condition == condition
        ]
        if not picked:
            curve.append(
                {
                    "lambda": lam,
                    "condition": condition,
                    "n": 0,
                    "team_score_mean": float("nan"),
                    "team_score_se": float("nan"),
                    "team_score_ci_low": float("nan"),
                    "team_score_ci_high": float("nan"),
                    "d_score_dlambda": float("nan"),
                    "single_agent_slope": float("nan"),
                }
            )
            continue
        values = [
            (1.0 - lam) * evaluations[i].q_tilde_mu + lam * evaluations[i].q_tilde_p
            for i in picked
        ]
        single = [
            evaluations[i].q_tilde_p - evaluations[i].q_tilde_mu for i in picked
        ]
        mean, se = _mean_se(values)
        low, high = _bootstrap_ci(values, rng=rng)
        single_mean, _ = _mean_se(single)
        curve.append(
            {
                "lambda": lam,
                "condition": condition,
                "n": len(picked),
                "team_score_mean": mean,
                "team_score_se": se,
                "team_score_ci_low": low,
                "team_score_ci_high": high,
                "single_agent_slope": single_mean,
            }
        )

    # The empirical derivative of the score, to be compared with the summed
    # per-agent marginal gains sum_i D_i(x; m^lambda_{-i}).
    for position, row in enumerate(curve):
        if position == 0:
            row["d_score_dlambda"] = float("nan")
        else:
            previous = curve[position - 1]
            delta = row["lambda"] - previous["lambda"]
            row["d_score_dlambda"] = (
                (row["team_score_mean"] - previous["team_score_mean"]) / delta
                if delta > 0
                else float("nan")
            )
    return curve


def select_reuse_weight(curve: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pick the weight with the best team score."""
    usable = [row for row in curve if np.isfinite(row.get("team_score_mean", float("nan")))]
    if not usable:
        return {"lambda_star": float("nan"), "reason": "no usable team score"}
    best = max(usable, key=lambda row: row["team_score_mean"])
    return {
        "lambda_star": float(best["lambda"]),
        "team_score_mean": float(best["team_score_mean"]),
        "condition": best["condition"],
        "reason": "argmax of the team score F(lambda)",
    }
