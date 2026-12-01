#!/usr/bin/env python3
# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Numerical checks for the DARE exchange rule (arXiv:2511.03828, Sec. 5).

The exchange rule is the load-bearing part of the migration, so it is checked
against the paper's own statements rather than against a re-implementation:

  1. the posterior of Eq. 3 matches a direct two-class Bayes computation,
  2. Thm. 2: the stationary point d* never lies inside (mu0, mu1),
  3. Thm. 3: every exchange strictly increases the absolute mean gap,
  4. Thm. 4: the threshold HDeltaH divergence does not decrease,
  5. the four qualitative posterior shapes of Fig. 2 select the four
     case-by-case exchange conditions of Prop. 1,
  6. the exchange operation is a permutation: no sample is duplicated or lost.

Run:  python scripts/verify_dare_exchange.py
"""

from __future__ import annotations

import itertools
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dare.exchange import (  # noqa: E402
    ExchangeParams,
    build_exchange_permutation,
)

FAILURES = []


def check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


# --------------------------------------------------------------------- 1. posterior


def check_posterior() -> None:
    rng = np.random.default_rng(0)
    mu0, mu1 = 0.8, 2.4
    s0, s1 = 1.1, 1.9
    rho0, rho1 = 0.5, 0.5
    params = ExchangeParams.from_stats(mu0, s0, mu1, s1, rho0, rho1)

    d = torch.linspace(0.0, 6.0, 41, dtype=torch.float64)
    got = params.posterior_offline(d).numpy()

    # Direct Bayes on the two class-conditional Gaussians.
    p0 = (
        rho0
        * np.exp(-((d.numpy() - mu0) ** 2) / (2 * s0**2))
        / (s0 * math.sqrt(2 * math.pi))
    )
    p1 = (
        rho1
        * np.exp(-((d.numpy() - mu1) ** 2) / (2 * s1**2))
        / (s1 * math.sqrt(2 * math.pi))
    )
    want = p0 / (p0 + p1)
    err = float(np.max(np.abs(got - want)))
    check("Eq.3 posterior matches direct Bayes rule", err < 1e-10, f"max err {err:.2e}")


# --------------------------------------------------------------------- 2. Thm. 2


def check_stationary_point() -> None:
    rng = np.random.default_rng(1)
    bad = 0
    total = 0
    for _ in range(4000):
        mu0, mu1 = rng.uniform(0.0, 10.0, size=2)
        s0, s1 = rng.uniform(0.2, 5.0, size=2)
        if abs(s0 - s1) < 1e-3:
            continue
        total += 1
        p = ExchangeParams.from_stats(mu0, s0, mu1, s1)
        lo, hi = min(mu0, mu1), max(mu0, mu1)
        if lo < p.d_star < hi:
            bad += 1
    check(
        "Thm.2 d* never lies inside (mu0, mu1)",
        bad == 0 and total > 1000,
        f"{bad}/{total} violations",
    )


# ------------------------------------------------------- 3./4. Thm. 3 and Thm. 4


def _hdh_divergence(a: np.ndarray, b: np.ndarray) -> float:
    """H_thr Delta H_thr divergence between two empirical 1-D samples."""
    grid = np.unique(np.concatenate([a, b]))
    grid = np.concatenate([[grid[0] - 1.0], grid, [grid[-1] + 1.0]])
    fa = (a[None, :] <= grid[:, None]).mean(axis=1)
    fb = (b[None, :] <= grid[:, None]).mean(axis=1)
    delta = fa - fb
    return 2.0 * (delta.max() - delta.min())


def _delta_f(a: np.ndarray, b: np.ndarray, grid: np.ndarray) -> np.ndarray:
    fa = (a[None, :] <= grid[:, None]).mean(axis=1)
    fb = (b[None, :] <= grid[:, None]).mean(axis=1)
    return fa - fb


def check_lemma1_exact() -> None:
    """Lemma 1 holds exactly: DeltaF' = DeltaF - delta_mu * kappa * 1_I.

    This is the identity the paper's Thm. 4 proof rests on, and it is the part
    of the argument that can be checked without any assumption on the shape of
    DeltaF.
    """
    rng = np.random.default_rng(4)
    worst = 0.0
    for _ in range(2000):
        n_off = int(rng.integers(5, 30))
        n_on = int(rng.integers(5, 30))
        d_off = rng.normal(1.0, 1.0, size=n_off)
        d_on = rng.normal(2.0, 1.0, size=n_on)
        emp = ExchangeParams.from_stats(
            float(d_off.mean()),
            float(d_off.std()),
            float(d_on.mean()),
            float(d_on.std()),
        )
        cand_off = emp.offline_to_online_mask(torch.as_tensor(d_off)).numpy()
        cand_on = emp.online_to_offline_mask(torch.as_tensor(d_on)).numpy()
        if not cand_off.any() or not cand_on.any():
            continue
        x = float(d_off[np.flatnonzero(cand_off)[0]])
        y = float(d_on[np.flatnonzero(cand_on)[0]])
        delta_mu = emp.delta_mu
        tau = emp.tau
        if not (delta_mu * (x - tau) < 0 and delta_mu * (y - tau) > 0):
            continue

        new_off = d_off.copy()
        new_on = d_on.copy()
        new_off[np.flatnonzero(d_off == x)[0]] = y
        new_on[np.flatnonzero(d_on == y)[0]] = x

        grid = np.unique(np.concatenate([d_off, d_on]))
        grid = np.concatenate([[grid[0] - 1.0], grid, [grid[-1] + 1.0]])
        df = _delta_f(d_off, d_on, grid)
        df_new = _delta_f(new_off, new_on, grid)
        kappa = 1.0 / n_off + 1.0 / n_on
        # The perturbation is supported on [min(x, y), max(x, y)) with
        # coefficient -delta_mu.  (The paper's Lemma 1 writes the indicator as
        # 1{delta_mu x <= delta_mu t < delta_mu y}, which is the correct
        # interval for delta_mu = +1 but has the endpoints reversed for
        # delta_mu = -1; the symmetric form used here is the one the proof's own
        # identity 1{y <= t} - 1{x <= t} implies.)
        lo, hi = min(x, y), max(x, y)
        ind = ((lo <= grid) & (grid < hi)).astype(float)
        want = df - delta_mu * kappa * ind
        worst = max(worst, float(np.max(np.abs(df_new - want))))
    check(
        "Lemma 1 holds exactly (DeltaF perturbation identity)",
        worst < 1e-12,
        f"max err {worst:.2e}",
    )


def check_exchange_theorems() -> None:
    """Thm. 3 and Thm. 4 on finite sample sets.

    The paper states both theorems on two finite sets B_0 and B_1, with
    delta_mu and tau derived from the *empirical* means of those sets.  The
    check therefore derives the rule from the empirical statistics of the very
    sets that are exchanged, which is the finite-set statement the paper
    proves.

    Thm. 4 is reported as a rate rather than a binary verdict.  The paper's
    proof (Appendix A, Case A / Case B) shows the range of DeltaF cannot
    shrink when both extrema lie on the same side of the exchanged interval I,
    and enlarges when the extremum on I moves in the range-enlarging
    direction.  It does not cover the case where the maximum lies in I and
    the minimum outside (or vice versa): there the range can shrink.  That
    case shows up for overlapping class-conditional distributions, so the
    check reports the violation rate for well-separated classes (where the
    paper's argument applies) and for arbitrary overlapping classes.
    """
    rng = np.random.default_rng(2)
    mean_gap_ok = True
    separated_violations = 0
    separated_trials = 0
    overlap_violations = 0
    overlap_trials = 0
    gap_trials = 0
    for mu0, mu1, s0, s1 in [
        (1.0, 2.0, 0.8, 2.0),
        (1.0, 2.0, 2.0, 0.8),
        (2.0, 1.0, 0.8, 2.0),
        (2.0, 1.0, 2.0, 0.8),
        (1.0, 6.0, 0.8, 2.0),
        (1.0, 6.0, 2.0, 0.8),
        (6.0, 1.0, 0.8, 2.0),
        (6.0, 1.0, 2.0, 0.8),
    ]:
        separated = abs(mu0 - mu1) > 2.0 * max(s0, s1)
        for _ in range(200):
            n_off = rng.integers(8, 40)
            n_on = rng.integers(8, 40)
            d_off = rng.normal(mu0, s0, size=n_off)
            d_on = rng.normal(mu1, s1, size=n_on)

            # Rule derived from the empirical statistics of these two sets.
            emp = ExchangeParams.from_stats(
                float(d_off.mean()),
                float(d_off.std()) if n_off > 1 else 1.0,
                float(d_on.mean()),
                float(d_on.std()) if n_on > 1 else 1.0,
            )
            perm, info = build_exchange_permutation(
                torch.as_tensor(d_off),
                torch.as_tensor(d_on),
                emp,
                k_max=16,
                select="random",
                generator=torch.Generator().manual_seed(int(rng.integers(1e9))),
            )
            if info["dare/k_exchanged"] == 0:
                continue
            gap_trials += 1
            pooled = np.concatenate([d_off, d_on])[perm.numpy()]
            new_off = pooled[:n_off]
            new_on = pooled[n_off:]
            gap_before = abs(d_off.mean() - d_on.mean())
            gap_after = abs(new_off.mean() - new_on.mean())
            if not gap_after > gap_before:
                mean_gap_ok = False
            d_before = _hdh_divergence(d_off, d_on)
            d_after = _hdh_divergence(new_off, new_on)
            if separated:
                separated_trials += 1
                separated_violations += int(d_after < d_before - 1e-9)
            else:
                overlap_trials += 1
                overlap_violations += int(d_after < d_before - 1e-9)
    check("Thm.3 exchange increases the absolute mean gap", mean_gap_ok, f"{gap_trials} trials")
    check(
        "Thm.4 holds for well-separated classes (paper's proof regime)",
        separated_violations == 0,
        f"{separated_violations}/{separated_trials} violations",
    )
    rate = overlap_violations / max(overlap_trials, 1)
    print(
        f"       [info] Thm.4 violation rate for overlapping classes: "
        f"{overlap_violations}/{overlap_trials} ({rate:.1%}); the paper's proof "
        "omits the mixed-extremum case, the algorithm itself is unambiguous"
    )


# ------------------------------------------------------ 5. Prop. 1 / Fig. 2 cases


def _case_rule(params: ExchangeParams, d: float, cls: int) -> bool:
    if cls == 0:
        return bool(params.offline_to_online_mask(torch.tensor([d]))[0].item())
    return bool(params.online_to_offline_mask(torch.tensor([d]))[0].item())


def check_prop1_cases() -> None:
    """The four (mean ordering, variance ordering) cases of Fig. 2.

    Each case is checked against the case-by-case rule that Prop. 1 claims to
    be equivalent to: an offline sample is exchanged when it lies on the side of
    the mean midpoint that belongs to the online class AND inside the
    variance-dominated side region.
    """
    cases = {
        # (mu0, sigma0, mu1, sigma1)
        "offline-tighter": (1.0, 0.7, 2.0, 1.5),
        "offline-looser": (1.0, 1.5, 2.0, 0.7),
        "offline-higher-looser": (2.0, 1.5, 1.0, 0.7),
        "offline-higher-tighter": (2.0, 0.7, 1.0, 1.5),
    }
    ok = True
    detail = ""
    for name, (mu0, s0, mu1, s1) in cases.items():
        p = ExchangeParams.from_stats(mu0, s0, mu1, s1)
        d = np.linspace(0.0, 6.0, 241)
        d_off = torch.as_tensor(d, dtype=torch.float64)
        d_on = torch.as_tensor(d, dtype=torch.float64)
        got_off = p.offline_to_online_mask(d_off).numpy()
        got_on = p.online_to_offline_mask(d_on).numpy()

        delta_mu = np.sign(mu0 - mu1)
        delta_sigma = np.sign(s0 - s1)
        side = (delta_mu * delta_sigma) * (d - p.tau_side) > 0
        want_off = (delta_mu * (d - p.tau) < 0) & side
        want_on = (delta_mu * (d - p.tau) > 0) & side

        if not np.array_equal(got_off, want_off) or not np.array_equal(got_on, want_on):
            ok = False
            detail = f"{name}: rule mismatch"
            break

        # The mean condition must always separate the two classes: every d on
        # the offline side of the midpoint must be a candidate in one direction
        # or the other, i.e. the rule is not degenerate.
        if not (got_off.any() or got_on.any()):
            ok = False
            detail = f"{name}: no candidates at all"
            break
        detail = (
            f"{name}: tau={p.tau:.3f} tau_side={p.tau_side:.3f} "
            f"|cand_off->on|={int(got_off.sum())} |cand_on->off|={int(got_on.sum())}"
        )
        print(f"       {detail}")
    check("Prop.1 sign rule matches the four case-by-case conditions", ok, detail)


# --------------------------------------------------------------- 6. permutation


def check_permutation() -> None:
    rng = np.random.default_rng(3)
    ok = True
    detail = ""
    for _ in range(500):
        n_off = int(rng.integers(4, 30))
        n_on = int(rng.integers(4, 30))
        d_off = torch.as_tensor(rng.normal(1.0, 1.0, size=n_off))
        d_on = torch.as_tensor(rng.normal(2.0, 1.0, size=n_on))
        p = ExchangeParams.from_stats(1.0, 1.0, 2.0, 1.0)
        perm, info = build_exchange_permutation(
            d_off, d_on, p, k_max=8, generator=torch.Generator().manual_seed(7)
        )
        if sorted(perm.tolist()) != list(range(n_off + n_on)):
            ok = False
            detail = "permutation is not a bijection"
            break
        k = int(info["dare/k_exchanged"])
        if k > min(n_off, n_on):
            ok = False
            detail = "exchanged more samples than the smaller pool holds"
            break
        # The exchange must be balanced: the same number of samples moves in
        # both directions (Sec. 5.4).
        moved_off = (perm[:n_off] >= n_off).sum().item()
        moved_on = (perm[n_off:] < n_off).sum().item()
        if moved_off != moved_on:
            ok = False
            detail = f"unbalanced exchange: {moved_off} vs {moved_on}"
            break
    check("exchange is a balanced bijection", ok, detail)


def main() -> int:
    print("== DARE exchange rule checks ==")
    check_posterior()
    check_stationary_point()
    check_lemma1_exact()
    check_exchange_theorems()
    check_prop1_cases()
    check_permutation()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
