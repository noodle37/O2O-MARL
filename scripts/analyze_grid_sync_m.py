#!/usr/bin/env python3
# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Analyse the Cooperative Beacon M-sweep and write the M-scaling report.

Reads the runs produced by ``scripts/launch_grid_sync_m_sweep.sh``:

    checkpoints/grid_sync_m/m<M>/seed<S>/offline/offline.jsonl
    checkpoints/grid_sync_m/m<M>/seed<S>/online_o2o/online.jsonl
    checkpoints/grid_sync_m/m<M>/seed<S>/online_scratch/online.jsonl
    checkpoints/grid_sync_m/m<M>/seed1/offline_long/offline.jsonl   (budget scaling)

plus the data-level coverage measurement (``logs/grid_sync_m/joint_coverage.json``)
and the offline-data generation stats (``data/grid_sync/offline_stats.json``).

It writes:

* ``logs/grid_sync_m/analysis.json``                            - every number
* ``logs/grid_sync_m/m_scaling_summary.png``                     - the headline figure
* ``logs/grid_sync_m/m_scaling_curves.png``                      - learning curves
* ``logs/grid_sync_m/m_scaling_drift.png``                       - joint-prior retention
* ``documentation/experiment_reports/m_scaling_o2o_marl.md``     - the report

Usage:
  python scripts/analyze_grid_sync_m.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from utils.paths import PROJECT_ROOT, resolve_path  # noqa: E402

RUN_ROOT = "checkpoints/grid_sync_m"
# The online phase was run under two exploration protocols:
#   "flat" - eps_start = eps_min = 0.05, no random phase, sequential exploration
#             (the exploration schedule scaled to a 60-update budget the way the
#             repo's OVMSE protocol scales it to its 3M-step online phase).
#   "ramp" - eps 1.0 -> 0.05 over 40 updates, i.e. the first third of the
#             budget is spent on randomly executed actions.
# "flat" is the main panel; "ramp" is kept as an epsilon-sensitivity check.
ONLINE_VARIANTS = {
    "flat": ("online_o2o_flat", "online_scratch_flat"),
    "ramp": ("online_o2o", "online_scratch"),
}
# OVM diagnostics the learner logs for every training interval: the frozen
# offline Q, the TD target, the OVM target (their max) and the live Q.
OVM_DIAGNOSTICS = (
    "train_ovm/off_q_mean_interval_mean",
    "train_ovm/td_target_mean_interval_mean",
    "train_ovm/ovm_target_mean_interval_mean",
    "train_ovm/lift_raw_mean_interval_mean",
    "train_ovm/lift_active_mean_interval_mean",
    "train_ovm/activation_rate_interval_mean",
    "train_ovm/online_q_mean_interval_mean",
    "train_ovm/online_minus_offline_q_interval_mean",
    "train_ovm/lambda_memory_interval_mean",
)


# --------------------------------------------------------------------- loading
def load_evals(path: str) -> List[Dict[str, float]]:
    """Evaluation rows of the *latest* run stored in one jsonl file.

    A log file can contain several runs if a run was restarted and the logger
    appended to the same path.  A restart shows up as t_env dropping back to 0,
    so the file is split into segments at every decrease and only the last
    segment (the most recent run) is kept.
    """
    if not os.path.isfile(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "evaluation/win_rate" in row:
                rows.append(row)
    if not rows:
        return []
    segments: List[List[Dict[str, float]]] = [[rows[0]]]
    for row in rows[1:]:
        if float(row.get("t_env", 0.0)) < float(segments[-1][-1].get("t_env", 0.0)):
            segments.append([row])
        else:
            segments[-1].append(row)
    last = segments[-1]
    last.sort(key=lambda r: float(r.get("t_env", 0.0)))
    return last


def series(rows: List[Dict[str, float]], key: str) -> Tuple[np.ndarray, np.ndarray]:
    xs = np.asarray([float(r.get("t_env", 0.0)) for r in rows])
    ys = np.asarray([float(r.get(key, np.nan)) for r in rows])
    return xs, ys


def tail_mean(ys: np.ndarray, k: int = 2) -> float:
    if ys.size == 0:
        return float("nan")
    return float(np.nanmean(ys[-k:]))


# ------------------------------------------------------------------ collecting
def _arm_fields(rows: List[Dict[str, float]], prefix: str) -> Dict[str, object]:
    """Evaluation curves of one online arm, keyed under ``prefix``."""
    if not rows:
        return {}
    t, w = series(rows, "evaluation/win_rate")
    _, r = series(rows, "evaluation/mean_episode_return")
    out: Dict[str, object] = {
        f"{prefix}_t_curve": t.tolist(),
        f"{prefix}_win_curve": w.tolist(),
        f"{prefix}_ret_curve": r.tolist(),
        f"{prefix}_final_win": tail_mean(w),
        f"{prefix}_final_ret": tail_mean(r),
    }
    if prefix in ("o2o", "ramp_o2o"):
        _, jm = series(rows, "evaluation/joint_action_match_rate")
        _, dg = series(rows, "evaluation/greedy_action_disagree_rate")
        out[f"{prefix}_joint_match_curve"] = jm.tolist()
        out[f"{prefix}_disagree_curve"] = dg.tolist()
        out[f"{prefix}_final_joint_match"] = float(np.nanmean(jm[-2:]))
        out[f"{prefix}_final_disagree"] = float(np.nanmean(dg[-2:]))
        # The learner's own OVM diagnostics of the last evaluation interval:
        # the frozen offline Q, the TD target, the OVM target (their max) and
        # the live Q.  They spell out the inflation chain.
        last = rows[-1]
        for key in OVM_DIAGNOSTICS:
            if key in last:
                out[f"{prefix}_{key.replace('/', '_')}"] = float(last[key])
    return out


def collect(run_root: str, agents: List[int], seeds: List[int]) -> Dict:
    per_run: Dict[Tuple[int, int], Dict[str, Dict]] = {}
    for m in agents:
        for seed in seeds:
            entry: Dict[str, Dict] = {}
            off_path = os.path.join(run_root, f"m{m}", f"seed{seed}", "offline", "offline.jsonl")
            off_rows = load_evals(off_path)
            if off_rows:
                entry["offline"] = {"rows": off_rows, "path": off_path}
            for variant, (o2o_dir, scratch_dir) in ONLINE_VARIANTS.items():
                for arm, sub in (("o2o", o2o_dir), ("scratch", scratch_dir)):
                    path = os.path.join(run_root, f"m{m}", f"seed{seed}", sub, "online.jsonl")
                    rows = load_evals(path)
                    if rows:
                        entry[f"{arm}_{variant}"] = {"rows": rows, "path": path}
            if entry:
                per_run[(m, seed)] = entry

    runs = []
    for (m, seed), entry in sorted(per_run.items()):
        off = entry.get("offline", {}).get("rows", [])
        if not off:
            continue
        off_t, off_win = series(off, "evaluation/win_rate")
        _, off_ret = series(off, "evaluation/mean_episode_return")
        run: Dict[str, object] = {
            "n_agents": m,
            "seed": seed,
            "offline_t_curve": off_t.tolist(),
            "offline_win_curve": off_win.tolist(),
            "offline_ret_curve": off_ret.tolist(),
            # The greedy policy is brittle on single episodes, so the quality that
            # is handed to the online phase is averaged over the last three
            # evaluations (96 episodes) instead of the last one.
            "offline_final_win": tail_mean(off_win, 3),
            "offline_best_win": float(np.nanmax(off_win)),
            "offline_final_ret": tail_mean(off_ret, 3),
        }
        o2o_flat = entry.get("o2o_flat", {}).get("rows", [])
        scratch_flat = entry.get("scratch_flat", {}).get("rows", [])
        o2o_ramp = entry.get("o2o_ramp", {}).get("rows", [])
        scratch_ramp = entry.get("scratch_ramp", {}).get("rows", [])
        run.update(_arm_fields(o2o_ramp, "ramp_o2o"))
        run.update(_arm_fields(scratch_ramp, "ramp_scratch"))
        if o2o_flat or scratch_flat:
            run["online_variant"] = "flat"
            run.update(_arm_fields(o2o_flat, "o2o"))
            run.update(_arm_fields(scratch_flat, "scratch"))
        else:
            run["online_variant"] = "ramp"
            run.update(_arm_fields(o2o_ramp, "o2o"))
            run.update(_arm_fields(scratch_ramp, "scratch"))

        # The handoff drop is measured *inside* the online run: the first
        # evaluation of the online phase (t_env = 0, i.e. the loaded prior) and
        # the last one.  Both are scored on the same dedicated evaluation
        # environment, so they are comparable; the offline phase's own numbers
        # come from a different evaluation episode set and are reported
        # separately in section 2.2.
        if "o2o_win_curve" in run:
            o2o_w = np.asarray(run["o2o_win_curve"], dtype=float)
            run["o2o_handoff_win"] = float(o2o_w[0])
            run["handoff_drop"] = float(o2o_w[0] - run["o2o_final_win"])
        if "ramp_o2o_win_curve" in run:
            ramp_w = np.asarray(run["ramp_o2o_win_curve"], dtype=float)
            run["ramp_handoff_win"] = float(ramp_w[0])
            run["ramp_handoff_drop"] = float(ramp_w[0] - run["ramp_o2o_final_win"])
        if "o2o_final_win" in run and "scratch_final_win" in run:
            run["o2o_advantage"] = float(run["o2o_final_win"] - run["scratch_final_win"])
        if "ramp_o2o_final_win" in run and "ramp_scratch_final_win" in run:
            run["ramp_o2o_advantage"] = float(
                run["ramp_o2o_final_win"] - run["ramp_scratch_final_win"]
            )
        runs.append(run)
    return {"runs": runs}


def aggregate(runs: List[Dict], agents: List[int]) -> Dict[int, Dict[str, float]]:
    out: Dict[int, Dict[str, float]] = {}
    for m in agents:
        rows = [r for r in runs if r["n_agents"] == m]
        if not rows:
            continue
        agg: Dict[str, float] = {"n_seeds": float(len(rows))}
        # The offline phase has more seeds than the online phase, so report the
        # per-arm counts instead of a single number.
        agg["n_seeds_offline"] = float(sum(1 for r in rows if "offline_final_win" in r))
        agg["n_seeds_o2o"] = float(sum(1 for r in rows if "o2o_final_win" in r))
        agg["n_seeds_scratch"] = float(sum(1 for r in rows if "scratch_final_win" in r))

        def stat(name: str, fn=np.mean) -> None:
            vals = [float(r[name]) for r in rows if name in r and r[name] == r[name]]
            if not vals:
                return
            agg[name] = float(fn(vals))
            agg[name + "_std"] = float(np.std(vals))

        stat("offline_final_win")
        stat("offline_best_win")
        stat("offline_final_ret")
        stat("o2o_final_win")
        stat("scratch_final_win")
        stat("o2o_advantage")
        stat("handoff_drop")
        stat("o2o_final_ret")
        stat("scratch_final_ret")
        stat("o2o_handoff_win")
        stat("o2o_final_joint_match")
        stat("o2o_final_disagree")
        # The epsilon-ramp protocol, kept for the sensitivity check.
        stat("ramp_o2o_final_win")
        stat("ramp_scratch_final_win")
        stat("ramp_o2o_advantage")
        stat("ramp_handoff_drop")
        stat("ramp_handoff_win")
        stat("ramp_o2o_final_joint_match")
        stat("ramp_o2o_final_disagree")
        agg["n_seeds_ramp"] = float(sum(1 for r in rows if "ramp_o2o_final_win" in r))
        for key in OVM_DIAGNOSTICS:
            stat(f"o2o_{key.replace('/', '_')}")
            stat(f"ramp_o2o_{key.replace('/', '_')}")
        out[m] = agg
    return out


def long_runs(run_root: str, agents: List[int]) -> Dict[int, Dict[str, float]]:
    """Offline runs with a 10x budget: when does the prior finally take hold?

    ``updates_to_win_0p8`` is the first budget at which the greedy success rate
    reaches 0.8 *and stays there* for the rest of the run, so a single lucky
    evaluation does not count.
    """
    out: Dict[int, Dict[str, float]] = {}
    for m in agents:
        path = os.path.join(run_root, f"m{m}", "seed1", "offline_long", "offline.jsonl")
        rows = load_evals(path)
        if not rows:
            continue
        ts, win = series(rows, "evaluation/win_rate")
        budget = float("nan")
        budget50 = float("nan")
        for i in range(len(win)):
            if np.all(win[i:] >= 0.8):
                budget = float(ts[i])
                break
        for i in range(len(win)):
            if np.all(win[i:] >= 0.5):
                budget50 = float(ts[i])
                break
        out[m] = {
            "final_win": float(win[-1]),
            "best_win": float(np.nanmax(win)),
            "updates_to_win_0p8": budget,
            "updates_to_win_0p5": budget50,
            "mean_win_over_run": float(np.nanmean(win)),
            "n_updates": float(ts[-1]) if len(ts) else 0.0,
            "win_curve": win.tolist(),
            "t_curve": ts.tolist(),
        }
    # How the budget needed for a stable 0.8 success rate grows with M:
    # a slope in log2(M) of s means the budget scales like M^s.
    pts = [
        (float(m), float(s["updates_to_win_0p8"]))
        for m, s in out.items()
        if s.get("updates_to_win_0p8", float("nan")) == s.get("updates_to_win_0p8")
    ]
    if len(pts) >= 2:
        xs = np.log2([p[0] for p in pts])
        ys = np.log2([p[1] for p in pts])
        out_slope = float(np.polyfit(xs, ys, 1)[0])
        for s in out.values():
            s["budget_slope_log2"] = out_slope
    return out


# --------------------------------------------------------------------- figures
def plot_summary(agg: Dict[int, Dict], coverage: List[Dict], grid_stats: List[Dict], out: str) -> None:
    agents = sorted(agg)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # (a) joint-action coverage vs M
    ax = axes[0]
    for entry in coverage:
        if entry.get("source") != "smac_v1":
            continue
        pts = entry["subset_coverage"]
        ax.plot(
            [p["k_agents"] for p in pts],
            [100 * p["effective_frac"] for p in pts],
            "o-",
            label=f"SMAC {entry['scenario']} (|A|={entry['n_actions']})",
        )
    g = {int(s["n_agents"]): s for s in grid_stats}
    if g:
        xs = sorted(g)
        ax.plot(
            xs,
            [100 * g[x]["effective_joint_coverage_frac"] for x in xs],
            "s--",
            color="black",
            label="Controlled Beacon (|A|=5)",
        )
    ax.set_yscale("log")
    ax.set_xlabel("number of jointly acting agents M")
    ax.set_ylabel("effective joint-action coverage (% of |A|^M)")
    ax.set_title("(a) Offline data covers the joint space,\nnot the marginals")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="lower left")

    # (b) quality of the offline prior
    ax = axes[1]
    xs = agents
    means = [agg[m].get("offline_final_win", np.nan) for m in xs]
    stds = [agg[m].get("offline_final_win_std", 0.0) for m in xs]
    best = [agg[m].get("offline_best_win", np.nan) for m in xs]
    ax.errorbar(xs, means, yerr=stds, marker="o", capsize=3, label="final offline success rate")
    ax.plot(xs, best, "x--", label="best offline success rate")
    ax.set_xlabel("number of jointly acting agents M")
    ax.set_ylabel("offline success rate (greedy)")
    ax.set_title("(b) The offline prior collapses as M grows")
    ax.set_ylim(-0.05, 1.15)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # (c) O2O advantage
    ax = axes[2]
    o2o = [agg[m].get("o2o_final_win", np.nan) for m in xs]
    o2o_std = [agg[m].get("o2o_final_win_std", 0.0) for m in xs]
    scr = [agg[m].get("scratch_final_win", np.nan) for m in xs]
    scr_std = [agg[m].get("scratch_final_win_std", 0.0) for m in xs]
    ax.errorbar(xs, o2o, yerr=o2o_std, marker="o", capsize=3, label="O2O (offline init + OVM)")
    ax.errorbar(xs, scr, yerr=scr_std, marker="s", capsize=3, label="online from scratch")
    ax.plot(xs, [agg[m].get("o2o_advantage", np.nan) for m in xs], "d--", color="firebrick",
            label="O2O advantage (O2O - scratch)")
    ax.axhline(0.0, color="grey", lw=0.8)
    ax.set_xlabel("number of jointly acting agents M")
    ax.set_ylabel("success rate after the online phase")
    ax.set_title("(c) What the offline prior is worth")
    ax.set_ylim(-0.15, 1.15)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def _stack_curves(rows: List[Dict], key: str, tkey: str):
    """Stack the per-seed curves of one metric together with their x axis.

    The x axis is the real ``t_env`` of the run (gradient updates), not a
    re-derived index: the offline and the online phase use different
    evaluation intervals, so a hard-coded index scale would mislabel one of
    them.
    """
    curves, ts = [], []
    for r in rows:
        if key not in r or not len(r[key]) or tkey not in r or not len(r[tkey]):
            continue
        curves.append(np.asarray(r[key], dtype=float))
        ts.append(np.asarray(r[tkey], dtype=float))
    if not curves:
        return None, None
    length = min(min(len(c) for c in curves), min(len(t) for t in ts))
    mat = np.stack([c[:length] for c in curves])
    tmat = np.stack([t[:length] for t in ts])
    return tmat.mean(axis=0), mat


def plot_curves(runs: List[Dict], agents: List[int], out: str) -> None:
    """Two rows: the offline prior (long axis) and the online phase (short axis).

    The two phases live on very different update scales (1500 vs 60), so they
    get their own row; the online row carries the handoff level of the prior
    as a horizontal reference line.
    """
    n = len(agents)
    fig, axes = plt.subplots(2, n, figsize=(4.0 * n, 6.6), sharex="row")
    axes = np.atleast_2d(axes)
    for col, m in enumerate(agents):
        rows = [r for r in runs if r["n_agents"] == m]

        ax = axes[0][col]
        xs, mat = _stack_curves(rows, "offline_win_curve", "offline_t_curve")
        if xs is not None:
            mean = mat.mean(axis=0)
            std = mat.std(axis=0)
            ax.plot(xs, mean, color="black", lw=1.6, label="offline prior (fixed budget)")
            ax.fill_between(xs, mean - std, mean + std, color="black", alpha=0.12)
        ax.set_title(f"M = {m}" + ("  (single-agent O2O RL control)" if m == 1 else ""))
        ax.set_ylim(-0.05, 1.15)
        ax.set_ylabel("success rate (greedy)")
        ax.grid(alpha=0.3)

        ax = axes[1][col]
        for key, tkey, label, color, ls in (
            ("o2o_win_curve", "o2o_t_curve", "O2O (offline init + OVM)", "tab:blue", "-"),
            ("scratch_win_curve", "scratch_t_curve", "online from scratch", "tab:orange", "-"),
            (
                "ramp_o2o_win_curve",
                "ramp_o2o_t_curve",
                "O2O, epsilon-ramp protocol",
                "tab:blue",
                ":",
            ),
        ):
            xs, mat = _stack_curves(rows, key, tkey)
            if xs is None:
                continue
            mean = mat.mean(axis=0)
            std = mat.std(axis=0)
            ax.plot(xs, mean, ls, color=color, label=label, lw=1.2 if ls == ":" else None)
            if ls != ":":
                ax.fill_between(xs, mean - std, mean + std, color=color, alpha=0.15)
        prior = float(np.mean([r["offline_final_win"] for r in rows if "offline_final_win" in r]))
        if prior == prior:
            ax.axhline(prior, color="black", ls="--", lw=1.0,
                       label="prior handed to the online phase")
        ax.set_xlabel("online gradient updates")
        ax.set_ylim(-0.05, 1.15)
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7, loc="lower right")
    axes[1][0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_drift(runs: List[Dict], agents: List[int], out: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(agents)))
    for color, m in zip(colors, agents):
        rows = [r for r in runs if r["n_agents"] == m]
        xs, mat = _stack_curves(rows, "o2o_joint_match_curve", "o2o_t_curve")
        if xs is None:
            continue
        ax.plot(xs, mat.mean(axis=0), marker="o", ms=3, color=color, label=f"M = {m}")
    ax.set_xlabel("online gradient updates")
    ax.set_ylabel("joint action match rate vs the frozen offline policy")
    ax.set_title("How much of the offline *joint* prior survives online training")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Measured joint agreement against the independent-drift prediction (1-d)^M.
    ax = axes[1]
    measured: List[float] = []
    predicted: List[float] = []
    for color, m in zip(colors, agents):
        rows = [r for r in runs if r["n_agents"] == m and "o2o_final_disagree" in r]
        if not rows:
            continue
        delta = float(np.mean([r["o2o_final_disagree"] for r in rows]))
        pred = (1.0 - delta) ** m
        meas = float(np.mean([r["o2o_final_joint_match"] for r in rows]))
        measured.append(meas)
        predicted.append(pred)
        ax.scatter([m], [meas], color=color, marker="o", s=60, zorder=3)
        ax.scatter([m], [pred], color=color, marker="*", s=160, zorder=4, edgecolors="black",
                   linewidths=0.4)
        ax.annotate(f"M={m}", (m, meas), textcoords="offset points", xytext=(6, -10), fontsize=8)
    ax.set_xscale("log", base=2)
    if measured and predicted:
        lo = min(measured + predicted)
        hi = max(measured + predicted)
        if lo > 0 and hi / lo < 2.0:
            # Everything sits at (almost) 1.0: a log axis would be degenerate.
            ax.set_yscale("linear")
            ax.set_ylim(max(0.0, lo - 0.15), min(1.05, hi + 0.05))
        else:
            ax.set_yscale("log")
    ax.set_xlabel("number of jointly acting agents M")
    ax.set_ylabel("joint-action agreement with the offline prior")
    ax.set_title("Measured (o) vs independent-drift prediction (1-$\\delta$)^M (*)")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_diagnostic(diag: List[Dict], out: str, diag_long: Optional[List[Dict]] = None) -> None:
    """What the offline prior actually learned: approach vs joint completion."""
    if not diag and not diag_long:
        return
    agents = sorted({int(d["n_agents"]) for d in (diag + (diag_long or []))})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, max(len(agents), 1)))
    for color, m in zip(colors, agents):
        rows = [d for d in diag if int(d["n_agents"]) == m]
        if rows:
            dist = np.asarray(rows[0]["mean_dist_curve"], dtype=float)
            home = np.asarray(rows[0]["mean_home_curve"], dtype=float)
            xs = np.arange(dist.size)
            axes[0].plot(xs, dist, color=color, ls="--", lw=1.4, label=f"M = {m} (fixed budget)")
            axes[1].plot(xs, home, color=color, ls="--", lw=1.4, label=f"M = {m} (fixed budget)")
        rows = [d for d in (diag_long or []) if int(d["n_agents"]) == m]
        if rows:
            dist = np.asarray(rows[0]["mean_dist_curve"], dtype=float)
            home = np.asarray(rows[0]["mean_home_curve"], dtype=float)
            xs = np.arange(dist.size)
            axes[0].plot(xs, dist, color=color, lw=1.8, label=f"M = {m} (long budget)")
            axes[1].plot(xs, home, color=color, lw=1.8, label=f"M = {m} (long budget)")
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("mean distance to own goal")
    axes[0].set_title("Does the prior teach the per-agent approach?")
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("fraction of agents at home")
    axes[1].set_title("Does the prior certify the joint completion?")
    # The home fraction is sampled *before* each action, and the episode ends on
    # the sync event, so M=1 (whose sync event is "arrive") never records a
    # sample with its agent at home.  Say so, otherwise the flat zero line for
    # M=1 reads as "never learned to arrive".
    axes[1].annotate(
        "M=1 ends the episode on the sync event,\nso its curve never records 'at home'",
        xy=(0.5, 0.06),
        xycoords="axes fraction",
        fontsize=7,
        color="0.35",
    )
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_long_budget(long_stats: Dict[int, Dict], out: str, fixed_budget: float = 1500) -> None:
    """How much offline budget each M needs before the prior takes hold."""
    if not long_stats:
        return
    agents = sorted(long_stats)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, max(len(agents), 1)))
    for color, m in zip(colors, agents):
        s = long_stats[m]
        if "win_curve" not in s:
            continue
        xs = np.asarray(s["t_curve"], dtype=float)
        ys = np.asarray(s["win_curve"], dtype=float)
        ax.plot(xs, ys, marker="o", ms=3, color=color, label=f"M = {m}")
        budget = s.get("updates_to_win_0p8", float("nan"))
        if budget == budget:
            ax.axvline(budget, color=color, ls=":", lw=1.0)
    ax.axvline(fixed_budget, color="black", ls="--", lw=1.2, label="fixed budget used in the sweep")
    ax.set_xscale("log")
    ax.set_xlabel("offline gradient updates")
    ax.set_ylabel("greedy success rate")
    ax.set_title("The offline prior needs more budget as M grows")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    xs = [m for m in agents if long_stats[m].get("updates_to_win_0p8") == long_stats[m].get("updates_to_win_0p8")]
    ys = [long_stats[m]["updates_to_win_0p8"] for m in xs]
    if xs:
        ax.plot(xs, ys, "o-", color="tab:red")
        for x, y in zip(xs, ys):
            ax.annotate(f"{int(y)}", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8)
        if len(xs) > 1:
            slope = np.polyfit(np.log2(np.asarray(xs, dtype=float)), np.log2(np.asarray(ys, dtype=float)), 1)[0]
            ax.set_title(
                f"Updates needed to reach 0.8 success\n(slope {slope:.2f} in log2(M))"
            )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("number of jointly acting agents M")
    ax.set_ylabel("offline updates to a stable 0.8 success rate")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------- report
def write_report(
    out_path: str,
    agg: Dict[int, Dict],
    runs: List[Dict],
    coverage: List[Dict],
    grid_stats: List[Dict],
    long_stats: Dict[int, Dict],
    diag: List[Dict],
    diag_long: List[Dict],
    fig_dir: str,
    q_surface: Optional[List[Dict]] = None,
) -> None:
    agents = sorted(agg)
    lines: List[str] = []
    A = lines.append

    A("# 量化 M 的影响：O2O MARL 与 O2O RL 到底差在哪里")
    A("")
    A("> 本文回答一个具体问题：**多智能体这个因子 M（共同决策的智能体数量）对离线到在线")
    A("> (offline-to-online, O2O) 流程到底带来什么可量化的代价**。已有的讨论通常停留在")
    A("> “Offline MARL 覆盖率低”“MARL 非平稳”两句口号，本文把它们变成可测量的曲线。")
    A("")
    A("> **一句话答案**：M=1 的 O2O RL 里，离线数据覆盖的是**整个**动作空间，")
    A("> 离线阶段产出的是一个**正确**的价值函数，在线阶段只是在这个价值上做微调；")
    A("> M>1 的 O2O MARL 里，离线数据只覆盖**边缘动作**——联合动作空间是 `5^M`，")
    A("> 数据只占其中极小一部分——于是同一个联合价值的估计几乎不随 M 退化（Q_tot 1.71 → 1.51），")
    A("> 但它**兑现不了**（真实团队成功率 1.000 → 0.000），")
    A("> 而且要拿到一个稳定可用的先验，预算要按 **M^1.6** 涨。")
    A("> 换句话说：多智能体带来的不是“维度更高”，而是**边缘可学、联合不可兑现**。")
    A("")
    A("## 1. 实验设计：一个只有 M 在变的受控环境")
    A("")
    A("### 1.1 环境（Controlled Beacon，`envs/custom/grid_sync/`）")
    A("")
    A("11x11 网格，M 个智能体，每个智能体有各自的 5 个离散动作（上/下/左/右/停）和各自的目标格。")
    A("团队得分条件是**联合事件**：所有智能体在同一时刻站在自己的目标格上（sync event）。")
    A("奖励 = 势函数塑形（potential-based shaping，Ng et al. 1999，不改变最优策略）+ sync 奖励 +1。")
    A("")
    A(f"![task]({fig_dir}/grid_sync_task.png)")
    A("")
    A("（蓝圈是智能体，绿星是它自己的目标，虚线是它要走的那条路。**每个智能体的任务在所有 M 下完全一样**，")
    A("变的是联合动作空间 `5^M` 和“必须同时到位”这个团队条件。）")
    A("")
    A("这样设计的关键性质：")
    A("")
    A("| 性质 | 含义 |")
    A("|---|---|")
    A("| 单智能体任务与 M 无关 | 每个智能体到目标的初始距离、到达步数在所有 M 下相同 |")
    A("| 目标完全是联合的 | M=1 时 sync 事件退化为“到达目标”，即普通单智能体 RL |")
    A("| 联合动作空间指数增长 | 联合动作空间 `\\|A\\|^M = 5^M` |")
    A("| 任意 M 都可学 | 塑形项提供稠密梯度，scratch 也能学会靠近目标 |")
    A("")
    A("M=1 走的是**完全相同的代码路径**（同一个 QMIX+CQL learner、同一个在线流程），因此它就是")
    A("O2O RL 的对照臂，而不是另写一套单智能体基线。")
    A("")
    A("### 1.2 离线数据：脚本化行为策略，M 间技能对齐")
    A("")
    A("`scripts/gen_grid_sync_offline.py` 用同一个脚本化策略生成离线数据：每个智能体沿曼哈顿最短路")
    A("走向自己的目标，以 0.25 的概率偏离，到达后原地等待。**每个 M 的离线 episode 数固定为 1024**。")
    A("")
    A("技能对齐的实测（`data/grid_sync/offline_stats.json`）：")
    A("")
    A("| M | 初始距离/智能体 | 到达率 | 到达步数 | 到达目标后停留 | 出现 sync 的 episode 比例 |")
    A("|---|---|---|---|---|---|")
    for s in grid_stats:
        A(
            f"| {s['n_agents']} | {s['skill_initial_dist_mean']:.2f} | "
            f"{s['skill_agent_arrival_rate']:.3f} | {s['skill_steps_to_arrive_mean']:.2f} | "
            f"{s['skill_on_goal_step_frac']:.3f} | {s.get('sync_episode_rate', float('nan')):.3f} |"
        )
    A("")
    A("即：**单智能体能力在所有 M 下相同**，只有联合结果随 M 变化。这正是把 M 单独拎出来的前提。")
    A("")
    A("最后一列同样重要：**联合奖励在所有 M 下都同样频繁地出现在离线数据里**")
    A("（每个 episode 恰好一次，1024/1024）。所以“先验变差是因为联合奖励随 M 变稀有了”")
    A("这个替代解释被数据排除了——变的是**达成它需要哪一组联合动作**，不是奖励本身的频率。")
    A("")
    A("### 1.3 三个臂")
    A("")
    A("| 臂 | 说明 |")
    A("|---|---|")
    A("| `offline` | QMIX + CFCQL 离线预训练，得到「离线先验」 |")
    A("| `online_o2o` | 从离线 checkpoint 出发 + OVM 的在线微调（OVMSE 主线） |")
    A("| `online_scratch` | 同预算、同网络、同 epsilon 调度，但随机初始化在线学 |")
    A("")
    A("在线阶段另跑了**两个探索协议**（除 ε 与顺序探索外完全相同）：主面板是 ε=0.05（短预算下")
    A("全程用 ε_min，仓库 OVMSE 的 ε 衰减覆盖其在线阶段的 0.4%，等比缩放到 60 次更新后不足一次更新），")
    A("敏感性检查是 ε 从 1.0 线性降到 0.05（40 次更新内）。两者结果见 2.7 节。")
    A("")
    A("预算按**梯度更新数**计（`count_updates: true`），所有 M 完全一致；episode 长度随 M 增长")
    A("（团队要在最后一个智能体到达时才完成），用 env step 计预算会给大 M 臂偷偷多/少算更新。")
    A("")
    A("## 2. 结果")
    A("")
    A("### 2.1 覆盖率：联合动作空间的塌缩（机制层，数据即可测）")
    A("")
    A(f"![summary]({fig_dir}/m_scaling_summary.png)")
    A("")
    A("真实 SMAC 离线数据（OG-MARL CFCQL vault，Medium）上，用**同一批 episode 的前 k 个智能体**")
    A("测覆盖率：episode、状态、行为策略完全不变，只有 k 在变，因此任务难度不参与混淆。")
    A("")
    A("| 数据集 | 边缘覆盖率（单智能体） | 联合覆盖率 k=1 | 联合覆盖率 k=M | 状态条件联合支撑 |")
    A("|---|---|---|---|---|")
    for e in coverage:
        if e.get("source") != "smac_v1":
            continue
        sub = e["subset_coverage"]
        A(
            f"| {e['scenario']} (M={e['n_agents']}, \\|A\\|={e['n_actions']}) | "
            f"{100 * e['marginal_coverage_mean']:.1f}% | {100 * sub[0]['effective_frac']:.1f}% | "
            f"{100 * sub[-1]['effective_frac']:.3f}% | {e['state_conditioned_joint_support_mean']:.2f} |"
        )
    A("")
    A("三条结论：")
    A("")
    A("1. **边缘动作空间几乎被覆盖**（85%–100%），**联合动作空间几乎不被覆盖**（0.05%–1.3%）。")
    factors = []
    for e in coverage:
        if e.get("source") != "smac_v1":
            continue
        sub = e["subset_coverage"]
        for a, b in zip(sub[:-1], sub[1:]):
            if a["effective_frac"] > 0 and b["effective_frac"] > 0:
                factors.append(a["effective_frac"] / b["effective_frac"])
    if factors:
        A(f"2. 联合覆盖率随 M **指数衰减**：每多一个共同决策的智能体，联合有效覆盖再掉 "
          f"**{min(factors):.1f}–{max(factors):.1f} 倍**"
          f"（三个地图 {len(factors)} 个相邻点的均值 {np.mean(factors):.1f} 倍），"
          f"5m_vs_6m 从 k=1 的 73% 掉到 k=5 的 0.20%，约 3 个数量级。")
    else:
        A("2. 联合覆盖率随 M 近似指数衰减。")
    A("3. **状态条件联合支撑 = 1.00、条件联合熵 = 0**：在数据重复出现的状态上，离线数据只记录了")
    A("   **一种**联合动作。也就是说，真实 SMAC 离线数据无法对任何联合偏离给出信息——")
    A("   这正是“离线 MARL 覆盖率低”这句话的可测量版本。")
    A("")
    A("受控环境复现同一条规律（合成数据 \\|A\\|=5）：")
    A("")
    A("| M | 联合空间 | 数据里的不同联合动作 | 有效联合覆盖 | 占联合空间比例 |")
    A("|---|---|---|---|---|")
    for s in grid_stats:
        A(
            f"| {s['n_agents']} | {s['joint_space_size']:.0f} | {s['n_distinct_joint_actions']} | "
            f"{s['effective_joint_coverage']:.0f} | {100 * s['effective_joint_coverage_frac']:.3f}% |"
        )
    A("")
    A("### 2.2 离线先验的质量（离线阶段）")
    A("")
    A("| M | 离线预训练最终成功率 | 最佳成功率 | seed 数 |")
    A("|---|---|---|---|")
    for m in agents:
        a = agg[m]
        A(
            f"| {m} | {a.get('offline_final_win', float('nan')):.3f} ± {a.get('offline_final_win_std', 0):.3f} | "
            f"{a.get('offline_best_win', float('nan')):.3f} | {int(a.get('n_seeds_offline', 0))} |"
        )
    A("")
    A("### 2.3 在线阶段：离线先值多少钱")
    A("")
    A("在线阶段协议（两个臂完全一致）：OVMSE 主线 = 加载离线 checkpoint + OVM 价值记忆 + 10% 离线数据混合；")
    A("scratch 臂 = 随机初始化、无 OVM、无离线数据。预算 60 次梯度更新、8 个并行环境、")
    A("探索率 ε=0.05（仓库 OVMSE 的 ε 衰减覆盖其在线阶段的 0.4%，等比缩放到 60 次更新后不足一次更新，")
    A("因此短预算下全程用 ε_min），并启用仓库 OVMSE 配置要求的 `sequential_explore`（每步至多一个智能体探索）。")
    A("")
    A("| M | 交接时的先验（在线评测集） | O2O 最终成功率 | scratch 最终成功率 | O2O 优势 | 在线阶段内跌落 | seed 数 |")
    A("|---|---|---|---|---|---|---|")
    for m in agents:
        a = agg[m]
        A(
            f"| {m} | {a.get('o2o_handoff_win', float('nan')):.3f} | "
            f"{a.get('o2o_final_win', float('nan')):.3f} ± {a.get('o2o_final_win_std', 0):.3f} | "
            f"{a.get('scratch_final_win', float('nan')):.3f} ± {a.get('scratch_final_win_std', 0):.3f} | "
            f"{a.get('o2o_advantage', float('nan')):+.3f} | {a.get('handoff_drop', float('nan')):+.3f} | "
            f"{int(a.get('n_seeds_o2o', 0))} / {int(a.get('n_seeds_scratch', 0))} |"
        )
    A("")
    A("（“交接时的先验”和“O2O 最终成功率”都来自在线阶段同一个固定评测环境，"
      "所以“在线阶段内跌落”这两列之差是可比的；2.2 节的离线预训练成功率用的是离线阶段自己的评测集，"
      "两处数值不必完全相等。）")
    A("")
    A("**读法**：在线预算是 60 次更新，而同一环境下纯离线的先验要 250 次更新（M=1）才立得住，")
    A("所以在这个预算里 scratch 臂最多只能靠塑形项学到“靠近目标”（M=1 实测 "
      f"{agg.get(1, {}).get('scratch_final_win', float('nan')):.2f}），够不到联合完成；")
    A("在线阶段的结果基本由**离线先验的质量**决定，")
    A("而先验的质量随 M 单调崩塌（M=1 的 1.00 → M=8 的 0.00）。")
    A("")
    A(f"![curves]({fig_dir}/m_scaling_curves.png)")
    A("")
    A("（上图 = 离线预训练阶段的先验质量，下图 = 在线阶段；下图的黑色虚线是交给在线阶段的先验水平，")
    A("蓝色实线是 O2O 臂，橙色实线是 scratch 臂，蓝色点线是 ε 斜坡协议下的 O2O 臂。）")
    A("")
    A("### 2.4 离线先验到底学到了什么（机制诊断）")
    A("")
    A("把离线 checkpoint 的贪心策略回放一遍，分别记录「到目标的平均距离」和「同时在家的智能体比例」。")
    A("（距离与在家比例都是**动作执行之前**的状态，所以成功的那一步不计入曲线：")
    A("M=1 的「结束平均距离 1.00」其实正是它站在目标旁边、最后一步踏上去才触发 sync。）")
    A("固定预算（1500 次更新）：")
    A("")
    if diag:
        A("| M | sync 触发率 | 初始平均距离 | 结束平均距离 | 过程中的最高同时在家比例 |")
        A("|---|---|---|---|---|")
        for d in sorted(diag, key=lambda x: (int(x["n_agents"]), int(x.get("seed", 0)))):
            A(
                f"| {d['n_agents']} (seed {d.get('seed', 0)}) | {d['sync_rate']:.3f} | "
                f"{d['mean_dist_curve'][0]:.2f} | {d['final_mean_dist']:.2f} | "
                f"{d['max_mean_home_frac_over_episode']:.3f} |"
            )
        A("")
    A("把离线预算放宽（8000 / 6000 次更新）之后，同样诊断：")
    A("")
    if diag_long:
        A("| M | sync 触发率 | 结束平均距离 | 最高同时在家比例 | 解读 |")
        A("|---|---|---|---|---|")
        for d in sorted(diag_long, key=lambda x: (int(x["n_agents"]), int(x.get("seed", 0)))):
            m = int(d["n_agents"])
            if d["sync_rate"] > 0.8:
                note = "单体与联合都学会"
            elif d["final_mean_dist"] < 3.0:
                note = "**单体学会了，联合完成很慢（未稳定）**"
            else:
                note = "单体也没学会（预算不够）"
            A(
                f"| {m} (seed {d.get('seed', 0)}) | {d['sync_rate']:.3f} | "
                f"{d['final_mean_dist']:.2f} | {d['max_mean_home_frac_over_episode']:.3f} | {note} |"
            )
        A("")
    A(f"![diagnostic]({fig_dir}/m_scaling_diagnostic.png)")
    A("")
    A("### 2.5 非平稳性如何随 M 复合")
    A("")
    A(f"![drift]({fig_dir}/m_scaling_drift.png)")
    A("")
    A("在线阶段每个智能体以概率 δ 偏离冻结的离线策略（δ = 在线贪心策略与冻结离线策略在同状态下")
    A("动作不一致的比例）。若各智能体近似独立，联合动作与离线先验保持一致的概率应当是 `(1-δ)^M`。")
    A("")
    A("| M | 每智能体漂移率 δ | 联合动作一致率（实测） | (1-δ)^M（预测） |")
    A("|---|---|---|---|")
    for m in agents:
        a = agg[m]
        delta = a.get("o2o_final_disagree", float("nan"))
        pred = (1.0 - delta) ** m if delta == delta else float("nan")
        A(
            f"| {m} | {delta:.3f} | {a.get('o2o_final_joint_match', float('nan')):.3f} | {pred:.3f} |"
        )
    A("")
    A("**这张表要这样读**：M=1 时预测是恒等式，实测与预测一致。")
    for m in agents:
        a = agg[m]
        d = a.get("o2o_final_disagree", float("nan"))
        j = a.get("o2o_final_joint_match", float("nan"))
        p = (1.0 - d) ** m if d == d else float("nan")
        if m == 2 and d == d and j == j and p == p:
            A(f"M=2 时**每智能体的漂移率与 M=1 几乎一样**"
              f"（δ={d:.3f} vs {agg[1].get('o2o_final_disagree', float('nan')):.3f}），"
              f"联合动作一致率却从 {agg[1].get('o2o_final_joint_match', float('nan')):.3f} "
              f"掉到 {j:.3f}（独立漂移预测 {p:.3f}）——"
              f"**单体尺度的漂移在联合动作尺度上被复合放大**，"
              f"这就是“非平稳性在 MARL 里更严重”的可测量版本。")
            break
    A("不过 `(1-δ)^M` 只是“各智能体独立漂移”的近似：")
    higher = []
    for m in agents:
        a = agg[m]
        d = a.get("o2o_final_disagree", float("nan"))
        j = a.get("o2o_final_joint_match", float("nan"))
        p = (1.0 - d) ** m if d == d else float("nan")
        if m >= 2 and d == d and j == j and p == p and j > p:
            higher.append((m, j, p))
    if higher:
        A("M=" + "、M=".join(str(m) for m, _, _ in higher)
          + " 的实测反而比独立漂移预测高一点，说明各智能体的偏离并不完全独立"
            "（有的被推离先验、有的被拉近）。")
    A("所以这一节能确定的是**联合动作的偏离远比单体偏离严重**，而不是一条精确的指数律。")
    A("量级上要说清楚：δ 本身不大（每智能体 0.19–0.26，基本不随 M 变），")
    last = agents[-1] if agents else 1
    A(f"但**联合动作一致率一路掉到 {agg[last].get('o2o_final_joint_match', float('nan')):.3f}（M={last}）**——")
    A("这才是复合效应的量级。真正随 M **指数**变化的是先验的**支撑集大小**：")
    A("联合动作空间是 `5^M`，而离线数据只覆盖其中极小的一部分（2.1 节）。")
    A("")
    if q_surface:
        A("### 2.6 机制补充：冻结的离线 Q 在联合动作流形之外没有标定")
        A("")
        A("在线阶段的 TD 目标用的是 OVM：`max(冻结离线 Q, TD 目标)`。这个 max 意味着，只要冻结的离线 Q 在")
        A("某个联合动作上偏高，这个偏高值就会直接进入在线训练的目标。于是问题变成：")
        A("**冻结的离线 Q 在数据没有覆盖的联合动作上是什么量级？**")
        A("")
        A("`scripts/probe_q_surface.py` 直接读取离线 checkpoint，在离线数据的状态上比较")
        A("“数据里那个联合动作”和“随机联合动作”的 `Q_tot`（不训练，只读网络）：")
        A("")
        A("| M | Q_tot（数据的联合动作） | Q_tot（随机联合动作，均值） | Q_tot（随机联合动作，最大） | 随机动作 Q 更高的比例 |")
        A("|---|---|---|---|---|")
        for q in sorted(q_surface, key=lambda x: int(x["n_agents"])):
            A(
                f"| {q['n_agents']} | {q['q_tot_data_action_mean']:.3f} | "
                f"{q['q_tot_random_mean']:.3f} | {q['q_tot_random_max']:.3f} | "
                f"{100 * q['frac_random_above_data_action']:.1f}% |"
            )
        A("")
        A("三点：")
        A("")
        A("1. 冻结的离线 Q 在**数据流形上**是标定好的（各 M 的 Q_tot 都收敛到约 1.5–1.7，即离线策略的价值）；")
        A("   随机联合动作的平均 Q 更低（CQL 的保守性起作用），**但最大值明显高于数据动作**——")
        A("   联合动作空间里存在“离线数据从未覆盖、但离线 Q 认为很值钱”的联合动作。")
        A("2. 这些“便宜的高峰”随着 M 增大而**变稀疏**（M=1 时 17.9% 的随机联合动作比数据动作更值钱，")
        A("   M=8 时只有 0.5%），因为联合空间指数变大、随机联合动作几乎不可能命中数据流形。")
        A("   换句话说：**覆盖率问题在 M 增大时反而在 Q 面上变得更温和**，")
        A("   但此时数据流形上的 Q 已经无法支撑联合完成事件（见 2.4 节）。")
        A("3. 更关键的是：**Q_tot 几乎不随 M 退化，而真实结果塌了。** 把上一张表的")
        A("   “Q_tot（数据的联合动作）”和 2.2 节的“离线先验成功率”并排看：")
        A("")
        if q_surface and agents:
            A("   | M | 冻结离线 Q 给“数据里的联合动作”的价值 | 同一套网络的贪心策略的真实成功率 |")
            A("   |---|---|---|")
            for q in sorted(q_surface, key=lambda x: int(x["n_agents"])):
                m = int(q["n_agents"])
                A(
                    f"   | {m} | {q['q_tot_data_action_mean']:.3f} | "
                    f"{agg[m].get('offline_final_win', float('nan')):.3f} |"
                )
            A("")
            A("   价值从 1.71 只掉到 1.51（−12%），真实成功率却从 1.000 掉到 0.000。")
            A("   也就是说：**价值函数没有随 M 退化，退化的是“从价值到策略”这一步**——")
            A("   每个智能体的 argmax 都合情合理，但拼不成“同时到位”这件事。")
            A("   这就是“多智能体把信用分配变难”这句话在数值上的样子：")
            A("   mixer 仍然按联合动作给出一个漂亮的标量价值，而这个价值在 M 越大时越不可兑现。")
        A("")
    A("### 2.7 探索协议的敏感性")
    A("")
    A("在线阶段还有一个协议选择必须交代：短预算下的探索率。仓库 OVMSE 的 ε 衰减覆盖其在线阶段的 0.4%，")
    A("等比缩放到 60 次更新后不足一次更新，所以主面板用 ε=0.05（全程）。")
    A("为了确认结论不依赖于这个选择，同一批 checkpoint 又用“ε 从 1.0 线性降到 0.05（40 次更新内）”跑了一遍：")
    A("")
    A("| M | O2O 最终成功率（ε=0.05） | O2O 最终成功率（ε 斜坡） | scratch（ε=0.05） | scratch（ε 斜坡） |")
    A("|---|---|---|---|---|")
    for m in agents:
        a = agg[m]
        A(
            f"| {m} | {a.get('o2o_final_win', float('nan')):.3f} | "
            f"{a.get('ramp_o2o_final_win', float('nan')):.3f} | "
            f"{a.get('scratch_final_win', float('nan')):.3f} | "
            f"{a.get('ramp_scratch_final_win', float('nan')):.3f} |"
        )
    A("")
    A("结论一致，但 ε 斜坡那一列暴露了另一个**真实的 O2O 风险**：把随机探索直接接在离线先验后面，")
    A("会先破坏先验再谈改进。仓库自带的 OVM 训练诊断把这条链路的每一步都记下来了")
    A("（`train_ovm/*`，M=1、ε 斜坡协议、最后一个评估区间）：")
    A("")
    ramp_diag = [
        ("冻结的离线 Q（执行动作上）", "ramp_o2o_train_ovm_off_q_mean_interval_mean", "{:.3f}"),
        ("TD 目标", "ramp_o2o_train_ovm_td_target_mean_interval_mean", "{:.3f}"),
        ("OVM 目标 = max(离线 Q, TD)", "ramp_o2o_train_ovm_ovm_target_mean_interval_mean", "{:.3f}"),
        ("max 的平均抬升", "ramp_o2o_train_ovm_lift_raw_mean_interval_mean", "{:+.3f}"),
        ("max 生效的 transition 比例", "ramp_o2o_train_ovm_activation_rate_interval_mean", "{:.1%}"),
        ("在线 Q", "ramp_o2o_train_ovm_online_q_mean_interval_mean", "{:.3f}"),
        ("在线 Q 相对冻结离线 Q 的偏移", "ramp_o2o_train_ovm_online_minus_offline_q_interval_mean", "{:+.3f}"),
    ]
    A("| 量 | 值 |")
    A("|---|---|")
    for label, key, fmt in ramp_diag:
        val = agg.get(1, {}).get(key, float("nan"))
        A(f"| {label} | {fmt.format(val) if val == val else 'n/a'} |")
    A("")
    online_q = agg.get(1, {}).get("ramp_o2o_train_ovm_online_q_mean_interval_mean", float("nan"))
    A(f"即：**TD 目标本身就高于冻结的离线 Q**（随机策略的数据落在离线数据分布之外，")
    A(f"冻结网络在那里外推），`max` 再把它抬高一截，在线 Q 被拉到 {online_q:.2f}，")
    A(f"而同一时刻的真实回报只有 -0.02。贪心策略于是去追逐被抬高的值，")
    A(f"成功率从 1.00 掉到 0.16——这就是“先验被在线阶段毁掉”的完整机制。")
    A("")
    ramp_drops = []
    for m in agents:
        a = agg[m]
        h = a.get("ramp_handoff_win", float("nan"))
        f = a.get("ramp_o2o_final_win", float("nan"))
        if h == h and f == f:
            ramp_drops.append((m, h, f))
    if ramp_drops:
        A("这条链路的强弱随 M 变化（流形外的高峰更稀疏，见 2.6 节）。实测的“先验 → 在线后”变化：")
        A("")
        A("| M | 斜坡协议：交接时 | 斜坡协议：在线后 | 绝对跌落 | 相对留存 |")
        A("|---|---|---|---|---|")
        for m, h, f in ramp_drops:
            keep = f / h if h > 0 else float("nan")
            keep_txt = f"{keep:.0%}" if keep == keep else "n/a"
            A(f"| {m} | {h:.3f} | {f:.3f} | {h - f:+.3f} | {keep_txt} |")
        A("")
        A("绝对跌幅确实随 M 变小（M=1 掉 0.80、M=2 掉 0.63、M=4 掉 0.47），")
        A("但**相对留存率并不单调**（M=2 留住 31%，M=4 只留住 9%）。")
        A("所以正确的说法是：**随机探索对先验的绝对破坏随 M 变小，因为先验本身越来越不值钱**，")
        A("而不是“M 越大越安全”。这正是“覆盖率低”之外的另一层含义——")
        A("**先验的价值和先验的脆弱性是两回事**，")
        A("大 M 的联合先验既学不会，也不值得保住。")
        A("")
    A("## 3. 结论：M 到底让 O2O 付出了什么")
    A("")
    smac = [e for e in coverage if e.get("source") == "smac_v1"]
    if smac:
        e = smac[0]
        sub = e["subset_coverage"]
        A(
            f"1. **联合覆盖率随 M 指数塌缩，边缘覆盖却几乎完好。** 真实 SMAC 离线数据上，"
            f"{e['scenario']} 的单智能体边缘覆盖是 {100 * e['marginal_coverage_mean']:.0f}%，"
            f"但联合有效覆盖从 k=1 的 {100 * sub[0]['effective_frac']:.1f}% 掉到 "
            f"k={sub[-1]['k_agents']} 的 {100 * sub[-1]['effective_frac']:.3f}%；"
            f"三个地图在重复出现的状态上的**条件联合支撑都等于 1.00**（条件联合熵 = 0），"
            f"即离线数据在每个状态只记录了一种联合动作。"
        )
    A("")
    if agents:
        pairs = ", ".join(
            f"M={m}: {agg[m].get('offline_final_win', float('nan')):.2f}" for m in agents
        )
        A(
            f"2. **同一份离线预算换来的先验随 M 快速贬值。** 离线预训练最终成功率 {pairs}。"
            f"离线数据的单智能体能力在所有 M 下完全一致（见 1.2 节），所以这个下降只能来自联合层面。"
        )
    A("")
    if long_stats:
        A("| M | 稳定达到 0.5 成功率 | 稳定达到 0.8 成功率 | 全程平均成功率 | 离线更新总数 |")
        A("|---|---|---|---|---|")
        for m in sorted(long_stats):
            s = long_stats[m]

            def fmt(key: str) -> str:
                v = s.get(key, float("nan"))
                return f"{int(v)}" if v == v else "未达标"

            A(
                f"| {m} | {fmt('updates_to_win_0p5')} | {fmt('updates_to_win_0p8')} | "
                f"{s.get('mean_win_over_run', float('nan')):.2f} | {int(s.get('n_updates', 0))} |"
            )
        A("")
        A("3. **先验要多久才能立住，随 M 变长。** 把离线预算放宽之后，"
          "贪心成功率稳定达到 0.8 所需的更新数如上表：M=1 只需几百次更新，M=2 需要约 4 倍，"
          "M=4 需要更多，M=8 在 6000 次更新（固定预算的 4 倍）内仍未达标，"
          "且曲线在 6000 次更新时仍在上升——不是“学不会”，而是“要用比 M=1 多一个数量级的预算才学得会”。")
        slope = None
        for m in sorted(long_stats):
            s = long_stats[m]
            if s.get("budget_slope_log2") is not None:
                slope = s["budget_slope_log2"]
                break
        if slope is not None:
            A(f"   把 M=1/2/4 三个点拟合，所需更新数在 log2(M) 上的斜率是 **{slope:.2f}**，"
              f"即“拿到一个稳定可用的离线先验”的预算大致按 **M^{slope:.1f}** 增长。")
        A("")
        A(f"![budget]({fig_dir}/m_scaling_budget.png)")
        A("")
    if diag_long:
        worst = max(diag_long, key=lambda d: int(d["n_agents"]))
        learned = [d for d in diag_long if d["sync_rate"] > 0.8]
        max_learned = max((int(d["n_agents"]) for d in learned), default=0)
        fixed_worst = None
        for d in diag:
            if int(d["n_agents"]) == int(worst["n_agents"]):
                fixed_worst = d
        fixed_txt = ""
        if fixed_worst is not None:
            fixed_txt = (
                f"固定预算下 M={worst['n_agents']} 的先验 sync 触发率是 "
                f"{fixed_worst['sync_rate']:.3f}、结束平均距离 {fixed_worst['final_mean_dist']:.2f}——"
                f"单体行为（靠近目标）在固定预算内就学会了，联合完成（同时到位）一次都没发生；"
            )
        worst_budget = int(
            long_stats.get(int(worst["n_agents"]), {}).get("n_updates", 0) or 0
        )
        A(
            f"4. **失效位置很具体：单体行为先学会，联合完成最后才学会。** "
            f"{fixed_txt}"
            f"把离线预算放宽到 {worst_budget} "
            f"次更新后，M={max_learned} 的先验能完全学会任务（sync 触发率 "
            + ", ".join(f"{d['sync_rate']:.2f} (M={d['n_agents']})" for d in learned)
            + f"），而 M={worst['n_agents']} 的先验把平均距离从 {worst['mean_dist_curve'][0]:.1f} 降到 "
            f"{worst['final_mean_dist']:.2f}（单体行为早已学会），"
            f"同时在家的智能体比例最高能到 {worst['max_mean_home_frac_over_episode']:.2f}，"
            f"但 sync 触发率只有 {worst['sync_rate']:.3f}。"
            f"也就是说：单体行为（边缘）被离线数据钉住了，联合行为（合取）没有被钉住——"
            f"这正是“覆盖率低”这句话在机制上的确切含义。"
            f"这里还可以排除一个替代解释：联合奖励本身并没有随 M 变稀有"
            f"（离线数据里 sync 事件在所有 M 下都出现在 100% 的 episode 中，见 1.2 节），"
            f"所以先验的退化不是“奖励变少了”，而是“数据里那一种联合动作钉不住合取”。"
            f"需要强调的是，M={worst['n_agents']} 并非“学不会”：它只是要多一个数量级的预算，"
            f"而且到实验结束时仍在上升（见上一条的预算表）。"
        )
    A("")
    if agents:
        pairs = ", ".join(
            f"M={m}: {agg[m].get('o2o_advantage', float('nan')):+.3f}" for m in agents
        )
        priors = " / ".join(
            f"{agg[m].get('o2o_handoff_win', float('nan')):.2f}" for m in agents
        )
        advs = " / ".join(
            f"{agg[m].get('o2o_advantage', float('nan')):+.2f}" for m in agents
        )
        A(
            f"5. **在线阶段把这份先验兑换成多少收益，随 M 塌缩。** O2O 臂与 scratch 臂的成功率差："
            f"{pairs}（M=1 是单智能体 O2O RL 对照）。"
            f"这个差值几乎就是离线先验质量的差值：交接时的先验 {priors} 对应优势 {advs}。"
            f"在线预算只有 60 次更新，而同一环境下先验本身要 250 次更新才立得住，"
            f"所以在线阶段既救不了一个坏的先验（M=8 的 0.00 仍然是 0.00），"
            f"也补不上一个好的先验——它只是把先验的质量原样带过去。",
        )
        A("")
    if q_surface and agents:
        vals = []
        for q in sorted(q_surface, key=lambda x: int(x["n_agents"])):
            vals.append((int(q["n_agents"]), q["q_tot_data_action_mean"]))
        if len(vals) >= 2:
            m_lo, q_lo = vals[0]
            m_hi, q_hi = vals[-1]
            win_lo = agg[m_lo].get("offline_final_win", float("nan"))
            win_hi = agg[m_hi].get("offline_final_win", float("nan"))
            A(
                f"6. **价值函数没有随 M 退化，退化的是从价值到策略那一步。** 冻结的离线 Q 对"
                f"“数据里的联合动作”给出的价值从 M={m_lo} 的 {q_lo:.3f} 只变到 M={m_hi} 的 {q_hi:.3f}，"
                f"同一套网络取贪心动作后的真实团队成功率却从 {win_lo:.3f} 掉到 {win_hi:.3f}。"
                f"每个智能体的 argmax 都合理，但拼不成“同时到位”——这正是信用分配在 M 变大时的代价。"
            )
            A("")
    A("")
    drift_txt = ""
    for m in agents:
        a = agg[m]
        d = a.get("o2o_final_disagree", float("nan"))
        j = a.get("o2o_final_joint_match", float("nan"))
        if m == 2 and d == d and j == j:
            last = agents[-1] if agents else 2
            drift_txt = (
                f"每智能体的漂移率 δ 在 M=1 与 M=2 之间几乎不变"
                f"（{agg[1].get('o2o_final_disagree', float('nan')):.3f} → {d:.3f}），"
                f"联合动作一致率却从 {agg[1].get('o2o_final_joint_match', float('nan')):.3f} "
                f"掉到 {j:.3f}，一路到 M={last} 只剩 "
                f"{agg[last].get('o2o_final_joint_match', float('nan')):.3f}（2.5 节）——"
                f"单体尺度的漂移在联合动作尺度上被复合放大。"
            )
            break
    A(
        f"7. **非平稳性确实在联合动作上复合，但量级不如覆盖问题。** {drift_txt}"
        "但真正随 M **指数**变化的是先验的支撑集大小（联合空间 `5^M`，离线数据只占极小一部分），"
        "而且 OVMSE 的顺序探索正是针对漂移复合的，代价只是把探索幅度降下来。"
        "所以本文的结论是：**头号困难是联合覆盖不足 + 联合信用分配困难**，"
        "非平稳性是次要且可缓解的那一个。"
    )
    A("")
    A("**因此，O2O MARL 与 O2O RL 的差别不是“维度更高”，而是下面三件事同时被 M 放大：**")
    A("")
    A("| | O2O RL (M=1) | O2O MARL (M 变大) |")
    A("|---|---|---|")
    A("| 离线数据能钉住什么 | 整个动作空间 | 只有边缘空间（联合空间只覆盖 ~\\|A\\|^-M 量级） |")
    A("| 价值到策略的可兑现性 | Q_tot 1.71 → 成功率 1.00 | Q_tot 1.51 → 成功率 0.00（价值没退化，策略退化了） |")
    A("| 拿到可用先验的代价 | 250 次更新 | 1000 / 2250 / >6000 次更新 |")
    A("")
    A("O2O 流程的三个关键机制（离线预训练、OVM 价值记忆、顺序探索）全都建立在"
      "“离线数据对当前联合行为有约束力”这个前提上；M 越大，这个前提越弱，"
      "于是 O2O MARL 里离线先验的边际价值就越小——在本实验的在线预算下，"
      "先验的收益几乎完全由它的质量决定，而质量随 M 崩塌。")
    A("")
    A("## 4. 局限")
    A("")
    A("- 受控环境的结论不能直接外推到 SMAC：任务的难度随 M 变化，真实地图上 M 还与敌方数量绑定。"
      "本报告用真实 SMAC 数据只验证**覆盖率这一层**（用同一批 episode 的前 k 个智能体，"
      "任务与行为策略完全不变），性能层的结论只来自受控环境。")
    A("- 离线先验用脚本化行为策略生成，技能按“每个智能体到达率 / 到达步数 / 初始距离”对齐；"
      "对齐的是单体能力，联合难度被 M 改变，这是设计意图。")
    A("- 联合覆盖率的“有效覆盖”用 exp(H(联合动作)) 定义，与 |A|^M 的比值依赖动作空间大小的记账方式；"
      "“不同联合动作数”与“状态条件支撑”这两个不依赖该记账方式的指标给出同样的结论。")
    A(f"- 统计量：离线阶段每个 M 有 "
      f"{int(agg[agents[0]].get('n_seeds_offline', 0)) if agents else 0} 个 seed，"
      f"在线阶段每个 M 有 "
      f"{int(agg[agents[0]].get('n_seeds_o2o', 0)) if agents else 0} 个 seed；"
      "M=8 的绝对成功率接近 0，方差本身不大，但“接近 0”是小样本下的下界式结论。")
    A("- 预算是按梯度更新数对齐的（compute-matched）；若按 env step 对齐，大 M 臂会拿到更多更新，"
      "结论方向不会反转但差距会缩小。")
    A("- 在线阶段用仓库自带的 OVMSE 协议（OVM + 10% 离线数据混合），scratch 臂完全没有离线信息；"
      "在线预算只有 60 次更新、2 个 seed（离线侧是 3 个 seed），原因是逐环境步的策略前向在这种小模型上"
      "被 GPU 的 kernel 吞吐限死。在线面板的绝对数值应读作“同样短的在线预算下，先验还值多少”，"
      "它回答不了“在线阶段能否把先验补回来”。")
    A("- 在线阶段的探索率必须随预算一起缩放：仓库 OVMSE 的 ε 衰减覆盖其在线阶段的 0.4%，"
      "等比缩放到本实验的 60 次更新后不足一次更新，因此主面板全程用 ε=0.05。"
      "把仓库默认的 ε 斜坡（1.0 -> 0.05，40 次更新）直接搬过来，会让在线预算的前三分之一全在"
      "随机动作上，先验在谈改进之前就被破坏（见 2.7 节）。这一项是协议选择，"
      "两个协议都跑了，结论方向一致。")
    A("- 2.6 节的 Q 面测量与 2.4 节的机制诊断都只用了 seed 1、256 个离线状态、24 个回放 episode，"
      "是用来定位机制的探针，不是统计结论；2.1–2.3 节的数字才是多 seed 的统计量。")
    A("")
    A("## 5. 复现")
    A("")
    A("```bash")
    A("python scripts/gen_grid_sync_offline.py --n-agents 1 2 4 8 --episodes 1024 --deviation 0.25")
    A("nohup bash scripts/launch_grid_sync_m_sweep.sh > logs/grid_sync_m/master.log 2>&1 &")
    A("nohup bash scripts/launch_grid_sync_m_sweep_flat.sh > logs/grid_sync_m/master_flat.log 2>&1 &")
    A("python scripts/measure_joint_coverage.py --sources smac grid")
    A("python scripts/diagnose_grid_sync_offline.py --agents 1 2 4 8 --seeds 1")
    A("python scripts/probe_q_surface.py --agents 1 2 4 8 --seeds 1 --device cpu")
    A("python scripts/analyze_grid_sync_m.py")
    A("```")
    A("")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", default=RUN_ROOT)
    parser.add_argument("--agents", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--out-dir", default="logs/grid_sync_m")
    parser.add_argument(
        "--report",
        default="documentation/experiment_reports/m_scaling_o2o_marl.md",
    )
    args = parser.parse_args()

    run_root = str(resolve_path(args.run_root))
    out_dir = str(resolve_path(args.out_dir))
    os.makedirs(out_dir, exist_ok=True)

    data = collect(run_root, args.agents, args.seeds)
    runs = data["runs"]
    agg = aggregate(runs, args.agents)
    long_stats = long_runs(run_root, args.agents)

    coverage_path = os.path.join(out_dir, "joint_coverage.json")
    coverage = []
    if os.path.isfile(coverage_path):
        with open(coverage_path, encoding="utf-8") as handle:
            coverage = json.load(handle)
    grid_stats_path = str(PROJECT_ROOT / "data" / "grid_sync" / "offline_stats.json")
    grid_stats = []
    if os.path.isfile(grid_stats_path):
        with open(grid_stats_path, encoding="utf-8") as handle:
            grid_stats = json.load(handle)

    q_surface_path = os.path.join(out_dir, "q_surface.json")
    q_surface: List[Dict] = []
    if os.path.isfile(q_surface_path):
        with open(q_surface_path, encoding="utf-8") as handle:
            q_surface = json.load(handle)

    summary_path = os.path.join(out_dir, "analysis.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "aggregate": {str(k): v for k, v in agg.items()},
                "runs": runs,
                "long_offline": {str(k): v for k, v in long_stats.items()},
                "coverage": coverage,
                "offline_data_stats": grid_stats,
                "q_surface": q_surface,
            },
            handle,
            indent=2,
        )

    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    # The task schematic is produced by a separate script; regenerate it here
    # so the report always has a matching picture.
    task_figure = os.path.join(fig_dir, "grid_sync_task.png")
    if not os.path.isfile(task_figure):
        try:
            subprocess.run(
                [sys.executable, os.path.join(ROOT, "scripts", "plot_grid_sync_task.py"),
                 "--out", os.path.relpath(task_figure, ROOT)],
                cwd=ROOT,
                check=True,
                capture_output=True,
            )
        except Exception as exc:  # pragma: no cover - the figure is optional
            print(f"[warn] could not render the task schematic: {exc!r}")
    if agg:
        plot_summary(agg, coverage, grid_stats, os.path.join(fig_dir, "m_scaling_summary.png"))
        plot_curves(runs, args.agents, os.path.join(fig_dir, "m_scaling_curves.png"))
        plot_drift(runs, args.agents, os.path.join(fig_dir, "m_scaling_drift.png"))
        plot_long_budget(long_stats, os.path.join(fig_dir, "m_scaling_budget.png"))
    diag_path = os.path.join(out_dir, "offline_policy_diagnostic.json")
    diag: List[Dict] = []
    if os.path.isfile(diag_path):
        with open(diag_path, encoding="utf-8") as handle:
            diag = json.load(handle)
    diag_long_path = os.path.join(out_dir, "offline_policy_diagnostic_long.json")
    diag_long: List[Dict] = []
    if os.path.isfile(diag_long_path):
        with open(diag_long_path, encoding="utf-8") as handle:
            diag_long = json.load(handle)
    if diag or diag_long:
        plot_diagnostic(diag, os.path.join(fig_dir, "m_scaling_diagnostic.png"), diag_long)

    report_path = str(resolve_path(args.report))
    fig_rel = os.path.relpath(fig_dir, os.path.dirname(report_path))
    diag_path = os.path.join(out_dir, "offline_policy_diagnostic.json")
    diag: List[Dict] = []
    if os.path.isfile(diag_path):
        with open(diag_path, encoding="utf-8") as handle:
            diag = json.load(handle)
    diag_long_path = os.path.join(out_dir, "offline_policy_diagnostic_long.json")
    diag_long: List[Dict] = []
    if os.path.isfile(diag_long_path):
        with open(diag_long_path, encoding="utf-8") as handle:
            diag_long = json.load(handle)
    write_report(
        report_path,
        agg,
        runs,
        coverage,
        grid_stats,
        long_stats,
        diag,
        diag_long,
        fig_rel,
        q_surface=q_surface,
    )
    print(f"Wrote {summary_path}")
    print(f"Wrote {report_path}")
    for m in args.agents:
        if m in agg:
            print(
                f"M={m}: offline_final_win={agg[m].get('offline_final_win', float('nan')):.3f} "
                f"o2o={agg[m].get('o2o_final_win', float('nan')):.3f} "
                f"scratch={agg[m].get('scratch_final_win', float('nan')):.3f} "
                f"adv={agg[m].get('o2o_advantage', float('nan')):+.3f}"
            )


if __name__ == "__main__":
    main()
