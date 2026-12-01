#!/usr/bin/env python3
"""Organise the results of the two completed control arms (crp, dskt).

Reads the online.jsonl of each arm and prints the tables used in the report:
the return/win-rate trajectory, the checkpoint summary, the Q-calibration
diagnostics and the scheme-specific reuse diagnostics.
"""
import json
import math
from pathlib import Path

ROOT = Path("checkpoints/transfer_family_5m_vs_6m_20261117_0050")
ARMS = ("crp", "dskt")
BUCKETS = 10  # 3,000,000 steps / 10 buckets


def load(arm):
    p = ROOT / arm / "seed1" / "online.jsonl"
    return [json.loads(l) for l in p.open() if l.strip()]


def f(row, key, default=float("nan")):
    v = row.get(key, default)
    return v


def bucket_stats(rows, n=BUCKETS):
    """Mean over the evaluations inside each of n equal step buckets."""
    tmax = max(r["t_env"] for r in rows)
    width = tmax / n
    out = []
    for i in range(n):
        lo, hi = i * width, (i + 1) * width
        sel = [r for r in rows if lo < r["t_env"] <= hi] or [
            r for r in rows if abs(r["t_env"] - lo) < 1e-6
        ]
        if not sel:
            out.append(None)
            continue
        out.append(
            {
                "lo": lo,
                "hi": hi,
                "n": len(sel),
                "ret": sum(f(r, "evaluation/mean_episode_return") for r in sel) / len(sel),
                "win": sum(f(r, "evaluation/win_rate") for r in sel) / len(sel),
                "q": sum(f(r, "evaluation/mean_q_tot") for r in sel) / len(sel),
                "std": sum(f(r, "evaluation/q_std") for r in sel) / len(sel),
            }
        )
    return out


def main():
    report = {}
    for arm in ARMS:
        rows = load(arm)
        base = rows[0]
        last = rows[-1]
        finite = [r for r in rows if not math.isnan(f(r, "evaluation/mean_q_tot"))]
        best = max(finite, key=lambda r: f(r, "evaluation/mean_episode_return"))
        best_win = max(finite, key=lambda r: f(r, "evaluation/win_rate"))

        diag_prefix = arm
        diag_keys = sorted(
            k for k in rows[-1] if k.startswith(diag_prefix + "/")
        )

        print(f"\n{'=' * 78}\n{arm.upper()}\n{'=' * 78}")
        print(
            f"  evals={len(rows)}  t_env: {rows[0]['t_env']:.0f} -> {last['t_env']:.0f}"
        )
        print(f"  teacher init (t_env=0) : ret={f(base,'evaluation/mean_episode_return'):.3f} "
              f"win={f(base,'evaluation/win_rate'):.4f} q={f(base,'evaluation/mean_q_tot'):.3f}")
        print(f"  best by return         : ret={f(best,'evaluation/mean_episode_return'):.3f} "
              f"win={f(best,'evaluation/win_rate'):.4f} @ t_env={best['t_env']:.0f}")
        print(f"  best by win rate       : win={f(best_win,'evaluation/win_rate'):.4f} "
              f"ret={f(best_win,'evaluation/mean_episode_return'):.3f} @ t_env={best_win['t_env']:.0f}")
        print(f"  last eval              : ret={f(last,'evaluation/mean_episode_return'):.3f} "
              f"win={f(last,'evaluation/win_rate'):.4f} q={f(last,'evaluation/mean_q_tot'):.3f}")

        print(f"\n  -- trajectory (mean over {BUCKETS} equal step buckets) --")
        print(f"  {'window':>18s} {'n':>4s} {'ret':>8s} {'win':>8s} {'q_tot':>9s} {'q_std':>8s}")
        for b in bucket_stats(rows):
            if b is None:
                continue
            print(f"  {b['lo']:>8.0f}-{b['hi']:<9.0f} {b['n']:>4d} {b['ret']:>8.3f} "
                  f"{b['win']:>8.4f} {b['q']:>9.3f} {b['std']:>8.3f}")

        print(f"\n  -- Q calibration / ranking diagnostics --")
        for k in [
            "evaluation/q_bias",
            "evaluation/q_bias_median",
            "evaluation/q_overestimate_rate",
            "evaluation/q_underestimate_rate",
            "evaluation/q_kendall_tau",
            "evaluation/offline_q_kendall_tau",
            "evaluation/greedy_action_disagree_rate",
            "evaluation/residual_sign_disagree_frac",
            "evaluation/joint_action_match_rate",
            "evaluation/calibrated_holdout_mae",
        ]:
            if k in base:
                print(f"  {k:<45s} init={f(base,k):>10.4f}  last={f(last,k):>10.4f}")

        print(f"\n  -- {arm} mechanism diagnostics (interval means) --")
        for k in diag_keys:
            vals = [f(r, k) for r in rows if k in r]
            vals = [v for v in vals if not math.isnan(v)]
            if not vals:
                continue
            print(f"  {k:<48s} first={vals[0]:>12.5f}  last={vals[-1]:>12.5f}  "
                  f"mean={sum(vals)/len(vals):>12.5f}")

        report[arm] = {
            "n_evals": len(rows),
            "t_env_end": last["t_env"],
            "init_ret": f(base, "evaluation/mean_episode_return"),
            "init_win": f(base, "evaluation/win_rate"),
            "best_ret": f(best, "evaluation/mean_episode_return"),
            "best_ret_t": best["t_env"],
            "best_win": f(best_win, "evaluation/win_rate"),
            "best_win_t": best_win["t_env"],
            "last_ret": f(last, "evaluation/mean_episode_return"),
            "last_win": f(last, "evaluation/win_rate"),
            "buckets": bucket_stats(rows),
            "diag": {k: (lambda v: (v[0], v[-1], sum(v) / len(v)))(
                [f(r, k) for r in rows if k in r and not math.isnan(f(r, k))]
            ) for k in diag_keys},
        }

    # ---- head-to-head ----
    print(f"\n{'=' * 78}\nCRP vs DSKT (both share the same frozen offline teacher)\n{'=' * 78}")
    print(f"  {'metric':<34s} {'crp':>14s} {'dskt':>14s}")
    for label, key in [
        ("teacher-init return", "init_ret"),
        ("teacher-init win rate", "init_win"),
        ("best return", "best_ret"),
        ("best win rate", "best_win"),
        ("last return", "last_ret"),
        ("last win rate", "last_win"),
    ]:
        c, d = report["crp"][key], report["dskt"][key]
        print(f"  {label:<34s} {c:>14.4f} {d:>14.4f}")
    print(f"  {'best-return t_env':<34s} {report['crp']['best_ret_t']:>14.0f} "
          f"{report['dskt']['best_ret_t']:>14.0f}")

    out = Path("logs/transfer_family_5m_vs_6m_20261117_0050/control_arms_summary.json")
    out.write_text(json.dumps(report, indent=2, default=float))
    print(f"\n  machine-readable summary -> {out}")


if __name__ == "__main__":
    main()
