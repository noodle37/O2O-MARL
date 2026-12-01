#!/usr/bin/env python
"""Summarise online.jsonl runs for the migrated ROAD / DARE / ENOTO (+ MaPEX) pipelines.

Walks checkpoints/ for every `online.jsonl` belonging to a road/dare/enoto/mapex
run and reports final + best evaluation return, so the migration status of each
algorithm x map can be judged at a glance.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

KEY_RETURN = "evaluation/mean_episode_return"
KEY_WIN = "evaluation/win_rate"
KEY_STEPS = "evaluation/training_steps"
KEY_TENV = "t_env"

ALGO_KEYS = ("road", "dare", "enoto", "mapex", "macal")


def load(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def summarize(path: str) -> dict | None:
    rows = load(path)
    returns = [r[KEY_RETURN] for r in rows if KEY_RETURN in r]
    if not returns:
        return None
    wins = [r[KEY_WIN] for r in rows if KEY_WIN in r]
    steps = [r[KEY_STEPS] for r in rows if KEY_STEPS in r]
    tenv = [r[KEY_TENV] for r in rows if KEY_TENV in r]
    best_idx = max(range(len(returns)), key=lambda i: returns[i])
    return {
        "n_eval": len(returns),
        "final": returns[-1],
        "best": returns[best_idx],
        "best_step": steps[best_idx] if best_idx < len(steps) else None,
        "final_step": steps[-1] if steps else None,
        "final_tenv": tenv[-1] if tenv else None,
        "final_win": wins[-1] if wins else None,
        "mean_last10": sum(returns[-10:]) / min(10, len(returns)),
    }


def find_jsonl(root: str) -> list[str]:
    hits = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            if fn == "online.jsonl":
                hits.append(os.path.join(dirpath, fn))
    return sorted(hits)


def label_for(path: str, ckpt_root: str) -> tuple[str, str]:
    """Return (run_label, seed_label) for a given online.jsonl path."""
    rel = os.path.relpath(path, ckpt_root)
    parts = rel.split(os.sep)
    # seed dir is the segment right after an algo-ish run dir
    seed = "-"
    for i, p in enumerate(parts):
        if p.startswith("seed") and i + 1 < len(parts):
            seed = p
            break
    # run label = up to the segment before the seed dir
    run_parts = []
    for p in parts:
        if p.startswith("seed"):
            break
        run_parts.append(p)
    run = "/".join(run_parts)
    return run, seed


def main() -> int:
    ckpt_root = os.path.join(ROOT, "checkpoints")
    rows: list[tuple[str, str, str, dict]] = []

    for path in find_jsonl(ckpt_root):
        rel = os.path.relpath(path, ckpt_root).lower()
        if not any(k in rel for k in ALGO_KEYS):
            continue
        s = summarize(path)
        if not s:
            continue
        run, seed = label_for(path, ckpt_root)
        rows.append((run, seed, os.path.relpath(path, ckpt_root), s))

    hdr = (f"{'run':<44} {'seed':<7} {'evals':>6} {'final_ret':>10} {'best_ret':>10} "
           f"{'last10_avg':>11} {'win':>6} {'final_step':>11}")
    print(hdr)
    print("-" * len(hdr))
    for run, seed, _rel, s in sorted(rows):
        win = s["final_win"] if s["final_win"] is not None else float("nan")
        step = s["final_step"] if s["final_step"] is not None else -1
        print(f"{run:<44} {seed:<7} {s['n_eval']:>6} {s['final']:>10.3f} "
              f"{s['best']:>10.3f} {s['mean_last10']:>11.3f} {win:>6.2f} {step:>11.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
