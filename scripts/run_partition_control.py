#!/usr/bin/env python3
"""Detached scheduler for the SAGE partition-semantics control experiment.

Runs, in order:

  1. the teammate recheck: the teammate partition with the current workspace,
     cut at 300k steps, compared point by point with the earlier teammate run
     to decide whether that earlier log can be reused as the teammate
     condition.
  2. the control run: the observation k-means partition, cut at 2M steps.

Both runs use one GPU and are launched detached (nohup, new session), so they
survive the scheduler exiting. A run whose final checkpoint already exists is
skipped, and a run that dies is retried once.

Launch:
    setsid nohup /home/jxy/miniconda3/envs/marlr/bin/python \
        scripts/run_partition_control.py > logs/partition_control_scheduler.log 2>&1 &
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/jxy/miniconda3/envs/marlr/bin/python"
GPU = 1
POLL_SECONDS = 30
RETRIES = 2

RUNS = [
    {
        "name": "teammate_recheck",
        "config": "configs/sage_partition_teammate_5m_vs_6m.yaml",
        "overrides": [
            "seed=1",
            "stop_at=300000",
            "checkpoint_dir=checkpoints/sage_partition_teammate_reuse_check/seed1",
            "log_path=checkpoints/sage_partition_teammate_reuse_check/seed1/online.jsonl",
            "system_name=SAGE-partition_teammate_recheck_5m_vs_6m_seed1",
        ],
        "done": "checkpoints/sage_partition_teammate_reuse_check/seed1/sage_decouple_online_seed1.pt",
        "stdout": "checkpoints/sage_partition_teammate_reuse_check/seed1/stdout.log",
    },
    {
        "name": "obskmeans",
        "config": "configs/sage_partition_obskmeans_5m_vs_6m.yaml",
        "overrides": [
            "seed=1",
        ],
        "done": "checkpoints/sage_partition_obskmeans_5m_vs_6m/seed1/sage_decouple_online_seed1.pt",
        "stdout": "checkpoints/sage_partition_obskmeans_5m_vs_6m/seed1/stdout.log",
    },
]


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def launch(run: dict) -> subprocess.Popen:
    stdout_path = ROOT / run["stdout"]
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [PYTHON, "train.py", "--config", run["config"], *run["overrides"]]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(GPU), WANDB_MODE="disabled")
    handle = open(stdout_path, "ab")
    log(f"launch {run['name']}: {' '.join(cmd)}")
    return subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def main() -> None:
    for run in RUNS:
        if (ROOT / run["done"]).exists():
            log(f"skip (already complete): {run['name']}")
            continue
        for attempt in range(1, RETRIES + 1):
            proc = launch(run)
            while True:
                code = proc.poll()
                if code is not None:
                    break
                time.sleep(POLL_SECONDS)
            if code == 0:
                log(f"finished {run['name']} exit=0")
                break
            log(f"WARNING: {run['name']} exited with code {code} (attempt {attempt})")
            if attempt == RETRIES:
                log(f"giving up on {run['name']}")
        else:
            continue
    log("all runs complete")


if __name__ == "__main__":
    main()
