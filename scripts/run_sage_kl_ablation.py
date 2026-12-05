"""Detached scheduler for the skill-free KL ablation (4 runs).

Arms: none (no protection) and global (global offline-KL, eta x10), both on the
plain CFCQL base with no discovery/skill/signal. Maps: 5m_vs_6m, 6h_vs_8z, seed1.
One training per GPU; a GPU occupied by a foreign process is left alone.
Resumable: a run whose final checkpoint already exists is skipped.

Launch:
    setsid nohup /home/jxy/miniconda3/envs/marlr/bin/python \
        scripts/run_sage_kl_ablation.py > checkpoints/sage_kl_ablation_scheduler.log 2>&1 &
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/jxy/miniconda3/envs/marlr/bin/python"
GPUS = [0, 1]
POLL_SECONDS = 60

RUNS = [
    (mapname, seed, arm)
    for mapname in ("5m_vs_6m", "6h_vs_8z")
    for seed in (1,)
    for arm in ("none", "global")
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def gpu_compute_pids() -> dict[int, set[int]]:
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout
    uuid_to_index = {}
    idx_out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout
    for line in idx_out.strip().splitlines():
        idx, uuid = [p.strip() for p in line.split(",")]
        uuid_to_index[uuid] = int(idx)
    pids: dict[int, set[int]] = {g: set() for g in GPUS}
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        uuid, pid = [p.strip() for p in line.split(",")]
        idx = uuid_to_index.get(uuid)
        if idx in pids:
            pids[idx].add(int(pid))
    return pids


def run_dir(mapname: str, seed: int, arm: str) -> Path:
    return ROOT / "checkpoints" / f"sage_val_{arm}_{mapname}" / f"seed{seed}"


def is_done(mapname: str, seed: int, arm: str) -> bool:
    return (run_dir(mapname, seed, arm) / f"sage_globalkl_online_seed{seed}.pt").exists()


def launch(mapname: str, seed: int, arm: str, gpu: int) -> subprocess.Popen:
    ckpt_dir = run_dir(mapname, seed, arm)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    overrides = [
        f"seed={seed}",
        f"checkpoint_dir={ckpt_dir.relative_to(ROOT)}",
        f"log_path={ckpt_dir.relative_to(ROOT)}/online.jsonl",
        f"system_name=SAGE-val_{arm}_{mapname}_seed{seed}",
    ]
    cmd = [
        PYTHON, "train.py", "--config", f"configs/sage_val_{arm}_{mapname}.yaml",
        *overrides,
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), WANDB_MODE="disabled")
    stdout = open(ckpt_dir / "stdout.log", "ab")
    log(f"launch gpu{gpu}: {arm} {mapname} seed{seed} -> {ckpt_dir.relative_to(ROOT)}")
    return subprocess.Popen(
        cmd, cwd=ROOT, env=env, stdout=stdout, stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def main() -> None:
    queue = [r for r in RUNS if not is_done(*r)]
    log(f"queue: {len(queue)} runs pending (of {len(RUNS)})")
    slots: dict[int, tuple[subprocess.Popen, tuple]] = {}
    while queue or slots:
        for gpu, (proc, run) in list(slots.items()):
            code = proc.poll()
            if code is not None:
                log(f"finished gpu{gpu}: {run} exit={code}")
                if code != 0:
                    log(f"WARNING: nonzero exit for {run}; continuing queue")
                del slots[gpu]
        if queue:
            pids = gpu_compute_pids()
            for gpu in GPUS:
                if not queue:
                    break
                if gpu in slots:
                    continue
                foreign = pids.get(gpu, set())
                if foreign:
                    continue
                while queue and is_done(*queue[0]):
                    log(f"skip (already complete): {queue[0]}")
                    queue.pop(0)
                if not queue:
                    break
                run = queue.pop(0)
                slots[gpu] = (launch(*run, gpu), run)
        time.sleep(POLL_SECONDS)
    log("all runs complete")


if __name__ == "__main__":
    main()
