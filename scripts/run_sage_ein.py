"""Scheduler for the E-in structured-exploration arms on GPU 0.

Two runs, both on GPU 0 in parallel (two slots on one device):
  seq   -- one agent flips per step, uniformly random legal action.
           Isolates "one flip at a time" from the mode criterion.
  mode  -- seq plus the flip must keep the argmax skill of the window.

Baseline is the 12-04 uniform run; it is not re-run here.

Launch:
    setsid nohup /home/jxy/miniconda3/envs/marlr/bin/python \
        scripts/run_sage_ein.py > checkpoints/sage_ein_scheduler.log 2>&1 &
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/jxy/miniconda3/envs/marlr/bin/python"
GPUS = [0]
SLOTS_PER_GPU = 2
POLL_SECONDS = 60

RUNS = [
    ("5m_vs_6m", 1, "seq"),
    ("5m_vs_6m", 1, "mode"),
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def gpu_compute_pids() -> dict[int, set[int]]:
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout
    idx_out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout
    uuid_to_index = {}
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
    return ROOT / "checkpoints" / f"sage_ein_{arm}_{mapname}" / f"seed{seed}"


def is_done(mapname: str, seed: int, arm: str) -> bool:
    return (run_dir(mapname, seed, arm) / f"sage_decouple_online_seed{seed}.pt").exists()


def launch(mapname: str, seed: int, arm: str, gpu: int) -> subprocess.Popen:
    ckpt_dir = run_dir(mapname, seed, arm)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    overrides = [
        f"seed={seed}",
        f"checkpoint_dir={ckpt_dir.relative_to(ROOT)}",
        f"log_path={ckpt_dir.relative_to(ROOT)}/online.jsonl",
        f"system_name=SAGE-ein_{arm}_{mapname}_seed{seed}",
    ]
    cmd = [
        PYTHON, "train.py", "--config", f"configs/sage_ein_{arm}_{mapname}.yaml",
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
    slots: list[tuple[int, subprocess.Popen, tuple]] = []
    while queue or slots:
        for slot in list(slots):
            gpu, proc, run = slot
            code = proc.poll()
            if code is not None:
                log(f"finished gpu{gpu}: {run} exit={code}")
                if code != 0:
                    log(f"WARNING: nonzero exit for {run}; continuing queue")
                slots.remove(slot)
        if queue:
            pids = gpu_compute_pids()
            own = {proc.pid for _, proc, _ in slots}
            for gpu in GPUS:
                if not queue:
                    break
                occupied = sum(1 for g, _, _ in slots if g == gpu)
                if occupied >= SLOTS_PER_GPU:
                    continue
                foreign = pids.get(gpu, set()) - own
                if foreign:
                    log(f"gpu{gpu} has foreign pids {sorted(foreign)}; skipping")
                    continue
                while queue and is_done(*queue[0]):
                    log(f"skip (already complete): {queue[0]}")
                    queue.pop(0)
                if not queue:
                    break
                run = queue.pop(0)
                slots.append((gpu, launch(*run, gpu), run))
        time.sleep(POLL_SECONDS)
    log("all runs complete")


if __name__ == "__main__":
    main()
