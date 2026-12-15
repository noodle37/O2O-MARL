"""Detached GPU0 scheduler for the SE attribution experiments (A/B/C/D/E + exp2).

All trainings run sequentially on GPU0.
Stage 1: A (independent explore, instrumented, harvest source),
         B (single explore, instrumented).
Stage 2: C (single + corrective injection from A), D (single + ordinary
         injection from A), gated on A's harvest file; single_harvest
         (B rerun with harvest enabled, same config/seed as B).
Stage 3: E (single + corrective injection from single_harvest), gated on
         single_harvest's harvest file (~3h per run).
Exp2:    CPU rank-inversion pass triggered after each stage.

Resumable: a run whose final checkpoint exists is skipped, including runs that
finished outside this scheduler process. A GPU occupied by a foreign process is
left alone. A run whose harvest dependency is still missing after its producer
finished is skipped with a warning.

Launch:
    setsid nohup /home/jxy/miniconda3/envs/marlr/bin/python \
        scripts/run_se_validation.py > checkpoints/se_E_scheduler.log 2>&1 &
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/jxy/miniconda3/envs/marlr/bin/python"
GPUS = [0]
POLL_SECONDS = 60
HARVEST_A = ROOT / "checkpoints/se_exp_indep_3s/seed1/harvest.pkl"
HARVEST_B = ROOT / "checkpoints/se_exp_single_harvest_3s/seed1/harvest.pkl"

# arm, config, ckpt subdir, preferred gpu, stage, harvest dependency (None = no dep)
RUNS = [
    ("indep", "configs/se_exp_indep_3s.yaml", "checkpoints/se_exp_indep_3s/seed1", 0, 1, None),
    ("single", "configs/se_exp_single_3s.yaml", "checkpoints/se_exp_single_3s/seed1", 1, 1, None),
    ("C", "configs/se_exp_C_3s.yaml", "checkpoints/se_exp_C_3s/seed1", 0, 2, HARVEST_A),
    ("D", "configs/se_exp_D_3s.yaml", "checkpoints/se_exp_D_3s/seed1", 1, 2, HARVEST_A),
    ("single_harvest", "configs/se_exp_single_harvest_3s.yaml", "checkpoints/se_exp_single_harvest_3s/seed1", 0, 2, None),
    ("E", "configs/se_exp_E_3s.yaml", "checkpoints/se_exp_E_3s/seed1", 0, 3, HARVEST_B),
]
DEP_PRODUCER = {HARVEST_A: "indep", HARVEST_B: "single_harvest"}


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


def final_ckpt(run) -> Path:
    return ROOT / run[2] / "sage_globalkl_online_seed1.pt"


def is_done(run) -> bool:
    return final_ckpt(run).exists()


def launch(run, gpu: int) -> subprocess.Popen:
    arm, config, ckpt_sub, _, _, _ = run
    ckpt_dir = ROOT / ckpt_sub
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    overrides = [
        "seed=1",
        f"checkpoint_dir={ckpt_sub}",
        f"log_path={ckpt_sub}/online.jsonl",
        f"system_name=SE-exp_{arm}_3s_seed1",
    ]
    cmd = [PYTHON, "train.py", "--config", config, *overrides]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), WANDB_MODE="disabled")
    stdout = open(ckpt_dir / "stdout.log", "ab")
    log(f"launch gpu{gpu}: {arm} -> {ckpt_sub}")
    return subprocess.Popen(
        cmd, cwd=ROOT, env=env, stdout=stdout, stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def trigger_exp2(tag: str) -> subprocess.Popen:
    out = open(ROOT / "checkpoints" / f"se_rank_inv_{tag}.log", "ab")
    log(f"trigger exp2 rank-inversion pass ({tag})")
    return subprocess.Popen(
        [PYTHON, "scripts/run_se_rank_inversion.py", "--n-seeds", "16"],
        cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
    )


def main() -> None:
    finished: dict[str, int] = {}
    for run in RUNS:
        if is_done(run):
            finished[run[0]] = 0
    queue = [r for r in RUNS if not is_done(r)]
    log(f"queue: {[r[0] for r in queue]} (of {[r[0] for r in RUNS]})")
    slots: dict[int, tuple[subprocess.Popen, tuple]] = {}
    exp2_triggered = {1: False, 2: False, 3: False}
    while queue or slots:
        for gpu, (proc, run) in list(slots.items()):
            code = proc.poll()
            if code is not None:
                log(f"finished gpu{gpu}: {run[0]} exit={code}")
                if code != 0:
                    log(f"WARNING nonzero exit for {run[0]}; continuing")
                finished[run[0]] = code
                del slots[gpu]
        for run in list(queue):
            dep = run[5]
            if dep is not None and not dep.exists():
                producer = DEP_PRODUCER.get(dep)
                if producer is not None and producer in finished:
                    log(f"WARNING skipping {run[0]}: {producer} finished without producing {dep}")
                    queue.remove(run)
        for stage in (1, 2, 3):
            stage_runs = [r for r in RUNS if r[4] == stage]
            if not exp2_triggered[stage] and all(is_done(r) for r in stage_runs):
                exp2_triggered[stage] = True
                trigger_exp2(f"stage{stage}")
        if queue:
            # a run may have been completed by an earlier scheduler process
            for run in list(queue):
                if is_done(run):
                    log(f"already complete, skipping: {run[0]}")
                    queue.remove(run)
            pids = gpu_compute_pids()
            for gpu in GPUS:
                if gpu in slots:
                    continue
                if pids.get(gpu, set()):
                    continue
                # pick first launchable run for this gpu (dep met), prefer matching pref gpu
                pick = None
                for run in queue:
                    if run[5] is not None and not run[5].exists():
                        continue
                    if pick is None or run[3] == gpu:
                        pick = run
                        if run[3] == gpu:
                            break
                if pick is None:
                    continue
                queue.remove(pick)
                slots[gpu] = (launch(pick, gpu), pick)
        time.sleep(POLL_SECONDS)
    log("all runs complete")


if __name__ == "__main__":
    main()
