"""Experiment 2: counterfactual rank-inversion on the SE-experiment checkpoints.

Runs scripts/verify_local_rank_inversion.py (frozen checkpoint, same-state forced
action + greedy continuation, Q_tot order vs return order) on every available
checkpoint of arms A/B/C/D. CPU only (the probe forces device=cpu), so it does not
compete with the training GPUs. Idempotent: an existing output JSON is skipped.

Usage:
    python scripts/run_se_rank_inversion.py            # process all available ckpts
    python scripts/run_se_rank_inversion.py --n-seeds 16
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/jxy/miniconda3/envs/marlr/bin/python"
OUT_DIR = ROOT / "logs" / "se_rank_inv"

ARMS = [
    ("indep", "configs/se_exp_indep_3s.yaml", "checkpoints/se_exp_indep_3s/seed1"),
    ("single", "configs/se_exp_single_3s.yaml", "checkpoints/se_exp_single_3s/seed1"),
    ("C", "configs/se_exp_C_3s.yaml", "checkpoints/se_exp_C_3s/seed1"),
    ("D", "configs/se_exp_D_3s.yaml", "checkpoints/se_exp_D_3s/seed1"),
    ("single_harvest", "configs/se_exp_single_harvest_3s.yaml", "checkpoints/se_exp_single_harvest_3s/seed1"),
    ("E", "configs/se_exp_E_3s.yaml", "checkpoints/se_exp_E_3s/seed1"),
]


def ckpt_tag(path: Path) -> str:
    m = re.search(r"_t(\d+)\.pt$", path.name)
    if m:
        return f"t{int(m.group(1))}"
    if path.name.endswith("_best.pt"):
        return "best"
    return "final"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=16)
    ap.add_argument("--seed0", type=int, default=1)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    for arm, config, ckpt_dir in ARMS:
        d = ROOT / ckpt_dir
        if not d.exists():
            continue
        for ckpt in sorted(d.glob("sage_globalkl_online_seed1*.pt")):
            tag = ckpt_tag(ckpt)
            out = OUT_DIR / f"{arm}_{tag}.json"
            if out.exists():
                continue
            jobs.append((arm, config, ckpt, out))
    print(f"[rank-inv] {len(jobs)} checkpoint probes pending", flush=True)
    for arm, config, ckpt, out in jobs:
        cmd = [
            PYTHON, "scripts/verify_local_rank_inversion.py",
            "--config", config,
            "--checkpoint", str(ckpt.relative_to(ROOT)),
            "--n-seeds", str(args.n_seeds),
            "--seed0", str(args.seed0),
            "--out", str(out.relative_to(ROOT)),
        ]
        print(f"[rank-inv] {arm} {ckpt.name} -> {out.name}", flush=True)
        res = subprocess.run(cmd, cwd=ROOT)
        if res.returncode != 0:
            print(f"[rank-inv] WARNING nonzero exit for {arm} {ckpt.name}", flush=True)
    print("[rank-inv] pass complete", flush=True)


if __name__ == "__main__":
    main()
