#!/usr/bin/env python
"""Generate the 2026-12-10 online configs with the paper's Sequential Exploration.

Paper SE (arXiv:2410.19450, Algorithm 2) is epsilon_dec,t = epsilon_t / N: every
agent independently explores with probability epsilon_t / N.  In this repo that
is sequential_explore: false.  The 2026-12-07 arms set it to true, which is the
coordinated variant (one explorer per step); see
documentation/ovmse_se_exploration_variants_20261210.md.

Bases:
  ovmse_epsn_<map>     <- configs/online_20261207_ovmse_se_<map>.yaml
  globalkl_epsn_<map>  <- configs/online_20261207_globalkl_<map>.yaml
Everything else (start checkpoint, protocol, schedule) is copied unchanged.
"""

from __future__ import annotations

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

HEADER_OVMSE = """# OVMSE online tuning with the paper's Sequential Exploration, {map} (CFCQL Medium).
# Paper SE = Algorithm 2 of arXiv:2410.19450: epsilon_dec,t = epsilon_t / N, every
# agent independently explores with probability epsilon_t / N.  In this repo that
# is system.sequential_explore: false.  sequential_explore: true is the coordinated
# variant (one explorer per step, the others greedy) and is not the paper's SE --
# see documentation/ovmse_se_exploration_variants_20261210.md.
# Same start checkpoint and protocol as configs/online_20261207_ovmse_se_{map}.yaml;
# the only difference is the exploration rule.
# Online budget: 3,000,000 env steps, 32 evaluation episodes every 10,000 steps.
"""

HEADER_GLOBALKL = """# Global offline-KL protection with the paper's Sequential Exploration, {map}.
# Paper SE = epsilon_dec,t = epsilon_t / N per agent (arXiv:2410.19450, Algorithm 2),
# which is sage.sequential_explore: false here.  Same start checkpoint and protocol
# as configs/online_20261207_globalkl_{map}.yaml, with the switch written out.
# Online budget: 3,000,000 env steps, 32 evaluation episodes every 10,000 steps.
"""


def build(map_name: str, arm: str) -> tuple[str, str]:
    if arm == "ovmse_epsn":
        base = f"configs/online_20261207_ovmse_se_{map_name}.yaml"
        header = HEADER_OVMSE.format(map=map_name)
        body = open(os.path.join(ROOT, base), encoding="utf-8").read()
        body = re.sub(r"^#.*\n", "", body, flags=re.MULTILINE)
        body = body.replace("sequential_explore: true", "sequential_explore: false")
        body = body.replace(
            f"checkpoint_dir: checkpoints/online_20261207/ovmse_se/{map_name}/seed1",
            f"checkpoint_dir: checkpoints/online_20261210/ovmse_epsn/{map_name}/seed1",
        )
        body = body.replace(
            f"log_path: logs/online_20261207/ovmse_se_{map_name}/online.jsonl",
            f"log_path: logs/online_20261210/ovmse_epsn_{map_name}/online.jsonl",
        )
        body = body.replace(
            f"system_name: online-20261207 ovmse SE {map_name} seed1",
            f"system_name: online-20261210 ovmse eps/N {map_name} seed1",
        )
        out = f"configs/online_20261210_ovmse_epsn_{map_name}.yaml"
    else:
        base = f"configs/online_20261207_globalkl_{map_name}.yaml"
        header = HEADER_GLOBALKL.format(map=map_name)
        body = open(os.path.join(ROOT, base), encoding="utf-8").read()
        body = re.sub(r"^#.*\n", "", body, flags=re.MULTILINE)
        body = body.replace("\nsage:\n", "\n  sequential_explore: false\nsage:\n", 1)
        body = body.replace(
            "  eval_feedback: false\n", "  eval_feedback: false\n  sequential_explore: false\n", 1
        )
        body = body.replace(
            f"checkpoint_dir: checkpoints/online_20261207/globalkl/{map_name}/seed1",
            f"checkpoint_dir: checkpoints/online_20261210/globalkl_epsn/{map_name}/seed1",
        )
        body = body.replace(
            f"log_path: logs/online_20261207/globalkl_{map_name}/online.jsonl",
            f"log_path: logs/online_20261210/globalkl_epsn_{map_name}/online.jsonl",
        )
        body = body.replace(
            f"system_name: online-20261207 globalkl {map_name} seed1",
            f"system_name: online-20261210 globalkl eps/N {map_name} seed1",
        )
        out = f"configs/online_20261210_globalkl_epsn_{map_name}.yaml"
    text = header + body.lstrip("\n")
    return out, text


def main() -> None:
    for map_name in ("5m_vs_6m", "3s_vs_5z", "6h_vs_8z"):
        for arm in ("ovmse_epsn", "globalkl_epsn"):
            out, text = build(map_name, arm)
            with open(os.path.join(ROOT, out), "w", encoding="utf-8") as handle:
                handle.write(text)
            print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
