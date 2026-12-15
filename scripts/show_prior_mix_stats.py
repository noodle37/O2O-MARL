"""Print the prior-mix exploration statistics of an online jsonl.

Usage:
    python scripts/show_prior_mix_stats.py <path to online.jsonl>
"""

from __future__ import annotations

import json
import sys

KEYS = (
    "sage/prior_mix_js_mean",
    "sage/prior_mix_gate_mean",
    "sage/prior_mix_eps_mean",
    "sage/prior_mix_explored_mean",
    "sage/prior_mix_beta_mean",
    "sage/prior_mix_q_gap_mean",
    "sage/prior_mix_decisions",
)


def main(path: str) -> None:
    header = (
        "t_env",
        "js",
        "gate",
        "eps",
        "explored",
        "beta",
        "q_gap",
        "decisions",
    )
    print(
        "%-10s %-9s %-8s %-10s %-10s %-8s %-9s %s"
        % (header[0], header[1], header[2], header[3], header[4], header[5], header[6], header[7])
    )
    for line in open(path):
        row = json.loads(line)
        if "sage/prior_mix_js_mean" not in row:
            continue
        values = [f"{row.get(key, float('nan')):.6f}" for key in KEYS]
        print(
            "%-10s %-9s %-8s %-10s %-10s %-8s %-9s %s"
            % (row.get("t_env"), values[0], values[1], values[2], values[3],
               values[4], values[5], values[6])
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: show_prior_mix_stats.py <online.jsonl>")
    main(sys.argv[1])
