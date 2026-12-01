#!/usr/bin/env python3
# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Progress monitor for the transfer-family runs on 5m_vs_6m.

Reads the online.jsonl of every arm and prints, per arm, the latest
evaluation plus the scheme-specific reuse weights -- the reuse weight is the
direct read-out of the selective-transfer mechanism, so it says whether the
offline knowledge is being kept or released.

Usage:
  python scripts/monitor_transfer_family.py --root checkpoints/transfer_family_5m_vs_6m_<tag>
  python scripts/monitor_transfer_family.py --root <tag-dir> --every 300
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

# Per-scheme fields worth watching: the reuse weights and the loss terms.
FIELDS = {
    "dskt": ["w_ind_mean", "w_team_mean", "loss_ind", "loss_team"],
    "dpd": ["w_ind_mean", "w_team_mean", "loss_ind", "loss_team"],
    "crp": ["w_ind_mean", "w_team_mean", "loss_ind", "loss_role"],
    "damt": ["w_ind_mean", "w_team_mean", "loss_ind", "loss_team"],
}
ARMS = ("dskt", "dpd", "crp", "damt", "full_td")


def read_rows(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def latest_with_fields(rows: list[dict], prefix: str, keys: list[str]) -> dict:
    """The most recent evaluation row that carries the scheme's fields.

    The training statistics reach the log as interval averages, so the field
    is ``<prefix>/<key>_interval_mean``; the plain name is accepted as a
    fallback.
    """

    def has(row: dict) -> bool:
        return all(
            f"{prefix}/{k}_interval_mean" in row or f"{prefix}/{k}" in row
            for k in keys
        )

    for row in reversed(rows):
        if has(row):
            return row
    return rows[-1] if rows else {}


def fmt(row: dict, key: str, default="-"):
    for candidate in (key, f"{key}_interval_mean"):
        value = row.get(candidate)
        if value is not None:
            return f"{value:.4f}" if isinstance(value, float) else str(value)
    return default


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="run root directory")
    parser.add_argument("--every", type=int, default=0, help="refresh every N seconds")
    parser.add_argument(
        "--arms", nargs="*", default=list(ARMS), help="which arms to show"
    )
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_absolute():
        root = Path.cwd() / root

    while True:
        print(f"\n=== {time.strftime('%H:%M:%S')}  {root} ===")
        header = f"{'arm':10s} {'t_env':>10s} {'win_rate':>9s} {'mean_ret':>9s}"
        print(header)
        print("-" * len(header))
        for arm in args.arms:
            seed_dirs = sorted((root / arm).glob("seed*")) if (root / arm).is_dir() else []
            if not seed_dirs:
                print(f"{arm:10s} {'(未开始)':>10s}")
                continue
            for seed_dir in seed_dirs:
                rows = read_rows(seed_dir / "online.jsonl")
                if not rows:
                    print(f"{arm:10s} {'(等待首轮评估)':>10s}")
                    continue
                row = rows[-1]
                print(
                    f"{arm + '/' + seed_dir.name:10s} "
                    f"{fmt(row, 't_env'):>10s} "
                    f"{fmt(row, 'evaluation/win_rate'):>9s} "
                    f"{fmt(row, 'evaluation/mean_episode_return'):>9s}"
                )
                prefix = arm if arm in FIELDS else None
                if prefix:
                    row = latest_with_fields(rows, prefix, FIELDS[prefix])
                    parts = [
                        f"{k}={fmt(row, f'{prefix}/{k}')}" for k in FIELDS[prefix]
                    ]
                    print(f"{'':10s} {' '.join(parts)}")
        if args.every <= 0:
            return 0
        time.sleep(args.every)


if __name__ == "__main__":
    raise SystemExit(main())
