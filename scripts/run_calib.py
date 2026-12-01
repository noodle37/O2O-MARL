#!/usr/bin/env python
"""Run the calibrated team reuse (CTR) experiment.

Usage:
    python scripts/run_calib.py --config configs/calib_5m_vs_6m.yaml
    python scripts/run_calib.py --config configs/calib_5m_vs_6m.yaml seed=2 \\
        calib.n_interventions=500
"""

from __future__ import annotations

import argparse
import os
import sys

from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.paths import ensure_project_root  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a yaml under configs/")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Hydra-style overrides, e.g. seed=2 calib.n_interventions=500",
    )
    args = parser.parse_args()

    ensure_project_root()
    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    cfg = OmegaConf.to_container(cfg, resolve=True)

    from calib.runner import run

    run(cfg)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
