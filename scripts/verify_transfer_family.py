#!/usr/bin/env python3
# Copyright 2023 InstaDeep Ltd. All rights reserved.

"""Family-level checks for the four selective-transfer schemes.

The four schemes answer the same research question in four different ways.
Two things have to hold for the comparison to be meaningful:

  1. **they are genuinely independent implementations.**  A scheme must not
     reach into another scheme's package for its selection weights or its
     transfer losses -- otherwise changing one scheme would change another,
     and the comparison would stop being a clean single-variable experiment.
     This is checked statically, from the import graph.
  2. **they share only the plumbing.**  Everything they have in common --
     the two networks, the frozen teacher, the QMIX TD loss -- has to live in
     the shared layer, and every scheme has to implement its own transfer
     hook.

On top of that the script checks the invariants that must hold for all four:
the factory builds them, the teacher stays frozen, the reuse weights stay in
[0, 1], and the reported losses are finite.

Run:  python scripts/verify_transfer_family.py
"""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qmix.dual_level import DualLevelTransferLearner  # noqa: E402
from training.factory import _TRANSFER_LEARNER_TYPES, build_learner  # noqa: E402

SCHEMES = ("dskt", "dpd", "crp", "damt")

FAILURES = []


def check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


# ----------------------------------------------------------------------
# 1. the schemes do not reach into each other
# ----------------------------------------------------------------------
def _imports_of(package: str) -> set[str]:
    """Top-level modules imported by the files of one scheme package."""
    found: set[str] = set()
    for path in (ROOT / package).glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.level:  # relative import inside the package
                    continue
                if node.module:
                    found.add(node.module.split(".")[0])
    return found


def test_schemes_are_independent() -> None:
    for scheme in SCHEMES:
        pkg = ROOT / scheme
        if not pkg.is_dir():
            check(f"independence: the {scheme} package exists", False)
            continue
        imported = _imports_of(scheme)
        others = {s for s in SCHEMES if s != scheme}
        leaked = imported & others
        check(
            f"independence: {scheme} does not import another scheme",
            not leaked,
            f"leaked={sorted(leaked)}" if leaked else "",
        )
        shared = imported & {"qmix"}
        check(
            f"independence: {scheme} only borrows the shared mechanical layer",
            bool(shared),
            f"shared={sorted(shared)}",
        )


# ----------------------------------------------------------------------
# 2. every scheme implements its own transfer hook
# ----------------------------------------------------------------------
def test_each_scheme_has_own_hook() -> None:
    for scheme in SCHEMES:
        cls = _TRANSFER_LEARNER_TYPES.get(scheme)
        if cls is None:
            check(f"hook: {scheme} is registered", False)
            continue
        check(
            f"hook: {scheme} is registered and subclasses the shared base",
            issubclass(cls, DualLevelTransferLearner),
            f"class={cls.__name__}",
        )
        check(
            f"hook: {scheme} overrides the transfer hook",
            "_knowledge_transfer" in cls.__dict__,
            f"class={cls.__name__}",
        )
        check(
            f"hook: {scheme} declares its own checkpoint stem",
            getattr(cls, "checkpoint_stem", None) == scheme,
            f"stem={getattr(cls, 'checkpoint_stem', None)}",
        )


# ----------------------------------------------------------------------
# 3. the factory builds all of them and the shared invariants hold
# ----------------------------------------------------------------------
def _synthetic_batch(
    b: int, t: int, n: int, obs_dim: int, state_dim: int, n_actions: int, seed: int
) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "obs": torch.randn(b, t, n, obs_dim, generator=g),
        "actions": torch.randint(0, n_actions, (b, t, n, 1), generator=g),
        "state": torch.randn(b, t, state_dim, generator=g),
        "avail_actions": torch.ones(b, t, n, n_actions, dtype=torch.bool),
        "reward": torch.randn(b, t, 1, generator=g),
        "terminated": torch.zeros(b, t, 1),
        "filled": torch.ones(b, t, 1),
    }


def test_factory_and_invariants() -> None:
    import copy

    b, t, n, obs_dim, state_dim, n_actions = 3, 5, 2, 4, 6, 3
    for scheme in SCHEMES:
        if scheme not in _TRANSFER_LEARNER_TYPES:
            continue
        torch.manual_seed(0)
        cfg = {
            "seed": 1,
            "batch_size_run": 1,
            "system": {"device": "cpu", "learning_rate": 1e-3},
            "task": {"action_mode": "discrete"},
            scheme: {},
        }
        cfg["learner_type"] = scheme

        class _FakeStats:
            pass

        stats = _FakeStats()
        stats.n_agents = n
        stats.n_actions = n_actions
        stats.obs_dim = obs_dim
        stats.state_dim = state_dim
        stats.action_continuous = False

        class _FakeDataset:
            pass

        dataset = _FakeDataset()
        dataset.stats = stats
        learner = build_learner(cfg, dataset)
        check(
            f"factory: {scheme} builds a {type(learner).__name__}",
            isinstance(learner, DualLevelTransferLearner),
        )

        learner.offline_q_network = copy.deepcopy(learner.q_network)
        learner.offline_mixer = copy.deepcopy(learner.mixer)
        for p in list(learner.offline_q_network.parameters()) + list(
            learner.offline_mixer.parameters()
        ):
            p.requires_grad = False
        before = [p.detach().clone() for p in learner.offline_q_network.parameters()]

        online_batch = _synthetic_batch(b, t, n, obs_dim, state_dim, n_actions, 1)
        offline_batch = _synthetic_batch(b, t, n, obs_dim, state_dim, n_actions, 2)
        logs = learner.train_on_batch(online_batch, offline_batch=offline_batch)

        after = [p.detach().clone() for p in learner.offline_q_network.parameters()]
        moved = max(float((x - y).abs().max()) for x, y in zip(before, after))
        check(
            f"invariants: the {scheme} teacher did not move",
            moved == 0.0,
            f"max_delta={moved}",
        )
        check(
            f"invariants: the {scheme} teacher received no gradient",
            all(p.grad is None for p in learner.offline_q_network.parameters())
            and all(p.grad is None for p in learner.offline_mixer.parameters()),
        )
        check(
            f"invariants: the {scheme} losses are finite",
            all(torch.isfinite(torch.tensor(float(v))) for v in logs.values()),
        )
        # Every scheme reports its reuse weights under its own prefix, and
        # they must be means, so they stay inside [0, 1].
        weights = [
            float(v)
            for k, v in logs.items()
            if k.startswith(f"{scheme}/") and ("w_ind" in k or "w_team" in k)
        ]
        check(
            f"invariants: the {scheme} reuse weights are inside [0, 1]",
            bool(weights) and all(0.0 <= w <= 1.0 for w in weights),
            f"weights={[round(w, 4) for w in weights]}",
        )


def test_coordination_candidates_are_multi_agent() -> None:
    """The team level must not collapse onto the individual level.

    The coordination candidates are what separates the team level from the
    individual one: if they only ever moved a single agent they would be
    single-agent counterfactuals, and the team level would re-transfer what
    the individual level already carries.
    """
    from qmix.candidates import coordination_joint_actions

    for n in (2, 3, 5, 8):
        a_ref = torch.zeros(1, 1, n, dtype=torch.long)
        a_second = torch.ones(1, 1, n, dtype=torch.long)
        joint = coordination_joint_actions(a_ref, a_second, n)
        changed = (joint != a_ref.unsqueeze(-2)).sum(dim=-1)
        check(
            f"team level: with N={n} a coordination candidate moves more than one agent",
            bool((changed >= 2).all()) or n == 1,
            f"agents changed per candidate={changed.flatten().tolist()}",
        )


def main() -> int:
    test_schemes_are_independent()
    test_each_scheme_has_own_hook()
    test_coordination_candidates_are_multi_agent()
    test_factory_and_invariants()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All transfer-family checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
