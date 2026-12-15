#!/usr/bin/env python3
"""Offline rule that predicts which pairing of two agents' actions is better.

The rule is fitted on de-duplicated offline episodes and then frozen.  It
never sees the branch-game returns: those are the ground truth used to test
it.

Given a global state and the legal-action masks, the rule

  1. finds the k nearest offline transitions in standardized global-state
     space,
  2. counts how often each pair of actions of the two agents co-occurs in
     those neighbours,
  3. picks the 2x2 of actions with the largest total support whose four cells
     are all legal, and predicts the diagonal with the larger support.

The four cells are (a, b), (a', b'), (a, b') and (a', b); the two diagonals
are {(a, b), (a', b')} and {(a, b'), (a', b)}.  The rule abstains when there
are too few neighbours, when the total support is too small, or when the two
diagonals are too close to call.

Usage (dataset statistics and a self-test on held-out transitions):

    python scripts/pairing_rule.py --config configs/ovmse_online_3s_vs_5z.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


# --------------------------------------------------------------------------- #
# De-duplication and episode-level split.
# --------------------------------------------------------------------------- #
def episode_digests(
    state_np: np.ndarray, act_np: np.ndarray, valid: np.ndarray
) -> List[Optional[str]]:
    """SHA-1 digest of every episode's (state, action) sequence.

    The vault stores the same trajectory several times, so the digest is what
    identifies an original trajectory; every copy of one trajectory shares it
    and therefore lands in the same split.
    """
    digests: List[Optional[str]] = []
    for ep in range(state_np.shape[0]):
        ts = np.flatnonzero(valid[ep])
        if ts.size == 0:
            digests.append(None)
            continue
        h = hashlib.sha1()
        h.update(np.ascontiguousarray(state_np[ep, ts], dtype=np.float32).tobytes())
        h.update(np.ascontiguousarray(act_np[ep, ts], dtype=np.int64).tobytes())
        digests.append(h.hexdigest())
    return digests


def dedup_and_split(
    state_np: np.ndarray,
    act_np: np.ndarray,
    valid: np.ndarray,
    test_frac: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Keep one copy per original trajectory and assign it to design or test.

    Returns (keep_episode, is_test_episode, info).  The split is decided by
    the digest, so it does not depend on the order of the episodes.
    """
    digests = episode_digests(state_np, act_np, valid)
    seen: Dict[str, int] = {}
    keep = np.zeros(state_np.shape[0], dtype=bool)
    is_test = np.zeros(state_np.shape[0], dtype=bool)
    n_duplicates = 0
    for ep, digest in enumerate(digests):
        if digest is None:
            continue
        if digest in seen:
            n_duplicates += 1
            continue
        seen[digest] = ep
        keep[ep] = True
        bucket = int(digest[:8], 16) % 1000
        is_test[ep] = bucket < int(round(1000 * test_frac))
    info = {
        "n_episodes": int(state_np.shape[0]),
        "n_duplicated_episodes": int(n_duplicates),
        "n_unique_episodes": int(keep.sum()),
        "n_design_episodes": int((keep & ~is_test).sum()),
        "n_test_episodes": int((keep & is_test).sum()),
    }
    return keep, is_test, info


def dataset_arrays(dataset) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(state [E,T,D], actions [E,T,N], valid [E,T]) with the bootstrap slot dropped."""
    filled = dataset.filled[..., 0] > 0.5
    valid = filled[:, :-1].cpu().numpy()
    state_np = dataset.state[:, :-1].cpu().numpy()
    act_np = dataset.actions[:, :-1, :, 0].cpu().numpy()
    return state_np, act_np, valid


# --------------------------------------------------------------------------- #
# The rule.
# --------------------------------------------------------------------------- #
@dataclass
class Prediction:
    abstain: bool
    reason: str = ""
    agent_i: int = -1
    agent_j: int = -1
    a: int = -1
    a_alt: int = -1
    b: int = -1
    b_alt: int = -1
    support_s1: int = 0
    support_s2: int = 0
    predicted: Optional[str] = None  # "s1" = {(a,b),(a',b')}, "s2" = {(a,b'),(a',b)}
    n_neighbors: int = 0
    mean_distance: float = float("nan")

    def cells(self) -> Dict[str, Tuple[int, int]]:
        """The four conditions as (action of agent_i, action of agent_j)."""
        return {
            "s1_first": (self.a, self.b),
            "s1_second": (self.a_alt, self.b_alt),
            "s2_first": (self.a, self.b_alt),
            "s2_second": (self.a_alt, self.b),
        }

    def to_dict(self) -> dict:
        return asdict(self)


class PairingRule:
    """k-nearest-neighbour co-occurrence rule over standardized global states."""

    def __init__(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        k: int = 32,
        min_neighbors: int = 8,
        min_support: int = 4,
        margin: int = 1,
        n_actions: Optional[int] = None,
    ) -> None:
        self.states = np.ascontiguousarray(states, dtype=np.float32)
        self.actions = np.ascontiguousarray(actions, dtype=np.int64)
        self.n_actions = int(n_actions) if n_actions else int(self.actions.max()) + 1
        self.k = int(k)
        self.min_neighbors = int(min_neighbors)
        self.min_support = int(min_support)
        self.margin = int(margin)
        self.mean = self.states.mean(0)
        self.std = self.states.std(0) + 1e-6
        self.norm = ((self.states - self.mean) / self.std).astype(np.float32)
        self.sq = (self.norm ** 2).sum(1)

    @classmethod
    def from_dataset(
        cls,
        dataset,
        split: str = "design",
        test_frac: float = 0.2,
        **kwargs,
    ) -> Tuple["PairingRule", Dict[str, int]]:
        """Build the rule on the de-duplicated design split (or the test split)."""
        state_np, act_np, valid = dataset_arrays(dataset)
        keep, is_test, info = dedup_and_split(state_np, act_np, valid, test_frac)
        if split == "design":
            mask = keep & ~is_test
        elif split == "test":
            mask = keep & is_test
        elif split == "all":
            mask = keep
        else:
            raise ValueError(f"unknown split {split!r}")
        ep_idx, t_idx = np.nonzero(valid)
        sel = mask[ep_idx]
        states = state_np[ep_idx[sel], t_idx[sel]]
        actions = act_np[ep_idx[sel], t_idx[sel]]
        info["n_transitions"] = int(states.shape[0])
        info["state_dim"] = int(states.shape[1])
        info["split"] = split
        kwargs.setdefault("n_actions", int(dataset.stats.n_actions))
        return cls(states, actions, **kwargs), info

    def neighbours(self, state: np.ndarray, k: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        s = (np.asarray(state, dtype=np.float32) - self.mean) / self.std
        d = self.sq - 2.0 * (self.norm @ s) + float(s @ s)
        kk = int(min(k or self.k, d.size))
        idx = np.argpartition(d, kk - 1)[:kk]
        order = np.argsort(d[idx])
        return idx[order], d[idx][order]

    def predict(
        self,
        state: np.ndarray,
        legal: np.ndarray,
        agent_i: int,
        agent_j: int,
    ) -> Prediction:
        legal = np.asarray(legal, dtype=bool)
        li = np.flatnonzero(legal[agent_i])
        lj = np.flatnonzero(legal[agent_j])
        if li.size < 2 or lj.size < 2:
            return Prediction(
                abstain=True, reason="no_legal_pair", agent_i=agent_i, agent_j=agent_j
            )
        idx, dist = self.neighbours(state)
        n_nb = int(idx.size)
        mean_dist = float(dist.mean()) if n_nb else float("nan")
        if n_nb < self.min_neighbors:
            return Prediction(
                abstain=True,
                reason="few_neighbours",
                agent_i=agent_i,
                agent_j=agent_j,
                n_neighbors=n_nb,
                mean_distance=mean_dist,
            )
        near = self.actions[idx]
        counts = np.zeros((self.n_actions, self.n_actions), dtype=np.int64)
        np.add.at(counts, (near[:, agent_i], near[:, agent_j]), 1)

        pi = np.array(list(combinations(li, 2)), dtype=np.int64)  # [Pi, 2]
        pj = np.array(list(combinations(lj, 2)), dtype=np.int64)  # [Pj, 2]
        s1 = counts[np.ix_(pi[:, 0], pj[:, 0])] + counts[np.ix_(pi[:, 1], pj[:, 1])]
        s2 = counts[np.ix_(pi[:, 0], pj[:, 1])] + counts[np.ix_(pi[:, 1], pj[:, 0])]
        total = s1 + s2
        flat = int(np.argmax(total))
        ii, jj = divmod(flat, pj.shape[0])
        a, a_alt = int(pi[ii, 0]), int(pi[ii, 1])
        b, b_alt = int(pj[jj, 0]), int(pj[jj, 1])
        s1v, s2v = int(s1[ii, jj]), int(s2[ii, jj])
        pred = Prediction(
            abstain=False,
            agent_i=agent_i,
            agent_j=agent_j,
            a=a,
            a_alt=a_alt,
            b=b,
            b_alt=b_alt,
            support_s1=s1v,
            support_s2=s2v,
            n_neighbors=n_nb,
            mean_distance=mean_dist,
        )
        if s1v + s2v < self.min_support:
            pred.abstain, pred.reason = True, "low_support"
            return pred
        if abs(s1v - s2v) < self.margin:
            pred.abstain, pred.reason = True, "small_margin"
            return pred
        pred.predicted = "s1" if s1v > s2v else "s2"
        return pred


# --------------------------------------------------------------------------- #
# Command line: dataset statistics and a self-test on held-out transitions.
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/ovmse_online_3s_vs_5z.yaml")
    ap.add_argument("--pair", default="0,1")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--min-neighbors", type=int, default=8)
    ap.add_argument("--min-support", type=int, default=4)
    ap.add_argument("--margin", type=int, default=1)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--n-queries", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()

    from training.factory import load_vault_dataset
    from scripts.exp_common import load_config

    cfg = load_config(args.config)
    dataset = load_vault_dataset(cfg)
    agent_i, agent_j = (int(x) for x in args.pair.split(","))

    rule, info = PairingRule.from_dataset(
        dataset,
        split="design",
        test_frac=args.test_frac,
        k=args.k,
        min_neighbors=args.min_neighbors,
        min_support=args.min_support,
        margin=args.margin,
    )
    print("[rule] dataset:", json_line(info))

    # Self-test: query held-out transitions and compare the predicted pairing
    # with the pairing the data actually executed there.
    state_np, act_np, valid = dataset_arrays(dataset)
    keep, is_test, _ = dedup_and_split(state_np, act_np, valid, args.test_frac)
    ep_idx, t_idx = np.nonzero(valid)
    sel = (keep & is_test)[ep_idx]
    ep_idx, t_idx = ep_idx[sel], t_idx[sel]
    rng = np.random.default_rng(args.seed)
    n_q = int(min(args.n_queries, ep_idx.size))
    picks = rng.choice(ep_idx.size, size=n_q, replace=False)

    n_actions = int(act_np.max()) + 1
    reasons: Dict[str, int] = {}
    n_pred = 0
    n_agree = 0
    for p in picks:
        e, t = int(ep_idx[p]), int(t_idx[p])
        legal = np.zeros((act_np.shape[2], n_actions), dtype=bool)
        legal[:] = True  # the vault does not store the legal mask per step
        pred = rule.predict(state_np[e, t], legal, agent_i, agent_j)
        if pred.abstain:
            reasons[pred.reason] = reasons.get(pred.reason, 0) + 1
            continue
        n_pred += 1
        executed = (int(act_np[e, t, agent_i]), int(act_np[e, t, agent_j]))
        cells = pred.cells()
        chosen = cells["s1_first"] if pred.predicted == "s1" else cells["s2_first"]
        other = cells["s1_second"] if pred.predicted == "s1" else cells["s2_second"]
        if executed == chosen or executed == other:
            n_agree += 1
    print(f"[rule] held-out queries: {n_q}  predictions: {n_pred}  "
          f"abstain: {json_line(reasons)}")
    if n_pred:
        print(f"[rule] executed pairing matches a predicted cell: "
              f"{n_agree / n_pred:.3f} ({n_agree}/{n_pred})")
    return 0


def json_line(obj) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False)


if __name__ == "__main__":
    raise SystemExit(main())
