#!/usr/bin/env python3
"""Run the offline-preference validity experiment.

One seed gives one episode (two of them: one played straight, one with some
random actions) and, at a few moments of each episode, a set of branches that
differ only in what the measured agent does at that moment and which policy
the teammates follow.  Every branch replays the episode from its seed, so all
branches of a moment face the same state.

Usage:
    python scripts/run_prefval.py --map 5m_vs_6m --arm ovmse --seeds 8 \
        --workers 8 --out logs/prefval/smoke
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("SC2PATH", "/home/jxy/StarCraftII")

# One thread per branch worker; a second thread pool inside torch would
# oversubscribe the machine.
torch.set_num_threads(1)

from prefval.collect import collect_episode  # noqa: E402
from prefval.env import close_env, make_env, set_seed  # noqa: E402
from prefval.policy import PolicyBank, load_agent_net  # noqa: E402
from prefval.registry import CANDIDATES, SETTINGS, MAPS, online_path  # noqa: E402
from prefval.replay import run_branch  # noqa: E402

WAVES = (("greedy", 0.0), ("noisy", 0.3))


def build_bank(map_name: str, arm: str, version: str, env, device) -> PolicyBank:
    """The three networks that are used side by side in one episode."""
    spec = MAPS[map_name]
    inner = env._environment
    n_agents = int(inner.n_agents)
    n_actions = int(inner.n_actions)
    obs_dim = int(inner.get_obs_size())
    add_agent_id = True
    nets = {
        "offline": load_agent_net(
            spec["offline"], n_agents, n_actions, obs_dim, None, add_agent_id, device
        ),
        "control": load_agent_net(
            spec["control"], n_agents, n_actions, obs_dim, None, add_agent_id, device
        ),
        "online": load_agent_net(
            online_path(map_name, arm, version), n_agents, n_actions, obs_dim,
            None, add_agent_id, device,
        ),
    }
    return PolicyBank(nets, n_agents, n_actions, add_agent_id, device)


def pick_candidates(point, focal_idx, legal, rng) -> Dict[str, int]:
    """The four actions compared at one moment for one agent.

    ``off_greedy`` is the preference under test: the action the frozen offline
    network would take here.  ``on_greedy`` is what the current team does.
    ``off_second`` is the offline network's second choice.  ``random`` is a
    legal action drawn at random.
    """
    q_off = np.asarray(point["q"]["offline"][focal_idx], dtype=np.float64)
    masked = np.where(legal, q_off, -np.inf)
    order = np.argsort(-masked)
    off_greedy = int(order[0])
    off_second = int(order[1]) if len(order) > 1 else off_greedy
    on_greedy = int(point["greedy"]["online"][focal_idx])
    options = np.flatnonzero(legal)
    random_action = int(rng.choice(options)) if options.size else 0
    return {
        "off_greedy": off_greedy,
        "on_greedy": on_greedy,
        "off_second": off_second,
        "random": random_action,
    }


def teammate_divergence_at_step(point, focal_idx, n_agents) -> float:
    """How many teammates would act differently under the two teammate settings."""
    off = point["greedy"]["offline"]
    on = point["greedy"]["online"]
    others = [i for i in range(n_agents) if i != focal_idx]
    if not others:
        return 0.0
    diff = sum(1 for i in others if int(off[i]) != int(on[i]))
    return diff / len(others)


def teammate_divergence_over_episode(seq_a, seq_b) -> Optional[float]:
    """The share of later steps at which the two teams acted differently."""
    if not seq_a or not seq_b:
        return None
    n = min(len(seq_a), len(seq_b))
    if n == 0:
        return None
    same = 0
    for a, b in zip(seq_a[:n], seq_b[:n]):
        if list(a) == list(b):
            same += 1
    return 1.0 - same / n


class JsonlWriter:
    """Appends records as they are produced, so a long run is never lost."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", encoding="utf-8")
        self._lock = threading.Lock()
        self.count = 0

    def write(self, rec: Dict) -> None:
        with self._lock:
            self._fh.write(json.dumps(rec) + "\n")
            self._fh.flush()
            self.count += 1

    def close(self) -> None:
        with self._lock:
            self._fh.close()


class Worker:
    """One thread: its own environment instance, its own policy bank."""

    def __init__(self, map_name, arm, version, gamma, fractions, device, writers,
                 progress, counters, branch_set="full"):
        self.map_name = map_name
        self.arm = arm
        self.version = version
        self.gamma = gamma
        self.fractions = fractions
        self.device = device
        self.writers = writers
        self.progress = progress
        self.counters = counters
        self.branch_set = branch_set
        self._env = None
        self._bank = None

    def _ensure(self):
        if self._env is None:
            self._env = make_env(self.map_name, 1)  # seed is replaced per episode
            self._bank = build_bank(
                self.map_name, self.arm, self.version, self._env, self.device
            )
        return self._env, self._bank

    def close(self):
        close_env(self._env)
        self._env = None

    def run_seed(self, seed):
        env, bank = self._ensure()
        n_agents = bank.n_agents
        set_seed(env, seed)
        for wave, wave_eps in WAVES:
            rng = np.random.default_rng(seed * 97 + (0 if wave == "greedy" else 1))
            episode = collect_episode(
                env, bank, "online", wave_eps, rng, self.fractions
            )
            for point_idx, point in enumerate(episode["points"]):
                for focal_idx, focal in enumerate(bank.names):
                    legal = np.asarray(point["legals"][focal_idx]).astype(bool)
                    crng = np.random.default_rng(
                        seed * 1009 + wave_idx(wave) * 31 + point_idx * 7 + focal_idx
                    )
                    candidates = pick_candidates(point, focal_idx, legal, crng)
                    distinct = sorted(set(candidates.values()))
                    with self.counters["lock"]:
                        self.counters["pairs_examined"] += 1
                    if len(distinct) < 2:
                        continue
                    # The comparison that matters is the offline preference
                    # against what the current team would do.  Where the two
                    # policies already agree there is no preference to test, so
                    # those moments are counted but not measured.
                    if candidates["off_greedy"] == candidates["on_greedy"]:
                        with self.counters["lock"]:
                            self.counters["pairs_agreed"] += 1
                        continue

                    point_rec = {
                        "map": self.map_name,
                        "arm": self.arm,
                        "version": self.version,
                        "seed": seed,
                        "wave": wave,
                        "point_index": point_idx,
                        "probe_t": int(point["probe_t"]),
                        "focal": focal,
                        "candidates": candidates,
                        "n_distinct": len(distinct),
                        "off_on_disagree": bool(
                            candidates["off_greedy"] != candidates["on_greedy"]
                        ),
                        "off_margin": float(
                            np.asarray(point["q"]["offline"][focal_idx])[
                                candidates["off_greedy"]
                            ]
                            - np.asarray(point["q"]["offline"][focal_idx])[
                                candidates["off_second"]
                            ]
                        ),
                        "teammate_diff_at_step": teammate_divergence_at_step(
                            point, focal_idx, n_agents
                        ),
                        # the offline network's own view, over every legal
                        # action: the order it prefers, and where the current
                        # team's choice sits in that order
                        "q_off_legal": _legal_q(
                            np.asarray(point["q"]["offline"][focal_idx]), legal
                        ),
                        "off_rank_of_on_choice": _rank_of(
                            np.asarray(point["q"]["offline"][focal_idx]), legal,
                            candidates["on_greedy"],
                        ),
                        "off_rank_of_off_choice": _rank_of(
                            np.asarray(point["q"]["offline"][focal_idx]), legal,
                            candidates["off_greedy"],
                        ),
                        "episode_length": int(episode["length"]),
                        "episode_return": float(episode["total_return"]),
                    }

                    # the focal agent keeps playing its own arm's online policy
                    def assignment_for(setting: str) -> Dict[str, str]:
                        return {
                            agent: ("online" if agent == focal else setting)
                            for agent in bank.names
                        }

                    baseline_seqs = {}
                    if self.branch_set == "primary":
                        # Only the contrast the pilot needs: the offline
                        # preference against the current team's choice, under
                        # the two teammate settings that matter.
                        for setting in ("offline", "online"):
                            assignment = assignment_for(setting)
                            for cand_name in ("off_greedy", "on_greedy"):
                                res = run_branch(
                                    env, bank, assignment, point,
                                    candidates[cand_name], focal, self.gamma,
                                    eps=0.0, rep=0, base_seed=seed,
                                )
                                self.writers["branches"].write(
                                    _branch_rec(self, seed, wave, point_idx, focal,
                                                setting, cand_name, 0, 0.0, res)
                                )
                    else:
                        for setting in SETTINGS:
                            assignment = assignment_for(setting)
                            # Two candidate names can point at the same action.
                            # The branch is then the same, so it is run once and
                            # the result is recorded under both names.
                            for action, names in _by_action(candidates).items():
                                res = run_branch(
                                    env, bank, assignment, point,
                                    action, focal, self.gamma,
                                    eps=0.0, rep=0, base_seed=seed,
                                )
                                for cand_name in names:
                                    self.writers["branches"].write(
                                        _branch_rec(self, seed, wave, point_idx, focal,
                                                    setting, cand_name, 0, 0.0, res)
                                    )
                            res = run_branch(
                                env, bank, assignment, point, None, focal, self.gamma,
                                eps=0.0, rep=0, base_seed=seed,
                            )
                            self.writers["branches"].write(
                                _branch_rec(self, seed, wave, point_idx, focal,
                                            setting, "none", 0, 0.0, res)
                            )
                            if res and res.get("teammate_actions") is not None:
                                baseline_seqs[setting] = res["teammate_actions"]

                        # repeated measurements with a noisy continuation
                        for rep in (1, 2):
                            for setting in ("offline", "online"):
                                assignment = assignment_for(setting)
                                for cand_name in ("off_greedy", "on_greedy"):
                                    res = run_branch(
                                        env, bank, assignment, point,
                                        candidates[cand_name], focal, self.gamma,
                                        eps=0.3, rep=rep, base_seed=seed,
                                    )
                                    self.writers["branches"].write(
                                        _branch_rec(self, seed, wave, point_idx, focal,
                                                    setting, cand_name, rep, 0.3, res)
                                    )

                    point_rec["teammate_diff_over_episode"] = teammate_divergence_over_episode(
                        baseline_seqs.get("offline"), baseline_seqs.get("online")
                    )
                    self.writers["points"].write(point_rec)


def _legal_q(q: np.ndarray, legal: np.ndarray) -> List[float]:
    """The offline values of the legal actions, illegal ones set to null."""
    out: List[Optional[float]] = []
    for value, ok in zip(q.tolist(), legal.tolist()):
        out.append(float(value) if bool(ok) else None)
    return out


def _rank_of(q: np.ndarray, legal: np.ndarray, action: int) -> int:
    """Where an action sits in the offline network's own order (0 = best)."""
    masked = np.where(legal, q, -np.inf)
    order = np.argsort(-masked)
    return int(np.where(order == action)[0][0])


def _by_action(candidates: Dict[str, int]) -> Dict[int, List[str]]:
    """Group the candidate names by the action they point at."""
    grouped: Dict[int, List[str]] = {}
    for name in CANDIDATES:
        grouped.setdefault(int(candidates[name]), []).append(name)
    return grouped


def wave_idx(wave: str) -> int:
    return 0 if wave == "greedy" else 1


def _branch_rec(worker, seed, wave, point_idx, focal, setting, cand, rep, eps, res):
    rec = {
        "map": worker.map_name,
        "arm": worker.arm,
        "version": worker.version,
        "seed": seed,
        "wave": wave,
        "point_index": point_idx,
        "focal": focal,
        "setting": setting,
        "candidate": cand,
        "rep": rep,
        "eps": eps,
        "discarded": (res or {}).get("discarded"),
        "g": (res or {}).get("g"),
        "total": (res or {}).get("total"),
        "len": (res or {}).get("len"),
        "won": (res or {}).get("won"),
    }
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--map", required=True, choices=sorted(MAPS.keys()))
    ap.add_argument("--arm", required=True, choices=["ovmse", "pure_online"])
    ap.add_argument("--version", default="final")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--fractions", default="0.2,0.4,0.6,0.8")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--branch-set", default="full", choices=["full", "primary"],
                    help="'full' runs every branch; 'primary' runs only the "
                         "offline-versus-online contrast, which is what the "
                         "pilot needs")
    ap.add_argument("--retries", type=int, default=2,
                    help="how many times a seed is tried again after StarCraft "
                         "II crashes")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    fractions = [float(x) for x in args.fractions.split(",") if x.strip()]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.map}_{args.arm}_{args.version}_shard{args.shard}of{args.n_shards}"
    points_path = out_dir / f"points_{tag}.jsonl"
    branches_path = out_dir / f"branches_{tag}.jsonl"

    seeds = [
        args.seed_base + s
        for s in range(args.seeds)
        if s % args.n_shards == args.shard
    ]

    device = torch.device("cpu")
    lock = threading.Lock()
    errors: List[str] = []

    branches_writer = JsonlWriter(branches_path)
    points_writer = JsonlWriter(points_path)
    writers = {"points": points_writer, "branches": branches_writer}

    progress = {"last": time.time(), "done": 0}
    counters = {
        "pairs_examined": 0,
        "pairs_agreed": 0,
        "lock": threading.Lock(),
    }

    def report_progress():
        while True:
            time.sleep(30)
            with lock:
                done = branches_writer.count
                points_done = points_writer.count
                errors_now = len(errors)
            now = time.time()
            print(
                f"[{time.strftime('%H:%M:%S')}] branches={done} points={points_done} "
                f"elapsed={int(now - start)}s errors={errors_now}",
                flush=True,
            )

    import threading as _threading

    start = time.time()
    reporter = _threading.Thread(target=report_progress, daemon=True)
    reporter.start()

    def job(seed):
        # StarCraft II crashes on its own every now and then (a segmentation
        # fault in the game binary).  One crash should not cost a whole seed,
        # so the seed is tried again; the records of the failed attempt are
        # overwritten by the records of the successful one, because the
        # reader keeps the last record it sees for a given moment.
        last: Optional[BaseException] = None
        for _attempt in range(args.retries + 1):
            worker = Worker(
                args.map, args.arm, args.version, args.gamma, fractions, device,
                writers, progress, counters, args.branch_set,
            )
            try:
                worker.run_seed(seed)
                return
            except Exception as exc:  # noqa: BLE001 - reported at the end
                last = exc
                with lock:
                    counters["retries"] = counters.get("retries", 0) + 1
            finally:
                worker.close()
        with lock:
            errors.append(f"seed {seed}: {type(last).__name__}: {last}")

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(job, seeds))

    branches_writer.close()
    points_writer.close()

    discarded = {}
    n_branches = branches_writer.count
    n_points = points_writer.count
    with branches_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec["discarded"]:
                discarded[rec["discarded"]] = discarded.get(rec["discarded"], 0) + 1

    summary = {
        "map": args.map,
        "arm": args.arm,
        "version": args.version,
        "branch_set": args.branch_set,
        "seeds": len(seeds),
        "points": n_points,
        "branches": n_branches,
        "branches_per_point": n_branches / max(n_points, 1),
        "branches_per_second": round(n_branches / max(time.time() - start, 1e-9), 2),
        "discarded": discarded,
        "discarded_total": sum(discarded.values()),
        "errors": errors,
        "retries": counters.get("retries", 0),
        "pairs_examined": counters["pairs_examined"],
        "pairs_agreed": counters["pairs_agreed"],
        "disagreement_rate": (
            round(
                1.0 - counters["pairs_agreed"] / max(counters["pairs_examined"], 1), 4
            )
        ),
        "elapsed_s": round(time.time() - start, 1),
        "points_file": str(points_path),
        "branches_file": str(branches_path),
    }
    (out_dir / f"summary_{tag}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
