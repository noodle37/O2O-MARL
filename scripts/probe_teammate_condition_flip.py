#!/usr/bin/env python3
"""Teammate-conditioned action preference: does the better action depend on the team?

Question
--------
An agent trained offline keeps a preference between actions that the online
fine-tuning phase may invalidate, because the teammates it was coordinated with
have moved on.  The existing perturbation measurements show that a mismatched
team loses return, but they cannot say whether the *agent itself* would have
been better off choosing another action in that very state.

Measurement
-----------
Pick the states where the offline policy and the online policy disagree about
one agent, freeze such a state, and replay the episode from it under two team
conditions:

    teammates on the offline policy   x   focal agent takes its old action
    teammates on the offline policy   x   focal agent takes its new action
    teammates on the online policy    x   focal agent takes its old action
    teammates on the online policy    x   focal agent takes its new action

The focal agent keeps playing the online policy after the probe step in every
condition, so the two teammate conditions differ in the teammates' policy only.
The first pair says which action is better next to the old team, the second
pair says which action is better next to the current team, and a disagreement
between the two verdicts is the flip this script is looking for.

Three further branches per state:
  * placebo -- the same four branches with the offline teammate policy replaced
    by a second archive of the same offline run (nearly identical behaviour), so
    the flip rate measured there is the noise floor of the protocol;
  * baseline -- no forced action at all, once with offline teammates and once
    with online teammates, which measures what the mixed team itself costs;
  * repeats -- the four main branches repeated with a noisy continuation, which
    gives every state a return distribution instead of a single number.

Everything is played in the real environment, so the returns are ground truth
for this measurement only; no deployed rule can read them.

Usage
-----
    python scripts/probe_teammate_condition_flip.py \
        --offline-ckpt checkpoints/ovmse_batch_20261014/5m_vs_6m_offline/ovmse_paper_seed1_best.pt \
        --online-ckpt  checkpoints/matched_protocol_20261020/C_seed1/ovmse_paper_online_ovmse_seed1.pt \
        --placebo-ckpt checkpoints/ovmse_batch_20261014/5m_vs_6m_offline/ovmse_paper_seed1.pt \
        --n-seeds 64 --workers 48 --out logs/tcf_shard0.json --shard 0/2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("SC2PATH", "/home/jxy/StarCraftII")

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs import get_environment  # noqa: E402
from qmix.networks import MarlcRNN  # noqa: E402
from utils.paths import ensure_project_root, resolve_path  # noqa: E402

# One worker process per thread; each torch context would otherwise spawn its
# own thread pool and the machine would thrash.
torch.set_num_threads(1)

FRACTIONS = (0.2, 0.4, 0.6, 0.8)  # early / mid / late archive points per episode
MAX_STEPS = 400


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def with_retry(fn, attempts: int = 3, delay: float = 5.0):
    """Retry a call that failed because StarCraft II did not come up.

    Launching many game instances at once occasionally leaves one of them
    without a working websocket; the same call usually succeeds a moment later.
    """
    last: Optional[BaseException] = None
    for attempt in range(attempts):
        try:
            return fn()
        except BaseException as exc:  # noqa: BLE001 - the failure is reported below
            last = exc
            if attempt + 1 < attempts:
                time.sleep(delay * (attempt + 1))
    raise last  # type: ignore[misc]


def agent_names(n_agents: int) -> List[str]:
    return [f"agent_{i}" for i in range(n_agents)]


def legal_tensor(legals: Dict[str, Any], names: Sequence[str], n_actions: int, device) -> torch.Tensor:
    rows = []
    for agent in names:
        row = np.asarray(legals[agent]).astype(bool)
        if row.shape != (n_actions,):
            raise RuntimeError(f"legal mask for {agent} has shape {row.shape}")
        rows.append(torch.from_numpy(row))
    return torch.stack(rows, dim=0).to(device)


def random_legal(legal: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    legal_np = legal.detach().cpu().numpy()
    out = np.zeros(legal_np.shape[0], dtype=np.int64)
    for i in range(len(out)):
        options = np.flatnonzero(legal_np[i])
        out[i] = int(rng.choice(options)) if options.size else 0
    return torch.from_numpy(out)


def greedy(q: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    return q.masked_fill(~legal, -1e9).argmax(dim=-1)


def step_greedy(
    bank: "PolicyBank",
    state: Dict[str, Dict[str, Any]],
    observations: Dict[str, Any],
    legal: torch.Tensor,
) -> Tuple[Dict[str, List[int]], Dict[str, torch.Tensor]]:
    """Advance every policy once on this observation and read their greedy actions.

    Each network is advanced exactly once per step; advancing a network twice
    would move its recurrent state two steps in one environment step.
    """
    greeds: Dict[str, List[int]] = {}
    qs: Dict[str, torch.Tensor] = {}
    for key in bank.nets:
        q = bank.forward(state, key, observations)
        qs[key] = q
        greeds[key] = [int(v) for v in greedy(q, legal).tolist()]
    return greeds, qs


def discounted_from(rewards: List[float], start: int, gamma: float) -> float:
    acc = 0.0
    for value in reversed(rewards[start:]):
        acc = float(value) + gamma * acc
    return acc


def episode_done(terminal: Dict[str, Any], trunc: Dict[str, Any]) -> bool:
    return all(bool(np.asarray(v)) for v in terminal.values()) or all(
        bool(np.asarray(v)) for v in trunc.values()
    )


def mean_reward(rewards: Dict[str, Any]) -> float:
    return float(np.mean([float(np.asarray(r)) for r in rewards.values()]))


def unit_counts(env) -> Tuple[Optional[int], Optional[int]]:
    try:
        inner = env._environment

        def alive(coll):
            vals = coll.values() if isinstance(coll, dict) else coll
            return sum(1 for u in vals if getattr(u, "health", 0.0) > 0)

        return alive(inner.agents), alive(inner.enemies)
    except Exception:
        return None, None


def close_env(env) -> None:
    inner = getattr(env, "_environment", None)
    close = getattr(inner, "close", None) if inner is not None else None
    if close is not None:
        close()


def reset_env(env):
    """Relaunch the map so the episode starts from the seed's fixed opening.

    SMAC applies the seed only while the game is created; a plain reset kills
    every unit and draws a new start.  Relaunching restores the fixed opening,
    and ``max_reward`` has to be restored with it because ``init_units`` adds
    enemy health to it whenever the episode counter is zero.
    """
    inner = env._environment
    if inner._sc2_proc is not None and inner._episode_count != 0:
        inner._sc2_proc.close()
        inner._sc2_proc = None
        inner._controller = None
        inner._episode_count = 0
        inner.max_reward = inner.n_enemies * inner.reward_death_value + inner.reward_win
    return env.reset()


# --------------------------------------------------------------------------- #
# the policy bank: several agent networks evaluated side by side
# --------------------------------------------------------------------------- #
class PolicyBank:
    """Holds one agent network per policy.

    The networks are shared and never written to; the recurrent state lives in
    a separate object that each episode owns, because several episodes run in
    parallel threads and a shared hidden state would mix their histories.
    """

    def __init__(
        self,
        nets: Dict[str, torch.nn.Module],
        n_agents: int,
        n_actions: int,
        add_agent_id: bool,
        device: torch.device,
    ) -> None:
        self.nets = nets
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.add_agent_id = bool(add_agent_id)
        self.device = device
        self.names = agent_names(self.n_agents)

    def new_state(self) -> Dict[str, Dict[str, Any]]:
        """A fresh recurrent state for one episode."""
        return {
            "hidden": {
                key: {a: net.initial_state(1, self.device) for a in self.names}
                for key, net in self.nets.items()
            },
            "last": {key: {} for key in self.nets},
        }

    def forward(
        self, state: Dict[str, Dict[str, Any]], key: str, observations: Dict[str, Any]
    ) -> torch.Tensor:
        """Q values [n_agents, n_actions] of one policy; advances its state."""
        net = self.nets[key]
        columns = []
        for i, agent in enumerate(self.names):
            obs = torch.from_numpy(np.asarray(observations[agent])).float().to(self.device)
            last_idx = state["last"][key].get(agent)
            if last_idx is None:
                last_oh = torch.zeros(self.n_actions, device=self.device)
            else:
                last_oh = F.one_hot(
                    torch.tensor(int(last_idx), device=self.device), self.n_actions
                ).float()
            pieces = [obs, last_oh]
            if self.add_agent_id:
                pieces.append(
                    F.one_hot(torch.tensor(i, device=self.device), self.n_agents).float()
                )
            obs_in = torch.cat(pieces, dim=-1).unsqueeze(0)
            q, state["hidden"][key][agent] = net(
                obs_in, state["hidden"][key].get(agent)
            )
            columns.append(q[0])
        return torch.stack(columns, dim=0)

    def commit(self, state: Dict[str, Dict[str, Any]], actions: Dict[str, int]) -> None:
        """Record the executed action as the last action of every policy."""
        for key in self.nets:
            for agent, action in actions.items():
                state["last"][key][agent] = int(action)


def load_agent_net(
    path: str,
    n_agents: int,
    n_actions: int,
    obs_dim: int,
    hidden_dim: int,
    add_agent_id: bool,
    device: torch.device,
) -> MarlcRNN:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload["q_network"]
    in_dim = int(state["fc1.weight"].shape[1])
    out_dim = int(state["fc2.weight"].shape[0])
    expected = obs_dim + n_actions + (n_agents if add_agent_id else 0)
    if out_dim != n_actions or in_dim != expected:
        raise RuntimeError(
            f"{path}: network expects input {in_dim} / output {out_dim}, "
            f"environment gives obs {obs_dim} / actions {n_actions} / agents {n_agents}"
        )
    net = MarlcRNN(in_dim, hidden_dim, n_actions)
    net.load_state_dict(state)
    net.to(device)
    net.eval()
    for param in net.parameters():
        param.requires_grad_(False)
    return net


# --------------------------------------------------------------------------- #
# phase 1: collect the archive
# --------------------------------------------------------------------------- #
def collect_episode(
    env,
    bank: PolicyBank,
    acting_key: str,
    wave: str,
    eps: float,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """One episode under the acting policy; every step records what each
    policy would have done and what was actually executed."""
    book = bank.new_state()
    obs, info = reset_env(env)
    steps: List[Dict[str, Any]] = []
    won: Optional[bool] = None
    t = 0
    while True:
        state = np.asarray(info["state"], dtype=np.float32).copy()
        legal = legal_tensor(info["legals"], bank.names, bank.n_actions, bank.device)
        greeds, qs = step_greedy(bank, book, obs, legal)
        q_off = qs["offline"]
        # How much the offline policy prefers its own choice over the online
        # one: the size of the decision the two policies disagree about.
        q_gap = [
            float(q_off[i, greeds["offline"][i]] - q_off[i, greeds["online"][i]])
            for i in range(bank.n_agents)
        ]
        if wave == "epsgreedy" and eps > 0 and rng.random() < eps:
            chosen = random_legal(legal, rng)
        else:
            chosen = torch.tensor(greeds[acting_key], dtype=torch.long)
        actions = {bank.names[i]: int(chosen[i]) for i in range(bank.n_agents)}
        bank.commit(book, actions)
        alive_allies, alive_enemies = unit_counts(env)
        steps.append(
            {
                "t": t,
                "state": state,
                "action": tuple(actions[a] for a in bank.names),
                "greedy": greeds,
                "q_gap": q_gap,
                "alive_allies": alive_allies,
                "alive_enemies": alive_enemies,
            }
        )
        obs, rewards, terminal, trunc, info = env.step(actions)
        if "battle_won" in info:
            won = bool(info["battle_won"])
        t += 1
        if episode_done(terminal, trunc) or t > MAX_STEPS:
            break
    return {"steps": steps, "length": t, "won": won}


def probe_step_indices(length: int, fractions: Sequence[float]) -> List[int]:
    """The positions of an episode that are stored."""
    if length < 3:
        return []
    return sorted({int(min(max(round(f * length), 1), length - 1)) for f in fractions})


def archive_points(
    episode: Dict[str, Any],
    seed: int,
    wave: str,
    offline_key: str,
    online_key: str,
    fractions: Sequence[float],
) -> List[Dict[str, Any]]:
    """The states where the two policies disagree about one agent."""
    length = episode["length"]
    if length < 3:
        return []
    probe_steps = sorted(
        {int(min(max(round(f * length), 1), length - 1)) for f in fractions}
    )
    points: List[Dict[str, Any]] = []
    for t in probe_steps:
        step = episode["steps"][t]
        off = step["greedy"][offline_key]
        on = step["greedy"][online_key]
        disagree = [i for i in range(len(off)) if off[i] != on[i]]
        if not disagree:
            continue
        prefix = [episode["steps"][k]["action"] for k in range(t)]
        for agent in disagree:
            others = [j for j in disagree if j != agent]
            points.append(
                {
                    "seed": seed,
                    "wave": wave,
                    "probe_t": t,
                    "length": length,
                    "frac": t / max(1, length - 1),
                    "agent": agent,
                    "old_action": int(off[agent]),
                    "new_action": int(on[agent]),
                    "q_gap": float(step["q_gap"][agent]),
                    "q_gap_teammate_max": float(
                        max((step["q_gap"][j] for j in others), default=0.0)
                    ),
                    "teammate_disagree": bool(others),
                    "n_teammate_disagree": len(others),
                    "alive_allies": step["alive_allies"],
                    "alive_enemies": step["alive_enemies"],
                    "state": np.asarray(step["state"], dtype=np.float32).tolist(),
                    "prefix": prefix,
                    "greedy_offline": list(off),
                    "greedy_online": list(on),
                }
            )
    return points


# --------------------------------------------------------------------------- #
# phase 2: the branch replay
# --------------------------------------------------------------------------- #
def run_branch(
    env,
    bank: PolicyBank,
    assignment: Dict[str, str],
    point: Dict[str, Any],
    forced_action: Optional[int],
    gamma: float,
    wave: str,
    eps: float,
    rng: Optional[np.random.Generator],
) -> Optional[Dict[str, Any]]:
    """Replay the episode up to the archive point, force one action, finish.

    ``assignment`` maps every agent to the policy it plays; the focal agent is
    forced for exactly one step and then continues with its assigned policy.
    Returns ``None`` when the replayed prefix does not reproduce the archived
    state bit for bit.
    """
    book = bank.new_state()
    obs, info = reset_env(env)
    names = bank.names
    probe_t = int(point["probe_t"])
    prefix = point["prefix"]
    rewards: List[float] = []
    won: Optional[bool] = None
    teammate_actions: List[Tuple[int, ...]] = []

    for t in range(probe_t):
        actions = {names[i]: int(prefix[t][i]) for i in range(len(names))}
        legal = legal_tensor(info["legals"], names, bank.n_actions, bank.device)
        step_greedy(bank, book, obs, legal)
        bank.commit(book, actions)
        obs, rew, terminal, trunc, info = env.step(actions)
        rewards.append(mean_reward(rew))
        if "battle_won" in info:
            won = bool(info["battle_won"])
        if episode_done(terminal, trunc):
            return None

    state = np.asarray(info["state"], dtype=np.float32)
    if not np.array_equal(state, np.asarray(point["state"], dtype=np.float32)):
        return None

    legal = legal_tensor(info["legals"], names, bank.n_actions, bank.device)
    greeds, _ = step_greedy(bank, book, obs, legal)

    explore = False
    if wave == "epsgreedy" and eps > 0 and rng is not None and rng.random() < eps:
        explore = True
    if explore:
        chosen = [int(v) for v in random_legal(legal, rng).tolist()]
    else:
        chosen = [greeds[assignment[names[i]]][i] for i in range(len(names))]

    focal = int(point["agent"])
    if forced_action is not None:
        chosen[focal] = int(forced_action)
    actions = {names[i]: int(chosen[i]) for i in range(len(names))}
    bank.commit(book, actions)
    obs, rew, terminal, trunc, info = env.step(actions)
    rewards.append(mean_reward(rew))
    if "battle_won" in info:
        won = bool(info["battle_won"])

    while not episode_done(terminal, trunc):
        legal = legal_tensor(info["legals"], names, bank.n_actions, bank.device)
        greeds, _ = step_greedy(bank, book, obs, legal)
        explore = False
        if wave == "epsgreedy" and eps > 0 and rng is not None and rng.random() < eps:
            explore = True
        if explore:
            picked = [int(v) for v in random_legal(legal, rng).tolist()]
        else:
            picked = [greeds[assignment[names[i]]][i] for i in range(len(names))]
        actions = {names[i]: int(picked[i]) for i in range(len(names))}
        bank.commit(book, actions)
        teammate_actions.append(tuple(picked[i] for i in range(len(names)) if i != focal))
        obs, rew, terminal, trunc, info = env.step(actions)
        rewards.append(mean_reward(rew))
        if "battle_won" in info:
            won = bool(info["battle_won"])

    return {
        "g": discounted_from(rewards, probe_t, gamma),
        "total": float(sum(rewards)),
        "len": len(rewards),
        "won": bool(won),
        "teammate_actions": [list(a) for a in teammate_actions],
        "probe_actions": {k: greeds[k] for k in greeds},
    }


# --------------------------------------------------------------------------- #
# the branch plans
# --------------------------------------------------------------------------- #
MAIN_PAIRS = (("offline", "old"), ("offline", "new"), ("online", "old"), ("online", "new"))
# The placebo arm replaces the offline teammate policy by a second archive of
# the same offline run.  The offline side of the comparison is the main arm's
# offline branches, so only the two placebo branches are new.
PLACEBO_PAIRS = (("placebo", "old"), ("placebo", "new"))


def build_jobs(points: List[Dict[str, Any]], eps_reps: int) -> List[Dict[str, Any]]:
    """One job per (point, branch)."""
    jobs: List[Dict[str, Any]] = []
    for idx, point in enumerate(points):
        for team, action in MAIN_PAIRS:
            jobs.append({"point": idx, "kind": "main", "team": team, "action": action, "rep": 0})
        for team, action in PLACEBO_PAIRS:
            jobs.append({"point": idx, "kind": "placebo", "team": team, "action": action, "rep": 0})
        for team in ("offline", "online"):
            jobs.append({"point": idx, "kind": "baseline", "team": team, "action": "free", "rep": 0})
        for rep in range(1, eps_reps + 1):
            for team, action in MAIN_PAIRS:
                jobs.append(
                    {"point": idx, "kind": "repeat", "team": team, "action": action, "rep": rep}
                )
    return jobs


def assignment_for(job: Dict[str, Any], point: Dict[str, Any]) -> Dict[str, str]:
    """Which policy each agent plays.

    The focal agent always continues with the online policy; only the teammates
    change with the condition.  That keeps the two team conditions comparable:
    the difference between them is the teammates' policy and nothing else.
    """
    focal = int(point["agent"])
    out = {}
    for i in range(len(point["greedy_offline"])):
        out[f"agent_{i}"] = "online" if i == focal else job["team"]
    return out


def forced_action_for(job: Dict[str, Any], point: Dict[str, Any]) -> Optional[int]:
    if job["action"] == "old":
        return int(point["old_action"])
    if job["action"] == "new":
        return int(point["new_action"])
    return None


def job_rng(job: Dict[str, Any], point: Dict[str, Any], seed: int) -> Optional[np.random.Generator]:
    """Common random numbers: the same noise realisation in every condition."""
    if job["kind"] != "repeat":
        return None
    return np.random.default_rng(
        [seed, int(point["probe_t"]), int(point["agent"]), int(job["rep"]), 7771]
    )


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/5m_vs_6m.yaml")
    ap.add_argument(
        "--offline-ckpt",
        default="checkpoints/ovmse_batch_20261014/5m_vs_6m_offline/ovmse_paper_seed1_best.pt",
        help="the offline policy: the old teammates, and the source of the old action",
    )
    ap.add_argument(
        "--online-ckpt",
        default="checkpoints/matched_protocol_20261020/C_seed1/ovmse_paper_online_ovmse_seed1.pt",
        help="the online policy: the current teammates and the source of the new action",
    )
    ap.add_argument(
        "--placebo-ckpt",
        default="checkpoints/ovmse_batch_20261014/5m_vs_6m_offline/ovmse_paper_seed1.pt",
        help="a second archive of the same offline run: the noise floor of the protocol",
    )
    ap.add_argument("--n-seeds", type=int, default=64)
    ap.add_argument("--seed0", type=int, default=1)
    ap.add_argument("--waves", default="greedy,epsgreedy")
    ap.add_argument("--eps", type=float, default=0.3)
    ap.add_argument("--fractions", default=",".join(str(f) for f in FRACTIONS))
    ap.add_argument("--eps-reps", type=int, default=2, help="noisy continuations per main branch")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--max-points", type=int, default=0, help="0 = no cap")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--shard", default="0/1", help="i/n: split the branch jobs over n processes")
    ap.add_argument("--out", default="logs/tcf_shard0.json")
    ap.add_argument(
        "--archive-out",
        default="",
        help="write the archive of states here and stop after collecting it",
    )
    ap.add_argument(
        "--archive-in",
        default="",
        help="read the archive of states from here instead of collecting it",
    )
    ap.add_argument("--archive-workers", type=int, default=16)
    args = ap.parse_args()

    ensure_project_root()
    cfg = OmegaConf.to_container(OmegaConf.load(resolve_path(args.config)), resolve=True)
    gamma = float(cfg["system"]["discount"])
    hidden_dim = int(cfg["system"]["recurrent_layer_dim"])
    add_agent_id = bool(cfg["system"].get("add_agent_id_to_obs", True))
    task = cfg["task"]
    device = torch.device("cpu")

    shard_idx, shard_n = (int(x) for x in args.shard.split("/"))
    fractions = tuple(float(x) for x in args.fractions.split(",") if x.strip())
    waves = [w.strip() for w in args.waves.split(",") if w.strip()]

    def make_env(seed: int):
        return get_environment(
            task["source"],
            task["env"],
            task["scenario"],
            seed=seed,
            action_mode=str(task.get("action_mode", "discrete")),
        )

    print(f"[setup] offline={args.offline_ckpt}", flush=True)
    print(f"[setup] online={args.online_ckpt}", flush=True)
    print(f"[setup] placebo={args.placebo_ckpt}", flush=True)
    print(
        f"[setup] seeds={args.n_seeds} waves={waves} eps={args.eps} fractions={fractions} "
        f"eps_reps={args.eps_reps} workers={args.workers} shard={args.shard}",
        flush=True,
    )

    # --- dimensions ------------------------------------------------------- #
    probe_env = make_env(args.seed0)
    try:
        obs0, _ = probe_env.reset()
        inner = probe_env._environment
        n_agents = int(inner.n_agents)
        n_actions = int(inner.n_actions)
        obs_dim = int(np.asarray(obs0[f"agent_0"]).shape[0])
    finally:
        close_env(probe_env)
    print(f"[dims] agents={n_agents} actions={n_actions} obs={obs_dim}", flush=True)

    nets = {
        "offline": load_agent_net(
            resolve_path(args.offline_ckpt), n_agents, n_actions, obs_dim, hidden_dim,
            add_agent_id, device,
        ),
        "online": load_agent_net(
            resolve_path(args.online_ckpt), n_agents, n_actions, obs_dim, hidden_dim,
            add_agent_id, device,
        ),
        "placebo": load_agent_net(
            resolve_path(args.placebo_ckpt), n_agents, n_actions, obs_dim, hidden_dim,
            add_agent_id, device,
        ),
    }
    bank = PolicyBank(nets, n_agents, n_actions, add_agent_id, device)

    # --- phase 1: archive -------------------------------------------------- #
    t0 = time.perf_counter()
    seeds = list(range(args.seed0, args.seed0 + args.n_seeds))

    n_states = {"count": 0}
    if args.archive_in:
        archive = json.loads(Path(resolve_path(args.archive_in)).read_text(encoding="utf-8"))
        points = archive["points"]
        n_states["count"] = int(archive.get("n_states", 0))
        print(
            f"[archive] loaded {len(points)} points from {args.archive_in} "
            f"in {time.perf_counter() - t0:.1f}s", flush=True,
        )
    else:
        def collect_seed(seed: int) -> List[Dict[str, Any]]:
            """Archive one episode per wave for one game seed."""

            def _collect() -> List[Dict[str, Any]]:
                out: List[Dict[str, Any]] = []
                env = make_env(seed)
                try:
                    for wave in waves:
                        rng = np.random.default_rng(1000 + seed)
                        episode = collect_episode(env, bank, "online", wave, args.eps, rng)
                        n_states["count"] += len(
                            probe_step_indices(episode["length"], fractions)
                        )
                        out.extend(
                            archive_points(
                                episode, seed, wave, "offline", "online", fractions
                            )
                        )
                finally:
                    close_env(env)
                return out

            return with_retry(_collect, attempts=4)

        n_states = {"count": 0}
        collected: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max(1, int(args.archive_workers))) as pool:
            for found in pool.map(collect_seed, seeds):
                collected.extend(found)
                print(f"[archive] points so far {len(collected)}", flush=True)
        points = collected
        if args.max_points and len(points) > args.max_points:
            points = points[: args.max_points]
        print(
            f"[archive] {len(points)} points from {len(seeds)} seeds in "
            f"{time.perf_counter() - t0:.1f}s", flush=True
        )

    if args.archive_out:
        path = Path(resolve_path(args.archive_out))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "points": points,
                    "n": len(points),
                    "n_states": int(n_states["count"]),
                    "n_pairs": int(n_states["count"]) * n_agents,
                    "n_agents": int(n_agents),
                }
            ),
            encoding="utf-8",
        )
        print(f"[archive] written to {path}", flush=True)
        if not args.out:
            return

    # --- phase 2: branches -------------------------------------------------- #
    jobs = build_jobs(points, args.eps_reps)
    mine = [j for i, j in enumerate(jobs) if i % shard_n == shard_idx]
    print(f"[branches] {len(jobs)} jobs, this shard runs {len(mine)}", flush=True)

    partial_path = Path(str(resolve_path(args.out)) + ".partial")
    results: Dict[int, Dict[str, Any]] = {}
    if partial_path.exists():
        try:
            saved = json.loads(partial_path.read_text(encoding="utf-8")).get("results") or {}
            results = {int(k): v for k, v in saved.items()}
        except Exception:  # a half written file is simply ignored
            results = {}
        finished = {
            (idx, key) for idx, branches in results.items() for key in branches
        }
        before = len(mine)
        mine = [
            j for j in mine
            if (
                j["point"],
                f"{j['kind']}|{j['team']}|{j['action']}|{j['rep']}",
            ) not in finished
        ]
        if before != len(mine):
            print(
                f"[branches] resumed {before - len(mine)} finished branches from "
                f"{partial_path}", flush=True,
            )

    def work(job: Dict[str, Any]) -> Tuple[int, str, Optional[Dict[str, Any]]]:
        point = points[job["point"]]
        assignment = assignment_for(job, point)
        forced = forced_action_for(job, point)
        rng = job_rng(job, point, int(point["seed"]))
        # Every main branch finishes the episode greedily, so its return is an
        # exact number; the repeated branches finish it with exploration noise
        # and give the measurement a spread instead of a single value.
        wave = "epsgreedy" if job["kind"] == "repeat" else str(point["wave"])

        def _run() -> Optional[Dict[str, Any]]:
            env = make_env(int(point["seed"]))
            try:
                return run_branch(
                    env, bank, assignment, point, forced, gamma,
                    wave, args.eps, rng,
                )
            finally:
                close_env(env)

        key = f"{job['kind']}|{job['team']}|{job['action']}|{job['rep']}"
        try:
            out = with_retry(_run, attempts=4, delay=8.0)
        except BaseException as exc:  # noqa: BLE001 - one flaky game must not sink the shard
            print(f"[branches] branch dropped after retries: {exc!r}", flush=True)
            out = None
        return job["point"], key, out

    t1 = time.perf_counter()
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        for point_idx, key, out in pool.map(work, mine):
            results.setdefault(point_idx, {})[key] = out
            done += 1
            if done % 200 == 0:
                rate = done / max(1e-9, time.perf_counter() - t1)
                left = (len(mine) - done) / max(1e-9, rate)
                print(
                    f"[branches] {done}/{len(mine)} ({rate:.2f}/s, ~{left / 60:.0f} min left)",
                    flush=True,
                )
            if done % 1000 == 0:
                # Keep the work on disk: a shard that dies half way should not
                # throw away the branches it already finished.
                partial_path.parent.mkdir(parents=True, exist_ok=True)
                partial_path.write_text(
                    json.dumps({"results": results}), encoding="utf-8"
                )
    print(
        f"[branches] done in {time.perf_counter() - t1:.1f}s", flush=True,
    )

    # --- write ------------------------------------------------------------- #
    records = []
    n_dropped = 0
    for idx, point in enumerate(points):
        branches = results.get(idx, {})
        if not branches:
            n_dropped += 1
            continue
        rec = {k: v for k, v in point.items() if k not in ("state", "prefix")}
        rec["branches"] = branches
        records.append(rec)

    payload = {
        "config": str(args.config),
        "offline_ckpt": str(args.offline_ckpt),
        "online_ckpt": str(args.online_ckpt),
        "placebo_ckpt": str(args.placebo_ckpt),
        "gamma": gamma,
        "eps": args.eps,
        "eps_reps": args.eps_reps,
        "fractions": list(fractions),
        "waves": waves,
        "seeds": [seeds[0], seeds[-1]],
        "n_states": int(n_states["count"]),
        "n_pairs": int(n_states["count"]) * n_agents,
        "n_agents": int(n_agents),
        "shard": args.shard,
        "n_points": len(records),
        "n_dropped": n_dropped,
        "records": records,
    }
    out_path = Path(resolve_path(args.out))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[out] {out_path} ({len(records)} records)", flush=True)


if __name__ == "__main__":
    main()
