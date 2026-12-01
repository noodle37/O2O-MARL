#!/usr/bin/env python3
"""Shared machinery for the offline-retention experiments (Exp 1 and Exp 2).

Measurement only: no parameter is updated anywhere in this module.

It provides

  * a team policy whose agents may each act from a different network
    ("offline" = the frozen teacher, "online" = the fine-tuned net),
  * a rollout that records, per step, the state, the legal mask, the executed
    joint action and the per-agent Q of any number of shadow networks
    (a shadow network is fed the same observations and the same executed
    actions, so its Q is the value it assigns to that history),
  * a branch runner: relaunch the map, replay the recorded prefix
    bit-for-bit, force one joint action at the probe step, continue with the
    team policy, and return the discounted return from the probe step.

Two environment facts drive the design:

  * SMAC v1 does not restart the map deterministically, so `reset_env`
    relaunches the map and every branch then starts from the same seeded
    start; a branch additionally checks the probe-step state against the
    recorded one and reports a mismatch instead of guessing.
  * the agent network is recurrent, so "the same state" means the same state
    *and* the same action history; every branch replays the same prefix.
"""

from __future__ import annotations

import os
import queue
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pv.exp2_shift import Net, _agent_input, _forward_agent  # noqa: E402
from scripts.verify_local_rank_inversion import reset_env  # noqa: E402


def reset_env_robust(env, attempts: int = 6) -> Tuple[object, dict]:
    """Relaunch the map, retrying when the StarCraft II process fails to start.

    Every branch game relaunches the map, so a run of a few thousand branches
    starts a few thousand SC2 processes.  pysc2 picks the port by binding to
    port 0 and closing the socket before the game binds it, so two concurrent
    launches can pick the same port; the loser then fails with "Connection
    rejected" or "Connection reset by peer".  Retrying with a fresh port
    removes that race, and a branch that still fails is reported as a failed
    branch instead of killing the whole measurement.
    """
    last: Optional[BaseException] = None
    for attempt in range(max(1, int(attempts))):
        try:
            return reset_env(env)
        except BaseException as exc:  # noqa: BLE001 - pysc2 raises many types
            last = exc
            try:
                inner = env._environment
                proc = getattr(inner, "_sc2_proc", None)
                if proc is not None:
                    proc.close()
                inner._sc2_proc = None
                inner._controller = None
                inner._episode_count = 0
                inner.max_reward = (
                    inner.n_enemies * inner.reward_death_value + inner.reward_win
                )
            except Exception:
                pass
            time.sleep(1.0 + 0.5 * attempt + random.random())
    raise RuntimeError(f"map relaunch failed after {attempts} attempts: {last!r}")
from training.factory import build_learner, load_vault_dataset, make_env  # noqa: E402
from utils.checkpoint import load_qmix_checkpoint  # noqa: E402
from utils.paths import ensure_project_root, resolve_path  # noqa: E402

GAMMA = 0.99


# --------------------------------------------------------------------------- #
# Small helpers.
# --------------------------------------------------------------------------- #
def agent_names(n_agents: int) -> List[str]:
    return [f"agent_{i}" for i in range(n_agents)]


def legal_tensor(legals, names: Sequence[str], n_actions: int, device) -> torch.Tensor:
    rows = []
    for name in names:
        row = np.asarray(legals[name]).astype(bool)
        if row.shape != (n_actions,):
            raise RuntimeError(
                f"legal mask for {name} has shape {row.shape}, expected {(n_actions,)}"
            )
        rows.append(torch.from_numpy(row))
    return torch.stack(rows, dim=0).to(device)


def hash_uniform(*values: int) -> float:
    """FNV-1a hash mapped to [0, 1): the same noise in every condition."""
    h = 2166136261
    for value in values:
        h ^= int(value) & 0xFFFFFFFF
        h = (h * 16777619) & 0xFFFFFFFF
    return h / 4294967296.0


def discounted_return(rewards: Sequence[float], start: int, gamma: float = GAMMA) -> float:
    out = 0.0
    disc = 1.0
    for t in range(start, len(rewards)):
        out += disc * float(rewards[t])
        disc *= gamma
    return out


def mix_joint_q(mixer, agent_q: torch.Tensor, joint: Sequence[int], state: np.ndarray) -> float:
    """Q_tot of one joint action. `agent_q` is [N, A] per-agent Q values.

    The Q values may live on the CPU (the recorded shadow values do), so they
    are moved to the mixer's device before the mixing.
    """
    try:
        device = next(mixer.parameters()).device
    except StopIteration:  # pragma: no cover - a mixer without parameters
        device = agent_q.device
    agent_q = agent_q.to(device)
    chosen = torch.tensor([int(a) for a in joint], dtype=torch.long, device=device)
    picked = torch.stack([agent_q[i, chosen[i]] for i in range(chosen.numel())]).view(1, 1, -1)
    st = torch.as_tensor(state, dtype=torch.float32, device=device).view(1, 1, -1)
    return float(mixer(picked, st).reshape(-1)[0].item())


# --------------------------------------------------------------------------- #
# Team policy: each agent may act from a different network.
# --------------------------------------------------------------------------- #
class TeamPolicy:
    """Per-agent choice of which network supplies the Q values."""

    def __init__(
        self,
        nets: Dict[str, Net],
        sources: Sequence[str],
        n_agents: int,
        n_actions: int,
        add_agent_id: bool,
        device,
    ) -> None:
        self.nets = nets
        self.sources = list(sources)
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.add_agent_id = bool(add_agent_id)
        self.device = device
        self.names = agent_names(self.n_agents)

    def initial_state(self) -> Dict[str, List[torch.Tensor]]:
        return {
            name: net.initial_state(self.n_agents, self.device)
            for name, net in self.nets.items()
        }

    def q_values(
        self,
        obs: Dict[str, np.ndarray],
        hidden: Dict[str, List[torch.Tensor]],
        last: Dict[str, Optional[int]],
    ) -> torch.Tensor:
        """Per-agent Q values [N, A]; advances the hidden state of each net."""
        columns = []
        for i, name in enumerate(self.names):
            net = self.nets[self.sources[i]]
            obs_in = _agent_input(
                obs[name],
                last.get(name),
                i,
                self.n_actions,
                self.n_agents,
                self.add_agent_id,
                self.device,
            )
            q, hidden[self.sources[i]][i] = _forward_agent(net, obs_in, hidden[self.sources[i]][i])
            columns.append(q[0])
        return torch.stack(columns, dim=0)


# --------------------------------------------------------------------------- #
# Rollout with shadow networks.
# --------------------------------------------------------------------------- #
@dataclass
class Probe:
    """One recorded probe state together with everything needed to branch."""

    seed: int
    probe_t: int
    prefix_actions: List[Tuple[int, ...]]
    state: np.ndarray
    legal: torch.Tensor
    action: Tuple[int, ...]
    reward: float
    won: Optional[bool]
    q: Dict[str, torch.Tensor] = field(default_factory=dict)  # per shadow net [N, A]


def rollout(
    env,
    policy: TeamPolicy,
    shadow_sources: Optional[Sequence[str]] = None,
    eps: float = 0.0,
    rng: Optional[np.random.Generator] = None,
    noise_seed: Optional[int] = None,
    episode_index: int = 0,
    max_steps: int = 400,
) -> dict:
    """Roll out with `policy` and record the per-step state, action and shadow Q.

    `shadow_sources` names the networks whose per-agent Q is recorded at every
    step. A shadow network is fed the same observations and the same executed
    actions as the policy, so its Q at step t is the value it assigns to that
    (state, action history) pair.
    """
    names = policy.names
    hidden = policy.initial_state()
    shadow_sources = list(shadow_sources or [])
    shadow_hidden = {
        name: policy.nets[name].initial_state(policy.n_agents, policy.device)
        for name in shadow_sources
    }
    last: Dict[str, Optional[int]] = {name: None for name in names}
    obs, info = reset_env_robust(env)
    steps: List[dict] = []
    won = None
    ep_return = 0.0
    t = 0
    while True:
        state = np.asarray(info["state"], dtype=np.float32).copy()
        legal = legal_tensor(info["legals"], names, policy.n_actions, policy.device)
        with torch.inference_mode():
            q = policy.q_values(obs, hidden, last)
            shadow_q = {}
            for name in shadow_sources:
                cols = []
                for i, agent in enumerate(names):
                    obs_in = _agent_input(
                        obs[agent],
                        last.get(agent),
                        i,
                        policy.n_actions,
                        policy.n_agents,
                        policy.add_agent_id,
                        policy.device,
                    )
                    sq, shadow_hidden[name][i] = _forward_agent(
                        policy.nets[name], obs_in, shadow_hidden[name][i]
                    )
                    cols.append(sq[0])
                shadow_q[name] = torch.stack(cols, dim=0)
        greedy = q.masked_fill(~legal, -1e9).argmax(dim=-1)
        chosen = greedy.clone()
        if eps > 0.0:
            for i, agent in enumerate(names):
                if noise_seed is None:
                    if rng is not None and rng.random() < eps:
                        opts = torch.nonzero(legal[i], as_tuple=False).squeeze(-1)
                        if opts.numel():
                            chosen[i] = opts[int(rng.integers(opts.numel()))]
                else:
                    if hash_uniform(noise_seed, episode_index, t, i, 0) < eps:
                        opts = torch.nonzero(legal[i], as_tuple=False).squeeze(-1)
                        if opts.numel():
                            pick = int(hash_uniform(noise_seed, episode_index, t, i, 1) * opts.numel())
                            chosen[i] = opts[min(pick, opts.numel() - 1)]
        record = {
            "t": t,
            "state": state,
            "legal": legal.detach().cpu(),
            "action": tuple(int(chosen[i]) for i in range(policy.n_agents)),
            "q_shadow": {k: v.detach().cpu() for k, v in shadow_q.items()},
        }
        act = {names[i]: int(chosen[i].item()) for i in range(policy.n_agents)}
        for agent in names:
            last[agent] = act[agent]
        obs, rew, terminal, trunc, info = env.step(act)
        reward = float(np.mean([float(np.asarray(r)) for r in rew.values()]))
        record["reward"] = reward
        ep_return += reward
        steps.append(record)
        if "battle_won" in info:
            won = bool(info["battle_won"])
        t += 1
        done = all(bool(np.asarray(v)) for v in terminal.values()) or all(
            bool(np.asarray(v)) for v in trunc.values()
        )
        if done or t > max_steps:
            break
    return {"steps": steps, "won": won, "length": t, "return": ep_return}


# --------------------------------------------------------------------------- #
# Branch runner.
# --------------------------------------------------------------------------- #
def branch_return(
    env,
    policy: TeamPolicy,
    prefix_actions: Sequence[Tuple[int, ...]],
    probe_t: int,
    forced_joint: Sequence[int],
    base_state: np.ndarray,
    gamma: float = GAMMA,
    eps: float = 0.0,
    noise_seed: Optional[int] = None,
    episode_index: int = 0,
    max_steps: int = 400,
) -> Tuple[Optional[float], str]:
    """Force `forced_joint` at the probe step, then continue with `policy`.

    Returns (discounted_return, status). The status is "state_mismatch" when
    the replayed prefix does not reproduce the recorded probe state exactly;
    the caller must discard such a branch rather than use its number.
    """
    names = policy.names
    hidden = policy.initial_state()
    last: Dict[str, Optional[int]] = {name: None for name in names}
    forced = torch.tensor([int(a) for a in forced_joint], dtype=torch.long, device=policy.device)
    obs, info = reset_env_robust(env)
    rewards: List[float] = []
    t = 0
    while True:
        state = np.asarray(info["state"], dtype=np.float32)
        if t == probe_t and not np.array_equal(state, np.asarray(base_state, dtype=np.float32)):
            return None, "state_mismatch"
        legal = legal_tensor(info["legals"], names, policy.n_actions, policy.device)
        with torch.inference_mode():
            q = policy.q_values(obs, hidden, last)
        if t < probe_t:
            chosen = torch.tensor(
                [int(a) for a in prefix_actions[t]], dtype=torch.long, device=policy.device
            )
        elif t == probe_t:
            chosen = forced.clone()
        else:
            chosen = q.masked_fill(~legal, -1e9).argmax(dim=-1)
            if eps > 0.0 and noise_seed is not None:
                for i, agent in enumerate(names):
                    if hash_uniform(noise_seed, episode_index, t, i, 0) < eps:
                        opts = torch.nonzero(legal[i], as_tuple=False).squeeze(-1)
                        if opts.numel():
                            pick = int(
                                hash_uniform(noise_seed, episode_index, t, i, 1) * opts.numel()
                            )
                            chosen[i] = opts[min(pick, opts.numel() - 1)]
        act = {names[i]: int(chosen[i].item()) for i in range(policy.n_agents)}
        for agent in names:
            last[agent] = act[agent]
        obs, rew, terminal, trunc, info = env.step(act)
        rewards.append(float(np.mean([float(np.asarray(r)) for r in rew.values()])))
        t += 1
        done = all(bool(np.asarray(v)) for v in terminal.values()) or all(
            bool(np.asarray(v)) for v in trunc.values()
        )
        if done or t > max_steps:
            break
    return discounted_return(rewards, probe_t, gamma), "ok"


# --------------------------------------------------------------------------- #
# Setup helpers.
# --------------------------------------------------------------------------- #
def load_config(config: str, overrides: Optional[Sequence[str]] = None) -> dict:
    cfg = OmegaConf.load(config)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return OmegaConf.to_container(cfg, resolve=True)


def build_measurement_setup(
    config: str,
    offline_ckpt: str,
    online_ckpt: Optional[str] = None,
    device: str = "cuda",
    overrides: Optional[Sequence[str]] = None,
    env_seed: int = 424242,
):
    """Build the learner, the environment and the two networks.

    `offline_ckpt` is the frozen teacher. `online_ckpt` is the fine-tuned
    teammate; when it is None the teacher's own net is used for the "online"
    role, which is only sensible for a smoke test.
    """
    ensure_project_root()
    cfg = load_config(config, overrides)
    cfg["system"]["device"] = device
    dataset = load_vault_dataset(cfg)
    learner = build_learner(cfg, dataset)
    offline_path = str(resolve_path(offline_ckpt))
    if not os.path.isfile(offline_path):
        raise SystemExit(f"offline checkpoint missing: {offline_path}")
    learner.load_offline_for_ovm(offline_path)
    if online_ckpt:
        online_path = str(resolve_path(online_ckpt))
        if not os.path.isfile(online_path):
            raise SystemExit(f"online checkpoint missing: {online_path}")
        load_qmix_checkpoint(online_path, learner, load_optimizer=False)
    learner.q_network.eval()
    learner.mixer.eval()
    learner.offline_q_network.eval()
    learner.offline_mixer.eval()
    env = make_env(cfg, seed=env_seed)
    nets = {
        "offline": Net(q_network=learner.offline_q_network, mixer=learner.offline_mixer),
        "online": Net(q_network=learner.q_network, mixer=learner.mixer),
    }
    meta = {
        "n_agents": int(learner.n_agents),
        "n_actions": int(learner.n_actions),
        "add_agent_id": bool(getattr(learner, "add_agent_id_to_obs", True)),
        "device": learner.device,
    }
    return cfg, learner, env, nets, meta


def make_policy(nets: Dict[str, Net], sources: Sequence[str], meta: dict) -> TeamPolicy:
    return TeamPolicy(
        nets=nets,
        sources=sources,
        n_agents=meta["n_agents"],
        n_actions=meta["n_actions"],
        add_agent_id=meta["add_agent_id"],
        device=meta["device"],
    )


# --------------------------------------------------------------------------- #
# Parallel branch runner.
# --------------------------------------------------------------------------- #
class BranchRunner:
    """Runs the branch games of one probe state on several parallel maps.

    SMAC v1 restarts a map with a fresh random layout, so a branch can only
    reproduce the recorded state if the map is relaunched from the same seed
    (`reset_env`).  A relaunch costs about four seconds, so the branches of one
    state are spread over several environments that were all created with the
    same seed: they start from the same layout, and each of them is used by one
    thread at a time.
    """

    def __init__(self, cfg: dict, seed: int, workers: int = 8) -> None:
        self.cfg = cfg
        self.seed = int(seed)
        self.workers = max(1, int(workers))
        self.envs = [make_env(cfg, seed=self.seed) for _ in range(self.workers)]
        self._free = queue.Queue()
        for i in range(self.workers):
            self._free.put(i)

    def env_for(self) -> Tuple[int, object]:
        index = self._free.get()
        return index, self.envs[index]

    def release(self, index: int) -> None:
        self._free.put(index)

    def run_jobs(self, jobs: Sequence[callable]) -> List:
        """Run `jobs` (each a callable taking an env) over the pool, in order.

        A branch that raises (a failed map relaunch, a lost SC2 process) is
        reported as a failed branch, not as a crash of the whole measurement.
        """
        results: List = [None] * len(jobs)

        def worker(slot: int, job: callable):
            index, env = self.env_for()
            try:
                results[slot] = job(env)
            except BaseException as exc:  # noqa: BLE001 - env failures vary
                results[slot] = (None, f"env_error:{type(exc).__name__}")
                print(
                    f"[branch] job {slot} failed: {type(exc).__name__}: {exc}",
                    flush=True,
                )
            finally:
                self.release(index)

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = [pool.submit(worker, i, job) for i, job in enumerate(jobs)]
            for future in futures:
                future.result()
        return results

    def close(self) -> None:
        for env in self.envs:
            try:
                env.close()
            except Exception:
                pass
