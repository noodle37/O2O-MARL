"""Instrumentation and cross-run experience injection for the SE attribution experiments.

Every hook here is gated by config (sage.instrument / sage.inject / sage.ckpt_every).
With those unset the online loop behaves exactly as before.

Three pieces:
- collection-side episode scoring + a reservoir harvest of full episodes (for injection);
- per-update signed-TD-error statistics;
- an InjectionPool that replays harvested episodes (corrective or ordinary subset)
  into another run's online batch without changing batch size / update count / env budget.
"""

from __future__ import annotations

import os
import pickle
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from training.q_metrics import discounted_returns


def episode_score(episode: Dict[str, Any], gamma: float) -> Dict[str, float]:
    steps = episode["steps"]
    rewards = [float(s["reward"]) for s in steps]
    ret = float(sum(rewards))
    rtg = discounted_returns(rewards, gamma)
    q_tot = np.asarray([float(s.get("q_tot", np.nan)) for s in steps], dtype=np.float64)
    overest = float(np.mean(q_tot - rtg)) if np.all(np.isfinite(q_tot)) else float("nan")
    last = steps[-1]
    if bool(last.get("battle_won", False)):
        outcome = "win"
    elif bool(last.get("episode_limit", False)):
        outcome = "timeout"
    else:
        outcome = "wipe"
    dev = [int(np.asarray(s["explored"]).sum()) for s in steps if "explored" in s]
    mean_dev = float(np.mean(dev)) if dev else 0.0
    return {
        "return": ret,
        "overestimation": overest,
        "outcome": outcome,
        "length": float(len(steps)),
        "mean_dev": mean_dev,
    }


class HarvestWriter:
    """Reservoir-sample full episodes (with scores) to disk for later injection.

    A uniform reservoir keeps storage bounded while covering the whole run; the
    corrective subset is selected from it at injection time.
    """

    def __init__(self, path: str, gamma: float, reservoir_size: int = 2000,
                 snapshot_every: int = 500_000, seed: int = 0):
        self.path = path
        self.gamma = float(gamma)
        self.reservoir_size = int(reservoir_size)
        self.snapshot_every = int(snapshot_every)
        self.rng = np.random.default_rng(seed)
        self.records: List[Dict[str, Any]] = []
        self.seen = 0
        self._last_snapshot = 0
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    def add(self, episode: Dict[str, Any], t_env: int) -> None:
        score = episode_score(episode, self.gamma)
        rec = {"episode": episode, "score": score, "t_env": int(t_env)}
        self.seen += 1
        if len(self.records) < self.reservoir_size:
            self.records.append(rec)
        else:
            j = int(self.rng.integers(self.seen))
            if j < self.reservoir_size:
                self.records[j] = rec
        if self.snapshot_every > 0 and t_env - self._last_snapshot >= self.snapshot_every:
            self._last_snapshot = int(t_env)
            self._dump(self.path + f".t{int(t_env)}")

    def save(self) -> str:
        return self._dump(self.path)

    def _dump(self, path: str) -> str:
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"gamma": self.gamma, "seen": self.seen, "records": self.records}, f)
        os.replace(tmp, path)
        return path


class InjectionPool:
    """Harvested episodes selected for injection.

    corrective: overestimation >= pool median AND return <= pool median.
    ordinary:   a random subset of the SAME size (fixed seed), so C and D inject
                equal amounts of distinct experience.
    """

    def __init__(self, path: str, mode: str, seed: int = 0):
        with open(path, "rb") as f:
            data = pickle.load(f)
        records = data["records"]
        over = np.asarray([r["score"]["overestimation"] for r in records], dtype=np.float64)
        ret = np.asarray([r["score"]["return"] for r in records], dtype=np.float64)
        finite = np.isfinite(over)
        if not finite.any():
            raise ValueError(f"no finite overestimation scores in harvest {path}")
        mo = float(np.median(over[finite]))
        mr = float(np.median(ret))
        corr_idx = np.where(finite & (over >= mo) & (ret <= mr))[0]
        if len(corr_idx) == 0:
            corr_idx = np.where(finite)[0]
        rng = np.random.default_rng(seed)
        if mode == "corrective":
            idx = corr_idx
        elif mode == "ordinary":
            idx = rng.choice(len(records), size=len(corr_idx), replace=False)
        else:
            raise ValueError(f"unknown inject mode {mode}")
        self.episodes = [records[int(i)]["episode"] for i in idx]
        self.mode = mode
        self.n_corrective = int(len(corr_idx))
        self.rng = np.random.default_rng(seed + 1)

    def __len__(self) -> int:
        return len(self.episodes)

    def draw(self, k: int) -> List[Dict[str, Any]]:
        if k <= 0 or not self.episodes:
            return []
        picks = self.rng.integers(len(self.episodes), size=k)
        return [self.episodes[int(p)] for p in picks]


def td_error_stats(signed: torch.Tensor, mask: torch.Tensor, offline_bs: int) -> Dict[str, float]:
    """signed, mask: [B, T]. Fraction / magnitude of negative vs positive TD error."""
    m = mask > 0
    neg = (signed < 0) & m
    pos = (signed > 0) & m
    n = m.sum().clamp(min=1)
    stats = {
        "sage/td_frac_neg": float(neg.sum().item() / n.item()),
        "sage/td_mean_abs_neg": float((signed.abs() * neg).sum().item() / neg.sum().clamp(min=1).item()),
        "sage/td_mean_abs_pos": float((signed.abs() * pos).sum().item() / pos.sum().clamp(min=1).item()),
    }
    if offline_bs > 0:
        off_m = m.clone()
        off_m[offline_bs:] = False
        on_m = m.clone()
        on_m[:offline_bs] = False
        off_neg = (signed < 0) & off_m
        on_neg = (signed < 0) & on_m
        stats["sage/td_frac_neg_offline"] = float(off_neg.sum().item() / off_m.sum().clamp(min=1).item())
        stats["sage/td_frac_neg_online"] = float(on_neg.sum().item() / on_m.sum().clamp(min=1).item())
    return stats


class WindowAccumulator:
    """Per-window aggregates of episode outcomes / returns / deviators and TD error."""

    def __init__(self, low_return_threshold: float = 10.0):
        self.low_return_threshold = float(low_return_threshold)
        self.reset()

    def reset(self) -> None:
        self.returns: List[float] = []
        self.outcomes: List[str] = []
        self.lengths: List[float] = []
        self.devs: List[float] = []
        self.overests: List[float] = []
        self.td_frac_neg: List[float] = []
        self.td_abs_neg: List[float] = []

    def add_episode(self, score: Dict[str, float]) -> None:
        self.returns.append(score["return"])
        self.outcomes.append(score["outcome"])
        self.lengths.append(score["length"])
        self.devs.append(score["mean_dev"])
        if np.isfinite(score["overestimation"]):
            self.overests.append(score["overestimation"])

    def add_td(self, logs: Dict[str, float]) -> None:
        if "sage/td_frac_neg" in logs:
            self.td_frac_neg.append(logs["sage/td_frac_neg"])
            self.td_abs_neg.append(logs["sage/td_mean_abs_neg"])

    def summary(self) -> Dict[str, float]:
        n = len(self.returns)
        if n == 0:
            return {}
        ret = np.asarray(self.returns)
        out = {
            "se/n_episodes": float(n),
            "se/win_rate": self.outcomes.count("win") / n,
            "se/timeout_rate": self.outcomes.count("timeout") / n,
            "se/wipe_rate": self.outcomes.count("wipe") / n,
            "se/mean_length": float(np.mean(self.lengths)),
            "se/mean_return": float(ret.mean()),
            "se/return_p10": float(np.percentile(ret, 10)),
            "se/return_p50": float(np.percentile(ret, 50)),
            "se/return_p90": float(np.percentile(ret, 90)),
            "se/low_return_frac": float(np.mean(ret < self.low_return_threshold)),
            "se/mean_dev": float(np.mean(self.devs)),
        }
        if self.overests:
            out["se/mean_overestimation"] = float(np.mean(self.overests))
        if self.td_frac_neg:
            out["se/td_frac_neg"] = float(np.mean(self.td_frac_neg))
            out["se/td_mean_abs_neg"] = float(np.mean(self.td_abs_neg))
        return out
