"""Replay selection for Experiment 3: which offline fragments enter a batch.

Three ways of scoring the same offline fragments, all of them consuming the
same fragment pool and the same update rule:

``per_action``
    the teacher's decision margin at the executed action, averaged over the
    whole fragment;
``history_window``
    the same margin averaged over an equal-length window at the end of the
    fragment (the window the pattern arm also sees);
``pattern``
    the fragment's learned coordination pattern, scored by how often the
    current policy produces that pattern.

The pattern arm and the window arm must receive exactly the same trajectory
information: same window length, same time range, same fragments. The window
features below are computed from the last `window` steps only, and the
pattern is a function of those features alone.

Sampling is weighted, without replacement, and uses one uniform per fragment
per update. Because every arm draws its uniforms from the same seeded
generator in the same order, two arms differ only through the weights and the
sampling noise is common (Efraimidis-Spirakis keys).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MODES = ("uniform", "per_action", "history_window", "pattern")


# --------------------------------------------------------------------------- #
# Window features.
# --------------------------------------------------------------------------- #
def joint_vocabulary(
    actions: np.ndarray, filled: np.ndarray, top_k: int = 16
) -> np.ndarray:
    """The most frequent joint actions of the corpus, as a fixed vocabulary.

    A fixed vocabulary keeps the feature space identical for the offline
    fragments and for the online episodes, which is what makes the online
    pattern histogram comparable with the offline one.
    """
    acts = actions[:, :, :, 0].astype(np.int64)
    valid = filled[:, :, 0] > 0.5
    keys = acts[valid]
    if keys.size == 0:
        return np.zeros((0, acts.shape[-1]), dtype=np.int64)
    flat = keys.reshape(-1, acts.shape[-1])
    uniq, counts = np.unique(flat, axis=0, return_counts=True)
    order = np.argsort(-counts)[: int(top_k)]
    return uniq[order].astype(np.int64)


def _features_from_actions(
    acts: np.ndarray, valid: np.ndarray, vocab: np.ndarray, n_agents: int, n_actions: int
) -> np.ndarray:
    """Feature vector of one window.

    The representation is the histogram of the joint actions inside the window,
    restricted to a fixed vocabulary and L2-normalised.  On this corpus the
    joint histogram separates clearly (held-out silhouette around 0.6) while
    the per-agent marginals do not (around 0.07), so the joint move is what
    carries the coordination pattern.

    acts   [T, N] actions inside the window
    valid  [T] mask of the steps that belong to the window
    """
    steps = np.flatnonzero(valid)
    if steps.size == 0 or vocab.shape[0] == 0:
        return np.zeros(vocab.shape[0], dtype=np.float64)
    a = acts[steps]
    joint_feats = np.zeros(vocab.shape[0], dtype=np.float64)
    lookup = {tuple(int(x) for x in row): j for j, row in enumerate(vocab)}
    for row in a:
        j = lookup.get(tuple(int(x) for x in row))
        if j is not None:
            joint_feats[j] += 1.0
    joint_feats /= float(steps.size)
    norm = float(np.linalg.norm(joint_feats))
    if norm > 1e-12:
        joint_feats = joint_feats / norm
    return joint_feats


def dataset_window_features(
    actions: np.ndarray,
    filled: np.ndarray,
    window: int,
    vocab: np.ndarray,
    n_agents: int,
    n_actions: int,
) -> np.ndarray:
    """Window features for every episode of a padded dataset batch."""
    acts = actions[:, :, :, 0].astype(np.int64)
    mask = filled[:, :, 0] > 0.5
    out = np.zeros((acts.shape[0], vocab.shape[0]), dtype=np.float64)
    for e in range(acts.shape[0]):
        length = int(mask[e].sum())
        if length == 0:
            continue
        start = max(0, length - int(window))
        out[e] = _features_from_actions(
            acts[e][start:], mask[e][start:], vocab, n_agents, n_actions
        )
    return out


def episode_window_features(
    episode: dict, window: int, vocab: np.ndarray, n_agents: int, n_actions: int
) -> np.ndarray:
    """Window features of one online episode (the dict form used by the buffer)."""
    steps = episode.get("steps", [])
    if not steps:
        return np.zeros(vocab.shape[0], dtype=np.float64)
    acts = np.stack(
        [np.asarray(s["actions"], dtype=np.int64).reshape(-1) for s in steps], axis=0
    )
    valid = np.ones(acts.shape[0], dtype=bool)
    start = max(0, acts.shape[0] - int(window))
    return _features_from_actions(acts[start:], valid[start:], vocab, n_agents, n_actions)


# --------------------------------------------------------------------------- #
# Patterns.
# --------------------------------------------------------------------------- #
@dataclass
class PatternArtifact:
    centroids: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    vocab: np.ndarray
    window: int
    k: int
    silhouette: float = float("nan")
    train_ids: List[int] = field(default_factory=list)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez(
            path,
            centroids=self.centroids,
            mean=self.mean,
            std=self.std,
            vocab=self.vocab,
            window=np.array([self.window]),
            k=np.array([self.k]),
            silhouette=np.array([self.silhouette]),
        )

    @classmethod
    def load(cls, path: str) -> "PatternArtifact":
        payload = np.load(path, allow_pickle=False)
        return cls(
            centroids=payload["centroids"],
            mean=payload["mean"],
            std=payload["std"],
            vocab=payload["vocab"],
            window=int(payload["window"][0]),
            k=int(payload["k"][0]),
            silhouette=float(payload["silhouette"][0]),
        )


def _kmeans_pp_init(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = x.shape[0]
    centers = [x[int(rng.integers(n))]]
    for _ in range(1, int(k)):
        d = ((x[:, None, :] - np.asarray(centers)[None]) ** 2).sum(axis=2).min(axis=1)
        total = float(d.sum())
        probs = d / total if total > 1e-12 else np.full(n, 1.0 / n)
        centers.append(x[int(rng.choice(n, p=probs))])
    return np.asarray(centers)


def kmeans(x: np.ndarray, k: int, seed: int = 0, n_init: int = 5, iters: int = 100):
    """A small deterministic k-means, so the pipeline needs no extra dependency."""
    rng = np.random.default_rng(int(seed))
    n = x.shape[0]
    k = int(max(1, min(k, n)))
    best = None
    for _ in range(int(n_init)):
        centers = _kmeans_pp_init(x, k, rng)
        labels = np.zeros(n, dtype=np.int64)
        for _ in range(int(iters)):
            dist = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = dist.argmin(axis=1)
            new_centers = centers.copy()
            for j in range(k):
                members = x[new_labels == j]
                if members.size:
                    new_centers[j] = members.mean(axis=0)
            if np.array_equal(new_labels, labels) and np.allclose(new_centers, centers):
                centers = new_centers
                labels = new_labels
                break
            labels, centers = new_labels, new_centers
        inertia = float(((x - centers[labels]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, centers.copy(), labels.copy())
    return best[1], best[2], best[0]


def silhouette(x: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette coefficient on a sample (O(n^2), used on a held-out split)."""
    n = x.shape[0]
    if n < 3:
        return float("nan")
    dist = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2))
    values = []
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        if not same.any():
            continue
        a = dist[i, same].mean()
        b = min(
            dist[i, labels == other].mean() for other in np.unique(labels) if other != labels[i]
        )
        denom = max(a, b)
        values.append(0.0 if denom <= 1e-12 else (b - a) / denom)
    return float(np.mean(values)) if values else float("nan")


def fit_patterns(
    features: np.ndarray,
    k: int = 8,
    seed: int = 0,
    train_fraction: float = 0.8,
    vocab: Optional[np.ndarray] = None,
    window: int = 0,
) -> PatternArtifact:
    """Cluster the window features into learned coordination patterns.

    The clustering is fitted on a training split and scored on the held-out
    split, so the pattern is a learned structure rather than a relabelling of
    the corpus.
    """
    n = features.shape[0]
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_train = max(int(train_fraction * n), 1)
    train_idx = order[:n_train]
    val_idx = order[n_train:]
    mean = features[train_idx].mean(axis=0)
    std = features[train_idx].std(axis=0) + 1e-6
    scaled = (features - mean) / std
    centroids, labels, _ = kmeans(scaled[train_idx], k=k, seed=int(seed))
    sil = float("nan")
    if val_idx.size > 1:
        dist = ((scaled[val_idx, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        sil = silhouette(scaled[val_idx], dist.argmin(axis=1))
    return PatternArtifact(
        centroids=centroids.astype(np.float64),
        mean=mean,
        std=std,
        vocab=np.zeros((0, 0), dtype=np.int64) if vocab is None else np.asarray(vocab),
        window=int(window),
        k=int(centroids.shape[0]),
        silhouette=sil,
        train_ids=[int(i) for i in train_idx],
    )


def assign_patterns(features: np.ndarray, artifact: PatternArtifact) -> np.ndarray:
    scaled = (features - artifact.mean) / artifact.std
    dist = ((scaled[:, None, :] - artifact.centroids[None, :, :]) ** 2).sum(axis=2)
    return dist.argmin(axis=1).astype(np.int64)


# --------------------------------------------------------------------------- #
# Weighted sampling.
# --------------------------------------------------------------------------- #
def sample_weighted_indices(
    weights: np.ndarray, uniforms: np.ndarray, n: int
) -> np.ndarray:
    """Weighted sampling without replacement (Efraimidis-Spirakis keys).

    `uniforms` holds one value per fragment and is shared between arms, so the
    only difference between two arms is the weight vector.
    """
    w = np.asarray(weights, dtype=np.float64)
    u = np.clip(np.asarray(uniforms, dtype=np.float64), 1e-12, 1.0)
    keys = -np.log(u) / np.maximum(w, 1e-12)
    n = int(min(n, w.size))
    idx = np.argpartition(keys, n - 1)[:n]
    return np.sort(idx)


def shifted_linear_weights(scores: np.ndarray, floor: float = 1e-3) -> np.ndarray:
    """Monotone transform of a score into a positive weight."""
    s = np.asarray(scores, dtype=np.float64)
    span = float(s.max() - s.min())
    if span <= 1e-12:
        return np.ones_like(s)
    return (s - s.min()) / span + float(floor)


# --------------------------------------------------------------------------- #
# Selector used by the online trainer.
# --------------------------------------------------------------------------- #
class ReplaySelector:
    """Chooses which offline episodes enter an update.

    mode 'uniform'         : the current code path (no weights).
    mode 'per_action'      : static weights from the teacher's action margin.
    mode 'history_window'  : static weights from the same margin over the
                             equal-length window.
    mode 'pattern'         : weights from the current policy's pattern
                             histogram, refreshed from the online buffer.
    """

    def __init__(
        self,
        mode: str,
        n_episodes: int,
        seed: int,
        weights: Optional[np.ndarray] = None,
        artifact: Optional[PatternArtifact] = None,
        pattern_ids: Optional[np.ndarray] = None,
        n_agents: int = 0,
        n_actions: int = 0,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown replay selection mode: {mode}")
        self.mode = mode
        self.n_episodes = int(n_episodes)
        self.rng = np.random.default_rng(int(seed))
        self.weights = None if weights is None else np.asarray(weights, dtype=np.float64)
        self.artifact = artifact
        self.pattern_ids = None if pattern_ids is None else np.asarray(pattern_ids, dtype=np.int64)
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.histogram: Optional[np.ndarray] = None
        self.n_updates = 0
        if self.mode == "pattern" and self.pattern_ids is not None:
            # Before the online buffer has produced any pattern, every offline
            # fragment gets the same weight.
            self.histogram = np.ones(self.artifact.k, dtype=np.float64) / float(self.artifact.k)

    # -- weights ---------------------------------------------------------- #
    def current_weights(self) -> np.ndarray:
        if self.mode in ("per_action", "history_window"):
            return self.weights
        if self.mode == "pattern":
            if self.histogram is None:
                return np.ones(self.n_episodes, dtype=np.float64)
            return self.histogram[self.pattern_ids]
        return np.ones(self.n_episodes, dtype=np.float64)

    # -- sampling --------------------------------------------------------- #
    def sample_indices(self, n: int) -> np.ndarray:
        if self.mode == "uniform":
            return self.rng.choice(self.n_episodes, size=int(min(n, self.n_episodes)), replace=False)
        weights = self.current_weights()
        uniforms = self.rng.random(self.n_episodes)
        return sample_weighted_indices(weights, uniforms, int(n))

    # -- dynamic update for the pattern arm -------------------------------- #
    def observe(self, episodes: Sequence[dict]) -> None:
        if self.mode != "pattern" or self.artifact is None or not episodes:
            return
        feats = np.stack(
            [
                episode_window_features(
                    ep, self.artifact.window, self.artifact.vocab, self.n_agents, self.n_actions
                )
                for ep in episodes
            ]
        )
        ids = assign_patterns(feats, self.artifact)
        counts = np.bincount(ids, minlength=self.artifact.k).astype(np.float64)
        total = float(counts.sum())
        if total <= 0:
            return
        # Laplace smoothing keeps every pattern reachable.
        smoothed = (counts + 1.0) / (total + float(self.artifact.k))
        self.histogram = smoothed
        self.n_updates += 1
