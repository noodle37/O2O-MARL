"""Mode-aware structured exploration for the SAGE online phase.

The base policy (qmix.policy.EvalPolicyMixin) explores with an independent
per-agent epsilon of eps / n_agents, so a flip draws the joint action from the
product of the per-agent marginals.  Most of those joint actions never appear
in the offline data, and the critic has nothing reliable to say about them.

This module keeps the exploration budget unchanged and restricts where a flip
may land.  The frozen discovery encoder labels a window of segment_length steps
of (state, joint action) with a skill, so a candidate flip can be scored before
it is executed: it is accepted only when the window keeps the skill it had
under the greedy joint action.

Arms, selected by sage.explore_mode:

none
    Delegate to the base policy.  With sage.sequential_explore set this is the
    one-agent-at-a-time control: exactly one agent flips to a uniformly random
    legal action with probability eps.
mode
    One agent flips; the flip is accepted only when the argmax skill of the
    window is unchanged.
compat
    mode plus a density floor under a skill-conditioned reference policy.  The
    reference policy is a separate artifact; without it this arm raises.

The budget matches the base policy in expectation: the base flips
Binomial(n_agents, eps / n_agents) agent-actions per step (mean eps) and this
module flips at most one agent-action per step at a controlled rate that tracks
eps.  FlipBudget closes the loop on accepted flips so that rejected candidates
do not silently lower the exploration volume.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

MODES = ("none", "mode", "compat")


def obs_input(
    observation: np.ndarray,
    last_action: Optional[int],
    agent_index: int,
    *,
    n_actions: int,
    n_agents: int,
    add_agent_id: bool,
    device: torch.device,
) -> torch.Tensor:
    """Per-agent network input, matching EvalPolicyMixin.select_actions_eval."""
    obs = torch.from_numpy(observation).float().to(device)
    if last_action is None:
        last_oh = torch.zeros(n_actions, device=device)
    else:
        last_oh = F.one_hot(
            torch.tensor(int(last_action), device=device), n_actions
        ).float()
    pieces = [obs, last_oh]
    if add_agent_id:
        pieces.append(
            F.one_hot(torch.tensor(agent_index, device=device), n_agents).float()
        )
    return torch.cat(pieces, dim=-1).unsqueeze(0)


class FlipBudget:
    """Integral controller keeping accepted flips per step at the target rate.

    The base policy flips eps agent-actions per step in expectation.  Rejections
    make the realised rate lower, which would confound an arm comparison with a
    change in exploration volume, so the attempt probability is scaled by a
    multiplier that tracks target / realised.
    """

    def __init__(self, *, control: bool = True, ema_rate: float = 1e-3, gain: float = 0.02):
        self.control = bool(control)
        self.ema_rate = float(ema_rate)
        self.gain = float(gain)
        self.boost = 1.0
        self.realised: Optional[float] = None

    def attempt_rate(self, target: float) -> float:
        if not self.control:
            return float(min(1.0, max(0.0, target)))
        return float(min(1.0, max(0.0, self.boost * target)))

    def observe(self, target: float, flipped: bool) -> None:
        value = 1.0 if flipped else 0.0
        if self.realised is None:
            self.realised = value
        else:
            self.realised = (1.0 - self.ema_rate) * self.realised + self.ema_rate * value
        if not self.control or target <= 0.0:
            return
        ratio = target / max(self.realised, 1e-6)
        self.boost = float(np.clip(self.boost * ratio**self.gain, 0.05, 20.0))


class ModeAwareExplorer:
    """Flips one agent action, constrained to keep the skill of the window."""

    def __init__(
        self,
        discovery,
        *,
        mode: str = "mode",
        confidence: float = 0.0,
        reference=None,
        reference_threshold: float = 0.0,
        control: bool = True,
    ):
        if mode not in MODES:
            raise ValueError(f"Unknown explore mode: {mode}")
        if mode == "compat" and reference is None:
            raise ValueError("explore_mode=compat requires a skill-conditioned reference")
        self.discovery = discovery
        self.mode = mode
        self.confidence = float(confidence)
        self.reference = reference
        self.reference_threshold = float(reference_threshold)
        self.budget = FlipBudget(control=control)
        self.n_skills = int(discovery.n_skills)
        self.n_agents = int(discovery.n_agents)
        self.n_actions = int(discovery.n_actions)
        self.segment_length = int(discovery.segment_length)
        self.device = discovery.device
        self.row_dim = int(discovery.state_dim) + self.n_agents * self.n_actions
        self.reset_stats()

    # ------------------------------------------------------------------ stats
    def reset_stats(self) -> None:
        self.stats: Dict[str, float] = {
            "steps": 0.0,
            "attempts": 0.0,
            "accepted": 0.0,
            "rejected_mode": 0.0,
            "rejected_reference": 0.0,
            "no_candidate": 0.0,
        }

    def snapshot(self) -> Dict[str, float]:
        steps = max(self.stats["steps"], 1.0)
        out = {f"sage/explore_{key}": value for key, value in self.stats.items()}
        out["sage/explore_accepted_rate"] = self.stats["accepted"] / steps
        out["sage/explore_attempt_rate"] = self.stats["attempts"] / steps
        out["sage/explore_boost"] = float(self.budget.boost)
        out["sage/explore_realised_ema"] = float(
            self.budget.realised if self.budget.realised is not None else 0.0
        )
        return out

    # ----------------------------------------------------------------- window
    def _slot(self, state: Dict[str, Any]) -> Dict[str, Any]:
        slot = state.get("explore")
        if slot is None:
            slot = {"t": 0, "start": -1, "rows": None, "pos": 0, "state": None}
            state["explore"] = slot
        return slot

    def _prepare(self, slot: Dict[str, Any], env_state) -> None:
        """Aligned window bookkeeping, matching the offline labelling convention.

        The discovery labels non-overlapping windows starting at multiples of
        segment_length, so the online window has to be aligned the same way or the
        encoder sees an input distribution it was not trained on.
        """
        t = int(slot["t"])
        start = (t // self.segment_length) * self.segment_length
        if slot["rows"] is None or slot["start"] != start:
            slot["rows"] = torch.zeros(
                self.segment_length, self.row_dim, device=self.device
            )
            slot["start"] = start
        slot["pos"] = t - start
        slot["state"] = torch.as_tensor(
            env_state, dtype=torch.float32, device=self.device
        )

    @torch.no_grad()
    def _posterior(self, slot: Dict[str, Any], joints: torch.Tensor) -> torch.Tensor:
        """Skill posterior of the window for each candidate joint action."""
        count = joints.shape[0]
        rows = slot["rows"].unsqueeze(0).repeat(count, 1, 1)
        state = slot["state"].unsqueeze(0).expand(count, -1)
        one_hot = F.one_hot(joints.long(), self.n_actions).float().flatten(start_dim=1)
        rows[:, slot["pos"]] = torch.cat([state, one_hot], dim=-1)
        mask = torch.zeros(count, self.segment_length, device=self.device)
        mask[:, : slot["pos"] + 1] = 1.0
        logits = self.discovery.global_encoder(rows, mask)
        return F.softmax(logits.float(), dim=-1)

    # ---------------------------------------------------------------- propose
    @torch.no_grad()
    def propose(
        self,
        slot: Dict[str, Any],
        *,
        greedy_joint: np.ndarray,
        legals: Sequence[torch.Tensor],
        observations: Optional[Dict[str, np.ndarray]] = None,
        last_actions: Optional[Dict[str, Any]] = None,
        agents: Optional[Sequence[str]] = None,
        rng: np.random.Generator,
    ) -> Optional[Tuple[int, int]]:
        """Pick one agent and a replacement action, or None when all fail."""
        greedy = torch.as_tensor(greedy_joint, dtype=torch.long, device=self.device)
        reference_skill = int(
            self._posterior(slot, greedy.unsqueeze(0))[0].argmax().item()
        )
        for agent_index in rng.permutation(self.n_agents):
            candidates = [
                int(a)
                for a in torch.nonzero(legals[agent_index], as_tuple=False).squeeze(-1)
                if int(a) != int(greedy_joint[agent_index])
            ]
            if not candidates:
                continue
            joints = greedy.unsqueeze(0).repeat(len(candidates), 1)
            joints[:, agent_index] = torch.as_tensor(
                candidates, dtype=torch.long, device=self.device
            )
            posterior = self._posterior(slot, joints)
            keep = posterior.argmax(dim=-1) == reference_skill
            if self.confidence > 0.0:
                keep = keep & (posterior.max(dim=-1).values >= self.confidence)
            mode_pass = int(keep.sum().item())
            if self.reference is not None and mode_pass and agents is not None:
                density = self.reference.density(
                    agent_index,
                    observations[agents[agent_index]],
                    (last_actions or {}).get(agents[agent_index]),
                    candidates,
                    reference_skill,
                )
                keep = keep & (density >= self.reference_threshold)
                self.stats["rejected_reference"] += float(
                    mode_pass - int(keep.sum().item())
                )
            self.stats["rejected_mode"] += float(len(candidates) - mode_pass)
            if not bool(keep.any()):
                continue
            accepted = [c for c, k in zip(candidates, keep.tolist()) if k]
            return agent_index, int(accepted[int(rng.integers(len(accepted)))])
        self.stats["no_candidate"] += 1.0
        return None

    # ------------------------------------------------------------------- api
    def begin_step(self, state: Dict[str, Any], env_state, target: float) -> bool:
        slot = self._slot(state)
        self._prepare(slot, env_state)
        self.stats["steps"] += 1.0
        attempt = float(np.random.rand()) < self.budget.attempt_rate(target)
        if attempt:
            self.stats["attempts"] += 1.0
        return attempt

    def commit(self, state: Dict[str, Any], joint: np.ndarray) -> None:
        """Write the executed joint action into the window and advance the step."""
        slot = self._slot(state)
        one_hot = (
            F.one_hot(
                torch.as_tensor(joint, dtype=torch.long, device=self.device),
                self.n_actions,
            )
            .float()
            .flatten()
        )
        slot["rows"][slot["pos"]] = torch.cat([slot["state"], one_hot], dim=-1)
        slot["t"] = int(slot["t"]) + 1

    def record(self, target: float, flipped: bool) -> None:
        if flipped:
            self.stats["accepted"] += 1.0
        self.budget.observe(target, flipped)
