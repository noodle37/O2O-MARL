#!/usr/bin/env python3
"""Numerical checks for Global Forward KL, Adaptive Team-level JEPA and the planner."""

from __future__ import annotations

import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from jepa.learner import JEPAKLLearner
from jepa.networks import AdaptiveTeamJEPA
from jepa.planner import LatentDynamicsPlanner
from qmix.networks import QMixer
from utils.paths import ensure_project_root


def make_batch(learner: JEPAKLLearner, b: int = 4, t: int = 6) -> dict:
    g = torch.Generator().manual_seed(0)
    n, a = learner.n_agents, learner.n_actions
    return {
        "obs": torch.randn(b, t, n, learner.obs_dim, generator=g, device=learner.device),
        "actions": torch.randint(0, a, (b, t, n, 1), generator=g, device=learner.device),
        "state": torch.randn(b, t, learner.state_dim, generator=g, device=learner.device),
        "reward": torch.randn(b, t, 1, generator=g, device=learner.device),
        "terminated": torch.zeros(b, t, 1, device=learner.device),
        "filled": torch.ones(b, t, 1, device=learner.device),
        "avail_actions": torch.ones(b, t, n, a, dtype=torch.bool, device=learner.device),
    }


def verify_kl() -> None:
    import copy

    learner = JEPAKLLearner(2, 3, 4, 5, device="cpu")
    learner.ref_q_network = copy.deepcopy(learner.q_network)
    for p in learner.ref_q_network.parameters():
        p.requires_grad_(False)
    batch = make_batch(learner)
    batch["avail_actions"][0, 0, 0, 2] = False
    batch["actions"][0, 0, 0, 0] = 1
    mac_out = learner._forward_qs(batch)
    with torch.no_grad():
        for p in learner.q_network.parameters():
            p.add_(0.01)
    mac_out = learner._forward_qs(batch)

    loss = learner.global_forward_kl(batch, mac_out, batch["filled"][:, :-1], offline_bs=2)
    assert loss.item() >= 0.0, loss.item()
    loss.backward()
    assert learner.ref_q_network.fc1.weight.grad is None
    assert learner.q_network.fc1.weight.grad is not None

    with torch.no_grad():
        ref_out = learner._unroll(
            learner.ref_q_network,
            learner._augment_obs(batch["obs"], batch["actions"]),
            learner._resets_from_batch(batch),
        )
        cur_log = F.log_softmax(mac_out.masked_fill(~batch["avail_actions"], -1e9), dim=-1)
        ref_log = F.log_softmax(ref_out.masked_fill(~batch["avail_actions"], -1e9), dim=-1)
        manual = (ref_log.exp() * (ref_log - cur_log)).sum(-1).sum(-1)[:, :-1]
        expected = manual[:2].mean()
    assert torch.allclose(loss.detach(), expected, atol=1e-6), (loss.item(), expected.item())

    online_only = learner.global_forward_kl(batch, mac_out, batch["filled"][:, :-1], offline_bs=0)
    assert online_only.item() == 0.0
    print("[ok] Global Forward KL: direction, legal mask, offline-only mask, frozen reference")


def verify_train_step() -> None:
    learner = JEPAKLLearner(2, 3, 4, 5, device="cpu")
    import copy

    learner.ref_q_network = copy.deepcopy(learner.q_network)
    for p in learner.ref_q_network.parameters():
        p.requires_grad_(False)
    batch = make_batch(learner)
    with torch.no_grad():
        for p in learner.q_network.parameters():
            p.add_(0.05)
    w_before = learner.q_network.fc2.weight.detach().clone()
    ref_before = learner.ref_q_network.fc2.weight.detach().clone()
    logs = learner.train_on_batch(batch, jepa_batch=batch, offline_bs=2, eta=1.0)
    assert learner.q_network.fc2.weight.grad is not None
    assert not torch.equal(learner.q_network.fc2.weight.detach(), w_before)
    assert torch.equal(learner.ref_q_network.fc2.weight.detach(), ref_before)
    assert logs["train/distill_kl"] > 0.0
    print("[ok] Joint train step: QMIX student updates with live grads, reference stays frozen")


def verify_jepa_updates() -> None:
    jepa = AdaptiveTeamJEPA(5, 2, 3, tau_ema=0.9)
    before = {k: v.clone() for k, v in jepa.target_encoder.state_dict().items()}
    with torch.no_grad():
        for p in jepa.encoder.parameters():
            p.add_(0.5)
    jepa.ema_update()
    for k, v in jepa.target_encoder.state_dict().items():
        if v.dtype.is_floating_point:
            expected = 0.9 * before[k] + 0.1 * jepa.encoder.state_dict()[k]
            assert torch.allclose(v, expected, atol=1e-6)

    learner = JEPAKLLearner(2, 3, 4, 5, value_detach_state=True, device="cpu")
    batch = make_batch(learner)
    loss_pred, loss_value, _ = learner.jepa_losses(batch)
    learner.jepa_optimizer.zero_grad()
    loss_value.backward()
    assert all(p.grad is None for p in learner.jepa.encoder.parameters())
    assert all(p.grad is None for p in learner.jepa.predictor.parameters())
    assert all(p.grad is None for p in learner.jepa.target_encoder.parameters())
    assert any(p.grad is not None for p in learner.jepa.value_head.parameters())

    learner.jepa_optimizer.zero_grad()
    loss_pred, _, _ = learner.jepa_losses(batch)
    loss_pred.backward()
    assert all(p.grad is None for p in learner.jepa.value_head.parameters())
    assert any(p.grad is not None for p in learner.jepa.encoder.parameters())
    assert any(p.grad is not None for p in learner.jepa.action_encoder.parameters())
    assert any(p.grad is not None for p in learner.jepa.predictor.parameters())
    print("[ok] Adaptive Team-level JEPA: EMA update, cosine loss, module-wise gradient routing")


def verify_planner() -> None:
    torch.manual_seed(1)
    n_agents, n_actions = 3, 2
    jepa = AdaptiveTeamJEPA(4, n_agents, n_actions, latent_dim=8)
    mixer = QMixer(n_agents, 4, embed_dim=8, hypernet_embed=8)
    masked_q = torch.tensor(
        [[1.0, 0.2], [0.1, 0.9], [0.5, 0.5]]
    )
    legals = torch.tensor([[True, False], [True, True], [True, True]])
    masked_q = masked_q.masked_fill(~legals, -1e9)
    state = torch.randn(4)

    exhaustive = list(itertools.product(*[torch.nonzero(l).squeeze(-1).tolist() for l in legals]))
    cand = torch.tensor(exhaustive, dtype=torch.long)
    q_tots = []
    for row in cand:
        qs = torch.stack([masked_q[i, row[i]] for i in range(n_agents)]).view(1, 1, -1)
        q_tots.append(float(mixer(qs, state.view(1, 1, -1)).item()))
    best_exhaustive = exhaustive[int(torch.tensor(q_tots).argmax().item())]

    planner = LatentDynamicsPlanner(
        jepa=jepa, gamma=0.99, alpha=0.0, top_k=2, beam_width=8, n_diverse=4, normalize=False
    )
    chosen, info = planner.plan(masked_q, legals, state, mixer)
    assert tuple(chosen.tolist()) == best_exhaustive, (chosen.tolist(), best_exhaustive)
    assert bool(legals.gather(1, chosen.unsqueeze(-1)).all())
    assert info["n_candidates"] >= len(exhaustive)
    print("[ok] Latent Dynamics Planner: Top-K + beam recovers exhaustive QMIX argmax, legality")


def verify_offline_jepa_roundtrip() -> None:
    import tempfile

    learner = JEPAKLLearner(2, 3, 4, 5, device="cpu")
    batch = make_batch(learner)
    enc_before = learner.jepa.encoder.net[0].weight.detach().clone()
    logs = learner.jepa_train_step(batch)
    assert logs["train/jepa_pred_loss"] >= 0.0
    assert not torch.equal(learner.jepa.encoder.net[0].weight.detach(), enc_before)
    with tempfile.TemporaryDirectory() as tmp:
        path = f"{tmp}/jepa_offline.pt"
        learner.save_offline_jepa(path, seed=1, t_env=100)
        other = JEPAKLLearner(2, 3, 4, 5, device="cpu")
        other.load_offline_jepa(path)
        for k, v in learner.jepa.state_dict().items():
            assert torch.equal(v, other.jepa.state_dict()[k]), k
    print("[ok] Offline JEPA: TD(lambda)-supervised pretraining step and Theta_J^0 roundtrip")


if __name__ == "__main__":
    ensure_project_root()
    verify_kl()
    verify_train_step()
    verify_jepa_updates()
    verify_offline_jepa_roundtrip()
    verify_planner()
    print("All JEPA verification checks passed.")
    sys.exit(0)
