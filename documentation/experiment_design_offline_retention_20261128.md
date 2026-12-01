# Experimental design: offline retention under teammate shift, critic-guided release, and skill-based replay

> **Superseded.** The authoritative version of this plan is the Chinese document
> `documentation/experiment_plan_offline_retention_zh.md` (2026-11-28). This English file is kept
> only as a record of the earlier draft; do not work from it and do not cite it.

Date: 2026-11-28. Map: SMAC v1 `5m_vs_6m`, vault `cfcql / Medium`.
Scope: three experiments, each with one estimand, one pre-registered decision rule, and one
artifact. This document is a **design only** — no result is reported here.

---

## 0. The two kinds of answer, and which experiment produces which

The three experiments answer different questions, and two of the requested results must not be
inferred from one another.

| Result | Question it answers | Measurement protocol | Admissible claim |
|---|---|---|---|
| **Continuation value** | "Is this tactic good *now*, under these teammates?" | Branch games: force one joint action at a probe state, continue with a fixed policy, measure discounted return | Descriptive statement about the value of an action *at that state under that teammate condition* |
| **Replay (teaching) value** | "Does learning from these old fragments help within budget?" | Learning curves: identical checkpoint, identical budgets, only the replay selection differs | Causal statement about the *learning procedure* |

Rules that follow from this, and are enforced throughout this document:

1. **Branch-game returns never justify a replay claim.** A branch game has no gradient step in it.
   If a fragment set `Z` looks good in branch games, that says the *tactic* was good when it was
   produced under the then-current teammates. It says nothing about whether replaying it now helps
   the student.
2. **Learning curves never justify a "good action now" claim.** A better learning curve says the
   procedure extracts more value from the budget; it does not say the offline joint action was the
   right action at any particular state.
3. **A label is not a mechanism.** If `z` is only a *fragment label* (cluster id, skill id, source
   tag, "this came from the offline teacher"), then the label's historical return is a property of
   the past, and **cannot** be used to infer replay benefit. Whenever `z` is only a label, the
   admissible test for "replaying `z` helps" is the learning-curve protocol (Experiment 3), and
   the result must be stated in learning-curve terms. Branch games on `z`-labelled fragments may be
   reported as *motivation only*, explicitly labelled as such.

Experiment 1 and Experiment 2 are continuation-value measurements. Experiment 3 is the only
replay-value measurement. This is why Experiment 3 is the one that must carry the "skills"
claim.

---

## 1. Assets, and what is actually available on disk

### 1.1 Checkpoints (verified present)

| Role | Path | Notes |
|---|---|---|
| Offline teacher (offline prior) | `checkpoints/dare_o2o_20261115/5m_vs_6m/offline/ovmse_paper_seed1_best.pt` | 10M offline steps. Final 32-ep greedy eval: return **12.96**, win **0.3125**, `q_bias` **+1.63** (read from `.../offline/offline.jsonl`, 964 eval rows) |
| Offline teacher (final, non-best) | `checkpoints/dare_o2o_20261115/5m_vs_6m/offline/ovmse_paper_seed1.pt` | same run, last iterate |
| Behaviour (BC) reference | `checkpoints/dare_o2o_20261115/5m_vs_6m/offline/behaviour/behaviour.pt` | cached BC model, used by DARE/CQL diagnostics |
| **Naturally fine-tuned teammate** | **does not exist yet — must be trained for this experiment** (§1.2) | see below |

### 1.2 The teammate must be produced by this experiment, not borrowed

Verified by inspection: **there is no clean 5m_vs_6m online fine-tuning checkpoint on disk.**

- `checkpoints/run3m_20261106/road/medium/seed1/` — a **ROAD** arm (adaptive offline/online
  mixing), i.e. mechanism-specific rather than a plain fine-tune of this teacher, and its final
  eval row has no return/win fields.
- `checkpoints/run3m_20261106/macal_*` — **MaCal-QL**, a different algorithm with its own
  offline prior, not a fine-tune of this teacher.
- `checkpoints/dare_smoke/5m/` — smoke-budget runs.

**None of these may appear in this design.** A teammate that is an artefact of an unrelated
algorithm comparison makes the teammate factor a function of that algorithm's quirks, and every
number downstream becomes uninterpretable.

**Checkpoint whitelist (guard against re-introducing an unrelated artefact).** This experiment
may use exactly two checkpoints: the offline teacher listed in §1.1, and the teammate trained
below. No other checkpoint on disk — from any algorithm-comparison batch, any smoke run, any
unrelated method — may be referenced, quoted as a baseline, or used as a teammate. If a
checkpoint is wanted but is not on the list, it must be trained by this experiment first, with
its provenance recorded.

**The teammate is therefore trained here, from the same offline checkpoint, with this repo's
canonical online protocol for this map** — i.e. plain OVMSE online fine-tuning, no extra
mechanism, no extra loss:

```bash
# teammate: canonical online fine-tuning from the SAME offline teacher
python train.py --config configs/5m_vs_6m.yaml phase=online \
    seed=1 \
    checkpoint_path=checkpoints/dare_o2o_20261115/5m_vs_6m/offline/ovmse_paper_seed1_best.pt \
    checkpoint_dir=checkpoints/exp_teammate_5m_vs_6m/seed1 \
    log_path=checkpoints/exp_teammate_5m_vs_6m/seed1/online.jsonl
```

Requirements on this run:

- **same teacher** as the offline condition (identical `checkpoint_path`), so the teammate
  differs from the offline condition *only* by online training;
- **periodic checkpoints** at 250k / 1M / 3M env steps
  (`ovm_diag.ckpt_every`, `ovm_diag.sample_path` optional) so the teammate factor can be
  treated as an **ordered ladder** (offline → 250k → 1M → 3M) rather than a binary contrast;
  this is the strongest available control against "the teammate is just a different sample";
- the run is logged with the same evaluation grid (32 greedy episodes every 10k steps) so the
  teammate's own competence is measurable and reportable — a teammate that is *worse* than the
  offline team would invalidate the interpretation of `M`;
- this same checkpoint is also the "**current team policy**" of Experiment 2, so one artefact
  serves both experiments;
- cost ≈ 2.5–3 h on one GPU; it can be launched immediately, in parallel with writing the
  Experiment-1/2 measurement scripts.

A second teammate from an independent seed (seed 2) is recommended but not required: with one
teammate, the teammate is a single training run and any conclusion is conditional on it
(stated as such in the report).

### 1.3 Data and environment

- Vault present: `vaults/cfcql/smac_v1/5m_vs_6m.vlt/{Medium,Medium-Replay,Mixed,Expert}`.
- `SC2PATH=/home/jxy/StarCraftII` is set; two RTX 2080 Ti available; project env
  `/home/jxy/miniconda3/envs/marlr/bin/python` (the same interpreter the existing launch
  scripts use).

### 1.4 Reusable primitives (do not rewrite these)

| Need | Existing code |
|---|---|
| Branch replay with a forced joint action, bit-exact prefix, state-mismatch discard | `scripts/verify_rank_reliability.py::branch_return` (returns `None, "state_mismatch"`) |
| Branch replay with per-agent force + RNN reconstruction | `scripts/probe_rank_flip.py::replay_from` |
| Teacher rollout recording obs/state/Q/legal per step | `scripts/retention_insight_core.py::teacher_rollout` |
| Policy transplant (per-agent source switching) and 2×2 factorial interaction machinery | `pv/exp2_shift.py::Net`, `run_episode` (also computes `g_i` and `I_ij`) |
| Hashed common-random-number perturbation across conditions | `scripts/run_one_sided_shift.py` (FNV-1a over `(noise_seed, episode, step, agent, stream)`) |
| Randomised verification of an offline preference against a live policy | `scripts/run_verified_prefs.py` (Insight B: `D=1` execute `a_off`, `D=0` execute `a_v`, IPW estimator) |
| Online support index (offline joint-support neighbourhood) | `scripts/verify_rank_reliability.py::SupportIndex` |
| Offline / online checkpoint IO, trainer snapshots | `utils/checkpoint.py` |

### 1.5 Known protocol hazards (design around them, do not discover them later)

- **SMAC v1 reset is not bit-exact across resets.** Per
  `documentation/experiment_reports/one_sided_shift_5m_vs_6m.md` §3, only episode 0's initial
  state is reproducible across processes; later resets inherit the previous episode's trajectory.
  Consequence: **never** compare two conditions by running two separate rollouts from a seed.
  Always use reset → replay prefix → force → continue, and check the probe-step state is
  bit-identical to the recorded one; discard mismatches and report the discard rate.
- **The probe state includes the joint action history.** The agent network is a GRU whose hidden
  state depends on the previous-action one-hots, so "same state" means *(state, action history)*.
  All branches of a probe must replay the identical prefix.
- **Cluster, do not pool, when reporting.** States within a rollout are correlated; episodes
  within a state are correlated. Cluster on `(state, replicate)` and use the paired structure across
  conditions of the same state.

---

## 2. Experiment 1 — Does the teammate change alter the *relative* payoff of an old action?

### 2.1 Question and estimand

The offline prior recommends a joint action at state `s`. The team it was trained with has since
been replaced by a naturally fine-tuned team. Two things can happen, and they have different
consequences:

- **(H-weak)** the whole team is worse under the new teammates, so the old action's absolute value
  falls, but it is *still* the better of the two candidate actions;
- **(H-swap)** the two candidate actions swap their relative order, so the offline prior now points
  at the *worse* action.

The estimand is the **difference-of-differences** of a forced-action branch payoff, i.e. the
interaction term of a 2×2 factorial:

```
Δ_off(s) = R(a_off ; teammates=offline) − R(a_alt ; teammates=offline)
Δ_on (s) = R(a_off ; teammates=online ) − R(a_alt ; teammates=online )

I(s)     = Δ_on(s) − Δ_off(s)      ← "relative payoff of the old action changed"
M(s)     = ½[R(a_off;on)+R(a_alt;on)] − ½[R(a_off;off)+R(a_alt;off)]   ← "whole team weaker"
```

`I ≈ 0` with `M < 0` is H-weak; `I ≠ 0` is H-swap. Both can be true at once, and the design
reports them separately precisely because "the whole team got weaker" and "the ranking of these
two actions flipped" demand different algorithmic responses.

### 2.2 Conditions (2 × 2 × probe state)

At each probe state `s` (with its joint action history):

| | `a_off` (offline-preferred action of the focal agent) | `a_alt` (same alternative in both teammate conditions) |
|---|---|---|
| **teammates = offline** | cell 1 | cell 2 |
| **teammates = online (fine-tuned)** | cell 3 | cell 4 |

The "online (fine-tuned)" teammate is **the canonical online fine-tuning run trained for this
experiment** (§1.2): same offline teacher, this repo's standard online protocol, no extra
mechanism. No checkpoint from an unrelated algorithm comparison enters this table.

- **Focal agent** `f`: fixed across the whole experiment (default `f = 0`; rotate over all five
  in a secondary pass, following the focus-rotation protocol already used in the one-sided shift
  report).
- **`a_off`**: the focal agent's greedy action under the frozen offline teacher at `s`.
- **`a_alt`**: the *same* alternative action in both teammate conditions. Two candidate
  definitions, pre-registered as primary/secondary:
  - **primary (data-supported)**: the runner-up by offline Q *among actions supported by the
    offline joint-support neighbourhood* of `s` — i.e. an action the offline data says is feasible;
  - **secondary (hard)**: the runner-up by offline Q over all legal actions.
  Rationale: with the primary definition, a null on `I` means "the offline preference survives
  the teammate change *among feasible actions*", which is the claim a retention rule needs. The
  secondary definition isolates the critic's raw preference from data support.
- **Continuation policy**: after the forced first action, *all five agents* continue greedily
  with the teammate condition's policy, except the focal agent, whose continuation policy is
  **fixed** across all four cells (default: the offline teacher, since the focal agent is
  playing the old policy). A robustness pass repeats with the focal agent continuing on the
  online policy.
- **Both teammates conditions use the same fixed continuation rule**, so `I` isolates the
  teammate change.
- **Ordered extension (preferred over a single binary contrast)**: repeat the 2×2 with the
  teammate taken from the periodic checkpoints of the same run (offline → 250k → 1M → 3M) and
  regress `I` on teammate strength. A binary offline-vs-online contrast cannot distinguish
  "the teammate changed" from "the teammate got stronger by some amount"; the ladder can, and
  it uses one training run so no extra run-to-run variance is introduced.

### 2.3 Probe states, branches, replicates

- **Probe set (primary)**: states taken from *successful* offline-teacher trajectories at
  `frac ∈ {0.3, 0.7}` of the episode (the protocol from
  `documentation/experiment_reports/task6_retention_insight_validation.md` §3.2), 96–128 states
  total. Successful trajectories are used because they are the states where the offline prior is
  supposed to be right.
- **Probe set (secondary)**: states from the online policy's own rollouts, to check the conclusion
  is not confined to the offline state distribution.
- **Per state**: 4 branch cells × `R` replicates (`R = 8`). Replicates are made independent by
  making the continuation ε-greedy (`ε = 0.1`) with **common random numbers**: the noise for
  `(state_id, replicate, step, agent)` is hashed, so cell 1 and cell 3 see the same noise
  schedule. Primary analysis uses the deterministic (`ε = 0`) continuation; the `ε = 0.1` CRN
  version is the replicate-based one. Report both.
- **Branch protocol per cell**: `reset_env` → replay the recorded prefix actions bit-for-bit →
  verify probe-step state equality (else discard and log) → force the focal agent's action (and
  the teammates' joint action, see below) → continue greedily → discounted return from the
  probe step (`γ = 0.99`).
  - Note the focal action and the teammate action are forced *jointly*: cell 1/2 force
    `(a_f^{off}, a_{-f}^{off})`, cell 3/4 force `(a_f^{off}, a_{-f}^{on})` or
    `(a_f^{alt}, a_{-f}^{on})`. The teammate joint action at the probe step is the greedy action of
    that teammate policy, so the forced joint action is well-defined per condition.

### 2.4 Statistics and decision rule

- Estimand aggregation: per-state `Δ_off`, `Δ_on`, `I`, `M`; report the **mean of `I`** and
  `M` with a cluster-robust (cluster = state) 95% CI via paired bootstrap over states.
- Secondary: per-state **sign-flip rate** — in how many states does `a_off` remain the better
  action under the online teammates? (This is the operational statement a retention rule needs:
  "in X% of these states the old action is still better".)
- Secondary: same quantities per focal agent, and split by `|I|` buckets.

**Pre-registered decision rule** (state it before running):

- *Supports H-swap* if the 95% CI of `mean(I)` excludes 0 **and** `|mean(I)| ≥ 0.8` (the
  planning-level minimum detectable effect, see §2.5) **and** the sign-flip rate under online
  teammates is materially below 50% (CI upper bound < 0.55).
- *Supports H-weak only* if the CI of `mean(M)` excludes 0 with `mean(M) < 0` **and** the CI of
  `mean(I)` contains 0.
- *Inconclusive* otherwise. Report `mean(I)`, `mean(M)`, CIs, and the minimum detectable effect
  regardless of which branch fires.

### 2.5 Planning estimate for detectable effect

The E1/E7 supplement reports a per-record branch-return SD of ≈ 2.9 points and a mean reuse effect
of +0.43. With 96–128 states and 8 CRN replicates per cell, the cluster-robust SE of a paired
difference is roughly `2.9 / sqrt(96) ≈ 0.30`, so `|mean(I)| ≳ 0.8` is detectable at 95%. This is a
planning estimate, not a guarantee: the pre-registered rule reports the achieved minimum
detectable effect alongside the estimate.

### 2.6 Deliverables

1. 4-cell table: mean branch return per cell with cluster CIs.
2. `I` and `M` with CIs; per-agent breakdown; sign-flip rates.
3. Scatter `Δ_off` vs `Δ_on` across states with the `y = x` line — points below the line are
   states where the teammate change moved the old action's advantage.

---

## 3. Experiment 2 — Can the critic's judgment guide retention?

### 3.1 Question and estimand

The offline critic's preference is what a retention rule reads. This experiment asks whether that
preference, expressed as a value difference, predicts the actual value difference of the two
joint actions **under the current team**, when the two actions are executed and then both
branches continue with the same current team policy.

Estimand, per probe state `s`:

```
predicted :  ΔQ_critic(s) = Q_critic(s, a_off) − Q_critic(s, a_cur)
measured  :  ΔG(s)        = G(a_off ; continue with current team) − G(a_cur ; continue with current team)
```

Two predictors are computed and reported separately, because they answer different questions:

- **ΔQ_off** — the *frozen offline teacher critic* on both joint actions. This is the critic whose
  judgment actually drives retention in this codebase: the offline-value channel in
  `ovmse/ovm.py` compares the frozen teacher's `Q_tot`, and the transfer losses read the teacher's
  per-agent margins. **Primary.**
- **ΔQ_on** — the *current online critic* on both joint actions. This is the critic the student
  will be trained by, and it is the natural trigger for "release the offline preference".
  **Secondary**, and it is what defines the release subset below.

### 3.2 Design

- **Probe states**: the same probe set as Experiment 1 (offline-teacher successful trajectories,
  `frac ∈ {0.3, 0.7}`), so the two experiments can be cross-read. Report the overlap and the
  per-state agreement.
- **Actions at the probe step**:
  - `a_off` = all-team greedy joint action of the frozen offline teacher at `s`;
  - `a_cur` = all-team greedy joint action of the current team at `s`.
  If `a_off == a_cur` the state is not a conflict and is excluded (logged).
- **Branches**: branch A forces `a_off` at the probe step and continues with the **current team
  policy**; branch B forces `a_cur` and continues with the **same current team policy**. Both
  branches are independent games (separate rollouts), sharing prefix replay and the state
  bit-exactness check. Discounted return from the probe step, `γ = 0.99`, `R = 8` CRN replicates.
- **Release subset (pre-registered)**: states where the *current* critic prefers the current
  action (`Q_on(s, a_cur) > Q_on(s, a_off)`) while the teacher still prefers its own
  (`Q_off(s, a_off) > Q_off(s, a_cur)`). These are exactly the states where a release rule would
  fire, and they are the primary analysis set.
- **Secondary subsets**: (i) "teacher undecided" states (`|Q_off margin|` in the bottom decile);
  (ii) "conflict with large teacher margin".

### 3.3 Statistics

- Concordance `sign(ΔQ) == sign(ΔG)` with ties reported separately, per subset, with cluster-robust
  CIs (cluster = state).
- Calibration: OLS/robust regression of `ΔG` on `ΔQ` (slope, intercept, R²), per subset, plus
  Spearman ρ and Kendall τ of the two orderings.
- **Equivalence framing (important).** The prior from this repo is *weak*: global offline pair
  concordance 0.614 [0.582, 0.646], top-1-vs-top-2 0.576 (indistinguishable from chance), and a
  failed attempt to predict per-decision *increments* from pre-decision features
  (`documentation/experiment_reports/e1_e7_gap_supplement.md` §3). A "no significant difference"
  test would therefore be uninformative. Pre-register an **equivalence band**: if the 95% CI of
  the calibration slope lies inside `[−0.25, +0.25]`, or the release-subset concordance CI lies
  inside `[0.45, 0.55]`, conclude *"the critic's judgment is not informative for release at this
  scale"* — a positive conclusion, not a failure to reject.
- **Decision rule**:
  - *Supports "the critic can guide release"* if, on the release subset, the concordance CI lower
    bound > 0.60 **and** the slope CI excludes `[−0.25, 0.25]` with slope > 0.
  - *Supports "the critic cannot guide release"* if the equivalence conditions above hold.
  - *Inconclusive* otherwise (wide CIs).
- **Cross-check with Experiment 1**: if Experiment 1 finds a non-zero teammate interaction `I`,
  then `ΔG` itself depends on the teammate condition; in that case repeat the Exp-2 measurement
  under both teammate conditions and test whether the critic's residual error is explained by
  teammate mismatch (add teammate condition as a covariate in the calibration regression).

### 3.4 Deliverable

**A predicted-vs-measured scatter**: x-axis `ΔQ_critic(s)` (the critic's value difference),
y-axis `ΔG(s)` (the measured branch difference), one point per probe state, with the release
subset highlighted, the fitted calibration line, the identity line, and the equivalence band
drawn. Plus a companion table (concordance, slope, ρ, τ, n) per subset. This is the required
"prediction vs measurement" figure.

---

## 4. Experiment 3 — Coordination patterns vs equal-length history for replay selection

### 4.1 Question and estimand

**This is the only experiment that can support a claim about skills.** The question: under an
identical offline checkpoint, identical online interaction budget, identical total replay volume
and identical number of updates, does selecting replayed old fragments by a *learned coordination
pattern* produce a better student within the budget than selecting them by a per-action score or
by an equal-length history window?

Estimand: **normalised area under the online learning curve** (AUC divided by the budget),
paired across training seeds, with the uniform-replay arm as the reference.

This is a learning-curve measurement, by construction. No branch game appears anywhere in this
experiment.

### 4.2 The three arms

All three arms consume the **same** offline fragments and produce a **weight** per fragment; the
weights are used only to decide *which* offline episodes enter each training batch.

- **Arm A — per-action scoring.** Score each action in the fragment with a per-action criterion
  that uses only the action at that step (no temporal context): e.g. the frozen teacher's
  preference margin for that action at that state, or the one-step TD/advantage residual. The
  fragment score is an aggregation over its actions (mean, and top-q mean as a robustness
  variant). Selection is by this score.
- **Arm B — equal-length history window scoring.** Score the fragment using a **window of length
  `L`** of its trajectory (e.g. the `L`-step return-to-go, or the `L`-step TD error) and nothing
  else. `L` is fixed in advance (default `L = 10` steps ≈ the shortest usable coordination
  horizon; sensitivity at `L ∈ {5, 20}`).
- **Arm C — learned coordination pattern scoring.** Score the fragment by a *learned* pattern
  representation: a coordination pattern (skill) is a compact representation of a joint behaviour
  mode — e.g. the mode/goal clusters already built by `scripts/analyze_mode_diversity.py` and
  `scripts/run_goal_modality.py`, or a pattern embedding fit on offline trajectories with a
  train/validation split. The fragment's score is its compatibility with the current policy
  (e.g. the current policy's probability of the pattern's joint action sequence, or a scoring head
  fit on held-out offline fragments).

**Information parity between B and C (the control that makes the comparison meaningful).**

B and C must receive *the same trajectory information*: same window length `L`, same time range
(the window of the same fragment), same source fragments, same aggregation rule applied to the
same scores. C's extra machinery must be a **function of that same window** — no longer context,
no future steps, no labels computed from later episodes, no per-arm data access asymmetry. The
parity check is procedural and must be logged:

1. both arms' scorers receive exactly the same `(fragment_id, step_start, step_end)` tuples;
2. the scorers are pure functions of that slice (no access to the full episode) — enforce by
   passing a sliced view into the scorer;
3. the arm-level logs record the multiset of windows consumed, and a test asserts the three arms
   consume identical window sets.

If parity is violated, the comparison is void, not "partially valid".

### 4.3 Budget matching (all of these are held identical across arms)

| Knob | Value | Where |
|---|---|---|
| Offline checkpoint | `checkpoints/dare_o2o_20261115/5m_vs_6m/offline/ovmse_paper_seed1_best.pt` | `checkpoint_path` |
| Online interaction budget | 3,000,000 env steps | `online.t_max` |
| Gradient updates | identical count (use `count_updates: true` so the budget is counted in updates) | framework overview §4 |
| Replay volume | identical offline episodes per update (`offline_bs = round(batch_size × mixing_ratio)`) and identical total number of offline episodes drawn | `training/online.py:730-750` |
| Batch size, LR, TD(λ), target interval, grad clip | unchanged from `configs/5m_vs_6m.yaml` | — |
| ε schedule (`1.0 → 0.05` over 100k), buffer size 5000, `batch_size_run` 8 | unchanged | — |
| Evaluation grid | every 10k steps, 32 greedy episodes, fixed eval seeds | — |
| Seeds | 3 paired training seeds (1, 2, 3) per arm; arm assignment order randomised within a seed | — |
| Reference arms | `uniform` (current code path, `offline_data.sample`) and `no_offline` (`mixing_ratio = 0`) | — |

**Only the replay selection changes.** The hook is exactly one line:
`offline_batch = offline_data.sample(offline_bs, rng, device=...)` in `training/online.py`
(≈ line 747). Implement a weighted sampler that takes precomputed per-fragment weights.

**Common random numbers across arms.** Because the sampler is without replacement over a fixed
fragment set, use the Efraimidis–Spirakis form: key_i = `−log U_i / w_i`, take the top-`k`. With
the *same* uniforms `U_i` across arms, arms differ only through the weights, and the sampling
noise is common.

### 4.4 Metrics and statistics

- **Primary metric**: normalised AUC of the learning curve, `AUC_t(w)/budget`, computed on the
  win-rate curve and on the mean-return curve, with the evaluation grid aligned by **evaluation
  index** (the arms' `t_env` values land on different episode boundaries; the support-gate report
  documents that exact-`t_env` intersection collapses to a single point — pair by index).
- **Secondary**: terminal return, terminal win rate, area under the first 1M steps (early
  forgetting), and the slope of the curve.
- **Statistics**: paired across seeds by (arm, seed). Cluster bootstrap over `(seed, eval index)`
  for curve-level quantities; a paired t / bootstrap over seeds for AUC differences. Report the
  paired difference, its 95% CI, and the per-seed sign count.
- **Pre-registered decision rule** for "skills add value over equal-length history":
  - `mean(AUC_C) − mean(AUC_B)` has a 95% CI lower bound > 0 **and** the paired sign count is
    ≥ 3/3 seeds positive;
  - and, to separate "the skill helps" from "any non-uniform selection helps", also require
    `mean(AUC_C) − mean(AUC_uniform) > 0` with CI excluding 0;
  - and report `AUC_C − AUC_A` separately: if C ≈ A, the pattern representation adds nothing over
    per-action scoring and the honest conclusion is "coordination *structure* is not needed, only
    per-action quality filtering".

### 4.5 Leverage check before the main run

At `mixing_ratio = 0.1` only ≈ 13 of 128 episodes per update come from the offline pool, so the
arms may be below the resolution of the protocol. Before committing the full grid, run a cheap
3-seed, 300k-step **leverage probe** with `uniform` vs `top-decile-only` vs `bottom-decile-only`
fragment selection (the two decile arms use the *same* per-action score, so they differ only in
direction). If the decile arms do not separate, either raise `mixing_ratio` (identically for all
arms, and report the new value) or lengthen the budget — before any arm-A/B/C comparison is run.

### 4.6 Preference protection as a separate increment

"Preference protection" (keeping the offline joint-action preference against the current policy)
is a *different* mechanism from replay selection. Test it as a second, separately pre-registered
2×2 on top of the best replay arm:

```
                 protection off        protection on
replay arm X           X                    X+P
```

with identical budgets and the same pairing. Report the **interaction term**
`(X+P − X) − (uniform+P − uniform)` as the increment of protection on top of replay selection,
plus the two main effects. Do not fold protection into the A/B/C comparison: the user-facing
question is "does the skill-based selection add value *beyond* an equal-length history", and
"does protection add value *beyond* selection" is a separate increment with a separate CI.

### 4.7 The `z`-label caveat, made operational

State the pattern representation explicitly in the report and classify it in one of three ways:

1. **Label only** — `z` is a cluster id with no learned scoring content attached. Then Arm C is
   "label-conditional replay" and *the only admissible claim is the learning-curve one*. Branch
   games on `z`-labelled fragments may be reported as motivation, clearly marked, and **must not**
   be used to argue the replay benefit.
2. **Label + learned scoring on the same window** — the pattern identity is a label, but the
   score attached to it is learned and consumes only the parity window. Then Arm C is a genuine
   "skills" arm and the Exp-3 comparison is admissible as such.
3. **Label + extra context** (longer window, later data, or a different fragment pool) — the
   information-parity control is violated, and the comparison must be reported as confounded
   (not as a skills result).

Pre-register which class Arm C belongs to before running the main grid, and report the class in
the results table.

### 4.8 Deliverables

- Learning curves (win rate and return) for `uniform`, `no_offline`, A, B, C, per seed.
- Normalised-AUC table with paired differences and CIs; the sign count per seed.
- The mechanism appendix: what each arm actually selects (weight distributions, overlap with the
  current policy's state distribution, how much old data each arm drops) — without this, a null
  result is uninterpretable (it could be "no leverage" rather than "no effect").
- The protection increment table (2×2 with the interaction term).

---

## 5. Cross-experiment consistency requirements

| Claim | Admissible evidence | Not admissible |
|---|---|---|
| "The offline joint action is (or is not) still good under the fine-tuned team" | Exp 1 branch games (`Δ_off`, `Δ_on`, `I`, `M`) | Exp 3 learning curves |
| "The critic can tell us when to release the offline preference" | Exp 2 (`ΔQ` vs `ΔG`, release subset) | Exp 1 team-strength numbers |
| "Replaying fragments labelled `z` helps learning" | Exp 3 learning curves only | Exp 1/Exp 2 branch returns; the label's historical return |
| "Skills add value over an equal-length history" | Exp 3 (`AUC_C − AUC_B`) | any branch-game measurement |
| "Protection adds value on top of selection" | Exp 3 §4.6 interaction term | a single-arm endpoint comparison |

If Exp 1 or Exp 2 is used to *motivate* a design choice in Exp 3 (e.g. choosing which fragments
`z` labels), the motivation must be labelled as such in the Exp 3 report, and the Exp 3 result
must be reported independently of it.

---

## 6. Execution plan, artefacts, and cost

### 6.1 Scripts to add (each writes raw JSONL per episode, plus a summary JSON)

| Script | Purpose | Reuses |
|---|---|---|
| `scripts/run_exp1_teammate_action_swap.py` | 4-cell branch matrix, `I`/`M` per state | `verify_rank_reliability.branch_return`, `pv.exp2_shift.Net` |
| `scripts/analyze_exp1_teammate_action_swap.py` | cluster bootstrap, sign-flip rates, scatter | `analyze_one_sided_shift.py` conventions |
| `scripts/run_exp2_critic_release.py` | forced first-action branches, `ΔQ`/`ΔG` records | `run_verified_prefs.py` probe layout, `retention_insight_core.teacher_rollout` |
| `scripts/analyze_exp2_critic_release.py` | concordance, calibration slope, equivalence test, scatter | — |
| `scripts/weighted_offline_sampler.py` | weighted without-replacement sampler + CRN keys | `data/vault_dataset.py` |
| `scripts/run_exp3_replay_arms.py` | A/B/C/uniform/no_offline training arms | `training/online.py` |
| `scripts/analyze_exp3_replay_arms.py` | normalised AUC, paired diffs, mechanism appendix | `analyze_joint_reuse_online.py` pairing conventions |

### 6.2 Output locations

```
logs/exp1_teammate_action_swap/{raw.jsonl,summary.json,figures/}
logs/exp2_critic_release/{raw.jsonl,summary.json,figures/pred_vs_measured.png}
checkpoints/exp3_replay_arms/<arm>/seed<N>/{online.jsonl,ckpt.pt}
logs/exp3_replay_arms/{summary.json,figures/}
```

### 6.3 Cost estimate (2× RTX 2080 Ti)

| Item | Estimate |
|---|---|
| **Teammate: canonical online fine-tuning from the same teacher (3M steps + periodic ckpts)** — required by Exp 1 and Exp 2 | ≈ 2.5–3 h, 1 GPU; launch first, in parallel with writing the measurement scripts |
| Exp 1 branch matrix (4 cells × 128 states × 8 reps ≈ 4k episodes) | ≈ 1–2 h (SC2-step bound), parallelisable |
| Exp 2 branch matrix (2 cells × 128 states × 8 reps ≈ 2k episodes) | ≈ 0.5–1 h |
| Exp 3 leverage probe (3 arms × 3 seeds × 300k steps) | ≈ 3 h, 2 GPUs |
| Exp 3 main grid (A, B, C, uniform × 3 seeds × 3M steps) | ≈ 12 arms × 2.7 h ≈ 32 GPU-h ⇒ ≈ 16 h on 2 GPUs |
| Exp 3 protection increment (3 arms × 3 seeds × 3M steps) | ≈ 24 GPU-h ⇒ ≈ 12 h on 2 GPUs |

Total ≈ 2 days of wall-clock on the two available GPUs. Exp 3's protection increment can be
deferred; Exp 1 and Exp 2 are the cheap, decisive ones and should run first.

### 6.4 Pre-registration checklist (before any run)

0. **Teammate provenance recorded**: the teammate checkpoint is produced by this experiment from
   the same offline teacher, with the exact command, config, commit and seed logged; no artefact
   from an unrelated algorithm comparison is used.
1. Probe-set construction rule and seed range written down.
2. `a_alt` definition (primary = data-supported runner-up) fixed.
3. Focal agent and its continuation policy fixed.
4. Discard rule for state mismatch + expected discard rate.
5. Decision rules and the equivalence band written down verbatim (§2.4, §3.3, §4.4).
6. Exp 3 arm definitions, the parity window `L`, and the Arm-C class (label / label+learned /
   confounded) fixed.
7. Seeds and arm order fixed; uniform and no-offline reference arms included.

---

## 7. Known limitations (stated up front, not in the discussion section)

- All three experiments are on `5m_vs_6m` / `cfcql Medium`; transfer to `3s5z`, `2s3z` or
  continuous-action tasks is not established.
- The sample size for Exp 1/Exp 2 is bounded by the number of *states* (not the number of
  branches); with ~100 states the CIs on `I` and on the concordance are wide, and the design
  reports minimum detectable effects rather than only point estimates.
- SMAC v1's non-bit-exact reset forces a discard rule; the surviving probe set may be biased
  toward states that are easy to re-enter. The discard rate and the discarded states' properties
  are reported.
- Exp 3's learning-curve metric is sensitive to the evaluation grid and to the ε schedule; the
  pairing is by evaluation index, and the comparison is only valid if all arms share the same
  grid and budget.
- The "natural fine-tuning" teammate is one training run. Training it here removes the
  *mechanism* confound (it is a plain fine-tune of the same teacher, not a checkpoint borrowed
  from an algorithm comparison), but not the fact that the teammate is a single sample of a
  training run. A second seed of the same protocol is recommended, and any conclusion is stated
  as conditional on the teammate used.
- The teammate's own competence must be reported next to the results: if the fine-tuned team is
  *not* at least as good as the offline team on the same evaluation protocol, then a negative
  `M` is uninterpretable as "the team got weaker" and the experiment must be re-run with a
  competent teammate rather than reported.
