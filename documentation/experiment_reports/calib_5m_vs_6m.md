# Calibrated Team Reuse (CTR) — 5m_vs_6m

Module 1 calibrates the frozen offline preference under teammate conditions with single-step random interventions; Module 2 picks one shared reuse weight from the joint return of the same data.

- seed: `1`
- online policy (mu, kappa): `/home/jxy/multiAgentRL/checkpoints/pexm_5m_vs_6m/pexm_online_seed1.pt`
- frozen offline policy (p): `/home/jxy/multiAgentRL/checkpoints/ovmse_batch_20261014/5m_vs_6m_offline/ovmse_paper_seed1_best.pt`
- team: 5 agents, 12 actions, state dim 98, context dim 320
- interventions: 3004 records from 8256 episodes (219175 env steps, 0 aborted)

## Module 1 — old preference under teammate conditions

`d_critic` is the advantage the critic claims for the old action, `d_corrected` is the advantage the online team return supports after the control-variate correction, and `bias` is their difference: how much the critic misvalues the old preference under that condition.

| teammate condition | n | d_critic | d_corrected | bias | mean residual |
|---|---:|---:|---:|---:|---:|
| mixed@0.25 | 614 | 0.007 | -0.446 | -0.453 | 0.770 |
| mixed@0.5 | 597 | 0.007 | -0.646 | -0.653 | 1.207 |
| mixed@0.75 | 580 | 0.014 | 0.271 | 0.256 | 1.003 |
| offline | 575 | 0.012 | 0.292 | 0.280 | 1.052 |
| online | 638 | 0.016 | -0.046 | -0.062 | 0.925 |

### Teammate effect on the old preference (paired, same history)

The critic is evaluated at the same history under the current team and under the offline team, so the difference isolates the teammates.

| quantity | value |
|---|---:|
| advantage of the old action, current team | 0.011 (+-0.002) |
| advantage of the old action, offline team | 0.012 (+-0.002) |
| teammate shift (offline team - current team) | 0.001 (+-0.000) |
| ranking flip rate | 0.004 |

## Module 2 — shared reuse weight

`F(lambda)` is the team score of the whole team under `m_i^lambda = (1 - lambda) mu_i + lambda p_i`. `d_score/dlambda` is its empirical derivative and `single_agent_slope` the marginal gain of one agent; the difference between the two is the non-additive part of the joint action.

| lambda | condition | n | F(lambda) | 95% CI | dF/dlambda | single-agent slope |
|---:|---|---:|---:|---|---:|---:|
| 0.00 | online | 638 | 10.358 | [9.825, 10.879] | n/a | -0.046 |
| 0.25 | mixed@0.25 | 614 | 10.556 | [10.093, 10.981] | 0.794 | -0.446 |
| 0.50 | mixed@0.5 | 597 | 10.739 | [10.340, 11.140] | 0.728 | -0.646 |
| 0.75 | mixed@0.75 | 580 | 10.555 | [10.103, 11.016] | -0.733 | 0.271 |
| 1.00 | offline | 575 | 10.497 | [9.948, 11.062] | -0.235 | 0.292 |

**Selected reuse weight: `lambda* = 0.500`** (argmax of the team score F(lambda)).

### The one-step score and the whole-episode policy disagree

`F(lambda)` is a **one-step** team score: the team mixes at one decision point and then returns to kappa.  The direct comparison below plays the **whole episode** with every agent mixing at every step.  The two are not the same object, and on this run they do not agree.

- the one-step team score picks `lambda* = 0.50`; the whole-episode comparison picks `lambda = 0.00`
- the bootstrap intervals of the team score overlap (the best two are not separable), so `lambda*` is **not identifiable** from the one-step readings
- the whole-episode curve is monotone decreasing in the reuse weight, so the old preference costs team performance rather than adding to it
- per-step reuse also injects action noise: at `lambda > 0` every agent re-randomises between the two policies at every step, which a one-step score cannot see because it only looks at one decision point

## Policies under the same scenarios

| lambda | mean return | win rate | mean steps | episodes |
|---:|---:|---:|---:|---:|
| 0.000 | 16.377 | 0.641 | 26.2 | 64 |
| 0.250 | 15.560 | 0.531 | 27.0 | 64 |
| 0.500 | 14.142 | 0.406 | 27.3 | 64 |
| 0.750 | 13.097 | 0.312 | 27.3 | 64 |
| 1.000 | 12.699 | 0.266 | 28.5 | 64 |

### Continuation training with the selected weight

The continuation arm trains the online network for 300195 environment steps while the team plays the mixture at `lambda = 0.50`.  It is compared with the policy it started from, on the same scenarios.

| policy | lambda | mean return | win rate |
|---|---:|---:|---:|
| continuation ckpt (trained at lambda=0.5) | 0.500 | 14.688 | 0.484 |
| continuation ckpt (greedy) | 0.000 | 15.876 | 0.578 |
| pre-continuation (lambda=0) | 0.000 | 16.377 | 0.641 |
| pre-continuation (lambda=0.5) | 0.500 | 14.142 | 0.406 |

## Power of the module 1 readings

The frozen offline policy and the online policy pick the same action in **82.1%** of the (agent, step) pairs.  An intervention on an agent whose two policies agree changes nothing, so only about 18% of the records can carry any advantage signal and the effective sample size of each condition is well below its nominal n.  The confidence intervals of the module 1 table have to be read with that in mind.

## Continuation checkpoint

- steps: 300195
- checkpoint: `/home/jxy/multiAgentRL/checkpoints/calib_5m_vs_6m/seed1/calib_continuation_lambda0.5_seed1.pt`

## Caveats

- The corrected advantage is unbiased for the *branch* values whatever the critic does; the critic only reduces the variance.  The corrected estimate is still noisy, and the confidence intervals above are the bootstrap intervals of that noise.
- Each intervention episode yields at most one record, so the comparison across conditions is made on *different* histories.  The paired same-history table is the cleaner view of the teammate effect; the corrected table is the one that carries the real returns.
- Rare cooperation patterns are still sampled sparsely: the mixture condition only produces them at the rate the mixture produces them, and no importance ratio is used to correct for that.
- The module 2 reading is a one-step score and the direct comparison is a whole-episode score; they measure different objects.  Only the direct comparison decides which weight to execute.

