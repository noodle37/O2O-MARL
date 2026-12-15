# OVMSE 在 5m_vs_6m 上的胜率下跌与 12-07 的 TD 改动（2026-12-11）

统计取自 2026-12-11 11:55 的日志。两条 5m 运行当时仍在跑：OVMSE 5m 的最后一个评测点是 `t_env = 2,612,963`，globalkl 5m 是 `t_env = 2,627,238`（其 `.out` 的最后一行是 `t_env = 2,629,623` / `updates = 12,100`）。3s 的两条臂与 1207、旧 OVMSE 5m 已跑满 3M 步。

## 1. 结论

12-07 的改动给"打满时间上限的对局"在末步补了一个 bootstrap，于是"活到上限"开始有价值。OVMSE 在线阶段唯一把在线价值拴在离线数据上的项是记忆下界 `max(off_tot, td_targets)`，它只能把值往上抬；5m 的离线数据里几乎没有超时局，冻结的离线网络在长局上给不出可靠的值。两者叠在一起，5m 的 OVMSE 胜率从 0.357（1.5–1.75M）跌到 0.107（2.5–2.61M）。同样的代码与起点在 globalkl 上胜率 0.267 → 0.668，在 3s_vs_5z 的 OVMSE 上 0.049 → 0.461。

## 2. 12-07 的 TD 改动改了什么

### 2.1 两个提交

`8925c49`（2026-12-07 09:36:30）"Fix label/episode misalignment and stale bootstrap successor"

- `training/rollout.py` `stack_episodes`：bootstrap slot 写入 collector 存下的 `next_obs` / `next_state` / `next_legals`；没有存时保持原来复制最后一步的行为。
- `scripts/check_partition_semantics.py`：`build_windows` 先按采样的 episode 索引取标签。

`f932efb`（2026-12-07 11:38:03）"Fix last-step TD target on timed-out episodes"

- `envs/smacv1.py`：`StarCraft2Env(map_name=map_name, seed=seed, continuing_episode=True)`，SMAC 在到达时间上限的那一步报告 `info["episode_limit"]`，`td_terminated_flag` 对超时返回 0.0。
- `training/rollout.py`：`collect_parallel` / `collect_episode` 总是存下末步的后继帧。旧代码里 `collect_parallel` 的 `store_next` 缺省为 `False`，`training/online.py` 从未传过。
- `ovmse/targets.py`：`build_td_lambda_targets` 重写，新增 `td_step_mask_from_batch`。
- `data/vault_dataset.py`、`data/local_dataset.py`：新增 `td_filled`。vault 里 `seg_len >= limit` 的 episode，其最后一步 `td_filled = 0`，只退出 TD 更新，`filled` 不变。
- `ovmse/learner.py`、`ovmse/diagnostics.py`、`qmix/dual_level.py`、`sage/learner.py`、`fsr/learner.py`、`muapr/meta.py`、`uot/learner.py`、`sage/variants.py`、`sage/replay.py`、`sage/runner.py`：传 `td_mask=td_step_mask`，并用 `td_step_mask` 做 TD 更新。

`td_terminated_flag` 里的 `episode_limit` 判断在 `1642ae1`（2026-10-02，"Align OVMSE 5m_vs_6m with PyMARL2 so timeout episodes still bootstrap"）就已存在，但当时的 `envs/smacv1.py` 没有传 `continuing_episode`，该键不出现，超时按 TD 终止处理。

### 2.2 λ-return 的改动前后

改动前（`f932efb^`）：

```python
ret[:, -1] = target_qs[:, -1] * (1.0 - terminated.sum(dim=1).clamp(max=1.0))
for t in range(ret.shape[1] - 2, -1, -1):
    ret[:, t] = td_lambda * gamma * ret[:, t + 1] + mask[:, t] * (
        rewards[:, t]
        + (1.0 - td_lambda) * gamma * target_qs[:, t + 1] * (1.0 - terminated[:, t])
    )
return ret[:, :-1]
```

改动后：

```python
valid = eff.reshape(eff.shape[0], -1) > 0.5
last = torch.where(valid, idx, torch.full_like(idx, -1)).max(dim=1)[0]
for t in range(n_cols - 1, -1, -1):
    is_last = (last == t).view(-1, 1)
    recurse = td_lambda * gamma * ret[:, t + 1] + eff[:, t] * (
        rewards[:, t]
        + (1.0 - td_lambda) * gamma * target_qs[:, t + 1] * (1.0 - terminated[:, t])
    )
    final = rewards[:, t] + gamma * target_qs[:, t + 1] * (1.0 - terminated[:, t])
    ret[:, t] = torch.where(is_last, final, recurse)
return ret[:, :-1]
```

对目标值的影响：

- 改动前：`stack_episodes` 在每行的 bootstrap slot 上写 `term = 1`，所以 `terminated.sum(dim=1) >= 1`，`ret[:, -1]`（padding 列）恒为 0；padding 列 `mask = 0`，整条链为 0。每行自己的最后一步目标因此是 `r + (1 - td_lambda) * gamma * Q[t+1] * (1 - term)`。在线数据里超时也被 `td_terminated_flag` 记为 1，所以任何结局的最后一步目标都只有 `r`。
- 改动后：每行按自己的最后有效列定位末步，末步目标是 `r + gamma * Q[t+1] * (1 - term)`。真终止时 `term = 1`，目标仍是 `r`；超时时 `term = 0`，目标变成 `r + gamma * Q(s')`，`s'` 是 collector 存下的真实后继状态。
- 离线 vault 的超时 episode 在末步之后没有帧，`td_filled` 把这一步从 TD 更新里去掉。

### 2.3 两条 TD 管线在同一批 episode 上的实测差异

`scripts/measure_timeout_footprint.py` 在同一批 episode 上算两套目标（`logs/timeout_footprint/`）：新管线用真实后继的 bootstrap slot、按每行自己的最后有效列定位末步、`td_filled` 掩码；旧管线用复制最后一步的 bootstrap slot、按 padding 批次的最后一列、`filled` 掩码。两条管线共用同一份 `terminated`，也就是采集时的语义（超时记为非终止），所以这组数字不含 12-07 之前的 `td_terminated_flag`（超时记为终止，末步目标为 `r`）。12-07 之前的超时末步目标是 `r`，脚本里的旧管线在同一位置给出 `r + (1 - td_lambda) * gamma * Q(最后一步的副本)`，新管线给出 `r + gamma * Q(s')`。

| 条件 | 平均局长 | 超时局 | 目标有变化的步占比 | 末步 \|Δ\| 均值 / 最大 | 新 / 旧管线目标均值 |
|---|---|---|---|---|---|
| 5m 起点，eps=1.0 | 21.8 | 0/32 | 0.0000 | 0.000 / 0.000 | 4.9790 / 4.9790 |
| 5m 起点，eps=0.05 | 26.3 | 0/32 | 0.0000 | 0.000 / 0.000 | 6.0019 / 6.0019 |
| 5m 1207 终点，eps=0.05 | 49.3 | 16/32 | 0.1787 | 0.500 / 2.186 | 7.9930 / 7.9736 |
| 3s 1207 终点，eps=0.05 | 227.3 | 22/32 | 0.0401 | 0.109 / 0.461 | 11.4959 / 11.4960 |

没有超时局时两条管线逐位相同。5m 1207 终点的超时局末步，两条管线平均相差 1.0007（`timeout_last_step_abs_diff_mean`）。

## 3. 探索规则不是原因

1207 与 1210 两条 OVMSE 5m 运行用同一个起点 checkpoint、同一份代码，只差 `system.sequential_explore`：

| | 1207（`true`，协调版） | 1210（`false`，论文 SE，ε/N） |
|---|---|---|
| win 0–0.5M / 1.5–2M / 末窗口 | 0.186 / 0.542 / 0.494 | 0.144 / 0.343 / 0.107 |
| 末窗口 `q_kendall_tau` | 0.679 | 0.254 |
| 末窗口 `live_minus_offline_q` | 7.620 | 16.447 |
| 末窗口 `offline_q_bias` | −5.474 | −7.509 |

两条都发散，论文 SE 那条发散更快。1210 的末窗口是 2.5–2.61M 的 12 次评测。

## 4. 5m 上的过程

### 4.1 训练局长

训练局长由每个评测区间内的更新次数反推：`L = 10000 / (8 * n_steps)`，与 `train_ovm/n_transitions_interval_mean / 128` 一致。globalkl 用 `.out` 里的 `t_env / (8 * updates)`。

| 运行 | 上限 | L̄ 0–0.5M | 0.5–1M | 1–1.5M | 1.5–2M | 2–2.5M | 2.5M 之后 |
|---|---|---|---|---|---|---|---|
| 旧 OVMSE 5m | 70 | 27.2 | 27.4 | 26.7 | 26.6 | 26.7 | 26.6 |
| globalkl 5m（1210） | 70 | 27.8 | 25.3 | 27.1 | 27.2 | 27.2 | 27.2 |
| OVMSE 5m（1210） | 70 | 27.3 | 32.3 | 40.8 | 45.5 | 52.6 | 58.4 |
| OVMSE 5m（1207） | 70 | 27.4 | 29.1 | 28.8 | 30.4 | 36.3 | 40.8 |
| globalkl 3s（1210） | 250 | 124.4 | 176.0 | 204.9 | 215.5 | 220.4 | 221.6 |
| OVMSE 3s（1210） | 250 | 189.4 | 208.3 | 208.3 | 208.3 | 208.3 | 208.3 |

5m 上 globalkl 与旧 OVMSE 的对局全程停在 27 步左右，几乎从不超时，改动对它们是空操作。1210 的 OVMSE 5m 走进超时区；若非超时局仍按 27 步计，58.4 对应约 73% 的训练局打满上限。

### 4.2 记忆项（训练侧 `train_ovm/*`，0.25M 窗口均值）

`off_q` 是冻结离线网络在执行动作上的 `Q_tot`，`off_q_std` 是它在批次上的离散度，`lift_active` 是生效步上的 `off_tot - td_targets`，`activation_rate` 是 `off_tot > td_targets` 的步占比。

| 窗口 | OVMSE 1210 5m `off_q` / `off_q_std` / `lift_active` / `activation_rate` | 旧 OVMSE 5m 同四项 |
|---|---|---|
| 0–0.25M | −0.573 / 12.127 / 4.175 / 0.277 | 1.109 / 9.653 / 3.831 / 0.297 |
| 0.25–0.5M | 4.075 / 9.610 / 4.067 / 0.381 | 5.829 / 7.322 / 2.976 / 0.474 |
| 0.5–0.75M | 3.653 / 9.681 / 3.885 / 0.348 | 6.794 / 7.527 / 3.602 / 0.436 |
| 0.75–1M | 3.160 / 10.296 / 4.071 / 0.318 | 7.291 / 7.255 / 3.644 / 0.395 |
| 1–1.25M | 1.223 / 11.885 / 4.229 / 0.296 | 7.473 / 7.185 / 3.697 / 0.385 |
| 1.25–1.5M | 0.734 / 12.438 / 4.498 / 0.294 | 7.647 / 7.228 / 3.796 / 0.375 |
| 1.5–1.75M | 0.377 / 12.701 / 4.389 / 0.271 | 7.683 / 7.329 / 3.863 / 0.357 |
| 1.75–2M | −0.624 / 13.919 / 4.676 / 0.272 | 7.637 / 7.411 / 3.913 / 0.344 |
| 2–2.25M | −1.064 / 14.555 / 5.089 / 0.275 | 7.585 / 7.424 / 3.924 / 0.340 |
| 2.25–2.5M | −2.724 / 17.123 / 5.549 / 0.268 | 7.551 / 7.527 / 3.964 / 0.343 |
| 2.5–2.75M | −5.208 / 20.640 / 6.812 / 0.258 | 7.634 / 7.568 / 3.980 / 0.335 |

同一运行里 `td_target` 从 5.944 升到 10.475，`online_q` 从 6.352 升到 10.650，`td_residual` 保持在 0.118–0.175，`online_minus_offline_q` 从 6.924 升到 15.859。旧运行的 `td_target` 同样从 5.752 升到 10.424，`online_minus_offline_q` 从 5.046 降到 2.870。

### 4.3 评测侧（0.5M 窗口均值）

| 窗口 | OVMSE 1210 5m win / `q_bias` / `q_kendall_tau` / `joint_action_match_rate` | globalkl 1210 5m 同四项 |
|---|---|---|
| 0–0.5M | 0.144 / 1.725 / 0.796 / 0.606 | 0.267 / 0.295 / 0.760 / 0.665 |
| 0.5–1M | 0.316 / 0.824 / 0.745 / 0.529 | 0.460 / −0.163 / 0.774 / 0.597 |
| 1–1.5M | 0.335 / 1.846 / 0.649 / 0.432 | 0.511 / 0.016 / 0.793 / 0.538 |
| 1.5–2M | 0.343 / 2.902 / 0.591 / 0.386 | 0.591 / 0.016 / 0.804 / 0.498 |
| 2–2.5M | 0.235 / 5.537 / 0.448 / 0.351 | 0.627 / −0.074 / 0.822 / 0.471 |
| 2.5M 之后 | 0.107 / 8.939 / 0.254 / 0.320 | 0.668 / 0.011 / 0.821 / 0.470 |

OVMSE 5m 的 `mean_q_tot` 7.094 → 11.453，`mean_return_to_go` 5.369 → 2.514；globalkl 5m 的 `mean_q_tot` 6.907 → 10.350，`mean_return_to_go` 6.611 → 10.339。两条臂的 `offline_q_bias` 都在下降：OVMSE −1.419 → −7.509，globalkl −0.638 → −4.822。

## 5. 为什么只有 5m

离线 vault 的超时局数量：3s_vs_5z 3672/5000，5m_vs_6m 24/5000，6h_vs_8z 8/5000，2s3z 16/5000。3s 的冻结记忆见过长局，OVMSE 3s 的训练侧量：

| 窗口 | `off_q` | `off_q_std` | `lift_active` | `activation_rate` | `online_minus_offline_q` | win |
|---|---|---|---|---|---|---|
| 0–0.25M | 6.132 | 5.210 | 1.406 | 0.315 | 2.178 | 0.026 |
| 1.0–1.25M | 8.610 | 4.377 | 1.818 | 0.376 | 1.037 | 0.210 |
| 2.5–2.75M | 10.640 | 4.279 | 2.252 | 0.490 | 0.167 | 0.451 |
| 2.75–3M | 10.773 | 4.278 | 2.275 | 0.494 | 0.140 | 0.470 |

3s 上 `off_q` 跟着在线 Q 一起涨，离散度不变，抬升量小，`activation_rate` 上升。评测侧 `q_kendall_tau` 0.469 → 0.644，win 0.049 → 0.461。3s 的两条臂都大量超时（globalkl L̄ 221.6，OVMSE 208.3，上限 250），改动对两者都生效。

## 6. 为什么 global KL 不受影响

结构上，globalkl 的损失是 `loss = td_loss + cql_w * cql_loss + eta * protection`，`protection` 是离线行上按 (row, time) 对 agent 求和后取 masked mean 的 reference KL，约束的是动作分布；`online_cql_weight: 0`。OVMSE 的额外项是 `max(off_tot, td_targets)` 的数值下界，方向单一，只能把目标往上抬。

数值上，1210 globalkl 的 `eta * protection_kl / td_loss`（更新日志六等分均值）：

| 运行 | η 起 → 末 | `protection_kl` 起 → 末 | `td_loss` 起 → 末 | 比值 起 → 末 | `offline_fraction` 起 → 末 |
|---|---|---|---|---|---|
| globalkl 5m | 0.936 → 0.276 | 0.01134 → 0.01759 | 0.4611 → 0.5023 | 2.30% → 0.97% | 0.358 → 0.102 |
| globalkl 3s | 0.944 → 0.189 | 0.01168 → 0.00677 | 0.2171 → 0.0172 | 5.08% → 7.44% | 0.375 → 0.102 |

OVMSE 5m 在生效步上的抬升量是 4.175 → 6.812，同期 `td_residual` 是 0.118–0.175。

结果上，globalkl 的在线 Q 始终校准：5m `q_bias` 0.295 → 0.011，3s `q_bias` 2.516 → 2.531；排序持续变好，5m `q_kendall_tau` 0.760 → 0.821，3s 0.350 → 0.824。它的离线 Q 在在线动作上同样在跌（5m `offline_q_bias` −0.638 → −4.822），差别在于 OVMSE 把这些值直接注进在线 Q，globalkl 没有。

在 5m 上 globalkl 还多一层：它的对局从不超时（L̄ 27.2），改动对它几乎是空操作。3s 上它确实大量超时，改动生效，它仍然不崩。

## 7. 这个改动在 OVMSE 上不成立的原因

改动的效果是把超时局末步的目标从 `r` 变成 `r + gamma * Q(s')`，也就是把"活到时间上限"写进价值目标。OVMSE 在线阶段的记忆项读的是冻结离线网络在执行动作上的值，它的前提是离线数据覆盖这些动作。

5m 的离线数据里超时局只有 24/5000。策略开始拖长对局之后，记忆项的输入落到离线支撑之外：`off_q` 4.075 → −5.208，`off_q_std` 9.610 → 20.640。记忆项仍然在 26% 的步上生效，抬升量 4.067 → 6.812，且彼此不一致，而 `max(off_tot, td_targets)` 只能把目标往上抬，没有相反方向的项。在线 Q 在动作之间的排序被打乱（`q_kendall_tau` 0.796 → 0.254），`q_bias` 1.725 → 8.939，win 0.357 → 0.107。策略变差后离离线支撑更远，记忆给出的值更散。

同样的改动在 3s 上不出现这个过程：离线数据里超时局 3672/5000，记忆在长局上有支撑，`off_q` 6.132 → 10.773，`off_q_std` 5.210 → 4.278。在 globalkl 上也不出现：保护项不注入数值。

## 8. 三条 5m OVMSE 运行的变量

| | 旧 OVMSE 5m | 1207 OVMSE 5m | 1210 OVMSE 5m |
|---|---|---|---|
| 配置 | `configs/5m_vs_6m.yaml`（phase=online） | `configs/online_20261207_ovmse_se_5m_vs_6m.yaml` | `configs/online_20261210_ovmse_epsn_5m_vs_6m.yaml` |
| 起点 | `checkpoints/ovmse_paper_5m_vs_6m/ovmse_paper_seed1_best.pt`（该目录现已不存在） | `checkpoints/cfcql_offline_rerun_20261207/5m_vs_6m/seed1/offline/ovmse_paper_seed1.pt` | 同 1207 |
| 代码 | `df601ff`（2026-11-13） | 12-07 之后 | 12-07 之后 |
| 超时局末步 | `r` | `r + gamma * Q(s')` | `r + gamma * Q(s')` |
| `sequential_explore` | 缺省（false） | true | false |
| 0–0.25M `off_q` / `off_q_std` | 1.109 / 9.653 | 0.542 / 10.771 | −0.573 / 12.127 |
| 末窗口 L̄ | 26.6 | 41.8 | 58.4 |
| 末窗口 win | 0.703 | 0.494 | 0.107 |

起点与代码在这三条运行里是同时切换的。0–0.25M 区间没有超时局，两条 TD 管线逐位相同（实测目标变化占比 0.0），这个区间的 `off_q` / `off_q_std` 差异来自起点；L̄ 从 40 升到 58 的区间正是超时 bootstrap 生效的区间。

vault 数据上两个起点的离线 Q 尺度（`logs/timeout_footprint/offline_q_scale_5m.json`）：rerun final 的 `chosen_q_tot_mean` 6.861、`activation_rate` 0.4780；`dare_o2o_20261115` best 为 7.229 / 0.4447。

## 9. 数据来源

- `logs/online_20261210/ovmse_epsn_5m_vs_6m/online.jsonl`、`logs/online_20261210/ovmse_epsn_5m_vs_6m.out`
- `logs/online_20261210/globalkl_epsn_5m_vs_6m/online.jsonl`、`logs/online_20261210/globalkl_epsn_5m_vs_6m.out`
- `logs/online_20261210/ovmse_epsn_3s_vs_5z/online.jsonl`、`logs/online_20261210/globalkl_epsn_3s_vs_5z/online.jsonl`、`logs/online_20261210/globalkl_epsn_3s_vs_5z.out`
- `logs/online_20261207/ovmse_se_5m_vs_6m/online.jsonl`
- `checkpoints/exp_teammate_5m_vs_6m/seed1/online.jsonl`
- `logs/timeout_footprint/*.json`
- `documentation/ovmse_se_exploration_variants_20261210.md`（离线 vault 的超时局计数）
- `documentation/experiment_reports/global_kl_runs_20261211.md`
- 代码：`ovmse/targets.py`、`ovmse/ovm.py`、`ovmse/learner.py`、`sage/learner.py`、`training/rollout.py`、`envs/smacv1.py`、`data/vault_dataset.py`；提交 `8925c49`、`f932efb`、`1642ae1`、`df601ff`
