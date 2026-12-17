# 1 号卡实验结果：Posterior 在线微调在 3s_vs_5z 与 5m_vs_6m 上的运行记录（2026-12-17）

整理日期：2026-12-17

## 1. 实验配置与运行状态

两个地图的运行均由 `scripts/launch_posterior_gpu1.sh` 在 GPU 1 上于 2026-12-17 00:16:30 并行启动，环境为 smac_v1 的 `3s_vs_5z` 与 `5m_vs_6m`，使用 CFCQL Medium 数据集，seed 为 1，目标训练步数 `t_max=3,000,000`，每 20,000 步评测一次，每次评测 32 局贪心对局，`eval_env_seed=424242`。配置文件分别为 `configs/posterior_joint_3s_vs_5z.yaml` 与 `configs/posterior_joint_5m_vs_6m.yaml`；离线起始 checkpoint 分别为 `checkpoints/cfcql_offline_rerun_20261207/3s_vs_5z/seed1/offline/ovmse_paper_seed1_best.pt` 与 `checkpoints/cfcql_offline_rerun_20261207/5m_vs_6m/seed1/offline/ovmse_paper_seed1_best.pt`，`behaviour_cache_dir` 为各图同目录下的 `behaviour`。

运行配置为 `variant: posterior`，`alpha=1.0`，`num_heads=5`，`proposal_gamma=0.1`，`candidate_count=32`，`head_prior_scale=0.05`，`head_init_noise=0.01`，`eval_feedback=false`，`offline_fraction_start=0.5`，`offline_fraction_end=0.1`，`early_fraction=0.2`，`protection_weight_start=1.0`，`protection_weight_end=0.1`，`late_fraction=0.5`，`degrading_delta=-0.02`，`plateau_delta=0.005`；系统参数为 `learning_rate=0.001`、`discount=0.99`、`td_lambda=0.6`、`target_update_interval=200`、`batch_size=128`、`batch_size_run=8`、`buffer_size=5000`、`eps_start=1.0`、`eps_min=0.05`、`eps_decay_steps=100000`。在线网络使用共享循环编码器连接 5 个独立参数化的 Q 头（`num_heads=5`）及对应的 5 个 QMIX mixing 头；训练目标由各头 TD 损失均值与随训练步数变化的权重乘以离线样本上的 forward KL 蒸馏项（`posterior/distill_kl`）组成，蒸馏参考为冻结的离线策略（`alpha=1.0`）。探索以概率 `eps` 触发：按 `proposal_gamma=0.1` 将每名队员的当前策略与均匀分布混合成提议分布，从提议分布中抽取 32 个联合动作候选，再从 5 个 Q 头中均匀抽取一个头，并以该头的 `Q_tot` 选出得分最高的候选；评测时 `eps=0`，按 5 个 Q 头均值 Q 值的逐队员贪心动作执行。

### 1.1 运行状态

| 地图 | 配置文件 | 目标 `t_max` | 最后 `t_env` | 评测点数 | 退出码 | 最后一条评测的 `phase` | checkpoint 目录中的文件 |
|---|---|---:|---:|---:|---:|---|---|
| 3s_vs_5z | `configs/posterior_joint_3s_vs_5z.yaml` | 3,000,000 | 798,160 | 39 | 139 | `sage_posterior_online` | `sage_posterior_online_seed1_best.pt` |
| 5m_vs_6m | `configs/posterior_joint_5m_vs_6m.yaml` | 3,000,000 | 3,000,197 | 151 | 0 | `sage_posterior_online_final` | `sage_posterior_online_seed1_best.pt`、`sage_posterior_online_seed1.pt` |

运行时间线来自 `logs/posterior_gpu1/master.log`：2026-12-17 00:16:30 两个地图并行启动；`posterior_3s_vs_5z` 于 03:56:52 退出，退出码为 139；`posterior_5m_vs_6m` 于 05:48:41 退出，退出码为 0。数据文件为 `checkpoints/posterior_joint_3s_vs_5z/seed1/online.jsonl` 与 `checkpoints/posterior_joint_5m_vs_6m/seed1/online.jsonl`，运行输出为 `logs/posterior_gpu1/posterior_3s_vs_5z_seed1.out` 与 `logs/posterior_gpu1/posterior_5m_vs_6m_seed1.out`。本报告的数值由 `scripts/analyze_posterior_gpu1.py` 从这些日志汇总，输出文件为 `logs/posterior_gpu1/analysis/summary.txt` 与 `summary.json`。

## 2. 3s_vs_5z 运行结果

该运行共有 39 个评测点，覆盖 `t_env=0` 至 798,160。起始胜率为 0.34375（出现在 `t_env=0`），最高胜率同为 0.34375（分别出现在 `t_env=0`、442,647 和 567,317），末次胜率为 0.15625。全程胜率面积为 0.19065，全部评测的平均胜率为 0.19231。0–250k 最低胜率为 0.00000，早期性能下降为 0.34375，0–250k 最大回撤为 0.34375。表中“最后 25% 区间”指 `t_env>=598,620` 的评测点，末次为最后一条评测记录。

| 指标 | 0–250k | 最后 25% 区间 | 全程 | 末次 |
|---|---:|---:|---:|---:|
| `evaluation/win_rate` | 0.1354 | 0.2031 | 0.1923 | 0.1562 |
| `evaluation/mean_episode_return` | 20.2583 | 21.0689 | 20.8602 | 20.2906 |
| `evaluation/joint_action_match_rate` | 0.6654 | 0.6139 | 0.6367 | 0.6148 |
| `evaluation/greedy_action_disagree_rate` | 0.1358 | 0.1575 | 0.1469 | 0.1606 |
| `1 − evaluation/greedy_action_disagree_rate` | 0.8642 | 0.8425 | 0.8531 | 0.8394 |
| `evaluation/q_bias` | 4.1740 | 2.8677 | 3.4827 | 3.1080 |
| `evaluation/q_bias_median` | 4.1164 | 2.9798 | 3.5176 | 3.2345 |
| `evaluation/q_overestimate_rate` | 0.9192 | 0.9139 | 0.9216 | 0.9312 |
| `evaluation/q_kendall_tau` | 0.3348 | 0.7051 | 0.5300 | 0.7035 |
| `sage/lambda_total` | 0.9656 | 0.7889 | 0.8803 | 0.7606 |
| `sage/replay_offline_fraction` | 0.4235 | 0.1000 | 0.2516 | 0.1000 |

按 `t_env` 窗口汇总的胜率、回报与训练相关指标如下：

| 窗口 | 评测点数 | `t_env` 范围 | win_rate | mean_episode_return | joint_action_match_rate | greedy_action_disagree_rate | q_bias | q_overestimate_rate | q_kendall_tau | lambda_total | replay_offline_fraction |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–250k | 12 | 0–231,019 | 0.1354 | 20.2583 | 0.6654 | 0.1358 | 4.1740 | 0.9192 | 0.3348 | 0.9656 | 0.4235 |
| 250k–500k | 12 | 252,135–484,346 | 0.2109 | 20.9988 | 0.6376 | 0.1443 | 3.3988 | 0.9260 | 0.5357 | 0.8895 | 0.2545 |
| 500k–750k | 12 | 505,557–735,253 | 0.2292 | 21.3053 | 0.6125 | 0.1578 | 3.0617 | 0.9208 | 0.6705 | 0.8141 | 0.1148 |
| 750k–末次 | 3 | 756,142–798,160 | 0.1979 | 20.9336 | 0.6151 | 0.1578 | 2.7363 | 0.9168 | 0.7254 | 0.7668 | 0.1000 |

探索相关计数按评测行中的 `explore/posterior_steps` 加权计算；`explore/posterior_triggered` 为触发概率，`explore/posterior_deviated` 为触发且改变动作的概率，`explore/posterior_n_changed` 为每步改变动作的队员数，`explore/posterior_candidates` 为触发步中的候选数。下表给出各窗口与全程的平均值：

| 窗口 | 触发率 | 实际偏离率 | 每步改变动作的队员数 | 每次触发改变动作的队员数 | 每步候选数 | fallback |
|---|---:|---:|---:|---:|---:|---:|
| 0–250k | 0.2588 | 0.1136 | 0.1429 | 0.5524 | 8.2803 | 0.0000 |
| 250k–500k | 0.0501 | 0.0275 | 0.0366 | 0.7310 | 1.6029 | 0.0000 |
| 500k–750k | 0.0498 | 0.0278 | 0.0372 | 0.7474 | 1.5932 | 0.0000 |
| 750k–末次 | 0.0493 | 0.0282 | 0.0371 | 0.7512 | 1.5785 | 0.0000 |
| 全程 | 0.1103 | 0.0526 | 0.0676 | 0.6128 | 3.5306 | 0.0000 |

## 3. 5m_vs_6m 运行结果

该运行共有 151 个评测点，覆盖 `t_env=0` 至 3,000,197，最后一条评测的 `phase` 为 `sage_posterior_online_final`。起始胜率为 0.15625，最高胜率为 0.84375（出现在 `t_env=2,491,931`），末次胜率为 0.68750。全程胜率面积为 0.49307，全部评测的平均胜率为 0.49338。0–250k 最低胜率为 0.00000，早期性能下降为 0.15625，0–250k 最大回撤为 0.15625。表中“最后 25% 区间”指 `t_env>=2,250,148` 的评测点。

| 指标 | 0–250k | 最后 25% 区间 | 全程 | 末次 |
|---|---:|---:|---:|---:|
| `evaluation/win_rate` | 0.1346 | 0.6386 | 0.4934 | 0.6875 |
| `evaluation/mean_episode_return` | 10.5370 | 16.4451 | 14.8825 | 16.8491 |
| `evaluation/joint_action_match_rate` | 0.6675 | 0.4673 | 0.5473 | 0.4620 |
| `evaluation/greedy_action_disagree_rate` | 0.0935 | 0.1964 | 0.1527 | 0.2033 |
| `1 − evaluation/greedy_action_disagree_rate` | 0.9065 | 0.8036 | 0.8473 | 0.7967 |
| `evaluation/q_bias` | 1.0048 | −0.0841 | 0.0138 | −0.4784 |
| `evaluation/q_bias_median` | 1.0823 | −0.1380 | 0.0906 | −0.2690 |
| `evaluation/q_overestimate_rate` | 0.7105 | 0.4491 | 0.5211 | 0.3941 |
| `evaluation/q_kendall_tau` | 0.7765 | 0.8357 | 0.8009 | 0.8195 |
| `sage/lambda_total` | 0.9639 | 0.2103 | 0.5478 | 0.1000 |
| `sage/replay_offline_fraction` | 0.4197 | 0.1000 | 0.1409 | 0.1000 |

按 `t_env` 窗口汇总的胜率、回报与训练相关指标如下：

| 窗口 | 评测点数 | `t_env` 范围 | win_rate | mean_episode_return | joint_action_match_rate | greedy_action_disagree_rate | q_bias | q_overestimate_rate | q_kendall_tau | lambda_total | replay_offline_fraction |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–0.5M | 25 | 0–482,415 | 0.2050 | 11.5453 | 0.6655 | 0.0933 | 0.6137 | 0.6765 | 0.7731 | 0.9277 | 0.3393 |
| 0.5M–1.0M | 25 | 502,416–984,675 | 0.4238 | 14.2197 | 0.6073 | 0.1201 | −0.0295 | 0.5561 | 0.7695 | 0.7769 | 0.1076 |
| 1.0M–1.5M | 25 | 1,004,722–1,487,756 | 0.5062 | 15.1009 | 0.5497 | 0.1482 | −0.1259 | 0.5172 | 0.7756 | 0.6261 | 0.1000 |
| 1.5M–2.0M | 25 | 1,507,910–1,989,746 | 0.5763 | 15.8221 | 0.5160 | 0.1682 | −0.2083 | 0.4693 | 0.8197 | 0.4754 | 0.1000 |
| 2.0M–2.5M | 25 | 2,009,845–2,491,931 | 0.5962 | 16.0235 | 0.4854 | 0.1859 | −0.1158 | 0.4589 | 0.8268 | 0.3248 | 0.1000 |
| 2.5M–3.0M | 26 | 2,512,023–3,000,197 | 0.6466 | 16.5178 | 0.4634 | 0.1990 | −0.0490 | 0.4516 | 0.8391 | 0.1712 | 0.1000 |

探索相关计数的窗口平均值如下：

| 窗口 | 触发率 | 实际偏离率 | 每步改变动作的队员数 | 每次触发改变动作的队员数 | 每步候选数 | fallback |
|---|---:|---:|---:|---:|---:|---:|
| 0–0.5M | 0.1483 | 0.1206 | 0.2562 | 1.7274 | 4.7467 | 0.0000 |
| 0.5M–1.0M | 0.0498 | 0.0416 | 0.0920 | 1.8487 | 1.5927 | 0.0000 |
| 1.0M–1.5M | 0.0500 | 0.0431 | 0.0956 | 1.9112 | 1.6004 | 0.0000 |
| 1.5M–2.0M | 0.0500 | 0.0434 | 0.0967 | 1.9325 | 1.6012 | 0.0000 |
| 2.0M–2.5M | 0.0499 | 0.0436 | 0.0963 | 1.9277 | 1.5981 | 0.0000 |
| 2.5M–3.0M | 0.0498 | 0.0437 | 0.0960 | 1.9277 | 1.5933 | 0.0000 |
| 全程 | 0.0657 | 0.0555 | 0.1212 | 1.8435 | 2.1036 | 0.0000 |

## 4. 训练日志中的数值

训练日志行按 `t_env` 所在区间取算术平均。3s_vs_5z 日志中共有 8 条训练日志行，5m_vs_6m 日志中共有 284 条训练日志行。

**3s_vs_5z**

| 区间 | 训练日志行数 | `sage/td_loss` | `posterior/distill_kl` | `posterior/eta` | `posterior/chosen_q_head_std` | `sage/offline_fraction` | `grad_norm` | `mean_chosen_q_values` | `online_updates` 均值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–250k | 2 | 0.3482 | 0.0050 | 0.9492 | 1.5707 | 0.3867 | 1.8660 | 6.6587 | 75 |
| 250k–500k | 2 | 0.1991 | 0.0066 | 0.8921 | 1.3505 | 0.2578 | 0.4619 | 7.0865 | 175 |
| 500k–750k | 3 | 0.1375 | 0.0069 | 0.8206 | 1.1556 | 0.1224 | 0.4160 | 7.2019 | 300 |
| 750k–末次 | 1 | 0.1090 | 0.0070 | 0.7634 | 0.9790 | 0.1016 | 0.6372 | 7.0715 | 400 |

**5m_vs_6m**

| 区间 | 训练日志行数 | `sage/td_loss` | `posterior/distill_kl` | `posterior/eta` | `posterior/chosen_q_head_std` | `sage/offline_fraction` | `grad_norm` | `mean_chosen_q_values` | `online_updates` 均值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–0.5M | 48 | 0.4829 | 0.0095 | 0.9266 | 0.1241 | 0.3366 | 4.7626 | 2.4642 | 1,225 |
| 0.5M–1.0M | 47 | 0.5207 | 0.0093 | 0.7738 | 0.0964 | 0.1075 | 7.0751 | 3.2140 | 3,600 |
| 1.0M–1.5M | 47 | 0.5275 | 0.0113 | 0.6254 | 0.0905 | 0.1016 | 6.2591 | 3.4593 | 5,950 |
| 1.5M–2.0M | 48 | 0.5088 | 0.0123 | 0.4756 | 0.0863 | 0.1016 | 5.5555 | 3.6363 | 8,325 |
| 2.0M–2.5M | 47 | 0.5128 | 0.0148 | 0.3250 | 0.0786 | 0.1016 | 6.1291 | 3.7565 | 10,700 |
| 2.5M–3.0M | 47 | 0.5119 | 0.0185 | 0.1755 | 0.0731 | 0.1016 | 5.7173 | 3.8369 | 13,050 |

## 5. 两个地图的数值并列

| 指标 | 3s_vs_5z | 5m_vs_6m |
|---|---:|---:|
| 最后 `t_env` | 798,160 | 3,000,197 |
| 评测点数 | 39 | 151 |
| 起始胜率 | 0.34375 | 0.15625 |
| 最高胜率（`t_env`） | 0.34375（0、442,647、567,317） | 0.84375（2,491,931） |
| 末次胜率 | 0.15625 | 0.68750 |
| 全程胜率面积 | 0.1907 | 0.4931 |
| 全部评测平均胜率 | 0.1923 | 0.4934 |
| 0–250k 最低胜率 | 0.0000 | 0.0000 |
| 早期性能下降 | 0.34375 | 0.15625 |
| 0–250k 最大回撤 | 0.34375 | 0.15625 |
| `evaluation/joint_action_match_rate`（全程） | 0.6367 | 0.5473 |
| `evaluation/greedy_action_disagree_rate`（全程） | 0.1469 | 0.1527 |
| `1 − evaluation/greedy_action_disagree_rate`（全程） | 0.8531 | 0.8473 |
| `evaluation/q_bias`（全程） | 3.4827 | 0.0138 |
| `evaluation/q_bias`（末次） | 3.1080 | −0.4784 |
| `evaluation/q_overestimate_rate`（全程） | 0.9216 | 0.5211 |
| `evaluation/q_kendall_tau`（末次） | 0.7035 | 0.8195 |
| 触发率（全程） | 0.1103 | 0.0657 |
| 实际偏离率（全程） | 0.0526 | 0.0555 |
| 每步改变动作的队员数（全程） | 0.0676 | 0.1212 |
| 每次触发改变动作的队员数（全程） | 0.6128 | 1.8435 |
| 每步候选数（全程） | 3.5306 | 2.1036 |
| `sage/lambda_total`（末次） | 0.7606 | 0.1000 |
| `sage/replay_offline_fraction`（末次） | 0.1000 | 0.1000 |

## 6. 主要数值汇总

- 3s_vs_5z 共记录 39 个评测点，最后 `t_env=798,160`，退出码 139；起始胜率 0.34375，最高胜率 0.34375，末次胜率 0.15625，全程胜率面积 0.19065，全部评测平均胜率 0.19231。`evaluation/q_bias` 全程均值 3.4827，末次 3.1080；`evaluation/joint_action_match_rate` 全程均值 0.6367；每次触发改变动作的队员数全程均值 0.6128。
- 5m_vs_6m 共记录 151 个评测点，最后 `t_env=3,000,197`，退出码 0，最后一条评测 `phase` 为 `sage_posterior_online_final`；起始胜率 0.15625，最高胜率 0.84375（2,491,931），末次胜率 0.68750，全程胜率面积 0.49307，全部评测平均胜率 0.49338。`evaluation/q_bias` 全程均值 0.0138，末次 −0.4784；`evaluation/joint_action_match_rate` 全程均值 0.5473；每次触发改变动作的队员数全程均值 1.8435。
- 两个地图的 0–250k 最低胜率均为 0.0000；早期性能下降与 0–250k 最大回撤在 3s_vs_5z 均为 0.34375，在 5m_vs_6m 均为 0.15625。
