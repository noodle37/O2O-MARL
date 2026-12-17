# 0 号卡实验结果：3s_vs_5z 上 Global KL 与 Joint Boltzmann 的 2×2 实验（2026-12-17）

整理日期：2026-12-17

## 1. 实验配置与运行情况

本实验在 smac_v1 的 `3s_vs_5z` 地图上进行，使用 CFCQL Medium 数据集，seed 为 1，目标训练步数 `t_max=1,000,000`，每 20,000 步评测一次，每次评测 32 局贪心对局，`eval_env_seed=424242`。配置文件为 `configs/sage_val_global_joint_3s_vs_5z.yaml`，离线起始 checkpoint 为 `checkpoints/cfcql_offline_rerun_20261207/3s_vs_5z/seed1/offline/ovmse_paper_seed1_best.pt`，`behaviour_cache_dir` 为 `checkpoints/cfcql_offline_rerun_20261207/3s_vs_5z/seed1/offline/behaviour`。四个条件由 `scripts/launch_kl_joint_factorial_3s_vs_5z.sh` 在 GPU 0 上分两波启动：第一波同时运行基础在线微调与仅 Global KL 两个条件，第二波同时运行仅 Joint Boltzmann 与 Global KL + Joint Boltzmann 两个条件。

### 1.1 四个实验条件

| 实验条件 | Global KL | Joint Boltzmann | 探索方式 | 启动时的参数覆盖 |
|---|---|---|---|---|
| 基础在线微调 | 关闭 | 关闭 | 独立随机探索 | `sage.kl_mode=none sage.protection_weight_start=0.0 sage.protection_weight_end=0.0 sage.explore_mode=uniform` |
| 仅 Global KL | 开启 | 关闭 | 独立随机探索 | `sage.kl_mode=global sage.explore_mode=uniform` |
| 仅 Joint Boltzmann | 关闭 | 开启 | Joint Boltzmann | `sage.kl_mode=none sage.protection_weight_start=0.0 sage.protection_weight_end=0.0 sage.explore_mode=joint`，并叠加下方 Joint Boltzmann 参数 |
| Global KL + Joint Boltzmann | 开启 | 开启 | Joint Boltzmann | `sage.kl_mode=global sage.explore_mode=joint`，并叠加下方 Joint Boltzmann 参数 |

两个开启 Joint Boltzmann 的条件共用以下参数：`sage.joint_top_k=2`、`sage.joint_max_candidates=512`、`sage.joint_candidate_mode=topk_product`、`sage.joint_temperature=1.0`、`sage.joint_score_norm=zscore`、`sage.joint_unc_mode=disagree`、`sage.joint_unc_beta=0.5`、`sage.joint_ref_temperature=1.0`、`sage.joint_exclude_greedy=true`、`sage.joint_q_weight=1.0`。在这两个条件中，候选集合由每名队员合法动作中 Q 值最高的 2 个动作进行笛卡尔积构造，候选数上限 512；候选得分由标准化后的 `Q_tot` 与在线 Q 值相对冻结离线参考 Q 值的绝对差（`disagree`）按 0.5 的权重相加，再做温度为 1.0 的 Boltzmann 抽样，并在探索步中排除贪心联合动作。配置文件中 Global KL 的 `protection_weight_start=1.0`、`protection_weight_end=0.1`、`offline_fraction_start=0.5`、`offline_fraction_end=0.1`、`early_fraction=0.2`、`late_fraction=0.5`、`alpha=1.0`；关闭 Global KL 的两个条件由启动参数将起始和结束保护权重都设为 0。各组 `online.jsonl` 的配置行记录了 `sage/kl_mode` 与 `sage/explore_mode`，与上表的条件设置一致。

### 1.2 运行状态

| 实验条件 | 启动时间（2026-12-17） | 结束时间（2026-12-17） | 退出码 | 评测点数 | 最后 `t_env` | 最后一条评测的 `phase` |
|---|---|---:|---:|---:|---:|---|
| 基础在线微调 | 00:06:21 | 03:49:12 | 0 | 50 | 1,000,915 | `sage_globalkl_online_final` |
| 仅 Global KL | 00:06:21 | 03:50:37 | 0 | 50 | 1,000,862 | `sage_globalkl_online_final` |
| 仅 Joint Boltzmann | 03:50:37 | 07:57:29 | 139 | 49 | 1,001,442 | `sage_globalkl_online_final` |
| Global KL + Joint Boltzmann | 03:50:37 | 07:57:51 | 0 | 50 | 1,000,097 | `sage_globalkl_online_final` |

四个条件的 checkpoint 目录均写出 `sage_globalkl_online_seed1.pt` 与 `sage_globalkl_online_seed1_best.pt`。数据文件位于 `checkpoints/factorial_kl_joint_3s_vs_5z/*/seed1/online.jsonl`，运行日志位于 `logs/factorial_kl_joint_3s_vs_5z/`。本报告的数值由 `scripts/analyze_kl_joint_factorial_3s_vs_5z.py` 从这些日志汇总，输出文件为 `logs/factorial_kl_joint_3s_vs_5z/analysis/summary.txt` 与 `summary.json`。

## 2. 胜率随训练步数的变化

胜率使用 `evaluation/win_rate`。每个条件的起始胜率均出现在 `t_env=0` 的第一次评测；末次胜率为各条件最后一条评测记录的胜率；全程胜率面积按评测点 \((\text{t\_env}, \text{win\_rate})\) 在首末评测点之间做梯形积分，再除以首末评测点的 `t_env` 跨度；0–250k、250k–500k、500k–750k、750k–1M 四个区间分别为该 `t_env` 范围内评测点的胜率均值。由于部分末次评测的 `t_env` 略高于 1,000,000，750k–1M 区间不包含这些末次评测，末次评测数值单独列出。

| 指标 | 基础在线微调 | 仅 Global KL | 仅 Joint Boltzmann | Global KL + Joint Boltzmann |
|---|---:|---:|---:|---:|
| 评测点数 | 50 | 50 | 49 | 50 |
| 最后 `t_env` | 1,000,915 | 1,000,862 | 1,001,442 | 1,000,097 |
| 起始胜率 | 0.2500 | 0.2500 | 0.2500 | 0.2500 |
| 最高胜率 | 0.2500 | 0.2500 | 0.4688 | 0.4688 |
| 最高胜率对应 `t_env` | 0 | 0 | 903,536 | 975,508 |
| 末次胜率 | 0.0625 | 0.1250 | 0.2812 | 0.3750 |
| 全程胜率面积 | 0.0231 | 0.0334 | 0.1281 | 0.1752 |
| 0–250k 胜率面积 | 0.0141 | 0.0153 | 0.0658 | 0.0623 |
| 0–250k 平均胜率 | 0.0240 | 0.0240 | 0.0729 | 0.0697 |
| 250k–500k 平均胜率 | 0.0182 | 0.0000 | 0.0573 | 0.0911 |
| 500k–750k 平均胜率 | 0.0339 | 0.0208 | 0.1458 | 0.2188 |
| 750k–1M 平均胜率 | 0.0260 | 0.0990 | 0.2396 | 0.3359 |
| 全部评测平均胜率 | 0.0262 | 0.0375 | 0.1320 | 0.1806 |
| 0–250k 最低胜率 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 早期性能下降（起始胜率 − 0–250k 最低胜率） | 0.2500 | 0.2500 | 0.2500 | 0.2500 |
| 0–250k 最大回撤 | 0.2500 | 0.2500 | 0.3125 | 0.2500 |

四个条件的胜率随训练步数的变化呈现不同轨迹。基础在线微调的胜率在 0.2500 起始后降至 0–250k 的 0.0000，随后全程在 0.0000–0.0625 之间波动，末次为 0.0625。仅 Global KL 的 0–250k 平均胜率为 0.0240，250k–500k 为 0.0000，500k–750k 为 0.0208，750k–1M 升至 0.0990，末次为 0.1250。仅 Joint Boltzmann 的 0–250k 平均胜率为 0.0729，250k–500k 为 0.0573，500k–750k 为 0.1458，750k–1M 为 0.2396，最高胜率 0.4688 出现在 903,536，末次为 0.2812。Global KL + Joint Boltzmann 的 0–250k 平均胜率为 0.0697，250k–500k 为 0.0911，500k–750k 为 0.2188，750k–1M 为 0.3359，最高胜率 0.4688 出现在 975,508，末次为 0.3750。

四个条件的 `evaluation/mean_episode_return` 窗口均值如下：

| 区间 | 基础在线微调 | 仅 Global KL | 仅 Joint Boltzmann | Global KL + Joint Boltzmann |
|---|---:|---:|---:|---:|
| 0–250k | 11.294 | 14.072 | 18.732 | 17.762 |
| 250k–500k | 15.495 | 18.491 | 17.717 | 18.798 |
| 500k–750k | 15.706 | 18.257 | 20.142 | 20.393 |
| 750k–1M | 17.369 | 19.077 | 20.789 | 21.626 |
| 末次评测 | 18.993 | 20.093 | 21.181 | 21.995 |

## 3. 离线动作一致率、联合探索与 Q 偏差

### 3.1 离线动作一致率

离线联合动作一致率使用评测指标 `evaluation/joint_action_match_rate`，评测中贪心动作与离线动作不一致的比例使用 `evaluation/greedy_action_disagree_rate`。下表中的“全程”为该条件全部评测点的均值，“0–250k”和“750k–1M”为对应 `t_env` 范围内评测点的均值，“末次”为最后一条评测记录。

| 指标 | 基础在线微调 | 仅 Global KL | 仅 Joint Boltzmann | Global KL + Joint Boltzmann |
|---|---:|---:|---:|---:|
| `evaluation/joint_action_match_rate`（全程） | 0.5917 | 0.6302 | 0.5269 | 0.5502 |
| `evaluation/joint_action_match_rate`（0–250k） | 0.5218 | 0.5906 | 0.6843 | 0.6709 |
| `evaluation/joint_action_match_rate`（750k–1M） | 0.6298 | 0.6457 | 0.3815 | 0.4110 |
| `evaluation/joint_action_match_rate`（末次） | 0.6257 | 0.6503 | 0.3745 | 0.3819 |
| `evaluation/greedy_action_disagree_rate`（全程） | 0.1777 | 0.1608 | 0.2111 | 0.1971 |
| `1 − evaluation/greedy_action_disagree_rate`（全程） | 0.8223 | 0.8392 | 0.7889 | 0.8029 |

仅 Global KL 的全程 `evaluation/joint_action_match_rate` 在四个条件中最高，为 0.6302；仅 Joint Boltzmann 最低，为 0.5269；基础在线微调为 0.5917，Global KL + Joint Boltzmann 为 0.5502。0–250k 区间内，两个使用 Joint Boltzmann 的条件分别为 0.6843 和 0.6709，高于基础在线微调的 0.5218 和仅 Global KL 的 0.5906；而在 750k–1M 区间和末次评测中，两个使用 Joint Boltzmann 的条件分别为 0.3815、0.4110（750k–1M）和 0.3745、0.3819（末次），低于基础在线微调的 0.6298、0.6257 和仅 Global KL 的 0.6457、0.6503。

### 3.2 联合探索计数

独立随机探索的两个条件（基础在线微调、仅 Global KL）使用 `explore/agent_*` 计数，Joint Boltzmann 的两个条件使用 `explore/joint_*` 计数；表中数值为评测行按对应 `explore/<前缀>_steps` 加权后的全程均值。触发率为探索触发步数占比，实际联合偏离比例为触发且改变动作的步数占比，每步改变动作的队员数为 `explore/*_n_changed` 的加权均值，每次触发改变动作的队员数为改变动作的队员数均值除以触发率。

| 指标 | 基础在线微调 | 仅 Global KL | 仅 Joint Boltzmann | Global KL + Joint Boltzmann |
|---|---:|---:|---:|---:|
| 触发率 | 0.0867 | 0.0866 | 0.0977 | 0.0982 |
| 实际联合偏离比例 | 0.0480 | 0.0490 | 0.0977 | 0.0982 |
| 每步改变动作的队员数 | 0.0515 | 0.0527 | 0.1195 | 0.1203 |
| 每次触发改变动作的队员数 | 0.5941 | 0.6077 | 1.2235 | 1.2252 |

两个独立随机探索条件的触发率分别为 0.0867 和 0.0866，实际联合偏离比例分别为 0.0480 和 0.0490，每次触发改变动作的队员数分别为 0.5941 和 0.6077。两个 Joint Boltzmann 条件的触发率分别为 0.0977 和 0.0982，实际联合偏离比例与触发率相同，分别为 0.0977 和 0.0982，每步改变动作的队员数分别为 0.1195 和 0.1203，每次触发改变动作的队员数分别为 1.2235 和 1.2252。

### 3.3 Q 偏差

| 指标 | 基础在线微调 | 仅 Global KL | 仅 Joint Boltzmann | Global KL + Joint Boltzmann |
|---|---:|---:|---:|---:|
| `evaluation/q_bias`（全程） | −0.1445 | −0.3741 | 4.6791 | 4.4815 |
| `evaluation/q_bias`（0–250k） | −0.0130 | −0.1057 | 4.0792 | 4.4080 |
| `evaluation/q_bias`（750k–1M） | 0.2081 | −0.0240 | 5.2621 | 4.9170 |
| `evaluation/q_bias`（末次） | 0.5649 | 0.1095 | 4.8225 | 4.6090 |
| `evaluation/q_overestimate_rate`（全程） | 0.4532 | 0.3990 | 0.9612 | 0.9588 |
| `evaluation/q_kendall_tau`（全程） | 0.5603 | 0.5163 | 0.5953 | 0.6030 |

两个开启 Joint Boltzmann 的条件全程 `evaluation/q_bias` 分别为 4.6791（关闭 Global KL）和 4.4815（开启 Global KL）；两个关闭 Joint Boltzmann 的条件全程 `evaluation/q_bias` 分别为 −0.1445（基础在线微调）和 −0.3741（仅 Global KL）。对应地，两个 Joint Boltzmann 条件的全程 `evaluation/q_overestimate_rate` 为 0.9612 和 0.9588，基础在线微调和仅 Global KL 为 0.4532 和 0.3990。

### 3.4 训练日志中的数值

训练日志行记录了损失、保护权重与离线批次比例等数值。下表为各条件全部训练日志行的平均值：

| 条件 | 训练日志行数 | `t_env` 范围 | `sage/td_loss` | `sage/protection_kl` | `sage/protection_weight` | `sage/offline_fraction` | `grad_norm` | `mean_chosen_q_values` | `online_updates` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 基础在线微调 | 14 | 51,132–939,152 | 0.1069 | 0.0000 | 0.0000 | 0.1484 | 0.4355 | 1.7646 | 375 |
| 仅 Global KL | 12 | 49,149–916,109 | 0.1678 | 0.0080 | 0.5888 | 0.1530 | 0.8353 | 2.1895 | 325 |
| 仅 Joint Boltzmann | 11 | 70,548–980,336 | 0.1912 | 0.0000 | 0.0000 | 0.1328 | 1.1747 | 6.5482 | 300 |
| Global KL + Joint Boltzmann | 11 | 71,624–984,965 | 0.1765 | 0.0074 | 0.5317 | 0.1328 | 1.0431 | 6.4615 | 300 |

按训练步数区间统计 `sage/td_loss` 与两个开启 Global KL 条件的保护项均值：

| 指标与条件 | 0–250k | 250k–500k | 500k–750k | 750k–1M |
|---|---:|---:|---:|---:|
| `sage/td_loss`，基础在线微调 | 0.2691 | 0.0396 | 0.0420 | 0.0451 |
| `sage/td_loss`，仅 Global KL | 0.4118 | 0.0433 | 0.0474 | 0.0474 |
| `sage/td_loss`，仅 Joint Boltzmann | 0.3357 | 0.1654 | 0.1297 | 0.1252 |
| `sage/td_loss`，Global KL + Joint Boltzmann | 0.3225 | 0.1511 | 0.1227 | 0.1015 |
| `sage/protection_weight`，仅 Global KL | 0.8819 | 0.6327 | 0.4038 | 0.2144 |
| `sage/protection_weight`，Global KL + Joint Boltzmann | 0.8576 | 0.6607 | 0.4529 | 0.1987 |
| `sage/protection_kl`，仅 Global KL | 0.0120 | 0.0066 | 0.0058 | 0.0051 |
| `sage/protection_kl`，Global KL + Joint Boltzmann | 0.0074 | 0.0071 | 0.0073 | 0.0076 |

关闭 Global KL 的两个条件在全部训练日志行中 `sage/protection_weight` 与 `sage/protection_kl` 均为 0.0000。四个条件在 250k 之后记录到的 `sage/offline_fraction` 平均值为 0.1016，`sage/replay_offline_fraction` 平均值为 0.1000。

## 4. 交互效应

对任意评测指标 \(J\)，交互效应定义为：

\[
I=(J_{\text{Global KL 开、Joint 开}}-J_{\text{Global KL 开、Joint 关}})-(J_{\text{Global KL 关、Joint 开}}-J_{\text{Global KL 关、Joint 关}})
\]

也就是在开启 Global KL 时 Joint Boltzmann 带来的指标变化，减去关闭 Global KL 时 Joint Boltzmann 带来的指标变化。下表列出各指标的四个条件数值与 \(I\)：

| 指标 | 基础在线微调（Global KL 关、Joint 关） | 仅 Global KL（Global KL 开、Joint 关） | 仅 Joint Boltzmann（Global KL 关、Joint 开） | Global KL + Joint Boltzmann（Global KL 开、Joint 开） | \(I\) |
|---|---:|---:|---:|---:|---:|
| 全程胜率面积 | 0.0231 | 0.0334 | 0.1281 | 0.1752 | +0.0369 |
| 全部评测平均胜率 | 0.0262 | 0.0375 | 0.1320 | 0.1806 | +0.0374 |
| 末次评测胜率 | 0.0625 | 0.1250 | 0.2812 | 0.3750 | +0.0312 |
| 0–250k 最低胜率 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.0000 |
| 早期性能下降 | 0.2500 | 0.2500 | 0.2500 | 0.2500 | +0.0000 |
| 0–250k 最大回撤 | 0.2500 | 0.2500 | 0.3125 | 0.2500 | −0.0625 |
| 离线联合动作一致率（全程） | 0.5917 | 0.6302 | 0.5269 | 0.5502 | −0.0152 |
| 离线联合动作一致率（0–250k） | 0.5218 | 0.5906 | 0.6843 | 0.6709 | −0.0821 |
| 离线联合动作一致率（750k–1M） | 0.6298 | 0.6457 | 0.3815 | 0.4110 | +0.0136 |
| `1 − evaluation/greedy_action_disagree_rate`（全程） | 0.8223 | 0.8392 | 0.7889 | 0.8029 | −0.0030 |
| 每步改变动作的队员数 | 0.0515 | 0.0527 | 0.1195 | 0.1203 | −0.0004 |
| 每次触发改变动作的队员数 | 0.5941 | 0.6077 | 1.2235 | 1.2252 | −0.0120 |
| 触发率 | 0.0867 | 0.0866 | 0.0977 | 0.0982 | +0.0005 |
| 实际联合偏离比例 | 0.0480 | 0.0490 | 0.0977 | 0.0982 | −0.0005 |
| `evaluation/q_bias`（全程） | −0.1445 | −0.3741 | 4.6791 | 4.4815 | +0.0320 |
| `evaluation/q_bias`（0–250k） | −0.0130 | −0.1057 | 4.0792 | 4.4080 | +0.4215 |
| `evaluation/q_bias`（750k–1M） | 0.2081 | −0.0240 | 5.2621 | 4.9170 | −0.1131 |
| `evaluation/q_bias`（末次） | 0.5649 | 0.1095 | 4.8225 | 4.6090 | +0.2419 |
| `evaluation/q_overestimate_rate`（全程） | 0.4532 | 0.3990 | 0.9612 | 0.9588 | +0.0518 |

同一评测序号上的胜率差值如下。四个条件中，关闭 Global KL、开启 Joint Boltzmann 的条件共有 49 个评测点，其余三个条件各有 50 个评测点；按评测序号一一对应后取共同的前 49 个评测点，对胜率逐点求差，再对差值求平均值、标准误（SE）、t 统计量，以及差值为正、为负和为 0 的评测点个数。0–250k 与 750k–1M 列为对应时间内差值的平均值。

| 差值 | 平均值 | SE | t | 正/负/零个数 | 0–250k 平均 | 750k–1M 平均 |
|---|---:|---:|---:|---:|---:|---:|
| 交互项 \(I\) | +0.0344 | 0.0122 | 2.8228 | 24 / 14 / 11 | 0.0000 | +0.0156 |
| 开启 Global KL 的差值（Joint Boltzmann 关闭） | +0.0102 | 0.0068 | 1.4912 | 15 / 12 / 22 | 0.0000 | +0.0729 |
| 开启 Global KL 的差值（Joint Boltzmann 开启） | +0.0446 | 0.0119 | 3.7573 | 32 / 12 / 5 | 0.0000 | +0.0885 |
| 开启 Joint Boltzmann 的差值（Global KL 关闭） | +0.1065 | 0.0149 | 7.1538 | 37 / 0 / 12 | +0.0457 | +0.2214 |
| 开启 Joint Boltzmann 的差值（Global KL 开启） | +0.1409 | 0.0149 | 9.4811 | 44 / 0 / 5 | +0.0457 | +0.2370 |

## 5. 主要数值汇总

- 四个条件的起始胜率均为 0.2500，0–250k 最低胜率均为 0.0000，早期性能下降均为 0.2500。0–250k 最大回撤在基础在线微调、仅 Global KL、Global KL + Joint Boltzmann 三个条件均为 0.2500，在仅 Joint Boltzmann 条件为 0.3125。
- 全程胜率面积分别为 0.0231（基础在线微调）、0.0334（仅 Global KL）、0.1281（仅 Joint Boltzmann）、0.1752（Global KL + Joint Boltzmann），交互效应 \(I=+0.0369\)。全部评测平均胜率的 \(I=+0.0374\)，末次评测胜率的 \(I=+0.0312\)。同一评测序号上交互项的平均值为 +0.0344，SE 0.0122，t=2.8228，正/负/零点为 24 / 14 / 11（n=49）。
- 离线联合动作一致率全程分别为 0.5917、0.6302、0.5269、0.5502，\(I=-0.0152\)；0–250k 分别为 0.5218、0.5906、0.6843、0.6709，\(I=-0.0821\)；750k–1M 分别为 0.6298、0.6457、0.3815、0.4110，\(I=+0.0136\)。
- 每步改变动作的队员数分别为 0.0515、0.0527、0.1195、0.1203，\(I=-0.0004\)；每次触发改变动作的队员数分别为 0.5941、0.6077、1.2235、1.2252，\(I=-0.0120\)；实际联合偏离比例分别为 0.0480、0.0490、0.0977、0.0982。
- `evaluation/q_bias` 全程分别为 −0.1445、−0.3741、4.6791、4.4815，\(I=+0.0320\)；`evaluation/q_overestimate_rate` 全程分别为 0.4532、0.3990、0.9612、0.9588，\(I=+0.0518\)。
