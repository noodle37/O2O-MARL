# 1 号卡实验结果：3s_vs_5z 上 Joint 探索消融的两个条件（2026-12-17）

整理日期：2026-12-17

## 1. 实验配置与运行状态

两个运行由 `scripts/launch_joint_ablation_20261217.sh` 在 GPU 1 上于 2026-12-17 14:22:48 启动，环境为 smac_v1 的 `3s_vs_5z`，使用 CFCQL Medium 数据集，seed 为 1，目标训练步数 `t_max=1,000,000`，每 20,000 步评测一次，每次评测 32 局贪心对局，`eval_env_seed=424242`。配置文件为 `configs/sage_val_global_joint_3s_vs_5z.yaml`，离线起始 checkpoint 为 `checkpoints/cfcql_offline_rerun_20261207/3s_vs_5z/seed1/offline/ovmse_paper_seed1_best.pt`，`behaviour_cache_dir` 为 `checkpoints/cfcql_offline_rerun_20261207/3s_vs_5z/seed1/offline/behaviour`。

两个条件均使用 `sage.kl_mode=global` 与 `sage.explore_mode=joint`。共享的探索参数为 `sage.joint_top_k=2`、`sage.joint_max_candidates=512`、`sage.joint_candidate_mode=topk_product`、`sage.joint_temperature=1.0`、`sage.joint_score_norm=zscore`、`sage.joint_unc_mode=disagree`、`sage.joint_unc_beta=0.5`、`sage.joint_ref_temperature=1.0`、`sage.joint_exclude_greedy=true`；Global KL 参数为 `protection_weight_start=1.0`、`protection_weight_end=0.1`、`offline_fraction_start=0.5`、`offline_fraction_end=0.1`、`early_fraction=0.2`、`late_fraction=0.5`、`alpha=1.0`。各组的 `online.jsonl` 配置行中 `sage_param/*` 与 `sage_joint_explore` 记录值与启动参数一致。

### 1.1 两个实验条件

| 实验条件 | `sage.explore_mode` | `sage.joint_q_weight` | `sage.joint_random_within_count` | 其他参数覆盖 |
|---|---|---:|---:|---|
| `joint_u_3s_vs_5z`（简称 `joint_u`） | `joint` | 0.0 | 0.0 | `sage.kl_mode=global sage.joint_q_weight=0 sage.joint_unc_beta=0.5 sage.joint_unc_mode=disagree` |
| `matched_random_count_3s_vs_5z`（简称 `matched_random_count`） | `joint` | 1.0 | 1.0 | `sage.kl_mode=global sage.joint_random_within_count=true sage.joint_q_weight=1.0 sage.joint_unc_mode=disagree sage.joint_unc_beta=0.5` |

`qmix/joint_explore.py` 中各参数的说明为：`q_weight` 是联合价值项权重，`q_weight=1` 时得分为 `zscore(Q_tot) + unc_beta * zscore(U)`，`q_weight=0` 时得分仅由不确定性项给出；`random_within_count` 为 true 时，候选按改变队员数分组的概率由同一组 Boltzmann 得分计算，从分组概率中抽取一个改变队员数 `k`，再从改变恰好 `k` 名队员的候选中均匀抽取执行的联合动作。

### 1.2 运行状态

| 实验条件 | 启动时间（2026-12-17） | 结束时间（2026-12-17） | 退出码 | 评测点数 | 最后 `t_env` | 最后一条评测的 `phase` |
|---|---:|---:|---:|---:|---:|---|
| `joint_u` | 14:22:48 | 18:33:25 | 0 | 50 | 1,000,039 | `sage_globalkl_online_final` |
| `matched_random_count` | 14:22:48 | 18:34:09 | 0 | 50 | 1,000,578 | `sage_globalkl_online_final` |

两个条件的 checkpoint 目录均写出 `sage_globalkl_online_seed1.pt` 与 `sage_globalkl_online_seed1_best.pt`。数据文件位于 `checkpoints/joint_ablation_20261217/joint_u_3s_vs_5z/seed1/online.jsonl` 与 `checkpoints/joint_ablation_20261217/matched_random_count_3s_vs_5z/seed1/online.jsonl`，运行日志位于 `logs/joint_ablation_20261217/`。本报告的数值由 `scripts/analyze_joint_ablation_gpu1.py` 从这些日志汇总，输出文件为 `logs/joint_ablation_20261217/analysis/summary.txt` 与 `summary.json`。

## 2. 胜率随训练步数的变化

胜率使用 `evaluation/win_rate`。起始胜率为 `t_env=0` 的第一次评测；末次胜率为各条件最后一条评测记录；全程胜率面积按评测点 \((\text{t\_env}, \text{win\_rate})\) 在首末评测点之间做梯形积分，再除以首末评测点的 `t_env` 跨度；0–250k、250k–500k、500k–750k、750k–1M 四个区间分别为该 `t_env` 范围内评测点的胜率均值，750k–1M 区间不包含 `t_env` 略高于 1,000,000 的末次评测，末次评测数值单独列出。0–250k 胜率面积使用该区间内的评测点按同一梯形积分方式计算。

| 指标 | `joint_u` | `matched_random_count` |
|---|---:|---:|
| 评测点数 | 50 | 50 |
| 最后 `t_env` | 1,000,039 | 1,000,578 |
| 起始胜率 | 0.2500 | 0.2500 |
| 最高胜率 | 0.5312 | 0.6250 |
| 最高胜率对应 `t_env` | 952,073 | 949,166 |
| 末次胜率 | 0.4062 | 0.5312 |
| 全程胜率面积 | 0.1765 | 0.1988 |
| 0–250k 胜率面积 | 0.0725 | 0.0831 |
| 0–250k 平均胜率 | 0.0817 | 0.0885 |
| 250k–500k 平均胜率 | 0.0625 | 0.0986 |
| 500k–750k 平均胜率 | 0.2240 | 0.2057 |
| 750k–1M 平均胜率 | 0.3490 | 0.4141 |
| 全部评测平均胜率 | 0.1819 | 0.2062 |
| 0–250k 最低胜率 | 0.0000 | 0.0000 |
| 早期性能下降（起始胜率 − 0–250k 最低胜率） | 0.2500 | 0.2500 |
| 0–250k 最大回撤 | 0.2500 | 0.2500 |

`joint_u` 的胜率在 0.2500 起始后降至 0–250k 的 0.0000，0–250k 平均胜率为 0.0817，250k–500k 为 0.0625，500k–750k 为 0.2240，750k–1M 为 0.3490，最高胜率 0.5312 出现在 952,073，末次为 0.4062。`matched_random_count` 的胜率在 0.2500 起始后降至 0–250k 的 0.0000，0–250k 平均胜率为 0.0885，250k–500k 为 0.0986，500k–750k 为 0.2057，750k–1M 为 0.4141，最高胜率 0.6250 出现在 949,166，末次为 0.5312。

两个条件的 `evaluation/mean_episode_return` 窗口均值如下：

| 区间 | `joint_u` | `matched_random_count` |
|---|---:|---:|
| 0–250k | 18.5971 | 17.9731 |
| 250k–500k | 18.4820 | 19.2519 |
| 500k–750k | 20.1416 | 19.8597 |
| 750k–1M | 21.3831 | 21.8189 |
| 末次评测 | 21.9509 | 21.6964 |

按 `t_env` 窗口汇总的胜率、回报与训练相关指标如下。`joint_u`：

| 窗口 | 评测点数 | `t_env` 范围 | win_rate | mean_episode_return | joint_action_match_rate | greedy_action_disagree_rate | q_bias | q_overestimate_rate | q_kendall_tau | lambda_total | replay_offline_fraction |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–250k | 13 | 0–249,448 | 0.0817 | 18.5971 | 0.6936 | 0.1253 | 3.6881 | 0.9082 | 0.4315 | 0.8885 | 0.2652 |
| 250k–500k | 12 | 269,503–496,221 | 0.0625 | 18.4820 | 0.6238 | 0.1587 | 3.3425 | 0.9261 | 0.6037 | 0.6552 | 0.1000 |
| 500k–750k | 12 | 518,018–745,819 | 0.2240 | 20.1416 | 0.5594 | 0.1891 | 3.4356 | 0.9714 | 0.6448 | 0.4309 | 0.1000 |
| 750k–1M | 12 | 766,999–992,511 | 0.3490 | 21.3831 | 0.4901 | 0.2245 | 3.2440 | 0.9615 | 0.6973 | 0.2080 | 0.1000 |

`matched_random_count`：

| 窗口 | 评测点数 | `t_env` 范围 | win_rate | mean_episode_return | joint_action_match_rate | greedy_action_disagree_rate | q_bias | q_overestimate_rate | q_kendall_tau | lambda_total | replay_offline_fraction |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–250k | 12 | 0–230,027 | 0.0885 | 17.9731 | 0.7076 | 0.1189 | 4.1823 | 0.9270 | 0.4625 | 0.8968 | 0.2772 |
| 250k–500k | 13 | 250,181–495,575 | 0.0986 | 19.2519 | 0.6415 | 0.1475 | 3.2747 | 0.9414 | 0.6304 | 0.6638 | 0.1000 |
| 500k–750k | 12 | 515,869–743,274 | 0.2057 | 19.8597 | 0.5652 | 0.1858 | 3.7142 | 0.9759 | 0.6874 | 0.4330 | 0.1000 |
| 750k–1M | 12 | 763,716–989,530 | 0.4141 | 21.8189 | 0.5129 | 0.2103 | 3.0942 | 0.9598 | 0.7365 | 0.2112 | 0.1000 |

## 3. 离线动作一致率、联合探索与 Q 偏差

### 3.1 离线动作一致率

离线联合动作一致率使用评测指标 `evaluation/joint_action_match_rate`，评测中贪心动作与离线动作不一致的比例使用 `evaluation/greedy_action_disagree_rate`。下表中的“全程”为该条件全部评测点的均值，“0–250k”和“750k–1M”为对应 `t_env` 范围内评测点的均值，“末次”为最后一条评测记录。

| 指标 | `joint_u` | `matched_random_count` |
|---|---:|---:|
| `evaluation/joint_action_match_rate`（全程） | 0.5914 | 0.6053 |
| `evaluation/joint_action_match_rate`（0–250k） | 0.6936 | 0.7076 |
| `evaluation/joint_action_match_rate`（750k–1M） | 0.4901 | 0.5129 |
| `evaluation/joint_action_match_rate`（末次） | 0.4750 | 0.4950 |
| `evaluation/greedy_action_disagree_rate`（全程） | 0.1745 | 0.1663 |
| `evaluation/greedy_action_disagree_rate`（0–250k） | 0.1253 | 0.1189 |
| `evaluation/greedy_action_disagree_rate`（750k–1M） | 0.2245 | 0.2103 |
| `evaluation/greedy_action_disagree_rate`（末次） | 0.2292 | 0.2192 |
| `1 − evaluation/greedy_action_disagree_rate`（全程） | 0.8255 | 0.8337 |

`joint_u` 与 `matched_random_count` 的全程 `evaluation/joint_action_match_rate` 分别为 0.5914 和 0.6053，0–250k 分别为 0.6936 和 0.7076，750k–1M 分别为 0.4901 和 0.5129，末次分别为 0.4750 和 0.4950。全程 `evaluation/greedy_action_disagree_rate` 分别为 0.1745 和 0.1663，对应 `1 − evaluation/greedy_action_disagree_rate` 分别为 0.8255 和 0.8337。

### 3.2 联合探索计数

两个条件均使用 `explore/joint_*` 计数；表中数值为评测行按 `explore/joint_steps` 加权后的均值。触发率为探索触发步数占比，实际联合偏离比例为触发且改变动作的步数占比，每步改变动作的队员数为 `explore/joint_n_changed` 的加权均值，每次触发改变动作的队员数为改变动作的队员数均值除以触发率，每步候选数为 `explore/joint_candidates` 的加权均值。

| 指标 | `joint_u` | `matched_random_count` |
|---|---:|---:|
| 触发率 | 0.0981 | 0.0981 |
| 实际联合偏离比例 | 0.0981 | 0.0981 |
| 每步改变动作的队员数 | 0.1415 | 0.1183 |
| 每次触发改变动作的队员数 | 1.4425 | 1.2053 |
| 每步候选数 | 0.4889 | 0.4964 |
| fallback | 0.0000 | 0.0000 |

按 `t_env` 窗口汇总的探索计数如下（`joint_u` 在前、`matched_random_count` 在后）：

| 条件与窗口 | 触发率 | 实际偏离率 | 每步改变动作的队员数 | 每次触发改变动作的队员数 | 每步候选数 | fallback |
|---|---:|---:|---:|---:|---:|---:|
| `joint_u` 0–250k | 0.2419 | 0.2419 | 0.3366 | 1.3917 | 1.1252 | 0.0000 |
| `joint_u` 250k–500k | 0.0497 | 0.0497 | 0.0709 | 1.4258 | 0.2312 | 0.0000 |
| `joint_u` 500k–750k | 0.0507 | 0.0507 | 0.0770 | 1.5185 | 0.2784 | 0.0000 |
| `joint_u` 750k–1M | 0.0507 | 0.0507 | 0.0822 | 1.6213 | 0.3216 | 0.0000 |
| `matched_random_count` 0–250k | 0.2582 | 0.2582 | 0.3042 | 1.1783 | 1.2266 | 0.0000 |
| `matched_random_count` 250k–500k | 0.0498 | 0.0498 | 0.0595 | 1.1937 | 0.2325 | 0.0000 |
| `matched_random_count` 500k–750k | 0.0507 | 0.0507 | 0.0637 | 1.2571 | 0.2881 | 0.0000 |
| `matched_random_count` 750k–1M | 0.0504 | 0.0504 | 0.0651 | 1.2904 | 0.3169 | 0.0000 |

### 3.3 Q 偏差

| 指标 | `joint_u` | `matched_random_count` |
|---|---:|---:|
| `evaluation/q_bias`（全程） | 3.4306 | 3.5457 |
| `evaluation/q_bias`（0–250k） | 3.6881 | 4.1823 |
| `evaluation/q_bias`（750k–1M） | 3.2440 | 3.0942 |
| `evaluation/q_bias`（末次） | 3.3207 | 2.8237 |
| `evaluation/q_bias_median`（全程） | 3.3206 | 3.3899 |
| `evaluation/q_overestimate_rate`（全程） | 0.9416 | 0.9513 |
| `evaluation/q_overestimate_rate`（末次） | 0.9668 | 0.9737 |
| `evaluation/q_kendall_tau`（全程） | 0.5943 | 0.6315 |
| `evaluation/q_kendall_tau`（末次） | 0.7565 | 0.7440 |

`evaluation/q_bias` 全程均值分别为 3.4306 和 3.5457，末次分别为 3.3207 和 2.8237；`evaluation/q_overestimate_rate` 全程均值分别为 0.9416 和 0.9513；`evaluation/q_kendall_tau` 全程均值分别为 0.5943 和 0.6315，末次分别为 0.7565 和 0.7440。

## 4. 训练日志中的数值

训练日志行按 `t_env` 所在区间取算术平均。两个条件的 `online.jsonl` 中各包含 11 条训练日志行。

| 指标 | `joint_u` | `matched_random_count` |
|---|---:|---:|
| 训练日志行数 | 11 | 11 |
| `t_env` 范围 | 75,741–979,712 | 79,697–996,863 |
| `sage/td_loss` | 0.1576 | 0.1482 |
| `sage/protection_kl` | 0.0075 | 0.0072 |
| `sage/protection_kl_global` | 0.0075 | 0.0072 |
| `sage/protection_weight` | 0.5319 | 0.5190 |
| `sage/offline_fraction` | 0.1314 | 0.1300 |
| `sage/replay_offline_fraction` | 0.1296 | 0.1282 |
| `grad_norm` | 1.4258 | 0.9156 |
| `mean_chosen_q_values` | 5.7033 | 5.9964 |
| `online_updates` | 300.0000 | 300.0000 |
| `cql_loss` | 0.0000 | 0.0000 |
| `loss` | 0.1615 | 0.1519 |

按训练步数区间统计的数值如下。`joint_u`：

| 区间 | 训练日志行数 | `sage/td_loss` | `sage/protection_kl` | `sage/protection_weight` | `sage/offline_fraction` | `sage/replay_offline_fraction` | `grad_norm` | `mean_chosen_q_values` | `online_updates` 均值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–250k | 3 | 0.2853 | 0.0075 | 0.8545 | 0.2109 | 0.2084 | 3.7573 | 5.1752 | 100 |
| 250k–500k | 2 | 0.1367 | 0.0071 | 0.6586 | 0.1016 | 0.1000 | 0.4722 | 5.6173 | 225 |
| 500k–750k | 3 | 0.1085 | 0.0075 | 0.4549 | 0.1016 | 0.1000 | 0.7026 | 5.9392 | 350 |
| 750k–1M | 3 | 0.0928 | 0.0077 | 0.2020 | 0.1016 | 0.1000 | 0.4532 | 6.0529 | 500 |

`matched_random_count`：

| 区间 | 训练日志行数 | `sage/td_loss` | `sage/protection_kl` | `sage/protection_weight` | `sage/offline_fraction` | `sage/replay_offline_fraction` | `grad_norm` | `mean_chosen_q_values` | `online_updates` 均值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0–250k | 2 | 0.3056 | 0.0066 | 0.8897 | 0.2578 | 0.2550 | 2.4053 | 5.3627 | 75 |
| 250k–500k | 3 | 0.1434 | 0.0072 | 0.6870 | 0.1016 | 0.1000 | 0.3962 | 5.8907 | 200 |
| 500k–750k | 3 | 0.1082 | 0.0072 | 0.4370 | 0.1016 | 0.1000 | 0.7845 | 6.2832 | 350 |
| 750k–1M | 3 | 0.0882 | 0.0075 | 0.1858 | 0.1016 | 0.1000 | 0.5730 | 6.2378 | 500 |

两个条件在 250k 之后记录到的 `sage/offline_fraction` 均值均为 0.1016，`sage/replay_offline_fraction` 均值均为 0.1000。

## 5. 两个条件按评测序号的配对差值

两个条件均有 50 个评测点，按评测序号一一对应，对指标逐点求 `joint_u` 减 `matched_random_count` 的差值，再对差值求平均值、标准误（SE）、t 统计量，以及差值为正、为负和为 0 的评测点个数。`0–250k` 与 `750k–1M` 列为对应时间内差值的平均值（区间口径同前，750k–1M 不包含末次评测）。

| 差值（`joint_u` − `matched_random_count`） | 平均值 | SE | t | 正/负/零个数 | 0–250k 平均 | 750k–1M 平均 |
|---|---:|---:|---:|---:|---:|---:|
| `evaluation/win_rate` | −0.0244 | 0.0112 | −2.1768 | 14 / 22 / 14 | −0.0072 | −0.0651 |
| `evaluation/mean_episode_return` | −0.0800 | 0.1992 | −0.4015 | 20 / 29 / 1 | +0.5646 | −0.4358 |
| `evaluation/joint_action_match_rate` | −0.0138 | 0.0039 | −3.5431 | 14 / 35 / 1 | −0.0105 | −0.0228 |
| `evaluation/greedy_action_disagree_rate` | +0.0082 | 0.0021 | +3.9576 | 33 / 16 / 1 | +0.0050 | +0.0142 |
| `evaluation/q_bias` | −0.1151 | 0.0867 | −1.3268 | 25 / 24 / 1 | −0.4180 | +0.1498 |
| `evaluation/q_overestimate_rate` | −0.0097 | 0.0048 | −2.0392 | 18 / 31 / 1 | −0.0183 | +0.0017 |
| `evaluation/q_kendall_tau` | −0.0372 | 0.0068 | −5.4945 | 10 / 39 / 1 | −0.0412 | −0.0393 |

## 6. 主要数值汇总

- `joint_u` 共 50 个评测点，最后 `t_env=1,000,039`，退出码 0；起始胜率 0.2500，最高胜率 0.5312（952,073），末次胜率 0.4062，全程胜率面积 0.1765，全部评测平均胜率 0.1819。`matched_random_count` 共 50 个评测点，最后 `t_env=1,000,578`，退出码 0；起始胜率 0.2500，最高胜率 0.6250（949,166），末次胜率 0.5312，全程胜率面积 0.1988，全部评测平均胜率 0.2062。
- 两个条件的 0–250k 最低胜率均为 0.0000，早期性能下降均为 0.2500，0–250k 最大回撤均为 0.2500。
- 全程 `evaluation/joint_action_match_rate` 分别为 0.5914（`joint_u`）和 0.6053（`matched_random_count`）；全程 `evaluation/greedy_action_disagree_rate` 分别为 0.1745 和 0.1663。
- 全程触发率与全程实际联合偏离比例在两个条件均为 0.0981。每步改变动作的队员数分别为 0.1415 和 0.1183，每次触发改变动作的队员数分别为 1.4425 和 1.2053，每步候选数分别为 0.4889 和 0.4964，fallback 均为 0.0000。
- 全程 `evaluation/q_bias` 分别为 3.4306 和 3.5457，全程 `evaluation/q_overestimate_rate` 分别为 0.9416 和 0.9513，全程 `evaluation/q_kendall_tau` 分别为 0.5943 和 0.6315。
- 按评测序号配对的 `evaluation/win_rate` 差值（`joint_u` − `matched_random_count`）平均值为 −0.0244，SE 0.0112，t=−2.1768，正/负/零个数为 14 / 22 / 14（n=50）；同一评测序号的 `evaluation/joint_action_match_rate` 差值平均值为 −0.0138，SE 0.0039，t=−3.5431。
