# 联合探索人数对照实验：3s_vs_5z 与 5m_vs_6m（2026-12-18）

整理日期：2026-12-18

## 1. 两个条件与公共协议

两组实验使用相同的 SAGE `globalkl` 在线训练协议、相同的离线起点与冻结离线 teacher，仅探索人数的决定方式不同：

| 条件 | 探索人数 k 如何决定 | 人数确定后如何抽联合动作 |
|---|---|---|
| `matched_random_count` | 当前状态候选得分 `zscore(Q_tot) + 0.5 * zscore(U)` 的 Boltzmann 分组概率，按改变动作人数分组汇总后抽 k | 在改变恰好 k 名队员的非贪心 top-2 候选中均匀抽 |
| `state_independent_count` | 只依赖 `t_env` 的固定分段分布 `q_t(k)` | 与 `matched_random_count` 相同：在改变恰好 k 名队员的非贪心 top-2 候选中均匀抽 |

公共设置：`phase=online`，`seed=1`，`t_max=1,000,000`，`test_interval=20,000`，`num_eval_episodes=32`，`eval_env_seed=424242`；`explore_mode=joint`，`joint_top_k=2`，`joint_candidate_mode=topk_product`，`joint_score_norm=zscore`，`joint_unc_mode=disagree`，`joint_unc_beta=0.5`，`joint_temperature=1.0`，`joint_exclude_greedy=true`，`joint_q_weight=1.0`；`sage.kl_mode=global`，`reference_mode=teacher`，`alpha=1.0`，`offline_fraction_start=0.5`，`offline_fraction_end=0.1`，`early_fraction=0.2`，`protection_weight_start=1.0`，`protection_weight_end=0.1`，`late_fraction=0.5`；`eps_start=1.0`，`eps_min=0.05`，`eps_decay_steps=100000`；`moderate_lambda=true`，`cql_weight=50.0`，`online_cql_weight=0.0`；`system.device=cuda`。离线起点均为 `checkpoints/cfcql_offline_rerun_20261207/<map>/seed1/offline/ovmse_paper_seed1_best.pt`，behavior cache 为同目录下 `behaviour`。

胜率使用 `evaluation/win_rate`。全程胜率面积按全部评测点 (`t_env`, `win_rate`) 在首末评测点之间做梯形积分，再除以首末评测点 `t_env` 跨度。配对差按同一评测序号将两组胜率相减。

## 2. 5m_vs_6m

### 2.1 固定人数分布的探测与运行状态

`state_independent_count` 的 `q_t(k)` 由一个独立的 60,000 步 `matched_random_count` 探测运行（GPU 0，seed 1，t_max=60,000，每 20,000 步评测 4 局）按 `explore/joint_n_changed_eq_k / explore/joint_triggered` 汇总得到：

| 探测窗口 | 触发率 `explore/joint_triggered` | k=1 | k=2 | k=3 | k=4 | k=5 |
|---|---:|---:|---:|---:|---:|---:|
| 0–20k | 0.9055 | 0.4906 | 0.3135 | 0.1547 | 0.0368 | 0.0044 |
| 20k–40k | 0.7184 | 0.4919 | 0.3110 | 0.1540 | 0.0391 | 0.0040 |
| 40k–60k | 0.5226 | 0.4902 | 0.3130 | 0.1517 | 0.0410 | 0.0041 |
| 合并 | — | 0.4909 | 0.3125 | 0.1538 | 0.0386 | 0.0042 |

主实验两条运行于 2026-12-18 11:43:49 在两张卡上并行启动，均于 12:33 结束：

| 运行 | GPU | 结束退出码 | 评测点数 | 最后 `t_env` |
|---|---:|---:|---:|---:|
| `matched_random_count_5m_vs_6m` | 0 | 0 | 51 | 1,000,192 |
| `state_independent_count_5m_vs_6m` | 1 | 0 | 51 | 1,000,080 |

### 2.2 胜率与配对差

| 指标 | `matched_random_count` | `state_independent_count` |
|---|---:|---:|
| 起始胜率 | 0.3750 | 0.3750 |
| 最高胜率（`t_env`） | 0.7188（865,107） | 0.6875（824,293） |
| 末次胜率 | 0.4688 | 0.4375 |
| 全程胜率面积 | 0.3718 | 0.3357 |
| 全部评测平均胜率 | 0.3732 | 0.3376 |
| 0–250k 平均胜率（n） | 0.1971（13） | 0.1755（13） |
| 250k–500k 平均胜率（n） | 0.3490（12） | 0.3073（12） |
| 500k–750k 平均胜率（n） | 0.4303（13） | 0.4062（13） |
| 750k–1M 平均胜率（n） | 0.5182（12） | 0.4609（12） |

`matched_random_count − state_independent_count` 的逐评测点配对差：

| 区间 | 配对点数 | 平均差 | SE | t | 更高 / 更低 / 相等 |
|---|---:|---:|---:|---:|---|
| 全程 | 51 | +0.0355 | 0.0163 | +2.18 | 27 / 16 / 8 |
| 0–250k | 13 | +0.0216 | 0.0167 | +1.29 | 7 / 4 / 2 |
| 250k–500k | 12 | +0.0417 | 0.0359 | +1.16 | 6 / 3 / 3 |
| 500k–750k | 13 | +0.0240 | 0.0307 | +0.78 | 6 / 5 / 2 |
| 750k–1M | 12 | +0.0573 | 0.0483 | +1.19 | 7 / 4 / 1 |

### 2.3 探索计数分布

| 指标 | `matched_random_count` | `state_independent_count` |
|---|---:|---:|
| 触发率 | 0.0978 | 0.0978 |
| 每步改变动作队员数 | 0.1737 | 0.1578 |
| 每次触发改变动作队员数 | 1.7762 | 1.6143 |
| 每步候选数 | 2.0472 | 2.0407 |
| 每步熵 | 0.2400 | 0.2281 |
| fallback 比例 | 0.0000 | 0.0000 |
| `k=1` 条件占比 | 0.4821 | 0.5655 |
| `k=2` 条件占比 | 0.3122 | 0.2853 |
| `k=3` 条件占比 | 0.1577 | 0.1209 |
| `k=4` 条件占比 | 0.0434 | 0.0260 |
| `k=5` 条件占比 | 0.0046 | 0.0023 |

分窗口的条件人数分布与每次触发改变人数：

| 条件与窗口 | 触发率 | 每次触发改变人数 | k=1 | k=2 | k=3 | k=4 | k=5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `matched_random_count` 0–250k | 0.2480 | 1.7330 | 0.5059 | 0.3019 | 0.1492 | 0.0392 | 0.0038 |
| `matched_random_count` 250k–500k | 0.0495 | 1.8118 | 0.4656 | 0.3157 | 0.1653 | 0.0479 | 0.0054 |
| `matched_random_count` 500k–750k | 0.0498 | 1.8502 | 0.4428 | 0.3276 | 0.1724 | 0.0509 | 0.0062 |
| `matched_random_count` 750k–1M | 0.0505 | 1.8693 | 0.4262 | 0.3413 | 0.1756 | 0.0509 | 0.0060 |
| `state_independent_count` 0–250k | 0.2484 | 1.5996 | 0.5747 | 0.2799 | 0.1185 | 0.0249 | 0.0020 |
| `state_independent_count` 250k–500k | 0.0494 | 1.6178 | 0.5660 | 0.2835 | 0.1200 | 0.0278 | 0.0027 |
| `state_independent_count` 500k–750k | 0.0497 | 1.6391 | 0.5490 | 0.2954 | 0.1257 | 0.0271 | 0.0028 |
| `state_independent_count` 750k–1M | 0.0506 | 1.6544 | 0.5391 | 0.3015 | 0.1282 | 0.0285 | 0.0028 |

`state_independent_count` 的预注册 `q_t(k)` 为 (0.4909, 0.3125, 0.1538, 0.0386, 0.0042)，实际记录的全程条件分布为 (0.5655, 0.2853, 0.1209, 0.0260, 0.0023)。`state_independent_count_sample` 对当前候选集合中不存在的人数分组不计权重并重新归一化到存在的分组；`matched_random_count` 的分组概率只来自当前候选集合中存在的人数分组。

## 3. 3s_vs_5z

### 3.1 运行状态

| 运行 | 启动时间 | 结束时间 | 退出码 | 评测点数 | 最后 `t_env` |
|---|---:|---:|---:|---:|---:|
| `matched_random_count_3s_vs_5z` | 2026-12-17 14:22:48 | 2026-12-17 18:34:09 | 0 | 50 | 1,000,578 |
| `state_independent_count_3s_vs_5z` | 2026-12-18 01:27:51 | 2026-12-18 05:45:52 | 0 | 49 | 1,000,101 |

`state_independent_count_3s_vs_5z` 使用的预注册分段分布 `q_t(k)` 为：0–250k (0.8371, 0.1475, 0.0154)；250k–500k (0.8227, 0.1609, 0.0164)；500k–750k (0.7662, 0.2105, 0.0233)；750k–1M (0.7401, 0.2294, 0.0305)。同协议下的完整联合 Boltzmann 运行 `armD_kl_on_joint_on` 也列入下表作为参照。

### 3.2 胜率与配对差

| 指标 | `matched_random_count` | `state_independent_count` | `armD_kl_on_joint_on` |
|---|---:|---:|---:|
| 评测点数 | 50 | 49 | 50 |
| 起始胜率 | 0.2500 | 0.2500 | 0.2500 |
| 最高胜率（`t_env`） | 0.6250（949,166） | 0.6562（959,595） | 0.4688（975,508） |
| 末次胜率 | 0.5312 | 0.5000 | 0.3750 |
| 全程胜率面积 | 0.1988 | 0.1931 | 0.1752 |
| 全部评测平均胜率 | 0.2062 | 0.1971 | 0.1806 |
| 0–250k 平均胜率 | 0.0885 | 0.0745 | 0.0697 |
| 250k–500k 平均胜率 | 0.0986 | 0.1172 | 0.0911 |
| 500k–750k 平均胜率 | 0.2057 | 0.2216 | 0.2188 |
| 750k–1M 平均胜率 | 0.4141 | 0.3620 | 0.3359 |

`matched_random_count − state_independent_count` 的逐评测点配对差：

| 区间 | 配对点数 | 平均差 | SE | t | 更高 / 更低 / 相等 |
|---|---:|---:|---:|---:|---|
| 全程 | 49 | +0.0026 | 0.0129 | +0.20 | 19 / 24 / 6 |
| 0–250k | 12 | +0.0182 | 0.0161 | +1.13 | 5 / 4 / 3 |
| 250k–500k | 13 | −0.0192 | 0.0182 | −1.06 | 3 / 10 / 0 |
| 500k–750k | 12 | −0.0052 | 0.0310 | −0.17 | 6 / 5 / 1 |
| 750k–1M | 12 | +0.0182 | 0.0358 | +0.51 | 5 / 5 / 2 |

同协议下另外两组配对差（来自已有汇总文件）：`matched_random_count − armD` 为 +0.0256（SE 0.0141，t=+1.81，n=50）；`state_independent_count − armD` 为 +0.0204（SE 0.0124，t=+1.64，n=49）。

### 3.3 探索计数分布

| 指标 | `matched_random_count` | `state_independent_count` |
|---|---:|---:|
| 触发率 | 0.0981 | 0.0982 |
| 每步改变动作队员数 | 0.1183 | 0.1119 |
| 每次触发改变动作队员数 | 1.2053 | 1.1401 |
| 每步候选数 | 0.4964 | 0.5009 |
| 每步熵 | 0.1026 | 0.0967 |
| fallback 比例 | 0.0000 | 0.0000 |
| `k=1` 条件占比 | 0.8133 | 0.8683 |
| `k=2` 条件占比 | 0.1682 | 0.1234 |
| `k=3` 条件占比 | 0.0186 | 0.0083 |

分窗口的条件人数分布与每次触发改变人数：

| 条件与窗口 | 触发率 | 每次触发改变人数 | k=1 | k=2 | k=3 |
|---|---:|---:|---:|---:|---:|
| `matched_random_count` 0–250k | 0.2582 | 1.1783 | 0.8371 | 0.1475 | 0.0154 |
| `matched_random_count` 250k–500k | 0.0498 | 1.1937 | 0.8227 | 0.1609 | 0.0164 |
| `matched_random_count` 500k–750k | 0.0507 | 1.2571 | 0.7662 | 0.2105 | 0.0233 |
| `matched_random_count` 750k–1M | 0.0505 | 1.2905 | 0.7403 | 0.2289 | 0.0308 |
| `state_independent_count` 0–250k | 0.2431 | 1.1072 | 0.8987 | 0.0954 | 0.0059 |
| `state_independent_count` 250k–500k | 0.0497 | 1.1194 | 0.8851 | 0.1103 | 0.0046 |
| `state_independent_count` 500k–750k | 0.0509 | 1.2049 | 0.8073 | 0.1806 | 0.0121 |
| `state_independent_count` 750k–1M | 0.0503 | 1.2491 | 0.7701 | 0.2107 | 0.0192 |

`state_independent_count` 的预注册分段分布按窗口依次为 (0.8371, 0.1475, 0.0154)、(0.8227, 0.1609, 0.0164)、(0.7662, 0.2105, 0.0233)、(0.7401, 0.2294, 0.0305)；实际记录的对应窗口条件分布为上表最后四行。`matched_random_count` 的实际条件分布与前一节表中同列数值在四位小数上一致。

## 4. 产物路径

- 配置：`configs/sage_val_global_matched_random_count_5m_vs_6m.yaml`、`configs/sage_val_global_state_independent_count_5m_vs_6m.yaml`、`configs/sage_val_global_state_independent_count_3s_vs_5z.yaml`
- 启动脚本：`scripts/launch_joint_count_controls_5m_vs_6m_20261218.sh`、`scripts/launch_state_independent_count_3s_vs_5z.sh`
- 分析脚本：`scripts/analyze_joint_count_pair.py`
- 5m_vs_6m 日志：`checkpoints/joint_count_control_20261218/matched_random_count_5m_vs_6m/seed1/online.jsonl`、`checkpoints/joint_count_control_20261218/state_independent_count_5m_vs_6m/seed1/online.jsonl`
- 5m_vs_6m 探测日志：`checkpoints/joint_count_control_20261218/probe_matched_count_5m_vs_6m/seed1/online.jsonl`
- 3s_vs_5z 日志：`checkpoints/joint_ablation_20261217/matched_random_count_3s_vs_5z/seed1/online.jsonl`、`checkpoints/joint_count_control_20261218/state_independent_count_3s_vs_5z/seed1/online.jsonl`
- 汇总文件：`logs/joint_count_control_20261218/analysis/summary_5m_pair.json`、`logs/joint_count_control_20261218/analysis/summary_3s_pair.json`、`logs/joint_count_control_20261218/analysis/summary.json`
- checkpoint：`checkpoints/joint_count_control_20261218/matched_random_count_5m_vs_6m/seed1/sage_globalkl_online_seed1.pt`、`checkpoints/joint_count_control_20261218/state_independent_count_5m_vs_6m/seed1/sage_globalkl_online_seed1.pt`
