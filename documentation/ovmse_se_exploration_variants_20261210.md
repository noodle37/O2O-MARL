# OVMSE 的 SE 变体与 `5m_vs_6m` 上的反例（2026-12-10）

## 1. 论文的 SE 定义

原文（arXiv:2410.19450）4.2 节先描述协调版：每个时间步以概率 `ε_t` 决定是否探索，探索时随机选一个 agent 执行随机动作，其余 agent 按当前策略贪心动作。原文紧接着写：

> this coordinated exploration requires communication between agents during execution, which may not always be feasible in decentralized execution settings.

于是引入去中心化版 `ε_dec,t = ε_t / N`，每个 agent 独立以 `ε_dec,t` 决定是否探索，"ensuring that, on average, the number of agents exploring at any given time matches that of the centralized version"。

Algorithm 1（OVMSE）第 4 行是 `Explore the environment via SE (Algorithm 2)`；Algorithm 2 的标题是 **Decentralized Multi-Agent Sequential ε-Greedy Exploration**，第 2 行是 `ε_dec,t = ε_t / N`。原文摘要里 SE 的全称是 "a decentralized Sequential Exploration (SE) strategy"。

Table 7 的探索超参：`Exploration Strategy = Sequential Exploration (SE)`，`ε_start = 1.0`，`ε_end = 0.05`，退火 100k timesteps。

## 2. 本地实现与两版的对应

| 本地取值 | 实现（`qmix/policy.py` `select_actions_eval`） | 对应原文 |
|---|---|---|
| `sequential_explore: false`（缺省） | 每个 agent 独立以 `ε/N` 概率随机动作 | Algorithm 2，即论文的 SE |
| `sequential_explore: true` | 每步抽一个 agent，它以 `ε` 的概率随机动作，其余贪心 | 4.2 节的协调版 |

`training/online.py:301` 把 `system.sequential_explore` 传给 learner；`configs/5m_vs_6m.yaml` 里没有这个键，取缺省值 false。

`configs/online_20261207_ovmse_se_5m_vs_6m.yaml` 第 3–5 行的注释把两版的对应关系写反了：注释称 `true` 是论文的去中心化 SE、`false` 是 "independent eps/N epsilon-greedy"。

## 3. 两版在 `5m_vs_6m` 上的实测差异

同一 checkpoint（`cfcql_offline_rerun_20261207/5m_vs_6m/seed1/offline/ovmse_paper_seed1.pt`）、eps=1.0、32 局：

| `sequential_explore` | 平均局长 | 执行动作上的离线 `Q_tot` 均值 | 记忆生效占比 | TD 目标均值 |
|---|---|---|---|---|
| true | 21.84 | −4.848 | 0.1917 | 4.979 |
| false | 21.41 | −3.915 | 0.2540 | 4.453 |

每步探索 agent 数的分布（N=5，eps=1.0）：`true` 恒为 1；`false` 是 Binomial(5, 0.2)，P(0)=0.328，P(1)=0.410，P(2)=0.205，P(≥3)=0.058。

## 4. 反例：2026-12-07/08 的 `ovmse_se` `5m_vs_6m` 运行

- 配置：`configs/online_20261207_ovmse_se_5m_vs_6m.yaml`，`sequential_explore: true`，seed 1。
- 起点：`checkpoints/cfcql_offline_rerun_20261207/5m_vs_6m/seed1/offline/ovmse_paper_seed1.pt`（640 局 win 0.2469，CI [0.2150, 0.2817]，mean return 12.29）。
- 在线 2,990,081 步。终点 `online_seed1_last.pt` 的 640 局贪心评测：win **0.2641**，CI [0.2314, 0.2996]，mean return 10.70。

32 局评测窗口（win / `off_q_mean` / `activation_rate`）：

| 窗口 | win | `off_q_mean` | `activation_rate` |
|---|---|---|---|
| 0–0.25M | 0.0974 | 0.542 | 0.2859 |
| 0.25–0.5M | 0.2800 | 4.178 | 0.3873 |
| 0.5–0.75M | 0.3463 | 4.096 | 0.3435 |
| 0.75–1M | 0.4401 | 4.457 | 0.3313 |
| 1–1.25M | 0.4888 | 4.328 | 0.3115 |
| 1.25–1.5M | 0.4850 | 4.355 | 0.2817 |
| 1.5–1.75M | 0.4922 | 4.054 | 0.2689 |
| 1.75–2M | 0.5900 | 3.631 | 0.2657 |
| 2–2.25M | 0.5613 | 2.503 | 0.2526 |
| 2.25–2.5M | 0.5156 | 1.107 | 0.2512 |
| 2.5–2.75M | 0.5075 | 0.515 | 0.2389 |
| 2.75–3M | 0.4805 | −0.254 | 0.2390 |

末值：`off_minus_td_mean = −8.818`，`activation_rate = 0.241`，`live_minus_offline_q = 7.620`，`offline_q_bias = −5.474`，`q_bias = 2.146`，`greedy_action_disagree_rate = 0.2082`。

用论文 SE 版本（ε/N）的两次本地运行：

| 运行 | 口径 | win |
|---|---|---|
| `checkpoints/exp_teammate_5m_vs_6m/seed1`（`configs/5m_vs_6m.yaml` phase=online，起点 `dare_o2o_20261115` best） | 2.5–3M 窗口（32 局） | 0.7028 |
| 同上 | last30 | 0.7042 |
| 同上 | 单次峰值 | 0.9062 @2,859,704 |
| `documentation/ovmse_5m_vs_6m_alignment.md` 记录的对齐后运行 | 640 局贪心 | 0.7609（487/640，CI 72.6%–79.2%），mean return 17.75 |
| 原文 Table 1 | 6 种子 × 640 局中位数 | 0.69531 |

## 5. 另外两处差异的实测

**起点 checkpoint。** 两个起点各 640 局：`dare_o2o_20261115` best 0.2516（CI [0.2195, 0.2866]，mean return 12.369，离线 8,816,823 步）；`cfcql_offline_rerun_20261207` final 0.2469（CI [0.2150, 0.2817]，mean return 12.291，离线 10,002,211 步）。在 vault 数据上把 checkpoint 同时当作在线网络和离线记忆：`chosen Q_tot` 均值 7.229 vs 6.861，`off − td` 均值 −0.154 vs −0.090，记忆生效占比 0.4447 vs 0.4780。

**超时 TD 改动（`8925c49`、`f932efb`，2026-12-07）。** 同一批 episode 上用改动前后的两条管线各算一次 TD 目标：

| 条件 | 超时局 / 32 | 平均局长（上限 70） | 目标值有变化的步占比 | 末步 \|Δ\| 均值 / 最大 |
|---|---|---|---|---|
| 5m 起点，eps=1.0 | 0 | 21.8 | 0.0000 | 0.000 / 0.000 |
| 5m 起点，eps=0.05 | 0 | 26.3 | 0.0000 | 0.000 / 0.000 |
| 5m 终点，eps=0.05 | 16 | 49.3 | 0.1787 | 0.500 / 2.186 |

离线 vault 的超时局：`3s_vs_5z` 3672/5000，`5m_vs_6m` 24/5000，`6h_vs_8z` 8/5000，`2s3z` 16/5000。

## 6. 怎么判断一条运行用的是哪一版 SE

看配置里 `system.sequential_explore` 的取值：缺省或 false 是论文的 SE（ε/N），true 是协调版。`online.jsonl` 不记录这个字段。

## 7. 数据与脚本

- `scripts/measure_timeout_footprint.py`：同一批 episode 上新旧两条 TD 管线的目标值对比与超时局计数。
- `scripts/measure_offline_q_scale.py`：checkpoint 的 `Q_tot` 尺度与 t=0 记忆生效占比。
- `logs/timeout_footprint/*.json`：两版探索形式、5m/3s 超时影响面、5m 各离线 checkpoint 的尺度。
- `checkpoints/online_20261207/ovmse_se/5m_vs_6m/seed1/eval640_online_final.jsonl`：反例运行的 640 局终点评测。
- `checkpoints/dare_o2o_20261115/5m_vs_6m/offline/eval640_dare_best.jsonl`：B 套起点的 640 局评测。
- `logs/online_20261207/ovmse_se_5m_vs_6m/online.jsonl`、`checkpoints/exp_teammate_5m_vs_6m/seed1/online.jsonl`：两条运行的训练日志。
