# 联合探索人数机制对照（仅 seed 1）设计（2026-12-18）

> 本设计只包含 1 个新运行：`state_independent_count_3s_vs_5z`，seed 1。不安排任何额外种子、复制批或 2×2 多种子扩展运行；其他已有对照均保持单种子口径不变。

## 1. 已有数据与待排除的解释

同一协议（`3s_vs_5z`，CFCQL Medium，seed 1，`t_max=1,000,000`，每 20,000 步评测 32 局贪心对局，`eval_env_seed=424242`，离线起点 `checkpoints/cfcql_offline_rerun_20261207/3s_vs_5z/seed1/offline/ovmse_paper_seed1_best.pt`，SAGE `globalkl`，`kl_mode=global`）下，现有单种子结果：

| 运行 | 探索人数 k 如何决定 | 人数确定后抽哪个联合动作 | 全程胜率面积 |
|---|---|---|---:|
| `armD_kl_on_joint_on`（完整联合 Boltzmann） | 当前状态候选的 Boltzmann 分组概率 | 按同一 Boltzmann 在组内抽 | 0.1752 |
| `matched_random_count_3s_vs_5z` | 当前状态候选的 Boltzmann 分组概率 | 在人数恰为 k 的非贪心候选中均匀抽 | 0.1988 |
| `joint_u_3s_vs_5z` | 当前状态候选的 Boltzmann 分组概率（仅 U 打分） | 按同一 Boltzmann 在组内抽 | 0.1765 |

按评测序号配对（共同 49 个评测点）：

- `armD` − `matched_random_count` 的胜率差均值为 −0.0256，SE 0.0141，t=−1.81；
- `matched_random_count` − `joint_u` 的胜率差均值为 +0.0244，SE 0.0112，t=+2.18。

`matched_random_count` 只把“选定人数后抽哪一个联合动作”随机化了，仍保留由当前状态打分计算的人数分组概率。因此它没有排除的解释是：

> 当前联合价值/不确定性打分无法选出值得探索的具体联合动作，但仍可能判断当前局面下应该有几个智能体一起探索。

新对照 `state_independent_count_3s_vs_5z` 专门检验这一剩余解释。

## 2. 新对照：状态无关的探索人数对照

### 2.1 与 `matched_random_count` 的唯一差别

| 项目 | `matched_random_count` | 新对照 `state_independent_count` |
|---|---|---|
| 触发探索的概率 | `eps_t`（1.0 → 0.05，衰减 100,000 步） | 相同 `eps_t` 调度 |
| 探索人数 k 的分布 | 当前状态候选得分（`zscore(Q_tot)+0.5 zscore(U)`）的 Boltzmann 分组概率，**依赖当前状态** | 预先固定的分段分布 `q_t(k)`，**只依赖训练步 t，不依赖当前状态** |
| 给定 k 后的具体智能体与动作 | 在人数恰为 k 的非贪心 top-2 候选中均匀抽 | **完全相同**：在人数恰为 k 的非贪心 top-2 候选中均匀抽 |
| 候选集合 | 每名智能体 top-2 合法动作笛卡尔积，排除贪心联合动作（N=3 时共 7 个非贪心候选） | 相同 |
| 算法与协议 | SAGE `kl_mode=global`、`explore_mode=joint`、`joint_top_k=2`、`joint_q_weight=1.0`、`joint_unc_mode=disagree`、`joint_unc_beta=0.5`、`joint_exclude_greedy=true`、seed 1、1M 步、32 局/20k 步、`eval_env_seed=424242` | 相同 |

这样两个运行只差一个因素：**探索人数 k 是否使用当前状态的信息**。如果同时把具体动作改为“所有合法动作均匀抽”，动作支持集会改变，胜率差异就无法归因于人数机制。

### 2.2 固定人数分布 `q_t(k)` 的依据

采用与 `matched_random_count` 同协议日志中按探索触发步条件化的改变动作人数分布，分 4 个 250k 窗口固定预注册（按 `explore/joint_n_changed_eq_k` 与 `explore/joint_triggered` 加权）：

| `t_env` 窗口 | k=1 | k=2 | k=3 | 条件平均人数 |
|---|---:|---:|---:|---:|
| 0–250k | 0.8371 | 0.1475 | 0.0154 | 1.1783 |
| 250k–500k | 0.8227 | 0.1609 | 0.0164 | 1.1950 |
| 500k–750k | 0.7662 | 0.2105 | 0.0233 | 1.2571 |
| 750k–1M | 0.7401 | 0.2294 | 0.0305 | 1.2904 |
| 全程（按触发步加权） | 0.8133 | 0.1682 | 0.0186 | 1.2053 |

核验依据：

- 完整联合臂 `armD` 的日志没有记录 `n_changed_eq_k` 直方图，只记录每次触发的平均改变人数。其四个窗口的条件平均人数依次为 1.200、1.185、1.287、1.321，全程 1.225；上表的 4 个窗口条件平均人数为 1.178、1.195、1.257、1.290，全程 1.205，与 `armD` 的窗口形状一致。
- `matched_random_count` 的分组概率本来就由完整联合打分（`q_weight=1`、`unc_beta=0.5`、`top_k=2`、`temperature=1`、排除贪心）计算，因此其条件人数分布可直接作为原联合算法人数边际分布的实测估计。
- 匹配 4 个时间窗口而不是只用一个全程常数，是因为成功探索步的多人比例从早期 0.1475 升至后期 0.2294；若只用全程常数，新对照在后期会有更少的多人探索，会把“时间分布不匹配”混入“是否依赖当前状态”的比较。
- `q_t(k)` 只按评测日志中已完成的 `matched_random_count` 探索计数预先固定，不读取其胜率，也不随新对照运行结果调整。

## 3. 单种子分析口径

与 `matched_random_count` 构成配对（同 seed 1、同协议、同离线起点）。**只有 1 个训练种子**，因此不做种子层置信区间，也不做“稳定优于”的多种子判定；所有结论按单种子描述性证据报告：

- 主指标：全程胜率面积 `A(arm)`，定义与现有报告相同（首末评测点之间的梯形积分除以 `t_env` 跨度）。
- 配对差：`Δ = A(matched_random_count) − A(state_independent_count)`，方向性假设是 `Δ > 0`（当前状态决定人数优于随机决定人数）。同时报告共同评测点的逐点配对差均值、SE、t 值；明确标注这些评测点来自同一次训练，不是独立训练种子，t 值仅作描述性参考。
- 辅助指标：全部评测平均胜率、末次胜率、0–250k 与 750k–1M 窗口平均胜率、每评测点配对曲线。
- 机制核验：每窗口探索触发率 `explore/joint_triggered`、改变人数直方图 `explore/joint_n_changed_eq_{1,2,3}` 与预注册 `q_t(k)` 及 `matched_random_count` 实测分布的对照（验证状态无关人数抽样确实按预注册分布运行）、`explore/joint_entropy`、`explore/joint_qtot_spread`、`explore/joint_uncertainty`。
- 三点梯度：同协议下同时有完整联合 `armD`、`matched_random_count`、`state_independent_count`，分别对应“人数与组内动作均用打分”“仅人数用打分”“均不用打分”，全部为 seed 1 单种子结果。

## 4. 运行安排与产物

- 新对照 seed 1：1 号卡，`nohup`，独立目录与日志；启动前先用 600 步 smoke 验证探索开关、日志字段与人数抽样分布。
- 不启动 `matched_random_count` 或任何其他运行的新种子，不改已有运行目录、日志或 checkpoint。
- 配置：`configs/sage_val_global_state_independent_count_3s_vs_5z.yaml`
- 启动脚本：`scripts/launch_state_independent_count_3s_vs_5z.sh`
- 输出目录：`checkpoints/joint_count_control_20261218/state_independent_count_3s_vs_5z/seed1/`
- 日志：`logs/joint_count_control_20261218/state_independent_count_3s_vs_5z_seed1.out` 与上述目录内 `online.jsonl`

## 5. 这套设计能回答什么

| 比较 | 固定不变 | 唯一变化 | 含义 |
|---|---|---|---|
| `matched_random_count` vs `state_independent_count` | 触发概率、top-2 候选集合、给定 k 后均匀抽法、训练算法与协议、seed 1 | 人数 k 是否依赖当前状态 | 若前者更好，说明当前状态决定探索人数在这一单种子下仍有独立价值；若相当或更差，则 `matched_random_count` 的优势不需要状态依赖的人数机制解释 |
| `armD` vs `matched_random_count` | 人数分组概率、触发、候选集 | 组内是否按 Boltzmann 打分抽取 | 组内具体动作的打分引导是否有价值 |
| `armD` vs `state_independent_count` | 触发、候选集、协议 | 人数与组内动作是否都使用打分 | 完整联合打分相对完全随机探索的总体差异 |
