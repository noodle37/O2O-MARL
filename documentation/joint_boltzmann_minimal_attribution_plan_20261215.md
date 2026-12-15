# 联合动作 Boltzmann 探索的最小归因实验方案

日期：2026-12-15

相关文档：
- `documentation/joint_action_exploration_20261213.md`
- `documentation/joint_boltzmann_attribution_plan_20261214.md`
- `documentation/experiment_reports/joint_action_exploration_results_20261214.md`

本方案只安排回答归因问题所必需的实验：3s_vs_5z 上 4 个新训练臂，5m_vs_6m 上 1 个根据 3s_vs_5z 结果选定的训练臂；其余问题全部用已有实验日志和不需要训练的离线测量回答。

## 一、待回答的问题

1. 3s_vs_5z 上联合动作 Boltzmann 探索相对逐队员随机探索的胜率差（已有结果：种子 1 为 +0.2283、种子 2 为 +0.2111）来自哪里。
2. 每名队员只在自己的 Top-2 动作中独立探索，能否取得接近完整联合探索的效果。
3. 联合价值 `Q_tot` 与离线价值分歧 `U` 各自贡献多少。
4. 为什么同一机制在 3s_vs_5z 上效果明显，在 5m_vs_6m 上没有收益（已有结果：5m_vs_6m 种子 1 平均胜率差 +0.0159，标准误 0.0161，t=0.99）。

现有两图结果中与本问题直接相关的统计量：

| 量 | 3s_vs_5z 种子 1 / 2 | 5m_vs_6m 种子 1 |
|---|---|---|
| 联合探索与逐队员探索的平均胜率差 | +0.2283 / +0.2111 | +0.0159 |
| 50 万步后每步改变动作队员数 | 0.0653 / 0.0644 | 0.0931 |
| 50 万步后 `U` 均值 | 0.1947 / 0.1885 | 0.3892 |
| 50 万步后备选联合动作数 | 0.3229 / 0.3161 | 1.1370 |
| 0–25 万步胜率差 | +0.1611 / +0.1587 | +0.0673 |
| 25–50 万步胜率差 | +0.2396 / +0.1432 | +0.0156 |
| 50–75 万步胜率差 | +0.2630 / +0.2057 | −0.0264 |
| 75–100 万步胜率差 | +0.2585 / +0.3466 | +0.0130 |

## 二、不需要新训练的分析

### 2.1 现有训练日志的重新分析

已有数据：

- 3s_vs_5z：`checkpoints/joint_3s_vs_5z/seed{1,2}/online.jsonl`、`checkpoints/exp3_base_3s_vs_5z/seed{1,2}/online.jsonl`；
- 5m_vs_6m：`checkpoints/joint_5m_vs_6m/seed1/online.jsonl`、`checkpoints/uniform_5m_vs_6m/seed1/online.jsonl`；
- 分析脚本：`scripts/analyze_joint_explore.py`，已定义上述四条臂的目录名与地图。

注：2026-12-15 当前工作区中上述四个 checkpoint 目录及 `logs/joint_explore_analysis` 尚未出现，执行阶段 0 前需要确认这些已有日志和 checkpoint 的可用位置。

对上述日志按评测序号配对，计算：

- 胜率差按训练阶段的分布：全程、0–10 万步（`eps` 从 1.0 衰减到 0.05 的阶段）、10–50 万步、50 万步以后，同时报告全程和前 / 后 50 万步；
- 探索统计量：触发率、实际偏离率、每步改变动作队员数、候选数、抽样分布熵、`U` 均值、`Q_tot` 离散度、触发后未使用候选集的比例；
- 评测指标：`evaluation/joint_action_match_rate`、`evaluation/greedy_action_disagree_rate`、`evaluation/mean_q_tot`、`evaluation/q_kendall_tau`；
- 训练指标：TD loss、CQL loss、`sage/protection_kl`、`grad_norm`、离线 / 在线采样比例。

用途：判断 5m_vs_6m 是没有出现差异，还是早期有差异、后段消失；同时比较两图在相同训练阶段的探索统计量与评测指标。

### 2.2 候选分布分解（离线前向，不训练）

使用 `scripts/measure_joint_score_decomposition.py`，扩展到以下对象：

- 3s_vs_5z：种子 1、2 的最终 checkpoint，以及对应的初始离线网络（若可加载）；
- 5m_vs_6m：种子 1 的最终 checkpoint，以及对应的初始离线网络。

在相同离线状态和候选联合动作集 \(C_t\) 上，分别按三种打分生成分布：

- 完整打分：\(mathrm{zscore}(Q_{mathrm{tot}}) + 0.5\,mathrm{zscore}(U)\)；
- 只用联合价值：\(mathrm{zscore}(Q_{mathrm{tot}})\)；
- 只用离线价值分歧：\(\mathrm{zscore}(U)\)。

统计量：

- 三种分布两两之间的 KL；
- argmax 与完整打分不同的步数比例；
- 期望改变动作的队员数；
- 落在“两名以上队员同时改动作”候选上的概率质量；
- argmax 落在多队员同时改动作候选上的比例；
- 抽样分布熵、候选集大小的均值与分布；
- \(mathrm{zscore}(Q_{mathrm{tot}})\) 与 \(mathrm{zscore}(U)\) 的相关系数；
- 按候选集大小分桶后的上述统计量。

已有的 3s_vs_5z 种子 1 最终网络结果（60 回合离线数据，13,592 个决策点，候选集平均 4.52 个）：

| 量 | 完整打分 | 只用联合价值 | 只用离线价值分歧 |
|---|---|---|---|
| KL(完整 ‖ 该打分) | — | 0.0645 | 0.4009 |
| KL(只用联合价值 ‖ 只用分歧) | — | 0.6985 | — |
| argmax 与完整打分不同的步数比例 | — | 0.1666 | 0.5406 |
| 期望改变动作的队员数 | 1.185 | 1.136 | 1.460 |
| 两名以上队员同时改动作的概率质量 | 0.170 | 0.128 | 0.387 |
| argmax 落在两名以上同时改动作候选上 | 0.0124 | 0.0000 | 0.4459 |
| 抽样分布的熵 | 0.835 | 0.790 | 0.755 |

这部分回答“行为分布层面 Q 与 U 各占多少”，不直接等于胜率贡献；胜率贡献由第四节的两个单项训练臂给出。

## 三、训练实验的公共设置

所有新训练臂沿用已有联合实验协议：

| 项目 | 取值 |
|---|---|
| 学习算法 | SAGE，`variant: globalkl`，`kl_mode: global`，`reference_mode: teacher` |
| 离线起始 checkpoint | 与对应地图已有联合实验一致 |
| `eps` 调度 | `eps_start=1.0`，`eps_min=0.05`，`eps_decay_steps=100000` |
| 训练预算 | 1,000,000 环境步 |
| 评测 | 每 20,000 步一次，每次 32 局，`eps=0` |
| 其他保护 / 优化设置 | 与 `configs/sage_val_global_joint_3s_vs_5z.yaml`、`configs/sage_val_global_joint_5m_vs_6m.yaml` 相同 |

3s_vs_5z 新臂先在种子 1 上运行；只有当某个关键差值接近评测噪声时再补种子 2。5m_vs_6m 新臂在种子 1 上运行。

## 四、3s_vs_5z：4 个必要训练臂

| 臂 | 每名队员探索范围 | 抽样方式 | 打分 | 配置覆盖 | 回答的问题 |
|---|---|---|---|---|---|
| `indep_top2_3s_vs_5z` | 自己 Q 值最高的 2 个合法动作，排除贪心动作后抽 | 每名队员独立，以 `eps/N` 触发，触发必改变动作 | 无 | `sage.explore_mode=uniform sage.explore_top_k=2 sage.explore_exclude_greedy=true` | 只在自己的 Top-2 内独立探索，能否取得接近 `joint_full` 的效果 |
| `joint_noguide_3s_vs_5z` | Top-2 局部动作的笛卡尔积（共 8 个联合动作） | 触发时在非贪心候选上均匀抽一个联合动作 | 无 | `sage.joint_q_weight=0 sage.joint_unc_beta=0 sage.joint_unc_mode=none` | 联合动作抽样结构本身的贡献 |
| `joint_q_3s_vs_5z` | 同上 | 同上，按 Boltzmann 分布抽 | \(mathrm{zscore}(Q_{mathrm{tot}})\) | `sage.joint_unc_mode=none sage.joint_unc_beta=0` | `Q_tot` 引导的贡献 |
| `joint_u_3s_vs_5z` | 同上 | 同上，按 Boltzmann 分布抽 | \(0.5\,mathrm{zscore}(U)\) | `sage.joint_q_weight=0 sage.joint_unc_beta=0.5 sage.joint_unc_mode=disagree` | 离线价值分歧 `U` 的贡献 |

已有臂（不重跑）：

- `joint_3s_vs_5z`（完整联合 Boltzmann，种子 1、2）；
- `exp3_base_3s_vs_5z`（逐队员独立、全部合法动作上均匀抽，种子 1、2）；
- 不使用旧的 `exp3_base_3s_vs_5z` 作为唯一统计对照时，可在需要探索统计量时用其已有日志；本方案不安排 `uniform_3s_vs_5z` 重跑。

`indep_top2_3s_vs_5z` 采用“触发后排除贪心动作”的抽样，使团队实际偏离频率与 `joint_full` 的 `eps` 对齐。当前 `qmix/policy.py` 的 `explore_top_k=2` 是在 Top-2 中均匀抽（含贪心动作），触发队员以 1/2 概率抽回贪心动作，实际偏离频率约为 `joint_full` 的一半；若按当前行为运行，范围限制与偏离频率两个因素会混在一起。

### 4.1 对照的读法

按同一地图、同一 seed、同一评测序号配对逐点求差，并计算平均差、标准误、t 值和更高 / 更低 / 相等的评测点数：

```text
joint_full − uniform         总提升（已有：+0.2283 / +0.2111）
indep_top2 − uniform         把每名队员的抽样范围限制到自己的 Top-2
joint_full − indep_top2      联合抽样与 Q/U 引导合计超过 Top-2 独立探索的部分
joint_q − joint_noguide      Q_tot 的贡献
joint_u − joint_noguide      U 的贡献
joint_full − joint_q − joint_u + joint_noguide     Q 与 U 的交互
```

若需要按恒等分解检查加和性：

```text
joint_full − uniform
= (indep_top2 − uniform)
+ (joint_noguide − indep_top2)
+ (joint_q − joint_noguide)
+ (joint_u − joint_noguide)
+ (joint_full − joint_q − joint_u + joint_noguide)
```

各差值的解释：

- `indep_top2 − uniform`：范围限制到 Top-2 的贡献；
- `joint_noguide − indep_top2`：从“各队员独立抽”改为“在联合候选集上抽一个联合动作”的贡献；
- `joint_q − joint_noguide`：只用 `Q_tot` 打分的贡献；
- `joint_u − joint_noguide`：只用 `U` 打分的贡献；
- 交互项：两项同时存在时超出单项简单相加的部分。

## 五、5m_vs_6m：1 个根据 3s_vs_5z 结果选定的臂

先在 5m_vs_6m 上完成 2.1 的日志分析和 2.2 的离线分解，再完成第四节 3s_vs_5z 的 4 个新臂。根据 3s_vs_5z 上贡献最大的因子，只在 5m_vs_6m 上运行对应的 1 个种子 1 训练臂：

| 3s_vs_5z 结果 | 5m_vs_6m 运行的臂 | 配置覆盖 |
|---|---|---|
| `joint_q` 或 `joint_u` 贡献最大 | 对应的 `joint_q_5m_vs_6m` 或 `joint_u_5m_vs_6m` | 与第四节对应臂相同，配置底座换成 `configs/sage_val_global_joint_5m_vs_6m.yaml` |
| `indep_top2` 已接近 `joint_full` | `indep_top2_5m_vs_6m` | `sage.explore_mode=uniform sage.explore_top_k=2 sage.explore_exclude_greedy=true` |
| `joint_noguide` 贡献最大 | `joint_noguide_5m_vs_6m` | `sage.joint_q_weight=0 sage.joint_unc_beta=0 sage.joint_unc_mode=none` |

已有 5m_vs_6m 臂（不重跑）：`joint_5m_vs_6m` 与 `uniform_5m_vs_6m`，种子 1。

该臂的读法：

- 对比 5m_vs_6m 上新臂相对 `uniform` 与 `joint_full` 的胜率差；
- 与 3s_vs_5z 上对应臂的胜率差比较，判断该因子在 5m_vs_6m 上是否消失或变号；
- 结合 2.1 的探索统计量和 2.2 的分布分解，解释差异发生在行为分布层还是训练结果层。

可选补充（不属于必要实验）：

- 若需要确认 5m_vs_6m “无收益”不是单种子波动，可将 5m_vs_6m 已有的 `joint_5m_vs_6m` 与 `uniform_5m_vs_6m` 各补种子 2；
- 若需要更强的种子稳健性，可对 3s_vs_5z 中关键差值接近噪声的臂补种子 2。

## 六、运行前需要的最小代码改动

1. `qmix/policy.py`：增加每名队员探索时排除贪心动作的开关（例如 `explore_exclude_greedy`），在 `_sample_explore_action` 中当开关为真且候选数大于 1 时排除贪心动作后均匀抽，直接返回触发必改变的动作。
2. `sage/variants.py`：`_PlainBase` 与 `_variant_learner` 读取 `explore_exclude_greedy`，并把该开关写入探索配置日志。
3. `scripts/verify_joint_explore.py`：补充排除贪心动作后触发必偏离、以及 Top-2 独立探索与 `joint_full` 团队偏离率对齐的检查。
4. `scripts/launch_joint_mechanism_arms.sh`：更新臂定义，使用 `joint_u` 的 `joint_unc_beta=0.5`，增加 `indep_top2` 与 5m_vs_6m 新臂的启动项；不运行旧脚本里未采用的完整臂矩阵。
5. `scripts/measure_joint_score_decomposition.py`：支持指定地图、seed、checkpoint（初始与最终）并输出 2.2 的全部统计量。
6. `scripts/analyze_joint_explore.py`：加入按 `eps` 阶段的分段对照、各臂配对的平均差 / 标准误 / t 值 / 更高更低相等计数，以及 4.1 的差值分解输出。

## 七、统计口径与判定

- 胜率：同一地图、同一 seed、同一评测序号逐点配对求差；报告各臂胜率曲线、预算归一化曲线面积、前 / 后 50 万步均值、指定训练阶段的均值差、标准误、t 值、更高 / 更低 / 相等点数。
- 分布层与结果层分开报告：分布层是固定状态 / 候选集上的 KL、argmax 改变比例、期望改变队员数、多队员改动作概率质量；结果层是训练臂的配对胜率差。两者不一致时，以结果层判断胜率贡献，以分布层解释原因。
- 判定规则：
  - `indep_top2` 接近 `joint_full`：提升主要来自 Top-2 范围限制；`indep_top2` 接近 `uniform`：联合抽样是关键。
  - `joint_noguide` 接近 `joint_full`：提升主要来自联合动作抽样结构；`joint_noguide` 明显低于 `joint_full`：看 `joint_q` 与 `joint_u` 分别恢复多少。
  - `joint_q` 高、`joint_u` 接近 `joint_noguide`：Q 主导；反之 U 主导；交互项绝对值大说明两项贡献不能简单相加。
  - 5m_vs_6m 上新臂差值接近 0 或与 3s_vs_5z 方向不同，结合日志和分布分解判断该因子在 5m_vs_6m 上失效的层面。

## 八、执行顺序与产物

1. **阶段 0（不训练）**：用 `scripts/analyze_joint_explore.py` 重分析现有日志；扩展并运行 `scripts/measure_joint_score_decomposition.py`（3s_vs_5z 种子 1、2，5m_vs_6m 种子 1，初始与最终 checkpoint）。
2. **阶段 1（3s_vs_5z，4 个新臂，种子 1）**：`indep_top2_3s_vs_5z`、`joint_noguide_3s_vs_5z`、`joint_q_3s_vs_5z`、`joint_u_3s_vs_5z`。
3. **阶段 2（5m_vs_6m，1 个自适应臂，种子 1）**：按表选择对应的 `joint_q` / `joint_u` / `indep_top2` / `joint_noguide` 臂。
4. **阶段 3（仅按需）**：对阶段 1 或阶段 2 中接近评测噪声的关键差值补种子 2。

产物：
- 训练日志：`checkpoints/<臂>/seed<种子>/online.jsonl`；
- 启动日志：`logs/joint_mechanism_arms/<臂>_seed<种子>.out` 与 `.rc`；
- 离线分布分解输出：`logs/joint_explore_analysis/joint_score_decomposition.json`（扩展到两图后）；
- 汇总分析：`scripts/analyze_joint_explore.py` 的输出（各臂曲线、配对差、阶段差、分解项）。
