# Controlled Beacon (`grid_sync`): 受控环境下量化 M 的影响

## 1. 这套实验要回答的问题

已有的讨论里，"Offline MARL 覆盖率低" 和 "MARL 非平稳性" 都是**定性**说法：没有数字，
也没有把"多智能体"这个因子单独拿出来看过。本文档说明一套**受控实验**，把
**M = 共同决策的智能体数量**变成唯一自变量，量化它对离线到在线（O2O）流程的影响。

设计目标有三个：

1. **M 是唯一变量。** 任务、网格、episode 上限、离线数据条数、行为策略、网络、预算
   在所有 M 下逐字相同。
2. **M=1 就是单智能体 O2O RL 对照**，而且走的是同一套代码路径（同一个 QMIX+CQL learner、
   同一个在线流程、同一个 checkpoint 传递逻辑），不是另写一套基线。
3. **可直观解释。** 任务是一个"每个智能体回到自己的格子，且必须同时到达"的协作任务，
   一眼能看懂联合性从哪来。

## 2. 环境

实现：`envs/custom/grid_sync/grid_sync.py`（纯 numpy，无外部模拟器），
工厂入口 `envs/grid_sync.py`，`envs.get_environment(source="local", env_name="grid_sync",
scenario="m4")`。

| 项目 | 取值 |
|---|---|
| 网格 | 11 x 11，无障碍 |
| 智能体数 | M（场景字符串 `m1` / `m2` / `m4` / `m8`；可选 `g11` 改网格、`l60` 改步数上限） |
| 动作 | 5 个离散动作（上/下/左/右/停），越界视为不动 |
| 观测 | 11 维：自身位置、目标位置、相对位移、距离、是否到位、全队到位比例、最近队友距离、时间 |
| 全局 state | 4M+2 维：所有智能体位置与目标、到位比例、时间 |
| episode 上限 | 60 步 |

**奖励**（每个智能体一份，训练代码取均值得团队奖励，与 OG-MARL vault 口径一致）：

```
r_i = 0.5 * (0.99 * phi_i(s') - phi_i(s))  -  0.01  +  1.0 * [所有智能体同时到位]
phi_i(s) = -dist_i / max_dist
```

* 第一项是 **potential-based shaping**（Ng et al. 1999）：不改变最优策略，只提供稠密梯度，
  保证任意 M 下从零开始也能学会"靠近目标"。
* 第二项是时间代价。
* 第三项是**联合事件奖励**：只有所有智能体在同一时刻站在各自目标上才发放，
  这是唯一真正联合的目标。M=1 时它退化为"到达目标"，即普通单智能体 RL。

## 3. 离线数据

`scripts/gen_grid_sync_offline.py` 用脚本化行为策略生成：

* 每个智能体沿曼哈顿最短路走向自己的目标；两个轴的顺序随机；
* 以 `--deviation`（默认 0.25）的概率改为随机动作；
* 到达目标后原地等待（不再偏离）。

**技能对齐**是这套实验成立的前提，生成器会把对齐指标写进
`data/grid_sync/offline_stats.json`：

| M | 初始距离/智能体 | 到达率 | 到达步数 | 到位后停留比例 | 出现 sync 的 episode 比例 |
|---|---|---|---|---|---|
| 1 | 7.33 | 1.000 | 9.20 | 0.000 | 1.000 |
| 2 | 7.32 | 1.000 | 9.10 | 0.224 | 1.000 |
| 4 | 7.22 | 1.000 | 9.08 | 0.368 | 1.000 |
| 8 | 7.37 | 1.000 | 9.30 | 0.451 | 1.000 |

即：**单体能力在所有 M 下相同**（初始距离、到达率、到达步数一致；"到位后停留比例"随 M 上升
是因为 episode 要等最后一个智能体才结束，所以早到的智能体多待了几步），
变的只有联合结果。

最后一列是用来**排除替代解释**的：联合奖励在所有 M 下都出现在 100% 的 episode 里
（每个 episode 恰好一次 sync 事件），所以"先验随 M 变差是因为联合奖励变稀有了"不成立——
变的是**达成这个奖励需要哪一组联合动作**，而这正是联合覆盖率在量的东西。

离线 episode 数固定为 1024（M 间不变）。episode 长度随 M 变长（团队完成时刻 = 最后一个智能体
到达时刻），所以 transition 数从 10.4k（M=1）涨到 19.7k（M=8）——这只会**帮**大 M 的臂，
覆盖率结论因此是保守的。

## 4. 三个臂

| 臂 | 命令 | 说明 |
|---|---|---|
| 离线预训练 | `phase=offline` | QMIX + CFCQL（`raw_cql=false`, `cql_weight=1.0`） |
| O2O | `phase=online transfer.mode=ovmse` | 从离线 checkpoint 出发 + OVM 价值记忆 + 10% 离线数据混合 |
| scratch 对照 | `phase=online transfer.mode=scratch transfer.load_offline_nets=false` | 同预算、同网络、同 epsilon 调度，随机初始化 |

scratch 臂完全没有离线信息：不加载离线权重（`load_offline_nets=false`）、不启用 OVM、
在线 batch 里不混离线数据（`mixing_ratio=0.0`）。

**预算按梯度更新数计**（`count_updates: true`），所有 M 完全一致：

* 离线 `t_max=1500` 更新，`test_interval=150`
* 在线 `t_max=60` 更新，`test_interval=20`（另有一组长预算离线实验：M=1/2 跑 8000 次更新、
  M=4/8 跑 6000 次更新，见报告第 3 节结论 3 的预算表）

用更新数而不是 env step 是必须的：episode 长度随 M 增长（10 -> 19 步），
按 env step 计预算会让大 M 臂在同样的交互量下拿到不同数量的梯度步。

> `count_updates` 在在线阶段原本只对 MACFlow 生效，`training/online.py` 里补上了
> QMIX 分支的计数（见该文件 `count_updates` 注释）。

### 4.1 在线阶段的探索协议：两个版本

在线预算是 60 次更新，而离线先验本身要 250 次更新（M=1）才立得住，
所以在线阶段**没有空间做真正的探索**。探索率必须随预算一起缩放，否则在线阶段一开始
就会用随机动作污染刚加载的先验。

| 版本 | ε | 顺序探索 | 目录 | 说明 |
|---|---|---|---|---|
| `flat`（主面板） | `eps_start = eps_min = 0.05` | 是 | `online_o2o_flat` / `online_scratch_flat` | 仓库 OVMSE 的 ε 衰减覆盖其在线阶段的 0.4%，等比缩放到 60 次更新后不足一次更新，因此短预算下全程用 ε_min |
| `ramp`（敏感性检查） | `eps: 1.0 -> 0.05`，40 次更新内 | 否 | `online_o2o` / `online_scratch` | 把随机探索直接接在离线先验后面 |

两个版本由两个 launcher 产生（`scripts/launch_grid_sync_m_sweep.sh` 与
`scripts/launch_grid_sync_m_sweep_flat.sh`），除 ε 与顺序探索外完全相同，
用来确认结论不依赖于这个协议选择（报告 2.7 节）。

仓库 OVMSE 的线上配置 `configs/ovmse_6h_vs_8z_medium.yaml` 明确要求
`sequential_explore: true`（论文的 Sequential Exploration：每步至多一个智能体探索，
其余贪心）；代码默认是 false，即独立的 ε/N 探索，也就是论文里的 "SE alone" 消融。
本实验的 `flat` 版本按 OVMSE 主线开启它。

## 5. 附加测量

* `scripts/measure_joint_coverage.py`：在 OG-MARL 的 SMAC vault（`2s3z` / `5m_vs_6m` /
  `6h_vs_8z`，Medium）上量**联合动作覆盖率**，并且用"同一批 episode 的前 k 个智能体"
  构造嵌套子集曲线——episode、状态、行为策略完全不变，只有 k 在变，因此任务难度不参与混淆。
* `scripts/diagnose_grid_sync_offline.py`：回放离线 checkpoint 的贪心策略，分别记录
  "到目标的平均距离"和"同时在家的智能体比例"，用来区分**没学会靠近**与
  **学会了靠近但学不会联合完成**。
* `scripts/probe_q_surface.py`：直接读离线 checkpoint，比较**数据里的联合动作**与
  **随机联合动作**的 `Q_tot`。它回答的是：冻结的离线 Q 在数据流形之外有没有标定？
  这是 OVM 目标 `max(冻结离线 Q, TD 目标)` 的前提。
* `scripts/plot_grid_sync_task.py`：画出任务本身（M=1/2/4/8 各一格），供报告开头使用。
* `scripts/analyze_grid_sync_m.py`：汇总三臂曲线、出图、写报告。

## 6. 运行

```bash
# 1. 生成离线数据（每个 M 一份，参数一致）
python scripts/gen_grid_sync_offline.py --n-agents 1 2 4 8 --episodes 1024 --deviation 0.25

# 2. 主实验（GPU 1，nohup）：离线预训练 + 两个在线协议
nohup bash scripts/launch_grid_sync_m_sweep.sh > logs/grid_sync_m/master.log 2>&1 &
nohup bash scripts/launch_grid_sync_m_sweep_flat.sh > logs/grid_sync_m/master_flat.log 2>&1 &

# 3. 真实 SMAC 数据的覆盖率测量
python scripts/measure_joint_coverage.py --sources smac grid

# 4. 离线先验的机制诊断
python scripts/diagnose_grid_sync_offline.py --agents 1 2 4 8 --seeds 1

# 5. 离线 Q 在联合动作流形之外的标定
python scripts/probe_q_surface.py --agents 1 2 4 8 --seeds 1 --device cpu

# 6. 汇总与出图
python scripts/analyze_grid_sync_m.py
```

产物：`logs/grid_sync_m/analysis.json`、`logs/grid_sync_m/figures/*.png`、
`logs/grid_sync_m/q_surface.json`、
`documentation/experiment_reports/m_scaling_o2o_marl.md`。
