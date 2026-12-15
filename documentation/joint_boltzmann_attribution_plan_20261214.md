# 联合动作 Boltzmann 探索的来源分析：实验方案

日期：2026-12-14

相关文档：`documentation/joint_action_exploration_20261213.md`（探索规则与配置项）、`documentation/experiment_reports/joint_action_exploration_results_20261214.md`（100 万步结果）

数据来源：`checkpoints/joint_3s_vs_5z/seed{1,2}/online.jsonl`、`checkpoints/exp3_base_3s_vs_5z/seed{1,2}/online.jsonl`、`checkpoints/cfcql_online_{3s_vs_5z,6h_vs_8z}/seed1/online.jsonl`

## 一、300 万步预算上正在跑的三个臂

启动脚本 `scripts/launch_joint_boltzmann_3m.sh`，三个臂都在 4 号卡上运行。

| 臂 | 地图 | 种子 | 配置 | 离线底座 | 预算 | 评测间隔 |
|---|---|---|---|---|---|---|
| `joint_3s_vs_5z_3m` | 3s_vs_5z | 1 | `configs/sage_val_global_joint_3s_vs_5z_3m.yaml` | `cfcql_offline_3s_vs_5z/seed1/ovmse_paper_seed1_best.pt` | 3,000,000 | 10,000 |
| `joint_6h_vs_8z` | 6h_vs_8z | 1 | `configs/sage_val_global_joint_6h_vs_8z.yaml` | `cfcql_offline_6h_vs_8z/seed1/ovmse_paper_seed1_best.pt` | 3,000,000 | 10,000 |

6h_vs_8z 的臂在 2026-12-14 启动后于 142,097 步（15 个评测点）停止，中间数据在 `checkpoints/joint_6h_vs_8z/seed1/online.jsonl`，配置在 `configs/sage_val_global_joint_6h_vs_8z.yaml`；该臂与 3s_vs_5z 的臂原先同在 4 号卡上，每条臂的训练速率因此从 144 步/秒降到 83 步/秒。

配置与 100 万步的 `configs/sage_val_global_joint_3s_vs_5z.yaml` 相同，只改预算、评测间隔和输出路径；6h_vs_8z 的臂以 `configs/sage_val_global_6h_vs_8z.yaml` 为底座，只把探索规则换成联合 Boltzmann。

评测间隔取 10,000，与 OVMSE 在线臂一致，两条曲线共用评测点。

日志：`logs/joint_boltzmann_3m/<臂>_seed<种子>.out`、`logs/joint_boltzmann_3m/master.log`；训练日志 `checkpoints/<臂>/seed<种子>/online.jsonl`。

## 二、三个待回答的问题

1. 3s_vs_5z 上 100 万步预算的胜率差（种子 1 为 +0.2283、种子 2 为 +0.2111）由哪一项产生。
2. 每名队员只在自己的前 2 个动作里独立探索时，是否出现量级相近的胜率差。
3. 联合价值 `Q_tot` 与离线价值分歧 `U` 各自贡献多少。

## 三、不需要训练就能算的部分

### 3.1 抽样分布的分解（已算）

`scripts/measure_joint_score_decomposition.py` 在离线数据的状态上，用 100 万步联合臂的最终网络，对同一组候选联合动作分别按三种打分抽样：只用 `zscore(Q_tot)`、只用 `zscore(U)`、`zscore(Q_tot)+0.5 zscore(U)`，再比较三者诱导的分布。

统计量：两个分布之间的 KL、argmax 改变的步数比例、期望改变动作的队员数、落在"两名以上队员同时改动作"的候选上的概率质量。

3s_vs_5z、种子 1 的最终 checkpoint、60 回合离线数据、13,592 个决策点、候选集平均 4.52 个：

| 量 | 完整打分 | 只用联合价值 | 只用离线价值分歧 |
|---|---|---|---|
| `KL(完整 ‖ 只用联合价值)` | — | 0.0645 | — |
| `KL(完整 ‖ 只用分歧)` | — | — | 0.4009 |
| `KL(只用联合价值 ‖ 只用分歧)` | — | — | 0.6985 |
| argmax 与完整打分不同的步数比例 | — | 0.1666 | 0.5406 |
| 期望改变动作的队员数 | 1.185 | 1.136 | 1.460 |
| 两名以上队员同时改动作的概率质量 | 0.170 | 0.128 | 0.387 |
| argmax 落在两名以上同时改动作的候选上 | 0.0124 | 0.0000 | 0.4459 |
| 抽样分布的熵 | 0.835 | 0.790 | 0.755 |

种子 2、300 回合的同一测量在后台运行，输出 `logs/joint_explore_analysis/score_decomposition_both_seeds.log`。

### 3.2 策略层面已有的量（已算）

四臂取自已有的 100 万步日志。每格为"前 20 万步均值 / 后 20 万步均值"。

| 量 | 联合臂 s1 | 联合臂 s2 | 逐队员 s1 | 逐队员 s2 |
|---|---|---|---|---|
| `evaluation/joint_action_match_rate` | 0.7035 / 0.4433 | 0.7061 / 0.4571 | 0.6568 / 0.5571 | 0.6791 / 0.5849 |
| `evaluation/greedy_action_disagree_rate` | 0.1198 / 0.2501 | 0.1185 / 0.2403 | 0.1477 / 0.1864 | 0.1390 / 0.1772 |
| `evaluation/mean_q_tot` | 8.6756 / 8.7611 | 8.3825 / 8.6047 | 6.4544 / 7.0700 | 5.7876 / 6.2656 |
| `evaluation/q_kendall_tau` | 0.4834 / 0.7787 | 0.4761 / 0.7927 | 0.4146 / 0.6798 | 0.4194 / 0.6452 |

口径：`joint_action_match_rate` 是评测步上全体队员同时执行离线教师贪心动作的比例；`greedy_action_disagree_rate` 是逐队员与离线教师贪心动作不一致的比例；`q_kendall_tau` 是联合价值排序与回合回报排序的秩相关。

## 四、需要训练才能算的部分

地图 3s_vs_5z，预算 1,000,000，种子 1、2，评测间隔 20,000，每次 32 局评测；离线底座、`global KL` 保护、`epsilon` 调度、评测协议与已有两条臂相同。每条臂只改下表一列。

| 臂 | 每名队员抽动作的范围 | 抽样方式 | 抽样时看的分数 | 已有还是新增 |
|---|---|---|---|---|
| `uniform_3s_vs_5z` | 全部合法动作 | 每名队员各自独立，概率 `epsilon/N` | 不看 | 新增（重跑，为的是让逐队员规则也记录与其它臂相同的统计量） |
| `indep_top2_3s_vs_5z` | 只有自己 Q 值最高的 2 个合法动作 | 每名队员各自独立，概率 `epsilon/N` | 不看 | 新增 |
| `joint_noguide_3s_vs_5z` | 前 2 个动作的组合，共 (2^N) 个联合动作 | 在组合上抽一个联合动作 | 不看，在组合上均匀抽 | 新增 |
| `joint_q_3s_vs_5z` | 同上 | 同上 | 只看联合价值 `Q_tot` | 新增 |
| `joint_u_3s_vs_5z` | 同上 | 同上 | 只看在线与离线参考的分歧 `U` | 新增 |
| `joint_3s_vs_5z` | 同上 | 同上 | 联合价值加分歧，权重 0.5 | 已有 |
| `exp3_base_3s_vs_5z` | 全部合法动作 | 每名队员各自独立，概率 `epsilon/N` | 不看 | 已有 |

两条已有臂与新臂之间的差别，逐条只差一处：

- `uniform_3s_vs_5z` 与 `exp3_base_3s_vs_5z` 规则相同，差别只在是否记录新的统计量。
- `indep_top2_3s_vs_5z` 与 `uniform_3s_vs_5z` 规则只差抽动作的范围：前者只在自己的前 2 个动作里抽，后者抽全部合法动作；两者的偏离概率都是每名队员 `epsilon/N`。
- `joint_noguide_3s_vs_5z` 与 `indep_top2_3s_vs_5z` 规则只差抽样方式：前者抽的是一个联合动作，后者是每名队员各抽各的。
- `joint_q_3s_vs_5z` 与 `joint_noguide_3s_vs_5z` 规则只差打分：前者按联合价值，后者不按任何分数。
- `joint_u_3s_vs_5z` 与 `joint_noguide_3s_vs_5z` 规则只差打分：前者按离线价值分歧。

各对比读出的量（同一 seed、同一评测序号逐点求差后的平均差）：

| 对比 | 读出的量 |
|---|---|
| `indep_top2_3s_vs_5z` − `uniform_3s_vs_5z` | 把抽动作的范围限制到前 2 名的贡献 |
| `joint_noguide_3s_vs_5z` − `indep_top2_3s_vs_5z` | 从各自独立抽改成抽一个联合动作的贡献 |
| `joint_q_3s_vs_5z` − `joint_noguide_3s_vs_5z` | 联合价值的贡献 |
| `joint_u_3s_vs_5z` − `joint_noguide_3s_vs_5z` | 离线价值分歧的贡献 |
| 上面两项之和与 `joint_3s_vs_5z` − `joint_noguide_3s_vs_5z` 的差 | 两项贡献是否可加 |
| `joint_3s_vs_5z` − `uniform_3s_vs_5z` | 全部规则差异的合计，与已报告的 +0.2283 / +0.2111 对照 |

实现：`qmix/joint_explore.py` 增加 `joint_q_weight`（联合价值项的权重；取 0 表示分数只用分歧项，取 0 且 `joint_unc_beta=0` 时在候选集上均匀抽）；`qmix/policy.py` 增加 `explore_top_k`（把每名队员抽样范围限制在自己 Q 值最高的 k 个合法动作，0 表示全部合法动作）；`sage/variants.py` 读取这两个键。机制检查在 `scripts/verify_joint_explore.py` 里，已通过。

启动脚本 `scripts/launch_joint_mechanism_arms.sh`，当前未启动。

## 五、300 万步预算上的对照曲线

| 地图 | 对照臂 | 覆盖步数 | 说明 |
|---|---|---|---|
| 3s_vs_5z | `cfcql_online_3s_vs_5z/seed1`（OVMSE 在线） | 2,993,208 | 不同算法族，预算与评测间隔相同 |
| 6h_vs_8z | `cfcql_online_6h_vs_8z/seed1`（OVMSE 在线） | 1,066,688 | 该次运行以 rc=143 结束，覆盖到 1,066,688 步 |
| 6h_vs_8z | `sage_val_prior_mix_6h_vs_8z/seed1`（SAGE + 先验混合） | 3,000,226 | 同族、同预算、同评测间隔；最后一点胜率 0.6875，最好值 0.9375 出现在 2,907,826 |

## 六、统计口径

- 同一地图、同一 seed、同一评测序号下逐点求差；报告平均差、标准误、`t` 值与"更高 / 更低 / 相等"的计数。
- 预算归一化胜率曲线面积：胜率对 env steps 梯形积分后除以曲线跨度，同一比较内各臂截断到相同评测点数。
- 前半段与后半段的平均胜率，区间取该臂预算的一半。
- 探索统计量按记录窗口取均值：触发率、偏离率、每步改变动作的队员数、候选集大小、抽样分布的熵、不确定性项均值、联合价值离散度。
- 每条臂的配对差在同一 seed 内逐点计算。

## 七、耗时

- 100 万步的 3s_vs_5z 单臂在 4 号卡上与另外 3 个臂并行时耗时约 10 小时（2026-12-13 的记录）。
- 300 万步的三个臂已在 4 号卡上启动，2026-12-14 15:45 的速度为每臂约 25 步/秒，对应约 34 小时（3s_vs_5z）与 29 小时（6h_vs_8z）。
- 机器当前负载 454（256 核），其余任务来自其他用户。

## 八、产物

| 内容 | 位置 |
|---|---|
| 300 万步三臂的启动脚本 | `scripts/launch_joint_boltzmann_3m.sh` |
| 300 万步三臂的配置 | `configs/sage_val_global_joint_3s_vs_5z_3m.yaml`、`configs/sage_val_global_joint_6h_vs_8z.yaml` |
| 抽样分布分解测量 | `scripts/measure_joint_score_decomposition.py`，输出 `logs/joint_explore_analysis/joint_score_decomposition.json` |
| 机制检查 | `scripts/verify_joint_explore.py` |
| 第四节各臂的启动脚本 | `scripts/launch_joint_mechanism_arms.sh`（未启动，等待方案确认） |
| 汇总 | `scripts/analyze_joint_explore.py`，按臂扩充后使用 |
