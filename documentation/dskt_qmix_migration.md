# DSKT-QMIX 实现说明（Dual-level Selective Knowledge Transfer QMIX）

## 1. 核心思想

一句话：**根据 Offline Knowledge 对当前 Online Policy 的适用程度，分别选择性地迁移 Individual Action Preference 和 Team Coordination Preference。**

整个算法只有两个网络、两个非参数化权重、两个相对偏好迁移 loss：

```
L = L_TD^on + lambda_I * L_ind + lambda_T * L_team
```

不引入任何新的可训练网络：没有 selector network，没有额外 critic，没有 gate 参数，没有 ensemble。

| 组件 | 角色 | 是否训练 |
|---|---|---|
| Frozen Offline QMIX | Knowledge Teacher，提供 offline 偏好 | 冻结 |
| Trainable Online QMIX | 在线学习主体，负责全部动作选择 | 训练 |
| `w_i`（N 个） | Individual Knowledge 复用权重 | 非参数化 |
| `w_team` | Team Coordination 复用权重 | 非参数化 |

## 2. 代码位置

| 文件 | 内容 |
|---|---|
| `dskt/selection.py` | 双层选择权重 `w_i` / `w_team` |
| `dskt/transfer.py` | 两个 Relative Preference Transfer Loss |
| `dskt/candidates.py` | 团队级候选联合动作集与 mixer 查询 |
| `dskt/learner.py` | `DSKTLearner`：冻结 teacher + 在线可训练 QMIX |
| `training/factory.py` | `learner_type: dskt` 分支 |
| `training/online.py` | 在线阶段接线：teacher 加载、离线批次采样、训练分支 |
| `ovmse/transfer.py` | 新增 `dskt` transfer mode（不改权重） |
| `scripts/verify_dskt_transfer.py` | 数值验证脚本 |

## 3. 双层知识选择

两层权重用同一套配方：**offline confidence × online relevance**，乘积后 stop-gradient。

### 3.1 Individual 层

```
a_i^off     = argmax_a Q_i^off(tau_i, a)
M_i^off     = Q_i^off(tau_i, a_i^off) - max_{a != a_i^off} Q_i^off(tau_i, a)
C_i         = sigmoid(M_i^off / T_c)
pi_i^on     = softmax(Q_i^on(tau_i, .) / T_b)          # 只在合法动作上
R_i         = pi_i^on(a_i^off | tau_i)
w_i         = sg[C_i * R_i]
```

- `C_i` 是 offline 偏好本身是否**明确**。margin 大 = teacher 当时有清晰判断；margin 小 = 当时是随意的，迁移它等于迁移噪声。
- `R_i` 是 live policy 是否**仍然认可**这个动作。在线策略走开后 `R_i` 下降，offline 知识被自动释放。

只有 1 个合法动作时没有偏好可迁移，margin 定义为 0（confidence = 0.5，中性）。

### 3.2 Team 层

`w_i` 只看单个 agent 的动作偏好，无法表达"三个 agent 各自的偏好单独看都不错，但组合已经不合理"。所以团队层单独用 mixer 判定：

```
M_team^off = (1/N) sum_i [ Q_tot^off(s, a^off) - max_{a != a_i^off} Q_tot^off(s, a~^(i,a_i)) ]
C_team     = sigmoid(M_team^off / T_c)
R_team     = ( prod_i pi_i^on(a_i^off | tau_i) )^(1/N)
w_team     = sg[C_team * R_team]
```

其中 `a~^(i,a_i) = (a^off_{-i}, a_i)` 是单 agent 反事实联合动作。`M_team^off` 度量的是**离线团队价值对单 agent 偏离有多敏感**：敏感说明离线联合行为编码了一个稳健的协作偏好，不敏感说明团队层面本来就没有多少协作知识可保留。

`R_team` 用 agent-wise 因子分解的联合概率几何平均作为近似（在 IGM 假设下成立）。

**两层权重不是同一个量**：可以把 mixer 做成对动作不敏感（团队 margin 恒为 0）而个体 margin 依然很大，此时 `w_team ≈ 0.5·R_team` 而 `w_i ≈ 1`。验证脚本里有这条检查。

## 4. 两个 Relative Preference Transfer Loss

两个 loss 都**只迁移序关系，不迁移绝对 Q 值**。

### 4.1 Individual

```
DeltaQ_on(a) = Q_i^on(tau_i, a_i^off) - Q_i^on(tau_i, a)
L_ind = E[ sum_i w_i * (1/|A_i|) sum_{a != a_i^off} softplus(-DeltaQ_on(a) / T_r) ]
```

`w_i` 低时，agent 的动作偏好可以被在线学习自由改写。

可选细化（`dskt.ind_gap_weighted: true`，默认关闭）：给每个比较项再乘一个 teacher 自身的置信度 `sigmoid(DeltaQ_off / T_c)`，即 teacher 自己都不确定的比较贡献更小。关闭时就是设计文档的原始形式。

### 4.2 Team

候选集 `C(s) = {a^off, a^on} ∪ {a~^(i,a_i)}`，规模 `O(sum_i |A_i|)`，不需要枚举联合动作空间。

```
DeltaQ_team^off(a~) = Q_tot^off(s, a^off) - Q_tot^off(s, a~)
DeltaQ_team^on(a~)  = Q_tot^on(s, a^off) - Q_tot^on(s, a~)
c(a~)               = sigmoid(DeltaQ_team^off(a~) / T_c)
L_team = E[ w_team * (1/(|C|-1)) sum_{a~ != a^off} c(a~) * softplus(-DeltaQ_team^on(a~) / T_r) ]
```

这里的 offline 侧比较（`c(a~)`）是**用离线 mixer 算出来的**：正是它让这个 loss 成为"离线团队偏好的迁移"，而不是第二个 TD 项。

两个实现细节：

- `a^on` 恰好等于 `a^off` 时该项被丢弃。此时 `DeltaQ_team^on = 0`，`softplus(0) = 0.693` 会变成一个无意义的常数惩罚。
- 若某个反事实联合动作恰好等于 `a^on`，它也从候选集里去掉，避免 `a^on` 被重复计一次。

## 5. 训练流程

1. **Offline pretraining**：用离线数据训一个 QMIX，得到 `QMIX_off`，之后全程冻结。
2. **Online init**：`QMIX_on <- QMIX_off`，同时把 `QMIX_off` 复制一份作为冻结 teacher。
3. **Online interaction**：并行环境采 episode 进 online buffer。
4. **采样离线批次**：从离线数据里采 `dskt.transfer_batch_size` 条 episode，**不混进 TD batch**。
5. **算权重与 loss**：在这批离线轨迹上算 `w_i`、`w_team` 和两个迁移 loss。
6. **一次梯度更新**：`L_TD^on + lambda_I * L_ind + lambda_T * L_team`，只更新 online QMIX。

**TD loss 完全不看离线 transition**。离线数据只作为"比较的来源"，不作为 Bellman 监督来源——否则在其他 agent 策略已经变化的旧转移上做 bootstrap，会持续把在线团队往一个已经过时的分布里拉。这是本实现相对 OVMSE 的一个重要简化。

## 6. 配置

```yaml
learner_type: dskt

dskt:
  lambda_ind: 1.0          # L_ind 权重
  lambda_team: 1.0         # L_team 权重
  conf_temp: 1.0           # T_c：offline confidence 的 sigmoid 温度
  behav_temp: 1.0          # T_b：online relevance 的 Boltzmann 温度
  rank_temp: 1.0           # T_r：ranking softplus 的温度
  transfer_batch_size: 16  # 每次更新用于迁移 loss 的离线 episode 数
  ind_gap_weighted: false  # individual loss 是否按 teacher 置信度加权

transfer:
  mode: dskt               # 载入离线权重 + 冻结 teacher，不改权重
  load_offline_nets: true
```

`transfer_batch_size` 是主要的开销旋钮：团队项每步要混 `O(sum_i |A_i|)` 个候选联合动作，batch 越大越贵。

## 7. 运行

```bash
# 离线：产出 teacher
python train.py --config configs/dskt_grid_sync_m2.yaml phase=offline

# 在线：载入 teacher 并做选择性迁移
python train.py --config configs/dskt_grid_sync_m2.yaml phase=online

# 5m_vs_6m 版本同理
python train.py --config configs/dskt_5m_vs_6m.yaml phase=offline
python train.py --config configs/dskt_5m_vs_6m.yaml phase=online
```

`configs/dskt_grid_sync_m2.yaml` 是免 SC2 的快速验证臂；`configs/dskt_5m_vs_6m.yaml` 是正式配置。

**保守 teacher**：本配置的离线阶段训的是 plain QMIX。如果想要更稳的 teacher，用 `learner_type=ovmse_paper` 跑离线阶段，再把 `checkpoint_path` 指过去即可，在线阶段不变。

## 8. 训练日志

在线阶段每个 step 会写这些量（`dskt/` 前缀，会被 `train_stats` 聚合）：

| 字段 | 含义 |
|---|---|
| `dskt/loss_ind` | individual 迁移 loss |
| `dskt/loss_team` | team 迁移 loss |
| `dskt/w_ind_mean` / `dskt/w_team_mean` | 两层复用权重的均值 |
| `dskt/conf_ind_mean` / `dskt/conf_team_mean` | confidence 分量 |
| `dskt/relev_ind_mean` / `dskt/relev_team_mean` | relevance 分量 |
| `dskt/margin_ind_mean` / `dskt/margin_team_mean` | 原始 margin |
| `dskt/action_agreement` | online greedy 联合动作与 offline greedy 的一致率 |

权重随训练时间的变化是这套机制最直接的诊断量：`w_ind` 下降而 `w_team` 保持，是"个体技能已过时但协作方式仍有效"的预期形态。

## 9. 实现取舍（与设计文档的对应关系）

设计文档给出的是数学定义，实现时需要落到具体约定。以下几点是实现侧的决定，列出来以免和原文产生歧义：

1. **合法动作集合**：所有 argmax / margin / ranking 都在**该时刻的合法动作**上计算，不用全动作空间。非法动作的 Q 值没有意义。
2. **Team 层的 relevance**：`R_team` 用 agent-wise 因子分解的几何平均（原文写法），不是精确联合概率——精确联合概率需要联合动作的 Boltzmann 分布，代价是 `|A|^N`。
3. **`a^on` 候选**：原文的 `C(s)` 含 `a^on`，但未说明它与反事实候选重复时怎么处理。本实现做了去重，并丢弃 `a^on == a^off` 的平凡情形。
4. **Individual loss 默认不按 teacher margin 加权**：原文的 `L_ind` 公式里 `DeltaQ_off` 只用于定义 pivot，没有出现在 loss 里。本实现默认严格照此实现，把 margin 加权做成 `ind_gap_weighted` 开关。
5. **TD target 用 TD(lambda)**：仓库其它 learner 统一用 `build_td_lambda_targets`，DSKT 沿用同一套 target 构造（`td_lambda` 可配），而不是一步 TD。
6. **迁移 loss 的归一化**：`L_ind` 对 agent 求和、对 batch 步求均值；`L_team` 每个状态用该状态实际候选数归一化（因为合法动作数随状态变化）。

## 10. 验证

```bash
python scripts/verify_dskt_transfer.py
```

覆盖 22 项检查：

- 两个选择权重是**不同量**：mixer 不敏感时团队 margin 为 0 而个体 margin 依然很大；
- 权重有界、在 `[0,1]`、无梯度，并且对 confidence / relevance 两个分量按预期方向反应；
- individual loss 在 offline 序关系已成立时更小，梯度把 pivot 推高、把其它动作推低，且**对 online Q 的常数平移不变**（证明迁移的是序而不是值）；
- team loss 有限、非负、候选集非空，`a^on == a^off` 时被正确丢弃，梯度能到达 online agent 网络；
- 真实 learner 上跑一步后：**teacher 参数一动不动**、teacher 不接收梯度；
- 连续几步迁移之后，online 的排序确实朝 offline 排序移动。

## 11. 已知限制

QMIX 的单调 mixing 不等于能表达任意团队协作知识。本实现迁移的是**QMIX 可表达的**联合决策偏好，而不是任意形式的 agent 交互。若任务存在强非单调协作关系，这是 QMIX 本身的表达瓶颈，而不是选择机制的问题——当前实现没有引入额外的 coordination network 去绕开它，先在 QMIX 表达能力范围内验证双层选择是否有效。
