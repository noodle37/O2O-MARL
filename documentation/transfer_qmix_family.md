# Transfer-QMIX 家族：四个「对 Offline Knowledge 不同理解」的选择性迁移方案

## 1. 为什么有四个方案

同一个研究问题——**offline 学到的知识，哪些还值得迁移到 online**——有四种同样合理的回答。四者复杂度相近、研究假设不同，可以互相替换做对比。

| 方案 | Individual Knowledge | Team Knowledge | 选择依据 |
|---|---|---|---|
| **DSKT-QMIX** | Action Ranking | Joint Action Ranking | margin confidence + Boltzmann relevance |
| **DPD-QMIX** | Preference Distribution | Joint Preference Distribution | 归一化熵 + Bhattacharyya 相似度 |
| **CRP-QMIX** | Action Ranking | **Agent Contribution Profile** | role confidence + JS role 相似度 |
| **DAMT-QMIX** | Adaptive Margin | Joint Margin | offline margin + online margin |

四者共同满足：

- CTDE + QMIX；
- 一个 **Frozen Offline QMIX**（teacher）+ 一个 **Trainable Online QMIX**；
- **不引入任何额外可训练网络**；
- 同时处理 Individual Knowledge 和 Team Coordination Knowledge；
- **不迁移 Offline 的绝对 Q-value**，只迁移序关系/分布/间隔；
- 不依赖 PPO / Policy Gradient / Bayesian 模型。

## 2. 共同架构

```
Frozen Offline QMIX  ──►  Offline Knowledge（teacher，只读）
        │
        │  两个非参数化权重：w_i (N 个) 、w_team
        ▼
Trainable Online QMIX ──►  全部动作选择 + 全部梯度更新
        │
        └──►  L = L_TD^on + lambda_I * L_ind + lambda_T * L_team
```

### 2.1 分层与目录

| 层 | 目录 | 内容 |
|---|---|---|
| 共享机械层 | `qmix/candidates.py` | 掩码、argmax、runner-up、反事实联合动作、多 agent 协调扰动、批量 mixer 查询、熵/Bhattacharyya/JS |
| 共享管道层 | `qmix/dual_level.py` | `DualLevelTransferLearner`：两个网络、冻结 teacher 加载、QMIX TD loss、组合梯度步 |
| 算法层 | `dskt/`、`dpd/`、`crp/`、`damt/` | 各自的 `selection.py`（复用权重）+ `transfer.py`（迁移 loss）+ `learner.py` |

**各方案的算法逻辑完全独立**：没有任何一个方案 import 另一个方案的 `selection.py` / `transfer.py`，也没有任何一个方案通过 override 另一个方案的方法来实现自己。共享的只有 `qmix/` 层的纯机械部件和管道层。

这一点是刻意的：如果四个方案共用一段「权重计算」基类，那么改一个方案的权重逻辑就会影响另外三个，对比实验就不再是独立变量。

### 2.2 训练流程（四者一致）

1. **Offline pretraining**：用离线数据训一个 QMIX，得到 `QMIX_off`，之后全程冻结。
2. **Online init**：`QMIX_on <- QMIX_off`，同时复制一份 `QMIX_off` 作为冻结 teacher。
3. **Online interaction**：并行环境采 episode 进 online buffer。
4. **采样离线批次**：从离线数据采 `transfer_batch_size` 条 episode，**不混进 TD batch**。
5. **算权重与 loss**：在这批离线轨迹上算 `w_i`、`w_team` 和两个迁移 loss。
6. **一次梯度更新**：`L_TD^on + lambda_I * L_ind + lambda_T * L_team`，只更新 online QMIX。

**TD loss 完全不看离线 transition。** 离线数据只作为「比较的来源」，不作为 Bellman 监督来源——否则在其他 agent 策略已经变化的旧转移上 bootstrap，会持续把在线团队往一个已经过时的分布里拉。

### 2.3 三个共同约定

1. **合法动作集合**：所有 argmax / margin / ranking / 分布都在该时刻的**合法动作**上计算。非法动作的 Q 值没有意义。
2. **标准化**：跨网络比较 Q 值时先做零均值单位方差标准化（只在合法动作上统计），否则比较结果会被「哪个网络输出更大」主导。
3. **权重 stop-gradient**：复用权重全部 detach，梯度只经由 loss 流向 online 网络。

### 2.4 协调候选窗口

DPD 和 DAMT 的团队候选集里有一类「**多 agent 联合变化**」候选：每个候选让一个旋转窗口内的 agent 同时从 greedy 动作换成 runner-up 动作。

窗口宽度是 `min(N, max(2, ceil(N/2)))`。下限取 2 是必需的：如果窗口只有 1 个 agent，这些候选就退化成单 agent 反事实，团队层等于重复个体层——而 QMIX 的单调 mixing 下，联合动作偏好本就能由个体偏好重构，那样两个 loss 就迁移了同一种知识。家族验证脚本里有一条专门的回归检查覆盖这个性质（N=2/3/5/8 各测一遍）。

N=1 时窗口自然退化为 1，此时团队层与个体层必然重合——单智能体任务本来就没有双层结构。

## 3. 四个方案的算法细节

### 3.1 DSKT-QMIX —— 成对排序

个体层：`w_i = sg[σ(M_i^off/T_c) * π_i^on(a_i^off)]`，`M_i^off` 是 offline Q 的 top1-top2 间隔。

团队层：候选集 `{a^off, a^on} ∪ {单 agent 反事实}`，用 **offline mixer** 算出的反事实 margin 作为 confidence，`w_team = sg[C_team * R_team]`，`R_team` 是各 agent 的 offline greedy 动作在 online 策略下的概率几何平均。

迁移：individual 用 pairwise softplus 排序 loss；team 用 joint action 排序 loss，每个反事实按 `σ(ΔQ_team^off/T_c)` 加权。

详见 [dskt_qmix_migration.md](dskt_qmix_migration.md)。

### 3.2 DPD-QMIX —— 偏好分布蒸馏

个体层：对标准化 Q 做 softmax 得到 `P^off` / `P^on`。

- confidence `C_i = 1 - H(P_i^off)/log|A_i|`（偏好越尖锐越高）
- relevance `R_i = Σ_a √(P_i^off(a) P_i^on(a))`（Bhattacharyya 系数）
- `w_i = sg[C_i * R_i]`

团队层：候选集 `{a^off, a^on, 多 agent 协调候选}`，在候选集上对标准化 `Q_tot` 做 softmax 得到 `P_team^off` / `P_team^on`，同样用熵 + Bhattacharyya 得到 `w_team`。

迁移：两层都是 `KL(P^off || P^on)`。

**与 DSKT 的关键差异**：DSKT 只比较动作对（谁比谁好），DPD 迁移整个偏好分布（多动作空间下信息更完整）。候选集里**必须包含多 agent 联合变化**，否则团队层会和个体层重复。

DPD 实现里的三处具体决定：

1. **熵的归一化按合法动作支撑集算**。`C_i = 1 - H(P_i^off)/log|A_i|` 中的 `|A_i|` 是该状态的**合法动作数**，不是动作空间大小。否则一个在 2 个合法动作上均匀的分布会被读成「有偏好」（因为在全动作空间上看起来很尖），而它其实毫无偏好。团队层同理，`|C|` 取**有效候选数**。
2. **候选集去重是广义的**：不只是 `a^on == a^off`，任何与前面候选重复的联合动作、以及含非法动作的候选都会被剔除（重复项会在 softmax 里占两格，等于偷偷给它双倍概率质量）。`a^off` 始终保留，保证候选集非空。
3. **个体 loss 的归一化按规格字面实现**：对有效时间步求平均、对 agent 求**和**；DSKT 的个体 loss 额外除了 N。所以两者的 `lambda_ind` 不可直接互换数值。

### 3.3 CRP-QMIX —— 贡献角色剖面

个体层：与 DSKT 相同（action ranking）。

团队层换了一个问题：**offline 把团队价值分给了谁？**

对 offline 和 online 分别计算 greedy 联合动作 `a^b`，令 agent `i` 换成自己的 runner-up 动作得到反事实联合动作 `ã_i^b`：

```
d_i^b = Q_tot^b(s, a^b) - Q_tot^b(s, ã_i^b)      # agent i 的反事实贡献
rho_i^b = (d_i^b + eps) / sum_j (d_j^b + eps)     # 归一化贡献剖面
```

QMIX 的 mixer 对每个 agent 的 Q 单调，所以 `d_i^b >= 0` 恒成立，剖面是一个合法的分配。

- role confidence：`C_team = σ( mean_i d_i^off / (T_c * (std_C(Q_tot^off) + eps)) )`
- role similarity：`D_role = D_JS(rho^off, rho^on)`
- `w_team = sg[C_team * exp(-D_role/T_r)]`

迁移：`L_role = E[ w_team * D_JS(rho^off, rho^on) ]`。

**与 DSKT 的关键差异**：DSKT 的团队知识是「哪个联合动作更好」，CRP 的团队知识是「团队价值如何分配给各个 agent」。后者由 mixer 产生，前者在 QMIX 单调性下可以由个体偏好重构——这正是 CRP 要避免的冗余。

**理论边界**：`d_i` 是在其它 agent 动作固定时的局部反事实敏感度，不是完整因果贡献，也不能刻画 agent 间的高阶交互。CRP 更适合角色分工明显的任务。

### 3.4 DAMT-QMIX —— 自适应 margin

个体层：取 offline 的 top1 / top2 动作对 `(a*, a-)`：

```
m_i^off = (Q_i^off(a*) - Q_i^off(a-)) / (std_a(Q_i^off) + eps)
m_i^on  = (Q_i^on(a*)  - Q_i^on(a-))  / (std_a(Q_i^on)  + eps)
w_i = sg[ σ(m_i^off/T_c) * σ(m_i^on/T_r) ]
```

团队层：候选集 `{a^off, a^on, 多 agent 协调候选}`，用候选集内 Q_tot 的标准差归一化：

```
m_T^off = (Q_tot^off(a^off) - max_{其它候选} Q_tot^off) / (std_C(Q_tot^off) + eps)
m_T^on  = 同理，online mixer
w_T = sg[ σ(m_T^off/T_c) * σ(m_T^on/T_r) ]
```

迁移：`L_ind = E[Σ_i w_i softplus((min(m_i^off, m_max) - m_i^on)/T_m)]`，team 同理。

**与 DSKT 的关键差异**：DSKT 迁移排序关系本身；DAMT 迁移排序关系的**置信程度**（间隔大小）。offline 间隔极大时 `m_max` 封顶，避免强行复现夸张的间隔。

**一个必须知道的语义点**：这个 margin 约束是**单边**的。`softplus((target - m_on)/T_m)` 对 `m_on` 的导数恒为负，所以梯度只会把 online margin **往上推**；一旦 `m_on` 超过 target，梯度按 `σ` 指数衰减，但永远不会把 margin 拉回来。换句话说它是一个 hinge：要求 online 的偏好至少和 offline 一样明确，但不惩罚 online 比 offline 更明确。这是规格公式本身的性质，不是实现取舍。

DAMT 实现里的两处具体决定：

1. **退化 agent 排除出 loss**：只有 1 个合法动作的 agent 没有 runner-up，margin 无定义，取中性值 0（读作 confidence 0.5）并被排除在 loss 之外。团队候选里这类 agent 保持自己的动作，因此永远不会提出非法联合动作。
2. **`behav_temp` 未使用**：DAMT 通过 margin 的一致性衡量「online 是否仍认可」，不走 Boltzmann 策略，所以没有 relevance 分布这一项。

## 4. 对比实验协议

四者共用同一套 offline checkpoint、online 初始化、数据集和预算，只换 `learner_type` 和方案配置块。

| 实验 | Individual Transfer | Team Transfer | 回答的问题 |
|---|---|---|---|
| Baseline | 无 | 无 | 纯 online TD 能到多少 |
| Exp 1 | DSKT ranking | DSKT ranking | 成对排序迁移是否有效 |
| Exp 2 | DPD distribution | DPD joint distribution | 完整偏好分布是否优于排序 |
| Exp 3 | DSKT ranking | CRP role profile | **团队协调知识该理解为联合动作偏好还是角色贡献结构** |
| Exp 4 | DAMT margin | DAMT joint margin | 复杂分布建模是否必要 |

Exp 3 最值得做：它直接回答「QMIX mixer 里状态相关的角色贡献信息是否值得单独迁移」。

### 4.1 建议观察的指标

- Online Learning AUC、Final Performance；
- Individual Preference Retention、Joint Action Preference Retention；
- **复用权重随训练时间的变化**：这是双层选择机制最直接的诊断量。
  - `w_ind` 下降而 `w_team` 保持 → 个体技能已过时但协作方式仍有效；
  - `w_team` 先于 `w_ind` 下降 → 团队协作方式先失效。

各方案的权重都有 `dskt/` / `dpd/` / `crp/` / `damt/` 前缀的日志字段，统计会被并入评估行。

### 4.2 快速验证臂

`configs/*_grid_sync_m2.yaml` 是免 SC2 的快速臂（几分钟跑完），四个方案的配置只有 `learner_type` 和方案块不同。

## 5. 配置

每个方案有自己的配置块，键名与方案名一致（`dskt:` / `dpd:` / `crp:` / `damt:`）。公共键：

| 键 | 含义 |
|---|---|
| `lambda_ind` / `lambda_team` | 两层迁移 loss 的权重 |
| `conf_temp` | confidence 的 sigmoid 温度 |
| `behav_temp` | online relevance 的 Boltzmann 温度 |
| `rank_temp` | 排序/蒸馏/margin loss 的温度 |
| `transfer_batch_size` | 每次更新用于迁移 loss 的离线 episode 数（主要开销旋钮） |

方案专有键见各方案的配置文件注释。

## 6. 验证

```bash
python scripts/verify_dskt_transfer.py
python scripts/verify_dpd_transfer.py
python scripts/verify_crp_transfer.py
python scripts/verify_damt_transfer.py
```

每个脚本检查该方案的机制本身：权重的取值范围与梯度、权重对各个分量的响应方向、loss 的方向性与梯度方向、teacher 在训练后不动且不接收梯度、以及迁移 loss 确实把 online 网络推向 offline 的目标。

## 7. 已知限制（四个方案共同）

QMIX 的单调 mixing 不等于能表达任意团队协作知识。这四个方案迁移的都是**QMIX 可表达的**联合决策偏好，而不是任意形式的 agent 交互。若任务存在强非单调协作关系，这是 QMIX 本身的表达瓶颈，不是选择机制的问题——当前实现没有引入额外的 coordination network 去绕开它，先在 QMIX 表达能力范围内验证双层选择是否有效。
