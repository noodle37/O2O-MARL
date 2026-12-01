# DARE：样本级约束松弛迁移到 O2O MARL

> 原文：*From Static Constraints to Dynamic Adaptation: Sample-Level Constraint Relaxation for Offline-to-Online Reinforcement Learning*（arXiv:2511.03828）。方法名为 **DARE**（Dynamic Alignment for RElaxation）。
> 本文档说明怎样把原文的、面向**连续动作单智能体**的 DARE，接到本仓库的**离散多智能体** QMIX O2O 流程里。迁移后的方法在本仓库中沿用同名 **DARE**。
>
> 代码包 `dare/`、配置 `configs/dare_*.yaml`、日志前缀 `dare/*`、启动脚本 `scripts/launch_dare_o2o.sh`、数值校验 `scripts/verify_dare_exchange.py`、结果汇总 `scripts/analyze_dare_o2o.py`。
>
> 标注 **[迁移设计]** 的条目是原文没有、为了离散多智能体场景补上的决定；标注 **[原文缺口]** 的条目是校验原文定理时发现的、原文本身不严谨之处。

## 0. 一句话定义

DARE 认为：在线微调时，"这个样本该保留多少保守约束"不该由**数据来自哪里**决定，而该由**它像不像离线行为**决定。做法是

1. 用离线数据训一个行为参考模型 \(\pi_b\)；
2. 对每个样本算行为偏离 \(d(s,a)\)；
3. 用两个类的 \(d\) 分布（离线类 / 在线类）算出贝叶斯最优后验与两个阈值；
4. 按后验把**在线类里那些看起来像离线的样本**和**离线类里那些看起来像在线的样本**对调；
5. 对调之后，保留保守约束的一侧装的是"行为上像离线"的样本，被松弛的一侧装的是"行为上像在线"的样本。

原文在 D4RL MuJoCo/AntMaze 上把 DARE 接到 Cal-QL（DARE-C）和 IQL（DARE-I）上，报告比 Cal-QL/IQL/PEX/EDIS 都好。

## 1. 原文在做什么

### 1.1 核心量

- **行为偏离** \(d(s,a)=\mathrm{dist}(a, a_b(s))\)，\(a_b(s)\) 是行为模型 \(\pi_b\) 在状态 \(s\) 上的参考动作。原文取 \(\ell_2\) 距离。
- **两个类**：\(C=0\) 是离线数据集样本，\(C=1\) 是在线 replay buffer 样本，类先验 \(\rho_c=P(C=c)\)。
- **后验**（Eq. 3）：把 \(D=d(s,a)\) 的类条件分布建模为高斯后

  \[
  P(C=0\mid D=d)=\frac{1}{1+\frac{\rho_1\sigma_0}{\rho_0\sigma_1}\exp\!\Big(-\frac{(d-\mu_1)^2}{2\sigma_1^2}+\frac{(d-\mu_0)^2}{2\sigma_0^2}\Big)} .
  \]

- **阈值**（Eq. 5–6）：\(\tau=(\mu_0+\mu_1)/2\)（两个类均值的对称中点）；后验二次项的驻点

  \[
  d^\star=\frac{\mu_1/\sigma_1^2-\mu_0/\sigma_0^2}{1/\sigma_1^2-1/\sigma_0^2},
  \]

  以及它关于 \(d^\star\) 的对称反射 \(\tau_{\mathrm{side}}=2d^\star-\tau\)。

- **方向符号**（Eq. 7）：\(\delta_\mu=\mathrm{sign}(\mu_0-\mu_1)\)、\(\delta_\sigma=\mathrm{sign}(\sigma_0-\sigma_1)\)。

### 1.2 交换规则（Sec. 5.3）

类 \(C=0\) 的样本被换到类 \(C=1\)，当且仅当

\[
\delta_\mu\delta_\sigma\,(d-\tau_{\mathrm{side}})>0\quad\text{且}\quad \delta_\mu\,(d-\tau)<0;
\]

类 \(C=1\) 的样本被换到类 \(C=0\)，当且仅当

\[
\delta_\mu\delta_\sigma\,(d-\tau_{\mathrm{side}})>0\quad\text{且}\quad \delta_\mu\,(d-\tau)>0.
\]

前一个条件是"方差主导的侧区域"（后验偏离简单均值分离的那一段），后一个条件是"这个样本更靠近另一个类"。**两个条件同时满足才换**，所以只有既行为模糊、又落在侧区域里的样本才会换角色。

### 1.3 交换操作（Sec. 5.4）

- **缓冲区级统计**：\((\mu_c,\sigma_c)\) 周期性更新（附录 D.1：每 1000 个训练步，从离线集采 10000、从在线 buffer 采 10000，用参考行为模型算 \(d\)）。
- **mini-batch 级操作**：对离线 mini-batch \(b_{\text{off}}\) 和在线 mini-batch \(b_{\text{on}}\) 施加规则，得到候选池 \(\mathcal P_{\text{off}\to\text{on}}\)、\(\mathcal P_{\text{on}\to\text{off}}\)；两个方向**换同样多**的样本：\(K=\min(|\mathcal P_{\text{off}\to\text{on}}|,|\mathcal P_{\text{on}\to\text{off}}|)\)（可选上限 \(K_{\max}\)）。

### 1.4 差异化目标（附录 C）

- **DARE-C**（接到 Cal-QL）：\(\mathcal R\) 这个保守正则只作用在 \(b'_{\text{off}}\) 上，\(b'_{\text{on}}\) 上的 TD 项保留但不加大正则：

  \[
  \mathcal L=\mathbb E\Big[\mathbb 1_{\{b'_{\text{off}}\}}\big((Q-\hat{\mathcal B}\hat Q_{\text{tgt}})^2+\alpha\mathcal R\big)+\mathbb 1_{\{b'_{\text{on}}\}}\big(Q-\hat{\mathcal B}\hat Q_{\text{tgt}}\big)^2\Big].
  \]

- **DARE-I**（接到 IQL）：离线类样本保留 IQL 价值目标 + PEX 策略目标；在线类样本换成 max-Q 的 TD 目标 + SAC 熵正则策略目标。

### 1.5 原文的动机（Sec. 4）

原文自己做的诊断实验：离线样本与在线样本在行为空间里**不可严格分离**，两者沿同一条连续的行为轴重叠。因此"按来源分配目标"必然错配；需要**样本级**机制动态改判角色。

## 2. 哪些东西保持原样

| 原文 | 本框架 |
|---|---|
| 离线预训练（Cal-QL / IQL，1M 步） | 已有 OVMSE CFCQL 离线 checkpoint，每图每 seed 一份，三臂共用 |
| 在线微调用的混合数据集 | 已有 `merge_offline_online`（离线行在前、在线行在后） |
| 保守目标 | 本框架的 OVM 值记忆混合（\(\lambda\)）+ 在线 CQL 正则（2s3z 有、5m_vs_6m 无） |
| TD(\(\lambda\)) 目标、mixer、RNN | `PaperQMIXLearner.train_on_batch`，未改 |
| 采集（\(\varepsilon\)-greedy）、target 硬更新、评估 | 未改 |
| 后验、阈值、交换规则、平衡交换 | `dare/exchange.py`，**逐条照搬** |
| 其它算法 | `dare.mode: off`（默认）时不构造控制器，`ovmse/*`、`qmix/*` 的行为与改动前完全一致 |

`ovmse/learner.py` 的共享改动只有一处：`train_on_batch` 多了一个可选参数 `conservative_mask`（按行的布尔向量，标记"保留保守目标"的行）。`None` 时走原来的全批路径，所以 UOT / FSR / MaCal-QL / MAC-Flow / MaROAD / SAPR / MU-APR 都不受影响。

## 3. 迁移设计

### 3.1 离散多智能体下的 \(d(s,a)\) **[迁移设计]**

原文的 \(d\) 是连续动作对参考动作的 \(\ell_2\) 距离。SMAC 的动作是离散且多智能体的，直接照搬会退化成"动作是否相同"的近二值统计，几乎不携带"离离线行为有多远"的信息。

本框架采用**离散随机参考模型下的自然对应量**：

\[
d(s,a)=-\frac{1}{N}\sum_{i=1}^{N}\log \pi_{b,i}(a_i\mid \tau_i),
\]

即执行到的**联合动作**在参考行为策略下的负对数似然，对各 agent 求平均。

- 连续动作里"参考动作是一个点"，离散动作里"参考是一个分布"，所以偏离量应该用对数似然而不是欧氏距离；
- 该量随执行动作逐渐"像参考行为"而连续趋近 0，正是原文 \(\ell_2\) 距离想要的语义；
- 它**已经是本框架的偏离度量**：OVM 的支持门 `_offline_support_dev` 用的就是同一个式子（只是参考模型换成冻结的离线 QMIX），所以 DARE 机制与既有支持机制测的是同一个量。

参考模型 \(\pi_b\) 有三种实现（`dare.behaviour_ref`）：

| 取值 | 说明 |
|---|---|
| `bc` | **默认**。在离线数据上做行为克隆的网络，就是原文 Sec. 4 诊断里用的"离线行为模仿模型"。5m_vs_6m 上直接复用 CFCQL 已训好并缓存的行为先验；2s3z 的 CFCQL 没用 moderate-\(\lambda\)，在线阶段单独训一个并缓存 |
| `offline_policy` | 冻结的离线 QMIX 隐含策略（旧团队自己的策略），零额外开销 |
| `online_policy` | 在线策略本身，对应原文附录 I 的 policy-based 实例化 |

### 3.2 交换粒度：episode 而非 transition **[迁移设计]**

原文交换的是单个 state-action 样本。本框架一个 PyMARL episode 是 RNN 隐状态的原子单位，把不同 episode 的时间步拆开互换会破坏 obs/action/reward/state 的对齐。

因此本实现：

- 交换单位 = **整条 episode**；
- episode 的偏离量 = 其各有效时间步 \(d\) 的均值；
- **缓冲区级统计用同一个统计量**（episode 均值上的 \(\mu_c,\sigma_c\)），这样阈值和规则作用在同一个尺度上，自洽。

> **注意**：原文 Thm. 3 是关于"由同一组有限样本导出的 \(\delta_\mu,\tau\)"陈述的。实现里 \(\delta_\mu,\tau\) 来自**缓冲区级**参考集（原文做法），而交换作用在 **mini-batch** 上；mini-batch 的经验均值是缓冲区均值的噪声估计，所以单个 mini-batch 上的均值间隔不一定每次都变大。运行时用 `dare/mean_gap_grew` 记录了实际比例，`dare/mean_gap`（缓冲区级 \(\mu_{\text{on}}-\mu_{\text{off}}\)）才是论文定理对应的量。

### 3.3 本框架里"保守约束"是什么 **[迁移设计]**

原文 DARE-C 的保守约束是 Cal-QL 的 \(\alpha\mathcal R\)。本框架的对应物是：

- **OVM 值记忆混合**：\(\lambda\) 把 TD 目标换成 \(\max(\hat Q_{\text{off}},\hat Q_{\text{TD}})\)，即"旧团队的离线价值主张"。这是本框架在线阶段最主要的保守机制。
- **在线 CQL 正则**：2s3z 上 `online_cql_weight=0.05` 开着，5m_vs_6m 上是 0。

DARE 的差异化目标因此是：

- 保留保守的行：OVM 的 \(\lambda\) 照常，CQL 正则照常；
- 被松弛的行：\(\lambda=0\)（退化成纯 TD 目标），CQL 正则被移除。

这与原文 Eq. 9 的结构完全一致：**TD 项对所有样本生效，正则项只对保守样本生效**。

### 3.4 CQL 的归一化语义 **[迁移设计]**

`_compute_macql_loss` / `_compute_cfcql_loss` 的分母决定"权重"是什么意思：

- 分母 = 加权质量（`mass_normalize=True`，原行为）：CQL 项 = \(\mathbb E[R\mid\text{加权行}]\)，去掉一部分行等于**放大**剩下行的惩罚；
- 分母 = 全批掩码（`mass_normalize=False`，DARE 用）：CQL 项 = \(\mathbb E[R\cdot w]\)，去掉一部分行等于**减弱**总保守强度。

原文 Eq. 9 是后者（正则项被**移除**，不是在别处被加强）。所以 DARE 的行级掩码一律走 `mass_normalize=False`。

### 3.5 三个臂

| 臂 | `dare.mode` | 保守约束施加在 | 对应原文 |
|---|---|---|---|
| uniform | `uniform` | 全部行（框架现有默认） | Cal-QL 基线 |
| origin | `origin` | 离线来源的行 | EDIS 基线 / 原文的 "w/o exchange" 消融 |
| dare | `dare` | 交换后行为上像离线的行 | DARE-C |

另有一个未纳入本次实验的 `posterior` 模式：只用后验逐行判角色、不做交换，用来把"样本级判角色"和"交换操作"两件事分开。

三个臂共用同一个离线 checkpoint、同一个随机种子、同一条批次流，**唯一差别是保守约束施加在哪**。

## 4. 数值校验

`scripts/verify_dare_exchange.py` 把交换规则逐条对着原文的定理验：

| 检查 | 结论 |
|---|---|
| Eq.3 后验 vs 直接两分类贝叶斯 | 最大误差 1.1e-16 ✓ |
| Thm.2：\(d^\star\notin(\mu_0,\mu_1)\) | 3997 组随机构型 0 违例 ✓ |
| Lemma 1：\(\Delta F'=\Delta F-\delta_\mu\kappa\,\mathbb 1_I\) | 最大误差 2.2e-16 ✓ |
| Thm.3：交换严格增大均值间隔 | 765 次交换全部满足 ✓ |
| Thm.4：\(H_{\mathrm{thr}}\Delta H_{\mathrm{thr}}\) 不减 | 良好分离类 0 违例；重叠类 4/746（0.5%） |
| Prop.1：符号规则 vs Fig.2 的四种逐情形条件 | 四种情形逐一吻合 ✓ |
| 交换是双射、两方向样本数相同 | ✓ |

### 4.1 原文的两处不严谨 **[原文缺口]**

校验过程中发现原文本身有两处问题，均**不影响算法**（算法是良定义的），但影响定理的适用范围：

1. **Lemma 1 的指示函数端点写反了。** 原文写 \(\mathbb 1\{\delta_\mu x\le\delta_\mu t<\delta_\mu y\}\)。这个写法在 \(\delta_\mu=+1\) 时正确，在 \(\delta_\mu=-1\) 时给出 \((y,x]\)，而由其自身证明里的恒等式 \(\mathbb 1\{y\le t\}-\mathbb 1\{x\le t\}\) 推出真值应是 \([y,x)\)。端点不同只在恰好等于样本值的格点上才有差别。原文的**证明**里用的是正确的区间定义，**陈述**里写反了。

2. **Thm.4 的证明有缺口。** Case A（\(\delta_\mu=+1\)，在 \(I\) 上整体下移 \(\kappa\)）只讨论了"两个极值同在 \(I\)"和"同在 \(I^c\)"以及"下确界落在 \(I\)"三种情形，**漏掉了"上确界在 \(I\)、下确界在 \(I^c\)"**这一种——此时区间会收缩。Case B（\(\delta_\mu=-1\)）从"\(M'\) 与 \(m'\) 都不减"直接推出"\(M'-m'\ge M-m\)"不是有效推理。

   数值上这表现为：类条件分布**良好分离**时 Thm.4 恒成立（0 违例）；**重叠**时约 0.5% 的随机构型违反。论文论证真正依赖的结构性条件是"极值落在 \(I\) 内的那一侧，其移动方向是扩大区间方向"，而在 \(\delta_\mu=-1\)（即离线类偏离更小 \(\mu_{\text{off}}<\mu_{\text{on}}\)）这一**论文预期的健康方向**上该条件自动满足。本框架实测的 \(\mu_{\text{off}}<\mu_{\text{on}}\)（2s3z：0.71 vs 1.07；5m_vs_6m：0.50 vs 1.31）正是这个方向。

## 5. 实验协议

| 项 | 2s3z | 5m_vs_6m |
|---|---|---|
| 地图 | 2 Stalkers vs 3 Zealots | 5 Marines vs 6 Marines |
| 数据 | CFCQL Medium（vault） | CFCQL Medium（vault） |
| 离线阶段 | 3M 步，raw CQL，`cql_weight=0.05` | 10M 步，CFCQL moderate-\(\lambda\)，`cql_weight=50` |
| 在线阶段 | 1M env 步 | 3M env 步 |
| `mixing_ratio` | 0.5 | 0.5 |
| 在线 CQL | 0.05 | 0.0 |
| OVM | 开（`transfer.mode: ovmse`） | 开 |
| seed | 1 | 1 |
| 评估 | 训练中每 10k 步 32 episode；终局 640 episode greedy | 同左 |

`mixing_ratio=0.5` 是必要的：DARE 必须在同一个 mini-batch 里同时有离线池和在线池才能交换；三个臂用同一比例，对比才干净。

## 6. 运行

```bash
# 数值校验（交换规则 vs 原文定理）
python scripts/verify_dare_exchange.py

# 完整实验：2s3z + 5m_vs_6m，三臂，1 seed，两卡并行
nohup bash scripts/launch_dare_o2o.sh > logs/dare_o2o/master.log 2>&1 &

# 汇总
python scripts/analyze_dare_o2o.py --run-root checkpoints/dare_o2o_<tag>
```

单臂手工跑：

```bash
python train.py --config configs/dare_2s3z.yaml phase=online \
    dare.mode=dare checkpoint_path=<offline_best.pt>
```

## 7. 日志字段

| 字段 | 含义 |
|---|---|
| `dare/mu_off`, `dare/mu_on` | 两个类的缓冲区级偏离均值（最后一次刷新） |
| `dare/sigma_off`, `dare/sigma_on` | 对应标准差 |
| `dare/tau`, `dare/d_star`, `dare/tau_side` | Eq. 6 的两个阈值与驻点 |
| `dare/delta_mu`, `dare/delta_sigma`, `dare/side_sign` | Eq. 7 的方向符号 |
| `dare/mean_gap` | \(\mu_{\text{on}}-\mu_{\text{off}}\)，论文定理对应的类间分离度 |
| `dare/cand_off_to_on`, `dare/cand_on_to_off` | 两个候选池的大小 |
| `dare/k_exchanged` | 本次实际交换的样本数（两方向各 K 个） |
| `dare/exchange_rate` | \(K/\) 批大小 |
| `dare/mean_gap_before/after`, `dare/mean_gap_grew` | 交换前后的 mini-batch 均值间隔，以及是否变大（Thm. 3 的运行时检验） |
| `dare/conservative_frac` | 保留保守约束的行占比 |

## 8. 局限

- **单 seed**：本次每个地图只跑 1 个 seed，臂间差异没有 seed 级显著性检验支撑；报告给出数字与机制诊断，不声称统计显著。
- **交换是 episode 粒度**：见 3.2。
- **5m_vs_6m 上交换很稀疏**：该图两类偏离分离很强（\(\mu\) 间隔 0.81，约 4–5 个标准差），候选样本少，K 很小（每批不到 1 个）。这与原文的观察一致（只有重叠区的样本需要改判），但也意味着 DARE 与 origin 臂的差异在该图上天然被压缩。
- **DARE-C 而非 DARE-I**：本框架是 value-based QMIX，没有独立 actor，因此只能迁移原文的 DARE-C 分支（约束的正则项按样本角色分配）。DARE-I 的"在线类样本换成 SAC 目标"在本框架没有对应物。
