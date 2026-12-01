# CTR（Calibrated Team Reuse）设计文档 — 5m_vs_6m

> 实验在 2026-11-18 启动，配置 `configs/calib_5m_vs_6m.yaml`，代码在 `calib/`。
> 本文先于运行写定，**判读规则在读数产生前登记**，运行结果由 `scripts/analyze_calib.py`
> 从 `checkpoints/calib_5m_vs_6m/seed1/summary.json` 机械读出，写入
> `calib_5m_vs_6m.md`，不做事后调整。

---

## 1. 问题

OVMSE 用冻结的离线价值记忆给在线 TD 目标托底。当旧协作已经失效时，这个下界可能继续
托住一个已经过期的估值。同时，PEX 路线保留冻结的离线策略作为「旧偏好」。

要回答的问题是：**冻结的离线偏好 p_i，在当前队友下还值不值？** 这个问题必须把两件事分开：

- **估值偏差**：critic 说旧动作好，但它其实不好（离线 Q 记忆的估值失真）。
- **协作价值变化**：旧动作本身仍然被高估得不多，但在当前队友下它不再带来团队收益。

只有用**实际团队回报**做受控比较才能把两者分开。这是 Cal-QL 对 O2O 早期估值失真的关注，
加上 PEX 的冻结离线策略，两者在本实验里被合成一个可检验的量。

## 2. 两个模块

### 模块一：用在线回报校准队友条件下的旧偏好

固定同一组候选动作（离线 p_i 与在线 μ_i）和后续策略 κ（当前队伍）。**只改变队友的出手
分布**，用实际团队回报测量差异。

对 agent i，在历史上下文 x = (t, s, h) 上定义反事实团队优势

```
D_i(x; nu_{-i}) = E_{a_{-i} ~ nu_{-i}} [ E_{a_i ~ p_i} Q^kappa(x, a_i, a_{-i})
                                     - E_{a_i ~ mu_i} Q^kappa(x, a_i, a_{-i}) ]
```

**critic 必须显式接收联合动作，且不能受 QMIX 单调混合约束**。QMIX 把 Q_tot 约束成对每个
agent 的 Q 值单调，于是团队对某个 agent 动作的排序被钉死在逐 agent 的 Q 排序上——恰好
把要测的效应藏起来。本实现用 `calib/critic.py::JointActionCritic`：输入
`[state, 联合动作 one-hot, 上下文 h]`，无任何单调性约束。

但**只用 critic 算两次 D_i 仍可能把外推误差读成协作变化**。所以每轮做**单步随机干预**：

1. 队伍用 κ 跑到一个决策时刻；
2. 随机抽一个 agent i、随机抽一个队友条件 nu_{-i}、随机抽一个分支 Z ∈ {p_i, mu_i}
   —— 三者都在到达该时刻**之前**抽好，因此与该时刻的状态独立；
3. 在该时刻按 (nu_{-i}, Z) 出一个联合动作并执行；此后全队立即恢复 κ；
4. 记录分支 Z、已知分配概率 e_Z、联合动作 a、以及从该时刻起的折扣回报 G。

用干预前冻结的 critic 作控制变量：

```
q_hat_z(x, a_{-i}) = E_{a_i ~ z} Q_hat(x, a_i, a_{-i})
q_tilde_z         = q_hat_z(x, a_{-i}) + 1{Z = z} / e_z * (G - Q_hat(x, a))
```

**关键性质**：对**任意** critic，E[q_tilde_z] = E_{a_{-i}} E_{a_i ~ z}[G]。因为 q_hat_z 里
对 critic 的期望与残差里的 critic 项精确抵消。所以 critic 只贡献方差，不贡献偏差；
`q_tilde_p - q_tilde_mu` 是 D_i 的无偏估计。

### 模块二：用同一批数据选择团队共享权重

共享权重直接定义为每个 agent 复用离线偏好的概率：

```
m_i^lambda = (1 - lambda) mu_i + lambda p_i,    m^lambda = prod_i m_i^lambda
```

**共享的是概率，随机选择由各 agent 独立完成**，所以 lambda = 0.5 会产生新旧混合的联合
动作。团队分数

```
F_x(lambda) = E_{a ~ m^lambda} Q^kappa(x, a),   dF_x/dlambda = sum_i D_i(x; m^lambda_{-i})
```

**增加复用权重的效果，等于各 agent 在同一个候选队友条件下复用旧偏好的边际团队收益之和。**
随着 lambda 改变队友条件跟着变，边际收益可以换符号，因此必须比较少量候选权重的团队分数。

同一批数据直接给出团队分数：当抽中的队友条件就是 m^lambda_{-i} 时，

```
F_tilde_x(lambda) = (1 - lambda) q_tilde_mu + lambda q_tilde_p
```

就是 F_x(lambda) 的一次无偏估计（队友已在观测到的联合动作里按 lambda 混合，焦点 agent
自己的混合被解析地积分掉）。这把「枚举 2^N 个新旧组合」和「联合重要性比率」都省掉了；
稀有协作组合仍可能采不到，这是样本覆盖上的实质限制。

## 3. 三个实现决定（都影响结论的可解释性）

**① 两套策略轨迹消费同一份已执行动作。** 离线轨道与在线轨道都吃同一批已执行动作，只是
处理历史的网络不同。这样干预前的历史分布在所有队友条件之间**相同**，队友条件才能在
历史抽好之后随机分配，比较才受控。代价是离线轨道的隐状态是「给定实际历史的影子」，
不是离线自己会走出的轨迹。

**② 决策时刻用 hazard 抽取。** 回合长度事前未知，事前均匀抽时刻会在短回合上被条件化。
改用 hazard `p_t = 1 / (max(L_max - t, 0) + 1)`，则任意 t 都有
`P(干预于 t) = 1 / (L_max + 1)`，于是**条件于触发后，决策时刻在实到回合的决策点上均匀
分布**，而且一次 rollout 就够。合成自检里 χ² 检验 p 值 0.20 / 0.07 / 0.91。

**③ critic 在干预轨迹上一起训。** 只用 κ 的轨迹训练，critic 只见过 κ 走过的联合动作，
在反事实的焦点动作上是外推。干预轨迹恰好含有那一格变化，所以最终 critic 同时在
「κ 轨迹」和「干预轨迹」上训练。

## 4. 预先登记的判读规则

设 C 为队友条件集合 {offline（离线队）, online（当前队）, mixed@lambda（候选混合队）}。

**R1（估值偏差 vs 协作价值变化）**
对每个条件 c，比较 `d_critic(c)`（critic 声称的优势）与 `d_corrected(c)`（在线回报支持的
优势）。若两者的差 `bias(c)` 显著不为 0，则旧动作的**估值**在该条件下失真；两者一致则
估值本身没问题，差异只能来自协作。

**R2（队友是否真的削弱了旧偏好）**
固定 p_i、mu_i、kappa，比较 `d_corrected(offline)` 与 `d_corrected(online)`。这是模块一的
主读数。若 `d_corrected(online) < d_corrected(offline)`，则旧偏好在当前队友下确实更不值。
另给**配对同历史**读数（在同一 x 上把队友换成离线队再算一次），它不受「不同回合」混淆，
是 R2 更干净的第二读数；两者方向一致才算成立。

**R3（动作排序是否翻转）**
配对同历史读数下的排序翻转率：同一个 agent 的旧动作在离线队下更优、在当前队下更差的比例。
这是「同一步应当配合谁」的直接证据。

**R4（共享权重）**
以团队分数 F(lambda) 的 argmax 选 lambda*，并报告与 `sum_i D_i`（经验导数）的对照。两者
不一致说明非加性交互在起作用，此时**以团队分数为准**，逐 agent 的边际收益不能直接相加。

**R5（直接对照）**
各 lambda 在同一批固定种子对局上直接比较回报与胜率。这是最终判据：校准出来的 lambda*
是否真的带来更好的团队。

**只撤回、不改判的限定**：
- 若某条件的记录数不足其 CI 宽度的 1/4，该条件读数标记为不可解读；
- 若 critic 的平均残差（G − Q_hat）超过回报标准差的 0.5 倍，控制变量失效，该次运行的
  Module 1 读数标记为「未使用控制变量」；
- 若 F(lambda) 的最大值与次大值的 bootstrap CI 重叠，则 lambda* 标记为「不可区分」。

## 5. 已知的口径限制

- 一个干预回合最多产出一条记录，因此跨条件比较是在**不同历史**上做的；配对同历史读数是
  更干净的队友效应度量，但它是 critic 读数而不是回报读数。
- 稀有协作组合只能按混合策略实际产出的频率被采到，不用重要性比率修正。
- 本实验只归因到**当前一步的队友动作分布效应**，后续团队统一固定为 kappa。要检验长期
  队友效应（几步后谁会来配合），需要一个把其余队友在整个后缀分别固定在离线/当前策略的
  对照，本实验不含该对照。
- 模块一与模块二共用一批数据，模块二的 lambda* 是**在这批数据上**选出来的，报告的
  直接对照（R5）是独立于这批数据的，所以 R5 不构成对 lambda* 的过拟合检验。

## 6. 复现

```bash
# 启动（GPU 0）
MAP=5m_vs_6m SEED=1 bash scripts/run_calib_5m_vs_6m.sh 0

# 估计器自检（合成真值，不碰环境）
python scripts/selftest_calib.py

# 从 summary.json 重出报告与索引行
python scripts/analyze_calib.py --root checkpoints/calib_5m_vs_6m/seed1 \
    --markdown documentation/experiment_reports/calib_5m_vs_6m.md
python scripts/analyze_calib.py --root checkpoints/calib_5m_vs_6m/seed1 --readme-row
```

固定项：`p` = `checkpoints/ovmse_batch_20261014/5m_vs_6m_offline/ovmse_paper_seed1_best.pt`，
`mu` = `checkpoints/pexm_5m_vs_6m/pexm_online_seed1.pt`（3,000,167 步），评估环境种子
`424242`。
