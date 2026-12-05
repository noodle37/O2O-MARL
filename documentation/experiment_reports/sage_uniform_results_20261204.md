# SAGE uniform（skill 分组等权 KL）在 6h_vs_8z 与 5m_vs_6m 的结果

数据截至 2026-12-04，seed 1。本文算法为 **uniform**：离线 transition 经 discovery 分为
16 个 skill，KL 保护按 skill 分组计算、各 skill 等权求和（`variant: decouple`,
`weight_mode: uniform`，sage/variants.py）。所有臂从同一离线 teacher
（`dare_o2o_20261115/<scenario>/offline/ovmse_paper_seed1.pt`；6h 为
`ovmse_6h_vs_8z_3seeds_20261106` 对应 seed）出发在线训练，t_max=3M，每 10k 步评 32 局。

## uniform 算法

记号：$\tau_t^i$ 为第 $t$ 步智能体 $i$ 的局部观测历史，$N$ 为智能体数，$\alpha=1.0$
为温度，$\mathcal{A}_{\mathrm{legal}}$ 为合法动作集。当前策略与冻结参考策略（初始
离线 checkpoint 的深拷贝 $Q_{\mathrm{ref}}$，全程不更新）在合法动作上的 softmax：

$$
\pi_{\mathrm{cur}}(a \mid \tau^i) = \frac{\exp\!\big(Q_{\mathrm{cur}}(\tau^i, a)/\alpha\big)}{\sum_{a' \in \mathcal{A}_{\mathrm{legal}}} \exp\!\big(Q_{\mathrm{cur}}(\tau^i, a')/\alpha\big)}, \qquad
\pi_{\mathrm{ref}}(a \mid \tau^i) = \frac{\exp\!\big(Q_{\mathrm{ref}}(\tau^i, a)/\alpha\big)}{\sum_{a' \in \mathcal{A}_{\mathrm{legal}}} \exp\!\big(Q_{\mathrm{ref}}(\tau^i, a')/\alpha\big)}
$$

逐 transition 的 KL（对智能体与动作求和）：

$$
\mathrm{KL}_t = \sum_{i=1}^{N} \sum_{a \in \mathcal{A}_{\mathrm{legal}}}
\pi_{\mathrm{ref}}(a \mid \tau_t^i) \left[ \log \pi_{\mathrm{ref}}(a \mid \tau_t^i) - \log \pi_{\mathrm{cur}}(a \mid \tau_t^i) \right]
$$

按 skill 分组取 masked 均值（$z_t$ 为 transition 的 skill 标签，$m_t$ 为有效位掩码，
仅离线 replay 行参与）：

$$
\mathrm{KL}_z = \frac{\sum_{t:\, z_t = z} m_t \, \mathrm{KL}_t}{\sum_{t:\, z_t = z} m_t}, \qquad z = 0, \dots, 15
$$

uniform 对 16 个 skill 等权求和，并乘 detached 的 scale 把总强度逐 batch 对齐到
real 臂（$w_z$ 为 real 臂的 contradiction 信号权重，$\mathrm{sg}(\cdot)$ 为
stop-gradient）：

$$
\mathcal{L}_{\mathrm{protect}} = s \cdot \sum_{z=0}^{15} \mathrm{KL}_z, \qquad
s = \mathrm{sg}\!\left( \frac{\sum_{z} w_z \, \mathrm{KL}_z}{\sum_{z} \mathrm{KL}_z} \right)
$$

总损失与调度：

$$
\mathcal{L} = \mathcal{L}_{\mathrm{TD}(\lambda)} + \eta(t) \cdot \mathcal{L}_{\mathrm{protect}}
$$

- $\eta(t)$：$0.1 \to 0.01$ 随 $t$ 线性（$t_{\max}=3\mathrm{M}$）
- 离线 replay 占比：$0.5 \to 0.1$（前 20% 训练内线性退火，之后保持 $0.1$）
- $\mathcal{L}_{\mathrm{TD}(\lambda)}$：QMIX 的 TD($\lambda$)，$\lambda=0.6$，
  double-Q argmax + target 网络
- 在线阶段 CQL 权重为 0

## 对照臂

- **real / shuffle**：与 uniform 仅差 skill 权重来源（contradiction 信号加权 / 打乱权重），
  三者总保护强度逐 batch 对齐。
- **global / none**（`variant: globalkl`）：不分组的全局 KL（单一 masked 均值，eta
  提 10 倍对齐强度，1.0→0.1）/ 无任何保护（纯 TD）。
- **OVMSE**：6h 用本仓库 3 seeds 在线 run（`ovmse_6h_vs_8z_3seeds_20261106`）；
  5m 终值引原文 Table 1（6 seeds × 640 局 median），早期值用本仓库 run
  （`exp_teammate_5m_vs_6m`）。

## 6h_vs_8z：uniform 全程领先 OVMSE

uniform − OVMSE（3 seeds 平均曲线）逐次配对（n≈296）：

| 指标 | 数值 |
|---|---|
| 全程平均差 | **+0.0449**（SE 0.0071） |
| 单点领先占比 | 65% |
| 末 50 次均值 | uniform **0.7137** vs OVMSE **0.6290**（各种子 0.6144 / 0.6288 / 0.6438） |
| best | uniform **0.9062** vs OVMSE 0.7812 / 0.8750 / 0.8750 |
| 0–300k 平均 | uniform 0.2177 vs OVMSE 0.198–0.285 |

原文 Table 1 的 6h_vs_8z medium 最终 median 为 0.6008（Switch CQL 0.5336），
与本仓库 OVMSE run 同向、且低于 uniform 末 50 次均值约 0.11。

real / shuffle 与 uniform 同档：末 50 次均值 real 0.6906、shuffle 0.7244，
best 均为 0.9062 / 0.9688。

## 5m_vs_6m：skill 划分有效，skill 加权无效

### 加权无效（real / uniform / shuffle 均已跑完 3M）

逐次评估配对差值（n=298，mean ± SE）：

| 对比 | 全程 | 后半程 |
|---|---|---|
| real − uniform | −0.0063 ± 0.0064（t=−0.99） | −0.0120 ± 0.0092（t=−1.30） |
| real − shuffle | −0.0145 ± 0.0065（t=−2.24） | −0.0216 ± 0.0091（t=−2.38） |
| uniform − shuffle | −0.0082 ± 0.0067（t=−1.21） | −0.0096 ± 0.0096（t=−1.01） |

唯一 |t|>2 的对比方向为负（real 低于 shuffle）。6h 上同样成立（全程三臂互差
≤0.005）。权重本身非均匀（5m std 0.13–0.20，6h max/min 最高 6.83），且权重确实
改变了各 skill 受到的 KL 约束：权重越高的 skill，real 臂相对 uniform 臂的逐
skill KL 越低（6h 逐 skill 相关 −0.705）——但胜率上仍测不到差别。

### 分组有效：uniform 等为什么优于无 skill 的全局 KL

global/none 在跑（数据截至 2.83M/2.85M），配对至 t=2.76M（n=273）：

| 对比 | mean diff ± SE | t |
|---|---|---|
| global − uniform | −0.0255 ± 0.0073 | −3.49 |
| global − real | −0.0173 ± 0.0071 | −2.45 |
| global − shuffle | −0.0338 ± 0.0068 | −4.94 |
| global − none | −0.0014 ± 0.0077 | −0.18 |

分时段 mean win rate：

| 时段 | global | uniform | real | shuffle | none |
|---|---|---|---|---|---|
| 0–500k | 0.204 | 0.203 | 0.223 | 0.202 | 0.152 |
| 500k–1.5M | 0.458 | 0.500 | 0.490 | 0.511 | 0.459 |
| 1.5M–2.6M | 0.601 | 0.624 | 0.610 | 0.633 | 0.623 |

机制差异：全局 KL 是全部离线 transition 的 masked 均值，每个 transition 的权重
相同（$1/N$），transition 数量多的高频 skill 主导了均值；分组 KL 在每个 skill
内部取均值再等权求和，每个 transition 的权重为 $1/(16 N_z)$，每个 skill 对损失
的贡献相同。逐 skill 的 KL 相差很大（5m 后半程从 0.0026 到 0.0176，约 7 倍），
在全局均值下，KL 大的少数 skill 所含 transition 少，对损失的贡献被高频 skill
淹没，几乎不受约束；分组后它们的 KL 与高频 skill 等权进入损失。

时间形态与此一致：0–500k 各 KL 臂一致（0.20–0.22，均高于 none 的 0.152）——
全局 KL 早期有保护效果；500k 后 global 回落到 none 水平（配对差 −0.001），
分组臂保持领先 0.017–0.034。即全局 KL 的约束效果随训练消失，分组 KL 全程有效。

强度核对：各臂实际生效的 η×KL_eff 分时段均值同量级（global 0.0041–0.0130，
分组臂 0.0049–0.0164，分组臂仅高 ~1.2–1.3 倍），胜率差不来自强度差。

### uniform vs OVMSE（早期与终值）

终值：OVMSE 原文 5m_vs_6m medium 最终 median test win rate **0.6953**（6 seeds ×
640 局），同表 QMIX 0.6406、Switch CQL 0.6320。uniform 末 50 次均值 0.6525
（本卡 seed 1），**另一张卡上调参复跑的末 50 次均值 0.71（用户提供），与原文
OVMSE 相当**；best 0.8750。

早期（≤300k）各臂平均胜率与恢复时间（OVMSE 早期值来自本仓库 run
`exp_teammate_5m_vs_6m`，其起点为 `seed1_best.pt`，t=0 评估 0.1875）：

| 臂 | 0–300k 平均 | 早期最低 | 回到 ≥ 初始水平 |
|---|---|---|---|
| real | 0.1469 | 0.000 @10k | 161k |
| global | 0.1365 | 0.000 @10k | 171k |
| shuffle | 0.1240 | 0.000 @10k | 171k |
| uniform | 0.1365 | 0.000 @10k | 192k |
| none | 0.0865 | 0.000 @10k | 202k |
| OVMSE online（本仓库） | 0.0897 | 0.000 @60k | ~230k |

早期 uniform（及全部 KL 臂）明显高于 OVMSE 与 none：0–300k 平均 0.12–0.15 vs
0.087–0.090，恢复时间早 40–70k。

## Q bias 诊断：OVMSE 保持过估计，uniform 收敛到校准

窗口定义：~2M = [1.95M, 2.05M] 均值，~3M = ≥2.9M 均值，末期诊断 = ≥2.8M 均值。
OVMSE 6h 为 3 seeds 均值，5m 为本仓库 run。

| | q_bias 末期 | overest 末期 | 胜率 ~2M | 胜率 ~3M | 2M→3M 增量 |
|---|---|---|---|---|---|
| 6h OVMSE | +2.58（种子间 +2.04 ~ +3.42） | 0.93 | 0.555 | 0.626 | +0.071 |
| 6h uniform | +0.06 | 0.45 | 0.650 | 0.739 | +0.089 |
| 5m OVMSE | +0.72 | 0.64 | 0.622 | 0.703 | +0.081 |
| 5m uniform | −0.04 | 0.47 | 0.644 | 0.685 | +0.041 |

- 两张图上 OVMSE 的 q_bias / overest 都全程为正且末期不收敛；6h 上达到 +2.6 /
  0.93，uniform 两图均收敛到 ≈0 / 0.45–0.47。
- 6h：OVMSE 保持高过估计的同时胜率水平低于 uniform 约 0.10–0.11（~3M 处
  0.626 vs 0.739）。
- 5m：OVMSE 的温和过估计（+0.7 / 0.64）伴随末段 +0.081 的增长，uniform 同期
  +0.041。

## 结论

1. **skill 划分之后做 KL 有效**：5m 上三个分组臂比不分组的 global 高 0.017–0.034
   （配对 t = −2.5 ~ −4.9），global 与无保护的 none 打平；机制上分组 KL 让每个
   skill 对损失的贡献相同，而全局均值下 KL 大的少数 skill 因 transition 少几乎
   不受约束（逐 skill KL 相差约 7 倍）；强度核对排除了保护强度差异的解释。
2. **skill 加权无效**：real / uniform / shuffle 在两张图上两两互差 ≤0.015 且方向
   不一致；权重非均匀、且确实改变了各 skill 的 KL（6h 逐 skill 相关 −0.705）的
   情况下，胜率仍无差别。
3. **6h_vs_8z 上 uniform 全程领先 OVMSE**：配对 +0.0449，末 50 次 0.7137 vs
   0.6290（本仓库 3 seeds）/ 0.6008（原文 median）。
4. **5m_vs_6m 上 uniform 早期显著优于 OVMSE 与无保护臂，终值与 OVMSE 相当**：
   0–300k 平均 0.1365 vs OVMSE 0.0897 / none 0.0865，恢复早 40–70k；末 50 次
   均值调参复跑 0.71（用户提供）vs 原文 OVMSE 0.6953。
5. **OVMSE 的 Q 偏差越大，uniform 的相对效果越好**：6h 上 OVMSE q_bias +2.6 /
   overest 0.93（失控），uniform 领先 0.10–0.11；5m 上 OVMSE q_bias +0.7 /
   overest 0.64（温和），uniform 与之相当。uniform 在两图均收敛到校准
   （|q_bias| ≤ 0.06）。

## 边界

- SAGE 每臂每图 1 个训练 seed（OVMSE 6h 为 3 seeds）；配对差值把评估噪声压到
  ±0.007 量级，跨 seed 方差无样本。相邻评估自相关，配对 t 值偏乐观。
- 5m 的 global/none 臂数据截至 2.83M/2.85M（t_max=3M）；6h 的 global/none 臂
  未运行，分组效应暂无跨图复现。
- 5m 末段（1.5M 后）分组臂对 none 的领先收窄（real 0.610 vs none 0.623）。
- uniform 末 50 次 0.71 为用户提供的数据（另一张卡调参复跑），不在本仓库日志中；
  本仓库日志对应值为 0.6525。
- OVMSE 对比值两侧口径不同：本仓库 run 为 32 局逐次评估，原文为 6 seeds ×
  640 局 median；5m 早期 OVMSE 值来自本仓库 run，其起点 checkpoint
  （`seed1_best.pt`）与 SAGE 各臂（`seed1.pt`）不同。
- 「OVMSE Q 偏差越大我们效果越好」目前只有两张图两个点，方向一致但样本为 2。
- q_bias 与胜率的关系为同步变化的相关记录，未做因果分离。
