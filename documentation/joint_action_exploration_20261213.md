# 联合动作空间的有向探索（global KL 不变）

> 实现日期：2026-12-13。
>
> 代码：`qmix/joint_explore.py`、`qmix/policy.py`、`sage/variants.py`
> 配置：`configs/sage_val_global_joint_3s_vs_5z.yaml`、`configs/sage_val_global_joint_5m_vs_6m.yaml`
> 启动：`scripts/launch_sage_joint_explore.sh`
> 机制检查：`scripts/verify_joint_explore.py`
> 汇总：`scripts/analyze_joint_explore.py`

## 一、改变的是什么

优化端不变：`QMIX` 的混合网络给出联合价值 \(Q_{\mathrm{tot}}(s, \mathbf{a})\)，`global KL` 仍然是离线数据上的前向 KL 保护项，损失函数与 `configs/sage_val_global_*.yaml` 一致。

变的是采样分布。原有的在线探索是逐个体的：每名队员以 \(\varepsilon/N\) 的概率在自己的合法动作里均匀随机，联合动作是 \(N\) 个独立噪声的乘积，协调的联合动作只能靠碰运气出现。

改动把探索放到联合动作空间上：

1. 用每名队员当前 \(Q_\theta^i\) 的前 \(k\) 个合法动作构造候选联合动作集 \(C_t\)，\(C_t\) 是这些列表的笛卡尔积，含贪心联合动作，也含多名队员同时改动作的组合；
2. 用集中式混合网络给每个候选打分，\(Q_{\mathrm{tot}}(s,\mathbf{a})\) 之外可加一项不确定性激励 \(U(s,\mathbf{a})\)；
3. 团队在 \(C_t\) 上按 Boltzmann 分布抽一个联合动作。

全局状态与混合网络只在训练期采集数据时使用；评测仍是逐队员 argmax，执行端没有集中式信息。

## 二、定义

### 2.1 候选集

每名队员 \(i\) 取其合法动作中 \(Q_\theta^i\) 最大的 \(k\) 个（不足 \(k\) 个合法动作时取全部），记为 \(A_i\)，\(A_i\) 按 \(Q\) 值从大到小排列。候选集

\[
C_t = A_1 \times A_2 \times \cdots \times A_N,
\]

其中第一项是贪心联合动作（每名队员各取自己的第一名）。QMIX 的混合网络对每个队员的 \(Q\) 单调，\(k=2\) 时 \(C_t\) 有 \(2^N\) 个元素；本仓库的两张地图 \(N\) 分别为 3 与 5，即 8 与 32 个候选。

当乘积超过 `joint_max_candidates` 时，退化为随机联合扰动：随机抽若干名队员改动作，改动后的动作在该队员的前 \(k\) 个里均匀抽，共 `joint_perturb_samples` 个候选，再加上贪心联合动作。该分支与队员数解耦。

### 2.2 打分

\[
s(\mathbf{a}) = \widehat{Q}_{\mathrm{tot}}(s,\mathbf{a}) + \beta\, \widehat{U}(s,\mathbf{a}),
\]

其中 \(\widehat{\cdot}\) 表示在候选集上做 z-score 标准化，\(\beta\) 由 `joint_unc_beta` 给出。标准化使温度与 \(\beta\) 与 \(Q\) 的绝对尺度无关。

不确定性项 \(U\) 有三种取法（`joint_unc_mode`）：

| 取值 | 定义 | 需要的网络 |
|---|---|---|
| `none` | \(U=0\)，纯按 \(Q_{\mathrm{tot}}\) 采样 | 无 |
| `disagree` | \(\lvert Q_{\mathrm{tot}}^{\text{online}}(s,\mathbf{a}) - Q_{\mathrm{tot}}^{\text{ref}}(s,\mathbf{a})\rvert\) | 在线混合网络与冻结的离线参考混合网络 |
| `ref_logprob` | \(-\sum_i \log \pi_{\mathrm{ref}}(a_i\mid s)\)，联合动作在离线参考下的负对数概率 | 冻结的离线参考网络 |

`disagree` 用的是在线网络与冻结离线参考在同一联合动作上的联合价值之差：两者分歧最大的候选即价值最不确定的候选。离线参考网络在采集数据时按已执行的动作序列并行展开，与 `global KL` 的参考分布取自同一条轨迹，二者一致。

### 2.3 抽样与 \(\varepsilon\) 的含义

\[
\pi_{\mathrm{exp}}(\mathbf{a}\mid s) = \frac{\exp\!\big(s(\mathbf{a})/\tau_{\mathrm{exp}}\big)}{\sum_{\mathbf{a}'\in C_t}\exp\!\big(s(\mathbf{a}')/\tau_{\mathrm{exp}}\big)},
\]

每一步以概率 \(\varepsilon\) 走一次探索步，否则全队执行贪心联合动作。探索步上贪心联合动作从支撑集里去掉（`joint_exclude_greedy`，默认 true），因此团队离开贪心联合动作的概率就是 \(\varepsilon\)，与逐个体 \(\varepsilon/N\) 规则在团队层面达到的偏离率同量级：两者的差别只在偏离的结构，不在偏离的频率。

### 2.4 与 global KL 的分工

`global KL` 在参数更新时把策略锚在离线参考分布上；\(\pi_{\mathrm{exp}}\) 在采集数据时在联合动作空间里试探。两者不共享参数，也不需要新的网络：候选集用在线的个体 \(Q_\theta^i\)，打分用混合网络，不确定性项用已有的冻结离线参考。

## 三、代码位置

| 文件 | 内容 |
|---|---|
| `qmix/joint_explore.py` | 候选集构造、联合价值打分、不确定性项、Boltzmann 抽样、统计量 |
| `qmix/policy.py` | `select_actions_eval` 的 joint 分支与 `_select_actions_joint` |
| `sage/variants.py` | `_PlainBase` 读取联合探索参数，`describe` 输出联合探索统计量 |
| `scripts/verify_joint_explore.py` | 机制检查 |
| `scripts/launch_sage_joint_explore.sh` | 启动脚本（固定 `CUDA_VISIBLE_DEVICES=4`） |
| `scripts/analyze_joint_explore.py` | 汇总胜率曲线与探索统计量 |

动作选择只在 epsilon 大于 0 时走联合分支，评测（epsilon 等于 0）仍走原来的逐队员 argmax 路径，因此 `evaluation/joint_action_match_rate`、`evaluation/greedy_action_disagree_rate` 等评测指标的口径不变。

## 四、配置项

写在配置的 sage 段：

| 键 | 默认 | 含义 |
|---|---|---|
| `explore_mode` | `uniform` | 取 `joint` 时启用联合探索 |
| `joint_top_k` | 2 | 每名队员保留的合法动作数 |
| `joint_max_candidates` | 512 | 候选集上限，超过则改用随机联合扰动 |
| `joint_candidate_mode` | `topk_product` | `topk_product` 或 `perturb` |
| `joint_perturb_samples` | 16 | 随机联合扰动的样本数 |
| `joint_temperature` | 1.0 | Boltzmann 温度 |
| `joint_score_norm` | `zscore` | 候选分数标准化 |
| `joint_unc_mode` | `disagree` | 不确定性项取法 |
| `joint_unc_beta` | 0.5 | 不确定性项权重 beta |
| `joint_ref_temperature` | 1.0 | `ref_logprob` 用的参考温度 |
| `joint_exclude_greedy` | true | 探索步是否去掉贪心联合动作 |

## 五、运行

启动脚本 `scripts/launch_sage_joint_explore.sh` 把四个臂都放在 4 号卡上并行运行，离线底座、`global KL`、回放比例、评测协议在四个臂之间相同，预算均为 1,000,000 环境步，每 20,000 步做 32 局贪心评测（与 2026-12-12 实验三的协议一致）。

| 臂 | 地图 | 种子 | 探索 | 目录 |
|---|---|---|---|---|
| `joint_3s_vs_5z` | 3s_vs_5z | 1、2 | 联合动作有向探索 | `checkpoints/joint_3s_vs_5z/seed1`、`seed2` |
| `joint_5m_vs_6m` | 5m_vs_6m | 1 | 联合动作有向探索 | `checkpoints/joint_5m_vs_6m/seed1` |
| `uniform_5m_vs_6m` | 5m_vs_6m | 1 | 独立 epsilon/N | `checkpoints/uniform_5m_vs_6m/seed1` |

3s_vs_5z 的独立 epsilon/N 对照已存在，未重跑：`checkpoints/exp3_base_3s_vs_5z/seed1` 与 `seed2`，离线底座、`global KL` 与协议与本次的联合臂相同。

离线底座：

| 地图 | checkpoint |
|---|---|
| 3s_vs_5z | `checkpoints/cfcql_offline_3s_vs_5z/seed1/ovmse_paper_seed1_best.pt` |
| 5m_vs_6m | `checkpoints/cfcql_offline_5m_vs_6m/seed1/ovmse_paper_seed1_best.pt` |

日志：`logs/sage_joint_explore/master.log`、`logs/sage_joint_explore/<arm>_seed<seed>.out`；训练日志与曲线在 `checkpoints/<arm>/seed<seed>/online.jsonl`。

## 六、机制检查

`scripts/verify_joint_explore.py` 的输出：

```
[ok] candidate set: 8 joint actions, agents changed per candidate [0, 1, 2, 3]
[ok] monotone mixer: the greedy joint action is the argmax of Q_tot over 32 candidates (Q_tot 3.0867 .. 6.4434)
[ok] Boltzmann: max prob 0.6081 at T=1 -> 0.9999 at T=0.1
[ok] fallback: 3**6 product replaced by 14 joint perturbations, 13 of them differ from greedy
[ok] uncertainty bonus: the disagreeing candidate gets the largest score
[ok] greedy exclusion: the greedy joint action gets zero mass and the other candidates keep their relative weights
all joint exploration checks passed
```

冒烟运行（3s_vs_5z，1,200 步）记录的联合探索统计量：

| 指标 | 第一个窗口 | 第二个窗口 |
|---|---|---|
| `explore/joint_triggered` | 0.9976 | 0.9920 |
| `explore/joint_deviated` | 0.9976 | 0.9920 |
| `explore/joint_n_changed` | 1.1873 | 1.1120 |
| `explore/joint_candidates` | 5.2530 | 4.7720 |
| `explore/joint_entropy` | 0.9257 | 0.7104 |
| `explore/joint_uncertainty` | 0.0000 | 3.9383 |
| `explore/joint_fallback` | 0.0000 | 0.0000 |

第一个窗口的 `joint_uncertainty` 为 0：此时在线网络与冻结离线参考逐位相同，两者对同一联合动作的联合价值没有分歧。

## 七、汇总

```bash
python scripts/analyze_joint_explore.py --root checkpoints --out logs/sage_joint_explore
```

输出 `joint_explore_summary.txt` 与 `joint_explore_summary.json`，包含每个臂每个种子的预算归一化胜率曲线面积、前 50 万步与末 50 万步平均胜率、达到冻结教师起始胜率的评测点比例，以及联合探索的触发率、偏离率、每步改动作的队员数、候选集大小。
