# SAGE 划分语义对照实验方案

> **文档性质**：本文是实验方案（plan），不是实验报告。`AGENTS.md` 的「报告写作规则」针对`documentation/experiment_reports/` 下的实验报告，本文档不受其约束。方案执行完另写报告。
>
> **日期**：2026-12-05
> **地图**：仅 `5m_vs_6m`。6h_vs_8z 上分组效应本身为 null（uniform − global = +0.0055 ± 0.0077，t=0.71），在那里做划分语义对照没有可解释的对象，不跑。
> **种子**：seed 1，与 2026-12-04 的 SAGE 验证套件一致。

---

## 0. 一句话目的

保持分组 KL 的全部机制不变，只替换「16 个组的划分方式」，判定 5m 上分组带来的收益是来自**划分的协作语义**，还是只来自**有 16 个组**这件事。

## 1. 待验证的问题与已有证据

已测结果（5m_vs_6m，seed 1，3M 步，`checkpoints/sage_val_*/seed1/online.jsonl`）：

| 对比 | 全程 | 中段 600k–2M |
|---|---|---|
| 分组 − 不分组（uniform − global） | +0.0242 ± 0.0070（t=3.47） | +0.0405 ± 0.0107（t=3.80） |
| 不分组 − 无保护（global − none） | −0.0006 ± 0.0073（t=−0.09） | −0.0136 ± 0.0115（t=−1.18） |
| 分组 − 无保护（uniform − none） | +0.0236 ± 0.0068（t=3.46） | +0.0269 ± 0.0111（t=2.44） |

证据缺口：`real` / `uniform` / `shuffle` 三个臂共用同一份 `discovery` 与 `skill_data`（同一划分），`shuffle` 只置换权重、不动划分。所以「分组 vs 不分组」测过，「划分本身」从未测过。

本方案补上这一格。

## 2. 三个臂

| 臂 | 划分来源 | 语义 | skill_data 文件 |
|---|---|---|---|
| **A** | held-out teammate 动作预测（现有） | 有协作语义 | 现有文件，不改 |
| **B** | 局部观测 k-means，k=16 | 无协作语义 | 新生成 |
| **C** | A 的标签全局置换 | 无语义 | 新生成 |

### 2.1 臂 A（现有，不改）

`checkpoints/sage_5m_vs_6m/seed1/sage_categorical_skill_data_seed1.pt`

张量内容（实测）：

```
version              str
episode_skills       torch.Size([5000, 71])  torch.int64
episode_resp         torch.Size([5000, 71])  torch.float32
execution_embeddings torch.Size([5000, 71, 32]) torch.float32
```

### 2.2 臂 C：全局置换标签

**这是最容易做错的一格。必须保边际分布。**

算法：

```python
import torch
src = torch.load(A路径, map_location="cpu", weights_only=False)
skills = src["episode_skills"].clone()            # (5000, 71) int64
valid  = dataset.filled[:, :-1, 0] > 0.5           # (5000, 70) bool，取自 load_vault_dataset
block  = skills[:, :-1]                            # (5000, 70)，全部消费者只用这一块
flat   = block[valid]                              # 一维，只含有效 transition
g      = torch.Generator().manual_seed(20261205)
perm   = torch.randperm(flat.numel(), generator=g)
block[valid] = flat[perm]                          # 原地置换
skills[:, :-1] = block
src["episode_skills"] = skills
torch.save(src, C路径)
```

要点：

- 置换范围是 `valid` 内的有效 transition，不是全部 355,000 个条目。`SkillReplay.__init__` 用 `valid & (labels == skill)` 建 `transition_pools`，KL 分组用 `base_mask = mask × offline_rows`，两者都只在有效 transition 上生效。
- 置换后每个 skill 的有效 transition 计数与 A **完全相同**，只有「哪个 transition 属于哪个 skill」被打乱。
- `episode_resp` 与 `execution_embeddings` 原样保留（见 2.4）。
- `skills[:, 70]` 那一列不动（所有消费者都用 `[:, :-1]`）。

**禁止用独立均匀赋值。** 若每个 transition 独立随机取 16 类之一，则 $p_z approx 1/16$，此时全局 KL $\sum_z p_z \mathrm{KL}_z$ 与分组 KL $\frac{1}{16}\sum_z \mathrm{KL}_z$ **在数学上恒等**，分组效应无法测量，对照失效。

### 2.3 臂 B：局部观测 k-means

特征：把一个时间步上全部智能体的局部观测拼成一个向量。

```python
# dataset.obs 形状 (5000, 71, 5, 55)；n_agents=5, obs_dim=55
feat = dataset.obs[:, :-1].reshape(5000, 70, -1)   # (5000, 70, 275)
X = feat[valid].cpu().numpy()                      # (N_valid, 275)，N_valid=135256
mu, sd = X.mean(0), X.std(0) + 1e-8
X = (X - mu) / sd                                  # 逐维 z-score，只用有效 transition 统计
```

聚类：`sklearn.cluster.KMeans(n_clusters=16, init="k-means++", n_init=10, random_state=20261205)`，`fit_predict(X)`，把簇号写回 `block[valid]`，其余同 2.2。

特征里**不含任何动作信息**（A 的全局编码器输入是 `state + 联合动作 one-hot`，B 只有观测），所以 B 无法编码「队友在做什么」。

### 2.4 三个臂必须保持完全相同的东西

| 项 | 值 | 原因 |
|---|---|---|
| `discovery_path` | `checkpoints/sage_5m_vs_6m/seed1/sage_categorical_discovery_seed1.pt` | `learner.n_skills` 来自 `discovery.n_skills`，必须保持 16 |
| `execution_embeddings` | A 的原值 | `runner.py:195` 校验形状；且见下方说明 |
| `episode_resp` | A 的原值 | 训练中不被使用（只存不读），保留以通过加载 |
| `n_skills` | 16 | 三臂必须同为 16 |
| 离线起点 | `checkpoints/dare_o2o_20261115/5m_vs_6m/offline/ovmse_paper_seed1.pt` | 同一离线教师 |
| 训练超参 | 与 `configs/sage_val_uniform_5m_vs_6m.yaml` 完全一致 | 只允许 skill_data 不同 |

**关于 `execution_embeddings`**：它在 `SAGELearner`（`sage/learner.py:149-165`）里被拼进 Q 网络输入，但**本实验用的 `DecoupledSAGELearner` 继承 `_PlainBase(QMIXBase, CQLLossMixin)`，走的是 `qmix/core.py:89-95` 的 `_forward_qs`，不使用嵌入**。离线教师 `fc1.weight` 形状 `(64, 72)` = 55（obs）+ 5（agent id）+ 12（上一动作），也印证没有 32 维嵌入通道。

所以嵌入在三个臂里都是惰性的，替换 `episode_skills` 就是替换 skill 影响训练的唯一通道。这条要在报告里写明：**本对照检验的是「KL 分组的划分语义」，不检验「skill 表示本身」**。检验后者需要重训离线教师，属于另一个更大的实验。

## 3. 前置检查（离线，零 GPU 成本）

三项全部通过才允许开跑。任何一项不通过，停下来报回，不要自行调整设计。

### 3.1 形状与字段

三个 `skill_data` 文件的 `version` / `episode_skills` / `episode_resp` / `execution_embeddings` 的形状、dtype 与 A 完全一致。

### 3.2 边际分布可比性

在有效 transition 上统计每个臂的 $p_z$，报告 $p_{max}$、$p_{min}$、有效 skill 数 $1/\sum p_z^2$。

参考值：

| 划分 | 有效 skill 数 | p_max | p_min |
|---|---|---|---|
| A（按 batch 实测，279 批） | 9.43 | 0.176 | 0.0003 |
| A（全部 355,000 条目，含 padding） | 8.62 | 0.2459 | 0.0014 |
| 独立均匀赋值（禁止） | 16.00 | 0.0625 | 0.0625 |

**通过条件**：B 的有效 skill 数落在 [7.0, 11.0]，且 $p_{min}$ 与 A 的比值在 [0.1, 10] 之内。C 必须在数值上与 A 完全一致（这是构造保证，用来验证代码写对了）。

不通过时的处理：B 偏离说明 k-means 的簇大小分布与 A 差太远，此时「语义」与「质量集中度」两个变量混在一起，实验无法解释。先报回，再决定是否换特征缩放或换 k。

### 3.3 语义质量操作检验

目的：确认三格在「标签能否预测队友动作」上确实有差别，否则对照没有操纵成功。

方法：三格各训一个同结构的解码器 $f(\text{局部观测}_i, \text{自身动作}_i, e_z) \to \text{队友动作}$（即 `sage/networks.py` 的 `SkillDecoder`），预算与 discovery 一致（5000 updates、batch 64、lr 5e-4），10% 回合留出，报告留出集重构损失。

A 的参考值（`checkpoints/sage_5m_vs_6m/seed1/offline.jsonl`，末 50 条均值）：`sage_discovery/reconstruction` = **0.9462**（首值 2.4779）。

**预期方向**：A 最低，B 居中，C 最高。若三格接近，说明「协作语义」这个操纵没有生效，后面的在线对照无论结果如何都不可解释。

## 4. 运行配置

### 4.1 基线

复制 `configs/sage_val_uniform_5m_vs_6m.yaml`，命名：

```
configs/sage_partA_teammate_5m_vs_6m.yaml
configs/sage_partB_obskmeans_5m_vs_6m.yaml
configs/sage_partC_permuted_5m_vs_6m.yaml
```

### 4.2 允许改的字段（每臂三个）

```yaml
system_name: SAGE-part{arm} 5m_vs_6m seed1
checkpoint_dir: checkpoints/sage_part{arm}_5m_vs_6m/seed1
log_path: checkpoints/sage_part{arm}_5m_vs_6m/seed1/online.jsonl
sage:
  skill_data_path: checkpoints/sage_part{arm}_5m_vs_6m/skill_data.pt
```

### 4.3 绝对不能改的字段

```yaml
t_max: 3000000                      # 见 4.4
seed: 1
batch_size: 128
batch_size_run: 8
buffer_size: 5000
test_interval: 10000
num_eval_episodes: 32
checkpoint_path: checkpoints/dare_o2o_20261115/5m_vs_6m/offline/ovmse_paper_seed1.pt
sage:
  variant: decouple
  weight_mode: uniform
  uniform_replay: true
  n_skills: 16
  latent_dim: 32
  segment_length: 10
  discovery_path: checkpoints/sage_5m_vs_6m/seed1/sage_categorical_discovery_seed1.pt
  offline_fraction_start: 0.5
  offline_fraction_end: 0.1
  early_fraction: 0.2
  protection_weight_start: 0.1
  protection_weight_end: 0.01
  eval_feedback: false
transfer:
  mode: continue
```

### 4.4 停止条件：不要改 t_max

**把 `t_max` 改成 1500000 或 2000000 会改变退火调度，实验变成另一个实验。** 调度公式（`sage/envelope.py`）：

- `offline_fraction(t_env, t_max)`：horizon = `t_max × early_fraction`，在 horizon 内从 0.5 线性降到 0.1。`t_max` 从 3M 改 2M，horizon 从 600k 变成 400k。
- `base_protection(t_env, t_max)`：在整个 `t_max` 上从 0.1 线性降到 0.01。`t_max` 改 2M，衰减快 1.5 倍。
- `update()` 里的阶段边界也用 `t_max`，但 `eval_feedback: false` 时直接 return，`gain` 恒为 1.0，这一项不受影响。

正确做法：**配置里 `t_max` 保持 3000000，在 `t_env ≥ 2,000,000` 时从外部终止进程**（日志每 10k 步写一次，终止后的 `online.jsonl` 是完整的）。或者在 `run_sage_online` 的循环条件里加一个独立的 `stop_at` 键，只影响终止判断、不传给 envelope 的任何调用。

### 4.5 臂 A 的可复用性判定

2026-12-04 的 `checkpoints/sage_val_uniform_5m_vs_6m/seed1/online.jsonl` 已经跑到 3M，但工作区在那之后有未提交改动（`git diff --stat`：`sage/runner.py` +69、`sage/variants.py` +150、`training/offline.py` +37、`training/online.py` +40、`utils/checkpoint.py` +88），其中包含 resume 支持。

复用判定（一次 300k 步的短跑）：

1. 用当前工作区跑臂 A 到 300k 步（约 30 个评估点）。
2. 与 12-04 日志的前 30 个评估点逐点比较 `evaluation/win_rate`。
3. **完全一致** → 代码路径未变，复用 12-04 的臂 A，只需新跑 B、C 两个臂。
4. **不一致** → 三个臂全部用当前工作区重跑。

开跑前先 `git commit` 当前工作区，把三臂固定在同一份代码上。

## 5. 统计协议（预注册，跑之前定死）

### 5.1 主终点

三臂的 `evaluation/win_rate` 序列，按**评估序号**对齐（各臂 `t_env` 有 10–200 步的偏移，不能按 `t_env` 精确求交），在预注册窗口 `[600,000, 2,000,000]` 上的配对差均值。

窗口依据：12-04 数据的分段分解（uniform − global）显示效应集中在 500k–2M，2M 之后衰减到测不出。

| 段 | mean | SE | t |
|---|---|---|---|
| 0–500k | −0.0006 | 0.0136 | −0.05 |
| 500k–1M | +0.0421 | 0.0190 | +2.21 |
| 1–1.5M | +0.0419 | 0.0161 | +2.60 |
| 1.5–2M | +0.0370 | 0.0180 | +2.06 |
| 2–2.5M | +0.0281 | 0.0200 | +1.40 |
| 2.5–3M | −0.0038 | 0.0147 | −0.26 |

### 5.2 检验

配对 t 检验，$t = \bar{d}/(s_d/\sqrt{n})$，$n$ 为窗口内配对点数（3M 运行在窗口内约 138 点，2M 截断同样约 138 点）。

配对差序列无自相关（12-04 数据实测：ACF lag1 = −0.12、lag2 = 0.03、lag3 = −0.01、lag5 = −0.05、lag10 = 0.03，积分自相关时间 τ = 1.0），朴素配对 t 检验有效，不需要自相关修正。

### 5.3 三个比较与判定

主比较 **A − C**（语义 vs 无语义）。次比较 A − B（协作语义 vs 观测语义）、B − C。

| 观察 | 判定 |
|---|---|
| A − C ≥ 0.03 且 t ≥ 2.0 | 划分的语义有收益 |
| A − C < 0.015，且 95% 区间上界 < 0.03 | 收益来自「有 16 个组」，与语义无关 |
| A − C ≥ 0.03 且 A − B < 0.015 | 收益来自语义，但观测聚类也能提供，不是协作特有 |
| A − B ≈ A − C 且两者都 ≥ 0.03 | 协作语义优于观测聚类 |
| 三个比较的区间互相重叠 | 证据不足 |

### 5.4 检出能力

12-04 配对差噪声 SD = 0.1204，每点约 10.1k 步。80% 功效、双侧 α=0.05（需 $|t| \ge 2.8$）：

| 要检出的效应 | 需要评估点数 | 需要步数 |
|---|---|---|
| 0.04 | 71 | ~0.7M |
| 0.03 | 126 | ~1.3M |
| 0.02 | 284 | ~2.9M |
| 0.01 | 1137 | ~11.5M（单 seed 不可达） |

跑到 2M 覆盖预注册窗口的全部 138 点，对 δ ≥ 0.03 有充足功效。若语义效应只有 0.02，单 seed 需要接近完整运行。

### 5.5 次要指标（都要报告）

- 每个 500k 段的配对差与 t 值（看效应的时间形态）。
- 等价提前量 $\Delta t = \Delta w / \text{斜率}$，斜率取窗口内平滑曲线（11 点滑动均值）的平均斜率；12-04 的对应值是 5m 上 +257k ± 67k 步。
- 达到 0.3 / 0.4 / 0.5 胜率阈值的时间（11 点滑动均值首次越过）。
- 每臂的 `sage/replay_mass_z*` 分布、`sage/protection_kl_z*` 分布、`sage/protection_weight`、`sage/offline_fraction`、`sage/protection_kl` 的分时段均值。
- `evaluation/q_bias`、`evaluation/joint_action_match_rate`、`evaluation/greedy_action_disagree_rate` 的分时段均值。

## 6. 交付物

| 路径 | 内容 |
|---|---|
| `checkpoints/sage_part{arm}_5m_vs_6m/skill_data.pt` | 三臂的 skill_data（B、C 新生成） |
| `configs/sage_part{arm}_5m_vs_6m.yaml` | 三臂配置 |
| `checkpoints/sage_part{arm}_5m_vs_6m/seed1/online.jsonl` | 三臂在线日志 |
| `scripts/make_partition_controls.py` | 生成 B、C 的 skill_data + 3.2 的边际分布表 |
| `scripts/check_partition_semantics.py` | 3.3 的操作检验 |
| `scripts/analyze_partition_control.py` | 5.1–5.5 的全部分析 |
| `documentation/experiment_reports/sage_partition_semantics_control_2026xxxx.md` | 实验报告（按 `AGENTS.md` 报告规则写） |

## 7. 实现检查表

给实现者的自检项，每一项都能在几分钟内验证：

1. 臂 C 的边际分布与臂 A **逐位相同**（不是近似相同）。若不同，置换范围写错了。
2. 置换只在 `valid` 内进行；`episode_skills[:, 70]` 未被改动。
3. 臂 B 的 `execution_embeddings` 与 `episode_resp` 与 A 完全相同（惰性字段，不要重新生成）。
4. 三个 `skill_data` 的 `episode_skills` 取值范围都是 `[0, 15]`，无 −1 或越界。
5. 三个 `skill_data` 的 `n_skills` 与 `discovery.n_skills` 一致（16）。
6. 配置里 `t_max: 3000000` 未被改动；停止靠外部终止或独立 `stop_at`。
7. `weight_mode: uniform`、`uniform_replay: true`、`variant: decouple`、`seed: 1` 未被改动。
8. 三臂的 `checkpoint_path` 指向同一个离线教师文件。
9. 运行开始后，先确认日志里 `sage_param/skill_data_path` 与 `sage_param/discovery_path` 是预期的值。
10. 三个臂的评估点数一致（约 138 点 @ 2M），且 `t_env` 起点都是 0。

## 8. 已知局限

- **单 seed**。跨 seed 方差无样本。若 A − C 的效应小于 0.02，需要补 seed 才能判定。
- **嵌入通道未测**。本对照只检验 KL 分组的划分语义，不检验 skill 表示本身（见 2.4）。
- **臂 B 的语义不是「零」**。局部观测的拼接仍含团队级信息（敌方距离等），只是不含动作信息。B 与 A 的差是「协作语义 − 观测语义」，不是「语义 − 无语义」。真正的无语义对照是 C。
- **6h 不跑**。6h 上分组效应本身为 null，划分语义对照在那里没有可解释的对象。
- **臂 B 的质量集中度可能与 A 不同**（3.2 的通过条件）。若偏离，「语义」与「质量集中度」两个变量未完全解耦，结论要在报告里按 3.2 的实测值限定。
