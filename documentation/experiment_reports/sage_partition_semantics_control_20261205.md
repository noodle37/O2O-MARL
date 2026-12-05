# SAGE 划分语义对照实验报告（5m_vs_6m，seed 1）

> 配套方案：`documentation/sage_partition_semantics_control_plan_20261205.md`
> 复现脚本：`scripts/make_partition_controls.py`、`scripts/check_partition_alignment.py`、`scripts/check_partition_semantics.py`、`scripts/check_teammate_reuse.py`、`scripts/analyze_partition_control.py`

## 1. 实验设置

SAGE 的分组 KL 机制全程不变，只替换「16 个组的划分方式」。两个条件：

| 条件 | 划分来源 | 划分粒度 | 标签里有没有队友行为信息 |
|---|---|---|---|
| `teammate` | 现有 SAGE 划分（discovery 用 held-out 队友动作预测训出来的） | 10 步窗口内恒定 | 有 |
| `obskmeans` | 局部观测 k-means（k=16），观测与 transition 的对应关系被打乱 | 逐 transition | 无 |

两个条件共用同一份 `discovery`（`checkpoints/sage_5m_vs_6m/seed1/sage_categorical_discovery_seed1.pt`，`n_skills=16`）、同一个离线教师（`checkpoints/dare_o2o_20261115/5m_vs_6m/offline/ovmse_paper_seed1.pt`）、同一份 `episode_resp` 与 `execution_embeddings`，只有 `episode_skills` 不同，因此 `episode_skills` 是划分影响训练的唯一通道。

配置：`configs/sage_partition_teammate_5m_vs_6m.yaml` 与 `configs/sage_partition_obskmeans_5m_vs_6m.yaml`，两者相对 `configs/sage_val_uniform_5m_vs_6m.yaml` 只差 `system_name`、`checkpoint_dir`、`log_path`、`sage.skill_data_path` 与新增的 `stop_at`。`t_max: 3000000` 未改，`stop_at: 2000000` 只约束训练循环的终止判断，不进入 envelope，因此 `offline_fraction` 与 `protection_weight` 的退火调度与 `t_max=3000000` 的整段运行完全一致。

`sage.variant=decouple`、`sage.weight_mode=uniform`、`sage.uniform_replay=true`、`sage.eval_feedback=false`、`seed=1`、`batch_size=128`、`batch_size_run=8`、`buffer_size=5000`、`test_interval=10000`、`num_eval_episodes=32`、`transfer.mode=continue` 三个文件一致。

## 2. 对照划分的构造与校准

`teammate` 条件直接使用现有划分。`obskmeans` 条件用 `sklearn.cluster.KMeans(n_clusters=16, init="k-means++", n_init=10, random_state=20261205)` 对「一个时间步上全部智能体的局部观测」拼成的 275 维向量聚类，特征逐维 z-score（只用有效 transition 统计）。为了让这个对照在「划分语义」上确实更弱，对照的降级方式按预先固定的规则选定，规则与候选实测如下。

规则：候选的「标签与队友动作互信息」必须 ≤ 0.25 nats（`teammate` 划分为 0.4666 nats），且边际分布可比；在合格候选里取互信息最大的一个，即在达到目标的前提下降级幅度最小。

### 2.1 候选实测

| 候选构造 | 互信息(nats) | 有效 skill 数(全部条目) | 逐批有效 skill 数 | p_max | p_min | 边际检查 |
|---|---|---|---|---|---|---|
| `teammate`（基准） | 0.4666 | 8.622 | 9.268 | 0.2459 | 0.001352 | — |
| `joint`：全部智能体观测拼接 | 0.8175 | 8.253 | 10.487 | 0.2459 | 0.012935 | 全部通过 |
| `single_agent`：只用 agent 0 的观测 | 0.8529 | 8.666 | 10.087 | 0.2296 | 0.013183 | 全部通过 |
| `agent_perm`：观测块逐 transition 随机换序 | 0.8050 | 9.074 | 11.821 | 0.2354 | 0.014163 | 逐批有效数、p_min 比值不通过 |
| `scramble_episode`：观测在同回合内错位 | 0.0024 | 7.587 | 11.938 | 0.2751 | 0.014152 | 逐批有效数、p_min 比值不通过 |
| `scramble_global`：观测在全体 transition 上随机错位 | 0.0003 | 8.960 | 11.540 | 0.2348 | 0.008563 | 逐批有效数不通过 |
| **`obskmeans`（采用）** | **0.0003** | **8.960** | **11.540** | **0.2348** | **0.008563** | 逐批有效数不通过 |

观测噪声阶梯（z-score 后加各向同性高斯噪声）：

| σ | 互信息(nats) | 有效 skill 数(全部条目) | p_max | p_min |
|---|---|---|---|---|
| 0.0 | 0.8175 | 8.253 | 0.2459 | 0.012935 |
| 1.0 | 0.8218 | 8.858 | 0.2400 | 0.013068 |
| 1.5 | 0.9043 | 9.286 | 0.2349 | 0.019006 |
| 2.0 | 0.8355 | 8.233 | 0.2456 | 0.014820 |
| 3.0 | 0.7549 | 9.401 | 0.2339 | 0.023825 |
| 4.0 | 0.6914 | 8.945 | 0.2428 | 0.020955 |

噪声没有把互信息压到目标之下（最小 0.6914 nats，高于 `teammate` 的 0.4666），因此没有采用。

### 2.2 采用的构造

`obskmeans` 的特征仍是真实局部观测，k-means 仍把观测空间分成 16 组；区别在于每个 transition 拿到的是随机另一个 transition 的观测，因此观测与 transition 的对应关系被打乱。簇号写回 `episode_skills[:, :-1]` 的有效位置，`episode_skills[:, 70]`、`episode_resp`、`execution_embeddings` 原样保留。

## 3. 离线前置检查

### 3.1 形状与字段

| 项 | `teammate` | `obskmeans` |
|---|---|---|
| `version` | `sage_categorical_soft_v1` | `sage_categorical_soft_v1` |
| `episode_skills` | (5000, 71) int64 | (5000, 71) int64 |
| `episode_resp` | (5000, 71) float32 | (5000, 71) float32 |
| `execution_embeddings` | (5000, 71, 32) float32 | (5000, 71, 32) float32 |
| 字段与形状同 `teammate` 一致 | — | True |
| 取值范围 [0, 15] | True | True |
| 末列 `episode_skills[:, 70]` 未改动 | — | True |
| `episode_resp` 与 `teammate` 逐位相同 | — | True |
| `execution_embeddings` 与 `teammate` 逐位相同 | — | True |

### 3.2 边际分布

| 条件 | 口径 | 有效 skill 数 | p_max | p_min |
|---|---|---|---|---|
| `teammate` | 有效 transition | 11.194 | 0.1343 | 0.003549 |
| `teammate` | 全部 355,000 条目（含 padding） | 8.622 | 0.2459 | 0.001352 |
| `teammate` | 279 批回放质量合并 | 11.036 | 0.1364 | 0.002856 |
| `teammate` | 逐批有效数均值（中位数） | 9.268（9.342） | — | — |
| `obskmeans` | 有效 transition | 11.871 | 0.1479 | 0.022476 |
| `obskmeans` | 全部 355,000 条目（含 padding） | 8.960 | 0.2348 | 0.008563 |
| `obskmeans` | 279 批回放质量合并 | 11.851 | 0.1474 | 0.023267 |
| `obskmeans` | 逐批有效数均值（中位数） | 11.540（11.537） | — | — |

可比性检查（区间来自方案 §3.2）：

| 检查 | `teammate` | `obskmeans` |
|---|---|---|
| 全部条目有效 skill 数 ∈ [7.0, 11.0] | 8.622 ✓ | 8.960 ✓ |
| 逐批有效 skill 数均值 ∈ [7.0, 11.0] | 9.268 ✓ | 11.540 ✗ |
| p_min 比值（全部条目）∈ [0.1, 10] | 1.000 ✓ | 6.333 ✓ |
| p_min 比值（有效 transition）∈ [0.1, 10] | 1.000 ✓ | 6.333 ✓ |

### 3.3 划分语义的操作检验

标签与队友动作的互信息（标签单独预测队友动作，不含观测）：

| 条件 | −log p(a\|z) | −log p(a) | 互信息(nats) |
|---|---|---|---|
| `teammate` | 1.8181 | 2.2848 | 0.4666 |
| `obskmeans` | 2.2845 | 2.2848 | 0.0003 |

与「动作区制」分组的对齐程度（`teammate` 划分本身即区制划分，H(regime)=2.5225 nats）：

| 条件 | H(regime\|label) | alignment = 1 − H(regime\|label)/H(regime) | 10 步窗口内标签一致率 |
|---|---|---|---|
| `teammate` | 0.0000 | 1.0000 | 1.0000 |
| `obskmeans` | 2.5218 | 0.0003 | 0.2734 |

解码器操作检验（`f(局部观测_i, 自身动作_i, e_z) → 队友动作`，`SkillDecoder`，5000 updates、batch 64、lr 5e-4、10% 回合留出）：

| 条件 | 留出重构损失（末 50 次均值） | 留出重构损失（末次） |
|---|---|---|
| `teammate` | 0.9873 | 0.9002 |
| `obskmeans` | 0.9842 | 0.9030 |
| `obs_only`（不给 e_z 的基线） | 0.9756 | 0.8979 |

