# MARL_code — OVMSE / CFCQL (O2O MARL)

论文复现：QMIX + CFCQL/MACQL + 在线 OVMSE（arXiv:2410.19450），离线数据来自 OG-MARL Vault，在线在 SMAC 上微调。

## 环境准备

1. Python 3.10+，建议使用独立虚拟环境或 Conda。
2. 安装依赖：

```bash
cd MARL_code
pip install -r requirements.txt
```

3. **StarCraft II**（SMAC 必需）：安装 SC2 并设置 `SC2PATH`。参见 [SMAC 文档](https://github.com/oxwhirl/smac)。

4. 可选环境（仅在配置中使用对应 `task.env` 时需要）：
   - `smacv2` → 安装 SMACv2
   - `flatland` → `flatland-rl`
   - `mamujoco` / `gymnasium_mamujoco` → MuJoCo 与对应包
   - `mpe` / `rware` → 见 `envs/custom/` 内说明

## 目录说明

| 路径 | 说明 |
|------|------|
| `train.py` | 训练入口 |
| `configs/` | 场景 yaml（`2s3z`、`5m_vs_6m` 等） |
| `ovmse/` | 算法：QMIX、CQL、OVM、策略 |
| `dskt/` `dpd/` `crp/` `damt/` | 双层选择性知识迁移四方案（见下） |
| `dare/` | DARE：样本级约束松弛（arXiv:2511.03828） |
| `training/` | 离线/在线训练循环 |
| `data/` | Vault 下载与 episode 数据集 |
| `envs/` | 多环境封装（默认 SMACv1） |
| `utils/` | 路径、checkpoint、日志 |
| `vaults/` | 自动下载的离线数据（git 忽略） |
| `checkpoints/` | 模型保存（git 忽略） |

相对路径（如 `checkpoints/...`）均解析到 **项目根目录**，与当前工作目录无关。

## 训练

离线（首次会自动从 Hugging Face 下载 Vault）：

```bash
python train.py --config configs/5m_vs_6m.yaml
```

在线（需先完成离线并得到 checkpoint）：

```bash
python train.py --config configs/5m_vs_6m.yaml phase=online
```

Hydra 风格覆盖示例：

```bash
python train.py --config configs/2s3z.yaml seed=2 system.device=cpu
```

## 量化 M 的影响（Controlled Beacon 受控实验）

`grid_sync` 是一个只有"智能体数量 M"会变的离散协作任务：每个智能体回到自己的目标格，
团队在**所有智能体同时到位**时得分。M=1 走的是同一套代码路径，因此就是单智能体 O2O RL 对照。

```bash
# 1. 离线数据（脚本化行为策略，M 间技能对齐）
python scripts/gen_grid_sync_offline.py --n-agents 1 2 4 8 --episodes 1024 --deviation 0.25

# 2. 主实验：offline / online_o2o / online_scratch 三臂，4 个 M × 3 seed（1 号卡）
nohup bash scripts/launch_grid_sync_m_sweep.sh > logs/grid_sync_m/master.log 2>&1 &

# 2b. 在线阶段的第二种探索协议（ε 随预算缩放，仓库 OVMSE 的顺序探索）
nohup bash scripts/launch_grid_sync_m_sweep_flat.sh > logs/grid_sync_m/master_flat.log 2>&1 &

# 3. 真实 SMAC vault 的联合动作覆盖率（用同一批 episode 的前 k 个智能体做嵌套子集）
python scripts/measure_joint_coverage.py --sources smac grid

# 4. 离线先验的机制诊断 + 离线 Q 在联合动作流形之外的标定 + 汇总出图
python scripts/diagnose_grid_sync_offline.py --agents 1 2 4 8 --seeds 1
python scripts/probe_q_surface.py --agents 1 2 4 8 --seeds 1 --device cpu
python scripts/analyze_grid_sync_m.py
```

设计文档：`documentation/grid_sync_m_scaling_experiment.md`
结果报告：`documentation/experiment_reports/m_scaling_o2o_marl.md`

## DARE（样本级约束松弛）

把 arXiv:2511.03828 的 DARE 接到本框架的离散多智能体 O2O 流程上：在线微调时，
保留保守约束的不再由"数据来自哪里"决定，而由"它像不像离线行为"决定。
迁移设计见 `documentation/dare_o2o_marl_migration.md`。

```bash
# 交换规则对照原文定理的数值校验
python scripts/verify_dare_exchange.py

# 2s3z + 5m_vs_6m，三臂（uniform / origin / dare），两卡并行
nohup bash scripts/launch_dare_o2o.sh > logs/dare_o2o/master.log 2>&1 &

# 汇总曲线与机制诊断
python scripts/analyze_dare_o2o.py --run-root checkpoints/dare_o2o_<tag>
```

## 双层选择性知识迁移家族（DSKT / DPD / CRP / DAMT）

同一个问题——offline 学到的知识，哪些还值得迁移到 online——的四种替代实现。
四者共用「冻结 offline teacher + 可训练 online QMIX + 两个非参数化复用权重 + 两个相对偏好迁移 loss」，
不引入任何额外可训练网络。算法逻辑各写各的包，互不覆盖。

| `learner_type` | Individual Knowledge | Team Knowledge |
|---|---|---|
| `dskt` | Action Ranking | Joint Action Ranking |
| `dpd` | Preference Distribution | Joint Preference Distribution |
| `crp` | Action Ranking | Agent Contribution Profile |
| `damt` | Adaptive Margin | Joint Margin |

```bash
# 离线：产出冻结 teacher（每个方案各跑一次）
python train.py --config configs/dskt_grid_sync_m2.yaml phase=offline
python train.py --config configs/dpd_grid_sync_m2.yaml  phase=offline
python train.py --config configs/crp_grid_sync_m2.yaml  phase=offline
python train.py --config configs/damt_grid_sync_m2.yaml phase=offline

# 在线：载入 teacher 并做选择性迁移
python train.py --config configs/dskt_grid_sync_m2.yaml phase=online

# 数值验证（各方案的机制本身）
python scripts/verify_dskt_transfer.py
python scripts/verify_dpd_transfer.py
python scripts/verify_crp_transfer.py
python scripts/verify_damt_transfer.py
python scripts/verify_transfer_family.py
```

方案说明与对比见 `documentation/transfer_qmix_family.md`。

## WandB

默认项目名见 yaml 中的 `wandb_project`。首次使用需 `wandb login`。
