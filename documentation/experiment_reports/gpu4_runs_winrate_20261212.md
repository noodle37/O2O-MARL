# 4 号卡（CUDA_VISIBLE_DEVICES=4）运行任务的胜率汇总

日期：2026-12-12
统计口径：各臂训练日志中的 `evaluation/win_rate`，每次评估 `num_eval_episodes: 32`（分辨率 0.03125），`test_interval: 10000`。

## 一、队列与臂

| 队列 | 启动脚本 | 算法 | 地图 | 预算 | 退出码 |
|---|---|---|---|---|---|
| A 离线串行 | `scripts/launch_cfcql_offline_serial.sh` | CFCQL（`learner_type: ovmse_paper`） | 3s_vs_5z / 5m_vs_6m / 6h_vs_8z | t_max 10,000,000 | 0 / 0 / 0 |
| B 在线并行 | `scripts/launch_cfcql_online_parallel.sh` | OVMSE（`transfer/mode=ovmse`） | 3s_vs_5z / 5m_vs_6m / 6h_vs_8z | t_max 3,000,000 | 0 / 0 / 143 |
| C 在线单臂 | `scripts/launch_sage_prior_mix_6h_vs_8z.sh` | SAGE `globalkl` + prior-mix | 6h_vs_8z | t_max 3,000,000 | 0 |

队列 B 的 6h_vs_8z 臂在 2026-12-11 15:43 前后收到 SIGTERM 停止（t_env=1,066,688），队列 C 于 2026-12-11 16:04:53 在同一张卡启动。停止前的 checkpoint 保留在 `checkpoints/cfcql_online_6h_vs_8z/seed1/`。

## 二、胜率数据

### 队列 A：CFCQL 离线预训练

| 地图 | 评估次数 | 最后 t_env | 最后 win_rate | 最好 win_rate（t_env） | 后半段均值 | 最后 20 次均值 |
|---|---|---|---|---|---|---|
| 3s_vs_5z | 334 | 10,014,747 | 0.3438 | 0.4375（8,662,297） | 0.1808 | 0.2281 |
| 5m_vs_6m | 964 | 10,002,211 | 0.2188 | 0.5000（5,014,216） | 0.2454 | 0.2594 |
| 6h_vs_8z | 945 | 10,001,298 | 0.4375 | 0.8125（8,382,255） | 0.3841 | 0.4422 |

### 队列 B：OVMSE 在线微调

| 地图 | 评估次数 | 最后 t_env | 最后 win_rate | 最好 win_rate（t_env） | 后半段均值 | 最后 20 次均值 | 状态 |
|---|---|---|---|---|---|---|---|
| 3s_vs_5z | 271 | 2,993,208 | 0.6875 | 0.6875（2,993,208） | 0.4609 | 0.5109 | 完成 |
| 5m_vs_6m | 298 | 2,991,273 | 0.5625 | 0.8750（2,426,283） | 0.6277 | 0.6531 | 完成 |
| 6h_vs_8z | 107 | 1,066,688 | 0.5625 | 0.7188（670,810） | 0.5179 | 0.5547 | SIGTERM 停止（预算的 35.6%） |

### 队列 C：SAGE global-KL + prior-mix

| 地图 | 评估次数 | 最后 t_env | 最后 win_rate | 最好 win_rate（t_env） | 后半段均值 | 最后 20 次均值 | 状态 |
|---|---|---|---|---|---|---|---|
| 6h_vs_8z | 297 | 3,000,226 | 0.6875 | 0.9375（2,907,826） | 0.6722 | 0.7391 | 完成 |

队列 C 的离线底座是 `checkpoints/cfcql_offline_6h_vs_8z/seed1/ovmse_paper_seed1_best.pt`，即队列 A 中该地图离线胜率最好（0.8125）的 checkpoint。

## 三、产物

| 臂 | 目录 | 主要文件 |
|---|---|---|
| A / 3s_vs_5z | `checkpoints/cfcql_offline_3s_vs_5z/seed1/` | `offline.jsonl`、`ovmse_paper_seed1_best.pt`、`ovmse_paper_seed1.pt` |
| A / 5m_vs_6m | `checkpoints/cfcql_offline_5m_vs_6m/seed1/` | 同上 |
| A / 6h_vs_8z | `checkpoints/cfcql_offline_6h_vs_8z/seed1/` | 同上 |
| B / 3s_vs_5z | `checkpoints/cfcql_online_3s_vs_5z/seed1/` | `online.jsonl`、`ovmse_paper_online_ovmse_seed1.pt` |
| B / 5m_vs_6m | `checkpoints/cfcql_online_5m_vs_6m/seed1/` | 同上 |
| B / 6h_vs_8z | `checkpoints/cfcql_online_6h_vs_8z/seed1/` | `online.jsonl`、`online_seed1_last.pt`（无 final `.pt`） |
| C / 6h_vs_8z | `checkpoints/sage_val_prior_mix_6h_vs_8z/seed1/` | `online.jsonl`、`sage_globalkl_online_seed1_best.pt`、`sage_globalkl_online_seed1.pt` |

日志：`logs/cfcql_offline_serial/`、`logs/cfcql_online_parallel/`、`logs/sage_prior_mix_6h_vs_8z/`，每个目录下有 `master.log`、`<map>_seed1.out`、`.pid`、`.rc`。

## 四、数据来源

- `checkpoints/cfcql_offline_{3s_vs_5z,5m_vs_6m,6h_vs_8z}/seed1/offline.jsonl`
- `checkpoints/cfcql_online_{3s_vs_5z,5m_vs_6m,6h_vs_8z}/seed1/online.jsonl`
- `checkpoints/sage_val_prior_mix_6h_vs_8z/seed1/online.jsonl`
- 各 `logs/*/` 目录下的 `<map>_seed1.out` 与 `master.log`

这些臂没有 640 回合评估产物，表中胜率全部来自训练期内的 32 回合评估。
