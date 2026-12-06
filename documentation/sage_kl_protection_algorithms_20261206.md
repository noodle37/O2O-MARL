# SAGE 两个 KL 保护算法与 skill discovery 的完整公式

来源：`sage/variants.py`（`DecoupledSAGELearner` / `GlobalKLLearner`）、`sage/categorical_discovery.py`、
`sage/envelope.py`、`sage/replay.py`、`sage/runner.py`，配置 `configs/sage_val_uniform_5m_vs_6m.yaml`、
`configs/sage_val_global_5m_vs_6m.yaml`（commit `8b2942e`）。

---

## 0. 公共记号与公共部件

| 记号 | 含义 | 取值（5m_vs_6m 验证臂） |
|---|---|---|
| $N$ | agent 数 | 5 |
| $\tau_t^i$ | agent $i$ 在第 $t$ 步的局部观测历史（GRU 隐状态所承载） | — |
| $Q_\theta^i(\tau_t^i, a)$ | 当前在线 agent 网络输出的个体 Q 值（`MarlcRNN`） | — |
| $Q_{\mathrm{ref}}^i(\tau_t^i, a)$ | **冻结参考**个体 Q 值：加载离线 checkpoint 后对 `q_network` 做深拷贝，全程 `eval()` + `requires_grad=False` | 离线 teacher `ovmse_paper_seed1.pt` |
| $\mathcal{A}_{\mathrm{legal}}(\tau_t^i)$ | 合法动作集（`avail_actions`） | — |
| $\alpha$ | softmax 温度 | 1.0 |
| $B$ | 训练批大小（离线行 + 在线行） | 128 |
| $m_t$ | 有效位掩码：`filled[:, :-1]`，并在终止后置零 | — |
| $m(t)$ | 批内离线 replay 占比 | $0.5 \to 0.1$ |
| $\eta(t)$ | 保护项系数 | 见各算法 |
| $K$ | skill 数 | 16 |

**批次构成**：离线批与在线批沿 batch 维拼接，离线行在前，`offline_bs` $= \mathrm{round}(B\cdot m(t))$，
在线行 $B - \mathrm{offline\_bs}$。因此行指示量

$$
o_b=\begin{cases}1, & b < \mathrm{offline\_bs}\\ 0, & \text{otherwise}\end{cases},
\qquad
\tilde{m}_{b,t}= m_{b,t}\cdot o_b
$$

只有 $\tilde{m}_{b,t}=1$ 的位置参与保护项（`variants.py:369-371`、`variants.py:625-627`）。

**两个 softmax 策略**（非法动作在 log-softmax 前填 $-10^9$，等价于概率 $\approx 0$）：

$$
\pi_{\mathrm{cur}}(a\mid\tau_t^i)=\frac{\exp\!\big(Q_\theta^i(\tau_t^i,a)/\alpha\big)}
{\sum_{a'\in\mathcal{A}_{\mathrm{legal}}(\tau_t^i)}\exp\!\big(Q_\theta^i(\tau_t^i,a')/\alpha\big)},
\qquad
\pi_{\mathrm{ref}}(a\mid\tau_t^i)=\frac{\exp\!\big(Q_{\mathrm{ref}}^i(\tau_t^i,a)/\alpha\big)}
{\sum_{a'\in\mathcal{A}_{\mathrm{legal}}(\tau_t^i)}\exp\!\big(Q_{\mathrm{ref}}^i(\tau_t^i,a')/\alpha\big)}
$$

**逐 transition 的 KL**（对 agent 与动作求和，方向为 $\mathrm{KL}(\pi_{\mathrm{ref}}\,\|\,\pi_{\mathrm{cur}})$）：

$$
\mathrm{KL}_t=\sum_{i=1}^{N}\sum_{a\in\mathcal{A}_{\mathrm{legal}}(\tau_t^i)}
\pi_{\mathrm{ref}}(a\mid\tau_t^i)
\Big[\log\pi_{\mathrm{ref}}(a\mid\tau_t^i)-\log\pi_{\mathrm{cur}}(a\mid\tau_t^i)\Big]
$$

**骨干损失**（两个算法共用）：QMIX + TD($\lambda$)，double-Q argmax（argmax 取自当前网络，估值取自 target 网络），$\gamma=0.99,\lambda=0.6$，target 每 200 episode 同步；在线阶段 CQL 权重为 0：

$$
\mathcal{L}_{\mathrm{TD}}=\frac{\sum_{b,t}\tilde{m}^{\mathrm{all}}_{b,t}\cdot\frac12\big(Q_{\mathrm{tot}}(\boldsymbol{\tau}_{b,t},\mathbf{u}_{b,t})-y_{b,t}\big)^2}
{\sum_{b,t}\tilde{m}^{\mathrm{all}}_{b,t}},
\qquad
\mathcal{L}=\mathcal{L}_{\mathrm{TD}}+\eta(t)\cdot\mathcal{L}_{\mathrm{protect}}
$$

其中 $\tilde{m}^{\mathrm{all}}$ 为不区分离线/在线的整批掩码。

**调度**（`SAGEEnvelope`）：离线占比在前 $20\%$ 训练内线性退火，之后保持；保护系数在全程线性退火：

$$
m(t)=0.5+(0.1-0.5)\cdot\mathrm{clip}\!\left(\frac{t}{0.2\,t_{\max}},0,1\right),
\qquad
\eta_{\mathrm{base}}(t)=\eta_0+(\eta_1-\eta_0)\cdot\mathrm{clip}\!\left(\frac{t}{t_{\max}},0,1\right)
$$

$\eta(t)=\eta_{\mathrm{base}}(t)\cdot g$，$g$ 为评估反馈增益；本组验证臂 `eval_feedback: false`，故 $g\equiv 1$。

---

## 1. 算法一：skill uniform KL 保护（`variant: decouple` + `weight_mode: uniform`）

### 1.1 步骤

1. **skill 标签**：离线数据每个 transition 带有冻结 discovery 给出的标签 $z_t\in\{0,\dots,K-1\}$（§3）。
2. **组内 masked 均值**：对每个 skill $z$，只在该批出现的 skill 上取平均

$$
\mathrm{KL}_z=\frac{\sum_{b,t:\,z_{b,t}=z}\tilde{m}_{b,t}\,\mathrm{KL}_{b,t}}
{\sum_{b,t:\,z_{b,t}=z}\tilde{m}_{b,t}},
\qquad z\in\mathcal{Z}_{\mathrm{present}}
$$

3. **等权求和 + detached scale 对齐**：uniform 臂对出现的 skill 用权重 $1$，再乘一个 stop-gradient 的标量，把总强度逐 batch 对齐到 real 臂

$$
\mathcal{L}_{\mathrm{protect}}^{\mathrm{uniform}}
= s\cdot\sum_{z\in\mathcal{Z}_{\mathrm{present}}}\mathrm{KL}_z,
\qquad
s=\mathrm{sg}\!\left(
\frac{\sum_{z\in\mathcal{Z}_{\mathrm{present}}} w_z\,\mathrm{KL}_z}
{\sum_{z\in\mathcal{Z}_{\mathrm{present}}}\mathrm{KL}_z}
\right)
$$

其中 $w_z\in[\rho_{\min},1]$ 是 **real 臂**的 contradiction 信号权重（`ContradictionSignal`，每 `signal_interval=100` 次更新一次：$w_z$ 由该 skill 的插入 TD 误差 EMA 与离线基线之比 $\sigma_z$ 取倒数并做 count shrinkage 得到）。$\mathrm{sg}(\cdot)$ 表示 stop-gradient：梯度只经 $\sum_z \mathrm{KL}_z$ 回传，$s$ 只决定总强度。

4. **总损失与系数**

$$
\mathcal{L}=\mathcal{L}_{\mathrm{TD}}+\eta(t)\cdot\mathcal{L}_{\mathrm{protect}}^{\mathrm{uniform}},
\qquad \eta_0=0.1,\ \eta_1=0.01
$$

### 1.2 逐样本权重含义

组内取平均再等权相加，等价于给每个离线 transition 赋权

$$
\omega_{b,t}=\frac{1}{\big|\{(b',t'):z_{b',t'}=z_{b,t}\}\big|}
$$

即**每个 skill 总权重相等、与组大小无关**；高频 skill 不再主导保护项。

### 1.3 同族对照臂（仅权重来源不同）

| `weight_mode` | 使用的权重 $\tilde{w}_z$ | scale |
|---|---|---|
| `real` | $\tilde{w}_z=w_z$ | 无（直接 $\sum_z w_z\mathrm{KL}_z$） |
| `uniform` | $\tilde{w}_z=1$ | $s=\mathrm{sg}\big(\sum w_z\mathrm{KL}_z / \sum \mathrm{KL}_z\big)$ |
| `shuffle` | $\tilde{w}_z=w_{\pi(z)}$（固定置换） | $s=\mathrm{sg}\big(\sum w_z\mathrm{KL}_z / \sum \tilde{w}_z\mathrm{KL}_z\big)$ |

uniform 臂的回放为 `uniform_replay: true`：离线行按 episode 均匀抽样（`rng.integers`），不使用 skill 加权回放；skill 标签只用于保护项分组。

---

## 2. 算法二：global KL 保护（`variant: globalkl` + `kl_mode: global`）

无 discovery、无 skill 回放、无 contradiction 信号；保护项是全部离线 transition 上的**单一 masked 均值**：

$$
\mathcal{L}_{\mathrm{protect}}^{\mathrm{global}}
=\frac{\sum_{b,t}\tilde{m}_{b,t}\,\mathrm{KL}_{b,t}}{\sum_{b,t}\tilde{m}_{b,t}}
=\frac{1}{N_{\mathrm{off}}}\sum_{(b,t)\in\mathrm{offline}}\mathrm{KL}_{b,t}
$$

$$
\mathcal{L}=\mathcal{L}_{\mathrm{TD}}+\eta(t)\cdot\mathcal{L}_{\mathrm{protect}}^{\mathrm{global}},
\qquad \eta_0=1.0,\ \eta_1=0.1
$$

`kl_mode: none` 时 $\mathcal{L}_{\mathrm{protect}}\equiv 0$（纯 TD，对照臂）。

### 2.1 两个算法的差别

| | skill uniform KL | global KL |
|---|---|---|
| 分组 | 按 skill 标签分 $K=16$ 组 | 不分组 |
| transition 权重 | $1/\text{组大小}$（组间等权） | $1/N_{\mathrm{off}}$（逐样本等权） |
| 批内总量 | $s\cdot\sum_z \mathrm{KL}_z$（$s$ 随批变化，detached） | $\mathrm{KL}_{\mathrm{global}}$ |
| 系数 $\eta$ | $0.1\to 0.01$ | $1.0\to 0.1$（约 10 倍，用于对齐平均强度） |
| 依赖 skill discovery | 是 | 否 |

---

## 3. skill 版本的 skill discovery 公式（`CategoricalSkillDiscovery`）

离线阶段训练一次后 `freeze()`，产物为 `discovery_path` 与 `skill_data_path`；训练设置：5000 次更新、每次 64 个 episode、Adam lr $5\times10^{-4}$、grad clip 10。

### 3.1 分窗与全局编码器

把每个 episode 的有效前缀切成不重叠的定长窗口，长度 $L=10$（`segment_length`）。窗口输入为全局状态与联合动作 one-hot 的拼接：

$$
x_t=\big[\,s_t,\ \mathrm{onehot}(u_t^1)\,\|\cdots\|\,\mathrm{onehot}(u_t^N)\,\big]
\in\mathbb{R}^{d_s+N|\mathcal{A}|}
$$

GRU 编码后做 masked mean pooling，再线性投影到 $K$ 个 logits，得到窗口级分类后验：

$$
h_{1:L}=\mathrm{GRU}(x_{1:L}),\qquad
\bar{h}_w=\frac{\sum_{t\in w} m_t h_t}{\sum_{t\in w} m_t},\qquad
q_\phi(z\mid w)=\mathrm{softmax}(W\bar{h}_w),\ z\in\{0,\dots,K-1\}
$$

### 3.2 离散化与 skill embedding

用 Gumbel-Softmax 硬采样（温度 $\tau=1.0$）得到 one-hot $z_w$，再查表得到 embedding：

$$
z_w=\mathrm{GumbelSoftmax}(\text{logits}_w,\ \tau=1.0,\ \text{hard}=\mathrm{True}),
\qquad e_w=z_w^\top E,\quad E\in\mathbb{R}^{K\times d},\ d=32
$$

### 3.3 held-out teammate 动作重构（主目标）

每个窗口随机抽一个 source agent $i$ 与一个不同的 target agent $j\neq i$（两者在窗口内逐时间步对齐）。解码器 `SkillDecoder`（GRU）以 source 的增广局部输入与 $e_w$ 为条件，预测 **target agent 的动作**：

$$
\tilde{o}_t^i=\big[\,o_t^i,\ \mathrm{onehot}(u_{t-1}^i),\ \mathrm{onehot}(i)\,\big]
$$

$$
\mathcal{L}_{\mathrm{rec}}
=\frac{\sum_{w}\sum_{t\in w} m_t\,
\big[-\log p_\psi\big(u_t^{j}\mid \tilde{o}_t^{i}, e_w\big)\big]}
{\sum_{w}\sum_{t\in w} m_t}
$$

即 masked 均值交叉熵。预测对象是"队友在给定自己观测与 skill 下会怎么做"，因此划分按协作结构而非状态外观形成。

### 3.4 正则项

**逐窗口后验对均匀分布的 KL**（权重 $\beta$）：

$$
\mathcal{L}_{\mathrm{prior}}
=\frac{1}{|\mathcal{W}|}\sum_{w}\sum_{z=0}^{K-1} q_\phi(z\mid w)
\big[\log q_\phi(z\mid w)+\log K\big]
=\frac{1}{|\mathcal{W}|}\sum_w \mathrm{KL}\big(q_\phi(\cdot\mid w)\,\|\,\mathcal{U}(K)\big)
$$

**边际使用率对均匀分布的 KL**（权重 `usage_weight` $=0.01$，防码本坍塌）：

$$
\bar{p}_z=\frac{1}{|\mathcal{W}|}\sum_w q_\phi(z\mid w),\qquad
\mathcal{L}_{\mathrm{usage}}
=\sum_{z=0}^{K-1}\bar{p}_z\big[\log\bar{p}_z+\log K\big]
=\mathrm{KL}\big(\bar{p}\,\|\,\mathcal{U}(K)\big)
$$

### 3.5 局部蒸馏项（权重 `lambda_local` $=1.0$）

局部编码器（GRUCell，输入同 $\tilde{o}_t^i$）输出 $q_\omega(z\mid\tilde{o}_t^i)$，在窗口内 source agent 的 token 上对齐全局后验。默认 `local_objective: kl`：

$$
\mathcal{L}_{\mathrm{local}}
=\frac{\sum_{w}\sum_{t\in w} m_t
\sum_{z} \mathrm{sg}\big(q_\phi(z\mid w)\big)
\big[\log \mathrm{sg}\big(q_\phi(z\mid w)\big)-\log q_\omega(z\mid\tilde{o}_t^i)\big]}
{\sum_{w}\sum_{t\in w} m_t}
$$

`local_objective: hard` 时改为硬标签负对数似然，$z_w^\ast=\arg\max_z q_\phi(z\mid w)$：

$$
\mathcal{L}_{\mathrm{local}}^{\mathrm{hard}}
=\frac{\sum_{w}\sum_{t\in w} m_t\big[-\log q_\omega(z_w^\ast\mid\tilde{o}_t^i)\big]}
{\sum_{w}\sum_{t\in w} m_t}
$$

### 3.6 总目标

$$
\boxed{\ \mathcal{L}_{\mathrm{disc}}
=\mathcal{L}_{\mathrm{rec}}
+\beta\,\mathcal{L}_{\mathrm{prior}}
+\lambda_{\mathrm{usage}}\,\mathcal{L}_{\mathrm{usage}}
+\lambda_{\mathrm{local}}\,\mathcal{L}_{\mathrm{local}}\ }
$$

验证臂取值：$\beta=0.0$（关闭）、$\lambda_{\mathrm{usage}}=0.01$、$\lambda_{\mathrm{local}}=1.0$、$\tau=1.0$、$K=16$、$L=10$、$d=32$。

### 3.7 打标签与回放池

训练完成后冻结，对每个窗口取

$$
z_w^\ast=\arg\max_z q_\phi(z\mid w),\qquad r_w=\max_z q_\phi(z\mid w)
$$

窗口内所有 transition 共享同一标签（`episode_skills`），padding 位置复制最后一个有效标签；$r_w$ 存为 `episode_resp`。回放池为每个 skill 收集全部有效 transition：

$$
\mathcal{P}_z=\{(b,t): \mathrm{filled}_{b,t}=1,\ z_{b,t}=z\}
$$

`SkillReplay.probabilities` 给出按权重（带下限 $\rho_{\min}=0.01$）的 skill 采样分布

$$
P(z)=\frac{\max(w_z,\rho_{\min})\cdot\mathbb{1}[|\mathcal{P}_z|>0]}
{\sum_{z'}\max(w_{z'},\rho_{\min})\cdot\mathbb{1}[|\mathcal{P}_{z'}|>0]}
$$

再在 $\mathcal{P}_z$ 内均匀抽 transition。uniform 验证臂关闭该加权（`uniform_replay: true`），改为按 episode 均匀抽样。

### 3.8 与保护项的接口

discovery 只通过 $z_{b,t}$ 进入算法一：分组取均值 $\mathrm{KL}_z$、等权求和、detached scale。`execution_embeddings`（局部后验均值与 $E$ 的乘积）在 `decouple` 变体中不参与执行条件化。

---

## 4. 实现位置

| 内容 | 位置 |
|---|---|
| 逐 transition KL、masked softmax | `sage/variants.py:352-372`（decouple）、`sage/variants.py:609-630`（globalkl） |
| 组内均值、等权与 detached scale | `sage/variants.py:373-411` |
| global 单一 masked 均值 | `sage/variants.py:630-634` |
| TD($\lambda$) + 保护项合成 | `sage/variants.py:147-231` |
| 调度 | `sage/envelope.py` |
| discovery 前向与损失 | `sage/categorical_discovery.py:199-282` |
| 打标签、回放池 | `sage/categorical_discovery.py:298-320`、`sage/replay.py` |
| discovery 离线训练循环 | `sage/runner.py:127-220` |
| 实验结论 | `documentation/experiment_reports/sage_uniform_results_20261204.md`、`documentation/kl_grouping_experiment_20261205.md` |
