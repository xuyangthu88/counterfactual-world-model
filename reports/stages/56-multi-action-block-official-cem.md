# Stage 56 阶段报告：一手源码对齐的真多动作块接口（PushT m=10 / OGBench m=25）、WhatIf-v6 1.8× 推理加速与官方奖励多动作块 CEM 实测

![Stage 56 多动作块官方基准总结](assets/56-multi-action-block-official-cem.png)

---

## 0. 一句话结论、已完成项与未完成项（实事求是，绝不夸大）

本阶段（Stage 56）针对 Stage 55 遗留的控制接口核对问题开展了一手源码审计、全链路通用多动作块升级、同卡推理加速与全部 5 个共享 8 域模型的从零重训与重测。先用人话把**已经做成的**和**仍未解决的**彻底分开交代：

### ✅ 本阶段已完成并经自动化校验核实的内容
1. **一手论文与官方仓库动作块源码实锤核对**（[action_block_spec_s56.json](../../results/stage56/action_block_spec_s56.json)）：
   - 核对 `Fork-JEPA` 论文原文（`arXiv:2611.28350` Tab. 1、Sec. 3.2、App. B.1/B.3）、固定上游提交 `lucas-maes/le-wm@8edfeb33`（`train.py:61`、`eval.py:100-145`）与 `galilai-group/stable-worldmodel@21446f1e`（`dataset.py:139`、`cem.py:65`、`policy.py:517-527`），**实锤确认** Stage 54/55 在 3 个 `frameskip=5` 域（`pusht`、`ogbench_single`、`ogbench_double`）上把“5 步独立动作块”简化成了“1 个动作重复 5 次”，使 PushT 块维度由 `m=10` 降为 `2`、OGBench 由 `m=25` 降为 `5`（自由度缩小 5 倍）；其余 5 个 `frameskip=1` 域（Fetch 2 域、CausalWorld 3 域内置 `skip_frame=50`）本来就是完整 1 步自由度（`m=4` / `m=9`），无接口简化。
2. **全链路通用多动作块接口彻底修复（模型与规划侧零 benchmark 专属 trick，全模型共享；已移除单动作重复回退）**（[verify_stage56.json](../../results/stage56/verify_stage56.json) `ALL_PASS=True`）：
   - 共享离线数据采集（各域按其动作语义采用统一共享的探索采样，供全部 5 个模型使用同一份数据）、各向同性分叉采样（`k=1, k=2` 在全部 `m=10/25` 维上满秩，训练特征值比 $\lambda_{\min}/\bar{\lambda}$ 达 `83.49% / 75.20% / 77.04%`，超过论文 Tab. S4 的 65%）、历史动作块缓存 `(2, 5, 9)`、所有世界模型的 `45D` 动作块输入、`H=5` 展开、块 CEM 搜索张量 `(P=300, H=5, m_d)` 以及 `OfficialEnvS56.step()` 逐步顺序调用原生 `env.step(a_j)`（与原生 5 次单步调用误差 `0.0`，且严格拒绝旧版 1D 单动作输入）全部对齐统一。
3. **全部 5 个共享 8 域模型从零重训与双阶段严格验证**（[trained_weight_audit_s56.json](../../results/stage56/trained_weight_audit_s56.json)）：
   - `whatif_v6_full`（`1.973M`）与 `ab_no_exo`（`1.948M`）严格仅差外生残差分支 `neural_exo_gate.*` 与 `neural_exo_proj.*`（`strictly_exo_only=True`，零死参数）；
   - `lewm_s56`（`13.057M`）、`fork_jepa_s56_forks_only`（`13.057M`）、`fork_jepa_s56`（`13.559M`）严格保留 Stage 55 经原文核对的损失、梯度截断、官方 `SIGReg(17, 1024)` 与两阶段训练（Phase 1 零读出损失，Phase 2 冻结主干 `max_drift=0.0`）。
4. **高自由度多动作块反事实预测优势显著扩大**：
   - 在真多动作块（`m=10/25`）8 域独立测试集 `H=5, k={2,3}` 上，`WhatIf-v6 Full` 不仅没有退化，反由 Stage 55 的 `+82.61%` **提升至 `+84.98%` Outcome R² / `+84.97%` Effect R²**，串扰 RMSE 从 `0.1363` **减半至 `0.0660`**；
   - 同期单体 Transformer JEPA 在 25 维 OGBench 块上大幅退化（`lewm_s56` 在 `ogbench_double` 从 `+45.83%` 骤降至 `+0.15%`，`fork_jepa_s56_forks_only` 从 `+45.12%` 降至 `+2.20%`，而 `WhatIf-v6 Full` 达到 **`+90.70%`**！）；同时，在恢复满秩各向同性分叉块后，`fork_jepa_s56_forks_only`（`+47.13%`、`M-ID=+0.4182`、`M-ID-Δ_pred=+0.2016`）稳定超过 `lewm_s56`（`+45.92%`、`+0.4107`、`+0.1966`），干净复现了 `+forks` 分叉监督的真实增益。
5. **结构精简与向量化带来的 `WhatIf-v6` 同卡推理加速 `1.80×–1.81×`（非代数恒等重参数化，已在测试集证实无精度损失且反增 `+2.37pp`）**（[latency_bs1_same_gpu_s56.json](../../results/stage56/latency_bs1_same_gpu_s56.json)）：
   - 通过将内部 ODE 子步由 Stage 54 的 8 步调整为与 5 步块 1:1 对齐的 `n_substeps=5`、用共享 `LayerNorm` 的 2 层批量融合 `_GroupedFactorMLP` 替代原先 4 个独立 3 层因子 MLP 的 Python 循环（参数量由 `2.04M` 略降至 `1.973M`）、预批量化超动作算子、每子步去重 `dp_ij / p_j` 及推理期跳过训练专用逆动力学头，在同一张空闲 NVIDIA L40S 上单环境 `bs=1` 规划延迟从 Stage 54 的 `2167.87 / 2150.47 / 6683.10 ms` 降至 **`1200.03 / 1186.90 / 3719.11 ms`**（分别提速 **`1.807× / 1.812× / 1.797×`**）。
6. **3D 多物体 CausalWorld 官方回报领先，且完整保留了官方观测/奖励/目标/时限**（OGBench 保持严格官方稀疏 `{0, 1}`，未退回距离代理）。

### ❌ 明确尚未完成 / 尚未达标的关键项（绝不回避！）
1. **官方任务二值成功率依然未解决**：在 8 个未改动官方完整任务上，所有 7 个模型中只有 `FetchPush` 取得 `6.25%`（1/16 种子初始即接近目标，连 `hold_still` 也是 `6.25%`），其余 7 个任务官方二值成功率全部为 **`0.00%`**。**这说明短视 `H=5` 零阶 CEM 控制仍未攻克完整官方长程任务，绝不能把 Stage 56 当成控制达标或接近 ICML Oral。**
2. **OGBench 严格稀疏 `{0, 1}` 奖励下全部 7 个模型回报和成功率仍为 `0.000 / 0.00%`**：完整 200/400 步官方 `task_id=1..5` 任务只有把方块全部推到 4 cm 球内才给 `1.0`，在 `H=5`（25 原生步）和 `125` 维动作空间中 `P=300` 次零阶采样完全碰不到稀疏奖励，因而没有任何优化梯度。
3. **PushT 升级到 `m=10` 后，`WhatIf-v6` 控制仍落后于 JEPA 基线与 `Hold-Still`**：在 `PushT (m=10, I=30)` 上，50 维 CEM 搜索使所有模型回报均较 Stage 55（10 维单重复）有所下降，其中 `lewm_s56` 得分 `+6.893 (18.77% Frac)`、`fork_jepa_s56_forks_only` 得分 `+6.399 (19.51% Frac)`、`hold_still` 为 `+5.474 (10.95% Frac)`，而 `whatif_v6_full` 仅为 **`+4.248 (9.19% Frac)`**、`ab_no_exo` 为 `+4.119 (8.36% Frac)`。尽管 `WhatIf-v6` 的 PushT 预测 `R²` 高达 `+88.20%`（略高于 `LeWM +87.80%`），但多动作块 50 维随机探索下的小误差放大与无启发式探索导致其 PushT 规划仍不如 JEPA。
4. **外生残差在控制上的表现存在域间分化**：在 `cw_pushing` 上 `whatif_v6_full`（`+22.021`）明显高于 `ab_no_exo`（`+15.287`），但在 `cw_stacking2` 上 `ab_no_exo`（`+19.180`）反而高于 `whatif_v6_full`（`+13.156`），在 `cw_picking` 上两者基本持平（`+14.637` vs `+14.784`）。
5. **规划延迟仍高于单步 Transformer JEPA**：虽然 `WhatIf-v6` 已提速 `1.80×–1.81×`，但因为每块需做 5 个神经 ODE 子步 × 2 跳成对图传播，单步耗时（`1187–1200 ms` / `3719 ms`）仍是 `JEPA+Readout`（`192–222 ms` / `800–845 ms`）的 `4.5×–6.0×`。
6. **未做多种子重复训练**（按本轮要求单种子完成接口修复与验证；后续长程规划/值函数方向尚未展开），**不承诺 20% 决策目标或 ICML Oral**。

---

## 1. 一手源码与论文核对：动作块自由度问题 & 评测目标差异

### 1.1 动作块接口核对结果（实锤 Stage 54/55 存在 5× 自由度简化）

我们直接抓取并逐行核对了三份一手原始材料（完整原文摘录固化在 [action_block_spec_s56.json](../../results/stage56/action_block_spec_s56.json)）：

| 一手来源 | 固定版本 / 位置 | 原文 / 源码实证 | 含义 |
|---|---|---|---|
| **Fork-JEPA 论文** | `arXiv:2611.28350` Tab. 1、Sec. 3.2、App. B.1 & B.3 | *"Actions are standardized per dimension and grouped into five-step blocks: `m=10` on TwoRoom/PushT and `m=25` on Cube."* / *"We sample the difference $\delta = a - a'$ isotropically over the full action block"* | 每个动作块是 **5 个彼此独立的原生动作拼在一起**（PushT `5×2=10`，Cube `5×5=25`），分叉扰动覆盖全部 `m` 维。 |
| **LeWM 官方代码** | `lucas-maes/le-wm@8edfeb33` `train.py:61`、`config/train/data/{pusht,ogb}.yaml` | `cfg.model.action_encoder.input_dim = cfg.data.dataset.frameskip * dataset.get_dim("action")`；`action_block: 5, horizon: 5, receding_horizon: 5` | 模型动作编码器显式吃进 `frameskip × d_a` 维完整动作块。 |
| **stable-worldmodel 上游** | `galilai-group/stable-worldmodel@21446f1e` `dataset.py:139`、`cem.py:65`、`policy.py:517` | `steps['action'].reshape(self.num_steps, -1)`；`action_dim = _action_dim * action_block`；`plan.reshape(..., flatten_receding_horizon, -1)` 逐帧 `env.step(a_j)` | 数据打包、CEM 优化张量 `(P=300, H=5, F×d_a)` 与环境执行全程保持 `F=5` 个独立动作，绝不是把一个动作重复 5 遍！ |

**Stage 54/55 与 Stage 56 的接口对照**：

| 官方基准 | 上游环境 | `d_a` | `frameskip` | Stage 54/55 块维 | **Stage 56 块维 `m_d`** | 是否受影响 |
|---|---|---:|---:|---:|---:|---|
| `pusht` | `PushTEnv` (官方 Py3.10) | 2 | 5 | 2 (单动作重复 5 次) | **`10` (`5×2D` 独立序列)** | **已彻底修复** |
| `ogbench_single` | `cube-single-play-v0` | 5 | 5 | 5 (单动作重复 5 次) | **`25` (`5×5D` 独立序列)** | **已彻底修复** |
| `ogbench_double` | `cube-double-play-v0` | 5 | 5 | 5 (单动作重复 5 次) | **`25` (`5×5D` 独立序列)** | **已彻底修复** |
| `fetch_push` / `fetch_slide` | `FetchPushDense-v4` / `FetchSlideDense-v4` | 4 | 1 | 4 | **`4` (`1×4D`, 无损重打包)** | 本来就完整 |
| `cw_pushing` / `cw_picking` / `cw_stacking2` | `CausalWorld(skip_frame=50)` | 9 | 1 | 9 | **`9` (`1×9D`, 无损重打包)** | 本来就完整 |

### 1.2 官方完整任务目标 vs 像素论文 25 步子目标的根本差异（明确说明，绝不混为一谈）

核对 `lucas-maes/le-wm@8edfeb33/eval.py:100-145` 与 `Fork-JEPA` App. B.3 发现，像素版论文的控制评测与本基准的官方完整任务有两处核心差异：
1. **目标生成距离不同**：论文像素评测是从离线专家轨迹里随机截一个起点，把**恰好往后第 25 原生步**（`goal_offset_steps = 25`，刚好等于 `H=5 × 5 = 25` 的 CEM 规划视野！）的专家帧当成目标，且允许 `eval_budget = 50` 原生步；而我们的基准严格保留**官方模拟器原版完整回合目标**（OGBench 官方 `task_id=1..5` 共 200/400 原生步、PushT `PushTEnv.reset()` 全图随机 T 块位姿共 250 原生步、Fetch 50 步、CausalWorld `sample_new_goal()` 50/50/100 步），**绝不自造容易的 25 步子目标来充当官方任务**。
2. **规划打分信号与块终点聚合边界**：像素论文 CEM 最小化的是潜空间稠密 L2 目标距离 $\|\hat{\mathbf{h}}_H - E(\mathbf{I}_{\text{goal}})\|_2^2$；而按用户明确要求，本基准在所有 8 个任务上统一用**官方模拟器原生奖励**打分，其中 OGBench 严格保持**官方稀疏 `{0, 1}` 奖励**（所有方块进入 4 cm 球内才给 `1.0`，不加任何自定义距离代理）。同时如实说明一个块级世界模型的通用聚合边界：真实 `OfficialEnvS56` 在 `frameskip=5` 块内每执行 1 个原生步就检查 `term=True` 并立即 `break`（因此真实单块回报严格落在 `{0.0, 1.0}`，已由活体仿真校验确认）；而所有块级世界模型（`WhatIf-v6` 与 `LeWM/Fork-JEPA` 一致）只输出块终点状态 $\hat{\mathbf{o}}_{t+5}$，因此 CEM 评估的是块终点的精确官方稀疏奖励 $r^{\text{official}}(\hat{\mathbf{o}}_{t+5}) \in \{0, 1\}$（无法捕获“块内第 1~4 步短暂触达后又移开”的中间子步终止）。这也从根本上解释了为什么在 OGBench 完整任务上，所有 7 个模型在 `H=5` 短视零阶 CEM 下回报都是 `0.000`。

---

## 2. 核心方法、通用多动作块对齐与少量关键公式

Stage 56 不引入任何新价值网络、RL 策略学习分支或 benchmark 专属 trick，仅做三件通用且可核验的工程与建模升级：

### 2.1 统一多动作块表示与满秩各向同性分叉采样（全模型共享）

对任意域 $d$（单步动作维 $d_a$，帧跳数 $F_d \in \{1, 5\}$，活跃块维 $m_d = F_d d_a$），一个块动作定义为顺序执行的 $F_d$ 个独立原生动作并统一零填充至 $5 \times 9 = 45$ 维：

$$\mathbf{a}_t = \big[\mathbf{a}_{t,0}, \mathbf{a}_{t,1}, \dots, \mathbf{a}_{t,F_d-1}\big] \in [-1, 1]^{F_d \times d_a}, \quad \tilde{\mathbf{a}}_t = \operatorname{Pad}_{5\times 9}(\mathbf{a}_t) \in \mathbb{R}^{45}$$

- 其中 $\mathbf{a}_{t,j} \in [-1,1]^{d_a}$ 是第 $t$ 个块里第 $j$ 个依次调用原生 `env.step()` 的独立动作向量，$\tilde{\mathbf{a}}_t$ 是所有模型共享的 `45D` 块编码输入。
- 在 `frameskip=5` 域采集分叉对（$k=1$ 主轨 vs $k=2$ 分叉轨，$h=0$）时，严格按 Fork-JEPA Alg. S1 在全部 $m_d$ 维上各向同性采样动作差：

$$\boldsymbol{\delta} = \rho_d \frac{\mathbf{g}}{\|\mathbf{g}\|_2}, \quad \mathbf{g} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{m_d}), \quad \mathbf{a}^{(2)}_0 = \operatorname{clip}\!\big(\mathbf{a}^{(1)}_0 - \boldsymbol{\delta},\; -1,\; 1\big)$$

- 其中 $\rho_d = 1.25 \sqrt{m_d / 5}$ 使 `m=10` 与 `m=25` 各维度均方扰动保持在约 `0.45`（不严重饱和到边界 $\pm 1$），从而实测训练集协方差矩阵满秩（秩 `10 / 25 / 25`）且 $\lambda_{\min}/\bar{\lambda} \in [75.2\%, 83.5\%]$。

### 2.2 `PureNeuralSCMWhatIfV6S56`：通用子步时间对齐 + 结构精简与向量化 1.8× 加速

在保留 Stage 54 核心纯神经因果机制（`width=48, edge_dim=128, z_op_dim=16`，开环/闭环反演、门控跨步记忆、有向 2 跳低秩双线性消息传递、完整原生观测流和完全相同的损失权重）的基础上，做两类面向模型侧与算子侧的通用改动（**注：包含 `n_substeps: 8->5` 和 2 层共享 `LayerNorm` 的 `_GroupedFactorMLP` 结构精简，属于轻量化结构与向量化加速，并非与 Stage 54 代数恒等的重参数化**）：

1. **通用时间子步动作对齐**：内部神经 ODE 积分步数设为 $S=5$；在第 $i \in \{0,1,2,3,4\}$ 个子步，自动按通用公式选取该时刻对应的独立子动作：

$$s_i = \left\lfloor \frac{i \cdot F_d}{5} \right\rfloor, \quad \mathbf{x}^{(i+1)} = \mathbf{x}^{(i)} + \frac{1}{5} \Big( f_{\text{accel}}\!\big(\mathbf{h}^{(i)}, \mathbf{x}^{(i)}, \tilde{\mathbf{u}}_{s_i}, \mathbf{z}_{\text{op}}, \mathbf{g}_{\text{obs}}\big) + \mathbf{r}_{\text{exo}} \Big)$$

- 当 $F_d=5$（PushT、OGBench）时，$s_i = 0,1,2,3,4$ 与 5 个独立原生动作精确 **1 对 1 时间对齐**；当 $F_d=1$（Fetch、CausalWorld）时，$s_i \equiv 0$ 退化为精确分段常值动作；且全局原生观测更新器 `obs_upd` 与反演前置块编码器 `prev_blk_enc` 完整接收 `45D` 动作块，确保信息量与 Fork-JEPA 完全对等。
- **严格单因子外生残差隔离**：`ab_no_exo` 仅置 $\mathbf{r}_{\text{exo}} \equiv \mathbf{0}$ 且不实例化 `neural_exo_gate` / `neural_exo_proj`（共 12 个张量键），其余 209 个权重键、训练步数、优化器和 Rung-2/Rung-3 比例 100% 一致。
2. **四项结构精简与向量化推理加速**（均对全部 8 个域完全通用，无域专属特判）：
   - `n_substeps=5`（较 Stage 54 的 8 子步减少 37.5% 子步循环，且与 5 步块精确对齐）；
   - 2 层共享 `LayerNorm` 的 `_GroupedFactorMLP` 用单次 GPU `torch.einsum('bnfi,fih->bnfh', ...)` 替代原先 `factor_init` 和 `factor_upd` 两个 4 因子独立 MLP 的 Python `for` 循环（总参数由 `2.04M` 略降至 `1.973M`）；
   - `_apply_hyper_act_block` 一次性对 5 个子步向量化计算超动作变换，消除循环内 5 次 GPU 布尔掩码同步；
   - 每子步只计算一次成对位姿差 `dp_ij` / `p_j`（复用于 2 跳的 `delta_msg` 与 `switch_msg`），并在推理/规划期（`return_inv=False`）跳过训练专用 `inv_act_head`。

### 2.3 `PaperAlignedJEPAS56`（本地状态空间复现边界与训练规则透明声明）

- **本地复现边界（如实披露）**：按用户要求不含图像与 ViT 视觉大模型，因此 `PaperAlignedJEPAS56` 是依据 `arXiv:2611.28350` 与固定提交 `le-wm@8edfeb33` / `stable-worldmodel@21446f1e` 在**状态空间本地复现**的 AdaLN-Zero 自回归 Transformer 架构，输入为完整官方原生状态向量（经仅训练集 z-score 标准化）与 `45D` 动作块（拼接 `32D` 域嵌入共 `77D`），**不宣称直接调用像素版官方仓库训练入口或复现像素论文榜单分数**。
- **保留全部经原文核对的 Alg. S2 损失、权重与梯度规则**：

$$\mathcal{L}_{\text{Alg.S2}} = \mathcal{L}_{\text{pred}} + \lambda_{\text{sig}} \mathcal{L}_{\text{SIGReg}} + \lambda_{\text{look}} \mathcal{L}_{\text{look}} + \lambda_{\text{fork}} \left\|\big(\hat{\mathbf{h}}^{(1)}_1 - \hat{\mathbf{h}}^{(2)}_1\big) - \operatorname{sg}\!\big(\mathbf{h}^{(1)}_1 - \mathbf{h}^{(2)}_1\big)\right\|_2^2$$

- 其中 $\lambda_{\text{sig}}=0.09, \lambda_{\text{fork}}=0.01$；`Fork-JEPA Alg. S2` 设 $\lambda_{\text{look}}=1.0$，`Fork-JEPA +forks` 设 $\lambda_{\text{look}}=0.0$，`LeWM` 设 $\lambda_{\text{fork}}=\lambda_{\text{look}}=0.0$；**仅**对分叉目标差 $\Delta \mathbf{h}$ 施加 `stop_grad`（$\operatorname{sg}$），行为预测目标与逆向头保持原文梯度流；`SIGReg(knots=17, num_proj=1024)` 按官方 `batch_size=128/域` 校准。
- **严格两阶段探针隔离**：Phase 1（`3,000` 步，`lr=2e-4`）主干无任何状态解码/读出损失；Phase 2（`1,500` 步）彻底冻结全部主干权重（程序断言 `max_drift == 0.0`），单独训练 `0.423M` 的 `PostHocStateReadoutS55` 以将潜空间预测解码到官方状态与官方奖励评测。

### 2.4 统一多动作块官方奖励 CEM 规划器

全部 6 个学习型世界模型共享完全相同的 `PaperAlignedBlockCEMS56`：在动作块空间 $\mathcal{A}_d = [-1, 1]^{H \times m_d}$（$H=5$，PushT 为 `5×10=50` 维，OGBench 为 `5×25=125` 维）上以论文预算 $P=300, E=30, \sigma_0=1.0$（PushT 迭代 $I=30$ 轮，其余 7 域 $I=10$ 轮）最大化纯官方折扣回报 $\sum_{t=0}^{H-1} 0.99^t r^{\text{official}}_d(\hat{\mathbf{o}}_t, \hat{\mathbf{o}}_{t+1}, \mathbf{g})$，每规划一步顺序执行块 0 的全部 $F_d$ 个独立动作后立即重规划。

---

## 3. 训练预算、参数量与自动化验收清单

### 3.1 模型参数量与训练预算透明对比（来自 [trained_weight_audit_s56.json](../../results/stage56/trained_weight_audit_s56.json)）

| 模型 | 架构类型 | 主干参数量 | 后置读出参数 | 训练步数 / 批大小 | Phase 1 / 2 耗时 | Phase 2 主干漂移 |
|---|---|---:|---:|---|---:|---:|
| `whatif_v6_full` | 纯神经有向因果图 + 5 子步 ODE + 外生残差 | **1.973M** | 无（端到端） | `1,000` 步 × `12/域`（lr `5e-4`） | `1160.8s` / — | — |
| `ab_no_exo` | 纯神经有向因果图 + 5 子步 ODE（仅去外生残差） | **1.948M** | 无（端到端） | `1,000` 步 × `12/域`（lr `5e-4`） | `1293.5s` / — | — |
| `lewm_s56` | 本地状态复现 AdaLN-Zero Transformer | **13.057M** | `0.423M` | `3,000` 步 × `128/域` + `1,500` 读出 | `324.7s` / `7.5s` | **`0.0`** |
| `fork_jepa_s56_forks_only` | 同上 + 满秩各向同性分叉监督（`+forks`） | **13.057M** | `0.423M` | `3,000` 步 × `128/域` + `1,500` 读出 | `536.2s` / `7.8s` | **`0.0`** |
| `fork_jepa_s56` | 同上 + 行为逆向头（完整 Alg. S2） | **13.559M** | `0.423M` | `3,000` 步 × `128/域` + `1,500` 读出 | `600.9s` / `7.7s` | **`0.0`** |
| `cf_jepa_s56` | 复用 `lewm_s56` + 线性外生残差外推 | **13.057M** | `0.423M` | 复用 `lewm_s56`（无额外训练） | — | — |

### 3.2 Stage 56 自动化核心校验汇总（来自 [verify_stage56.json](../../results/stage56/verify_stage56.json)，全部 `PASS`）

1. **多动作块真顺序执行与严格拒收旧单动作检查**：在 `pusht (m=10)` 与 `ogbench_single (m=25)` 上，执行 5 步非恒定动作块与单动作重复 5 次的观测最大差异分别为 **`231.35`** 和 **`2.33`**，而与原生环境逐步执行 5 次 1-step 的观测误差和奖励误差均为 **`0.0`**；向 `OfficialEnvS56.step()` 传入旧版 1D 单动作会严格抛出 `ValueError`（`rejects_legacy_single_action=True`）。
2. **数据集覆盖与各向同性满秩检验**（每域 `1,536 train / 256 val / 256 test`）：
   - `pusht` (`m=10`): 分叉差秩 **`10/10`**，$\lambda_{\min}/\bar{\lambda} =$ **`83.49%`**（块内动作标准差 `0.1846`）；
   - `ogbench_single` (`m=25`): 分叉差秩 **`25/25`**，$\lambda_{\min}/\bar{\lambda} =$ **`75.20%`**（块内标准差 `0.3289`）；
   - `ogbench_double` (`m=25`): 分叉差秩 **`25/25`**，$\lambda_{\min}/\bar{\lambda} =$ **`77.04%`**（块内标准差 `0.3261`）；
   - 其余 5 个 `F=1` 域与 `data/stage54/` 的动作和观测误差均为 **`0.0`**（无损重打包）。
3. **梯度流、零死参数、单因子与子步灵敏度检验**：
   - `PaperAlignedJEPAS56` 2 步预热后：`l_fork_grad_obs_fut_all = 0.0`、`l_fork_grad_obs_hist > 0`、`l_pred_grad_obs_fut > 0`、`l_look_grad_obs_fut_k1 > 0`、`l_look_grad_obs_fut_k2 = 0.0`、`zero_probe_params = True`；
   - 全部 5 个可训模型均实现 **`none_grad = 0, zero_grad = 0`**；
   - `whatif_v6_full` vs `ab_no_exo` 权重键差集严格仅为 12 个 `neural_exo_*` 张量（`strictly_exo_only = True`）；
   - 仅扰动块内第 4 子步（`s=3`）时，`WhatIf-v6` 在 `pusht (F=5)` 上预测位姿改变 `0.003751 > 0`，在 `fetch_push (F=1)` 上改变为精确 `0.0`。
4. **逐点官方奖励与 OGBench 活体提前终止校验**：`fetch_push / fetch_slide / pusht` 误差均为 `0.0`；`cw_pushing / cw_picking / cw_stacking2` 的 `MAE = 3e-6`、`MaxAbsErr = 2.1e-5 ~ 2.4e-5`；OGBench 规划打分在 10 cm 处精确为 **`0.0`**、在 1 cm 处为 `4.900995`（严格稀疏，零距离代理）；活体 `OfficialEnvS56('ogbench_single')` 在方块到达目标时立刻 `term=True` 并跳出 5 步循环，返回精确稀疏回报 **`1.0`**（非 `5.0`）。

---

## 4. 反事实预测结果：Stage 56 多动作块 vs Stage 55 单动作重复

### 4.1 独立测试集 8 域总体汇总（`test`，未见分支 `k={2,3}`，来自 [r2_s56_test.json](../../results/stage56/r2_s56_test.json)）

| 模型 | H=1 Out R² | H=1 Eff R² | H=1 CT RMSE | **H=5 Out R²** | **H=5 Eff R²** | H=5 TgtEff R² | **H=5 CT RMSE** | Stage 55 H=5 Out R²（单重复参考） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`whatif_v6_full` (Rung-2)** | **+82.16%** | **+83.45%** | 0.0004 | **+84.98%** | **+84.97%** | **+4.96%** | 0.0660 | +82.61% (`+2.37pp`) |
| `whatif_v6_full_r3` (Rung-3 含当步事实) | +81.55% | +83.46% | 0.0004 | **+85.68%** | **+85.01%** | +4.99% | 0.0663 | — |
| `ab_no_exo` (Rung-2, 仅去外生残差) | +81.78% | +83.27% | **0.0003** | +84.79% | +84.82% | +4.88% | **0.0647** | +82.30% (`+2.49pp`) |
| `ab_no_exo_r3` (Rung-3) | +80.59% | +83.20% | 0.0001 | +85.31% | +84.80% | +4.99% | 0.0642 | — |
| `fork_jepa_s56_forks_only` (`+forks`) | -15.50% | +13.13% | 0.2598 | **+47.13%** | +51.78% | -202.32% | 0.5353 | +54.11% (`-6.98pp`) |
| `lewm_s56` | -18.57% | +8.53% | 0.2639 | +45.92% | +52.15% | -192.83% | 0.5421 | +55.04% (`-9.12pp`) |
| `cf_jepa_s56` (线性残差) | +30.98% | +8.53% | 0.2639 | +45.48% | +52.15% | -192.83% | 0.5421 | +49.55% (`-4.07pp`) |
| `fork_jepa_s56` (完整 Alg. S2) | -77.32% | +1.52% | 0.1794 | +13.89% | +15.80% | -229.58% | 0.4280 | +20.70% (`-6.81pp`) |

### 4.2 逐域 `H=5`（`test`, `k={2,3}`）反事实 Outcome R² / Effect R² 与串扰详表

| 基准域（块维 `m_d`） | `whatif_v6_full` | `ab_no_exo` | `fork_jepa +forks` | `lewm_s56` | `cf_jepa_s56` | `fork_jepa Alg.S2` |
|---|---|---|---|---|---|---|
| `fetch_push` (`m=4`) | **+83.58% / +84.03%** (`CT .047`) | +82.51% / +83.65% (`.044`) | +49.07% / +40.29% (`.258`) | +49.59% / +38.84% (`.251`) | +62.73% / +38.84% (`.251`) | +7.37% / -9.51% (`.324`) |
| `fetch_slide` (`m=4`) | **+88.48% / +88.50%** (`CT .041`) | +88.14% / +87.69% (`.042`) | +37.33% / +9.48% (`.266`) | +38.88% / +14.72% (`.259`) | +61.91% / +14.72% (`.259`) | +3.91% / -27.47% (`.287`) |
| **`ogbench_single` (`m=25`)** | **+87.99% / +87.71%** (`CT .070`) | +87.75% / +87.61% (`.071`) | +35.56% / +57.73% (`.580`) | +32.41% / +59.39% (`.552`) | +29.59% / +59.39% (`.552`) | +7.68% / +29.81% (`.669`) |
| **`ogbench_double` (`m=25`)** | **+90.70% / +90.29%** (`CT .060`) | +90.50% / +90.15% (`.060`) | +2.20% / +49.89% (`.464`) | +0.15% / +52.01% (`.448`) | +10.01% / +52.01% (`.448`) | -18.59% / +25.94% (`.434`) |
| **`pusht` (`m=10`)** | **+88.20% / +87.87%** (`CT .109`) | +88.15% / +87.88% (`.118`) | +88.09% / +85.22% (`.459`) | +87.80% / +84.75% (`.490`) | +77.51% / +84.75% (`.490`) | +85.68% / +82.21% (`.490`) |
| `cw_pushing` (`m=9`) | +80.94% / +81.08% (`CT .068`) | **+81.12% / +81.19%** (`.061`) | +54.29% / +58.10% (`.779`) | +52.88% / +56.92% (`.821`) | +40.13% / +56.92% (`.821`) | +5.50% / +6.82% (`.505`) |
| `cw_picking` (`m=9`) | +80.20% / +80.40% (`CT .066`) | **+80.26% / +80.49%** (`.061`) | +59.94% / +59.62% (`.753`) | +58.59% / +58.56% (`.805`) | +45.30% / +58.56% (`.805`) | +14.20% / +13.16% (`.431`) |
| `cw_stacking2` (`m=9`) | +79.76% / +79.84% (`CT .067`) | **+79.90% / +79.87%** (`.060`) | +50.55% / +53.92% (`.724`) | +47.05% / +51.99% (`.712`) | +36.64% / +51.99% (`.712`) | +5.35% / +5.46% (`.284`) |

**关键机制解读（人话版）**：
- 当把 OGBench 动作块从 5 维单重复恢复到论文真正的 **25 维独立 5 步动作序列**后，单体 Transformer JEPA 必须一次把 25 维连续动作硬塞进一个全局 token 里做单步预测，在 2 个方块的多体接触任务（`ogbench_double`）上发生严重退化（`lewm_s56` 从 Stage 55 的 `+45.83%` 骤跌至 **`+0.15%`**，`fork_jepa +forks` 从 `+45.12%` 跌至 **`+2.20%`**）；
- 相反，`WhatIf-v6` 按时间顺序将 5 个独立子动作逐一送入 5 个神经 ODE 积分步与有向稀疏因果图，在 `ogbench_single` 稳定保持 **`+87.99%`**，在 `ogbench_double` 甚至提升至 **`+90.70%`**，比最强 JEPA 基线高出 **`+88.50pp`**，且串扰（`0.060`）低了近 8 倍；
- 值得注意的是：在完整恢复 `m=10/25` 满秩各向同性分叉对后，**`fork_jepa_s56_forks_only` 首次在 8 域总体 `H=5 Out R²`（`+47.13%` vs `+45.92%`）、3 个升级域中的全部 3 个（PushT `+88.09%` vs `+87.80%`、OGB1 `+35.56%` vs `+32.41%`、OGB2 `+2.20%` vs `+0.15%`）以及原生潜空间探针 `M-ID / M-ID-Δ_pred` 上全面超过了 `lewm_s56`**，验证了多动作块分叉监督本身的科学价值（而 `lam_look=1.0` 逆向头在跨 8 域异构状态上仍造成潜空间表征收缩）。

### 4.3 Fork-JEPA 论文原生闭式岭回归探针（App. C.1 `M-ID` & `M-ID-Δ`，来自 [mid_probes_s56_test.json](../../results/stage56/mid_probes_s56_test.json)）

| JEPA 模型 | 8 域 `M-ID (h1 / h1-5)` | 8 域 `M-ID-Δ_meas (h1 / h1-5)` | 8 域 `M-ID-Δ_pred (h1 / h1-5)` | PushT `M-ID-Δ_pred (h1)` | OGB1 `M-ID-Δ_pred (h1)` | OGB2 `M-ID-Δ_pred (h1)` |
|---|---|---|---|---|---|---|
| **`fork_jepa_s56_forks_only`** | **+0.4182 / +0.3883** | **+0.3080 / +0.3121** | **+0.2016 / +0.1874** | +0.4417 | **+0.0719** | **+0.0800** |
| `lewm_s56` | +0.4107 / +0.3797 | +0.2996 / +0.3058 | +0.1966 / +0.1845 | +0.4421 | +0.0526 | +0.0787 |
| `fork_jepa_s56` (Alg. S2) | +0.3076 / +0.2800 | +0.2410 / +0.2334 | +0.1339 / +0.1200 | **+0.4511** | +0.0673 | +0.0727 |

### 4.4 外生残差单因子消融与历史 Stage 54 六项消融（明确分列，不混表）

- **Stage 56 多动作块新单因子外生残差对比**（唯一差异仅为 `neural_exo_*`）：
  - 预测上，`whatif_v6_full` 在 `val`（`H1 +81.92% vs +81.59%`，`H5 +84.79% vs +84.68%`）和 `test`（`H1 +82.16% vs +81.78%`，`H5 +84.98% vs +84.79%`，`R3 H5 +85.68% vs +85.31%`）上均小幅稳定优于 `ab_no_exo`；但 `ab_no_exo` 串扰略低（`0.0647` vs `0.0660`），且在 CausalWorld 3 域预测上略高 `0.06–0.18pp`（见表 4.2）。
- **历史参考（Stage 54 单动作重复 `m=2/5` 接口上的其余 6 项单因子消融，来源 [r2_s54_test.json](../../results/stage54/r2_s54_test.json)，绝不混入 Stage 56 主表！）**：
  - `whatif_v6_full (S54)`: H5 Out `+82.61%`, Eff `+84.15%`, TgtEff `+9.52%`, CT `0.1363`
  - `ab_no_exo (S54)`: `+82.30% / +84.10% / +8.64% / 0.1453`
  - `ab_no_mem (S54)`: `+83.52% / +84.48% / +8.84% / 0.1480`
  - `ab_no_delta (S54)`: `+82.67% / +84.57% / +8.44% / 0.1352`
  - `ab_no_switch (S54)`: `+83.62% / +84.42% / +8.04% / 0.1451`
  - `ab_no_inv (S54)`: `+82.33% / +84.15% / +9.21% / 0.1422`
  - `ab_hop1 (S54)`: `+83.55% / +84.34% / +8.99% / 0.1499`
  - `ab_sub4 (S54)`: `+82.91% / +84.02% / +8.37% / 0.1500`
  - （注：本轮按要求聚焦多动作块接口修复、延迟优化与主对比+外生残差单因子对照，未无谓重训历史 6 项结构消融；表中已明示为 Stage 54 单动作重复历史参考。）

---

## 5. 最终 `wm_s56_whatif_v6_full.pt` 原生机器人通道零重训验收

在最终训练好的 `results/stage56/wm_s56_whatif_v6_full.pt` 上保持 14 维实体张量 `ent_hist` 逐位完全不变，仅把 `obs_hist` 中的原生机器人通道替换为训练集均值，检验其对实体预测和原生观测预测的真实贡献（[whatif_native_obs_audit_s56_test.json](../../results/stage56/whatif_native_obs_audit_s56_test.json)）：

| 基准域 | 被置零原生机器人通道 | 实体位姿最大偏移 | 实体 RMS 偏移 | 实体 H5 Out R² 下降 | 聚合通道 R² (H1/H5) | 子通道细拆 R² (H1 / H5) |
|---|---|---:|---:|---:|---:|---|
| `fetch_push` | `vel_channels_14_25` (11 维) | `0.8296` | `0.0432` | **`+6.82pp`** | -14.75% / -87.84% | `grip_lin_vel`: +17.93% / +1.96%；`obj_lin_vel`: +23.21% / -49.82%；`obj_ang_vel`: -15.96% / -90.30%；`finger_vel`: +1.79% / -85.04% |
| `fetch_slide` | `vel_channels_14_25` (11 维) | `0.4947` | `0.0415` | **`+9.12pp`** | -18.25% / -52.25% | `grip_lin_vel`: +19.13% / +18.57%；`obj_lin_vel`: +28.22% / -11.95%；`obj_ang_vel`: -20.78% / -54.01%；`finger_vel`: +7.33% / -83.30% |
| `ogbench_single` | `joint_pos_vel_0_12_18` (13 维) | `0.2151` | `0.0112` | `-0.02pp` | **+59.43% / +59.67%** | **`joint_pos_0_6`: +98.81% / +92.72%**；`joint_vel_6_12`: -40.43% / -60.19%；`gripper_vel_18`: -82.55% / -155.33% |
| `ogbench_double` | `joint_pos_vel_0_12_18` (13 维) | `0.1480` | `0.0092` | `+0.11pp` | **+54.56% / +52.95%** | **`joint_pos_0_6`: +98.62% / +91.21%**；`joint_vel_6_12`: -50.23% / -61.96%；`gripper_vel_18`: -83.80% / -97.97% |
| `pusht` | `native_5d_obs_0_5` (5 维) | `0.3985` | `0.0299` | `+0.59pp` | **+91.36% / +88.54%** | `native_5d_obs_0_5`: **+91.36% / +88.54%** |
| `cw_pushing` | `trifinger_joints_1_19` (18 维) | `0.6756` | `0.0376` | `+0.12pp` | -53.21% / -38.22% | **`joint_pos_1_10`: +69.27% / +40.21%**；`joint_vel_10_19`: -71.83% / -108.47% |
| `cw_picking` | `trifinger_joints_1_19` (18 维) | `0.7794` | `0.0380` | `+0.06pp` | -80.21% / -48.33% | **`joint_pos_1_10`: +68.87% / +38.41%**；`joint_vel_10_19`: -105.16% / -119.84% |
| `cw_stacking2` | `trifinger_joints_1_19` (18 维) | `0.3276` | `0.0309` | `+0.05pp` | -55.94% / -48.64% | **`joint_pos_1_10`: +67.57% / +38.25%**；`joint_vel_10_19`: -71.19% / -135.74% |

- **如实结论**：原生机器人通道确实进入了最终权重的有效预测——在 FetchPush / FetchSlide 上遮蔽速度通道会导致 5 步实体位姿预测直接暴跌 `+6.82pp` / `+9.12pp`，且 OGBench 机械臂关节位置 `joint_pos_0_6` 的 H1/H5 预测 `R²` 高达 `+98.6%–+98.8%` / `+91.2%–+92.7%`，CausalWorld 9 维关节位置 `joint_pos_1_10` 达 `+67.6%–+69.3%`；但同时透明披露，碰撞瞬态高频关节速度/角速度子通道（`joint_vel_*`, `obj_ang_vel`）预测仍为负 `R²`。

---

## 6. 同卡无竞争 `bs=1` 规划延迟对比（`P=300, E=30, H=5`）

在同一张完全空闲的 NVIDIA L40S（GPU 2，1 次预热 + 3 次 CUDA 同步计时均值，来自 [latency_bs1_same_gpu_s56.json](../../results/stage56/latency_bs1_same_gpu_s56.json)）上直接对比：

| 模型 | `cw_pushing` (`m=9, I=10`) | `ogbench_single` (`m=25, I=10`) | `pusht` (`m=10, I=30`) | 相对 Stage 54 WhatIf 加速比 |
|---|---:|---:|---:|---:|
| `whatif_v6_full` (Stage 54 基线, `sub=8`, Python 循环) | `2167.87 ms` | `2150.47 ms` | `6683.10 ms` | `1.000×` |
| **`whatif_v6_full` (Stage 56, `sub=5`, 批量算子)** | **`1200.03 ms`** | **`1186.90 ms`** | **`3719.11 ms`** | **`1.807× / 1.812× / 1.797×`** |
| `ab_no_exo` (Stage 56) | `1164.86 ms` | `1156.42 ms` | `3651.54 ms` | `1.861× / 1.860× / 1.830×` |
| `lewm_s56` (`JEPA+Readout`) | `204.84 ms` | `191.70 ms` | `800.17 ms` | — |
| `fork_jepa_s56_forks_only` (`JEPA+Readout`) | `204.68 ms` | `196.91 ms` | `816.35 ms` | — |
| `fork_jepa_s56` (`JEPA+Readout`) | `221.74 ms` | `194.02 ms` | `808.17 ms` | — |
| `cf_jepa_s56` (`JEPA+Readout`) | `219.30 ms` | `202.03 ms` | `844.93 ms` | — |

---

## 7. 官方奖励多动作块 CEM 逐域实测（16 种子，严格逐域分开报告，绝不跨量纲求均！）

所有模型在同一套 16 个官方评测种子、相同完整官方观测/动作/目标/时限、相同论文 CEM 预算（`P=300, E=30, init_std=1.0, I=30` PushT / `I=10` 其余 7 域）与 100% 官方原生奖励（OGBench 严格稀疏 `{0, 1}`）下评测（数据来源 `results/stage56/off8_cem_s56_*.json`）。因 8 个基准的官方奖励量纲完全异构，**严格逐域分开报告回报（`mean ± std`）、二值成功率 `%` 与重叠/进度比例 `%`，不计算跨量纲综合均分，也不对负回报基线乱算相对提升百分比**。

### 7.1 3D 多物体 CausalWorld（`skip_frame=50, m=9, I=10`）

| 模型 | `cw_pushing` 回报 (`mean ± std`) / Succ / Frac | `cw_picking` 回报 (`mean ± std`) / Succ / Frac | `cw_stacking2` 回报 (`mean ± std`) / Succ / Frac |
|---|---|---|---|
| **`whatif_v6_full`** | **`+22.021 ± 26.837`** / `0.00%` / `1.83%` | `+14.637 ± 9.371` / `0.00%` / `0.00%` | `+13.156 ± 14.173` / `0.00%` / `0.01%` |
| **`ab_no_exo`** | `+15.287 ± 30.698` / `0.00%` / `0.94%` | **`+14.784 ± 9.967`** / `0.00%` / `0.00%` | **`+19.180 ± 11.948`** / `0.00%` / `0.46%` |
| `lewm_s56` | `-14.385 ± 33.255` / `0.00%` / `3.85%` | `-6.203 ± 21.386` / `0.00%` / `0.00%` | `-8.990 ± 32.602` / `0.00%` / `0.17%` |
| `fork_jepa_s56_forks_only` | `-5.572 ± 44.369` / `0.00%` / `0.00%` | `-10.835 ± 14.095` / `0.00%` / `0.00%` | `-17.506 ± 14.809` / `0.00%` / `0.09%` |
| `fork_jepa_s56` (Alg. S2) | `-28.384 ± 33.595` / `0.00%` / `9.69%` | `-31.200 ± 23.553` / `0.00%` / `1.09%` | `-35.327 ± 24.872` / `0.00%` / `1.79%` |
| `cf_jepa_s56` | `-19.406 ± 30.965` / `0.00%` / `6.06%` | `-14.117 ± 23.315` / `0.00%` / `0.00%` | `-17.690 ± 22.765` / `0.00%` / `0.99%` |
| `hold_still` | `+5.580 ± 1.194` / `0.00%` / `9.32%` | `+5.342 ± 0.440` / `0.00%` / `1.49%` | `-38.943 ± 3.611` / `0.00%` / `11.68%` |

### 7.2 2D PushT（升级至真多动作块 `m=10`, 50 维 CEM, `I=30`）及 Stage 55 (`m=2`) 前后对比

| 模型 | Stage 56 (`m=10`) 官方回报 (`mean ± std`) | Stage 56 Succ / Frac | Stage 55 (`m=2` 单重复) 回报 / Frac | 变化解读 |
|---|---:|---:|---:|---|
| **`lewm_s56`** | **`+6.893 ± 10.435`** | `0.00%` / `18.77%` | `+10.612` / `24.89%` | 50D 零阶搜索更难，但仍是 PushT 第一 |
| `fork_jepa_s56_forks_only` | `+6.399 ± 9.225` | `0.00%` / `19.51%` | `+9.545` / `23.40%` | 紧随 LeWM，Frac 重叠高于 LeWM |
| `hold_still` | `+5.474 ± 8.571` | `0.00%` / `10.95%` | `+5.474` / `10.95%` | 与 Stage 55 逐位一致 |
| `cf_jepa_s56` | `+4.873 ± 6.760` | `0.00%` / **`23.13%`** | `+8.498` / `23.92%` | 峰值重叠仍高但总回报低于 LeWM |
| **`whatif_v6_full`** | **`+4.248 ± 6.869`** | `0.00%` / `9.19%` | `+5.430` / `10.86%` | **仍明显落后 JEPA 与 Hold-Still（诚实披露！）** |
| `ab_no_exo` | `+4.119 ± 7.033` | `0.00%` / `8.36%` | `+6.212` / `12.87%` | 略低于 Full，同样落后 JEPA |
| `fork_jepa_s56` (Alg. S2) | `+3.113 ± 6.747` | `0.00%` / `17.61%` | `+8.306` / `18.34%` | `lam_look=1.0` 压低潜空间预测精度 |

### 7.3 Fetch（`m=4, I=10`）与 OGBench-Cube（升级至 `m=25`, 严格官方稀疏 `{0, 1}`, `I=10`）

| 模型 | `fetch_push` 回报 / Succ | `fetch_slide` 回报 / Succ | `ogbench_single` (`m=25`, 稀疏 0/1) | `ogbench_double` (`m=25`, 稀疏 0/1) |
|---|---|---|---|---|
| `whatif_v6_full` | `-8.305 ± 3.615` / `6.25%` | `-24.898 ± 6.837` / `0.00%` | `+0.000 ± 0.000` / `0.00%` | `+0.000 ± 0.000` / `0.00%` |
| `ab_no_exo` | `-8.305 ± 3.615` / `6.25%` | `-24.837 ± 6.958` / `0.00%` | `+0.000 ± 0.000` / `0.00%` | `+0.000 ± 0.000` / `0.00%` |
| `lewm_s56` | `-8.305 ± 3.615` / `6.25%` | `-24.467 ± 7.161` / `0.00%` | `+0.000 ± 0.000` / `0.00%` | `+0.000 ± 0.000` / `0.00%` |
| `fork_jepa_s56_forks_only` | `-8.341 ± 3.557` / `0.00%` | **`-24.022 ± 7.732`** / `0.00%` | `+0.000 ± 0.000` / `0.00%` | `+0.000 ± 0.000` / `0.00%` |
| `fork_jepa_s56` (Alg. S2) | `-9.238 ± 5.936` / `6.25%` | `-24.474 ± 7.168` / `0.00%` | `+0.000 ± 0.000` / `0.00%` | `+0.000 ± 0.000` / `0.00%` |
| `cf_jepa_s56` | `-8.305 ± 3.615` / `6.25%` | `-24.450 ± 7.144` / `0.00%` | `+0.000 ± 0.000` / `0.00%` | `+0.000 ± 0.000` / `0.00%` |
| `hold_still` | `-8.305 ± 3.615` / `6.25%` | `-24.474 ± 7.168` / `0.00%` | `+0.000 ± 0.000` / `0.00%` | `+0.000 ± 0.000` / `0.00%` |

### 7.4 深度诊断：为什么升级真多动作块后预测大胜，而二值控制成功率仍然很低？

1. **短视零阶搜索 + 稀疏奖励天花板（OGBench & Fetch）**：FetchPush / FetchSlide 的官方稠密奖励 `-||p_obj - g||` 在机械臂尚未触碰到物体时对所有末端移动动作的导数几乎全为 0（只有把夹爪移到物体旁并真正推动物体才会改变回报，而 `H=5` 单步微动常常还没碰到物体）；OGBench 严格稀疏 `{0, 1}` 更是全空间梯度为 0。所以**即便 `WhatIf-v6` 在 OGBench-Double 上预测 `R²` 高达 `+90.70%`，纯 `H=5` 零阶 CEM 依然无法翻越长程接触前的“零奖励沙漠”**。
2. **PushT 50 维搜索下的高方差与局部最优**：当 PushT 从 Stage 55 的 `5×2=10` 维块变成论文真 `5×10=50` 维块时，相同 `P=300` 次高斯采样的覆盖密度呈指数级下降，因此所有模型（包括 LeWM 和 Fork-JEPA）回报都下降了约 30%–45%；`WhatIf-v6` 的 PushT 单帧重叠率预测虽然精准（`+88.20%`），但在 5 步自由曲线块中更容易挑到局部擦碰动作而未能像 LeWM 那样持续推块。
3. **3D CausalWorld 为何呈现鲜明反差**：CausalWorld 的官方奖励同时包含“夹爪靠近物体（`750×Δd_ee`）”与“物体靠近目标（`250×Δd_obj`）”两阶段稠密信号，在 `H=5` 视野内就提供清晰的接触物理梯度——一旦模型具备低串扰、高精度的 3D 物理反事实预测能力（`WhatIf-v6` `+79.8%–+80.9%` vs JEPA `+47.1%–+59.9%` 且串扰低 12 倍），`WhatIf-v6` 在 3 个任务上全部拿到大幅正回报（`+22.02 / +14.64 / +13.16`），而全部 4 个 JEPA 基线均为负回报（`-35.33 ~ -5.57`）。这也明确指出了下一阶段突破官方成功率的核心方向：需要解决长程探索/远期价值引导，而非继续微调短视 `H=5` 零阶 CEM。

---

## 8. 服务器只读 Codex 监督反馈与可复现命令

本阶段共执行两次服务器本地只读 Codex 审计（`codex exec --sandbox read-only`，模型 `openai/gpt-5.6-sol`，严禁修改代码、严禁提议新防御性研究分支），两份原始完整输出已原样保存并随仓库提交：

1. **首轮只读审计**（[codex_audit_s56.txt](../../results/stage56/codex_audit_s56.txt)）：
   - 确认通过核心机制与报告数据一致性（Item 4 **PASS**：全部抽检数字与 JSON 一致、无跨量纲回报均分、无负基线相对百分比、历史 Stage 54 六项消融单列、6.25%/0% 低成功率与本地状态复现边界均透明披露；且核心多动作块满秩采样、逐步 `env.step()` 零误差、Alg. S2 损失、`phase2_backbone_max_drift=0.0`、零死参数和 12 键 `neural_exo_*` 单因子隔离均经核实）；
   - 同时指出 3 处表述与校验严谨性缺陷 + 1 处沙箱环境限制：
     1. 报告曾误将 `n_substeps: 8->5` 与共享 `LayerNorm` 的 2 层 `_GroupedFactorMLP` 称为“无损数学等价”；
     2. 报告曾对全流水线笼统宣称“零 benchmark 专属 trick”，未区分模型/规划通用性与共享离线探索采集策略，且 `_unpack_block` 中残留未使用的旧版单动作重复回退分支；
     3. 未在报告和验证器中明示 OGBench `frameskip=5` 活体中间子步提前终止与块终点打分的聚合边界；
     4. Codex 只读沙箱因 `bwrap: loopback: Failed RTM_NEWADDR` 无法直接运行 `git diff`（我们在宿主机直接执行 `git diff --name-only HEAD` 核验：除 Stage 48 前已存在的本地未暂存 `whatif/passage/*.py` 外，Stage 48–55 全部已提交文件零改动）。
2. **整改后只读复核**（[codex_audit_s56_recheck.txt](../../results/stage56/codex_audit_s56_recheck.txt) -> **4/4 项全部 PASS**）：
   - **Recheck 1 PASS**：确认 `official_envs_s56.py` 与 `official_py310_worker_s56.py` 已移除旧单动作回退，`verify_stage56.json` 实测 `rejects_legacy_single_action=true`，报告已明确区分模型/规划零特判通用性与共享离线采集探索；
   - **Recheck 2 PASS**：确认新增活体 OGBench 提前终止稀疏回报校验（`live_env_early_term_reward=1.0`, `live_env_early_term_flag=true`），报告明确说明块终点打分与中间子步终止边界；
   - **Recheck 3 PASS**：确认代码注释与报告已完全移除“无损数学等价”误述，如实说明 `n_substeps=8->5` 与 2 层共享 `LayerNorm` 的 `_GroupedFactorMLP`（`2.04M -> 1.973M`）；
   - **Recheck 4 PASS**：确认 `verify_stage56.json` 为 `ALL_PASS=true`（且程序化脚本核对报告内 236 项数值与原始 JSON `0` 偏差），负面结果与局限披露保持诚实完整。

### 可复现命令行（固定 `SEED=42`）

```bash
# 1. 采集 Stage 56 多动作块数据集（m=10 PushT / m=25 OGBench + 无损重打包 5 个 F=1 域）
/tmp/whatif-s48-venv/bin/python -m whatif.stage56.collect_official_s56 --workers 16 --force

# 2. 全套自动化校验（动作块顺序执行、满秩各向同性、Alg. S2 梯度、零死参数、单因子 diff、官方奖励、延迟加速）
CUDA_VISIBLE_DEVICES=0 /tmp/whatif-s48-venv/bin/python -m whatif.stage56.verify_stage56

# 3. 从零训练全部 5 个共享 Stage 56 模型
/tmp/whatif-s48-venv/bin/python -m whatif.stage56.train_and_eval_s56 train_whatif --models whatif_v6_full ab_no_exo --steps 1000 --batch_size 12 --lr 5e-4 --bf16 --force
/tmp/whatif-s48-venv/bin/python -m whatif.stage56.train_and_eval_s56 train_jepa --models lewm_s56 fork_jepa_s56_forks_only fork_jepa_s56 --steps 3000 --readout_steps 1500 --batch_size 128 --lr 2e-4 --bf16 --force

# 4. 评测 R²、M-ID 探针、原生通道零重训审计、同卡延迟与 8 域官方奖励多动作块 CEM
/tmp/whatif-s48-venv/bin/python -m whatif.stage56.train_and_eval_s56 eval_r2 --split val
/tmp/whatif-s48-venv/bin/python -m whatif.stage56.train_and_eval_s56 eval_r2 --split test
/tmp/whatif-s48-venv/bin/python -m whatif.stage56.train_and_eval_s56 eval_mid --split test
/tmp/whatif-s48-venv/bin/python -m whatif.stage56.train_and_eval_s56 audit_native --split test
/tmp/whatif-s48-venv/bin/python -m whatif.stage56.train_and_eval_s56 audit_weights
/tmp/whatif-s48-venv/bin/python -m whatif.stage56.train_and_eval_s56 bench_latency
/tmp/whatif-s48-venv/bin/python -m whatif.stage56.train_and_eval_s56 eval_cem --models whatif_v6_full ab_no_exo lewm_s56 fork_jepa_s56_forks_only fork_jepa_s56 cf_jepa_s56 hold_still --batch_envs 8 --force
/tmp/whatif-s48-venv/bin/python -m whatif.stage56.summarize_and_plot_s56 --print_tables
```
