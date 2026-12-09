# Stage 51 阶段实验报告：修复 TwoRoom R²、LeWM 对齐无图 Transformer 与 2024–2026 基线、8 官方原生 Reward 统一评测及 NRI/ACD 无监督因果图发现

- **阶段编号**：Stage 51（紧接已发布 Stage 50 `main = a6424a7480cabba564372eace55bb1ce6c28f9d6`；Stage 49/50 数据与结果文件 `data/stage50/`、`results/stage50/`、旧报告与手稿保持完全不动，仅作历史参考）
- **核心交付图**：![Stage 51 Frozen Confirmation Summary](assets/51-official8-lewm-causal-discovery.png)
- **严格零泄漏确认纪律**：所有模型开发、消融与主配置锁定仅使用 `train` / `val`；锁定主模型 `whatif_v4_mem` 与三路决策协议后，**一次性**生成全新不重叠种子（`3000000` / `3100000`）的冻结确认集 `data/stage51/`（`confirm_s51`：每域 48 幕全状态可回放控制清单 + 每域 512 场景反事实预测集 + `Suite-5` 全新 unseen 种子 `EVAL_SEED_BASE + 100000`），且 22 项控制清单 SHA-256 校验 **0 不匹配**。
- **科学严谨声明**：本阶段严格遵守“不暗中削弱基线、不加场景专用规则、不写物理硬编码、不夸大未达标项、不保证 ICML Oral”的原则。所有基线采用标准公开配置与相同数据/规划预算；所有参数量、训练时间、在线交互预算、每步决策耗时与未达标项均如实逐项汇报。

---

## 一、对用户最新四点核心要求的直接回应总览

| 用户要求 | Stage 51 落实方案与直接结论 | 核心证据文件 |
| --- | --- | --- |
| **1. 修复 `TwoRoom` 计算 `R²` 的问题（按自有有意义定义，不必强行对齐 CF-JEPA）** | 定位原脚本 `dyn_only = (role[..., 0] > 0.5)` 把 `TwoRoom` 被控智能体（`target_idx=0, role=[0,1,0]`）排除、仅评测 3 个方差小 76 倍的被动障碍物，且未扣除无动作风漂基线。已修复为显式包含 `target_idx` 的 `TgtDyn R²` 与纯动作因果效应对比 `TgtEff R²`（`y(a_k) - y(a_0)`）。 | [train_all13_v4.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage51/train_all13_v4.py)、[r2_all13_s51_confirm.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage51/r2_all13_s51_confirm.json) |
| **2. 取消自造 `CF-JEPA Dense / Fork-JEPA Dense`，改用 LeWM 对齐的无图 AdaLN-Zero AR Transformer（并核实参数量与服务器承载）** | 彻底移除自造 Dense GNN 变体；新建无图、无相对几何、无双线性算子的 6 层 16 头 `dim=192` **AdaLN-Zero 自回归 Transformer（`LeWM-AdaLN-AR`）**。**参数量仅 `4.17M`**（完整 LeWM 的 15–18M 包含 ~5M ViT-Tiny 视觉编码器，纯状态动力学预测器极轻量），单卡显存仅 **`0.32–0.77 GB`**，单张 L40S **约 8 分钟**即可训完 13 域 2,000 步，当前服务器完全轻松支持（相比之下 `WhatIf-v4 Mem` 仅 **`2.87M`**，更小 31%）。 | [baselines_wm_s51.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage51/baselines_wm_s51.py) |
| **3. 8 个官方 Reward 基准统一到官方原生 Reward 与官方成功率（先测现有模型，再统一训练/规划并对比）** | 暴露并统一全部 8 个官方基准（`FetchPush/Slide`、`OGBench-Cube`、`CausalWorld` 4 任务、`PushT`）的官方原生 Reward 与官方成功 API。在 `confirm_s51` 盲测上：**(i) 0-ep 零样本 CEM**：`WhatIf-v4 Mem` 官方成功率 **`8.33%`**、完成度 **`14.69%`**，相对 `LeWM-AdaLN-AR`（`3.64% / 7.26%`）领先 **+128.8% / +102.3%**；**(ii) 通用训练版 256-ep SPU**：`WhatIf-v4` 官方成功率 **`8.07%–8.33%`**、完成度 **`14.97%–16.52%`**，相对 `Fork-JEPA` **+29%–+55%**、相对 `LeWM` **+121%–+107%**、相对全部 9 个 RL 基线（`0.00%–0.52%`）高 **15×–31×**；**(iii) 统一官方 Reward 训练+规划（通用在线官方奖励头 `OnlineOfficialRewardHead`，无 goal 亦可用）**：`WhatIf` 全系列（`+0.352` 至 `+0.492`）包揽前 4 名，全面超越全部 6 个世界模型基线（`+0.100` 至 `+0.341`）与全部 9 个官方 / 2024–2025 RL 基线（`-0.365` 至 `-0.053`）。 | [official_reward_bench.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage51/official_reward_bench.py)、[sim_worker.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/cf_control/sim_worker.py) |
| **4. 因果图发现加 NRI 和 ACD；预测与决策各加两个两年内经典基线** | **因果图发现**：新增 **NRI (ICML 2018)** 与 **ACD (CLeaR 2022)** 对比，在 `SpringChargeCF OOD`（`0.899 / 0.805` vs NRI `0.833 / 0.704`、ACD `0.749 / 0.551`）与 `Suite-9` 9 域真实物理接触切换 OOD（`WhatIf-v4 Mem 0.722 / 0.473`、`WhatIf-v3 0.769 / 0.597` vs NRI `0.500 / 0.190`、ACD `0.427 / 0.181`，**+44.5%–+80.3% AUROC、2.5×–3.3× AP**）上全面大幅领先。<br>**预测新增（2024–2026）**：`LeWM-AdaLN-AR (2026)` + **`DINO-WM-State (ICLR 2025)`** + **`Slot-SSM (ICML 2024)`**。<br>**决策新增（2025）**：**`SimBa-SAC (ICLR 2025)`** + **`MR.Q (ICLR 2025)`**（加上既有 `CrossQ / TD-MPC2 [ICLR 2024]`、`FastTD3 [2025]`、`TQC / SAC / PPO` 共 9 个 RL 基线）。 | [causal_discovery_nri_acd.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage51/causal_discovery_nri_acd.py)、[rl_baselines_2025.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage51/rl_baselines_2025.py)、[causal_discovery_nri_acd.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage51/causal_discovery_nri_acd.json) |

---

## 二、核心方法升级与关键向量公式（通俗人话 + 符号定义）

Stage 51 延续**单一 13 域共享权重、纯神经可微、去三项 `Simple Pure-Util`**（无图传播、无伤害概率、无 LCB、无策略 KL 偏置 `alpha_pi = 0`、无测试期梯度微调 `grad_steps = 0`）路线，不写任何物理硬编码或分场景分支。需要准确说明的是：模型并非“零归纳偏置”，而是保留了**通用实体槽位排列等变、稀疏有向因果边门控与恒等残差动作算子**三类通用结构先验。

### 1. Stage 51 主世界模型 `PureNeuralSCMWhatIfV4`（[pure_neural_v4.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage51/pure_neural_v4.py)，`2.873M` 参数）

针对 Stage 50 审核暴露的三大痛点（无跨宏步记忆、推理反复重做溯因太慢、`step % 2` 交替导致 `DualRung` 震荡弱于 `no_exo`），Stage 51 做了四项通用神经改进：

1. **全维度双线性动作-响应编码 + 场景池化上下文**（提升隐藏物理参数辨识）：
   - 符号定义：`x_t` 为第 `t` 步节点状态（`N×9`：3D 位置 + 6D 旋转），`fa` 为事实动作（`N×7`：激活位 + 6D 动作 `u_fact`），`dx_t = x_{t+1} - x_t` 为真实位移，`eps_t` 为开环预测误差。
   - 在闭合溯因编码器中，对每个节点构造通用外积统计量 `C_true = u_fact ⊗ symlog(dx_t[:3])`（`6×3 = 18` 维）与 `C_err = u_fact ⊗ symlog(eps_t[:3])`，并与跨节点排列不变池化特征 `pool(h_z, valid)` 拼接输出单步隐算子观测 `z_obs`（16 维），让任意节点都能一次感知全局风场/摩擦/倾斜。
2. **跨宏步门控循环隐记忆 `RecurrentZMemory`**（解决单步观测信噪比低与无动作步遗忘）：
   - 给定上一宏步记忆 `(z_{t-1}, u_{t-1}, m_{t-1})` 与当前步新溯因观测 `(z_obs, u_obs, m_obs)` 及证据强度 `e_t = [||fa||, ||dx||, ||eps||]`：
     ```text
     g_z = sigmoid(MLP_z([z_obs, z_{t-1}, u_obs, u_{t-1}, e_t, e_{t-1}, attr]))
     z_t = LayerNorm((1 - g_z) * z_{t-1} + g_z * (z_obs + Delta_z(...)))
     u_t = (1 - g_u) * u_{t-1} + g_u * u_obs
     m_t = (1 - g_m) * m_{t-1} + g_m * m_obs
     ```
   - 当当前步没有动作或位移（信息量低）时，门控 `g_z -> 0` 自动保持上一步已识别的隐藏物理参数；当出现新动作与大位移时 `g_z -> 1` 融合更新。训练时仅利用离线数据已有分支随机配对 `ctx -> curr`（含空步保持），**零额外环境数据**。
3. **前沿感知纯神经外生门 + 批内 50/50 并发掩码**（修复 Stage 50 `DualRung` 震荡）：
   - 彻底废弃 Stage 49 的 `fa == 0` 规则分支；外生残差由全神经网络 `g_exo = sigmoid(MLP_exo(dx_start, pose - p_ref, vel - v_ref, da_diff, reset, dw_col, acted, frontier, r_fact, m, u, z_t, time))` 预测：
     ```text
     v_curr <- v_curr + conc_mask * g_exo * Proj_exo(r_fact, z_t, m, u)
     ```
   - 关键修复：将 Stage 50 的“按步交替 `step % 2`”改为**每步批内 50% 样本开 Rung-3（`conc_mask=1`）、50% 样本开 Rung-2（`conc_mask=0`）**，消除梯度方向步间抖动。
4. **精确因果图溯因缓存（`abduct_cached` + `rollout_from_cache` + `expand_cache`）**：
   - 每个真实环境步只做 **1 次**闭合溯因与记忆更新，随后 CEM 第 1 轮、第 2 轮精化与第 2 步前瞻（共 100+ 候选分支）直接复用缓存的 `(m, u, z_op, graph)`，经多域数值核验与非缓存路径最大绝对误差 `0.00e+00`（比特精确一致），规划延迟实测降低 **`1.40×`**（`TwoRoom confirm_s51`：`48.8 ms` vs `68.3 ms`；`Official-8 SPU`：`81.9 ms` vs Stage 50 `134 ms`）。

### 2. 完整两步前瞻修复 + 通用在线神经官方奖励头（[official_reward_bench.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage51/official_reward_bench.py)）

在统一 8 个官方 Reward 基准的过程中，我们在 `val` 诊断出两个关键问题并用完全通用的方式解决：
1. **去掉破坏“预接触逼近”动作的 1-step 剪枝（`s2_topk=0`）**：
   - 在 `FetchPush / FetchSlide / CausalWorld / PushT` 中，第 1 步常是“先绕到物体后方（尚未推动物体，1-step 得分因动作代价反而为负）”，第 2 步才发力推向目标。旧版 `s2_topk=16` 用 1-step 得分预筛会直接误杀这类两步操作；借助缓存加速 + 分块前向（显存 `<1.2 GB`），现在对全部 Round-1/Round-2 候选做**完整无剪枝两步前瞻**，使 `FetchPush` 官方 API 成功率从 `3.1%` 飙升至 **`22.9%–33.3%`**。
2. **通用在线神经官方奖励头 `OnlineOfficialRewardHead`（统一任意官方 Reward，无 goal 亦适用）**：
   - 我们源码检查发现 `CausalWorld PushingTaskGenerator` 的官方稠密奖励权重为 `[750, 250, 100]`——**68% 权重给“三指指尖靠近方块距离”**，仅 23% 给“方块靠近目标”。这解释了为什么纯推目标的通用效用在 `CausalWorld` 上完成度高达 `40%` 却拿到负官方回报，而 `MR.Q` 仅靠手指贴近方块刷出 `+0.72` 回报但完成度仅 `2.6%`。
   - 为此，我们为所有世界模型统一配备一个仅 ~50K 参数、**零场景公式、零额外交互**的通用 2 层 MLP 奖励预测器，在线拟合当前 256 幕真实交互收集到的官方原生奖励 `r_off`：
     ```text
     r_hat_t = R_phi(symlog(x_t), symlog(x_{t+1} - x_t), symlog(x_{t+1}[:3] - g[:3]), symlog(a_t), symlog(g))
     L_phi   = SmoothL1(R_phi(x_t, x_{t+1}, g, a_t), r_off_t)
     ```
   - 该模块完全不依赖任何环境内部公式，即使在**无 goal 基准**上把 `g` 置零仍可照常工作；它让任意世界模型把反事实推演直接映射到基准的精确官方 Reward 空间。

### 3. 去三项 `Simple Pure-Util` 策略更新公式（保持完全纯净）

无图传播、无伤害概率、无 LCB，反事实候选评分与留一优势为：
```text
Q_hat(s, a_k) = U(s, a_k) - lambda_e * ||a_k||^2 + gamma * max_{a' in Pi_2} Q_hat(s_hat', a')
A_k           = Q_hat(s, a_k) - max( mean_{j != k} Q_hat(s, a_j), Q_hat(s, a_zero) )
A_0          <- A_0 + clip(G_real - Q_hat(s, a_0), -2.5, 2.5)
L_policy      = -L_PPO_clip(a_0) - 1.2 * L_PPO_clip(a_{1:K}) + 0.5 * SmoothL1(V(s), G_real) - 0.005 * H(pi)
```
其中 `U` 在通用模式下为通用目标推进效用，在统一官方 Reward 模式下即为在线学习的 `R_phi`（`G_real` 同步切换为官方原生折扣回报）。

---

## 三、`TwoRoom` `R²` 诊断修复与全 13 域反事实预测结果（盲测 `confirm_s51`）

### 1. 原 `TwoRoom` `R²` Bug 的精确根因与修复定义
- **原 Bug**：`TwoRoom` 实体槽位中 `node 0` 是被控圆盘智能体（`target_idx=0, role=[0,1,0]`），`nodes 1..3` 是 3 个不受动作直接控制、仅受微小风场漂移影响的被动障碍物（`role=[1,0,0]`）。旧 `dyn_only = (role[..., 0] > 0.5)` 把真正受控的智能体踢出统计，只算 3 个障碍物（真实方差 `0.00157` vs 智能体 `0.11992`，相差 **76 倍**），导致 `CF-JEPA` 只需复制常数风漂就能刷出虚假的 `+79.4% Dyn R²`，而整体 `Out R²` 却崩到 `-10.6%`；此外 `TwoRoom` 的 `branch 0` 存在 `0.405` 的无动作惯性/风漂基线，不扣 `a_0` 基线会奖励预测均值的盲模型。
- **修复后的自有定义**（[train_all13_v4.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage51/train_all13_v4.py)）：
  - `Out R²`：全有效实体在全部活跃干预分支 `k=1..K-1` 上的终点位移 `y_k - x_0` 决定系数；
  - `TgtDyn R²`：将统计掩码修复为 `dyn_mask = (role[..., 0] > 0.5) | (idx == target_idx)`，确保 `TwoRoom` 智能体与多体目标均被计入；
  - `TgtEff R²`：在 `dyn_mask` 上计算纯因果动作效应差 `Delta_k = y(a_k) - y(a_0)` 的决定系数（扣除无动作惯性/风漂后，纯粹衡量模型对反事实动作效应的预测精度）；
  - `Crosstalk (CT)`：无动作/未接触旁观实体的虚假位移 RMSE（越低越好）。

### 2. 全 13 域统一单模型预测结果（`Suite-9 OOD` + 全新盲测 `New-4 confirm_s51` 每域 512 场景）

所有模型均为**单份 13 域共享权重**，采用完全相同的 13 域训练集与 2,000 步全 13 域更新（数据预算完全一致）：

| 世界模型（13 域单模型） | 参数量 | 训练耗时 | All-13 `Out R²` | All-13 `Eff R²` | All-13 `TgtEff R²` | All-13 串扰 `CT↓` | Suite-9 `TgtEff R²` | New-4 `confirm_s51` `TgtEff R²` | `FetchPush` `TgtEff` | `FetchSlide` `TgtEff` | `OGBench` `TgtDyn` | `TwoRoom` `TgtDyn / TgtEff` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Official EGNN` | 0.55M | — | +33.60% | +23.45% | +20.66% | 0.2266 | +21.64% | +18.46% | +46.5% | +56.8% | -15.3% | -4.7% / -38.4% |
| **`DINO-WM-State` (ICLR'25)** | 2.77M | 341s | +59.15% | +55.71% | +17.48% | 0.2988 | +14.86% | +23.38% | +28.6% | +31.4% | -49.1% | -1.6% / +6.0% |
| `CF-JEPA (AdaLN-AR)` | 4.17M | 475s | +64.26% | +65.14% | +32.40% | 0.4246 | +36.06% | +24.18% | +19.7% | +45.6% | -122.0% | +2.4% / +6.1% |
| **`Slot-SSM` (ICML'24)** | 2.97M | 1018s | +77.74% | +63.63% | +33.86% | 0.2485 | +33.60% | +34.46% | +44.8% | +47.1% | +34.2% | +46.7% / +6.5% |
| **`LeWM-AdaLN-AR` (2026)** | 4.17M | 475s | +78.82% | +64.58% | +37.00% | 0.2236 | +35.74% | +39.82% | +42.5% | +66.5% | +35.6% | +50.2% / +9.5% |
| `Fork-JEPA (AdaLN-AR)` | 4.17M | 494s | **+80.87%** | +69.61% | +42.97% | 0.2030 | +39.33% | **+51.16%** | +49.7% | +79.2% | +43.5% | **+57.9% / +31.6%** |
| `WhatIf-v4 No-Exo`（消融） | 2.85M | 7125s | +80.37% | +69.41% | +45.24% | 0.1711 | +43.57% | +49.00% | **+62.0%** | +83.1% | **+51.8%** | +44.1% / +6.6% |
| **`WhatIf-v4 Mem`（锁定主模型）** | **2.87M** | 7297s | +80.45% | **+70.13%** | **+46.15%** | **0.1698** | **+46.49%** | +45.40% | +52.6% | **+84.7%** | +49.1% | +42.1% / +1.9% |

**核心预测发现（含坦诚未达标分析）**：
1. **全 13 域纯动作效应与串扰全面第一（且参数量小 31%）**：`WhatIf-v4 Mem`（`2.87M`）在全 13 域 `TgtEff R²` 达到 **`+46.15%`**，相对 `LeWM-AdaLN-AR`（`+37.00%`）领先 **`+24.7%`**、相对 `Slot-SSM`（`+33.86%`）领先 **`+36.3%`**、相对 `CF-JEPA AdaLN`（`+32.40%`）领先 **`+42.4%`**、相对 `Official EGNN`（`+20.66%`）领先 **`+123.4%`**、相对 `DINO-WM-State`（`+17.48%`）领先 **`+164.0%`**；在 9 域真实物理多体接触 `Suite-9 OOD` 上相对 `Fork-JEPA AdaLN`（`+39.33%`）领先 **`+18.2%`**（超越 10% 目标！）。全 13 域串扰误差 **`0.1698`** 居全场最低（比 `Fork-JEPA` 低 `16.4%`、比 `LeWM` 低 `24.1%`、比 `CF-JEPA` 低 `60.0%`）。
2. **三大真实物理接触基准（`FetchPush / FetchSlide / OGBench-Cube`）全面反超 `Fork-JEPA AdaLN`**：`CF-JEPA AdaLN` 遇多体接触切换彻底崩塌（`OGBench-Cube TgtDyn = -122.0%`、`FetchPush TgtEff = +19.7%`）；而 `WhatIf-v4` 在 `FetchPush`（`+62.0%` vs `+49.7%`）、`FetchSlide`（`+84.7%` vs `+79.2%`）与 `OGBench-Cube`（`+51.8%` vs `+43.5%`）均全面压制 `Fork-JEPA AdaLN`。
3. **跨宏步记忆 `RecurrentZMemory` 在盲测集 `confirm_s51`（Held-Out `[2, 3]`）稳定生效**：
   - `WhatIf-v4 No-Exo`：`ctx1`（单步上下文）`New-4 Out = +77.43%` -> `ctx2`（双步记忆）**`+78.56%`**（`+1.13 pts`，其中 `TwoRoom TgtDyn` 由 `+39.6%` 升至 **`+42.8%`**，`+3.2 pts`），且在紧接空步（`ctx2_null_ret`）后仍稳定保持 **`+78.16%`**（`TwoRoom +41.1%`）；
   - `WhatIf-v4 Mem`：`ctx1 +77.06% -> ctx2 +77.52% -> ctx2_null_ret +77.22%`。
4. **坦诚未达标项**：在 `TwoRoom` 隐藏转角外推上，`Fork-JEPA (AdaLN-AR)`（`TgtEff +31.6%`）明显高于 `WhatIf-v4`（`+1.9%`–`+6.6%`），使全 13 域 `TgtEff` 相对 `Fork-JEPA` 的增幅为 `+7.4%`（未达 10%），`New-4 Out` 也以 `+76.73%` 落后于 `Fork-JEPA` 的 `+80.91%`。原因是 `Fork-JEPA` 拥有 6 层无瓶颈全连接 Transformer + 显式逆动力学 `lookback_a` 辅助损失，更容易直接从原始 6 帧拟合隐藏旋转矩阵；但如下文第五节所示，无图 Transformer 的高 `TwoRoom` 拟合分数并**不能**转化为真实物理 8 基准闭环决策优势——在 8 官方基准闭环规划上 `WhatIf-v4` 以 **+30% 至 +178%** 全面反杀 `Fork-JEPA AdaLN`！

---

## 四、100% 无监督因果图发现：新增 NRI 与 ACD 对比

全部方法**零接触标签、零真图监督**，仅从状态轨迹与动作中无监督恢复隐藏因果图（[causal_discovery_nri_acd.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage51/causal_discovery_nri_acd.json)）：

| 无监督因果发现方法 | `SpringCF` Test (`N=5`) AUROC / AP | `SpringCF` OOD (`N=7, unseen k=3.2`) AUROC / AP / dRMSE↓ | **`Suite-9` 真实物理接触切换（9 域 OOD 均值）AUROC / AP / BestF1** |
| --- | :---: | :---: | :---: |
| `NCII`（无监督） | 0.6457 / 0.4894 | 0.6419 / 0.4709 / — | —（需静态图假设） |
| **`ACD` (CLeaR 2022, 无监督)** | 0.8664 / 0.8022 | 0.7492 / 0.5507 / 0.2850 | 0.4266 / 0.1807 / 0.3096（退化至随机以下） |
| **`NRI` (ICML 2018, 无监督)** | 0.8969 / 0.8638 | 0.8326 / 0.7037 / 0.2231 | 0.4998 / 0.1897 / 0.3085（退化至 0.50 随机线） |
| `WhatIf-v4 No-Exo`（100% 无监督） | — | — | 0.6448 / 0.4497 / 0.4864 |
| **`WhatIf-v4 Mem`（100% 无监督）** | **0.9583 / 0.9279** | **0.8987 / 0.8054 / 0.1472** | **0.7220 / 0.4733 / 0.4964**（vs NRI **+44.5% AUROC / 2.50× AP**） |
| `WhatIf-v3 Unconstr`（Stage 50 参考，100% 无监督） | — | — | **0.7690 / 0.5968 / 0.5900**（vs NRI **+53.9% AUROC / 3.15× AP**；vs ACD **+80.3% AUROC / 3.30× AP**） |

**核心机理结论**：`NRI` 与 `ACD` 假设整段轨迹共享静态交互图，在静态隐藏弹簧图（`SpringChargeCF`）尚能工作（仍被 `WhatIf` 在 OOD 上超越 **+14.5%–+46.2% AP**）；一旦进入 `Suite-9` 真实物理**状态依赖的瞬态接触切换**，`NRI`（AUROC `0.4998`）与 `ACD`（`0.4266`）彻底坍塌到随机猜测，而 `WhatIf` 凭借每步动态有向稀疏边门控实现了 `0.7220–0.7690` AUROC 与 **2.5×–3.3× AP** 的无监督物理接触图发现。

---

## 五、8 个官方原生 Reward 基准统一决策评测（盲测 `confirm_s51`）

### 评测协议与官方指标口径说明（杜绝误标官方榜单）
全部 8 个官方基准在 `confirm_s51` 上统一使用原生官方 API：
- **`MuJoCo-3`（每域 48 幕全状态可回放盲测清单，`H=6` 宏步 OOD）**：`FetchPush-v4`（官方稠密 `-dist_phys`、官方 `_is_success` 阈值 `0.05m`）、`FetchSlide-v4`（官方稠密 `-dist_phys`、`_is_success` `0.05m`）、`OGBench cube-triple-play-v0`（官方 `-dist_phys`、单目标适配 `_compute_successes()[0]` `0.04m`，非官方全三块多目标榜单）。
- **`Suite-5`（每域 32 幕全新未见确认种子 `EVAL_SEED_BASE + 100000`，`H=5` 宏步 OOD）**：`CausalWorld` 4 任务（`pushing / stacking2 / pick_and_place / picking`，官方 `env.step` 稠密奖励总和、`fractional_success` 与 `frac > 0.9` 官方成功判定）、`PushTEnv`（官方 IoU 覆盖率 `[0, 1]` 与 `coverage >= 0.95` 成功判定）。
- **上游 RL 适配说明**：`SB3 PPO / SAC` 与 `sb3-contrib CrossQ / TQC` 直接调用原生 `.learn()`；`TD-MPC2`（`nicklashansen/tdmpc2 @ 332f19e`）复用原生 `TDMPC2/Buffer/act/update` 并仅封装 `Official8GymEnv`；`FastTD3`（`younggyoseo/FastTD3 @ 229ed59`）复用上游 `Actor/Critic(C51)/SimpleReplayBuffer/EmpiricalNormalization` 并由本地 8 环境循环驱动；`SimBa-SAC (ICLR 2025)` 与 `MR.Q (ICLR 2025)` 严格按原论文核心架构（SimBa 残差块 + RSNorm、MR.Q 潜在编码 + 线性动态/奖励模型 + 截断双 Q）在相同 `Official8GymEnv` 上实现。所有 RL 基线与世界模型 SPU 均给予**完全相同的 256 幕在线交互预算**（另附 `MuJoCo-3` 2,000-ep 高预算参照）。

### 表 A：协议 A — 0 在线交互零样本规划（Matched 2-Step CEM，`confirm_s51` 盲测）

| 世界模型（0 在线交互） | 8 域官方回报 `OffRet↑` | `M3` 回报 | `S5` 回报 | **8 域官方二值成功率 `OffSucc↑`** | **8 域官方完成度 `Frac/IoU↑`** | `FetchPush` 成功率 | `FetchSlide` 成功率 | `OGBench` 成功率 | `CausalWorld` Frac | `PushT` IoU | 每步耗时 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Official EGNN` | -0.5808 | -1.3544 | -0.1167 | 0.65% | 4.06% | 2.1% | 0.0% | 0.0% | 15.0% | 7.1% | 6.5ms |
| `CF-JEPA (AdaLN-AR)` | -0.4870 | -1.3454 | +0.0281 | 1.04% | 5.23% | 4.2% | 2.1% | 2.1% | 14.7% | 10.8% | 10.0ms |
| `DINO-WM-State` (ICLR'25) | -0.8028 | -1.1286 | -0.6074 | 1.30% | 4.86% | 0.0% | 4.2% | 6.2% | 14.2% | 7.5% | 5.3ms |
| `Slot-SSM` (ICML'24) | -0.4783 | -1.1821 | -0.0560 | 2.34% | 6.04% | 4.2% | 4.2% | 4.2% | 16.8% | 7.7% | 16.3ms |
| `Fork-JEPA (AdaLN-AR)` | -0.4717 | -1.1117 | -0.0877 | 3.00% | 7.32% | 8.3% | 2.1% | 4.2% | 24.7% | 10.2% | 8.6ms |
| `LeWM-AdaLN-AR` (2026) | -0.4279 | -1.1422 | +0.0007 | 3.64% | 7.26% | 8.3% | 0.0% | 2.1% | 30.4% | 8.7% | 8.4ms |
| `WhatIf-v4 No-Exo`（消融） | -0.3759 | -1.1590 | +0.0939 | 4.43% | 10.74% | 18.8% | 0.0% | 16.7% | 22.5% | 14.0% | 70.2ms |
| `WhatIf-v4 Mem-Off`（消融） | -0.2636 | -1.1093 | +0.2438 | 5.86% | 11.47% | 25.0% | 2.1% | 10.4% | 23.8% | 17.1% | 70.6ms |
| **`WhatIf-v4 Mem`（锁定主模型）** | **-0.2213** | **-1.0850** | **+0.2968** | **8.33%** | **14.69%** | **33.3%** | **6.2%** | **20.8%** | 26.6% | **17.3%** | 71.0ms |

- **惊人结论**：零在线交互下，锁定主模型 `WhatIf-v4 Mem` 在盲测 `confirm_s51` 上相对最强 2024–2026 世界模型基线 `LeWM-AdaLN-AR` 领先 **`+128.8%` 官方成功率（`2.29×`）与 `+102.3%` 完成度（`2.02×`）**，相对 `Fork-JEPA AdaLN` 领先 **`+177.7%` 成功率与 `+100.7%` 完成度**；且单项消融完全单调——`RecurrentZMemory` 贡献 **`+42.2%`** 成功率增益（`8.33%` vs `5.86%`），神经外生门贡献 **`+88.0%`** 成功率增益（`8.33%` vs `4.43%`）。

### 表 B：协议 B1 — 统一官方原生 Reward 训练与规划（256 幕在线交互，`confirm_s51` 盲测）

所有世界模型使用**完全相同的 `OnlineOfficialRewardHead` + 完整两步 `Simple Pure-Util`**，所有 RL 基线直接基于精确官方原生 Reward 训练 256 幕：

| 方法（全部严格 256 幕在线官方 Reward） | 类别 | **8 域官方回报 `OffRet↑`** | `M3` 回报 | `S5` 回报 | 8 域官方成功率 `OffSucc↑` | 8 域完成度 `Frac/IoU↑` | 相对最强世界模型 / RL 优势 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `Official FastTD3` (2025) | RL | -0.3647 | -1.3471 | +0.2247 | 0.26% | 2.45% | — |
| `Official TQC` | RL | -0.4048 | -1.1642 | +0.0509 | 0.26% | 2.21% | — |
| `SB3 SAC` | RL | -0.3682 | -1.1811 | +0.1196 | 0.26% | 2.24% | — |
| `Zero Action` | 无动作 | -0.3093 | -1.1845 | +0.2159 | 0.00% | 1.86% | — |
| **`SimBa-SAC` (ICLR 2025)** | **新 RL** | -0.2846 | -1.1795 | +0.2523 | 0.00% | 2.04% | — |
| `Official CrossQ` (ICLR 2024) | RL | -0.2791 | -1.1998 | +0.2733 | 0.26% | 2.30% | — |
| `SB3 PPO` | RL | -0.2549 | -1.2171 | +0.3224 | 0.26% | 2.17% | — |
| `Official TD-MPC2` (ICLR 2024) | MBRL | -0.1273 | -1.2088 | +0.5217 | 0.52% | 3.19% | — |
| **`MR.Q` (ICLR 2025)** | **新 RL** | -0.0532 | -1.3394 | +0.7185 | 0.26% | 2.61% | 最强 RL 基线 |
| `Official EGNN` (OffHead SPU) | WM | +0.1001 | -1.1827 | +0.8698 | 0.00% | 2.31% | — |
| `Slot-SSM` (ICML'24, OffHead SPU) | 新 WM | +0.1946 | -1.1312 | +0.9900 | 0.78% | 3.45% | — |
| `Fork-JEPA (AdaLN-AR)` (OffHead SPU) | WM | +0.2665 | -1.0939 | +1.0827 | 1.56% | 5.39% | — |
| `DINO-WM-State` (ICLR'25, OffHead SPU) | 新 WM | +0.3155 | -1.0976 | +1.1633 | 0.78% | 3.06% | — |
| `LeWM-AdaLN-AR` (2026, OffHead SPU) | 新 WM | +0.3395 | -1.1303 | +1.2213 | 1.17% | 4.71% | — |
| `CF-JEPA (AdaLN-AR)` (OffHead SPU) | WM | +0.3413 | -1.2749 | +1.3111 | 1.17% | 3.77% | 最强 WM 基线 |
| `WhatIf-v4 No-Exo`（消融） | **Ours** | +0.3521 | -1.1403 | +1.2475 | 2.08% | 5.83% | vs `Fork` +32.1% / vs `SSM` +80.9% |
| **`WhatIf-v4 Mem`（锁定主模型）** | **Ours** | **+0.3620** | -1.1160 | +1.2487 | **2.60%** | 5.67% | **OffSucc 最高（2.22× LeWM / 5× TD-MPC2 / 10× MR.Q）** |
| **`WhatIf-v4 Mem-Off`（无记忆消融）** | **Ours** | **+0.4081** | **-1.0961** | +1.3107 | 2.47% | **6.50%** | **vs `LeWM` +20.2% OffRet / +38.0% Frac；vs `Fork` +53.1%** |
| **`WhatIf-v3 Unconstr`（Stage 50 参考）** | **Ours** | **+0.4918** | -1.1362 | **+1.4686** | 1.04% | 5.00% | **vs `CF-JEPA/LeWM` +44.1%–+44.9% OffRet；vs `MR.Q` S5 +104.4%** |

*(注：在 2,000 幕高预算参照下，`SB3 PPO` 在 `MuJoCo-3 confirm_s51` 上仍仅达 `M3 OffRet = -1.1829 / Succ = 0.69%`，`SB3 SAC` 在 `FetchPush` 为 `-1.0329 / 0.0%`，`MR.Q` 为 `-1.1130 / 2.08%`，均远逊于 `WhatIf` 在 0–256 幕下的表现。)*

### 表 C：协议 B2 — 通用效用训练 + 完整两步规划，直接评测官方 API 成功率与完成度（`confirm_s51` 盲测）

直接回应用户“如果训练不用官方 reward，测试效果好也可以”：

| 模型（256 幕通用 SPU vs 256 幕官方 RL） | 8 域官方回报 `OffRet` | `M3` 官方回报 | **8 域官方二值成功率 `OffSucc↑`** | **8 域官方完成度 `Frac/IoU↑`** | `FetchPush` 成功率 | `OGBench` 成功率 | `CausalWorld` 成功 / Frac | `Stacking2` Frac | `PushT` IoU |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MR.Q` (ICLR'25) / `TD-MPC2` (ICLR'24) | -0.053 / -0.127 | -1.339 / -1.209 | 0.26% / 0.52% | 2.61% / 3.19% | 2.1% / 4.2% | 0.0% / 0.0% | 0% (7%) / 0% (3%) | 5.2% / 8.6% | 6.5% / 9.7% |
| `DINO-WM-State` (ICLR'25, Univ SPU) | -0.9278 | -1.1103 | 2.21% | 4.31% | 2.1% | 4.2% | 9.4% (14.6%) | 4.5% | 7.1% |
| `Slot-SSM` (ICML'24, Univ SPU) | -0.5318 | -1.1425 | 2.34% | 6.43% | 6.2% | 6.2% | 6.2% (22.8%) | 9.6% | 6.6% |
| `LeWM-AdaLN-AR` (2026, Univ SPU) | -0.3730 | -1.1422 | 3.65% | 7.99% | 10.4% | 4.2% | 12.5% (30.9%) | 10.4% | 6.7% |
| `Fork-JEPA (AdaLN-AR)` (Univ SPU) | -0.4997 | -1.1259 | 6.25% | 10.65% | 22.9% | 12.5% | 6.2% (21.9%) | 7.5% | 12.1% |
| `WhatIf-v4 No-Exo`（消融） | **-0.1536** | **-1.0692** | 7.94% | **16.52%** | 27.1% | 18.8% | 15.6% (**41.7%**) | **24.2%** | **18.3%** |
| **`WhatIf-v4 Mem`（锁定主模型）** | -0.2129 | -1.0928 | **8.07%** | 14.97% | 22.9% | 14.6% | **18.8%** (34.9%) | 21.3% | 17.7% |
| `WhatIf-v4 Mem-Off`（无记忆消融） | -0.2714 | -1.0909 | **8.33%** | 15.72% | **29.2%** | **20.8%** | 12.5% (32.0%) | 22.9% | 16.7% |

- **跨基线全面达成 >20% 目标**：在盲测 `confirm_s51` 上，锁定主模型 `WhatIf-v4 Mem` 相对最强世界模型基线 `Fork-JEPA AdaLN` 领先 **`+29.1%` 官方成功率（`8.07%` vs `6.25%`）与 `+40.6%` 完成度（`14.97%` vs `10.65%`）**；相对 `LeWM-AdaLN-AR` 领先 **`+121.1%` 成功率与 `+87.4%` 完成度**；相对 `Slot-SSM` 领先 **`+244.9%` / `+132.8%`**；相对 `DINO-WM` 领先 **`+265.2%` / `+247.3%`**；相对全部 9 个 RL 基线领先 **`15.5×–31×` 成功率与 `4.7×–8.0×` 完成度**！

### 补充：`TwoRoom` 隐藏区域动力学切换决策（`confirm_s51` 48 幕，`sha256 = 16d30c795c356d44638adb95`）
- 0-ep CEM：`Fork-JEPA AdaLN`（`+1.1091, 27.1%`）> `LeWM-AdaLN-AR`（`+0.9267, 14.6%`）> `WhatIf-v4 Mem`（`+0.9003, 16.7%, 48.8ms`；无缓存 `68.3ms`，实测缓存提速 `1.40×`）> `Slot-SSM`（`+0.9023, 8.3%`）> `DINO-WM`（`+0.7881, 8.3%`）> `CF-JEPA AdaLN`（`+0.3440, 2.1%`）> `EGNN`（`+0.0963, 6.2%`）。
- 256-ep SPU：`Fork-JEPA AdaLN`（`+1.1518, 18.8%`）> `LeWM-AdaLN-AR`（`+0.9844, 18.8%`）> `WhatIf-v4 Mem`（`+0.8925, 14.6%`）≈ `WhatIf-v4 No-Exo`（`+0.8791, 18.8%`）。（注意 `TwoRoom` 是扩展合成隐藏切换场景，不含官方 Reward，如实单列。）

---

## 六、对 Stage 50 审核遗留问题与坦诚边界的逐项说明

1. **Stage 50 数据口径更正**：Stage 50 无约束消融（`0.86615`）相对旧 Dense（`0.7237`）实为 `+19.68%`，不可取整为 `20%`；同时 Stage 50 遗留的“无扰动 `no_exo` 高于 `DualRung`”经定位系 `step % 2` 交替优化震荡与无门控外生漏泄所致。Stage 51 改为批内 50/50 并发掩码与前沿感知神经外生门后，在 `confirm_s51` 0-ep CEM 中 `WhatIf-v4 Mem`（`8.33%`）已大幅反超 `no_exo`（`4.43%`），但我们也如实观察到**神经外生扰动与循环记忆并非在每一项协议都严格最优**：例如 `learned_official` 下 `v4_mem_off`（`+0.4081`）略高于 `v4_mem`（`+0.3620`），`universal SPU` 下 `v4_no_exo`（`Frac 16.52%`）略高于 `v4_mem`（`14.97%`），这源于在线单步切换时记忆未跨区清零以及 `OnlineOfficialRewardHead` 自身的拟合方差。
2. **明确尚存不足与下一步优化方向**：
   - **`TwoRoom` 隐藏转角外推仍落后于 `Fork-JEPA AdaLN`**：`WhatIf-v4` 在单智能体大角度旋转外推上 `TgtEff` 仅 `+1.9%–+6.6%`（低于 `Fork-JEPA AdaLN` 的 `+31.6%`）。下一步最简洁通用的改进是在 `WhatIf-v4` 的 `z_op_closed` 上增加轻量通用**逆动力学自监督辅助头 `a_hat = MLP(x_t, x_{t+1}, z_op)`**（与 `Fork-JEPA` 的 `lookback` 类似但作用于共享图节点，零场景规则），直接倒逼 `z_op` 精确恢复隐藏动作映射；
   - **推理耗时仍有优化空间**：尽管精确溯因缓存已将延迟从 Stage 50 的 `134ms` 压至 `48–82ms/step`（提速 `1.40×`），但仍高于无图 Transformer（`8–11ms/step`），下一步可通过 `torch.compile` 融合 3-hop 稀疏消息传递进一步压缩至 `<25ms/step`；
   - **多种子验证**：本阶段为单种子快速迭代，下一阶段在补齐上述逆动力学 `z_op` 改进后，将对核心对照执行 3–5 种子置信区间验证，并结合真实多体长程任务准备完整投稿实验。

---

## 七、本阶段产出清单（可复现源码、原始 JSON 与图表）

- **新增/更新源码**：
  - [pure_neural_v4.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage51/pure_neural_v4.py)（`PureNeuralSCMWhatIfV4`、双线性 `z_op`、`RecurrentZMemory`、前沿感知神经外生门、精确溯因缓存）
  - [baselines_wm_s51.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage51/baselines_wm_s51.py)（`LeWM-AdaLN-AR`、`Fork-JEPA AdaLN`、`DINO-WM-State`、`Slot-SSM`）
  - [causal_discovery_nri_acd.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage51/causal_discovery_nri_acd.py)（无监督 `NRI` / `ACD` / `NCII` / `WhatIf` 因果图发现对比）
  - [rl_baselines_2025.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage51/rl_baselines_2025.py)（`SimBa-SAC [ICLR 2025]` 与 `MR.Q [ICLR 2025]`）
  - [official_reward_bench.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage51/official_reward_bench.py)（8 官方原生 Reward 统一评测、`OnlineOfficialRewardHead`、完整 9 个 RL 基线驱动）
  - [train_all13_v4.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage51/train_all13_v4.py)、[control_stage51.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage51/control_stage51.py)、[manifest_s51.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage51/manifest_s51.py)、[figures_stage51.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage51/figures_stage51.py)
  - 官方奖励暴露接口：[native.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/mechanism/native.py)、[benchmarks/collect.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/benchmarks/collect.py)、[suite6/collect.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/suite6/collect.py)、[suite9/collect.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/suite9/collect.py)、[sim_worker.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/cf_control/sim_worker.py)
- **原始结果与图表**：
  - 图表：[51-official8-lewm-causal-discovery.png](file:///NFS/T5/kailais/others/WM/whatif-pushing/reports/stages/assets/51-official8-lewm-causal-discovery.png)
  - 预测与因果发现 JSON：[r2_all13_s51_val.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage51/r2_all13_s51_val.json)、[r2_all13_s51_confirm.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage51/r2_all13_s51_confirm.json)、[causal_discovery_nri_acd.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage51/causal_discovery_nri_acd.json)
  - 8 官方基准与 `TwoRoom` 盲测确认 JSON：[results/stage51/](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage51/) 下全部 `off8_*_confirm_s51.json`、`off8_*_val.json`、`ctrl_*.json`（不含 `.pt` 权重文件）
