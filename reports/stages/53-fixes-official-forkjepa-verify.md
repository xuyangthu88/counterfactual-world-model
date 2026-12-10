# Stage 53 阶段报告：内部算子与遗留参数修复、Fork-JEPA 规划器对齐及 100% 官方基准全量验证

![Stage 53 Verification Summary](assets/53-fixes-official-forkjepa-verify.png)

> **本轮核心定位（直接回应 4 项修复与验证需求）**
> 本阶段不造新 benchmark、不新增花哨技巧，聚焦于彻底排查并修复以下四类工程与科学缺陷，并用自动化自检 + 实训权重审计 + 100% 原生官方接口全量实验逐项验证：
> 1. **修复自身模型内部缺陷**：清除 `150,111` 个无梯度的遗留参数，打破差分算子（`delta_msg`）与拓扑切换算子（`switch_msg`）的双线性零初始化死锁；
> 2. **修复基线控制器接口偏差与评测分支不统一**：全模型共享同一零偏差适配器与统一 `heldout_23` (`[2,3]`) 评测分支；
> 3. **规划器对齐 Fork-JEPA 并严格对齐官方环境接口**：剔除自定义 `TwoRoom`，仅保留 8 个 100% 原生第三方官方基准，统一使用与 Fork-JEPA / LeWM 对齐的多步连续轨迹滚动时域 CEM，修复动作封装与任务不匹配（如 CausalWorld 三指同步）及目标评分与官方成功条件不一致问题；
> 4. **逐项验收**：完成 10/10 自动化修复核验、实训后权重审计、All-13 修复前后对照、Suite-9 无监督因果图对照，以及 Official-8 全量 8 世界模型 + 5 官方 RL 基线评测。

---

## 1. 一句话总结：哪些问题修好了？真实效果与真实短板是什么？

| 验证维度 | 修复前（Stage 51 / 52） | 修复后（Stage 53） | 结论 |
|---|---|---|---|
| **遗留死参数数量** | `150,111` 个 `grad is None` | **`0` 个 `None-grad`、`0` 个 `Zero-grad`**（`v6_mem=2,747,578`，净剪除 `150,113`） | **已彻底修复** |
| **差分 / 拓扑切换算子学习** | 训满 2,000 步后权重最大幅值 **`0.000000`**（完全死锁） | All-13 2,000 步后 **`0.2417 / 0.1857`**；Official-8 1,200 步后 **`0.1505 / 0.1498`** | **已彻底修复** |
| **Suite-9 无监督因果图发现**（0 边标签） | `v5_no_exo`: AUROC `0.7616`, SHD `7.10`；`v5_mem`: AUROC `0.8168`, SHD `4.84` | `v6_no_exo`: AUROC **`0.7819`**, SHD **`3.49`（-50.8%）**；`v6_mem`: AUROC **`0.8345`**, SHD **`3.71`** | **显著提升**（远超修复版 NRI `0.5893` / ACD `0.5979`） |
| **控制器接口与评测分支统一** | 存在接口差异；部分脚本分支不统一 | 全部 6 家族共享 [Stage53WMPlannerAdapter](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage53/fork_jepa_planner_s53.py#L41-L260)（置换等变 `<2e-6`、缓存与批处理误差 `0.00e+00`），主指标统一 `heldout_23 [2,3]` | **已彻底修复** |
| **官方基准一致与任务可解性** | 含自造 `TwoRoom`；CausalWorld 仅动单指（`picking=0.0%` 物理不可解）；PushT/CW 仅算中心点距 | **0 自造基准**（仅 8 个原生官方基准）；CausalWorld 9D 三指同步抓取升举实测 **`85.0%`**；Oracle Fork-JEPA CEM 验证 FetchPush **`100.0%`**、PushT **`82.2%`** IoU、CW-Push **`87.0%`** 3D IoU | **已彻底修复** |
| **Official-8 统一 Fork-JEPA CEM 闭环控制** | 未统一到多步连续官方动作 CEM | **`WhatIf-v6 (no_exo)`** 8 基准均值：官方成功率 **`14.84%`**（最强基线 `3.91%` 的 **`3.80×`**）、官方 Frac/IoU **`19.26%`**（最强基线 `6.19%` 的 **`3.11×`**） | **大幅领先全部世界模型与官方 RL** |
| **如实汇报的真实短板（未回避）** | — | ① `WhatIf-v6` 单步 `bs=1` 规划延迟 `4.19–4.91s`（慢于 `Fork-JEPA 0.79s`）；② All-13 同 2,000 步预算下因放开两组高维双线性算子，`v6` 单步 `R²` (`70.69%`) 略低于 `v5` (`72.03%`)；③ Official-8 单步全实体 `R²` 上 `Fork-JEPA` (`88.21%`) 略高于 `WhatIf-v6` (`87.49%`)；④ `FetchSlide` 与 `CausalWorld >90%` 严苛体积阈值在所有学习型方法上仍为 `0.0%` | **真实瓶颈已清晰定位** |

---

## 2. 缺陷根因与修复方法（人话讲清 + 少量核心向量公式）

### 2.1 修复一：清除 150,111 个遗留无训练参数 & 打破双线性算子零初始化死锁

**旧代码到底坏在哪里？（法医级实测核对）**
1. **150,111 个“僵尸参数”**：Stage 49–52 的 `PureNeuralSCMWhatIfV4/V5` 直接继承了早期 `DirectedNeuralOpWhatIf`，把 7 个当前损失函数完全不再调用的旧模块一并带进了 `state_dict`：`exo_gate` (`7,497`) + `exo_log_decay` (`1`) + `reward_head` (`65,232`) + `reward_mean` (`145`) + `regime` (`42,340`) + `position_dist` (`33,156`) + `reward_dist` (`1,740`) = **精确 `150,111` 个参数全程 `grad is None`**。
2. **差分与拓扑切换双线性算子“零点死锁”**：在旧代码 `directed_model.py` 中，`delta_msg[-1]` 与 `switch_msg[-1]` 的末层权重和偏置被初始化为全零。而该层输出同时拆分出低秩双线性算子的左因子 `U` 与右因子 `V`：
   ```text
   m_op(h) = U(z) @ (V(z)^T @ h)
   ```
   其中 `h` 为节点潜状态向量，`U(z), V(z)` 为由边特征 `z` 经末层线性投影生成的低秩因子矩阵。当初始化满足 `U = 0` 且 `V = 0` 时，链式法则给出：
   ```text
   dL / dU = (dL / dm_op) @ (V^T @ h)^T = 0
   dL / dV = h @ (U^T @ (dL / dm_op))^T = 0
   ```
   这是一个**精确的零梯度双线性鞍点**！实测 Stage 52 训练 2,000 步后的 `wm_all13_whatif_v5_mem.pt` 证实：`delta_msg.6.weight[153:]` 与 `switch_msg.6.weight[153:]` 的最大绝对值均为 **`0.000000`**，`delta_op_scale` 仅因 AdamW weight decay 从 `0.25` 衰减到 `[0.2479, 0.2479]`，自始至终没有收到任何梯度更新！此外 `retention[-1]` 和 `mem_cand_z[-1]` 也因零初始化在首步产生零梯度。

**Stage 53 修复方案（[pure_neural_v6.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage53/pure_neural_v6.py)）：**
- 实现完全独立、零历史包袱的 `PureNeuralSCMWhatIfV6(nn.Module)`，彻底移除上述 7 个未用模块及 4 个平移不变的 softmax 冗余偏置（同时新增 2 个独立的拓扑切换尺度参数 `switch_op_scale`，使 `v6_mem` 有效参数为 `2,747,578`，较 `v5` 净减少 `150,113`；`v6_no_exo` 为 `2,721,320`）；
- 对 `delta_msg[-1].weight` 与 `switch_msg[-1].weight` 改用 `N(0, 0.02^2)` 小随机初始化，对 `retention[-1]` 与 `mem_cand_z[-1]` 改用 `N(0, 0.01^2)` 初始化，为拓扑切换通道配置独立可学习的 `switch_op_scale`，彻底消除零梯度鞍点；
- 全网络经反向传播检查确认：**`None-grad = 0`、`Zero-grad = 0`**。

---

### 2.2 修复二：统一基线控制器接口与反事实评测分支

- **零偏差统一规划接口（[Stage53WMPlannerAdapter](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage53/fork_jepa_planner_s53.py#L41-L260)）**：所有 6 个世界模型家族（`WhatIf-v6`、`Fork-JEPA`、`LeWM`、`CF-JEPA`、`DINO-WM`、`Slot-SSM`、`Official-EGNN-Vel`）接收完全相同的官方实体观测历史 `(x, fact, fa, role, parts, part_mask, widths)`，展开完全相同的连续官方动作序列 `A in [-1, 1]^{P x H x act_dim}`，严格在幕边界调用 `reset_memory()` 杜绝跨幕记忆污染，且验证置换等变误差 `< 2e-6`、缓存与非缓存展开误差 `0.00e+00`、向量化批处理与逐幕顺序规划误差 `0.00e+00`。
- **统一评测分支与去泄漏**：主反事实 `R²` 指标在全部模型（含 `CF-JEPA`）上强制使用同一保留分支集合 `heldout_23 = [2, 3]`（`k=0` 为零动作基线、`k=1` 保留作 `CF-JEPA` 残差参考源），彻底消除此前 `CF-JEPA` 评测 `[2,3]` 而其他模型评测 `[1,2,3]` 的分母偏差，并同步单独报告 `active_123 = [1,2,3]` 供交叉核验；同时阻断任何 `k_log` 分支编号泄漏。

---

### 2.3 修复三：规划器对齐 Fork-JEPA + 100% 官方接口一致性（零自造 benchmark）

1. **剔除自造环境，只保留 8 个 100% 原生官方第三方基准（[official_envs_s53.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage53/official_envs_s53.py)）**：
   - 显式排除自定义 `TwoRoomHiddenZoneEnv`；
   - 全部 8 个基准直接调用未修改的上游官方环境、官方观测空间、官方连续动作空间、官方奖励函数与官方成功判据：
     - `fetch_push` / `fetch_slide`：`gymnasium_robotics==1.4.2` (`FetchPushDense-v4` / `FetchSlideDense-v4`，4D 官方动作 `[dx,dy,dz,grip]`，`frameskip=2`，50 原生步，官方 `is_success` `<= 0.05m`)；
     - `ogbench_single` / `ogbench_double`：`ogbench` (`cube-single-play-v0` / `cube-double-play-v0`，官方 `task_id=1..5`，5D 官方动作 `[dx,dy,dz,yaw,grip]`，`frameskip=5`，官方稀疏奖励与全方块 `<= 0.04m` `info["success"]`)；
     - `pusht`：`diffusion_policy` 原版 `PushTEnv`（2D 官方目标位置动作，`frameskip=5` 对齐 LeWM / Fork-JEPA，官方多边形 IoU 覆盖率 `coverage / 0.95`）；
     - `cw_pushing` / `cw_picking` / `cw_stacking2`：原版 `causal_world`（`end_effector_positions`，**9D 三指同步控制**，`frameskip=5`，官方稠密奖励与 3D 体积 IoU `fractional_success > 0.9`）。
   - 修复了 PyMunk（`PushTEnv` 先设 `block.angle` 再设 `block.position` 并重建空间缓存）和 PyBullet（`CausalWorld` 使用官方 `get_state()/set_state()` + 机器人/任务内部缓存还原）的分叉复原确定性，8 基准分叉复原误差均在 `0.0` 到 `4.3e-4` 之间。
2. **修复动作封装与任务不匹配**：
   - 旧版 `native.py` 在 CausalWorld 每步只移动 1 根手指并冻结其余 2 根，导致 `cw_picking`（必须三指合拢夹持举起）在 Stage 52 中全军覆没（全部 18 种方法均为 `0.0%`）；
   - 新版 `official_action_to_node_action` 将官方 9D 动作无损同步映射到全部 3 个手指节点，实测 25 步三指合拢举起即可把 `cw_picking` 的官方 3D 体积 `fractional_success` 从 **`0.0%` 拉升至 `85.0%`**！
3. **修复目标评分与官方成功条件不一致（`official_aligned_score_torch`）**：
   - `Fetch*`：精确对齐官方米制距离 `-||p_obj - g||_2`（相关系数 `1.0000`）+ 0.05m 软成功球奖励；
   - `OGBench`：对全部目标方块求和（解决双块遗漏第二块的问题），对齐 `<= 0.04m` 判据；
   - `PushT`：精确计算 T 型块在 SE(2) 下的 **8 个多边形顶点距离**（同时约束位置 `(x,y)` 与旋转角 `theta`；同一中心点但旋转 180° 时评分严格由 `0.00` 跌至 `-1.41`，对齐官方多边形 IoU）；
   - `CausalWorld`：经可微 Gram-Schmidt 重建 SO(3) 旋转矩阵，对所有目标立方体的 **8 个 3D 角点** 计算 6D 体积对齐误差（对齐官方 3D 体积 `fractional_success`）。
4. **规划器对齐 Fork-JEPA / LeWM（[ForkJEPATrajectoryCEM](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage53/fork_jepa_planner_s53.py#L365-L515)）**：
   - 直接在官方连续动作序列空间 `A in [-1, 1]^{H x act_dim}` 上执行迭代高斯交叉熵优化（`H=5, P=128, E=16, I=6`，动量平滑 `m=0.25`，滚动时域热启动，每步仅执行首动作 `a*_0`）：
   ```text
   J(A_{0:H-1}) = sum_{t=0}^{H-1} w_t * S_official(x_hat_{t+1}, g),   w_{H-1} = gamma^{H-1} + 2.0
   mu_{r+1}  = 0.25 * mu_r  + 0.75 * mean(Elite_E(A))
   std_{r+1} = 0.25 * std_r + 0.75 * std(Elite_E(A))
   ```
   其中 `S_official` 为上述与官方成功条件严格一致的可微评分函数，所有世界模型使用**完全相同的 `H=5, P=128, E=16, I=6`、完全相同的随机数种子与对称 BF16 推理**。

---

## 3. 自动化修复核验（10/10 全部通过）与实训权重审计

完整机器可复核 JSON 见 [verify_all_fixes_s53.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage53/verify_all_fixes_s53.json)（运行入口：[verify_all_fixes_s53.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage53/verify_all_fixes_s53.py)）：

| 编号 | 核验项目 | 实测关键指标 | 结果 |
|---:|---|---|---|
| 1 | 清理遗留死参数 | `v6_mem=2,747,578`（较 `v5` 净剪除 `150,113`），`None-grad=0`，`Zero-grad=0` | **PASS** |
| 2 | 差分/拓扑切换双线性算子活性 | 修复前 Stage 52 权重最大值为 `0.0000`；修复后首步即产生有效梯度与权重移动 (`2.91e-3 / 2.96e-3`) | **PASS** |
| 3 | 缓存一致性与跨幕记忆隔离 | 缓存 vs 非缓存最大差 `0.0e+00`；重置后跨幕记忆污染差 `0.0e+00` | **PASS** |
| 4 | 全基线控制器接口一致性 | 6 大家族均通过统一 `Stage53WMPlannerAdapter`，置换等变误差 `0.0` 到 `1.7e-6` | **PASS** |
| 5 | 统一评测分支 `heldout_23` | `Eff` 与 `TgtEff` 差 `0.0e+00`，`k_log` 分支泄漏已阻断 | **PASS** |
| 6 | 100% 官方 API 一致性与分叉确定性 | 8 个原生官方基准（0 自造），RNG 状态严格保全，分叉复原误差 `0.0`–`4.3e-4` | **PASS** |
| 7 | 官方动作空间与多执行器同步控制 | CausalWorld 三指同步位移 `[3.54, 4.12, 3.28]`，全部 8 基准动作维度与官方一致 | **PASS** |
| 8 | 目标评分与官方成功条件一致 | PushT 旋转 180° `-0.00 vs -1.41`；CW 6D+双块；OGBench 全方块；Fetch 相关系数 `1.0000` | **PASS** |
| 9 | Fork-JEPA CEM 与 9D 三指可解性实测 | Oracle CEM: FetchPush **`100.0%`**、PushT **`82.2%`** IoU、CW-Push **`87.0%`** 3D IoU；CW-Pick 9D 举起 **`85.0%`**（旧版 `0.0%`） | **PASS** |
| 10 | 官方 RL Gymnasium 封装一致性 | 有限观测、精确官方动作维、TimeLimit 正确返回 `truncated=True` | **PASS** |

**实训完成后的权重铁证（来自 [r2_official8_s53_test.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage53/r2_official8_s53_test.json) 与 [r2_all13_v6_vs_s52_confirm_s52.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage53/r2_all13_v6_vs_s52_confirm_s52.json)）：**

| 检查点 | 有效参数量 | 死参数 | `delta_msg` 算子 max / RMS | `switch_msg` 算子 max / RMS | `delta_op_scale` | `switch_op_scale` |
|---|---:|---:|---:|---:|---|---|
| Stage 52 `wm_all13_whatif_v5_mem.pt`（修复前，2,000 步） | `2,897,691` | **`150,111`** | **`0.000000`** / `0.000000` | **`0.000000`** / `0.000000` | `[0.2479, 0.2479]` | *(共用 dead)* |
| Stage 53 `wm_all13_whatif_v6_no_exo.pt`（All-13，2,000 步） | `2,721,320` | **`0`** | **`0.241716`** / `0.046946` | **`0.185724`** / `0.036566` | `[0.3453, 0.4069]` | `[0.2861, 0.3568]` |
| Stage 53 `wm_all13_whatif_v6_mem.pt`（All-13，2,000 步） | `2,747,578` | **`0`** | **`0.228929`** / `0.043104` | **`0.164649`** / `0.036996` | `[0.3290, 0.3738]` | `[0.2756, 0.3746]` |
| Stage 53 `wm_off8_whatif_v6_no_exo.pt`（Official-8，1,200 步） | `2,721,320` | **`0`** | **`0.150539`** / `0.037504` | **`0.149799`** / `0.031241` | `[0.3056, 0.3312]` | `[0.2920, 0.3493]` |
| Stage 53 `wm_off8_whatif_v6_mem.pt`（Official-8，1,200 步） | `2,747,578` | **`0`** | **`0.165429`** / `0.035992` | **`0.131844`** / `0.030937` | `[0.3052, 0.3248]` | `[0.2788, 0.3550]` |

---

## 4. 实验结果 A：100% 官方 8 基准全量对比（零自造 benchmark）

### 4.1 预算与协议透明说明
- **离线世界模型训练数据（全模型完全一致）**：每官方基准 `1,536` 训练场景 × `K=4` 配对分叉 = **`6,144` 官方环境步/基准**（8 基准合计 `49,152` 步），验证集 `256` 场景/基准、独立测试集 `256` 场景/基准（严格不交 31-bit 哈希种子），全部 7 个世界模型同练 `1,200 × 8` 步（BF16），容量匹配在 `2.72M–2.99M` 活跃参数（`0` 死参数）；**世界模型训练全程不使用任何官方环境奖励信号**。
- **在线官方 RL 基线预算**：每个官方基准独立在线交互 **`16,000` 官方环境步**（为世界模型离线单域步数的 **`2.6×`**），直接优化官方原生奖励，绝不调弱基线（`SimBa-SAC` 在 PushT 与 CausalWorld 均学出了强稠密回报）。
- **闭环评测种子与规划器**：全部 13 种方法在完全相同的 16 个官方评测种子 (`6200000..6200015`) 上运行；全部 8 组世界模型使用完全相同的 `ForkJEPATrajectoryCEM` (`H=5, P=128, E=16, I=6`)。

### 4.2 Official-8 独立测试集统一反事实预测 `R²`（`heldout_23` 主表 & `active_123`）

数据来源：[r2_official8_s53_test.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage53/r2_official8_s53_test.json)（另存验证集 [r2_official8_s53_val.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage53/r2_official8_s53_val.json)）：

| 模型（100% Official-8 Test，`heldout_23 [2,3]`） | CF-State `R²` | CF-Outcome `R²` | CF-Effect `R²` | **Target-Obj Dyn `R²`** | **Target-Obj Eff `R²`** | Crosstalk RMSE ↓ | `active_123` TgtDyn / TgtEff |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`WhatIf-v6 (no_exo)`** | `93.42%` | `87.49%` | `84.19%` | **`49.67%` (#1)** | `34.82%` | `0.2239` | **`51.21%` (#1)** / **`38.08%` (#1)** |
| **`WhatIf-v6 (mem, Rung-2)`** | `93.35%` | `87.16%` | `84.20%` | `48.32%` | `32.88%` | `0.2153` | `49.15%` / `35.12%` |
| **`WhatIf-v6 (mem, Rung-3)`** | `93.40%` | `87.92%` | `84.21%` | `49.50%` (#2) | `33.13%` | `0.2103` | `50.09%` / `35.33%` |
| `Fork-JEPA (AdaLN)` | **`94.02%`** | **`88.21%`** | **`85.65%`** | `48.53%` | **`35.48%`** | **`0.2032`** | `49.80%` / `37.81%` |
| `Slot-SSM` | `93.89%` | `87.70%` | `84.67%` | `47.08%` | `30.09%` | `0.2206` | `48.75%` / `33.29%` |
| `LeWM (AdaLN-AR)` | `93.60%` | `87.61%` | `83.04%` | `46.34%` | `28.44%` | `0.2054` | `47.56%` / `30.96%` |
| `CF-JEPA (AdaLN Eq.2)` | `91.95%` | `85.98%` | `83.04%` | `31.50%` | `28.44%` | `0.3150` | *(仅 `heldout_23`)* |
| `DINO-WM (State)` | `92.43%` | `84.56%` | `79.42%` | `37.60%` | `15.57%` | `0.2423` | `39.31%` / `20.03%` |
| `Official EGNN-Vel` | `90.99%` | `81.42%` | `76.56%` | `40.32%` | `15.13%` | `0.2150` | `42.02%` / `19.72%` |

> **关键发现**：在 8 基准单步开环 `test` 上，`WhatIf-v6 (no_exo)` 的**目标被操作物体动力学 `TargetDyn R²` (`49.67%`) 位居第一**，并在 `FetchPush`（`TgtEff 54.11% vs 49.48%`）、`PushT`（`43.41% vs 40.26%`）、`CW-Pushing`（`41.48% vs 40.05%`）和 `CW-Picking`（`20.85% vs 19.46%`）的目标物体效应上领先 `Fork-JEPA`（且在 `Official-8 val` 上 `TgtEff 37.66% vs 34.47%` 与 `active_123` 上 `38.08% vs 37.81%` 均第一）；而全实体均值上 `Fork-JEPA` 略高（`88.21% vs 87.49%`），主要是因为 CausalWorld 3 根机械手指在 9D 命令下位移极大、占主导方差。但下面的闭环控制证明：**决定多步规划成败的正是被操作物体的低串扰因果预测，而非机械臂自身运动学拟合！**

### 4.3 Official-8 统一 Fork-JEPA Trajectory CEM vs 官方 RL 闭环控制全表

数据来源：[results/stage53/off8_fjc_*.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage53) 与 [results/stage53/off8_rl_*.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage53)（16 幕均值，格式为 `官方Return / 官方成功率%`；`PushT` 括号内为官方多边形 IoU 覆盖率%）：

| 方法（统一官方接口） | **8 域官方成功率** | **8 域官方 Frac/IoU** | FetchPush | FetchSlide | OGBench-Single | OGBench-Double | PushT (Ret / IoU) | CW-Push Ret | CW-Pick Ret | CW-Stack2 Ret | `bs=1` 延迟 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`WhatIf-v6 (no_exo)` + Fork-JEPA CEM** | **`14.84%`** | **`19.26%`** | **`-7.41 / 37.5%`** | `-24.05 / 0.0%` | **`+2.31 / 62.5%`** | **`+0.69 / 18.8%`** | **`+11.86 / 35.4%`** | `-8.38` | **`-0.53`** | **`+0.39`** | `4910 ms` |
| **`WhatIf-v6 (mem)` + Fork-JEPA CEM** | **`4.69%`** (#2) | **`9.28%`** (#2) | `-8.38 / 6.2%` | `-21.16 / 0.0%` | `+0.56 / 18.8%` | **`+0.44 / 12.5%`** | `+10.14 /` **`36.7%`** | **`-5.17`** | `-0.54` | `+0.36` | `4193 ms` |
| `DINO-WM (State)` + Fork-JEPA CEM | `3.91%` | `6.19%` | `-9.78 / 6.2%` | `-22.95 / 0.0%` | `+0.44 / 25.0%` | `+0.00 / 0.0%` | `+0.87 / 17.4%` | `-12.80` | `-2.99` | `-5.21` | `597 ms` |
| `Fork-JEPA (AdaLN)` + Fork-JEPA CEM | `3.91%` | `6.06%` | `-9.79 / 6.2%` | `-22.90 / 0.0%` | `+0.38 / 18.8%` | `+0.12 / 6.2%` | `+1.59 / 16.6%` | `-9.53` | `-1.77` | `-2.93` | `790 ms` |
| `Slot-SSM` + Fork-JEPA CEM | `3.91%` | `5.46%` | `-9.68 / 6.2%` | `-22.95 / 0.0%` | `+0.69 / 25.0%` | `+0.00 / 0.0%` | `+1.69 / 11.5%` | `-6.74` | `-1.64` | `-2.77` | `1464 ms` |
| `Official EGNN-Vel` + Fork-JEPA CEM | `1.56%` | `5.00%` | `-10.13 / 6.2%` | **`-20.52`** `/ 0.0%` | `+0.44 / 6.2%` | `+0.00 / 0.0%` | `+1.94 / 25.9%` | `-7.84` | `-1.80` | `-1.39` | `489 ms` |
| `LeWM (AdaLN-AR)` + Fork-JEPA CEM | `0.78%` | `3.27%` | `-9.97 / 0.0%` | `-21.93 / 0.0%` | `+0.12 / 6.2%` | `+0.00 / 0.0%` | `+0.92 / 17.8%` | `-10.85` | `-2.62` | `-4.90` | `787 ms` |
| `CF-JEPA (Naive Prosp)` + Fork-JEPA CEM | `0.78%` | `2.75%` | `-9.72 / 6.2%` | `-22.17 / 0.0%` | `+0.00 / 0.0%` | `+0.00 / 0.0%` | `+0.52 / 14.7%` | `-10.85` | `-4.66` | `-4.96` | `809 ms` |
| `SimBa-SAC` (ICLR'25, 16k 在线官方奖励) | `1.56%` | `5.34%` | `-9.78 / 6.2%` | `-21.98 /` **`6.2%`** | `+0.00 / 0.0%` | `+0.00 / 0.0%` | `+11.83 / 30.2%` | **`+4.16`** | **`+5.00`** | **`+3.31`** | `0.7 ms` |
| `SB3-SAC` (16k 在线官方奖励) | `0.78%` | `2.33%` | `-9.78 / 6.2%` | `-21.26 / 0.0%` | `+0.00 / 0.0%` | `+0.00 / 0.0%` | `+1.40 / 12.4%` | `-10.60` | `-3.77` | `-9.74` | `1.3 ms` |
| `SB3-PPO` (16k 在线官方奖励) | `0.78%` | `2.13%` | `-9.78 / 6.2%` | `-22.89 / 0.0%` | `+0.00 / 0.0%` | `+0.00 / 0.0%` | `+5.39 / 10.8%` | `-15.01` | `-1.69` | `-10.57` | `0.4 ms` |
| `Official TQC` (16k 在线官方奖励) | `0.78%` | `2.03%` | `-10.21 / 6.2%` | `-23.07 / 0.0%` | `+0.00 / 0.0%` | `+0.00 / 0.0%` | `+3.54 / 10.0%` | `-8.20` | `-6.30` | `-1.82` | `1.3 ms` |
| `Zero Action`（零动作参考） | `0.78%` | `2.04%` | `-9.78 / 6.2%` | `-23.07 / 0.0%` | `+0.00 / 0.0%` | `+0.00 / 0.0%` | `+4.55 / 10.1%` | `-3.01` | `-3.35` | `-5.06` | `0.0 ms` |

**为什么“单步 R² 接近的 Fork-JEPA，在 5 步闭环 Fork-JEPA CEM 中却大幅落后于 WhatIf-v6”？**
我们做了直接轨迹诊断（`FetchPush` 同一初态）：无图全连接注意力模型（`Fork-JEPA / LeWM / DINO-WM`）在 5 步滚动展开中存在虚假跨实体串扰，CEM 会找到“夹爪远离木块却幻想木块自行飘向目标”的对抗动作（实测夹爪与木块距离拉大至 `3.66` 单位，最终停留在近零动作成功率 `6.2%`）；而 `WhatIf-v6` 依靠稀疏因果图 + 修复激活的接触差分/拓扑切换双线性算子，在未接触时不会幻想物体移动，因此 CEM 被迫先驱动夹爪贴近物体（距离 `0.46`）再精确推动入靶——这直接在 **FetchPush (`37.5% vs 6.2%`)、OGBench-Single (`62.5% vs 18.8%`)、OGBench-Double (`18.8% vs 6.2%`)、PushT (`+11.86 / 35.4% vs +1.59 / 16.6%`)** 上拉开了 **`3×` 到 `7.5×`** 的代差！

---

## 5. 实验结果 B：All-13 严格修复前后对照 & Suite-9 无监督因果发现

### 5.1 Suite-9 无监督因果图发现（0 边标签，[causal_discovery_v6_vs_s52.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage53/causal_discovery_v6_vs_s52.json)）

| 方法（Suite-9 9 域 OOD 接触因果图，0 边标签） | Graph AUROC ↑ | Graph AP ↑ | Val-Thr F1 ↑ | Best-F1 ↑ | SHD / 图 ↓ |
|---|---:|---:|---:|---:|---:|
| `NRI (Kipf'18, Stage 52 修复版)` | `0.5893` | `0.2656` | `0.3788` | `0.3840` | `10.96` |
| `ACD (Lowe'22, Stage 52 修复版)` | `0.5979` | `0.3724` | `0.4380` | `0.4416` | `10.02` |
| `WhatIf-v5 (no_exo)`（修复前，死算子） | `0.7616` | `0.5829` | `0.5345` | `0.5534` | `7.10` |
| **`WhatIf-v6 (no_exo)`（修复后，活算子）** | **`0.7819`** (`+0.020`) | **`0.6036`** (`+0.021`) | **`0.5731`** (`+0.039`) | **`0.5827`** | **`3.49`** (**`-50.8%`**) |
| `WhatIf-v5 (mem)`（修复前，死算子） | `0.8168` | `0.6529` | `0.5991` | `0.6136` | `4.84` |
| **`WhatIf-v6 (mem)`（修复后，活算子）** | **`0.8345`** (`+0.018`, **#1**) | `0.6294` | `0.5729` | `0.5955` | **`3.71`** (**`-23.3%`**) |

激活 `delta_msg` 和 `switch_msg` 后，模型不再把接触切换的动力学误差摊到非接触边上，**结构汉明距离 SHD 暴降 23%–51%**，无监督因果图 AUROC 达到 **`0.8345`**！

### 5.2 All-13 统一 `heldout_23` 反事实 `R²`（修复前后严格同数据同 2,000 步对照）

数据来源：[r2_all13_v6_vs_s52_confirm_s52.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage53/r2_all13_v6_vs_s52_confirm_s52.json)（另存验证集 [r2_all13_v6_vs_s52_val.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage53/r2_all13_v6_vs_s52_val.json)）：

| 模型（All-13 `confirm_s52`，统一 `heldout_23 [2,3]`） | Suite-9 OOD Eff / TgtEff | New-4 Confirm Eff / TgtEff | **All-13 Out** | **All-13 Eff** | **All-13 TgtEff** | **All-13 CT ↓** |
|---|---:|---:|---:|---:|---:|---:|
| **`WhatIf-v6 (no_exo)`**（修复后，0 死参） | `70.51% / 44.45%` | `71.09% / 39.70%` | `80.46%` | **`70.69%`** | **`42.99%`** | **`0.1780` (#1)** |
| **`WhatIf-v6 (mem, Rung-3)`**（修复后，0 死参） | `70.71% / 44.09%` | `70.11% / 38.52%` | `80.74%` | `70.52%` | `42.38%` | `0.1837` |
| `WhatIf-v5 (no_exo)`（修复前，150k 死参/死算子） | `71.95% / 46.62%` | `72.20% / 42.45%` | `81.49%` | `72.03%` | `45.33%` | `0.1799` |
| `WhatIf-v5 (mem, Rung-3)`（修复前） | `71.94% / 46.62%` | `70.97% / 41.82%` | `81.52%` | `71.64%` | `45.14%` | `0.1792` |
| `Fork-JEPA (AdaLN)` | `66.78% / 40.60%` | `77.92% / 43.28%` | `81.94%` | `70.20%` | `41.42%` | `0.1889` |
| `Slot-SSM` | `67.87% / 41.63%` | `69.79% / 23.73%` | `79.61%` | `68.46%` | `36.12%` | `0.2344` |
| `LeWM (AdaLN-AR)` | `65.27% / 37.46%` | `73.62% / 32.77%` | `80.88%` | `67.84%` | `36.02%` | `0.2002` |
| `CF-JEPA (AdaLN Eq.2)` | `65.27% / 37.46%` | `73.62% / 32.77%` | `68.96%` | `67.84%` | `36.02%` | `0.4092` |
| `Official EGNN-Vel` | `64.71% / 37.19%` | `66.13% / 33.40%` | `76.44%` | `65.15%` | `36.03%` | `0.1972` |
| `DINO-WM (State)` | `64.00% / 35.60%` | `66.87% / 22.28%` | `77.02%` | `64.88%` | `31.50%` | `0.2551` |

> **如实解读（不回避权衡）**：修复后的 `WhatIf-v6 (no_exo)` 在 All-13 上**仍全面领先所有 6 个非 WhatIf 基线**（`CF-Eff 70.69% > Fork-JEPA 70.20%`、`TgtEff 42.99% > 41.42%`）并取得了**全场最低串扰 `0.1780`（甚至低于 `v5` 的 `0.1799`）**；但在相同 2,000 步预算下，`v6` 单步 `R²` 较 `v5` 略有回落（`70.69% vs 72.03%`）。原因是 `v6` 从第 0 步起真正放开了两组此前全零冻结的高维双线性消息算子（训练至 2,000 步时验证误差仍在单调下降：`1600: 0.3753 → 1800: 0.3725 → 2000: 0.3714`）。这说明活跃的高阶算子换来了更锐利的因果图（SHD 减半）和更低的串扰，但在有限步数内优化更慢，后续可通过适度谱归一化/残差门控预热或稍长步数兼得单步 `R²` 与结构精度。

---

## 6. 诚实总结：已完成项、未达标/遗留瓶颈与下一步建议

### 已完成并核验通过
1. `WhatIf-v6` 完全清除 `150,111` 遗留死参数，激活 `delta_msg` 与 `switch_msg` 双线性算子（`0 None-grad`、`0 Zero-grad`、实训权重增长至 `0.15–0.24`）；
2. 所有基线控制器接口与 `heldout_23` 反事实评测分支彻底统一（`0.00e+00` 等价与缓存一致，0 泄漏）；
3. 剔除自造 benchmark，构建 100% 原生官方接口 8 基准套件，修复 CausalWorld 9D 三指同步封装及四类任务目标评分对齐，并将全部世界模型统一到 `ForkJEPATrajectoryCEM`；
4. 在 100% 官方接口下，`WhatIf-v6 (no_exo)` 的闭环控制 8 基准官方成功率达到 **`14.84%`**、官方 Frac/IoU 达到 **`19.26%`**，为最强世界模型基线（`Fork-JEPA 3.91% / 6.06%`、`DINO-WM 3.91% / 6.19%`）及最新在线官方 RL 基线（`SimBa-SAC 1.56% / 5.34%`）的 **`3.1×–3.8×`**。

### 尚未解决的真实瓶颈与下一步
1. **单步规划延迟（`bs=1`）**：当前 `WhatIf-v6` 在 8 子步 GNN + 未编译 Python 循环下，`H=5, P=128, I=6` 单环境 `bs=1` 延迟为 `4.19–4.91s`（慢于 `Fork-JEPA 0.79s`；向量化多环境批处理已提升 GPU 吞吐 `10.6×`）。下一步应使用 `torch.compile` + 融合子步积分（或从 8 子步压缩为 4 子步）把单步 `bs=1` 延迟压到 `< 300ms`。
2. **高难物理任务突破**：`FetchSlide` 需要超过 `H=5`（10 物理步）的长时弹道预判，而 `CausalWorld` 严格 `>90%` 3D 体积重合需要长时精密三指抓取/堆叠——虽然 Stage 53 已证明任务在 9D 同步接口下完全可解（`85%–87%`），但所有学习型世界模型与 16k 步 RL 在该严格阈值下仍为 `0.0%`，后续可结合更长规划时域或 `WhatIf-v6` 世界模型辅助的策略蒸馏/混合在线微调进一步攻克。
3. **单步 `R²` 与活跃算子正则化**：给刚激活的 `delta_msg` / `switch_msg` 加入温和的残差门控预热（前 200 步平滑放开），有望在保持 SHD `-50.8%` 和闭环控制 `3.8×` 领先的同时，将 All-13 与 Official-8 单步 `R²` 一并拉回历史新高。

---

## 7. 关键源码与原始结果文件索引
- 修复后纯神经主模型：[whatif/stage53/pure_neural_v6.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage53/pure_neural_v6.py)
- 100% 官方 8 基准套件与任务对齐评分：[whatif/stage53/official_envs_s53.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage53/official_envs_s53.py)、[whatif/stage53/official_py310_worker.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage53/official_py310_worker.py)
- Fork-JEPA 对齐多步轨迹 CEM 与零偏差统一适配器：[whatif/stage53/fork_jepa_planner_s53.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage53/fork_jepa_planner_s53.py)
- 10 项自动化修复验收脚本与结果：[whatif/stage53/verify_all_fixes_s53.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage53/verify_all_fixes_s53.py)、[results/stage53/verify_all_fixes_s53.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage53/verify_all_fixes_s53.json)
- 完整训练、评测、因果图与出图脚本：[collect_official_s53.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage53/collect_official_s53.py)、[train_and_eval_s53.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage53/train_and_eval_s53.py)、[eval_cd_v6.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage53/eval_cd_v6.py)、[figures_stage53.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage53/figures_stage53.py)
- 核心实验结果 JSON：[r2_official8_s53_test.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage53/r2_official8_s53_test.json)、[r2_official8_s53_val.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage53/r2_official8_s53_val.json)、[r2_all13_v6_vs_s52_confirm_s52.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage53/r2_all13_v6_vs_s52_confirm_s52.json)、[r2_all13_v6_vs_s52_val.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage53/r2_all13_v6_vs_s52_val.json)、[causal_discovery_v6_vs_s52.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage53/causal_discovery_v6_vs_s52.json)
