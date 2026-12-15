# Stage 63（Phase 1）阶段报告：洁净三支柱 `WhatIf-v9` 反事实世界模型、CUDA Graph 加速与官方四方同协议评测

> **交付范围**：本报告对应 Stage 63（Phase 1：反事实世界模型），覆盖架构回归洁净三支柱、`CUDAGraph` 训练与推理双端加速、8 个官方基准 `8,192 / 256 / 256` 三分支分叉数据集构建、`WhatIf-v9 / Fork-JEPA / LeWM / CF-JEPA` 四方同协议评测（同时报告物理状态分解 `RMSE / R²` 与对齐后的 Fork-JEPA 附录 C.1 `M-ID / M-ID-DELTA` 探针），以及全量 2,048 根训练权重因果审计。Phase 2（`Block-CF-CAPPO` 与三协议决策评测）在 Stage 64 独立交付。

---

## 一、核心结论一览

1. **回归洁净三支柱主线，参数减至 1.62M（较 13.56M `Fork-JEPA` 小 8.4×），彻底零旁路、零死参数**：
   - 基于 Stage 62 洁净强基座 `v8.6 Ab: No-DeltaMsg + No-Exo`，永久移除冗余的 `delta_msg` 与开环加性旁路 `NeuralExo`（禁用模块参数键均为 `0`，全部 3 个变体死参数张量均为 `0`）。
   - 全部 7 项预训练验证门控 **7/7 PASS**（[verification_stage63.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage63/verification_stage63.json)）：`M_kin ∩ M_contact = 0`、`PROPRIO → OBJ = 0`、18 维被动零捷径误差 `0.0`、`OGB-Double` 槽位置换等变误差 `2.38e-7`、初始化条件 `SE(2)` 接触等变误差（位置 `1.21e-7`、Rot6 `2.98e-7`、接触门 `2.98e-8`）。
2. **CUDA Graph 训练与推理双端实测 8×–9× 加速与高精度数值对齐**：
   - 训练引擎 `CUDAGraphTrainerV9` 将全步前向 + 多起点 + 反向捕获至显式 `torch.cuda.CUDAGraph`，单微步耗时从 **`5,101.4 ms → 550.2 ms`（`9.27×` 加速）**，FP32 损失与梯度最大误差均为 **`0.0e+00`**（连续 10 步 `AdamW` 参数误差亦为 `0.0e+00`）。
   - 推理引擎 `FastSparseWhatIfV9` 将稀疏有效边与多步推演捕获至显式 CUDA Graph，`10×300×H5` 规划推演从 **`8,601.5 ms → 1,047.8 ms`（`8.21×` 相对 Dense 加速；`9.19×` 相对 Sparse Eager 加速）**，相对 Dense 参照的 FP32 位置最大误差 **`4.77e-7`**、本体误差 **`1.19e-7`**。
3. **官方 8 域 `8,192 / 256 / 256` 测试集核心成绩（各最终模型均按验证集挑选 `best_step`）**：
   - **`whatif_v9_main`**（`best_step=2800`）在 8 域 2,048 个测试分叉根上取得：
     - **H1 被动物体 `PosEff R² = +49.70%`、`PosDisp R² = +64.08%`**（均高于 Stage 62 洁净基座 `49.18% / 59.40%`，且 `MP5` 5 域均值达 **`+69.82%`**，其中 `OGB-Double +89.19%`、`OGB-Single +88.92%`、`FetchPush +68.68%`、`FetchSlide +57.08%`、`PushT +45.24%`）；
     - **H5 被动物体 `PosEff R² = +30.36%`、`PosDisp R² = +54.68%`**（`H5 PosDisp` 高于 Stage 62 参考值 `45.04%` 达 `+9.63pp`；而 Stage 62 不同数据/分叉协议下的 `H5 PosEff +34.73%` 仍高于本阶段 `whatif_v9_main +30.36%` 与 `ab_v9_no_switch +33.34%`，如实保留历史参考差异）；
     - **对齐 Fork-JEPA 附录 C.1 协议的探针评测（状态空间适配版）**（预测潜变量拟合 `M-ID`、`8` 点网格；实测差分拟合并迁移至预测差分评分 `M-ID-DELTA`、`25` 点网格；特征与目标双端标准化 + 逐维等权均值 `R²`，过滤 `std <= 5e-3` 静止/亚毫米穿透噪声通道）：
       - **`H1 M-ID-DELTA (PassivePos3) = +38.32%`**（领先最佳前瞻基线 `Fork-JEPA -1.42%` **`+39.74pp`**，`LeWM -6.95%` **`+45.27pp`**，`CF-JEPA -27.82%` **`+66.14pp`**）；
       - **`H5 M-ID-DELTA (PassivePos3) = +29.25%`**（领先最佳前瞻基线 `CF-JEPA Prosp. -5.11%` **`+34.36pp`**，`Fork-JEPA -7.48%` **`+36.73pp`**）；
       - **`H1 / H5 M-ID (PassivePos3) = +76.90% / +88.08%`**，均列四方第一；`H1 M-ID-DELTA (FullObs) = +42.77%`（领先最佳基线 `CF-JEPA +23.90%` `+18.87pp`）。
   - **如实报告消融发现**：在完全一致的 `grad_clip=2.0` 与同批序（`batch_sha256`、`tf_sha256` 严格一致）下，移除 `switch_msg` 的 **`ab_v9_no_switch`**（1.607M 参数）在被动物体指标上略高于主模型（**H1 `PosEff +50.87% / PosDisp +65.32%`**、**H5 `PosEff +33.34% / PosDisp +56.98%`**、**H1/H5 `M-ID-Δ(Passive) +40.00% / +30.23%`**），而移除接触图的 **`ab_v9_no_graph`** H1 被动 `PosEff` 断崖跌至 **`-0.24%`**（较主模型骤降 **`49.94pp`**）。
4. **全量 2,048/2,048 根因果审计与无监督接触发现**：
   - 将训练后主模型的接触图门置零后，H1 被动 `PosEff R²` 从 **`+49.70% → -0.24%`**，H5 从 **`+30.36% → -0.35%`**，全 18 维被动反事实分支差最大值为 **`0.0`**；
   - 在**训练期 0 接触标签**前提下，学习得到的有向接触门在 8 域无向官方仿真接触代理（PushT 严格剔除墙体碰撞）上达到 **H1 `Edge AUROC = 0.9255`, `Edge AP = 0.7429`**（`OGB-Double 0.9890`、`OGB-Single 0.9734`）。

![Stage 63 Phase 1 4-Panel Summary](assets/63-whatif-v9-official-4way.png)

---

## 二、洁净三支柱方法与 CUDA Graph 加速（论文主线）

Stage 63 彻底剥离历史版本中的 `delta_msg` 与开环加性旁路 `NeuralExo`，仅保留三大有向因果反事实核心机制（源码见 [whatif_v9_s63.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage63/whatif_v9_s63.py)）：

### 1. 支柱一：闭环物理溯因（Closed-Loop Physical Abduction）
给定 3 帧历史观测窗口 `H_t = (x_{t-2:t}, p_{t-2:t}, a_{t-2:t-1})`（基于完整原生观测的实体位姿+本体关节表示，不含外部静态任务目标），溯因编码器在分叉根节点仅执行**一次**前向推理，输出三类严格位于结构方程内部的外生隐变量：`z_kin`（仅输入运动学子图 `M_kin`）、`z_con`（仅输入接触子图 `M_contact`）、`prior_g`（调制接触门先验对数几率）。模型中不存在任何绕过结构方程的开环加性残差旁路。

### 2. 支柱二：分层不相交纯图与原生有向动态拓扑（Hierarchical Disjoint Pure-Graph + Native Directed Dynamic Topology）
节点集合划分为四类物理角色：`{PROPRIO (本体关节槽), EE (机器人末端), OBJ (被动物体), STATIC (静态桌面/边界)}`。每个 5 子步宏动作块内部以 `dt = 1/5` 显式推进 5 个独立原生子步，每子步严格分离两条不相交因果通路：
- **阶段 A（运动学子图 `M_kin`）**：仅包含 `PROPRIO → EE`、`EE → PROPRIO` 与 `EE → EE` 有向边（单本体槽无 `PROPRIO → PROPRIO` 自环），严格屏蔽一切指向 `OBJ` 的边（`M_kin[:, OBJ, :] = 0`）。
  - 向量更新形式：`x_act' = x_act + dt * sum_{j in N_kin(i)} g_kin(i, j) * psi_kin(h_i, h_j, a_i, z_kin)`。
- **阶段 B（扫掠线段条件 `SE(2)` 接触子图 `M_contact`）**：严格与 `M_kin` 不相交（`M_kin ∩ M_contact = 0` 且 `PROPRIO → OBJ = 0`）。基于子步始末扫掠线段（端点、中点与最近逼近点 `r_cpa`）在局部切向 `SE(2)` 坐标系下计算几何特征，经有向学习门控 `g_con(i <- j) in (0, 1)` 产生冲量更新（`dp, dtheta, dv, dw`），再旋回世界坐标系更新被动物体与末端反作用：
  - 向量更新形式：`Delta x_con(i) = dt * sum_{j in N_con(i)} g_con(i <- j) * R_se2(i, j) * psi_con(f_geo(i, j), h_i, h_j, z_con)`。

### 3. 支柱三：单根多分支反事实推演与训练稳定性
- 同一历史根仅溯因一次（共享 `(z_kin, z_con, prior_g)`），并行推演 `K=3` 条反事实动作分支（块 1 分叉、块 2..5 共享相同后续动作），联合优化事实状态误差与**配对分支反事实差分损失**。
- 全部三个 `WhatIf-v9` 变体统一采用 `grad_clip=2.0` 与非有限梯度跳过保护，且经 SHA-256 审计确认批序与多起点采样序列 100% 相同（`all3_batch_sha256_exact_match = true`, `all3_tf_sha256_exact_match = true`）。

### 4. CUDA Graph 训练与推理加速实测（`NVIDIA L40S`）
源码见 [whatif_v9_s63.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage63/whatif_v9_s63.py)（`CUDAGraphTrainerV9`）与 [fast_cuda_graph_v9_s63.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage63/fast_cuda_graph_v9_s63.py)（`FastSparseWhatIfV9`），实测源自 [verification_stage63.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage63/verification_stage63.json)：

| 引擎 | 对比基准 | 优化前耗时 | CUDA Graph 耗时 | 实测加速比 | FP32 数值最大偏差（标注参照基准） |
|---|---|---:|---:|---:|---|
| **训练 `CUDAGraphTrainerV9`** | Eager BF16 微步 (`B=64×K3×H5+2TF`) | `5,101.4 ms` | **`550.2 ms`** | **`9.27×`** | 相对 Eager：Loss `0.0e+00` / Grad `0.0e+00` |
| **推理 `FastSparseWhatIfV9`** | Dense BF16 规划 (`10×300×H5`) | `8,601.5 ms` | **`1,047.8 ms`** | **`8.21×`** | 相对 Dense：Pose `4.77e-7` / Proprio `1.19e-7` |
| **推理（相对 Sparse Eager）** | Sparse Eager BF16 (`10×300×H5`) | `9,627.7 ms` | **`1,047.8 ms`** | **`9.19×`** | （Sparse Eager 与 CG 相对 Dense 均为 `4.77e-7 / 1.19e-7`） |

> **工程加固**：`FastSparseWhatIfV9` 捕获 CUDA Graph 时显式关闭 autocast 权重缓存（`cache_enabled=False`），防止外层 autocast 退出后释放临时 BF16 权重缓存造成捕获图持有悬空指针；已通过 10/10 轮 `torch.cuda.empty_cache()` 压测。

---

## 三、官方 8 域数据集与三基线论文对齐说明

### 1. 官方 8 域 `8,192 / 256 / 256` 三分支分叉数据审计
全部 8 域统一采用 `8,192 / 256 / 256`、`K=3` 分支、块 1 分叉 + 块 2..5 共享逐字节一致后续动作（`H=5`, `frameskip=5`），详见 [dataset_audit_s63.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage63/dataset_audit_s63.json)（`all_invariants_pass = true`）：

| 领域 | 官方数据源 | Train / Val / Test 根数 | Train / Val / Test 独立轨迹数 | 跨划分重叠 | 后续 4 块共享最大误差 | 测试集 H1 接触率 |
|---|---|---:|---:|---:|---:|---:|
| `fetch_push` | 官方 `FetchPushDense-v4` 仿真器 | 8192 / 256 / 256 | 2572 / 92 / 92 | 0 | `0.0` | 33.5% |
| `fetch_slide` | 官方 `FetchSlideDense-v4` 仿真器 | 8192 / 256 / 256 | 2572 / 92 / 92 | 0 | `0.0` | 9.8% |
| `ogbench_single` | 官方 `cube-single-play-v0.npz` (+`-val`) | 8192 / 256 / 256 | 1000 / 50 / 50 | 0 | `0.0` | 47.8% |
| `ogbench_double` | 官方 `cube-double-play-v0.npz` (+`-val`) | 8192 / 256 / 256 | 1000 / 50 / 50 | 0 | `0.0` | 59.5% |
| `pusht` | 官方 Diffusion Policy `pusht_cchi_v7_replay.zarr` | 8192 / 256 / 256 | 180 / 13 / 13 | 0 | `0.0` | 69.0% (无墙体) |
| `cw_pushing` | 官方 `CausalWorld(skip_frame=10)` | 8192 / 256 / 256 | 1292 / 52 / 52 | 0 | `0.0` | 34.1% |
| `cw_picking` | 官方 `CausalWorld(skip_frame=10)` | 8192 / 256 / 256 | 1292 / 52 / 52 | 0 | `0.0` | 26.3% |
| `cw_stacking2` | 官方 `CausalWorld(skip_frame=10)` | 8192 / 256 / 256 | 1292 / 52 / 52 | 0 | `0.0` | 31.8% |

> **数据采集细节与透明披露**：
> 1. **OGBench `cfrc_ext` 预热**：通过 `idx-1` 单步物理预热将 `gripper_contact` 误差从 `0.9561` 降至 `0.0000`（`idx=100/200`）与 `6.45e-4`（`idx=50`），并重置 `TimeLimit` 且为 `-val.npz` 添加 `ep_seed_base=100000` 消除轨迹 ID 碰撞。
> 2. **PushT 接触定义与轨迹初始化说明**：PushT 接触钩子仅统计 `agent <-> block` 碰撞（剔除墙体）。另经只读 Codex 核查发现：采集原始 `pusht_train.pt` 时每个 worker 仅在循环外调用一次 `env.reset(seed=0)`，使每个 worker 的第 2+ 条训练轨迹在首帧带有前一条轨迹的 Pymunk 速度残留（对已采集的 `val`/`test` 无影响，因其 13 条轨迹分配至 13 个独立 worker `min(workers, 13)` 各自独立重置，与缓存对齐 `p95 = 0.042 / 0.075 px`；训练集中每个分叉根的三条分支仍在同一活体物理状态下严格自洽且四方模型共享完全相同的训练集，跨划分重叠严格为 `0`）。该初始化缺陷已在 [collect_official_s63.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage63/collect_official_s63.py#L252-L255) 修复（将 `env.reset(seed=0)` 移入轨迹循环内）。

### 2. 三大基线论文对齐与公平性边界（源码：[baselines_s63.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage63/baselines_s63.py)）
四大家族全部采用**完全一致的 `64,000` 根/域训练曝光量（`4,000` 步 × `16/域`）**与验证集选模（注：基线对齐调试期间查看过测试诊断，但全部模型主干从未以测试集梯度训练）：
- **`Fork-JEPA`（13.56M 参数）**：对齐原文 Alg. S2 损失与梯度流（仅 `dh` detach；行为预测与反向头保留梯度），多域训练时将单域切片 `N=16` 的 SIGReg 外层权重按 `128/16 = 8` 恢复至论文 `B=128` 尺度（注：分域 16 样本独立计算统计量再均值，与单次 128 样本批统计量并非数学完全等价）。物理读出采用仅在训练集（实测 + 单步预测隐表征）拟合的冻结 `RidgeCV`（主干漂移 `0.0`）。
- **`LeWM`（13.06M 参数）**：对应固定上游 `le-wm@8edfeb33` 自回归 AdaLN-Zero Transformer + SIGReg，采用同款 `128/16` SIGReg 缩放与训练集冻结 `RidgeCV` 物理读出（主干漂移 `0.0`），事实分支训练。
- **`CF-JEPA`（12.95M 参数）**：独立论文对齐状态版（`width=1024, depth=2, heads=4, MLP=1, wd=0.3`，冻结标准化状态编码，仅事实分支训练），评测严格区分 `Prospective`（前瞻一步残差）与 `Eq.6 Hindsight*`（使用同根事实分支未来观测 `y_{t+1}`，不计入前瞻排名）。
- **观测权限与接口边界**：三基线均采用状态编码器接入完整原生状态向量 `obs_hist`（不含视觉大编码器，不宣称复现图像版论文榜单分数）；`WhatIf-v9` 使用无损实体+本体图表示，**不含** Fetch/OGB/CW `obs_hist` 中的静态外部目标字段（因此基线在 `obs_hist` 中可见静态目标维而 `WhatIf` 不可见）。
- **Fork-JEPA 附录 C.1 探针状态空间对齐实现**：`M-ID` 使用**预测潜变量**拟合 `RidgeCV(alphas=logspace(-4, 3, 8))`；`M-ID-DELTA` 使用**实测差分**拟合 `RidgeCV(alphas=logspace(-6, 6, 25))` 并零样本迁移至**预测差分**评分；特征与目标均按 fit 半集统计量双端标准化并计算**逐维等权均值 `R²`**（剔除 `std <= 5e-3` 的恒定通道与桌面亚毫米穿透噪声）；按轨迹 ID 划分无重叠拟合/评测子集（8 域 H1 合计 `1010 / 1038` 根，其中 PushT `111 / 145` 根；PushT `FullObs` 采用 5 维官方 `PushTEnv` 观测，不含论文 7 维中的速度项）。

---

## 四、四方同协议核心实验结果（冻结测试集：8 域 × 256 根 = 2,048 根）

全部数值均直接取自严格 RFC-8259 JSON 文件 [summary_stage63.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage63/summary_stage63.json) 与 [eval_all_s63.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage63/eval_all_s63.json)。

### 1. 主表一：8 域总体均值对比（物理状态分解 `R²` + 对齐 Fork-JEPA 附录 C.1 `M-ID / M-ID-DELTA`）

| 模型（参数量） | H1 被动 `PosEff R²` | H1 被动 `PosDisp R²` | H5 被动 `PosEff R²` | H5 被动 `PosDisp R²` | H1 全部 `PosEff / Disp` | H1 `Rob Eff` | H1/H5 `M-ID` (Passive) | H1 `M-ID-Δ` (FullObs) | H1 `M-ID-Δ` (Passive) | H5 `M-ID-Δ` (Passive) | `MP5 / CW3` H1 被动 `PosEff` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`WhatIf-v9 (3-Pillar Main)`** (1.62M) | **+49.70%** | **+64.08%** | **+30.36%** | **+54.68%** | **+87.27% / +88.21%** | **+90.59%** | **+76.90% / +88.08%** | **+42.77%** | **+38.32%** | **+29.25%** | **+69.82% / +16.17%** |
| `Ab: No-SwitchMsg` (1.61M) | **+50.87%** | **+65.32%** | **+33.34%** | **+56.98%** | +87.26% / +88.75% | +90.42% | +74.24% / **+89.62%** | **+46.74%** | **+40.00%** | **+30.23%** | +71.61% / +16.31% |
| `Ab: No-Graph (0-Shortcut)` (0.91M) | -0.24% | +34.18% | -0.35% | +28.80% | +74.75% / +79.85% | +91.05% | +75.70% / +72.44% | +46.27% | -0.94% | -2.40% | -0.30% / -0.13% |
| `Fork-JEPA (Alg. S2)` (13.56M) | -54.80% | -386.10% | -7.07% | -91.66% | +45.13% / -23.59% | +62.12% | +46.71% / +49.42% | +12.55% | -1.42% | -7.48% | -37.17% / -84.19% |
| `LeWM (le-wm@8edfeb33)` (13.06M) | -152.33% | -336.78% | -7.82% | -96.28% | +53.02% / +9.55% | +71.05% | +31.67% / +50.34% | +19.90% | -6.95% | -9.79% | -36.72% / -345.01% |
| `CF-JEPA (Prospective)` (12.95M) | -28.56% | +12.71% | -7.77% | +24.84% | +63.28% / +66.20% | +77.34% | +75.24% / +82.84% | +23.90% | -27.82% | -5.11% | -45.71% / +0.02% |
| `CF-JEPA (Eq.6 Hindsight*)` (12.95M) | -28.56% | +26.59% | -6.75% | +28.17% | +63.28% / +66.16% | +77.34% | +68.32% / +71.32% | +23.90% | -27.82% | -5.58% | -45.71% / +0.02% |

> **注（`FullObs M-ID` 透明说明）**：在含静态外部任务目标字段的 `H1 M-ID (FullObs)` 上，可见完整 `obs_hist` 的 `CF-JEPA (Prospective / Eq.6)` 分别为 `+63.59% / +59.66%`，高于不输入静态外部目标的 `WhatIf-v9 Main (+47.48%)`、`Ab: No-Switch (+46.86%)`、`LeWM (+34.48%)` 与 `Fork-JEPA (+18.45%)`；一旦聚焦纯粹的被动物体位置 `H1/H5 M-ID (PassivePos3)` 或全部观测的动作增量 `H1 M-ID-DELTA (FullObs)`（静态目标相减自动抵消），**`WhatIf-v9` 全面位列四方第一**。

**核心机理分析**：
- **`CF-JEPA` 线性残差遇接触切换崩塌**：即使使用神谕事后残差（Eq.6），同根两条动作分支相减时加性残差 `u_t` 严格抵消（`H1 PosEff = -28.56%` 恒不变，`H1 M-ID-Δ(Passive) = -27.82%`），在强接触切换域（`FetchSlide -293.52%`, `PushT -12.05%`）严重失效。
- **`Fork-JEPA` 与 `LeWM` 在多体操控中出现显著串扰**：在 H1 被动 `M-ID-Δ(Passive)` 上，`Fork-JEPA (-1.42%)` 优于 `LeWM (-6.95%)` 与 `CF-JEPA (-27.82%)`（H5 被动 `M-ID-Δ` 最佳前瞻基线为 `CF-JEPA Prosp. -5.11%`），但在域内双物体基准 `OGB-Double` 上，无图分叉的 `Fork-JEPA` 与 `LeWM` 的 H1 `PosEff R²` 均跌至负值（`-43.46% / -54.17%`）。
- **`WhatIf-v9` 大幅领先**：仅用 `1.62M` 参数，在 **H1 被动 `PosEff R²` 领先最佳前瞻基线 `+78.26pp`**，在 **H1 `M-ID-Δ (Passive)` 领先最佳前瞻基线 `Fork-JEPA` `+39.74pp`**，在 **H5 `M-ID-Δ (Passive)` 领先最佳前瞻基线 `CF-JEPA Prosp.` `+34.36pp`**（领先 `Fork-JEPA` `+36.73pp`）。

### 2. 主表二：逐域 8 基准明细（`WhatIf-v9 Main` vs `Ab: No-Switch` vs 三大前瞻基线）

| 领域 | `WhatIf-v9 Main` H1 PE / PD (H5 PE / PD) | `WhatIf-v9 Main` H1 `eRMSE` / `gtE` / `prE` | `Ab: No-Switch` H1 PE / PD | `Fork-JEPA` H1 PE / `dObj1` | `LeWM` H1 PE / `dObj1` | `CF-JEPA (Prosp.)` H1 PE / `dObj1` | `WhatIf-v9 Main` H1 / H5 `M-ID-Δ(Obj)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fetch_push` | **+68.68% / +83.54%** (+32.80% / +62.97%) | 0.0973 / 0.1741 / 0.1506 | +70.88% / +90.32% | +16.67% / +29.94% | +16.11% / +27.33% | +9.02% / -65.64% | **+44.78% / +31.87%** |
| `fetch_slide` | **+57.08% / +91.88%** (+33.10% / +84.30%) | 0.0569 / 0.0870 / 0.0849 | +61.67% / +90.88% | -190.75% / -1.67% | -192.38% / -24.49% | -293.52% / -211.27% | **+6.21% / +28.27%** |
| `ogbench_single` | **+88.92% / +91.72%** (+74.61% / +94.37%) | 0.1553 / 0.4677 / 0.4364 | +88.39% / +91.74% | +13.39% / +32.03% | +31.69% / +25.16% | +37.74% / +48.83% | **+87.36% / +75.68%** |
| `ogbench_double` | **+89.19% / +91.71%** (+62.39% / +91.79%) | 0.0977 / 0.2976 / 0.2830 | +88.89% / +91.90% | -43.46% / -20.57% | -54.17% / +2.78% | +30.23% / +26.76% | **+86.08% / +61.48%** |
| `pusht` | **+45.24% / +55.67%** (+25.10% / +52.96%) | 0.2563 / 0.3464 / 0.2916 | +48.23% / +60.04% | +18.31% / -5.36% | +15.14% / -1.56% | -12.05% / -14.62% | **+47.56% / +29.92%** |
| `cw_pushing` | **+11.87% / +34.45%** (+2.80% / +18.63%) | 0.1902 / 0.2026 / 0.0848 | +9.20% / +32.70% | -74.04% / -21.07% | -388.31% / -36.93% | +0.15% / +2.97% | **+18.52% / +2.09%** |
| `cw_picking` | **+20.23% / +30.18%** (+7.37% / +17.06%) | 0.2252 / 0.2525 / 0.1118 | +21.29% / +31.20% | -28.36% / -16.93% | -202.47% / -28.42% | +1.85% / -0.71% | **+7.24% / -0.97%** |
| `cw_stacking2` | **+16.40% / +33.52%** (+4.68% / +15.35%) | 0.1728 / 0.1891 / 0.0678 | +18.44% / +33.79% | -150.18% / -7.73% | -444.27% / -19.48% | -1.95% / -8.89% | **+8.81% / +5.68%** |

> **关键观察**：在域内双体操控基准 **`ogbench_double`** 上，`WhatIf-v9` 从单物体（`88.92%`）扩展至双物体（**`89.19%`**）几乎零衰减，而无图 `Fork-JEPA` 与 `LeWM` 分别跌至 `-43.46%` 与 `-54.17%`（`M-ID-Δ(Obj)` 分别为 `-20.57%` 与 `+2.78%` vs `WhatIf-v9 +86.08%`）。

### 3. 辅表三：旋转（Rot6，8 域）、线速度（Vel3，5 有效域）与本体关节（Proprio，7 有效域）反事实效应 `R²`

| 模型 | H1 `Passive RotEff` (8 域) | H1 `Passive VelEff` (5 域) | H1 `Proprio Eff` (7 域) | H5 `Passive RotEff` (8 域) | H5 `Passive VelEff` (5 域) | H5 `Proprio Eff` (7 域) |
|---|---:|---:|---:|---:|---:|---:|
| **`WhatIf-v9 Main`** | **+9.55%** | **+19.45%** | **+82.62%** | **+3.91%** | -1.12% | **+47.95%** |
| `Ab: No-SwitchMsg` | **+12.46%** | **+21.25%** | **+83.12%** | **+6.11%** | -1.33% | **+48.42%** |
| `Ab: No-Graph` | -0.15% | -0.08% | +81.69% | -0.11% | -0.01% | +48.64% |
| `Fork-JEPA (Alg. S2)` | -214.16% | -4.33% | +23.53% | -50.11% | -23.44% | +10.08% |
| `LeWM (le-wm@8edfeb33)` | -152.93% | -17.88% | +39.66% | -25.32% | -28.09% | +10.70% |
| `CF-JEPA (Prospective)` | -39.60% | -4.65% | +63.60% | -21.55% | -28.80% | +18.37% |

> 有效域数说明：OGB-Single/Double 与 PushT 官方观测不含被动物体线速度，故 `Passive VelEff` 统计 5 个有效域（Fetch×2 + CW×3）；PushT 不含关节本体通道，故 `Proprio Eff` 统计 7 个有效域（非 PushT 7 域）。

---

## 五、全量权重因果审计与无监督接触发现（2,048 / 2,048 测试根）

以下结果严格区分**有向因果干预证据**、**运动代理分组**与**无向官方仿真接触代理**（数据见 [trained_weight_audit_s63.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage63/trained_weight_audit_s63.json)）：

1. **有向因果干预验证（Directed Causal Intervention）**：
   - **接触门置零钩子（2,048/2,048 全量测试根，全 `H=5`，全 18D）**：将 `M_contact` 门控置 `0` 后，H1 被动 `PosEff R²` 从 **`+49.70% → -0.24%`**，H5 从 **`+30.36% → -0.35%`**，全 18 维被动反事实分支差最大值严格为 **`0.0`**。
   - **本体 Slot-6 干预（7 个本体域 × 256 根）**：扰动本体槽显著改变末端与本体预测（如 `ogbench_single` 末端变化 `0.190`、本体变化 `0.741`，再经 `EE → OBJ` 间接改变物体 `0.418`），同时 `ep_pro_to_obj_max = 0.0`。
2. **无监督仿真接触代理与运动代理分组（训练期 0 接触标签）**：
   - **无向官方仿真接触代理（H1 / H5 8 域均值）**：H1 **`Edge AUROC = 0.9255`, `Edge AP = 0.7429`**, `Obj AUROC = 0.9032`, `Obj AP = 0.7843`；H5 **`Edge AUROC = 0.8952`, `Edge AP = 0.5099`**。
   - **逐域 H1 `Edge AUROC / AP`**：`ogbench_double` **`0.9890 / 0.9712`**、`ogbench_single` **`0.9734 / 0.9637`**、`cw_stacking2` **`0.9414 / 0.5217`**、`cw_picking` **`0.9181 / 0.5892`**、`fetch_push` **`0.9086 / 0.8098`**、`fetch_slide` **`0.9054 / 0.6103`**、`cw_pushing` **`0.8974 / 0.5453`**、`pusht`（无墙体）**`0.8705 / 0.9320`**。
   - **物体运动代理分组（按真实物体位移 `> 0.02` vs `<= 0.02` 划分，非真实接触标签）**：H1 物体显著运动组平均 `EE → OBJ` 门概率 **`0.255`** vs 静止/微动组 **`0.033`**（`7.7×` 区分度，`motion_proxy AUROC = 0.8598`）。
3. **训练后条件 `SE(2)` 诊断**：16 根/域零动作与屏蔽部分 `M_kin` 头的诊断条件下，8 域最大物体位置误差 `2.86e-3`（Fetch / PushT / CW 均 `< 2e-6`，`OGB-Single 2.86e-3`；初始化严格门控误差为位置 `1.21e-7`、Rot6 `2.98e-7`）。

---

## 六、诚实局限与 Phase 2（Stage 64）衔接

1. **三支柱内部消融透明说明**：`ab_v9_no_switch` 在被动物体位移/效应 `R²` 与 `M-ID-Δ(Passive)` 上略高于含 `switch_msg` 的 `whatif_v9_main`（H1 `PosEff +50.87%` vs `+49.70%`；H5 `+33.34%` vs `+30.36%`；H1 `M-ID-Δ +40.00%` vs `+38.32%`），而 `whatif_v9_main` 在 H1 `M-ID (Passive)`（`+76.90%` vs `+74.24%`）与 H1 `M-ID (FullObs)`（`+47.48%` vs `+46.86%`）略占优。这说明在 8,192 根大数据下，`switch_msg` 并非决定性增益项，论文主线应聚焦**闭环物理溯因 + 分层不相交纯图与动态有向接触门**。
2. **CausalWorld 3 域多指高频碰撞欠预测**：`CW3` H1 `PosEff R²` 均值 `+16.17%`（`Pred RMS 0.068–0.112` 仍低于 `GT RMS 0.189–0.253`），虽 3/3 全正且远超三基线，但明显低于 `MP5 (+69.82%)`。
3. **Phase 2（Stage 64）衔接**：本阶段定稿的 `whatif_v9_main` 权重已投入 Stage 64 全三协议反事实决策评测（Protocol 1 Fork-JEPA 25 步短视界子目标、Protocol 2 CF-JEPA 单步/同事件倒带/3 步重规划、Protocol 3 `Block-CF-CAPPO` 官方原生任务成功率），将在 Phase 2 完整收尾并经只读 Codex 复核后独立交付。
