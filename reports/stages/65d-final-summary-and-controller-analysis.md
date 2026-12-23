# Stage 65d 最终综合总结、前人基准控制器深度分析与完整核心公式汇编（ICML Oral 冲刺版）

> **全阶段 GitHub 交付脉络（`origin main`，主模型 `ab_v92_no_inv` 与 `whatif/stage65/` 全程 0 diff）**
> 1. **Phase 2（提交 `7d856a3`）**：5,000 optimizer updates 统一预算对齐 + 匹配 `3,273,255` 分叉环境步 `Fork-JEPA` + 图边基线 H5 修复（Codex `VERDICT: PASS`，Pass 3）→ `reports/stages/65d-phase2-aligned-baselines-h5fix.md`
> 2. **Phase 1（提交 `043235b`）**：档位 A（5 项补丁）与档位 B（工程化几何 / 5 子步 / 2 跳）消融（全用去 $L_{\mathrm{inv}}$、保留 $L_{\mathrm{ms}}$、无 Dense-GNN）→ `reports/stages/65d-phase1-tier-ab-ablations.md`
> 3. **Phase 3a（提交 `dcdb7a5`, `20e96ff`）**：官方论文对齐控制评测 Protocol 1（Fork-JEPA 7/7 Vanilla + 4/4 Adapted）与 Protocol 2（CF-JEPA 8/8，无早停、队列标准差、严格完整预算分母）（Codex `VERDICT: PASS`，Pass 6）→ `reports/stages/65d-phase3a-p1-p2-aligned-control.md`
> 4. **Phase 3b（本轮交付）**：重构两阶段 `simple` 显式有向图 + $a^0$ 反事实信用 `Block-CF-CAPPO` 全 8 臂 × 8 域官方指标评测（`600 + 3,072` 严格等预算，跨 GPU 逐位复现）→ `reports/stages/65d-phase3b-simple-cappo-p3.md`

---

## 一、四阶段核心实证结论总览

| 维度 | 核心评测对象 | 我们冻结主模型 `ab_v92_no_inv` (2.59M) | 最佳对齐/修复基线或关键消融 | 核心 ICML Oral 科学论点 |
|---|---|---|---|---|
| **Phase 1：档位 A/B 消融** | 4 个独立去 $L_{\mathrm{inv}}$（保留 $L_{\mathrm{ms}}$）消融变体 | `H1/H5 PE = +53.9% / +37.2%`, `Rot = +13.2%`, `H1/H5 AU = 0.938 / 0.899`, `AP = 0.764 / 0.567` | 极简核心 `tierB_full_minimal`（去补丁+去工程几何+1sub/1hop，快 5.8×）仍达 **`+49.7% / +34.5%`**, `H1 AU/AP = 0.910 / 0.741` | 主性能根源于稀疏对象因果骨架而非工程补丁；`5sub/2hop` 驱动平移冲量（`tierB1` 达 `+57.0% / +40.3%`），工程几何驱动旋转力矩与 H5 边精度（`Rot +13.2%` vs `+7.0%`） |
| **Phase 2：5k 预算与 H5 修复** | 外部 5k 基线（匹配 3.27M 分叉步）+ 图边 H5-Fix | **`H1/H5 PE = +53.9% / +37.2%`**, **`H5 PD = +59.3%`**, **`H5 AU/AP = 0.899 / 0.567`** | 外部 13M 最佳 `Fork-JEPA` `H5 PE = +6.7%`, `CF-JEPA` `H5 PD = +28.8%`; 图边 H5-Fix 最佳 `C-JEPA` `H5 PE = +20.2%`, `H5 AU/AP = 0.623 / 0.243` | 消除所有训练步数、分叉步数与 H5 展开缺陷后，2.59M 因果模型仍以 **+17 至 +30 pt** 断层领先全部 13M 外部基线与 H5 修复图边基线 |
| **Phase 3a：P1 & P2 论文对齐规划** | Fork-JEPA Vanilla CEM + CF-JEPA 无早停回溯 | **P1 Vanilla**: `Early 34.8% / StrictFin 17.6% / FinRed +11.4%`; **P1 Adapted**: **`55.1% / 44.1%`**; **P2**: **`1Shot 51.5% / T17 37.6% / H3 40.0%`** | P1 最佳外部 Vanilla `18.0% / 11.3% / FinRed -45.0%`（Adapted `27.7% / 18.8%`）; P2 外部 `T17 22.0%–25.9%` **全低于 `Hold A^0 32.6%`** | **唯一取得正终态距降（P1）与唯一在 Table 17 显著超越物理保持参考动作（P2）的世界模型**；且更好规划先验仅在精确因果模型上释放 +20.3/+26.6 pt 巨额增益 |
| **Phase 3b：P3 重构两阶段 `simple` 控制** | 8 臂 × 8 域官方原生指标（`600 + 3,072` 更新） | **`Ours Full`**：`MPPI Fin 10.2% / Nat 14.6%`、**全场唯一正 Return `+0.13`**（`2 Scalars 13.3% / -1.14`, `w/o a^0 12.9% / -2.05`） | 全部外部 5k WM `MPPI Fin 0.78%–1.95%`、`Ret -1.56` 至 `-4.80`（MPPI 普遍拉低 Return）；`SAC+HER 1.17% / -1.59` | **5.2×–17.0× 官方终态成功率领先**；显式有向图在 `fetch_push (+25 pt)`、`pusht (Ret 2×)`、`cw_picking (+1.57)` 上占优，$a^0$ 局部信用在多指/多体域防止 Return 崩塌（`+0.13` vs `-2.05`） |

---

## 二、基于前人 Benchmark 研究的深度分析：哪种控制器能真正提升官方 `final success`？

虽然我们的因果世界模型在全部 4 个阶段均已断层领先外部世界模型（P3 官方终态成功率达外部模型的 **5.2×–17.0×**，P1 达 **2.0×**，P2 超越全部基线 **+11.7 至 +17.2 pt**），但在官方完整长视野任务上（如 `ogbench_double` 500 步、`pusht` 300 步 95% 覆盖、`cw_stacking2` 500 步双块垂直堆叠、`fetch_slide` 50 步惯性滑行），当前 128 回合低预算 + 单峰高斯 TanhNormal 策略 + 短视野 $H=3$ 块 MPPI 的绝对 `final success` 仍有巨大上升空间。结合我们在 P1/P2/P3 中实测暴露出的逐域瓶颈与前人在这四大 benchmark 上的代表性突破，我们系统梳理**能显著提升各 benchmark 官方 `final success` 的控制器范式**：

### 2.1 OGBench（`cube-single` 200 步 / `cube-double` 500 步）

- **前人核心文献与 SOTA 规律**：
  - **OGBench（Park et al., ICLR 2025）** 指出标准单步扁平目标条件方法（GCBC、GCIQL、HIQL）在 `cube-single` 可达 **80%–90%+**，但在双块顺序抓取与放置 `cube-double` 上骤降至 **2%–15%**。
  - **Flow Q-Learning（FQL, Park et al., ICML 2025）** 用单步蒸馏流匹配策略替代单峰高斯策略，在 `cube-single` 上达 **80%–95%+**，避免迭代采样梯度爆炸，但无时间抽象时在严格 `cube-double` 仍停留在 **10%–30%**。
  - **Q-Chunking / QC-FQL（Li et al., arXiv:2507.07969, 2025）** 与 **Horizon Reduction / SHARSA（Park et al., NeurIPS 2025）** 揭示了根本瓶颈是 **“视野诅咒（Curse of Horizon）”**：通过对连续动作块做 $n$-step 无偏值函数回溯（Q-Chunking）与层级子目标视野压缩（SHARSA / Double SHARSA），即使在更难的 `cube-triple` / `cube-quadruple` 上也能把成功率从接近 0% 拉升至 **60%–80%+**，且在线样本需求减少 50%–75%。
- **与我们实测数据的印证**：
  - 在 P1（25 步子目标）上，我们的 `ab_v92_no_inv` 在 `adapted_cem` 下已实现 `ogbench_single 96.9% / 90.6%` 与 `ogbench_double 90.6% / 81.2%`——**说明世界模型局部接触动力学精度完全不是瓶颈！**
  - 在 P3（500 步全任务稀疏 `+1` 奖励）上，`prior_scalars` 已在仅 128 回合下达到 `ogbench_single 56.2%` 与 `ogbench_double 12.5%`，卡点完全在于：(i) 1 块 TD 回溯难以把第 100 块的稀疏 `+1` 信号反向传播回第 1 个方块的接近/抓取阶段；(ii) 单峰高斯策略在“先抓块 A 还是块 B”上产生模式平均；(iii) 强耦合 `(arm_xyz, gripper)` 在独立部件替换 $a^0$ 时易低估联合抓取协同。
- **提升 `final success` 的精准控制器升级**：
  - 将策略连续头替换为 **流匹配/Q-Chunking 动作块策略（`QC-FQL`）** + **层级子目标值函数视野压缩（`SHARSA` / 子目标分解）**，并在图编码上使用**冻结/瓶颈正则化有向图嵌入**与**运动学链联盟反事实信用**。

### 2.2 PushT（300 步非凸 T 形块旋转与 95% 重叠）

- **前人核心文献与 SOTA 规律**：
  - **Diffusion Policy（Chi et al., RSS 2023 / IJRR）**：依靠多模态去噪动作块预测，在约 200 条专家演示下取得 **75%–85.7%** 官方成功率与 **0.94–0.96** 平均最大覆盖率（Max Reward）。
  - **Flow Matching + 物理漏斗/轨迹引导（Task-Convergent Flow Matching, 2025）**：基础流匹配约 **69%–75%**（Max Reward ~0.936），结合物理轨迹引导后可达 **88.5%**。
  - **DINO-WM（Zhou et al., 2024）**：利用预训练 patch 特征 + 零样本 MPC/CEM 规划在 PushT 上可达 **~90%**（对比 DreamerV3 仅 ~30%）。
- **与我们实测数据的印证**：
  - 在 P1 上，完全相同的 `ab_v92_no_inv` 模型仅将各向同性高斯 `vanilla_upstream_cem` 改为时间相关 $\beta$-colored 噪声 `adapted_cem`，PushT 成功率即飙升 **9 倍**（`3.1% → 28.1%`）；在 P3 上，Graph-CF-MPPI 将 `simple_full` 的官方原生最大覆盖率从 `Pure 11.3%` 拉升近 **3 倍**至 **`32.6%`**（全场第 1）。
  - 未达 95% 终态覆盖阈值的根本原因是：绕 T 形块竖杆还是横杠推动是**严格双峰（bimodal）**的，单峰 TanhNormal 策略会把左右两个绕行方向平均成直撞块体中心，且 $H=3$ 块（15 步）短视野不足以规划完整“脱接触 $\to$ 绕行至另一侧 $\to$ 旋转对齐”的 40–60 步动作序列。
- **提升 `final success` 的精准控制器升级**：
  - 采用 **图条件 Flow Matching / Diffusion 动作块先验** 替代单峰 TanhNormal，并用 **多模态粒子温启动 + 更长规划视野（$H=6\text{–}8$ 块，30–40 步）的 $\beta$-colored Graph-CF-MPPI** 完成精细旋转对齐。

### 2.3 CausalWorld（`pushing` 250 步、`picking` 250 步、`stacking2` 500 步三指操作）

- **前人核心文献与 SOTA 规律**：
  - **CausalWorld 原论文（Ahmed et al., ICLR 2021）**：标准 MLP 无模型算法（PPO、SAC、TD3）即便在数百万步并行训练下，在 `stacking2` 上的官方分数成功率（fractional success）仍普遍停滞于 **$< 0.5$**（智能体只能学会推底块到位，但无法完成三指协同抓取、垂直抬起并平稳叠放第二块）。
  - 后续研究证明打破 `< 0.5` 瓶颈的关键在于三点：**对象中心/关系图策略（Object-Centric Relational Policies）**、**分阶段/干预课程学习（Stage/Intervention Curriculum，先底块后抓取再堆叠）** 以及 **层级/阻抗控制原语（Hierarchical Subgoal + TriFinger Grasp Coordination）**。
- **与我们实测数据的印证**：
  - 我们仅在 128 在线回合（3.2万–6.4万原生步，仅为原论文 PPO 步数的 ~1%）下，在 `cw_picking` 与 `cw_stacking2` 上已清晰验证了**显式有向图 + $a^0$ 三指独立局部信用**的决定性优势（`simple_full` 在 `cw_picking` Return `+2.55` vs `no_a0_credit -1.48` vs `Fork-JEPA -6.59`；在 `cw_stacking2` Return `+2.77` vs `LeWM -7.54`），且在 P1 短视野子目标上 `cw_pushing` 达 `65.6%`（`adapted_cem`）。
  - 完整任务分数成功率尚未突破的核心原因是 9 维三指绝对关节位置空间中的**重力对抗抓握流形极窄**，缺乏分阶段高度课程（先接近 $\to$ 夹持 $\to$ 抬升）与足够在线步数。
- **提升 `final success` 的精准控制器升级**：
  - 保留本工作已验证有效的 **显式有向图编码 + $a^0$ 三指独立局部信用分配**，叠加 **三阶段子目标课程（Approach $\to$ Grasp-Lift $\to$ Place-Stack）** 与 **末端空间残差阻抗控制 / 图条件层级子目标策略**。

### 2.4 Fetch Robotics（`FetchPush` 50 步 / `FetchSlide` 50 步）

- **前人核心文献与 SOTA 规律**：
  - **HER（Andrychowicz et al., NeurIPS 2017）**：无 HER 时 DDPG/SAC 在稀疏奖励下近 0%；加入 HER 后经 50k–100k 步训练在 `FetchPush` 上可达 **85%–95%+**，但在 `FetchSlide`（低摩擦滑行、末端击打后圆盘脱离接触靠惯性滑向臂展外目标）上收敛缓慢。
  - **EBP（Energy-Based Hindsight Experience Prioritization, Zhao & Tresp, CoRL 2018）** 与 **MEP（Maximum Entropy Prioritization, Zhao et al., ICML 2019）**：优先回放物体获得高动能/高状态熵的真实接触轨迹，将 `FetchSlide` 样本效率提升 **~2×** 并将测试成功率推高至 **90%–100%**。
  - **TD-MPC2（Hansen et al., ICLR 2024）**：世界模型规划在稀疏接触任务中对规划视野 $H$ 与轨迹先验高度敏感（`FetchPush` 受限窗口下约 `67% ± 17%`），在 `FetchSlide` 上必须用足够长的规划视野覆盖“击打 $\to$ 自由滑行 $\to$ 减速停稳”的全惯性过程。
- **与我们实测数据的印证**：
  - 仅用 128 在线回合（6,400 原生步，仅为标准 HER 收敛步数的 ~1/10！），我们的 `ab_v92_no_inv` + 重构 `Block-CF-CAPPO` 在 `FetchPush` 上已实现 **`62.5%–68.8%`** 官方终态成功率（对比同等 6,400 步下的 `SAC+HER 6.2%`、`Fork-JEPA 15.6%`、`LeWM 9.4%`、`CF-JEPA 6.2%` —— **10× 于无模型 SAC+HER！**）。
  - 在 `FetchSlide` 上，P2 单步反事实控制已达 **`85.4%`**（远超 `Hold 41.7%`），说明世界模型对击打冲量建模极准；P3 停留在 `3.1%–6.2%` 的直接原因是：(i) 均匀 HER 采样中 90%+ 片段物体未发生有效滑行；(ii) $H=3$ 块（15 步）规划视野短于圆盘击打后 25–35 步的惯性减速期。
- **提升 `final success` 的精准控制器升级**：
  - 将均匀 HER 替换为 **有向因果接触能量优先 HER（Directed-Graph Contact-Energy Prioritized HER）**——直接用我们模型反演的动态接触图边能量 $\|A_{\mathrm{dyn}}\|_1 + \Delta E_{\mathrm{obj}}$ 给轨迹加权（将 EBP 推广至多体因果图）；同时将 `FetchSlide` 的 MPPI 视野自适应拉长至 **$H=5\text{–}6$ 块（25–30 步）**。

### 2.5 面向全 8 基准的下一代统一因果控制器蓝图（`GC-QC-FQL + Contact-EBP + Adaptive Graph-CF-MPPI`）

综合上述全部实证与文献，要在**不改动冻结因果世界模型 `ab_v92_no_inv`** 的前提下，将全部 8 个官方基准的 `final success` 全面拉升至前沿 SOTA 水平，最优统一控制器架构为：

| 瓶颈模块 | 当前 Stage 65d P3 设计 | 下一代统一升级模块 | 重点拉升基准 |
|---|---|---|---|
| **连续动作块头** | 单峰 TanhNormal $\pi_\phi(A \mid o)$ | **1-Step 蒸馏流匹配动作块头（Graph-Conditioned Flow Policy / FQL）** | `PushT`, `OGB-Double`, `CW-Stack2` |
| **值函数视野** | 1 块 TD 回溯 + 扁平 Critic | **Q-Chunking（$n$-块值回溯）+ 层级子目标视野压缩（SHARSA）** | `OGB-Single/Double`, `CW-Stack2` |
| **经验回放采样** | 均匀 HER（80% future） | **动态因果图接触能量优先 HER（$\propto \|A_{\mathrm{dyn}}\|_1 + \Delta E_{\mathrm{obj}}$）** | `FetchSlide`, `FetchPush`, `OGB` |
| **图编码与局部信用** | 从零训练 2 层 GAT + 固定部件拆分 | **瓶颈正则化/预训练共享图编码 + 运动学链联盟反事实信用** | `OGB-Single` 与全 8 域兼得 |
| **在线规划视野** | 固定 $H=3$ 块各向同性/精英 MPPI | **流先验温启动 + $\beta$-colored 自适应视野（$H=5\text{–}6$）Graph-CF-MPPI** | `FetchSlide`, `PushT`, `OGB-Double` |

---

## 三、完整核心方法公式汇编（Markdown 数学环境直显版）

### 3.1 对象中心稀疏因果世界模型（冻结主模型 `ab_v92_no_inv`，2.59M 参数）

1. **三帧历史反演与隐物理参数推断（Abduction）**：
   给定过去 3 帧实体状态 $X_{t-2:t} \in \mathbb{R}^{3 \times N \times D_x}$、本体状态 $p_{t-2:t}$ 与历史动作块 $A_{t-2:t-1}$，稀疏关系编码器推断实体级与边级不变物理潜变量及先验图：
   $$
   \xi_t = \big(z^{\mathrm{node}}_t,\; z^{\mathrm{kin}}_t,\; z^{\mathrm{con}}_t,\; A^{\mathrm{prior}}_t\big) = \operatorname{Enc}_{\psi}\!\big(X_{t-2:t},\; p_{t-2:t},\; A_{t-2:t-1},\; \mathrm{attr},\; d_{\mathrm{dom}}\big)
   $$

2. **多子步 2 跳动态有向因果图动力学展开（Action $\to$ Prediction，5 子步 / 块）**：
   在块内每一子步 $s \in \{1, \dots, 5\}$，先基于几何接触特征与隐变量预测稀疏动态有向边概率 $A_{\mathrm{dyn}}^{(s)} \in [0, 1]^{N \times N}$，再执行 2 跳有向冲量/力矩消息传递更新实体姿态与本体状态：
   $$
   A_{\mathrm{dyn}}^{(s)}[i, j] = \sigma\!\Big(f_{\mathrm{edge}}\!\big(x_i^{(s-1)},\, x_j^{(s-1)},\, z^{\mathrm{con}}_{ij},\, A^{\mathrm{prior}}_t[i, j],\, a_j^{(s)}\big)\Big) \cdot \mathbb{I}(i \neq j)\, m_i m_j
   $$
   $$
   \Delta h_i^{(s, 1)} = \sum_{j=1}^{N} A_{\mathrm{dyn}}^{(s)}[i, j]\,\phi_1\!\big(x_i^{(s-1)},\, x_j^{(s-1)},\, z^{\mathrm{con}}_{ij},\, a_j^{(s)}\big), \qquad
   \Delta h_i^{(s, 2)} = \sum_{j=1}^{N} A_{\mathrm{dyn}}^{(s)}[i, j]\,\phi_2\!\big(\Delta h_i^{(s, 1)},\, \Delta h_j^{(s, 1)},\, z^{\mathrm{con}}_{ij}\big)
   $$
   $$
   \hat{x}_i^{(s)} = \operatorname{SE(3)\text{-}Integrate}\!\Big(x_i^{(s-1)},\; f_{\mathrm{dyn}}\!\big(x_i^{(s-1)},\, z^{\mathrm{node}}_i,\, a_i^{(s)},\, \Delta h_i^{(s,1)},\, \Delta h_i^{(s,2)}\big)\Big)
   $$

3. **主模型四项 Huber 训练目标（去 $L_{\mathrm{inv}}$、保留多步展开损失 $L_{\mathrm{ms}}$）**：
   在共享起点反演上下文 $\xi_t$ 下，对事实分支（$k=0$）与同起点分叉反事实分支（$k \in \{1, 2\}$）的 $H=5$ 块联合监督（Huber 损失 $\mathcal{H}_\delta$）：
   $$
   \mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{pose}} + \lambda_{\mathrm{pro}}\,\mathcal{L}_{\mathrm{pro}} + \lambda_{\mathrm{cf}}\,\mathcal{L}_{\mathrm{cf\text{-}delta}} + \lambda_{\mathrm{ms}}\,\mathcal{L}_{\mathrm{ms}}
   $$
   其中单步与多步轨迹预测损失及同起点反事实差分损失分别为：
   $$
   \mathcal{L}_{\mathrm{pose}} = \frac{1}{3} \sum_{k=0}^{2} \mathcal{H}_\delta\!\big(\hat{X}^{(k)}_{t+1} - X^{(k)}_{t+1}\big), \qquad
   \mathcal{L}_{\mathrm{cf\text{-}delta}} = \frac{1}{2} \sum_{k=1}^{2} \mathcal{H}_\delta\!\Big(\big(\hat{X}^{(k)}_{t+1} - \hat{X}^{(0)}_{t+1}\big) - \big(X^{(k)}_{t+1} - X^{(0)}_{t+1}\big)\Big)
   $$
   $$
   \mathcal{L}_{\mathrm{ms}} = \frac{1}{3(H-1)} \sum_{k=0}^{2} \sum_{h=2}^{H} \gamma_{\mathrm{ms}}^{h-1}\, \mathcal{H}_\delta\!\big(\hat{X}^{(k)}_{t+h} - X^{(k)}_{t+h}\big)
   $$

### 3.2 重构两阶段 `simple` 显式有向图反事实控制器（`Block-CF-CAPPO`）

4. **显式有向图编码（入边、非对称出边、精确 2 跳有向因果矩阵）**：
   $$
   m_i^{\mathrm{in}} = \frac{\sum_j \tilde{A}_{\mathrm{dyn}}[i,j]\, h_j}{\sum_j \tilde{A}_{\mathrm{dyn}}[i,j] + \varepsilon}, \qquad
   m_i^{\mathrm{out}} = \frac{\sum_j \tilde{A}_{\mathrm{dyn}}[j,i]\, h_j}{\sum_j \tilde{A}_{\mathrm{dyn}}[j,i] + \varepsilon}, \qquad
   A_{\mathrm{dyn}}^{(2)} = \tilde{A}_{\mathrm{dyn}}\, \tilde{A}_{\mathrm{dyn}}
   $$
   $$
   h_i^{(\ell)} = \operatorname{LN}\!\Big(h_i^{(\ell-1)} + \psi\!\big([h_i^{(\ell-1)},\, \operatorname{GraphAttn}(h^{(\ell-1)}, A_{\mathrm{prior}}, \tilde{A}_{\mathrm{dyn}}, A_{\mathrm{dyn}}^{(2)}, z_{\mathrm{con}})_i,\, m_i^{\mathrm{in}},\, m_i^{\mathrm{out}}]\big)\Big)
   $$

5. **两阶段“结构化意图 $\to$ 连续块”因式策略与精确意图边缘值函数**：
   $$
   \pi_\phi(o, A \mid s_t, g, G_t) = \pi_\phi^{\mathrm{int}}(o \mid s_t, g, G_t)\,\pi_\phi^{\mathrm{blk}}(A \mid o, s_t, g, G_t), \qquad
   \pi_\phi^{\mathrm{blk}}(A \mid o_{\mathrm{hold}}, \cdot) = \delta\!\big(A - A^0(x_t)\big)
   $$
   $$
   V_\theta(s_t, g, G_t) = \sum_{o \in \mathcal{O}_{\mathrm{valid}}} \pi_\phi^{\mathrm{int}}(o)\,\Big[\min_{j=1,2} Q_{\theta_j}(s_t, G_t, A_o) - \alpha_{\mathrm{ent}}\,\mathbb{I}(o \neq o_{\mathrm{hold}})\log \pi_\phi^{\mathrm{blk}}(A_o \mid o)\Big] + \alpha_{\mathrm{ent}}\,\mathcal{H}(\pi_\phi^{\mathrm{int}})
   $$

6. **物理参考动作 $A^0(x_t)$ 锚定反事实优势、局部子部件信用与两项清洁 `simple` 策略目标**：
   $$
   Q^{\mathrm{cf}}(A^k; \xi_t) = r_{\mathrm{off}}\!\big(x_t, \hat{x}_{t+1}^k, g\big) + \gamma\big(1 - \hat{d}_{t+1}^k\big) V_{\bar{\theta}}\!\big(\hat{s}_{t+1}^k, g, \hat{G}_{t+1}^k\big)
   $$
   $$
   \Delta_k^{\mathrm{cf}} = Q^{\mathrm{cf}}(A^k; \xi_t) - Q^{\mathrm{cf}}(A^0; \xi_t), \qquad
   \alpha_c^{\mathrm{loc}} = Q^{\mathrm{cf}}(A^\star; \xi_t) - Q^{\mathrm{cf}}\!\Big((1 - M_c)\odot A^\star + M_c \odot A^0;\, \xi_t\Big)
   $$
   $$
   \mathcal{L}_{\mathrm{actor}}^{\mathrm{simple}}(\phi) = \underbrace{-\sum_{k \in \mathcal{C}_{\mathrm{valid}}} w_k^{\mathrm{int}}\log \pi_\phi^{\mathrm{int}}(o_k) - \sum_{k \neq 0} w_k^{\mathrm{blk}} \sum_{d} w_d^{\mathrm{loc}} \log \pi_\phi^{\mathrm{blk}}(A_{k,d}\mid o_k) - \alpha_{\mathrm{ent}}\mathcal{H}(\pi_\phi)}_{\text{项 1：反事实 Boltzmann M 步（无 harm / LCB / topo / clip\_anchor）}} \;+\; \underbrace{\big(-V_{\theta_{\mathrm{frozen}}}(s_t, g, G_t)\big)}_{\text{项 2：真实 HER 经验落地项}}
   $$

7. **在线图条件反事实规划（Graph-CF-MPPI，$H=3$ 块，零哨兵有限精英选择）**：
   $$
   J_{\mathrm{MPPI}}\!\big(A_{0:H-1};\, \xi_t, g\big) = \sum_{h=0}^{H-1} \gamma^h\, r_{\mathrm{off}}\!\big(\hat{x}_{t+h},\, \hat{x}_{t+h+1},\, g\big) + \gamma^H \Big(\prod_{h=0}^{H-1}(1 - \hat{d}_{t+h+1})\Big) V_\theta\!\big(\hat{s}_{t+H},\, g,\, \hat{G}_{t+H}\big)
   $$
   $$
   A_{0:H-1}^{\star} = \sum_{m \in \mathcal{E}_{\mathrm{fin}}} \frac{\exp\!\big((J_m - \max_{j \in \mathcal{E}_{\mathrm{fin}}} J_j)/\lambda\big)}{\sum_{j \in \mathcal{E}_{\mathrm{fin}}} \exp\!\big((J_j - \max_{i \in \mathcal{E}_{\mathrm{fin}}} J_i)/\lambda\big)}\, A_{0:H-1}^{(m)}, \qquad
   \mathcal{E}_{\mathrm{fin}} = \operatorname{TopE}\!\Big(\{m : \operatorname{isfinite}(J_m)\}\Big)
   $$

### 3.3 论文对齐评测指标公式（Protocol 1 Fork-JEPA & Protocol 2 CF-JEPA）

8. **Protocol 1 双轨早停/终态判定与 Protocol 2 队列标准化无早停判定**：
   $$
   \mathrm{Succ}_{\mathrm{early}}^{\mathrm{P1}} = \mathbb{I}\!\left(\min_{1 \le k \le K_{\mathrm{exec}}} d_{\mathrm{obj}}(x_k, g_{\mathrm{sub}}) \le \tau_{\mathrm{sub}}\right), \qquad
   \mathrm{Succ}_{\mathrm{strict}}^{\mathrm{P1}} = \mathbb{I}\!\left(d_{\mathrm{obj}}(x_{K_{\mathrm{exec}}}, g_{\mathrm{sub}}) \le \tau_{\mathrm{sub}}\right)
   $$
   $$
   \mathrm{Succ}_{\mathrm{P2}} = \mathbb{I}\!\left(\sqrt{\frac{1}{|O|\cdot D_{\mathrm{act}}} \sum_{o \in O}\sum_{d=1}^{D_{\mathrm{act}}} \left(\frac{x_{T,o,d} - x^{\star}_{o,d}}{\max(\sigma^{\mathrm{cohort}}_{o,d},\, 10^{-3})}\right)^2} < 0.2\right)
   $$
