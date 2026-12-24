# Stage 65f 阶段报告 #1：Q2/Q3 问题分析、统一接触 AP/AUROC 基线评测、E5 配对对比审计与历史 Claude 监督门禁记录

- **报告日期（实验快照）**：`2026-12-23`（中文改写保留原始实验快照口径与全部精确数值）
- **随机种子策略**：优先执行单种子 `6501` 验证（尚未启动 `6502/6503` 多种子复现；原 Stage 65e 队列 `PID 806280` 在 `E2_train_fork_jepa_canon_s6501` 完成后已安全暂停交接并退役）。**口径提示**：以下结果均为单种子 `6501` 实测值，未做多种子显著性检验，所有结论严格限定在已测模型配置、预算与基准范围内。
- **冻结资产完好确认**：`whatif/stage65/`、`whatif/stage65d/`、`whatif/stage65e/`、[`results/stage65/wm_s65_ab_v92_no_inv.pt`](../../results/stage65/wm_s65_ab_v92_no_inv.pt) 与 `results/stage65d/wm_s65d_tierB1_no_eng_geom_no_inv.pt` 均未改动。
- **进度状态图例**：本报告明确区分 **`【已完成】`**（截至快照时已跑完并落盘验证）、**`【部分完成 / 进行中】`**（当时仍在 GPU 上训练或评测中）与 **`【后续计划 / 建议】`**（待执行或建议性验证项）。
- **历史审核声明**：第 4.3 节记录的 Claude Code 讨论与两轮审计属于 **`2026-12-23` 历史存档**（在 Claude 退出登录前完成）；本次中文改写**未调用 Claude**，亦不代表新增任何 Claude 复核。

---

## 1. 对 Q2 与 Q3 的直接回答（基于检查点实测与原论文核查）`【已完成】`

### 1.1 Q2：LeWM、Fork-JEPA 与 CF-JEPA 的控制器是否未经训练？为何其成功率仍不低？`【已完成】`

**结论：是的——无论在三者原论文中，还是在本项目的 Protocol 1 与 Protocol 2 中，LeWM、Fork-JEPA 与 CF-JEPA 所使用的控制器均包含“零个”可学习的策略、价值或评论家（critic）参数。**

- **原论文控制器口径核查**：
  - **LeWM**（`le-wm`, Maes et al., 2026）：在隐空间执行零样本 CEM（交叉熵方法）规划（采样数 $\mathcal{N}=300$、精英数 $K=30$、迭代轮数 $I=30$），直接最小化终端隐状态距离 $\|z_H - z_g\|_2^2$。
  - **Fork-JEPA**（`fork-jepa.pdf`, Sec. 3.2）：直接在隐空间对候选动作序列做零样本 CEM 规划，不含任何学习得到的策略网络（actor）或价值网络（critic）。
  - **CF-JEPA**（`cf-jepa.pdf`, Sec. 4.3, Tables 15–17）：执行零样本 CEM 规划（$\mathcal{N}=256$、$K=32$、$I=4$），在状态/隐空间中基于 Eq. (6) 的后见之明残差轨迹进行优化，同样不含可学习策略参数。
- **物理与协议原因：为何无训练参数的 MPC/CEM 也能取得较高原始成功率？**
  1. **Protocol 1（短视野子目标到达，10 个动作块）**：目标位姿 $g_{\text{sub}}$ 较为密集，通常仅距起点 3–5 个宏观动作块，恰好落在 CEM 的直接规划视野 $H=5$ 内，不需要长视野信用分配即可通过局部前向推演找到撞击或推动方向。此外，`EarlyStop` 只要物体在执行途中任意一个动作块经过目标容差半径即判定成功，而 `StrictFin` 要求终态稳稳停在目标内，因此 `StrictFin` 能直接暴露推过头（overshoot）或滑行漂移问题。
  2. **Protocol 2（单块回溯重规划，$H=1$）**：原始成功率偏高有两个结构性原因：
     - **(i) 初始已达标样本占比高**：在 `cw_pushing`、`cw_picking`、`cw_stacking2` 等域中，清单里不少起始状态本身就已满足 $D_{\text{init}} < 0.2$（物体原本就处于目标邻域内），因此即使什么都不做的被动制动参考动作 `semantic_hold_a0` 在全样本 `1S` 上也能拿到较高分数。为此，Stage 65f 严格同时报告**全样本**与**非平凡子集**（$D_{\text{init}} \ge 0.2$，即必须真正通过物理接触把物体推入目标的困难样本）；
     - **(ii) 后见之明单步残差补偿**：CF-JEPA 的 Eq. (6) 在单步重规划时引入了事实分支的事后观测残差 $u_0 = z_{t+1}^{\text{true}}(a^{\text{fact}}) - \hat{z}_{t+1}(a^{\text{fact}})$，相当于用真实执行过一次后的“事后偏差”直接平移修正单步预测偏差，从而在 $H=1$ 上抵消了部分静态模型误差。
  3. **Protocol 3（官方长视野完整任务，10–100 个动作块）**：在之前的 Stage 65d/65e 中，所有方法（包括基线）虽然共享了同一套在线训练的控制器，但该控制器包含额外的 Actor/Critic GAT 图网络、PPO 裁剪与意图头（intent head），容易把“世界模型增益”与“复杂控制器工程增益”混淆。Stage 65f 通过一套**精简统一的 AC-MPC 控制器**（彻底移除意图头、GAT 与 PPO）并配合**跨模型冻结共享的 $(W_\psi, \pi_\phi)$** 来隔离变量：在只替换世界模型的 `frozen_wm_swap` 协议下干净地归因世界模型本身的影响，再辅以等预算在线闭环评测。

### 1.2 Q3：相比外部基线，WhatIf-B1 的训练规模是否过小或尚未收敛？`【已完成】`

**结论：并非如此——在当前 `5,000` 步设定（有效批大小 `eff_bs = 128`，共 `640k` 次根-分支更新）下，`WhatIf-B1` 已充分收敛；反而是 `5k` 步的 `CF-JEPA` 当时尚未收敛。**

- **冻结检查点验证曲线核查**（直接读取 `results/stage65d/wm_s65d_tierB1_no_eng_geom_no_inv.pt` 内的 `val_curve`，见图 2 左栏）：
  - **指标物理意义**：`Passive PosEff R²`（被动对象位置因果效应决定系数）衡量“同一起点换不同动作后，被动受推物体位置变化差分”的预测精度；它排除了物体静止不动的平庸预测，直接考验世界模型对非平滑接触冲量与摩擦响应的建模能力。
  - `H1 Passive PosEff R²`：$+36.2\%@400 \to +50.4\%@800 \to +57.7\%@2000 \to +60.8\%@3600 \to +60.3\%@4400$（最佳验证步 `best_step = 4400`），随后至第 5,000 步平稳进入平台期（$+58.6\%@5000$）。
  - `H5 Passive PosEff R²`：$+19.8\%@400 \to +37.0\%@2000 \to +41.5\%@4400$，至第 5,000 步稳定在 $+40.0\%@5000$。
  - 上述曲线表明 `WhatIf-B1` 在第 5,000 步之前已触及平台峰值，不存在明显欠训练缺口；其在冻结 8 域测试集上取得 H1/H5 `Passive PosEff R² = +57.03% / +40.25%`。
- **对比基线收敛状态**：
  - 标准版 `cf_jepa_canon` 在 `5k` 步（`eff_bs = 128`）结束时验证损失仍在单调下降，因此本项目专门启动了**单种子 `6501` 的 `20k` 步 / `eff_bs = 256`（8 倍样本预算）扩容对照实验**（截至本报告快照，其 `val_loss` 已从 $0.2867@2\text{k} \to 0.2699@4\text{k} \to 0.2550@8\text{k} \to 0.2463@14\text{k}$，当时运行至 $16\text{k}/20\text{k}$ 步；该实验的完整终态结果见[阶段报告 #2](65f-stage2-acmpc-p2-causal-proof-p1-p3-early.md)）。
  - 按论文 Algorithm S2 实现的标准版 `fork_jepa_canon`（种子 `6501`，5k 步，`eff_bs = 128`）已正常训练完成（`best_val_loss = 0.80777 @ 5000`，耗时 `wall_sec = 5993s`）。

---

## 2. Q4：跨基线与标准方法家族的统一新接触 AP/AUROC 评测 `【已完成】`

所有模型均在同一份冻结的 Stage 65 八域测试集上，通过统一接触评测脚本 [`whatif/stage65f/unified_contact_eval_s65f.py`](../../whatif/stage65f/unified_contact_eval_s65f.py)（结果落盘于 [`results/stage65f/unified_contact_eval_baselines_s65f.json`](../../results/stage65f/unified_contact_eval_baselines_s65f.json) 与 [`results/stage65f/unified_contact_eval_delta1_s65f.json`](../../results/stage65f/unified_contact_eval_delta1_s65f.json)）执行完全同口径评估：
- **边子集划分（物理含义）**：
  - 有向 `EE->OBJ`：机械臂末端（或推杆/指尖）向被动目标物体施加接触冲量的主动驱动方向；
  - 有向 `OBJ->EE`：物体向机械臂末端方向的反向边；
  - 对称 `EE<->OBJ`：取双向最大值 $\max(e_{ij}, e_{ji})$，反映末端与物体是否发生无向接触；
  - 对称 `OBJ<->OBJ`：仅在双物体域（`ogbench_double`、`cw_stacking2`）评测物体与物体之间的碰撞或堆叠支撑接触；
  - `All-Legal-Contact`：汇总所有物理上合法的候选接触边。
- **时间对齐口径**：同时汇报 `e_prob_mean`（单个动作块内 5 个物理子步的平均门控概率）与 `e_prob_max`（5 个物理子步的最大门控概率）。由于仿真器返回的块级接触真值定义为 5 个子步的逻辑“或”：

  $$c_{ij}^{\text{GT}} = \bigvee_{s=1}^{5} c_{ij,s}^{\text{sim}},$$

  物理上只要 5 个子步中有任意一刻发生碰撞即记为接触，因此 `e_prob_max` 在时间语义上与真值逻辑“或”严格对齐。
- **非图结构标准基线的评分方式**：对于没有显式图门控的世界模型，采用零参数的预测位姿邻近度打分 $-d(\hat{x}_i, \hat{x}_j)$（记为 `PredProx`，即模型预测的两实体中心越近，越可能接触），并给出两个非学习参考上/下界：`Root Pose Prox`（仅看当前时刻位姿 $x_t$ 的静态距离）与 `Oracle GT Future-Pose Prox`（直接用真实未来位姿计算距离的几何参考上限）。
- **真值边界诚实披露**：MuJoCo / PyBullet / Pymunk 仿真器提供的接触真值矩阵本质上是**无向对称的**（$c_{ij}^{\text{GT}} \equiv c_{ji}^{\text{GT}}$，对应牛顿第三定律中的成对接触事件），本身不标注因果施力方向。因此，一个将冲量门控集中在“主动施力体 $\to$ 被动物体”方向（`EE->OBJ`）的因果世界模型，自然会在 `EE->OBJ` 与 `OBJ->EE` 之间呈现显著非对称性；下表将其完整列出，不作隐藏。

![跨基线统一新接触 AP 与 AUROC 评测对比](assets/65f-fig1-unified-contact-baselines.png)

*图 1（保留英文原图）：Stage 65 冻结八域测试集上的 H1 统一新接触检测对比（种子 `6501`）。左图为 `EE->OBJ` 有向接触 AP（按 5 子步最大值对齐或非图基线的 `PredProx`），中图为 `EE->OBJ` AUROC，右图为双物体域（`ogbench_double`、`cw_stacking2`）对称 `OBJ<->OBJ` 接触 AP；黑色虚线 `Oracle GT Pose Prox` 表示使用真实未来位姿距离的几何参考线，灰色点线 `Root Pose Prox` 表示仅用当前时刻位姿距离的静态参考线。各柱依次对应 `WhatIf-B1 (soft 0.25 / hard 0.0)`、`WhatIf-v9.2 (no-inv)`、三类图边基线（`SPARTAN`、`C-JEPA`、`NCII` 的 H5-Fix 版）以及非图世界模型（`CF-JEPA 5k`、`LeWM`、`Fork-JEPA`）。*

### 表 1：H1 统一接触检测与反事实动力学审计（Stage 65 八域测试集，种子 `6501`）

| 模型名称 | H1 被动位置效应 $R^2$ | H5 被动位置效应 $R^2$ | 接触切换 $R^2$ | 接触评分方式 | `EE->OBJ` AUROC / AP（Max） | `EE->OBJ` AUROC / AP（Mean） | `OBJ->EE` AUROC / AP | 对称 `OBJ<->OBJ` AUROC / AP | 全合法接触边 AUROC / AP | 精确零边比例（Exact-0 Frac） |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| *Oracle GT 未来位姿邻近参考* | — | — | — | GT 位姿 | `0.860 / 0.738` | — | — | `0.982 / 0.827` | — | — |
| *起始根位姿邻近参考 ($x_t$)* | — | — | — | 根位姿 | `0.794 / 0.571` | — | — | `0.969 / 0.758` | — | — |
| **`b1_canon`（软门控 `0.25`）** | **`+57.03%`** | **`+40.25%`** | **`+61.80%`** | 原生门控 | **`0.908 / 0.741`** | **`0.918 / 0.772`** | `0.731 / 0.435` | **`0.974 / 0.662`** | **`0.867 / 0.635`** | `0.000` |
| **`b1_canon_hard0`（硬零门控 `0.0`）** | **`+57.03%`** | **`+40.27%`** | **`+61.73%`** | 原生门控 | **`0.908 / 0.741`** | **`0.917 / 0.772`** | `0.728 / 0.434` | `0.955 / 0.660` | **`0.866 / 0.636`** | **`0.382`** |
| `ab_v92_no_inv` | `+53.93%` | `+37.18%` | `+59.24%` | 原生门控 | `0.916 / 0.721` | `0.938 / 0.764` | `0.693 / 0.435` | `0.954 / 0.466` | `0.859 / 0.601` | `0.000` |
| `spartan_h5fix` | `+37.31%` | `+14.17%` | `+41.83%` | 原生门控 | `0.712 / 0.456` | `0.712 / 0.456` | `0.715 / 0.450` | `0.467 / 0.083` | `0.691 / 0.425` | `0.000` |
| `cjepa_h5fix` | `+34.92%` | `+20.22%` | `+41.56%` | 原生门控 | `0.731 / 0.435` | `0.731 / 0.435` | `0.510 / 0.284` | `0.631 / 0.108` | `0.651 / 0.359` | `0.000` |
| `ncii_h5fix` | `+14.15%` | `+2.65%` | `+12.05%` | 原生门控 | `0.691 / 0.454` | `0.691 / 0.454` | `0.493 / 0.281` | `0.486 / 0.081` | `0.663 / 0.438` | `0.000` |
| `cf_jepa_canon_5k_eq6` | `-20.64%` | `-4.87%` | `+9.06%` | `PredProx` | `0.825 / 0.598` | — | — | `0.980 / 0.827` | `0.830 / 0.600` | — |
| `cf_jepa_canon_5k_prosp` | `-20.64%` | `-7.48%` | `+9.06%` | `PredProx` | `0.816 / 0.585` | — | — | `0.967 / 0.692` | `0.820 / 0.586` | — |
| `lewm_canon` | `-154.20%` | `-4.64%` | `-37.89%` | `PredProx` | `0.781 / 0.523` | — | — | `0.855 / 0.317` | `0.783 / 0.515` | — |
| `fork_jepa_s65d_5k_matched` | `-55.46%` | `+5.67%` | `+4.24%` | `PredProx` | `0.726 / 0.464` | — | — | `0.691 / 0.132` | `0.721 / 0.450` | — |
| `fork_jepa_canon`（Alg. S2） | `-735.02%` | `-32.24%` | `-212.37%` | `PredProx` | `0.606 / 0.358` | — | — | `0.555 / 0.092` | `0.602 / 0.342` | — |

**表 1 核心观察（限定在当前 8 域测试集与单种子 `6501` 口径）**：
1. **硬零稀疏门控不损失动力学精度**：将软门控阈值设为 `0.0` 得到 `b1_canon_hard0`（`gate_soft = 0.0`）后，`EE->OBJ` 边中有 **`38.2%`** 变为严格精确零（物理上表示对非接触候选动作彻底阻断冲量传播），同时动力学预测无退化（`H1 PE = +57.03%`，`H5 PE = +40.27%`，同根换动作兄弟分支重连准确率 `Branch Rewire Acc = 90.6%` mean / `86.9%` max）。
2. **原生接触门控超越静态未来位姿几何参考**：在 `EE->OBJ` 接触检测上，`WhatIf-B1` 取得了高于 `Oracle GT Future-Pose Prox`（`AUROC 0.860 / AP 0.738`）的表现：`b1_canon` 与 `b1_canon_hard0` 在 Max 口径下均为 `0.908 / 0.741`，在 Mean 口径下分别为 `0.918 / 0.772` 与 `0.917 / 0.772`。在已测测试集上，这说明无监督学出的接触门控不仅仅是在复现两物体中心点的静态距离，还编码了更贴合实际碰撞与动量传递的动力学交互信号（如末端朝向物体运动还是远离物体）。
3. **与图边基线及非图世界模型的差距**：在已测配置下，三类带显式边结构的基线（`NCII`、`SPARTAN`、`C-JEPA`）在 `EE->OBJ` AP 上比 `WhatIf-B1` 低 `0.28–0.31`，在双物体 `OBJ<->OBJ` AP 上低超过 `0.55`；按原论文 Alg. S2 实现（冻结 Ridge 状态解码器）的 `fork_jepa_canon` 在状态空间反事实预测中表现崩溃（`H1 PE = -735.02%`，`PredProx EE->OBJ AP = 0.358`）。另一方面，`cf_jepa_canon_5k_eq6` 在 `OBJ<->OBJ` 邻近度上得分很高（`0.980 / 0.827`），这是因为两物体初始相对位置本身变化较小（静态 `Root Pose Prox` 已达 `0.969 / 0.758`）且 Eq. (6) 带有后见之明残差平移，但其反事实动力学 `H1 PE R²` 仍为 `-20.64%`。

---

## 3. E5 离线配对对比审计与 Q5 Exp B v2 基线（`b1_canon`）`【已完成】`

### 3.1 E5 共享反演配对对比误差审计（Stage 65 `val` 验证集）`【已完成】`

**物理与决策意义**：在基于模型的规划（MPC/CEM）中，控制器真正依赖的不是单条轨迹的绝对误差，而是**同一起点下不同候选动作之间的相对优劣排序**。对于共享同一根部反演隐状态 $(z_{\text{kin}}, z_{\text{con}})$ 的配对动作分支 $(a^{(k)}, a^{(0)})$，记各分支预测误差为 $e_k = \hat{o}_k - o_k$、$e_0 = \hat{o}_0 - o_0$，配对对比误差为 $e_\Delta = e_k - e_0$，则对比误差方差与独立单支路误差方差之和的比值定义为：

$$\rho = \frac{\mathrm{Var}(e_\Delta)}{\mathrm{Var}(e_k) + \mathrm{Var}(e_0)} = 1 - \frac{2\,\mathrm{Cov}(e_k, e_0)}{\mathrm{Var}(e_k) + \mathrm{Var}(e_0)}.$$

若 $\rho < 1$，说明两条分支存在正相关的共模偏差（$\mathrm{Cov}(e_k, e_0) > 0$），在相减对比时可以部分抵消；但真正决定动作排序质量的，是最终配对对比绝对误差 $\mathrm{RMSE}_\Delta$ 的大小（$\rho$ 低但单分支误差极大的模型，对比误差依然很大）。

![WhatIf-B1 验证集收敛曲线与 E5 配对对比审计](assets/65f-fig2-convergence-and-e5-contrast.png)

*图 2（保留英文原图）：左图展示 `WhatIf-B1`（5k 步，`eff_bs=128`）在验证集上的 H1（蓝实线）与 H5（橙虚线）`Passive PosEff R² (%)` 收敛曲线，灰色竖直点线标出最优检查点 `step 4400`，说明在 5,000 步前已进入平台期。右图展示 Stage 65 验证集上的 E5 误差审计（纵轴为标准化 H1 位置误差，越低越好）：实心柱为配对对比误差 `Paired Contrast RMSE (e_k - e_0)`，斜线柱为单分支绝对误差 `Single-Branch Abs RMSE`，柱顶括号内给出对应 $\rho$ 值。*

### 表 2：E5 共享反演配对对比误差对比（Stage 65 `val`，种子 `6501`）

| 世界模型 | 方差比 $\rho$ | 配对对比误差 $\mathrm{RMSE}_\Delta$（标准化） | 单分支绝对误差 $\mathrm{RMSE}_{\text{abs}}$（标准化） | 相对 `b1_canon` 的对比误差倍数 |
|---|---:|---:|---:|---:|
| **`b1_canon`** | `0.7289` | **`0.1429`** | **`0.1106`** | **`1.00×`** |
| `cf_jepa_canon`（5k，prosp） | `0.6211` | `0.2473` | `0.2074` | 差 `1.73×` |
| `b1_canon --force-zero-contact` | `0.6087` | `0.2560` | `0.2323` | 差 `1.79×` |
| `lewm_canon` | `0.4409` | `0.3199` | `0.3642` | 差 `2.24×` |
| `fork_jepa_canon`（Alg. S2） | `0.2613` | `0.4688` | `0.7931` | 差 `3.28×` |

**机制解读（限定在已测验证集与配置）**：在保持 `b1_canon` 其余权重完全不变的条件下，仅强制置零其接触门控（`--force-zero-contact`），配对对比误差便恶化 **`1.79×`**（`0.1429 -> 0.2560`），落入与无显式接触图的 `cf_jepa_canon`（`0.2473`）同一区间。在当前已测范围内，这一现象支持 `b1_canon` 的配对对比精度优势主要来源于其学习到的接触门控交互通路，而非仅靠高共模相关性（例如 `fork_jepa_canon` 尽管 $\rho=0.2613$ 最低，但由于单分支误差高达 `0.7931`，其配对对比误差仍是 `b1_canon` 的 `3.28×`）。

### 3.2 Q5 Exp B v2 隐藏物理参数反演基线（`b1_canon` 与去混淆同分布双生隐变量置换）`【已完成基线 / 变体训练中】`

参考历史 Claude Round 1 讨论中对传统 `no_history` 探测存在混淆因子的指出（直接删去历史会同时改变显式速度延续 `v_carry0` 并产生训练未见过的 `hist_valid = [0,0,1]` 分布外掩码），[`whatif/stage65f/eval_expB_b1_variants_s65f.py`](../../whatif/stage65f/eval_expB_b1_variants_s65f.py) 同时评测两类指标：
1. 传统无历史交互指标（$I_{\text{hist}}$）；
2. **纯隐变量同分布双生置换指标（$I_z^{\text{ID-twin}}$）**：物理上保持当前时刻的速度延续 `v_carry0`、循环初态 `h_0` 与上一动作 `a_hist_last` 严格不变，**仅**将来自同种子名义物理（ID）双生样本的隐状态 $(z_{\text{kin}}, z_{\text{con}})$ 替换进来，从而纯净检验隐状态本身是否编码了质量、摩擦等隐藏物理属性。

- **`b1_canon` 基线实测**（[`results/stage65f/expB_v2_b1_variants_s65f.json`](../../results/stage65f/expB_v2_b1_variants_s65f.json)）：在冻结物理参数变化的 OOD 测试集上，`H1 R² = +39.9%`（`RMSE = 0.1654`），`H5 R² = +21.7%`；然而去混淆探测指标为 `I_hist_gain_obj_eff = -0.0020`、`I_z_idtwin_phys_obj_eff = -0.0011`、`zswap_phys_obj_disp = -0.00015`。
- **科学诊断**：在当前已测的 Exp B v2 基准下，标准 `b1_canon`（含显式域嵌入 `dom_emb`，且训练数据内部缺乏同域物理参数随机化）主要依靠 `dom_emb` 与显式速度延续完成前向预测，其隐变量 $(z_{\text{kin}}, z_{\text{con}})$ 尚未展现显著的物理参数反演增益。这一结果确立了清晰对照基线，用于后续评估正在训练的无域嵌入与物理反演强化变体（`b1_no_dom_emb`、`b1_no_dom_emb_hdrop` 与 `b1_no_dom_emb_phys_abd`）。

---

## 4. Q6：统一 AC-MPC 控制器设计、数学诚实性校验与历史 Claude 监督门禁 `【已完成设计与验证】`

### 4.1 极简统一架构（零意图头、零 GAT、零 PPO）`【已完成】`

- **彻底移除的复杂组件**：离散意图选择头（`o_hold / o_entity`）、Actor/Critic 图注意力编码器（`DirectedGraphRelationalEncoder`）、PPO 策略裁剪、`-V` 锚定项以及 harm / LCB / topo / frontier 等人工惩罚项。
- **统一规划求解器**（[`whatif/stage65f/ac_mpc_core_s65f.py`](../../whatif/stage65f/ac_mpc_core_s65f.py) 中的 `solve_ac_mpc_s65f`）：跨 Protocol 1、Protocol 2 与 Protocol 3 共用同一核心算法，围绕物理制动参考动作 $A^0(x_t)$ 采用紧凑的 **2 节点累积 $\delta$ 编解码器**（物理上表示从“维持静止/制动”出发的平滑增量施力，避免高频抖动动作；在 8 维 CausalWorld 任务上采用“质心平移 + 径向夹持（centroid+radial-squeeze）”物理坐标系，并配备精确解析最小二乘逆映射，实测往返数值误差 $\le 7.5 \times 10^{-8}$）。

### 4.2 数学诚实性核验（显式实现并逐项验证）`【已完成】`

1. **Softmax 平移不变性抵消（绝不夸大减去基线回报的作用）**：
   对于候选集 $k \in \{1,\dots,P\}$ 中所有样本共享的常数锚点回报 $J(A^0)$，有恒等式：

   $$\mathrm{softmax}\!\left(\frac{J(A^{(k)}) - J(A^0)}{\tau}\right)_i = \frac{\exp\!\left((J(A^{(i)}) - J(A^0))/\tau\right)}{\sum_j \exp\!\left((J(A^{(j)}) - J(A^0))/\tau\right)} \equiv \mathrm{softmax}\!\left(\frac{J(A^{(k)})}{\tau}\right)_i.$$

   因此，AC-MPC 明确**不声称**“在 softmax 内部减去 $J(A^0)$ 会改变采样权重”。相反，物理锚点 $A^0(x_t)$ 与反事实反演仅通过以下 7 项均可独立开关消融的机制进入决策过程：
   - **E1（增量参数化）**：以物理制动锚点 $A^0(x_t)$ 为原点的 2 节点累积 $\delta$ 参数化（消融开关 `--no-delta-param`）。
   - **E2（池外安全锚点）**：将物理制动 $A^0(x_t)$ 与无抖动零阶保持（ZOH）上一动作 $a_{t-1}$ 放在 MPPI 精英池**外部**显式评估对比（消融开关 `--no-anchors`），避免候选锚点被随机精英平均稀释。
   - **E3（KL 支撑正则）**：对增量动作施加二次信任域惩罚 $\frac{\lambda_{\text{KL}}}{2}\|\delta\|_2^2$（开关 `--kl-lambda`），物理上抑制远离当前安全邻域的过激推挤。
   - **E4（固定预测增益安全门限）**：当最优候选动作相对最佳锚点的预测收益不大于阈值，即 $\hat{J}(\delta^\star) - \hat{J}(A^{\text{anc}}) \le \kappa_d$ 时，保守执行最佳锚点（开关 `--kappa-gate`）。**诚实声明：$\kappa_d$ 只是一个固定、未做覆盖率校准的预测增益安全过滤器，并不构成真实物理收益必为正的数学保证。**
   - **E5（共享反演配对对比减方差）**：依托同根共享隐状态抵消配对动作支路的共模建模偏差（已在第 3.1 节验证）。
   - **E6（零增量保持尾步）**：在规划末端附加零增量保持滚转尾步 $L$（开关 `--no-hold-tail`），物理上用于预判物体被撞击后的惯性滑行与减速稳态，减少推过头。
   - **E7（Protocol 2 `F1'` 缓存局部手术重试反演）**：在首次执行失败后的重试阶段，仅利用实际执行的失败轨迹更新隐物理/接触表征 $(z_{\text{kin}}, z_{\text{con}})$ 与对应模型匹配的 `prior_g`，同时严格保留回溯起点的根部运动学缓存 $(h_{\text{kin},0}, h_{\text{con},0}, v_{\text{carry},0}, a_{\text{hist,last}})$（对照模式 `--retry-mode factual / shuffled_feedback`），防止把失败后的末端速度错误混入回溯起点。

2. **有限视野势能塑形条件（Protocol 3 消除终态目标错配）**：
   在有限步数 $T$ 下，若对每步奖励加入任意势能塑形 $r'_t = r_t + \gamma \Phi(s_{t+1}) - \Phi(s_t)$，其贴现总回报会伸缩为：

   $$\sum_{t=0}^{T-1} \gamma^t r'_t = \sum_{t=0}^{T-1} \gamma^t r_t + \gamma^T \Phi(s_T) - \Phi(s_0).$$

   只要终态势能 $\Phi(s_T) \not\equiv 0$，附加项 $\gamma^T \Phi(s_T)$ 就会扭曲最优策略（例如使控制器偏好停在势能高但任务未达标的次优状态）。为此，AC-MPC 在 $J_{\text{P3}}$ 中彻底取消中间步塑形，直接优化有限视野**终态得分残差价值网络**：

   $$W_\psi(s, g, \tau) = \mathrm{clip}\!\Big(\Phi_d(s, g) + \min_{j \in \{1, 2\}} U_{\psi_j}(s, g, \tau),\; 0,\; 1\Big), \qquad W_\psi(s, g, 0) \equiv S_d(s, g).$$

   其中 $S_d(s, g)$ 为任务官方终态得分，$\tau$ 为剩余步数（$\tau=0$ 时恒等于真实终态得分，保证零终态错配）；双价值残差头取最小值以抑制高估；训练采用 $\gamma = 1$、$n = \min(3, \tau)$ 步 TD 目标，覆盖均衡的正样本（已达标 HER 回放）与负样本（解耦视野 + 跨回合/真实目标），势能 $\Phi_d(s, g) \in (0, 1]$ 严格仅依赖当前状态且无环。在离线训练片段长度 $T \le 5$ 的 `frozen_wm_swap` 模式下，所有 $\tau > 0$ 查询均截断在 $\tau_{\max} = 5$ 以避免分布外 $\tau$ 外推（长 $\tau$ 覆盖留待 `online_closed_loop` 阶段补齐）。在 PushT 上，官方主指标为整回合最大子步覆盖率，对应采用 $\max\!\big(\max_{h \le H} S_d(\hat{s}_h, g),\; W_\psi(\hat{s}_H, g, \tau_{\text{end}})\big)$ 近似。

### 4.3 历史 Claude Code 监督审计归档（`2026-12-23` 真实 `claude -p` CLI 历史记录）`【历史归档 / 已完成修复】`

> **历史记录声明**：本小节记录的讨论与两轮审计均在 `2026-12-23`（Claude 退出登录前）完成并只读归档，全部阻塞项与附条件项均在启动正式控制实验前完成代码修复与自动化验证。本次中文改写**未调用 Claude，未做新的 Claude 核查**。

- **历史 Round 1 设计讨论**（[`results/stage65f/claude_round1_design_discussion.md`](../../results/stage65f/claude_round1_design_discussion.md)，`22,534` 字节）：共同拟定 E1–E7 机制拆分、CausalWorld 质心+径向夹持坐标系、`F1'` 缓存局部手术、零错配残差价值 $W_\psi$ 及 Q5 去混淆同分布双生 $I_z$ 评测方案。
- **历史审计 Pass 1（结论：`VERDICT: FAIL`）**（[`results/stage65f/claude_acmpc_supervision_audit_pass1.md`](../../results/stage65f/claude_acmpc_supervision_audit_pass1.md)）：在任何正式控制实验运行前拦截了 **6 个 P0 级真实缺陷**：
  - `P0-1`：双物体域 Protocol 2 广播维度崩溃；
  - `P0-2`：`shuffled_feedback` 控件中无效的供体样本复用；
  - `P0-3`：Protocol 3 整型随机种子引发的 `TypeError`；
  - `P0-4`：离线价值网络退化为恒等于 `1`（`W == 1`）；
  - `P0-5`：ZOH 节点污染与绝对坐标温启动偏移；
  - `P0-6`：`--no-delta-param` 消融把物理制动锚点与全零动作混淆。
- **历史审计 Pass 2（结论：`VERDICT: PASS_WITH_CAVEATS`）**（[`results/stage65f/claude_acmpc_supervision_audit_pass2.md`](../../results/stage65f/claude_acmpc_supervision_audit_pass2.md)）：确认上述 6 项 P0 缺陷均已修复，同时提出 4 项定向整改条件（`N1` Stage 65f `recompute_prior_g` 分发路由、`N2` CausalWorld 纯 z 轴平坦块去抖动、`N3` Protocol 3 冻结模式 $\tau$ 截断、`N4` 原始绝对动作温启动与 KL 一致性）及 `N6` 文件名消歧建议。
- **Pass 2 后整改与自动化核验 `【已完成】`**：`N1–N4` 与 `N6` 已全部修复并通过自动化检查（[`results/stage65f/acmpc_verify_s65f.json`](../../results/stage65f/acmpc_verify_s65f.json)：`ALL 8 COMPREHENSIVE CHECKS PASS`，含 `b1_no_dom_emb_s65f prior_g identity == 0.0`、平坦 z 轴 CausalWorld 往返误差 `< 1e-4`、全部 4 个标准世界模型适配器通过，以及非退化 Protocol 3 价值函数检出近目标 `w_near_tau1 = 1.000` vs 远目标 `w_far_tau1 = 0.072`）；随后完成多域真实仿真冒烟验证（`ALL_LIVE_SIM_SMOKE_TESTS_PASS`：Protocol 1 `fetch_push` Early/Strict `50%/50%`、`FinRed +86.4%`，`pusht` Early/Strict `50%/50%`、`FinRed +64.3%`；Protocol 2 双物体 `ogbench_double` `1S/T16/T17 = 100%`，`cw_stacking2` `F1'` 重试 `0% -> 50%`；Protocol 3 `fetch_push` 冻结换模 `Fin = 100%`）。

---

## 5. 当时运行中的任务与后续计划（快照状态：`2026-12-23`，尚未完成）`【部分完成 / 进行中 & 后续计划】`

以下单种子 `6501` 任务截至本报告快照时正运行在健康 GPU `{0, 2, 5, 6}` 上（其中大部分已在后续[阶段报告 #2](65f-stage2-acmpc-p2-causal-proof-p1-p3-early.md)与[阶段报告 #3](65f-stage3-complete-p1-p2-p3-breakthrough-and-q1-q5-ablations.md)中陆续交付）：
- **`【进行中】` Q1 B1 架构与损失消融（GPU 0 & GPU 5）**：`b1_l4_true4loss`（训练至 `500+/5000` 步，`@400 H1_PE=+33.18%`），排队项包括 `b1_single_gru`、`b1_numerics_min`、`b1_simple_gate_noprior`。
- **`【进行中】` Q5 去域嵌入与隐藏物理反演（GPU 5 & GPU 6）**：`b1_no_dom_emb`（`500+/5000` 步，`@400 H1_PE=+37.56%, MP5=+55.86%`）、`b1_no_dom_emb_phys_abd`，排队项为 `b1_no_dom_emb_hdrop`。
- **`【进行中】` Q3 训练规模扩容检验（GPU 5）**：`cf_jepa_canon` 20k 步 / `eff_bs = 256`（`16000+/20000` 步，`best val_loss = 0.24627 @ 14000`）。
- **`【进行中 / 后续计划】` Q6 完整 AC-MPC 控制扫参（GPU 2）**：Protocol 2 全 13 臂扫参（`48` 事件 $\times$ `8` 域）及 Protocol 3 跨模型共享离线 $(W_\psi, \pi_\phi)$ 训练（`6000` 步 $\times$ `8` 域）；原计划后续依次开展 Protocol 1 全域评测、Protocol 3（`frozen_wm_swap` + `online_closed_loop`）以及历史计划中的 Round 2 性能调优讨论（注：按 `2026-12-23 20:16 +08` 用户指令，后续阶段已永久取消 Round 2 Claude 调用，改由 AGY 独立维持功能与指标核查，详见报告 #2 与报告 #3）。
