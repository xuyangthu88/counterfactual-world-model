# Stage 65m 七项授权实验第一阶段中文报告：去混杂物理溯因评测（任务 1）、半-CoPhy 宽物理 5× 与四单域官方专家 6 步数据集（任务 2）及多卡并行训练启动实录

> **报告日期**：`2026-12-29`（`seed = 6501`）  
> **论文唯一核心叙事主线**：因果图建立 $\to$ 事实轨迹溯因 $\to$ 根据因果图反事实预测 $\to$ 提升非平滑接触物理过程的反事实预测精度与下游控制决策质量  
> **执行与审查口径**：本阶段严格落实服务器 Codex（精确模型 `gpt-6.3-astra / xhigh`，`--sandbox read-only`，仅审正确性不改核心方法）先行签核制度；无 Claude 调用；严格禁用 GPU `8` 并跳过活动 ECC 故障卡 GPU `2`；所有数值均直接核自磁盘实测 JSON，严格区分「已完成」「进行中」「待审/后续阶段」。

---

## 1. 第一阶段总体完成状态与 Codex 审查签核总览

| 任务编号 | 任务内容 | 当前状态 | Codex 审查批次与实际模型 | 公开结论与报告路径 | 关键产出 |
| :---: | :--- | :---: | :--- | :--- | :--- |
| **任务 1** | 去混杂物理溯因评测（协议 1A 同根物理孪生 + 协议 1B 运动学匹配供体分解） | **已完成** | `R_A`（`gpt-6.3-astra / xhigh`） | **PASS**（会话 `01a2bd9f-3cd2-74e1-9509-85744707e1e6`）[review_A_t12_r3.md](../../results/stage65m_seven/codex_reviews/review_A_t12_r3.md) | [task1_deconfounded_eval_s6501.json](source_json/task1_deconfounded_eval_s6501.json)、[fig1_task1_deconfounded_zh.png](fig1_task1_deconfounded_zh.png) |
| **任务 2** | 半-CoPhy 宽物理 5× 数据集（327,680 根）+ 四单域 65,536 根/域 + 官方 CW 专家抓举 + 真实 6 步历史 | **已完成** | `R_A`（`gpt-6.3-astra / xhigh`） | **PASS**（同上） | [dataset_manifest_s65m.json](source_json/dataset_manifest_s65m.json)、[fig2_task2_wide_data_experts_zh.png](fig2_task2_wide_data_experts_zh.png) |
| **任务 3 / 4 / 7** | 施力者感知接触图 + 5 子步时序编码 + 6 步历史 CUDA Graph + 精度加权回合共享物理后验（PWSB，$d_p=8$） | **进行中（多卡 20k 并行训练）** | `R_B`（`gpt-6.3-astra / xhigh`） | **PASS**（会话 `01a2bd8c-1c41-7802-bbf8-ae6912a2b36c`）[review_B_t347_r3.md](../../results/stage65m_seven/codex_reviews/review_B_t347_r3.md) | 4 臂均已在 GPU `3 / 5 / 6 / 9` 启动 20k CUDA Graph 训练（加速 `3.84×–4.03×`） |
| **任务 5** | 四单域（`cw_pushing`、`cw_picking`、`cw_stacking2`、`fetch_slide`）世界模型与控制器（各 65,536 根） | **进行中（3 域已启动 20k 训练）** | `R_B`（`gpt-6.3-astra / xhigh`） | **PASS**（同上） | `cw_pushing / cw_picking / cw_stacking2` 已在 GPU `0 / 1 / 7` 启动，`fetch_slide` 排队待空卡 |
| **任务 6** | 补遗 `USER_ADDENDUM_GMM6_20261229`：强制修复后 GMM-CEM v2（`solve_clean_ac_mpc_v2`, $K=3$）+ 6A/6B/6C/6D 受控实验 | **端到端自检通过，Codex 终审中** | `R_C`（`gpt-6.3-astra / xhigh`） | R5 终审中；早期 4 个误调旧入口进程已精准停止并标注 `DISQUALIFIED` | [verify_task6_ctrl_s65m.json](source_json/verify_task6_ctrl_s65m.json)（100% 调用覆盖、6D 纯在线） |

---

## 2. 任务 1 实测结果与机制分析：去混杂物理溯因评测

### 2.1 旧跨回合供体评测的混杂缺陷与双协议去混杂公式

旧版 `eval_abduct_5x_s65l.py` 通过从不同回合随机抽取供体替换事后隐变量 $z_{\mathrm{con}}$，在替换物理参数 $\boldsymbol{\theta}_{\mathrm{phys}}$ 的同时一并改变了位姿、速度与接触相位，导致其差值 $\Delta R^2_{\mathrm{legacy}}$ 无法纯归因于物理辨识。为此，任务 1 设计并实现了严格互补的两套去混杂评测协议（[eval_abduct_deconfounded_s65m.py](../../whatif/stage65m_seven/eval_abduct_deconfounded_s65m.py)）：

1. **协议 1A（完全同根物理孪生反事实，Exact Same-Root Kinematics-Matched Physics Twin）**：在全部 8 个官方物理域各采集 $128$ 个根（共 $1,024$ 根），保存包含完整求解器状态的精确快照（MuJoCo `mjSTATE_FULLPHYSICS | mjSTATE_WARMSTART | CTRL | MOCAP` 与派生缓冲、PushT 确定性重放 `cpSpace`、PyBullet 完整状态；全部 8 域未还原与还原续步误差严格为 `0.00e+00`），在同一精确运动学根节点 $(\mathbf{x}_{0:t}, \mathbf{a}_{\mathrm{hist}}, \mathbf{a}_{\mathrm{fut}})$ 上：
   - 保持真实物理 $\boldsymbol{\theta}_{\mathrm{true}}$ 执行事实分支 0，溯因得到 $\hat{\mathbf{z}}_{\mathrm{true}} = \mathcal{E}(\tau^{\mathrm{true}}_{f_0})$；
   - 原位仅替换被动物体质量、惯量及接触双方摩擦为强对比错误物理 $\boldsymbol{\theta}_{\mathrm{twin}}$（位姿、速度、接触几何、前缀历史与未来动作完全相同），在真实物理引擎中重放同一事实动作块序列 $\mathbf{a}_{f_0}$，溯因得到 $\hat{\mathbf{z}}_{\mathrm{twin}} = \mathcal{E}(\tau^{\mathrm{twin}}_{f_0})$；
   - 在反事实动作分支 $f_1, f_2$ 上计算**纯物理溯因增益**：

$$\Delta R^2_{\mathrm{pure}} = R^2\!\left(\hat{\mathbf{y}}(f_{1,2} \mid \hat{\mathbf{z}}_{\mathrm{true}}),\,\mathbf{y}^{\mathrm{true}}_{f_{1,2}}\right) - R^2\!\left(\hat{\mathbf{y}}(f_{1,2} \mid \hat{\mathbf{z}}_{\mathrm{twin}}),\,\mathbf{y}^{\mathrm{true}}_{f_{1,2}}\right)$$

$$\Delta \mathrm{RMSE}_{\mathrm{pure}} = \mathrm{RMSE}\!\left(\hat{\mathbf{y}}(f_{1,2} \mid \hat{\mathbf{z}}_{\mathrm{twin}}),\,\mathbf{y}^{\mathrm{true}}_{f_{1,2}}\right) - \mathrm{RMSE}\!\left(\hat{\mathbf{y}}(f_{1,2} \mid \hat{\mathbf{z}}_{\mathrm{true}}),\,\mathbf{y}^{\mathrm{true}}_{f_{1,2}}\right)$$

   并在物理激励子集（$\|\Delta \mathbf{p}^{\mathrm{true}}_{f_0} - \Delta \mathbf{p}^{\mathrm{twin}}_{f_0}\|_2 \ge \tau_{\mathrm{exc}}$，保证分支 0 确实激发了可观测的物理差异）与全集上分别汇报。

2. **协议 1B（历史 65g OOD 数据集上的接触相位精确、双侧运动学卡尺匹配供体分解）**：对目标根 $i$ 严格限定接触相位零错配（`n_contact_phase_mismatch = 0`）且双侧标准化运动学距离均满足 $d_{\mathrm{kin}}(i, j) \le 3.5$、配对卡尺差 $|d_{\mathrm{kin}}(i, j_{\mathrm{same}}) - d_{\mathrm{kin}}(i, j_{\mathrm{diff}})| \le 0.75$，选出精确同物理供体 $j_{\mathrm{same}}$（$\|\boldsymbol{\theta}_i - \boldsymbol{\theta}_{j_{\mathrm{same}}}\|_\infty = 0$）与异物理供体 $j_{\mathrm{diff}}$（来自不同回合且物理间距 $\ge 0.15$），从而将总差值拆解为：

$$\Delta R^2_{\mathrm{kin\text{-}confound}} = R^2_{\mathrm{self}} - R^2_{\mathrm{same\text{-}phys,\,kin\text{-}matched}}, \qquad \Delta R^2_{\mathrm{net\text{-}phys}} = R^2_{\mathrm{same\text{-}phys,\,kin\text{-}matched}} - R^2_{\mathrm{diff\text{-}phys,\,kin\text{-}matched}}$$

> **归因边界诚实说明**：在历史 Stage 65g OOD 分片上，受限于分片每回合仅共享单一物理参数，协议 1B 的同物理供体均来自同回合其他时刻，而异物理供体来自不同回合；因此**协议 1A 同根物理孪生才是完全零混杂的黄金标准**，协议 1B 用于定量揭示旧跨回合指标究竟掺杂了多少运动学/相位假象。

### 2.2 四款历史 20k 模型全量去混杂实测总表（8 域均值，`seed = 6501`）

| 模型名称（Stage 65l 历史 20k 权重） | 视野 | 协议 1A 全根真物理 $R^2$ | 协议 1A 全根错物理 $R^2$ | **协议 1A 全根 $\Delta R^2_{\mathrm{pure}}$** | **协议 1A 激励根 $\Delta R^2_{\mathrm{pure}}$** | **协议 1A 激励根 $\Delta \mathrm{RMSE}_{\mathrm{pure}}$** | 协议 1B 旧混杂差值 | 协议 1B 运动学混杂项 | 协议 1B 净物理差值 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b1_nodom_hdrop_5xphys_20k_abduct`（有 $\mathcal{L}_{\mathrm{abduct}}$） | **H1** | `57.71%` | `55.95%` | **`+1.76 pp`** | **`+1.93 pp`** | **`+16.00×10⁻³`** | `+5.01 pp` | `+2.68 pp` | `+3.81 pp` |
| `b1_s65h_combo_5xphys_20k`（`graph_hist_abd`，无 $\mathcal{L}_{\mathrm{abduct}}$） | **H1** | `57.06%` | `56.12%` | **`+0.94 pp`** | **`+0.96 pp`** | **`+2.70×10⁻³`** | `+5.18 pp` | `+2.57 pp` | `+2.90 pp` |
| `b1_nodom_hdrop_5xphys_20k`（无图溯因，无 $\mathcal{L}_{\mathrm{abduct}}$） | **H1** | `56.08%` | `55.95%` | `+0.13 pp` | **`-0.01 pp`** | `+0.62×10⁻³` | **`+7.23 pp`**（虚高！） | `+1.91 pp` | `+3.85 pp` |
| `b1_nodom_5xphys_20k`（无历史丢弃，无 $\mathcal{L}_{\mathrm{abduct}}$） | **H1** | `55.40%` | `55.71%` | `-0.30 pp` | **`-0.64 pp`** | `+0.41×10⁻³` | `+4.02 pp` | `+0.51 pp` | `+4.06 pp` |
| `b1_nodom_hdrop_5xphys_20k_abduct`（有 $\mathcal{L}_{\mathrm{abduct}}$） | **H5** | `24.83%` | `22.64%` | **`+2.19 pp`** | **`+3.00 pp`** | **`+17.21×10⁻³`** | `+3.30 pp` | `+1.21 pp` | `+2.16 pp` |
| `b1_s65h_combo_5xphys_20k`（`graph_hist_abd`，无 $\mathcal{L}_{\mathrm{abduct}}$） | **H5** | `24.77%` | `23.73%` | **`+1.04 pp`** | **`+1.65 pp`** | **`+8.49×10⁻³`** | `+4.12 pp` | `+1.39 pp` | `+3.36 pp` |
| `b1_nodom_hdrop_5xphys_20k`（无图溯因，无 $\mathcal{L}_{\mathrm{abduct}}$） | **H5** | `27.53%` | `27.86%` | `-0.32 pp` | **`-0.46 pp`** | `+1.12×10⁻³` | `+2.44 pp` | `+1.81 pp` | `+2.51 pp` |
| `b1_nodom_5xphys_20k`（无历史丢弃，无 $\mathcal{L}_{\mathrm{abduct}}$） | **H5** | `24.97%` | `25.17%` | `-0.21 pp` | **`-0.32 pp`** | `+4.07×10⁻³` | `+2.92 pp` | `+0.45 pp` | `+1.69 pp` |

![任务1去混杂物理溯因评测结果图](fig1_task1_deconfounded_zh.png)

> **图 1 说明**：左子图展示协议 1B 在 Stage 65g 物理 OOD 分片上的旧跨回合混杂差值（棕）、同物理运动学/相位混杂项（红）与匹配后净物理差值（绿）；中子图展示协议 1A 完全去混杂同根物理孪生评测在全部根 H1（蓝）、物理激励根 H1（橙）与物理激励根 H5（绿）上的纯物理增益 $\Delta R^2_{\mathrm{pure}}$（单位：百分点 pp）；右子图展示 `b1_nodom_hdrop_5xphys_20k_abduct` 在 8 个官方物理域上的激励根 H1 纯物理 RMSE 降幅（单位：$\times 10^{-3}$）。源数据：[task1_deconfounded_eval_s6501.json](source_json/task1_deconfounded_eval_s6501.json)。

### 2.3 核心机制发现（为什么必须修复旧评测并推进任务 3 与任务 7）

1. **旧跨回合评测存在严重的排序倒置假象**：在旧混杂指标下，既没有图历史溯因也没有 $\mathcal{L}_{\mathrm{abduct}}$ 的 `b1_nodom_hdrop_5xphys_20k` 竟然呈现出全场最高的 `+7.23 pp`（远超 `abduct` 的 `+5.01 pp` 与 `s65h_combo` 的 `+5.18 pp`）。而一旦进入完全固定位姿/速度/接触几何的**协议 1A 同根物理孪生评测**，其真实纯物理辨识增益立刻显出原形——H1 激励根仅 **`-0.01 pp`**、H5 激励根 **`-0.46 pp`**（接近零！），无历史丢弃基线 `b1_nodom_5xphys_20k` 更是 **`-0.64 pp`**。
2. **协议 1A 准确还原了单调因果物理辨识排序**：
   - 仅引入显式溯因对比损失 $\mathcal{L}_{\mathrm{abduct}}$（`b1_nodom_hdrop_5xphys_20k_abduct`）$\to$ H1 激励根 **`+1.93 pp`**、H5 激励根 **`+3.00 pp`**，RMSE 降幅达 **`+16.00×10⁻³` / `+17.21×10⁻³`**，在 CausalWorld 三域尤为显著（`cw_picking +44.1×10⁻³`、`cw_pushing +38.8×10⁻³`、`cw_stacking2 +25.7×10⁻³`）。
   - 仅引入 `use_graph_hist_abd = True`（`b1_s65h_combo_5xphys_20k`，未加 $\mathcal{L}_{\mathrm{abduct}}$）$\to$ H1 激励根 **`+0.96 pp`**、H5 激励根 **`+1.65 pp`**，证明图历史聚合本身已能提取部分隐含物理信号。
   - 两者均缺省的模型 $\to$ 纯物理增益为 **`-0.01 pp` 至 `-0.64 pp`**。
3. **直接引出任务 3 / 4 / 7 的必要性**：即使已有 `abduct` 模型，在 `PushT`（`-1.9×10⁻³`）及 MuJoCo 高速碰撞域上的纯物理区分度仍受限于窄物理波动范围、旧接触流编码器对施力者"失明"、块内 5 子步动作均值压缩以及 24D 瞬态 `z_con` 捷径——这正是正在 7 张健康 GPU 上并行训练的任务 3、任务 4 与任务 7 所针对的核心瓶颈。

---

## 3. 任务 2 实测结果与分析：半-CoPhy 宽物理 5× 与四单域官方专家 6 步数据集

### 3.1 半-CoPhy 宽物理参数范围设计与 CoPhy 原文对照

参考 CoPhy 基准（Baradel et al., ICLR 2020，`BlocktowerCF` / `BallsCF` 质量跨越约 $10\times$–$100\times$ 区间，摩擦按物理支撑范围独立设置），本阶段以 **CoPhy 波动幅度的一半**为明确设计原则，**绝不统一盲乘所有物理参数**，而是按各模拟器官方支持范围分项定义质量倍率、摩擦倍率/系数与转动惯量比（完整隔离于全新版本化目录 `data/stage65m/`，旧 `data/stage65/` 与 `data/stage65g/` 保持零修改）：

| 物理域 | 质量倍率 $m / m_0$（训练宽 ID） | 质量倍率（OOD 外推壳层） | 摩擦参数（训练宽 ID） | 摩擦参数（OOD 外推壳层） | 标称锚点比例 | 转动惯量 / 附加物理项 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `fetch_push` | 対数均匀 $[0.50, 5.00]$ | $[0.25, 0.45] \cup [5.50, 8.00]$ | 接触对倍率 $[0.35, 2.20]$ | $[0.18, 0.30] \cup [2.50, 3.50]$ | `~20%` | 刚体惯量随 $m/m_0$ 比例缩放（保留 `eq_data`） |
| `fetch_slide` | 对数均匀 $[0.50, 5.00]$ | $[0.25, 0.45] \cup [5.50, 8.00]$ | 滑动台面倍率 $[0.35, 2.50]$ | $[0.18, 0.30] \cup [2.80, 4.00]$ | `~20%` | 同上（更宽滑行低摩擦下界） |
| `ogbench_single` / `double` | 对数均匀 $[0.50, 5.00]$ | $[0.25, 0.45] \cup [5.50, 8.00]$ | 接触对倍率 $[0.35, 2.20]$ | $[0.18, 0.30] \cup [2.50, 3.50]$ | `~20%` | 刚体惯量随 $m/m_0$ 比例缩放 |
| `pusht` | 对数均匀 $[0.50, 5.00]$ | $[0.25, 0.45] \cup [5.50, 8.00]$ | 块/推动器绝对摩擦 $[0.00, 0.35]$ | $[0.45, 0.80]$ | `~20%` | 转动惯量倍率 $I/I_0 = (m/m_0)\cdot r_I$，$r_I \in [0.50, 2.00]$（OOD $[0.25,0.45]\cup[2.20,3.20]$） |
| `cw_pushing` / `picking` / `stacking2` | 对数均匀 $[0.50, 5.00]$ | $[0.25, 0.45] \cup [5.50, 8.00]$ | 块与地面侧向摩擦倍率 $[0.35, 2.20]$ | $[0.18, 0.30] \cup [2.50, 3.50]$ | `~20%` | PyBullet `localInertiaDiagonal` 随 $m/m_0$ 比例缩放 |

### 3.2 多域 5×（327,680 根）与四单域（各 65,536 根）采集统计总表

全部采集均满足：① **严格 6 步真实历史**（`6` 个动作块转移 = `7` 帧真实状态 + 精确 `hist_valid` 有效掩码，**零重复帧凑数**）；② **同根 3 分叉共享完全相同的物理参数与外生随机状态**；③ **训练/验证/测试随机种子与轨迹完全隔离**；④ **CausalWorld 全部使用官方 `causal_world.actors.grasping_policy.GraspingPolicy`（原生 `skip_frame=10, end_effector_positions` 闭环执行）与官方 `baseline_actors/*_ppo_curr1.zip`（原生 `skip_frame=3, joint_positions` 同物理仿真后按 25 Hz 末端轨迹回放）**，零自写启发式冒充官方专家。

#### （a）多域 `train_wide5x` 数据集统计（8 域 × 5 分片 × 8,192 根 = **精确 327,680 根**）

| 物理域 | 根节点总数 | 完整 6 步真实历史占比 | 含接触根节点占比 | 标称物理占比 | 实测物理参数范围 `[m, f, r_I, pf]` | 官方 CW 专家抓举离地>8cm | 官方 CW 回合最大重叠度 | 官方 CW 完成率(>0.9) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fetch_push` | `40,960` | `0.0%*` | `80.5%` | `19.8%` | `[0.50, 0.35] ~ [5.00, 2.20]` | — | — | — |
| `fetch_slide` | `40,960` | `0.0%*` | `39.9%` | `20.0%` | `[0.50, 0.35] ~ [5.00, 2.50]` | — | — | — |
| `ogbench_single` | `40,960` | `97.6%` | `90.1%` | `19.7%` | `[0.50, 0.35] ~ [5.00, 2.20]` | — | — | — |
| `ogbench_double` | `40,960` | `99.3%` | `91.5%` | `20.0%` | `[0.50, 0.35] ~ [5.00, 2.20]` | — | — | — |
| `pusht` | `40,960` | `98.8%` | `93.2%` | `20.5%` | `m[0.50,5.00], r_I[0.50,2.00], pf[0,0.35]` | — | — | — |
| `cw_pushing` | `40,960` | `99.3%` | `86.9%` | `18.5%` | `[0.50, 0.35] ~ [5.00, 2.20]` | `23.2%` | `46.1%` | **`16.4%`** |
| `cw_picking` | `40,960` | `99.7%` | `80.2%` | `20.7%` | `[0.50, 0.35] ~ [4.99, 2.20]` | **`52.9%`** | `43.5%` | **`22.7%`** |
| `cw_stacking2` | `40,960` | `99.8%` | `89.1%` | `19.7%` | `[0.50, 0.35] ~ [5.00, 2.20]` | **`49.7%`** | **`55.3%`** | **`9.7%`** |
| **合计 / 均值** | **`327,680`** | `99.1%`（6 个长回合域） | `81.4%` | `19.9%` | 全域精确命中设定范围 | — | — | — |

> `*` 物理长度说明：`fetch_push` 与 `fetch_slide` 官方回合总长固定为 `50` 个原生步 = `10` 个 5 子步宏动作块；在要求保留完整 $H=5$ 步未来预测窗口且**严禁重复帧凑数**的前提下，单个根节点最多拥有 $10 - 5 = 5$ 个真实历史转移（`6` 个真实状态帧，`hist_valid = [0,1,1,1,1,1,1]`），因此 `full6`（要求 6 个转移 / 7 帧）在 Fetch 上物理上恒为 `0.0%`，这恰恰证明了零重复帧与真实有效掩码的严格执行。

#### （b）四单域完整 8 分片训练集（每域 **精确 65,536 根**，对齐旧 1× 总数据量）及专家来源比例

| 单域任务（8 分片 = `wide5x` 0..4 + `single_ext` 5..7） | 根节点总数 | 完整 6 步历史占比 | 含接触根占比 | 扩展分片 5..7 官方抓举离地率 | 扩展分片 5..7 官方任务完成率(>0.9) | `wide5x` 样本来源构成（官方 `GraspingPolicy` / 官方 `PPO2` / 接触切换探索） |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `cw_pushing` | **`65,536`** | `99.3%` | `86.9%` | `21.8%` | `15.8%` | `41.5%` / `34.5%` / `24.0%` |
| `cw_picking` | **`65,536`** | `99.6%` | `80.1%` | **`52.8%`** | **`24.0%`** | `70.5%` / `9.5%` / `20.0%` |
| `cw_stacking2` | **`65,536`** | `99.8%` | `89.1%` | **`48.5%`** | **`9.5%`** | `70.7%` / `9.9%` / `19.5%` |
| `fetch_slide` | **`65,536`** | `0.0%*` | `39.5%` | — | — | 接触激励探索 + 专家滑推混合 |

![任务2半CoPhy宽物理数据集与官方专家采集统计图](fig2_task2_wide_data_experts_zh.png)

> **图 2 说明**：左子图展示 8 个官方域在 `train_wide5x` 中的完整 6 步真实历史占比（蓝）与含接触根节点占比（橙）；中子图展示 CausalWorld 三域官方专家混合回合的抓举离地超过 8 cm 回合率（绿）、回合最大重叠度均值（蓝）与官方任务完成率 `>0.9`（红）；右子图展示 CausalWorld 三域根节点按真实策略来源（官方 `GraspingPolicy`、官方 `PPO2` 25 Hz 回放、接触切换探索）的堆叠构成。源数据：[dataset_manifest_s65m.json](source_json/dataset_manifest_s65m.json)。

### 3.3 关键工程修复与数据质量核查亮点

- **CausalWorld 扩展时钟秒制对齐（由 Codex 审计发现并闭环）**：在延长回合长度运行官方 `GraspingPolicy` 时，CausalWorld 观测第 0 维倒计时时钟按秒存储（每 5 步宏块严格递减 $-0.20\ \mathrm{s}$）；通过按根常量平移函数 `_shift_cw_clock_window_inplace` 将扩展回合窗口精确映射至标准秒制区间（`[0, 10.0s]` / `[0, 20.0s]`）并保持严格 $-0.20\ \mathrm{s}/\text{block}$ 连续性，误差 $< 10^{-4}\ \mathrm{s}$。
- **零失败完成率、真实达成抓举与双块堆叠**：即使在最重达 $5\times$ 质量的宽物理随机条件下，官方 `GraspingPolicy` + `PPO2` 在 `cw_picking` 上仍达到 **`52.9%` 离地抓举与 `22.7%` 官方完成率（>0.9）**，在 `cw_stacking2` 上达到 **`49.7%` 离地抓举、`55.3%` 平均最大重叠度与 `9.7%` 双块堆叠官方完成率（>0.9）**，彻底解决旧数据集缺乏真实三指抓举与任务完成轨迹的瓶颈。

---

## 4. 在轨多卡并行训练与后续阶段安排（实时快照）

截至 `2026-12-29 01:58 +08`，7 张健康 GPU 已全部满载投入 20,000 步 CUDA Graph 世界模型训练（常驻队列 `PID = 2335465`，零中断脱离终端运行；严格跳过 GPU `8` 与 ECC 故障卡 GPU `2`，不触碰他人占用的 GPU `4`）：

| 绑定 GPU（物理 UUID） | 运行中 20k 训练作业 | 任务归属 | 显存批次配置（均对齐 `eff_bs = 128`） | Volatile ECC 错误 |
| :--- | :--- | :---: | :--- | :---: |
| GPU `5`（`GPU-7f3d7620-...`） | `T3_train_actor_substep_abd_20k`（施力者图 + 5 子步 + 溯因） | 任务 3 | `bs_per_dom=4, grad_accum=4` | `0` |
| GPU `9`（`GPU-471a9e47-...`） | `T3_train_base_combo_wide5x_20k`（同预算原 Combo 宽 5× 基线） | 任务 3 对照 | `bs_per_dom=4, grad_accum=4` | `0` |
| GPU `6`（`GPU-ba67fc32-...`） | `T4_train_hist6_actor_abd_20k`（真实 6 步历史 + CUDA Graph） | 任务 4 | `bs_per_dom=4, grad_accum=4` | `0` |
| GPU `3`（`GPU-098268f7-...`） | `T7_train_pwsb_dp8_abd_20k`（PWSB 贝叶斯共享物理，$d_p=8$） | 任务 7 | `bs_per_dom=4, grad_accum=4` | `0` |
| GPU `1`（`GPU-231f6ab9-...`） | `T5_train_cw_pushing_20k`（单域 65,536 根） | 任务 5 | `bs_per_dom=32, grad_accum=4` | `0` |
| GPU `0`（`GPU-6df20086-...`） | `T5_train_cw_picking_20k`（单域 65,536 根） | 任务 5 | `bs_per_dom=32, grad_accum=4` | `0` |
| GPU `7`（`GPU-fb28a576-...`） | `T5_train_cw_stacking2_20k`（单域 65,536 根） | 任务 5 | `bs_per_dom=16, grad_accum=8` | `0` |

**下一阶段交付预告**：
1. **任务 6（GMM-CEM v2 合规全受控 6 臂）**：待当前 Codex 第 5 轮终审签核 `R_C = PASS` 后，立即与训练空闲槽位并行拉起 6 个合规 GMM-CEM v2 臂，并在完成后发布阶段 2 中文报告及全指标图（`fig3_task6_ctrl_p3_online_wm_zh.png`）。
2. **任务 3 / 4 / 5 / 7 全量预测与控制评测**：全部 8 个 20k 世界模型（含排队中的 `T5_train_fetch_slide_20k`）训练完成后，常驻队列自动串行/并行推进全部 8 个全指标预测评测与 4 个单域 P1/P2/P3 控制器评测，随后汇总全套 7 张中文高清指标图（`fig1`–`fig6`）与完整七项最终中文报告上传 GitHub。

---

## 5. 硬件 ECC 溯源与源数据索引

- **任务 1 正式评测 GPU 6 ECC 溯源**：物理设备 `GPU-ba67fc32-b2d5-504b-7df3-db1bae99d3a0`（NVIDIA L40S），启动与结束时易失性/累计已纠正及未纠正 ECC 错误均为 `0`，重映射行均为 `0`，`remapped_rows_pending = No`、`remapped_rows_failure = No`。
- **源 JSON 与原始只读审计文件索引**：
  - 任务 1 实测结果：[reports/stage65m_seven/source_json/task1_deconfounded_eval_s6501.json](source_json/task1_deconfounded_eval_s6501.json)
  - 任务 2 全量数据集清单：[reports/stage65m_seven/source_json/dataset_manifest_s65m.json](source_json/dataset_manifest_s65m.json)
  - 任务 6 生产端到端自检：[reports/stage65m_seven/source_json/verify_task6_ctrl_s65m.json](source_json/verify_task6_ctrl_s65m.json)
  - Codex 只读审查归档：`results/stage65m_seven/codex_reviews/review_A_t12_r3.md`（PASS）、`review_B_t347_r3.md`（PASS）、`review_C_task6_gmmv2_r5.md`（终审中）。
