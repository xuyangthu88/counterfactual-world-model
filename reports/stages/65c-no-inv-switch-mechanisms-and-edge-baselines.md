# Stage 65c（终稿完结）：主方法切换至四项 `WhatIf-v9.2 (w/o L_inv)`、原 Claude 物理规律发现图恢复完善、2025–2026 顶会边接触基线与全套控制重测及 Codex 只读审计

> **终稿状态概览（协议与主线严格锁定，旧无限优化 manager 保持 PAUSED，全程避开 ECC GPU 4/8）**：
> 1. **主模型切换与全套只读/控制重测（`ab_v92_no_inv`，四项主目标去掉 $\mathcal{L}_{\mathrm{inv}}$，保留 $\mathcal{L}_{\mathrm{ms}}$，不切 v9.3，零冒用旧 `+L_inv` 数据）**：
>    - 有效可训练参数量 **`2,593,782`（`2.59M`）**（共享初态检查点保留零梯度 `inv_act_head` `40,713` 参数，共 `2,634,495`，EMA best step `3200`）。
>    - **世界模型评测**（`loss_ablation_eval_s65.json`，2,048 测试根）：H1/H5 被动 PosEff **`+53.92% / +37.17%`**，PosDisp **`+68.55% / +59.33%`**；Overall H1/H5 Disp/Eff **`+90.5% / +89.3%`** 与 **`+92.0% / +41.5%`**；EE H1/H5 **`+93.0% / +92.4%`** 与 **`+96.0% / +58.2%`**（7-dom）；Proprio H1/H5 **`+89.7% / +84.0%`** 与 **`+90.1% / +48.4%`**；被动 M-ID / M-ID-$\Delta$（H1）**`+76.38% / +42.90%`**，H5 M-ID-$\Delta$ **`+36.69%`**。
>    - **物理规律与结构审计**（[physical_laws_diag_s65_no_inv.json](../../results/stage65/physical_laws_diag_s65_no_inv.json), [trained_weight_audit_s65_no_inv.json](../../results/stage65/trained_weight_audit_s65_no_inv.json)）：
>      - 零标签接触边发现：H1 AUROC/AP/val-F1 **`0.938 / 0.764 / 0.750`**，H5 **`0.899 / 0.567 / 0.499`**；动作差分兄弟重连 H1 宏平均 **`89.8%`**（汇总 `88.9%`，`n=2,074`）、H5 `70.0%`（汇总 `81.4%`，`n=921`）。
>      - 非对称主动驱动（$\lambda_{\mathrm{asym}}=0$）：汇总 **`94.4%`** 前向定向（`n=8,217` 接触对，均值 `0.286` vs `0.015` = `19.1×`，中位边际 `+0.209`），8 域宏平均 **`88.5%`**（`0.223` vs `0.025` = `9.0×`）；单向断边选择比中位数 **`25.0×` H1 / `33.7×` H5**（均值 `36.2× / 52.5×`）。
>      - 多物体互耦合与垂直支撑：`CW-Stack2` 147 对 `OBJ↔OBJ` 非对称指数收缩至 **`0.402`**（较主动推动对称 `1.99×`）；`OGB-Double` 488 几何堆叠步下层$\to$上层定向 **`70.3%`**（`1.53×`）。
>      - 零捷径与对称性审计：全 2,048 根置零接触门控后被动 18D 反事实差严格 **`max|Δ| = 0.0`**；`PRO→OBJ ≡ 0.0`（1,792 根）；训练前物体置换等变误差 `1.19e-7`；25 子步条件 $\mathrm{SE}(2)$ 诊断（零动作、置零指定 $\mathcal{M}_{\mathrm{kin}}$ 头）最大物体位置误差 **`1.44e-4`**。
>    - **全套三协议控制重测（纯 `ab_v92_no_inv` 权重，相同预算/种子，零冒用旧 `+L_inv` 控制结果）**：
>      - **Protocol 1 Adapted CEM（256 eps）**（[protocol1_fork25_ab_v92_no_inv.json](../../results/stage65/protocol1_fork25_ab_v92_no_inv.json)）：**`55.47%`** EarlyStop 成功率（距离缩减 `+65.2%`，**8/8 域全胜**所有外部基线，较 CF-JEPA `23.05%` / Fork-JEPA `19.92%` / LeWM `19.53%` 提升 **`2.41×–2.84×`**）。
>      - **Protocol 1 Vanilla Upstream CEM（128 eps）**（[protocol1_fork25_ab_v92_no_inv_vanilla_cem.json](../../results/stage65/protocol1_fork25_ab_v92_no_inv_vanilla_cem.json)）：**`28.12%`**（`2.00×–3.00×` 基线）。
>      - **Protocol 2 CF Rewind & Replan（384 events）**（[protocol2_cf_rewind_ab_v92_no_inv.json](../../results/stage65/protocol2_cf_rewind_ab_v92_no_inv.json)）：One-Shot **`52.60%`**、Retry-2 **`61.72%`**、Retry-3 **`64.32%`**、Replan-3 **`39.84%`**（超越后见之明 CF-JEPA Eq.6$^*$ `38.54% / 46.61% / 51.82% / 25.00%`；注：CF-JEPA Replan-3 始终在 prospective 模式下运行）。
>      - **Protocol 3 `Block-CF-CAPPO`（256 eps，600 AWR + 128 online eps）**（[protocol3_official_cappo_ab_v92_no_inv.json](../../results/stage65/protocol3_official_cappo_ab_v92_no_inv.json)）：Zero-Search Pure Policy **`5.47% / 4.69%`**（`24.3 ms/blk`，`1.75×` SAC+HER、`3.50×–4.67×` WM 基线）；`+H=3 CF-MPPI` **`15.62% / 10.94%`**（`486.3 ms/blk`，**`5.00×`** SAC+HER、`10.0×–20.0×` WM 基线；`FetchPush 59.4%/40.6%`、`OGB-Single 46.9%/46.9%`、`FetchSlide 15.6%`、`CW-Push 3.1%`；`CW-Stack2` 唯一正回报 `+1.18 / +2.23` vs 基线 `-8.18..-1.57`）。
>      - *诚实对照披露*：旧 5 项 `+\mathcal{L}_{\mathrm{inv}}` 消融组单 seed 验证集综合分（`0.5098` vs `0.5030`）与控制端得分（`58.20% / 64.58% / 22.27%`）略高于 4 项主方法，但 4 项主方法在测试被动精度与 H1 接触图指标上占优、移除额外逆动作头，并在全部三套协议上全面击败所有外部基线。
> 2. **原 Claude 物理规律发现图恢复与视觉完善（`paper_icml/figures/mechanisms.pdf`，正文 Fig. 3）**：
>    - 保留原稿 2×3 物理机制图 + 方向边际直方图科学内容，优化版式、字体（`STIXGeneral`）、箭头防遮挡、配色与中位线，并通过顶部横幅与虚线严格分隔旧 pre-v9.2 OOD 物理套件（`(a,d)` `BallsCF/CollisionCF` 直方图 `n=2,872`、`(b,e)` `CoPhy` 5-block towers 直方图 `n=10,245`、`97.6%` forward，附 Stage 65 `w/o L_inv` 校验徽章）与右侧全新重测的 Stage 65 `ab_v92_no_inv` 主动驱动（`(c,f)` `n=8,217` 接触对）。
> 3. **2025–2026 顶会边接触预测基线实测与透明适配披露**（[graph_edge_baselines_s65.json](../../results/stage65/graph_edge_baselines_s65.json)，单 seed `6501`，零接触标签，验证集校准 F1）：
>    - 修正了旧稿 `ke2021ncii` 错误引用为 **NCII (ICLR 2025, `arXiv:2505.03172`)**，新增 **SPARTAN (NeurIPS 2025, `arXiv:2411.06890`)** 与 **Causal-JEPA (ICML 2026, `arXiv:2602.11389`, 官方标题 *"Object-Level Latent Interventions"*)**。
>    - `WhatIf (w/o L_inv)` 在 8/8 域 H1 AP 与 7/8 域 H5 AP 上领先全部 3 个近两年顶会基线（H1 **`0.938/0.764/0.750`** vs `0.745/0.496/0.512`、`0.673/0.412/0.471`、`0.528/0.291/0.405`；H5 **`0.899/0.567/0.499`** vs `0.583/0.201/0.247`、`0.604/0.185/0.240`、`0.560/0.162/0.223`），同时透明披露 SPARTAN 早期 min-val-MSE step 1200 检查点成绩（H1 `0.555/0.321/0.403`，H5 `0.649/0.175/0.258`）。
> 4. **服务器只读 Codex 审计与全项修复**（[codex_s65c_no_inv_and_edge_baselines_audit.md](../../results/stage65/codex_s65c_no_inv_and_edge_baselines_audit.md)）：
>    - Codex 独立验证：全 8 个主方法 JSON、1,741 项主表/附录表格数值、Figure 3 溯源、`cjepa_official_predictor.py` 官方类与上游 `galilai-group/cjepa` 源码、冻结切分无泄漏及全部零冒用项均 **PASS**。
>    - 针对 Codex 指出的全部 B1/B2/B3 细节（NCII `var_floor=0.02 / lr=3e-4` 适配说明、SPARTAN 软评估门/GECO 目标与 step 1200 早期检查点透明披露、Causal-JEPA 正式标题 *"Object-Level Latent Interventions"* 与直接无掩码自注意力提取说明、Protocol 3 `CW-Push` 不声称领先及 `CW-Stack2` 基线区间 `-8.18..-1.57`、`Tab. 5` 标题与 `25.00%‡` 注释、seed base `9.2M/9.3M` 与根窗复用说明、`TriFinger 28.5%`、非目标态双射表述、对称接触真值 vs 有向方向性证据表述等）均已 **100% 逐项修正**，并在 `icml2027.sty` 下重编译通过（**正文严格 8 页，0 错误、0 警告、0 Overfull**，全页视觉复核通过）。

![Restored and Refined Physical Law Discovery Figure](./assets/65c-mechanisms-no-inv.png)

![Stage 65c Three-Panel Results Overview (ab_v92_no_inv)](./assets/65c-results-overview-no-inv.png)

![Stage 65c Per-Domain Physical Laws (ab_v92_no_inv)](./assets/65c-physical-laws-no-inv.png)

---

## 一、主方法 `ab_v92_no_inv` 全套控制协议重测结果（零冒用旧 `+L_inv`）

| 协议与指标 | `WhatIf-v92 (w/o L_inv)`（主模型） | CF-JEPA (Prosp. / Eq.6$^*$) | LeWM | Fork-JEPA | SAC+HER |
|---|---:|---:|---:|---:|---:|
| **P1 Adapted CEM** (256 eps, EarlyStop / DistRed) | **55.47%** (`+65.2%`, **8/8 域胜**) | 23.05% (`+40.3%`) | 19.53% (`+35.9%`) | 19.92% (`+36.8%`) | — |
| **P1 Vanilla Upstream CEM** (128 eps, `0.0` parity) | **28.12%** (`2.00×–3.00×`) | 12.50% | 14.06% | 9.38% | — |
| **P2 One-Shot / Retry-3 / Replan-3** (384 events) | **52.60% / 64.32% / 39.84%** | 38.54% / 51.82% / 25.00%$^\ddagger$ | 39.32% / 48.96% / 23.96% | 33.85% / 45.31% / 21.88% | — |
| **P3 Block-CF-CAPPO Pure** (SubAny / Final, ms/blk) | **5.47% / 4.69%** (`24.3ms`) | 1.56% / 0.78% (`4.4ms`) | 1.17% / 0.39% (`12.2ms`) | 1.17% / 0.78% (`3.1ms`) | 3.12% / 0.00% (`12.9ms`) |
| **P3 + $H{=}3$ CF-MPPI** (SubAny / Final, ms/blk) | **15.62% / 10.94%** (`486.3ms`, **`5.00×`** SAC) | 1.56% / 0.78% (`82.7ms`) | 1.17% / 0.78% (`173.9ms`) | 0.78% / 0.78% (`101.3ms`) | N/A |

---

## 二、2025–2026 顶会边接触预测基线核实、透明适配说明与实测结果

### 1. 论文核实与状态输入适配说明

| 方法 | 会议年份与准确出处 | 官方代码状态与透明适配说明 | 参数量 |
|---|---|---|---:|
| **WhatIf-v9.2 (w/o $\mathcal{L}_{\mathrm{inv}}$, Main)** | Stage 65 四项主模型（`wm_s65_ab_v92_no_inv.pt`） | 原生 7 实体 + 动作块分层不相交图（`2.59M` 活跃参数；`2.63M` 共享初态检查点） | 2.59M |
| **NCII** | Chuck et al., *Null Counterfactual Factor Interactions for Goal-Conditioned Reinforcement Learning*, **ICLR 2025** (`arXiv:2505.03172`) | OpenReview 附件 (`2uPZ4aX1VV`) 受反爬验证阻断且无公开 GitHub 仓库；按 §4.1/App.D/App.G.1 PointNet 实现状态空间适配，面向 18D 连续运动学采用方差下限 `0.02`（原 Table 5 为 `1e-3`）、`lr=3e-4`（原 `1e-4`）、封顶正类加权及 MSE 锚点，同时评测 $h_\phi$ 与前瞻直接置空偏移 `Direct-Null` | 1.74M |
| **SPARTAN** | Lei, Schölkopf, Posner, *SPARTAN: A Sparse Transformer World Model Attending to What Matters*, **NeurIPS 2025** (`arXiv:2411.06890`) | 无公开官方 GitHub 仓库；按 §3.1 3 层 Gumbel-Bernoulli 稀疏 Transformer + 路径矩阵 $\bar{A}$ 实现状态空间适配，使用软评估门控、混合对数路径/门控稀疏惩罚、GECO 目标 `1.06×` step-600 稀疏 EMA（原 App.A.2 为稠密参考），并按 Eq.7 在 min val MSE `+8%` 内选最稀疏检查点（step 3000，`val_mse=0.1117`，密度 `0.603`）；**同时透明披露**早期 min-val-MSE step 1200（`val_mse=0.1078`，密度 `1.926`）测试成绩：H1 `0.555/0.321/0.403`，H5 `0.649/0.175/0.258` | 2.76M |
| **Causal-JEPA (C-JEPA)** | Nam, Le Lidec, Maes, LeCun, Balestriero, *Causal-JEPA: Learning World Models through Object-Level Latent Interventions*, **ICML 2026** (`arXiv:2602.11389`) | **原样复用官方 `galilai-group/cjepa` `src/cjepa_predictor.py` 的 `NonCausalTransformer` 与 `MaskedSlot_AP_Predictor`**（`cjepa_official_predictor.py`），外层包装 Stage 65 实体/本体槽投影、定制动作条件与解码状态损失，评测对象级槽掩码反事实偏移 `Mask-CF` 与直接无掩码最后一层预测器自注意力 `Attn`（区别于上游掩码态 `attention_probing()`） | 2.93M |

### 2. 八域宏平均结果（冻结 Stage 65 测试集 2,048 根，单 Seed `6501`，零接触标签训练）

| Method | H1 AUROC | H1 AP | H1 F1 (val-$\tau$) | H1 Rewire | H5 AUROC | H5 AP | H5 F1 (val-$\tau$) | H1 Pass. Disp / Eff $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **WhatIf-v9.2 (w/o $\mathcal{L}_{\mathrm{inv}}$, Main)** | **0.938** | **0.764** | **0.750** | **89.8%** | 0.899 | 0.567 | **0.499** | **+68.6% / +53.9%** |
| WhatIf-v9.2 ($+\mathcal{L}_{\mathrm{inv}}$, Ablation) | 0.936 | 0.759 | 0.738 | 90.0% | **0.914** | **0.575** | 0.490 | +68.4% / +53.7% |
| NCII Direct-Null (ICLR 2025) | 0.745 | 0.496 | 0.512 | 64.1% | 0.583 | 0.201 | 0.247 | +42.7% / +21.5% |
| NCII $h_\phi$ (ICLR 2025) | 0.568 | 0.321 | 0.442 | 50.9% | 0.649 | 0.180 | 0.256 | +42.7% / +21.5% |
| Causal-JEPA Mask-CF (ICML 2026, official backbone) | 0.673 | 0.412 | 0.471 | 53.1% | 0.604 | 0.185 | 0.240 | +44.0% / +28.5% |
| Causal-JEPA Attn (ICML 2026, unmasked attn) | 0.456 | 0.272 | 0.392 | 46.5% | 0.571 | 0.174 | 0.245 | +44.0% / +28.5% |
| SPARTAN (NeurIPS 2025, Eq. 7 step 3000) | 0.528 | 0.291 | 0.405 | 49.2% | 0.560 | 0.162 | 0.223 | +45.5% / +23.7% |
| *SPARTAN (earlier min-val-MSE step 1200, disclosed)* | *0.555* | *0.321* | *0.403* | *—* | *0.649* | *0.175* | *0.258* | *—* |

- **科学口径界定**：仿真器接触真值 `gt_contact_fut` 是**对称无向接触矩阵**，仅用于评测**接触边存在性 / 交互结构恢复**，**不能单独证明有向因果真值**；有向方向性由非对称主动驱动边际、单向断边干预、垂直堆叠下层$\to$上层支撑与兄弟分支动作重连独立提供方向证据。
- **局限**：当前为单 seed (`6501`) 评测；NCII / SPARTAN 因缺乏公开官方 GitHub 代码库而采用透明记录的论文指导状态空间适配；未来工作将补充多 seed 置信区间与 v9.2 在弹性碰撞/叠塔套件上的直接评测。
