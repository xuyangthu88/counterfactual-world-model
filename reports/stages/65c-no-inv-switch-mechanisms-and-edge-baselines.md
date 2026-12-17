# Stage 65c（阶段一）：主方法切换至 `WhatIf-v9.2 (w/o L_inv)`、原 Claude 物理规律发现图恢复完善与 2025–2026 顶会边接触预测基线

> **阶段一完成概览（协议与主线锁定，未恢复旧无限优化 manager，避开 ECC GPU 4/8）**：
> 1. **主模型切换与只读重测（`ab_v92_no_inv`，4 项主损失去掉 $\mathcal{L}_{\mathrm{inv}}$，未改核心架构、未删 $\mathcal{L}_{\mathrm{ms}}$、未切 v9.3）**：
>    - 有效可训练参数量 **`2,593,782`（`2.59M`）**（共享初态检查点保留零梯度 `inv_act_head` `40,713` 参数，共 `2,634,495`）。
>    - 被动物体预测（`loss_ablation_eval_s65.json`，2,048 测试根）：H1/H5 PosEff **`+53.92% / +37.17%`**，PosDisp **`+68.55% / +59.33%`**；Overall H1/H5 Eff **`+89.26% / +41.48%`**；EE H1 Eff **`+92.41%`**；Proprio H1/H5 Eff **`+84.01% / +48.44%`**；被动 M-ID / M-ID-$\Delta$（H1）**`+76.38% / +42.90%`**（H5 M-ID-$\Delta$ `+36.69%`）。
>    - **`ab_v92_no_inv` 独立只读物理规律与结构审计**（[physical_laws_diag_s65_no_inv.json](../../results/stage65/physical_laws_diag_s65_no_inv.json), [trained_weight_audit_s65_no_inv.json](../../results/stage65/trained_weight_audit_s65_no_inv.json)）：
>      - 零标签接触边发现：H1 AUROC/AP/F1 **`0.938 / 0.764 / 0.750`**，H5 **`0.899 / 0.567 / 0.499`**；兄弟分支动作差分重连 H1 域宏平均 **`89.8%`**（汇总 `88.9%`，`n=2,074`）、H5 `70.0%`（汇总 `81.4%`，`n=921`）。
>      - 非对称主动驱动（$\lambda_{\mathrm{asym}}=0$）：汇总 **`94.4%`** 前向定向（`n=8,217` 接触对，均值 `0.286` vs `0.015` = `19.1×`，中位边际 `+0.209`），8 域宏平均 **`88.5%`**（`0.223` vs `0.025` = `9.0×`）；单向断边选择比中位数 **`25.0×` H1 / `33.7×` H5**（均值 `36.2× / 52.5×`）。
>      - 多物体互耦合与垂直支撑：`CW-Stack2` 仿真物体间接触非对称指数收缩至 **`0.402`**（较主动推动对称 `2.0×`，`n=147`）；`OGB-Double` 488 几何堆叠步下层$\to$上层定向 **`70.3%`**（`0.0103` vs `0.0068` = `1.53×`）。
>      - 零捷径与对称性审计：全 2,048 测试根置零接触门控后被动 18D 反事实差严格 **`max|Δ| = 0.0`**；`PRO→OBJ ≡ 0.0`；25 子步条件 $\mathrm{SE}(2)$ 最大位置误差 **`1.44e-4`**。
> 2. **原 Claude 稿物理规律发现图恢复与视觉完善**（`paper_icml/figures/mechanisms.pdf`）：
>    - 备份当前论文至 `paper_icml_backup_20261217_pre_rev3_noinv`，恢复原 Claude 稿 `mechanisms.pdf` 的 2×3 物理机制示意图 + 方向边际直方图科学布局，全面提升字体、配色、边框、箭头标注防遮挡、无截断横轴与中位数标记。
>    - **严格区分旧数据与新方法证据**：以顶部 provenance 横幅与虚线分隔符明确区分左侧预 v9.2 物理套件（`(a,d)` BallsCF/CollisionCF 弹性碰撞互易性、`(b,e)` CoPhy 五块塔重力支撑，并嵌标 Stage 65 `w/o L_inv` 对应多物体/双块堆叠实测校验）与右侧**全新重测的 Stage 65 `WhatIf-v9.2 (w/o L_inv)`** 主动驱动数据（`(c,f)` 8 域 `n=8,217` 接触对），绝不沿用旧 Full 数据冒充 `no_inv`。
> 3. **2025–2026 顶会零标签边接触预测基线实测**（[graph_edge_baselines_s65.json](../../results/stage65/graph_edge_baselines_s65.json)，单 seed `6501`，冻结 Stage 65 八路隔离切分，零接触标签训练，验证集校准 F1 阈值）：
>    - 核实修正了旧稿中 **NCII** 的错误引用（原 `ke2021ncii` 误标）：NCII 真实出处为 Chuck, Feng, Qi, Shi, Agarwal, Zhang, Niekum, *"Null Counterfactual Factor Interactions for Goal-Conditioned Reinforcement Learning"*, **ICLR 2025**（arXiv:2505.03172）。
>    - 完整实现并收敛评测了三个 2025–2026 顶会实体交互/因果图基线：**NCII（ICLR 2025）**、**SPARTAN（NeurIPS 2025）** 与 **Causal-JEPA（ICML 2026，直接复用官方 `galilai-group/cjepa` `MaskedSlot_AP_Predictor`）**。三者前向动力学均充分收敛（H1 被动 PosDisp $R^2$ `+42.7%` 至 `+45.5%`，PosEff `+21.5%` 至 `+28.5%`），但零标签边接触预测全面落后于 **`WhatIf-v9.2 (w/o L_inv)`**（H1 AUROC **`0.938`** vs `0.745 / 0.673 / 0.528`，AP **`0.764`** vs `0.496 / 0.412 / 0.291`，F1 **`0.750`** vs `0.512 / 0.471 / 0.405`；H5 AUROC **`0.899`** vs `0.649 / 0.604 / 0.560`，AP **`0.567`** vs `0.201 / 0.185 / 0.162`）。
>    - **明确口径边界**：仿真接触真值 `gt_contact_fut` 是**对称无向接触真值**，可评测边存在性/接触预测，**不能单独证明有向因果真值**；有向因果性需通过非对称驱动门控、单向断边干预、垂直支撑与动作差分重连独立验证。
> 4. **主权重 `ab_v92_no_inv` 控制协议重跑进度（不冒用旧 Full 控制结果）**：
>    - **Protocol 2（CF-Rewind/Replan，384 事件）已完成**（[protocol2_cf_rewind_ab_v92_no_inv.json](../../results/stage65/protocol2_cf_rewind_ab_v92_no_inv.json)）：One-Shot **`52.60%`**、Retry-3 **`64.32%`**、Replan-3 **`39.84%`**（仍大幅领先后见之明 CF-JEPA Eq.6$^*$ `38.54% / 51.82% / 25.00%`）。
>    - **Protocol 1 Adapted CEM（GPU 5）**、**Vanilla Upstream CEM（GPU 6）** 与 **Protocol 3 Block-CF-CAPPO（GPU 0/5/6 分片）** 正在使用完全一致预算与种子运行中，完成后将在阶段二更新论文并推送最终报告与 Codex 审计。

![Restored and Refined Physical Law Discovery Figure](./assets/65c-mechanisms-no-inv.png)

![Stage 65c Graph Edge Contact Prediction vs 2025-2026 Baselines](./assets/65c-graph-edge-baselines.png)

---

## 一、2025–2026 顶会边接触预测基线核实、官方代码状态与实测结果

### 1. 论文核实与状态输入适配说明

| 方法 | 会议年份与准确出处 | 官方代码状态与适配说明 | 参数量 |
|---|---|---|---:|
| **WhatIf-v9.2 (w/o $\mathcal{L}_{\mathrm{inv}}$, Main)** | Stage 65 主模型（`wm_s65_ab_v92_no_inv.pt`） | 原生 7 实体 + 动作块分层不相交图（`2.59M` 有效参数；`2.63M` 共享初态检查点） | 2.59M (2.63M) |
| **NCII** | Chuck et al., *Null Counterfactual Factor Interactions for Goal-Conditioned Reinforcement Learning*, **ICLR 2025** (`arXiv:2505.03172`) | 官方 OpenReview 附件 (`id=2uPZ4aX1VV`) 受反爬验证阻断且无公开独立 GitHub 仓库；严格按 §4.1 Eqs.2–4、App.D 模拟被动置空与稀有交互加权、App.G.1 PointNet 架构实现状态空间适配（执行器节点输入动作、被动对象动作置零、运动学通道高斯 NLL + MSE 锚点），同时评测分类器 $h_\phi(s,a)$ 与前瞻性直接置空偏移 `Direct-Null` | 1.74M |
| **SPARTAN** | Lei, Schölkopf, Posner, *SPARTAN: A Sparse Transformer World Model Attending to What Matters*, **NeurIPS 2025** (`arXiv:2411.06890`) | 作者尚未发布官方 GitHub 代码；严格按 §3.1 Eqs.3–5（3 层 Gumbel-Bernoulli 硬注意力稀疏 Transformer + 多层路径矩阵 $\bar{A}=\prod_\ell (A^{(\ell)}+I)$）与 App.A.2 Eqs.7–8（GECO 拉格朗日松弛平滑剪枝，选模遵循 Eq.7 在最优 val MSE $+8\%$ 约束内取最稀疏路径）实现状态空间适配 | 2.76M |
| **Causal-JEPA (C-JEPA)** | Nam, Le Lidec, Maes, LeCun, Balestriero, *Causal-JEPA: Learning World Models through Object-Level Latent Masking*, **ICML 2026** (`arXiv:2602.11389`) | **直接复用官方仓库 `https://github.com/galilai-group/cjepa` 的 `NonCausalTransformer` 与 `MaskedSlot_AP_Predictor`**（保留在 `whatif/stage65/cjepa_official_predictor.py`），仅将像素 SAVi/VideoSAUR 槽编码器替换为 Stage 65 原生 7 实体 + 本体感觉 + 未来动作块线性/MLP 槽投影，同时评测官方 `attention_probing` 与对象级槽掩码反事实偏移 `Mask-CF` | 2.93M |

### 2. 八域宏平均结果（冻结 Stage 65 测试集 2,048 根，单 Seed `6501`，零接触标签训练）

| Method | H1 AUROC | H1 AP | H1 F1 (val-$\tau$) | H1 Rewire | H5 AUROC | H5 AP | H5 F1 (val-$\tau$) | H1 Pass. Disp / Eff $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **WhatIf-v9.2 (w/o $\mathcal{L}_{\mathrm{inv}}$, Main)** | **0.938** | **0.764** | **0.750** | **89.8%** | 0.899 | 0.567 | **0.499** | **+68.6% / +53.9%** |
| WhatIf-v9.2 ($+\mathcal{L}_{\mathrm{inv}}$, Ablation) | 0.936 | 0.759 | 0.738 | 90.0% | **0.914** | **0.575** | 0.490 | +68.4% / +53.7% |
| NCII Direct-Null (ICLR 2025) | 0.745 | 0.496 | 0.512 | 64.1% | 0.583 | 0.201 | 0.247 | +42.7% / +21.5% |
| NCII $h_\phi$ (ICLR 2025) | 0.568 | 0.321 | 0.442 | 50.9% | 0.649 | 0.180 | 0.256 | +42.7% / +21.5% |
| Causal-JEPA Mask-CF (ICML 2026, official predictor) | 0.673 | 0.412 | 0.471 | 53.1% | 0.604 | 0.185 | 0.240 | +44.0% / +28.5% |
| Causal-JEPA Attn (ICML 2026, official `attention_probing`) | 0.456 | 0.272 | 0.392 | 46.5% | 0.571 | 0.174 | 0.245 | +44.0% / +28.5% |
| SPARTAN (NeurIPS 2025, GECO pruned) | 0.528 | 0.291 | 0.405 | 49.2% | 0.560 | 0.162 | 0.223 | +45.5% / +23.7% |

### 3. 关键分析与诚实局限
- **基线均充分收敛无刻意调弱**：三大 2025–2026 实体级基线的前向动力学在 H1 被动位移上全部达到 `+42.7%–+45.5%`、被动效应达 `+21.5%–+28.5%`（显著高于单体潜在基线 CF-JEPA/Fork-JEPA/LeWM 的负效应），SPARTAN 在保持 `val_mse=0.1117` 下将路径密度由 `2.36` 稳定剪枝至 `0.60`。
- **为什么 2025–2026 顶会基线在接触边预测上仍显著落后**：
  1. **NCII (ICLR 2025)** 在 `Direct-Null` 模式下是最强基线（H1 AUROC `0.745`、`OGB-Double` 达 `0.910`），但其一步块级 PointNet 缺少子步扫掠几何与多跳接触传播，在长视界 H5 误差累积导致 AUROC 跌至 `0.583`；此外，其训练态 $h_\phi$ 分类器受模拟置空伪标签噪声影响，在 H1 弱于直接置空偏移。
  2. **Causal-JEPA (ICML 2026)** 的对象级掩码反事实干预（`Mask-CF` `0.673 / 0.412`）显著优于最后一层原始注意力（`0.456 / 0.272`），印证了原论文“掩码诱导因果推理”的机理；但由于缺乏显式稀疏门控与 $\mathrm{SE}(2)$ 接触归纳偏置，动作切换导致的接触重连精度仅 `53.1%`。
  3. **SPARTAN (NeurIPS 2025)** 虽具备最强基线位移拟合（`+45.5%`）并完成 GECO 剪枝，但纯令牌注意力可通过动作令牌中介或全局状态相关完成预测，难以在无几何归纳偏置下将稀疏边精确对齐瞬时物理接触（H1 `0.528 / 0.291`）。
- **局限**：当前为单 seed (`6501`) 评测，NCII/SPARTAN 因官方无公开 GitHub 仓库采用忠实论文复现而非官方脚本，且仿真接触真值为对称无向矩阵、仅验证边存在性而非有向因果真值。
