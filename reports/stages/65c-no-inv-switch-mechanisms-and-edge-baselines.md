# Stage 65c（终稿修订版）：主方法四项 `WhatIf-v9.2 (w/o L_inv)`、原物理规律图保留与分源标注、原论文规格对齐 2025–2026 顶会边接触基线与只读 Codex 复审

> **状态概览（主模型 `ab_v92_no_inv` 与架构全程未改，旧无限优化 manager 保持 PAUSED，全程避开 ECC GPU 4/8）**：
> 1. **主模型与全套只读/控制评测（`ab_v92_no_inv`，四项主目标去掉 $\mathcal{L}_{\mathrm{inv}}$，保留 $\mathcal{L}_{\mathrm{ms}}$，零冒用旧 `+L_inv` 数据）**：
>    - 有效可训练参数量 **`2,593,782`（`2.59M`）**（共享初态检查点保留零梯度未激活的 `inv_act_head` `40,713` 参数，共 `2,634,495`，EMA best step `3200`）。
>    - **世界模型评测**（[loss_ablation_eval_s65.json](../../results/stage65/loss_ablation_eval_s65.json)，2,048 测试根）：H1/H5 被动 PosEff **`+53.92% / +37.17%`**，PosDisp **`+68.55% / +59.33%`**；Overall H1/H5 Disp/Eff **`+90.5% / +89.3%`** 与 **`+92.0% / +41.5%`**；EE H1/H5 **`+93.0% / +92.4%`** 与 **`+96.0%（8域） / +58.2%（7域Eff）`**；Proprio H1/H5 **`+89.7% / +84.0%`** 与 **`+90.1% / +48.4%`**；被动 M-ID / M-ID-$\Delta$（H1）**`+76.38% / +42.90%`**，H5 M-ID-$\Delta$ **`+36.69%`**。
>    - **物理规律与结构审计**（[physical_laws_diag_s65_no_inv.json](../../results/stage65/physical_laws_diag_s65_no_inv.json), [trained_weight_audit_s65_no_inv.json](../../results/stage65/trained_weight_audit_s65_no_inv.json)）：
>      - 零标签接触边发现：H1 AUROC/AP/val-F1 **`0.938 / 0.764 / 0.750`**，H5 **`0.899 / 0.567 / 0.499`**；动作差分兄弟重连 H1 宏平均 **`89.8%`**（汇总 `88.9%`，`n=2,074`）、H5 `70.0%`（汇总 `81.4%`，`n=921`）。
>      - 非对称主动驱动（$\lambda_{\mathrm{asym}}=0$）：汇总 **`94.4%`** 前向定向（`n=8,217` 接触对，均值 `0.286` vs `0.015` = `19.1×`，中位边际 `+0.209`），8 域宏平均 **`88.5%`**（`0.223` vs `0.025` = `9.0×`）；单向断边选择比中位数 **`25.0×` H1 / `33.7×` H5**（均值 `36.2× / 52.5×`）。
>      - 多物体互耦合与垂直支撑：`CW-Stack2` 147 对 `OBJ↔OBJ` 非对称指数收缩至 **`0.402`**（较主动推动对称 `1.99×`）；`OGB-Double` 488 几何堆叠步下层$\to$上层定向 **`70.3%`**（`1.53×`）。
>      - 零捷径与对称性审计：全 2,048 根置零接触门控后被动 18D 反事实差严格 **`max|Δ| = 0.0`**；`PRO→OBJ ≡ 0.0`（1,792 根）；训练前物体置换等变误差 `1.19e-7`；25 子步条件 $\mathrm{SE}(2)$ 诊断（零动作、置零指定 $\mathcal{M}_{\mathrm{kin}}$ 头）最大物体位置误差 **`1.44e-4`**。
>    - **全套三协议控制重测（纯 `ab_v92_no_inv` 权重，相同预算/种子，零冒用旧 `+L_inv` 控制结果）**：
>      - **Protocol 1 Adapted CEM（256 cases）**（[protocol1_fork25_ab_v92_no_inv.json](../../results/stage65/protocol1_fork25_ab_v92_no_inv.json)）：**`55.47%`** EarlyStop 成功率（距离缩减 `+65.2%`，**8/8 域全胜**所有外部基线，较 CF-JEPA `23.05%` / Fork-JEPA `19.92%` / LeWM `19.53%` 提升 **`2.41×–2.84×`**；注：PushT/OGB-Single/OGB-Double 分别复用 `5/10/14` 条独立源轨迹的不同根窗）。
>      - **Protocol 1 Vanilla Upstream CEM（128 cases）**（[protocol1_fork25_ab_v92_no_inv_vanilla_cem.json](../../results/stage65/protocol1_fork25_ab_v92_no_inv_vanilla_cem.json)）：**`28.12%`**（`2.00×–3.00×` 基线）。
>      - **Protocol 2 CF Rewind & Replan（384 events）**（[protocol2_cf_rewind_ab_v92_no_inv.json](../../results/stage65/protocol2_cf_rewind_ab_v92_no_inv.json)）：One-Shot **`52.60%`**、Retry-2 **`61.72%`**、Retry-3 **`64.32%`**、Replan-3 **`39.84%`**（超越后见之明 CF-JEPA Eq.6$^*$ `38.54% / 46.61% / 51.82% / 25.00%‡`；注：CF-JEPA Replan-3 始终运行在 prospective 模式；PushT/OGB-Single/OGB-Double 分别来自 `6/15/13` 条独立源轨迹）。
>      - **Protocol 3 `Block-CF-CAPPO`（256 test episodes，600 AWR + 128 online eps）**（[protocol3_official_cappo_ab_v92_no_inv.json](../../results/stage65/protocol3_official_cappo_ab_v92_no_inv.json)）：Zero-Search Pure Policy **`5.47% / 4.69%`**（`24.3 ms/blk`，`1.75×` SAC+HER、`3.50×–4.67×` WM 基线）；`+H=3 CF-MPPI` **`15.62% / 10.94%`**（`486.3 ms/blk`，**`5.00×`** SAC+HER、`10.0×–20.0×` WM 基线；`FetchPush 59.4%/40.6%`、`OGB-Single 46.9%/46.9%`、`FetchSlide 15.6%`、`CW-Push 3.1%` 落后 SAC+HER `12.5%` 与 CF-JEPA `6.2%`；`CW-Stack2` 唯一正回报 `+1.18 / +2.23` vs 基线 `-8.18..-1.57`）。
>      - *诚实对照与测试暴露披露*：旧 5 项 `+\mathcal{L}_{\mathrm{inv}}` 消融组单 seed 验证集综合分（`0.5098` vs `0.5030`）与控制端得分（`58.20% / 64.58% / 22.27%`）略高于 4 项主方法，因此将主线切至四项目标具有测试知情背景；4 项主方法停用训练目标中的 $\mathcal{L}_{\mathrm{inv}}$（共享初态检查点中的 `inv_act_head` 保持零梯度未激活、推理跳过）并在全部三套协议上全面击败所有外部基线。
> 2. **原物理规律发现图保留与分源标注（`paper_icml/figures/mechanisms.pdf`，正文 Fig. 3）**：
>    - 完整保留原稿 2×3 物理机制图 + 方向边际直方图科学内容，通过顶部横幅与虚线严格区分历史与当前来源：左侧 `(a,d)` `BallsCF/CollisionCF`（峰值图 `n=1,946`、直方图 `n=2,872`、中位数 `-0.02`）与 `(b,e)` `CoPhy` 5-block towers（gap-1/2 峰值 `n=4,068/2,344`、直方图全量 `n=10,245/10,245` 零截断显示于 `[-0.15, 0.60]`、`97.6%` forward）来自旧 pre-v9.2 OOD 物理套件，附 Stage 65 `w/o L_inv` 校验徽章（`CW-St2 asym 0.40, 1.99× sym.`；`OGB-Dbl 70.3% fwd, n=488`）；右侧 `(c,f)` 为全新重测的 Stage 65 `ab_v92_no_inv` 主动驱动（全量 `n=8,217` 接触对）。
> 3. **针对 Codex 审计的实质性修复：按原论文规格对齐重实现 NCII 与 SPARTAN（`FROZEN_SPEC_V2`），保留旧 v1 适配版且绝不覆盖溯源**（[graph_edge_baselines_s65.json](../../results/stage65/graph_edge_baselines_s65.json)，v2 重跑前快照归档 [graph_edge_baselines_s65_v1_adapted_archive.json](../../results/stage65/graph_edge_baselines_s65_v1_adapted_archive.json)——该归档含事后元数据修订，但全部 2,016 项指标与重测结果 `max_diff=0.00e+00`）：
>    - **NCII (ICLR 2025, `arXiv:2505.03172`, `edge_bl_ncii_paperspec_s65.pt`, `3.40M`)**：对齐原论文 Table 4 宽度 (`enc_dim=512`, `3×512` LeakyReLU)、Table 5（18D 对角高斯纯 NLL 无 MSE 锚点、`var_floor=0.001`、`eps_null=1.0`、`lr=1e-4`；`Adam` 优化器见论文 RL 超参表）与 App. D 模拟被动置空，并如实披露状态空间适配细节：采用批内底部 10% 低被动似然可动节点的 `20%/80%` 重要性加权（近似 App. D 的 ~20% 过采样，Eq. 4 BCE 不施加额外正类倍率 `pos_weight=1` 但保留逐节点权重）、前向 $f_\theta$ 用最大池化 PointNet 而 $h_\phi$ 用成对分类器、自预测被动通道中 EE 节点保留动作特征（被动 OBJ/STATIC 严格置零）。训练 12,000 步（初始 8,000 步仅在验证集观察尚未完全收敛后延长至 12,000 步，期间未做任何 v2 测试评估），仅按全验证集开环 MSE 选模（step 12,000，`val_mse=0.1419`）。Direct-Null 达 H1 **`0.730 / 0.477 / 0.512`**（`65.4%` 重连）、H5 **`0.610 / 0.256 / 0.247`**；$h_\phi$ 达 H1 `0.531 / 0.318 / 0.422`、H5 `0.537 / 0.168 / 0.231`（H1 动力学 `+35.2% / +12.9%`）。
>    - **SPARTAN (NeurIPS 2025, `arXiv:2411.06890`, `edge_bl_spartan_dense_ref_s65.pt` & `edge_bl_spartan_paperspec_s65.pt`, `6.17M`)**：对齐原论文 Sec. 3.1（Eqs. 3–5：可微 Gumbel-softmax 松弛伯努利邻接采样、精确 Eq. 4 `soft_attn * A_ij`、多层路径矩阵 $\bar{A}=\prod_\ell (A^{(\ell)}+I)$）、Sec. 3.3（Eq. 6：纯 $|\bar{A}|$ 稀疏惩罚）、App. A.1 **Table 3**（arXiv v3：`d_model=512`, 3 层, 每层 3×512 MLP 对应 Interventional Pong 配置［CREATE 为 1024］, `Adam lr=5e-5`），以及 App. A.2（Eq. 7 全连接参考模型 GECO：先训 10,000 步全连接参考 Transformer 得 $\tau_{\mathrm{fc,val}}=0.0967$，分域等权单步误差 $\tau_{\mathrm{fc,val\_1step}}=0.3898$、16 批/域训练参考 $\tau_{\mathrm{fc,train\_1step}}=0.3551$，取 $\tau=\max(0.3551, 0.3898)=0.3898$，而训练 `loss_dyn` 在均衡批内对可动节点汇总求均）。如实披露 Table 3 未指定及超出 Eqs. 3–5 的实现选择：4 注意力头、GELU 激活、门控 logit 对 4 头缩放点积取均值并加可学习标量 `gate_bias`、训练期直通（ST）Gumbel-Sigmoid 估计器、评估期确定性**硬二值门控阈值** $A_{ij}=\mathbb{I}[p_{ij}>0.5]$；稀疏 GECO 步数在初始 10,000 步纯验证曲线显示刚进入剪枝后延长至 20,000 步（零 v2 测试评估）；受 Eq. 7 启发的纯验证集选模采用论文未规定的 `+5%` 验证 MSE 容差（`val_mse <= 1.05 * tau_fc_val = 0.1015`，彻底消除训练小批密度与 `best_val_mse` 误标），选中 step 11,500（`selected_val_mse=0.0985`，全验证集硬路径密度由初始 step 500 的 `2.30` / 峰值 step 3,500 的 `3.04` / step 6,000 的 `2.94` 剪枝至 `0.153`，活跃边率 `12.3%`；若不加该 5% 容差，则选出 step 10,500 的最小验证 MSE `0.0946`、密度 `0.712`）。硬门控推演下的连续软路径计分 `Soft-Path`（$\bar{A}^{\mathrm{prob}}=\prod_\ell(P^{(\ell)}+I)$，可超过 1，非 `[0,1]` 概率）达 H1 **`0.681 / 0.418 / 0.488`**（较旧 v1 提升 `+0.153 / +0.127 / +0.083`，`56.4%` 重连，动力学跃升至 **`+52.0% / +33.6%`**，超越 Causal-JEPA）、H5 **`0.641 / 0.207 / 0.235`**；精确 Eq. 5 整数硬路径矩阵 `Hard A_bar` 达 H1 `0.583 / 0.346 / 0.424`（无阈值 $\bar{A}^{\mathrm{hard}}\ge 1$ F1 `0.377`）、H5 `0.527 / 0.174 / 0.228`（无阈值 F1 `0.194`）。
>    - **Causal-JEPA (ICML 2026, `arXiv:2602.11389`, `edge_bl_cjepa_s65.pt`, `2.93M`)**：明确区分官方原样复用的 `galilai-group/cjepa` 预测器主干（`NonCausalTransformer`、`MaskedSlot_AP_Predictor`）与定制组件（Stage 65 实体/本体/动作槽编码与实体解码器、未来动作槽注入、混合解码状态+隐空间 JEPA 损失，绕过上游掩码态 `attention_probing()` 的直接无掩码末层自注意力探针 `Attn`，以及跨全部 18 维标准化实体状态通道计算 RMS 偏移的槽掩码干预探针 `Mask-CF`）。
>    - **核心对比结论**：对比纠偏后的原论文规格主基线（NCII 3.40M、SPARTAN 6.17M、Causal-JEPA 2.93M），仅 `2.59M` 活跃参数的 `WhatIf-v9.2 (w/o L_inv)` 在 **8/8 域 H1 AP** 与 **7/8 域 H5 AP** 上领先（仅在稀疏 `CW-Pick` H5 AP 上略逊于原规格 NCII Direct-Null `0.467 vs 0.506`，而该域对 NCII Direct-Null 领先 AUROC `0.849 vs 0.779`［SPARTAN Soft-Path 达 `0.854`］与 val-F1 `0.090 vs 0.022`，8 域宏平均 H5 AP `0.567 vs 0.256`）；若将保留的早期 v1 适配版也一并计入外部比较集，则 `WhatIf` 领先 **8/8 域 H1 AP** 与 **6/8 域 H5 AP**（另在 `CW-Stack2` H5 AP 上略低于 v1 NCII Direct-Null `0.049 vs 0.054`）。
>    - **历史测试暴露与冻结时间线诚实披露**：不声称 Stage 65 冻结测试集“零暴露”；明确保留并披露此前 v1 适配基线测试记录（含 SPARTAN v1 选模变更前 step 1200 的测试读数 H1 `0.555/0.321/0.403`、H5 `0.649/0.175/0.258`，且 SPARTAN v1 选模在 `+8%` 最小验证 MSE 容差内使用训练小批稀疏度作为例外，其余所有 v2 与非 SPARTAN-v1 运行均严格纯验证集选模，全部模型 F1 阈值均严格在验证集校准）与主线 4/5 项切换背景；对本次 v2 重跑，架构、目标与可执行选模规则（保存于检查点 `ckpt["selection_rule"]` 及结果 JSON 的 `meta.<method>.selection_rule`）在训练前锁定，训练步数在纯验证集曲线检查后由 8k/10k 延至 12k/20k，可执行设置在统一 v2 测试评估前冻结（`FROZEN_SPEC_V2.spartan_paperspec.selection_outcome_note` 中的结果解释注释为事后补充）。

![Restored and Refined Physical Law Discovery Figure](./assets/65c-mechanisms-no-inv.png)

![Stage 65c Three-Panel Results Overview (ab_v92_no_inv)](./assets/65c-results-overview-no-inv.png)

![Stage 65c Per-Domain Physical Laws (ab_v92_no_inv)](./assets/65c-physical-laws-no-inv.png)

---

## 一、主方法 `ab_v92_no_inv` 全套控制协议重测结果（零冒用旧 `+L_inv`）

| 协议与指标 | `WhatIf-v92 (w/o L_inv)`（主模型） | CF-JEPA (Prosp. / Eq.6$^*$) | LeWM | Fork-JEPA | SAC+HER |
|---|---:|---:|---:|---:|---:|
| **P1 Adapted CEM** (256 cases, EarlyStop / DistRed) | **55.47%** (`+65.2%`, **8/8 域胜**) | 23.05% (`+40.3%`) | 19.53% (`+35.9%`) | 19.92% (`+36.8%`) | — |
| **P1 Vanilla Upstream CEM** (128 cases, `0.0` parity) | **28.12%** (`2.00×–3.00×`) | 12.50% | 14.06% | 9.38% | — |
| **P2 One-Shot / Retry-3 / Replan-3** (384 events) | **52.60% / 64.32% / 39.84%** | 38.54% / 51.82% / 25.00%$^\ddagger$ | 39.32% / 48.96% / 23.96% | 33.85% / 45.31% / 21.88% | — |
| **P3 Block-CF-CAPPO Pure** (SubAny / Final, ms/blk) | **5.47% / 4.69%** (`24.3ms`) | 1.56% / 0.78% (`4.4ms`) | 1.17% / 0.39% (`12.2ms`) | 1.17% / 0.78% (`3.1ms`) | 3.12% / 0.00% (`12.9ms`) |
| **P3 + $H{=}3$ CF-MPPI** (SubAny / Final, ms/blk) | **15.62% / 10.94%** (`486.3ms`, **`5.00×`** SAC) | 1.56% / 0.78% (`82.7ms`) | 1.17% / 0.78% (`173.9ms`) | 0.78% / 0.78% (`101.3ms`) | N/A |

---

## 二、2025–2026 顶会边接触预测基线（原论文规格对齐重实现 + 保留旧 v1 适配溯源）

### 1. 论文核实、规格对齐与组件披露

| 方法 | 会议年份与准确出处 | 实现规格、官方/定制边界与纯验证选模规则 | 参数量 |
|---|---|---|---:|
| **WhatIf-v9.2 (w/o $\mathcal{L}_{\mathrm{inv}}$, Main)** | Stage 65 四项主模型（`wm_s65_ab_v92_no_inv.pt`） | 原生 7 实体 + 动作块分层不相交图（`2.59M` 活跃参数；`2.63M` 共享初态检查点；验证集选模 EMA step 3200） | 2.59M |
| **NCII (paper-spec-aligned)** | Chuck et al., *Null Counterfactual Factor Interactions for Goal-Conditioned Reinforcement Learning*, **ICLR 2025** (`arXiv:2505.03172`) | 无公开 GitHub 仓库，OpenReview 附件 (`2uPZ4aX1VV`) 受反爬验证阻断。对齐 Table 4 宽度 (`512` 编码 + `3×512` LeakyReLU；前向 $f_\theta$ 用最大池化 PointNet，$h_\phi$ 用成对分类器；被动自预测中 EE 保留动作特征，OBJ/STATIC 严格置零)、Table 5（18D 纯高斯 NLL 无 MSE 锚点、`var_floor=0.001`、`eps_null=1.0`、`lr=1e-4`；`Adam` 见论文 RL 超参表）及 App. D（模拟被动置空 + 批内底部 10% 低被动似然节点 `20%/80%` 重要性加权 + `pos_weight=1` Eq. 4 BCE）。12,000 步（8k 验证检查后延至 12k），仅按全验证集开环 MSE 选模（step 12,000，`val_mse=0.1419`）。同时评测 $h_\phi$ 与前瞻 `Direct-Null` 3D 位移偏移。 | 3.40M |
| **SPARTAN (paper-spec-aligned)** | Lei, Schölkopf, Posner, *SPARTAN: A Sparse Transformer World Model Attending to What Matters*, **NeurIPS 2025** (`arXiv:2411.06890`) | 无公开官方 GitHub 仓库。对齐 Sec. 3.1（Eqs. 3–5：可微 Gumbel-softmax 松弛伯努利邻接采样、精确 Eq. 4 `soft_attn * A_ij`、多层路径矩阵 $\bar{A}=\prod_\ell (A^{(\ell)}+I)$）、Sec. 3.3（Eq. 6：纯 $|\bar{A}|$ 稀疏惩罚）、App. A.1 **Table 3**（arXiv v3：`d_model=512`, 3 层, 每层 3×512 MLP 对应 Interventional Pong［CREATE 为 1024］, `Adam lr=5e-5`）与 App. A.2（Eq. 7：10,000 步全连接参考模型 `edge_bl_spartan_dense_ref_s65.pt` 得 $\tau_{\mathrm{fc,val}}=0.0967$，分域等权参考 $\tau=\max(0.3551, 0.3898)=0.3898$，稀疏 GECO 在 10k 验证检查后延至 20k 步）。Table 3 未指定及超出 Eqs. 3–5 的实现选择：4 头、GELU 激活、门控 logit 取 4 头缩放点积均值加可学习 `gate_bias`、训练期 ST Gumbel-Sigmoid 估计器与评估期确定性**硬二值门控阈值** $A_{ij}=\mathbb{I}[p_{ij}>0.5]$。受 Eq. 7 启发的纯验证集选模规则含 `+5%` 验证 MSE 容差（`val_mse <= 1.05*tau_fc_val=0.1015`）选中 step 11,500（`selected_val_mse=0.0985`, 硬路径密度由初始 `2.30`/峰值 `3.04`/step 6k `2.94` 降至 `0.153`, 活跃边率 `12.3%`；无 5% 容差时选 step 10,500 `min_val_mse=0.0946`, 密度 `0.712`）。同一次硬门控推演同时评测连续软路径计分 `Soft-Path`（可超过 1）与精确整数 `Hard A_bar`。 | 6.17M |
| **Causal-JEPA (C-JEPA)** | Nam, Le Lidec, Maes, LeCun, Balestriero, *Causal-JEPA: Learning World Models through Object-Level Latent Interventions*, **ICML 2026** (`arXiv:2602.11389`) | **官方主干**：原样复用 `galilai-group/cjepa` `src/cjepa_predictor.py` 的 `NonCausalTransformer` 与 `MaskedSlot_AP_Predictor`（`cjepa_official_predictor.py`）。**定制组件**：Stage 65 实体/本体/动作槽编码与实体解码器、未来动作槽注入、混合解码状态+隐空间 JEPA 损失、绕过上游掩码态 `attention_probing()` 的直接无掩码末层自注意力探针 `Attn` 及跨全部 18 维标准化实体状态计算 RMS 偏移的槽掩码干预探针 `Mask-CF`。全验证集 min MSE 选模（step 1800，`val_mse=0.2360`）。 | 2.93M |
| *保留历史适配版 v1（不覆盖溯源）* | `edge_bl_ncii_s65.pt`、`edge_bl_spartan_s65.pt`；归档 [graph_edge_baselines_s65_v1_adapted_archive.json](../../results/stage65/graph_edge_baselines_s65_v1_adapted_archive.json) | `NCII v1` (`1.74M`, `var_floor=0.02`, `lr=3e-4`, MSE 锚点, 封顶正类权重) 与 `SPARTAN v1` (`2.76M`, 软评估门、混合对数路径/门控惩罚、`1.06×` step-600 稀疏 EMA、`+8%` 最小验证 MSE 容差内按训练批稀疏选模 step 3000 `val_mse=0.1117` vs 披露历史暴露 step 1200 `val_mse=0.1078` H1 `0.555/0.321/0.403`, H5 `0.649/0.175/0.258`) 完整保留在 JSON `*_adapted_v1` 字段与附录表 12 中（归档含事后元数据修订，全部 2,016 项数值 `max_diff=0.00e+00`）。 | 1.74M / 2.76M |

### 2. 八域宏平均结果（冻结 Stage 65 测试集 2,048 根，单 Seed `6501`，零接触标签训练）

| Method | Params | H1 AUROC | H1 AP | H1 F1 (val-$\tau$) | H1 Rewire | H5 AUROC | H5 AP | H5 F1 (val-$\tau$) | H1 Pass. Disp / Eff $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **WhatIf-v9.2 (w/o $\mathcal{L}_{\mathrm{inv}}$, Main)** | 2.59M | **0.938** | **0.764** | **0.750** | **89.8%** | 0.899 | 0.567 | **0.499** | **+68.6% / +53.9%** |
| WhatIf-v9.2 ($+\mathcal{L}_{\mathrm{inv}}$, Ablation) | 2.63M | 0.936 | 0.759 | 0.738 | 90.0% | **0.914** | **0.575** | 0.490 | +68.4% / +53.7% |
| NCII Direct-Null (ICLR 2025, spec) | 3.40M | 0.730 | 0.477 | 0.512 | 65.4% | 0.610 | 0.256 | 0.247 | +35.2% / +12.9% |
| NCII $h_\phi$ (ICLR 2025, spec) | 3.40M | 0.531 | 0.318 | 0.422 | 53.1% | 0.537 | 0.168 | 0.231 | +35.2% / +12.9% |
| SPARTAN Soft-Path (NeurIPS 2025, spec) | 6.17M | 0.681 | 0.418 | 0.488 | 56.4% | 0.641 | 0.207 | 0.235 | +52.0% / +33.6% |
| SPARTAN Hard $\bar{A}$ (NeurIPS 2025, spec)$^\dagger$ | 6.17M | 0.583 | 0.346 | 0.424 | 13.7% | 0.527 | 0.174 | 0.228 | +52.0% / +33.6% |
| Causal-JEPA Mask-CF (ICML 2026, official backbone + custom) | 2.93M | 0.673 | 0.412 | 0.471 | 53.1% | 0.604 | 0.185 | 0.240 | +44.0% / +28.5% |
| Causal-JEPA Attn (ICML 2026, unmasked custom probe) | 2.93M | 0.456 | 0.272 | 0.392 | 46.5% | 0.571 | 0.174 | 0.245 | +44.0% / +28.5% |
| *NCII Direct-Null (earlier adapted v1, preserved)* | *1.74M* | *0.745* | *0.496* | *0.512* | *64.1%* | *0.583* | *0.201* | *0.247* | *+42.7% / +21.5%* |
| *NCII $h_\phi$ (earlier adapted v1, preserved)* | *1.74M* | *0.568* | *0.321* | *0.442* | *50.9%* | *0.649* | *0.180* | *0.256* | *+42.7% / +21.5%* |
| *SPARTAN (earlier adapted v1, step 3000, preserved)* | *2.76M* | *0.528* | *0.291* | *0.405* | *49.2%* | *0.560* | *0.162* | *0.223* | *+45.5% / +23.7%* |
| *SPARTAN v1 (disclosed historical step 1200 readout)* | *2.76M* | *0.555* | *0.321* | *0.403* | *—* | *0.649* | *0.175* | *0.258* | *—* |

> $^\dagger$ SPARTAN Hard $\bar{A}$ 无阈值精确 Eq. 5 二值图决策（$\bar{A}^{\mathrm{hard}}_{ij}\ge 1$）宏平均 F1 为 H1 `0.377` / H5 `0.194`（精确率 `0.397/0.186`，召回率 `0.496/0.322`）。

- **科学口径界定**：仿真器接触真值 `gt_contact_fut` 是**对称无向接触矩阵**，仅用于评测**接触边存在性 / 交互结构恢复**（及验证集 F1 阈值校准、重连与定向统计），**不能单独证明有向因果真值**；有向方向行为由非对称主动驱动边际、单向断边干预、垂直堆叠下层$\to$上层支撑与兄弟分支动作重连独立探测。
- **诚实局限**：单 seed (`6501`) 评测；NCII 与 SPARTAN 均无官方公开 GitHub 代码库（NCII OpenReview 附件受反爬挑战阻断），因此基于发表论文规格对齐实现并如实披露上述适配细节；冻结 Stage 65 测试集存在前述如实披露的历史暴露；多 seed 置信区间与 v9.2 在弹性碰撞/叠塔套件上的直接评测留作后续工作。
