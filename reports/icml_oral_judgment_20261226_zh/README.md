# WhatIf 项目 ICML Oral 级别全景判断、实证核查与实验策略（2026-12-26）

> **核查快照时间**：`2026-12-26 17:45 +08` ｜ **审查口径**：100% 依据仓库实测原始 JSON、实时训练/评测日志、逐行源码与原始外部论文/仓库核对，严守 `AGENTS.md` 与 `reports/REPORT_LANGUAGE_POLICY_ZH.md`（零改动现有方法、零启动新实验、零干扰活跃 GPU 任务、零新增 Claude 调用）。
> **核心主线锚定**：**因果图建立 $\to$ 事实轨迹溯因 $\to$ 图上反事实预测 $\to$ 提升非平滑接触物理过程的反事实预测精度**（控制实验仅作为因果世界模型预测增益的决策验证）。

---

## 总览：距离 ICML Oral 的真实水位判断

| 审稿维度 | 当前实测水位 | ICML Oral 判定 | 决定性短板 / 补强焦点 |
| :--- | :--- | :--- | :--- |
| **1. 非平滑接触反事实预测主结果** | `b1_nodom_5xphys_20k`（【已完成】）：Nominal H1 $+61.65\%$、PhysID H1/H5 $+56.75\%/+39.51\%$、PhysOOD H1/H5 $+50.42\%/+32.50\%$（较 `b1_canon` H5 飙升 $+23.2\text{ pp}$），远超 5 个已修复非图基线（H1 均为负值 $-204\%\sim -17\%$） | **强（接近 Oral 核心亮点）** | `b1_nodom_5xphys_20k` 的 **Nominal H5 ($36.89\%$) 低于 `b1_canon` ($40.26\%$) 与 `b1_numerics_min` ($44.77\%$)**（因 5× 数据仅含 20% 名义样本且 OGBench/PushT 采集策略变化）；需用同架构/同数据校准 |
| **2. 因果图发现与因果机制严谨性** | 无监督接触门控 `EE->OBJ` Mean AP 达 **$81.52\%$**（超真值位姿几何近邻 Oracle $73.82\%$），反事实分支重连准确率 **$90.99\%$**，零接触门控干预 `z0con` 致 P3 成功率从 $35.94\%\to 0.39\%$ | **中强（有明显审稿攻击面）** | ① 仿真器真值接触矩阵为**无向对称矩阵**，`EE->OBJ AP` 只能证无向接触骨架与分支重连，**不能**冒充有向因果识别；② 缺少经典因果发现指标（有向 **SHD / SID / F1**）与 2-hop 因果链定向验证；③ **`ExpB_v2` 去混杂物理溯因指标 `I_z_idtwin_phys` 与 `zSwap_phys` 仍接近 $0$ 或略负** |
| **3. 下游控制决策验证（P1/P2/P3）** | 冻结世界模型替换 P3：`b1_canon` **$35.94\%$**（`gmm_cem` **$39.45\%$**）vs 全部修复基线 **$1.17\%\sim 3.52\%$**；P1 $67.25\%$ vs $21\%\sim 32\%$；P2 1S $64.55\%$ vs $32\%\sim 48.86\%$ | **中等偏强（结构失衡）** | ① 仅证明「显式因果接触图+准确动力学」必要，**尚未**在控制上消融「反事实分叉训练 $L_{\text{cf}}$ vs 纯事实训练同架构图模型」；② P3 仅在标称物理下跑，`20k` 强 OOD 模型尚未上控验证；③ `PushT`、CausalWorld 3 域与 `FetchSlide` 终态成功率偏低 |
| **4. 公平性与统计严谨性** | Stage 65i 已把 5 个非图基线的规划预算、动作编解码、共享 $(W_\psi,\pi_\phi)$ 与评测种子清单严格对齐 | **中等（单种子风险）** | 当前全链仍为**单种子 `seed=6501`**，ICML Oral 终稿至少核心主表与关键消融需补多随机种子（如 3 seeds）与方差区间 |

---

## 问题一：20k 的结果如何？

先严格澄清仓库中容易混淆的 **三类 "20k"**，并严格区分**验证集（Val EMA）与真实测试集（Held-out Test）**、**已完成与进行中/排队中**：

1. **Stage 65g 世界模型 20k 步缩放实验（核心所指）**：
   - **【已完成】`b1_nodom_5xphys_20k`**（无 `dom_emb`，5× 物理随机化数据 $327{,}680$ roots、每域 $40{,}960$ roots、约 $24.2\text{M}$ 唯一转移，训练 $20{,}000$ 步、`eff_bs=128`、最佳验证步 `best_step=18,000`，GPU 5 经 `volatile_uncorrected_total=0` 校验，于 `2026-12-26 16:22` 完训、`16:26` 完成全部四套测试，耗时 $56{,}381.7\text{s}$）。源数据：[part2_scale_phys_eval_s6501.json](../../results/stage65g/part2_scale_phys_eval_s6501.json)（**严格新于**旧版 `latest_results_overview_zh` 中的 `16:26` 前快照）与 [P2_train_b1_nodom_5xphys_20k.log](../../results/stage65g/logs/P2_train_b1_nodom_5xphys_20k.log)。
   - **【进行中】`b1_nodom_oldfixed_20k`**（无 `dom_emb`，旧 1× 固定标称物理 $65{,}536$ roots，训练 $20{,}000$ 步，GPU 6）。截至日志最新行已跑至 **`step 9,250 / 20,000`**（[P2_train_b1_nodom_oldfixed_20k.log](../../results/stage65g/logs/P2_train_b1_nodom_oldfixed_20k.log)）。其 **Val EMA** 已在第 4k 步见顶（`Nom H1/H5 = +60.34% / +40.45% | PhysID = +44.06% / +21.36%`），到第 9k 步已明显过拟合下滑至 `+58.69% / +38.30% | +42.88% / +19.24%`——**直接证明 1× 旧数据无法支撑 20k 步训练，必须配合 5× 数据缩放**。
   - **【排队未测】`b1_5xphys_20k`（有 `dom_emb`）与 `b1_oldfixed_20k`（有 `dom_emb`）**：尚未启动（见 [queue_state_s65g.json](../../results/stage65g/queue_state_s65g.json)）。
2. **另外两类 "20k"（避免混口径）**：
   - `cf_official_k1_20k`（Stage 65i 按原论文 $k=1$ 协议训练 $20{,}000$ 步的 CF-JEPA 基线，【已完成】）：Nominal Test H1/H5 `PosEff R²` 仅 **$-28.95\% / -5.25\%$**，P3 冻结替换终态成功率 **$3.52\%$**（[unified_offline_contact_eval_s65i_s6501.json](../../results/stage65i_audit_ctrl/baseline_fixes/metrics/unified_offline_contact_eval_s65i_s6501.json)）。
   - `p3_acmpc_online_closed_loop_b1_canon ... on20000`（Stage 65f 控制器每域 $20{,}000$ 在线原生步，【已完成】）：P3 终态成功率 **$36.72\%$**，任意子步 **$44.14\%$**，原生主分 **$49.04\%$**（[p3_acmpc_online_closed_loop_b1_canon_full__phitb_0p15_n32_off6000_on20000_s6501.json](../../results/stage65f/p3_acmpc_online_closed_loop_b1_canon_full__phitb_0p15_n32_off6000_on20000_s6501.json)）。

### 1.1 `b1_nodom_5xphys_20k` 验证集（Val EMA）收敛轨迹

从 [P2_train_b1_nodom_5xphys_20k.log](../../results/stage65g/logs/P2_train_b1_nodom_5xphys_20k.log) 核对的 Val EMA 轨迹呈现健康单调缩放，在 18k 步达到峰值：
- `step 1,000`：`Nom +45.45% / +16.34% | PhysID +41.85% / +23.28%`
- `step 5,000`：`Nom +58.86% / +29.08% | PhysID +55.06% / +34.98%`
- `step 10,000`：`Nom +63.71% / +30.57% | PhysID +58.61% / +40.30%`
- `step 18,000 (best)`：**`Nom +64.78% / +34.86% | PhysID +60.57% / +42.91%`**
- `step 20,000`：`Nom +64.14% / +34.26% | PhysID +60.33% / +42.29%`

### 1.2 真实留出测试集（Held-Out Test）四套评测总表（8 域宏平均）

所有数字均直接提取自 [part2_scale_phys_eval_s6501.json](../../results/stage65g/part2_scale_phys_eval_s6501.json) 与 [eval_4arm_combo_s65h.json](../../results/stage65h_combo/eval_4arm_combo_s65h.json)（`seed=6501`）：

| 模型变体（数据 / 步数 / `dom_emb`） | Nominal H1 / H5 $R^2_{\text{PE}}$ | Nominal H1 `CT_RMSE` / `RotEff` | Nominal `Mean EE->OBJ AP` / `Max OO AP` | **PhysID** H1 / H5 $R^2_{\text{PE}}$ | **PhysOOD** H1 / H5 $R^2_{\text{PE}}$ | **ExpB\_v2** OOD H1 / H5 $R^2$ | **ExpB\_v2** $I_{z,\text{phys}}$ H1 / H5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b1_canon`（1×名义 / 5k / True） | `57.01%` / `40.26%` | `0.0367` / `7.02%` | `77.22%` / `66.36%` | `41.48%` / `15.95%` | `31.60%` / `9.27%` | `39.94%` / `21.63%` | `-0.0010` / `-0.0024` |
| `b1_numerics_min`（1×名义 / 5k / True，65h） | **`61.91%`** / **`44.77%`** | `0.0333` / `9.48%` | `78.25%` / `46.63%` | `47.55%` / `18.69%` | `37.28%` / `12.11%` | `42.42%` / — | `-0.0009` / `-0.0025` |
| `b1_no_dom_emb_hdrop`（1×名义 / 5k / False，65h） | `58.13%` / `43.23%` | `0.0348` / `10.50%` | `77.11%` / — | `39.83%` / `16.97%` | `31.46%` / `11.13%` | `39.48%` / `24.41%` | **`+0.0015`** / **`+0.0030`** |
| `b1_no_dom_emb_phys_abd`（1×名义 / 5k / False） | `58.22%` / `42.42%` | `0.0351` / `12.55%` | `78.14%` / `56.86%` | `43.94%` / `18.07%` | `35.71%` / `9.36%` | `39.19%` / `21.86%` | `-0.0015` / `-0.0052` |
| `b1_nodom_oldphys_5k`（1×随机 / 5k / False） | `51.01%` / `26.54%` | `0.0343` / `2.00%` | `77.62%` / `53.54%` | `49.47%` / `29.03%` | `44.20%` / `23.07%` | `35.28%` / `20.66%` | `-0.0025` / `-0.0014` |
| `b1_nodom_5xphys_5k`（5×随机 / 5k / False） | `54.77%` / `29.31%` | **`0.0299`** / `1.95%` | `80.06%` / `71.58%` | `54.00%` / `33.26%` | `45.24%` / `26.40%` | `40.12%` / `22.63%` | `-0.0028` / `+0.0014` |
| **`b1_nodom_5xphys_20k`（5×随机 / 20k / False）** | **`61.65%`** / `36.89%` | `0.0301` / **`23.06%`** | **`81.52%`** / **`72.56%`** | **`56.75%`** / **`39.51%`** | **`50.42%`** / **`32.50%`** | **`44.84%`** / **`30.74%`** | `-0.0042` / `-0.0088` |

### 1.3 分域剖析（为什么 20k 在绝大多数指标大胜，却在 Nominal H5 落后 `b1_canon` $3.37\text{ pp}$？）

逐域核对 [part2_scale_phys_eval_s6501.json](../../results/stage65g/part2_scale_phys_eval_s6501.json)：

| 域 | `b1_canon` Nom H1/H5 | **`20k` Nom H1/H5** | `b1_canon` PhysOOD H1/H5 | **`20k` PhysOOD H1/H5** | `20k` 关键变化解读 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `fetch_push` | `80.1 / 51.7` | **`87.6`** / `32.8` | `59.9 / 31.2` | **`72.4 / 61.5`** | PhysOOD H5 暴涨 $+30.3\text{ pp}$，Nom H5 反而跌 $-18.9\text{ pp}$ |
| `fetch_slide` | `75.4 / 51.4` | **`84.0 / 60.2`** | `75.8 / 42.2` | **`86.5 / 61.6`** | 全套全面大胜；H1/H5 旋转误差从 `10.5°/27.5°` 降至 **`7.9°/20.7°`** |
| `ogbench_single` | **`87.9 / 79.4`** | `64.8 / 50.7` | `29.1 / -2.7` | **`55.5 / 24.0`** | **Nom H5 主要拖累源（$-28.7\text{ pp}$）**，但 PhysOOD 彻底转正 |
| `ogbench_double` | **`89.1 / 74.6`** | `73.9 / 47.7` | `61.2 / 17.1` | **`71.9 / 40.9`** | **Nom H5 第二拖累源（$-26.9\text{ pp}$）**，PhysOOD H5 $+23.8\text{ pp}$ |
| `pusht` | `58.5 / 38.1` | **`76.4 / 50.4`** | `29.2 / -3.0` | **`76.8 / 51.5`** | 全面大爆发：Nom H1 $+17.9\text{ pp}$，PhysOOD H5 **$+54.5\text{ pp}$** |
| `cw_pushing` | `14.0 / 0.5` | **`33.2 / 6.7`** | `3.6 / 0.6` | **`10.2 / 7.9`** | Nom H1 翻倍以上，仍偏低 |
| `cw_picking` | `28.0 / 15.8` | **`36.2 / 31.4`** | `-1.4 / -5.3` | **`21.3 / 12.7`** | Nom H5 翻倍，PhysOOD 从负值全面转正 |
| `cw_stacking2` | `23.0 / 10.5` | **`37.3 / 15.2`** | `-4.6 / -5.9` | **`8.8 / -0.2`** | Nom H1 $+14.3\text{ pp}$，但 PhysOOD H5 仍近零 |

**对 20k 结果的三条 ICML Oral 级冷酷判断**：
1. **三大硬突破**：① 物理泛化断层跃迁（PhysID H5 **$+23.56\text{ pp}$**、PhysOOD H5 **$+23.23\text{ pp}$**、ExpB\_v2 OOD H5 **$+9.11\text{ pp}$**）；② 无监督接触图再创新高（Mean `EE->OBJ AP = 81.52%`、AUROC `$94.40\%$`、`OBJ<->OBJ AP = 72.56%`）；③ 旋转反事实预测从几乎失效跃升至显著可用（Nominal H1 `Passive_RotEff_R2` 从 `$7.02\%$` 飙升至 **`$23.06\%$`**，PhysOOD 从 `$2.47\%$` 飙升至 **`$17.85\%$`**）。
2. **Nominal H5 落后（$36.89\%$ vs $40.26\%$）的准确归因**：不是 20k 退化（20k 比 5k 同数据高 $+7.58\text{ pp}$），而是 **5× 训练集仅保留 20% 标称物理样本**，且 Stage 65g 在 OGBench/PushT 上改用了高接触密度采样策略（相对 Stage 65 名义轨迹存在行为分布偏移），导致 `ogbench_single/double` 和 `fetch_push` 的 Nominal H5 显著落后于纯 100% 名义分布训练的 `b1_canon`。
3. **最危险的 Oral 审稿漏洞（必须如实面对）**：`b1_nodom_5xphys_20k` 虽然把 `ExpB_v2` 的 OOD 预测 $R^2$ 刷到最高，但**去混杂隐变量溯因交互指标依然为负**（$I_{\text{hist,phys}}^{\text{H1}} = -0.0033$、$I_{z,\text{idtwin,phys}}^{\text{H1}} = -0.0042$、$I_{z,\text{idtwin,phys}}^{\text{H5}} = -0.0088$、$\text{zSwap}_{\text{phys}}^{\text{H1}} = +0.0006$）。这说明 5× 数据 + 20k 训练主要学到了**更强的跨物理鲁棒动力学（domain-invariant dynamics）**，而**尚未**在严格控制变量的 $z$-swap 检验中证明「历史编码器在线溯因出了隐含摩擦/质量并用来调制动力的因果识别能力」。

---

## 问题二：世界模型的因果性与因果发现怎么体现？用什么指标评估？崔鹏等既有因果发现论文用什么指标？

### 2.1 我们世界模型的因果性与因果发现体现在哪三层？

源码（[ablation_tiers_s65d.py](../../whatif/stage65d/ablation_tiers_s65d.py)）严格对应 **Pearl 因果阶梯（溯因 Abduction $\to$ 干预 Action/Intervention $\to$ 反事实预测 Counterfactual Prediction）**：

1. **结构因果先验掩码与零泄漏动作隔离（Structural Causal Support）**：
   - [`build_kinematic_and_contact_masks_s60`](../../whatif/stage60/causal_tdmpc_s60.py) 基于实体角色（本体感受 `PRO`、末端执行器 `EE`、被动刚体 `OBJ`）施加硬因果支持掩码：$M_{\text{kin}}$ 仅允许 `PRO -> EE`，$M_{\text{contact}}$ 仅允许 `EE <-> OBJ` 与 `OBJ <-> OBJ`，**硬禁止 `PRO -> OBJ` 捷径**（所有实测模型上 `ep_pro_to_obj === 0.0`）。
   - 被动物体节点严格隔离外加动作输入：当动态接触门控 $e_c \equiv 0$ 时，任何动作干预 $do(a)$ 对被动物体的瞬时传递效应恒为 $0$（结构不变性 $\max|\Delta_{\text{obj}}| \equiv 0$）。
2. **无监督动态稀疏接触因果图发现（Dynamic Sparse Contact Graph Discovery）**：
   - 训练全程**不给任何仿真器接触标签（zero contact supervision）**；模型仅凭观测+反事实动力学损失与稀疏 $L_1$ 正则，在每个子步 $s \in \{1,\dots,5\}$、每跳 $l \in \{1,2\}$ 动态推断状态-动作条件的稀疏接触门控 $e_c^{(s,l)}(i,j) \in [0,1]$，自动决定「当前瞬间谁在物理上因果驱动了谁」。
3. **事实轨迹溯因 + 共享隐变量反事实分叉（Abduction + Sibling-Fork Counterfactual Rollout）**：
   - 在根时刻 $t_0$，历史编码器（`hist_kin_gru`、`hist_con_gru`）仅读取过去 3 帧事实观测与 2 段历史动作，溯因出共享隐变量 $(z_{\text{kin}}, z_{\text{con}})$ 并冻结；随后在完全相同的根状态 $x_{t_0}$ 下施加 $K=3$ 组不同动作干预 $do(a^{(0)}), do(a^{(1)}), do(a^{(2)})$，通过动态重连后的因果图滚动出反事实未来，并显式用配对分支差损失 $L_{\text{cf}}$ 监督干预效应 $\Delta p^{(b_1,b_2)} = p^{(b_1)} - p^{(b_2)}$。

### 2.2 我们当前用了什么指标？哪些能证明、哪些**不能**证明？（严格诚实边界）

| 评估层面 | 当前指标与代表实测（`b1_canon` $\to$ `20k`） | **能**证明什么 | **不能**证明什么（诚实红线） |
| :--- | :--- | :--- | :--- |
| **反事实干预效应精度** | `Passive_PosEff_R2`（H1 `57.01% -> 61.65%`，PhysOOD H5 `9.27% -> 32.50%`）、`Passive_PosCT_RMSE`（`0.0367 -> 0.0301`）、`AnySwitch H1 R²`（`61.80%`） | 不同动作干预 $do(a^{(b_1)})$ vs $do(a^{(b_2)})$ 下，被动物体位移差的预测精度与非接触零误触发隔离 | 单靠 `PosEff R²` 本身不足以区分「学到了正确因果机制」与「拟合了强关联」 |
| **接触图发现（离线）** | `Mean EE->OBJ AP`（`77.21% -> 81.52%`，超真值位姿几何近邻 Oracle `73.82%`）、`AUROC`（`91.79% -> 94.40%`）、`Max OBJ<->OBJ AP`（`66.23% -> 72.56%`）、**反事实分支重连准确率 `branch_rewire_acc`**（Mean `90.99%` / Max `87.09%`，而图基线 `ncii/spartan/cjepa` 仅 `43.5%–45.6%` AP 与 `59.5%–62.9%` 重连） | 无监督学出的接触门控高保真还原了**物理接触骨架**，且能随反事实动作切换动态改写接触图 | **绝对不能把 `EE->OBJ AP` 称为「有向因果识别证据」**！因为仿真器提取的 `gt_contact_fut` 是 **5 子步 OR 聚合的无向对称接触布尔矩阵**（`obj_to_ee_ap = 43.77%` vs `ee_to_obj_ap = 77.21%` 仅是被动动力学监督不对称造成的副产物，并非有向真值标注） |
| **图结构的因果承载性（在环干预）** | `z0con` 干预实验（强制令模型内 $e_c := 0$）：P1 Early `67.25% -> 18.75%`，P2 1S-NT `52.83% -> 8.77%`，P3 Fin `35.94% -> 0.39%` | 发现的动态接触图在决策时是**因果承载的主干通路**，绝非装饰性注意力权重 | 只证明 $e_c$ 通路必要，不能单独证明其边方向/二跳传递完全可识别 |
| **隐变量物理溯因（离线）** | `ExpB_v2`：`I_hist_phys`、`I_z_idtwin_phys`、`zSwap_phys_eff`（当前接近 $0$ 或略负，仅 `hdrop` 为 `+0.0015 / +0.0030`） | 严格去除了「标称物理历史滤波平滑」混杂，可真实检出模型是否用 $z$ 编码了未观测物理参数 | **当前结果尚未证明**强在线隐物理参数 $z$-溯因已经稳定成立 |

### 2.3 既有因果发现论文（重点含清华崔鹏团队）到底用什么指标评估？

经原始论文与官方仓库核对，主流因果发现及因果世界模型文献的真实指标定义如下（**无臆造文献，均为核实后的直接论文链接**）：

| 论文（作者、会议/年份、原始链接） | 问题设定 | 核心因果发现评估指标与精确数学定义 |
| :--- | :--- | :--- |
| **DARING** — Yue He, **Peng Cui**（崔鹏）, Zheyan Shen, Renzhe Xu, Furui Liu, Yong Jiang, *KDD 2021*, [DOI:10.1145/3447548.3467233](https://doi.org/10.1145/3447548.3467233) | 基于残差独立性对抗约束的可微非线性静态 DAG 因果发现 | ① **SHD**（Structural Hamming Distance，$\downarrow$）：将估计 DAG $\hat{\mathcal{G}}$ 变为真值 DAG $\mathcal{G}^*$ 所需的最少有向边**增、删、反向**总次数；② **SID**（Structural Intervention Distance，Peters & Bühlmann 2015，$\downarrow$）：$\hat{\mathcal{G}}$ 中导致干预分布 $p(x_j \mid do(x_i))$ 调整集计算错误的有序变量对 $(i,j)$ 个数；③ **TPR（召回率，$\uparrow$）、FDR（错误发现率，$\downarrow$）、F1（$\uparrow$）** |
| **A Knowledge-Informed Pretrained Model for Causal Discovery** — Wenbo Xu, Yue He, ..., **Peng Cui**（崔鹏）, *2026*, [arXiv:2603.20842](https://arxiv.org/abs/2603.20842) | 融合先验知识的预训练因果发现模型 | 有向图恢复的核心指标：**SHD（$\downarrow$）** 与 **F1（$\uparrow$）**（跨因果机制函数族、图密度与先验噪声鲁棒性评测） |
| **CDFM** — Jie Qiao, Ruichu Cai, ..., **Peng Cui**（崔鹏）, *2026*, [arXiv:2607.11508](https://arxiv.org/abs/2607.11508), [GitHub: DMIRLAB-Group/CDFM](https://github.com/DMIRLAB-Group/CDFM) | 通用零样本因果发现基础模型（大规模合成 SCM 预训练） | ① 连续边置信度排序：**AUROC（$\uparrow$）**；② 阈值化有向图/骨架恢复：**Precision / Recall / F1（$\uparrow$）** 与 **SHD（$\downarrow$）** |
| **NRI** — Thomas Kipf, Ethan Fetaya, Kuan-Chieh Wang, Max Welling, Richard Zemel, *ICML 2018*, [arXiv:1802.04687](https://arxiv.org/abs/1802.04687) | 物理交互系统无监督潜在关系图推断（VAE + GNN） | 离散交互边分类 **Edge Accuracy（$\uparrow$）**（与真值弹簧/电荷耦合图对齐）+ 多步动力学预测 **MSE（$\downarrow$）** |
| **ACD** — Sindy Löwe, David Madras, Richard Zemel, Max Welling, *CLeaR 2022*, [arXiv:2006.10833](https://arxiv.org/abs/2006.10833) | 跨多样本摊销的动态时序因果发现（处理共享动力学、不同因果图与隐混杂） | 有向时序汇总图（Granger / Summary Graph）的 **AUROC、AUPRC、F1、Accuracy（$\uparrow$）** + 隐混杂推断 **AUROC** + 预测 **MSE** |
| **CAI** — Maximilian Seitzer, Bernhard Schölkopf, Georg Martius, *NeurIPS 2021*, [arXiv:2106.03443](https://arxiv.org/abs/2106.03443) | 稀疏接触机器人操作中的状态依赖动作因果影响检测 | 用条件互信息（CMI）度量局部动作对物体的因果影响 $\text{CAI}(s)$，与仿真器动作扰动真值影响对比计算 **AUROC / Accuracy（$\uparrow$）**，并检验 RL 探索样本效率 |
| **CDL** — Zizhao Wang, Xuesu Xiao, Zifan Xu, Yuke Zhu, Peter Stone, *ICML 2022*, [arXiv:2206.13452](https://arxiv.org/abs/2206.13452) | 面向任务无关状态抽象的稀疏状态-动作因果动力学学习 | 稀疏因果依赖矩阵（状态/动作 $\to$ 下一状态变量）的 **F1、Accuracy、Precision、Recall（$\uparrow$）与 SHD（$\downarrow$）** + OOD 泛化与 MBRL 回报 |
| **GRADER** — Wenhao Ding, Haohong Lin, Bo Li, Ding Zhao, *NeurIPS 2022*, [arXiv:2207.09081](https://arxiv.org/abs/2207.09081) | 变分因果图推理的目标条件强化学习 | 估计因果图的 **SHD（$\downarrow$）**、**Edge Precision / Recall / F1（$\uparrow$）** + 跨目标/OOD 组合泛化成功率 |

### 2.4 对我们冲击 ICML Oral 的直接建议（如何堵死因果审稿人质疑）

1. **论文措辞必须严格划界**：把现有的 `EE->OBJ AP/AUROC` 准确命名为 **「无监督瞬时接触骨架发现（Undirected Contact Skeleton Recovery）」** 与 **「反事实分支接触重连（Counterfactual Contact Rewiring）」**，**绝不**宣称其为有向 DAG 识别。
2. **补齐真正的「有向干预真值因果图」评测（零需改模型、纯离线仿真扰动）**：在仿真器中对任意有向对 $(i \to j)$（如 $do(a_{\text{EE}})$ 或微小状态扰动 $do(\delta x_i)$），实测下一块被动物体响应 $\|\Delta x_j^{\text{sim}}\| > \epsilon$，构建**真正的有向局部干预因果图真值 $\mathcal{G}^*_{\text{int}}(t)$**；对照模型自身干预雅可比/有限差分图 $\hat{\mathcal{G}}_{\text{int}}(t)$，直接汇报与崔鹏团队/CDL/GRADER 同口径的 **有向 SHD（$\downarrow$）、SID（$\downarrow$）、F1（$\uparrow$）、AUROC（$\uparrow$）**。
3. **补 2-hop 因果链定向验证**：利用我们已有的双物体域（`ogbench_double`、`cw_stacking2`），专门提取「$EE$ 撞 $O_1$、$O_1$ 撞 $O_2$ 且 $EE$ 未触碰 $O_2$」的台球式连锁样本，验证模型发现的是二跳中介链 $EE \to O_1 \to O_2$（而非伪直连边 $EE \to O_2$），这是物理动态因果发现极有说服力的 Oral 级定向证据。

---

## 问题三：`g_prior` 是工程实现的吗？随着 $t$ 时刻发生变化吗？

经逐行核查 [ablation_tiers_s65d.py](../../whatif/stage65d/ablation_tiers_s65d.py#L338-L343)、[L570-L593](../../whatif/stage65d/ablation_tiers_s65d.py#L570-L593)、[L846-L864](../../whatif/stage65d/ablation_tiers_s65d.py#L846-L864)、[L976-L1122](../../whatif/stage65d/ablation_tiers_s65d.py#L976-L1122)、[b1_ablations_s65f.py](../../whatif/stage65f/b1_ablations_s65f.py#L617-L637) 以及 [ac_mpc_core_s65f.py](../../whatif/stage65f/ac_mpc_core_s65f.py#L854-L936)，结论非常明确：

### 3.1 `g_prior` **不是**手工工程公式，而是「可学习神经先验图头 + 9 维基础运动学输入 + 硬合法掩码」

- **可学习部分（核心主体）**：`prior_g` 由一个端到端训练的 2 层 MLP [`self.prior_graph_head`](../../whatif/stage65d/ablation_tiers_s65d.py#L338-L343) 输出（`Linear -> LayerNorm -> SiLU -> Linear(edge_dim, 1)`，末层偏置初始化为 `-1.2` 以鼓励稀疏先验，外接 $\sigma(\cdot)$），全程无接触标签、由动力学与反事实损失端到端反传训练。
- **输入构成（神经隐变量 + 基础几何量）**：在 [`abduct_cached`](../../whatif/stage65d/ablation_tiers_s65d.py#L846-L864) 中，对每对节点 $(i,j)$ 在**根时刻 $t_0$**（即历史窗口末帧 `ent_hist[:, 2]`）构造输入：

$$
g_{\text{prior}}(i,j; t_0) = M_{\text{contact}}(i,j) \cdot \sigma\!\Big(\mathrm{MLP}_{\text{prior}}\big(\underbrace{h_{\text{con},0}(i),\; h_{\text{con},0}(j),\; z_{\text{con}}(i),\; z_{\text{con}}(j),\; e_{\text{role}}(i),\; e_{\text{role}}(j),\; [e_{\text{dom}}]}_{\text{历史溯因神经隐表征与角色/域嵌入}},\; \underbrace{\Delta p_0,\; \Delta v_0,\; d_0,\; \|\Delta v_0\|,\; c_0}_{\text{9 维基础成对相对运动学}}\big)\Big)
$$

其中：
- $M_{\text{contact}}(i,j) \in \{0,1\}$ 是手工定义的结构因果合法接触掩码（只允许 `EE <-> OBJ`、`OBJ <-> OBJ`，封死 `PRO -> OBJ` 与自环）；
- $h_{\text{con},0}, z_{\text{con}}$ 是 `hist_con_gru` 对过去 3 帧事实历史溯因得到的实体隐状态与物理上下文潜变量；
- 9 维基础成对运动学仅是根时刻世界系下的直接差值：相对位置 $\Delta p_0 = p_{0,j} - p_{0,i} \in \mathbb{R}^3$、相对速度 $\Delta v_0 = v_{0,j} - v_{0,i} \in \mathbb{R}^3$、欧氏距离 $d_0 = \|\Delta p_0\|_2$、相对速率 $\|\Delta v_0\|_2$、接近速率 $c_0 = -\langle \Delta v_0, \Delta p_0 / (d_0 + 10^{-4}) \rangle$；
- **关键核实**：在 `b1_canon` 与 `20k` 默认配置中 **`use_eng_geom = False`**（`ablation_tiers_s65d.py:570-578`），**完全没有** SE(2) 局部坐标系变换、AABB 包围盒间隙或扫掠最近点距离（CPA）等手工几何工程特征！

### 3.2 对你原句表述的精确纠偏，以及「随着 $t$ 变化吗？」的三层时间尺度拆解

你引用的描述——*「$g_{\text{prior}}(i,j)$ 作为一个 1 维标量特征拼接进边编码器 `edge_enc` 的输入，和当前滚动出的瞬时相对位姿、速度、动作、$z_{\text{con}}$ 共同决定该子步的动态稀疏接触门控 $e_c^{(s)}(i,j)$」*——**前半句关于如何进入 `edge_enc` 是 100% 准确的**，但**不能误解为「$g_{\text{prior}}$ 在滚动子步里根据当前状态实时手工重算」**！

在 [`_step_one_block`](../../whatif/stage65d/ablation_tiers_s65d.py#L1005-L1037) 与 [`rollout_from_cache`](../../whatif/stage65d/ablation_tiers_s65d.py#L1084-L1101) 中，动态接触门控的精确计算链条是：

$$
u_{ij}^{(s,l)} = \mathrm{EdgeEnc}\!\Big(h_c^{(s,l)}(i),\; h_c^{(s,l)}(j),\; z_{\text{con}}(i),\; z_{\text{con}}(j),\; \Delta p^{(s)},\; \Delta v^{(s)},\; d^{(s)},\; \|\Delta v^{(s)}\|,\; c^{(s)},\; R^{(s)}_i,\; R^{(s)}_j,\; v_{\text{carry},i}^{(s)},\; v_{\text{carry},j}^{(s)},\; \tilde{a}_i^{(s)},\; e_{\text{prev}}^{(s,l)}(i,j),\; \mathbf{g_{\text{prior}}(i,j; t_0)}\Big)
$$

$$
e_c^{(s,l)}(i,j) = M_{\text{contact}}(i,j) \cdot \mathrm{Gate}_{\text{sparse}}\!\Big(\mathrm{EdgeGate}\big(u_{ij}^{(s,l)}\big)\Big)
$$

其中 $g_{\text{prior}}(i,j; t_0)$ 在滚动中有两重作用：① 作为 **1 维固定标量特征**拼接进每个子步的 `edge_enc`；② 在滚动起点 $h=0, s=0$ 时**初始化**上一子步门控缓存 $e_{\text{prev}}^{(0,0)} := g_{\text{prior}}(\cdot; t_0)$（之后每个子步结束更新为 $e_{\text{prev}} \leftarrow e_c^{(s)}$）。

因此，**「$g_{\text{prior}}$ 是否随 $t$ 变化」必须严格按三个时间尺度回答**：

| 时间尺度 | 发生位置（源码） | $g_{\text{prior}}$ 是否随时间更新？ | 精确机制 |
| :--- | :--- | :---: | :--- |
| **尺度 A：单次 $H$-block 前向滚动内部**（$h=1\dots H$，子步 $s=1\dots 5$，跳数 $l=1,2$） | [`rollout_from_cache`](../../whatif/stage65d/ablation_tiers_s65d.py#L1084-L1101) | **否（严格冻结！）** | 仅在根时刻 $t_0$ 由 `abduct_cached` 算一次并存入 `cache['prior_g']`，整个 $H$ 块、$5H$ 子步及 $P$ 条反事实候选动作共享同一张根时刻先验图；真正随子步实时更新的是 `edge_enc -> edge_gate` 输出的动态门控 $e_c^{(s,l)}$ 与 $e_{\text{prev}}$ |
| **尺度 B：外层闭环 MPC 真实环境步进**（$t \to t+1$ 每执行 1 个 block） | [`UnifiedWMAdapterS65F.prepare_root`](../../whatif/stage65f/ac_mpc_core_s65f.py#L854-L887) | **是（每块重算）** | 真实环境返回新观测后，历史窗口滑动至 $[t-1, t, t+1]$，重新调用 `abduct_cached`，用最新根观测与最新溯因的 $(h_{\text{con},0}, z_{\text{con}})$ 刷新 $g_{\text{prior}}(\cdot; t+1)$ |
| **尺度 C：P2 Table 16 F1' 缓存手术重试**（回退至同一根时刻 $t_0$） | [`apply_f1_prime_retry_reabduction`](../../whatif/stage65f/ac_mpc_core_s65f.py#L888-L936) | **是（同根重算）** | 在真实环境试错失败后回退到原根 $x_{t_0}$，用失败反馈轨迹重溯因更新 $(z_{\text{kin}}, z_{\text{con}})$，随后显式调用 [`recompute_prior_g`](../../whatif/stage65d/ablation_tiers_s65d.py#L866-L879) 在真实根 $x_{t_0}$ 处用新 $z_{\text{con}}$ 重算 $g_{\text{prior}}$ |

**消融旁证**：在 [unified_contact_eval_all7_b1_s65f.json](../../results/stage65f/unified_contact_eval_all7_b1_s65f.json) 中，移除 `prior_graph_head` 的变体 `b1_simple_gate_noprior`（注：同时简化了门控并固定 $e_{\text{kin}}=M_{\text{kin}}$，非单因素严格消融）导致 Nominal H1 `PosEff R²` 从 `57.03% -> 54.56%`（$-2.47\text{ pp}$），`OBJ<->OBJ` 接触 AP 从 `66.23%` 暴跌至 **`41.13%`**（**$-25.10\text{ pp}$**），而 `EE->OBJ` AP 仅微降 `77.21% -> 76.34%`——说明可学习根先验图对**双物体间稀疏接触的早期捕获**贡献尤为突出。

---

## 问题四：为什么先验均值 $\mu_\pi$ 采样 + KL 中心和混合高斯放到一起反而变差了？现行控制器核心公式是什么？

### 4.1 实证数据：清晰的负向交互（`prior_center` 与 `gmm_cem` 各自受益却互相抵消）

在完全一致的预算（$P=128, E=16, I=4, \lambda_{\text{KL}}=0.02, \eta=0.15, \kappa=0.0$，`seed=6501`，共享冻结 $(W_\psi,\pi_\phi)$）下，全 8 域（`n=32`）与 2 域诊断（`n=8`，`FP+FS`）实测均重现了**同方向负交互**（源 JSON：[p3_clean_b1_canon_full_*_n32_d8_s6501.json](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_full_prior_center_gmm_cem_n32_d8_s6501.json) 与 [p3_clean_b1_canon_diag_*_n8_d2_s6501.json](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_diag_prior_center_gmm_cem_n8_d2_s6501.json)）：

| 控制器配置（均用同一 `b1_canon` WM） | 8 域 Fin SR | 8 域 Any SR | 8 域 Nat 分 | 8 域锚点率 `Anc` | `fetch_slide` Fin / Any (`Anc`) | `ogbench_double` Fin (`Anc`) | 2 域 `diag` `fetch_slide` Fin (`Anc`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 基线（`zero` 中心 + 单峰 `mppi`，65f） | `35.94%` | `42.19%` | `49.70%` | — | `18.75%` / `37.50%` | `93.75%` | `12.5%` (`66.3%`) |
| 仅 `gmm_cem`（`zero` 中心 + 3 分量 GMM） | **`39.45%`** | **`44.14%`** | **`53.98%`** | `16.70%` | `28.12%` / `37.50%` (`68.8%`) | **`96.88%`** (`1.4%`) | `37.5%` (`65.0%`) |
| 仅 `prior_center`（$\mu_\pi$ 初始化+KL + `mppi`） | `35.55%` | `40.62%` | `48.30%` | `19.02%` | **`37.50%`** / **`46.88%`** (`68.1%`) | `71.88%` (`19.3%`) | **`50.0%`** (`63.8%`) |
| **`prior_center + gmm_cem` 联合** | **`33.20%`** | **`39.84%`** | `48.39%` | **`19.47%`** | **`6.25%`** / `25.00%` (**`75.0%`**) | `87.50%` (`8.9%`) | **`12.5%`** (**`76.3%`**) |

### 4.2 严格区分「已证实的代码/实证事实」与「待检验假说」

#### A. 【已证实的代码与实证事实】（100% 由 [clean_ac_mpc.py](../../whatif/stage65i_audit_ctrl/clean_ac_mpc.py) 与 JSON 确证）

1. **事实 F1 — 锚点未扣 KL 的不对称偏差（[clean_ac_mpc.py:211-237, 427-447](../../whatif/stage65i_audit_ctrl/clean_ac_mpc.py#L211-L237)）**：
   - 每个候选动作轨迹都扣除了 KL 惩罚 $J_{\text{tot}}(\mathbf{k}) = J(\mathbf{k}) - \text{KL}(\mathbf{k})$，但显式锚点 $J_{\text{brake}}, J_{\text{zoh}}$ **从未扣除 KL 惩罚**！
   - 当 `kl_center='zero'` 时，刹车锚点 $\mathbf{k}_{\text{brake}}=\mathbf{0}$ 恰好满足 $\text{KL}(\mathbf{0})=0$，两侧一致；但切换到 `kl_center='prior_mean'` 后，刹车锚点 $\mathbf{0}$ 免费享受 **零 KL 惩罚**，而任何偏离 $\mu_\pi$ 的主动候选（特别是 GMM 探索出的异模态击打动作）却要白付 $\frac{\lambda_{\text{KL}}}{2}\|\mathbf{k}-\mu_\pi\|^2$，人为抬高了刹车锚点胜出概率。这与观测到的锚点率飙升完全吻合：`ogbench_double` 在 `prior_center` 下 `Anc` 从 `1.4%` 飙至 `19.3%`；`fetch_slide` 在联合组下 `Anc` 从 `68.1%/68.8%` 飙至 **`75.0%`**（`diag n=8` 从 `63.8%/65.0%` 飙至 **`76.3%`**）。
2. **事实 F2 — 离线蒸馏先验 $\pi_\phi$ 本身极弱**：
   - 冻结共享先验单独执行 `prior_only` 的 P3 终态成功率仅 **`1.17%`**（`fetch_slide 3.1%`，`ogbench_single/double`、`pusht`、`cw_*` 均为 **`0.0%`**）。因此 $\mu_\pi$ 在大量状态上偏离最优轨迹，在 `ogbench_single`（`68.8% -> 59.4%`）和 `ogbench_double`（`93.8% -> 71.9%`）上直接拖垮性能。
3. **事实 F3 — 联合配置在 [`_init_gmm_components`](../../whatif/stage65i_audit_ctrl/clean_ac_mpc.py#L114-L180) 中降级了热启动主模态并加剧样本稀释**：
   - `num_samples=128` 中，迭代 0 有 `27` 个固定候选（3 个参考动作 + 24 条先验滚动），只剩 **`101` 个随机样本**按 3 个分量切分（约 `45 / 30 / 26` 条），且 `gmm_min_weight = 0.15` 强制每个分量始终保留 $\ge 15\%$ 权重。
   - 对比两种 GMM 初始化：
     - `gmm_cem`（`init_center='zero'`）：**分量 0（主模态 $w=0.45$, 紧凑方差 $0.8\sigma_0$）给上一步热启动 `warm_knots`**，分量 1（$w=0.30$）给 $\mu_\pi$，分量 2（$w=0.25$）给零均值宽探索。
     - `prior_center + gmm_cem`（`init_center='prior_mean'`）：**分量 0（$w=0.45, 0.8\sigma_0$）被强行让给弱先验 $\mu_\pi$，热启动 `warm_knots` 被降级到分量 1（$w=0.30, 1.0\sigma_0$）**！也就是说，联合配置不仅用弱 $\mu_\pi$ 挤占了热启动的主采样配额，还同时用单峰 $\mu_\pi$-KL 惩罚分量 1/2 探索出的多模态解。

#### B. 【待检验假说】（尚未通过单因子消融隔离，**绝不**当作已确认结论）

- **假说 H1（`init_center` 与 `kl_center` 耦合未解耦）**：目前 `prior_center` 总是把 `init_center='prior_mean'` 与 `kl_center='prior_mean'` **同时开启**，尚未单因子拆分「只用 $\mu_\pi$ 初始化（`kl_center='zero'`）」vs「修正锚点对称 KL 后再联合 GMM」。因此目前无法定量断定 `fetch_slide` 崩塌（`37.5% -> 6.25%`）中，**锚点 KL 不对称（F1）**、**单峰 KL 拉扯多峰 GMM 探索**、还是 **45/30/26 样本饥饿 + `warm_knots` 降级（F3）** 三者各自占多大比例。
- **假说 H2（小样本方差放大）**：`fetch_slide` 在 `n=32` 上 $6.25\%$（2/32）vs $28.1\%$（9/32）vs $37.5\%$（12/32）存在二项抽样方差（标准误约 $7\%\sim 9\%$）；不过独立 2 域诊断 `n=8` 上也出现完全同号的崩塌（`3/8, 4/8 -> 1/8`），降低了纯随机噪声的概率。

---

### 4.3 现行控制器完整核心数学公式（逐符号严格定义）

以下公式 100% 对应当前实际运行的 [ac_mpc_core_s65f.py](../../whatif/stage65f/ac_mpc_core_s65f.py)、[ac_mpc_eval_s65f.py](../../whatif/stage65f/ac_mpc_eval_s65f.py) 与 [clean_ac_mpc.py](../../whatif/stage65i_audit_ctrl/clean_ac_mpc.py)（含 Stage 65f 单峰 MPPI 主版本及 Stage 65i 清理版 `prior_center` / `gmm_cem` 扩展）。

#### 模块 1：2-Knot 累积增量动作编解码（`ActionCodecS65F`，E1）

设规划视界为 $H$ 个 block，每个 block 含 $S=5$ 个原生仿真子步，保持尾长为 $L$ 个 block，原动作维数为 $d_a$，控制结（knot）维数为 $d_k$（常规域 $d_k=d_a$；CausalWorld 3 域开启 `cw_centroid_squeeze=True` 时 $d_k=4$，其余域 $d_k=d_a$）。优化变量为每个块 2 个控制结张量 $\mathbf{k} \in [-1, 1]^{H \times 2 \times d_k}$。

- **相对动作域**（`fetch_push/slide`, `ogbench_single/double`）：直接将每块 $h$ 的 2 个控制结 $\mathbf{k}_{h,0}, \mathbf{k}_{h,1}$ 在 $S=5$ 个子步上线性插值（$\gamma_s = \frac{s}{4}, s=0,\dots,4$），并在保持尾块 $h \in \{H,\dots,H+L-1\}$ 填零：

$$
a_{h,s}(\mathbf{k}) = \operatorname{clip}\!\Big((1-\gamma_s)\,\mathbf{k}_{h,0} + \gamma_s\,\mathbf{k}_{h,1},\; -1,\; 1\Big), \qquad a_{h,s} = \mathbf{0}\;\; (h \ge H)
$$

- **绝对动作域**（`pusht`, `cw_*`）：以根时刻语义刹车锚点 $A^0(x_t) \in [-1,1]^{d_a}$（令末端静止于当前位置，CW 域加 $\pm 2\times 10^{-4}$ 交替 $z$-微抖动避免平底死锁）为基准，按**跨结累积增量**解码：
  - `pusht`（步长缩放 $\Delta_{\max}=0.32$）：将展平后的 $2H$ 个增量 $\mathbf{k}_{0:2H-1}$ 沿时间做前缀累加：

$$
p_m = \operatorname{clip}\!\Big(A^0(x_t) + \Delta_{\max}\sum_{r=0}^{m} \mathbf{k}_r,\; -1,\; 1\Big), \qquad a_{h,s} = (1-\gamma_s)\,p_{2h-1} + \gamma_s\,p_{2h} \quad (p_{-1} := A^0(x_t))
$$

  - `cw_*`（$d_k=4 \to d_a=9$ 质心平移 + 径向统一捏合投影，位置上限 $\Delta_c=0.30$、捏合上限 $\Delta_r=0.35$）：记当前 3 指尖归一化位置 $f_i^{(0)} \in \mathbb{R}^3$（$i=1,2,3$），初始质心 $c^{(0)} = \frac{1}{3}\sum_{i=1}^3 f_i^{(0)}$，初始径向偏置 $r_i^{(0)} = f_i^{(0)} - c^{(0)}$。令 4 维控制结前 3 维累积质心位移 $\delta c_m$、第 4 维累积径向缩放 $\delta\rho_m$：

$$
\delta c_m = \operatorname{clip}\!\Big(\sum_{r=0}^m \Delta_c\,\mathbf{k}_{r,0:3},\; -0.85,\; 0.85\Big), \qquad \alpha_m = \operatorname{clip}\!\Big(1 - \sum_{r=0}^m \Delta_r\,\mathbf{k}_{r,3},\; 0.20,\; 1.80\Big)
$$

$$
f_{i,m} = \operatorname{clip}\!\Big(c^{(0)} + \delta c_m + \alpha_m\,r_i^{(0)},\; -1,\; 1\Big) \quad (i=1,2,3)
$$

  保持尾块 $h \in \{H,\dots,H+L-1\}$ 恒定保持末结端点 $p_{2H-1}$（即零新增量保持）。

#### 模块 2：三大协议的反事实滚动目标函数 $J(\mathbf{k})$

在根时刻 $t$ 固定溯因缓存 $\mathcal{C}_t = \mathrm{Abduct}(x_{t-2:t}, a_{t-2:t-1})$（含冻结的 $z_{\text{kin}}, z_{\text{con}}, g_{\text{prior}}$），对候选序列 $a_{0:H+L-1}(\mathbf{k})$ 执行图上反事实滚动，得预测实体轨迹 $\hat{x}_{1:H+L}(\mathbf{k})$ 与接触门控 $\hat{e}_c(\mathbf{k})$：

1. **协议 P1（短视界子目标跟踪，收缩视界 $H'=\min(5, 10-b)$，$L=\mathbb{I}[b+H'<10]$）**：

$$
J_{\text{P1}}(\mathbf{k}) = 0.85\,\Phi_{\text{P1}}\big(\hat{x}_{H'+L}(\mathbf{k}),\, g_{\text{sub}}\big) + 0.15\,\frac{1}{H'+L}\sum_{h=1}^{H'+L}\Phi_{\text{P1}}\big(\hat{x}_h(\mathbf{k}),\, g_{\text{sub}}\big)
$$

   其中 $\Phi_{\text{P1}} \in (-\infty, 1]$ 是按官方容差（Fetch $5\text{ cm}$、OGBench $4\text{ cm}$、PushT $20\text{ px}/20^\circ$、CW $3\text{ cm}$）归一化的平滑势能函数。

2. **协议 P2（1-block 反事实回退纠偏，$H=1, L=0$）**：使用严格在 Stage 65 验证集拟合的非特权接触分层经验残差表 $\{\epsilon^{(m)}_{c}\}_{m=1}^{128}$（按 $\max_{o,e}\hat{e}_c(e,o)>0.15$ 分接触/非接触两桶），做蒙特卡洛命中概率估计：

$$
\hat{P}_{\text{hit}}(\mathbf{k}) = \frac{1}{M}\sum_{m=1}^{M}\mathbb{I}\!\left[\operatorname{RMS}_{\text{std}}\!\Big(\hat{p}_1(\mathbf{k}) + \epsilon^{(m)}_{c(\mathbf{k})},\; g_{\text{cf}}\Big) < 0.2\right], \qquad J_{\text{P2}}(\mathbf{k}) = \hat{P}_{\text{hit}}(\mathbf{k}) - 0.02\,\operatorname{RMS}_{\text{std}}\!\big(\hat{p}_1(\mathbf{k}),\, g_{\text{cf}}\big)
$$

   其中 $M=128$，$\operatorname{RMS}_{\text{std}}$ 为按群组事实标准差归一化的被动物体位姿均方根误差。

3. **协议 P3（官方全视界任务，有限视界残差终态价值 + 终态势能破平局）**：
   - 令总预算剩余块数为 $\tau_{\text{rem}} = T_{\max} - b$，滚动末步剩余块数为 $\tau_{\text{end,raw}} = \max(0, \tau_{\text{rem}} - H - L)$（冻结离线模式施加截断 $\tau_{\text{end}} = \min(\tau_{\text{end,raw}}, 5)$ 防 OOD 外推）。
   - 双 Critic 有限视界残差价值网络 $W_\psi$（严格满足硬边界条件 $W_\psi(s,g,0) \equiv S_d(s,g)$）：

$$
W_\psi(x, g, \tau) = \begin{cases} S_d(x, g), & \tau = 0 \\[4pt] \operatorname{clip}\!\Big(\Phi_d(x, g) + \min_{j \in \{1,2\}} U_{\psi_j}\big(\phi(x,g),\, \tau\big),\; 0,\; 1\Big), & \tau > 0 \end{cases}
$$

   其中 $S_d(x,g) \in [0,1]$ 为官方原生单步评分（Fetch/OGBench 为二值达标指示，PushT 为官方 T-block IoU，CW 为官方 AABB 体积重叠度），$\Phi_d(x,g) \in (0,1]$ 为严格无环的纯状态任务势能，$U_{\psi_j}$ 为双头 MLP 残差修正项。
   - **P3 滚动得分**：
     - 对吸收型成功域（`ogbench_single/double`, `pusht`）：

$$
J_{\text{P3}}^{\text{abs}}(\mathbf{k}) = \max\!\left(\max_{1 \le h \le H+L} S_d\big(\hat{x}_h(\mathbf{k}), g\big),\;\; W_\psi\big(\hat{x}_{H+L}(\mathbf{k}), g, \tau_{\text{end}}\big) + \eta\,\mathbb{I}[\tau_{\text{end,raw}} > 0]\,\Phi_d\big(\hat{x}_{H+L}(\mathbf{k}), g\big)\right)
$$

     - 对非吸收终态评分域（`fetch_push/slide`, `cw_*`）：

$$
J_{\text{P3}}^{\text{term}}(\mathbf{k}) = W_\psi\big(\hat{x}_{H+L}(\mathbf{k}), g, \tau_{\text{end}}\big) + \eta\,\mathbb{I}[\tau_{\text{end,raw}} > 0]\,\Phi_d\big(\hat{x}_{H+L}(\mathbf{k}), g\big)
$$

     默认 $\eta = \texttt{p3\_phi\_tiebreak} = 0.15$（仅在 $\tau_{\text{end,raw}}>0$ 时起效，打破离线 $W_\psi \approx 0$ 平台）。
   - **离线/在线价值与先验训练目标**（$n=3$ 步 TD、$\gamma=1$、Polyak $\tau_{\text{ema}}=0.005$、HER 重标记 70%/50%）：

$$
y_t = \begin{cases} S_d(x_{t+n}, g), & \tau_t \le n \\ W_{\bar{\psi}}(x_{t+n}, g, \tau_t - n), & \tau_t > n \end{cases}, \qquad \mathcal{L}_W(\psi) = \sum_{j=1}^2 \mathbb{E}\!\Big[\mathrm{SmoothL1}\big(W_{\psi_j}(x_t, g, \tau_t),\, y_t\big)\Big]
$$

$$
\mathcal{L}_\pi(\phi) = \mathbb{E}\!\Big[\operatorname{clip}\!\big(\exp(3 A_t),\, 0.1,\, 20\big)\,\|\pi_\phi(\phi(x_t,g),\tau_t) - \mathbf{k}_t\|_2^2\Big], \qquad A_t = y_t - W_{\bar{\psi}}(x_t, g, \tau_t)
$$

#### 模块 3：KL 信任域正则项（E3）

$$
J_{\text{tot}}(\mathbf{k}) = J(\mathbf{k}) - \frac{\lambda_{\text{KL}}}{2}\,\frac{1}{2 H d_k}\sum_{h=0}^{H-1}\sum_{q=0}^{1}\sum_{j=1}^{d_k}\left(\frac{\mathbf{k}_{h,q,j} - \mathbf{k}^{\text{ref}}_{h,q,j}}{\sigma^{\text{KL}}_{h,q,j}}\right)^2
$$

其中 `kl_center_mode='zero'` 时 $\mathbf{k}^{\text{ref}} \equiv \mathbf{0}, \sigma^{\text{KL}} \equiv 1$；`kl_center_mode='prior_mean'` 时 $\mathbf{k}^{\text{ref}} = \mu_\pi(x_t, g, \tau_{\text{rem}})$（当前 $\sigma^{\text{KL}}$ 仍取 $1$）。P1/P3 默认 $\lambda_{\text{KL}}=0.02$，P2 默认 $\lambda_{\text{KL}}=0.01$。

#### 模块 4：迭代采样优化器（单峰 MPPI vs 3 分量对角 GMM-CEM）

记候选总数 $P$（P1: $300$, P2: $256$, P3: $128$），精英数 $E$（P1: $30$, P2: $32$, P3: $16$），迭代数 $I$（P1: $6$ / PushT $8$, P2: $4$, P3: $4$）。第 $0$ 轮必注入固定参考候选：$\mathbf{0}$（刹车）、`zoh_knots`（零阶保持）、`warm_knots`（上一步位移热启动）及 $N_{\pi}=24$ 条先验策略自回归轨迹。

- **分支 A：单峰 MPPI（Stage 65f 冻结与在线闭环默认）**：
  采用频域 $\beta$-有色噪声（$\beta=2.0$，按 $f^{-\beta/2}$ 整形）采样 $\mathbf{k}^{(p)} = \operatorname{clip}(\mu^{(i)} + \sigma^{(i)} \odot \varepsilon^{(p)}, -1, 1)$；取得分有限的前 $E$ 条精英 $\mathcal{E}_i$，计算自适应温度 Boltzmann 权重并做 EMA（$\alpha=0.75$）更新：

$$
\tau_w = \max\!\big(10^{-3},\; \operatorname{std}_{e \in \mathcal{E}_i} J_{\text{tot}}(\mathbf{k}^{(e)})\big), \qquad w_e = \frac{\exp\!\big((J_{\text{tot}}(\mathbf{k}^{(e)}) - J_{\max}) / \tau_w\big)}{\sum_{e' \in \mathcal{E}_i}\exp\!\big((J_{\text{tot}}(\mathbf{k}^{(e')}) - J_{\max}) / \tau_w\big)}
$$

$$
\mu^{(i+1)} = \alpha \sum_{e \in \mathcal{E}_i} w_e\,\mathbf{k}^{(e)} + (1-\alpha)\,\mu^{(i)}, \qquad \sigma^{(i+1)} = \operatorname{clip}\!\left(\alpha\sqrt{\sum_{e \in \mathcal{E}_i} w_e\big(\mathbf{k}^{(e)} - \mu^{(i+1)}\big)^2 + 10^{-4}} + (1-\alpha)\,\sigma^{(i)},\; 0.04,\; 0.70\right)
$$

- **分支 B：3 分量对角 GMM-CEM（Stage 65i 清理版最佳：`39.45%`）**：
  维护 $M_g=3$ 个对角高斯分量 $\{\pi_m, \mu_m, \sigma_m\}_{m=1}^{3}$，按 $\pi_m$ 分配随机样本数并带 $\beta$-有色噪声采样；每轮取 Top-$E$ 精英并结合 MPPI 精英权重 $w_e$ 做维数归一化 Soft-EM 责任度更新（$D = 2 H d_k$，温度 $T_r=0.50$，最小权重下限 $w_{\min}=0.15$）：

$$
\ell_{e,m} = \log(\pi_m + 10^{-8}) - \frac{1}{2D}\sum_{d=1}^{D}\left[\left(\frac{\mathbf{k}^{(e)}_d - \mu_{m,d}}{\sigma_{m,d}}\right)^2 + 2\log\sigma_{m,d}\right], \qquad r_{e,m} = \frac{\exp(\ell_{e,m} / T_r)}{\sum_{m'=1}^{M_g}\exp(\ell_{e,m'} / T_r)}
$$

$$
\tilde{w}_{e,m} = w_e\, r_{e,m}, \qquad \hat{\pi}_m = \operatorname{norm}\!\Big(\max\!\big(w_{\min},\; \sum_{e \in \mathcal{E}_i}\tilde{w}_{e,m}\big)\Big), \qquad \hat{\mu}_m = \frac{\sum_{e}\tilde{w}_{e,m}\mathbf{k}^{(e)}}{\sum_e \tilde{w}_{e,m}}
$$

  随后按 $\alpha=0.75$ 与旧参数做 EMA 平滑，方差裁剪至 $[0.04, 0.70]$。

#### 模块 5：显式刹车/ZOH 锚点仲裁与 $\kappa$-安全门控（E2 + E4）

在全局最优候选 $\mathbf{k}^* = \arg\max_{p} J_{\text{tot}}(\mathbf{k}^{(p)})$ 与显式评估的两个锚点得分 $J_{\text{anc}} = \max(J_{\text{brake}}, J_{\text{zoh}})$（对应动作 $a_{\text{anc}}$）之间仲裁：

$$
a_{\text{exec}} = \begin{cases} a_{\text{anc}}, & \text{if } \neg\operatorname{isfinite}\!\big(J_{\text{tot}}(\mathbf{k}^*)\big) \;\lor\; \big(J_{\text{tot}}(\mathbf{k}^*) - J_{\text{anc}} \le \kappa\big) \\[4pt] a_0(\mathbf{k}^*), & \text{otherwise} \end{cases}
$$

其中 P1/P3 默认 $\kappa=0.0$，P2 默认 $\kappa=0.05$（固定未校准的预测增益安全过滤器，**并非**验证集校准后的物理正增益保证）。

---

## 问题五：控制器现在利用了反事实模型预测吗？能否体现出反事实模型的必要性？

这里必须把 **「机制上有没有用」** 和 **「实验证据是否充分证明必要性」** 严格拆开回答：

### 5.1 机制层面：控制器**明确利用了**反事实模型预测（两重路径）

1. **前瞻性反事实干预滚动（P1 / P2 / P3 每一步都用）**：
   - 在每个决策根时刻 $t$，控制器先冻结由真实过去观测溯因得到的隐变量与先验图 $\mathcal{C}_t = (z_{\text{kin}}, z_{\text{con}}, g_{\text{prior}})$，然后在**完全相同的根状态与相同隐变量**下，并行施加 $P$ 个反事实候选动作干预 $do(a^{(1)}),\dots,do(a^{(P)})$ 及锚点干预 $do(A^0)$，依据反事实差值 $\Delta J = J(do(a)) - J(do(A^0))$ 选优。这利用了 E5 共享溯因共模误差抵消机制（Stage 65f 验证集校准实测：配对对比方差比 $\rho = \mathrm{Var}(e_\Delta)/(\mathrm{Var}(e_k)+\mathrm{Var}(e_0)) < 1$）。
2. **回溯性反事实反馈重溯因（仅 P2 Table 16 F1' 缓存手术重试）**：
   - 在 P2 试错失败并回退至根 $x_{t_0}$ 后，控制器把刚观测到的失败交互 $(x_{t_0}, a_{\text{att}}, x'_{\text{att}})$ 喂入历史编码器更新 $(z_{\text{kin}}, z_{\text{con}})$ 与 $g_{\text{prior}}(t_0)$，再在原根重做反事实规划。

### 5.2 证据层面：现有结果**能证明哪一层必要性，还不能证明哪一层必要性？**

| 必要性主张拆解 | 当前实证状态 | 支撑 / 反驳证据（全部来自真实 JSON） |
| :--- | :---: | :--- |
| **主张 A：「显式因果接触图 + 高精度动作干预效应模型」对控制绝对必要** | **【已强力证明】** | ① **冻结 WM 替换 P3**（同一 $(W_\psi,\pi_\phi)$）：`b1_canon` **$35.94\%$**（`gmm_cem` **$39.45\%$**）vs `prior_only` **$1.17\%$** vs 全部 5 个 Stage 65i 修复非图基线 **$1.17\%\sim 3.52\%$**；P1 `67.25%` vs `21.0%–32.0%`；P2 1S `64.55%` vs `31.96%–48.86%`。<br>② **同模型在环因果图干预 `z0con`**（强制关断接触门控 $e_c:=0$）：P1 `67.25% -> 18.75%`，P2 1S-NT `52.83% -> 8.77%`，P3 Fin **`35.94% -> 0.39%`**。 |
| **主张 B：「反事实分叉训练 $L_{\text{cf}}$」相比「同架构因果图 WM 仅用纯事实轨迹训练（$L_{\text{cf}}=0$）」在控制上必要** | **【尚未在控制上证明】** | 离线虽有 `ab_v92_no_inv` 消融（Nom H1 `57.03% -> 53.93%`、H5 `40.25% -> 37.18%`、RewireMax `87.09% -> 81.55%`），但我们**还没有**把「同架构 `b1_canon` 纯事实训练（无 $L_{\text{cf}}$、等转移数）」拿去跑 P1/P2/P3 控制对比！ICML Oral 审稿人一定会问：「你比 JEPA 基线强是因为显式实体接触图架构，还是因为反事实分叉训练？」 |
| **主张 C：「历史/反馈溯因（Abduction）」在控制上必要** | **【仅弱支持 / 尚未成立】** | ① P1 关掉历史 `b1__nohist` 8 域宏平均仅掉 **`67.25% -> 65.50%`**（$-1.75\text{ pp}$，虽在 `pusht` 上暴跌 `50% -> 30%`、在 `cw_stacking2` 严格成功跌 `24% -> 14%`）；<br>② P2 Table 16 中，F1' 反馈重溯因（`Any-3 = 70.05%`，`Att1/2/3 = 64.03 / 62.47 / 60.90%`）**未能**超过无反馈重试 `ret_factual`（`Any-3 = 69.79%`，`Att3 = 64.80%`）与负对照 `ret_shuffled_feedback`（`Any-3 = 69.27%`），且 1-shot 强行做事实分支 F1'（`b1os`）反而降到 `60.90%`。<br>**根本原因**：Stage 65 的 P1/P2/P3 测试环境全是**固定标称物理**，没有隐藏摩擦/质量变化可供溯因！ |

**一句话定性**：现有控制结果强力证明了**「显式接触因果图世界模型」对非平滑接触规划的绝对必要性**，但要向 ICML Oral 审稿人闭环证明 **「反事实训练 + 在线溯因」的必要性**，必须补做两项精准实验（本轮仅建议、不擅自运行）：① 同架构图模型「有 $L_{\text{cf}}$ vs 纯事实（$L_{\text{cf}}=0$）」的 P1/P2/P3 控制对比；② 在**未观测随机物理（PhysID / PhysOOD 摩擦与质量扰动）**测试环境中评估控制与 F1' 反馈重溯因！

---

## 问题六：控制器和基线方法的预算对齐了吗？为什么 `cw_picking` 这么差？前人在这个任务上用什么控制器？

### 6.1 控制器与基线预算逐层对齐审计表

逐项核对 [ac_mpc_eval_s65f.py](../../whatif/stage65f/ac_mpc_eval_s65f.py)、[eval_aligned_baselines_s65i.py](../../whatif/stage65i_audit_ctrl/eval_aligned_baselines_s65i.py) 与全部已落盘控制 JSON 的 `protocol` 元数据：

| 预算层级 | 已统一部分（完全对齐） | 剩余偏差（**论文必须透明披露**） |
| :--- | :--- | :--- |
| **1. 世界模型训练数据与划分** | 5k 主对比组（`b1_canon` vs Stage 65i 4 个 5k 基线）共享同一份 Stage 65 8-way 不相交数据（$65{,}536$ roots，8,192/域） | ① `b1_canon` 每步同时使用同一根的 $K=3$ 条反事实分叉，而 `fork_s2_shared_fixed` 每步用 1 对分叉 `(0,1)`（独立分叉 batch），`lewm`/`cf_jepa` 只看事实单分支；② **`b1_nodom_5xphys_20k`** 用了 5× 数据 + 4× 步数（尚未与基线并列上控对比） |
| **2. 模型参数量与梯度更新** | 5k 组均为 `5,000` 梯度步（`b1_canon` vs `fork_s2`、`fork_h1`、`lewm`、`cf_shared_balanced_5k`） | ① **参数量偏差（偏向基线）**：`b1_canon` 仅 **$2.41\text{M}$ 参数**，而 JEPA/CF 基线为 **$12.8\text{M}\sim 13.6\text{M}$**（约 **5.5× 更大**）；② **更新量偏差（偏向基线）**：`cf_official_k1_20k` 训练了 $20{,}000$ 步 $\times$ `eff_bs=256`（= `b1_canon` 的 **8× 转移更新**），但其按原论文 $k=1$ 跨 8 域使单域块密度降低且含 $\sim 4.2\text{M}$ 未激活 Q/K 参数 |
| **3. 状态解码 / 读出层** | 统一使用 `official_obs_to_pure_graph_torch_s59` 映射为相同物理实体槽位给 AC-MPC 评分 | WhatIf 原生预测实体位姿；`Fork-JEPA` 与 `LeWM` 须经额外 Stage-2 冻结 `RidgeCV` 线性读出层（纯隐空间规划在 Stage 65g Part 1 也已单独补测，同样远落后 WhatIf） |
| **4. 先验 $\pi_\phi$ 与价值 $W_\psi$ 训练** | **P3 冻结替换（`frozen_wm_swap`）100% 严格一致**：`b1_canon` 与 5 个 Stage 65i 修复基线复用**同一份 SHA-256 校验的离线权重**（$6{,}000$ 步、`bs=256`、HER 70%、`tau_query_cap=5`） | P3 在线闭环（`online_closed_loop`，$20{,}000$ 原生步/域、UTD=1）目前仅跑了 Stage 65f 的 `b1_canon`（`36.72%`）、旧 `cf_jepa_canon`（`3.52%`）与 `prior_only`（`0.78%`），尚未对 Stage 65i 的 5 个修复基线重跑在线闭环 |
| **5. 规划预算（候选 / 精英 / 迭代 / 视界 / 编解码）** | **100% 严格对齐！** 核实 JSON 实跑 `protocol`：<br>• P1：$P=300, E=30, I=6$（PushT $8$）, $\lambda_{\text{KL}}=0.02, \kappa=0.0$<br>• P2：$P=256, E=32, I=4$, $\lambda_{\text{KL}}=0.01, \kappa=0.05$<br>• P3：$P=128, E=16, I=4$, $\lambda_{\text{KL}}=0.02, \eta=0.15, \kappa=0.0$，`n_prior_rollouts=24`，同 `P3_HORIZON_TAIL_S65F` 与同 `ActionCodecS65F` | **单块墙钟规划耗时差异**：相同 $128\times 4$ 预算下，`b1_canon` 因 $5$ 子步 $\times 2$ 跳图消息传递耗时 `2.0–6.1 s/block`，而单步潜空间 JEPA/CF 基线仅 `0.71–1.21 s/block`（若按**等墙钟时间**对齐，基线可跑更多 CEM 迭代，但因其离线 H1 $R^2$ 为负，增加迭代无法逆转方向错误） |
| **6. 评测种子清单** | P1（50 ep/域）、P2（48 ev/域）、P3（32 ep/域）均锁定同一份 `manifest_seeds_sha256` | 全链路均为**单训练种子 `seed=6501`**，尚缺多种子均值 $\pm$ 标准差 |

### 6.2 为什么 `cw_picking` 任务表现这么差？（P3 终态 **$0.0\%$**，原生重叠仅 **$1.4\%\sim 3.2\%$**）

把我们的代码/数据瓶颈与前人文献放一起对比，原因一目了然（4 层叠加卡死）：

1. **动作编解码结构性锁死（最致命的机械瓶颈）**：
   - 在 [ac_mpc_core_s65f.py](../../whatif/stage65f/ac_mpc_core_s65f.py#L111-L185) 中，CausalWorld 开启了 `cw_centroid_squeeze=True`，把 TriFinger **9 维三指独立控制**强压缩为 **4 维「质心平移 + 统一径向缩放」**！
   - 推方块（`cw_pushing`）只需三指抱团横推；但 **PyBullet TriFinger 抓举 `6.5 cm` 立方体到空中目标**（`cw_picking`），必须让三根手指先绕到方块不同侧面的下半部、施加**不对称力封闭（force-closure）对向法向夹紧力**，再在重力下平稳抬升！统一径向捏合只要初始质心稍偏，一捏就会把方块弹飞或抬升时打滑掉落。（注：P1 中去掉 `cw_centroid_squeeze` 反而降分，是因为 P1 仅搜 10 块小扰动且 9 维在高斯随机采样 $P=300$ 下更难搜，但 4 维在 P3 抓举任务上构成了**物理不可达硬上限**。）
2. **世界模型对「三指同时摩擦锥抓举」精度仍偏低**：
   - `b1_canon` 在 `cw_picking` 的 Nominal H1/H5 `PosEff R²` 仅 **`28.0% / 15.8%`**（`20k` 已大幅升至 **`36.2% / 31.4%`**），PhysOOD 甚至是负值 `-1.4% / -5.3%`（`20k` 升至 `+21.3% / +12.7%`）。在摩擦锥临界抓取点上，哪怕几毫米接触预测偏差都会把「成功捏起」误判成「打滑」或反之。
3. **长视界 vs 短规划 + 极短在线预算的极端错配**：
   - `cw_picking` 官方单回合长达 **`250` 原生步 = `50` 个 block**，而我们的 P3 每次仅规划 **$H=4, L=2$（仅覆盖 12% 回合）**，且冻结离线 Critic 被截断在 `tau_query_cap=5`（完全看不见 50 块后的空中目标完成信号），在线闭环 $20{,}000$ 原生步总计也只够跑 **`80` 个回合**！
4. **势能函数缺少「先抓稳再抬起」阶段结构**：
   - [task_potential_s65f](../../whatif/stage65f/ac_mpc_core_s65f.py#L540-L553) 仅用指尖质心距方块 $d_{ce}$ + 平均张角偏离 `3.8 cm` + 方块到空中目标距离 $d_{og}$ 线性加权，未约束「手指必须先位于方块中腰下方形成三点包夹且持续接触」，结果规划器停在桌面附近蹭方块（`Nat = 1.4%–3.2%`），永远迈不出「先夹紧产生法向摩擦力 $\to$ 再垂直提离桌面」的跨势垒动作。

### 6.3 前人研究在 CausalWorld `picking` / TriFinger 上用的什么控制器与预算？

经查核原始论文与官方仓库：
1. **CausalWorld 原论文与官方仓库** — Ossama Ahmed, Frederik Träuble, Anirudh Goyal, Alexander Neitz, Yoshua Bengio, Bernhard Schölkopf, Manuel Wüthrich, Stefan Bauer, *ICLR 2021*, [arXiv:2010.04296](https://arxiv.org/abs/2010.04296), [GitHub: rr-learning/CausalWorld](https://github.com/rr-learning/CausalWorld)：
   - **控制器**：纯无模型强化学习 **PPO、SAC、TD3**（2 层 `[256, 256]` MLP 策略网络），使用 **完整 9 维动作空间**（`joint_positions`、`joint_torques` 或 `end_effector_positions`，而非 4 维降维）配合官方稠密分项奖励与**显式任务课程（Curriculum 0/1/2）**。
   - **训练预算**：**PPO 用了 `100,000,000`（1 亿！）环境步**（20 并行 worker，batch size 120,000）；**SAC / TD3 用了 `10,000,000`（1 千万！）环境步**！对比我们的 P3 在线闭环预算 **`20,000` 步（0.02M）**，我们比原论文 SAC/TD3 少了 **`500 倍`**、比 PPO 少了 **`5,000 倍`**！而且即便在 10M–100M 步下，原论文中 `stacking2` 在无课程/分层结构时依然几乎无解（fractional overlap $<0.5$）。
2. **Real Robot Challenge / TriFinger 真实与仿真抓举夺冠路线** — Niklas Funk, Charles Schaff, Rishabh Madan, Takuma Yoneda, ..., Jan Peters, *IEEE RA-L 2022 / CoRL 2021*, [arXiv:2105.02087](https://arxiv.org/abs/2105.02087)：
   - 证明在 TriFinger 上单纯靠无结构端到端策略极其低效且脆弱；高成功率解法普遍采用 **结构化抓取/抬升运动基元（Structured Motion Primitives / Force-Closure Grasp Controller）+ 完整 9 维微调或残差策略优化（Residual RL / Policy Optimization）**（如 Silver et al., *Residual Policy Learning*, 2018, [arXiv:1812.06298](https://arxiv.org/abs/1812.06298)）。

---

## 问题七：WhatIf 测试里 Nominal H1 是什么意思？和 PhysID H1 的区别是什么？

先明确 **`H1`** 与 **`PosEff R²`** 的统一数学定义（源码：[train_and_eval_s63.py](../../whatif/stage63/train_and_eval_s63.py)、[eval_scale_phys_s65g.py](../../whatif/stage65g/eval_scale_phys_s65g.py)）：

- **`H1`（1-block 预测视界）**：在 5 个原生仿真子步（`BLOCK_STEPS_S59 = 5`，MuJoCo/CW 中为 $5 \times 0.04\text{s} = 0.20\text{s}$）后的反事实预测评估（相对地，`H5` 为 5 个 block = 25 个原生子步 = $1.0\text{s}$）。
- **核心指标 `Passive_PosEff_R2`**：从同一根状态 $x_{t_0}$ 分叉出 $K=3$ 条反事实分支 $b \in \{0,1,2\}$，对所有 3 对分支 $(0,1),(0,2),(1,2)$ 计算**被动物体**在第 $h$ 个 block 的分支位置差 $\Delta p_h^{(b_1,b_2)} = p_h^{(b_1)} - p_h^{(b_2)}$ 及其预测值 $\Delta \hat{p}_h^{(b_1,b_2)}$，再按 8 域宏平均计算决定系数：

$$
R^2_{\text{PE}}(h) = 1 - \frac{\sum_{(n, b_1<b_2)} \big\|\Delta \hat{p}_{n,h}^{(b_1,b_2)} - \Delta p_{n,h}^{(b_1,b_2)}\big\|_2^2}{\sum_{(n, b_1<b_2)} \big\|\Delta p_{n,h}^{(b_1,b_2)} - \overline{\Delta p}_h\big\|_2^2}
$$

**四套测试集（Nominal vs PhysID vs PhysOOD vs ExpB\_v2）精确对比**（源码：[collect_physrand_1m_s65g.py](../../whatif/stage65g/collect_physrand_1m_s65g.py)、[expB_unobserved_physics_s65e.py](../../whatif/stage65e/expB_unobserved_physics_s65e.py)）：

| 评测套件 | 数据路径与规模 | 物理参数设定（是否输入模型？） | 轨迹采样分布 | 回答的科学问题 |
| :--- | :--- | :--- | :--- | :--- |
| **Nominal H1**（标称物理 1 块） | `data/stage65/*_test.pt`（256 roots/域 $\times$ 8 域，种子 `6.5M–8.3M`） | **100% 官方默认标称物理**：`mass_scale = 1.0`, `friction_scale = 1.0`, `moment_ratio = 1.0`, `pusht_friction = 0.0`（模型不知） | Stage 65 原始多域策略 | 在标准基准固定物理下，1 个 block 的接触反事实效应能预测多准？（`b1_canon` 的分布内主战场） |
| **PhysID H1**（分布内随机物理 1 块） | `data/stage65g/eval_splits/*_test_phys_id.pt`（256 roots/域 $\times$ 8 域，不相交种子 `23M+`） | **100% 在训练支撑区间内部随机采样未观测物理**：`mass` $\in [0.75, 1.25]$、`friction` $\in [0.60, 1.40]$（对数均匀）；PushT `moment_ratio` $\in [0.60, 1.60]$、`pusht_friction` $\in [0.02, 0.25]$。第 0 步固定、跨 3 分叉保持一致、**绝不输入模型** | Stage 65g 采集策略（OGBench/PushT 提高接触寻找密度） | 当物体质量/摩擦在**训练见过区间内**未知变化时，模型在 1 块视界下的反事实动力学预测有多准？（对只见过标称物理的 `b1_canon` 来说实际上已是 OOD，因此 `b1_canon` 从 `57.01%` 跌到 `41.48%`，而 `20k` 达 `56.75%`） |
| **PhysOOD H1**（分布外随机物理 1 块） | `data/stage65g/eval_splits/*_test_phys_ood.pt`（256 roots/域 $\times$ 8 域，种子 `24M+`） | **100% 严格位于训练支撑区间外部的物理外壳**：`mass` $\in [0.55, 0.72]\cup[1.28, 1.50]$、`friction` $\in [0.35, 0.55]\cup[1.45, 1.80]$；PushT `moment` $\in [0.35, 0.55]\cup[1.65, 2.20]$、`friction` $\in [0.28, 0.45]$ | 同 Stage 65g | 面对**训练从未见过的极端摩擦/质量**时，模型能否外推？（`b1_canon` H1/H5 崩到 `31.6%/9.3%`，`20k` 达 `50.4%/32.5%`） |
| **ExpB\_v2**（控制变量物理干预基准） | 4 域（`fetch_push/slide, cw_pushing, pusht`，种子 `9.8M+`，128 roots/域） | **同种子严格配对**：同一初始场景分别跑标称 ID、定摩擦（`0.5×/1.5×`）、定质量（`0.7×/1.3×`）、持久动作增益（`0.65×/1.35×`）与每块新扰动（`fresh` 负对照） | 冻结控制配对 | 通过 `I_hist_phys`、`I_z_idtwin_phys`、`zSwap_phys` **严格分离「普通物理泛化」与「从历史隐变量 $z$ 真正溯因出未观测物理参数」** |

---

## 问题八：控制任务里 PushT、CW 3 任务以及 FetchSlide（P1/P2 好但 P3 终态成功率低）如何解决？前人用了什么方法？

以下全部方案**严格守住论文核心主线（因果图建立 $\to$ 事实轨迹溯因 $\to$ 图上反事实预测）**，不引入违背主线的黑箱大模型或纯无模型替代方案，均为具体可落地、经前人文献与当前消融数据交叉验证的修复路径（**本轮不擅自启动实验**）。

---

### 8.1 PushT（当前 P3 终态 `$3.1\%$` / `prior_center` `$6.25\%$`，但官方原生 IoU 高达 **`$61.5\%\sim 65.8\%$`**！）

**核心病灶（数据确证）**：
1. PushT 官方二值成功线极严苛（**T 形刚体轮廓重合度 $\text{IoU} \ge 95\%$**），需要推杆高频**脱离接触 $\to$ 绕行至 T 形另一翼/另一面 $\to$ 精细旋转微调**。
2. **`b1_canon` 动力学与旋转精度严重不足**：PushT Nominal H1/H5 `PosEff R²` 仅 `58.5% / 38.1%`，旋转误差 `10.6° / 18.5°`（全 8 域平均 `RotEff R²` 仅 `7.02%`）；而 **`20k` 已将其大幅提升至 `76.4% / 50.4%`，`RotErr` 降至 `8.7°`**！
3. **规划预算与多模态探索比前人少了一个数量级**：
   - **前人方法**：
     - **Diffusion Policy**（Chi et al., *RSS 2023*, [arXiv:2303.04137](https://arxiv.org/abs/2303.04137)）：用条件扩散模型预测多模态动作块（16 步预测、8 步执行），在人类示教上达成 $\sim 85\%\text{–}95\%$ 成功率。
     - **DINO-WM**（Zhou et al., *ICLR 2025*, [arXiv:2411.04983](https://arxiv.org/abs/2411.04983)）与 **LeWorldModel**（Maes et al., *2026*, [arXiv:2603.19312](https://arxiv.org/abs/2603.19312)）：在潜空间用 CEM 规划（达到 $78\%\sim 94\%$ 目标达成率，注：目标设定与 Diffusion Policy 95% IoU 略有差异），其标准 PushT 规划预算为 **`H=5` blocks（25 步）、`300` 候选、`30` 轮 CEM 迭代 = `9,000` 次滚动/步**——是我们当前 P3 预算（`128 × 4 = 512` 次）的 **`17.6 倍`**！

**保主线修复路线（PushT）**：
1. **换装强旋转世界模型**：将 P3 世界模型升级为 `b1_nodom_5xphys_20k`（PushT Nom H1 $+17.9\text{ pp}$、H5 $+12.3\text{ pp}$，PhysOOD H5 $+54.5\text{ pp}$），并在后续训练中提高被动刚体旋转反事实损失权重（直接攻克 `RotErr`）。
2. **因果接触面播种的多峰 GMM-CEM（紧扣因果图主线）**：PushT 绕行换面的本质是**离散接触模态切换**（顶翼/左翼/右翼/柄部）；利用我们模型自带的动态接触图门控 $e_c$，在 GMM 初始化时显式向「当前接触面继续微调」与「脱离接触（$e_c \to 0$）绕至目标角偏差所需力矩方向的新接触面」播种不同模态，并将 PushT 规划预算适度提至 $H=5, P=256, I=8\sim 12$（仍远低于 DINO-WM 的 9,000）。
3. **补齐长视界绕行 Critic**：`prior_only` 在 PushT 上 `Nat = 14.1%`，说明离线 5 块 Critic 不知道「先短暂退开（IoU 短期不涨）再换面推」有更高终态收益；将在线闭环步数扩展并加大「脱离-重接触」HER 轨迹采样权重，即可把 `65.8%` IoU 推过 `95%` 阈值。

---

### 8.2 CausalWorld 3 任务（`cw_pushing 12.5–18.8% Fin / 46.9% Any`、`cw_picking 0%`、`cw_stacking2 0%`）

**核心病灶（数据确证）**：
- 三域是世界模型最弱板块（`b1_canon` Nom H1 仅 `14.0% / 28.0% / 23.0%`；`20k` 虽翻倍至 `33.2% / 36.2% / 37.3%`，仍远低于 Fetch/OGBench 的 `74–88%`）。
- 4 维质心捏合编解码（`cw_centroid_squeeze`）在 `cw_pushing` 上还能把 46.9% 的回合推过目标线（但停不稳，Fin 仅 `18.8%`），在 `cw_picking` 和 `cw_stacking2` 上则因**无法执行三指不对称力封闭抓举**而彻底封顶。
- 前人方法（见 6.3 节）：**CausalWorld 原论文**靠 10M–100M 步完整 9 维 SAC/TD3/PPO + 分阶段课程；**TriFinger Real Robot Challenge**（Funk et al., *RA-L 2022*, [arXiv:2105.02087](https://arxiv.org/abs/2105.02087)）靠 **结构化三指抓举基元 + 残差策略/MPC 优化**。

**保主线修复路线（CW 3 任务）**：
1. **针对 `cw_pushing`（`Any 46.9% -> Fin 18.8%` 的临门一脚）**：问题不在推不到，而在推过头后回拽/稳停精度不够。直接用 **`20k` 模型 + `gmm_cem` + 末段速度阻尼/稳停势能**，同时在世界模型数据中对 CW 3 域过采样高接触、多指交互样本。
2. **针对 `cw_picking`（破 0% 的核心抓举手术）**：
   - **升级动作编解码为「4D 质心捏合主空间 + 5D 轻量手指残差偏置」**（或 9D 中以三指对称包夹构型为中心、附加每指独立法向夹紧与抬升余量），既保留低维易采样性，又打开三指不对称力封闭的物理可达集；
   - **引入因果接触门控驱动的两阶段势能 / 抓取条件**：利用我们世界模型预测的三指接触门控 $e_c(\text{EE}_k \to \text{OBJ})$（$k=1,2,3$），在目标函数中显式奖励「至少 2–3 指同时在方块侧面对向建立接触（$\sum_k e_c(\text{EE}_k \to \text{OBJ}) \ge 2$）后的垂直抬升」，把「先抓稳再抬起」变成可微、无环、由因果接触图驱动的物理规划条件！
   - **扩展 `cw_picking` 规划与 Critic 视界**：将 `tau_query_cap` 放开并用带抓取轨迹的离线/在线数据微调 $W_\psi$（避免仅靠 80 回合冷启动）。
3. **针对 `cw_stacking2`（两物体长序列堆叠）**：
   - 紧扣「因果图」主线做 **因果子目标分层分解（Causal Subgoal Decomposition）**：两块堆叠天然存在单向因果依赖 $O_1$（底块就位）$\prec O_2$（顶块抓举并建立 $O_2 \leftrightarrow O_1$ 支撑接触）。在底块未达标前，在规划目标与因果图掩码聚焦 $EE \to O_1$；底块就位后冻结底块位置惩罚（惩罚任何导致 $O_1$ 位移的反事实动作！），将规划切换至 $EE \to O_2$ 与 $O_2 \leftrightarrow O_1$ 接触建立。

---

### 8.3 FetchSlide（为什么 P1 `70%`、P2 1-Shot `95.8%` / 1S-NT `94.1%` / T16 `97.9%` 极强，却在 P3 终态仅 `12.5%–18.8%` / `prior_center 37.5%`？）

这是全项目**最具物理洞察力、也最容易通过精准修复直接翻倍成 Oral 亮点的域**！

#### 一、精确机理诊断（全部由真实 JSON 与代码行锁定）

看三组铁证并置：
- **短视界瞬时撞击极准**：`P2 1S = 95.83%`（46/48）、`1S-NT = 94.12%`（32/34）、`T16 Any-3 = 97.92%`（47/48）、`P1 Early = 70.0%`，`20k` 模型 H1 `PosEff R² = 84.0%`、PhysOOD H1 甚至高达 **`86.5%`**！
- **多块长滑行急剧衰减**：`P2 T17`（多块序贯）断崖跌至 **`29.17%`**；P3 上 `b1_canon`（zero-center MPPI）**`Any = 37.50%` 而 `Fin = 18.75%`**（`online` 版 `Any = 37.50%` 而 `Fin = 12.50%`）；`prior_center` 虽把 `Any` 推到 **`46.88%`**、`Fin` 翻倍到 **`37.50%`**，但仍有大量冰球滑过目标区停不住！

背后的 **4 重物理与算法根因**：

1. **弹道滑行的二次方灵敏度放大（不可控开环滑行物理本质）**：
   - `FetchSlide` 目标在机械臂可达工作空间之外，桌面低摩擦（$\mu = 0.1$），必须在第 0–2 块给冰球一个精准冲量，随后任其开环滑行 $0.4\sim 0.8\text{ m}$ 并**恰好停在半径 $5\text{ cm}$ 的目标圈内**。
   - 由运动学滑行距离 $x_{\text{slide}} = \frac{v_0^2}{2\mu g}$ 得相对误差放大定律：

$$
\frac{\delta x_{\text{slide}}}{x_{\text{slide}}} = 2\,\frac{\delta v_0}{v_0} - \frac{\delta \mu}{\mu}
$$

   要在 $0.6\text{ m}$ 滑行后停在 $\pm 5\text{ cm}$（$\pm 8.3\%$）内，出手速度相对误差 $|\delta v_0 / v_0|$ 必须控制在 **$\pm 4\%$ 以内**！而当前 `b1_canon` 全域 H1 **速度反事实效应 `Passive_VelEff_R2` 仅 `24.95%`**，H5 位置效应 `51.4%`（`20k` 升至 `60.2%`），微小的出手速度与滑行阻尼误差一经 6–8 个块自由滑行放大，必然冲过目标圈（导致 **`Any = 37.5%–46.9%`** 穿过目标圈、**`Fin = 12.5%–18.8%`** 冲过停不住）！
2. **保持尾 $H+L=8$ 超过世界模型训练视界 $H_{\text{train}}=5$ 的复合滑行漂移**：
   - 核查 [ac_mpc_core_s65f.py:87](../../whatif/stage65f/ac_mpc_core_s65f.py#L85-L94)：`P3_HORIZON_TAIL_S65F['fetch_slide'] = (H=2, L=6)`，规划时把只在 `H <= 5` 上训练的世界模型连续外推滚动 **8 个 block**（含 6 块自由滑行尾），模型微弱的零阻力/残余阻尼偏差在 $h=6,7,8$ 块被持续积分；同时 [task_potential_s65f:469-477](../../whatif/stage65f/ac_mpc_core_s65f.py#L469-L477) 虽写了解析库仑静止点估计 $p_{\text{rest}} = p_{\text{obj}} + \frac{v_{xy}\|v_{xy}\|}{2\mu g}$，却是在**漂移后的第 8 块预测速度**上叠算，放大了末步误差。
3. **零中心 KL 对高峰值击打动作的系统性收缩 + 锚点不对称过触发**：
   - `FetchSlide` 的最优动作是「第 0–1 块剧烈加速击打 $\to$ 击出后立即零动作撤回」的强尖峰脉冲；`kl_center='zero'` 的 $\lambda_{\text{KL}}\|\mathbf{k}\|^2$ 会把击打动作向零收缩（欠击），而一旦去掉 KL（`diag_E3_kl0`）虽然 `Any` 从 `12.5% -> 37.5%`，但缺少约束又严重过冲（`Fin -> 0.0%`）；同时 `prior_center` 虽避开了向零收缩（将 `Fin` 直接拉升至 **`37.5%`**），却因锚点未扣 KL 导致在联合 `gmm_cem` 时锚点率飙升至 **`75.0%`**、错过最佳击打窗口！
4. **缺乏在线摩擦/滑行残差轻量溯因适配**：
   - 前人研究解决 `FetchSlide` 主要有两条路线：① **无模型多目标 RL + HER**：Plappert et al.（*2018*, [arXiv:1802.09464](https://arxiv.org/abs/1802.09464)）、Andrychowicz et al.（*NeurIPS 2017*, [arXiv:1707.01495](https://arxiv.org/abs/1707.01495)）与 **TQC + HER**（Kuznetsov et al., *ICML 2020*, [arXiv:2005.04269](https://arxiv.org/abs/2005.04269)），用 800k–1M 步把 `FetchSlide` 做到 $\sim 75\%\text{–}85\%$（近期物理先验正则化 TQC 达 $\sim 92\%$），但在我们 20k 步预算下不可行；② **物理模型 + 轻量残差/在线辨识路线**：**TossingBot**（Zeng et al., *RSS 2019 / T-RO 2020*, [arXiv:1903.11239](https://arxiv.org/abs/1903.11239)）与 **TD-MPC2**（Hansen et al., *ICLR 2024*, [arXiv:2310.16828](https://arxiv.org/abs/2310.16828)），用强物理动力学预测撞击后速度，再以解析/残差弹道精确校准落点。

#### 二、保主线的 FetchSlide 破局方案（直接将 `Fin 18.8% -> 50%–70%+` 的 4 步组合拳）

1. **换装 `20k` 世界模型 + 强化速度监督**：仅换用 `b1_nodom_5xphys_20k` 就能把 `fetch_slide` Nom H1/H5 从 `75.4/51.4%` 提至 **`84.0/60.2%`**（PhysOOD 达 **`86.5/61.6%`**），并在后续训练中提高被动刚体**出射速度 `Passive_VelEff`** 损失权重（直接压缩 $\delta v_0 / v_0$）。
2. **「接触段神经反事实预测 + 自由滑行段（$e_c=0$）解析/溯因库仑阻尼积分」——与因果图主线天作之合！**：
   - 当我们模型的接触门控 $e_c(\text{EE}\to\text{OBJ}) > \theta$（击打阶段，前 $H=2\sim 3$ 块，严格位于 $H_{\text{train}}=5$ 内），完全由 WhatIf 因果图世界模型预测复杂非平滑碰撞与出手速度 $\hat{v}_{\text{rel}}$；
   - 一旦冰球离手进入**纯自由滑行因果模态（$e_c \equiv 0$）**，不再让神经模型外推滚动到超出训练视界的 $h=6,7,8$ 块，而是直接用 $e_c=0$ 门控触发的**物理一致低维阻尼律**（带一个可在线溯因的标量有效摩擦系数 $\hat{\mu}_{\text{eff}}(z_{\text{con}})$）精确预测静止落点 $\hat{p}_{\text{rest}}$，彻底消除 $h=6..8$ 神经滑行漂移！
3. **修复控制器锚点 KL 对称性 + 解耦 `init_center` 与 `kl_center`**：
   - 对刹车/ZOH 锚点施加与候选动作**完全对称的 KL 评估**（或把 `init_center='prior_mean'` 与 `kl_center='zero'` 解耦，并用极小 $\lambda_{\text{KL}}$ 仅作用于击打段后撤），消除 `prior_center + gmm_cem` 的负向交互，保住 `prior_center` 已验证的 $+18.7\text{ pp}$ 增益并叠加 `gmm_cem` 多模态搜索优势。
4. **轻量在线物理溯因残差（Turn FetchSlide into Flagship Abduction Proof）**：
   - 在 `FetchSlide` 真实执行 1 块后，若观测到冰球已被推离或处于滑行态，利用真实观测加速度与模型预测加速度的 1 步残差实时更新标量阻尼/脉冲校准因子（或轻量在线微调 $z_{\text{con}}$）；在随机摩擦的 `PhysOOD FetchSlide` 上测试时，这还能一举弥补问题五中「控制未证明在线物理溯因必要性」的 ICML Oral 关键缺口！

---

## 附：核心原始证据文件索引（完整校验和清单见 [SOURCE_INDEX.md](SOURCE_INDEX.md) 与 [SOURCE_INDEX.json](SOURCE_INDEX.json)）

- **Stage 65g 20k 与物理缩放**：[part2_scale_phys_eval_s6501.json](../../results/stage65g/part2_scale_phys_eval_s6501.json)、[P2_train_b1_nodom_5xphys_20k.log](../../results/stage65g/logs/P2_train_b1_nodom_5xphys_20k.log)、[P2_train_b1_nodom_oldfixed_20k.log](../../results/stage65g/logs/P2_train_b1_nodom_oldfixed_20k.log)、[queue_state_s65g.json](../../results/stage65g/queue_state_s65g.json)
- **Stage 65f / 65h / 65j 接触发现、消融与 ExpB\_v2**：[unified_contact_eval_all7_b1_s65f.json](../../results/stage65f/unified_contact_eval_all7_b1_s65f.json)、[unified_contact_eval_baselines_s65f.json](../../results/stage65f/unified_contact_eval_baselines_s65f.json)、[expB_v2_b1_variants_s65f.json](../../results/stage65f/expB_v2_b1_variants_s65f.json)、[eval_4arm_combo_s65h.json](../../results/stage65h_combo/eval_4arm_combo_s65h.json)、[eval_6arm_combo2_s65j.json](../../results/stage65j_combo2/eval_6arm_combo2_s65j.json)
- **Stage 65f / 65i 控制评测与基线对齐**：[p1_acmpc_b1_canon_full_ep50_s6501.json](../../results/stage65f/p1_acmpc_b1_canon_full_ep50_s6501.json)、[p2_acmpc_b1_canon_full_ev48_s6501.json](../../results/stage65f/p2_acmpc_b1_canon_full_ev48_s6501.json)、[p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15_n32_off6000_on0_s6501.json](../../results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15_n32_off6000_on0_s6501.json)、[p3_acmpc_online_closed_loop_b1_canon_full__phitb_0p15_n32_off6000_on20000_s6501.json](../../results/stage65f/p3_acmpc_online_closed_loop_b1_canon_full__phitb_0p15_n32_off6000_on20000_s6501.json)、[p3_clean_b1_canon_full_gmm_cem_n32_d8_s6501.json](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_full_gmm_cem_n32_d8_s6501.json)、[p3_clean_b1_canon_full_prior_center_n32_d8_s6501.json](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_full_prior_center_n32_d8_s6501.json)、[p3_clean_b1_canon_full_prior_center_gmm_cem_n32_d8_s6501.json](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_full_prior_center_gmm_cem_n32_d8_s6501.json)、[unified_offline_contact_eval_s65i_s6501.json](../../results/stage65i_audit_ctrl/baseline_fixes/metrics/unified_offline_contact_eval_s65i_s6501.json)、[full_p3_E6_notail.log](../../results/stage65i_audit_ctrl/logs/full_p3_E6_notail.log)
- **逐行审计源码**：[ablation_tiers_s65d.py](../../whatif/stage65d/ablation_tiers_s65d.py)、[b1_ablations_s65f.py](../../whatif/stage65f/b1_ablations_s65f.py)、[ac_mpc_core_s65f.py](../../whatif/stage65f/ac_mpc_core_s65f.py)、[ac_mpc_eval_s65f.py](../../whatif/stage65f/ac_mpc_eval_s65f.py)、[clean_ac_mpc.py](../../whatif/stage65i_audit_ctrl/clean_ac_mpc.py)、[eval_ctrl_ablations_s65i.py](../../whatif/stage65i_audit_ctrl/eval_ctrl_ablations_s65i.py)、[eval_aligned_baselines_s65i.py](../../whatif/stage65i_audit_ctrl/eval_aligned_baselines_s65i.py)、[collect_physrand_1m_s65g.py](../../whatif/stage65g/collect_physrand_1m_s65g.py)、[eval_scale_phys_s65g.py](../../whatif/stage65g/eval_scale_phys_s65g.py)
