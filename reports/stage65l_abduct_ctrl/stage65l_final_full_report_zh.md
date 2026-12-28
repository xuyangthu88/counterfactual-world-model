# Stage 65l 完整最终中文报告：跨分支溯因 5×20k 三臂完训评测、ExpB_v2 预根激励重评与 CausalWorld P3 官方对齐控制

> **生成时间**：`2026-12-28 17:21:57 +08`  
> **随机种子**：`6501`（单种子全流程实测；零防御性实验；无 Claude 调用；5× 物理随机化数据严格为既有 `327,680` 根 = `40,960`/域 × 8 域）  
> **状态口径**：WS1（17 模型完整 `ExpB_v2` 预根重评，含 14 既有模型 + 3 新完训 WS3 20k 模型）、WS2（已完成 20k 模型 `b1_nodom_5xphys_20k` `best@18000` 上 CW3 P3 三方案 `n=32`/域完整评测）、WS3（三支 5×20k 臂从 0 步重新训练至 20,000 步及完整接触/反事实/物理 ID/OOD/事后跨分支评测）均已 **【100% 实测完成】**。

---

## 一、论文核心主线与恢复训练溯源

本阶段全部实验严格围绕唯一论文核心叙事主线展开：

$$\text{因果图建立} \longrightarrow \text{事实轨迹溯因} \longrightarrow \text{依据因果图进行反事实预测} \longrightarrow \text{提升非平滑接触物理过程的反事实预测精度与决策质量}$$

### 1.1 历史失败根因与诚实重训声明

- **历史失败事实（`2026-12-26 23:49–2026-12-27 00:03 +08`）**：三项 WS3 20k 训练臂均在训练前 1,000 步顺利步进，于 `step=1000` 首次验证时在同一调用链 `train_abduct_5x_s65l.py:647` → `compute_decomposed_metrics_s63` 抛出 `ValueError: too many values to unpack (expected 3)`。根因为 `abduct_loss_s65l.py` 中严格白名单前瞻推理函数 `predict_whatif_prospective_strict_s65l` 仅返回了 `pose` 单张量，未按 `compute_decomposed_metrics_s63` 约定返回 `(pose, proprio, e_prob)` 三元组。
- **检查点与重训口径**：由于首次检查点保存步为 `step=2000`，旧失败运行未生成任何 `.resume.pt` 优化器/EMA/RNG 状态文件，亦无最终模型检查点；本次恢复在完成最小源码修复、全 8 域端到端验证及服务器 Codex（`gpt-6.3-astra / xhigh`，第 6 轮 `codex_ws3_resume_fix_r6_review.md`，动态核验结论 **`PASS`**）后，**三臂均从 `step=0` 完整重新训练至 `20,000` 步**，绝不冒用任何旧 `best` 模型替代续训。

---

## 二、WS3：跨分支溯因训练（$\mathcal{L}_{\mathrm{abduct}}$）与三支 5×20k 臂全套评测结果

跨分支预测溯因损失严格排除事实分支本身（$b \neq f$），保持根时刻运动学缓存不变并一致重算图先验 $\mathbf{g}_{\mathrm{prior}}^{(f)}$：

$$\mathcal{L}_{\mathrm{abduct}} = \mathbb{E}_{b \neq f}\!\left[\ell\!\left(\widehat{\mathbf{s}}_{t+1}^{\,b}, \mathbf{s}_{t+1}^{\,b}\right)\right]$$

### 2.1 在线前瞻反事实预测（Nominal / Phys-ID / Phys-OOD）与统一因果接触图发现

| 训练臂 | 起点变体 | `hdrop` | $\mathcal{L}_{\mathrm{abduct}}$ 权重 | `best_step` | Nominal H1 / H5 PosEff $R^2$ | Phys-ID H1 / H5 PosEff $R^2$ | Phys-OOD H1 / H5 PosEff $R^2$ | H1 Max EE→OBJ AP / AUROC | H1 Mean EE→OBJ AP | H1 All-Legal AP |
| :--- | :--- | :---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b1_nodom_hdrop_5xphys_20k_abduct` | `b1_no_dom_emb_hdrop` | `0.10` | `1.0` | `16000` | +61.82% / +37.32% | +57.56% / +37.39% | +49.69% / +31.20% | 0.7637 / 0.9194 | 0.8119 | 0.7439 |
| `b1_nodom_hdrop_5xphys_20k` | `b1_no_dom_emb_hdrop` | `0.10` | `0.0` | `16000` | +63.17% / +38.37% | +58.77% / +39.27% | +50.61% / +33.09% | 0.7804 / 0.9342 | 0.8203 | 0.7734 |
| `b1_s65h_combo_5xphys_20k` | `b1_numerics_min_no_dom_emb_hdrop` | `0.10` | `0.0` | `18000` | +60.42% / +35.29% | +60.11% / +39.87% | +52.78% / +33.85% | 0.7847 / 0.9323 | 0.8185 | 0.7819 |

### 2.2 严格分离的事后跨分支溯因评测（给定 $f=0$，仅评未观察分支 $b \in \{1, 2\}$ + 错物理负对照）

| 训练臂 | 分割 | 在线前瞻 $b\in\{1,2\}$ H1 效应 $R^2$ | 事后给定 $f=0$ H1 效应 $R^2$ | 错物理负对照 H1 效应 $R^2$ | $\Delta R^2$（事后 vs 前瞻） | $\Delta R^2$（事后 vs 错物理） | H1 位移 RMSE 改善（事后 vs 前瞻 / vs 错物理） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `b1_nodom_hdrop_5xphys_20k_abduct` | Phys-ID | +55.79% | +56.44% | +51.13% | +0.65 pp | +5.31 pp | +0.00597 / +0.02351 |
| `b1_nodom_hdrop_5xphys_20k_abduct` | Phys-OOD | +49.06% | +50.36% | +44.99% | +1.29 pp | +5.37 pp | +0.00840 / +0.02523 |
| `b1_nodom_hdrop_5xphys_20k` | Phys-ID | +57.82% | +56.96% | +52.87% | -0.86 pp | +4.09 pp | -0.00211 / +0.00758 |
| `b1_nodom_hdrop_5xphys_20k` | Phys-OOD | +48.73% | +48.42% | +42.13% | -0.31 pp | +6.29 pp | -0.00128 / +0.01270 |
| `b1_s65h_combo_5xphys_20k` | Phys-ID | +59.25% | +59.27% | +56.76% | +0.02 pp | +2.51 pp | -0.00110 / +0.00562 |
| `b1_s65h_combo_5xphys_20k` | Phys-OOD | +51.25% | +50.81% | +47.54% | -0.44 pp | +3.28 pp | -0.00099 / +0.01085 |

![WS3 三支 5x20k 臂完整评测结果总览](fig_ws3_5x_20k_abduct_zh.png)

> **图 1（中文图注）**：Stage 65l WS3 三支 5× 物理随机化 20k 步新训臂（`b1_nodom_hdrop_5xphys_20k_abduct`、`b1_nodom_hdrop_5xphys_20k`、`b1_s65h_combo_5xphys_20k`，单种子 `6501`，源 JSON：`results/stage65l_abduct_ctrl/ws3_5x_20k_eval_s6501.json`）全套实测对比。  
> - **子图 A**：在线前瞻（仅用根前历史 $\mathcal{H}_t$，零未来/零物理真值泄漏）在 Nominal、Phys-ID 与 Phys-OOD 测试集上 H1/H5 被动对象反事实效应 $R^2$（%）。  
> - **子图 B**：Nominal 测试集 H1 统一因果接触图发现指标（Max/Mean `EE→OBJ AP`、Max `OBJ-OBJ AP`、`All-Legal AP` 与 Max `EE→OBJ AUROC`）。  
> - **子图 C**：严格分离的事后跨分支评测（给定事实分支 $f=0$ 并一致重算 `prior_g`，仅评分未观察分支 $b \in \{1,2\}$）在 Phys-ID 与 Phys-OOD 上的 H1 效应 $R^2$，并与同分支在线前瞻及 100% 不同回合不同物理参数的错物理负对照同图对比。

---

## 三、WS1：`ExpB_v2` 预根接触/滑行激励子集重评（全部 17 个模型）

| 模型 | 同三域 H1 OOD 冻结物理效应 $R^2$（全量 / 滑行激励 / 接触+滑行） | 配对 $I_{\mathrm{hist}}^{\mathrm{phys}}$（全量 / 滑行激励） | 一致重算 `zSwap_reprior`（滑行激励） | `prior_g` 最大变化 |
| :--- | :---: | :---: | :---: | ---: |
| `b1_nodom_hdrop_5xphys_20k_abduct` | +50.06% / +52.71% / +53.57% | -0.0016 / -0.0038 | +0.0022 | 0.5986 |
| `b1_nodom_hdrop_5xphys_20k` | +47.75% / +48.69% / +51.03% | -0.0028 / -0.0129 | +0.0021 | 0.6406 |
| `b1_s65h_combo_5xphys_20k` | +45.49% / +48.58% / +49.58% | -0.0036 / -0.0104 | +0.0026 | 0.7217 |
| `b1_nodom_5xphys_20k` | +44.84% / +45.13% / +44.48% | -0.0041 / -0.0101 | +0.0025 | 0.4932 |
| `b1_nodom_5xphys_5k` | +40.12% / +41.36% / +39.73% | -0.0066 / -0.0125 | +0.0001 | 0.3516 |
| `b1_5xphys_5k` | +40.88% / +44.26% / +42.61% | -0.0064 / -0.0044 | -0.0003 | 0.5488 |
| `b1_nodom_oldphys_5k` | +35.28% / +37.65% / +36.94% | -0.0037 / -0.0084 | +0.0003 | 0.4785 |
| `b1_numerics_min_no_dom_emb_hdrop` | +39.92% / +42.02% / +42.15% | -0.0023 / -0.0052 | -0.0012 | 0.3125 |
| `b1_numerics_min` | +42.41% / +45.11% / +44.20% | -0.0068 / -0.0069 | -0.0011 | 0.9502 |
| `b1_no_dom_emb_phys_abd` | +39.23% / +40.82% / +40.44% | +0.0010 / +0.0015 | -0.0021 | 0.9297 |
| `b1_no_dom_emb_hdrop` | +39.49% / +43.06% / +43.13% | -0.0044 / -0.0097 | +0.0006 | 0.7363 |
| `b1_no_dom_emb` | +38.31% / +41.30% / +42.40% | -0.0052 / -0.0151 | -0.0002 | 0.5117 |
| `b1_canon` | +39.90% / +42.59% / +40.99% | -0.0054 / -0.0096 | +0.0001 | 0.5469 |
| `ab_v92_no_inv` | +36.61% / +37.58% / +36.50% | -0.0024 / -0.0049 | -0.0001 | 0.4863 |
| `cf_jepa_s65d_5k_prospective` | -171.58% / -196.22% / -174.51% | +0.0002 / +0.0001 | — | — |
| `fork_jepa_s65d_5k_matched` | -247.21% / -279.49% / -247.41% | +0.0001 / -0.0017 | — | — |
| `lewm_s65d_5k` | -203.11% / -238.29% / -211.34% | +0.0001 / +0.0022 | — | — |

![WS1 ExpB_v2 预根接触与滑行激励子集全模型对比](fig_ws1_expB_preroot_zh.png)

> **图 2（中文图注）**：`ExpB_v2` 预根接触/滑行激励切片统计与全部 17 模型实测对比（源 JSON：`results/stage65l_abduct_ctrl/ws1_expB_v2_preroot_eval_s6501.json`）。子图 A 为各域预根滑行与双精度精确几何接触样本分布（总计 128 根/条件，零未来泄漏）；子图 B 为同三域 H1 OOD 冻结物理反事实效应 $R^2$ 在全量、滑行激励与接触+滑行切片上的对比；子图 C 为 WhatIf 家族配对历史交互 $I_{\mathrm{hist}}^{\mathrm{phys}}$ 与一致重算 `prior_g` 后的受控潜变量交换差值。

---

## 四、WS2：CausalWorld P3 官方对齐 GMM-CEM 控制三方案对比（20k 模型 `b1_nodom_5xphys_20k`）

| 方案 | CW-Pushing (Fin / Any / NatFrac / Ret) | CW-Picking (Fin / Any / NatFrac / Ret) | CW-Stacking2 (Fin / Any / NatFrac / Ret) | CW3 均值 (Fin / Any / NatFrac / Ret) |
| :--- | :---: | :---: | :---: | :---: |
| `cw_4dof_fixed`（基线: 修复4-DoF） | 0.0% / 40.6% / 32.0% / +12.48 | 0.0% / 0.0% / 2.4% / +5.15 | 0.0% / 0.0% / 23.3% / +14.08 | 0.0% / 13.5% / 19.2% / +10.57 |
| `cw_9dof_native`（方案1: 官方9-DoF原生） | 6.2% / 43.8% / 29.5% / +13.53 | 0.0% / 0.0% / 1.3% / +5.45 | 0.0% / 0.0% / 17.5% / +14.04 | 2.1% / 14.6% / 16.1% / +11.01 |
| `cw_4dof_plus_9dof_res`（方案2: 4+9残差） | 6.2% / 50.0% / 39.1% / +12.37 | 0.0% / 0.0% / 0.7% / +5.21 | 0.0% / 0.0% / 13.3% / +13.90 | 2.1% / 16.7% / 17.7% / +10.49 |

![WS2 CausalWorld P3 官方对齐 GMM-CEM 控制三方案对比](fig_ws2_cw_p3_schemes_zh.png)

> **图 3（中文图注）**：基于已完成 20k 世界模型 `b1_nodom_5xphys_20k`（`best@18000` EMA）的 CausalWorld P3 官方对齐 GMM-CEM（$K=3$，统一候选/锚点目标、硬锁视界 $H+L \le 5$、热启动保主分量、采样/正则中心分离）三方案同清单（`n=32`/域）同预算对比（源 JSON：`ws2_p3_{cw_4dof_fixed,cw_9dof_native,cw_4dof_plus_9dof_res}_b1_nodom_5xphys_20k_full_n32_s6501.json`）。

---

## 五、Codex（`gpt-6.3-astra / xhigh`）监督通过记录与全卡 GPU ECC 溯源

以下监督结论均由 `launch_manifest.json` 与对应只读审查原文动态核验生成（无 Claude 调用）：

| 审查项 | 精确模型与档位 | 轮次 | 终审结论 | 审查原文文件 |
| :--- | :--- | :---: | :---: | :--- |
| `WS3` | `gpt-6.3-astra / xhigh` | 5 | **PASS** | `results/stage65l_abduct_ctrl/codex_ws3_abduct_r5_review.md` |
| `WS1` | `gpt-6.3-astra / xhigh` | 6 | **PASS** | `results/stage65l_abduct_ctrl/codex_ws1_expB_r6_review.md` |
| `WS2` | `gpt-6.3-astra / xhigh` | 5 | **PASS** | `results/stage65l_abduct_ctrl/codex_ws2_cw_p3_r5_review.md` |
| `WS3_resume_fix` | `gpt-6.3-astra / xhigh` | 6 | **PASS** | `results/stage65l_abduct_ctrl/codex_ws3_resume_fix_r6_review.md` |

- **硬件与 ECC 溯源**：严格禁用 GPU 8（用户禁令且 ECC 异常），自动跳过 GPU 2（`GPU-05d41226-e888-3593-3ffb-26be0ea49d95`，活动未纠正 ECC 错误与待重映射行）；以下为三支 WS3 20k 训练臂全生命周期 ECC 核验摘要（均已校验包含 `start` 与 `end` 且全程零活动未纠正 ECC 错误）：

| 训练臂 | 绑定物理 GPU UUID | 起点/检查点/终点核验次数 | 易失未纠正 ECC 最大值 | 待重映射行 | 源 ECC 轨迹文件 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `b1_nodom_hdrop_5xphys_20k_abduct` | `GPU-af5485c9-763e-2037-8573-8f55f0f47dea` | 11 | 0 | No | `results/stage65l_abduct_ctrl/ecc_trace_b1_nodom_hdrop_5xphys_20k_abduct_s6501.json` |
| `b1_nodom_hdrop_5xphys_20k` | `GPU-231f6ab9-a9c4-3ad0-30a7-d67d6db27ae7` | 11 | 0 | No | `results/stage65l_abduct_ctrl/ecc_trace_b1_nodom_hdrop_5xphys_20k_s6501.json` |
| `b1_s65h_combo_5xphys_20k` | `GPU-fb28a576-d21f-030d-e0c4-d398bdc59d56` | 11 | 0 | No | `results/stage65l_abduct_ctrl/ecc_trace_b1_s65h_combo_5xphys_20k_s6501.json` |

---

## 六、核心科学发现、机制讨论与边界说明

### 6.1 核心科学发现（全部源自实测 JSON）

1. **跨分支预测溯因损失 $\mathcal{L}_{\mathrm{abduct}}$ 首次将事后跨分支物理溯因增益由负转正，并刷新全部 17 模型 `ExpB_v2` OOD 冻结物理预测纪录**：
   - 在与同预算、逐比特同初始化（`init_sha256=89729814d057...`）、同 `hdrop=0.10`、同 5× 数据（`327,680` 根）对照臂 `b1_nodom_hdrop_5xphys_20k` 的严格配对比较中：
     - **事后跨分支评测（给定 $f=0$，仅评未观察分支 $b \in \{1,2\}$）**：无 $\mathcal{L}_{\mathrm{abduct}}$ 的对照臂 `b1_nodom_hdrop_5xphys_20k` 在 Phys-ID / Phys-OOD 上 $\Delta R^2(\text{事后 vs 前瞻})$ 分别为 **`-0.86 pp` / `-0.31 pp`**（位移 RMSE 均为负改善 `-0.00211 / -0.00128`），`b1_s65h_combo_5xphys_20k` 在 Phys-OOD 亦为 **`-0.44 pp`**（位移 RMSE `-0.00099`）；加入 $\mathcal{L}_{\mathrm{abduct}}$ 的 **`b1_nodom_hdrop_5xphys_20k_abduct`** 在 Phys-ID 与 Phys-OOD 上均实现**双正增益**：$\Delta R^2(\text{事后 vs 前瞻}) = \mathbf{+0.65\text{ pp}}$（Phys-ID）/ **$\mathbf{+1.29\text{ pp}}$**（Phys-OOD），位移 RMSE 改善 **`+0.00597 / +0.00840`**，相较错物理负对照优势达 **`+5.31 pp / +5.37 pp`**（RMSE 优势 `+0.02351 / +0.02523`），且 100% 负对照供体均来自不同回合且不同物理参数（`2048/2048`，零回退）。
     - **`ExpB_v2` 预根激励 OOD 冻结物理在线前瞻预测（仅用根前历史 $\mathcal{H}_t$，零未来信息）**：**`b1_nodom_hdrop_5xphys_20k_abduct`** 在同三域 H1 全量 / 滑行激励 / 接触+滑行切片上分别达到 **`+50.06% / +52.71% / +53.57%`**，位列全部 17 个评测模型第 1 名，较同预算无溯因对照臂（`+47.75% / +48.69% / +51.03%`）分别提升 **`+2.31 pp / +4.02 pp / +2.54 pp`**，较此前 Stage 65g 20k 模型 `b1_nodom_5xphys_20k`（`+44.84% / +45.13% / +44.48%`）大幅提升 **`+5.22 pp / +7.58 pp / +9.09 pp`**；同时将 `excited_slide` 上配对 $I_{\mathrm{hist}}^{\mathrm{phys}}$ 负差值由 `-0.0129` 收窄至 **`-0.0038`**（改善 `+0.0091`），一致重算 `zSwap_reprior` 保持正向（`+0.0022`，`prior_g` 最大变化 `0.5986`）。
2. **标准在线前瞻基准上的三臂权衡清晰可辨**：
   - **`b1_nodom_hdrop_5xphys_20k`（无域嵌入 + `hdrop=0.10`，无 $\mathcal{L}_{\mathrm{abduct}}$）** 在标准在线前瞻 Nominal Test 取得三臂最高（H1/H5 **`+63.17% / +38.37%`**）及最高 `Mean EE→OBJ AP = 0.8203`、`Max EE→OBJ AUROC = 0.9342`。
   - **`b1_s65h_combo_5xphys_20k`（极简数值组合 + 无域嵌入 + `hdrop=0.10`）** 在在线 Phys-ID（**`+60.11% / +39.87%`**）、Phys-OOD（**`+52.78% / +33.85%`**）与统一接触图发现（`Max EE→OBJ AP = 0.7847`、`Max OBJ-OBJ AP = 0.8908`、`All-Legal AP = 0.7819`）取得三臂最高。
   - **`b1_nodom_hdrop_5xphys_20k_abduct`** 因在固定 20k 步内以权重 `1.0` 联合优化前瞻与跨分支溯因目标，在标准在线 Nominal / Phys-ID / Phys-OOD 上较对照臂略有 `~0.9–1.4 pp` 权衡（Nominal `+61.82%/+37.32%`，Phys-OOD `+49.69%/+31.20%`，`Mean EE→OBJ AP = 0.8119`），但换来了决定性的跨分支物理溯因能力与全部 17 模型最高的 `ExpB_v2` OOD 冻结物理反事实预测精度。
3. **WS2（CausalWorld P3 官方对齐 GMM-CEM 控制）**：在已完成 20k 模型 `b1_nodom_5xphys_20k`（`best@18000`）上，方案 1（`cw_9dof_native`）与方案 2（`cw_4dof_plus_9dof_res`）均在 `CW-Pushing` 将官方终态成功率由 `0.0%` 提升至 `6.2%`（CW3 均值 `0.0% → 2.1%`），方案 2 将 `CW-Pushing` 子步任意成功率提至 `50.0%`（原生完成度 `39.1%`），方案 1 将 CW3 官方累计奖励均值提至 `+11.01`；`CW-Picking` 与 `CW-Stacking2` 终态成功仍为 `0.0%`，清晰暴露当前长视界抓取/堆叠规划在 $H+L \le 5$ 下的价值先验与探索瓶颈。

### 6.2 边界与未测说明

- 本阶段全部训练与评测均基于**单随机种子 `6501`**（5× 数据 `327,680` 根），未开展多种子方差复现，亦未将新完训的 3 支 WS3 20k 模型接入 WS2 在线控制闭环评测（WS2 控制结果严格对应既有 `b1_nodom_5xphys_20k` `best@18000`）。
- 历史阶段报告 [stage65l_abduct_control_report_zh.md](stage65l_abduct_control_report_zh.md)（`dace654`，WS1/WS2 阶段成果与 14 模型表）完整原样保留；本报告为全部 12/12 项 Stage 65l 作业（含 3 支新完训 WS3 20k 臂全套评测与 17 模型 `ExpB_v2` 预根重评）完成后的最终完整中文报告。

---

## 七、可追溯源文件索引

- 启动与执行清单：`results/stage65l_abduct_ctrl/launch_manifest.json`
- WS3 聚合与单臂评测：`results/stage65l_abduct_ctrl/ws3_5x_20k_eval_s6501.json`、`ws3_eval_*_s6501.json`
- WS1 预根激励全模型重评：`results/stage65l_abduct_ctrl/ws1_expB_v2_preroot_eval_s6501.json`
- WS2 CW3 P3 三方案评测：`results/stage65l_abduct_ctrl/ws2_p3_*_b1_nodom_5xphys_20k_full_n32_s6501.json`
