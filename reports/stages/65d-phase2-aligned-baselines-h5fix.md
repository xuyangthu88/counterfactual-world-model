# Stage 65d 阶段二报告：5000 步等预算基线对齐、等分叉环境步 `Fork-JEPA` 与图边基线 H5 多步展开修复

> **审计放行结论**：本阶段全部对齐实现与数据/预算口径已在实验前通过 Codex 三轮严格只读审计（`VERDICT: PASS`，0 P0 / 0 P1，见 `results/stage65d/codex_part2_baseline_audit_pass3.md`）。冻结主模型 `ab_v92_no_inv`（`results/stage65/wm_s65_ab_v92_no_inv.pt`）及全部 17 个 `whatif/stage65/` 源文件保持逐字节零改动。

![Stage 65d Phase 2 Aligned Baselines and Graph-Edge H5-Fix](assets/65d-phase2-aligned-baselines-h5fix.png)

---

## 一、核心对齐协议与数学公式

### 1. 优化器更新预算与批次采样逐位对齐

主模型 `WhatIf-v9.2 (w/o L_inv)`（`ab_v92_no_inv`，`2.59M` 参数）采用 `5,000` 次优化器更新，每次更新累积 `2` 个微批（每域 `8` 个 root × `8` 域 = `64` roots/微批），即等效批大小为 $B_{\mathrm{eff}} = 128$ roots/update，总 root 抽取量满足：

$$
N_{\mathrm{draws}} = T_{\mathrm{upd}} \cdot B_{\mathrm{eff}} = 5000 \times 128 = 640{,}000 \text{ roots}.
$$

本阶段将全部外部世界模型基线（`Fork-JEPA`、`LeWM`、`CF-JEPA`）及图边因果发现基线（`NCII`、`SPARTAN`、`C-JEPA`）统一对齐至相同的 $T_{\mathrm{upd}} = 5000$ 次优化器更新与 $B_{\mathrm{eff}} = 128$ roots/update，并在同一 `Stage 65` 八路互斥切分（`data/stage65/*_{train,val,test}.pt`，训练池总计 `65,536` 个 root、`327,507` 个 factual 有效块 / `1,637,535` 原生步、`654,651` 个分叉有效块 / `3,273,255` 分叉原生步）上复现了逐位一致的采样序列（`batch_sha256 = 29104094e928ec55fcfcee93e33b8785f1fec093be986c16f5c7803fdb94199b`，`sha_match = True`）。

### 2. 等分叉环境步 `Fork-JEPA`（全分支 $K=3 \times H=5$ 联合监督）

为彻底消除原 Stage 65 中 `Fork-JEPA` 仅使用 $H=1$ 分叉步（约 `655k` 步）而主模型可访问全部 $H=1\dots 5$ 分叉步（约 `3.27M` 步）的数据不对称，我们在不改变 `Fork-JEPA` 潜在表征架构的前提下，赋予其与 `ab_v92_no_inv` 完全一致的 `3,273,255` 个可访问分叉环境步：

- 事实/片段预测损失 $\mathcal{L}_{\mathrm{pred}}$、方差正则 $\mathcal{L}_{\mathrm{sig}}$ 与前瞻损失 $\mathcal{L}_{\mathrm{look}}$ 覆盖全部 $K=3$ 条分叉分支的所有有效帧（无有效掩码外帧渗入 BatchNorm 统计，实测无效帧不变性误差 `loss_diff = 0.0, grad_diff = 0.0, bn_diff = 0.0`）；
- 分叉对比损失 $\mathcal{L}_{\mathrm{fork}}$ 覆盖全部 3 对有序分支组合 $\mathcal{P} = \{(0,1), (0,2), (1,2)\}$ 与全部有效时域 $h \in \{1,\dots,5\}$：

$$
\mathcal{L}_{\mathrm{Fork\text{-}JEPA}}^{\mathrm{matched}}
= \mathcal{L}_{\mathrm{pred}}^{(K=3)} + \lambda_{\mathrm{sig}} \mathcal{L}_{\mathrm{sig}}^{(K=3)} + \lambda_{\mathrm{look}} \mathcal{L}_{\mathrm{look}}^{(K=3)} + \lambda_{\mathrm{fork}} \frac{1}{|\mathcal{V}_{\mathrm{pair}}|} \sum_{(r,b_1,b_2,h)\in\mathcal{V}_{\mathrm{pair}}} \ell_{\mathrm{fork}}\!\left(\hat{z}_{r,b_1,h},\,\hat{z}_{r,b_2,h};\,z_{r,b_1,h},\,z_{r,b_2,h}\right),
$$

其中 $\mathcal{V}_{\mathrm{pair}}$ 严格只包含两条分支在时步 $h$ 均有效的分叉对（同时评估官方论文权重 $\lambda_{\mathrm{fork}}=0.01$ 与强分叉权重灵敏度 $\lambda_{\mathrm{fork}}=1.0$）。

### 3. 图边基线（`NCII` / `SPARTAN` / `C-JEPA`）H5 多步展开本体感觉修复

原 Stage 65 中 `NCII`、`SPARTAN`、`C-JEPA` 在多步自回归展开 $h=1\dots 5$ 时仅更新实体位姿 $\hat{x}_{t+h}$ 而将本体感觉状态冻结在根节点 $p_t$，导致多步物理与接触推断退化。本阶段在 `whatif/stage65d/graph_edge_baselines_h5fix_s65d.py` 中为三者统一引入对称的本体感觉自回归动力学头（并将 `pusht` 的无本体感觉槽位严格掩码置零）：

$$
\hat{p}_{t+h} = \hat{p}_{t+h-1} + m_{\mathrm{pro}} \odot f_{\mathrm{pro}}\!\left(\hat{x}_{t+h-1},\,\hat{p}_{t+h-1},\,a_{t+h-1}\right), \qquad h = 1,\dots,5,
$$

并施加与实体步长一致的多步有效掩码 Huber 监督。实测 `proprio_tracking_audit` 表明三者均彻底解除冻结（全部 7 个带本体感觉域满足 `proprio_updates_across_h1_to_h5 = True`，`H5 proprio_disp_r2` 达到 `NCII 0.737`、`SPARTAN 0.811`、`C-JEPA 0.847`）。

---

## 二、核心实验结果

### 1. 外部世界模型基线（5,000 updates，`eff_bs=128`，Unified Stage 65 Test Split）

| 模型（参数量） | 更新步 / 有效批 | 可访问分叉环境步 | H1 PosEff $R^2$ | H1 PosDisp $R^2$ | H5 PosEff $R^2$ | H5 PosDisp $R^2$ | M-ID-$\Delta$ Obj (H1 / H5) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`WhatIf-v9.2 (w/o L_inv)` (2.59M)** | **5,000 / 128** | **3,273,255** | **+53.93%** | **+68.55%** | **+37.18%** | **+59.34%** | **+42.90% / +36.69%** |
| `Fork-JEPA 5k Matched` ($\lambda=0.01$, 13.56M) | 5,000 / 128 | 3,273,255 | -55.46% | -326.97% | +5.67% | -45.62% | +6.27% / -0.27% |
| `Fork-JEPA 5k Matched` ($\lambda=1.0$, 13.56M) | 5,000 / 128 | 3,273,255 | -66.53% | -358.44% | +6.72% | -58.86% | +5.25% / +1.25% |
| `LeWM 5k` (13.06M) | 5,000 / 128 | 0 | -154.20% | -285.06% | -4.64% | -63.00% | -12.37% / -9.98% |
| `CF-JEPA 5k Prospective` (12.95M) | 5,000 / 128 | 0 | -20.64% | +11.66% | -7.48% | +25.84% | -18.78% / -4.28% |
| `CF-JEPA 5k Eq.6 Hindsight` (12.95M) | 5,000 / 128 | 0 | -20.64% | +25.16% | -4.87% | +28.80% | -18.78% / -5.09% |

**关键发现**：
1. 对齐 5,000 updates 并匹配 3.27M 分叉环境步显著改善了外部基线：`Fork-JEPA` 相比原 Stage 65（`H1 PE -93.25%, H5 PE -3.86%`）提升 **+37.8 pt（H1 PE）与 +10.6 pt（H5 PE 达 `+6.72%`）**，且显著超越同预算无分叉 `LeWM 5k`（`H5 PE -4.64%`），验证了对齐实现的有效性与公平性。
2. 即使在 **5× 更多参数（13.56M vs 2.59M）**、**逐位一致的 5,000 次更新批次**以及**完全相等的 3.27M 分叉环境步**条件下，仅基于无显式实体因果图的潜空间表征仍难以精确解耦多物体接触反事实效应；`ab_v92_no_inv` 在 H1 PosEff 领先最优匹配 `Fork-JEPA` **+109.4 pt**、H5 PosEff 领先 **+30.5 pt**、探针 M-ID-$\Delta$ Obj 领先 **+36.6 pt / +35.4 pt**。

### 2. 图边因果发现基线（5,000 updates，`eff_bs=128`，H5 本体感觉修复）

| 方法（H5-Fix，5,000 updates） | H1 AUROC / AP / F1 | H1 Rewire% | H5 AUROC / AP / F1 | H5 Rewire% | H1 PosEff / Disp | H5 PosEff / Disp | H5 Proprio Disp $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`WhatIf-v9.2 (w/o L_inv)`** | **0.938 / 0.764 / 0.749** | **89.8%** | **0.899 / 0.567 / 0.499** | **70.5%** | **+53.9% / +68.6%** | **+37.2% / +59.3%** | **0.901** |
| `C-JEPA H5-Fix` (`mask_cf`, 5k) | 0.731 / 0.435 / 0.492 | 62.9% | 0.623 / 0.243 / 0.262 | 55.1% | +34.9% / +54.6% | +20.2% / +44.8% | 0.847 |
| `SPARTAN H5-Fix` (`soft`, 5k) | 0.712 / 0.456 / 0.506 | 59.5% | 0.649 / 0.247 / 0.284 | 38.6% | +37.3% / +54.6% | +14.2% / +41.2% | 0.811 |
| `NCII H5-Fix` (`direct_null`, 5k) | 0.691 / 0.454 / 0.488 | 61.6% | 0.579 / 0.210 / 0.262 | 50.9% | +14.1% / +34.6% | +2.6% / +14.9% | 0.737 |
| `SPARTAN H5-Fix` (`hard`, 5k) | 0.672 / 0.425 / 0.485 | 25.2% | 0.576 / 0.229 / 0.271 | 12.8% | +37.3% / +54.6% | +14.2% / +41.2% | 0.811 |
| `NCII H5-Fix` (`grad`, 5k) | 0.551 / 0.345 / 0.432 | 59.9% | 0.546 / 0.143 / 0.228 | 50.1% | +14.1% / +34.6% | +2.6% / +14.9% | 0.737 |
| `C-JEPA H5-Fix` (`attn`, 5k) | 0.375 / 0.243 / 0.393 | 43.9% | 0.475 / 0.149 / 0.229 | 42.5% | +34.9% / +54.6% | +20.2% / +44.8% | 0.847 |

**关键发现**：
1. 修复 H5 本体感觉冻结并统一 5,000 updates 后，图边基线的多步动力学和边恢复能力均获得大幅增益：`C-JEPA (mask_cf)` 的 H5 PosEff 从原 `+7.3%` 跃升至 **`+20.2%` (+12.9 pt)**、H5 PosDisp 从 `+24.8%` 跃升至 **`+44.8%` (+20.0 pt)**、H1 AUROC 从 `0.673` 升至 **`0.731`**；`SPARTAN (soft)` 的 H5 PosEff 从 `+3.3%` 升至 **`+14.2%` (+10.9 pt)**、H5 AP 从 `0.207` 升至 **`0.247`**。
2. 尽管基线在公平修正后显著变强，`WhatIf-v9.2 (w/o L_inv)` 在有向接触因果边恢复与多步反事实动力学上依然保持压倒性优势：H1 AUROC/AP 领先最优修复基线 **+0.207 / +0.308**，H5 AUROC/AP 领先 **+0.250 / +0.320**，H1/H5 Rewire 领先 **+26.9 pt / +15.4 pt**，H5 PosEff 领先 **+17.0 pt**。

---

## 三、本阶段落盘与可复现产物

- 代码：`whatif/stage65d/aligned_baselines_s65d.py`、`whatif/stage65d/graph_edge_baselines_h5fix_s65d.py`
- Codex 监督记录：`results/stage65d/codex_part2_baseline_audit_pass{1,2,3}.md`（终审 `VERDICT: PASS`）
- 严格 RFC-8259 JSON：`results/stage65d/aligned_baselines_eval_s65d.json`、`results/stage65d/graph_edge_baselines_h5fix_s65d.json`
- 图表：`reports/stages/assets/65d-phase2-aligned-baselines-h5fix.png`
