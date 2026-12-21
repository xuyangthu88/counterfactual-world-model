# Stage 65d 阶段一报告：档位 A 与档位 B 系统消融实验（均去掉 $\mathcal{L}_{\mathrm{inv}}$、保留 $\mathcal{L}_{\mathrm{ms}}$、不训练 Dense-GNN）

> **实验纪律与逐位对齐审计**：全部 4 组独立消融变体均位于独立命名空间 `whatif/stage65d/ablation_tiers_s65d.py`，严格沿用主模型 `ab_v92_no_inv` 的四项 Huber 损失（去掉 $\mathcal{L}_{\mathrm{inv}}$、完整保留 $\mathcal{L}_{\mathrm{ms}}$）、`5,000` 次优化器更新（`bs_per_dom=8, grad_accum=2 -> eff_bs=128`）、相同随机种子与逐位一致的采样/teacher-forcing 序列（`batch_sha256_matches_no_inv = True`, `tf_sha256_matches_no_inv = True`），且全部通过结构零捷径检验（`zero_shortcut_verified = True`, `max_passive_cf_diff_18d = 0.0`）。主模型 `results/stage65/wm_s65_ab_v92_no_inv.pt` 保持冻结零改动。

![Stage 65d Phase 1 Tier A and Tier B Ablations](assets/65d-phase1-tier-ab-ablations.png)

---

## 一、主干方法与档位 A / B 消融设计公式

主模型 `WhatIf-v9.2 (w/o L_inv)` 在给定 3 帧历史 $(x_{t-2:t}, p_{t-2:t}, a_{t-2:t-1})$ 后，先反演共享外生潜变量 $\xi_t = (z_{\mathrm{kin}}, z_{\mathrm{con}}, A_{\mathrm{prior}})$，再对候选动作块 $A_t = (a_{t,1},\dots,a_{t,5})$ 沿 $S$ 个物理子步、每子步 $L$ 跳稀疏有向因果消息传递递推演化：

$$
\Delta x_i^{(s)} = f_{\mathrm{self}}\!\left(h_i^{(s)}, a_{t,s,i}, z_{\mathrm{kin},i}\right) + \sum_{l=1}^{L}\sum_{j\in\mathcal{N}(i)} g_{j\to i}^{(s,l)} \cdot m_{j\to i}^{(s,l)}\!\left(h_i^{(s)}, h_j^{(s)}, e_{j\to i}^{\mathrm{geom}}, z_{\mathrm{con},i}, z_{\mathrm{con},j}\right),
$$

其中有向接触门控 $g_{j\to i}^{(s,l)} \in [0, 1]$ 诱导动态有向因果图 $A_{\mathrm{dyn}}(t)$，训练目标为去掉 $\mathcal{L}_{\mathrm{inv}}$ 但完整保留多步展开损失 $\mathcal{L}_{\mathrm{ms}}$ 的四项 Huber 目标：

$$
\mathcal{L}_{\mathrm{no\text{-}inv}} = \mathcal{L}_{\mathrm{disp}} + \lambda_{\mathrm{cf}} \mathcal{L}_{\mathrm{cf}} + \lambda_{\mathrm{ms}} \mathcal{L}_{\mathrm{ms}} + \lambda_{\mathrm{sp}} \mathcal{L}_{\mathrm{sp}}.
$$

围绕审稿人关心的“补丁工程复杂度”与“几何/多子步归纳偏置”，我们将消融严格拆分为两档四组独立变体（均不涉及 Dense-GNN）：

- **档位 A（`tierA_no_patches_no_inv`）**：一次性移除全部 5 项工程补丁——关闭 `switch_msg`、关闭 `ee_link_emb`、关闭 `pro_to_ee_con`、将 $\gamma_{\mathrm{ee}}$ 固定为 $1.0$、关闭门控退火日程（`use_gate_schedule = False`），保留复杂几何特征 $e_{j\to i}^{\mathrm{geom}}$ 与 $S=5$ 子步 / $L=2$ 跳。
- **档位 B1（`tierB1_no_eng_geom_no_inv`）**：在档位 A 基础上进一步**去掉全部复杂工程化几何特征**（移除局部凸体表面间隙与手工几何编码，仅保留简洁相对位姿特征），但**保留 $S=5$ 子步、$L=2$ 跳**。
- **档位 B2（`tierB2_1sub_1hop_no_inv`）**：在档位 A 基础上**将多子步/多跳塌缩为 $S=1$ 子步、$L=1$ 跳**，但**保留复杂工程化几何特征**。
- **档位 B 全极简核（`tierB_full_minimal_no_inv`）**：同时去掉档位 A 补丁、去掉复杂工程化几何特征、并塌缩为 $S=1$ 子步、$L=1$ 跳（验证最干净最小 SCM 骨架的真实底盘性能）。

---

## 二、全 8 域测试集核心消融结果（`results/stage65d/tier_ab_eval_s65d.json`）

| 变体（均 `w/o L_inv`、保留 `L_ms`、5k 步） | 有效参数量 | 训练耗时 | H1 PosEff $R^2$ | H1 PosDisp $R^2$ | H5 PosEff $R^2$ | H5 PosDisp $R^2$ | H1 RotEff $R^2$ | MP5 H1/H5 PE | CW3 H1/H5 PE | M-ID-$\Delta$ (H1/H5) | H1 Edge AU/AP | H5 Edge AU/AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ab_v92_no_inv`（主模型）** | 2.59M | 7,780s | +53.93% | +68.55% | +37.18% | +59.34% | +13.2% | +74.7/+54.3% | +19.3/+8.6% | +42.9/+36.7% | **0.938** / 0.764 | 0.899 / 0.567 |
| **`tierA_no_patches_no_inv`** | 2.51M | 10,061s | +48.75% | +65.73% | +34.56% | +57.23% | +13.4% | +74.1/+56.1% | +6.5/-1.3% | +41.1/+33.9% | 0.921 / 0.731 | 0.903 / 0.579 |
| **`tierB1_no_eng_geom_no_inv`** | **2.41M** | 6,719s | **+57.03%** | **+69.04%** | **+40.25%** | **+60.45%** | +7.0% | **+78.2/+59.1%** | **+21.7/+8.9%** | **+47.4/+39.4%** | 0.918 / **0.772** | 0.907 / 0.517 |
| **`tierB2_1sub_1hop_no_inv`** | 2.60M | 3,067s | +48.74% | +65.76% | +37.91% | +59.51% | **+14.8%** | +69.8/+56.8% | +13.6/+6.5% | +40.8/+35.5% | 0.929 / 0.758 | **0.913 / 0.601** |
| **`tierB_full_minimal_no_inv`** | 2.51M | **1,348s** | +49.73% | +64.90% | +34.54% | +57.69% | +9.1% | +69.7/+53.1% | +16.4/+3.6% | +40.2/+33.5% | 0.910 / 0.741 | 0.867 / 0.493 |
| *对照：最优 5k 修复基线（SPARTAN / C-JEPA）* | — | — | *+37.3%* | *+54.6%* | *+20.2%* | *+44.8%* | — | — | — | — | *0.731 / 0.456* | *0.649 / 0.247* |

---

## 三、核心机制洞察（为什么这项消融对 ICML Oral 极具说服力）

1. **彻底驳斥“依赖堆砌工程补丁”质疑**：即便剥离全部档位 A 补丁、全部复杂工程化几何、并将消息传递压缩到单子步单跳（`tierB_full_minimal_no_inv`，训练仅需 `22.5 分钟`、加速 **5.8×**），模型仍达到 **`H1 PosEff = +49.73%`、`H5 PosEff = +34.54%`、`H1 Edge AUROC/AP = 0.910 / 0.741`、`H5 Edge AUROC = 0.867`**，全面大幅超越所有 5,000 步等预算外部基线与 H5-Fix 图边基线（较最优 H5-Fix 图边基线仍领先 **+12.4 pt H1 PE、+14.3 pt H5 PE、+0.179 H1 AUROC、+0.218 H5 AUROC**）。这证明主方法的压倒性优势源于**反演外生潜变量 + 稀疏有向接触因果图 + 多步反事实监督**的核心结构，而非工程技巧。
2. **精准解耦“多子步/多跳”与“工程化几何”的互补物理分工**：
   - **多子步与多跳（$S=5, L=2$）主导平动冲量与多体链式传递**：在同样无补丁与无复杂几何条件下，仅恢复 $S=5, L=2$（`tierB1` vs `tierB_full`）即可带来 **+7.30 pt H1 PosEff（`+57.03%` vs `+49.73%`）**、**+5.71 pt H5 PosEff（`+40.25%` vs `+34.54%`）** 与 **+7.2 pt M-ID-$\Delta$（`+47.4%` vs `+40.2%`）**；甚至在平动反事实指标上超越了带复杂几何的完整主模型（`+57.03%` vs `+53.93%`）。
   - **工程化几何（局部表面间隙与刚体局部坐标）主导旋转力矩与长时域接触边界**：去掉复杂几何（`tierB1` vs `ab_v92_no_inv`）虽释放了平动优化自由度，但导致 **旋转反事实 $R^2$ 从 `+13.2%` 骤降至 `+7.0%`（-6.2 pt）**、**H5 接触边 AP 从 `0.567` 降至 `0.517`（-0.050）**；而保留工程几何的 `tierB2` 则保持最高旋转精度（`+14.8%`）与最高 H5 边 AP（`0.601`）。
3. **揭示档位 A 补丁的真实作用**：在保留复杂几何时去掉档位 A 补丁（`tierA` vs `ab_v92_no_inv`），MuJoCo+PushT 几乎无损（`+74.1%` vs `+74.7%`），但三指操作域 CausalWorld 显著下滑（`CW3 H1 PE: +19.3% -> +6.5%`），说明档位 A 中的 `pro_to_ee_con / ee_link_emb / switch_msg / gate_schedule` 并非全局性能来源，而是用于在启用复杂几何表征时稳定三指机器人本体感觉-指尖接触耦合的优化辅助项。

---

## 四、本阶段落盘与可复现产物

- 代码：`whatif/stage65d/ablation_tiers_s65d.py`
- 严格 RFC-8259 JSON：`results/stage65d/tier_ab_eval_s65d.json`
- 图表：`reports/stages/assets/65d-phase1-tier-ab-ablations.png`
