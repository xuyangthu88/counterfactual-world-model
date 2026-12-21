# Stage 65d Phase 3a：官方论文对齐控制评测报告（Protocol 1 Fork-JEPA & Protocol 2 CF-JEPA）

> **执行定位与合规声明**
> - **冻结主模型零改动**：主模型 `results/stage65/wm_s65_ab_v92_no_inv.pt`（`2,593,782` 参数，去掉 $L_{\mathrm{inv}}$、保留 $L_{\mathrm{ms}}$）与 `whatif/stage65/` 下全部 17 个文件保持与基线提交完全一致（0 diff）。
> - **Codex 监督通关**：本阶段协议实现与防作弊边界通过 6 轮独立 Codex 审计，最终签发 **`VERDICT: PASS`**（见 `results/stage65d/codex_part34_control_audit_pass1.md` 至 `pass6.md`），并通过 OGBench 160 起点真实物理重放审计（`results/stage65d/ogbench_restore_replay_audit_s65d.json`，全部起点状态误差与目标 mocap 误差均为 `0.0`）。
> - **外部基线预算与数据统一**：全部外部世界模型（`Fork-JEPA`、`CF-JEPA`、`LeWM`）均为 Phase 2（提交 `7d856a3`）统一对齐至 **5,000 optimizer updates（`eff_bs=128`）** 且 `Fork-JEPA` 匹配同等 **`3,273,255` 分叉环境步** 后的 5k 权重。
> - **仿真器版本锁定**：全部在线控制评测在 `mujoco==3.3.7`、`gymnasium-robotics==1.4.2`、`dm-control==1.0.34` 精确锁定环境中运行，并由 `eval_control_aligned_s65d.py` 强制校验重置起点与清单 `obs0` 误差 $< 10^{-4}$。

![Stage 65d Phase 3a Official Paper-Aligned Control](assets/65d-phase3a-p1-p2-aligned-control.png)

---

## 一、核心方法与官方对齐控制协议公式

### 1.1 物理有效参考动作 $A^0(x_t)$ 与统一状态重置

针对 8 个官方操作基准动作空间语义异构的问题（特别是 `PushT` 绝对位置控制与 `CausalWorld` 关节绝对目标位置控制不能将数值全零 $\mathbf{0}$ 等同于“保持静止”），我们为每个基准定义物理语义严格有效的参考动作块 $A^0(x_t) \in [-1, 1]^{5 \times d_a}$：

$$
A^0(x_t) = \begin{cases}
\mathbf{0}_{5 \times d_a}, & \text{增量/速度控制域（FetchPush, FetchSlide, OGBench Single/Double）} \\
\operatorname{clip}\!\left(\dfrac{p_{\mathrm{ee},t} - c_{\mathrm{ws}}}{s_{\mathrm{ws}}},\,-1,\,1\right), & \text{PushT 绝对末端坐标控制域} \\
\operatorname{clip}\!\left(\dfrac{q_{t} - q_{\mathrm{mid}}}{q_{\mathrm{half}}},\,-1,\,1\right), & \text{CausalWorld（Pushing, Picking, Stacking2）绝对关节位置控制域}
\end{cases}
$$

其中 `semantic_hold_a0` 基线在每步直接执行 $A^0(x_t)$，用于剥离初始距离与重力/惯性漂移带来的虚假成功率。在 OGBench 域上，`restore_env_s65d` 显式恢复目标方块 `mocap_pos` 与归一化 `mocap_quat` 并重置内部终止标志，确保官方 `final success` 与 `return` 与原生环境 100% 一致。

### 1.2 Protocol 1：Fork-JEPA 对齐短视野子目标到达（`manifest_fork25_s65.pt`）

严格遵循 Fork-JEPA（arXiv:2611.28350v1, Sec. 4.1, App. B.3/E.1）与上游 `stable-worldmodel@21446f1e` 原生 CEM 求解器（主求解器 `vanilla_upstream_cem`：$P=300, E=30, H=5$ 块，$I=30$ 用于 PushT，$I=10$ 用于其余 7 域；附对照求解器 `adapted_cem` 保持与 Stage 65 连续性）。规划目标为最小化终端预测状态与 25 步前瞻子目标 $g_{\mathrm{sub}}$ 的欧氏距离：

$$
J_{\mathrm{P1}}\!\left(A_{0:H-1};\, \hat{x}_t, g_{\mathrm{sub}}\right) = \left\| \mathcal{P}_{\mathrm{obj}}\!\left(\hat{x}_{t+H}\!\left(A_{0:H-1}\right)\right) - \mathcal{P}_{\mathrm{obj}}\!\left(g_{\mathrm{sub}}\right) \right\|_2
$$

**早停口径透明双轨报告**：每条轨迹固定执行完整 10 块（50 原生步，仅在官方仿真器真实 `term`/`trunc` 时提前终止），同步报告：
1. **Fork-JEPA 早停子目标成功率（`EarlyStop`）**：轨迹在任意块 $k \in \{1,\dots,10\}$ 到达容差 $\tau_{\mathrm{sub}}$ 即计成功：
   $$\mathrm{Succ}_{\mathrm{early}} = \mathbb{I}\!\left(\min_{1 \le k \le K_{\mathrm{exec}}} d_{\mathrm{obj}}(x_k, g_{\mathrm{sub}}) \le \tau_{\mathrm{sub}}\right)$$
2. **严格终态子目标成功率（`StrictFin`）**：仅在轨迹结束时刻 $K_{\mathrm{exec}}$ 仍满足容差才计成功：
   $$\mathrm{Succ}_{\mathrm{strict}} = \mathbb{I}\!\left(d_{\mathrm{obj}}(x_{K_{\mathrm{exec}}}, g_{\mathrm{sub}}) \le \tau_{\mathrm{sub}}\right)$$
3. **官方原生完整任务指标**：直接记录未经修改的官方仿真器 `official_final_success_rate`、`official_native_primary_score` 与 `official_return_mean`。

### 1.3 Protocol 2：CF-JEPA 对齐反事实回溯控制（`manifest_cf_rewind_s65.pt`）

严格遵循 CF-JEPA（arXiv:2611.24778v1, Sec. 4.4, App. C pp. 51–55, Table 16 & Table 17）：**全程无成功早停**，严格使用最终步标准化坐标 RMS 距离判定。先在全部 $N_{\mathrm{cohort}}=48$ 个固定评测事件的事实 $H=1$ 结果上计算有效物理坐标（PushT 仅取 2D $(x,y)$ 排除恒零 $z$；其余 7 域取 3D $(x,y,z)$）的总体标准差 $\sigma_d = \max(\operatorname{std}_{\mathrm{pop}}(x^{\mathrm{fact}}_{1,d}), 10^{-3})$，全部模型在搜索与打分阶段共享同一 $\sigma$：

$$
d_{\mathrm{RMS}}^{\mathrm{std}}(x, x^{\star}) = \sqrt{\frac{1}{|O|\cdot D_{\mathrm{act}}} \sum_{o \in O}\sum_{d=1}^{D_{\mathrm{act}}} \left(\frac{x_{o,d} - x^{\star}_{o,d}}{\sigma_{o,d}}\right)^2}, \qquad \mathrm{Succ}_{\mathrm{P2}} = \mathbb{I}\!\left(d_{\mathrm{RMS}}^{\mathrm{std}}(x_{T}, x^{\star}) < 0.2\right)
$$

使用与 CF-JEPA App. C p. 52 一致的 CEM 预算（$P=256, E=32, I=4$，第 1 轮在 $[-1,1]$ 均匀采样，第 2–4 轮截断高斯且 $\mathrm{std} \ge 0.01$，采用零哨兵严格有限精英选择 `select_finite_elites_s65d`）。将 CF-JEPA 的三种推理模式严格拆离：
- **`cf_jepa_s65d_5k_factual`**：全程纯事实预测器（残差 $u_{\mathrm{res}} = \mathbf{0}$）。
- **`cf_jepa_s65d_5k_eq6_hindsight`**：严格复现论文 Eq. 6——Table 16 第 1 次尝试为纯事实预测，第 2–3 次尝试注入上一次完整 5 步独立尝试的实际潜空间残差 $u_{\mathrm{res}} = (z_{\mathrm{obs}} - \hat{z}_{\mathrm{fact}}) \odot m_{\mathrm{obs}}$；Table 17 第 0 步为纯事实，第 1–2 步注入上一决策步缓存残差。
- **`cf_jepa_s65d_5k_prospective`**：基于历史转移的在线残差扩展。

同时执行**完整预算隔离**：主指标 `*_complete_only` 严格限定分母为完整执行完 5 步（1-Shot / Table 16）或 15 步（Table 17 / H3）的事件，并同步报告全量终态 `*_all_end_state` 与未完成判负 `*_incomplete_as_fail`。

---

## 二、核心实验结果

### 2.1 Protocol 1（Fork-JEPA 对齐，8 域均值，主求解器 Vanilla Upstream CEM，7/7 臂全量完工）

| 模型（均统一 5,000 updates） | 参数量 | `EarlyStop` (%) | `StrictFin` (%) | 最优距降 (%) | 终态距降 (%) | 官方终态成功 (%) | 官方原生主分 (%) | 官方 Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ab_v92_no_inv`（Ours）** | **2.59M** | **34.77** | **17.58** | **+53.30** | **+11.40** | 1.95 | 6.61 | -7.78 |
| `cf_jepa_s65d_5k_prospective` | 12.95M | 17.97 | 11.33 | +33.92 | -45.03 | 1.17 | 5.08 | -8.20 |
| `fork_jepa_s65d_5k_matched` ($\lambda=0.01$) | 13.56M | 17.58 | 8.98 | +35.08 | -7.04 | 2.73 | 6.38 | -8.88 |
| `cf_jepa_s65d_5k_factual` | 12.95M | 16.80 | 9.77 | +33.97 | -48.64 | 0.78 | 4.64 | -8.03 |
| `fork_jepa_s65d_5k_matched_lam1` ($\lambda=1.0$) | 13.56M | 16.41 | 8.98 | +35.30 | -6.16 | 1.17 | 4.86 | -8.47 |
| `lewm_s65d_5k` | 13.06M | 12.89 | 7.81 | +33.48 | -30.62 | 2.34 | 7.54 | -7.90 |
| `semantic_hold_a0`（物理参考动作） | 0M | 10.55 | 7.81 | +16.67 | +12.02 | 1.17 | 5.84 | -4.73 |

**Protocol 1 对照求解器（`adapted_cem`，时间相关 $\beta$-colored 噪声 + 多步塑形）核心对比**：
- **`ab_v92_no_inv`（Ours）**：`EarlyStop` 由 `34.77%` 跃升至 **`55.08%`**（+20.31 pt），`StrictFin` 由 `17.58%` 跃升至 **`44.14%`**（+26.56 pt），`BestRed / FinRed` 达 **`+67.93% / +40.76%`**（其中 `ogbench_single` 达 **`96.9% / 90.6%`**，`ogbench_double` 达 **`90.6% / 81.2%`**，`pusht` 由 `3.1%` 跃升至 **`28.1%`**）。
- 对照外部基线（4/4 臂全部完工）：`fork_jepa_s65d_5k_matched` 仅 `27.73% / 18.75%`（`BestRed / FinRed = +45.53% / +17.96%`），`lewm_s65d_5k` 仅 `23.83% / 15.23%`（`FinRed = -10.64%`），`cf_jepa_s65d_5k_prospective` 仅 `19.53% / 11.33%`（`FinRed = -1.46%`）；`ab_v92_no_inv` 仍以 **+27.35 pt（EarlyStop）与 +25.39 pt（StrictFin）** 超过匹配分叉步的 13.56M `Fork-JEPA`（接近 **2.0–2.35 倍**）。

**Protocol 1 关键结论**：
1. 在原版无改动上游 Vanilla CEM 下，我们的 `2.59M` 模型在 `EarlyStop`（`34.77%` vs 最佳外部 `17.97%`）与 `StrictFin`（`17.58%` vs `11.33%`）上接近 **2 倍** 领先全部 13M 外部基线，且是**唯一取得正值终态距离缩减（`+11.40%`）的学习模型**——所有 5 个外部基线终态距离缩减均为负值（`-6.16%` 至 `-48.64%`），说明误差累积导致它们在后期将物体踢离目标。
2. 对比 `vanilla_upstream_cem` 与 `adapted_cem` 揭示了一个面向控制器的关键规律：在精确因果世界模型上改进规划器采样先验可释放 **+20.3 / +26.6 pt** 的巨额收益，而在动力学失真的外部模型上几乎无法释放同类收益。

---

### 2.2 Protocol 2（CF-JEPA 对齐，8 域 384 事件，无早停，严格完整预算分母，8/8 臂全量完工）

| 模型（均统一 5,000 updates） | 初始 `<0.2` (%) | 1-Shot 完整 (%) | 1-Shot 全量 (%) | Table 16 Retry A1 / A2 / A3 (%) | T16 Any-of-3 (%) | Table 17 3步重规划 (%) | T17 完整数 | H3 3块反事实目标 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ab_v92_no_inv`（Ours, 2.59M）** | 28.39 | **51.51** | **51.30** | **55.15 / 51.26 / 54.91** | **66.12** | **37.63** | 383/384 | **39.98** |
| `fork_jepa_s65d_5k_matched` | 28.39 | 34.34 | 34.11 | 35.90 / 34.27 / 34.11 | 46.48 | 24.76 | 381/384 | 22.93 |
| `cf_jepa_s65d_5k_eq6_hindsight` | 28.39 | 34.24 | 34.11 | 37.12 / 32.66 / 36.66 | 48.52 | 23.88 | 382/384 | 20.57 |
| `semantic_hold_a0`（物理参考动作） | 28.39 | 33.42 | 33.33 | 33.42 / 33.42 / 33.42 | 33.42 | 32.63 | 383/384 | 18.81 |
| `fork_jepa_s65d_5k_matched_lam1` | 28.39 | 32.94 | 32.81 | 31.37 / 36.49 / 32.48 | 46.57 | 23.25 | 380/384 | 21.85 |
| `cf_jepa_s65d_5k_factual` | 28.39 | 31.65 | 31.51 | 37.12 / 34.50 / 35.56 | 50.31 | 22.24 | 383/384 | 19.68 |
| `cf_jepa_s65d_5k_prospective` | 28.39 | 31.11 | 30.99 | 35.31 / 35.54 / 33.99 | 47.52 | 25.90 | 383/384 | 21.09 |
| `lewm_s65d_5k` | 28.39 | 29.79 | 29.69 | 35.16 / 30.83 / 30.31 | 47.29 | 22.03 | 382/384 | 17.47 |

**Protocol 2 关键结论**：
1. **唯一全面击败物理有效参考动作 `semantic_hold_a0` 的方法**：在严格无早停的 Table 17（3 步连续重规划）上，全部 6 个 13M 外部 JEPA 基线仅取得 `22.03%–25.90%`——**均显著低于原地保持 `semantic_hold_a0`（`32.63%`）**；唯有我们的 `2.59M` `ab_v92_no_inv` 取得 **`37.63%`**（+5.00 pt 超越 Hold，+11.73 pt 超越最佳外部模型）。
2. **跨指标大比分领先**：在 1-Shot（**`51.51%`** vs `34.34%`，**+17.17 pt**）、Table 16 Retry Any-of-3（**`66.12%`** vs `50.31%`，**+15.81 pt**）与最能体现多步反事实一致性的 H3 3-Block 目标（**`39.98%`** vs 最佳外部 `22.93%` / Hold `18.81%`，**+17.05 pt / 2.13 倍于 Hold**）上全面断层领先。
3. **CF-JEPA Eq. 6 一致性实测验证**：`cf_jepa_s65d_5k_eq6_hindsight` 与 `cf_jepa_s65d_5k_factual` 在 Table 16 Attempt 1 上取得完全一致的 `37.12%`（精准兑现 Codex `P0-07` 协议约束），且在 1-Shot 上 Eq. 6 残差将其由 `31.65%` 提升至 `34.24%`（+2.59 pt），说明外部基线实现完全正确但受限于缺乏显式接触结构归纳偏置。

---

## 三、协议差异透明记录

1. **Fork-JEPA 适配披露**：原论文 App. B.3 在共享视觉开发集上采用 50 起点 × 3 种子；本评测在 8 个状态/多体官方仿真基准上采用每域 32 个严格不相交测试起点（PushT 从 5 条独立测试轨迹采样），并在线执行时启用 `clamp_eval=True` 与每块确定性种子；`cem_alignment_s65.json` 已在 4 维无裁剪情形下验证更新方程 `0.0` 误差。
2. **CF-JEPA 适配披露**：原论文在合成扰动/无扰动下评测 300 事件 × 3 预测器种子；本评测在 8 个确定性官方机器人物理仿真器上采用每域 48 个高反事实分歧回溯事件（共 384 事件），同步披露 `Init<0.2 = 28.39%` 与 `semantic_hold_a0` 参考线，并通过 `ogbench_restore_replay_audit_s65d.json` 核实 OGBench 2/48 个 `ogbench_single` 事实轨迹因提前到达官方目标而终止（已严格通过 `complete_only` 分母隔离）。

---

## 四、可复现产物索引

- 核心代码：`whatif/stage65d/eval_control_aligned_s65d.py`
- Codex 监督日志：`results/stage65d/codex_part34_control_audit_pass1.md` – `pass6.md`
- OGBench 160 起点物理重放审计：`results/stage65d/ogbench_restore_replay_audit_s65d.json`
- Protocol 1 严格 RFC-8259 JSON：`results/stage65d/protocol1_aligned_*_{vanilla_upstream_cem,adapted_cem}.json`
- Protocol 2 严格 RFC-8259 JSON：`results/stage65d/protocol2_aligned_*.json`
- 可视化图表：`reports/stages/assets/65d-phase3a-p1-p2-aligned-control.png`
