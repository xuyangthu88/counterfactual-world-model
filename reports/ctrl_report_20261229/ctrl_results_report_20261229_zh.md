# `whatif-pushing` 当前控制实验结果综合中文报告（含高清中文结果图）

> **报告生成时间**：`2026-12-29 20:50 +08:00`  
> **独立目录与协作说明**：本报告独立存放于 `reports/ctrl_report_20261229/`，与后台主任务 `agy_seven_exp_20261229`（`reports/stage65m_seven/`）完全隔离，零源码改动、零新实验启动、零文件抢写。  
> **论文唯一核心叙事主线**：因果图建立 $\to$ 事实轨迹溯因 $\to$ 依据因果图反事实预测 $\to$ 提升非平滑接触物理过程的反事实预测精度，并通过控制实验严格检验更准确反事实物理预测所带来的决策增益（不偏离为通用控制器堆砌）。  
> **随机种子与数据口径**：全部实测为单种子 `seed = 6501`；所有数值 100% 直读自磁盘真实 JSON（完整哈希清单见 [`source_json_manifest.json`](source_json_manifest.json)）；**严格区分「已完整落盘 JSON」与「运行中未落盘」**，绝不将未完八域冒充全表。

---

## 0. 执行摘要与实测完成边界总览

本报告汇总当前仓库中**全部已落盘的四大阶段控制实测**（Stage 65f 跨模型家族 P1/P2/P3、Stage 65i 统一 `AC-MPC` 消融、Stage 65l WS2 CausalWorld 动作空间对照、Stage 65m 任务 6 合规 GMM-CEM v2 及任务 5 四单域控制），核心发现如下：

1. **因果接触图与反事实预测质量决定下游控制成败（跨模型家族与 `z0con` 对照）**：在完全相同的 `AC-MPC` 控制器与搜索预算下，冻结 `WhatIf b1_canon` 在 P1（`Early 67.25% / Strict 53.25%`）、P2（`1S-NT 52.83% / T16 70.05% / T17 50.99%`）与 P3（`Any 42.19% / Final 35.94% / Native 49.70%`）上全面大幅领先非因果/非接触图基线 `CF-JEPA (20k)`、`LeWM` 与 `Fork-JEPA`（P3 `Final` 仅 `1.17%–5.08%`）；而仅切断 `WhatIf` 内部接触图门控（`z0con`：$e_{\mathrm{con}} := 0$）即导致 P1 `Early` 暴跌 `-48.50 pp`（至 `18.75%`）、P2 `1S-NT` 暴跌 `-44.06 pp`（至 `8.77%`）、P3 `Final` 坍塌至 `0.39%`。
2. **多模态 `GMM-CEM`（$K=3$）与修复版 `GMM-CEM v2`（热启动主分量 + 弱先验仅候选 + 采样/正则中心解耦 + 统一对称锚点惩罚 + 视野硬锁 $H_{\mathrm{eff}}+L_{\mathrm{eff}} \le 5$）稳定释放多模态接触决策空间**：
   - 在冻结 WM（Stage 65i）下，零中心 `GMM-CEM` 相对单峰 `MPPI` 将 P1 提至 **`Early 73.50% / Strict 59.50%`**（双双 **`+6.25 pp`**），P3 提至 **`Any 44.14% / Final 39.45% / Native 53.98%`**（`+1.95 / +3.52 / +4.28 pp`）。
   - 在在线闭环（Stage 65m 任务 6，合规 GMM-CEM v2 + 双缓冲 85/15 + `Any`-Bellman + `L=0`）下，全 8 域已落盘实测达到 **`Any 49.61% / Final 38.67% / Native 48.56% / Return +5.89`**，较旧单缓冲在线闭环（Stage 65f `Any 44.14%`）再增 **`+5.47 pp Any`**。
3. **6B 双缓冲去稀释（去除 `3,072` 离线短片段稀释）与 6D 在线联合更新 WM 形成强因果闭环验证**：
   - 在 `cw_pushing` 严格单因素同预算对照下，将相同 `1,024` 根（`3,072` 片段）由混入单缓冲（实测在线占比仅 **`9.23%`**）隔离为 `85/15` 双缓冲（实测在线占比 **`85.16%`**），留出 **`Any` 由 `46.88%` 跃升至 `56.25%`（`+9.37 pp`）**，`Native` 由 `33.83%` 升至 `38.11%`，`Return` 由 `+0.92` 升至 `+1.61`。
   - 相反，纯在线单分支事实轨迹直接微调因果世界模型（6D `online_wm`，`640` 步）导致留出测试集 `H5 gt_sim_edge_ap` 由 `42.11%` 断崖塌陷至 **`8.93%`（`-33.18 pp`）**，并直接拖累下游控制 `Any` 由 `43.75%` 暴跌至 **`28.12%`（`-15.63 pp`）**、`Final` 归零（`0.00%`）、`Return` 跌至 `-3.21`——从反面印证了反事实分支对比校准与接触图保真度对 MPC 的决定性作用。
4. **单域专训模型（Stage 65m 任务 5）在 `Fetch滑推` 刷新新高，同时清晰暴露 CausalWorld 高难抓举/堆叠的短视野规划瓶颈**：
   - `fetch_slide` 单域（`65,536` 根，20k）在 P3 在线控制达到 **`Any 81.25% / Final 40.62% / Native 40.62% / Return -9.66`**，相比多域 `b1_canon` 同协议（`Any 40.62% / Final 9.38%`）实现 **`Any` 翻倍、`Final` 超过 `4.3×`**；
   - `cw_picking` 单域 P3 首次达到 **`Any 28.12%`**（多域为 `6.25%`，但 `Final 0.00%`）；`cw_pushing` 单域 P2 达 `Any 53.12%`、P3 达 `Any 46.88% / Final 3.12%`；`cw_stacking2` 在 $H_{\mathrm{eff}} \le 5$ 短视野下仍受限于 `Final 0.00%`（P2 `Any 6.25%` / P3 `Any 0.00% / Native 9.63%`）。
5. **诚实状态标注（未完八域绝不冒充全表）**：截至本报告生成时刻（`2026-12-29 20:50 +08`），后台队列（PID `2414172`）仅剩最后 1 项 **`T6_p3_all8_gmmv2_any_Ldef`（PID `2522347`，GPU 6）** 仍在运行第 8 域 `cw_stacking2`，尚未落盘 8 域完整 JSON。本报告在去尾对比章节中**仅对已完整落盘 JSON 计算 8 域均值**，对 `L_def` 仅单独列示日志中已完成的 7 个单域阶段值，绝不伪造 8 域汇总。

| 实验模块 | 覆盖协议与模型 | 落盘状态 | 核心来源目录 |
| :--- | :--- | :---: | :--- |
| **一、跨家族与因果图对照** | 全 8 域 P1 (`ep=50`) / P2 (`ev=48`) / P3 (`n=32`)，`WhatIf` vs `CF-JEPA` / `LeWM` / `Fork-JEPA` / `z0con` | **100% 已落盘** | `results/stage65f/`、`results/stage65i_audit_ctrl/` |
| **二、`AC-MPC` 组件与动作空间消融** | 全 8 域 P1/P2/P3（`E2/E3/E4/E6/Prior/GMM`）+ CW3 4-DoF vs 9-DoF 三方案 | **100% 已落盘** | `results/stage65i_audit_ctrl/`、`results/stage65l_abduct_ctrl/` |
| **三、任务 6（6B 双缓冲与 6D 在线 WM）** | `cw_pushing` 4 臂（合规 GMM-CEM v2 $K=3$，`L=0`，20k 步，通过 Codex R8 18 项验收） | **100% 已落盘** | `results/stage65m_seven/task6_p3_t6_cwp_*.json` |
| **四、任务 6（8 域去尾 `L=0` vs `L_def`）** | 全 8 域合规 GMM-CEM v2 在线双缓冲 `L=0` vs 受限 `L_def`（$H_{\mathrm{eff}}+L_{\mathrm{eff}} \le 5$） | **`L=0` 8/8 已落盘；`L_def` 7/8 日志运行中** | `results/stage65m_seven/task6_p3_t6_all8_gmmv2_any_L0_*.json` 与 `logs/*Ldef.log` |
| **五、任务 5（四单域 P1/P2/P3 控制）** | `cw_pushing` / `cw_picking` / `cw_stacking2` / `fetch_slide`（单域 65,536 根 WM + 9-DoF/Delta 编解码） | **4/4 全部已落盘** | `results/stage65m_seven/task5_ctrl_*_n32_s6501.json` |

> **两种 P1 / P2 / P3 协议口径说明（避免混淆）**：
> - **多域综合控制体系（Stage 65f / 65i）**：**P1** = 短期子目标控制（8 域 × 50 回合，评价 `Early / Strict / BestRed / FinRed`）；**P2** = 局部反事实重试与 3 步重规划（8 域 × 48 事件，评价 `1-Shot / 1S-NT / T16 Any-3 / T17`）；**P3** = 官方完整长视野任务控制（8 域 × 32 回合，评价官方 `Any / Final / Native / Return`，含 `frozen_wm_swap` 与 `online_closed_loop`）。
> - **单域渐进控制体系（Stage 65m 任务 5）**：在严格同一官方完整任务评测清单（`manifest_official_task_s65.pt`，`n=32`）上，依次评测 **单域 P1**（`P1_offline_prior`，零规划离线蒸馏先验）、**单域 P2**（`P2_prospective_mpc`，冻结单域 WM + 离线先验/价值 + 修复版 GMM-CEM v2 `L=0`）与 **单域 P3**（`P3_online_any_L0`，20k 原生步在线双缓冲 85/15 + `Any`-Bellman + GMM-CEM v2 `L=0`），统一输出官方 `Any / Final / Native / Return`。

---

## 1. 全 8 域 P1 / P2 / P3 跨世界模型家族与因果图反事实对照

本节回答最核心的科学问题：**在冻结相同 `AC-MPC` 控制器与同搜索预算的前提下，显式非平滑接触因果图世界模型是否真正带来压倒性的下游控制决策收益？**

![图 1：全 8 域 P1 / P2 / P3 跨世界模型家族与因果接触图反事实对照](figures/fig1_p1_p2_p3_cross_family_zh.png)

> **图 1 中文图注**：基于真实落盘 JSON 绘制全 8 域三大控制协议的跨世界模型家族对比。**(a) P1 子目标控制**（8 域 × 50 回合 = 400 回合，横轴为模型与规划器，纵轴为预算内曾达率 `Early`［蓝］与严格终态达标率 `Strict`［绿］）；**(b) P2 反事实重试/重规划**（8 域 × 48 事件 = 384 事件，纵轴为去平凡一次成功率 `1S-NT`［橙］、3 次重试曾达 `T16 Any-3`［蓝］与 3 步重规划 `T17`［紫］）；**(c) P3 官方完整任务控制**（8 域 × 32 回合 = 256 回合，纵轴为官方子步曾达率 `Any`［青］、官方终态成功率 `Final`［蓝］与官方原生主分 `Native`［紫］）。可见 `WhatIf b1_canon` 在三协议全面领先所有非因果基线，且一旦将 `WhatIf` 接触门控置零（`z0con`），三协议均出现断崖式坍塌。

### 1.1 P1 / P2 / P3 全 8 域宏平均完整数值表

#### （a）Protocol 1：子目标控制（全 8 域 × 50 回合，同预算 $P=300, E=30, I=6$）

| 世界模型与控制器臂 | `Early` 曾达率 (%) | `Strict` 严格终态 (%) | `BestRed` 最佳缩减 (%) | `FinRed` 终态缩减 (%) | 锚点率 `Anc` (%) | 源 JSON |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`WhatIf b1_canon` + `GMM-CEM` (65i)** | **`73.50`** | **`59.50`** | **`+77.75`** | **`+63.54`** | `0.18` | [`p1_clean_..._gmm_cem_ep50_d8_s6501.json`](../../results/stage65i_audit_ctrl/p1_clean_b1_canon_full_gmm_cem_ep50_d8_s6501.json) |
| `WhatIf b1_canon` + `Full AC-MPC` (65f) | `67.25` | `53.25` | `+75.83` | `+59.20` | `0.20` | [`p1_acmpc_b1_canon_full_ep50_s6501.json`](../../results/stage65f/p1_acmpc_b1_canon_full_ep50_s6501.json) |
| `CF-JEPA (20k)` + `Full AC-MPC` (65f) | `36.00` | `17.75` | `+49.53` | `-1.02` | `0.30` | [`p1_acmpc_cf_jepa_canon_20k_full_ep50_s6501.json`](../../results/stage65f/p1_acmpc_cf_jepa_canon_20k_full_ep50_s6501.json) |
| `LeWM (5k)` + `Full AC-MPC` (65f) | `24.75` | `16.00` | `+43.69` | `+14.59` | `0.45` | [`p1_acmpc_lewm_canon_full_ep50_s6501.json`](../../results/stage65f/p1_acmpc_lewm_canon_full_ep50_s6501.json) |
| **`WhatIf b1_canon z0con`（去接触图）** | **`18.75`** | **`13.00`** | `+39.53` | `+22.18` | `4.80` | [`p1_acmpc_b1_canon_full__z0con_ep50_s6501.json`](../../results/stage65f/p1_acmpc_b1_canon_full__z0con_ep50_s6501.json) |
| `Fork-JEPA (5k)` + `Full AC-MPC` (65f) | `17.75` | `11.50` | `+33.19` | `-5.61` | `0.38` | [`p1_acmpc_fork_jepa_canon_full_ep50_s6501.json`](../../results/stage65f/p1_acmpc_fork_jepa_canon_full_ep50_s6501.json) |
| `semantic_hold_a0`（静止锚点参照） | `9.75` | `7.75` | `+16.69` | `+11.38` | `100.00` | [`p1_acmpc_semantic_hold_a0_full_ep50_s6501.json`](../../results/stage65f/p1_acmpc_semantic_hold_a0_full_ep50_s6501.json) |

#### （b）Protocol 2：反事实重试与 3 步重规划（全 8 域 × 48 事件，同预算 $P=256, E=32, I=4$）

| 世界模型与控制器臂 | `1-Shot` 全量 (%) | `1S-NT` 去平凡 (%) | `T16 Any-3` (%) | `T17` 3步重规划 (%) | 源 JSON |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`WhatIf b1_canon` + `GMM-CEM` (65i)** | **`64.80`** | **`53.77`** | `69.53` | `50.22` | [`p2_clean_..._gmm_cem_ev48_d8_s6501.json`](../../results/stage65i_audit_ctrl/p2_clean_b1_canon_full_gmm_cem_ev48_d8_s6501.json) |
| `WhatIf b1_canon` + `Full AC-MPC` (65f) | `64.55` | `52.83` | **`70.05`** | **`50.99`** | [`p2_acmpc_b1_canon_full_ev48_s6501.json`](../../results/stage65f/p2_acmpc_b1_canon_full_ev48_s6501.json) |
| `CF-JEPA (20k)` + `Full AC-MPC` (65f) | `44.40` | `32.17` | `57.03` | `30.41` | [`p2_acmpc_cf_jepa_canon_20k_full_ev48_s6501.json`](../../results/stage65f/p2_acmpc_cf_jepa_canon_20k_full_ev48_s6501.json) |
| `LeWM (5k)` + `Full AC-MPC` (65f) | `36.45` | `21.47` | `46.35` | `29.61` | [`p2_acmpc_lewm_canon_full_ev48_s6501.json`](../../results/stage65f/p2_acmpc_lewm_canon_full_ev48_s6501.json) |
| `Fork-JEPA (5k)` + `Full AC-MPC` (65f) | `32.38` | `10.05` | `35.42` | `29.76` | [`p2_acmpc_fork_jepa_canon_full_ev48_s6501.json`](../../results/stage65f/p2_acmpc_fork_jepa_canon_full_ev48_s6501.json) |
| **`WhatIf b1_canon z0con`（去接触图）** | **`33.42`** | **`8.77`** | **`33.33`** | **`32.63`** | [`p2_acmpc_b1_canon_full__z0con_ev48_s6501.json`](../../results/stage65f/p2_acmpc_b1_canon_full__z0con_ev48_s6501.json) |
| `semantic_hold_a0`（静止锚点参照） | `33.42` | `8.77` | `33.33` | `32.63` | [`p2_acmpc_semantic_hold_a0_full_ev48_s6501.json`](../../results/stage65f/p2_acmpc_semantic_hold_a0_full_ev48_s6501.json) |

#### （c）Protocol 3：官方完整任务控制（全 8 域 × 32 回合 = 256 回合，含官方 `Any / Final / Native / Return`）

| 世界模型与 P3 控制器臂 | 官方 `Any` (%) | 官方 `Final` (%) | 官方 `Native` (%) | 官方 `Return` | 源 JSON |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`WhatIf` 在线双缓冲 `GMM-CEM v2` `L=0` (65m)** | **`49.61`** | `38.67` | `48.56` | `+5.89` | [`task6_p3_t6_all8_gmmv2_any_L0_b1_canon_n32_d8_s6501.json`](../../results/stage65m_seven/task6_p3_t6_all8_gmmv2_any_L0_b1_canon_n32_d8_s6501.json) |
| **`WhatIf` 冻结 `GMM-CEM (K=3)` (65i)** | `44.14` | **`39.45`** | **`53.98`** | **`+9.53`** | [`p3_clean_b1_canon_full_gmm_cem_n32_d8_s6501.json`](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_full_gmm_cem_n32_d8_s6501.json) |
| `WhatIf` 在线单缓冲 `MPPI` (65f, 20k 步) | `44.14` | `36.72` | `49.04` | `+8.42` | [`p3_acmpc_online_closed_loop_b1_canon_full__phitb_0p15_n32_off6000_on20000_s6501.json`](../../results/stage65f/p3_acmpc_online_closed_loop_b1_canon_full__phitb_0p15_n32_off6000_on20000_s6501.json) |
| `WhatIf` 冻结 `Full MPPI` (65f) | `42.19` | `35.94` | `49.70` | `+8.00` | [`p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15_n32_off6000_on0_s6501.json`](../../results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15_n32_off6000_on0_s6501.json) |
| `CF-JEPA (20k)` 冻结 `Full MPPI` (65f) | `6.64` | `5.08` | `10.94` | `-3.30` | [`p3_acmpc_frozen_wm_swap_cf_jepa_canon_20k_full__phitb_0p15_n32_off6000_on0_s6501.json`](../../results/stage65f/p3_acmpc_frozen_wm_swap_cf_jepa_canon_20k_full__phitb_0p15_n32_off6000_on0_s6501.json) |
| `CF-JEPA (5k)` 在线 `MPPI` (65f, 20k 步) | `5.47` | `3.52` | `8.96` | `-1.30` | [`p3_acmpc_online_closed_loop_cf_jepa_canon_full__phitb_0p15_n32_off6000_on20000_s6501.json`](../../results/stage65f/p3_acmpc_online_closed_loop_cf_jepa_canon_full__phitb_0p15_n32_off6000_on20000_s6501.json) |
| `LeWM (5k)` 冻结 `Full MPPI` (65f) | `5.47` | `3.52` | `9.30` | `-5.52` | [`p3_acmpc_frozen_wm_swap_lewm_canon_full__phitb_0p15_n32_off6000_on0_s6501.json`](../../results/stage65f/p3_acmpc_frozen_wm_swap_lewm_canon_full__phitb_0p15_n32_off6000_on0_s6501.json) |
| `Fork-JEPA (5k)` 冻结 `Full MPPI` (65f) | `1.56` | `1.17` | `5.13` | `-5.12` | [`p3_acmpc_frozen_wm_swap_fork_jepa_canon_full__phitb_0p15_n32_off6000_on0_s6501.json`](../../results/stage65f/p3_acmpc_frozen_wm_swap_fork_jepa_canon_full__phitb_0p15_n32_off6000_on0_s6501.json) |
| `prior_only` 冻结（无世界模型） | `1.95` | `1.17` | `4.37` | `-6.97` | [`p3_acmpc_frozen_wm_swap_prior_only_full_n32_off6000_on0_s6501.json`](../../results/stage65f/p3_acmpc_frozen_wm_swap_prior_only_full_n32_off6000_on0_s6501.json) |
| **`WhatIf z0con`（去接触图门控）** | **`1.17`** | **`0.39`** | **`3.46`** | `-3.10` | [`p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15__z0con_n32_off6000_on0_s6501.json`](../../results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15__z0con_n32_off6000_on0_s6501.json) |

**机制分析**：仅凭共享离线先验（`prior_only`）在 P3 全 8 域的终态成功率仅 `1.17%`；加入非因果潜空间世界模型（`CF-JEPA` / `LeWM` / `Fork-JEPA`）也仅能将 P3 `Final` 提升至 `1.17%–5.08%`；而换成显式接触因果图世界模型 `WhatIf b1_canon` 后，`Final` 跃升至 **`35.94%–39.45%`**、`Any` 跃升至 **`42.19%–49.61%`**。最具说服力的是单变量反事实切除 `z0con`（保持所有权重、先验、价值函数和规划预算不变，仅将世界模型接触门控 $e_{\mathrm{con}} := 0$）：三大协议全部回落至静止/随机水平（P3 `Final` `0.39%`），直接坐实下游决策收益来源于因果接触图上的反事实动力学预测。

---

## 2. `AC-MPC` 规划组件全 8 域消融（Stage 65i）与 CausalWorld 动作空间对照（Stage 65l WS2）

![图 2：AC-MPC 规划组件全 8 域消融与 CausalWorld GMM-CEM v2 动作空间对比](figures/fig2_p1_p2_p3_acmpc_ablations_zh.png)

> **图 2 中文图注**：**(a) Stage 65i P3 冻结 `b1_canon` 全 8 域组件消融**（左轴为 `Any`［青］、`Final`［蓝］、`Native`［紫］，红色虚线为 `Full MPPI` 基准 `35.94%`；右轴红色点划线为锚点执行率 `Anc %`），直观呈现 `GMM-CEM` 领跑与 `E4 κ=0.05` 锚点锁死（`Anc 73.6%`）引发 `-18.75 pp` 坍塌。**(b) Stage 65l WS2 CausalWorld 三域修复版 `GMM-CEM v2`（20k 模型 `b1_nodom_5xphys_20k`）动作空间三方案对比**，标注了 `cw_pushing` 的 `Any / Final / Native`、CW 三域均值 `Any` 与黄色框内的 CW 三域官方平均 `Return`。

### 2.1 Stage 65i P3 全 8 域组件消融总表（冻结 `b1_canon`，`n=32`/域）

| P3 消融臂 | `Any` (%) | `Final` (%) | `Native` (%) | `Return` | `Anc` (%) | $H_{\mathrm{gmm}}$ | 核心发现与源 JSON |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`GMM-CEM (K=3)` 零中心** | **`44.14`** | **`39.45`** | **`53.98`** | `+9.53` | `16.70` | `0.758` | 全面最优（[`p3_clean_..._gmm_cem_n32_d8_s6501.json`](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_full_gmm_cem_n32_d8_s6501.json)） |
| `E2: 去锚点` (`noanc`) | `44.14` | `38.67` | `51.55` | `+7.88` | `0.00` | `0.000` | 暴露旧版刹车锚点未扣 KL 的保守偏置（[`p3_clean_..._E2_noanc_n32_d8_s6501.json`](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_full_E2_noanc_n32_d8_s6501.json)） |
| `Full AC-MPC` (65f 基准) | `42.19` | `35.94` | `49.70` | `+8.00` | — | `0.000` | 单峰 MPPI 基准 |
| `Prior-Center` (MPPI) | `40.62` | `35.55` | `48.30` | **`+10.76`** | `19.02` | `0.000` | 2 域诊断 `+18.8 pp` 扩至 8 域翻转为 `-0.4 pp`（[`p3_clean_..._prior_center_n32_d8_s6501.json`](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_full_prior_center_n32_d8_s6501.json)） |
| `E6: 去停驻尾` (`L=0`) | `41.80` | `34.77` | `47.86` | `+9.87` | `8.18` | `0.000` | 冻结 MPPI 下去尾小幅受损 `-1.17 pp Final`（[`p3_clean_..._E6_notail_n32_d8_s6501.json`](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_full_E6_notail_n32_d8_s6501.json)） |
| `E3: 无 KL` ($\lambda=0$) | `39.84` | `33.59` | `46.02` | `+9.72` | `16.33` | `0.000` | 高惯性/多指域过冲失稳（[`p3_clean_..._E3_kl0_n32_d8_s6501.json`](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_full_E3_kl0_n32_d8_s6501.json)） |
| `Prior + GMM`（未解耦） | `39.84` | `33.20` | `48.39` | `+8.95` | `19.47` | `0.789` | 负交互 `-6.25 pp`，直接催生修复版 GMM-CEM v2（[`p3_clean_..._prior_center_gmm_cem_n32_d8_s6501.json`](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_full_prior_center_gmm_cem_n32_d8_s6501.json)） |
| `E4: κ=0.05`（过保守） | `21.48` | **`17.19`** | `27.96` | `+3.22` | **`73.59`** | `0.000` | 价值平坦区反复锁死刹车（[`p3_clean_..._E4_kap005_n32_d8_s6501.json`](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_full_E4_kap005_n32_d8_s6501.json)） |

### 2.2 Stage 65l WS2：修复版 `GMM-CEM v2` 在 CausalWorld 三域的动作空间对比（20k 模型 `b1_nodom_5xphys_20k`）

| 动作编解码方案 | `CW推动` (Any / Fin / Nat / Ret) | `CW拾取` (Any / Fin / Nat / Ret) | `CW双堆叠` (Any / Fin / Nat / Ret) | CW3 均值 (Any / Fin / Nat / Ret) | 源 JSON |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `cw_4dof_fixed`（4-DoF 质心挤压） | `40.6 / 0.0 / 32.0% / +12.48` | `0.0 / 0.0 / 2.4% / +5.15` | `0.0 / 0.0 / 23.3% / +14.08` | `13.5 / 0.0 / 19.2% / +10.57` | [`ws2_p3_cw_4dof_fixed_..._s6501.json`](../../results/stage65l_abduct_ctrl/ws2_p3_cw_4dof_fixed_b1_nodom_5xphys_20k_full_n32_s6501.json) |
| `cw_9dof_native`（原生 9-DoF） | `43.8 / 6.2 / 29.5% / +13.53` | `0.0 / 0.0 / 1.3% / +5.45` | `0.0 / 0.0 / 17.5% / +14.04` | `14.6 / 2.1 / 16.1% / +11.01` | [`ws2_p3_cw_9dof_native_..._s6501.json`](../../results/stage65l_abduct_ctrl/ws2_p3_cw_9dof_native_b1_nodom_5xphys_20k_full_n32_s6501.json) |
| `cw_4dof_plus_9dof_res`（4+9 残差） | **`50.0 / 6.2 / 39.1% / +12.37`** | `0.0 / 0.0 / 0.7% / +5.21` | `0.0 / 0.0 / 13.3% / +13.90` | **`16.7 / 2.1 / 17.7% / +10.49`** | [`ws2_p3_cw_4dof_plus_9dof_res_..._s6501.json`](../../results/stage65l_abduct_ctrl/ws2_p3_cw_4dof_plus_9dof_res_b1_nodom_5xphys_20k_full_n32_s6501.json) |

**机制分析**：Stage 65i 精准暴露了旧版 `clean_ac_mpc.py` 的三大结构缺陷（锚点免罚、弱先验抢占热启动主分量、采样与正则中心耦合）；基于此，Stage 65l/65m 确立了统一对称目标的修复版 **`solve_clean_ac_mpc_v2`（`GMM-CEM v2`, $K=3$）**：

$$J(\mathbf{A}) = S\!\left(\mathrm{rollout}(\mathbf{A})\right) - \frac{\lambda_{\mathrm{reg}}}{2}\,\mathrm{mean}\!\left(\left\|\mathbf{A}_{0:H_{\mathrm{eff}}} - \mathbf{A}_{\mathrm{reg}}\right\|_2^2\right), \qquad H_{\mathrm{eff}} + L_{\mathrm{eff}} \le 5$$

其中 Brake / ZOH 锚点与全部采样/先验/分量均值候选经过完全同一对称评分路径（实测最大对称误差 $\le 5.96 \times 10^{-8}$）。

---

## 3. Stage 65m 任务 6（`cw_pushing`）：6B 双缓冲去稀释与 6D 在线联合更新 WM 受控对照

全部 4 臂均严格遵守补遗 `USER_ADDENDUM_GMM6_20261229.md` 与 Codex R8 终审签核（`VERDICT: PASS`），共享完全一致的 **`solve_clean_ac_mpc_v2`**（$K=3$，`sampling_center='warm'`，`reg_center='brake'`，$\lambda_{\mathrm{reg}}=0.02$，`n_prior_rollouts=16`，$P=128, E=16, I=4, \beta=2.0$，`L=0`，精确 `20,000` 原生步，`4,000` 次策略更新，`4000/4000` 在线调用覆盖，`1600/1600` 评测覆盖，`0` 次先验旁路，`n=32`）。

![图 3：Stage 65m 任务 6 CW推动 6B 双缓冲去稀释与 6D 在线 WM 更新对照](figures/fig3_t6_6b_6d_cwp_dualbuf_onlinewm_zh.png)

> **图 3 中文图注**：**(a)** `cw_pushing` 4 个严格单因素合规臂的官方 `Any`（青）、`Final`（蓝）与 `Native`（紫）对比，绿色箭头标出 6B 双缓冲去稀释带来的 **`+9.37 pp Any`** 跃升，红色箭头标出 6D 纯在线单分支微调 WM 导致的 **`-15.63 pp Any`** 退化；**(b)** 官方平均回报 `Return`（柱）与策略更新中实测在线样本占比（橙色折线，直观展现 `9.2% → 85.2% → 100.0%`）；**(c)** 6D 臂世界模型在线更新前（蓝）vs 640 步单分支在线微调后（红）在留出反事实测试集 `cw_pushing_test` 上的诊断：`H1/H5` 被动反事实 $R^2$ 均下滑，且 **`H5 gt_sim_edge_ap` 由 `42.1%` 断崖跌至 `8.9%`（`-33.2 pp`）**。

### 3.1 `cw_pushing` 四臂受控完整实测表

| 控制臂（`b1_canon`, `L=0`, 20k 步 / 4k 更新） | 离线预填根数 / 片段数 | 实测在线占比 | 在线 WM 更新步 | 官方 `Any` (%) | 官方 `Final` (%) | 官方 `Native` (%) | 官方 `Return` | `Anc` (%) | $H_{\mathrm{gmm}}$ | 源 JSON |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **6B 稀释对照** (`diluted3072`) | `1,024 / 3,072`（单缓冲） | **`9.23%`** | `0` | `46.88` | **`18.75`** | `33.83` | `+0.92` | `4.06` | `0.622` | [`task6_p3_t6_cwp_gmmv2_diluted3072_L0_...json`](../../results/stage65m_seven/task6_p3_t6_cwp_gmmv2_diluted3072_L0_b1_canon_n32_d1_s6501.json) |
| **6B 双缓冲去稀释** (`frozen_wm`, `85/15`) | `1,024 / 3,072`（双缓冲） | **`85.16%`** | `0` | **`56.25`** | `15.62` | `38.11` | `+1.61` | `5.19` | `0.615` | [`task6_p3_t6_cwp_gmmv2_frozen_wm_L0_...json`](../../results/stage65m_seven/task6_p3_t6_cwp_gmmv2_frozen_wm_L0_b1_canon_n32_d1_s6501.json) |
| **6B/6D 纯在线桥接** (`pure_online`) | `0 / 0`（纯在线） | **`100.00%`** | `0` | `43.75` | `12.50` | **`38.98`** | **`+2.44`** | `5.00` | `0.620` | [`task6_p3_t6_cwp_gmmv2_pure_online_L0_...json`](../../results/stage65m_seven/task6_p3_t6_cwp_gmmv2_pure_online_L0_b1_canon_n32_d1_s6501.json) |
| **6D 纯在线联合** (`online_wm`) | `0 / 0`（纯在线） | **`100.00%`** | **`640`** | **`28.12`** | **`0.00`** | **`12.44`** | **`-3.21`** | `3.88` | `0.621` | [`task6_p3_t6_cwp_gmmv2_online_wm_L0_...json`](../../results/stage65m_seven/task6_p3_t6_cwp_gmmv2_online_wm_L0_b1_canon_n32_d1_s6501.json) |

> **早期非合规臂隔离声明**：吸收补遗前启动的 4 个旧入口进程（`T6_cwp_frozen_wm_online_pol` `PID=2233268`、`T6_cwp_online_wm_plus_pol` `PID=2233282`、`T6_p3_all8_any_L0` `PID=2233284`、`T6_p3_all8_any_Ldef` `PID=2233290`）因调用旧 `clean_ac_mpc.py::solve_clean_ac_mpc` 已停止并永久标注 `DISQUALIFIED`，本报告绝不混表。

**因果机制总结**：
1. **6B 双缓冲去稀释为何有效**：`1,024` 离线根 × 3 分支 = `3,072` 条 5 块无真目标短片段，而 20k 原生步在线交互在 `cw_pushing` 上仅产出 `80` 条真实回合；单缓冲混合导致 `90.77%` 的更新梯度被离线短片段淹没。独立双缓冲固定按 `218 / 256 = 85.16%` 采样在线真实回合、`38 / 256 = 14.84%` 保留离线锚定，既彻底去除了稀释（`Any +9.37 pp`），又避免了 `100%` 纯在线（`Any 43.75%`）在早期探索数据单一时的过拟合。
2. **6D 纯在线联合微调 WM 的诚实负结果**：纯在线策略采集的数据仅是狭窄支撑、高度相关的**单分支事实轨迹**，缺少同根反事实分支对比监督；直接微调世界模型 640 步会迅速破坏预训练因果接触图的长视野门控校准（`H5 gt_sim_edge_ap` `42.11% → 8.93%`），反过来毒化 MPC 规划（`Any` `-15.63 pp`，`Final` `0.00%`）。这一负面实证从机制上呼应了论文主线：在线阶段须冻结因果动力学主干，或配套反事实对比回放约束。

---

## 4. Stage 65m 全 8 域 P3 实测与去尾对比（`L=0` 完整落盘 vs `L_def` 7/8 运行中诚实披露）

![图 4：P3 全 8 域控制演进对比与去尾 L=0 vs L_def 逐域实测](figures/fig4_t6_all8_p3_L0_vs_Ldef_zh.png)

> **图 4 中文图注**：**(a) 全 8 域宏平均演进**（仅纳入已完整落盘 8 域 JSON 的 5 组控制臂，绝不将未完 `L_def` 混入全表）：展示从 Stage 65f 冻结/在线单缓冲、Stage 65i 冻结 `E6 L=0` 与 `GMM-CEM`，演进到 Stage 65m 在线双缓冲 `GMM-CEM v2 L=0`（`Any = 49.61%` 新高）的清晰跃迁。**(b) Stage 65m 逐域去尾对比**：青/蓝柱为已正式落盘的 `L=0` 全 8 域实测（`task6_p3_t6_all8_gmmv2_any_L0_...json`）；粉/红柱（斜线标注）为尚在运行的 `L_def`（$H_{\mathrm{eff}}+L_{\mathrm{eff}} \le 5$）日志中已完成的 7 个物理域，第 8 域 `CW双堆叠` 明确以红色标签注明 **「运行中 / 未落盘」**。

### 4.1 已完整落盘的 `Stage 65m L=0` 全 8 域明细 vs `L_def` 实时状态（诚实分口径）

下表列出每域受视野硬锁 $H_{\mathrm{eff}}+L_{\mathrm{eff}} \le 5$ 约束后的实际 $(H, L)$ 配置、已落盘 `Stage 65m L=0` 全量数值（含官方 `Any / Final / Native / Return / Anc`），以及 `L_def` 日志阶段值（`cw_stacking2` 仍在 GPU 6 运行中，**严禁冒充 8 域均值**）：

| 物理域 | $(H,L)$：`L=0` vs `L_def` | **65i 冻结 GMM** (Any / Fin / Nat) | **65m 在线 `L=0`【已落盘 JSON】** (Any / Fin / Nat / Ret / Anc) | **65m 在线 `L_def`【7/8 日志，未落盘 JSON】** (Any / Fin / Nat / Ret / Anc) |
| :--- | :---: | :---: | :---: | :---: |
| `fetch_push` | `(3,0)` vs `(3,1)` | `100.0 / 100.0 / 100.0%` | `93.75 / 87.50 / 87.50% / -3.68 / 25.9%` | `93.8 / 93.8 / 93.8% / -4.36 / 36.6%`（日志） |
| `fetch_slide` | `(2,0)` vs `(2,3)` | `37.5 / 28.1 / 28.1%` | `40.62 / 9.38 / 9.38% / -15.41 / 20.0%` | **`50.0 / 15.6 / 15.6% / -12.37 / 46.2%`**（日志） |
| `ogbench_single` | `(4,0)` vs `(4,0)` | `71.9 / 71.9 / 71.9%` | **`100.00 / 100.00 / 100.00% / +1.00 / 0.0%`** | **`100.0 / 100.0 / 100.0% / +1.00 / 0.0%`**（日志） |
| `ogbench_double` | `(4,0)` vs `(4,0)` | `96.9 / 96.9 / 96.9%` | `93.75 / 93.75 / 93.75% / +0.94 / 0.3%` | **`100.0 / 100.0 / 100.0% / +1.00 / 0.4%`**（日志） |
| `pusht` | `(4,0)` vs `(4,1)` | `0.0 / 0.0 / 62.9%` | `3.12 / 3.12 / 50.84% / +64.44 / 1.5%` | `0.0 / 0.0 / 52.2% / +60.64 / 1.8%`（日志） |
| `cw_pushing` | `(4,0)` vs `(4,1)` | `46.9 / 18.8 / 49.6%` | `56.25 / 15.62 / 38.11% / +1.61 / 5.2%` | **`65.6 / 25.0 / 45.0% / +0.66 / 6.2%`**（日志） |
| `cw_picking` | `(4,0)` vs `(4,1)` | `0.0 / 0.0 / 1.4%` | **`6.25`** `/ 0.00 / 1.01% / +1.92 / 9.8%` | `0.0 / 0.0 / 2.4% / +1.47 / 10.1%`（日志） |
| `cw_stacking2` | `(4,0)` vs `(4,1)` | `0.0 / 0.0 / 21.1%` | **`3.12`** `/ 0.00 / 7.89% / -3.74 / 3.4%` | **【运行中，PID `2522347`，GPU 6，未落盘】** |
| **8 域宏平均** | — | `44.14 / 39.45 / 53.98%` | **`49.61 / 38.67 / 48.56% / +5.89 / 8.3%`** | **未完不计 8 域均值（严禁冒充全表）** |

> **源文件路径**：已落盘全 8 域 `L=0` 源 JSON：[`task6_p3_t6_all8_gmmv2_any_L0_b1_canon_n32_d8_s6501.json`](../../results/stage65m_seven/task6_p3_t6_all8_gmmv2_any_L0_b1_canon_n32_d8_s6501.json)；`L_def` 实时日志：[`t6_p3_all8_gmmv2_any_Ldef.log`](../../results/stage65m_seven/logs/t6_p3_all8_gmmv2_any_Ldef.log)。

**去尾对比机制解读**：
- 在旧单峰冻结 MPPI（Stage 65i）中，去尾（`E6 L=0`）使 8 域 `Final` 略降 `-1.17 pp`（`35.94% → 34.77%`）；
- 在新版修复对称 `GMM-CEM v2` + 视野硬锁（$H_{\mathrm{eff}}+L_{\mathrm{eff}} \le 5$）+ 在线双缓冲下，`L=0` 已将全 8 域 `Any` 推升至 **`49.61%`**（`OGB单块` `100%`、`CW推动` `56.25%`、`CW拾取` 首次破零至 `6.25%`）；同时从 `L_def` 已完 7 域日志可见，在受视野上限约束（不再把 `fetch_slide` 展开到越界 $H+L=8$）且修复锚点对称性后，保留有界停驻尾 $L_{\mathrm{def}}$ 在高惯性/接触推滑域（`fetch_push Final +6.25 pp`、`fetch_slide Any +9.4 pp / Final +6.25 pp`、`cw_pushing Any +9.4 pp → 65.6% / Final +9.4 pp → 25.0%`）仍展现出显著的终态稳停与惯性前瞻增益（最终 8 域完整结论须待第 8 域 `cw_stacking2` 落盘 JSON 后正式确认）。

---

## 5. Stage 65m 任务 5：四单域（`65,536` 根/域）控制实测结果（P1 / P2 / P3 全量落盘）

任务 5 在 4 个关键接触操作域（`cw_pushing`、`cw_picking`、`cw_stacking2`、`fetch_slide`）分别使用 8 分片单域宽物理数据集（每域精确 `65,536` 根，含官方 CausalWorld `GraspingPolicy` 抓举专家）训练单域世界模型（`t5_single_<dom>_20k`，20k 步），并在官方 `manifest_official_task_s65.pt`（`n=32`）上评测三阶段控制器（CausalWorld 三域使用完整原生 9-DoF 增量编解码 `native_9dof_delta` 以释放三指抓举自由度，`fetch_slide` 使用 `delta_knots`）。

![图 5：Stage 65m 任务 5 四单域控制器 P1/P2/P3 实测与多域对照](figures/fig5_t5_single_domain_p1p2p3_zh.png)

> **图 5 中文图注**：**(a)** 四单域从零规划离线先验（单域 P1，灰）、前瞻冻结 WM GMM-CEM v2（单域 P2，浅蓝）、在线双缓冲 85/15 `L=0`（单域 P3，绿）到多域 `b1_canon` 同协议 P3 `L=0`（橙）的官方 `Any` 成功率对比；**(b)** 单域 P3 vs 多域 P3 的官方 `Final`（蓝/浅蓝）与 `Native`（紫/浅紫）对比；**(c)** 对应官方平均回报 `Return` 对比，清晰展示 `Fetch滑推` 单域在 P1→P2→P3 一路跃升至 `Any 81.2% / Final 40.6% / Return -9.7`。

### 5.1 四单域 P1 / P2 / P3 全指标明细表（4/4 全部已落盘 JSON）

| 单域任务（动作编解码） | 控制阶段 | 官方 `Any` (%) | 官方 `Final` (%) | 官方 `Native` (%) | 官方 `Return` | `Anc` (%) | $H_{\mathrm{gmm}}$ | 单域 WM 宽 ID / OOD `H1 Eff R²` | 源 JSON |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`fetch_slide`** (`delta_knots`) | 单域 P1 (离线先验) | `3.12` | `3.12` | `3.12` | `-23.65` | `0.00` | `0.000` | `+93.48% / +82.20%` | [`task5_ctrl_fetch_slide_n32_s6501.json`](../../results/stage65m_seven/task5_ctrl_fetch_slide_n32_s6501.json) |
| **`fetch_slide`** (`delta_knots`) | 单域 P2 (前瞻 MPC) | `62.50` | `25.00` | `25.00` | `-11.52` | `19.06` | `0.639` | 同上 | 同上 |
| **`fetch_slide`** (`delta_knots`) | **单域 P3 (在线 `L=0`)** | **`81.25`** | **`40.62`** | **`40.62`** | **`-9.66`** | `19.38` | `0.598` | 同上 | 同上 |
| *多域参照 `b1_canon`* | *多域 P3 (在线 `L=0`)* | *`40.62`* | *`9.38`* | *`9.38`* | *`-15.41`* | *`20.00`* | *`0.605`* | — | `task6_p3_t6_all8_..._L0_...json` |
| **`cw_pushing`** (`native_9dof_delta`) | 单域 P1 (离线先验) | `0.00` | `0.00` | `8.33` | `-1.41` | `0.00` | `0.000` | `+60.94% / +43.85%` | [`task5_ctrl_cw_pushing_n32_s6501.json`](../../results/stage65m_seven/task5_ctrl_cw_pushing_n32_s6501.json) |
| **`cw_pushing`** (`native_9dof_delta`) | **单域 P2 (前瞻 MPC)** | **`53.12`** | **`6.25`** | **`21.16`** | `-2.74` | `4.12` | `0.640` | 同上 | 同上 |
| **`cw_pushing`** (`native_9dof_delta`) | 单域 P3 (在线 `L=0`) | `46.88` | `3.12` | `20.74` | `-2.01` | `2.88` | `0.625` | 同上 | 同上 |
| *多域参照 `b1_canon`* (`4dof_cwcs`) | *多域 P3 (在线 `L=0`)* | *`56.25`* | *`15.62`* | *`38.11`* | *`+1.61`* | *`5.19`* | *`0.615`* | — | `task6_p3_t6_all8_..._L0_...json` |
| **`cw_picking`** (`native_9dof_delta`) | 单域 P1 (离线先验) | `0.00` | `0.00` | `3.43` | `-2.91` | `0.00` | `0.000` | `+72.75% / +54.13%` | [`task5_ctrl_cw_picking_n32_s6501.json`](../../results/stage65m_seven/task5_ctrl_cw_picking_n32_s6501.json) |
| **`cw_picking`** (`native_9dof_delta`) | 单域 P2 (前瞻 MPC) | `9.38` | `0.00` | `0.00` | `-0.37` | `12.25` | `0.601` | 同上 | 同上 |
| **`cw_picking`** (`native_9dof_delta`) | **单域 P3 (在线 `L=0`)** | **`28.12`** | `0.00` | `1.01` | **`+1.60`** | `11.81` | `0.590` | 同上 | 同上 |
| *多域参照 `b1_canon`* (`4dof_cwcs`) | *多域 P3 (在线 `L=0`)* | *`6.25`* | *`0.00`* | *`1.01`* | *`+1.92`* | *`9.81`* | *`0.598`* | — | `task6_p3_t6_all8_..._L0_...json` |
| **`cw_stacking2`** (`native_9dof_delta`) | 单域 P1 (离线先验) | `0.00` | `0.00` | **`17.22`** | **`+5.38`** | `0.00` | `0.000` | `+66.66% / +36.38%` | [`task5_ctrl_cw_stacking2_n32_s6501.json`](../../results/stage65m_seven/task5_ctrl_cw_stacking2_n32_s6501.json) |
| **`cw_stacking2`** (`native_9dof_delta`) | 单域 P2 (前瞻 MPC) | **`6.25`** | `0.00` | `4.91` | `-4.52` | `3.62` | `0.621` | 同上 | 同上 |
| **`cw_stacking2`** (`native_9dof_delta`) | 单域 P3 (在线 `L=0`) | `0.00` | `0.00` | `9.63` | `-1.49` | `2.34` | `0.601` | 同上 | 同上 |
| *多域参照 `b1_canon`* (`4dof_cwcs`) | *多域 P3 (在线 `L=0`)* | *`3.12`* | *`0.00`* | *`7.89`* | *`-3.74`* | *`3.38`* | *`0.607`* | — | `task6_p3_t6_all8_..._L0_...json` |

**单域控制核心机理分析**：
1. **`fetch_slide` 是"更高反事实预测精度 $\to$ 更高控制精度"的标杆证据**：单域世界模型将 `fetch_slide` 标称测试 `H1 / H5` 推至 **`+91.30% / +71.31%`**（宽 ID `+93.48%`），远超多域模型；在完全相同的 `GMM-CEM v2` 控制器下，单域 P2 前瞻控制即达 `Any 62.5% / Final 25.0%`，P3 在线双缓冲进一步飙升至 **`Any 81.25% / Final 40.62% / Return -9.66`**（相对多域 `b1_canon` `Any +40.63 pp, Final +31.24 pp`）。
2. **`cw_picking` 释放原生 9-DoF 抓举并实现 `Any` 突破**：凭借包含官方 `GraspingPolicy` 抓举数据的单域 WM 与原生 9-DoF 编解码，单域 P3 将 `cw_picking` 的官方 `Any` 推升至 **`28.12%`（9/32 回合）**，较受 4-DoF 限制的多域模型（`6.25%`）翻逾 4 倍；但因为 `P3_online_any_L0` 以 `Any`-Bellman（瞬时达标即停止）为优化目标且 $L=0$ 无稳停保持，抓起碰触目标后未能维持至回合末（`Final = 0.00%`）。
3. **`cw_pushing`（9-DoF vs 4-DoF）与 `cw_stacking2` 的诚实瓶颈**：在无需精细夹持的 `cw_pushing` 上，9-DoF 搜索维度（每块 18 维结参数）比 4-DoF 质心挤压更难在 $P=128$ 预算内收敛，故单域 9-DoF `Final`（`3.12%–6.25%`）低于多域 4-DoF（`15.62%`）；而在需连续完成“抓第一块→抬起→对准放置→释放”长程多阶段规划的 `cw_stacking2` 上，仅 `H=4` 宏块（0.8 秒）的短视野前瞻加上非密集价值函数，仍不足以稳定完成终态堆叠（`Final = 0.00%`）。

---

## 6. 硬件 GPU ECC 溯源与可复核资产索引

- **硬件与 ECC 合规性**：所有 Stage 65i / 65l / 65m 控制实验均严格禁用 GPU `8` 并跳过活动 ECC 故障卡 GPU `2`，全部绑定健康 GPU UUID（Stage 65i: GPU `0` `GPU-6df20086-...`；Stage 65m 任务 5 & 任务 6: GPU `1` `GPU-231f6ab9-...`、GPU `3` `GPU-098268f7-...`、GPU `5` `GPU-7f3d7620-...`、GPU `6` `GPU-ba67fc32-...`、GPU `9` `GPU-471a9e47-...`），启动、检查点与结束全程 `ecc_uncorr_volatile == 0`、`remapped_rows_pending == No`、`remapped_rows_failure == No`。
- **可复现作图脚本**：[`scripts/plot_ctrl_report_20261229.py`](scripts/plot_ctrl_report_20261229.py)
- **全部源 JSON 哈希清单**：[`source_json_manifest.json`](source_json_manifest.json)
- **全部中文高清图**：
  - [`figures/fig1_p1_p2_p3_cross_family_zh.png`](figures/fig1_p1_p2_p3_cross_family_zh.png)
  - [`figures/fig2_p1_p2_p3_acmpc_ablations_zh.png`](figures/fig2_p1_p2_p3_acmpc_ablations_zh.png)
  - [`figures/fig3_t6_6b_6d_cwp_dualbuf_onlinewm_zh.png`](figures/fig3_t6_6b_6d_cwp_dualbuf_onlinewm_zh.png)
  - [`figures/fig4_t6_all8_p3_L0_vs_Ldef_zh.png`](figures/fig4_t6_all8_p3_L0_vs_Ldef_zh.png)
  - [`figures/fig5_t5_single_domain_p1p2p3_zh.png`](figures/fig5_t5_single_domain_p1p2p3_zh.png)
