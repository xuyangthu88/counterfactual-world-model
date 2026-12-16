# Stage 62（历史归档报告）：`WhatIf-v8.6` 消融诊断、官方块奖励尺度核验与 PushT 去墙接触修复

> **归档状态说明**：本报告用于闭合 Stage 62 的历史证据交付（对应源码目录 [whatif/stage62](../../whatif/stage62) 及 22 份严格 RFC-8259 JSON 结果 [results/stage62](../../results/stage62)）。Stage 62 的关键实验诊断直接驱动了 Stage 63–65 彻底移除 `delta_msg` 与开环加性旁路 `NeuralExo`、升级至洁净三支柱主线与 `Block-CF-CAPPO`。本阶段中 Track B（官方原生控制）仅完成了 `whatif_v86_full` 的前 4 域（`track_b_s62_whatif_v86_full_s1.json`），已被 Stage 64 / Stage 65 全 8 域完整实验替代，此处仅作透明历史留存，不作为最终主结论。

---

## 一、核心诊断与验证结论

1. **严格单因素 `full` vs `no_exo` 消融（171/171 共享初始化张量逐位一致，仅差 16 个外生模块参数，同 2,400 步批次与多起点哈希）**：
   - 在 8 域测试集上（[decomposed_r2_s62.json](../../results/stage62/decomposed_r2_s62.json)），去掉开环外生残差旁路 `NeuralExo` 的 `whatif_v86_no_exo` 在 H1/H5 被动物体位置效果与位移 R² 上均优于 `whatif_v86_full`（H1 PosEff **`+47.93%` vs `+44.84%`**，H5 PosEff **`+33.08%` vs `+30.50%`**），直接证明开环加性残差旁路对多步反事实预测与控制存在负面干扰。
   - **重要组件归属澄清**：Stage 62 中的 `ab_v86_no_delta`（H1 PosEff `+49.18%`、H5 `+34.73%`）与 `ab_v86_no_switch`（H1 `+48.12%`、H5 `+34.03%`）是在 `whatif_v86_full` 基础上各自单项去掉 `delta_msg` / `switch_msg` 的消融，**二者仍保留 `NeuralExo` 模块**（不可等同于同时去掉 `delta_msg + NeuralExo`）；真正的“去 `delta_msg` + 去 `NeuralExo`”洁净三支柱结构自 Stage 63（`WhatIf-v9`）起建立。
2. **PushT 真实去墙体接触钩子修复（[pusht_contact_fix_audit_s62.json](../../results/stage62/pusht_contact_fix_audit_s62.json)）**：
   - 在 `pusht_test`（256 根）上以 `0.0 px` 比特精确重放剔除全部 `1,551` 个墙体误报接触块（有效 `agent <-> block` 接触块由 `3,330` 修正为 `1,779`，新增误报 `0`）。
3. **官方 5 子步块奖励近似核验（[reward_timescale_verify_s62.json](../../results/stage62/reward_timescale_verify_s62.json)）**：
   - 该函数仅用于训练期想象滚动与 HER 重标注（全部测试集报告均直接读取仿真器实时 `env.step()` 返回值）；其端点近似与真实 5 子步累计回报的逐域对比见下表（其中 `cw_pushing` 存在明显端点近似误差 `MAE = 0.4935, corr = 0.8617`，诚实披露，不宣称 100% 精确等价）。

![Stage 62 Archive Summary](assets/62-v86-diagnostic-archive.png)

---

## 二、Stage 62 核心结果汇总

### 1. `WhatIf-v8.6` 8 域测试集被动物体 3D 位置指标（[decomposed_r2_s62.json](../../results/stage62/decomposed_r2_s62.json)）

| 变体（组件边界） | 参数量 | H1 被动位置效果 R² | H1 被动位移 R² | H5 被动位置效果 R² | H5 被动位移 R² |
|---|---:|---:|---:|---:|---:|
| `whatif_v86_full` (含 Exo + Delta + Switch) | 1,671,639 | +44.84% | +57.10% | +30.50% | +42.14% |
| `whatif_v86_no_exo` (**仅去 Exo，严格单因素**) | 1,632,496 | +47.93% | +59.26% | +33.08% | +43.91% |
| `ab_v86_no_delta` (去 Delta，**仍含 Exo**) | 1,658,646 | +49.18% | +59.40% | +34.73% | +45.04% |
| `ab_v86_no_switch` (去 Switch，**仍含 Exo**) | 1,659,094 | +48.12% | +59.52% | +34.03% | +44.17% |
| `whatif_v86_no_graph` (去全部接触图) | 912,422 | -0.03% | +23.63% | -0.04% | +12.84% |

### 2. 官方 5 子步块奖励近似逐域核验（`1,024` 块/域，[reward_timescale_verify_s62.json](../../results/stage62/reward_timescale_verify_s62.json)）

| 领域 | 真实均值 | 近似均值 | MAE | 相关系数 `corr` | 说明 |
|---|---:|---:|---:|---:|---|
| `fetch_push` | -1.1404 | -1.1436 | 0.0117 | 0.9987 | 首尾端点积分近似 |
| `fetch_slide` | -2.4894 | -2.4881 | 0.0130 | 0.9997 | 首尾端点积分近似 |
| `ogbench_single` | 0.0000 | 0.0000 | 0.0000 | N/A (零方差) | 精确稀疏 0/1 解析式 |
| `ogbench_double` | 0.0000 | 0.0000 | 0.0000 | N/A (零方差) | 精确稀疏 0/1 解析式 |
| `pusht` | +0.0480 | +0.0465 | 0.0073 | 0.9838 | 块内覆盖率端点近似 |
| `cw_pushing` | -0.8453 | -0.8125 | **0.4935** | **0.8617** | 块内子步进度近似误差较大 |
| `cw_picking` | -0.7407 | -0.7331 | 0.0077 | 1.0000 | 块内子步进度端点近似 |
| `cw_stacking2` | -0.1218 | -0.1139 | 0.0079 | 1.0000 | 块内子步进度端点近似 |

### 3. Track A 与 Track B 历史归档范围

- **Track A（8 域子目标规划，`expert_s60` / `random_s59`）**：全部 13 份 JSON 位于 [results/stage62](../../results/stage62)，例如 `ab_v86_no_delta`（仍含 Exo）早停到达率分别为 `44.53% / 63.67%`，`whatif_v86_no_graph` 跌至 `12.50% / 10.94%`。
- **Track B（官方任务初步试运行，已由 Stage 64 / 65 替代）**：`track_b_s62_fork_jepa_s59.json`（8 域，`Final 0.39%`）、`track_b_s62_sac_her.json`（8 域，`Final 0.39%`），以及**仅覆盖前 4 域**的 `track_b_s62_whatif_v86_full_s1.json`（4 域子集均值 `Final 22.66%`，不构成 8 域完整结果）。
