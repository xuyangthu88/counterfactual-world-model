# Stage 65o 阶段三中文报告：PushT 与 CausalWorld 单域 196,608 官方专家数据集、单域 `T4_hist6` 世界模型与 P1/P2/P3（CW 原生 9D）控制评测（主题 4）

> **生成时间**：`2027-01-02 08:33:24 +08` | **数据规模**：每单域严格 `196,608` 根（`24 shards × 8,192` = Stage 65m 8 域宽 5× 总 `327,680` 的 60% = 旧 1× `65,536` 的 3 倍）| **初始化声明**：单域 WM 均采用 `from_scratch_t4_hist6_arch`（在精确 `T4_hist6` 6 步历史四开关全开架构上从头训练 `20,000` 步，`eff_bs=128`，零多域权重暖启动混杂）
> **CW 原生 9D 动作空间声明**：全部 CausalWorld P3 实验严格关闭 4D 质心压缩（`cw_centroid_squeeze=False`），采用与官方 `GraspingPolicy`、WM 训练数据及环境 `action_mode='end_effector_positions'` 100% 对齐的原生 9 维独立末端指尖动作（明确区分于 `joint_positions` 9D 关节角，零数据错配）；PushT 的 `Native` 指标为目标面积覆盖率（非多边形 IoU）。

## 1. 官方专家宽物理单域数据集（196,608 根/域）实测统计

| 物理域 | 实际根数 | 接触根占比 | 完整 6 步历史占比 | 名义物理占比 | 官方专家数据源与隔离边界 |
|---|---:|---:|---:|---:|---|
| PushT推T块 (`pusht`) | `196608` | 98.10% | 90.16% | 19.56% | 100% 官方 Diffusion Policy 人工演示 (eps 0..179，零抖动) |
| CW推动 (`cw_pushing`) | `196608` | 87.01% | 99.24% | 19.41% | 官方 CW GraspingPolicy(9D EE)+PPO2(70%回合) + contact_play(30%回合)；实际根分布(contact_play:47124, official_grasping:79055, official_ppo2_replay:70429) |
| CW拾取 (`cw_picking`) | `196608` | 79.62% | 99.64% | 19.65% | 官方 CW GraspingPolicy(9D EE)+PPO2(70%回合) + contact_play(30%回合)；实际根分布(contact_play:37324, official_grasping:140309, official_ppo2_replay:18975) |
| CW双块堆叠 (`cw_stacking2`) | `196608` | 89.07% | 99.82% | 20.10% | 官方 CW GraspingPolicy(9D EE)+PPO2(70%回合) + contact_play(30%回合)；实际根分布(contact_play:37388, official_grasping:139458, official_ppo2_replay:19762) |

## 2. 单域 196k `T4_hist6` 世界模型 vs 多域 `T4_hist6` 预测与溯因对比

| 物理域 | 宽物理 ID H1 被动effR² (多域 → 单域196k) | 宽物理 OOD H1 被动effR² (多域 → 单域196k) | 单域 宽ID 接触 AP/AUROC (`H1_mean`) | 单域 同根孪生 Exc H1 $\Delta\mathrm{eff}R^2$ |
|---|---|---|---|---:|
| PushT推T块 | 77.04% → **64.63%** | 67.37% → **42.20%** | 90.37% / 85.99% | -0.66% |
| CW推动 | 60.14% → **64.23%** | 49.28% → **54.84%** | 69.67% / 80.82% | +5.94% |
| CW拾取 | 75.31% → **78.67%** | 57.06% → **60.83%** | 43.08% / 59.34% | -0.65% |
| CW双块堆叠 | 69.34% → **68.30%** | 38.61% → **37.39%** | 56.90% / 87.90% | +5.86% |

![单域196k世界模型预测对比](figures/fig4_sd196k_wm_pred_vs_multidom_zh.png)

*图 4：4 个单域 196,608 根官方专家宽物理世界模型与多域联合 `T4_hist6` 在宽物理 ID 与 OOD H1 被动物体动作效果解释方差上的逐域对比。*

## 3. 单域 196k 世界模型 P1 / P2 / P3（CW 原生 9D）控制全量对比

| 物理域 | 单域 P1 Early / Strict | 单域 P2 1S / T16(a1→a3) / T17 | 多域 `T4_hist6` P3(9D) Any / Final / Native / Ret | 单域 196k P3(9D) Any / Final / Native / Ret |
|---|---|---|---|---|
| PushT推T块 | 100.00% / 100.00% | 66.67% / 72.92%→66.67% / 70.83% | 3.12% / 3.12% / 84.53% / +68.11 | 40.62% / 40.62% / 98.51% / +164.18 |
| CW推动 | 86.00% / 68.00% | 54.17% / 58.33%→56.25% / 45.83% | 59.38% / 12.50% / 25.19% / -1.88 | 62.50% / 15.62% / 29.93% / +2.01 |
| CW拾取 | 68.00% / 56.00% | 43.75% / 39.58%→39.58% / 37.50% | 3.12% / 0.00% / 1.34% / -1.39 | 3.12% / 0.00% / 0.32% / -0.42 |
| CW双块堆叠 | 58.00% / 34.00% | 54.17% / 56.25%→52.08% / 54.17% | 3.12% / 0.00% / 8.37% / -1.09 | 0.00% / 0.00% / 10.02% / -3.19 |

![单域196k控制P1/P2/P3对比](figures/fig5_sd196k_ctrl_p1_p2_p3_9d_zh.png)

*图 5：单域 196k 世界模型与多域 `T4_hist6` 在 P1 严格子目标、P2 T17 反事实三步控制以及 P3（CW 全原生 9D，20k 在线步）上的逐域控制性能对比。*

## 4. Codex（`gpt-6.3-astra` / `xhigh`）审查门禁记录

| 审查门禁 | 监督模型与档位 | 审查裁决 | 审查时间 | 会话/线程 ID | 原始审查报告（只读原文） |
|---|---|---|---|---|---|
| `G_DATA` | `gpt-6.3-astra` / `xhigh` | **PASS** | `2026-12-31 23:52:26 +08` | `01a2ccc8-c306-7681-9c7e-3753907feff6` | [g_data_r3_review.md](codex_reviews/g_data_r3_review.md) |
| `G_WM` | `gpt-6.3-astra` / `xhigh` | **PASS** | `2027-01-01 23:58:10 +08` | `01a2d1f7-6e0d-7fa2-b8dc-f92c1d792a21` | [g_wm_r7_cudagraph_review.md](codex_reviews/g_wm_r7_cudagraph_review.md) |
| `G_CTRL` | `gpt-6.3-astra` / `xhigh` | **PASS** | `2027-01-01 23:48:35 +08` | `01a2d1ec-6643-7783-9f15-3100c774fb94` | [g_ctrl_r6_cudagraph_review.md](codex_reviews/g_ctrl_r6_cudagraph_review.md) |
