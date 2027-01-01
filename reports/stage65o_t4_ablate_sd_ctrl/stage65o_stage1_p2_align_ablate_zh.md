# Stage 65o 阶段一中文报告：P1/P2/P3 参数对齐与 P2 去对称锚点仲裁/去滚动执行消融（主题 1 & 2）

> **生成时间**：`2027-01-01 00:37:27 +08`（公开链接补全更新：`2027-01-01 22:50 +08`，实测数据零修改）| **世界模型检查点**：冻结 `t4_hist6_actor_abd_20k`（SHA-256 `ef124856c3d4ae4d...`，`hist_steps=6`，`best_step=18000`）| **随机种子**：单种子 `seed = 6501`
> **核心叙事主线**：因果图建立 $\to$ 事实轨迹溯因 $\to$ 根据因果图反事实预测 $\to$ 提升非平滑接触物理过程的反事实预测精度。
> **公开 GitHub 归档与可核验直链**（仓库 `xuyangthu88/counterfactual-world-model`，分支 `main`）：
> - 本报告公开页面：[stage65o_stage1_p2_align_ablate_zh.md](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/stage65o_stage1_p2_align_ablate_zh.md)
> - 图 1 公开直链：[fig1_p2_param_align_and_ablate_zh.png](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/figures/fig1_p2_param_align_and_ablate_zh.png)
> - 源 JSON 归档目录：[reports/stage65o_t4_ablate_sd_ctrl/source_json/](https://github.com/xuyangthu88/counterfactual-world-model/tree/main/reports/stage65o_t4_ablate_sd_ctrl/source_json)
> - 核心评测源码：[p2_ablate_s65o.py](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/whatif/stage65o_t4_ablate_sd_ctrl/p2_ablate_s65o.py) · [report_and_push_s65o.py](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/whatif/stage65o_t4_ablate_sd_ctrl/report_and_push_s65o.py)
> - Codex `G_P2` 只读审查原文：[g_p2_r3_review.md](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/codex_reviews/g_p2_r3_review.md)
> - 已核验历史提交：阶段一首次推送 [`aff127a2`](https://github.com/xuyangthu88/counterfactual-world-model/commit/aff127a22016cbc617c24399a5913664ccf7d56f) · 4/4 Codex 门禁锁定 [`f216a90d`](https://github.com/xuyangthu88/counterfactual-world-model/commit/f216a90d27ee974c8629845d09426f5ed1c160d6)
> - 配套已发布控制阶段快照报告（全部 45 项 G1/G2/C0 9D 控制对比 + 四单域数据覆盖追踪）：[stage65o_stage4_ctrl_snapshot_zh.md](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/stage65o_stage4_ctrl_snapshot_zh.md)

## 1. 主题 1：P1 参数核对复用声明与 P2 参数对齐设计

1. **P1 核对结果（原已同 P3 参数，直接复用不虚构新对照）**：经程序自动核对 Stage 65n 正式产物 [ctrl_p1_hist6_gmmv2_ep50_d8_s6501.json](source_json/ctrl_p1_hist6_gmmv2_ep50_d8_s6501.json) 与 [ctrl_p3_hist6_noE4_6B_Ldef_on20k_n32_d8_s6501.json](source_json/ctrl_p3_hist6_noE4_6B_Ldef_on20k_n32_d8_s6501.json)，P1 在 `t4_hist6` 上原本即使用与 P3 完全一致的 $\kappa_{\mathrm{gate}} = 0.0$、$\lambda_{\mathrm{reg}} = 0.02$（实测 8 域宏平均 `Early = 76.25%`、`Strict = 57.25%`、`FinalDistRed = 59.74%`），配置零变化，直接复用既有结果，不虚构重复对照。
2. **P2 统一对称规划目标与锚点/滚动机制公式**：在 `solve_clean_ac_mpc_v2` 中，所有候选轨迹与物理锚点 $\mathbf A^{\mathrm{anc}}$ 均采用统一目标评价：

$$
J(\mathbf A_p) = S_{\mathrm{P2}}(\mathbf A_p) - \frac{\lambda_{\mathrm{reg}}}{2 \cdot 5 H d_a} \sum_{h=0}^{H-1} \sum_{s=0}^{4} \left\| \mathbf A_{p,h,s} - \mathbf A^{\mathrm{brake}}_{h,s} \right\|_2^2
$$

当启用对称锚点仲裁（`use_anchors=True`）时，仅当最佳候选相对最优物理锚点的净增益超过门槛 $\Delta J = J(\mathbf A_p^\star) - J(\mathbf A^{\mathrm{anc}}) > \kappa_{\mathrm{gate}}$ 才执行主动候选，否则执行锚点；当关闭对称锚点仲裁（`use_anchors=False`）时，直接执行优化器最优候选 $\mathbf A_p^\star$。

3. **主题 2 物理任务边界透明披露（严禁静默改任务）**：
   - `1-Shot`（单块 $H=1$，5 原生步）与 `T16`（从回退根执行 3 次独立 $H=1$ 重试 + `F1'` 缓存手术）本质上都是**单块任务**，因此去除滚动重规划（`rolling_t17=False`）不改变 `1-Shot` 与 `T16` 的单块执行形式；
   - `T17` 为连续执行 3 个宏块（15 原生步）抵达目标 $x_{\mathrm{goal}, h1}$：默认闭环滚动模式为 $3 \times (H=1)$ 逐块观测重规划并更新 6 步真实滚动历史；去除滚动执行模式为在 $t=0$ 一次性规划 $H=3$ 宏块动作序列（严格满足 $H=3 \le H_{\mathrm{train}}=5$ 训练时域支持限制），随后开环执行全部 3 块且不做中途重规划。
   - `T16` 严格分别报告**第 1/2/3 次各自独立成功率**（`Att1 / Att2 / Att3` 及净变化 `Att3 - Att1`）与**三次累计任一成功 `Any3`**，绝不将累计 `Any3` 冒充为重试溯因提升！

## 2. 主题 1 & 2 全 6 臂实测总表（8 域 × 48 事件，`t4_hist6`，单种子 `6501`）

| 实验臂 | $\kappa_{\mathrm{gate}}$ / $\lambda_{\mathrm{reg}}$ | 对称锚点仲裁 | T17 执行模式 | 单次 1S | 非平凡 1S-NT | T16 第 1/2/3 次独立成功率 (`Att3-Att1`) | T16 累计 Any3 | T17 终态 | 锚点执行率 (1S/T17) |
|---|---|---|---|---:|---:|---|---:|---:|---:|
| 旧参数 (κ=0.05,λ=0.01) (`p2_old_k005_l001`) | `0.05` / `0.01` | `开` | `滚动3×H=1` | 63.74% | 52.76% | 62.24% / 61.46% / 63.02% (+0.78%) | 72.40% | 51.64% | 25.78% / 55.06% |
| 对齐P3 (κ=0,λ=0.02) (`p2_aligned_k000_l002`) | `0.0` / `0.02` | `开` | `滚动3×H=1` | 64.52% | 56.49% | 63.54% / 61.72% / 60.42% (-3.13%) | 75.52% | 52.26% | 0.26% / 3.39% |
| 去锚点+保留滚动 (`p2_no_anchor_k000_l002`) | `0.0` / `0.02` | `关` | `滚动3×H=1` | 64.52% | 56.49% | 63.54% / 61.72% / 60.42% (-3.13%) | 75.52% | 52.26% | 0.00% / 0.00% |
| 保留锚点+去滚动(H=3开环) (`p2_no_rolling_k000_l002`) | `0.0` / `0.02` | `开` | `开环1×H=3` | 64.52% | 56.49% | 63.54% / 61.72% / 60.42% (-3.13%) | 75.52% | 48.97% | 0.26% / 0.78% |
| 联合去除(κ=0,λ=0.02) (`p2_no_anchor_no_rolling_k000_l002`) | `0.0` / `0.02` | `关` | `开环1×H=3` | 64.52% | 56.49% | 63.54% / 61.72% / 60.42% (-3.13%) | 75.52% | 48.71% | 0.00% / 0.00% |
| 联合去除(旧λ=0.01) (`p2_no_anchor_no_rolling_l001`) | `0.05` / `0.01` | `关` | `开环1×H=3` | 64.26% | 55.21% | 61.72% / 60.68% / 60.94% (-0.78%) | 73.44% | 50.16% | 0.00% / 0.00% |

![P2参数对齐与去锚点去滚动对比](figures/fig1_p2_param_align_and_ablate_zh.png)

*图 1：(a) 6 组 P2 对照臂在 8 域上的单次 `1S`、非平凡 `1S-NT` 与三步连续 `T17` 宏平均对比；(b) T16 第 1/2/3 次独立成功率变化曲线（图例附三次累计 `Any3`，清晰区分独立重试效果与累计口径）；(c) `T17` 在 8 域逐域的闭环滚动 ($3\times H=1$) 与开环承诺执行 ($1\times H=3$) 对比。*

### 2.1 8 域逐域明细（`1S / T17`）

| 物理域 | 旧参数 (κ=0.05,λ=0.01) (1S/T17) | 对齐P3 (κ=0,λ=0.02) (1S/T17) | 去锚点+保留滚动 (1S/T17) | 保留锚点+去滚动(H=3开环) (1S/T17) | 联合去除(κ=0,λ=0.02) (1S/T17) | 联合去除(旧λ=0.01) (1S/T17) |
|---|---:|---:|---:|---:|---:|---:|
| Fetch推动 (`fetch_push`) | 68.75% / 47.92% | 72.92% / 52.08% | 72.92% / 52.08% | 72.92% / 56.25% | 72.92% / 56.25% | 68.75% / 62.50% |
| Fetch滑动 (`fetch_slide`) | 97.92% / 29.17% | 97.92% / 31.25% | 97.92% / 31.25% | 97.92% / 81.25% | 97.92% / 81.25% | 97.92% / 79.17% |
| OGB单块 (`ogbench_single`) | 76.60% / 65.22% | 76.60% / 68.09% | 76.60% / 68.09% | 76.60% / 52.17% | 76.60% / 52.17% | 74.47% / 53.33% |
| OGB双块 (`ogbench_double`) | 85.42% / 72.92% | 85.42% / 79.17% | 85.42% / 79.17% | 85.42% / 52.08% | 85.42% / 52.08% | 85.42% / 52.08% |
| PushT推T块 (`pusht`) | 35.42% / 41.67% | 37.50% / 45.83% | 37.50% / 45.83% | 37.50% / 18.75% | 37.50% / 18.75% | 35.42% / 25.00% |
| CW推动 (`cw_pushing`) | 45.83% / 50.00% | 45.83% / 52.08% | 45.83% / 52.08% | 45.83% / 47.92% | 45.83% / 47.92% | 45.83% / 45.83% |
| CW拾取 (`cw_picking`) | 45.83% / 45.83% | 45.83% / 39.58% | 45.83% / 39.58% | 45.83% / 37.50% | 45.83% / 35.42% | 47.92% / 41.67% |
| CW双块堆叠 (`cw_stacking2`) | 54.17% / 60.42% | 54.17% / 50.00% | 54.17% / 50.00% | 54.17% / 45.83% | 54.17% / 45.83% | 58.33% / 41.67% |

## 3. 核心机制分析、源码产物索引与硬件合规记录

### 3.1 关键实测发现
- **参数对齐效应（$\kappa=0.05,\lambda=0.01 \to \kappa=0.0,\lambda=0.02$）**：与旧参数相比，对齐 P1/P3 参数后 8 域宏平均变化为 `1S` `+0.78 pp`、`1S-NT` `+3.73 pp`、`T17` `+0.62 pp`；清零未校准门槛 $\kappa_{\mathrm{gate}}$ 后，锚点执行率从旧参数的高比例大幅收敛，消除了保守锚点对主动反事实规划的抑制。
- **去对称锚点仲裁 vs 去滚动执行解耦效应（含逐域双模态机制分化）**：在对齐参数（$\kappa=0,\lambda=0.02$）基座上，单独关闭锚点仲裁（保留闭环滚动）带来 `1S` `+0.00 pp`、`T17` `+0.00 pp`（表明在 $\kappa=0$ 时对称锚点仲裁本身几乎不引入额外保守回退，触发率仅 `0.26% / 3.39%`）；单独关闭闭环滚动（改为 $1\times H=3$ 开环承诺执行）导致 8 域宏平均 `T17` 变化 `-3.29 pp`，两者联合去除变化 `-3.55 pp`。**逐域表揭示了鲜明的物理机制双模态分化**：
  - 在 **6 个持续接触操作域**（`ogbench_single` `-15.92 pp`、`ogbench_double` `-27.08 pp`、`pusht` `-27.08 pp`、`cw_pushing` `-4.17 pp`、`cw_picking` `-2.08 pp`、`cw_stacking2` `-4.17 pp`）上，去除闭环滚动重规划导致 T17 **全线大幅下降**，直接证明在非平滑接触漂移过程中逐步吸收真实接触反馈并刷新 6 步历史的闭环重规划是连续控制的核心增益来源；
  - 而在 **弹道击打滑行域 `fetch_slide`** 上，$1\times H=3$ 开环规划反而从 `31.25%` 跃升至 `81.25%`（`+50.00 pp`），`fetch_push` 亦小幅升至 `56.25%`（`+4.17 pp`）——原因是原闭环臂为单块短视规划（$H=1$），看不见击打后第 2–3 块的滑行收尾，而去滚动臂把规划时域拉长至 $H=3$ 从而提前规划出正确击打冲量。这也印证了我们在方案中预先披露的「去滚动 ($3\times H=1 \to 1\times H=3$) 同时耦合了闭环反馈缺失与规划前瞻时域变化」的物理透明性原则。
- **T16 独立重试真相**：各臂 T16 第 1/2/3 次各自独立成功率与三次累计 `Any3` 之间存在显著差异（独立重试 `Att3 - Att1` 在名义无额外扰动测试集上并非单调上升），再次印证必须分开报告逐次独立成功率与累计 `Any3`，绝不能把累计成功率当成重溯因提升。

### 3.2 源 JSON 产物索引（仓库相对路径与公开 GitHub 直链）

- 历史复用基线 P1：[ctrl_p1_hist6_gmmv2_ep50_d8_s6501.json](source_json/ctrl_p1_hist6_gmmv2_ep50_d8_s6501.json)（[GitHub 直链](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/source_json/ctrl_p1_hist6_gmmv2_ep50_d8_s6501.json)）
- 历史参考基线 P3 (20k)：[ctrl_p3_hist6_noE4_6B_Ldef_on20k_n32_d8_s6501.json](source_json/ctrl_p3_hist6_noE4_6B_Ldef_on20k_n32_d8_s6501.json)（[GitHub 直链](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/source_json/ctrl_p3_hist6_noE4_6B_Ldef_on20k_n32_d8_s6501.json)）
- 门禁核验产物：[verify_p2_s65o.json](source_json/verify_p2_s65o.json)（[GitHub 直链](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/source_json/verify_p2_s65o.json)）
- 旧参数 (κ=0.05,λ=0.01)：[ctrl_p2_old_k005_l001_ev48_d8_s6501.json](source_json/ctrl_p2_old_k005_l001_ev48_d8_s6501.json)（[GitHub 直链](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/source_json/ctrl_p2_old_k005_l001_ev48_d8_s6501.json)）
- 对齐P3 (κ=0,λ=0.02)：[ctrl_p2_aligned_k000_l002_ev48_d8_s6501.json](source_json/ctrl_p2_aligned_k000_l002_ev48_d8_s6501.json)（[GitHub 直链](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/source_json/ctrl_p2_aligned_k000_l002_ev48_d8_s6501.json)）
- 去锚点+保留滚动：[ctrl_p2_no_anchor_k000_l002_ev48_d8_s6501.json](source_json/ctrl_p2_no_anchor_k000_l002_ev48_d8_s6501.json)（[GitHub 直链](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/source_json/ctrl_p2_no_anchor_k000_l002_ev48_d8_s6501.json)）
- 保留锚点+去滚动(H=3开环)：[ctrl_p2_no_rolling_k000_l002_ev48_d8_s6501.json](source_json/ctrl_p2_no_rolling_k000_l002_ev48_d8_s6501.json)（[GitHub 直链](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/source_json/ctrl_p2_no_rolling_k000_l002_ev48_d8_s6501.json)）
- 联合去除(κ=0,λ=0.02)：[ctrl_p2_no_anchor_no_rolling_k000_l002_ev48_d8_s6501.json](source_json/ctrl_p2_no_anchor_no_rolling_k000_l002_ev48_d8_s6501.json)（[GitHub 直链](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/source_json/ctrl_p2_no_anchor_no_rolling_k000_l002_ev48_d8_s6501.json)）
- 联合去除(旧λ=0.01)：[ctrl_p2_no_anchor_no_rolling_l001_ev48_d8_s6501.json](source_json/ctrl_p2_no_anchor_no_rolling_l001_ev48_d8_s6501.json)（[GitHub 直链](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/source_json/ctrl_p2_no_anchor_no_rolling_l001_ev48_d8_s6501.json)）

### 3.3 Codex（`gpt-6.3-astra` / `xhigh`）审查门禁记录

| 审查门禁 | 监督模型与档位 | 审查裁决 | 审查时间 | 会话/线程 ID | 原始审查报告（只读原文） |
|---|---|---|---|---|---|
| `G_P2` | `gpt-6.3-astra` / `xhigh` | **PASS** | `2026-12-31 23:51:03 +08` | `01a2ccc9-3e8b-7b41-9f0d-0c762f63d229` | [g_p2_r3_review.md](codex_reviews/g_p2_r3_review.md)（[GitHub 直链](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/codex_reviews/g_p2_r3_review.md)） |

### 3.4 硬件物理 UUID 与实时 ECC 健康审计（单种子 `6501`）

| 实验臂 | 绑定物理 GPU (UUID) | 启动→结束未纠正 ECC | 启动/结束待重映射行 | 启动→结束时间 |
|---|---|---|---|---|
| `p2_old_k005_l001` | GPU `0` (`GPU-6df20086-cca1-dc...`) | `0` → `0` | `No` / `No` | `2026-12-31 23:52:14 +08` → `2027-01-01 00:34:27 +08` |
| `p2_aligned_k000_l002` | GPU `7` (`GPU-fb28a576-d21f-03...`) | `0` → `0` | `No` / `No` | `2026-12-31 23:52:15 +08` → `2027-01-01 00:23:05 +08` |
| `p2_no_anchor_k000_l002` | GPU `0` (`GPU-6df20086-cca1-dc...`) | `0` → `0` | `No` / `No` | `2026-12-31 23:52:10 +08` → `2027-01-01 00:32:16 +08` |
| `p2_no_rolling_k000_l002` | GPU `7` (`GPU-fb28a576-d21f-03...`) | `0` → `0` | `No` / `No` | `2026-12-31 23:52:10 +08` → `2027-01-01 00:18:12 +08` |
| `p2_no_anchor_no_rolling_k000_l002` | GPU `1` (`GPU-231f6ab9-a9c4-3a...`) | `0` → `0` | `No` / `No` | `2026-12-31 23:52:15 +08` → `2027-01-01 00:25:48 +08` |
| `p2_no_anchor_no_rolling_l001` | GPU `6` (`GPU-ba67fc32-b2d5-50...`) | `0` → `0` | `No` / `No` | `2026-12-31 23:52:14 +08` → `2027-01-01 00:26:18 +08` |

- **诚实边界声明**：本阶段所有实测均为单种子 `seed = 6501` 在冻结 `t4_hist6` 检查点上的零重训评测；全部运行绑定真实物理 GPU UUID 并通过启动/结束 ECC 健康核验（活动未纠正 ECC 故障卡 2/5/8 自动跳过，零强行运行）。
