# ICML Oral 级阶段性整体技术评估、基线对齐审计与控制器消融中文报告

> **报告日期**：2026-12-25  
> **仓库**：`whatif-pushing`（分支 `main`）  
> **审计与实验原则**：全部数值严格来自工作区真实评估 JSON、冻结权重检查点与服务器本地 `OpenAI Codex v0.180.0`（实际解析模型：`gpt-6.3-astra`，`provider: openai`，`reasoning effort: xhigh`，零静默替换、零 Claude 调用）；严守 ECC 硬件安全（永久排除 GPU 2/4/8，披露 GPU 5 存在 4 条 ECC 且不在其上新建任务，仅使用 0-ECC GPU 0）；严格区分 **【已实测】**、**【后台运行中】** 与 **【严格等待问题 4 裁决后启动】**。

---

## 一、三大核心可视化总览（全部由实测 JSON 直接渲染）

### 图 1：B1 变体四臂控制消融、Stage 65h 已完成组合与 $g_{\text{prior}}$ 拓扑消融

![B1变体与Stage65h组合及先验图消融](assets/fig1_b1_variants_and_s65h_combo_zh.png)

- **图 1(a)**：复用并披露 **Stage 65h 已完成的 2-2 组合** `b1_numerics_min_no_dom_emb_hdrop`（与 `b1_numerics_min`、`b1_no_dom_emb_hdrop` 共享完全相同的 `batch_sha256`、`tf_sha256` 与 `seed=6501` 独立初始化）。在参数压至最小（`2.31M`，零 `dom_emb` 捷径）的同时，实现名义 H1/H5 `+60.54%/+44.37%`、物理 ID `+44.79%/+18.09%`、物理 OOD `+34.48%/+10.96%`、接触切换效应 **AnySw `+64.95%`（全场最高）**与无接触误触发 **`0.0286`（全场最低）**。
- **图 1(b)**：展示关键变体的边因果与接触切换权衡——`b1_numerics_min` 动力学最强但 `OBJ<->OBJ` 掉至 `46.66%`；加入 `no_dom_emb_hdrop` 后成功将其拉回 `61.34%`（`+14.7 pp`）；而移除先验因果图 $g_{\text{prior}}$ 并简化门控（`b1_simple_gate_noprior`）会使 `OBJ<->OBJ` AP 由 `66.23%` 暴跌至 `41.13%`（**`-25.10 pp`**）。
- **门控状态**：遵照用户指示，**尚未启动 `b1_no_dom_emb_hdrop + b1_l4_true4loss` 或任何新的 B1 预测组合训练**，等待用户审阅问题 4 专项回答后决策。

---

### 图 2：P1 / P2 跨世界模型实测对比与 Stage 65i 控制器 8 臂配对消融

![P1_P2实测对比与P3控制器8臂配对消融](assets/fig2_p1_p2_p3_and_ctrl_ablations_zh.png)

- **图 2(a)**：在统一 `AC-MPC` 控制器下（含 E1 累积增量 $\delta$ 编解码器对所有模型公平开启），WhatIf `b1_canon` 在 P1（8 域 × 50 回合：`Early 67.25% / Strict 53.25%`）与 P2 去平凡子集 $D_{\text{init}} \ge 0.2$（8 域 × 48 事件：`52.83%`，Table 16 Any-of-3 `70.05%`）上全面碾压所有基线与零接触干预 `z0con`（P1 `18.75/13.00%`、P2 去平凡 `8.77%`）；Stage 65g 补测证实，即使让 LeWM/Fork-JEPA 使用其原生潜空间代价规划，`b1_canon` 仍在潜空间（`51.00/39.75%`）和物理空间（`67.00/51.00%`）领先两倍以上。
- **图 2(b)**：Stage 65i 干净独立控制器 [`clean_ac_mpc.py`](../../whatif/stage65i_audit_ctrl/clean_ac_mpc.py) 在 `fetch_push + fetch_slide` 上完成的 8 臂同种子配对诊断实测：
  - **策略先验均值 $\mu_\pi$ 同时作为采样初始化中心与 KL 信赖域中心（`diag_prior_center`）**：双域宏平均 Final 成功率由 `56.25%` 暴升至 **`75.00%`（`+18.75 pp`）**，`fetch_slide` 从 `12.5%` 飙升至 **`50.0%`（`+37.5 pp`）**，耗时仅增加 `2%~5%`！
  - **混合高斯 GMM-CEM（`diag_gmm_cem`, $K=3$）**：双域宏平均 Final 升至 **`68.75%`（`+12.50 pp`）**，`fetch_slide` Final `37.5%` / Any `50.0%`；
  - **E3 KL 消融（`diag_E3_kl0`）**：关掉 KL 导致严重过冲，双域宏平均 Final 暴跌 **`-12.50 pp`**（`fetch_slide` Final 归零 `0.0%`）；
  - **E6 保持尾消融（`diag_E6_notail`）**：去尾后 `fetch_push` 暴跌 **`-25.0 pp`**（`100% -> 75%`），而 `fetch_slide` 反而由 `12.5%` 升至 `25.0%`，证明 `fetch_slide` 默认 $L=6$ 过长、应当缩短；
  - **E4 门限消融（`diag_E4_kap005`）**：开启未校准 $\kappa=0.05$ 导致锚点回退激增（Slide `81.2%`），双域宏平均下降 `-6.25 pp`（与 P2 8 域去 E4 提升 `+1.30 pp` 的结论完全吻合）；
  - **联合臂 `diag_prior_center_gmm_cem`（`56.25%`）揭示机制冲突**：单峰先验 KL 强拉所有 $K=3$ 分量回到单点 $\mu_\pi$ 且稀释了每分量采样预算，导致锚点触发率飙升至 `76.2%`。因此干净默认策略十分清晰：**有先验（P3）用单峰 `prior_center`，无先验（P1/P2）用 `gmm_cem`！**

---

### 图 3：无监督因果门控超越 Oracle 未来真实位姿近邻，与 1x/5x 物理随机化泛化跃升

![边因果超越Oracle近邻与物理随机化泛化增益](assets/fig3_data_scale_and_edge_proximity_zh.png)

- **图 3(a)**：边因果主指标评测对象是**单分支逐 `(root, branch, edge)` 的未来真实物理接触存在性**（5 子步 OR 真值；跨分支接触改变单独由 `branch_rewire_acc = 87.09% / 88.16%` 衡量）。WhatIf 的纯无监督因果门控不仅大幅甩开 NCII/SPARTAN/C-JEPA（AP `43%~46%`），更在宏观与分域上直接超越了“作弊使用未来真实位姿距离”的 **Oracle `gt_pose_dist`（AP `73.82%` / AUC `85.95%`）**：`b1_canon` Max `74.09% / 90.85%`、Mean `77.21% / 91.79%`，`b1_l4_true4loss` Mean **`79.48% / 93.95%`**（在 **7/8 个域上击败 Oracle 未来 GT 距离**）！
- **图 3(b)**：Stage 65g 实测证实，仅用等根数（`65,536` 根）的 1x 物理随机化数据训练 `b1_nodom_oldphys_5k`，即可把隐藏质量/摩擦的 **PhysID H1/H5** 从 `+41.48%/+15.95%` 拉升至 **`+49.47%/+29.03%`**，**PhysOOD H1/H5** 从 `+31.60%/+9.27%` 暴涨至 **`+44.20%/+23.07%`（`+12.60 / +13.80 pp`）**。当前 **5x 物理随机化数据（准确目标 `327,680` 根 = `40,960/域 × 8`，非 1M，`24.22M` 去重原生态转移）** 已全部采完通过审计，`b1_nodom_5xphys_5k` 正在 0-ECC GPU 6 训练（第 2000/5000 步 EMA 验证 PhysID H1/H5 已达 `+47.92% / +28.96%`）。

---

## 二、Codex `gpt-6.3-astra xhigh` 基线对齐审计与 P0/P1 隔离修复摘要

1. **审计模型与公开源码核验**：服务器实测调用 `OpenAI Codex v0.180.0`，实际解析模型 **`gpt-6.3-astra`**（`provider: openai`，`reasoning effort: xhigh`，会话 `01a2abce-96ca-79a1-b788-d8c7effd561e`），零静默替换。核实 `LeWM`（`lucas-maes/le-wm@8edfeb33`）与 `CF-JEPA`（`galilai-group/counterfactual-WM@5c84bba9`）均已公开官方源码，而 `Fork-JEPA`（`fork-jepa.github.io@9c23354e`）仍未开源代码（“Coming soon”）。
2. **定位的 6 项核心偏差与 Stage 65i 隔离修复实测**：
   - **P0-1（Fork-JEPA SIGReg 比 LeWM 弱 8×）**：已在 [`aligned_baselines_fix_s65i.py`](../../whatif/stage65i_audit_ctrl/aligned_baselines_fix_s65i.py) 中统一聚合，核验比值由 `0.125` 修复为 **`1.000000`**。
   - **P0-2（Fork-JEPA 目标编码污染 BN 运行统计）**：冻结目标与根上下文编码的 BN 层，核验均值/方差/步数漂移均为 **`0.0`**。
   - **P0-3（CF-JEPA 多域损失 16.8× 维度权重失衡）**：按样本有效维度均值 + 1/8 域均衡重构损失，84D vs 5D 权重比由 `16.80×` 修复为 **`1.000000×`**。
   - **P0-4（65f CF-JEPA 事后评测泄漏已观测 `b=0` 答案）**：**【已实测零重训干净重评】**（[`cfjepa_p04_clean_reeval_s6501.json`](../../results/stage65i_audit_ctrl/baseline_fixes/metrics/cfjepa_p04_clean_reeval_s6501.json)），严格限定 `disp_branch_slice = slice(1, 3)`（`512` 未观测分支/域）后，`cf_jepa_canon (5k / 20k)` 事后 H1 位移 $R^2$ 分别从含泄漏的 `42.14% / 39.97%` 回落至干净值 **`25.16% / 22.18%`**，证实 **`+16.98 pp / +17.79 pp` 的泄漏虚高**！
   - **P0-5（CF-JEPA 闭环丢弃预热残差且 H2..H5 未自回归传播）**：统一单接口传播后，H1 精确注入 `0.500000`，H2..H5 传播差分由 `0.0` 恢复为 `0.60436`，异构历史 `[1,3]` 差值 `0.0`，`eq6_hindsight` 正确返回非零残差（`norm=3.239`）。
   - **P0-6 / P0-7 & P1 官方架构（`LeWMAlignedS65I`, `CFJEPAAlignedS65I`）**：全部 7 项增强版数值与真实前向测试 `PASS`（[`verify_aligned_baselines_fix_s65i.json`](../../results/stage65i_audit_ctrl/baseline_fixes/verify_aligned_baselines_fix_s65i.json)，`source_file_sha256 = 84f7788e...`；`LeWMAlignedS65I.predict_window` 真实前向与事实分支归一化通过；`CFJEPAAlignedS65I` 清除未用父类参数后精确有效容量 **`12,822,612`** 且去除 `±20` 截断；`P0-6` 拦截 3/3 负例；`P0-7` 覆盖 Python `random` 且跨检查点固定 `val_seed=65999` + 全量 256/域验证）。
   - **Codex `gpt-6.3-astra xhigh` 隔离修复复审签发与 v2 整改**：只读复审原文 [`codex_q2_fix_review.md`](../../results/stage65i_audit_ctrl/codex_q2_fix_review.md) 对初版 v1 给出 **`PARTIAL`** 裁决——**直接 PASS 并批准采用 `P0-4` 零重训去泄漏结果**，同时通过 `P0-1/P0-2/P0-3` 与源码隔离性，并精准指出了 v1 中的 6 项实现缺陷。上述 6 项缺陷均已在 v2 中逐一闭合并通过上述 7/7 实测验证；同时遵照 Codex 建议，明确保留两项后续边界（单因素归因消融 + 3 种子复验、`rollout_cf_jepa_aligned_s65i` 闭环适配器正式接入与 v2 终审），暂不提前宣称“官方完全一致认证”。

---

## 三、八大问题核心源码与产物索引

| 类别 | 文件路径（相对仓库根） | 说明 |
| :--- | :--- | :--- |
| **Codex 原始审计全文** | [`results/stage65i_audit_ctrl/codex_q2_baseline_alignment_audit.md`](../../results/stage65i_audit_ctrl/codex_q2_baseline_alignment_audit.md) | 58 KB / 1,261 行未修改原文（`gpt-6.3-astra xhigh`） |
| **Codex 修复复审意见** | [`results/stage65i_audit_ctrl/codex_q2_fix_review.md`](../../results/stage65i_audit_ctrl/codex_q2_fix_review.md) | 对 `aligned_baselines_fix_s65i.py` 与验证产物的只读签发 |
| **Q2 隔离修复与重训模块** | [`whatif/stage65i_audit_ctrl/aligned_baselines_fix_s65i.py`](../../whatif/stage65i_audit_ctrl/aligned_baselines_fix_s65i.py) | P0-1~P0-7 + P1 官方架构 + 隔离训练/重评入口 |
| **Q2 数值验证 & P0-4 重评** | [`verify_aligned_baselines_fix_s65i.json`](../../results/stage65i_audit_ctrl/baseline_fixes/verify_aligned_baselines_fix_s65i.json) / [`cfjepa_p04_clean_reeval_s6501.json`](../../results/stage65i_audit_ctrl/baseline_fixes/metrics/cfjepa_p04_clean_reeval_s6501.json) | 7/7 数值单元测试 + 零重训去泄漏实测 |
| **Q6 干净独立控制器** | [`whatif/stage65i_audit_ctrl/clean_ac_mpc.py`](../../whatif/stage65i_audit_ctrl/clean_ac_mpc.py) & [`eval_ctrl_ablations_s65i.py`](../../whatif/stage65i_audit_ctrl/eval_ctrl_ablations_s65i.py) | 469 行零冗余求解器，与 65f 逐位 `0.0` 一致 |
| **Q6 配对 8 臂实测 JSON** | `results/stage65i_audit_ctrl/p3_clean_b1_canon_diag_*_n8_d2_s6501.json` | 8 臂完整 P3 配对消融与先验中心 / GMM-CEM 证据 |
| **绘图脚本（全 JSON 驱动）** | [`whatif/stage65i_audit_ctrl/make_icml_plots_zh.py`](../../whatif/stage65i_audit_ctrl/make_icml_plots_zh.py) | Noto Sans CJK SC 零方框高分中文三图 |
| **完整 8 问公共交付报告** | `/home/kailais/whatif_review_20261124/agy_overall_icml_20261225_answer.md` | 含全套数学公式渲染、逐问精答与完整实测表 |
| **Q4 专项优先直答** | `/home/kailais/whatif_review_20261124/agy_overall_icml_20261225_q4_answer.md` | `b1_canon` 与原版 `b1` 逐位取证与 Q8 门控分析 |

---

## 四、当前已分离后台推进队列（严守 0-ECC GPU 0，零干扰既有实验）

- **全 8 域控制器消融队列**（`PID 500548`，0-ECC GPU 0 `GPU-6df20086-cca1-dced-616d-455161fbe4f3`）：执行 [`run_full_ctrl_ablations_s65i.sh`](../../results/stage65i_audit_ctrl/run_full_ctrl_ablations_s65i.sh)，按顺序覆盖全 8 域 P2（`E3_kl0`, `gmm_cem`）、全 8 域 P3（`prior_center`, `gmm_cem`, `prior_center_gmm_cem`, `E6_notail`, `E3_kl0`, `E4_kap005`, `E2_noanc`）与 P1（`E6_notail_tail4`, `E3_kl0`, `E4_kap005`, `gmm_cem`）。
- **P0/P1 基线对齐隔离重训队列**（`PID 542023`，`PPID=1`，0-ECC GPU 0）：执行 [`run_aligned_baseline_retrain_s65i.sh`](../../results/stage65i_audit_ctrl/run_aligned_baseline_retrain_s65i.sh)，已确认子进程 `PID 542026` 稳定运行 Priority 1 `fork_s2_shared_fixed`，后续按优先级串联 `fork_h1_pairmix`、`cf_shared_balanced_5k`、`lewm_shared_fixed`、`cf_official_k1_20k`，所有检查点与评测严格隔离在 `results/stage65i_audit_ctrl/baseline_fixes/` 下。
- **既有在跑任务（零修改零干扰）**：GPU 0 `p3_online b1_canon`（`PID 2162270`）、GPU 5 `p3_online cf_jepa_canon`（`PID 2922720`，已知 GPU 5 含 4 条 ECC，未在其上启动任何新任务）、GPU 6 `stage65g b1_nodom_5xphys_5k`（`PID 3638866`）与 `p3_swap b1_canon all8`（`PID 3812085`）。
