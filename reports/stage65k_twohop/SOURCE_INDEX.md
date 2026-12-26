# Stage 65k 二跳因果链定向验证与 8 问核查来源索引（`SOURCE_INDEX`）

- **生成时间**：`2026-12-26 20:38:14 +08` ｜ **种子**：`6501` ｜ **本地文件数**：`33` ｜ **外部文献/源码链接数**：`7`
- **校验口径**：全部路径、字节数、时间戳与 SHA-256 前缀均由脚本直接读取本地磁盘实时生成，零手工编造。

## 一、仓库源码、实测 JSON 与日志索引

| 类别 | 仓库相对路径 | 大小 (B) | 修改时间 (`+08`) | SHA-256 前缀 | 核查用途说明 |
| :--- | :--- | ---: | :---: | :---: | :--- |
| `stage65k_code` | [`whatif/stage65k_twohop/collect_billiard_s65k.py`](../../whatif/stage65k_twohop/collect_billiard_s65k.py) | 25,945 | `2026-12-26 20:29:01 +08` | `0a3a697022a8a50b` | Track B 官方 MuJoCo 双物体受控台球二跳链与 do(remove O1) 中介移除真值采集脚本 |
| `stage65k_code` | [`whatif/stage65k_twohop/eval_twohop_s65k.py`](../../whatif/stage65k_twohop/eval_twohop_s65k.py) | 47,135 | `2026-12-26 20:32:05 +08` | `54acd0bcb453de3b` | Track A/B/C 全 12 模型（4 WhatIf + 3 图基线 + 5 65i 修复非图基线）二跳因果链定向验证与只读边阻断钩子评测脚本 |
| `stage65k_code` | [`whatif/stage65k_twohop/plot_twohop_zh_s65k.py`](../../whatif/stage65k_twohop/plot_twohop_zh_s65k.py) | 16,806 | `2026-12-26 20:36:39 +08` | `ba7442b62ff45fac` | Stage 65k 全中文三联统计与机理对比图绘制脚本 |
| `stage65k_json` | [`results/stage65k_twohop/billiard_collection_audit_n64_s65k.json`](../../results/stage65k_twohop/billiard_collection_audit_n64_s65k.json) | 1,357 | `2026-12-26 20:31:31 +08` | `0516194999e118ba` | Track B 64 正例（32 O1->O2 + 32 O2->O1）+ 64 阴性对照 + 64 移除中介真值采集与拒绝原因完整审计 JSON |
| `stage65k_json` | [`results/stage65k_twohop/twohop_eval_all12_s6501.json`](../../results/stage65k_twohop/twohop_eval_all12_s6501.json) | 135,818 | `2026-12-26 20:34:56 +08` | `dd3ff1641a7fce15` | Stage 65k 全 12 模型 Track A/B/C 完整指标、筛选漏斗、边门控审计、5 臂边阻断及 GPU 6 ECC 溯源 JSON |
| `q1_code` | [`whatif/stage65g/train_scale_phys_s65g.py`](../../whatif/stage65g/train_scale_phys_s65g.py) | 22,401 | `2026-12-23 18:31:54 +08` | `c69e690113b62e00` | Stage 65g 5x 随机物理 20k 训练脚本（证实 build_b1_model_s65g 使用 B1_BASE_CFG_S65F + use_dom_emb=False，train_hist_drop_prob=0.0） |
| `q1_code` | [`whatif/stage65f/b1_ablations_s65f.py`](../../whatif/stage65f/b1_ablations_s65f.py) | 81,925 | `2026-12-23 16:21:19 +08` | `e1781531ab1cf647` | Stage 65f B1 消融定义（证实 b1_no_dom_emb_hdrop 设置 train_hist_drop_prob=0.10） |
| `q1_json` | [`results/stage65g/part2_scale_phys_eval_s6501.json`](../../results/stage65g/part2_scale_phys_eval_s6501.json) | 3,624,071 | `2026-12-26 18:50:05 +08` | `11350c114ad2109c` | Stage 65g Part 2 四套评测（Nominal / PhysID / PhysOOD / ExpB_v2）完整实测 JSON |
| `q2_code` | [`whatif/stage65e/expB_unobserved_physics_s65e.py`](../../whatif/stage65e/expB_unobserved_physics_s65e.py) | 36,513 | `2026-12-23 13:25:15 +08` | `78a2a7313b174c09` | ExpB_v2 物理干预数据集、历史变体构造与 RMSE 计分源码 |
| `q2_code` | [`whatif/stage65f/eval_expB_b1_variants_s65f.py`](../../whatif/stage65f/eval_expB_b1_variants_s65f.py) | 15,015 | `2026-12-23 16:21:19 +08` | `a38e7e66e4d45561` | ExpB_v2 去混杂 ID-twin 替换与交互指标 I_hist_phys / I_z_idtwin_phys / zSwap_phys 精确计算源码 |
| `q2_json` | [`results/stage65f/expB_v2_b1_variants_s65f.json`](../../results/stage65f/expB_v2_b1_variants_s65f.json) | 1,211,133 | `2026-12-24 16:49:52 +08` | `241c65d23960cf02` | Stage 65f 各 B1 变体（含 b1_canon / b1_no_dom_emb / b1_no_dom_emb_hdrop）ExpB_v2 实测 JSON |
| `q2_json` | [`results/stage65h_combo/eval_4arm_combo_s65h.json`](../../results/stage65h_combo/eval_4arm_combo_s65h.json) | 1,178,440 | `2026-12-25 09:46:20 +08` | `d49080e0a404be64` | Stage 65h 4 臂组合（含 b1_numerics_min 与 hdrop 组合）ExpB_v2 实测 JSON |
| `q2_json` | [`results/stage65j_combo2/eval_6arm_combo2_s65j.json`](../../results/stage65j_combo2/eval_6arm_combo2_s65j.json) | 1,771,366 | `2026-12-26 00:42:27 +08` | `df952f30eea1fbe1` | Stage 65j 6 臂组合（含 l4_true4loss 与 hdrop 组合）ExpB_v2 实测 JSON |
| `q3_code` | [`whatif/stage65f/unified_contact_eval_s65f.py`](../../whatif/stage65f/unified_contact_eval_s65f.py) | 30,875 | `2026-12-23 16:17:35 +08` | `828cd7ab304cec39` | 统一无向接触骨架 AP/AUROC 与分支重连评测源码 |
| `q6_json` | [`results/stage65i_audit_ctrl/baseline_fixes/metrics/unified_offline_contact_eval_s65i_s6501.json`](../../results/stage65i_audit_ctrl/baseline_fixes/metrics/unified_offline_contact_eval_s65i_s6501.json) | 1,042,763 | `2026-12-26 03:06:52 +08` | `3753961571e10227` | Stage 65i 五臂修复基线离线动力学、P0-4 去泄漏与接触接近度评测 JSON |
| `q6_report` | [`reports/stage65i_baseline_alignment/stage65i_baseline_alignment_eval_report_s6501.md`](../../reports/stage65i_baseline_alignment/stage65i_baseline_alignment_eval_report_s6501.md) | 51,666 | `2026-12-26 07:24:35 +08` | `43e4c788fc6f862a` | Stage 65i 基线对齐修复全量评测中文阶段报告 |
| `q4_code` | [`whatif/stage65f/ac_mpc_core_s65f.py`](../../whatif/stage65f/ac_mpc_core_s65f.py) | 64,689 | `2026-12-23 17:24:56 +08` | `97f72dd7820d713d` | ActionCodecS65F（自定义 CW 4D 质心压缩）、P3_HORIZON_TAIL_S65F（L 保持尾）、task_potential_s65f（自定义无阶段势能）源码 |
| `q4_code` | [`whatif/stage65f/ac_mpc_eval_s65f.py`](../../whatif/stage65f/ac_mpc_eval_s65f.py) | 94,789 | `2026-12-24 00:26:10 +08` | `3b1467e8c1989f62` | P1/P2/P3 评测（含 P1/P2/P3 tail_blocks 配置与 P3 online_closed_loop 在线更新循环源码） |
| `q4_code` | [`whatif/stage57/official_py310_worker_s57.py`](../../whatif/stage57/official_py310_worker_s57.py) | 13,326 | `2026-12-11 18:19:47 +08` | `433ce20ee28b5a47` | 官方 CausalWorld 9D end_effector_positions 动作与 56D 结构化观测无损封装源码 |
| `q7_code` | [`whatif/stage65i_audit_ctrl/clean_ac_mpc.py`](../../whatif/stage65i_audit_ctrl/clean_ac_mpc.py) | 21,201 | `2026-12-25 14:03:17 +08` | `4134e8c332c122b9` | 清理版 AC-MPC（单峰 MPPI / 3 分量 GMM-CEM / init_center 与 kl_center 绑定及锚点未扣 KL 实证源码） |
| `q4_json` | [`results/stage65f/p1_acmpc_b1_canon_full_ep50_s6501.json`](../../results/stage65f/p1_acmpc_b1_canon_full_ep50_s6501.json) | 3,756 | `2026-12-24 00:52:30 +08` | `31759512a6a5beae` | P1 b1_canon 含 4D 压缩基线实测 JSON |
| `q4_json` | [`results/stage65f/p1_acmpc_b1_canon_full__nocwcs_ep50_s6501.json`](../../results/stage65f/p1_acmpc_b1_canon_full__nocwcs_ep50_s6501.json) | 2,046 | `2026-12-24 20:00:04 +08` | `c9bf7afd341af4f2` | P1 去掉 CW 4D 压缩回到 9D 消融实测 JSON |
| `q4_json` | [`results/stage65f/p1_acmpc_b1_canon_full__nocwcs__nodelta_ep50_s6501.json`](../../results/stage65f/p1_acmpc_b1_canon_full__nocwcs__nodelta_ep50_s6501.json) | 2,415 | `2026-12-25 01:10:21 +08` | `51920ce81b632b12` | P1 去掉 CW 4D 压缩与 delta 编码消融实测 JSON |
| `q4_json` | [`results/stage65i_audit_ctrl/p3_clean_b1_canon_diag_full_ref_n8_d2_s6501.json`](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_diag_full_ref_n8_d2_s6501.json) | 1,825 | `2026-12-25 14:19:48 +08` | `7f34a406bb6c533c` | P3 2 域诊断参考基线（含 L 尾）JSON |
| `q4_json` | [`results/stage65i_audit_ctrl/p3_clean_b1_canon_diag_E6_notail_n8_d2_s6501.json`](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_diag_E6_notail_n8_d2_s6501.json) | 1,825 | `2026-12-25 14:16:07 +08` | `dc4d3a24746ad84e` | P3 2 域诊断去 L 尾（E6_notail）消融 JSON |
| `q7_json` | [`results/stage65i_audit_ctrl/p3_clean_b1_canon_full_gmm_cem_n32_d8_s6501.json`](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_full_gmm_cem_n32_d8_s6501.json) | 4,554 | `2026-12-26 10:32:38 +08` | `163a3a0a1a16c071` | P3 全 8 域 3 分量 GMM-CEM 实测 JSON（39.45%） |
| `q7_json` | [`results/stage65i_audit_ctrl/p3_clean_b1_canon_full_prior_center_n32_d8_s6501.json`](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_full_prior_center_n32_d8_s6501.json) | 4,438 | `2026-12-26 03:49:40 +08` | `a46c334552a19c56` | P3 全 8 域 prior_center 实测 JSON（35.55%） |
| `q7_json` | [`results/stage65i_audit_ctrl/p3_clean_b1_canon_full_prior_center_gmm_cem_n32_d8_s6501.json`](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_full_prior_center_gmm_cem_n32_d8_s6501.json) | 4,577 | `2026-12-26 16:08:16 +08` | `7ffd102d37ae1938` | P3 全 8 域 prior_center + GMM-CEM 联合实测 JSON（33.20%） |
| `q8_json` | [`results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15_n32_off6000_on0_s6501.json`](../../results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15_n32_off6000_on0_s6501.json) | 5,072 | `2026-12-26 06:19:52 +08` | `20af463ffef10dd5` | P3 冻结世界模型 b1_canon（on0）全 8 域实测 JSON（35.94%） |
| `q8_json` | [`results/stage65f/p3_acmpc_online_closed_loop_b1_canon_full__phitb_0p15_n32_off6000_on20000_s6501.json`](../../results/stage65f/p3_acmpc_online_closed_loop_b1_canon_full__phitb_0p15_n32_off6000_on20000_s6501.json) | 5,157 | `2026-12-26 12:32:28 +08` | `c85d23d5efd355e3` | P3 在线闭环更新 b1_canon（on20000）全 8 域实测 JSON（36.72%） |
| `q8_json` | [`results/stage65f/p3_acmpc_online_closed_loop_cf_jepa_canon_full__phitb_0p15_n32_off6000_on20000_s6501.json`](../../results/stage65f/p3_acmpc_online_closed_loop_cf_jepa_canon_full__phitb_0p15_n32_off6000_on20000_s6501.json) | 5,119 | `2026-12-25 23:35:09 +08` | `3cc2685c79da4cc8` | P3 在线闭环更新 cf_jepa_canon（on20000）全 8 域实测 JSON（3.52%） |
| `q8_json` | [`results/stage65f/p3_acmpc_online_closed_loop_prior_only_full_n32_off6000_on20000_s6501.json`](../../results/stage65f/p3_acmpc_online_closed_loop_prior_only_full_n32_off6000_on20000_s6501.json) | 5,109 | `2026-12-26 13:23:25 +08` | `d4f8d4009179ca06` | P3 在线闭环更新 prior_only（on20000）全 8 域实测 JSON（0.78%） |
| `q4_log` | [`results/stage65i_audit_ctrl/logs/full_p3_E6_notail.log`](../../results/stage65i_audit_ctrl/logs/full_p3_E6_notail.log) | 1,156 | `2026-12-26 19:25:08 +08` | `6c91ec401b12f7e0` | P3 全 8 域去 L 尾（full_E6_notail）实时运行日志（前 7/8 域已落盘，第 8 域运行中） |

## 二、外部官方源码与原始论文链接

| 文献 / 官方仓库 | 直链 | 引用说明 |
| :--- | :--- | :--- |
| CausalWorld Official GitHub Repository (rr-learning/CausalWorld) | https://github.com/rr-learning/CausalWorld | 官方 9 维动作空间（joint_positions / end_effector_positions / joint_torques）、56 维结构化观测与 PickingTaskGenerator 源码 |
| CausalWorld: A Robotic Manipulation Benchmark for Causal Structure and Transfer Learning (Ahmed et al., ICLR 2021) | https://arxiv.org/abs/2010.04296 | CausalWorld 原论文 |
| Residual Policy Learning (Silver et al., 2018/2019) | https://arxiv.org/abs/1812.06298 | RPL 原论文：在基础控制器/MPC 之上学习残差策略 pi(s) = pi_0(s) + f_theta(s) |
| Residual Reinforcement Learning for Robot Control (Johannink et al., ICRA 2019) | https://arxiv.org/abs/1812.03201 | 面向接触丰富机器人控制的残差强化学习原论文 |
| Learning to Induce Causal Structure / Chemistry Benchmark (Ke et al., ICLR 2021) | https://arxiv.org/abs/2107.10483 | 原生单向非对称有向因果图基准参考 |
| Causal Dynamics Learning for Task-Independent State Abstraction (CDL, Wang et al., ICML 2022) | https://arxiv.org/abs/2206.13452 | 机器人动力学状态变量有向因果依赖评测参考 |
| Generalizing Goal-Conditioned RL with Variational Causal Reasoning (GRADER, Ding et al., NeurIPS 2022) | https://arxiv.org/abs/2207.09081 | 变分因果图推理与目标条件控制参考 |
