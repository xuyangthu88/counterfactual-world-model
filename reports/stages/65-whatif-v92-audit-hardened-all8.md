# Stage 65：审计整改闭环、`WhatIf-v9.2` 主线跃升与全 8 域四方同协议大考

> **核心结论速览**：本阶段针对独立只读审计（`background_audit_20261216_011604_report.json`）列出的全部 **12 项原始未结事项** 逐项开展代码、数据、评测与归档整改（详见第一节原始 12 项精确映射表，保留未达标性能项的真实状态，绝不替换或美化定义），并在严格 8 路互斥隔离的新数据集与评测清单上，以洁净的三支柱通用纯神经主线 **`WhatIf-v9.2`（`2.63M` 参数，无 `delta_msg`、无开环 `NeuralExo`、无任务专属规则）** 完成了全部 6 个世界模型与 3 套控制协议（含全 5 组 `Block-CF-CAPPO`）的同版本重训与重测：
> 1. **世界模型（全 8 域正式测试集 `2,048` 根；WhatIf 系列 5,000 步、三方基线 3,000 步）**：`WhatIf-v9.2` 被动物体 3D 位置动作效果 **`H1 PosEff R² = +53.73%`**（**H1 宏平均首次突破用户 `> 50%` 目标**，5/8 域超 50%，较 Stage 63 `49.70%` 提升 **`+4.02pp`**）、直接位移 **`H1 PosDisp R² = +68.37%`**（`+4.29pp`）；5 块长视界 **`H5 PosEff R² = +36.89%`**（较 Stage 63 `30.36%` 提升 **`+6.54pp`**，但 2/8 域超 50%，**H5 尚未达到 `> 50%` 目标**）、**`H5 PosDisp R² = +58.60%`**（较 Stage 63 `54.68%` 提升 **`+3.93pp`**）；Fork-JEPA 附录 C.1 仅拟合半集筛维探针 **`H1 M-ID-Δ(Passive) = +43.36%` / `H5 M-ID-Δ(Passive) = +36.57%`**；无监督仿真接触边发现 **`H1 AUROC = 0.9365 / AP = 0.7588`**（零接触标签训练，较 Stage 63 `0.9255 / 0.7429` 分别提升 `+0.0110 / +0.0159`）。三方论文对齐状态复现基线（`12.95M–13.56M`，参数量为我方 `4.9×–5.1×`，训练 3,000 步）的被动物体 `H1 PosEff R²` 分别为 `CF-JEPA Prosp. -19.07%`、`Fork-JEPA -93.25%`、`LeWM -240.60%`。
> 2. **同初态单因素结构消融**：与主模型共享 100% 相同初始权重（`0` 错配）及完全相同批次/教师强制随机流的 `Ab: No-Switch` 为 `H1 PosEff +51.80% / H5 +35.34%`（主模型在全部 4 项主要被动位置 `PosEff/PosDisp` 指标及 `H1/H5 M-ID-Δ(Passive)` 上胜出，彻底消除 Stage 63 的 `No-Switch` 主指标倒挂；同时如实披露 `Ab: No-Switch` 在绝对位姿探针 `H1 M-ID(Passive)` `80.62%` vs `73.32%` 及 `H1 M-ID-Δ(FullObs)` `51.36%` vs `42.51%` 上仍高于主模型）；`Ab: No-Graph` 在被动动作效果上塌缩至 `H1 -0.25% / H5 -0.36%`；2048/2048 全测试集最终权重零化接触边门控干预使 18 维被动反事实差精确归零（`max_diff = 0.0`）。
> 3. **三套下游控制协议全线进展与诚实边界**：
>    - **Protocol 1（25 步短视界子目标，50 步预算，`short=0`）**：`WhatIf-v9.2` 达 **`58.20%`**（`8/8` 域全胜，较 Stage 64 `54.30%` 提升 **`+3.91pp`**），为最强基线 `CF-JEPA Prosp.`（`23.05%`）的 **`2.53×`**、`Fork-JEPA`（`19.92%`）的 **`2.92×`**、`LeWM`（`19.53%`）的 **`2.98×`**；在每域 16 幕、边界动作裁剪的 `stable-worldmodel@21446f1e` 原版白噪声 Vanilla CEM 对照（无约束核心更新与参考函数在 `I=10/30` 下误差精确为 `0.0`）中，`WhatIf-v9.2` 仍达 **`32.03%`**，为 `LeWM`（`14.06%`）的 **`2.28×`**、`CF-JEPA Prosp.`（`12.50%`）的 **`2.56×`**、`Fork-JEPA`（`9.38%`）的 **`3.42×`**。
>    - **Protocol 2（CF-JEPA 单步 / 同事件倒带 3 次累计重试 / 3 步连续重规划，384 事件，含完整终止/短块边界追踪）**：纯前瞻 `WhatIf-v9.2` 达 **`54.95% / 64.58% / 41.15%`**（短块 `0/0`），全面超越带事后特权的 `CF-JEPA Eq.6 Hindsight*`（`38.54% / 51.82% / 25.00%`）、`LeWM`（`39.32% / 48.96% / 23.96%`）与 `Fork-JEPA`（`33.85% / 45.31% / 21.88%`）。
>    - **Protocol 3（官方原生任务 `Block-CF-CAPPO`，混合历史长度修复，全 5 组同版本重测）**：`WhatIf-v9.2 + Block-CF-CAPPO` 零搜索纯策略达 **`SubAny 10.16% / Final 7.42%`**（较 Stage 64 `7.03% / 5.86%` 提升 **`+3.12pp / +1.56pp`**，`20.7 ms/blk`），叠加 `H=3` `CF-MPPI` 达 **`SubAny 22.27% / Final 16.02%`**（较 Stage 64 `17.19% / 12.89%` 提升 **`+5.08pp / +3.12pp`**），在官方 `FetchPushDense-v4` 达 **`68.8% / 50.0%`**、`FetchSlideDense-v4` 达 **`28.1% / 3.1%`**、官方稀疏 0/1 `OGBench Cube-Single` 达 **`71.9% / 71.9%`**（纯策略 `46.9%`）、双块 `OGBench Cube-Double` 达 **`3.1% / 3.1%`**（四方基线均为 `0.0%`，低于 Stage 64 的 `6.25%`），8 域 `MPPI SubAny` 为无模型 `SAC+HER`（`3.12% / 0.00%`）的 **`7.12×`**、三方世界模型对照（`0.78%–1.56%`）的 **`14.25×–28.50×`**。**同时如实保留未解项**：官方完整任务 `pusht`、`cw_picking`、`cw_stacking2` 在全部 5 组方案下官方成功率仍为 `0.0%`。

---

## 一、原始 12 项独立审计事项逐项核验表（严格按 `background_audit_20261216_011604_report.json` 原始顺序）

本表严格保留原始审计 `unresolved` 数组的全部 12 项原始定义与顺序（**不替换、不隐藏未达标性能项**），逐项报告 Stage 65 修复后的真实状态与可复核证据：

| 原序 | 原始审计事项（verbatim 主题） | Stage 65 整改措施与诚实边界 | 可复核源码 / JSON 证据 | 当前状态 |
|---:|---|---|---|---|
| **#1** | 探针拟合与规划轨迹重叠（`pusht` / `ogbench_*`） | 重划严格 **8 路互斥** 幕段（`train / val / test_probe_fit / test_probe_eval / p1_fork25 / p2_cf_rewind / p3_test / p3_online`），`pusht` 按 `0..179 / 180..186 / 187..194 / 195..199 / 200..205`，`ogbench_*` 按 `play / val 0..39 / 40..69 / 70..84 / 85..99`，`fetch/cw` 移至 `9100000+..9400000+` | [collect_official_s65.py](../../whatif/stage65/collect_official_s65.py)、[collect_eval_manifests_s65.py](../../whatif/stage65/collect_eval_manifests_s65.py)、[manifest_replay_audit_s65.json](../../results/stage65/manifest_replay_audit_s65.json)（8 域 `nonzero_overlaps = {}`） | **已解决 (PASS)** |
| **#2** | 混合 `hist_valid` 批次下 JEPA/CF-JEPA 全局 `max()` 缺陷 | 在 `baselines_s65.py` 对全部三方基线实现按 `t_eff in {1, 2, 3}` 子批分组推演再按原索引回填；Protocol 3 全 5 组同版本重训重测 | [baselines_s65.py](../../whatif/stage65/baselines_s65.py)、[block_cf_cappo_s65.py](../../whatif/stage65/block_cf_cappo_s65.py)、[verification_stage65.json](../../results/stage65/verification_stage65.json)（Gate 7：`jepa=3.58e-7`, `cf=2.38e-7`） | **已解决 (PASS)** |
| **#3** | 环境终止、截断与实际执行长度边界处理 | 修复 P1/P2/清单采集与复原全路径：`restore_env_s65` 独立接管全部三类复原（OGB 预热/历史、PushT 前缀、Fetch/CW 种子预热）并逐一强校验 `done/tm/tr/exec_len==5`（经全 8 域 640 例实测 0 异常）；清单采集与回放遇终止立即 `break`；P1 记录原生步数、短块、官方回报/成功与终止直方图；P2 One-Shot/Retry 显式捕获 `tm/tr/exec_len`，禁止短块/终止结果作为 Eq.6 事后锚点传入下一轮，且 Replan-3 严格区分提前终止（`<15` 步）与末步终止（`=15` 步），全 5 组 P2 已重测落盘 | [collect_eval_manifests_s65.py](../../whatif/stage65/collect_eval_manifests_s65.py)、[eval_3protocols_s65.py](../../whatif/stage65/eval_3protocols_s65.py)、[protocol2_cf_rewind_cf_jepa_s65_eq6_hindsight.json](../../results/stage65/protocol2_cf_rewind_cf_jepa_s65_eq6_hindsight.json)（`early=0, final_step_term=1, short=1/1`） | **已解决 (PASS)** |
| **#4** | PushT 训练集跨幕速度残留（Stage 63 `132/180` 幕串扰） | 将 `env.reset(seed=0)` 迁入幕内循环重采 `pusht_{train,val,test}.pt`，并在 `dataset_audit_s65.json` 完整保存全部 195 幕（180 训 + 7 验 + 8 测）逐幕首帧误差明细：`179/180` 训幕与全部 `15/15` 验/测幕首帧误差 `<= 3.0518e-5 px`（float32 1 ULP，`max_agent_frame1_err_px <= 1.53e-5 px`）；唯一 `> 1e-4 px` 为 `ep 50`（`agent_err = 0.0`, `block_err = 9.4030 px`，已在第六节如实披露该单幕方块跳变现象，不作无直接证据的物理归因） | [collect_official_s65.py](../../whatif/stage65/collect_official_s65.py)、[dataset_audit_s65.json](../../results/stage65/dataset_audit_s65.json)（`pusht_per_episode_frame1_audit` 含全部 195 幕明细） | **已解决（单幕异常已全量逐幕披露）** |
| **#5** | 全量清单复原重放校验（取代抽审，消除 OGB 残余抖动） | 在 `restore_env_s65` 中加入 `mujoco.mj_resetData(u._model, u._data)` 清空暖启动残余并锁死 `ogb_goal_ob`；对全量 `256/256` P1 + `384/384` P2（`640/640`）逐例审验 | [manifest_replay_audit_s65.json](../../results/stage65/manifest_replay_audit_s65.json)（640/640 例误差全 `0.0`，`n_bad_exec_len_or_early_term = 0`） | **已解决 (PASS)** |
| **#6** | P1 轨迹来源、CEM 对齐与原生指标披露 | 抽离真实共享求解器 `solve_vanilla_upstream_cem_s65` 并在 `I=10/30` 与参考函数 `_aligned_21446f1e_cem_update_reference` 比对得 `0.0`（无裁剪、逐次重设种）；同时运行每域 16 幕、边界裁剪的 4 方原版 CEM 对照并记录 P1 原生回报/成功率，第六节完整披露全部协议差异与轨迹来源 | [eval_3protocols_s65.py](../../whatif/stage65/eval_3protocols_s65.py)、[cem_alignment_s65.json](../../results/stage65/cem_alignment_s65.json)（`parity_diff = 0.0`，原版四方：`32.03%` vs `14.06% / 12.50% / 9.38%`） | **已解决（边界差异完整披露）** |
| **#7** | 消融共享初始化不一致 | `build_aligned_variant_s65` 按同名同形复制规范参考初始权重 `ref_init_sd_v92.pt` 并强断言 `0` 错配；3 变体共用精确一致的 `batch_sha256` 与 `tf_sha256` | [whatif_v92_s65.py](../../whatif/stage65/whatif_v92_s65.py)、[trained_weight_audit_s65.json](../../results/stage65/trained_weight_audit_s65.json)（`162/162`、`98/98` 零错配） | **已解决 (PASS)** |
| **#8** | 历史基线、消融与图表手工抄数误报 | 编写 `render_tables_and_plots_s65.py` 全自动从严格 JSON 渲染全部主表与配图；SAC+HER 明确标注 `N/A (Model-Free)`；本报告全部历史对比增量与倍率均经脚本基于未舍入原值精确复核 | [render_tables_and_plots_s65.py](../../whatif/stage65/render_tables_and_plots_s65.py)、[tables_stage65.md](../../results/stage65/tables_stage65.md)、[summary_stage65.json](../../results/stage65/summary_stage65.json) | **已解决 (PASS)** |
| **#9** | 完整逐域指标、探针仅拟合半集筛维及近零分母披露 | `compute_mid_probes_s65` 改为严格仅拟合半集筛维（`sd_y_fit > 5e-3`，并在评分阶段保留 `_r2_per_dim_mean` 的 `ss_tot > 1e-8` 分母保护），在 `eval_all_s65.json` 中落盘 `min_fit_input_std_delta_full` 与 `min_eval_target_std_mid_obj` 供表 2 脚注动态读取；同步已在 Stage 63 报告补全 `-3655.18 / -29242.44` 勘误披露 | [train_and_eval_s65.py](../../whatif/stage65/train_and_eval_s65.py)、[eval_all_s65.json](../../results/stage65/eval_all_s65.json)、[63-whatif-v9-official-4way.md](./63-whatif-v9-official-4way.md) | **已解决 (PASS)** |
| **#10** | Stage 62 历史交付缺口与不可移植 `file://` 链接 | 补全 Stage 62 诊断归档报告与配图，纳入全部 22 份 `results/stage62/*.json`；Stage 62 报告明确标注 `Track B` 仅覆盖 4 域，Stage 62 与 Stage 63 报告均明确标注 `v8.6 No-Delta` 仍含 `NeuralExo`；Stage 62–65 四份报告 `0` 条 `file:///` 链接且相对目标全部存在 | [62-v86-diagnostic-archive.md](./62-v86-diagnostic-archive.md)、[63-whatif-v9-official-4way.md](./63-whatif-v9-official-4way.md)、[64-block-cf-cappo-3protocols.md](./64-block-cf-cappo-3protocols.md) | **已解决 (PASS)** |
| **#11** | 正式被动动作效果 `R² > 50%` 性能目标（H1 与 H5） | **诚实状态（部分达标）**：正式 8 域测试集上 **`H1 Passive PosEff R² = +53.73%`**（**5/8 域超 50%，H1 宏平均达标**），`H1/H5 PosDisp` 分别为 `+68.37% / +58.60%`（两视界位移宏平均均超 50%）；但 **`H5 Passive PosEff R² = +36.89%`**（2/8 域超 50%）以及 CausalWorld 3 域（H1 `12.0%–23.8%`、H5 `4.3%–12.1%`）**尚未达到 `> 50%`** | [eval_all_s65.json](../../results/stage65/eval_all_s65.json)（`test.whatif_v92_main.summary`） | **部分达标（H1 达标，H5/CW3 未达标）** |
| **#12** | P3 原生控制任务零成功率局限（`PushT / CW-Pick / CW-Stack2`） | **诚实状态（显著提升但未完全关闭）**：`WhatIf-v9.2` P3 全 8 域官方成功率提升至 `SubAny 22.27% / Final 16.02%`（`FetchPushDense 68.8%`、`FetchSlideDense 28.1%`、`OGB-Single 71.9%`、`OGB-Double 3.1%`、`CW-Push 6.2%`），但 **`pusht`、`cw_picking`、`cw_stacking2` 在全 5 组方案下官方成功率仍为 `0.0%`**（主模型在 `cw_stacking2` 唯一取得正原生回报 `+2.39 / +2.84`） | [protocol3_official_cappo_whatif_v92_main.json](../../results/stage65/protocol3_official_cappo_whatif_v92_main.json)、[summary_stage65.json](../../results/stage65/summary_stage65.json) | **未完全解决（3 域仍 0%）** |

### 附加工程健壮性核验（独立于上述原始 12 项）
- **CUDA Graph 捕获健壮性与速度**：训练与稀疏推理全部启用 `autocast(..., cache_enabled=False)`（[whatif_v92_s65.py](../../whatif/stage65/whatif_v92_s65.py)、[fast_cuda_graph_v92_s65.py](../../whatif/stage65/fast_cuda_graph_v92_s65.py)），通过 10 轮循环 `empty_cache()` 压力测试，FP32 位姿最大误差 `2.38e-7`、`CEM-300×H5` 实测加速 **`7.04×`**、训练图损失差 **`0.0`**（[verification_stage65.json](../../results/stage65/verification_stage65.json) Gate 8 PASS）。
- **严格 RFC-8259 JSON 全量校验**：经严格 `parse_constant` 拒绝 `NaN/Infinity` 扫描，`results/stage62/*.json` **`22/22`** 与 `results/stage65/*.json` **`23/23`** 全部 PASS。

---

## 二、`WhatIf-v9.2` 三支柱洁净主线与核心方法改进（无任务特化技巧）

`WhatIf-v9.2` 严格延续 Stage 63 确立的洁净三支柱通用纯神经主线（**零 `delta_msg`、零开环 `NeuralExo`、零硬编码刚体公式、完整原生观测**，总参数量 `2,634,495`，仅为 13.56M `Fork-JEPA` 的 `19.4%`），针对 Stage 63 的三大根因瓶颈作出 5 项纯粹通用神经结构与训练优化：

1. **驱动末端肢体身份嵌入 `ee_link_emb`（严格掩码至 `EE` 节点，`OBJ` 恒为 `0`）**：Stage 63 在三指 TriFinger（`cw_*`）上受限于 3 个末端槽位对称不可区分，`PROPRIO <-> EE` 消息无法准确路由 9 个关节到对应手指。`WhatIf-v9.2` 为驱动末端槽位增加 16 维可学习肢体嵌入 `e_limb(i) * I(i in EE)`，严格置零所有被动节点，从而在 `1.19e-7` 精度下完整保留被动物体置换等变性与条件 SE(2) 等变性。
2. **仅作用于 `EE` 的 SE(2) 不变姿态桥 `pro_to_ee_con`**：在接触图中向驱动末端注入 `f_bridge([sg(pro_n), sg(dpro), e_limb, ||a_s||, e_dom]) * I(i in EE)`，使末端在接触阶段能够读取当前手指姿态/开合信息，同时在结构掩码上保持 **`PROPRIO -> OBJ == 0.0`**（2048/2048 实测与零化干预均严格为 `0.0`）。
3. **平衡接触容量与去偏置稀疏正则**：将主干隐宽与接触通道升至 `(width=256, con_dim=128, edge_dim=224, z_phys=24)`，降低过度收缩（`contact_dropout=0.03, wd_con=1e-3`），并将 Stage 63 中错误压制真实高接触率域（`pusht 56.3% / ogb_single 43.0% / ogb_double 22.2% / fetch_push 14.5%`）的 `relu(mean(ep_c) - 0.08)` 硬上限改为温和无偏 L1 稀疏项 `0.004 * mean(ep_c)`，把无监督接触边发现 `H1 AP` 从 Stage 63 的 `0.7429` 抬升至 **`0.7588`**（`AUROC` 从 `0.9255` 升至 **`0.9365`**）。
4. **跨块持久幅值门控拓扑切换消息 `switch_msg` + 连续跨块动作记忆 `a_prev`**：将 Stage 63 中每块清零且在双跳间震荡的 `switch_msg` 改为每子步更新一次、跨块持续维护的幅值门控更新（`whatif_v92_s65.py:301–309, 854–886`）：
   - `d_ep = (ep_c - prev_ep) * has_prev`（跨块连续演化的接触概率差分）
   - `m_tot(j->i) = base_msg(e_feat) + switch_msg_scale * |d_ep| * switch_msg([e_feat, ep_c, d_ep])`（`switch_msg` 末层权重采用小方差 `normal_(std=1e-3)` 初始化、偏置为零；稳态 `d_ep = 0` 时贡献精确为 `0`，仅在接触建立/脱离瞬间向消息向量注入瞬态拓扑切换项）
   - 同时以真实上一子步历史动作 `act_hist_node[:, 1, -1]` 初始化 `a_prev_s`，消除块边界动作差分跳变。
5. **零额外前向开销的多起点成对反事实损失 `L_tf_eff_dyn`**：在既有 1–3 块起点教师强制多步推演上追加分支成对反事实差分损失，显著强化 H5 长视界反事实精度（`H5 PosEff R²` 较 Stage 63 提升 **`+6.54pp`**）。

核心有向因果传播向量更新（每子步 `s`、每个有向接触边 `j -> i`，严格对应 `whatif_v92_s65.py:845–895`）：
- `z_kin, z_con, A_prior = Abduct(H_obs, H_pro, H_act)`（闭环物理/上下文溯因）
- `x_i^(kin) = x_i + dt_sub * [Self_EE/OBJ(x_i, a_i, z_i) + Sum_{j in Kin(i)} g_kin(j->i) * Msg_kin(j->i)]`（运动学分层，严格隔离 `OBJ`）
- `ep_c(j->i) = Gate_con(g_geom(j->i), z_con, A_prior) * M_con(j->i)`（有向动态接触拓扑，`PROPRIO -> OBJ = 0`）
- `dx_i^(con) = dt_sub * react_scale(i) * Sum_{j in Con(i)} ep_c(j->i) * Impulse_SE2(m_tot(j->i), g_geom(j->i))`（最终有向接触门 `ep_c(j->i)` 同时门控基础消息与幅值门控切换消息产生的局部冲量，并经体坐标系与 SE(2) 局部帧旋转回世界坐标系）

---

## 三、全 8 域世界模型四方评测、探针与结构审计结果

> 以下全部表格均由 [render_tables_and_plots_s65.py](../../whatif/stage65/render_tables_and_plots_s65.py) 直接从严格 RFC-8259 JSON 文件 [eval_all_s65.json](../../results/stage65/eval_all_s65.json) 与 [trained_weight_audit_s65.json](../../results/stage65/trained_weight_audit_s65.json) 自动生成，与 [tables_stage65.md](../../results/stage65/tables_stage65.md) 逐字一致，零手工抄数。

![Stage 65 World Model Main Results, Ablations, Probes and Causal Contact Discovery](./assets/65-whatif-v92-world-model.png)

### 表 1：Stage 65 全 8 域测试集世界模型主表（`2,048` 根，自动生成自 `eval_all_s65.json`）

| 模型 | 参数量 | H1 被动效果 RMSE / R² | H1 被动位移 RMSE / R² | H5 被动效果 RMSE / R² | H5 被动位移 RMSE / R² | H1 全部效果 R² | H5 全部效果 R² | H1 旋转/速度效果 R² | H1 本体效果 R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `WhatIf-v9.2` 主线 | 2.63M | 0.1539 / +53.73% | 0.1235 / +68.37% | 0.3691 / +36.89% | 0.2864 / +58.60% | +89.15% | +41.17% | +12.6% / +20.6% | +83.6% |
| `Ab: No-Switch` | 2.59M | 0.1556 / +51.80% | 0.1233 / +67.67% | 0.3723 / +35.34% | 0.2859 / +58.31% | +88.29% | +41.31% | +13.7% / +21.2% | +84.0% |
| `Ab: No-Graph` | 1.34M | 0.2559 / -0.25% | 0.2023 / +34.99% | 0.4901 / -0.36% | 0.4699 / +26.69% | +75.90% | +12.15% | -0.1% / -0.1% | +82.1% |
| `Fork-JEPA` (论文对齐) | 13.56M | 0.3144 / -93.25% | 0.4600 / -444.03% | 0.4967 / -3.86% | 0.6407 / -112.21% | +42.33% | +4.22% | -231.1% / -2.6% | +24.9% |
| `LeWM` (论文对齐) | 13.06M | 0.3856 / -240.60% | 0.4394 / -425.38% | 0.4978 / -5.36% | 0.6239 / -125.65% | +49.10% | +5.04% | -150.2% / -11.9% | +37.6% |
| `CF-JEPA` (Prospective) | 12.95M | 0.2503 / -19.07% | 0.2307 / +9.68% | 0.4997 / -6.30% | 0.4540 / +21.91% | +59.74% | +1.13% | -29.5% / -0.3% | +53.7% |
| `CF-JEPA` (Eq.6 Hindsight*) | 12.95M | 0.2503 / -19.07% | 0.2310 / +25.56% | 0.4956 / -4.30% | 0.4477 / +27.60% | +59.74% | +2.81% | -27.9% / -0.3% | +53.7% |

### 表 2：Fork-JEPA 附录 C.1 探针总表（仅拟合半集筛维 `sd_fit > 5e-3`，自动生成自 `eval_all_s65.json`）

| 模型 | H1 M-ID (Passive) | H5 M-ID (Passive) | H1 M-ID-Δ (Passive) | H5 M-ID-Δ (Passive) | H1 M-ID (FullObs) | H1 M-ID-Δ (FullObs) | H5 M-ID-Δ (FullObs*) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `WhatIf-v9.2` 主线 | +73.32% | -4974.32% | +43.36% | +36.57% | +44.44% | +42.51% | -453664.86% |
| `Ab: No-Switch` | +80.62% | -6063.57% | +42.55% | +34.12% | +46.65% | +51.36% | -369214.38% |
| `Ab: No-Graph` | +46.06% | -1030.86% | -1.08% | -2.73% | +32.62% | +46.50% | -892885.23% |
| `Fork-JEPA` (论文对齐) | +10.55% | -3089.19% | -2.71% | -8.48% | +24.64% | +14.22% | -4.23% |
| `LeWM` (论文对齐) | +45.11% | -2660.23% | -9.61% | -9.91% | +34.94% | +20.43% | -1.67% |
| `CF-JEPA` (Prospective) | +75.73% | -2214.56% | -25.35% | -3.64% | +61.69% | +22.66% | -2.93% |
| `CF-JEPA` (Eq.6 Hindsight*) | +67.08% | -59.38% | -25.35% | -2.21% | +58.49% | +22.66% | -2.80% |

> *注（严格仅拟合半集筛维 + 评分阶段 `ss_tot > 1e-8` 分母保护的近零方差披露，全部数值直接读自 `eval_all_s65.json`）：① H5 `FullObs M-ID-Δ` 在 `pusht` 上单域为 `-3629467.19%`，因块 2..5 动作共享导致 `dz_m_fit` 拟合输入最小通道标准差低至 `5.62e-05`（大于标准化下限 `1e-6`，而筛维后目标最小评估标准差为 `2.16e+00`），RidgeCV 输入标准化将该通道微小预测残差大幅放大；被动物体专项 `pusht` H5 `M-ID-Δ (Passive) = +56.32%` 不受影响。② H5 `M-ID (Passive)` 在全 6 个模型上均被 `cw_stacking2` 拉负（主模型单域 `-40176.47%`），因严格仅凭拟合半集 `sd_fit > 5e-3` 筛维后，评估半集最小目标标准差低至 `1.48e-03`（桌面方块近恒定 `z` 轴），触发小分母放大；其余 6 域（Fetch/OGB/PushT/CW-Pick）上 `WhatIf-v9.2` H5 `M-ID (Passive)` 达 `+75.2% ~ +99.5%`。*

### 表 3a：`WhatIf-v9.2` 主模型逐域 H1 / H5 完整指标（真值 RMS / 预测 RMS / RMSE / R²，单位 `cm`，PushT 为 `px`）

| 领域 | 视界 | 被动物体效果 (GT/Pred/RMSE/R²) | 被动物体位移 (GT/Pred/RMSE/R²) | 全部物体效果 (GT/Pred/RMSE/R²) | 全部物体位移 (GT/Pred/RMSE/R²) | 旋转/速度效果 R² | 机器人效果 R² | 仿真接触 AUROC / AP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `fetch_push` (cm) | H1 | 3.48/3.04/1.82/+72.7% | 5.80/5.26/1.96/+88.6% | 5.39/5.22/1.42/+93.1% | 6.15/5.85/1.62/+93.0% | +11.8% / +41.7% | +98.5% | 0.902 / 0.802 |
| `fetch_push` (cm) | H5 | 13.20/6.87/10.53/+36.2% | 14.14/10.60/8.18/+66.5% | 10.22/6.30/7.52/+45.8% | 22.38/21.32/5.92/+93.0% | +6.6% / -1.0% | +93.4% | 0.942 / 0.771 |
| `fetch_slide` (cm) | H1 | 2.18/2.17/1.33/+62.8% | 7.95/7.83/2.12/+92.9% | 5.08/5.08/1.10/+95.3% | 7.40/7.33/1.62/+95.2% | +21.1% / +42.6% | +98.6% | 0.943 / 0.676 |
| `fetch_slide` (cm) | H5 | 9.72/6.23/7.61/+38.6% | 21.19/18.83/8.19/+85.0% | 7.67/5.51/5.45/+49.4% | 22.82/21.74/5.89/+93.3% | +15.5% / +0.2% | +93.4% | 0.975 / 0.419 |
| `ogbench_single` (cm) | H1 | 4.21/3.91/1.49/+87.5% | 3.71/3.51/1.07/+91.6% | 4.55/4.41/1.11/+94.1% | 4.03/3.89/0.81/+95.9% | +6.2% / N/A | +99.0% | 0.975 / 0.975 |
| `ogbench_single` (cm) | H5 | 6.59/5.59/3.09/+77.7% | 9.78/9.48/2.16/+95.1% | 5.65/5.06/2.23/+84.4% | 11.10/10.83/1.64/+97.8% | +6.9% / N/A | +97.9% | 0.966 / 0.944 |
| `ogbench_double` (cm) | H1 | 3.01/2.73/1.10/+86.7% | 2.55/2.38/0.79/+90.3% | 3.69/3.61/0.95/+93.4% | 3.18/3.13/0.69/+95.2% | +3.4% / N/A | +98.8% | 0.989 / 0.970 |
| `ogbench_double` (cm) | H5 | 4.53/4.11/2.41/+71.5% | 6.90/6.61/1.75/+93.5% | 4.49/4.19/2.01/+80.0% | 9.65/9.52/1.53/+97.5% | +5.8% / N/A | +97.7% | 0.978 / 0.929 |
| `pusht` (px) | H1 | 42.02/37.06/24.96/+64.7% | 34.17/31.65/17.86/+72.6% | 76.93/70.59/21.08/+92.5% | 58.96/54.90/15.20/+93.3% | +44.4% / N/A | +97.4% | 0.896 / 0.953 |
| `pusht` (px) | H5 | 48.24/32.97/34.91/+47.3% | 46.92/37.55/25.48/+70.0% | 34.11/23.32/24.68/+47.5% | 65.71/62.69/18.15/+92.2% | +27.3% / N/A | -777737435.2% | 0.867 / 0.811 |
| `cw_pushing` (cm) | H1 | 1.32/0.60/1.24/+12.0% | 1.18/0.70/0.95/+35.0% | 7.00/6.10/3.21/+78.9% | 5.63/5.09/2.43/+81.4% | +7.2% / +4.1% | +79.5% | 0.901 / 0.519 |
| `cw_pushing` (cm) | H5 | 2.56/0.68/2.50/+4.3% | 2.12/0.85/1.93/+17.3% | 2.57/0.69/2.47/+7.4% | 6.00/5.59/2.14/+87.0% | +2.1% / -0.9% | +8.4% | 0.919 / 0.330 |
| `cw_picking` (cm) | H1 | 1.64/0.74/1.43/+23.8% | 1.36/0.80/1.06/+38.9% | 7.13/6.40/2.95/+82.9% | 5.87/5.45/2.28/+84.8% | +4.1% / +6.1% | +83.7% | 0.926 / 0.589 |
| `cw_picking` (cm) | H5 | 3.28/0.83/3.08/+12.1% | 2.59/1.03/2.28/+22.5% | 2.69/0.68/2.60/+6.8% | 6.90/6.56/2.35/+88.1% | +1.5% / -1.6% | +3.7% | 0.854 / 0.341 |
| `cw_stacking2` (cm) | H1 | 1.23/0.45/1.10/+19.6% | 1.06/0.56/0.84/+37.1% | 6.70/6.10/2.77/+82.9% | 5.38/5.03/2.14/+84.2% | +2.7% / +8.4% | +83.8% | 0.960 / 0.586 |
| `cw_stacking2` (cm) | H5 | 2.46/0.57/2.37/+7.5% | 1.88/0.70/1.69/+18.8% | 2.42/0.61/2.33/+8.0% | 5.71/5.45/2.10/+86.2% | +0.1% / +0.1% | +8.3% | 0.810 / 0.054 |

### 表 3b：全 8 域四方模型逐域对比（被动物体 `PosEff R²` / `PosDisp R²`，H1 & H5）

| 领域 | 视界 | `WhatIf-v9.2` 主线 | `Ab: No-Switch` | `Ab: No-Graph` | `Fork-JEPA` | `LeWM` | `CF-JEPA` (Prosp.) |
|---|---|---:|---:|---:|---:|---:|---:|
| `fetch_push` | H1 | +72.7% / +88.6% | +66.8% / +89.4% | -0.4% / +61.8% | +9.8% / +51.9% | +14.1% / +58.1% | +19.9% / +63.1% |
| `fetch_push` | H5 | +36.2% / +66.5% | +37.7% / +68.1% | -0.2% / +27.5% | +4.6% / +27.1% | +7.4% / +37.9% | +8.2% / +27.7% |
| `fetch_slide` | H1 | +62.8% / +92.9% | +62.4% / +93.5% | -0.3% / +88.4% | -175.1% / +49.6% | -188.6% / +59.6% | -221.9% / +64.4% |
| `fetch_slide` | H5 | +38.6% / +85.0% | +36.0% / +86.0% | -0.1% / +66.2% | -1.8% / +59.4% | -6.0% / +63.9% | -37.1% / +62.3% |
| `ogbench_single` | H1 | +87.5% / +91.6% | +86.5% / +90.8% | -0.4% / +34.8% | +5.9% / -142.4% | +25.1% / -22.3% | +24.8% / +43.7% |
| `ogbench_single` | H5 | +77.7% / +95.1% | +77.4% / +94.8% | -1.2% / +47.5% | -1.9% / +45.6% | +6.6% / +66.5% | +2.5% / +72.7% |
| `ogbench_double` | H1 | +86.7% / +90.3% | +88.6% / +91.3% | -0.4% / +31.2% | -53.5% / -1001.8% | -48.3% / -543.5% | +22.1% / +32.6% |
| `ogbench_double` | H5 | +71.5% / +93.5% | +70.2% / +93.1% | -0.5% / +34.0% | -9.7% / -87.2% | -11.5% / -38.1% | -12.1% / +48.8% |
| `pusht` | H1 | +64.7% / +72.6% | +67.6% / +74.5% | -0.0% / +15.2% | +21.5% / +32.8% | +16.0% / +29.2% | -1.5% / +10.6% |
| `pusht` | H5 | +47.3% / +70.0% | +52.2% / +72.8% | -0.6% / +21.0% | -5.6% / +29.4% | -3.3% / +36.0% | -11.4% / +32.4% |
| `cw_pushing` | H1 | +12.0% / +35.0% | +8.3% / +32.1% | -0.0% / +20.8% | -264.2% / -802.5% | -707.2% / -852.3% | +1.5% / -48.8% |
| `cw_pushing` | H5 | +4.3% / +17.3% | -3.0% / +14.9% | -0.0% / +6.3% | -4.5% / -303.9% | -7.4% / -294.5% | -0.3% / -24.8% |
| `cw_picking` | H1 | +23.8% / +38.9% | +15.1% / +34.0% | -0.3% / +15.6% | -71.5% / -159.7% | -450.1% / -643.9% | +3.0% / -54.7% |
| `cw_picking` | H5 | +12.1% / +22.5% | +3.4% / +17.0% | -0.2% / +6.0% | -2.3% / -59.0% | -9.3% / -255.7% | -0.3% / -22.9% |
| `cw_stacking2` | H1 | +19.6% / +37.1% | +19.2% / +35.8% | -0.1% / +12.1% | -218.9% / -1580.2% | -585.8% / -1487.8% | -0.6% / -33.5% |
| `cw_stacking2` | H5 | +7.5% / +18.8% | +8.8% / +19.9% | -0.0% / +5.0% | -9.8% / -609.2% | -19.3% / -621.1% | +0.1% / -20.9% |

### 最终权重结构审计与反捷径证据（[trained_weight_audit_s65.json](../../results/stage65/trained_weight_audit_s65.json)）
- **同初态同批次对齐**：`WhatIf-v9.2` 与 `Ab: No-Switch`（`162/162` 共享张量）和 `Ab: No-Graph`（`98/98` 共享张量）初始权重 `0` 错配，3 者 `batch_sha256` 与 `tf_sha256` 逐位一致，`0` 遗留 `delta_msg` / `neural_exo` 键。
- **2048/2048 有向因果零化干预**：将训练后主模型的接触边门控强制置零后，`H1 Passive PosEff R²` 从 **`+53.73%`** 归零至 **`-0.25%`**，`H5` 从 **`+36.89%`** 归零至 **`-0.36%`**，全 18 维被动物体反事实分支最大绝对差精确为 **`0.0`**。
- **本体通道有向因果通路证明**：在全 7 个含本体关节域上扰动槽位 6 `PROPRIO`，`ep_pro_to_obj_max = 0.0`（零直连捷径），信号经 `PROPRIO -> EE`（均概率 `0.908–0.969`）再经 `EE -> OBJ` 影响物体，验证完整原生观测已被结构化路由而非旁路记忆。
- **条件 SE(2) 等变诊断（受限诊断范围）**：按 `trained_weight_audit_s65.json:323–326` 诊断协议（每域 16 个测试根、零动作输入、指定运动学头清零、25 子步滚动），训练后主模型全 8 域最大物体位置误差为 `7.50e-5`、旋转 Rot6 误差 `4.33e-3`（主要来自 PushT 2D 角度表示）、接触门控误差 `2.88e-5`。

---

## 四、三套控制协议全量结果与 Stage 65 原版 CEM 直接对照

![Stage 65 3-Protocol Control Evaluation and Vanilla CEM Alignment](./assets/65-block-cf-cappo-3protocols.png)

### 表 4：Protocol 1（25 步短视界子目标到达率，50 原生步预算，8 路隔离 + 严格边界处理）

| 模型（评分空间） | 8 域早停到达率 | 最佳距离缩减 | 均用原生步 | 短块(<5) | 均耗 (ms/blk) | `FetchPush` | `FetchSlide` | `OGB-Single` | `OGB-Double` | `PushT` | `CW-Push` | `CW-Pick` | `CW-Stack2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WhatIf-v9.2 (物理实体图) | 58.20% | +67.0% | 32.1 | 0 | 1472.9 | 40.6% | 71.9% | 96.9% | 87.5% | 50.0% | 53.1% | 37.5% | 28.1% |
| LeWM (原生潜空间 L2) | 19.53% | +35.9% | 43.5 | 1 | 256.7 | 6.2% | 56.2% | 43.8% | 9.4% | 9.4% | 15.6% | 12.5% | 3.1% |
| Fork-JEPA (原生潜空间 L2) | 19.92% | +36.8% | 43.1 | 1 | 238.6 | 12.5% | 56.2% | 25.0% | 15.6% | 18.8% | 15.6% | 15.6% | 0.0% |
| CF-JEPA Prosp. (标准化状态) | 23.05% | +40.3% | 42.5 | 0 | 89.5 | 9.4% | 59.4% | 28.1% | 34.4% | 18.8% | 21.9% | 9.4% | 3.1% |
| LeWM (物理读出解码) | 17.19% | +35.9% | 44.0 | 1 | 271.2 | 3.1% | 56.2% | 25.0% | 9.4% | 6.2% | 18.8% | 18.8% | 0.0% |
| Fork-JEPA (物理读出解码) | 14.84% | +33.4% | 44.2 | 1 | 248.2 | 6.2% | 53.1% | 9.4% | 9.4% | 15.6% | 12.5% | 9.4% | 3.1% |

#### 表 4b：Stage 65 上游原版 Vanilla CEM（`stable-worldmodel@21446f1e` / `le-wm@8edfeb33` 白噪声/无加权/纯终端 L2）四方对照

- 算法逐项数值一致性误差（同随机流、`clamp_eval=False`、逐次重设种，`I=10` 与 `I=30`）：`0.0e+00`；实测四方对照为 `16` 幕/域（8 域 = `128` 幕）、模型/环境输入边界执行 `[-1, 1]` 裁剪（`clamp_eval=True`）。

| 模型（Vanilla Upstream CEM） | 8 域早停到达率 | 最佳距离缩减 | 均用原生步 | 均耗 (ms/blk) |
|---|---:|---:|---:|---:|
| `whatif_v92_main` | 32.03% | +49.4% | 39.1 | 1610.5 |
| `fork_jepa_s65` | 9.38% | +27.3% | 46.8 | 238.4 |
| `lewm_s65` | 14.06% | +29.7% | 44.8 | 237.5 |
| `cf_jepa_s65_prospective` | 12.50% | +27.0% | 45.7 | 91.1 |

### 表 5：Protocol 2（CF-JEPA 单步 / 同事件倒带 3 次累计重试 / 3 步重规划，384 事件，RMS `< 0.2`）

| 模型 | One-Shot (`<0.2`) | One-Shot (物理) | Retry 1 (`<0.2`) | Retry 1 (物理) | Retry 2 (`<0.2`) | Retry 3 (累计 `<0.2`) | Replan-3 (`<0.2`) | Replan-3 (物理) | 短块(1S/Rt) | 提前/末步终止(Rep3) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WhatIf-v9.2 (纯前瞻) | 54.95% | 53.12% | 54.69% | 54.69% | 61.98% | 64.58% | 41.15% | 36.20% | 0/0 | 1/1 |
| CF-JEPA (Eq.6 Hindsight*) | 38.54% | 39.06% | 38.80% | 39.32% | 46.61% | 51.82% | 25.00% | 21.88% | 1/1 | 0/1 |
| CF-JEPA (Prospective) | 38.54% | 36.72% | 38.80% | 39.32% | 46.35% | 49.74% | 25.00% | 21.88% | 0/0 | 0/1 |
| LeWM (解码物理) | 39.32% | 35.16% | 37.24% | 35.68% | 45.05% | 48.96% | 23.96% | 18.23% | 0/0 | 1/1 |
| Fork-JEPA (解码物理) | 33.85% | 33.59% | 33.33% | 33.85% | 42.19% | 45.31% | 21.88% | 16.41% | 0/0 | 3/1 |

### 表 6a：Protocol 3（官方原生任务 `Block-CF-CAPPO`，混合历史长度修复，全 5 组同版本重测）

| 控制方案 | Pure `SubAny` | Pure `Final` | Pure 均耗 (ms/blk) | `+CF-MPPI` `SubAny` | `+CF-MPPI` `Final` | MPPI 均耗 (ms/blk) |
|---|---:|---:|---:|---:|---:|---:|
| Block-CF-CAPPO + WhatIf-v9.2 | 10.16% | 7.42% | 20.7 | 22.27% | 16.02% | 498.0 |
| Block-CF-CAPPO + Fork-JEPA | 1.17% | 0.78% | 3.1 | 0.78% | 0.78% | 101.3 |
| Block-CF-CAPPO + LeWM | 1.17% | 0.39% | 12.2 | 1.17% | 0.78% | 173.9 |
| Block-CF-CAPPO + CF-JEPA | 1.56% | 0.78% | 4.4 | 1.56% | 0.78% | 82.7 |
| SAC+HER (无模型基线) | 3.12% | 0.00% | 12.9 | *N/A (无模型)* | *N/A (无模型)* | *N/A* |

### 表 6b：Protocol 3 逐域官方成功率（`SubAny / Final`）与原生回报（分域独立报告，不跨量纲求均）

| 领域 | `WhatIf-v9.2` Pure | `WhatIf-v9.2` MPPI | `SAC+HER` Pure | `Fork-JEPA` Pure ; MPPI | `LeWM` Pure ; MPPI | `CF-JEPA` Pure ; MPPI |
|---|---:|---:|---:|---:|---:|---:|
| `fetch_push` | 25.0/12.5% (-8.24) | 68.8/50.0% (-5.81) | 9.4/0.0% (-11.21) | 6.2/6.2% (-9.08) ; 6.2/6.2% (-8.85) | 6.2/3.1% (-8.89) ; 6.2/6.2% (-8.89) | 6.2/6.2% (-8.95) ; 6.2/6.2% (-8.85) |
| `fetch_slide` | 9.4/0.0% (-25.04) | 28.1/3.1% (-16.89) | 3.1/0.0% (-24.86) | 3.1/0.0% (-26.26) ; 0.0/0.0% (-24.81) | 3.1/0.0% (-24.34) ; 3.1/0.0% (-23.78) | 0.0/0.0% (-24.03) ; 0.0/0.0% (-24.38) |
| `ogbench_single` | 46.9/46.9% (+0.47) | 71.9/71.9% (+0.72) | 0.0/0.0% (+0.00) | 0.0/0.0% (+0.00) ; 0.0/0.0% (+0.00) | 0.0/0.0% (+0.00) ; 0.0/0.0% (+0.00) | 0.0/0.0% (+0.00) ; 0.0/0.0% (+0.00) |
| `ogbench_double` | 0.0/0.0% (+0.00) | 3.1/3.1% (+0.03) | 0.0/0.0% (+0.00) | 0.0/0.0% (+0.00) ; 0.0/0.0% (+0.00) | 0.0/0.0% (+0.00) ; 0.0/0.0% (+0.00) | 0.0/0.0% (+0.00) ; 0.0/0.0% (+0.00) |
| `pusht` | 0.0/0.0% (+11.68) | 0.0/0.0% (+2.69) | 0.0/0.0% (+4.13) | 0.0/0.0% (+10.67) ; 0.0/0.0% (+9.61) | 0.0/0.0% (+14.46) ; 0.0/0.0% (+8.15) | 0.0/0.0% (+3.63) ; 0.0/0.0% (+0.96) |
| `cw_pushing` | 0.0/0.0% (+2.41) | 6.2/0.0% (+0.26) | 12.5/0.0% (+0.30) | 0.0/0.0% (-5.91) ; 0.0/0.0% (-6.10) | 0.0/0.0% (+3.92) ; 0.0/0.0% (-0.94) | 6.2/0.0% (+0.76) ; 6.2/0.0% (+2.16) |
| `cw_picking` | 0.0/0.0% (+2.38) | 0.0/0.0% (-0.17) | 0.0/0.0% (-4.13) | 0.0/0.0% (+1.73) ; 0.0/0.0% (-0.51) | 0.0/0.0% (-3.27) ; 0.0/0.0% (-5.96) | 0.0/0.0% (-1.54) ; 0.0/0.0% (-3.93) |
| `cw_stacking2` | 0.0/0.0% (+2.39) | 0.0/0.0% (+2.84) | 0.0/0.0% (-2.36) | 0.0/0.0% (-2.30) ; 0.0/0.0% (-1.57) | 0.0/0.0% (-2.42) ; 0.0/0.0% (-5.73) | 0.0/0.0% (-8.18) ; 0.0/0.0% (-6.02) |

---

## 五、关键科学洞察：为什么 `WhatIf-v9.2` 在预测与控制上双线跃升？

1. **接触切换动态拓扑（`switch_msg`）在三指多体与长视界中有效发挥作用**：Stage 63 中 `switch_msg` 因无幅值门控与跨块清零导致在部分域引入噪声。Stage 65 改为跨块持久 `|d_ep| * switch_msg(...)` 并受最终接触门 `ep_c` 约束后，在完全相同初态与随机流下，主模型在 `cw_picking`（H1 `+23.8%` vs `+15.1%`，按原值计 **`+8.8pp`**；H5 `+12.1%` vs `+3.4%`，按原值计 **`+8.6pp`**）、`cw_pushing`（H1 `+12.0%` vs `+8.3%`；H5 `+4.3%` vs `-3.0%`）与 `fetch_push`（H1 `+72.7%` vs `+66.8%`）均取得净增益，8 域全部 4 项主要被动位置指标及 `M-ID-Δ (Passive)` 均优于 `Ab: No-Switch`。
2. **因果物理图直接决定规划与策略上限**：在 `FetchPushDense-v4`、`FetchSlideDense-v4`、`OGBench-Single/Double` 上，`WhatIf-v9.2` 被动物体 `H1 PosEff R²` 达 `+62.8% ~ +87.5%`，直接转化为 Protocol 1 的 `40.6% ~ 96.9%` 与 Protocol 3 官方原生任务 `FetchPushDense 68.8%`、`FetchSlideDense 28.1%`、`OGB-Single 71.9%`。反观 `Fork-JEPA / LeWM / CF-JEPA`，因缺乏显式实体与稀疏接触图，被动物体动作效应 `R²` 普遍为负，导致 `H=3` `CF-MPPI` 无法带来有效提升（`0.78%–1.56%`）。
3. **世界模型优势在原版白噪声 CEM 下依然显著保持**：在表 4b 的每域 16 幕原版白噪声 CEM 对照中，`WhatIf-v9.2` 仍以 `32.03%` 大幅领先三方基线（`9.38%–14.06%`，`2.28×–3.42×`）；叠加适配彩色噪声块 CEM 后（每域 32 幕），四方模型均受益，其中高保真因果模型增幅最大（`32.03% -> 58.20%`）。

---

## 六、透明边界披露与尚未完全解决的局限

为保证严格学术诚信，本报告明确列明以下协议边界、训练预算差异与仍存局限：
1. **训练步数与参数量边界**：`WhatIf-v9.2` 及其 2 个结构消融模型训练 **5,000 步**（`1.34M–2.63M` 参数），三方论文对齐状态复现基线（`Fork-JEPA / LeWM / CF-JEPA`）沿用 Stage 63 设定训练 **3,000 步**（`12.95M–13.56M` 参数，均在验证集已单调收敛，且无图像编码器 / ViT-Tiny）；两者训练步数与参数规模不同，本阶段公平比较严格限定在“相同全 8 域完整状态观测 + 相同 8,192 根隔离三分支数据 + 相同控制评测清单”，不能宣称复现原论文视觉大模型分数。
2. **轨迹数据来源边界**：`pusht` 来自官方人类示范 `pusht_cchi_v7_replay.zarr`；`ogbench_single/double` 来自官方 `cube-{single,double}-play-v0(-val).npz`；`fetch_push/slide` 与 `cw_pushing/picking/stacking2` 在无上游官方轨迹文件时使用互不重叠随机种子上的含噪脚本策略采集，不属于人类专家示范。
3. **`pusht_train.pt` 全量 195 幕逐幕首帧审计与单幕 `ep 50` 披露**：经 [dataset_audit_s65.json](../../results/stage65/dataset_audit_s65.json) `pusht_per_episode_frame1_audit` 全量 195 幕逐幕记录实测，`179/180` 训练幕及全部 `7/7` 验证幕、`8/8` 测试幕第 1 帧误差均 `<= 3.0518e-5 px`（float32 1 ULP，最大 `3.0517578125e-5 px`），全 195 幕 `max_agent_frame1_err_px <= 1.53e-5 px`；唯独训练幕 `ep 50` 在首帧存在 `9.4030 px` 方块偏移而 `agent_frame1_err_px = 0.0`（与其它 179 幕零残留明显不同，表明并非跨幕 agent 速度残留；因未在审计中直接保存上游原始 Pymunk 版本穿透深度，此处仅如实记录该单幕实测差异，不作无直接证据的归因）。
4. **Protocol 1 原版 CEM vs 适配 CEM 协议差异**：表 4b 数学一致性测试（`parity_diff = 0.0`）使用 `clamp_eval=False`；无论数学一致性测试还是实际四方原版/适配 CEM 评测，每次重规划步均按确定性种子重新设种（`seed = 65200 + ep_id * 100 + bi`，区别于上游跨重规划步持续共享的单一 RNG 流）；实际四方原版 CEM 对照在模型/环境输入边界执行 `[-1, 1]` 裁剪（`clamp_eval=True`）、每域 `16` 幕（对比表 4 适配版每域 `32` 幕），且 WhatIf 使用物理实体图评分、JEPA 使用原生潜空间 L2 评分（表 4 同时报告 JEPA 物理读出解码版供参照）。
5. **Protocol 3 环境名、时界与代理奖励边界**：Fetch 环境在 `official_envs_s59.py:75–76` 中为 `FetchPushDense-v4` 与 `FetchSlideDense-v4`；`ogbench_double` Protocol 3 评测采用 `80 × 5 = 400` 原生步（官方默认 `max_episode_steps = 500`），其余 7 域与官方时界一致。`Block-CF-CAPPO` 的在线环境交互与全部最终测试严格执行官方原生环境、官方逐子步奖励与官方成功判定 API；而 `official_block_reward_and_done_s62_torch` 块末物理代理回报用于离线重标记、世界模型反事实想象策略训练以及 `H=3` `CF-MPPI` 内部规划评分（`block_cf_cappo_s65.py:108–110, 359, 530`）。
6. **探针评估分母保护说明**：`compute_mid_probes_s65` 已改为严格仅拟合半集筛维（`sd_y_fit > 5e-3`，零评估半集窥探），其底层调用的 Stage 63 `_r2_per_dim_mean`（`whatif/stage63/train_and_eval_s63.py:366–375`）仍在评分阶段保留 `ss_tot > 1e-8` 的零方差分母防除零保护。
7. **仍未达标的真实短板（原始审计项 #11 与 #12）**：
   - `H5 Passive PosEff R² = +36.89%`（`2/8` 域超 `50%`）与 `CausalWorld` 3 域（H1 `12.0%–23.8%`、H5 `4.3%–12.1%`）仍未达到 `> 50%` 目标。
   - Protocol 3 官方完整任务在 128 幕在线预算下，`pusht`、`cw_picking`、`cw_stacking2` 全 5 组方案官方成功率仍为 `0.0%`（尽管 `WhatIf-v9.2` 在 `cw_stacking2` 唯一取得正回报 `+2.39 / +2.84`，且在 `pusht` 纯策略取得 `+11.68` 回报）；且在 `pusht` 与 `cw_picking` 上短期 `H=3` `MPPI` 反而低于 `Pure Policy` 回报（`+2.69` vs `+11.68`），显示长程非贪心任务仍需结合更长视界价值引导。
   - `WhatIf-v9.2` 在 `P=300, H=5` 下经 CUDA Graph 加速 `7.04×` 后仍需 `~1.47 s/blk`（25 子步 × 2 跳有向图推理），高于单层 Transformer 基线（`~0.24 s/blk`）。

---

## 七、可复核交付物索引

- **源码（Stage 65 全套）**：[whatif_v92_s65.py](../../whatif/stage65/whatif_v92_s65.py)、[fast_cuda_graph_v92_s65.py](../../whatif/stage65/fast_cuda_graph_v92_s65.py)、[baselines_s65.py](../../whatif/stage65/baselines_s65.py)、[collect_official_s65.py](../../whatif/stage65/collect_official_s65.py)、[collect_eval_manifests_s65.py](../../whatif/stage65/collect_eval_manifests_s65.py)、[verify_stage65.py](../../whatif/stage65/verify_stage65.py)、[train_and_eval_s65.py](../../whatif/stage65/train_and_eval_s65.py)、[eval_3protocols_s65.py](../../whatif/stage65/eval_3protocols_s65.py)、[block_cf_cappo_s65.py](../../whatif/stage65/block_cf_cappo_s65.py)、[render_tables_and_plots_s65.py](../../whatif/stage65/render_tables_and_plots_s65.py)。
- **核心严格 RFC-8259 结果与审计 JSON（23/23 通过）**：[summary_stage65.json](../../results/stage65/summary_stage65.json)、[eval_all_s65.json](../../results/stage65/eval_all_s65.json)、[trained_weight_audit_s65.json](../../results/stage65/trained_weight_audit_s65.json)、[verification_stage65.json](../../results/stage65/verification_stage65.json)、[dataset_audit_s65.json](../../results/stage65/dataset_audit_s65.json)、[manifest_replay_audit_s65.json](../../results/stage65/manifest_replay_audit_s65.json)、[cem_alignment_s65.json](../../results/stage65/cem_alignment_s65.json)、[tables_stage65.md](../../results/stage65/tables_stage65.md)。
- **配套历史归档**：[Stage 62 诊断归档报告](./62-v86-diagnostic-archive.md)（含 [62-v86-diagnostic-archive.png](./assets/62-v86-diagnostic-archive.png) 与 `results/stage62/*.json` 22/22 校验）。
- **独立服务器只读 Codex 审计与复审记录**：初审 [codex_supervisor_s65_feedback.md](../../results/stage65/codex_supervisor_s65_feedback.md)、一轮复审 [codex_supervisor_s65_recheck.md](../../results/stage65/codex_supervisor_s65_recheck.md)、终审验收 [codex_supervisor_s65_final_pass.md](../../results/stage65/codex_supervisor_s65_final_pass.md)。
