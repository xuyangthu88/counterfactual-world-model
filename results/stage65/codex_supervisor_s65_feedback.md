# Stage 65 独立只读审计报告

**总体判定：FAIL，暂不建议按“12 项全部闭环”推送。**

按原始 `background_audit_20261216_011604_report.json` 第 1 行 `unresolved` 数组的实际顺序审计，结果为 **4 PASS、7 PARTIAL、1 FAIL**。

Stage 65 的多项核心实现确实得到修复，JSON 与自动生成表格整体一致，但仍存在执行边界缺陷、历史数字错误及验收结论失实。

以下 `R62–R65` 分别指指定的四份阶段报告，源码和结果文件默认位于对应阶段目录。

## 一、原始 12 项逐项判定

| # | 原始审计事项 | 判定 | 核验依据 |
|---|---|---|---|
| 1 | 探针拟合与规划轨迹重叠 | **PASS** | `collect_official_s65.py:55–67` 重新划分 PushT、OGB 原始轨迹。`collect_eval_manifests_s65.py:616–652` 检查八路交集。`manifest_replay_audit_s65.json:3–121` 八域 `nonzero_overlaps={}`，全部互斥。逐例来源 ID 范围亦符合新划分。 |
| 2 | 混合 `hist_valid` 基线错误 | **PASS** | `baselines_s65.py:46–66,144–166` 按有效长度分组回填。`block_cf_cappo_s65.py:256–274` 实际调用修复路径。`verification_stage65.json:54–58` 最大差分别为 `3.5763e-7`、`2.3842e-7`。五组 P3 JSON 均已存在。 |
| 3 | 环境终止、截断及实际执行长度 | **PARTIAL** | `eval_3protocols_s65.py:355–374,571–575` 已修复主要执行循环。但 `525–527,548–550` 仍丢弃终止标志，且恢复、目标生成与回放路径仍存在越界风险，详见下文。 |
| 4 | PushT 跨轨迹速度残留 | **PARTIAL** | `collect_official_s65.py:93–103` 确认逐幕 reset，数据已重新采集。`dataset_audit_s65.json:3–46` 仍记录训练集 `1/180` 幕超过 `0.25 px`，最大 `9.402954 px`。R65:22,210 所称其余 179 幕均 `≤2e-5`、异常为 ep50 穿模，现有 JSON 未提供逐幕证据。 |
| 5 | 全量清单重放核验 | **PASS** | `collect_eval_manifests_s65.py:63–99` 已加入 `mj_resetData` 和目标锁定。`manifest_replay_audit_s65.json:122–365,366,5504` 及逐例检查确认 P1 256 例、P2 384 例，已记录的各项误差均为零，全部 256 组五块及 384 组三块执行长度均为 5。 |
| 6 | P1 来源、CEM 对齐及原生指标 | **PARTIAL** | `eval_3protocols_s65.py:197–237,390–405,639–689` 已实现共享求解器与原生指标。`cem_alignment_s65.json:3–11` 两种迭代次数误差均为零。但实际评测与对照的裁剪、随机流、样本量及评分口径存在区别，R65:7,202 的“100% 原版”“完全解耦”表述过强。 |
| 7 | 消融共享初始化不一致 | **PASS** | `whatif_v92_s65.py:1387–1408` 同名同形张量复制并断言。`trained_weight_audit_s65.json:2–19` 显示 `162/162`、`98/98` 共享张量零错配，批次及教师强制哈希均一致。 |
| 8 | 历史基线、消融与探针误报 | **PARTIAL** | R63:103–107 的 Fork、LeWM、CF 前瞻及事后版、No-Graph 数字与 `eval_all_s63.json:10865–10910,12198–12231,13243–13276,14288–14321` 相符。Stage 65 已自动生成新表，但 R65:4,25,40,45 又引入错误的历史参照值。 |
| 9 | 完整逐域指标及探针披露 | **PARTIAL** | `train_and_eval_s65.py:83–99` 已改为拟合半集筛维。`tables_stage65.md:13–46` 已补充主要指标和异常值。但 R63 仍未披露 `eval_all_s63.json:16378,16521` 的 `−3655.18 / −29242.44`。Stage 65 的近零方差解释也存在证据缺口。 |
| 10 | Stage 62 历史交付 | **PARTIAL** | 本地 22 份 JSON、报告及配图均存在。R62:3,11,48–49 已明确 Track B 仅四域及 No-Delta 仍含 Exo，`trained_weight_audit_s62.json:10–11` 支持该结论。但 R63:10,17 仍将其称为洁净基座。受只读工具限制，无法验证 Git 纳入状态。 |
| 11 | 正式被动效果 R² 达标 | **PARTIAL** | `eval_all_s65.json:8190,8235` 为 **H1 0.537254、H5 0.368915**。超过 0.50 的域分别为 **5/8、2/8**。H1 宏平均达标，H5 仍未达标，R65:4 的“主指标全面达标”不成立。 |
| 12 | P3 原生控制性能受限 | **FAIL** | `tables_stage65.md:120,122–123` 和五组 P3 JSON 均确认 PushT、CW-Picking、CW-Stacking2 的 Pure/MPPI 成功率仍全部为零。R65:215 已诚实披露，但原始问题仍然存在。 |

## 二、推送前必须修正的具体缺陷

### 1. 执行边界尚未完整修复

- `collect_eval_manifests_s65.py:79–81` 丢弃 OGB 预热及历史恢复的终止状态和执行长度。
- 同文件 `385–389,457–461,528–532` 连续执行三块后才检查终止。`295–299,579–583` 回放遇终止只设置标记，未立即退出。
- `eval_3protocols_s65.py:525–527,548–558` 丢弃 One-Shot、Retry 的 `term/trunc`，短块仍可能作为完整历史动作参与后续事后推断。
- `protocol2_cf_rewind_cf_jepa_s65_eq6_hindsight.json:71–74,92` 实际存在一次 Retry 短块、一次 One-Shot 短块。OGB-Single 的 Replan 平均恰为完整 `15.0` 步，却记录一次“提前终止”。`eval_3protocols_s65.py:573–575` 将最后一步发生的终止也计入提前终止。

因此，R65:21 所称“处处捕获”“遇终止立即停步”与源码不符。

### 2. 报告中存在明确数值错误

基于原始 JSON 未舍入值计算。

| R65 位置 | 报告写法 | 正确值 |
|---|---:|---:|
| L4、25，Stage 63 H1 PosEff | 46.15% | **49.70%** |
| L4，H1 PosEff 提升 | +7.58pp | **+4.02pp** |
| L4、45，H5 PosEff 提升 | +8.17pp | **+6.54pp** |
| L4，H5 PosDisp 提升 | +6.02pp | **+3.93pp** |
| L40，Stage 63 H1 Edge AP | 0.671 | **0.7429** |
| L7，P1 提升 | +3.90pp | **+3.91pp** |
| L9，MPPI SubAny 提升 | +5.86pp | **+5.078125pp** |
| L9，MPPI Final 提升 | +4.69pp | **+3.125pp** |
| L9，OGB-Double 首次破零 | 3.1% | Stage 64 已为 **6.25%** |

证据来自 `eval_all_s63.json:8190,8225,8235,8244`、`eval_all_s65.json:8190,8235,8244`、`summary_stage64.json:98,225–226`、`summary_stage65.json:688,850–851`，以及 `protocol3_official_cappo_whatif_v9_main.json:101–104`。

R65:7 的 `2.52×` 和 `3.41×` 按原始成功率计算亦应分别为 **2.53×、3.42×**。

### 3. 方法和公平性声明存在错误

- **训练预算不同。** `eval_all_s65.json:18536–18579` 显示主模型及消融训练 5,000 步，三方基线训练 3,000 步。R65:4 的“同预算”缺乏依据。
- **消融并非全面单调。** R65:65–66,77–78 中主模型 H1 Passive M-ID 为 `73.32%`，No-Switch 为 `80.62%`，H1 FullObs M-ID-Δ 分别为 `42.51% / 51.36%`。与 L5 的“探针全线胜出”冲突。
- **Switch 初始化描述错误。** R65:43 声称零初始化，`whatif_v92_s65.py:301–309` 实际采用 `normal_(std=1e-3)`，仅偏置为零。L51 的公式也遗漏了最终接触门对切换消息的门控，见源码 `854–886`。
- **CEM 对照范围被夸大。** 数值一致性检查使用 `clamp_eval=False`，实际评测使用 `True`，见 `eval_3protocols_s65.py:319,658`。原版对照每域 16 幕，适配版每域 32 幕。`whatif/stage59/verify_stage59.py:65–69` 还明确说明参考实现采用逐次重新设种。
- **P3 环境及奖励名称不准确。** R65:9 的 Fetch 实际为 `FetchPushDense-v4 / FetchSlideDense-v4`，见 `official_envs_s59.py:75–76`。R65:211 所称仅 H3 想象使用代理奖励，也与 `block_cf_cappo_s65.py:108–110,359,530` 的离线及训练调用冲突。

### 4. 审计证据及报告边界

- `render_tables_and_plots_s65.py:116–120` 直接写入 PushT `8.87e-5 / 8.13e-5 px` 等解释性数值，源 JSON 未保存对应的拟合输入标准差。`eval_all_s65.json:16554–16562` 记录的是筛维后的目标统计。应区分输入标准化与目标方差。
- `train_and_eval_s65.py:99` 调用的 Stage 63 `_r2_per_dim_mean` 仍在评分阶段通过 `ss_tot > 1e-8` 排除退化维度，见 `whatif/stage63/train_and_eval_s63.py:366–375`。拟合筛维已修复，报告应准确说明评分分母保护。
- R65:133 的训练后 SE(2) 诊断应保留 `trained_weight_audit_s65.json:323–326` 所载的每域 16 根、零动作及部分运动学头清零条件。
- R65:225 链接的 `codex_supervisor_s65_feedback.md:3–38` 内容仍为 **BLOCKED、0/12 已核验**，不能作为通过终审的证明。

## 三、独立通过的交付检查

| 检查项 | 结果 |
|---|---|
| Stage 65 严格 JSON | **PASS，23/23** |
| Stage 62 严格 JSON | **PASS，22/22** |
| `NaN`、`Infinity` 全量扫描 | **PASS，零匹配** |
| 源 JSON 与 `summary_stage65.json` | **PASS，世界模型、探针、P1/P2/P3、CEM 汇总字段一致** |
| 自动表与 R65 结果表 | **PASS，92 行逐字一致** |
| R62–R65 `file:///` 链接 | **PASS，零残留，引用的本地目标均存在** |
| 三支柱架构 | **PASS** |
| CUDA Graph 捕获缓存禁用 | **PASS** |

JSON 使用 `rg` 进行整文件递归语法匹配及非法常量扫描。架构证据见 `whatif_v92_s65.py:538–561,716–726,842–862` 和 `trained_weight_audit_s65.json:17–28`，未发现 `delta_msg` 或 NeuralExo 实现。训练与推理捕获均设置 `cache_enabled=False`，见 `whatif_v92_s65.py:1338,1356`、`fast_cuda_graph_v92_s65.py:411,418`。`verification_stage65.json:59–69` 记录推理加速 `7.0412×`、缓存压力检查通过及训练损失差 `0.0`。

## 四、最终裁决

**FAIL — 存在必须在推送前修正的代码和报告缺陷。**

最关键的是 R65:19–30 的验收清单改变了原始问题定义，将原第 11、12 项性能问题替换成 CUDA Graph 和 JSON 检查。两项工程检查确实通过，但原始 H5 性能目标及三个原生控制域零成功率仍未解决。

应恢复原始 12 项映射，修正终止处理、错误数字和超出证据范围的声明，保留未达标事项的真实状态。

本次全程只读，未修改文件、未运行实验、未读取 `.pt` 内容、未检查 Git 索引。权重相关结论依据源码及已保存审计 JSON。