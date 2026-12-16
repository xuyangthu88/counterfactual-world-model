# Stage 64 独立监督复审

**总体判定：NEEDS_FIX**

四项核心代码修复均已落实到评测路径。全部 JSON、报告表格、提升倍率及绘图结果通过核查，但仍存在确定性声明过强、奖励验证数据误引及文档字符串残留错误。

全程严格只读，未修改文件，未运行训练或评测。

## 1. 四项代码缺陷修复

| 核查项 | 判定 | 复核结果 |
|---|---|---|
| (a) OGBench 评测恢复 | PASS | 已同步恢复 `_cur_goal_ob` 与 `_last_goal`，P1、P2 各评测路径均传入冻结目标 |
| (b) Fetch TimeLimit | PASS | 预热后遍历包装器重置 `_elapsed_steps = 0`，并清零 `step_count` |
| (c) CW 末端槽位 | PASS | 已调用 `_domain_obj_ee_slots`，三个域分别为 `[1,2,3]`、`[1,2,3]`、`[2,3,4]` |
| (d) 离线滑动历史 | PASS | 六类历史均按 `t` 滑动，状态窗口长度 3、动作窗口长度 2，终止截断同步处理 |
| 四组世界模型重测 | PASS | 含滑窗修复的字节码缓存生成于 05:11，32 份分域检查点及对应 JSON 均晚于该时间 |

依据：[恢复代码](whatif/stage64/collect_eval_manifests_s64.py#L151)、[评测代码](whatif/stage64/eval_3protocols_s64.py#L56)、[滑窗代码](whatif/stage64/block_cf_cappo_s64.py#L222)。

### OGBench 比特一致性专项复核

| 两版 CF-JEPA 对比指标 | 一致域数 | 判定 |
|---|---:|---|
| Retry Att.1 RMS `<0.2` | 8/8 | PASS |
| Replan-3 RMS `<0.2` | 8/8 | PASS |
| Replan-3 物理容差成功率 | 8/8 | PASS |
| Replan-3 连续 RMS 均值 | 7/8 | NEEDS_FIX |
| Retry Att.1 物理容差成功率 | 未保存 | NEEDS_FIX |

三项已保存的成功率共 **24/24 逐位一致**，总均值分别为 `39.32% / 26.30% / 21.09%`。

但 `ogbench_double` 的 `replan3_mean_rms_std` 仍有差异。

- [Prospective L64](results/stage64/protocol2_cf_rewind_cf_jepa_s63_prospective.json#L64) 为 `0.3169341400110473`
- [Hindsight L64](results/stage64/protocol2_cf_rewind_cf_jepa_s63_eq6_hindsight.json#L64) 为 `0.3169348689261824`
- 绝对差为 `7.28915×10⁻⁷`

此外，原始冻结清单中两个 OGBench 域的 **96/96** 个事件仍存在根观测与事实观测附带目标机械臂字段不同的情况。当前评测代码已通过目标覆盖处理该差异，采集阶段的重复恢复仍未传入覆盖值。

因此，[报告 L16](reports/stages/64-block-cf-cappo-3protocols.md#L16) 的比特一致性结论应限定于上述三项分域成功率。

## 2. PNG 与文档字符串

| 核查项 | 判定 | 复核结果 |
|---|---|---|
| Panel B | PASS | 实际 PNG 与脚本均使用 `Fork-JEPA (Decoded Phys)`、`LeWM (Decoded Phys)` |
| Panel D | PASS | SAC+HER 仅绘单根 Pure 柱，标注 `N/A (Model-Free)` |
| 可达性抽查 | PASS | 已明确每域前 4 条 |
| P1 筛选阈值 | PASS | 已改为 `max(1.35 × tol_norm, 0.15)` |
| 75/25 生效条件 | PASS | 已注明 `online_buf >= 32` |

**NEEDS_FIX — 其他文档残留**

[block_cf_cappo_s64.py L5–19](whatif/stage64/block_cf_cappo_s64.py#L5) 仍宣称 `H_cf=2`、两块回报公式及精确官方奖励。实际执行为单块预测加终态价值，部分域使用端点近似。L171、L587 也仍有精确奖励表述。

[采集器 L20–29](whatif/stage64/collect_eval_manifests_s64.py#L20) 的统一 P2 筛选阈值及官方默认时限表述也未完全匹配分域实现。

## 3. RFC-8259 严格合规性

**PASS — 21/21 份 JSON。**

| 检查项 | 结果 |
|---|---:|
| 数值总数 | 1,906 |
| 非有限数值 | 0 |
| 非法常数 | 0 |
| null 占位 | 0 |
| 重复键 | 0 |

沙箱未允许执行 Python 校验命令，本次采用内存中的 JavaScript 严格 JSON 解析及显式 `parse_constant` 拒绝逻辑完成等价核查。

## 4. 无损合并与汇总

**PASS**

- `part1 / part2a / part2b` 分别覆盖 4、2、2 域，无重复、无遗漏，顺序正确。
- 合并文件 **128/128 个逐域叶字段完全一致**。
- WhatIf 六项汇总均值全部正确。
- 全部协议及分片共 **107/107 项均值**重新计算一致。
- [summary_stage64.json](results/stage64/summary_stage64.json) 与清单审计及全部 16 份正式协议结果的对应汇总字段完全一致。

## 5. 报告数值与倍率

**PASS — 五张表共 416/416 个数值在显示精度内一致。**

| 表格 | 核对结果 |
|---|---:|
| P1 总表 | 66/66 |
| P2 总表 | 35/35 |
| P2 分域表 | 120/120 |
| P3 总表 | 27/27 |
| P3 分域表 | 168/168 |

全部已列 pp 差值、相对百分比及倍率均复算正确。

| 核心比较 | 复算结果 | 判定 |
|---|---|---|
| P1 最强基线 | +26.17pp / +93.1% / 1.93× | PASS |
| P2 One-Shot | +15.36pp / +39.3% | PASS |
| P2 Retry 3 | +11.72pp / +22.8% | PASS |
| P2 Replan-3 | +10.68pp / +39.4% | PASS |
| P3 MPPI SubAny | 11.00×–14.67× | PASS |
| P3 MPPI Final | 11.00×–33.00× | PASS |
| P3 Pure SubAny | 4.50×–9.00× | PASS |
| P3 Pure Final | 5.00×–15.00× | PASS |
| MPPI 回报最高 | 7/8，例外为 PushT | PASS |
| 全部 Pure+MPPI 回报最高 | 6/8，例外为 PushT、CW-Pushing | PASS |

## 6. 报告披露与官方口径

| 披露项目 | 判定 |
|---|---|
| 训练、验证及在线训练种子同域零重叠 | PASS |
| P1/P2 共享 19/20/11 条轨迹及 PushT 共享根 | PASS |
| P1 复合代价 `+0.45 / +0.35` | PASS |
| P2 训练集统计量、三块目标、Retry 累计口径 | PASS |
| OGBench Single 过滤 19 条、保留 3053 条 | PASS |
| 前 31 幕离线采样、第 32 幕起 75/25 | PASS |
| 每幕 12 SAC + 12 CAPPO、每次两轮策略更新 | PASS |
| 优势分母 `std(adv_raw)` | PASS |
| 官方奖励端点近似边界 | PASS |
| OGBench Double 400 步与上游 500 步差异 | PASS |
| PushT Coverage `>0.95` | PASS |
| SAC+HER MPPI N/A | PASS |
| 奖励验证数值引用 | **NEEDS_FIX** |
| 全量重测及空载 GPU 声明 | **NEEDS_FIX** |

### 尚存两项明确披露问题

**① [报告 L52](reports/stages/64-block-cf-cappo-3protocols.md#L52) 误引 FetchPush 奖励验证数据。**

| 域 | 实际 MAE | 实际 corr |
|---|---:|---:|
| FetchPush | **0.011677** | **0.998744** |
| PushT | 0.007283 | 0.983785 |
| CW-Pushing | 0.493467 | 0.861667 |

报告中的 FetchPush `0.007 / 0.984` 实际属于 PushT。

依据：[Stage 62 奖励验证原始 JSON](results/stage62/reward_timescale_verify_s62.json#L2)。

**② [报告 L3、L21、L133](reports/stages/64-block-cf-cappo-3protocols.md#L3) 的重测范围声明过宽。**

四组世界模型重测有时间戳及检查点支持。SAC+HER 的 JSON 与全部检查点仍为 **12 月 15 日 23:28 前**的首审前结果。该无模型组不使用世界模型滑动历史推演，但“全量修复后完整重测”的表述不准确。空载 GPU 状态及具体卡号也无法由现有结果 JSON 独立确认。

---

## 最终验收

| 大类 | 判定 |
|---|---|
| 四项代码修复 | PASS |
| 配对一致性完整声明 | NEEDS_FIX |
| PNG 与文档字符串 | NEEDS_FIX |
| JSON 合规性及无损合并 | PASS |
| 报告表格、差值、倍率及回报排名 | PASS |
| 官方口径与重测范围披露 | NEEDS_FIX |

**最终总体判定：NEEDS_FIX。**

核心成功率、倍率及回报排名全部核算通过。剩余问题集中于比特一致性的证据边界、奖励验证数值归属、重测范围声明及残留文档错误，不涉及论文三支柱核心方法与主线定位。