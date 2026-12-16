# Stage 64 独立只读核查

**总体结论：NEEDS_FIX。** 核心结果文件内部一致，未发现训练集或验证集泄漏。但存在实际评测实现偏差、公平性问题及报告口径错误。全程只读，未修改任何文件，未运行训练或新增实验。

## 1. 三协议清单与隔离性 — NEEDS_FIX

- **PASS**　实际读取三份 `.pt` 清单并对照 Stage 63 训练、验证集 ID。8 域均完整覆盖，P1/P2/P3 分别为 256、384、256 个样本，同域训练、验证及在线训练种子交集均为零。审计 JSON 的数量、距离均值和种子范围全部吻合。
- **NEEDS_FIX**　P1、P2 并非完全独立。OGBench Single、Double、PushT 分别共享 19、20、11 条来源轨迹。PushT 更存在完全相同的根状态 `source_ep=200, rel_t=34`，对应 P1 第 7 号与 P2 第 40 号样本。
- **NEEDS_FIX**　采集器文档宣称逐幕验证 100% 可达性，实际仅检查每域前 4 条。另有 18 条 P1 样本未满足文档宣称的 `>2×物理容差`，实际筛选阈值为 `max(1.35×tol, 0.15)`。

依据：[清单采集器](whatif/stage64/collect_eval_manifests_s64.py#L189)、[审计结果](results/stage64/manifest_audit_s64.json)。

## 2. Protocol 1 / 2 — NEEDS_FIX

| 核查项 | 判定 | 核查结果 |
|---|---|---|
| P1 搜索预算 | PASS | `H=5, P=300, E=30`，PushT 30 轮，其余 10 轮 |
| P1 原生步数预算 | NEEDS_FIX | Fetch 预热消耗 10–20 步，恢复时只重置外层计数器，未重置 Gymnasium `TimeLimit`。剩余有效预算仅 30–40 步，评测循环又忽略 `term/trunc` |
| P1 物理目标代价 | NEEDS_FIX | CW 三域末端槽位均误写为 `[3,4,5]`。正确分别为 `[1,2,3]`、`[1,2,3]`、`[2,3,4]` |
| P1 代价披露 | NEEDS_FIX | 报告遗漏物理代价的 `+0.45×历史最小值`、潜空间及标准化代价的 `+0.35×历史最小值`，实际并非单纯终端 L2 |
| P2 搜索与成功阈值 | PASS | `P=256, E=32, I=4`，标准化 RMS 严格 `<0.2` |
| WhatIf 信息权限 | PASS | 未发现未来事实观测输入、专属候选动作或开环残差偏移 |
| P2 论文对齐 | NEEDS_FIX | CF-JEPA 附录 C 使用评测队列事实结果的坐标标准差，当前使用训练集事实分支；论文重规划目标由单条命令产生，当前使用三块轨迹终点。Retry 当前统计累计成功率 |
| P2 同事件倒带 | NEEDS_FIX | 两个 OGBench 域全部 96 个事件的根观测与重放事实观测所附目标机械臂字段不一致。上游初始化包含未固定的 `action_space.sample()` |

**另有直接的结果一致性证据。** CF-JEPA 两版本的 Retry 1 和 Replan-3 均走相同前瞻代码，但 OGBench Single 的 Retry 1 分别为 `58.33% / 64.58%`，Replan-3 为 `39.58% / 33.33%`。两版本 Replan-3 物理成功率总均值也不同，为 `22.66% / 23.96%`。不能视为完全配对的相同前瞻结果。

依据：[评测代码](whatif/stage64/eval_3protocols_s64.py#L55)、[恢复逻辑](whatif/stage64/collect_eval_manifests_s64.py#L116)、[CF-JEPA 原文附录 C](/tmp/cfjepa.txt#L3999)。

## 3. Protocol 3 — NEEDS_FIX

- **PASS**　核心策略更新确为 `L_Boltz + 0.35 L_Clip`，另含已披露的弱熵正则。`K=16`、8+8 采样及 `τ=0.25` 一致。
- **PASS**　五组 JSON 均为 `600` 步离线预热、`128` 幕在线交互、`32` 幕测试。真实环境回报、Final 和 SubAny 的读取及累计逻辑正确。
- **PASS**　WhatIf 五份分域文件合并后，8 域全部字段逐值相等，顺序及六项汇总均值正确，无损合并成立。

以下为实际缺陷。

| 缺陷 | 代码证据 |
|---|---|
| 75/25 并非全程生效 | [L371–383](whatif/stage64/block_cf_cappo_s64.py#L371) 前 31 幕更新仍全部抽取离线数据，第 32 幕起才精确分层 |
| 离线回放历史错位 | [L193–227](whatif/stage64/block_cf_cappo_s64.py#L193) 后续转移的当前状态已推进，历史观测与动作却重复初始根。JEPA 基线直接从过期 `obs_hist` 推演，构成实际公平性偏差 |
| 离线有效分支数量 | [L185–190](whatif/stage64/block_cf_cappo_s64.py#L185) 实查 OGBench Single 有 19 条分支因有效长度不足被过滤，实际保留 3053 条 |
| 策略更新披露不完整 | [L734–736](whatif/stage64/block_cf_cappo_s64.py#L734) 每幕 24 次更新中，12 次为 SAC，12 次为 CAPPO，每次 CAPPO 又执行两轮策略更新 |
| 优势标准化公式不一致 | [L481–485](whatif/stage64/block_cf_cappo_s64.py#L481) 实际分母为 `std(adv_raw)`，报告写作 `std(Q_cf)` |
| 官方奖励精确性声明过强 | [Stage 62 奖励函数 L99–162](whatif/stage62/official_rewards_s62.py#L99) Fetch、PushT、CW 存在端点近似。既有验证中 CW-Pushing 奖励 MAE 为 `0.49347`，不能宣称训练及搜索奖励 100% 精确等价 |
| 官方任务时限 | [环境配置 L85–95](whatif/stage59/official_envs_s59.py#L85) OGBench Double 限制为 400 步，本机上游官方注册为 500 步 |
| SAC+HER 的 MPPI 标识 | [L777–778](whatif/stage64/block_cf_cappo_s64.py#L777) 直接复用 Pure 结果，未执行 MPPI，报告及图 D 的 MPPI 栏存在误标 |

## 4. RFC-8259 合规性 — PASS

递归检查全部 **23/23 份 JSON**，共 1,924 个数值，全部严格解析通过。无 NaN、Inf、非法常数或 null 占位。

## 5. 报告、JSON 与 PNG — NEEDS_FIX

**PASS**　报告各表共 399 个已列数值均与对应 JSON 在显示精度内一致。四联图显示的柱值、均值及延迟与 JSON 一致。WhatIf 平均延迟 `29.7 / 498.2 ms` 及两组分域延迟范围均正确。

**NEEDS_FIX**　以下文字与标识存在偏差。

| 位置 | 报告表述 | 实际核算 |
|---|---|---|
| [L13](reports/stages/64-block-cf-cappo-3protocols.md#L13) | P1 `+28.90pp` | 原始值差为 `+28.90625pp`，应为 **+28.91pp** |
| [L132](reports/stages/64-block-cf-cappo-3protocols.md#L132) | P2 全部 `+10–16pp / +38%–42%` | Retry 3 实为 **+9.11pp / +16.99%** |
| [L133](reports/stages/64-block-cf-cappo-3protocols.md#L133) | P3 较全部基线 `9×–19×` | MPPI SubAny 为 **9.75–19.50×**；Final 为 **14–28×**；若包含最佳纯策略基线，SubAny 最低为 **6.50×** |
| [L25、L129](reports/stages/64-block-cf-cappo-3protocols.md#L129) | 8/8 原生回报最高 | 逐域取 Pure/MPPI 较优值时成立。固定 MPPI 为 **7/8**，PushT `13.20 < SAC 19.27`。两个 OGBench 域为稀疏奖励 |
| [L120](reports/stages/64-block-cf-cappo-3protocols.md#L120) | PushT `IoU > 0.95` | 上游实际为交集面积除以目标面积的 **Coverage > 0.95** |
| PNG 图 B | Fork-JEPA、LeWM 标为 Native Latent | P2 实际统一使用解码后的物理坐标评分 |
| PNG 图 D | SAC+HER 标为 MPPI | 实为复制纯策略结果 |

其余核心数值 `52.34%`、`54.43%`、`62.76%`、`37.50%`、`15.23% / 10.94%`、`8.59% / 7.03%`，以及 `2.23× / 2.31× / 2.48×` 均核算正确。GPU 占用及并发归因无法由现有结果 JSON 独立确认。

## 6. 最终验收清单

| 项目 | 结论 |
|---|---|
| 八域覆盖、训练验证隔离 | **PASS** |
| 三协议完全独立 | **NEEDS_FIX** |
| P1/P2 搜索预算、WhatIf 无额外未来信息 | **PASS** |
| P1 实际时限、目标代价及 P2 配对一致性 | **NEEDS_FIX** |
| CAPPO 核心损失、官方实测成功率读取、无损合并 | **PASS** |
| 回放历史、奖励精确性、官方时限与预算披露 | **NEEDS_FIX** |
| 全部 JSON 严格合规、表格原始数值 | **PASS** |
| 报告倍率、边界声明与图例 | **NEEDS_FIX** |

**最终判定：NEEDS_FIX。** 以上仅涉及实现、评测公平性及结果披露一致性，不涉及论文核心方法与主线定位。