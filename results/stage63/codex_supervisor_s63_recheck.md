## Stage 63（Phase 1）只读复查结论

**总体判定：核心实现整改 PASS，全部结果表 PASS，仍有少量表述残留。**

### 1. C.1 探针与产物

| 核查项 | 判定 |
|---|---|
| M-ID 预测潜变量拟合，8 点 `10⁻⁴..10³` 网格 | PASS |
| M-ID-DELTA 实测差分拟合、预测差分评分，25 点 `10⁻⁶..10⁶` 网格 | PASS |
| 特征及目标双端标准化、逐维等权 R²、`std > 5e-3` 过滤 | PASS |
| eval、summary、PNG 重新生成且新指标一致 | PASS |
| 5 份 JSON 严格 RFC-8259 解析，无非有限数值 | PASS |
| 轨迹隔离及实际根数 `1010/1038`、PushT `111/145` 披露 | PASS |

### 2. PushT 初始化整改

- **PASS**：[采集代码第253–254行](whatif/stage63/collect_official_s63.py#L253) 已逐轨迹执行 `env.reset(seed=0)`。
- **PASS**：独立比对官方缓存，既有训练集仍有 132/180 条轨迹存在初始化偏移，最大 `8.99048 px`，报告已披露成因。
- **PASS**：`val/test` 各13条轨迹均未发现跨轨迹残留，复算位置误差 p95 为 `0.042 / 0.075 px`，与报告一致。

### 3. 报告数值与评测边界

| 核查项 | 判定 |
|---|---|
| 运动学掩码及无本体自环 | PASS |
| CUDA Graph FP32 误差及 Dense 参照基准 | PASS |
| 初始化 SE(2) 位置、Rot6、接触门误差 | PASS |
| 运动代理 `0.255 / 0.033 / 7.7×` 与真实接触标签区分 | PASS |
| Stage 62 H5 PosEff `34.73%` 对比边界及 PosDisp `+9.63pp` | PASS |
| No-Graph 下降 `49.94pp` | PASS |
| H1/H5 最佳前瞻基线及更新后领先幅度 `39.74/34.36pp` | PASS |
| OGB-Double 域内测试定性 | PASS |
| 辅表 RotEff / VelEff / Proprio 有效域数 `8/5/7` | PASS |
| 观测权限差异、SIGReg 非完全等价、测试诊断披露 | PASS |
| No-Switch 优势与 FullObs 排名披露 | PASS |
| OGBench 预热剩余误差 | PASS |
| 5 张表共 364 个数值及相关聚合一致性 | PASS |

### 4. 残留问题

1. **C.1 严格复现措辞**：[报告第19、89、97行](reports/stages/63-whatif-v9-official-4way.md#L89) 仍称“严格对齐/严格实现”。第89行虽已披露 PushT 使用5维而论文使用7维，但严格复现声明仍偏强。源码第12行也仍写有 `root-level 50/50 split`。
2. **PushT worker 数**：[报告第81行](reports/stages/63-whatif-v9-official-4way.md#L81) 写16个 worker，实际代码按 `min(workers, 13)` 创建，最多13个。无跨轨迹残留的结论成立。
3. **图 B 截断标注**：[绘图脚本第215、227行](whatif/stage63/summarize_and_plot_s63.py#L215) 实际截断为 `-50`，纵轴标注为 `-45`。当前图 B 所有数值均未触及截断，成绩不受影响。

**最终结论：两项核心代码缺陷均已修复，既有训练数据偏移已披露，全部表格数值通过。剩余问题仅涉及声明及标注精确性。**

全程只读，未修改文件，未运行训练或新增实验。