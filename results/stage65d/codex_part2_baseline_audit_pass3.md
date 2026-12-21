VERDICT: PASS

**Pass 3 终审通过。按照 Pass 2 报告明确列出的关闭条件，P0-1、P0-4 均已关闭，P1-1 至 P1-4 全部通过。未发现需要继续阻断本次协议验收的问题。**

本次严格限定于 Part 2 基线对齐与图边 H5 修复，未修改任何代码、数据或 checkpoint，未评审主方法及 Part 1。

## 一、终审结果汇总

| 编号 | 核查内容 | Pass 3 |
|---|---|---|
| P0-1 | Dense 缓存、实际优化器计数及评价端预算交叉核验 | **PASS** |
| P0-2 | 采样序列与监督覆盖 | 已销项 |
| P0-3 | 无效未来帧隔离及 autograd 安全 | 已销项 |
| P0-4 | SPARTAN 严格 train-only GECO | **PASS** |
| P1-1 | 非有限跳步与训练控制状态同步 | **PASS** |
| P1-2 | H5 审计有效掩码及假阳性消除 | **PASS** |
| P1-3 | NCII 与 C-JEPA 隔离 | **PASS** |
| P1-4 | 顶部文档及实验协议一致性 | **PASS** |

下文使用以下文件简称。

- **G** — [graph_edge_baselines_h5fix_s65d.py](whatif/stage65d/graph_edge_baselines_h5fix_s65d.py)
- **A** — [aligned_baselines_s65d.py](whatif/stage65d/aligned_baselines_s65d.py)
- **P** — [Pass 2 审计报告](results/stage65d/codex_part2_baseline_audit_pass2.md)

## 二、P0-1 预算记账与 checkpoint 核验

### 2.1 Dense reference 缓存校验 — PASS

G:907–924 已包含全部九项缓存准入条件。

| 校验字段 | 行号 | 结果 |
|---|---|---|
| `steps` | G:910 | PASS |
| `opt_steps` 必须存在 | G:911 | PASS |
| `bs_per_dom` | G:912 | PASS |
| `grad_accum` | G:913 | PASS |
| `seed` | G:914 | PASS |
| `data_split` | G:915 | PASS |
| `stats_sha256` | G:916 | PASS |
| `loss_aggregation` | G:917 | PASS |
| `geco_tau_source` | G:918 | PASS |

其中 G:918 明确要求：

```python
and str(cand.get('geco_tau_source', '')) == 'strictly_train_only_final_step_dense_ref_1step'
```

旧版缓存缺失该标记，或标记与当前协议不一致时，G:923–926 进入重新训练路径。

**Pass 2 遗留的旧缓存复用风险已关闭。**

### 2.2 Dense 实际优化器调用次数 — PASS

G:1077–1079 已改为：

```python
aux_steps = int(dense_ck['steps'])
assert 'opt_steps' in dense_ck, 'Missing exact opt_steps in dense reference checkpoint!'
aux_opt_steps = int(dense_ck['opt_steps'])
```

进一步追踪计数来源：

- G:933 初始化 `dense_opt_steps`。
- G:958–965 仅在实际执行 `opt.step()` 后递增计数。
- G:984 将真实 `opt_steps` 写入 dense checkpoint。
- G:1087–1089 分别记录 dense 外层更新、实际优化器调用和 root draws。

已彻底移除 `dense_ck.get('opt_steps', aux_steps)` 回退。

### 2.3 评价端独立交叉核验 — PASS

新增 `_verify_ckpt_budget_accounting_s65d`，见 **G:1282–1308**。

三个基线均在评价端调用该函数。

| 基线 | checkpoint 加载 | 预算核验 |
|---|---|---|
| NCII | G:1387–1390 | **G:1391** |
| SPARTAN | G:1407–1410 | **G:1411** |
| C-JEPA | G:1427–1430 | **G:1431** |

逐条核验结果如下。记 \(E=\text{bs\_per\_dom}\times8\times\text{grad\_accum}\)。

| 恒等式或约束 | 行号 | 结果 |
|---|---|---|
| `effective_roots_per_update == E`，且与 checkpoint 顶层一致 | G:1285–1288 | PASS |
| `bs_per_dom`、`grad_accum` 内外一致 | G:1289 | PASS |
| NCII `outer_updates == steps` | G:1291 | PASS |
| NCII `total_optimizer_step_calls == opt_f_steps + opt_h_steps` | G:1292 | PASS |
| NCII `total_root_draws == outer_updates × E` | G:1293 | PASS |
| SPARTAN sparse 更新次数与顶层一致 | G:1295 | PASS |
| SPARTAN dense 更新次数与顶层一致 | G:1296 | PASS |
| SPARTAN 完整流程更新次数等于两阶段之和 | G:1297 | PASS |
| SPARTAN sparse root draws | G:1298 | PASS |
| SPARTAN dense root draws | G:1299 | PASS |
| SPARTAN 完整流程 root draws | G:1300 | PASS |
| SPARTAN GECO 来源及聚合口径 | G:1301–1302 | PASS |
| C-JEPA 外层更新次数及 root draws | G:1304–1305 | PASS |

G:1441–1453 将核验后的 `budget_by_model` 写入最终 JSON。

独立提取上述断言表达式并进行单字段扰动复算，三个模型正常预算均满足断言，**37 个针对上述约束的单字段扰动全部被识别**。

**P0-1 正式关闭。**

## 三、P0-4 SPARTAN 严格 train-only GECO

### 3.1 Dense 最终权重计算顺序 — PASS

这是 Pass 2 最关键的阻断项。

当前实现的执行顺序已经正确反转。

| 执行步骤 | 精确行号 |
|---|---|
| Dense 固定步数训练循环 | G:935–968 |
| 验证并独立保存 `best_sd` | G:969–976 |
| 使用当前最终训练权重计算 `tau_tr_1s` | **G:979** |
| 加载验证集选出的 `best_sd` | **G:980** |
| 计算验证参考损失 | G:981 |
| 保存 train-only 来源标记及参考值 | G:988–990 |

关键代码：

```python
tau_tr_1s = _eval_1step_spartan_h5fix(
    dm, train_data, dev, max_batches=16
)
dm.load_state_dict(best_sd)
tau_val_1s = _eval_1step_spartan_h5fix(dm, val_data, dev)
```

G:979 严格位于 G:980 之前。

默认配置下，训练参考损失使用第 5,000 个外层训练步结束时的 dense 权重。存在非有限跳步时，使用该步结束后的实际权重。

因此当前数学关系为：

\[
\tau_{\mathrm{target}}
=L_{\mathrm{train,1step}}(\theta_{\mathrm{dense,final}}).
\]

Pass 2 中验证集通过 `best_sd` 间接影响训练参考值的路径已经消除。

### 3.2 验证过程的隐式依赖 — PASS

额外沿调用链检查了验证过程可能产生的模型状态及随机数影响。

- G:629–631、665 使用 `no_grad()`、`eval()` 并恢复训练模式。
- G:669–672、696–698 保存并恢复 one-step 评价前的训练模式。
- G:331–336 使用 LayerNorm。
- G:364 将 `dense_only` 传入注意力层。
- 其依赖 `whatif/stage65/graph_edge_baselines_s65.py:1486–1495` 表明，dense 分支直接使用确定性邻接，随机 Gumbel 采样仅发生在 sparse 训练模式。
- G:995–997 在 sparse 阶段重新设置随机种子、建立独立 RNG 并初始化新模型。

未发现验证过程通过权重恢复、归一化运行统计或随机门控影响后续 GECO 训练的路径。

### 3.3 GECO 训练控制与验证选择隔离 — PASS

| 变量及用途 | 行号 | 数据来源 |
|---|---|---|
| `tau_fc_train_1step` | G:979、989 | Train |
| `tau_target` | G:1003 | Train |
| `loss_dyn` | G:1020–1032 | Train |
| Sparse loss | G:1033 | Train |
| `ema_dyn` | G:1052–1053 | Train |
| GECO 指数及乘子 | G:1054–1056 | Train |
| `val_mse_thresh` | G:1001、1004 | Val |
| Sparse checkpoint 选择 | G:1058–1066 | Val |

验证阈值仅进入 checkpoint 选择逻辑。最终选中权重在全部 sparse 训练循环结束后才加载，见 G:1073–1076。

**确认 `tau_target` 与 GECO 训练控制对 `val_data` 均无直接或间接依赖。**

同时，域间等权聚合继续保持成立，见 G:79–93、691–698、952、1032。

**P0-4 正式关闭。**

## 四、P1 全项复审

### P1-1 非有限跳步后的控制状态 — PASS

**SPARTAN sparse**

G:1039–1050 在梯度范数非有限时明确执行：

```python
step_ok = False
sparse_skipped += 1
opt.zero_grad(set_to_none=True)
```

G:1052–1056 使用：

```python
if step_ok and math.isfinite(dyn_acc):
```

因此非有限梯度范数将同时阻止当步：

- `opt.step()`
- `ema_dyn` 更新
- `lam_geco` 更新

GECO 指数仍先裁剪再执行 `exp`，见 G:1055–1056。

**C-JEPA**

G:1196–1207 已将 scheduler 更新放入优化器实际执行分支。

```python
if torch.isfinite(gn):
    opt.step()
    opt_steps += 1
    sch.step()
```

非有限 loss 和非有限梯度范数均不会推进 scheduler。

**P1-1 关闭。**

### P1-2 H5 审计假阳性 — PASS

`_audit_proprio_tracking` 位于 G:1311–1352。

**H5−H1 变化量**

G:1321–1324：

```python
v_h15 = vs[:, :, 0] & vs[:, :, 4]
h5_minus_h1 = float(
    (pr[:, :, 4] - pr[:, :, 0])[v_h15].abs().max().item()
) if v_h15.any() else 0.0
```

**相对于 root 的变化量**

G:1325–1328、1337：

```python
vh = vs[:, :, hi]
dp_p = (pr[:, :, hi] - p0)[vh]
```

`max_abs_delta_from_root` 直接从已经筛选的 `dp_p` 计算。

G:1331–1333 的分支间效应也使用双分支共同有效掩码。

#### 独立反例复算

本次重新读取 `data/stage65/ogbench_single_test.pt` 的真实 `valid_step_fut` 存储，并独立复算掩码及判定逻辑。

| 检查项目 | 结果 |
|---|---:|
| 总分支位置 | 768 |
| H1 有效位置 | 768 |
| H5 有效位置 | 760 |
| H1/H5 共同有效位置 | 760 |
| H5 无效位置 | 8 |

保持所有共同有效位置冻结，仅让无效位置变化 `0.01`。

| 检验方式 | 最大变化 | 更新判定 |
|---|---:|---|
| Pass 2 全量计算 | 0.01 | True |
| Pass 3 共同有效掩码计算 | **0.0** | **False** |
| 正向对照，在一个有效位置加入 0.002 变化 | 0.002 | True |

G:1339–1340、1347–1351 的域级和汇总判定与上述复算一致。

**原有假阳性反例已经被消除，P1-2 关闭。**

### P1-3 NCII 与 C-JEPA 隔离 — PASS

| 检查项目 | 行号 | 结果 |
|---|---|---|
| NCII slot 6 强制保留完整有效上下文 | G:779–781 | PASS |
| NCII proprio NLL 有效性约束 | G:783–790 | PASS |
| NCII 实体交互监督隔离 | G:809–825 | PASS |
| C-JEPA 编码后 `p_slot × has_pro_m` | G:481–484 | PASS |
| C-JEPA proprio 状态递推掩码 | G:550–552 | PASS |
| C-JEPA latent 及 state 监督掩码 | G:1175、1188 | PASS |

Pass 2 已通过的隔离修复保持有效。

### P1-4 顶部文档与实现一致性 — PASS

| 文档声明 | 实现证据 | 结果 |
|---|---|---|
| A:10–12 原生验证损失曲线 | A:631–646、720–746 | PASS |
| A:12 完整 val/test 动力学评价 | A:862–877 | PASS |
| A:12 仅 test probes | A:878–881 | PASS |
| G:18–20 NCII 双优化器及共享采样 | G:715–719、727–735、832–854、870–883 | PASS |
| G:21–22 SPARTAN 双阶段预算 | G:1077–1097 | PASS |
| G:22 train-only final-step tau | G:979–989、1003、1083 | PASS |
| G:23 C-JEPA 默认预算 | G:1196–1207、1218–1228 | PASS |

默认配置、无非有限跳步时，预算复核结果如下。

| 模型 | 外层更新 | 实际优化器调用 | Root draws |
|---|---:|---:|---:|
| NCII | 5,000 | 9,401 | 640,000 |
| SPARTAN Dense | 5,000 | 5,000 | 640,000 |
| SPARTAN Sparse | 5,000 | 5,000 | 640,000 |
| SPARTAN 完整流程 | 10,000 | 10,000 | 1,280,000 |
| C-JEPA | 5,000 | 5,000 | 640,000 |

**Pass 2 指出的三处顶部协议文档问题均已修复。**

## 五、审计边界与非阻断备注

以下事项不改变本次针对 Pass 2 明列关闭条件的判定。

1. **预算断言覆盖范围。** G:1282–1308 已覆盖 Pass 2 明列的恒等式，但尚未逐项核验 SPARTAN 两阶段实际 `opt_steps`、C-JEPA 实际调用次数与跳步计数之间的守恒关系。A:566 也仍记录计划更新数，实际跳步计数见 A:651、751。
2. **局部文档措辞。** G:702 的 NCII 函数内部 docstring 仍沿用 `5,000 optimizer updates` 的旧表述。G:24 的冻结审计名称与 G:1348、1351 实际输出字段名称存在差异。用户指定核查的顶部预算和训练协议声明均已正确。
3. **运行验证范围。** 本次完成静态调用链审计、真实掩码读取、反例独立复算及预算断言表达式扰动检查。Python 沙箱初始化失败，沙箱外执行审批请求未成功，因此未重新执行 PyTorch 训练或实际 checkpoint 往返测试。

## 六、最终签署

| 审计级别 | 剩余阻断项 |
|---|---:|
| P0 | **0** |
| 本次指定 P1 | **0** |

**VERDICT: PASS**

第2点基线对齐与图边 H5 修复通过 Pass 3 终审。P0-1、P0-4 正式销项，P1 全项通过。