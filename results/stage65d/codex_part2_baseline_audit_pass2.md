VERDICT: FAIL

**Pass 2 严格只读复审结果：P0-2、P0-3 已关闭，P0-1、P0-4 尚未彻底关闭。** 三个图边基线的 H5 本体感觉递推修复均成立。当前最关键的阻断项是 SPARTAN 验证集仍可间接影响 GECO 训练控制。

本次未修改任何代码、数据或 checkpoint，未评审主方法架构及档位 A/B 消融。

下文沿用 Pass 1 文件简称。

| 简称 | 文件 |
|---|---|
| A | [aligned_baselines_s65d.py](whatif/stage65d/aligned_baselines_s65d.py) |
| G | [graph_edge_baselines_h5fix_s65d.py](whatif/stage65d/graph_edge_baselines_h5fix_s65d.py) |
| P | [Pass 1 审计报告](results/stage65d/codex_part2_baseline_audit_pass1.md) |

---

## 一、P0 阻断项复审

| 编号 | 检查项目 | Pass 2 |
|---|---|---|
| P0-1 | 优化器预算、双阶段记账、缓存校验、评价端核验 | **部分关闭** |
| P0-2 | 实际采样序列及分叉监督覆盖 | **PASS** |
| P0-3 | 无效未来帧隔离及 autograd 安全 | **PASS** |
| P0-4 | SPARTAN 聚合一致性及严格 train-only GECO | **FAIL** |

### P0-1｜优化器预算与 checkpoint 记账 — 部分关闭

#### 1. 优化器计数及完整流程预算 — PASS

各模型均已记录实际执行的优化器调用次数。

| 检查项 | 默认预算，无非有限跳步 | 代码证据 |
|---|---:|---|
| NCII 外层更新 | 5,000 | G:725–733、868–878 |
| NCII `opt_f_steps` | 5,000 | G:830–840 |
| NCII `opt_h_steps` | 4,401 | G:717、841–852 |
| NCII `total_optimizer_step_calls` | 9,401 | G:872–874 |
| NCII 总 root draws | 640,000 | G:875–878 |
| SPARTAN dense reference | 5,000 | G:929–964、976–983 |
| SPARTAN sparse GECO | 5,000 | G:1004–1042 |
| SPARTAN 完整流程更新 | 10,000 | G:1069–1086 |
| SPARTAN 完整流程 root draws | 1,280,000 | G:1076–1081 |
| C-JEPA 优化器调用 | 5,000 | G:1117、1186–1196、1208–1218 |

NCII 两个优化器共享采样数据，没有重复计算 root draws。

SPARTAN 同时保留了各阶段外层更新次数与实际 `opt_steps`，能够区分正常训练和非有限跳步。

#### 2. Dense reference 缓存复用 — PASS

G:899–922 已逐项检查用户要求的七个字段。

| 缓存校验字段 | 行号 | 结果 |
|---|---|---|
| `steps` | G:908 | PASS |
| `bs_per_dom` | G:909 | PASS |
| `grad_accum` | G:910 | PASS |
| `seed` | G:911 | PASS |
| `data_split` | G:912 | PASS |
| `stats_sha256` | G:913 | PASS |
| `loss_aggregation` | G:914 | PASS |

统计量哈希实现见 G:65–74。元数据不匹配时重新训练的路径见 G:916–925。

#### 3. 最终 JSON 动态读取 — PASS；独立核验 — FAIL

- NCII 动态读取见 G:1347–1351。
- SPARTAN 动态读取见 G:1367–1371。
- C-JEPA 动态读取见 G:1387–1391。
- 统一 JSON 输出见 G:1401–1413。

原先最终 JSON 中硬编码的 `5000/128` 已消除，`--steps` 参数传递正确，见 G:1423、1436–1441。

**剩余问题是 Pass 1 第 71 行明确要求的 checkpoint 读取并核验尚未完整实现。**

当前评价端直接执行：

```python
budget_by_model[...] = ck['budget_accounting']
```

没有交叉检查以下恒等关系。

- `effective_roots_per_update == bs_per_dom × 8 × grad_accum`
- `total_root_draws == outer_updates × effective_roots_per_update`
- NCII 两个优化器计数之和是否等于总调用次数。
- SPARTAN 两阶段预算之和是否等于完整流程预算。

因此，即使 checkpoint 顶层参数与内部预算字段冲突，评价脚本仍会接受并输出。

另外，G:1078 在 dense checkpoint 缺失 `opt_steps` 时直接使用 `aux_steps` 替代，仍可能将外层更新次数误报为实际优化器调用次数。

**P0-1 判定：用户列明的预算字段、动态读取及七项缓存检查均已实现，但按 Pass 1 原始严格核验要求仍未完全关闭。**

---

### P0-2｜逐根采样对齐与监督覆盖 — PASS

#### 1. RNG 与采样顺序

| 检查项 | 代码证据 | 结果 |
|---|---|---|
| `seed + 10007` | A:558–560 | PASS |
| 第一次每域 8 roots | A:150–151 | PASS |
| 第二次每域 8 roots | A:152–153 | PASS |
| 按原顺序拼接至 128 roots | A:154 | PASS |
| CF-JEPA 使用统一采样器 | A:615 | PASS |
| LeWM、Fork-JEPA 使用统一采样器 | A:698 | PASS |
| 实际训练索引哈希及断言 | A:648–653、748–753 | PASS |

采样参考协议见 `stage65/ablation_loss_s65.py:188、231–233`，公共采样器见 `stage63/train_and_eval_s63.py:96–110`。

#### 2. 独立回放结果

我使用实际八域训练掩码，独立复现了 NumPy PCG64 默认采样序列及 SHA256 计算。

| 指标 | Pass 1 参考协议 | Pass 2 独立回放 |
|---|---:|---:|
| 总 root draws | 640,000 | 640,000 |
| 不重复 roots | 65,532 | 65,532 |
| 未抽到 roots | 4 | 4 |
| 不重复有效分叉 native steps | 3,273,055 | 3,273,055 |
| 含重复采样的有效分叉 native steps | 31,965,220 | 31,965,220 |

独立复算得到：

```text
29104094e928ec55fcfcee93e33b8785f1fec093be986c16f5c7803fdb94199b
```

与 A:74 及 `results/stage65/trained_weight_audit_s65.json:5` **逐比特一致**。

#### 3. 82 个单有效分支 cell

重新读取实际训练集掩码后确认：

- 单有效分支 root-horizon cell 共 **82 个**。
- 其中有效分支属于 fork 的共有 **67 个**。
- 全部来自 `ogbench_single`。

A:580–584 已明确披露这一限制。

A:374–393 允许其进入 clip 采样，A:443–451 使用双分支有效性 AND 掩码，确保这些位置不构成直接的 `L_fork` 配对监督。

需要保持“可参与 clip 采样”的准确表述，随机抽样无法保证每个位置实际被抽中。

**P0-2 完全关闭。**

---

### P0-3｜Fork-JEPA 无效未来帧与 BatchNorm 污染 — PASS

#### 1. 预测递推路径

A:198–217 已实现逐 horizon 有效性筛选。

```python
act_m = v_bk[:, hi]
h_next_act = model.predict_window(
    h_win[act_m], a_win[act_m], dom_bk[act_m]
)[:, -1]
```

关键证据：

- A:205–208 在 `predict_window` 前过滤无效分支。
- A:209–210 使用非原地 `masked_scatter` 恢复输出布局。
- A:213–215 使用 `torch.cat` 递推，不修改已进入计算图的历史张量。
- A:438–441 保留预测侧梯度。
- A:446 对目标差分执行 stop-gradient。

#### 2. 目标编码路径

A:220–259 已在 `encode_obs` 调用前筛选有效未来帧。

- A:230–238 展平并提取有效样本。
- A:243–249 临时关闭目标编码 projector 的 BN running statistics 更新。
- A:250–255 使用 `try/finally` 恢复 BN 配置。
- A:257–258 在 `no_grad` 下写入独立输出张量。

未发现原地修改已保存 autograd 张量的冲突。

#### 3. 实际数据及 clip 路径复查

我重新检查了全部 24 个数据文件的有效掩码。

| 数据集 | 无效未来 block | H1 无效分支 | 非连续有效前缀 |
|---|---:|---:|---:|
| Train | 882 | 0 | 0 |
| Val | 34 | 0 | 0 |
| Test | 20 | 0 | 0 |

进一步穷举训练集全部 **982,158 个合法 clip 起点**，进入无效未来帧的情况为 **0**。

因此 A:380–387 的 clip 采样逻辑在当前冻结数据上成立。

#### 4. Verify 实现

A:924–956 的测试已覆盖：

- 人工构造非空无效帧集合。
- 同时扰动未来观测和动作至 `1e6`。
- 固定随机种子。
- 两次完整反向传播。
- 比较 loss、参数梯度及 BN running buffers。

你提供的 `loss_diff=0.0, grad_diff=0.0, bn_diff=0.0` 与代码逻辑一致。

**范围说明：** A:504–516 的 Frozen Ridge 阶段仍会先全量编码，再筛选有效位置。该阶段已处于 `eval()` 和 `no_grad()`，不会重新引入本次 P0 所指的训练态 BN 污染。

**P0-3 在当前 Stage 65 冻结数据及训练路径上关闭。**

---

### P0-4｜SPARTAN 聚合与严格 train-only GECO — FAIL

#### 1. Per-domain equal-weight 聚合 — PASS

G:77–91 已实现：

\[
L_{\mathrm{dyn}}
=\frac{1}{|\mathcal D|}
\sum_{d\in\mathcal D}
\frac{
\sum_{i\in d}
\left(\sum_j m_{ij}e_{ij}+p_i e_i^{pro}\right)
}{
\sum_{i\in d}
\left(\sum_j m_{ij}+p_i\right)
}.
\]

| 路径 | 代码证据 | 结果 |
|---|---|---|
| Dense reference 训练 | G:940–948 | PASS |
| 1-step 参考损失评估 | G:681–696 | PASS |
| Sparse GECO 训练 | G:1017–1026 | PASS |

三者均采用域内监督节点归一化、域间等权平均。Pass 1 指出的节点数量加权偏差已经消除。

严格数值口径仍有一个细节。训练按微批计算域内比值后进行梯度累积，参考评估按域累计分子分母后计算比值。有效 transition 数量不同时，两者并非逐数值等价。独立回放 SPARTAN 默认采样序列发现，5,000 次更新中有 1,960 次两个微批的有效 transition 数量不同。

这不改变域间等权的结论。

#### 2. `tau_target` 直接读取训练损失 — PASS

G:996 已改为：

```python
tau_target = float(dense_ck['tau_fc_train_1step'])
```

Pass 1 中直接使用 `max(train_tau, val_tau)` 的问题已经消除。

G:994、997、1056–1058 中的验证阈值用于 sparse checkpoint 选择，符合允许的独立模型选择用途。

#### 3. 验证集仍通过 dense checkpoint 选择间接控制训练 — **P0 阻断**

这是本次复审发现的关键残留路径。

**G:965–971 根据验证集 MSE 选择 dense 权重。**

```python
if math.isfinite(vm) and vm < best_v:
    best_v, best_st = vm, step
    best_sd = {
        k: v.detach().cpu().clone()
        for k, v in dm.state_dict().items()
    }
```

**G:973–975 加载验证集选中的权重后，再计算训练参考损失。**

```python
dm.load_state_dict(best_sd)
tau_val_1s = _eval_1step_spartan_h5fix(dm, val_data, dev)
tau_tr_1s = _eval_1step_spartan_h5fix(
    dm, train_data, dev, max_batches=16
)
```

完整依赖链为：

```text
val_data
    ↓ G:966–971
dense best_sd
    ↓ G:973
验证集选中的 dense 权重
    ↓ G:975、982
tau_fc_train_1step
    ↓ G:996
tau_target
    ↓ G:1046–1048
lam_geco
    ↓ G:1026
后续 sparse loss 与参数更新
```

数学上，当前参考值实际是：

\[
\theta^*=\arg\min_{\theta_t}L_{\mathrm{val}}(\theta_t)
\]

\[
\tau_{\mathrm{target}}=L_{\mathrm{train}}(\theta^*).
\]

固定训练数据和随机种子，仅改变验证集，仍可能改变 \(\theta^*\)、`tau_target` 及后续 GECO 权重。

因此，G:995 的 `ZERO val split leakage into training control` 和 G:1073 的 `strictly_train_only_dense_ref_1step` 声明目前无法成立。

**关闭条件**

使用固定训练步数的 dense 最终权重，或完全由训练集决定的 dense 权重计算 `tau_fc_train_1step`。可以继续独立保留验证集选择的 checkpoint 用于评价和诊断。

同时需要使旧版 dense 缓存失效，避免继续复用由验证集选权重生成的参考值。

**P0-4 未关闭。**

---

## 二、P1 全项复审

| Pass 1 问题 | Pass 2 | 精确代码证据 |
|---|---|---|
| CF-JEPA 非有限 loss/grad 守卫 | PASS | A:619–628 |
| LeWM/Fork-JEPA 非有限守卫 | PASS | A:705–714 |
| NCII 双优化器非有限守卫 | PASS | G:795–799、824–852 |
| SPARTAN dense/sparse 非有限守卫 | PASS | G:949–964、1027–1042 |
| C-JEPA 非有限守卫 | PASS | G:1181–1196 |
| JEPA `best_sd` 初始化 | PASS | A:605–606、684–685 |
| NCII `best_sd` 及短训练保护 | PASS | G:719–720、857–859 |
| SPARTAN dense 初始权重及 sparse fallback | PASS | G:927–928、1000–1002、1065–1068 |
| C-JEPA `best_sd` 及短训练保护 | PASS | G:1114–1115、1202–1204 |
| GECO 先 clip 再 exp | PASS | G:1046–1048 |
| NCII slot 6 隔离未监督交互行 | PASS | G:771–781 |
| C-JEPA `p_slot` 乘 `has_pro_m` | PASS | G:479–484 |
| H5 新增 H5−H1 变化审计 | **部分关闭** | G:1284、1299–1300、1310–1311 |
| 默认缺 checkpoint 抛出异常 | PASS | A:795、824–828；G:1315、1342–1345、1362–1365、1382–1385 |
| 文档与实现一致 | **部分关闭** | A:10–12、642、739–742、876–881；G:18–23、995、1073 |

### P1-1｜非有限跳步后的控制状态

优化器更新守卫已经成立，但仍存在两个次级风险。

- G:1033–1048 在梯度范数非有限时跳过 `opt.step()`，却没有将 `step_ok` 改为 `False`，GECO EMA 和乘子仍可能更新。
- G:1197 的 C-JEPA `sch.step()` 无条件执行，即使该次 optimizer 更新已跳过。

此外，A:566 的 `optimizer_updates=steps` 记录计划更新数。发生跳步时，需要结合 A:651、751 的跳步计数解释实际更新预算。

### P1-2｜H5 审计仍存在可复现假阳性

三个模型逐步更新 proprioception 的实现均通过。

| 模型 | 递推证据 |
|---|---|
| NCII | G:278–306 |
| SPARTAN | G:399–415 |
| C-JEPA | G:538–550、580–582 |

但 G:1284 的新增审计值：

```python
h5_minus_h1 = float(
    (pr[:, :, 4] - pr[:, :, 0]).abs().max().item()
)
```

未使用 G:1282 已计算的 `valid_step_fut` 掩码。

实际 `ogbench_single_test.pt` 存在 **8 个无效 H5 分支位置**。

我使用该真实掩码构造了反例，使全部 760 个 H1/H5 共同有效分支的预测保持冻结，仅让无效分支变化。

| 检查方式 | 最大变化 | 判定 |
|---|---:|---|
| 当前 G:1284 全量计算 | 0.01 | 更新 |
| 仅共同有效位置计算 | 0.00 | 冻结 |

因此，新增字段能够发现全量 H1 后冻结，但仍可能由无效位置触发假阳性。

G:1297 的 `max_abs_delta_from_root` 也存在同类问题。

### P1-3｜NCII 与 C-JEPA 隔离

**NCII 通过。**

G:778–779 已明确执行：

```python
keep = keep.clone()
keep[:, 6, :] = mask_full[:, 6, :]
```

G:781–788 的 proprio NLL 使用完整有效上下文。G:807–823 的实体 nulling 监督路径保持隔离。

**C-JEPA 指定修复通过。**

G:481–482 已正确将编码后的 `p_slot` 乘 `has_pro_m`，G:549–550、1165、1178 也分别屏蔽状态更新和监督。

需注意 G:496–506 仍会添加时间位置编码，因此零化 proprio 内容并不等于从 Transformer 注意力中删除该槽位。

### P1-4｜文档一致性

Pass 1 指出的验证曲线文档问题基本关闭。A:10–12 已改为记录原生验证损失，实际实现见 A:642、739–742。

仍有三处表述需要收紧：

- A:12 提到 val/test probes，但 A:878–881 仅计算 test probes。
- G:18–21 对所有模型统一宣称 5,000 次 optimizer updates，未准确区分 NCII 的实际双优化器调用次数。
- G:995、1073 的严格 train-only 声明与前述间接验证集依赖冲突。

---

## 三、最终剩余 P0 阻断项

| 编号 | 必须关闭的问题 | 位置 |
|---|---|---|
| **P0-1** | checkpoint 预算已动态读取，评价端仍缺少预算字段交叉核验，dense 实际调用次数存在缺失回退 | G:1078、1347–1351、1367–1371、1387–1391 |
| **P0-4** | 验证集选择 dense 权重后计算训练参考损失，间接影响 GECO 和后续 sparse 参数更新 | G:965–975、982、996、1026、1046–1048 |

**审计边界：** 本次完成了两个文件的静态调用链复审、24 个真实数据文件的掩码检查、独立 5,000 步采样哈希回放及 H5 假阳性反例验证。Python 沙箱启动失败，沙箱外执行审批请求也未成功，因此未独立重跑 PyTorch `verify`。你提供的三项零差异结果作为已有运行证据引用。审计时尚未发现这两个文件对应的 Stage 65d 基线训练 checkpoint，未进行实际 checkpoint 往返验证。

**最终结论维持 FAIL。P0-2 和 P0-3 可以正式销项。P0-4 的验证集间接依赖具有明确的训练控制路径，足以单独阻断本次严格协议验收。**