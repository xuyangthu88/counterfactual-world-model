VERDICT: FAIL

**四个 JEPA 基线的默认更新预算正确，三个图边基线的 H5 本体感觉递推修复均已实际实现。但尚不能通过严格的实验协议审计。**

存在 **4 类 P0 阻断项**，涉及实际采样覆盖、Fork-JEPA 无效帧污染、SPARTAN 训练协议和预算记账。

本次仅进行只读审计，未修改任何代码、数据或 checkpoint，未评审主方法架构及档位 A/B 消融。

以下使用文件简称标注精确行号：

| 简称 | 文件 |
|---|---|
| A | [aligned_baselines_s65d.py](whatif/stage65d/aligned_baselines_s65d.py) |
| G | [graph_edge_baselines_h5fix_s65d.py](whatif/stage65d/graph_edge_baselines_h5fix_s65d.py) |
| R | [ablation_loss_s65.py](whatif/stage65/ablation_loss_s65.py) |
| T | [train_and_eval_s65.py](whatif/stage65/train_and_eval_s65.py) |
| O | [graph_edge_baselines_s65.py](whatif/stage65/graph_edge_baselines_s65.py) |

---

## 1. 更新预算与梯度累积 — FAIL

### 1.1 默认训练预算核算

参考协议见 R:139–150、188–189、219–256。八域平衡采样实现见 `stage63/train_and_eval_s63.py:96–110`。

| 模型 | Updates | 每域 BS | 累积 | Roots/update | 总 root draws | 结论 |
|---|---:|---:|---:|---:|---:|---|
| 参考协议 | 5,000 | 8 | 2 | 128 | 640,000 | 对照 |
| CF-JEPA | 5,000 | 16 | 1 | 128 | 640,000 | PASS |
| LeWM | 5,000 | 16 | 1 | 128 | 640,000 | PASS |
| Fork-JEPA matched | 5,000 | 16 | 1 | 128 | 640,000 | PASS |
| Fork-JEPA lam1 | 5,000 | 16 | 1 | 128 | 640,000 | PASS |
| NCII H5-fix | 5,000 外层更新 | 8 | 2 | 128 | 640,000 | 有条件通过 |
| SPARTAN dense | 5,000 | 8 | 2 | 128 | 640,000 | 单阶段通过 |
| SPARTAN sparse | 5,000 | 8 | 2 | 128 | 640,000 | 单阶段通过 |
| C-JEPA H5-fix | 5,000 | 8 | 2 | 128 | 640,000 | PASS |

**逐项代码证据**

- CF-JEPA：A:74–87、435–439、483–497。
- LeWM/Fork-JEPA：A:88–138、553–572。
- NCII：G:668、692–700、752–758、783–791。
- SPARTAN：G:819、836–857、895–917。
- C-JEPA：G:956、971–975、1029–1035。

上述训练循环中的梯度累积除数、清梯度位置及梯度裁剪位置均基本正确，未发现将 `grad_accum=2` 误计为两倍 root draws 的问题。

### P0-1：图边优化器预算及结果元数据不严格一致

**位置：G:686–695、761–791、819–829、878–886、942–950、1200–1207、1223–1240。**

NCII 实际使用两个优化器：

- `opt_f.step()` 执行 5,000 次。
- `opt_h.step()` 从第 600 步开始，执行 **4,401 次**。
- 合计 **9,401 次 optimizer.step() 调用**，共享同一批 root draws。

SPARTAN 完整流程执行：

- Dense reference 5,000 次更新。
- Sparse GECO 5,000 次更新。
- 合计 **10,000 次更新、1,280,000 root draws**。

此外，G:1204–1205 将最终 JSON 硬编码为 `5000/128`，即使通过 `--steps` 改变训练预算，也会报告相同数字。

G:825–828 还会无条件复用已有 dense checkpoint，未核验 seed、steps、batch、数据版本和归一化统计。

**必须修复**

分别记录外层更新次数、各优化器更新次数、辅助参考模型预算及完整流程预算。最终 JSON 必须从实际 checkpoint 读取并核验，禁止无条件复用不匹配的 dense checkpoint。

---

## 2. Fork-JEPA 分叉环境步与监督覆盖 — FAIL

### 2.1 训练集可用环境步 — PASS

我直接读取并复算了 `data/stage65` 八个训练文件中的 `valid_step_fut` 和 `exec_len_fut`。

| 分支 | 有效 blocks | 有效 native steps |
|---|---:|---:|
| k=0 factual | 327,507 | 1,637,535 |
| k=1 fork | 327,328 | 1,636,640 |
| k=2 fork | 327,323 | 1,636,615 |
| **分叉合计** | **654,651** | **3,273,255** |
| **全部合计** | **982,158** | **4,910,790** |

A:144–181 的计算正确，与实际数据一致。

这里采用完整有效 block 的计数定义，符合 `stage59/official_envs_s59.py:764–766`。若统计提前终止时已执行的部分动作，分叉还包含 451 个 native steps，当前协议未将这些部分 block 纳入监督。

### P0-2：可用训练集一致，实际采样覆盖不完全一致

**位置：R:188、231–233；A:441、455–459、560–562。**

参考训练使用：

```python
rng_batch = np.random.default_rng(int(seed) + 10007)
```

对齐基线使用：

```python
rng_batch = np.random.default_rng(int(seed) + 30007)
```

且参考协议采用两次每域 8 条采样，Fork-JEPA 采用一次每域 16 条采样。

我按照 NumPy 默认 PCG64 采样算法独立回放了默认 `seed=6501` 的 5,000 步索引序列，参考回放的 SHA256 与 `results/stage65/trained_weight_audit_s65.json:3–5` 留档完全一致。

| 默认采样回放 | 参考协议 | Fork-JEPA 两变体 |
|---|---:|---:|
| 总 root draws | 640,000 | 640,000 |
| 不重复 roots | 65,532 | 65,530 |
| 未抽到 roots | 4 | 6 |
| 抽中 roots 对应的不重复有效分叉步 | 3,273,055 | 3,272,955 |
| 含重复采样的有效分叉步 | 31,965,220 | 31,964,525 |

因此：

- 相同训练数据池：**成立**。
- 相同更新和 root draw 预算：**成立**。
- 完全相同的实际分叉访问记录：**不成立**。

A:459 的 `matched_to_ab_v92_no_inv_forked_env_steps` 直接由 `use_fork` 设置，没有验证实际采样索引。

**必须修复**

若要声明实际访问完全一致，基线需复用参考协议的采样种子、微批采样顺序，将两次每域 8 条采样合并为 128 roots，并核验索引哈希。否则应将声明严格限定为相同的可用分叉数据池与更新预算。

### 2.2 采样与监督口径

A:256–275、291–313、319–336。

- 每个 root 的三个分支各抽一个四帧 clip。
- `L_pred/L_sig/L_look` 使用 `3B=384` 个 clip。
- `L_fork` 展开全部三个分支、五个 horizon，覆盖三种分支配对。
- `lam_fork` 分别为 0.01 和 1.0，配置及实际传递正确。

实际数据的所有分支 H1 均有效，且 `valid_step_fut` 满足连续有效前缀，因此当前 `starts` 随机抽取逻辑在这批数据上成立。

但训练集存在 **82 个仅剩一个有效分支的 root-horizon 组合**，其中 67 个属于分叉分支。这些位置没有有效配对，无法获得 `L_fork` 监督。它们仍可进入 clip 采样。

因此也不能将全部有效分叉步描述为全部逐一获得 `L_fork` 监督。

---

## 3. Fork-JEPA 梯度、掩码与 Frozen Ridge — FAIL

### 3.1 梯度通路 — PASS

| 检查项 | 证据 | 结论 |
|---|---|---|
| `L_pred` 双侧梯度 | A:291–293 | PASS |
| `L_sig` 编码器梯度 | A:295–301 | PASS |
| `L_look` 前驱及后继梯度 | A:308–312 | PASS |
| `L_fork` 预测侧梯度 | A:319–322、328–336 | PASS |
| `dh_true` stop-grad | A:323–329 | PASS |
| 配对有效性 AND 掩码 | A:326–334 | PASS |
| 两种 λ 实际参与总损失 | A:336、528–531、563–568 | PASS |

重点追踪了 `rollout_jepa_grouped_s65` 的完整继承调用链：

- `stage65/baselines_s65.py:25–66`
- `stage59/fork_jepa_s59.py:61–70`
- `stage56/fork_jepa_s56.py:63–71`
- `stage55/fork_jepa_s55.py:311–356`

上述 rollout 均没有 `@torch.no_grad()`，且递推中的 `h_next` 没有 detach。异构历史分组后的索引写回也保留 PyTorch 自动微分通路。

**没有发现 `L_fork` 被意外整体截断的漏洞。**

### 3.2 SIGReg 缩放 — PASS

`stage55/fork_jepa_s55.py:64–72` 内部已经乘以实际 batch 数量。A:295–301 使用 `128/n_d` 校正，与 `stage63/baselines_s63.py:372–379` 一致。

| 模型 | 每域实际 clip 数 | 校正系数 |
|---|---:|---:|
| LeWM | 16 | 8 |
| Fork-JEPA | 48 | 128/48 |

系数运算正确。需要保留一个统计口径说明，48 个 clip 来自 16 个根样本的相关分支，其独立样本量仍受根样本数量限制。

### P0-3：`valid_step_fut` 在 BatchNorm 之后才生效

**位置：A:319–332；`stage55/fork_jepa_s55.py:143–158、226、238、278–301、342–352`。**

当前实现：

```python
with torch.no_grad():
    h_true_seq = model.encode_obs(obs_fut, obs_mask, dom_id).detach()
```

编码器 projector 和预测 projector 均包含 `BatchNorm1d`。

训练期间：

1. 全量 `obs_fut` 进入目标编码器，包括无效及终止后帧。
2. 全量分支进入预测递推，包括已经终止的分支。
3. BatchNorm 已经完成跨样本统计及 running statistics 更新。
4. 最后才通过 `vp` 排除无效配对。

`torch.no_grad()` 只能关闭梯度记录，不能冻结训练态 BatchNorm 的统计更新。

实际训练集有 **882 个无效未来 block**。默认 Fork-JEPA 采样回放中，共出现 **8,781 次无效 block**。

这意味着无效位置虽然没有直接进入最终加权损失，仍然能够通过 BatchNorm 改变有效位置的表示及梯度。

**必须修复**

目标编码仅处理有效位置，预测递推按 horizon 筛选仍有效的分支，再将结果写回。需要同时验证无效位置扰动不会改变有效位置的输出、梯度及 BatchNorm 统计。

### 3.3 Frozen Ridge — 静态 PASS

证据：A:345–415、606–612、615–624。

- 实际使用 `FrozenRidgeStateDecoderS63`，没有单独定义文档中提及的 `FrozenRidgeStateDecoderS65D`。
- 只接收 `train_data`，每域最多 2,048 个 roots。
- 使用 H1/H3/H5 的 measured 和 predicted latent。
- Fork-JEPA 使用三个分支，LeWM 使用 factual 分支。
- 使用 `@torch.no_grad()`、`eval()` 和 `requires_grad_(False)`。
- A:611–612 比较完整 `state_dict` 并断言 drift 为零。

未发现 Ridge readout 向 backbone 回传或使用验证、测试数据的路径。

**0 backbone drift 的保护逻辑成立，但尚未取得本次训练 checkpoint 的实际 drift 数值。**

---

## 4. 图边基线 H5 本体感觉修复 — 核心修复 PASS，协议仍有阻断

实际数据确认八个域中七个具有 proprioception，PushT 不具有该角色。`role[:,6,3]` 在当前数据上正确。

| 检查项 | NCII | SPARTAN | C-JEPA |
|---|---|---|---|
| 原冻结漏洞 | O:1268–1296 | O:1579–1592 | O:748 |
| 新预测头 | G:142–147 | G:303–304 | G:424–428 |
| 预测槽位 | G:203，slot 6 | G:338，slot 6 | G:514，slot 7 |
| 训练目标 | G:720–757 | G:844–853、904–913 | G:1002–1029 |
| `has_pro` | G:234、708 | G:356、847、907 | G:492、984 |
| 多步更新 | G:264–276 | G:373–385 | G:515–550 |
| 原冻结漏洞修复 | PASS | PASS | PASS |

G:64–79 的 `pro_del_sd` 和 G:83–110 的 `dpro_tgt` 构造正确，使用真实上一时刻 proprioception 计算差分，并过滤无效 transition。

### 4.1 NCII nulling/direct_null

G:254–262、762–784。

- `direct_null` 仍然只调用实体 `f_out`。
- `delta_nll` 仍由实体输出构造。
- `mov` 和 `w_mi` 排除了 proprio receiver。
- `f_out_pro` 没有直接进入实体 nulling 标签或 direct_null 分数。

**直接干扰检查通过。**

存在一个 P1 风险。G:737–746 在 warmup 后，会让 proprio receiver 使用 `learned` 交互掩码，但 G:778–783 的交互监督仅覆盖 movable receiver。由此，slot 6 的 masked proprio NLL 依赖没有直接接受该行监督的交互预测。

### 4.2 SPARTAN GECO

### P0-4：`tau_target` 与 `loss_dyn` 聚合口径不一致，且验证损失进入训练控制

**位置：G:637–665、866–873、885–886、909–921。**

单步参考损失采用各域等权平均：

\[
\tau_{\mathrm{ref}}=\frac18\sum_d\frac{N_d}{D_d}
\]

训练损失采用混合 batch 内的节点数量加权：

\[
L_{\mathrm{dyn}}=\frac{\sum_d N_d}{\sum_d D_d}
\]

实际数据每个 transition 的 movable 节点加 proprio 节点数量分别为：

| 域 | 有效监督节点数 |
|---|---:|
| Fetch Push / Slide | 3 |
| OGBench Single | 3 |
| OGBench Double | 4 |
| PushT | 2 |
| CW Pushing / Picking | 5 |
| CW Stacking2 | 6 |

因此两种聚合不能保证相等。加入 proprio 后，该差异仍然存在。

此外，G:886 使用：

```python
tau_target = max(
    float(dense_ck['tau_fc_train_1step']),
    float(dense_ck['tau_fc_val_1step'])
)
```

G:921 随后利用该值更新 `lam_geco`，进而改变后续稀疏损失权重。

虽然 `tau_target` 作为减法常数本身没有直接梯度，但验证损失存在影响后续 optimizer 更新的路径。

原 Stage 65 的 O:168、1601–1626、1751–1755、1774–1787 也采用了这一口径。继承原实现仍然无法满足本次严格的 train-only 要求。

**必须修复**

统一 dense reference 和 sparse training 的损失聚合分母，使用严格 train-only 的 GECO 参考统计。验证集保留用于独立 checkpoint 选择与诊断。

### 4.3 C-JEPA

G:403、449–453、474、513–519、549–551、986–1029。

官方预测器 `cjepa_official_predictor.py:379–390` 明确排除最后两个槽位参与随机 masking。

九个槽位的索引正确：

- 0–6：entity slots。
- 7：proprio。
- 8：action。

训练时使用 H1 加一个随机 H2–H5，推理时完整五步递推，历史窗口索引正确。

P1 风险：G:451 的 `p_slot` 没有乘 `has_pro`。PushT 的 proprio 损失和状态更新已被屏蔽，但仍保留一个可参与注意力的 proprio token。

---

## 5. 数据泄漏与原文件保护 — 部分 PASS

### 数据切分 — PASS

我只读检查了全部 24 个 `train/val/test` 数据文件。

- 每域分别为 8,192 / 256 / 256 roots。
- 八域共 65,536 / 2,048 / 2,048 roots。
- 所有域内的 train–val、train–test、val–test `ep_seed` 交集均为零。
- 外部基线与图边基线均调用 T:63–67 的统一加载器。

归一化路径：

- JEPA：A:184–221、426–428、533。
- CF-JEPA：A:468，`stage63/baselines_s63.py:127–178`。
- 图边：G:64–79、1232–1234，O:195–220。

均为 train-only。

### 需要明确区分的评价路径

1. **SPARTAN 验证集参与 GECO 控制**，见 P0-4。
2. **M-ID / M-ID-DELTA 探针使用测试集内部拟合半集**。A:726–728、T:83–112、125–160。拟合与评分 episode 相互隔离，但不能宣称所有辅助 readout 都只在 train 上拟合。该路径未发现反向污染训练 backbone。
3. **CF-JEPA Eq.6 hindsight** 显式读取 factual H1 真值。见 A:717–722、T:264–269、`stage65/baselines_s65.py:120–124`。该结果必须保持 hindsight 标识，不能作为严格 prospective 结果解释。

### 原文件保护 — PASS

- A:71、517–523、614–624、739–740。
- G:61、815、825、876、952、1053、1212–1213。

所有目标输出均位于 `results/stage65d/`。

原 checkpoint 通过 R:453–460、T:646–652 只读加载。未发现向原 `results/stage65/` 或主方法 checkpoint 写入的调用路径。

---

## 6. 运行时稳定性与 checkpoint — 存在 P1 风险

### 通过静态检查的项目

- 24 个切分文件的必要张量形状与训练代码匹配。
- 两个 OGBench 训练文件中额外的 `act_block_mask` 维度已由 A:212–215 处理。
- NCII/SPARTAN 的 45D raw action、50D node action、18D entity、24D proprio 维度匹配。
- C-JEPA 的 attention reshape、九槽位索引、历史更新形状匹配。
- A:517–523、615–624、629–642 的保存加载键名一致。
- G:807–815、942–952、1046–1053、1153–1189 的保存加载键名一致。

### 需要修正的 P1 项目

| 风险 | 位置 | 具体问题 |
|---|---|---|
| 非有限梯度无保护 | A:494–497、568–572；G:787–791、856–857、916–917、1033–1035 | 缺少 loss 和 gradient norm 的有限性检查，NaN/Inf 可能直接进入优化器 |
| 最佳 checkpoint 为空 | A:480、546、606；G:687、796–805、1040–1045 | 全部验证损失非有限时可能加载 `None`；NCII 少于 1,200 步、C-JEPA 少于 800 步也会触发 |
| GECO 指数溢出 | G:921 | `math.exp` 在 `np.clip` 之前执行，异常大的动态损失可能先导致溢出 |
| H5 修复验证存在假阳性 | G:1110–1132 | 仅检查 H1/H5 相对 root 的最大变化，H1 更新后冻结至 H5 也能通过 |
| 验证曲线文档与实际不符 | A:10–12、511、597–600 | 实际没有记录承诺的诊断性验证 `Passive_PosEff_R2` |
| checkpoint 缺失时静默跳过 | A:674–676；G:1154、1170、1186 | 可能生成缺少基线的部分评价结果 |

BF16 方面，NCII NLL 在 G:219–222 显式转换为 FP32，主要归一化分母与梯度累积逻辑合理。尚不能据此认证 CUDA 实际运行全程无 NaN 或精度问题。

---

## 最终阻断项汇总

| 编号 | 必须修复的问题 | 主要位置 |
|---|---|---|
| **P0-1** | 分离 NCII 双优化器、SPARTAN 双阶段预算，修复硬编码记账及未校验的 dense 缓存 | G:686–791、825–829、942–950、1204–1205 |
| **P0-2** | 实际采样覆盖不完全一致，必须实现逐根对齐或收窄数据对齐声明 | A:441、455–459、560–562 |
| **P0-3** | 无效未来帧在最终掩码之前污染训练态 BatchNorm | A:319–332；`fork_jepa_s55.py:143–158` |
| **P0-4** | GECO 参考损失聚合与训练不一致，验证损失可影响训练控制 | G:637–665、866–886、909–921 |

**审计边界：** 本次完成了静态调用链检查、真实数据文件核算和默认采样序列独立回放。由于 Python 执行权限受限，且审计时尚未发现上述 Stage 65d 基线的训练 checkpoint，未执行 CUDA 反向传播、完整 5,000 步训练或 checkpoint 往返测试。

**最终结论维持 FAIL。H5 冻结漏洞的代码修复可以确认，严格的预算、数据访问及训练隔离协议仍需完成上述 P0 修复。**