VERDICT: FAIL

**本轮只读审计未通过。** 两阶段策略、真实 HER 历史、物理参考动作及部分协议重构已经正确实现，但仍存在影响反事实信用分配、图条件策略、论文指标一致性和跨臂公平性的阻断问题。

本次仅审计指定的第 3、4 点。未修改任何文件，未评价世界模型主方法，未进入 Part 1 消融代码。已逐文件核对原 `whatif/stage65/` 下全部 17 个源文件，与当前 Git HEAD `0b046ec0` 内容一致。

以下使用文件简称标注精确行号。

| 简称 | 文件 |
|---|---|
| B | [block_cf_cappo_simple_s65d.py](whatif/stage65d/block_cf_cappo_simple_s65d.py) |
| E | [eval_control_aligned_s65d.py](whatif/stage65d/eval_control_aligned_s65d.py) |
| C | [collect_eval_manifests_s65.py](whatif/stage65/collect_eval_manifests_s65.py) |
| V | [eval_3protocols_s65.py](whatif/stage65/eval_3protocols_s65.py) |
| J | [baselines_s65.py](whatif/stage65/baselines_s65.py) |
| ENV | [official_envs_s59.py](whatif/stage59/official_envs_s59.py) |

## 一、六项审计总表

| 核查项 | 结论 | 主要发现 |
|---|---|---|
| 1. 历史 simple 与梯度隔离 | 部分通过 | 两项策略损失及真实 HER 正确，模拟 TD 下一状态图语义不一致 |
| 2. 显式有向图与两阶段接口 | FAIL | 出边聚合归一化轴错误，二跳矩阵受到截断和去对角处理 |
| 3. 物理参考动作与局部信用 | FAIL | 八域动作映射正确，但未剪枝时重复加入最优候选 |
| 4. Protocol 1 | FAIL | CEM 核心预算及双指标正确，OGBench 恢复目标存在错误，论文差异披露不充分 |
| 5. Protocol 2 | FAIL | 标准差来源错误、Table 16 首次尝试错误、严格终态统计存在漏洞 |
| 6. Protocol 3 与运行安全 | FAIL | 官方预算有偏差，实际优化预算不等，结果合并缺少一致性保护 |

---

## 二、第 1 项：历史两阶段 simple 忠实度

### 已通过的检查

**1. 已删除的损失项没有恢复。**

历史配置 [stage47_simple_ablation.py:34–38](whatif/cf_control/stage47_simple_ablation.py#L34) 的 `simple_pure_util` 明确设置：

- `clip_w=0`
- `path_w=0`
- `lam_topo=0`
- `lam_harm=0`
- `b_lcb=0`

历史解耦更新见 [stage46_loss_ablation.py:214–246](whatif/cf_control/stage46_loss_ablation.py#L214) 和 [cappo_v7.py:455–495](whatif/cf_control/cappo_v7.py#L455)。

当前 B:1783–1785、1814–1828 分别计算全部候选的意图权重和排除 hold 的连续动作权重。未发现旧版 harm、LCB、frontier、PPO `clip_anchor` 或 WM pathwise 优化重新进入损失。

B:1736–1742 的 `harmful_c` 是局部反事实剪枝判据，与历史 harm predictor 惩罚项没有混用。

**2. Actor 与 critic 参数隔离成立。**

- B:971–1004 分别创建 `actor_enc` 与 `critic_enc`。
- B:1012–1027 分别枚举参数。
- B:1425–1434 检查参数 ID 交集并建立独立优化器。
- B:1613–1626 在 Term 2 前冻结 critic，完成 actor 反传后通过 `finally` 恢复。

未发现 Term 2 对 critic 参数产生新增梯度污染。此前 critic 更新遗留的 `.grad` 可能仍然存在，但不会在冻结期间累积新的梯度。

**3. 真实 HER/TD 确实使用下一时刻历史。**

B:1304–1328 对三帧状态历史和两块动作历史分别构造当前窗口与右移窗口。B:2150–2169 在线保存 `obs_n` 历史。B:1850–1857、1871–1885、1893–1901 均重新计算真实下一状态图。

原 Stage 65 控制器 [block_cf_cappo_s65.py:425、445、452](whatif/stage65/block_cf_cappo_s65.py#L425) 的陈旧上下文问题，在真实经验路径中已经修复。

### P0-01　模拟 TD 下一状态图仍存在语义错位

**位置：B:1458–1488、1630–1675、1802–1809、1877–1885、2014–2029。**

真实状态下策略使用的动态图定义为：

\[
G_t^{dyn}=\hat E(x_t,A^0(x_t);\xi_t).
\]

模拟候选下一状态却直接采用执行候选动作期间的 `dg1`，同时复用根状态的 `z_kin`、`z_con`、`prior_g`，随后将其作为下一状态图输入目标 critic。

因此模拟 TD 与真实 TD 对同一类下一状态使用了不同的图条件定义。MPPI 终端价值也存在这一差异。

共享 \(\xi_t\) 评估兄弟反事实候选本身合理。问题发生在将这些结果作为下一状态价值函数的条件时。

**必须修复**：统一真实经验、模拟 Dyna 和 MPPI 终端价值的图条件语义。需要明确区分转移期间的边矩阵和下一决策状态的参考动作图，避免将二者直接等同。

另需注意，历史 Stage 46/47 的在线项实际为 DR-PPO，见 `stage46_loss_ablation.py:140–173`。当前采用 HER Twin-Q Actor-Critic Grounding，符合本次指定的重构目标，但 B:5–14 的历史忠实度表述应限定为保留两项策略优化原则。

---

## 三、第 2 项：完整有向图与结构化意图接口

### 已通过的检查

- B:228–235 按 `[target, source]` 建立完整边散射矩阵。
- B:343–349、485–495 合并运动学与接触边。
- B:566–579、759–764 返回完整的 `e_prob` 和 `e_prob_max`。
- B:870–909 在主模式中保留完整先验、动态边、二跳边及运动学矩阵的双向特征。
- B:913–924、972、993 实现两层关系注意力，边特征同时进入注意力分数与 value 投影。
- B:1037–1091、1155–1185 实现离散意图、条件连续动作和精确 hold 执行。

固定八域的意图槽位与 [causal_tdmpc_s60.py:56–67](whatif/stage60/causal_tdmpc_s60.py#L56) 一致。我额外检查了 640 个 P1/P2 清单起点，未发现对象或末端执行器槽位与实际角色冲突。

已有 [simple_cappo_verify_s65d.json:12–32](results/stage65d/simple_cappo_verify_s65d.json#L12) 显示三个测试域的动态边最大误差不超过 \(3.58\times10^{-7}\)。

这支持数值级一致性。B:2337–2354 使用的是三个域和 `1e-4` 容差，尚不足以证明八域、BF16 和 CUDA Graph 全部逐位一致。

### P0-02　出边邻域聚合归一化维度错误

**位置：B:927–930。**

当前实现：

```python
dg_col_sum = dg_mat.sum(dim=-2, keepdim=True).transpose(-1, -2).clamp_min(1.0)
m_out = torch.einsum('bji,bjh->bih', dg_mat / dg_col_sum, h)
```

由于 `dg_col_sum` 的形状已经变成 `(B,N,1)`，除法作用于矩阵行索引。在随后使用 `bji` 时，实际除以的是节点 \(j\) 的出度。

正确的出边聚合应满足：

\[
m_i^{out}
=
\frac{\sum_j A_{ji}h_j}
{\max(1,\sum_j A_{ji})}.
\]

例如节点 0 分别向节点 1、2 发出权重 0.8 的边，其他边为零。正确结果为 \(0.5(h_1+h_2)\)，当前实现得到 \(0.8(h_1+h_2)\)。

**必须修复**：按源节点对应的列归一化，或先转置邻接矩阵再按行归一化。增加非对称图的手算单元测试。

### P0-03　完整 \(A_{dyn}^2\) 的实现与声明不一致

**位置：B:898–908。**

```python
dg2 = torch.matmul(dg_mat, dg_mat).clamp(0.0, 1.0) * eye_mask
```

此处同时截断超过 1 的二跳路径和，并删除全部对角回路。

这会丢失部分二跳强度及双向反馈信息。若严格要求完整矩阵平方，当前实现不满足。

**必须修复**：保留真实矩阵平方，或者明确将现有特征定义为截断、去自环的二跳邻接矩阵，并同步修正协议声明。

**附加边界**：B:842–846、883–887、933–935 和 1006–1010 使用固定槽位。注意力核心具有置换等变结构，但完整策略的任意节点置换等变性尚未得到证明。当前有效掩码也没有动态结合 `g_ctx['valid']`，在固定八域中暂未观察到实际错误。

---

## 四、第 3 项：物理参考动作、反事实优势及局部信用

### 1. 八域物理参考动作通过

| 官方环境 | 动作空间 | 审计结论 | 实现位置 |
|---|---|---|---|
| FetchPush、FetchSlide | 4D | 零位移有效，夹爪通道由官方环境锁定 | B:133–134 |
| OGBench Single、Double | 5D | 位置、偏航及夹爪均为相对增量，零动作正确 | B:133–134 |
| PushT | 2D | 正确还原当前 agent 绝对坐标 | B:136–138 |
| CW Pushing、Picking | 9D | 正确使用槽位 1、2、3 的三指绝对位置 | B:140–155 |
| CW Stacking2 | 9D | 正确使用槽位 2、3、4 | B:140–155 |

官方源码交叉核查：

- Gymnasium Robotics `fetch_env.py:85–103`，`push.py:178`、`slide.py:177`。
- OGBench `manipspace_env.py:114–116、158–160、369–385`。
- [PushTEnv.step():109–138](work/stage7/upstream/pusht/diffusion_policy/env/pusht/pusht_env.py#L109)。
- CausalWorld `envs/robot/action.py:35–37、108–116`，`trifinger.py:334–360`。

只读复算原始观测与图状态转换后，PushT 最大差异约 \(4.84\times10^{-8}\)，CW 最大差异约 \(2.38\times10^{-8}\)。CW 的归一化 z-dither 对应约 \(5\times10^{-5}\) 米，足以避开初始位置的默认 `np.isclose` 判据。

该结论覆盖参考动作的坐标语义。未重新执行动态模拟器漂移测试。

### 2. 参考锚定优势与掩码通过

B:1712–1716 明确将 hold 放置在候选 0，并共享同一根条件。

B:1757–1760 实现：

\[
\Delta_k=Q_k-Q_0,\qquad
\hat\Delta_k=
\operatorname{clip}
\left(
\frac{\Delta_k}{\max(0.05,\sqrt{\operatorname{mean}(\Delta^2)})},
-4,4
\right).
\]

对有限 Q 值严格保持 \(\hat\Delta_0=0\)，没有重新中心化。

B:188–221 的分块掩码互斥且全覆盖。B:1721–1734 的局部替换与差分公式正确。B:1763–1765 的 `softmax × C` 保证分量权重算术平均为 1。

注意，各分量所覆盖的坐标数量不同，因此展开后的坐标权重均值不必为 1。

### P0-04　未剪枝时重复加入最优候选，改变 Boltzmann 目标分布

**位置：B:1736–1755、1758–1772、1783–1789。**

```python
a_prune = torch.where(do_prune.unsqueeze(-1), a_prune_raw, a_star)
```

当 `do_prune=False`，`a_prune` 就是原来的 `a_star`。后续仍然无条件追加该候选。

后果包括：

- 最优 active 动作被重复计入 softmax。
- 对应意图和连续动作获得额外概率质量。
- RMS 分母随重复候选改变。
- hold 的竞争权重受到影响。
- Dyna 随机候选采样也受到影响。

尤其在所有局部分量均为负、全部为正或没有显著贡献时，都会出现该问题。

**必须修复**：仅让真正发生剪枝的候选参与 RMS、Boltzmann 权重、熵统计及 Dyna 采样。未剪枝样本应屏蔽额外候选。

### 消融开关核查

B:849–869、1396、1473–1488、1720–1781、2058–2066 的开关确实生效。

但 `use_a0_credit=False` 仍然保留 hold 候选、参考动作均值锚定及 MPPI 的显式 hold；B:1775–1780 的 LOO 还包含 hold。该消融只能解释为移除参考锚定优势和局部信用组合机制，不能解释为完全移除 \(A^0\)。

---

## 五、第 4 项：Protocol 1 与 Fork-JEPA 对齐

已直接核对 `fork-jepa.pdf` 第 5 页 §4.1、第 16 页 Appendix B.3、第 20–21 页 Appendix E.1/E.5。

### 已通过的检查

| 项目 | 结果 | 行号 |
|---|---|---|
| P=300、E=30、H=5 | 正确 | E:222–228 |
| PushT 30 次，其余 10 次 | 正确 | E:250 |
| 每次执行一个五步块 | 正确 | E:285–309、342 |
| 25-step 目标 | 正确 | C:201–223、258–280、314–341 |
| 10-block / 50-step 上限 | 正确 | E:223、285–288 |
| 达标后继续执行 | 正确 | E:352–360 |
| 首次达到与严格终态双指标 | 正确 | E:363–384 |
| 官方终态成功率和累计回报 | 聚合方式正确 | E:342–350、371–394 |

我检查了全部 256 个 P1 清单起点，每个目标动作序列均为 5 个动作块、每块 5 步。

### 0.0 parity 的证据范围

V:197–237 实现 Vanilla CEM。V:657–681 使用独立参考更新方程测试，已有 [cem_alignment_s65.json:2–7](results/stage65/cem_alignment_s65.json#L2) 记录 I=10 和 I=30 的最大误差均为 0.0。

但需要限制声明范围：

- V:665 的测试动作维度固定为 4。
- V:676 测试使用 `clamp_eval=False`。
- E:306 实际使用 `clamp_eval=True`。
- [verify_stage59.py:65–70](whatif/stage59/verify_stage59.py#L65) 明确说明每轮重新设种子与 upstream 持续 RNG 有差异。

可以确认已有测试中的 CEM 更新方程达到 0.0 parity，不能据此宣称八域端到端执行完全一致。

### P0-05　OGBench 恢复后官方物理目标与记录目标可能不一致

**位置：E:265、342–350，C:63–104。该问题同时影响 Protocol 2。**

C:70–73 设置 `_cur_goal_ob` 和 `_last_goal`，紧接着调用：

```python
mujoco.mj_resetData(u._model, u._data)
```

该操作重置 MuJoCo 数据，包括 mocap target。之后只恢复 qpos、qvel 和动作历史，没有恢复对应的目标 mocap 位姿。

官方 OGBench `cube_env.py:608–609、637–638、709–728` 明确表明，实际成功判据读取：

```python
self._data.mocap_pos[self._cube_target_mocap_ids[i]]
```

其 `env.py:212–219` 的 `set_state()` 仅恢复 qpos 和 qvel。

因此即使 manifest 中的目标观测能够回放一致，官方 `success`、reward 和提前终止仍可能依据错误的物理目标计算。

**必须修复**：在 Stage65d 的恢复适配层同步恢复物理 target mocap 与目标观测，并重新验证受影响的 P1/P2 清单。无需修改原 Stage 65 文件。

### 论文披露问题

E:12–19、426–435 将 Fork-JEPA Appendix E 描述为明确规定成功早停，措辞过强。原文 E.1 写的是终点距离判据，E.5 给出了不同终止时刻的执行案例。

此外，原文 B.3 使用 50 个共享开发回合和三个训练种子。当前默认每域 32 个清单起点，且 PushT 的 32 个起点来自 5 条源轨迹。

双指标方案合理，但必须披露其早停解释、样本数量、源轨迹复用和跨域物理容差属于本实验的适配设置。

---

## 六、第 5 项：Protocol 2 与 CF-JEPA 对齐

已直接核对 `cf-jepa.pdf` 第 28 页 §4.4、第 51–53 页 Appendix C，以及第 55 页 Table 16、Table 17。

### 已通过的检查

- E:476–509 正确实现 256 候选、32 精英、4 轮、首轮均匀分布、后续截断高斯、标准差下限 0.01 和全程最优候选。
- E:610–618、699–708 已将每次尝试独立成功率与累计 OR 分开。
- E:628–645 正确执行 H=1、连续 3 次向 `x_goal_h1` 重规划。
- E:661–689 的 H3 目标递减规划仅作为次级结果。
- E:561–585、592–595、631–634 已实现 `semantic_hold_a0` 对照。

### P0-06　标准化 RMS 使用了错误的统计总体

**位置：C:399–403，E:501–502、555–559、580–582、611–615、653–655。**

CF-JEPA Appendix C 第 53 页明确要求使用：

> each coordinate's standard deviation over factual outcomes of the evaluation cohort.

当前实现却从训练集 factual 分支的全部未来时刻计算标准差：

```python
d_tr = torch.load(DATA_S65 / f'{dom}_train.pt', ...)
p_tr = d_tr['ent_fut'][:, 0, :, oi, :3]
obj_pos_std = p_tr.std(dim=0).clamp_min(1e-3)
```

并且没有按 `valid_step_fut` 过滤。

**已从实际清单复算出改变成功判定的实例。**

`fetch_push`，`event_id=1`，使用同一事实终点与 H1 目标：

| 标准化方式 | RMS | 判定 |
|---|---:|---|
| 当前 manifest 训练集标准差 | 0.1582 | 成功 |
| 当前域 48 个 factual H1 终点的总体标准差 | 0.8343 | 失败 |

该错误同时改变 CEM 搜索代价和最终成功率。

**必须修复**：统一从预先固定的评估 cohort factual outcomes 计算评分尺度，并供所有比较臂共享。明确零方差坐标的处理方式，特别是 PushT 恒为零的 z 坐标。

### P0-07　Table 16 第一次尝试已经加入残差

**位置：E:588–605、174–209，J:96–101、115–124。**

论文第 53 页明确规定，两个比较臂的第一次尝试均使用训练好的 factual predictor，后续尝试才由 CF 臂加入上一次尝试的观测残差。

当前 `att=0` 使用：

```python
cf_mode='prospective'
```

而 J:97–101、117–119 会在有效历史长度至少为 2 时计算并加入上一转移残差。

实际检查的 384 个 P2 事件均具备完整历史，因此第一次尝试使用了残差修正路径。

另外，E:531、598–604 只对 `eq6_hindsight` 后缀启用同事件上一次尝试残差。普通 `prospective` 臂每次恢复相同历史，不能构成论文中的纯 factual predictor 对照。

**必须修复**：明确区分 factual、同事件 retry residual 和连续 replanning residual 三种推理路径。Table 16 首次尝试必须共享无残差预测，后续使用真实独立尝试的结果。

### P0-08　Table 17 未完成三步的事件仍计入严格三步主指标

**位置：E:645–659、709–723。**

代码遇到真实 `term/trunc` 会中断，随后无条件执行：

```python
rp3_t17_std.append(float(rms_t17 < 0.2))
```

这允许仅执行一个或两个块，甚至最后一块不足五步的事件被计为严格三步成功。

One-shot 和 retry 也存在记录短块后继续直接计入主指标的问题，见 E:577–585、607–623。

**必须修复**：在不违反官方终止规则的条件下，预先定义不完整轨迹的统计处理和分母，同时单列实际结束状态指标。严格三步主指标不能直接混入未完成三步的结果。

### Table 17 残差传递专项核查

这里需要区分两个层次。

- ENV:587–596、683–693、704–711 确实更新真实观测和执行动作历史。
- E:636–645 重新读取这些历史。
- J:97–101 确实计算真实观测减去预测值的残差。
- J:117–119 确实将残差加到下一次候选预测。

因此**真实执行结果确实进入后续 CF-JEPA 重规划**。

但 J:98–100 仅使用右移窗口中剩余的两帧重新预测上一转移，而 J:104–115 的原始决策预测可以使用三帧上下文。两次预测不保证相同。严格声称传递上一决策的原始预测误差，需要缓存上一动作的 factual prediction 或验证重计算等价。

### 目标非平凡性与披露

我按照现有 RMS 公式直接复算了全部 H1 目标的初始距离。

| 域 | 未执行动作前已经满足 RMS < 0.2 |
|---|---:|
| FetchPush | 17/48 |
| FetchSlide | 25/48 |
| OGBench Single | 16/48 |
| OGBench Double | 17/48 |
| PushT | 4/48 |
| CW Pushing | 8/48 |
| CW Picking | 2/48 |
| CW Stacking2 | 5/48 |
| **合计** | **94/384，24.48%** |

这是初始位置检查，不能替代实际 hold rollout 的成功率。

C:445–448、523–526、599–603 按 factual 与备选分支间差异选择目标，并检验 H3 位移，没有保证 H1 目标在初始成功区域之外。

E:752–756 已披露确定性模拟器与论文扰动条件的差异，但缺少上述目标筛选、标准化来源、事件数量以及初始成功率的披露。论文还包含无扰动条件，当前描述也应准确反映该事实。

---

## 七、第 6 项：Protocol 3 官方指标、预算和运行时安全

### 1. 官方指标聚合路径

B:2206–2238 的终态成功率、累计回报和最终 fractional success 聚合逻辑基本正确，没有用历史最大成功替代终态成功。

| 基准 | 核查结果 |
|---|---|
| FetchPush、FetchSlide | ENV:653–659 正确读取官方 dense reward 与 `is_success` |
| OGBench Single、Double | ENV:661–665 正确读取官方 reward 与 `info['success']` |
| PushT | `official_py310_worker_s62.py:82–99` 正确读取官方 reward 和 done |
| CW 三域 | `official_py310_worker_s59.py:159–175` 正确读取 fractional success，`>0.9` 与官方 `base_task.py:636–664` 一致 |

但八域的 `official_final_frac_mean` 不具有完全相同的官方定义。

Fetch 和 OGBench 使用二值成功代理，PushT 使用归一化 reward，CW 才直接使用官方 fractional success。跨域平均必须明确这些语义差异。

### P0-09　官方基准执行预算与原生评价口径未完全一致

**OGBench Double**

- ENV:87–96 将最大步数设置为 400。
- ENV:685 在该预算处主动截断。
- 本地官方 OGBench 1.2.2 的 `manipspace/__init__.py:39–46` 注册 `cube-double-v0` 的上限为 **500**。
- 官方 `ogbench/utils.py:177–185` 确认 `cube-double-play-v0` 映射到该环境。

因此当前提前截短了 100 个原生步。

**PushT**

- ENV:92 及 `official_py310_worker_s59.py:106` 使用 250 步。
- 本地官方 [pusht_lowdim.yaml:17](work/stage7/upstream/pusht/diffusion_policy/config/task/pusht_lowdim.yaml#L17) 和 `pusht_image.yaml:25` 使用 300 步。
- 官方 `pusht_keypoints_runner.py:244–269` 使用原生轨迹最大奖励作为 `mean_score`。

当前累计 return 作为辅助统计有效，但不能直接等同于官方 PushT 分数。B:2215–2216 的最大 fractional 指标只读取每块末端，也可能错过块内峰值。

**CausalWorld**

官方 `causalworld.py:422–430` 使用 `_episode_length > _max_episode_length` 判断结束。当前 worker 在 `step_count >= max_steps` 时自行截断。必须明确固定预算与原生 done 的边界差异。

**必须修复**：在 Stage65d 控制评价层统一、记录并验证各域实际原生预算和官方评分方式。保留统一的辅助指标，同时区分官方原生指标。

### P0-10　跨臂控制器预算只有名义一致

**位置：B:1473–1482、1715–1745、1814–1828、1860–1902、2134–2141、2172–2185、2266–2280。**

默认配置下的实际预算为：

| 项目 | 完整 CF 臂 | 无 A0 信用臂 | SAC-HER |
|---|---:|---:|---:|
| 离线训练步 | 600 | 600 | 600 |
| 在线回合 | 128 | 128 | 128 |
| 在线 `train_step` 调用 | 3,072 | 3,072 | 3,072 |
| 在线 critic 优化步 | 3,072 | 3,072 | 3,072 |
| **在线 actor 优化步** | **4,608** | **4,608** | **3,072** |
| 单次 CF 每状态候选评分数 | 23/24 | 17 | 0 |
| 测试 MPPI | 128×4，H=3 | 128×4，H=3 | 未执行 |

原因是奇数更新执行两次 Boltzmann actor 优化，偶数更新执行一次真实经验 actor 优化。

此外：

- `full_directed` 还额外执行一次参考动作图查询。
- B:2134–2139 的模型探索只对有 WM 的臂启用。
- B:2182–2185 将 SAC-HER 的纯策略结果复制到 MPPI 字段。
- B:2272–2279 仍向所有比较臂输出统一 MPPI 和 CF 预算描述。

**必须修复**：区分环境交互、actor 更新、critic 更新、候选评分及推理预算。要求严格等预算的比较必须实际匹配。对于模型自由参考臂，应将不适用的规划预算标为 N/A，避免将复制值作为独立规划结果参与汇总。

### P0-11　结果合并可能污染不同实验配置

**位置：B:2089–2109、2175–2178、2242–2294。**

默认 `merge_existing=True`，既有结果直接加载后按域覆盖，没有验证：

- seed；
- 离线和在线预算；
- 每回合更新次数；
- 评价样本数量；
- 模型 checkpoint 身份。

最终 summary 统一使用本次调用的预算。这允许不同配置的结果被合并为一份看似同预算的报告。

checkpoint 文件名也没有包含 seed 和 `out_suffix`。

**必须修复**：合并前验证完整实验配置和模型身份，拒绝不一致的合并，保留逐域实际预算与独立 checkpoint 标识。

### 其他运行时风险

| 风险 | 位置 | 判断 |
|---|---|---|
| 全部候选代价异常时 `best_a` 可能保持 `None` | E:487–510、576、606、644 | 缺少有限值保护 |
| 空评价集产生 NaN | E:263、553，B:2180、2228–2234 | 缺少正样本数及清单容量检查 |
| JSON 将 NaN/Inf 转为 null | `official_rewards_s62.py:38–65` | 可能掩盖失效指标 |
| OGBench reset 中未独立控制随机动作空间 | 官方 `cube_env.py:612–618`、`manipspace_env.py:144–151` | 同 seed 的跨臂精确复现仍需验证 |
| MPPI hold 统计仅判断候选索引 0 | B:1985–1991、2034–2051 | 可能漏记策略生成的 hold |
| smoke test 覆盖不足 | B:2337–2378，E:783–808 | 未覆盖全部比较臂和严格指标断言 |

未发现当前默认八域清单存在明显动作维度越界。我只读检查的 640 个 P1/P2 起点中，主要输入、目标、动作历史均为有限值。

C:705–741 和 [manifest_replay_audit_s65.json:3–118](results/stage65/manifest_replay_audit_s65.json#L3) 支持现有默认划分的训练、验证、测试、控制评价及在线种子隔离。本轮未发现默认划分之间的直接样本泄漏。

---

## 八、最终放行条件

必须关闭以下 **11 个 P0 阻断项**：

| 编号 | 必须修复内容 |
|---|---|
| P0-01 | 统一模拟 TD、MPPI 和真实下一状态的图条件语义 |
| P0-02 | 修正 `m_out` 出边归一化轴 |
| P0-03 | 修正完整二跳矩阵实现或对应数学声明 |
| P0-04 | 消除未剪枝候选重复计权 |
| P0-05 | 恢复 OGBench 真实物理目标 |
| P0-06 | 使用论文规定的 factual evaluation cohort 标准差 |
| P0-07 | 修正 Table 16 首次尝试及 factual 对照路径 |
| P0-08 | 隔离未完成规定步数的终态统计 |
| P0-09 | 修正各官方基准的预算与原生评价口径 |
| P0-10 | 修正跨臂实际更新预算与预算披露 |
| P0-11 | 阻止不同实验配置的结果混合 |

本轮属于只读代码、论文、官方依赖源代码及现有数据清单审计。没有运行会写入结果的训练和验证命令，没有重新执行 GPU 或八域模拟器实验。

**最终结论：FAIL。当前版本尚不能认定为无阻断漏洞，也不能宣称三个控制协议已经与官方论文和官方基准严格完全对齐。**