# Stage 54：原版对齐 Fork-JEPA、全原生观测 WhatIf-v6、外生残差与六项单因素消融及官方奖励闭环控制

> **一句话总结**：Stage 54 一次性落地并逐项核验了本轮全部四项要求及后续追加修正：(1) 将 `Fork-JEPA` 与 `LeWM` 严格对齐原论文结构与纯隐空间无自定义改动损失；(2) 为 `WhatIf-v6` 补齐与 `Fork-JEPA` 完全一致的完整原生官方观测（含 OGBench 12 维机械臂关节位置/速度、CausalWorld 18 维三指关节位置/速度与刚体角速度、Fetch 夹爪与角速度等）；(3) 以完整版 `WhatIf-v6 Full`（7 项组件全开、含外生残差注入）为统一基准，完成了**去外生残差路 (`ab_no_exo`)** 以及**跨步循环记忆、状态差分消息、拓扑切换消息、逆动力学辅助损失、1 跳传播、4 子步积分**共 7 项严格单因素消融的独立重训、反事实预测与官方奖励闭环控制评测；(4) 彻底修复官方环境与控制缺陷（零重复帧与零重置历史复制、真实 `hold_still` 动作、全幕早中晚高接触数据覆盖、多步 `H=5` 自回归规划训练、官方模拟器奖励精确对齐及 CausalWorld 种子目标多样性）。代码与最终结果均经过服务器本地 `codex` 只读独立核验。

![Stage 54 综合结果对比图](assets/54-forkjepa-ablations-official-control.png)

---

## 1. 本阶段解决的问题清单与 Codex 核验闭环

本阶段严格不修改 Stage 48–53 任何历史文件与报告，所有新代码位于 [whatif/stage54/](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage54/)，全部原始结果位于 [results/stage54/](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/)。

### 1.1 四大核心修正与实测验证指标（[verify_stage54.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/verify_stage54.json)）

| 检查项 | 修复前缺陷 | Stage 54 最终修复方案 | 自动化实测证据 |
|---|---|---|---|
| **1. 原版对齐 Fork-JEPA / LeWM** | 此前存在对象槽/图改造、lookback 误预测动作、多分支自定义解码状态损失与额外 `(0,3)` 分叉对 | [fork_jepa_faithful.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage54/fork_jepa_faithful.py)：单一整体场景 token；严格因果 `L=3` 历史+无效历史掩码；LeWM 仅用单条 logged 轨迹 `k=1` 的纯隐空间预测损失 + Epps-Pulley `SIGReg`；Fork-JEPA 仅用 logged `k=1` 与单对分叉 `(k=1, k=2)` 的纯隐空间 1:1:1 原文三项损失 + `SIGReg`；独立 `z.detach()` 读出头零梯度回传 | `concurrent_leak_diff = 0.0`、`fork_only_k12_diff = 0.0`、`lewm_only_k1_diff = 0.0`、`probe_grad_leak = 0.0`；无表征塌陷（`pusht` 验证集 `z_batch_std = 0.7735 / 0.7572`，8 域标准化读出探针均方误差 `0.0761 / 0.0773`，详见 [trained_weight_audit_s54.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/trained_weight_audit_s54.json)） |
| **2. WhatIf 全原生官方观测补齐** | WhatIf 仅接收映射后的 6×14 实体通道，遗漏 OGBench 12D 关节位置/速度、CausalWorld 18D 三指关节位置/速度与角速度、Fetch 角速度/夹爪速度 | [whatif_v6_s54.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage54/whatif_v6_s54.py)：与 Fork-JEPA 共享完全一致的 `obs_hist (3, 84)`、`obs_mask (84,)` 及训练集 `z-score` 标准化，经通用原生本体状态编码-自回归更新-全观测预测流（`obs_enc / obs_upd / obs_dec`）接入溯因器、节点动力学与多步展开 | 10/10 模型 `none_grad = 0, zero_grad = 0`；扰动 CausalWorld 关节状态 `obs_hist[:, 1:19]` 引发 WhatIf 输出变化 `0.02533`；1,000 步训练后权重审计全员活跃（[trained_weight_audit_s54.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/trained_weight_audit_s54.json)） |
| **3. 官方环境、零重复帧与真实 Hold-Still** | Fetch 复制帧与 `reset()` 复制 3 份相同历史；伪造有限差分速度；PushT/CausalWorld 将 `a=0` 误当保持不动；CausalWorld 16 种子目标完全相同（`std=0`） | [official_envs_s54.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage54/official_envs_s54.py) & [official_py310_worker_s54.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage54/official_py310_worker_s54.py)：Fetch 原生 `frameskip=1`；`reset()` 历史空槽置零并显式维护 `hist_valid=[0,0,1]→[0,1,1]→[1,1,1]`；实体状态仅只读切片真实官方观测（14 维重构误差 `≤ 1.3e-7`）；PushT 当前归一化位置保持（漂移降 **994×**）；CausalWorld 50 μm 偏置绕开上游 `isclose` 回放旧指令 bug（漂移降 **31–38×**）；CausalWorld 启用官方 `do_intervention(sample_new_goal())` 保证种子多样性 | 8/8 域 `reset_hist_zero = true`、`fork_h5_det_err = 0.0`；PushT 保持漂移 `0.0012 vs 1.1932`；CausalWorld 保持漂移 `0.0475–0.0583 vs 1.68–1.80`，16 种子 `hold_still` 回报标准差恢复为 `1.19 / 0.44 / 3.61` |
| **4. 官方奖励精确对齐与全幕接触覆盖** | PushT 网格近似、CausalWorld 5×末步重叠近似且缺关节速度惩罚、OGBench 负距离混充官方奖励；Stage 53 仅采前 9 步 | PushT 采用两矩形×两矩形解析 Sutherland-Hodgman 多边形精确求交；CausalWorld 启用官方原生 `skip_frame=50`（`dt=0.20s, frameskip=1`）并利用预测的完整原生观测计算关节速度项；OGBench 官方奖励严格对齐稀疏 `{0, 1}`，并在规划器中显式区分稀疏目标距离代理；采集分层覆盖全幕早/中/晚并统计真实目标物体接触率 | **全部 8 个官方基准 `env.step()` 奖励对齐误差 `MAE ≤ 5e-6`，相关系数 `1.000000`**（Fetch/PushT/OGBench `0.0`，CW `3e-6..5e-6`）；8 域训练目标接触率 `61.2%–93.3%`（[dataset_coverage_s54.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/dataset_coverage_s54.json)） |

- **Codex Gate 1 审阅轨迹**：初审 [codex_audit_gate1.txt](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/codex_audit_gate1.txt) 指出 4 项具体缺陷 → 修复后复审 [codex_audit_gate1_recheck.txt](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/codex_audit_gate1_recheck.txt) 返回 `VERDICT: PASS`；随后针对 [codex_external_supervisor73_feedback.md](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/codex_external_supervisor73_feedback.md) 与用户最新指示，进一步完成了 Fork-JEPA 纯隐空间无自定义损失对齐、WhatIf 全原生观测补齐、CausalWorld 种子多样化与 8/8 官方奖励精确核验，并在最终报告完成后接受 Codex Gate 2 终审（[codex_audit_gate2.txt](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/codex_audit_gate2.txt)）。

---

## 2. 核心方法与简洁公式说明

### 2.1 原版对齐 Fork-JEPA / LeWM（状态空间适配，零自定义损失改动）

除按要求用轻量 MLP 编码器/探针替代视觉 ViT 外，整体结构、因果上下文、分叉监督与回看头均严格对齐 LeWM (`arXiv:2603.19312`) 与 Fork-JEPA (`arXiv:2611.28350`)：
- **单场景表征与因果时序预测器**：每步将完整官方观测（经训练集逐域标准化）编码为单一整体隐向量 `z_t = E(o_t)`（无对象槽、无图边、无实体动作路由）；AdaLN-Zero 因果 Transformer 基于过去 `L=3` 帧历史与有效掩码 `hist_valid` 自回归展开 `H=5` 步：`z_hat_{t+h} = z_hat_{t+h-1} + P(z_{t+h-3:t+h-1}, a_{t+h-3:t+h-1})`。
- **LeWM 损失（仅单条 logged 轨迹 `k=1`）**：
  - `L_LeWM = MSE(z_hat^{(1)}, z^{(1)}) + 0.09 * SIGReg(z)`
  - 其中 `SIGReg(z)` 为精确 Cramér-Wold 随机一维投影 Epps-Pulley 高斯正则（`N * trapz(|ecf(t) - exp(-t^2/2)|^2 * exp(-t^2/2))`），直接防止无 stop-grad 时的表征塌陷。
- **Fork-JEPA 损失（单条 logged 锚点 `k=1` + 单对两动作分叉 `(k=1, k=2)`，1:1:1 无自定义权重）**：
  - `L_ForkJEPA = MSE(z_hat^{(1)}, z^{(1)}) + MSE((z_hat^{(1)} - z_hat^{(2)}), (z^{(1)} - z^{(2)})) + MSE(g_lb(z_{t+h}, a_{t+h-1}), sg(z_{t+h-1})) + 0.09 * SIGReg(z)`
  - 其中 `g_lb(z_{t+1}, a_t)` 为仅训练期使用的**前驱状态回看头**，预测前驱隐状态 `z_t`（而非动作），规划期零开销；状态读出头 `D(sg(z))` 严格在 `z.detach()` 上训练，不向 JEPA 主干回传任何重建梯度。
- **CF-JEPA 对照 (`cf_jepa_faithful`)**：直接复现推理期线性残差公式 `o_hat_cf = o_hat(a_cf) + (o_true(a_1) - o_hat(a_1))`（基于已训练的 `lewm_faithful` 权重，训练期不额外重训，评测时如实标注）。

### 2.2 全原生观测 `WhatIf-v6 Full` 及其 7 项单因素消融结构

`PureNeuralSCMWhatIfV6S54` 将显式稀疏有向实体图动力学与完整原生官方观测流结合：
- **全原生观测本体流**：接收与 `Fork-JEPA` 完全相同的 `obs_hist (3, 84)`、`obs_mask (84,)` 与 `a_raw`，编码得到全局本体隐状态 `g_t = E_obs(o_t)`（涵盖全部机器人关节位置/速度与刚体角速度），送入闭环溯因器、节点编码与状态速率解码器，并在多步自回归展开中同步演进 `g_{h+1} = g_h + U_obs(g_h, pool(h), a_h)` 与完整原生观测预测 `o_hat_{h+1}`。
- **实体图与 7 项可独立开关组件**：
  1. **外生残差注入 (`exo_mode='neural'` vs `ab_no_exo` `'none'`)**：根据上一真实转移（前瞻 Rung-2）或并发观测分支（回溯 Rung-3）的结构惊讶残差 `r_exo = x_cur - x_prior`，经门控 `sigmoid(G_exo) * P_exo(r_exo)` 注入状态演进速率；去掉该路即 `ab_no_exo`，其余 6 项组件与训练日程（50% 前瞻 / 50% 回溯）完全不变。
  2. **跨步循环记忆 (`use_recurrent_mem`)**：在连续真实历史转移 `(t-2→t-1)` 与 `(t-1→t)` 之间门控融合潜在物理参数 `(z_op, u, m, graph)`。
  3. **状态差分双线性消息 (`use_delta_msg`)**：以非零初始化低秩双线性算子 `U(V^T h_j)` 编码节点对相对状态差 `x_j - x_i`。
  4. **拓扑切换双线性消息 (`use_switch_msg`)**：按子步间有向边概率变化量 `|e_prob(s) - e_prob(s-1)|` 门控低秩接触切换消息。
  5. **逆动力学辅助损失 (`use_inv_act`)**：训练期由状态变化反推对应动作，强化“动作-执行器”归因并压制无关物体串扰。
  6. **图传播跳数 (`n_hops`: `2` vs `1`)**：每个积分微步内多跳有向因果传递深度。
  7. **内部积分微步数 (`n_substeps`: `8` vs `4`)**：单个官方决策步内的尺度不变一阶神经 ODE 积分步数（`pose += (1/n_substeps) * rate`）。

---

## 3. 实验设置与数据覆盖统计（透明披露协议差异）

- **数据与切分**：8 个 100% 官方 API 基准（`FetchPushDense-v4`、`FetchSlideDense-v4`、`OGBench cube-single/double`、`PushTEnv`、`CausalWorld pushing/picking/stacking2`），每域独立种子采集 `train=1536 / val=256 / test=256` 场景，每场景包含真实因果历史 `L=3` 与 `K=4` 分叉 × `H=5` 实步轨迹（共 245,760 条训练转移）。各域接触覆盖统计见下表（[dataset_coverage_s54.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/dataset_coverage_s54.json)）：

| 官方基准 | 帧跳 / 幕长 | 采样步 `[min, med, max]` | 目标物体接触率 (`>5mm`/`>2px`) | 分叉对 `(1,2)` 目标差异率 | 90 分位位移（缩放单位） |
|---|---|---:|---:|---:|---:|
| `fetch_push` | `fs=1 / 50` | `[2, 23, 44]` | `61.2%` | `38.6%` | `1.195` |
| `fetch_slide` | `fs=1 / 50` | `[2, 23, 44]` | `72.7%` | `14.6%` | `0.859` |
| `ogbench_single` | `fs=5 / 40` | `[2, 18, 34]` | `86.2%` | `83.3%` | `2.277` |
| `ogbench_double` | `fs=5 / 80` | `[2, 38, 74]` | `84.7%` | `77.1%` | `1.925` |
| `pusht` | `fs=5 / 50` | `[2, 23, 44]` | `90.4%` | `88.5%` | `2.169` |
| `cw_pushing` | `skip50 / 50` | `[2, 23, 44]` | `88.4%` | `81.5%` | `2.135` |
| `cw_picking` | `skip50 / 50` | `[2, 23, 44]` | `87.5%` | `81.1%` | `2.265` |
| `cw_stacking2` | `skip50 / 100` | `[2, 48, 94]` | `93.3%` | `89.1%` | `2.651` |

- **模型参数量、训练分支与规划预算如实披露**：
  - 所有 10 个独立训练模型统一采用 `1,000` 优化步 × `bs=12/域 × 8 域`、`AdamW (lr=5e-4)`、余弦退火与 `bf16`；按各方法自身协议，`lewm_faithful` (`4.400M` 参数) 仅用 `k=1` 单分支，`fork_jepa_faithful` (`4.592M` 参数) 仅用 `(k=1, k=2)` 两分支，`WhatIf-v6` 系列 (`1.884M–2.044M` 参数，**参数量不到 Fork-JEPA 的一半**) 使用全部 `K=4` 分叉分支。注意这不是等参数量对比——基线拥有 **2.25× 更多参数**。
  - 所有模型共享完全一致的 `ForkJEPATrajectoryCEMS54` 规划器（`H=5, P=128, E=16, I=6`，相同 16 个评测种子 `6400000..6400015`，统一真实 `hold_still` 初始均值与 1 号候补槽）。需明确说明：`H=5, P=128` 预算小于原视觉 Fork-JEPA 论文中的 `H=25–50, P=300+`（受多模型总算力约束，所有对比方法保持完全一致）。
  - 规划评分在 6 个密集奖励官方基准（Fetch×2、PushT、CausalWorld×3）上 **100% 直接使用官方模拟器奖励公式**；在仅返回稀疏 `{0, 1}` 奖励的 2 个 OGBench 基准上，显式标注采用目标条件 L2 距离 `-sum ||p_cube_i - g_cube_i||` 作为规划代价（不冒充官方 `env.step()` 奖励）。

---

## 4. 完整实验结果与分析

### 4.1 总体对比：反事实预测（独立测试集 `test`）与官方奖励闭环控制（[summary_stage54.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/summary_stage54.json)）

| 模型 / 消融配置 | 参数量 | `H=1` Out R² | `H=1` Eff R² | `H=1` 串扰 ↓ | `H=5` Out R² | `H=5` Eff R² | `H=5` 目标物体 Eff R² | `H=5` 串扰 ↓ | Official-8 均值回报 ↑ | 同卡 `bs=1` 延迟 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`WhatIf-v6 Full` (Rung-2, 含外生残差)** | **2.044M** | +79.87% | +81.90% | **0.0000** | +82.61% | +84.15% | **+9.52%** | 0.1363 | **+2.710** | 1378.7 |
| **`WhatIf-v6 Full` (Rung-3, 回溯)** | 2.044M | +77.98% | +81.97% | **0.0000** | **+84.43%** | +84.16% | +9.51% | **0.1349** | — | — |
| `ab_no_exo` (仅去外生残差, Rung-2) | 2.019M | +80.31% | +82.35% | 0.0016 | +82.30% | +84.10% | +8.64% | 0.1453 | +2.028 | 1358.5 |
| `ab_no_exo` (仅去外生残差, Rung-3) | 2.019M | +78.43% | +82.41% | 0.0017 | +84.19% | +84.12% | +8.87% | 0.1443 | — | — |
| `ab_no_mem` (仅去跨步循环记忆) | 1.994M | +80.24% | +82.22% | 0.0028 | +83.52% | +84.48% | +8.84% | 0.1480 | +1.530 | 1368.5 |
| `ab_no_delta` (仅去状态差分消息) | 1.884M | **+80.50%** | +82.33% | 0.0014 | +82.67% | **+84.57%** | +8.44% | 0.1352 | +2.139 | 1156.0 |
| `ab_no_switch` (仅去拓扑切换消息) | 1.884M | +79.76% | +82.22% | 0.0005 | +83.62% | +84.42% | +8.04% | 0.1451 | +1.563 | 1146.7 |
| `ab_no_inv` (仅去逆动力学损失) | 2.019M | +80.15% | +81.61% | 0.0057 | +82.33% | +84.15% | +9.21% | 0.1422 | +1.625 | 1351.2 |
| `ab_hop1` (仅减为 1 跳传播) | 2.044M | +80.34% | +82.31% | 0.0009 | +83.55% | +84.34% | +8.99% | 0.1499 | +0.677 | 1053.1 |
| `ab_sub4` (仅减为 4 子步积分) | 2.044M | +80.19% | +82.04% | 0.0001 | +82.91% | +84.02% | +8.37% | 0.1500 | +0.594 | **772.8** |
| `fork_jepa_faithful` (原版对齐 Fork-JEPA) | 4.592M | -1.52% | -22.51% | 0.3453 | +64.87% | +63.59% | -128.48% | 0.6382 | -2.790 | 180.5 |
| `lewm_faithful` (原版对齐 LeWM) | 4.400M | -5.93% | -14.57% | 0.3888 | +61.55% | +57.52% | -139.78% | 0.7192 | -5.887 | **176.8** |
| `cf_jepa_faithful` (Eq.2 线性残差) | 4.400M | +17.95% | -14.57% | 0.3888 | +59.47% | +57.52% | -139.78% | 0.7192 | -6.026 | 181.8 |
| `hold_still` (真物理保持不动参考) | — | — | — | — | — | — | — | — | -6.916 | 0.0 |

### 4.2 结论一：原版对齐 Fork-JEPA / LeWM / CF-JEPA 与 WhatIf-v6 的逐域对比（[r2_s54_test.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/r2_s54_test.json)）

| 官方基准 | WhatIf-v6 Full `H5 Out / Eff / TgtEff / CT` | Fork-JEPA Paper `H5 Out / Eff / TgtEff / CT` | 相对 Fork-JEPA 改善（Out / Eff / CT） |
|---|---|---|---|
| `fetch_push` | `+74.90% / +80.63% / +15.23% / 0.0526` | `+37.76% / +29.21% / -227.13% / 0.2566` | `+37.14 pts / +51.42 pts / -79.5% CT` |
| `fetch_slide` | `+76.56% / +84.01% / -0.41% / 0.0414` | `+32.70% / +21.12% / -514.90% / 0.2103` | `+43.86 pts / +62.89 pts / -80.3% CT` |
| `ogbench_single` | `+89.13% / +89.14% / +25.46% / 0.2679` | `+80.39% / +80.66% / -19.15% / 0.9169` | `+8.74 pts / +8.48 pts / -70.8% CT` |
| `ogbench_double` | `+89.90% / +89.86% / +16.49% / 0.1634` | `+76.46% / +79.37% / -28.48% / 0.4874` | `+13.44 pts / +10.49 pts / -66.5% CT` |
| `pusht` | `+90.44% / +89.95% / +10.66% / 0.2378` | `+87.65% / +86.67% / -4.33% / 0.6042` | `+2.79 pts / +3.28 pts / -60.6% CT` |
| `cw_pushing` | `+80.58% / +80.52% / +2.43% / 0.1157` | `+69.56% / +71.54% / -95.55% / 0.9813` | `+11.02 pts / +8.98 pts / -88.2% CT` |
| `cw_picking` | `+79.87% / +79.76% / +2.65% / 0.1037` | `+68.24% / +70.24% / -76.04% / 0.8621` | `+11.63 pts / +9.52 pts / -88.0% CT` |
| `cw_stacking2` | `+79.48% / +79.35% / +3.61% / 0.1082` | `+66.21% / +69.91% / -62.27% / 0.7870` | `+13.27 pts / +9.44 pts / -86.3% CT` |
| **Official-8 均值** | **`+82.61% / +84.15% / +9.52% / 0.1363`** | **`+64.87% / +63.59% / -128.48% / 0.6382`** | **`+27.3% 相对 Out / +32.3% 相对 Eff / -78.6% CT`** |

关键科学观察：
1. **严格原版对齐后的 `Fork-JEPA` 确实显著优于 `LeWM`**：在完全去除自定义损失改动并修正 Epps-Pulley `SIGReg` 尺度后，`fork_jepa_faithful` 在预测（`H5 Eff +63.59% vs +57.52%`）与控制（Official-8 均值回报 `-2.790 vs -5.887`，提升 `+3.10`）上均稳健超过 `lewm_faithful`，说明分叉差分与前驱回看机制本身有效、基线未被人为削弱。
2. **`CF-JEPA` 线性残差在多步接触切换下崩塌**：`cf_jepa_faithful` 在单步 `H=1` 提升了静态结局（`+17.95% vs -5.93%`），但在 5 步多接触演化 `H=5` 下反较底层 `lewm_faithful` 倒退 `-2.08 pts`（`+59.47% vs +61.55%`），闭环控制回报也略低于 `lewm_faithful`（`-6.026 vs -5.887`）。
3. **单场景整体表征的无图串扰瓶颈**：即便参数量是 `WhatIf-v6` 的 `2.25×`，整体单 token 的 `fork_jepa_faithful` 仍无法隔离未接触被动对象（`H5 CT = 0.6382`，全部 8 域目标物体反事实效应 `TgtEff` 均为负值 `-128.48%`）；`WhatIf-v6 Full` 以 `2.04M` 参数在 **8/8 全部官方基准的全部 4 项预测指标上全面领先**，多步反事实结局与效应 `R²` 分别超过原版 Fork-JEPA **`+27.3%`** 与 **`+32.3%`**（相对提升，超过 10% 目标），串扰降低 **`-78.6%`**。

### 4.3 结论二：外生残差注入消融（`WhatIf-v6 Full` vs 仅去外生残差 `ab_no_exo`）

两者共享完全一致的其他 6 项组件、完整原生观测、数据、随机种子与 50/50 前瞻-回溯训练日程，仅差 `neural_exo_gate / neural_exo_proj`（25,532 参数）：
- **反事实预测**：保留外生残差注入在多步关键指标上全面占优——`H5` 目标物体因果效应 `TgtEff` **`+9.52% vs +8.64%`（`+0.88 pts`）**、`H5` 串扰降低 **`-6.2%`（`0.1363 vs 0.1453`）**、`H5` 前瞻 `Out` **`+82.61% vs +82.30%`**、`H5` 回溯 Rung-3 `Out` **`+84.43% vs +84.19%`**、`H1` 串扰 **`0.0000 vs 0.0016`**；仅在单步 `H1` 整体 `Out` 上 `ab_no_exo` 略高 `+0.44 pts`（`+80.31% vs +79.87%`），原因是前瞻单步里上一拍残差带有轻微滞后噪声。
- **官方奖励闭环控制**：`WhatIf-v6 Full` 均值回报 **`+2.710`** 显著优于 `ab_no_exo` **`+2.028`（`+0.682`）**，在 `cw_pushing`（`+22.744 vs +14.247`, **`+8.50`**）、`cw_picking`（`+17.777 vs +12.001`, **`+5.78`**）和 `fetch_slide`（`-21.533 vs -23.019`, **`+1.49`**）上优势显著；但需如实指出，在 `cw_stacking2`（`+5.277 vs +14.761`）与 `pusht`（`+5.716 vs +6.542`）上 `ab_no_exo` 反而得分更高，说明阶段切换剧烈的双块堆叠任务对外生残差外推更为敏感。

### 4.4 结论三：六项组件与计算量单因素消融总结

以 `WhatIf-v6 Full`（`H5 TgtEff = +9.52%`, `H5 CT = 0.1363`, Official-8 均值回报 `= +2.710`, 同卡延迟 `= 1378.7 ms`）为基线，全部 6 项消融（连同 `ab_no_exo` 共 7 项）呈现出高度一致的规律——**去掉或削弱任意一项，均同时导致 `H5` 目标物体因果效应 `TgtEff` 与 Official-8 闭环控制均值回报双双下降**：

| 消融项 | 去掉 / 削弱的单一因素 | `Δ H5 Out` | `Δ H5 TgtEff` | `Δ H5 串扰` | `Δ Official-8 回报` | 延迟变化（同卡 GPU 7） | 综合诊断 |
|---|---|---:|---:|---:|---:|---:|---|
| `ab_no_exo` | 外生残差注入 | `-0.31 pts` | **`-0.88 pts`** | `+6.6%` | **`-0.682`** | `-1.5%` (1358.5ms) | 提升推/抓闭环控制与多步目标效应，开销极小（1.5%） |
| `ab_no_mem` | 跨步循环记忆 | `+0.91 pts` | **`-0.68 pts`** | `+8.6%` | **`-1.180`** | `-0.7%` (1368.5ms) | 显著支撑推/抓接触持续控制（`cw_pushing -11.1`），几乎零延迟开销 |
| `ab_no_delta` | 状态差分双线性消息 | `+0.06 pts` | **`-1.08 pts`** | `-0.8%` | **`-0.571`** | `-16.2%` (1156.0ms) | 提升接触推滑与目标效应预测，去掉可省 16% 推理时间 |
| `ab_no_switch` | 拓扑切换双线性消息 | `+1.01 pts` | **`-1.48 pts`** | `+6.5%` | **`-1.147`** | `-16.8%` (1146.7ms) | **对多步目标物体因果效应影响最大（-1.48 pts）**，并显著稳固闭环控制 |
| `ab_no_inv` | 逆动力学辅助损失 | `-0.28 pts` | **`-0.31 pts`** | `+4.3%` | **`-1.085`** | `-2.0%` (1351.2ms) | 仅用于训练期辅助监督（当前前向仍执行 `inv_act_head`，实测占 2.0% 耗时，推理期跳过即可零额外开销），显著降串扰并保控制 |
| `ab_hop1` | 传播跳数 `2 → 1` | `+0.94 pts` | **`-0.53 pts`** | `+10.0%` | **`-2.033`** | **`-23.6%` (1053.1ms)** | 省 24% 延迟但闭环回报暴跌 `-2.03`，多跳接触传播对控制不可替代 |
| `ab_sub4` | 内部子步 `8 → 4` | `+0.30 pts` | **`-1.15 pts`** | `+10.1%` | **`-2.116`** | **`-44.0%` (772.8ms)** | **加速最多（-44%）但闭环回报下跌最大（-2.12，cw_pushing 从 +22.7 跌至 +3.7）** |

> **一句人话总结六项消融**：从**闭环控制收益/耗时比**看，`逆动力学损失`、`跨步循环记忆`与`外生残差`几乎零延迟代价却分别带来 `+1.09 / +1.18 / +0.68` 回报增益，必须全部保留；`拓扑切换消息`是目标物体因果效应的最大贡献者（`+1.48 pts`），`状态差分消息`次之（`+1.08 pts`）；而减少计算量的 `1-Hop` 与 `4-Substeps` 虽然分别提速 `23.6%` 与 `44.0%`，却造成闭环回报暴跌 `-2.03` 与 `-2.12`，证明多步接触规划依赖足够精细的多跳与多子步积分。

### 4.5 逐基准官方奖励闭环控制明细（16 种子，统一 `H=5, P=128, E=16, I=6`）

| 模型 | `fetch_push` | `fetch_slide` | `ogbench_single` | `ogbench_double` | `pusht` | `cw_pushing` | `cw_picking` | `cw_stacking2` | **Official-8 均值** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`WhatIf-v6 Full`** | -8.305 | -21.533 | +0.000 | +0.000 | +5.716 | **+22.744** | **+17.777** | +5.277 | **+2.710** |
| `ab_no_delta` | -8.305 | -23.844 | +0.000 | +0.000 | +5.283 | +13.988 | +14.087 | **+15.902** | +2.139 |
| `ab_no_exo` | -8.305 | -23.019 | +0.000 | +0.000 | +6.542 | +14.247 | +12.001 | +14.761 | +2.028 |
| `ab_no_inv` | -8.305 | -23.811 | +0.000 | +0.000 | +5.828 | +12.529 | +14.147 | +12.609 | +1.625 |
| `ab_no_switch` | -8.305 | -22.254 | +0.000 | +0.000 | **+7.757** | +12.412 | +13.789 | +9.104 | +1.563 |
| `ab_no_mem` | -8.305 | -21.377 | +0.000 | +0.000 | +6.136 | +11.617 | +13.055 | +11.111 | +1.530 |
| `ab_hop1` | -8.305 | -23.899 | +0.000 | +0.000 | +6.157 | +12.096 | +14.611 | +4.757 | +0.677 |
| `ab_sub4` | -8.305 | **-21.342** | +0.000 | +0.000 | +5.890 | +3.730 | +9.985 | +14.793 | +0.594 |
| `fork_jepa_faithful` | -8.305 | -22.191 | +0.000 | +0.000 | +2.760 | +0.499 | +5.911 | -0.998 | -2.790 |
| `lewm_faithful` | -8.305 | -24.249 | +0.000 | +0.000 | +4.929 | -9.703 | +2.095 | -11.859 | -5.887 |
| `cf_jepa_faithful` | -8.305 | -23.220 | +0.000 | +0.000 | +6.170 | -3.386 | +0.147 | -19.609 | -6.026 |
| `hold_still` | -8.305 | -24.474 | +0.000 | +0.000 | +5.474 | +5.580 | +5.342 | -38.943 | -6.916 |

---

## 5. 如实报告当前局限与未达标项（不夸大、不掩盖）

1. **短视界纯官方奖励下的二进制成功率仍偏低**：在严格禁止自定义接近引导项、仅使用 `H=5` 短规划视界下，全部模型在 `fetch_push`（`6.2%` 初始即成功）与 `ogbench_single/double`（`0.0%`）上仍未能仅凭 5 步纯物体距离/稀疏目标完成长程接近-抓取-搬运；在 `fetch_slide` 上 `fork_jepa_faithful` 命中 1/16（`6.2%`）二进制成功，而 `whatif_v6_full` 虽回报更优（`-21.533 vs -22.191`）但二进制成功率为 `0.0%`；在 `cw_*` 上尽管 `whatif_v6_full` 将官方回报大幅推升至 `+22.74 / +17.78`，但尚未完成超过 90% 体积重叠的二进制成功阈值。这表明要提升纯官方奖励下的长程二进制成功率，下一步需要延长规划视界（如 `H=15–25`）或结合价值函数/策略先验，而非构造手工奖励。
2. **推理速度差距显著**：同卡 GPU 7 下 `whatif_v6_full` 的单步 CEM 延迟为 `1378.7 ms`，是单 token `fork_jepa_faithful`（`180.5 ms`）的 `7.6×`；且推理期 `inv_act_head` 当前在前向中未被显式跳过（跳过可省 ~2% 耗时），后续可进一步通过算子融合或减少无关边计算压缩延迟。
3. **跨任务权衡与单种子说明**：本轮为单训练种子（`seed=20261211`）快速迭代评测，尚未扩展至 3–5 种子统计置信区间；此外 `whatif_v6_full` 在 `cw_stacking2`（`+5.28`）上低于 `ab_no_exo`（`+14.76`）和 `ab_no_delta`（`+15.90`），在 `pusht`（`+5.72`）上低于 `ab_no_switch`（`+7.76`），具体原因值得下一阶段结合更长视界控制进一步分析。
4. **分支曝光与规划预算差异**：`lewm_faithful` 按原论文仅用 `k=1`、`fork_jepa_faithful` 按原论文仅用 `(k=1, k=2)`、`WhatIf-v6` 用 `K=4`；所有模型统一在 `H=5, P=128, I=6` 规划预算下评测，与原论文图像版 `H=25–50, P=300+` 不同，不可宣称复现原论文视觉排行榜或保证 ICML Oral。

---

## 6. 关键产物索引

- 核心代码：[official_envs_s54.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage54/official_envs_s54.py)、[official_py310_worker_s54.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage54/official_py310_worker_s54.py)、[fork_jepa_faithful.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage54/fork_jepa_faithful.py)、[whatif_v6_s54.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage54/whatif_v6_s54.py)、[collect_official_s54.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage54/collect_official_s54.py)、[fork_jepa_planner_s54.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage54/fork_jepa_planner_s54.py)、[train_and_eval_s54.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage54/train_and_eval_s54.py)、[verify_stage54.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage54/verify_stage54.py)、[figures_stage54.py](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/stage54/figures_stage54.py)
- 原始验证与结果 JSON：[verify_stage54.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/verify_stage54.json)、[dataset_coverage_s54.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/dataset_coverage_s54.json)、[trained_weight_audit_s54.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/trained_weight_audit_s54.json)、[latency_bs1_same_gpu_s54.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/latency_bs1_same_gpu_s54.json)、[r2_s54_val.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/r2_s54_val.json)、[r2_s54_test.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/r2_s54_test.json)、[summary_stage54.json](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/summary_stage54.json) 及全部 12 份 `off8_cem_*.json`
- Codex 监督审阅记录：[codex_audit_gate1.txt](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/codex_audit_gate1.txt)、[codex_audit_gate1_recheck.txt](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/codex_audit_gate1_recheck.txt)、[codex_audit_gate2.txt](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/codex_audit_gate2.txt)、[codex_audit_gate2_recheck.txt](file:///NFS/T5/kailais/others/WM/whatif-pushing/results/stage54/codex_audit_gate2_recheck.txt)
- 汇总图表：[54-forkjepa-ablations-official-control.png](file:///NFS/T5/kailais/others/WM/whatif-pushing/reports/stages/assets/54-forkjepa-ablations-official-control.png)
