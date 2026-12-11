# Stage 55 阶段报告：按原论文复核对齐的 Fork-JEPA / LeWM（零 Probe 阶段一训练）、纯官方奖励与论文级预算 CEM 评测、以及 WhatIf 最终权重原生观测验收

![Stage 55 Overview](./assets/55-paper-aligned-forkjepa-official-cem.png)

## 1. 本阶段核心目标与针对 Codex76 审计的逐项整改结论

上一阶段（Stage 54，commit `98a005a`）完成后，独立审阅（`codex_supervisor_76_report.md`）与用户补充要求指出五类必须以**一手原论文与实测证据**逐项落实的关键问题。Stage 55 保留 Stage 48–54 所有旧源码、数据与报告不动，在独立目录 [`whatif/stage55/`](../../whatif/stage55/) 与 [`results/stage55/`](../../results/stage55/) 中逐项完成整改与实测验收：

| 整改条目 | Stage 54 真实问题 / Codex76 指摘 | 本轮一手原文核查与 Stage 55 实装改动 | 验收证据（均已落盘） |
|---|---|---|---|
| **1. 一手原文核对与上游版本固定** | Stage 54 缺少论文正文与官方实现依据，且 `Faithful*` 命名易被误读为官方原版 | 实读 Fork-JEPA 原文（`arXiv:2611.28350` Sec. 3.1–3.6、App. A.6/B.1/B.3/B.4 Alg. S1–S2、Tab. S2、App. C.1），核实项目页 `https://fork-jepa.github.io/` 当前为 **`Code · Coming soon`**（尚无官方开源仓库）；固定其底座 LeWM 官方仓库 `https://github.com/lucas-maes/le-wm` commit **`8edfeb336732b5f3ce7b8b210d0ba370a09e2cac`**，在 `whatif/stage55/fork_jepa_s55.py` 中对照其 `SIGReg`、`ARPredictor`、`ConditionalBlock`、`BatchNorm1d` projector 与 `Embedder` 源码逐项本地实现（非直接导入上游包）；明确标注为**按论文对照实现的本地状态空间复现（不含像素 ViT-Tiny）**，不宣称官方像素原版 | [`fork_jepa_paper_spec_s55.json`](../../results/stage55/fork_jepa_paper_spec_s55.json) |
| **2. Fork-JEPA 梯度流与损失项对齐** | Stage 54 把 stop-grad 写反（未 detach `L_fork` 的 `dh`，反把 `L_look` target detach），且把 `L_look` 误加到 fork 分支 `k=2`、`L_fork` 沿 `H=5` 用 `1.0` 权重；Codex76 也误判要求把所有 target 都 detach | 核对原文 **App. B.1 原话**：“*Only the fork target $\Delta h$ is detached; behavior targets and both reverse-head inputs and targets retain gradients. Lookback recovers each predecessor from its successor and action. Fork supervision uses one-step pairs.*” 以及 **App. A.6**（明确将双分支配对 lookback 权重置 0）与 **Table S2**（PushT/Cube 操作任务均用 `lam_sig=0.09, lam_look=1.0, lam_fork=0.01`）。Stage 55 严格按 Alg. S2 修正：`L_pred` 与 `L_look`（仅 `k=1` 行为轨）目标均保留梯度，`L_fork` 仅 1 步配对且**仅 detach `dh`**（`o_ctx` 单独编码避免 BN 统计泄露），并按官方 `lewm.yaml` 用 `B_dom=128` 标定 `SIGReg(knots=17, num_proj=1024)` | [`verify_stage55.json`](../../results/stage55/verify_stage55.json) Check 2/4/5 |
| **3. 移除主干训练期 `0.5 × L_probe`** | Stage 54 把 `0.5 × L_probe` 放进 JEPA 联合 `loss.backward()`，既违背“无额外训练损失”且在 `clip_grad_norm_` 时干扰主干梯度 | 严格拆分两阶段：阶段一 `PaperAlignedJEPA` **不含任何解码/probe 参数与损失**；阶段二永久冻结 `(E, F, R)`（验证 `phase2_backbone_max_drift = 0.0`）后再在同训练集拟合独立后置状态读出头 `PostHocStateReadoutS55`，仅用于状态空间 `R²` 与官方奖励接口 | [`verify_stage55.json`](../../results/stage55/verify_stage55.json) Check 3；[`trained_weight_audit_s55.json`](../../results/stage55/trained_weight_audit_s55.json) |
| **4. 规划评分全部改回官方奖励 + 逐值误差核查** | Stage 54 在 OGBench 规划期仍使用负 L2 距离代理；且 `cw_pushing` 因未对齐上游 PyBullet 四元数双覆盖符号导致 5,120 步逐值 `MaxAbsErr = 81.27` | 彻底删除 OGBench 负距离代理，全部 8 域规划与评测统一调用 `official_simulator_reward_s55_torch`（OGBench 严格用官方稀疏 `{0, 1}` 4cm 阈值）；`cw_pushing` 改用原生观测 `obs[35:39]/obs[52:56]` 原始四元数点积后，5,120 步逐值误差从 `81.27` 降至 **`2.3e-5`**（`MAE = 3e-6`）；修正 `OfficialEnvS55` 在 `term=True` 时立刻退出 `frameskip=5` 循环；验证脚本显式区分 6 稠密域 30,720 步逐值精确检查（Check 6a）与 OGBench 静态 `frameskip=5` 瞬时差异诊断（Check 6b，明确标 `exact_pointwise_match=false`） | [`verify_stage55.json`](../../results/stage55/verify_stage55.json) Check 6a/6b/7/8 |
| **5. 论文级 CEM 预算与 CLI 默认步数** | Stage 54 本地预算为 `P=128, E=16, I=6`，远低于论文 `P=300, E=30, I=10/30`；且脚本 CLI 默认 `--steps 1200` 与实际训练 `1000` 步不符 | 统一采用论文 CEM 预算（App. B.3 / `lewm/config/eval/solver/cem.yaml`）：**`H=5, P=300, E=30, init_std=1.0`，PushT `I=30` 轮、其余 7 域 `I=10` 轮**，每步重规划；Stage 55 CLI 默认步数固定为 `--steps 1000`（并如实标明 JEPA 为防止欠收敛实际训练 3,000 步） | [`verify_stage55.json`](../../results/stage55/verify_stage55.json) Check 9/10 |
| **6. 最终 WhatIf 权重原生机器人通道验收** | Stage 54 的通道扰动数值 `0.02533` 来自验证脚本临时训练 2 步的玩具模型，而非最终 checkpoint | 直接在**最终冻结权重** `results/stage54/wm_s54_whatif_v6_full.pt`（零重训）上完成全 8 域 `test` 逐通道屏蔽与分通道预测 `R²` 验收，确认关节位置与 Fetch 速度通道确已进入有效预测，同时如实披露高频关节速度在残差解码头下的局限 | [`whatif_native_obs_audit_s55_test.json`](../../results/stage55/whatif_native_obs_audit_s55_test.json) |

---

## 2. 一手原文核对：核心公式、梯度流与状态空间接口边界

### 2.1 Fork-JEPA（`arXiv:2611.28350`）与 LeWM（`lucas-maes/le-wm@8edfeb33`）核心向量公式

设单时间步原生观测为 $o_t \in \mathbb{R}^{d_o}$（按域在训练集上 z-score 标准化后统一零填充到 84 维并附有效掩码 $m_o$），编码器 $E_\theta$ 经 LeWM 官方 `BatchNorm1d` 投影头输出单体场景潜向量 $h_t \in \mathbb{R}^{192}$（无对象槽位、无图结构）；因果 AdaLN-Zero Transformer 预测器 $F_\phi$（`depth=6, heads=16, dim_head=64, mlp_dim=2048` + `BatchNorm1d` 输出投影）在长度 $L=3$ 的因果窗口上单步推进；训练专用逆向头 $R_\psi$ 仅用于 Fork-JEPA 训练期、推理期零开销。

1. **行为预测与反坍缩正则（LeWM Eq. 1–3；Fork-JEPA Eq. 1 & Alg. S2）**：
   在单条已记录行为轨迹 $k=1$ 上采样独立 4 帧片段 $(o_{s:s+4}, a_{s:s+3})$，得 $h_{s:s+4}=E_\theta(o_{s:s+4})$：
   $$
   \mathcal{L}_{\text{pred}} = \mathrm{MSE}\!\big(F_\phi(h_{s:s+3},\, a_{s:s+3}),\; h_{s+1:s+4}\big), \qquad
   \mathcal{L}_{\text{SIGReg}} = \frac{1}{|\mathcal{D}|}\sum_{d \in \mathcal{D}} \mathrm{SIGReg}_{17, 1024}\!\big(h^{(d)\top}\big)
   $$
   - 符号说明：$h_{s+1:s+4}$ **保留梯度（不 detach）**；$\mathrm{SIGReg}_{17,1024}$ 在本地对照 `lucas-maes/le-wm@8edfeb33/module.py:11-36` 的 17 节点对称梯形 Epps-Pulley 统计量实现（1,024 随机投影，经 Check 4 数值对照 `abs_diff = 0.0`；按域独立计算以避免多域下用域嵌入分离掩盖域内坍缩），权重 $\lambda_{\text{sig}} = 0.09$（`lewm.yaml` 与 Fork-JEPA App. B.1 原值）。
   - **LeWM 阶段一总损失**：$\mathcal{L}_{\text{LeWM}} = \mathcal{L}_{\text{pred}} + 0.09\,\mathcal{L}_{\text{SIGReg}}$。

2. **行为前驱回看损失（Fork-JEPA Sec. 3.5 Eq. 4, App. A.6 & Alg. S2）**：
   仅在已记录行为轨迹 $k=1$ 上计算（App. A.6 明确排除分叉分支 $k=2$ 的双分支回看）：
   $$
   \mathcal{L}_{\text{look}} = \mathrm{MSE}\!\big(R_\psi(h_{s+1:s+4},\, a_{s:s+3}),\; h_{s:s+3}\big) + \mathrm{MSE}\!\big(R_\psi(h_{s+2:s+4},\, a_{s+1:s+3}),\; h_{s+1:s+3}\big)
   $$
   - 符号说明：严格遵照 App. B.1 原文，**$R_\psi$ 的输入与目标均保留梯度**，权重 $\lambda_{\text{look}} = 1.0$（Table S2 全任务统一值）。

3. **单步分叉差分损失（Fork-JEPA Sec. 3.4 Eq. 3 & Alg. S2）**：
   从同一还原状态 $s_t$ 及其因果上下文 $h_{\text{ctx}} = E_\theta(o_{t-2:t})$（单独编码以隔离 BN 统计，保留梯度）出发，比较已记录动作 $a_t^{(1)}$ 与对照分叉动作 $a_t^{(2)}$ 的单步预测差与实测差：
   $$
   \Delta \hat{h} = F_\phi(h_{\text{ctx}}, [a_{t-2:t-1}, a_t^{(1)}])_{-1} - F_\phi(h_{\text{ctx}}, [a_{t-2:t-1}, a_t^{(2)}])_{-1}, \quad
   \Delta h = \operatorname{sg}\!\big(E_\theta(o_{t+1}^{(1)}) - E_\theta(o_{t+1}^{(2)})\big)
   $$
   $$
   \mathcal{L}_{\text{fork}} = \mathrm{MSE}(\Delta \hat{h},\; \Delta h), \qquad
   \mathcal{L}_{\text{Fork-JEPA}} = \mathcal{L}_{\text{pred}} + 0.09\,\mathcal{L}_{\text{SIGReg}} + \lambda_{\text{fork}}\,\mathcal{L}_{\text{fork}} + \lambda_{\text{look}}\,\mathcal{L}_{\text{look}}
   $$
   - 符号说明：**仅 $\Delta h$ 执行 stop-gradient ($\operatorname{sg}$)**；权重 $\lambda_{\text{fork}} = 0.01$（Table S2 中 PushT 与 OGBench-Cube 两项接触操作任务的共同原值）。
   - 为避免在状态空间下把无 detach 的双项 $\mathcal{L}_{\text{look}}$ 导致的慢特征收缩误算成“分叉机制无效”，本阶段同时完整训练并评测原论文 Fig. 5 / Sec. 4.6 的两个标准对照臂：完整 Alg. S2（`fork_jepa_s55`，$\lambda_{\text{look}}=1.0, \lambda_{\text{fork}}=0.01$）与 `+forks` 臂（`fork_jepa_s55_forks_only`，$\lambda_{\text{look}}=0.0, \lambda_{\text{fork}}=0.01$）。

### 2.2 状态空间接口边界说明（坦诚区分与像素原版的异同）

1. **严格一致部分**：单体 192 维潜向量（零对象槽位/图边）、对照 `le-wm@8edfeb33` 实现的本地 `SIGReg(17, 1024)` / `ARPredictor` / `BatchNorm1d` 投影、Alg. S2 精确梯度流（实测 `L_fork` 对 `dh` 目标梯度 `0.0`，对 `h_ctx` 梯度 **`0.001293`**，`L_pred` 对 `k=1` 目标梯度 `0.016107`，`L_look` 对历史目标与 `k=1` 输入/目标梯度 `0.013842 / 0.032219`，`k=0, 3` 及 `k=2` 后续步梯度与损失差均为 `0.0`）、阶段一零 probe 损失与阶段二 `0.0` 主干漂移、论文 CEM 预算 `P=300, E=30, I=30/10`。
2. **因用户排除图像/大视觉模型及要求官方奖励所必需的适配**：
   - 像素 ViT-Tiny 替换为单体 MLP 状态编码器（接官方 `BatchNorm1d` projector）；
   - 因官方模拟器奖励定义在物理状态上（而非目标图像潜向量距离），阶段二在冻结主干后单独拟合后置状态读出头 `PostHocStateReadoutS55`，并以当前观测锚定差分读出 $o_t + D_\phi(\hat{h}_{t+h}) - D_\phi(h_t)$（同时另行报告论文 App. C.1 原生冻结 Ridge 探针 `M-ID` 与 `M-ID-Δ`）；
   - 动作块边界：共享数据集在 PushT / OGBench 上采用 `frameskip=5`（每 5 步块重复同一 `act_dim` 动作），Fetch 与 CausalWorld(`skip_frame=50`) 为 `frameskip=1`，与像素原论文把 5 个独立动作拼接成 `5 × act_dim` 块存在差异，特此如实注明，不宣称“与像素原版 100% 一致”。

---

## 3. 工程修复验证：逐值官方奖励核查（40,960 条实测转移）与训练预算说明

### 3.1 全 8 域逐值官方奖励核查（`verify_stage55.json` Check 6a / 6b / 7）

在 Stage 54 全部 8 个基准的验证集（6 个稠密域共 `30,720` 条实测转移做逐值精确检查 Check 6a；2 个 OGBench 稀疏域共 `10,240` 条静态 `frameskip=5` 转移做 Check 6b 透明诊断，不声称静态全 40,960 条零误差）以及 `OfficialEnvS55` 在线测试（Check 7）上核查 `official_simulator_reward_s55_torch` 与真实 `env.step()` 回报：

| 官方基准 | 核查样本数 | 逐值 MAE | p99 绝对误差 | MaxAbsErr | 说明 |
|---|---:|---:|---:|---:|---|
| `fetch_push` (`FetchPushDense-v4`) | 5,120 | `0.000000` | `0.000000` | `0.000000` | 逐值精确一致 |
| `fetch_slide` (`FetchSlideDense-v4`) | 5,120 | `0.000000` | `0.000000` | `0.000000` | 逐值精确一致 |
| `pusht` (`PushTEnv`, `frameskip=5`) | 5,120 | `0.000000` | `0.000000` | `0.000000` | 2-rect 解析多边形 IoU 逐值精确一致（含 650 个非零重叠步） |
| `cw_pushing` (`skip_frame=50`) | 5,120 | **`0.000003`** | **`0.000012`** | **`0.000023`** | **Stage 54 曾为 `MAE=1.144, MaxAbsErr=81.2735`**（因 `rot6` 测地角未复现上游 PyBullet 四元数双覆盖 `2*arccos(dot)` 符号翻转）；改用原生 `obs[35:39]/obs[52:56]` 原始四元数后误差降 **350 万倍** |
| `cw_picking` (`skip_frame=50`) | 5,120 | `0.000003` | `0.000011` | `0.000021` | 含关节速度惩罚项与 3D AABB 重叠 |
| `cw_stacking2` (`skip_frame=50`) | 5,120 | `0.000003` | `0.000012` | `0.000024` | 含两阶段切换、关节速度惩罚与双块重叠 |
| `ogbench_single` (`cube-single-play-v0`) | 5,120 + 在线 | — | — | 在线 `0.000000` | 静态 val 二值一致率 `99.551%`（`0` 假阳性，`23/5120` 为 5 子步中途掠过 4cm 又弹出的瞬时差异）；在线 `OfficialEnvS55` 修正 `term=True` 立即 break 后，未达标返回 `0.0`、达标返回 `1.0` 且 `term=True`（与奖励函数 `0.0` 误差）；规划器验证 `30cm -> 0.0, 8cm -> 0.0, 2cm -> 1.0`（零 L2 代理） |
| `ogbench_double` (`cube-double-play-v0`) | 5,120 + 在线 | — | — | 在线 `0.000000` | 静态 val 二值一致率 `100.0%`（`0` 假阳性）；在线达标 `1.0 / term=True` 与模型 `1.0` 精确一致 |

### 3.2 训练与评测预算透明对照

- **WhatIf-v6 系列（复用已获 Codex76 确认的 Stage 54 独立权重，零浪费重训）**：`whatif_v6_full`（`2.044M` 参数，0 死参数）、`ab_no_exo`（`2.019M`，仅移除外生残差注入路径，其余 6 组件不变）及 6 项单因素消融权重，统一训练预算 **`--steps 1000`、`bs=12/域`、`bf16`、`seed=20261211`**，共享 8 域每域 `1,536` 训练样本。
- **Stage 55 新训练 JEPA 基线（零旧权重改名沿用）**：`lewm_s55`（`13.025M` 参数）、`fork_jepa_s55_forks_only`（`13.025M` 参数）、`fork_jepa_s55`（`13.508M` 参数），均为 0 死参数。因 Epps-Pulley `SIGReg` 统计量与单域批大小 $B$ 呈线性比例（实测 `B_dom=12` 时正则弱 10.7 倍导致慢特征坍缩），严格采用官方 `lewm.yaml` / Fork-JEPA App. B.1 的 **`bs=128/域`** 标定，并给予 **`3,000` 步阶段一纯潜空间训练**（`lr=2e-4, wd=1e-3, bf16`，`309–396s`/模型，**参数量是 WhatIf 的 6.4 倍、更新步数是 WhatIf 的 3 倍**，杜绝“压弱基线”）+ **`1,500` 步阶段二冻结主干后置读出训练**（`7.4s`，主干漂移 `0.0`）。
- **统一论文级 CEM 评测协议**：全部 7 组主对比模型在完全相同的 16 个官方评测种子（`6400000..6400015`）上，运行 `H=5, P=300, E=30, init_std=1.0`，PushT `I=30` 轮、其余 7 域 `I=10` 轮，每执行 1 步重规划，全部 8 域仅使用 `official_simulator_reward_s55_torch`。

---

## 4. 实验结果一：反事实预测 `R²` 与 Fork-JEPA 原生 Ridge 探针（`test` 盲测集）

### 4.1 统一 8 域 Held-Out `test` 反事实预测对比（`k={2, 3}`）

数据来源：[`results/stage55/r2_s55_test.json`](../../results/stage55/r2_s55_test.json) 与 [`results/stage55/mid_probes_s55_test.json`](../../results/stage55/mid_probes_s55_test.json)。

| 模型 | 参数量 / 阶段一训练 | H1 Out R² | H1 Eff R² | H1 CT ↓ | **H5 Out R²** | **H5 Eff R²** | **H5 TgtEff R²** | **H5 CT ↓** | 原生 Ridge `M-ID` (h1/1-5) | 原生 `M-ID-Δ` pred (h1/1-5) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **WhatIf-v6 (Full, R2 规划)** | 2.04M / 1000步 | +79.87% | +81.90% | **0.0000** | **+82.61%** | **+84.15%** | **+9.52%** | **0.1363** | — | — |
| **WhatIf-v6 (Full, R3 回溯)** | 2.04M / 1000步 | +77.98% | +81.97% | **0.0000** | **+84.43%** | **+84.16%** | +9.51% | **0.1349** | — | — |
| WhatIf-v6 (w/o Exo, R2) | 2.02M / 1000步 | +80.31% | +82.35% | 0.0016 | +82.30% | +84.10% | +8.64% | 0.1453 | — | — |
| WhatIf-v6 (w/o Exo, R3) | 2.02M / 1000步 | +78.43% | +82.41% | 0.0017 | +84.19% | +84.12% | +8.87% | 0.1443 | — | — |
| LeWM-S55 (零 Probe) | 13.03M / 3000步 | -29.80% | -19.38% | 0.2983 | +55.04% | +51.06% | -202.83% | 0.6996 | +0.4276 / +0.3958 | +0.2534 / +0.2210 |
| **Fork-JEPA-S55 (`+forks` 臂)** | 13.03M / 3000步 | **-21.41%** | **-4.00%** | 0.2910 | +54.11% | **+51.37%** | -204.23% | 0.7059 | **+0.4279 / +0.4028** | **+0.2542** / +0.2165 |
| Fork-JEPA-S55 (完整 Alg. S2) | 13.51M / 3000步 | -83.27% | **+0.31%** | 0.2178 | +20.70% | +19.96% | -144.71% | 0.4853 | +0.3021 / +0.2788 | +0.1408 / +0.1209 |
| CF-JEPA-S55 (基于 LeWM-S55) | 13.03M / 3000步 | +15.36% | -19.38% | 0.2983 | +49.55% | +51.06% | -202.83% | 0.6996 | — | — |

**关键现象与人话机制解读**：
1. **去掉联合训练期 `0.5 × L_probe` 后，纯潜空间 JEPA 的真实表现清晰浮现**：`LeWM-S55` 与 `Fork-JEPA-S55 (+forks)` 在阶段一完全不看解码损失、仅靠 `L_pred + 0.09*SIGReg (+ 0.01*L_fork)` 训练后，在 `test` 上分别达到 **H5 Out `+55.04%` / `+54.11%`**（相比 Stage 54 含联合 probe 时的 `+61.55%` / `+64.87%` 下降约 `6.5–10.8 pp`，这直接量化了 Stage 54 联合 probe 带来的隐性收益）。
2. **`L_fork` 有效，但无 detach 双项 `L_look` 在状态空间 MLP 上存在显著慢特征收缩**：
   - 只加单步分叉差分（`fork_jepa_s55_forks_only`，原论文 Fig. 5 `+forks` 臂）相比 `LeWM-S55`，在 `H1 Out (+8.39 pp)`、`H1 Eff (+15.38 pp)`、`H5 Eff (+0.31 pp)`、原生 Ridge `M-ID (+0.0070)` 与 `M-ID-Δ_meas (+0.0147)` 上均有所提升，并在下文 5/6 个稠密控制任务上全面优于 `LeWM-S55`；
   - 完整照搬 Alg. S2 加上权重 `1.0` 且**输入与目标均保留梯度**的双项回看损失 `L_look` 后，状态空间 MLP 编码器缺乏像素 ViT 的空间块偏置，在 `L_pred + 2×L_look` 的三倍时序平滑拉力下更容易把快变接触动力学压平（后置读出 MSE 从 `0.1564` 升至 `0.3717`，H5 Out 从 `+54.11%` 降至 `+20.70%`），尽管其 `H1 Eff (+0.31%)` 仍是全部 JEPA 中唯一正值且 `H5 CT (0.4853)` 最低。这说明**状态空间复现与像素原论文存在真实的编码器模态差异**。
3. **WhatIf-v6 对比最强 Stage 55 纯潜空间 JEPA 基线**：即便在参数量少 **6.4 倍**、训练步数少 **3 倍**的条件下，`WhatIf-v6 (Full)` 在 `H5 Out` 上领先最强 JEPA（`+82.61%` vs `+55.04%`，**`+27.57 pp`**；R3 回溯 `+84.43%`），在 `H5 Eff` 上领先 **`+32.78 pp`**（`+84.15%` vs `+51.37%`），目标接触净效应 `H5 TgtEff` 为 **`+9.52%`**（单体 JEPA 因多体串扰全为负值 `-144.7% ~ -204.2%`），`H5` 非受控对象串扰 `CT` 降低 **3.6–5.1 倍**（`0.1363` vs `0.4853 / 0.6996`）。

---

## 5. 实验结果二：论文级预算 + 纯官方奖励 CEM 控制（逐任务分列回报与成功率）

> **统计与呈现纪律说明**：8 个官方基准的奖励量纲完全不同（如 Fetch 为负距离米数，PushT 为 0–1 面积重叠率，CausalWorld 为尺度高达 ±30 的势能差分+重叠积分，OGBench 为稀疏 `{0, 1}`），因此下文**严格分域报告官方回报（mean ± std）与官方二值/分数成功率**，**不用跨异量纲回报均值充当全面领先证据，也不对负基线回报计算无意义的相对提升百分比**。

数据来源：[`results/stage55/summary_stage55.json`](../../results/stage55/summary_stage55.json) 及各 `off8_cem_s55_*.json`（均在 16 个相同种子 `6400000..6400015`、`H=5, P=300, E=30, init_std=1.0`，PushT `I=30` / 其余 7 域 `I=10` 下实测）。

### 5.1 逐任务官方回报（Official Return Mean ± Std，越高越好）

| 官方基准（CEM 迭代） | WhatIf-v6 (Full) | WhatIf-v6 (w/o Exo) | LeWM-S55 (零Probe) | Fork-JEPA (`+forks`) | Fork-JEPA (Alg. S2) | CF-JEPA-S55 | Hold-Still | 该域最高回报 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `fetch_push` (`I=10`) | `-8.305 ± 3.615` | `-8.305 ± 3.615` | `-8.797 ± 3.716` | **`-8.243 ± 3.622`** | `-8.305 ± 3.615` | `-8.487 ± 3.535` | `-8.305 ± 3.615` | Fork (`+forks`) 略优 `0.06` |
| `fetch_slide` (`I=10`) | `-22.486 ± 8.175` | **`-22.136 ± 8.580`** | `-27.316 ± 8.754` | `-24.474 ± 7.168` | `-24.948 ± 8.213` | `-27.306 ± 8.179` | `-24.474 ± 7.168` | **WhatIf 系列** (+2.0~2.3 优 JEPA/Hold) |
| `pusht` (`I=30`) | `+5.430 ± 8.580` | `+6.212 ± 8.635` | **`+10.611 ± 8.497`** | `+9.545 ± 10.189` | `+8.306 ± 8.243` | `+8.498 ± 9.315` | `+5.474 ± 8.571` | **LeWM-S55 / Fork (`+forks`)** |
| `cw_pushing` (`I=10`) | **`+21.437 ± 31.145`** | `+8.647 ± 32.268` | `-29.512 ± 36.725` | `-20.015 ± 43.742` | `-36.410 ± 25.877` | `-18.805 ± 44.569` | `+5.580 ± 1.194` | **WhatIf-v6 (Full)** (+12.8 优 w/o Exo, +40.2 优 JEPA) |
| `cw_picking` (`I=10`) | **`+16.098 ± 9.377`** | `+13.101 ± 9.170` | `-8.559 ± 12.902` | `+3.469 ± 17.382` | `-31.994 ± 16.292` | `-18.290 ± 17.181` | `+5.342 ± 0.440` | **WhatIf-v6 (Full)** (+3.0 优 w/o Exo, +12.6 优 JEPA) |
| `cw_stacking2` (`I=10`) | `+8.965 ± 10.530` | **`+9.383 ± 14.178`** | `-25.850 ± 22.640` | `-13.813 ± 24.525` | `-44.506 ± 19.507` | `-20.498 ± 23.143` | `-38.943 ± 3.611` | **WhatIf 系列** (+22.8~23.2 优 JEPA) |
| `ogbench_single` (`I=10`, 稀疏 0/1) | `+0.000 ± 0.000` | `+0.000 ± 0.000` | `+0.000 ± 0.000` | `+0.000 ± 0.000` | `+0.000 ± 0.000` | `+0.000 ± 0.000` | `+0.000 ± 0.000` | **全部并列 `0.000`** |
| `ogbench_double` (`I=10`, 稀疏 0/1) | `+0.000 ± 0.000` | `+0.000 ± 0.000` | `+0.000 ± 0.000` | `+0.000 ± 0.000` | `+0.000 ± 0.000` | `+0.000 ± 0.000` | `+0.000 ± 0.000` | **全部并列 `0.000`** |

### 5.2 逐任务官方二值成功率与分数重叠率（Binary Success % / Fractional Success %）

| 官方基准 | WhatIf-v6 (Full) | WhatIf-v6 (w/o Exo) | LeWM-S55 | Fork (`+forks`) | Fork (Alg. S2) | CF-JEPA-S55 | Hold-Still |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fetch_push` | `6.2% / 6.2%` | `6.2% / 6.2%` | `6.2% / 6.2%` | `6.2% / 6.2%` | `6.2% / 6.2%` | `6.2% / 6.2%` | `6.2% / 6.2%` |
| `fetch_slide` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` |
| `ogbench_single` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` |
| `ogbench_double` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` |
| `pusht` (覆盖率/成功) | `0.0% / 10.9%` | `0.0% / 12.9%` | `0.0% / 24.9%` | `0.0% / 23.4%` | `0.0% / 18.3%` | `0.0% / 23.9%` | `0.0% / 10.9%` |
| `cw_pushing` (AABB重叠) | `0.0% / 1.6%` | `0.0% / 0.6%` | `0.0% / 0.2%` | `0.0% / 4.1%` | `0.0% / 2.3%` | `0.0% / 1.0%` | `0.0% / 9.3%` |
| `cw_picking` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.0% / 1.5%` |
| `cw_stacking2` | `0.0% / 0.0%` | `0.0% / 1.8%` | `0.0% / 2.5%` | `0.0% / 0.0%` | `0.0% / 2.0%` | `0.0% / 0.0%` | `0.0% / 11.7%` |

### 5.3 同 GPU（GPU 7）标准 `bs=1` 规划延迟对照（[`latency_bs1_same_gpu_s55.json`](../../results/stage55/latency_bs1_same_gpu_s55.json)）

| 模型 | `cw_pushing` (`H=5, P=300, I=10`) | `pusht` (`H=5, P=300, I=30`) | 说明 |
|---|---:|---:|---|
| `whatif_v6_full` | `2264.3 ms` | `6899.3 ms` | 8 内部子步 × 2 跳图传播，单步耗时较慢（约 JEPA 的 7.7–9.9 倍） |
| `ab_no_exo` | `2231.0 ms` | `6792.8 ms` | 去掉外生注入仅省 ~1.5% 延迟 |
| `fork_jepa_s55` / `fork_jepa_s55_forks_only` / `lewm_s55` / `cf_jepa_s55` | **`228.6–229.2 ms`** | **`888.1–902.9 ms`** | 逆向头仅训练期使用，验证了原论文推理零开销特性 |

**控制实验诚实分析（不夸大、不遮掩）**：
1. **清晰的领域结构分化（而非一面倒的“全面领先”）**：
   - 在 **3D 高维多体接触任务**（`cw_pushing`, `cw_picking`, `cw_stacking2`, `fetch_slide`，56D–84D 原生观测、9D 三指并行控制）上，单体潜空间 JEPA 因缺乏显式对象-关系结构与多体串扰导致推演偏移（在 CausalWorld 上，除 `Fork (+forks)` 在 `cw_picking` 取得 `+3.469` 外，其余 11 个 JEPA×CausalWorld 组合均为负回报，范围 `-44.506 ~ -8.559`），而 `WhatIf-v6` 系列在 4 项任务上全部明显领先（`+21.437`, `+16.098`, `+8.965`, `-22.486`）。
   - 在 **低维 5D 平面单目标 `PushT`**（`I=30`）上，按论文修复并升级预算后的 `LeWM-S55`（`+10.61`, `24.9%` Frac）与 `Fork-JEPA (+forks)`（`+9.54`, `23.4%` Frac）比 Stage 54 提升了 **2.15×–3.46×**，**真实超越了 `WhatIf-v6 (Full)`（`+5.43`, `10.9%` Frac）**；在 `fetch_push` 上 `Fork (+forks)`（`-8.243`）也以 `0.06` 略高于 `WhatIf-v6`（`-8.305`）。这证明我们没有削弱基线，也暴露了 `WhatIf-v6` 在纯 2D 平面推块上仍受短视界和 14D 实体化带来的规划保守性限制。
2. **纯官方稀疏 `{0, 1}` OGBench 与整体二值成功率依然很低**：
   - 彻底撤掉 Stage 54 的 OGBench 负 L2 代理后，在纯官方 `{0, 1}` 稀疏奖励与 `H=5` 短视界 CEM 下，**所有 7 个模型均无法在 5 步规划窗内盲采命中 4cm 目标球，因此全部返回 `0.000` 与 `0.0%` 成功率**；
   - 即便在稠密奖励域（`FetchSlide`, `PushT`, `CausalWorld`），短视界 `H=5` 无价值函数纯 CEM 也主要在获取接近/推靠阶段的高稠密回报，尚未达到高二值终态完成率（除 `FetchPush` 6.2% 外其余 7 域二值成功率均为 `0.0%`，而 CausalWorld 的 `Hold-Still` 因初始随机目标偶发与静止方块有微小重叠，在 `Frac` 上出现 `9.3% / 11.7%` 静态重叠但回报显著落后）。
3. **外生残差注入单因素消融（`whatif_v6_full` vs `ab_no_exo`）**：
   - 在 Stage 55 论文预算 + 精确四元数官方奖励下，保留外生残差注入在 `cw_pushing` 带来 **`+12.79`** 显著增益（`+21.44` vs `+8.65`）、`cw_picking` 带来 **`+3.00`** 增益（`+16.10` vs `+13.10`）；在 `cw_stacking2` 差距由 Stage 54 的 `-9.48` 缩小至 `-0.42`（`+8.97` vs `+9.38`），在 `pusht`（`-0.78`）与 `fetch_slide`（`-0.35`）略低、`fetch_push` 打平。在 `test` 预测上，`Full` 的 `H5 TgtEff R²`（`+9.52%` vs `+8.64%`）与 `H5 CT`（`0.1363` vs `0.1453`）均优于 `ab_no_exo`。
   - 其余 6 项单因素消融（`ab_no_mem`, `ab_no_delta`, `ab_no_switch`, `ab_no_inv`, `ab_hop1`, `ab_sub4`）的 `test` 预测结果已在 `r2_s55_test.json` 完整复核（`Full` 的 `H5 TgtEff = +9.52%` 保持全部 8 组 WhatIf 消融第一），其 Stage 54 本地预算控制证据保留于 `results/stage54/` 作为历史参考，未混入本表。

---

## 6. 验收结果三：最终 `WhatIf-v6` 权重原生机器人通道有效性检查（零重训）

针对 Codex76 第 7 项指摘，直接加载最终权重 `results/stage54/wm_s54_whatif_v6_full.pt`（不训练任何新参数），在全 8 域 `test` 集上**保持 14D `ent_hist` 逐位完全不变**，仅将 `obs_hist` 中的机器人专属通道替换为训练集均值，测量实体位姿预测偏移量、`H5` 实体 `R²` 跌幅，并拆分报告原生通道自身的预测 `R²`（数据来源：[`whatif_native_obs_audit_s55_test.json`](../../results/stage55/whatif_native_obs_audit_s55_test.json)）：

| 官方基准 | 屏蔽的原生机器人通道 | 实体预测最大偏移 `Max |Δpose|` | 实体预测 `RMS Δ` | 实体 H5 Out R² 跌幅 | 位置/线速度子通道 H1 / H5 预测 R² | 高频关节/角速度子通道 H1 / H5 R² |
|---|---|---:|---:|---:|---:|---:|
| `fetch_push` | 速度通道 `obs[14:25]` | **`0.9837`** | `0.0663` | **`+20.38 pp`** | 物体线速度 `+26.11% / -35.43%` | 物体角速度 `-16.14% / -89.29%` |
| `fetch_slide` | 速度通道 `obs[14:25]` | **`1.0122`** | `0.0633` | **`+21.06 pp`** | 物体线速度 `+31.04% / +3.42%` | 物体角速度 `-18.73% / -55.69%` |
| `ogbench_single` | 关节位置/速度 `obs[0:12,18]` | **`0.5028`** | `0.0340` | `+0.00 pp` | **关节位置 `+97.77% / +87.91%`** | 关节速度 `-56.38% / -137.21%` |
| `ogbench_double` | 关节位置/速度 `obs[0:12,18]` | **`0.3621`** | `0.0221` | `-0.03 pp` | **关节位置 `+98.02% / +88.38%`** | 关节速度 `-59.93% / -147.84%` |
| `pusht` | 完整 5D 原生观测 `obs[0:5]` | **`0.4696`** | `0.0509` | `+1.32 pp` | **5D 原生观测 `+94.46% / +87.73%`** | — |
| `cw_pushing` | 三指关节位置/速度 `obs[1:19]` | **`0.4588`** | `0.0468` | `+0.14 pp` | **三指关节位置 `+68.49% / +39.36%`** | 三指关节速度 `-76.06% / -111.51%` |
| `cw_picking` | 三指关节位置/速度 `obs[1:19]` | **`0.8838`** | `0.0460` | `+0.07 pp` | **三指关节位置 `+67.54% / +35.35%`** | 三指关节速度 `-109.35% / -122.66%` |
| `cw_stacking2` | 三指关节位置/速度 `obs[1:19]` | **`0.4852`** | `0.0387` | `+0.08 pp` | **三指关节位置 `+66.03% / +37.48%`** | 三指关节速度 `-74.69% / -138.03%` |

**诚实验收结论**：
- **已证实**：最终训练权重确已将原生机器人通道实质接入 `obs_enc / obs_upd / obs_dec`——在 `ent_hist` 逐位冻结的条件下，仅屏蔽机器人通道即可在全部 8 域引起 `0.36–1.01` 的实体预测位移变化，Fetch 上更直接导致实体 `H5 R²` 暴跌 **`20.4–21.1 pp`**；同时自回归原生观测头能高精度预测 OGBench 6 自由度关节位置（`+97.8% / +87.9%`）与 CausalWorld 9 自由度三指关节位置（`+66.0%–68.5%`）。
- **如实暴露的局限**：`obs_dec` 当前采用位置残差形式 `on_next = on_cur + delta`，对连续关节位置极佳，但对 `dt=0.20s` 跨步后快速振荡回归零均值的**高频关节速度 / 物体角速度**存在过冲（`R²` 为负）；后续若需精细预测关节角速度，可将位置/速度分别采用残差与直接预测头（本轮按要求不新开无关分支）。

---

## 7. Stage 54 → Stage 55 改前后核心变化、复现命令与未完成局限

### 7.1 改前后关键影响对照

| 核对维度 | Stage 54 数值 | Stage 55 数值 | 变动原因 |
|---|---:|---:|---|
| `cw_pushing` 奖励函数 `MaxAbsErr` | `81.2735` | **`0.000023`** | 修复上游 PyBullet 四元数双覆盖符号 |
| OGBench CEM 规划评分 | 负 L2 距离代理 | **纯官方稀疏 `{0, 1}`** | 严格执行用户“无自定义代理”要求 |
| Fork-JEPA 阶段一 `0.5 × L_probe` | 混入主干联合训练 | **严格移出（`0.0` 主干漂移）** | 消除梯度裁剪干扰与额外主干监督 |
| Fork-JEPA stop-grad & lookback | 写反 + 误用 `k=2` + `lam_fork=1.0` | **仅 detach `dh` + 仅 `k=1` + `lam_fork=0.01`** | 逐行对齐 `arXiv:2611.28350` Alg. S2 / Tab. S2 / App. A.6 |
| LeWM / Fork (`+forks`) `test` H5 Out R² | `+61.55% / +64.87%` | **`+55.04% / +54.11%`**（Alg. S2 `+20.70%`） | 移除联合 probe + 真实暴露 `L_look` 在状态空间 MLP 的收缩效应 |
| LeWM / Fork (`+forks`) PushT 官方回报 | `+4.93 / +2.76` | **`+10.61 / +9.54`**（Alg. S2 `+8.31`） | 官方 `B_dom=128` SIGReg 标定 + 3,000 步收敛 + `P=300, I=30` |
| WhatIf-v6 (Full) `cw_stacking2` 官方回报 | `+5.28` | **`+8.97`** | 升级到论文 CEM 预算 `P=300, E=30, I=10` |

### 7.2 可复现命令清单

```bash
# 1. 运行 Stage 55 全部 10 项静态/梯度流/逐值奖励/稀疏规划验收检查
/tmp/whatif-s48-venv/bin/python -m whatif.stage55.verify_stage55

# 2. 复现 Stage 54 WhatIf-v6 权重训练（注意显式 --steps 1000，Stage 55 直接复用已保存权重）
/tmp/whatif-s48-venv/bin/python -m whatif.stage54.train_and_eval_s54 --mode train --models whatif_v6_full ab_no_exo --steps 1000 --bf16

# 3. 训练 Stage 55 两阶段纯潜空间 JEPA 基线（阶段一零 probe，3000 步 B_dom=128 + 阶段二 1500 步冻结读出）
/tmp/whatif-s48-venv/bin/python -m whatif.stage55.train_and_eval_s55 --mode train_jepa --models fork_jepa_s55 fork_jepa_s55_forks_only lewm_s55 --steps 3000 --readout_steps 1500 --batch_size 128 --lr 2e-4 --bf16

# 4. 评测 test 反事实预测 R²、Fork-JEPA 原生 Ridge M-ID 探针、以及最终 WhatIf 原生通道验收
/tmp/whatif-s48-venv/bin/python -m whatif.stage55.train_and_eval_s55 --mode eval_r2 --models all --eval_split test
/tmp/whatif-s48-venv/bin/python -m whatif.stage55.train_and_eval_s55 --mode eval_mid --eval_split test
/tmp/whatif-s48-venv/bin/python -m whatif.stage55.train_and_eval_s55 --mode audit_native --eval_split test

# 5. 运行论文级预算纯官方奖励 CEM（P=300, E=30, I=30 PushT / I=10 其余 7 域）与汇总出图
/tmp/whatif-s48-venv/bin/python -m whatif.stage55.train_and_eval_s55 --mode eval_cem --models whatif_v6_full ab_no_exo lewm_s55 fork_jepa_s55_forks_only fork_jepa_s55 cf_jepa_s55 hold_still
/tmp/whatif-s48-venv/bin/python -m whatif.stage55.summarize_and_plot_s55
```

### 7.3 尚存局限与后续方向（不保证目标达成或 ICML Oral）

1. **短视界纯官方稀疏奖励下的零成功率瓶颈**：在无终态价值函数或潜空间目标匹配的纯 `H=5` 官方稀疏 `{0, 1}` CEM 下，OGBench 全部模型均为 `0.0%`，且其余 7 域二值成功率亦处于低位（仅 FetchPush `6.2%`）；要提升真实任务完成率，后续需结合学习到的值函数 / 更长规划视界或分层子目标，而非手写几何代理奖励。
2. **WhatIf 规划延迟与 PushT 差距**：`WhatIf-v6` 在 `P=300, I=10/30` 下的 `bs=1` 延迟为 `2.26s / 6.90s`，约为单体 JEPA（`0.23s / 0.90s`）的 8–10 倍，且在 5D 平面 PushT 上落后于 `LeWM-S55` 与 `Fork-JEPA (+forks)`；后续需继续压缩图传播子步延迟并改进低维平面推块探索。
3. **单种子与动作块边界**：本轮仍为单训练种子（`20261211`）快速迭代且 PushT / OGBench 采用单动作重复 `frameskip=5`（非 5 独立动作拼接块）；核心协议完全收敛后再做多种子置信区间检验。
4. **独立只读 Codex 验收**：本报告交付前已调用服务器只读 `codex` 对照 `fork_jepa_paper_spec_s55.json`、源码、JSON 与本报告逐项复核（初审记录落盘于 [`codex_audit_s55.txt`](../../results/stage55/codex_audit_s55.txt)，逐项修复后的复审记录落盘于 [`codex_audit_s55_recheck.txt`](../../results/stage55/codex_audit_s55_recheck.txt)）。
