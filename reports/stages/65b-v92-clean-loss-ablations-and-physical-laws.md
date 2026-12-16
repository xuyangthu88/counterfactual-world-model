# Stage 65b：锁定版 `WhatIf-v9.2` 干净损失消融（$\mathcal{L}_{\mathrm{inv}} / \mathcal{L}_{\mathrm{ms}}$）、`w/o switch msg` 源码界定与零标签物理规律诊断

> **核心结论速览**：本阶段严格锁定 Stage 65 `WhatIf-v9.2`（`2,634,495` 参数，不切 v9.3/v9.4，不改动核心架构与官方基线），完成了四组严格同初态干净损失消融（单 seed `6501`，5,000 步）、`w/o switch msg` 源码级界定、训练态 `WhatIf-v9.2` 零标签物理规律只读诊断、ICML 2027 论文增补定稿以及独立只读 Codex 两轮核验：
> 1. **干净损失项消融（`167/167` 共享初始张量 `0.0` 差，完全一致的 `batch_sha256` 与 `tf_sha256`，保留 `inv_act_head` 且关 $\mathcal{L}_{\mathrm{inv}}$ 时梯度精确为 `0.0`，单 seed `6501`，2,048 测试根）**：
>    - **`Full`（锁定主线，best `@3200 ema`，val `0.5098`）**：H1 被动 PosEff **`+53.73%`**（RMSE `0.1539`）/ PosDisp **`+68.37%`**（`0.1235`），H5 PosEff **`+36.89%`**（`0.3691`）/ PosDisp **`+58.60%`**（`0.2864`）；H1/H5 M-ID-$\Delta$（Passive）`+43.36% / +36.57%`；H1/H5 Contact AUROC/AP `0.9365/0.7588` 与 `0.9137/0.5749`。
>    - **`w/o L_inv`（best `@3200 ema`，val `0.5030`）**：H1 被动 PosEff **`+53.92%`**（`+0.20 pp`）/ PosDisp **`+68.55%`**，H5 PosEff **`+37.17%`**（`+0.28 pp`）/ PosDisp **`+59.33%`**；验证集得分（`-0.0067`）、H1 M-ID-$\Delta$（`-0.46 pp`）、H5 Contact AUROC/AP（`0.8990/0.5666`）与 `PushT`（`-4.68/-4.94 pp`）略低于 `Full`，单 seed 测试总体与 `Full` 基本持平（诚实披露 $\mathcal{L}_{\mathrm{inv}}$ 权重 `0.05` 在单 seed 下近中性，论文保留锁定版 `Full` 主线并如实报告）。
>    - **`w/o L_ms`（best `@4800 raw`，val `0.4030`）**：H1 被动 PosEff 骤降 **`-5.82 pp`** 至 **`+47.90%`**、PosDisp 骤降 `-12.85 pp` 至 `+55.52%`；H5 PosEff 骤降 **`-9.21 pp`** 至 **`+27.68%`**、PosDisp 骤降 `-8.99 pp` 至 `+49.61%`；H1/H5 M-ID-$\Delta$ 分别降 `-4.76 / -9.23 pp`；H1/H5 Contact AUROC/AP 降至 `0.8986/0.7292` 与 `0.8777/0.4460`，且第 400–800 步出现剧烈开环训练震荡（loss 飙升至 `56.65`）。
>    - **`w/o L_inv & L_ms`（best `@3600 ema`，val `0.4456`）**：H1 被动 PosEff 降 **`-4.43 pp`** 至 **`+49.29%`**、H5 降 **`-4.76 pp`** 至 **`+32.13%`**，在**全部 8/8 域的 H1 与 H5 上均全面落后于 `Full`**（`PushT` 退化最重达 `-19.91 / -16.65 pp`）。结论：**$\mathcal{L}_{\mathrm{ms}}$ 是稳定多步反事实推演与保持跨视界精度的核心必需项**。
> 2. **`w/o switch msg` 精确源码含义**：仅去除接触子图 $\mathcal{M}_{\mathrm{con}}$ 中单条轨迹相邻物理子步间的接触门控瞬态变化残差 $\alpha_{\mathrm{sw}} |\Delta e^{\mathrm{con}}_{j\to i}| \mathbf{m}_{\mathrm{sw}}(\mathbf{f}^{\mathrm{edge}}_{j\to i}, e^{\mathrm{con}}_{j\to i}, \Delta e^{\mathrm{con}}_{j\to i})$（[whatif_v92_s65.py](../../whatif/stage65/whatif_v92_s65.py) L301–310, L854–862, L913–915, L1023–1035）。它**既不是**旧版跨候选动作分支差分消息（`delta_msg`，v9.2 已彻底删除），**也不是**去掉接触边存在性本身（`w/o switch msg` 仍完整保留有向接触门控 $e^{\mathrm{con}}_{j\to i}$ 与基础消息 $\mathbf{m}_{\mathrm{base}}$）。
> 3. **零图标签涌现物理规律只读诊断（`wm_s65_whatif_v92_main.pt`，2,048 测试根）**：无接触/方向标签训练下，自发涌现仿真接触边发现（H1/H5 AUROC/AP `0.936/0.759` 与 `0.914/0.575`）、兄弟分支动作差分接触重连（H1 域宏平均 **`90.0%`**，汇总 `1,846/2,074 = 89.0%`；H5 域宏平均 `76.3%`，汇总 `778/921 = 84.5%`）、非对称主动驱动定向（$\lambda_{\mathrm{asym}}=0$ 下 `EE→OBJ` 定向 **`93.8%`**，门控 `0.226` vs `0.024` = `9.4×`，单向断边选择比中位数 **`32.5×` H1 / `46.8×` H5**）、`OGB-Double` 垂直支撑定向（488 几何堆叠步 **`95.7%`** 下层$\to$上层，`3.6×`；`CW-Stack2` 测试集垂直堆叠步为 `0` 步）、`CW-Stack2` 物体间仿真接触非对称度收缩至 `0.375`（较主动推动对称 `2.15×`）、静态边界截断显著位移（7 域 `0.26–4.97 cm`、`PushT` `19.74 px`），以及块均门控切换尖峰 `6.2×` 与展平兄弟 `(0,1)` 被动位移相关 $\rho_{\mathrm{gt}}=0.558/0.555$。
> 4. **独立只读 Codex 两轮核验**：Pass 1（[codex_s65_loss_ablation_and_paper_audit.md](../../results/stage65/codex_s65_loss_ablation_and_paper_audit.md)）确认干净消融实现与物理诊断计算 **PASS**、全部生成表 `1,076/1,076` 与 `1,684/1,684` 数值一致，并检出论文正文/公式/生成器 27 项微瑕；全部修复后 Pass 2（[codex_s65_loss_ablation_and_paper_audit_pass2.md](../../results/stage65/codex_s65_loss_ablation_and_paper_audit_pass2.md)）确认 **10/10 数值项全部 RESOLVED、全部重生成表 0 数值偏差**，随后将最后 5 项文档/JSON 溯源微瑕（含落盘 [loss_ablation_verify_s65.json](../../results/stage65/loss_ablation_verify_s65.json)）一并彻底闭环。

![Stage 65b Clean Loss Ablations and Emergent Physical Laws](./assets/65b-v92-loss-ablations-and-physical-laws.png)

---

## 一、`w/o switch msg` 精确代码界定与概念辨析

在 [whatif_v92_s65.py](../../whatif/stage65/whatif_v92_s65.py)（L301–310, L854–862, L913–915, L1023–1035）中，接触子图 $\mathcal{M}_{\mathrm{con}}$ 的每条有向边 $(j \to i)$ 消息构造为：

$$\mathbf{m}_{j\to i} = \mathbf{m}_{\mathrm{base}}(\mathbf{f}^{\mathrm{edge}}_{j\to i}) + \alpha_{\mathrm{sw}}\,|\Delta e^{\mathrm{con}}_{j\to i}|\,\mathbf{m}_{\mathrm{sw}}\!\bigl(\mathbf{f}^{\mathrm{edge}}_{j\to i},\, e^{\mathrm{con}}_{j\to i},\, \Delta e^{\mathrm{con}}_{j\to i}\bigr), \qquad \Delta e^{\mathrm{con}}_{j\to i} = \bigl(e^{\mathrm{con}}_{j\to i} - e^{\mathrm{prev}}_{j\to i}\bigr)\,\mathbb{I}_{\mathrm{prev}}.$$

- **哪类消息被去掉**：`ab_v92_no_switch`（`use_switch_msg=False`）仅移除第二项瞬态切换残差 $\alpha_{\mathrm{sw}} |\Delta e^{\mathrm{con}}_{j\to i}| \mathbf{m}_{\mathrm{sw}}$（`switch_msg` MLP 与标量 `switch_msg_scale`，共 `39,889` 参数；共享其余 `162/162` 初始张量）。该项由同一条推演轨迹内相邻物理子步之间的接触门控变化量 $\Delta e^{\mathrm{con}}$ 幅值门控（$e^{\mathrm{prev}}$ 每子步更新一次并跨动作块持续维护）：当学习门控处于稳态（$\Delta e^{\mathrm{con}} = 0$）时该项精确为 $0$，仅在门控打开/关闭（接触建立或脱离）瞬间注入瞬态冲击/释放修正。
- **与“跨动作差分”的区别**：完全不同。`switch_msg` 是**单条轨迹内部相邻物理子步的时间差分**，不读取任何其他候选动作分支；旧版跨动作参考分支差分消息 `delta_msg` 在 `WhatIf-v9.2` 中已完全删除（`zero_delta_msg_keys = true`）。
- **与“边存在性”的区别**：完全不同。边存在性由稀疏有向接触门控 $e^{\mathrm{con}}_{j\to i} \in [0, 1]$ 控制，`w/o switch msg` 完整保留接触子图掩码、门控 $e^{\mathrm{con}}_{j\to i}$、基础消息 $\mathbf{m}_{\mathrm{base}}$ 与局部冲量解码（实测 `w/o switch msg` H1 Contact AUROC/AP 仍达 `0.9288 / 0.7256`），而去掉图结构与边存在性的消融是 `w/o graph`（H1 PosEff 塌缩至 `-0.25%`）。

---

## 二、四组干净损失消融（单 Seed `6501`）与对等性审计

### 1. 严格变量控制与只读校验（[loss_ablation_verify_s65.json](../../results/stage65/loss_ablation_verify_s65.json) & [loss_ablation_eval_s65.json](../../results/stage65/loss_ablation_eval_s65.json)）

| 对等性核验项 | `Full` (`whatif_v92_main`) | `w/o L_inv` (`ab_v92_no_inv`) | `w/o L_ms` (`ab_v92_no_ms`) | `w/o L_inv & L_ms` (`ab_v92_no_inv_no_ms`) |
|---|---:|---:|---:|---:|
| 完成状态 / 总优化步数 | `completed=true` / `5000` | `completed=true` / `5000` | `completed=true` / `5000` | `completed=true` / `5000` |
| 训练 Seed / 参数量 | `6501` / `2,634,495` | `6501` / `2,634,495` | `6501` / `2,634,495` | `6501` / `2,634,495` |
| 共享初态匹配 / 最大差 | `167/167` / `0.0` | `167/167` / `0.0` | `167/167` / `0.0` | `167/167` / `0.0` |
| `inv_act_head` 保留与最大梯度 | 保留 / `2.34e-3` | 保留 / **`0.0`** | 保留 / `2.34e-3` | 保留 / **`0.0`** |
| `batch_sha256`（前 16 位） | `29104094e928ec55` | `29104094e928ec55` (一致) | `29104094e928ec55` (一致) | `29104094e928ec55` (一致) |
| `tf_sha256`（前 16 位） | `cab34e4b9e3482d9` | `cab34e4b9e3482d9` (一致) | `cab34e4b9e3482d9` (一致) | `cab34e4b9e3482d9` (一致) |
| 预检代数损失误差（FP32） | — | `6.88e-7` | `6.37e-7` | `3.71e-7` |
| 最优检查点 / Val 选模得分 | `3200 (ema)` / `0.5098` | `3200 (ema)` / `0.5030` | `4800 (raw)` / `0.4030` | `3600 (ema)` / `0.4456` |

> 说明：9 项主损失权重 `(3.5, 2.0, 3.5, 3.5, 5.0, 5.0, 7.5, 1.5, 4.0)`、稀疏正则、数据切分、评价与验证集选模规则（`0.55*H1_PE + 0.35*H5_PE + 0.10*H1_PD`）四组完全一致；所有实验运行在无 ECC 报错的健康 GPU（避开 GPU 4 与 GPU 8）。

### 2. 全 8 域测试集总表（`2,048` 根，含 4 组干净损失消融 + 2 组结构消融）

| 变体 (Seed 6501) | 参数 / 共享初态 | 最优步 / Val 得分 | H1 被动 PosEff (RMSE) | H1 被动 PosDisp (RMSE) | H5 被动 PosEff (RMSE) | H5 被动 PosDisp (RMSE) | H1 All/EE/Pro Eff R² | H1 M-ID (Pass.) | H1/H5 M-ID-Δ (Pass.) | H1 Contact AUROC/AP | H5 Contact AUROC/AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `WhatIf-v9.2` Full | 2.63M / 167/167 | 3200 (ema) / 0.5098 | +53.73% (0.1539) | +68.37% (0.1235) | +36.89% (0.3691) | +58.60% (0.2864) | +89.1% / +92.4% / +83.6% | +73.32% | **+43.36%** / +36.57% | 0.9365 / 0.7588 | 0.9137 / 0.5749 |
| `w/o L_inv` | 2.63M / 167/167 | 3200 (ema) / 0.5030 | **+53.92%** (0.1534) | **+68.55%** (0.1236) | **+37.17%** (0.3679) | **+59.33%** (0.2843) | +89.3% / +92.4% / +84.0% | +76.38% | +42.90% / **+36.69%** | **0.9375 / 0.7644** | 0.8990 / 0.5666 |
| `w/o L_ms` | 2.63M / 167/167 | 4800 (raw) / 0.4030 | +47.90% (0.1696) | +55.52% (0.1591) | +27.68% (0.4006) | +49.61% (0.3389) | +87.1% / +91.2% / +81.8% | +68.06% | +38.59% / +27.34% | 0.8986 / 0.7292 | 0.8777 / 0.4460 |
| `w/o L_inv & L_ms` | 2.63M / 167/167 | 3600 (ema) / 0.4456 | +49.29% (0.1651) | +59.15% (0.1498) | +32.13% (0.3857) | +53.92% (0.3114) | +87.4% / +91.1% / +83.6% | +74.06% | +39.51% / +31.58% | 0.9119 / 0.7218 | 0.8874 / 0.4870 |
| `w/o switch msg` | 2.59M / 162/162 | 5000 / — | +51.80% (0.1556) | +67.67% (0.1233) | +35.34% (0.3723) | +58.31% (0.2859) | +88.3% / +91.5% / +84.0% | **+80.62%** | +42.55% / +34.12% | 0.9288 / 0.7256 | **0.9222** / 0.5378 |
| `w/o graph` | 1.34M / 98/98 | 5000 / — | -0.25% (0.2559) | +34.99% (0.2023) | -0.36% (0.4901) | +26.69% (0.4699) | +75.9% / +92.7% / +82.1% | +46.06% | -1.08% / -2.73% | 0.5000 / 0.2799 | 0.5000 / 0.1500 |

### 3. 全 8 域逐域 H1 / H5 被动物体 `PosEff R²` 对比（含相对 `Full` 精确全精度差值）

| 领域 | 视界 | `Full` (`PosEff / PosDisp`) | `w/o L_inv` (Δ vs Full) | `w/o L_ms` (Δ vs Full) | `w/o Both` (Δ vs Full) | `w/o Switch` (Δ vs Full) |
|---|---|---:|---:|---:|---:|---:|
| `fetch_push` | H1 | +72.66% / +88.56% | +74.96% (+2.31 pp) | +65.92% (-6.73 pp) | +68.62% (-4.03 pp) | +66.82% (-5.84 pp) |
| `fetch_push` | H5 | +36.17% / +66.48% | +39.22% (+3.05 pp) | +26.57% (-9.60 pp) | +32.09% (-4.08 pp) | +37.68% (+1.51 pp) |
| `fetch_slide` | H1 | +62.79% / +92.87% | +61.74% (-1.05 pp) | +62.04% (-0.75 pp) | +61.38% (-1.41 pp) | +62.39% (-0.40 pp) |
| `fetch_slide` | H5 | +38.58% / +85.05% | +38.58% (-0.00 pp) | +23.74% (-14.84 pp) | +35.01% (-3.57 pp) | +35.97% (-2.61 pp) |
| `ogbench_single` | H1 | +87.47% / +91.61% | +88.24% (+0.76 pp) | +83.88% (-3.60 pp) | +85.98% (-1.49 pp) | +86.48% (-0.99 pp) |
| `ogbench_single` | H5 | +77.74% / +95.10% | +77.24% (-0.50 pp) | +69.24% (-8.50 pp) | +73.65% (-4.09 pp) | +77.40% (-0.34 pp) |
| `ogbench_double` | H1 | +86.67% / +90.33% | +88.52% (+1.85 pp) | +82.24% (-4.43 pp) | +86.52% (-0.15 pp) | +88.60% (+1.92 pp) |
| `ogbench_double` | H5 | +71.53% / +93.53% | +74.10% (+2.57 pp) | +64.04% (-7.49 pp) | +68.29% (-3.24 pp) | +70.23% (-1.30 pp) |
| `pusht` | H1 | +64.71% / +72.63% | +60.04% (-4.68 pp) | +44.81% (-19.90 pp) | +44.80% (-19.91 pp) | +67.63% (+2.92 pp) |
| `pusht` | H5 | +47.32% / +70.04% | +42.38% (-4.94 pp) | +23.06% (-24.26 pp) | +30.67% (-16.65 pp) | +52.18% (+4.85 pp) |
| `cw_pushing` | H1 | +12.03% / +34.96% | +9.36% (-2.67 pp) | +14.02% (+1.98 pp) | +8.86% (-3.18 pp) | +8.25% (-3.78 pp) |
| `cw_pushing` | H5 | +4.26% / +17.31% | +3.62% (-0.65 pp) | -0.52% (-4.78 pp) | +2.86% (-1.40 pp) | -3.00% (-7.27 pp) |
| `cw_picking` | H1 | +23.83% / +38.90% | +28.55% (+4.71 pp) | +14.83% (-9.01 pp) | +19.64% (-4.20 pp) | +15.08% (-8.75 pp) |
| `cw_picking` | H5 | +12.07% / +22.50% | +13.82% (+1.75 pp) | +5.50% (-6.57 pp) | +8.47% (-3.60 pp) | +3.42% (-8.65 pp) |
| `cw_stacking2` | H1 | +19.63% / +37.12% | +19.99% (+0.35 pp) | +15.49% (-4.14 pp) | +18.54% (-1.10 pp) | +19.16% (-0.47 pp) |
| `cw_stacking2` | H5 | +7.46% / +18.82% | +8.41% (+0.95 pp) | +9.78% (+2.32 pp) | +5.98% (-1.48 pp) | +8.84% (+1.38 pp) |

---

## 三、零图标签物理规律与因果图只读诊断（[eval_physical_laws_s65.py](../../whatif/stage65/eval_physical_laws_s65.py) / [physical_laws_diag_s65.json](../../results/stage65/physical_laws_diag_s65.json)）

在冻结训练权重 `wm_s65_whatif_v92_main.pt` 与全 8 域 `2,048` 正式测试根上只读评估（零接触/方向标签训练，$\lambda_{\mathrm{asym}}=0$）：

| 领域 | H1 Contact AUROC/AP | H5 Contact AUROC/AP | New / Lost Contact AP | H1 / H5 Rewire Acc (n) | Act. Orient. (EE→O / O→EE) | One-Way Cut Sel. H1/H5 | Static Cut Shift (H1) | Block \|Δē\| Sw./St.0 | GT ρ_H1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fetch_push` | 0.902 / 0.802 | 0.942 / 0.771 | 0.401 / 0.682 | 88.3% (248) / 87.5% (64) | 95.7% (0.216 / 0.032) | 34.7× / 54.0× | 4.97 cm | 0.124 / 0.028 | 0.927 |
| `fetch_slide` | 0.943 / 0.676 | 0.975 / 0.419 | 0.169 / 0.659 | 89.1% (64) / 90.0% (20) | 87.7% (0.226 / 0.038) | 34.1× / 56.6× | 4.52 cm | 0.091 / 0.011 | 0.981 |
| `ogbench_single` | 0.975 / 0.975 | 0.966 / 0.944 | 0.470 / 0.725 | 94.4% (144) / 95.3% (215) | 99.9% (0.461 / 0.030) | 55.6× / 63.8× | 1.40 cm | 0.196 / 0.029 | 0.614 |
| `ogbench_double` | 0.989 / 0.970 | 0.978 / 0.929 | 0.465 / 0.680 | 96.4% (168) / 88.8% (242) | 99.3% (0.539 / 0.027) | 52.2× / 59.6× | 0.68 cm | 0.220 / 0.012 | 0.643 |
| `pusht` | 0.896 / 0.953 | 0.867 / 0.811 | 0.649 / 0.714 | 91.9% (270) / 82.7% (266) | 100.0% (0.236 / 0.025) | 30.9× / 39.7× | 19.74 px | 0.132 / 0.050 | 0.347 |
| `cw_pushing` | 0.901 / 0.519 | 0.919 / 0.330 | 0.320 / 0.830 | 84.4% (424) / 61.0% (82) | 92.8% (0.028 / 0.009) | 11.6× / 21.0× | 0.50 cm | 0.016 / 0.003 | 0.344 |
| `cw_picking` | 0.926 / 0.589 | 0.854 / 0.341 | 0.439 / 0.894 | 85.9% (334) / 66.7% (6) | 86.4% (0.051 / 0.017) | 10.1× / 22.1× | 0.44 cm | 0.032 / 0.003 | 0.286 |
| `cw_stacking2` | 0.960 / 0.586 | 0.810 / 0.054 | 0.300 / 0.855 | 89.8% (422) / 38.5% (26) | 88.3% (0.048 / 0.014) | 8.4× / 17.8× | 0.26 cm | 0.031 / 0.002 | 0.321 |
| **8 域汇总** | **0.936 / 0.759** | **0.914 / 0.575** | **0.402 / 0.755** | **90.0% (89.0% pooled) / 76.3% (84.5% pooled)** | **93.8% (0.226 / 0.024, 9.4×)** | **32.5× / 46.8× (med.)** | **0.26–4.97 cm / 19.7 px** | **0.105 / 0.017 (6.2×)** | **0.558** |

- **双物体垂直支撑与互作用**：`ogbench_double` 满足几何垂直堆叠（$|\Delta z| > 3\text{ cm}, d_{xy} < 8\text{ cm}$）的 `488` 步中，`lower -> upper` 门控定向率达 **`95.7%`**（`0.0130` vs `0.0036` = `3.62×`）；`cw_stacking2` 测试集垂直堆叠步为 **`0` 步**（诚实标明未观测到垂直堆叠样本）。在 `cw_stacking2` 的 `147` 对仿真器 `OBJ<->OBJ` 接触上，非对称度由主动推动的 `0.807` 收缩 `2.15×` 至 **`0.375`**（`ogbench_double` `293` 对混合接触为 `0.579`）。
- **诚实范围边界**：原稿中的独立合成套件（`CoPhy` / `BallsCF` 弹性碰撞/塔塌落）不在 Stage 65 评测范围内，论文已明确标注未评。

---

## 四、独立只读 Codex 两轮核验与归档产物

- **Pass 1 审计**（[codex_s65_loss_ablation_and_paper_audit.md](../../results/stage65/codex_s65_loss_ablation_and_paper_audit.md)）：干净消融实现与对等性 **PASS**、物理规律诊断计算 **PASS**（28 项汇总误差 $\le 7.11\times 10^{-15}$）、全部 7 张结果表 `1,076/1,076` 数值一致；检出论文正文/公式/生成器 27 项微瑕（含 `appendix/add_results.tex` PushT H5 EE Disp `+97.4%` 笔误及全精度 pp 舍入差）。
- **Pass 2 复核**（[codex_s65_loss_ablation_and_paper_audit_pass2.md](../../results/stage65/codex_s65_loss_ablation_and_paper_audit_pass2.md)）： verdicts `PASS_WITH_MINOR_DISCREPANCIES`（**10/10 数值项全部 RESOLVED，全部重生成表 0 数值偏差**）；剩余 5 项微瑕已立刻闭环（持久化 [loss_ablation_verify_s65.json](../../results/stage65/loss_ablation_verify_s65.json) 并由论文脚本动态断言 `inv_act_head_max_abs_grad == 0.0`、补全 Eq. 9 的 $\operatorname{sat}_{\mathrm{se2}}$ 与 RMS 归一化口径说明），论文 `main.pdf` 重新编译通过（18 页，正文严格 8 页，0 错误 / 0 `Overfull \hbox`）。

### 本阶段新增/修改仓库文件清单
- 核心源码：[whatif/stage65/whatif_v92_s65.py](../../whatif/stage65/whatif_v92_s65.py)、[whatif/stage65/ablation_loss_s65.py](../../whatif/stage65/ablation_loss_s65.py)、[whatif/stage65/eval_physical_laws_s65.py](../../whatif/stage65/eval_physical_laws_s65.py)
- 严格 RFC-8259 结果与审计：[results/stage65/loss_ablation_verify_s65.json](../../results/stage65/loss_ablation_verify_s65.json)、[results/stage65/loss_ablation_eval_s65.json](../../results/stage65/loss_ablation_eval_s65.json)、[results/stage65/physical_laws_diag_s65.json](../../results/stage65/physical_laws_diag_s65.json)、[results/stage65/codex_s65_loss_ablation_and_paper_audit.md](../../results/stage65/codex_s65_loss_ablation_and_paper_audit.md)、[results/stage65/codex_s65_loss_ablation_and_paper_audit_pass2.md](../../results/stage65/codex_s65_loss_ablation_and_paper_audit_pass2.md)
- 图文阶段报告：[reports/stages/65b-v92-clean-loss-ablations-and-physical-laws.md](./65b-v92-clean-loss-ablations-and-physical-laws.md)、[reports/stages/assets/65b-v92-loss-ablations-and-physical-laws.png](./assets/65b-v92-loss-ablations-and-physical-laws.png)
