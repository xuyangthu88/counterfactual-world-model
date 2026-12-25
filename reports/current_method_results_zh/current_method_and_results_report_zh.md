# 基于稀疏接触因果图与事实轨迹溯因的反事实物理世界模型：当前方法、核心公式、评测基准与全量实测结果中文总报告

> **数据快照时间**：`2026-12-25 11:30 +08` ｜ **实验仓库**：`/NFS/T5/kailais/others/WM/whatif-pushing`
> **论文唯一核心叙事主线**：因果图建立（Causal Graph Construction）$\to$ 事实轨迹溯因（Factual Trajectory Abduction）$\to$ 因果图上反事实预测（Causal-Graph Counterfactual Prediction）$\to$ 提升非平滑接触物理过程的反事实预测精度；下游控制实验（P1 / P2 / P3）严格用于客观检验更准确反事实物理预测所带来的决策收益。
> **统计口径与核验声明**：截至当前快照，全部已完成结果均为**单种子 `seed = 6501`** 实测数据（尚未运行 `seed = 6502 / 6503` 多种子复现，本文全部图表均不绘制虚假多种子置信区间）；全程严格执行无 Claude 调用指令，所有数据提取、数值核验与图表绘制均由 AGY 直接基于仓库真实源码、冻结 JSON 与已落盘日志独立完成，未启动任何新训练或占用运行中实验的 GPU 资源。

---

## 1. 执行摘要：当前方法候选、已验证范围与未完成实验清账（第一页总览）

### 1.1 当前方法家族候选与模型归属隔离矩阵

本项目围绕 `WhatIf-B1` 稀疏对象接触因果图主干（$S=5$ 物理子步、$L=2$ 跳世界系稀疏接触消息传递、互补运动学/接触掩码 $M_{\text{kin}} \odot M_{\text{con}} = 0$、被动物体零动作/零本体感觉硬隔离）演化出 5 个处于不同实测维度的核心候选版本，以及 1 个历史冻结父锚点 `ab_v92_no_inv`。**本文严格坚持“结果只归属实际评测模型”原则，绝不把 `b1_canon` 的控制结果冒用或外推至任何未测控制的新变体：**

| 模型代码标识符 | 精确定义与结构差异 | 参数量 | 训练数据与步数（`seed=6501`） | 动力学/接触/切换/E5 | 物理 ID/OOD 与 Exp B v2 | 下游控制 P1 / P2 / P3 | 当前角色定位 |
|---|---|---:|---|---|---|---|---|
| **`b1_canon`**（原版 B1） | `tierB1_no_eng_geom_no_inv`：去工程化多凸面几何、去 $L_{\text{inv}}$；双流溯因 GRU + 16 维 `dom_emb` + `b1_legacy` 损失 | `2,414,127` | Stage 65 1× 固定物理（`65,536` 根），`5k` 步，`eff_bs=128` | `【已完成】`（含 `hard0` 精确零门 38.2%） | `【已完成】`（Nominal + Phys-ID/OOD + Exp B v2） | **`【已完成】`（唯一完成 P1/P2/P3 全套控制评测的 B1 模型）** | **当前唯一完成预测+控制闭环验证的规范主模型** |
| **`b1_no_dom_emb_hdrop`** | 在原 B1 上移除 `dom_emb`（`dom_dim=0`）+ 训练期 `10%` 历史随机丢弃（零新增模块） | `2,376,623` | Stage 65 1× 固定物理，`5k` 步，`eff_bs=128` | `【已完成】`（原生 `OBJ<->OBJ` 最高 `0.985/0.798`） | `【已完成】`（1× 固定中唯一 H1/H5 双正去混淆 $I_z^{\text{ID-twin}}$） | **`【未测】`** | **原生多体接触图发现 + 1× 隐藏物理溯因最优候选** |
| **`b1_numerics_min`** | 在原 B1 上一次性移除 6 项历史数值工程补丁（保留 `dom_emb`） | `2,352,331` | Stage 65 1× 固定物理，`5k` 步，`eff_bs=128` | `【已完成】`（1× 固定物理动力学与 E5 最高） | `【已完成】`（Phys-ID/OOD 优于原 B1；$I_z^{\text{ID-twin}}<0$） | **`【未测】`** | **1× 固定物理下动力学精度与反事实效率最高候选（但 `cw_stacking2` 两跳塌缩）** |
| **`b1_numerics_min_no_dom_emb_hdrop`**（组合版） | 精确合并上述两项正交开关（去 6 项数值补丁 + 零 `dom_emb` + 10% 历史丢弃，零新增模块） | `2,314,827` | Stage 65 1× 固定物理，`5k` 步，`eff_bs=128` | `【已完成】`（接触切换、旋转、H5 纯两跳 `obj1` 居首） | `【已完成】`（Phys-ID/OOD 优于 `nodom_hdrop`，但失去 $I_z^{\text{ID-twin}}>0$） | **`【未测】`** | **最小无域嵌入极简帕累托候选（存在非可加权衡，非单调全赢）** |
| **`b1_nodom_oldphys_5k`** | 与 `b1_no_dom_emb` 同构（零 `dom_emb`），改在 Stage 65g 1× 物理随机化数据训练 | `2,376,623` | Stage 65g `old_phys_65k`（1× 随机物理，`65,536` 根），`5k` 步 | `【已完成】`（最高 `EE->OBJ` Max AP `0.754` / 全合法 AP `0.711`） | `【已完成】`（Phys-ID `+49.47%/+29.03%`，Phys-OOD `+44.20%/+23.07%`，首个 H5 `zSwap>0`） | **`【未测】`** | **物理随机化 1× 对照首臂（在未见物理外推上跃升至原 B1 的 2.40×）** |
| *历史锚点：`ab_v92_no_inv`* | Stage 65 冻结父版（含工程化多凸面几何清障、去 $L_{\text{inv}}$） | `2,634,495` | Stage 65 1× 固定物理，`5k` 步，`eff_bs=128` | `【已完成】`（旋转 `+13.2%`，动力学略逊于原 B1） | `【已完成】`（Stage 65e Exp B v2） | Stage 65d 旧控制已完成；**Stage 65f AC-MPC `【未测】`** | **历史冻结参考锚点** |

> **关键发现一句话概括**：在当前 1× 固定物理、单种子 `6501` 实测范围内，`b1_numerics_min`、`b1_no_dom_emb_hdrop` 与组合版 `b1_numerics_min_no_dom_emb_hdrop` 位于二维帕累托前沿的不同位置，**不存在单调“全赢”的单一候选**；而在下游控制上，**仅原版 `b1_canon` 已完成 P1 / P2 / P3 全套同口径对比与接触置零干预验证**。

### 1.2 已验证范围、进行中任务与未测实验清账（截至 `2026-12-25 11:30 +08`）

| 状态分类 | 具体实验套件与覆盖范围 | 当前精确快照说明 |
|---|---|---|
| **`【已完成】`** | **预测、边接触、切换与两跳全量评测** | Stage 65 冻结 8 域测试集完成全部 5 大世界模型家族规范版 + 3 类图边基线（`H5-Fix`）+ `CF-JEPA 20k (8×)` + 全部 7 项 Stage 65f B1 消融 + Stage 65h 4 臂组合（含纯两跳与 E5 `val`/`test`）+ Stage 65g 1× 物理随机化首臂 `b1_nodom_oldphys_5k`。 |
| **`【已完成】`** | **物理泛化与隐藏物理溯因** | 8 域物理内插 `test_phys_id` / 外推 `test_phys_ood`（B1 5 臂）与 4 域 `Exp B v2`（`N=128`，含去混淆 ID-twin 潜变量置换 $I_z^{\text{ID-twin}}$）均已完成；Stage 65g 精确 5× 物理随机化数据集（`327,680` 根 / `24.22M` 唯一原生转移）100% 采集并全量审计通过。 |
| **`【已完成】`** | **控制 P1 / P2 / P3 冻结换模（仅归属 `b1_canon` 与规范外部基线）** | **P1**：5 大规范家族 + `CF-JEPA 20k` + `Brake Hold` + `b1_canon` 全部 6 项机制消融（含最新落盘的 `noanc`、`nohist`）及 Stage 65g 第一部分 9 臂配对潜空间 vs 物理（`3,600` 回合）100% 完成；**P2**：全套 `15/15` 臂（`5,760` 事件）100% 完成；**P3 冻结换模**：全部外部基线、`Prior Only`、`Hold` 及全 8 域 `b1_canon` 接触置零（`z0con`，`10:02` 落盘）已成单 JSON；`b1_canon` 完整 8 域由 5 非 CW 域（GPU2 ECC 前已完成日志）+ 3 CW 域（0-ECC GPU0 JSON）拼合就绪。 |
| **`【进行中】`** | **Stage 65g 5× 物理随机化数据训练队列** | GPU 6 正在训练 **`b1_nodom_5xphys_5k`**（`PID 3638866`，最新日志 `step 500/5000`，预计 ~11–12 小时）；排队待训 6 臂：`b1_nodom_5xphys_20k`、`b1_nodom_oldfixed_20k` 及 4 组 `dom_emb=True` 配对臂。 |
| **`【进行中】`** | **Stage 65f P3 单 JSON 复现与在线闭环** | GPU 5 刚于 `11:14` 启动 `b1_canon` 全 8 域单 JSON 0-ECC `P3 frozen_wm_swap` 洁净复现；`P3 online_closed_loop`（每域 `20k` 原生步）运行中：`b1_canon`（GPU 0，已完成 `fetch_push Fin=90.6%`，其余 7 域进行中）、`cf_jepa_canon`（GPU 5，已完成 `fetch_push 28.1%`、`fetch_slide 0.0%`、`ogbench_single 0.0%`，其余 5 域进行中）、`prior_only` 排队中。 |
| **`【未测】`** | **明确未开展的后续验证项** | (1) `b1_numerics_min`、`b1_no_dom_emb_hdrop`、`b1_numerics_min_no_dom_emb_hdrop` 与 `b1_nodom_oldphys_5k` 的全部下游控制（P1 / P2 / P3）；(2) 多种子复现（`seed = 6502 / 6503`）与跨种子方差估计；(3) 6 项数值补丁的逐项拆分消融；(4) 组合版或 `numerics_min` 在 5× 物理随机化数据上的重训；(5) 外部基线在 `test_phys_id`/`test_phys_ood` 与两物体纯两跳上的专项评测。 |

---

## 2. 当前方法架构与核心向量公式

本节所有公式均逐行核实自真实运行代码（`whatif/stage65d/ablation_tiers_s65d.py`、`whatif/stage65f/b1_ablations_s65f.py`、`whatif/stage65h_combo/combo_b1_s65h.py`、`whatif/stage60/whatif_v84_s60.py` 与 `whatif/stage65f/ac_mpc_core_s65f.py`），仅保留论文核心向量式并逐一定义全部符号。

### 2.1 对象中心状态表示与严格互补结构掩码（因果图骨架建立）

每个物理场景被无损映射为最多 $N = 7$ 个实体槽位（Slots）与一个 24 维本体感觉向量：

$$\mathbf{x}_{t,i} = \big[\mathbf{p}_{t,i},\; \mathbf{r}_{t,i},\; \mathbf{v}_{t,i},\; \boldsymbol{\omega}_{t,i},\; \mathbf{u}_{t,i}\big] \in \mathbb{R}^{18}, \quad i \in \{1,\dots,N\}, \qquad \mathbf{q}_t \in \mathbb{R}^{24}$$

- $\mathbf{p}_{t,i} \in \mathbb{R}^3$：实体 $i$ 在域归一化世界系下的三维中心位置；
- $\mathbf{r}_{t,i} \in \mathbb{R}^6$：连续 6D 旋转表征（旋转矩阵前两列，块末施加 Gram-Schmidt 正交化 $\mathrm{ortho}_6(\cdot)$ 映射回 $\mathrm{SO}(3)$）；
- $\mathbf{v}_{t,i}, \boldsymbol{\omega}_{t,i} \in \mathbb{R}^3$：世界系线速度与角速度（不含显式速度通道的域通过掩码置零）；
- $\mathbf{u}_{t,i} \in \mathbb{R}^3$：实体辅助物理属性（如夹爪开度、方块半尺寸等）；
- $\mathbf{q}_t \in \mathbb{R}^{24}$：机器人关节/本体感觉状态（挂接于第 7 槽位，PushT 无本体感觉槽时掩码清零）；
- $\boldsymbol{\rho}_i = [\rho_i^{\text{obj}}, \rho_i^{\text{ee}}, \rho_i^{\text{st}}, \rho_i^{\text{pro}}]^\top \in \{0,1\}^4$：实体角色独热编码，依次指示被动物体（`OBJ`）、主动执行器末端/指尖（`EE`）、静态环境体（`STATIC`）与本体感觉槽（`PROPRIO`）；节点有效掩码 $m_i^{\text{val}} \in \{0,1\}$，可动掩码 $m_i^{\text{mov}} = \rho_i^{\text{obj}} + \rho_i^{\text{ee}}$。

基于角色集合，系统在结构层硬性构造两张**严格互斥**的合法有向边掩码 $\mathbf{M}_{\text{kin}}, \mathbf{M}_{\text{con}} \in \{0,1\}^{N \times N}$（对角线恒零，约定索引 $(i,j)$ 表示**源节点 $j \to$ 目标节点 $i$** 的有向作用）：

$$M_{\text{kin}}[i,j] = \mathbb{I}[i \neq j]\, (\rho_i^{\text{ee}} + \rho_i^{\text{pro}})(\rho_j^{\text{ee}} + \rho_j^{\text{pro}})$$

$$M_{\text{con}}[i,j] = \mathbb{I}[i \neq j]\Big(\rho_i^{\text{obj}}(\rho_j^{\text{ee}} + \rho_j^{\text{obj}} + \rho_j^{\text{st}}) + \rho_i^{\text{ee}}(\rho_j^{\text{obj}} + \rho_j^{\text{st}})\Big)$$

由此保证三条**绝对结构不变式**：(1) $\mathbf{M}_{\text{kin}} \odot \mathbf{M}_{\text{con}} = \mathbf{0}$；(2) `PROPRIO` 与 `OBJ` 之间不存在任何直接边（$M_{\text{kin}} + M_{\text{con}}$ 在 `PROPRIO` $\leftrightarrow$ `OBJ` 处恒为 $0$）；(3) 被动物体 `OBJ` 永不读取动作向量或本体感觉向量，其反事实状态改变必须且只能通过接触子图 $\mathbf{M}_{\text{con}}$ 上的非零接触门控传播。

### 2.2 事实轨迹溯因（Abduction）与先验接触图

给定过去 $3$ 个宏观动作块边界的历史实体状态 $\mathbf{X}_{t-2:t}$、本体感觉 $\mathbf{q}_{t-2:t}$、节点动作块 $\mathbf{A}_{t-2:t-1}$ 与历史有效性标志 $\mathbf{h}^{\text{val}} \in \{0,1\}^3$，系统在进入反事实分叉前**仅执行一次共享事实溯因**。对两次历史跃迁 $\ell \in \{1, 2\}$（由帧 $\ell-1 \to \ell$，有效门 $\eta_\ell = h^{\text{val}}_{\ell-1} h^{\text{val}}_\ell$），双流循环溯因编码器分别更新运动学流与接触流记忆（单流消融 `b1_single_gru` 将两者合为单 GRU 且对动作施加 `EE` 掩码）：

$$\mathbf{m}^{\text{kin}}_{\ell,i} = \mathrm{GRU}_{\text{kin}}\!\Big(f_{\text{abd}}^{\text{kin}}\big(\mathbf{h}^{\text{kin}}_{\ell-1,i}, \mathbf{h}^{\text{kin}}_{\ell,i}, \mathrm{symlog}(\Delta\mathbf{x}_{\ell,i}), \mathrm{symlog}(\tilde{\mathbf{x}}_{\ell,i}), \bar{\mathbf{a}}_{\ell,i}, \tilde{\mathbf{q}}_\ell, \Delta\tilde{\mathbf{q}}_\ell, \mathbf{d}\big),\; \mathbf{m}^{\text{kin}}_{\ell-1,i}\Big)$$

$$\mathbf{m}^{\text{con}}_{\ell,i} = \mathrm{GRU}_{\text{con}}\!\Big(f_{\text{abd}}^{\text{con}}\big(\mathbf{h}^{\text{con}}_{\ell-1,i}, \mathbf{h}^{\text{con}}_{\ell,i}, \boldsymbol{\phi}^{\text{con}}_{\ell,i}, \Delta\boldsymbol{\phi}^{\text{con}}_{\ell,i}, \|\bar{\mathbf{a}}_{\ell,i}\|_2, \mathbf{d}\big),\; \mathbf{m}^{\text{con}}_{\ell-1,i}\Big)$$

$$\mathbf{z}^{\text{kin}}_i = \mathbf{W}_{z,\text{kin}}\mathbf{m}^{\text{kin}}_{2,i} \in \mathbb{R}^{16}, \qquad \mathbf{z}^{\text{con}}_i = \mathbf{W}_{z,\text{con}}\mathbf{m}^{\text{con}}_{2,i} \in \mathbb{R}^{16}$$

- $\tilde{\mathbf{x}}_{\ell,i}$：对被动物体屏蔽绝对平面坐标 $(x,y)$ 后的平移不变状态（即 $[ (1-\rho_i^{\text{obj}})\mathbf{p}_{\ell,i}^{xy},\; p_{\ell,i}^z,\; \dots ]$），保证接触与溯因规律对桌面平移保持不变；
- $\boldsymbol{\phi}^{\text{con}}_{\ell,i}$：节点接触状态特征（由 $\tilde{\mathbf{x}}_{\ell,i}$ 与有限差分速度延续 $\mathbf{v}^{\text{carry}}_{\ell,i} = (\mathbf{p}_{\ell,i} - \mathbf{p}_{\ell-1,i})\eta_\ell$ 经 `symlog` / 限幅编码构造）；
- $\mathrm{symlog}(u) = \mathrm{sign}(u)\ln(1+|u|)$：对称对数压缩函数；
- $\mathbf{d} \in \mathbb{R}^{d_{\text{dom}}}$：域嵌入向量（原版 `b1_canon` 与 `b1_numerics_min` 中 $d_{\text{dom}}=16$；去域嵌入家族 `b1_no_dom_emb*` 及组合版中 $d_{\text{dom}}=0$，彻底删除）；
- $\mathbf{z}^{\text{kin}}_i, \mathbf{z}^{\text{con}}_i \in \mathbb{R}^{16}$：溯因得到的共享节点级运动学与物理/接触隐变量，在同根所有反事实分支 $k \in \{0,1,2\}$ 间严格共享；
- 在启用先验图的版本中，根部先验接触概率矩阵由两节点隐状态与相对运动学计算得到：

$$G^{\text{prior}}_{ij} = \sigma\!\Big(f_{\text{prior}}\big(\mathbf{h}^{\text{con}}_{0,i}, \mathbf{h}^{\text{con}}_{0,j}, \mathbf{z}^{\text{con}}_i, \mathbf{z}^{\text{con}}_j, \boldsymbol{\rho}_i, \boldsymbol{\rho}_j, \Delta\mathbf{p}_{ij}, \Delta\mathbf{v}_{ij}, \|\Delta\mathbf{p}_{ij}\|_2, \|\Delta\mathbf{v}_{ij}\|_2, c_{ij}, \mathbf{d}\big)\Big)\cdot M_{\text{con}}[i,j]$$

其中相对位置 $\Delta\mathbf{p}_{ij} = \mathbf{p}_j - \mathbf{p}_i$、相对速度 $\Delta\mathbf{v}_{ij} = \mathbf{v}_j - \mathbf{v}_i$、逼近速度 $c_{ij} = \frac{\Delta\mathbf{p}_{ij}^\top \Delta\mathbf{v}_{ij}}{\|\Delta\mathbf{p}_{ij}\|_2 + 0.05}$。

### 2.3 因果图上的多子步两跳反事实预测（Action $\to$ Prediction）

每个宏观动作块包含 $S = 5$ 个内部物理子步（子步长 $\Delta t = 1/S = 0.2$），每子步按严格因果顺序执行三阶段推进：

1. **阶段 A（自主动力学，无跨物体动作泄漏）**：主动执行器 `EE` 与本体槽 `PROPRIO` 根据当前动作 $\mathbf{a}_{s,i}$、自身状态与 $\mathbf{z}^{\text{kin}}_i$ 推进；被动物体 `OBJ` 仅依据自身接触状态特征 $\boldsymbol{\phi}^{\text{con}}_{s,i}$ 与 $\mathbf{z}^{\text{con}}_i$ 推进自由惯性/阻尼运动，**绝不读取任何动作或本体感觉输入**。
2. **阶段 B1（运动学子图 $\mathbf{M}_{\text{kin}}$ 耦合与梯度/边界截断）**：在机器内部子图 $\mathbf{M}_{\text{kin}}$ 上传递 `PROPRIO` $\leftrightarrow$ `EE` 与 `EE` $\leftrightarrow$ `EE` 运动学约束消息，更新执行器与本体状态。随后在 $\mathbf{M}_{\text{kin}} \to \mathbf{M}_{\text{con}}$ 边界对执行器状态施加计算图截断 $\tilde{\mathbf{x}}^{\text{con}}_i = \rho_i^{\text{ee}}\mathrm{sg}(\mathbf{x}_i) + (1-\rho_i^{\text{ee}})\mathbf{x}_i$（$\mathrm{sg}(\cdot)$ 为停止梯度算子），防止接触损失反向污染机器人本体运动学。
3. **阶段 B2（稀疏接触因果子图 $\mathbf{M}_{\text{con}}$ 上的 $L = 2$ 跳冲量传递）**：在每一跳 $\ell \in \{1, 2\}$，针对每条合法接触有向边 $(j \to i)$ 构造世界系相对运动与隐物理特征 $\mathbf{e}_{ij}^{(s,\ell)} = f_{\text{edge}}(\Delta\mathbf{p}_{ij}, \Delta\mathbf{v}_{ij}, c_{ij}, \mathbf{r}_i, \mathbf{r}_j, \mathbf{h}^{\text{con}}_i, \mathbf{h}^{\text{con}}_j, \mathbf{z}^{\text{con}}_i, \mathbf{z}^{\text{con}}_j, G^{\text{prior}}_{ij}, \mathbf{d})$，并计算稀疏接触门控概率 $e^{\text{con}}_{ij} \in [0, 1]$ 与有向世界系冲量更新：

$$e^{\text{con}}_{ij} = \Big(\alpha_{\text{soft}}\, g_{ij} + (1-\alpha_{\text{soft}})\,\mathrm{clip}\!\Big(\frac{\mathrm{ReLU}(g_{ij} - 0.015)}{1 - 0.015}, 0, 1\Big)\Big)\cdot \mathbb{I}[g_{\text{raw},ij} > 10^{-5}] \cdot M_{\text{con}}[i,j]$$

$$\mathbf{x}_i \leftarrow \mathbf{x}_i + m_i^{\text{mov}}\,\Delta t \sum_{j=1}^{N} e^{\text{con}}_{ij}\,\boldsymbol{\sigma}_{d,i}\odot\Big(C\tanh\!\big(f_{\text{imp}}(\mathbf{e}_{ij})/C\big)\Big)$$

- $g_{ij} = \sigma\!\big(12\tanh(\mathrm{logit}_{ij}/12)\big)$：原始接触门控概率；$\alpha_{\text{soft}} \in \{0.25, 0.0\}$ 为软硬混合系数（默认训练/评测 $\alpha_{\text{soft}}=0.25$；推理置 $\alpha_{\text{soft}}=0.0$ 得到精确零稀疏门 `b1_canon_hard0`；简化门消融 `b1_simple_gate_noprior` 直接采用 $\mathrm{ReLU}(\sigma(\mathrm{logit}_{ij}) - 0.05)/0.95$）；
- $\boldsymbol{\sigma}_{d,i} \in \mathbb{R}^{18}$：冻结训练集估计的逐域状态尺度向量；$C = 16.0$ 为有界冲量裁剪常数；
- 块级输出记录 5 子步 $\times$ 2 跳的均值门控 $\bar{e}_{ij} = \frac{1}{SL}\sum_{s,\ell} e_{ij}^{(s,\ell)}$ 与最大门控 $e^{\max}_{ij} = \max_{s,\ell} e_{ij}^{(s,\ell)}$；块末对旋转通道施加正交投影 $\mathrm{ortho}_6(\mathbf{r}_i)$。
- **关键零捷径性质（Zero-Shortcut Invariant）**：当人为干预置零接触门控 $e^{\text{con}}_{ij} := 0$（命令行 `--force-zero-contact`）时，上式求和项恒为零，因此同一根状态下任意两条反事实分支 $(b, 0)$ 对被动物体的预测差严格满足 $\max|\hat{\mathbf{x}}_{\text{obj}}^{(b)} - \hat{\mathbf{x}}_{\text{obj}}^{(0)}| \equiv 0$（已在 `verify_combo_s65h.json` 与 `acmpc_verify_s65f.json` 逐位实测验证）。

### 2.4 训练损失函数与 B1 四大核心候选的精确差异

在同一起点共享溯因缓存 $\xi_t$ 下，对事实分支（$k=0$）与两个同根反事实分支（$k \in \{1,2\}$）的 $H = 5$ 个动作块联合优化。设逐通道标准化 Huber 稳健损失为 $\mathcal{H}_\beta(u)$（$\beta = 2.5$），核心四项结构化目标为：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{state}} + \lambda_{\text{cf}}\,\mathcal{L}_{\text{cf}} + \lambda_{\text{ms}}\,\mathcal{L}_{\text{ms}} + \lambda_{\text{sp}}\,\mathcal{L}_{\text{sp}}$$

- **状态预测项 $\mathcal{L}_{\text{state}}$**：监督 3 条分支 $h \in \{1,\dots,5\}$ 步的实体状态 $\hat{\mathbf{x}}^{(k)}_{t+h}$ 与本体感觉 $\hat{\mathbf{q}}^{(k)}_{t+h}$ 相对真实值的逐域均衡稳健误差；
- **配对反事实效应项 $\mathcal{L}_{\text{cf}}$**：监督同根任意分支对 $(a,b) \in \{(0,1),(0,2),(1,2)\}$ 的预测差分 $(\hat{\mathbf{x}}^{(a)}_{t+h} - \hat{\mathbf{x}}^{(b)}_{t+h})$ 与真实反事实差分 $(\mathbf{x}^{(a)}_{t+h} - \mathbf{x}^{(b)}_{t+h})$ 之间的误差，直接对齐动作因果效应；
- **多起点一致性项 $\mathcal{L}_{\text{ms}}$**：在随机中间块 $h_{\text{tf}} \in \{1,2,3\}$ 以真实历史重新溯因并短视野展开 $2$ 块，抑制自回归漂移；
- **无偏接触稀疏正则 $\mathcal{L}_{\text{sp}}$**：对合法接触边上的平均门控概率与先验图施加温和 $L_1$ 惩罚（$\lambda_{\text{sp}} = 0.004$，随步数线性爬坡），**全程训练与验证选模零接触真值标签监督**。

> **关于 `b1_legacy` 与 `true4loss` 的诚实实现核对**：原版 `b1_canon`、`b1_numerics_min`、`b1_no_dom_emb_hdrop` 与组合版沿用 `compute_whatif_v92_loss(..., use_inv_loss=False)`（记为 `b1_legacy`），上述四类目标内部拆分为 13 项带通道/时域权重的子项（含多起点配对项 `l_tf_eff_dyn`）；Stage 65f 的 `b1_l4_true4loss` 消融将其严格合并为无手调通道/时域权重的真 4 项形式（$\lambda_{\text{cf}}=2.0, \lambda_{\text{ms}}=0.5, \lambda_{\text{sp}}=0.004$），验证了核心性能并不依赖 13 项手工子权重。

**表 2.1：B1 四大核心候选版本的精确配置差异（全部基于 `B1_BASE_CFG_S65F`，零新增模块）**

| 配置开关 / 工程组件 | `b1_canon`（原 B1） | `b1_numerics_min` | `b1_no_dom_emb_hdrop` | `b1_numerics_min_no_dom_emb_hdrop`（组合版） |
|---|---|---|---|---|
| 域嵌入 `use_dom_emb`（16 维 `dom_emb`） | 开 | 开 | **关（0 维）** | **关（0 维）** |
| 训练历史丢弃 `train_hist_drop_prob` | `0.00` | `0.00` | **`0.10`** | **`0.10`** |
| 6 项历史数值工程补丁（静态 12 维属性、冲量 14 维几何捷径、双份 `clip+symlog`、`0.55/0.45` 速度 EMA、3 组可学习阻尼头、动作三元组 $(a_s,a_{s-1},\Delta a_s)$） | 全开 | **全关** | 全开 | **全关** |
| 精确参数量（可加性 $\Delta_{\text{overlap}}=0$） | `2,414,127` | `2,352,331` | `2,376,623` | **`2,314,827`** |

### 2.5 下游控制：统一 AC-MPC 求解器及其全部实际组件（绝不隐藏为官方原版）

Stage 65f 彻底移除了 Stage 65d 控制器中的离散意图头（`o_hold/o_entity`）、Actor/Critic 图注意力网络（GAT）与 PPO 裁剪，构建了跨 P1 / P2 / P3 共享的统一 **AC-MPC（Abductive-Contrastive Model Predictive Control）** 求解器（`whatif/stage65f/ac_mpc_core_s65f.py::solve_ac_mpc_s65f`）。为保证数学透明与公平归因，**此处逐一列出求解器实际运行的全部组件（任何组件均不得伪装为上游官方 Vanilla CEM 原版）**：

1. **物理制动参考动作 $A^0(\mathbf{x}_t)$ 与 E1 二节点累积 $\delta$ 编解码器（`ActionCodecS65F`）**：
   - 相对动作域（`Fetch` / `OGBench`）：$A^0(\mathbf{x}_t) = \mathbf{0}$；绝对目标域（`PushT` / `CausalWorld`）：$A^0(\mathbf{x}_t)$ 映射至当前末端/三指尖物理坐标（`CausalWorld` 附加 $\pm 2\times 10^{-4}$ 交替 z 轴微抖动以绕过 TriFinger 仿真器 `np.isclose` 静止复播缺陷）。
   - 每个 5 子步动作块由 2 个时间节点（第 0、4 子步）线性插值生成；在 9 维 `CausalWorld` 上默认启用 4 维质心平移+水平径向夹持坐标系 $(\delta c_x, \delta c_y, \delta c_z, \delta s_{\text{rad}})$，将单块搜索维数由 45 维压至 8 维（含精确解析最小二乘逆映射，往返误差 $\le 7.5\times 10^{-8}$）。
2. **MPPI 迭代优化目标（含 E3 KL 二次支撑惩罚与 $\beta$-colored 噪声）**：在 $I$ 轮迭代中（采样 $P$ 条含 $\beta=2.0$ 时间相关噪声的候选节点序列 $\boldsymbol{\delta}^{(m)}$，选取前 $E$ 条严格有限值精英 $\mathcal{E}_{\text{fin}}$），优化带 KL 二次正则的总目标并以自适应温度 $\tau_w = \max(10^{-3}, \mathrm{std}(J_{\mathcal{E}}))$ 做指数平滑更新（`0.25/0.75`）：

$$\tilde{J}\big(\boldsymbol{\delta}^{(m)}\big) = J_{\text{task}}\!\Big(\hat{\mathbf{X}}^{(m)}_{t+1:t+H+L}\Big) - \frac{\lambda_{\text{KL}}}{2}\,\mathrm{mean}\!\Big(\big\|\boldsymbol{\delta}^{(m)}\big\|_2^2\Big)$$

$$\boldsymbol{\mu} \leftarrow 0.25\,\boldsymbol{\mu} + 0.75 \sum_{m \in \mathcal{E}_{\text{fin}}} \frac{\exp\!\big((\tilde{J}_m - \max_{j}\tilde{J}_j)/\tau_w\big)}{\sum_{j \in \mathcal{E}_{\text{fin}}}\exp\!\big((\tilde{J}_j - \max_{i}\tilde{J}_i)/\tau_w\big)}\,\boldsymbol{\delta}^{(m)}$$

   > **数学诚实性注记**：由于 softmax 满足平移不变性 $\mathrm{softmax}((J_m - J_0)/\tau) \equiv \mathrm{softmax}(J_m/\tau)$，本文**不声称**在 softmax 内部减去锚点回报能改变权重；锚点 $A^0$ 实际通过 **E1**（$\delta=0$ 原点）、**E2**（池外显式对比 `Brake` $A^0$ 与零阶保持 `ZOH` $a_{t-1}$，避免精英均值污染）、**E3**（$\lambda_{\text{KL}}$ 二次惩罚，P1/P3 为 `0.02`，P2 为 `0.01`）、**E4**（固定未校准预测增益安全过滤门限 $\kappa_d$）、**E6**（规划末端追加 $L$ 块零增量保持尾步）与 **E7**（P2 `F1'` 缓存局部手术重试溯因）发挥作用。
3. **E4 固定未校准安全过滤门限 $\kappa_d$**：设最优候选动作与最佳池外锚点（$\max(\text{Brake}, \text{ZOH})$）的预测目标差为 $\Delta\hat{J} = \tilde{J}^\star - J_{\text{anc}}$，决策规则为：

$$\mathbf{a}_{\text{exec}} = \begin{cases} \mathbf{a}_{\text{anc}}, & \text{若启用锚点且 }\big(\neg\mathrm{isfinite}(\tilde{J}^\star)\text{ 或 }\Delta\hat{J} \le \kappa_d\big) \\ \mathbf{a}^\star, & \text{否则} \end{cases}$$

   其中 P1 与 P3 中 $\kappa_d = 0.0$，P2 中 $\kappa_d = 0.05$。源码与 JSON 元数据均明确声明：$\kappa_d$ 仅为**固定、未做覆盖率校准的预测增益安全过滤器**，**不构成真实物理收益必为正的数学保证**。
4. **三大协议各自的规划打分函数 $J_{\text{task}}$**：
   - **Protocol 1（Stage 65f 默认）**：在收缩视野 $H_{\text{eff}} = \min(5, 10-k)$ 与保持尾步 $L \in \{0,1\}$ 下，采用终态加权子目标势能 $J_{\text{P1}} = 0.85\,\Phi_{\text{P1}}(\hat{\mathbf{x}}_{H+L}, g_{\text{sub}}) + 0.15\,\frac{1}{H+L-1}\sum_{h=1}^{H+L-1}\Phi_{\text{P1}}(\hat{\mathbf{x}}_h, g_{\text{sub}})$（Stage 65g 第一部分则专门剥离中间项，对比纯终态物理代价 $-d_{\text{phys}}(\hat{\mathbf{x}}_{H}, g_{\text{sub}})$ 与潜空间终态距离 $-\|W^{1/2}(\phi(\hat{\mathbf{x}}_H)-\phi(g_{\text{sub}}))\|_2$）。
   - **Protocol 2（Stage 65f 默认 `prob_success`）**：利用冻结 `val` 验证集按“预测接触 vs 非接触”分桶采集的经验残差表 $\{\boldsymbol{\epsilon}_r\}_{r=1}^{M}$（$M \le 128$，零测试泄漏），以蒙特卡洛达标概率加微小距离破平局打分：

$$J_{\text{P2}} = \frac{1}{M}\sum_{r=1}^{M}\mathbb{I}\!\left[\mathrm{RMS}_{\text{cohort}}\!\big(\hat{\mathbf{p}}^{(m)}_{t+1} + \boldsymbol{\epsilon}_r - \mathbf{p}^{\star}\big) < 0.2\right] - 0.02\,\min\big(5.0,\; \mathrm{RMS}_{\text{cohort}}(\hat{\mathbf{p}}^{(m)}_{t+1} - \mathbf{p}^{\star})\big)$$

   - **Protocol 3（Stage 65f 零终态错配残差价值 + 终态破平局）**：取消一切中间步势能塑形，采用跨世界模型**完全冻结共享**的模型无关双头 MLP 残差终态价值网络 $W_\psi$ 与蒸馏先验策略 $\pi_\phi$（迭代 0 注入 24 条闭环先验轨迹），并在 $\tau_{\text{end}}^{\text{raw}} > 0$ 时叠加终态破平局项（$\eta = 0.15$）：

$$W_\psi(\mathbf{s}, g, \tau) = \begin{cases} S_d(\mathbf{s}, g), & \tau = 0 \\ \mathrm{clip}\!\Big(\Phi_d(\mathbf{s}, g) + \min_{j \in \{1,2\}} U_{\psi_j}(\mathbf{s}, g, \tau),\; 0,\; 1\Big), & \tau > 0 \end{cases}$$

$$J_{\text{P3}}^{\text{tail}} = W_\psi\!\big(\hat{\mathbf{s}}_{H+L}, g, \min(\tau_{\text{end}}^{\text{raw}}, \tau_{\text{cap}})\big) + \eta\,\mathbb{I}[\tau_{\text{end}}^{\text{raw}} > 0]\,\Phi_d(\hat{\mathbf{s}}_{H+L}, g)$$

   其中 $S_d(\mathbf{s},g) \in [0,1]$ 为精确官方单态任务得分，$\Phi_d(\mathbf{s},g) \in (0,1]$ 为严格无环、仅依赖当前状态的领域物理势能（如 `fetch_slide` 库仑摩擦滑行停点势能、PushT IoU+几何势能等），`frozen_wm_swap` 模式下 $\tau_{\text{cap}} = 5$ 以防止超出 5 块离线训练片段的 $\tau$ 外推；在 `ogbench_single/double` 与 `pusht` 上进一步取视野内吸收成功最大值 $\max\big(J_{\text{P3}}^{\text{tail}}, \max_{h \le H+L} S_d(\hat{\mathbf{s}}_h, g)\big)$。当 $\tau_{\text{end}}^{\text{raw}} = 0$ 时，$\mathbb{I}[\tau_{\text{end}}^{\text{raw}} > 0] = 0$ 且 $W_\psi \equiv S_d$，严格维持零终态错配。

---

## 3. 评估 Benchmark：8 域任务、数据来源、预算、物理随机化与配对分支

### 3.1 八个官方物理操作基准域规范

项目统一覆盖 4 大机器人与物理操作基准套件、共 **8 个官方基准域**，所有域均采用统一宏观动作块步长 $S = 5$ 原生步/块（仅动作帧率对齐，底层物理动力学与官方判定逻辑严格沿用上游安装环境：`mujoco==3.3.7`、`gymnasium-robotics==1.4.2`、`ogbench==1.2.2`、Py3.10 隔离工作进程运行 `pymunk/PushT` 与 `pybullet/CausalWorld`）：

| 域标识符 | 上游环境与引擎 | 具体任务与接触物理难点 | 原始观测维 `obs_dim`（图槽位配置） | 动作维 `act_dim` 与坐标系 | 官方回合长度（原生步 / 块） | 官方原生主分定义与二元终态成功阈值 |
|---|---|---|---|---|---|---|
| `fetch_push` | `FetchPushDense-v4`（MuJoCo） | 夹爪锁定，机械臂平面推方块至目标点（静/动摩擦切换） | `31`（1 EE + 1 OBJ + 1 桌面 + 1 PRO） | `4`（相对增量 $\Delta x,\Delta y,\Delta z$，夹爪锁死） | `50` 步 / `10` 块 | 二元终态成功（步 50 物体距目标 $\le 5\text{ cm}$） |
| `fetch_slide` | `FetchSlideDense-v4`（MuJoCo） | 机械臂击打圆盘，使其脱离接触靠低摩擦（$\mu=0.1$）滑向臂展外目标 | `31`（1 EE + 1 OBJ + 1 桌面 + 1 PRO） | `4`（相对增量，夹爪锁死） | `50` 步 / `10` 块 | 二元终态成功（步 50 圆盘距目标 $\le 5\text{ cm}$） |
| `ogbench_single` | `cube-single-play-v0`（MuJoCo） | 单方块抓取/搬运至目标位姿（官方 task 1–5，稀疏 0/1 奖励） | `56`（1 EE + 1 OBJ + 1 桌面 + 1 PRO） | `5`（相对增量 $\Delta x,\Delta y,\Delta z,\Delta\psi,\Delta g$） | `200` 步 / `40` 块 | 吸收二元成功（物体距目标 $\le 4\text{ cm}$ 即达标终止） |
| `ogbench_double` | `cube-double-play-v0`（MuJoCo） | 双方块顺序抓取/推放与块间碰撞（含 2 跳间接碰撞传递） | `74`（1 EE + 2 OBJ + 1 桌面 + 1 PRO） | `5`（相对增量） | `500` 步 / `100` 块 | 吸收二元成功（两方块同时距各自目标 $\le 4\text{ cm}$） |
| `pusht` | `PushTEnv`（Pymunk 2D） | 圆形推杆推动非凸 T 形块旋转平移至目标位姿（双峰绕行+角动量敏感） | `5`（1 OBJ + 1 EE + 4 墙体，无 PRO） | `2`（绝对目标坐标 $[0,512]^2\text{ px}$） | `300` 步 / `60` 块 | 连续原生主分：整回合最大子步覆盖率 IoU；二元终态成功：覆盖率 $> 95\%$ |
| `cw_pushing` | `CausalWorld pushing`（PyBullet，`skip_frame=10`） | 三指机械手协同推单方块至目标位置与朝向 | `56`（1 OBJ + 3 EE 指尖 + 1 桌面 + 1 PRO） | `9`（绝对 3 指尖三维目标位置） | `250` 步 / `50` 块 | 连续原生主分：终态三维重叠分数 `frac_success`；二元终态成功：$> 0.90$ |
| `cw_picking` | `CausalWorld picking`（PyBullet，`skip_frame=10`） | 三指克服重力协同夹取方块并垂直抬升至空中目标（极窄抓握流形） | `56`（1 OBJ + 3 EE 指尖 + 1 桌面 + 1 PRO） | `9`（绝对 3 指尖三维目标位置） | `250` 步 / `50` 块 | 连续原生主分：终态 `frac_success`；二元终态成功：$> 0.90$ |
| `cw_stacking2` | `CausalWorld stacking2`（PyBullet，`skip_frame=10`） | 三指将双块依次推位、抓起并垂直堆叠（强双体支撑与 2 跳接触） | `84`（2 OBJ + 3 EE 指尖 + 1 桌面 + 1 PRO） | `9`（绝对 3 指尖三维目标位置） | `500` 步 / `100` 块 | 连续原生主分：终态双块平均 `frac_success`；二元终态成功：$> 0.90$ |

> **注**：表格中所有域的物理坐标缩放因子 `scale_to_phys` 均由源码 `GOAL_TOL_PHYS_S59` 程序化锁定（`fetch_push`: `0.20 m`、`fetch_slide`: `0.25 m`、`ogbench_*`: `0.10 m`、`pusht`: `100 px`、`cw_*`: `0.065 m`），消除手写换算漂移。

### 3.2 数据来源、8 路严格互斥划分、配对分支与训练/评测预算

1. **轨迹数据来源（严格区分，无混淆）**：
   - `pusht`：上游官方人类遥操作示范集 `official_human_demo_zarr`（训练 `eps 0–179`，验证 `180–186`，测试 `187–194`，P1 `195–199`，P2 `200–205`）；
   - `ogbench_single / ogbench_double`：上游官方离线交互集 `official_play_val_npz`（验证 `eps 0–39`，测试 `40–69`，P1 `70–84`，P2 `85–99`，训练来自独立 train 集）；
   - `fetch_* / cw_*`：带噪脚本控制器采集（`noisy_scripted_controller`），通过不相交种子段（`train`、`val`、`test`、`P1 9100000+`、`P2 9200000+`、`P3_test 9300000+`、`P3_online 9400000+`）实现 8 路严格零重叠（已通过 `dataset_audit_s65.json` 与 `manifest_replay_audit_s65.json` 100% 审计）。
2. **同根配对分支结构（Paired Counterfactual Forks）**：每个样本根（Root）先保留 $3$ 帧真实历史（$t-2, t-1, t$ 及 $2$ 个历史动作块），然后在完全相同的仿真器快照状态下分叉出 **$K = 3$ 条未来 $H = 5$ 块（25 原生步）轨迹**：
   - $k = 0$：事实轨迹（原始行为策略继续执行）；
   - $k = 1, 2$：反事实分叉轨迹（在第 1 动作块施加不同扰动动作，随后第 2–5 动作块共享后续动作序列，从而精准隔离“第 1 块局部接触干预”向 $H=1$ 至 $H=5$ 传播的因果效应）。在物理随机化数据集中，**同根三条分支严格共享同一组隐藏物理参数且永不输入任何模型**（源码强制断言 `assert 'phys_params' not in batch`）。
3. **训练与评测预算核账**：
   - **冻结 Stage 65 1× 固定物理集**：训练集 `65,536` 根（每域 `8,192` 根，共 `4.85M` 唯一原生转移、`4.91M` 分叉展开步），验证集 `2,048` 根（每域 `256` 根），测试集 `2,048` 根（每域 `256` 根）。
   - **规范世界模型统一训练预算**：`5,000` 次优化器更新，有效批大小 `eff_bs = 128` 根/步（8 域均衡各 16 根，总梯度根样本 `640k`）；预算敏感性对照 `CF-JEPA Canon 20k` 采用 `20,000` 步 × `eff_bs = 256`（`5.12M` 根样本 = **8× 样本预算**，对齐 CF-JEPA 论文附录 B.3）。
   - **Stage 65g 物理随机化扩展集（已 100% 采集并审计通过）**：精确 $5.00\times$ 规模 **`327,680` 训练根**（每域 `40,960` 根，共 `54,277` 源回合、`24,217,030` 唯一原生转移、`24.52M` 分叉展开步、`4.12 GB`，`dataset_5x_audit_s65g.json` 全项通过）；其中 `shard0`（`65,536` 根）构成严格等规模 `1×` 物理随机化对照子集 `old_phys_65k`。

### 3.3 物理随机化与分布内/外（ID/OOD）隔离协议

项目建立了两套互补的未见隐藏物理评测协议（所有物理参数在回合第 0 步——即历史帧之前——生效，且绝不暴露给任何模型）：

1. **Stage 65g 8 域连续随机物理流形（`test_phys_id` 与 `test_phys_ood`，各每域 256 根）**：
   - **训练/内插（`train` / `id_rand`）**：20% 名义物理 + 80% 连续对数均匀采样：7 个 MuJoCo/PyBullet 域采样质量缩放 $m \in [0.75, 1.25]$（等比缩放转动惯量）、摩擦缩放 $\mu \in [0.60, 1.40]$；`pusht` 采样转动惯量比 $r_I \in [0.60, 1.60]$、Pymunk 摩擦 $\mu_{\text{pt}} \in [0.02, 0.25]$。
   - **严格外推壳层（`ood_rand`，与训练集支撑严格不相交）**：7 域采样 $m \in [0.55, 0.72] \cup [1.28, 1.50]$、$\mu \in [0.35, 0.55] \cup [1.45, 1.80]$；`pusht` 采样 $r_I \in [0.35, 0.55] \cup [1.65, 2.20]$、$\mu_{\text{pt}} \in [0.28, 0.45]$。
2. **Stage 65e/65f `Exp B v2`（`N = 128` / 域，4 个优先域：`fetch_push`, `fetch_slide`, `cw_pushing`, `pusht`）**：
   - 设置 8 种可控干预条件：`id`（名义）、`frozen_friction_low/high`（`0.5× / 1.5×`，PushT 原始形状摩擦为 0 故排除）、`frozen_mass_low/high`（`0.7× / 1.3×`）、`persistent_gain_low/high`（`0.65× / 1.35×` 持久执行器增益，跨历史与全部分支保持不变）以及 `fresh_disturbance`（每块独立零均值随机扰动 $\boldsymbol{\epsilon} \sim U[-0.25, +0.25]$，作为“不可溯因噪声”阴性对照）。

---

## 4. 评估指标体系与非官方对齐差异披露

### 4.1 边接触发现指标：原生接触门 vs 预测位置邻近度 vs 无向仿真真值 GT

为避免不同模型架构之间的口径混淆，本项目将接触检测信号与真值边界严格拆分为三层：

1. **仿真接触真值 GT（无向对称边界）**：底层 MuJoCo / PyBullet / Pymunk 仿真器仅提供无向成对碰撞事件（牛顿第三定律对称性 $c^{\text{GT}}_{ij} \equiv c^{\text{GT}}_{ji}$），块级真值定义为块内 5 个物理子步的逻辑“或”：$c^{\text{GT}}_{ij} = \bigvee_{s=1}^{5} c^{\text{sim}}_{ij,s}$。
2. **原生接触门控（`has_native_contact_gate = True`）**：适用于 `WhatIf` 全系及图边基线（`SPARTAN`、`C-JEPA`、`NCII`），直接读取模型显式输出的边门控/注意力分数。对 `WhatIf` 同时报告 5 子步均值 `Mean` 与 5 子步最大值 `Max`（其中 **`Max` 在时间语义上与真值逻辑“或”严格对齐**）。因仿真 GT 无向而因果施力有向，本文完整分开报告有向 `EE->OBJ`、反向 `OBJ->EE`、对称 `EE<->OBJ`（$\max(e_{ij}, e_{ji})$）、双物体对称 `OBJ<->OBJ`（仅 `ogbench_double`、`cw_stacking2`）与汇总 `All-Legal-Contact` 的 **AUROC** 与 **AP**，并单独审计精确零门控比例 `Exact-0 Frac`（$e_{ij} = 0$）。
3. **零参数预测位置邻近度（`PredProx`，`has_native_contact_gate = False`）**：对于无显式接触图的 JEPA / 世界模型基线（`CF-JEPA`、`LeWM`、`Fork-JEPA`），以预测实体中心负欧氏距离 $-d(\hat{\mathbf{p}}_i, \hat{\mathbf{p}}_j)$ 评分，并**强制同图同表并列两条几何参考基线**——静态根位姿参考 `Root Pose Prox`（$-d(\mathbf{p}_{t,i}, \mathbf{p}_{t,j})$，无需任何动力学预测）与真值未来位姿参考 `Oracle GT Pose Prox`（$-d(\mathbf{p}^{\text{GT}}_{t+h,i}, \mathbf{p}^{\text{GT}}_{t+h,j})$），以防将静态物体间距高分误判为真实接触发现能力。
4. **动态接触切换与分支重连（Switch & Rewire）**：
   - **分支重连准确率（`Branch Rewire Acc`）**：在同根不同动作导致一条分支发生接触而另一条未接触的分支对上，检验模型赋予接触分支的边概率是否严格高于非接触分支（双物体域另增 `OO Dyn-Root` 动态 `OBJ<->OBJ` 切换根的 AUROC / AP 与严格重连率）。
   - **接触切换 5 层划分（`Contact-Switch Stratification`）**：按真值接触集合 $(C_a, C_b)$ 将所有配对分支 $(0, b)$ 分为：`stable_non_contact`（双无接触，统计非接触误触 `False-Trigger RMS`）、`contact_onset`（无 $\to$ 有）、`contact_removal`（有 $\to$ 无）、`persistent_contact`（同接触持续）与 `contact_rewiring`（不同接触集合重连）；汇总 `any_contact_switch` = `onset` $\cup$ `removal` $\cup$ `rewiring`。

### 4.2 反事实预测精度指标：动作效果 $R^2$、直接位移 $R^2$、物理 RMSE、两跳与 E5

1. **反事实动作效果 $R^2$（`PosEff R²`）vs 直接位移 $R^2$（`PosDisp R²`）**：记 $\Delta \hat{\mathbf{p}}^{(b,0)} = \hat{\mathbf{p}}^{(b)}_{t+h} - \hat{\mathbf{p}}^{(0)}_{t+h}$ 为同根两分支的预测位置差，$\Delta \mathbf{p}^{(b,0),\text{GT}}$ 为真实位置差，

$$R^2_{\text{PosEff}} = 1 - \frac{\sum \|\Delta\hat{\mathbf{p}}^{(b,0)} - \Delta\mathbf{p}^{(b,0),\text{GT}}\|_2^2}{\sum \|\Delta\mathbf{p}^{(b,0),\text{GT}} - \overline{\Delta\mathbf{p}}\|_2^2}, \qquad R^2_{\text{PosDisp}} = 1 - \frac{\sum \|(\hat{\mathbf{p}}^{(k)}_{t+h} - \mathbf{p}_{t}) - (\mathbf{p}^{(k),\text{GT}}_{t+h} - \mathbf{p}_{t})\|_2^2}{\sum \|(\mathbf{p}^{(k),\text{GT}}_{t+h} - \mathbf{p}_{t}) - \overline{\Delta\mathbf{p}_{\text{disp}}}\|_2^2}$$

   - **核心区分**：`PosDisp R²` 容易被“物体原地不动”或“事后平移残差”抬高；`PosEff R²` 严格消去同根静止/自然漂移共模，专门检验“换动作后能否准确预测被动受推物体的非平滑差分响应”。当预测差分误差大于真实差分方差时，$R^2$ 为负（本文图表与表格**全量展示所有负 $R^2$，绝不截断**）。
   - **物理 RMSE 单位核实**：除域归一化无量纲 RMSE 外，`pos_eff_rmse_phys` 在 7 个米制域上单位为**厘米（`cm`）**（源码 `scale_to_phys * 100`），在 `pusht` 上单位为**像素（`px`）**，两类单位分开汇报绝不混算。
2. **分层实体拆解与双物体纯两跳（Pure 2-Hop）**：
   - 同时统计总体（`All`）、机器人本体（`Robot EE` 与 7 域 `Proprio`）与被动物体（`Passive OBJ`）。**退化透明说明**：H5 时刻 `pusht` 推杆在同根各分支收束至同一目标坐标（真实分支差方差 $1.2\times 10^{-13}$），导致 8 域直接均值 `Robot_PosEff_R2` 分母退化，故 H5 本体效果统一以 7 个非退化域均值 `Rob7` 辅以全 8 域 `RMSE` 汇报。
   - 在双物体域（`ogbench_double`, `cw_stacking2`）进一步拆分 `obj0`、`obj1`（第二被动物体），并在真值满足“机械臂未接触物体 $o$ 但另一物体与 $o$ 发生 `OBJ<->OBJ` 碰撞”的严格子集上评测 **H5 纯两跳间接因果传递 `Pure 2-Hop`**，直接检验 `EE -> OBJ_A -> OBJ_B` 两跳冲量链。
3. **E5 同根配对分支误差**：在共享溯因缓存下，记单支误差 $\mathbf{e}_k = \hat{\mathbf{p}}^{(k)} - \mathbf{p}^{(k),\text{GT}}$、配对对比误差 $\mathbf{e}_\Delta = \mathbf{e}_b - \mathbf{e}_0$，

$$\mathrm{RMSE}_\Delta = \sqrt{\frac{1}{M}\sum \|\mathbf{e}_b - \mathbf{e}_0\|_2^2}, \qquad \rho = \frac{\mathrm{Var}(\mathbf{e}_b - \mathbf{e}_0)}{\mathrm{Var}(\mathbf{e}_0) + \mathrm{Var}(\mathbf{e}_b)}$$

   $\rho < 1$ 反映正相关共模偏差抵消，但**真正决定规划动作排序优劣的是 $\mathrm{RMSE}_\Delta$ 的绝对大小**。
4. **Exp B v2 去混淆纯潜变量物理因果增益 $I_z^{\text{ID-twin}}$**：固定根部运动学缓存（`v_carry0`, `h_0`, `a_hist_last`）完全不变，仅将同一种子名义物理孪生轨迹的潜变量 $(z_{\text{kin}}, z_{\text{con}})$ 替换至 OOD 物理样本，再减去不可溯因的 `fresh_disturbance` 基线漂移：

$$\Delta_z^{\text{ID-twin}}(\mathcal{C}) = \mathrm{RMSE}\big(\hat{\mathbf{x}} \mid z^{\text{ID-twin}}\big) - \mathrm{RMSE}\big(\hat{\mathbf{x}} \mid z^{\mathcal{C}}\big), \qquad I_z^{\text{ID-twin}}(\mathcal{C}) = \Delta_z^{\text{ID-twin}}(\mathcal{C}) - \Delta_z^{\text{ID-twin}}(\text{fresh disturbance})$$

### 4.3 控制评估协议（P1 / P2 / P3）定义、合法信息边界与非官方对齐差异

**表 4.1：三大控制协议完整技术规范（Stage 65f 统一 AC-MPC 口径）与非官方对齐差异**

| 维度 | Protocol 1（短视野子目标到达） | Protocol 2（单步反事实回溯/重试/重规划） | Protocol 3（官方长视野完整任务） |
|---|---|---|---|
| **评测清单与目标来源** | `data/stage65e/manifest_fork25_50ep_s65e.pt`：每域 `50` 回合（共 `400`），目标 $g_{\text{sub}}$ 取自严格互斥评测轨迹前方 `25` 原生步（`5` 块）的未来状态 | `data/stage65/manifest_cf_rewind_s65.pt`：每域 `48` 事件（共 `384`），回溯至根快照后以反事实高分叉未来位姿 $x^{\star}_{t+1}$ 为目标 | `data/stage65/manifest_official_task_s65.pt`：每域 `32` 个严格互斥官方种子（共 `256`），任务目标直接由官方环境 `env.reset(seed)` 生成 |
| **成功阈值与核心指标** | 物理容差 `GOAL_TOL_PHYS_S59`（Fetch `5 cm`、OGB `4 cm`、CW `3 cm`、PushT `20 px` 且角误差 $\le 0.35\text{ rad}$）；完整跑满 `10` 块（`50` 步），双轨汇报 **`EarlyStop`**（10 块内曾达标）与 **`StrictFinal`**（第 10 块终态停稳达标）及终态距降 `FinRed` | 按队列事实标准差标准化距离 $\mathrm{RMS}_{\text{cohort}} < 0.2$（无早停、严格完整预算分母）；汇报 **`1S` 全集**、**`1S` 非平凡子集（$D_{\text{init}} \ge 0.2$，剔除 28.4% 初始已达标平庸样本）**、**`T16` 同事件 3 次重试任一成功**与 **`T17` 连续 3 块（15 步）零样本重规划** | 严格区分三项指标：(1) **`Official Final Success Rate`（全 8 域同口径严格二元终态成功率）**；(2) **`Official Substep Any`**（任一子步曾达标二元率）；(3) **分域官方原生主分 `Native Primary Score` 与官方 `Return`**（绝不把跨异质域的覆盖率/分数得分混称为成功率！） |
| **搜索与训练预算** | **零可学习控制参数**；AC-MPC `P=300, E=30, I=6`（PushT `I=8`），收缩视野 $H_{\text{eff}}=\min(5, 10-k)$，尾步 $L\in\{0,1\}$，$\lambda_{\text{KL}}=0.02, \kappa_d=0.0$ | **零可学习策略/价值参数**（仅 `val` 经验残差表）；AC-MPC `P=256, E=32, I=4`，视野 $H=1$，$\lambda_{\text{KL}}=0.01, \kappa_d=0.05$ | 冻结换模 `frozen_wm_swap`：跨模型共享离线模型无关 $(W_\psi, \pi_\phi)$（`6,000` 步，`bs=256`，仅 Stage 65 训练集 `2,048` 根/域 + 3 区间均衡 HER），**`0` 在线环境步**；AC-MPC `P=128, E=16, I=4`，`n_prior=24`，$\lambda_{\text{KL}}=0.02, \eta=0.15, \tau_{\text{cap}}=5$；在线闭环 `online_closed_loop`（进行中）另加每域 `20k` 原生步 |
| **前瞻 vs 事后合法信息** | 全家族严格**纯前瞻**（仅见历史帧 + 当前态 + 目标） | 明确分拆两类合法信息：**纯前瞻（Prospective）**（`WhatIf-B1`、`CF-JEPA Prosp`、`LeWM`、`Fork-JEPA`）仅用根历史；**事后残差（Eq.6 Hindsight）**（`CF-JEPA Eq.6` 在 1S 使用同一事件已观测事实分支残差 $u_0 = z^{\text{true}}_{t+1} - \hat{z}_{t+1}$，在 T16 第 2/3 次与 T17 第 2/3 步使用前次实际执行残差；`WhatIf-B1` 在 T16 第 2/3 次采用同等合法的 `F1'` 失败反馈局部缓存重溯因） | 全家族严格**纯前瞻**，共享同一冻结离线 $(W_\psi, \pi_\phi)$ 仅替换内部世界模型 |
| **相对上游官方协议的明确差异（诚实披露）** | (1) 相对 Fork-JEPA App. B.3：本文在 8 域状态空间评测且单种子 `6501`（非视觉 3 种子）；(2) Stage 65f 求解器包含 2 节点 $\delta$-编解码、CW 8D 质心夹持、$\beta$-colored 噪声、收缩视野、KL 惩罚、池外锚点与 `0.85/0.15` 轨迹势能，**显著异于上游各向同性 Vanilla CEM**（注：Stage 65d 已单独评测 Vanilla Upstream CEM，`ab_v92_no_inv` `Early/Strict = 34.77% / 17.58%` 仍高于上游 Vanilla CEM 下的 `CF-JEPA 17.97%/11.33%`、`Fork-JEPA 17.58%/8.98%`、`LeWM 12.89%/7.81%`） | (1) CF-JEPA 原文在含合成高斯扰动的 `300` 事件 $\times 3$ 种子上评测，本文在 8 个确定性机器人仿真器的 `48` 高分叉事件 $\times 1$ 种子上评测；(2) Stage 65f AC-MPC 引入了 `val` 经验残差成功概率 $\hat{P}(a)$、2 节点 $\delta$、CW 8D 编解码、KL 与安全门限 $\kappa_d=0.05$（所有模型共用完全一致求解器，且消融给出了 `neg_rms`、`κ=0`、`no_anchors` 对照） | (1) 虽在官方环境、官方回合长度与官方指标下评测，但 `frozen_wm_swap` 包含离线 HER 残差价值 $W_\psi$、领域平滑物理势能 $\Phi_d$、终态破平局项 $\eta=0.15$、2 节点 $\delta$ + CW 8D 编解码及离线先验 $\pi_\phi$，因此**不能直接与无先验/纯模型无关 RL SOTA 裸比绝对值**；其严格科学用途是在固定同一控制器 $(W_\psi, \pi_\phi, \text{AC-MPC})$ 下通过纯净 WM-Swap 归因不同世界模型的物理预测价值 |

> **P3 跨域异质指标严正声明**：`fetch_push`、`fetch_slide`、`ogbench_single`、`ogbench_double` 的原生主分是二元终态成功率（`0` 或 `1`），`pusht` 的原生主分是连续最大子步覆盖率（`[0, 1]`），`cw_pushing/picking/stacking2` 的原生主分是连续三维重叠分数得分（`[0, 1]`），而各域 `Return` 量纲差异更大（如 Fetch 为负步数惩罚 $[-50, 0]$，PushT 为累积覆盖率 $[0, +100+]$，OGB 为 $\{0, +1\}$）。**因此本文严禁把跨 8 域的异质原生主分或 Return 混合平均后称作“成功率”**：所有 P3 汇总均以全 8 域同口径二元 `Official Final Success Rate` 作为唯一跨 8 域成功率，同时逐域单列非二元连续原生主分与 Return；若引用 Stage 65f 既有 JSON 中的 `8-Dom Nat`（如 `49.71%`），均显式标注其为**「8 域异质原生主分复合均值（4 域二元成功 + 1 域覆盖率 + 3 域连续分数得分，非统一成功率）」**。

---

## 5. 基线家族体系与适配来源说明

遵照「每家族唯一规范版主表、预算敏感性另列」原则，主表对每个外部方法家族仅保留**唯一规范版本**（均为 `5,000` 步、`eff_bs = 128` 匹配预算、`seed = 6501`）；`CF-JEPA Canon 20k (8×)` 单独列为**训练预算敏感性对照**；Stage 65d 的 `fork_jepa_s65d_5k_matched`（3 分支匹配分叉步数历史版）仅作附注参考、不与规范 Alg. S2 版混淆。

| 基线家族 | 主表唯一规范标识符 | 参数量 | 上游来源与开源代码实况 | 本仓库本地适配与无法声称“100% 官方复现”的诚实披露 |
|---|---|---:|---|---|
| **图边基线：SPARTAN**（NeurIPS 2025） | `spartan_h5fix` | `6,177,965` | 论文 arXiv:2411.06890（Sec. 3.1/3.3, App. A.1–A.2 GECO 稀疏 Transformer）；**作者未公开官方 GitHub 代码** | 按论文规格自行实现状态空间版（3 层 512 维 4 头、直通 Gumbel-Sigmoid、多跳路径矩阵 $\bar{A}=\prod_\ell (A^\ell + I)$）；Stage 65d 修复了原 H5 本体感觉冻结缺陷，采用两阶段 GECO（5k 稠密参考 + 5k 稀疏，共 10k 管线步） |
| **图边基线：Causal-JEPA**（ICML 2026） | `cjepa_h5fix` | `2,967,722` | 官方代码 `galilai-group/cjepa`（`src/cjepa_predictor.py` 原样复用 `NonCausalTransformer` 与 `MaskedSlot_AP_Predictor`） | 本地适配状态空间实体/本体/动作槽编码器与解码器、混合状态+潜空间 JEPA 损失、H5 本体感觉自回归修复，及对象槽掩码反事实干预边评分（`cjepa_mask_cf`） |
| **图边基线：NCII**（ICLR 2025） | `ncii_h5fix` | `4,211,413` | 论文 arXiv:2505.03172（Sec. 4.1, Tables 4–5, App. D）；**无独立公开 GitHub 仓库**（OpenReview 补充包受反爬限制） | 按论文规格自行实现状态空间对角高斯纯 NLL 512 维 PointNet 前向模型与直接置零干预评分 $\|\mu_{\text{full}} - \mu_{\text{null}(j)}\|$，Stage 65d 修复 H5 本体感觉自回归更新 |
| **非图反事实 WM：CF-JEPA**（2026） | `cf_jepa_canon`（主表 `5k, 1×`；预算敏感性另列 `20k, 8×`） | `12,948,820` | 官方代码 `galilai-group/counterfactual-WM`（`cwm/model.py`, `counterfactual.py`, `train.py`）与 arXiv:2611.24778 App. B.2–B.3 | 2×1024 4 头注意力预测器与官方配置一致；本地以冻结状态标准化替代 DINOv2/MAE-B 图像编码器，并做 8 域联合训练及多步自回归/P3 扩展；推理严格按协议区分 `prospective`（纯前瞻）与 `eq6_hindsight`（事后残差） |
| **非图潜空间 WM：LeWM**（2026） | `lewm_canon`（`5k, 1×`） | `13,057,206` | 官方代码 `lucas-maes/le-wm@8edfeb33`（`ARPredictor`, `ConditionalBlock`, `SIGReg`, `BNProjector`） | 本地以状态空间 MLP 编码器替代 ViT-Tiny、按域切片 SIGReg（$\lambda_{\text{sig}}=0.09$）做 8 域联合训练，并配后置冻结 `RidgeCV` 状态解码器（P1 Stage 65g 另单独评测无解码器原生潜空间规划） |
| **非图分叉 WM：Fork-JEPA**（2026） | `fork_jepa_canon`（Alg. S2，`5k, 1×`） | `13,558,646` | 复用 `lucas-maes/le-wm@8edfeb33` 主干 + 论文 arXiv:2611.28350 Alg. S2 / Table S2；**官方代码仓库尚未公开（主页标注 "Coming soon"），绝不虚称官方复现** | 严格按论文 Alg. S2 自行实现（$\lambda_{\text{sig}}=0.09, \lambda_{\text{look}}=1.0, \lambda_{\text{fork}}=0.01$），状态空间 MLP 编码器、`reverse_head` 与后置冻结 `RidgeCV` 解码器为本地适配（Stage 65d 3 分支历史参考版 `fork_jepa_s65d_5k_matched` 单独注记，不混入规范版） |

---

## 6. 全量实测结果分析与科学结果图（直接由 JSON 生成）

> **跨精度口径核验注记**：Stage 65f 统一接触评测在 GPU `bfloat16` 下执行，Stage 65h 4 臂组合评测在 `fp32` 下执行；冻结 3 臂（`b1_canon`, `b1_numerics_min`, `b1_no_dom_emb_hdrop`）在两口径间的最大绝对差实测为 `0.002118`（$\le 3\times 10^{-3}$，全部源于 `bf16` 浮点舍入），下表均明确注明数据来源 JSON。

### 6.1 统一边接触发现：原生接触门控 vs 预测位姿邻近度 vs 几何参考

![图 1：H1 统一边接触发现对比](figures/fig1_unified_contact_ap_auroc.png)
*矢量 PDF 版本：[fig1_unified_contact_ap_auroc.pdf](figures/fig1_unified_contact_ap_auroc.pdf)｜数据源：[unified_contact_eval_baselines_s65f.json](../../results/stage65f/unified_contact_eval_baselines_s65f.json)、[unified_contact_eval_delta1_s65f.json](../../results/stage65f/unified_contact_eval_delta1_s65f.json)、[unified_contact_eval_cfjepa20k_s65f.json](../../results/stage65f/unified_contact_eval_cfjepa20k_s65f.json)、[unified_contact_eval_all7_b1_s65f.json](../../results/stage65f/unified_contact_eval_all7_b1_s65f.json)、[eval_4arm_combo_s65h.json](../../results/stage65h_combo/eval_4arm_combo_s65h.json)。*

**图 1 精要结论与反例局限**：
- **核心发现**：在无任何接触真值监督的条件下，WhatIf-B1 全系原生接触门控在 8 域 `EE->OBJ` 最大门控检测上取得 `AUROC 0.908–0.932 / AP 0.728–0.770`（均值门控 `Mean AP` 达 `0.771–0.795`），不仅大幅领先 3 类图边基线（`SPARTAN/C-JEPA/NCII` Max AP `0.435–0.456`）与非图基线 `PredProx`（`0.358–0.598`），还超过直接读取未来真值位姿的 `Oracle GT Pose Prox`（`0.860 / 0.738`）；硬零门控 `b1_canon_hard0` 在 `38.2%` 边严格置零时保持动力学零退化。
- **反例与防误导解释**：右图 `OBJ<->OBJ` 中，无原生门控的 `CF-JEPA 5k (Eq.6)` `PredProx AP` 高达 `0.827`，甚至略超原生门控最佳 `b1_no_dom_emb_hdrop`（`0.796` / FP32 `0.798`）——但静态 `Root Pose Prox`（完全不预测未来）在该指标上就已高达 `0.758`（`AUROC 0.969`），因为双物体在单块内初始间距变化较小且 Eq.6 注入了事后残差平移，而其真实反事实动力学 `H1 PosEff R²` 仍为 `-20.64%`；同时，`b1_numerics_min`（`0.466`）与 `b1_l4_true4loss`（`0.352`）在 `OBJ<->OBJ` 上显著低于 `b1_no_dom_emb_hdrop`（`0.796`），说明去除数值阻尼/稀有权重会削弱多体间二次接触门控。

**表 6.1：H1 统一边接触发现完整明细（Stage 65 8 域冻结测试集，`seed = 6501`）**

| 模型 / 参考基线 | 接触评分方式 | `EE->OBJ` Max AU / AP | `EE->OBJ` Mean AU / AP | `OBJ->EE` Max AU / AP | 双物体 `OBJ<->OBJ` Max AU / AP | 全合法边 Max AP | 分支重连准确率 `Rewire` | 精确零门 `Exact-0` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| *Oracle GT 未来位姿邻近参考* | GT 位姿 | `0.860 / 0.738` | — | — | `0.982 / 0.827` | — | — | — |
| *静态根位姿邻近参考 ($x_t$)* | 根位姿 | `0.794 / 0.571` | — | — | `0.969 / 0.758` | — | — | — |
| **`b1_canon`（原 B1，软门 0.25）** | 原生门控 | `0.908 / 0.741` | `0.918 / 0.772` | `0.731 / 0.435` | `0.974 / 0.662` | `0.635` | `87.1%` | `0.0%` |
| **`b1_canon_hard0`（原 B1，硬零门）** | 原生门控 | `0.908 / 0.741` | `0.917 / 0.772` | `0.728 / 0.434` | `0.955 / 0.660` | `0.636` | `86.9%` | **`38.2%`** |
| **`b1_numerics_min`** | 原生门控 | `0.924 / 0.751` | `0.931 / 0.782` | `0.751 / 0.492` | `0.855 / 0.466` | **`0.719`** | `86.6%` | `0.0%` |
| **`b1_no_dom_emb_hdrop`** | 原生门控 | `0.922 / 0.728` | `0.933 / 0.771` | `0.782 / 0.493` | **`0.985 / 0.796`** | `0.664` | `85.5%` | `0.0%` |
| **`b1_numerics_min_no_dom_emb_hdrop`（组合版，FP32）** | 原生门控 | `0.927 / 0.746` | `0.935 / 0.779` | `0.750 / 0.471` | `0.961 / 0.613` | `0.705` | `86.9%` | `0.0%`（hard0 `26.2%`） |
| `b1_l4_true4loss`（真 4 项损失） | 原生门控 | **`0.932 / 0.770`** | **`0.940 / 0.795`** | `0.791 / 0.550` | `0.858 / 0.352` | `0.697` | **`88.2%`** | `0.0%` |
| `b1_simple_gate_noprior`（简门去先验） | 原生门控 | `0.910 / 0.738` | `0.920 / 0.763` | `0.654 / 0.420` | `0.807 / 0.411` | `0.635` | `86.9%` | **`39.6%`** |
| `ab_v92_no_inv`（Stage 65 锚点） | 原生门控 | `0.916 / 0.721` | `0.938 / 0.764` | `0.693 / 0.435` | `0.954 / 0.466` | `0.601` | `81.5%` | `0.0%` |
| `spartan_h5fix`（规范主表） | 原生门控 | `0.712 / 0.456` | `0.712 / 0.456` | `0.715 / 0.450` | `0.467 / 0.083` | `0.425` | `59.5%` | `0.0%` |
| `cjepa_h5fix`（规范主表） | 掩码干预 | `0.731 / 0.435` | `0.731 / 0.435` | `0.510 / 0.284` | `0.631 / 0.108` | `0.359` | `62.9%` | `0.0%` |
| `ncii_h5fix`（规范主表） | 置零干预 | `0.691 / 0.454` | `0.691 / 0.454` | `0.493 / 0.281` | `0.486 / 0.081` | `0.438` | `61.6%` | `0.0%` |
| `cf_jepa_canon_5k_prospective`（规范主表） | `PredProx` | `0.816 / 0.585` | — | — | `0.967 / 0.692` | `0.586` | — | — |
| `cf_jepa_canon_5k_eq6`（事后参考） | `PredProx` | `0.825 / 0.598` | — | — | `0.980 / 0.827` | `0.600` | — | — |
| `lewm_canon`（规范主表） | `PredProx` | `0.781 / 0.523` | — | — | `0.855 / 0.317` | `0.515` | — | — |
| `fork_jepa_canon`（规范主表，Alg. S2） | `PredProx` | `0.606 / 0.358` | — | — | `0.555 / 0.092` | `0.342` | — | — |
| *预算敏感性：`cf_jepa_canon_20k_prosp`（8×）* | `PredProx` | `0.814 / 0.586` | — | — | `0.968 / 0.700` | `0.587` | — | — |
| *历史参考：`fork_jepa_s65d_5k_matched`* | `PredProx` | `0.726 / 0.464` | — | — | `0.691 / 0.132` | `0.450` | — | — |

---

### 6.2 反事实动作效果 $R^2$、直接位移 $R^2$、物理 RMSE 与总体/本体/被动拆解

![图 2：H1 与 H5 被动物体反事实动作效果 R² 与直接位移 R²（负 R² 全量展示）](figures/fig2_counterfactual_r2_and_displacement.png)
*矢量 PDF 版本：[fig2_counterfactual_r2_and_displacement.pdf](figures/fig2_counterfactual_r2_and_displacement.pdf)｜数据源：同表 6.1。*

**图 2 精要结论与反例局限**：
- **核心发现**：在完整展示负值区间（对数压缩至 `-1600%`）后，差距极其直观：B1 核心四变体在 H1/H5 被动物体反事实动作效果 `PosEff R²` 上达 **`+57.0%–+61.9%` / `+40.3%–+44.8%`**（7 个米制域物理 RMSE `1.11–1.15 cm`，PushT `17.5–23.8 px`），领先最佳图边基线（`SPARTAN` H1 `+37.3%`、`C-JEPA` H5 `+20.2%`）超过 `+20 pp`，而全部非图 JEPA/WM 规范基线在状态空间反事实效果上均为**负 $R^2$**（`CF-JEPA 5k -20.6%`、`LeWM -154.2%`、`Fork-JEPA -735.0%`）。
- **预算敏感性与真实局限**：将 `CF-JEPA` 扩容至 `8×` 样本预算（`20k / eff_bs=256`）虽使潜空间验证损失单调下降，但状态空间 H1/H5 `PosEff R²` 反而由 `-20.64% / -7.48%` 降至 `-44.45% / -11.38%`；另一方面，B1 家族在**绝对难度极高的 CausalWorld 三指域**上 H1/H5 `PosEff R²` 仍偏低（原 B1 仅 `+21.7% / +8.9%`，组合版 `+23.8% / +14.9%`），旋转效果 `RotEff R²` 亦仅 `+7.0%–+12.1%`，说明非凸三维力矩与三指精细抓握仍存在显著改进空间。

**表 6.2：H1 与 H5 反事实动作效果、直接位移、物理 RMSE 与总体/本体/被动物体拆解（Stage 65 冻结测试集，`seed = 6501`）**

| 模型名称 | H1 总体 `All PE` | H1 本体 `Rob PE` | **H1 被动 `PE R²` / `PD R²`** | H1 被动物理 RMSE（7域 `cm` / PushT `px`） | **H5 被动 `PE R²` / `PD R²`** | H5 被动物理 RMSE（7域 `cm` / PushT `px`） |
|---|---:|---:|---:|---:|---:|---:|
| **`b1_numerics_min`**（S65h FP32） | `+89.92%` | `+92.29%` | **`+61.91% / +71.93%`** | **`1.11 cm` / `17.6 px`** | **`+44.77% / +64.34%`** | `4.04 cm` / `28.0 px` |
| **`b1_numerics_min_no_dom_emb_hdrop`**（组合版，S65h FP32） | `+89.59%` | `+92.05%` | `+60.54% / +71.83%` | `1.13 cm` / **`17.5 px`** | `+44.37% / +63.65%` | `4.06 cm` / **`27.7 px`** |
| **`b1_no_dom_emb_hdrop`**（S65h FP32） | `+89.92%` | **`+92.54%`** | `+58.13% / +69.53%` | `1.15 cm` / `20.3 px` | `+43.23% / +61.85%` | **`4.02 cm`** / `29.8 px` |
| **`b1_canon`**（原 B1，S65f BF16 / S65h FP32） | `+89.45%` | `+92.37%` | `+57.03% / +69.04%` | `1.15 cm` / `23.8 px` | `+40.25% / +60.45%` | `4.07 cm` / `34.0 px` |
| `ab_v92_no_inv`（Stage 65 锚点） | `+89.26%` | `+92.41%` | `+53.93% / +68.55%` | `1.23 cm` / `23.2 px` | `+37.18% / +59.34%` | `4.34 cm` / `33.2 px` |
| `spartan_h5fix`（规范主表） | `+82.27%` | `+87.37%` | `+37.31% / +54.56%` | `1.53 cm` / `22.2 px` | `+14.17% / +41.24%` | `5.29 cm` / `35.7 px` |
| `cjepa_h5fix`（规范主表） | `+72.98%` | `+78.64%` | `+34.92% / +54.64%` | `1.58 cm` / `24.4 px` | `+20.22% / +44.79%` | `5.10 cm` / `36.2 px` |
| `ncii_h5fix`（规范主表） | `+61.89%` | `+73.23%` | `+14.15% / +34.57%` | `2.04 cm` / `37.0 px` | `+2.65% / +14.90%` | `5.93 cm` / `43.7 px` |
| `cf_jepa_canon_5k_prospective`（规范主表） | `+62.66%` | `+76.21%` | `-20.64% / +11.66%` | `2.32 cm` / `38.9 px` | `-7.48% / +25.84%` | `5.99 cm` / `45.2 px` |
| `cf_jepa_canon_5k_eq6`（事后参考） | `+62.66%` | `+76.21%` | `-20.64% / +42.14%` | `2.32 cm` / `38.9 px` | `-4.87% / +43.02%` | `5.99 cm` / `45.2 px` |
| `lewm_canon`（规范主表） | `+48.97%` | `+67.85%` | `-154.20% / -285.06%` | `3.09 cm` / `34.1 px` | `-4.64% / -63.00%` | `5.89 cm` / `43.6 px` |
| `fork_jepa_canon`（规范主表，Alg. S2） | `-45.05%` | `+6.23%` | `-735.02% / -1564.57%` | `5.29 cm` / `36.0 px` | `-32.24% / -388.26%` | `6.79 cm` / `44.2 px` |
| *预算敏感性：`cf_jepa_canon_20k_prosp`（8×）* | `+59.35%` | `+75.56%` | `-44.45% / +9.58%` | — | `-11.38% / +23.33%` | — |
| *预算敏感性：`cf_jepa_canon_20k_eq6`（8× 事后）* | `+59.35%` | `+75.56%` | `-44.45% / +39.97%` | — | `-5.18% / +41.34%` | — |

> **本体补充说明（Stage 65h FP32 4 臂）**：H1 本体感觉 `Proprio Eff / Disp R²` 在 `b1_canon` 为 `+83.48% / +89.41%`，`b1_no_dom_emb_hdrop` 略升至 `+83.73% / +89.52%`，而移除 `proprio_ret` 阻尼头与动作三元组后，`b1_numerics_min`（`+81.62% / +88.17%`）与组合版（`+81.43% / +88.00%`）轻度回落；H5 非退化 7 域机器人本体 `Rob7 PE R²` 四臂稳定在 `+57.09%–+58.29%`（全 8 域 `Robot PosDisp R²` 为 `+95.74%–+96.02%`）。

---

### 6.3 非平滑接触切换分层与 E5 同根配对分支对比误差效应

![图 3：接触切换分层精度与 E5 同根配对分支对比误差效应](figures/fig3_contact_switch_and_paired_e5.png)
*矢量 PDF 版本：[fig3_contact_switch_and_paired_e5.pdf](figures/fig3_contact_switch_and_paired_e5.pdf)｜数据源：[unified_contact_eval_baselines_s65f.json](../../results/stage65f/unified_contact_eval_baselines_s65f.json)、[eval_4arm_combo_s65h.json](../../results/stage65h_combo/eval_4arm_combo_s65h.json) 与 `results/stage65f/val_calib_*_s6501.json`。*

**图 3 精要结论与反例局限**：
- **核心发现**：在最考验非平滑冲击建模的接触切换层中，组合版（H1 `Any-Switch +64.95%`、`Removal +67.78%`、`Stable-NC` 误触 `0.0286`）与 `b1_numerics_min`（H1 `Onset +51.61%`、`Persist +55.42%`、H5 `Any-Switch +27.05%`）显著高于图边基线（`SPARTAN/C-JEPA` H1 `+41.8%/+41.6%`、H5 仅 `+2.0%/+1.4%`）与非图基线（`CF-JEPA` Onset `-42.7%`、`LeWM -86.4%`、`Fork-JEPA -421.9%`）；E5 验证集审计显示，将原 B1 接触门控强制置零（$e_{\text{con}}:=0$）会使配对对比误差 $\mathrm{RMSE}_\Delta$ 恶化 **`1.79×`**（`0.1429 -> 0.2560`），直接退化至 `CF-JEPA 5k/20k`（`0.2473 / 0.2494`）同一区间。
- **反例与局限**：在 `Stable-NC` 非接触误触上，极保守欠响应的 `NCII` 误触 RMS 最低（`0.0246`），但其代价值得警惕——在真实有接触的 `Any-Switch` 上 `NCII` 跌至 `+12.05%`（H5 `-13.31%`）；此外，`b1_no_dom_emb_hdrop` 在 H5 `Any-Switch`（`+16.42%` FP32 / `+16.19%` BF16）上低于 `b1_canon`（`+20.67%`）与组合版（`+27.26%`），呈现 H5 接触切换子集上的局部权衡。

---

### 6.4 物理 ID/OOD 泛化、1× 物理随机化跃升与 Exp B v2 隐藏物理溯因

![图 4：物理 ID/OOD 泛化与 Exp B v2 潜变量物理溯因](figures/fig4_physics_id_ood_and_expB.png)
*矢量 PDF 版本：[fig4_physics_id_ood_and_expB.pdf](figures/fig4_physics_id_ood_and_expB.pdf)｜数据源：[eval_4arm_combo_s65h.json](../../results/stage65h_combo/eval_4arm_combo_s65h.json)、[part2_scale_phys_eval_s6501.json](../../results/stage65g/part2_scale_phys_eval_s6501.json)、[expB_v2_b1_variants_s65f.json](../../results/stage65f/expB_v2_b1_variants_s65f.json)、[expB_unobserved_physics_v2_n128_s65e.json](../../results/stage65e/expB_unobserved_physics_v2_n128_s65e.json)。*

**图 4 精要结论与反例局限**：
- **核心发现**：(1) 仅用同等 1× 数据规模与 5k 步在随机物理上训练的首臂 `b1_nodom_oldphys_5k`，即将 8 域 `test_phys_id` H1/H5 由匹配基线 `b1_no_dom_emb` 的 `+40.55% / +16.17%` 拉升至 **`+49.47% / +29.03%`**（`+8.92 / +12.86 pp`），将严格外推的 `test_phys_ood` 拉升至 **`+44.20% / +23.07%`**（H5 达原 B1 的 `2.49×` 且 8/8 域全超固定物理基线），并在 `Exp B v2` 上首次取得正向 H5 潜变量物理交换增益 `zSwap(Phys) = +0.0019`；(2) 在纯 1× 固定物理训练的四臂中，`b1_no_dom_emb_hdrop` 是**唯一**在 H1（`+0.00149`）与 H5（`+0.00299`）双时域均使去混淆潜变量增益 $I_z^{\text{ID-twin}}(\text{PhysObj}) > 0$ 且 H5 OOD 冻结物理 $R^2$ 最高（`+24.39%`）的模型（注：作为外部参考，Stage 65e `Exp B v2` 中 `CF-JEPA 5k / LeWM / Fork-JEPA-matched` 在冻结物理 OOD 上 H1 分别为 `-171.6% / -203.1% / -247.2%`）。
- **反例与局限**：(1) `b1_nodom_oldphys_5k` 在固定物理名义集均值降至 `+51.01% / +26.54%`（尽管在 5/8 名义域上击败 `b1_no_dom_emb`，包括 `cw_pushing +16.4 pp`），下降集中于 `ogbench_single/double`（离线示范轨迹与在线随机物理采集之间的行为分布差异），且在 `Exp B v2` H1 `fetch_slide` 极低摩擦（`0.5×`）切片上因 1×/5k 样本摊薄出现欠拟合（`-14.0%`）；(2) 组合版 `b1_numerics_min_no_dom_emb_hdrop` 虽在 `Phys-ID/OOD` 绝对 $R^2$ 上高于 `b1_no_dom_emb_hdrop`，但叠加剥离 6 项数值补丁后，$I_z^{\text{ID-twin}}(\text{PhysObj})$ **回退为负值（`-0.00103 / -0.00520`）**，清晰揭示 1× 固定物理下极简数值化与潜变量物理溯因通道之间的拮抗；(3) **5× 物理随机化训练（`b1_nodom_5xphys_5k` 等）目前仍在 GPU 6 进行中（`500+/5000` 步），在完整评测落盘前不对其性能作任何提前断言。**

**表 6.3：物理 ID/OOD 泛化（8 域）与 Exp B v2（`N=128`）隐藏物理溯因汇总（`seed = 6501`）**

| 模型变体 | 训练数据与物理分布 | 名义 `Nominal` H1 / H5 $R^2$ | 内插 `Phys-ID` H1 / H5 $R^2$ | 外推 `Phys-OOD` H1 / H5 $R^2$ | `Exp B v2` OOD 冻结物理 H1 / H5 $R^2$ | `Exp B v2` $I_z^{\text{ID-twin}}(\text{PhysObj})$ H1 / H5 | `Exp B v2` `zSwap(Phys)` H1 / H5 | 状态 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `b1_canon`（原 B1，FP32） | 1× 固定物理（65k） | `+57.01% / +40.26%` | `+41.48% / +15.95%` | `+31.60% / +9.27%` | `+39.94% / +21.63%` | `-0.00098 / -0.00241` | `-0.00015 / -0.00002` | 已完成 |
| `b1_numerics_min`（FP32） | 1× 固定物理（65k） | **`+61.91% / +44.77%`** | `+47.55% / +18.69%` | `+37.28% / +12.11%` | **`+42.42%`** / `+20.03%` | `-0.00087 / -0.00247` | — | 已完成 |
| `b1_no_dom_emb_hdrop`（FP32） | 1× 固定物理（65k） | `+58.13% / +43.23%` | `+39.83% / +16.97%` | `+31.46% / +11.13%` | `+39.48%` / **`+24.39%`** | **`+0.00149 / +0.00299`** | `+0.00021 / -0.00049` | 已完成 |
| `b1_numerics_min_no_dom_emb_hdrop`（组合版） | 1× 固定物理（65k） | `+60.54% / +44.37%` | `+44.79% / +18.09%` | `+34.48% / +10.96%` | `+39.90% / +21.11%` | `-0.00103 / -0.00520` | — | 已完成 |
| `b1_no_dom_emb`（S65g） | 1× 固定物理（65k） | `+55.37% / +39.67%` | `+40.55% / +16.17%` | `+30.98% / +9.61%` | `+38.28% / +19.68%` | `-0.00334 / -0.00124` | `+0.00039 / -0.00097` | 已完成 |
| `b1_no_dom_emb_phys_abd`（S65g） | 1× 固定物理 + 增益增强 | `+58.22% / +42.42%` | `+43.94% / +18.07%` | `+35.71% / +9.36%` | `+39.19% / +21.86%` | `-0.00144 / -0.00525` | `-0.00040 / -0.00155` | 已完成 |
| **`b1_nodom_oldphys_5k`**（S65g） | **1× 随机物理（65k）** | `+51.01% / +26.54%` | **`+49.47% / +29.03%`** | **`+44.20% / +23.07%`** | `+35.28% / +20.66%` | 未单独输出 | **`+0.0004 / +0.0019`** | 已完成 |
| `b1_nodom_5xphys_5k` | 5× 随机物理（327k） | — | — | — | — | — | — | **进行中（GPU 6，`500+/5k`）** |
| `b1_nodom_5xphys_20k` 及剩余 5 臂 | 5× 随机 / 1× 20k | — | — | — | — | — | — | **排队中 / 未测** |

---

### 6.5 B1 家族消融帕累托权衡与双物体纯两跳间接因果传递

![图 5：B1 家族双物体两跳因果传递与消融/组合帕累托前沿](figures/fig5_b1_pareto_and_twohop.png)
*矢量 PDF 版本：[fig5_b1_pareto_and_twohop.pdf](figures/fig5_b1_pareto_and_twohop.pdf)｜数据源：[eval_4arm_combo_s65h.json](../../results/stage65h_combo/eval_4arm_combo_s65h.json)、[unified_contact_eval_all7_b1_s65f.json](../../results/stage65f/unified_contact_eval_all7_b1_s65f.json)。*

**图 5 精要结论与反例局限**：
- **核心发现**：左图展示了双物体域（`ogbench_double`, `cw_stacking2`）上第二被动物体 `obj1` 及严格无 `EE->obj` 直接接触的 **H5 纯两跳间接传递**（`EE -> obj_A -> obj_B`）：组合版在 H5 纯两跳 `obj1`（`+43.05%`）与 `cw_stacking2` 纯两跳（`+47.28%`）居四臂之首，`b1_no_dom_emb_hdrop` 在 `ogbench_double` 纯两跳（`+57.34%`）与双物纯两跳均值（`+39.51%`）居首；右图揭示全部 9 个 B1 变体在「H1 动力学 $R^2$」与「原生 `OBJ<->OBJ` Max AP」之间构成清晰的非支配帕累托前沿（`b1_no_dom_emb_hdrop` $\to$ `b1_combo` $\to$ `b1_numerics_min`），单流 GRU（`b1_single_gru`）虽然提高 H1 动力学至 `+59.22%`，却令二次 `OBJ<->OBJ` AUROC 由 `0.974` 跌至 `0.677`，定位了双流溯因在多体稀有接触中的保护作用。
- **反例与局限**：`b1_numerics_min` 在 `cw_stacking2` H5 纯两跳 `obj1` 上出现严重塌缩（仅 `+0.75%`，远低于原 B1 `+22.11%`），组合版虽将其修复至 `+47.28%`，却同时在 `ogbench_double` H5 纯两跳上由 `nodom_hdrop` 的 `+57.34%` 回落至 `+38.82%` 且 `OO` 动态切换根 Max AP 降至 `0.4005`（vs `nodom_hdrop` `0.7232`）。

---

### 6.6 Protocol 1 子目标控制：全家族对照、6 项机制消融与 Stage 65g 配对双分离

> **严格模型归属提示**：本节所有 Stage 65f / Stage 65g Protocol 1 控制实测均**仅归属原版 `b1_canon`** 与规范外部基线；`b1_numerics_min`、`b1_no_dom_emb_hdrop`、`b1_numerics_min_no_dom_emb_hdrop` 与 `b1_nodom_oldphys_5k` 的 P1 控制均**未测**。

![图 6：Protocol 1 子目标到达控制全家族对比、机制消融与潜空间-物理双分离配对效应](figures/fig6_p1_subgoal_and_paired_latent.png)
*矢量 PDF 版本：[fig6_p1_subgoal_and_paired_latent.pdf](figures/fig6_p1_subgoal_and_paired_latent.pdf)｜数据源：`results/stage65f/p1_acmpc_*_ep50_s6501.json` 与 `results/stage65g/p1_s65g_*_paired_ep50_s6501.json`。*

**图 6 精要结论与反例局限**：
- **核心发现**：(1) 在零可学习策略/价值参数的统一 AC-MPC 下，`b1_canon` 在全部 8/8 域上包揽 `Early` 与 `Strict` 第一，八域均值达 **`67.25% / 53.25%`**（终态距降 `+59.20%`），显著高于 `CF-JEPA 5k`（`33.25% / 14.25%`）、`LeWM`（`24.75% / 16.00%`）、`Fork-JEPA`（`17.75% / 11.50%`）以及 `8×` 预算的 `CF-JEPA 20k`（`36.00% / 17.75%`，终态距降 `-1.02%`）；将 `b1_canon` 接触门控强制置零（$e_{\text{con}}:=0$）后，`Strict` 骤降 `-40.25 pp` 至 `13.00%`，验证了接触门控通路在控制决策中的必要性。(2) Stage 65g 400 回合严格配对实验（图 6B）揭示清晰的**跨模型双分离**：无显式物理接触图的 JEPA 模型改用原生潜空间评分绕过 Ridge 解码后严格终态显著上升（`LeWM +6.00 pp`, `Fork-JEPA +3.75 pp`，并提速 `8.8%–22.1%`），但绝对水平仍仅 `19.5% / 13.8%`；而直接高精度预测物理接触的 `b1_canon` 使用纯物理终态代价即达 **`55.50%` Strict**，叠加任何拟合潜空间编码器均显著退化（`-15.75` 至 `-23.25 pp`）。
- **反例与真实局限（含最新完成的 `noanc` 与 `nohist` 消融）**：(1) 关闭池外锚点（`noanc`）在 P1 上结果与完整版几乎一致（`67.25% / 53.25%`），这是因为 P1 中 $\kappa_d = 0.0$、锚点实际执行率本就仅 `0.2%`，说明池外锚点+门限的价值主要体现在 P2 多步 `T17` 而非 P1；(2) 关闭历史帧（`nohist`）虽使八域均值小幅下滑（`65.50% / 51.00%`）且在速度/旋转敏感的 `pusht`（`Strict 40% -> 18%`）和 `cw_stacking2`（`24% -> 14%`）上明显退化，但在 `fetch_push`（`62% -> 74%`）与 `ogbench_single`（`84% -> 88%`）上反而出现**反例上升**，表明在固定物理短视野推块中 `b1_canon` 存在一定的历史过拟合噪声；(3) 消融 `nocwcs`（CW3 `Strict 36.0% -> 22.7%`）与 `nocwcs+nodelta`（Abs4 `37.0% -> 17.5%`）如实证明 **AC-MPC 的绝对高分显著受益于 2 节点 $\delta$ 与 CW 8D 编解码器**（并非纯模型裸功劳，但所有世界模型均公平共享同一编解码器）。

**表 6.4：Protocol 1 完整八域实测与机制消融汇总（每域 `50` 回合 = `400` 回合/臂，`seed = 6501`）**

| 对照臂（实际评测模型） | `FPush` E/S | `FSlide` E/S | `OGB-1` E/S | `OGB-2` E/S | `PushT` E/S | `CW-Push` E/S | `CW-Pick` E/S | `CW-Stk2` E/S | **均值 Early / Strict** | **终态距降 FinRed** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`b1_canon` Full（5k, 1×）** | **`68/62`** | **`70/52`** | **`92/84`** | **`92/80`** | **`50/40`** | **`76/52`** | `48/32` | **`42/24`** | **`67.25% / 53.25%`** | **`+59.20%`** |
| `b1_canon` 去锚点（`noanc`） | `68/62` | `70/52` | `92/84` | `92/80` | `50/40` | `76/52` | `48/32` | `42/24` | `67.25% / 53.25%` | `+58.99%` |
| `b1_canon` 去历史帧（`nohist`） | `78/74` | `64/50` | `96/88` | `86/80` | `30/18` | `76/46` | `52/38` | `42/14` | `65.50% / 51.00%` | `+57.31%` |
| `b1_canon` 去收缩视野（`nosh`） | `64/62` | `74/58` | `90/60` | `90/60` | `50/42` | `72/54` | `40/30` | `34/18` | `64.25% / 48.00%` | `+55.94%` |
| **`b1_canon` 接触置零（`z0con`）** | `12/10` | `50/40` | `12/8` | `10/6` | `18/8` | `26/20` | `14/8` | `8/4` | **`18.75% / 13.00%`** | `+22.18%` |
| `cf_jepa_canon`（5k, 1×，规范） | `18/16` | `54/42` | `52/18` | `54/14` | `32/10` | `18/4` | `22/6` | `16/4` | `33.25% / 14.25%` | `+5.60%` |
| `lewm_canon`（5k, 1×，规范） | `22/16` | `52/40` | `24/14` | `12/8` | `28/12` | `26/22` | `26/14` | `8/2` | `24.75% / 16.00%` | `+14.59%` |
| `fork_jepa_canon`（Alg. S2，规范） | `10/10` | `56/44` | `8/4` | `0/0` | `32/10` | `20/12` | `14/12` | `2/0` | `17.75% / 11.50%` | `-5.61%` |
| 物理制动参考 `Brake Hold` $A^0$ | `6/6` | `56/44` | `2/0` | `8/8` | `0/0` | `2/2` | `4/2` | `0/0` | `9.75% / 7.75%` | `+11.38%` |
| *预算敏感性：`cf_jepa_canon_20k`（8×）* | `20/18` | `58/42` | `46/20` | `60/16` | `38/16` | `18/12` | `24/12` | `24/6` | `36.00% / 17.75%` | `-1.02%` |
| *Stage 65g 配对纯物理终态：`b1_canon phys_term`* | `78/74` | `72/58` | `92/82` | `92/84` | `52/44` | `70/48` | `40/30` | `38/24` | `66.75% / 55.50%` | `+59.58%` |
| *新 B1 变体（`numerics_min` / `nodom_hdrop` / `combo` / `oldphys_5k`）* | — | — | — | — | — | — | — | — | **`未测`** | **`未测`** |

---

### 6.7 Protocol 2 反事实回溯、非平凡子集、3 次重试（T16）与 3 步重规划（T17）

> **严格模型归属提示**：Protocol 2 全部 `15/15` 完成臂（`5,760` 事件）均**仅归属原版 `b1_canon`** 与规范外部基线；其余 B1 变体均**未测**。

![图 7：Protocol 2 反事实回溯、重试（T16）与三步重规划（T17）控制结果](figures/fig7_p2_rewind_retry_replan.png)
*矢量 PDF 版本：[fig7_p2_rewind_retry_replan.pdf](figures/fig7_p2_rewind_retry_replan.pdf)｜数据源：`results/stage65f/p2_acmpc_*_ev48_s6501.json`（全部 15 个文件）。*

**图 7 精要结论与反例局限**：
- **核心发现**：在严格区分“纯前瞻 vs 事后 Eq.6 合法信息”后，纯前瞻 `b1_canon`（`1S 64.55% / 非平凡 NT 52.83% / T16 Any3 70.05% / T17 50.99%`）在全部 8/8 域上大幅领先同口径纯前瞻 `CF-JEPA 5k`（`41.24% / 28.64% / 45.83% / 30.90%`）与 `8×` 预算 `CF-JEPA 20k`（纯前瞻 `42.30% / 31.51%`，即便给予 Eq.6 事后残差仍仅 `44.40% / 32.17% / 57.03% / 30.41%`）；尤为突出的是，**全部外部基线在 3 步零样本重规划 `T17` 上均低于原地物理制动 `Brake Hold`（`32.63%`），唯独 `b1_canon` 达到 `50.99%`（非平凡 `37.50%` vs 制动 `9.11%`）**；接触门控置零干预（$e_{\text{con}}:=0$）在全部 8/8 域与 4 项指标上逐位退化至与物理制动 $A^0$ 完全重合（锚点率 `100.0%`），直接验证无绕行接触图的本体捷径。
- **反例与局限**：(1) 在 `pusht` 上，`b1_canon` 非平凡单次成功率仅 `13.6%`（因接触态验证残差 `0.232` 远高于非接触态 `0.067`，导致安全门限 $\kappa_d=0.05$ 在 `33.3%` 事件上保守回退；关闭门限 `--kappa-gate 0.0` 可使 `pusht NT` 升 `+6.9 pp` 且八域 `NT` 升至 `54.13%`，但同时令 3 步 `T17` 下降 `-3.93 pp` 至 `47.06%`，呈现清晰的探索-稳定权衡）；(2) E7 `F1'` 缓存局部手术重试在全 8 域 384 事件上的排序虽同向（`F1' 70.05% > factual 69.79% > shuffled_feedback 69.27%`），但总差异仅 `1–3` 个事件，**单种子下不构成统计显著优势**；(3) `b1_oneshot_f1p`（给予 `b1_canon` 事实分支残差做 1S 重溯因）反而令 1S 整体小幅下滑至 `60.90%`，说明简单把单块事实反馈混入原固定物理模型并不总是增益。

**表 6.5：Protocol 2 全部 15 臂汇总（8 域 × 48 事件 = `384` 事件/臂，完整预算分母，`seed = 6501`）**

| 对照臂（实际评测模型 / 消融） | 合法信息口径 | `1S` 全集 | **`1S` 非平凡（$D_{\text{init}} \ge 0.2$）** | `T16` 3 次任一成功 | **`T17` 3 步零样本** | `T17` 非平凡 | `1S` 锚点率 |
|---|---|---:|---:|---:|---:|---:|---:|
| **`b1_canon` Full（5k, 1×）** | 纯前瞻（T16 用 `F1'`） | `64.55%` | `52.83%` | `70.05%` | **`50.99%`** | **`37.50%`** | `32.3%` |
| `b1_canon` 去安全门限（`κ=0.0`） | 纯前瞻 | **`64.56%`** | **`54.13%`** | **`71.61%`** | `47.06%` | `33.98%` | `0.3%` |
| `b1_canon` 去池外锚点（`noanc`） | 纯前瞻 | `64.56%` | `54.13%` | `71.61%` | `47.06%` | `33.98%` | `0.0%` |
| `b1_canon` 负 RMS 评分（`neg_rms`） | 纯前瞻 | `62.73%` | `52.13%` | `70.83%` | `49.70%` | `36.65%` | `18.8%` |
| `b1_canon` 重试对照（`ret_factual`） | 纯前瞻（无重试重溯因） | `64.55%` | `52.83%` | `69.79%` | `50.99%` | `37.50%` | `32.3%` |
| `b1_canon` 重试阴性对照（`ret_shuffled`） | 纯前瞻（跨事件错配反馈） | `64.55%` | `52.83%` | `69.27%` | `50.99%` | `37.50%` | `32.3%` |
| `b1_canon` 单次叠加事实反馈（`b1os`） | 含事实分支反馈 | `60.90%` | `49.37%` | `70.05%` | `50.99%` | `37.50%` | `33.3%` |
| `cf_jepa_canon` 5k（纯前瞻，规范） | 纯前瞻 | `41.24%` | `28.64%` | `45.83%` | `30.90%` | `16.92%` | `41.7%` |
| `cf_jepa_canon` 5k（Eq.6，规范事后） | 事后 Eq.6 残差 | `42.86%` | `28.59%` | `50.26%` | `29.30%` | `13.13%` | `43.0%` |
| `lewm_canon`（5k，规范） | 纯前瞻 | `36.45%` | `21.47%` | `46.35%` | `29.61%` | `15.37%` | `35.2%` |
| `fork_jepa_canon`（Alg. S2，规范） | 纯前瞻 | `32.38%` | `10.05%` | `35.42%` | `29.76%` | `10.74%` | `73.7%` |
| **`b1_canon` 接触置零（$e_{\text{con}}:=0$）** | 纯前瞻（干预） | **`33.42%`** | **`8.77%`** | **`33.33%`** | **`32.63%`** | **`9.11%`** | **`100.0%`** |
| 物理制动参考 `Brake Hold` $A^0$ | 被动参考 | `33.42%` | `8.77%` | `33.33%` | `32.63%` | `9.11%` | `100.0%` |
| *预算敏感性：`cf_jepa_canon_20k`（8× 纯前瞻）* | 纯前瞻 | `42.30%` | `31.51%` | `51.56%` | `32.20%` | `18.77%` | `28.1%` |
| *预算敏感性：`cf_jepa_canon_20k`（8× Eq.6 事后）* | 事后 Eq.6 残差 | `44.40%` | `32.17%` | `57.03%` | `30.41%` | `15.44%` | `34.9%` |
| *新 B1 变体（`numerics_min` / `nodom_hdrop` / `combo` / `oldphys_5k`）* | — | **`未测`** | **`未测`** | **`未测`** | **`未测`** | **`未测`** | **`未测`** |

---

### 6.8 Protocol 3 冻结换模官方评测（严格分拆二元终态成功率与异质连续原生主分）

> **严格模型归属与数据溯源提示**：(1) 本节所有 P3 结果**仅归属实际评测的原版 `b1_canon`** 与规范外部基线，其余 B1 新变体均**未测**；(2) `b1_canon` 全 8 域冻结换模（`phitb=0.15`, `n=32`, `0` 在线步）由 `2026-12-24` GPU2 ECC 故障前已完成落盘的 5 个非 CW 域日志（[p3_swap_phitb015_b1_canon_s6501.log](../../results/stage65f/logs/p3_swap_phitb015_b1_canon_s6501.log)）与 0-ECC GPU0 的 3 个 CW 域 JSON（[p3_acmpc_frozen_wm_swap_b1_canon_cw3__phitb_0p15_n32_off6000_on0_s6501.json](../../results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_cw3__phitb_0p15_n32_off6000_on0_s6501.json)）拼合组成（由 $n/32$ 精确二元计数算得 8 域 Macro 终态成功率为 `92/256 = 35.94%`，与 Stage 65f 报告 #5 按日志 1 位小数计算的 `35.95%` 仅差 `0.01 pp` 舍入）；0-ECC GPU5 单 JSON 8 域洁净复现目前处于**进行中**；(3) `b1_canon` 接触置零干预（`z0con`）全 8 域 JSON 已于 `2026-12-25 10:02` **100% 完成落盘**（[p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15__z0con_n32_off6000_on0_s6501.json](../../results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15__z0con_n32_off6000_on0_s6501.json)）。

![图 8：Protocol 3 冻结世界模型替换官方评测](figures/fig8_p3_frozen_wmswap_official.png)
*矢量 PDF 版本：[fig8_p3_frozen_wmswap_official.pdf](figures/fig8_p3_frozen_wmswap_official.pdf)｜数据源：`results/stage65f/p3_acmpc_frozen_wm_swap_*_n32_off6000_on0_s6501.json` 及 `results/stage65f/logs/p3_swap_phitb015_b1_canon_s6501.log`。*

**图 8 精要结论与反例局限**：
- **核心发现**：在跨模型完全冻结共享离线 $(W_\psi, \pi_\phi)$ 与统一 AC-MPC 求解器、且**零在线环境交互**的受控换模协议下，仅替换世界模型即令 8 域**严格二元官方终态成功率 Macro** 从 `Prior Only 1.17%`、`Fork-JEPA 1.17%`、`CF-JEPA 5k 1.95%`、`LeWM 3.52%` 与 `8× 预算 CF-JEPA 20k 5.08%` 跃升至 **`b1_canon` 的 `35.94%`（`92/256`，为 `8× CF-JEPA 20k` 的 `7.08×`、`1× CF-JEPA 5k` 的 `18.4×`）**，包括 `ogbench_single 68.8%`、`ogbench_double 93.8%`（所有外部基线均为 `0.0%`）与 `fetch_push 90.6%`；当把 `b1_canon` 的接触门控置零（$e_{\text{con}}:=0$）后，全 8 域二元终态成功率骤降至 **`0.39%`（`1/256`，跌落 `92×`）**。在单列的 4 个连续原生主分域中，`b1_canon` 同样在 `pusht` 最大覆盖率（`61.5%`）、`cw_pushing`（`38.6%`）与 `cw_stacking2`（`23.7%`）上领先所有对照。
- **反例与真实局限**：(1) 在 `cw_picking`（三指抓举）上，`b1_canon` 零在线冻结换模的连续分数主分仅 **`1.9%`**，**低于物理制动 `Hold A^0`（`3.4%`）**，且 `cw_picking`、`cw_stacking2` 二元终态成功率均为 `0.0%`、`pusht` 二元 $>95\%$ 终态成功率仅 `3.1%`（`1/32`）——直接暴露在 `0` 在线交互与 $\tau_{\text{cap}}=5$ 离线短视野价值下，窄流形三维抓握与高精度非凸旋转仍远未达到官方任务天花板；(2) 如表 4.1 所述，统一加入的 `--p3-phi-tiebreak 0.15` 依赖领域平滑物理势能 $\Phi_d$，其作用是公平打破全模型共同面对的远距 $W_\psi=0$ 死区，但需待进行中的 `online_closed_loop`（每域 `20k` 原生步）完成全部 8 域评测后，方可检验长视野在线学习对上述瓶颈的补足效果（截至快照，`online_closed_loop` 已完成阶段性日志：`b1_canon fetch_push Fin=90.6%, Ret=-4.22`；`cf_jepa_canon fetch_push 28.1% / fetch_slide 0.0% / ogbench_single 0.0%`，其余域进行中）。

**表 6.6A：Protocol 3 冻结换模——严格二元官方终态成功率（`Official Final Success Rate %`，全 8 域同口径二元指标，`n=32`，`0` 在线步）**

| 冻结世界模型（统一 `phitb=0.15`） | `FPush` | `FSlide` | `OGB-1` | `OGB-2` | `PushT` (`>95%`) | `CW-Push` (`>0.9`) | `CW-Pick` (`>0.9`) | `CW-Stk2` (`>0.9`) | **8 域二元 Macro** | **8 域 `Any` 二元** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`b1_canon`（原 B1，5k 1×；5+3 域拼合）** | **`90.6%`** | **`18.8%`** | **`68.8%`** | **`93.8%`** | **`3.1%`** | **`12.5%`** | `0.0%` | `0.0%` | **`35.94%`**（日志1位 `35.95%`） | **`42.19%`**（日志1位 `42.20%`） |
| `lewm_canon`（5k，规范） | `28.1%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `3.52%` | `5.47%` |
| `cf_jepa_canon` 5k（1×，规范） | `15.6%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `1.95%` | `2.73%` |
| `fork_jepa_canon`（Alg. S2，规范） | `9.4%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `1.17%` | `1.56%` |
| 离线先验 `Offline Prior Only` ($\pi_\phi$) | `6.2%` | `3.1%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `1.17%` | `1.95%` |
| 物理制动 `Brake Hold` $A^0$ | `6.2%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.78%` | `0.78%` |
| **`b1_canon` 接触置零（`z0con`，8/8 已完）** | `3.1%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | **`0.39%`** | **`1.17%`** |
| *预算敏感性：`cf_jepa_canon_20k`（8×）* | `37.5%` | `3.1%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `5.08%` | `6.64%` |
| *新 B1 变体（`numerics_min` / `nodom_hdrop` / `combo` / `oldphys_5k`）* | — | — | — | — | — | — | — | — | **`未测`** | **`未测`** |

**表 6.6B：Protocol 3 冻结换模——非二元连续原生主分与官方 Return 分域明细（不混称成功率）**

> **异质指标构成声明**：下表右侧最后两列仅作与既有 Stage 65f JSON 对齐参考的**异质原生主分复合均值**（由表 6.6A 的 4 个二元域 `FPush/FSlide/OGB-1/OGB-2` + 本表 `PushT` 覆盖率 + 3 个 `CW` 连续分数得分平均构成），**绝非统一成功率**；各域 Return 量纲互异，故仅按域展示、不作无意义跨量纲平均。

| 冻结世界模型（`n=32`，`0` 在线步） | `PushT` 最大覆盖率（`Ret`） | `CW-Push` 连续分数（`Ret`） | `CW-Pick` 连续分数（`Ret`） | `CW-Stk2` 连续分数（`Ret`） | `FPush / FSlide` `Ret` | `OGB-1 / OGB-2` `Ret` | *异质 8 域原生主分复合均值（非成功率）* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`b1_canon`（原 B1，5k 1×；5+3 域拼合）** | **`61.5%`** (`+81.60`) | **`38.6%`** (`+2.46`) | `1.9%` (`-0.21`) | **`23.7%`** (`-0.21`) | `-4.46 / -16.81` | **`+0.69 / +0.94`** | `49.71%` |
| `lewm_canon`（5k，规范） | `32.8%` (`+10.24`) | `8.2%` (`-8.19`) | `0.1%` (`-7.11`) | `5.2%` (`-7.72`) | `-7.53 / -23.86` | `+0.00 / +0.00` | `9.30%` |
| `cf_jepa_canon` 5k（1×，规范） | `21.8%` (`+19.24`) | `7.4%` (`-2.32`) | `0.0%` (`+0.80`) | `11.1%` (`-3.37`) | `-10.87 / -23.79` | `+0.00 / +0.00` | `6.99%` |
| `fork_jepa_canon`（Alg. S2，规范） | `22.7%` (`+16.65`) | `3.5%` (`-9.66`) | `0.7%` (`-4.84`) | `4.8%` (`-9.25`) | `-9.05 / -24.81` | `+0.00 / +0.00` | `5.13%` |
| `Offline Prior Only` ($\pi_\phi$) | `14.1%` (`+13.94`) | `6.6%` (`-6.89`) | `0.0%` (`-8.35`) | `5.0%` (`-12.71`) | `-18.25 / -23.47` | `+0.00 / +0.00` | `4.37%` |
| `Brake Hold` $A^0$ | `7.0%` (`+20.99`) | `8.3%` (`-6.27`) | **`3.4%`** (`-7.18`) | `17.1%` (`-5.67`) | `-8.85 / -24.04` | `+0.00 / +0.00` | `5.26%` |
| **`b1_canon` 接触置零（`z0con`，8/8 已完）** | `10.5%` (`+11.34`) | `5.9%` (`+3.19`) | `0.0%` (`+2.27`) | `8.1%` (`-1.82`) | `-13.21 / -26.58` | `+0.00 / +0.00` | `3.46%` |
| *预算敏感性：`cf_jepa_canon_20k`（8×）* | `28.8%` (`+12.07`) | `5.8%` (`-5.34`) | `0.0%` (`+0.22`) | `12.3%` (`-2.42`) | `-7.35 / -23.60` | `+0.00 / +0.00` | `10.94%` |

---

## 7. 结果来源 JSON 索引与可复现资产清单

本文全部 8 张结果图与结构化核验摘要均由脚本 [scripts/generate_figures_and_tables.py](scripts/generate_figures_and_tables.py) 一次性直接读取底层冻结 JSON/日志生成，全部 64 个底层文件的精确字节数与 SHA-256（前 16 位）最小来源清单见 [SOURCE_MANIFEST.tsv](SOURCE_MANIFEST.tsv) 及结构化汇总 [data_summary_extracted.json](data_summary_extracted.json)，自动化一致性检验脚本位于 [scripts/verify_report_consistency.py](scripts/verify_report_consistency.py)。下表列出按主题分类的核心来源文件相对链接：

| 主题分类 | 核心结果来源文件（相对仓库路径） | 覆盖内容与说明 |
|---|---|---|
| **数据集与 5× 审计** | [results/stage65/dataset_audit_s65.json](../../results/stage65/dataset_audit_s65.json)、[results/stage65g/dataset_5x_audit_s65g.json](../../results/stage65g/dataset_5x_audit_s65g.json)、[results/stage65g/queue_state_s65g.json](../../results/stage65g/queue_state_s65g.json) | Stage 65 1× 8 路互斥审计、Stage 65g 精确 5×（`327,680` 根 / `24.22M` 转移）审计与当前队列状态 |
| **统一边接触与动力学** | [results/stage65f/unified_contact_eval_baselines_s65f.json](../../results/stage65f/unified_contact_eval_baselines_s65f.json)、[results/stage65f/unified_contact_eval_delta1_s65f.json](../../results/stage65f/unified_contact_eval_delta1_s65f.json)、[results/stage65f/unified_contact_eval_cfjepa20k_s65f.json](../../results/stage65f/unified_contact_eval_cfjepa20k_s65f.json)、[results/stage65f/unified_contact_eval_all7_b1_s65f.json](../../results/stage65f/unified_contact_eval_all7_b1_s65f.json)、[results/stage65f/b1_ablations_verify_s65f.json](../../results/stage65f/b1_ablations_verify_s65f.json) | 规范外部基线、`b1_canon_hard0`、`fork_jepa_canon`（Alg. S2）、`CF-JEPA 20k (8×)`、全部 7 项 Stage 65f B1 消融及参数量核验 |
| **四臂组合、两跳与物理泛化** | [results/stage65h_combo/eval_4arm_combo_s65h.json](../../results/stage65h_combo/eval_4arm_combo_s65h.json)、[results/stage65g/part2_scale_phys_eval_s6501.json](../../results/stage65g/part2_scale_phys_eval_s6501.json)、[results/stage65f/expB_v2_b1_variants_s65f.json](../../results/stage65f/expB_v2_b1_variants_s65f.json)、[results/stage65e/expB_unobserved_physics_v2_n128_s65e.json](../../results/stage65e/expB_unobserved_physics_v2_n128_s65e.json) | 原 B1 / `numerics_min` / `nodom_hdrop` / 组合版 FP32 全套评测（含两跳与 E5）、1× 物理随机化 `b1_nodom_oldphys_5k`、`Exp B v2` |
| **E5 配对对比校准** | [val_calib_b1_canon_s6501.json](../../results/stage65f/val_calib_b1_canon_s6501.json)、[val_calib_b1_canon_z0con_s6501.json](../../results/stage65f/val_calib_b1_canon_z0con_s6501.json)、[val_calib_cf_jepa_canon_s6501.json](../../results/stage65f/val_calib_cf_jepa_canon_s6501.json)、[val_calib_cf_jepa_canon_20k_s6501.json](../../results/stage65f/val_calib_cf_jepa_canon_20k_s6501.json)、[val_calib_lewm_canon_s6501.json](../../results/stage65f/val_calib_lewm_canon_s6501.json)、[val_calib_fork_jepa_canon_s6501.json](../../results/stage65f/val_calib_fork_jepa_canon_s6501.json) | 6 组世界模型（含接触置零干预）的 `val` 集配对对比误差 $\mathrm{RMSE}_\Delta$、$\mathrm{RMSE}_{\text{abs}}$ 与共模方差比 $\rho$ |
| **Protocol 1 控制** | [p1_acmpc_b1_canon_full_ep50_s6501.json](../../results/stage65f/p1_acmpc_b1_canon_full_ep50_s6501.json) 等 12 个 Stage 65f P1 JSON（含最新 `noanc`/`nohist`）及 9 个 Stage 65g 配对 P1 JSON（`results/stage65g/p1_s65g_*_paired_ep50_s6501.json`） | 全家族 P1 50 回合/域、全部 6 项 `b1_canon` 机制消融与 Stage 65g 3,600 回合潜空间 vs 物理双分离配对评测 |
| **Protocol 2 控制** | [p2_acmpc_b1_canon_full_ev48_s6501.json](../../results/stage65f/p2_acmpc_b1_canon_full_ev48_s6501.json) 等全部 15 个 Stage 65f P2 JSON（`results/stage65f/p2_acmpc_*_ev48_s6501.json`） | 全 15 臂（含 `1S`、非平凡 `NT`、`T16`、`T17`、前瞻 vs 事后、`z0con` 及全部机制消融） |
| **Protocol 3 控制** | [p3_acmpc_frozen_wm_swap_b1_canon_cw3__phitb_0p15_n32_off6000_on0_s6501.json](../../results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_cw3__phitb_0p15_n32_off6000_on0_s6501.json)、[p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15__z0con_n32_off6000_on0_s6501.json](../../results/stage65f/p3_acmpc_frozen_wm_swap_b1_canon_full__phitb_0p15__z0con_n32_off6000_on0_s6501.json)、[p3_swap_phitb015_b1_canon_s6501.log](../../results/stage65f/logs/p3_swap_phitb015_b1_canon_s6501.log) 及 `cf_jepa_5k/20k`、`lewm`、`fork_jepa`、`prior_only`、`hold` 对应 JSON | 全部 5 大规范家族 + 8× + 离线先验 + 物理制动 + 全 8 域 `z0con` 冻结换模；进行中任务日志见 `p3_swap_phitb015_b1_canon_all8_gpu5_s6501.log`、`p3_online_phitb015_*_s6501.log` 与 `P2_train_b1_nodom_5xphys_5k.log` |
| **本报告结果图资产** | [图 1](figures/fig1_unified_contact_ap_auroc.png)（[PDF](figures/fig1_unified_contact_ap_auroc.pdf)）、[图 2](figures/fig2_counterfactual_r2_and_displacement.png)（[PDF](figures/fig2_counterfactual_r2_and_displacement.pdf)）、[图 3](figures/fig3_contact_switch_and_paired_e5.png)（[PDF](figures/fig3_contact_switch_and_paired_e5.pdf)）、[图 4](figures/fig4_physics_id_ood_and_expB.png)（[PDF](figures/fig4_physics_id_ood_and_expB.pdf)）、[图 5](figures/fig5_b1_pareto_and_twohop.png)（[PDF](figures/fig5_b1_pareto_and_twohop.pdf)）、[图 6](figures/fig6_p1_subgoal_and_paired_latent.png)（[PDF](figures/fig6_p1_subgoal_and_paired_latent.pdf)）、[图 7](figures/fig7_p2_rewind_retry_replan.png)（[PDF](figures/fig7_p2_rewind_retry_replan.pdf)）、[图 8](figures/fig8_p3_frozen_wmswap_official.png)（[PDF](figures/fig8_p3_frozen_wmswap_official.pdf)） | 8 张全中文科学结果图（PNG 300 DPI + 矢量 PDF，共 16 文件） |
