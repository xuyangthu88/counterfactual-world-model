# WhatIf 原生有向因果图无监督方法：向量化核心公式与端到端训练协议

> **对应实现**：[`whatif/neural_scm/directed_model.py`](../whatif/neural_scm/directed_model.py)（`DirectedNeuralOpWhatIf`，100% 纯神经、零硬编码物理公式、零图标签） · [`whatif/neural_scm/fit_dir.py`](../whatif/neural_scm/fit_dir.py)（`dnop_shared9_unsup` / `dnop_shared7_unsup`） · [`whatif/neural_scm/directed_bench.py`](../whatif/neural_scm/directed_bench.py)（4D 跨物理范式无监督基准）  
> **配套实验报告**：[`reports/stages/40-native-directed-causal-graph.md`](stages/40-native-directed-causal-graph.md)

---

## 一、方法核心直觉与整体流程

传统因果图发现方法（如 NRI、NCII）依赖被动观测轨迹推断静态或对称交互边，无法回答“**在同一未知物理情境下更换动作，哪些有向因果边被新建、切断或重定向，以及运动差沿哪条有向链传播**”。

本文提出的 **WhatIf 原生有向无监督因果世界模型** 完全摒弃任何人工物理方程与图结构真值标注（**0 接触标签、0 有向边标签**），其核心机制可概括为一句话：

> **先从事实轨迹闭环反推出跨动作共享的物理情境，再将每个候选动作与零动作参考分支同步送入一个可微、精确零泄漏的原生有向动态因果图；由于网络必须用极稀疏的有向通道精准预测“换动作引发的相对运动差”，反向动力学梯度会自发沿着真实的物理因果流向 $i \to j$ 打开有向边，并在牛顿第三定律对称物理下自动塌缩为双向对称边。**

```mermaid
flowchart LR
    F["事实轨迹 tau^F = (X_{0:T}^F, A^F)"] --> A1["1. 闭环有向神经反推\n源/汇时序注意力 + 事实重演校正"]
    A1 --> Xi["共享潜物理情境\nxi = (M, U, G^fact)"]
    Xi --> R["2. 并行分支展开\n候选动作 A^(1..B) + 零动作参考 A^(0)"]
    R --> G["3. 原生有向动态因果图生成器\n因果序势能 psi + 动作前沿 q + 稀疏 STE 门控"]
    G --> P["4. 低秩双线性算子 + 耦合差分传播\n基准流 + 状态差流 + 拓扑切换流"]
    P --> E["5. 分歧门控外生残差保持\n锚定未受波及物体的事实外生噪声"]
    E --> D["6. 共享情景载荷耦合混合分布头\n闭式配对动作差分布 & 个体伤害概率"]
    D --> L["无监督联合训练（0 图标签）\n反事实动作差 + 往返不变性 + 有向简约正则"]
```

---

## 二、统一符号与张量维度总览

为支持任意可变物体数量 $N$ 与任意连续状态维度 $d_x$（如 9D 多引擎刚体或 4D 连续长程场力粒子），所有计算均以统一矩阵/张量形式定义：

| 符号 | 维度 / 定义 | 物理与模型含义 |
| :--- | :--- | :--- |
| $N, \mathbf{v}, \mathbf{E}$ | $\mathbf{v}\in\{0,1\}^N,\; \mathbf{E}=(\mathbf{v}\mathbf{v}^\top)\odot(\mathbf{1}\mathbf{1}^\top-\mathbf{I}_N)\in\{0,1\}^{N\times N}$ | 物体数、有效节点掩码、去自环有效有向边掩码（$\odot$ 为逐元素乘积） |
| $\mathbf{O}, \widetilde{\mathbf{E}}$ | $\mathbf{O}\in\{0,1\}^{N\times N},\; \widetilde{\mathbf{E}}=\mathbf{E}\odot\mathbf{O}$ | 干预删边掩码（默认全 1；单向切边 $\mathrm{do}(\text{cut } i\to j)$ 仅置 $O_{ij}=0$ 而保持 $O_{ji}=1$） |
| $\mathbf{X}_t, \mathbf{V}_t, \mathbf{C}$ | $\mathbf{X}_t,\mathbf{V}_t\in\mathbb{R}^{N\times d_x},\; \mathbf{C}\in\mathbb{R}^{N\times d_c}$ | 第 $t$ 窗状态、速度（前 $d_p$ 维为空间位置）与时不变通用节点属性 |
| $\mathbf{A}^{(k)}, \mathbf{b}^{(k)}$ | $k\in\{0,1,\dots,B\},\; \mathbf{A}^{(0)}=\mathbf{0},\; b_i^{(k)}=\mathbb{I}[\lVert\mathbf{A}_i^{(k)}\rVert_1>0]$ | 第 $k$ 个分支动作（$k=0$ 为零动作参考分支）与受控执行器掩码 |
| $\boldsymbol{\xi}=(\mathbf{M},\mathbf{U},\mathbf{G}^{\mathrm{fact}})$ | $\mathbf{M}\in\mathbb{R}^{N\times d_m},\; \mathbf{U}\in\mathbb{R}^{N\times d_u},\; \mathbf{G}^{\mathrm{fact}}\in\mathbb{R}^{N\times N}$ | 跨动作共享的反推情境：节点物理机理、外生潜变量与原生非对称事实图对数几率 |
| $\mathbf{Z}_t^{(k)}$ | $\mathbf{Z}_t^{(k)}\in\mathbb{R}^{N\times F\times d_z}$（$F=3$） | 节点的多因子语义隐态张量 |
| $\operatorname{symlog}(\cdot)$ | $\operatorname{symlog}(\mathbf{y})=\operatorname{sign}(\mathbf{y})\odot\log(1+\lvert\mathbf{y}\rvert)$ | 跨量纲平滑对数压缩，无需任务特化归一化 |
| $\mathcal{B}_R(\boldsymbol{\Theta};\mathbf{y})$ | $\mathcal{B}_R((\mathbf{U}_{\mathrm{op}},\mathbf{V}_{\mathrm{op}});\mathbf{y})=\tanh(\mathbf{U}_{\mathrm{op}})\tanh(\mathbf{V}_{\mathrm{op}})^\top\mathbf{y}$ | 秩为 $R=4$ 的条件低秩双线性算子（$\mathbf{U}_{\mathrm{op}}\in\mathbb{R}^{d_{\mathrm{out}}\times R},\,\mathbf{V}_{\mathrm{op}}\in\mathbb{R}^{d_{\mathrm{in}}\times R}$） |

---

## 三、核心向量化公式与审稿人级解析

### 3.1 闭环有向神经反推（Closed-Loop Directed Neural Abduction）

反推模块的目标是从单段事实轨迹 $\boldsymbol{\tau}^F=(\mathbf{X}_{0:T}^F,\mathbf{A}^F)$ 联合推断共享物理情境 $\boldsymbol{\xi}=(\mathbf{M},\mathbf{U},\mathbf{G}^{\mathrm{fact}})$，并**全程杜绝 $\frac{1}{2}(\mathbf{G}+\mathbf{G}^\top)$ 对称化**，以完整保留事实交互中的时序领先–滞后因果方向线索。

#### (1) 步级有向先验交互与一步预测新息

在每个事实时间窗 $t\in\{1,\dots,T\}$，由有限差分速度 $\mathbf{V}_t^F=(\mathbf{X}_t^F-\mathbf{X}_{t-1}^F)/\Delta t_t$、加速度与动作编码出步级节点特征 $\mathbf{H}_t^{\mathrm{loc}}\in\mathbb{R}^{N\times d_h}$，进而预测非对称步级先验对数几率 $\mathbf{L}_t^{\mathrm{prior}}\in\mathbb{R}^{N\times N}$ 并计算一步预测新息（innovation）：

$$
\mathbf{P}_t^{\mathrm{prior}} = \sigma(\mathbf{L}_t^{\mathrm{prior}}) \odot \mathbf{E}, \qquad \overline{\mathbf{M}}_t = \mathbf{D}_{\mathrm{in},t}^{-1}\,(\mathbf{P}_t^{\mathrm{prior}})^\top \mathbf{H}_t^{\mathrm{loc}}, \qquad \boldsymbol{\nu}_t = \mathbf{X}_t^F - \mathbf{X}_{t-1}^F - f_{\mathrm{dyn}}\!\left(\mathbf{H}_t^{\mathrm{loc}},\, \overline{\mathbf{M}}_t,\, \operatorname{symlog}(\mathbf{V}_t^F)\right)
$$

其中 $\mathbf{D}_{\mathrm{in},t}=\operatorname{diag}(\max(\mathbf{1},\,(\mathbf{P}_t^{\mathrm{prior}})^\top\mathbf{1}))$ 为入度归一化对角阵。

- **公式作用**：用轻量邻域动力学预测下一帧位移，其残差 $\boldsymbol{\nu}_t$ 捕获了“仅凭可见几何无法解释的隐藏物理信号”（例如异常沉重的质量、突发摩擦阻力或隐藏弹簧力），为后续物理机理辨识提供直接证据。

#### (2) 源/汇解耦时序注意力池化与显式出/入度刻画

将步级编码 $\mathbf{H}_t^{\mathrm{enc}}=f_{\mathrm{enc}}(\mathbf{H}_t^{\mathrm{loc}},\mathbf{V}_t^F,\hat{\Delta}\mathbf{X}_t,\boldsymbol{\nu}_t)$ 送入 GRU 得到节点历史表征 $\mathbf{H}^{\mathrm{hist}}\in\mathbb{R}^{N\times d_h}$。为区分“先动施力的原因节点”与“后动响应的结果节点”，模型学习两套独立的时序注意力权重——**源节点发射权重 $\mathbf{w}_t^{\mathrm{src}}\in[0,1]^N$** 与 **汇节点接收权重 $\mathbf{w}_t^{\mathrm{dst}}\in[0,1]^N$**（沿时间维 $\sum_t w_{t,i}=1$），聚合原生非对称初始图 $\mathbf{G}^{(0)}$ 并显式提取归一化出度与入度：

$$
\mathbf{G}^{(0)} = \sum_{t=1}^{T} \mathbf{L}_t^{\mathrm{prior}} \odot \tfrac{1}{2}\!\left(\mathbf{w}_t^{\mathrm{src}}\mathbf{1}^\top + \mathbf{1}(\mathbf{w}_t^{\mathrm{dst}})^\top\right), \qquad \mathbf{d}^{\mathrm{dir}}(\mathbf{G}) = \left[\, \frac{(\sigma(\mathbf{G})\odot\mathbf{E})\,\mathbf{1}}{\max(\mathbf{1},\,\mathbf{E}\mathbf{1})},\;\; \frac{(\sigma(\mathbf{G})\odot\mathbf{E})^\top\mathbf{1}}{\max(\mathbf{1},\,\mathbf{E}^\top\mathbf{1})} \,\right] \in \mathbb{R}^{N\times 2}
$$

- **公式作用**：打破传统时序平均与对称池化的方向盲区。矩阵 $\mathbf{w}_t^{\mathrm{src}}\mathbf{1}^\top + \mathbf{1}(\mathbf{w}_t^{\mathrm{dst}})^\top$ 在 $i$ 发射时刻与 $j$ 接收时刻重点聚焦有向对 $(i\to j)$；而 $\mathbf{d}^{\mathrm{dir}}(\mathbf{G})$ 将每个节点作为**因果驱动者（高出度）**与**因果受影响者（高入度）**的结构角色显式送入潜变量后验网络。

#### (3) 正反向竞争图修订与物理机理原型混合

由 $\mathbf{H}^{\mathrm{hist}}$ 与 $\mathbf{d}^{\mathrm{dir}}(\mathbf{G}^{(0)})$ 预测初版后验参数 $\boldsymbol{\Theta}_{\mathrm{post}}^{(0)}=[\boldsymbol{\alpha}^{(0)},\boldsymbol{\mu}_U^{(0)},\log\boldsymbol{\sigma}_U^{(0)}]$，节点物理机理表示为 $K=16$ 个跨任务共享原型 $\mathbf{B}_{\mathrm{mech}}\in\mathbb{R}^{K\times d_m}$ 的凸组合 $\mathbf{M}^{(0)}=\operatorname{softmax}(\boldsymbol{\alpha}^{(0)})\,\mathbf{B}_{\mathrm{mech}}$。随后，图修订网络**同时读取正向 $\mathbf{G}^{(0)}$ 与反向 $(\mathbf{G}^{(0)})^\top$** 执行竞争校正，再结合修订前后的出/入度精修开环后验：

$$
\mathbf{G}^{(1)} = \mathbf{G}^{(0)} + f_{\mathrm{rev}}\!\left(\mathbf{H}^{\mathrm{hist}},\, \mathbf{M}^{(0)},\, \boldsymbol{\mu}_U^{(0)},\, \bar{\boldsymbol{\nu}},\, \mathbf{G}^{(0)},\, (\mathbf{G}^{(0)})^\top\right), \qquad \boldsymbol{\Theta}_{\mathrm{post}}^{(1)} = \boldsymbol{\Theta}_{\mathrm{post}}^{(0)} + f_{\mathrm{ref}}\!\left(\mathbf{H}^{\mathrm{hist}},\, \mathbf{d}^{\mathrm{dir}}(\mathbf{G}^{(0)}),\, \mathbf{d}^{\mathrm{dir}}(\mathbf{G}^{(1)})\right)
$$

其中 $\bar{\boldsymbol{\nu}}=\sum_t \mathbf{w}_t^{\mathrm{dst}}\odot\boldsymbol{\nu}_t$ 为接收时刻加权新息。

- **公式作用**：让 $(i\to j)$ 与 $(j\to i)$ 在共享节点机理与新息证据下显式竞争——若只有 $j$ 出现异常加速度新息而 $i$ 按动作平稳运动，修订头即可抑制虚假反向边 $j\to i$。

#### (4) 闭环事实重演与有界残差校正

以开环情境 $\boldsymbol{\xi}^{(1)}=(\mathbf{M}^{(1)},\boldsymbol{\mu}_U^{(1)},\mathbf{G}^{(1)})$ 驱动前向世界模型 $\Phi_\theta$ 重演事实动作 $\mathbf{A}^F$（截断重演梯度），得到重演轨迹 $\widehat{\mathbf{X}}_{1:T}^{F,(0)}=\Phi_\theta(\mathbf{X}_0^F,\mathbf{C},\boldsymbol{\xi}^{(1)},\mathbf{A}^F)$ 与位置/速度重演残差 $(\boldsymbol{\varepsilon}_x,\boldsymbol{\varepsilon}_v)$，经闭环 GRU+注意力聚合为 $\mathbf{H}^{\mathrm{cl}}\in\mathbb{R}^{N\times d_h}$ 后执行有界校正：

$$
\boldsymbol{\Theta}_{\mathrm{post}}^* = \boldsymbol{\Theta}_{\mathrm{post}}^{(1)} + 1.5\tanh\!\left(f_{\mathrm{cl}}(\mathbf{H}^{\mathrm{cl}}, \mathbf{M}^{(1)}, \boldsymbol{\mu}_U^{(1)}, \mathbf{C})\right), \qquad \mathbf{G}^{\mathrm{fact}} = \mathbf{G}^{(1)} + f_{\mathrm{cl},G}\!\left(\mathbf{H}^{\mathrm{cl}}, \mathbf{M}, \boldsymbol{\mu}_U, \mathbf{G}^{(1)}, (\mathbf{G}^{(1)})^\top\right)
$$

$$
\boldsymbol{\pi} = \operatorname{softmax}(\boldsymbol{\alpha}^*), \qquad \mathbf{M} = \boldsymbol{\pi}\,\mathbf{B}_{\mathrm{mech}}, \qquad \mathbf{U} = \boldsymbol{\mu}_U^* + \boldsymbol{\sigma}_U^* \odot \boldsymbol{\epsilon} \quad (\text{训练期 }\boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I}),\;\text{推理期 }\boldsymbol{\epsilon}=\mathbf{0})
$$

- **公式作用**：将反推编码器从“开环猜测”升级为“闭环自洽求解器”——通过检查前向模型实际重演事实轨迹时的偏差来修正潜物理与初始有向图，确保 $(\mathbf{M},\mathbf{U},\mathbf{G}^{\mathrm{fact}})$ 与下游前向算子严格对齐。

---

### 3.2 局部自演化与动作条件原生有向动态因果图生成器

在得到共享初始上下文 $\mathbf{H}_{\mathrm{ctx}}=\operatorname{ContextGAT}(\mathbf{X}_0,\mathbf{C},\mathbf{v},\widetilde{\mathbf{E}})$ 与多因子初始隐态 $\mathbf{Z}_0^{(k)}\in\mathbb{R}^{N\times F\times d_z}$ 后，模型对所有候选分支 $k=1,\dots,B$ 与零动作参考分支 $k=0$ 执行**完全同步的时间窗滚动**。

#### (5) 局部动作注入与低秩双线性自演化

在每个时间窗 $t$ 开始时，动作严格经受控掩码 $\mathbf{b}^{(k)}$ 局部注入对应执行器隐态 $\mathbf{Z}_t^{(k)}$，随后用指数速度保持率 $\boldsymbol{\kappa}_t=\sigma(f_{\mathrm{ret}}(\cdot))^{\Delta t_t}$ 与三组低秩双线性算子生成无交互提议速度与位姿：

$$
\tilde{\mathbf{V}}_t^{(k),(0)} = \boldsymbol{\kappa}_t \odot \mathbf{V}_{t-1}^{(k)} + \Delta t_t \Big(\mathbf{a}_{\mathrm{bias}} + \gamma_a\,\mathbf{b}^{(k)}\odot\mathcal{B}_R(\boldsymbol{\Theta}_a;\mathbf{A}^{(k)}) + \gamma_x\,\mathcal{B}_R(\boldsymbol{\Theta}_x;\Delta\mathbf{X}_{0,t}^{(k)}) + \gamma_v\,\mathcal{B}_R(\boldsymbol{\Theta}_v;\mathbf{V}_{t-1}^{(k)})\Big), \qquad \tilde{\mathbf{X}}_t^{(k),(0)} = \mathbf{X}_{t-1}^{(k)} + \Delta t_t\,\tilde{\mathbf{V}}_t^{(k),(0)}
$$

其中 $\Delta\mathbf{X}_{0,t}^{(k)}=\mathbf{X}_{t-1}^{(k)}-\mathbf{X}_0^{(k)}$，$\gamma_a,\gamma_x,\gamma_v$ 为可学习尺度。

- **公式作用**：无需硬编码牛顿运动方程或线性控制器，却通过条件低秩算子 $\mathbf{U}_{\mathrm{op}}\mathbf{V}_{\mathrm{op}}^\top \mathbf{y}$ 提供任意状态空间 $\mathbb{R}^{d_x}$ 下的二阶线性/双线性动力学归纳偏置（如各向异性阻尼、质量缩放加速度或外力响应），同时从源头保证非受控节点的初始提议跨分支完全一致。

#### (6) 可学习标量因果排序势能 $\boldsymbol{\psi}$ 与原生有向边生成

在每个时间窗内执行 $L=3$ 跳（hop）“重构有向图 → 传播交互”迭代（下式为简洁省略分支上标 $k$）。第 $l$ 跳前，节点查询网络结合当前提议状态 $(\tilde{\mathbf{X}}_t^{(l-1)},\tilde{\mathbf{V}}_t^{(l-1)})$、因子隐态、潜物理与上下文计算查询矩阵 $\mathbf{Q}_t^{(l)}\in\mathbb{R}^{N\times d_h}$，并由轻量势能网络预测每个节点的**标量因果序势能 $\boldsymbol{\psi}_t^{(l)}\in\mathbb{R}^N$**：

$$
\boldsymbol{\psi}_t^{(l)} = f_\psi\!\left(\mathbf{Q}_t^{(l)},\, \mathbf{b},\, \mathbf{q}_t^{(l-1)}\right) \in \mathbb{R}^N, \qquad \mathbf{L}_t^{\mathrm{dir},(l)} = f_{\mathrm{edge}}\!\left(\mathbf{R}_t^{(l)}\right) + \beta_\psi \tanh\!\left(\tfrac{1}{2}\big(\boldsymbol{\psi}_t^{(l)}\mathbf{1}^\top - \mathbf{1}(\boldsymbol{\psi}_t^{(l)})^\top\big)\right), \qquad \mathbf{P}_t^{\mathrm{dir},(l)} = \sigma\!\left(\mathbf{L}_t^{\mathrm{dir},(l)}\right)
$$

其中有序对关系特征张量 $\mathbf{R}_{ij,t}^{(l)}$ 拼接了有序查询对 $(\mathbf{Q}_i,\mathbf{Q}_j)$、有符号相对位置 $\Delta\mathbf{x}_{ij}=\tilde{\mathbf{x}}_j-\tilde{\mathbf{x}}_i$、相对速度 $\Delta\mathbf{v}_{ij}=\tilde{\mathbf{v}}_j-\tilde{\mathbf{v}}_i$ 及欧氏内积 $\operatorname{symlog}(\langle\Delta\mathbf{x}_{ij},\Delta\mathbf{v}_{ij}\rangle)$、有序属性与潜物理、正反向事实先验 $(\tanh(G_{ij}^{\mathrm{fact}}/3),\tanh(G_{ji}^{\mathrm{fact}}/3))$ 以及因果前沿特征 $(q_i,q_j,q_i-q_j)$。

- **公式作用**：反对称势能差矩阵 $\boldsymbol{\psi}\mathbf{1}^\top-\mathbf{1}\boldsymbol{\psi}^\top$ 为有向图提供了**可微、柔和的拓扑序偏置**（例如表达“执行器 $\to$ 被推物体 $\to$ 级联物体”或“下层支撑 $\to$ 上层倒塌”）。关键在于它**不是硬性 DAG 约束**：当真实物理满足牛顿第三定律双向互易（如弹性对撞或对称弹簧）时，网络可自由学到 $\psi_i\approx\psi_j$ 从而无损退化为对称双向耦合，实现**自适应对称涌现与零对称税**。

#### (7) 退火直通稀疏门控、有向因子边权与动作种子因果前沿

在每跳中，门控头并行输出有向边概率 $\mathbf{P}_t^{\mathrm{dir},(l)}$、传导率 $\mathbf{D}_t^{(l)}=\sigma(\mathbf{C}_l+1.5)$、边强度 $\mathbf{S}_t^{(l)}=\operatorname{softplus}(\tilde{\mathbf{S}}_l)$、持久率 $\boldsymbol{\rho}_t^{(l)}$ 以及 $F\times F$ 因子路由矩阵 $\boldsymbol{\Gamma}_t^{(l)}=\sigma(\mathbf{O}_l)\odot\tanh(\mathbf{V}_l)$。采用阈值 $\tau=0.08$ 的精确零截断直通门控 $\mathcal{G}_{\tau,\alpha_{\mathrm{soft}}}$ 构造有效有向对象–因子边权张量，并严格沿活跃有向边更新**动作种子因果前沿 $\mathbf{q}_t^{(l)}\in[0,1]^N$**：

$$
\mathcal{G}_{\tau,\alpha_{\mathrm{soft}}}(p) = \alpha_{\mathrm{soft}}\,p + (1-\alpha_{\mathrm{soft}})\Big(p\,\mathbb{I}[p\ge\tau] + 0.5\,(p-\operatorname{sg}(p))\,\mathbb{I}[p<\tau]\Big)
$$

$$
\mathbf{W}_{ij,t}^{(l)} = \widetilde{E}_{ij}\,\mathcal{G}_{\tau,\alpha_{\mathrm{soft}}}\!\left(P_{ij,t}^{\mathrm{dir},(l)}\right)\,D_{ij,t}^{(l)}\,\big(1+\tanh(S_{ij,t}^{(l)})\big)\,\boldsymbol{\Gamma}_{ij,t}^{(l)} \in \mathbb{R}^{F\times F}
$$

$$
q_{j,t}^{(l)} = \max\!\left(q_{j,t}^{(l-1)},\;\; \max_{i\in\mathcal{V}}\!\Big(\widetilde{E}_{ij}\,P_{ij,t}^{\mathrm{dir},(l)}\,D_{ij,t}^{(l)}\,q_{i,t}^{(l-1)}\Big)\right), \qquad \mathbf{q}_0^{(0)} = \tilde{\mathbf{b}}^{(k)}
$$

窗口结束时取各跳最大值聚合窗口有向对数几率 $\mathbf{L}_t^{\mathrm{dir}}=\max_l\mathbf{L}_t^{\mathrm{dir},(l)}$，维护跨窗**累积有向因果持久图** $\mathbf{C}_t=\max(\mathbf{C}_{t-1}\odot(\boldsymbol{\rho}_t)^{\Delta t_t},\,\widetilde{\mathbf{E}}\odot\sigma(\mathbf{L}_t^{\mathrm{dir}})\odot\mathbf{D}_t)$；在需要与无向接触基准评测对齐时，经精确概率 **Noisy-OR 投影**输出无向接触概率（不强迫反向边开启）：

$$
\mathbf{P}_t^{\mathrm{sym}} = \mathbf{1} - \big(\mathbf{1} - \sigma(\mathbf{L}_t^{\mathrm{dir}})\big) \odot \big(\mathbf{1} - \sigma(\mathbf{L}_t^{\mathrm{dir}})^\top\big)
$$

- **公式作用**：(i) $\mathcal{G}_{\tau,\alpha_{\mathrm{soft}}}$ 在训练初期以软门控 $\alpha_{\mathrm{soft}}\to 0$ 平滑引导梯度，退火后低于阈值 $\tau$ 的边精确归零，从结构上阻断无关物体串扰；(ii) 动作前沿 $\mathbf{q}$ 显式追踪“干预效应已经传播到哪些节点”，既为下游边判断提供方向线索，又保证当 $\widetilde{\mathbf{E}}=\mathbf{0}$ 时非受控节点前沿严格保持为 0。

---

### 3.3 有向因果图上的耦合差分传播与分歧门控外生保持

#### (8) 基准交互流 + 状态差流 + 拓扑切换流三项分解

这是本文专门针对“**换动作后，哪一部分效果变了**”的核心动力学传播设计。对每个候选动作分支 $k\ge 1$，实时计算相对零动作参考分支 $k=0$ 的隐态差 $\delta\mathbf{Z}^{(k)}=\mathbf{Z}^{(k)}-\mathbf{Z}^{(0)}$、位姿差 $\delta\mathbf{X}^{(k)}=\tilde{\mathbf{X}}^{(k)}-\tilde{\mathbf{X}}^{(0)}$、速度差 $\delta\mathbf{V}^{(k)}=\tilde{\mathbf{V}}^{(k)}-\tilde{\mathbf{V}}^{(0)}$ 以及**有向边权改变量** $\delta\mathbf{W}^{(k)}=(\mathbf{W}^{(k)}-\mathbf{W}^{(0)})\odot\mathbf{O}$。定义源节点平滑分歧门控：

$$
s_i^{(k)} = \|\delta\mathbf{X}_i^{(k)}\|_2 + \|\delta\mathbf{V}_i^{(k)}\|_2 + 0.2\,\|\delta\mathbf{Z}_i^{(k)}\|_F, \qquad \eta_i^{(k)} = \frac{s_i^{(k)}}{0.1 + s_i^{(k)}} \in [0, 1)
$$

节点 $j$ 在第 $l$ 跳接收到的总因子消息 $\widetilde{\mathbf{M}}_{j}^{(k),(l)}\in\mathbb{R}^{F\times d_z}$ 与边速度增量 $\Delta\mathbf{V}_{j,\mathrm{edge}}^{(k),(l)}\in\mathbb{R}^{d_x}$ 严格分解为三项：

$$
\widetilde{\mathbf{M}}_{j}^{(k),(l)} = \underbrace{\sum_{i\in\mathcal{V}} \mathbf{W}_{ij}^{(k)}\,\mathbf{M}_{ij}^{\mathrm{fac}}}_{\text{① 基准有向交互流}} \;+\; \underbrace{\sum_{i\in\mathcal{V}} \big(\mathbf{W}_{ij}^{(k)}\,\eta_i^{(k)}\big)\,\delta\mathbf{M}_{ij}^{(k)}}_{\text{② 沿既有有向边传播的运动差流}} \;+\; \underbrace{\sum_{i\in\mathcal{V}} \delta\mathbf{W}_{ij}^{(k)}\,\mathbf{M}_{ij}^{\mathrm{sw}}}_{\text{③ 新建/切断有向边引发的拓扑切换流}}
$$

$$
\Delta\mathbf{V}_{j,\mathrm{edge}}^{(k),(l)} = \sum_{i\in\mathcal{V}} \bar{W}_{ij}^{(k)}\,\mathbf{v}_{ij}^{\mathrm{op}} \;+\; \sum_{i\in\mathcal{V}} \big(\bar{W}_{ij}^{(k)}\,\eta_i^{(k)}\big)\,\delta\mathbf{v}_{ij}^{\mathrm{op},(k)} \;+\; \sum_{i\in\mathcal{V}} \delta\bar{W}_{ij}^{(k)}\,\mathbf{v}_{ij}^{\mathrm{sw,op}}
$$

其中 $\bar{W}_{ij}=\frac{1}{F^2}\sum_{f,g} W_{ijfg}$，每项边速度消息均由低秩双线性边算子给出（例如 $\mathbf{v}_{ij}^{\mathrm{op}} = \mathbf{b}_{ij}^v + \gamma_{ex}\mathcal{B}_R(\boldsymbol{\Theta}_{ex};\Delta\mathbf{x}_{ij}) + \gamma_{ev}\mathcal{B}_R(\boldsymbol{\Theta}_{ev};\Delta\mathbf{v}_{ij})$，而 $\delta\mathbf{v}_{ij}^{\mathrm{op}}$ 作用于相对位移差 $\delta\Delta\mathbf{x}_{ij}$ 与源速度差 $\delta\mathbf{v}_i$）。因子状态经残差 GRU + Pre-LN FFN 更新，速度叠加**零归位响应项** $\Delta\mathbf{V}_{\mathrm{resp}} = f_{\mathrm{resp}}(\mathbf{Z},\widetilde{\mathbf{M}}) - f_{\mathrm{resp}}(\mathbf{Z},\mathbf{0})$ 后推进提议状态：$\tilde{\mathbf{V}}_t^{(l)} = \tilde{\mathbf{V}}_t^{(l-1)} + \frac{1}{L}(\Delta\mathbf{V}_{\mathrm{edge}}^{(l)} + \Delta\mathbf{V}_{\mathrm{resp}}^{(l)})$，$\tilde{\mathbf{X}}_t^{(l)} = \mathbf{X}_{t-1} + \Delta t_t\,\tilde{\mathbf{V}}_t^{(l)}$。

- **公式作用**：
  1. **显式归因换动作差异**：项②专门学习“源节点动了多少，沿当前有向边向目标传递多少运动差”，项③专门学习“换动作新建或断开了一条边 $\delta\mathbf{W}_{ij}\neq 0$ 会造成多大额外冲击”；
  2. **结构保证精确零泄漏因果局部性**：若节点 $j$ 在联合有向图上不可达任何受控节点，则所有活跃入边满足 $\eta_i=0$ 且 $\delta\mathbf{W}_{ij}=\mathbf{0}$，叠加零归位响应头，其跨动作预测差**严格恒等于 $0.000\times 10^0$**。

#### (9) 分歧门控外生残差保持

当反事实查询与事实轨迹共享同一初始状态（同起点回溯设定，$m_{\mathrm{same}}=1$）时，将事实轨迹按时间窗线性插值得到事实参考速率 $\mathbf{V}_t^F$，并定义零动作参考分支下的外生残差 $\mathbf{e}_t^{\mathrm{exo}}=\mathbf{V}_t^F-\operatorname{sg}(\tilde{\mathbf{V}}_t^{(0),(L)})$。依据每个节点相对参考分支的综合分歧度 $d_j^{\mathrm{div}}=\|\delta\mathbf{X}_j\|_2+0.5\|\delta\mathbf{V}_j\|_2+0.5\|\delta\mathbf{W}_{\cdot j}\|_1+2\|\mathbf{R}_j\|_2+3h_j^{\mathrm{omit}}$ 自适应保留外生扰动：

$$
\mathbf{V}_t^{(k)} = \tilde{\mathbf{V}}_t^{(k),(L)} + \sigma\!\left(f_{\mathrm{exo}}(\mathbf{d}^{\mathrm{div}}, \mathbf{M}, \mathbf{U})\right) \odot \exp\!\left(-\operatorname{softplus}(\omega_{\mathrm{exo}})\,\mathbf{d}^{\mathrm{div}}\right) \odot \mathbf{m}_{\mathrm{gate}} \odot \mathbf{e}_t^{\mathrm{exo}}, \qquad \mathbf{X}_t^{(k)} = \mathbf{X}_{t-1}^{(k)} + \Delta t_t\,\mathbf{V}_t^{(k)}
$$

其中 $\mathbf{m}_{\mathrm{gate}}=m_{\mathrm{same}}\cdot\mathbb{I}[k\neq 0]\cdot(1-\mathbf{h}^{\mathrm{omit}})$。

- **公式作用**：对于未被替代动作波及的物体（$d_j^{\mathrm{div}}=0$），平滑锚定事实中观测到的不可观测外生扰动（如微弱环境滑移或背景惯性）；一旦该物体因动作或有向拓扑变化发生分歧（$d_j^{\mathrm{div}}>0$），指数门控平滑释放外生锚定，交由反事实有向动力学接管。

---

### 3.4 共享情景载荷耦合混合分布与测试时 Pearl MAP 反推

#### (10) 闭式共享载荷耦合混合分布

分布头基于全分支共享的汇总表征预测 $C=4$ 个情景体制权重 $\mathbf{w}=\operatorname{softmax}(f_{\mathrm{reg}}(\bar{\mathbf{R}}))\in\Delta^{C-1}$，以及各分支各体制下（空间位置或奖励）的零均值偏移 $\boldsymbol{\mu}_{k,c}$、独立标准差 $\boldsymbol{\sigma}_{k,c}$ 与**跨分支共享情景载荷 $\boldsymbol{\lambda}_{k,c}$**。令同一体制下各分支共享标准正态隐因子 $z_c\sim\mathcal{N}(0,1)$，则任意候选动作对 $(k,k')$ 的耦合动作差具有闭式高斯混合分布：

$$
p\!\left(\mathbf{y}^{(k)} - \mathbf{y}^{(k')} \mid \boldsymbol{\tau}^F\right) = \sum_{c=1}^{C} w_c\,\mathcal{N}\!\Big(\underbrace{(\hat{\mathbf{y}}^{(k)} - \hat{\mathbf{y}}^{(k')}) + (\boldsymbol{\mu}_{k,c} - \boldsymbol{\mu}_{k',c})}_{\boldsymbol{\mu}^{\Delta}_{k,k',c}},\;\; \underbrace{\boldsymbol{\sigma}_{k,c}^2 + \boldsymbol{\sigma}_{k',c}^2 + (\boldsymbol{\lambda}_{k,c} - \boldsymbol{\lambda}_{k',c})^2}_{(\boldsymbol{\sigma}^{\Delta}_{k,k',c})^2}\Big)
$$

- **公式作用**：单分支边际分布无法刻画跨分支相关性，而共享载荷项 $(\boldsymbol{\lambda}_{k,c}-\boldsymbol{\lambda}_{k',c})^2$ 自动抵消由未知质量/摩擦引起的共模不确定性，既显著降低耦合 CRPS，又可直接解析给出切换动作导致回报变差的个体伤害概率 $\pi_{\mathrm{harm}}(k;k')=\sum_c w_c\,\Phi((-\delta-\mu^\Delta_{k,k',c})/\sigma^\Delta_{k,k',c})$。

#### (11) 测试时冻结权重 Pearl MAP 反推精修（$K_{\mathrm{map}}=5$）

在推理阶段遭遇分布外物理参数或未见物理引擎时，冻结全部神经网络权重 $\theta$，仅以摊销反推输出的 $(\boldsymbol{\alpha}_0,\mathbf{U}_0)$ 为初值，对单场景潜变量执行 $K_{\mathrm{map}}=5$ 步梯度精修（`Adam`, `lr=0.04`, 梯度裁剪 `2.0`）：

$$
(\boldsymbol{\alpha}^*, \mathbf{U}^*) = \arg\min_{\boldsymbol{\alpha},\,\mathbf{U}}\; \frac{1}{\hat{s}_F^2}\Big\|\Phi_\theta\!\left(\mathbf{X}_0^F, \mathbf{C}, \boldsymbol{\xi}(\boldsymbol{\alpha},\mathbf{U}), \mathbf{A}^F\right) - \mathbf{X}_{1:T}^F\Big\|_{2,\mathbf{v}}^2 + \frac{\lambda_\alpha}{2}\|\boldsymbol{\alpha}-\boldsymbol{\alpha}_0\|_2^2 + \frac{\lambda_u}{2}\|\mathbf{U}-\mathbf{U}_0\|_2^2
$$

其中 $\hat{s}_F=\max(0.15,\operatorname{RMS}_{\mathbf{v}}(\mathbf{X}_{1:T}^F-\mathbf{X}_0^F))$，$\lambda_\alpha=0.25,\,\lambda_u=0.35$。

- **公式作用**：无需任何微调数据或反事实标签，仅利用测试时刻观察到的一段事实轨迹进一步校准隐物理后验，显著提升未见刚度与跨物理引擎外推精度。

---

## 四、100% 无监督原生有向因果图训练方法

### 4.1 核心机制：零图标签下，准确的有向因果图是如何涌现的？

在完全不提供任何接触标签与有向边标签的设定下（`use_graph_sup = False`），有向因果图由**三重协同压力**自发塑造：
1. **配对反事实运动差监督（$\mathcal{L}_{\Delta\text{-cf}}$）提供天然干预信号**：模型同时看到同一物理世界在 $B=4$ 种不同动作下的真实演化差异。若真实物理中 $i$ 驱动 $j$，打开有向边 $i\to j$ 能直接降低 $j$ 的反事实运动差误差；反之若错误打开 $j\to i$，则会把目标噪声回灌到源节点 $i$ 导致误差升高。
2. **精确零稀疏门控 + 简约正则（$\mathcal{L}_{\text{unsup-dir}}$）迫使每条边“自证价值”**：每条打开的有向边都需支付稀疏与低熵代价，凡是对预测动作差无实质贡献的冗余边与虚假反向边均在退火后被压至阈值 $\tau=0.08$ 以下并精确截断为零。
3. **往返动作不变性（$\mathcal{L}_{\text{rt}}$）堵死潜变量捷径**：防止模型把动作信息偷偷编码进潜物理 $\mathbf{M}$ 来绕过因果图，强制所有动作诱发的跨物体影响必须忠实经由有向因果图传播。

### 4.2 第一阶段：端到端无监督动力学与有向因果图联合训练

#### (12) 跨物理域归一化总损失函数

在多域混合训练中，不同基准的物理量纲差异极大（如 3D 机械臂毫米级位移 vs 2D 平面推块像素级位移）。我们预先统计各域 $m\in\mathcal{D}$ 训练集上配对终点动作差的均方根尺度 $s_m$（并以几何均值归一化至约 $1.0$），同时采用 Huber 平方鲁棒误差 $\rho_\beta(e)=2\beta\,\operatorname{SmoothL1}_\beta(e,0)$（$\beta_m=\max(2.5, 4.5s_m)$）抑制高速穿模离群值。每步梯度更新对所有训练域求平均：

$$
\mathcal{L}_{\mathrm{total}}^{\mathrm{unsup}}(s) = \frac{1}{|\mathcal{D}|}\sum_{m\in\mathcal{D}} \Big(\mathcal{L}_{\mathrm{dyn}}^{(m)} + \mathcal{L}_{\mathrm{nat}}^{(m)} + \mathcal{L}_{\mathrm{rew}}^{(m)} + \mathcal{L}_{\mathrm{fact}}^{(m)} + \lambda_{\mathrm{rt}}\mathcal{L}_{\mathrm{rt}}^{(m)} + \mathcal{L}_{\mathrm{abduct}}^{(m)} + r(s)\,\mathcal{L}_{\mathrm{unsup\text{-}dir}}^{(m)}\Big)
$$

其中各项向量化定义与作用如下：

- **① 反事实轨迹与配对动作差主导项（$\mathcal{L}_{\mathrm{dyn}}^{(m)}$）**：设所有无序候选动作对集合为 $\mathcal{P}=\{(i,j):1\le i<j\le B\}$，可动体加权掩码 $w_n=2.5\,m_n^{\mathrm{mov}}+0.5\,v_n$，定义轨迹误差 $\mathbf{e}^{(k)}=\widehat{\mathbf{X}}^{(k)}-\mathbf{X}^{(k)}$ 与配对动作差误差 $\delta\mathbf{e}^{(i,j)}=(\widehat{\mathbf{X}}^{(i)}-\widehat{\mathbf{X}}^{(j)})-(\mathbf{X}^{(i)}-\mathbf{X}^{(j)})$：

$$
\mathcal{L}_{\mathrm{dyn}}^{(m)} = \frac{1}{s_m^2}\Big(1.0\,\mathbb{E}_w[\rho_{\beta_m}(\mathbf{e}_{\mathrm{pos}})] + 2.0\,\mathbb{E}_w[\rho_{\beta_m}(\delta\mathbf{e}_{\mathrm{pos}})] + 2.8\,\mathbb{E}_w[\rho_{\beta_m}(\delta\mathbf{e}_{\mathrm{pos},T})]\Big) + \frac{0.05}{s_m}\,\mathbb{E}_w\!\left[|\delta\mathbf{e}_{\mathrm{pos},T}|\right] + 0.60\,\Big(\mathbb{E}_w[\mathbf{e}_{\mathrm{rest}}^2] + 1.2\,\mathbb{E}_w[\delta\mathbf{e}_{\mathrm{rest}}^2]\Big)
$$

  - *作用*：以 **2.0 + 2.8 倍高权重**聚焦“全时域及终点反事实动作差”，逼迫模型精准回答“换动作后物体最终位移变了多少”。辅助细粒度原生子步损失 $\mathcal{L}_{\mathrm{nat}}^{(m)} = s_m^{-2}(0.75\mathcal{L}_{\mathrm{npos}}+1.25\mathcal{L}_{\Delta\mathrm{npos}})+0.35\mathcal{L}_{\mathrm{nrest}}$、奖励预测损失 $\mathcal{L}_{\mathrm{rew}}^{(m)}=0.35\mathcal{L}_r+0.25\mathcal{L}_{r,\mathrm{nat}}$ 与闭环事实重构损失 $\mathcal{L}_{\mathrm{fact}}^{(m)}=0.35 s_m^{-2}\mathbb{E}_w[\rho_{\beta_m}(\mathbf{e}_{\mathrm{pos}}^F)]+0.15\mathbb{E}_w[(\mathbf{e}_{\mathrm{rest}}^F)^2]$ 共同保证时序过程与事实反推的忠实度。

- **② 往返动作不变性损失与反推正则（$\mathcal{L}_{\mathrm{rt}}^{(m)}, \mathcal{L}_{\mathrm{abduct}}^{(m)}$）**：每 2 步随机抽取一个候选分支 $b$，截断预测反事实轨迹 $\widehat{\boldsymbol{\tau}}^{(b)}$ 的梯度并重新送入反推机理编码器，得到重反推机理 $(\boldsymbol{\pi}^{\mathrm{rt}},\mathbf{M}^{\mathrm{rt}})$：

$$
\mathcal{L}_{\mathrm{rt}}^{(m)} = \mathbb{E}_{\mathbf{v}}\!\left[\|\mathbf{M}^{\mathrm{rt}} - \operatorname{sg}(\mathbf{M})\|_2^2\right] + 0.25\,\mathbb{E}_{\mathbf{v}}\!\left[\operatorname{KL}\!\big(\operatorname{sg}(\boldsymbol{\pi})\,\|\,\boldsymbol{\pi}^{\mathrm{rt}}\big)\right]
$$

$$
\mathcal{L}_{\mathrm{abduct}}^{(m)} = 0.04\,\mathbb{E}_{\mathbf{v}}\!\left[\|\boldsymbol{\nu}\|_2^2\right] + 0.002\,\mathbb{E}_{\mathbf{v}}\!\left[\operatorname{KL}\!\big(q(\mathbf{U})\,\|\,\mathcal{N}(\mathbf{0},\mathbf{I})\big)\right] - 0.004\,\mathcal{H}(\bar{\boldsymbol{\pi}})
$$

  - *作用*：$\mathcal{L}_{\mathrm{rt}}$（$\lambda_{\mathrm{rt}}=0.08$）确保“同一物理世界换了动作后反推出来的物体物理属性不变”，彻底解耦物理机理与动作；$\mathcal{L}_{\mathrm{abduct}}$ 防止外生潜变量后验坍塌或机理原型坍缩为单一模式。

- **③ 100% 无监督有向图简约正则（$\mathcal{L}_{\mathrm{unsup\text{-}dir}}^{(m)}$，完全零图标签！）**：令原生有向边概率矩阵为 $\mathbf{P}^{\mathrm{dir}}=\sigma(\mathbf{L}^{\mathrm{dir}})\in(0,1)^{B\times T\times N\times N}$、事实图概率矩阵为 $\mathbf{P}^{\mathrm{fact}}=\sigma(\mathbf{G}^{\mathrm{fact}})\in(0,1)^{N\times N}$，配以预热后 400 步线性爬坡系数 $r(s)=\operatorname{clip}((s-s_{\mathrm{warm}})/400,\,0,\,1)$：

$$
\mathcal{L}_{\mathrm{unsup\text{-}dir}}^{(m)} = \lambda_{\mathrm{sp}}\Big(\underbrace{\mathbb{E}_{\mathbf{E}}[\mathbf{P}^{\mathrm{dir}}] + 0.5\,\mathbb{E}_{\mathbf{E}}[\mathbf{P}^{\mathrm{fact}}]}_{\text{有向稀疏性}} + \underbrace{0.15\,\mathbb{E}_{\mathbf{E}}\!\big[\mathcal{H}_b(\mathbf{P}^{\mathrm{dir}})\big]}_{\text{二值锐化低熵}} + \underbrace{0.20\,\mathbb{E}_{\mathbf{E}}\!\big[(\mathbf{P}_{t}^{\mathrm{dir}} - \mathbf{P}_{t-1}^{\mathrm{dir}})^2\big]}_{\text{时序拓扑平滑}}\Big) + \lambda_{\mathrm{asym}}\underbrace{\Big(\mathbb{E}_{\mathbf{E}}\!\big[\mathbf{P}^{\mathrm{dir}}\odot(\mathbf{P}^{\mathrm{dir}})^\top\big] + 0.5\,\mathbb{E}_{\mathbf{E}}\!\big[\mathbf{P}^{\mathrm{fact}}\odot(\mathbf{P}^{\mathrm{fact}})^\top\big]\Big)}_{\text{可选软 2-环反互易（实证可设 }\lambda_{\mathrm{asym}}=0\text{）}}
$$

  其中 $\mathcal{H}_b(p)=-p\log p-(1-p)\log(1-p)$ 为二元熵。
  - *关键实践发现*：在 9 域无监督设置（`dnop_shared9_unsup`）中采用 $\lambda_{\mathrm{sp}}=0.07,\lambda_{\mathrm{asym}}=0.020$；同时我们在 4D 跨物理范式 3 种子消融与 9 域自由版（`dnop_shared9_free`）中系统证实：**即便完全设 $\lambda_{\mathrm{asym}}=0$，原生有向架构自身即可涌现 `82%–100%` 准确方向性，并在多体互推与对称场中避免过度压制真实双向反作用 2-环。**

### 4.3 第二阶段：冻结主干的耦合概率分布校准

第一阶段收敛并选出验证最优模型后，**冻结全部反推、有向图与动力学参数**，仅解冻分布头（`position_dist`, `reward_dist`, `regime`）训练 `1,200` 步，联合最小化单分支边际负对数似然与配对动作差耦合负对数似然：

$$
\mathcal{L}_{\mathrm{cal}} = \mathbb{E}\Big[\mathcal{L}_{\mathrm{NLL}}^{\mathrm{marg}}(\mathbf{X}_{\mathrm{pos}}) + \mathcal{L}_{\mathrm{NLL}}^{\mathrm{pair}}(\mathbf{X}_{\mathrm{pos}}^{(i)}-\mathbf{X}_{\mathrm{pos}}^{(j)})\Big] + 0.5\,\mathbb{E}\Big[\mathcal{L}_{\mathrm{NLL}}^{\mathrm{marg}}(r) + \mathcal{L}_{\mathrm{NLL}}^{\mathrm{pair}}(r^{(i)}-r^{(j)})\Big]
$$

- **作用**：两阶段解耦避免概率方差梯度干扰稀疏有向图与均值动力学收敛，同时让共享情景载荷 $\boldsymbol{\lambda}_{k,c}$ 专注拟合真实的跨分支相关性（实测 9 域 OOD 预测相关性 $\hat{\rho}=0.633$ 紧密匹配真实值 $\rho=0.645$）。

### 4.4 训练算法流程与关键超参数配置

| 训练要素 | 9 域 / 7 域 100% 无监督（`dnop_shared9/7_unsup`） | 4D 连续场力无监督（`DirectedSpringCF / SpringChargeCF`） | 设计目的 |
| :--- | :--- | :--- | :--- |
| **优化器与学习率** | `AdamW`（`lr=8e-4`, `wd=0.015`, 150 步线性预热 + 余弦衰减至 `0.1×`） | `AdamW`（`lr=1e-3`, `wd=0.01`, 余弦衰减至 `1e-4`） | 稳定多域异构梯度并平滑收敛 |
| **训练总步数与批次** | 9 域 `3,300` 步（7 域 `3,000` 步）；每步遍历全部域（单域 batch `8–13`） | `1,600` 步（batch `32`） | 确保单份共享权重在所有物理引擎上均衡更新 |
| **软→硬门控退火** | $\alpha_{\mathrm{soft}}(s)=\max(0,\,0.85(1-(s-1)/600))$ | 同左（`soft_steps=400`） | 早期软门控畅通梯度、600 步后切入精确零截断稀疏图 |
| **图正则爬坡** | 前 `150` 步 `ramp=0`，第 `150→550` 步线性爬坡至 `1.0` | 同左（前 `100` 步预热） | 先学会基础物理动力学，再施稀疏雕刻有向拓扑 |
| **数据增强与稳定化** | 随机 `SO(2)` 平面旋转（概率 `0.25`）+ 位姿微扰（`std=0.003`）；梯度裁剪 `1.5`；自适应 EMA $\gamma(s)=\min(0.995,(1+s)/(10+s))$ | 梯度裁剪 `1.5`；自适应 EMA | 提升旋转泛化、防穿模梯度爆炸并择优保存 Raw/EMA 检查点 |
| **二阶段分布校准** | 冻结主干，`AdamW` `lr=2e-3→2e-4` 余弦衰减 `1,200` 步，梯度裁剪 `3.0` | —（点预测/MAP-5 直接评测） | 获得高精度耦合 CRPS 与校准的个体伤害概率 |

---

## 五、100% 无监督原生有向方法核心实证摘要

完整逐域表与高清可视化配图见 [`reports/stages/40-native-directed-causal-graph.md`](stages/40-native-directed-causal-graph.md)（[图 1](stages/assets/40-directed-vs-undirected-9dom.png) · [图 2](stages/assets/40-directed-cross-paradigm-and-interventions.png)）：

| 评测维度（全部 **0 图标签 / 0 有向标注**） | 硬对称无向无监督对照 | **原生有向无监督（本文）** | 核心优势 |
| :--- | :---: | :---: | :--- |
| **全 9 基准 Test / OOD `ΔRMSE` 降幅** | +38.37% / +27.80% | **+38.85% / +28.09%**（核心 7 域 OOD **+30.31%**） | **0 图标签突破 30% OOD**，4 项聚合指标全胜无向 |
| **全 9 基准无监督接触 AP / 新生边 AP / 远端分歧** | 0.450 / 0.430 / 0.820 | **0.468 / 0.447 (9.6× NCII) / 0.829** | 动作诱发图边演化全面领先，安全切换无害率 **81.1%** |
| **`CoPhy` 静态重力支撑 `lower→upper` 自发定向** | 50.0%（对称锁死） | **92.6% ID / 89.5% OOD**（7 域版 **93.6% / 86.9%**） | 单向切边选择比 **16.55×**（无向仅 3.64×） |
| **主动推动/操纵单向切边选择比（OOD）** | 7.78× / 3.26× / 6.52× | **23.38× (`MP2D`) / 9.35× (`Push-T`) / 11.17× (`CW`)** | 100% 正向占优，较无向锐化 **1.7×–3.0×** |
| **弹性碰撞自动对称塌缩（`BallsCF / CollisionCF`）** | 强制 0.000 | **自发收缩 4.5× 至 0.22–0.24**（切边 2.4×） | 单份权重同时兼容非对称驱动与牛顿第三定律 |
| **7→9 未见任务零样本（`Picking / MultiPush2D` OOD）** | +13.43% / +9.42% | **+20.06% (+6.63 pp) / +11.17% (+2.07 pp)** | 零样本未见 `Picking` 甚至反超 9 域有监督无向旗舰 |
| **4D 非对称 `DirectedSpringCF`（3 种子均值，`λ_asym=0`）** | 0.1891 / 0.2634，Dir AP 0.427 | **0.1613 (-14.7%) / 0.2413 (-8.4%)，Dir AP 0.588** | 定向 **84.6% / 82.0%**，单向切边 2.50× / 2.05× |
| **4D 对称 `SpringChargeCF`（3 种子均值，`λ_asym=0`）** | 0.0704±0.0035（Traj 0.1121） | **0.0704±0.0010（精确零对称税！Traj 0.1066）** | 非对称度自动塌缩 **6.1×** 至 0.085，切边校准 **1.01×** |
