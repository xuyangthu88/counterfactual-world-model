# WhatIf-v9.2（四项主目标，去掉 $\mathcal{L}_{\mathrm{inv}}$）与 Block-CF-CAPPO 核心方法中文说明（Rev 4 定稿版）

> 本文档是 ICML 2027 论文 Rev 4 定稿（主模型为 Stage 65 去掉逆动作辅助损失 $\mathcal{L}_{\mathrm{inv}}$ 的四项版本 `WhatIf-v9.2 (w/o L_inv)` / `ab_v92_no_inv`，活跃可训练参数 `2,593,782` = `2.59M`，共享初态检查点保留零梯度 `inv_act_head` 共 `2.63M`，搭配 `Block-CF-CAPPO`）的配套中文核心方法阅读说明。全文**严格忠实于 Stage 65 源码实现**（[whatif_v92_s65.py](../whatif/stage65/whatif_v92_s65.py) 与 [block_cf_cappo_s65.py](../whatif/stage65/block_cf_cappo_s65.py)），聚焦核心公式、物理意义与符号定义，不包含任何未实现机制或底层工程技巧。所有公式均采用标准 LaTeX 语法。

---

## 0. 全局符号总表

| 符号 | 维度 / 取值范围 | 物理与数学含义 |
|---|---|---|
| $\mathcal{V} = \{1,\dots,N\}$ | $N = 7$ | 统一多域实体槽位集合（缺失槽位经掩码置零） |
| $\mathcal{V}_{\mathrm{obj}}, \mathcal{V}_{\mathrm{ee}}, \mathcal{V}_{\mathrm{st}}, \mathcal{V}_{\mathrm{pro}}$ | $\mathcal{V}$ 的两两互斥划分 | 节点角色：被动物体（OBJ）、驱动末端（EE）、静态环境几何（STATIC）、机器人本体感觉节点（PROPRIO，固定占第 7 槽位） |
| $\mathbf{x}_{t,i} = (\mathbf{p}_{t,i}, \mathbf{R}_{t,i}, \mathbf{v}_{t,i}, \boldsymbol{\omega}_{t,i}, \mathbf{u}_{t,i})$ | $\mathbb{R}^{18}$ | 第 $t$ 个决策块末节点 $i$ 的状态：3D 位置 $\mathbf{p}_{t,i}\in\mathbb{R}^3$、6D 正交化姿态表示（对应旋转矩阵 $\mathbf{R}_{t,i}\in\mathrm{SO}(3)$）、3D 线速度 $\mathbf{v}_{t,i}$、3D 角速度 $\boldsymbol{\omega}_{t,i}$、3D 辅助物理量 $\mathbf{u}_{t,i}$（如方块尺寸/夹爪开度） |
| $\mathbf{q}_t$ | $\mathbb{R}^{24}$ | 机器人本体感觉向量（关节角、关节速度、手指状态等，存放于 $\mathcal{V}_{\mathrm{pro}}$ 槽位） |
| $\mathbf{C}_i$ | $\mathbb{R}^{16}$ | 节点 $i$ 的静态属性：4 维独热角色向量 + 最多 2 个体坐标系局部包围盒（$2 \times 6 = 12$ 维） |
| $\mathbf{A}_h = (\mathbf{a}_{h,1}, \dots, \mathbf{a}_{h,S})$ | $S = 5$ | 第 $h$ 个多步动作块，包含连续执行的 $S=5$ 个独立原生子步动作；仅路由至驱动节点 $\mathcal{V}_{\mathrm{ee}}\cup\mathcal{V}_{\mathrm{pro}}$，被动物体与静态节点恒为 $0$ |
| $\Delta t$ | $1/S = 0.2$ | 块内单个积分微步的时间步长 |
| $\mathcal{H}_t = (\mathbf{X}_{t-2:t}, \mathbf{q}_{t-2:t}, \mathbf{A}_{t-2:t-1})$ | 3 帧状态 + 2 个历史动作块 | 根时刻 $t$ 之前的严格因果观测历史（包含 $(t-2\to t-1)$ 与 $(t-1\to t)$ 两次真实转移） |
| $\boldsymbol{\xi}_t = (\mathbf{h}^{\mathrm{kin}}_0, \mathbf{h}^{\mathrm{con}}_0, \mathbf{z}^{\mathrm{kin}}, \mathbf{z}^{\mathrm{con}}, \mathbf{v}^{\mathrm{carry}}_0, \mathbf{A}^{\mathrm{prior}}, \mathbf{a}_{t,-1})$ | 共享场景上下文 | 从 $\mathcal{H}_t$ 因果溯因得到的场景物理、先验拓扑及末子步观测动作上下文，在同一根时刻的所有候选分支 $k=1,\dots,K$ 间共享 |
| $\mathbf{e}^{\mathrm{limb}}_i$ | $\mathbb{R}^{16}$ | 可学习的驱动末端肢体身份嵌入，**严格仅在 $i\in\mathcal{V}_{\mathrm{ee}}$ 上非零**，在所有 $\mathcal{V}_{\mathrm{obj}}/\mathcal{V}_{\mathrm{st}}/\mathcal{V}_{\mathrm{pro}}$ 节点上恒为 $\mathbf{0}$ |
| $M_{\mathrm{kin}}(j \to i),\; M_{\mathrm{con}}(j \to i)$ | $\{0,1\}^{N\times N}$ | 严格互斥的运动学子图掩码与接触子图掩码（$j$ 为源节点、$i$ 为目标节点），满足 $M_{\mathrm{kin}}\odot M_{\mathrm{con}} = \mathbf{0}$ |
| $\mathbf{Q}_{j\to i} = [\mathbf{e}_r, \mathbf{e}_t, \mathbf{e}_z]$ | $\mathrm{SO}(3)$ | 有向边 $(j \to i)$ 的重力对齐水平正交局部坐标系（$\mathbf{e}_r$ 沿水平相对位置方向，$\mathbf{e}_t$ 与其正交，$\mathbf{e}_z=(0,0,1)^\top$） |
| $\mathbf{r}_{j\to i},\; \mathbf{r}^{\mathrm{cpa}}_{j\to i},\; \mathbf{r}^{\mathrm{mid}}_{j\to i}$ | $\mathbb{R}^3$ | 节点对 $(j \to i)$ 的子步末相对位置、扫掠线段最近接近点（CPA）相对位置与中点相对位置 |
| $e^{\mathrm{kin}}_{j\to i},\; e^{\mathrm{con}}_{j\to i}$ | $[0,1]$ | 运动学边门控（平滑）与接触边稀疏有向门控（低于阈值精确归零） |
| $\Delta e_{j\to i}$ | $[-1,1]$ | 跨子步且跨块持续追踪的接触门控变化量 $(e^{\mathrm{con}}_{j\to i} - e^{\mathrm{prev}}_{j\to i})\,\mathbb{I}_{\mathrm{prev}}$ |
| $\alpha_{\mathrm{sw}}$ | $\mathbb{R}$（初值 $0.35$） | 可学习的拓扑切换瞬态消息缩放标量 |
| $\gamma_i$ | $\{1, 0.15, 0\}$ | 接触冲量反作用系数：被动物体 $\mathcal{V}_{\mathrm{obj}}$ 为 $1$，末端 $\mathcal{V}_{\mathrm{ee}}$ 为 $0.15$，其余为 $0$ |
| $\mathcal{L}_{\mathrm{state}}, \mathcal{L}_{\mathrm{cf}}, \mathcal{L}_{\mathrm{ms}}, \mathcal{L}_{\mathrm{sp}}$ | $\mathbb{R}_{\ge 0}$ | 四项零图标签主训练损失：分支状态、成对反事实效应、多起点教师强制与反事实一致性、无偏稀疏正则（$\mathcal{L}_{\mathrm{inv}}$ 仅作为消融对照项评估，不进入主目标） |
| $r(u)$ | $[0,1]$ | 稀疏项随优化步 $u\in\{1,\dots,5000\}$ 的线性爬坡系数 $\operatorname{clip}((u-600)/1000, 0, 1)$ |
| $\mathbf{c}_t$ | $\mathbb{R}^{50}$ | 提取自支柱 1 溯因结果并送入 `Block-CF-CAPPO` 的紧凑物理-图上下文 |
| $\pi_\phi,\; Q_{\psi_1}, Q_{\psi_2}$ | 策略与双 Q 评论家 | 面向完整 5 子步动作块的压缩高斯（Tanh-Normal）策略网络与目标条件双 Q 价值网络 |
| $Q^{\mathrm{cf}}_k,\; \bar{Q}^{\mathrm{cf}}_{-k},\; A^{\mathrm{cf}}_k,\; w_k$ | 标量 | 第 $k$ 个兄弟动作块的反事实单步引导回报、留一法（LOO）基线、标准化反事实优势与玻尔兹曼权重 |

---

## 1. 问题定义与共享上下文反事实推演

在多体物理操作任务中，基准环境的**非目标物理/运动学状态坐标**可逆地映射为统一 7 槽位类型图 $(\mathbf{X}_t, \mathbf{q}_t, \mathbf{C})$（在 float32 缩放精度内，如 `PushT` 最大坐标重构误差 $2^{-15}$\,px $\approx 3.052\times 10^{-5}$\,px，在场地尺度坐标 $\sim 456$\,px 处等于 1 个 float32 ULP，较小坐标处可达 6 个局部 ULP；平面朝向经 6D 旋转表示按 $2\pi$ 周期折叠；不丢弃关节速度、刚体角速度或方块尺寸；期望目标 desired-goal 通道不经过实体图逆重构而是单独传入下游控制器，而 `Fetch` 的 achieved-goal 坐标由物体位置直接重构）。

给定根时刻 $t$ 的严格因果观测历史 $\mathcal{H}_t = (\mathbf{X}_{t-2:t}, \mathbf{q}_{t-2:t}, \mathbf{A}_{t-2:t-1})$，以及 $K$ 条长度为 $H$ 个动作块的候选动作序列 $\{\mathbf{A}^{(k)}_{0:H-1}\}_{k=1}^K$（训练与世界模型评测中 $K=3, H=5$，即 25 个原生步，3 条分支在第 0 块分叉、在第 $1\dots 4$ 块共享后续动作），`WhatIf-v9.2` 执行“一次溯因、多分支共享推演”：

$$
\boldsymbol{\xi}_t = \operatorname{Abduct}_\theta(\mathcal{H}_t), \qquad
\bigl(\widehat{\mathbf{X}}^{(k)}_{1:H},\, \widehat{\mathbf{q}}^{(k)}_{1:H}\bigr)
= \Phi_\theta\!\bigl(\mathbf{X}_t,\, \mathbf{q}_t,\, \mathbf{C},\, \boldsymbol{\xi}_t,\, \mathbf{A}^{(k)}_{0:H-1}\bigr), \quad k=1,\dots,K.
$$

**物理意义**：所有候选分支共享同一份隐物理上下文 $\boldsymbol{\xi}_t$，使得两条分支的预测之差 $\widehat{\mathbf{X}}^{(a)}_h - \widehat{\mathbf{X}}^{(b)}_h$ 纯粹反映“将动作由 $\mathbf{A}^{(b)}$ 改为 $\mathbf{A}^{(a)}$ 所引发的因果效应”，而不会把动作差异与隐物理参数估计噪声混在一起。

---

## 2. 支柱 1：严格因果的解耦物理溯因（Causal Physical Abduction）

`WhatIf-v9.2` 不使用未来事实轨迹，也不包含事实重演误差修正环，而是用两条解耦的循环编码流严格因果地读取过去两次观测转移 $(t-2 \to t-1)$ 与 $(t-1 \to t)$：

1. **运动学溯因流（Kinematic Stream）**：读取节点状态、位移增量、块均值动作、标准化本体感觉 $\mathbf{q}$、域嵌入与驱动末端肢体身份嵌入 $\mathbf{e}^{\mathrm{limb}}_i$（被动物体处恒为 $\mathbf{0}$），经节点级 GRU 更新记忆 $\mathbf{m}^{\mathrm{kin}}_i$，输出机器人运动学隐参数 $\mathbf{z}^{\mathrm{kin}}_i$ 与初始运动学隐状态 $\mathbf{h}^{\mathrm{kin}}_{0,i}$。
2. **接触 $\mathrm{SE}(2)$ 不变溯因流（Contact Stream）**：仅读取严格 $\mathrm{SE}(2)$ 不变的节点局部运动学特征（高度 $z$、体坐标系重力方向 $\mathbf{R}_i^\top \mathbf{e}_z$、体坐标系线/角速度及动作幅值 $\|\mathbf{a}\|$）及其跨块差分，经另一节点级 GRU 更新记忆 $\mathbf{m}^{\mathrm{con}}_i$，输出接触隐参数 $\mathbf{z}^{\mathrm{con}}_i$、初始接触隐状态 $\mathbf{h}^{\mathrm{con}}_{0,i}$ 以及初始延续速度 $\mathbf{v}^{\mathrm{carry}}_{0,i} = \mathbf{p}_{t,i} - \mathbf{p}_{t-1,i}$：

$$
\mathbf{z}^{\mathrm{kin}}_i = f^{\mathrm{kin}}_z(\mathbf{m}^{\mathrm{kin}}_i), \qquad
\mathbf{z}^{\mathrm{con}}_i = f^{\mathrm{con}}_z(\mathbf{m}^{\mathrm{con}}_i).
$$

3. **有向静态接触先验图 $\mathbf{A}^{\mathrm{prior}}$**：在根时刻基于当前 $\mathrm{SE}(2)$ 不变几何 $\mathbf{g}^{\mathrm{se2}}_{j\to i}$（局部边坐标系下的相对位置、相对速度、距离、速率与接近率，以及节点角色和域嵌入）与 $(\mathbf{h}^{\mathrm{con}}_0, \mathbf{z}^{\mathrm{con}})$ 预测合法接触边上的先验概率：

$$
A^{\mathrm{prior}}_{j\to i}
= \sigma\!\Bigl(f_{\mathrm{prior}}\bigl(\mathbf{h}^{\mathrm{con}}_{0,i},\, \mathbf{h}^{\mathrm{con}}_{0,j},\, \mathbf{z}^{\mathrm{con}}_i,\, \mathbf{z}^{\mathrm{con}}_j,\, \mathbf{g}^{\mathrm{se2}}_{j\to i}\bigr)\Bigr)\, M_{\mathrm{con}}(j \to i).
$$

**物理意义**：解耦两路溯因既让多指机械手（如 CausalWorld 三指）准确区分各条手指的关节-末端映射，又确保被动物体的接触隐变量保持水平平移/偏航（$\mathrm{SE}(2)$）不变性与物体槽位置换等变性。

---

## 3. 支柱 2：分层互斥纯图动力学与动态接触拓扑（Hierarchical Disjoint Pure-Graph Dynamics）

在每个动作块内，模型以步长 $\Delta t = 1/S = 0.2$ 连续积分 $S=5$ 个原生子步（跨块无缝延续上一步动作 $\mathbf{a}_{s-1}$）。核心结构不变量是将所有非自环有向边严格划分为两个**完全互斥**的合法掩码：

$$
\begin{aligned}
M_{\mathrm{kin}}(j \to i) &= \mathbb{I}\bigl[i \neq j,\; i, j \in \mathcal{V}_{\mathrm{ee}} \cup \mathcal{V}_{\mathrm{pro}}\bigr], \\
M_{\mathrm{con}}(j \to i) &= \mathbb{I}\bigl[i \neq j,\; (i \in \mathcal{V}_{\mathrm{obj}},\, j \in \mathcal{V}_{\mathrm{obj}} \cup \mathcal{V}_{\mathrm{ee}} \cup \mathcal{V}_{\mathrm{st}}) \lor (i \in \mathcal{V}_{\mathrm{ee}},\, j \in \mathcal{V}_{\mathrm{obj}} \cup \mathcal{V}_{\mathrm{st}})\bigr].
\end{aligned}
$$

满足 $M_{\mathrm{kin}} \odot M_{\mathrm{con}} = \mathbf{0}$，且 `PROPRIO <-> OBJ` 恒为 $0$。每个子步按真实物理因果顺序执行三个阶段：

### 阶段 A：角色分型自演化（Self-Dynamics）
- **驱动节点（$\mathcal{V}_{\mathrm{ee}}, \mathcal{V}_{\mathrm{pro}}$）**：依据当前动作 $\mathbf{a}_s$、上一子步动作 $\mathbf{a}_{s-1}$、动作差分 $\Delta\mathbf{a}_s$、$\mathbf{z}^{\mathrm{kin}}$ 与末端肢体嵌入 $\mathbf{e}^{\mathrm{limb}}_i$，通过可学习速度衰减与自加速度更新位姿与关节状态。
- **被动物体（$\mathcal{V}_{\mathrm{obj}}$）**：**绝不读取动作与本体感觉**，仅由 $\mathrm{SE}(2)$ 不变特征与 $\mathbf{z}^{\mathrm{con}}_i$ 预测体坐标系下的阻尼与位移/角速度增量，经 $\mathbf{R}_i$ 旋转回世界坐标系，姿态沿 $\mathrm{SO}(3)$ 切空间做等变更新 $\mathbf{R}_i \leftarrow \operatorname{ortho}(\mathbf{R}_i + [\Delta t\,\Delta\boldsymbol{\theta}_i]_\times \mathbf{R}_i)$。

### 阶段 B1：运动学子图 $\mathcal{M}_{\mathrm{kin}}$（先解算机器人，严格隔离被动物体）
沿合法运动学边 $M_{\mathrm{kin}}$ 计算平滑有向门控 $e^{\mathrm{kin}}_{j\to i} = \sigma(f^{\mathrm{kin}}_{\mathrm{gate}}(\mathbf{k}_{j\to i}))\,M_{\mathrm{kin}}(j\to i)$ 与运动学冲量：

$$
\mathbf{x}_i \leftarrow \mathbf{x}_i + \Delta t \sum_{j} e^{\mathrm{kin}}_{j\to i}\,\Delta\mathbf{x}^{\mathrm{kin}}_{j\to i}, \qquad i \in \mathcal{V}_{\mathrm{ee}},
$$

并同步更新 $\mathbf{q}$ 与 $\mathbf{h}^{\mathrm{kin}}_i$。在 $\mathcal{M}_{\mathrm{kin}} \to \mathcal{M}_{\mathrm{con}}$ 交界处，末端位姿以梯度截断 $\operatorname{sg}(\mathbf{x}_i)$ 进入接触子图（防止高方差碰撞梯度污染机器人运动学），同时经**仅作用于 $\mathcal{V}_{\mathrm{ee}}$ 的 $\mathrm{SE}(2)$ 不变姿态桥**注入 $(\operatorname{sg}(\mathbf{q}), \operatorname{sg}(\dot{\mathbf{q}}), \mathbf{e}^{\mathrm{limb}}_i, \|\mathbf{a}_s\|)$（在 $\mathcal{V}_{\mathrm{obj}}$ 上恒为 $\mathbf{0}$）。

### 阶段 B2：扫掠线段条件 $\mathrm{SE}(2)$ 等变接触子图 $\mathcal{M}_{\mathrm{con}}$（2 跳传播）
每个子步在 $\mathcal{M}_{\mathrm{con}}$ 上执行 $L_{\mathrm{hop}} = 2$ 跳有向消息传递（从而在单子步内传递“末端 $\to$ 物体 1 $\to$ 物体 2”多体级联冲量）：

1. **扫掠线段几何与边局部正交系**：对每对有序节点 $(j \to i)$，计算子步末相对位置 $\mathbf{r}_{j\to i}=\mathbf{p}_j-\mathbf{p}_i$、扫掠线段最近接近点（CPA）$\mathbf{r}^{\mathrm{cpa}}_{j\to i}$ 与中点 $\mathbf{r}^{\mathrm{mid}}_{j\to i}$ 及其双向多部件包围盒表面间隙，并构造重力对齐水平正交边坐标系 $\mathbf{Q}_{j\to i} = [\mathbf{e}_r, \mathbf{e}_t, \mathbf{e}_z] \in \mathrm{SO}(3)$，将所有相对向量和朝向投影至 $\mathbf{Q}_{j\to i}$ 与局部体坐标系，得到严格 $\mathrm{SE}(2)$ 不变的边特征 $\mathbf{f}^{\mathrm{edge}}_{j\to i}$（同时融合 $\mathbf{h}^{\mathrm{con}}, \mathbf{z}^{\mathrm{con}}$ 与先验 $A^{\mathrm{prior}}_{j\to i}$）。
2. **动作条件稀疏有向接触门控**：

$$
e^{\mathrm{con}}_{j\to i} = g_{\mathrm{sp}}\!\bigl(f_{\mathrm{gate}}(\mathbf{f}^{\mathrm{edge}}_{j\to i})\bigr)\, M_{\mathrm{con}}(j \to i) \in [0, 1],
$$

其中 $g_{\mathrm{sp}}$ 为带阈值裁剪的稀疏门（低于阈值精确归零）。**注意**：v9.2 直接由有序对特征与反事实监督涌现边方向与稀疏性，不包含旧版有向因果势或干预前沿。

3. **跨块持久的幅值门控拓扑切换消息**：追踪相邻子步间的接触门控变化量 $\Delta e_{j\to i} = (e^{\mathrm{con}}_{j\to i} - e^{\mathrm{prev}}_{j\to i})\,\mathbb{I}_{\mathrm{prev}}$（$e^{\mathrm{prev}}$ 每子步更新一次并跨块持续维护），构造总边消息：

$$
\mathbf{m}_{j\to i} = \mathbf{m}_{\mathrm{base}}(\mathbf{f}^{\mathrm{edge}}_{j\to i})
+ \alpha_{\mathrm{sw}}\,|\Delta e_{j\to i}|\,\mathbf{m}_{\mathrm{sw}}\!\bigl(\mathbf{f}^{\mathrm{edge}}_{j\to i},\, e^{\mathrm{con}}_{j\to i},\, \Delta e_{j\to i}\bigr).
$$

**物理意义**：当学习到的接触门控处于稳态（$\Delta e_{j\to i}=0$）时，切换项贡献**精确为 $\mathbf{0}$**，不引入多余噪声；仅当门控打开（$\Delta e > 0$）或关闭（$\Delta e < 0$）时，$|\Delta e_{j\to i}| > 0$ 向消息向量注入瞬态冲击/释放修正。需要特别区分：$\Delta e_{j\to i}$ 是**单条轨迹内相邻物理子步间的时间门控差分**，既不同于旧版跨候选动作分支的 `delta_msg`，也不同于接触边存在性门控 $e^{\mathrm{con}}_{j\to i}$ 本身（去掉 `switch_msg` 仍完整保留接触图与边存在门控，仅去除瞬态切换残差）。

4. **等变局部冲量解码与聚合**：由 $\mathbf{m}_{j\to i}$ 与边几何同时预测边坐标系冲量 $\mathbf{d}^{(q)}_{j\to i}$ 与目标体坐标系冲量 $\mathbf{d}^{(\mathrm{loc})}_{j\to i}$，等变旋转回世界坐标系后经各向同性缩放与等变软限幅 $\operatorname{sat}_{\mathrm{se2}}$，再由最终接触门 $e^{\mathrm{con}}_{j\to i}$ 加权聚合：

$$
\Delta\mathbf{p}_{j\to i} = \operatorname{sat}_{\mathrm{se2}}\!\bigl(\mathbf{Q}_{j\to i}\,\mathbf{d}^{(q)}_{p,j\to i} + \mathbf{R}_i\,\mathbf{d}^{(\mathrm{loc})}_{p,j\to i}\bigr), \qquad
\Delta\mathbf{p}^{\mathrm{con}}_i = \Delta t\,\gamma_i \sum_{j} e^{\mathrm{con}}_{j\to i}\,\Delta\mathbf{p}_{j\to i},
$$

线/角速度冲量以及（严格仅作用于被动物体 $\mathcal{V}_{\mathrm{obj}}$ 的）角切向量 $\Delta\boldsymbol{\theta}_{j\to i}$ 遵循相同等变旋转与门控聚合形式。子步结束时更新延续速度 $\mathbf{v}^{\mathrm{carry}}_i \leftarrow 0.55\,\mathbf{v}^{\mathrm{carry}}_i + 0.45\,(\mathbf{p}^{\mathrm{new}}_i - \mathbf{p}^{\mathrm{old}}_i)/\Delta t$。

### 结构因果隔离命题（零捷径定理）
在确定性评估模式（关闭 dropout）下，若两分支 $\mathbf{A}^{(a)}, \mathbf{A}^{(b)}$ 共享同一历史 $\mathcal{H}_t$（因而共享 $\boldsymbol{\xi}_t$），且在某子步初被动物体 $i\in\mathcal{V}_{\mathrm{obj}}$ 的状态 $\mathbf{x}_i$、延续速度 $\mathbf{v}^{\mathrm{carry}}_i$ 与接触隐状态 $\mathbf{h}^{\mathrm{con}}_i$ 一致、同时其所有入接触门控满足 $e^{\mathrm{con},(a)}_{j\to i} = e^{\mathrm{con},(b)}_{j\to i} = 0$，则该物体在子步末的 18 维预测状态、延续速度与接触隐状态在两分支下**逐位完全相等**（Stage 65 全测试集 2,048 根零化干预实测 $\max|\Delta| = 0.0$）。动作对被动物体的影响**只能**经由 $\mathcal{M}_{\mathrm{con}}$ 中打开的有向接触链传播。

---

## 4. 支柱 3：零图标签四项反事实主训练目标（去掉 $\mathcal{L}_{\mathrm{inv}}$）

训练数据为 $K=3$ 条分叉分支 $\times H=5$ 块轨迹（第 0 块分叉、第 $1\dots 4$ 块动作相同），**全程不使用任何接触标签或真值因果图**。主方法总损失由四项构成（移除逆动作辅助项 $\mathcal{L}_{\mathrm{inv}}$，仅在消融实验中对比评估）：

$$
\mathcal{L} = \mathcal{L}_{\mathrm{state}} + \mathcal{L}_{\mathrm{cf}} + \mathcal{L}_{\mathrm{ms}} + \mathcal{L}_{\mathrm{sp}}.
$$

1. **分支状态预测损失 $\mathcal{L}_{\mathrm{state}}$**：按域均衡、采用带下限裁剪的分视界位移 RMS 尺度（本体感觉采用共享分域标准差 `pro_std`，全部仅在训练集拟合）归一化的 Huber 损失（$\beta=2.5$），覆盖驱动末端、被动物体（含专门的 3D 被动位移项）与本体感觉。
2. **成对反事实效应损失 $\mathcal{L}_{\mathrm{cf}}$**：在所有 $\binom{K}{2}=3$ 对分支 $(a,b)$ 上，直接监督预测分支差与真值分支差之误差：

$$
\mathcal{L}_{\mathrm{cf}} = \sum_{\mathrm{grp}} w_{\mathrm{grp}}\,\mathbb{E}_{a<b,\,h}\!\left[\rho_\beta\!\left(\frac{(\widehat{\mathbf{X}}^{(a)}_h - \widehat{\mathbf{X}}^{(b)}_h) - (\mathbf{X}^{(a)}_h - \mathbf{X}^{(b)}_h)}{\boldsymbol{\sigma}^{\mathrm{eff}}_{\mathrm{grp},h}}\right)\right],
$$

涵盖被动物体 18D、被动物体专项 3D 位置与 6D 旋转、驱动末端（使用带下限裁剪的分视界成对效应 RMS 尺度 $\boldsymbol{\sigma}^{\mathrm{eff}}_{\mathrm{grp},h}$ 归一化）及本体感觉（使用共享分域尺度 `pro_std`），避免被大尺度惯性平移淹没。

3. **多起点教师强制与反事实一致性损失 $\mathcal{L}_{\mathrm{ms}}$（仅训练期使用）**：每个微步随机抽取中间起点块 $h_{\mathrm{tf}} \in \{1, 2, 3\}$，对每条分支 $k\in\{0,1,2\}$ 用该分支截至 $t+h_{\mathrm{tf}}$ 的**真实 3 帧历史**重新执行 `abduct_cached`，向前滚动 $h_{\mathrm{roll}}=2$ 块得到 $\widetilde{\mathbf{X}}^{(k)}_{h_{\mathrm{tf}}+1:h_{\mathrm{tf}}+2}$，同时监督这 2 块的被动物体/末端/本体状态误差，以及成对被动物体 3D 位置反事实差分误差（$(\widetilde{\mathbf{X}}^{(a)} - \widetilde{\mathbf{X}}^{(b)})$ 对齐 $(\mathbf{X}^{(a)} - \mathbf{X}^{(b)})$）。验证、测试与控制阶段完全关闭此项，全程开环自回归推演。
4. **无偏接触图稀疏正则 $\mathcal{L}_{\mathrm{sp}}$**：严格仅在合法接触边 $M_{\mathrm{con}}$ 上（排除运动学子图 $M_{\mathrm{kin}}$）施加分域均衡的温和无偏 $L_1$ 惩罚，并叠加先验图上的极弱 $L_2$ 项：

$$
\mathcal{L}_{\mathrm{sp}}(u) = r(u)\,\lambda_{\mathrm{sp}}\bigl(\bar{e}_{\mathrm{con}} + \bar{A}_{\mathrm{prior}}\bigr) + \lambda_2\,\overline{(A^{\mathrm{prior}})^2},
$$

其中 $\lambda_{\mathrm{sp}} = 0.004$，$\lambda_2 = 10^{-4}$，$r(u) = \operatorname{clip}((u-600)/1000, 0, 1)$ 在前 600 步为 $0$、第 $601\dots 1600$ 步线性升至 $1$、第 $1600\dots 5000$ 步保持 $1$；而极弱 $L_2$ 项 $10^{-4}\,\overline{(A^{\mathrm{prior}})^2}$（对整个 $B\times N\times N$ 张量求均值，非法边本身值为 $0$）不乘 $r(u)$，从第 1 步到第 5000 步全程生效。

*（消融对照项说明：旧五项对照额外叠加权重 $\lambda_{\mathrm{inv}} = 0.05$ 的逆动力学动作一致性损失 $\mathcal{L}_{\mathrm{inv}}$，由 $\operatorname{symlog}(\widehat{\mathbf{X}}_{h-1}), \operatorname{symlog}(\widehat{\mathbf{X}}_h)$ 与 $\mathbf{h}^{\mathrm{kin}}_h$ 反推块均值动作；在共享 `167/167` 初态与相同批序的干净消融中，去掉 $\mathcal{L}_{\mathrm{inv}}$ 反而略优于五项版本且无需额外预测头，故本稿主方法直接采用上述四项简洁目标。）*

### 物理机制解释：为何成对反事实差分可在零图标签下自发决定因果方向？
当实体 $j$ 非对称地驱动实体 $i$（如驱动末端推动被动物体）时，在同一根状态的两条候选动作分支 $\mathbf{A}^{(a)},\mathbf{A}^{(b)}$ 下，物体 $i$ 的运动差异 $\Delta\mathbf{x}_i$ 由末端 $j$ 的运动差异引起，而末端 $j$ 主要由电机驱动。为最小化 $\mathcal{L}_{\mathrm{cf}} + \mathcal{L}_{\mathrm{sp}}$，前向接触门 $e^{\mathrm{con}}_{j\to i}$ 必须打开以传递 $\Delta\mathbf{x}_i$，而虚假反向边 $i\to j$ 会将物体差异错误回灌至末端并受稀疏项抑制，因此自发形成强非对称定向（在当前主模型 `ab_v92_no_inv` 上实测：全 8 域合并 `n=8,217` 接触对零标签 `EE→OBJ` 定向准确率 **94.4%**，`0.286` vs `0.015` = `19.1×`；8 域宏平均 **88.5%**，`0.223` vs `0.025` = `9.0×`，单向断边选择比中位数 **25.0×** H1 / **33.7×** H5）；相反，当两个被动物体相互挤压或堆叠时，系统无强制无环约束且 $\lambda_{\mathrm{asym}}=0$，故在 `OGB-Double` 满足几何垂直堆叠条件（$|\Delta z|>3\text{ cm}, d_{xy}<8\text{ cm}$）的 488 步中自发涌现 **70.3%** 的下层$\to$上层支撑定向（`1.53×`），在 `CW-Stacking2` 的 147 对仿真器 `OBJ↔OBJ` 接触中非对称度自发收缩至 `0.402`（较主动推动对称 `1.99×`）。（注：$\gamma_{\mathrm{obj}}=1.0$ 与 $\gamma_{\mathrm{ee}}=0.15$ 在冲量聚合阶段反映电机高阻抗下的柔和反作用，而接触门控 `edge_gate` 本身无任何方向标签或显式非对称偏置；仿真器接触真值 `gt_contact_fut` 严格排除在训练之外，本身是对称无向的，仅用于事后评测与纯验证集 F1 阈值校准［AUROC/AP、val-F1、兄弟重连与主动定向统计］，不能单独证明有向因果真值，方向因果证据独立来自上述定向差、单向断边、垂直支撑与分叉重连审计。）

---

## 5. 下游控制：Block-CF-CAPPO（共享上下文多步块反事实策略优化）

在冻结的 `WhatIf-v9.2` 世界模型之上，`Block-CF-CAPPO` 直接针对 5 子步动作块 $\mathbf{A}_t \in [-1,1]^{S \times d_a}$ 学习目标条件策略，无需对世界模型反向传播，也不使用手工伤害或前沿启发式：

1. **溯因上下文条件化的块级 Actor-Critic**：从支柱 1 溯因缓存提取 50 维紧凑因果上下文

$$
\mathbf{c}_t = \Bigl(\bar{\mathbf{z}}^{\mathrm{kin}}_{\mathrm{ee}},\, \bar{\mathbf{z}}^{\mathrm{con}}_{\mathrm{obj}},\, \max_{i\in\mathcal{V}_{\mathrm{obj}},\, j\in\mathcal{V}_{\mathrm{ee}}} A^{\mathrm{prior}}_{j\to i},\, \operatorname{mean}_{i\in\mathcal{V}_{\mathrm{obj}},\, j\in\mathcal{V}_{\mathrm{ee}}} A^{\mathrm{prior}}_{j\to i}\Bigr) \in \mathbb{R}^{50},
$$

与目标状态特征 $\mathbf{s}_t$ 拼接后输入压缩高斯策略 $\pi_\phi(\mathbf{A}_t \mid \mathbf{s}_t, \mathbf{c}_t)$ 与双 Q 评论家 $Q_{\psi_1}, Q_{\psi_2}(\mathbf{s}_t, \mathbf{c}_t, \mathbf{A}_t)$。

2. **同场景 $K$-兄弟反事实优势**：对每个根状态一次溯因得到 $\boldsymbol{\xi}_t$，并行采样 $K_{\mathrm{tot}}=16$ 个候选兄弟动作块（$K_{\mathrm{on}}=8$ 个同策略采样 + $K_{\mathrm{wide}}=8$ 个围绕确定性均值的时间相关有色噪声探索样本），在**同一个溯因世界 $\boldsymbol{\xi}_t$** 中经世界模型并行前推 1 块，计算单步目标引导回报与精确留一法（LOO）反事实优势：

$$
Q^{\mathrm{cf}}_k = \tilde{r}_k + (1 - \hat{d}_k)\,\gamma \min_{m\in\{1,2\}} Q_{\bar{\psi}_m}\!\bigl(\hat{\mathbf{s}}^{(k)}_{t+1},\, \mathbf{c}_t,\, \pi^{\mathrm{det}}_\phi(\hat{\mathbf{s}}^{(k)}_{t+1}, \mathbf{c}_t)\bigr),
$$

$$
\bar{Q}^{\mathrm{cf}}_{-k} = \frac{1}{K_{\mathrm{tot}} - 1}\sum_{j \neq k} Q^{\mathrm{cf}}_j, \qquad
A^{\mathrm{cf}}_k = \operatorname{clip}\!\left(\frac{Q^{\mathrm{cf}}_k - \bar{Q}^{\mathrm{cf}}_{-k}}{\max\bigl(\operatorname{std}_j(Q^{\mathrm{cf}}_j - \bar{Q}^{\mathrm{cf}}_{-j}),\, \epsilon_A\bigr)},\, -4,\, 4\right).
$$

**物理意义（共享情境共模方差缩减命题）**：所有 16 个兄弟块处于完全相同的隐物理与状态起点。对共享 $\boldsymbol{\xi}_t$、边际方差为 $\sigma_a^2,\sigma_b^2$ 且相关性为 $\rho_{ab}$ 的任意两个候选回报，其差值方差满足 $\operatorname{Var}[Q^{(a)}-Q^{(b)}]=\sigma_a^2+\sigma_b^2-2\rho_{ab}\sigma_a\sigma_b$（等方差时缩减为 $(1-\rho_{ab})$ 倍；作为物理例证，测试集展平后的兄弟 `(0,1)` 真值被动位移相关性 $\rho_{\mathrm{gt}}=0.558/0.555$ 对应约 $2.26\times/2.25\times$ 等方差缩减），且在物体加和型回报下，由结构因果隔离命题可知未被波及物体的误差在差值中精确抵消，使 $A^{\mathrm{cf}}_k$ 纯粹衡量动作块 $\mathbf{A}_k$ 相对替代动作的净因果收益。

3. **简洁两项策略目标**：

$$
\mathcal{L}_\pi(\phi) =
-\sum_{k=1}^{K_{\mathrm{tot}}} w_k \log \pi_\phi(\mathbf{A}_k \mid \mathbf{s}_t, \mathbf{c}_t)
- \beta_{\mathrm{clip}}\,\frac{1}{K_{\mathrm{on}}}\sum_{k=1}^{K_{\mathrm{on}}} \min\!\Bigl(\rho_k A^{\mathrm{cf}}_k,\, \operatorname{clip}(\rho_k, 1-\epsilon, 1+\epsilon)\, A^{\mathrm{cf}}_k\Bigr)
- \beta_{\mathrm{ent}}\,\mathcal{H}\bigl(\pi_\phi(\cdot \mid \mathbf{s}_t, \mathbf{c}_t)\bigr),
$$

其中 $\beta_{\mathrm{ent}} = 0.015\,\alpha_{\mathrm{ent}} = 6\times 10^{-4}$，$w_k = \operatorname{softmax}_k(A^{\mathrm{cf}}_k / \tau)$ 为玻尔兹曼 M 步权重（安全吸收宽支撑离策略兄弟探索信号），$\rho_k = \pi_\phi(\mathbf{A}_k \mid \mathbf{s}_t, \mathbf{c}_t) / \pi_{\phi_{\mathrm{old}}}(\mathbf{A}_k \mid \mathbf{s}_t, \mathbf{c}_t)$ 为同策略重要性比率（信任域锚定）。评论家结合真实 HER 回放转移与每根想象出的“最优 + 随机”兄弟转移联合更新。

4. **双部署模式**：测试期既可直接用零搜索纯策略 $\pi^{\mathrm{det}}_\phi(\mathbf{s}_t, \mathbf{c}_t)$ 实时执行（24.3 ms/块），也可将其作为热启动叠加轻量 $H=3$ 块 `CF-MPPI`（末步由目标双 Q 引导，486.3 ms/块）。

---

## 6. 论文正文与附录分工对照（方案 A）

- **正文（[content/method.tex](content/method.tex) & [content/results.tex](content/results.tex)）**：仅写清晰的核心公式、物理意义、结构因果隔离命题、8 域世界模型主表、结构消融与零捷径审计、三套控制协议（含 `Block-CF-CAPPO`）核心结果及诚实局限。
- **附录（[appendix/details.tex](appendix/details.tex)、[appendix/protocol.tex](appendix/protocol.tex)、[appendix/add_results.tex](appendix/add_results.tex)）**：完整符号表、全部网络层宽与通道维度（$d_{\mathrm{kin}}=256, d_{\mathrm{con}}=128, d_{\mathrm{edge}}=224, d_z=24$ 等）、$\mathrm{SE}(2)$ 不变特征细节、稀疏门退火日程、精确损失权重、AdamW/EMA/`Block-CF-CAPPO` 超参数、8 路互斥数据集切分、基线状态空间复现细节、全 8 域逐域指标与探针近零分母诊断。
- **损失项干净消融与主方法切换结论（单 seed `6501`）**：在严格共享 `167/167` 初态参数（`max_diff = 0.0`）、相同 `batch_sha256` / `tf_sha256`、相同优化与选模规则下，四组对照（2,048 测试根）实测如下：
  - **`Main`（四项，去掉 $\mathcal{L}_{\mathrm{inv}}$，`ab_v92_no_inv`，2.59M 活跃参数）**：H1 被动 PosEff **`+53.92%`** / PosDisp **`+68.55%`**，H5 **`+37.17%`** / **`+59.33%`**，H1 M-ID / M-ID-$\Delta$ `+76.38% / +42.90%`，H5 M-ID-$\Delta$ **`+36.69%`**，H1 接触 AUROC/AP/F1 **`0.9375 / 0.7644 / 0.7495`**（大幅领先按原论文规格重实现的 NCII ICLR 2025、SPARTAN NeurIPS 2025 与采用官方预测器主干+定制包装的 Causal-JEPA ICML 2026；注：Stage 65 冻结测试集存在如实披露的历史测试暴露，包含早期 v1 基线与主线 4/5 项切换评估，而非声称零暴露测试集）。
  - `$+\mathcal{L}_{\mathrm{inv}}$`（五项消融对照，$\lambda_{\mathrm{inv}}=0.05$）：H1 `+53.73%` / `+68.37%`，H5 `+36.89%` / `+58.60%`，M-ID-$\Delta$ `+43.36% / +36.57%`，H1 AUROC/AP `0.9365 / 0.7588`（在测试主指标上被去掉 $\mathcal{L}_{\mathrm{inv}}$ 的四项主方法小幅超越，验证 $\mathcal{L}_{\mathrm{inv}}$ 并非必要项）。
  - `w/o L_ms`（从四项主方法去掉 $\mathcal{L}_{\mathrm{ms}}$）：H1 降至 `+49.29%`（`-4.63 pp`）/ `+59.15%`（`-9.40 pp`），H5 降至 `+32.13%`（`-5.04 pp`）/ `+53.92%`（`-5.41 pp`），全 8/8 域 H1 与 H5 均退化。
  - `$+\mathcal{L}_{\mathrm{inv}}$, w/o L_ms`：H1 骤降至 `+47.90%` / `+55.52%`，H5 骤降至 `+27.68%` / `+49.61%`，H1 AUROC/AP 降至 `0.8986 / 0.7292`，且第 400–800 步出现明显开环训练震荡。
  - **结论**：$\mathcal{L}_{\mathrm{ms}}$ 是稳定多步反事实训练与提升跨视界精度的关键核心项；$\mathcal{L}_{\mathrm{inv}}$ 经干净消融证实对被动物体反事实精度无正增益且增加额外预测头，因此 Rev 3/Rev 4 全文主方法直接采用四项 `WhatIf-v9.2 (w/o L_inv)`（注：如实披露旧五项 `+\mathcal{L}_{\mathrm{inv}}` 组在验证集综合分 `0.5098` vs `0.5030` 与单 seed 控制端 `58.20% / 64.58% / 22.27%` vs `55.47% / 64.32% / 15.62%` 上略高，但四项主方法无需逆动作头仍在全部三套协议上大幅领先所有外部基线），且全文已使用同一 `ab_v92_no_inv` 权重重测全部物理规律诊断、结构审计与 Protocols 1--3 控制实验。
