# WhatIf 有向图无监督方法：核心公式与训练方法

前半部分保留核心方法的直观表述，后半部分是 AGY 报告的精简补充。激活函数、固定缩放和输出范围约束均包含在对应网络中，不在核心公式外展开。这里调整公式表述，模型实现与训练配置保持不变。

**“无监督”指不使用接触边或有向边标签；训练仍使用同一场景下不同动作的真实轨迹。** 对应检查点为 `dnop_shared9_unsup` / `dnop_shared7_unsup`。

[模型实现](../whatif/neural_scm/directed_model.py) · [训练实现](../whatif/neural_scm/fit_dir.py) · [实验报告](stages/40-native-directed-causal-graph.md)

## 第一部分：核心方法

### 1. 整体方法：从事实反推情境，再比较不同动作

事实轨迹记为 $\tau^F=(\mathbf X^F_{0:T},\mathbf A^F)$。模型从中推断三个跨动作共享的量：

$$
\boldsymbol\xi=(\mathbf M,\mathbf U,\mathbf G^F).
$$

其中，$\mathbf M$ 是对象物理机制表示，$\mathbf U$ 是外生扰动，$\mathbf G^F$ 是修正后的事实有向图。图在模型内部以边存在性的对数几率表示。

所有候选动作使用**同一份反推情境**：

$$
\widehat{\mathbf X}^{(k)}_{1:T}
=\Phi_\theta(\mathbf X_0,\mathbf C,\boldsymbol\xi,\mathbf A^{(k)}).
$$

| 符号 | 含义 |
| --- | --- |
| $N,T,B$ | 对象数、预测时间窗数、候选动作数 |
| $t=0,\ldots,T$；$i,j=1,\ldots,N$ | 时间索引；源对象和目标对象索引 |
| $k=0,\ldots,B$ | 动作分支索引；$k=0$ 是零动作参考分支，$\mathbf A^{(0)}=\mathbf0$ |
| $\mathbf X_t\in\mathbb R^{N\times d_x}$ | 对象状态矩阵；$d_x$ 是状态维度，$\mathbf X_{0:T}$ 表示整段轨迹 |
| $\mathbf A^{(k)}\in\mathbb R^{N\times d_a}$ | 分支 $k$ 的动作矩阵；$d_a$ 是每个对象的动作编码维度 |
| $\mathbf C\in\mathbb R^{N\times d_c}$ | 对象属性矩阵；$d_c$ 是属性维度 |
| $\mathbf M\in\mathbb R^{N\times d_m},\mathbf U\in\mathbb R^{N\times d_u}$ | 对象机制与外生扰动表示；$d_m,d_u$ 为相应维度 |
| $\mathbf G^F\in\mathbb R^{N\times N}$ | 事实图对数几率；元素 $(i,j)$ 对应 $i\to j$ |
| 上标 $F$、符号 $\widehat{\cdot}$ | 事实观测；模型预测 |
| $\Phi_\theta,\theta$ | 世界模型前向预测函数；其可学习参数 |

**作用：**让分支之间的差异主要对应“换动作造成什么变化”，而不是分别猜测不同的质量、摩擦和扰动。

### 2. 事实反推：同时更新物理、扰动与事实图

物理机制采用 $K=16$ 个可学习原型的组合：

$$
\boldsymbol\pi=\operatorname{softmax}(\boldsymbol\alpha),
\qquad \mathbf M=\boldsymbol\pi\mathbf B_{\mathrm{mech}},
\qquad \mathbf U=\boldsymbol\mu_U+\boldsymbol\sigma_U\odot\boldsymbol\epsilon.
$$

$\mathbf B_{\mathrm{mech}}\in\mathbb R^{K\times d_m}$ 是共享机制原型；$\boldsymbol\alpha\in\mathbb R^{N\times K}$ 是对象的组合对数权重；$\boldsymbol\pi$ 是沿原型维归一化的混合权重。$\boldsymbol\mu_U,\boldsymbol\sigma_U\in\mathbb R^{N\times d_u}$ 是扰动后验均值、标准差；训练时 $\boldsymbol\epsilon\sim\mathcal N(\mathbf0,\mathbf I)$，推理默认取零。$\odot$ 为逐元素乘积，$\mathcal N$ 为高斯分布，$\mathbf I$ 为与噪声维度匹配的单位阵。

编码器先从事实轨迹得到初始机制、扰动与图，再显式修订图：

$$
\mathbf G^{(1)}=\mathbf G^{(0)}+
f_{\mathrm{rev}}\left(
\mathbf H^{\mathrm{hist}},\mathbf M^{(0)},\boldsymbol\mu_U^{(0)},
\overline{\boldsymbol\nu},\mathbf G^{(0)},(\mathbf G^{(0)})^\top
\right).
$$

$\mathbf H^{\mathrm{hist}}\in\mathbb R^{N\times d_h}$ 是历史轨迹表示，$d_h$ 是隐藏维度；$\overline{\boldsymbol\nu}\in\mathbb R^{N\times d_x}$ 是汇总的初步动力学预测残差；$f_{\mathrm{rev}}$ 输出图修正量；$(\cdot)^\top$ 为转置。上标 $(0)$ 表示初始估计，$(1)$ 表示第一次修订后的估计。

随后，模型用当前情境**重演事实动作**，将真实轨迹与重演轨迹的偏差编码成 $\mathbf H^{\mathrm{cl}}$，再次修正后验和事实图：

$$
\begin{aligned}
\boldsymbol\Theta_{\mathrm{post}}^*
&=\boldsymbol\Theta_{\mathrm{post}}^{(1)}+
f_{\mathrm{cl}}(\mathbf H^{\mathrm{cl}},\mathbf M^{(1)},\boldsymbol\mu_U^{(1)},\mathbf C),\\
\mathbf G^F
&=\mathbf G^{(1)}+
f_{\mathrm{cl},G}(\mathbf H^{\mathrm{cl}},\mathbf M,\boldsymbol\mu_U,
\mathbf G^{(1)},(\mathbf G^{(1)})^\top).
\end{aligned}
$$

$\boldsymbol\Theta_{\mathrm{post}}=[\boldsymbol\alpha,\boldsymbol\mu_U,\log\boldsymbol\sigma_U]$ 包含机制组合系数和扰动分布参数；$*$ 表示闭环修正结果。$\mathbf H^{\mathrm{cl}}\in\mathbb R^{N\times d_h}$ 编码事实重演的位置、速度残差；$f_{\mathrm{cl}}$ 和 $f_{\mathrm{cl},G}$ 分别输出后验修正和图修正。更新后由 $\boldsymbol\alpha^*$ 得到 $\mathbf M$，由扰动后验得到 $\mathbf U$。各网络已包含内部激活与幅度约束。

**作用：**反推不止是一次轨迹编码，还检查“这些潜变量能否解释已发生的事实”，再用解释误差修正物理情境与图。

### 3. 动作条件有向建图：换动作可以改变边

在每个预测时间窗、每一跳传播中，模型根据当前预测状态、动作、物理机制、事实图和传播前沿构造关系特征 $\mathbf R$，然后生成有向边：

$$
\begin{aligned}
\boldsymbol\psi&=f_\psi(\mathbf Q,\mathbf b,\mathbf q),\\
\mathbf L^{\mathrm{dir}}&=f_{\mathrm{edge}}(\mathbf R)+
f_{\mathrm{ord}}(\boldsymbol\psi\mathbf1^\top-\mathbf1\boldsymbol\psi^\top),\\
\mathbf P^{\mathrm{dir}}&=\sigma(\mathbf L^{\mathrm{dir}}).
\end{aligned}
$$

| 符号 | 含义 |
| --- | --- |
| $\mathbf Q\in\mathbb R^{N\times d_h}$ | 对象当前状态的查询表示 |
| $\mathbf b\in\{0,1\}^N$ | 受控对象掩码；分支 $k$ 中 $b_i^{(k)}=\mathbb I[\|\mathbf A_i^{(k)}\|_1>0]$ |
| $\mathbf q\in[0,1]^N$ | 动作影响已经传播到哪些对象，称为传播前沿 |
| $\mathbf R\in\mathbb R^{N\times N\times d_r}$ | 有序对象对关系特征；$d_r$ 是关系编码维度 |
| $\boldsymbol\psi\in\mathbb R^N,\mathbf1\in\mathbb R^N$ | 学习得到的节点排序势；全一向量 |
| $\mathbf L^{\mathrm{dir}},\mathbf P^{\mathrm{dir}}\in\mathbb R^{N\times N}$ | 有向边对数几率、边存在概率；$P^{\mathrm{dir}}_{ij}$ 对应 $i\to j$ |
| $f_\psi,f_{\mathrm{edge}},f_{\mathrm{ord}}$ | 节点排序势网络、边预测网络、排序势差映射；排序偏置的激活和缩放并入 $f_{\mathrm{ord}}$ |
| $\sigma,\mathbb I[\cdot],\|\cdot\|_1$ | Sigmoid 概率映射、指示函数、元素绝对值之和 |

为便于阅读，本节省略时间 $t$、分支 $k$、传播跳数 $l$；这些量在每个时间窗、每个分支、每一跳都重新计算。

**作用：**候选动作改变预测状态和传播前沿，因此会重新生成图，而不是始终沿事实图传播。模型允许 $P_{ij}\ne P_{ji}$，也允许双向边同时存在，**没有强制 DAG 约束**。

边经过稀疏门控和对象—因子路由，成为实际传播权重：

$$
\mathbf W_{ij}=E_{ij}\,
\mathcal G_\tau(P^{\mathrm{dir}}_{ij})\,D_{ij}\,S_{ij}\,\boldsymbol\Gamma_{ij}.
$$

$\mathbf E\in\{0,1\}^{N\times N}$ 是有效边掩码；$\mathcal G_\tau$ 是由软到硬退火的稀疏门控，$\tau=0.08$ 是硬截断阈值。$D_{ij}$ 是传导率，$S_{ij}$ 是有效强度，$\boldsymbol\Gamma_{ij}\in\mathbb R^{F\times F}$ 是因子路由矩阵，均由关系特征网络输出；强度和路由的内部激活已并入对应网络。$F=3$ 是每个对象的因子数，$\mathbf W_{ij}\in\mathbb R^{F\times F}$ 为源因素到目标因素的权重。

**作用：**区分“边是否开启”“传递多强”“从哪个因素传到哪个因素”。

### 4. 反事实差分传播：分别学习状态变化和拓扑变化

对候选动作 $k$，计算它相对参考动作的差：

$$
\delta\mathbf X^{(k)}=\mathbf X^{(k)}-\mathbf X^{(0)},\qquad
\delta\mathbf Z^{(k)}=\mathbf Z^{(k)}-\mathbf Z^{(0)},\qquad
\delta\mathbf W^{(k)}=\mathbf W^{(k)}-\mathbf W^{(0)}.
$$

$\mathbf Z\in\mathbb R^{N\times F\times d_z}$ 是对象—因子隐状态，$d_z$ 是因子隐藏维度；$\delta$ 为相对零动作参考分支的差。目标对象 $j$ 接收到的消息分成三部分：

$$
\begin{aligned}
\widetilde{\mathbf M}^{(k)}_j
={}&\underbrace{\sum_i\mathbf W^{(k)}_{ij}\mathbf M^{\mathrm{fac}}_{ij}}_{\text{基础交互}}\\
&+\underbrace{\sum_i\mathbf W^{(k)}_{ij}\eta_i^{(k)}\delta\mathbf M^{(k)}_{ij}}_{\text{已有边上的运动差传播}}\\
&+\underbrace{\sum_i\delta\mathbf W^{(k)}_{ij}\mathbf M^{\mathrm{sw}}_{ij}}_{\text{新增或消失的边带来的变化}}.
\end{aligned}
$$

$\mathbf M^{\mathrm{fac}}_{ij}$ 是基础边消息，$\delta\mathbf M^{(k)}_{ij}$ 是运动差消息，$\mathbf M^{\mathrm{sw}}_{ij}$ 是拓扑切换消息；三个消息都是 $F\times d_z$ 的网络输出，**与物理机制矩阵 $\mathbf M$ 是不同的量**。$\eta_i^{(k)}\in[0,1]$ 衡量源对象相对参考分支发生了多少变化，由分歧门控计算；$\widetilde{\mathbf M}^{(k)}_j\in\mathbb R^{F\times d_z}$ 是目标对象的汇总消息；$\sum_i$ 对所有源对象求和。速度更新采用同样的三项结构。

**作用：**明确拆开两个问题：接触关系不变，但换动作让物体运动不同；以及换动作改变了接触或作用关系，从而产生新的下游影响。

当前动力学还保留事实外生残差，并根据对象在两个分支中的分歧程度衰减该残差：未明显改变的对象更多沿用事实信息，发生分歧的对象更多依靠反事实动力学预测。简洁表达见第二部分。

### 5. 输出动作效果差的分布

设 $\mathbf y^{(k)}\in\mathbb R^{d_y}$ 是动作 $k$ 的未来位置或回报，$d_y$ 是输出维度，$\widehat{\mathbf y}^{(k)}$ 是确定性预测。模型预测共享混合权重 $w_c$，以及各分支的偏移 $\boldsymbol\mu_{k,c}$、独立标准差 $\boldsymbol\sigma_{k,c}$ 和共享情境载荷 $\boldsymbol\lambda_{k,c}$。

两个动作的效果差分布为：

$$
p(\mathbf y^{(k)}-\mathbf y^{(k')}\mid\tau^F)
=\sum_{c=1}^{C_{\mathrm{mix}}}w_c\,
\mathcal N(\boldsymbol\mu^\Delta_{k,k',c},\operatorname{diag}\mathbf v^\Delta_{k,k',c}),
$$

$$
\begin{aligned}
\boldsymbol\mu^\Delta_{k,k',c}
&=\widehat{\mathbf y}^{(k)}-\widehat{\mathbf y}^{(k')}
+\boldsymbol\mu_{k,c}-\boldsymbol\mu_{k',c},\\
\mathbf v^\Delta_{k,k',c}
&=\boldsymbol\sigma_{k,c}^2+\boldsymbol\sigma_{k',c}^2
+(\boldsymbol\lambda_{k,c}-\boldsymbol\lambda_{k',c})^2.
\end{aligned}
$$

$k,k'$ 为被比较的动作；$c$ 是混合分量索引，$C_{\mathrm{mix}}=4$ 是分量数，与属性矩阵 $\mathbf C$ 区分。$w_c\ge0$ 且 $\sum_cw_c=1$；$\boldsymbol\mu_{k,c},\boldsymbol\sigma_{k,c},\boldsymbol\lambda_{k,c}\in\mathbb R^{d_y}$。$\boldsymbol\mu^\Delta,\mathbf v^\Delta$ 是该动作差分量的均值、逐坐标方差；$\operatorname{diag}$ 把方差向量变成对角协方差矩阵，平方逐元素计算。位置、奖励分别使用分布头。

当前使用四个高斯混合分量，**分布族和分量数固定，权重、均值、方差与跨动作共享载荷通过学习得到**。

**作用：**直接表达“同一物理情境下，换动作带来多大变化及其不确定性”。共享载荷使两个分支共有的不确定性能够在相减时抵消，而不是把两个独立预测的方差简单相加。

### 6. 如何训练：无图标签的两阶段训练

#### 第一阶段：联合学习反推、图与动力学

训练样本包含同一物理场景的事实轨迹和多个候选动作轨迹，不使用接触图或有向边标签。总目标为：

$$
\mathcal L=\mathcal L_{\mathrm{dyn}}+
\mathcal L_{\mathrm{native}}+\mathcal L_{\mathrm{reward}}+
\mathcal L_{\mathrm{fact}}+\lambda_{\mathrm{rt}}\mathcal L_{\mathrm{rt}}+
\mathcal L_{\mathrm{abduct}}+r(s)\mathcal L_{\mathrm{graph}}.
$$

| 损失或系数 | 约束什么 |
| --- | --- |
| $\mathcal L_{\mathrm{dyn}}$ | 候选轨迹、全时域动作效果差和终点动作效果差 |
| $\mathcal L_{\mathrm{native}}$ | 更细粒度时间步的预测 |
| $\mathcal L_{\mathrm{reward}}$ | 奖励预测 |
| $\mathcal L_{\mathrm{fact}}$ | 已观测事实轨迹的重构 |
| $\mathcal L_{\mathrm{rt}},\lambda_{\mathrm{rt}}=0.08$ | 往返机制一致性及其权重 |
| $\mathcal L_{\mathrm{abduct}}$ | 预测残差、扰动后验与机制原型使用的正则 |
| $\mathcal L_{\mathrm{graph}}$ | 无图标签的图结构正则 |
| $s,r(s)$ | 训练步数；图正则从零逐渐增大的预热系数 |

**最重要的是配对动作差损失：**

$$
\mathcal L_\Delta=\mathbb E_{k<k'}
\left[\rho\left(
\underbrace{\widehat{\mathbf X}^{(k)}-\widehat{\mathbf X}^{(k')}}_{\text{预测动作效果差}}
-\underbrace{(\mathbf X^{(k)}-\mathbf X^{(k')})}_{\text{真实动作效果差}}
\right)\right].
$$

$\mathcal L_\Delta$ 是 $\mathcal L_{\mathrm{dyn}}$ 中的动作差部分；$\rho$ 为逐元素鲁棒误差函数；$\mathbb E_{k<k'}$ 表示对样本、有效对象和全部无序候选动作对取平均。实现对全轨迹动作差、终点动作差分别使用较高权重 **2.0、2.8**，各域按训练数据的动作差尺度归一化。

**作用：**图没有标准答案，但错误的边会导致动作效果差预测出错，因此通过预测误差反向训练边生成网络。

**往返机制一致性：**

$$
\mathcal L_{\mathrm{rt}}
=\|\mathbf M^{\mathrm{rt}}-\operatorname{sg}(\mathbf M)\|_F^2
+0.25\operatorname{KL}(\operatorname{sg}(\boldsymbol\pi)\|\boldsymbol\pi^{\mathrm{rt}}).
$$

把预测的另一动作轨迹重新送入反推编码器，得到 $\mathbf M^{\mathrm{rt}},\boldsymbol\pi^{\mathrm{rt}}$；上标 $\mathrm{rt}$ 表示重新反推。$\operatorname{sg}$ 为停止梯度，$\|\cdot\|_F$ 为 Frobenius 范数，$\operatorname{KL}$ 是分布间的 KL 散度；公式省略了有效对象和样本平均。

**作用：**约束“同一物理场景换动作后，反推出来的物理机制应保持一致”，减少动作信息混入物理表示。

图正则包含边稀疏性、低熵、时间平滑和可选双向二元环惩罚。当前九场景无图标签版本采用 $\lambda_{\mathrm{sp}}=0.07$、$\lambda_{\mathrm{asym}}=0.020$，分别控制前三项的整体权重和双向二元环惩罚权重。

训练使用 AdamW，学习率 $8\times10^{-4}$，权重衰减 $0.015$，预热 150 步；九场景训练 **3300 步**，七场景训练 **3000 步**。前期使用软门控，随后退火为稀疏门控。

#### 第二阶段：冻结主干，校准概率分布

冻结反推、图生成和动力学，只训练分布头：

$$
\mathcal L_{\mathrm{cal}}
=\mathcal L_{\mathrm{NLL,pos}}^{\mathrm{marg}}
+\mathcal L_{\mathrm{NLL,pos}}^{\mathrm{pair}}
+0.5(\mathcal L_{\mathrm{NLL,reward}}^{\mathrm{marg}}
+\mathcal L_{\mathrm{NLL,reward}}^{\mathrm{pair}}).
$$

$\mathrm{NLL}$ 表示负对数似然；$\mathrm{pos},\mathrm{reward}$ 分别指位置和奖励；$\mathrm{marg}$ 指单动作边际分布，$\mathrm{pair}$ 指配对动作差分布；$\mathcal L_{\mathrm{cal}}$ 是它们的加权和。

**作用：**同时拟合单个动作的结果分布和两个动作之间的差分布，避免分布方差的训练干扰已经学好的图与均值动力学。

校准训练 **1200 步**，学习率从 $2\times10^{-3}$ 衰减至 $2\times10^{-4}$。推理时还可冻结网络，仅利用事实轨迹对物理组合系数与扰动执行 **5 步 MAP 精修**，再进行反事实预测。

---

## 第二部分：AGY 报告精简补充

本部分补充核心方法与实现的对应关系，网络内部的激活、固定缩放、投影和门控细节均包含在命名模块中。

### A. 事实编码与源/汇注意力

从事实状态得到差分速度，计算一步位移预测残差，再沿时间汇总事实图：

$$
\mathbf V_t^F=\frac{\mathbf X_t^F-\mathbf X_{t-1}^F}{\Delta t_t},
\qquad
\boldsymbol\nu_t=\mathbf X_t^F-\mathbf X_{t-1}^F-
f_{\mathrm{dyn}}(\mathbf H_t^{\mathrm{loc}},\overline{\mathbf J}_t,\mathbf V_t^F),
$$

$$
\mathbf G^{(0)}=\sum_{t=1}^{T}\mathbf L_t^{\mathrm{prior}}\odot
\frac{\mathbf w_t^{\mathrm{src}}\mathbf1^\top+
\mathbf1(\mathbf w_t^{\mathrm{dst}})^\top}{2}.
$$

$\Delta t_t>0$ 是时间窗长度；$\mathbf V_t^F\in\mathbb R^{N\times d_x}$ 是差分速度；$\boldsymbol\nu_t$ 是位移预测残差；$\mathbf H_t^{\mathrm{loc}}\in\mathbb R^{N\times d_h}$ 是局部节点编码，$\overline{\mathbf J}_t\in\mathbb R^{N\times d_h}$ 是按步级有向图汇总的邻居信息；$f_{\mathrm{dyn}}$ 输出一步位移，输入压缩与归一化包含在网络中。

$\mathbf L_t^{\mathrm{prior}}\in\mathbb R^{N\times N}$ 是逐窗边先验对数几率；$\mathbf w_t^{\mathrm{src}},\mathbf w_t^{\mathrm{dst}}\in[0,1]^N$ 是源、汇时间注意力，对每个对象沿时间求和为 1。这里平均的是两种时间权重，并非将 $i\to j$ 和 $j\to i$ 对称化。循环编码器产生第一部分的 $\mathbf H^{\mathrm{hist}}$，残差按汇时间注意力汇总成 $\overline{\boldsymbol\nu}$；后续依次进行显式图修订、事实重演和闭环校正。

### B. 低秩局部动力学与有向传播前沿

局部动力学通过条件低秩算子学习动作、位移和速度的响应：

$$
\mathcal B_R(\boldsymbol\Theta_{\mathrm{op}};\mathbf y)
=\mathbf U_{\mathrm{op}}\mathbf V_{\mathrm{op}}^\top\mathbf y.
$$

$\mathbf y\in\mathbb R^{d_{\mathrm{in}}}$ 为算子输入；$\boldsymbol\Theta_{\mathrm{op}}=(\mathbf U_{\mathrm{op}},\mathbf V_{\mathrm{op}})$ 为当前节点或边特征预测的有效算子因子；$\mathbf U_{\mathrm{op}}\in\mathbb R^{d_{\mathrm{out}}\times R},\mathbf V_{\mathrm{op}}\in\mathbb R^{d_{\mathrm{in}}\times R}$；$d_{\mathrm{in}},d_{\mathrm{out}}$ 是输入、输出维度，秩 $R=4$。两个因子的内部激活与约束已包含在预测网络中；$\mathbf U_{\mathrm{op}}$ 与外生变量 $\mathbf U$ 不同。

每个时间窗执行 $L=3$ 跳建图—传播，$l=1,\ldots,L$ 是跳数。关系编码器读取有序对象对、相对位置与速度、动作、机制、扰动、正反向事实图和前沿，得到第一部分的 $\mathbf R$。

前沿初始化到受控对象，再沿有向关系更新：

$$
\mathbf q^{(k,0)}=\mathbf b^{(k)},\qquad
q_j^{(k,l)}=\max\left(q_j^{(k,l-1)},
\max_i E_{ij}P_{ij}^{\mathrm{dir},(k,l)}D_{ij}^{(k,l)}q_i^{(k,l-1)}\right).
$$

$q_j$ 是对象 $j$ 的前沿强度，$P_{ij}^{\mathrm{dir}}$ 是边概率，$D_{ij}$ 是传导率；$\max_i$ 对源对象取最大值。前沿采用软概率，实际进入动力学消息的边采用第一部分的稀疏权重 $\mathbf W$。

为了与无向接触指标对齐，可将两个方向的概率作 Noisy-OR 投影：

$$
\mathbf P^{\mathrm{sym}}=
\mathbf1\mathbf1^\top-
(\mathbf1\mathbf1^\top-\mathbf P^{\mathrm{dir}})
\odot(\mathbf1\mathbf1^\top-(\mathbf P^{\mathrm{dir}})^\top).
$$

$\mathbf P^{\mathrm{sym}}\in[0,1]^{N\times N}$ 是无向接触概率；任一方向开启即可形成交互概率。当前无图标签训练不对此输出计算接触监督损失。

### C. 事实外生残差的保留

同起点查询中，事实轨迹插值得到的参考速度与零动作分支提议速度之差记为外生残差。候选分支按分歧程度保留它：

$$
\begin{aligned}
\mathbf e_t^{\mathrm{exo}}
&=\mathbf V_t^F-\operatorname{sg}(\widetilde{\mathbf V}_t^{(0)}),\\
\mathbf V_t^{(k)}
&=\widetilde{\mathbf V}_t^{(k)}+
f_{\mathrm{keep}}(\mathbf d_t^{\mathrm{div}},\mathbf M,\mathbf U)
\odot\mathbf m_t^{(k)}\odot\mathbf e_t^{\mathrm{exo}},\\
\mathbf X_t^{(k)}
&=\mathbf X_{t-1}^{(k)}+\Delta t_t\mathbf V_t^{(k)}.
\end{aligned}
$$

$\widetilde{\mathbf V}_t^{(k)}$ 是未加入事实残差的动力学提议速度；$\mathbf V_t^{(k)}$ 是修正后的速度；$\mathbf d_t^{\mathrm{div}}\in\mathbb R^N$ 汇总两个分支在状态、速度、边和局部响应上的分歧；$f_{\mathrm{keep}}$ 封装学习门、分歧衰减及其内部运算；$\mathbf m_t^{(k)}$ 是由同起点、候选分支和对象有效性条件构成的保留掩码，乘法按坐标广播。该式保留当前实现利用事实轨迹残差的方式。

### D. 图正则与后验正则

用 $\mathbf P=\mathbf P^{\mathrm{dir}}$ 简记全部候选分支、时间窗上的动态图概率，用 $\mathbf P^F=\sigma(\mathbf G^F)$ 表示事实图概率：

$$
\begin{aligned}
\mathcal L_{\mathrm{graph}}={}&\lambda_{\mathrm{sp}}\left(
\langle\mathbf P\rangle_E+0.5\langle\mathbf P^F\rangle_E
+0.15\langle H_b(\mathbf P)\rangle_E
+0.20\langle(\mathbf P_t-\mathbf P_{t-1})^2\rangle_E\right)\\
&+\lambda_{\mathrm{asym}}\left(
\langle\mathbf P\odot\mathbf P^\top\rangle_E
+0.5\langle\mathbf P^F\odot(\mathbf P^F)^\top\rangle_E\right).
\end{aligned}
$$

$\langle\cdot\rangle_E$ 为有效边、样本及已有分支和时间维上的平均；时间差项只在相邻时间窗上计算；转置只交换最后两个对象轴。$H_b(p)=-p\log p-(1-p)\log(1-p)$ 是二元熵，按元素作用于概率；$p$ 是标量边概率。两项权重见第一部分。二元环惩罚不等于严格无环约束。

图正则预热系数为 $r(s)=\operatorname{clip}((s-s_{\mathrm{warm}})/400,0,1)$：$s_{\mathrm{warm}}=150$ 是预热步数，$\operatorname{clip}(x,0,1)$ 把标量 $x$ 截断到 $[0,1]$。

反推正则惩罚一步预测残差和扰动后验相对标准高斯的 KL 散度，并鼓励机制原型使用多样性；当前权重分别为 $0.04,0.002,0.004$。完整损失见[训练实现](../whatif/neural_scm/fit_dir.py)。

### E. 训练顺序与测试时精修

1. 读取同一场景的事实轨迹和多个动作的未来轨迹。
2. 反推共享情境；并行展开零动作参考和候选分支；逐窗建图、传播并预测。
3. 计算事实重构、轨迹、配对动作差、奖励和图正则。每两步将一条预测分支重新编码，计算往返机制一致性。
4. 对训练域分别按动作差尺度归一化后平均损失，更新主干并依据验证表现保存检查点。
5. 固定主干，训练位置、奖励分布头，联合校准单动作边际分布和动作差分布。

| 配置 | 九场景无图标签版本 | 七场景无图标签版本 |
| --- | --- | --- |
| 主干步数 | 3300 | 3000 |
| AdamW 学习率、权重衰减 | $8\times10^{-4}$、$0.015$ | 相同 |
| 学习率预热、软门控退火长度 | 150 步、600 步 | 相同 |
| $\lambda_{\mathrm{sp}},\lambda_{\mathrm{asym}},\lambda_{\mathrm{rt}}$ | $0.07,0.020,0.08$ | 相同 |
| 主干梯度裁剪阈值 | 1.5 | 相同 |
| 分布校准 | 1200 步，学习率 $2\times10^{-3}$ 至 $2\times10^{-4}$ | 相同 |

训练还使用平面旋转、位置微扰和参数指数移动平均；批量、采样和增强配置见[训练实现](../whatif/neural_scm/fit_dir.py)。

测试时固定全部网络参数，精修当前场景的机制组合系数与扰动：

$$
\begin{aligned}
(\boldsymbol\alpha^*,\mathbf U^*)=\arg\min_{\boldsymbol\alpha,\mathbf U}\;&
\frac{1}{\widehat s_F^2}
\|\Phi_\theta(\mathbf X_0^F,\mathbf C,
\boldsymbol\xi(\boldsymbol\alpha,\mathbf U),\mathbf A^F)-\mathbf X_{1:T}^F\|_{F,v}^2\\
&+\frac{\lambda_\alpha}{2}\|\boldsymbol\alpha-\boldsymbol\alpha_0\|_F^2
+\frac{\lambda_u}{2}\|\mathbf U-\mathbf U_0\|_F^2.
\end{aligned}
$$

$\boldsymbol\alpha_0,\mathbf U_0$ 是初始反推结果；$\boldsymbol\xi(\boldsymbol\alpha,\mathbf U)$ 使用更新后的机制组合与扰动，并保持反推事实图不变。$\|\cdot\|_{F,v}$ 为只在有效对象上计算的 Frobenius 范数；$v_i\in\{0,1\}$ 指示对象 $i$ 是否有效。$\widehat s_F$ 是事实运动幅度尺度，取有效对象位移均方根与 $0.15$ 的较大值；$\lambda_\alpha=0.25,\lambda_u=0.35$ 惩罚偏离初始后验。实现执行 5 步 Adam，学习率 $0.04$，梯度裁剪阈值 $2.0$。
