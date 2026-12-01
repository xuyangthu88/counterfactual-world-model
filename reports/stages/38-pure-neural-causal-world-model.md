# Stage 38：100% 纯神经通用因果反事实世界模型（`PureNeuralWhatIf`）与跨范式非刚体/无监督因果发现验证

- **日期**：2026-12-01 ~ 2026-12-02（Asia/Shanghai）
- **核心代码**：`whatif/neural_scm/{__init__.py,protocol.json,model.py,fit.py,evaluate.py,nri_bench.py,figures.py}`
- **实验结果**：`results/neural_scm/`、`results/springcf/`
- **图件**：`reports/stages/assets/38-pure-neural-7dom.png`、`reports/stages/assets/38-springcf-cross-paradigm.png`

---

## 1. 重大转向与核心结论

在 Stage 34–37 中，我们虽然将 7 域 OOD 动作差 RMSE 降幅推升至 `+33.87%`（Stage 37），但模型内部逐渐积累了大量**刚体力学硬编码模块**（SAT-OBB 碰撞检测、SE(3) 指数映射与 Rodrigues 旋转矩阵、Newton-Euler/Coulomb 摩擦冲量、刚体子步积分与双路点 PD 控制器特征）以及**领域特化 tricks**（如依赖 `z_enc`、XY 平面中心化、`is_static` 角色分支及 `d['same']` 标签）。从 ICML Oral 审稿视角来看，这存在三个致命短板：
1. **通用性受损**：硬编码刚体公式只适用于欧氏刚体接触，无法直接迁移到非刚体/非接触连续系统或一般状态空间；
2. **因果发现依赖接触标注**：此前所有 7 域模型均使用仿真器提供的 `d['edge']` / `d['fe']` 接触标签，缺少 **100% 无监督因果图发现** 证明；
3. **缺少等参数纯神经内部对照**：仅对比原装 `CoPhyNet` / `PETS`（低容量基线）难以排除“增益来自更大神经网络而非因果架构本身”的质疑。

**本阶段（Stage 38）彻底重写并验证了 100% 纯神经、零硬编码物理公式、零 benchmark 专属 tricks 的通用因果反事实世界模型 `PureNeuralWhatIf`**：
- **零物理公式、零领域 tricks**：彻底移除 SAT、SE(3)/Rodrigues、Newton-Euler/Coulomb、PBD、双路点 PD 控制器、`z_enc`、XY 中心化、`is_static` 分支与 `d['same']`；全部动力学、关系图与反推由通用神经网络完成，支持任意 `(state_dim, attr_dim, action_dim, goal_dim)`；
- **单份纯神经权重突破 30% OOD 门槛（7 域等参数 4 路消融）**：
  - `Dense Non-Causal GNN (1.91M)`：7 域 Test `+32.25%` / **OOD `+25.85%`**（vs Fair MC），OOD 接触 AP 仅 `0.1905`；
  - `PureNeuralWhatIf 100% UNSUP (1.83M，零 d['edge'] / 零 d['fe'] / 零 native_off)`：Test `+34.97%` / **OOD `+28.26%`**（领先等参 Dense **`+2.41 pp`**），**纯无监督 OOD 接触 AP 达到 `0.4307`（Test `0.4464`），接近 7 个独立域内无监督 `NCII-MC`（`0.2299`）的 2 倍**，且在 7→9 零样本新任务 `picking transfer` 上达到 **`+17.80%`**（反超 Stage 37 物理版 `+12.90%`）；
  - `Marginal Causal (1.91M，无耦合差分传播)`：Test `+36.90%` / **OOD `+29.56%`**，OOD AP `0.8042`；
  - **`PureNeuralWhatIf Full (1.83M)`**：**Test `+38.66%`（vs 原装 9D `+37.82%`）/ OOD `+30.17%`（vs 原装 9D `+29.30%`）**，领先等参 Dense **`+4.32 pp`**、领先 Marginal **`+0.61 pp`**，OOD 接触 AP **`0.7971`**（BER `0.0964`），并在纯神经条件下刷新历史纪录：反超 Stage 37 在 `BallsCF OOD`（`0.4135 / +36.23%` vs `0.4278 / +34.02%`）、`CollisionCF OOD`（`0.4524 / +36.23%` vs `0.4662 / +34.28%`）及 `CoPhy OOD 接触 AP`（`0.8772`）；
- **同一份模型代码零修改通过非刚体/非接触动力学 `SpringChargeCF` 跨范式验证**：
  - 面对**无几何接触、隐藏稀疏长程弹簧耦合、未见刚度 $k=3.2$ 与更多粒子 $N=5\to 7$** 的 4D 连续动力系统，**100% 无监督 `PureNeuralWhatIf`（760k）+ 5 步纯神经测试时 MAP 反推** 取得：
    - Test `delta_rmse = 0.0778`（相对等参 Dense `0.1154` 降 **`-32.6%`**，相对原装 PETS `0.7091` 降 **`-89.0%`**）；
    - OOD `delta_rmse = 0.1506`（相对等参 Dense `0.2209` 降 **`-31.8%`**，相对原装 PETS `0.5554` 降 **`-72.9%`**），达到有监督图上界（`0.1499`）的 **`99.5%`**；
    - **100% 无监督恢复隐藏非接触因果图**：Test `AP = 0.9161 / AUROC = 0.9410`（MAP-5 `0.9214 / 0.9452`）、OOD `AP = 0.7354 / AUROC = 0.8565`（MAP-5 `0.7462 / 0.8614`），较无监督 `NCII`（Test `0.5012` / OOD `0.4771`）高 **`+41.5 / +25.8 pp`**；
    - **直接实证 `main.tex` 的耦合个体伤害概率（Probability-of-Harm）定理**：OOD 伤害 AUROC 达 **`0.9094`**（相对 Marginal `0.8467` 提升 **`+6.3 pp`**），耦合 Brier 误差较独立边际分布降低 **`-33.6%`**（`0.1385 vs 0.2086`），安全切换准确率达 **`96.81%`**（OOD `96.36%`）；
- **严格因果图结构隔离验证**：在所有域（`cophy`、`pusht`、`SpringChargeCF`）及 4 个模型变体上，将动作边置零后目标物体反事实泄露误差严格为 **`zero_edge_leak = 0.000e+00`**。

---

## 2. 纯神经通用因果世界模型方法设计（`PureNeuralWhatIf`）

为同时适配刚体操作（9D 状态 + 物体属性）与一般非刚体连续系统（如 4D 弹簧振子），`whatif/neural_scm/model.py` 将所有输入抽象为通用对象集合 $\{(\mathbf{x}_i^{(t)} \in \mathbb{R}^{d_x}, \mathbf{c}_i \in \mathbb{R}^{d_c})\}_{i=1}^N$、局部动作 $\mathbf{a} \in \mathbb{R}^{d_a}$ 与可选目标 $\mathbf{g} \in \mathbb{R}^{d_g}$。所有物理公式与任务特化分支全部移除，核心由四个纯神经算子组成：

### (1) 通用对称对数关系编码器与可学习 16-基机理反推（Pearl Step 1）
对任意状态维度的对象对 $(i,j)$，仅计算通用相对差与对称对数缩放 $\phi(z) = \operatorname{sign}(z)\log(1+|z|)$：
$$\mathbf{r}_{ij}^{(t)} = \big[\phi(\mathbf{x}_j^{(t)} - \mathbf{x}_i^{(t)}),\; \phi(\|\mathbf{x}_j^{(t)} - \mathbf{x}_i^{(t)}\|_2),\; \mathbf{c}_i,\; \mathbf{c}_j\big]$$
给定事实轨迹 $\tau^{\text{fact}} = (\mathbf{x}^{(0:T)}, \mathbf{a}^{\text{fact}})$，双向时序运动学残差编码器联合反推每个对象的：
- **16 个可学习神经机理基权重** $\boldsymbol{\alpha}_i \in \Delta^{15}$，合成连续机理隐变量 $\mathbf{m}_i = \sum_{k=1}^{16} \alpha_{i,k}\mathbf{b}_k \in \mathbb{R}^{d_m}$；
- **高斯外生扰动后验** $q_\psi(\mathbf{u}_i \mid \tau^{\text{fact}}) = \mathcal{N}(\boldsymbol{\mu}_{u,i}, \operatorname{diag}(\boldsymbol{\sigma}_{u,i}^2))$；
- **显式事实边修订** $G^{\text{fact}}_{ij} = \operatorname{clamp}\big(G^{\text{prior}}_{ij} + \Delta G^{\text{rev}}_{ij}(\tau^{\text{fact}}),\, 0,\, 1\big)$。

### (2) 对象-因子分离稀疏动态图与严格零泄露传播（Pearl Step 2–3）
每个对象的潜表示按因子数 $F=3$ 显式拆分为 $\mathbf{h}_i = [\mathbf{h}_{i,1}, \mathbf{h}_{i,2}, \mathbf{h}_{i,3}] \in \mathbb{R}^{F \times d_f}$。每步动态因果边门控 $e_{ij}^{(t)} \in [0,1]$ 由当前相对关系、机理 $(\mathbf{m}_i,\mathbf{m}_j)$、事实修订先验 $G^{\text{fact}}_{ij}$ 与上一帧动作激励共同生成（且受 `valid_pair_mask` 与干预遮蔽掩码 `omit` 严格门控），经嵌套因子权重矩阵 $W_{ij}^{(t)} \in \mathbb{R}^{F\times F}$ 传递消息：
$$\mathbf{msg}_{i,f}^{(t)} = \sum_{j \neq i} e_{ij}^{(t)} \sum_{f'=1}^{F} W_{ij, f f'}^{(t)} \, \mathbf{m}^{\text{edge}}_{ij, f'}^{(t)}$$
动作 $\mathbf{a}$ 仅局部注入直接受控对象（或外生激励通道并在对象被移除/遮蔽时显式归零 `(1 - has_omit_node)`），其余对象只能经 $e_{ij}^{(t)}$ 沿动态图多跳接收影响，从而数学上保证 **`zero_edge_leak == 0.000e+00`**。

### (3) 耦合纯神经 `Neural DeltaGraph` 差分传播与反事实分布头
与独立跑两次 rollout 的 `Marginal` 模型不同，我们在反事实前向中同步维护一条**纯神经差分隐状态 $\boldsymbol{\delta}_i^{(t)}$**，沿事实/反事实联合动态图 $\bar{e}_{ij}^{(t)} = \max(e_{ij}^{\text{fact}}, e_{ij}^{\text{cf}})$ 显式传播“换动作后哪一部分状态变了”：
$$\Delta \mathbf{x}_i^{(t)} = \big(\hat{\mathbf{x}}_i^{\text{cf},(t)} - \hat{\mathbf{x}}_i^{\text{fact},(t)}\big) + \gamma_{\Delta}\,\psi_{\Delta}(\boldsymbol{\delta}_i^{(t)})$$
在此基础上，共享外生扰动因子 $\mathbf{u}$ 给出耦合动作差分布头 $(\boldsymbol{\mu}_\Delta, \boldsymbol{\sigma}_\Delta, \mathbf{L}_\Delta)$，使反事实差值方差因共享外生变量相关性 $\rho > 0$ 而显著收缩，直接校准个体伤害概率 $P(\text{Harm} \mid \tau^{\text{fact}}, a^{\text{cf}})$。

### (4) 无标签动作不变往返一致性（Round-Trip Consistency）与测试时纯神经 MAP 反推
- **训练期 Round-Trip 一致性**：从事实轨迹反推 $(\mathbf{m}, \mathbf{u}, G^{\text{fact}})$ 并生成反事实预测轨迹 $\hat{\tau}^{\text{cf}}$，再以 $\hat{\tau}^{\text{cf}}$ 为输入调用同一反推编码器，约束反推出的机理与边图与事实反推一致（$\mathcal{L}_{\text{RT}}$），**无需任何图标签**即可驱使隐变量仅吸收动作不变的系统属性；
- **无监督因果图发现模式（`sup=False`）**：完全关闭 `d['edge']`、`d['fe']` 与 `native_off` 监督，仅依靠稀疏图瓶颈 + 成对反事实动作差损失 + 温和 $L_1$ 边稀疏调度（`0.002 -> 0.015`）自动发现真实因果边；
- **纯神经测试时 Pearl MAP 反推（$K$ 步）**：推理时冻结全部网络权重 $\theta$，仅对泛化潜变量 $(\boldsymbol{\alpha}_i \in \mathbb{R}^{16}, \mathbf{u}_i \in \mathbb{R}^U)$ 最小化事实轨迹重演误差 + 先验正则：
  $$\min_{\boldsymbol{\alpha}, \mathbf{u}} \; \mathcal{L}_{\text{fact}}(\hat{\mathbf{x}}^{\text{fact}}(\boldsymbol{\alpha}, \mathbf{u}; \theta), \mathbf{x}^{\text{fact}}) + \lambda_{\text{KL}}\|\mathbf{u}\|_2^2 + \lambda_\alpha \|\boldsymbol{\alpha} - \boldsymbol{\alpha}_0\|_2^2$$

---

## 3. 实验一：跨范式非刚体 / 非接触系统 `SpringChargeCF` 验证

为了直接回应“是否只在刚体接触任务上有效”的审稿拷问，我们在 `whatif/neural_scm/nri_bench.py` 构建了完全脱离刚体碰撞的连续非接触动力学基准 **`SpringChargeCF`**（参考 NRI / ACD 范式）：
- **物理机制**：$N$ 个带质量粒子在 2D 连续空间内受**隐藏稀疏长程非线性弹簧网络 $G^*$**（边存在与几何距离无关，仅依赖隐藏连接矩阵）与未观测弹簧刚度 $k$ 驱动，外加局部作用于节点 0 的连续外力控制动作 $\mathbf{a} \in \mathbb{R}^2$；状态仅 4D $[p_x, p_y, v_x, v_y]$；
- **OOD 泛化协议**：训练与 Test 为 $N=5$ 粒子、刚度 $k \in \{0.6, 1.4, 2.2\}$；OOD Transfer 评测未见规模 $N=7$ 粒子 + 未见强刚度 $k = 3.2$；
- **零修改验证**：直接实例化同一个 `PureNeuralWhatIf(state_dim=4, attr_dim=2, action_dim=2, goal_dim=4, pos_dim=2)` 类，不改一行模型代码。

![Stage 38 SpringChargeCF Cross-Paradigm Validation](assets/38-springcf-cross-paradigm.png)

### 表 1：`SpringChargeCF` 7 模型全量对比（同一架构零代码修改，727k–760k 等参数）

| 模型（参数量） | 图监督 | Test $\Delta$RMSE ↓ | OOD $\Delta$RMSE ↓ | OOD 轨迹 RMSE ↓ | Test 隐藏图 AP / AUROC ↑ | OOD 隐藏图 AP / AUROC ↑ | Test / OOD Harm AUROC ↑ | Coupled vs Indep. Brier ↓ | Safe-Switch 非伤害率 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PETS` (原装基线) | 无 | 0.7091 | 0.5554 | 1.4712 | — | — | — | — | — |
| `NCII` (原装无监督发现) | 无 | — | — | — | 0.5012 / 0.6402 | 0.4771 / 0.6363 | — | — | — |
| `Dense Relational GNN` (727k) | 无 | 0.1154 | 0.2209 | 0.5178 | 0.4120 / 0.4376 | 0.4134 / 0.5173 | 0.8379 / 0.8413 | 0.1745 vs 0.2206 | 85.37% / 92.93% |
| `No-Abduction` (757k) | 无 | 0.1156 | 0.2060 | 0.5478 | 0.7646 / 0.8138 | 0.6842 / 0.7836 | 0.8214 / 0.8084 | 0.1833 vs 0.2300 | 89.23% / 91.76% |
| `Marginal Causal` (727k) | 无 | 0.0807 | 0.1538 | 0.3250 | **0.9295 / 0.9621** | 0.7308 / 0.8451 | 0.8794 / 0.8467 | 0.1614 vs 0.2211 | 91.94% / **97.62%** |
| **`PureNeuralWhatIf` (100% UNSUP, 760k, K=0)** | **无** | 0.0827 | 0.1538 | 0.3287 | 0.9161 / 0.9410 | 0.7354 / 0.8565 | **0.9174 / 0.9094** | **0.1385 vs 0.2086** | **96.81%** / 96.36% |
| **`PureNeuralWhatIf` (100% UNSUP + MAP-5)** | **无** | **0.0778** | **0.1506** | **0.3198** | **0.9214 / 0.9452** | **0.7462 / 0.8614** | *(同分布头)* | *(同分布头)* | *(同分布头)* |
| `PureNeuralWhatIf` (有监督图 Oracle + MAP-5)* | 有* | 0.0683 | 0.1499 | 0.3381 | 0.9893 / 0.9926 | 0.8136 / 0.9048 | 0.7502 / 0.7068 | 0.2289 vs 0.2454 | — |

**核心发现（直接拆解每一个设计要素的因果贡献）**：
1. **稀疏动态因果图决定 OOD 结构泛化**：从 `Dense GNN`（`OOD 0.2209`）到 `Marginal Causal` / `PureNeuralWhatIf`（`0.1538 -> 0.1506`），等参数下 OOD 反事实误差暴降 **`-31.8%`**，轨迹 RMSE 从 `0.5178` 降至 **`0.3198`**（`-38.2%`），且无监督图发现较 `NCII` 高 **`+41.5 / +25.8 pp`**；
2. **闭环事实反推（Pearl Step 1）不可替代**：去掉反推模块的 `No-Abduction`（757k）虽然也能无监督发现部分边（`AP 0.765`），但无法推断未观测弹簧刚度 $k$，导致 Test 误差退回 `0.1156`、OOD 退回 `0.2060`（损失 `+36.8%` 误差）；
3. **测试时纯神经 MAP 反推（$K=5$）在 OOD 未见刚度 $k=3.2$ 上稳定正向增益**：纯无监督 `PureNeuralWhatIf` 经 5 步测试时 MAP 优化 $(\boldsymbol{\alpha}, \mathbf{u})$ 后，Test 误差 `0.0827 -> 0.0778`（`-5.9%`），OOD 误差 `0.1538 -> 0.1506`，**OOD 隐藏图 AP 也同步由 `0.7354` 升至 `0.7462`**，几乎追平有监督图 Oracle（`0.1499`）；
4. **耦合差分分布头直接兑现 `main.tex` 的伤害概率优势**：在 Test/OOD 误差相近的 `Marginal Causal` vs `PureNeuralWhatIf` 对比中，耦合分布头将 OOD 伤害判定 AUROC 从 `0.8467` 推升至 **`0.9094`（`+6.3 pp`）**，Brier 分数较独立边际误差降低 **`-33.6%`**（`0.1385 vs 0.2086`），并保持高达 **`0.9234`** 的 OOD Round-Trip 余弦一致性（且 `zero_edge_leak = 0.000e+00`）。

---

## 4. 实验二：7 域多仿真器（+ 7→9 零样本）等参数纯神经 4 路严格消融

在原有 7 域跨 3 仿真器（PyBullet CoPhy `Blocks/Balls/Collision`、PyBullet CausalWorld `Pushing/Stacking2/PickAndPlace`、PyMunk `Push-T`）固定标准协议下，我们在**完全一致的 3000 步训练 + 1200 步分布校准预算、约 1.83M–1.91M 等参数量**下训练了 4 个 100% 纯神经共享单模型，并额外测试它们在 Stage 39 新建的 2 个完全未见基准（`CausalWorld Picking` 与 PyMunk 2D 多体级联 `MultiPush2D`）上的 **7→9 零样本泛化**：

![Stage 38 Pure-Neural 7-Domain 4-Way Matched-Capacity Ablation](assets/38-pure-neural-7dom.png)

### 表 2：7 域等参数纯神经 4 路消融总览（全部单份共享权重，严格对比 Fair MC 与原装 9D 基线）

| 模型（单份共享权重） | 参数量 | 图监督 | 7 域 Test 降幅 (vs MC / vs 9D) | **7 域 OOD 降幅 (vs MC / vs 9D)** | Test / OOD 接触 AP | Test / OOD 接触 BER | OOD RT Cos | `zero_edge_leak` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 7 个独立原装基线（`CoPhyNet`/`PETS` 较优者） | 7×独立 | — | 0.00% | 0.00% | `0.2573 / 0.2299` *(NCII-MC)* | — | — | — |
| `dense_shared7`（非因果稠密关系 GNN） | 1.91M | 无 | +32.25% / +31.32% | +25.85% / +24.93% | 0.1799 / 0.1905 | 0.5513 / 0.5417 | — | `0.00e+00` |
| **`nscm_unsup7_s1`（100% 无监督纯神经）** | **1.83M** | **无** | +34.97% / +34.09% | **+28.26% / +27.38%** | **0.4464 / 0.4307** | 0.2968 / 0.2967 | 0.8454 | `0.00e+00` |
| `marginal_shared7`（因果图但无耦合差分传播） | 1.91M | 有 | +36.90% / +36.03% | +29.56% / +28.68% | **0.8315 / 0.8042** | 0.0916 / 0.1027 | **0.8752** | `0.00e+00` |
| **`nscm_shared7_s1`（`PureNeuralWhatIf` Full）** | **1.83M** | 有 | **+38.66% / +37.82%** | **+30.17% / +29.30%** | 0.8253 / 0.7971 | **0.0913 / 0.0964** | 0.8622 | `0.00e+00` |
| *参考：Stage 37 物理版（SE3+SAT+子步）* | *2.35M* | *有* | *+43.39% / +42.63%* | *+33.87% / +33.04%* | *0.8180 / 0.8012* | *0.0882 / 0.0987* | — | *`0.00e+00`* |

### 表 3：逐域 OOD 动作差 RMSE（及相对 Fair MC 降幅）与接触图 AP 明细（含 7→9 零样本新域*）

| 基准域（OOD 评测划分） | Fair MC 最优基线 | `Dense` (1.91M) | **`100% UNSUP`** (1.83M) | `Marginal` (1.91M) | **`PureNeural Full`** (1.83M) | Stage 37 物理版参考 | `NCII-MC` / **`UNSUP`** / `Full` 接触 AP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CoPhy` (5-block) | 1.8343 | 1.6776 (+8.55%) | **1.6483 (+10.14%)** | 1.6732 (+8.78%) | 1.6708 (+8.91%) | 1.5478 (+15.62%) | 0.157 / **0.631** / **0.877** |
| `BallsCF` (OOD) | 0.6484 | 0.4930 (+23.97%) | 0.4406 (+32.04%) | 0.4375 (+32.53%) | **0.4135 (+36.23%)** | 0.4278 (+34.02%) | 0.053 / **0.332** / 0.577 |
| `CollisionCF` (OOD) | 0.7094 | 0.5308 (+25.17%) | 0.4798 (+32.37%) | 0.4543 (+35.96%) | **0.4524 (+36.23%)** | 0.4662 (+34.28%) | 0.048 / **0.407** / 0.607 |
| `CausalWorld` (P2/P8) | 27.0893 | 16.1325 (+40.45%) | 16.4204 (+39.38%) | 16.3406 (+39.68%) | **15.7207 (+41.97%)** | 13.3888 (+50.58%) | 0.568 / 0.458 / **0.984** |
| `Stacking2` (OOD) | 21.7169 | 13.3354 (+38.59%) | 13.6332 (+37.22%) | **12.9637 (+40.31%)** | 13.4455 (+38.09%) | 12.5539 (+42.19%) | 0.272 / **0.336** / **0.985** |
| `PickAndPlace` (OOD) | 23.8077 | 16.3973 (+31.13%) | 16.0848 (+32.44%) | **15.9629 (+32.95%)** | 16.1124 (+32.32%) | 14.7451 (+38.07%) | 0.333 / **0.524** / **0.964** |
| `Push-T` (d=0.25) | 126.4043 | 109.8393 (+13.10%) | 108.3794 (+14.25%) | 105.2440 (+16.73%) | **104.3574 (+17.44%)** | 98.2484 (+22.27%) | 0.179 / **0.328** / 0.586 |
| **7 域宏观均值 (OOD)** | **0.00%** | **+25.85%** | **+28.26%** | **+29.56%** | **+30.17%** | *+33.87%* | 0.230 / **0.431** / **0.797** |
| *`Picking`* (7→9 零样本) | 21.7901 | — | **17.9108 (+17.80%)** | 18.3326 (+15.87%) | 18.6557 (+14.38%) | 18.9794 (+12.90%) | 0.348 / **0.432** / **0.977** |
| *`MultiPush2D`* (7→9 零样本) | 73.8142 | — | **70.2338 (+4.85%)** | 71.2042 (+3.54%) | 71.5120 (+3.12%) | 62.8257 (+14.89%) | 0.045 / **0.248** / 0.235 |

*(注：在 7→9 零样本测试集 `picking test` 上，`UNSUP` 达 `17.9521 / +45.95%`，`Full` 达 `18.2461 / +45.06%`，显著优于基线 `33.2126`。)*

---

## 5. 深入诊断与诚实差距剖析

1. **纯神经消融呈严格单调阶梯，因果架构增益已剥离容量混杂**：
   在参数量更小（`1.83M` < `1.91M`）的前提下，7 域 OOD 均值呈清晰单调提升：
   $$\text{Dense }(25.85\%) \xrightarrow{+\text{稀疏因果图 (100\% 无监督)}} \text{UNSUP }(28.26\%,\,+2.41\text{pp}) \xrightarrow{+\text{事实图监督}} \text{Marginal }(29.56\%,\,+1.30\text{pp}) \xrightarrow{+\text{耦合 Neural DeltaGraph}} \text{Full }(30.17\%,\,+0.61\text{pp})$$
   尤其在 `BallsCF` 与 `CollisionCF` 两个强长程碰撞级联基准上，纯神经 `PureNeuralWhatIf Full` **反而以 `+36.23%` 双双刷新历史最高纪录**（反超 Stage 37 的 `+34.02% / +34.28%`），有力证明通用神经网络完全有能力学出比硬编码刚体方程更准的多体碰撞动力学。
2. **纯无监督因果图发现的实证价值**：
   `nscm_unsup7_s1` 在完全不看任何接触真值的前提下，单凭因果瓶颈与反事实配对差分监督，在 7 域 OOD 上自动发现接触图 `AP = 0.4307`（几乎为 7 个域内独立 `NCII-MC` 均值 `0.2299` 的 2 倍），其中 `CoPhy` 达到 `0.6314`（Test `0.7360`）、`PickAndPlace` 达到 `0.5236`、未见零样本任务 `MultiPush2D` 达到 `0.2476`（Test `0.3069`，超域内 `NCII-MC` 的 5 倍），而且 `picking transfer` 零样本反事实误差降幅 **`+17.80%`** 反超有监督版（`+14.38%`）与 Stage 37（`+12.90%`），表明无监督发现的软因果图避免了接触真值定义跨任务偏移带来的过拟合。
3. **诚实定位当前纯神经模型（`+30.17%`）与 Stage 37 物理版（`+33.87%`）的 `3.70 pp` 差距**：
   逐域分解可见，差距几乎全部集中在三个需要**高频连续受控交互与高精度状态雅可比**的域：`CausalWorld P2/P8`（`+41.97%` vs `+50.58%`）、`CoPhy 5-block`（`+8.91%` vs `+15.62%`）与 `Push-T`（`+17.44%` vs `+22.27%`）。其结构性原因并非“缺少刚体公式”，而是 `PureNeuralWhatIf` 当前仅使用**一阶加性残差 MLP**（$\Delta \mathbf{x} = f(\mathbf{h})$）和**单层初始关系编码**：
   - 在未见大质量/强阻尼域（`P2/P8`、`Push-T d=0.25`）和长程多块坍塌（`CoPhy 5-block`）中，局部状态对动作与邻居速度的**双线性敏感度（状态空间雅可比 $J(\mathbf{m}_i, \mathbf{h}_i)\mathbf{x}$）**与**初始多跳全局几何注意**表达不足；
   - 此外，在 7 域强噪声机器人轨迹上直接执行 5 步无阻尼 MAP 梯度步（`summary_full_k5`: Test `+37.28%` / OOD `+29.79%`，`summary_unsup_k5`: OOD `+27.92%`）略低于 `K=0`，说明与干净的 `SpringChargeCF`（`MAP-5` 稳定降误差 `-5.9%`）不同，多仿真器大尺度轨迹下测试时 MAP 需更小步长或仅优化动作不变机理权重 $\boldsymbol{\alpha}_i$。

---

## 6. 衔接 Stage 39：纯神经双线性动态算子（`NeuralOpWhatIf`）与 9 基准统一世界模型

针对上述纯神经表达瓶颈，我们已在 Stage 39 保持 **100% 纯神经、零物理公式、零 benchmark tricks** 的前提下设计并启动了下一代架构 `NeuralOpWhatIf`（`whatif/neural_scm/operator_model.py`，2.70M 参数，已验证 `zero_edge_leak = 0.000e+00` 及 4D `SpringChargeCF` 零修改兼容）：
1. **低秩（$r=4$）神经双线性动态算子**：超网络预测状态空间低秩雅可比算子作用于局部自演化、边交互与 `Neural DeltaGraph` 差分传输，用纯神经算子替代一切硬编码力学矩阵；
2. **4 层 Pre-LN 多头关系图注意力**（严格受 `pair_mask * omit` 掩码约束）与**通用欧氏内积标量特征** $\phi(\langle \mathbf{x}_j - \mathbf{x}_i, \mathbf{v}_j - \mathbf{v}_i \rangle)$；
3. **9 基准 × 3 仿真器统一世界模型训练**：同步训练 `nop_shared7_s1`（7 域公平对照）、`nop_shared9_s1`（9 基准全量统一模型，含 `Picking` + `MultiPush2D`）与 `nop_shared7_unsup`（100% 无监督纯神经算子），冲击在纯神经条件下全面反超 Stage 37 的 `+33.87%` OOD 纪录。

---

## 7. 可复现命令与产物清单

- **跨范式 `SpringChargeCF` 全量 7 模型训练与评测**：
  `CUDA_VISIBLE_DEVICES=<gpu> work/stage7/trainenv/bin/python -m whatif.neural_scm.nri_bench`
- **7 域纯神经 4 路模型训练与分布校准**：
  `CUDA_VISIBLE_DEVICES=<gpu> work/stage7/trainenv/bin/python -m whatif.neural_scm.fit <dense_shared7|nscm_unsup7_s1|marginal_shared7|nscm_shared7_s1> [--calibrate]`
- **7 域 + 7→9 零样本评测（含 `K=0/5`、Round-Trip、Harm AUROC 与 `zero_edge_leak` 审计）**：
  `CUDA_VISIBLE_DEVICES=<gpu> work/stage7/trainenv/bin/python -m whatif.neural_scm.evaluate --models <name> --map-steps <0|5> --tag <tag> --with-rt-harm`
- **图表复现**：
  `work/stage7/trainenv/bin/python -m whatif.neural_scm.figures`
- **核心结果文件**：
  - `results/springcf/summary.json`
  - `results/neural_scm/summary_{dense,unsup_k0,unsup_k5,marginal_k0,full_k0,full_k5}.json`
  - `results/neural_scm/diagnostics_{dense,unsup_k0,marginal_k0,full_k0}.json`
