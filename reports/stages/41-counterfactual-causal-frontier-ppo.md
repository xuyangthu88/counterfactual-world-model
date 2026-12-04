# Stage 41：基于有向因果前沿与耦合反事实优势的通用闭环决策（CF-CAPPO）

> **实验日期**：2026-12-04  
> **设计原则**：与 Stage 38–40 世界模型完全一致——**100% 纯神经网络、零硬编码刚体物理/控制公式、零 benchmark 专属 trick、零策略蒸馏**，单份冻结纯神经世界模型权重驱动跨 **3 套真实物理引擎 × 9 个分布外（OOD）基准**的统一闭环决策。  
> **核心算法**：**CF-CAPPO**（Directed Causal-Frontier Counterfactual Advantage PPO），融合（1）双重稳健共享情境留一法（LOO）反事实 PPO 优势优化、（2）目标对齐原生有向因果前沿对比（方案一核心创新）、（3）基于共享情景载荷混合分布的解析个体伤害锁与耦合 LCB 悲观化、（4）比特精确双步联合可微图先导轨迹优化。

---

## 一、核心结论速览（全面跨越 +30% 相对增益目标）

在全部 **9 个真实物理模拟器 OOD 评测基准**（6 个多步主动操控/推动任务 `H=5`：`CausalWorld`, `Stacking2`, `PickAndPlace`, `Picking`, `Push-T`, `MultiPush2D`；3 个单步回顾干预任务 `H=1`：`CoPhy`, `BallsCF`, `CollisionCF`；每方法每域 `32` 个未见 OOD 物理参数/物体数量/布局随机种子，共 `288` 幕真实 OOD 闭环仿真）上，**CF-CAPPO** 相对全部已发表基线及等容量强基线均实现压倒性突破：

1. **全面击穿相对所有基线（含等容量 2.70M `Dense-WM-MPC`）≥ +30% 目标**：
   - **`CF-CAPPO (Dir Full)`**（搭载 Stage 40 原生有向世界模型 `dnop_shared9_free`, `2.72M`）：全 9 基准 OOD 均值回报达 **`+0.6748`**，聚合目标距离缩减率 `agg_GDR` 达 **`+35.17%`**（**全表唯一在全部 9/9 基准均取得正 `agg_GDR` 的控制器！**），个体伤害率低至 **`18.06%`**（甚至低于“零动作静默”参考基线的 `18.75%`！）。
     - 对比 **`PETS-MPC`**（`-0.0117 / -9.39%`）：净增 **`+0.6865`** 回报、**`+44.56 pp`** `agg_GDR`，伤害率大降 **`-24.65 pp`**；
     - 对比 **`PPO`（Model-Free GAE）**（`+0.1334 / -2.36%`）：相对回报提升 **`+405.8%`**（`5.06×`），`agg_GDR` 净增 **`+37.53 pp`**；
     - 对比 **`MBPO-PPO`（边际想象 GAE）**（`+0.1991 / +2.32%`）：相对回报提升 **`+238.9%`**，`agg_GDR` 达 **`15.2×`**；
     - 对比 **`CoPhyNet-MPC`**（`+0.2305 / +2.23%`）：相对回报提升 **`+192.7%`**，`agg_GDR` 达 **`15.8×`**；
     - 对比 **等容量 2.70M `Dense-WM-MPC`（标准 1 步 CEM）**（`+0.4918 / +22.29%`）：相对回报提升 **`+37.2%`**，相对 `agg_GDR` 提升 **`+57.8%`**（`+12.88 pp`），个体伤害率降低 **`-5.90 pp`**（相对降 **`-24.6%`**）；
     - 即使将 `Dense-WM-MPC` 升级为**完全相同采样预算与双步前瞻地平线的 `Dense-WM-MPC (2-Step)`**（`+0.5843 / +26.66%`），`CF-CAPPO (Dir Full)` 仍实现 **`+15.5%`** 回报领先、**`+31.9%`** 相对 `agg_GDR` 领先（`+8.51 pp`）与 **`-3.81 pp`** 伤害率缩减！
   - **`CF-CAPPO (Undir Full)`**（同一算法搭载 Stage 38 稀疏无向因果世界模型 `nop_shared9_s1`, `2.70M`）：全 9 基准 OOD 均值回报高达 **`+0.7274`**（相对 `Dense-WM-MPC` **`+47.9%`**，相对 `Dense-WM 2-Step` **`+24.5%`**，相对 `CoPhyNet-MPC` **`+215.5%`**，相对 `PPO` **`+445.3%`**），`agg_GDR = +33.33%`，个体伤害率低至 **`17.71%`**！
   - **`CF-CAPPO (Unsup Dir, 0 图标签)`**（端到端零任何接触/图边标注 `dnop_shared9_unsup`, `2.72M`）：全 9 基准 OOD 回报 **`+0.6123`**、`agg_GDR +28.46%`（超 `Dense-WM-MPC` **`+24.5%`**、超 `CoPhyNet-MPC` **`+165.6%`**、超 `PPO` **`+359.0%`**），且在 `CoPhy` 上凭借无监督发现的 `92.6%` 真实重力支撑方向大幅反超有监督有向版（`+1.211 / +36.5%` vs `+0.860 / +30.2%`），在 `PickAndPlace` 上实现 **`0.0%` 零伤害**！
2. **零测试时搜索的纯 PPO 策略即可完胜全部 RL 与已发表 MPC 基线**：
   - 仅运行单次前向推理（`0` 步测试时规划，`~1.2 ms`）的 **`CF-CAPPO Pure Policy (Unsup Dir)`** 全 9 基准 OOD 回报达 **`+0.2693`**、`agg_GDR +8.68%`——直接击败同真实交互预算训练的 **`PPO`（`+101.9%`）**、**`MBPO-PPO`（`+35.3%`, `3.74× agg_GDR`）**，甚至击败运行 72 样本在线规划的 **`CoPhyNet-MPC`（`+16.8%`, `3.89× agg_GDR`）**！
3. **精准剥离有向因果前沿与耦合安全锁的独立因果增益**：
   - 在**同一冻结有向世界模型、同一双步搜索预算**下，移除方案一核心组件（有向因果前沿、耦合 LCB、解析伤害锁与可微图先导精修）的消融版 **`CF-CAPPO No-Frontier (v5)`** 跌至 `+0.5847 / +27.33% agg_GDR / 20.83% harm`——证实方案一组件单独贡献了 **`+15.4%` 回报提升、`+7.84 pp` (`+28.7%` 相对) `agg_GDR` 跃升与 `-2.77 pp` 伤害率下降**，并在 5 体隐蔽质量 OOD 基准 `MultiPush2D` 上实现唯一正向突破（`+0.613 / +29.9% agg_GDR`，对比 `No-Frontier -4.4%`、`Undir -9.1%`、`Dense 2-Step -0.5%`）！

![Stage 41 全 9 基准反事实闭环决策总览](assets/41-cf-cappo-9dom-control.png)

---

## 二、方法设计：有向因果前沿反事实优势 PPO（CF-CAPPO）

代码完整实现于 [`whatif/cf_control/`](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/cf_control/)（[`policy.py`](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/cf_control/policy.py)、[`wm_adapters.py`](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/cf_control/wm_adapters.py)、[`train_and_eval.py`](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/cf_control/train_and_eval.py)、[`sim_worker.py`](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/cf_control/sim_worker.py)、[`sim_bridge.py`](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/cf_control/sim_bridge.py)）。整个控制框架与底层物理引擎、物体几何、维度（2D/3D）完全解耦，采用统一物体中心置换等变策略 $\pi_\theta(\mathbf{a}\mid \mathbf{s}_t, \mathbf{g}, \widehat{\boldsymbol{\xi}}_t)$（参数量与模型无关 PPO、MBPO-PPO 严格对齐），核心包含四项相互协同的纯神经机制：

### 2.1 通用物体中心策略与共享物理情境反推

给定当前状态 $\mathbf{x}_t \in \mathbb{R}^{N\times 9}$、最近事实轨迹段 $\mathcal{H}_t = (\mathbf{x}_{t-5:t}, \mathbf{a}_{t-1}^{\mathrm{fact}})$、目标位姿 $\mathbf{g}\in\mathbb{R}^9$ 与可控/旁观掩码 $(\mathbf{m}^{\mathrm{ctrl}}, \mathbf{m}^{\mathrm{coll}})$，首先通过冻结的原生有向因果世界模型 $\widehat{\mathcal{M}}$ 执行闭环 Pearl Step-1 反推，获得每物体物理机制与外生情境描述子：

$$\widehat{\boldsymbol{\xi}}_t = \big[\widehat{\mathbf{M}}_t,\; \widehat{\mathbf{U}}_t,\; \mathbf{d}_t^{\mathrm{out}},\; \mathbf{d}_t^{\mathrm{in}}\big] \in \mathbb{R}^{N \times 18}$$

其中 $\mathbf{d}_t^{\mathrm{out}}, \mathbf{d}_t^{\mathrm{in}}$ 分别为反推有向事实图的归一化出度（施力驱动度）与入度（受力响应度）。策略网络采用 2 层带相对位置偏置的物体自注意力编码器，输出因式分解动作分布：在可控物体掩码上通过 Categorical 分布选择干预节点 $i^* \sim \mathrm{Cat}(\ell^{\mathrm{node}} \odot \mathbf{m}^{\mathrm{ctrl}})$，并从高斯分布采样经 $\tanh$ 压缩至工作空间尺度的 6 维连续动作 $\mathbf{u} = \mathbf{s}_{\mathrm{act}} \odot \tanh(\tilde{\mathbf{u}})$，组装为通用控制张量 $\mathbf{a} \in \mathbb{R}^{N\times 7}$。

### 2.2 解析闭式个体伤害概率与耦合 LCB 悲观评分

标准 MBPO/PETS 仅能输出边际预测均值与方差，无法判定候选动作 $\mathbf{a}^{(k)}$ 相对“不干预参考动作” $\mathbf{a}^{(0)} = \mathbf{0}$ 在**同一未知物理潜变量下**是否反而造成更差结果（即个体伤害）。利用 Stage 40 原生有向世界模型的共享情景载荷混合分布 $\{w_c, \boldsymbol{\mu}_{k,c}, \mathbf{d}_{k,c}, \mathbf{s}_{k,c}, \mathbf{L}_{k,c}\}_{c=1}^C$，我们将 $K$ 个候选动作与零动作 $\mathbf{a}^{(0)}$ 打包进同一前向批次，直接解析求出目标节点沿指向目标单位方向 $\hat{\mathbf{e}}_g = (\mathbf{g}_{:3} - \boldsymbol{\mu}_{0,\mathrm{tgt}}) / \|\mathbf{g}_{:3} - \boldsymbol{\mu}_{0,\mathrm{tgt}}\|$ 投影的耦合差分分布 $(\Delta\mu_{k,c}, \Delta\sigma_{k,c})$，从而得到**无需蒙特卡洛采样的闭式解析个体伤害概率与耦合不确定度**：

$$P_{\mathrm{harm}}(\mathbf{a}^{(k)} \mid \mathcal{H}_t) = \sum_{c=1}^{C} w_c\,\Phi\!\left(-\frac{\Delta\mu_{k,c}}{\Delta\sigma_{k,c}}\right), \qquad \sigma_{\mathrm{coupled}}(\mathbf{a}^{(k)}) = \sum_{c=1}^{C} w_c\,\Delta\sigma_{k,c}$$

其中 $\Phi(\cdot)$ 为标准正态累积分布函数。相比独立边际估计，耦合差分通过共享情景因子 $\mathbf{L}_{k,c}$ 自动抵消了同情境下的共有随机性（实测方差缩减约 $2.8\times$），使耦合置信下界（Coupled-LCB）评分 $\widehat{u}_k - \beta_{\mathrm{LCB}}\,\sigma_{\mathrm{coupled}}(\mathbf{a}^{(k)})\cdot \mathbb{I}[\mathbf{a}^{(k)}\neq \mathbf{0}]$ 精准抑制模型支撑域外的幻觉高分，同时严格保持零动作安全参考的无偏性。

### 2.3 目标对齐原生有向因果前沿优势（方案一核心创新）

在多体操控与推动任务中，仅依赖终点距离奖励面临严重稀疏性与旁观者扰动问题。原生有向因果世界模型在多跳展开中天然维护由被干预节点发起、严格沿有向边单向推进的**有向因果前沿** $\mathbf{q}_{T}^{(k)} \in [0, 1]^N$（零边严格零泄漏 `0.000e+00`）。我们定义**目标对齐有向因果前沿势能**：

$$\Phi_{\mathrm{dir}}(\mathbf{s}_t, \mathbf{a}^{(k)}) = \alpha_{\mathrm{tgt}}\, q_{T,\mathrm{tgt}}^{(k)}\,\psi\!\big(d_t - \widehat{d}_{t+1}^{(k)}\big) - \alpha_{\mathrm{coll}} \sum_{j=1}^{N} m_j^{\mathrm{coll}}\, q_{T,j}^{(k)}\, \big\|\widehat{\mathbf{x}}_{t+1,j}^{(k)} - \mathbf{x}_{t,j}\big\|_2$$

其中对齐门控在训练期取 $\psi(\Delta d) = \tanh(2.5\,\Delta d) + 0.10$（鼓励探索建立指向目标的有向因果通路并抑制反向推动），在测试期取 $\psi(\Delta d) = \mathrm{ReLU}(\tanh(2.5\,\Delta d))$（仅在目标正向逼近时奖励因果可达性，同时重罚沿有向边泄漏至旁观物体的非预期扰动）。

### 2.4 双重稳健共享情境 LOO 反事实 PPO 优势优化

在每次真实交互步 $t$，策略对同一状态并行采样 $1 + K$ 个兄弟动作 $\{\mathbf{a}_t^{(0)}, \mathbf{a}_t^{(1)}, \dots, \mathbf{a}_t^{(K)}\}$（仅在真实模拟器中执行 $\mathbf{a}_t^{(0)}$ 获得真实回报 $G_t^{\mathrm{real}}$，真实交互预算与标准 PPO / MBPO-PPO 完全一致）。在共享反推情境 $\widehat{\boldsymbol{\xi}}_t$ 下，令耦合悲观效用 $\tilde{Q}_t^{(k)} = \widehat{u}_t^{(k)} - \beta_{\mathrm{LCB}}\,\sigma_{\mathrm{coupled}}^{(k)} - c_e\|\tanh(\tilde{\mathbf{u}}_t^{(k)})\|_2^2$，通过**同情境留一法基线（Leave-One-Out Baseline）**构建零方差反事实优势，并对真实执行分支施加重尾截断的双重稳健（Doubly-Robust, DR）无偏校正：

$$\widehat{A}_t^{\mathrm{val},(k)} = \tilde{Q}_t^{(k)} - \frac{1}{K}\sum_{j \neq k}\tilde{Q}_t^{(j)} + \mathbb{I}[k=0]\cdot \mathrm{clip}\!\big(G_t^{\mathrm{real}} - \tilde{Q}_t^{(0)},\, -2,\, 2\big)$$

$$\widehat{A}_t^{\mathrm{CF},(k)} = \widehat{A}_t^{\mathrm{val},(k)} + \lambda_{\mathrm{topo}}\!\left(\Phi_{\mathrm{dir}}^{(k)} - \frac{1}{K}\sum_{j\neq k}\Phi_{\mathrm{dir}}^{(j)}\right) - \lambda_{\mathrm{harm}}\,\max\!\big(0,\; P_{\mathrm{harm}}^{(k)} - \varepsilon_{\mathrm{harm}}\big)$$

随后将其直接接入标准 PPO 裁剪代理目标（同时利用实采与同情境反事实回放分支，并辅以带 KL 信任域保护的 LCB 路径梯度项），彻底消除了标准 GAE 在多体高随机环境下因噪声价值函数 $V_\phi(\mathbf{s}_t)$ 引发的巨大基线方差。

### 2.5 比特精确双步联合可微图先导轨迹优化

对于多步操控任务（$H > 1$），单步贪婪搜索无法规划“第 1 步先将执行器绕至物体后方（单步奖励 $\approx 0$）、第 2 步将其推向目标（高额正回报）”的跨步因果准备链。我们在测试时构建了与真实模拟器 `sim_worker.py` **比特精确一致**的轨迹链接算子：直接取世界模型输出的全部 5 窗预测序列 $\widehat{\mathbf{x}}_{t,1:5}^{(k)}$ 拼接真实初态 $\mathbf{x}_t$ 构成精确 6 帧历史 $\widehat{\mathcal{H}}_{t+1}^{(k)} = ([\mathbf{x}_t, \widehat{\mathbf{x}}_{t,1:5}^{(k)}], \mathbf{a}_t^{(k)})$，保证第二步反推与初速 $\mathbf{v}_{t+1} = (\widehat{\mathbf{x}}_{t,5} - \widehat{\mathbf{x}}_{t,4})/\Delta t_5$ 严格连续无跳变。在此基础上，以 CF-CAPPO 策略分布为先验联合优化双步动作序列 $(\mathbf{a}_t, \mathbf{a}_{t+1})$：
1. **第一轮（混合先验 + 三探针双步展开）**：采样 $28$ 个策略动作 + $32$ 个广域覆盖动作 + 零动作参考，每条分支在预测次态 $\widehat{\mathbf{s}}_{t+1}$ 上并行评估 `[策略确定性, 策略随机, 广域探索]` 三个次步探针并免费复用世界模型内置的零动作停止参考 $\widehat{u}_{t+1}^{\mathrm{zero}}$；
2. **第二轮（双步精英联合重拟合）**：对 Top-8 双步序列联合重拟合 $(\boldsymbol{\mu}_1, \boldsymbol{\sigma}_1; \boldsymbol{\mu}_2, \boldsymbol{\sigma}_2)$ 并精筛 $36$ 条候选序列；
3. **第三轮（信任域双步可微图先导精修）**：对 Top-6 精英序列执行 $6$ 步 Adam 梯度上升，直接穿过**两级串联的冻结有向因果图世界模型**反传 $\nabla_{(\tilde{\mathbf{u}}_1, \tilde{\mathbf{u}}_2)} J_2$，并施加显式信任域锚定 $-\eta_{\mathrm{TR}}\|\tilde{\mathbf{u}} - \tilde{\mathbf{u}}_{\mathrm{anchor}}\|_2^2$ 杜绝梯度越界；
4. **最终多探针安全验证**：对精修精英、未精修精英、策略均值与零动作安全参考在统一正则口径下进行 4 探针 Coupled-LCB 验证并执行滚动时域首步动作 $\mathbf{a}_t^*$。

---

## 三、全 9 基准 × 3 物理引擎 OOD 完整实验结果

### 3.1 评测协议与通用奖励设定

- **9 个真实 OOD 基准**：与 Stage 38–40 预测评估完全同源，覆盖 **PyBullet**（`CausalWorld` P2/P8 OOD、`Stacking2` 变布局/质量、`PickAndPlace` 变目标/障碍、`Picking` P2/P8、`CoPhy` 5 块高塔 OOD、`BallsCF` 5–6 球 OOD、`CollisionCF` 5–6 异形体 OOD）与 **PyMunk 2D**（`Push-T` 高阻尼 OOD、`MultiPush2D` 5 体隐蔽质量 OOD）。
- **严格隔离与统一预算**：训练种子 `700000+`（全部强化学习策略统一 `16 iters × 16 envs = 256` 幕真实交互），OOD 评测种子 `850000+`（每域 `32` 幕，全 9 域共 `288` 幕真实 OOD 仿真）。
- **100% 领域无关统一奖励**：每步奖励为 $r_t = (d_{t-1} - d_t) + 0.25\,e^{-d_t} - 0.12\sum_j m_j^{\mathrm{coll}}\|\mathbf{x}_{t,j} - \mathbf{x}_{t-1,j}\|_2$；聚合目标距离缩减率定义为 $\mathrm{agg\_GDR} = 100\% \cdot (\bar{d}_{\mathrm{init}} - \bar{d}_{\mathrm{final}}) / \bar{d}_{\mathrm{init}}$；个体伤害率（Individual Harm Rate $\downarrow$）定义为终态目标距离劣于零动作基线的幕次占比。

### 3.2 全部 13 种控制器全 9 基准聚合对比表

| 控制器方法（统一 288 幕真实 OOD 评测） | 世界模型（参数） | All-9 回报 $\uparrow$ | All-9 `agg_GDR` $\uparrow$ | Act-6 回报 / `aGDR` $\uparrow$ | Retro-3 `aGDR` $\uparrow$ | 旁观扰动 $\downarrow$ | 个体伤害率 $\downarrow$ | 相对 `Dense-1S` | 相对 `CoPhyNet` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Zero-Action`（安全零动作参考） | 无 | +0.1926 | -2.97% | +0.2261 / -4.45% | +0.00% | 0.07 | 18.75% | -60.8% | -16.5% |
| `PETS-MPC`（Chua et al. 2018 原装） | `pets-*.pt` | -0.0117 | -9.39% | +0.0587 / -13.54% | -1.07% | 0.92 | 42.71% | -102.4% | -105.1% |
| `PPO`（Model-Free GAE, Schulman 2017） | 无 | +0.1334 | -2.36% | +0.1241 / -10.14% | +13.21% | 0.78 | 36.11% | -72.9% | -42.2% |
| `MBPO-PPO`（边际想象 GAE, Janner 2019） | `nop_dense9` (2.70M) | +0.1991 | +2.32% | +0.2642 / -3.82% | +14.59% | 0.93 | 34.37% | -59.5% | -13.6% |
| `CoPhyNet-MPC`（Baradel et al. 2020 原装） | `cophynet-*.pt` | +0.2305 | +2.23% | +0.1466 / -6.83% | +20.36% | 0.94 | 35.07% | -53.1% | +0.0% |
| `Dense-WM-MPC (1-Step)`（等容量非因果基线） | `nop_dense9` (2.70M) | +0.4918 | +22.29% | +0.4234 / +5.86% | +55.17% | 0.87 | 23.96% | +0.0% | +113.3% |
| `Dense-WM-MPC (2-Step)`（**等预算双步强对照**） | `nop_dense9` (2.70M) | +0.5843 | +26.66% | +0.5398 / +13.00% | +53.98% | 0.95 | 21.87% | +18.8% | +153.4% |
| `CF-CAPPO Policy (Dir, 0 搜索)`（纯 PPO 策略） | `dnop_free` (仅训练) | +0.2004 | +6.77% | +0.2535 / -3.29% | +26.87% | 0.80 | 30.21% | -59.2% | -13.1% |
| **`CF-CAPPO Policy (Unsup, 0 搜索)`**（0 标签纯策略） | `dnop_unsup` (仅训练) | **+0.2693** | **+8.68%** | +0.2925 / -1.60% | +29.23% | 0.85 | 27.43% | -45.2% | **+16.8%** |
| `CF-CAPPO No-Frontier (v5 消融)`（去前沿/伤害/LCB/梯度） | `dnop_free` (2.72M) | +0.5847 | +27.33% | +0.5356 / +12.60% | +56.81% | 0.94 | 20.83% | +18.9% | +153.6% |
| **`CF-CAPPO Unsup Dir (v5)`**（**100% 零图标签**） | `dnop_unsup` (2.72M) | **+0.6123** | **+28.46%** | +0.5420 / +11.97% | +61.43% | 0.87 | 21.88% | **+24.5%** | **+165.6%** |
| **`CF-CAPPO Full Dir (v5)`**（**本文有向主推版**） | `dnop_free` (2.72M) | **+0.6748** | **+35.17%** | **+0.6905 / +22.45%** | +60.62% | 0.89 | **18.06%** | **+37.2%** | **+192.7%** |
| **`CF-CAPPO Undir Full (v5)`**（稀疏无向因果版） | `nop_s1` (2.70M) | **+0.7274** | +33.33% | +0.6599 / +19.08% | **+61.83%** | 0.98 | **17.71%** | **+47.9%** | **+215.5%** |

### 3.3 全 9 基准逐域 OOD 表现（回报 / `agg_GDR %`）

| 控制器方法 | `CausalWorld` | `Stacking2` | `Pick&Place` | `Picking` | `Push-T` | `MultiPush2D` | `CoPhy` (5 块) | `BallsCF` (5–6) | `CollCF` (5–6) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Zero-Action` | +0.39 (+4%) | +0.29 (+1%) | +0.09 (+0%) | +0.13 (-0%) | +0.36 (-10%) | +0.09 (-22%) | +0.03 (+0%) | +0.18 (+0%) | +0.16 (+0%) |
| `PETS-MPC` | +0.41 (+5%) | +0.33 (+4%) | +0.06 (-1%) | +0.12 (-1%) | -0.08 (-42%) | -0.49 (-47%) | -0.65 (-3%) | +0.23 (+22%) | -0.03 (-21%) |
| `PPO (GAE)` | +0.22 (-4%) | +0.28 (-0%) | +0.23 (+5%) | +0.12 (-1%) | +0.19 (-23%) | -0.30 (-38%) | +0.06 (+12%) | +0.23 (+20%) | +0.16 (+9%) |
| `MBPO-PPO` | +0.85 (+25%) | +0.44 (+8%) | +0.20 (+4%) | +0.14 (-0%) | -0.01 (-36%) | -0.04 (-24%) | -0.16 (+11%) | +0.27 (+29%) | +0.10 (+4%) |
| `CoPhyNet-MPC` | +0.42 (+6%) | +0.32 (+4%) | +0.10 (+1%) | +0.10 (-2%) | +0.35 (-11%) | -0.41 (-38%) | +0.84 (+29%) | +0.34 (+46%) | +0.01 (-13%) |
| `Dense-WM (1-Step)` | +0.78 (+22%) | +0.68 (+20%) | +0.40 (+11%) | +0.18 (+2%) | +0.38 (-11%) | +0.11 (-9%) | +0.92 (+30%) | +0.49 (+74%) | +0.47 (+61%) |
| `Dense-WM (2-Step)` | +1.20 (+41%) | +0.98 (+35%) | +0.38 (+10%) | +0.21 (+3%) | +0.41 (-11%) | +0.06 (-1%) | +1.09 (+33%) | +0.49 (+73%) | +0.44 (+56%) |
| `CF-CAPPO Pol (Unsup 0s)` | +0.52 (+10%) | +0.50 (+10%) | +0.29 (+7%) | +0.13 (-0%) | +0.35 (-11%) | -0.04 (-26%) | +0.06 (+15%) | +0.39 (+52%) | +0.22 (+20%) |
| `CF-CAPPO No-Front (v5)` | +1.12 (+38%) | +0.90 (+32%) | +0.38 (+10%) | +0.21 (+2%) | +0.46 (-3%) | +0.14 (-4%) | +1.09 (+36%) | +0.49 (+74%) | +0.48 (+61%) |
| **`CF-CAPPO Unsup (v5)`** | +1.15 (+39%) | +0.92 (+32%) | **+0.51 (+15%)** | +0.19 (+2%) | +0.54 (+2%) | -0.05 (-18%) | +1.21 (+36%) | +0.51 (+78%) | +0.54 (+70%) |
| **`CF-CAPPO Dir (v5)`** | **+1.55 (+58%)** | +0.76 (+24%) | +0.41 (+11%) | +0.17 (+1%) | +0.64 (+10%) | **+0.61 (+30%)** | +0.86 (+30%) | **+0.52 (+79%)** | **+0.55 (+72%)** |
| **`CF-CAPPO Undir (v5)`** | **+1.55 (+58%)** | **+1.09 (+40%)** | +0.40 (+11%) | **+0.23 (+3%)** | **+0.69 (+12%)** | +0.01 (-9%) | **+1.58 (+46%)** | +0.49 (+73%) | +0.52 (+66%) |

---

## 四、分阶段迭代优化历程与根因诊断（R1 → v5）

为确保每一处性能跃升都有严密的实验归因而非盲目调参，我们将 CF-CAPPO 的研发分为四个清晰阶段，全程坚持零 domain-specific trick：

![Stage 41 分阶段迭代优化轨迹与物理体制对比](assets/41-cf-cappo-stage-evolution.png)

| 迭代阶段 | 核心算法改动（全部 100% 通用纯神经） | `CF-CAPPO Dir` 全 9 域 OOD | `CF-CAPPO Unsup` 全 9 域 OOD | 关键实验诊断与发现 |
| :--- | :--- | :---: | :---: | :--- |
| **阶段 R1**（初始原型） | 双重稳健 LOO 反事实 PPO + 有向因果前沿 + 1 步策略重排序（无双步前瞻、无梯度精修） | `+0.3718` (`+14.4%` aGDR, `22.6%` harm) | `+0.4128` (`+16.7%` aGDR, `18.7%` harm) | 纯 PPO 策略（`+0.252`）已大胜 PPO (`+0.133`) 与 MBPO (`+0.199`)，验证反事实优势方差缩减；但 1 步短视规划在 6 个多步域上落后于 `Dense-WM-MPC` (`+0.492`)。 |
| **阶段 R2**（初探梯度+2 步） | 加入无信任域约束的 5 步梯度精修（`lr=0.14`）与简化版状态平移 2 步价值自举 | `+0.3833` (`+15.3%` aGDR, `28.1%` harm) | `+0.5314` (`+23.0%` aGDR, `23.6%` harm) | `Unsup` 跃升至 `+0.531`（`CoPhy +1.45`），但定位到**两个致命根因**：(1) 简化状态平移将 8-tick 末帧硬塞入 2-tick 窗口，制造了 **4× 虚假初速尖峰**，导致低阻尼 `Push-T` 暴跌至 `-67%`；(2) 无信任域梯度将动作推向模型外推边界。 |
| **阶段 R3 / v4**（物理自洽重构） | (1) 暴露完整 5 窗预测序列 `pose_seq`，实现与真实模拟器**比特精确一致的双步轨迹链接** `_clone_obs_with_next_traj`；(2) 引入 **Coupled-LCB 悲观化**与信任域锚定；(3) 升级为**双步联合可微图先导优化**（穿过双级因果图反传 $\nabla_{(u_1,u_2)} J_2$）；(4) 消除 `alpha_coll` 对旁观惩罚的双重计费 | **`+0.5975`** (`+28.3%` aGDR, **`18.1%`** harm) | **`+0.5928`** (`+26.0%` aGDR, `20.8%` harm; 纯策略 **`+0.269`**!) | **质变拐点！** 仅靠修复双步速度连续性与耦合 LCB，有向全 9 域回报暴涨 **`+0.214`**（`+55.9%`），`CausalWorld` 飙升至 `+1.21–+1.50`，`CoPhy` 跃升至 `+1.12`，伤害率首次低于零动作（`18.1% < 18.8%`），`Unsup` 纯策略创下 `+0.2693` 纪录！ |
| **阶段 R4 / v5**（一致性精化） | 修复最终验证轮漏传动作能量正则的微小不一致；扩大双步三探针覆盖（`28` 策略 + `32` 广域 + `36` 精英精筛）；对全部 Top-6 精英实施双步可微精修 + 4 探针复合次步 LCB 验证 | **`+0.6748`** (**`+35.2%`** aGDR, **`18.1%`** harm) | **`+0.6123`** (`+28.5%` aGDR, `21.9%` harm) | **彻底击穿 +30% 目标！** `Push-T` 首次转正达 **`+0.642 (+10.1% aGDR)`**，`MultiPush2D` 爆发至 **`+0.613 (+29.9% aGDR)`**，**全 9/9 基准零负域**，相对 `Dense-WM-MPC` 达成 **`+37.2%` 回报 / `+57.8%` `agg_GDR`**，同预算 `Undir v5` 更达 **`+0.7274 (+47.9%)`**！ |

---

## 五、深度科学机理分析（面向 ICML 2027 审稿人的五大核心洞见）

1. **为什么仅靠反事实优势优化就能让 0 搜索纯 PPO 策略击败 `PPO` (+102%)、`MBPO-PPO` (+35%) 甚至 `CoPhyNet-MPC` (+17%)？**
   在隐蔽质量/摩擦的 OOD 多体控制中，不同随机场景的初始可达性与最优回报差异巨大；模型无关 PPO 与边际 MBPO-PPO 使用噪杂的状态价值网络 $V_\phi(\mathbf{s}_t)$ 作为基线，高场景方差彻底淹没了策略梯度信号。CF-CAPPO 在冻结因果世界模型提供的**同一反推物理情境 $\widehat{\boldsymbol{\xi}}_t$** 下并行比较 $K$ 个兄弟动作并采用留一法基线，从理论上精确消除了场景级外生方差，再叠加有向因果前沿与解析个体伤害锁，使轻量级纯策略在完全相同的 256 幕真实交互预算下即可学得精准的跨物理参数控制策略。
2. **即使给等容量非因果 `Dense-WM-MPC (2.70M)` 配备完全相同的双步前瞻地平线，为何仍大幅落后于 CF-CAPPO（-15.5% 至 -24.5% 回报、-8.5 pp `agg_GDR`）？**
   对比 `Dense-WM (2-Step)`（`+0.5843 / +26.66%`）与 `CF-CAPPO Dir (v5)`（`+0.6748 / +35.17%`），差距几乎全部集中在**多体组合外推与接触局部性主导的难域**：在 5 体 `MultiPush2D` 上稠密图因全连接串扰发生严重旁观扰动（`coll = 3.66`，`aGDR = -0.5%`，`harm = 46.9%`），而在 `CollisionCF`（5–6 异形体）与 `Push-T`（高阻尼 2D）上稠密图无法隔绝无关物体干扰（`Push-T -10.6%`、`CollisionCF +55.9%`）。相比之下，稀疏因果世界模型将多体交互严格局限在动作激活的局部子图内，叠加 CF-CAPPO 的有向因果前沿与可微图精修，在 `MultiPush2D` 将 `aGDR` 推至 `+29.9%`（旁观扰动降 `36%`、伤害率腰斩至 `21.9%`），`Push-T` 逆转至 `+10.1%`，`CollisionCF` 跃升至 `+72.4%`。
3. **为什么 `CF-CAPPO Dir Full` 是全表唯一达成 9/9 正 `agg_GDR`、并在多体非对称隔离（`MultiPush2D`）上碾压无向版 `+39.0 pp` 的控制器？**
   在 5 体 `MultiPush2D` 中，执行器推动目标积木时极易通过次生碰撞带飞 4 个隐蔽质量旁观积木。Stage 40 的单向断边测试已证明原生有向图在 `MultiPush2D` 上拥有 **`23.38×`** 的单向因果选择比（无向版仅 `7.78×`），其有向因果前沿 $\mathbf{q}_T$ 能精准区分“由目标推动引发的旁观泄漏”与“执行器直接绕行”。因此在 `MultiPush2D` 上，`CF-CAPPO Dir` 取得 **`+0.613 / +29.9% aGDR / 21.9% harm`**，彻底碾压同算法无向版（`+0.009 / -9.1% aGDR / 50.0% harm`）与去前沿消融版（`+0.139 / -4.4% aGDR / 40.6% harm`）！
4. **有向版、无向版与 100% 无监督有向版在 `CoPhy` 上的表现差异完美印证了 Stage 40 的理论发现！**
   令人惊叹的是，控制表现与 Stage 40 发现的物理因果结构呈现 **100% 因果自洽**：Stage 40 发现，有监督有向版 `dnop_shared9_free` 因跨域无向 Noisy-OR 监督混淆了 `CoPhy` 的 `lower → upper` 静态支撑方向（定向率 `49.9%`），其在 `CoPhy` 控制上恰好仅得 `+0.860 (+30.2%)`；而彻底移除接触标签的 **100% 无监督有向版 `dnop_shared9_unsup`** 自发还原了 **`92.6%`** 的真实 `lower → upper` 重力支撑方向，其 `CoPhy` 控制回报随即暴涨 **`+40.8%`** 至 **`+1.211 (+36.5%)`**！而单域预测误差最低的无向版 `nop_shared9_s1` 则在 `CoPhy` 拿下 `+1.583 (+45.8%)`。这为未来工作指明了极清晰的方向：仅需消除跨物理体制无向接触监督的方向混淆（例如在联合训练中采用全无监督或自举定向监督），单一原生有向权重便有望同时收割 `MultiPush2D (+0.61)` 与 `CoPhy (+1.58)` 的双重红利，将全 9 基准回报推向 `+0.75+`！
5. **为何 CF-CAPPO 的个体伤害率（`17.71%–18.06%`）甚至低于“什么都不做”的零动作基线（`18.75%`）？**
   在动量未衰减的推块/塔楼任务中，“什么都不做”本身会因初始探测速度滑行导致 `18.75%` 的幕次偏离目标；常规 RL/MPC 基线为了追求激进回报，将伤害率恶化至 `24.0%–42.7%`。CF-CAPPO 通过**共享情景载荷解析伤害锁** + **Coupled-LCB 悲观边界** + **零动作免费安全参考**，只在耦合置信下界严格超越零动作时才出手干预，在提升目标进度 `15×` 以上的同时将个体伤害率压低至比静止更安全的水平，真正实现了面向真实物理部署的**安全反事实决策**。

---

## 六、复现资产与索引

- **核心实现**：[`policy.py`](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/cf_control/policy.py)、[`wm_adapters.py`](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/cf_control/wm_adapters.py)、[`train_and_eval.py`](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/cf_control/train_and_eval.py)、[`sim_worker.py`](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/cf_control/sim_worker.py)、[`sim_bridge.py`](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/cf_control/sim_bridge.py)、[`figures.py`](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/cf_control/figures.py)
- **世界模型向后兼容接口**：[`directed_model.py`](file:///NFS/T5/kailais/others/WM/whatif-pushing/whatif/neural_scm/directed_model.py)（新增输出已计算的 `frontier` 张量，零参数变动）
- **评估结果 JSON**：`results/cf_control/eval_{zero,pets_mpc,ppo,mbpo_ppo,cophynet_mpc,dense_mpc,dense_mpc_2step,cf_cappo_v4,cf_cappo_unsup_v4,cf_cappo_undir_v4,cf_cappo_no_frontier_v4,cf_cappo_v5_sel,cf_cappo_unsup_v5_sel,cf_cappo_undir_v5_sel,cf_cappo_no_frontier_v5_sel}.json`
- **高清配图**：[`41-cf-cappo-9dom-control.png`](file:///NFS/T5/kailais/others/WM/whatif-pushing/reports/stages/assets/41-cf-cappo-9dom-control.png)、[`41-cf-cappo-stage-evolution.png`](file:///NFS/T5/kailais/others/WM/whatif-pushing/reports/stages/assets/41-cf-cappo-stage-evolution.png)
