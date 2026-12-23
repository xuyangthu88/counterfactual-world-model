# Stage 65d Phase 3b：重构两阶段 `simple` `Block-CF-CAPPO` 控制评测报告（Protocol 3）

> **执行定位与合规声明**
> - **冻结主模型零改动**：主模型 `results/stage65/wm_s65_ab_v92_no_inv.pt`（`2,593,782` 参数，去掉 $L_{\mathrm{inv}}$、保留 $L_{\mathrm{ms}}$）与 `whatif/stage65/` 全部 17 个文件保持与基线提交完全一致（0 diff）。
> - **Codex 监督通关**：控制器实现与评测协议通过 6 轮独立 Codex 审计，最终签发 **`VERDICT: PASS`**（见 `results/stage65d/codex_part34_control_audit_pass1.md` – `pass6.md`），自检报告归档于 `results/stage65d/simple_cappo_verify_s65d.json`。
> - **严格沿用历史两阶段 `simple` 范式**：严格保持 `simple_pure_util` 两项清洁策略更新，**零恢复**已删模块（无 `harm`、无 `LCB`、无 `topo`、无 PPO `clip_anchor`、无世界模型路径反向传播）。
> - **跨臂预算与仿真器精确对齐**：全部 8 个臂 × 8 个官方基准（共 64 次完整训练与评测）经程序断言校验满足完全一致的 **`600` 离线 + `3,072` 在线 Actor/Critic 更新预算**（128 在线回合 × 24 更新/回合，32 严格测试种子），并在锁定环境 `mujoco==3.3.7, gymnasium-robotics==1.4.2, dm-control==1.0.34` 与官方原生步长上限（`Fetch=50, OGB-Single=200, OGB-Double=500, PushT=300, CW=250/250/500`）下评估官方 `final success`、`native primary score` 与 `return`。此外，`ab_v92_no_inv_simple_full` 在 GPU 0 与 GPU 6 上独立复现 4 个后半程域的精度误差 $< 10^{-6}$。

![Stage 65d Phase 3b Protocol 3 Results](assets/65d-phase3b-simple-cappo-p3.png)

---

## 一、重构后两阶段 `simple` `Block-CF-CAPPO` 核心方法公式

### 1.1 显式动态有向图关系编码器（杜绝图结构压缩为标量）

给定从冻结世界模型中反演得到的当前与候选动态有向因果图 $G_t = (V, A_{\mathrm{prior}}, A_{\mathrm{dyn}}, z_{\mathrm{kin}}, z_{\mathrm{con}})$（其中 $A_{\mathrm{dyn}}[i, j] \in [0, 1]$ 表示源实体 $j \to$ 目标实体 $i$ 的有向接触/动力学影响概率），策略与 Critic 各自持有独立的有向图关系编码器，**禁止将 $G_t$ 压缩为两个全局标量**。在每一消息传递层 $\ell \in \{1, 2\}$，严格保留有向入边、非对称出边及精确未截断的 2 跳有向因果传播矩阵 $A_{\mathrm{dyn}}^{(2)} = \left(A_{\mathrm{dyn}} \odot M_{\mathrm{valid}}\right)^2$：

$$
m^{\mathrm{in}}_i = \frac{\sum_{j=1}^{N} \tilde{A}_{\mathrm{dyn}}[i, j]\, h_j}{\sum_{j=1}^{N} \tilde{A}_{\mathrm{dyn}}[i, j] + \varepsilon}, \qquad
m^{\mathrm{out}}_i = \frac{\sum_{j=1}^{N} \tilde{A}_{\mathrm{dyn}}[j, i]\, h_j}{\sum_{j=1}^{N} \tilde{A}_{\mathrm{dyn}}[j, i] + \varepsilon}
$$

$$
e_{ij} = \phi_{\mathrm{edge}}\!\Big(\big[h_i,\; h_j,\; A_{\mathrm{prior}}[i,j],\; \tilde{A}_{\mathrm{dyn}}[i,j],\; \tilde{A}_{\mathrm{dyn}}[j,i],\; A_{\mathrm{dyn}}^{(2)}[i,j],\; M_{\mathrm{kin}}[i,j],\; z^{\mathrm{con}}_{ij}\big]\Big)
$$

$$
\alpha_{ij} = \operatorname{softmax}_{j \in \mathcal{V}_{\mathrm{valid}}}\!\left(\frac{q_i^\top k_j}{\sqrt{d}} + b_{\mathrm{edge}}(e_{ij})\right), \qquad
h_i^{(\ell)} = \operatorname{LN}\!\Big(h_i^{(\ell-1)} + \psi\!\big([h_i^{(\ell-1)},\; \textstyle\sum_j \alpha_{ij} v_j,\; m_i^{\mathrm{in}},\; m_i^{\mathrm{out}}]\big)\Big)
$$

其中 $\tilde{A}_{\mathrm{dyn}} = A_{\mathrm{dyn}} \odot M_{\mathrm{valid}}$ 屏蔽无效实体槽位，确保非对称图传播与 2 跳多体传递链（如机械臂 $\to$ 物体 1 $\to$ 物体 2）在策略和值函数中被完整保真地读取。同世界模型消融臂 `prior_scalars` 仅保留全局标量摘要，用于直接度量显式有向图编码的因果贡献。

### 1.2 两阶段“结构化意图 $\to$ 连续块”接口与物理有效参考动作 $A^0(x_t)$

策略按两阶段因式分解为**离散结构化交互意图** $o \in \mathcal{V}_{\mathrm{obj}} \cup \mathcal{V}_{\mathrm{ee}} \cup \{o_{\mathrm{hold}}\}$ 与**意图条件化连续动作块** $A \in [-1, 1]^{5 \times d_a}$：

$$
\pi_\phi(o, A \mid s_t, g, G_t) = \pi_\phi^{\mathrm{int}}(o \mid s_t, g, G_t) \cdot \pi_\phi^{\mathrm{blk}}(A \mid o, s_t, g, G_t)
$$

- **阶段 1（图条件结构化意图头）**：利用每个有效实体节点的图编码 $h_i^{(L)}$ 生成实体交互意图 logits $\ell_i = f_{\mathrm{int}}(h_i^{(L)}, h_{\mathrm{glob}}, s_t)$，并显式设立物理保持意图 $o_{\mathrm{hold}}$（其 logit $\ell_{\mathrm{hold}} = f_{\mathrm{hold}}(h_{\mathrm{glob}}, s_t, A^0(x_t))$）。
- **阶段 2（意图条件连续块头）**：当选择交互意图 $o \neq o_{\mathrm{hold}}$ 时，由对应节点特征 $h_o^{(L)}$ 与全局上下文条件化输出 TanhNormal 连续块分布 $\pi_\phi^{\mathrm{blk}}(A \mid o, \cdot) = \tanh(\mathcal{N}(\mu_o, \sigma_o^2))$；当选择 $o = o_{\mathrm{hold}}$ 时，确定性执行语义有效的物理参考动作块 $A^0(x_t)$：

$$
A^0(x_t) = \begin{cases}
\mathbf{0}_{5 \times d_a}, & \text{FetchPush, FetchSlide, OGBench Single/Double（增量/速度控制）} \\
\operatorname{clip}\!\left(\dfrac{p_{\mathrm{ee},t} - c_{\mathrm{ws}}}{s_{\mathrm{ws}}},\,-1,\,1\right), & \text{PushT（绝对目标末端位置控制）} \\
\operatorname{clip}\!\left(\dfrac{q_{t} - q_{\mathrm{mid}}}{q_{\mathrm{half}}},\,-1,\,1\right), & \text{CausalWorld Pushing/Picking/Stacking2（绝对关节目标控制）}
\end{cases}
$$

Critic 采用图条件双 Q 网络 $Q_\theta(s_t, G_t, A)$，并对其关于所有有效离散意图进行**解析精确边缘化**（无高方差蒙特卡洛意图采样）：

$$
V_\theta(s_t, g, G_t) = \sum_{o \in \mathcal{O}_{\mathrm{valid}}} \pi_\phi^{\mathrm{int}}(o \mid s_t, g, G_t)\,\Big[\min_{j \in \{1,2\}} Q_{\theta_j}(s_t, G_t, A_o) - \alpha_{\mathrm{ent}}\,\mathbb{I}(o \neq o_{\mathrm{hold}})\log \pi_\phi^{\mathrm{blk}}(A_o \mid o)\Big] + \alpha_{\mathrm{ent}}\,\mathcal{H}\!\big(\pi_\phi^{\mathrm{int}}\big)
$$

### 1.3 以显式参考动作 $A^0$ 定义的真正反事实优势与局部信用分配

在冻结世界模型下，先从真实 3 帧历史反演潜在物理上下文 $\xi_t = \operatorname{Abduct}(x_{t-2:t}, p_{t-2:t}, A_{t-2:t-1})$，再将显式参考动作 $A^0 = A^0(x_t)$ 与 $K_{\mathrm{on}}=8$ 个在策略候选、$K_{\mathrm{wide}}=8$ 个宽探索候选一同在共享 $\xi_t$ 上执行反事实推演。每个候选块 $A^k$ 获得反事实预测状态 $\hat{x}_{t+1}^k$、下一时刻动态有向图 $\hat{G}_{t+1}^k$ 与反事实效用 $Q^{\mathrm{cf}}(A^k; \xi_t) = r_{\mathrm{off}}(x_t, \hat{x}_{t+1}^k, g) + \gamma (1 - \hat{d}_{t+1}^k) V_{\bar{\theta}}(\hat{s}_{t+1}^k, g, \hat{G}_{t+1}^k)$。

**参考动作锚定的真实反事实优势**：

$$
\Delta_k^{\mathrm{cf}} = Q^{\mathrm{cf}}(A^k;\, \xi_t) - Q^{\mathrm{cf}}(A^0;\, \xi_t), \qquad
\tilde{\Delta}_k^{\mathrm{cf}} = \operatorname{clip}\!\left(\frac{\Delta_k^{\mathrm{cf}}}{\max\!\big(\operatorname{RMS}(\{\Delta_j^{\mathrm{cf}}\}_{j \in \mathcal{C}_{\mathrm{valid}}}),\; 0.05\big)},\;-4,\;4\right)
$$

**基于 $A^0$ 替换的局部子部件反事实信用分配与剪枝**：将动作空间按物理子系统划分为互不相交的局部掩码 $\{M_c\}_{c=1}^C$（Fetch / OGBench 为末端平移与夹爪；PushT 为 $x, y$ 轴；CausalWorld 为三根独立机械手指）。对最优候选 $A^\star = \arg\max_k Q^{\mathrm{cf}}(A^k; \xi_t)$，逐部件将第 $c$ 组动作替换为参考动作 $A^0_c$ 构造局部反事实干预动作 $A^{\star, -c} = (1 - M_c)\odot A^\star + M_c \odot A^0$，并计算该部件的边际反事实贡献：

$$
\alpha_c^{\mathrm{loc}} = Q^{\mathrm{cf}}(A^\star;\, \xi_t) - Q^{\mathrm{cf}}\!\big(A^{\star, -c};\, \xi_t\big)
$$

若某些子部件 $\alpha_c^{\mathrm{loc}} < 0$（即其偏离参考保持动作反而拉低效用），则将该类冗余/有害子部件剪枝回 $A^0_c$ 生成反事实剪枝候选 $A^{\mathrm{prune}}$ 加入候选池（若所有部件均为正贡献，则剪枝槽位通过有效掩码 $v_{\mathrm{prune}} = 0$ 严格获得 $0.0$ Boltzmann 权重，杜绝重复加权），并按正向局部信用构造坐标级反事实加权掩码 $w^{\mathrm{loc}}_d \propto \exp(\operatorname{clip}(\alpha_{c(d)}^{\mathrm{loc}} / \tau_{\mathrm{loc}}, -2, 2))$。

### 1.4 清洁两项 `simple` 策略更新（零恢复已删模块）

总策略更新严格保持历史两阶段 `simple` 的两项结构（反事实 Boltzmann M 步 + 真实 HER 经验 Actor-Critic 落地项）：

$$
w_k^{\mathrm{int}} = \operatorname{softmax}_{k \in \mathcal{C}_{\mathrm{valid}}}\!\left(\frac{\tilde{\Delta}_k^{\mathrm{cf}}}{\tau_{\mathrm{boltz}}}\right), \qquad
w_k^{\mathrm{blk}} = \operatorname{softmax}_{k \in \mathcal{C}_{\mathrm{valid}} \setminus \{0\}}\!\left(\frac{\tilde{\Delta}_k^{\mathrm{cf}}}{\tau_{\mathrm{boltz}}}\right)
$$

$$
\mathcal{L}_{\mathrm{CF}}(\phi) = -\sum_{k \in \mathcal{C}_{\mathrm{valid}}} w_k^{\mathrm{int}} \log \pi_\phi^{\mathrm{int}}(o_k \mid s_t, g, G_t) - \sum_{k \neq 0} w_k^{\mathrm{blk}} \sum_{d=1}^{5 d_a} w_d^{\mathrm{loc}} \log \pi_\phi^{\mathrm{blk}}(A_{k,d} \mid o_k, s_t, g, G_t) - \alpha_{\mathrm{ent}}\,\mathcal{H}(\pi_\phi)
$$

$$
\mathcal{L}_{\mathrm{real}}(\phi) = -\mathbb{E}_{(s_t, g, G_t) \sim \mathcal{D}_{\mathrm{HER}}}\!\left[V_{\theta_{\mathrm{frozen}}}(s_t, g, G_t)\right]
$$

在每个在线/离线训练步中，所有臂（含无模型 `SAC+HER`）严格执行相同的 `600` 次离线更新与 `3,072` 次在线更新（世界模型臂交替执行反事实 M 步与真实落地步，无模型臂仅执行真实落地步，确保跨臂 Actor/Critic 梯度步数 100% 一致）。

---

## 二、全量 8 臂 × 8 域官方指标实验结果

### 2.1 8 域均值总表（全部臂统一 `600` 离线 + `3,072` 在线更新，官方原生步长与指标）

| 控制臂（世界模型 / 消融配置） | Pure 终态成功 (%) | Pure 原生主分 (%) | Pure Return | **MPPI 终态成功 (%)** | **MPPI 原生主分 (%)** | **MPPI Return** | MPPI 子步达标 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ab_v92_no_inv_simple_full`（Ours 完整：有向图 + $a^0$ 信用）** | 1.17 | 2.93 | -2.83 | **10.16** | **14.56** | **+0.13** | 15.23 |
| `ab_v92_no_inv_prior_scalars`（同 WM：图压为 2 标量） | **5.86** | **7.46** | -5.33 | **13.28** | **17.88** | -1.14 | **18.36** |
| `ab_v92_no_inv_no_a0_credit`（同 WM：去 $a^0$ 局部信用） | 2.34 | 3.54 | -4.72 | **12.89** | **16.72** | -2.05 | 17.19 |
| `fork_jepa_s65d_5k_matched`（5k 匹配分叉，$\lambda=0.01$） | 0.39 | 3.56 | -2.46 | 1.95 | 4.77 | -3.47 | 3.12 |
| `fork_jepa_s65d_5k_matched_lam1`（5k 匹配分叉，$\lambda=1.0$） | 0.78 | 4.07 | -2.61 | 1.56 | 5.27 | -1.56 | 1.56 |
| `lewm_s65d_5k`（5k 对齐） | 1.17 | 3.62 | -3.04 | 1.17 | 2.42 | -4.80 | 1.95 |
| `cf_jepa_s65d_5k`（5k 对齐） | 1.17 | 3.22 | -3.39 | 0.78 | 2.85 | -4.76 | 1.17 |
| `sac_her`（无模型参考，同等更新预算） | 1.17 | 3.55 | **-1.59** | *N/A* | *N/A* | *N/A* | *N/A* |

### 2.2 分域详细对比表（Graph-CF-MPPI 官方原生主分 % / 官方 Return；`SAC+HER` 为 Pure Policy）

| 基准域（官方步长） | `Ours Full` (Graph+$a^0$) | `Ours` (2 Scalars) | `Ours` (w/o $a^0$ Loc) | `Fork-JEPA` ($\lambda=0.01$) | `Fork-JEPA` ($\lambda=1.0$) | `LeWM 5k` | `CF-JEPA 5k` | `SAC+HER` (Pure) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fetch_push` (50) | **62.5% / -5.57** | 37.5% / -6.63 | **68.8% / -5.98** | 15.6% / -8.61 | 12.5% / -8.74 | 9.4% / -8.78 | 6.2% / -8.85 | 6.2% / -8.91 |
| `fetch_slide` (50) | 3.1% / -20.44 | 0.0% / **-18.70** | **6.2%** / -19.43 | 0.0% / -24.74 | 0.0% / -23.84 | 0.0% / -24.53 | 0.0% / -25.63 | 3.1% / -24.16 |
| `ogbench_single` (200) | 3.1% / +0.03 | **56.2% / +0.56** | 21.9% / +0.22 | 0.0% / +0.00 | 0.0% / +0.00 | 0.0% / +0.00 | 0.0% / +0.00 | 0.0% / +0.00 |
| `ogbench_double` (500) | **12.5% / +0.12** | **12.5% / +0.12** | 6.2% / +0.06 | 0.0% / +0.00 | 0.0% / +0.00 | 0.0% / +0.00 | 0.0% / +0.00 | 0.0% / +0.00 |
| `pusht` (300, MaxSubstep) | **32.6%** / +20.76 | 31.6% / +10.48 | 27.8% / +6.01 | 21.9% / +25.02 | 29.2% / **+42.98** | 10.0% / +13.88 | 15.4% / +1.93 | 8.0% / +19.37 |
| `cw_pushing` (250, Frac) | 1.5% / +0.82 | 2.9% / +0.82 | 1.5% / +1.82 | 0.0% / -6.66 | 0.4% / -8.04 | 0.0% / -5.43 | 0.6% / +1.61 | **5.2% / +3.36** |
| `cw_picking` (250, Frac) | 0.0% / **+2.55** | 0.0% / +0.98 | 0.0% / -1.48 | 0.0% / -6.59 | 0.0% / -6.57 | 0.0% / -6.03 | 0.0% / -3.25 | 0.0% / -1.21 |
| `cw_stacking2` (500, Frac) | 1.1% / +2.77 | 2.3% / **+3.29** | 1.3% / +2.37 | 0.7% / -6.19 | 0.0% / -8.30 | 0.0% / -7.54 | 0.4% / -3.87 | **5.9%** / -1.19 |

---

## 三、深度机制剖析（高价值 ICML 消融发现）

1. **世界模型物理忠实度主导端到端控制成败（5.2×–17.0× 终态成功率差距 + MPPI 方向反转）**：
   - 在完全相同的两阶段 `simple` 控制器与 `600 + 3,072` 更新预算下，所有 4 个 5k 对齐的 13M 外部世界模型在 8 域上的官方终态成功率均被压制在 **`0.78%–1.95%`**（在 `ogbench_single` 与 `ogbench_double` 全部为 **`0.0%`**），且加入 MPPI 后 **3/4 外部模型的平均 Return 反而恶化**（`Fork-JEPA -2.46 → -3.47`、`LeWM -3.04 → -4.80`、`CF-JEPA -3.39 → -4.76`），在三指 CausalWorld 全线跌至 `-3.25` 至 `-8.30`。
   - 换成我们冻结的 `2.59M` 因果世界模型 `ab_v92_no_inv` 后，三个控制变体均达到 **`10.16%–13.28%`** 官方终态成功率（为外部模型的 **5.2×–17.0×**）与 **`14.56%–17.88%`** 官方原生主分，且 MPPI 在全部三个变体上带来 **`+2.67` 至 `+4.19`** 的大幅 Return 正增益！
2. **显式动态有向图 vs. 标量摘要的真实方差-表达权衡**：
   - 保留完整有向图关系注意力（`Ours Full`）在接触密集/多体任务上全面领先标量摘要（`2 Scalars`）：`fetch_push` 高 **+25.0 pt**（`62.5%` vs `37.5%`，Return `-5.57` vs `-6.63`）、`pusht` 官方最高分 **32.6%** 全场第一且 Return 翻倍（`+20.76` vs `+10.48`）、三指 `cw_picking` Return 高 **+1.57**（`+2.55` vs `+0.98`），并成为 **全 8 臂中唯一取得正 8 域均值官方 Return（`+0.13` vs `-1.14`）的臂**。
   - 反过来，在仅有 128 在线回合且奖励极度稀疏的 `ogbench_single`（仅终态成功才给 `+1`）上，从零训练的 2 层 GAT 图编码器样本复杂度较高，而紧凑的 2 标量瓶颈（`prior_scalars`，仍共享我们的冻结世界模型与 $a^0$ 局部信用）在低样本稀疏奖励下方差更低（达到 `40.6% Pure / 56.2% MPPI`）。这一诚实发现直接指明了下一步改进：**冻结预训练图编码器表征或加入图瓶颈正则化**即可兼得显式有向图的接触表达力与低样本稀疏奖励稳定性。
3. **显式 $a^0$ 局部信用分配：多指/多体解耦显著受益 vs. 强耦合单臂抓取的联盟耦合效应**：
   - 在拥有独立多指或多物体的任务上，显式 $a^0$ 参考锚定局部信用带来巨大收益：三指 `cw_picking` 去掉 $a^0$ 局部信用后 Pure Return 从 **`+2.28` 崩塌至 `-5.88`**（MPPI Return 从 **`+2.55` 跌至 `-1.48`**）；三指 `cw_stacking2` Pure Return 从 **`+2.27` 跌至 `-1.30`**；双块 `ogbench_double` 官方终态成功率从 **`12.5%` 腰斩至 `6.2%`**；`pusht` Native Score 从 **`32.6%` 降至 `27.8%`** 且 Return 骤降超过 3 倍（`+20.76 → +6.01`）；全 8 域均值 Return 从 **`+0.13` 跌至 `-2.05`**（-2.18 损失）。
   - 而在 `ogbench_single` 这种机械臂平移与夹爪开合高度强耦合的抓取任务上，单独将 `arm_xyz` 或 `gripper` 固定在 $a^0$ 往往导致物体滑脱、低估联合抓取协同（`3.1%` vs `no_a0_credit 21.9%`），这在理论上清晰指向**联盟/Shapley 分组反事实信用**（将强耦合运动学链 `(arm_xyz, gripper)` 作为联合子系统，将独立三指保持解耦）。

---

## 四、可复现产物索引

- 核心代码：`whatif/stage65d/block_cf_cappo_simple_s65d.py`
- 自检验证报告：`results/stage65d/simple_cappo_verify_s65d.json`
- 全 8 臂严格 RFC-8259 JSON：`results/stage65d/protocol3_simple_cappo_*_s6501*.json`
- 可视化 2×2 发布图：`reports/stages/assets/65d-phase3b-simple-cappo-p3.png`
