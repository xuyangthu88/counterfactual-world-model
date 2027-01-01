# Stage 65o 中文控制阶段快照报告：全 45 项控制器对比（G1 纯 CEM+多头TD vs G2 势能+终态保持 vs C0 原版 9D + L0/ZOH/λ=0 消融）与四单域官方数据覆盖追踪

> **生成时间**：`2027-01-01 22:53:26 +08` | **报告状态**：**控制阶段 45/45 全部完成快照（不等待剩余 WM 训练）**；全部 89 项任务收官后仍由守护队列自动生成并推送最终综合报告 `stage65o_final_ctrl_g1_g2_all_zh.md`
> **固定世界模型**：冻结 `t4_hist6_actor_abd_20k`（文件 SHA-256 `ef124856c3d4ae4d...`，`state_dict` SHA-256 `a91ce306806e8964...`，6 步真实滚动历史，`best_step = 18000`）
> **统一控制预算与种子**：`20,000` 原生环境步/域（`4,000` 价值更新/域），`n_eval = 32`，`P = 128, E = 16, I = 4, H + L <= 5`，`kappa_gate = 0.0`，单种子 `seed = 6501`；45 项总实际训练+评测墙钟 `86.34` GPU·小时
> **论文唯一核心叙事主线**：因果图建立 $\to$ 事实轨迹溯因 $\to$ 根据因果图反事实预测 $\to$ 提升非平滑接触物理过程的反事实预测精度；控制实验严格用于检验更准确反事实物理预测所带来的决策增益。
> **公开 GitHub 归档直链**（仓库 `xuyangthu88/counterfactual-world-model`，分支 `main`）：
> - 本控制快照报告：[stage65o_stage4_ctrl_snapshot_zh.md](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/stage65o_stage4_ctrl_snapshot_zh.md)
> - 阶段一 P2 报告（已补公开链接）：[stage65o_stage1_p2_align_ablate_zh.md](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/stage65o_stage1_p2_align_ablate_zh.md)
> - 全部 45 份控制源 JSON 与核验目录：[reports/stage65o_t4_ablate_sd_ctrl/source_json/](https://github.com/xuyangthu88/counterfactual-world-model/tree/main/reports/stage65o_t4_ablate_sd_ctrl/source_json)
> - 核心控制与数据源码：[ctrl_s65o.py](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/whatif/stage65o_t4_ablate_sd_ctrl/ctrl_s65o.py) · [collect_sd196k_s65o.py](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/whatif/stage65o_t4_ablate_sd_ctrl/collect_sd196k_s65o.py) · [build_ctrl_snapshot_s65o.py](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/whatif/stage65o_t4_ablate_sd_ctrl/build_ctrl_snapshot_s65o.py)

---

## 1. 源码与产物独立核验（G1 去势能与工程 / G2 终态训练评分同步 / CW 原生 9D / 方法来源透明声明）

本节在汇总实测结果前，对 `ctrl_s65o.py`、`ctrl_p3_online_s65m.py`、`official_rewards_s62.py`、`ac_mpc_core_s65f.py` 以及全部 **45/45 份控制源 JSON** 执行了逐项源码与元数据程序校验（核验异常数 = **`0`**）：

| 核验项 | 源码位置与实测元数据校验结果 | 核验结论 | 需透明披露的细微边界 |
|---|---|---|---|
| **① G1 确实去 $\Phi_d$ 与工程** | `ctrl_s65o.py` 中 `family='g1_pure_cem_td'` 分支零调用 `task_potential_s65f`（无自定义手工势能 $\Phi_d$、无 FetchSlide 库仑解析停点、无 CW 张开度势能）；`sampler_mode='cem'`（单峰 $K=1$ 高斯，无 3 分量 GMM）；`use_anchors=False`（全 20/20 臂实测 `anchor_exec_rate = 0.00%`）；`prior=None / n_prior_rollouts=0`（无 AWR 先验）；`any_target_td=False`（无 `Any-max`）；纯在线 `OnlineTDReplayBufferS65O`（无 HER、无离线 $\Phi$ 价值预训）。规划阶段调用 `official_block_reward_and_done_s62_torch`（官方原生步奖励的 5 子步宏块积分/差分复现），在线 TD 目标直接读取 `env.step()` 原始官方回报。 | **全部通过（20/20 臂核验）** | 为与 G2/C0 保持同预算公平对照，G1 仍共享冻结 `t4_hist6` 世界模型、`P=128, E=16, I=4, H+L<=5`、`ActionCodecS65F` 两结线性插值（`beta=2.0` 有色噪声 + 暖启动，CW 严格原生 9D），且 `G1_base` 保留默认保持尾 $L$ 与刹车正则 $\lambda=0.02$（并由 `G1_L0 / G1_zoh / G1_lam0` 完整单因素拆解）。 |
| **② G2 终态训练与评分同步** | **训练侧**：`ctrl_s65o.py` 传入 `any_target=False` 至 `update_critic_and_prior_any_s65m`（`y_targ = y_boot = W_bar(x_{t+n}, g, tau_n)`，彻底移除 `max_{1<=k<=n} S_d`）；且 `TermHoldDualBufferS65O` 在真实目标样本命中 `done[ti+k]==True`（如 PushT 覆盖率 $\ge 0.95$）时精确钳位 `tau_next=0`（触发硬边界 $W(\cdot,0)\equiv S_d$），严格区分早停成功与时限/采集截断。<br>**规划评分侧**：`_score_g2` 在预测到官方早停 `d_h > 0.5` 时冻结后续位姿并置 `tau_e_eff=0`，终态/早停评分为 `0.70 S_d(X_B) + 0.30 mean_win(S_d)`，非终态评分为 `0.75 W_psi(X_B,g,tau_e) + 0.25 mean_win(S_d) + 0.15 Phi_d(X_B,g)`（零 `max_h S_d`、零 `max_h Phi_d`、零 `max(W,S)`）。 | **全部通过（20/20 臂核验）** | 须透明披露：原版对照 `C0_orig_p3_9d` 复用运动加权采样 `DualEpisodeBufferS65M`（50% 运动索引 + 50% 均匀）并在在线阶段启用 `any_target=True`，而 `G2_*` 使用均匀回合采样的 `TermHoldDualBufferS65O`；二者均从同一份隔离离线初始化 `shared_p3_init`（离线阶段 `any_target=False`）出发。 |
| **③ CW 全原生 9D 动作空间** | 全部 27/27 份 CausalWorld P3 源 JSON（9 臂 × 3 CW 域）核验 `cw_centroid_squeeze = False`、`codec_knot_dim = 9`（`blk_param_dim = 18`）、`cw_action_space = 'end_effector_positions_native_9D'`，100% 匹配 CausalWorld `action_mode='end_effector_positions'`、官方 `GraspingPolicy` 与 WM 训练数据。 | **全部通过（27/27 臂核验）** | 明确区分于旧 Stage 65n 4D 质心压缩（`knot_dim=4`）以及 CausalWorld 原论文常用的 `joint_positions` 9D 关节角空间；PushT 的 `Native` 指标为目标面积覆盖率 $\mathrm{clip}(|B\cap G|/|G|/0.95, 0, 1)$，**非多边形 IoU**。 |
| **④ ZOH / L0 / λ=0 非空壳核验** | 全部 10/10 份 `*_zoh` 臂实测评估期 `zoh_ref_active_rate_eval` 介于 **`90.0%–99.0%`**（含相对域 `fetch_slide = 90.0%`，彻底修复旧版 `is_abs` 限制）；全部 10/10 份 `*_L0` 臂实测 `tail_blocks = 0`；全部 10/10 份 `*_lam0` 臂实测 `reg_lambda = 0.0`。 | **全部通过（30/30 消融臂核验）** | 仅回合第 0 步无上一动作 $a_{t-1}$ 时 ZOH 自动回退刹车锚点，故 `fetch_slide`（10 宏块）理论激活率严格为 $9/10 = 90.0\%$。 |

### 1.1 方法来源准确声明（官方原生 vs 外部文献范式 vs 本项目自创改造）

1. **第一组 `G1_pure_cem_td`（标准单峰 CEM-MPC + $M=5$ 多头 $n$ 步 TD 终态价值）**：
   - **诚实来源界定**：CEM（Rubinstein, 1999；在基于模型控制中由 **PETS**, Chua et al., NeurIPS 2018 推广）本身仅是无价值轨迹优化器，并不原生包含在线价值学习；本组将无势能规划与在线终态价值学习规范落实为 **TD-MPC / TD-MPC2**（Hansen et al., ICML 2022 / ICLR 2024）与 **POLO**（Lowrey et al., ICLR 2019）范式，其中 $M=5$ 多头价值集成的「TD 目标随机抽 2 头取小 + 规划取最低 2 头均值」抑制高估机制直接借鉴 **REDQ**（Chen et al., ICLR 2021）与 **TD3**（Fujimoto et al., ICML 2018）。
   - 核心规划评分与多头 TD 目标（折扣 $\gamma = 0.95$，宏块官方奖励 $\hat r_d^{\mathrm{off}}$ 与早停标志 $\hat d_h$，前瞻步 $n = \min(3, \tau_t)$）：

$$
S_{\mathrm{G1}}(\mathbf A_p) = \sum_{h=1}^{B} \gamma^{h-1} \left(\prod_{j=1}^{h-1}(1 - \hat d_j)\right) \hat r_d^{\mathrm{off}}(\hat{\mathbf X}_{h-1}, \hat{\mathbf X}_h, g) + \gamma^B \left(\prod_{j=1}^{B}(1 - \hat d_j)\right) \mathbb{I}[\tau_e > 0]\, \frac{V_{(1)} + V_{(2)}}{2}(\hat{\mathbf X}_B, g, \tau_e)
$$

$$
y_t^{\mathrm{TD}} = \sum_{k=0}^{n-1} \gamma^k r_{t+k}^{\mathrm{off}} + \gamma^n \mathbb{I}[\tau_{t+n} > 0 \wedge \neg d_{t+n}] \min_{m \in \mathcal{I}_2} \bar V_{\theta_m}(\mathbf X_{t+n}, g, \tau_{t+n})
$$

2. **第二组 `G2_phi_termhold`（保留 $\Phi_d$ 与 GMM-CEM v2 + 同步终态保持修正）与对照 `C0_orig_p3_9d`**：
   - **官方原生组件**：单步原生判据 $S_d(\mathbf X, g) \in [0, 1]$ 复现各基准官方几何判据（Fetch 5 cm 阈值、PushT 目标面积覆盖率而非 IoU、CausalWorld 3D AABB 体积交叠率）。
   - **文献借鉴组件**：残差价值 $W_\psi = \mathrm{clip}(\Phi_d + \min(U_1, U_2), 0, 1)$ 借鉴 Residual RL（Silver et al., 2018）、双头取小 TD3（Fujimoto et al., 2018）与有限时域剩余步数 $\tau$ 条件化（Pardo et al., ICML 2018）；后见目标重标注借鉴 HER（Andrychowicz et al., NeurIPS 2017）；弱先验借鉴 AWR（Peng et al., 2019）与 TD-MPC 提案注入；`C0` 的 `Any-max` Bellman 借鉴 Reach-Avoid / HJ 可达性 Bellman（Fisac et al., 2019; Hsu et al., 2021）。
   - **本项目自定义工程构造（明确不包装为外部标准算法）**：稠密几何势能 $\Phi_d$（借鉴 Ng et al., 1999 势能思想，但规划时加 $+0.15\,\Phi_d$ 而非差分塑形）、3 分量软 EM 的 GMM-CEM v2、对称物理锚点竞争、统一对称正则 $J = S - R$，以及 `G2` 同步终态/末窗保持目标（设末窗 $m = \min(2, B)$）：

$$
y_t^{\mathrm{final}} = W_{\bar\psi}(\mathbf X_{t+n}, g, \tau_t - n), \qquad W_{\bar\psi}(\mathbf X, g, 0) \equiv S_d(\mathbf X, g)
$$

$$
S_{\mathrm{G2}}(\mathbf A_p) = \begin{cases} 0.70\, S_d(\hat{\mathbf X}_B, g) + 0.30\, \frac{1}{m}\sum_{j=0}^{m-1} S_d(\hat{\mathbf X}_{B-j}, g), & \tau_e = 0 \text{ 或已预测早停} \\ 0.75\, W_\psi^{\mathrm{final}}(\hat{\mathbf X}_B, g, \tau_e) + 0.25\, \frac{1}{m}\sum_{j=0}^{m-1} S_d(\hat{\mathbf X}_{B-j}, g) + 0.15\, \Phi_d(\hat{\mathbf X}_B, g), & \tau_e > 0 \text{ 且未早停} \end{cases}
$$

---

## 2. 全 45 项控制对比宏平均总表与 4 指标核心对比图（C0 / G1 / G2）

> **口径严正分离**：表内单独列出「4 个二值成功率域 Final 均值（`FetchSlide + CW3`）」与「`PushT` 连续面积覆盖率」，绝不将二值成功与连续覆盖混称为同一成功率。

| 控制臂 | 完成域 | 5 域 Any | 5 域官方 Final | 5 域 Native | 5 域 Return | 4 二值域 Final 均值 | PushT 面积覆盖率 | 平均锚点率 | 评估期 ZOH 激活率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 原版P3(9D) (`C0_orig_p3_9d`) | `5/5` | 26.88% | **8.75%** | **29.51%** | +10.38 | 10.16% | 84.53% | 14.47% | 0.00% |
| G1 纯CEM+TD(基线) (`G1_base`) | `5/5` | 10.00% | **1.88%** | **15.59%** | +22.42 | 2.34% | 63.79% | 0.00% | 0.00% |
| G1 仅L=0 (`G1_L0`) | `5/5` | 15.62% | **3.12%** | **14.40%** | +19.46 | 3.91% | 53.87% | 0.00% | 0.00% |
| G1 仅ZOH (`G1_zoh`) | `5/5` | 11.88% | **2.50%** | **16.30%** | +21.18 | 3.12% | 65.49% | 0.00% | 96.67% |
| G1 仅λ=0 (`G1_lam0`) | `5/5` | 12.50% | **5.00%** | **18.65%** | +22.77 | 6.25% | 64.33% | 0.00% | 0.00% |
| G2 势能+终态(基线) (`G2_base`) | `5/5` | 21.88% | **7.50%** | **28.72%** | +15.62 | 8.59% | 83.95% | 15.00% | 0.00% |
| G2 仅L=0 (`G2_L0`) | `5/5` | 24.38% | **4.38%** | **27.76%** | +12.99 | 4.69% | 78.30% | 7.36% | 0.00% |
| G2 仅ZOH (`G2_zoh`) | `5/5` | 22.50% | **8.12%** | **28.76%** | +13.77 | 9.38% | 76.09% | 6.58% | 96.66% |
| G2 仅λ=0 (`G2_lam0`) | `5/5` | 18.12% | **4.38%** | **29.13%** | +14.73 | 4.69% | 82.87% | 12.99% | 0.00% |

![G1与G2与C0逐域四指标对比](figures/fig6_ctrl_snapshot_g1_g2_c0_4metrics_zh.png)

*图 6：固定冻结 `t4_hist6` 世界模型（CW 全原生 9D，20k 原生步/域，`n_eval = 32`）下，`C0_orig_p3_9d`（紫）、`G1_base`（蓝）与 `G2_base`（青）在 5 个目标域上的完整四指标对比：(a) 官方子步 `Any` 达标率；(b) 官方末步 `Final` 成功率；(c) 官方 `Native` 主分（PushT 为目标面积覆盖率）；(d) 官方回合累计 `Return`。*

### 2.1 历史 Stage 65n（CW 4D 质心压缩）vs Stage 65o `C0_orig_p3_9d`（CW 原生 9D）并列核对

| 物理域 | 动作空间与初始化变化 | Stage 65n 历史 P3 (`Any / Final / Native / Ret`) | Stage 65o `C0_orig_p3_9d` (`Any / Final / Native / Ret`) | 相对 65n 变化 (`Any / Final / Native`) |
|---|---|---|---|---:|
| Fetch滑动 (`fetch_slide`) | 动作空间不变（隔离重置 65o 离线初始化） | 53.12% / 18.75% / 18.75% / -12.24 | 65.62% / 28.12% / 28.12% / -11.86 | `+12.5 / +9.4 / +9.4 pp` |
| PushT推T块 (`pusht`) | 动作空间不变（隔离重置 65o 离线初始化） | 9.38% / 9.38% / 73.19% / +60.30 | 3.12% / 3.12% / 84.53% / +68.11 | `-6.2 / -6.2 / +11.3 pp` |
| CW推动 (`cw_pushing`) | CW 4D质心压缩 → **原生 9D 末端指尖** | 84.38% / 15.62% / 22.34% / +3.67 | 59.38% / 12.50% / 25.19% / -1.88 | `-25.0 / -3.1 / +2.8 pp` |
| CW拾取 (`cw_picking`) | CW 4D质心压缩 → **原生 9D 末端指尖** | 50.00% / 0.00% / 0.00% / +1.63 | 3.12% / 0.00% / 1.34% / -1.39 | `-46.9 / +0.0 / +1.3 pp` |
| CW双块堆叠 (`cw_stacking2`) | CW 4D质心压缩 → **原生 9D 末端指尖** | 3.12% / 0.00% / 8.35% / +0.76 | 3.12% / 0.00% / 8.37% / -1.09 | `+0.0 / +0.0 / +0.0 pp` |

- **CW 4D $\to$ 原生 9D 实测真相**：在固定 `t4_hist6` 世界模型与 `P = 128` 搜索预算下，将 CW 从 4D 质心压缩（`8D`/块）升至原生 9D 末端指尖（`18D`/块）后，`cw_pushing` 的 `Native` 由 `22.3%` 升至 `25.2%`（`+2.9 pp`），但 `Any` 由 `84.4%` 降至 `59.4%`（`-25.0 pp`）；`cw_picking` 的 `Any` 由 `50.0%` 骤降至 `3.1%`（`-46.9 pp`），`Native` 仅从 `0.0%` 微升至 `1.3%`；`cw_stacking2` 维持 `Any 3.1% / Final 0.0% / Native 8.4%`。这再次印证：**裸 9D 在 128 样本 CEM 预算下会因搜索维度翻倍（8D→18D）显著稀释采样密度**，仅切换 9D 并不能自动解锁三指抓取/堆叠。

---

## 3. L0 / ZOH / λ=0 单因素消融对比图与定量增量分析

![L0与ZOH与无正则单因素消融六联图](figures/fig7_ctrl_snapshot_l0_zoh_lam0_ablate_zh.png)

*图 7：分别在第一组 `G1`（上排）与第二组 `G2`（下排）基座上，单因素改变「仅去保持尾 `L=0`」「仅换 `ZOH` 正则（向 $a_{t-1}$）」「仅去正则 $\lambda=0$」在全部 5 个目标域上的 `Native` 主分、`Final` 官方成功率与 `Return` 累计回报完整对比。*

| 单因素消融臂 vs 组基线 | 单一变动因素 | 5 域 Any $\Delta$ | 5 域 Final $\Delta$ | 5 域 Native $\Delta$ | 5 域 Return $\Delta$ | FetchSlide Final $\Delta$ | PushT 覆盖 $\Delta$ | CW3 Native 均值 $\Delta$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `G1_L0` vs `G1_base` | 仅关闭保持尾 ($L=0$) | `+5.62 pp` | `+1.25 pp` | `-1.19 pp` | `-2.96` | `+6.2 pp` | `-9.9 pp` | `-0.8 pp` |
| `G1_zoh` vs `G1_base` | 仅切换 ZOH 正则 (向 $a_{t-1}$) | `+1.87 pp` | `+0.63 pp` | `+0.71 pp` | `-1.24` | `+3.1 pp` | `+1.7 pp` | `-0.4 pp` |
| `G1_lam0` vs `G1_base` | 仅去除正则 ($\lambda=0$) | `+2.50 pp` | `+3.12 pp` | `+3.05 pp` | `+0.35` | `+15.6 pp` | `+0.5 pp` | `-0.3 pp` |
| `G2_L0` vs `G2_base` | 仅关闭保持尾 ($L=0$) | `+2.50 pp` | `-3.12 pp` | `-0.96 pp` | `-2.63` | `-12.5 pp` | `-5.6 pp` | `+4.5 pp` |
| `G2_zoh` vs `G2_base` | 仅切换 ZOH 正则 (向 $a_{t-1}$) | `+0.63 pp` | `+0.63 pp` | `+0.05 pp` | `-1.85` | `+3.1 pp` | `-7.9 pp` | `+1.7 pp` |
| `G2_lam0` vs `G2_base` | 仅去除正则 ($\lambda=0$) | `-3.75 pp` | `-3.12 pp` | `+0.42 pp` | `-0.88` | `-12.5 pp` | `-1.1 pp` | `+5.2 pp` |

### 3.1 核心机制发现（严格基于全部 45 项实测）

1. **核心现象一：G1「高 Return、低 Final/Native」揭示官方稠密奖励与官方成功率的结构性错位**：
   - `G1_base` 的 5 域平均 `Return = +22.42` 全面高于 `G2_base (+15.62)` 与 `C0 (+10.38)`，但其 5 域 `Final (1.88%)` 与 `Native (15.59%)` 却大幅落后（`C0: 8.75% / 29.51%`，`G2_base: 7.50% / 28.72%`）。
   - **逐域拆解原因清晰可见**：
     - **PushT**：`G1_base` 取得 `+109.89` 高回报（`G1_lam0` 达 `+112.75`），远超 `C0 (+68.11)`，却 `Final = 0.0%`、峰值覆盖仅 `63.8%`；原因是 PushT 官方回报为 300 步逐帧覆盖率累加，稳定维持中等覆盖率（~40%–64%）即可累积极高总回报，而达 `0.95` 精细对齐并触发早停反而提前终止步数累加；相反，`G2_base` 兼得高覆盖（`83.9%`）与高保持回报（`+96.28`，较 `C0 +68.11` 提升 **`+28.17`**），直接印证同步终态保持对 PushT 停稳质量的真实增益。
     - **CausalWorld 三域**：`G1_base` 在 `cw_pushing / picking / stacking2` 均收获正回报（`+6.88 / +3.58 / +5.67`），但 `Native` 仅 `3.3% / 0.0% / 1.5%`、`Final` 全为 `0.0%`；而 `C0` 与 `G2_*` 虽呈微负回报（`-4.07 ~ +0.30`），却实际推动方块到达高交叠区（`cw_pushing Native` 达 `21.8%–35.7%`，`cw_stacking2 Native` 达 `11.0%–17.6%`）。原因是 CW 官方稠密奖励中手指靠近与关节速度惩罚权重高，无 $\Phi_d$ 与 HER 的纯 TD 价值在 20k 步内迅速收敛到「手指贴近物体保持静止」的局部正回报极值。
2. **核心现象二：`G2` 相对 `C0` 的利弊权衡与结构瓶颈**：
   - 同步移除 `Any-max` 后，`G2_base` 在 PushT 上将官方回报由 `+68.11` 大幅抬升至 `+96.28`（维持 `83.9%` 高覆盖），`cw_stacking2 Native` 由 `8.4%` 升至 `11.0%`（`G2_lam0` 升至全 9 臂最高 **`17.6%`**），`G2_zoh` 在 FetchSlide 达全 9 臂最高 `Any = 68.8% / Final = 28.1%` 且使 4 二值域 `Final` 均值达 `9.38%`（高于 `G2_base 8.59%`）。
   - 但 `G2_base` 相比 `C0` 的 5 域 `Any` 降 `-5.00 pp`、`Final` 降 `-1.25 pp`（主要来自 `cw_pushing Any 59.4→46.9%, Final 12.5→9.4%` 与 `FetchSlide Final 28.1→25.0%`），且 `cw_picking` 与 `cw_stacking2` 在全部 9 臂中 `Final` 均为 **`0.0%`**。这如实表明：在 9D 末端指尖空间与 20k 步预算下，单靠将目标由 `Any-max` 改为终态保持，虽能改善 PushT 保持稳定度与部分单因素上限（`G2_L0 cw_pushing Native 35.7%`、`G2_lam0 cw_stacking2 Native 17.6%`），但仍不足以独立攻克 CW 三指精细抓取与双块堆叠的 0% `Final` 瓶颈。
3. **核心现象三：L0 / ZOH / λ=0 三项单因素呈现鲜明的任务与控制器交互效应**：
   - **去掉刹车正则（$\lambda = 0$）**：在 **G1** 上全面最强（5 域 `Final +3.12 pp`, `Native +3.06 pp`，其中 **`FetchSlide Final` 从 `9.4%` 跃升至 `25.0%` (+15.6 pp)**，追平 `G2_base`），说明无先验纯 CEM+TD 在弹道击打域上被 $\lambda=0.02$ 刹车正则严重抑制；在 **G2** 上则把 5 域 `Native` 推至全 G2 最高 **`29.13%`**（`cw_pushing 32.0%`、`cw_stacking2 17.6%` 全场最高），但令 `FetchSlide Final` 从 `25.0%` 降至 `12.5%`。
   - **真实 ZOH 正则（正则向 $a_{t-1}$，激活率 90%–99%）**：在 **G2** 上取得最高 G2 `Final = 8.12%` 与最高 G2 4 二值域 `Final = 9.38%`（`FetchSlide Any 68.8% / Final 28.1%`，且将 FetchSlide 锚点率从 `43.8%` 降至 **`0.0%`**；`cw_stacking2 Native` 升至 `15.6%`），在 **G1** 上亦稳步抬升 5 域 `Native (+0.71 pp)` 与 `Final (+0.62 pp)`；但在 PushT 上使 `G2` 覆盖率略降（`83.9% → 76.1%`）。
   - **去保持尾（$L = 0$）**：呈现最剧烈的跨域分化——在需要击打后滑行预测的 `FetchSlide` 上，`G2_L0` 使 `Final` 腰斩（`25.0% → 12.5%`），在 PushT 上令 `G1_L0` 覆盖率骤降 `-9.9 pp`（`63.8% → 53.9%`）、`G2_L0` 降 `-5.6 pp`；但在 **`cw_pushing`** 上，`G2_L0` 将 `Native` 从 `21.8%` 暴涨至全场最高 **`35.7%`（`+13.9 pp`）**，且将 `cw_picking Any` 由 `0.0%` 提升至 **`21.9%`**，直接印证 CW 持续接触操作中硬加静止保持尾 $L=1$ 会引入长时域接触漂移干扰。

---

## 4. 全 45 项控制对比逐域明细表（附全部源 JSON 链接）

| 物理域 | 控制臂 | Any | 官方 Final | Native | Return | 锚点率 | ZOH 激活率 | 保持尾 $L$ / 最大展开 $B$ | 动作维度 | 归档源 JSON |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Fetch滑动 | `C0_orig_p3_9d` | 65.62% | 28.12% | 28.12% | -11.86 | 46.88% | 0.00% | `3/5` | `4D` | [p3_C0_orig_p3_9d_t4_hist6_fetch_slide_on20000_n32_s6501.json](source_json/p3_C0_orig_p3_9d_t4_hist6_fetch_slide_on20000_n32_s6501.json) |
| Fetch滑动 | `G1_base` | 43.75% | 9.38% | 9.38% | -13.93 | 0.00% | 0.00% | `3/5` | `4D` | [p3_G1_base_t4_hist6_fetch_slide_on20000_n32_s6501.json](source_json/p3_G1_base_t4_hist6_fetch_slide_on20000_n32_s6501.json) |
| Fetch滑动 | `G1_L0` | 53.12% | 15.62% | 15.62% | -13.47 | 0.00% | 0.00% | `0/2` | `4D` | [p3_G1_L0_t4_hist6_fetch_slide_on20000_n32_s6501.json](source_json/p3_G1_L0_t4_hist6_fetch_slide_on20000_n32_s6501.json) |
| Fetch滑动 | `G1_zoh` | 46.88% | 12.50% | 12.50% | -14.10 | 0.00% | 90.00% | `3/5` | `4D` | [p3_G1_zoh_t4_hist6_fetch_slide_on20000_n32_s6501.json](source_json/p3_G1_zoh_t4_hist6_fetch_slide_on20000_n32_s6501.json) |
| Fetch滑动 | `G1_lam0` | 56.25% | 25.00% | 25.00% | -11.88 | 0.00% | 0.00% | `3/5` | `4D` | [p3_G1_lam0_t4_hist6_fetch_slide_on20000_n32_s6501.json](source_json/p3_G1_lam0_t4_hist6_fetch_slide_on20000_n32_s6501.json) |
| Fetch滑动 | `G2_base` | 59.38% | 25.00% | 25.00% | -12.56 | 43.75% | 0.00% | `3/5` | `4D` | [p3_G2_base_t4_hist6_fetch_slide_on20000_n32_s6501.json](source_json/p3_G2_base_t4_hist6_fetch_slide_on20000_n32_s6501.json) |
| Fetch滑动 | `G2_L0` | 40.62% | 12.50% | 12.50% | -15.80 | 19.38% | 0.00% | `0/2` | `4D` | [p3_G2_L0_t4_hist6_fetch_slide_on20000_n32_s6501.json](source_json/p3_G2_L0_t4_hist6_fetch_slide_on20000_n32_s6501.json) |
| Fetch滑动 | `G2_zoh` | 68.75% | 28.12% | 28.12% | -12.78 | 0.00% | 90.00% | `3/5` | `4D` | [p3_G2_zoh_t4_hist6_fetch_slide_on20000_n32_s6501.json](source_json/p3_G2_zoh_t4_hist6_fetch_slide_on20000_n32_s6501.json) |
| Fetch滑动 | `G2_lam0` | 46.88% | 12.50% | 12.50% | -12.99 | 41.25% | 0.00% | `3/5` | `4D` | [p3_G2_lam0_t4_hist6_fetch_slide_on20000_n32_s6501.json](source_json/p3_G2_lam0_t4_hist6_fetch_slide_on20000_n32_s6501.json) |
| PushT推T块 | `C0_orig_p3_9d` | 3.12% | 3.12% | 84.53% | +68.11 | 0.62% | 0.00% | `1/5` | `2D` | [p3_C0_orig_p3_9d_t4_hist6_pusht_on20000_n32_s6501.json](source_json/p3_C0_orig_p3_9d_t4_hist6_pusht_on20000_n32_s6501.json) |
| PushT推T块 | `G1_base` | 0.00% | 0.00% | 63.79% | +109.89 | 0.00% | 0.00% | `1/5` | `2D` | [p3_G1_base_t4_hist6_pusht_on20000_n32_s6501.json](source_json/p3_G1_base_t4_hist6_pusht_on20000_n32_s6501.json) |
| PushT推T块 | `G1_L0` | 0.00% | 0.00% | 53.87% | +97.17 | 0.00% | 0.00% | `0/4` | `2D` | [p3_G1_L0_t4_hist6_pusht_on20000_n32_s6501.json](source_json/p3_G1_L0_t4_hist6_pusht_on20000_n32_s6501.json) |
| PushT推T块 | `G1_zoh` | 0.00% | 0.00% | 65.49% | +105.49 | 0.00% | 98.33% | `1/5` | `2D` | [p3_G1_zoh_t4_hist6_pusht_on20000_n32_s6501.json](source_json/p3_G1_zoh_t4_hist6_pusht_on20000_n32_s6501.json) |
| PushT推T块 | `G1_lam0` | 0.00% | 0.00% | 64.33% | +112.75 | 0.00% | 0.00% | `1/5` | `2D` | [p3_G1_lam0_t4_hist6_pusht_on20000_n32_s6501.json](source_json/p3_G1_lam0_t4_hist6_pusht_on20000_n32_s6501.json) |
| PushT推T块 | `G2_base` | 3.12% | 3.12% | 83.95% | +96.28 | 1.20% | 0.00% | `1/5` | `2D` | [p3_G2_base_t4_hist6_pusht_on20000_n32_s6501.json](source_json/p3_G2_base_t4_hist6_pusht_on20000_n32_s6501.json) |
| PushT推T块 | `G2_L0` | 3.12% | 3.12% | 78.30% | +87.33 | 0.52% | 0.00% | `0/4` | `2D` | [p3_G2_L0_t4_hist6_pusht_on20000_n32_s6501.json](source_json/p3_G2_L0_t4_hist6_pusht_on20000_n32_s6501.json) |
| PushT推T块 | `G2_zoh` | 3.12% | 3.12% | 76.09% | +86.31 | 0.94% | 98.30% | `1/5` | `2D` | [p3_G2_zoh_t4_hist6_pusht_on20000_n32_s6501.json](source_json/p3_G2_zoh_t4_hist6_pusht_on20000_n32_s6501.json) |
| PushT推T块 | `G2_lam0` | 3.12% | 3.12% | 82.87% | +89.48 | 0.62% | 0.00% | `1/5` | `2D` | [p3_G2_lam0_t4_hist6_pusht_on20000_n32_s6501.json](source_json/p3_G2_lam0_t4_hist6_pusht_on20000_n32_s6501.json) |
| CW推动 | `C0_orig_p3_9d` | 59.38% | 12.50% | 25.19% | -1.88 | 4.69% | 0.00% | `1/5` | `9D` | [p3_C0_orig_p3_9d_t4_hist6_cw_pushing_on20000_n32_s6501.json](source_json/p3_C0_orig_p3_9d_t4_hist6_cw_pushing_on20000_n32_s6501.json) |
| CW推动 | `G1_base` | 3.12% | 0.00% | 3.25% | +6.88 | 0.00% | 0.00% | `1/5` | `9D` | [p3_G1_base_t4_hist6_cw_pushing_on20000_n32_s6501.json](source_json/p3_G1_base_t4_hist6_cw_pushing_on20000_n32_s6501.json) |
| CW推动 | `G1_L0` | 21.88% | 0.00% | 2.46% | +4.78 | 0.00% | 0.00% | `0/4` | `9D` | [p3_G1_L0_t4_hist6_cw_pushing_on20000_n32_s6501.json](source_json/p3_G1_L0_t4_hist6_cw_pushing_on20000_n32_s6501.json) |
| CW推动 | `G1_zoh` | 12.50% | 0.00% | 0.24% | +4.57 | 0.00% | 98.00% | `1/5` | `9D` | [p3_G1_zoh_t4_hist6_cw_pushing_on20000_n32_s6501.json](source_json/p3_G1_zoh_t4_hist6_cw_pushing_on20000_n32_s6501.json) |
| CW推动 | `G1_lam0` | 6.25% | 0.00% | 1.16% | +4.46 | 0.00% | 0.00% | `1/5` | `9D` | [p3_G1_lam0_t4_hist6_cw_pushing_on20000_n32_s6501.json](source_json/p3_G1_lam0_t4_hist6_cw_pushing_on20000_n32_s6501.json) |
| CW推动 | `G2_base` | 46.88% | 9.38% | 21.77% | -4.07 | 4.56% | 0.00% | `1/5` | `9D` | [p3_G2_base_t4_hist6_cw_pushing_on20000_n32_s6501.json](source_json/p3_G2_base_t4_hist6_cw_pushing_on20000_n32_s6501.json) |
| CW推动 | `G2_L0` | 53.12% | 6.25% | 35.71% | -0.09 | 4.19% | 0.00% | `0/4` | `9D` | [p3_G2_L0_t4_hist6_cw_pushing_on20000_n32_s6501.json](source_json/p3_G2_L0_t4_hist6_cw_pushing_on20000_n32_s6501.json) |
| CW推动 | `G2_zoh` | 37.50% | 9.38% | 23.81% | -3.04 | 7.50% | 98.00% | `1/5` | `9D` | [p3_G2_zoh_t4_hist6_cw_pushing_on20000_n32_s6501.json](source_json/p3_G2_zoh_t4_hist6_cw_pushing_on20000_n32_s6501.json) |
| CW推动 | `G2_lam0` | 37.50% | 6.25% | 31.98% | -1.03 | 2.88% | 0.00% | `1/5` | `9D` | [p3_G2_lam0_t4_hist6_cw_pushing_on20000_n32_s6501.json](source_json/p3_G2_lam0_t4_hist6_cw_pushing_on20000_n32_s6501.json) |
| CW拾取 | `C0_orig_p3_9d` | 3.12% | 0.00% | 1.34% | -1.39 | 10.75% | 0.00% | `1/5` | `9D` | [p3_C0_orig_p3_9d_t4_hist6_cw_picking_on20000_n32_s6501.json](source_json/p3_C0_orig_p3_9d_t4_hist6_cw_picking_on20000_n32_s6501.json) |
| CW拾取 | `G1_base` | 0.00% | 0.00% | 0.01% | +3.58 | 0.00% | 0.00% | `1/5` | `9D` | [p3_G1_base_t4_hist6_cw_picking_on20000_n32_s6501.json](source_json/p3_G1_base_t4_hist6_cw_picking_on20000_n32_s6501.json) |
| CW拾取 | `G1_L0` | 0.00% | 0.00% | 0.00% | +4.15 | 0.00% | 0.00% | `0/4` | `9D` | [p3_G1_L0_t4_hist6_cw_picking_on20000_n32_s6501.json](source_json/p3_G1_L0_t4_hist6_cw_picking_on20000_n32_s6501.json) |
| CW拾取 | `G1_zoh` | 0.00% | 0.00% | 0.00% | +4.09 | 0.00% | 98.00% | `1/5` | `9D` | [p3_G1_zoh_t4_hist6_cw_picking_on20000_n32_s6501.json](source_json/p3_G1_zoh_t4_hist6_cw_picking_on20000_n32_s6501.json) |
| CW拾取 | `G1_lam0` | 0.00% | 0.00% | 0.00% | +3.91 | 0.00% | 0.00% | `1/5` | `9D` | [p3_G1_lam0_t4_hist6_cw_picking_on20000_n32_s6501.json](source_json/p3_G1_lam0_t4_hist6_cw_picking_on20000_n32_s6501.json) |
| CW拾取 | `G2_base` | 0.00% | 0.00% | 1.81% | -0.31 | 15.88% | 0.00% | `1/5` | `9D` | [p3_G2_base_t4_hist6_cw_picking_on20000_n32_s6501.json](source_json/p3_G2_base_t4_hist6_cw_picking_on20000_n32_s6501.json) |
| CW拾取 | `G2_L0` | 21.88% | 0.00% | 1.50% | -2.74 | 8.44% | 0.00% | `0/4` | `9D` | [p3_G2_L0_t4_hist6_cw_picking_on20000_n32_s6501.json](source_json/p3_G2_L0_t4_hist6_cw_picking_on20000_n32_s6501.json) |
| CW拾取 | `G2_zoh` | 0.00% | 0.00% | 0.21% | +0.30 | 13.87% | 98.00% | `1/5` | `9D` | [p3_G2_zoh_t4_hist6_cw_picking_on20000_n32_s6501.json](source_json/p3_G2_zoh_t4_hist6_cw_picking_on20000_n32_s6501.json) |
| CW拾取 | `G2_lam0` | 0.00% | 0.00% | 0.72% | -1.32 | 15.19% | 0.00% | `1/5` | `9D` | [p3_G2_lam0_t4_hist6_cw_picking_on20000_n32_s6501.json](source_json/p3_G2_lam0_t4_hist6_cw_picking_on20000_n32_s6501.json) |
| CW双块堆叠 | `C0_orig_p3_9d` | 3.12% | 0.00% | 8.37% | -1.09 | 9.44% | 0.00% | `1/5` | `9D` | [p3_C0_orig_p3_9d_t4_hist6_cw_stacking2_on20000_n32_s6501.json](source_json/p3_C0_orig_p3_9d_t4_hist6_cw_stacking2_on20000_n32_s6501.json) |
| CW双块堆叠 | `G1_base` | 3.12% | 0.00% | 1.54% | +5.67 | 0.00% | 0.00% | `1/5` | `9D` | [p3_G1_base_t4_hist6_cw_stacking2_on20000_n32_s6501.json](source_json/p3_G1_base_t4_hist6_cw_stacking2_on20000_n32_s6501.json) |
| CW双块堆叠 | `G1_L0` | 3.12% | 0.00% | 0.04% | +4.65 | 0.00% | 0.00% | `0/4` | `9D` | [p3_G1_L0_t4_hist6_cw_stacking2_on20000_n32_s6501.json](source_json/p3_G1_L0_t4_hist6_cw_stacking2_on20000_n32_s6501.json) |
| CW双块堆叠 | `G1_zoh` | 0.00% | 0.00% | 3.28% | +5.85 | 0.00% | 99.00% | `1/5` | `9D` | [p3_G1_zoh_t4_hist6_cw_stacking2_on20000_n32_s6501.json](source_json/p3_G1_zoh_t4_hist6_cw_stacking2_on20000_n32_s6501.json) |
| CW双块堆叠 | `G1_lam0` | 0.00% | 0.00% | 2.74% | +4.60 | 0.00% | 0.00% | `1/5` | `9D` | [p3_G1_lam0_t4_hist6_cw_stacking2_on20000_n32_s6501.json](source_json/p3_G1_lam0_t4_hist6_cw_stacking2_on20000_n32_s6501.json) |
| CW双块堆叠 | `G2_base` | 0.00% | 0.00% | 11.05% | -1.26 | 9.62% | 0.00% | `1/5` | `9D` | [p3_G2_base_t4_hist6_cw_stacking2_on20000_n32_s6501.json](source_json/p3_G2_base_t4_hist6_cw_stacking2_on20000_n32_s6501.json) |
| CW双块堆叠 | `G2_L0` | 3.12% | 0.00% | 10.77% | -3.76 | 4.28% | 0.00% | `0/4` | `9D` | [p3_G2_L0_t4_hist6_cw_stacking2_on20000_n32_s6501.json](source_json/p3_G2_L0_t4_hist6_cw_stacking2_on20000_n32_s6501.json) |
| CW双块堆叠 | `G2_zoh` | 3.12% | 0.00% | 15.57% | -1.95 | 10.56% | 99.00% | `1/5` | `9D` | [p3_G2_zoh_t4_hist6_cw_stacking2_on20000_n32_s6501.json](source_json/p3_G2_zoh_t4_hist6_cw_stacking2_on20000_n32_s6501.json) |
| CW双块堆叠 | `G2_lam0` | 3.12% | 0.00% | 17.60% | -0.48 | 5.00% | 0.00% | `1/5` | `9D` | [p3_G2_lam0_t4_hist6_cw_stacking2_on20000_n32_s6501.json](source_json/p3_G2_lam0_t4_hist6_cw_stacking2_on20000_n32_s6501.json) |

---

## 5. 四单域 196,608 官方数据采集追踪与官方专家成功覆盖诚实审计（缺失不掩盖）

全部 4 个单域宽物理 6 步历史官方数据集均已 **100% 完成采集验收**（每域 `24 shards × 8,192 = 196,608` 根，合计 **`786,432` 根**，全部 96 个分片 `.meta.json` 均含覆盖统计字段，无缺失分片）。

| 物理域 | 分片完成度 | 总根数 / 总模拟回合 | 接触根率 / 6步历史率 / 名义占比 | 策略模式分布（回合数 / 保存根数） | 全体模拟回合官方专家覆盖实测 |
|---|---|---|---|---|---|
| PushT推T块 (`pusht`) | `24/24` (`0`复用+`24`新采) | `196,608` / `30,317`回 | 98.10% / 90.16% / 19.56% | 全轨迹回放 `official_demo_full`: 22050回/146092根 (74.3%)；窗口回放 `official_demo_windowed`: 8267回/50516根 (25.7%) | 峰值覆盖均值 `43.17%`（片间 `41.77%–44.15%`）；**官方达标(cov≥0.95) 仅 `0.122%`**（片间 `0.000%–0.398%`） |
| CW推动 (`cw_pushing`) | `24/24` (`8`复用+`16`新采) | `196,608` / `20,915`回 | 87.01% / 99.24% / 19.41% | `grasping`: 5227回/79055根 (40.2%)；`ppo2`: 9411回/70429根 (35.8%)；`play`: 6277回/47124根 (24.0%) | 峰值交叠 `46.38%`；**官方达标(frac>0.9) `16.24%`** （复用sh0–7 `16.18%` vs 新采sh8–23 `16.27%`）；抬起>8cm `22.19%`（均值最大高度 `6.60 cm`） |
| CW拾取 (`cw_picking`) | `24/24` (`8`复用+`16`新采) | `196,608` / `16,751`回 | 79.62% / 99.64% / 19.65% | `grasping`: 9292回/140309根 (71.4%)；`ppo2`: 2519回/18975根 (9.7%)；`play`: 4940回/37324根 (19.0%) | 峰值交叠 `44.50%`；**官方达标(frac>0.9) `23.67%`** （复用sh0–7 `23.20%` vs 新采sh8–23 `23.95%`）；抬起>8cm `53.41%`（均值最大高度 `11.85 cm`） |
| CW双块堆叠 (`cw_stacking2`) | `24/24` (`8`复用+`16`新采) | `196,608` / `16,587`回 | 89.07% / 99.82% / 20.10% | `grasping`: 9146回/139458根 (70.9%)；`ppo2`: 2569回/19762根 (10.1%)；`play`: 4872回/37388根 (19.0%) | 峰值交叠 `55.90%`；**官方达标(frac>0.9) `9.88%`** （复用sh0–7 `9.64%` vs 新采sh8–23 `10.01%`）；抬起>8cm `49.76%`（均值最大高度 `10.47 cm`） |

![四单域196k官方数据质量与专家覆盖追踪](figures/fig8_sd196k_data_coverage_zh.png)

*图 8：(a) 四个已完成单域 196,608 根数据集（24/24 片）的接触根占比、完整 6 步真实历史占比与名义物理占比；(b) 宽物理下全体模拟回合的官方专家峰值得分、官方达标回合率（PushT `cov >= 0.95`；CW `frac > 0.90`）及 CW 抬起 `> 8 cm` 回合率。*

### 5.1 必须坦诚披露的覆盖事实与元数据缺口（绝不掩盖）

1. **PushT 宽物理开环重放官方成功覆盖极低（`0.122%`）**：
   - 虽然 PushT 24 片（`30,317` 回合、`196,608` 根）100% 来自官方 Diffusion Policy 人工演示（`eps 0..179`，动作噪声 `0.0 px`，高接触根率 `98.10%`、峰值覆盖均值 `43.17%`），但在 80% 宽随机物理（质量 `0.5–5.0×`、转动惯量比 `0.5–2.0×`、形体摩擦 `0.02–0.35`）下直接开环重放名义物理演示动作会引发位姿漂移，导致真正达到官方成功阈值（`cov >= 0.95`）的回合率仅为 **`0.122%`**（24 片范围 `0.000%–0.398%`，约 37/30,317 回合）。该数据集提供了高密度真实宽物理接触动力学与反事实分叉，但**不包含高密度的宽物理闭环达标终态轨迹**。
2. **CausalWorld 宽物理全体回合官方成功率为 `9.88%–23.67%`**：
   - `cw_picking` 达标率 `23.67%`（抬起 >8cm `53.41%`）、`cw_pushing` 达标率 `16.24%`、`cw_stacking2` 达标率 `9.88%`（抬起 >8cm `49.76%`）；且复用的 Stage 65m `sh0..7` 与新采 `sh8..23` 分布高度一致（差值 `< 0.8 pp`）。
3. **现存元数据缺口（明确标记「缺失」，不伪造拆解）**：
   - **缺口 1（缺失按策略模式拆分的成功率）**：尽管 `collect_sd196k_s65o.py` 文件头注释曾提及 per-mode coverage logging，但底层复用的 `_worker_collect_wide_s65m` 实际仅汇总了**全体模拟回合**（`official_grasping + official_ppo2_replay + contact_play` 混合）的聚合成功率，**未分别记录** `official_grasping`、`official_ppo2_replay` 与 `contact_play` 各自的独立达标率（PushT 亦未分开记录 `official_demo_full` vs `official_demo_windowed` 的独立达标率）。
   - **缺口 2（缺失名义 20% vs 宽随机 80% 分层成功率）**：当前 `.meta.json` 未将 20% 名义物理回合与 80% 宽随机物理回合的达标率拆开记录。
   - **缺口 3（缺失逐根成功标签）**：保存的 `.pt` 分片未逐根写入源回合是否成功字段；CW 复用 `sh0..7` 的回合级专家覆盖率来自截断前模拟回合，而根级统计（`contact_root_rate / full_6step_hist_rate / mode_root_counts`）已严格按最终保存的 `8,192` 根重算。
4. **单域训练与评测当前实测进展（诚实区分已完成与进行中）**：
   - **`cw_picking` 单域 196k 已先期完成全部训练与 P1/P2/P3(9D) 评测**（其余 3 域仍在队列训练中）：WM 宽物理 ID H1 `Passive_PosEff_R2 = 78.67%`、宽 OOD H1 `= 60.83%`；单域 P1 `Early = 68.00% / Strict = 56.00%`；单域 P2 `1S = 43.75% / T16(a1→a3) = 39.58%→39.58% / T17 = 37.50%`；单域 P3(9D) `Any = 3.12% / Final = 0.00% / Native = 0.32% / Return = -0.42`。
   - **进行中 / 待自动依赖**：`s65o_sd196k_cw_pushing_20k`、`s65o_sd196k_pusht_20k`、`s65o_sd196k_cw_stacking2_20k` 正由主守护队列 `PID 1015985` 在健康卡上并行训练，完成后将自动依次触发 `eval_wm`、单域 `P1/P2/P3(9D)`、`REPORT_stage3_sd196k` 与 `REPORT_final_all`；`Theme 3`（T4 四开关消融）中 `no_graph_hist` 与 `no_abduct_loss` 已训练并评测完成，`anchor_all4`、`no_substep_seq` 与 `no_actor_hist` 正在训练收尾。

---

## 6. Codex（`gpt-6.3-astra` / `xhigh`）门禁、源 JSON 索引与硬件 ECC 合规审计

### 6.1 Codex 只读审查门禁归档

| 审查门禁 | 监督模型与档位 | 审查裁决 | 审查时间 | 会话/线程 ID | 原始审查报告（只读原文） |
|---|---|---|---|---|---|
| `G_P2` | `gpt-6.3-astra` / `xhigh` | **PASS** | `2026-12-31 23:51:03 +08` | `01a2ccc9-3e8b-7b41-9f0d-0c762f63d229` | [g_p2_r3_review.md](codex_reviews/g_p2_r3_review.md)（[GitHub 直链](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/codex_reviews/g_p2_r3_review.md)） |
| `G_DATA` | `gpt-6.3-astra` / `xhigh` | **PASS** | `2026-12-31 23:52:26 +08` | `01a2ccc8-c306-7681-9c7e-3753907feff6` | [g_data_r3_review.md](codex_reviews/g_data_r3_review.md)（[GitHub 直链](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/codex_reviews/g_data_r3_review.md)） |
| `G_WM` | `gpt-6.3-astra` / `xhigh` | **PASS** | `2027-01-01 00:19:37 +08` | `01a2cce4-e793-7b71-838a-b25143ac4dbe` | [g_wm_r4_review.md](codex_reviews/g_wm_r4_review.md)（[GitHub 直链](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/codex_reviews/g_wm_r4_review.md)） |
| `G_CTRL` | `gpt-6.3-astra` / `xhigh` | **PASS** | `2027-01-01 01:43:59 +08` | `01a2cd31-e261-7b42-bc25-7a34296d9de1` | [g_ctrl_r5_review.md](codex_reviews/g_ctrl_r5_review.md)（[GitHub 直链](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/codex_reviews/g_ctrl_r5_review.md)） |

### 6.2 45 项控制对比硬件物理 UUID 与实时 ECC 健康统计

| 物理 GPU (UUID) | 承担控制作业数 | 启动→结束未纠正 ECC | 启动/结束待重映射行 | 实时 ECC 核验结论 |
|---|---:|---|---|---|
| `GPU 0 (GPU-6df20086-cca1-dced-616d-455161fbe4f3)` | `6` / 45 项 | `0` → `0` | `No` / `No` | 全部健康通过 |
| `GPU 1 (GPU-231f6ab9-a9c4-3ad0-30a7-d67d6db27ae7)` | `6` / 45 项 | `0` → `0` | `No` / `No` | 全部健康通过 |
| `GPU 3 (GPU-098268f7-b638-0cf1-f10b-455f44a0e93d)` | `6` / 45 项 | `0` → `0` | `No` / `No` | 全部健康通过 |
| `GPU 6 (GPU-ba67fc32-b2d5-504b-7df3-db1bae99d3a0)` | `10` / 45 项 | `0` → `0` | `No` / `No` | 全部健康通过 |
| `GPU 7 (GPU-fb28a576-d21f-030d-e0c4-d398bdc59d56)` | `12` / 45 项 | `0` → `0` | `No` / `No` | 全部健康通过 |
| `GPU 9 (GPU-471a9e47-e21f-d5a7-65f7-3947f65c0a56)` | `5` / 45 项 | `0` → `0` | `No` / `No` | 全部健康通过 |

- **异常卡严格跳过记录**：实时 ECC 检出活动未纠正故障与待重映射行的 GPU `2`（`volatile_uncorr=2, pending=Yes`）、GPU `5`（`volatile_uncorr=1, pending=Yes`）、GPU `8`（`volatile_uncorr=2, pending=Yes`）均 0 次调度、0 强行运行；全程零终止他人作业。
- **关键核验与清单源 JSON 归档（[GitHub 目录](https://github.com/xuyangthu88/counterfactual-world-model/tree/main/reports/stage65o_t4_ablate_sd_ctrl/source_json)）**：
  - [verify_ctrl_s65o.json](source_json/verify_ctrl_s65o.json)（[GitHub 直链](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/source_json/verify_ctrl_s65o.json)）
  - [verify_data_s65o.json](source_json/verify_data_s65o.json)（[GitHub 直链](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/source_json/verify_data_s65o.json)）
  - [codex_gates_s65o.json](source_json/codex_gates_s65o.json)（[GitHub 直链](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/source_json/codex_gates_s65o.json)）
  - [dataset_manifest_s65o.json](source_json/dataset_manifest_s65o.json)（[GitHub 直链](https://github.com/xuyangthu88/counterfactual-world-model/blob/main/reports/stage65o_t4_ablate_sd_ctrl/source_json/dataset_manifest_s65o.json)）及四单域 `manifest_*_sd196k_s65o.json`
  - 全部 45 份 `p3_*_t4_hist6_*_on20000_n32_s6501.json` 见第 4 节逐行链接。
- **诚实边界声明**：全部 45 项控制对比与四单域先期评测均基于单种子 `seed = 6501`，统计结论严格限定于本次单种子实测范围，不外推跨种子统计显著性。
