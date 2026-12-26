# Stage 65l 阶段中文报告：跨分支溯因训练、ExpB_v2 预根激励重评与 CausalWorld P3 官方对齐 GMM-CEM 控制

> **报告日期**：`2026-12-26`  
> **状态口径（严格区分）**：  
> - **【已完成】**：三项任务（WS3、WS1、WS2）完整代码实现、数值/几何/梯度/奖励全项预检、服务器 Codex（精确模型 `gpt-6.3-astra`，推理档位 `xhigh`）全量逐轮监督审查与 **`VERDICT: PASS`** 放行，以及持久后台多卡队列守护进程与首批正式实验启动。  
> - **【进行中】**：WS3 三支 5× 物理随机化 20k 步训练臂（含优先臂 `b1_nodom_hdrop_5xphys_20k_abduct`）、WS1 14 个既有完成模型的 `ExpB_v2` 预根激励全量重评、WS2 官方对齐 CausalWorld 价值与弱策略先验训练（完成后自动拉起三组 CW3 P3 方案）。  
> - **【排队待自动接续】**：WS2 三组同清单同预算 CW3 P3 正式控制评测、WS3 三支 20k 模型完训后的全套评测（Nominal、Unified Contact、Phys-ID、Phys-OOD、严格分离的事后跨分支与 `ExpB_v2` 预根重评）。  
> **单随机种子**：`6501`；无 Claude 调用；零防御性实验；既有 Stage 65g 队列（PID `2907845`）与 Stage 65i 队列（PID `500548`）零中断协同运行。

---

## 一、论文核心主线与本阶段三支线总览

本阶段工作严格围绕项目唯一核心叙事主线展开：

$$\text{因果图建立} \longrightarrow \text{事实轨迹溯因} \longrightarrow \text{依据因果图进行反事实预测} \longrightarrow \text{提升非平滑接触物理过程的反事实预测精度与决策质量}$$

三项并行/分优先级授权支线的定位与状态如下：

| 支线 | 优先级 | 核心目标 | 服务器 Codex 终审结论 | 当前状态 |
| :--- | :---: | :--- | :---: | :--- |
| **WS3** | **第一优先** | 既有 5× 物理随机化数据（`327,680` 根，`40,960`/域）上训练 3 支隔离 20k 臂：优先臂 `b1_nodom_hdrop_5xphys_20k_abduct`（新增跨分支预测溯因损失 $\mathcal{L}_{\mathrm{abduct}}$）、同预算对照臂 `b1_nodom_hdrop_5xphys_20k`（无新增损失）、组合臂 `b1_s65h_combo_5xphys_20k` | **`VERDICT: PASS`**（第 5 轮） | **【进行中】** 三臂均已通过 CUDA Graph 捕获并正常步进 |
| **WS1** | 第二并行 | 重评既有已完成模型于 `ExpB_v2` 预根接触/滑行激励子集（严格零未来泄漏切片、双精度精确几何、配对供体与配对共同种子交互、一致 `prior_g` 重算核查），区分「低于滑行阈值」与「有物理激励但未提取」 | **`VERDICT: PASS`**（第 6 轮） | **【进行中】** GPU 1 正在评测全部 14 个既有已完成模型 |
| **WS2** | 第二并行 | 修复统一候选/锚点评分、硬锁预测视界 $H+L \le 5$、优化 GMM-CEM（热启动保主分量、弱策略先验仅提供 16/128 候选、采样中心与正则中心分离），在已完成 20k 世界模型 `b1_nodom_5xphys_20k`（`best@18000`）上于 CW3 P3 对比基线 `cw_4dof_fixed`、方案 1 `cw_9dof_native`（官方 9-DoF）与方案 2 `cw_4dof_plus_9dof_res`（4+9 残差） | **`VERDICT: PASS`**（第 5 轮） | **【进行中】** GPU 5 正在训练官方对齐 CW 价值/先验，完成后自动拉起三组 CW3 P3 |

---

## 二、核心方法与数学定义

### 2.1 WS3：跨分支预测训练溯因器（$\mathcal{L}_{\mathrm{abduct}}$）与严格在线/事后边界

在 5× 物理随机化数据（每个同根 $i$ 共享相同物理参数 $\phi_i$ 与外生因素，并包含 $B=3$ 条分叉分支 $b \in \{0, 1, 2\}$）上，对于给定事实分支 $f \in \{0, 1, 2\}$，溯因器 $A_\theta$ 将根之前历史 $\mathcal{H}_t$ 与事实分支一步真实转移 $(a_t^f, \mathbf{s}_{t+1}^f)$ 递推融合，仅更新物理潜变量 $(\mathbf{z}_{\mathrm{kin}}^{(f)}, \mathbf{z}_{\mathrm{con}}^{(f)})$ 并通过 `recompute_prior_g_s65l` 一致重算图先验 $\mathbf{g}_{\mathrm{prior}}^{(f)}$，同时严格保持根时刻运动学缓存 $(h_{\mathrm{kin},0}, h_{\mathrm{con},0}, v_{\mathrm{carry},0}, a_{\mathrm{hist,last}}, \mathrm{mem}_{\mathrm{pre}})$ 不变。

随后仅在**未观察分支** $b \neq f$ 上从根时刻状态 $\mathbf{s}_t$ 出发预测一步反事实转移 $\widehat{\mathbf{s}}_{t+1}^{\,b}$，跨分支预测溯因损失定义为：

$$\mathcal{L}_{\mathrm{abduct}} = \mathbb{E}_{b \neq f}\!\left[\ell\!\left(\widehat{\mathbf{s}}_{t+1}^{\,b}, \mathbf{s}_{t+1}^{\,b}\right)\right]$$

实现中覆盖全部 6 个有序对 $(f, b) \in \{(0,1),(0,2),(1,0),(1,2),(2,0),(2,1)\}$，严格排除 $b = f$；总新增项显式区分四项加权预测误差 `l_abduct_pred` 与重算图先验稀疏正则 `l_abd_prior_sp`，并对无效事实分支在输入与损失两端实施全零掩码隔离。

三支新增 20k 步隔离训练臂（均以单种子 `6501`、有效批大小 `eff_bs = 128`、精确 5× 数据 `327,680` 根训练，绝不将 `phys_params` 传入模型）：

| 训练臂名称 | 精确起点变体 | `use_dom_emb` | `train_hist_drop_prob` | $\mathcal{L}_{\mathrm{abduct}}$ 权重 | 参数量 | 初始化权重 SHA-256（前 12 位） |
| :--- | :--- | :---: | :---: | :---: | ---: | :--- |
| **`b1_nodom_hdrop_5xphys_20k_abduct`**（优先臂） | `b1_no_dom_emb_hdrop` | `False` | `0.10` | `1.0` | 2,376,623 | `89729814d057`（与对照臂逐比特一致） |
| **`b1_nodom_hdrop_5xphys_20k`**（同预算对照） | `b1_no_dom_emb_hdrop` | `False` | `0.10` | `0.0` | 2,376,623 | `89729814d057`（与优先臂逐比特一致） |
| **`b1_s65h_combo_5xphys_20k`**（s65h 组合臂） | `b1_numerics_min_no_dom_emb_hdrop` | `False` | `0.10` | `0.0` | 2,314,827 | `9caa84448f51`（6 项 numerics-min 开关全关） |

早停选模严格仅使用 `val` 与 `val_phys_id`（`PROSPECTIVE_INPUT_WHITELIST_S65L` 严格白名单，绝不触碰 `phys_params`、`Phys-OOD` 或 `ExpB_v2`）。评测端明确隔离：
1. **在线可用历史（Prospective Online）**：Nominal Test、Unified Contact（AP/AUROC）、Phys-ID、Phys-OOD；
2. **事后跨分支（Post-Hoc Cross-Branch）**：给定 $f=0$ 仅评分 $b \in \{1, 2\}$，并配套经外部元数据（`ep_seed`、`phys_params`，绝不进入模型前向）强制筛选的「不同回合且不同物理参数（$\|\Delta \phi\|_\infty > 0.05$）」错物理负对照（实测 `test_phys_id` 与 `test_phys_ood` 均为 `2048/2048` 100% 达标，零回退）。

---

### 2.2 WS1：`ExpB_v2` 预根接触/滑行激励切片定义、精确几何与配对口径

在冻结基准 `results/stage65e/expB_datasets_v2_n128_s65e.pt`（每域每条件 `N=128` 根）上，本阶段预根切片**严格只读取根之前张量** `(ent_hist[:, 0:3], hist_valid, role, parts, part_mask)`（需说明上游 Stage 65e 基准构建曾用未来接触与 H5 有效性筛选原始种子，本次零未来泄漏保证严格适用于预根切片步骤）。

1. **平面预根滑行位移（物理单位，排除竖直落体沉降）**：

$$d_{\mathrm{slide},xy} = \left(\mathbb{I}[v_{0,1}]\,\|\mathbf{p}_{xy}^{(t-1)} - \mathbf{p}_{xy}^{(t-2)}\|_2 + \mathbb{I}[v_{1,2}]\,\|\mathbf{p}_{xy}^{(t)} - \mathbf{p}_{xy}^{(t-1)}\|_2\right)\cdot s_{\mathrm{phys}}$$

2. **全双精度（`float64`）逐域精确几何接触间隙 $g_{\mathrm{surf}}$（取有效历史帧 $\{t-2, t-1, t\}$ 最小值，无效帧置 $+\infty$）**：
   - **PushT**（单位 `px`）：精确 2D 圆形执行器（半径 $15.0\text{ px}$）到 T 形块两矩形有效部件的最小距离（彻底消除旧近似将非对称 T 形块误判为球体而产生的假接触；例如 `persistent_gain_high` 种子 `9840012` 由旧误算 `5.22 px` 纠正为精确值 `23.32 px > 10.0 px`）。
   - **CW-Pushing**（单位 `m`）：精确 3D 三指尖球体（缩放半径 $0.23 \approx 0.01495\text{ m}$）到定向物体立方体的最小表面距离。
   - **FetchPush / FetchSlide**（单位 `m`）：精确 3D OBB-to-OBB 闭式欧氏距离（15 轴分离轴判定 + 16 组顶点到盒距离 + 144 组无相消叉积闭式段-段距离，全程保持 `float64` 直至阈值比较）。

3. **各域阈值单位与四类切片口径**：

| 域 | 几何类型 | 滑行阈值 $\tau_{\mathrm{slide}}$ | 接触阈值 $\tau_{\mathrm{contact}}$ | `excited_slide` 均值/128 | `contact_and_slide` 均值/128 | `unexcited_no_slide` 均值/128 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `fetch_push` | 精确 3D OBB-OBB | `0.02 m` | `0.015 m` | 127.5 | 126.9 | 0.5 |
| `fetch_slide` | 精确 3D OBB-OBB | `0.02 m` | `0.015 m` | 127.5 | 110.8 | 0.5 |
| `cw_pushing` | 精确 3D 球-OBB | `0.02 m` | `0.015 m` | 65.8 | 41.1 | 62.2 |
| `pusht` | 精确 2D 圆-双矩形 | `15.0 px` | `10.0 px` | 120.5 | 113.5 | 7.5 |

> **诚实切片语义**：`unexcited_no_slide` 严格定义为「未达到预根平面滑行位移阈值」（例如 `cw_pushing/id` 的 63 个未滑行根中仍有 17 个满足接近接触判据），绝不断言历史完全不含物理信息。所有交互指标（$I_{\mathrm{hist}}^{\mathrm{phys}}$、$I_{z,\mathrm{idtwin}}$）均在逐域精确共同有效种子交集上配对计算；受控潜变量交换（`z_swap_same` 与 `z_swap_cross`）在 `mask_s[cond] & mask_s[opp]` 共同激励池内为同一目标分配完全一致的配对供体种子（`j != i`，零全集回退），并同时报告传统固定 `prior_g`（`legacy`）与一致重算 `prior_g`（`reprior`）结果。

---

### 2.3 WS2：控制器核心修复与 CausalWorld P3 官方对齐两方案

基于已完成且已验收的 20k 世界模型 **`b1_nodom_5xphys_20k`**（检查点 `results/stage65g/checkpoints/wm_s65g_b1_nodom_5xphys_20k_s6501.pt`，`best_step = 18000`，EMA 权重，`SHA-256 = 53c4c6ba039b...70297a`，绝不冒用旧 `b1_canon` 控制成绩），在 `clean_ac_mpc_v2_s65l.py` 与 `cw_p3_schemes_s65l.py` 中落实四项修复与三组同预算对比：

1. **统一候选与锚点目标函数**：Brake 锚点、ZOH 锚点、GMM 分量均值、先验候选与随机采样全部在**同一解码后的官方 9 维动作坐标 `[-1, 1]^9`** 下采用相同目标评分：

$$J(A) = S_{\mathrm{off}}\big(\mathrm{rollout}(A)\big) - \frac{\lambda_{\mathrm{reg}}}{2}\,\left\|A_{0:H_{\mathrm{eff}}} - A_{\mathrm{reg}}\right\|_{\mathrm{mean}}^2$$

2. **训练覆盖视界硬锁**：控制器核心独立强制 `TRAIN_HORIZON_CAP_S65L = 5`，$H_{\mathrm{eff}} \ge 1,\; L_{\mathrm{eff}} \ge 0,\; H_{\mathrm{eff}} + L_{\mathrm{eff}} \le \min(5, \texttt{max\_rollout\_blocks}, \tau_{\mathrm{rem}})$，即便传入 `max_rollout_blocks=6, H=4, L=2` 亦直接在求解器核心抛出断言阻断。
3. **最优 GMM-CEM（$K=3$）配置优化**：默认 `sampling_center_mode = 'warm'` 与 `reg_center_mode = 'brake'` 严格解耦；热启动始终保持主分量 Comp 0（权重 `0.50`，标准差 $0.75\sigma_0$），弱策略先验仅在第 0 轮注入 `16/128` 候选而不劫持主分量，并在 Soft-EM 重拟合后加入次分量互异性守护。
4. **官方 CausalWorld 9-DoF 动作/观测/5 子步奖励对齐与三组方案**：
   - 官方动作空间严格采用 `action_mode='end_effector_positions'`、`normalize_actions=True`、`skip_frame=10`（$dt = 0.04\text{ s}$），归一化坐标 `[-1, 1]^9` 一一对应物理工作空间 $[-0.5, 0.5]\times[-0.5, 0.5]\times[0.0, 0.5]\text{ m}$。
   - 在线规划经由 `WMAdapter20kS65L._rollout_with_substeps_exact` 完整保留每宏块 5 个预测子步的 `(sub_pose, sub_proprio)`（块末状态与原生 `rollout_from_cache` 逐比特误差 `0.0`），并逐子步累加官方奖励 $\sum_{s=1}^5 r_{\mathrm{off}}^{(s)}$（含 `cw_pushing` 从根时刻真实 `official_obs[35:39]/[52:56]` 启动的连续四元数符号提升）。（注：离线 Stage 65 HER 缓冲未存档中间子步，离线价值函数训练阶段采用端点近似并已明示边界。）
   - **三组同清单（`manifest_official_task_s65.pt`，`n_eval=32`/域）、同预算（$P=128, E=16, I=4$）对比方案**：
     - **`cw_4dof_fixed`（匹配基线，绝不弱化）**：既有 4-DoF 质心/收拢编码 + 全部控制器修复 + 20k WM + 官方观测/5 子步奖励；
     - **`cw_9dof_native`（方案 1）**：原生官方 9-DoF 动作编码（`knot_dim = 9`）；
     - **`cw_4dof_plus_9dof_res`（方案 2）**：4-DoF 基底 + 9-DoF 逐指残差联合搜索（`knot_dim = 13`），映射到完全相同的官方 `[-1, 1]^9` 动作坐标，配备无饱和精确闭式有界分解 + 饱和节点词典序两阶段硬约束 LP（仅当第一阶段 HiGHS 证明 `status == 2` 不可行时进入第二阶段纯 L1 松弛）。

---

## 三、服务器 Codex（`gpt-6.3-astra / xhigh`）监督通过记录与预检验证结果

全部三支线均在启动任何正式实验前完成严格只读 Codex 审查，实际调用模型与档位已在每轮 `stderr.log` 头部核验为 **`OpenAI Codex v0.180.0` / `model: gpt-6.3-astra` / `reasoning effort: xhigh`**（原始审查原文只读保留）：

| 支线 | 审查轮次 | 终审 Session ID | 终审结论 | 关键修复与预检定量验证结果 | 源审查与验证文件 |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **WS3** | 5 轮 | `01a2b2fa-2306-7783-9721-a325e27fd721` | **`PASS`** | 严格白名单零泄漏；错物理供体零回退 `2048/2048`（ID/OOD 均 100%）；CUDA Graph 损失差 `0.0`、梯度差 `0.0`；无效分支损失/梯度差均 `0.0`；每臂独立 JSON + `fcntl.flock` + PID 隔离 ECC 落盘 | [codex_ws3_abduct_r5_review.md](../../results/stage65l_abduct_ctrl/codex_ws3_abduct_r5_review.md)<br>[verify_workstream3_abduct_s65l.json](../../results/stage65l_abduct_ctrl/verify_workstream3_abduct_s65l.json) |
| **WS1** | 6 轮 | `01a2b301-df2a-76a1-9cd0-666735ea5469` | **`PASS`** | PushT 种子 `9840012` 精确间隙 `23.32 px`；Fetch $1^\circ$ 旋转反例 `14.9539 mm`；近平行线段反例 $1.11\times 10^{-16}$；源头 `float64` 全链路保精度；配对供体一致率 `100%`（池 53）；`prior_g` 重算最大变化 `0.1992` | [codex_ws1_expB_r6_review.md](../../results/stage65l_abduct_ctrl/codex_ws1_expB_r6_review.md)<br>[verify_ws1_expB_preroot_s65l.json](../../results/stage65l_abduct_ctrl/verify_ws1_expB_preroot_s65l.json) |
| **WS2** | 5 轮 | `01a2b303-5432-7262-8bc6-48aa22f6c528` | **`PASS`** | 三任务 5 子步官方奖励误差 `4.98e-8 ~ 9.16e-7`；WM 5 子步封装误差 `0.0`；方案 2 非对称/饱和双反例误差 `1.49e-8` 与 `0.0`；核心视界硬锁 `H+L<=5`；检查点延后至结束 ECC 核验通过后原子发布 | [codex_ws2_cw_p3_r5_review.md](../../results/stage65l_abduct_ctrl/codex_ws2_cw_p3_r5_review.md)<br>[verify_ws2_cw_p3_s65l.json](../../results/stage65l_abduct_ctrl/verify_ws2_cw_p3_s65l.json) |

![Stage 65l 三支线预检验证与 ExpB_v2 预根激励分布总览](fig_stage65l_verify_and_preroot_zh.png)

> **图 1（中文图注）**：Stage 65l 三支线 Codex 放行前核心定量预检结果总览（源数据：`verify_ws1_expB_preroot_s65l.json`、`verify_ws2_cw_p3_s65l.json`、`verify_workstream3_abduct_s65l.json`）。  
> - **子图 A（WS1 预根激励样本分布）**：横轴为 `ExpB_v2` 四个域及其物理阈值，纵轴为每条件平均样本数（共 128 根，红色虚线标示）。蓝色为滑行激励 `excited_slide`，绿色为双精度精确几何接触且滑行 `excited_contact_and_slide`，灰色为低于滑行阈值 `unexcited_no_slide`。可见 `CW-Pushing` 平均近半数样本（`62.2/128`）预根位移低于 `2 cm`，而 `FetchPush`、`FetchSlide`、`PushT` 绝大部分根（`120.5~127.5/128`）具有清晰预根滑行激励。  
> - **子图 B（WS2 官方 CW3 5 子步奖励与动作重构误差，对数纵轴）**：对比 `CW-Pushing`、`CW-Picking`、`CW-Stacking2` 三域上非对称 9-DoF 目标轨迹的重构误差：红色 `4-DoF` 基底因自由度不足误差达 `0.10`，蓝色方案 1（`9-DoF 原生`）与绿色方案 2（`4+9 残差`）重构误差均低于 $10^{-8}$，紫色 5 子步官方奖励公式误差仅 $4.98\times 10^{-8}\sim 9.16\times 10^{-7}$。  
> - **子图 C（WS3 $\mathcal{L}_{\mathrm{abduct}}$ 关键模块梯度穿透）**：横轴为反向传播梯度 $L_2$ 范数，纵轴为溯因与因果接触关键层。$\mathcal{L}_{\mathrm{abduct}}$ 对 `mem_kin_gru`、`mem_con_gru`、`z_kin_head`、`z_con_head`、`prior_graph_head` 与 `edge_enc` 均产生清晰有效梯度，同时无效分支梯度泄漏与 CUDA Graph 数值差异均实测为严格 `0.0`。

---

## 四、GPU 硬件巡检、ECC 溯源与持久队列实时启动清单

遵循用户 `2026-12-26` 最新持久授权（「除了 8 号 GPU 其他都可以用」，已同步至 `AGENTS.md` 第 3 节），巡检全机 10 张 NVIDIA L40S 并严格跳过禁用卡 GPU 8 与异常卡 GPU 2（绝不强行运行）：

| GPU | 设备 UUID | 易失未纠正 ECC | 历史累计未纠正 ECC | 待重映射行 | 可用性及当前 Stage 65l 调度说明 |
| ---: | :--- | ---: | ---: | :---: | :--- |
| **0** | `GPU-6df20086-cca1-dced-616d-455161fbe4f3` | `0` | `0` | `No` | **可用**：运行 `WS3_train_nodom_hdrop_20k`（PID `2779099`），与既有 Stage 65i（PID `2390000`）零冲突共存 |
| **1** | `GPU-231f6ab9-a9c4-3ad0-30a7-d67d6db27ae7` | `0` | `0` | `No` | **可用**：运行 `WS1_eval_expB_preroot_existing`（PID `2792576`） |
| **2** | `GPU-05d41226-e888-3593-3ffb-26be0ea49d95` | **`2`** | `15` | **`Yes`** | **跳过（异常卡不强行运行）**：`ecc_anomaly(volatile_uncorr=2, pending=Yes)` |
| **3** | `GPU-098268f7-b638-0cf1-f10b-455f44a0e93d` | `0` | `0` | `No` | **可用**：待命承接 `WS2_p3_*` 或后续评测 |
| **4** | `GPU-af5485c9-763e-2037-8573-8f55f0f47dea` | `0` | `6` | `No` | **可用**：易失 ECC 正常，待命承接后续作业 |
| **5** | `GPU-7f3d7620-e87d-6784-603e-20fef856e737` | `0` | `4` | `No` | **可用**：运行 `WS2_train_cw_official_wp`（PID `2793585`），全程 ECC 监控 |
| **6** | `GPU-ba67fc32-b2d5-504b-7df3-db1bae99d3a0` | `0` | `0` | `No` | **可用**：运行 `WS3_train_s65h_combo_20k`（PID `2779100`） |
| **7** | `GPU-fb28a576-d21f-030d-e0c4-d398bdc59d56` | `0` | `0` | `No` | **可用**：已完成 WS1/WS3 预检，待命承接后续作业 |
| **8** | `GPU-e6dd820a-259e-08f1-2286-f89e9a05386d` | **`2`** | `14` | **`Yes`** | **严格禁用**：`user_forbidden_gpu8_and_ecc_fault` |
| **9** | `GPU-471a9e47-e21f-d5a7-65f7-3947f65c0a56` | `0` | `0` | `No` | **可用**：运行优先臂 `WS3_train_abduct_20k`（PID `2779098`） |

### 持久后台队列与作业实时状态（`2026-12-26 23:44 +08` 快照）

- **持久队列守护进程**：`pipeline_queue_s65l.py`（PID **`2778751`**，经 `setsid` 脱离终端持久运行，自动每 15 秒刷新 `launch_manifest.json` 与 `/home/kailais/whatif_review_20261124/agy_abduct_control_20261226_progress.md`）。
- **既有在轨队列协同**：Stage 65i 控制消融队列（PID `500548` / 子进程 `2390000`）与 Stage 65g 队列（PID `2907845` / 正在评测 `b1_5xphys_20k` 的子进程 `2791126`）均零干扰保持运行。

| 作业 ID | 支线 | 当前状态 | 物理 GPU | PID | 最新观测进展 | 日志 / 预期产物 |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `WS3_train_abduct_20k` | WS3 | **进行中** | GPU 9 | `2779098` | `cg=True`，已步进至 `500/20000`，`loss=14.42`，`0.814 s/step` | `logs/ws3_train_b1_nodom_hdrop_5xphys_20k_abduct.log` |
| `WS3_train_nodom_hdrop_20k` | WS3 | **进行中** | GPU 0 | `2779099` | `cg=True`，已步进至 `250+/20000`，`loss=13.30` | `logs/ws3_train_b1_nodom_hdrop_5xphys_20k.log` |
| `WS3_train_s65h_combo_20k` | WS3 | **进行中** | GPU 6 | `2779100` | `cg=True`，已步进至 `500+/20000`，`loss=12.44`，`0.786 s/step` | `logs/ws3_train_b1_s65h_combo_5xphys_20k.log` |
| `WS1_eval_expB_preroot_existing` | WS1 | **进行中** | GPU 1 | `2792576` | 已载入显存（624 MiB）运行 14 模型全量/预根切片重评 | `ws1_expB_v2_preroot_eval_s6501.json` |
| `WS2_train_cw_official_wp` | WS2 | **进行中** | GPU 5 | `2793585` | `cw_pushing @ 2000/6000`（`lc=0.5969`） | `cw_official_wp_ckpts/official_cw_wp_*_st6000_s6501.pt` |
| `WS2_p3_cw_9dof_native` | WS2 | **排队接续** | 自动分配 | 待启动 | 依赖 `WS2_train_cw_official_wp` 完成后自动并行拉起 | `ws2_p3_cw_9dof_native_b1_nodom_5xphys_20k_full_n32_s6501.json` |
| `WS2_p3_cw_4dof_plus_9dof_res` | WS2 | **排队接续** | 自动分配 | 待启动 | 依赖 `WS2_train_cw_official_wp` 完成后自动并行拉起 | `ws2_p3_cw_4dof_plus_9dof_res_b1_nodom_5xphys_20k_full_n32_s6501.json` |
| `WS2_p3_cw_4dof_fixed` | WS2 | **排队接续** | 自动分配 | 待启动 | 依赖 `WS2_train_cw_official_wp` 完成后自动并行拉起 | `ws2_p3_cw_4dof_fixed_b1_nodom_5xphys_20k_full_n32_s6501.json` |
| `WS3_eval_{abduct,nodom_hdrop,s65h_combo}_20k` | WS3 | **排队接续** | 自动分配 | 待启动 | 各 20k 臂完训后自动衔接 Nominal/Contact/Phys-ID/OOD/Post-Hoc 与 `ExpB_v2` 预根评测 | `ws3_5x_20k_eval_s6501.json` 及单臂独立 JSON |

---

## 五、源 JSON 与代码可追溯索引

- **启动清单**：`results/stage65l_abduct_ctrl/launch_manifest.json`
- **公开实时进度**：`/home/kailais/whatif_review_20261124/agy_abduct_control_20261226_progress.md`
- **公开阶段总结**：`/home/kailais/whatif_review_20261124/agy_abduct_control_20261226_answer.md`
- **核心代码模块（全部配置隔离于 `whatif/stage65l_abduct_ctrl/`）**：
  - `abduct_loss_s65l.py`、`train_abduct_5x_s65l.py`、`eval_abduct_5x_s65l.py`
  - `eval_expB_preroot_s65l.py`
  - `clean_ac_mpc_v2_s65l.py`、`cw_p3_schemes_s65l.py`
  - `gpu_health_s65l.py`、`pipeline_queue_s65l.py`、`plot_stage65l_zh.py`
- **三支线预检源 JSON**：`verify_workstream3_abduct_s65l.json`、`verify_ws3_wrong_phys_donors_s65l.json`、`verify_ws1_expB_preroot_s65l.json`、`verify_ws2_cw_p3_s65l.json`
- **正式实验指标状态说明**：WS1（14 个既有模型预根切片指标）、WS2（CW3 P3 三方案官方 `final_success / Any / native_frac / official_return`）及 WS3（三支 20k 臂完整物理 ID/OOD、边接触与跨分支评测结果）均在后台持久队列持续产出中，待各阶段自动落盘后将继续补齐完整实测对比表与结果图，绝不提前编造或混用历史模型成绩。
