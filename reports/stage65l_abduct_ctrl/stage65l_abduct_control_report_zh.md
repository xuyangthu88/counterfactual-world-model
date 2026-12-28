# Stage 65l 阶段实测中文报告：ExpB_v2 预根激励重评（14 模型）、20k 模型 CausalWorld P3 官方三方案与 WS3 溯因训练核查

> **报告更新日期**：`2026-12-28 12:46 +08`（由 `2026-12-26` 启动预检版全面升级为真实实测阶段报告）  
> **严格诚实状态口径**：  
> - **【已完成实测】WS1**：全部 **14 个既有已完成模型**（11 个 WhatIf 系列 + 3 个无图 JEPA/LeWM 基线）在 `ExpB_v2` 全量与预根接触/滑行激励子集上的重评已于 `2026-12-27 01:14 +08` 完整落盘（GPU 1，0 易失未纠正 ECC），源 JSON `results/stage65l_abduct_ctrl/ws1_expB_v2_preroot_eval_s6501.json`。  
> - **【已完成实测】WS2**：基于已完成 20k 世界模型 `b1_nodom_5xphys_20k`（`best@18000` EMA，`SHA-256 = 53c4c6ba039b...`）的官方对齐 CW 价值/弱先验训练与 **CW3 P3 三方案**（`cw_4dof_fixed`、`cw_9dof_native`、`cw_4dof_plus_9dof_res`，每域 `n=32` 同清单同预算）已于 `2026-12-27 03:41 +08` 全部完工（GPU 5/7/9/4，全程 0 易失未纠正 ECC）。  
> - **【初跑失败 → 已获恢复复审 PASS 并重启重训中，尚未产出有效评测结果】WS3**：三支 5× 物理随机化 20k 步训练臂（`b1_nodom_hdrop_5xphys_20k_abduct`、`b1_nodom_hdrop_5xphys_20k`、`b1_s65h_combo_5xphys_20k`）在 `12-26` 初跑中均因 step 1000 首次验证返回二元组与三元组解包不匹配触发 `ValueError` 中断，无检查点可续训；并行恢复任务 `agy_resume3_20261228` 已完成最小根因修复并于 `2026-12-28 12:40 +08` 获服务器 Codex（`gpt-6.3-astra / xhigh`）第 6 轮 **`VERDICT: PASS`**，于 `12:45 +08` 在 GPU 4/1/7 重新从 0 步启动三臂训练（队列 PID `1250407`）。截至本阶段报告发布时刻，WS3 **尚无 20k 完训检查点与有效评测结果**，本报告如实记录失败日志与恢复状态，**绝不把任何旧模型成绩冒充为 WS3 新结果**。  
> **执行护栏**：单随机种子 `6501`；全程无 Claude 调用；全部代码与恢复修复均经服务器 Codex 精确模型 `gpt-6.3-astra`（`reasoning effort = xhigh`）逐轮只读审定；不修改方法、不弱化基线；核心公式全部采用 GitHub Markdown 原生 LaTeX 数学环境直接渲染。

---

## 一、论文核心主线与本阶段三支线总览

本阶段工作严格服务于项目唯一核心科学主线：

$$\text{因果图建立} \longrightarrow \text{事实轨迹溯因} \longrightarrow \text{依据因果图进行反事实预测} \longrightarrow \text{提升非平滑接触物理过程的反事实预测精度与决策质量}$$

Stage 65l 三支线的定位、Codex 监督终审结论与截至 `2026-12-28 12:46 +08` 的真实完成状态如下：

| 支线 | 优先级 | 核心研究问题与方法 | Codex (`gpt-6.3-astra / xhigh`) 监督结论 | 真实状态（`2026-12-28 12:46 +08`） | 核心实测发现 / 当前边界 |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **WS1** | 第二并行（**本报告完整交付**） | 对全部 14 个既有模型在 `ExpB_v2` 预根接触/滑行激励子集上实施零未来泄漏双精度几何切片重评，配对供体与共同种子交互，区分「低于滑行阈值」与「有物理激励但未充分提取」 | **`PASS`**（6 轮，Session `01a2b301...`） | **【已完成】**（`1/1 DONE`，GPU 1，0 ECC） | `CW-Pushing` 有 `48.6%` 根低于 `2 cm` 滑行阈值，过滤后 20k 模型 $\Delta z_{\mathrm{swap}}^{\mathrm{reprior}}$ 跃升 `8.4×`(H1) / `22.1×`(H5)；但前瞻模型在全激励域上 H1 $I_{\mathrm{hist}}^{\mathrm{phys}}$ 仍普遍为负，直接印证 WS3 跨分支溯因训练必要性 |
| **WS2** | 第二并行（**本报告完整交付**） | 控制器统一候选/锚点目标、硬锁训练覆盖视界 $H+L \le 5$、优化 GMM-CEM（$K=3$），基于 20k 模型 `b1_nodom_5xphys_20k` 在 CW3 P3 对比 `cw_4dof_fixed`、`cw_9dof_native`、`cw_4dof_plus_9dof_res` | **`PASS`**（5 轮，Session `01a2b303...`） | **【已完成】**（`4/4 DONE`，GPU 5/7/9/4，0 ECC） | 精确 5 子步官方奖励对齐将 CW3 官方回报由旧代理 `+0.53~+0.68` 提至 **`+10.49~+11.01`**，速度提 `3.1×~3.7×`；`cw_pushing` 上 4+9 残差将 Any 提至 **`50.0%`**、Native 至 **`39.1%`**、Final 至 **`6.25%`**；但 `cw_picking/stacking2` 仍 `0%` 且高维锚点回退升至 `16.1%~25.4%` |
| **WS3** | 第一优先（**如实注明未完成**） | 在 5× 物理随机化数据（`327,680` 根）上隔离训练三支 20k 臂：优先臂（含跨分支溯因损失 $\mathcal{L}_{\mathrm{abduct}}$）、同预算对照臂与 `s65h` 组合臂 | 初版 **`PASS`**（5 轮，Session `01a2b2fa...`）<br>恢复修复 **`PASS`**（6 轮，Session `01a2baf2...`） | **【初跑 FAILED → 已重启 RUNNING（0 步起）】**（`0/3` 完训，`3/3` 评测 `PENDING`） | 初跑三臂于 step 1000 首次验证报 `ValueError` 中断（`checkpoints/` 为空）；恢复队列 PID `1250407` 已于 `12:45 +08` 在 GPU 4/1/7 重启从 0 步训练，待完训后由终版报告另行交付 |

---

## 二、WS1 实测结果：`ExpB_v2` 预根接触/滑行激励子集 14 模型全量重评（【已完成】）

### 2.1 数学定义、双精度精确几何与物理意义

在冻结基准 `results/stage65e/expB_datasets_v2_n128_s65e.pt`（每域每条件固定 `N=128` 根）上，WS1 切片掩码**严格仅读取根时刻之前的历史与静态属性张量** `(ent_hist[:, 0:3], hist_valid, role, parts, part_mask)`，绝不访问任何根后未来真值张量（说明：上游 Stage 65e 冻结数据集构建阶段曾按未来接触与 H5 有效性筛选原始测试种子，本次零未来泄漏保证严格适用于预根切片步骤本身）。

1. **平面预根滑行路径长度（物理单位，排除竖直落体沉降干扰）**：

$$d_{\mathrm{slide},xy} = \left( \mathbb{I}[v_{0,1}] \max_{o \in \mathcal{O}} \left\|\mathbf{p}_{o,xy}^{(t-1)} - \mathbf{p}_{o,xy}^{(t-2)}\right\|_2 + \mathbb{I}[v_{1,2}] \max_{o \in \mathcal{O}} \left\|\mathbf{p}_{o,xy}^{(t)} - \mathbf{p}_{o,xy}^{(t-1)}\right\|_2 \right) \cdot s_{\mathrm{phys}}$$

其中 $v_{0,1} = \mathbb{I}[\text{valid}_{t-2} \land \text{valid}_{t-1}]$、$v_{1,2} = \mathbb{I}[\text{valid}_{t-1} \land \text{valid}_{t}]$ 为历史帧有效性指示函数，$\mathcal{O}$ 为被动刚体集合，$s_{\mathrm{phys}}$ 为域尺度换算因子（`fetch_push = 0.20 m`、`fetch_slide = 0.25 m`、`cw_pushing = 0.065 m`、`pusht = 100.0 px`）。**物理意义**：只有当被动刚体在根之前已经发生了足够幅度的平面位移时，历史观测才包含可辨识的摩擦阻力减速、惯性加速度与质量耦合信号；仅发生竖直下落着陆或静止的样本不会产生平面滑行激励。

2. **双精度（`float64`）逐域精确几何表面接触间隙**：

$$g_{\mathrm{surf}} = \min_{\tau \in \{t-2, t-1, t\},\; \text{valid}_\tau = 1} \;\min_{e \in \mathcal{E},\; o \in \mathcal{O}} d_{\mathrm{geom}}^{\mathrm{exact}}\!\left(\mathcal{G}_e(\tau),\; \mathcal{G}_o(\tau)\right) \cdot s_{\mathrm{phys}}$$

若帧 $\tau$ 无效则置为 $+\infty$。三类几何体的 `float64` 精确实现如下：
- **FetchPush / FetchSlide**（单位 `m`）：精确 3D 有向包围盒间距离（OBB-to-OBB），包含 15 轴分离轴（SAT）重叠判定、16 组顶点到盒表面距离与 144 组采用无相消叉积公式的闭式 3D 线段间距离（Codex 复验 $1^\circ$ 旋转反例 `14.9539 mm`、近平行线段反例误差 $1.11\times 10^{-16} < 10^{-15}$）；
- **CW-Pushing**（单位 `m`）：精确 3D 三指尖球体（缩放半径 $0.23 \approx 0.01495\text{ m}$）到定向立方体 OBB 的最小表面距离；
- **PushT**（单位 `px`）：精确 2D 圆形执行器（半径 $15.0\text{ px}$）到 T 形块两个有效矩形部件的最小表面距离（彻底消除了旧球体近似将非对称 T 形块远处位置误判为接触的误差，例如 `persistent_gain_high` 种子 `9840012` 由旧误算 `5.22 px` 纠正为精确值 `23.32 px > 10.0 px`）。

3. **四类预根切片集合定义**：

$$\mathcal{M}_{\mathrm{full}} = \{1,\dots,128\}, \qquad \mathcal{M}_{\mathrm{slide}} = \{i : d_{\mathrm{slide},xy}^{(i)} \ge \tau_{\mathrm{slide}}\}$$

$$\mathcal{M}_{\mathrm{con+slide}} = \left\{i : d_{\mathrm{slide},xy}^{(i)} \ge \tau_{\mathrm{slide}} \;\land\; g_{\mathrm{surf}}^{(i)} \le \tau_{\mathrm{contact}}\right\}, \qquad \mathcal{M}_{\mathrm{unexc}} = \left\{i : d_{\mathrm{slide},xy}^{(i)} < \tau_{\mathrm{slide}}\right\}$$

其中 3D 米制域（`fetch_push`、`fetch_slide`、`cw_pushing`）采用 $\tau_{\mathrm{slide}} = 0.02\text{ m}$、$\tau_{\mathrm{contact}} = 0.015\text{ m}$；2D 像素域（`pusht`）采用 $\tau_{\mathrm{slide}} = 15.0\text{ px}$（等于执行器半径）、$\tau_{\mathrm{contact}} = 10.0\text{ px}$。**诚实语义界定**：$\mathcal{M}_{\mathrm{unexc}}$ 严格表示「低于预根平面滑行位移阈值」，并非断言历史完全零信息（如下表所示，`cw_pushing` 未滑行子集中平均仍有 `13.0/128` 根满足 $g_{\mathrm{surf}} \le 0.015\text{ m}$ 接近接触）。

4. **核心反事实预测与物理溯因因果指标公式**：
   - **被动刚体反事实效应决定系数 $R^2_{\mathrm{eff}}$**：记同根下不同反事实分支 $b_1, b_2 \in \{0,1,2\}$ 的被动刚体位移差（反事实净效应）真值为 $\Delta \mathbf{y}_{i,h}^{\mathrm{eff}} = \Delta \mathbf{p}_{i,h}^{(b_1)} - \Delta \mathbf{p}_{i,h}^{(b_2)}$，模型预测为 $\Delta \widehat{\mathbf{y}}_{i,h}^{\mathrm{eff}}$，则在切片 $\mathcal{M}$ 上：

$$\mathrm{RMSE}_{\mathrm{eff}}(\mathcal{M}) = \sqrt{\frac{1}{|\mathcal{M}|}\sum_{i \in \mathcal{M}} \left\|\Delta \widehat{\mathbf{y}}_{i,h}^{\mathrm{eff}} - \Delta \mathbf{y}_{i,h}^{\mathrm{eff}}\right\|_2^2}, \qquad R^2_{\mathrm{eff}}(\mathcal{M}) = 1 - \frac{\sum_{i \in \mathcal{M}}\left\|\Delta \widehat{\mathbf{y}}_{i,h}^{\mathrm{eff}} - \Delta \mathbf{y}_{i,h}^{\mathrm{eff}}\right\|_2^2}{\sum_{i \in \mathcal{M}}\left\|\Delta \mathbf{y}_{i,h}^{\mathrm{eff}} - \overline{\Delta \mathbf{y}}_{\mathcal{M}}^{\mathrm{eff}}\right\|_2^2}$$

   - **严格同种子交集配对的历史物理交互指标 $I_{\mathrm{hist}}^{\mathrm{phys}}$**：对条件 $c$（如低/高摩擦、低/高质量）与即时扰动对照条件 $c_{\mathrm{fresh}}$（`fresh_disturbance`，其历史在根前并无持久物理偏移），仅在**精确共同有效种子交集** $\mathcal{S}_{c,\mathrm{fresh}} = \mathcal{M}_s(c) \cap \mathcal{M}_s(c_{\mathrm{fresh}})$ 上计算引入完整历史相对丢弃历史（`no_history`）的误差降幅差：

$$\Delta_{\mathrm{hist}}(c;\,\mathcal{S}) = \mathrm{RMSE}_{\mathrm{eff}}^{\mathrm{no\_hist}}(c;\,\mathcal{S}) - \mathrm{RMSE}_{\mathrm{eff}}^{\mathrm{full\_hist}}(c;\,\mathcal{S})$$

$$I_{\mathrm{hist}}^{\mathrm{phys}}(c) = \Delta_{\mathrm{hist}}\!\left(c;\,\mathcal{S}_{c,\mathrm{fresh}}\right) - \Delta_{\mathrm{hist}}\!\left(c_{\mathrm{fresh}};\,\mathcal{S}_{c,\mathrm{fresh}}\right)$$

   **物理意义**：$\Delta_{\mathrm{hist}} > 0$ 表示引入预根历史有助于降低预测误差；但单看 $\Delta_{\mathrm{hist}}(c)$ 会混杂「短期运动学惯性延续」与「隐藏物理参数辨识」。减去同种子上的即时扰动历史增益 $\Delta_{\mathrm{hist}}(c_{\mathrm{fresh}})$ 后，只有当模型真正从历史中提取出**跨时间持久的隐藏物理参数**（摩擦/质量）并转化为比一般运动学历史更大的预测收益时，$I_{\mathrm{hist}}^{\mathrm{phys}} > 0$。

   - **严格同供体配对的受控潜变量交换 $\Delta z_{\mathrm{swap}}^{\mathrm{legacy/reprior}}$**：对物理条件 $c$ 与其反向物理条件 $\bar{c}$（如 `frozen_friction_low` $\leftrightarrow$ `frozen_friction_high`、`frozen_mass_low` $\leftrightarrow$ `frozen_mass_high`），严格从共同激励供体池 $\mathcal{P}_{c,\bar{c}} = \mathcal{M}_s(c) \cap \mathcal{M}_s(\bar{c})$ 中抽取与目标根 $i$ 不同的**完全同一供体种子索引** $j(i) \neq i$（零全集回退），将供体的物理潜变量 $(\mathbf{z}_{\mathrm{kin}}, \mathbf{z}_{\mathrm{con}})$ 注入目标根，比较「注入反向物理供体」与「注入同向物理供体」的被动刚体位移预测误差差：

$$\Delta z_{\mathrm{swap}}^{\mathrm{mode}}(c) = \mathrm{RMSE}_{\mathrm{disp}}\!\left(z_{\mathrm{swap\_cross}}^{\mathrm{mode}}(c \leftarrow \bar{c}_{j(i)})\right) - \mathrm{RMSE}_{\mathrm{disp}}\!\left(z_{\mathrm{swap\_same}}^{\mathrm{mode}}(c \leftarrow c_{j(i)})\right)$$

   其中 `mode = legacy` 保持原根图先验 $\mathbf{g}_{\mathrm{prior}}$ 不变，而 `mode = reprior` 经由 `recompute_prior_g_s65l` 用替换后的 $(\mathbf{z}_{\mathrm{kin}}, \mathbf{z}_{\mathrm{con}})$ **一致重算**图先验 $\mathbf{g}_{\mathrm{prior}}'$。**物理意义**：若模型确已将摩擦/质量编码进 $(\mathbf{z}_{\mathrm{kin}}, \mathbf{z}_{\mathrm{con}})$ 并通过因果图影响未来动力学，则注入反向物理潜变量必使预测劣化多于同向物理潜变量，即 $\Delta z_{\mathrm{swap}}^{\mathrm{reprior}} > 0$。

---

### 2.2 四域全量与预根激励子集样本数统计（零未来泄漏）

完整统计自 `ws1_expB_v2_preroot_eval_s6501.json`（明细表已归档于 [ws1_preroot_sample_counts_s6501.csv](tables/ws1_preroot_sample_counts_s6501.csv)）：

| 域 | 有效条件数 | 几何模型与单位 | 阈值 $(\tau_{\mathrm{slide}}, \tau_{\mathrm{contact}})$ | 全量均值 / 总根数 | `excited_slide` 均值（占比 / 总数） | `excited_contact` 均值（总数） | `contact_and_slide` 均值（占比 / 总数） | `unexcited_no_slide` 均值（占比 / 总数） | 未滑行但接近接触 均值（总数） |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fetch_push`** | 8 | 精确 3D OBB-OBB (`m`) | `(0.02, 0.015)` | `128.0 / 1024` | **127.5** (`99.6%` / `1020`) | 127.38 (`1019`) | **126.88** (`99.1%` / `1015`) | 0.50 (`0.4%` / `4`) | 0.50 (`4`) |
| **`fetch_slide`** | 8 | 精确 3D OBB-OBB (`m`) | `(0.02, 0.015)` | `128.0 / 1024` | **127.5** (`99.6%` / `1020`) | 111.25 (`890`) | **110.75** (`86.5%` / `886`) | 0.50 (`0.4%` / `4`) | 0.50 (`4`) |
| **`cw_pushing`** | 8 | 精确 3D 球-OBB (`m`) | `(0.02, 0.015)` | `128.0 / 1024` | **65.75** (`51.4%` / `526`) | 54.12 (`433`) | **41.12** (`32.1%` / `329`) | **62.25** (`48.6%` / `498`) | **13.00** (`104`) |
| **`pusht`** | 4 | 精确 2D 圆-双矩形 (`px`) | `(15.0, 10.0)` | `128.0 / 512` | **120.5** (`94.1%` / `482`) | 118.25 (`473`) | **113.50** (`88.7%` / `454`) | 7.50 (`5.9%` / `30`) | 4.75 (`19`) |

其中 **`cw_pushing` 是唯一存在大比例未滑行样本的域**（逐条件样本分布如下，全部 8 条件每条件均为 `128` 根）：

| `cw_pushing` 条件 | `full` | `excited_slide` | `excited_contact` | `contact_and_slide` | `unexcited_no_slide` | `unexcited_but_contact` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `id` | 128 | 65 | 62 | 45 | 63 | 17 |
| `frozen_friction_low` | 128 | 77 | 45 | 37 | 51 | 8 |
| `frozen_friction_high` | 128 | 64 | 67 | 50 | 64 | 17 |
| `frozen_mass_low` | 128 | 71 | 57 | 46 | 57 | 11 |
| `frozen_mass_high` | 128 | 68 | 58 | 44 | 60 | 14 |
| `persistent_gain_low` | 128 | 50 | 41 | 29 | 78 | 12 |
| `persistent_gain_high` | 128 | 73 | 56 | 43 | 55 | 13 |
| `fresh_disturbance` | 128 | 58 | 47 | 35 | 70 | 12 |

---

### 2.3 全部 14 模型真实实测指标主表（同三域 `common_3dom`：FetchPush + FetchSlide + CW-Pushing）

以下全部真实数值提取自 `results/stage65l_abduct_ctrl/ws1_expB_v2_preroot_eval_s6501.json`（完整 CSV 源表见 [ws1_expB_preroot_14models_summary_s6501.csv](tables/ws1_expB_preroot_14models_summary_s6501.csv)，按同三域 H1 `excited_slide` OOD 冻结物理反事实效应 $R^2$ 降序排列；无图基线无结构化物理潜变量与 `prior_g`，故交换差值记为 `—`）：

| 排名 | 模型标识 | 来源/步数 | H1 ID $R^2$ (全量) | H1 OOD 物理 $R^2$ (`full` / `slide` / `con+sl`) | H5 OOD 物理 $R^2$ (`full` / `slide` / `con+sl`) | H1 配对 $I_{\mathrm{hist}}^{\mathrm{phys}}$ (`full` / `slide` / `con+sl`) | H5 配对 $I_{\mathrm{hist}}^{\mathrm{phys}}$ (`full` / `slide`) | H1 $\Delta z_{\mathrm{swap}}$ (`leg` / `rep`, `slide`) | H5 $\Delta z_{\mathrm{swap}}^{\mathrm{rep}}$ (`slide`) | $\max|\Delta \mathbf{g}_{\mathrm{prior}}|$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`b1_nodom_5xphys_20k`** | 65g / 20k | **+53.60%** | **+44.84% / +45.13% / +44.48%** | **+30.74% / +30.97% / +29.38%** | `-0.0041 / -0.0101 / -0.0142` | **`+0.0045 / +0.0060`** | **`+0.0024 / +0.0025`** | **`+0.0068`** | `0.493` |
| 2 | `b1_numerics_min` | 65f / 5k | +48.28% | +42.41% / **+45.11%** / +44.20% | +20.01% / +21.88% / +19.13% | `-0.0068 / -0.0069 / -0.0130` | `-0.0367 / -0.0318` | `-0.0011 / -0.0011` | `-0.0004` | `0.950` |
| 3 | `b1_5xphys_5k` | 65g / 5k | +47.02% | +40.88% / +44.26% / +42.61% | +21.30% / +23.69% / +21.47% | `-0.0064 / -0.0044 / -0.0045` | `-0.0222 / -0.0199` | `-0.0005 / -0.0003` | `+0.0018` | `0.549` |
| 4 | `b1_no_dom_emb_hdrop` | 65f / 5k | +47.33% | +39.49% / +43.06% / +43.13% | +24.41% / +25.31% / +24.90% | `-0.0044 / -0.0097 / -0.0293` | `-0.0026 / -0.0200` | `+0.0006 / +0.0006` | `+0.0014` | `0.736` |
| 5 | `b1_canon` | 65d / 5k | +44.44% | +39.90% / +42.59% / +40.99% | +21.67% / +22.63% / +20.63% | `-0.0054 / -0.0096 / -0.0169` | `-0.0274 / -0.0311` | `+0.0001 / +0.0001` | `+0.0005` | `0.547` |
| 6 | `b1_numerics_min_no_dom_emb_hdrop` | 65h / 5k | +48.13% | +39.92% / +42.02% / +42.15% | +21.15% / +21.56% / +20.51% | `-0.0023 / -0.0052 / -0.0065` | `-0.0046 / -0.0137` | `-0.0011 / -0.0012` | `-0.0004` | `0.312` |
| 7 | `b1_nodom_5xphys_5k` | 65g / 5k | +48.40% | +40.12% / +41.36% / +39.73% | +22.63% / +23.90% / +22.00% | `-0.0066 / -0.0125 / -0.0128` | `-0.0090 / -0.0143` | `+0.0001 / +0.0001` | `+0.0025` | `0.352` |
| 8 | `b1_no_dom_emb` | 65f / 5k | +42.27% | +38.31% / +41.30% / +42.40% | +19.73% / +19.79% / +19.24% | `-0.0052 / -0.0151 / -0.0226` | `-0.0206 / -0.0290` | `-0.0003 / -0.0002` | `-0.0006` | `0.512` |
| 9 | `b1_no_dom_emb_phys_abd` | 65f / 5k | +44.30% | +39.23% / +40.82% / +40.44% | +21.87% / +23.42% / +23.14% | **`+0.0010 / +0.0015 / +0.0050`** | **`+0.0115 / +0.0042`** | `-0.0020 / -0.0021` | `-0.0008` | `0.930` |
| 10 | `b1_nodom_oldphys_5k` | 65g / 5k | +41.61% | +35.28% / +37.65% / +36.94% | +20.66% / +20.24% / +19.24% | `-0.0037 / -0.0084 / -0.0141` | `-0.0106 / -0.0097` | `+0.0003 / +0.0003` | `+0.0012` | `0.479` |
| 11 | `ab_v92_no_inv` | 65 / 5k | +39.36% | +36.61% / +37.58% / +36.50% | +18.08% / +18.79% / +18.01% | `-0.0024 / -0.0049 / -0.0100` | `-0.0196 / -0.0192` | `-0.0001 / -0.0001` | `-0.0003` | `0.486` |
| 12 | `cf_jepa_s65d_5k_prospective` | 65d / 5k | -120.55% | -171.58% / -196.22% / -174.51% | -14.58% / -16.31% / -15.96% | `+0.0002 / +0.0001 / -0.0002` | `+0.0064 / +0.0071` | `—` | `—` | `0.000` |
| 13 | `lewm_s65d_5k` | 65d / 5k | -148.96% | -203.11% / -238.29% / -211.34% | -9.76% / -10.36% / -10.54% | `+0.0001 / +0.0022 / +0.0027` | `+0.0008 / +0.0001` | `—` | `—` | `0.000` |
| 14 | `fork_jepa_s65d_5k_matched` | 65d / 5k | -179.30% | -247.21% / -279.49% / -247.41% | -10.46% / -11.75% / -11.07% | `+0.0001 / -0.0017 / -0.0050` | `+0.0002 / +0.0014` | `—` | `—` | `0.000` |

> **四域全集（`all_active_dom`，含 `PushT` 持续动作增益条件）补充验证**：在 `PushT` 持续增益条件（`persistent_gain_low/high`，滑行激励 `122/128` 根）上，`b1_nodom_5xphys_20k` 取得最高 H1 效应 $R^2$（`full +74.5%` / `excited_slide +74.8%` / `contact_and_slide +76.0%`，四域 ID 均值 `+60.06%`），大幅领先无图基线（`Fork-JEPA +22.7%`、`LeWM +17.2%`、`CF-JEPA -5.4%`）；在增益控制潜变量交换 $\Delta z_{\mathrm{swap,ee}}^{\mathrm{reprior}}$ 上，`ab_v92_no_inv`（`+0.0038`）、`b1_no_dom_emb_hdrop`（`+0.0031`）与 `b1_numerics_min_no_dom_emb_hdrop`（`+0.0031`）表现出清晰正向响应。

---

### 2.4 `CW-Pushing` 关键切片对照与核心科学诊断

由于 `CW-Pushing` 是唯一同时具备大样本未滑行子集（`unexcited_no_slide`，4 冻结物理条件均值 `n=58`）与滑行激励子集（`excited_slide`，均值 `n=70`）的物理域，直接对比两者的受控潜变量交换差值 $\Delta z_{\mathrm{swap}}^{\mathrm{reprior}}$ 成为检验「未滑行稀释效应」的关键试金石：

| 代表模型（WhatIf 家族） | `CW-Pushing` H1 OOD $R^2$ (`unexc` → `slide`) | `CW-Pushing` H1 $\Delta z_{\mathrm{swap}}^{\mathrm{reprior}}$ (`unexc` → `slide` → `con+sl`) | `CW-Pushing` H5 $\Delta z_{\mathrm{swap}}^{\mathrm{reprior}}$ (`unexc` → `slide` → `con+sl`) | 激励子集相对未滑行的潜变量响应倍数 |
| :--- | :---: | :---: | :---: | :---: |
| **`b1_nodom_5xphys_20k`**（5× + 20k） | `+36.0%` → `+26.8%` | `+0.0011` → **`+0.0092`** → **`+0.0090`** | `+0.0009` → **`+0.0199`** → **`+0.0116`** | **H1 `8.4×`，H5 `22.1×`** |
| `b1_no_dom_emb_hdrop`（1× + 5k） | `+0.9%` → `+15.4%` | `+0.0005` → `+0.0019` → `-0.0025` | `+0.0009` → `+0.0052` → `+0.0005` | H1 `3.8×`，H5 `5.8×` |
| `b1_5xphys_5k`（5× + 5k） | `+25.8%` → `+28.0%` | `-0.0003` → `-0.0002` → `+0.0005` | `+0.0008` → `+0.0039` → `+0.0054` | H5 `4.9×` |
| `b1_nodom_5xphys_5k`（5× + 5k） | `+27.0%` → `+22.2%` | `-0.0003` → `+0.0007` → `+0.0007` | `+0.0003` → `+0.0031` → `+0.0016` | H5 `10.3×` |
| `b1_canon`（1× + 5k 基准） | `+12.5%` → `+19.5%` | `-0.0003` → `+0.0010` → `+0.0011` | `+0.0009` → `+0.0034` → `-0.0012` | H5 `3.8×` |

![Stage 65l WS1：ExpB_v2 预根接触/滑行激励子集 14 模型全量重评结果](fig_s65l_ws1_expB_preroot_14models_zh.png)

> **图 1（WS1 中文图注）**：Stage 65l WS1 全部 14 模型在 `ExpB_v2` 预根激励切片上的真实重评结果（源数据：`ws1_expB_v2_preroot_eval_s6501.json`、[ws1_expB_preroot_14models_summary_s6501.csv](tables/ws1_expB_preroot_14models_summary_s6501.csv)）。  
> - **子图 A**：四域预根激励样本分布（每条件均值 / 128）。`FetchPush`、`FetchSlide`、`PushT` 绝大部分样本（`94.1%~99.6%`）已满足预根滑行激励，而 `CW-Pushing` 有 **`48.6%`（`62.25/128`）** 低于 `2 cm` 滑行阈值（其中 `13.0/128` 为接近接触但未滑行）。  
> - **子图 B**：全部 14 模型同三域 H1 OOD 物理反事实效应 $R^2$（采用断轴同时精准呈现 11 个 WhatIf 正值区与 3 个无图 JEPA/LeWM 负值区）。全部 11 个 WhatIf 模型在剔除未滑行根后 $R^2$ 一致上升（`+0.30 pp ~ +3.57 pp`，`b1_nodom_5xphys_20k` 达 **`+45.13%`**），而无图基线全部位于 `-196% ~ -279%`。  
> - **子图 C**：11 个 WhatIf 模型同三域配对历史物理交互 $I_{\mathrm{hist}}^{\mathrm{phys}}$（H1 全量 vs H1 滑行激励 vs H5 滑行激励）。即便过滤未滑行样本，10/11 个仅以在线前瞻损失训练的模型 H1 $I_{\mathrm{hist}}^{\mathrm{phys}}$ 仍为负值；`b1_nodom_5xphys_20k` 在更长视界 H5 滑行激励上转正至 **`+0.0060`**，`b1_no_dom_emb_phys_abd` 是唯一 H1/H5 均正但总体精度较低的模型。  
> - **子图 D**：`CW-Pushing` 未滑行 vs 滑行激励下一致重算潜变量交换差值 $\Delta z_{\mathrm{swap}}^{\mathrm{reprior}}$。`b1_nodom_5xphys_20k` 在滑行激励子集上展现出显著涌现的物理潜变量因果响应（H1 `+0.0092` 为未滑行的 **`8.4×`**，H5 `+0.0199` 为未滑行的 **`22.1×`**）。

**WS1 核心科学结论（精准区分两种成因）**：
1. **未滑行样本确实稀释了 `CW-Pushing` 的物理潜变量信号**：在 5× 物理随机化 + 20k 步充分训练下，`b1_nodom_5xphys_20k` 已经在 $(\mathbf{z}_{\mathrm{kin}}, \mathbf{z}_{\mathrm{con}})$ 中编码了真实的摩擦/质量信息；当剔除 `CW-Pushing` 中占 `48.6%` 的未滑行样本后，其一致重算潜变量交换信号由近零跃升 `8.4×`（H1）与 `22.1×`（H5），且 `reprior` 与 `legacy` 方向完全一致（排除固定旧 `prior_g` 假象，同时 `max|Δprior_g| = 0.312~0.950` 证明图先验确实响应潜变量变化）。
2. **但「仅过滤未滑行样本」不足以让纯前瞻训练模型的 H1 $I_{\mathrm{hist}}^{\mathrm{phys}}$ 转正**：即使在 `99.6%` 已经滑行激励的 `FetchPush / FetchSlide` 与 `CW-Pushing` 激励子集上，几乎所有未引入跨分支溯因目标的 WhatIf 模型在 H1 上仍呈现 $\Delta_{\mathrm{hist}}(\text{fresh}) > \Delta_{\mathrm{hist}}(\text{frozen\_phys})$（例如 `b1_nodom_5xphys_20k` 为 `+0.0185` vs `+0.0062`，致使配对 $I_{\mathrm{hist}}^{\mathrm{phys}} = -0.0101$，直到 5 步展开 H5 才因摩擦/质量误差累积而反超转正至 `+0.0060`）。这说明仅靠前瞻单步损失训练的溯因器仍优先利用历史捕捉短期运动学惯性，对持久化隐藏物理参数的辨识仍处于欠监督状态——**这正是 WS3 引入显式跨分支预测溯因损失 $\mathcal{L}_{\mathrm{abduct}}$ 的最直接实证依据**。

---

## 三、WS2 实测结果：20k 世界模型 GMM-CEM CW3 P3 三方案对比（【已完成】）

### 3.1 控制器核心修复、三方案数学公式与物理意义

WS2 严格基于 Stage 65g 已完成验收的 20k 世界模型 **`b1_nodom_5xphys_20k`**（`best@18000` EMA 权重，`SHA-256 = 53c4c6ba039b6ff38b7d370645f22b523151f021c5919edb708432cf6670297a`，绝不冒用旧 `b1_canon`），在 `CleanACMPCV2`（`clean_ac_mpc_v2_s65l.py` 与 `cw_p3_schemes_s65l.py`）中落实四项核心修复并对比三套同预算方案：

1. **统一候选与锚点评分目标（消除旧版锚点与候选不同标尺偏差）**：
   对任意候选轨迹、Brake 锚点、ZOH 锚点、GMM 分量均值及弱策略先验候选，全部先解码到**同一官方 9-DoF 末端位置坐标** $A \in [-1, 1]^{H_{\mathrm{roll}} \times 5 \times 9}$（物理工作空间 $[-0.5, 0.5]\times[-0.5, 0.5]\times[0.0, 0.5]\text{ m}$，`action_mode='end_effector_positions'`、`normalize_actions=True`、`skip_frame=10`），采用完全相同的统一目标：

$$J(A) = S_{\mathrm{off}}\!\left(\mathrm{rollout}(A)\right) - \frac{\lambda_{\mathrm{reg}}}{2}\,\left\|A_{0:H_{\mathrm{eff}}} - A_{\mathrm{reg}}\right\|_{\mathrm{mean}}^2$$

   其中采样中心默认 `sampling_center_mode = 'warm'`（热启动始终保留主分量 Comp 0，初始权重 `0.50`、标准差 $0.75\sigma_0$，弱策略先验仅在第 0 轮注入 `16/128` 候选而不劫持主分量），正则中心严格解耦为 `reg_center_mode = 'brake'`（$\lambda_{\mathrm{reg}} = 0.02$），避免采样中心与正则中心相互拉扯。

2. **精确 5 子步官方 CausalWorld 贝尔曼展开目标与训练视界硬锁**：
   每宏块由 `WMAdapter20kS65L._rollout_with_substeps_exact` 完整保留 5 个预测子步（块末状态与原生 `rollout_from_cache` 误差 `0.0`），并逐子步累加官方环境奖励公式（三域 5 子步公式误差 $4.98\times 10^{-8}\sim 9.16\times 10^{-7}$；`cw_pushing` 含从根时刻真实四元数启动的连续符号提升）：

$$S_{\mathrm{off}}(A) = \sum_{h=0}^{H_{\mathrm{roll}}-1} \gamma^h \left(\frac{1}{r_{\mathrm{scale}}}\sum_{s=1}^{5} r_{\mathrm{off}}\!\left(\widehat{\mathbf{s}}_{h,s},\, \widehat{\mathbf{s}}_{h,s-1},\, \mathbf{g}\right)\right) + \gamma^{H_{\mathrm{roll}}}\,V_\psi\!\left(\widehat{\mathbf{s}}_{H_{\mathrm{roll}}},\, \mathbf{g},\, \tau_{\mathrm{end}}\right)$$

   求解器核心强制硬锁训练覆盖视界上限 `TRAIN_HORIZON_CAP_S65L = 5`：

$$H_{\mathrm{eff}} \ge 1, \qquad L_{\mathrm{eff}} \ge 0, \qquad H_{\mathrm{eff}} + L_{\mathrm{eff}} \le \min\!\left(5,\; \texttt{max\_rollout\_blocks},\; \tau_{\mathrm{rem}}\right)$$

   由此将旧 Stage 65f/65i 中 `cw_picking` 与 `cw_stacking2` 超出训练覆盖的 `(H=4, L=2, 总计 6 块)` 严格收束为 **`(H_eff=4, L_eff=1, 总计 5 块)`**（三域实测 `max_rollout_blocks_observed = 5`）。

3. **维归一化 Soft-EM 高斯混合交叉熵优化（GMM-CEM, $K=3$）**：
   每轮对 Top-$E=16$ 精英赋予标准化 Softmax 权重 $w_e \propto \exp\big((J_e - \max J)/\tau_w\big)$，按扁平维度 $D = 2 H_{\mathrm{eff}} d_{\mathrm{knot}}$ 归一负对数似然计算软归属度并执行 EMA 更新（$\alpha = 0.65$），重拟合后施加以 $L_\infty > 10^{-3}$ 为门限的次分量互异性守护，防止多模态探索坍缩为单峰：

$$\rho_{e,k} = \frac{\exp\!\left(\big(\log \pi_k - \frac{1}{D}\mathrm{NLL}_k(\mathbf{k}_e)\big) / T_{\mathrm{resp}}\right)}{\sum_{j=1}^{K}\exp\!\left(\big(\log \pi_j - \frac{1}{D}\mathrm{NLL}_j(\mathbf{k}_e)\big) / T_{\mathrm{resp}}\right)}$$

4. **三种动作编码方案（统一映射至同一官方 `[-1, 1]^9` 空间，每宏块 `n_knots = 2`）**：
   - **匹配基线 `cw_4dof_fixed`**（`knot_dim = 4`，总搜索维度 $4 \times 2 \times 4 = \mathbf{32}$ 维）：保留 Stage 65f 质心平移 $(\Delta c_x, \Delta c_y, \Delta c_z)$ + 三指向心收拢 $\Delta s$ 编码，叠加全部控制器修复、20k 世界模型与 5 子步官方奖励对齐（绝不弱化基线）。
   - **方案 1 `cw_9dof_native`**（`knot_dim = 9`，总搜索维度 $4 \times 2 \times 9 = \mathbf{72}$ 维）：直接在官方三指 9-DoF 末端增量空间优化并映射至 `[-1, 1]^9`，具备满秩非对称三指操控能力（非对称目标重构误差 `0.0`）。
   - **方案 2 `cw_4dof_plus_9dof_res`**（`knot_dim = 13 = 4 + 9`，总搜索维度 $4 \times 2 \times 13 = \mathbf{104}$ 维）：4-DoF 基底协同运动 + 缩放逐指残差联合搜索：

$$\mathbf{a}_{\mathrm{total}}(\mathbf{k}_{\mathrm{base}}, \mathbf{k}_{\mathrm{res}}) = \mathrm{clip}\!\left(\mathrm{Decode}_{4\to 9}\!\left(\mathbf{k}_{\mathrm{base}};\, \mathbf{a}_0(\mathbf{x}_0)\right) + \alpha_{\mathrm{res}}\,\mathrm{cumsum}(\mathbf{k}_{\mathrm{res}}),\; -1,\; 1\right), \qquad \alpha_{\mathrm{res}} = 0.25$$

   当 $\mathbf{k}_{\mathrm{res}} = \mathbf{0}$ 时逐比特退化为精确 4-DoF 基底；反向编码热启动配备无饱和精确闭式有界分解 + 饱和节点词典序两阶段硬约束 LP（仅在 HiGHS 证明第一阶段 `status == 2` 不可行时进入第二阶段纯 $L_1$ 松弛，Codex 双反例误差 `1.49e-8` 与 `0.0`）。

---

### 3.2 实验版本、世界模型与计算预算核验表

| 配置维度 | WS2 三方案统一规格（Stage 65l） | 跨版本历史参照：Stage 65f `b1_canon` | 跨版本历史参照：Stage 65i `CleanACMPC` |
| :--- | :--- | :--- | :--- |
| **世界模型版本** | **`b1_nodom_5xphys_20k`**（`best@18000` EMA，5× 数据 `327,680` 根，`2.38M` 参数，无 `dom_emb`，`SHA-256 = 53c4c6ba039b...`） | `b1_canon`（5k 步，1× 数据，含 `dom_emb`） | `b1_canon`（5k 步，1× 数据，含 `dom_emb`） |
| **评测清单与回合数** | `manifest_official_task_s65.pt`（CW3 `SHA-256 = eee6784ade68...`，每域 **`n_eval = 32`**，合计 96 回合） | 同清单 8 域含 CW3（每域 `n_eval = 32`） | 同清单 8 域含 CW3（每域 `n_eval = 32`） |
| **在线奖励函数** | **精确 5 子步官方 CausalWorld 奖励公式** + 终端价值 $V_\psi$ | 旧版代理势能 + 终端价值（含 `p3_phi_tiebreak=0.15`） | 旧版代理势能 + 终端价值（含 `p3_phi_tiebreak=0.15`） |
| **离线价值/先验训练** | `6,000` 步/域（基于 Stage 65 HER 缓冲；*边界说明*：旧缓冲未存档中间子步，离线 critic 训练采用宏块端点近似） | `6,000` 步/域（共享冻结 65f critic/prior） | `6,000` 步/域（共享冻结 65f critic/prior） |
| **规划视界 `(H, L)`** | 全三域硬锁 **`H_eff = 4, L_eff = 1`（`H+L = 5`）** | `cw_pushing (4,1)=5`；`cw_picking/stacking2 (4,2)=6` | `cw_pushing (4,1)=5`；`cw_picking/stacking2 (4,2)=6` |
| **采样与迭代预算** | **`P = 128, E = 16, I = 4, K = 3`（GMM-CEM），`n_prior_rollouts = 16`，`γ = 0.98`，`λ_reg = 0.02`** | `P = 128, E = 16, I = 4`（单峰 CEM，`kl_lambda=0.02`） | `P = 128, E = 16, I = 4, K = 3`（GMM-CEM，`kl_lambda=0.02`） |
| **硬件 ECC 核验** | WP(GPU 5)、9-DoF(GPU 7)、4+9(GPU 9)、4-DoF(GPU 4) 起止全记录 **`0` 易失未纠正 ECC** | 历史 65f 已归档 | 历史 65i 已归档 |

---

### 3.3 WS2 三方案 CW3 P3 真实实测主表（同 20k 模型、同清单、同预算）

所有数值提取自 `ws2_p3_{cw_4dof_fixed, cw_9dof_native, cw_4dof_plus_9dof_res}_b1_nodom_5xphys_20k_full_n32_s6501.json`（完整 CSV 见 [ws2_cw_p3_3schemes_summary_s6501.csv](tables/ws2_cw_p3_3schemes_summary_s6501.csv)）：

| 方案（搜索维度） | 评测域 (`n=32`/域) | 官方 Final Success (命中数) | 官方 Substep Any (命中数) | 官方 Native Frac (中位数 / `>0` 回合 / 最大值) | 官方 Return 均值 (标准差 / 中位数) | 锚点回退率 | GMM 熵 | 单块规划耗时 (`ms`) | 总墙钟 (`s`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **基线: `cw_4dof_fixed`** (`32D`) | `cw_pushing` | `0.00%` (`0/32`) | `40.62%` (`13/32`) | `32.02%` (`34.25%` / `20/32` / `87.5%`) | `+12.485` (`7.18` / `+13.36`) | `0.88%` | `0.598` | `2076.1` | `3371.0` |
| | `cw_picking` | `0.00%` (`0/32`) | `0.00%` (`0/32`) | **`2.37%`** (`0.00%` / `3/32` / `45.1%`) | `+5.149` (`1.28` / `+5.17`) | `19.06%` | `0.586` | `1982.5` | `3212.4` |
| | `cw_stacking2` | `0.00%` (`0/32`) | `0.00%` (`0/32`) | **`23.27%`** (`15.67%` / `20/32` / `61.7%`) | **`+14.076`** (`6.45` / `+12.98`) | `3.87%` | `0.600` | `2105.0` | `6840.5` |
| | **CW3 三域均值** | **`0.00%`** | **`13.54%`** | **`19.22%`** | **`+10.570`** | **`7.94%`** | **`0.595`** | **`2054.5`** | **`13423.9`** |
| **方案 1: `cw_9dof_native`** (`72D`) | `cw_pushing` | **`6.25%`** (`2/32`) | `43.75%` (`14/32`) | `29.52%` (`27.76%` / `21/32` / **`95.7%`**) | **`+13.534`** (`6.62` / `+15.02`) | `16.38%` | `0.590` | `1787.1` | `2891.0` |
| | `cw_picking` | `0.00%` (`0/32`) | `0.00%` (`0/32`) | `1.33%` (`0.00%` / `3/32` / `31.0%`) | **`+5.452`** (`0.89` / `+5.41`) | `32.62%` | `0.587` | `1608.8` | `2596.8` |
| | `cw_stacking2` | `0.00%` (`0/32`) | `0.00%` (`0/32`) | `17.53%` (`18.32%` / `20/32` / `50.0%`) | `+14.041` (`4.29` / `+14.05`) | `27.19%` | `0.588` | `1775.8` | `5742.3` |
| | **CW3 三域均值** | **`2.08%`** | **`14.58%`** | **`16.13%`** | **`+11.009`** | **`25.40%`** | **`0.588`** | **`1723.9`** | **`11230.1`** |
| **方案 2: `cw_4dof_plus_9dof_res`** (`104D`) | `cw_pushing` | **`6.25%`** (`2/32`) | **`50.00%`** (`16/32`) | **`39.10%`** (`42.16%` / **`23/32`** / `90.2%`) | `+12.370` (`7.30` / `+13.93`) | `7.69%` | `0.589` | `1783.7` | `2935.1` |
| | `cw_picking` | `0.00%` (`0/32`) | `0.00%` (`0/32`) | `0.66%` (`0.00%` / `3/32` / `11.6%`) | `+5.207` (`0.90` / `+5.21`) | `24.06%` | `0.586` | `1671.6` | `2741.2` |
| | `cw_stacking2` | `0.00%` (`0/32`) | `0.00%` (`0/32`) | `13.34%` (`6.83%` / `20/32` / `50.0%`) | `+13.902` (`5.66` / `+15.63`) | `16.59%` | `0.593` | `1819.0` | `5976.7` |
| | **CW3 三域均值** | **`2.08%`** | **`16.67%`** | **`17.70%`** | **`+10.493`** | **`16.11%`** | **`0.589`** | **`1758.1`** | **`11653.0`** |

---

### 3.4 跨版本历史参照表（严格明示旧模型与旧奖励差异，绝不混同）

为提供客观坐标，下表并列历史 Stage 65f / Stage 65i 在相同 CW3 32 回合种子清单上的实测参照（注意：下表均使用旧 5k 世界模型 `b1_canon` 与旧版代理势能目标，且 `cw_picking/stacking2` 视界为 `4+2=6`，**与 Stage 65l WS2 不属于同一版本控制变量组**）：

| 历史参照组（旧模型/旧代理目标） | CW3 Final | CW3 Any | CW3 Native | CW3 Return | `cw_pushing` (F / A / N / R) | `cw_picking` (F / A / N / R) | `cw_stacking2` (F / A / N / R) | 单块耗时 (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 65f `b1_canon` (5k, 旧 4-DoF CEM) | `4.17%` | `14.58%` | `21.40%` | `+0.68` | `12.5% / 43.8% / 38.6% / +2.46` | `0.0% / 0.0% / 1.9% / -0.21` | `0.0% / 0.0% / 23.7% / -0.21` | `6353.7` |
| Stage 65i `ctrl_full_gmm_cem` (5k, 4-DoF GMM-CEM) | `6.25%` | `15.62%` | `24.01%` | `+0.53` | `18.8% / 46.9% / 49.6% / +2.02` | `0.0% / 0.0% / 1.4% / +0.22` | `0.0% / 0.0% / 21.1% / -0.65` | `2377.7` |
| Stage 65i `ctrl_full_prior_gmm` (5k, 先验中心 GMM) | `4.17%` | `15.62%` | `24.48%` | `+1.91` | `12.5% / 46.9% / 53.1% / +5.51` | `0.0% / 0.0% / 1.1% / +0.84` | `0.0% / 0.0% / 19.3% / -0.62` | `1844.4` |
| Stage 65f `prior_only` (仅离线策略，无规划) | `0.00%` | `1.04%` | `3.84%` | `-9.32` | `0.0% / 3.1% / 6.6% / -6.89` | `0.0% / 0.0% / 0.0% / -8.35` | `0.0% / 0.0% / 5.0% / -12.71` | `121.3` |
| Stage 65f `hold_a0` (零动作保持) | `0.00%` | `0.00%` | `9.62%` | `-6.38` | `0.0% / 0.0% / 8.3% / -6.27` | `0.0% / 0.0% / 3.4% / -7.18` | `0.0% / 0.0% / 17.1% / -5.67` | `80.8` |

![Stage 65l WS2：20k 世界模型 GMM-CEM CW3 P3 三方案实测结果](fig_s65l_ws2_cw_p3_3schemes_zh.png)

> **图 2（WS2 中文图注）**：Stage 65l WS2 基于 20k 世界模型 `b1_nodom_5xphys_20k`（`best@18000` EMA）的 CW3 P3 三方案真实实测对比（源数据：`ws2_p3_*_b1_nodom_5xphys_20k_full_n32_s6501.json`、[ws2_cw_p3_3schemes_summary_s6501.csv](tables/ws2_cw_p3_3schemes_summary_s6501.csv)，虚线浅灰柱为明确隔离标注的跨版本 Stage 65i 旧 5k 模型参照）。  
> - **子图 A**：官方子步任意成功（实心柱）与终态成功（斜线叠柱）。在 `CW-Pushing` 上，`4+9 残差` 达 **`50.0%` Any / `6.2%` Final**、`9-DoF 原生` 达 **`43.8%` Any / `6.2%` Final**，双双突破匹配基线 `修复 4-DoF`（`40.6%` Any / `0.0%` Final）；但 `CW-Picking` 与 `CW-Stacking2` 全方案均为 `0.0% (0/32)`。  
> - **子图 B**：官方原生主指标 `Native Frac`。`CW-Pushing` 上 `4+9 残差` 达 **`39.1%`**（超基线 `+7.1 pp`），而 `CW-Stacking2` 上低维 `修复 4-DoF` 保持最高 `23.3%`。  
> - **子图 C**：官方回合累计奖励均值。精确 5 子步官方奖励对齐将三方案 CW3 官方回报集体拉升至 **`+10.49 ~ +11.01`**（`9-DoF 原生` 最高 **`+11.01`**），相较旧代理奖励（`65i +0.53`、`65f +0.68`）实现跨越式改善。  
> - **子图 D**：控制器诊断（锚点回退率与单块规划耗时）。高维搜索空间使锚点回退率由 4-DoF `7.9%` 升至 4+9 残差 `16.1%` 与 9-DoF 原生 `25.4%`，同时硬锁 `H+L <= 5` 将规划耗时较 65f（`6354 ms/blk`）压缩 **`3.1× ~ 3.7×`**（`1724 ~ 2055 ms/blk`）。

**WS2 客观机制总结（正向收获与诚实瓶颈并呈）**：
1. **官方奖励对齐与灵巧推动的明确正向收益**：统一目标与 5 子步官方奖励对齐使三方案 CW3 官方回报集体跃升约 `+10` 分（`cw_pushing +12.37~+13.53`、`cw_picking +5.15~+5.45`、`cw_stacking2 +13.90~+14.08`），远超 `prior_only`（`-9.32`）与 `hold_a0`（`-6.38`）；同时在 `cw_pushing` 上，开放 9-DoF 独立指端自由度使 `cw_4dof_plus_9dof_res` 在 `Any`（`50.00%`, `16/32`）与 `Native Frac`（`39.10%`）领先，使 `cw_9dof_native` 在 `Official Return`（`+13.534`）领先，且双双实现 `Final 0.00% -> 6.25% (2/32)` 突破。
2. **明确暴露的三项核心剩余瓶颈**：
   - **高维采样预算瓶颈**：在固定 `P=128, I=4` 预算下，72 维（9-DoF）与 104 维（4+9 残差）搜索空间显著抬高了 Brake/ZOH 锚点回退率（CW3 均值 `25.4%` 与 `16.1%`，对比 32 维 4-DoF 仅 `7.9%`），导致在 `cw_stacking2` 上高维方案的 `Native Frac`（`17.5% / 13.3%`）反而不及低维 4-DoF（`23.3%`）；
   - **密集奖励 vs 终态稳定度权衡**：对比跨版本 65i（旧代理势能 `cw_pushing Final 18.8%`、`Return +2.02`），WS2 精确对齐密集官方奖励后虽大幅提高全程接近度与回报（`+13.53`）及瞬时目标达成率（`Any 50.0%`），但 `Final Success`（`6.25%`）偏低，反映单纯最大化密集子步回报缺乏末段精确驻留锁定机制；
   - **`cw_picking / cw_stacking2` 零成功尚未攻克**：两项需要三指协同夹持并竖直抬升/叠放的任务，在离线缓冲缺乏高质量抓取轨迹且采用端点近似 critic、视界上限 `5` 宏块条件下仍为 `0.00%` Final/Any，后续需结合高质量三指抓取数据与准确多子步价值监督攻关，而非盲目堆叠启发式控制器技巧。

---

## 四、WS3 三臂 20k 与恢复任务真实状态核实（【未完成，如实注明】）

### 4.1 跨分支预测溯因损失 $\mathcal{L}_{\mathrm{abduct}}$ 数学定义与隔离配置

在 5× 物理随机化数据（`327,680` 根，`40,960` 根/域；每根共享相同隐藏物理参数 $\phi_i$ 并含 $B=3$ 条分叉分支 $b \in \{0,1,2\}$）上，给定事实分支 $f \in \{0,1,2\}$，溯因器 $A_\theta$ 将根前历史 $\mathcal{H}_t$ 与事实一步转移 $(a_t^f, \mathbf{s}_{t+1}^f)$ 递推融合，仅更新物理潜变量 $(\mathbf{z}_{\mathrm{kin}}^{(f)}, \mathbf{z}_{\mathrm{con}}^{(f)})$ 并经 `recompute_prior_g_s65l` 一致重算图先验 $\mathbf{g}_{\mathrm{prior}}^{(f)}$，同时严格保持根时刻运动学缓存 $(h_{\mathrm{kin},0}, h_{\mathrm{con},0}, v_{\mathrm{carry},0}, a_{\mathrm{hist,last}}, \mathrm{mem}_{\mathrm{pre}})$ 不变。随后仅在**未观察分支** $b \neq f$ 上预测一步反事实转移：

$$\mathcal{L}_{\mathrm{abduct}} = \mathbb{E}_{b \neq f}\!\left[\ell\!\left(\widehat{\mathbf{s}}_{t+1}^{\,b},\; \mathbf{s}_{t+1}^{\,b}\right)\right] = \frac{1}{6}\sum_{f=0}^{2}\sum_{b \neq f} \ell_{\mathrm{pred}}\!\left(\widehat{\mathbf{s}}_{t+1}^{\,b}(f),\; \mathbf{s}_{t+1}^{\,b}\right) + \lambda_{\mathrm{sp}}\,\mathcal{R}_{\mathrm{sp}}\!\left(\mathbf{g}_{\mathrm{prior}}^{(f)}\right)$$

该设计严格排除 $b = f$（零未来泄漏捷径），并对无效事实分支在输入与损失两端实施全零掩码（预检实测无效分支损失差与梯度差均严格为 `0.0`，CUDA Graph 损失差与梯度差均严格为 `0.0`）。评测端严格区分**在线前瞻（Prospective Online：Nominal、Unified Contact、Phys-ID、Phys-OOD）**与**事后跨分支（Post-Hoc Cross-Branch：给定 $f=0$ 仅评 $b \in \{1,2\}$，配套 `2048/2048` 100% 不同回合且 $\|\Delta \phi\|_\infty > 0.05$ 错物理负对照）**。三支隔离 20k 训练臂配置如下（单种子 `6501`、`eff_bs = 128`）：

| 训练臂标识 | 优先级 | 精确起点变体 | `use_dom_emb` | `hdrop` | $\mathcal{L}_{\mathrm{abduct}}$ 权重 | 参数量 | 初始化 SHA-256（前 12 位） |
| :--- | :---: | :--- | :---: | :---: | :---: | ---: | :--- |
| **`b1_nodom_hdrop_5xphys_20k_abduct`** | **#1 优先** | `b1_no_dom_emb_hdrop` | `False` | `0.10` | `1.0` | `2,376,623` | `89729814d057`（与对照臂逐比特共享） |
| **`b1_nodom_hdrop_5xphys_20k`** | #2 并行 | `b1_no_dom_emb_hdrop` | `False` | `0.10` | `0.0` | `2,376,623` | `89729814d057`（与优先臂逐比特共享） |
| **`b1_s65h_combo_5xphys_20k`** | #3 并行 | `b1_numerics_min_no_dom_emb_hdrop` | `False` | `0.10` | `0.0` | `2,314,827` | `9caa84448f51`（6 项 numerics-min 开关全关） |

---

### 4.2 初跑失败核实与并行恢复任务实时状态（`2026-12-28 12:46 +08`）

经核查 `launch_manifest.json`、三份真实训练日志（`logs/ws3_train_*.log`）、`checkpoints/` 目录与现存进程，WS3 真实状态如下：

1. **`2026-12-26` 初跑三臂全于 Step 1000 失败（无检查点，无法续训）**：
   - 三臂在前 1000 步均成功完成 CUDA Graph 捕获并正常步进下降：`b1_nodom_hdrop_5xphys_20k_abduct` 由 `loss=24.0088` 降至 `10.9839`（`0.810 s/step`，GPU 9）；`b1_nodom_hdrop_5xphys_20k` 由 `19.6794` 降至 `8.7882`（`1.600 s/step`，GPU 0）；`b1_s65h_combo_5xphys_20k` 由 `20.3829` 降至 `9.4128`（`0.782 s/step`，GPU 6）。
   - 但在 **step 1000 首次验证**（早于 step 2000 首个 `.resume.pt` 存档点）时，三臂在 `train_abduct_5x_s65l.py:647` → `compute_decomposed_metrics_s63` 处抛出完全一致的异常：`ValueError: too many values to unpack (expected 3)`。根因为严格白名单前瞻函数 `predict_whatif_prospective_strict_s65l` 仅返回 `(pose_map, ep_map)` 二元组，未按验证/评测接口约定封装为 `(pose, proprio, e_prob)` 三元组。
   - 核查确认 `results/stage65l_abduct_ctrl/checkpoints/` 目录为空，无任何 `.pt` / `.resume.pt` / 优化器 / EMA / RNG 状态，**不可续训，必须从 0 步完整重新训练**。

2. **并行恢复任务 `agy_resume3_20261228` 已获 Codex R6 放行并重启从 0 步训练（尚无完训/评测结果）**：
   - 并行恢复代理 `agy_resume3_20261228`（守护 PID `1091451` / 主进程 PID `1091452`）已完成上述三元组返回值最小修复、全 8 域 `val_nom` 与 `val_phys_id` 端到端预检、单实例队列互斥锁与原子清单写入加固以及终版报告防误报校验，并刚于 **`2026-12-28 12:40 +08`** 通过服务器 Codex `gpt-6.3-astra / xhigh` 第 6 轮终审（**`VERDICT: PASS`**，Session `01a2baf2-ee72-7c93-8d36-4098afdeb81a`）。
   - 恢复后的持久队列（新守护 PID **`1250407`**，已安全替换旧空转队列 `2778751`）已于 `2026-12-28 12:45 +08` 在健康 GPU 上并行重启三臂从 0 步训练（全程跳过异常卡 GPU 2 与禁用卡 GPU 8）：

| WS3 作业 ID | 初跑状态 (`12-26`) | 恢复后实时状态 (`12-28 12:46 +08`) | 新分配 GPU / UUID | 新 PID | 有效结果说明 |
| :--- | :---: | :---: | :--- | :---: | :--- |
| `WS3_train_abduct_20k`（#1 优先） | `FAILED @ step 1000` | **`RUNNING`（0 步重训启动 `12:45:12`）** | GPU 4 (`GPU-af5485c9...`) | `1254828` | **尚无完训检查点与指标（预计 ~4.5h）** |
| `WS3_train_nodom_hdrop_20k` | `FAILED @ step 1000` | **`RUNNING`（0 步重训启动 `12:45:15`）** | GPU 1 (`GPU-231f6ab9...`) | `1255070` | **尚无完训检查点与指标（预计 ~4.5h）** |
| `WS3_train_s65h_combo_20k` | `FAILED @ step 1000` | **`RUNNING`（0 步重训启动 `12:45:19`）** | GPU 7 (`GPU-fb28a576...`) | `1255683` | **尚无完训检查点与指标（预计 ~4.5h）** |
| `WS3_eval_{abduct,nodom_hdrop,s65h_combo}_20k` | `PENDING` | **`PENDING`（待完训自动接续）** | 自动分配健康卡 | `-` | **未评测（Nominal/Contact/Phys-ID/OOD/Post-Hoc/ExpB 预根）** |
| `S65L_build_final_report_zh` | — | **`PENDING`（待三臂全评测后自动生成）** | CPU/自动 | `-` | 待完训后自动生成终版报告 `stage65l_final_full_report_zh.md` |

> **严格诚实声明**：本阶段报告**未等待 WS3 20k 重训完工即按要求优先发布已完成的 WS1 与 WS2 实测交付**；任何 WS3 最终评测指标（在线前瞻、统一接触图、Phys-ID/OOD、事后跨分支与 `ExpB_v2` 预根重评）均标明为**【未完成 / 未评测】**，绝不借用既有 `b1_nodom_5xphys_20k` 或 5k 模型替代。

---

## 五、服务器 Codex（`gpt-6.3-astra / xhigh`）全程监督结果与 GPU ECC 溯源

### 5.1 全部 4 条线 22 轮只读审查全记录（全程零 Claude 调用）

经逐一校验全部 22 份 `codex_*_stderr.log` 头部与 `codex_*_review.md` 末行结论，**全部 22 轮审查 100% 实证运行于 `OpenAI Codex v0.180.0`、精确模型 `gpt-6.3-astra`、推理档位 `reasoning effort = xhigh`**，从未静默降级或更换模型，且原始审查原文全部只读保留：

| 审查线 | 轮次 | 终审时间 | 终审 Session ID | 终审结论 | 核心审查修复项与定量预检门控验证 | 终审原文与验证文件 |
| :--- | :---: | :---: | :--- | :---: | :--- | :--- |
| **WS1（`ExpB_v2` 预根重评）** | 6 轮 (`r1..r5 FAIL → r6 PASS`) | `12-26 23:40 +08` | `01a2b301-df2a-76a1-9cd0-666735ea5469` | **`PASS`** | 零未来泄漏切片；全链路 `float64` 几何（PushT `9840012` 纠至 `23.32 px`，Fetch $1^\circ$ 反例 `14.9539 mm`，近平行线段 $1.11\times 10^{-16}$）；100% 同供体配对零回退；共同种子交集配对交互；`prior_g` 一致重算 | `codex_ws1_expB_r6_review.md`<br>`verify_ws1_expB_preroot_s65l.json` |
| **WS2（CW3 P3 官方三方案）** | 5 轮 (`r1..r4 FAIL → r5 PASS`) | `12-26 23:41 +08` | `01a2b303-5432-7262-8bc6-48aa22f6c528` | **`PASS`** | 锁定已完成 20k 模型 `b1_nodom_5xphys_20k`；统一候选/锚点目标；硬锁 $H+L \le 5$；三域 5 子步官方奖励误差 `4.98e-8 ~ 9.16e-7`；WM 封装误差 `0.0`；方案 2 双反例误差 `1.49e-8` / `0.0` 且仅 `status==2` 进二阶段 LP；结束 ECC 后原子发布 | `codex_ws2_cw_p3_r5_review.md`<br>`verify_ws2_cw_p3_s65l.json` |
| **WS3 初版（跨分支溯因训练评测）** | 5 轮 (`r1..r4 FAIL → r5 PASS`) | `12-26 23:32 +08` | `01a2b2fa-2306-7783-9721-a325e27fd721` | **`PASS`** | $\mathcal{L}_{\mathrm{abduct}}$ 严格排除 $b=f$；前瞻白名单隔离 `phys_params` 与未来真值；错物理负对照 `2048/2048` 100% 达标；CUDA Graph 损失/梯度差 `0.0`；无效分支泄漏 `0.0`；优先/对照臂 `init_sha256` 逐比特共享；PID 隔离原子落盘 | `codex_ws3_abduct_r5_review.md`<br>`verify_workstream3_abduct_s65l.json`<br>`verify_ws3_wrong_phys_donors_s65l.json` |
| **WS3 失败恢复修复（`agy_resume3`）** | 6 轮 (`r1..r5 FAIL → r6 PASS`) | `12-28 12:40 +08` | `01a2baf2-ee72-7c93-8d36-4098afdeb81a` | **`PASS`** | 修复 `predict_whatif_prospective_strict_s65l` 三元组返回并跑通 8 域双验证集；队列单实例互斥锁 + 原子写清单 + 禁止覆盖 `FAILED`；ECC 轨迹先于检查点原子发布；终版与独立绘图入口均强校验 17 个必需模型与四线审查原文 `PASS` | `codex_ws3_resume_fix_r6_review.md`<br>`verify_workstream3_abduct_s65l.json` |

![Stage 65l WS3 失败/恢复核实、Codex 监督记录与队列实时状态](fig_s65l_ws3_codex_status_zh.png)

> **图 3（WS3 状态与 Codex 监督中文图注）**：Stage 65l WS3 初跑失败核实、服务器 Codex 22 轮监督全矩阵与队列/ECC 总览（源数据：`logs/ws3_train_*.log`、`codex_*_stderr.log`/`_review.md`、`launch_manifest.json`、[stage65l_status_codex_summary_20261228.json](tables/stage65l_status_codex_summary_20261228.json)）。  
> - **子图 A**：WS3 三臂初跑前 1000 步真实训练总损失曲线（全部稳定下降）与 step 1000 首次验证 `ValueError` 中断点红线标示，明确标注无检查点且绝不冒用旧模型。  
> - **子图 B**：服务器 Codex（`OpenAI Codex v0.180.0 / gpt-6.3-astra / xhigh`）全部 4 条审查线 22 轮只读审查结果与 Session 短 ID 溯源，4 条线最终均获 `PASS`（含 `12-28 12:40` 刚通过的 WS3 恢复修复第 6 轮）。  
> - **子图 C**：全队列 11 项作业状态核实（WS1 `1/1 DONE`、WS2 `4/4 DONE`、WS3 训练初跑 `3/3 FAILED` 现已通过 R6 并重启重训、WS3 评测 `3/3 PENDING`）及全机 GPU ECC 合规摘要。  
> - *附注*：历史预检定量验证图原件仍完整保留于 [fig_stage65l_verify_and_preroot_zh.png](fig_stage65l_verify_and_preroot_zh.png) 供溯源对照。

---

### 5.2 GPU 授权与 ECC 硬件健康合规核验

严格遵照用户 `2026-12-26` 持久授权（「除了 8 号 GPU 其他都可以用」，写入 `AGENTS.md` 第 3 节）与异常卡零强跑护栏，Stage 65l 已完成实测作业与当前 GPU 健康核验如下：

| 物理 GPU | 设备 UUID | 易失未纠正 ECC | 待重映射行 | Stage 65l 调度与实测 ECC 合规记录 |
| ---: | :--- | ---: | :---: | :--- |
| **0** | `GPU-6df20086-cca1-dced-616d-455161fbe4f3` | `0` | `No` | 健康可用：曾运行 WS3 初跑对照臂（`0` ECC） |
| **1** | `GPU-231f6ab9-a9c4-3ad0-30a7-d67d6db27ae7` | `0` | `No` | 健康可用：**已完成 WS1 14 模型全量重评（起止 0 易失未纠正 ECC）**；现承接 WS3 恢复对照臂 PID `1255070` |
| **2** | `GPU-05d41226-e888-3593-3ffb-26be0ea49d95` | **`2`** | **`Yes`** | **自动跳过（ECC 异常不强行运行）**：`ecc_anomaly(volatile_uncorr=2, pending=Yes)` |
| **3** | `GPU-098268f7-b638-0cf1-f10b-455f44a0e93d` | `0` | `No` | 健康可用：待命承接后续评测 |
| **4** | `GPU-af5485c9-763e-2037-8573-8f55f0f47dea` | `0` | `No` | 健康可用：**已完成 WS2 `cw_4dof_fixed`（起止 0 易失未纠正 ECC）**；现承接 WS3 恢复优先溯因臂 PID `1254828` |
| **5** | `GPU-7f3d7620-e87d-6784-603e-20fef856e737` | `0` | `No` | 健康可用：**已完成 WS2 官方价值/先验训练（起止 0 ECC）** 与 WS3 恢复修复 8 域预检（0 ECC） |
| **6** | `GPU-ba67fc32-b2d5-504b-7df3-db1bae99d3a0` | `0` | `No` | 健康可用：曾运行 WS3 初跑组合臂（`0` ECC） |
| **7** | `GPU-fb28a576-d21f-030d-e0c4-d398bdc59d56` | `0` | `No` | 健康可用：**已完成 WS2 `cw_9dof_native`（起止 0 易失未纠正 ECC）**；现承接 WS3 恢复组合臂 PID `1255683` |
| **8** | `GPU-e6dd820a-259e-08f1-2286-f89e9a05386d` | **`2`** | **`Yes`** | **严格禁用未触碰**：`user_forbidden_gpu8_and_ecc_fault` |
| **9** | `GPU-471a9e47-e21f-d5a7-65f7-3947f65c0a56` | `0` | `No` | 健康可用：**已完成 WS2 `cw_4dof_plus_9dof_res`（起止 0 易失未纠正 ECC）** |

---

## 六、可追溯源文件、结构化源表与绘图脚本索引

- **本报告配套中文结果图（共 3 张新建实测图 + 1 张历史预检图）**：
  - WS1 14 模型重评图：[fig_s65l_ws1_expB_preroot_14models_zh.png](fig_s65l_ws1_expB_preroot_14models_zh.png)
  - WS2 CW3 P3 三方案图：[fig_s65l_ws2_cw_p3_3schemes_zh.png](fig_s65l_ws2_cw_p3_3schemes_zh.png)
  - WS3 失败/恢复与 Codex 22 轮监督图：[fig_s65l_ws3_codex_status_zh.png](fig_s65l_ws3_codex_status_zh.png)
  - 历史预检总览图（保留）：[fig_stage65l_verify_and_preroot_zh.png](fig_stage65l_verify_and_preroot_zh.png)
- **本报告配套结构化源数据表与复现绘图脚本**：
  - WS1 四域预根样本数明细表：[tables/ws1_preroot_sample_counts_s6501.csv](tables/ws1_preroot_sample_counts_s6501.csv)
  - WS1 全部 14 模型汇总指标表：[tables/ws1_expB_preroot_14models_summary_s6501.csv](tables/ws1_expB_preroot_14models_summary_s6501.csv)
  - WS2 CW3 P3 三方案与历史对照表：[tables/ws2_cw_p3_3schemes_summary_s6501.csv](tables/ws2_cw_p3_3schemes_summary_s6501.csv)
  - Stage 65l 队列状态与 Codex 22 轮审计摘要：[tables/stage65l_status_codex_summary_20261228.json](tables/stage65l_status_codex_summary_20261228.json)
  - 本报告资产生成脚本：[scripts/generate_stage65l_stage_report_assets.py](scripts/generate_stage65l_stage_report_assets.py)
- **原始实验产物与审查日志（位于 `results/stage65l_abduct_ctrl/`）**：
  - WS1 聚合与单模型 JSON：`ws1_expB_v2_preroot_eval_s6501.json`、`ws1_expB_v2_preroot_model_*_s6501.json`（14 份）
  - WS2 实测与 ECC JSON：`ws2_p3_{cw_4dof_fixed,cw_9dof_native,cw_4dof_plus_9dof_res}_b1_nodom_5xphys_20k_full_n32_s6501.json`、`ws2_train_wp_ecc_trace_s6501.json`
  - 预检与队列清单：`launch_manifest.json`、`verify_ws1_expB_preroot_s65l.json`、`verify_ws2_cw_p3_s65l.json`、`verify_workstream3_abduct_s65l.json`、`verify_ws3_wrong_phys_donors_s65l.json`
  - Codex 审查原文与日志：`codex_ws1_expB_r6_review.md`、`codex_ws2_cw_p3_r5_review.md`、`codex_ws3_abduct_r5_review.md`、`codex_ws3_resume_fix_r6_review.md` 及对应全部 22 轮 `*_stderr.log`
  - 公开进度与总结：`/home/kailais/whatif_review_20261124/agy_stage65l_report_20261228_progress.md`、`/home/kailais/whatif_review_20261124/agy_stage65l_report_20261228_answer.md`、`/home/kailais/whatif_review_20261124/agy_resume3_20261228_progress.md`
