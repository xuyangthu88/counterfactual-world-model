# 服务器 Codex（`gpt-6.3-astra` / `xhigh`）只读深度分析：用户问题 6 与控制器性能提升方法（2026-12-26）

> **生成时间**：`2026-12-26 20:58 +08` ｜ **实验仓库**：`/NFS/T5/kailais/others/WM/whatif-pushing`  
> **核心原则**：本目录**原样保留**服务器 Codex（精确解析模型 `gpt-6.3-astra`、推理档位 `xhigh`、沙箱 `read-only`）未经任何改写的完整公开答复；本页仅提供 AGY 简短中文导览与跨任务衔接说明，**绝不替代 Codex 原答**。  
> **合规声明**：纯只读分析与报告归档，零源码修改、零新实验启动、零 GPU 占用、零 Claude 调用、零干扰在轨训练/评测队列；严格遵守 `AGENTS.md` 中文报告与公式直接渲染规范。

---

## 1. 本目录交付文件与原答校验

| 文件 | 作用说明 | 完整性与校验 |
| :--- | :--- | :--- |
| [**`codex_q6_control_verbatim_answer.md`**](codex_q6_control_verbatim_answer.md) | **Codex 未经改写完整公开最终答复（主件，3,579 行）**，逐字节等价于服务器落盘件 `/home/kailais/whatif_review_20261124/agy_codex_q6_control_20261226_codex_answer.md` | `122,174` 字节；`SHA-256 = 67591cac6c0b9c19a663e323323f26c721846a8a04b35b533bde38a2494ed450` |
| [**`codex_invocation_evidence.md`**](codex_invocation_evidence.md) / [**`.json`**](codex_invocation_evidence.json) | **独立命令与实际解析模型核验证据**：含完整命令、`codex-cli 0.180.0`、stderr 头部与 `~/.codex/sessions/` 持久化 JSONL 双重核验 | 模型唯一解析 `gpt-6.3-astra`、档位 `xhigh`、会话 `01a2b25b-2a9f-7322-b4e5-e4b3194d2d83`、零静默替换 |
| **`README.md`**（本页） | AGY 简短中文导览与要点整合（仅作阅读入口，不替代原答） | 严格区分代码事实 / 实测数据 / 假说 / 待测试 |

---

## 2. AGY 简短中文整合（仅作导览，完整论证以 Codex 原答为准）

### 2.1 Codex 独立代码核查发现的六项高价值校准（【代码事实】与【实测数据】）

在本次 18 分钟只读深查（执行 211 次只读命令与 33 次上游论文/仓库检索）中，Codex 不仅系统回答了两大问题，还对照真实源码与磁盘 JSON 纠正了此前若干二手表述偏差：

1. **`full_p3_E6_notail` 正式八域 JSON 已于 `20:43` 落盘**（[`p3_clean_b1_canon_full_E6_notail_n32_d8_s6501.json`](../../results/stage65i_audit_ctrl/p3_clean_b1_canon_full_E6_notail_n32_d8_s6501.json)）：全 8 域去保持尾后 `Fin = 34.77%`（较基线 `-1.17 pp`）、`Any = 41.80%`（`-0.39 pp`）、`Nat = 47.86%`（`-1.84 pp`）、`Anc = 8.18%`，其中 `FetchSlide` `Any` 升至 `43.75%` 但 `Fin` 降至 `15.63%`——**直接实测表明粗暴删掉全部保持尾并无总体收益**，更合理方向是按训练视界统一约束可靠展开长度 $H_{\mathrm{roll}} = \min(H+L, 5)$。
2. **`fork_h1_pairmix` 的真实实现**：核查 `aligned_baselines_fix_s65i.py:133–146,424–466` 确认其为 H1 下随机抽取替代分支 $b_{\mathrm{alt}} \sim \mathrm{Uniform}\{1,2\}$（`pair_mode="random_pair"`），并非混合 H1/H5 分叉损失；总损失权重为 $\mathcal{L}_{\mathrm{pred}} + 0.09\mathcal{L}_{\mathrm{sig}} + 0.01\mathcal{L}_{\mathrm{fork}} + 1.0\mathcal{L}_{\mathrm{look}}$。
3. **`CF-JEPA` 修复前瞻模式的真实残差行为**：核查 `aligned_baselines_fix_s65i.py:772–810` 与 `eval_aligned_baselines_s65i.py:1448–1542` 确认其修复后可在具备历史转移时复用上一真实转移残差（与官方 `planning.py:110–118` 一致），这解释了为何 P2 `T17` 上前瞻与事后成绩一致。
4. **`ExpB_v2` 交互指标的域构成差异**：冻结质量/摩擦使用 3 个有效域（`fetch_push`、`fetch_slide`、`cw_pushing`），而 `fresh_disturbance` 含 4 个域（另含 `pusht`）；按共同 3 域描述性复核 `b1_nodom_5xphys_20k` 后，H1/H5 $I_z^{\mathrm{phys}}$ 仍为负（`-0.003840` / `-0.006157`），H5 $I_{\mathrm{hist}}^{\mathrm{phys}}$ 缩小至 `+0.004486`，且 `fresh_disturbance` 跨分支改变随机数种子，需后续严格同外生噪声对照。
5. **P3 在线回放混合的真实稀释比例**：`max_roots = 1024` 在 `_load_stage65_offline_episodes_s65f` 中每根展开最多 3 条分支（上限 `3,072` 条短离线片段），且 `buf.sample_nstep_batch` 一半按物体运动转移抽样、一半按回合均匀抽样；同时在线模式解除了冻结版的 $\tau_{\mathrm{query}} \le 5$ 截断，将学习过程、回放比例与长视界时间外推混在一起。
6. **PushT 官方原生分精确定义与 `CT_RMSE` 口径**：核查 `diffusion_policy/env/pusht/pusht_env.py:125–135` 确认 PushT 官方指标为按 `0.95` 归一化的面积覆盖率奖励 $\mathrm{clip}(|T_{\mathrm{cur}}\cap T_{\mathrm{goal}}| / |T_{\mathrm{goal}}| / 0.95, 0, 1)$（而非严格交并比 IoU）；`CT_RMSE` 阈值 `0.005` 位于模型缩放坐标空间而非统一物理米制，且需与高 `PosEff R²` 并列汇报（防止保守压制运动型模型拿低 CT）。

### 2.2 用户问题 6 核心裁决摘要（完整论述见原答第 1–13 节）

- **总体裁决**：现行 benchmark 已**强有力地证明** WhatIf 在当前 8 域统一协议下的非平滑接触反事实预测优势（`b1_canon` H1/H5 `57.03% / 40.25%`、`AnySwitch H1 = 61.80%`、`b1_nodom_5xphys_20k` `PhysOOD H1/H5 = 50.42% / 32.50%`）及系统级决策收益（冻结替换 P3 `35.94%` / `GMM-CEM 39.45%` vs 5 修复基线 `1.17%–3.52%`，`z0con` 干预骤降至 `0.39%`）；但**尚未完整证明** CF-JEPA 与 Fork-JEPA 的理论结构性全面失效，也**尚未闭合** WhatIf 因果链的中间环节。
- **已强证 vs 弱证/未证分层**：
  - **强证据**：统一 8 域协议下非平滑接触反事实运动预测精度、H1 接触切换预测、接触通路在环必要性（`z0con`）以及 5× 数据 + 20k 步带来的 `PhysID / PhysOOD` 绝对泛化跃升（所有预测新变体均严格未测控制，绝不冒用 `b1_canon` 控制成绩）。
  - **部分/有限证据**：无监督接触门控（`EE->OBJ Mean AP 77.21% -> 81.52%`、`RewireAcc 90.99%`）强力支持无向接触骨架发现与分支重排，但仿真器接触标签为无向事件、绝不能称为有向因果真值；Stage 65i 五臂修复已大幅收窄实现偏差，但多域 8 任务共享、45 维宏观块、Stage-2 Ridge 读出、Fork-JEPA 未开源与单种子 `6501` 仍构成协议迁移边界；且原论文已表明 CF-JEPA 自己就报告了 PushT 被动物体负 $R^2$（`-15.5% / -44.4%`）与乘性故障坍塌，而 Fork-JEPA 原论文表 2 在 PushT 上已取得 `M-ID-Δ = 0.30`，故不可过度宣称前人理论上零表达能力。
  - **核心缺口（【待测试】）**：① 隐藏物理**绝对泛化强**但**去混杂潜变量溯因弱**（`20k` $I_z^{\mathrm{phys}}$ 仍负、`zSwap` 仅占 RMSE 的 `0.43%`，且 `persistent_gain_low` H1 仍 `-29.79%`）；② 缺少**同架构图模型**的 `F0（纯事实）/ F1（等数据无差分）/ F2（完整反事实分叉）` 因果隔离（含离线与控制）；③ 缺少隐藏随机物理下的在线闭环重溯因对照。

### 2.3 控制器性能提升核心方案摘要（完整论述见原答第 14–24 节）

Codex 严格守住「因果图建立 $\to$ 事实轨迹溯因 $\to$ 反事实接触传播 $\to$ 非平滑物理预测改善 $\to$ 可验证决策收益」主线，拒绝堆砌任务专属 tricks，提出三层极简通用优先方案（全部标为 **【待测试】**）：

1. **P0（零新模块、修一致性与补因果归因）**：
   - **P0-1 统一锚点与主动候选评价目标**：对 Brake/ZOH 锚点与主动候选采用完全一致的 `_kl_pen` 正则评估，并分项记录物理得分、正则成本与门控决策，再单因素解耦 `init_center` 与 `kl_center`（修复 `clean_ac_mpc.py:225–249,433–452` 不对称）。
   - **P0-2 保留标准 `GMM-CEM` 为优选采样并隔离弱先验**：维持有效热启动 `warm_knots` 为主分量优先级，弱先验（`prior_only 1.17%`）仅作为补充候选而不挤占热启动配额、不强加单峰先验 KL 惩罚。
   - **P0-3 建立反事实预测 $\to$ 动作排序遗憾（`RankAcc / Regret`）直接离线桥接**：在统一冻结候选动作库上分离「动力学更准」与「先验 rollout 分布变化」。
2. **P1（释放并增强世界模型与可靠规划协同）**：
   - **P1-1 冻结模型资产控制交换**：用完全相同的控制器与共享 $(W_\psi,\pi_\phi)$ 评测已有预测资产（`b1_canon` vs 组合 1 `s65h` / `b1_numerics_min` vs `b1_nodom_5xphys_20k`），并补充随机隐藏物理控制对照。
   - **P1-2 统一可靠预测视界限制**：按训练视界统一施加 $H_{\mathrm{roll}} = \min(H+L, 5)$ 对照（保留保持尾但抑制 $h=6..8$ 神经外推漂移）。
   - **P1-3 强化事实溯因可辨识性**：通过有物理激励的跨分支条件化溯因监督与严格同域/同噪声 `ExpB` 评测补齐隐物理溯因。
   - **P1-4 轻量统一动作残差自由度**：先测现有 `ActionCodecS65F` 重构误差 $E_{\mathrm{codec}}$，再以低维主空间加少量残差方向 $A = A_{\mathrm{compact}}(K) + B_{\mathrm{res}}\xi$ 检验三指抓举、换面与精细冲量瓶颈。
3. **P2（拆解在线更新与长视界混杂）**：
   - 先做「是否更新 $(W_\psi,\pi_\phi)$ $\times$ 是否截断 $\tau_{\mathrm{query}}\le 5$」的 $2\times 2$ 消融并显式控制离线/在线回放比例；优先验证冻结权重下仅靠真实观测更新 $(z_{\mathrm{kin}}, z_{\mathrm{con}}, g_{\mathrm{prior}})$ 的**在线物理重溯因**。

### 2.4 与独立任务 `agy_followup_20261226`（Stage 65k 二跳验证）的客观衔接

在本次 Codex 独立只读运行（`20:37–20:55`）期间，独立任务 `agy_followup_20261226` 已于 `20:42` 完成并推送了 Stage 65k 受控二跳因果链定向验证（提交 `eee81d6`，报告见 [`reports/stage65k_twohop/README.md`](../stage65k_twohop/README.md)）。二者完全独立执行、零冲突、且高度互补：Stage 65k 正好回应了 Codex 第 8 节指出的「严格时间顺序二跳链样本不足与直连捷径检验」问题（实测揭示 `b1_canon` 具有 `35.9%` 纯二跳中介传导但仍存 `64.1%` 软直连泄漏），而 Codex 本次分析则系统补齐了用户问题 6 的顶会审稿边界、6 项源码/数据口径修正以及严格守住主线的控制器最小通用改进路线。
