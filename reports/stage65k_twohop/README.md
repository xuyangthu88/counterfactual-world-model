# Stage 65k 中文图文阶段报告：二跳因果链定向验证测试（`EE -> O1 -> O2`，Seed `6501`）

> **完成时间**：`2026-12-26 20:35 +08` ｜ **实验状态**：**`【已完成】`**（零重训、零改主方法、零改动任何活跃源文件）
> **独立命名空间**：代码 [`whatif/stage65k_twohop/`](../../whatif/stage65k_twohop/) ｜ 指标与审计 JSON [`results/stage65k_twohop/`](../../results/stage65k_twohop/) ｜ 机器校验来源索引 [`SOURCE_INDEX.md`](SOURCE_INDEX.md) / [`SOURCE_INDEX.json`](SOURCE_INDEX.json)
> **硬件与合规溯源**：全部 12 个冻结检查点（单种子 `6501`）离线评测运行于 0-ECC **GPU 6**（UUID `GPU-ba67fc32-b2d5-504b-7df3-db1bae99d3a0`，起止 ECC 遥测全程 `volatile corrected = 0`、`volatile uncorrected = 0`、`aggregate = 0 / 0`）；永久禁用 `{2, 4, 8}`；对在轨 `stage65g`（GPU 5/6）与 `stage65i` 控制队列（GPU 0）保持零干扰；零 Claude 调用。

---

## 1. 测试动机与严格因果口径划界

既有双物体操作基准（`ogbench_double`、`cw_stacking2`）中，仿真器原生导出的接触真值 `gt_contact` 按牛顿第三定律必然是**无向对称布尔矩阵**（$C(i,j) \equiv C(j,i)$）。因此，**绝不能从无向对称接触矩阵伪造边方向**，也不应凭建议臆造强结构干预距离（`SID`）或强因果可识别性结论。

为在不重训、不换主方法的前提下严格检验模型在**二跳因果链 $EE \to O_{\text{mid}} \to O_{\text{far}}$（且 $EE$ 全程不直接接触 $O_{\text{far}}$）**上的真实定向表现与机制瓶颈，Stage 65k 在独立命名空间构建并执行了三轨互补的离线定向验证：

1. **Track A（既有自然留出双物体测试集审计）**：直接复用冻结的 `stage65_test`（标称）、`stage65g_test_phys_id`（物理内插）与 `stage65g_test_phys_ood`（物理外推）上的 `ogbench_double` 与 `cw_stacking2`，透明披露逐级筛选漏斗、样本量、小样本与方向失衡告警，以及 12 个模型在自然二跳链上的表现。
2. **Track B（受控官方仿真器子步有序台球二跳干预基准，`ogbench_double` MuJoCo）**：用未修改官方 MuJoCo 仿真器采集严格角色平衡的 **$N = 64$ 条验证二跳链**（`32` 条 `EE -> O1 -> O2` + `32` 条 `EE -> O2 -> O1`，消除槽位编号偏置）与 **$N = 64$ 条一跳阴性对照**（`Null-O_far`：`EE` 推 `O_mid` 但 `O_mid` 未碰 `O_far`），并在仿真器内对每条正例执行真实中介移除干预 $do(\text{remove } O_{\text{mid}})$，**以物理真值证实**：
   - 子步级严格接触先后：$s_{\text{first}}(EE, O_{\text{mid}}) < s_{\text{first}}(O_{\text{mid}}, O_{\text{far}})$（实测最小滞后 $3$ 子步、均值 $4.81$ 子步）；
   - 全程 $25$ 个原生子步（$5$ 块 $\times$ $5$ 子步）**零 $EE \leftrightarrow O_{\text{far}}$ 直接接触**（实测最小物理间距 $\ge 64.6\text{ mm}$）；
   - 仿真器真值总效应 $\text{TE}^*(EE \Rightarrow O_{\text{far}}) = 27.93\text{ mm}$（最小 $10.70\text{ mm}$），而移除中介后的受控直接效应 $\text{CDE}^*(EE \to O_{\text{far}} \mid do(\text{remove } O_{\text{mid}})) \le 6\times 10^{-6}\text{ mm} \approx 0$。
   - **全部 12 个模型（4 个 WhatIf B1 变体 + 3 个 H5Fix 图边基线 + 5 个 Stage 65i 对齐修复非图基线）在完全相同的黑盒协议下统一评测**（包括对全部 12 模型统一施加输入侧黑盒中介移除干预 $do(\text{remove } O_{\text{mid}})$）。
3. **Track C（WhatIf 内部 25 子步时序与 5 臂有向边阻断中介实验）**：通过只读 PyTorch 前向钩子作用于 `model.edge_gate`（零改源码），将 WhatIf 模型对 $O_{\text{far}}$ 的预测位移精确分解为「**真正的二跳顺向中介通路 $O_{\text{mid}} \to O_{\text{far}}$**」与「**伪直连软门控捷径 $EE \to O_{\text{far}}$**」，诚实暴露当前模型的真实因果机理边界。

---

## 2. Track B 核心实测：受控台球二跳链与全 12 模型同协议对比

### 2.1 采集与物理真值筛选审计（[`billiard_collection_audit_n64_s65k.json`](../../results/stage65k_twohop/billiard_collection_audit_n64_s65k.json)）

- **正例集（`N = 64`）**：`32` 条 `O1 -> O2`（尝试 `206` 次）+ `32` 条 `O2 -> O1`（尝试 `270` 次），总尝试 `476` 次，拒绝项全部透明记录（`nomid_unexpected_contact: 319`、`warmup_premature_contact: 34`、`no_oo_contact: 20`、`direct_ee_ofar_contact: 15`、`small_o2_eff: 9`、`rollout_invalid: 5`、`precedence_not_strict: 3`、`warmup_done: 3`、`ee_too_close_to_ofar: 2`、`nomid_nonzero_cde: 1`、`warmup_far_moved: 1`）。
- **阴性对照集（`N = 64`）**：`32 + 32` 条（尝试 `94` 次，拒绝 `out_of_workspace: 29`、`null_no_eo1: 1`），`TE*(O_mid) = 69.25 mm`、**`max TE*(O_far) = 0.000 mm`**、最小 $EE\text{--}O_{\text{far}}$ 间距 `108.3 mm`。

### 2.2 全 12 模型同协议实测总表（[`twohop_eval_all12_s6501.json`](../../results/stage65k_twohop/twohop_eval_all12_s6501.json)）

![Track B 全 12 模型二跳总效应预测、黑盒中介移除与效应检出 AUROC](assets/fig1_trackB_twohop_all12_zh.png)

*图 1（全中文图件）：**(a)** Track B（$N=64$，全程零 $EE\leftrightarrow O_{\text{far}}$ 直接接触）上全 12 模型对远端物体 $O_{\text{far}}$ 的二跳反事实位移效应 $R^2$（%）与方向余弦 $\cos$（`*` 为低于 `-120%` 的截断标注）。全部 4 个 WhatIf B1 模型均取得正 $R^2$ 与正方向余弦（`b1_canon` 达 **`+48.3%`**、`cos = +0.96`），而全部 3 个图边基线与 5 个 Stage 65i 修复非图基线均深度为负（`-893.5% ~ -58.5%`）。**(b)** 全模型统一黑盒中介移除干预 $do(\text{remove } O_{\text{mid}})$ 下的预测总效应 $\widehat{\text{TE}}$（蓝柱）与移除中介后预测受控直接效应 $\widehat{\text{CDE}}$（橙柱），右轴绿线为区分 Active 二跳与 Null-$O_{\text{far}}$ 阴性对照的检出 `AUROC`（%）。WhatIf 全部 4 臂检出 `AUROC` 达 **`98.4%–100.0%`** 且阴性误触发近似为 `0`，但 `b1_canon` 在移除 $O_{\text{mid}}$ 后仍有 `5.8 mm` 残留直接泄漏（详见 Track C 机理拆解）；所有 8 个基线在移除 $O_{\text{mid}}$ 后几乎无降幅（`-2.1% ~ +14.3%`），表明其对因果中介结构毫无感知。*

| 模型（`seed=6501`，零重训） | 家族 | 一跳 $O_{\text{mid}}$ $R^2$ | **二跳 $O_{\text{far}}$ $R^2$**（`1→2 / 2→1`） | $O_{\text{far}}$ RMSE / 幅值（真 `27.7` mm） | $O_{\text{far}}$ 方向余弦 | 检出 `AUROC` | 阴性 `NullFT` RMSE | 黑盒 $do(\text{rm }O_1)$：$\widehat{\text{TE}}\to\widehat{\text{CDE}}$（降幅） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`b1_canon`** | WhatIf B1 | `+52.4%` | **`+48.3%`** (`+54.5 / +43.1%`) | **`12.2 mm`** (`8.6 mm`) | **`+0.958`** | **`1.000`** | **`0.0 mm`** | `8.6 → 5.8 mm` (`+33.0%`) |
| `b1_nodom_5xphys_20k` | WhatIf B1 | **`+92.8%`** | `+12.6%` (`+18.5 / +7.5%`) | `15.9 mm` (`1.9 mm`) | `+0.397` | **`1.000`** | **`0.0 mm`** | `2.1 → 1.5 mm` (`+26.1%`) |
| `b1_numerics_min` | WhatIf B1 | `-3.3%` | `+6.1%` (`+10.1 / +2.5%`) | `16.5 mm` (`1.9 mm`) | `+0.298` | `0.984` | `0.1 mm` | `2.0 → 1.5 mm` (`+27.1%`) |
| `b1_no_dom_emb_hdrop` | WhatIf B1 | `-230.7%` | `+1.7%` (`+2.5 / +0.7%`) | `16.8 mm` (`0.5 mm`) | `+0.165` | `0.993` | **`0.0 mm`** | `0.5 → 0.2 mm` (**`+65.8%`**) |
| `ncii_h5fix` | 图基线 | `-75.0%` | `-107.0%` (`-121.7 / -95.5%`) | `24.4 mm` (`22.7 mm`) | `-0.109` | `0.594` | `14.7 mm` | `22.8 → 21.4 mm` (`+6.2%`) |
| `spartan_h5fix` | 图基线 | `-310.7%` | `-629.8%` (`-685.9 / -586.0%`) | `45.9 mm` (`51.1 mm`) | `-0.636` | `0.643` | `25.6 mm` | `51.1 → 47.2 mm` (`+7.7%`) |
| `cjepa_h5fix` | 图基线 | `-19.8%` | `-58.5%` (`-65.3 / -53.4%`) | `21.4 mm` (`14.6 mm`) | `-0.255` | `0.766` | `6.0 mm` | `18.9 → 17.7 mm` (`+6.5%`) |
| `fork_s2_shared_fixed` | 65i 修复 | `-41.9%` | `-139.1%` (`-134.8 / -143.5%`) | `26.3 mm` (`29.4 mm`) | `+0.012` | `0.329` | `23.8 mm` | `54.7 → 55.9 mm` (`-2.1%`) |
| `fork_h1_pairmix` | 65i 修复 | `-63.0%` | `-194.4%` (`-123.0 / -254.2%`) | `29.1 mm` (`34.8 mm`) | `-0.116` | `0.336` | `33.2 mm` | `53.1 → 52.6 mm` (`+0.9%`) |
| `lewm_shared_fixed` | 65i 修复 | `-21.0%` | `-83.5%` (`-47.1 / -114.1%`) | `23.0 mm` (`21.7 mm`) | `-0.160` | `0.492` | `14.5 mm` | `32.5 → 32.4 mm` (`+0.4%`) |
| `cf_shared_balanced_5k` | 65i 修复 | `-29.7%` | `-67.8%` (`-132.4 / -15.1%`) | `22.0 mm` (`19.8 mm`) | `+0.024` | `0.438` | `13.3 mm` | `23.0 → 23.1 mm` (`-0.5%`) |
| `cf_official_k1_20k` | 65i 修复 | `-242.0%` | `-893.5%` (`-1076.9 / -745.8%`) | `53.5 mm` (`70.6 mm`) | `-0.045` | `0.476` | `47.5 mm` | `93.6 → 80.2 mm` (`+14.3%`) |

---

## 3. Track C 关键机理发现：25 子步时序与五臂有向边阻断（诚实暴露软捷径泄漏！）

仅看 Track B 的黑盒 `O_far R² = +48.3%` 与 `AUROC = 1.000` 很容易误以为模型已经完美学出了纯二跳因果链。**Track C 的只读 `edge_gate` 五臂定向阻断实验直接穿透黑盒，揭示了当前模型最真实的机理分层**：

![Track C 25 子步门控时序曲线与五臂有向边阻断中介实验](assets/fig2_trackC_mechanistic_mediation_zh.png)

*图 2（全中文图件）：**(a)** `b1_canon` 与 `b1_nodom_5xphys_20k` 在 Track B 64 条台球链上 25 个前向子步的接触门控均值轨迹（两条竖虚线为仿真器实测首触时刻均值 $\bar{s}_{EE\text{-}O_1}=1.7$ 与 $\bar{s}_{O_1\text{-}O_2}=6.5$）。`b1_canon` 的 $e_c(\text{EE}\to O_{\text{mid}})$（蓝实线）在子步 1–9 强激活，$e_c(O_{\text{mid}}\to O_{\text{far}})$（绿实线）随后在子步 6–13 升起并显著强于反向边 $e_c(O_{\text{far}}\to O_{\text{mid}})$（绿虚线，100% 样本满足顺向 > 反向）；但红线 $e_c(\text{EE}\to O_{\text{far}})$ 在子步 8–10 亦出现约 `0.18` 的软捷径尖峰。**(b)** 四个 WhatIf 模型在五种定向边阻断干预下的 $O_{\text{far}}$ 预测位移幅值保留率（%）：仅阻断反向边 $do(e_{O_2\to O_1}=0)$ 对 $O_{\text{far}}$ 毫无影响（保留 `100%–120%`），而阻断禁用直连捷径 $do(e_{EE\to O_2}=0)$ 令 `b1_canon` 跌至 `36%`（`20k` 跌至 `15%`），定量坐实了「真实顺向二跳中介与软直连捷径共存」的混合机理。*

| WhatIf 模型 | 无干预 `none` ($O_1 / O_2$ mm) | 阻断直连捷径 $do(e_{EE\to O_2}=0)$ ($O_2$ 保留 / $R^2$ / $\cos$) | **仅阻断反向边** $do(e_{O_2\to O_1}=0)$ ($O_2$ 保留 / $O_1$ 保留) | **仅阻断顺向边** $do(e_{O_1\to O_2}=0)$ ($O_2$ 保留 / $R^2$) | 阻断第一跳 $do(e_{EE\to O_1}=0)$ ($O_1$ / $O_2$ 保留) | 25 子步时序：`both_act(@.15)` / `onset_lt(act)` / `peak_lt` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`b1_canon`** | `21.7 / 8.61` | **`35.9%`** (`+16.1%` / **`+0.793`**) | **`100.2%`** / `93.0%` | **`76.0%`** (`+39.5%`) | `0.1%` / `78.4%` | `32.8%` / **`100.0%`** / `68.8%` |
| `b1_no_dom_emb_hdrop` | `48.5 / 0.50` | `62.6%` (`+0.5%` / `+0.154`) | `120.3%` / `92.8%` | **`48.9%`** (`+1.1%`) | `0.0%` / `52.9%` | `21.9%` / `0.0%` / `0.0%` |
| `b1_numerics_min` | `22.1 / 1.92` | `23.2%` (`+0.3%` / `+0.156`) | `100.2%` / `100.5%` | `92.6%` (`+5.1%`) | `0.1%` / `92.3%` | `0.0%` / `N/A` / `17.2%` |
| `b1_nodom_5xphys_20k` | `44.4 / 1.95` | `15.5%` (`+0.2%` / `-0.013`) | `100.1%` / `99.3%` | `99.4%` (`+12.6%`) | `0.0%` / `99.2%` | `0.0%` / `N/A` / **`98.4%`** |

**核心机理定论（绝不粉饰）**：
1. **`b1_canon` 确实学出了真实、有方向不对称性的二跳中介通路**：即使彻底切断 `EE -> O_far` 直连捷径，仍保留 `3.09 mm`（`35.9%`）纯二跳传导效应（$R^2 = +16.1\%$、方向余弦 **`+0.793`**）；仅切断顺向边 $O_{\text{mid}}\to O_{\text{far}}$ 令 $O_{\text{far}}$ 下降 `-24.0%`，而仅切断反向边 $O_{\text{far}}\to O_{\text{mid}}$ 对 $O_{\text{far}}$ 完全无损（`100.2%`）、仅令 $O_{\text{mid}}$ 回缩 `7.0%`（牛顿第三定律反作用力），且在双方均激活的 `32.8%` 场景中 `100%` 满足 $s_{\text{hat}}(EE\to O_1) < s_{\text{hat}}(O_1\to O_2)$。
2. **但当前模型远未达到“纯无捷径的强二跳因果识别”**：`b1_canon` 仍有 **`64.1%`** 的 $O_{\text{far}}$ 预测位移借道了软门控捷径 $e_c(\text{EE}\to O_{\text{far}}) = 0.183$（因推击时 $EE$ 距 $O_{\text{far}}$ 约 $6.5\text{ cm}$，落入软接触半径内），这也是为何黑盒 $do(\text{remove } O_1)$ 仅降 `33.0%`、而非理想 `100%`。而 `b1_nodom_5xphys_20k` 虽把一跳 $O_1$ 刷到 **`+92.8%`** 且峰值时序先后达 `98.4%`，但对 $O_1\to O_2$ 二跳门控严重欠激活（均值 `0.024`），导致其小幅 $O_2$ 预测（`1.95 mm`）中 `84.5%` 来自软直连捷径。根本原因是现有训练数据里「严格无直触的二跳台球样本」占比极低（见下文 Track A）。

---

## 4. Track A：既有自然留出双物体数据集筛选漏斗与全 12 模型表现

### 4.1 透明筛选漏斗、样本数与小样本/失衡告警

在 `stage65_test`、`stage65g_test_phys_id` 与 `stage65g_test_phys_ood` 三个既有留出集（每切分每域 `256` 根 $\times$ `3` 分支对 $\times$ `2` 方向 $= 1,536$ 有向分支对）上，严格筛选「双分支全程无 $EE\leftrightarrow O_{\text{far}}$ 接触（L1）$\to$ 至少一分支含 $EE\leftrightarrow O_{\text{mid}}$ 与 $O_{\text{mid}}\leftrightarrow O_{\text{far}}$ 且块级 $h_{EO_1} \le h_{O_1O_2}$（L2）$\to$ 真实反事实 $\|\Delta p_{O_{\text{far}}}\| \ge 5\text{ mm}$（L3）」：

| 切分 | 双物体域 | L1 (`!EE-O2`) | L2 (`h_eo<=h_oo` / 严格 `<`) | **L3 正例 (`>=5mm`)**（`O1→O2 / O2→O1`） | 阴性对照 `Null-O2` | 诚实告警 |
| :--- | :--- | ---: | :---: | :---: | ---: | :--- |
| `stage65_test`（标称） | `ogbench_double` | 835 | `35 / 22` | **`9`** (`1 / 8`) | 449 | **小样本 + 方向失衡告警**（`n=9`，`O1→O2` 仅 1 对） |
| `stage65_test`（标称） | `cw_stacking2` | 1,011 | `44 / 19` | **`21`** (`14 / 7`) | 210 | 正常（样本仍偏少） |
| `stage65g_test_phys_id` | `ogbench_double` | 785 | `10 / 5` | **`6`** (`2 / 4`) | 519 | **小样本告警**（`n=6`） |
| `stage65g_test_phys_id` | `cw_stacking2` | 816 | `23 / 13` | **`12`** (`7 / 5`) | 255 | 样本偏少 |
| `stage65g_test_phys_ood` | `ogbench_double` | 744 | `9 / 7` | **`7`** (`4 / 3`) | 512 | **小样本告警**（`n=7`） |
| `stage65g_test_phys_ood` | `cw_stacking2` | 810 | `27 / 18` | **`18`** (`17 / 1`) | 258 | **方向失衡告警**（`O2→O1` 仅 1 对） |

> **关键发现**：既有自然双物体测试集中严格二跳链正例极其稀疏（总计仅 `73` 对，且存在明显方向失衡），这直接解释了为何 Track B 受控平衡台球基准（`32 + 32 = 64` 对）不可或缺，也解释了为何现有离线训练模型对二跳边 $O_1\to O_2$ 欠激活。

![Track A 自然留出双物体二跳检出 AUROC 与 7 图模型边门控诚实审计](assets/fig3_trackA_natural_and_edge_audit_zh.png)

*图 3（全中文图件）：**(a)** Track A 既有自然留出集（标称 + PhysOOD，`ogbench_double` 与 `cw_stacking2`）上各模型二跳效应检出 `AUROC`（%）。WhatIf B1 四臂在 `OGB双块` 上全面达到 `95.0%–99.6%`（标称与 PhysOOD 一致）、在 `CW双堆叠` 达 `61.3%–91.0%`（`20k` 标称 `91.0%`、PhysOOD `77.4%` 全场最高），显著优于图基线（`41%–78%`）与非图修复基线（`29%–81%`）。**(b)** 7 个含图模型在 Track B 推击分支上的边门控/边得分均值审计（`*` 标示 `SPARTAN` 为非归一化注意力幅值截断显示）：`WhatIf` 清晰拉开 $e(EE\to O_{\text{mid}})$ 与禁用捷径 $e(EE\to O_{\text{far}})$，但也如实可见 `b1_canon / 20k` 仍有 `0.183 / 0.136` 软捷径、且二跳边 $O_1\to O_2$ 均值仅 `0.004–0.136`。*

### 4.2 Track A 代表模型汇总表（标称 `stage65_test` 与外推 `stage65g_test_phys_ood`）

| 模型 | Nom OGB双块 (`n=9`)<br>$O_2\ R^2$ / `DetAU` / `NullFT` | Nom CW双堆叠 (`n=21`)<br>$O_2\ R^2$ / `DetAU` / `NullFT` | PhysOOD OGB双块 (`n=7`)<br>$O_2\ R^2$ / `DetAU` / `NullFT` | PhysOOD CW双堆叠 (`n=18`)<br>$O_2\ R^2$ / `DetAU` / `NullFT` |
| :--- | :---: | :---: | :---: | :---: |
| `b1_canon` | `+7.3%` / `0.984` / `0.9mm` | `-5.4%` / `0.836` / `4.0mm` | `+4.5%` / `0.988` / `1.8mm` | `+7.7%` / `0.639` / `4.8mm` |
| `b1_no_dom_emb_hdrop` | **`+41.5%`** / **`0.985`** / `2.0mm` | `+22.7%` / `0.857` / `3.5mm` | `-6.3%` / **`0.996`** / **`1.0mm`** | `+4.5%` / `0.716` / **`4.3mm`** |
| `b1_numerics_min` | `+29.9%` / `0.950` / `1.0mm` | **`+24.2%`** / `0.851` / `3.6mm` | `-21.6%` / `0.991` / `1.4mm` | `-14.8%` / `0.613` / `5.0mm` |
| `b1_nodom_5xphys_20k` | `+26.5%` / `0.968` / `1.3mm` | `-73.4%`† / **`0.910`** / `4.4mm` | `+2.8%` / `0.992` / `1.3mm` | **`+17.3%`** / **`0.774`** / **`4.3mm`** |
| `ncii_h5fix` | `-15.4%` / `0.781` / `3.5mm` | `-5.7%` / `0.533` / `2.0mm` | `-3.1%` / `0.581` / `6.4mm` | `-0.9%` / `0.471` / `1.8mm` |
| `spartan_h5fix` | `+24.2%` / `0.605` / `30.8mm` | `-20.9%` / `0.546` / `2.0mm` | `+19.8%` / `0.649` / `13.3mm` | `-4.1%` / `0.411` / `2.0mm` |
| `cjepa_h5fix` | `-49.3%` / `0.702` / `21.9mm` | `-39.1%` / `0.683` / `3.5mm` | `-10.0%` / `0.494` / `11.3mm` | `-2.5%` / `0.548` / `5.5mm` |
| `fork_h1_pairmix` | `-93.2%` / `0.665` / `19.1mm` | `-88.5%` / `0.580` / `6.4mm` | `-10.6%` / `0.428` / `20.2mm` | `-3.3%` / `0.476` / `6.6mm` |
| `lewm_shared_fixed` | `-1382.7%` / `0.811` / `23.1mm` | `-90.3%` / `0.354` / `11.1mm` | `-16.8%` / `0.317` / `21.4mm` | `-17.8%` / `0.514` / `10.9mm` |
| `cf_shared_balanced_5k` | `-462.8%` / `0.652` / `30.4mm` | `+1.5%` / `0.441` / `3.2mm` | `-19.3%` / `0.450` / `15.6mm` | `+0.2%` / `0.453` / `2.7mm` |
| `cf_official_k1_20k` | `-355.9%` / `0.742` / `20.9mm` | `-0.3%` / `0.473` / `3.6mm` | `-74.7%` / `0.506` / `42.4mm` | `-2.7%` / `0.407` / `3.0mm` |

> † 诚实披露：`b1_nodom_5xphys_20k` 在标称 `cw_stacking2`（`n=21`）上检出 `DetAU = 0.910` 居全 12 模型第一，但在个别堆叠失稳样本上出现幅值过冲致 $R^2 = -73.4\%$；而在 `PhysOOD cw_stacking2`（`n=18`）上以 `+17.3% / DetAU 0.774` 居首。

---

## 5. 硬件 ECC 溯源与复现索引

- **GPU 6 遥测**（UUID `GPU-ba67fc32-b2d5-504b-7df3-db1bae99d3a0`）：起止采样均为 `ecc.mode=Enabled, volatile_corrected=0, volatile_uncorrected=0, aggregate_corrected=0, aggregate_uncorrected=0, remapped=0/0, pending=No, failure=No`（完整记录见 [`twohop_eval_all12_s6501.json`](../../results/stage65k_twohop/twohop_eval_all12_s6501.json)）。
- **复现命令**：
  1. 采集 Track B 验证数据集（CPU，约 2.4 分钟）：`MUJOCO_GL=egl /tmp/whatif-s65-venv/bin/python -u -m whatif.stage65k_twohop.collect_billiard_s65k --n-per-dir 32`
  2. 执行 Track A/B/C 12 模型评测（GPU 6，约 2.6 分钟）：`CUDA_VISIBLE_DEVICES=GPU-ba67fc32-b2d5-504b-7df3-db1bae99d3a0 /tmp/whatif-s65-venv/bin/python -u -m whatif.stage65k_twohop.eval_twohop_s65k --physical-gpu 6 --seed 6501`
  3. 重新渲染中文图件：`/tmp/whatif-s65-venv/bin/python -u -m whatif.stage65k_twohop.plot_twohop_zh_s65k`
- **完整代码与 JSON 校验和索引**：见 [`SOURCE_INDEX.md`](SOURCE_INDEX.md) 与 [`SOURCE_INDEX.json`](SOURCE_INDEX.json)。
