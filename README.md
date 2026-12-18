# WhatIf: Counterfactual World Models over Action-Conditioned Directed Causal Graphs

> **Current Main Release — Stage 65c `WhatIf-v9.2 (w/o L_inv)` (`ab_v92_no_inv`)**
> 4-term objective without inverse-action loss $\mathcal{L}_{\mathrm{inv}}$ (retaining multi-step consistency $\mathcal{L}_{\mathrm{ms}}$; `2,593,782` active trainable parameters / `2,634,495` shared-init checkpoint with zero-gradient `inv_act_head`; EMA best step `3200`; seed `6501`).
> Verified by strictly read-only **Codex Pass 7 Unconditional PASS** ([`codex_s65c_no_inv_and_edge_baselines_pass7.md`](results/stage65/codex_s65c_no_inv_and_edge_baselines_pass7.md)).

## Quick Navigation (Stage 65c `ab_v92_no_inv`)

| Resource | Path | Contents |
|---|---|---|
| **Master Results Index & Tables** | [`results/stage65_no_inv_package/README.md`](results/stage65_no_inv_package/README.md) | Complete verified index for prediction, M-ID/M-ID-Δ, H1/H5 contact edges & NCII/SPARTAN/Causal-JEPA v2/v1, physical laws, P1/P2/P3 control, clean ablations, figures & audits (strict provenance separation) |
| **Machine-Readable CSVs & JSON** | [`results/stage65_no_inv_package/csv/`](results/stage65_no_inv_package/csv/) · [`no_inv_master_summary.json`](results/stage65_no_inv_package/no_inv_master_summary.json) | 10 verified CSV tables (`17,699` cells, `0.00e+00` max diff vs raw `results/stage65/*.json`) + consolidated RFC-8259 summary JSON |
| **ICML 2027 Manuscript & Source** | [`paper/main.pdf`](paper/main.pdf) · [`paper/README.md`](paper/README.md) · [`paper/METHOD_V92_ZH.md`](paper/METHOD_V92_ZH.md) | Final 22-page compiled PDF, LaTeX/TikZ source, 13 generated tables, vector figures & repo-relative regeneration scripts |
| **Environment & Official Data** | [`env/SETUP_AND_DATA.md`](env/SETUP_AND_DATA.md) · [`env/requirements-stage65-train.txt`](env/requirements-stage65-train.txt) · [`env/requirements-py310-sim.txt`](env/requirements-py310-sim.txt) | Dual-environment setup, official PushT/OGBench/Fetch/CausalWorld raw data acquisition & full reproduction commands |
| **Checkpoints & SHA256** | [`results/stage65_no_inv_package/checkpoints/CHECKPOINTS.md`](results/stage65_no_inv_package/checkpoints/CHECKPOINTS.md) · [`SHA256SUMS.txt`](results/stage65_no_inv_package/checkpoints/SHA256SUMS.txt) | Core `ab_v92_no_inv` WM + 8 P3 CAPPO weights tracked directly in Git (`39.73 MiB`); SHA256 manifest & Release packaging for remaining 55 comparison/baseline weights |
| **Stage 65 Chinese Reports** | [`Stage 65c (Final)`](reports/stages/65c-no-inv-switch-mechanisms-and-edge-baselines.md) · [`Stage 65b (Ablations)`](reports/stages/65b-v92-clean-loss-ablations-and-physical-laws.md) · [`Stage 65 (Main)`](reports/stages/65-whatif-v92-audit-hardened-all8.md) | Full stage-by-stage methodology, figures, and audit trails |

## Stage 65c `WhatIf-v9.2 (w/o L_inv)` Headline Results (8 Official Benchmarks, 2,048 Test Roots)

- **Counterfactual World-Model Prediction** (`loss_ablation_eval_s65.json`):
  - **Passive Objects**: H1 PosEff **`+53.92%`** (RMSE `0.1534`) / PosDisp **`+68.55%`** (`0.1236`); H5 PosEff **`+37.17%`** (`0.3679`) / PosDisp **`+59.33%`** (`0.2843`).
  - **Overall / Robot EE / Proprio**: Overall H1/H5 Disp/Eff **`+90.5% / +89.3%`** and **`+92.0% / +41.5%`**; EE H1/H5 **`+93.0% / +92.4%`** and **`+96.0% (8-dom) / +58.2% (7-dom non-degenerate Eff)`**; Proprio H1/H5 **`+89.7% / +84.0%`** and **`+90.1% / +48.4%`**.
  - **M-ID / M-ID-Δ Probes (Passive)**: H1 **`+76.38% / +42.90%`**, H5 M-ID-Δ **`+36.69%`** (vs CF-JEPA / Fork-JEPA / LeWM `-25.35%..-2.71%` H1 and `-9.91%..-2.21%` H5).
- **Zero-Label Contact-Edge Discovery & 2025–2026 Baselines** (`graph_edge_baselines_s65.json`):
  - `WhatIf-v9.2 (w/o L_inv)` (`2.59M`): H1 AUROC / AP / val-F1 **`0.938 / 0.764 / 0.750`** (`89.8%` action-differential rewiring), H5 **`0.899 / 0.567 / 0.499`**.
  - Paper-spec v2 baselines: **NCII** Direct-Null (ICLR 2025, `3.40M`) `0.730 / 0.477 / 0.512` (H1) & `0.610 / 0.256 / 0.247` (H5); **SPARTAN** Soft-Path / Hard $\bar{A}$ (NeurIPS 2025, `6.17M`) `0.681 / 0.418 / 0.488` & `0.583 / 0.346 / 0.424` (H1); **Causal-JEPA** Mask-CF / Attn (ICML 2026, `2.93M`, official backbone + custom wrapper/probes) `0.673 / 0.412 / 0.471` & `0.456 / 0.272 / 0.392` (H1). Earlier adapted v1 runs and historical test-exposure disclosures are preserved explicitly under separate tags.
- **Emergent Physical Laws & Zero-Shortcut Audits** (`physical_laws_diag_s65_no_inv.json`, `trained_weight_audit_s65_no_inv.json`):
  - Active actuation orientation ($\lambda_{\mathrm{asym}}=0$): **`94.4%`** pooled forward (`n=8,217` pairs, median margin `+0.209`) / **`88.5%`** 8-domain macro; one-way cut median selectivity **`25.0×` (H1) / `33.7×` (H5)**; zeroing contact gates yields exact **`max|Δ| = 0.0`** on all 2,048 test roots (all 18D passive states); `PRO→OBJ ≡ 0.0`.
- **Three-Protocol Control (`ab_v92_no_inv`, zero impersonation of `+L_inv`)**:
  - **Protocol 1 Adapted CEM** (256 cases): **`55.47%`** EarlyStop (`+65.2%` DistRed, **8/8 domains won** vs CF-JEPA `23.05%`, Fork-JEPA `19.92%`, LeWM `19.53%`); **Vanilla Upstream CEM** (128 cases, `0.0` parity): **`28.12%`**.
  - **Protocol 2 CF Rewind & Replan** (384 events): One-Shot **`52.60%`**, Retry-2 **`61.72%`**, Retry-3 **`64.32%`**, Replan-3 **`39.84%`** (beating hindsight CF-JEPA Eq.6$^*$ `38.54% / 46.61% / 51.82% / 25.00%‡`).
  - **Protocol 3 `Block-CF-CAPPO`** (256 episodes): Pure Policy **`5.47% / 4.69%`** (`24.3 ms/blk`); **`+H=3 CF-MPPI`** **`15.62% / 10.94%`** (`486.3 ms/blk`, **`5.00×`** SAC+HER, **`10.0×–20.0×`** WM baselines).

## Quickstart Commands (Stage 65c `ab_v92_no_inv`)

See [`env/SETUP_AND_DATA.md`](env/SETUP_AND_DATA.md) for full dual-environment installation and official data acquisition.

```bash
# 1. Verify Git-included ab_v92_no_inv checkpoints (SHA256)
grep -E "(wm_s65_ab_v92_no_inv|cappo_s65_ab_v92_no_inv|physical_laws_margins_s65_no_inv)" \
  results/stage65_no_inv_package/checkpoints/SHA256SUMS.txt | sha256sum -c -

# 2. Re-verify & regenerate all 10 CSVs, master JSON, and Master Index from raw Stage 65 JSONs (CPU-only)
python -m whatif.stage65.export_no_inv_results_package

# 3. Regenerate all 13 ICML 2027 LaTeX tables & vector figures from raw Stage 65 JSONs (CPU-only)
python paper/scripts/generate_v92_tables_and_figs.py

# 4. Run read-only diagnostics, edge baselines (--eval-only), and P1/P2/P3 control on GPU (after data setup)
python -m whatif.stage65.eval_no_inv_suite_s65 --device cuda:0
python -m whatif.stage65.graph_edge_baselines_s65 --eval-only --device cuda:0
python -m whatif.stage65.eval_3protocols_s65 p1 --model ab_v92_no_inv --solver-mode adapted_cem --n-eps 32 --device cuda:0
python -m whatif.stage65.eval_3protocols_s65 p2 --model ab_v92_no_inv --n-events 48 --device cuda:0
python -m whatif.stage65.block_cf_cappo_s65 --arm ab_v92_no_inv --offline-steps 600 --online-eps 128 --eval-eps 32 --device cuda:0
```

---

## Historical Stages (Stages 01–13, Pilot, and Multi-Object Chains)

**Stage 13**　[用接触图预测途中命中与整局动作效果：两项基准的三组真实闭环对照](reports/stages/13-passage-and-returns.md)。

**Stage 12**　[分段预测物体运动、精确计算目标覆盖与三项原生控制实测](reports/stages/12-phase-geometry.md)。

**Stage 11**　[用上一推学习物理响应：近墙换边、配对效果分布和未知阻尼闭环](reports/stages/11-factual-physics.md)。

**Stage 10**　[同状态换动作如何改变接触：共享图、反事实分布与真实闭环](reports/stages/10-contact-switch.md)。

**Stage 09**　[事实试推后的前瞻预测、粒子后验和两个基准的闭环对照](reports/stages/09-prospective-control.md)。

**Stage 08**　[共享接触模型、未知阻尼与多步规划的完整实验报告](reports/stages/08-shared-contact.md)。

**Stage 07**　[Stage 07 · 跨场景反事实世界模型的选题依据、方法与三项实测](reports/stages/07-crossbench.md)。同一份权重运行于 CausalWorld Pushing 和 PushT，分别与 NCII、CoPhyNet、PETS 比较建图、预测和控制。下方保留前期单块和多物体实验。

原生 TriFinger 在一次真实试推后，从同一起点想象多种短推，选择第二推。隐藏物理条件由单个粒子向量 `P_k=(方块质量, 地面摩擦系数)` 表示。

- [场景、数据与协议](reports/01-protocol.md)
- [模型、复现命令与结果](reports/02-results.md)

## ICML 2027 单种子实验

训练随机种子固定为 11，两个比较方法为状态版事实残差复用、稠密关系物理后验。首先检验只用单块和双块训练时向三块的迁移，然后给各方法增加相同的 320 个三块场景，再将冻结模型部署到 CausalWorld 原生 Pushing。报告同时给出效果差分布、真实终点和策略所选动作。

- [前人研究的场景、反事实真值与控制设置，分批方案](reports/pilot/00-survey.md)
- [同起点反事实预测，两个基线和校正公式](reports/pilot/01-prediction.md)
- [固定与自适应首推、第二推动作排序](reports/pilot/02-control.md)
- [原生 Pushing，P1/P2 质量干预下的五推](reports/pilot/03-native.md)
- [独立批次的重新定向与终止](reports/pilot/04-steering.md)
- [以两推终局价值选择第一推](reports/pilot/05-first-value.md)
- [分支面板](data/pilot) · [权重、逐场景决策与结果](results/pilot)

复现使用下文的 CausalWorld 仿真环境，以及含 PyTorch、NumPy、scikit-learn 1.6.1 与 joblib 的训练环境。已有分叉数据和权重时可直接执行评测。

```bash
# 生成同一训练种子的新分支与检查点
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m whatif.pilot_scenes
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m whatif.pilot_scenes --value --out data/pilot/value
python -m whatif.pilot_train --phase zero --device cuda
python -m whatif.pilot_train --phase adapt --device cuda
python -m whatif.pilot_eval --device cuda
python -m whatif.pilot_first_value --device cuda
# 三批原生评测；使用已发布分支，移除 --replay 即重新运行模拟器
for mode in original fixed reach; do
  python -m whatif.native_pilot --sim-python .venv/bin/python --mode "$mode" --device cuda --replay
done
# 只用已发布的首推价值模型复现确认集
python -m whatif.pilot_first_value --device cuda --replay
```

## 组合接触、换指迁移与两推决策

世界模型共享手指–物体、物体–物体的交互函数，复用同一组权重沿不同长度的接触路径推断。在同一物理粒子上计算两个动作对目标物块的位姿效果之差。观察事实动作的后继后更新物理信念，再按目标距离的预测分布在线选动作。

| 实验 | 已交付的分阶段中文报告 |
|---|---|
| 论文依据、实验划分与原生 Pushing/Picking 的投稿路线 | [实验方案](reports/generalization/00-plan.md) |
| 原生 TriFinger 的多物体分叉短推、可切换的接触路径 | [A · 场景与数据](reports/generalization/01-scenes.md) |
| 动作条件接触图、单一物理后验、显式反事实差值 | [B · 实现公式与效果预测](reports/generalization/02-effects.md) |
| 预测动作造成的新接触、断开接触和二维效果分布 | [B2 · 接触变化与分布质量](reports/generalization/06-edges-distribution.md) |
| 观察后选择第二推，与同结构稠密模型比较 | [C · 两推闭环](reports/generalization/03-decisions.md) |
| 训练用一根手指和至多两块，冻结后换指推三块 | [C2 · 三个动作方向](reports/generalization/04-action-frames.md) |
| 在新布局上连第一推也由目标驱动的控制器选择 | [C3 · 自适应第一推](reports/generalization/05-adaptive-control.md) |

仅用单块、双块场景训练，三块测试的末块效果误差由均匀先验的 9.50 mm 降到一次事实更新后的 4.86 mm。另一组 192 个新三块布局上，图模型按目标选择第一推后，两推终点距离从 17.81 降到 16.37 mm。同预算稠密关系模型对应为 17.12 和 15.44 mm。全部结果使用相同测试场景配对，分别报告 3 个训练种子。

[可直接使用的分叉数据](data/chains) · [检查点与逐场景结果](results/chains) · [代码](whatif)

### 复现多物体实验

采集环境沿用下文固定的 CausalWorld 版本。在独立的 PyTorch 环境拟合和评测。将命令中的 `cuda` 改为 `cpu` 可运行相同模型。

```bash
# 仿真环境；已有仓库中的原始数据时可直接运行后面的命令
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m whatif.chain_data --workers 12
python -m whatif.chain_scenes
# PyTorch 环境；约 19–23 秒/检查点（L40S），共 6 份
python -m whatif.chain_train --device cuda
python -m whatif.chain_eval --device cuda
python -m whatif.chain_eval --device cuda --splits frame0 frameplus frameminus --prefix frames_
python -m whatif.adaptive_control --device cuda
python -m whatif.chain_edges --device cuda
python -m whatif.chain_distribution --device cuda
```

数据与模型输出都带场景、动作或种子标识。多物体仓库中的 44,880 个不同快照–动作分支包括主训练/测试的 25,872 个、三个手指方向的 8,448 个和自适应首推组的 10,560 个。最后一组的四个数据文件复用了同一起始快照。

## 复现早期单块实验

服务器的采集环境为 Python 3.10.20，模型训练环境为 Python 3.13.5、NumPy 2.1.3、PyTorch 2.13.0。仿真和拟合可以使用独立解释器。早期单块模型在 CPU 上训练。已附原始分支数据，可直接从第二步开始。

1. 使用固定版本的上游和无界面物理环境重新采集数据：

   ```bash
   uv venv --python 3.10 .venv
   uv pip install --python .venv/bin/python numpy==1.23.5 scipy==1.10.1 gym==0.23.1 pybullet==3.2.7
   uv pip install --python .venv/bin/python --no-deps 'git+https://github.com/rr-learning/CausalWorld.git@1045277101a92c506db42704da28f6e7227d401b'
   OPENBLAS_NUM_THREADS=1 .venv/bin/python -m whatif.collect --scenes 640 --workers 12 --output work/pairs.npz
   ```

2. 在装有 NumPy 与 PyTorch 的环境中运行：

   ```bash
   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python -m whatif.evaluate --data data/pairs.npz --out results
   python -m whatif.summarize --out results
   ```

场景 10000–10399 用于训练、10400–10479 用于选择检查点和标定观测似然、10480–10639 用于测试。数据文件的数组分别为场景号、两个分叉点的观测、每个动作的实际末端位姿、接触标记、原生重叠分、单一物理向量、各段执行偏差、目标坐标、动作表和试推动作编号。坐标单位米，偏航单位弧度。所有控制器从相同的试推后状态出发。

3. 在新增 240 个独立场景上复现目标对齐的控制器：

   ```bash
   OPENBLAS_NUM_THREADS=1 python -m whatif.goal_control --data data/fresh.npz --out results
   # 若需重采这批数据，使用采集环境
   OPENBLAS_NUM_THREADS=1 .venv/bin/python -m whatif.collect --start 20000 --scenes 240 --workers 12 --output work/fresh.npz
   ```

**结果**：160 个测试场景中，事实更新将第二推终点距离从 23.94 mm 降至 19.87 mm。另 240 个独立场景中，按期望重叠选动作，事实更新将原生成功率从 38.06% 提升至 46.67%。[第三阶段实验报告](reports/03-goal-control.md)
