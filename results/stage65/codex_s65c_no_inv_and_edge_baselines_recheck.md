# Stage 65c follow-up audit — **FAIL**

**The numerical tables pass. The implementation-fidelity and protocol-disclosure checks fail.** Several substantive corrections were successful, but material discrepancies remain. Under the requested strict acceptance criteria, these prevent a PASS.

**Read-only status:** No files were modified, created, regenerated, or deleted.

For compact references below, paths are relative to the workspace unless otherwise indicated.

- `G` = `whatif/stage65/graph_edge_baselines_s65.py`
- `J` = `results/stage65/graph_edge_baselines_s65.json`
- `S` = `reports/stages/65c-no-inv-switch-mechanisms-and-edge-baselines.md`
- `P` = `/NFS/T5/kailais/others/WM/whatif-paper-claude-revision47_20261204/paper_icml`

## 1. B1 — Baseline integrity

| Prior finding | Status | Independent verification |
|---|---|---|
| NCII variance floor | PASS | 0.001, diagonal Gaussian NLL, no MSE anchor. |
| NCII architecture and optimizer | PARTIAL | 512-dimensional encoding, LeakyReLU, Adam 1e-4 and ε=1 confirmed. Architectural adaptations remain. |
| NCII sampling and BCE | **FAIL** | No literal 20% sampling. Batch-dependent weighting remains. |
| SPARTAN hard gates and sparsity | PASS | Straight-through training, hard evaluation, multiplicative attention masking, multilayer path counts and pure path penalty confirmed. |
| SPARTAN dense-reference GECO | PARTIAL | Genuine dense reference implemented. Additional choices exceed the published specification. |
| SPARTAN checkpoint selection | PASS | Validation-only selection and separate selected/minimum MSE independently reproduced. |
| Causal-JEPA official/custom distinction | PASS | Official predictor classes match the upstream reference. Custom components and bypassed probe are disclosed. |
| Causal-JEPA title | PASS | Correct ICML title ending in *Object-Level Latent Interventions*. |
| Historical test exposure | PASS | Earlier SPARTAN test evaluation and test-informed main-method switch explicitly disclosed. |

### Remaining baseline discrepancies

**1. NCII paper-spec fidelity is overstated.**

[Chuck et al., Appendix D and G.1](https://arxiv.org/abs/2505.03172) describe passive-likelihood upsampling and the forward/interaction PointNet architecture.

- `G:1283–1325,1356–1359` selects approximately the worst 10% of movable-node transitions within each minibatch and assigns them 20% of the loss weight. BCE has no positive-class multiplier, but its per-node contributions remain weighted.
- `G:1187–1202` uses max pooling for the forward model and a pairwise classifier without equivalent aggregation for the interaction model.
- `G:1161–1164,1295–1298` retains action features inside EE tokens during self-only passive prediction.

The implementation is a reasonable adaptation. Claims of **exact sampling and unweighted training** in `J:78,85`, `P/content/results.tex:73`, `P/CHANGELOG_V92_REV4.md:9`, and `S:21,54` are too strong.

**2. SPARTAN includes consequential unpublished choices.**

In [Lei et al., arXiv v3](https://arxiv.org/abs/2411.06890), the architecture hyperparameters occur in **Table 3**, rather than Table 1. Equation 3 uses the query-key dot product. The implementation additionally averages scaled multi-head scores and learns a gate bias (`G:1420,1435–1442`).

Appendix A.2 defines a dense-reference constrained optimization objective. It does not prescribe the additional 5% checkpoint-selection allowance.

| Recomputed selection | Step | Validation MSE | Hard path density |
|---|---:|---:|---:|
| Implemented 1.05× constraint | 11,500 | 0.098483 | 0.153431 |
| Minimum observed MSE | 10,500 | 0.094571 | 0.711736 |
| Same selection without 5% allowance | 10,500 | 0.094571 | 0.711736 |

The allowance materially changes checkpoint selection. All 40 validation records support the implemented rule. No training-minibatch statistic enters that selection.

Additional discrepancies:

- `G:1508–1520`, `J:2863,2983,3001` — Prob-Path is a continuous path-count score capable of exceeding one. Recorded thresholds include **2.09375**. Calling it a probability in `P/appendix/protocol.tex:53`, `P/appendix/add_results.tex:45`, and `S:22` is inaccurate.
- `G:1558–1583,1670,1729–1730` — the reference training loss uses a limited training subset and equal-domain aggregation, whereas optimization pools movable nodes.
- `J:749–752` — the advertised 2.94→0.153 density comparison starts at step 6,000. Initial density was 2.300, and maximum density was 3.041. The comparison needs its starting checkpoint identified.

**3. The claimed pre-run freeze is contradicted by execution history.**

`G:65–66,110` and `P/appendix/protocol.tex:50` claim schedules were frozen before execution.

`/home/kailais/whatif_review_20261124/agy_noinv_graph_baselines_fix_20261217_events.jsonl:165–168,195–198,204–205` establishes the following sequence:

- Initial NCII 8,000-step and SPARTAN 10,000-step runs produced validation results.
- Training budgets subsequently increased to 12,000 and 20,000.
- Unified test evaluation followed.

The evidence supports freezing before the recorded v2 test evaluation, consistent with the narrower disclosure in `S:25`. I found no evidence establishing test-driven v2 checkpoint selection.

**4. Minor Causal-JEPA description error.** `G:701–702,2124` and `J:117` describe position/velocity or 3D/state L2 shifts. The implemented Mask-CF score is RMS across all 18 standardized entity-state channels.

The official/custom distinction itself is correctly repaired in `G:45–55,544–643,677–704`, `whatif/stage65/cjepa_official_predictor.py:252–315`, `P/appendix/protocol.tex:54`, and `S:23,56`.

## 2. B2 — Numerical and protocol findings

| Prior discrepancy | Resolution |
|---|---|
| CW-Push leadership and CW-Stack2 return range | PASS — 3.125%, 6.25%, 12.5% ordering and −8.18 to −1.57 range confirmed. |
| Leadership qualification against external baselines | PASS — five-term advantages disclosed. |
| P2 and P3-Test seed bases | PARTIAL — 9.2M/9.3M corrected, dataset offsets remain wrong. |
| Reused P1/P2 source episodes | PASS in protocol — unique episode counts confirmed. Report retains ambiguous `eps` terminology. |
| CF-JEPA Replan-3 prospective mode | **PARTIAL** — main table corrected, Figure 4 remains misleading. |
| M-ID-Δ measured fitting and predicted evaluation | PASS |
| Full-observation bijection | **FAIL** — goal exclusion clarified, numerical round-trip guarantee remains false. |
| Inverse-head gradients | PASS — zero when disabled, 0.00233526 when enabled. |
| Permutation and conditional SE(2) diagnostics | PASS |
| Three-term ablation and FP32 parity qualification | PASS |
| TriFinger maximum 28.5% | PASS |
| Chinese document 1.99× correction | PASS |
| CF-JEPA 12,948,820 parameter qualification | PASS |
| Selected domains and SAC+HER footnote | PASS |

### Outstanding numerical and protocol errors

**5. Incorrect baseline leadership claim.** `S:24` explicitly includes the preserved v1 variants in its 7/8 H5 AP claim.

| External comparator set | H1 AP wins | H5 AP wins |
|---|---:|---:|
| Corrected primary baselines | 8/8 | 7/8 |
| Including preserved v1 variants | 8/8 | **6/8** |

CW-Stack2 H5 AP is 0.049258 for WhatIf versus 0.054196 for v1 NCII Direct-Null (`J:1730,4916`).

Additionally, CW-Pick H5 AUROC leadership in `P/content/results.tex:72` and `P/appendix/add_results.tex:46` requires qualification as a comparison specifically against NCII. SPARTAN Prob-Path achieves **0.854221**, exceeding WhatIf's 0.849326 (`J:1688,3072`).

**6. Seed offsets and observation dimensions.** `P/appendix/protocol.tex:7,13–20` assigns a universal 10,000-domain offset. Scripted training/validation/test splits use **50,000 × domain ID**, confirmed directly from saved episode IDs and `whatif/stage63/collect_official_s63.py:612–617`. FetchSlide test starts at 7,950,000. Control splits correctly use 10,000.

The table's 25/28/37 observation dimensions also require qualification as state-only widths. Actual flattened observations have 31/56/74 active coordinates (`whatif/stage59/official_envs_s59.py:520–530`).

**7. Figure 4c retains the hindsight-label error.** `P/scripts/generate_v92_tables_and_figs.py:896–903,925`, `P/appendix/add_results.tex:53`, compiled PDF page 19, and the image linked at `S:29` label P2 collectively as Eq. 6 hindsight. Replan-3 always runs prospective mode (`whatif/stage65/eval_3protocols_s65.py:574–578`).

**8. Round-trip guarantee fails on saved data.** `P/content/method.tex:26`, `P/appendix/protocol.tex:32`, and `P/METHOD_V92_ZH.md:38` retain lossless-bijection language.

Direct inspection of `data/stage65/pusht_test.pt` found 220 history angles wrapping by approximately 2π. A position coordinate independently reconstructs from 456.089874 to 456.089905, an error of **3.05176×10⁻⁵**, exceeding the claimed 10⁻⁶ bound (`whatif/stage59/official_envs_s59.py:216–223,305–309`).

**9. Additional false protocol descriptions.**

- `P/appendix/details.tex:69` — the no-graph arm uses a separate robot-effect selection criterion (`whatif/stage65/train_and_eval_s65.py:412–416`). Its saved score is 1.074109 versus 0.027326 under the printed formula. Both select step 5,000 in the saved history.
- `P/appendix/protocol.tex:37` — contact labels additionally support validation F1 calibration, rewiring and orientation evaluation (`G:1880–1924`). Their exclusion from training is verified.
- `P/appendix/protocol.tex:75` — endpoint proxy rewards also relabel online HER replay (`whatif/stage65/block_cf_cappo_s65.py:279–290,428–446`, `whatif/stage62/causal_tdmpc_s62.py:102–128`).
- `S:17` — the inverse head remains physically present and inactive, as correctly stated at `S:5`.

## 3. B3 — Physical-law figure and interpretation

**PASS for the substantive prior findings.**

I independently reconstructed the figure populations from the stored arrays and inspected the rendered figures.

| Statistic | Verified |
|---|---:|
| Collision peak / histogram | 1,946 / 2,872 |
| Support gap-1 / gap-2 peaks | 4,068 / 2,344 |
| Support histogram | 10,245 |
| Support forward fraction | 97.618% |
| Stage 65 actuation contacts | 8,217 |
| Pooled / macro orientation | 94.426% / 88.454% |
| CW-Stack2 contacts / symmetry ratio | 147 / 1.9943088× |
| OGB-Double stacked steps / orientation | 488 / 70.287% |

The **1.99×** pill, historical/current provenance separation, peak-versus-histogram distinction and symmetric-GT interpretation are correct in the manuscript and report.

One stale comment remains at `P/scripts/fig_mechanisms_v3_noinv.py:6`, describing three-block CoPhy towers despite the five-block data.

## 4. Provenance and numerical verification

### Checkpoint preservation

All requested checkpoints exist. Original timestamps and sizes agree with the recorded pre-remediation listings.

| Checkpoint | December 17 mtime | Bytes |
|---|---:|---:|
| `edge_bl_ncii_s65.pt` | 11:34:43 | 6,965,411 |
| `edge_bl_spartan_s65.pt` | 11:47:33 | 11,066,699 |
| `edge_bl_cjepa_s65.pt` | 11:19:59 | 11,742,323 |
| `edge_bl_ncii_paperspec_s65.pt` | 15:21:00 | 13,621,029 |
| `edge_bl_spartan_dense_ref_s65.pt` | 15:08:07 | 24,697,507 |
| `edge_bl_spartan_paperspec_s65.pt` | 15:18:49 | 24,699,939 |
| `wm_s65_ab_v92_no_inv.pt` | 00:06:31 | 21,214,311 |

`whatif/stage65/whatif_v92_s65.py` remains 72,461 bytes, dated December 16 at 21:52:55.

**No evidence of overwrite.** Historical byte identity cannot be established conclusively without pre-remediation cryptographic hashes.

### Verified checks

| Check | Result |
|---|---|
| Archived v1 numerical parity | **PASS — 2,016 values, maximum difference 0.00e+00** |
| Two edge tables | **474/474** match JSON |
| All 13 active numerical tables | **1,893/1,893** match source results and compiled PDF |
| Recomputed edge macro averages | Maximum discrepancy 2.22×10⁻¹⁶ |
| Raw contact counts and positive rates | **176/176** method/domain/horizon combinations |
| Raw simulator contact symmetry | Zero asymmetric entries |
| Raw sibling rewiring populations | 2,074 H1 / 921 H5 |
| Train/validation/test episode isolation | Confirmed across eight domains |
| Manifest restoration records | **640/640** pass |
| Main checkpoint | 2,593,782 active / 2,634,495 total, EMA 3,200 |
| Four-term control results | 55.47% / 64.32% / 15.62% confirmed |
| Five-term substitution | None found |

Historical SPARTAN step-1200 exposure is accurately retained in `J:1371–1385`, `P/appendix/protocol.tex:57`, and `S:25,57`. The earlier archive contains retrospective metadata corrections, so its exact numerical parity should be distinguished from an untouched original execution artifact.

### Compiled PDF

| Requirement | Result |
|---|---|
| Total pages | **21 — PASS** |
| Main body ends on page 8 | **PASS** |
| AI Use begins page 9 | PASS |
| Appendix begins page 12 | PASS |
| Overfull boxes | **0 — PASS** |
| Zero warnings | **FAIL** |

`P/main.log:827–828,937` contains two `hyperref` warnings. It also contains 92 underfull horizontal and nine underfull vertical box diagnostics. The build is not warning-free.

## 5. Audit boundary

The sandbox blocked the Python execution request. I completed independent numerical verification using in-memory JavaScript, read-only checkpoint/archive extraction, raw tensor inspection, cached original paper sources, execution records and compiled PDF text. I did not retrain models, execute the evaluation pipeline, or recompile the manuscript.

**Final verdict — FAIL.** The primary numerical results and preservation claims are substantially supported. The incorrect inclusive ranking, overstated baseline fidelity, pre-run freeze claim, false reconstruction bound and remaining protocol descriptions independently prevent acceptance.