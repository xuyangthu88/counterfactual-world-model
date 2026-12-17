# Pass 6 verification audit — **FAIL**

The revised SPARTAN estimator attribution and training docstring pass verification. **One residual checkpoint-selection attribution inconsistency prevents unconditional acceptance.** All requested numerical and compilation regression checks pass.

## Verification summary

File aliases follow your request. `C` denotes `P/CHANGELOG_V92_REV4.md`.

| Verification item | Verdict | Independently verified evidence |
|---|---|---|
| SPARTAN published specifications | **PASS** | Bernoulli sampling, differentiable Gumbel-softmax, multiplicative attention masking, path composition, sparsity penalty and Table 3 hyperparameters agree with the original manuscript. `G:35–44,160–168,1440–1447,1494–1498,1546–1556,2135–2143`, `J:38–45,96`, `S:22,55`, `appendix/protocol.tex:53`, `C:12–14`, PDF p. 16. Equation-number qualification below. |
| Implementation choices | **PASS** | Four heads, GELU, averaged scaled Q/K scores, learnable `gate_bias`, straight-through Gumbel-Sigmoid training and deterministic `p>0.5` evaluation are explicitly disclosed and implemented. `G:41–44,162,1442–1445,1450–1492,2141–2143`, `J:39,96`, `S:22,55`, `appendix/protocol.tex:53`, `C:13`, PDF p. 16. |
| Checkpoint-selection attribution | **FAIL** | The revised docstring and manuscript correctly disclose the unpublished +5% allowance. Residual wording remains at `G:1799` and in preserved checkpoint metadata at `J:660,1003`. |
| Checkpoint selection and provenance | **PASS** | All **84/84** validation records match serialized checkpoints, JSON and logged values. Independently reproduced NCII step 12,000, dense reference 9,500, SPARTAN without allowance 10,500 and with allowance 11,500. `G:1748–1752,1786–1816`, `J:146–327,510–985`. |
| Archive numerical parity | **PASS** | **2,016/2,016**, maximum absolute difference `0.00e+00`. Also independently matched the original Git snapshot `61dd2e38`. `J:1406–5285`, `A:138–2561`. |
| Edge tables | **PASS** | **474/474** numerical entries match both LaTeX and compiled PDF, including parameter counts and historical step labels. `tables/edge_baselines.tex:7–13`, `tables/per_domain_edge_baselines.tex:5–34`, PDF pp. 7, 21. |
| Original artifact preservation | **PASS*** | `whatif_v92_s65.py` matches Stage 65b commit `51e7eaf0` byte-for-byte. All four original checkpoints retain historical sizes, modification times and consistent serialized metadata. `J:1329–1397`, `A:60–135`, `trained_weight_audit_s65_no_inv.json:2–13`. |
| Compiled manuscript | **PASS** | Independently decoded all 22 PDF pages. Exact eight-page main body, Conclusion p. 8, AI Use p. 9, Impact/References pp. 9–11, Appendix pp. 12–22. `main.tex:109–129`, `main.log:1682–1730,1790–1834`, `C:4`. |

## Remaining blocking finding

### B1 — Residual Eq. 7 checkpoint-selection attribution

The requested docstring correction at `G:1736–1738` is present. However, `G:1799` still states:

> Strict frozen validation-only Eq. 7 selection: min full-val |A_bar^hard| subject to val_mse <= 1.05 * tau_fc_val

The original publication defines constrained optimization in Eq. 7. It does not prescribe this checkpoint-selection procedure or its 5% allowance.

Additionally, `J:660,1003` retain the phrase **“Strict validation-only Eq. 7 rule”**. I directly confirmed that both strings faithfully reproduce the saved SPARTAN checkpoint's `selection_rule`. Their historical provenance should be preserved.

The numerical criterion itself is correct.

| Quantity | Verified value |
|---|---:|
| Dense-reference validation MSE | 0.0966523782 |
| +5% selection threshold | 0.1014849971 |
| Selected step | 11,500 |
| Selected validation MSE | 0.0984832616 |
| Selected hard-path density | 0.1534309723 |
| Selected step without allowance | 10,500 |

**Required correction:** Update the active comment at `G:1799` to describe Eq. 7-inspired validation-only selection with the unpublished allowance. Explicitly distinguish the historical checkpoint wording from the corrected attribution, preserving the serialized checkpoint.

## Minor findings

- **Equation-number precision.** SPARTAN Appendix A.2 defines the constrained problem in Eq. 7 and the Lagrangian in Eq. 8. `G:39–40,1505` compress this distinction. The precise citation is Appendix A.2, Eqs. 7–8.
- **Legacy v1 comments.** `G:439,464,478–482` retain unsupported source attribution for gate initialization, the straight-through estimator and an “exact Eq. 4” claim despite v1 renormalizing masked attention. These are confined to the earlier adapted implementation.

Original-source evidence comes from `spartan_2411_06890.pdf.txt:246–284,294–315,350–365,833–859,870–898`, independently checked against the original arXiv v3 PDF pp. 4–5 and 15–16.

## Compilation diagnostics

| Diagnostic | Count |
|---|---:|
| Errors | 0 |
| Overfull hbox / vbox | 0 / 0 |
| Undefined references / citations | 0 / 0 |
| `hyperref` warnings | 2 |
| Underfull hbox / vbox | 94 / 9 |

`main.log:827–828,937,1057–1802,1827,1834` agrees with `C:4`.

## Audit boundary

Strictly read-only throughout. No repository or paper files were created, modified, regenerated or deleted. Verification included raw source, serialized checkpoint metadata, historical execution logs, Git objects, JSON records, LaTeX, original publication PDF, compiled manuscript PDF and compilation logs.

\* Historical whole-file checkpoint hashes were unavailable, limiting proof of byte-for-byte checkpoint preservation. Training, inference and compilation were not rerun.

**Final verdict — FAIL.** The remaining issues concern source attribution and documentation. No numerical regression or need for retraining was identified.