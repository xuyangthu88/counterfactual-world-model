# Pass 7 verification audit — **PASS**

**The sole Pass 6 blocking finding and both minor findings are resolved.** All requested numerical, checkpoint-provenance and compiled-manuscript regression checks pass.

## Verification summary

Aliases follow your request. `C` denotes `P/CHANGELOG_V92_REV4.md`, and `F` denotes `agy_noinv_graph_baselines_fix_20261217_events.jsonl`.

| Verification item | Verdict | Independently verified evidence |
|---|---|---|
| B1 — Active selection comment | **PASS** | Correctly describes Eq. 7-inspired validation-only selection with the unpublished +5% allowance. Obsolete active wording is absent. `G:1739–1741,1751–1755,1799–1805` |
| B1 — Historical checkpoint wording | **PASS** | Both JSON strings exactly match the serialized checkpoint’s `selection_rule`. The retrospective note explicitly distinguishes historical wording from corrected attribution. `G:174–187,2248–2250`, `J:54–55,660,1003` |
| SPARTAN v2 checkpoint preservation | **PASS*** | Original metadata, 40 validation records and historical wording remain intact. The checkpoint predates remediation. The recorded final execution used `--eval-only`. `G:2231–2238`, `J:643–985`, `F:198,774,777` |
| Minor — Equation precision | **PASS** | Appendix A.2 now cites Eqs. 7–8 at all requested locations, accounting for shifted line numbers. `G:39–41,1508,2137–2143`, `J:96`, original SPARTAN v3 PDF pp. 15–16 |
| Minor — Legacy v1 comments | **PASS** | Initialization and straight-through estimation are identified as v1 choices. Masked-attention renormalization and earlier adapted status are accurately documented. `G:443–444,468–477,483–485,493–494` |
| Validation provenance | **PASS** | **84/84** records match serialized checkpoints, JSON and execution logs at logged precision. `J:146–327,510–985`, `F:168,196,198` |
| Archive numerical parity | **PASS** | **2,016/2,016**, maximum absolute difference **`0.00e+00`**. Independently confirmed against Git snapshot `61dd2e38`. `J:1406–5285`, `A:138–2561` |
| Edge tables | **PASS** | **474/474** entries match independently in both LaTeX and compiled PDF, including parameter counts and historical step labels. `tables/edge_baselines.tex:7–13`, `tables/per_domain_edge_baselines.tex:5–34`, PDF pp. 7, 21 |
| Original artifact preservation | **PASS*** | `whatif_v92_s65.py` matches commit `51e7eaf0` byte-for-byte. All four original checkpoints retain consistent historical sizes, timestamps and serialized metadata. `J:1329–1397`, `A:60–135`, `trained_weight_audit_s65_no_inv.json:2–13`, `F:7,12,146` |
| Compiled manuscript | **PASS*** | All 22 pages independently decoded. Correct eight-page main body, Conclusion p. 8, AI Use p. 9, Impact/References pp. 9–11, Appendix pp. 12–22. `main.tex:109–129`, `main.log:1682–1730,1790–1834`, `C:4`, `F:754` |

## Independent SPARTAN selection reconstruction

| Quantity | Verified value |
|---|---:|
| Dense-reference validation MSE | 0.0966523782 |
| +5% selection threshold | 0.1014849971 |
| Selected step | 11,500 |
| Selected validation MSE | 0.0984832616 |
| Selected hard-path density | 0.1534309723 |
| Selected step without allowance | 10,500 |

These agree with `J:629–632,648–660,824–845`, `appendix/protocol.tex:53`, `C:14–15` and compiled PDF p. 16.

## Compilation diagnostics

| Diagnostic | Count |
|---|---:|
| Errors | 0 |
| Overfull hbox / vbox | 0 / 0 |
| Undefined references / citations | 0 / 0 |
| `hyperref` warnings | 2 |
| Underfull hbox / vbox | 94 / 9 |

Verified directly against `main.log:827–828,937,1057–1802,1827,1834`. The existing PDF is 440,455 bytes, matching the recorded build output exactly.

## Remaining findings

- **Blocking findings — None.**
- **Minor findings — None.**
- **Numerical regressions — None.**

## Audit boundary

Strictly read-only throughout. No repository or paper files were created, modified, regenerated or deleted. Training, inference and compilation were not rerun.

\* Historical whole-file cryptographic hashes for the checkpoints and PDF were unavailable. Their timestamps, sizes, serialized contents, execution history and independently verified results support preservation. No evidence of overwrite was found.

**Final verdict — PASS.** All requested Pass 6 remediation items are closed.