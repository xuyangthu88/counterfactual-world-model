# Stage 61 — Independent Read-Only Recheck

## 1. Overall Recheck Verdict

**`FAIL (Fixes Required)` — 11/12 fixes passed.**

All **566/566 numerical table entries** independently rechecked against the supplied JSON evidence match at displayed precision. No numerical regression was detected. One reporting issue remains under Fix #10.

## 2. Item-by-item verification

Line citations use `R` for the Markdown report, `P` for the plotting script, `S` for the summary JSON, `W` for the trained-weight audit, `F` for the sparse verification, `D` for decomposed R², and `A` for the initial audit.

| Fix | Verdict | Verification and exact citations |
|---|---|---|
| #1 | [PASS] | Conditional contact equivariance, fixed-axis fallback, fixed-base limitations and separate trained diagnostic disclosed. `R:5,30–40,60–61,174`; `S:55–66`; `W:296–355`; `P:132` |
| #2 | [PASS] | Recurrent history and Full/No-Exo initialization scope corrected. Five-variant sampling parity preserved. `R:40,45,58`; `W:2–29` |
| #3 | [PASS] | H5 improvement **+1.72pp** and OGB-Double **+2.71pp** independently confirmed. `R:6`; `S:1630,2140`; `D:38945,45190` |
| #4 | [PASS] | Both Track A differences correctly rounded to **+3.91pp / −3.91pp**. `R:9,105`; `S:4860,4904,4921` |
| #5 | [PASS] | Mean domain ratio **7.29×** distinguished from aggregate probability ratio **5.20×**. `R:8,63`; `W:48–50,78–222` |
| #6 | [PASS] | All three baseline parameter counts corrected to **3.01M, 1.73M, 13.06M**. `R:81,82,84`; `A:70` |
| #7 | [PASS] | Correct FP32 bound, BF16 timing configuration, exogenous weights and planner parity limitations disclosed. `R:9,118–127,175`; `F:5–49` |
| #8 | [PASS] | Fetch dense negative-distance returns and PushT cumulative clipped coverage and success threshold corrected. `R:155,159–160,163`; `A:72` |
| #9 | [PASS] | CW edge counts **10/10/19**, global edge normalization, **0.20s** duration and 5.75-unit displacement correctly reported. `R:20,108`; `A:73` |
| #10 | [FAIL] | No-Graph explanation and zero-effect versus negative R² distinction corrected. Unsupported oracle results removed. The concluding record attribution remains incorrect. `R:6,104–108,176`; `S:1682,2090,2498–2501,4861,4872` |
| #11 | [PASS] | CW-Pick decline and required CW threshold corrected. Independently calculated threshold is **37.705309%**. `R:180,184`; `S:4324,5232,5338` |
| #12 | [PASS] | PNG title corrected. Trained maximum displays `2.12e−3`, with explicit **25 substeps** and **400 steps**. `P:132,175–177,251`; `W:302` |

**PNG verification — [PASS]**

- Regenerated **2026-12-15 11:16:50 +0800**, after the plotting script update at 11:16:42.
- **556,841 bytes**, **2816 × 1984 pixels**.
- Valid PNG signature, dimensions and all chunk checksums. Visual inspection confirmed the updated labels.

## 3. Remaining issues

**Fix #10 — `R:176` still attributes the Track A `33.59% finHold` record to Full.**

| Variant | Actual random_s59 finHold | Evidence |
|---|---:|---|
| v8.5 Full | 30.86% | `S:4861` |
| v8.5 No-Exo | **33.59%** | `S:4872` |

The conclusion must distinguish Full's **57.81% earlyStop** record from No-Exo's **33.59% finHold** record, consistent with `R:9,139–140`. Its prediction-record language should likewise distinguish improvements over previous stages from the best individual v8.5 variants (`R:75–79`).

No files were modified.