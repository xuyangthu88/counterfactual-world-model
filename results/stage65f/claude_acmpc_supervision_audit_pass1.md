I couldn't get an Antigravity cross-check: the MCP call was denied for lack of permission, the same as in Round 1. I also wasn't permitted to run Python. Every finding below therefore comes from my own static read of the code and its upstream interfaces, with file:line evidence.

# Stage 65f AC-MPC audit: Round 2

**Audited hashes (both match the request):**
- `whatif/stage65f/ac_mpc_core_s65f.py`: `91f90912f97c8dd6bf4afb9b7a16775257c599ff0dcf3c5e0ff706a1db93cc3b`
- `whatif/stage65f/ac_mpc_eval_s65f.py`: `c24d6b558da6da2c6a1be0b3b9af7fc16d83ea5b78e578e29cd2fbffc6d4b15d`
- `results/stage65f/acmpc_verify_s65f.json`: `bdddbcda…7c88`

**Verdict: FAIL.** There are 6 blockers. Two of them crash outright (P2 on `ogbench_double` and `cw_stacking2`; P3 eval on every domain). One makes the P2 negative control invalid. One makes the offline P3 critic degenerate. Two corrupt the core action-coordinate mechanism on PushT and CW, or confound its ablation.

The self-verify JSON passes only because it never runs the paths that break. It tests B1 on fetch_push and the codec at δ=0. It never runs the P2 scorer, P3 eval, any 2-object domain, the ZOH path, shuffled feedback, or any JEPA/CF-JEPA adapter.

Some names in the audit request don't exist in the code:

| Requested | Actual |
|---|---|
| `ActionPriorPolicyS65F` | `DistilledPriorPolicyS65F` |
| `abduct_f1_prime_retry` | `apply_f1_prime_retry_reabduction` |
| `load_p2_events` | none; events come from the manifest `manifest_cf_rewind_s65.pt` |
| `results/stage65e/p1_manifest_50ep_s65e.json` | `data/stage65e/manifest_fork25_50ep_s65e.pt`, which is the same file Stage 65e used |

## Blockers (P0)

| # | Blocker | Location | Effect |
|---|---|---|---|
| P0-1 | P2 scorer can't broadcast on 2-object domains | eval:421-422, 438, 450-453 | P2 crashes on `ogbench_double` and `cw_stacking2` |
| P0-2 | `shuffled_feedback` reuses the event's own feedback | eval:467, 518-519, 544-545 | The negative control is invalid |
| P0-3 | P3 eval treats integer seeds as dicts | eval:836 | `TypeError` on every P3 domain |
| P0-4 | Offline critic only ever sees reached goals | eval:711-724, 760 | The frozen-swap critic degenerates to W ≡ 1 |
| P0-5 | ZOH anchor and warm-start shift use the wrong coordinates on absolute domains | core:1025-1029, 1054, 1079-1091; eval:304-310, 902-903, 1105-1106 | PushT and CW sampling and warm starts are pulled toward "release" |
| P0-6 | `--no-delta-param` also replaces the anchors with action 0 | core:193-198, 1005-1010, 1022, 1127 | The E1 ablation is confounded |

## Gate 1: Architecture cleanliness: PASS

- There is no intent head, no `o_hold`/`o_entity`, no GAT or `DirectedGraph*`, and no PPO, harm, LCB, topo or frontier logic in either file. Grep hits are docstrings and helper imports only: `semantic_hold_action_block_torch`, `select_finite_elites_s65d`, `OfficialEnvS65D`.
- P1, M (disclose): the prior update is advantage-weighted BC (eval:799-805, `exp(3·adv)`), not "pure BC" as core:534 claims. It is not forbidden, but the docstring should say so.
- One solver, `solve_ac_mpc_s65f`, is shared by P1 (eval:290), P2 (eval:487, 523, 569) and P3 (eval:891, 1094).

## Gate 2: Action codec and physical units

**PASS:**
- δ=0 reproduces A^0 exactly, including the ±2e-4 dither and the clamp order. This matches `semantic_hold_action_block_torch:209-224`.
- CW conversions are correct: x·0.5, y·0.5, z·0.25+0.25, which gives low [-0.5,-0.5,0] and high [0.5,0.5,0.5]. Fingertips use ×0.065 with slots [1,2,3], and [2,3,4] for stacking2.
- PushT anchor is `(100/256)·x[1,:2]`.
- Cumulative knots are correct. Zero-increment tails hold the plan's last target, which is design E6, not A^0(x_t).

**P0-6: `--no-delta-param` confounds E1 with a harmful anchor.**
- When `use_delta_param=False`, `decode_knots` returns early (core:193-198). The "brake" candidate (core:1022) and `a_brake_blk0` (core:1005-1010) then decode to absolute action 0. That means "go to arena centre" on PushT and "fingertips to workspace centre" on CW, not A^0(x_t).
- If the κ gate fires (CLI default 0.05), that action is executed (core:1127).
- On Fetch the gripper σ also changes from 0.10 to 0.50 (core:131 vs 134), so a "null" E1 effect on Fetch/OGB is confounded too.
- **Fix:** build the anchors as explicit action blocks in every mode: `semantic_hold_action_block_torch(dom, x0)` tiled over H+L, and ZOH tiled. Keep σ identical on relative domains.

**P1, M (CW authority).** Centroid+squeeze keeps the formation's shape. There is no per-finger z, no tangential motion and no formation yaw.
- Pushing, picking and stacking2 poses are reachable in principle by translate, squeeze and lift.
- Cube-yaw control (cw_pushing overlap) and grasping from degenerate formations are weak.
- `u_xy` (core:216, 269) is not a unit vector when fingers are near the centroid; `|r|/(|r|+0.015)` is about 0.57 at 2 cm.
- Keep the `--no-cw-cs` arm, but see the P3 checkpoint-name item under Gate 6.

**P1, M.** `encode_first_block_from_raw` (core:271-279) is not an exact inverse of `decode_knots` when the mean of the u_i is non-zero, so the BC targets are biased. Add a round-trip test `encode(decode(k)) ≈ k`.

**P1, L.** ZOH stores the dithered `a_exec[-1]` (eval:301, 579, 1104), so z creeps by +2e-4 per block. Store the undithered endpoint instead.

**P1, L.** Colored noise (β=2) on cumulative increments makes later knots drift almost linearly. CW H=4 gives up to about 0.5 m of offset before clamping, so many samples are wasted. This is tuning, not a bug.

## Gate 3: Shift invariance, E1–E7, the κ gate and KL

**Honest:** core:1084 subtracts the max only for numerical stability. Nothing pretends that subtracting J₀ changes the weights.

**P0-5: ZOH and warm-start coordinates are wrong on absolute domains (PushT, CW).**
1. The ZOH candidate is stored in `all_knots` as zeros (core:1026), the same as brake, but its action is decoded around `zoh_pt` (core:1027). Every other candidate is decoded around `brake_pt`.
   - When ZOH is an elite or the best candidate, its zero knots are averaged into the MPPI mean (core:1085-1091) and returned as `best_knots` (core:1081). Both are then read with **brake** semantics.
   - On CW during a grasp, brake means "release". The sampler and warm start are pulled toward letting go exactly when holding scores best.
2. The warm start is shifted with `cat([bk[1:], 0])` (eval:304-310, 902-903, 1105-1106).
   - Knots are cumulative increments relative to A^0(x_t). After the shift, the executed block's cumulative offset is dropped and the plan is re-anchored at A^0(x_{t+1}). On CW, that throws away the accumulated squeeze.
   - The shift is also applied when the κ gate executed the anchor instead of the plan.
- **Fix, minimum:** keep anchors out of the elite/mean/std update and out of `best_knots`; use them only in the final argmax.
- **Fix, warm start:** re-express it relative to the new brake: `k'[0,0] = enc(zoh_new − brake_new) + bk[1,0]` (exact for PushT, projected for CW-CS). Reset the warm start whenever the anchor was executed.
- **Optional ablation:** decode non-anchor candidates around ZOH when it's available.
- This needs fixing before any E1/E2 claim on PushT or CW.

**κ gate:**
- **Fair:** one threshold for all WMs, compared against `max(J_brake, J_zoh)` (core:1111-1130).
- **P1, H (misleading claims):** κ is a hand-set constant. No code calibrates it.
  - core:15-16 says "selection-aware val-calibrated".
  - The eval docstring (eval:17) says "calibrated κ_d".
  - The P2 JSON `kappa_honest_note` (eval:646) says "calibrated on validation residuals". That is false.
  - Either implement the Round 1 selection-aware calibration (same planner on val roots, sim-restore both δ* and Hold, take a quantile) or relabel it as "fixed κ=0.05, uncalibrated".
  - One threshold also means different things on the `prob_success` scale [0,1] (about 6 of 128 MC samples) and on the `neg_rms` scale.
- **P1, M:** CLI defaults silently override the function defaults (eval:1304-1310).
  - P1 runs with κ=0.05 although the function default is 0.0.
  - The P2 budget becomes 256/24/5 instead of the CF-JEPA-aligned 256/32/4.
  - P2 KL becomes 0.02 instead of 0.01.
  - The values are recorded in the output JSON, but they contradict the docstrings.

**KL:**
- **P1, M:** `kl_inv_var` is never passed, so this is not the Round 1 empirical-Σ KL.
- The scale `0.5·λ·mean(k²)` at λ=0.02 is about 1e-4 to 1e-3, which is negligible next to J. E3 is effectively off, so `--kl-lambda 0` will likely show nothing.
- ZOH pays no KL (zero knots) even though it is far from brake. That is harmless at this scale.
- On relative domains the KL is a coherent velocity-energy penalty.

**Ablation flags:** `--no-anchors`, `--no-shrinking-horizon`, `--no-hold-tail`, `--kl-lambda 0`, `--kappa-gate 0`, `--force-zero-contact` (WhatIf only) and `--no-history` (P1 only) are wired correctly. `--no-delta-param` is broken (P0-6) and `shuffled_feedback` is broken (P0-2).

## Gate 4: P1 subgoal protocol

**PASS:**
- Same manifest as S65e, the same `obs0` restore assertion, the same CRN seed `65200+ep_id·100+bi`, and identical metrics (S65e:280-335).
- Shrinking horizon is H=min(5,10−b). The tail is added only when `rem>5`, so it never overruns the episode.
- The tolerance `pos_tol/scale_to_phys` and the PushT angle term both match `_subgoal_reached`.

**P1, M:**
- The potential averages distance over objects (core:457), while `_subgoal_reached` uses the max (stage64 `eval_3protocols_s64.py:75`). That matters for `ogbench_double` and `cw_stacking2`; use a soft-max or the max.
- Fork-JEPA and LeWM are scored through the frozen ridge decoder, not their native latent objective as in the S65e `native_latent` rows. This is a decoder handicap, so report both.

**Adapter:** `hist_valid`, `pro_hist`, `act_hist_node` and `prev_mem=None` match the S65e adapter call-for-call. `no_history` reproduces the env-reset form `[0,0,1]` for all families. Proprio is consistent: PushT has no proprio slot in the data either, and CW/Fetch/OGB all have `role[6]=pro`.

## Gate 5: P2 rewind / retry / replan

**P0-1: P2 crashes on 2-object domains.**
- `_compute_cohort_factual_std_s65d` returns a flat `(n_obj·n_dims,)` array (s65d:164-165).
- eval:422 treats it as `(n_obj, n_dims)`. Then `(P,2,3)/(1,6)` fails to broadcast at eval:438 and 450-453.
- **Fix:** `.view(len(oi), len(dims))`, then smoke-test P2 on all 8 domains.

**P0-2: `shuffled_feedback` is not a negative control.**
- `prev_donor_att` is overwritten by the **current** event's attempt 1 (eval:544-545) before attempts 2 and 3 read it (eval:518-519).
- At attempt 2 it is identical to `f1_prime`. At attempt 3 it is the event's own genuine, if stale, feedback.
- **Fix:** take the donor from a different event chosen deterministically, e.g. event (i+1) mod N's manifest `(a_b0_h1, obs_b0_h1)` converted with `official_obs_to_pure_graph_torch_s59`. Or snapshot the donor before the event and update it only afterwards.

**F1′ (E7):**
- The window [x_{t−1} →(a_{t−1})→ x_t →(a_att)→ o_att] is correct.
- `h_kin0`, `h_con0`, `v_carry0` and `a_hist_last` are preserved (they come from the second transition, ablation_tiers:549-559).
- The only evidence used is the executed attempt's outcome, so there is no oracle leakage.
- **P1, H:** the `prior_g` recomputation (core:759-779) uses raw `rel_p/rel_v`. `ab_v92_no_inv` (`whatif_v92_s65.py:568-581`) and `use_eng_geom=True` tiers use SE(2)-framed features, so `prior_g` there is silently wrong.
  - It is correct for `b1_canon` and the S65f variants, which use raw features.
  - **Fix:** dispatch to the model's own code path. Add an identity test: recomputing with the root's own `z_con` must reproduce `cache['prior_g']` bitwise.

**Calibration:**
- The `val` split is audited as disjoint from the P2 events (`collect_eval_manifests_s65.py:700-740`), so there is no leakage.
- The residual sign `p_true − p_hat` is right.
- Contact-bin indexing `[oi][:, ei]` is identical in the fit and in scoring.

**P1, M:**
- CF-JEPA residuals are fitted in `prospective` mode (eval:89) but used in `eq6`/`factual` modes.
- The calibration cache file (eval:186, 409) ignores `force_zero_contact`, so the zero-contact arm is scored with the intact model's residuals.

**P1, H (feedback asymmetry; label it or equalise it):**
- CF-JEPA gets the factual-branch outcome `obs_b0_h1` at the 1-shot (eval:493-494). This matches s65d:1012, but B1 gets nothing at the 1-shot.
- Fork-JEPA and LeWM get no retry feedback at all.
- Add a B1 1-shot F1′ arm using `(a_b0_h1, obs_b0_h1)` for parity.

**P1, L:**
- S65d's `missing_prev_res` exclusion from `complete_only` and its per-attempt rewind-drift assertions were dropped.
- T17 runs `factual` at step 0 even under `cf_mode=prospective` (eval:563-568).
- The 1-shot and T16 use no ZOH, although a_{t−1} is available in `act_hist_raw`.

## Gate 6: P3 long-horizon

**P0-3: P3 eval crashes.** `manifest_official_task_s65.pt` is `{dom: [int seeds]}` (`collect_eval_manifests_s65.py:762-765`), but eval:836 indexes `ep_spec['restore_spec']`. **Fix:** `env.reset(seed=int(ep_spec))`, and record the seed SHA with `_manifest_seeds_sha256_s65d`.

**P0-4: the offline critic has no negative targets.**
- HER relabelling sets g = ach[k_fut] and t_end = k_fut+1 (eval:714-716). Non-HER offline goals are the segment's own final state (eval:760).
- With γ=1 and terminal-only targets, every bootstrap chain ends in S_d(x, achieved(x)) = 1. The TD fixed point is W ≡ 1 on the data support.
- `frozen_wm_swap` uses this critic alone, so W can't tell candidates apart, beyond Φ plus extrapolation.
- **Fix:** decouple τ from k_fut, i.e. sample t_end ≤ k_fut so the goal is not yet reached at τ=0 and S_d < 1. Add cross-episode goals as well. Before trusting the critic, check W calibration against realised S on held-out real-goal rollouts.

**PASS:**
- There is no cross-episode bootstrapping: indices stay inside one per-root/branch segment (eval:722-729; s65d:1361-1425).
- τ=0 gives S_d exactly. U is zero-initialised and the twin heads take the min. Polyak 0.005 is applied to parameters. n=min(3, τ).
- τ is in blocks everywhere (`env.max_steps = native//5`) and native steps are counted from `exec_len`.
- `native_score_s65f` matches the official definitions: Fetch < 5 cm, OGB all cubes ≤ 4 cm, PushT IoU/0.95, CW AABB overlap on the correct slots. The PushT absorbing threshold ≥ 1 corresponds to coverage ≥ 0.95.
- The potentials are state-only and lie in (0,1]. `cw_stacking2` has no stage switch, and J_P3 has no intermediate shaping.

**P1, M (P3):**
- The checkpoint name (eval:951, 1033) omits `cw_centroid_squeeze`, so `--no-cw-cs` reuses an 8-D prior with an 18-D codec and crashes on reshape.
- The buffer holds 3000 episodes (eval:959) but receives about 6000 offline segments, so it silently evicts the first half of the roots.
- Offline τ is `T_max − t_i`, not the true `ep_step` that the design asked for.
- PushT's primary metric is the episode-max substep reward, which is not Markov. W is terminal-state, so "zero mismatch" is not exact for PushT.
- At τ ≥ 1, prior knots are read relative to ZOH (core:921-922), but they were trained relative to brake.
- The frozen critic gets 6k offline steps with no SAC-HER data, against the design's 20k. `n_eval` is 32 because the manifest has only 32 seeds.
- Online training overshoots its step budget by up to one episode. Online seeds above i=127 are outside the audited disjointness range.

## Gate 7: WM adapter and baseline fairness

- Same solver, CRN seeds, budgets, bf16 autocast and `gate_soft=0.25` for every WM. The force-zero-contact intervention is exact (0.0 difference, verified).
- **P1, H (multi-seed):** `b1_canon` is hard-coded to the s6501 file (core:613-620), while S65e resolves it per seed through `ckpt_path_s65e`. Seeds ≠ 6501 would silently reuse B1-s6501.
- **P1, M:** no Stage 65f B1-variant checkpoint exists yet (`results/stage65f/checkpoints/` is empty). `cf_jepa_canon_20k` is still training (4k of 20k steps). Neither can load until training finishes.
- Checkpoints that exist and match the S65e loader: `b1_canon`, `fork_jepa_canon` s6501, `lewm_canon`, `cf_jepa_canon` 5k.
- The JEPA and CF-JEPA adapter paths are never exercised by verify; add a smoke test.
- CF-JEPA Eq. 6 uses an explicit factual `ẑ(a_b0)`. That is cleaner than upstream's "candidate 0 is factual" convention and equivalent at H=1.

## Gate 8: Remaining P1 items and fix order

- **P1, H (operational):** output filenames (eval:367, 651, 1178) don't encode the ablation flags, so a `--force-zero-contact` run without a new `--tag` overwrites the main run's results. Derive the tag from the flags or assert that it's unique.
- **P1 (scope):** several Round 1 Q4 items are not implemented: the oracle-sim arm, the z-donor intervention (`override_z_cache` is never wired to anything), Exp-B P2 retry, and per-WM κ_d.

**Suggested fix order:**
1. Fix P0-1 through P0-6.
2. Add smoke tests: P2 on all 8 domains; P3 eval on one seed; JEPA, CF-JEPA and LeWM adapters; the ZOH path; the F1′ `prior_g` identity; the codec round trip.
3. Fix the κ wording.
4. Encode the ablation flags in the output tags.
5. Resolve B1 checkpoints per seed.
6. Re-submit for audit.

Only P1 runs on Fetch and OGB with the full arm are free of all six blockers. Everything else is blocked.

VERDICT: FAIL
