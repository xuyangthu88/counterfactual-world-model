I couldn't get an Antigravity cross-check: the MCP call was denied for permission, the same as in Pass 1. I also wasn't permitted to write or run a probe script, even on CPU. Everything below comes from my own line-by-line static read of the code and its upstream interfaces. I'm taking the numbers in the verify JSON as reported; I couldn't re-run them.

# Stage 65f AC-MPC audit: Pass 2

**Audited hashes (all three match the request):**
- `whatif/stage65f/ac_mpc_core_s65f.py`: `0403eab9e7a3091a00450e5d86a9511960b04103090be1a6586d8c20a12007bd`
- `whatif/stage65f/ac_mpc_eval_s65f.py`: `99799dfce81c6541afee3c9dfabac796a0f868ea565832ff3b622b66293aac6e`
- `results/stage65f/acmpc_verify_s65f.json`: `31cff1e025eb9c3915424f5f9c7f9822119b8977c41424b76093ee5e9215f613`

**Verdict: PASS_WITH_CAVEATS.** All six Pass 1 blockers are fixed. The fixes introduced one new correctness bug: a wrong `prior_g` in F1′, but only for the Stage 65f B1 variants, whose checkpoints don't exist yet. In Pass 1 I rated the same kind of bug (wrong `prior_g` for one model family) as P1-H, so I rate it the same here. It is still a hard condition before those specific arms run. There are no stale shared-P3 checkpoints or calibration caches that could bypass the fixes.

## The six Pass 1 blockers: all fixed

| # | Fix verified at | Notes |
|---|---|---|
| P0-1 | eval:481 `.view(len(oi), len(dims))` | Upstream flattens object-major (`eval_control_aligned_s65d.py:164`). `_obj_slots` (Stage 64) and `_domain_obj_ee_slots` (Stage 60) agree on all 8 domains. The scorer at eval:494-511 and the shape of `eps` (M, n_obj, n_dims) at eval:167 now broadcast correctly. |
| P0-2 | eval:535-544, 606-607 | Each donor is event `(i+1) % N` from the same domain, with a different `event_id` asserted. Its `(a_b0_h1, obs_b0_h1)` is built once and never overwritten by the current event's attempts. `a_b0_h1` is unpadded (5, adim), which matches the F1′ call. |
| P0-3 | eval:970-973 | `env.reset(seed=int)` returns the obs dict (`official_envs_s59.py:516-554`), the same way Stage 65d uses these seeds. The seed SHA is recorded at eval:1331. |
| P0-4 | eval:823-856 | Three sampling regimes: 35% reached, 35% decoupled `t_end`, 30% real or cross-episode goals. The cross-episode index never picks the same episode. Regimes 2 and 3 give real `S_d < 1` terminals. Up to 3×2048 = 6144 segments fit in the 8000-episode buffer, so nothing is evicted. **But see the τ-support caveat below.** |
| P0-5 | core:1124-1144, 1192-1204, 358-381, 1031-1042; eval:342-349, 1040-1048, 1262-1269 | The anchors never enter `all_knots`, `el_knots`, `cur_mean` or `best_knots`. Scoring them in a separate batch is valid because all three scorers are per-candidate and deterministic (fixed `eps`, no batch normalisation). The shift decodes around brake(x_prev), drops block 0 and re-encodes around brake(x_next): exact on PushT, least-squares projected on CW-CS. It resets when an anchor executes. Prior rollouts decode each step around brake(x_cur). |
| P0-6 | core:199-215, 1096-1099, 137-145 | The anchors are explicit `semantic_hold_action_block_torch` / ZOH blocks in every mode. Fetch/OGB σ₀ is identical across modes. |

**P1 fixes I verified:**
- κ wording: no leftover "calibrated" claims (grep-clean).
- CLI defaults match the function defaults: P1 300/30/6, κ=0, KL 0.02; P2 256/32/4, κ=0.05, KL 0.01; P3 192/20/5.
- The prior docstring now says advantage-weighted BC.
- The P1 potential uses `amax` over objects.
- B1 checkpoints resolve per seed (core:715-719).
- `cwcs` is in the P3 checkpoint name; `z0con` and `cf_mode` are in the calibration cache name.
- P2 rewind assertions, `missing_prev_res` and the T17 step-0 mode are fixed. History ZOH and `--b1-oneshot-f1p` are added.
- The P3 online budget cap is exact to the block.
- The least-squares inverse is exact (on blocks where z moves; see N2).
- `recompute_prior_g` is correct for `b1_canon` and `ab_v92_no_inv`.

## New findings introduced by the fixes

**N1 (P1-H, regression; hard condition for S65f-variant P2 F1′ arms).** `recompute_prior_g` picks its path with `getattr(self.raw, 'use_eng_geom', True)` (core:834).
- `AblationWhatIfB1S65F` is a plain `nn.Module` (`b1_ablations_s65f.py:147`) with no `use_eng_geom` attribute anywhere in the file. The `getattr` therefore returns `True` and applies the SE(2) frame.
- That model's own `abduct_cached` builds `prior_g` from **raw** `rel_p/rel_v` (`b1_ablations_s65f.py:621-637`).
- Result: F1′ T16, `shuffled_feedback` and `--b1-oneshot-f1p` on 6 of the 7 S65f variants would get a silently wrong `prior_g`. `b1_simple_gate_noprior` is unaffected because its head is `None`.
- The verify identity test (eval:1460) covers only `b1_canon` and `ab_v92_no_inv`, so the claim "verified 0.0 on S65f" doesn't hold.
- **Fix:** set the path explicitly per class or `model_name`, e.g. a default of `not isinstance(self.raw, AblationWhatIfB1S65F)`. Then add the identity test on one randomly initialised S65f variant.

**N2 (P1-M).** CW flat-z handling averages x and y as well as z.
- In `undither_block_end` (core:191-196) and `encode_seq_from_raw` (core:315-320), the per-finger `is_flat` mask of shape (…, 3, 1) broadcasts over x, y and z.
- On a block where z is flat but x/y move, the ZOH endpoint, warm-start knots and BC targets are biased by about 1/8 of the knot-to-knot xy difference.
- This happens when dz is exactly 0, which is common in scripted data, or when z is clamped at the table (az = −1), which is plausible in pushing.
- The round-trip test can't catch it: its `linspace` knots always move z (eval:1385).
- **Fix:** average only channel 2.

**N3 (P1-H, scope of the P3 frozen arm).** The frozen critic and prior are only trained at small τ.
- Offline segments have T ≤ `HORIZON_S65` = 5 (`whatif_v92_s65.py:60`), so the shared critic and prior only ever see τ ∈ [1, 5].
- `_eval_p3_episodes_s65f` queries them at τ_end up to about 95 blocks on OGB-double and stacking2, and up to 100 for the prior.
- So W is extrapolated for most of each episode. Verify only probes τ=1 (eval:1569).
- Every WM uses the same critic, so the WM-swap comparison stays fair. But "W = finite-horizon terminal score" can't be claimed for the frozen arm beyond τ=5.
- **Before launching P3 frozen:** either clamp the τ fed to the critic and prior to 5 in frozen mode, or run a W-vs-τ diagnostic (τ ∈ {1, 5, 20, 50, 95}, near vs far goals) and disclose it in `finite_horizon_note`. The online arm does have long-τ support.

**N4 (P1-M, E1 ablation).** Three issues with `--no-delta-param`:
- On absolute domains, `shift_warm_knots` appends `zeros` (core:375-377), which there means absolute action 0 (the arena centre). That is inconsistent with `decode_knots`' own tail convention (core:238-242) and handicaps the ablation arm. The zero padding at eval:312 and 1010 has the same problem.
- On CW the flag also turns off centroid-squeeze (core:123), going from 8-D to 18-D. The clean CW comparison for E1 is `--no-cw-cs` vs `--no-cw-cs --no-delta-param`.
- On Fetch/OGB the flag does nothing: decode, σ₀, anchors and shift are identical, so those runs would be bit-identical. Report E1 as N/A there and don't spend compute on it.
- Minor: in absolute no-delta mode, the KL is centred on absolute 0.

**N5 (P1-M, labelling).** `retry_mode` only affects WhatIf models (eval:602-607).
- CF-JEPA always uses its own Eq. 6 hindsight at T16 (eval:609), so its `ret_factual` and `ret_shuffled_feedback` files would duplicate its main run. Record or enforce this.
- The disjoint donor comes from a different scene, so it's an out-of-distribution "teleport" control rather than plausible-but-wrong feedback. Keep F1′ vs `factual` as the primary comparison.

**N6 (P1-M, operational).**
- The P2 filename omits `n_events` (eval:755). The P3 filename omits `n_eval`, `offline_steps` and `online_native_steps` (eval:1353). A smoke run with the default tag would overwrite the full run.
- The shared-P3 checkpoint and the calibration caches are skipped if the file exists (eval:1098, 464), and neither is versioned by code. None exist today; delete them after any code change.

## Pass 1 caveats still open (non-blocking; disclose)

- CF-JEPA residuals are calibrated in prospective mode but scored with Eq. 6 (eval:462). The `offline_audit` CLI writes an `_eq6_hindsight` cache that P2 never reads (eval:1647).
- `kl_inv_var` is never passed, so E3 is essentially off.
- Fork-JEPA and LeWM are scored through the ridge decoder, and get no retry feedback.
- CW `u_xy` is not a unit vector near the centroid.
- P1 doesn't use history ZOH at block 0 (eval:290).
- Online seeds with index above 127 are outside the audited disjointness range.
- The PushT primary metric isn't Markov (disclosed).
- Not implemented from Round 1 Q4: the oracle-sim arm, the z-donor intervention, and per-WM κ.
- Checkpoints not yet available: `results/stage65f/checkpoints/` is empty, and `cf_jepa_canon_20k` is still training.

## Launch scope

**Cleared to run:** P1, P2 and P3-online for `b1_canon`, `ab_v92_no_inv`, `fork_jepa_canon`, `lewm_canon`, `cf_jepa_canon` (5k), `semantic_hold_a0` and `prior_only`, plus the anchor/KL/κ/zero-contact/no-history ablations. Use distinct tags for smoke runs.

**Conditions:**
1. Fix N1 before any S65f-variant P2 run with F1′, shuffled feedback or `b1os`.
2. Fix N2 and N4 before quoting ZOH or E1 numbers on CW/PushT.
3. Address N3 before making value claims from P3 frozen-WM-swap.

VERDICT: PASS_WITH_CAVEATS
