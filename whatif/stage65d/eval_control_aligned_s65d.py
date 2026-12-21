"""Stage 65d Official-Aligned Control Evaluation Suite (Protocol 1 Fork-JEPA & Protocol 2 CF-JEPA).

Strictly aligns early-stopping semantics, goal/metric definitions, and controller budgets with the real
official papers (`fork-jepa.pdf` arXiv:2611.28350v1 & `cf-jepa.pdf` arXiv:2611.24778v1), transparently
recording every protocol difference and reporting unmodified official simulator `final success` & `return`:

  1. Protocol 1 (Fork-JEPA-Aligned 25-Step Short-Horizon Subgoal Reaching on `manifest_fork25_s65.pt`):
       - PRIMARY solver: Verbatim upstream `stable-worldmodel@21446f1e` Vanilla CEM (`solve_vanilla_upstream_cem_s65`,
         `P=300, E=30, H=5, I=30 PushT / I=10 others`, pure terminal L2; `cem_alignment_s65.json` verifies 0.0
         update-equation parity on `act_dim=4, clamp_eval=False`, while online execution uses `clamp_eval=True`
         with per-block deterministic seeding). SECONDARY solver: `adapted_cem` (for Stage 65 continuity).
       - Early-stopping alignment (transparent dual reporting):
         * In `fork-jepa.pdf`, App. E.1 specifies a terminal distance criterion and App. E.5 illustrates trajectories
           with varying termination lengths, while visual benchmarks inherit LeWM / `stable-worldmodel-v1` budgets
           without printing an explicit visual early-stop theorem.
         * We execute EVERY episode for the FULL 10-block (50 native steps) budget — stopping ONLY on real official
           simulator `term`/`trunc` — and report BOTH:
             (a) `forkjepa_early_stop_subgoal_success_rate` (reached subgoal tol at ANY block 1..10, plus steps-to-reach),
             (b) `strict_final_step_subgoal_success_rate` (still within subgoal tol at episode end: block 10 or `term`/`trunc`),
             (c) Unmodified official `official_final_success_rate`, `official_return_mean`, `official_final_frac_mean`,
                 and `official_native_primary_score` (using `OfficialEnvS65D` + `restore_env_s65d` with physical OGBench
                 target mocap restoration!).
       - Evaluates frozen `ab_v92_no_inv` vs 5k-budget-aligned `fork_jepa_s65d_5k_matched`,
         `fork_jepa_s65d_5k_matched_lam1`, `lewm_s65d_5k`, `cf_jepa_s65d_5k_prospective`,
         `cf_jepa_s65d_5k_factual`, plus `semantic_hold_a0`.

  2. Protocol 2 (CF-JEPA-Aligned One-Shot, Same-Event Retry Table 16, & 3-Step Replanning Table 17 on `manifest_cf_rewind_s65.pt`):
       - NO early stopping on success anywhere — strictly FINAL-STEP ONLY `RMS standardized coord dist < 0.2`
         (`cf-jepa.pdf` App. C p. 53, Table 16-17 p. 55).
       - Evaluation-cohort factual outcome std (`cf-jepa.pdf` App. C p. 53): computed deterministically over ALL 48
         pre-fixed evaluation cohort factual H1 outcomes (`ev['obs_b0_h1']`) on active physical coordinates
         (`(x, y)` 2D on PushT to exclude constant-zero `z`; `(x, y, z)` 3D on the other 7 domains), shared identically
         by CEM search and RMS scoring across all arms.
       - Exact CF-JEPA App. C p. 52 CEM budget: `P=256, E=32, I=4` (round 1 uniform `[-1, 1]`, rounds 2-4 clipped
         Gaussian with `std >= 0.01`, best-seen command with finite-cost guard).
       - Clean separation of 3 CF-JEPA inference modes:
           * `cf_jepa_s65d_5k_factual`: pure factual predictor (`u_res = 0` everywhere — exact paper control arm!).
           * `cf_jepa_s65d_5k_eq6_hindsight`: Table 16 Attempt 1 uses pure `factual` (`u_res = 0`), Attempts 2-3 add
             exact Eq. 6 residual from the immediately preceding independent attempt; Table 17 Step 0 uses pure
             `factual`, Steps 1-2 add the EXACT cached previous-decision factual prediction residual
             `u_prev = (z_obs_t - z_hat_prev) * obs_mask` (avoiding 2-frame re-prediction mismatch!).
           * `cf_jepa_s65d_5k_prospective`: history-transition residual mode.
       - Complete-budget isolation: tracks `completed_full_budget` (5 steps for 1-shot/retry, 15 steps = 3 blocks for
         Table 17/H3) and reports `*_complete_only` (strict complete-budget denominator), `*_all_end_state`, and
         `*_incomplete_as_fail` alongside exact `n_complete / n_total` counts.
"""
import argparse
import math
import time

import numpy as np
import torch

from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage57.official_envs_s57 import (
    block_raw_to_pure_graph_node_action,
    pad_act_block_s57,
)
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage63.baselines_s63 import flatten_action_block
from whatif.stage59.official_envs_s59 import (
    BLOCK_STEPS_S59,
    OFFICIAL_SPEC_S59,
    official_obs_to_pure_graph_torch_s59,
)
from whatif.stage60.causal_mppi_diff_s60 import sample_beta_colored_noise
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage64.collect_eval_manifests_s64 import _obj_slots
from whatif.stage64.eval_3protocols_s64 import _ee_slots, _subgoal_reached
from whatif.stage65.baselines_s65 import PaperAlignedCFJEPAS65, decode_jepa_rollout_s65
from whatif.stage65.collect_eval_manifests_s65 import TRAJ_SOURCE_S65, restore_env_s65
from whatif.stage65.collect_official_s65 import DATA_S65
from whatif.stage65.eval_3protocols_s65 import (
    _score_p1_candidates,
    get_or_fit_act_stats_s65,
    solve_vanilla_upstream_cem_s65,
)
from whatif.stage65.fast_cuda_graph_v92_s65 import FastSparseWhatIfV92
from whatif.stage65.train_and_eval_s65 import load_model_s65
from whatif.stage65.whatif_v92_s65 import PureNeuralSCMWhatIfV92
from whatif.stage65d.aligned_baselines_s65d import (
    ALIGNED_BASELINE_VARIANTS_S65D,
    RES_S65D,
    load_aligned_baseline_s65d,
)
from whatif.stage65d.block_cf_cappo_simple_s65d import (
    OFFICIAL_NATIVE_MAX_STEPS_S65D,
    OFFICIAL_NATIVE_METRIC_SPEC_S65D,
    OfficialEnvS65D,
    select_finite_elites_s65d,
    semantic_hold_action_block_torch,
)


# =============================================================================
# Stage 65d Helper Utilities (P0-05 OGBench Target Restoration, P0-06 Cohort Std, P0-08 Budget Isolation)
# =============================================================================

def restore_env_s65d(env: OfficialEnvS65D, domain: str, restore_spec: dict, ogb_goal_ob_override=None):
    """Exact Stage 65d env restoration wrapping `restore_env_s65` without modifying frozen Stage 65 code.

    Closes P0-05: `restore_env_s65` calls `mujoco.mj_resetData`, which zeroes `mocap_pos` on OGBench CubeEnv
    even though `CubeEnv._compute_successes()` reads `self._data.mocap_pos[self._cube_target_mocap_ids[i]]`.
    Here we restore exact target cube `mocap_pos` & normalized `mocap_quat` from `ogb_goal_ob`, call
    `mujoco.mj_forward`, reset `u._success = False; u._reset_next_step = False`, and assert `< 1e-6` match.
    """
    obs_d = restore_env_s65(env, domain, restore_spec, ogb_goal_ob_override=ogb_goal_ob_override)
    if restore_spec.get('kind') == 'ogbench_official':
        import mujoco
        og = ogb_goal_ob_override if ogb_goal_ob_override is not None else restore_spec.get('ogb_goal_ob', None)
        if og is None:
            raise RuntimeError(f'Missing ogb_goal_ob in restore_spec for {domain}')
        g_v = np.asarray(og, dtype=np.float64)
        u = env._env.unwrapped
        xyz_center = np.array([0.425, 0.0, 0.0], dtype=np.float64)
        expected_pos = []
        for ci in range(int(u._num_cubes)):
            off = 19 + 9 * ci
            tar_pos = g_v[off:off + 3] / 10.0 + xyz_center
            tar_quat = g_v[off + 3:off + 7].copy()
            qn = float(np.linalg.norm(tar_quat))
            tar_quat = (tar_quat / qn) if qn > 1e-8 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            mid = int(u._cube_target_mocap_ids[ci])
            u._data.mocap_pos[mid] = tar_pos
            u._data.mocap_quat[mid] = tar_quat
            expected_pos.append((mid, tar_pos, tar_quat))
        mujoco.mj_forward(u._model, u._data)
        u._cur_goal_ob = g_v.copy()
        env._last_goal = g_v.astype(np.float32).copy()
        u._success = False
        if hasattr(u, '_reset_next_step'):
            u._reset_next_step = False
        # Strict invariant check: BOTH physical mocap_pos & mocap_quat are finite and strictly `< 1e-6`!
        for mid, tar_pos, tar_quat in expected_pos:
            cur_p = u._data.mocap_pos[mid]
            cur_q = u._data.mocap_quat[mid]
            if not (bool(np.all(np.isfinite(cur_p))) and bool(np.all(np.isfinite(cur_q)))):
                raise RuntimeError(f'Non-finite OGBench mocap target on {domain}: pos={cur_p} quat={cur_q}')
            err_p = float(np.max(np.abs(cur_p - tar_pos)))
            err_q = float(np.max(np.abs(cur_q - tar_quat)))
            if not (err_p < 1e-6 and err_q < 1e-6):
                raise RuntimeError(f'OGBench mocap target mismatch on {domain}: pos_err={err_p:.3e} quat_err={err_q:.3e}')
    return obs_d


def _active_pos_dims_s65d(domain: str):
    """Active physical object position coordinates (excludes identically-zero planar `z` on PushT)."""
    return (0, 1) if domain == 'pusht' else (0, 1, 2)


def _compute_cohort_factual_std_s65d(domain: str, full_cohort_evs: list) -> np.ndarray:
    """Exact CF-JEPA App. C p. 53 evaluation-cohort factual outcome coordinate std.

    Computes population std (`unbiased=False`) over ALL events in the pre-fixed evaluation cohort
    `full_cohort_evs` using their factual H=1 outcomes (`ev['obs_b0_h1']`), restricted to active
    physical coordinates (`(x, y)` on 2D PushT, `(x, y, z)` on all 7 3D domains), clamped at `1e-3`.
    """
    if len(full_cohort_evs) < 2:
        raise ValueError(f'Evaluation cohort for {domain} must have >= 2 events (got {len(full_cohort_evs)})')
    oi = _obj_slots(domain)
    dims = list(_active_pos_dims_s65d(domain))
    o_b0 = torch.as_tensor(np.stack([ev['obs_b0_h1'] for ev in full_cohort_evs], axis=0), dtype=torch.float32)
    x_b0, _ = official_obs_to_pure_graph_torch_s59(domain, o_b0)  # (N_cohort, 7, 13)
    pos = x_b0[:, oi, :][:, :, dims].reshape(len(full_cohort_evs), -1)  # (N_cohort, n_obj * n_dims)
    sd = pos.std(dim=0, unbiased=False).clamp_min(1e-3).cpu().numpy().astype(np.float32)
    if not bool(np.all(np.isfinite(sd))):
        raise RuntimeError(f'Non-finite cohort factual std on {domain}: {sd}')
    return sd


def _rms_std_dist_s65d(domain: str, x_cur: np.ndarray, x_goal: np.ndarray, cohort_std_np: np.ndarray) -> float:
    """Exact CF-JEPA standardized RMS coordinate distance over active physical object coordinates."""
    oi = _obj_slots(domain)
    dims = list(_active_pos_dims_s65d(domain))
    p_c = np.asarray(x_cur, dtype=np.float32)[oi][:, dims].reshape(-1)
    p_g = np.asarray(x_goal, dtype=np.float32)[oi][:, dims].reshape(-1)
    sd = np.asarray(cohort_std_np, dtype=np.float32).reshape(-1)
    if p_c.shape != sd.shape or p_g.shape != sd.shape:
        raise ValueError(f'Shape mismatch in _rms_std_dist_s65d({domain}): cur={p_c.shape} goal={p_g.shape} std={sd.shape}')
    diff = (p_c - p_g) / np.maximum(sd, 1e-3)
    return float(np.sqrt(np.mean(diff * diff)))


def _safe_mean_complete_and_all(vals_all: list, complete_flags: list):
    """Strict complete-budget metric isolation (closes P0-08).

    Returns dict with:
      - `complete_only`: mean strictly over episodes with `completed_full_budget == True` (`None` if `n_complete == 0`)
      - `all_end_state`: mean of actual end-state values over all `n_total` episodes
      - `incomplete_as_fail`: conservative mean over all `n_total` episodes counting incomplete episodes as `0.0`
      - `n_complete`, `n_incomplete`, `n_total`
    """
    n_tot = len(vals_all)
    if n_tot == 0 or len(complete_flags) != n_tot:
        raise ValueError(f'Invalid sample arrays for aggregation: len(vals)={n_tot}, len(flags)={len(complete_flags)}')
    comp_vals = [float(v) for v, c in zip(vals_all, complete_flags) if bool(c)]
    all_vals = [float(v) for v in vals_all]
    fail_vals = [(float(v) if bool(c) else 0.0) for v, c in zip(vals_all, complete_flags)]
    n_comp = len(comp_vals)
    return dict(
        complete_only=(float(np.mean(comp_vals)) if n_comp > 0 else None),
        all_end_state=float(np.mean(all_vals)),
        incomplete_as_fail=float(np.mean(fail_vals)),
        n_complete=int(n_comp),
        n_incomplete=int(n_tot - n_comp),
        n_total=int(n_tot),
    )


def _aggregate_retry_cumulative_s65d(cum_all_vals: list, cum_comp_vals: list, cum_all_comp_flags: list):
    """Exact cumulative Retry aggregation separating actual end-state OR from complete-only OR (closes P0-08)."""
    n_tot = len(cum_all_vals)
    if n_tot == 0 or len(cum_comp_vals) != n_tot or len(cum_all_comp_flags) != n_tot:
        raise ValueError(f'Invalid cumulative retry arrays: {n_tot}, {len(cum_comp_vals)}, {len(cum_all_comp_flags)}')
    comp_vals = [float(v) for v, c in zip(cum_comp_vals, cum_all_comp_flags) if bool(c)]
    all_vals = [float(v) for v in cum_all_vals]
    fail_vals = [(float(v) if bool(c) else 0.0) for v, c in zip(cum_comp_vals, cum_all_comp_flags)]
    n_comp = len(comp_vals)
    return dict(
        complete_only=(float(np.mean(comp_vals)) if n_comp > 0 else None),
        all_end_state=float(np.mean(all_vals)),
        incomplete_as_fail=float(np.mean(fail_vals)),
        n_complete=int(n_comp),
        n_incomplete=int(n_tot - n_comp),
        n_total=int(n_tot),
    )


def _mean_non_null(vals: list):
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return None
    m = float(np.mean(clean))
    if not math.isfinite(m):
        raise RuntimeError(f'Non-finite aggregated metric from {clean}')
    return m


def _assert_finite_dict(obj, prefix: str = ''):
    """Recursive finiteness guard over dicts, lists, tuples, numpy arrays, and floats."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_dict(v, f'{prefix}.{k}' if prefix else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_finite_dict(v, f'{prefix}[{i}]')
    elif isinstance(obj, np.ndarray):
        if np.issubdtype(obj.dtype, np.floating) and (not bool(np.all(np.isfinite(obj)))):
            raise RuntimeError(f'Non-finite numpy array detected at {prefix}')
    elif isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise RuntimeError(f'Non-finite metric detected at {prefix}: {obj}')


# =============================================================================
# Unified Planner Adapter (Supports Factual, Eq. 6 Hindsight, Cached Prev-Decision Residual, Prospective)
# =============================================================================

class UnifiedWMPlannerAdapterS65D:
    """Uniform planner adapter supporting frozen `ab_v92_no_inv`, all 5k-aligned Stage 65d baselines, and `semantic_hold_a0`."""

    def __init__(self, model_key: str, device: str = 'cuda:0', use_cudagraph: bool = True):
        self.model_key = str(model_key)
        self.dev = torch.device(device)
        self.is_hold_baseline = (self.model_key == 'semantic_hold_a0')
        self.cf_variant = None
        if self.is_hold_baseline:
            self.raw = None
            self.rd = None
            self.is_whatif = False
            self.is_cf_jepa = False
            self.is_jepa = False
            self.fast = None
            self.ckpt_meta = dict(variant='semantic_hold_a0', note='Semantically valid physical hold reference action A^0(x_t)')
        else:
            if model_key.startswith('cf_jepa_s65d_5k'):
                ckpt_key = 'cf_jepa_s65d_5k'
                if model_key.endswith('_factual'):
                    self.cf_variant = 'factual'
                elif model_key.endswith('_eq6_hindsight'):
                    self.cf_variant = 'eq6_hindsight'
                elif model_key.endswith('_prospective'):
                    self.cf_variant = 'prospective'
                else:
                    self.cf_variant = 'factual'
            else:
                ckpt_key = model_key

            if ckpt_key in ALIGNED_BASELINE_VARIANTS_S65D:
                m, rd, ck = load_aligned_baseline_s65d(ckpt_key, self.dev)
            else:
                m, rd, ck = load_model_s65(ckpt_key, self.dev)
            self.raw = m.eval()
            self.rd = rd.eval() if rd is not None else None
            self.is_whatif = isinstance(self.raw, PureNeuralSCMWhatIfV92)
            self.is_cf_jepa = isinstance(self.raw, PaperAlignedCFJEPAS65)
            self.is_jepa = (not self.is_whatif) and (not self.is_cf_jepa)
            self.fast = FastSparseWhatIfV92(self.raw, use_cudagraph=use_cudagraph).to(self.dev).eval() if self.is_whatif else None
            self.ckpt_meta = dict(
                variant=model_key,
                ckpt_key=ckpt_key,
                cf_inference_variant=self.cf_variant,
                steps=int(ck.get('steps', 5000)),
                best_step=int(ck.get('best_step', 0)),
                accounting=ck.get('accounting', None),
            )
        self._meta_cache = {}

    def _get_static(self, dom: str, obs_d: dict):
        if dom not in self._meta_cache:
            role = torch.as_tensor(obs_d['role'], device=self.dev, dtype=torch.float32)[None]
            parts = torch.as_tensor(obs_d['parts'], device=self.dev, dtype=torch.float32)[None]
            pmask = torch.as_tensor(obs_d['part_mask'], device=self.dev, dtype=torch.float32)[None]
            om = torch.as_tensor(obs_d['obs_mask'], device=self.dev, dtype=torch.float32)[None]
            attr, valid = extract_attr_s57(dict(role=role, parts=parts, part_mask=pmask))
            dom_t = torch.tensor([DOMAIN_TO_ID[dom]], device=self.dev, dtype=torch.long)
            self._meta_cache[dom] = (attr, valid, om, dom_t)
        return self._meta_cache[dom]

    @torch.no_grad()
    def prepare_root(self, dom: str, obs_d: dict):
        attr, valid, om, dom_t = self._get_static(dom, obs_d)
        ctx = dict(
            dom=dom, attr=attr, valid=valid, om=om, dom_t=dom_t,
            x0=torch.as_tensor(obs_d['x'], device=self.dev, dtype=torch.float32)[None],
            p0=torch.as_tensor(obs_d['proprio'], device=self.dev, dtype=torch.float32)[None],
            obs_hist=torch.as_tensor(obs_d['obs_hist'], device=self.dev, dtype=torch.float32)[None],
            act_hist_raw=torch.as_tensor(obs_d['act_hist_raw'], device=self.dev, dtype=torch.float32)[None],
            hist_valid=torch.as_tensor(obs_d['hist_valid'], device=self.dev, dtype=torch.float32)[None],
        )
        if self.is_whatif:
            eh = torch.as_tensor(obs_d['ent_hist'], device=self.dev, dtype=torch.float32)[None]
            ph = torch.as_tensor(obs_d['pro_hist'], device=self.dev, dtype=torch.float32)[None]
            ahn = torch.as_tensor(obs_d['act_hist_node'], device=self.dev, dtype=torch.float32)[None]
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                ctx['cache'] = self.fast.abduct_cached(
                    eh, ph, ahn, attr, valid, dom_t, prev_mem=None, hist_valid=ctx['hist_valid'],
                )
        return ctx

    @torch.no_grad()
    def encode_goal(self, dom: str, obs_d: dict, o_goal_pad: np.ndarray):
        if self.is_hold_baseline:
            return None
        _, _, om, dom_t = self._get_static(dom, obs_d)
        og = torch.as_tensor(o_goal_pad, device=self.dev, dtype=torch.float32)[None]
        if self.is_jepa:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                return self.raw.encode_obs(og[:, None, :], om, dom_t)[:, 0].float()
        if self.is_cf_jepa:
            return self.raw.encode_frozen(og, om, dom_t).float()
        return None

    @torch.no_grad()
    def predict_cf_jepa_factual_one_step_z(self, root_ctx: dict, a_exec_raw: np.ndarray):
        """Exact decision-time factual 1-step latent prediction `z_hat_{t+1}` using full `t_eff` context (P0-07)."""
        if not self.is_cf_jepa:
            return None
        adim = int(OFFICIAL_SPEC_S59[root_ctx['dom']]['act_dim'])
        a_t = torch.as_tensor(a_exec_raw, device=self.dev, dtype=torch.float32)[None, None]  # (1, 1, 5, adim)
        a_pad_np, _ = pad_act_block_s57(a_t.detach().cpu().numpy()[None], adim, flat=False)
        a_pad = torch.from_numpy(a_pad_np).to(self.dev, dtype=torch.float32)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
            out = self.raw.rollout_cf(
                root_ctx['obs_hist'], root_ctx['act_hist_raw'], a_pad,
                root_ctx['om'], root_ctx['dom_t'], hist_valid=root_ctx['hist_valid'],
                mode='factual',
            )
        return out['z_seq'][0, 0, 0].float()

    @torch.no_grad()
    def encode_cf_jepa_obs_z(self, root_ctx: dict, obs_pad: np.ndarray):
        if not self.is_cf_jepa:
            return None
        o_t = torch.as_tensor(obs_pad, device=self.dev, dtype=torch.float32)[None]
        return self.raw.encode_frozen(o_t, root_ctx['om'], root_ctx['dom_t'])[0].float()

    @torch.no_grad()
    def rollout_candidates(
        self,
        root_ctx: dict,
        a_cands_ph: torch.Tensor,
        cf_mode: str = 'factual',
        obs_b0_h1_pad=None,
        a_b0_h1_raw=None,
        custom_u_res_z: torch.Tensor = None,
    ):
        dom = root_ctx['dom']
        p_cnt, h_len = a_cands_ph.shape[:2]
        adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])

        if self.is_whatif:
            a_np = a_cands_ph.detach().cpu().numpy()[None]
            a_node = torch.from_numpy(block_raw_to_pure_graph_node_action(dom, a_np)).to(self.dev, dtype=torch.float32)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                out = self.fast.rollout_from_cache(
                    root_ctx['x0'], root_ctx['p0'], a_node,
                    root_ctx['attr'], root_ctx['valid'], root_ctx['dom_t'],
                    root_ctx['cache'], gate_soft=0.25,
                )
            return dict(pose=out['pose'][0].float(), latent=None)

        if self.is_cf_jepa and cf_mode == 'eq6_hindsight' and obs_b0_h1_pad is not None and a_b0_h1_raw is not None:
            a_b0_h = torch.as_tensor(a_b0_h1_raw, device=self.dev, dtype=torch.float32)[None, None].expand(1, h_len, 5, adim)
            a_comb = torch.cat([a_b0_h, a_cands_ph], dim=0)
            a_pad_np, _ = pad_act_block_s57(a_comb.detach().cpu().numpy()[None], adim, flat=False)
            a_pad = torch.from_numpy(a_pad_np).to(self.dev, dtype=torch.float32)
            ob0 = torch.as_tensor(obs_b0_h1_pad, device=self.dev, dtype=torch.float32)[None]
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                out = self.raw.rollout_cf(
                    root_ctx['obs_hist'], root_ctx['act_hist_raw'], a_pad,
                    root_ctx['om'], root_ctx['dom_t'], hist_valid=root_ctx['hist_valid'],
                    mode='eq6_hindsight', obs_fut_b0_h1=ob0,
                )
            o_cands = out['obs_seq'][0, 1:].float()
            z_cands = out['z_seq'][0, 1:].float()
            x_seq, _ = official_obs_to_pure_graph_torch_s59(dom, o_cands)
            return dict(pose=x_seq, latent=z_cands)

        a_pad_np, _ = pad_act_block_s57(a_cands_ph.detach().cpu().numpy()[None], adim, flat=False)
        a_pad = torch.from_numpy(a_pad_np).to(self.dev, dtype=torch.float32)

        if self.is_cf_jepa and cf_mode == 'cached_residual' and custom_u_res_z is not None:
            # Exact Table 17 previous-decision cached residual carry with FULL decision-time `t_eff` context!
            t_eff = int((root_ctx['hist_valid'] > 0.5).sum(dim=-1).clamp(1, self.raw.history_size).item())
            a_hist_f = flatten_action_block(root_ctx['act_hist_raw'])
            a_seq_f = flatten_action_block(a_pad)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                z_hist = self.raw.encode_frozen(root_ctx['obs_hist'], root_ctx['om'], root_ctx['dom_t'])
                z_ctx = z_hist[:, 3 - t_eff:3][:, None].expand(1, p_cnt, t_eff, self.raw.obs_dim).reshape(p_cnt, t_eff, self.raw.obs_dim)
                a_h_bk = a_hist_f[:, 3 - t_eff:2][:, None].expand(1, p_cnt, t_eff - 1, self.raw.act_block_dim).reshape(p_cnt, t_eff - 1, self.raw.act_block_dim)
                a_seq_bk = a_seq_f.reshape(p_cnt, h_len, self.raw.act_block_dim)
                om_bk = root_ctx['om'].expand(p_cnt, self.raw.obs_dim)
                dom_bk = root_ctx['dom_t'].expand(p_cnt)
                u_bk = custom_u_res_z.to(device=self.dev, dtype=z_hist.dtype)[None, :].expand(p_cnt, self.raw.obs_dim)
                z_outs = []
                a_win_hist = a_h_bk
                for hi in range(h_len):
                    a_cur = a_seq_bk[:, hi:hi + 1]
                    a_win = torch.cat([a_win_hist, a_cur], dim=1) if a_win_hist.size(1) > 0 else a_cur
                    z_nxt = self.raw.predict_next_z(z_ctx, a_win, om_bk, dom_bk)[:, -1]
                    if hi == 0:
                        z_nxt = z_nxt + u_bk
                    z_outs.append(z_nxt)
                    z_ctx = torch.cat([z_ctx, z_nxt[:, None, :]], dim=1)[:, -self.raw.history_size:]
                    a_win_hist = a_win[:, -(self.raw.history_size - 1):] if self.raw.history_size > 1 else a_win[:, :0]
                z_seq = torch.stack(z_outs, dim=1)
                o_seq = self.raw.decode_frozen(z_seq[None], root_ctx['om'], root_ctx['dom_t'])[0]
            x_seq, _ = official_obs_to_pure_graph_torch_s59(dom, o_seq.float())
            return dict(pose=x_seq, latent=z_seq.float())

        if self.is_jepa:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                dec = decode_jepa_rollout_s65(
                    self.raw, self.rd, root_ctx['obs_hist'], root_ctx['act_hist_raw'],
                    a_pad, root_ctx['om'], root_ctx['dom_t'], hist_valid=root_ctx['hist_valid'],
                )
            x_seq, _ = official_obs_to_pure_graph_torch_s59(dom, dec['obs_seq'][0].float())
            return dict(pose=x_seq, latent=dec['h_seq'][0].float())

        if self.is_cf_jepa:
            eff_mode = 'prospective' if cf_mode == 'prospective' else 'factual'
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                out = self.raw.rollout_cf(
                    root_ctx['obs_hist'], root_ctx['act_hist_raw'], a_pad,
                    root_ctx['om'], root_ctx['dom_t'], hist_valid=root_ctx['hist_valid'],
                    mode=eff_mode,
                )
            x_seq, _ = official_obs_to_pure_graph_torch_s59(dom, out['obs_seq'][0].float())
            return dict(pose=x_seq, latent=out['z_seq'][0].float())

        raise RuntimeError(self.model_key)


# =============================================================================
# Protocol 1: Fork-JEPA-Aligned Short-Horizon Subgoal Reaching (Full Budget + Dual Early-Stop / Final-Step + Official Metrics)
# =============================================================================

def _solve_vanilla_upstream_cem_finite_safe_s65d(
    eval_cost_fn,
    init_mean,
    horizon: int,
    block_steps: int,
    adim: int,
    num_samples: int,
    num_elites: int,
    n_iters: int,
    device,
    seed: int,
    clamp_eval: bool = True,
):
    """Exact `stable-worldmodel@21446f1e/planning/solver/cem.py` update loop with ZERO finite sentinels.

    Identical bit-for-bit to `solve_vanilla_upstream_cem_s65` whenever all candidate costs are finite;
    when any candidate cost is NaN/Inf, selects elites strictly within finite indices (`select_finite_elites_s65d`)
    and raises `RuntimeError` if fewer than `num_elites` finite candidates exist.
    """
    act_dim = block_steps * adim
    var = torch.ones((horizon, act_dim), device=device, dtype=torch.float32)
    if init_mean is None:
        mean = torch.zeros((horizon, act_dim), device=device, dtype=torch.float32)
    else:
        im = init_mean.to(device=device, dtype=torch.float32).reshape(-1, act_dim)
        rem = horizon - im.shape[0]
        if rem > 0:
            mean = torch.cat([im, torch.zeros((rem, act_dim), device=device, dtype=torch.float32)], dim=0)
        else:
            mean = im[:horizon].clone()
    gen = torch.Generator(device=device).manual_seed(int(seed))
    for it in range(n_iters):
        cands = torch.randn((num_samples, horizon, act_dim), generator=gen, device=device, dtype=torch.float32)
        cands = cands * var.unsqueeze(0) + mean.unsqueeze(0)
        cands[0] = mean
        cands_eval = cands.clamp(-1.0, 1.0) if clamp_eval else cands
        costs = eval_cost_fn(cands_eval.reshape(num_samples, horizon, block_steps, adim))
        _, topk_inds, n_fin = select_finite_elites_s65d(costs, num_elites, largest=False)
        if n_fin < int(num_elites):
            raise RuntimeError(
                f'P1 vanilla CEM insufficient finite candidate costs at iter={it}: {n_fin}/{costs.numel()} finite (need {num_elites})'
            )
        elites = cands[topk_inds]
        mean = elites.mean(dim=0)
        var = elites.std(dim=0, correction=0)
    return mean.reshape(horizon, block_steps, adim)


def _solve_adapted_cem_finite_safe_s65d(
    eval_cost_fn,
    init_mean: torch.Tensor,
    init_std: torch.Tensor,
    a_sd_prior: torch.Tensor,
    horizon: int,
    block_steps: int,
    adim: int,
    num_samples: int,
    num_elites: int,
    n_iters: int,
    device,
    beta: float = 1.5,
):
    """P1 Adapted CEM update loop using zero-sentinel finite-index elite selection (`select_finite_elites_s65d`)."""
    cur_mean = init_mean.clone()
    cur_std = torch.maximum(init_std, 0.35 * a_sd_prior[None])
    best_c = float('inf')
    best_seq = None
    found_any_finite = False
    for _it in range(n_iters):
        noise = sample_beta_colored_noise(
            1, num_samples, horizon * block_steps, adim, beta=beta, device=device,
        ).reshape(num_samples, horizon, block_steps, adim)
        a_cands = (cur_mean[None] + cur_std[None] * noise).clamp(-1.0, 1.0)
        a_cands[0] = cur_mean.clamp(-1.0, 1.0)
        cost = eval_cost_fn(a_cands)
        el_vals, el_idx, n_fin = select_finite_elites_s65d(cost, num_elites, largest=False)
        if n_fin == 0:
            continue
        top_v = float(el_vals[0].item())
        if (not found_any_finite) or (top_v < best_c):
            best_c = top_v
            best_seq = a_cands[el_idx[0]].clone()
            found_any_finite = True
        elites = a_cands[el_idx]
        tau = max(1e-3, float(el_vals.std(unbiased=False).item()) if int(el_vals.numel()) > 1 else 1e-3)
        w = (-(el_vals - el_vals.min()) / tau).softmax(dim=0)
        n_mu = (w[:, None, None, None] * elites).sum(dim=0)
        n_sd = ((w[:, None, None, None] * (elites - n_mu[None]).pow(2)).sum(dim=0) + 1e-4).sqrt().clamp(0.05, 1.0)
        cur_mean = 0.25 * cur_mean + 0.75 * n_mu
        cur_std = 0.25 * cur_std + 0.75 * n_sd
    if (not found_any_finite) or (best_seq is None):
        raise RuntimeError('P1 adapted CEM failed: all candidates produced non-finite costs')
    return best_seq, cur_std


def eval_protocol1_fork25_aligned_s65d(
    model_key: str,
    domains=None,
    n_episodes: int = 32,
    eval_blocks: int = 10,
    horizon: int = 5,
    num_samples: int = 300,
    num_elites: int = 30,
    jepa_scoring: str = 'native_latent',
    solver_mode: str = 'vanilla_upstream_cem',
    device: str = 'cuda:0',
    save_json: bool = True,
):
    """Fork-JEPA-aligned Protocol 1:
      - PRIMARY solver: `vanilla_upstream_cem` (`stable-worldmodel@21446f1e`, P=300, E=30, H=5, I=30 PushT / I=10 others).
      - Runs FULL 10-block (50 native step) budget stopping ONLY on real simulator `term`/`trunc`, reporting BOTH
        `forkjepa_early_stop_subgoal_success_rate` AND `strict_final_step_subgoal_success_rate` PLUS unmodified
        official `official_final_success_rate`, `official_return_mean`, and `official_native_primary_score`
        with exact physical OGBench target mocap restoration (`restore_env_s65d`)!
    """
    assert solver_mode in ('vanilla_upstream_cem', 'adapted_cem')
    if int(n_episodes) <= 0:
        raise ValueError(f'n_episodes must be positive (got {n_episodes})')
    RES_S65D.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    manifest = torch.load(DATA_S65 / 'manifest_fork25_s65.pt', map_location='cpu', weights_only=False)
    act_stats = get_or_fit_act_stats_s65()
    adapter = UnifiedWMPlannerAdapterS65D(model_key, device=device, use_cudagraph=True)
    p1_cf_mode = 'factual' if adapter.cf_variant == 'factual' else 'prospective'
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)

    per_dom = {}
    for dom in dom_list:
        if dom not in manifest or len(manifest[dom]) < int(n_episodes):
            raise ValueError(
                f'Manifest manifest_fork25_s65.pt has {len(manifest.get(dom, []))} episodes for {dom}, '
                f'fewer than requested n_episodes={n_episodes}'
            )
        t0 = time.monotonic()
        adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])
        n_iters = 30 if dom == 'pusht' else 10
        oi = _obj_slots(dom)
        ei = _ee_slots(dom)
        a_mu_prior = act_stats[dom]['mean'].to(dev, dtype=torch.float32).reshape(BLOCK_STEPS_S59, adim)
        a_sd_prior = act_stats[dom]['std'].to(dev, dtype=torch.float32).reshape(BLOCK_STEPS_S59, adim).clamp(0.25, 1.0)

        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
        early_succ, strict_fin_succ, dist_red, best_red, plan_ms = [], [], [], [], []
        first_reach_blk, first_reach_steps, total_steps_list = [], [], []
        off_ret_list, off_sub_list, off_fin_list, off_fin_frac_list, off_native_prim_list = [], [], [], [], []
        term_reasons = {'env_terminated': 0, 'env_truncated': 0, 'budget_exhausted': 0}
        n_short_blocks = 0
        try:
            eps = manifest[dom][:int(n_episodes)]
            oi_p1 = _obj_slots(dom)
            dims_p1 = list(_active_pos_dims_s65d(dom))
            for ep in eps:
                obs = restore_env_s65d(env, dom, ep['restore_spec'])
                # Strict manifest start-state guard against `ep['obs0']['x']` (catches simulator version drift!)
                if 'obs0' in ep and 'x' in ep['obs0']:
                    st_err = float(np.max(np.abs(
                        np.asarray(obs['x'], dtype=np.float32)[oi_p1][:, dims_p1]
                        - np.asarray(ep['obs0']['x'], dtype=np.float32)[oi_p1][:, dims_p1]
                    )))
                    if not (st_err < 1e-4):
                        raise RuntimeError(
                            f'P1 restored start drift vs manifest ep[obs0] on {dom} ep={ep["ep_id"]}: err={st_err:.3e} '
                            f'(ensure pinned mujoco==3.3.7 + gymnasium-robotics==1.4.2 + dm-control==1.0.34!)'
                        )
                x_goal_np = ep['x_goal']
                x_goal_t = torch.as_tensor(x_goal_np, device=dev, dtype=torch.float32)
                g_lat = adapter.encode_goal(dom, obs, ep['o_goal_pad'])
                _, init_d = _subgoal_reached(dom, obs['x'], x_goal_np)

                mean = a_mu_prior[None].expand(horizon, BLOCK_STEPS_S59, adim).clone()
                std = a_sd_prior[None].expand(horizon, BLOCK_STEPS_S59, adim).clone()

                ever_reached = False
                best_d = init_d
                r_blk = eval_blocks
                r_steps = eval_blocks * BLOCK_STEPS_S59
                steps_used = 0
                ep_off_ret = 0.0
                ep_off_sub = False
                ep_off_fin = False
                ep_off_frac = 0.0
                ep_off_sub_max_r = 0.0
                t_reason = 'budget_exhausted'

                # Execute FULL `eval_blocks=10` (50 native steps) budget, halting ONLY on official `term` / `trunc`!
                for bi in range(eval_blocks):
                    if steps_used >= eval_blocks * BLOCK_STEPS_S59:
                        break
                    tp0 = time.perf_counter()
                    if adapter.is_hold_baseline:
                        a_exec = semantic_hold_action_block_torch(
                            dom, torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)[None],
                        )[0].cpu().numpy().astype(np.float32)
                    else:
                        torch.manual_seed(65200 + ep['ep_id'] * 100 + bi)
                        r_ctx = adapter.prepare_root(dom, obs)
                        if solver_mode == 'vanilla_upstream_cem':
                            def _eval_van(a_cands_ph):
                                out = adapter.rollout_candidates(r_ctx, a_cands_ph, cf_mode=p1_cf_mode)
                                return _score_p1_candidates(adapter, dom, r_ctx, out, g_lat, x_goal_t, oi, ei, jepa_scoring, solver_mode)

                            van_init = (mean[1:] if bi > 0 else None)
                            van_mean = _solve_vanilla_upstream_cem_finite_safe_s65d(
                                _eval_van, van_init, horizon, BLOCK_STEPS_S59, adim,
                                num_samples, num_elites, n_iters, dev,
                                seed=65200 + ep['ep_id'] * 100 + bi, clamp_eval=True,
                            )
                            a_exec = van_mean[0].clamp(-1.0, 1.0).cpu().numpy().astype(np.float32)
                            mean = van_mean.clone()
                        else:
                            def _eval_ad(a_cands):
                                out = adapter.rollout_candidates(r_ctx, a_cands, cf_mode=p1_cf_mode)
                                return _score_p1_candidates(adapter, dom, r_ctx, out, g_lat, x_goal_t, oi, ei, jepa_scoring, solver_mode)

                            best_seq, cur_std = _solve_adapted_cem_finite_safe_s65d(
                                _eval_ad, mean, std, a_sd_prior, horizon, BLOCK_STEPS_S59, adim,
                                num_samples, num_elites, n_iters, dev, beta=1.5,
                            )
                            a_exec = best_seq[0].cpu().numpy().astype(np.float32)
                            mean = torch.cat([best_seq[1:], a_mu_prior[None]], dim=0)
                            std = torch.cat([cur_std[1:], a_sd_prior[None]], dim=0)

                    if dev.type == 'cuda':
                        torch.cuda.synchronize(dev)
                    plan_ms.append((time.perf_counter() - tp0) * 1000.0)

                    obs, rew, term, trunc, info = env.step(a_exec)
                    ex_len = int(info.get('exec_len', BLOCK_STEPS_S59))
                    if ex_len < BLOCK_STEPS_S59:
                        n_short_blocks += 1
                    steps_used += ex_len
                    ep_off_ret += float(rew)
                    ep_off_sub = ep_off_sub or bool(info.get('official_substep_any_success', False))
                    ep_off_fin = bool(info.get('official_success', False))
                    ep_off_frac = float(info.get('official_frac_success', float(ep_off_fin)))
                    ep_off_sub_max_r = max(ep_off_sub_max_r, float(info.get('official_substep_max_reward', ep_off_frac)))

                    ok_now, cur_d = _subgoal_reached(dom, obs['x'], x_goal_np)
                    best_d = min(best_d, cur_d)
                    if ok_now and (not ever_reached):
                        ever_reached = True
                        r_blk = bi + 1
                        r_steps = steps_used
                    if term or trunc:
                        t_reason = 'env_terminated' if term else 'env_truncated'
                        break

                term_reasons[t_reason] += 1
                ok_fin, fin_d = _subgoal_reached(dom, obs['x'], x_goal_np)
                early_succ.append(float(ever_reached))
                strict_fin_succ.append(float(ok_fin))
                dist_red.append(float((init_d - fin_d) / max(1e-6, init_d) * 100.0))
                best_red.append(float((init_d - best_d) / max(1e-6, init_d) * 100.0))
                first_reach_blk.append(float(r_blk))
                first_reach_steps.append(float(r_steps))
                total_steps_list.append(float(steps_used))
                off_ret_list.append(float(ep_off_ret))
                off_sub_list.append(float(ep_off_sub))
                off_fin_list.append(float(ep_off_fin))
                off_fin_frac_list.append(float(ep_off_frac))
                if dom == 'pusht':
                    off_native_prim_list.append(float(ep_off_sub_max_r))
                elif dom.startswith('cw_'):
                    off_native_prim_list.append(float(ep_off_frac))
                else:
                    off_native_prim_list.append(float(ep_off_fin))
        finally:
            env.close()

        per_dom[dom] = dict(
            n_episodes=len(early_succ),
            trajectory_source=TRAJ_SOURCE_S65[dom],
            official_native_max_steps=int(OFFICIAL_NATIVE_MAX_STEPS_S65D[dom]),
            official_native_primary_metric=OFFICIAL_NATIVE_METRIC_SPEC_S65D[dom]['primary_metric'],
            solver_mode=('semantic_hold_a0' if adapter.is_hold_baseline else solver_mode),
            cf_inference_mode=(p1_cf_mode if adapter.is_cf_jepa else None),
            num_iters=(0 if adapter.is_hold_baseline else n_iters),
            forkjepa_early_stop_subgoal_success_rate=float(np.mean(early_succ)),
            strict_final_step_subgoal_success_rate=float(np.mean(strict_fin_succ)),
            mean_final_dist_reduction_pct=float(np.mean(dist_red)),
            mean_best_dist_reduction_pct=float(np.mean(best_red)),
            mean_blocks_to_first_reach=float(np.mean(first_reach_blk)),
            mean_native_steps_to_first_reach=float(np.mean(first_reach_steps)),
            mean_total_native_steps_executed=float(np.mean(total_steps_list)),
            n_short_blocks_lt5=int(n_short_blocks),
            termination_reasons=term_reasons,
            official_final_success_rate=float(np.mean(off_fin_list)),
            official_return_mean=float(np.mean(off_ret_list)),
            official_final_frac_mean=float(np.mean(off_fin_frac_list)),
            official_native_primary_score=float(np.mean(off_native_prim_list)),
            official_substep_any_success_rate=float(np.mean(off_sub_list)),
            plan_ms_per_block=float(np.mean(plan_ms)),
            wall_sec=float(time.monotonic() - t0),
        )
        _assert_finite_dict(per_dom[dom], f'p1.{dom}')
        r = per_dom[dom]
        print(
            f'  [P1-ALIGNED-S65D {solver_mode[:7]} {model_key:30s}] {dom:15s}: '
            f'EarlyStop={r["forkjepa_early_stop_subgoal_success_rate"]*100:5.1f}% '
            f'StrictFin={r["strict_final_step_subgoal_success_rate"]*100:5.1f}% '
            f'OffFin={r["official_final_success_rate"]*100:4.1f}% OffRet={r["official_return_mean"]:+6.2f} '
            f'({r["plan_ms_per_block"]:5.1f}ms/blk)',
            flush=True,
        )

    summary = dict(
        protocol='Protocol1_ForkJEPA_Aligned_25stepSubgoal_50stepFullBudget_DualEarlyAndFinal_S65D',
        model=model_key,
        model_meta=adapter.ckpt_meta,
        solver_mode=('semantic_hold_a0' if adapter.is_hold_baseline else solver_mode),
        jepa_scoring=jepa_scoring,
        controller_budget=dict(
            eval_blocks=int(eval_blocks),
            max_native_steps=int(eval_blocks * BLOCK_STEPS_S59),
            cem_horizon_blocks=int(horizon),
            cem_num_samples=int(num_samples),
            cem_num_elites=int(num_elites),
            cem_iters_pusht=30,
            cem_iters_other=10,
            cem_replan_freq_blocks=1,
            episodes_per_domain=int(n_episodes),
        ),
        protocol_alignment_notes=dict(
            paper_reference='Fork-JEPA (arXiv:2611.28350v1, Sec. 4.1, App. B.3, App. E.1/E.5) + stable-worldmodel@21446f1e/planning/solver/cem.py',
            early_stopping_rule=(
                'Fork-JEPA App. E.1 defines a terminal distance criterion and App. E.5 illustrates trajectories with '
                'varying termination lengths, while visual tasks inherit LeWM/stable-worldmodel-v1 budgets without '
                'printing an explicit visual early-stopping theorem. To ensure complete transparency, every episode runs '
                'the full 10-block (50-step) budget (halting only on real simulator term/trunc) and reports BOTH '
                'forkjepa_early_stop_subgoal_success_rate AND strict_final_step_subgoal_success_rate, plus unmodified '
                'official simulator official_final_success_rate, official_return_mean, and official_native_primary_score.'
            ),
            adaptation_disclosures=(
                'Local adaptations relative to Fork-JEPA App. B.3: (1) default 32 starts/domain (vs 50 shared dev '
                'episodes across 3 seeds in App. B.3), with PushT 32 starts sampled from 5 disjoint source trajectories; '
                '(2) cross-domain physical subgoal tolerances for 8 manipulation benchmarks; (3) cem_alignment_s65.json '
                'verified 0.0 update-equation parity on act_dim=4 with clamp_eval=False, whereas online 8-domain execution '
                'uses clamp_eval=True and per-block deterministic seeding; (4) OGBench physical target mocap poses are '
                'explicitly restored from ogb_goal_ob via restore_env_s65d (closing P0-05); full 160-start live replay '
                'audit (results/stage65d/ogbench_restore_replay_audit_s65d.json) under pinned mujoco==3.3.7 + '
                'gymnasium-robotics==1.4.2 + dm-control==1.0.34 confirms max_mocap_pos/quat_err=0.0 across all starts '
                'and exact 0.0 start-state parity vs manifest obs0 (31/32 ogbench_single complete 25 steps while ep_id=4 '
                'terminates at step 4 on official goal reach; 32/32 ogbench_double complete 25 steps).'
            ),
            goal_source='25-step-ahead future subgoal states (5 action blocks x 5 native steps) from strictly disjoint Stage 65 test/eval episodes (manifest_fork25_s65.pt).',
            official_metric_semantics=OFFICIAL_NATIVE_METRIC_SPEC_S65D,
        ),
        n_domains=len(per_dom),
        mean_forkjepa_early_stop_subgoal_success=float(np.mean([v['forkjepa_early_stop_subgoal_success_rate'] for v in per_dom.values()])),
        mean_strict_final_step_subgoal_success=float(np.mean([v['strict_final_step_subgoal_success_rate'] for v in per_dom.values()])),
        mean_best_dist_reduction_pct=float(np.mean([v['mean_best_dist_reduction_pct'] for v in per_dom.values()])),
        mean_final_dist_reduction_pct=float(np.mean([v['mean_final_dist_reduction_pct'] for v in per_dom.values()])),
        mean_official_final_success=float(np.mean([v['official_final_success_rate'] for v in per_dom.values()])),
        mean_official_return=float(np.mean([v['official_return_mean'] for v in per_dom.values()])),
        mean_official_native_primary_score_note='Heterogeneous per-domain native metric (binary Fetch/OGB, PushT substep max reward, CW final frac)',
        mean_official_native_primary_score=float(np.mean([v['official_native_primary_score'] for v in per_dom.values()])),
        mean_plan_ms_per_block=float(np.mean([v['plan_ms_per_block'] for v in per_dom.values()])),
    )
    _assert_finite_dict(summary, 'p1.summary')
    out = dict(summary=summary, per_domain=per_dom)
    if save_json:
        tag = model_key if (jepa_scoring == 'native_latent' or adapter.is_hold_baseline) else f'{model_key}_{jepa_scoring}'
        tag = f'{tag}_{solver_mode}'
        out_p = RES_S65D / f'protocol1_aligned_{tag}.json'
        dump_strict_json(out_p, out)
        print(
            f'[SAVED-P1-ALIGNED-S65D] {out_p} | EarlyStop={summary["mean_forkjepa_early_stop_subgoal_success"]*100:.2f}% '
            f'StrictFin={summary["mean_strict_final_step_subgoal_success"]*100:.2f}% '
            f'OffFin={summary["mean_official_final_success"]*100:.2f}% OffRet={summary["mean_official_return"]:+.2f}',
            flush=True,
        )
    return out


# =============================================================================
# Protocol 2: CF-JEPA-Aligned One-Shot, Same-Event Retry (Table 16), & 3-Step Replanning (Table 17)
# =============================================================================

def _cf_jepa_cem_search_aligned_s65d(
    adapter: UnifiedWMPlannerAdapterS65D,
    dom: str,
    root_ctx: dict,
    x_goal_t: torch.Tensor,
    obj_std_t: torch.Tensor,
    h_len: int,
    seed: int,
    cf_mode: str = 'factual',
    obs_b0_h1_pad=None,
    a_b0_h1_raw=None,
    custom_u_res_z: torch.Tensor = None,
    num_samples: int = 256,
    num_elites: int = 32,
    num_rounds: int = 4,
    std_floor: float = 0.01,  # Exact CF-JEPA App. C p. 52 `std >= 0.01`!
):
    dev = adapter.dev
    adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])
    oi = _obj_slots(dom)
    dims = list(_active_pos_dims_s65d(dom))
    g_pos = x_goal_t[oi][:, dims].reshape(-1)
    rng_g = torch.Generator(device=dev).manual_seed(int(seed))

    best_cost = float('inf')
    best_a = None
    found_any_finite = False
    mu, sd = None, None
    for rnd in range(num_rounds):
        if rnd == 0 or (mu is None) or (sd is None):
            a_cands = torch.empty((num_samples, h_len, BLOCK_STEPS_S59, adim), device=dev).uniform_(-1.0, 1.0, generator=rng_g)
        else:
            eps = torch.randn((num_samples, h_len, BLOCK_STEPS_S59, adim), device=dev, generator=rng_g)
            a_cands = (mu[None] + sd[None] * eps).clamp(-1.0, 1.0)

        out = adapter.rollout_candidates(
            root_ctx, a_cands, cf_mode=cf_mode,
            obs_b0_h1_pad=obs_b0_h1_pad, a_b0_h1_raw=a_b0_h1_raw,
            custom_u_res_z=custom_u_res_z,
        )
        p_end = out['pose'][:, -1, oi][:, :, dims].reshape(num_samples, -1)
        cost = ((p_end - g_pos[None, :]) / obj_std_t[None, :]).pow(2).mean(dim=-1)
        el_v, el_i, n_fin = select_finite_elites_s65d(cost, num_elites, largest=False)
        if n_fin == 0:
            continue
        top_v = float(el_v[0].item())
        if (not found_any_finite) or (top_v < best_cost):
            best_cost = top_v
            best_a = a_cands[el_i[0]].clone()
            found_any_finite = True
        elites = a_cands[el_i]
        mu = elites.mean(dim=0)
        sd = elites.std(dim=0, unbiased=False).clamp_min(float(std_floor))
    if (not found_any_finite) or (best_a is None):
        raise RuntimeError(f'P2 CEM search failed: all candidates produced non-finite costs on {dom} seed={seed}')
    return best_a


def eval_protocol2_cf_rewind_aligned_s65d(
    model_key: str,
    domains=None,
    n_events: int = 48,
    device: str = 'cuda:0',
    save_json: bool = True,
):
    """Exact CF-JEPA (`arXiv:2611.24778v1` App. C & Tables 16-17) aligned evaluation:
      - NO early stopping on success; strictly final-step `RMS standardized dist < 0.2`.
      - Evaluation-cohort factual outcome std computed over the pre-fixed evaluation cohort (`P0-06`).
      - Exact CEM `P=256, E=32, I=4, std>=0.01` with fail-closed non-finite candidate guard.
      - Explicit 3-mode CF-JEPA inference matrix (`P0-07`):
          * `factual`: zero residual everywhere (Table 16 Att 1-3 & Table 17 Step 0-2).
          * `eq6_hindsight`: Table 16 Att 1 = pure factual, Att 2-3 = Eq. 6 residual from immediately preceding
            complete 5-step independent attempt (preserved even when step 5 triggers term/trunc); Table 17 Step 0 =
            pure factual, Steps 1-2 = exact cached decision-time residual `u_prev = (z_obs - z_hat_prev) * obs_mask`.
          * `prospective` (extension arm): Att 1 / Step 0 = history-transition residual, Table 17 Steps 1-2 =
            exact cached decision-time residual.
      - Strict complete-budget isolation (`P0-08`): never mixes prematurely terminated/short trajectories into
        strict complete-budget primary metrics (`*_complete_only`), while also reporting `*_all_end_state` and
        `*_incomplete_as_fail` with exact `n_complete / n_total` counts (including separate cumulative OR!).
    """
    if int(n_events) <= 0:
        raise ValueError(f'n_events must be positive (got {n_events})')
    RES_S65D.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    manifest = torch.load(DATA_S65 / 'manifest_cf_rewind_s65.pt', map_location='cpu', weights_only=False)
    adapter = UnifiedWMPlannerAdapterS65D(model_key, device=device, use_cudagraph=True)
    cf_var = adapter.cf_variant  # None (non-CF-JEPA) or in {'factual', 'eq6_hindsight', 'prospective'}
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)

    per_dom = {}
    for dom in dom_list:
        full_cohort = manifest.get(dom, [])
        if len(full_cohort) < int(n_events):
            raise ValueError(
                f'Manifest manifest_cf_rewind_s65.pt has {len(full_cohort)} events for {dom}, '
                f'fewer than requested n_events={n_events}'
            )
        t0 = time.monotonic()
        # Exact CF-JEPA App. C p. 53: coordinate std over factual outcomes of the pre-fixed evaluation cohort!
        cohort_std_np = _compute_cohort_factual_std_s65d(dom, full_cohort)
        cohort_std_t = torch.as_tensor(cohort_std_np, device=dev, dtype=torch.float32)

        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)

        init_rms_lt02_list = []
        oneshot_std, oneshot_phys, oneshot_rms, oneshot_ret, oneshot_comp = [], [], [], [], []
        # PRIMARY Table 16: PER-ATTEMPT independent success rates + completion flags + prev-residual availability!
        retry_per_att_std = [[], [], []]
        retry_per_att_phys = [[], [], []]
        retry_per_att_rms = [[], [], []]
        retry_per_att_comp = [[], [], []]
        retry_per_att_missing_prev_res = [0, 0, 0]
        retry_cum_std_all = [[], [], []]
        retry_cum_std_comp = [[], [], []]
        retry_cum_comp = [[], [], []]
        # PRIMARY Table 17: H=1 3-step consecutive replanning toward x_goal_h1 (NO early stop, final step only!)
        rp3_t17_std, rp3_t17_phys, rp3_t17_rms, rp3_t17_ret, rp3_t17_steps, rp3_t17_comp = [], [], [], [], [], []
        # SECONDARY continuity: h_rem=3,2,1 toward x_goal_h3
        rp3_h3_std, rp3_h3_phys, rp3_h3_rms, rp3_h3_ret, rp3_h3_steps, rp3_h3_comp = [], [], [], [], [], []

        oi_dom = _obj_slots(dom)
        dims_dom = list(_active_pos_dims_s65d(dom))
        try:
            evs = full_cohort[:int(n_events)]
            for ev in evs:
                x_g1_np, x_g3_np = ev['x_goal_h1'], ev['x_goal_h3']
                x_g1_t = torch.as_tensor(x_g1_np, device=dev, dtype=torch.float32)
                x_g3_t = torch.as_tensor(x_g3_np, device=dev, dtype=torch.float32)

                # ---- 2a. One-Shot (H=1 toward x_goal_h1, final step only, 1 full block = 5 native steps) ----
                obs0 = restore_env_s65d(env, dom, ev['restore_spec'])
                init_obj_ref = np.asarray(obs0['x'], dtype=np.float32)[oi_dom][:, dims_dom].copy()
                # Strict manifest start-state guard against `ev['obs0']['x']` (catches simulator version drift!)
                if 'obs0' in ev and 'x' in ev['obs0']:
                    man_ref = np.asarray(ev['obs0']['x'], dtype=np.float32)[oi_dom][:, dims_dom]
                    man_err = float(np.max(np.abs(init_obj_ref - man_ref)))
                    if not (man_err < 1e-4):
                        raise RuntimeError(
                            f'P2 restored start drift vs manifest ev[obs0] on {dom} ev={ev["event_id"]}: err={man_err:.3e} '
                            f'(ensure pinned mujoco==3.3.7 + gymnasium-robotics==1.4.2 + dm-control==1.0.34!)'
                        )
                init_rms_h1 = _rms_std_dist_s65d(dom, obs0['x'], x_g1_np, cohort_std_np)
                init_rms_lt02_list.append(float(init_rms_h1 < 0.2))

                if adapter.is_hold_baseline:
                    a1_exec = semantic_hold_action_block_torch(
                        dom, torch.as_tensor(obs0['x'], device=dev, dtype=torch.float32)[None],
                    )[0].cpu().numpy().astype(np.float32)
                else:
                    r_ctx = adapter.prepare_root(dom, obs0)
                    mode_1s = (cf_var if adapter.is_cf_jepa else 'factual')
                    a_hat1 = _cf_jepa_cem_search_aligned_s65d(
                        adapter, dom, r_ctx, x_g1_t, cohort_std_t, h_len=1,
                        seed=65300 + ev['event_id'] * 13,
                        cf_mode=mode_1s,
                        obs_b0_h1_pad=(ev['obs_b0_h1'] if mode_1s == 'eq6_hindsight' else None),
                        a_b0_h1_raw=(ev['a_b0_h1'] if mode_1s == 'eq6_hindsight' else None),
                    )
                    a1_exec = a_hat1[0].cpu().numpy().astype(np.float32)
                o_exec1, rew1, _, _, inf1 = env.step(a1_exec)
                comp_1s = (int(inf1.get('exec_len', 5)) == BLOCK_STEPS_S59)
                rms1 = _rms_std_dist_s65d(dom, o_exec1['x'], x_g1_np, cohort_std_np)
                ph1, _ = _subgoal_reached(dom, o_exec1['x'], x_g1_np)
                oneshot_std.append(float(rms1 < 0.2))
                oneshot_phys.append(float(ph1))
                oneshot_rms.append(float(rms1))
                oneshot_ret.append(float(rew1))
                oneshot_comp.append(bool(comp_1s))

                # ---- 2b. Same-Event Rewind Retry (EXACT CF-JEPA Table 16: att1=PURE FACTUAL; att2-3=prev-attempt Eq.6!) ----
                prev_obs_pad, prev_act_raw = None, None
                cum_std_ok_all = False
                cum_std_ok_comp = False
                cum_all_comp = True
                for att in range(3):
                    obs_r = restore_env_s65d(env, dom, ev['restore_spec'])
                    # CF-JEPA App. C p. 53 rewind check: scoring coords strictly match event start!
                    rew_err = float(np.max(np.abs(np.asarray(obs_r['x'], dtype=np.float32)[oi_dom][:, dims_dom] - init_obj_ref)))
                    if not (rew_err < 1e-6):
                        raise RuntimeError(f'P2 Table 16 rewind coordinate mismatch on {dom} ev={ev["event_id"]} att={att}: err={rew_err:.3e}')
                    use_hs_now = False
                    missing_prev_res = False
                    if adapter.is_hold_baseline:
                        a_att_exec = semantic_hold_action_block_torch(
                            dom, torch.as_tensor(obs_r['x'], device=dev, dtype=torch.float32)[None],
                        )[0].cpu().numpy().astype(np.float32)
                    else:
                        r_ctx_r = adapter.prepare_root(dom, obs_r)
                        if not adapter.is_cf_jepa:
                            mode_att = 'factual'
                        elif cf_var == 'factual':
                            mode_att = 'factual'
                        elif cf_var == 'eq6_hindsight':
                            # EXACT CF-JEPA Table 16: Attempt 1 uses PURE FACTUAL (zero residual);
                            # Attempts 2-3 use Eq. 6 residual from the immediately preceding complete independent attempt!
                            if att >= 1:
                                if prev_obs_pad is not None and prev_act_raw is not None:
                                    use_hs_now = True
                                    mode_att = 'eq6_hindsight'
                                else:
                                    missing_prev_res = True
                                    retry_per_att_missing_prev_res[att] += 1
                                    mode_att = 'factual'
                            else:
                                mode_att = 'factual'
                        else:  # 'prospective'
                            mode_att = 'prospective'
                        a_att = _cf_jepa_cem_search_aligned_s65d(
                            adapter, dom, r_ctx_r, x_g1_t, cohort_std_t, h_len=1,
                            seed=65400 + ev['event_id'] * 31 + att * 97,
                            cf_mode=mode_att,
                            obs_b0_h1_pad=(prev_obs_pad if use_hs_now else None),
                            a_b0_h1_raw=(prev_act_raw if use_hs_now else None),
                        )
                        a_att_exec = a_att[0].cpu().numpy().astype(np.float32)
                    o_att, _, tm_a, tr_a, inf_a = env.step(a_att_exec)
                    ex_a = int(inf_a.get('exec_len', 5))
                    comp_a = (ex_a == BLOCK_STEPS_S59)
                    # For eq6_hindsight att >= 1, also require valid prev-attempt residual so factual fallbacks NEVER mix into complete_only!
                    comp_a_eff = bool(comp_a and (not missing_prev_res))
                    rms_a = _rms_std_dist_s65d(dom, o_att['x'], x_g1_np, cohort_std_np)
                    ph_a, _ = _subgoal_reached(dom, o_att['x'], x_g1_np)
                    ok_a = bool(rms_a < 0.2)
                    cum_std_ok_all = cum_std_ok_all or ok_a
                    cum_std_ok_comp = cum_std_ok_comp or (ok_a and comp_a_eff)
                    cum_all_comp = cum_all_comp and comp_a_eff
                    retry_per_att_std[att].append(float(ok_a))
                    retry_per_att_phys[att].append(float(ph_a))
                    retry_per_att_rms[att].append(float(rms_a))
                    retry_per_att_comp[att].append(bool(comp_a_eff))
                    retry_cum_std_all[att].append(float(cum_std_ok_all))
                    retry_cum_std_comp[att].append(float(cum_std_ok_comp))
                    retry_cum_comp[att].append(bool(cum_all_comp))
                    # FIXED P0-07: Independent rewind preserves residual whenever the attempt executed all 5 native steps,
                    # even if the 5th native substep triggered `term` or `trunc`!
                    if comp_a:
                        prev_obs_pad = o_att['obs_pad']
                        prev_act_raw = a_att_exec
                    else:
                        prev_obs_pad, prev_act_raw = None, None

                # ---- 2c-PRIMARY. Exact CF-JEPA Table 17: 3-Step Consecutive H=1 Replanning toward x_goal_h1 ----
                # Step 0 = pure factual (for factual & eq6_hindsight; history residual for prospective extension);
                # Steps 1-2 = EXACT cached prev-decision residual for eq6_hindsight/prospective, zero residual for factual!
                obs_t17 = restore_env_s65d(env, dom, ev['restore_spec'])
                rew_err_t17 = float(np.max(np.abs(np.asarray(obs_t17['x'], dtype=np.float32)[oi_dom][:, dims_dom] - init_obj_ref)))
                if not (rew_err_t17 < 1e-6):
                    raise RuntimeError(f'P2 Table 17 rewind coordinate mismatch on {dom} ev={ev["event_id"]}: err={rew_err_t17:.3e}')
                t17_steps, t17_blocks, t17_ret = 0, 0, 0.0
                cached_u_res = None
                for st_i in range(3):
                    if adapter.is_hold_baseline:
                        a_t17_exec = semantic_hold_action_block_torch(
                            dom, torch.as_tensor(obs_t17['x'], device=dev, dtype=torch.float32)[None],
                        )[0].cpu().numpy().astype(np.float32)
                        r_ctx_t17 = None
                        z_hat_prev = None
                    else:
                        r_ctx_t17 = adapter.prepare_root(dom, obs_t17)
                        if not adapter.is_cf_jepa or cf_var == 'factual':
                            mode_t17, u_use = 'factual', None
                        elif cf_var == 'eq6_hindsight':
                            if st_i >= 1 and cached_u_res is not None:
                                mode_t17, u_use = 'cached_residual', cached_u_res
                            else:
                                mode_t17, u_use = 'factual', None
                        else:  # 'prospective'
                            if st_i >= 1 and cached_u_res is not None:
                                mode_t17, u_use = 'cached_residual', cached_u_res
                            else:
                                mode_t17, u_use = 'prospective', None
                        a_t17 = _cf_jepa_cem_search_aligned_s65d(
                            adapter, dom, r_ctx_t17, x_g1_t, cohort_std_t, h_len=1,
                            seed=65500 + ev['event_id'] * 43 + st_i * 7,
                            cf_mode=mode_t17, custom_u_res_z=u_use,
                        )
                        a_t17_exec = a_t17[0].cpu().numpy().astype(np.float32)
                        z_hat_prev = adapter.predict_cf_jepa_factual_one_step_z(r_ctx_t17, a_t17_exec) if adapter.is_cf_jepa else None

                    obs_t17, rew_t17, tm_r, tr_r, inf_r = env.step(a_t17_exec)
                    ex_r = int(inf_r.get('exec_len', 5))
                    t17_steps += ex_r
                    t17_blocks += 1
                    t17_ret += float(rew_t17)
                    if adapter.is_cf_jepa and (not tm_r) and (not tr_r) and (ex_r == BLOCK_STEPS_S59) and (z_hat_prev is not None):
                        z_obs_now = adapter.encode_cf_jepa_obs_z(r_ctx_t17, obs_t17['obs_pad'])
                        cached_u_res = (z_obs_now - z_hat_prev) * r_ctx_t17['om'][0].float()
                    else:
                        cached_u_res = None
                    if tm_r or tr_r:
                        break
                comp_t17 = (t17_blocks == 3 and t17_steps == 3 * BLOCK_STEPS_S59)
                rms_t17 = _rms_std_dist_s65d(dom, obs_t17['x'], x_g1_np, cohort_std_np)
                ph_t17, _ = _subgoal_reached(dom, obs_t17['x'], x_g1_np)
                rp3_t17_std.append(float(rms_t17 < 0.2))
                rp3_t17_phys.append(float(ph_t17))
                rp3_t17_rms.append(float(rms_t17))
                rp3_t17_ret.append(float(t17_ret))
                rp3_t17_steps.append(float(t17_steps))
                rp3_t17_comp.append(bool(comp_t17))

                # ---- 2c-SECONDARY. Decreasing-horizon (h_rem=3,2,1) replanning toward x_goal_h3 (Stage 65 continuity) ----
                obs_h3 = restore_env_s65d(env, dom, ev['restore_spec'])
                rew_err_h3 = float(np.max(np.abs(np.asarray(obs_h3['x'], dtype=np.float32)[oi_dom][:, dims_dom] - init_obj_ref)))
                if not (rew_err_h3 < 1e-6):
                    raise RuntimeError(f'P2 H3 rewind coordinate mismatch on {dom} ev={ev["event_id"]}: err={rew_err_h3:.3e}')
                h3_steps, h3_blocks, h3_ret = 0, 0, 0.0
                cached_u_h3 = None
                for st_i in range(3):
                    h_rem = 3 - st_i
                    if adapter.is_hold_baseline:
                        a_h3_exec = semantic_hold_action_block_torch(
                            dom, torch.as_tensor(obs_h3['x'], device=dev, dtype=torch.float32)[None],
                        )[0].cpu().numpy().astype(np.float32)
                        r_ctx_h3 = None
                        z_hat_h3 = None
                    else:
                        r_ctx_h3 = adapter.prepare_root(dom, obs_h3)
                        if not adapter.is_cf_jepa or cf_var == 'factual':
                            mode_h3, u_h3 = 'factual', None
                        elif cf_var == 'eq6_hindsight':
                            if st_i >= 1 and cached_u_h3 is not None:
                                mode_h3, u_h3 = 'cached_residual', cached_u_h3
                            else:
                                mode_h3, u_h3 = 'factual', None
                        else:
                            if st_i >= 1 and cached_u_h3 is not None:
                                mode_h3, u_h3 = 'cached_residual', cached_u_h3
                            else:
                                mode_h3, u_h3 = 'prospective', None
                        a_h3 = _cf_jepa_cem_search_aligned_s65d(
                            adapter, dom, r_ctx_h3, x_g3_t, cohort_std_t, h_len=h_rem,
                            seed=65600 + ev['event_id'] * 47 + st_i * 11,
                            cf_mode=mode_h3, custom_u_res_z=u_h3,
                        )
                        a_h3_exec = a_h3[0].cpu().numpy().astype(np.float32)
                        z_hat_h3 = adapter.predict_cf_jepa_factual_one_step_z(r_ctx_h3, a_h3_exec) if adapter.is_cf_jepa else None

                    obs_h3, rew_h3, tm_r, tr_r, inf_r = env.step(a_h3_exec)
                    ex_r = int(inf_r.get('exec_len', 5))
                    h3_steps += ex_r
                    h3_blocks += 1
                    h3_ret += float(rew_h3)
                    if adapter.is_cf_jepa and (not tm_r) and (not tr_r) and (ex_r == BLOCK_STEPS_S59) and (z_hat_h3 is not None):
                        z_obs_h3 = adapter.encode_cf_jepa_obs_z(r_ctx_h3, obs_h3['obs_pad'])
                        cached_u_h3 = (z_obs_h3 - z_hat_h3) * r_ctx_h3['om'][0].float()
                    else:
                        cached_u_h3 = None
                    if tm_r or tr_r:
                        break
                comp_h3 = (h3_blocks == 3 and h3_steps == 3 * BLOCK_STEPS_S59)
                rms_h3 = _rms_std_dist_s65d(dom, obs_h3['x'], x_g3_np, cohort_std_np)
                ph_h3, _ = _subgoal_reached(dom, obs_h3['x'], x_g3_np)
                rp3_h3_std.append(float(rms_h3 < 0.2))
                rp3_h3_phys.append(float(ph_h3))
                rp3_h3_rms.append(float(rms_h3))
                rp3_h3_ret.append(float(h3_ret))
                rp3_h3_steps.append(float(h3_steps))
                rp3_h3_comp.append(bool(comp_h3))
        finally:
            env.close()

        # Strict complete-budget isolated aggregations (P0-08)
        os_agg = _safe_mean_complete_and_all(oneshot_std, oneshot_comp)
        os_phys_agg = _safe_mean_complete_and_all(oneshot_phys, oneshot_comp)
        os_rms_agg = _safe_mean_complete_and_all(oneshot_rms, oneshot_comp)
        rt_agg = [_safe_mean_complete_and_all(retry_per_att_std[k], retry_per_att_comp[k]) for k in range(3)]
        rt_phys_agg = [_safe_mean_complete_and_all(retry_per_att_phys[k], retry_per_att_comp[k]) for k in range(3)]
        rt_rms_agg = [_safe_mean_complete_and_all(retry_per_att_rms[k], retry_per_att_comp[k]) for k in range(3)]
        rt_cum_agg = _aggregate_retry_cumulative_s65d(retry_cum_std_all[2], retry_cum_std_comp[2], retry_cum_comp[2])
        t17_agg = _safe_mean_complete_and_all(rp3_t17_std, rp3_t17_comp)
        t17_phys_agg = _safe_mean_complete_and_all(rp3_t17_phys, rp3_t17_comp)
        t17_rms_agg = _safe_mean_complete_and_all(rp3_t17_rms, rp3_t17_comp)
        h3_agg = _safe_mean_complete_and_all(rp3_h3_std, rp3_h3_comp)
        h3_phys_agg = _safe_mean_complete_and_all(rp3_h3_phys, rp3_h3_comp)
        h3_rms_agg = _safe_mean_complete_and_all(rp3_h3_rms, rp3_h3_comp)

        per_dom[dom] = dict(
            n_events=len(oneshot_std),
            cohort_size_for_std=len(full_cohort),
            active_coord_dims=list(_active_pos_dims_s65d(dom)),
            cohort_obj_pos_std=[float(v) for v in cohort_std_np.tolist()],
            initial_rms_lt_02_rate=float(np.mean(init_rms_lt02_list)),
            # 2a One-Shot (PRIMARY = complete_only, plus all_end_state & incomplete_as_fail!)
            oneshot_std02_complete_only=os_agg['complete_only'],
            oneshot_std02_success_rate=os_agg['complete_only'],
            oneshot_std02_all_end_state=os_agg['all_end_state'],
            oneshot_std02_incomplete_as_fail=os_agg['incomplete_as_fail'],
            oneshot_n_complete=os_agg['n_complete'],
            oneshot_n_incomplete=os_agg['n_incomplete'],
            oneshot_phys_success_rate=os_phys_agg['complete_only'],
            oneshot_mean_rms_std=os_rms_agg['complete_only'],
            oneshot_official_return_mean=float(np.mean(oneshot_ret)),
            # 2b PRIMARY Table 16: per-attempt rates (exact CF-JEPA definition, complete_only primary + full contract!)
            retry_per_attempt_1_std02_complete_only=rt_agg[0]['complete_only'],
            retry_per_attempt_2_std02_complete_only=rt_agg[1]['complete_only'],
            retry_per_attempt_3_std02_complete_only=rt_agg[2]['complete_only'],
            retry_per_attempt_1_std02=rt_agg[0]['complete_only'],
            retry_per_attempt_2_std02=rt_agg[1]['complete_only'],
            retry_per_attempt_3_std02=rt_agg[2]['complete_only'],
            retry_per_attempt_1_std02_all_end_state=rt_agg[0]['all_end_state'],
            retry_per_attempt_2_std02_all_end_state=rt_agg[1]['all_end_state'],
            retry_per_attempt_3_std02_all_end_state=rt_agg[2]['all_end_state'],
            retry_per_attempt_1_std02_incomplete_as_fail=rt_agg[0]['incomplete_as_fail'],
            retry_per_attempt_2_std02_incomplete_as_fail=rt_agg[1]['incomplete_as_fail'],
            retry_per_attempt_3_std02_incomplete_as_fail=rt_agg[2]['incomplete_as_fail'],
            retry_per_attempt_n_complete=[rt_agg[k]['n_complete'] for k in range(3)],
            retry_per_attempt_n_incomplete=[rt_agg[k]['n_incomplete'] for k in range(3)],
            retry_per_attempt_n_missing_prev_res=[int(x) for x in retry_per_att_missing_prev_res],
            retry_per_attempt_1_phys=rt_phys_agg[0]['complete_only'],
            retry_per_attempt_2_phys=rt_phys_agg[1]['complete_only'],
            retry_per_attempt_3_phys=rt_phys_agg[2]['complete_only'],
            retry_per_attempt_3_mean_rms=rt_rms_agg[2]['complete_only'],
            # SECONDARY continuity: cumulative any-of-3 (separate actual end-state OR vs complete-only OR!)
            retry_any_of_3_std02_complete_only=rt_cum_agg['complete_only'],
            retry_any_of_3_std02=rt_cum_agg['complete_only'],
            retry_any_of_3_std02_all_end_state=rt_cum_agg['all_end_state'],
            retry_any_of_3_std02_incomplete_as_fail=rt_cum_agg['incomplete_as_fail'],
            retry_any_of_3_n_complete=rt_cum_agg['n_complete'],
            retry_any_of_3_n_incomplete=rt_cum_agg['n_incomplete'],
            # 2c PRIMARY Table 17: H=1 3-step consecutive replanning toward x_goal_h1 (STRICT 3-block completion primary!)
            replan3_h1goal_table17_std02_complete_only=t17_agg['complete_only'],
            replan3_h1goal_table17_std02=t17_agg['complete_only'],
            replan3_h1goal_table17_std02_all_end_state=t17_agg['all_end_state'],
            replan3_h1goal_table17_std02_incomplete_as_fail=t17_agg['incomplete_as_fail'],
            replan3_h1goal_table17_n_complete=t17_agg['n_complete'],
            replan3_h1goal_table17_n_incomplete=t17_agg['n_incomplete'],
            replan3_h1goal_table17_phys=t17_phys_agg['complete_only'],
            replan3_h1goal_table17_mean_rms=t17_rms_agg['complete_only'],
            replan3_h1goal_table17_official_return_mean=float(np.mean(rp3_t17_ret)),
            replan3_h1goal_table17_mean_steps=float(np.mean(rp3_t17_steps)),
            # 2c SECONDARY continuity: h_rem=3,2,1 toward x_goal_h3
            replan3_h3goal_std02_complete_only=h3_agg['complete_only'],
            replan3_h3goal_std02=h3_agg['complete_only'],
            replan3_h3goal_std02_all_end_state=h3_agg['all_end_state'],
            replan3_h3goal_std02_incomplete_as_fail=h3_agg['incomplete_as_fail'],
            replan3_h3goal_n_complete=h3_agg['n_complete'],
            replan3_h3goal_n_incomplete=h3_agg['n_incomplete'],
            replan3_h3goal_phys=h3_phys_agg['complete_only'],
            replan3_h3goal_mean_rms=h3_rms_agg['complete_only'],
            replan3_h3goal_official_return_mean=float(np.mean(rp3_h3_ret)),
            replan3_h3goal_mean_steps=float(np.mean(rp3_h3_steps)),
            wall_sec=float(time.monotonic() - t0),
        )
        _assert_finite_dict(per_dom[dom], f'p2.{dom}')
        r = per_dom[dom]
        def _fmtp(x):
            return '  N/A' if x is None else f'{x*100:5.1f}%'
        print(
            f'  [P2-ALIGNED-S65D {model_key:30s}] {dom:15s}: '
            f'1Shot={_fmtp(r["oneshot_std02_success_rate"])}({r["oneshot_n_complete"]}/{r["n_events"]}) '
            f'T16={_fmtp(r["retry_per_attempt_1_std02"])}/{_fmtp(r["retry_per_attempt_2_std02"])}/{_fmtp(r["retry_per_attempt_3_std02"])} '
            f'T17={_fmtp(r["replan3_h1goal_table17_std02"])}({r["replan3_h1goal_table17_n_complete"]}/{r["n_events"]}) '
            f'Init<0.2={r["initial_rms_lt_02_rate"]*100:4.1f}%',
            flush=True,
        )

    summary = dict(
        protocol='Protocol2_CFJEPA_Aligned_NoEarlyStop_CohortStd_ExactResidual_CompleteIsolated_S65D',
        model=model_key,
        model_meta=adapter.ckpt_meta,
        controller_budget=dict(
            events_per_domain=int(n_events),
            cem_num_samples=256,
            cem_num_elites=32,
            cem_num_rounds=4,
            cem_std_floor=0.01,
            early_stopping_on_success=False,
        ),
        protocol_alignment_notes=dict(
            paper_reference='CF-JEPA (arXiv:2611.24778v1, Sec. 4.4, App. C pp. 51-53, Table 16 & Table 17 p. 55)',
            early_stopping_rule='NO early stopping on success; strictly final-step RMS standardized coord distance < 0.2.',
            cohort_std_rule=(
                f'Exact CF-JEPA App. C p. 53: coordinate population std computed over ALL events in the pre-fixed '
                f'evaluation cohort (sizes per domain: {[v["cohort_size_for_std"] for v in per_dom.values()]}, '
                f'48/domain in manifest_cf_rewind_s65.pt) using factual H1 outcomes, restricted to active physical coords '
                f'(2D (x,y) on PushT to exclude constant-zero z; 3D (x,y,z) on all 7 3D domains), clamped at 1e-3, '
                f'shared identically across CEM search and scoring for all arms.'
            ),
            table16_retry=(
                'Reports per-attempt independent success rates (att1, att2, att3) as primary (*_complete_only) and '
                'cumulative any_of_3 as secondary (with separate *_all_end_state and *_incomplete_as_fail). '
                'Exact 3-mode CF-JEPA inference: factual uses zero residual on all 3 attempts; eq6_hindsight uses pure '
                'factual (zero residual) on Attempt 1 and Eq. 6 residual from the immediately preceding complete 5-step '
                'independent attempt on Attempts 2-3 (preserved even if step 5 triggers term/trunc; attempts missing a '
                'prior complete residual are excluded from eq6_hindsight complete_only); prospective extension uses '
                'history-transition residual.'
            ),
            table17_replan3=(
                'Reports exact H=1 3-step consecutive replanning toward x_goal_h1 as primary (Step 0 = pure factual for '
                'factual & eq6_hindsight, history residual for prospective extension; Steps 1-2 = exact cached '
                'decision-time factual prediction residual u_prev = (z_obs - z_hat_prev) * obs_mask for '
                'eq6_hindsight/prospective, zero residual for factual); h_rem=3,2,1 toward x_goal_h3 as secondary.'
            ),
            complete_budget_isolation=(
                'Primary metrics (*_complete_only / *_std02) restrict the denominator strictly to trajectories that '
                'completed the full prescribed step budget (5 native steps for 1-shot/retry; 3 full blocks = 15 native '
                'steps for Table 17/H3). Actual end-state over all events (*_all_end_state) and conservative '
                'incomplete-as-fail rates (*_incomplete_as_fail) are reported alongside exact n_complete / n_total counts.'
            ),
            goal_source_and_statistical_disclosure=(
                'CF-JEPA evaluates both undisturbed and synthetically disturbed (eps_t = sigma * tanh(g_t)) conditions '
                'over 300 events x 3 predictor seeds with paired bootstrap CIs and uniform random target commands. '
                'Our 8 official robotics/physics benchmarks are deterministic simulators using 48 events/domain from '
                'manifest_cf_rewind_s65.pt where counterfactual goals are selected for higher factual-vs-alternative '
                'divergence (collect_eval_manifests_s65.py). Both initial_rms_lt_02_rate (at t=0 before action, using '
                'exact cohort std) and semantic_hold_a0 rollouts are reported transparently. Under exact restored '
                'OGBench official mocap termination (results/stage65d/ogbench_restore_replay_audit_s65d.json), 46/48 '
                'ogbench_single and 48/48 ogbench_double factual rollouts complete full 5 steps while 2/48 ogbench_single '
                'events terminate early on official goal reach.'
            ),
        ),
        n_domains=len(per_dom),
        mean_initial_rms_lt_02_rate=float(np.mean([v['initial_rms_lt_02_rate'] for v in per_dom.values()])),
        mean_oneshot_std02=_mean_non_null([v['oneshot_std02_complete_only'] for v in per_dom.values()]),
        mean_oneshot_std02_all_end_state=float(np.mean([v['oneshot_std02_all_end_state'] for v in per_dom.values()])),
        mean_oneshot_std02_incomplete_as_fail=float(np.mean([v['oneshot_std02_incomplete_as_fail'] for v in per_dom.values()])),
        mean_oneshot_phys=_mean_non_null([v['oneshot_phys_success_rate'] for v in per_dom.values()]),
        mean_retry_per_attempt_1_std02=_mean_non_null([v['retry_per_attempt_1_std02_complete_only'] for v in per_dom.values()]),
        mean_retry_per_attempt_2_std02=_mean_non_null([v['retry_per_attempt_2_std02_complete_only'] for v in per_dom.values()]),
        mean_retry_per_attempt_3_std02=_mean_non_null([v['retry_per_attempt_3_std02_complete_only'] for v in per_dom.values()]),
        mean_retry_per_attempt_1_all_end_state=float(np.mean([v['retry_per_attempt_1_std02_all_end_state'] for v in per_dom.values()])),
        mean_retry_per_attempt_2_all_end_state=float(np.mean([v['retry_per_attempt_2_std02_all_end_state'] for v in per_dom.values()])),
        mean_retry_per_attempt_3_all_end_state=float(np.mean([v['retry_per_attempt_3_std02_all_end_state'] for v in per_dom.values()])),
        mean_retry_per_attempt_1_incomplete_as_fail=float(np.mean([v['retry_per_attempt_1_std02_incomplete_as_fail'] for v in per_dom.values()])),
        mean_retry_per_attempt_2_incomplete_as_fail=float(np.mean([v['retry_per_attempt_2_std02_incomplete_as_fail'] for v in per_dom.values()])),
        mean_retry_per_attempt_3_incomplete_as_fail=float(np.mean([v['retry_per_attempt_3_std02_incomplete_as_fail'] for v in per_dom.values()])),
        mean_retry_any_of_3_std02=_mean_non_null([v['retry_any_of_3_std02_complete_only'] for v in per_dom.values()]),
        mean_retry_any_of_3_all_end_state=float(np.mean([v['retry_any_of_3_std02_all_end_state'] for v in per_dom.values()])),
        mean_retry_any_of_3_incomplete_as_fail=float(np.mean([v['retry_any_of_3_std02_incomplete_as_fail'] for v in per_dom.values()])),
        mean_replan3_h1goal_table17_std02=_mean_non_null([v['replan3_h1goal_table17_std02_complete_only'] for v in per_dom.values()]),
        mean_replan3_h1goal_table17_all_end_state=float(np.mean([v['replan3_h1goal_table17_std02_all_end_state'] for v in per_dom.values()])),
        mean_replan3_h1goal_table17_incomplete_as_fail=float(np.mean([v['replan3_h1goal_table17_std02_incomplete_as_fail'] for v in per_dom.values()])),
        mean_replan3_h1goal_table17_phys=_mean_non_null([v['replan3_h1goal_table17_phys'] for v in per_dom.values()]),
        mean_replan3_h3goal_std02=_mean_non_null([v['replan3_h3goal_std02_complete_only'] for v in per_dom.values()]),
        mean_replan3_h3goal_all_end_state=float(np.mean([v['replan3_h3goal_std02_all_end_state'] for v in per_dom.values()])),
        mean_replan3_h3goal_incomplete_as_fail=float(np.mean([v['replan3_h3goal_std02_incomplete_as_fail'] for v in per_dom.values()])),
        mean_replan3_h3goal_phys=_mean_non_null([v['replan3_h3goal_phys'] for v in per_dom.values()]),
        total_complete_table17=int(sum(v['replan3_h1goal_table17_n_complete'] for v in per_dom.values())),
        total_events_table17=int(sum(v['n_events'] for v in per_dom.values())),
    )
    _assert_finite_dict(summary, 'p2.summary')
    out = dict(summary=summary, per_domain=per_dom)
    if save_json:
        out_p = RES_S65D / f'protocol2_aligned_{model_key}.json'
        dump_strict_json(out_p, out)
        def _f(x):
            return 'N/A' if x is None else f'{x*100:.2f}%'
        print(
            f'[SAVED-P2-ALIGNED-S65D] {out_p} | 1Shot={_f(summary["mean_oneshot_std02"])} '
            f'T16={_f(summary["mean_retry_per_attempt_1_std02"])}/{_f(summary["mean_retry_per_attempt_2_std02"])}/{_f(summary["mean_retry_per_attempt_3_std02"])} '
            f'T17={_f(summary["mean_replan3_h1goal_table17_std02"])} ({summary["total_complete_table17"]}/{summary["total_events_table17"]} comp)',
            flush=True,
        )
    return out


def verify_control_eval_aligned_s65d(device: str = 'cuda:0'):
    """Comprehensive verification of Stage 65d P1/P2 alignment including unit tests for P0-05, P0-06, P0-07, P0-08."""
    # 1. Unit test P0-08: strict complete-budget isolation + exact Retry cumulative counterexample!
    agg_u = _safe_mean_complete_and_all([1.0, 0.0, 1.0], [True, True, False])
    assert abs(agg_u['complete_only'] - 0.5) < 1e-12, f'P0-08 complete_only failed: {agg_u}'
    assert abs(agg_u['all_end_state'] - (2.0 / 3.0)) < 1e-12, f'P0-08 all_end_state failed: {agg_u}'
    assert abs(agg_u['incomplete_as_fail'] - (1.0 / 3.0)) < 1e-12, f'P0-08 incomplete_as_fail failed: {agg_u}'
    assert agg_u['n_complete'] == 2 and agg_u['n_incomplete'] == 1
    agg_z = _safe_mean_complete_and_all([1.0, 0.0], [False, False])
    assert agg_z['complete_only'] is None and agg_z['incomplete_as_fail'] == 0.0
    # Exact Codex counterexample: att1=(ok=1, comp=False), att2=(ok=0, comp=True), att3=(ok=0, comp=True)
    # => cum_std_ok_all=1.0, cum_std_ok_comp=0.0, cum_all_comp=False => all_end_state=1.0, complete_only=None, fail=0.0!
    rc_ce = _aggregate_retry_cumulative_s65d([1.0], [0.0], [False])
    assert rc_ce['all_end_state'] == 1.0 and rc_ce['complete_only'] is None and rc_ce['incomplete_as_fail'] == 0.0
    assert rc_ce['n_complete'] == 0 and rc_ce['n_incomplete'] == 1
    # Verify recursive list finiteness guard rejects NaN inside nested list!
    nan_caught = False
    try:
        _assert_finite_dict(dict(a=[1.0, float('nan')]), 'test')
    except RuntimeError:
        nan_caught = True
    assert nan_caught, 'Recursive finiteness guard failed to reject NaN in nested list!'
    print('[VERIFY-P0-08] Complete-budget isolation + Retry cumulative counterexample + recursive finiteness: PASS', flush=True)

    # 1b. Path-level exception tests across ALL 3 CEM paths here (P1 Vanilla, P1 Adapted, P2 CF-JEPA) x ALL 3 modes:
    #     (all-NaN, mixed NaN/+Inf/-Inf + extreme 2e18 verifying illegal indices NEVER enter elites/best, scarce finite)!
    dev_t = torch.device(device)
    # Shared selector sanity check
    c_ce = torch.full((300,), 2e18, device=dev_t)
    c_ce[0], c_ce[1], c_ce[2] = float('nan'), float('inf'), float('-inf')
    ev_ce, ei_ce, nf_ce = select_finite_elites_s65d(c_ce, 30, largest=False)
    assert nf_ce == 297 and int(ei_ce.numel()) == 30 and bool(torch.isfinite(ev_ce).all().item())
    assert not any(int(x) in (0, 1, 2) for x in ei_ce.tolist())

    # ---- Path (a): P1 Vanilla CEM (`_solve_vanilla_upstream_cem_finite_safe_s65d`) ----
    # (a1) Finite parity == 0.0 vs frozen Stage 65 reference
    def _eval_van_fin(a_cands):
        return a_cands.reshape(a_cands.size(0), -1).pow(2).sum(dim=-1)
    m_ref = solve_vanilla_upstream_cem_s65(_eval_van_fin, None, 2, 5, 4, 32, 8, 3, dev_t, seed=99, clamp_eval=True)
    m_new = _solve_vanilla_upstream_cem_finite_safe_s65d(_eval_van_fin, None, 2, 5, 4, 32, 8, 3, dev_t, seed=99, clamp_eval=True)
    assert float((m_ref - m_new).abs().max().item()) == 0.0, 'P1 vanilla CEM parity broken on finite costs!'

    # (a2) All-NaN -> MUST raise RuntimeError
    van_all_nan_raised = False
    try:
        _solve_vanilla_upstream_cem_finite_safe_s65d(
            lambda a: torch.full((a.size(0),), float('nan'), device=a.device),
            None, 2, 5, 4, 32, 8, 2, dev_t, seed=99, clamp_eval=True,
        )
    except RuntimeError:
        van_all_nan_raised = True
    assert van_all_nan_raised, 'P1 vanilla CEM failed to raise RuntimeError on all-NaN!'

    # (a3) Mixed NaN/+Inf/-Inf (for a[:,0,0,0] < 0.4) + extreme finite 2e18 (for a >= 0.4):
    # Under old 1e18 sentinel, NaN candidates (a < 0.4) fill ALL elites -> mean[0,0,0] < 0.4!
    # Under finite-index selector, EVERY elite has a >= 0.4 -> mean[0,0,0] >= 0.4!
    def _eval_van_mix(a_cands):
        ac = a_cands[:, 0, 0, 0]
        c = torch.full((a_cands.size(0),), 2e18, device=a_cands.device)
        bad_idx = torch.nonzero(ac < 0.4, as_tuple=False).squeeze(-1)
        assert int((ac >= 0.4).sum().item()) >= 8 and int(bad_idx.numel()) >= 3
        for ki, bi_i in enumerate(bad_idx.tolist()):
            c[bi_i] = (float('nan'), float('inf'), float('-inf'))[ki % 3]
        return c
    m_van_mix = _solve_vanilla_upstream_cem_finite_safe_s65d(
        _eval_van_mix, torch.full((2, 5, 4), 0.7, device=dev_t), 2, 5, 4, 64, 8, 1, dev_t, seed=99, clamp_eval=False,
    )
    assert bool(torch.isfinite(m_van_mix).all().item()) and float(m_van_mix[0, 0, 0].item()) >= 0.4, (
        f'P1 vanilla CEM leaked non-finite candidate into elites: mean[0,0,0]={m_van_mix[0,0,0].item()}'
    )

    # (a4) Scarce finite (n_fin=1 < num_elites=8) -> MUST raise RuntimeError
    van_scarce_raised = False
    try:
        def _eval_van_scarce(a_cands):
            c = torch.full((a_cands.size(0),), float('nan'), device=a_cands.device)
            c[3] = 1.0
            return c
        _solve_vanilla_upstream_cem_finite_safe_s65d(_eval_van_scarce, None, 2, 5, 4, 32, 8, 2, dev_t, seed=99, clamp_eval=True)
    except RuntimeError:
        van_scarce_raised = True
    assert van_scarce_raised, 'P1 vanilla CEM failed to raise RuntimeError when n_fin < num_elites!'

    # ---- Path (b): P1 Adapted CEM (`_solve_adapted_cem_finite_safe_s65d`) ----
    ad_mu0 = torch.full((2, 5, 4), 0.2, device=dev_t)
    ad_sd0 = torch.full((2, 5, 4), 0.5, device=dev_t)
    ad_sdp = torch.full((5, 4), 0.5, device=dev_t)
    # (b1) All-NaN -> MUST raise RuntimeError
    ad_all_nan_raised = False
    try:
        _solve_adapted_cem_finite_safe_s65d(
            lambda a: torch.full((a.size(0),), float('nan'), device=a.device),
            ad_mu0, ad_sd0, ad_sdp, 2, 5, 4, 32, 8, 2, dev_t,
        )
    except RuntimeError:
        ad_all_nan_raised = True
    assert ad_all_nan_raised, 'P1 adapted CEM failed to raise RuntimeError on all-NaN!'

    # (b2) Mixed NaN/+Inf/-Inf (a < 0.3) + extreme finite 2e18 (a >= 0.3) -> best_seq[0,0,0] >= 0.3!
    torch.manual_seed(101)
    def _eval_ad_mix(a_cands):
        ac = a_cands[:, 0, 0, 0]
        c = torch.full((a_cands.size(0),), 2e18, device=a_cands.device)
        bad_idx = torch.nonzero(ac < 0.3, as_tuple=False).squeeze(-1)
        assert int((ac >= 0.3).sum().item()) >= 8 and int(bad_idx.numel()) >= 3
        for ki, bi_i in enumerate(bad_idx.tolist()):
            c[bi_i] = (float('nan'), float('inf'), float('-inf'))[ki % 3]
        return c
    bs_ad_mix, _ = _solve_adapted_cem_finite_safe_s65d(_eval_ad_mix, ad_mu0, ad_sd0, ad_sdp, 2, 5, 4, 64, 8, 1, dev_t)
    assert bool(torch.isfinite(bs_ad_mix).all().item()) and float(bs_ad_mix[0, 0, 0].item()) >= 0.3, (
        f'P1 adapted CEM leaked non-finite candidate: best[0,0,0]={bs_ad_mix[0,0,0].item()}'
    )

    # (b3) Scarce finite (only top-2 by a[:,0,0,0] are finite 2e18, rest NaN; n_fin=2 < num_elites=8)
    torch.manual_seed(102)
    ad_sc_thr = {}
    def _eval_ad_scarce(a_cands):
        ac = a_cands[:, 0, 0, 0]
        _, top2 = torch.topk(ac, k=2, largest=True)
        ad_sc_thr['cands'] = [a_cands[i].detach().clone() for i in top2.tolist()]
        c = torch.full((a_cands.size(0),), float('nan'), device=a_cands.device)
        c[top2] = 2e18
        return c
    bs_ad_sc, _ = _solve_adapted_cem_finite_safe_s65d(_eval_ad_scarce, ad_mu0, ad_sd0, ad_sdp, 2, 5, 4, 32, 8, 1, dev_t)
    assert bool(torch.isfinite(bs_ad_sc).all().item()) and any(
        float((bs_ad_sc - c).abs().max().item()) == 0.0 for c in ad_sc_thr['cands']
    ), 'P1 adapted CEM scarce-finite returned sequence is NOT one of the 2 finite candidates!'

    # ---- Path (c): P2 CF-JEPA CEM (`_cf_jepa_cem_search_aligned_s65d`) ----
    # (c1) All-NaN -> MUST raise RuntimeError
    class _AllNanAdapter:
        dev = dev_t
        def rollout_candidates(self, root_ctx, a_cands, **kw):
            p, h = a_cands.shape[:2]
            return dict(pose=torch.full((p, h, 7, 15), float('nan'), device=self.dev))
    cem_nan_raised = False
    try:
        _cf_jepa_cem_search_aligned_s65d(
            _AllNanAdapter(), 'fetch_push', {},
            torch.zeros((7, 15), device=dev_t), torch.ones((3,), device=dev_t),
            h_len=1, seed=1, num_samples=16, num_elites=4, num_rounds=2,
        )
    except RuntimeError:
        cem_nan_raised = True
    assert cem_nan_raised, 'P2 CEM failed to raise RuntimeError on all-NaN candidates!'

    # (c2) Mixed NaN/+Inf/-Inf (a[:,0,0,0] < 0.3) + extreme finite cost 2.25e18 (a >= 0.3) -> best_a[0,0,0] >= 0.3!
    class _MixExtremeAdapter:
        dev = dev_t
        def rollout_candidates(self, root_ctx, a_cands, **kw):
            p, h = a_cands.shape[:2]
            ac = a_cands[:, 0, 0, 0]
            pose = torch.full((p, h, 7, 15), 1.5e9, device=self.dev)
            bad_idx = torch.nonzero(ac < 0.3, as_tuple=False).squeeze(-1)
            assert int((ac >= 0.3).sum().item()) >= 8 and int(bad_idx.numel()) >= 3
            for ki, bi_i in enumerate(bad_idx.tolist()):
                pose[bi_i] = (float('nan'), float('inf'), float('-inf'))[ki % 3]
            return dict(pose=pose)
    a_mix_p2 = _cf_jepa_cem_search_aligned_s65d(
        _MixExtremeAdapter(), 'fetch_push', {},
        torch.zeros((7, 15), device=dev_t), torch.ones((3,), device=dev_t),
        h_len=1, seed=7, num_samples=64, num_elites=8, num_rounds=1,
    )
    assert bool(torch.isfinite(a_mix_p2).all().item()) and float(a_mix_p2[0, 0, 0].item()) >= 0.3, (
        f'P2 CEM leaked non-finite candidate into best/elites: best_a[0,0,0]={a_mix_p2[0,0,0].item()}'
    )

    # (c3) Scarce finite (only top-2 by a[:,0,0,0] have finite pose 1.5e9 -> cost 2.25e18; rest NaN; n_fin=2 < num_elites=8)
    p2_sc_thr = {}
    class _ScarceExtremeAdapter:
        dev = dev_t
        def rollout_candidates(self, root_ctx, a_cands, **kw):
            p, h = a_cands.shape[:2]
            ac = a_cands[:, 0, 0, 0]
            _, top2 = torch.topk(ac, k=2, largest=True)
            p2_sc_thr['cands'] = [a_cands[i].detach().clone() for i in top2.tolist()]
            pose = torch.full((p, h, 7, 15), float('nan'), device=self.dev)
            pose[top2] = 1.5e9
            return dict(pose=pose)
    a_sc_p2 = _cf_jepa_cem_search_aligned_s65d(
        _ScarceExtremeAdapter(), 'fetch_push', {},
        torch.zeros((7, 15), device=dev_t), torch.ones((3,), device=dev_t),
        h_len=1, seed=8, num_samples=32, num_elites=8, num_rounds=1,
    )
    assert bool(torch.isfinite(a_sc_p2).all().item()) and any(
        float((a_sc_p2 - c).abs().max().item()) == 0.0 for c in p2_sc_thr['cands']
    ), 'P2 CF-JEPA CEM scarce-finite returned sequence is NOT one of the 2 finite candidates!'
    print(
        '[VERIFY-NEW-P0] ALL path-level exception tests (P1 Vanilla + P1 Adapted + P2 CF-JEPA x {all-NaN, mixed NaN/Inf+2e18, scarce finite}): PASS',
        flush=True,
    )

    # 2. Unit test P0-06: evaluation-cohort factual outcome std across all 8 domains
    m_p2 = torch.load(DATA_S65 / 'manifest_cf_rewind_s65.pt', map_location='cpu', weights_only=False)
    for dom in OFFICIAL_DOMAINS_S54:
        sd = _compute_cohort_factual_std_s65d(dom, m_p2[dom])
        exp_dim = len(_obj_slots(dom)) * len(_active_pos_dims_s65d(dom))
        assert sd.shape == (exp_dim,), f'P0-06 dim mismatch on {dom}: {sd.shape} vs {exp_dim}'
        assert float(sd.min()) > 0.05, f'P0-06 degenerate std on {dom}: {sd}'
    print('[VERIFY-P0-06] Evaluation-cohort factual std across all 8 domains (2D PushT + 3D others): PASS', flush=True)

    # 3. Unit test P0-05: OGBench physical target mocap restoration on both single & double
    m_p1 = torch.load(DATA_S65 / 'manifest_fork25_s65.pt', map_location='cpu', weights_only=False)
    for dom in ('ogbench_single', 'ogbench_double'):
        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
        try:
            obs_r = restore_env_s65d(env, dom, m_p1[dom][0]['restore_spec'])
            u = env._env.unwrapped
            g_v = np.asarray(m_p1[dom][0]['restore_spec']['ogb_goal_ob'], dtype=np.float64)
            for ci in range(u._num_cubes):
                off = 19 + 9 * ci
                tar_pos = g_v[off:off + 3] / 10.0 + np.array([0.425, 0.0, 0.0])
                err = float(np.max(np.abs(u._data.mocap_pos[u._cube_target_mocap_ids[ci]] - tar_pos)))
                assert err < 1e-6, f'P0-05 mocap mismatch on {dom} cube{ci}: {err}'
            assert not bool(u._success), f'P0-05 _success not reset on {dom}'
            assert obs_r['x'].shape == (7, 15) or (obs_r['x'].ndim == 2 and obs_r['x'].shape[0] == 7 and obs_r['x'].shape[1] >= 9)
        finally:
            env.close()
    print('[VERIFY-P0-05] OGBench physical target mocap restoration (single + double, err < 1e-6): PASS', flush=True)

    # 4. Unit test P0-07: CF-JEPA Table 16 Attempt 1 exact factual parity & cached_residual zero parity (if ckpt present)
    cf_ckpt = RES_S65D / 'wm_s65d_cf_jepa_s65d_5k.pt'
    if cf_ckpt.exists():
        r_fac = eval_protocol2_cf_rewind_aligned_s65d(
            'cf_jepa_s65d_5k_factual', domains=['fetch_push'], n_events=2, device=device, save_json=False,
        )
        r_hs = eval_protocol2_cf_rewind_aligned_s65d(
            'cf_jepa_s65d_5k_eq6_hindsight', domains=['fetch_push'], n_events=2, device=device, save_json=False,
        )
        a1_fac = r_fac['per_domain']['fetch_push']['retry_per_attempt_1_std02']
        a1_hs = r_hs['per_domain']['fetch_push']['retry_per_attempt_1_std02']
        assert a1_fac == a1_hs, f'P0-07 Table 16 att1 mismatch between factual ({a1_fac}) and eq6_hindsight ({a1_hs})'
        # Verify cached_residual with zero u_res equals factual rollout identically!
        ad_cf = UnifiedWMPlannerAdapterS65D('cf_jepa_s65d_5k_eq6_hindsight', device=device)
        env_fp = OfficialEnvS65D('fetch_push', frameskip=BLOCK_STEPS_S59)
        try:
            obs_fp = restore_env_s65d(env_fp, 'fetch_push', m_p2['fetch_push'][0]['restore_spec'])
            rc_fp = ad_cf.prepare_root('fetch_push', obs_fp)
            a_test = torch.zeros((4, 1, 5, 4), device=ad_cf.dev)
            o_fac = ad_cf.rollout_candidates(rc_fp, a_test, cf_mode='factual')['pose']
            o_zcr = ad_cf.rollout_candidates(
                rc_fp, a_test, cf_mode='cached_residual',
                custom_u_res_z=torch.zeros(ad_cf.raw.obs_dim, device=ad_cf.dev),
            )['pose']
            z_err = float((o_fac - o_zcr).abs().max().item())
            assert z_err < 1e-5, f'P0-07 cached_residual zero-u parity failed: {z_err}'
        finally:
            env_fp.close()
        print(f'[VERIFY-P0-07] CF-JEPA Table 16 att1 factual parity & cached_residual zero-u err={z_err:.2e}: PASS', flush=True)
    else:
        print('[VERIFY-P0-07] CF-JEPA 5k ckpt not yet on disk; skipping live CF-JEPA parity check', flush=True)

    # 5. End-to-end P1 & P2 smoke across fetch_push, ogbench_single, pusht
    r1_h = eval_protocol1_fork25_aligned_s65d(
        'semantic_hold_a0', domains=['fetch_push', 'ogbench_single', 'pusht'], n_episodes=2,
        solver_mode='vanilla_upstream_cem', device=device, save_json=False,
    )
    r1_m = eval_protocol1_fork25_aligned_s65d(
        'ab_v92_no_inv', domains=['fetch_push', 'ogbench_single'], n_episodes=1,
        num_samples=32, num_elites=8, solver_mode='vanilla_upstream_cem', device=device, save_json=False,
    )
    r2_h = eval_protocol2_cf_rewind_aligned_s65d(
        'semantic_hold_a0', domains=['fetch_push', 'ogbench_single', 'pusht'], n_events=2,
        device=device, save_json=False,
    )
    r2_m = eval_protocol2_cf_rewind_aligned_s65d(
        'ab_v92_no_inv', domains=['fetch_push', 'ogbench_single'], n_events=1,
        device=device, save_json=False,
    )
    print(
        '[VERIFY-CTRL-ALIGNED-S65D] PASS:',
        dict(
            p1_hold_early=r1_h['summary']['mean_forkjepa_early_stop_subgoal_success'],
            p1_m_early=r1_m['summary']['mean_forkjepa_early_stop_subgoal_success'],
            p2_hold_1shot=r2_h['summary']['mean_oneshot_std02'],
            p2_m_t17=r2_m['summary']['mean_replan3_h1goal_table17_std02'],
        ),
        flush=True,
    )


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument('protocol', choices=['p1', 'p2', 'verify'])
    ap.add_argument('--model', default='ab_v92_no_inv')
    ap.add_argument('--jepa-scoring', default='native_latent', choices=['native_latent', 'physical_decoded'])
    ap.add_argument('--solver-mode', default='vanilla_upstream_cem', choices=['vanilla_upstream_cem', 'adapted_cem'])
    ap.add_argument('--n-eps', type=int, default=32)
    ap.add_argument('--n-events', type=int, default=48)
    ap.add_argument('--domains', nargs='*', default=None)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    if args.protocol == 'verify':
        verify_control_eval_aligned_s65d(device=args.device)
    elif args.protocol == 'p1':
        eval_protocol1_fork25_aligned_s65d(
            args.model, domains=args.domains, n_episodes=args.n_eps,
            jepa_scoring=args.jepa_scoring, solver_mode=args.solver_mode, device=args.device,
        )
    elif args.protocol == 'p2':
        eval_protocol2_cf_rewind_aligned_s65d(
            args.model, domains=args.domains, n_events=args.n_events, device=args.device,
        )


if __name__ == '__main__':
    main()
