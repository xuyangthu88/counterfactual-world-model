"""Stage 65o Controller Suite (`ctrl_s65o.py`):
Theme 4c (Single-Domain 196k WM P1/P2/P3 Control, CW P3 TRUE 9D) &
Theme 5 (Fixed `T4_hist6` WM Controller Comparison: Group 1 Pure CEM-MPC + Multi-Head TD vs
Group 2 Retained Phi + Terminal/End-Window Hold + Single-Factor L0 / ZOH / lam=0 Ablations across FetchSlide/PushT/CW3 9D).

Strict Scientific & Engineering Guarantees:
  1. CausalWorld P3 Action Space:
       - ALL CausalWorld P3 runs strictly enforce `cw_centroid_squeeze=False` (TRUE 9D independent actions in
         CausalWorld's official `action_mode='end_effector_positions'`, 3 fingers x 3D fingertip targets, 2 knots x 9D = 18D/block).
       - 100% matched to `T4_hist6` WM training data, single-domain 196k WM data, official `GraspingPolicy` (native
         `end_effector_positions`), and `OfficialEnvS65D` (explicitly distinguished from `joint_positions` 9D — ZERO data mismatch!).
  2. Group 1 (`G1_pure_cem_td`) — Minimal-Component Standard Unimodal CEM-MPC + Multi-Head (M=5) TD Terminal Value:
       - ZERO custom hand-crafted potential `Phi_d`, ZERO analytical FetchSlide stop-point, ZERO custom reward shaping,
         ZERO `Any-max`, ZERO AWR distilled prior (`n_prior_rollouts=0`), ZERO out-of-pool anchors (`use_anchors=False`).
       - Uses standard unimodal CEM (`K=1` Gaussian, elite mean/std EMA refit) optimizing discounted official cumulative
         reward (`official_block_reward_and_done_s62_torch` in planning, verbatim `env.step()` official reward in online
         TD replay buffer) + conservative multi-head (M=5) terminal value `V_theta(s, g, tau)` (REDQ/TD-MPC2 random
         2-of-5 target-head min for TD updates, mean of lowest 2 heads for planning, `gamma=0.95`, `n=min(3, tau)`).
       - Honest attribution: CEM itself is pure trajectory search and does NOT natively contain value learning; value
         learning is explicitly standard multi-head n-step TD (TD-MPC2 / REDQ / TD3 style).
  3. Group 2 (`G2_phi_termhold`) — Retained `Phi_d` + GMM-CEM v2, Synchronized Terminal/End-Window Hold Fix for Any-Max:
       - Retains `Phi_d`, twin residual critic `W_psi = clip(Phi_d + min(U1, U2), 0, 1)`, GMM-CEM v2 (`K=3`, symmetric
         anchors, `kappa=0.0`, `n_prior=16`), 6B dual-buffer (`online_ratio=0.85, offline_prefill=1024`), CW 9D.
       - Replaces `Any-max` in BOTH value training target (`any_target=False`: pure finite-horizon terminal-hold Bellman
         `y_t = W_bar(s_{t+n}, g, tau-n)` with hard terminal boundary `W(s, g, 0) == S_d(s, g)`) AND trajectory scoring
         (terminal + end-window mean hold, ZERO `max_h S_d`, ZERO `max_h Phi_d`, ZERO `max(W, S)`), identical across all domains!
  4. True ZOH Regularization Across BOTH Relative (`fetch_slide`) AND Absolute (`pusht`, `cw_*`) Domains:
       - Fixes `clean_ac_mpc_v2_s65l.py`'s `is_abs`-only ZOH restriction so `reg_center='zoh'` genuinely regularizes
         planned active blocks toward the previous executed action endpoint `a_{t-1}` on ALL domains (falling back to
         `brake` only at step `t=0`), logged via `zoh_ref_active_rate` so ZOH is provably NEVER a silent no-op!
  5. Complete Metrics & Checkpointing:
       - Every P3 run reports Any, Official Final, Native (PushT = target area coverage, NOT IoU!), Return, anchor rate,
         ZOH active rate, rolling 6-step hist telemetry, CUDA Graph rollout stats, GPU UUID & ECC trace, and atomic
         per-domain `.resume.pt` checkpoints (full critic/prior/optimizer/RNG/buffer/step) with `fcntl` file locking!
"""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage57.official_envs_s57 import (
    N_SLOTS_S57,
    STATE_DIM_S57,
    block_raw_to_pure_graph_node_action,
)
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59, OFFICIAL_SPEC_S59
from whatif.stage60.causal_mppi_diff_s60 import sample_beta_colored_noise
from whatif.stage60.causal_tdmpc_s60 import _domain_obj_ee_slots, build_goal_state_features_torch, extract_achieved_goal_blocks_torch
from whatif.stage62.official_rewards_s62 import dump_strict_json, official_block_reward_and_done_s62_torch
from whatif.stage64.eval_3protocols_s64 import _subgoal_reached
from whatif.stage65.collect_official_s65 import DATA_S65
from whatif.stage65.train_and_eval_s65 import load_split_all8_s65
from whatif.stage65d.block_cf_cappo_simple_s65d import (
    OFFICIAL_NATIVE_MAX_STEPS_S65D,
    ONLINE_TRAIN_SEED_BASE_S65D,
    OfficialEnvS65D,
    _manifest_seeds_sha256_s65d,
)
from whatif.stage65d.eval_control_aligned_s65d import (
    _active_pos_dims_s65d,
    _compute_cohort_factual_std_s65d,
    _rms_std_dist_s65d,
    _safe_mean_complete_and_all as _agg_comp,
    select_finite_elites_s65d,
)
from whatif.stage65f.ac_mpc_core_s65f import (
    ActionCodecS65F,
    DistilledPriorPolicyS65F,
    P3_HORIZON_TAIL_S65F,
    ResidualTerminalValueS65F,
    _CleanSimBaBlock,
    native_score_s65f,
    p1_subgoal_potential_s65f,
    task_potential_s65f,
)
from whatif.stage65f.ac_mpc_eval_s65f import (
    DATA_S65E,
    _load_stage65_offline_episodes_s65f,
)
from whatif.stage65l_abduct_ctrl.clean_ac_mpc_v2_s65l import (
    CleanACMPCConfigV2,
    TRAIN_HORIZON_CAP_S65L,
    _compute_unified_action_reg,
    _init_gmm_components_v2,
    compute_effective_horizon_s65l,
    solve_clean_ac_mpc_v2,
)
from whatif.stage65m_seven.ctrl_p3_online_s65m import (
    DualEpisodeBufferS65M,
    update_critic_and_prior_any_s65m,
)
from whatif.stage65m_seven.eval_seven_s65m import align_split_hist_for_model_s65m
from whatif.stage65n_hist6_pwsb_ctrl.ctrl_s65n import (
    APPROVED_T4_HIST6_LOCK_S65N,
    Hist6WMAdapterS65N,
    RollingHist6BufferS65N,
    restore_env_with_hist6_s65n,
)
from whatif.stage65o_t4_ablate_sd_ctrl import (
    CKPT_DIR_S65O,
    CTRL_SHARD_DIR_S65O,
    CTRL_TARGET_DOMAINS_S65O,
    CW_DOMAINS_S65O,
    HIST_FRAMES_6_S65O,
    HIST_STEPS_6_S65O,
    RES_S65O,
    SINGLE_DOMAINS_S65O,
    T4_HIST6_CKPT_S65M,
    TOTAL_SD196K_ROOTS_PER_DOM,
)
from whatif.stage65o_t4_ablate_sd_ctrl.cuda_graph_s65o import (
    CUDAGRAPH_BOUNDARY_DISCLOSURE_S65O,
    CUDAGraphAbductEngineS65O,
    CUDAGraphG1CriticUpdaterS65O,
    CUDAGraphG2CriticPriorUpdaterS65O,
    CUDAGraphRolloutEngineS65O,
    export_portable_opt_state_s65o,
)
from whatif.stage65o_t4_ablate_sd_ctrl.gpu_health_s65o import (
    ecc_trace_valid_s65o,
    resolve_and_assert_cuda_gpu_s65o,
)

# Frozen Codex G_CTRL R5 approved `ctrl_s65o.py` SHA-256 (for lossless resume compatibility)
LEGACY_APPROVED_CTRL_SHA256_S65O = 'f9ec5c0c197b3433016f688388dfee67ce29e74f411936ebc5d04372f667c274'


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for ch in iter(lambda: f.read(1024 * 1024), b''):
            h.update(ch)
    return h.hexdigest()


# =============================================================================
# 0. Strict Dual-Mode WM Adapter Loader (Multi-Domain T4 Lock + Single-Domain 196k Lock!)
# =============================================================================

_REQUIRED_SD_MODEL_CFG_S65O = dict(
    use_dom_emb=False,
    use_graph_hist_abd=True,
    use_actor_graph_hist=True,
    use_substep_act_seq=True,
    use_pwsb=False,
    hist_steps=HIST_STEPS_6_S65O,
    z_con_dim=24,
)


_GPU_UUID_RE_S65O = re.compile(
    r'\AGPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\Z'
)


def _assert_exact_one_s65o(val, label: str) -> float:
    """Strict non-bool finite exact `== 1.0` check (rejects NaN, Inf, bool, str, and any epsilon drift!)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f'Single-domain ckpt 4th switch {label}={val!r} must be non-bool numeric 1.0')
    fv = float(val)
    if not math.isfinite(fv) or fv != 1.0:
        raise ValueError(f'Single-domain ckpt 4th switch {label}={val!r} must be strictly finite == 1.0')
    return fv


def _assert_single_domain_ckpt_lock_s65o(ck: dict, expected_dom: str, expected_seed: int, n_params: int) -> dict:
    """Strict identity & integrity verification for Theme 4 single-domain 196k WMs (`s65o_sd196k_{dom}_20k`),
    including ALL 4 switches (3 model_cfg switches + 4th switch `abduct_loss_weight == 1.0` strictly in spec & resume_fingerprint!)."""
    expected_arm = f's65o_sd196k_{expected_dom}_20k'
    if str(ck.get('arm_name')) != expected_arm:
        raise ValueError(f'Single-domain ckpt arm mismatch: {ck.get("arm_name")!r} != {expected_arm!r}')
    spec = ck.get('spec')
    if not isinstance(spec, dict):
        raise ValueError('Single-domain ckpt missing dict `spec`!')
    if list(spec.get('domains', [])) != [expected_dom]:
        raise ValueError(f'Single-domain ckpt domains mismatch: {spec.get("domains")!r} != {[expected_dom]!r}')
    if str(spec.get('data_mode')) != 'sd196k_single':
        raise ValueError(f'Single-domain ckpt data_mode mismatch: {spec.get("data_mode")!r}')
    # Switch 4 lock: cross-branch abduction loss weight MUST be present & strictly finite == 1.0 (ZERO tolerance!)
    if 'abduct_loss_weight' not in spec:
        raise ValueError('Single-domain ckpt spec missing required 4th switch `abduct_loss_weight`!')
    _assert_exact_one_s65o(spec['abduct_loss_weight'], 'spec.abduct_loss_weight')
    rfp = ck.get('resume_fingerprint')
    if not isinstance(rfp, dict) or 'abduct_loss_weight' not in rfp:
        raise ValueError('Single-domain ckpt missing `resume_fingerprint.abduct_loss_weight`!')
    _assert_exact_one_s65o(rfp['abduct_loss_weight'], 'resume_fingerprint.abduct_loss_weight')
    if int(ck.get('n_train_roots', -1)) != int(TOTAL_SD196K_ROOTS_PER_DOM):
        raise ValueError(f'Single-domain ckpt n_train_roots={ck.get("n_train_roots")} != {TOTAL_SD196K_ROOTS_PER_DOM}')
    if int(n_params) != 2371724:
        raise ValueError(f'Single-domain ckpt n_params={n_params} != 2371724 (T4_hist6 architecture)')
    if int(ck.get('steps', -1)) != 20000 or int(ck.get('actual_optimizer_updates', -1)) != 20000:
        raise ValueError(f'Single-domain ckpt step mismatch: steps={ck.get("steps")}, upd={ck.get("actual_optimizer_updates")}')
    if int(ck.get('seed', -1)) != int(expected_seed):
        raise ValueError(f'Single-domain ckpt seed={ck.get("seed")} != {expected_seed}')
    cfg = ck.get('model_cfg', {})
    for mk, mv in _REQUIRED_SD_MODEL_CFG_S65O.items():
        if cfg.get(mk) != mv:
            raise ValueError(f'Single-domain ckpt model_cfg[{mk!r}]={cfg.get(mk)!r} != {mv!r}')
    if not ecc_trace_valid_s65o(ck.get('ecc_trace'), expected_final_uuid=ck.get('gpu_ref')):
        raise ValueError(f'Single-domain ckpt {expected_arm} failed training ECC trace validity check!')
    return dict(
        lock_kind='single_domain_196k_s65o',
        expected_arm=expected_arm,
        expected_domain=expected_dom,
        n_train_roots=int(TOTAL_SD196K_ROOTS_PER_DOM),
        abduct_loss_weight=1.0,
        verified=True,
    )


def _validate_resume_ecc_trace_s65o(trace, expected_last_step: int) -> bool:
    """Strict segment-aware ECC validator for in-progress `.resume.pt` traces:
    raw `list` type only (no tuple coercion), strict NVIDIA UUID regex, all 7 non-bool non-negative int ECC fields,
    live ECC healthy, pending==No, failure==No, usable==True, per-segment UUID & index lock, strictly monotonic
    increasing cross-segment checkpoint steps, and final event == `checkpoint` at exact `expected_last_step`."""
    if type(trace) is not list or len(trace) < 2:
        return False
    if isinstance(expected_last_step, bool) or not isinstance(expected_last_step, int) or expected_last_step <= 0:
        return False
    req_int = (
        'index', 'ecc_corr_volatile', 'ecc_uncorr_volatile', 'ecc_corr_aggregate', 'ecc_uncorr_aggregate',
        'remapped_rows_correctable', 'remapped_rows_uncorrectable',
    )
    if not isinstance(trace[0], dict) or trace[0].get('event') != 'start':
        return False
    segments = []
    cur_seg = None
    prev_ckpt_step = 0
    for e in trace:
        if not isinstance(e, dict):
            return False
        ev = e.get('event')
        if ev not in ('start', 'checkpoint', 'end'):
            return False
        uid = e.get('uuid')
        if not isinstance(uid, str) or not _GPU_UUID_RE_S65O.fullmatch(uid):
            return False
        for ik in req_int:
            v = e.get(ik)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                return False
        if int(e['ecc_uncorr_volatile']) != 0:
            return False
        if e.get('remapped_rows_pending') != 'No' or e.get('remapped_rows_failure') != 'No':
            return False
        if e.get('ecc_healthy') is not True or e.get('usable') is not True:
            return False
        if ev == 'checkpoint':
            sv = e.get('step')
            if isinstance(sv, bool) or not isinstance(sv, int) or sv <= 0:
                return False
            # Enforce strictly monotonic increasing cross-segment checkpoint steps (reject regressions/duplicates!)
            if sv <= prev_ckpt_step:
                return False
            prev_ckpt_step = sv
        if ev == 'start':
            cur_seg = [e]
            segments.append(cur_seg)
        else:
            if cur_seg is None or cur_seg[-1].get('event') == 'end':
                return False
            if e['uuid'] != cur_seg[0]['uuid'] or int(e['index']) != int(cur_seg[0]['index']):
                return False
            cur_seg.append(e)
    if not segments:
        return False
    for seg in segments:
        if len(seg) < 2 or seg[-1]['event'] not in ('checkpoint', 'end'):
            return False
    last_ev = segments[-1][-1]
    if last_ev.get('event') != 'checkpoint':
        return False
    sv_last = last_ev.get('step')
    if isinstance(sv_last, bool) or not isinstance(sv_last, int) or sv_last != int(expected_last_step):
        return False
    return True


def _extract_opt_step_s65o(opt_state: dict) -> Optional[int]:
    """Strictly extract uniform optimizer step without lossy `int()` coercion:
    every param state entry MUST contain a non-bool, finite, non-negative integer-valued scalar `step`
    (accepting AdamW's 0-D float tensor integer values like `torch.tensor(250.0)`, rejecting `250.5`, `'250'`, `True`, missing `'step'`)."""
    if not isinstance(opt_state, dict):
        return None
    st = opt_state.get('state')
    if not isinstance(st, dict) or not isinstance(opt_state.get('param_groups'), list):
        return None
    if len(st) == 0:
        return 0
    steps = set()
    for v in st.values():
        if not isinstance(v, dict) or 'step' not in v:
            return None
        sv = v['step']
        if isinstance(sv, bool):
            return None
        if torch.is_tensor(sv):
            if sv.ndim != 0 or sv.dtype == torch.bool:
                return None
            if not (sv.is_floating_point() or sv.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
                return None
            val = sv.item()
            if isinstance(val, bool):
                return None
        elif isinstance(sv, (int, float)):
            val = sv
        else:
            return None
        fv = float(val)
        if not math.isfinite(fv) or fv < 0.0 or not fv.is_integer():
            return None
        steps.add(int(round(fv)))
    if len(steps) != 1:
        return None
    return next(iter(steps))


def _validate_p3_resume_state_s65o(
    rk: dict, dom: str, online_native_steps: int, target_updates: int, has_prior: bool,
) -> tuple:
    """Strict cross-check of resume steps, per-block `exec_len` sums (tight PushT early-termination boundary),
    episode buffer integrity, update counts, critic/prior state & optimizer steps, and raw ECC checkpoint trace."""
    if not isinstance(rk, dict):
        raise RuntimeError('P3 resume payload must be a dict')
    r_steps = rk.get('n_online_steps_exec')
    r_eps = rk.get('n_online_eps')
    r_upd = rk.get('n_online_updates')
    for k_nm, v_nm in (('n_online_steps_exec', r_steps), ('n_online_eps', r_eps), ('n_online_updates', r_upd)):
        if isinstance(v_nm, bool) or not isinstance(v_nm, int):
            raise RuntimeError(f'Invalid P3 resume non-int counter {k_nm}={v_nm!r}')
    if not (0 < r_steps <= int(online_native_steps) and 0 <= r_upd <= int(target_updates) and r_eps > 0):
        raise RuntimeError(f'Invalid P3 resume bounds: steps={r_steps}/{online_native_steps}, upd={r_upd}/{target_updates}, eps={r_eps}')
    ep_buf = rk.get('online_episodes_buf')
    if type(ep_buf) is not list or len(ep_buf) != r_eps:
        raise RuntimeError(f'P3 resume episode buffer mismatch: type={type(ep_buf).__name__}, len={len(ep_buf) if isinstance(ep_buf, list) else None} != n_online_eps={r_eps}')
    collected_blocks = 0
    exact_steps_sum = 0
    for ei, ep in enumerate(ep_buf):
        if not isinstance(ep, dict) or 'x' not in ep or 'exec_len' not in ep or 'done' not in ep:
            raise RuntimeError(f'P3 resume episode[{ei}] missing required x/exec_len/done keys!')
        n_blk = int(ep['x'].shape[0])
        if n_blk <= 0:
            raise RuntimeError(f'P3 resume episode[{ei}] has empty block length {n_blk}')
        ex_raw = ep['exec_len']
        if isinstance(ex_raw, np.ndarray):
            if ex_raw.ndim != 1 or ex_raw.shape[0] != n_blk or ex_raw.dtype == np.bool_ or not np.issubdtype(ex_raw.dtype, np.integer):
                raise RuntimeError(f'P3 resume episode[{ei}] invalid ndarray exec_len shape={ex_raw.shape}, dtype={ex_raw.dtype}')
            ex_vals = [int(v) for v in ex_raw.tolist()]
        elif type(ex_raw) is list and len(ex_raw) == n_blk:
            ex_vals = []
            for v in ex_raw:
                if isinstance(v, bool) or not isinstance(v, int):
                    raise RuntimeError(f'P3 resume episode[{ei}] non-int exec_len entry {v!r}')
                ex_vals.append(v)
        else:
            raise RuntimeError(f'P3 resume episode[{ei}] invalid exec_len type/len')
        dn_raw = ep['done']
        if isinstance(dn_raw, np.ndarray):
            if dn_raw.ndim != 1 or dn_raw.shape[0] != n_blk or dn_raw.dtype != np.bool_:
                raise RuntimeError(f'P3 resume episode[{ei}] invalid ndarray done shape={dn_raw.shape}, dtype={dn_raw.dtype}')
            dn_vals = [bool(v) for v in dn_raw.tolist()]
        elif type(dn_raw) is list and len(dn_raw) == n_blk:
            dn_vals = []
            for v in dn_raw:
                if type(v) is not bool:
                    raise RuntimeError(f'P3 resume episode[{ei}] non-bool done entry {v!r} ({type(v).__name__})')
                dn_vals.append(v)
        else:
            raise RuntimeError(f'P3 resume episode[{ei}] invalid done type/len')
        for bi, el in enumerate(ex_vals):
            if dom == 'pusht':
                if bi < n_blk - 1:
                    if el != BLOCK_STEPS_S59:
                        raise RuntimeError(f'P3 resume PushT ep[{ei}] mid-episode block[{bi}] has partial exec_len={el} != {BLOCK_STEPS_S59}')
                else:
                    if not (1 <= el <= BLOCK_STEPS_S59):
                        raise RuntimeError(f'P3 resume PushT ep[{ei}] final block exec_len={el} out of [1,{BLOCK_STEPS_S59}]')
                    if el < BLOCK_STEPS_S59 and dn_vals[bi] is not True:
                        raise RuntimeError(f'P3 resume PushT ep[{ei}] partial final block exec_len={el} without strict bool done=True!')
            else:
                if el != BLOCK_STEPS_S59:
                    raise RuntimeError(f'P3 resume {dom} ep[{ei}] block[{bi}] exec_len={el} != {BLOCK_STEPS_S59}')
            exact_steps_sum += el
        collected_blocks += n_blk
    if dom == 'pusht':
        min_steps_bound = collected_blocks * BLOCK_STEPS_S59 - (BLOCK_STEPS_S59 - 1) * r_eps
        if not (min_steps_bound <= r_steps <= collected_blocks * BLOCK_STEPS_S59) or r_steps != exact_steps_sum:
            raise RuntimeError(
                f'P3 resume PushT step/exec_len inconsistency: r_steps={r_steps}, exact_sum={exact_steps_sum}, '
                f'tight_bound=[{min_steps_bound}, {collected_blocks * BLOCK_STEPS_S59}]'
            )
    else:
        if r_steps != collected_blocks * BLOCK_STEPS_S59 or r_steps != exact_steps_sum:
            raise RuntimeError(
                f'P3 resume {dom} step/block inconsistency: r_steps={r_steps}, exact_sum={exact_steps_sum}, '
                f'collected_blocks*5={collected_blocks * BLOCK_STEPS_S59}'
            )
    expected_upd = min(collected_blocks, int(target_updates))
    if r_upd != expected_upd:
        raise RuntimeError(
            f'P3 resume update/block inconsistency: n_online_updates={r_upd} != min(collected_blocks={collected_blocks}, target_updates={target_updates})'
        )
    if not isinstance(rk.get('critic_state'), dict) or not isinstance(rk.get('critic_targ_state'), dict):
        raise RuntimeError('P3 resume missing required critic_state or critic_targ_state!')
    opt_c_step = _extract_opt_step_s65o(rk.get('opt_c_state'))
    if opt_c_step != r_upd:
        raise RuntimeError(f'P3 resume critic optimizer step mismatch: opt_c_step={opt_c_step} != r_upd={r_upd}')
    if has_prior:
        if not isinstance(rk.get('prior_state'), dict) or not isinstance(rk.get('opt_p_state'), dict):
            raise RuntimeError('P3 resume missing required prior_state or opt_p_state for arm with prior!')
        opt_p_step = _extract_opt_step_s65o(rk.get('opt_p_state'))
        if opt_p_step != r_upd:
            raise RuntimeError(f'P3 resume prior optimizer step mismatch: opt_p_step={opt_p_step} != r_upd={r_upd}')
    r_ecc_raw = rk.get('ecc_trace')
    if not _validate_resume_ecc_trace_s65o(r_ecc_raw, expected_last_step=r_steps):
        raise RuntimeError(f'P3 resume ECC trace failed strict segment/field/checkpoint-step validation (expected step={r_steps})!')
    return int(r_steps), int(r_eps), int(r_upd), list(r_ecc_raw)


class Hist6WMAdapterS65O(Hist6WMAdapterS65N):
    """Stage 65o upgraded Hist6 WM adapter with FULL genuine `torch.cuda.CUDAGraph` acceleration on:
      1. Batched counterfactual rollouts (`CUDAGraphRolloutEngineS65O`, outside-pool outputs, strict zero silent fallback)
      2. Root factual abduction (`CUDAGraphAbductEngineS65O.abduct` -> `abduct_cached`)
      3. P2 T16 `F1'` retry posthoc re-abduction (`CUDAGraphAbductEngineS65O.abduct_posthoc`)
    Leaves historical `stage65n_hist6_pwsb_ctrl/ctrl_s65n.py` strictly untouched!"""

    def __init__(
        self,
        ckpt_path: Path = T4_HIST6_CKPT_S65M,
        device: str = 'cuda:0',
        use_cudagraph: bool = True,
        expected_lock: Optional[dict] = APPROVED_T4_HIST6_LOCK_S65N,
        strict_cudagraph: bool = True,
        cg_error_save_path: Optional[Path] = None,
    ):
        super().__init__(
            ckpt_path=ckpt_path,
            device=device,
            use_cudagraph=False,
            expected_lock=expected_lock,
        )
        self.cg_engine = CUDAGraphRolloutEngineS65O(
            self.raw, self.dev, enabled=use_cudagraph, max_cached_graphs=64,
            strict_cudagraph=strict_cudagraph, max_capture_retries=3,
            error_save_path=cg_error_save_path,
        )
        self.abduct_cg_engine = CUDAGraphAbductEngineS65O(
            self.raw, self.dev, enabled=use_cudagraph,
            strict_cudagraph=strict_cudagraph, error_save_path=cg_error_save_path,
        )

    @torch.no_grad()
    def prepare_root(self, dom: str, obs_d: dict) -> dict:
        attr, valid, dom_t = self._get_static(dom, obs_d)
        ent_h = torch.as_tensor(obs_d['ent_hist'], device=self.dev, dtype=torch.float32)[None]
        pro_h = torch.as_tensor(obs_d['pro_hist'], device=self.dev, dtype=torch.float32)[None]
        act_hn = torch.as_tensor(obs_d['act_hist_node'], device=self.dev, dtype=torch.float32)[None]
        hv = torch.as_tensor(obs_d['hist_valid'], device=self.dev, dtype=torch.float32)[None]
        assert int(ent_h.shape[1]) == HIST_FRAMES_6_S65O and int(act_hn.shape[1]) == HIST_STEPS_6_S65O, (
            f'Hist6WMAdapterS65O requires genuine 7-frame/6-step rolling history! got ent={tuple(ent_h.shape)}, act={tuple(act_hn.shape)}'
        )
        n_vtr = int(((hv[0, :-1] > 0.5) & (hv[0, 1:] > 0.5)).sum().item())
        self._valid_trans_counts.append(n_vtr)

        cache = self.abduct_cg_engine.abduct(ent_h, pro_h, act_hn, attr, valid, dom_t, hv)
        return dict(
            dom=dom, attr=attr, valid=valid, dom_t=dom_t,
            x0=ent_h[:, -1], p0=pro_h[:, -1],
            ent_hist=ent_h, pro_hist=pro_h, act_hist_node=act_hn, hist_valid=hv,
            cache=cache,
        )

    @torch.no_grad()
    def apply_f1_prime_retry_reabduction_s65n(
        self, r_ctx: dict, a_attempt_raw: np.ndarray, obs_attempt_next: dict,
    ) -> dict:
        dom = r_ctx['dom']
        x_next = torch.as_tensor(obs_attempt_next['x'], device=self.dev, dtype=torch.float32)[None]
        p_next = torch.as_tensor(obs_attempt_next['proprio'], device=self.dev, dtype=torch.float32)[None]
        a_att_node = torch.from_numpy(
            block_raw_to_pure_graph_node_action(dom, np.asarray(a_attempt_raw, dtype=np.float32))
        ).to(self.dev, dtype=torch.float32)[None]
        fv = torch.ones((1,), device=self.dev, dtype=torch.float32)

        new_cache = self.abduct_cg_engine.abduct_posthoc(
            x_root=r_ctx['x0'], pro_root=r_ctx['p0'],
            x_next=x_next, p_next=p_next,
            a_blk0=a_att_node, fv=fv,
            attr=r_ctx['attr'], valid=r_ctx['valid'], dom_t=r_ctx['dom_t'],
            cache_pre=r_ctx['cache'],
        )
        out_ctx = dict(r_ctx)
        out_ctx['cache'] = new_cache
        return out_ctx


def _p3_fingerprint_compatible_s65o(saved_fp: Optional[dict], cur_fp: dict) -> tuple:
    """Strict P3 resume fingerprint validator accepting exact match OR approved Codex-R5 legacy SHA upgrade."""
    if not isinstance(saved_fp, dict):
        return False, 'not_a_dict'
    if saved_fp == cur_fp:
        return True, 'exact'
    legacy_keys = set(cur_fp.keys()) - {'cuda_graph_source_sha256'}
    if set(saved_fp.keys()) != legacy_keys:
        return False, 'key_set_mismatch'
    if saved_fp.get('source_sha256') != LEGACY_APPROVED_CTRL_SHA256_S65O:
        return False, 'unapproved_source_sha256'
    for k in legacy_keys - {'source_sha256'}:
        if saved_fp.get(k) != cur_fp.get(k):
            return False, f'protocol_field_mismatch:{k}'
    return True, 'legacy_r5_cudagraph_upgrade'


def load_wm_adapter_s65o(
    ckpt_path: Path,
    wm_label: str,
    expected_dom: str,
    seed: int,
    device: str,
    use_cudagraph: bool = True,
    strict_cudagraph: bool = True,
    cg_error_save_path: Optional[Path] = None,
) -> Hist6WMAdapterS65O:
    """Load WM adapter with strict identity lock + FULL Stage 65o CUDA Graph (abduct + posthoc + rollout):
      - `wm_label == 't4_hist6'`: enforces exact Stage 65n `APPROVED_T4_HIST6_LOCK_S65N`!
      - `wm_label == f'sd196k_{expected_dom}'`: enforces `_assert_single_domain_ckpt_lock_s65o`!"""
    ckpt_p = Path(ckpt_path).resolve()
    if wm_label == 't4_hist6':
        adapter = Hist6WMAdapterS65O(
            ckpt_p, device=device, use_cudagraph=use_cudagraph,
            expected_lock=APPROVED_T4_HIST6_LOCK_S65N,
            strict_cudagraph=strict_cudagraph, cg_error_save_path=cg_error_save_path,
        )
        adapter.ckpt_provenance['lock_kind'] = 'approved_t4_hist6_multi_domain'
        return adapter

    expected_label = f'sd196k_{expected_dom}'
    if wm_label != expected_label:
        raise ValueError(f'Unsupported wm_label={wm_label!r} for domain={expected_dom!r} (expected t4_hist6 or {expected_label})')
    ck = torch.load(ckpt_p, map_location='cpu', weights_only=False)
    adapter = Hist6WMAdapterS65O(
        ckpt_p, device=device, use_cudagraph=use_cudagraph,
        expected_lock=None,
        strict_cudagraph=strict_cudagraph, cg_error_save_path=cg_error_save_path,
    )
    sd_lock_info = _assert_single_domain_ckpt_lock_s65o(
        ck, expected_dom=expected_dom, expected_seed=int(seed), n_params=int(adapter.ckpt_provenance['n_params']),
    )
    adapter.ckpt_provenance['identity_lock_verified'] = True
    adapter.ckpt_provenance['lock_kind'] = sd_lock_info['lock_kind']
    adapter.ckpt_provenance['single_domain_lock'] = sd_lock_info
    return adapter


class TermHoldDualBufferS65O(DualEpisodeBufferS65M):
    """Group 2 Dual Episode Buffer with EXACT real-environment early-termination Bellman boundary!
    Explicitly separates real environment termination (`done[t] == True`, e.g. PushT coverage >= 0.95)
    from time-limit truncation (`T == T_max`) and collection-budget cutoff (`T < T_max` with `done[-1] == False`):
      - Real-goal samples hitting `done[ti + k] == True` terminate strictly at `t_next = ti + k` with `tau_next = 0`
        (clamping target to exact `S_d(x_{t_next}, g)`, ZERO post-termination bootstrapping!).
      - HER samples preserve standard relabeled horizon boundary `t_end in [ti+1, T]`, `tau_next = max(0, tau_cur - step_n)`.
      - Budget-truncated episodes (`done[-1] == False` and `T < T_max`) keep `tau_next = T_max - (t_next + 1) > 0`."""

    def _sample_from_subbuf(
        self, sub, n_samples: int, codec: ActionCodecS65F, rng: np.random.Generator,
        device, n_step: int, her_ratio: float,
    ):
        n_eps = len(sub.episodes)
        assert n_eps > 0
        ep_ids = rng.integers(0, n_eps, size=n_samples)
        n_step_i = int(n_step)
        x_t, p_t, x_tn, p_tn, g_l, tau_t_l, tau_tn_l, a_raw_l = [], [], [], [], [], [], [], []
        x_mid_l, mid_mask_l, real_term_l = [], [], []
        n_on_drawn, n_off_drawn = 0, 0

        for ei in ep_ids:
            ep = sub.episodes[int(ei)]
            if ep.get('is_online', False):
                n_on_drawn += 1
            else:
                n_off_drawn += 1
            T = int(ep['x'].shape[0])
            T_max = int(ep['T_max'])
            done_arr = ep.get('done', None)
            ti = int(rng.integers(0, T))
            u = float(rng.random())
            use_real_goal = bool(ep['has_real_goal']) and (u >= float(her_ratio))

            hit_real_term = False
            if use_real_goal:
                gb = ep['goal_blocks']
                tau_cur = max(1, T_max - ti)
                max_k = min(n_step_i, max(1, T - ti), tau_cur)
                step_n = max_k
                if done_arr is not None:
                    for ki in range(max_k):
                        if bool(done_arr[ti + ki]):
                            step_n = ki + 1
                            hit_real_term = True
                            break
                t_next_idx = min(T - 1, ti + step_n - 1)
                tau_next = 0 if hit_real_term else max(0, tau_cur - step_n)
            elif u < 0.85 * float(her_ratio):
                # Future HER goal
                kj = int(rng.integers(ti, T))
                gb = ep['achieved_next'][kj]
                t_end = kj + 1
                tau_cur = max(1, t_end - ti)
                step_n = min(n_step_i, max(1, T - ti), tau_cur)
                t_next_idx = min(T - 1, ti + step_n - 1)
                tau_next = max(0, tau_cur - step_n)
            else:
                # Random cross-episode HER goal
                ej = int(rng.integers(0, max(1, n_eps - 1))) if n_eps > 1 else 0
                if n_eps > 1 and ej >= int(ei):
                    ej += 1
                ep_o = sub.episodes[ej]
                kj = int(rng.integers(0, int(ep_o['achieved_next'].shape[0])))
                gb = ep_o['achieved_next'][kj]
                t_end = int(rng.integers(ti + 1, T + 1))
                tau_cur = max(1, t_end - ti)
                step_n = min(n_step_i, max(1, T - ti), tau_cur)
                t_next_idx = min(T - 1, ti + step_n - 1)
                tau_next = max(0, tau_cur - step_n)

            xm = np.zeros((n_step_i, N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32)
            mm = np.zeros((n_step_i,), dtype=np.float32)
            for ki in range(step_n):
                xm[ki] = ep['x_next'][min(T - 1, ti + ki)]
                mm[ki] = 1.0

            x_t.append(ep['x'][ti])
            p_t.append(ep['pro'][ti])
            x_tn.append(ep['x_next'][t_next_idx])
            p_tn.append(ep['pro_next'][t_next_idx])
            g_l.append(gb)
            tau_t_l.append(float(tau_cur))
            tau_tn_l.append(float(tau_next))
            a_raw_l.append(ep['a_blk'][ti])
            x_mid_l.append(xm)
            mid_mask_l.append(mm)
            real_term_l.append(1.0 if hit_real_term else 0.0)

        xt = torch.from_numpy(np.stack(x_t, axis=0)).to(device, dtype=torch.float32)
        pt = torch.from_numpy(np.stack(p_t, axis=0)).to(device, dtype=torch.float32)
        xtn = torch.from_numpy(np.stack(x_tn, axis=0)).to(device, dtype=torch.float32)
        ptn = torch.from_numpy(np.stack(p_tn, axis=0)).to(device, dtype=torch.float32)
        gb_t = torch.from_numpy(np.stack(g_l, axis=0)).to(device, dtype=torch.float32)
        tau_t = torch.tensor(tau_t_l, device=device, dtype=torch.float32)
        tau_tn = torch.tensor(tau_tn_l, device=device, dtype=torch.float32)
        a_raw = torch.from_numpy(np.stack(a_raw_l, axis=0)).to(device, dtype=torch.float32)
        knots_tgt = codec.encode_first_block_from_raw(a_raw, xt).reshape(n_samples, codec.blk_param_dim)
        x_mid = torch.from_numpy(np.stack(x_mid_l, axis=0)).to(device, dtype=torch.float32)
        mid_m = torch.from_numpy(np.stack(mid_mask_l, axis=0)).to(device, dtype=torch.float32)
        hit_term_t = torch.tensor(real_term_l, device=device, dtype=torch.float32)
        batch = dict(
            x=xt, pro=pt, x_n=xtn, pro_n=ptn, g=gb_t, tau=tau_t, tau_n=tau_tn,
            knots_tgt=knots_tgt, x_mid=x_mid, mid_mask=mid_m, hit_real_term=hit_term_t,
        )
        return batch, n_on_drawn, n_off_drawn


# =============================================================================
# 1. Theme 5 Controller Arm Specifications (Single-Factor Matrix, CW 9D!)
# =============================================================================

CTRL_ARMS_S65O = {
    # Multi-domain T4_hist6 reference with CW upgraded to TRUE 9D
    'C0_orig_p3_9d': dict(
        group='Ref_orig_9d',
        family='orig_any_phi',
        use_hold_tail=True,
        reg_center_mode='brake',
        reg_lambda=0.02,
        cw_centroid_squeeze=False,
        description='Original Stage 65n P3 (Phi + Any-max + GMM-CEM v2 + L=def + brake 0.02) with CW TRUE 9D',
    ),
    # Group 1: Pure minimal-component CEM-MPC + Multi-Head (M=5) TD Terminal Value
    'G1_base': dict(
        group='Group1_pure_cem_td',
        family='g1_pure_cem_td',
        use_hold_tail=True,
        reg_center_mode='brake',
        reg_lambda=0.02,
        cw_centroid_squeeze=False,
        description='Group 1 Baseline: Pure unimodal CEM-MPC + official reward sum + M=5 TD terminal V (L=def, reg=brake 0.02)',
    ),
    'G1_L0': dict(
        group='Group1_pure_cem_td',
        family='g1_pure_cem_td',
        use_hold_tail=False,
        reg_center_mode='brake',
        reg_lambda=0.02,
        cw_centroid_squeeze=False,
        description='Group 1 Single-Factor L=0 ONLY (no hold tail, reg=brake 0.02)',
    ),
    'G1_zoh': dict(
        group='Group1_pure_cem_td',
        family='g1_pure_cem_td',
        use_hold_tail=True,
        reg_center_mode='zoh',
        reg_lambda=0.02,
        cw_centroid_squeeze=False,
        description='Group 1 Single-Factor ZOH reg ONLY (regularize toward previous action a_{t-1} on ALL domains, L=def, lam=0.02)',
    ),
    'G1_lam0': dict(
        group='Group1_pure_cem_td',
        family='g1_pure_cem_td',
        use_hold_tail=True,
        reg_center_mode='none',
        reg_lambda=0.0,
        cw_centroid_squeeze=False,
        description='Group 1 Single-Factor lambda=0 ONLY (no action regularization, L=def)',
    ),
    # Group 2: Retained Phi + GMM-CEM v2, Synchronized Terminal/End-Window Hold Fix for Any-Max
    'G2_base': dict(
        group='Group2_phi_termhold',
        family='g2_phi_termhold',
        use_hold_tail=True,
        reg_center_mode='brake',
        reg_lambda=0.02,
        cw_centroid_squeeze=False,
        description='Group 2 Baseline: Retained Phi + GMM-CEM v2 + synchronized terminal/end-window hold objective & TD target (L=def, reg=brake 0.02)',
    ),
    'G2_L0': dict(
        group='Group2_phi_termhold',
        family='g2_phi_termhold',
        use_hold_tail=False,
        reg_center_mode='brake',
        reg_lambda=0.02,
        cw_centroid_squeeze=False,
        description='Group 2 Single-Factor L=0 ONLY (no hold tail, reg=brake 0.02)',
    ),
    'G2_zoh': dict(
        group='Group2_phi_termhold',
        family='g2_phi_termhold',
        use_hold_tail=True,
        reg_center_mode='zoh',
        reg_lambda=0.02,
        cw_centroid_squeeze=False,
        description='Group 2 Single-Factor ZOH reg ONLY (regularize toward previous action a_{t-1} on ALL domains, L=def, lam=0.02)',
    ),
    'G2_lam0': dict(
        group='Group2_phi_termhold',
        family='g2_phi_termhold',
        use_hold_tail=True,
        reg_center_mode='none',
        reg_lambda=0.0,
        cw_centroid_squeeze=False,
        description='Group 2 Single-Factor lambda=0 ONLY (no action regularization, L=def)',
    ),
}


# =============================================================================
# 2. Group 1 Components: Multi-Head (M=5) TD Terminal Value & Pure Online Buffer
# =============================================================================

class MultiHeadTerminalValueS65O(nn.Module):
    """Standard M-head MLP terminal value ensemble `V_theta(s, g, tau) in R^M` (ZERO hand-crafted `Phi_d`!).

    Explicitly implements standard REDQ / TD-MPC2 / TD3 multi-head overestimation suppression:
      - TD target reduction: minimum over 2 randomly sampled target heads (REDQ / TD-MPC2).
      - Planning reduction: deterministic mean of the 2 lowest heads (conservative, smooth).
      - Hard terminal boundary: returns exact `0.0` when `tau <= 0.5` (no remaining steps to bootstrap).
    """

    def __init__(self, domain: str, state_dim: int, n_heads: int = 5, hid: int = 256):
        super().__init__()
        self.domain = str(domain)
        self.state_dim = int(state_dim)
        self.n_heads = int(n_heads)
        self.max_blocks = max(1, int(OFFICIAL_NATIVE_MAX_STEPS_S65D[domain]) // BLOCK_STEPS_S59)

        heads = []
        for _ in range(self.n_heads):
            net = nn.Sequential(
                nn.Linear(state_dim + 1, hid), nn.LayerNorm(hid), nn.SiLU(),
                _CleanSimBaBlock(hid), nn.LayerNorm(hid), nn.SiLU(),
                nn.Linear(hid, 1),
            )
            nn.init.normal_(net[-1].weight, std=1e-3)
            nn.init.zeros_(net[-1].bias)
            heads.append(net)
        self.heads = nn.ModuleList(heads)

    def forward_all(self, x: torch.Tensor, pro: torch.Tensor, goal_blocks: torch.Tensor, tau_blocks: torch.Tensor) -> torch.Tensor:
        """Return `(..., M)` raw head predictions with exact `0.0` at terminal `tau <= 0.5`."""
        s_feat = build_goal_state_features_torch(self.domain, x, pro, goal_blocks)
        tau_norm = (tau_blocks.clamp_min(0.0) / float(self.max_blocks)).unsqueeze(-1)
        inp = torch.cat([s_feat, tau_norm], dim=-1)
        vs = torch.cat([h(inp) for h in self.heads], dim=-1)  # (..., M)
        is_end = (tau_blocks <= 0.5).unsqueeze(-1)
        return torch.where(is_end, torch.zeros_like(vs), vs)

    def value_plan(self, x: torch.Tensor, pro: torch.Tensor, goal_blocks: torch.Tensor, tau_blocks: torch.Tensor) -> torch.Tensor:
        """Conservative planning value: mean of the 2 lowest heads (suppresses single-head overestimation)."""
        vs = self.forward_all(x, pro, goal_blocks, tau_blocks)
        k_low = min(2, self.n_heads)
        low_vals = torch.topk(vs, k=k_low, dim=-1, largest=False).values
        return low_vals.mean(dim=-1)

    def value_td_target(
        self, x: torch.Tensor, pro: torch.Tensor, goal_blocks: torch.Tensor, tau_blocks: torch.Tensor,
        rng: np.random.Generator,
    ) -> torch.Tensor:
        """REDQ/TD-MPC2 subsample-min target: minimum over 2 randomly chosen heads."""
        vs = self.forward_all(x, pro, goal_blocks, tau_blocks)
        idx = rng.choice(self.n_heads, size=min(2, self.n_heads), replace=False)
        sub = vs[..., idx]
        return sub.amin(dim=-1)


class OnlineTDReplayBufferS65O:
    """Pure online episode replay buffer storing verbatim official simulator block rewards (ZERO HER / ZERO Phi!)."""

    def __init__(self, domain: str, max_episodes: int = 8000):
        self.domain = str(domain)
        self.max_episodes = int(max_episodes)
        self.episodes: List[dict] = []

    def add_episode(self, ep: dict):
        if len(self.episodes) >= self.max_episodes:
            self.episodes.pop(0)
        self.episodes.append(ep)

    def sample_nstep_batch(
        self, batch_size: int, rng: np.random.Generator, device: torch.device,
        n_step: int = 3, gamma: float = 0.95,
    ) -> dict:
        n_eps = len(self.episodes)
        assert n_eps > 0
        ep_ids = rng.integers(0, n_eps, size=int(batch_size))
        x_l, p_l, xn_l, pn_l, g_l, tau_l, taun_l, ret_l, boot_l = [], [], [], [], [], [], [], [], []
        g_f = float(gamma)
        n_s = int(n_step)
        for ei in ep_ids:
            ep = self.episodes[int(ei)]
            T = int(ep['x'].shape[0])
            T_max = int(ep['T_max'])
            ti = int(rng.integers(0, T))
            tau_cur = max(1, T_max - ti)
            # Accumulate exact discounted official reward up to min(n_step, remaining in episode, early done)
            disc_r = 0.0
            pow_g = 1.0
            k_used = 0
            done_hit = False
            for k in range(min(n_s, T - ti)):
                disc_r += pow_g * float(ep['rew'][ti + k])
                pow_g *= g_f
                k_used = k + 1
                if bool(ep['done'][ti + k]):
                    done_hit = True
                    break
            t_next = min(T - 1, ti + k_used - 1)
            tau_next = max(0, tau_cur - k_used)
            boot_mask = 0.0 if (done_hit or tau_next <= 0) else float(g_f ** k_used)

            x_l.append(ep['x'][ti])
            p_l.append(ep['pro'][ti])
            xn_l.append(ep['x_next'][t_next])
            pn_l.append(ep['pro_next'][t_next])
            g_l.append(ep['goal_blocks'])
            tau_l.append(float(tau_cur))
            taun_l.append(float(tau_next))
            ret_l.append(float(disc_r))
            boot_l.append(float(boot_mask))

        return dict(
            x=torch.from_numpy(np.stack(x_l, axis=0)).to(device, dtype=torch.float32),
            pro=torch.from_numpy(np.stack(p_l, axis=0)).to(device, dtype=torch.float32),
            x_n=torch.from_numpy(np.stack(xn_l, axis=0)).to(device, dtype=torch.float32),
            pro_n=torch.from_numpy(np.stack(pn_l, axis=0)).to(device, dtype=torch.float32),
            g=torch.from_numpy(np.stack(g_l, axis=0)).to(device, dtype=torch.float32),
            tau=torch.tensor(tau_l, device=device, dtype=torch.float32),
            tau_n=torch.tensor(taun_l, device=device, dtype=torch.float32),
            ret_n=torch.tensor(ret_l, device=device, dtype=torch.float32),
            boot_w=torch.tensor(boot_l, device=device, dtype=torch.float32),
        )


def update_multihead_td_critic_s65o(
    critic: MultiHeadTerminalValueS65O,
    critic_targ: MultiHeadTerminalValueS65O,
    opt_c: torch.optim.Optimizer,
    batch: dict,
    rng: np.random.Generator,
    polyak: float = 0.005,
) -> float:
    with torch.no_grad():
        v_next = critic_targ.value_td_target(batch['x_n'], batch['pro_n'], batch['g'], batch['tau_n'], rng)
        y_targ = batch['ret_n'] + batch['boot_w'] * v_next
    v_all = critic.forward_all(batch['x'], batch['pro'], batch['g'], batch['tau'])  # (B, M)
    loss_c = F.smooth_l1_loss(v_all, y_targ[:, None].expand_as(v_all), beta=1.0)
    opt_c.zero_grad(set_to_none=True)
    loss_c.backward()
    torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
    opt_c.step()
    with torch.no_grad():
        for p, pt in zip(critic.parameters(), critic_targ.parameters()):
            pt.mul_(1.0 - polyak).add_(p, alpha=polyak)
    return float(loss_c.item())


# =============================================================================
# 3. Unified Solver Supporting Standard Unimodal CEM (Group 1), GMM-CEM v2 (Group 2),
#    AND True ZOH Regularization on BOTH Relative (`fetch_slide`) & Absolute Domains!
# =============================================================================

@dataclass
class SolverConfigS65O:
    horizon: int = 4
    tail_blocks: int = 1
    max_rollout_blocks: int = 5
    num_samples: int = 128
    num_elites: int = 16
    n_iters: int = 4
    beta: float = 2.0
    use_anchors: bool = True
    kappa_gate: float = 0.0
    sampling_center_mode: str = 'warm'
    reg_center_mode: str = 'brake'      # 'brake' | 'zoh' | 'none'
    reg_lambda: float = 0.02
    n_prior_rollouts: int = 16
    sampler_mode: str = 'gmm_cem'       # 'gmm_cem' (Group 2 / C0) | 'cem' (Group 1 standard unimodal CEM!)
    gmm_components: int = 3
    gmm_min_weight: float = 0.10
    gmm_resp_temp: float = 0.50
    ema_alpha: float = 0.75
    min_std: float = 0.02
    max_std: float = 0.85

    def to_dict(self) -> dict:
        return asdict(self)


@torch.no_grad()
def solve_mpc_s65o(
    adapter,
    codec: ActionCodecS65F,
    r_ctx: dict,
    score_rollout_fn: Callable,
    cfg: SolverConfigS65O,
    warm_knots: Optional[torch.Tensor] = None,
    prev_action_end: Optional[torch.Tensor] = None,
    prior_policy=None,
    prior_codec=None,
    goal_blocks_t: Optional[torch.Tensor] = None,
    tau_blocks: int = 5,
    seed: int = 0,
) -> dict:
    """Clean unified trajectory optimizer for Stage 65o:
      - `sampler_mode='cem'`: Standard unimodal CEM (K=1 Gaussian, elite mean/std refit, ZERO anchors/prior/GMM).
      - `sampler_mode='gmm_cem'`: Exact Stage 65l/65n GMM-CEM v2 (K=3 soft-EM, symmetric anchors, optional weak prior).
      - `reg_center_mode='zoh'`: Genuine ZOH regularization toward `prev_action_end` (`a_{t-1}`) on BOTH relative
        (`fetch_slide`) AND absolute (`pusht`, `cw_*`) domains, falling back to `brake` ONLY at step 0!
    """
    dev = adapter.dev
    torch.manual_seed(int(seed))
    h_len = int(cfg.horizon)
    l_tail = int(cfg.tail_blocks)
    hard_cap = min(TRAIN_HORIZON_CAP_S65L, int(cfg.max_rollout_blocks))
    assert h_len >= 1 and l_tail >= 0 and (h_len + l_tail) <= hard_cap

    x0 = r_ctx['x0'][0]
    brake_pt = codec.anchor_point_from_state(x0)
    has_prev_act = (prev_action_end is not None)
    has_zoh_anchor = has_prev_act and codec.is_abs
    prev_pt = prev_action_end.to(dev, dtype=torch.float32) if has_prev_act else brake_pt

    a_brake_seq = codec.make_explicit_anchor_seq(x0[None], h_len + l_tail, a_anchor_pt=None)
    a_prev_seq = codec.make_explicit_anchor_seq(x0[None], h_len + l_tail, a_anchor_pt=prev_pt[None]) if has_prev_act else a_brake_seq
    a_zoh_anchor_seq = a_prev_seq if has_zoh_anchor else a_brake_seq

    # Optional weak prior candidates (strictly disabled when n_prior_rollouts==0, e.g., Group 1!)
    prior_knots, prior_mean_knots = None, None
    if prior_policy is not None and goal_blocks_t is not None and int(cfg.n_prior_rollouts) > 0:
        p_codec = prior_codec if prior_codec is not None else codec
        prior_knots = adapter.rollout_closed_loop_prior_knots(
            r_ctx, p_codec, codec, prior_policy, goal_blocks_t, h_len, tau_blocks,
            n_rollouts=int(cfg.n_prior_rollouts), a_anchor_pt=brake_pt,
        )
        prior_mean_knots = prior_knots[0].detach().clone()

    warm_valid = (warm_knots is not None and tuple(warm_knots.shape) == (h_len, codec.n_knots, codec.knot_dim))
    warm_t = warm_knots.to(dev, dtype=torch.float32).clone() if warm_valid else None

    # Resolve unified regularization center `A_reg` in official action space `[-1, 1]`
    zoh_ref_used = False
    if cfg.reg_center_mode == 'none' or float(cfg.reg_lambda) <= 0.0:
        reg_ref_actions = None
    elif cfg.reg_center_mode == 'brake':
        reg_ref_actions = a_brake_seq[:, :h_len]
    elif cfg.reg_center_mode == 'zoh':
        if has_prev_act:
            reg_ref_actions = a_prev_seq[:, :h_len]
            zoh_ref_used = True
        else:
            reg_ref_actions = a_brake_seq[:, :h_len]
    else:
        raise ValueError(f'Unknown reg_center_mode={cfg.reg_center_mode!r}')

    def _eval_unified(out_r: dict, acts: torch.Tensor, knots_or_none: Optional[torch.Tensor]):
        s_phys = score_rollout_fn(out_r, acts, knots_or_none).float()
        reg_c = _compute_unified_action_reg(acts, h_len, reg_ref_actions, cfg.reg_lambda)
        return s_phys - reg_c, s_phys, reg_c

    # Optional explicit physical anchors (Group 2 / C0 ONLY; strictly disabled in Group 1!)
    j_brake, s_brake, r_brake = -float('inf'), -float('inf'), 0.0
    j_zoh, s_zoh, r_zoh = -float('inf'), -float('inf'), 0.0
    if cfg.use_anchors:
        anc_acts = torch.cat([a_brake_seq, a_zoh_anchor_seq], dim=0) if has_zoh_anchor else a_brake_seq
        out_anc = adapter.rollout_candidates(r_ctx, anc_acts)
        j_anc_v, s_anc_v, r_anc_v = _eval_unified(out_anc, anc_acts, None)
        if math.isfinite(float(j_anc_v[0].item())):
            j_brake, s_brake, r_brake = float(j_anc_v[0].item()), float(s_anc_v[0].item()), float(r_anc_v[0].item())
        if has_zoh_anchor and math.isfinite(float(j_anc_v[1].item())):
            j_zoh, s_zoh, r_zoh = float(j_anc_v[1].item()), float(s_anc_v[1].item()), float(r_anc_v[1].item())
        else:
            j_zoh, s_zoh, r_zoh = j_brake, s_brake, r_brake

    sigma0 = codec.default_sigma0(dev)
    best_j, best_s, best_r = -float('inf'), -float('inf'), 0.0
    best_knots = torch.zeros((h_len, codec.n_knots, codec.knot_dim), device=dev, dtype=torch.float32)
    best_a_blk0 = None
    gmm_entropy = 0.0

    if cfg.sampler_mode == 'cem':
        # Standard unimodal Cross-Entropy Method (K=1 diagonal Gaussian, elite mean & std refit)
        cur_mean = warm_t.clone() if (cfg.sampling_center_mode == 'warm' and warm_t is not None) else best_knots.clone()
        cur_std = sigma0[None].expand(h_len, -1, -1).clone()
        best_knots = cur_mean.clone()

        for _it in range(int(cfg.n_iters)):
            mean_k = cur_mean[None].clamp(-1.0, 1.0)
            n_rand = max(8, int(cfg.num_samples) - 1)
            noise = sample_beta_colored_noise(
                1, n_rand, h_len * codec.n_knots, codec.knot_dim, beta=float(cfg.beta), device=dev,
            ).reshape(n_rand, h_len, codec.n_knots, codec.knot_dim)
            k_rand = (cur_mean[None] + cur_std[None] * noise).clamp(-1.0, 1.0)
            all_knots = torch.cat([mean_k, k_rand], dim=0)
            all_actions = codec.decode_knots(all_knots, x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail)

            out = adapter.rollout_candidates(r_ctx, all_actions)
            j_tot, s_tot, r_tot = _eval_unified(out, all_actions, all_knots)
            el_vals, el_idx, n_fin = select_finite_elites_s65d(j_tot, int(cfg.num_elites), largest=True)
            if n_fin == 0:
                continue
            top_v = float(el_vals[0].item())
            top_i = int(el_idx[0].item())
            if top_v > best_j:
                best_j, best_s, best_r = top_v, float(s_tot[top_i].item()), float(r_tot[top_i].item())
                best_knots = all_knots[top_i].clone()
                best_a_blk0 = all_actions[top_i, 0].clone()

            # Standard unweighted CEM elite mean & std refit (with EMA damping)
            el_knots = all_knots[el_idx]
            n_mu = el_knots.mean(dim=0)
            n_sd = (el_knots.var(dim=0, unbiased=False) + 1e-4).sqrt().clamp(cfg.min_std, cfg.max_std)
            cur_mean = (1.0 - cfg.ema_alpha) * cur_mean + cfg.ema_alpha * n_mu
            cur_std = (1.0 - cfg.ema_alpha) * cur_std + cfg.ema_alpha * n_sd

        k_fin_cands = cur_mean[None].clamp(-1.0, 1.0)

    elif cfg.sampler_mode == 'gmm_cem':
        k_comp = max(1, int(cfg.gmm_components))
        g_weights, g_means, g_stds = _init_gmm_components_v2(
            k_comp, h_len, codec, sigma0, warm_t, prior_mean_knots, cfg.sampling_center_mode, dev,
        )
        best_knots = g_means[0].clone()
        dim_flat = float(h_len * codec.n_knots * codec.knot_dim)

        for it in range(int(cfg.n_iters)):
            fixed_knots = [g_means.clamp(-1.0, 1.0)]
            fixed_actions = [codec.decode_knots(fixed_knots[0], x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail)]
            n_fixed = k_comp
            if it == 0 and prior_knots is not None:
                max_p = max(0, min(int(cfg.n_prior_rollouts), int(cfg.num_samples) - n_fixed - 4 * k_comp))
                if max_p > 0:
                    pk_use = prior_knots[:max_p]
                    fixed_knots.append(pk_use)
                    fixed_actions.append(codec.decode_knots(pk_use, x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail))
                    n_fixed += int(pk_use.shape[0])

            n_rand = max(4 * k_comp, int(cfg.num_samples) - n_fixed)
            counts = [max(4, int(round(float(g_weights[m].item()) * n_rand))) for m in range(k_comp)]
            diff_c = n_rand - sum(counts)
            top_m = int(torch.argmax(g_weights).item())
            counts[top_m] = max(4, counts[top_m] + diff_c)

            rand_list = []
            for m, cnt_m in enumerate(counts):
                noise_m = sample_beta_colored_noise(
                    1, cnt_m, h_len * codec.n_knots, codec.knot_dim, beta=float(cfg.beta), device=dev,
                ).reshape(cnt_m, h_len, codec.n_knots, codec.knot_dim)
                rand_list.append((g_means[m:m + 1] + g_stds[m:m + 1] * noise_m).clamp(-1.0, 1.0))
            k_rand = torch.cat(rand_list, dim=0)
            a_rand = codec.decode_knots(k_rand, x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail)
            all_knots = torch.cat(fixed_knots + [k_rand], dim=0)
            all_actions = torch.cat(fixed_actions + [a_rand], dim=0)

            out = adapter.rollout_candidates(r_ctx, all_actions)
            j_tot, s_tot, r_tot = _eval_unified(out, all_actions, all_knots)
            el_vals, el_idx, n_fin = select_finite_elites_s65d(j_tot, int(cfg.num_elites), largest=True)
            if n_fin == 0:
                continue
            top_v, top_i = float(el_vals[0].item()), int(el_idx[0].item())
            if top_v > best_j:
                best_j, best_s, best_r = top_v, float(s_tot[top_i].item()), float(r_tot[top_i].item())
                best_knots = all_knots[top_i].clone()
                best_a_blk0 = all_actions[top_i, 0].clone()

            el_knots = all_knots[el_idx]
            tau_w = max(1e-3, float(el_vals.std(unbiased=False).item()) if int(el_vals.numel()) > 1 else 1e-3)
            w_el = ((el_vals - el_vals.max()) / tau_w).softmax(dim=0)
            diff_em = el_knots[:, None] - g_means[None, :]
            sd_safe = g_stds[None, :].clamp_min(cfg.min_std)
            nll_dim = 0.5 * ((diff_em / sd_safe).pow(2) + 2.0 * sd_safe.log()).sum(dim=(2, 3, 4)) / dim_flat
            log_r = torch.log(g_weights.clamp_min(1e-6))[None, :] - nll_dim
            resp = (log_r / max(0.05, float(cfg.gmm_resp_temp))).softmax(dim=1)
            rw = w_el[:, None] * resp
            mass_k = rw.sum(dim=0)
            w_new = ((1.0 - cfg.ema_alpha) * g_weights + cfg.ema_alpha * mass_k).clamp_min(float(cfg.gmm_min_weight))
            g_weights = w_new / w_new.sum()
            active_m = mass_k > 1e-4
            if active_m.any():
                rw_norm = rw / mass_k.clamp_min(1e-6)[None, :]
                mu_em = (rw_norm[:, :, None, None, None] * el_knots[:, None]).sum(dim=0)
                var_em = (rw_norm[:, :, None, None, None] * (el_knots[:, None] - mu_em[None, :]).pow(2)).sum(dim=0)
                sd_em = (var_em + 1e-4).sqrt().clamp(cfg.min_std, cfg.max_std)
                mask_4d = active_m[:, None, None, None]
                g_means = torch.where(mask_4d, (1.0 - cfg.ema_alpha) * g_means + cfg.ema_alpha * mu_em, g_means)
                g_stds = torch.where(mask_4d, (1.0 - cfg.ema_alpha) * g_stds + cfg.ema_alpha * sd_em, g_stds)
            if k_comp > 1:
                base_sd_ref = sigma0[None].expand(h_len, -1, -1)
                for ci in range(1, k_comp):
                    if any(float((g_means[ci] - g_means[cj]).abs().max().item()) <= 1e-3 for cj in range(ci)):
                        sign = -1.0 if (ci % 2 == 0) else 1.0
                        for pr in (
                            (g_means[0] + sign * 0.35 * base_sd_ref).clamp(-1.0, 1.0),
                            (g_means[0] - sign * 0.35 * base_sd_ref).clamp(-1.0, 1.0),
                            (-0.5 * g_means[0]).clamp(-1.0, 1.0),
                        ):
                            if all(float((pr - g_means[cj]).abs().max().item()) > 1e-3 for cj in range(ci)):
                                g_means[ci] = pr
                                g_stds[ci] = base_sd_ref.clamp(cfg.min_std, cfg.max_std)
                                break
        k_fin_cands = g_means.clamp(-1.0, 1.0)
        gmm_entropy = float(-(g_weights * g_weights.clamp_min(1e-8).log()).sum().item())
    else:
        raise ValueError(f'Unknown sampler_mode={cfg.sampler_mode!r}')

    if best_a_blk0 is None:
        best_a_blk0 = a_brake_seq[0, 0].clone()
    a_fin_cands = codec.decode_knots(k_fin_cands, x0[None], a_anchor_pt=brake_pt[None], tail_blocks=l_tail)
    out_fin = adapter.rollout_candidates(r_ctx, a_fin_cands)
    j_fin_v, s_fin_v, r_fin_v = _eval_unified(out_fin, a_fin_cands, k_fin_cands)
    for ci in range(int(j_fin_v.shape[0])):
        jv = float(j_fin_v[ci].item())
        if math.isfinite(jv) and jv > best_j:
            best_j, best_s, best_r = jv, float(s_fin_v[ci].item()), float(r_fin_v[ci].item())
            best_knots = k_fin_cands[ci].clone()
            best_a_blk0 = a_fin_cands[ci, 0].clone()

    executed_anchor = False
    anchor_kind = 'active'
    if cfg.use_anchors:
        if has_zoh_anchor and j_zoh > j_brake:
            j_anchor, a_anc_blk0, ak = j_zoh, a_zoh_anchor_seq[0, 0], 'zoh'
        else:
            j_anchor, a_anc_blk0, ak = j_brake, a_brake_seq[0, 0], 'brake'
        delta_j = float(best_j - j_anchor) if (math.isfinite(best_j) and math.isfinite(j_anchor)) else float('inf')
        if (not math.isfinite(best_j)) or delta_j <= float(cfg.kappa_gate):
            a_exec = a_anc_blk0
            executed_anchor = True
            anchor_kind = ak
        else:
            a_exec = best_a_blk0
    else:
        a_exec = best_a_blk0

    a_exec_clamped = a_exec.clamp(-1.0, 1.0)
    return dict(
        a_exec=a_exec_clamped,
        a_exec_end_undithered=codec.undither_block_end(a_exec_clamped),
        best_knots=best_knots,
        executed_anchor=executed_anchor,
        anchor_kind=anchor_kind,
        zoh_ref_used=bool(zoh_ref_used),
        j_best=float(best_j),
        s_phys_best=float(best_s),
        reg_cost_best=float(best_r),
        gmm_entropy=gmm_entropy,
        h_eff=h_len,
        l_eff=l_tail,
        total_rollout_blocks=(h_len + l_tail),
    )


# =============================================================================
# 4. Isolated Offline Shared P3 Initializer (9D CW-Compatible, Terminal-Hold TD!)
# =============================================================================

def _ensure_offline_p3_init_s65o(
    dom: str,
    cw_centroid_squeeze: bool,
    offline_steps: int,
    seed: int,
    device: str,
    gpu_uuid: Optional[str] = None,
) -> Path:
    """Train/load isolated Stage 65o offline shared `(W_psi, pi_phi)` under `RES_S65O / 'shared_p3_init'`
    with exact matching codec (9D on CW!), terminal-hold TD (`any_target=False`), AND complete start/end ECC trace!"""
    init_dir = RES_S65O / 'shared_p3_init'
    init_dir.mkdir(parents=True, exist_ok=True)
    cs_tag = 'cw4d' if (cw_centroid_squeeze and dom.startswith('cw_')) else 'cw9d'
    ck_p = init_dir / f'shared_p3_{dom}_{cs_tag}_off{int(offline_steps)}_s{int(seed)}.pt'

    def _valid_init_ckpt(p: Path) -> bool:
        if not p.exists():
            return False
        try:
            d = torch.load(p, map_location='cpu', weights_only=False)
            return (
                int(d.get('offline_steps', -1)) == int(offline_steps)
                and bool(d.get('cw_centroid_squeeze')) == bool(cw_centroid_squeeze)
                and ecc_trace_valid_s65o(d.get('ecc_trace'), expected_final_uuid=d.get('gpu_ref'))
            )
        except Exception:
            return False

    if _valid_init_ckpt(ck_p):
        return ck_p

    lock_p = init_dir / f'.lock_{ck_p.stem}'
    lock_fd = open(lock_p, 'w')
    fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
    try:
        if _valid_init_ckpt(ck_p):
            return ck_p
        dev = torch.device(device)
        init_ecc = []
        anom_p = init_dir / f'ecc_anomaly_init_{ck_p.stem}_pid{os.getpid()}.json'
        ecc_s = resolve_and_assert_cuda_gpu_s65o(
            dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=init_ecc,
            anomaly_save_path=anom_p, context=f'p3_init_start_{dom}',
        )
        init_gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

        torch.manual_seed(int(seed) + 65011 + DOMAIN_TO_ID[dom] * 31)
        rng = np.random.default_rng(int(seed) + 65011 + DOMAIN_TO_ID[dom] * 31)
        codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=cw_centroid_squeeze)
        buf = TermHoldDualBufferS65O(dom, online_ratio=0.0, diluted_single_buf=False)
        eps = _load_stage65_offline_episodes_s65f(dom, max_roots=4096)
        for ep in eps:
            buf.add_offline_episode(ep)
        b0 = buf.sample_mixed_batch(4, codec, rng, dev, n_step=3, her_ratio=0.60)
        state_dim = int(build_goal_state_features_torch(dom, b0['x'], b0['pro'], b0['g']).shape[-1])
        critic = ResidualTerminalValueS65F(dom, state_dim, hid=256).to(dev)
        critic_targ = copy.deepcopy(critic).eval()
        for p in critic_targ.parameters():
            p.requires_grad_(False)
        prior = DistilledPriorPolicyS65F(dom, state_dim, codec.blk_param_dim, hid=256).to(dev)
        use_cg_init = (dev.type == 'cuda')
        opt_c = torch.optim.AdamW(critic.parameters(), lr=3e-4, weight_decay=1e-4, capturable=use_cg_init, foreach=use_cg_init)
        opt_p = torch.optim.AdamW(prior.parameters(), lr=3e-4, weight_decay=1e-4, capturable=use_cg_init, foreach=use_cg_init)
        critic.train()
        prior.train()
        init_cg_upd = None
        for _ in range(int(offline_steps)):
            b = buf.sample_mixed_batch(256, codec, rng, dev, n_step=3, her_ratio=0.60)
            if use_cg_init:
                if init_cg_upd is None:
                    init_cg_upd = CUDAGraphG2CriticPriorUpdaterS65O(
                        dom, critic, critic_targ, prior, opt_c, opt_p, b, any_target=False, lr=3e-4,
                    )
                init_cg_upd.update(b)
            else:
                update_critic_and_prior_any_s65m(dom, critic, critic_targ, prior, opt_c, opt_p, b, any_target=False)

        resolve_and_assert_cuda_gpu_s65o(
            dev, gpu_uuid=init_gpu_ref, event='end', ecc_trace=init_ecc,
            anomaly_save_path=anom_p, context=f'p3_init_end_{dom}',
        )
        tmp_p = ck_p.with_name(f'{ck_p.name}.pid{os.getpid()}.tmp')
        torch.save(dict(
            domain=dom,
            cw_centroid_squeeze=bool(cw_centroid_squeeze),
            state_dim=state_dim,
            blk_param_dim=int(codec.blk_param_dim),
            offline_steps=int(offline_steps),
            seed=int(seed),
            any_target=False,
            gpu_ref=init_gpu_ref,
            ecc_trace=init_ecc,
            critic_state={k: v.detach().cpu() for k, v in critic.state_dict().items()},
            prior_state={k: v.detach().cpu() for k, v in prior.state_dict().items()},
        ), tmp_p)
        os.replace(tmp_p, ck_p)
        print(f'[INIT-OFFLINE-P3-S65O] Built {ck_p} (state_dim={state_dim}, blk_param_dim={codec.blk_param_dim}, ecc_ok=True)', flush=True)
        return ck_p
    finally:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
        lock_fd.close()


# =============================================================================
# 5. Unified Single-Domain P3 Runner (Theme 4c & Theme 5 G1 / G2 / C0)
# =============================================================================

def _run_exact_tail_substeps_s65o(
    env: OfficialEnvS65D, dom: str, ep_s: int, rem_steps: int,
    adapter: Hist6WMAdapterS65N, codec: ActionCodecS65F,
    score_fn_factory, cfg: SolverConfigS65O, prior, dev: torch.device, seed_step: int,
) -> tuple:
    from whatif.stage54.official_envs_s54 import _recv_ipc, _send_ipc
    assert 1 <= int(rem_steps) < BLOCK_STEPS_S59
    if env._proc is not None:
        _send_ipc(env._proc, ('reset', dom, int(ep_s), int(rem_steps)))
        res = _recv_ipc(env._proc)
        obs_raw = {
            k: (int(res[k]) if k == 'n_targets' else np.asarray(res[k], dtype=np.float32))
            for k in ('x', 'proprio', 'role', 'geom', 'parts', 'part_mask', 'ctrl_mask', 'goal_blocks', 'n_targets', 'goal')
        }
    else:
        obs_raw = env.reset(seed=int(ep_s))
    hbuf = RollingHist6BufferS65N(dom, hist_steps=HIST_STEPS_6_S65O)
    hbuf.reset_from_obs(obs_raw)
    obs = hbuf.inject_into_obs(obs_raw)
    gb_t = torch.as_tensor(obs['goal_blocks'].copy(), device=dev, dtype=torch.float32)
    r_ctx = adapter.prepare_root(dom, obs)
    res_s = solve_mpc_s65o(
        adapter, codec, r_ctx, score_fn_factory(r_ctx, gb_t, 0, 0), cfg,
        warm_knots=None, prev_action_end=None, prior_policy=prior, prior_codec=codec,
        goal_blocks_t=gb_t, tau_blocks=1, seed=int(seed_step),
    )
    a_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
    if env._proc is not None:
        _send_ipc(env._proc, ('step', a_np[:int(rem_steps)]))
        _, _, _, _, info = _recv_ipc(env._proc)
        exec_len = int(info.get('exec_len', int(rem_steps)))
        _send_ipc(env._proc, ('reset', dom, int(ep_s), BLOCK_STEPS_S59))
        _recv_ipc(env._proc)
    else:
        old_fs = env.frameskip
        env.frameskip = int(rem_steps)
        try:
            _, _, _, _, _, _, _, exec_len, _, _, _ = env._step_mujoco_once(a_np[:int(rem_steps)])
        finally:
            env.frameskip = old_fs
    return int(exec_len), res_s


def run_p3_one_domain_s65o(
    arm_name: str,
    dom: str,
    ckpt_path: Path = T4_HIST6_CKPT_S65M,
    wm_label: str = 't4_hist6',
    online_native_steps: int = 20000,
    n_eval: int = 32,
    num_samples: int = 128,
    num_elites: int = 16,
    n_iters: int = 4,
    offline_steps: int = 6000,
    gamma_g1: float = 0.95,
    n_heads_g1: int = 5,
    g2_term_win_alpha: float = 0.25,
    seed: int = 6501,
    device: str = 'cuda:0',
    gpu_uuid: Optional[str] = None,
    use_cudagraph: bool = True,
    out_path: Optional[Path] = None,
) -> dict:
    assert arm_name in CTRL_ARMS_S65O, f'Unknown ctrl arm: {arm_name}'
    spec = CTRL_ARMS_S65O[arm_name]
    family = str(spec['family'])
    use_hold_tail = bool(spec['use_hold_tail'])
    reg_center_mode = str(spec['reg_center_mode'])
    reg_lambda = float(spec['reg_lambda'])
    cw_cs = bool(spec['cw_centroid_squeeze'])
    if dom.startswith('cw_'):
        assert cw_cs is False, f'HARD RULE: ALL CausalWorld P3 runs MUST use TRUE 9D (cw_centroid_squeeze=False), got True for {arm_name}/{dom}!'

    dev = torch.device(device)
    RES_S65O.mkdir(parents=True, exist_ok=True)
    CTRL_SHARD_DIR_S65O.mkdir(parents=True, exist_ok=True)
    resume_dir = RES_S65O / 'p3_resume'
    resume_dir.mkdir(parents=True, exist_ok=True)

    run_tag = f'{arm_name}_{wm_label}_{dom}'
    lock_p = resume_dir / f'.lock_{run_tag}_s{int(seed)}'
    lock_fd = open(lock_p, 'w')
    try:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_fd.close()
        raise RuntimeError(f'Another process holds P3 lock for {run_tag}')

    try:
        ecc_trace = []
        ecc_p = RES_S65O / f'ecc_anomaly_p3_{run_tag}_s{int(seed)}_pid{os.getpid()}.json'
        ecc_s = resolve_and_assert_cuda_gpu_s65o(
            dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
            anomaly_save_path=ecc_p, context=f'p3_s65o_start_{run_tag}',
        )
        gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

        eval_manifest = torch.load(DATA_S65 / 'manifest_official_task_s65.pt', map_location='cpu', weights_only=False)
        eval_manifest_sha = _manifest_seeds_sha256_s65d({dom: eval_manifest[dom]}, int(n_eval))
        cg_err_p = RES_S65O / f'cudagraph_error_p3_{run_tag}_s{int(seed)}_pid{os.getpid()}.json'
        use_cg_cuda = bool(use_cudagraph and dev.type == 'cuda')
        adapter = load_wm_adapter_s65o(
            ckpt_path, wm_label=wm_label, expected_dom=dom, seed=seed, device=device,
            use_cudagraph=use_cudagraph, strict_cudagraph=use_cg_cuda, cg_error_save_path=cg_err_p,
        )
        codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=cw_cs)
        if dom.startswith('cw_'):
            assert codec.knot_dim == 9 and codec.blk_param_dim == 18, f'Expected 9D CW codec, got {codec.knot_dim}'

        # Initialize family-specific critic / prior / replay buffer
        torch.manual_seed(int(seed) + 65101 + DOMAIN_TO_ID[dom] * 41)
        rng_pol = np.random.default_rng(int(seed) + 7001 + DOMAIN_TO_ID[dom] * 97)
        prior = None
        opt_p = None
        dual_buf = None
        g1_buf = None
        shared_init_sha = None
        g1_cg_upd: Optional[CUDAGraphG1CriticUpdaterS65O] = None
        g2_cg_upd: Optional[CUDAGraphG2CriticPriorUpdaterS65O] = None

        if family == 'g1_pure_cem_td':
            # Group 1: ZERO Phi, ZERO offline Phi-critic, ZERO AWR prior, pure M=5 multi-head TD critic!
            env_tmp = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
            o_tmp = env_tmp.reset(seed=ONLINE_TRAIN_SEED_BASE_S65D + DOMAIN_TO_ID[dom] * 10000 + 9999)
            env_tmp.close()
            state_dim = int(build_goal_state_features_torch(
                dom,
                torch.from_numpy(o_tmp['x'])[None],
                torch.from_numpy(o_tmp['proprio'])[None],
                torch.from_numpy(o_tmp['goal_blocks'])[None],
            ).shape[-1])
            critic = MultiHeadTerminalValueS65O(dom, state_dim, n_heads=int(n_heads_g1), hid=256).to(dev)
            critic_targ = copy.deepcopy(critic).eval()
            for p in critic_targ.parameters():
                p.requires_grad_(False)
            opt_c = torch.optim.AdamW(
                critic.parameters(), lr=3e-4, weight_decay=1e-4, capturable=use_cg_cuda, foreach=use_cg_cuda,
            )
            g1_buf = OnlineTDReplayBufferS65O(dom)
        else:
            # Group 2 (`g2_phi_termhold`) or Reference (`orig_any_phi`):
            ck_init_p = _ensure_offline_p3_init_s65o(dom, cw_cs, offline_steps, seed, device, gpu_uuid=gpu_ref)
            shared_init_sha = _file_sha256(ck_init_p)
            ck_i = torch.load(ck_init_p, map_location='cpu', weights_only=False)
            critic = ResidualTerminalValueS65F(dom, int(ck_i['state_dim']), hid=256).to(dev)
            critic.load_state_dict(ck_i['critic_state'], strict=True)
            critic_targ = copy.deepcopy(critic).eval()
            for p in critic_targ.parameters():
                p.requires_grad_(False)
            prior = DistilledPriorPolicyS65F(dom, int(ck_i['state_dim']), int(ck_i['blk_param_dim']), hid=256).to(dev)
            prior.load_state_dict(ck_i['prior_state'], strict=True)
            opt_c = torch.optim.AdamW(
                critic.parameters(), lr=3e-4, weight_decay=1e-4, capturable=use_cg_cuda, foreach=use_cg_cuda,
            )
            opt_p = torch.optim.AdamW(
                prior.parameters(), lr=3e-4, weight_decay=1e-4, capturable=use_cg_cuda, foreach=use_cg_cuda,
            )
            dual_buf = (
                TermHoldDualBufferS65O(dom, online_ratio=0.85, diluted_single_buf=False)
                if family == 'g2_phi_termhold'
                else DualEpisodeBufferS65M(dom, online_ratio=0.85, diluted_single_buf=False)
            )
            for ep in _load_stage65_offline_episodes_s65f(dom, max_roots=1024):
                dual_buf.add_offline_episode(ep)

        eval_seeds = set()
        for _e in eval_manifest[dom][:int(n_eval)]:
            if isinstance(_e, dict):
                if 'seed' in _e:
                    eval_seeds.add(int(_e['seed']))
                if isinstance(_e.get('restore_spec'), dict) and 'seed' in _e['restore_spec']:
                    eval_seeds.add(int(_e['restore_spec']['seed']))
            else:
                eval_seeds.add(int(_e))

        on_seed_base = ONLINE_TRAIN_SEED_BASE_S65D + DOMAIN_TO_ID[dom] * 10000
        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
        h_base, l_base_def = P3_HORIZON_TAIL_S65F[dom]
        l_base = int(l_base_def) if use_hold_tail else 0
        target_updates = int(online_native_steps) // BLOCK_STEPS_S59

        is_g1 = (family == 'g1_pure_cem_td')
        use_anchors_arm = (not is_g1)
        sampler_arm = 'cem' if is_g1 else 'gmm_cem'
        n_prior_arm = 0 if is_g1 else 16
        any_target_td = (family == 'orig_any_phi')

        def _make_cfg(h_e: int, l_e: int) -> SolverConfigS65O:
            return SolverConfigS65O(
                horizon=int(h_e), tail_blocks=int(l_e), max_rollout_blocks=TRAIN_HORIZON_CAP_S65L,
                num_samples=int(num_samples), num_elites=int(num_elites), n_iters=int(n_iters), beta=2.0,
                use_anchors=use_anchors_arm, kappa_gate=0.0,
                sampling_center_mode='warm', reg_center_mode=reg_center_mode, reg_lambda=reg_lambda,
                n_prior_rollouts=n_prior_arm, sampler_mode=sampler_arm, gmm_components=(1 if is_g1 else 3),
            )

        def _make_score_fn(r_ctx_cur: dict, gb_t_cur: torch.Tensor, tau_end_cur: int, tau_end_raw_cur: int):
            if family == 'g1_pure_cem_td':
                x0_cur = r_ctx_cur['x0']  # (1, 7, 18)
                p0_cur = r_ctx_cur['p0']  # (1, 24)

                def _score_g1(out_r, _ac, _kn):
                    poses = out_r['pose']      # (P, B, 7, 18)
                    pros = out_r['proprio']    # (P, B, 24)
                    P_sz, B_sz = int(poses.shape[0]), int(poses.shape[1])
                    gb_e = gb_t_cur[None].expand(P_sz, -1, -1)
                    x_prev = x0_cur.expand(P_sz, -1, -1)
                    p_prev = p0_cur.expand(P_sz, -1)
                    disc_sum = torch.zeros((P_sz,), device=dev, dtype=torch.float32)
                    alive = torch.ones((P_sz,), device=dev, dtype=torch.float32)
                    pow_g = 1.0
                    for hi in range(B_sz):
                        x_c = poses[:, hi]
                        p_c = pros[:, hi]
                        r_h, d_h = official_block_reward_and_done_s62_torch(dom, x_prev, x_c, gb_e, p_prev, p_c)
                        disc_sum = disc_sum + pow_g * alive * r_h.float()
                        alive = alive * (1.0 - d_h.float())
                        pow_g *= float(gamma_g1)
                        x_prev, p_prev = x_c, p_c
                    if tau_end_raw_cur > 0:
                        tau_e = torch.full((P_sz,), float(tau_end_cur), device=dev, dtype=torch.float32)
                        v_term = critic.value_plan(poses[:, -1], pros[:, -1], gb_e, tau_e).float()
                        disc_sum = disc_sum + pow_g * alive * v_term
                    return disc_sum
                return _score_g1

            if family == 'g2_phi_termhold':
                x0_cur = r_ctx_cur['x0']
                p0_cur = r_ctx_cur['p0']

                def _score_g2(out_r, _ac, _kn):
                    poses = out_r['pose']
                    pros = out_r['proprio']
                    P_sz, B_sz = int(poses.shape[0]), int(poses.shape[1])
                    gb_e = gb_t_cur[None].expand(P_sz, -1, -1)
                    # Synchronize official early termination boundary (e.g., PushT coverage >= 0.95):
                    # once predicted official done triggers, freeze state & clamp tau_e=0 (ZERO post-done drift/bootstrapping!).
                    x_prev = x0_cur.expand(P_sz, -1, -1)
                    p_prev = p0_cur.expand(P_sz, -1)
                    ever_done = torch.zeros((P_sz,), device=dev, dtype=torch.bool)
                    frozen_x = poses[:, 0]
                    frozen_p = pros[:, 0]
                    pose_eff_l, pro_eff_l = [], []
                    for hi in range(B_sz):
                        x_c = torch.where(ever_done[:, None, None], frozen_x, poses[:, hi])
                        p_c = torch.where(ever_done[:, None], frozen_p, pros[:, hi])
                        _, d_h = official_block_reward_and_done_s62_torch(dom, x_prev, x_c, gb_e, p_prev, p_c)
                        newly_done = (~ever_done) & (d_h > 0.5)
                        frozen_x = torch.where(newly_done[:, None, None], x_c, frozen_x)
                        frozen_p = torch.where(newly_done[:, None], p_c, frozen_p)
                        ever_done = ever_done | newly_done
                        pose_eff_l.append(x_c)
                        pro_eff_l.append(p_c)
                        x_prev, p_prev = x_c, p_c
                    poses_eff = torch.stack(pose_eff_l, dim=1)
                    pros_eff = torch.stack(pro_eff_l, dim=1)

                    m_win = min(2, B_sz)
                    gb_w = gb_e[:, None].expand(-1, m_win, -1, -1)
                    s_win = native_score_s65f(dom, poses_eff[:, -m_win:], gb_w).mean(dim=1)
                    s_end = native_score_s65f(dom, poses_eff[:, -1], gb_e)
                    j_term = 0.70 * s_end + 0.30 * s_win
                    if tau_end_raw_cur <= 0:
                        return j_term
                    tau_e = torch.full((P_sz,), float(tau_end_cur), device=dev, dtype=torch.float32)
                    tau_e_eff = torch.where(ever_done, torch.zeros_like(tau_e), tau_e)
                    w_e = critic.value(poses_eff[:, -1], pros_eff[:, -1], gb_e, tau_e_eff)
                    phi_e = task_potential_s65f(dom, poses_eff[:, -1], gb_e)
                    j_boot = (1.0 - float(g2_term_win_alpha)) * w_e + float(g2_term_win_alpha) * s_win + 0.15 * phi_e
                    return torch.where(ever_done, j_term, j_boot)
                return _score_g2

            # Original Stage 65n `orig_any_phi` (for C0_orig_p3_9d & Theme 4c single-domain reference)
            def _score_orig(out_r, _ac, _kn):
                poses = out_r['pose']
                x_e = poses[:, -1]
                p_e = out_r['proprio'][:, -1]
                gb_e = gb_t_cur[None].expand(x_e.shape[0], -1, -1)
                tau_e = torch.full((x_e.shape[0],), float(tau_end_cur), device=dev, dtype=torch.float32)
                w_e = critic.value(x_e, p_e, gb_e, tau_e)
                s_all = native_score_s65f(dom, poses, gb_e[:, None].expand(-1, poses.shape[1], -1, -1))
                j_val = torch.maximum(w_e, s_all.amax(dim=1))
                if tau_end_raw_cur > 0:
                    phi_all = task_potential_s65f(dom, poses, gb_e[:, None].expand(-1, poses.shape[1], -1, -1))
                    j_val = j_val + 0.15 * phi_all.amax(dim=1)
                return j_val
            return _score_orig

        # Fingerprint & atomic resume support (includes eval_manifest_seeds_sha256 & cross-segment stats!)
        p3_fp = dict(
            arm_name=arm_name, wm_label=wm_label, dom=dom, seed=int(seed),
            family=family, use_hold_tail=use_hold_tail, reg_center_mode=reg_center_mode,
            reg_lambda=reg_lambda, cw_centroid_squeeze=cw_cs,
            ckpt_file_sha256=adapter.ckpt_provenance['file_sha256'],
            ckpt_state_dict_sha256=adapter.ckpt_provenance['state_dict_sha256'],
            shared_init_sha256=shared_init_sha,
            eval_manifest_seeds_sha256=eval_manifest_sha,
            online_native_steps=int(online_native_steps), n_eval=int(n_eval),
            num_samples=int(num_samples), num_elites=int(num_elites), n_iters=int(n_iters),
            gamma_g1=float(gamma_g1), n_heads_g1=int(n_heads_g1), g2_term_win_alpha=float(g2_term_win_alpha),
            source_sha256=_file_sha256(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/ctrl_s65o.py'),
            cuda_graph_source_sha256=_file_sha256(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/cuda_graph_s65o.py'),
        )
        res_p = resume_dir / f'{run_tag}_on{int(online_native_steps)}_s{int(seed)}.resume.pt'

        n_online_steps_exec = 0
        n_online_eps = 0
        n_online_updates = 0
        online_ep_any_curve = []
        prior_wall_sec = 0.0
        max_roll_obs = 0
        max_tail_obs = 0
        zoh_active_cnt, zoh_total_cnt = 0, 0
        prior_cg_segments = []
        prior_hist6_segments = []

        if res_p.exists():
            rk = torch.load(res_p, map_location='cpu', weights_only=False)
            p3_fp_ok, p3_fp_mode = _p3_fingerprint_compatible_s65o(rk.get('resume_fingerprint'), p3_fp)
            if not p3_fp_ok:
                raise RuntimeError(f'Incompatible P3 resume checkpoint {res_p}: fingerprint mismatch ({p3_fp_mode})!')
            r_steps, r_eps, r_upd, r_ecc = _validate_p3_resume_state_s65o(
                rk, dom=dom, online_native_steps=int(online_native_steps),
                target_updates=int(target_updates), has_prior=(prior is not None),
            )
            critic.load_state_dict(rk['critic_state'], strict=True)
            critic_targ.load_state_dict(rk['critic_targ_state'], strict=True)
            opt_c.load_state_dict(rk['opt_c_state'])
            if prior is not None:
                if not isinstance(rk.get('prior_state'), dict) or not isinstance(rk.get('opt_p_state'), dict):
                    raise RuntimeError('P3 resume missing required prior_state or opt_p_state for arm with prior!')
                prior.load_state_dict(rk['prior_state'], strict=True)
                opt_p.load_state_dict(rk['opt_p_state'])
            rng_pol.bit_generator.state = rk['rng_pol_state']
            torch.set_rng_state(rk['torch_cpu_rng_state'])
            if dev.type == 'cuda' and rk.get('torch_cuda_rng_state') is not None:
                torch.cuda.set_rng_state(rk['torch_cuda_rng_state'], device=dev)
            if is_g1:
                for ep_r in rk['online_episodes_buf']:
                    g1_buf.add_episode(ep_r)
            else:
                for ep_r in rk['online_episodes_buf']:
                    dual_buf.add_online_episode(ep_r)
                dual_buf.total_online_samples_drawn = int(rk['total_online_samples_drawn'])
                dual_buf.total_offline_samples_drawn = int(rk['total_offline_samples_drawn'])
            n_online_steps_exec = r_steps
            n_online_eps = r_eps
            n_online_updates = r_upd
            online_ep_any_curve = list(rk['online_ep_any_curve'])
            prior_wall_sec = float(rk.get('cumulative_wall_sec', 0.0))
            max_roll_obs = int(rk.get('max_roll_obs', 0))
            max_tail_obs = int(rk.get('max_tail_obs', 0))
            zoh_active_cnt = int(rk.get('zoh_active_cnt', 0))
            zoh_total_cnt = int(rk.get('zoh_total_cnt', 0))
            prior_cg_segments = list(rk.get('cudagraph_segments', []))
            prior_hist6_segments = list(rk.get('hist6_telemetry_segments', []))
            ecc_trace = r_ecc + ecc_trace
            print(f'[RESUME-P3-S65O {run_tag}] resumed at steps={n_online_steps_exec}/{online_native_steps}', flush=True)

        t0 = time.monotonic()
        try:
            while n_online_steps_exec + BLOCK_STEPS_S59 <= int(online_native_steps):
                ep_s = on_seed_base + n_online_eps
                assert ep_s not in eval_seeds, f'Seed leakage: {ep_s}'
                obs_raw = env.reset(seed=ep_s)
                hbuf = RollingHist6BufferS65N(dom, hist_steps=HIST_STEPS_6_S65O)
                hbuf.reset_from_obs(obs_raw)
                obs = hbuf.inject_into_obs(obs_raw)
                gb_np = obs['goal_blocks'].copy()
                gb_t = torch.as_tensor(gb_np, device=dev, dtype=torch.float32)

                ep_x, ep_p, ep_xn, ep_pn, ep_a, ep_ach, ep_rew, ep_dn, ep_ex = [], [], [], [], [], [], [], [], []
                warm_k, prev_a_end = None, None
                ep_any_on = False

                for bi in range(env.max_steps):
                    if n_online_steps_exec + BLOCK_STEPS_S59 > int(online_native_steps):
                        break
                    tau_rem = env.max_steps - bi
                    h_eff, l_eff = compute_effective_horizon_s65l(h_base, l_base, tau_rem, max_rollout_blocks=TRAIN_HORIZON_CAP_S65L)
                    r_ctx = adapter.prepare_root(dom, obs)
                    tau_end_raw = max(0, tau_rem - h_eff - l_eff)
                    warm_use = codec.pad_warm_knots(warm_k, h_eff)

                    cfg = _make_cfg(h_eff, l_eff)
                    res_s = solve_mpc_s65o(
                        adapter, codec, r_ctx, _make_score_fn(r_ctx, gb_t, tau_end_raw, tau_end_raw), cfg,
                        warm_knots=warm_use, prev_action_end=prev_a_end,
                        prior_policy=prior, prior_codec=codec,
                        goal_blocks_t=gb_t, tau_blocks=tau_rem,
                        seed=65900 + n_online_eps * 500 + bi,
                    )
                    max_roll_obs = max(max_roll_obs, int(res_s['total_rollout_blocks']))
                    max_tail_obs = max(max_tail_obs, int(res_s['l_eff']))
                    zoh_total_cnt += 1
                    if res_s['zoh_ref_used']:
                        zoh_active_cnt += 1

                    a_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
                    prev_a_end = res_s['a_exec_end_undithered'].detach().clone()
                    x_prev_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)

                    obs_n_raw, rew_blk, term, trunc, info = env.step(a_np)
                    ex_len = int(info.get('exec_len', BLOCK_STEPS_S59))
                    if ex_len == BLOCK_STEPS_S59:
                        hbuf.push(obs_n_raw, a_np)
                    obs_n = hbuf.inject_into_obs(obs_n_raw)
                    x_next_t = torch.as_tensor(obs_n['x'], device=dev, dtype=torch.float32)
                    warm_k = codec.shift_warm_knots(res_s['best_knots'], bool(res_s['executed_anchor']), x_prev_t, x_next_t)
                    n_online_steps_exec += ex_len
                    ep_any_on = ep_any_on or bool(info.get('official_substep_any_success', False))

                    ep_x.append(obs['x'].copy())
                    ep_p.append(obs['proprio'].copy())
                    ep_xn.append(obs_n['x'].copy())
                    ep_pn.append(obs_n['proprio'].copy())
                    ep_a.append(a_np.copy())
                    ep_rew.append(float(rew_blk))
                    ep_dn.append(bool(term))
                    ep_ex.append(int(ex_len))
                    if not is_g1:
                        ach = extract_achieved_goal_blocks_torch(dom, torch.from_numpy(obs_n['x'])[None])[0].numpy()
                        ep_ach.append(ach)
                    obs = obs_n
                    if term or trunc:
                        break

                online_ep_any_curve.append(float(ep_any_on))
                if ep_x:
                    if is_g1:
                        g1_buf.add_episode(dict(
                            x=np.stack(ep_x), pro=np.stack(ep_p),
                            x_next=np.stack(ep_xn), pro_next=np.stack(ep_pn),
                            rew=np.asarray(ep_rew, dtype=np.float32),
                            done=np.asarray(ep_dn, dtype=bool),
                            exec_len=np.asarray(ep_ex, dtype=np.int32),
                            goal_blocks=gb_np, T_max=env.max_steps,
                        ))
                        critic.train()
                        n_u_ep = min(len(ep_x), max(0, target_updates - n_online_updates))
                        for _ in range(n_u_ep):
                            b_td = g1_buf.sample_nstep_batch(256, rng_pol, dev, n_step=3, gamma=gamma_g1)
                            if use_cg_cuda:
                                if g1_cg_upd is None:
                                    g1_cg_upd = CUDAGraphG1CriticUpdaterS65O(
                                        critic, critic_targ, opt_c, b_td, lr=3e-4, error_save_path=cg_err_p,
                                    )
                                g1_cg_upd.update(b_td, rng_pol)
                            else:
                                update_multihead_td_critic_s65o(critic, critic_targ, opt_c, b_td, rng_pol)
                            n_online_updates += 1
                        critic.eval()
                    else:
                        dual_buf.add_online_episode(dict(
                            x=np.stack(ep_x), pro=np.stack(ep_p),
                            x_next=np.stack(ep_xn), pro_next=np.stack(ep_pn),
                            a_blk=np.stack(ep_a), achieved_next=np.stack(ep_ach),
                            done=np.asarray(ep_dn, dtype=bool),
                            exec_len=np.asarray(ep_ex, dtype=np.int32),
                            goal_blocks=gb_np, T_max=env.max_steps, has_real_goal=True,
                        ))
                        critic.train()
                        prior.train()
                        n_u_ep = min(len(ep_x), max(0, target_updates - n_online_updates))
                        for _ in range(n_u_ep):
                            b_mix = dual_buf.sample_mixed_batch(256, codec, rng_pol, dev, n_step=3, her_ratio=0.60)
                            if use_cg_cuda:
                                if g2_cg_upd is None:
                                    g2_cg_upd = CUDAGraphG2CriticPriorUpdaterS65O(
                                        dom, critic, critic_targ, prior, opt_c, opt_p, b_mix,
                                        any_target=any_target_td, lr=3e-4, error_save_path=cg_err_p,
                                    )
                                g2_cg_upd.update(b_mix)
                            else:
                                update_critic_and_prior_any_s65m(
                                    dom, critic, critic_targ, prior, opt_c, opt_p, b_mix, any_target=any_target_td,
                                )
                            n_online_updates += 1
                        critic.eval()
                        prior.eval()
                n_online_eps += 1

                if n_online_eps % 25 == 0:
                    resolve_and_assert_cuda_gpu_s65o(
                        dev, gpu_uuid=gpu_ref, event='checkpoint', step=int(n_online_steps_exec), ecc_trace=ecc_trace,
                        anomaly_save_path=ecc_p, context=f'p3_s65o_{run_tag}_ep{n_online_eps}',
                    )
                    tmp_r = res_p.with_name(f'{res_p.name}.pid{os.getpid()}.tmp')
                    torch.save(dict(
                        resume_fingerprint=p3_fp,
                        critic_state={k: v.detach().cpu() for k, v in critic.state_dict().items()},
                        critic_targ_state={k: v.detach().cpu() for k, v in critic_targ.state_dict().items()},
                        prior_state=({k: v.detach().cpu() for k, v in prior.state_dict().items()} if prior is not None else None),
                        opt_c_state=export_portable_opt_state_s65o(opt_c),
                        opt_p_state=(export_portable_opt_state_s65o(opt_p) if opt_p is not None else None),
                        rng_pol_state=rng_pol.bit_generator.state,
                        torch_cpu_rng_state=torch.get_rng_state(),
                        torch_cuda_rng_state=(torch.cuda.get_rng_state(dev) if dev.type == 'cuda' else None),
                        online_episodes_buf=(g1_buf.episodes if is_g1 else dual_buf.online_buf.episodes),
                        total_online_samples_drawn=(0 if is_g1 else int(dual_buf.total_online_samples_drawn)),
                        total_offline_samples_drawn=(0 if is_g1 else int(dual_buf.total_offline_samples_drawn)),
                        n_online_steps_exec=int(n_online_steps_exec),
                        n_online_eps=int(n_online_eps),
                        n_online_updates=int(n_online_updates),
                        online_ep_any_curve=online_ep_any_curve,
                        cumulative_wall_sec=prior_wall_sec + float(time.monotonic() - t0),
                        max_roll_obs=int(max_roll_obs),
                        max_tail_obs=int(max_tail_obs),
                        zoh_active_cnt=int(zoh_active_cnt),
                        zoh_total_cnt=int(zoh_total_cnt),
                        cudagraph_segments=prior_cg_segments + [adapter.cg_engine.stats()],
                        hist6_telemetry_segments=prior_hist6_segments + [adapter.hist_telemetry_summary()],
                        ecc_trace=list(ecc_trace),
                    ), tmp_r)
                    os.replace(tmp_r, res_p)
                    print(
                        f'  [P3-S65O {run_tag}] ep={n_online_eps} steps={n_online_steps_exec}/{online_native_steps} '
                        f'upd={n_online_updates}/{target_updates} tr_any={np.mean(online_ep_any_curve[-25:])*100:.1f}% '
                        f'({(time.monotonic()-t0)/60:.1f}m)',
                        flush=True,
                    )

            # Exact native step completion
            tail_idx = 0
            while n_online_steps_exec < int(online_native_steps):
                rem_sub = int(online_native_steps) - int(n_online_steps_exec)
                ep_s_tail = on_seed_base + n_online_eps + tail_idx
                assert ep_s_tail not in eval_seeds
                h_t, l_t = compute_effective_horizon_s65l(h_base, l_base, 1, max_rollout_blocks=TRAIN_HORIZON_CAP_S65L)
                ex_tail, _ = _run_exact_tail_substeps_s65o(
                    env, dom, ep_s_tail, rem_sub, adapter, codec, _make_score_fn, _make_cfg(h_t, l_t),
                    prior, dev, seed_step=65900 + (n_online_eps + tail_idx) * 500,
                )
                n_online_steps_exec += ex_tail
                tail_idx += 1

            # Finish exact update count
            if n_online_updates < target_updates:
                critic.train()
                if prior is not None:
                    prior.train()
                while n_online_updates < target_updates:
                    if is_g1:
                        b_td = g1_buf.sample_nstep_batch(256, rng_pol, dev, n_step=3, gamma=gamma_g1)
                        if use_cg_cuda:
                            if g1_cg_upd is None:
                                g1_cg_upd = CUDAGraphG1CriticUpdaterS65O(
                                    critic, critic_targ, opt_c, b_td, lr=3e-4, error_save_path=cg_err_p,
                                )
                            g1_cg_upd.update(b_td, rng_pol)
                        else:
                            update_multihead_td_critic_s65o(critic, critic_targ, opt_c, b_td, rng_pol)
                    else:
                        b_mix = dual_buf.sample_mixed_batch(256, codec, rng_pol, dev, n_step=3, her_ratio=0.60)
                        if use_cg_cuda:
                            if g2_cg_upd is None:
                                g2_cg_upd = CUDAGraphG2CriticPriorUpdaterS65O(
                                    dom, critic, critic_targ, prior, opt_c, opt_p, b_mix,
                                    any_target=any_target_td, lr=3e-4, error_save_path=cg_err_p,
                                )
                            g2_cg_upd.update(b_mix)
                        else:
                            update_critic_and_prior_any_s65m(
                                dom, critic, critic_targ, prior, opt_c, opt_p, b_mix, any_target=any_target_td,
                            )
                    n_online_updates += 1
                critic.eval()
                if prior is not None:
                    prior.eval()

            assert int(n_online_steps_exec) == int(online_native_steps)
            assert int(n_online_updates) == int(target_updates)

            # Held-out official evaluation (n_eval=32, ZERO updates during eval, real 6-step rolling history!)
            fin_succ, sub_any, nat_prim, ret_list, anc_rates, plan_ms = [], [], [], [], [], []
            eval_zoh_act, eval_zoh_tot = 0, 0
            for ei, ep_spec in enumerate(eval_manifest[dom][:int(n_eval)]):
                if isinstance(ep_spec, dict) and 'restore_spec' in ep_spec:
                    obs, hbuf = restore_env_with_hist6_s65n(env, dom, ep_spec['restore_spec'])
                else:
                    obs_raw = env.reset(seed=int(ep_spec))
                    hbuf = RollingHist6BufferS65N(dom, hist_steps=HIST_STEPS_6_S65O)
                    hbuf.reset_from_obs(obs_raw)
                    obs = hbuf.inject_into_obs(obs_raw)
                gb_t = torch.as_tensor(obs['goal_blocks'].copy(), device=dev, dtype=torch.float32)
                warm_k, prev_a_end = None, None
                ep_ret, ep_any, ep_fin, ep_frac, ep_max_r = 0.0, False, False, 0.0, 0.0
                ep_anc, ep_blks = 0, 0

                for bi in range(env.max_steps):
                    ep_blks += 1
                    tau_rem = env.max_steps - bi
                    tp0 = time.perf_counter()
                    h_eff, l_eff = compute_effective_horizon_s65l(h_base, l_base, tau_rem, max_rollout_blocks=TRAIN_HORIZON_CAP_S65L)
                    r_ctx = adapter.prepare_root(dom, obs)
                    tau_end_raw = max(0, tau_rem - h_eff - l_eff)
                    warm_use = codec.pad_warm_knots(warm_k, h_eff)

                    cfg = _make_cfg(h_eff, l_eff)
                    res_s = solve_mpc_s65o(
                        adapter, codec, r_ctx, _make_score_fn(r_ctx, gb_t, tau_end_raw, tau_end_raw), cfg,
                        warm_knots=warm_use, prev_action_end=prev_a_end,
                        prior_policy=prior, prior_codec=codec,
                        goal_blocks_t=gb_t, tau_blocks=tau_rem,
                        seed=65700 + ei * 1000 + bi,
                    )
                    plan_ms.append((time.perf_counter() - tp0) * 1000.0)
                    max_roll_obs = max(max_roll_obs, int(res_s['total_rollout_blocks']))
                    max_tail_obs = max(max_tail_obs, int(res_s['l_eff']))
                    eval_zoh_tot += 1
                    if res_s['zoh_ref_used']:
                        eval_zoh_act += 1
                    if res_s['executed_anchor']:
                        ep_anc += 1

                    a_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
                    prev_a_end = res_s['a_exec_end_undithered'].detach().clone()
                    x_prev_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)

                    obs_raw, rew, term, trunc, info = env.step(a_np)
                    if int(info.get('exec_len', BLOCK_STEPS_S59)) == BLOCK_STEPS_S59:
                        hbuf.push(obs_raw, a_np)
                    obs = hbuf.inject_into_obs(obs_raw)
                    x_next_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                    warm_k = codec.shift_warm_knots(res_s['best_knots'], bool(res_s['executed_anchor']), x_prev_t, x_next_t)

                    ep_ret += float(rew)
                    ep_any = ep_any or bool(info.get('official_substep_any_success', False))
                    ep_fin = bool(info.get('official_success', False))
                    ep_frac = float(info.get('official_frac_success', float(ep_fin)))
                    ep_max_r = max(ep_max_r, float(info.get('official_substep_max_reward', ep_frac)))
                    if term or trunc:
                        break
                fin_succ.append(float(ep_fin))
                sub_any.append(float(ep_any))
                ret_list.append(float(ep_ret))
                anc_rates.append(float(ep_anc / max(1, ep_blks)))
                if dom == 'pusht':
                    nat_prim.append(float(ep_max_r))  # PushT target area coverage (NOT IoU!)
                elif dom.startswith('cw_'):
                    nat_prim.append(float(ep_frac))
                else:
                    nat_prim.append(float(ep_fin))
        finally:
            env.close()

        resolve_and_assert_cuda_gpu_s65o(
            dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
            anomaly_save_path=ecc_p, context=f'p3_s65o_end_{run_tag}',
        )

        dom_res = dict(
            n_episodes=len(fin_succ),
            official_substep_any_success_rate=float(np.mean(sub_any)),
            official_final_success_rate=float(np.mean(fin_succ)),
            official_native_primary_score=float(np.mean(nat_prim)),
            official_return_mean=float(np.mean(ret_list)),
            anchor_exec_rate=float(np.mean(anc_rates)),
            zoh_ref_active_rate_online=float(zoh_active_cnt / max(1, zoh_total_cnt)),
            zoh_ref_active_rate_eval=float(eval_zoh_act / max(1, eval_zoh_tot)),
            plan_ms_per_block=float(np.mean(plan_ms)) if plan_ms else 0.0,
            tail_blocks=int(max_tail_obs),
            max_rollout_blocks_observed=int(max_roll_obs),
            online_native_steps=int(n_online_steps_exec),
            online_episodes=int(n_online_eps),
            online_updates=int(n_online_updates),
            online_train_any_rate=float(np.mean(online_ep_any_curve)) if online_ep_any_curve else 0.0,
            hist6_telemetry=adapter.hist_telemetry_summary(),
            wall_sec=prior_wall_sec + float(time.monotonic() - t0),
        )
        out = dict(
            arm_name=arm_name,
            wm_label=wm_label,
            domain=dom,
            protocol=dict(
                protocol='P3_online_closed_loop',
                group=spec['group'],
                family=family,
                description=spec['description'],
                seed=int(seed),
                online_native_steps=int(online_native_steps),
                online_updates=int(target_updates),
                n_eval=int(n_eval),
                num_samples=int(num_samples),
                num_elites=int(num_elites),
                n_iters=int(n_iters),
                sampler_mode=sampler_arm,
                use_anchors=use_anchors_arm,
                kappa_gate=0.0,
                use_hold_tail=use_hold_tail,
                reg_center_mode=reg_center_mode,
                reg_lambda=reg_lambda,
                cw_centroid_squeeze=cw_cs,
                cw_action_space=('end_effector_positions_native_9D' if dom.startswith('cw_') else OFFICIAL_SPEC_S59[dom]['act_dim']),
                codec_knot_dim=int(codec.knot_dim),
                any_target_td=any_target_td,
                gamma_g1=(float(gamma_g1) if is_g1 else None),
                n_heads_g1=(int(n_heads_g1) if is_g1 else None),
                g2_term_win_alpha=(float(g2_term_win_alpha) if family == 'g2_phi_termhold' else None),
                pusht_metric_disclosure='PushT Native score is target area coverage clip(|B cap G|/|G|/0.95, 0, 1), NOT polygon IoU.',
                eval_manifest_seeds_sha256=eval_manifest_sha,
                gpu_ref=gpu_ref,
            ),
            ckpt_provenance=adapter.ckpt_provenance,
            cudagraph_rollout_stats=adapter.cg_engine.stats(),
            cudagraph_abduct_stats=adapter.abduct_cg_engine.stats(),
            cudagraph_critic_opt_stats=(
                g1_cg_upd.stats() if g1_cg_upd is not None else (g2_cg_upd.stats() if g2_cg_upd is not None else None)
            ),
            cudagraph_boundaries=CUDAGRAPH_BOUNDARY_DISCLOSURE_S65O,
            cudagraph_segments=prior_cg_segments + [adapter.cg_engine.stats()],
            hist6_telemetry_segments=prior_hist6_segments + [adapter.hist_telemetry_summary()],
            ecc_trace=ecc_trace,
            metrics=dom_res,
        )
        out_p = out_path if out_path is not None else (CTRL_SHARD_DIR_S65O / f'p3_{run_tag}_on{int(online_native_steps)}_n{int(n_eval)}_s{int(seed)}.json')
        tmp_o = out_p.with_name(f'{out_p.name}.pid{os.getpid()}.tmp')
        dump_strict_json(tmp_o, out)
        os.replace(tmp_o, out_p)
        if res_p.exists():
            res_p.unlink(missing_ok=True)
        cg_r = out['cudagraph_rollout_stats']
        cg_a = out['cudagraph_abduct_stats']
        cg_o = out['cudagraph_critic_opt_stats'] or {}
        print(
            f'[DONE-P3-S65O {run_tag}] Any={dom_res["official_substep_any_success_rate"]*100:5.1f}% '
            f'Fin={dom_res["official_final_success_rate"]*100:5.1f}% Nat={dom_res["official_native_primary_score"]*100:5.1f}% '
            f'Ret={dom_res["official_return_mean"]:+6.2f} Anc={dom_res["anchor_exec_rate"]*100:4.1f}% '
            f'ZOH_act={dom_res["zoh_ref_active_rate_eval"]*100:4.1f}% plan={dom_res["plan_ms_per_block"]:.1f}ms/blk '
            f'CG(roll={cg_r["n_captures"]}/{cg_r["n_replays"]}/fb={cg_r["n_fallbacks"]}, '
            f'abd={cg_a["abduct_captures"]}/{cg_a["abduct_replays"]}/fb={cg_a["abduct_fallbacks"]}, '
            f'opt={cg_o.get("n_captures",0)}/{cg_o.get("n_replays",0)}/fb={cg_o.get("n_fallbacks",0)}) '
            f'({dom_res["wall_sec"]/60:.1f}m)',
            flush=True,
        )
        return out
    finally:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
        lock_fd.close()


# =============================================================================
# 6. Single-Domain P1 & P2 Runners for Theme 4c (Exact Aligned Params k=0, lam=0.02!)
# =============================================================================

def run_sd_p1_s65o(
    dom: str,
    ckpt_path: Path,
    wm_label: str,
    n_episodes: int = 50,
    seed: int = 6501,
    device: str = 'cuda:0',
    gpu_uuid: Optional[str] = None,
    use_cudagraph: bool = True,
    out_path: Optional[Path] = None,
) -> dict:
    dev = torch.device(device)
    RES_S65O.mkdir(parents=True, exist_ok=True)
    ecc_trace = []
    ecc_p = RES_S65O / f'ecc_anomaly_p1_{wm_label}_{dom}_s{int(seed)}_pid{os.getpid()}.json'
    ecc_s = resolve_and_assert_cuda_gpu_s65o(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'p1_s65o_start_{wm_label}_{dom}',
    )
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    manifest = torch.load(DATA_S65E / 'manifest_fork25_50ep_s65e.pt', map_location='cpu', weights_only=False)
    cg_err_p = RES_S65O / f'cudagraph_error_p1_{wm_label}_{dom}_s{int(seed)}_pid{os.getpid()}.json'
    use_cg_cuda = bool(use_cudagraph and dev.type == 'cuda')
    adapter = load_wm_adapter_s65o(
        ckpt_path, wm_label=wm_label, expected_dom=dom, seed=seed, device=device,
        use_cudagraph=use_cudagraph, strict_cudagraph=use_cg_cuda, cg_error_save_path=cg_err_p,
    )
    codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=True)
    env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
    iters_dom = 8 if dom == 'pusht' else 6
    is_tail_dom = dom in ('fetch_slide', 'pusht', 'cw_picking', 'cw_stacking2')
    h_base, l_base = (4, 1) if is_tail_dom else (5, 0)

    t0 = time.monotonic()
    early_s, strict_s, best_r, fin_r, anchor_rate, plan_ms = [], [], [], [], [], []
    try:
        for ep in manifest[dom][:int(n_episodes)]:
            obs, hbuf = restore_env_with_hist6_s65n(env, dom, ep['restore_spec'])
            x_goal_np = ep['x_goal']
            x_goal_t = torch.as_tensor(x_goal_np, device=dev, dtype=torch.float32)
            _, init_d = _subgoal_reached(dom, obs['x'], x_goal_np)
            ever, best_d = False, init_d
            warm_k, prev_a_end = None, None
            ep_anc, n_blks = 0, 0
            for bi in range(10):
                n_blks += 1
                rem = 10 - bi
                tp0 = time.perf_counter()
                h_eff, l_eff = compute_effective_horizon_s65l(h_base, l_base, rem, max_rollout_blocks=TRAIN_HORIZON_CAP_S65L)
                r_ctx = adapter.prepare_root(dom, obs)
                warm_use = codec.pad_warm_knots(warm_k, h_eff)

                def _score_p1(out_r, _ac, _kn):
                    p_end = out_r['pose'][:, -1]
                    s_end = p1_subgoal_potential_s65f(dom, p_end, x_goal_t[None])
                    if out_r['pose'].shape[1] > 1:
                        s_mid = p1_subgoal_potential_s65f(dom, out_r['pose'][:, :-1], x_goal_t[None, None]).mean(dim=1)
                        return 0.85 * s_end + 0.15 * s_mid
                    return s_end

                cfg = CleanACMPCConfigV2(
                    horizon=h_eff, tail_blocks=l_eff, max_rollout_blocks=TRAIN_HORIZON_CAP_S65L,
                    num_samples=300, num_elites=30, n_iters=iters_dom, beta=2.0,
                    use_anchors=True, kappa_gate=0.0,
                    sampling_center_mode='warm', reg_center_mode='brake', reg_lambda=0.02,
                    n_prior_rollouts=0, sampler_mode='gmm_cem', gmm_components=3,
                )
                res_s = solve_clean_ac_mpc_v2(
                    adapter, codec, r_ctx, _score_p1, cfg,
                    warm_knots=warm_use, prev_action_end=prev_a_end,
                    seed=65200 + ep['ep_id'] * 100 + bi,
                )
                plan_ms.append((time.perf_counter() - tp0) * 1000.0)
                a_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
                prev_a_end = res_s['a_exec_end_undithered'].detach().clone()
                if res_s['executed_anchor']:
                    ep_anc += 1
                x_prev_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                obs_raw, _, term, trunc, inf = env.step(a_np)
                if int(inf.get('exec_len', BLOCK_STEPS_S59)) == BLOCK_STEPS_S59:
                    hbuf.push(obs_raw, a_np)
                obs = hbuf.inject_into_obs(obs_raw)
                x_next_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                warm_k = codec.shift_warm_knots(res_s['best_knots'], bool(res_s['executed_anchor']), x_prev_t, x_next_t)
                ok_sub, cur_d = _subgoal_reached(dom, obs['x'], x_goal_np)
                best_d = min(best_d, cur_d)
                ever = ever or ok_sub
                if term or trunc:
                    break
            ok_fin, fin_d = _subgoal_reached(dom, obs['x'], x_goal_np)
            early_s.append(float(ever))
            strict_s.append(float(ok_fin))
            best_r.append(float(100.0 * (1.0 - best_d / max(init_d, 1e-6))))
            fin_r.append(float(100.0 * (1.0 - fin_d / max(init_d, 1e-6))))
            anchor_rate.append(float(ep_anc / max(1, n_blks)))
    finally:
        env.close()

    resolve_and_assert_cuda_gpu_s65o(
        dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'p1_s65o_end_{wm_label}_{dom}',
    )
    out = dict(
        protocol=dict(
            protocol='P1', wm_label=wm_label, domain=dom, seed=int(seed),
            n_episodes=int(n_episodes), num_samples=300, num_elites=30, n_iters=iters_dom,
            kappa_gate=0.0, reg_lambda=0.02, use_anchors=True, cw_centroid_squeeze=True,
            note='Standard P1 protocol matching Stage 65n multi-domain P1 for controlled WM comparison.',
            gpu_ref=gpu_ref,
        ),
        ckpt_provenance=adapter.ckpt_provenance,
        cudagraph_rollout_stats=adapter.cg_engine.stats(),
        cudagraph_abduct_stats=adapter.abduct_cg_engine.stats(),
        cudagraph_boundaries=CUDAGRAPH_BOUNDARY_DISCLOSURE_S65O,
        ecc_trace=ecc_trace,
        metrics=dict(
            n_episodes=len(early_s),
            early_stop_subgoal_success=float(np.mean(early_s)),
            strict_final_subgoal_success=float(np.mean(strict_s)),
            best_dist_reduction_pct=float(np.mean(best_r)),
            final_dist_reduction_pct=float(np.mean(fin_r)),
            anchor_exec_rate=float(np.mean(anchor_rate)),
            plan_ms_per_block=float(np.mean(plan_ms)) if plan_ms else 0.0,
            hist6_telemetry=adapter.hist_telemetry_summary(),
            wall_sec=float(time.monotonic() - t0),
        ),
    )
    out_p = out_path if out_path is not None else (CTRL_SHARD_DIR_S65O / f'p1_{wm_label}_{dom}_ep{int(n_episodes)}_s{int(seed)}.json')
    tmp_p = out_p.with_name(f'{out_p.name}.pid{os.getpid()}.tmp')
    dump_strict_json(tmp_p, out)
    os.replace(tmp_p, out_p)
    cg_r, cg_a = out['cudagraph_rollout_stats'], out['cudagraph_abduct_stats']
    print(
        f'[DONE-P1-SD-S65O {wm_label}/{dom}] Early={out["metrics"]["early_stop_subgoal_success"]*100:.1f}% '
        f'Strict={out["metrics"]["strict_final_subgoal_success"]*100:.1f}% plan={out["metrics"]["plan_ms_per_block"]:.1f}ms/blk '
        f'CG(roll={cg_r["n_captures"]}/{cg_r["n_replays"]}/fb={cg_r["n_fallbacks"]}, '
        f'abd={cg_a["abduct_captures"]}/{cg_a["abduct_replays"]}/fb={cg_a["abduct_fallbacks"]})',
        flush=True,
    )
    return out


@torch.no_grad()
def fit_or_load_sd_p2_calib_s65o(
    adapter: Hist6WMAdapterS65N,
    dom: str,
    seed: int = 6501,
    gpu_uuid: Optional[str] = None,
) -> tuple:
    """Strictly isolated Stage 65o single-domain P2 val calibration under `RES_S65O / 'calib'` (NEVER writes to Stage 65n!)."""
    cal_dir = RES_S65O / 'calib'
    cal_dir.mkdir(parents=True, exist_ok=True)
    sd_short = adapter.ckpt_provenance['state_dict_sha256'][:12]
    cal_p = cal_dir / f'p2_val_calib_sd196k_{dom}_{sd_short}_s{int(seed)}.json'
    lock_p = cal_dir / f'.lock_p2_val_calib_sd196k_{dom}_{sd_short}_s{int(seed)}'
    val_sha = _file_sha256(DATA_S65 / f'{dom}_val.pt')
    expected_fp = dict(
        domain=dom,
        ckpt_file_sha256=adapter.ckpt_provenance['file_sha256'],
        ckpt_state_dict_sha256=adapter.ckpt_provenance['state_dict_sha256'],
        seed=int(seed),
        protocol='stage65f_canonical_max256_sample128_pool16_single_domain',
        max_val_roots=256,
        max_res_per_class=128,
        min_class_samples=16,
        val_file_sha256=val_sha,
    )
    oi, ei = _domain_obj_ee_slots(dom)
    dims = list(_active_pos_dims_s65d(dom))

    def _valid_sd_cal(c: dict) -> bool:
        if not isinstance(c, dict) or c.get('calib_fingerprint') != expected_fp:
            return False
        if not ecc_trace_valid_s65o(c.get('ecc_trace'), expected_final_uuid=c.get('fit_gpu_ref')):
            return False
        entry = c.get('per_domain', {}).get(dom)
        if not isinstance(entry, dict):
            return False
        for rk in ('eps_contact', 'eps_nocontact'):
            arr = np.asarray(entry.get(rk, []), dtype=np.float32)
            if arr.ndim != 3 or arr.shape[0] < 16 or arr.shape[1] != len(oi) or arr.shape[2] != len(dims) or not np.isfinite(arr).all():
                return False
        return True

    with lock_p.open('w') as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if cal_p.exists():
            raw_b = cal_p.read_bytes()
            c_old = json.loads(raw_b.decode('utf-8'))
            if _valid_sd_cal(c_old):
                return c_old, str(cal_p), hashlib.sha256(raw_b).hexdigest()

        fit_ecc = []
        anom_p = cal_dir / f'ecc_anomaly_sd_calib_{dom}_s{int(seed)}_pid{os.getpid()}.json'
        ecc_s = resolve_and_assert_cuda_gpu_s65o(
            adapter.dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=fit_ecc,
            anomaly_save_path=anom_p, context=f'sd_p2_calib_start_{dom}',
        )
        fit_gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

        val_all = load_split_all8_s65('val')
        val_al, _ = align_split_hist_for_model_s65m({dom: val_all[dom]}, HIST_STEPS_6_S65O)
        d = val_al[dom]
        n = min(int(len(d['domain_id'])), 256)
        pose_all, ep_all = [], []
        for lo in range(0, n, 64):
            hi = min(n, lo + 64)
            b = {
                k: d[k][lo:hi].to(adapter.dev)
                for k in ('ent_hist', 'pro_hist', 'act_hist_node', 'hist_valid', 'a_node_seq', 'role', 'parts', 'part_mask', 'domain_id')
                if k in d
            }
            b['a_node_seq'] = b['a_node_seq'][:, :, 0:1]
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(adapter.dev.type == 'cuda'), cache_enabled=False):
                out = adapter.raw.forward_batch(b, gate_soft=0.25, gate_warmup=False, return_inv=False)
            pose_all.append(out['pose'][:, :, 0].float().cpu())
            ep_key = 'e_prob_max' if 'e_prob_max' in out else 'e_prob'
            ep_all.append(out[ep_key][:, :, 0].float().cpu())
        pose_h1 = torch.cat(pose_all, dim=0)
        ep_h1 = torch.cat(ep_all, dim=0)
        p_true_all = d['ent_fut'][:n, :, 0, oi][:, :, :, dims].float()
        vs_all = d['valid_step_fut'][:n, :, 0] > 0.5
        err_c, err_n = [], []
        for i in range(n):
            p_hat, p_true, vs = pose_h1[i, :, oi][:, :, dims], p_true_all[i], vs_all[i]
            for k in range(3):
                if not bool(vs[k]):
                    continue
                res_k = (p_true[k] - p_hat[k]).numpy()
                pred_c = float(ep_h1[i, k][oi][:, ei].max().item()) > 0.15
                (err_c if pred_c else err_n).append(res_k)
        all_e = err_c + err_n
        assert len(all_e) >= 16, f'{dom}: insufficient validation residuals ({len(all_e)})!'
        if len(err_c) < 16:
            err_c = all_e
        if len(err_n) < 16:
            err_n = all_e
        rng = np.random.default_rng(6501 + DOMAIN_TO_ID[dom])
        ic = rng.choice(len(err_c), size=min(128, len(err_c)), replace=False)
        in_ = rng.choice(len(err_n), size=min(128, len(err_n)), replace=False)

        resolve_and_assert_cuda_gpu_s65o(
            adapter.dev, gpu_uuid=fit_gpu_ref, event='end', ecc_trace=fit_ecc,
            anomaly_save_path=anom_p, context=f'sd_p2_calib_end_{dom}',
        )
        cal_obj = dict(
            calib_fingerprint=expected_fp,
            ckpt_provenance=adapter.ckpt_provenance,
            fit_gpu_ref=fit_gpu_ref,
            ecc_trace=fit_ecc,
            per_domain={
                dom: dict(
                    n_val_roots=n,
                    n_val_contact=int(len(err_c)),
                    n_val_nocontact=int(len(err_n)),
                    eps_contact=np.stack([err_c[j] for j in ic], axis=0).tolist(),
                    eps_nocontact=np.stack([err_n[j] for j in in_], axis=0).tolist(),
                ),
            },
        )
        tmp_c = cal_p.with_name(f'{cal_p.name}.pid{os.getpid()}.tmp')
        dump_strict_json(tmp_c, cal_obj)
        os.replace(tmp_c, cal_p)
        raw_b = cal_p.read_bytes()
        return json.loads(raw_b.decode('utf-8')), str(cal_p), hashlib.sha256(raw_b).hexdigest()


def run_sd_p2_s65o(
    dom: str,
    ckpt_path: Path,
    wm_label: str,
    n_events: int = 48,
    seed: int = 6501,
    device: str = 'cuda:0',
    gpu_uuid: Optional[str] = None,
    use_cudagraph: bool = True,
    out_path: Optional[Path] = None,
) -> dict:
    """Theme 4c Single-Domain P2 Runner (aligned params kappa=0.0, reg_lambda=0.02, isolated RES_S65O/calib)."""
    dev = torch.device(device)
    RES_S65O.mkdir(parents=True, exist_ok=True)
    ecc_trace = []
    ecc_p = RES_S65O / f'ecc_anomaly_p2_{wm_label}_{dom}_s{int(seed)}_pid{os.getpid()}.json'
    ecc_s = resolve_and_assert_cuda_gpu_s65o(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'p2_sd_start_{wm_label}_{dom}',
    )
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    manifest = torch.load(DATA_S65 / 'manifest_cf_rewind_s65.pt', map_location='cpu', weights_only=False)
    cg_err_p = RES_S65O / f'cudagraph_error_p2_{wm_label}_{dom}_s{int(seed)}_pid{os.getpid()}.json'
    use_cg_cuda = bool(use_cudagraph and dev.type == 'cuda')
    adapter = load_wm_adapter_s65o(
        ckpt_path, wm_label=wm_label, expected_dom=dom, seed=seed, device=device,
        use_cudagraph=use_cudagraph, strict_cudagraph=use_cg_cuda, cg_error_save_path=cg_err_p,
    )
    calib, calib_src, calib_sha = fit_or_load_sd_p2_calib_s65o(adapter, dom, seed=seed, gpu_uuid=gpu_ref)

    t0 = time.monotonic()
    codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=True)
    full_cohort = manifest[dom]
    cohort_std_np = _compute_cohort_factual_std_s65d(dom, full_cohort)
    oi, ei = _domain_obj_ee_slots(dom)
    dims = list(_active_pos_dims_s65d(dom))
    cohort_std_t = torch.as_tensor(cohort_std_np, device=dev, dtype=torch.float32).view(len(oi), len(dims))
    eps_c = torch.as_tensor(calib['per_domain'][dom]['eps_contact'], device=dev, dtype=torch.float32)
    eps_n = torch.as_tensor(calib['per_domain'][dom]['eps_nocontact'], device=dev, dtype=torch.float32)
    env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)

    def _make_p2_scorer(x_goal_t: torch.Tensor):
        g_pos = x_goal_t[oi][:, dims]

        def _score_p2(out_r, _ac, _kn):
            p_hat = out_r['pose'][:, -1, oi][:, :, dims]
            diff = (p_hat - g_pos[None]) / cohort_std_t[None]
            rms = diff.pow(2).mean(dim=(-1, -2)).sqrt()
            ep_x = out_r['e_prob_max'][:, -1] if out_r['e_prob_max'] is not None else None
            is_c = (
                (ep_x[:, oi][:, :, ei].amax(dim=(-1, -2)) > 0.15)
                if ep_x is not None
                else (torch.cdist(out_r['pose'][:, -1, oi, :3], out_r['pose'][:, -1, ei, :3]).amin(dim=(-1, -2)) < 0.65)
            )
            d_c = (p_hat[:, None] + eps_c[None] - g_pos[None, None]) / cohort_std_t[None, None]
            p_c = (d_c.pow(2).mean(dim=(-1, -2)).sqrt() < 0.2).float().mean(dim=1)
            d_n = (p_hat[:, None] + eps_n[None] - g_pos[None, None]) / cohort_std_t[None, None]
            p_n = (d_n.pow(2).mean(dim=(-1, -2)).sqrt() < 0.2).float().mean(dim=1)
            return torch.where(is_c, p_c, p_n) - 0.02 * rms.clamp_max(5.0)
        return _score_p2

    def _zoh_end(hbuf_c: RollingHist6BufferS65N):
        if codec.is_abs:
            la = hbuf_c.last_raw_action_block()
            if la is not None:
                return codec.undither_block_end(torch.as_tensor(la, device=dev, dtype=torch.float32))
        return None

    cfg_h1 = CleanACMPCConfigV2(
        horizon=1, tail_blocks=0, max_rollout_blocks=TRAIN_HORIZON_CAP_S65L,
        num_samples=256, num_elites=32, n_iters=4, beta=2.0,
        use_anchors=True, kappa_gate=0.0,
        sampling_center_mode='warm', reg_center_mode='brake', reg_lambda=0.02,
        n_prior_rollouts=0, sampler_mode='gmm_cem', gmm_components=3,
    )
    init_nt, os_std, os_comp, os_anc = [], [], [], []
    t16_att_std, t16_att_comp = [[], [], []], [[], [], []]
    t16_any3, t16_anc, t17_std, t17_comp, t17_anc, plan_ms = [], [], [], [], [], []
    try:
        for ev in full_cohort[:int(n_events)]:
            x_g1_np = ev['x_goal_h1']
            scorer = _make_p2_scorer(torch.as_tensor(x_g1_np, device=dev, dtype=torch.float32))

            obs0, hbuf0 = restore_env_with_hist6_s65n(env, dom, ev['restore_spec'])
            init_nt.append(bool(_rms_std_dist_s65d(dom, obs0['x'], x_g1_np, cohort_std_np) >= 0.2))
            tp0 = time.perf_counter()
            r_ctx = adapter.prepare_root(dom, obs0)
            res1 = solve_clean_ac_mpc_v2(adapter, codec, r_ctx, scorer, cfg_h1, prev_action_end=_zoh_end(hbuf0), seed=65300 + ev['event_id'] * 13)
            plan_ms.append((time.perf_counter() - tp0) * 1000.0)
            o1, _, _, _, inf1 = env.step(res1['a_exec'].cpu().numpy().astype(np.float32))
            os_std.append(float(_rms_std_dist_s65d(dom, o1['x'], x_g1_np, cohort_std_np) < 0.2))
            os_comp.append(int(inf1.get('exec_len', 5)) == BLOCK_STEPS_S59)
            os_anc.append(float(res1['executed_anchor']))

            prev_a, prev_o, any_ok = None, None, False
            for att in range(3):
                obs_r, hbuf_r = restore_env_with_hist6_s65n(env, dom, ev['restore_spec'])
                r_ctx_r = adapter.prepare_root(dom, obs_r)
                if att >= 1 and prev_a is not None and prev_o is not None:
                    r_ctx_r = adapter.apply_f1_prime_retry_reabduction_s65n(r_ctx_r, prev_a, prev_o)
                res_a = solve_clean_ac_mpc_v2(adapter, codec, r_ctx_r, scorer, cfg_h1, prev_action_end=_zoh_end(hbuf_r), seed=65400 + ev['event_id'] * 31 + att * 97)
                t16_anc.append(float(res_a['executed_anchor']))
                a_np = res_a['a_exec'].cpu().numpy().astype(np.float32)
                o_a, _, _, _, inf_a = env.step(a_np)
                ok = bool(_rms_std_dist_s65d(dom, o_a['x'], x_g1_np, cohort_std_np) < 0.2)
                comp = (int(inf_a.get('exec_len', 5)) == BLOCK_STEPS_S59)
                t16_att_std[att].append(float(ok))
                t16_att_comp[att].append(comp)
                any_ok = any_ok or ok
                prev_a, prev_o = (a_np, o_a) if comp else (None, None)
            t16_any3.append(float(any_ok))

            obs_t, hbuf_t = restore_env_with_hist6_s65n(env, dom, ev['restore_spec'])
            prev_t = _zoh_end(hbuf_t)
            st_cnt, blk_cnt = 0, 0
            for st_i in range(3):
                r_ctx_t = adapter.prepare_root(dom, obs_t)
                res_t = solve_clean_ac_mpc_v2(adapter, codec, r_ctx_t, scorer, cfg_h1, prev_action_end=prev_t, seed=65500 + ev['event_id'] * 43 + st_i * 7)
                t17_anc.append(float(res_t['executed_anchor']))
                a_t = res_t['a_exec'].cpu().numpy().astype(np.float32)
                prev_t = res_t['a_exec_end_undithered'].detach().clone()
                oraw, _, tmr, trr, infr = env.step(a_t)
                ex_t = int(infr.get('exec_len', 5))
                if ex_t == BLOCK_STEPS_S59:
                    hbuf_t.push(oraw, a_t)
                obs_t = hbuf_t.inject_into_obs(oraw)
                st_cnt += ex_t
                blk_cnt += 1
                if tmr or trr:
                    break
            t17_std.append(float(_rms_std_dist_s65d(dom, obs_t['x'], x_g1_np, cohort_std_np) < 0.2))
            t17_comp.append(blk_cnt == 3 and st_cnt == 15)
    finally:
        env.close()

    resolve_and_assert_cuda_gpu_s65o(
        dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'p2_sd_end_{wm_label}_{dom}',
    )
    nt_idx = [i for i, f in enumerate(init_nt) if f]
    dom_rec = dict(
        n_events=len(os_std),
        n_nontrivial_init=len(nt_idx),
        oneshot=_agg_comp(os_std, os_comp),
        oneshot_nontrivial=_agg_comp([os_std[i] for i in nt_idx], [os_comp[i] for i in nt_idx]) if nt_idx else None,
        oneshot_anchor_rate=float(np.mean(os_anc)),
        t16_att1=_agg_comp(t16_att_std[0], t16_att_comp[0]),
        t16_att2=_agg_comp(t16_att_std[1], t16_att_comp[1]),
        t16_att3=_agg_comp(t16_att_std[2], t16_att_comp[2]),
        t16_att1_all=float(np.mean(t16_att_std[0])),
        t16_att2_all=float(np.mean(t16_att_std[1])),
        t16_att3_all=float(np.mean(t16_att_std[2])),
        t16_att3_minus_att1=float(np.mean(t16_att_std[2]) - np.mean(t16_att_std[0])),
        t16_any3_all=float(np.mean(t16_any3)),
        t16_anchor_rate=float(np.mean(t16_anc)),
        t17=_agg_comp(t17_std, t17_comp),
        t17_anchor_rate=float(np.mean(t17_anc)),
        plan_ms_per_block=float(np.mean(plan_ms)) if plan_ms else 0.0,
        hist6_telemetry=adapter.hist_telemetry_summary(),
        wall_sec=float(time.monotonic() - t0),
    )
    out = dict(
        protocol=dict(
            protocol='P2', wm_label=wm_label, domain=dom, seed=int(seed),
            n_events=int(n_events), kappa_gate=0.0, reg_lambda=0.02, use_anchors=True, rolling_t17=True,
            cw_centroid_squeeze=True, codec_knot_dim=int(codec.knot_dim),
            calib_source=calib_src, calib_file_sha256=calib_sha,
            note='Standard P2 protocol matching Stage 65o aligned multi-domain P2 (isolated RES_S65O/calib).',
            gpu_ref=gpu_ref,
        ),
        ckpt_provenance=adapter.ckpt_provenance,
        cudagraph_rollout_stats=adapter.cg_engine.stats(),
        cudagraph_abduct_stats=adapter.abduct_cg_engine.stats(),
        cudagraph_boundaries=CUDAGRAPH_BOUNDARY_DISCLOSURE_S65O,
        ecc_trace=ecc_trace,
        summary=dict(
            oneshot_complete=dom_rec['oneshot']['complete_only'],
            t16_att1_all=dom_rec['t16_att1_all'],
            t16_att2_all=dom_rec['t16_att2_all'],
            t16_att3_all=dom_rec['t16_att3_all'],
            t16_any3_all=dom_rec['t16_any3_all'],
            t17_complete=dom_rec['t17']['complete_only'],
        ),
        per_domain={dom: dom_rec},
    )
    out_p = out_path if out_path is not None else (CTRL_SHARD_DIR_S65O / f'p2_{wm_label}_{dom}_ev{int(n_events)}_s{int(seed)}.json')
    tmp_p = out_p.with_name(f'{out_p.name}.pid{os.getpid()}.tmp')
    dump_strict_json(tmp_p, out)
    os.replace(tmp_p, out_p)
    cg_r, cg_a = out['cudagraph_rollout_stats'], out['cudagraph_abduct_stats']
    print(
        f'[DONE-P2-SD-S65O {wm_label}/{dom}] 1S={dom_rec["oneshot"]["complete_only"]*100:.1f}% '
        f'T16(a1/a2/a3)={dom_rec["t16_att1_all"]*100:.1f}/{dom_rec["t16_att2_all"]*100:.1f}/{dom_rec["t16_att3_all"]*100:.1f}% '
        f'T17={dom_rec["t17"]["complete_only"]*100:.1f}% plan={dom_rec["plan_ms_per_block"]:.1f}ms/blk '
        f'CG(roll={cg_r["n_captures"]}/{cg_r["n_replays"]}/fb={cg_r["n_fallbacks"]}, '
        f'abd={cg_a["abduct_captures"]}/{cg_a["abduct_replays"]}/fb={cg_a["abduct_fallbacks"]}, '
        f'posthoc={cg_a["posthoc_captures"]}/{cg_a["posthoc_replays"]}/fb={cg_a["posthoc_fallbacks"]})',
        flush=True,
    )
    return out


# =============================================================================
# 7. Comprehensive Pre-Launch Verification (`verify_ctrl_s65o`)
# =============================================================================

def verify_ctrl_s65o(device: str = 'cuda:0', gpu_uuid: Optional[str] = None, seed: int = 6501) -> dict:
    """Verify CW 9D codec, Group 1, Group 2 (including PushT early-termination Bellman boundary & HER semantics!),
    single-domain ckpt identity lock, ALL 9 arms (`C0`, `G1_*`, `G2_*`), ZOH non-noop on FetchSlide/PushT/CW,
    isolated offline init ECC trace, and CUDA Graph rollout parity!"""
    dev = torch.device(device)
    ecc_trace = []
    ecc_p = RES_S65O / f'ecc_anomaly_verify_ctrl_s65o_pid{os.getpid()}.json'
    ecc_s = resolve_and_assert_cuda_gpu_s65o(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context='verify_ctrl_s65o_start',
    )
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    # Unit check 1: Single-domain checkpoint identity lock (ALL 4 switches including strict finite abduct_loss_weight==1.0!)
    mock_valid_ck = dict(
        arm_name='s65o_sd196k_pusht_20k',
        spec=dict(domains=['pusht'], data_mode='sd196k_single', abduct_loss_weight=1.0),
        resume_fingerprint=dict(abduct_loss_weight=1.0),
        n_train_roots=TOTAL_SD196K_ROOTS_PER_DOM,
        steps=20000, actual_optimizer_updates=20000, seed=int(seed),
        model_cfg=dict(_REQUIRED_SD_MODEL_CFG_S65O),
        gpu_ref=gpu_ref,
        ecc_trace=[dict(ecc_s, event='start'), dict(ecc_s, event='end')],
    )
    lock_ok = _assert_single_domain_ckpt_lock_s65o(mock_valid_ck, 'pusht', int(seed), 2371724)
    assert lock_ok['verified'] is True and lock_ok['abduct_loss_weight'] == 1.0
    # Exhaustive B1 rejection matrix (itemized & saved to verify_ctrl_s65o.json!):
    bad_sd_cases = [
        ('wrong_domain', mock_valid_ck, 'cw_pushing'),
        ('abduct_weight_zero_both', dict(mock_valid_ck, spec=dict(domains=['pusht'], data_mode='sd196k_single', abduct_loss_weight=0.0), resume_fingerprint=dict(abduct_loss_weight=0.0)), 'pusht'),
        ('spec_missing_abduct_weight', dict(mock_valid_ck, spec=dict(domains=['pusht'], data_mode='sd196k_single')), 'pusht'),
        ('fp_missing_abduct_weight', dict(mock_valid_ck, resume_fingerprint=dict()), 'pusht'),
        ('fp_abduct_weight_tampered_zero', dict(mock_valid_ck, resume_fingerprint=dict(abduct_loss_weight=0.0)), 'pusht'),
        ('spec_abduct_weight_bool_true', dict(mock_valid_ck, spec=dict(domains=['pusht'], data_mode='sd196k_single', abduct_loss_weight=True)), 'pusht'),
        ('fp_abduct_weight_bool_true', dict(mock_valid_ck, resume_fingerprint=dict(abduct_loss_weight=True)), 'pusht'),
        ('spec_abduct_weight_nan', dict(mock_valid_ck, spec=dict(domains=['pusht'], data_mode='sd196k_single', abduct_loss_weight=float('nan'))), 'pusht'),
        ('fp_abduct_weight_nan', dict(mock_valid_ck, resume_fingerprint=dict(abduct_loss_weight=float('nan'))), 'pusht'),
        ('spec_abduct_weight_inf', dict(mock_valid_ck, spec=dict(domains=['pusht'], data_mode='sd196k_single', abduct_loss_weight=float('inf'))), 'pusht'),
        ('spec_abduct_weight_near_one_plus_eps', dict(mock_valid_ck, spec=dict(domains=['pusht'], data_mode='sd196k_single', abduct_loss_weight=1.0000000000001)), 'pusht'),
        ('fp_abduct_weight_near_one_minus_eps', dict(mock_valid_ck, resume_fingerprint=dict(abduct_loss_weight=0.9999999999999)), 'pusht'),
        ('spec_abduct_weight_string', dict(mock_valid_ck, spec=dict(domains=['pusht'], data_mode='sd196k_single', abduct_loss_weight='1.0')), 'pusht'),
    ]
    b1_sd_lock_rejections = {}
    for c_name, b_ck, b_dom in bad_sd_cases:
        try:
            _assert_single_domain_ckpt_lock_s65o(b_ck, b_dom, int(seed), 2371724)
            raise AssertionError(f'Expected ValueError SD lock rejection for case={c_name}')
        except ValueError as exc:
            b1_sd_lock_rejections[c_name] = dict(rejected=True, error_type=type(exc).__name__, message=str(exc))

    # Unit check 1b: Strict P3 resume ECC + per-block exec_len + optimizer step + prior state validator!
    mock_ep_fs = dict(
        x=np.zeros((50, N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32),
        done=np.zeros((50,), dtype=bool),
        exec_len=np.full((50,), BLOCK_STEPS_S59, dtype=np.int32),
    )
    valid_opt_250 = dict(state={0: dict(step=torch.tensor(250.0))}, param_groups=[{}])
    valid_rk = dict(
        n_online_steps_exec=1250, n_online_eps=5, n_online_updates=250,
        online_episodes_buf=[mock_ep_fs] * 5,
        critic_state={'w': torch.zeros(1)},
        critic_targ_state={'w': torch.zeros(1)},
        prior_state={'w': torch.zeros(1)},
        opt_c_state=valid_opt_250,
        opt_p_state=valid_opt_250,
        ecc_trace=[dict(ecc_s, event='start'), dict(ecc_s, event='checkpoint', step=1250)],
    )
    _validate_p3_resume_state_s65o(valid_rk, dom='fetch_slide', online_native_steps=20000, target_updates=4000, has_prior=True)
    # PushT early-term partial blocks: 5 eps x 10 blocks = 50 blocks; final blocks (1,1,1,2,2) -> 45*5 + 7 = 232 steps!
    pt_ep_early = lambda last_el: dict(
        x=np.zeros((10, N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32),
        done=np.array([False] * 9 + [last_el < 5], dtype=bool),
        exec_len=np.array([5] * 9 + [last_el], dtype=np.int32),
    )
    valid_opt_50 = dict(state={0: dict(step=torch.tensor(50.0))}, param_groups=[{}])
    valid_rk_pt = dict(
        n_online_steps_exec=232, n_online_eps=5, n_online_updates=50,
        online_episodes_buf=[pt_ep_early(1), pt_ep_early(1), pt_ep_early(1), pt_ep_early(2), pt_ep_early(2)],
        critic_state={'w': torch.zeros(1)},
        critic_targ_state={'w': torch.zeros(1)},
        prior_state={'w': torch.zeros(1)},
        opt_c_state=valid_opt_50,
        opt_p_state=valid_opt_50,
        ecc_trace=[dict(ecc_s, event='start'), dict(ecc_s, event='checkpoint', step=232)],
    )
    _validate_p3_resume_state_s65o(valid_rk_pt, dom='pusht', online_native_steps=20000, target_updates=4000, has_prior=True)
    # Exhaustive B6 rejection matrix (itemized & saved to verify_ctrl_s65o.json!):
    valid_opt_4000 = dict(state={0: dict(step=torch.tensor(4000.0))}, param_groups=[{}])
    bad_rk_cases = [
        ('counter_blocks_vs_updates_mismatch', 'fetch_slide', dict(valid_rk, n_online_updates=4000, opt_c_state=valid_opt_4000, opt_p_state=valid_opt_4000)),
        ('opt_c_step_mismatch', 'fetch_slide', dict(valid_rk, opt_c_state=dict(state={0: dict(step=torch.tensor(10.0))}, param_groups=[{}]))),
        ('opt_c_step_float_nonint', 'fetch_slide', dict(valid_rk, opt_c_state=dict(state={0: dict(step=250.9)}, param_groups=[{}]))),
        ('opt_c_step_tensor_nonint', 'fetch_slide', dict(valid_rk, opt_c_state=dict(state={0: dict(step=torch.tensor(250.5))}, param_groups=[{}]))),
        ('opt_c_step_string', 'fetch_slide', dict(valid_rk, opt_c_state=dict(state={0: dict(step='250')}, param_groups=[{}]))),
        ('opt_c_step_bool', 'fetch_slide', dict(valid_rk, opt_c_state=dict(state={0: dict(step=True)}, param_groups=[{}]))),
        ('opt_c_param_missing_step', 'fetch_slide', dict(valid_rk, opt_c_state=dict(state={0: dict(step=torch.tensor(250.0)), 1: dict(exp_avg=torch.zeros(1))}, param_groups=[{}]))),
        ('missing_prior_state_when_has_prior', 'fetch_slide', dict(valid_rk, prior_state=None)),
        ('missing_opt_p_state_when_has_prior', 'fetch_slide', dict(valid_rk, opt_p_state=None)),
        ('ecc_uncorr_volatile_gt_zero', 'fetch_slide', dict(valid_rk, ecc_trace=[dict(ecc_s, event='start'), dict(ecc_s, event='checkpoint', step=1250, ecc_uncorr_volatile=1)])),
        ('ecc_pending_yes', 'fetch_slide', dict(valid_rk, ecc_trace=[dict(ecc_s, event='start'), dict(ecc_s, event='checkpoint', step=1250, remapped_rows_pending='Yes')])),
        ('ecc_segment_uuid_mismatch', 'fetch_slide', dict(valid_rk, ecc_trace=[dict(ecc_s, event='start'), dict(ecc_s, event='checkpoint', step=1250, uuid='GPU-00000000-0000-0000-0000-000000000000')])),
        ('ecc_invalid_uuid_format', 'fetch_slide', dict(valid_rk, ecc_trace=[dict(ecc_s, event='start', uuid='GPU-abcdefgh'), dict(ecc_s, event='checkpoint', step=1250, uuid='GPU-abcdefgh')])),
        ('ecc_uuid_trailing_newline', 'fetch_slide', dict(valid_rk, ecc_trace=[dict(ecc_s, event='start', uuid=f'{ecc_s["uuid"]}\n'), dict(ecc_s, event='checkpoint', step=1250, uuid=f'{ecc_s["uuid"]}\n')])),
        ('ecc_trace_not_list_tuple', 'fetch_slide', dict(valid_rk, ecc_trace=(dict(ecc_s, event='start'), dict(ecc_s, event='checkpoint', step=1250)))),
        ('ecc_checkpoint_step_nonmonotonic_regression', 'fetch_slide', dict(valid_rk, ecc_trace=[dict(ecc_s, event='start'), dict(ecc_s, event='checkpoint', step=1500), dict(ecc_s, event='checkpoint', step=1250)])),
        ('ecc_last_checkpoint_step_mismatch', 'fetch_slide', dict(valid_rk, ecc_trace=[dict(ecc_s, event='start'), dict(ecc_s, event='checkpoint', step=999)])),
        ('negative_steps_counter', 'fetch_slide', dict(valid_rk, n_online_steps_exec=-5)),
        ('bool_eps_counter', 'fetch_slide', dict(valid_rk, n_online_eps=True)),
        ('pusht_impossible_step_count_100', 'pusht', dict(valid_rk_pt, n_online_steps_exec=100, ecc_trace=[dict(ecc_s, event='start'), dict(ecc_s, event='checkpoint', step=100)])),
        ('pusht_mid_episode_partial_block', 'pusht', dict(
            valid_rk_pt,
            n_online_steps_exec=248,
            online_episodes_buf=[
                dict(
                    x=np.zeros((10, N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32),
                    done=np.zeros((10,), dtype=bool),
                    exec_len=np.array([5, 5, 3, 5, 5, 5, 5, 5, 5, 5], dtype=np.int32),
                )
            ] + [pt_ep_early(5)] * 4,
            ecc_trace=[dict(ecc_s, event='start'), dict(ecc_s, event='checkpoint', step=248)],
        )),
        ('pusht_done_false_partial_final_block', 'pusht', dict(
            valid_rk_pt,
            online_episodes_buf=[
                dict(pt_ep_early(1), done=np.zeros((10,), dtype=bool)),
                pt_ep_early(1), pt_ep_early(1), pt_ep_early(2), pt_ep_early(2),
            ],
        )),
        ('pusht_done_str_false_partial_final_block', 'pusht', dict(
            valid_rk_pt,
            online_episodes_buf=[
                dict(pt_ep_early(1), done=[False] * 9 + ['False']),
                pt_ep_early(1), pt_ep_early(1), pt_ep_early(2), pt_ep_early(2),
            ],
        )),
        ('pusht_done_int_two_partial_final_block', 'pusht', dict(
            valid_rk_pt,
            online_episodes_buf=[
                dict(pt_ep_early(1), done=[False] * 9 + [2]),
                pt_ep_early(1), pt_ep_early(1), pt_ep_early(2), pt_ep_early(2),
            ],
        )),
        ('pusht_done_nan_partial_final_block', 'pusht', dict(
            valid_rk_pt,
            online_episodes_buf=[
                dict(pt_ep_early(1), done=np.array([0.0] * 9 + [np.nan], dtype=np.float32)),
                pt_ep_early(1), pt_ep_early(1), pt_ep_early(2), pt_ep_early(2),
            ],
        )),
    ]
    b6_p3_resume_rejections = {}
    for c_name, c_dom, brk in bad_rk_cases:
        try:
            _validate_p3_resume_state_s65o(brk, dom=c_dom, online_native_steps=20000, target_updates=4000, has_prior=True)
            raise AssertionError(f'Expected RuntimeError on corrupted resume case={c_name}!')
        except RuntimeError as exc:
            b6_p3_resume_rejections[c_name] = dict(rejected=True, error_type=type(exc).__name__, message=str(exc))

    # End-to-end on-disk corrupted `.resume.pt` recovery rejection through `run_p3_one_domain_s65o`!
    adapter_e2e = load_wm_adapter_s65o(
        T4_HIST6_CKPT_S65M, wm_label='t4_hist6', expected_dom='fetch_slide', seed=int(seed), device=device, use_cudagraph=False,
    )
    ck_init_e2e = _ensure_offline_p3_init_s65o('fetch_slide', False, 50, int(seed), device, gpu_uuid=gpu_ref)
    init_e2e_sha = _file_sha256(ck_init_e2e)
    em_e2e = torch.load(DATA_S65 / 'manifest_official_task_s65.pt', map_location='cpu', weights_only=False)
    em_e2e_sha = _manifest_seeds_sha256_s65d({'fetch_slide': em_e2e['fetch_slide']}, 1)
    spec_g2 = CTRL_ARMS_S65O['G2_base']
    e2e_fp = dict(
        arm_name='G2_base', wm_label='t4_hist6', dom='fetch_slide', seed=int(seed),
        family=spec_g2['family'], use_hold_tail=bool(spec_g2['use_hold_tail']),
        reg_center_mode=str(spec_g2['reg_center_mode']), reg_lambda=float(spec_g2['reg_lambda']),
        cw_centroid_squeeze=False,
        ckpt_file_sha256=adapter_e2e.ckpt_provenance['file_sha256'],
        ckpt_state_dict_sha256=adapter_e2e.ckpt_provenance['state_dict_sha256'],
        shared_init_sha256=init_e2e_sha,
        eval_manifest_seeds_sha256=em_e2e_sha,
        online_native_steps=2500, n_eval=1,
        num_samples=16, num_elites=4, n_iters=2,
        gamma_g1=0.95, n_heads_g1=5, g2_term_win_alpha=0.25,
        source_sha256=_file_sha256(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/ctrl_s65o.py'),
        cuda_graph_source_sha256=_file_sha256(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/cuda_graph_s65o.py'),
    )
    e2e_res_p = RES_S65O / 'p3_resume' / f'G2_base_t4_hist6_fetch_slide_on2500_s{int(seed)}.resume.pt'
    e2e_res_p.parent.mkdir(parents=True, exist_ok=True)
    b6_e2e_file_rejections = {}
    e2e_corrupt_cases = [
        ('e2e_file_ecc_uncorr_gt_zero', dict(valid_rk, resume_fingerprint=e2e_fp, ecc_trace=[dict(ecc_s, event='start'), dict(ecc_s, event='checkpoint', step=1250, ecc_uncorr_volatile=1)])),
        ('e2e_file_ecc_step_regression', dict(valid_rk, resume_fingerprint=e2e_fp, ecc_trace=[dict(ecc_s, event='start'), dict(ecc_s, event='checkpoint', step=1500), dict(ecc_s, event='checkpoint', step=1250)])),
        ('e2e_file_missing_prior_state', dict(valid_rk, resume_fingerprint=e2e_fp, prior_state=None)),
        ('e2e_file_opt_nonint_step', dict(valid_rk, resume_fingerprint=e2e_fp, opt_c_state=dict(state={0: dict(step=torch.tensor(250.5))}, param_groups=[{}]))),
    ]
    for e_name, e_payload in e2e_corrupt_cases:
        _tmp_out = RES_S65O / f'_verify_e2e_{e_name}.json'
        try:
            torch.save(e_payload, e2e_res_p)
            try:
                run_p3_one_domain_s65o(
                    'G2_base', 'fetch_slide', ckpt_path=T4_HIST6_CKPT_S65M, wm_label='t4_hist6',
                    online_native_steps=2500, n_eval=1, num_samples=16, num_elites=4, n_iters=2,
                    offline_steps=50, seed=seed, device=device, gpu_uuid=gpu_ref, use_cudagraph=False,
                    out_path=_tmp_out,
                )
                raise AssertionError(f'Expected RuntimeError on on-disk corrupted .resume.pt case={e_name}!')
            except RuntimeError as exc:
                assert 'fingerprint mismatch' not in str(exc), f'E2E resume test hit fp mismatch instead of validator: {exc}'
                b6_e2e_file_rejections[e_name] = dict(rejected=True, error_type=type(exc).__name__, message=str(exc))
        finally:
            e2e_res_p.unlink(missing_ok=True)
            _tmp_out.unlink(missing_ok=True)
    del adapter_e2e

    # Unit check 2: TermHoldDualBufferS65O real early termination vs budget cutoff vs HER semantics (PushT T_max=60!)
    tbuf = TermHoldDualBufferS65O('pusht', online_ratio=1.0, diluted_single_buf=False)
    pt_codec = ActionCodecS65F('pusht', use_delta_param=True, cw_centroid_squeeze=False)
    T_early = 10
    ep_term = dict(
        x=np.zeros((T_early, N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32),
        pro=np.zeros((T_early, 24), dtype=np.float32),
        x_next=np.zeros((T_early, N_SLOTS_S57, STATE_DIM_S57), dtype=np.float32),
        pro_next=np.zeros((T_early, 24), dtype=np.float32),
        a_blk=np.zeros((T_early, BLOCK_STEPS_S59, 2), dtype=np.float32),
        achieved_next=np.zeros((T_early, 2, 7), dtype=np.float32),
        done=np.array([False] * (T_early - 1) + [True], dtype=bool),
        goal_blocks=np.zeros((2, 7), dtype=np.float32),
        T_max=60, has_real_goal=True,
    )
    tbuf.add_online_episode(ep_term)
    rng_u = np.random.default_rng(123)
    # Pure real-goal sampling (her_ratio=0.0): any sample within 3 steps of t=9 MUST hit tau_n==0 & hit_real_term==1!
    b_real = tbuf.sample_mixed_batch(256, pt_codec, rng_u, dev, n_step=3, her_ratio=0.0)
    assert bool((b_real['hit_real_term'] > 0.5).any().item()), 'Expected real termination samples!'
    m_term = b_real['hit_real_term'] > 0.5
    assert float(b_real['tau_n'][m_term].max().item()) == 0.0, 'Real PushT early termination MUST clamp tau_n == 0!'
    # Pure HER sampling (her_ratio=1.0): never marks hit_real_term and reaches tau_n==0 cleanly at relabeled horizon!
    b_her = tbuf.sample_mixed_batch(256, pt_codec, rng_u, dev, n_step=3, her_ratio=1.0)
    assert float(b_her['hit_real_term'].max().item()) == 0.0
    assert bool((b_her['tau_n'] == 0.0).any().item())
    # Budget-truncated episode (done[-1]==False, T=10 < T_max=60): MUST NOT falsely clamp tau_n == 0!
    tbuf_cut = TermHoldDualBufferS65O('pusht', online_ratio=1.0, diluted_single_buf=False)
    ep_cut = dict(ep_term, done=np.zeros((T_early,), dtype=bool))
    tbuf_cut.add_online_episode(ep_cut)
    b_cut = tbuf_cut.sample_mixed_batch(128, pt_codec, rng_u, dev, n_step=3, her_ratio=0.0)
    assert float(b_cut['hit_real_term'].max().item()) == 0.0
    assert float(b_cut['tau_n'].min().item()) >= 49.0, 'Budget-truncated episode must continue bootstrapping!'

    # Unit check 3: Controller CUDA Graph full-path numerical parity, strict zero-silent-fallback,
    # legacy R5 fingerprint compatibility, and eager vs graph per-block planning & critic speedup!
    assert _p3_fingerprint_compatible_s65o(e2e_fp, e2e_fp) == (True, 'exact')
    legacy_p3_fp_ok = {k: v for k, v in e2e_fp.items() if k != 'cuda_graph_source_sha256'}
    legacy_p3_fp_ok['source_sha256'] = LEGACY_APPROVED_CTRL_SHA256_S65O
    assert _p3_fingerprint_compatible_s65o(legacy_p3_fp_ok, e2e_fp) == (True, 'legacy_r5_cudagraph_upgrade')
    assert _p3_fingerprint_compatible_s65o(dict(legacy_p3_fp_ok, seed=9999), e2e_fp)[0] is False
    assert _p3_fingerprint_compatible_s65o(dict(legacy_p3_fp_ok, source_sha256='0' * 64), e2e_fp)[0] is False

    adapter_cg_v = load_wm_adapter_s65o(
        T4_HIST6_CKPT_S65M, wm_label='t4_hist6', expected_dom='cw_pushing', seed=int(seed),
        device=device, use_cudagraph=True, strict_cudagraph=True,
    )
    adapter_eg_v = load_wm_adapter_s65o(
        T4_HIST6_CKPT_S65M, wm_label='t4_hist6', expected_dom='cw_pushing', seed=int(seed),
        device=device, use_cudagraph=False, strict_cudagraph=False,
    )
    env_v = OfficialEnvS65D('cw_pushing', frameskip=BLOCK_STEPS_S59)
    try:
        o_v0 = env_v.reset(seed=ONLINE_TRAIN_SEED_BASE_S65D + 4242)
        hb_v = RollingHist6BufferS65N('cw_pushing', hist_steps=HIST_STEPS_6_S65O)
        hb_v.reset_from_obs(o_v0)
        a_step0 = np.zeros((BLOCK_STEPS_S59, 9), dtype=np.float32)
        o_v1, _, _, _, _ = env_v.step(a_step0)
        hb_v.push(o_v1, a_step0)
        obs_v = hb_v.inject_into_obs(o_v1)
    finally:
        env_v.close()

    # (3a) Root abduction + posthoc F1' re-abduction parity
    rctx_eg = adapter_eg_v.prepare_root('cw_pushing', obs_v)
    rctx_cg = adapter_cg_v.prepare_root('cw_pushing', obs_v)
    abd_max_diff = max(
        float((rctx_eg['cache'][k] - rctx_cg['cache'][k]).abs().max().item())
        for k in ('h_kin0', 'h_con0', 'z_kin', 'z_con', 'prior_g')
    )
    assert abd_max_diff < 1e-5, f'Controller abduct CG parity failed: {abd_max_diff}'

    rctx_ph_eg = adapter_eg_v.apply_f1_prime_retry_reabduction_s65n(rctx_eg, a_step0, o_v1)
    rctx_ph_cg = adapter_cg_v.apply_f1_prime_retry_reabduction_s65n(rctx_cg, a_step0, o_v1)
    posthoc_max_diff = max(
        float((rctx_ph_eg['cache'][k] - rctx_ph_cg['cache'][k]).abs().max().item())
        for k in ('z_kin', 'z_con', 'prior_g')
    )
    assert posthoc_max_diff < 1e-5, f'Controller posthoc F1-prime CG parity failed: {posthoc_max_diff}'

    # (3b) Multi-shape rollout parity (P=2, H=5 and P=128, H=5) & speedup
    rollout_shape_checks = {}
    for p_test in (2, 128):
        a_cand = torch.zeros((p_test, 5, BLOCK_STEPS_S59, 9), device=dev, dtype=torch.float32)
        out_r_eg = adapter_eg_v.rollout_candidates(rctx_eg, a_cand)
        out_r_cg = adapter_cg_v.rollout_candidates(rctx_cg, a_cand)
        r_diff = max(float((out_r_eg[k] - out_r_cg[k]).abs().max().item()) for k in ('pose', 'proprio', 'e_prob_max'))
        assert r_diff < 1e-5, f'Controller rollout P={p_test} CG parity failed: {r_diff}'
        torch.cuda.synchronize(dev)
        t0_r = time.perf_counter()
        for _ in range(5):
            adapter_eg_v.rollout_candidates(rctx_eg, a_cand)
        torch.cuda.synchronize(dev)
        ms_r_eg = (time.perf_counter() - t0_r) / 5.0 * 1000.0
        t0_r = time.perf_counter()
        for _ in range(5):
            adapter_cg_v.rollout_candidates(rctx_cg, a_cand)
        torch.cuda.synchronize(dev)
        ms_r_cg = (time.perf_counter() - t0_r) / 5.0 * 1000.0
        rollout_shape_checks[f'P{p_test}_H5'] = dict(
            max_diff=r_diff, eager_ms=ms_r_eg, graph_ms=ms_r_cg, speedup_x=float(ms_r_eg / max(1e-6, ms_r_cg)),
        )
    assert rollout_shape_checks['P128_H5']['speedup_x'] > 1.0

    # (3c) Full single-block MPC planning benchmark (eager vs CUDA Graph `plan_ms_per_block`)
    codec_v = ActionCodecS65F('cw_pushing', use_delta_param=True, cw_centroid_squeeze=False)
    gb_v_t = torch.as_tensor(obs_v['goal_blocks'].copy(), device=dev, dtype=torch.float32)
    cfg_v = SolverConfigS65O(
        horizon=4, tail_blocks=1, max_rollout_blocks=5, num_samples=128, num_elites=16, n_iters=4,
        beta=2.0, use_anchors=True, kappa_gate=0.0, sampling_center_mode='warm',
        reg_center_mode='brake', reg_lambda=0.02, n_prior_rollouts=0, sampler_mode='gmm_cem', gmm_components=3,
    )
    def _v_scorer(out_r, _ac, _kn):
        poses = out_r['pose']
        gb_e = gb_v_t[None].expand(poses.shape[0], -1, -1)
        return native_score_s65f('cw_pushing', poses[:, -1], gb_e)
    # Warmup capture of all planner shapes first
    _rc_w = adapter_cg_v.prepare_root('cw_pushing', obs_v)
    solve_mpc_s65o(adapter_cg_v, codec_v, _rc_w, _v_scorer, cfg_v, seed=99)
    torch.cuda.synchronize(dev)
    t0_b = time.perf_counter()
    for bi_v in range(2):
        _rc = adapter_eg_v.prepare_root('cw_pushing', obs_v)
        solve_mpc_s65o(adapter_eg_v, codec_v, _rc, _v_scorer, cfg_v, seed=100 + bi_v)
    torch.cuda.synchronize(dev)
    eager_ms_per_block = (time.perf_counter() - t0_b) / 2.0 * 1000.0
    t0_b = time.perf_counter()
    for bi_v in range(2):
        _rc = adapter_cg_v.prepare_root('cw_pushing', obs_v)
        solve_mpc_s65o(adapter_cg_v, codec_v, _rc, _v_scorer, cfg_v, seed=100 + bi_v)
    torch.cuda.synchronize(dev)
    graph_ms_per_block = (time.perf_counter() - t0_b) / 2.0 * 1000.0
    plan_block_speedup_x = float(eager_ms_per_block / max(1e-6, graph_ms_per_block))
    assert plan_block_speedup_x > 1.0, f'MPC plan block speedup {plan_block_speedup_x:.2f}x <= 1.0!'

    # (3d) Strict zero-silent-fallback enforcement check (cache_cap_exceeded MUST raise RuntimeError!)
    strict_eng = CUDAGraphRolloutEngineS65O(adapter_cg_v.raw, dev, enabled=True, max_cached_graphs=1, strict_cudagraph=True)
    a_c1 = torch.zeros((1, 2, 1, BLOCK_STEPS_S59, N_SLOTS_S57, 10), device=dev)
    a_c2 = torch.zeros((1, 3, 1, BLOCK_STEPS_S59, N_SLOTS_S57, 10), device=dev)
    strict_eng.rollout(rctx_cg, a_c1, 0.25)
    strict_raised = False
    try:
        strict_eng.rollout(rctx_cg, a_c2, 0.25)
    except RuntimeError:
        strict_raised = True
    assert strict_raised, 'strict_cudagraph=True failed to raise on cache_cap_exceeded!'

    # (3e) P3 online G1 & G2/C0 critic/prior CUDA Graph numerical parity + speedup (B=256)
    B_v = 256
    x_v = torch.randn(B_v, N_SLOTS_S57, STATE_DIM_S57, device=dev)
    p_v = torch.randn(B_v, 24, device=dev)
    g_v = torch.randn(B_v, 2, 9, device=dev)
    sdim_v = int(build_goal_state_features_torch('cw_pushing', x_v[:1], p_v[:1], g_v[:1]).shape[-1])
    torch.manual_seed(77)
    c1_eg = MultiHeadTerminalValueS65O('cw_pushing', state_dim=sdim_v, n_heads=5, hid=256).to(dev)
    c1_cg = copy.deepcopy(c1_eg)
    ct1_eg, ct1_cg = copy.deepcopy(c1_eg).eval(), copy.deepcopy(c1_eg).eval()
    oc1_eg = torch.optim.AdamW(c1_eg.parameters(), lr=3e-4, weight_decay=1e-4)
    oc1_cg = torch.optim.AdamW(c1_cg.parameters(), lr=3e-4, weight_decay=1e-4, capturable=True, foreach=True)
    b_g1_v = dict(
        x=x_v, pro=p_v, x_n=torch.randn_like(x_v), pro_n=torch.randn_like(p_v),
        g=g_v, tau=torch.full((B_v,), 10.0, device=dev), tau_n=torch.full((B_v,), 7.0, device=dev),
        ret_n=torch.randn(B_v, device=dev), boot_w=torch.full((B_v,), 0.85, device=dev),
    )
    g1_u = CUDAGraphG1CriticUpdaterS65O(c1_cg, ct1_cg, oc1_cg, b_g1_v, lr=3e-4)
    l1_eg = update_multihead_td_critic_s65o(c1_eg, ct1_eg, oc1_eg, b_g1_v, np.random.default_rng(42))
    l1_cg = g1_u.update(b_g1_v, np.random.default_rng(42))
    g1_pdiff = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(c1_eg.parameters(), c1_cg.parameters()))
    assert abs(l1_eg - l1_cg) < 1e-5 and g1_pdiff < 1e-5

    g2_parity_checks = {}
    for any_t_v in (False, True):
        torch.manual_seed(88)
        c2_eg = ResidualTerminalValueS65F('cw_pushing', sdim_v, hid=256).to(dev)
        p2_eg = DistilledPriorPolicyS65F('cw_pushing', sdim_v, codec_v.blk_param_dim, hid=256).to(dev)
        c2_cg, p2_cg = copy.deepcopy(c2_eg), copy.deepcopy(p2_eg)
        ct2_eg, ct2_cg = copy.deepcopy(c2_eg).eval(), copy.deepcopy(c2_eg).eval()
        oc2_eg = torch.optim.AdamW(c2_eg.parameters(), lr=3e-4, weight_decay=1e-4)
        op2_eg = torch.optim.AdamW(p2_eg.parameters(), lr=3e-4, weight_decay=1e-4)
        oc2_cg = torch.optim.AdamW(c2_cg.parameters(), lr=3e-4, weight_decay=1e-4, capturable=True, foreach=True)
        op2_cg = torch.optim.AdamW(p2_cg.parameters(), lr=3e-4, weight_decay=1e-4, capturable=True, foreach=True)
        b_g2_v = dict(
            x=x_v, pro=p_v, x_n=torch.randn_like(x_v), pro_n=torch.randn_like(p_v),
            g=g_v, tau=torch.full((B_v,), 10.0, device=dev), tau_n=torch.full((B_v,), 7.0, device=dev),
            knots_tgt=torch.randn(B_v, codec_v.blk_param_dim, device=dev).clamp(-1, 1),
            x_mid=torch.randn(B_v, 3, N_SLOTS_S57, STATE_DIM_S57, device=dev), mid_mask=torch.ones(B_v, 3, device=dev),
        )
        g2_u = CUDAGraphG2CriticPriorUpdaterS65O('cw_pushing', c2_cg, ct2_cg, p2_cg, oc2_cg, op2_cg, b_g2_v, any_target=any_t_v, lr=3e-4)
        lc_eg, lp_eg = update_critic_and_prior_any_s65m('cw_pushing', c2_eg, ct2_eg, p2_eg, oc2_eg, op2_eg, b_g2_v, any_target=any_t_v)
        lc_cg, lp_cg = g2_u.update(b_g2_v)
        c2_diff = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(c2_eg.parameters(), c2_cg.parameters()))
        p2_diff = max(float((p1 - p2).abs().max().item()) for p1, p2 in zip(p2_eg.parameters(), p2_cg.parameters()))
        assert abs(lc_eg - lc_cg) < 1e-5 and abs(lp_eg - lp_cg) < 1e-5 and c2_diff < 1e-5 and p2_diff < 1e-5
        port_oc = export_portable_opt_state_s65o(oc2_cg)
        assert _extract_opt_step_s65o(port_oc) == 1
        g2_parity_checks[f'any_target_{any_t_v}'] = dict(
            lc_diff=abs(lc_eg - lc_cg), lp_diff=abs(lp_eg - lp_cg), c_param_diff=c2_diff, p_param_diff=p2_diff,
        )

    cudagraph_ctrl_checks = dict(
        abduct_max_diff=abd_max_diff,
        posthoc_f1_prime_max_diff=posthoc_max_diff,
        rollout_shape_checks=rollout_shape_checks,
        mpc_plan_block_eager_ms=eager_ms_per_block,
        mpc_plan_block_graph_ms=graph_ms_per_block,
        mpc_plan_block_speedup_x=plan_block_speedup_x,
        strict_zero_silent_fallback_verified=strict_raised,
        g1_critic_loss_diff=abs(l1_eg - l1_cg),
        g1_critic_param_diff=g1_pdiff,
        g2_c0_critic_prior_parity=g2_parity_checks,
        legacy_r5_fingerprint_migration_verified=True,
        boundary_disclosure=CUDAGRAPH_BOUNDARY_DISCLOSURE_S65O,
    )
    del adapter_cg_v, adapter_eg_v, strict_eng, g1_u
    torch.cuda.empty_cache()

    # Smoke tests covering ALL 9 arms (`C0`, `G1_base/L0/zoh/lam0`, `G2_base/L0/zoh/lam0`) + FetchSlide/PushT/CW ZOH!
    smoke = {}
    smoke_plan = [
        ('C0_orig_p3_9d', 'cw_pushing'),
        ('G1_base', 'cw_pushing'),
        ('G1_L0', 'cw_pushing'),
        ('G1_zoh', 'fetch_slide'),
        ('G1_zoh', 'pusht'),
        ('G1_zoh', 'cw_pushing'),
        ('G1_lam0', 'cw_pushing'),
        ('G2_base', 'cw_pushing'),
        ('G2_L0', 'cw_pushing'),
        ('G2_zoh', 'fetch_slide'),
        ('G2_zoh', 'pusht'),
        ('G2_zoh', 'cw_pushing'),
        ('G2_lam0', 'cw_pushing'),
    ]
    for arm, dm in smoke_plan:
        tmp_p = RES_S65O / f'_verify_ctrl_{arm}_{dm}.json'
        res = run_p3_one_domain_s65o(
            arm, dm, ckpt_path=T4_HIST6_CKPT_S65M, wm_label='t4_hist6',
            online_native_steps=25, n_eval=1, num_samples=16, num_elites=4, n_iters=2,
            offline_steps=50, seed=seed, device=device, gpu_uuid=gpu_ref, use_cudagraph=True,
            out_path=tmp_p,
        )
        if dm.startswith('cw_'):
            assert res['protocol']['cw_centroid_squeeze'] is False
            assert res['protocol']['codec_knot_dim'] == 9
        if CTRL_ARMS_S65O[arm]['family'] == 'g1_pure_cem_td':
            assert res['protocol']['use_anchors'] is False
            assert res['metrics']['anchor_exec_rate'] == 0.0
        if CTRL_ARMS_S65O[arm]['reg_center_mode'] == 'zoh':
            assert res['metrics']['zoh_ref_active_rate_eval'] > 0.5, f'ZOH was no-op on {arm}/{dm}!'
        if not CTRL_ARMS_S65O[arm]['use_hold_tail']:
            assert res['metrics']['tail_blocks'] == 0
        # Enforce genuine CUDA Graph capture with ZERO eager fallback across rollout, abduction, AND online critic/prior!
        assert res['cudagraph_rollout_stats']['active'] is True and res['cudagraph_rollout_stats']['n_eager_fallback_calls'] == 0
        assert res['cudagraph_abduct_stats']['active'] is True and res['cudagraph_abduct_stats']['abduct_fallbacks'] == 0
        assert res['cudagraph_critic_opt_stats']['captured_ok'] is True and res['cudagraph_critic_opt_stats']['n_fallbacks'] == 0
        smoke[f'{arm}__{dm}'] = dict(
            metrics=res['metrics'],
            protocol_check={k: res['protocol'][k] for k in ('family', 'use_anchors', 'use_hold_tail', 'reg_center_mode', 'reg_lambda', 'cw_centroid_squeeze', 'codec_knot_dim', 'any_target_td')},
            cudagraph=res['cudagraph_rollout_stats'],
            cudagraph_abduct=res['cudagraph_abduct_stats'],
            cudagraph_critic_opt=res['cudagraph_critic_opt_stats'],
        )
        tmp_p.unlink(missing_ok=True)

    resolve_and_assert_cuda_gpu_s65o(
        dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context='verify_ctrl_s65o_end',
    )
    ver = dict(
        all_passed=True,
        unit_checks=dict(
            single_domain_ckpt_lock_all4_switches_accept_and_reject=True,
            b1_sd_lock_rejection_count=len(b1_sd_lock_rejections),
            b1_sd_lock_rejection_cases=b1_sd_lock_rejections,
            p3_resume_ecc_and_counter_crosscheck_accept_and_reject=True,
            b6_p3_resume_rejection_count=len(b6_p3_resume_rejections),
            b6_p3_resume_rejection_cases=b6_p3_resume_rejections,
            b6_e2e_corrupted_resume_file_rejection_count=len(b6_e2e_file_rejections),
            b6_e2e_corrupted_resume_file_cases=b6_e2e_file_rejections,
            g2_pusht_early_term_tau_next_zero=True,
            g2_her_boundary_preserved=True,
            g2_budget_truncation_distinguished=True,
        ),
        cudagraph_ctrl_checks=cudagraph_ctrl_checks,
        arms_verified=sorted({a for a, _ in smoke_plan}),
        smoke=smoke,
        source_sha256={
            'whatif/stage65o_t4_ablate_sd_ctrl/__init__.py': _file_sha256(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/__init__.py'),
            'whatif/stage65o_t4_ablate_sd_ctrl/gpu_health_s65o.py': _file_sha256(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/gpu_health_s65o.py'),
            'whatif/stage65o_t4_ablate_sd_ctrl/cuda_graph_s65o.py': _file_sha256(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/cuda_graph_s65o.py'),
            'whatif/stage65o_t4_ablate_sd_ctrl/ctrl_s65o.py': _file_sha256(ROOT / 'whatif/stage65o_t4_ablate_sd_ctrl/ctrl_s65o.py'),
        },
        gpu_ref=gpu_ref,
        ecc_trace=ecc_trace,
    )
    dump_strict_json(RES_S65O / 'verify_ctrl_s65o.json', ver)
    print('[VERIFY-CTRL-S65O] ALL 9 ARMS + SD-LOCK + PUSHT-TERM-BELLMAN + FULL ABDUCT/ROLLOUT/CRITIC CUDA GRAPH PASSED!', flush=True)
    return ver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['verify', 'p3', 'sd_p1', 'sd_p2'], required=True)
    ap.add_argument('--arm', default='C0_orig_p3_9d')
    ap.add_argument('--domain', default='cw_pushing')
    ap.add_argument('--ckpt', default=str(T4_HIST6_CKPT_S65M))
    ap.add_argument('--wm-label', default='t4_hist6')
    ap.add_argument('--online-steps', type=int, default=20000)
    ap.add_argument('--n-eval', type=int, default=32)
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--gpu-uuid', default=None)
    ap.add_argument('--no-cudagraph', action='store_true')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    if args.mode == 'verify':
        verify_ctrl_s65o(device=args.device, gpu_uuid=args.gpu_uuid, seed=args.seed)
    elif args.mode == 'p3':
        run_p3_one_domain_s65o(
            arm_name=args.arm, dom=args.domain, ckpt_path=Path(args.ckpt), wm_label=args.wm_label,
            online_native_steps=args.online_steps, n_eval=args.n_eval, seed=args.seed,
            device=args.device, gpu_uuid=args.gpu_uuid, use_cudagraph=(not args.no_cudagraph),
            out_path=(Path(args.out) if args.out else None),
        )
    elif args.mode == 'sd_p1':
        run_sd_p1_s65o(
            dom=args.domain, ckpt_path=Path(args.ckpt), wm_label=args.wm_label,
            seed=args.seed, device=args.device, gpu_uuid=args.gpu_uuid,
            use_cudagraph=(not args.no_cudagraph), out_path=(Path(args.out) if args.out else None),
        )
    elif args.mode == 'sd_p2':
        out_p = Path(args.out) if args.out else (CTRL_SHARD_DIR_S65O / f'p2_{args.wm_label}_{args.domain}_ev48_s{int(args.seed)}.json')
        run_sd_p2_s65o(
            dom=args.domain, ckpt_path=Path(args.ckpt), wm_label=args.wm_label,
            n_events=48, seed=args.seed, device=args.device, gpu_uuid=args.gpu_uuid,
            use_cudagraph=(not args.no_cudagraph), out_path=out_p,
        )


if __name__ == '__main__':
    main()
