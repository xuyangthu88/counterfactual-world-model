"""Stage 65n Unified Trainer, CUDA-Graph Engine, and Pre-Launch Verifier for Items 1 & 2 (`train_s65n.py`).

Four strictly isolated, single-seed (`seed=6501`), 20k-step (`eff_bs=128`) world-model experiments trained on
Stage 65m's wide-physics 5x dataset (`data/stage65m/train_wide5x`, exact `327,680` roots = `40,960`/domain x 8,
real 6-step history with explicit `hist_valid` mask, zero duplicate frames):

  - **Item 1a (`s65n_e1a_hist6_kin2passive_20k`)**:
      Clean ablation on top of `t4_hist6_actor_abd_20k`: removes forced graph isolation (`allow_kin_to_passive=True`),
      allowing directed kinematic edges `(PROPRIO, EE) -> OBJ` in `M_kin` with active `d_kin` and `h_k` updates on
      passive objects (exact same parameter count `2,371,724` as `t4_hist6_actor_abd_20k`!).
  - **Item 1b (`s65n_e1b_hist6_zkin8_20k`)**:
      Clean ablation on top of `t4_hist6_actor_abd_20k`: reduces `z_kin_dim` from `24` to `8` (keeping `z_con_dim=24`
      and all other architecture/loss/data settings bit-identical!).
  - **Item 2a (`s65n_e2a_hist6_pwsb_base_20k`)**:
      6-step real causal history + PWSB (`d_p=8`, deduplicated same-episode causal prefixes, unfrozen dynamic graph)
      on `b1_s65h_combo` base WITHOUT actor-aware contact history graph or ordered 5-substep action encoder.
  - **Item 2b (`s65n_e2b_actor_substep_hist6_pwsb_20k`)**:
      Full 3-way combination: actor-aware contact history graph + ordered 5-substep action encoder + 6-step real
      causal history + PWSB (`d_p=8`, deduplicated same-episode causal prefixes, unfrozen dynamic graph).

Strict Engineering & Scientific Invariants:
  - Paired PWSB history dropout (`_apply_hist_drop_s65n`) preserves exact cold-start (`mu_0`), causal deduplication
    (`w2`), posterior inheritance, and cross-root validity (`pwsb_pair_valid`) across ALL 4 drop combinations!
  - `torch.cuda.CUDAGraph` genuinely captured for `tf_h in {1, 2, 3}` at exact production micro-batch `B=16`
    (`bs_per_dom=2, grad_accum=8, eff_bs=128`) with ALL persistent inputs/outputs/grads allocated strictly outside
    the shared ephemeral activation pool, full 8-microbatch interleaved parity + production `contact_dropout=0.03`
    speedup verification (`speedup_x > 1.0`), and safe pre-replay recoverable eager fallback with telemetry!
  - Complete atomic `.resume.pt` checkpoint/resume with strict config/source/data fingerprint validation, full CPU/CUDA/
    NumPy RNG state restoration, independent `actual_optimizer_updates` counter, short-run path isolation, and cumulative
    GPU UUID / ECC / CUDA-Graph history preservation!
"""
import argparse
import copy
import gc
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.train_and_eval_s63 import _update_ema
from whatif.stage65.train_and_eval_s65 import ensure_ref_init_sd_s65
from whatif.stage65.whatif_v92_s65 import BATCH_TRAIN_KEYS_S65
from whatif.stage65f.b1_ablations_s65f import _state_dict_sha256
from whatif.stage65l_abduct_ctrl.abduct_loss_s65l import (
    predict_whatif_prospective_strict_s65l,
    recompute_prior_g_s65l,
)
from whatif.stage65l_abduct_ctrl.gpu_health_s65l import resolve_and_assert_cuda_gpu_s65l
from whatif.stage65m_seven import DATA_S65M
from whatif.stage65m_seven.eval_seven_s65m import compute_decomposed_metrics_s65m
from whatif.stage65m_seven.train_seven_s65m import (
    WideShardPoolS65M,
    _slice_eval_split_hist,
    load_stage65m_eval_split,
)
from whatif.stage65n_hist6_pwsb_ctrl import CKPT_DIR_S65N, HIST_FRAMES_6_S65N, HIST_STEPS_6_S65N, RES_S65N
from whatif.stage65n_hist6_pwsb_ctrl.model_s65n import WhatIfS65N, build_cfg_s65n, compute_total_loss_s65n


def _build_arm_specs_s65n() -> dict:
    # Item 1a: exact t4_hist6 base + allow_kin_to_passive=True
    e1a_cfg = build_cfg_s65n(
        hist_steps=6, use_graph_hist_abd=True, use_actor_graph_hist=True, use_substep_act_seq=True,
        use_pwsb=False, z_kin_dim=24, z_con_dim=24, allow_kin_to_passive=True,
    )
    # Item 1b: exact t4_hist6 base + z_kin_dim=8 (z_con_dim=24 unchanged)
    e1b_cfg = build_cfg_s65n(
        hist_steps=6, use_graph_hist_abd=True, use_actor_graph_hist=True, use_substep_act_seq=True,
        use_pwsb=False, z_kin_dim=8, z_con_dim=24, allow_kin_to_passive=False,
    )
    # Item 2a: hist6 + PWSB (d_p=8) on b1_s65h_combo base (WITHOUT actor-aware contact hist & ordered 5-substep act)
    e2a_cfg = build_cfg_s65n(
        hist_steps=6, use_graph_hist_abd=False, use_actor_graph_hist=False, use_substep_act_seq=False,
        use_pwsb=True, z_kin_dim=24, z_con_dim=8, pwsb_prec_max=10.0, allow_kin_to_passive=False,
    )
    # Item 2b: actor-aware contact hist + ordered 5-substep act + hist6 + PWSB (d_p=8)
    e2b_cfg = build_cfg_s65n(
        hist_steps=6, use_graph_hist_abd=True, use_actor_graph_hist=True, use_substep_act_seq=True,
        use_pwsb=True, z_kin_dim=24, z_con_dim=8, pwsb_prec_max=10.0, allow_kin_to_passive=False,
    )
    return {
        's65n_e1a_hist6_kin2passive_20k': dict(
            task='E1a', model_cfg=e1a_cfg, data_mode='wide5x_all8', domains=list(OFFICIAL_DOMAINS_S54),
            steps=20000, abduct_loss_weight=1.0, pwsb_prefix_xroot_weight=0.0,
        ),
        's65n_e1b_hist6_zkin8_20k': dict(
            task='E1b', model_cfg=e1b_cfg, data_mode='wide5x_all8', domains=list(OFFICIAL_DOMAINS_S54),
            steps=20000, abduct_loss_weight=1.0, pwsb_prefix_xroot_weight=0.0,
        ),
        's65n_e2a_hist6_pwsb_base_20k': dict(
            task='E2a', model_cfg=e2a_cfg, data_mode='wide5x_all8', domains=list(OFFICIAL_DOMAINS_S54),
            steps=20000, abduct_loss_weight=1.0, pwsb_prefix_xroot_weight=0.5,
        ),
        's65n_e2b_actor_substep_hist6_pwsb_20k': dict(
            task='E2b', model_cfg=e2b_cfg, data_mode='wide5x_all8', domains=list(OFFICIAL_DOMAINS_S54),
            steps=20000, abduct_loss_weight=1.0, pwsb_prefix_xroot_weight=0.5,
        ),
    }


ARMS_S65N = _build_arm_specs_s65n()


def ckpt_path_s65n(arm_name: str, seed: int = 6501, steps_override: Optional[int] = None) -> Path:
    spec_steps = int(ARMS_S65N[arm_name]['steps'])
    if steps_override is not None and int(steps_override) != spec_steps:
        short_dir = CKPT_DIR_S65N / 'short_runs'
        short_dir.mkdir(parents=True, exist_ok=True)
        return short_dir / f'wm_s65n_{arm_name}_steps{int(steps_override)}_s{int(seed)}.pt'
    return CKPT_DIR_S65N / f'wm_s65n_{arm_name}_s{int(seed)}.pt'


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for ch in iter(lambda: f.read(1024 * 1024), b''):
            h.update(ch)
    return h.hexdigest()


def _exact_int_s65n(v, target: Optional[int] = None) -> bool:
    if isinstance(v, bool) or not isinstance(v, int):
        return False
    return True if target is None else (v == int(target))


def _ecc_trace_prefix_valid_s65n(trace, expected_last_step: Optional[int] = None) -> bool:
    """Validate a mid-training resume ECC trace prefix: starts with 'start', ends with 'checkpoint' (or 'end'),
    all 7 non-bool int fields healthy, per-segment UUID lock, EVERY checkpoint has positive non-bool int `step`,
    and final checkpoint step == expected_last_step!"""
    if not isinstance(trace, list) or len(trace) < 2:
        return False
    req_int = (
        'index', 'ecc_corr_volatile', 'ecc_uncorr_volatile', 'ecc_corr_aggregate', 'ecc_uncorr_aggregate',
        'remapped_rows_correctable', 'remapped_rows_uncorrectable',
    )
    if not isinstance(trace[0], dict) or trace[0].get('event') != 'start':
        return False
    segments = []
    cur_seg = None
    for e in trace:
        if not isinstance(e, dict):
            return False
        ev = e.get('event')
        if ev not in ('start', 'checkpoint', 'end'):
            return False
        uid = e.get('uuid')
        if not isinstance(uid, str) or not uid.startswith('GPU-') or len(uid) < 12:
            return False
        for ik in req_int:
            v = e.get(ik)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                return False
        if int(e['index']) == 8 or int(e['ecc_uncorr_volatile']) != 0:
            return False
        if e.get('remapped_rows_pending') != 'No' or e.get('remapped_rows_failure') != 'No':
            return False
        if e.get('ecc_healthy') is not True or e.get('usable') is not True:
            return False
        if ev == 'checkpoint':
            sv = e.get('step')
            if isinstance(sv, bool) or not isinstance(sv, int) or sv <= 0:
                return False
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
    if expected_last_step is not None:
        last_ev = segments[-1][-1]
        if last_ev.get('event') != 'checkpoint' or not _exact_int_s65n(last_ev.get('step'), expected_last_step):
            return False
    return True


def _ecc_trace_complete_s65n(
    trace,
    expected_final_uuid: Optional[str] = None,
    require_all_segments_closed: bool = False,
    require_final_uuid: bool = True,
) -> bool:
    """Strict segment-aware ECC trace validator (7 non-bool int fields, full GPU UUID, start..end ordering,
    positive non-bool int `step` on EVERY checkpoint event, and mandatory final UUID lock when `require_final_uuid=True`)."""
    if not isinstance(trace, list) or len(trace) < 2:
        return False
    req_int = (
        'index', 'ecc_corr_volatile', 'ecc_uncorr_volatile', 'ecc_corr_aggregate', 'ecc_uncorr_aggregate',
        'remapped_rows_correctable', 'remapped_rows_uncorrectable',
    )
    if not isinstance(trace[0], dict) or trace[0].get('event') != 'start':
        return False
    if not isinstance(trace[-1], dict) or trace[-1].get('event') != 'end':
        return False
    segments = []
    cur_seg = None
    for e in trace:
        if not isinstance(e, dict):
            return False
        ev = e.get('event')
        if ev not in ('start', 'checkpoint', 'end'):
            return False
        uid = e.get('uuid')
        if not isinstance(uid, str) or not uid.startswith('GPU-') or len(uid) < 12:
            return False
        for ik in req_int:
            v = e.get(ik)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                return False
        if int(e['index']) == 8 or int(e['ecc_uncorr_volatile']) != 0:
            return False
        if e.get('remapped_rows_pending') != 'No' or e.get('remapped_rows_failure') != 'No':
            return False
        if e.get('ecc_healthy') is not True or e.get('usable') is not True:
            return False
        if ev == 'checkpoint':
            sv = e.get('step')
            if isinstance(sv, bool) or not isinstance(sv, int) or sv <= 0:
                return False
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
    if require_all_segments_closed:
        if any(len(seg) < 2 or seg[-1]['event'] != 'end' for seg in segments):
            return False
    else:
        for seg in segments[:-1]:
            if len(seg) < 2 or seg[-1]['event'] not in ('checkpoint', 'end'):
                return False
        if len(segments[-1]) < 2 or segments[-1][-1]['event'] != 'end':
            return False
    if require_final_uuid:
        if not isinstance(expected_final_uuid, str) or not expected_final_uuid.startswith('GPU-') or len(expected_final_uuid) < 12:
            return False
        if segments[-1][-1]['uuid'] != expected_final_uuid:
            return False
    elif expected_final_uuid is not None and segments[-1][-1]['uuid'] != str(expected_final_uuid):
        return False
    return True


def _resume_ckpt_valid_for_launch_s65n(
    rk,
    expected_fp: dict,
    target_steps: int,
    allow_full_step: bool = False,
    require_cuda_rng: bool = True,
) -> bool:
    """Strictly verify a mid-training `.resume.pt` snapshot is GENUINELY recoverable AND executable (R6-01/R7-01/R8-01):
      - Exact `resume_fingerprint`, strict non-bool int `step == actual_optimizer_updates` (`0 < step < target_steps`)
      - Required metadata (`cumulative_wall_sec >= 0`, `cudagraph_history` list of dicts, `best_src in ('ema','raw')`,
        finite `best_score`, `0 <= best_step <= step`, non-empty `best_sd` whenever `best_step > 0`)
      - Contiguous exact-length CPU (`5056B uint8`, verified via real `torch.Generator().set_state`) & CUDA (`16B uint8`
        contiguous Philox state with `offset % 4 == 0`) RNG ByteTensors + real NumPy `bit_generator.state` load
      - REAL CPU `WhatIfS65N.load_state_dict(..., strict=True)` on `model_state`, `ema_state`, `best_sd`
      - REAL CPU `AdamW.load_state_dict(opt_state)` verifying required group hyperparams (`betas`, `eps`, `lr`,
        `weight_decay`), 100% trainable-parameter state coverage (`step == r_upd`, finite matching-shape `exp_avg` &
        non-negative `exp_avg_sq`), AND executing a REAL dry-run `opt_chk.step()` advancing every param to `r_upd + 1`!
      - Strict `ecc_trace` prefix (every checkpoint positive int step) 1:1 equal to strictly increasing `history` steps!"""
    if not isinstance(rk, dict):
        return False
    if rk.get('resume_fingerprint') != expected_fp:
        return False
    r_step = rk.get('step')
    r_upd = rk.get('actual_optimizer_updates')
    if (not _exact_int_s65n(r_step)) or (not _exact_int_s65n(r_upd)):
        return False
    if r_step <= 0 or r_upd != r_step:
        return False
    if allow_full_step:
        if r_step > int(target_steps):
            return False
    else:
        if r_step >= int(target_steps):
            return False
    req_dict_keys = ('model_state', 'ema_state', 'opt_state', 'rng_tr_state', 'rng_hd_state')
    for k in req_dict_keys:
        if not isinstance(rk.get(k), dict) or len(rk[k]) == 0:
            return False
    # Metadata directly consumed by `train_arm_s65n` on resume (R8-01 §3.4)
    cwall = rk.get('cumulative_wall_sec')
    if isinstance(cwall, bool) or not isinstance(cwall, (int, float)) or not math.isfinite(float(cwall)) or float(cwall) < 0.0:
        return False
    cgh = rk.get('cudagraph_history')
    if not isinstance(cgh, list) or any(not isinstance(x, dict) for x in cgh):
        return False
    if rk.get('best_src') not in ('ema', 'raw'):
        return False
    # Contiguous PyTorch CPU & CUDA RNG ByteTensors (C++ `Generator.h` contract)
    cpu_rng = rk.get('torch_cpu_rng_state')
    exp_cpu_rng_len = int(torch.get_rng_state().numel())
    if not (
        isinstance(cpu_rng, torch.Tensor) and cpu_rng.dtype == torch.uint8
        and cpu_rng.ndim == 1 and cpu_rng.is_contiguous() and int(cpu_rng.numel()) == exp_cpu_rng_len
    ):
        return False
    try:
        _g_cpu = torch.Generator()
        _g_cpu.set_state(cpu_rng)
    except Exception:
        return False
    if require_cuda_rng:
        cuda_rng = rk.get('torch_cuda_rng_state')
        if not (
            isinstance(cuda_rng, torch.Tensor) and cuda_rng.dtype == torch.uint8
            and cuda_rng.ndim == 1 and cuda_rng.is_contiguous() and int(cuda_rng.numel()) == 16
        ):
            return False
        _philox_off = int.from_bytes(bytes(cuda_rng[8:16].tolist()), byteorder='little', signed=False)
        if (_philox_off % 4) != 0:
            return False
    bs_v = rk.get('best_score')
    if isinstance(bs_v, bool) or not isinstance(bs_v, (int, float)) or not math.isfinite(float(bs_v)):
        return False
    bst_v = rk.get('best_step')
    if (not _exact_int_s65n(bst_v)) or bst_v < 0 or bst_v > r_step:
        return False
    if 'best_sd' not in rk:
        return False
    best_sd = rk.get('best_sd')
    if bst_v > 0:
        if not isinstance(best_sd, dict) or len(best_sd) == 0:
            return False
    elif best_sd is not None and (not isinstance(best_sd, dict) or len(best_sd) == 0):
        return False
    if not _ecc_trace_prefix_valid_s65n(rk.get('ecc_trace'), expected_last_step=r_step):
        return False
    hist_l = rk.get('history')
    if not isinstance(hist_l, list) or len(hist_l) == 0:
        return False
    hist_steps = []
    for h_e in hist_l:
        if not isinstance(h_e, dict) or not _exact_int_s65n(h_e.get('step')) or h_e['step'] <= 0:
            return False
        hist_steps.append(h_e['step'])
    if hist_steps != sorted(set(hist_steps)) or hist_steps[-1] != r_step:
        return False
    ckpt_steps = [e['step'] for e in rk['ecc_trace'] if e.get('event') == 'checkpoint']
    if ckpt_steps != hist_steps:
        return False
    # Genuine recoverability + execution dry-run (R7-01/R8-01/R9-01A/R9-01B):
    # Independently verify exact keys/shapes/dtypes/finiteness of `model_state`, `ema_state`, `best_sd`,
    # load DEEP-COPIED `model_state` + DEEP-COPIED `opt_state` so `rk` is NEVER mutated in-place,
    # verify 100% trainable-param AdamW coverage, and execute one real CPU `opt_chk.step()`!
    try:
        for rk_rng in ('rng_tr_state', 'rng_hd_state'):
            _rng_chk = np.random.default_rng()
            _rng_chk.bit_generator.state = rk[rk_rng]
        m_cfg = expected_fp.get('model_cfg')
        if not isinstance(m_cfg, dict):
            return False
        m_chk = WhatIfS65N(**m_cfg)
        ref_sd = m_chk.state_dict()
        ref_keys = set(ref_sd.keys())

        def _sd_exact_finite(sd_cand) -> bool:
            if not isinstance(sd_cand, dict) or set(sd_cand.keys()) != ref_keys:
                return False
            for k_s, ref_t in ref_sd.items():
                v_s = sd_cand[k_s]
                if not isinstance(v_s, torch.Tensor):
                    return False
                if tuple(v_s.shape) != tuple(ref_t.shape) or v_s.dtype != ref_t.dtype:
                    return False
                if v_s.is_floating_point() and not bool(torch.isfinite(v_s).all().item()):
                    return False
            return True

        if not _sd_exact_finite(rk['model_state']):
            return False
        if not _sd_exact_finite(rk['ema_state']):
            return False
        if best_sd is not None and not _sd_exact_finite(best_sd):
            return False
        # Load `ema_state`/`best_sd` first, then ALWAYS load DEEP-COPIED `model_state` LAST for `opt_chk.step()` (R9-01B)!
        m_chk.load_state_dict(copy.deepcopy(rk['ema_state']), strict=True)
        if best_sd is not None:
            m_chk.load_state_dict(copy.deepcopy(best_sd), strict=True)
        m_chk.load_state_dict(copy.deepcopy(rk['model_state']), strict=True)

        opt_s = rk['opt_state']
        if not isinstance(opt_s.get('param_groups'), list) or len(opt_s['param_groups']) == 0:
            return False
        if not isinstance(opt_s.get('state'), dict) or len(opt_s['state']) == 0:
            return False
        opt_chk = torch.optim.AdamW(
            m_chk.get_param_groups(
                lr=float(expected_fp['lr']),
                wd_kin=float(expected_fp['wd_kin']),
                wd_con=float(expected_fp['wd_con']),
            )
        )
        # CRITICAL (R9-01A): Deep-copy `opt_state` BEFORE loading so dry-run `opt_chk.step()` NEVER mutates `rk` in-place!
        opt_chk.load_state_dict(copy.deepcopy(opt_s))
        # Verify required AdamW param_group fields (`betas`, `eps`, `lr`, `weight_decay`)
        all_opt_params = []
        for g in opt_chk.param_groups:
            betas = g.get('betas')
            if not isinstance(betas, (tuple, list)) or len(betas) != 2:
                return False
            for bv in betas:
                if isinstance(bv, bool) or not isinstance(bv, (int, float)) or not (0.0 < float(bv) < 1.0):
                    return False
            for gk, allow_zero in (('eps', False), ('lr', True), ('weight_decay', True)):
                gv = g.get(gk)
                if isinstance(gv, bool) or not isinstance(gv, (int, float)) or not math.isfinite(float(gv)):
                    return False
                if (float(gv) < 0.0) if allow_zero else (float(gv) <= 0.0):
                    return False
            all_opt_params.extend(g['params'])
        # 100% trainable-parameter coverage (all 4 Stage 65n arms update 100% of requires_grad params!)
        if len(all_opt_params) == 0 or len(opt_chk.state) != len(all_opt_params):
            return False
        for p in all_opt_params:
            if p not in opt_chk.state or not isinstance(opt_chk.state[p], dict):
                return False
            st_v = opt_chk.state[p]
            for req_sk in ('step', 'exp_avg', 'exp_avg_sq'):
                if req_sk not in st_v:
                    return False
            sv = st_v['step']
            if torch.is_tensor(sv):
                if sv.ndim != 0 or not math.isfinite(float(sv.item())) or float(sv.item()) != float(r_upd):
                    return False
            elif not _exact_int_s65n(sv, r_upd):
                return False
            ea, easq = st_v['exp_avg'], st_v['exp_avg_sq']
            if not (isinstance(ea, torch.Tensor) and isinstance(easq, torch.Tensor)):
                return False
            if tuple(ea.shape) != tuple(p.shape) or tuple(easq.shape) != tuple(p.shape):
                return False
            if ea.dtype != p.dtype or easq.dtype != p.dtype:
                return False
            if (not bool(torch.isfinite(ea).all().item())) or (not bool(torch.isfinite(easq).all().item())) or float(easq.min().item()) < 0.0:
                return False
            p.grad = torch.zeros_like(p)
        # Actually execute one CPU `opt_chk.step()` on isolated deep-copied `model_state` + `opt_state`!
        opt_chk.step()
        for p in all_opt_params:
            sv_after = opt_chk.state[p]['step']
            sv_val = float(sv_after.item()) if torch.is_tensor(sv_after) else float(sv_after)
            if sv_val != float(r_upd + 1) or not bool(torch.isfinite(p.detach()).all().item()):
                return False
    except Exception:
        return False
    return True


_TRAIN_SHARDS_SHA_CACHE_S65N: Dict[Tuple, str] = {}


def _train_shards_manifest_sha256_s65n(data_mode: str, domains: List[str], force_rehash: bool = False) -> str:
    """Compute deterministic SHA-256 fingerprint over ALL training shard files; cache is strictly keyed on
    live `(path, size, mtime_ns, ctime_ns, inode)` of EVERY shard so ANY file edit immediately invalidates cache!"""
    from whatif.stage65m_seven.train_seven_s65m import SHARDS_SINGLE_TOTAL_S65M, SHARDS_WIDE5X_PER_DOM_S65M
    shard_paths = []
    stat_sig = []
    for dom in domains:
        for i in range(SHARDS_WIDE5X_PER_DOM_S65M):
            sp = DATA_S65M / 'train_wide5x' / f'{dom}_shard{i}.pt'
            st = sp.stat()
            shard_paths.append(sp)
            stat_sig.append((str(sp), int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns), int(st.st_ino)))
        if data_mode == 'single_65k':
            for i in range(SHARDS_WIDE5X_PER_DOM_S65M, SHARDS_SINGLE_TOTAL_S65M):
                sp = DATA_S65M / 'train_single_ext' / f'{dom}_shard{i}.pt'
                st = sp.stat()
                shard_paths.append(sp)
                stat_sig.append((str(sp), int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns), int(st.st_ino)))
    key = (str(data_mode), tuple(domains), tuple(stat_sig))
    if (not force_rehash) and key in _TRAIN_SHARDS_SHA_CACHE_S65N:
        return _TRAIN_SHARDS_SHA_CACHE_S65N[key]
    h = hashlib.sha256()
    for sp in shard_paths:
        h.update(f'{sp.relative_to(DATA_S65M)}:{sp.stat().st_size}:{_sha256_file(sp)}\n'.encode('utf-8'))
    digest = h.hexdigest()
    _TRAIN_SHARDS_SHA_CACHE_S65N[key] = digest
    return digest


def expected_train_fingerprint_s65n(
    arm_name: str,
    seed: int = 6501,
    steps: Optional[int] = None,
    bs_per_dom: int = 2,
    grad_accum: int = 8,
    lr: float = 1.2e-3,
    wd_kin: float = 1e-3,
    wd_con: float = 1e-3,
    huber_beta: float = 2.5,
    ema_decay: float = 0.994,
) -> dict:
    spec = ARMS_S65N[arm_name]
    doms = list(spec['domains'])
    eff_steps = int(steps) if steps is not None else int(spec['steps'])
    return dict(
        arm_name=arm_name,
        seed=int(seed),
        steps=int(eff_steps),
        bs_per_dom=int(bs_per_dom),
        grad_accum=int(grad_accum),
        lr=float(lr),
        wd_kin=float(wd_kin),
        wd_con=float(wd_con),
        huber_beta=float(huber_beta),
        ema_decay=float(ema_decay),
        data_mode=spec['data_mode'],
        abduct_loss_weight=float(spec['abduct_loss_weight']),
        pwsb_prefix_xroot_weight=float(spec['pwsb_prefix_xroot_weight']),
        train_shards_sha256=_train_shards_manifest_sha256_s65n(spec['data_mode'], doms),
        model_cfg=spec['model_cfg'],
        source_sha256=_source_hashes_pred_s65n(),
    )


def _final_ckpt_reusable_s65n(
    ck_ex: dict,
    arm_name: str,
    seed: int,
    steps: int,
    expected_fp: dict,
) -> bool:
    """Strictly verify a final checkpoint binds exact arm, seed, updates, FULL training fingerprint (incl. shard SHA),
    state_dict SHA, and complete healthy ECC trace before reuse!"""
    if not isinstance(ck_ex, dict):
        return False
    return (
        ck_ex.get('arm_name') == arm_name
        and _exact_int_s65n(ck_ex.get('seed'), seed)
        and _exact_int_s65n(ck_ex.get('actual_optimizer_updates'), steps)
        and ck_ex.get('model_cfg') == expected_fp['model_cfg']
        and ck_ex.get('train_source_sha256') == expected_fp['source_sha256']
        and ck_ex.get('train_shards_sha256') == expected_fp['train_shards_sha256']
        and ck_ex.get('resume_fingerprint') == expected_fp
        and isinstance(ck_ex.get('state_dict'), dict)
        and len(ck_ex['state_dict']) > 50
        and _state_dict_sha256(ck_ex['state_dict']) == ck_ex.get('trained_sha256')
        and _ecc_trace_complete_s65n(
            ck_ex.get('ecc_trace'), expected_final_uuid=ck_ex.get('gpu_ref'),
            require_all_segments_closed=False, require_final_uuid=True,
        )
    )


def _source_hashes_pred_s65n() -> dict:
    return {
        rel: _sha256_file(ROOT / rel)
        for rel in (
            'whatif/stage65n_hist6_pwsb_ctrl/__init__.py',
            'whatif/stage65n_hist6_pwsb_ctrl/model_s65n.py',
            'whatif/stage65n_hist6_pwsb_ctrl/train_s65n.py',
            'whatif/stage65n_hist6_pwsb_ctrl/eval_s65n.py',
        )
    }


def _apply_hist_drop_s65n(
    batch: dict,
    drop_prob: float,
    rng: np.random.Generator,
    use_pwsb: bool = False,
    forced_drops: Optional[np.ndarray] = None,
) -> dict:
    """Paired-aware causal history dropout guaranteeing exact PWSB cold-start, deduplication, and cross-root semantics!

    For non-PWSB (`use_pwsb=False`):
      - Drops each root independently with probability `drop_prob`: sets `hist_valid[:, :-1] = 0`, zeroes leading
        `ent_hist[:, :-1]`, `pro_hist[:, :-1]`, and `act_hist_node`.

    For PWSB (`use_pwsb=True`, interleaved ordered pairs `(2p, 2p+1)`):
      - All 4 paired drop combinations `(d1, d2)` are handled consistently:
        * `(False, False)`: preserve `pwsb_pair_valid[p]` & deduplicated `pwsb_dedup_w2[p]`.
        * `(True,  False)`: root 1 dropped (`mu_0`, zero evidence) => set `pwsb_pair_valid[p] = 0.0` (no cross-root
          supervision / no inheritance from dropped root 1) AND set `pwsb_dedup_w2[p, :] = 1.0` (root 2 retains 100%
          of its OWN valid transitions without wrongly excluding transitions overlapping dropped root 1!).
        * `(False, True )`: root 2 dropped => set `pwsb_pair_valid[p] = 0.0` AND `pwsb_dedup_w2[p, :] = 0.0`
          so root 2 strictly cold-starts at exact `mu_0` without inheriting root 1's posterior!
        * `(True,  True )`: both dropped => `pwsb_pair_valid[p] = 0.0` AND `pwsb_dedup_w2[p, :] = 0.0` (both `mu_0`).
    """
    b_sz = int(batch['ent_hist'].shape[0])
    if forced_drops is not None:
        drop_np = np.asarray(forced_drops, dtype=bool)
        assert drop_np.shape == (b_sz,)
    else:
        if float(drop_prob) <= 0.0:
            return batch
        drop_np = rng.random(b_sz) < float(drop_prob)

    if not bool(drop_np.any()):
        return batch

    out = dict(batch)
    dev = batch['ent_hist'].device
    drop_t = torch.from_numpy(drop_np).to(dev)
    keep_t = (~drop_t).float()

    eh = batch['ent_hist'].clone()
    ph = batch['pro_hist'].clone()
    ah = batch['act_hist_node'].clone()
    hv = batch['hist_valid'].clone()

    eh[:, :-1] = eh[:, :-1] * keep_t[:, None, None, None]
    ph[:, :-1] = ph[:, :-1] * keep_t[:, None, None]
    ah = ah * keep_t[:, None, None, None, None]
    hv[:, :-1] = hv[:, :-1] * keep_t[:, None]
    # Keep root frame `t` valid (`hv[:, -1] == 1.0`)
    out['ent_hist'] = eh
    out['pro_hist'] = ph
    out['act_hist_node'] = ah
    out['hist_valid'] = hv

    if use_pwsb:
        assert b_sz % 2 == 0 and 'pwsb_dedup_w2' in batch and 'pwsb_pair_valid' in batch
        d1 = drop_t[0::2]
        d2 = drop_t[1::2]
        pv = batch['pwsb_pair_valid'].clone()
        w2 = batch['pwsb_dedup_w2'].clone()
        # Any dropped root invalidates cross-root inheritance & supervision
        any_d = d1 | d2
        pv = torch.where(any_d, torch.zeros_like(pv), pv)
        # Case (d1=True, d2=False): root 1 contributed zero evidence -> root 2 keeps ALL its own valid transitions!
        only_d1 = d1 & (~d2)
        w2 = torch.where(only_d1[:, None], torch.ones_like(w2), w2)
        # Case d2=True (either (False, True) or (True, True)): root 2 cold-starts strictly at mu_0!
        w2 = torch.where(d2[:, None], torch.zeros_like(w2), w2)
        out['pwsb_pair_valid'] = pv
        out['pwsb_dedup_w2'] = w2

    return out


def build_model_s65n(arm_name: str, seed: int, device, ref_scales: dict) -> Tuple[WhatIfS65N, dict]:
    assert arm_name in ARMS_S65N, f'Unknown Stage 65n arm: {arm_name}'
    spec = ARMS_S65N[arm_name]
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    cfg = dict(spec['model_cfg'])
    m = WhatIfS65N(**cfg).to(device)
    m.load_scales_from_ref(ref_scales)
    assert m.dom_emb is None
    return m, cfg


class CUDAGraphTrainerS65N:
    """Static-shape `torch.cuda.CUDAGraph` training engine for Stage 65n (`tf_h in {1, 2, 3}`).

    Memory-pool safety invariant:
      - ALL persistent tensors (`model` params, `p.grad`, `static_batch`, scalar controls, and `static_losses`)
        are allocated OUTSIDE the CUDA Graph private pool prior to capture.
      - Inside each graph (`tf_h in {1, 2, 3}`), ONLY strictly ephemeral forward/backward activations reside in
        the shared `graph_pool`, and `loss_t` is copied into the pre-allocated outside-pool `static_losses[h_tf]`
        before exiting replay — guaranteeing zero cross-graph live-tensor aliasing while keeping peak VRAM ~3.9 GiB!
    """

    def __init__(
        self,
        model: WhatIfS65N,
        sample_batch: dict,
        grad_accum: int = 8,
        huber_beta: float = 2.5,
        abduct_loss_weight: float = 1.0,
        pwsb_prefix_xroot_weight: float = 0.0,
        use_bf16: bool = True,
    ):
        self.model = model
        self.dev = next(model.parameters()).device
        self.grad_accum = int(grad_accum)
        self.huber_beta = float(huber_beta)
        self.abduct_loss_weight = float(abduct_loss_weight)
        self.pwsb_prefix_xroot_weight = float(pwsb_prefix_xroot_weight)
        self.use_bf16 = bool(use_bf16)
        self.tf_h_choices = (1, 2, 3)

        self.keys = list(BATCH_TRAIN_KEYS_S65) + (['pwsb_dedup_w2', 'pwsb_pair_valid'] if model.use_pwsb else [])
        self.static_batch = {k: sample_batch[k].detach().clone().to(self.dev) for k in self.keys}
        self.static_shapes = {k: list(v.shape) for k, v in self.static_batch.items()}
        self.gate_soft_t = torch.tensor(0.25, device=self.dev, dtype=torch.float32)
        self.gate_warmup_t = torch.tensor(0.0, device=self.dev, dtype=torch.float32)
        self.sp_ramp_t = torch.tensor(0.0, device=self.dev, dtype=torch.float32)
        # Pre-allocate persistent loss buffers OUTSIDE the CUDA Graph pool!
        self.static_losses = {h_tf: torch.zeros((), device=self.dev, dtype=torch.float32) for h_tf in self.tf_h_choices}
        self.graphs = {}
        self.graph_pool = None
        self.captured_ok = False
        self.capture_error = None
        self.capture_wall_sec = 0.0
        self.outside_pool_outputs = True

        for p in self.model.parameters():
            if p.requires_grad and p.grad is None:
                p.grad = torch.zeros_like(p)
        self._grad_ptrs = {n: p.grad.data_ptr() for n, p in self.model.named_parameters() if p.requires_grad and p.grad is not None}
        self._capture_all()

    def _compute_loss(self, h_tf: int):
        return compute_total_loss_s65n(
            self.model, self.static_batch, self.gate_soft_t, self.gate_warmup_t, self.sp_ramp_t,
            tf_h=h_tf, huber_beta=self.huber_beta,
            abduct_loss_weight=self.abduct_loss_weight,
            pwsb_prefix_xroot_weight=self.pwsb_prefix_xroot_weight,
        ) / float(self.grad_accum)

    def _capture_all(self):
        t0 = time.perf_counter()
        self.model.train()
        stream = torch.cuda.Stream(device=self.dev)
        stream.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(stream):
            for h_tf in self.tf_h_choices:
                for _ in range(3):
                    self.zero_grad()
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16, cache_enabled=False):
                        loss = self._compute_loss(h_tf)
                    loss.backward()
                    del loss
        torch.cuda.current_stream(self.dev).wait_stream(stream)
        torch.cuda.synchronize(self.dev)
        if hasattr(torch.autograd.graph, 'set_override_stale_capture_stream'):
            torch.autograd.graph.set_override_stale_capture_stream(True)

        # Share ONE ephemeral activation pool across mutually-exclusive sequential `tf_h` graphs while keeping ALL
        # persistent inputs/outputs/grads strictly OUTSIDE the pool (verified with 8-microbatch interleaved parity!).
        self.graph_pool = torch.cuda.graphs.graph_pool_handle()
        for h_tf in self.tf_h_choices:
            self.zero_grad()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.graph_pool):
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16, cache_enabled=False):
                    loss_t = self._compute_loss(h_tf)
                self.static_losses[h_tf].copy_(loss_t.detach().float())
                loss_t.backward()
                del loss_t
            self.graphs[h_tf] = g
        self.zero_grad()
        torch.cuda.synchronize(self.dev)
        self.captured_ok = True
        self.capture_wall_sec = float(time.perf_counter() - t0)

    def zero_grad(self):
        for p in self.model.parameters():
            if p.grad is not None:
                p.grad.zero_()

    def release(self):
        self.graphs.clear()
        self.graph_pool = None
        self.static_losses.clear()
        self.static_batch.clear()
        self.captured_ok = False
        gc.collect()
        if self.dev.type == 'cuda':
            torch.cuda.empty_cache()

    def validate_and_copy(self, batch: dict, step: int, tf_h: int):
        """Pre-replay validation & input copy (zero mutation to `p.grad`; safe to fall back to eager on exception!)."""
        self.model.train()
        if int(tf_h) not in self.graphs:
            raise KeyError(f'Unsupported tf_h={tf_h} for CUDA Graph replay')
        for n, p in self.model.named_parameters():
            if n in self._grad_ptrs:
                assert p.grad is not None and p.grad.data_ptr() == self._grad_ptrs[n], (
                    f'CUDA Graph grad pointer changed for {n}!'
                )
        for k in self.keys:
            assert list(batch[k].shape) == self.static_shapes[k], (
                f'Static shape mismatch for {k}: got {list(batch[k].shape)} vs expected {self.static_shapes[k]}'
            )
            self.static_batch[k].copy_(batch[k])
        self.gate_warmup_t.fill_(0.0)
        self.gate_soft_t.fill_(0.25)
        sr = min(1.0, max(0.0, (float(step) - 600.0) / 1000.0))
        self.sp_ramp_t.fill_(sr)

    def replay_only(self, tf_h: int) -> float:
        """Execute captured graph replay & read outside-pool loss scalar (mutates `p.grad`!)."""
        self.graphs[int(tf_h)].replay()
        return float(self.static_losses[int(tf_h)].item())

    def micro_step(self, batch: dict, step: int, tf_h: int) -> float:
        self.validate_and_copy(batch, step, tf_h)
        return self.replay_only(tf_h)


def run_micro_step_with_fallback_s65n(
    cg_trainer: Optional[CUDAGraphTrainerS65N],
    cg_meta: dict,
    model: WhatIfS65N,
    batch: dict,
    step: int,
    tf_h: int,
    grad_accum: int,
    huber_beta: float,
    abduct_loss_weight: float,
    pwsb_prefix_xroot_weight: float,
    gs_t: torch.Tensor,
    gw_t: torch.Tensor,
    sr_t: torch.Tensor,
) -> Tuple[float, Optional[CUDAGraphTrainerS65N]]:
    """Execute one micro-step via CUDA Graph when active, with SAFE pre-replay fallback to eager!

    B02 invariant: ONLY pre-replay validation/copy errors (`validate_and_copy`) trigger eager fallback,
    guaranteeing ZERO double-backward gradient accumulation if an error ever occurs post-replay!
    """
    if cg_trainer is not None:
        try:
            cg_trainer.validate_and_copy(batch, step, tf_h)
        except Exception as exc:
            cg_meta['active'] = False
            cg_meta['fallback_step'] = int(step)
            cg_meta['fallback_reason'] = f'pre_replay_fallback:{exc!r}'
            cg_trainer.release()
            cg_trainer = None
            print(f'[CUDAGRAPH-S65N PRE-REPLAY FALLBACK @step={step}] {exc!r}', flush=True)
        else:
            # Post-validation replay: never catch & re-run backward on top of partially mutated gradients!
            loss_v = cg_trainer.replay_only(tf_h)
            cg_meta['n_cg_micro_steps'] = int(cg_meta.get('n_cg_micro_steps', 0)) + 1
            return loss_v, cg_trainer

    model.train()
    dev = next(model.parameters()).device
    sr_t.fill_(min(1.0, max(0.0, (float(step) - 600.0) / 1000.0)))
    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda'), cache_enabled=False):
        l_m = compute_total_loss_s65n(
            model, batch, gs_t, gw_t, sr_t, tf_h=tf_h, huber_beta=huber_beta,
            abduct_loss_weight=abduct_loss_weight,
            pwsb_prefix_xroot_weight=pwsb_prefix_xroot_weight,
        ) / float(grad_accum)
    l_m.backward()
    cg_meta['n_eager_micro_steps'] = int(cg_meta.get('n_eager_micro_steps', 0)) + 1
    return float(l_m.item()), None


def _load_real_6step_same_ep_batches_s65n(
    dev: torch.device, rng: np.random.Generator, bs_per_dom: int = 2, n_batches: int = 8,
) -> Tuple[List[dict], list]:
    """Load `n_batches` DISTINCT genuine production-sized (`bs_per_dom * 8 = 16`) 6-step same-episode pair batches."""
    assert bs_per_dom % 2 == 0 and bs_per_dom >= 2
    n_pairs_per_dom = bs_per_dom // 2
    ev_dir = DATA_S65M / 'eval_splits'
    dom_data = {}
    dom_groups = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = torch.load(ev_dir / f'{dom}_val_phys_id.pt', map_location='cpu', weights_only=False)
        assert int(d['ent_hist'].shape[1]) == HIST_FRAMES_6_S65N
        seeds = d['ep_seed'].cpu().numpy()
        steps = d['ep_step'].cpu().numpy()
        by_ep = {}
        for idx_r in range(len(seeds)):
            by_ep.setdefault(int(seeds[idx_r]), []).append((int(steps[idx_r]), idx_r))
        groups = [sorted(v, key=lambda x: x[0]) for v in by_ep.values() if len(v) >= 2]
        assert len(groups) >= n_pairs_per_dom, f'{dom}: insufficient multi-root episodes ({len(groups)})'
        dom_data[dom] = d
        dom_groups[dom] = groups

    batches = []
    pair_meta_0 = []
    batch_fingerprints = []
    for bi in range(int(n_batches)):
        parts = {k: [] for k in BATCH_TRAIN_KEYS_S65}
        dedup_w2_list = []
        pair_valid_list = []
        fp_bi = []
        for dom in OFFICIAL_DOMAINS_S54:
            d = dom_data[dom]
            groups = dom_groups[dom]
            # Strided disjoint slice per batch index so ALL `n_batches` micro-batches are strictly distinct!
            chosen = [int((bi * n_pairs_per_dom + k_i) % len(groups)) for k_i in range(n_pairs_per_dom)]
            for gi in chosen:
                g = groups[gi]
                t1, i1 = g[0]
                t2, i2 = g[-1]
                assert t1 < t2 and int(d['ep_seed'][i1].item()) == int(d['ep_seed'][i2].item())
                idx_t = torch.tensor([i1, i2], dtype=torch.long)
                for k in BATCH_TRAIN_KEYS_S65:
                    parts[k].append(d[k][idx_t])
                w2 = [1.0 if ((t2 - HIST_STEPS_6_S65N + ti + 1) > t1) else 0.0 for ti in range(HIST_STEPS_6_S65N)]
                dedup_w2_list.append(w2)
                pair_valid_list.append(1.0)
                fp_bi.append((dom, int(d['ep_seed'][i1].item()), int(t1), int(t2)))
                if bi == 0:
                    pair_meta_0.append(dict(domain=dom, ep_seed=int(d['ep_seed'][i1].item()), t1=int(t1), t2=int(t2), w2=w2))
        b = {k: torch.cat(parts[k], dim=0).to(dev) for k in BATCH_TRAIN_KEYS_S65}
        b['pwsb_dedup_w2'] = torch.tensor(dedup_w2_list, dtype=torch.float32, device=dev)
        b['pwsb_pair_valid'] = torch.tensor(pair_valid_list, dtype=torch.float32, device=dev)
        assert 'phys_params' not in b and int(b['ent_hist'].shape[0]) == bs_per_dom * len(OFFICIAL_DOMAINS_S54)
        assert bool((b['hist_valid'][:, 0] == 0.0).any().item())
        batches.append(b)
        batch_fingerprints.append(hashlib.sha256(json.dumps(fp_bi).encode('utf-8')).hexdigest()[:16])
    assert len(set(batch_fingerprints)) == int(n_batches), f'Expected {n_batches} distinct micro-batches, got {batch_fingerprints}'
    return batches, pair_meta_0, batch_fingerprints


def _verify_mid_ridge_edge_cases_s65n() -> dict:
    """Unit-verify F03 shape safety of `fit_and_score_mid_ridge_s65n` for D=0, D=1, D=3, and constant-variance targets."""
    from whatif.stage65n_hist6_pwsb_ctrl.eval_s65n import fit_and_score_mid_ridge_s65n
    rng = np.random.default_rng(6501)
    xf = rng.normal(size=(40, 8))
    xe = rng.normal(size=(30, 8))
    alphas = np.logspace(-4, 3, 8)

    # D=0 (empty target)
    r0, n0 = fit_and_score_mid_ridge_s65n(xf, np.zeros((40, 0)), xe, np.zeros((30, 0)), alphas)
    assert math.isnan(r0) and n0 == 0
    # D=1 (single active target dim — sklearn 1.9 squeezes predict to 1D!)
    w1 = rng.normal(size=(8, 1))
    yf1 = xf @ w1 + 0.01 * rng.normal(size=(40, 1))
    ye1 = xe @ w1 + 0.01 * rng.normal(size=(30, 1))
    r1, n1 = fit_and_score_mid_ridge_s65n(xf, yf1, xe, ye1, alphas)
    assert math.isfinite(r1) and r1 > 0.95 and n1 == 1
    # D=3 with 2 zero-variance columns (only 1 survives fit-half screen!)
    yf3_1 = np.concatenate([yf1, np.zeros((40, 2))], axis=1)
    ye3_1 = np.concatenate([ye1, np.zeros((30, 2))], axis=1)
    r31, n31 = fit_and_score_mid_ridge_s65n(xf, yf3_1, xe, ye3_1, alphas)
    assert math.isfinite(r31) and r31 > 0.95 and n31 == 1
    # Constant eval variance
    r_const, n_const = fit_and_score_mid_ridge_s65n(xf, yf1, xe, np.ones((30, 1)) * 3.0, alphas)
    assert math.isnan(r_const) and n_const == 1
    return dict(d0_nan=True, d1_r2=r1, d3_screened_to_1_r2=r31, const_eval_nan=True)


def verify_models_s65n(arms_to_verify=None, device: str = 'cuda:0', seed: int = 6501, gpu_uuid: Optional[str] = None) -> dict:
    """Comprehensive pre-launch verification at exact PRODUCTION micro-batch `B=16, grad_accum=8` (`eff_bs=128`) covering:
      1. Architecture invariants (1a non-vacuous `kin->passive`, 1b `z_kin=8`, 2a vs 2b separation, 0 action leak,
         0 leading `hist_valid=0` leak, `recompute_prior_g_s65l` parity, substep order sensitivity).
      2. Paired PWSB `hist_drop` verification across ALL 4 combinations `(0,0), (1,0), (0,1), (1,1)` (F01).
      3. Production `B=16x8=128` CUDA Graph verification (outside-pool persistent tensors, shared ephemeral pool):
         - Full `grad_accum=8` on 8 DISTINCT `B=16` micro-batches (`tf_h = 1,3,2,1,2,3,1,2`) + `clip_grad_norm_` +
           `opt.step()` + `_update_ema()`, checking BOTH updated model weights & EMA weights vs eager twin!
         - Production `contact_dropout=0.03` CUDA Graph capture: verifies active stochastic dropout,
           real opt/EMA movement, and matched-condition `speedup_x > 1.0`!
         - Safe pre-replay recoverable exception fallback verification (zero double-backward!).
      4. `M-ID` single-dim / zero-dim / constant-variance `RidgeCV` unit tests (F03).
      5. Live Protocol 1B canonical future-donor audit + causal-past-only execution test (B01 / F05).
      6. Real 2-step uninterrupted vs 1-step-save + CG-capture-before-RNG-restore + 1-step-resume parity test (B03 / F07)!
    """
    dev = torch.device(device)
    RES_S65N.mkdir(parents=True, exist_ok=True)
    ecc_trace = []
    ecc_p = RES_S65N / f'ecc_anomaly_verify_models_s{int(seed)}_pid{os.getpid()}.json'
    ecc_s = resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context='verify_models_s65n_start',
    )
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    mid_edge_audit = _verify_mid_ridge_edge_cases_s65n()
    ref_scales = ensure_ref_init_sd_s65(seed=6501)
    prod_bs_per_dom, prod_grad_accum = 2, 8
    prod_micro_bs = prod_bs_per_dom * len(OFFICIAL_DOMAINS_S54)
    assert prod_micro_bs * prod_grad_accum == 128
    batches_pair, pair_meta, batch_fps = _load_real_6step_same_ep_batches_s65n(
        dev, np.random.default_rng(29), bs_per_dom=prod_bs_per_dom, n_batches=prod_grad_accum,
    )
    batches_plain = [{k: b[k] for k in BATCH_TRAIN_KEYS_S65} for b in batches_pair]

    target_arms = arms_to_verify if arms_to_verify else list(ARMS_S65N.keys())
    report = dict(
        seed=int(seed),
        verified_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        production_bs_per_dom=prod_bs_per_dom,
        production_grad_accum=prod_grad_accum,
        production_micro_batch_size=prod_micro_bs,
        production_effective_batch_size=128,
        distinct_microbatch_fingerprints=batch_fps,
        source_sha256=_source_hashes_pred_s65n(),
        mid_ridge_edge_cases=mid_edge_audit,
        real_6step_same_ep_pairs_b0=pair_meta,
        arms={},
    )

    for arm in target_arms:
        spec = ARMS_S65N[arm]
        m, cfg = build_model_s65n(arm, seed=seed, device=dev, ref_scales=ref_scales)
        m.eval()
        b_list = batches_pair if cfg['use_pwsb'] else batches_plain
        b0 = b_list[0]
        b_sz = int(b0['ent_hist'].shape[0])
        assert b_sz == prod_micro_bs

        attr, valid = extract_attr_s57(b0)
        role = b0['role']
        is_obj = role[..., 0] > 0.5
        is_ee = role[..., 1] > 0.5
        is_pro = role[..., 3] > 0.5
        is_rob = is_ee | is_pro

        arm_rep = dict(
            n_params=int(sum(p.numel() for p in m.parameters())),
            hist_steps=int(m.hist_steps),
            z_kin_dim=int(m.z_kin_dim),
            z_con_dim=int(m.z_con_dim),
            allow_kin_to_passive=bool(m.allow_kin_to_passive),
            use_pwsb=bool(m.use_pwsb),
            use_graph_hist_abd=bool(m.use_graph_hist_abd),
            use_actor_graph_hist=bool(m.use_actor_graph_hist),
            use_substep_act_seq=bool(m.use_substep_act_seq),
        )

        # Check 1: Zero action-to-passive shortcut in abduction
        b_act_pert = dict(b0)
        b_act_pert['act_hist_node'] = (
            b0['act_hist_node'] + 0.5 * torch.randn_like(b0['act_hist_node'])
        ) * (1.0 - is_obj[:, None, None, :, None].float())
        with torch.no_grad():
            c_orig = m.abduct_cached(
                b0['ent_hist'], b0['pro_hist'], b0['act_hist_node'], attr, valid,
                b0['domain_id'], hist_valid=b0['hist_valid'],
            )
            c_ap = m.abduct_cached(
                b_act_pert['ent_hist'], b_act_pert['pro_hist'], b_act_pert['act_hist_node'], attr, valid,
                b_act_pert['domain_id'], hist_valid=b_act_pert['hist_valid'],
            )
            obj_act_leak = float((c_orig['z_con'][is_obj] - c_ap['z_con'][is_obj]).abs().max().item())
            assert obj_act_leak == 0.0
            assert int(c_orig['z_kin'].shape[-1]) == int(cfg['z_kin_dim'])
            assert int(c_orig['z_con'].shape[-1]) == int(cfg['z_con_dim'])
            arm_rep['obj_abduct_action_leak'] = obj_act_leak

        # Check 2: Real 6-step leading `hist_valid=0` zero-leak check
        inv_slots = (b0['hist_valid'] < 0.5)
        assert bool(inv_slots.any().item())
        eh_mut = b0['ent_hist'].clone()
        eh_mut[inv_slots] += 99.0
        with torch.no_grad():
            c_mut = m.abduct_cached(
                eh_mut, b0['pro_hist'], b0['act_hist_node'], attr, valid,
                b0['domain_id'], hist_valid=b0['hist_valid'],
            )
            mask_leak_con = float((c_orig['z_con'] - c_mut['z_con']).abs().max().item())
            mask_leak_kin = float((c_orig['z_kin'] - c_mut['z_kin']).abs().max().item())
            assert mask_leak_con == 0.0 and mask_leak_kin == 0.0
            arm_rep['hist6_invalid_slot_leak_con'] = mask_leak_con
            arm_rep['hist6_invalid_slot_leak_kin'] = mask_leak_kin

        # Check 3: Ordered 5-substep action encoder sensitivity
        ramp = torch.linspace(-0.5, 0.5, 5, device=dev).view(1, 1, 5, 1, 1)
        a_base_r = (b0['act_hist_node'] + ramp) * is_ee[:, None, None, :, None].float()
        a_rev_r = torch.flip(a_base_r, dims=[2])
        with torch.no_grad():
            c_r1 = m.abduct_cached(b0['ent_hist'], b0['pro_hist'], a_base_r, attr, valid, b0['domain_id'], hist_valid=b0['hist_valid'])
            c_r2 = m.abduct_cached(b0['ent_hist'], b0['pro_hist'], a_rev_r, attr, valid, b0['domain_id'], hist_valid=b0['hist_valid'])
            kin_ord_diff = float((c_r1['z_kin'][is_ee] - c_r2['z_kin'][is_ee]).abs().max().item())
            if cfg['use_substep_act_seq']:
                assert kin_ord_diff > 1e-4
            else:
                assert kin_ord_diff < 1e-5
            arm_rep['substep_order_sensitivity_kin_ee'] = kin_ord_diff

        # Check 4: `recompute_prior_g_s65l` parity + separate `e_prob_contact`/`e_prob_kin` + `kin->passive` non-vacuous check
        with torch.no_grad():
            pg_re = recompute_prior_g_s65l(
                m, b0['ent_hist'][:, -1], c_orig['h_con0'], c_orig['z_con'],
                attr, c_orig['dom_emb_bn'], c_orig['m_contact'],
            )
            assert float((pg_re - c_orig['prior_g']).abs().max().item()) < 1e-6
            out_full = m.forward_batch(b0, gate_soft=0.25)
            for req_k in ('e_prob', 'e_prob_contact', 'e_prob_contact_max', 'e_prob_kin'):
                assert req_k in out_full
            assert float(out_full['e_prob'].min().item()) >= 0.0 and float(out_full['e_prob'].max().item()) <= 1.0 + 1e-6

            m_kin_to_obj_sum = float((c_orig['m_kin'] * (is_obj[:, :, None] & is_rob[:, None, :]).float()).sum().item())
            if cfg['allow_kin_to_passive']:
                assert m_kin_to_obj_sum > 0.0 and arm_rep['n_params'] == 2371724
            else:
                assert m_kin_to_obj_sum == 0.0

            eg_w, eg_b = m.edge_gate.weight.data.clone(), m.edge_gate.bias.data.clone()
            try:
                m.edge_gate.weight.data.zero_()
                m.edge_gate.bias.data.fill_(-1e6)
                out_z0 = m.forward_batch(b0, gate_soft=0.0)
                cf_z0 = 0.0
                for ba, bb in ((0, 1), (0, 2), (1, 2)):
                    pa, pb = out_z0['pose'][:, ba, :, :, :3], out_z0['pose'][:, bb, :, :, :3]
                    cf_z0 = max(cf_z0, float(((pa - pb).abs() * is_obj[:, None, :, None].float()).max().item()))
                if cfg['allow_kin_to_passive']:
                    assert cf_z0 > 1e-5
                else:
                    assert cf_z0 == 0.0
                arm_rep['m_kin_to_obj_edge_count'] = m_kin_to_obj_sum
                arm_rep['z0con_passive_cf_max_diff'] = cf_z0
            finally:
                m.edge_gate.weight.data.copy_(eg_w)
                m.edge_gate.bias.data.copy_(eg_b)

        # Check 5: PWSB 6-step invariants + ALL 4 paired `hist_drop` combinations (F01)!
        if cfg['use_pwsb']:
            assert m.z_con_dim == 8 and m.mem_con_gru is None and m.z_con_head is None
            with torch.no_grad():
                hv_zero = torch.zeros_like(b0['hist_valid'])
                hv_zero[:, -1] = 1.0
                c_cold = m.abduct_cached(
                    b0['ent_hist'], b0['pro_hist'], b0['act_hist_node'], attr, valid,
                    b0['domain_id'], hist_valid=hv_zero,
                )
                mu0_exp = m.pwsb_prior_mu.view(1, 1, 8).expand_as(c_cold['z_con']) * valid.unsqueeze(-1)
                cold_err = float((c_cold['z_con'] - mu0_exp).abs().max().item())
                assert cold_err < 1e-6

                c_dedup = m.abduct_cached(
                    b0['ent_hist'], b0['pro_hist'], b0['act_hist_node'], attr, valid,
                    b0['domain_id'], hist_valid=b0['hist_valid'], prev_pwsb=c_orig['pwsb'],
                    pwsb_step_weights=torch.zeros((b_sz, m.hist_steps), device=dev),
                )
                dedup_err = float((c_dedup['z_con'] - c_orig['z_con']).abs().max().item())
                assert dedup_err == 0.0

                x_rel_diff = b0['ent_hist'][:, -1].clone()
                x_rel_diff[is_ee, 0:3] += 0.30
                x_rel_diff[is_ee, 9:12] += 0.50
                pg_dyn = m._compute_prior_g(x_rel_diff, c_orig['h_con0'], c_orig['z_con'], role, c_orig['dom_emb_bn'], c_orig['m_contact'])
                dyn_g_diff = float((pg_dyn - c_orig['prior_g']).abs().max().item())
                assert dyn_g_diff > 1e-4

                # Verify ALL 4 paired `hist_drop` combinations on pairs 0, 1, 2, 3!
                # pair 0: (False, False), pair 1: (True, False), pair 2: (False, True), pair 3: (True, True)
                fd = np.zeros((b_sz,), dtype=bool)
                fd[2] = True   # pair 1 root 1 dropped
                fd[5] = True   # pair 2 root 2 dropped
                fd[6] = True   # pair 3 root 1 dropped
                fd[7] = True   # pair 3 root 2 dropped
                bd = _apply_hist_drop_s65n(b0, drop_prob=0.0, rng=np.random.default_rng(1), use_pwsb=True, forced_drops=fd)
                assert float(bd['pwsb_pair_valid'][0].item()) == 1.0
                assert float((bd['pwsb_dedup_w2'][0] - b0['pwsb_dedup_w2'][0]).abs().max().item()) == 0.0
                assert float(bd['pwsb_pair_valid'][1].item()) == 0.0 and float(bd['pwsb_dedup_w2'][1].min().item()) == 1.0
                assert float(bd['pwsb_pair_valid'][2].item()) == 0.0 and float(bd['pwsb_dedup_w2'][2].max().item()) == 0.0
                assert float(bd['pwsb_pair_valid'][3].item()) == 0.0 and float(bd['pwsb_dedup_w2'][3].max().item()) == 0.0

                # Run paired abduction exactly as compute_total_loss_s65n does and verify ALL 4 cases `(0,0),(1,0),(0,1),(1,1)`!
                at_d, va_d = extract_attr_s57(bd)
                c1_d = m.abduct_cached(bd['ent_hist'][0::2], bd['pro_hist'][0::2], bd['act_hist_node'][0::2], at_d[0::2], va_d[0::2], bd['domain_id'][0::2], hist_valid=bd['hist_valid'][0::2])
                lam0_d, eta0_d = m.init_pwsb_prior(b_sz // 2, bd['ent_hist'].shape[2], dev, c1_d['pwsb'][0].dtype)
                pv_dm = (bd['pwsb_pair_valid'] > 0.5).view(-1, 1, 1)
                prev2_d = (torch.where(pv_dm, c1_d['pwsb'][0], lam0_d), torch.where(pv_dm, c1_d['pwsb'][1], eta0_d))
                c2_d = m.abduct_cached(
                    bd['ent_hist'][1::2], bd['pro_hist'][1::2], bd['act_hist_node'][1::2], at_d[1::2], va_d[1::2], bd['domain_id'][1::2],
                    hist_valid=bd['hist_valid'][1::2], prev_pwsb=prev2_d, pwsb_step_weights=bd['pwsb_dedup_w2'],
                )
                # Case (0,0): pair 0 MUST match undropped deduplicated paired posterior identically!
                c1_p0_ref = m.abduct_cached(b0['ent_hist'][0:1], b0['pro_hist'][0:1], b0['act_hist_node'][0:1], attr[0:1], valid[0:1], b0['domain_id'][0:1], hist_valid=b0['hist_valid'][0:1])
                c2_p0_ref = m.abduct_cached(
                    b0['ent_hist'][1:2], b0['pro_hist'][1:2], b0['act_hist_node'][1:2], attr[1:2], valid[1:2], b0['domain_id'][1:2],
                    hist_valid=b0['hist_valid'][1:2], prev_pwsb=c1_p0_ref['pwsb'], pwsb_step_weights=b0['pwsb_dedup_w2'][0:1],
                )
                p0_r1_same = float((c1_d['z_con'][0] - c1_p0_ref['z_con'][0]).abs().max().item())
                p0_r2_same = float((c2_d['z_con'][0] - c2_p0_ref['z_con'][0]).abs().max().item())
                # Case (1,0): standalone root 2 for pair 1 MUST match c2_d[1] identically!
                c2_p1_standalone = m.abduct_cached(
                    b0['ent_hist'][3:4], b0['pro_hist'][3:4], b0['act_hist_node'][3:4], attr[3:4], valid[3:4], b0['domain_id'][3:4], hist_valid=b0['hist_valid'][3:4],
                )
                p1_r1_cold = float((c1_d['z_con'][1] - mu0_exp[2]).abs().max().item())
                p1_r2_full = float((c2_d['z_con'][1] - c2_p1_standalone['z_con'][0]).abs().max().item())
                p2_r2_cold = float((c2_d['z_con'][2] - mu0_exp[5]).abs().max().item())
                p3_r1_cold = float((c1_d['z_con'][3] - mu0_exp[6]).abs().max().item())
                p3_r2_cold = float((c2_d['z_con'][3] - mu0_exp[7]).abs().max().item())
                all_4case_err = float(max(p0_r1_same, p0_r2_same, p1_r1_cold, p1_r2_full, p2_r2_cold, p3_r1_cold, p3_r2_cold))
                assert all_4case_err < 1e-6
                arm_rep['pwsb_hist6_audit'] = dict(
                    cold_start_err=cold_err, dedup_zero_err=dedup_err, dynamic_graph_diff=dyn_g_diff,
                    paired_hist_drop_4cases_max_err=all_4case_err,
                )

        # Check 6a: Full production `B=16`, `grad_accum=8` (`eff_bs=128`) on 8 DISTINCT micro-batches
        #           (`tf_h = 1, 3, 2, 1, 2, 3, 1, 2`) + `clip_grad_norm_` + `opt.step()` + `_update_ema()` EXACT parity vs eager twin!
        gs, gw, sr = torch.tensor(0.25, device=dev), torch.tensor(0.0, device=dev), torch.tensor(0.5, device=dev)
        m_eg = copy.deepcopy(m).to(dev)
        m_cg = copy.deepcopy(m).to(dev)
        m_eg.contact_dropout = 0.0
        m_cg.contact_dropout = 0.0
        m_eg.train()
        m_cg.train()
        ema_eg = {k: v.detach().clone() for k, v in m_eg.state_dict().items()}
        ema_cg = {k: v.detach().clone() for k, v in m_cg.state_dict().items()}
        opt_eg = torch.optim.AdamW(m_eg.get_param_groups(lr=1.2e-3, wd_kin=1e-3, wd_con=1e-3))
        opt_cg = torch.optim.AdamW(m_cg.get_param_groups(lr=1.2e-3, wd_kin=1e-3, wd_con=1e-3))

        cg_det = CUDAGraphTrainerS65N(
            m_cg, b_list[0], grad_accum=prod_grad_accum, huber_beta=2.5,
            abduct_loss_weight=spec['abduct_loss_weight'],
            pwsb_prefix_xroot_weight=spec['pwsb_prefix_xroot_weight'],
            use_bf16=True,
        )
        assert cg_det.captured_ok and cg_det.outside_pool_outputs and len(cg_det.graphs) == 3

        opt_eg.zero_grad(set_to_none=True)
        cg_det.zero_grad()
        tf_seq = (1, 3, 2, 1, 2, 3, 1, 2)
        l_eg_tot, l_cg_tot = 0.0, 0.0
        for mi, h_chk in enumerate(tf_seq):
            bm = b_list[mi]
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=True, cache_enabled=False):
                l_e = compute_total_loss_s65n(
                    m_eg, bm, gs, gw, sr, tf_h=h_chk, huber_beta=2.5,
                    abduct_loss_weight=spec['abduct_loss_weight'],
                    pwsb_prefix_xroot_weight=spec['pwsb_prefix_xroot_weight'],
                ) / float(prod_grad_accum)
            l_e.backward()
            l_eg_tot += float(l_e.item())
            l_cg_tot += cg_det.micro_step(bm, step=1100, tf_h=h_chk)

        max_accum_grad_diff = max(
            float((p_cg.grad.detach().float() - p_eg.grad.detach().float()).abs().max().item())
            for (_, p_eg), (_, p_cg) in zip(m_eg.named_parameters(), m_cg.named_parameters())
            if p_eg.grad is not None and p_cg.grad is not None
        )
        torch.nn.utils.clip_grad_norm_(m_eg.parameters(), 2.0)
        torch.nn.utils.clip_grad_norm_(m_cg.parameters(), 2.0)
        opt_eg.step()
        opt_cg.step()
        _update_ema(ema_eg, m_eg, decay=0.994)
        _update_ema(ema_cg, m_cg, decay=0.994)
        max_w_diff = max(
            float((p_cg.detach().float() - p_eg.detach().float()).abs().max().item())
            for (_, p_eg), (_, p_cg) in zip(m_eg.named_parameters(), m_cg.named_parameters())
        )
        max_ema_diff = max(
            float((ema_cg[k].float() - ema_eg[k].float()).abs().max().item())
            for k in ema_eg if ema_eg[k].is_floating_point()
        )
        assert abs(l_eg_tot - l_cg_tot) < 1e-2 and max_accum_grad_diff < 5e-2
        assert max_w_diff < 1e-4 and max_ema_diff < 1e-4
        cg_det.release()
        del cg_det, m_eg, m_cg, opt_eg, opt_cg, ema_eg, ema_cg
        gc.collect()
        torch.cuda.empty_cache()

        # Check 6b: Production `contact_dropout=0.03` CUDA Graph at `B=16, grad_accum=8` + stochasticity + `speedup_x > 1.0` + Fallback!
        m.train()
        assert abs(float(m.contact_dropout) - 0.03) < 1e-6
        torch.cuda.reset_peak_memory_stats(dev)
        cg_prod = CUDAGraphTrainerS65N(
            m, b_list[0], grad_accum=prod_grad_accum, huber_beta=2.5,
            abduct_loss_weight=spec['abduct_loss_weight'],
            pwsb_prefix_xroot_weight=spec['pwsb_prefix_xroot_weight'],
            use_bf16=True,
        )
        assert cg_prod.captured_ok
        # Verify production dropout is genuinely active inside captured graph across repeated replays
        cg_prod.zero_grad()
        l_drop_1 = cg_prod.micro_step(b_list[0], step=1100, tf_h=2)
        cg_prod.zero_grad()
        l_drop_2 = cg_prod.micro_step(b_list[0], step=1100, tf_h=2)
        assert math.isfinite(l_drop_1) and math.isfinite(l_drop_2) and abs(l_drop_1 - l_drop_2) > 0.0

        # Real opt + EMA step under production dropout graph
        ema_p = {k: v.detach().clone() for k, v in m.state_dict().items()}
        ema_p0 = {k: v.detach().clone() for k, v in ema_p.items() if v.is_floating_point()}
        w_p0 = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
        opt_p = torch.optim.AdamW(m.get_param_groups(lr=1.2e-3, wd_kin=1e-3, wd_con=1e-3))
        cg_prod.zero_grad()
        for mi, h_chk in enumerate(tf_seq):
            cg_prod.micro_step(b_list[mi], step=1100, tf_h=h_chk)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
        opt_p.step()
        _update_ema(ema_p, m, decay=0.994)
        w_delta_p = max(float((p.detach() - w_p0[n]).abs().max().item()) for n, p in m.named_parameters() if n in w_p0)
        ema_delta_p = max(float((ema_p[k] - ema_p0[k]).abs().max().item()) for k in ema_p0)
        assert w_delta_p > 0.0 and ema_delta_p > 0.0

        # Matched-condition timing at production B=16, grad_accum=8 & contact_dropout=0.03 (STRICT `speedup_x > 1.0`!)
        torch.cuda.synchronize(dev)
        t_e0 = time.perf_counter()
        for mi in range(4):
            cg_prod.zero_grad()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=True, cache_enabled=False):
                l_t = compute_total_loss_s65n(
                    m, b_list[mi], gs, gw, sr, tf_h=2, huber_beta=2.5,
                    abduct_loss_weight=spec['abduct_loss_weight'],
                    pwsb_prefix_xroot_weight=spec['pwsb_prefix_xroot_weight'],
                ) / float(prod_grad_accum)
            l_t.backward()
        torch.cuda.synchronize(dev)
        eager_ms = (time.perf_counter() - t_e0) * 1000.0 / 4.0

        torch.cuda.synchronize(dev)
        t_g0 = time.perf_counter()
        for rep_i in range(8):
            cg_prod.zero_grad()
            cg_prod.micro_step(b_list[rep_i % 8], step=1100, tf_h=2)
        torch.cuda.synchronize(dev)
        cg_ms = (time.perf_counter() - t_g0) * 1000.0 / 8.0
        speedup_x = float(eager_ms / max(1e-3, cg_ms))
        assert speedup_x > 1.0, f'{arm}: CUDA Graph speedup {speedup_x:.2f}x <= 1.0!'
        peak_vram_gib = float(torch.cuda.max_memory_allocated(dev) / (1024 ** 3))

        # Check 6c: Recoverable exception fallback verification (runtime shape mismatch triggers graceful eager fallback!)
        fb_meta = dict(requested=True, active=True, fallback_reason=None, n_cg_micro_steps=0, n_eager_micro_steps=0)
        b_bad = {k: (v[:4] if k in BATCH_TRAIN_KEYS_S65 else v[:2]) for k, v in b_list[0].items()}
        cg_prod.zero_grad()
        l_fb, cg_after = run_micro_step_with_fallback_s65n(
            cg_prod, fb_meta, m, b_bad, step=1100, tf_h=2, grad_accum=prod_grad_accum, huber_beta=2.5,
            abduct_loss_weight=spec['abduct_loss_weight'],
            pwsb_prefix_xroot_weight=spec['pwsb_prefix_xroot_weight'],
            gs_t=gs, gw_t=gw, sr_t=sr,
        )
        assert cg_after is None and fb_meta['active'] is False and fb_meta['fallback_reason'] is not None
        assert fb_meta['n_eager_micro_steps'] == 1 and math.isfinite(l_fb)

        arm_rep['cudagraph_audit'] = dict(
            production_micro_batch_size=prod_micro_bs,
            production_grad_accum=prod_grad_accum,
            production_contact_dropout=float(m.contact_dropout),
            outside_pool_persistent_tensors=True,
            shared_ephemeral_activation_pool=True,
            captured_ok=True,
            capture_wall_sec=float(cg_prod.capture_wall_sec),
            peak_vram_gib_prod=peak_vram_gib,
            grad_accum_parity=dict(
                tf_h_sequence=list(tf_seq),
                eager_loss_sum=l_eg_tot,
                cg_loss_sum=l_cg_tot,
                loss_abs_diff=abs(l_eg_tot - l_cg_tot),
                max_accum_grad_abs_diff=max_accum_grad_diff,
                max_weight_abs_diff=max_w_diff,
                max_ema_abs_diff=max_ema_diff,
            ),
            prod_dropout_stochastic_diff=abs(l_drop_1 - l_drop_2),
            prod_opt_weight_delta=w_delta_p,
            prod_ema_delta=ema_delta_p,
            eager_ms_per_micro=eager_ms,
            cg_ms_per_micro=cg_ms,
            speedup_x=speedup_x,
            runtime_fallback_verified=True,
            runtime_fallback_telemetry=fb_meta,
        )
        report['arms'][arm] = arm_rep
        print(
            f'[VERIFY-S65N B16x8] {arm:36s} | params={arm_rep["n_params"]:,} | z_kin={m.z_kin_dim} z_con={m.z_con_dim} '
            f'| kin2p={m.allow_kin_to_passive} z0con_cf={arm_rep["z0con_passive_cf_max_diff"]:.2e} '
            f'| accum8_w_diff={max_w_diff:.2e} | speedup={speedup_x:.2f}x ({eager_ms:.1f}->{cg_ms:.1f}ms) '
            f'| peak={peak_vram_gib:.2f}GiB',
            flush=True,
        )
        del cg_prod, m, opt_p, ema_p, ema_p0, w_p0, out_full
        gc.collect()
        torch.cuda.empty_cache()

    # Check 7 (B01 / F05 / B04-1): Live execution of Protocol 1B future-donor audit, full 8-domain causal-past-only companion,
    # AND full end-to-end production `eval_wm_arm_s65n` on read-only Stage 65m `t4_hist6_actor_abd_20k` into a temp dir,
    # directly validated by BOTH production `pipeline_queue_s65n._artifact_valid('eval_wm')` AND `report_and_push_s65n._is_valid_eval_payload_s65n`!
    from whatif.stage65n_hist6_pwsb_ctrl.eval_s65n import (
        _audit_canonical_p1b_future_donors_s65n,
        eval_protocol_1b_causal_past_only_s65n,
        eval_wm_arm_s65n,
    )
    from whatif.stage65n_hist6_pwsb_ctrl.pipeline_queue_s65n import _artifact_valid as _q_art_valid
    from whatif.stage65n_hist6_pwsb_ctrl.report_and_push_s65n import _is_valid_eval_payload_s65n

    with tempfile.TemporaryDirectory() as td_e2e:
        td_e2e_p = Path(td_e2e)
        real_rec = eval_wm_arm_s65n(
            't4_hist6_actor_abd_20k', seed=seed, device=device, gpu_uuid=gpu_ref,
            ref_stage65m=True, out_dir_override=td_e2e_p, ecc_anomaly_dir=RES_S65N,
        )
        real_out_p = td_e2e_p / f'eval_wm_t4_hist6_actor_abd_20k_s{int(seed)}.json'
        assert real_out_p.exists(), f'Real e2e eval_wm JSON missing: {real_out_p}'
        j_e2e = dict(
            id='VERIFY_REAL_E2E_EVAL_T4', kind='eval_wm', is_ref_stage65m=True,
            expected_arm='t4_hist6_actor_abd_20k', expected_seed=int(seed),
            expected_artifact=str(real_out_p),
        )
        assert _q_art_valid(j_e2e) is True, 'Real production eval_wm_arm_s65n output FAILED queue _artifact_valid!'
        real_disk = json.loads(real_out_p.read_text(encoding='utf-8'))
        assert _is_valid_eval_payload_s65n(real_rec, require_extended=True) is True, 'Real production eval_wm_arm_s65n in-memory output FAILED report validator!'
        assert _is_valid_eval_payload_s65n(real_disk, require_extended=True) is True, 'Real production eval_wm_arm_s65n on-disk JSON FAILED report validator!'
        # Single-domain deletion on real output MUST be rejected by BOTH queue and report!
        real_mut = copy.deepcopy(real_rec)
        del real_mut['protocol_1b_kin_matched_wide_ood']['per_domain']['fetch_push']
        real_mut_p = td_e2e_p / 'eval_wm_t4_mut.json'
        dump_strict_json(real_mut_p, real_mut)
        assert _q_art_valid(dict(j_e2e, expected_artifact=str(real_mut_p))) is False
        assert _is_valid_eval_payload_s65n(real_mut, require_extended=True) is False

        p1b_fut_audit = real_rec['protocol_1b_kin_matched_wide_ood']['future_donor_audit']
        p1b_causal_all8 = real_rec['protocol_1b_causal_past_only_wide_ood']
        assert p1b_causal_all8['causal_past_only_enforced'] is True
        assert set(p1b_causal_all8['per_domain'].keys()) == set(OFFICIAL_DOMAINS_S54)
        assert all(p1b_causal_all8['per_domain'][d]['pair_audit']['n_same_ep_future_donors'] == 0 for d in OFFICIAL_DOMAINS_S54)
        report['protocol_1b_live_audit'] = dict(
            real_e2e_eval_wm_arm='t4_hist6_actor_abd_20k',
            real_e2e_eval_wm_accepted_by_queue_and_report=True,
            real_e2e_eval_wm_missing_domain_rejected_by_both=True,
            real_e2e_eval_wm_wall_sec=float(real_rec['wall_sec']),
            real_e2e_eval_wm_nom_h1_eff_r2=float(real_rec['nominal_test']['summary']['H1']['Passive_PosEff_R2']),
            real_e2e_eval_wm_wide_ood_h1_eff_r2=float(real_rec['wide_phys_ood_test']['summary']['H1']['Passive_PosEff_R2']),
            canonical_future_donor_audit=p1b_fut_audit,
            causal_past_only_all8_domains_verified=True,
            causal_past_only_per_domain_valid_pairs={d: p1b_causal_all8['per_domain'][d]['pair_audit']['n_valid_matched_pairs'] for d in OFFICIAL_DOMAINS_S54},
            causal_past_only_all8_h1_net=p1b_causal_all8['summary']['H1']['net_pure_phys_gap_eff_r2'],
            causal_past_only_fetch_push_valid_pairs=p1b_causal_all8['per_domain']['fetch_push']['pair_audit']['n_valid_matched_pairs'],
            causal_past_only_fetch_push_h1_net=p1b_causal_all8['per_domain']['fetch_push']['H1']['net_pure_phys_gap_eff_r2'],
        )
        del real_rec, real_mut
    gc.collect()
    torch.cuda.empty_cache()

    # Check 8 (B03 / F07): Real 2-step uninterrupted vs 1-step-save + reload + CG-capture-BEFORE-RNG-restore + 1-step-resume parity!
    arm_r = target_arms[0]
    spec_r = ARMS_S65N[arm_r]
    m_u, _ = build_model_s65n(arm_r, seed=seed, device=dev, ref_scales=ref_scales)
    m_u.train()
    ema_u = {k: v.detach().clone() for k, v in m_u.state_dict().items()}
    opt_u = torch.optim.AdamW(m_u.get_param_groups(lr=1.2e-3, wd_kin=1e-3, wd_con=1e-3))
    cg_u = CUDAGraphTrainerS65N(m_u, batches_plain[0], grad_accum=2, huber_beta=2.5, abduct_loss_weight=spec_r['abduct_loss_weight'], pwsb_prefix_xroot_weight=0.0, use_bf16=True)
    # Step 1 (both paths share identical step 1)
    torch.manual_seed(777); torch.cuda.manual_seed_all(777)
    cg_u.zero_grad()
    cg_u.micro_step(batches_plain[0], step=1, tf_h=1)
    cg_u.micro_step(batches_plain[1], step=1, tf_h=2)
    torch.nn.utils.clip_grad_norm_(m_u.parameters(), 2.0)
    opt_u.step()
    _update_ema(ema_u, m_u, decay=0.994)
    # Snapshot FULL production-schema `.resume.pt` after step 1 via REAL atomic save on disk (R9-01A/R9-01B)!
    fp_exp = expected_train_fingerprint_s65n(arm_r, seed=seed, steps=20000)
    with tempfile.TemporaryDirectory() as td_res:
        rp_v = Path(td_res) / 'verify_step1.resume.pt'
        tmp_v = rp_v.with_suffix('.tmp')
        step1_sd_cpu = {k: v.detach().cpu().clone() for k, v in m_u.state_dict().items()}
        step1_ema_cpu = {k: v.detach().cpu().clone() for k, v in ema_u.items()}
        torch.save(dict(
            arm_name=arm_r,
            resume_fingerprint=fp_exp,
            step=1,
            actual_optimizer_updates=1,
            cumulative_wall_sec=1.5,
            best_score=0.5,
            best_step=1,
            best_src='ema',
            best_sd=copy.deepcopy(step1_ema_cpu),
            model_state=step1_sd_cpu,
            ema_state=step1_ema_cpu,
            opt_state=opt_u.state_dict(),
            rng_tr_state=np.random.default_rng(6501).bit_generator.state,
            rng_hd_state=np.random.default_rng(6502).bit_generator.state,
            torch_cpu_rng_state=torch.get_rng_state().clone(),
            torch_cuda_rng_state=torch.cuda.get_rng_state(dev).clone(),
            history=[dict(step=1)],
            ecc_trace=[ecc_trace[0], dict(ecc_trace[0], event='checkpoint', step=1)],
            cudagraph_history=[dict(active=True)],
        ), tmp_v)
        os.replace(tmp_v, rp_v)
        # Step 2 uninterrupted
        cg_u.zero_grad()
        cg_u.micro_step(batches_plain[2], step=2, tf_h=3)
        cg_u.micro_step(batches_plain[3], step=2, tf_h=1)
        torch.nn.utils.clip_grad_norm_(m_u.parameters(), 2.0)
        opt_u.step()
        _update_ema(ema_u, m_u, decay=0.994)
        w_u_fin = {n: p.detach().float().clone() for n, p in m_u.named_parameters()}
        ema_u_fin = {k: v.detach().float().clone() for k, v in ema_u.items() if v.is_floating_point()}
        opt_u_fin = copy.deepcopy(opt_u.state_dict())
        cg_u.release()
        del cg_u, m_u, opt_u, ema_u
        gc.collect()
        torch.cuda.empty_cache()

        # Restored path (R9-01A): load `.resume.pt`, run `_resume_ckpt_valid_for_launch_s65n` TWICE on the EXACT `snap`,
        # prove ZERO elementwise mutation of `snap['opt_state']` (`step`, `exp_avg`, `exp_avg_sq`), AND immediately load
        # the EXACT SAME `snap` into formal `m_res` / `ema_res` / `opt_res` asserting internal `step == 1` before step 2!
        snap = torch.load(rp_v, map_location='cpu', weights_only=False)
        opt_before_val = copy.deepcopy(snap['opt_state'])
        assert _resume_ckpt_valid_for_launch_s65n(snap, fp_exp, 20000, allow_full_step=False, require_cuda_rng=True) is True
        assert _resume_ckpt_valid_for_launch_s65n(snap, fp_exp, 20000, allow_full_step=False, require_cuda_rng=True) is True
        opt_mut_diff = 0.0
        for pid_k, st_b in opt_before_val['state'].items():
            st_a = snap['opt_state']['state'][pid_k]
            for sk in ('step', 'exp_avg', 'exp_avg_sq'):
                vb, va = st_b[sk], st_a[sk]
                dv = float((vb.detach().float() - va.detach().float()).abs().max().item()) if torch.is_tensor(vb) else abs(float(vb) - float(va))
                opt_mut_diff = max(opt_mut_diff, dv)
        assert opt_mut_diff == 0.0, f'Dry-run mutated snap opt_state in-place! max_diff={opt_mut_diff}'

        m_res, _ = build_model_s65n(arm_r, seed=seed, device=dev, ref_scales=ref_scales)
        m_res.load_state_dict(snap['model_state'], strict=True)
        ema_res = {k: v.to(dev).clone() for k, v in snap['ema_state'].items()}
        opt_res = torch.optim.AdamW(m_res.get_param_groups(lr=1.2e-3, wd_kin=1e-3, wd_con=1e-3))
        opt_res.load_state_dict(snap['opt_state'])
        # Exact same production step-counter check as `train_arm_s65n`!
        opt_steps_after_load = [int(st_v['step'].item() if torch.is_tensor(st_v['step']) else st_v['step']) for st_v in opt_res.state.values() if 'step' in st_v]
        assert opt_steps_after_load and all(s == 1 for s in opt_steps_after_load), f'Restored opt step polluted: {set(opt_steps_after_load)}'
        cg_res = CUDAGraphTrainerS65N(m_res, batches_plain[0], grad_accum=2, huber_beta=2.5, abduct_loss_weight=spec_r['abduct_loss_weight'], pwsb_prefix_xroot_weight=0.0, use_bf16=True)
        # Restore RNG AFTER CUDA Graph warmup/capture!
        torch.set_rng_state(snap['torch_cpu_rng_state'])
        torch.cuda.set_rng_state(snap['torch_cuda_rng_state'], device=dev)
        cg_res.zero_grad()
        cg_res.micro_step(batches_plain[2], step=2, tf_h=3)
        cg_res.micro_step(batches_plain[3], step=2, tf_h=1)
        torch.nn.utils.clip_grad_norm_(m_res.parameters(), 2.0)
        opt_res.step()
        _update_ema(ema_res, m_res, decay=0.994)
        res_w_diff = max(float((p.detach().float() - w_u_fin[n]).abs().max().item()) for n, p in m_res.named_parameters())
        res_ema_diff = max(float((ema_res[k].float() - ema_u_fin[k]).abs().max().item()) for k in ema_u_fin)
        opt_r_fin = opt_res.state_dict()
        res_opt_diff = 0.0
        for pid_k, st_u in opt_u_fin['state'].items():
            st_r = opt_r_fin['state'][pid_k]
            for sk in ('step', 'exp_avg', 'exp_avg_sq'):
                vu, vr = st_u[sk], st_r[sk]
                diff_v = float((vu.detach().float().cpu() - vr.detach().float().cpu()).abs().max().item()) if torch.is_tensor(vu) else abs(float(vu) - float(vr))
                res_opt_diff = max(res_opt_diff, diff_v)
        assert res_w_diff < 1e-4 and res_ema_diff < 1e-4 and res_opt_diff < 1e-4, (
            f'Resume disk RNG/opt parity failed: w={res_w_diff}, ema={res_ema_diff}, opt={res_opt_diff}'
        )

        # Also verify final-checkpoint reuse binding (positive + negative: mutated shards SHA & incomplete ECC rejected!)
        sd_sample = {k: v.detach().cpu() for k, v in m_res.state_dict().items()}
        ecc_good = [ecc_trace[0], dict(ecc_trace[0], event='end')]
        ck_good = dict(
            arm_name=arm_r, seed=int(seed), actual_optimizer_updates=20000,
            model_cfg=fp_exp['model_cfg'], train_source_sha256=fp_exp['source_sha256'],
            train_shards_sha256=fp_exp['train_shards_sha256'], resume_fingerprint=fp_exp,
            state_dict=sd_sample, trained_sha256=_state_dict_sha256(sd_sample),
            gpu_ref=ecc_trace[0]['uuid'], ecc_trace=ecc_good,
        )
        assert _final_ckpt_reusable_s65n(ck_good, arm_r, seed, 20000, fp_exp) is True
        ck_bad_shard = copy.deepcopy(ck_good); ck_bad_shard['resume_fingerprint']['train_shards_sha256'] = '0' * 64
        assert _final_ckpt_reusable_s65n(ck_bad_shard, arm_r, seed, 20000, fp_exp) is False
        ck_bad_lr = copy.deepcopy(ck_good); ck_bad_lr['resume_fingerprint']['lr'] = 9.9e-3
        assert _final_ckpt_reusable_s65n(ck_bad_lr, arm_r, seed, 20000, fp_exp) is False
        ck_bad_ecc = copy.deepcopy(ck_good); ck_bad_ecc['ecc_trace'] = [ecc_trace[0]]
        assert _final_ckpt_reusable_s65n(ck_bad_ecc, arm_r, seed, 20000, fp_exp) is False
        # B03-2: bare `start(A) -> start(B) -> end(B)`, missing checkpoint step, missing `gpu_ref`, and missing resume ECC MUST fail!
        e_other = dict(ecc_trace[0], index=5, uuid='GPU-7f3d7620-e87d-6784-603e-20fef856e737')
        ck_bare_seg = copy.deepcopy(ck_good); ck_bare_seg['ecc_trace'] = [e_other, ecc_trace[0], dict(ecc_trace[0], event='end')]
        assert _final_ckpt_reusable_s65n(ck_bare_seg, arm_r, seed, 20000, fp_exp) is False
        ck_nostep_seg = copy.deepcopy(ck_good); ck_nostep_seg['ecc_trace'] = [e_other, dict(e_other, event='checkpoint'), ecc_trace[0], dict(ecc_trace[0], event='end')]
        assert _final_ckpt_reusable_s65n(ck_nostep_seg, arm_r, seed, 20000, fp_exp) is False
        ck_resumed_ok = copy.deepcopy(ck_good); ck_resumed_ok['ecc_trace'] = [e_other, dict(e_other, event='checkpoint', step=2000), ecc_trace[0], dict(ecc_trace[0], event='end')]
        assert _final_ckpt_reusable_s65n(ck_resumed_ok, arm_r, seed, 20000, fp_exp) is True
        ck_no_gpu_ref = copy.deepcopy(ck_good); ck_no_gpu_ref['gpu_ref'] = None
        assert _final_ckpt_reusable_s65n(ck_no_gpu_ref, arm_r, seed, 20000, fp_exp) is False
        # Verify `_ecc_trace_prefix_valid_s65n` & `_resume_ckpt_valid_for_launch_s65n` on CLEAN unmutated `rk_valid` (R6-01..R9-01B)!
        assert _ecc_trace_prefix_valid_s65n([e_other, dict(e_other, event='checkpoint', step=2)], expected_last_step=2) is True
        assert _ecc_trace_prefix_valid_s65n([e_other, dict(e_other, event='checkpoint'), dict(e_other, event='checkpoint', step=2)], expected_last_step=2) is False
        assert _ecc_trace_prefix_valid_s65n([e_other, dict(e_other, event='checkpoint', step=1)], expected_last_step=2) is False
        assert _ecc_trace_prefix_valid_s65n([], expected_last_step=2) is False
        real_opt_sd = copy.deepcopy(opt_res.state_dict())
        real_ema_sd = {k: v.detach().cpu().clone() for k, v in ema_res.items()}
        rk_valid = dict(
            resume_fingerprint=fp_exp, step=2, actual_optimizer_updates=2,
            cumulative_wall_sec=1.5, best_score=0.5, best_step=2, best_src='ema', best_sd=copy.deepcopy(sd_sample),
            model_state=copy.deepcopy(sd_sample), ema_state=real_ema_sd, opt_state=real_opt_sd,
            rng_tr_state=np.random.default_rng(6501).bit_generator.state,
            rng_hd_state=np.random.default_rng(6502).bit_generator.state,
            torch_cpu_rng_state=snap['torch_cpu_rng_state'], torch_cuda_rng_state=snap['torch_cuda_rng_state'],
            history=[dict(step=2)], ecc_trace=[e_other, dict(e_other, event='checkpoint', step=2)],
            cudagraph_history=[dict(active=True)],
        )
        assert _resume_ckpt_valid_for_launch_s65n(rk_valid, fp_exp, 20000) is True
        assert _resume_ckpt_valid_for_launch_s65n(rk_valid, fp_exp, 20000) is True  # idempotent, unmutated!
        # R7-01 / R8-01A / R8-01B / R9-01B single-mutation counterexamples on CLEAN unmutated `rk_valid`!
        _first_fk = next(k for k, v in rk_valid['model_state'].items() if v.is_floating_point())
        rk_nan_m = copy.deepcopy(rk_valid); rk_nan_m['model_state'][_first_fk] = rk_nan_m['model_state'][_first_fk].clone(); rk_nan_m['model_state'][_first_fk].view(-1)[0] = float('nan')
        assert _resume_ckpt_valid_for_launch_s65n(rk_nan_m, fp_exp, 20000) is False  # R9-01B: NaN in model_state caught even when ema/best clean!
        rk_int_ema = copy.deepcopy(rk_valid); rk_int_ema['ema_state'][_first_fk] = torch.zeros_like(rk_valid['ema_state'][_first_fk], dtype=torch.int64)
        assert _resume_ckpt_valid_for_launch_s65n(rk_int_ema, fp_exp, 20000) is False  # R9-01B: wrong int64 dtype in ema_state caught!
        rk_inf_bsd = copy.deepcopy(rk_valid); rk_inf_bsd['best_sd'][_first_fk] = rk_inf_bsd['best_sd'][_first_fk].clone(); rk_inf_bsd['best_sd'][_first_fk].view(-1)[0] = float('inf')
        assert _resume_ckpt_valid_for_launch_s65n(rk_inf_bsd, fp_exp, 20000) is False  # R9-01B: Inf in best_sd caught!
        rk_no_pg = copy.deepcopy(rk_valid); del rk_no_pg['opt_state']['param_groups']
        assert _resume_ckpt_valid_for_launch_s65n(rk_no_pg, fp_exp, 20000) is False
        rk_no_betas = copy.deepcopy(rk_valid); del rk_no_betas['opt_state']['param_groups'][0]['betas']
        assert _resume_ckpt_valid_for_launch_s65n(rk_no_betas, fp_exp, 20000) is False
        _first_ok = next(iter(rk_valid['opt_state']['state'].keys()))
        rk_no_ea = copy.deepcopy(rk_valid); del rk_no_ea['opt_state']['state'][_first_ok]['exp_avg']
        assert _resume_ckpt_valid_for_launch_s65n(rk_no_ea, fp_exp, 20000) is False
        rk_miss_p = copy.deepcopy(rk_valid); del rk_miss_p['opt_state']['state'][_first_ok]
        assert _resume_ckpt_valid_for_launch_s65n(rk_miss_p, fp_exp, 20000) is False
        rk_nc_cpu = copy.deepcopy(rk_valid); rk_nc_cpu['torch_cpu_rng_state'] = torch.stack([snap['torch_cpu_rng_state'], snap['torch_cpu_rng_state']], dim=1)[:, 0]
        assert _resume_ckpt_valid_for_launch_s65n(rk_nc_cpu, fp_exp, 20000) is False
        rk_nc_cuda = copy.deepcopy(rk_valid); rk_nc_cuda['torch_cuda_rng_state'] = torch.stack([snap['torch_cuda_rng_state'], snap['torch_cuda_rng_state']], dim=1)[:, 0]
        assert _resume_ckpt_valid_for_launch_s65n(rk_nc_cuda, fp_exp, 20000) is False
        rk_none_wall = copy.deepcopy(rk_valid); rk_none_wall['cumulative_wall_sec'] = None
        assert _resume_ckpt_valid_for_launch_s65n(rk_none_wall, fp_exp, 20000) is False
        rk_none_cgh = copy.deepcopy(rk_valid); rk_none_cgh['cudagraph_history'] = None
        assert _resume_ckpt_valid_for_launch_s65n(rk_none_cgh, fp_exp, 20000) is False
        rk_stub = copy.deepcopy(rk_valid); rk_stub['model_state'] = {'w': 1}
        assert _resume_ckpt_valid_for_launch_s65n(rk_stub, fp_exp, 20000) is False
        rk_no_bsd = copy.deepcopy(rk_valid); rk_no_bsd['best_sd'] = None
        assert _resume_ckpt_valid_for_launch_s65n(rk_no_bsd, fp_exp, 20000) is False
        rk_cpu_as_cuda = copy.deepcopy(rk_valid); rk_cpu_as_cuda['torch_cuda_rng_state'] = snap['torch_cpu_rng_state']
        assert _resume_ckpt_valid_for_launch_s65n(rk_cpu_as_cuda, fp_exp, 20000, require_cuda_rng=True) is False
        rk_flt_hist = copy.deepcopy(rk_valid); rk_flt_hist['history'] = [dict(step=2.5)]
        assert _resume_ckpt_valid_for_launch_s65n(rk_flt_hist, fp_exp, 20000) is False
        rk_mis_hist = copy.deepcopy(rk_valid); rk_mis_hist['history'] = [dict(step=1), dict(step=2)]
        assert _resume_ckpt_valid_for_launch_s65n(rk_mis_hist, fp_exp, 20000) is False
        rk_no_cuda = copy.deepcopy(rk_valid); rk_no_cuda['torch_cuda_rng_state'] = None
        assert _resume_ckpt_valid_for_launch_s65n(rk_no_cuda, fp_exp, 20000, require_cuda_rng=True) is False
        rk_no_best = copy.deepcopy(rk_valid); del rk_no_best['best_score']
        assert _resume_ckpt_valid_for_launch_s65n(rk_no_best, fp_exp, 20000) is False
        assert _resume_ckpt_valid_for_launch_s65n({}, fp_exp, 20000) is False
        assert _resume_ckpt_valid_for_launch_s65n(dict(step=2), fp_exp, 20000) is False
        # Also verify `_final_ckpt_reusable_s65n` rejects float seed / float actual_optimizer_updates!
        ck_flt_seed = copy.deepcopy(ck_good); ck_flt_seed['seed'] = 6501.5
        assert _final_ckpt_reusable_s65n(ck_flt_seed, arm_r, seed, 20000, fp_exp) is False
        ck_flt_upd = copy.deepcopy(ck_good); ck_flt_upd['actual_optimizer_updates'] = 20000.5
        assert _final_ckpt_reusable_s65n(ck_flt_upd, arm_r, seed, 20000, fp_exp) is False

    report['resume_rng_order_parity'] = dict(
        arm=arm_r, disk_resume_tested=True,
        validated_same_snap_twice_zero_opt_mutation_diff=opt_mut_diff,
        validated_snap_reused_directly_in_step2_parity=True,
        max_weight_abs_diff=res_w_diff, max_ema_abs_diff=res_ema_diff, max_opt_state_abs_diff=res_opt_diff,
        final_ckpt_reuse_binding_verified=True,
    )
    cg_res.release()
    del cg_res, m_res, opt_res, ema_res, w_u_fin, ema_u_fin, snap, opt_u_fin
    gc.collect()
    torch.cuda.empty_cache()

    resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context='verify_models_s65n_end',
    )
    report['ecc_trace'] = ecc_trace
    report['all_checks_pass'] = True
    out_p = RES_S65N / 'verify_models_s65n.json'
    dump_strict_json(out_p, report)
    print(f'[VERIFY-MODELS-S65N] ALL PASS (B=16x8, outside-pool outputs, F01/F02/F03 verified) -> {out_p}', flush=True)
    return report


def train_arm_s65n(
    arm_name: str,
    seed: int = 6501,
    bs_per_dom: int = 2,
    grad_accum: int = 8,
    lr: float = 1.2e-3,
    wd_kin: float = 1e-3,
    wd_con: float = 1e-3,
    huber_beta: float = 2.5,
    ema_decay: float = 0.994,
    eval_every: int = 2000,
    steps_override: Optional[int] = None,
    device: str = 'cuda:0',
    gpu_uuid: Optional[str] = None,
    use_cudagraph: bool = True,
    allow_skip_existing: bool = True,
):
    assert arm_name in ARMS_S65N, f'Unknown arm_name={arm_name}'
    spec = ARMS_S65N[arm_name]
    doms = list(spec['domains'])
    steps = int(steps_override) if steps_override is not None else int(spec['steps'])
    assert int(bs_per_dom) * len(doms) * int(grad_accum) == 128

    CKPT_DIR_S65N.mkdir(parents=True, exist_ok=True)
    RES_S65N.mkdir(parents=True, exist_ok=True)
    out_p = ckpt_path_s65n(arm_name, seed=seed, steps_override=steps_override)
    resume_p = out_p.with_suffix('.resume.pt')
    ecc_p = RES_S65N / f'ecc_trace_{arm_name}_st{steps}_s{int(seed)}.json'
    ecc_anom_p = RES_S65N / f'ecc_anomaly_{arm_name}_st{steps}_s{int(seed)}_pid{os.getpid()}.json'

    resume_fingerprint = expected_train_fingerprint_s65n(
        arm_name, seed=seed, steps=steps, bs_per_dom=bs_per_dom, grad_accum=grad_accum,
        lr=lr, wd_kin=wd_kin, wd_con=wd_con, huber_beta=huber_beta, ema_decay=ema_decay,
    )
    src_hashes = resume_fingerprint['source_sha256']
    train_shards_sha = resume_fingerprint['train_shards_sha256']
    if allow_skip_existing and out_p.exists():
        ck_ex = torch.load(out_p, map_location='cpu', weights_only=False)
        if _final_ckpt_reusable_s65n(ck_ex, arm_name, seed, steps, resume_fingerprint):
            print(f'[SKIP-EXISTS-S65N] {out_p} (verified full fingerprint + shard SHA + ECC + updates={steps})', flush=True)
            return out_p

    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ecc_trace = []
    ecc_s = resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_uuid, event='start', step=0, ecc_trace=ecc_trace,
        anomaly_save_path=ecc_anom_p, context=f'train_s65n_{arm_name}_start',
    )
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    ref_scales = ensure_ref_init_sd_s65(seed=6501)
    model, cfg = build_model_s65n(arm_name, seed=seed, device=dev, ref_scales=ref_scales)
    init_sha = _state_dict_sha256(model.state_dict())

    hist_steps = int(cfg['hist_steps'])
    assert hist_steps == HIST_STEPS_6_S65N
    pool = WideShardPoolS65M(spec['data_mode'], doms, hist_steps=hist_steps, need_ep_pairs=bool(cfg['use_pwsb']))
    val_pid_full = _slice_eval_split_hist(load_stage65m_eval_split('val_phys_id', domains=doms), hist_steps)

    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW(model.get_param_groups(lr=lr, wd_kin=wd_kin, wd_con=wd_con))
    lr_min = 0.08 * lr
    warmup = 300
    rng_tr = np.random.default_rng(int(seed) + 65801)
    rng_hd = np.random.default_rng(int(seed) + 65901)

    start_step = 0
    actual_updates = 0
    prior_wall_sec = 0.0
    best_score = -1e9
    best_step = 0
    best_sd = None
    best_src = 'ema'
    history = []
    cg_history = []
    deferred_cpu_rng = None
    deferred_cuda_rng = None

    if resume_p.exists():
        rk = torch.load(resume_p, map_location='cpu', weights_only=False)
        if not _resume_ckpt_valid_for_launch_s65n(
            rk, resume_fingerprint, int(steps),
            allow_full_step=bool(allow_skip_existing),
            require_cuda_rng=(dev.type == 'cuda'),
        ):
            raise RuntimeError(f'Refusing invalid/incompatible/full-step resume checkpoint {resume_p}!')
        r_step = rk['step']
        r_upd = rk['actual_optimizer_updates']
        model.load_state_dict(rk['model_state'], strict=True)
        ema_sd = {k: v.to(dev) for k, v in rk['ema_state'].items()}
        opt.load_state_dict(rk['opt_state'])
        if r_step > 0:
            opt_steps_obs = [int(st_v['step'].item() if torch.is_tensor(st_v['step']) else st_v['step']) for st_v in opt.state.values() if 'step' in st_v]
            if not opt_steps_obs or any(s != r_upd for s in opt_steps_obs):
                raise RuntimeError(f'Optimizer internal step counter mismatch on resume: {set(opt_steps_obs)} != {r_upd}')
        rng_tr.bit_generator.state = rk['rng_tr_state']
        rng_hd.bit_generator.state = rk['rng_hd_state']
        deferred_cpu_rng = rk['torch_cpu_rng_state']
        deferred_cuda_rng = rk.get('torch_cuda_rng_state')
        start_step = r_step
        actual_updates = r_upd
        prior_wall_sec = float(rk.get('cumulative_wall_sec', 0.0))
        best_score = float(rk['best_score'])
        best_step = int(rk['best_step'])
        best_sd = rk['best_sd']
        best_src = rk.get('best_src', 'ema')
        history = list(rk.get('history', []))
        ecc_trace = list(rk['ecc_trace']) + ecc_trace
        cg_history = list(rk.get('cudagraph_history', []))
        print(f'[RESUME-S65N] {arm_name} from step={start_step}/{steps} (best={best_score*100:.2f}% @{best_step})', flush=True)

    cg_trainer = None
    cg_meta = dict(
        segment_start_step=start_step,
        requested=bool(use_cudagraph),
        active=False,
        outside_pool_outputs=True,
        fallback_reason=None,
        fallback_step=None,
        capture_wall_sec=0.0,
        n_cg_micro_steps=0,
        n_eager_micro_steps=0,
    )
    if use_cudagraph and dev.type == 'cuda' and start_step < steps:
        b_proto = pool.sample_batch(bs_per_dom, np.random.default_rng(7), dev)
        try:
            cg_trainer = CUDAGraphTrainerS65N(
                model, b_proto, grad_accum=grad_accum, huber_beta=huber_beta,
                abduct_loss_weight=float(spec['abduct_loss_weight']),
                pwsb_prefix_xroot_weight=float(spec['pwsb_prefix_xroot_weight']),
                use_bf16=True,
            )
            cg_meta['active'] = bool(cg_trainer.captured_ok)
            cg_meta['capture_wall_sec'] = float(cg_trainer.capture_wall_sec)
            print(f'[CUDAGRAPH-S65N] {arm_name}: CAPTURED OK (outside-pool outputs, {cg_trainer.capture_wall_sec:.2f}s)', flush=True)
        except Exception as exc:
            cg_trainer = None
            cg_meta['active'] = False
            cg_meta['fallback_step'] = int(start_step)
            cg_meta['fallback_reason'] = f'capture_err:{exc!r}'
            print(f'[CUDAGRAPH-S65N] {arm_name}: FALLBACK TO EAGER due to {exc!r}', flush=True)

    # B03 invariant: Restore PyTorch CPU & CUDA RNG states STRICTLY AFTER CUDA Graph warmup/capture!
    if deferred_cpu_rng is not None:
        torch.set_rng_state(deferred_cpu_rng)
    if dev.type == 'cuda' and deferred_cuda_rng is not None:
        torch.cuda.set_rng_state(deferred_cuda_rng, device=dev)

    def _eval_prospective_val(eval_sd: dict) -> Tuple[float, dict]:
        orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(eval_sd, strict=True)
        model.eval()
        pm_id, _ = predict_whatif_prospective_strict_s65l(model, val_pid_full, dev, bs=64)
        met_id = compute_decomposed_metrics_s65m(arm_name, val_pid_full, pm_id)
        sc_id = (
            0.55 * met_id['summary']['H1']['Passive_PosEff_R2']
            + 0.35 * met_id['summary']['H5']['Passive_PosEff_R2']
            + 0.10 * met_id['summary']['H1']['Passive_PosDisp_R2']
        )
        rec = dict(
            val_phys_id_h1_pe=met_id['summary']['H1']['Passive_PosEff_R2'],
            val_phys_id_h5_pe=met_id['summary']['H5']['Passive_PosEff_R2'],
        )
        model.load_state_dict(orig_sd, strict=True)
        return float(sc_id), rec

    t0 = time.monotonic()
    hdrop_p = float(cfg.get('train_hist_drop_prob', 0.10))
    gs_t = torch.tensor(0.25, device=dev)
    gw_t = torch.tensor(0.0, device=dev)
    sr_t = torch.tensor(0.0, device=dev)
    loss_acc = 0.0
    loss_cnt = 0

    for st in range(start_step + 1, steps + 1):
        if st <= warmup:
            cur_lr = lr * float(st) / float(warmup)
        else:
            prog = float(st - warmup) / float(max(1, steps - warmup))
            cur_lr = lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg['lr'] = cur_lr

        if cg_trainer is not None:
            cg_trainer.zero_grad()
        else:
            opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        for _ in range(int(grad_accum)):
            tf_h = int(rng_tr.integers(1, 4))
            b = pool.sample_batch(bs_per_dom, rng_tr, dev)
            b = _apply_hist_drop_s65n(b, hdrop_p, rng_hd, use_pwsb=bool(cfg['use_pwsb']))
            l_mic, cg_trainer = run_micro_step_with_fallback_s65n(
                cg_trainer, cg_meta, model, b, st, tf_h, int(grad_accum), huber_beta,
                float(spec['abduct_loss_weight']), float(spec['pwsb_prefix_xroot_weight']),
                gs_t, gw_t, sr_t,
            )
            step_loss += l_mic

        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        actual_updates += 1
        _update_ema(ema_sd, model, decay=ema_decay)
        loss_acc += step_loss
        loss_cnt += 1

        if st % 500 == 0 or st == steps:
            elapsed = time.monotonic() - t0
            steps_done = max(1, st - start_step)
            eta_m = (elapsed / steps_done) * (steps - st) / 60.0
            print(
                f'[{arm_name} @{st:5d}/{steps}] loss={loss_acc/max(1,loss_cnt):.4f} '
                f'lr={cur_lr:.2e} cg={cg_meta["active"]} ({elapsed/60:.1f}m, eta={eta_m:.1f}m)',
                flush=True,
            )
            loss_acc, loss_cnt = 0.0, 0

        if st % int(eval_every) == 0 or st == steps:
            resolve_and_assert_cuda_gpu_s65l(
                dev, gpu_uuid=gpu_ref, event='checkpoint', step=st, ecc_trace=ecc_trace,
                anomaly_save_path=ecc_anom_p, context=f'train_s65n_{arm_name}_st{st}',
            )
            sc_ema, rec_ema = _eval_prospective_val(ema_sd)
            sc_raw, rec_raw = _eval_prospective_val(model.state_dict())
            pick_ema = sc_ema >= sc_raw
            sc_cur = sc_ema if pick_ema else sc_raw
            src_cur = 'ema' if pick_ema else 'raw'
            rec_cur = rec_ema if pick_ema else rec_raw
            if sc_cur > best_score:
                best_score = sc_cur
                best_step = st
                best_src = src_cur
                best_sd = {k: v.detach().cpu().clone() for k, v in (ema_sd if pick_ema else model.state_dict()).items()}
            history.append(dict(step=st, sc_ema=sc_ema, sc_raw=sc_raw, best_score=best_score, best_step=best_step, **rec_cur))
            print(
                f'  [VAL-S65N {arm_name} @{st:5d}] ema={sc_ema*100:+5.2f}% raw={sc_raw*100:+5.2f}% '
                f'val_pid_H1={rec_cur["val_phys_id_h1_pe"]*100:+5.2f}% best={best_score*100:+5.2f}% (@{best_step},{best_src})',
                flush=True,
            )
            # Save `.resume.pt` ONLY for intermediate checkpoints (`st < steps`) so a finished run NEVER leaves a
            # full-step `.resume.pt` that could bypass `--no-skip-existing` (R5-04)!
            if st < steps:
                cum_wall = prior_wall_sec + float(time.monotonic() - t0)
                tmp_r = resume_p.with_name(f'{resume_p.name}.pid{os.getpid()}.tmp')
                torch.save(dict(
                    arm_name=arm_name,
                    resume_fingerprint=resume_fingerprint,
                    step=st,
                    actual_optimizer_updates=int(actual_updates),
                    cumulative_wall_sec=cum_wall,
                    best_score=best_score,
                    best_step=best_step,
                    best_src=best_src,
                    best_sd=best_sd,
                    model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    ema_state={k: v.detach().cpu() for k, v in ema_sd.items()},
                    opt_state=opt.state_dict(),
                    rng_tr_state=rng_tr.bit_generator.state,
                    rng_hd_state=rng_hd.bit_generator.state,
                    torch_cpu_rng_state=torch.get_rng_state(),
                    torch_cuda_rng_state=(torch.cuda.get_rng_state(dev) if dev.type == 'cuda' else None),
                    history=history,
                    ecc_trace=list(ecc_trace),
                    cudagraph_history=cg_history + [dict(cg_meta)],
                ), tmp_r)
                os.replace(tmp_r, resume_p)
            dump_strict_json(ecc_p, dict(arm_name=arm_name, seed=seed, gpu_ref=gpu_ref, step=st, ecc_trace=ecc_trace))

    if cg_trainer is not None:
        cg_trainer.release()
    assert actual_updates == int(steps), f'Optimizer update count mismatch: actual={actual_updates} vs target={steps}'
    resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_ref, event='end', step=steps, ecc_trace=ecc_trace,
        anomaly_save_path=ecc_anom_p, context=f'train_s65n_{arm_name}_end',
    )
    dump_strict_json(ecc_p, dict(arm_name=arm_name, seed=seed, gpu_ref=gpu_ref, step=steps, ecc_trace=ecc_trace))

    final_sd = best_sd if best_sd is not None else {k: v.detach().cpu().clone() for k, v in ema_sd.items()}
    total_wall = prior_wall_sec + float(time.monotonic() - t0)
    payload = dict(
        arm_name=arm_name,
        spec=spec,
        model_cfg=cfg,
        seed=int(seed),
        n_train_roots=int(pool.total_roots()),
        steps=int(steps),
        actual_optimizer_updates=int(actual_updates),
        best_step=int(best_step),
        best_score=float(best_score),
        best_src=best_src,
        init_sha256=init_sha,
        trained_sha256=_state_dict_sha256(final_sd),
        train_source_sha256=src_hashes,
        train_shards_sha256=train_shards_sha,
        resume_fingerprint=resume_fingerprint,
        state_dict=final_sd,
        history=history,
        cudagraph_meta=cg_meta,
        cudagraph_history=cg_history + [dict(cg_meta)],
        gpu_ref=gpu_ref,
        ecc_trace=ecc_trace,
        wall_sec=total_wall,
    )
    tmp_o = out_p.with_name(f'{out_p.name}.pid{os.getpid()}.tmp')
    torch.save(payload, tmp_o)
    os.replace(tmp_o, out_p)
    print(f'[DONE-TRAIN-S65N] {arm_name} -> {out_p} (best={best_score*100:.2f}% @{best_step}, {total_wall/3600:.2f}h)', flush=True)
    return out_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['verify', 'train'])
    ap.add_argument('--arm', default='s65n_e1a_hist6_kin2passive_20k')
    ap.add_argument('--arms', nargs='*', default=None)
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--bs-per-dom', type=int, default=2)
    ap.add_argument('--grad-accum', type=int, default=8)
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--eval-every', type=int, default=2000)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--gpu-uuid', default=None)
    ap.add_argument('--no-cudagraph', action='store_true')
    ap.add_argument('--no-skip-existing', action='store_true')
    args = ap.parse_args()

    if args.cmd == 'verify':
        verify_models_s65n(arms_to_verify=args.arms, device=args.device, seed=args.seed, gpu_uuid=args.gpu_uuid)
    elif args.cmd == 'train':
        train_arm_s65n(
            arm_name=args.arm, seed=args.seed, bs_per_dom=args.bs_per_dom, grad_accum=args.grad_accum,
            eval_every=args.eval_every, steps_override=args.steps,
            device=args.device, gpu_uuid=args.gpu_uuid, use_cudagraph=(not args.no_cudagraph),
            allow_skip_existing=(not args.no_skip_existing),
        )


if __name__ == '__main__':
    main()
