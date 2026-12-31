"""Stage 65o Themes 1 & 2: P2 Parameter Alignment (`kappa=0.0, reg_lambda=0.02`) &
Explicitly Disentangled Anchor-Arbitration / Rolling-Execution Ablations on `t4_hist6` (`p2_ablate_s65o.py`).

Protocol Clarity & Scientific Guarantees:
  1. Theme 1 (P1/P2/P3 parameter alignment):
     - P1 in Stage 65n (`ctrl_p1_hist6_gmmv2_ep50_d8_s6501.json`) ALREADY used `kappa_gate=0.0, reg_lambda=0.02`
       (verified programmatically against P3 `ctrl_p3_hist6_noE4_6B_Ldef_on20k_n32_d8_s6501.json` -> reused, NO fake contrast!).
     - P2 in Stage 65n used `kappa_gate=0.05, reg_lambda=0.01` AND omitted per-attempt T16 independent rates.
     - Here we run:
         * `p2_old_k005_l001`: exact old P2 params (`kappa=0.05, lambda=0.01, use_anchors=True, rolling_t17=True`)
           verifying match against Stage 65n AND recording T16 independent attempt 1/2/3 success rates + cumulative Any3.
         * `p2_aligned_k000_l002`: P3-aligned params (`kappa=0.0, lambda=0.02, use_anchors=True, rolling_t17=True`).
  2. Theme 2 (Removing symmetric anchor arbitration & rolling execution on `t4_hist6`):
     - Cleanly disentangled arms (never conflating anchor removal with open-loop execution!):
         * `p2_no_anchor_k000_l002`: `use_anchors=False, rolling_t17=True` (no anchor competition, keeps closed-loop rolling).
         * `p2_no_rolling_k000_l002`: `use_anchors=True, rolling_t17=False` (keeps anchor arbitration, removes rolling
           replanning on T17 -> plans ONE committed open-loop `H=3` sequence at `t=0`, strictly `H=3 <= 5` WM support!).
         * `p2_no_anchor_no_rolling_k000_l002`: `use_anchors=False, rolling_t17=False` (joint removal under aligned params).
         * `p2_no_anchor_no_rolling_l001`: `use_anchors=False, rolling_t17=False, reg_lambda=0.01` (joint removal under old lambda).
  3. Explicit Physical Task Disclosure (zero silent task mutation):
     - 1-Shot (`H=1`, 1 block = 5 native steps) and T16 (`F1'` 3 independent retries from rewound root, each `H=1`) are
       structurally single-block tasks; `rolling_t17=False` leaves 1-Shot & T16 single-block execution intact and changes
       ONLY multi-block T17 (3 consecutive blocks = 15 native steps: closed-loop `3 x H=1` replanning vs open-loop
       committed `1 x H=3` planned at `t=0`).
     - T16 ALWAYS reports independent attempt-1, attempt-2, attempt-3 success rates (`t16_att1_all`, `t16_att2_all`,
       `t16_att3_all`, `t16_att3_minus_att1`, plus complete-only & nontrivial breakdowns) alongside cumulative `t16_any3_all`,
       NEVER mislabeling cumulative Any3 as retry abduction gain!
"""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59
from whatif.stage60.causal_tdmpc_s60 import _domain_obj_ee_slots
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage65.collect_official_s65 import DATA_S65
from whatif.stage65d.block_cf_cappo_simple_s65d import OfficialEnvS65D
from whatif.stage65d.eval_control_aligned_s65d import (
    _active_pos_dims_s65d,
    _compute_cohort_factual_std_s65d,
    _rms_std_dist_s65d,
    _safe_mean_complete_and_all as _agg_comp,
)
from whatif.stage65f.ac_mpc_core_s65f import ActionCodecS65F
from whatif.stage65l_abduct_ctrl.clean_ac_mpc_v2_s65l import (
    CleanACMPCConfigV2,
    TRAIN_HORIZON_CAP_S65L,
    solve_clean_ac_mpc_v2,
)
from whatif.stage65m_seven.ctrl_p3_online_s65m import _callable_qualname
from whatif.stage65n_hist6_pwsb_ctrl.ctrl_s65n import (
    Hist6WMAdapterS65N,
    RollingHist6BufferS65N,
    _ecc_trace_complete_s65n,
    _validate_p2_calib_payload_s65n,
    fit_or_load_p2_calib_hist6_s65n,
    restore_env_with_hist6_s65n,
)
from whatif.stage65o_t4_ablate_sd_ctrl import (
    CKPT_DIR_S65O,
    RES_S65O,
    S65N_P1_JSON,
    S65N_P2_CALIB_JSON,
    S65N_P2_JSON,
    S65N_P3_20K_JSON,
    T4_HIST6_CKPT_S65M,
)

# Cryptographically pinned T4_hist6 checkpoint & canonical Stage 65n val calibration hashes (Theme 1 & 2 lock!)
APPROVED_T4_HIST6_FILE_SHA256 = 'ef124856c3d4ae4db1ea72e632a3773a33262cddadcdb69c20c7e0e36c4275a1'
APPROVED_T4_HIST6_SD_SHA256 = 'a91ce306806e89641610f02e22d88a1348225193fd66ccca74383e4f14657ce3'
APPROVED_S65N_P2_CALIB_FILE_SHA256 = '8f6c75e179512d3bfa701710c776999cef7ab88668673f77d89206239f78859d'
from whatif.stage65o_t4_ablate_sd_ctrl.gpu_health_s65o import resolve_and_assert_cuda_gpu_s65o


P2_ARMS_S65O = {
    'p2_old_k005_l001': dict(
        theme='Theme1_ref_old_and_T16_detail',
        kappa_gate=0.05, reg_lambda=0.01, use_anchors=True, rolling_t17=True,
        description='Old Stage 65n P2 params (kappa=0.05, lambda=0.01, anchors=True, rolling=True) + per-attempt T16 breakdown',
    ),
    'p2_aligned_k000_l002': dict(
        theme='Theme1_P3_param_aligned',
        kappa_gate=0.0, reg_lambda=0.02, use_anchors=True, rolling_t17=True,
        description='P3-aligned params (kappa=0.0, lambda=0.02, anchors=True, rolling=True)',
    ),
    'p2_no_anchor_k000_l002': dict(
        theme='Theme2_armA_no_anchor_only',
        kappa_gate=0.0, reg_lambda=0.02, use_anchors=False, rolling_t17=True,
        description='Remove symmetric anchor arbitration ONLY (use_anchors=False), retain closed-loop rolling execution',
    ),
    'p2_no_rolling_k000_l002': dict(
        theme='Theme2_armB_no_rolling_only',
        kappa_gate=0.0, reg_lambda=0.02, use_anchors=True, rolling_t17=False,
        description='Remove rolling replanning on T17 ONLY (committed open-loop H=3 <= 5 planned at t=0), retain anchors',
    ),
    'p2_no_anchor_no_rolling_k000_l002': dict(
        theme='Theme2_armC_joint_aligned',
        kappa_gate=0.0, reg_lambda=0.02, use_anchors=False, rolling_t17=False,
        description='Joint removal of symmetric anchor arbitration + rolling execution under P3-aligned params (k=0.0, lam=0.02)',
    ),
    'p2_no_anchor_no_rolling_l001': dict(
        theme='Theme2_armC_joint_oldlam',
        kappa_gate=0.05, reg_lambda=0.01, use_anchors=False, rolling_t17=False,
        description='Joint removal of symmetric anchor arbitration + rolling execution under old P2 lambda=0.01 (kappa inactive)',
    ),
}


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for ch in iter(lambda: f.read(1024 * 1024), b''):
            h.update(ch)
    return h.hexdigest()


def verify_p1_already_aligned_with_p3() -> dict:
    """Programmatically verify Stage 65n P1 ALREADY used kappa_gate=0.0, reg_lambda=0.02 (identical to P3),
    AND verify historical Stage 65n P2 params (kappa=0.05, lambda=0.01) & checkpoint identity match P1/P3."""
    p1 = json.loads(S65N_P1_JSON.read_text(encoding='utf-8'))
    p3 = json.loads(S65N_P3_20K_JSON.read_text(encoding='utf-8'))
    p2 = json.loads(S65N_P2_JSON.read_text(encoding='utf-8'))
    p1_k, p1_l = float(p1['protocol']['kappa_gate']), float(p1['protocol']['reg_lambda'])
    p3_k, p3_l = float(p3['protocol']['kappa_gate']), float(p3['protocol']['reg_lambda'])
    p2_k, p2_l = float(p2['protocol']['kappa_gate']), float(p2['protocol']['reg_lambda'])
    old_spec = P2_ARMS_S65O['p2_old_k005_l001']
    assert p1_k == 0.0 and abs(p1_l - 0.02) < 1e-12, f'Unexpected P1 params: {p1_k}, {p1_l}'
    assert p3_k == 0.0 and abs(p3_l - 0.02) < 1e-12, f'Unexpected P3 params: {p3_k}, {p3_l}'
    assert abs(p2_k - float(old_spec['kappa_gate'])) < 1e-12 and abs(p2_l - float(old_spec['reg_lambda'])) < 1e-12, (
        f'Historical P2 params mismatch expected old arm: ({p2_k}, {p2_l}) vs ({old_spec["kappa_gate"]}, {old_spec["reg_lambda"]})'
    )
    assert (
        p1['ckpt_provenance']['file_sha256']
        == p3['ckpt_provenance']['file_sha256']
        == p2['ckpt_provenance']['file_sha256']
    ), 'Historical Stage 65n P1/P2/P3 ckpt file_sha256 mismatch!'
    assert (
        p1['ckpt_provenance']['state_dict_sha256']
        == p3['ckpt_provenance']['state_dict_sha256']
        == p2['ckpt_provenance']['state_dict_sha256']
    ), 'Historical Stage 65n P1/P2/P3 ckpt state_dict_sha256 mismatch!'
    return dict(
        p1_already_identical_to_p3_params=True,
        p2_old_matches_historical_stage65n=True,
        p1_reused_from=str(S65N_P1_JSON),
        p1_json_sha256=_file_sha256(S65N_P1_JSON),
        p2_old_json_sha256=_file_sha256(S65N_P2_JSON),
        p1_params=dict(kappa_gate=p1_k, reg_lambda=p1_l),
        p3_params=dict(kappa_gate=p3_k, reg_lambda=p3_l),
        p2_old_params=dict(kappa_gate=p2_k, reg_lambda=p2_l),
        t4_ckpt_file_sha256=p1['ckpt_provenance']['file_sha256'],
        t4_ckpt_state_dict_sha256=p1['ckpt_provenance']['state_dict_sha256'],
        p1_summary=p1['summary'],
        p2_old_summary=p2['summary'],
        note='P1 already used kappa_gate=0.0 and reg_lambda=0.02 on the exact same T4_hist6 checkpoint as P2 and P3; reused without fabricating a redundant contrast.',
    )


def _load_locked_t4_p2_calib_s65o(adapter: Hist6WMAdapterS65N, seed: int) -> tuple:
    """Strictly load & fully validate the approved canonical Stage 65n T4_hist6 P2 val calibration file.
    Reads raw bytes ONCE to guarantee exact TOCTOU-free SHA-256 == parsed JSON parity, asserts exact
    approved calibration file SHA-256 & dual checkpoint SHA-256, and validates fingerprint/residuals/ECC!"""
    if adapter.ckpt_provenance['file_sha256'] != APPROVED_T4_HIST6_FILE_SHA256:
        raise ValueError(
            f'Locked T4_hist6 file_sha256 mismatch: {adapter.ckpt_provenance["file_sha256"]} != {APPROVED_T4_HIST6_FILE_SHA256}'
        )
    if adapter.ckpt_provenance['state_dict_sha256'] != APPROVED_T4_HIST6_SD_SHA256:
        raise ValueError(
            f'Locked T4_hist6 state_dict_sha256 mismatch: {adapter.ckpt_provenance["state_dict_sha256"]} != {APPROVED_T4_HIST6_SD_SHA256}'
        )
    if not S65N_P2_CALIB_JSON.exists():
        raise FileNotFoundError(f'Mandatory locked T4_hist6 P2 calibration file missing: {S65N_P2_CALIB_JSON}')
    # Single-read TOCTOU-free byte hash + JSON parse
    raw_bytes = S65N_P2_CALIB_JSON.read_bytes()
    cal_file_sha = hashlib.sha256(raw_bytes).hexdigest()
    if cal_file_sha != APPROVED_S65N_P2_CALIB_FILE_SHA256:
        raise ValueError(
            f'Locked T4_hist6 P2 calibration file SHA-256 drift detected: '
            f'{cal_file_sha} != approved {APPROVED_S65N_P2_CALIB_FILE_SHA256} ({S65N_P2_CALIB_JSON})'
        )
    calib = json.loads(raw_bytes.decode('utf-8'))
    val_files_sha = {dom: _file_sha256(DATA_S65 / f'{dom}_val.pt') for dom in OFFICIAL_DOMAINS_S54}
    expected_fp = dict(
        ckpt_file_sha256=adapter.ckpt_provenance['file_sha256'],
        ckpt_state_dict_sha256=adapter.ckpt_provenance['state_dict_sha256'],
        seed=int(seed),
        protocol='stage65f_canonical_max256_sample128_pool16',
        max_val_roots=256,
        max_res_per_class=128,
        min_class_samples=16,
        val_files_sha256=val_files_sha,
    )
    if not _validate_p2_calib_payload_s65n(calib, expected_fp):
        raise ValueError(
            f'Locked T4_hist6 P2 calibration failed strict fingerprint/residual validation: {S65N_P2_CALIB_JSON}'
        )
    if not _ecc_trace_complete_s65n(
        calib.get('ecc_trace'),
        expected_final_uuid=calib.get('fit_gpu_ref'),
        require_all_segments_closed=True,
        require_final_uuid=True,
    ):
        raise ValueError(
            f'Locked T4_hist6 P2 calibration failed complete ECC trace validation: {S65N_P2_CALIB_JSON}'
        )
    fp_sha = hashlib.sha256(json.dumps(calib['calib_fingerprint'], sort_keys=True).encode('utf-8')).hexdigest()
    return calib, str(S65N_P2_CALIB_JSON), cal_file_sha, calib['calib_fingerprint'], fp_sha


def _decode_committed_openloop_seq(
    res_plan: dict,
    codec: ActionCodecS65F,
    x0: torch.Tensor,
    prev_action_end: Optional[torch.Tensor],
    horizon: int,
) -> torch.Tensor:
    """Recover the EXACT committed multi-block action sequence `(horizon, 5, adim)` from `solve_clean_ac_mpc_v2`."""
    dev = x0.device
    brake_pt = codec.anchor_point_from_state(x0)
    has_zoh = (prev_action_end is not None) and codec.is_abs
    if bool(res_plan['executed_anchor']):
        if str(res_plan.get('anchor_kind', 'brake')) == 'zoh' and has_zoh:
            zoh_pt = prev_action_end.to(dev, dtype=torch.float32)
            seq = codec.make_explicit_anchor_seq(x0[None], int(horizon), a_anchor_pt=zoh_pt[None])[0]
        else:
            seq = codec.make_explicit_anchor_seq(x0[None], int(horizon), a_anchor_pt=None)[0]
    else:
        bk = res_plan['best_knots'].to(dev, dtype=torch.float32)
        assert int(bk.shape[0]) == int(horizon), f'Expected horizon={horizon} knots, got {bk.shape}'
        seq = codec.decode_knots(bk[None], x0[None], a_anchor_pt=brake_pt[None], tail_blocks=0)[0]
    seq = seq.clamp(-1.0, 1.0)
    blk0_diff = float((seq[0] - res_plan['a_exec'].to(dev, dtype=torch.float32)).abs().max().item())
    assert blk0_diff < 1e-5, f'Committed open-loop sequence block 0 mismatch vs solver a_exec: {blk0_diff}'
    return seq


def _compute_p2_summary_s65o(per_dom: Dict[str, dict], domains: List[str]) -> dict:
    def _m(fn):
        vals = [fn(per_dom[d]) for d in domains]
        vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        return float(np.mean(vals)) if vals else None

    a1 = _m(lambda r: r['t16_att1_all'])
    a2 = _m(lambda r: r['t16_att2_all'])
    a3 = _m(lambda r: r['t16_att3_all'])
    return dict(
        oneshot_complete=_m(lambda r: r['oneshot']['complete_only']),
        oneshot_all=_m(lambda r: r['oneshot']['all_end_state']),
        oneshot_nontrivial_complete=_m(lambda r: r['oneshot_nontrivial']['complete_only'] if r['oneshot_nontrivial'] else None),
        oneshot_anchor_rate=_m(lambda r: r['oneshot_anchor_rate']),
        t16_att1_all=a1,
        t16_att2_all=a2,
        t16_att3_all=a3,
        t16_att3_minus_att1=(float(a3 - a1) if (a1 is not None and a3 is not None) else None),
        t16_att1_complete=_m(lambda r: r['t16_att1']['complete_only']),
        t16_att2_complete=_m(lambda r: r['t16_att2']['complete_only']),
        t16_att3_complete=_m(lambda r: r['t16_att3']['complete_only']),
        t16_att1_nontrivial_all=_m(lambda r: r['t16_att1_nontrivial_all']),
        t16_att2_nontrivial_all=_m(lambda r: r['t16_att2_nontrivial_all']),
        t16_att3_nontrivial_all=_m(lambda r: r['t16_att3_nontrivial_all']),
        t16_any3_all_cumulative=_m(lambda r: r['t16_any3_all']),
        t16_any3_all=_m(lambda r: r['t16_any3_all']),
        t16_anchor_rate=_m(lambda r: r['t16_anchor_rate']),
        t17_complete=_m(lambda r: r['t17']['complete_only']),
        t17_all=_m(lambda r: r['t17']['all_end_state']),
        t17_anchor_rate=_m(lambda r: r['t17_anchor_rate']),
        plan_ms_per_block=_m(lambda r: r['plan_ms_per_block']),
    )


def run_p2_arm_s65o(
    arm_name: str,
    domains: Optional[List[str]] = None,
    ckpt_path: Path = T4_HIST6_CKPT_S65M,
    n_events: int = 48,
    num_samples: int = 256,
    num_elites: int = 32,
    n_iters: int = 4,
    seed: int = 6501,
    device: str = 'cuda:0',
    gpu_uuid: Optional[str] = None,
    use_cudagraph: bool = True,
    strict_t4_locked: bool = True,
    out_path: Optional[Path] = None,
) -> dict:
    assert arm_name in P2_ARMS_S65O, f'Unknown P2 arm: {arm_name}'
    spec = P2_ARMS_S65O[arm_name]
    doms = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)
    dev = torch.device(device)
    RES_S65O.mkdir(parents=True, exist_ok=True)
    ecc_trace = []
    ecc_p = RES_S65O / f'ecc_anomaly_{arm_name}_d{len(doms)}_s{int(seed)}_pid{os.getpid()}.json'
    ecc_s = resolve_and_assert_cuda_gpu_s65o(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'p2_s65o_start_{arm_name}',
    )
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    manifest = torch.load(DATA_S65 / 'manifest_cf_rewind_s65.pt', map_location='cpu', weights_only=False)
    adapter = Hist6WMAdapterS65N(ckpt_path, device=device, use_cudagraph=use_cudagraph)

    # STRICT calibration dispatch by experiment mode & dual checkpoint hash (NEVER by ckpt path!):
    # - Theme 1/2 formal runs (`strict_t4_locked=True` default) OR any checkpoint matching T4_hist6 dual hash
    #   MUST load the single approved locked Stage 65n val calibration (ZERO re-fit fallback!).
    # - Single-domain WM P2 (`strict_t4_locked=False`) is explicitly isolated to non-T4 Stage 65o SD checkpoints.
    is_t4_dual_hash = (
        adapter.ckpt_provenance['file_sha256'] == APPROVED_T4_HIST6_FILE_SHA256
        or adapter.ckpt_provenance['state_dict_sha256'] == APPROVED_T4_HIST6_SD_SHA256
    )
    if strict_t4_locked or is_t4_dual_hash:
        calib, calib_source, calib_file_sha256, calib_fingerprint, calib_fingerprint_sha256 = (
            _load_locked_t4_p2_calib_s65o(adapter, seed=seed)
        )
    else:
        assert len(doms) == 1, 'Non-locked calibration is strictly restricted to single-domain Stage 65o WMs!'
        assert Path(ckpt_path).resolve().is_relative_to(CKPT_DIR_S65O.resolve()), (
            f'Non-locked calibration refused for non-Stage65o ckpt: {ckpt_path}'
        )
        calib = fit_or_load_p2_calib_hist6_s65n(adapter, doms, seed=seed, gpu_uuid=gpu_ref)
        sd_short = adapter.ckpt_provenance['state_dict_sha256'][:12]
        cal_p = S65N_P2_CALIB_JSON.parent / f'p2_val_calib_hist6_{sd_short}_s{int(seed)}.json'
        raw_sd_bytes = cal_p.read_bytes()
        calib = json.loads(raw_sd_bytes.decode('utf-8'))
        calib_source = str(cal_p)
        calib_file_sha256 = hashlib.sha256(raw_sd_bytes).hexdigest()
        calib_fingerprint = calib.get('calib_fingerprint')
        calib_fingerprint_sha256 = (
            hashlib.sha256(json.dumps(calib_fingerprint, sort_keys=True).encode('utf-8')).hexdigest()
            if calib_fingerprint is not None else None
        )

    use_anchors = bool(spec['use_anchors'])
    rolling_t17 = bool(spec['rolling_t17'])
    kappa_gate = float(spec['kappa_gate'])
    reg_lambda = float(spec['reg_lambda'])
    t17_horizon = 1 if rolling_t17 else 3
    assert t17_horizon <= TRAIN_HORIZON_CAP_S65L

    per_dom = {}
    for dom in doms:
        t0 = time.monotonic()
        adapter.reset_hist_telemetry()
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
                if ep_x is not None:
                    is_c = (ep_x[:, oi][:, :, ei].amax(dim=(-1, -2)) > 0.15)
                else:
                    d_eo = torch.cdist(out_r['pose'][:, -1, oi, :3], out_r['pose'][:, -1, ei, :3]).amin(dim=(-1, -2))
                    is_c = (d_eo < 0.65)
                d_c = (p_hat[:, None] + eps_c[None] - g_pos[None, None]) / cohort_std_t[None, None]
                p_c = (d_c.pow(2).mean(dim=(-1, -2)).sqrt() < 0.2).float().mean(dim=1)
                d_n = (p_hat[:, None] + eps_n[None] - g_pos[None, None]) / cohort_std_t[None, None]
                p_n = (d_n.pow(2).mean(dim=(-1, -2)).sqrt() < 0.2).float().mean(dim=1)
                return torch.where(is_c, p_c, p_n) - 0.02 * rms.clamp_max(5.0)
            return _score_p2

        def _extract_zoh_end(hbuf_cur: RollingHist6BufferS65N):
            if codec.is_abs:
                last_a = hbuf_cur.last_raw_action_block()
                if last_a is not None:
                    return codec.undither_block_end(torch.as_tensor(last_a, device=dev, dtype=torch.float32))
            return None

        cfg_h1 = CleanACMPCConfigV2(
            horizon=1, tail_blocks=0, max_rollout_blocks=TRAIN_HORIZON_CAP_S65L,
            num_samples=int(num_samples), num_elites=int(num_elites), n_iters=int(n_iters), beta=2.0,
            use_anchors=use_anchors, kappa_gate=kappa_gate,
            sampling_center_mode='warm', reg_center_mode='brake', reg_lambda=reg_lambda,
            n_prior_rollouts=0, sampler_mode='gmm_cem', gmm_components=3,
        )
        cfg_t17 = CleanACMPCConfigV2(
            horizon=t17_horizon, tail_blocks=0, max_rollout_blocks=TRAIN_HORIZON_CAP_S65L,
            num_samples=int(num_samples), num_elites=int(num_elites), n_iters=int(n_iters), beta=2.0,
            use_anchors=use_anchors, kappa_gate=kappa_gate,
            sampling_center_mode='warm', reg_center_mode='brake', reg_lambda=reg_lambda,
            n_prior_rollouts=0, sampler_mode='gmm_cem', gmm_components=3,
        )

        init_nontriv, os_std, os_comp, os_anc = [], [], [], []
        t16_att_std = [[], [], []]
        t16_att_comp = [[], [], []]
        t16_any3, t16_anc = [], []
        t17_std, t17_comp, t17_anc, plan_ms = [], [], [], []
        try:
            for ev in full_cohort[:int(n_events)]:
                x_g1_np = ev['x_goal_h1']
                scorer_g1 = _make_p2_scorer(torch.as_tensor(x_g1_np, device=dev, dtype=torch.float32))

                # 1-Shot (structurally single-block H=1)
                obs0, hbuf0 = restore_env_with_hist6_s65n(env, dom, ev['restore_spec'])
                init_nontriv.append(bool(_rms_std_dist_s65d(dom, obs0['x'], x_g1_np, cohort_std_np) >= 0.2))
                tp0 = time.perf_counter()
                r_ctx = adapter.prepare_root(dom, obs0)
                res1 = solve_clean_ac_mpc_v2(
                    adapter, codec, r_ctx, scorer_g1, cfg_h1,
                    prev_action_end=_extract_zoh_end(hbuf0),
                    seed=65300 + ev['event_id'] * 13,
                )
                plan_ms.append((time.perf_counter() - tp0) * 1000.0)
                o1, _, _, _, inf1 = env.step(res1['a_exec'].cpu().numpy().astype(np.float32))
                os_std.append(float(_rms_std_dist_s65d(dom, o1['x'], x_g1_np, cohort_std_np) < 0.2))
                os_comp.append(int(inf1.get('exec_len', 5)) == BLOCK_STEPS_S59)
                os_anc.append(float(res1['executed_anchor']))

                # Table 16 (F1' 3 attempts from rewound root, each H=1; record INDEPENDENT att1/2/3 AND cumulative Any3!)
                prev_att_a, prev_att_obs, any_ok = None, None, False
                for att in range(3):
                    obs_r, hbuf_r = restore_env_with_hist6_s65n(env, dom, ev['restore_spec'])
                    r_ctx_r = adapter.prepare_root(dom, obs_r)
                    if att >= 1 and prev_att_a is not None and prev_att_obs is not None:
                        r_ctx_r = adapter.apply_f1_prime_retry_reabduction_s65n(r_ctx_r, prev_att_a, prev_att_obs)
                    res_a = solve_clean_ac_mpc_v2(
                        adapter, codec, r_ctx_r, scorer_g1, cfg_h1,
                        prev_action_end=_extract_zoh_end(hbuf_r),
                        seed=65400 + ev['event_id'] * 31 + att * 97,
                    )
                    t16_anc.append(float(res_a['executed_anchor']))
                    a_att_np = res_a['a_exec'].cpu().numpy().astype(np.float32)
                    o_att, _, _, _, inf_a = env.step(a_att_np)
                    att_ok = bool(_rms_std_dist_s65d(dom, o_att['x'], x_g1_np, cohort_std_np) < 0.2)
                    att_comp = (int(inf_a.get('exec_len', 5)) == BLOCK_STEPS_S59)
                    t16_att_std[att].append(float(att_ok))
                    t16_att_comp[att].append(att_comp)
                    any_ok = any_ok or att_ok
                    if att_comp:
                        prev_att_a, prev_att_obs = a_att_np, o_att
                    else:
                        prev_att_a, prev_att_obs = None, None
                t16_any3.append(float(any_ok))

                # Table 17 (3 consecutive blocks = 15 native steps toward x_goal_h1)
                obs_t17, hbuf_t17 = restore_env_with_hist6_s65n(env, dom, ev['restore_spec'])
                prev_a_t17 = _extract_zoh_end(hbuf_t17)
                t17_steps, t17_blks = 0, 0
                if rolling_t17:
                    # Closed-loop rolling execution: replan H=1 at each of 3 blocks with updated 6-step rolling history
                    for st_i in range(3):
                        r_ctx_t = adapter.prepare_root(dom, obs_t17)
                        res_t = solve_clean_ac_mpc_v2(
                            adapter, codec, r_ctx_t, scorer_g1, cfg_t17,
                            prev_action_end=prev_a_t17,
                            seed=65500 + ev['event_id'] * 43 + st_i * 7,
                        )
                        t17_anc.append(float(res_t['executed_anchor']))
                        a_t17_np = res_t['a_exec'].cpu().numpy().astype(np.float32)
                        prev_a_t17 = res_t['a_exec_end_undithered'].detach().clone()
                        obs_raw_t, _, tmr, trr, infr = env.step(a_t17_np)
                        ex_t = int(infr.get('exec_len', 5))
                        if ex_t == BLOCK_STEPS_S59:
                            hbuf_t17.push(obs_raw_t, a_t17_np)
                        obs_t17 = hbuf_t17.inject_into_obs(obs_raw_t)
                        t17_steps += ex_t
                        t17_blks += 1
                        if tmr or trr:
                            break
                else:
                    # Open-loop committed execution: plan ONCE at t=0 for H=3 blocks (<= 5 WM support), execute all 3!
                    r_ctx_t = adapter.prepare_root(dom, obs_t17)
                    res_t = solve_clean_ac_mpc_v2(
                        adapter, codec, r_ctx_t, scorer_g1, cfg_t17,
                        prev_action_end=prev_a_t17,
                        seed=65500 + ev['event_id'] * 43,
                    )
                    t17_anc.append(float(res_t['executed_anchor']))
                    a_seq_3 = _decode_committed_openloop_seq(
                        res_t, codec, r_ctx_t['x0'][0], prev_a_t17, horizon=3,
                    ).cpu().numpy().astype(np.float32)
                    for st_i in range(3):
                        obs_raw_t, _, tmr, trr, infr = env.step(a_seq_3[st_i])
                        ex_t = int(infr.get('exec_len', 5))
                        obs_t17 = obs_raw_t
                        t17_steps += ex_t
                        t17_blks += 1
                        if tmr or trr:
                            break
                t17_std.append(float(_rms_std_dist_s65d(dom, obs_t17['x'], x_g1_np, cohort_std_np) < 0.2))
                t17_comp.append(t17_blks == 3 and t17_steps == 15)
        finally:
            env.close()

        nt_idx = [i for i, f in enumerate(init_nontriv) if f]
        per_dom[dom] = dict(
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
            t16_att1_nontrivial_all=(float(np.mean([t16_att_std[0][i] for i in nt_idx])) if nt_idx else None),
            t16_att2_nontrivial_all=(float(np.mean([t16_att_std[1][i] for i in nt_idx])) if nt_idx else None),
            t16_att3_nontrivial_all=(float(np.mean([t16_att_std[2][i] for i in nt_idx])) if nt_idx else None),
            t16_any3_all=float(np.mean(t16_any3)),
            t16_anchor_rate=float(np.mean(t16_anc)),
            t17=_agg_comp(t17_std, t17_comp),
            t17_anchor_rate=float(np.mean(t17_anc)),
            plan_ms_per_block=float(np.mean(plan_ms)) if plan_ms else 0.0,
            hist6_telemetry=adapter.hist_telemetry_summary(),
            wall_sec=float(time.monotonic() - t0),
        )
        r = per_dom[dom]
        print(
            f'[P2-S65O {arm_name}] {dom:15s}: 1S={r["oneshot"]["complete_only"]*100:5.1f}% '
            f'NT={r["oneshot_nontrivial"]["complete_only"]*100 if r["oneshot_nontrivial"] else 0:5.1f}% '
            f'T16(a1/a2/a3)={r["t16_att1_all"]*100:4.1f}/{r["t16_att2_all"]*100:4.1f}/{r["t16_att3_all"]*100:4.1f}% '
            f'Any3={r["t16_any3_all"]*100:5.1f}% T17={r["t17"]["complete_only"]*100:5.1f}% '
            f'Anc(1S/T17)={r["oneshot_anchor_rate"]*100:4.1f}/{r["t17_anchor_rate"]*100:4.1f}% ({r["wall_sec"]:.1f}s)',
            flush=True,
        )

    resolve_and_assert_cuda_gpu_s65o(
        dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'p2_s65o_end_{arm_name}',
    )

    summary = _compute_p2_summary_s65o(per_dom, doms)
    out = dict(
        arm_name=arm_name,
        protocol=dict(
            controller='Fixed GMM-CEM v2 (solve_clean_ac_mpc_v2, K=3)',
            solver_entrypoint_qualname=_callable_qualname(solve_clean_ac_mpc_v2),
            protocol='P2',
            theme=spec['theme'],
            description=spec['description'],
            seed=int(seed),
            domains=doms,
            n_events=int(n_events),
            num_samples=int(num_samples),
            num_elites=int(num_elites),
            n_iters=int(n_iters),
            use_anchors=use_anchors,
            rolling_t17=rolling_t17,
            t17_plan_horizon=t17_horizon,
            kappa_gate=kappa_gate,
            reg_lambda=reg_lambda,
            calib_source=calib_source,
            calib_file_sha256=calib_file_sha256,
            calib_fingerprint_sha256=calib_fingerprint_sha256,
            calib_fingerprint=calib_fingerprint,
            f1_prime_retry_reabduction=True,
            physical_task_disclosure=(
                '1-Shot (H=1, 5 native steps) and T16 (3 rewound H=1 retries with F1-prime cache surgery) are structurally single-block tasks; '
                'rolling_t17=False changes ONLY T17 (3 consecutive blocks = 15 native steps toward x_goal_h1) from 3xH=1 closed-loop replanning '
                'to 1xH=3 committed open-loop execution planned at t=0 (within 5-block WM support). '
                'T16 explicitly reports independent attempt 1/2/3 success rates separate from cumulative Any3.'
            ),
            gpu_ref=gpu_ref,
        ),
        ckpt_provenance=adapter.ckpt_provenance,
        cudagraph_rollout_stats=adapter.cg_engine.stats(),
        ecc_trace=ecc_trace,
        summary=summary,
        per_domain=per_dom,
    )
    out_p = out_path if out_path is not None else (RES_S65O / f'ctrl_{arm_name}_ev{int(n_events)}_d{len(doms)}_s{int(seed)}.json')
    tmp_p = out_p.with_name(f'{out_p.name}.pid{os.getpid()}.tmp')
    dump_strict_json(tmp_p, out)
    os.replace(tmp_p, out_p)
    print(
        f'[SAVED-P2-S65O] {out_p} -> 1S={summary["oneshot_complete"]*100:.2f}% NT={summary["oneshot_nontrivial_complete"]*100:.2f}% '
        f'T16(a1/a2/a3)={summary["t16_att1_all"]*100:.2f}/{summary["t16_att2_all"]*100:.2f}/{summary["t16_att3_all"]*100:.2f}% '
        f'Any3={summary["t16_any3_all"]*100:.2f}% T17={summary["t17_complete"]*100:.2f}%',
        flush=True,
    )
    return out


def run_single_domain_p2_s65o(
    dom: str,
    ckpt_path: Path,
    n_events: int = 48,
    seed: int = 6501,
    device: str = 'cuda:0',
    gpu_uuid: Optional[str] = None,
    use_cudagraph: bool = True,
    out_path: Optional[Path] = None,
) -> dict:
    """Explicitly isolated single-domain Stage 65o WM P2 entry point (NEVER callable for Theme 1/2 T4_hist6 runs)."""
    return run_p2_arm_s65o(
        arm_name='p2_aligned_k000_l002',
        domains=[str(dom)],
        ckpt_path=Path(ckpt_path),
        n_events=int(n_events),
        seed=int(seed),
        device=device,
        gpu_uuid=gpu_uuid,
        use_cudagraph=use_cudagraph,
        strict_t4_locked=False,
        out_path=out_path,
    )


def verify_p2_s65o(device: str = 'cuda:0', gpu_uuid: Optional[str] = None, seed: int = 6501) -> dict:
    """Fast pre-launch smoke verification across P1-P3 param check, open-loop H=3 sequence parity,
    no-anchor enforcement, and T16 per-attempt reporting on 2 events of fetch_push + pusht."""
    dev = torch.device(device)
    ecc_trace = []
    ecc_p = RES_S65O / f'ecc_anomaly_verify_p2_s65o_pid{os.getpid()}.json'
    ecc_s = resolve_and_assert_cuda_gpu_s65o(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context='verify_p2_s65o_start',
    )
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    p1_check = verify_p1_already_aligned_with_p3()
    smoke_doms = ['fetch_push', 'pusht']
    # Strictly cover EVERY SINGLE ONE of the 6 formal Theme 1 & 2 P2 arms (zero omitted arms!)
    smoke_arms_list = tuple(P2_ARMS_S65O.keys())
    assert set(smoke_arms_list) == set(P2_ARMS_S65O.keys()) and len(smoke_arms_list) == 6
    smoke_out = {}
    ckpt_fshas, ckpt_sdshas, cal_fshas, cal_fpshas = set(), set(), set(), set()
    for arm in smoke_arms_list:
        tmp_json = RES_S65O / f'_verify_smoke_{arm}.json'
        res = run_p2_arm_s65o(
            arm, domains=smoke_doms, n_events=2, num_samples=32, num_elites=8, n_iters=2,
            seed=seed, device=device, gpu_uuid=gpu_ref, use_cudagraph=True, strict_t4_locked=True, out_path=tmp_json,
        )
        if not P2_ARMS_S65O[arm]['use_anchors']:
            assert res['summary']['oneshot_anchor_rate'] == 0.0
            assert res['summary']['t16_anchor_rate'] == 0.0
            assert res['summary']['t17_anchor_rate'] == 0.0
        for req_k in ('t16_att1_all', 't16_att2_all', 't16_att3_all', 't16_any3_all', 't17_complete'):
            assert res['summary'][req_k] is not None and math.isfinite(float(res['summary'][req_k]))
        ckpt_fshas.add(res['ckpt_provenance']['file_sha256'])
        ckpt_sdshas.add(res['ckpt_provenance']['state_dict_sha256'])
        cal_fshas.add(res['protocol']['calib_file_sha256'])
        cal_fpshas.add(res['protocol']['calib_fingerprint_sha256'])
        smoke_out[arm] = dict(
            ckpt_file_sha256=res['ckpt_provenance']['file_sha256'],
            ckpt_state_dict_sha256=res['ckpt_provenance']['state_dict_sha256'],
            calib_file_sha256=res['protocol']['calib_file_sha256'],
            calib_fingerprint_sha256=res['protocol']['calib_fingerprint_sha256'],
            summary=res['summary'],
            cudagraph_rollout_stats=res['cudagraph_rollout_stats'],
        )
        tmp_json.unlink(missing_ok=True)

    # Strict cross-arm provenance & calibration identity assertions across ALL 6 formal arms!
    assert len(smoke_out) == len(P2_ARMS_S65O) == 6 and set(smoke_out.keys()) == set(P2_ARMS_S65O.keys())
    assert len(ckpt_fshas) == 1 and next(iter(ckpt_fshas)) == APPROVED_T4_HIST6_FILE_SHA256 == p1_check['t4_ckpt_file_sha256']
    assert len(ckpt_sdshas) == 1 and next(iter(ckpt_sdshas)) == APPROVED_T4_HIST6_SD_SHA256 == p1_check['t4_ckpt_state_dict_sha256']
    assert len(cal_fshas) == 1 and next(iter(cal_fshas)) == APPROVED_S65N_P2_CALIB_FILE_SHA256
    assert len(cal_fpshas) == 1 and next(iter(cal_fpshas)) is not None

    resolve_and_assert_cuda_gpu_s65o(
        dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context='verify_p2_s65o_end',
    )
    ver = dict(
        all_passed=True,
        p1_alignment_check=p1_check,
        cross_arm_identity_verified=dict(
            arms_checked=list(smoke_arms_list),
            ckpt_file_sha256=next(iter(ckpt_fshas)),
            ckpt_state_dict_sha256=next(iter(ckpt_sdshas)),
            calib_file_sha256=next(iter(cal_fshas)),
            calib_fingerprint_sha256=next(iter(cal_fpshas)),
        ),
        smoke_arms=smoke_out,
        source_sha256={
            'whatif/stage65o_t4_ablate_sd_ctrl/__init__.py': _file_sha256(RES_S65O.parent.parent / 'whatif/stage65o_t4_ablate_sd_ctrl/__init__.py'),
            'whatif/stage65o_t4_ablate_sd_ctrl/gpu_health_s65o.py': _file_sha256(RES_S65O.parent.parent / 'whatif/stage65o_t4_ablate_sd_ctrl/gpu_health_s65o.py'),
            'whatif/stage65o_t4_ablate_sd_ctrl/p2_ablate_s65o.py': _file_sha256(RES_S65O.parent.parent / 'whatif/stage65o_t4_ablate_sd_ctrl/p2_ablate_s65o.py'),
        },
        gpu_ref=gpu_ref,
        ecc_trace=ecc_trace,
    )
    dump_strict_json(RES_S65O / 'verify_p2_s65o.json', ver)
    print('[VERIFY-P2-S65O] ALL PASSED!', flush=True)
    return ver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['verify', 'run'], required=True)
    ap.add_argument('--arm', default=None)
    ap.add_argument('--domains', nargs='*', default=None)
    ap.add_argument('--ckpt', default=str(T4_HIST6_CKPT_S65M))
    ap.add_argument('--n-events', type=int, default=48)
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--gpu-uuid', default=None)
    ap.add_argument('--no-cudagraph', action='store_true')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    if args.mode == 'verify':
        verify_p2_s65o(device=args.device, gpu_uuid=args.gpu_uuid, seed=args.seed)
    else:
        assert args.arm in P2_ARMS_S65O, f'Specify --arm in {sorted(P2_ARMS_S65O)}'
        run_p2_arm_s65o(
            arm_name=args.arm,
            domains=(args.domains if args.domains else None),
            ckpt_path=Path(args.ckpt),
            n_events=args.n_events,
            seed=args.seed,
            device=args.device,
            gpu_uuid=args.gpu_uuid,
            use_cudagraph=(not args.no_cudagraph),
            strict_t4_locked=True,
            out_path=(Path(args.out) if args.out else None),
        )


if __name__ == '__main__':
    main()
