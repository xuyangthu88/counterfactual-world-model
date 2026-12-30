"""Stage 65n Staged Chinese Plotting, Report Generation & Verified GitHub Push (`report_and_push_s65n.py`).

Generates publication-grade Chinese figures (NotoSansCJKsc-Regular), Chinese Markdown reports
(direct `$ ... $` / `$$ ... $$` math rendering, zero code-fenced formulas), raw source JSON copies,
and verified GitHub commits/pushes (`LOCAL_HEAD == REMOTE_HEAD`) for:
  - `stage1`: Items 1a, 1b, 2a, 2b Prediction, Contact Graph, M-ID/M-ID-delta, Abduction & PWSB Report
  - `stage2`: Item 3 Control Report (`t4_hist6_actor_abd_20k` on P1 / P2 / P3-20k vs `b1_canon`)
  - `final`:  Full Stage 65n Report (Items 1-4 including Item 4a P1-budget P3 & Item 4b 50k-step P3)
              + `/home/kailais/whatif_review_20261124/agy_hist6_pwsb_ctrl_20261229_answer.md`
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage65n_hist6_pwsb_ctrl import (
    CODEX_DIR_S65N,
    FINAL_ANSWER_PATH_S65N,
    MANIFEST_PATH_S65N,
    PROGRESS_MD_PATH_S65N,
    REP_S65N,
    RES_S65N,
    ROOT,
    T4_HIST6_CKPT_S65M,
)

# Configure Chinese font cleanly (zero tofu boxes!)
_ZH_FONT_PATH = Path('/home/kailais/.local/share/fonts/NotoSansCJKsc-Regular.otf')
if _ZH_FONT_PATH.exists():
    font_manager.fontManager.addfont(str(_ZH_FONT_PATH))
    _ZH_FONT_NAME = font_manager.FontProperties(fname=str(_ZH_FONT_PATH)).get_name()
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = [_ZH_FONT_NAME, 'DejaVu Sans']
else:
    plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150

DOM_ZH = {
    'fetch_push': 'Fetch推动',
    'fetch_slide': 'Fetch滑动',
    'ogbench_single': 'OGBench单块',
    'ogbench_double': 'OGBench双块',
    'pusht': 'PushT推T块',
    'cw_pushing': 'CW推动',
    'cw_picking': 'CW拾取',
    'cw_stacking2': 'CW双块堆叠',
}

ARM_ZH = {
    't3_base_combo_wide5x_20k': 'T3基座(宽5x,2步)',
    't3_actor_substep_abd_20k': 'T3施力者+5子步(2步)',
    't4_hist6_actor_abd_20k': 'T4六步历史基座(6步)',
    't7_pwsb_dp8_abd_20k': 'T7 PWSB基座(2步)',
    's65n_e1a_hist6_kin2passive_20k': '1a: 去图隔离(kin→被动)',
    's65n_e1b_hist6_zkin8_20k': '1b: z_kin降维至8维',
    's65n_e2a_hist6_pwsb_base_20k': '2a: 6步历史+PWSB',
    's65n_e2b_actor_substep_hist6_pwsb_20k': '2b: 施力者+5子步+6步+PWSB',
}

FIG_DIR = REP_S65N / 'figures'
SRC_JSON_DIR = REP_S65N / 'source_json'


def _load_json(p: Path) -> Optional[dict]:
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding='utf-8'))


def _copy_src_json(src: Path, alias: Optional[str] = None) -> Optional[str]:
    if not src.exists():
        return None
    SRC_JSON_DIR.mkdir(parents=True, exist_ok=True)
    dst_name = alias if alias else src.name
    dst = SRC_JSON_DIR / dst_name
    shutil.copy2(src, dst)
    return f'source_json/{dst_name}'


def _pct(v, digits=2, signed=False) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return '—'
    fmt = f'{{:+{""}.{digits}f}}%' if signed else f'{{:.{digits}f}}%'
    return fmt.format(float(v) * 100.0)


def _num(v, digits=4, signed=False) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return '—'
    fmt = f'{{:+{""}.{digits}f}}' if signed else f'{{:.{digits}f}}'
    return fmt.format(float(v))


def _g(d: Optional[dict], *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _bar_annotate(ax, bars, fmt='{:.1f}', dy=0.6, fontsize=8, raw_vals=None):
    for idx, b in enumerate(bars):
        h = raw_vals[idx] if raw_vals is not None else b.get_height()
        if h is not None and not (isinstance(h, float) and (math.isnan(h) or math.isinf(h))):
            va = 'bottom' if h >= 0 else 'top'
            off = dy if h >= 0 else -dy
            ax.text(
                b.get_x() + b.get_width() / 2.0, h + off, fmt.format(h),
                ha='center', va=va, fontsize=fontsize,
            )


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for ch in iter(lambda: f.read(1024 * 1024), b''):
            h.update(ch)
    return h.hexdigest()


def _val_or_nan(v, scale=100.0) -> float:
    if v is None:
        return float('nan')
    fv = float(v)
    return float('nan') if (math.isnan(fv) or math.isinf(fv)) else fv * scale


def _bar_finite(
    ax,
    xpos,
    raw_vals: List[float],
    width: float,
    label: str,
    color: str,
    fmt: str = '{:.1f}',
    dy: float = 0.8,
    fontsize: int = 8,
    annotate: bool = True,
    alpha: float = 1.0,
):
    """Plot bars STRICTLY for finite non-NaN values (NEVER rendering missing metrics as zero-height bars!)."""
    xs_ok, ys_ok = [], []
    for xv, yv in zip(xpos, raw_vals):
        if yv is not None and not (isinstance(yv, float) and (math.isnan(yv) or math.isinf(yv))):
            xs_ok.append(float(xv))
            ys_ok.append(float(yv))
    if not xs_ok:
        ax.bar([], [], width=width, label=label, color=color, alpha=alpha)
        return []
    bars = ax.bar(xs_ok, ys_ok, width=width, label=label, color=color, alpha=alpha)
    if annotate:
        _bar_annotate(ax, bars, fmt=fmt, dy=dy, fontsize=fontsize, raw_vals=ys_ok)
    return bars


def _ecc_trace_summary_s65n(
    trace,
    expected_final_uuid: Optional[str] = None,
    require_all_closed: bool = False,
    require_final_uuid: bool = True,
) -> Tuple[bool, int, int]:
    """Return `(is_complete_and_valid, n_uncorr_volatile, n_gpu8_hits)` — ALWAYS inspects every event even on
    1-event traces so ECC errors / GPU-8 hits are NEVER discarded, and NEVER treats missing traces as clean 0 errors!"""
    if not isinstance(trace, list) or len(trace) == 0:
        return False, 0, 0
    req_int = (
        'index', 'ecc_corr_volatile', 'ecc_uncorr_volatile', 'ecc_corr_aggregate', 'ecc_uncorr_aggregate',
        'remapped_rows_correctable', 'remapped_rows_uncorrectable',
    )
    valid = (len(trace) >= 2)
    uncorr = 0
    gpu8 = 0
    if not isinstance(trace[0], dict) or trace[0].get('event') != 'start':
        valid = False
    if not isinstance(trace[-1], dict) or trace[-1].get('event') != 'end':
        valid = False
    cur_seg = None
    segments = []
    for e in trace:
        if not isinstance(e, dict):
            valid = False
            continue
        ev = e.get('event')
        uid = e.get('uuid')
        if ev not in ('start', 'checkpoint', 'end') or not isinstance(uid, str) or not uid.startswith('GPU-') or len(uid) < 12:
            valid = False
        for ik in req_int:
            v = e.get(ik)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                valid = False
        if isinstance(e.get('index'), int) and not isinstance(e.get('index'), bool) and int(e['index']) == 8:
            gpu8 += 1
            valid = False
        if isinstance(e.get('ecc_uncorr_volatile'), int) and not isinstance(e.get('ecc_uncorr_volatile'), bool):
            uncorr += int(e['ecc_uncorr_volatile'])
            if int(e['ecc_uncorr_volatile']) != 0:
                valid = False
        if e.get('remapped_rows_pending') != 'No' or e.get('remapped_rows_failure') != 'No':
            valid = False
        if e.get('ecc_healthy') is not True or e.get('usable') is not True:
            valid = False
        if ev == 'checkpoint':
            sv = e.get('step')
            if isinstance(sv, bool) or not isinstance(sv, int) or sv <= 0:
                valid = False
        if ev == 'start':
            cur_seg = [e]
            segments.append(cur_seg)
        elif cur_seg is not None and cur_seg[-1].get('event') != 'end':
            if e.get('uuid') != cur_seg[0].get('uuid') or e.get('index') != cur_seg[0].get('index'):
                valid = False
            cur_seg.append(e)
        else:
            valid = False
    if not segments:
        valid = False
    elif require_all_closed:
        if any(len(seg) < 2 or seg[-1].get('event') != 'end' for seg in segments):
            valid = False
    else:
        if any(len(seg) < 2 or seg[-1].get('event') not in ('checkpoint', 'end') for seg in segments[:-1]):
            valid = False
        if len(segments[-1]) < 2 or segments[-1][-1].get('event') != 'end':
            valid = False
    if require_final_uuid:
        if not isinstance(expected_final_uuid, str) or not expected_final_uuid.startswith('GPU-') or len(expected_final_uuid) < 12:
            valid = False
        elif not segments or segments[-1][-1].get('uuid') != expected_final_uuid:
            valid = False
    elif expected_final_uuid is not None and (not segments or segments[-1][-1].get('uuid') != str(expected_final_uuid)):
        valid = False
    return valid, uncorr, gpu8


def _is_finite_real_s65n(v) -> bool:
    return (not isinstance(v, bool)) and isinstance(v, (int, float)) and math.isfinite(float(v))


def _is_nonneg_int_s65n(v) -> bool:
    return (not isinstance(v, bool)) and isinstance(v, int) and v >= 0


NO_VEL_DOMAINS_S65N = frozenset(('ogbench_single', 'ogbench_double', 'pusht'))


def _eval_wm_identity_ok_s65n(d: Optional[dict], arm_name: str, seed: int, expect_ref: Optional[bool]) -> bool:
    """Shared strict `eval_wm` identity validator (`arm_name`, exact int `seed`, `is_ref_stage65m`) used by BOTH
    `pipeline_queue_s65n._artifact_valid('eval_wm')` AND `report_and_push_s65n._load_eval_map` (R8-03C)."""
    if not isinstance(d, dict):
        return False
    if d.get('arm_name') != arm_name:
        return False
    sd_v = d.get('seed')
    if isinstance(sd_v, bool) or not isinstance(sd_v, int) or sd_v != int(seed):
        return False
    if expect_ref is not None and d.get('is_ref_stage65m') is not expect_ref:
        return False
    return True


def _validate_eval_wm_metrics_8dom_s65n(d: Optional[dict], require_extended: bool = True) -> bool:
    """Single source-of-truth 8-domain deep metric validator shared by BOTH `pipeline_queue_s65n` AND `report_and_push_s65n` (R6-04)!
    Covers Nominal/Wide-ID/Wide-OOD decomposed tests (H1/H5), M-ID/M-ID-delta probes (H1/H5), unified + union contact
    (summary + 8 domains), Protocol 1A (8 domains x all_roots/phys_excited_f0 x H1/H5), Protocol 1B canonical (8 domains x H1/H5
    + future_donor_audit conservation), and Protocol 1B causal-past-only companion (8 domains, strict 0 future donors)."""
    if not isinstance(d, dict) or len(d) == 0:
        return False
    exp_doms = set(OFFICIAL_DOMAINS_S54)
    # 1) Nominal / Wide-ID / Wide-OOD decomposed prediction metrics (8 domains x H1/H5)
    for sp_k in ('nominal_test', 'wide_phys_id_test', 'wide_phys_ood_test'):
        sp = d.get(sp_k)
        if not isinstance(sp, dict):
            return False
        pd_sp = sp.get('per_domain')
        if not isinstance(pd_sp, dict) or set(pd_sp.keys()) != exp_doms:
            return False
        for h_k in ('H1', 'H5'):
            if not _is_finite_real_s65n(_g(sp, 'summary', h_k, 'Passive_PosEff_R2')):
                return False
            for dm in OFFICIAL_DOMAINS_S54:
                dm_h = _g(pd_sp, dm, h_k)
                if not isinstance(dm_h, dict) or not all(
                    _is_finite_real_s65n(dm_h.get(mk)) for mk in ('Passive_PosEff_R2', 'Passive_PosDisp_R2', 'Passive_PosEff_RMSE', 'Passive_PosDisp_RMSE')
                ):
                    return False
    # 2) Protocol 1A Same-Root Physics Twin (present in both Stage 65m & Stage 65n!)
    p1a = d.get('protocol_1a_same_root_phys_twin')
    if not isinstance(p1a, dict):
        return False
    p1a_pd = p1a.get('per_domain')
    if not isinstance(p1a_pd, dict) or set(p1a_pd.keys()) != exp_doms:
        return False
    for sub_k in ('all_roots', 'phys_excited_f0'):
        for h_k in ('H1', 'H5'):
            if not _is_finite_real_s65n(_g(p1a, 'summary', sub_k, h_k, 'delta_pure_phys_true_vs_twin_obj_eff_r2')):
                return False
            for dm in OFFICIAL_DOMAINS_S54:
                if not _is_finite_real_s65n(_g(p1a_pd, dm, sub_k, h_k, 'delta_pure_phys_true_vs_twin_obj_eff_r2')):
                    return False
    # 3) Protocol 1B canonical (8 domains x H1/H5)
    p1b_c = d.get('protocol_1b_kin_matched_wide_ood')
    if not isinstance(p1b_c, dict):
        return False
    p1b_pd = p1b_c.get('per_domain')
    if not isinstance(p1b_pd, dict) or set(p1b_pd.keys()) != exp_doms:
        return False
    for h_k in ('H1', 'H5'):
        if not _is_finite_real_s65n(_g(p1b_c, 'summary', h_k, 'net_pure_phys_gap_eff_r2')):
            return False
        for dm in OFFICIAL_DOMAINS_S54:
            if not _is_finite_real_s65n(_g(p1b_pd, dm, h_k, 'net_pure_phys_gap_eff_r2')):
                return False

    if not require_extended:
        return True

    # 4) Extended Stage 65n: Nominal/Wide-ID/Wide-OOD M-ID & M-ID-delta probes (8 domains x H1/H5)
    # Note: In PushT, branches share continuation target positions so the position-controlled agent converges to the
    # same (x, y) by H5 (`sd_delta_ego ~ 1e-6 <= 5e-3`, `n_active_delta_ego_dims == 0` -> metric is `None`).
    # ALL other 285/288 `(split, domain, horizon, metric)` cells MUST have `n_active_*_dims > 0` and a finite float!
    req_mid_pairs = (
        ('M_ID_FullObs_R2', 'n_active_full_dims'),
        ('M_ID_DELTA_FullObs_R2', 'n_active_delta_full_dims'),
        ('M_ID_EgoPos3_R2', 'n_active_ego_dims'),
        ('M_ID_DELTA_EgoPos3_R2', 'n_active_delta_ego_dims'),
        ('M_ID_PassivePos3_R2', 'n_active_obj_dims'),
        ('M_ID_DELTA_PassivePos3_R2', 'n_active_delta_obj_dims'),
    )
    for mk_sp in ('nominal_mid_probes', 'wide_phys_id_mid_probes', 'wide_phys_ood_mid_probes'):
        mp = d.get(mk_sp)
        if not isinstance(mp, dict):
            return False
        pd_mp = mp.get('per_domain')
        if not isinstance(pd_mp, dict) or set(pd_mp.keys()) != exp_doms:
            return False
        for h_k in ('H1', 'H5'):
            if not all(_is_finite_real_s65n(_g(mp, 'summary', h_k, mk)) for mk, _ in req_mid_pairs):
                return False
            for dm in OFFICIAL_DOMAINS_S54:
                dm_h = _g(pd_mp, dm, h_k)
                if not isinstance(dm_h, dict):
                    return False
                for mk, n_act_k in req_mid_pairs:
                    if mk not in dm_h or n_act_k not in dm_h:
                        return False
                    n_act = dm_h[n_act_k]
                    val = dm_h[mk]
                    if not _is_nonneg_int_s65n(n_act):
                        return False
                    if dm == 'pusht' and h_k == 'H5' and mk == 'M_ID_DELTA_EgoPos3_R2':
                        if not ((n_act == 0 and val is None) or (n_act > 0 and _is_finite_real_s65n(val))):
                            return False
                    else:
                        if n_act <= 0 or not _is_finite_real_s65n(val):
                            return False
    # 5) Extended Stage 65n: Nominal/Wide-ID/Wide-OOD unified contact + union_edge (summary + 8 domains)
    for uc_sp in ('nominal_unified_contact', 'wide_phys_id_unified_contact', 'wide_phys_ood_unified_contact'):
        uc = d.get(uc_sp)
        if not isinstance(uc, dict):
            return False
        for s_key in ('summary', 'union_edge_summary'):
            if not (_is_finite_real_s65n(_g(uc, s_key, 'H1_mean_ee_to_obj_ap')) and _is_finite_real_s65n(_g(uc, s_key, 'H1_max_ee_to_obj_auroc'))):
                return False
        for pd_key in ('per_domain', 'union_edge_per_domain'):
            pd_u = uc.get(pd_key)
            if not isinstance(pd_u, dict) or set(pd_u.keys()) != exp_doms:
                return False
            for dm in OFFICIAL_DOMAINS_S54:
                if not (_is_finite_real_s65n(_g(pd_u, dm, 'H1_mean', 'ee_to_obj_ap')) and _is_finite_real_s65n(_g(pd_u, dm, 'H1_max', 'ee_to_obj_auroc'))):
                    return False
    # 6) Extended Stage 65n: future_donor_audit conservation across all 8 domains
    fda = p1b_c.get('future_donor_audit')
    if not isinstance(fda, dict):
        return False
    req_fda_tot = ('total_valid_pairs', 'total_same_ep_future_or_eq_donors', 'total_same_ep_past_donors', 'total_diff_ep_same_phys_donors')
    if not all(_is_nonneg_int_s65n(fda.get(k)) for k in req_fda_tot):
        return False
    if fda['total_valid_pairs'] != (fda['total_same_ep_future_or_eq_donors'] + fda['total_same_ep_past_donors'] + fda['total_diff_ep_same_phys_donors']):
        return False
    fda_pd = fda.get('per_domain')
    if not isinstance(fda_pd, dict) or set(fda_pd.keys()) != exp_doms:
        return False
    sum_v, sum_f, sum_p, sum_d = 0, 0, 0, 0
    for dm in OFFICIAL_DOMAINS_S54:
        fdm = fda_pd[dm]
        if not isinstance(fdm, dict) or not all(_is_nonneg_int_s65n(fdm.get(k)) for k in ('n_valid_pairs', 'n_same_ep_future_or_eq_donors', 'n_same_ep_past_donors', 'n_diff_ep_same_phys_donors')):
            return False
        if fdm['n_valid_pairs'] != (fdm['n_same_ep_future_or_eq_donors'] + fdm['n_same_ep_past_donors'] + fdm['n_diff_ep_same_phys_donors']):
            return False
        sum_v += fdm['n_valid_pairs']
        sum_f += fdm['n_same_ep_future_or_eq_donors']
        sum_p += fdm['n_same_ep_past_donors']
        sum_d += fdm['n_diff_ep_same_phys_donors']
    if (sum_v, sum_f, sum_p, sum_d) != (fda['total_valid_pairs'], fda['total_same_ep_future_or_eq_donors'], fda['total_same_ep_past_donors'], fda['total_diff_ep_same_phys_donors']):
        return False
    # 7) Extended Stage 65n: Protocol 1B strict causal-past-only companion (ALL 8 domains x H1/H5, strict 0 future donors, R8-03B)
    p1b_cp = d.get('protocol_1b_causal_past_only_wide_ood')
    if not isinstance(p1b_cp, dict) or p1b_cp.get('causal_past_only_enforced') is not True:
        return False
    for h_k in ('H1', 'H5'):
        ndv = _g(p1b_cp, 'summary', h_k, 'n_domains_valid')
        if (not _is_nonneg_int_s65n(ndv)) or ndv != len(OFFICIAL_DOMAINS_S54):
            return False
        if not _is_finite_real_s65n(_g(p1b_cp, 'summary', h_k, 'net_pure_phys_gap_eff_r2')):
            return False
    cp_pd = p1b_cp.get('per_domain')
    if not isinstance(cp_pd, dict) or set(cp_pd.keys()) != exp_doms:
        return False
    for dm in OFFICIAL_DOMAINS_S54:
        dv = cp_pd[dm]
        pa = dv.get('pair_audit') if isinstance(dv, dict) else None
        if not isinstance(pa, dict) or (not _is_nonneg_int_s65n(pa.get('n_valid_matched_pairs'))) or pa['n_valid_matched_pairs'] <= 0:
            return False
        if not _is_nonneg_int_s65n(pa.get('n_same_ep_future_donors')) or pa['n_same_ep_future_donors'] != 0:
            return False
        for h_k in ('H1', 'H5'):
            if not _is_finite_real_s65n(_g(dv, h_k, 'net_pure_phys_gap_eff_r2')):
                return False
    # 8) Extended Stage 65n: Episode persistence & physics-vs-transient linear probes (ID & OOD, 8 domains + per-domain linear_probe_r2, R8-03A)
    req_ep_sum = ('within_episode_variance_ratio', 'probe_r2_log_mass', 'probe_r2_friction', 'probe_r2_transient_v_root', 'probe_r2_transient_dp_root')
    req_lp_keys = ('log_mass', 'friction', 'transient_v_root', 'transient_dp_root')
    for ep_k in ('episode_persistence_and_probe_id', 'episode_persistence_and_probe_ood'):
        ep_b = d.get(ep_k)
        if not isinstance(ep_b, dict):
            return False
        if not all(_is_finite_real_s65n(_g(ep_b, 'summary', sk)) for sk in req_ep_sum):
            return False
        ep_pd = ep_b.get('per_domain')
        if not isinstance(ep_pd, dict) or set(ep_pd.keys()) != exp_doms:
            return False
        for dm in OFFICIAL_DOMAINS_S54:
            dm_ep = ep_pd[dm]
            if not isinstance(dm_ep, dict):
                return False
            exp_vel = (dm not in NO_VEL_DOMAINS_S65N)
            if dm_ep.get('has_vel') is not exp_vel:
                return False
            if not _is_finite_real_s65n(dm_ep.get('within_episode_variance_ratio')):
                return False
            lp = dm_ep.get('linear_probe_r2')
            if not isinstance(lp, dict) or not all(lk in lp for lk in req_lp_keys):
                return False
            for lk in ('log_mass', 'friction', 'transient_dp_root'):
                if not _is_finite_real_s65n(lp[lk]):
                    return False
            if exp_vel:
                if not _is_finite_real_s65n(lp['transient_v_root']):
                    return False
            else:
                if lp['transient_v_root'] is not None:
                    return False
    return True


def _is_valid_eval_payload_s65n(d: Optional[dict], require_extended: bool = True) -> bool:
    """Delegate directly to the single source-of-truth 8-domain deep metric validator (R6-04)."""
    return _validate_eval_wm_metrics_8dom_s65n(d, require_extended=require_extended)


def _load_eval_map(seed: int = 6501) -> Tuple[Dict[str, dict], Dict[str, str], Dict[str, str]]:
    """Return `(eval_dict, ref_source_map, loaded_input_sha256)` strictly validating payload completeness
    and explicitly separating Stage 65n extended ref evals from legacy Stage 65m fallback files!"""
    arms_new = [
        's65n_e1a_hist6_kin2passive_20k',
        's65n_e1b_hist6_zkin8_20k',
        's65n_e2a_hist6_pwsb_base_20k',
        's65n_e2b_actor_substep_hist6_pwsb_20k',
    ]
    arms_ref = [
        't3_base_combo_wide5x_20k',
        't3_actor_substep_abd_20k',
        't4_hist6_actor_abd_20k',
        't7_pwsb_dp8_abd_20k',
    ]
    out: Dict[str, dict] = {}
    ref_src: Dict[str, str] = {}
    input_shas: Dict[str, str] = {}
    for a in arms_new:
        p = RES_S65N / f'eval_wm_{a}_s{seed}.json'
        d = _load_json(p)
        if _eval_wm_identity_ok_s65n(d, a, seed, expect_ref=False) and _is_valid_eval_payload_s65n(d, require_extended=True):
            out[a] = d
            input_shas[str(p.relative_to(ROOT))] = _sha256_file(p)
            _copy_src_json(p)
    for a in arms_ref:
        p_ref = RES_S65N / 'ref_evals' / f'eval_wm_{a}_s{seed}.json'
        p_old = ROOT / 'results/stage65m_seven' / f'eval_wm_{a}_s{seed}.json'
        d_ref = _load_json(p_ref) if p_ref.exists() else None
        if _eval_wm_identity_ok_s65n(d_ref, a, seed, expect_ref=True) and _is_valid_eval_payload_s65n(d_ref, require_extended=True):
            out[a] = d_ref
            ref_src[a] = 'stage65n_extended_ref'
            input_shas[str(p_ref.relative_to(ROOT))] = _sha256_file(p_ref)
            _copy_src_json(p_ref, alias=f'ref_{p_ref.name}')
        else:
            d_old = _load_json(p_old) if p_old.exists() else None
            if _eval_wm_identity_ok_s65n(d_old, a, seed, expect_ref=None) and _is_valid_eval_payload_s65n(d_old, require_extended=False):
                out[a] = d_old
                ref_src[a] = 'stage65m_legacy_fallback'
                input_shas[str(p_old.relative_to(ROOT))] = _sha256_file(p_old)
                _copy_src_json(p_old, alias=f'legacy_ref_{p_old.name}')
            else:
                ref_src[a] = 'missing'
    return out, ref_src, input_shas


# =============================================================================
# Stage 1 Figures & Chinese Report (Items 1a, 1b, 2a, 2b)
# =============================================================================

def _plot_fig1_item1(ev: Dict[str, dict]) -> Optional[str]:
    keys = ['t4_hist6_actor_abd_20k', 's65n_e1a_hist6_kin2passive_20k', 's65n_e1b_hist6_zkin8_20k']
    if not all(k in ev for k in keys):
        return None
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    labels = [ARM_ZH[k] for k in keys]
    colors = ['#2E86AB', '#E07A5F', '#3D405B']

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    # Panel A: Passive PosEff R2 (Nominal / Wide-ID / Wide-OOD H1)
    x = np.arange(3)
    w = 0.24
    splits = [('nominal_test', '常规分布 H1'), ('wide_phys_id_test', '宽物理 ID H1'), ('wide_phys_ood_test', '宽物理 OOD H1')]
    for i, k in enumerate(keys):
        raw = [_val_or_nan(_g(ev[k], sp, 'summary', 'H1', 'Passive_PosEff_R2')) for sp, _ in splits]
        _bar_finite(axes[0], x + (i - 1) * w, raw, width=w, label=labels[i], color=colors[i], fmt='{:.1f}%', dy=0.8, fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s[1] for s in splits], fontsize=10)
    axes[0].set_ylabel('被动物体动作效果解释方差 effR² (%)', fontsize=10)
    axes[0].set_title('(a) 反事实预测精度（Passive PosEff R²）', fontsize=11, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(fontsize=8.5)

    # Panel B: Unified Contact AP & AUROC (Wide-ID)
    metrics_c = [
        ('wide_phys_id_unified_contact', 'summary', 'H1_mean_ee_to_obj_ap', '接触门控 AP'),
        ('wide_phys_id_unified_contact', 'summary', 'H1_max_ee_to_obj_auroc', '接触门控 AUROC'),
        ('wide_phys_id_unified_contact', 'union_edge_summary', 'H1_mean_ee_to_obj_ap', '联合图 AP'),
    ]
    x2 = np.arange(len(metrics_c))
    for i, k in enumerate(keys):
        raw = [_val_or_nan(_g(ev[k], m[0], m[1], m[2])) for m in metrics_c]
        _bar_finite(axes[1], x2 + (i - 1) * w, raw, width=w, label=labels[i], color=colors[i], fmt='{:.1f}%', dy=0.8, fontsize=8)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([m[3] for m in metrics_c], fontsize=9.5)
    axes[1].set_ylabel('指标值 (%)', fontsize=10)
    axes[1].set_ylim(0, 108)
    axes[1].set_title('(b) 宽物理 ID 接触边识别（AP / AUROC）', fontsize=11, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.25)
    axes[1].legend(fontsize=8.5)

    # Panel C: Protocol 1A Twin Exc H1 & z0con passive CF residual
    twin_vals = [_val_or_nan(_g(ev[k], 'protocol_1a_same_root_phys_twin', 'summary', 'phys_excited_f0', 'H1', 'delta_pure_phys_true_vs_twin_obj_eff_r2')) for k in keys]
    z0_vals = [_val_or_nan(_g(ev[k], 'wide_phys_id_unified_contact', 'kin_to_passive_diagnostics', 'summary', 'z0con_passive_cf_rms_h1'), scale=1000.0) for k in keys]
    x3 = np.arange(3)
    _bar_finite(axes[2], x3 - 0.17, twin_vals, width=0.32, color='#2A9D8F', label='孪生Exc溯因ΔeffR² (pp)', fmt='{:+.2f}', dy=0.15, fontsize=8)
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(['T4基座', '1a: kin→被动', '1b: z_kin=8'], fontsize=9.5)
    axes[2].set_ylabel('同根物理孪生 Exc ΔeffR² (pp)', color='#2A9D8F', fontsize=10)
    axes[2].axhline(0.0, color='gray', lw=0.8, ls='--')
    ax2r = axes[2].twinx()
    _bar_finite(ax2r, x3 + 0.17, z0_vals, width=0.32, color='#E76F51', alpha=0.85, label='e_con=0被动反事实RMS (×1e-3)', fmt='{:.2f}', dy=0.15, fontsize=8)
    ax2r.set_ylabel('强制关闭接触门控后被动反事实RMS (×10⁻³)', color='#E76F51', fontsize=9.5)
    axes[2].set_title('(c) 去混杂溯因增益与非空壳消融诊断', fontsize=11, fontweight='bold')
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, fontsize=8, loc='upper right')

    fig.suptitle('实验 1（1a 去图隔离 / 1b z_kin=8）在 6 步真实因果历史基座上的干净消融对比（seed=6501）', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = FIG_DIR / 'fig1_item1_ablations_zh.png'
    fig.savefig(p, bbox_inches='tight')
    plt.close(fig)
    return f'figures/{p.name}'


def _plot_fig2_item2(ev: Dict[str, dict]) -> Optional[str]:
    keys = [
        't3_base_combo_wide5x_20k',
        't3_actor_substep_abd_20k',
        't4_hist6_actor_abd_20k',
        't7_pwsb_dp8_abd_20k',
        's65n_e2a_hist6_pwsb_base_20k',
        's65n_e2b_actor_substep_hist6_pwsb_20k',
    ]
    keys = [k for k in keys if k in ev]
    if len(keys) < 4:
        return None
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(keys))
    labels = [ARM_ZH[k] for k in keys]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))
    # Panel A: Wide-ID H1 & H5 Passive PosEff R2 (NEVER render missing as 0.0!)
    w = 0.34
    id_h1 = [_val_or_nan(_g(ev[k], 'wide_phys_id_test', 'summary', 'H1', 'Passive_PosEff_R2')) for k in keys]
    id_h5 = [_val_or_nan(_g(ev[k], 'wide_phys_id_test', 'summary', 'H5', 'Passive_PosEff_R2')) for k in keys]
    _bar_finite(axes[0], x - w / 2, id_h1, w, label='宽物理 ID H1', color='#1D3557', fmt='{:.1f}', dy=0.8, fontsize=7.5)
    _bar_finite(axes[0], x + w / 2, id_h5, w, label='宽物理 ID H5', color='#457B9D', fmt='{:.1f}', dy=0.8, fontsize=7.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=22, ha='right', fontsize=8.5)
    axes[0].set_ylabel('被动物体 effR² (%)', fontsize=10)
    axes[0].set_title('(a) 宽物理 5× 分布内反事实预测（Wide-ID）', fontsize=11, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.25)
    axes[0].legend(fontsize=8.5)

    # Panel B: Wide-OOD H1 & H5 Passive PosEff R2
    ood_h1 = [_val_or_nan(_g(ev[k], 'wide_phys_ood_test', 'summary', 'H1', 'Passive_PosEff_R2')) for k in keys]
    ood_h5 = [_val_or_nan(_g(ev[k], 'wide_phys_ood_test', 'summary', 'H5', 'Passive_PosEff_R2')) for k in keys]
    _bar_finite(axes[1], x - w / 2, ood_h1, w, label='宽物理 OOD H1', color='#E63946', fmt='{:.1f}', dy=0.8, fontsize=7.5)
    _bar_finite(axes[1], x + w / 2, ood_h5, w, label='宽物理 OOD H5', color='#F4A261', fmt='{:.1f}', dy=0.8, fontsize=7.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=22, ha='right', fontsize=8.5)
    axes[1].set_ylabel('被动物体 effR² (%)', fontsize=10)
    axes[1].set_title('(b) 宽物理 5× 分布外反事实预测（Wide-OOD）', fontsize=11, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.25)
    axes[1].legend(fontsize=8.5)

    # Panel C: Protocol 1A Twin Exc H1 & PWSB persistence within_episode_variance_ratio (ID)
    tw_h1 = [_val_or_nan(_g(ev[k], 'protocol_1a_same_root_phys_twin', 'summary', 'phys_excited_f0', 'H1', 'delta_pure_phys_true_vs_twin_obj_eff_r2')) for k in keys]
    rho_id = [_val_or_nan(_g(ev[k], 'episode_persistence_and_probe_id', 'summary', 'within_episode_variance_ratio')) for k in keys]
    _bar_finite(axes[2], x - w / 2, tw_h1, w, label='孪生Exc H1 ΔeffR² (pp)', color='#2A9D8F', fmt='{:+.1f}', dy=0.4, fontsize=7.5)
    _bar_finite(axes[2], x + w / 2, rho_id, w, label='回合持久性方差比 (×100)', color='#8338EC', fmt='{:.1f}', dy=0.4, fontsize=7.5)
    axes[2].axhline(0.0, color='gray', lw=0.8, ls='--')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=22, ha='right', fontsize=8.5)
    axes[2].set_ylabel('溯因增益 (pp) / 持久性 (×100)', fontsize=10)
    axes[2].set_title('(c) 同根物理孪生 Exc 溯因与回合持久性', fontsize=11, fontweight='bold')
    axes[2].grid(axis='y', alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.suptitle('实验 2（2a 6步+PWSB vs 2b 施力者+5子步+6步+PWSB）与 Stage 65m 全系参照对比（宽物理 5× 327,680 根）', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = FIG_DIR / 'fig2_item2_pwsb_wide5x_zh.png'
    fig.savefig(p, bbox_inches='tight')
    plt.close(fig)
    return f'figures/{p.name}'


def _plot_fig3_mid(ev: Dict[str, dict]) -> Optional[str]:
    order = [
        't3_base_combo_wide5x_20k', 't3_actor_substep_abd_20k', 't4_hist6_actor_abd_20k', 't7_pwsb_dp8_abd_20k',
        's65n_e1a_hist6_kin2passive_20k', 's65n_e1b_hist6_zkin8_20k',
        's65n_e2a_hist6_pwsb_base_20k', 's65n_e2b_actor_substep_hist6_pwsb_20k',
    ]
    keys = [k for k in order if k in ev and 'wide_phys_id_mid_probes' in ev[k]]
    if len(keys) < 2:
        return None
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(keys))
    labels = [ARM_ZH[k] for k in keys]
    w = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.4))
    for ai, (sp_key, sp_title) in enumerate([('wide_phys_id_mid_probes', '宽物理 ID'), ('wide_phys_ood_mid_probes', '宽物理 OOD')]):
        v_full = [_val_or_nan(_g(ev[k], sp_key, 'summary', 'H1', 'M_ID_DELTA_FullObs_R2')) for k in keys]
        v_ego = [_val_or_nan(_g(ev[k], sp_key, 'summary', 'H1', 'M_ID_DELTA_EgoPos3_R2')) for k in keys]
        v_obj = [_val_or_nan(_g(ev[k], sp_key, 'summary', 'H1', 'M_ID_DELTA_PassivePos3_R2')) for k in keys]
        _bar_finite(axes[ai], x - w, v_full, w, label='总体 M-ID-Δ (FullObs)', color='#264653', annotate=False)
        _bar_finite(axes[ai], x, v_ego, w, label='本体 M-ID-Δ (EgoPos3)', color='#2A9D8F', annotate=False)
        _bar_finite(axes[ai], x + w, v_obj, w, label='被动物体 M-ID-Δ (PassivePos3)', color='#E76F51', fmt='{:.1f}', dy=0.8, fontsize=7.5)
        axes[ai].set_xticks(x)
        axes[ai].set_xticklabels(labels, rotation=24, ha='right', fontsize=8.5)
        axes[ai].set_ylabel('M-ID-Δ R² (%)（去绝对位置混淆）', fontsize=10)
        axes[ai].set_title(f'{sp_title} H1 动作效果解耦指标（总体 / 本体 / 被动物体）', fontsize=11, fontweight='bold')
        axes[ai].grid(axis='y', alpha=0.25)
        axes[ai].legend(fontsize=8.5)

    fig.suptitle('总体 / 本体 / 被动物体 M-ID-Δ 对比（严格区分绝对状态与动作增量效果）', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = FIG_DIR / 'fig3_mid_and_decomposed_zh.png'
    fig.savefig(p, bbox_inches='tight')
    plt.close(fig)
    return f'figures/{p.name}'


def _plot_fig4_per_domain(ev: Dict[str, dict]) -> Optional[str]:
    keys = [
        't4_hist6_actor_abd_20k', 't7_pwsb_dp8_abd_20k',
        's65n_e1a_hist6_kin2passive_20k', 's65n_e1b_hist6_zkin8_20k',
        's65n_e2a_hist6_pwsb_base_20k', 's65n_e2b_actor_substep_hist6_pwsb_20k',
    ]
    keys = [k for k in keys if k in ev]
    if len(keys) < 2:
        return None
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    mat_id = np.zeros((len(keys), len(OFFICIAL_DOMAINS_S54)), dtype=np.float32)
    mat_ood = np.zeros((len(keys), len(OFFICIAL_DOMAINS_S54)), dtype=np.float32)
    for i, k in enumerate(keys):
        for j, d in enumerate(OFFICIAL_DOMAINS_S54):
            mat_id[i, j] = _val_or_nan(_g(ev[k], 'wide_phys_id_test', 'per_domain', d, 'H1', 'Passive_PosEff_R2'), scale=100.0)
            mat_ood[i, j] = _val_or_nan(_g(ev[k], 'wide_phys_ood_test', 'per_domain', d, 'H1', 'Passive_PosEff_R2'), scale=100.0)

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.2))
    for ai, (mat, title, vmin, vmax) in enumerate([
        (mat_id, '(a) 宽物理 ID H1 被动物体 effR² (%)', 30.0, 95.0),
        (mat_ood, '(b) 宽物理 OOD H1 被动物体 effR² (%)', 10.0, 90.0),
    ]):
        im = axes[ai].imshow(mat, cmap='YlGnBu', aspect='auto', vmin=vmin, vmax=vmax)
        axes[ai].set_xticks(np.arange(len(OFFICIAL_DOMAINS_S54)))
        axes[ai].set_xticklabels([DOM_ZH[d] for d in OFFICIAL_DOMAINS_S54], rotation=26, ha='right', fontsize=9)
        axes[ai].set_yticks(np.arange(len(keys)))
        axes[ai].set_yticklabels([ARM_ZH[k] for k in keys], fontsize=9)
        for i in range(len(keys)):
            for j in range(len(OFFICIAL_DOMAINS_S54)):
                v = mat[i, j]
                if not np.isnan(v):
                    axes[ai].text(j, i, f'{v:.1f}', ha='center', va='center', fontsize=8,
                                  color=('white' if v > (vmin + vmax) * 0.58 else 'black'))
        axes[ai].set_title(title, fontsize=11, fontweight='bold')
        fig.colorbar(im, ax=axes[ai], fraction=0.046, pad=0.04)

    fig.suptitle('8 域逐域宽物理 5× 反事实预测热力图（Passive PosEff R²，H=1，seed=6501）', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = FIG_DIR / 'fig4_per_domain_heatmap_zh.png'
    fig.savefig(p, bbox_inches='tight')
    plt.close(fig)
    return f'figures/{p.name}'


def build_stage1_report(seed: int = 6501) -> Tuple[Path, Dict[str, str]]:
    REP_S65N.mkdir(parents=True, exist_ok=True)
    ev, ref_src, input_shas = _load_eval_map(seed=seed)
    ver_m_p = RES_S65N / 'verify_models_s65n.json'
    ver_q_p = RES_S65N / 'verify_queue_s65n.json'
    gates_p = CODEX_DIR_S65N / 'codex_gates_s65n.json'
    ver_m = _load_json(ver_m_p)
    gates = _load_json(gates_p) or {}
    for _aux_p in (ver_m_p, ver_q_p, gates_p):
        if _aux_p.exists():
            _copy_src_json(_aux_p)
            input_shas[str(_aux_p.relative_to(ROOT))] = _sha256_file(_aux_p)

    f1 = _plot_fig1_item1(ev)
    f2 = _plot_fig2_item2(ev)
    f3 = _plot_fig3_mid(ev)
    f4 = _plot_fig4_per_domain(ev)

    order_all = [
        't3_base_combo_wide5x_20k', 't3_actor_substep_abd_20k', 't4_hist6_actor_abd_20k', 't7_pwsb_dp8_abd_20k',
        's65n_e1a_hist6_kin2passive_20k', 's65n_e1b_hist6_zkin8_20k',
        's65n_e2a_hist6_pwsb_base_20k', 's65n_e2b_actor_substep_hist6_pwsb_20k',
    ]
    present = [a for a in order_all if a in ev]
    g_pred = gates.get('R_PRED', {})
    now_str = time.strftime('%Y-%m-%d %H:%M:%S +08')

    md = [
        '# Stage 65n 阶段一中文报告：6 步真实因果历史结构消融（实验 1）与宽物理 5× PWSB 组合评测（实验 2）',
        '',
        f'> **生成时间**：`{now_str}` | **随机种子**：单种子 `seed = {seed}`（仅代表本次单种子实测，不宣称多种子统计显著性）',
        '> **论文核心叙事主线**：因果图建立 $\\to$ 事实轨迹溯因 $\\to$ 根据因果图反事实预测 $\\to$ 提升非平滑接触物理过程的反事实预测精度。',
        f'> **实现审查门禁（`R_PRED`）**：监督模型 `{g_pred.get("actual_model", "-")}`（推理档 `{g_pred.get("actual_effort", "-")}`），审查结论 **{g_pred.get("verdict", "PENDING")}**；全程未调用 Claude。',
        '',
        '## 1. 实验设计与组件边界（严格隔离旧 31 项）',
        '',
        '本次 4 组新模型训练均基于 Stage 65m 最新宽物理 $5\\times$ 数据集（`data/stage65m/train_wide5x`，总计 `327,680` 根轨迹，8 域联合，训练步数 `20,000` 步，`eff_bs = 128`），采用 `torch.cuda.CUDAGraph` 训练加速并保留完整数值等价核验与优雅回退元数据：',
        '',
        '| 实验臂 | 代码标识 | 真实历史步数 | 施力者感知接触图 | 5 子步时序编码 | PWSB 精度加权后验 | 图隔离 (`kin→被动`) | $z_{\\mathrm{kin}} / z_{\\mathrm{con}}$ 维度 | 参数量 | 关键对照对象 |',
        '|---|---|---:|---|---|---|---|---|---:|---|',
    ]
    for a in present:
        m = ev[a].get('meta', {})
        ck = ev[a].get('ckpt_provenance', {})
        if a in ('s65n_e1a_hist6_kin2passive_20k', 's65n_e1b_hist6_zkin8_20k', 's65n_e2a_hist6_pwsb_base_20k', 's65n_e2b_actor_substep_hist6_pwsb_20k'):
            src_lbl = '本批次新训练'
        elif ref_src.get(a) == 'stage65n_extended_ref':
            src_lbl = 'Stage 65n 扩展只读参照'
        else:
            src_lbl = '历史 Stage 65m 只读回退（缺扩展字段）'
        md.append(
            f'| {ARM_ZH[a]} | `{a}` | {ev[a].get("hist_steps", "-")} | '
            f'{"是" if m.get("use_actor_graph_hist") else "否"} | '
            f'{"是" if m.get("use_substep_act_seq") else "否"} | '
            f'{"是 ($d_p=8$)" if m.get("use_pwsb") else "否"} | '
            f'{"允许 (`allow_kin_to_passive=True`)" if m.get("allow_kin_to_passive") else "强制隔离"} | '
            f'{m.get("z_kin_dim", 24)} / {m.get("z_con_dim", 24)} | {ck.get("n_params", "-")} | '
            f'{src_lbl} |'
        )

    md += [
        '',
        '### 1.1 关键数学机制说明',
        '',
        '1. **实验 1a（去图隔离，允许 `kin` $\\to$ 被动物体产生有向边）**：用户本次明确授权放开 $M_{\\mathrm{kin}}$ 到被动刚体集合 $\\mathcal{V}_{\\mathrm{obj}}$ 的定向掩码，即在动力学消息传递中同时允许本体致动节点 $\\mathcal{V}_{\\mathrm{act}} = \\mathcal{V}_{\\mathrm{ee}} \\cup \\mathcal{V}_{\\mathrm{pro}}$ 通过 $M_{\\mathrm{kin}}$ 向 $\\mathcal{V}_{\\mathrm{obj}}$ 发出边；同时解除 $d_{\\mathrm{kin}}$ 与 $h_k$ 在被动槽位上的清零拦截，并将稀疏惩罚 $\\mathcal{L}_{\\mathrm{sparse}}$ 严格保留在 $M_{\\mathrm{contact}}$ 接触边门控 $e_{\\mathrm{contact}}$ 上，联合边概率定义为：',
        '',
        '$$',
        'e_{\\mathrm{union}}(i, j) = 1 - \\bigl(1 - e_{\\mathrm{contact}}(i, j)\\bigr)\\bigl(1 - e_{\\mathrm{kin}}(i, j)\\bigr)',
        '$$',
        '',
        '2. **实验 1b（$z_{\\mathrm{kin}}$ 降维至 8 维）**：在 `t4_hist6_actor_abd_20k` 同基座上仅将运动学溯因隐变量维度由 $d_{z_{\\mathrm{kin}}}=24$ 压缩至 $d_{z_{\\mathrm{kin}}}=8$，保持接触物理溯因隐变量 $d_{z_{\\mathrm{con}}}=24$ 与其余全部架构、损失权重、训练步数完全一致。',
        '3. **实验 2a 与 2b（6 步真实因果历史 + 精度加权回合共享物理后验 PWSB）**：在 6 步真实因果历史窗口内，严格按同回合时间步索引 $t_1 < t_2$ 构造无重复计数的去重权重 $w_2^{(m)} = \\mathbb{I}[t_2 - 6 + m + 1 > t_1]$（$m \\in \\{0,\\dots,5\\}$），使同回合先验与增量证据按精度加权融合，并保持动态接触图 $G_t$ 随未来几何与速度变化实时更新、绝不锁死：',
        '',
        '$$',
        '\\Lambda_{\\mathrm{post}} = \\Lambda_{\\mathrm{prior}} + \\sum_{m=0}^{5} w_2^{(m)}\\,v_m\\,\\Lambda_m, \\qquad \\mu_{\\mathrm{post}} = \\Lambda_{\\mathrm{post}}^{-1}\\!\\left(\\Lambda_{\\mathrm{prior}}\\mu_{\\mathrm{prior}} + \\sum_{m=0}^{5} w_2^{(m)}\\,v_m\\,\\Lambda_m\\hat{z}_m\\right)',
        '$$',
        '',
        '其中 `2a` 仅叠加「6 步真实历史 + PWSB」（不含施力者感知接触历史图与 5 子步时序动作编码器），`2b` 叠加「施力者感知接触图 + 5 子步时序编码 + 6 步真实历史 + PWSB」完整组合，可与 Stage 65m 的 `T3_base`、`T3_actor`、`T4_hist6`、`T7_PWSB` 形成干净的组件拆解对照。',
        '',
        '### 1.2 真实 6 步因果历史覆盖率与 FetchSlide 有效掩码如实披露',
        '',
        '所有 6 步模型均严格使用真实同回合连续转移并显式传入 `hist_valid` 掩码，**严禁重复凑帧**，也不将前置补零位冒称为 6 步真实历史。以下给出宽物理 ID/OOD 测试集各域真实有效历史转移步数分布（来源 `eval_hist_stats`）：',
        '',
        '| 领域 | 宽物理 ID 完整 6 步比例 | 宽物理 ID 平均有效步数 | 宽物理 ID 有效步数范围 | 宽物理 OOD 完整 6 步比例 | 说明 |',
        '|---|---:|---:|---|---:|---|',
    ]
    ref_h = ev.get('s65n_e1a_hist6_kin2passive_20k') or ev.get('t4_hist6_actor_abd_20k') or (ev[present[0]] if present else None)
    if ref_h:
        hs_id = _g(ref_h, 'eval_hist_stats', 'wide_phys_id', 'per_domain', default={}) or {}
        hs_ood = _g(ref_h, 'eval_hist_stats', 'wide_phys_ood', 'per_domain', default={}) or {}
        for dom in OFFICIAL_DOMAINS_S54:
            si = hs_id.get(dom, {})
            so = hs_ood.get(dom, {})
            note = '官方 50 步（10 宏块）上限减 5 步未来仅允许 2–5 真实前缀步，其余位显式 mask=0' if dom in ('fetch_push', 'fetch_slide') else '常规长回合真实 6 步连续因果历史'
            md.append(
                f'| {DOM_ZH[dom]} (`{dom}`) | {_pct(si.get("full6_frac"))} | {_num(si.get("mean_valid_trans"), 2)} | '
                f'[{si.get("min_valid_trans", "-")}, {si.get("max_valid_trans", "-")}] | {_pct(so.get("full6_frac"))} | {note} |'
            )

    md += [
        '',
        '## 2. 主体反事实预测与接触图精度汇总（常规 / 宽物理 ID / 宽物理 OOD）',
        '',
        '| 实验臂 | 常规 H1 被动 effR² | 宽物理 ID H1 被动 effR² / PosDisp R² / EffRMSE / DispRMSE | 宽物理 ID H5 被动 effR² | 宽物理 OOD H1 被动 effR² / PosDisp R² / EffRMSE / DispRMSE | 宽物理 OOD H5 被动 effR² | 宽物理 ID 接触 AP / AUROC | 联合图 AP / AUROC | $e_{\\mathrm{con}}=0$ 被动 CF RMS |',
        '|---|---:|---|---:|---|---:|---|---|---:|',
    ]
    for a in present:
        r = ev[a]
        n1 = _g(r, 'nominal_test', 'summary', 'H1', 'Passive_PosEff_R2')
        i1_e = _g(r, 'wide_phys_id_test', 'summary', 'H1', 'Passive_PosEff_R2')
        i1_d = _g(r, 'wide_phys_id_test', 'summary', 'H1', 'Passive_PosDisp_R2')
        i1_re = _g(r, 'wide_phys_id_test', 'summary', 'H1', 'Passive_PosEff_RMSE')
        i1_rd = _g(r, 'wide_phys_id_test', 'summary', 'H1', 'Passive_PosDisp_RMSE')
        i5_e = _g(r, 'wide_phys_id_test', 'summary', 'H5', 'Passive_PosEff_R2')
        o1_e = _g(r, 'wide_phys_ood_test', 'summary', 'H1', 'Passive_PosEff_R2')
        o1_d = _g(r, 'wide_phys_ood_test', 'summary', 'H1', 'Passive_PosDisp_R2')
        o1_re = _g(r, 'wide_phys_ood_test', 'summary', 'H1', 'Passive_PosEff_RMSE')
        o1_rd = _g(r, 'wide_phys_ood_test', 'summary', 'H1', 'Passive_PosDisp_RMSE')
        o5_e = _g(r, 'wide_phys_ood_test', 'summary', 'H5', 'Passive_PosEff_R2')
        ap_c = _g(r, 'wide_phys_id_unified_contact', 'summary', 'H1_mean_ee_to_obj_ap')
        au_c = _g(r, 'wide_phys_id_unified_contact', 'summary', 'H1_max_ee_to_obj_auroc')
        ap_u = _g(r, 'wide_phys_id_unified_contact', 'union_edge_summary', 'H1_mean_ee_to_obj_ap')
        au_u = _g(r, 'wide_phys_id_unified_contact', 'union_edge_summary', 'H1_max_ee_to_obj_auroc')
        z0cf = _g(r, 'wide_phys_id_unified_contact', 'kin_to_passive_diagnostics', 'summary', 'z0con_passive_cf_rms_h1')
        md.append(
            f'| {ARM_ZH[a]} | {_pct(n1)} | {_pct(i1_e)} / {_pct(i1_d)} / {_num(i1_re, 4)} / {_num(i1_rd, 4)} | {_pct(i5_e)} | '
            f'{_pct(o1_e)} / {_pct(o1_d)} / {_num(o1_re, 4)} / {_num(o1_rd, 4)} | {_pct(o5_e)} | '
            f'{_pct(ap_c)} / {_pct(au_c)} | {_pct(ap_u)} / {_pct(au_u)} | {_num(z0cf, 5)} |'
        )

    if f1:
        _z0_1a = _g(ev.get('s65n_e1a_hist6_kin2passive_20k'), 'wide_phys_id_unified_contact', 'kin_to_passive_diagnostics', 'summary', 'z0con_passive_cf_rms_h1')
        if _z0_1a is not None and math.isfinite(float(_z0_1a)):
            _z0_note = f'右图实测强制将 $M_{{\\mathrm{{contact}}}}$ 置零后 1a 被动反事实 RMS = `{float(_z0_1a):.5f}`（{"严格非零，验证非空壳消融" if float(_z0_1a) > 0.0 else "为零，未观察到非空壳残差"}）。'
        else:
            _z0_note = '右图展示强制将 $M_{\\mathrm{contact}}$ 置零后的被动反事实残差诊断（当前缺失值已留空）。'
        md += ['', f'![实验1干净消融对比]({f1})', '', f'*图 1：实验 1a（去图隔离，允许 `kin→被动` 边）与实验 1b（$z_{{\\mathrm{{kin}}}}=8$）相对于 `T4` 6 步真实因果历史基座的反事实预测、接触边识别与去混杂溯因诊断对比。{_z0_note}*']
    if f2:
        md += ['', f'![实验2宽物理PWSB组合对比]({f2})', '', '*图 2：实验 2a（6 步+PWSB）与实验 2b（施力者感知接触图+5 子步时序编码+6 步+PWSB）在宽物理 5× ID/OOD 与同根物理孪生 Exc 溯因及回合持久性上的完整对比。*']

    md += [
        '',
        '## 3. 总体 / 本体 / 被动物体 M-ID 与 M-ID-$\\Delta$ 解耦评测（严禁混淆绝对状态与动作效果）',
        '',
        '下表严格区分绝对状态预测指标（`M-ID`，受根位置主导）与动作效果增量预测指标（`M-ID-Δ`，剔除恒等位置基线），并拆分为总体（`FullObs`）、本体（`EgoPos3`）与被动物体（`PassivePos3`）：',
        '',
        '| 实验臂 | 宽ID 总体 M-ID / M-ID-Δ | 宽ID 本体 M-ID / M-ID-Δ | 宽ID 被动 M-ID / M-ID-Δ | 宽OOD 总体 M-ID / M-ID-Δ | 宽OOD 本体 M-ID / M-ID-Δ | 宽OOD 被动 M-ID / M-ID-Δ |',
        '|---|---|---|---|---|---|---|',
    ]
    for a in present:
        ri = _g(ev[a], 'wide_phys_id_mid_probes', 'summary', 'H1', default={}) or {}
        ro = _g(ev[a], 'wide_phys_ood_mid_probes', 'summary', 'H1', default={}) or {}
        md.append(
            f'| {ARM_ZH[a]} | {_pct(ri.get("M_ID_FullObs_R2"))} / {_pct(ri.get("M_ID_DELTA_FullObs_R2"))} | '
            f'{_pct(ri.get("M_ID_EgoPos3_R2"))} / {_pct(ri.get("M_ID_DELTA_EgoPos3_R2"))} | '
            f'{_pct(ri.get("M_ID_PassivePos3_R2"))} / {_pct(ri.get("M_ID_DELTA_PassivePos3_R2"))} | '
            f'{_pct(ro.get("M_ID_FullObs_R2"))} / {_pct(ro.get("M_ID_DELTA_FullObs_R2"))} | '
            f'{_pct(ro.get("M_ID_EgoPos3_R2"))} / {_pct(ro.get("M_ID_DELTA_EgoPos3_R2"))} | '
            f'{_pct(ro.get("M_ID_PassivePos3_R2"))} / {_pct(ro.get("M_ID_DELTA_PassivePos3_R2"))} |'
        )
    if f3:
        md += ['', f'![M-ID-delta解耦对比]({f3})', '', '*图 3：宽物理 ID/OOD 上总体（`FullObs`）、本体（`EgoPos3`）与被动物体（`PassivePos3`）的 `M-ID-Δ` $R^2$ 对比。*']

    md += [
        '',
        '## 4. 去混杂物理溯因评估（同根物理孪生 All / Exc 子集、协议 1B 与 PWSB 回合探针）',
        '',
        '> **协议 1B 供体边界透明说明**：标准 Stage 65m 协议 1B 离线供体诊断允许同回合供体（便于与 Stage 65m 严格对齐对比）；表中同时列出严格禁用同回合未来供体的因果过去伴随项（`1B-因果过去`），并在源 JSON 中披露具体同回合未来供体数量。',
        '',
        '| 实验臂 | 同根孪生 All H1 $\\Delta\\mathrm{eff}R^2$ | 同根孪生 Exc H1 $\\Delta\\mathrm{eff}R^2$ | 同根孪生 Exc H5 $\\Delta\\mathrm{eff}R^2$ | 协议 1B 净纯物理 $\\Delta$ (离线/因果过去) | ID 回合持久性方差比 | OOD 回合持久性方差比 | ID 物理探针 $R^2$ (摩擦/对数质量) | OOD 物理探针 $R^2$ (摩擦/对数质量) |',
        '|---|---:|---:|---:|---|---:|---:|---|---|',
    ]
    for a in present:
        r = ev[a]
        tw_all1 = _g(r, 'protocol_1a_same_root_phys_twin', 'summary', 'all_roots', 'H1', 'delta_pure_phys_true_vs_twin_obj_eff_r2')
        tw_exc1 = _g(r, 'protocol_1a_same_root_phys_twin', 'summary', 'phys_excited_f0', 'H1', 'delta_pure_phys_true_vs_twin_obj_eff_r2')
        tw_exc5 = _g(r, 'protocol_1a_same_root_phys_twin', 'summary', 'phys_excited_f0', 'H5', 'delta_pure_phys_true_vs_twin_obj_eff_r2')
        p1b_net = _g(r, 'protocol_1b_kin_matched_wide_ood', 'summary', 'H1', 'net_pure_phys_gap_eff_r2')
        p1b_cau = _g(r, 'protocol_1b_causal_past_only_wide_ood', 'summary', 'H1', 'net_pure_phys_gap_eff_r2')
        rho_i = _g(r, 'episode_persistence_and_probe_id', 'summary', 'within_episode_variance_ratio')
        rho_o = _g(r, 'episode_persistence_and_probe_ood', 'summary', 'within_episode_variance_ratio')
        pr_if = _g(r, 'episode_persistence_and_probe_id', 'summary', 'probe_r2_friction')
        pr_im = _g(r, 'episode_persistence_and_probe_id', 'summary', 'probe_r2_log_mass')
        pr_of = _g(r, 'episode_persistence_and_probe_ood', 'summary', 'probe_r2_friction')
        pr_om = _g(r, 'episode_persistence_and_probe_ood', 'summary', 'probe_r2_log_mass')
        md.append(
            f'| {ARM_ZH[a]} | {_pct(tw_all1, 2, signed=True)} | {_pct(tw_exc1, 2, signed=True)} | {_pct(tw_exc5, 2, signed=True)} | '
            f'{_pct(p1b_net, 2, signed=True)} / {_pct(p1b_cau, 2, signed=True)} | {_num(rho_i, 4)} | {_num(rho_o, 4)} | '
            f'{_num(pr_if, 3)} / {_num(pr_im, 3)} | {_num(pr_of, 3)} / {_num(pr_om, 3)} |'
        )

    if f4:
        md += ['', f'![8域逐域宽物理热力图]({f4})', '', '*图 4：8 域逐域宽物理 ID 与 OOD H1 被动物体动作效果解释方差（`Passive PosEff R²`）热力图。*']

    md += [
        '',
        '## 5. CUDA Graph 实测加速、数值等价与训练/评测双侧 GPU/ECC 溯源',
        '',
        '| 实验臂 | CUDA Graph 启用状态 | 正式批量 B=16×8 加速比 | 累积8微步权重最大误差 | 训练总耗时 (s) | 训练 GPU UUID (ECC异常) | 评测 GPU UUID (ECC异常) |',
        '|---|---|---:|---:|---:|---|---|',
    ]
    n_valid_tr, n_missing_tr, tot_ecc_err, tot_gpu8 = 0, 0, 0, 0
    new_arm_list = ('s65n_e1a_hist6_kin2passive_20k', 's65n_e1b_hist6_zkin8_20k', 's65n_e2a_hist6_pwsb_base_20k', 's65n_e2b_actor_substep_hist6_pwsb_20k')
    for a in new_arm_list:
        if a not in ev:
            n_missing_tr += 2  # Both train_ecc_trace and eval ecc_trace missing!
            continue
        cgm = _g(ev[a], 'meta', 'cudagraph_train_meta', default={}) or {}
        va = _g(ver_m, 'arms', a, 'cudagraph_audit', default={}) or {}
        max_wd = _g(va, 'grad_accum_parity', 'max_weight_abs_diff')
        tr_ok, tr_ecc_n, tr_g8 = _ecc_trace_summary_s65n(_g(ev[a], 'train_ecc_trace'), expected_final_uuid=ev[a].get('train_gpu_ref'), require_all_closed=False, require_final_uuid=True)
        ev_ok, ev_ecc_n, ev_g8 = _ecc_trace_summary_s65n(ev[a].get('ecc_trace'), expected_final_uuid=ev[a].get('gpu_ref'), require_all_closed=True, require_final_uuid=True)
        for ok_b, u_n, g8_n in ((tr_ok, tr_ecc_n, tr_g8), (ev_ok, ev_ecc_n, ev_g8)):
            if ok_b:
                n_valid_tr += 1
            else:
                n_missing_tr += 1
            tot_ecc_err += u_n
            tot_gpu8 += g8_n
        tr_str = f'`{ev[a].get("train_gpu_ref", "-")}` (完整/异常={tr_ecc_n})' if tr_ok else f'`{ev[a].get("train_gpu_ref", "-")}` (**轨迹缺失或不完整**, 检出异常={tr_ecc_n})'
        ev_str = f'`{ev[a].get("gpu_ref", "-")}` (完整/异常={ev_ecc_n})' if ev_ok else f'`{ev[a].get("gpu_ref", "-")}` (**轨迹缺失或不完整**, 检出异常={ev_ecc_n})'
        md.append(
            f'| {ARM_ZH[a]} | `active={cgm.get("active")}` (fallback={cgm.get("fallback_reason")}) | '
            f'{_num(va.get("speedup_x"), 2)}x | {_num(max_wd, 6)} | {_num(_g(ev[a], "meta", "train_wall_sec"), 1)} | '
            f'{tr_str} | {ev_str} |'
        )

    new_done = [a for a in new_arm_list if a in ev]
    ref_arm_list = ('t3_base_combo_wide5x_20k', 't3_actor_substep_abd_20k', 't4_hist6_actor_abd_20k', 't7_pwsb_dp8_abd_20k')
    ref_s65n_done = [a for a in ref_arm_list if ref_src.get(a) == 'stage65n_extended_ref']
    ref_legacy_fb = [a for a in ref_arm_list if ref_src.get(a) == 'stage65m_legacy_fallback']
    for a in ref_arm_list:
        if a in ref_s65n_done:
            r_ok, r_un, r_g8 = _ecc_trace_summary_s65n(ev[a].get('ecc_trace'), expected_final_uuid=ev[a].get('gpu_ref'), require_all_closed=True, require_final_uuid=True)
            if r_ok:
                n_valid_tr += 1
            else:
                n_missing_tr += 1
            tot_ecc_err += r_un
            tot_gpu8 += r_g8
        else:
            n_missing_tr += 1
    _ecc_s1_note = (
        f'全部 `{n_valid_tr}` 条预期轨迹均完整合规，GPU 8 使用 `{tot_gpu8}` 次，活动未纠正 ECC 报错 `{tot_ecc_err}` 次。'
        if n_missing_tr == 0 else
        f'完整合规轨迹 `{n_valid_tr}` 条，**缺失或不完整预期轨迹 `{n_missing_tr}` 条（对缺失轨迹不做零错误宣称）**；已观测轨迹检出 GPU 8 使用 `{tot_gpu8}` 次、活动未纠正 ECC 报错 `{tot_ecc_err}` 次。'
    )
    md += [
        '',
        '## 6. 阶段一结论与风险边界说明（按实际落盘产物动态核验）',
        '',
        f'- **实际纳入本报告的新训练预测/溯因臂**：`{len(new_done)}/4` 项（`{", ".join(new_done) if new_done else "无"}`）。',
        f'- **Stage 65n 扩展参照评测完成数**：`{len(ref_s65n_done)}/4` 项（`{", ".join(ref_s65n_done) if ref_s65n_done else "无"}`）；历史 Stage 65m 只读回退参照 `{len(ref_legacy_fb)}/4` 项（`{", ".join(ref_legacy_fb) if ref_legacy_fb else "无"}`，不计入本轮扩展评测完成数）。',
        f'- **硬件 ECC 实测汇总**：{_ecc_s1_note}',
        '- **单种子声明**：本阶段全部实验基于单种子 `seed = 6501`，仅报告本次实测结果；控制部分（实验 3 与实验 4）将在阶段二与最终报告中独立汇总。',
    ]

    out_p = REP_S65N / 'stage65n_stage1_pred_abduct_zh.md'
    out_p.write_text('\n'.join(md) + '\n', encoding='utf-8')
    return out_p, input_shas


# =============================================================================
# Stage 2 Figures & Chinese Report (Item 3: Hist6 P1 / P2 / P3-20k)
# =============================================================================

def _plot_fig5_p1_p2(p1_new: dict, p1_old: Optional[dict], p2_new: dict, p2_old: Optional[dict]) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(OFFICIAL_DOMAINS_S54) + 1)
    xlabels = [DOM_ZH[d] for d in OFFICIAL_DOMAINS_S54] + ['8域均值']
    w = 0.35

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 9.2))
    # (a) P1 Early
    v_n = [p1_new['per_domain'][d]['early_stop_subgoal_success'] * 100.0 for d in OFFICIAL_DOMAINS_S54] + [p1_new['summary']['early_stop_subgoal_success'] * 100.0]
    b1 = axes[0, 0].bar(x + w / 2, v_n, w, label='t4_hist6 (6步历史, 20k)', color='#1D3557')
    if p1_old:
        v_o = [p1_old['per_domain'][d]['early_stop_subgoal_success'] * 100.0 for d in OFFICIAL_DOMAINS_S54] + [p1_old['summary']['early_stop_subgoal_success'] * 100.0]
        axes[0, 0].bar(x - w / 2, v_o, w, label='b1_canon (历史基线, 5k)', color='#A8DADC')
    _bar_annotate(axes[0, 0], b1, '{:.0f}', dy=1.0, fontsize=7.5)
    axes[0, 0].set_title('(a) P1 提前停止子目标成功率 Early (%)', fontsize=11, fontweight='bold')
    axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels(xlabels, rotation=22, ha='right', fontsize=8.5)
    axes[0, 0].set_ylim(0, 112); axes[0, 0].grid(axis='y', alpha=0.25); axes[0, 0].legend(fontsize=8.5)

    # (b) P1 Strict
    v_n2 = [p1_new['per_domain'][d]['strict_final_subgoal_success'] * 100.0 for d in OFFICIAL_DOMAINS_S54] + [p1_new['summary']['strict_final_subgoal_success'] * 100.0]
    b2 = axes[0, 1].bar(x + w / 2, v_n2, w, label='t4_hist6 (6步历史, 20k)', color='#457B9D')
    if p1_old:
        v_o2 = [p1_old['per_domain'][d]['strict_final_subgoal_success'] * 100.0 for d in OFFICIAL_DOMAINS_S54] + [p1_old['summary']['strict_final_subgoal_success'] * 100.0]
        axes[0, 1].bar(x - w / 2, v_o2, w, label='b1_canon (历史基线, 5k)', color='#CBD5E1')
    _bar_annotate(axes[0, 1], b2, '{:.0f}', dy=1.0, fontsize=7.5)
    axes[0, 1].set_title('(b) P1 严格终止子目标成功率 Strict (%)', fontsize=11, fontweight='bold')
    axes[0, 1].set_xticks(x); axes[0, 1].set_xticklabels(xlabels, rotation=22, ha='right', fontsize=8.5)
    axes[0, 1].set_ylim(0, 112); axes[0, 1].grid(axis='y', alpha=0.25); axes[0, 1].legend(fontsize=8.5)

    # (c) P2 1S-NT
    v_p2n = [p2_new['per_domain'][d]['oneshot_nontrivial']['complete_only'] * 100.0 for d in OFFICIAL_DOMAINS_S54] + [p2_new['summary']['oneshot_nontrivial_complete'] * 100.0]
    b3 = axes[1, 0].bar(x + w / 2, v_p2n, w, label='t4_hist6 (6步历史, 20k)', color='#2A9D8F')
    if p2_old:
        v_p2o = [p2_old['per_domain'][d]['oneshot_nontrivial']['complete_only'] * 100.0 for d in OFFICIAL_DOMAINS_S54] + [p2_old['summary']['oneshot_nontrivial_complete'] * 100.0]
        axes[1, 0].bar(x - w / 2, v_p2o, w, label='b1_canon (历史基线, 5k)', color='#B7E4C7')
    _bar_annotate(axes[1, 0], b3, '{:.0f}', dy=1.0, fontsize=7.5)
    axes[1, 0].set_title('(c) P2 反事实单次非平凡成功率 1S-NT (%)', fontsize=11, fontweight='bold')
    axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(xlabels, rotation=22, ha='right', fontsize=8.5)
    axes[1, 0].set_ylim(0, 112); axes[1, 0].grid(axis='y', alpha=0.25); axes[1, 0].legend(fontsize=8.5)

    # (d) P2 T16 & T17
    v_t16n = [p2_new['per_domain'][d]['t16_any3_all'] * 100.0 for d in OFFICIAL_DOMAINS_S54] + [p2_new['summary']['t16_any3_all'] * 100.0]
    v_t17n = [p2_new['per_domain'][d]['t17']['complete_only'] * 100.0 for d in OFFICIAL_DOMAINS_S54] + [p2_new['summary']['t17_complete'] * 100.0]
    b4 = axes[1, 1].bar(x - w / 2, v_t16n, w, label='t4_hist6 T16 (F1\' 三次重试)', color='#E76F51')
    b5 = axes[1, 1].bar(x + w / 2, v_t17n, w, label='t4_hist6 T17 (三步连续)', color='#F4A261')
    _bar_annotate(axes[1, 1], b4, '{:.0f}', dy=1.0, fontsize=7.5)
    axes[1, 1].set_title('(d) P2 溯因重试 T16 与三步连续控制 T17 (%)', fontsize=11, fontweight='bold')
    axes[1, 1].set_xticks(x); axes[1, 1].set_xticklabels(xlabels, rotation=22, ha='right', fontsize=8.5)
    axes[1, 1].set_ylim(0, 112); axes[1, 1].grid(axis='y', alpha=0.25); axes[1, 1].legend(fontsize=8.5)

    fig.suptitle('实验 3：基于 6 步真实因果历史模型（t4_hist6）的全局 P1 / P2 控制评测（seed=6501）', fontsize=13.5, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = FIG_DIR / 'fig5_item3_p1_p2_hist6_zh.png'
    fig.savefig(p, bbox_inches='tight')
    plt.close(fig)
    return f'figures/{p.name}'


def _plot_fig6_p3_item3(p3_new: dict, p3_old: Optional[dict]) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(OFFICIAL_DOMAINS_S54) + 1)
    xlabels = [DOM_ZH[d] for d in OFFICIAL_DOMAINS_S54] + ['8域均值']
    w = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
    specs = [
        ('official_substep_any_success_rate', '(a) 任意子步成功率 Any (%)', 100.0, '#1D3557', '#A8DADC'),
        ('official_final_success_rate', '(b) 官方终止成功率 Final (%)', 100.0, '#E63946', '#F4A261'),
        ('official_native_primary_score', '(c) 官方原生主指标 Native (%)', 100.0, '#2A9D8F', '#B7E4C7'),
    ]
    for ai, (k, title, scale, c_new, c_old) in enumerate(specs):
        vn = [p3_new['per_domain'][d][k] * scale for d in OFFICIAL_DOMAINS_S54] + [p3_new['summary'][k] * scale]
        bn = axes[ai].bar(x + w / 2, vn, w, label='t4_hist6 (6步, 去E4+6B+默认L, 20k)', color=c_new)
        if p3_old:
            vo = [p3_old['per_domain'][d][k] * scale for d in OFFICIAL_DOMAINS_S54] + [p3_old['summary'][k] * scale]
            axes[ai].bar(x - w / 2, vo, w, label='b1_canon (历史基线, 去E4+6B+默认L, 20k)', color=c_old)
        _bar_annotate(axes[ai], bn, '{:.1f}', dy=1.0, fontsize=7.5)
        axes[ai].set_title(title, fontsize=11, fontweight='bold')
        axes[ai].set_xticks(x); axes[ai].set_xticklabels(xlabels, rotation=24, ha='right', fontsize=8.5)
        axes[ai].set_ylim(0, 114); axes[ai].grid(axis='y', alpha=0.25); axes[ai].legend(fontsize=8)

    fig.suptitle('实验 3：基于 6 步真实因果历史模型（t4_hist6）的全局 P3 控制评测（20k 原生步/域，n_eval=32）', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = FIG_DIR / 'fig6_item3_p3_20k_hist6_zh.png'
    fig.savefig(p, bbox_inches='tight')
    plt.close(fig)
    return f'figures/{p.name}'


def build_stage2_report(seed: int = 6501) -> Tuple[Path, Dict[str, str]]:
    REP_S65N.mkdir(parents=True, exist_ok=True)
    p1_p = RES_S65N / f'ctrl_p1_hist6_gmmv2_ep50_d8_s{seed}.json'
    p2_p = RES_S65N / f'ctrl_p2_hist6_gmmv2_ev48_d8_s{seed}.json'
    p3_p = RES_S65N / f'ctrl_p3_hist6_noE4_6B_Ldef_on20k_n32_d8_s{seed}.json'
    p1_new = _load_json(p1_p)
    p2_new = _load_json(p2_p)
    p3_new = _load_json(p3_p)
    assert p1_new and p2_new and p3_new, 'Missing Stage 2 control merged JSONs!'
    input_shas: Dict[str, str] = {}
    for pp in (p1_p, p2_p, p3_p, RES_S65N / 'verify_ctrl_s65n.json', RES_S65N / 'verify_queue_s65n.json', CODEX_DIR_S65N / 'codex_gates_s65n.json'):
        if pp.exists():
            _copy_src_json(pp)
            input_shas[str(pp.relative_to(ROOT))] = _sha256_file(pp)

    p1_old = _load_json(ROOT / 'results/stage65i_audit_ctrl/p1_clean_b1_canon_full_gmm_cem_ep50_d8_s6501.json')
    p2_old = _load_json(ROOT / 'results/stage65i_audit_ctrl/p2_clean_b1_canon_full_gmm_cem_ev48_d8_s6501.json')
    p3_old = _load_json(ROOT / 'results/stage65m_seven/task6_p3_t6_all8_gmmv2_any_Ldef_b1_canon_n32_d8_s6501.json')
    ver_c = _load_json(RES_S65N / 'verify_ctrl_s65n.json') or {}
    gates = _load_json(CODEX_DIR_S65N / 'codex_gates_s65n.json') or {}
    g_ctrl = gates.get('R_CTRL', {})

    f5 = _plot_fig5_p1_p2(p1_new, p1_old, p2_new, p2_old)
    f6 = _plot_fig6_p3_item3(p3_new, p3_old)
    prov = p3_new.get('ckpt_provenance', {})
    now_str = time.strftime('%Y-%m-%d %H:%M:%S +08')

    md = [
        '# Stage 65n 阶段二中文报告：基于 6 步真实因果历史模型的全局 P1 / P2 / P3 控制重测（实验 3）',
        '',
        f'> **生成时间**：`{now_str}` | **随机种子**：单种子 `seed = {seed}`',
        f'> **实现审查门禁（`R_CTRL`）**：监督模型 `{g_ctrl.get("actual_model", "-")}`（推理档 `{g_ctrl.get("actual_effort", "-")}`），审查结论 **{g_ctrl.get("verdict", "PENDING")}**；全程未调用 Claude。',
        '',
        '## 1. 世界模型检查点实际加载校验与 E4 移除口径披露',
        '',
        f'- **实际加载检查点**：`{prov.get("path", str(T4_HIST6_CKPT_S65M))}`（严禁回退至旧 5k `b1_canon`！）',
        f'- **文件 SHA-256**：`{prov.get("file_sha256", "-")}`',
        f'- **权重 `state_dict` SHA-256**：`{prov.get("state_dict_sha256", "-")}`',
        f'- **训练步数 / 最佳检查点**：`steps = {prov.get("steps")}`，`best_step = {prov.get("best_step")}`（`{prov.get("best_src")}`），`hist_steps = {prov.get("hist_steps")}`，参数量 `{prov.get("n_params")}`。',
        '- **真实 6 步滚动历史缓冲**：闭环控制期间采用 `RollingHist6BufferS65N` 维护最多 6 个真实连续宏块转移（7 帧）与精确 `hist_valid` 掩码，起始不可用槽位严格置零，**零重复凑帧**。',
        '- **被移除项 `E4` 的唯一精确定义（经代码与 Stage 65i 消融核实）**：`E4` 是固定未校准预测增益安全过滤阈值 $\\kappa_{\\mathrm{gate}} > 0$（Stage 65i P3 曾设 $\\kappa_{\\mathrm{gate}}=0.05$ 导致 73.59% 锚点锁死与 Final 骤降 18.75 pp）。本次全部 P3 实验严格强制 $\\kappa_{\\mathrm{gate}} = 0.0$，同时完整保留 `GMM-CEM v2`（$K=3$）、`E2` 对称锚点（$J = S - R$）、`E3` 动作正则（$\\lambda_{\\mathrm{reg}}=0.02$）、`6B` 双缓冲去稀释（在线比例 `0.85`，离线预填 `1024` 根）与**默认 `L`**（`use_hold_tail=True`，严格满足 $H_{\\mathrm{eff}} + L_{\\mathrm{eff}} \\le 5$，绝不静默改为 `L=0`）。',
        '- **训练域隔离说明**：P3 终端价值网络与先验蒸馏策略仍**每域独立训练**，不宣称 8 域联合控制器训练。',
        '',
        '## 2. 全局 P1 与 P2 性能汇总（`t4_hist6` vs `b1_canon` 历史基线）',
        '',
        '| 协议 | 指标 | `b1_canon` (5k 历史基线) | `t4_hist6` (6步 20k 本次实测) | 差值 ($\\Delta$) |',
        '|---|---|---:|---:|---:|',
        f'| **P1** (`ep=50`) | 提前停止子目标成功率 `Early` | {_pct(_g(p1_old, "summary", "early_stop_subgoal_success"))} | {_pct(_g(p1_new, "summary", "early_stop_subgoal_success"))} | {_pct((_g(p1_new, "summary", "early_stop_subgoal_success") or 0) - (_g(p1_old, "summary", "early_stop_subgoal_success") or 0), signed=True)} |',
        f'| **P1** (`ep=50`) | 严格终止子目标成功率 `Strict` | {_pct(_g(p1_old, "summary", "strict_final_subgoal_success"))} | {_pct(_g(p1_new, "summary", "strict_final_subgoal_success"))} | {_pct((_g(p1_new, "summary", "strict_final_subgoal_success") or 0) - (_g(p1_old, "summary", "strict_final_subgoal_success") or 0), signed=True)} |',
        f'| **P1** (`ep=50`) | 最终距离缩减 `FinalDistRed` | {_num(_g(p1_old, "summary", "final_dist_reduction_pct"), 2)}% | {_num(_g(p1_new, "summary", "final_dist_reduction_pct"), 2)}% | {_num((_g(p1_new, "summary", "final_dist_reduction_pct") or 0) - (_g(p1_old, "summary", "final_dist_reduction_pct") or 0), 2, signed=True)} pp |',
        f'| **P2** (`ev=48`) | 单次反事实成功率 `1S` | {_pct(_g(p2_old, "summary", "oneshot_complete"))} | {_pct(_g(p2_new, "summary", "oneshot_complete"))} | {_pct((_g(p2_new, "summary", "oneshot_complete") or 0) - (_g(p2_old, "summary", "oneshot_complete") or 0), signed=True)} |',
        f'| **P2** (`ev=48`) | 非平凡单次成功率 `1S-NT` | {_pct(_g(p2_old, "summary", "oneshot_nontrivial_complete"))} | {_pct(_g(p2_new, "summary", "oneshot_nontrivial_complete"))} | {_pct((_g(p2_new, "summary", "oneshot_nontrivial_complete") or 0) - (_g(p2_old, "summary", "oneshot_nontrivial_complete") or 0), signed=True)} |',
        f"| **P2** (`ev=48`) | 三次溯因重试 `T16` (`F1'`) | {_pct(_g(p2_old, 'summary', 't16_any3_all'))} | {_pct(_g(p2_new, 'summary', 't16_any3_all'))} | {_pct((_g(p2_new, 'summary', 't16_any3_all') or 0) - (_g(p2_old, 'summary', 't16_any3_all') or 0), signed=True)} |",
        f'| **P2** (`ev=48`) | 三步连续控制 `T17` | {_pct(_g(p2_old, "summary", "t17_complete"))} | {_pct(_g(p2_new, "summary", "t17_complete"))} | {_pct((_g(p2_new, "summary", "t17_complete") or 0) - (_g(p2_old, "summary", "t17_complete") or 0), signed=True)} |',
        '',
        f'![P1与P2逐域对比]({f5})',
        '',
        '*图 5：基于 6 步真实因果历史模型（`t4_hist6`）与旧 `b1_canon` 在全局 P1（50 回合/域）与 P2（48 事件/域）上的 8 域逐域与均值对比。*',
        '',
        '## 3. 全局 P3（20k 原生步/域，GMM v2 去 E4 + 6B 双缓冲 + 默认 L）全量指标',
        '',
        '| 领域 | `b1_canon` Any / Final / Native / Return | `t4_hist6` Any | `t4_hist6` 官方 Final | `t4_hist6` Native | `t4_hist6` Return | 实际 `L` | 滚动历史均步 | 更新次数 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for dom in OFFICIAL_DOMAINS_S54:
        rn = p3_new['per_domain'][dom]
        ro = _g(p3_old, 'per_domain', dom, default={}) or {}
        old_s = f'{_pct(ro.get("official_substep_any_success_rate"), 1)} / {_pct(ro.get("official_final_success_rate"), 1)} / {_pct(ro.get("official_native_primary_score"), 1)} / {_num(ro.get("official_return_mean"), 2, signed=True)}' if ro else '—'
        md.append(
            f'| {DOM_ZH[dom]} (`{dom}`) | {old_s} | {_pct(rn.get("official_substep_any_success_rate"))} | '
            f'{_pct(rn.get("official_final_success_rate"))} | {_pct(rn.get("official_native_primary_score"))} | '
            f'{_num(rn.get("official_return_mean"), 2, signed=True)} | {rn.get("tail_blocks", "-")} | '
            f'{_num(_g(rn, "hist6_telemetry", "mean_valid_trans"), 2)} | {rn.get("online_updates", "-")} |'
        )
    sn = p3_new['summary']
    so = _g(p3_old, 'summary', default={}) or {}
    old_m = f'{_pct(so.get("official_substep_any_success_rate"), 2)} / {_pct(so.get("official_final_success_rate"), 2)} / {_pct(so.get("official_native_primary_score"), 2)} / {_num(so.get("official_return_mean"), 2, signed=True)}' if so else '—'
    md.append(
        f'| **8 域宏平均** | **{old_m}** | **{_pct(sn.get("official_substep_any_success_rate"))}** | '
        f'**{_pct(sn.get("official_final_success_rate"))}** | **{_pct(sn.get("official_native_primary_score"))}** | '
        f'**{_num(sn.get("official_return_mean"), 2, signed=True)}** | 默认 `L` | — | `4,000`/域 |'
    )

    cg_t = ver_c.get('cudagraph_timing', {})
    md += [
        '',
        f'![P3 20k逐域对比]({f6})',
        '',
        '*图 6：基于 `t4_hist6`（6 步真实历史）与 `b1_canon` 在全局 P3（20k 原生步/域，GMM v2 去 E4 + 6B 双缓冲 + 默认 L，`n_eval=32`）上的 `Any / Final / Native` 逐域对比。*',
        '',
        '## 4. 控制侧 CUDA Graph 加速实测与优雅回退校验',
        '',
        f'- `P=128, H=4`（P3 默认规划规模）：Eager `{_num(_g(cg_t, "P128_H4", "eager_ms"), 2)} ms` $\\to$ CUDA Graph `{_num(_g(cg_t, "P128_H4", "cg_ms"), 2)} ms`（加速比 **{_num(_g(cg_t, "P128_H4", "speedup_x"), 2)}×**）。',
        f'- `P=300, H=5`（P1 / 实验 4a 规划规模）：Eager `{_num(_g(cg_t, "P300_H5", "eager_ms"), 2)} ms` $\\to$ CUDA Graph `{_num(_g(cg_t, "P300_H5", "cg_ms"), 2)} ms`（加速比 **{_num(_g(cg_t, "P300_H5", "speedup_x"), 2)}×**）。',
        f'- P3 运行期 CUDA Graph 统计：捕获图数 `{_g(p3_new, "cudagraph_rollout_stats", "n_graphs_captured")}`，实际图回放次数 `{_g(p3_new, "cudagraph_rollout_stats", "n_cg_replay_calls")}`，回退 Eager 次数 `{_g(p3_new, "cudagraph_rollout_stats", "n_eager_fallback_calls")}`。',
    ]

    out_p = REP_S65N / 'stage65n_stage2_ctrl_item3_zh.md'
    out_p.write_text('\n'.join(md) + '\n', encoding='utf-8')
    return out_p, input_shas


# =============================================================================
# Final Report (All Items 1-4 + Item 4a & 4b + Final answer.md)
# =============================================================================

def _plot_fig7_item4(p3_20k: dict, p3_p1bud: dict, p3_50k: dict, p3_b1: Optional[dict]) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(OFFICIAL_DOMAINS_S54) + 1)
    xlabels = [DOM_ZH[d] for d in OFFICIAL_DOMAINS_S54] + ['8域均值']
    arms = [
        ('b1_canon (20k 默认)', p3_b1, '#CBD5E1'),
        ('3: t4_hist6 (20k 默认)', p3_20k, '#457B9D'),
        ('4a: t4_hist6 (20k P1规划预算)', p3_p1bud, '#E07A5F'),
        ('4b: t4_hist6 (50k 原生步)', p3_50k, '#2A9D8F'),
    ]
    arms = [a for a in arms if a[1] is not None]
    w = 0.80 / len(arms)

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 9.6))
    panels = [
        ('official_substep_any_success_rate', '(a) 任意子步成功率 Any (%)', 100.0, (0, 114)),
        ('official_final_success_rate', '(b) 官方终止成功率 Final (%)', 100.0, (0, 114)),
        ('official_native_primary_score', '(c) 官方原生主指标 Native (%)', 100.0, (0, 114)),
        ('official_return_mean', '(d) 官方平均回报 Return', 1.0, None),
    ]
    for pi, (k, title, scale, ylim) in enumerate(panels):
        ax = axes[pi // 2, pi % 2]
        for ai, (lbl, d_arm, col) in enumerate(arms):
            vals = [d_arm['per_domain'][d][k] * scale for d in OFFICIAL_DOMAINS_S54] + [d_arm['summary'][k] * scale]
            off = (ai - (len(arms) - 1) / 2.0) * w
            bars = ax.bar(x + off, vals, w, label=lbl, color=col)
            if ai >= len(arms) - 2:
                _bar_annotate(ax, bars, '{:.1f}', dy=(0.9 if scale == 100.0 else 0.15), fontsize=7)
        ax.set_title(title, fontsize=11.5, fontweight='bold')
        ax.set_xticks(x); ax.set_xticklabels(xlabels, rotation=22, ha='right', fontsize=8.5)
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(axis='y', alpha=0.25)
        ax.legend(fontsize=8.5)

    fig.suptitle('实验 4：P3 规划预算对齐 P1（4a）与 50k 原生交互步扩展（4b）全 8 域对比（去 E4 + 6B 双缓冲 + 默认 L）', fontsize=13.5, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = FIG_DIR / 'fig7_item4_p3_scaling_zh.png'
    fig.savefig(p, bbox_inches='tight')
    plt.close(fig)
    return f'figures/{p.name}'


def build_final_report(seed: int = 6501) -> Tuple[Path, Dict[str, str]]:
    """Build final comprehensive report WITHOUT overwriting existing Stage 1 or Stage 2 report files (preserving their push receipts!)."""
    REP_S65N.mkdir(parents=True, exist_ok=True)
    s1_p = REP_S65N / 'stage65n_stage1_pred_abduct_zh.md'
    s2_p = REP_S65N / 'stage65n_stage2_ctrl_item3_zh.md'
    if not s1_p.exists():
        build_stage1_report(seed=seed)
    if not s2_p.exists():
        build_stage2_report(seed=seed)

    ev, ref_src, input_shas = _load_eval_map(seed=seed)
    p1_p = RES_S65N / f'ctrl_p1_hist6_gmmv2_ep50_d8_s{seed}.json'
    p2_p = RES_S65N / f'ctrl_p2_hist6_gmmv2_ev48_d8_s{seed}.json'
    p3_20k_p = RES_S65N / f'ctrl_p3_hist6_noE4_6B_Ldef_on20k_n32_d8_s{seed}.json'
    p3_4a_p = RES_S65N / f'ctrl_p3_hist6_p1budget_noE4_6B_Ldef_on20k_n32_d8_s{seed}.json'
    p3_4b_p = RES_S65N / f'ctrl_p3_hist6_noE4_6B_Ldef_on50k_n32_d8_s{seed}.json'
    p3_20k = _load_json(p3_20k_p)
    p3_4a = _load_json(p3_4a_p)
    p3_4b = _load_json(p3_4b_p)
    assert p3_20k and p3_4a and p3_4b, 'Missing Item 4 merged JSONs!'
    archived_src = []
    for pp in (
        p1_p, p2_p, p3_20k_p, p3_4a_p, p3_4b_p,
        RES_S65N / 'verify_models_s65n.json',
        RES_S65N / 'verify_ctrl_s65n.json',
        RES_S65N / 'verify_queue_s65n.json',
        CODEX_DIR_S65N / 'codex_gates_s65n.json',
    ):
        if pp.exists():
            dst_rel = _copy_src_json(pp)
            if dst_rel:
                archived_src.append(dst_rel)
            input_shas[str(pp.relative_to(ROOT))] = _sha256_file(pp)
    for stg_p in (s1_p, s2_p):
        if stg_p.exists():
            input_shas[str(stg_p.relative_to(ROOT))] = _sha256_file(stg_p)

    p3_b1 = _load_json(ROOT / 'results/stage65m_seven/task6_p3_t6_all8_gmmv2_any_Ldef_b1_canon_n32_d8_s6501.json')
    p1_new = _load_json(p1_p)
    p2_new = _load_json(p2_p)
    gates = _load_json(CODEX_DIR_S65N / 'codex_gates_s65n.json') or {}
    g_pred = gates.get('R_PRED', {})
    g_ctrl = gates.get('R_CTRL', {})

    f7 = _plot_fig7_item4(p3_20k, p3_4a, p3_4b, p3_b1)
    now_str = time.strftime('%Y-%m-%d %H:%M:%S +08')

    md = [
        '# Stage 65n 最终综合中文报告：6 步历史结构消融、宽物理 5× PWSB 组合与 P1/P2/P3 控制预算/步数扩展全评测',
        '',
        f'> **生成时间**：`{now_str}` | **随机种子**：单种子 `seed = {seed}`（仅按本次单种子实测陈述）',
        '> **分阶段配套报告**：[阶段一（实验 1 & 2 预测/溯因）](stage65n_stage1_pred_abduct_zh.md) | [阶段二（实验 3 控制 P1/P2/P3-20k）](stage65n_stage2_ctrl_item3_zh.md)',
        f'> **监督与执行模型**：AGY `gemini-4-neon-xhigh`；服务器 Codex 审查实测记录 `R_PRED`: `{g_pred.get("actual_model", "-")}`/`{g_pred.get("actual_effort", "-")}` -> **{g_pred.get("verdict", "PENDING")}**，`R_CTRL`: `{g_ctrl.get("actual_model", "-")}`/`{g_ctrl.get("actual_effort", "-")}` -> **{g_ctrl.get("verdict", "PENDING")}**；全程零 Claude 调用。',
        '',
        '## 1. 实验 4a 预算分解披露（可比规划量 vs 结构不可等同量）',
        '',
        '实验 4a 旨在将 P3 的规划搜索预算对齐至 P1，同时保持与实验 4b（50k 原生交互步）严格分离，避免混用规划器调用数与原生环境交互步数：',
        '',
        '| 维度类别 | 具体量 | P1 既定设置 | P3 默认（实验 3） | 实验 4a（P1 规划预算对齐） | 实验 4b（50k 原生步扩展） | 可比性说明 |',
        '|---|---|---|---|---|---|---|',
        '| **对齐的可比规划量** | 每决策候选数 $P$ | `300` | `128` | **`300`** | `128` | 严格 1:1 对齐 P1 |',
        '| **对齐的可比规划量** | 精英数 $E$ | `30` | `16` | **`30`** | `16` | 严格 1:1 对齐 P1 |',
        '| **对齐的可比规划量** | 优化迭代数 $I$ | `6`（PushT `8`） | `4` | **`6`（PushT `8`）** | `4` | 严格 1:1 对齐 P1 |',
        '| **对齐的可比规划量** | 单步规划 rollout 数 $P\\times I$ | `1,800`（PushT `2,400`） | `512` | **`1,800`（PushT `2,400`）** | `512` | 3.52×（PushT 4.69×）规划预算 |',
        '| **对齐的可比规划量** | 执行块长 | `1` 宏块 = `5` 原生子步 | `1` 宏块 = `5` 原生子步 | `1` 宏块 = `5` 原生子步 | `1` 宏块 = `5` 原生子步 | 完全一致 |',
        '| **结构不可等同量** | 任务形态与回合长度 | 10 宏块（50 步）子目标 | 官方全回合（50–500 步） | 官方全回合（50–500 步） | 官方全回合（50–500 步） | P1/P3 协议本身不同，不可强行等同 |',
        '| **结构不可等同量** | 在线原生环境步 / 更新次数 | `0` 步 / `0` 次更新 | `20,000` 步/域 / `4,000` 更新/域 | **`20,000` 步/域 / `4,000` 更新/域** | **`50,000` 步/域 / `10,000` 更新/域** | 4a 固定 20k 步与 4b 50k 步严格解耦 |',
        '| **结构不可等同量** | 评估回合与保持尾 $L$ | 50 回合，子目标视界 | 32 回合，默认 `L` ($H+L\\le 5$) | 32 回合，默认 `L` ($H+L\\le 5$) | 32 回合，默认 `L` ($H+L\\le 5$) | 默认 `L` 严禁静默改 `L=0` |',
        '| **结构不可等同量** | 先验候选注入 | 无先验 (`0`) | 弱先验 `16/128` (12.5%) | 弱先验 `16/300` (5.3%) | 弱先验 `16/128` (12.5%) | 保留 GMM-CEM v2 既有设定 |',
        '',
        '## 2. 实验 3 / 4a / 4b 全部 P3 臂 8 域宏平均对比（完整报告 Any / 官方 Final / Native / Return）',
        '',
        '| 控制臂 | 世界模型 | 规划预算 ($P\\times I$) | 原生环境步/域 | 策略/价值更新次数/域 | Any | 官方 Final | Native | Return | 平均单步规划耗时 (ms) |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    rows_p3 = [
        ('历史基线 (Stage 65m T6)', '`b1_canon` (5k)', '`128×4 = 512`', '20,000', '4,000', p3_b1),
        ('实验 3（6步默认基准）', '`t4_hist6` (20k)', '`128×4 = 512`', '20,000', '4,000', p3_20k),
        ('实验 4a（P3 对齐 P1 规划预算）', '`t4_hist6` (20k)', '`300×6` (PushT `300×8`)', '20,000', '4,000', p3_4a),
        ('实验 4b（50k 原生交互步扩展）', '`t4_hist6` (20k)', '`128×4 = 512`', '50,000', '10,000', p3_4b),
    ]
    for lbl, wm, bud, steps_s, upd_s, d in rows_p3:
        if d is None:
            continue
        s = d['summary']
        md.append(
            f'| {lbl} | {wm} | {bud} | {steps_s} | {upd_s} | '
            f'**{_pct(s.get("official_substep_any_success_rate"))}** | **{_pct(s.get("official_final_success_rate"))}** | '
            f'**{_pct(s.get("official_native_primary_score"))}** | **{_num(s.get("official_return_mean"), 2, signed=True)}** | '
            f'{_num(s.get("plan_ms_per_block"), 1)} |'
        )

    md += [
        '',
        f'![实验4 P3规划预算与50k步扩展对比]({f7})',
        '',
        '*图 7：实验 3（`t4_hist6` 20k 默认）、实验 4a（P3 规划预算对齐 P1，20k 原生步）、实验 4b（50k 原生步/域，10k 更新/域）与 `b1_canon` 20k 基线在 8 域上的 `Any / Final / Native / Return` 全量对比。*',
        '',
        '### 2.1 实验 4a 与实验 4b 逐域全量指标明细',
        '',
        '| 领域 | 实验 3 (20k) Any / Final / Native / Ret | 实验 4a (P1预算, 20k) Any / Final / Native / Ret | 实验 4b (50k步) Any / Final / Native / Ret | 4a vs 3 Final $\\Delta$ | 4b vs 3 Final $\\Delta$ |',
        '|---|---|---|---|---:|---:|',
    ]
    for dom in OFFICIAL_DOMAINS_S54:
        r3 = p3_20k['per_domain'][dom]
        r4a = p3_4a['per_domain'][dom]
        r4b = p3_4b['per_domain'][dom]
        def _fmt4(r):
            return f'{_pct(r["official_substep_any_success_rate"], 1)} / {_pct(r["official_final_success_rate"], 1)} / {_pct(r["official_native_primary_score"], 1)} / {_num(r["official_return_mean"], 2, signed=True)}'
        d4a = r4a['official_final_success_rate'] - r3['official_final_success_rate']
        d4b = r4b['official_final_success_rate'] - r3['official_final_success_rate']
        md.append(f'| {DOM_ZH[dom]} (`{dom}`) | {_fmt4(r3)} | {_fmt4(r4a)} | {_fmt4(r4b)} | {_pct(d4a, 2, signed=True)} | {_pct(d4b, 2, signed=True)} |')

    all_ctrl_objs = [x for x in (p1_new, p2_new, p3_20k, p3_4a, p3_4b) if x is not None]
    e1_done = [a for a in ('s65n_e1a_hist6_kin2passive_20k', 's65n_e1b_hist6_zkin8_20k') if a in ev]
    e2_done = [a for a in ('s65n_e2a_hist6_pwsb_base_20k', 's65n_e2b_actor_substep_hist6_pwsb_20k') if a in ev]
    ref_s65n_done = [a for a in ('t3_base_combo_wide5x_20k', 't3_actor_substep_abd_20k', 't4_hist6_actor_abd_20k', 't7_pwsb_dp8_abd_20k') if ref_src.get(a) == 'stage65n_extended_ref']
    all_pred_new = [ev[a] for a in (e1_done + e2_done)]
    md += [
        '',
        '## 3. 全批次核心总览（实验 1 + 实验 2 + 实验 3 + 实验 4，按实际落盘动态汇总）',
        '',
        f'1. **实验 1（6 步真实因果历史结构消融）**：已落盘 `{len(e1_done)}/2` 项（`{", ".join(e1_done) if e1_done else "无"}`），详见 [阶段一报告](stage65n_stage1_pred_abduct_zh.md)。',
        f'2. **实验 2（宽物理 5× 327,680 根 PWSB 组合）**：已落盘新训练 `{len(e2_done)}/2` 项（`{", ".join(e2_done) if e2_done else "无"}`）及 Stage 65n 扩展参照 `{len(ref_s65n_done)}/4` 项。',
        f'3. **实验 3（`t4_hist6` 6 步真实历史重测 P1/P2/P3）**：P1 `Early={_pct(_g(p1_new, "summary", "early_stop_subgoal_success"))} / Strict={_pct(_g(p1_new, "summary", "strict_final_subgoal_success"))}`；P2 `1S={_pct(_g(p2_new, "summary", "oneshot_complete"))} / 1S-NT={_pct(_g(p2_new, "summary", "oneshot_nontrivial_complete"))} / T16={_pct(_g(p2_new, "summary", "t16_any3_all"))} / T17={_pct(_g(p2_new, "summary", "t17_complete"))}`；P3-20k `Any={_pct(_g(p3_20k, "summary", "official_substep_any_success_rate"))} / Final={_pct(_g(p3_20k, "summary", "official_final_success_rate"))} / Native={_pct(_g(p3_20k, "summary", "official_native_primary_score"))} / Return={_num(_g(p3_20k, "summary", "official_return_mean"), 2, signed=True)}`（详见 [阶段二报告](stage65n_stage2_ctrl_item3_zh.md)）。',
        f'4. **实验 4（P3 规划预算对齐 P1 与 50k 原生步扩展）**：4a（P1 规划预算，20k 步/域）`Any={_pct(_g(p3_4a, "summary", "official_substep_any_success_rate"))} / Final={_pct(_g(p3_4a, "summary", "official_final_success_rate"))} / Native={_pct(_g(p3_4a, "summary", "official_native_primary_score"))} / Return={_num(_g(p3_4a, "summary", "official_return_mean"), 2, signed=True)}`；4b（50k 原生步/域，10,000 更新/域）`Any={_pct(_g(p3_4b, "summary", "official_substep_any_success_rate"))} / Final={_pct(_g(p3_4b, "summary", "official_final_success_rate"))} / Native={_pct(_g(p3_4b, "summary", "official_native_primary_score"))} / Return={_num(_g(p3_4b, "summary", "official_return_mean"), 2, signed=True)}`。',
    ]
    fin_valid_tr, fin_missing_tr, fin_ecc_err, gpu8_hits = 0, 0, 0, 0
    for a_n in ('s65n_e1a_hist6_kin2passive_20k', 's65n_e1b_hist6_zkin8_20k', 's65n_e2a_hist6_pwsb_base_20k', 's65n_e2b_actor_substep_hist6_pwsb_20k'):
        if a_n not in ev:
            fin_missing_tr += 2
            continue
        obj = ev[a_n]
        for tr_v, exp_u, req_cl in ((obj.get('train_ecc_trace'), obj.get('train_gpu_ref'), False), (obj.get('ecc_trace'), obj.get('gpu_ref'), True)):
            ok_b, u_n, g8_n = _ecc_trace_summary_s65n(tr_v, expected_final_uuid=exp_u, require_all_closed=req_cl, require_final_uuid=True)
            fin_valid_tr += int(ok_b); fin_missing_tr += int(not ok_b)
            fin_ecc_err += u_n; gpu8_hits += g8_n
    for a_r in ('t3_base_combo_wide5x_20k', 't3_actor_substep_abd_20k', 't4_hist6_actor_abd_20k', 't7_pwsb_dp8_abd_20k'):
        if a_r in ref_s65n_done:
            ok_b, u_n, g8_n = _ecc_trace_summary_s65n(ev[a_r].get('ecc_trace'), expected_final_uuid=ev[a_r].get('gpu_ref'), require_all_closed=True, require_final_uuid=True)
            fin_valid_tr += int(ok_b); fin_missing_tr += int(not ok_b)
            fin_ecc_err += u_n; gpu8_hits += g8_n
        else:
            fin_missing_tr += 1
    for obj in (p1_new, p2_new, p3_20k, p3_4a, p3_4b):
        if obj is None:
            fin_missing_tr += 1
            continue
        is_p3 = (_g(obj, 'protocol', 'protocol') == 'P3_online_closed_loop')
        ok_b, u_n, g8_n = _ecc_trace_summary_s65n(obj.get('ecc_trace'), expected_final_uuid=None, require_all_closed=(not is_p3), require_final_uuid=False)
        fin_valid_tr += int(ok_b); fin_missing_tr += int(not ok_b)
        fin_ecc_err += u_n; gpu8_hits += g8_n
    _fin_ecc_note = (
        f'全部 `{fin_valid_tr}` 条预期轨迹均完整合规，GPU 8 使用记录 `{gpu8_hits}` 次，活动未纠正 ECC 报错 `{fin_ecc_err}` 次。'
        if fin_missing_tr == 0 else
        f'完整合规轨迹 `{fin_valid_tr}` 条，**缺失/不完整预期轨迹 `{fin_missing_tr}` 条（对缺失轨迹不做零错误宣称）**；已观测轨迹检出 GPU 8 使用 `{gpu8_hits}` 次、活动未纠正 ECC 报错 `{fin_ecc_err}` 次。'
    )
    md += [
        '',
        '## 4. 诚实边界、复现源数据与硬件合规核验（基于实际落盘 JSON 动态统计）',
        '',
        f'- **单种子与覆盖统计**：本报告基于实际落盘的 `{len(all_pred_new)}/4` 组新预测/溯因模型、`{len(ref_s65n_done)}/4` 组 Stage 65n 扩展参照评测与 `{len(all_ctrl_objs)}/5` 组控制评测（均采用单种子 `seed = {seed}`），所有结论严格按本次实测范围陈述。',
        f'- **硬件与 ECC 实测核验**：{_fin_ecc_note}',
        f'- **已实际归档源 JSON（`reports/stage65n_hist6_pwsb_ctrl/source_json/`）**：共归档 `{len(archived_src)}` 份控制/验证/门禁文件及 `{len(ev)}` 份预测评测文件。',
    ]

    final_p = REP_S65N / 'stage65n_final_report_zh.md'
    final_text = '\n'.join(md) + '\n'
    final_p.write_text(final_text, encoding='utf-8')
    # Also write public final answer.md!
    FINAL_ANSWER_PATH_S65N.parent.mkdir(parents=True, exist_ok=True)
    FINAL_ANSWER_PATH_S65N.write_text(final_text, encoding='utf-8')
    return final_p, input_shas


# =============================================================================
# Verified Isolated Git Commit + Push (`LOCAL_HEAD == REMOTE_HEAD`)
# =============================================================================

def commit_and_push_stage_s65n(stage: str, report_path: Path, input_artifacts_sha256: Dict[str, str]) -> dict:
    """Commit ONLY `whatif/stage65n_hist6_pwsb_ctrl/` and `reports/stage65n_hist6_pwsb_ctrl/` using `git commit --only`
    (never pulling unrelated pre-staged index files!), push to origin/main, strictly verify `LOCAL_HEAD == REMOTE_HEAD`,
    and cryptographically bind the push receipt to `report_sha256` & `input_artifacts_sha256`!"""
    def _git(*args):
        return subprocess.check_output(['git', *args], cwd=str(ROOT), text=True).strip()

    target_paths = ['whatif/stage65n_hist6_pwsb_ctrl', 'reports/stage65n_hist6_pwsb_ctrl']
    subprocess.check_call(['git', 'add', '--', *target_paths], cwd=str(ROOT))
    changed_targets = _git('diff', '--cached', '--name-only', '--', *target_paths)
    committed = False
    if changed_targets:
        msg = f'Stage 65n ({stage}): add isolated code, figures, source JSONs and Chinese report'
        subprocess.check_call(['git', 'commit', '--only', '-m', msg, '--', *target_paths], cwd=str(ROOT))
        committed = True

    subprocess.check_call(['git', 'push', 'origin', 'main'], cwd=str(ROOT))
    local_head = _git('rev-parse', 'HEAD')
    remote_line = _git('ls-remote', 'origin', 'refs/heads/main')
    remote_head = remote_line.split()[0] if remote_line else ''
    assert local_head == remote_head and len(local_head) == 40, (
        f'Git remote verification failed! local={local_head} vs remote={remote_head}'
    )
    rec = dict(
        stage=stage,
        pushed_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        committed_new=committed,
        local_head=local_head,
        remote_head=remote_head,
        verified_match=True,
        report_path=str(report_path.relative_to(ROOT)),
        report_sha256=_sha256_file(report_path),
        input_artifacts_sha256=dict(sorted(input_artifacts_sha256.items())),
        staged_files=changed_targets.splitlines() if changed_targets else [],
    )
    out_j = RES_S65N / f'report_{stage}_pushed.json'
    out_j.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[PUSH-S65N {stage}] VERIFIED origin/main == {local_head}', flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['stage1', 'stage2', 'final'])
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--push', action='store_true')
    args = ap.parse_args()

    if args.stage == 'stage1':
        p, in_shas = build_stage1_report(seed=args.seed)
    elif args.stage == 'stage2':
        p, in_shas = build_stage2_report(seed=args.seed)
    else:
        p, in_shas = build_final_report(seed=args.seed)
    print(f'[REPORT-S65N {args.stage}] Wrote {p}', flush=True)

    if args.push:
        commit_and_push_stage_s65n(args.stage, p, in_shas)
    else:
        out_j = RES_S65N / f'report_{args.stage}_pushed.json'
        out_j.write_text(
            json.dumps(
                dict(
                    stage=args.stage, report_path=str(p.relative_to(ROOT)), report_sha256=_sha256_file(p),
                    input_artifacts_sha256=dict(sorted(in_shas.items())), pushed=False, verified_match=False,
                ),
                indent=2, ensure_ascii=False,
            ) + '\n',
            encoding='utf-8',
        )


if __name__ == '__main__':
    main()
