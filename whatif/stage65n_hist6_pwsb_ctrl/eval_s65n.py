"""Stage 65n Comprehensive Evaluator (`eval_s65n.py`).

Evaluates ANY Stage 65n (`WhatIfS65N`) or read-only Stage 65m (`WhatIfS65M`) checkpoint across EVERY metric:
  1. Nominal Test (`data/stage65/*_test.pt`), Wide-Physics ID (`data/stage65m/eval_splits/*_test_phys_id.pt`),
     and Wide-Physics OOD (`data/stage65m/eval_splits/*_test_phys_ood.pt`):
       - Decomposed dynamics metrics (`H1` & `H5`):
           * Passive objects: `Passive_PosEff_R2`, `Passive_PosEff_RMSE`, `Passive_PosDisp_R2`, `Passive_PosDisp_RMSE`,
             `Passive_PosCT_RMSE`, `Passive_ContactPosEff_R2`, `Passive_RotEff_R2`, `Passive_VelEff_R2`
           * Overall (`All`): `All_PosEff_R2`, `All_PosEff_RMSE`, `All_PosDisp_R2`, `All_PosDisp_RMSE`
           * Ego / Robot (`Robot` & `Proprio`): `Robot_PosEff_R2`, `Robot_PosDisp_R2`, `Proprio_Eff_R2`, `Proprio_Disp_R2`
       - Unified Causal Contact Discovery (`EE->OBJ MaxAP / MeanAP / AUROC`, `OBJ-OBJ AP / AUROC`, `All-Legal AP / AUROC`)
         reported for BOTH `contact_gate_only (ep_c)` AND `union_edge (ep_union)`, plus explicit `kin -> passive`
         ablation diagnostics (`ep_pro_to_obj_max`, `ep_kin_to_obj_mean/max`, and `z0con_cf_residual_obj_h1`!).
       - Extended `M-ID` (absolute state) and `M-ID-delta` (counterfactual branch difference) probes covering
         **Overall (`FullObs`)**, **Ego (`EgoPos3`)**, and **Passive (`PassivePos3`)** with strictly fit-half-only
         dimension screening (`sd_y_fit > 5e-3`, zero eval-half leakage, disjoint by `ep_seed`).
       - Explicit real-history statistics (`full6_frac`, `mean_valid_trans`, `min_valid_trans`, `max_valid_trans`)
         per domain so FetchPush/FetchSlide 2-5 real steps are ALWAYS transparently disclosed (zero duplicate frames!).
  2. Deconfounded Physical Abduction:
       - Protocol 1A: Exact Same-Root Physics Twin (`all_roots` and `phys_excited_f0` Exc subset, `H1` & `H5`),
       - Protocol 1B: Kinematics-Matched Donor Decomposition on Wide-Physics OOD.
  3. Episode Persistence & Physics-vs-Transient Linear Probes (`eval_pwsb_episode_persistence_and_probe_s65m`)
     on BOTH Wide-Physics ID and Wide-Physics OOD (strictly deduplicated causal prefixes, `rho_within`, `R^2(friction)`,
     `R^2(log mass)`, `R^2(||v_root||)` excluding non-velocity domains, `R^2(||dp_root||)` across all 8 domains).
"""
import argparse
import hashlib
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.linear_model import RidgeCV

from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage59.official_envs_s59 import pure_graph_to_official_obs_torch_s59
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage65.train_and_eval_s65 import _r2_per_dim_mean, load_split_all8_s65
from whatif.stage65f.unified_contact_eval_s65f import _edge_metrics_for_matrix
from whatif.stage65l_abduct_ctrl.abduct_loss_s65l import (
    PROSPECTIVE_INPUT_WHITELIST_S65L,
    predict_whatif_prospective_strict_s65l,
    recompute_prior_g_s65l,
)
from whatif.stage65l_abduct_ctrl.gpu_health_s65l import resolve_and_assert_cuda_gpu_s65l
from whatif.stage65m_seven.eval_abduct_deconfounded_s65m import (
    PHYS_TWIN_EVAL_PATH_S65M,
    _posthoc_abduct_one_f0,
    _score_b12_modes,
    _select_kin_matched_donor_pair_s65m,
    _slice_hist_for_model,
    eval_kin_matched_donor_decomp_s65m,
    eval_same_root_phys_twin_s65m,
)
from whatif.stage65m_seven.eval_seven_s65m import (
    align_split_hist_for_model_s65m,
    compute_decomposed_metrics_s65m,
    eval_pwsb_episode_persistence_and_probe_s65m,
)
from whatif.stage65m_seven.train_seven_s65m import (
    ckpt_path_s65m,
    load_model_s65m,
    load_stage65m_eval_split,
)
from whatif.stage65n_hist6_pwsb_ctrl import CKPT_DIR_S65N, RES_S65N
from whatif.stage65n_hist6_pwsb_ctrl.model_s65n import WhatIfS65N


def file_sha256_s65n(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for ch in iter(lambda: f.read(1024 * 1024), b''):
            h.update(ch)
    return h.hexdigest()


def compute_hist_valid_stats_s65n(split_dict: dict, domains: List[str]) -> dict:
    """Explicitly report per-domain & overall real valid-transition counts and full-6-step fraction.
    Strictly REQUIRES `hist_valid` (NEVER silently fabricates all-valid masks!)."""
    per_dom = {}
    for dom in domains:
        d = split_dict[dom]
        if 'hist_valid' not in d:
            raise KeyError(f'{dom}: missing required hist_valid mask in split_dict (refusing silent all-ones fallback)')
        n = int(len(d['domain_id']))
        t_frames = int(d['ent_hist'].shape[1])
        hv = d['hist_valid'].float()
        assert tuple(hv.shape) == (n, t_frames), f'{dom}: hist_valid shape {tuple(hv.shape)} != {(n, t_frames)}'
        hv_tr = (hv[:, :-1] > 0.5) & (hv[:, 1:] > 0.5)
        n_tr = hv_tr.sum(dim=1).float().cpu().numpy()
        per_dom[dom] = dict(
            n_roots=n,
            slot_transitions=int(t_frames - 1),
            full6_frac=float((n_tr >= 6.0).mean()),
            mean_valid_trans=float(n_tr.mean()),
            min_valid_trans=int(n_tr.min()),
            max_valid_trans=int(n_tr.max()),
        )
    summary = dict(
        full6_frac=float(np.mean([per_dom[d]['full6_frac'] for d in domains])),
        mean_valid_trans=float(np.mean([per_dom[d]['mean_valid_trans'] for d in domains])),
        non_fetch6_full6_frac=float(np.mean([
            per_dom[d]['full6_frac'] for d in domains if not d.startswith('fetch_')
        ])) if any(not d.startswith('fetch_') for d in domains) else 0.0,
    )
    return dict(summary=summary, per_domain=per_dom)


@torch.no_grad()
def build_mid_repr_map_s65n(split_data: dict, pred_map: dict, dev: torch.device, domains: List[str]) -> dict:
    """Build exact `(z_meas, z_pred)` official-observation representations for `compute_mid_probes_s65n`."""
    repr_map = {}
    for dom in domains:
        d = split_data[dom]
        y_pred_pose, y_pred_pro, _ = pred_map[dom]
        om = (d['obs_mask'][0] > 0.5)
        n = int(len(d['domain_id']))
        zm_l, zp_l = [], []
        for lo in range(0, n, 64):
            hi = min(n, lo + 64)
            p_f = y_pred_pose[lo:hi].float().to(dev)
            pr_f = y_pred_pro[lo:hi].float().to(dev)
            p_t = d['ent_fut'][lo:hi].float().to(dev)
            pr_t = d['pro_fut'][lo:hi].float().to(dev)
            o_pred = pure_graph_to_official_obs_torch_s59(dom, p_f, pr_f)[..., om].cpu().numpy()
            o_meas = pure_graph_to_official_obs_torch_s59(dom, p_t, pr_t)[..., om].cpu().numpy()
            zm_l.append(o_meas)
            zp_l.append(o_pred)
        repr_map[dom] = (np.concatenate(zm_l, axis=0), np.concatenate(zp_l, axis=0))
    return repr_map


def fit_and_score_mid_ridge_s65n(
    x_fit: np.ndarray, y_fit: np.ndarray, x_ev: np.ndarray, y_ev: np.ndarray, alphas: np.ndarray,
) -> Tuple[float, int]:
    """Shape-safe RidgeCV fit-only target-screened R^2 helper (explicitly guards D=0, D=1, and degenerate variance)."""
    x_fit = np.asarray(x_fit, dtype=np.float64)
    y_fit = np.asarray(y_fit, dtype=np.float64)
    x_ev = np.asarray(x_ev, dtype=np.float64)
    y_ev = np.asarray(y_ev, dtype=np.float64)
    if x_fit.ndim == 1:
        x_fit = x_fit[:, None]
    if x_ev.ndim == 1:
        x_ev = x_ev[:, None]
    if y_fit.ndim == 1:
        y_fit = y_fit[:, None]
    if y_ev.ndim == 1:
        y_ev = y_ev[:, None]
    if len(x_fit) < 4 or len(x_ev) < 4 or y_fit.shape[1] == 0 or y_ev.shape[1] == 0:
        return float('nan'), 0
    assert y_fit.shape[1] == y_ev.shape[1] and x_fit.shape[1] == x_ev.shape[1]

    mu_x = x_fit.mean(axis=0, keepdims=True)
    sd_x = np.maximum(x_fit.std(axis=0, keepdims=True), 1e-6)
    mu_y = y_fit.mean(axis=0, keepdims=True)
    sd_y = y_fit.std(axis=0, keepdims=True)
    act_y = (sd_y[0] > 5e-3)
    if not np.any(act_y):
        return float('nan'), 0
    xf_n = (x_fit - mu_x) / sd_x
    xe_n = (x_ev - mu_x) / sd_x
    yf_n = (y_fit[:, act_y] - mu_y[:, act_y]) / sd_y[:, act_y]
    ye_n = (y_ev[:, act_y] - mu_y[:, act_y]) / sd_y[:, act_y]
    # Note: sklearn >=1.9 squeezes 1-target RidgeCV.predict() to 1D `(N,)` — explicitly restore `(N, D)`!
    reg = RidgeCV(alphas=alphas).fit(xf_n, yf_n if yf_n.shape[1] > 1 else yf_n[:, 0])
    pred_n = np.asarray(reg.predict(xe_n), dtype=np.float64)
    if pred_n.ndim == 1:
        pred_n = pred_n[:, None]
    assert pred_n.shape == ye_n.shape, f'RidgeCV shape mismatch: pred={pred_n.shape} vs target={ye_n.shape}'
    # Guard degenerate eval variance explicitly per dim (matches _r2_per_dim_mean cleanly for D>=1)
    ss_res = np.sum((ye_n - pred_n) ** 2, axis=0)
    ss_tot = np.sum((ye_n - ye_n.mean(axis=0, keepdims=True)) ** 2, axis=0)
    valid_ev = ss_tot > 1e-8
    if not np.any(valid_ev):
        return float('nan'), int(act_y.sum())
    r2_dims = 1.0 - ss_res[valid_ev] / ss_tot[valid_ev]
    return float(np.mean(r2_dims)), int(act_y.sum())


def compute_mid_probes_s65n(split_data: dict, repr_map: dict, domains: List[str], mid_branch_idx: int = 0) -> dict:
    """Extended Fork-JEPA App. C.1 `RidgeCV` `M-ID` (absolute state) & `M-ID-DELTA` (counterfactual diff) probes
    covering **Overall (`FullObs`)**, **Ego (`EgoPos3`)**, and **Passive (`PassivePos3`)** strictly separated!

    - Fit/eval split is strictly disjoint by `ep_seed`.
    - Active target dims are screened STRICTLY on fit-half (`sd_y_fit > 5e-3`, zero eval peeking).
    - NEVER conflates absolute state (`M-ID`) with counterfactual action effect (`M-ID-DELTA`).
    """
    alphas_mid = np.logspace(-4, 3, 8)
    alphas_delta = np.logspace(-6, 6, 25)
    per_domain = {}
    bi = int(mid_branch_idx)
    _fit_and_score_fit_only = fit_and_score_mid_ridge_s65n

    for dom in domains:
        d = split_data[dom]
        z_m, z_p = repr_map[dom]
        n = int(len(d['domain_id']))
        eps = d['ep_seed'].cpu().numpy()
        uniq_eps = np.unique(eps)
        fit_eps = set(uniq_eps[:len(uniq_eps) // 2].tolist())
        m_fit = np.array([e in fit_eps for e in eps], dtype=bool)
        m_ev = ~m_fit

        is_obj = (d['role'][0, :, 0] > 0.5).cpu().numpy()
        is_ee = (d['role'][0, :, 1] > 0.5).cpu().numpy()
        om = (d['obs_mask'][0] > 0.5).cpu().numpy()
        vs = (d['valid_step_fut'] > 0.5).cpu().numpy()

        dom_p = {}
        for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
            mf0 = m_fit & vs[:, bi, h_idx]
            me0 = m_ev & vs[:, bi, h_idx]
            y_full_0 = d['obs_fut'][:, bi, h_idx, om].cpu().numpy()
            y_obj_0 = d['ent_fut'][:, bi, h_idx, is_obj, :3].cpu().numpy().reshape(n, -1)
            y_ego_0 = d['ent_fut'][:, bi, h_idx, is_ee, :3].cpu().numpy().reshape(n, -1)

            mid_full, n_f = _fit_and_score_fit_only(z_p[mf0, bi, h_idx], y_full_0[mf0], z_p[me0, bi, h_idx], y_full_0[me0], alphas_mid)
            mid_ego, n_e = _fit_and_score_fit_only(z_p[mf0, bi, h_idx], y_ego_0[mf0], z_p[me0, bi, h_idx], y_ego_0[me0], alphas_mid)
            mid_obj, n_o = _fit_and_score_fit_only(z_p[mf0, bi, h_idx], y_obj_0[mf0], z_p[me0, bi, h_idx], y_obj_0[me0], alphas_mid)

            v01 = vs[:, 0, h_idx] & vs[:, 1, h_idx]
            v02 = vs[:, 0, h_idx] & vs[:, 2, h_idx]
            dz_m_fit = np.concatenate([
                z_m[m_fit & v01, 0, h_idx] - z_m[m_fit & v01, 1, h_idx],
                z_m[m_fit & v02, 0, h_idx] - z_m[m_fit & v02, 2, h_idx],
            ], axis=0)
            dz_p_ev = np.concatenate([
                z_p[m_ev & v01, 0, h_idx] - z_p[m_ev & v01, 1, h_idx],
                z_p[m_ev & v02, 0, h_idx] - z_p[m_ev & v02, 2, h_idx],
            ], axis=0)
            dy_full_fit = np.concatenate([
                d['obs_fut'][m_fit & v01, 0, h_idx][:, om].cpu().numpy() - d['obs_fut'][m_fit & v01, 1, h_idx][:, om].cpu().numpy(),
                d['obs_fut'][m_fit & v02, 0, h_idx][:, om].cpu().numpy() - d['obs_fut'][m_fit & v02, 2, h_idx][:, om].cpu().numpy(),
            ], axis=0)
            dy_full_ev = np.concatenate([
                d['obs_fut'][m_ev & v01, 0, h_idx][:, om].cpu().numpy() - d['obs_fut'][m_ev & v01, 1, h_idx][:, om].cpu().numpy(),
                d['obs_fut'][m_ev & v02, 0, h_idx][:, om].cpu().numpy() - d['obs_fut'][m_ev & v02, 2, h_idx][:, om].cpu().numpy(),
            ], axis=0)
            dy_ego_fit = np.concatenate([
                (d['ent_fut'][m_fit & v01, 0, h_idx][:, is_ee, :3] - d['ent_fut'][m_fit & v01, 1, h_idx][:, is_ee, :3]).cpu().numpy().reshape(-1, int(is_ee.sum()) * 3),
                (d['ent_fut'][m_fit & v02, 0, h_idx][:, is_ee, :3] - d['ent_fut'][m_fit & v02, 2, h_idx][:, is_ee, :3]).cpu().numpy().reshape(-1, int(is_ee.sum()) * 3),
            ], axis=0)
            dy_ego_ev = np.concatenate([
                (d['ent_fut'][m_ev & v01, 0, h_idx][:, is_ee, :3] - d['ent_fut'][m_ev & v01, 1, h_idx][:, is_ee, :3]).cpu().numpy().reshape(-1, int(is_ee.sum()) * 3),
                (d['ent_fut'][m_ev & v02, 0, h_idx][:, is_ee, :3] - d['ent_fut'][m_ev & v02, 2, h_idx][:, is_ee, :3]).cpu().numpy().reshape(-1, int(is_ee.sum()) * 3),
            ], axis=0)
            dy_obj_fit = np.concatenate([
                (d['ent_fut'][m_fit & v01, 0, h_idx][:, is_obj, :3] - d['ent_fut'][m_fit & v01, 1, h_idx][:, is_obj, :3]).cpu().numpy().reshape(-1, int(is_obj.sum()) * 3),
                (d['ent_fut'][m_fit & v02, 0, h_idx][:, is_obj, :3] - d['ent_fut'][m_fit & v02, 2, h_idx][:, is_obj, :3]).cpu().numpy().reshape(-1, int(is_obj.sum()) * 3),
            ], axis=0)
            dy_obj_ev = np.concatenate([
                (d['ent_fut'][m_ev & v01, 0, h_idx][:, is_obj, :3] - d['ent_fut'][m_ev & v01, 1, h_idx][:, is_obj, :3]).cpu().numpy().reshape(-1, int(is_obj.sum()) * 3),
                (d['ent_fut'][m_ev & v02, 0, h_idx][:, is_obj, :3] - d['ent_fut'][m_ev & v02, 2, h_idx][:, is_obj, :3]).cpu().numpy().reshape(-1, int(is_obj.sum()) * 3),
            ], axis=0)

            mid_df, n_df = _fit_and_score_fit_only(dz_m_fit, dy_full_fit, dz_p_ev, dy_full_ev, alphas_delta)
            mid_de, n_de = _fit_and_score_fit_only(dz_m_fit, dy_ego_fit, dz_p_ev, dy_ego_ev, alphas_delta)
            mid_do, n_do = _fit_and_score_fit_only(dz_m_fit, dy_obj_fit, dz_p_ev, dy_obj_ev, alphas_delta)

            def _fin_or_none(v):
                return None if (v is None or math.isnan(float(v))) else float(v)

            dom_p[h_tag] = dict(
                n_fit_roots=int(mf0.sum()),
                n_eval_roots=int(me0.sum()),
                n_active_full_dims=n_f,
                n_active_ego_dims=n_e,
                n_active_obj_dims=n_o,
                n_active_delta_full_dims=n_df,
                n_active_delta_ego_dims=n_de,
                n_active_delta_obj_dims=n_do,
                M_ID_FullObs_R2=_fin_or_none(mid_full),
                M_ID_EgoPos3_R2=_fin_or_none(mid_ego),
                M_ID_PassivePos3_R2=_fin_or_none(mid_obj),
                M_ID_DELTA_FullObs_R2=_fin_or_none(mid_df),
                M_ID_DELTA_EgoPos3_R2=_fin_or_none(mid_de),
                M_ID_DELTA_PassivePos3_R2=_fin_or_none(mid_do),
            )
        per_domain[dom] = dom_p

    metric_keys = (
        'M_ID_FullObs_R2', 'M_ID_EgoPos3_R2', 'M_ID_PassivePos3_R2',
        'M_ID_DELTA_FullObs_R2', 'M_ID_DELTA_EgoPos3_R2', 'M_ID_DELTA_PassivePos3_R2',
    )
    summary = {}
    for h_tag in ('H1', 'H5'):
        summary[h_tag] = {}
        for k in metric_keys:
            vals_k = [per_domain[d][h_tag][k] for d in domains if per_domain[d][h_tag][k] is not None]
            summary[h_tag][k] = float(np.mean(vals_k)) if vals_k else None
        summary[h_tag]['total_fit_roots'] = int(sum(per_domain[d][h_tag]['n_fit_roots'] for d in domains))
        summary[h_tag]['total_eval_roots'] = int(sum(per_domain[d][h_tag]['n_eval_roots'] for d in domains))
    return dict(summary=summary, per_domain=per_domain)


@torch.no_grad()
def compute_unified_contact_and_kin2passive_s65n(
    model, split_dict: dict, dev: torch.device, domains: List[str], gate_soft: float = 0.25,
) -> dict:
    """Compute unified contact AP/AUROC on BOTH `contact_gate_only (ep_c)` and `union (ep_union)`,
    PLUS explicit `kin -> passive` gate telemetry and `z0con` counterfactual residual diagnostic."""
    model.eval()
    per_dom = {}
    per_dom_union = {}
    kin2p_diag = {}

    is_s65n_model = isinstance(model, WhatIfS65N) or bool(getattr(model, 'allow_kin_to_passive', False))
    contact_prob_source = 'stage65n_explicit_e_prob_contact' if is_s65n_model else 'stage65m_strict_role_mask'

    for dom in domains:
        d = split_dict[dom]
        n = int(len(d['domain_id']))
        ep_cm_l, ep_cx_l, ep_um_l, ep_ux_l, ep_km_l = [], [], [], [], []
        for lo in range(0, n, 64):
            hi = min(n, lo + 64)
            b = {k: d[k][lo:hi].to(dev) for k in PROSPECTIVE_INPUT_WHITELIST_S65L if k in d}
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                out = model.forward_batch(b, gate_soft=gate_soft, gate_warmup=False, return_inv=False)
            ep_u = out['e_prob'].float().cpu()
            ep_ux = (out['e_prob_max'] if 'e_prob_max' in out else ep_u).float().cpu()
            if is_s65n_model:
                # NEVER silently fall back to union edge prob on Stage 65n models (especially 1a kin->passive)!
                for req_k in ('e_prob_contact', 'e_prob_contact_max', 'e_prob_kin'):
                    if req_k not in out:
                        raise KeyError(f'Stage 65n model output missing required separate gate tensor {req_k!r}')
                ep_c = out['e_prob_contact'].float().cpu()
                ep_cx = out['e_prob_contact_max'].float().cpu()
                ep_k = out['e_prob_kin'].float().cpu()
            else:
                # Legacy Stage 65m strictly isolated model (`e_prob = ep_c + ep_k` with disjoint target masks `m_contact` vs `m_kin`)
                mc = out['m_contact'].float().cpu()[:, None, None]
                mk = out['m_kin'].float().cpu()[:, None, None]
                assert float((mc * mk).max().item()) == 0.0, 'Legacy Stage 65m masks m_contact and m_kin must be disjoint!'
                ep_c = ep_u * mc
                ep_cx = ep_ux * mc
                ep_k = ep_u * mk
            ep_cm_l.append(ep_c)
            ep_cx_l.append(ep_cx)
            ep_um_l.append(ep_u)
            ep_ux_l.append(ep_ux)
            ep_km_l.append(ep_k)

        ep_cm = torch.cat(ep_cm_l, dim=0)
        ep_cx = torch.cat(ep_cx_l, dim=0)
        ep_um = torch.cat(ep_um_l, dim=0)
        ep_ux = torch.cat(ep_ux_l, dim=0)
        ep_km = torch.cat(ep_km_l, dim=0)

        role = d['role'][0]
        is_obj = role[:, 0] > 0.5
        is_ee = role[:, 1] > 0.5
        is_pro = role[:, 3] > 0.5
        is_rob = is_ee | is_pro
        vs_h1 = d['valid_step_fut'][:, :, 0] > 0.5
        gc_h1 = (d['gt_contact_fut'][:, :, 0] > 0.5)[vs_h1]

        per_dom[dom] = dict(
            H1_mean=_edge_metrics_for_matrix(ep_cm[:, :, 0][vs_h1], gc_h1, is_obj, is_ee),
            H1_max=_edge_metrics_for_matrix(ep_cx[:, :, 0][vs_h1], gc_h1, is_obj, is_ee),
        )
        per_dom_union[dom] = dict(
            H1_mean=_edge_metrics_for_matrix(ep_um[:, :, 0][vs_h1], gc_h1, is_obj, is_ee),
            H1_max=_edge_metrics_for_matrix(ep_ux[:, :, 0][vs_h1], gc_h1, is_obj, is_ee),
        )
        epk_h1 = ep_km[:, :, 0][vs_h1]
        kin_to_obj = epk_h1[:, is_obj][:, :, is_rob]
        pro_to_obj = epk_h1[:, is_obj][:, :, is_pro] if bool(is_pro.any()) else torch.zeros((1,))
        ee_to_obj_kin = epk_h1[:, is_obj][:, :, is_ee]
        kin2p_diag[dom] = dict(
            ep_kin_to_obj_mean=float(kin_to_obj.mean().item()),
            ep_kin_to_obj_max=float(kin_to_obj.max().item()),
            ep_ee_to_obj_kin_mean=float(ee_to_obj_kin.mean().item()),
            ep_pro_to_obj_kin_mean=float(pro_to_obj.mean().item()),
            ep_pro_to_obj_kin_max=float(pro_to_obj.max().item()),
        )

    # Also measure `z0con` (zeroing M_contact edge_gate) passive-object counterfactual diff on a 32-root slice/dom
    eg_w, eg_b = model.edge_gate.weight.data.clone(), model.edge_gate.bias.data.clone()
    z0con_cf_rms = {}
    try:
        model.edge_gate.weight.data.zero_()
        model.edge_gate.bias.data.fill_(-1e6)
        for dom in domains:
            d = split_dict[dom]
            hi = min(32, int(len(d['domain_id'])))
            b = {k: d[k][:hi].to(dev) for k in PROSPECTIVE_INPUT_WHITELIST_S65L if k in d}
            is_obj = (d['role'][0, :, 0] > 0.5).to(dev)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                out_z0 = model.forward_batch(b, gate_soft=0.0, gate_warmup=False, return_inv=False)
            p_h1 = out_z0['pose'][:, :, 0, is_obj, :3].float()
            vf_h1 = (d['valid_step_fut'][:hi, :, 0] > 0.5).to(dev)
            pair_rms = []
            for ba, bb in ((0, 1), (0, 2), (1, 2)):
                vm = vf_h1[:, ba] & vf_h1[:, bb]
                if bool(vm.any().item()):
                    pair_rms.append(float((p_h1[vm, ba] - p_h1[vm, bb]).pow(2).mean().sqrt().item()))
            z0con_cf_rms[dom] = float(np.mean(pair_rms)) if pair_rms else float('nan')
    finally:
        model.edge_gate.weight.data.copy_(eg_w)
        model.edge_gate.bias.data.copy_(eg_b)

    def _agg_uc(pd_map):
        def _avg(sub_k, metric_k):
            vals = [pd_map[d][sub_k][metric_k] for d in domains if pd_map[d][sub_k].get(metric_k) is not None]
            return float(np.mean(vals)) if vals else None
        return dict(
            H1_max_ee_to_obj_auroc=_avg('H1_max', 'ee_to_obj_auroc'),
            H1_max_ee_to_obj_ap=_avg('H1_max', 'ee_to_obj_ap'),
            H1_mean_ee_to_obj_ap=_avg('H1_mean', 'ee_to_obj_ap'),
            H1_mean_ee_to_obj_auroc=_avg('H1_mean', 'ee_to_obj_auroc'),
            H1_max_obj_obj_auroc=_avg('H1_max', 'obj_obj_sym_auroc'),
            H1_max_obj_obj_ap=_avg('H1_max', 'obj_obj_sym_ap'),
            H1_max_all_legal_ap=_avg('H1_max', 'all_legal_sym_ap'),
        )

    _z0_fin = [z0con_cf_rms[d] for d in domains if not math.isnan(z0con_cf_rms[d])]
    return dict(
        domains=domains,
        contact_prob_source=contact_prob_source,
        summary=_agg_uc(per_dom),
        per_domain=per_dom,
        union_edge_summary=_agg_uc(per_dom_union),
        union_edge_per_domain=per_dom_union,
        kin_to_passive_diagnostics=dict(
            summary=dict(
                ep_kin_to_obj_mean=float(np.mean([kin2p_diag[d]['ep_kin_to_obj_mean'] for d in domains])),
                ep_kin_to_obj_max=float(np.max([kin2p_diag[d]['ep_kin_to_obj_max'] for d in domains])),
                ep_pro_to_obj_kin_max=float(np.max([kin2p_diag[d]['ep_pro_to_obj_kin_max'] for d in domains])),
                z0con_passive_cf_rms_h1=(float(np.mean(_z0_fin)) if _z0_fin else None),
            ),
            per_domain={
                d: dict(kin2p_diag[d], z0con_passive_cf_rms_h1=(None if math.isnan(z0con_cf_rms[d]) else z0con_cf_rms[d]))
                for d in domains
            },
        ),
    )


def _select_causal_past_only_donor_pair_s65n(
    d: dict,
    same_phys_max_linf: float = 1e-6,
    diff_phys_min_linf: float = 0.15,
    max_kin_dist: float = 3.5,
    max_caliper_gap: float = 0.75,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """Strict causal-past-only variant of Protocol 1B donor matching using IDENTICAL canonical Stage 65m matching
    parameters (`diff_phys_min_linf=0.15, max_kin_dist=3.5, max_caliper_gap=0.75`) and `_build_kinematic_contact_descriptor`:
    disallows same-episode future/concurrent donors (`seed_j == seed_i and step_j >= step_i`) so donor's `f0`
    transition `t_j -> t_j+1` NEVER leaks future evidence relative to target root `t_i`!"""
    from whatif.stage65m_seven.eval_abduct_deconfounded_s65m import _build_kinematic_contact_descriptor
    n = int(len(d['domain_id']))
    seeds = d['ep_seed'].cpu().numpy()
    steps = d['ep_step'].cpu().numpy()
    phys = d['phys_params'].float().cpu().numpy()
    vf0 = (d['valid_step_fut'][:, 0, 0] > 0.5).cpu().numpy()
    role = d['role'][0].cpu().numpy()
    is_obj = role[:, 0] > 0.5
    is_ee = role[:, 1] > 0.5
    ct_f0 = (d['gt_contact_fut'][:, 0, 0].float().cpu().numpy()[:, is_obj][:, :, is_ee] > 0.5).any(axis=(1, 2)).astype(np.int64)
    kin = _build_kinematic_contact_descriptor(d)

    d_kin = np.linalg.norm(kin[:, None, :] - kin[None, :, :], axis=-1)
    d_phys = np.max(np.abs(phys[:, None, :] - phys[None, :, :]), axis=-1)

    same_idx = np.zeros((n,), dtype=np.int64)
    diff_idx = np.zeros((n,), dtype=np.int64)
    valid_pair = np.zeros((n,), dtype=bool)
    n_same_ep_past, n_diff_ep_same_phys = 0, 0

    for i in range(n):
        cand_same = [
            j for j in range(n)
            if j != i and vf0[j] and ct_f0[j] == ct_f0[i]
            and d_phys[i, j] <= same_phys_max_linf and d_kin[i, j] <= max_kin_dist
            and ((int(seeds[j]) != int(seeds[i])) or (int(steps[j]) < int(steps[i])))
        ]
        cand_diff = [
            j for j in range(n)
            if j != i and vf0[j] and ct_f0[j] == ct_f0[i]
            and int(seeds[j]) != int(seeds[i]) and d_phys[i, j] > diff_phys_min_linf
            and d_kin[i, j] <= max_kin_dist
        ]
        if not cand_same or not cand_diff:
            same_idx[i], diff_idx[i] = i, i
            continue
        js = min(cand_same, key=lambda j: d_kin[i, j])
        dk_s = float(d_kin[i, js])
        caliper_diff = [j for j in cand_diff if abs(float(d_kin[i, j]) - dk_s) <= max_caliper_gap]
        if not caliper_diff:
            same_idx[i], diff_idx[i] = i, i
            continue
        jd = min(caliper_diff, key=lambda j: abs(float(d_kin[i, j]) - dk_s) + 0.15 * float(d_kin[i, j]))
        assert (int(seeds[js]) != int(seeds[i])) or (int(steps[js]) < int(steps[i]))
        same_idx[i], diff_idx[i], valid_pair[i] = js, jd, True
        if int(seeds[js]) == int(seeds[i]):
            n_same_ep_past += 1
        else:
            n_diff_ep_same_phys += 1

    return (
        torch.from_numpy(same_idx).long(),
        torch.from_numpy(diff_idx).long(),
        dict(
            n_total=n,
            n_valid_matched_pairs=int(valid_pair.sum()),
            n_same_ep_future_donors=0,
            n_same_ep_past_donors=int(n_same_ep_past),
            n_diff_ep_same_phys_donors=int(n_diff_ep_same_phys),
            valid_mask=torch.from_numpy(valid_pair),
        ),
    )


def _audit_canonical_p1b_future_donors_s65n(split_dict: dict, domains: List[str]) -> dict:
    """Count exact same-episode future/concurrent donors in canonical Stage 65m Protocol 1B for full transparency."""
    per_dom = {}
    tot_valid, tot_same_fut, tot_same_past, tot_diff_ep = 0, 0, 0, 0
    for dom in domains:
        d = split_dict[dom]
        same_idx, _, audit = _select_kin_matched_donor_pair_s65m(d)
        vm = audit['valid_mask'].cpu().numpy()
        seeds = d['ep_seed'].cpu().numpy()
        steps = d['ep_step'].cpu().numpy()
        s_idx = same_idx.cpu().numpy()
        n_fut, n_past, n_diff = 0, 0, 0
        for i in range(len(seeds)):
            if not vm[i]:
                continue
            j = int(s_idx[i])
            if int(seeds[j]) == int(seeds[i]):
                if int(steps[j]) >= int(steps[i]):
                    n_fut += 1
                else:
                    n_past += 1
            else:
                n_diff += 1
        per_dom[dom] = dict(
            n_valid_pairs=int(vm.sum()),
            n_same_ep_future_or_eq_donors=int(n_fut),
            n_same_ep_past_donors=int(n_past),
            n_diff_ep_same_phys_donors=int(n_diff),
        )
        tot_valid += int(vm.sum())
        tot_same_fut += n_fut
        tot_same_past += n_past
        tot_diff_ep += n_diff
    return dict(
        disclosure='offline_donor_diagnostic_allows_same_ep_future_donors_for_stage65m_comparability',
        total_valid_pairs=tot_valid,
        total_same_ep_future_or_eq_donors=tot_same_fut,
        total_same_ep_past_donors=tot_same_past,
        total_diff_ep_same_phys_donors=tot_diff_ep,
        per_domain=per_dom,
    )


@torch.no_grad()
def eval_protocol_1b_causal_past_only_s65n(model, split_dict: dict, dev: torch.device, bs: int = 32, domains=None) -> dict:
    """Strict causal-past-only companion to Protocol 1B (ZERO same-episode future donors)."""
    model.eval()
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)
    posthoc_keys = PROSPECTIVE_INPUT_WHITELIST_S65L + ('ent_fut', 'pro_fut', 'valid_step_fut')
    per_dom = {}
    for dom in dom_list:
        d = split_dict[dom]
        n = int(len(d['domain_id']))
        role = d['role'][0]
        is_obj = role[:, 0] > 0.5
        is_ee = role[:, 1] > 0.5
        same_idx, diff_idx, pair_audit = _select_causal_past_only_donor_pair_s65n(d)
        vm = pair_audit.pop('valid_mask')
        p_same_l, p_diff_l = [], []
        for lo in range(0, n, int(bs)):
            hi = min(n, lo + int(bs))
            b_raw = _slice_hist_for_model({k: d[k][lo:hi].to(dev) for k in posthoc_keys if k in d}, model)
            b_same = _slice_hist_for_model({k: d[k][same_idx[lo:hi]].to(dev) for k in posthoc_keys if k in d}, model)
            b_diff = _slice_hist_for_model({k: d[k][diff_idx[lo:hi]].to(dev) for k in posthoc_keys if k in d}, model)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                c_pre, _, attr, valid = _posthoc_abduct_one_f0(model, b_raw, b_raw['ent_fut'][:, 0, 0], b_raw['pro_fut'][:, 0, 0])
                def _roll_don(b_don):
                    _, c_d, _, _ = _posthoc_abduct_one_f0(model, b_don, b_don['ent_fut'][:, 0, 0], b_don['pro_fut'][:, 0, 0])
                    pg_w = recompute_prior_g_s65l(
                        model, b_raw['ent_hist'][:, -1], c_pre['h_con0'], c_d['z_con'],
                        attr, c_pre['dom_emb_bn'], c_pre['m_contact'],
                    )
                    c_swap = dict(c_pre, z_kin=c_d['z_kin'], z_con=c_d['z_con'], prior_g=pg_w)
                    return model.rollout_from_cache(
                        b_raw['ent_hist'][:, -1], b_raw['pro_hist'][:, -1], b_raw['a_node_seq'][:, [1, 2]],
                        attr, valid, b_raw['domain_id'], c_swap, gate_soft=0.25, gate_warmup=False, return_inv=False,
                    )['pose'].float().cpu()
                p_same_l.append(_roll_don(b_same))
                p_diff_l.append(_roll_don(b_diff))
        modes = dict(
            donor_same_phys_causal_past_b12=torch.cat(p_same_l, dim=0),
            donor_diff_phys_kin_matched_b12=torch.cat(p_diff_l, dim=0),
        )
        sc = _score_b12_modes(
            modes, d['ent_hist'][:, -1:].float(), d['ent_fut'][:, [1, 2]].float(),
            d['valid_step_fut'][:, [1, 2]] > 0.5, d['valid_step_fut'][:, 0, 0] > 0.5,
            is_obj, is_ee, subset_mask=vm,
        )
        for h_tag in ('H1', 'H5'):
            r = sc.get(h_tag, {})
            if 'donor_same_phys_causal_past_b12' in r and 'donor_diff_phys_kin_matched_b12' in r:
                r['net_pure_phys_gap_eff_r2'] = float(
                    r['donor_same_phys_causal_past_b12']['obj_eff_r2'] - r['donor_diff_phys_kin_matched_b12']['obj_eff_r2']
                )
        per_dom[dom] = dict(pair_audit=pair_audit, **sc)

    summary = {}
    for h_tag in ('H1', 'H5'):
        vals = [per_dom[d][h_tag]['net_pure_phys_gap_eff_r2'] for d in dom_list if h_tag in per_dom[d] and 'net_pure_phys_gap_eff_r2' in per_dom[d][h_tag]]
        summary[h_tag] = dict(
            n_domains_valid=len(vals),
            net_pure_phys_gap_eff_r2=(float(np.mean(vals)) if vals else None),
        )
    return dict(
        causal_past_only_enforced=True,
        summary=summary,
        per_domain=per_dom,
    )


def load_any_model_s65n(arm_name: str, device, seed: int = 6501, ref_stage65m: bool = False):
    """Load either a Stage 65n checkpoint (`WhatIfS65N`) or a read-only Stage 65m reference checkpoint (`WhatIfS65M`)."""
    if ref_stage65m:
        p = ckpt_path_s65m(arm_name, seed=seed)
        m, ck = load_model_s65m(arm_name, device, seed=seed)
        return m, ck, p
    p = CKPT_DIR_S65N / f'wm_s65n_{arm_name}_s{int(seed)}.pt'
    ck = torch.load(p, map_location='cpu', weights_only=False)
    m = WhatIfS65N(**ck['model_cfg']).to(device)
    m.load_state_dict(ck['state_dict'], strict=True)
    m.eval()
    return m, ck, p


def eval_wm_arm_s65n(
    arm_name: str,
    seed: int = 6501,
    device: str = 'cuda:0',
    gpu_uuid: Optional[str] = None,
    ref_stage65m: bool = False,
    out_dir_override: Optional[Path] = None,
    ecc_anomaly_dir: Optional[Path] = None,
) -> dict:
    dev = torch.device(device)
    out_dir = Path(out_dir_override) if out_dir_override is not None else ((RES_S65N / 'ref_evals') if ref_stage65m else RES_S65N)
    out_dir.mkdir(parents=True, exist_ok=True)
    anom_dir = Path(ecc_anomaly_dir) if ecc_anomaly_dir is not None else out_dir
    anom_dir.mkdir(parents=True, exist_ok=True)
    ecc_trace = []
    ecc_p = anom_dir / f'ecc_anomaly_eval_{arm_name}_s{int(seed)}_pid{os.getpid()}.json'
    ecc_s = resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'eval_s65n_{arm_name}_start',
    )
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    t0 = time.monotonic()
    model, ck, ckpt_p = load_any_model_s65n(arm_name, dev, seed=seed, ref_stage65m=ref_stage65m)
    ckpt_fsha = file_sha256_s65n(ckpt_p)
    doms = list(ck['spec']['domains'])
    hist_steps = int(ck['model_cfg']['hist_steps'])

    # 1. Nominal Test (`data/stage65/*_test.pt`)
    nom_all = load_split_all8_s65('test')
    nom_raw = {d: nom_all[d] for d in doms}
    nom_al, nom_mode = align_split_hist_for_model_s65m(nom_raw, hist_steps)
    nom_hstats = compute_hist_valid_stats_s65n(nom_al, doms)
    pm_nom, _ = predict_whatif_prospective_strict_s65l(model, nom_al, dev, bs=64)
    met_nom = compute_decomposed_metrics_s65m(arm_name, nom_al, pm_nom)
    uc_nom = compute_unified_contact_and_kin2passive_s65n(model, nom_al, dev, doms, gate_soft=0.25)
    mid_nom = compute_mid_probes_s65n(nom_al, build_mid_repr_map_s65n(nom_al, pm_nom, dev, doms), doms)

    # 2. Wide-Physics ID & OOD (`data/stage65m/eval_splits/`)
    val_pid_raw = load_stage65m_eval_split('val_phys_id', domains=doms)
    test_pid_raw = load_stage65m_eval_split('test_phys_id', domains=doms)
    val_pood_raw = load_stage65m_eval_split('val_phys_ood', domains=doms)
    test_pood_raw = load_stage65m_eval_split('test_phys_ood', domains=doms)

    pid_al, pid_mode = align_split_hist_for_model_s65m(test_pid_raw, hist_steps)
    pood_al, pood_mode = align_split_hist_for_model_s65m(test_pood_raw, hist_steps)
    pid_hstats = compute_hist_valid_stats_s65n(pid_al, doms)
    pood_hstats = compute_hist_valid_stats_s65n(pood_al, doms)

    pm_pid, _ = predict_whatif_prospective_strict_s65l(model, pid_al, dev, bs=64)
    met_pid = compute_decomposed_metrics_s65m(arm_name, pid_al, pm_pid)
    uc_pid = compute_unified_contact_and_kin2passive_s65n(model, pid_al, dev, doms, gate_soft=0.25)
    mid_pid = compute_mid_probes_s65n(pid_al, build_mid_repr_map_s65n(pid_al, pm_pid, dev, doms), doms)

    pm_pood, _ = predict_whatif_prospective_strict_s65l(model, pood_al, dev, bs=64)
    met_pood = compute_decomposed_metrics_s65m(arm_name, pood_al, pm_pood)
    uc_pood = compute_unified_contact_and_kin2passive_s65n(model, pood_al, dev, doms, gate_soft=0.25)
    mid_pood = compute_mid_probes_s65n(pood_al, build_mid_repr_map_s65n(pood_al, pm_pood, dev, doms), doms)

    # 3. Deconfounded Physical Abduction (Protocol 1A Same-Root Physics Twin + Protocol 1B Offline & Strict Causal-Past Companion)
    assert PHYS_TWIN_EVAL_PATH_S65M.exists(), f'Missing physics twin dataset: {PHYS_TWIN_EVAL_PATH_S65M}'
    twin_data = torch.load(PHYS_TWIN_EVAL_PATH_S65M, map_location='cpu', weights_only=False)
    r1a = eval_same_root_phys_twin_s65m(model, twin_data, dev, bs=32, domains=doms)
    r1b_ood = eval_kin_matched_donor_decomp_s65m(model, test_pood_raw, dev, bs=32, domains=doms)
    r1b_ood['future_donor_audit'] = _audit_canonical_p1b_future_donors_s65n(test_pood_raw, doms)
    r1b_ood_causal = eval_protocol_1b_causal_past_only_s65n(model, test_pood_raw, dev, bs=32, domains=doms)

    # 4. Episode Persistence & Physics-vs-Transient Probes (ID & OOD)
    ep_probe_id = eval_pwsb_episode_persistence_and_probe_s65m(model, val_pid_raw, test_pid_raw, dev, domains=doms)
    ep_probe_ood = eval_pwsb_episode_persistence_and_probe_s65m(model, val_pood_raw, test_pood_raw, dev, domains=doms)

    resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'eval_s65n_{arm_name}_end',
    )

    rec = dict(
        arm_name=arm_name,
        is_ref_stage65m=bool(ref_stage65m),
        seed=int(seed),
        domains=doms,
        hist_steps=hist_steps,
        ckpt_provenance=dict(
            path=str(ckpt_p),
            file_sha256=ckpt_fsha,
            state_dict_sha256=ck.get('trained_sha256'),
            n_params=int(sum(p.numel() for p in model.parameters())),
            steps=int(ck['steps']),
            best_step=int(ck['best_step']),
            best_src=ck.get('best_src', 'ema'),
            best_score=float(ck['best_score']),
            model_cfg=ck['model_cfg'],
        ),
        eval_hist_modes=dict(nominal=nom_mode, wide_phys_id=pid_mode, wide_phys_ood=pood_mode),
        eval_hist_stats=dict(nominal=nom_hstats, wide_phys_id=pid_hstats, wide_phys_ood=pood_hstats),
        meta=dict(
            task=ck['spec']['task'],
            data_mode=ck['spec']['data_mode'],
            n_train_roots=int(ck['n_train_roots']),
            steps=int(ck['steps']),
            best_step=int(ck['best_step']),
            best_score=float(ck['best_score']),
            use_pwsb=bool(ck['model_cfg'].get('use_pwsb', False)),
            allow_kin_to_passive=bool(ck['model_cfg'].get('allow_kin_to_passive', False)),
            z_kin_dim=int(getattr(model, 'z_kin_dim', 24)),
            z_con_dim=int(getattr(model, 'z_con_dim', 24)),
            use_graph_hist_abd=bool(ck['model_cfg'].get('use_graph_hist_abd', False)),
            use_actor_graph_hist=bool(ck['model_cfg'].get('use_actor_graph_hist', False)),
            use_substep_act_seq=bool(ck['model_cfg'].get('use_substep_act_seq', False)),
            abduct_loss_weight=float(ck['spec']['abduct_loss_weight']),
            pwsb_prefix_xroot_weight=float(ck['spec'].get('pwsb_prefix_xroot_weight', 0.0)),
            train_wall_sec=float(ck.get('wall_sec', 0.0)),
            cudagraph_train_meta=ck.get('cudagraph_meta', None),
        ),
        gpu_ref=gpu_ref,
        ecc_trace=ecc_trace,
        train_gpu_ref=ck.get('gpu_ref', None),
        train_ecc_trace=ck.get('ecc_trace', None),
        wall_sec=float(time.monotonic() - t0),
        nominal_test=met_nom,
        nominal_unified_contact=uc_nom,
        nominal_mid_probes=mid_nom,
        wide_phys_id_test=met_pid,
        wide_phys_id_unified_contact=uc_pid,
        wide_phys_id_mid_probes=mid_pid,
        wide_phys_ood_test=met_pood,
        wide_phys_ood_unified_contact=uc_pood,
        wide_phys_ood_mid_probes=mid_pood,
        protocol_1a_same_root_phys_twin=r1a,
        protocol_1b_kin_matched_wide_ood=r1b_ood,
        protocol_1b_causal_past_only_wide_ood=r1b_ood_causal,
        episode_persistence_and_probe_id=ep_probe_id,
        episode_persistence_and_probe_ood=ep_probe_ood,
    )
    out_p = out_dir / f'eval_wm_{arm_name}_s{int(seed)}.json'
    dump_strict_json(out_p, rec)

    n1 = met_nom['summary']['H1']['Passive_PosEff_R2'] * 100
    i1 = met_pid['summary']['H1']['Passive_PosEff_R2'] * 100
    o1 = met_pood['summary']['H1']['Passive_PosEff_R2'] * 100
    ap_m = uc_nom['summary']['H1_mean_ee_to_obj_ap']
    au_m = uc_nom['summary']['H1_max_ee_to_obj_auroc']
    tw_exc = r1a['summary']['phys_excited_f0']['H1'].get('delta_pure_phys_true_vs_twin_obj_eff_r2', float('nan')) * 100
    m_id_p = mid_pid['summary']['H1']['M_ID_PassivePos3_R2'] * 100
    m_idd_p = mid_pid['summary']['H1']['M_ID_DELTA_PassivePos3_R2'] * 100
    print(
        f'[EVAL-S65N] {arm_name:36s} | Nom={n1:+5.2f}% WideID={i1:+5.2f}% WideOOD={o1:+5.2f}% '
        f'| AP={ap_m:.4f} AUROC={au_m:.4f} | TwinExc={tw_exc:+5.2f}pp '
        f'| ID_M-ID/d_Obj={m_id_p:+5.1f}/{m_idd_p:+5.1f}% | z0conCF={uc_pid["kin_to_passive_diagnostics"]["summary"]["z0con_passive_cf_rms_h1"]:.4f}',
        flush=True,
    )
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--gpu-uuid', default=None)
    ap.add_argument('--ref-stage65m', action='store_true')
    args = ap.parse_args()
    eval_wm_arm_s65n(args.arm, seed=args.seed, device=args.device, gpu_uuid=args.gpu_uuid, ref_stage65m=args.ref_stage65m)


if __name__ == '__main__':
    main()
