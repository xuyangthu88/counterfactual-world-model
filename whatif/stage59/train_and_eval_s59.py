"""Stage 59 Unified Training, Bug-Fixed Unconfounded 3D Evaluation, Full-Test Audits, CEM & Latency.

Addresses EVERY item in `background_audit_20261214_041339_report.json`:
  1. Uses `data/stage59/` (`OfficialEnvS59`: fixed Fetch Euler `R_x@R_y@R_z`, Fetch world-frame obj vel,
     FetchSlide programmatic `1/4` scale, PushT sum reward, strict termination masks, CW official `skip_frame=10`).
  2. Strict `valid_step_fut` masking in ALL training losses AND ALL `R²/RMSE` metrics (`0` post-termination scored!).
  3. Fixed `baseline_oracle_no_act` averaging strictly over scored branches `k in {1, 2, 3}` (masked by `valid_step_fut`).
  4. Complete per-domain H1/H5 Passive & All-Entity `RMSE`/`R²` + GT/Pred RMS (scaled & per-domain physical `cm`/`px`,
     NEVER averaging `cm` and `px` across domains!).
  5. Exact single-factor ablations: `ab_v83_no_delta` & `ab_v83_no_switch` keep `exo_mode='neural'` to isolate single
     factors vs `whatif_v83_full`; `whatif_v83_no_exo` isolates exo residual vs `whatif_v83_full` with `0.0` shared-init
     diff AND verified identical `batch_sequence_sha256` & `tf_h_sha256` across all 5000 steps!
  6. 100% FULL-TEST-SET (`256/256` roots × 8 domains = `2,048` roots) 18D graph-zeroing hook, `PROPRIO` Slot-6
     ablation (`1,792` roots), AND BOTH true simulator `gt_contact_fut` AUROC/AP and motion-proxy AUROC/AP!
  7. Paper-aligned JEPA baselines (`PaperAlignedJEPAS59`) with per-dimension train action standardization +
     `grad_clip=0.5` + `valid_step_fut` hygiene + `WhatIf-v8.1` ref retrained on `data/stage59/` to isolate
     dataset-fix vs architecture gains cleanly!
"""
import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score, roc_auc_score

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage57.official_envs_s57 import (
    BLOCK_FLAT_DIM_S57,
    BLOCK_STEPS_S57,
    PROPRIO_DIM_S57,
    STATE_DIM_S57,
)
from whatif.stage57.train_and_eval_s57 import (
    MUJOCO_PUSHT_DOMS,
    _geodesic_deg_from_rot6 as _rot6_geodesic_deg,
    _r2_flat,
    _rmse_flat,
)


def _rms_flat(t):
    return float(t.float().reshape(-1).pow(2).mean().sqrt().item())
from whatif.stage57.whatif_v8_s57 import PureNeuralSCMWhatIfV8, compute_whatif_v8_loss
from whatif.stage59.collect_official_s59 import DATA_S59
from whatif.stage59.fork_jepa_s59 import (
    OfficialLeWMSIGReg,
    PaperAlignedJEPAS59,
    PostHocStateReadoutS55,
    compute_paper_aligned_jepa_loss_s59,
    decode_rollout_with_readout_s59,
    flatten_action_block,
)
from whatif.stage59.official_envs_s59 import (
    BLOCK_STEPS_S59,
    GOAL_TOL_PHYS_S59,
    OFFICIAL_SPEC_S59,
    OfficialEnvS59,
    official_obs_to_pure_graph_torch_s59,
)
from whatif.stage59.planner_s59 import (
    ForkJEPAAlignedCEMS59,
    Stage59GoalStateAdapter,
    evaluate_cem_goal_state_s59,
)
from whatif.stage59.whatif_v83_s59 import PureNeuralSCMWhatIfV83, compute_whatif_v83_loss

RES_S59 = ROOT / 'results/stage59'
N_DOMS = len(OFFICIAL_DOMAINS_S54)

# Strictly single-factor Stage 59 configurations:
#   - `no_exo` vs `full` differs ONLY in `exo_mode` (16 `neural_exo_*` keys!)
#   - `ab_v83_no_delta` vs `full` differs ONLY in `use_delta_msg` (`exo_mode='neural'` kept!)
#   - `ab_v83_no_switch` vs `full` differs ONLY in `use_switch_msg` (`exo_mode='neural'` kept!)
#   - `whatif_v81_s59ref` isolates Stage 57 architecture on Stage 59 data!
WHATIF_CONFIGS_S59 = {
    'whatif_v83_full':     dict(width=160, edge_dim=256, n_hops=2, substep_clip=4.5, exo_mode='neural', use_graph=True,  use_delta_msg=True,  use_switch_msg=True,  use_recurrent_mem=True, use_inv_act=True, dropout=0.01, arch_ver='v8.3'),
    'whatif_v83_no_exo':   dict(width=160, edge_dim=256, n_hops=2, substep_clip=4.5, exo_mode='none',   use_graph=True,  use_delta_msg=True,  use_switch_msg=True,  use_recurrent_mem=True, use_inv_act=True, dropout=0.01, arch_ver='v8.3'),
    'ab_v83_no_delta':     dict(width=160, edge_dim=256, n_hops=2, substep_clip=4.5, exo_mode='neural', use_graph=True,  use_delta_msg=False, use_switch_msg=True,  use_recurrent_mem=True, use_inv_act=True, dropout=0.01, arch_ver='v8.3'),
    'ab_v83_no_switch':    dict(width=160, edge_dim=256, n_hops=2, substep_clip=4.5, exo_mode='neural', use_graph=True,  use_delta_msg=True,  use_switch_msg=False, use_recurrent_mem=True, use_inv_act=True, dropout=0.01, arch_ver='v8.3'),
    'whatif_v83_no_graph': dict(width=160, edge_dim=256, n_hops=2, substep_clip=4.5, exo_mode='none',   use_graph=False, use_delta_msg=False, use_switch_msg=False, use_recurrent_mem=True, use_inv_act=True, dropout=0.01, arch_ver='v8.3'),
    'whatif_v81_s59ref':   dict(width=128, edge_dim=256, n_hops=2, exo_mode='neural', use_graph=True,  use_delta_msg=True,  use_switch_msg=True,  use_recurrent_mem=True, use_inv_act=True, arch_ver='v8.1'),
}

JEPA_CONFIGS_S59 = {
    'lewm_s59':                 dict(use_fork=False, with_lookback=False, lam_sig=0.09, lam_fork=0.00, lam_look=0.0),
    'fork_jepa_s59_forks_only': dict(use_fork=True,  with_lookback=False, lam_sig=0.09, lam_fork=0.01, lam_look=0.0),
    'fork_jepa_s59':            dict(use_fork=True,  with_lookback=True,  lam_sig=0.09, lam_fork=0.01, lam_look=1.0),
}

WHATIF_GPU_KEYS_S59 = (
    'ent_hist', 'pro_hist', 'act_hist_node', 'hist_valid', 'a_node_seq',
    'ent_fut', 'pro_fut', 'valid_step_fut', 'role', 'parts', 'part_mask', 'domain_id',
)
JEPA_GPU_KEYS_S59 = (
    'obs_hist', 'act_hist_raw', 'a_raw_seq', 'obs_fut', 'valid_step_fut', 'obs_mask', 'domain_id',
)


def load_split_all8_s59(split='train'):
    return {dom: torch.load(DATA_S59 / f'{dom}_{split}.pt', map_location='cpu', weights_only=False) for dom in OFFICIAL_DOMAINS_S54}


def stage_split_on_gpu_s59(split_data, keys, device):
    return {dom: {k: d[k].to(device, non_blocking=True) for k in keys if k in d} for dom, d in split_data.items()}


def _build_contact_indices_s59(train_data):
    """Identify train roots with non-trivial passive-object H1 motion (strictly from train split observables!)."""
    out = {}
    for dom, d in train_data.items():
        is_obj = (d['role'][0, :, 0] > 0.5)
        x0 = d['ent_hist'][:, 2, is_obj, :3].float()
        xf = d['ent_fut'][:, :, 0, is_obj, :3].float()
        disp = (xf - x0[:, None]).norm(dim=-1).amax(dim=(1, 2))
        eff = (xf[:, 1] - xf[:, 2]).norm(dim=-1).amax(dim=-1)
        idx = torch.nonzero((disp > 0.025) | (eff > 0.020), as_tuple=False).squeeze(-1).numpy()
        out[dom] = idx if len(idx) >= 32 else np.arange(len(disp))
    return out


def sample_balanced_batch_s59(split_data, bs_per_dom, device, contact_idx=None, contact_prob=0.60,
                              torch_gen=None, hasher=None):
    parts = []
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        n = int(d['domain_id'].size(0))
        if contact_idx is not None and dom in contact_idx and float(contact_prob) > 0.0:
            n_c = int(round(bs_per_dom * float(contact_prob)))
            n_u = bs_per_dom - n_c
            c_pool = contact_idx[dom]
            i_c = c_pool[torch.randint(0, int(c_pool.size(0)), (n_c,), generator=torch_gen, device=device)]
            i_u = torch.randint(0, n, (n_u,), generator=torch_gen, device=device)
            idx = torch.cat([i_c, i_u], dim=0)
        else:
            idx = torch.randint(0, n, (bs_per_dom,), generator=torch_gen, device=device)
        if hasher is not None:
            hasher.update(idx.detach().cpu().numpy().astype(np.int32).tobytes())
        parts.append({k: v[idx] for k, v in d.items()})
    return {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0].keys()}


def compute_train_norm_stats_whatif_s59(train_data):
    """Strictly train-only valid-masked per-domain normalization stats for WhatIf-v8.3 / v8.1."""
    pro_mean = torch.zeros(N_DOMS, PROPRIO_DIM_S57)
    pro_std = torch.ones(N_DOMS, PROPRIO_DIM_S57)
    scale_ctrl = torch.ones(N_DOMS, STATE_DIM_S57)
    scale_dyn = torch.ones(N_DOMS, STATE_DIM_S57)
    scale_eff_ctrl = torch.ones(N_DOMS, STATE_DIM_S57)
    scale_eff_dyn = torch.ones(N_DOMS, STATE_DIM_S57)
    ch_mask_ctrl = torch.ones(N_DOMS, STATE_DIM_S57)
    ch_mask_dyn = torch.ones(N_DOMS, STATE_DIM_S57)

    for dom in OFFICIAL_DOMAINS_S54:
        di = DOMAIN_TO_ID[dom]
        d = train_data[dom]
        role = d['role']
        vs = d['valid_step_fut'] > 0.5  # (N, 4, 5)
        if float(role[0, 6, 3].item()) > 0.5:
            pf = torch.cat([d['pro_hist'].reshape(-1, PROPRIO_DIM_S57), d['pro_fut'][vs].reshape(-1, PROPRIO_DIM_S57)], dim=0).float()
            pro_mean[di] = pf.mean(dim=0)
            pro_std[di] = pf.std(dim=0, unbiased=False).clamp_min(0.05)

        is_obj = (role[0, :, 0] > 0.5)
        is_ee = (role[0, :, 1] > 0.5)
        x0 = d['ent_hist'][:, 2:3, None, :, :]
        xf = d['ent_fut']
        dx_abs = (xf - x0).float()[vs]  # (M, 7, 18)
        vp12 = vs[:, 1] & vs[:, 2]
        vp23 = vs[:, 2] & vs[:, 3]
        dx_pair = torch.cat([(xf[:, 1] - xf[:, 2]).float()[vp12], (xf[:, 2] - xf[:, 3]).float()[vp23]], dim=0)
        comb = torch.cat([dx_abs, dx_pair], dim=0)

        if is_ee.any():
            rms_c = comb[:, is_ee, :].pow(2).mean(dim=(0, 1)).sqrt()
            rms_ec = dx_pair[:, is_ee, :].pow(2).mean(dim=(0, 1)).sqrt()
            ch_mask_ctrl[di] = (rms_c > 1e-4).float()
            scale_ctrl[di] = rms_c.clamp(0.08, 25.0)
            scale_eff_ctrl[di] = rms_ec.clamp(0.06, 25.0)
        if is_obj.any():
            rms_d = comb[:, is_obj, :].pow(2).mean(dim=(0, 1)).sqrt()
            rms_ed = dx_pair[:, is_obj, :].pow(2).mean(dim=(0, 1)).sqrt()
            ch_mask_dyn[di] = (rms_d > 1e-4).float()
            scale_dyn[di] = rms_d.clamp(0.05, 25.0)
            scale_eff_dyn[di] = rms_ed.clamp(0.04, 25.0)

    return pro_mean, pro_std, scale_ctrl, scale_dyn, ch_mask_ctrl, ch_mask_dyn, scale_eff_ctrl, scale_eff_dyn


def compute_train_norms_jepa_s59(train_data):
    """Strictly train-only valid-masked `obs_mean/std` AND per-dim `act_mean/std/mask` for PaperAlignedJEPAS59!"""
    obs_mean = torch.zeros(N_DOMS, 84)
    obs_std = torch.ones(N_DOMS, 84)
    act_mean = torch.zeros(N_DOMS, BLOCK_FLAT_DIM_S57)
    act_std = torch.ones(N_DOMS, BLOCK_FLAT_DIM_S57)
    act_mask = torch.zeros(N_DOMS, BLOCK_FLAT_DIM_S57)

    for dom in OFFICIAL_DOMAINS_S54:
        di = DOMAIN_TO_ID[dom]
        d = train_data[dom]
        vs = d['valid_step_fut'] > 0.5
        o_all = torch.cat([d['obs_hist'].reshape(-1, 84), d['obs_fut'][vs].reshape(-1, 84)], dim=0).float()
        om = d['obs_mask'][0] > 0.5
        obs_mean[di, om] = o_all[:, om].mean(dim=0)
        obs_std[di, om] = o_all[:, om].std(dim=0, unbiased=False).clamp_min(1e-2)

        a_flat = flatten_action_block(d['a_raw_seq']).float()[vs]  # (M, 45)
        am = flatten_action_block(d['act_block_mask'][0]).float() > 0.5
        act_mask[di, am] = 1.0
        act_mean[di, am] = a_flat[:, am].mean(dim=0)
        act_std[di, am] = a_flat[:, am].std(dim=0, unbiased=False).clamp_min(0.10)

    return obs_mean, obs_std, act_mean, act_std, act_mask


def _compute_metrics_from_predictions_s59(model_kind, split_data, pred_map):
    """Bug-Fixed Decoupled 3D Evaluation (`valid_step_fut`-masked, exact programmatic FetchSlide `1/4`, GT/Pred RMS, GT Contact AUROC)."""
    per_domain = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        y_pred_pose, y_pred_pro, ep_opt = pred_map[dom]
        y_true_pose = d['ent_fut'].float()       # (N, 4, 5, 7, 18)
        y_true_pro = d['pro_fut'].float()        # (N, 4, 5, 24)
        x0 = d['ent_hist'][:, 2].float()         # (N, 7, 18)
        p0 = d['pro_hist'][:, 2].float()         # (N, 24)
        vs = (d['valid_step_fut'] > 0.5)         # (N, 4, 5)
        gt_c = d.get('gt_contact_fut', None)     # (N, 4, 5, 7, 7)

        role = d['role'][0]
        is_obj = (role[:, 0] > 0.5)
        is_ee = (role[:, 1] > 0.5)
        is_all = is_obj | is_ee
        has_pro = bool(float(role[6, 3].item()) > 0.5)
        has_vel = dom not in ('pusht', 'ogbench_single', 'ogbench_double')

        spec = GOAL_TOL_PHYS_S59[dom]
        phys_mul = float(spec['scale_to_phys']) * (100.0 if spec['unit'] == 'm' else 1.0)
        phys_unit = 'cm' if spec['unit'] == 'm' else str(spec['unit'])

        dom_out = {}
        for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
            # Strictly filter valid branches `k in {1, 2, 3}` and valid pairs `(1,2), (2,3)` & `(0,1)`!
            v_b123 = vs[:, 1:4, h_idx]                     # (N, 3)
            v_p12 = vs[:, 1, h_idx] & vs[:, 2, h_idx]      # (N,)
            v_p23 = vs[:, 2, h_idx] & vs[:, 3, h_idx]      # (N,)
            v_p01 = vs[:, 0, h_idx] & vs[:, 1, h_idx]      # (N,)

            # Direct displacement `p_{t+h} - p_t` over valid scored branches `k=1,2,3`
            yp_b = y_pred_pose[:, 1:4, h_idx][v_b123]      # (M_b, 7, 18)
            yt_b = y_true_pose[:, 1:4, h_idx][v_b123]
            x0_b = x0[:, None].expand(-1, 3, -1, -1)[v_b123]

            dp_pred_obj = yp_b[:, is_obj, :3] - x0_b[:, is_obj, :3]
            dp_true_obj = yt_b[:, is_obj, :3] - x0_b[:, is_obj, :3]
            dp_pred_all = yp_b[:, is_all, :3] - x0_b[:, is_all, :3]
            dp_true_all = yt_b[:, is_all, :3] - x0_b[:, is_all, :3]
            dp_pred_rob = yp_b[:, is_ee, :3] - x0_b[:, is_ee, :3]
            dp_true_rob = yt_b[:, is_ee, :3] - x0_b[:, is_ee, :3]

            # Counterfactual action-effect pairs `(1,2)` and `(2,3)` over valid pairs ONLY
            ep_p_obj = torch.cat([
                (y_pred_pose[:, 1, h_idx] - y_pred_pose[:, 2, h_idx])[v_p12][:, is_obj, :3],
                (y_pred_pose[:, 2, h_idx] - y_pred_pose[:, 3, h_idx])[v_p23][:, is_obj, :3],
            ], dim=0)
            ep_t_obj = torch.cat([
                (y_true_pose[:, 1, h_idx] - y_true_pose[:, 2, h_idx])[v_p12][:, is_obj, :3],
                (y_true_pose[:, 2, h_idx] - y_true_pose[:, 3, h_idx])[v_p23][:, is_obj, :3],
            ], dim=0)
            ep_p_all = torch.cat([
                (y_pred_pose[:, 1, h_idx] - y_pred_pose[:, 2, h_idx])[v_p12][:, is_all, :3],
                (y_pred_pose[:, 2, h_idx] - y_pred_pose[:, 3, h_idx])[v_p23][:, is_all, :3],
            ], dim=0)
            ep_t_all = torch.cat([
                (y_true_pose[:, 1, h_idx] - y_true_pose[:, 2, h_idx])[v_p12][:, is_all, :3],
                (y_true_pose[:, 2, h_idx] - y_true_pose[:, 3, h_idx])[v_p23][:, is_all, :3],
            ], dim=0)
            ep_p_rob = torch.cat([
                (y_pred_pose[:, 1, h_idx] - y_pred_pose[:, 2, h_idx])[v_p12][:, is_ee, :3],
                (y_pred_pose[:, 2, h_idx] - y_pred_pose[:, 3, h_idx])[v_p23][:, is_ee, :3],
            ], dim=0)
            ep_t_rob = torch.cat([
                (y_true_pose[:, 1, h_idx] - y_true_pose[:, 2, h_idx])[v_p12][:, is_ee, :3],
                (y_true_pose[:, 2, h_idx] - y_true_pose[:, 3, h_idx])[v_p23][:, is_ee, :3],
            ], dim=0)

            f01_p_obj = (y_pred_pose[:, 0, h_idx] - y_pred_pose[:, 1, h_idx])[v_p01][:, is_obj, :3]
            f01_t_obj = (y_true_pose[:, 0, h_idx] - y_true_pose[:, 1, h_idx])[v_p01][:, is_obj, :3]

            # Contact vs non-contact subsets (motion threshold `> 0.02` vs `< 0.005` scaled units)
            t_eff_mag = ep_t_obj.norm(dim=-1)
            m_ct_eff = t_eff_mag > 0.02
            m_nc_eff = t_eff_mag < 0.005
            t_disp_mag = dp_true_obj.norm(dim=-1)
            m_ct_disp = t_disp_mag > 0.02

            p_eff_rmse = _rmse_flat(ep_p_obj, ep_t_obj)
            p_eff_gt_rms = _rms_flat(ep_t_obj)
            p_eff_pred_rms = _rms_flat(ep_p_obj)
            p_disp_rmse = _rmse_flat(dp_pred_obj, dp_true_obj)
            p_disp_gt_rms = _rms_flat(dp_true_obj)
            p_disp_pred_rms = _rms_flat(dp_pred_obj)

            a_eff_rmse = _rmse_flat(ep_p_all, ep_t_all)
            a_eff_gt_rms = _rms_flat(ep_t_all)
            a_eff_pred_rms = _rms_flat(ep_p_all)
            a_disp_rmse = _rmse_flat(dp_pred_all, dp_true_all)
            a_disp_gt_rms = _rms_flat(dp_true_all)
            a_disp_pred_rms = _rms_flat(dp_pred_all)

            ct_rmse = _rmse_flat(ep_p_obj[m_nc_eff], ep_t_obj[m_nc_eff]) if m_nc_eff.any() else 0.0
            amp_ratio = float(p_eff_pred_rms / max(p_eff_gt_rms, 1e-6))

            # Auxiliary: Rotation, Velocity, Proprioception
            r_p_eff = torch.cat([
                (y_pred_pose[:, 1, h_idx] - y_pred_pose[:, 2, h_idx])[v_p12][:, is_obj, 3:9],
                (y_pred_pose[:, 2, h_idx] - y_pred_pose[:, 3, h_idx])[v_p23][:, is_obj, 3:9],
            ], dim=0)
            r_t_eff = torch.cat([
                (y_true_pose[:, 1, h_idx] - y_true_pose[:, 2, h_idx])[v_p12][:, is_obj, 3:9],
                (y_true_pose[:, 2, h_idx] - y_true_pose[:, 3, h_idx])[v_p23][:, is_obj, 3:9],
            ], dim=0)
            rot_deg = _rot6_geodesic_deg(yp_b[:, is_obj, 3:9], yt_b[:, is_obj, 3:9])

            if has_vel:
                v_p_eff = torch.cat([
                    (y_pred_pose[:, 1, h_idx] - y_pred_pose[:, 2, h_idx])[v_p12][:, is_obj, 9:12],
                    (y_pred_pose[:, 2, h_idx] - y_pred_pose[:, 3, h_idx])[v_p23][:, is_obj, 9:12],
                ], dim=0)
                v_t_eff = torch.cat([
                    (y_true_pose[:, 1, h_idx] - y_true_pose[:, 2, h_idx])[v_p12][:, is_obj, 9:12],
                    (y_true_pose[:, 2, h_idx] - y_true_pose[:, 3, h_idx])[v_p23][:, is_obj, 9:12],
                ], dim=0)
                vel_eff_r2 = _r2_flat(v_p_eff, v_t_eff)
                vel_eff_rmse = _rmse_flat(v_p_eff, v_t_eff)
                vel_disp_r2 = _r2_flat(yp_b[:, is_obj, 9:12] - x0_b[:, is_obj, 9:12], yt_b[:, is_obj, 9:12] - x0_b[:, is_obj, 9:12])
                vel_disp_rmse = _rmse_flat(yp_b[:, is_obj, 9:12], yt_b[:, is_obj, 9:12])
            else:
                vel_eff_r2 = vel_eff_rmse = vel_disp_r2 = vel_disp_rmse = float('nan')

            if has_pro:
                pp_b = y_pred_pro[:, 1:4, h_idx][v_b123]
                pt_b = y_true_pro[:, 1:4, h_idx][v_b123]
                p0_b = p0[:, None].expand(-1, 3, -1)[v_b123]
                pro_disp_r2 = _r2_flat(pp_b - p0_b, pt_b - p0_b)
                pp_eff = torch.cat([
                    (y_pred_pro[:, 1, h_idx] - y_pred_pro[:, 2, h_idx])[v_p12],
                    (y_pred_pro[:, 2, h_idx] - y_pred_pro[:, 3, h_idx])[v_p23],
                ], dim=0)
                pt_eff = torch.cat([
                    (y_true_pro[:, 1, h_idx] - y_true_pro[:, 2, h_idx])[v_p12],
                    (y_true_pro[:, 2, h_idx] - y_true_pro[:, 3, h_idx])[v_p23],
                ], dim=0)
                pro_eff_r2 = _r2_flat(pp_eff, pt_eff)
            else:
                pro_disp_r2 = pro_eff_r2 = float('nan')

            # Causal Graph Evaluation: BOTH True Simulator Ground-Truth Contact AUROC/AP AND Motion Proxy AUROC/AP!
            gp_out = None
            if ep_opt is not None:
                ep_b = ep_opt[:, 1:4, h_idx][v_b123]  # (M_b, 7, 7)
                obj_idx = torch.nonzero(is_obj, as_tuple=False).squeeze(-1)
                ee_idx = torch.nonzero(is_ee, as_tuple=False).squeeze(-1)
                pro_idx = torch.nonzero(role[:, 3] > 0.5, as_tuple=False).squeeze(-1)

                # Per-(sample, obj) max incoming `EE -> OBJ` learned gate probability
                ep_ee_obj_mat = ep_b[:, obj_idx][:, :, ee_idx]              # (M_b, n_obj, n_ee)
                ep_ee_obj_max = ep_ee_obj_mat.amax(dim=-1)                  # (M_b, n_obj)
                ep_ee_obj_mean = ep_ee_obj_mat.mean(dim=-1)

                # Motion-derived proxy labels (object moved > 0.02 scaled units)
                mot_lbl = (t_disp_mag > 0.02).reshape(-1).numpy().astype(np.int32)
                scores_obj = ep_ee_obj_max.reshape(-1).numpy()
                if mot_lbl.min() < mot_lbl.max():
                    mot_auc = float(roc_auc_score(mot_lbl, scores_obj))
                    mot_ap = float(average_precision_score(mot_lbl, scores_obj))
                else:
                    mot_auc = mot_ap = float('nan')
                ep_c_mot = float(ep_ee_obj_max[t_disp_mag > 0.02].mean().item()) if (t_disp_mag > 0.02).any() else 0.0
                ep_nc_mot = float(ep_ee_obj_max[t_disp_mag <= 0.02].mean().item()) if (t_disp_mag <= 0.02).any() else 0.0

                # TRUE SIMULATOR CONTACT LABELS (exact per-edge `EE -> OBJ` from MuJoCo / Pymunk / PyBullet!)
                gt_edge_auc = gt_edge_ap = gt_obj_auc = gt_obj_ap = float('nan')
                ep_c_gt = ep_nc_gt = gt_ratio = float('nan')
                if gt_c is not None:
                    gtc_b = gt_c[:, 1:4, h_idx][v_b123]                     # (M_b, 7, 7)
                    gtc_ee_obj = (gtc_b[:, obj_idx][:, :, ee_idx] > 0.5)    # (M_b, n_obj, n_ee)
                    y_edge = gtc_ee_obj.reshape(-1).numpy().astype(np.int32)
                    s_edge = ep_ee_obj_mat.reshape(-1).numpy()
                    if y_edge.min() < y_edge.max():
                        gt_edge_auc = float(roc_auc_score(y_edge, s_edge))
                        gt_edge_ap = float(average_precision_score(y_edge, s_edge))
                    y_obj = gtc_ee_obj.any(dim=-1).reshape(-1).numpy().astype(np.int32)
                    if y_obj.min() < y_obj.max():
                        gt_obj_auc = float(roc_auc_score(y_obj, scores_obj))
                        gt_obj_ap = float(average_precision_score(y_obj, scores_obj))
                    ep_c_gt = float(ep_ee_obj_mat[gtc_ee_obj].mean().item()) if gtc_ee_obj.any() else 0.0
                    ep_nc_gt = float(ep_ee_obj_mat[~gtc_ee_obj].mean().item()) if (~gtc_ee_obj).any() else 0.0
                    gt_ratio = float(ep_c_gt / max(ep_nc_gt, 1e-4))

                ep_pro_obj = float(ep_b[:, obj_idx][:, :, pro_idx].max().item()) if len(pro_idx) > 0 else 0.0
                ep_obj_pro = float(ep_b[:, pro_idx][:, :, obj_idx].max().item()) if len(pro_idx) > 0 else 0.0
                ep_pro_ee = float(ep_b[:, ee_idx][:, :, pro_idx].mean().item()) if len(pro_idx) > 0 else 0.0
                gp_out = dict(
                    ep_ee_to_obj=float(ep_ee_obj_mean.mean().item()),
                    ep_ee_to_obj_contact_motion=ep_c_mot,
                    ep_ee_to_obj_noncontact_motion=ep_nc_mot,
                    ep_contact_ratio_motion=float(ep_c_mot / max(ep_nc_mot, 1e-4)),
                    motion_proxy_auroc=mot_auc,
                    motion_proxy_ap=mot_ap,
                    ep_ee_to_obj_contact_gt_sim=ep_c_gt,
                    ep_ee_to_obj_noncontact_gt_sim=ep_nc_gt,
                    ep_contact_ratio_gt_sim=gt_ratio,
                    gt_sim_edge_auroc=gt_edge_auc,
                    gt_sim_edge_ap=gt_edge_ap,
                    gt_sim_obj_auroc=gt_obj_auc,
                    gt_sim_obj_ap=gt_obj_ap,
                    ep_pro_to_ee=ep_pro_ee,
                    ep_pro_to_obj=ep_pro_obj,
                    ep_obj_to_pro=ep_obj_pro,
                )

            dom_out[h_tag] = dict(
                n_valid_branches=int(v_b123.sum().item()),
                n_valid_pairs=int(v_p12.sum().item() + v_p23.sum().item()),
                phys_unit=phys_unit,
                # Family A: Passive 3D Counterfactual Action-Effect Difference
                Passive_PosEff_R2=_r2_flat(ep_p_obj, ep_t_obj),
                Passive_PosEff_RMSE=p_eff_rmse,
                Passive_PosEff_RMSE_phys=p_eff_rmse * phys_mul,
                Passive_PosEff_GT_RMS=p_eff_gt_rms,
                Passive_PosEff_Pred_RMS=p_eff_pred_rms,
                Passive_PosEff_GT_RMS_phys=p_eff_gt_rms * phys_mul,
                Passive_PosEff_Pred_RMS_phys=p_eff_pred_rms * phys_mul,
                Passive_PosEff_nRMSE=float(p_eff_rmse / max(p_eff_gt_rms, 1e-6)),
                Passive_ContactPosEff_R2=_r2_flat(ep_p_obj[m_ct_eff], ep_t_obj[m_ct_eff]) if m_ct_eff.any() else float('nan'),
                Passive_PosAmpRatio=amp_ratio,
                Passive_PosCT_RMSE=ct_rmse,
                Passive_PosCT_RMSE_phys=ct_rmse * phys_mul,
                Fork01_Passive_PosEff_R2=_r2_flat(f01_p_obj, f01_t_obj),
                # Family B: Passive 3D Direct Displacement Prediction
                Passive_PosDisp_R2=_r2_flat(dp_pred_obj, dp_true_obj),
                Passive_PosDisp_RMSE=p_disp_rmse,
                Passive_PosDisp_RMSE_phys=p_disp_rmse * phys_mul,
                Passive_PosDisp_GT_RMS=p_disp_gt_rms,
                Passive_PosDisp_Pred_RMS=p_disp_pred_rms,
                Passive_PosDisp_GT_RMS_phys=p_disp_gt_rms * phys_mul,
                Passive_PosDisp_Pred_RMS_phys=p_disp_pred_rms * phys_mul,
                Passive_ContactPosDisp_R2=_r2_flat(dp_pred_obj[m_ct_disp], dp_true_obj[m_ct_disp]) if m_ct_disp.any() else float('nan'),
                # All-Entities (EE + OBJ) BOTH Families
                All_PosEff_R2=_r2_flat(ep_p_all, ep_t_all),
                All_PosEff_RMSE=a_eff_rmse,
                All_PosEff_RMSE_phys=a_eff_rmse * phys_mul,
                All_PosEff_GT_RMS_phys=a_eff_gt_rms * phys_mul,
                All_PosEff_Pred_RMS_phys=a_eff_pred_rms * phys_mul,
                All_PosDisp_R2=_r2_flat(dp_pred_all, dp_true_all),
                All_PosDisp_RMSE=a_disp_rmse,
                All_PosDisp_RMSE_phys=a_disp_rmse * phys_mul,
                All_PosDisp_GT_RMS_phys=a_disp_gt_rms * phys_mul,
                All_PosDisp_Pred_RMS_phys=a_disp_pred_rms * phys_mul,
                Robot_PosEff_R2=_r2_flat(ep_p_rob, ep_t_rob),
                Robot_PosDisp_R2=_r2_flat(dp_pred_rob, dp_true_rob),
                # Auxiliary (strictly separated from primary 3D pos!)
                Passive_RotEff_R2=_r2_flat(r_p_eff, r_t_eff),
                Passive_RotErr_deg=rot_deg,
                Passive_VelEff_R2=vel_eff_r2,
                Passive_VelEff_RMSE=vel_eff_rmse,
                Passive_VelDisp_R2=vel_disp_r2,
                Passive_VelDisp_RMSE=vel_disp_rmse,
                Proprio_Disp_R2=pro_disp_r2,
                Proprio_Eff_R2=pro_eff_r2,
                graph_proxy=gp_out,
            )
        per_domain[dom] = dom_out

    # Aggregate ONLY dimensionless / scaled metrics across domains — NEVER average `cm` and `px` physical units!
    skip_agg = {'phys_unit', 'graph_proxy'}
    def _agg(dom_list):
        out_s = {}
        for h_tag in ('H1', 'H5'):
            s = {}
            sample_d = per_domain[dom_list[0]][h_tag]
            for k in sample_d.keys():
                if k in skip_agg or k.endswith('_phys'):
                    continue
                vals = [per_domain[dom][h_tag][k] for dom in dom_list]
                vals = [v for v in vals if isinstance(v, (int, float)) and not math.isnan(v)]
                s[k] = float(np.mean(vals)) if vals else float('nan')
            if sample_d['graph_proxy'] is not None:
                gp = {}
                for gk in sample_d['graph_proxy'].keys():
                    vals = [per_domain[dom][h_tag]['graph_proxy'][gk] for dom in dom_list]
                    vals = [v for v in vals if isinstance(v, (int, float)) and not math.isnan(v)]
                    gp[gk] = float(np.mean(vals)) if vals else float('nan')
                s['graph_proxy'] = gp
            out_s[h_tag] = s
        return out_s

    return dict(
        model=model_kind,
        summary=_agg(OFFICIAL_DOMAINS_S54),
        summary_mujoco_pusht5=_agg(MUJOCO_PUSHT_DOMS),
        per_domain=per_domain,
    )


@torch.no_grad()
def evaluate_analytical_baselines_s59(split_data):
    """Fixed analytical reference baselines (`baseline_identity_x0` & FIXED `baseline_oracle_no_act` over scored branches `1..3`!)."""
    pred_id, pred_noact = {}, {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        x0 = d['ent_hist'][:, 2:3, None, :, :].expand_as(d['ent_fut']).float()
        p0 = d['pro_hist'][:, 2:3, None, :].expand_as(d['pro_fut']).float()
        pred_id[dom] = (x0, p0, None)

        # FIXED (Codex Audit Item 5): conditional mean strictly over VALID SCORED BRANCHES `k in {1, 2, 3}`!
        vs123 = d['valid_step_fut'][:, 1:4].float()               # (N, 3, 5)
        w = vs123 / vs123.sum(dim=1, keepdim=True).clamp_min(1.0) # (N, 3, 5)
        x_mean = (d['ent_fut'][:, 1:4].float() * w[:, :, :, None, None]).sum(dim=1, keepdim=True).expand_as(d['ent_fut'])
        p_mean = (d['pro_fut'][:, 1:4].float() * w[:, :, :, None]).sum(dim=1, keepdim=True).expand_as(d['pro_fut'])
        pred_noact[dom] = (x_mean, p_mean, None)

    return dict(
        baseline_identity_x0=_compute_metrics_from_predictions_s59('baseline_identity_x0', split_data, pred_id),
        baseline_oracle_no_act=_compute_metrics_from_predictions_s59('baseline_oracle_no_act', split_data, pred_noact),
    )


@torch.no_grad()
def evaluate_model_decomposed_s59(model_kind, model, split_data, device, readout_head=None, cf_jepa_prosp=False, bs=64):
    model.eval()
    if readout_head is not None:
        readout_head.eval()
    is_whatif = model_kind.startswith('whatif_') or model_kind.startswith('ab_')
    pred_map = {}

    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        n = len(d['domain_id'])
        preds_pose, preds_pro, ep_all = [], [], []
        for lo in range(0, n, bs):
            hi = min(n, lo + bs)
            b = {k: v[lo:hi].to(device) for k, v in d.items() if k != 'gt_contact_fut'}
            if is_whatif:
                exo_w = 1.0 if model.exo_mode == 'neural' else 0.0
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    out = model.forward_batch(b, gate_soft=0.25, exo_weight=exo_w, return_inv=False)
                preds_pose.append(out['pose'].float().cpu())
                preds_pro.append(out['proprio'].float().cpu())
                ep_all.append(out['e_prob'].float().cpu())
            else:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    o_pred = decode_rollout_with_readout_s59(
                        model, readout_head, b['obs_hist'], b['act_hist_raw'],
                        b['a_raw_seq'], b['obs_mask'], b['domain_id'], hist_valid=b['hist_valid'],
                    )['obs_seq'].float()
                    if cf_jepa_prosp:
                        # Prospective factual residual correction at t (explicitly note: cancels in k1-k2 differences!)
                        o_prev = torch.cat([torch.zeros_like(b['obs_hist'][:, 0:1]), b['obs_hist'][:, 0:2]], dim=1)
                        a_prev = torch.cat([torch.zeros_like(b['act_hist_raw'][:, 0:1]), b['act_hist_raw'][:, 0:1]], dim=1)
                        hv_prev = torch.cat([torch.zeros_like(b['hist_valid'][:, 0:1]), b['hist_valid'][:, 0:2]], dim=1)
                        hv_prev[:, -1] = 1.0
                        a_last = b['act_hist_raw'][:, 1:2, None, :, :]
                        o_hat_t = decode_rollout_with_readout_s59(
                            model, readout_head, o_prev, a_prev, a_last, b['obs_mask'], b['domain_id'], hist_valid=hv_prev,
                        )['obs_seq'][:, 0, 0].float()
                        res_o = (b['obs_hist'][:, 2].float() - o_hat_t) * b['hist_valid'][:, 1:2].float() * b['obs_mask'].float()
                        o_pred = o_pred + res_o[:, None, None, :]
                x_p, p_p = official_obs_to_pure_graph_torch_s59(dom, o_pred)
                preds_pose.append(x_p.cpu())
                preds_pro.append(p_p.cpu())
        pred_map[dom] = (
            torch.cat(preds_pose, dim=0),
            torch.cat(preds_pro, dim=0),
            torch.cat(ep_all, dim=0) if ep_all else None,
        )
    return _compute_metrics_from_predictions_s59(model_kind, split_data, pred_map)


def load_model_s59(model_kind, device, load_readout=False):
    if model_kind in WHATIF_CONFIGS_S59:
        ckpt = torch.load(RES_S59 / f'wm_s59_{model_kind}.pt', map_location='cpu', weights_only=False)
        cfg = ckpt['config']
        if cfg['arch_ver'] == 'v8.3':
            m = PureNeuralSCMWhatIfV83(**cfg).to(device)
        else:
            m = PureNeuralSCMWhatIfV8(**cfg).to(device)
        m.load_state_dict(ckpt['model_state'], strict=True)
        m.eval()
        return m, None, ckpt
    base_k = 'lewm_s59' if model_kind == 'cf_jepa_s59' else model_kind
    ckpt = torch.load(RES_S59 / f'wm_s59_{base_k}.pt', map_location='cpu', weights_only=False)
    cfg = ckpt['config']
    m = PaperAlignedJEPAS59(act_block_dim=BLOCK_FLAT_DIM_S57, with_lookback=cfg['with_lookback']).to(device)
    m.load_state_dict(ckpt['model_state'], strict=True)
    m.eval()
    ro = None
    if load_readout and 'readout_state' in ckpt and ckpt['readout_state'] is not None:
        ro = PostHocStateReadoutS55().to(device)
        ro.load_state_dict(ckpt['readout_state'], strict=True)
        ro.eval()
    return m, ro, ckpt


def train_whatif_s59(variant, steps=4000, bs_per_dom=16, lr=1.8e-3, wd=3e-4, seed=5901, tf_k=1, huber_beta=2.5, device='cuda'):
    RES_S59.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    train_data = load_split_all8_s59('train')
    val_data = load_split_all8_s59('val')
    contact_idx_np = _build_contact_indices_s59(train_data)
    pro_m, pro_s, sc_c, sc_d, cm_c, cm_d, sc_ec, sc_ed = compute_train_norm_stats_whatif_s59(train_data)
    train_gpu = stage_split_on_gpu_s59(train_data, WHATIF_GPU_KEYS_S59, dev)
    contact_idx_gpu = {dom: torch.as_tensor(arr, device=dev, dtype=torch.long) for dom, arr in contact_idx_np.items()}
    del train_data

    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = WHATIF_CONFIGS_S59[variant]
    if cfg['arch_ver'] == 'v8.3':
        model = PureNeuralSCMWhatIfV83(**cfg).to(dev)
    else:
        model = PureNeuralSCMWhatIfV8(**cfg).to(dev)
    model.set_norm_stats(pro_m, pro_s, sc_c, sc_d, cm_c, cm_d, sc_ec, sc_ed)
    ema_model = copy.deepcopy(model).eval()

    batch_gen = torch.Generator(device=dev).manual_seed(seed + 10000)
    tf_rng = np.random.default_rng(seed + 20000)
    batch_hasher = hashlib.sha256()
    tf_hasher = hashlib.sha256()

    n_params = sum(p.numel() for p in model.parameters())
    print(f'=== Training {variant} ({cfg["arch_ver"]}, {n_params:,} params, steps={steps}, bs={bs_per_dom}/dom, tf_k={tf_k}, beta={huber_beta}, dev={dev}) ===', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    def _lr_mult(st):
        if st <= 200:
            return float(st) / 200.0
        prog = float(st - 200) / max(1.0, float(steps - 200))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    best_score = -1e9
    best_state = None
    best_step = 0
    t0 = time.monotonic()
    history = []

    for step in range(1, steps + 1):
        model.train()
        batch = sample_balanced_batch_s59(
            train_gpu, bs_per_dom, dev, contact_idx=contact_idx_gpu, contact_prob=0.60,
            torch_gen=batch_gen, hasher=batch_hasher,
        )
        tf_h = tf_rng.choice([1, 2, 3, 4], size=int(tf_k), replace=False).tolist() if tf_k > 0 else []
        tf_hasher.update(np.asarray(tf_h, dtype=np.int32).tobytes())
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            # Both v8.3 and v8.1 reference use strict `valid_step_fut`-masked loss (`tf_h=[]` when `tf_k=0`).
            loss, _ = compute_whatif_v83_loss(
                model, batch, step=step, total_steps=steps, tf_h_indices=tf_h, huber_beta=huber_beta, return_parts=True,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()

        ema_decay = min(0.995, 1.0 - 1.0 / max(5.0, float(step)))
        with torch.no_grad():
            for pe, pm in zip(ema_model.parameters(), model.parameters()):
                pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)

        if step in (500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, steps) or (step % 500 == 0):
            ev = evaluate_model_decomposed_s59(variant, ema_model, val_data, dev, bs=64)
            s1, s5 = ev['summary']['H1'], ev['summary']['H5']
            m1, m5 = ev['summary_mujoco_pusht5']['H1'], ev['summary_mujoco_pusht5']['H5']
            val_score = (
                0.35 * s1['Passive_PosEff_R2'] + 0.35 * s5['Passive_PosEff_R2']
                + 0.15 * s1['Passive_PosDisp_R2'] + 0.15 * s5['Passive_PosDisp_R2']
            )
            gp = s1.get('graph_proxy', {})
            gt_auc = gp.get('gt_sim_obj_auroc', float('nan'))
            mot_auc = gp.get('motion_proxy_auroc', float('nan'))
            elapsed = time.monotonic() - t0
            print(
                f'  [{variant}] st={step:4d}/{steps} ({elapsed/step:.2f}s) L={float(loss):.2f} '
                f'| 8D H1: PosEff={s1["Passive_PosEff_R2"]*100:5.1f}% (RMSE={s1["Passive_PosEff_RMSE"]:.3f}) '
                f'PosDisp={s1["Passive_PosDisp_R2"]*100:5.1f}% Amp={s1["Passive_PosAmpRatio"]:.2f} Rob={s1["Robot_PosEff_R2"]*100:4.1f}% '
                f'| H5: Eff={s5["Passive_PosEff_R2"]*100:5.1f}% Disp={s5["Passive_PosDisp_R2"]*100:5.1f}% '
                f'| 5D H1={m1["Passive_PosEff_R2"]*100:4.1f}% | gtAUC={gt_auc:.2f} motAUC={mot_auc:.2f}',
                flush=True,
            )
            history.append(dict(step=step, loss=float(loss), val_score=val_score, H1=s1, H5=s5))
            if val_score > best_score:
                best_score = val_score
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

    ckpt = dict(
        variant=variant,
        config=cfg,
        arch_ver=cfg['arch_ver'],
        n_params=n_params,
        seed=int(seed),
        batch_seed=int(seed + 10000),
        tf_seed=int(seed + 20000),
        batch_sequence_sha256=batch_hasher.hexdigest(),
        tf_h_sha256=tf_hasher.hexdigest(),
        tf_k=int(tf_k),
        huber_beta=float(huber_beta),
        bs_per_dom=int(bs_per_dom),
        steps=int(steps),
        best_step=best_step,
        best_val_score=best_score,
        train_seconds=float(time.monotonic() - t0),
        model_state=best_state,
        history=history,
    )
    out_p = RES_S59 / f'wm_s59_{variant}.pt'
    torch.save(ckpt, out_p)
    print(f'[SAVED] {out_p} (best_step={best_step}, best_val={best_score:.4f}, batch_sha={ckpt["batch_sequence_sha256"][:12]})', flush=True)


def train_jepa_s59(variant, steps=3000, readout_steps=1500, bs_per_dom=16, lr=5e-5, seed=5901, device='cuda'):
    """Two-Phase Paper-Aligned JEPA Training (WITH per-dim train action standardization + `grad_clip=0.5` + `valid_step_fut`!)."""
    RES_S59.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    cfg = JEPA_CONFIGS_S59[variant]

    train_data = load_split_all8_s59('train')
    obs_m, obs_s, act_m, act_s, act_mk = compute_train_norms_jepa_s59(train_data)
    train_gpu = stage_split_on_gpu_s59(train_data, JEPA_GPU_KEYS_S59, dev)
    del train_data

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = PaperAlignedJEPAS59(act_block_dim=BLOCK_FLAT_DIM_S57, with_lookback=cfg['with_lookback']).to(dev)
    model.set_obs_norm(obs_m, obs_s)
    model.set_act_norm(act_m, act_s, act_mk)
    sigreg = OfficialLeWMSIGReg().to(dev)
    batch_gen = torch.Generator(device=dev).manual_seed(seed + 30000)

    n_params = sum(p.numel() for p in model.parameters())
    print(f'=== Phase 1 JEPA {variant} ({n_params:,} params, act_std=True, grad_clip=0.5, steps={steps}, dev={dev}) ===', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    t0 = time.monotonic()
    for step in range(1, steps + 1):
        model.train()
        batch = sample_balanced_batch_s59(train_gpu, bs_per_dom, dev, contact_idx=None, contact_prob=0.0, torch_gen=batch_gen)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            loss, parts = compute_paper_aligned_jepa_loss_s59(
                model, sigreg, batch,
                use_fork=cfg['use_fork'], lam_sig=cfg['lam_sig'], lam_fork=cfg['lam_fork'], lam_look=cfg['lam_look'],
                return_parts=True,
            )
        loss.backward()
        # Exact Fork-JEPA Table S2 PushT/Cube gradient clipping = 0.5!
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        sched.step()
        if step in (500, 1000, 1500, 2000, 2500, steps):
            p_str = ' '.join(f'{k}={float(v):.4f}' for k, v in parts.items())
            print(f'  [{variant} P1] st={step:4d}/{steps} ({(time.monotonic()-t0)/step:.2f}s) L={float(loss):.4f} | {p_str}', flush=True)

    # Freeze Phase 1 backbone strictly before Phase 2 post-hoc readout!
    p1_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    print(f'=== Phase 2 Frozen Readout for {variant} (steps={readout_steps}) ===', flush=True)
    readout = PostHocStateReadoutS55().to(dev)
    opt_r = torch.optim.AdamW(readout.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched_r = torch.optim.lr_scheduler.CosineAnnealingLR(opt_r, T_max=readout_steps, eta_min=1e-4)
    ro_gen = torch.Generator(device=dev).manual_seed(seed + 40000)

    for step in range(1, readout_steps + 1):
        readout.train()
        batch = sample_balanced_batch_s59(train_gpu, bs_per_dom, dev, contact_idx=None, contact_prob=0.0, torch_gen=ro_gen)
        o_all = torch.cat([batch['obs_hist'], batch['obs_fut'][:, 0]], dim=1)  # (B, 8, 84)
        vs0 = batch['valid_step_fut'][:, 0]                                    # (B, 5)
        v_o = torch.cat([torch.ones((o_all.size(0), 3), device=dev), vs0], dim=1)  # (B, 8)
        om = batch['obs_mask'][:, None, :]                                     # (B, 1, 84)
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            h_all = model.encode_obs(o_all, batch['obs_mask'], batch['domain_id']).float()
        o_norm_true = model.normalize_obs(o_all, batch['obs_mask'], batch['domain_id']).float()
        opt_r.zero_grad(set_to_none=True)
        o_norm_pred = readout(h_all, batch['obs_mask'], batch['domain_id'])
        w = om * v_o[:, :, None]
        loss_r = ((o_norm_pred - o_norm_true).pow(2) * w).sum() / w.sum().clamp_min(1.0)
        loss_r.backward()
        torch.nn.utils.clip_grad_norm_(readout.parameters(), 2.0)
        opt_r.step()
        sched_r.step()
        if step in (500, 1000, readout_steps):
            print(f'  [{variant} P2] st={step:4d}/{readout_steps} L_ro={float(loss_r):.4f}', flush=True)

    drift = max(float((p1_snap[k] - v.detach().cpu()).abs().max().item()) for k, v in model.state_dict().items())
    assert drift == 0.0, f'Phase-2 leaked into Phase-1 backbone: drift={drift}!'
    ckpt = dict(
        variant=variant,
        config=cfg,
        n_params=n_params,
        seed=int(seed),
        steps=int(steps),
        readout_steps=int(readout_steps),
        action_standardized=True,
        grad_clip=0.5,
        phase1_drift=drift,
        train_seconds=float(time.monotonic() - t0),
        model_state=p1_snap,
        readout_state={k: v.detach().cpu().clone() for k, v in readout.state_dict().items()},
    )
    out_p = RES_S59 / f'wm_s59_{variant}.pt'
    torch.save(ckpt, out_p)
    print(f'[SAVED] {out_p} (phase1_drift={drift:.1e}, dt={ckpt["train_seconds"]:.1f}s)', flush=True)


@torch.no_grad()
def run_full_audits_s59(device='cuda'):
    """100% FULL-TEST-SET (`256/256` roots × 8 domains) Post-Training Audits + Verifiable Batch SHA-256 Parity."""
    dev = torch.device(device)
    test_data = load_split_all8_s59('test')

    full_m, _, full_ckpt = load_model_s59('whatif_v83_full', dev)
    noexo_m, _, noexo_ckpt = load_model_s59('whatif_v83_no_exo', dev)
    nodel_ckpt = torch.load(RES_S59 / 'wm_s59_ab_v83_no_delta.pt', map_location='cpu', weights_only=False)
    nosw_ckpt = torch.load(RES_S59 / 'wm_s59_ab_v83_no_switch.pt', map_location='cpu', weights_only=False)

    # 1. Single-factor exo parity + verifiable training minibatch SHA-256 across all variants!
    fk = set(full_ckpt['model_state'].keys())
    nk = set(noexo_ckpt['model_state'].keys())
    diff_keys = sorted(list(fk ^ nk))
    all_exo_only = all(k.startswith('neural_exo_') for k in diff_keys)

    seed_chk = int(full_ckpt['seed'])
    torch.manual_seed(seed_chk)
    m_init_f = PureNeuralSCMWhatIfV83(**WHATIF_CONFIGS_S59['whatif_v83_full'])
    torch.manual_seed(seed_chk)
    m_init_n = PureNeuralSCMWhatIfV83(**WHATIF_CONFIGS_S59['whatif_v83_no_exo'])
    sf_i, sn_i = m_init_f.state_dict(), m_init_n.state_dict()
    max_shared_init_diff = max(float((sf_i[k] - sn_i[k]).abs().max().item()) for k in sn_i.keys())

    nograph_ckpt = torch.load(RES_S59 / 'wm_s59_whatif_v83_no_graph.pt', map_location='cpu', weights_only=False)
    v81_ckpt = torch.load(RES_S59 / 'wm_s59_whatif_v81_s59ref.pt', map_location='cpu', weights_only=False)
    exo_audit = dict(
        n_diff_keys=len(diff_keys),
        all_neural_exo_only=all_exo_only,
        shared_init_max_diff=max_shared_init_diff,
        batch_sha256_full=full_ckpt['batch_sequence_sha256'],
        batch_sha256_no_exo=noexo_ckpt['batch_sequence_sha256'],
        batch_sha256_exact_match=bool(full_ckpt['batch_sequence_sha256'] == noexo_ckpt['batch_sequence_sha256']),
        all6_batch_sha256_exact_match=bool(
            full_ckpt['batch_sequence_sha256'] == noexo_ckpt['batch_sequence_sha256']
            == nodel_ckpt['batch_sequence_sha256'] == nosw_ckpt['batch_sequence_sha256']
            == nograph_ckpt['batch_sequence_sha256'] == v81_ckpt['batch_sequence_sha256']
        ),
        tf_sha256_v83_full=full_ckpt['tf_h_sha256'],
        tf_sha256_v81_ref=v81_ckpt['tf_h_sha256'],
        v83_5models_tf_sha256_exact_match=bool(
            full_ckpt['tf_h_sha256'] == noexo_ckpt['tf_h_sha256']
            == nodel_ckpt['tf_h_sha256'] == nosw_ckpt['tf_h_sha256'] == nograph_ckpt['tf_h_sha256']
        ),
        ab_no_delta_exo_mode=nodel_ckpt['config']['exo_mode'],
        ab_no_switch_exo_mode=nosw_ckpt['config']['exo_mode'],
        ab_batch_sha256_exact_match=bool(
            full_ckpt['batch_sequence_sha256'] == nodel_ckpt['batch_sequence_sha256'] == nosw_ckpt['batch_sequence_sha256']
        ),
        diff_keys=diff_keys,
    )

    # 2. 100% FULL-TEST-SET (`256/256` roots × 8 domains = 2,048 roots, ALL 3 scored branches `k=1,2,3`) 18D Graph-Zeroing Hook!
    ev_normal = evaluate_model_decomposed_s59('whatif_v83_full', full_m, test_data, dev)
    orig_eg = full_m.edge_gate

    class _ZeroGate(torch.nn.Module):
        def forward(self, x):
            return x.new_full((*x.shape[:-1], 1), -1e4)

    full_m.edge_gate = _ZeroGate().to(dev)
    ev_zeroed = evaluate_model_decomposed_s59('whatif_v83_full', full_m, test_data, dev)
    max_passive_diff_18d = 0.0
    total_roots_checked_18d = 0
    for dom in OFFICIAL_DOMAINS_S54:
        d = test_data[dom]
        n = len(d['domain_id'])
        total_roots_checked_18d += n
        is_obj = (d['role'][0, :, 0] > 0.5)
        for lo in range(0, n, 64):
            b = {k: v[lo:lo + 64].to(dev) for k, v in d.items() if k != 'gt_contact_fut'}
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                p_z = full_m.forward_batch(b, gate_soft=0.25, exo_weight=1.0, return_inv=False)['pose'].float()
            # Check ALL 3 scored branches `k=1,2,3` (pairs 1-2 and 2-3) across ALL H=5 steps and ALL 18 dims!
            d12 = (p_z[:, 1, :, is_obj, :] - p_z[:, 2, :, is_obj, :]).abs().max().item()
            d23 = (p_z[:, 2, :, is_obj, :] - p_z[:, 3, :, is_obj, :]).abs().max().item()
            max_passive_diff_18d = max(max_passive_diff_18d, float(d12), float(d23))
    full_m.edge_gate = orig_eg

    graph_zero_audit = dict(
        coverage=f'{total_roots_checked_18d}/{total_roots_checked_18d} test roots (100%), branches k in {{1,2,3}}, all H=5, all 18D',
        normal_H1_Passive_PosEff_R2=ev_normal['summary']['H1']['Passive_PosEff_R2'],
        zeroed_H1_Passive_PosEff_R2=ev_zeroed['summary']['H1']['Passive_PosEff_R2'],
        normal_H5_Passive_PosEff_R2=ev_normal['summary']['H5']['Passive_PosEff_R2'],
        zeroed_H5_Passive_PosEff_R2=ev_zeroed['summary']['H5']['Passive_PosEff_R2'],
        max_passive_cf_diff_18d_when_graph_zeroed=max_passive_diff_18d,
        zero_shortcut_verified=bool(max_passive_diff_18d == 0.0),
    )

    # 3. 100% FULL-TEST-SET (`256/256` roots × 7 proprio domains = 1,792 roots) PROPRIO Slot-6 Ablation!
    pro_ablation = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = test_data[dom]
        if float(d['role'][0, 6, 3].item()) < 0.5:
            continue
        is_obj = (d['role'][0, :, 0] > 0.5)
        is_ee = (d['role'][0, :, 1] > 0.5)
        n = len(d['domain_id'])
        ee_sq_h1, obj_sq_h1, pro_sq_h1 = [], [], []
        ee_sq_h5, obj_sq_h5, pro_sq_h5 = [], [], []
        ep_po_max = 0.0
        for lo in range(0, n, 64):
            b = {k: v[lo:lo + 64].to(dev) for k, v in d.items() if k != 'gt_contact_fut'}
            b_z = dict(b)
            b_z['pro_hist'] = torch.zeros_like(b['pro_hist'])
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                o1 = full_m.forward_batch(b, gate_soft=0.25, exo_weight=1.0, return_inv=False)
                o2 = full_m.forward_batch(b_z, gate_soft=0.25, exo_weight=1.0, return_inv=False)
            ee_sq_h1.append((o1['pose'][:, 1:4, 0, is_ee, :3] - o2['pose'][:, 1:4, 0, is_ee, :3]).float().pow(2).cpu())
            obj_sq_h1.append((o1['pose'][:, 1:4, 0, is_obj, :3] - o2['pose'][:, 1:4, 0, is_obj, :3]).float().pow(2).cpu())
            pro_sq_h1.append((o1['proprio'][:, 1:4, 0] - o2['proprio'][:, 1:4, 0]).float().pow(2).cpu())
            ee_sq_h5.append((o1['pose'][:, 1:4, 4, is_ee, :3] - o2['pose'][:, 1:4, 4, is_ee, :3]).float().pow(2).cpu())
            obj_sq_h5.append((o1['pose'][:, 1:4, 4, is_obj, :3] - o2['pose'][:, 1:4, 4, is_obj, :3]).float().pow(2).cpu())
            pro_sq_h5.append((o1['proprio'][:, 1:4, 4] - o2['proprio'][:, 1:4, 4]).float().pow(2).cpu())
            ep_po_max = max(ep_po_max, float(o1['e_prob'][:, :, :, is_obj, 6].max().item()))
        pro_ablation[dom] = dict(
            n_roots_checked=n,
            ee_pos_delta_rms_h1=float(torch.cat(ee_sq_h1).mean().sqrt().item()),
            obj_pos_delta_rms_h1=float(torch.cat(obj_sq_h1).mean().sqrt().item()),
            proprio_pred_delta_rms_h1=float(torch.cat(pro_sq_h1).mean().sqrt().item()),
            ee_pos_delta_rms_h5=float(torch.cat(ee_sq_h5).mean().sqrt().item()),
            obj_pos_delta_rms_h5=float(torch.cat(obj_sq_h5).mean().sqrt().item()),
            proprio_pred_delta_rms_h5=float(torch.cat(pro_sq_h5).mean().sqrt().item()),
            ep_pro_to_obj_max=ep_po_max,
        )

    # 4. Checkpoint weight integrity across ALL Stage 59 models
    weight_audit = {}
    for mk in list(WHATIF_CONFIGS_S59.keys()) + list(JEPA_CONFIGS_S59.keys()):
        p = RES_S59 / f'wm_s59_{mk}.pt'
        if not p.exists():
            continue
        ck = torch.load(p, map_location='cpu', weights_only=False)
        sd = ck['model_state']
        n_nf = sum(int((~torch.isfinite(v)).sum().item()) for v in sd.values() if torch.is_tensor(v))
        weight_audit[mk] = dict(
            n_params=int(ck['n_params']),
            n_keys=len(sd),
            n_nonfinite=n_nf,
            best_step=ck.get('best_step', ck.get('steps')),
            phase1_drift=ck.get('phase1_drift', None),
            batch_sha256_prefix=ck.get('batch_sequence_sha256', '')[:16] or None,
        )

    # 5. Fork-JEPA App. C.1 RidgeCV M-ID & M-ID-Delta probes on Stage 59 held-out test set
    jepa_probes = {}
    for jk in ('lewm_s59', 'fork_jepa_s59_forks_only', 'fork_jepa_s59'):
        p = RES_S59 / f'wm_s59_{jk}.pt'
        if not p.exists():
            continue
        jm, _, _ = load_model_s59(jk, dev, load_readout=False)
        per_d_p = {}
        for dom in OFFICIAL_DOMAINS_S54:
            d = test_data[dom]
            n = len(d['domain_id'])
            # Encode measured H1 latents `h_meas` (k=0,1) and predicted H1 latents `h_pred` (k=0,1)
            h_m0, h_m1, h_p0, h_p1 = [], [], [], []
            for lo in range(0, n, 64):
                b = {k: v[lo:lo + 64].to(dev) for k, v in d.items() if k != 'gt_contact_fut'}
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    hm0 = jm.encode_obs(b['obs_fut'][:, 0, 0], b['obs_mask'], b['domain_id']).float()
                    hm1 = jm.encode_obs(b['obs_fut'][:, 1, 0], b['obs_mask'], b['domain_id']).float()
                    hseq = jm.rollout_latents(
                        b['obs_hist'], b['act_hist_raw'], b['a_raw_seq'][:, :2, :1],
                        b['obs_mask'], b['domain_id'], hist_valid=b['hist_valid'],
                    )['h_seq'].float()
                h_m0.append(hm0.cpu().numpy()); h_m1.append(hm1.cpu().numpy())
                h_p0.append(hseq[:, 0, 0].cpu().numpy()); h_p1.append(hseq[:, 1, 0].cpu().numpy())
            hm0, hm1 = np.concatenate(h_m0), np.concatenate(h_m1)
            hp0, hp1 = np.concatenate(h_p0), np.concatenate(h_p1)
            is_obj = (d['role'][0, :, 0] > 0.5).numpy()
            y_obj0 = d['ent_fut'][:, 0, 0, is_obj, :3].numpy().reshape(n, -1)
            y_obj1 = d['ent_fut'][:, 1, 0, is_obj, :3].numpy().reshape(n, -1)
            dy_obj = y_obj0 - y_obj1
            # Deterministic root-level 50/50 split on held-out test roots (zero episode overlap!)
            eps = d['ep_seed'].numpy()
            uniq_eps = np.unique(eps)
            fit_eps = set(uniq_eps[:len(uniq_eps) // 2].tolist())
            m_fit = np.array([e in fit_eps for e in eps])
            m_ev = ~m_fit
            alphas = np.logspace(-3, 4, 15)
            reg_d = RidgeCV(alphas=alphas).fit(hm0[m_fit] - hm1[m_fit], dy_obj[m_fit])
            pred_dy = reg_d.predict(hp0[m_ev] - hp1[m_ev])
            mid_delta_obj_r2 = _r2_flat(torch.from_numpy(pred_dy), torch.from_numpy(dy_obj[m_ev]))
            # Also full-obs M-ID on predicted latent (Fork-JEPA App. C.1)
            om = (d['obs_mask'][0] > 0.5).numpy()
            y_full = d['obs_fut'][:, 0, 0, om].numpy()
            reg_id = RidgeCV(alphas=alphas).fit(hm0[m_fit], y_full[m_fit])
            pred_full = reg_id.predict(hp0[m_ev])
            mid_full_r2 = _r2_flat(torch.from_numpy(pred_full), torch.from_numpy(y_full[m_ev]))
            per_d_p[dom] = dict(mid_full_obs_r2=mid_full_r2, mid_delta_passive_pos3_r2=mid_delta_obj_r2)
        jepa_probes[jk] = dict(
            mean_mid_full_obs_r2=float(np.mean([v['mid_full_obs_r2'] for v in per_d_p.values()])),
            mean_mid_delta_passive_pos3_r2=float(np.mean([v['mid_delta_passive_pos3_r2'] for v in per_d_p.values()])),
            per_domain=per_d_p,
        )

    audit_report = dict(
        exo_single_factor_audit=exo_audit,
        causal_graph_zeroing_hook=graph_zero_audit,
        final_graph_summary=dict(H1=ev_normal['summary']['H1']['graph_proxy'], H5=ev_normal['summary']['H5']['graph_proxy']),
        final_graph_per_domain_H1={dom: ev_normal['per_domain'][dom]['H1']['graph_proxy'] for dom in OFFICIAL_DOMAINS_S54},
        proprio_slot6_ablation=pro_ablation,
        weight_audit=weight_audit,
        jepa_ridgecv_probes_test_root_halfsplit=jepa_probes,
    )
    out_p = RES_S59 / 'trained_weight_audit_s59.json'
    out_p.write_text(json.dumps(audit_report, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)
    return audit_report


def run_eval_all_s59(device='cuda'):
    dev = torch.device(device)
    val_data = load_split_all8_s59('val')
    test_data = load_split_all8_s59('test')

    results = {'val': {}, 'test': {}}
    for sp_name, sp_data in (('val', val_data), ('test', test_data)):
        results[sp_name].update(evaluate_analytical_baselines_s59(sp_data))

    eval_list = [
        ('whatif_v83_full', False, False),
        ('whatif_v83_no_exo', False, False),
        ('ab_v83_no_delta', False, False),
        ('ab_v83_no_switch', False, False),
        ('whatif_v83_no_graph', False, False),
        ('whatif_v81_s59ref', False, False),
        ('lewm_s59', True, False),
        ('fork_jepa_s59_forks_only', True, False),
        ('fork_jepa_s59', True, False),
        ('cf_jepa_s59', True, True),
    ]
    for mk, need_ro, cfj in eval_list:
        base_k = 'lewm_s59' if mk == 'cf_jepa_s59' else mk
        if not (RES_S59 / f'wm_s59_{base_k}.pt').exists():
            print(f'[WARN] Missing checkpoint for {mk}, skipping.', flush=True)
            continue
        m, ro, _ = load_model_s59(mk, dev, load_readout=need_ro)
        for sp_name, sp_data in (('val', val_data), ('test', test_data)):
            ev = evaluate_model_decomposed_s59(mk, m, sp_data, dev, readout_head=ro, cf_jepa_prosp=cfj, bs=64)
            results[sp_name][mk] = ev
        s1 = results['test'][mk]['summary']['H1']
        s5 = results['test'][mk]['summary']['H5']
        m1 = results['test'][mk]['summary_mujoco_pusht5']['H1']
        print(
            f'  [TEST {mk:24s}] 8D H1: PosEff={s1["Passive_PosEff_R2"]*100:6.1f}% ({s1["Passive_PosEff_RMSE"]:.3f}) '
            f'PosDisp={s1["Passive_PosDisp_R2"]*100:6.1f}% ({s1["Passive_PosDisp_RMSE"]:.3f}) CT={s1["Passive_PosCT_RMSE"]:.3f} '
            f'Amp={s1["Passive_PosAmpRatio"]:.2f} RotEff={s1["Passive_RotEff_R2"]*100:+5.1f}% VelEff={s1["Passive_VelEff_R2"]*100:+5.1f}% '
            f'| H5: Eff={s5["Passive_PosEff_R2"]*100:5.1f}% Disp={s5["Passive_PosDisp_R2"]*100:5.1f}% | 5D H1={m1["Passive_PosEff_R2"]*100:5.1f}%',
            flush=True,
        )

    out_p = RES_S59 / 'decomposed_r2_s59.json'
    out_p.write_text(json.dumps(results, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)
    return results


def run_cem_s59(model_kind, domains=None, out_path=None, batch_envs=8, device='cuda'):
    RES_S59.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    goals = torch.load(DATA_S59 / 'eval_goals_s59.pt', map_location='cpu', weights_only=False)
    act_stats = torch.load(DATA_S59 / 'act_norm_stats_s59.pt', map_location='cpu', weights_only=False)
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)

    if model_kind == 'random_ref':
        adapter = Stage59GoalStateAdapter('random_ref', None, device=dev)
    else:
        cfj = (model_kind == 'cf_jepa_s59')
        # STRICT TEST-TIME INVARIANT: JEPA loads ZERO readout head!
        m, _, _ = load_model_s59(model_kind, dev, load_readout=False)
        adapter = Stage59GoalStateAdapter(model_kind, m, device=dev, cf_jepa_prosp=cfj)

    per_domain = {}
    for dom in dom_list:
        t0 = time.monotonic()
        res = evaluate_cem_goal_state_s59(
            dom, adapter, goals[dom],
            act_stats[dom]['mean'], act_stats[dom]['std'],
            eval_blocks=10, horizon=5, num_samples=300, num_elites=30, num_iters=None,
            batch_envs=batch_envs, device=dev,
        )
        per_domain[dom] = res
        print(
            f'  [S59 CEM {model_kind:24s} | {dom:15s}] fin={res["final_success_rate"]*100:5.1f}% '
            f'blkAny={res["block_any_success_rate"]*100:5.1f}% subAny={res["substep_any_success_rate"]*100:5.1f}% '
            f'red={res["mean_dist_reduction_pct"]:+5.1f}% | offR={res["official_env_reward_mean"]:+6.2f} '
            f'offSubAny={res["official_env_substep_any_success_rate"]*100:4.1f}% | ms={res["plan_ms_per_block"]:6.1f} dt={time.monotonic()-t0:.1f}s',
            flush=True,
        )

    def _avg(k):
        return float(np.mean([per_domain[d][k] for d in dom_list]))

    out = dict(
        summary=dict(
            model=model_kind,
            n_domains=len(dom_list),
            mean_final_success_rate=_avg('final_success_rate'),
            mean_block_any_success_rate=_avg('block_any_success_rate'),
            mean_substep_any_success_rate=_avg('substep_any_success_rate'),
            mean_dist_reduction_pct=_avg('mean_dist_reduction_pct'),
            mean_best_dist_reduction_pct=_avg('mean_best_dist_reduction_pct'),
            mean_official_env_final_success_rate=_avg('official_env_final_success_rate'),
            mean_official_env_block_any_success_rate=_avg('official_env_block_endpoint_any_success_rate'),
            mean_official_env_substep_any_success_rate=_avg('official_env_substep_any_success_rate'),
            mean_plan_ms_per_block=_avg('plan_ms_per_block'),
        ),
        per_domain=per_domain,
    )
    out_p = Path(out_path) if out_path else (RES_S59 / f'cem_s59_{model_kind}.json')
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)


def merge_cem_shards_s59(model_kind, shard_paths):
    per_domain = {}
    for sp in shard_paths:
        d = json.loads(Path(sp).read_text())
        per_domain.update(d['per_domain'])
    assert set(per_domain.keys()) == set(OFFICIAL_DOMAINS_S54), f'Missing domains: {set(OFFICIAL_DOMAINS_S54) - set(per_domain.keys())}'
    ordered = {dom: per_domain[dom] for dom in OFFICIAL_DOMAINS_S54}
    def _avg(k):
        return float(np.mean([ordered[d][k] for d in OFFICIAL_DOMAINS_S54]))
    out = dict(
        summary=dict(
            model=model_kind,
            n_domains=8,
            mean_final_success_rate=_avg('final_success_rate'),
            mean_block_any_success_rate=_avg('block_any_success_rate'),
            mean_substep_any_success_rate=_avg('substep_any_success_rate'),
            mean_dist_reduction_pct=_avg('mean_dist_reduction_pct'),
            mean_best_dist_reduction_pct=_avg('mean_best_dist_reduction_pct'),
            mean_official_env_final_success_rate=_avg('official_env_final_success_rate'),
            mean_official_env_block_any_success_rate=_avg('official_env_block_endpoint_any_success_rate'),
            mean_official_env_substep_any_success_rate=_avg('official_env_substep_any_success_rate'),
            mean_plan_ms_per_block=_avg('plan_ms_per_block'),
        ),
        per_domain=ordered,
    )
    out_p = RES_S59 / f'cem_s59_{model_kind}.json'
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    for sp in shard_paths:
        Path(sp).unlink(missing_ok=True)
    print(f'[MERGED] {out_p} | fin={out["summary"]["mean_final_success_rate"]*100:.1f}% blkAny={out["summary"]["mean_block_any_success_rate"]*100:.1f}% subAny={out["summary"]["mean_substep_any_success_rate"]*100:.1f}% red={out["summary"]["mean_dist_reduction_pct"]:+.1f}%', flush=True)


def run_latency_bench_s59(device='cuda'):
    dev = torch.device(device)
    goals = torch.load(DATA_S59 / 'eval_goals_s59.pt', map_location='cpu', weights_only=False)
    act_stats = torch.load(DATA_S59 / 'act_norm_stats_s59.pt', map_location='cpu', weights_only=False)
    dom = 'ogbench_single'
    env = OfficialEnvS59(dom, frameskip=BLOCK_STEPS_S59)
    ep0 = goals[dom][0]
    obs0 = env.reset(seed=int(ep0['seed']))
    for wb in ep0.get('warmup_actions', []):
        obs0, _, _, _, _ = env.step(wb)
    env.close()

    bench = {}
    for mk in (
        'whatif_v83_full', 'whatif_v83_no_exo', 'ab_v83_no_delta', 'ab_v83_no_switch',
        'whatif_v83_no_graph', 'whatif_v81_s59ref',
        'lewm_s59', 'fork_jepa_s59_forks_only', 'fork_jepa_s59', 'cf_jepa_s59',
    ):
        base_k = 'lewm_s59' if mk == 'cf_jepa_s59' else mk
        if not (RES_S59 / f'wm_s59_{base_k}.pt').exists():
            continue
        m, _, ck = load_model_s59(mk, dev, load_readout=False)
        ad = Stage59GoalStateAdapter(mk, m, device=dev, cf_jepa_prosp=(mk == 'cf_jepa_s59'))
        pl = ForkJEPAAlignedCEMS59(
            dom, act_stats[dom]['mean'], act_stats[dom]['std'],
            horizon=5, num_samples=300, num_elites=30, num_iters=10, device=dev,
        )
        ad.prepare_goals_batch(dom, [obs0], [ep0['o_goal']], [int(ep0['seed'])])
        for _ in range(2):
            pl.reset(); ad.reset_memory(); ad.prepare_goals_batch(dom, [obs0], [ep0['o_goal']], [int(ep0['seed'])])
            pl.plan_batch(ad, [obs0], [int(ep0['seed'])], rng_seed=0)
        torch.cuda.synchronize(dev)
        ts = []
        for rep in range(5):
            pl.reset(); ad.reset_memory(); ad.prepare_goals_batch(dom, [obs0], [ep0['o_goal']], [int(ep0['seed'])])
            torch.cuda.synchronize(dev)
            t0 = time.monotonic()
            pl.plan_batch(ad, [obs0], [int(ep0['seed'])], rng_seed=rep + 1)
            torch.cuda.synchronize(dev)
            ts.append((time.monotonic() - t0) * 1000.0)
        bench[mk] = dict(n_params=int(ck['n_params']), cem_bs1_ms_mean=float(np.mean(ts)), cem_bs1_ms_std=float(np.std(ts)))
        print(f'  [LAT bs=1 {mk:24s}] {bench[mk]["cem_bs1_ms_mean"]:7.1f} +- {bench[mk]["cem_bs1_ms_std"]:4.1f} ms ({bench[mk]["n_params"]:,} params)', flush=True)

    out_p = RES_S59 / 'latency_bs1_same_gpu_s59.json'
    out_p.write_text(json.dumps(dict(domain=dom, budget='P=300,H=5,I=10,bs=1', models=bench), indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['train_whatif', 'train_jepa', 'eval_all', 'audit', 'cem', 'merge_cem', 'latency'])
    ap.add_argument('--variant', type=str, default='whatif_v83_full')
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--readout_steps', type=int, default=1500)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1.8e-3)
    ap.add_argument('--seed', type=int, default=5901)
    ap.add_argument('--tf_k', type=int, default=1)
    ap.add_argument('--huber_beta', type=float, default=2.5)
    ap.add_argument('--domains', nargs='+', default=None)
    ap.add_argument('--out', type=str, default=None)
    ap.add_argument('--shards', nargs='+', default=None)
    ap.add_argument('--batch_envs', type=int, default=8)
    ap.add_argument('--device', type=str, default='cuda')
    args = ap.parse_args()

    if args.mode == 'train_whatif':
        train_whatif_s59(
            args.variant, steps=args.steps, bs_per_dom=args.bs, lr=args.lr,
            seed=args.seed, tf_k=args.tf_k, huber_beta=args.huber_beta, device=args.device,
        )
    elif args.mode == 'train_jepa':
        train_jepa_s59(
            args.variant, steps=args.steps, readout_steps=args.readout_steps,
            bs_per_dom=args.bs, lr=args.lr, seed=args.seed, device=args.device,
        )
    elif args.mode == 'eval_all':
        run_eval_all_s59(device=args.device)
    elif args.mode == 'audit':
        run_full_audits_s59(device=args.device)
    elif args.mode == 'cem':
        run_cem_s59(args.variant, domains=args.domains, out_path=args.out, batch_envs=args.batch_envs, device=args.device)
    elif args.mode == 'merge_cem':
        merge_cem_shards_s59(args.variant, args.shards)
    elif args.mode == 'latency':
        run_latency_bench_s59(device=args.device)


if __name__ == '__main__':
    main()
