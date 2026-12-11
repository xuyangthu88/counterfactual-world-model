"""Stage 57 Unified Training, Unconfounded 3D Counterfactual Evaluation, Causal Audits & Fork-JEPA-Aligned CEM.

Implements BOTH User 85/88/89 metric standards AND all Codex 87 audit fixes cleanly:
  1. Two Decoupled Primary Evaluation Families (reporting BOTH All-Entities `EE+OBJ` and Passive-Only `OBJ`,
     with BOTH `R²` and `RMSE` in scaled + exact physical `cm`/`px` units + `nRMSE`):
       - Family A (`Counterfactual Action-Effect Difference`): independent 5-action pairs `(k=1 vs k=2)` and
         `(k=2 vs k=3)` (`ZERO hold_still!`), plus diagnostic isotropic pair `Fork01 (k=0 vs k=1)`.
       - Family B (`Direct Motion / Displacement Prediction`): `p_{t+h} - p_t` across branches `k=(1,2,3)`
         (mathematically `RMSE(disp_p, disp_t) == RMSE(p_hat, p_true)` = exact endpoint 3D RMSE; zero-motion
         persistence baseline guaranteed `<= 0%`!).
     Rotation (`RotEff/RotDisp/RotErr_deg`), Velocity (`VelEff/VelDisp/RMSE`, `NaN` on 3 non-vel domains),
     Proprioception (`Proprio_Disp/Eff`), and explicit `Legacy_AbsState12_R2 / Legacy_Raw12_Eff_R2` are reported
     strictly as separate auxiliary columns!
  2. Analytical Reference Baselines (`baseline_identity_x0` & `baseline_oracle_no_act`) auto-computed on every split.
  3. Exact Single-Factor Exogenous Residual Parity (`v8.1`, Codex 87 Item 9):
     Deterministic `batch_gen = torch.Generator(device=dev).manual_seed(seed + 10000)` + `neural_exo_*` instantiated
     LAST in `PureNeuralSCMWhatIfV8.__init__` -> BIT-FOR-BIT IDENTICAL shared initial weights AND identical minibatch
     sequence across `whatif_v8_full` and `whatif_v8_no_exo`!
  4. Fork-JEPA App. C.1 Aligned `M-ID` & `M-ID-Δ` using `sklearn.linear_model.RidgeCV` on deterministic root-level
     held-out split (disjoint from training AND 9M planning seeds) + secondary `train_fit_frozen` diagnostic.
  5. Final-Weight Causal Graph Audits: motion-derived contact-event proxy AUROC & PR-AUC (`AP`), full 18D
     graph-zeroing intervention hook, `PROPRIO` Slot-6 channel ablation, and `full/no_exo` init+batch parity!
"""
import argparse
import copy
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score, roc_auc_score

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage57.collect_official_s57 import DATA_S57, _obj_indices_for_domain
from whatif.stage57.fork_jepa_s57 import (
    OfficialLeWMSIGReg,
    PaperAlignedJEPAS56,
    PostHocStateReadoutS55,
    compute_paper_aligned_jepa_loss_s57,
    decode_rollout_with_readout_s57,
    flatten_action_block,
)
from whatif.stage57.official_envs_s57 import (
    BLOCK_FLAT_DIM_S57,
    BLOCK_STEPS_S57,
    OFFICIAL_SPEC_S57,
    OfficialEnvS57,
    PROPRIO_DIM_S57,
    STATE_DIM_S57,
    official_obs_to_pure_graph_torch,
)
from whatif.stage57.planner_s57 import (
    GOAL_TOL_PHYS_S57,
    ForkJEPAAlignedCEMS57,
    Stage57GoalStateAdapter,
    evaluate_cem_goal_state_s57,
)
from whatif.stage57.whatif_v8_s57 import (
    PureNeuralSCMWhatIfV8,
    compute_whatif_v8_loss,
    rot6_to_mat,
)

RES_S57 = ROOT / 'results/stage57'
N_DOMS = len(OFFICIAL_DOMAINS_S54)
MUJOCO_PUSHT_DOMS = ('fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double', 'pusht')

WHATIF_CONFIGS_S57 = {
    'whatif_v8_full':     dict(exo_mode='neural', use_graph=True,  use_delta_msg=True,  use_switch_msg=True,  use_recurrent_mem=True, use_inv_act=True, arch_ver='v8.1', width=128, edge_dim=256),
    'whatif_v8_no_exo':   dict(exo_mode='none',   use_graph=True,  use_delta_msg=True,  use_switch_msg=True,  use_recurrent_mem=True, use_inv_act=True, arch_ver='v8.1', width=128, edge_dim=256),
    'whatif_v8_no_graph': dict(exo_mode='none',   use_graph=False, use_delta_msg=False, use_switch_msg=False, use_recurrent_mem=True, use_inv_act=True, arch_ver='v8.1', width=128, edge_dim=256),
    'ab_v8_no_delta':     dict(exo_mode='none',   use_graph=True,  use_delta_msg=False, use_switch_msg=True,  use_recurrent_mem=True, use_inv_act=True, arch_ver='v8.1', width=128, edge_dim=256),
    'ab_v8_no_switch':    dict(exo_mode='none',   use_graph=True,  use_delta_msg=True,  use_switch_msg=False, use_recurrent_mem=True, use_inv_act=True, arch_ver='v8.1', width=128, edge_dim=256),
}

JEPA_CONFIGS_S57 = {
    'lewm_s57':                 dict(use_fork=False, with_lookback=False, lam_sig=0.09, lam_fork=0.00, lam_look=0.0),
    'fork_jepa_s57_forks_only': dict(use_fork=True,  with_lookback=False, lam_sig=0.09, lam_fork=0.01, lam_look=0.0),
    'fork_jepa_s57':            dict(use_fork=True,  with_lookback=True,  lam_sig=0.09, lam_fork=0.01, lam_look=1.0),
}

WHATIF_GPU_KEYS_S57 = (
    'ent_hist', 'pro_hist', 'act_hist_node', 'hist_valid', 'a_node_seq',
    'ent_fut', 'pro_fut', 'role', 'parts', 'part_mask', 'domain_id',
)
JEPA_GPU_KEYS_S57 = (
    'obs_hist', 'act_hist_raw', 'a_raw_seq', 'obs_fut', 'obs_mask', 'domain_id',
)


def load_split_all8_s57(split='train'):
    return {dom: torch.load(DATA_S57 / f'{dom}_{split}.pt', map_location='cpu', weights_only=False) for dom in OFFICIAL_DOMAINS_S54}


def compute_train_norm_stats_whatif_s57(train_data):
    """Strictly train-only per-domain `pro_mean/std`, `scale_ctrl/dyn`, `ch_mask_ctrl/dyn`, and dedicated `scale_eff_ctrl/dyn`!"""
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
        if float(role[0, 6, 3].item()) > 0.5:
            pf = torch.cat([d['pro_hist'].reshape(-1, PROPRIO_DIM_S57), d['pro_fut'].reshape(-1, PROPRIO_DIM_S57)], dim=0).float()
            pro_mean[di] = pf.mean(dim=0)
            pro_std[di] = pf.std(dim=0, unbiased=False).clamp_min(0.05)

        is_obj = (role[0, :, 0] > 0.5)
        is_ee = (role[0, :, 1] > 0.5)
        x0 = d['ent_hist'][:, 2:3, None, :, :]
        xf = d['ent_fut']
        dx_abs = (xf - x0).float().reshape(-1, 7, STATE_DIM_S57)
        # Dedicated pairwise counterfactual effect RMS (Codex 87 Item 8: never diluted by inertial drift!)
        dx_pair = torch.cat([
            (xf[:, 1] - xf[:, 2]).float(),
            (xf[:, 2] - xf[:, 3]).float(),
        ], dim=0).reshape(-1, 7, STATE_DIM_S57)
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


def compute_train_obs_norm_jepa_s57(train_data):
    obs_mean = torch.zeros(N_DOMS, 84)
    obs_std = torch.ones(N_DOMS, 84)
    for dom in OFFICIAL_DOMAINS_S54:
        di = DOMAIN_TO_ID[dom]
        d = train_data[dom]
        o_all = torch.cat([d['obs_hist'].reshape(-1, 84), d['obs_fut'].reshape(-1, 84)], dim=0).float()
        m = d['obs_mask'][0] > 0.5
        obs_mean[di, m] = o_all[:, m].mean(dim=0)
        obs_std[di, m] = o_all[:, m].std(dim=0, unbiased=False).clamp_min(1e-2)
    return obs_mean, obs_std


def _build_contact_indices(train_data):
    contact_idx = {}
    for dom, d in train_data.items():
        oi = _obj_indices_for_domain(dom)
        xf = d['ent_fut'][:, :, :, oi, :3]
        max_dp = torch.zeros(xf.size(0))
        for ka, kb in [(0, 1), (0, 2), (1, 2), (2, 3)]:
            dp = (xf[:, ka] - xf[:, kb]).norm(dim=-1).amax(dim=(1, 2))
            max_dp = torch.maximum(max_dp, dp)
        c_idx = torch.where(max_dp > 0.015)[0].numpy()
        contact_idx[dom] = c_idx if len(c_idx) >= 16 else np.arange(xf.size(0))
    return contact_idx


def stage_split_on_gpu_s57(data_dict, keys, device):
    return {dom: {k: d[k].to(device, non_blocking=True) for k in keys} for dom, d in data_dict.items()}


def sample_balanced_batch_s57(data_dict, bs_per_dom, rng, device, contact_idx=None, contact_prob=0.60,
                              gpu_staged=False, torch_gen=None):
    """Sample balanced 8-domain batch; using `torch_gen` guarantees BIT-IDENTICAL minibatches across ablations!"""
    chunks = []
    for dom in OFFICIAL_DOMAINS_S54:
        d = data_dict[dom]
        n = len(d['domain_id'])
        if contact_idx is not None and contact_prob > 0.0:
            n_c = int(round(bs_per_dom * contact_prob))
            n_u = bs_per_dom - n_c
            if gpu_staged:
                ci_pool = contact_idx[dom]
                ci = ci_pool[torch.randint(0, ci_pool.numel(), (n_c,), device=device, generator=torch_gen)]
                ui = torch.randint(0, n, (n_u,), device=device, generator=torch_gen)
                idx = torch.cat([ci, ui], dim=0)
            else:
                ci = rng.choice(contact_idx[dom], size=n_c, replace=True)
                ui = rng.integers(0, n, size=n_u)
                idx = np.concatenate([ci, ui], axis=0)
        else:
            if gpu_staged:
                idx = torch.randint(0, n, (bs_per_dom,), device=device, generator=torch_gen)
            else:
                idx = rng.integers(0, n, size=bs_per_dom)
        chunks.append({k: v[idx] for k, v in d.items()})
    out = {}
    for k in chunks[0].keys():
        t = torch.cat([c[k] for c in chunks], dim=0)
        out[k] = t if gpu_staged else t.to(device, non_blocking=True)
    return out


# ---- Clean Unconfounded Metric Helpers ----

def _r2_flat(pred, true):
    p = pred.reshape(-1).double()
    t = true.reshape(-1).double()
    ss_res = (p - t).pow(2).sum().item()
    ss_tot = (t - t.mean()).pow(2).sum().item()
    if ss_tot < 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def _rmse_flat(pred, true):
    return float((pred.reshape(-1).double() - true.reshape(-1).double()).pow(2).mean().sqrt().item())


def _nrmse_flat(pred, true):
    t = true.reshape(-1).double()
    std = t.std(unbiased=False).item()
    if std < 1e-8:
        return 0.0
    return float(_rmse_flat(pred, true) / std)


def _geodesic_deg_from_rot6(r6_pred, r6_true):
    """Mean SO(3) geodesic rotation angle error in degrees from 6D rotation representations."""
    Rp = rot6_to_mat(r6_pred.float())
    Rt = rot6_to_mat(r6_true.float())
    tr = (Rp * Rt).sum(dim=(-2, -1))
    cos_ang = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return float(torch.acos(cos_ang).mean().item() * (180.0 / math.pi))


def _phys_pos_scale_cm_or_px(domain):
    """Convert scaled node 3D pos RMSE into exact physical units (`cm` for Fetch/OGB/CW, `px` for PushT)."""
    spec = GOAL_TOL_PHYS_S57[domain]
    if spec['unit'] == 'px':
        return float(spec['scale_to_phys']), 'px'
    return float(spec['scale_to_phys']) * 100.0, 'cm'


def _compute_metrics_from_predictions(model_kind, split_data, pred_map):
    """Compute complete decoupled 3D primary + auxiliary metrics from per-domain `(P, PP, EP)` predictions."""
    per_domain = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        P, PP, EP = pred_map[dom]          # P: (N, 4, 5, 7, 18), PP: (N, 4, 5, 24), EP: (N, 4, 5, 7, 7) or None
        T = d['ent_fut'].float()
        TP = d['pro_fut'].float()
        x0 = d['ent_hist'][:, 2].float()   # (N, 7, 18)
        pro0 = d['pro_hist'][:, 2].float() # (N, 24)

        role0 = d['role'][0]
        is_obj = (role0[:, 0] > 0.5)
        is_ee = (role0[:, 1] > 0.5)
        all_phys = is_obj | is_ee
        has_pro = bool(role0[6, 3].item() > 0.5)

        # Check whether this domain observes true object linear velocity (5/8 domains; NaN on PushT/OGB!)
        vel_rms_dom = float(T[:, :, :, is_obj, 9:12].pow(2).mean().sqrt().item())
        has_obj_vel = (vel_rms_dom > 1e-4)

        phys_mult, phys_unit = _phys_pos_scale_cm_or_px(dom)
        dom_res = dict(phys_unit=phys_unit, has_obj_vel=has_obj_vel)

        for h_tag, h_idx in [('H1', 0), ('H5', 4)]:
            p_h = P[:, :, h_idx]     # (N, 4, 7, 18)
            t_h = T[:, :, h_idx]

            # ---- Family 1: Counterfactual Action-Effect Difference on independent 5-action pairs (1,2) & (2,3) ----
            dp_p = torch.cat([p_h[:, 1] - p_h[:, 2], p_h[:, 2] - p_h[:, 3]], dim=0)  # (2N, 7, 18)
            dp_t = torch.cat([t_h[:, 1] - t_h[:, 2], t_h[:, 2] - t_h[:, 3]], dim=0)
            # Diagnostic isotropic fork pair (k=0 vs k=1)
            f01_p = p_h[:, 0] - p_h[:, 1]
            f01_t = t_h[:, 0] - t_h[:, 1]

            obj_dp_p3, obj_dp_t3 = dp_p[:, is_obj, :3], dp_t[:, is_obj, :3]
            all_dp_p3, all_dp_t3 = dp_p[:, all_phys, :3], dp_t[:, all_phys, :3]
            ee_dp_p3, ee_dp_t3 = dp_p[:, is_ee, :3], dp_t[:, is_ee, :3]

            pair_shift = obj_dp_t3.norm(dim=-1).amax(dim=-1)  # (2N,)
            moved_m = pair_shift > 0.02
            still_m = pair_shift < 0.005

            if int(moved_m.sum()) >= 4:
                c_pos_eff_r2 = _r2_flat(obj_dp_p3[moved_m], obj_dp_t3[moved_m])
                c_pos_eff_rmse = _rmse_flat(obj_dp_p3[moved_m], obj_dp_t3[moved_m])
                c_pos_eff_nrmse = _nrmse_flat(obj_dp_p3[moved_m], obj_dp_t3[moved_m])
            else:
                c_pos_eff_r2, c_pos_eff_rmse, c_pos_eff_nrmse = 0.0, 0.0, 0.0

            pos_eff_rmse = _rmse_flat(obj_dp_p3, obj_dp_t3)
            all_eff_rmse = _rmse_flat(all_dp_p3, all_dp_t3)
            ct_rmse = float(obj_dp_p3[still_m].pow(2).mean().sqrt().item()) if int(still_m.sum()) >= 4 else 0.0
            pos_amp = float(obj_dp_p3.pow(2).mean().sqrt().item() / max(obj_dp_t3.pow(2).mean().sqrt().item(), 1e-8))

            # ---- Family 2: Direct Motion / Displacement Prediction `p_{t+h} - p_t` on branches k=(1,2,3) ----
            # Mathematically: `RMSE(disp_p, disp_t) == RMSE(p_h[:, 1:], t_h[:, 1:])` = exact endpoint 3D RMSE!
            disp_p = p_h[:, 1:] - x0[:, None]   # (N, 3, 7, 18)
            disp_t = t_h[:, 1:] - x0[:, None]
            obj_disp_p3, obj_disp_t3 = disp_p[:, :, is_obj, :3], disp_t[:, :, is_obj, :3]
            all_disp_p3, all_disp_t3 = disp_p[:, :, all_phys, :3], disp_t[:, :, all_phys, :3]
            ee_disp_p3, ee_disp_t3 = disp_p[:, :, is_ee, :3], disp_t[:, :, is_ee, :3]

            disp_shift = obj_disp_t3.norm(dim=-1).amax(dim=-1)  # (N, 3)
            d_moved_m = disp_shift > 0.02
            if int(d_moved_m.sum()) >= 4:
                c_pos_disp_r2 = _r2_flat(obj_disp_p3[d_moved_m], obj_disp_t3[d_moved_m])
                c_pos_disp_rmse = _rmse_flat(obj_disp_p3[d_moved_m], obj_disp_t3[d_moved_m])
            else:
                c_pos_disp_r2, c_pos_disp_rmse = 0.0, 0.0

            pos_disp_rmse = _rmse_flat(obj_disp_p3, obj_disp_t3)
            all_disp_rmse = _rmse_flat(all_disp_p3, all_disp_t3)

            # ---- Decoupled Auxiliary Kinematics (NEVER summed into 3D Position!) ----
            rot_eff_r2 = _r2_flat(dp_p[:, is_obj, 3:9], dp_t[:, is_obj, 3:9])
            rot_disp_r2 = _r2_flat(disp_p[:, :, is_obj, 3:9], disp_t[:, :, is_obj, 3:9])
            rot_err_deg = _geodesic_deg_from_rot6(p_h[:, 1:, is_obj, 3:9], t_h[:, 1:, is_obj, 3:9])

            if has_obj_vel:
                vel_eff_r2 = _r2_flat(dp_p[:, is_obj, 9:12], dp_t[:, is_obj, 9:12])
                vel_eff_rmse = _rmse_flat(dp_p[:, is_obj, 9:12], dp_t[:, is_obj, 9:12])
                vel_disp_r2 = _r2_flat(disp_p[:, :, is_obj, 9:12], disp_t[:, :, is_obj, 9:12])
                vel_disp_rmse = _rmse_flat(disp_p[:, :, is_obj, 9:12], disp_t[:, :, is_obj, 9:12])
            else:
                vel_eff_r2 = vel_eff_rmse = vel_disp_r2 = vel_disp_rmse = float('nan')

            if has_pro:
                pr_p, pr_t = PP[:, :, h_idx], TP[:, :, h_idx]
                pr_disp_p = pr_p[:, 1:] - pro0[:, None]
                pr_disp_t = pr_t[:, 1:] - pro0[:, None]
                pr_dp_p = torch.cat([pr_p[:, 1] - pr_p[:, 2], pr_p[:, 2] - pr_p[:, 3]], dim=0)
                pr_dp_t = torch.cat([pr_t[:, 1] - pr_t[:, 2], pr_t[:, 2] - pr_t[:, 3]], dim=0)
                pro_disp_r2 = _r2_flat(pr_disp_p, pr_disp_t)
                pro_eff_r2 = _r2_flat(pr_dp_p, pr_dp_t)
            else:
                pro_disp_r2, pro_eff_r2 = float('nan'), float('nan')

            # Explicit Legacy Reference Columns (clearly labeled Abs12 / Raw12 — NOT primary displacement!)
            leg_abs12_r2 = _r2_flat(p_h[:, :, is_obj, :12], t_h[:, :, is_obj, :12])
            leg_raw12_eff_r2 = _r2_flat(dp_p[:, is_obj, :12], dp_t[:, is_obj, :12])

            # ---- Graph Edge Proxy Metrics + Motion-Derived Contact-Event Proxy AUROC & AP ----
            graph_m = {}
            if EP is not None:
                ep_h = EP[:, :, h_idx]
                oi = torch.where(is_obj)[0]
                ei = torch.where(is_ee)[0]
                pi = torch.where(role0[:, 3] > 0.5)[0]

                ee_to_obj = ep_h[:, :, oi][:, :, :, ei]         # (N, 4, n_obj, n_ee)
                obj_to_ee = ep_h[:, :, ei][:, :, :, oi]
                # Motion-derived contact-event label per (sample, branch, obj): `||p_obj(t+h) - p_obj(t)|| > 0.02`
                # Explicitly labeled as motion-derived contact proxy (NOT ground-truth simulator contact force!)
                obj_mv = (t_h[:, :, oi, :3] - x0[:, None, oi, :3]).norm(dim=-1)  # (N, 4, n_obj)
                ep_obj_max = ee_to_obj.amax(dim=-1)                               # (N, 4, n_obj)
                y_bin = (obj_mv > 0.02).reshape(-1).numpy().astype(np.int32)
                y_score = ep_obj_max.reshape(-1).numpy().astype(np.float64)
                if len(np.unique(y_bin)) == 2:
                    c_auroc = float(roc_auc_score(y_bin, y_score))
                    c_ap = float(average_precision_score(y_bin, y_score))
                else:
                    c_auroc, c_ap = float('nan'), float('nan')

                c_m = obj_mv.amax(dim=-1) > 0.02
                nc_m = obj_mv.amax(dim=-1) < 0.005
                ep_c = float(ee_to_obj[c_m].mean().item()) if int(c_m.sum()) > 0 else 0.0
                ep_nc = float(ee_to_obj[nc_m].mean().item()) if int(nc_m.sum()) > 0 else 0.0

                graph_m = dict(
                    label_type='learned_edge_gate_and_motion_derived_contact_proxy',
                    ep_ee_to_obj=float(ee_to_obj.mean().item()),
                    ep_ee_to_obj_contact=ep_c,
                    ep_ee_to_obj_noncontact=ep_nc,
                    ep_contact_ratio=float(ep_c / max(ep_nc, 1e-4)),
                    ep_contact_proxy_auroc=c_auroc,
                    ep_contact_proxy_ap=c_ap,
                    ep_obj_to_ee=float(obj_to_ee.mean().item()),
                    ep_pro_to_ee=float(ep_h[:, :, ei][:, :, :, pi].mean().item()) if len(pi) > 0 else 0.0,
                    ep_ee_to_pro=float(ep_h[:, :, pi][:, :, :, ei].mean().item()) if len(pi) > 0 else 0.0,
                    ep_pro_to_obj=float(ep_h[:, :, oi][:, :, :, pi].mean().item()) if len(pi) > 0 else 0.0,
                    ep_obj_to_pro=float(ep_h[:, :, pi][:, :, :, oi].mean().item()) if len(pi) > 0 else 0.0,
                    ep_obj_to_obj=float(ep_h[:, :, oi][:, :, :, oi].sum().item() / max(1, ep_h.size(0) * 4 * len(oi) * (len(oi) - 1))) if len(oi) > 1 else 0.0,
                )

            dom_res[h_tag] = dict(
                # PRIMARY FAMILY A: 3D Position Counterfactual Action-Effect Difference (Passive & All!)
                Passive_PosEff_R2=_r2_flat(obj_dp_p3, obj_dp_t3),
                Passive_PosEff_RMSE=pos_eff_rmse,
                Passive_PosEff_RMSE_phys=pos_eff_rmse * phys_mult,
                Passive_PosEff_nRMSE=_nrmse_flat(obj_dp_p3, obj_dp_t3),
                Passive_ContactPosEff_R2=c_pos_eff_r2,
                Passive_ContactPosEff_RMSE=c_pos_eff_rmse,
                Passive_ContactPosEff_nRMSE=c_pos_eff_nrmse,
                Passive_PosAmpRatio=pos_amp,
                Passive_PosCT_RMSE=ct_rmse,
                Passive_PosCT_RMSE_phys=ct_rmse * phys_mult,
                Passive_MoveFrac=float(moved_m.float().mean().item()),
                Fork01_Passive_PosEff_R2=_r2_flat(f01_p[:, is_obj, :3], f01_t[:, is_obj, :3]),
                Fork01_Passive_PosEff_RMSE=_rmse_flat(f01_p[:, is_obj, :3], f01_t[:, is_obj, :3]),
                All_PosEff_R2=_r2_flat(all_dp_p3, all_dp_t3),
                All_PosEff_RMSE=all_eff_rmse,
                All_PosEff_RMSE_phys=all_eff_rmse * phys_mult,
                All_PosEff_nRMSE=_nrmse_flat(all_dp_p3, all_dp_t3),
                Robot_PosEff_R2=_r2_flat(ee_dp_p3, ee_dp_t3),
                Robot_PosEff_RMSE=_rmse_flat(ee_dp_p3, ee_dp_t3),
                # PRIMARY FAMILY B: 3D Position Direct Displacement Prediction (Passive & All!)
                Passive_PosDisp_R2=_r2_flat(obj_disp_p3, obj_disp_t3),
                Passive_PosDisp_RMSE=pos_disp_rmse,
                Passive_PosDisp_RMSE_phys=pos_disp_rmse * phys_mult,
                Passive_PosDisp_nRMSE=_nrmse_flat(obj_disp_p3, obj_disp_t3),
                Passive_ContactPosDisp_R2=c_pos_disp_r2,
                Passive_ContactPosDisp_RMSE=c_pos_disp_rmse,
                All_PosDisp_R2=_r2_flat(all_disp_p3, all_disp_t3),
                All_PosDisp_RMSE=all_disp_rmse,
                All_PosDisp_RMSE_phys=all_disp_rmse * phys_mult,
                All_PosDisp_nRMSE=_nrmse_flat(all_disp_p3, all_disp_t3),
                Robot_PosDisp_R2=_r2_flat(ee_disp_p3, ee_disp_t3),
                Robot_PosDisp_RMSE=_rmse_flat(ee_disp_p3, ee_disp_t3),
                # AUXILIARY DECOUPLED KINEMATICS
                Passive_RotEff_R2=rot_eff_r2,
                Passive_RotDisp_R2=rot_disp_r2,
                Passive_RotErr_deg=rot_err_deg,
                Passive_VelEff_R2=vel_eff_r2,
                Passive_VelEff_RMSE=vel_eff_rmse,
                Passive_VelDisp_R2=vel_disp_r2,
                Passive_VelDisp_RMSE=vel_disp_rmse,
                Proprio_Disp_R2=pro_disp_r2,
                Proprio_Eff_R2=pro_eff_r2,
                # EXPLICIT LEGACY REFERENCE COLUMNS (Abs12 / Raw12 — NOT primary displacement!)
                Legacy_AbsState12_R2=leg_abs12_r2,
                Legacy_Raw12_Eff_R2=leg_raw12_eff_r2,
                graph_proxy=graph_m,
            )
        per_domain[dom] = dom_res

    def _agg(dom_list):
        out_s = {}
        for h_tag in ('H1', 'H5'):
            s = {}
            keys = [k for k in per_domain[dom_list[0]][h_tag].keys() if k != 'graph_proxy']
            for k in keys:
                vals = [per_domain[dom][h_tag][k] for dom in dom_list]
                vals = [v for v in vals if isinstance(v, (int, float)) and not math.isnan(v)]
                s[k] = float(np.mean(vals)) if vals else float('nan')
            if per_domain[dom_list[0]][h_tag]['graph_proxy']:
                gp = {}
                for gk in per_domain[dom_list[0]][h_tag]['graph_proxy'].keys():
                    if gk == 'label_type':
                        gp[gk] = per_domain[dom_list[0]][h_tag]['graph_proxy'][gk]
                        continue
                    gvals = [per_domain[dom][h_tag]['graph_proxy'][gk] for dom in dom_list]
                    gvals = [v for v in gvals if isinstance(v, (int, float)) and not math.isnan(v)]
                    gp[gk] = float(np.mean(gvals)) if gvals else float('nan')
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
def evaluate_analytical_baselines_s57(split_data):
    """Zero-cost analytical reference baselines (`baseline_identity_x0` & `baseline_oracle_no_act`)."""
    pred_id, pred_noact = {}, {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        x0 = d['ent_hist'][:, 2:3, None, :, :].expand_as(d['ent_fut']).float()
        p0 = d['pro_hist'][:, 2:3, None, :].expand_as(d['pro_fut']).float()
        pred_id[dom] = (x0, p0, None)

        x_mean = d['ent_fut'].float().mean(dim=1, keepdim=True).expand_as(d['ent_fut'])
        p_mean = d['pro_fut'].float().mean(dim=1, keepdim=True).expand_as(d['pro_fut'])
        pred_noact[dom] = (x_mean, p_mean, None)

    return dict(
        baseline_identity_x0=_compute_metrics_from_predictions('baseline_identity_x0', split_data, pred_id),
        baseline_oracle_no_act=_compute_metrics_from_predictions('baseline_oracle_no_act', split_data, pred_noact),
    )


@torch.no_grad()
def evaluate_model_decomposed_s57(model_kind, model, split_data, device, readout_head=None, cf_jepa_prosp=False, bs=64):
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
            b = {k: v[lo:hi].to(device) for k, v in d.items()}
            if is_whatif:
                exo_w = 1.0 if model.exo_mode == 'neural' else 0.0
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    out = model.forward_batch(b, gate_soft=0.25, exo_weight=exo_w, return_inv=False)
                preds_pose.append(out['pose'].float().cpu())
                preds_pro.append(out['proprio'].float().cpu())
                ep_all.append(out['e_prob'].float().cpu())
            else:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    o_pred = decode_rollout_with_readout_s57(
                        model, readout_head, b['obs_hist'], b['act_hist_raw'],
                        b['a_raw_seq'], b['obs_mask'], b['domain_id'], hist_valid=b['hist_valid'],
                    )['obs_seq'].float()
                    if cf_jepa_prosp:
                        o_prev_h = torch.cat([torch.zeros_like(b['obs_hist'][:, 0:1]), b['obs_hist'][:, 0:2]], dim=1)
                        a_prev_h = torch.cat([torch.zeros_like(b['act_hist_raw'][:, 0:1]), b['act_hist_raw'][:, 0:1]], dim=1)
                        hv_prev = torch.cat([torch.zeros_like(b['hist_valid'][:, 0:1]), b['hist_valid'][:, 0:2]], dim=1)
                        hv_prev[:, -1] = 1.0
                        a_last = b['act_hist_raw'][:, 1:2, None, :, :]
                        o_pred_t = decode_rollout_with_readout_s57(
                            model, readout_head, o_prev_h, a_prev_h, a_last,
                            b['obs_mask'], b['domain_id'], hist_valid=hv_prev,
                        )['obs_seq'][:, 0, 0].float()
                        do_t = ((b['obs_hist'][:, 2] - o_pred_t) * b['obs_mask']).clamp(-5.0, 5.0)
                        o_pred = o_pred + do_t[:, None, None, :]
                x_p, pro_p = official_obs_to_pure_graph_torch(dom, o_pred)
                preds_pose.append(x_p.float().cpu())
                preds_pro.append(pro_p.float().cpu())

        pred_map[dom] = (
            torch.cat(preds_pose, dim=0),
            torch.cat(preds_pro, dim=0),
            torch.cat(ep_all, dim=0) if ep_all else None,
        )

    return _compute_metrics_from_predictions(model_kind, split_data, pred_map)


def train_whatif_s57(variant, steps=4000, bs_per_dom=16, lr=2.0e-3, seed=5701, device='cuda'):
    RES_S57.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    train_data = load_split_all8_s57('train')
    val_data = load_split_all8_s57('val')
    contact_idx_np = _build_contact_indices(train_data)
    pro_m, pro_s, sc_c, sc_d, cm_c, cm_d, sc_ec, sc_ed = compute_train_norm_stats_whatif_s57(train_data)
    train_gpu = stage_split_on_gpu_s57(train_data, WHATIF_GPU_KEYS_S57, dev)
    contact_idx_gpu = {dom: torch.as_tensor(arr, device=dev, dtype=torch.long) for dom, arr in contact_idx_np.items()}
    del train_data

    # EXACT Single-Factor Alignment (Codex 87 Item 9):
    #   1. Seed right before model init (where `neural_exo_*` is created LAST) -> BIT-IDENTICAL shared init!
    #   2. Dedicated `batch_gen` -> BIT-IDENTICAL minibatch sequence across `full` / `no_exo` / all ablations!
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = WHATIF_CONFIGS_S57[variant]
    model = PureNeuralSCMWhatIfV8(**cfg).to(dev)
    model.set_norm_stats(pro_m, pro_s, sc_c, sc_d, cm_c, cm_d, sc_ec, sc_ed)
    ema_model = copy.deepcopy(model).eval()
    batch_gen = torch.Generator(device=dev).manual_seed(seed + 10000)

    n_params = sum(p.numel() for p in model.parameters())
    print(f'=== Training {variant} ({cfg["arch_ver"]}, {n_params:,} params, steps={steps}, bs={bs_per_dom}/dom, dev={dev}) ===', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)

    def _lr_mult(st):
        if st <= 100:
            return float(st) / 100.0
        prog = float(st - 100) / max(1.0, float(steps - 100))
        return 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)

    best_score = -1e9
    best_state = None
    best_step = 0
    t0 = time.monotonic()
    history = []

    for step in range(1, steps + 1):
        model.train()
        batch = sample_balanced_batch_s57(
            train_gpu, bs_per_dom, None, dev,
            contact_idx=contact_idx_gpu, contact_prob=0.60, gpu_staged=True, torch_gen=batch_gen,
        )
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            loss, parts = compute_whatif_v8_loss(model, batch, step=step, total_steps=steps, return_parts=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()

        ema_decay = min(0.994, 1.0 - 1.0 / max(5.0, float(step)))
        with torch.no_grad():
            for pe, pm in zip(ema_model.parameters(), model.parameters()):
                pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)

        if step in (250, 500, 1000, 1500, 2000, 2500, 3000, 3500, steps) or (step % 500 == 0):
            ev = evaluate_model_decomposed_s57(variant, ema_model, val_data, dev, bs=64)
            s1, s5 = ev['summary']['H1'], ev['summary']['H5']
            m1, m5 = ev['summary_mujoco_pusht5']['H1'], ev['summary_mujoco_pusht5']['H5']
            # Strictly unconfounded 3D passive-object validation selection (User 88/89: ZERO Abs12, ZERO 12D mixing!)
            val_score = (
                0.35 * s1['Passive_PosEff_R2'] + 0.35 * s5['Passive_PosEff_R2']
                + 0.15 * s1['Passive_PosDisp_R2'] + 0.15 * s5['Passive_PosDisp_R2']
            )
            gp = s1.get('graph_proxy', {})
            ep_c = gp.get('ep_ee_to_obj_contact', 0.0)
            ep_nc = gp.get('ep_ee_to_obj_noncontact', 0.0)
            auroc = gp.get('ep_contact_proxy_auroc', float('nan'))
            elapsed = time.monotonic() - t0
            print(
                f'  [{variant}] st={step:4d}/{steps} ({elapsed / step:.2f}s) L={float(loss):.2f} '
                f'| 8D H1: PosEff={s1["Passive_PosEff_R2"]*100:5.1f}% (RMSE={s1["Passive_PosEff_RMSE"]:.3f}) '
                f'PosDisp={s1["Passive_PosDisp_R2"]*100:5.1f}% '
                f'| H5: PosEff={s5["Passive_PosEff_R2"]*100:5.1f}% PosDisp={s5["Passive_PosDisp_R2"]*100:5.1f}% '
                f'| 5D H1/H5 PosEff={m1["Passive_PosEff_R2"]*100:4.1f}%/{m5["Passive_PosEff_R2"]*100:4.1f}% '
                f'| ep={ep_c:.2f}/{ep_nc:.2f} AUC={auroc:.2f}',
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
        bs_per_dom=int(bs_per_dom),
        steps=int(steps),
        best_step=best_step,
        best_val_score=best_score,
        train_seconds=float(time.monotonic() - t0),
        model_state=best_state,
        history=history,
    )
    out_p = RES_S57 / f'wm_s57_{variant}.pt'
    torch.save(ckpt, out_p)
    print(f'[SAVED] {out_p} (best_step={best_step}, best_val_score={best_score:.4f}, dt={ckpt["train_seconds"]:.1f}s)', flush=True)


def train_jepa_s57(variant, steps=3000, readout_steps=1500, bs_per_dom=128, lr=2e-4, seed=5701, device='cuda'):
    RES_S57.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_data = load_split_all8_s57('train')
    val_data = load_split_all8_s57('val')
    obs_m, obs_s = compute_train_obs_norm_jepa_s57(train_data)
    train_gpu = stage_split_on_gpu_s57(train_data, JEPA_GPU_KEYS_S57, dev)
    del train_data
    batch_gen = torch.Generator(device=dev).manual_seed(seed + 20000)

    cfg = JEPA_CONFIGS_S57[variant]
    model = PaperAlignedJEPAS56(act_block_dim=BLOCK_FLAT_DIM_S57, with_lookback=cfg['with_lookback']).to(dev)
    model.set_obs_norm(obs_m, obs_s)
    sigreg = OfficialLeWMSIGReg(knots=17, num_proj=1024).to(dev)

    n_params = sum(p.numel() for p in model.parameters())
    print(f'=== Phase 1 Training {variant} ({n_params:,} params, steps={steps}, bs={bs_per_dom}/dom, dev={dev}) ===', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    t0 = time.monotonic()
    for step in range(1, steps + 1):
        model.train()
        batch = sample_balanced_batch_s57(train_gpu, bs_per_dom, None, dev, gpu_staged=True, torch_gen=batch_gen)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            loss, parts = compute_paper_aligned_jepa_loss_s57(
                model, sigreg, batch,
                use_fork=cfg['use_fork'], lam_sig=cfg['lam_sig'],
                lam_fork=cfg['lam_fork'], lam_look=cfg['lam_look'],
                return_parts=True,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (500, 1000, 1500, 2000, 2500, steps):
            dt = time.monotonic() - t0
            p_str = ' '.join(f'{k}={float(v):.4f}' for k, v in parts.items())
            print(f'  [{variant}] step={step:4d}/{steps} ({dt / step:.2f}s/st) loss={float(loss):.4f} | {p_str}', flush=True)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    phase1_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    readout = PostHocStateReadoutS55(embed_dim=model.embed_dim).to(dev)
    ro_opt = torch.optim.AdamW(readout.parameters(), lr=1e-3, weight_decay=1e-4)
    ro_sched = torch.optim.lr_scheduler.CosineAnnealingLR(ro_opt, T_max=readout_steps, eta_min=1e-4)
    for step in range(1, readout_steps + 1):
        readout.train()
        batch = sample_balanced_batch_s57(train_gpu, bs_per_dom, None, dev, gpu_staged=True, torch_gen=batch_gen)
        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                h_all = model.encode_obs(
                    torch.cat([batch['obs_hist'], batch['obs_fut'].flatten(1, 2)], dim=1),
                    batch['obs_mask'], batch['domain_id'],
                ).float()
            o_all = torch.cat([batch['obs_hist'], batch['obs_fut'].flatten(1, 2)], dim=1)
            o_norm = model.normalize_obs(o_all, batch['obs_mask'], batch['domain_id'])
        pred_o = readout(h_all, batch['obs_mask'], batch['domain_id'])
        m = batch['obs_mask'][:, None, :]
        l_ro = ((pred_o - o_norm).pow(2) * m).sum() / (m.sum() * h_all.size(1)).clamp_min(1.0)
        ro_opt.zero_grad(set_to_none=True)
        l_ro.backward()
        torch.nn.utils.clip_grad_norm_(readout.parameters(), 2.0)
        ro_opt.step()
        ro_sched.step()

    max_drift = max(float((model.state_dict()[k].detach().cpu() - phase1_snap[k]).abs().max().item()) for k in phase1_snap)
    assert max_drift == 0.0, f'Phase-1 JEPA drift detected: {max_drift}'

    ev = evaluate_model_decomposed_s57(variant, model, val_data, dev, readout_head=readout, bs=64)
    s1, s5 = ev['summary']['H1'], ev['summary']['H5']
    print(
        f'  [{variant}] VAL H1: PosEff={s1["Passive_PosEff_R2"]*100:5.1f}% PosDisp={s1["Passive_PosDisp_R2"]*100:5.1f}% '
        f'| H5: PosEff={s5["Passive_PosEff_R2"]*100:5.1f}% PosDisp={s5["Passive_PosDisp_R2"]*100:5.1f}% | drift={max_drift:.1e}',
        flush=True,
    )

    ckpt = dict(
        variant=variant, config=cfg, n_params=n_params, phase1_drift=max_drift,
        train_seconds=float(time.monotonic() - t0), model_state=phase1_snap,
        readout_state={k: v.detach().cpu().clone() for k, v in readout.state_dict().items()},
    )
    out_p = RES_S57 / f'wm_s57_{variant}.pt'
    torch.save(ckpt, out_p)
    print(f'[SAVED] {out_p} (drift={max_drift:.1e}, dt={ckpt["train_seconds"]:.1f}s)', flush=True)


def load_model_s57(model_kind, device, load_readout=False, ckpt_dir=None):
    dev = torch.device(device)
    if model_kind == 'random_ref':
        return None, None, {}
    base = RES_S57 if ckpt_dir is None else ckpt_dir
    ckpt_kind = 'lewm_s57' if model_kind == 'cf_jepa_s57' else model_kind
    ckpt = torch.load(base / f'wm_s57_{ckpt_kind}.pt', map_location='cpu', weights_only=False)
    if ckpt_kind in WHATIF_CONFIGS_S57:
        cfg = dict(ckpt['config'])
        # Backward compatibility for archived v8.0 checkpoints!
        if 'arch_ver' not in cfg:
            cfg['arch_ver'] = 'v8.0'
            cfg.setdefault('width', 112)
            cfg.setdefault('edge_dim', 192)
        m = PureNeuralSCMWhatIfV8(**cfg).to(dev)
        m.load_state_dict(ckpt['model_state'], strict=True)
        m.eval()
        return m, None, ckpt
    m = PaperAlignedJEPAS56(act_block_dim=BLOCK_FLAT_DIM_S57, with_lookback=ckpt['config']['with_lookback']).to(dev)
    m.load_state_dict(ckpt['model_state'], strict=True)
    m.eval()
    ro = None
    if load_readout:
        ro = PostHocStateReadoutS55(embed_dim=m.embed_dim).to(dev)
        ro.load_state_dict(ckpt['readout_state'], strict=True)
        ro.eval()
    return m, ro, ckpt


@torch.no_grad()
def _extract_jepa_fork_latents(m, d, dom, dev):
    adim = int(OFFICIAL_SPEC_S57[dom]['act_dim'])
    n = len(d['domain_id'])
    hp0_l, hp1_l, ht0_l, ht1_l = [], [], [], []
    for lo in range(0, n, 128):
        hi = min(n, lo + 128)
        b = {k: v[lo:hi].to(dev) for k, v in d.items()}
        ah = flatten_action_block(b['act_hist_raw'])
        a0 = flatten_action_block(b['a_raw_seq'][:, 0, 0:1])
        a1 = flatten_action_block(b['a_raw_seq'][:, 1, 0:1])
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            h_ctx = m.encode_obs(b['obs_hist'], b['obs_mask'], b['domain_id'])
            hp0 = m.predict_window(h_ctx, torch.cat([ah, a0], dim=1), b['domain_id'])[:, -1].float()
            hp1 = m.predict_window(h_ctx, torch.cat([ah, a1], dim=1), b['domain_id'])[:, -1].float()
            ht0 = m.encode_obs(b['obs_fut'][:, 0, 0], b['obs_mask'], b['domain_id']).float()
            ht1 = m.encode_obs(b['obs_fut'][:, 1, 0], b['obs_mask'], b['domain_id']).float()
        hp0_l.append(hp0.cpu()); hp1_l.append(hp1.cpu())
        ht0_l.append(ht0.cpu()); ht1_l.append(ht1.cpu())
    hp0 = torch.cat(hp0_l); hp1 = torch.cat(hp1_l)
    ht0 = torch.cat(ht0_l); ht1 = torch.cat(ht1_l)
    dh_p = (hp0 - hp1).numpy()
    dh_t = (ht0 - ht1).numpy()
    da = (d['a_raw_seq'][:, 0, 0, :, :adim] - d['a_raw_seq'][:, 1, 0, :, :adim]).flatten(1).float().numpy()
    # Physical state target `o_fut[:, 0, 0]` (masked active dims) for Fork-JEPA `M-ID` state probe!
    om = d['obs_mask'][0] > 0.5
    s0 = d['obs_fut'][:, 0, 0, om].float().numpy()
    ds = (d['obs_fut'][:, 0, 0, om] - d['obs_fut'][:, 1, 0, om]).float().numpy()
    ep_seeds = d['ep_seed'].numpy()
    return dict(hp0=hp0.numpy(), ht0=ht0.numpy(), dh_p=dh_p, dh_t=dh_t, da=da, s0=s0, ds=ds, ep_seeds=ep_seeds)


@torch.no_grad()
def evaluate_mid_s57(variants, device='cuda'):
    """Fork-JEPA App. C.1 Aligned `RidgeCV` Probes (`M-ID`, `M-ID-Δ`, `M-ID-act`) on Root-Level Split + Train-Fit Frozen!"""
    dev = torch.device(device)
    alphas = np.logspace(-2, 4, 25)
    train_data = load_split_all8_s57('train')
    out = dict(
        protocol='Fork-JEPA App. C.1 RidgeCV (root-level 50/50 split on held-out fork roots, disjoint from train & 9M CEM seeds) + secondary train-fit frozen probe.',
        alphas_min=float(alphas[0]), alphas_max=float(alphas[-1]),
    )

    # Pre-extract train latents for secondary train-fit frozen probe
    train_lat = {var: {} for var in variants}
    for var in variants:
        m, _, _ = load_model_s57(var, dev, load_readout=False)
        for dom in OFFICIAL_DOMAINS_S54:
            train_lat[var][dom] = _extract_jepa_fork_latents(m, train_data[dom], dom, dev)

    for split in ('val', 'test'):
        data = load_split_all8_s57(split)
        out[split] = {}
        for var in variants:
            m, _, _ = load_model_s57(var, dev, load_readout=False)
            per_dom = {}
            for dom in OFFICIAL_DOMAINS_S54:
                ex = _extract_jepa_fork_latents(m, data[dom], dom, dev)
                tr = train_lat[var][dom]
                adim = int(OFFICIAL_SPEC_S57[dom]['act_dim'])
                m_d = BLOCK_STEPS_S57 * adim

                # 1. Exact latent difference matching `M-ID-Δ` (latent space) & cosine
                dh_p, dh_t = ex['dh_p'], ex['dh_t']
                mid_delta_lat = float(1.0 - np.sum((dh_p - dh_t) ** 2) / max(np.sum(dh_t ** 2), 1e-8))
                cos_n = np.sum(dh_p * dh_t, axis=-1) / np.maximum(np.linalg.norm(dh_p, axis=-1) * np.linalg.norm(dh_t, axis=-1), 1e-8)
                mid_cos = float(np.mean(cos_n))

                # 2. Deterministic ROOT-LEVEL 50/50 split (no same `ep_seed` across fit/eval!) per Fork-JEPA App. C.1
                uniq_seeds = np.sort(np.unique(ex['ep_seeds']))
                fit_seeds = set(uniq_seeds[:len(uniq_seeds) // 2].tolist())
                fit_m = np.array([int(s) in fit_seeds for s in ex['ep_seeds']])
                ev_m = ~fit_m

                # (a) Fork-JEPA `M-ID`: RidgeCV(hp0 -> s0) on root-level held-out split
                rc_s = RidgeCV(alphas=alphas).fit(ex['hp0'][fit_m], ex['s0'][fit_m])
                mid_state_r2 = _r2_flat(torch.from_numpy(rc_s.predict(ex['hp0'][ev_m])), torch.from_numpy(ex['s0'][ev_m]))

                # (b) Fork-JEPA `M-ID-Δ_pred` (App. C.1): fit RidgeCV on MEASURED `dh_t -> ds`, freeze, apply to PREDICTED `dh_p`!
                rc_ds = RidgeCV(alphas=alphas).fit(dh_t[fit_m], ex['ds'][fit_m])
                mid_ds_meas_r2 = _r2_flat(torch.from_numpy(rc_ds.predict(dh_t[ev_m])), torch.from_numpy(ex['ds'][ev_m]))
                mid_ds_pred_r2 = _r2_flat(torch.from_numpy(rc_ds.predict(dh_p[ev_m])), torch.from_numpy(ex['ds'][ev_m]))

                # (c) Action-difference probe `RidgeCV(dh_p -> da)` on root-level held-out split
                rc_a = RidgeCV(alphas=alphas).fit(dh_p[fit_m], ex['da'][fit_m])
                mid_act_root_r2 = _r2_flat(torch.from_numpy(rc_a.predict(dh_p[ev_m])), torch.from_numpy(ex['da'][ev_m]))

                # (d) Secondary strictly train-fit frozen RidgeCV probes (zero held-out fitting!)
                rc_a_tr = RidgeCV(alphas=alphas).fit(tr['dh_p'], tr['da'])
                mid_act_trainfit_r2 = _r2_flat(torch.from_numpy(rc_a_tr.predict(dh_p)), torch.from_numpy(ex['da']))
                rc_ds_tr = RidgeCV(alphas=alphas).fit(tr['dh_t'], tr['ds'])
                mid_ds_trainfit_r2 = _r2_flat(torch.from_numpy(rc_ds_tr.predict(dh_p)), torch.from_numpy(ex['ds']))

                per_dom[dom] = dict(
                    m_d=m_d,
                    n_fit_roots=int(fit_m.sum()),
                    n_eval_roots=int(ev_m.sum()),
                    mid_delta_lat=mid_delta_lat,
                    mid_cos=mid_cos,
                    mid_state_r2=mid_state_r2,
                    mid_ds_meas_r2=mid_ds_meas_r2,
                    mid_ds_pred_r2=mid_ds_pred_r2,
                    mid_act_root_r2=mid_act_root_r2,
                    mid_act_trainfit_r2=mid_act_trainfit_r2,
                    mid_ds_trainfit_r2=mid_ds_trainfit_r2,
                )
            out[split][var] = dict(
                mean_mid_delta_lat=float(np.mean([v['mid_delta_lat'] for v in per_dom.values()])),
                mean_mid_cos=float(np.mean([v['mid_cos'] for v in per_dom.values()])),
                mean_mid_state_r2=float(np.mean([v['mid_state_r2'] for v in per_dom.values()])),
                mean_mid_ds_meas_r2=float(np.mean([v['mid_ds_meas_r2'] for v in per_dom.values()])),
                mean_mid_ds_pred_r2=float(np.mean([v['mid_ds_pred_r2'] for v in per_dom.values()])),
                mean_mid_act_root_r2=float(np.mean([v['mid_act_root_r2'] for v in per_dom.values()])),
                mean_mid_act_trainfit_r2=float(np.mean([v['mid_act_trainfit_r2'] for v in per_dom.values()])),
                mean_mid_ds_trainfit_r2=float(np.mean([v['mid_ds_trainfit_r2'] for v in per_dom.values()])),
                per_domain=per_dom,
            )
    out_p = RES_S57 / 'mid_eval_s57.json'
    out_p.write_text(json.dumps(out, indent=2))
    print(f'[SAVED] {out_p}', flush=True)
    for var in variants:
        s = out['test'][var]
        print(
            f'  [M-ID TEST] {var:26s}: M-ID-state={s["mean_mid_state_r2"]*100:5.1f}% '
            f'M-ID-Δ(meas/pred)={s["mean_mid_ds_meas_r2"]*100:5.1f}%/{s["mean_mid_ds_pred_r2"]*100:5.1f}% '
            f'act(root/trfit)={s["mean_mid_act_root_r2"]*100:5.1f}%/{s["mean_mid_act_trainfit_r2"]*100:5.1f}% '
            f'lat_cos={s["mean_mid_cos"]:.3f}',
            flush=True,
        )


@torch.no_grad()
def run_causal_and_weight_audits_s57(device='cuda'):
    """Post-training audits on FINAL Stage 57 checkpoints (18D graph-zeroing hook, PROPRIO ablation, exo init+batch parity)."""
    dev = torch.device(device)
    test_data = load_split_all8_s57('test')

    full_m, _, full_ckpt = load_model_s57('whatif_v8_full', dev)
    noexo_m, _, noexo_ckpt = load_model_s57('whatif_v8_no_exo', dev)

    # 1. Exact single-factor state_dict diff + bit-identical shared initialization verification!
    k_full = set(full_ckpt['model_state'].keys())
    k_noexo = set(noexo_ckpt['model_state'].keys())
    diff_keys = sorted(k_full ^ k_noexo)
    all_exo_only = all(k.startswith('neural_exo_') for k in diff_keys)

    torch.manual_seed(int(full_ckpt.get('seed', 5701)))
    m_init_f = PureNeuralSCMWhatIfV8(**full_ckpt['config'])
    torch.manual_seed(int(noexo_ckpt.get('seed', 5701)))
    m_init_n = PureNeuralSCMWhatIfV8(**noexo_ckpt['config'])
    shared_keys = sorted(set(m_init_f.state_dict().keys()) & set(m_init_n.state_dict().keys()))
    max_shared_init_diff = max(
        float((m_init_f.state_dict()[k] - m_init_n.state_dict()[k]).abs().max().item())
        for k in shared_keys
    )

    # 2. Causal graph zeroing hook audit on FINAL `wm_s57_whatif_v8_full.pt` (ALL 18D channels!)
    ev_normal = evaluate_model_decomposed_s57('whatif_v8_full', full_m, test_data, dev, bs=64)
    orig_ug = full_m.use_graph
    full_m.use_graph = False
    ev_zeroed = evaluate_model_decomposed_s57('whatif_v8_full', full_m, test_data, dev, bs=64)
    full_m.use_graph = orig_ug

    max_passive_diff_zeroed_18d = 0.0
    for dom in OFFICIAL_DOMAINS_S54:
        d = {k: v[:16].to(dev) for k, v in test_data[dom].items()}
        oi = _obj_indices_for_domain(dom)
        full_m.use_graph = False
        p_z = full_m.forward_batch(d, gate_soft=0.25, exo_weight=1.0, return_inv=False)['pose']
        full_m.use_graph = orig_ug
        diff_k = (p_z[:, 1, :, oi, :] - p_z[:, 2, :, oi, :]).abs().max().item()
        max_passive_diff_zeroed_18d = max(max_passive_diff_zeroed_18d, float(diff_k))

    # 3. PROPRIO Slot-6 effective usage audit on FINAL `wm_s57_whatif_v8_full.pt` (7 articulated-robot domains)
    pro_ablate = {}
    for dom in OFFICIAL_DOMAINS_S54:
        if dom == 'pusht':
            continue
        d = {k: v[:64].to(dev) for k, v in test_data[dom].items()}
        out_n = full_m.forward_batch(d, gate_soft=0.25, exo_weight=1.0, return_inv=False)
        d_zero_pro = dict(d)
        d_zero_pro['pro_hist'] = torch.zeros_like(d['pro_hist'])
        out_z = full_m.forward_batch(d_zero_pro, gate_soft=0.25, exo_weight=1.0, return_inv=False)
        ee_m = d['role'][0, :, 1] > 0.5
        obj_m = d['role'][0, :, 0] > 0.5
        pro_ablate[dom] = dict(
            ee_pos_delta_rms=float((out_n['pose'][:, :, :, ee_m, :3] - out_z['pose'][:, :, :, ee_m, :3]).pow(2).mean().sqrt().item()),
            obj_pos_delta_rms=float((out_n['pose'][:, :, :, obj_m, :3] - out_z['pose'][:, :, :, obj_m, :3]).pow(2).mean().sqrt().item()),
            proprio_pred_delta_rms=float((out_n['proprio'] - out_z['proprio']).pow(2).mean().sqrt().item()),
            ep_pro_to_obj_max=float(out_n['e_prob'][:, :, :, obj_m, 6].abs().max().item()),
        )

    # 4. Trained weight finiteness & movement-from-init audit across ALL checkpoints
    weight_audit = {}
    for var in list(WHATIF_CONFIGS_S57.keys()) + list(JEPA_CONFIGS_S57.keys()):
        p = RES_S57 / f'wm_s57_{var}.pt'
        if not p.exists():
            continue
        ck = torch.load(p, map_location='cpu', weights_only=False)
        st = ck['model_state']
        n_nonfinite = sum(1 for v in st.values() if torch.is_floating_point(v) and not torch.isfinite(v).all())
        weight_audit[var] = dict(
            arch_ver=ck.get('arch_ver', 'jepa_s57'),
            n_params=int(ck['n_params']),
            n_keys=len(st),
            n_nonfinite=int(n_nonfinite),
            seed=ck.get('seed'),
            batch_seed=ck.get('batch_seed'),
            phase1_drift=float(ck.get('phase1_drift', 0.0)),
        )

    audit = dict(
        exo_single_factor_audit=dict(
            n_diff_keys=len(diff_keys),
            all_neural_exo_only=all_exo_only,
            shared_init_max_diff=max_shared_init_diff,
            same_seed=bool(full_ckpt.get('seed') == noexo_ckpt.get('seed')),
            same_batch_seed=bool(full_ckpt.get('batch_seed') == noexo_ckpt.get('batch_seed')),
            diff_keys=diff_keys,
        ),
        causal_graph_zeroing_hook=dict(
            normal_H1_Passive_PosEff_R2=ev_normal['summary']['H1']['Passive_PosEff_R2'],
            zeroed_H1_Passive_PosEff_R2=ev_zeroed['summary']['H1']['Passive_PosEff_R2'],
            normal_H5_Passive_PosEff_R2=ev_normal['summary']['H5']['Passive_PosEff_R2'],
            zeroed_H5_Passive_PosEff_R2=ev_zeroed['summary']['H5']['Passive_PosEff_R2'],
            normal_H1_Passive_PosEff_RMSE=ev_normal['summary']['H1']['Passive_PosEff_RMSE'],
            zeroed_H1_Passive_PosEff_RMSE=ev_zeroed['summary']['H1']['Passive_PosEff_RMSE'],
            max_passive_cf_diff_18d_when_graph_zeroed=max_passive_diff_zeroed_18d,
            zero_shortcut_verified=bool(max_passive_diff_zeroed_18d < 1e-6),
        ),
        final_graph_proxy_summary=dict(
            H1=ev_normal['summary']['H1']['graph_proxy'],
            H5=ev_normal['summary']['H5']['graph_proxy'],
        ),
        proprio_slot6_ablation=pro_ablate,
        weight_audit=weight_audit,
    )
    out_p = RES_S57 / 'trained_weight_audit_s57.json'
    out_p.write_text(json.dumps(audit, indent=2))
    print(f'[SAVED] {out_p}', flush=True)
    print(
        f'  exo diff keys={len(diff_keys)} exo_only={all_exo_only} shared_init_diff={max_shared_init_diff:.1e} '
        f'batch_seed_match={audit["exo_single_factor_audit"]["same_batch_seed"]}',
        flush=True,
    )
    print(
        f'  graph_zeroed 18D max_diff={max_passive_diff_zeroed_18d:.2e} '
        f'(H1 PosEff {ev_normal["summary"]["H1"]["Passive_PosEff_R2"]*100:.1f}% -> {ev_zeroed["summary"]["H1"]["Passive_PosEff_R2"]*100:.2f}%, '
        f'H5 PosEff {ev_normal["summary"]["H5"]["Passive_PosEff_R2"]*100:.1f}% -> {ev_zeroed["summary"]["H5"]["Passive_PosEff_R2"]*100:.2f}%)',
        flush=True,
    )


def run_cem_eval_s57(model_kind, domains=OFFICIAL_DOMAINS_S54, n_eps=32, eval_blocks=10, batch_envs=8, device='cuda'):
    RES_S57.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    goals_manifest = torch.load(DATA_S57 / 'eval_goals_s57.pt', map_location='cpu', weights_only=False)
    act_stats = torch.load(DATA_S57 / 'act_norm_stats_s57.pt', map_location='cpu', weights_only=False)

    model, readout, _ = load_model_s57(model_kind, dev, load_readout=False)
    assert readout is None, 'Readout head must NEVER be loaded during Fork-JEPA-aligned CEM!'
    adapter = Stage57GoalStateAdapter(
        model_kind=model_kind, model=model, device=dev,
        cf_jepa_prosp=(model_kind == 'cf_jepa_s57'),
    )

    out_per_dom = {}
    t0 = time.monotonic()
    for dom in domains:
        eps = goals_manifest[dom][:n_eps]
        res = evaluate_cem_goal_state_s57(
            domain=dom, adapter=adapter, goal_episodes=eps,
            act_mean=act_stats[dom]['mean'], act_std=act_stats[dom]['std'],
            eval_blocks=eval_blocks, horizon=5, num_samples=300, num_elites=30,
            num_iters=None, batch_envs=batch_envs, device=dev,
        )
        out_per_dom[dom] = res
        print(
            f'  [CEM {model_kind:24s}] {dom:16s}: goal_succ={res["final_success_rate"]*100:5.1f}% '
            f'(any={res["any_success_rate"]*100:5.1f}%) dist_red={res["mean_dist_reduction_pct"]:+6.1f}% '
            f'| off_succ={res["official_env_any_success_rate"]*100:4.1f}% off_rew={res["official_env_reward_mean"]:+6.2f} '
            f'ms={res["plan_ms_per_block"]:.1f}',
            flush=True,
        )

    summary = dict(
        model=model_kind,
        protocol='25-step reachable goal-state CEM (custom goal-state tol + separately logged official env reward/success; OGB has 3-block approach warmup before 25-step horizon)',
        n_domains=len(domains),
        n_episodes_per_domain=n_eps,
        eval_blocks=eval_blocks,
        mean_final_success_rate=float(np.mean([out_per_dom[d]['final_success_rate'] for d in domains])),
        mean_any_success_rate=float(np.mean([out_per_dom[d]['any_success_rate'] for d in domains])),
        mean_dist_reduction_pct=float(np.mean([out_per_dom[d]['mean_dist_reduction_pct'] for d in domains])),
        mean_best_dist_reduction_pct=float(np.mean([out_per_dom[d]['mean_best_dist_reduction_pct'] for d in domains])),
        mean_official_env_any_success_rate=float(np.mean([out_per_dom[d]['official_env_any_success_rate'] for d in domains])),
        mean_plan_ms_per_block=float(np.mean([out_per_dom[d]['plan_ms_per_block'] for d in domains])),
        total_seconds=float(time.monotonic() - t0),
    )
    payload = dict(summary=summary, per_domain=out_per_dom)
    out_p = RES_S57 / f'cem_s57_{model_kind}.json'
    out_p.write_text(json.dumps(payload, indent=2))
    print(
        f'[SAVED] {out_p} | 8-dom mean: goal_succ={summary["mean_final_success_rate"]*100:.1f}% '
        f'(any={summary["mean_any_success_rate"]*100:.1f}%) dist_red={summary["mean_dist_reduction_pct"]:+.1f}% '
        f'off_any_succ={summary["mean_official_env_any_success_rate"]*100:.1f}% ({summary["total_seconds"]:.1f}s)',
        flush=True,
    )


@torch.no_grad()
def bench_latency_same_gpu_s57(models, device='cuda'):
    dev = torch.device(device)
    goals_manifest = torch.load(DATA_S57 / 'eval_goals_s57.pt', map_location='cpu', weights_only=False)
    act_stats = torch.load(DATA_S57 / 'act_norm_stats_s57.pt', map_location='cpu', weights_only=False)

    dom = 'ogbench_single'
    env = OfficialEnvS57(dom, frameskip=BLOCK_STEPS_S57)
    ep0 = goals_manifest[dom][0]
    obs0 = env.reset(seed=int(ep0['seed']))
    for wb in ep0.get('warmup_actions', []):
        obs0, _, _, _, _ = env.step(wb)
    env.close()

    res = {}
    for mk in models:
        m, _, ck = load_model_s57(mk, dev, load_readout=False)
        ad = Stage57GoalStateAdapter(mk, m, device=dev, cf_jepa_prosp=(mk == 'cf_jepa_s57'))
        ad.prepare_goals_batch(dom, [obs0], [ep0['o_goal']], [int(ep0['seed'])])
        pl = ForkJEPAAlignedCEMS57(
            dom, act_stats[dom]['mean'], act_stats[dom]['std'],
            horizon=5, num_samples=300, num_elites=30, num_iters=10, device=dev,
        )
        for wi in range(2):
            pl.reset(); ad.reset_memory(); ad.prepare_goals_batch(dom, [obs0], [ep0['o_goal']], [int(ep0['seed'])])
            _ = pl.plan_batch(ad, [obs0], [int(ep0['seed'])], rng_seed=wi)
        torch.cuda.synchronize(dev)
        ts = []
        for ri in range(6):
            pl.reset(); ad.reset_memory(); ad.prepare_goals_batch(dom, [obs0], [ep0['o_goal']], [int(ep0['seed'])])
            t0 = time.monotonic()
            _ = pl.plan_batch(ad, [obs0], [int(ep0['seed'])], rng_seed=100 + ri)
            torch.cuda.synchronize(dev)
            ts.append((time.monotonic() - t0) * 1000.0)
        res[mk] = dict(
            n_params=int(ck.get('n_params', 0)),
            cem_bs1_ms_mean=float(np.mean(ts)),
            cem_bs1_ms_std=float(np.std(ts)),
        )
        print(f'  [LATENCY bs=1 {dom}] {mk:26s}: {res[mk]["cem_bs1_ms_mean"]:6.1f} +/- {res[mk]["cem_bs1_ms_std"]:4.1f} ms', flush=True)

    out_p = RES_S57 / 'latency_bs1_same_gpu_s57.json'
    out_p.write_text(json.dumps(dict(domain=dom, budget='P=300,H=5,I=10,bs=1', models=res), indent=2))
    print(f'[SAVED] {out_p}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=[
        'train_whatif', 'train_jepa', 'eval_r2', 'eval_mid', 'audit_weights', 'eval_cem', 'bench_latency'
    ])
    ap.add_argument('--variant', type=str, default='whatif_v8_full')
    ap.add_argument('--models', nargs='+', default=[
        'whatif_v8_full', 'whatif_v8_no_exo', 'whatif_v8_no_graph', 'ab_v8_no_delta', 'ab_v8_no_switch',
        'lewm_s57', 'fork_jepa_s57_forks_only', 'fork_jepa_s57', 'cf_jepa_s57',
    ])
    ap.add_argument('--out_json', type=str, default='decomposed_r2_s57.json')
    ap.add_argument('--ckpt_dir', type=str, default=None)
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--readout_steps', type=int, default=1500)
    ap.add_argument('--bs_per_dom', type=int, default=16)
    ap.add_argument('--lr', type=float, default=2.0e-3)
    ap.add_argument('--seed', type=int, default=5701)
    ap.add_argument('--n_eps', type=int, default=32)
    ap.add_argument('--eval_blocks', type=int, default=10)
    ap.add_argument('--batch_envs', type=int, default=8)
    ap.add_argument('--device', type=str, default='cuda')
    args = ap.parse_args()

    if args.mode == 'train_whatif':
        train_whatif_s57(args.variant, steps=args.steps, bs_per_dom=args.bs_per_dom, lr=args.lr, seed=args.seed, device=args.device)
    elif args.mode == 'train_jepa':
        train_jepa_s57(args.variant, steps=args.steps, readout_steps=args.readout_steps, bs_per_dom=args.bs_per_dom, lr=args.lr, seed=args.seed, device=args.device)
    elif args.mode == 'eval_r2':
        dev = torch.device(args.device)
        cdir = None if args.ckpt_dir is None else (ROOT / args.ckpt_dir)
        out = {}
        for split in ('val', 'test'):
            sd = load_split_all8_s57(split)
            out[split] = evaluate_analytical_baselines_s57(sd)
            for bmk in ('baseline_identity_x0', 'baseline_oracle_no_act'):
                s1, s5 = out[split][bmk]['summary']['H1'], out[split][bmk]['summary']['H5']
                print(
                    f'  [{split.upper():4s}] {bmk:26s} | H1 PosEff={s1["Passive_PosEff_R2"]*100:6.1f}% PosDisp={s1["Passive_PosDisp_R2"]*100:6.1f}% '
                    f'(Abs12={s1["Legacy_AbsState12_R2"]*100:5.1f}%) | H5 PosEff={s5["Passive_PosEff_R2"]*100:6.1f}% PosDisp={s5["Passive_PosDisp_R2"]*100:6.1f}%',
                    flush=True,
                )
            for mk in args.models:
                m, ro, _ = load_model_s57(mk, dev, load_readout=(mk in JEPA_CONFIGS_S57 or mk == 'cf_jepa_s57'), ckpt_dir=(None if (mk in JEPA_CONFIGS_S57 or mk == 'cf_jepa_s57') else cdir))
                ev = evaluate_model_decomposed_s57(mk, m, sd, dev, readout_head=ro, cf_jepa_prosp=(mk == 'cf_jepa_s57'))
                out[split][mk] = ev
                s1, s5 = ev['summary']['H1'], ev['summary']['H5']
                m1, m5 = ev['summary_mujoco_pusht5']['H1'], ev['summary_mujoco_pusht5']['H5']
                print(
                    f'  [{split.upper():4s}] {mk:26s} | H1 8D PosEff={s1["Passive_PosEff_R2"]*100:5.1f}% (RMSE={s1["Passive_PosEff_RMSE"]:.3f}) '
                    f'PosDisp={s1["Passive_PosDisp_R2"]*100:5.1f}% (RMSE={s1["Passive_PosDisp_RMSE"]:.3f}) AllEff={s1["All_PosEff_R2"]*100:5.1f}% '
                    f'| H5 PosEff={s5["Passive_PosEff_R2"]*100:5.1f}% PosDisp={s5["Passive_PosDisp_R2"]*100:5.1f}% '
                    f'| 5D H1/H5={m1["Passive_PosEff_R2"]*100:4.1f}%/{m5["Passive_PosEff_R2"]*100:4.1f}%',
                    flush=True,
                )
        out_p = RES_S57 / args.out_json
        out_p.write_text(json.dumps(out, indent=2))
        print(f'[SAVED] {out_p}', flush=True)
    elif args.mode == 'eval_mid':
        evaluate_mid_s57([m for m in args.models if m in JEPA_CONFIGS_S57], device=args.device)
    elif args.mode == 'audit_weights':
        run_causal_and_weight_audits_s57(device=args.device)
    elif args.mode == 'eval_cem':
        run_cem_eval_s57(args.variant, n_eps=args.n_eps, eval_blocks=args.eval_blocks, batch_envs=args.batch_envs, device=args.device)
    elif args.mode == 'bench_latency':
        bench_latency_same_gpu_s57([m for m in args.models if m != 'random_ref'], device=args.device)


if __name__ == '__main__':
    main()
