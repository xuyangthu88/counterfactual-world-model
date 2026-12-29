"""Stage 65m Comprehensive Evaluator for Tasks 3, 4, 5, and 7 (`eval_seven_s65m.py`).

Provides:
  1. History-length-agnostic & domain-subset-agnostic `compute_decomposed_metrics_s65m`:
       - Uses `x0 = d['ent_hist'][:, -1]` and `p0 = d['pro_hist'][:, -1]` (fixes `compute_decomposed_metrics_s63`
         hardcoding `[:, 2]` and all 8 domains!). Works cleanly for BOTH 2-step & 6-step models and BOTH 8-domain
         & 1-domain (Task 5 / Task 6 CWP) splits.
  2. `align_split_hist_for_model_s65m`:
       - Slices trailing frames when dataset has longer history than model;
       - Zero-pads LEADING frames with `hist_valid[:, :pad] = 0.0` (ZERO frame duplication!) when evaluating a
         6-step model on legacy 2-step splits (Nominal Test, Unified Contact, ExpB_v2).
  3. `eval_wm_arm_s65m`:
       - Evaluates ANY Stage 65m world model arm (`t3_*`, `t4_*`, `t5_single_*`, `t7_*`) across:
           * Legacy Nominal Test (`data/stage65/*_test.pt`) + Unified Causal Contact Discovery (`EE->OBJ`, `OBJ-OBJ`, `All-Legal`),
           * Wide-Physics `test_phys_id` & `test_phys_ood` (`data/stage65m/eval_splits/`) — Prospective + Post-Hoc Cross-Branch,
           * Task 1 Deconfounded Same-Root Physics-Twin (Protocol 1A) & Kin-Matched Donor Decomp (Protocol 1B on Wide OOD),
           * Task 7 PWSB Streaming Episode Cold-Start / Persistence Curve (`k=0,1,2,3+`), Within-Episode Variance Ratio
             `rho_within`, and Post-Hoc Ridge Linear Probe `R^2(log mass, log fric)` vs transient `R^2(||v_root||)`.
  4. `Stage65mWMAdapter` + `run_task5_single_domain_ctrl_s65m`:
       - Cleanly adapts ANY `WhatIfS65M` checkpoint to `solve_clean_ac_mpc` (Task 6 symmetric-KL GMM-CEM).
       - Trains single-domain offline Critic + Distilled Prior directly on the NEW grasping-rich 65,536-root
         Stage 65m single-domain data (using full native 9-DoF delta codec on CW domains so 3-finger grasping & lifting
         are fully expressible!) and evaluates P1, P2, and P3 (Task 6 fixed dual-buffer `Any`-Bellman `L=0`,
         20,000 online native steps, `n_eval=32`) separately on each of the 4 domains (`cw_pushing`, `cw_picking`,
         `cw_stacking2`, `fetch_slide`).
"""
import argparse
import copy
import fcntl
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage57.official_envs_s57 import (
    ACT_DIM_NODE_S57,
    BLOCK_STEPS_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    STATE_DIM_S57,
    block_raw_to_pure_graph_node_action,
)
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59, GOAL_TOL_PHYS_S59, OFFICIAL_SPEC_S59
from whatif.stage60.causal_tdmpc_s60 import (
    build_goal_state_features_torch,
    extract_achieved_goal_blocks_torch,
)
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.train_and_eval_s63 import (
    CW3_DOMAINS,
    MUJOCO_PUSHT5_DOMAINS,
    _binary_ap,
    _binary_auroc,
    _r2_flat,
    _rms_flat,
    _rmse_flat,
    _rot6_geodesic_deg,
)
from whatif.stage65.collect_official_s65 import DATA_S65
from whatif.stage65.train_and_eval_s65 import load_split_all8_s65
from whatif.stage65d.block_cf_cappo_simple_s65d import (
    ONLINE_TRAIN_SEED_BASE_S65D,
    OfficialEnvS65D,
    _manifest_seeds_sha256_s65d,
)
from whatif.stage65d.eval_control_aligned_s65d import restore_env_s65d
from whatif.stage65f.ac_mpc_core_s65f import (
    ActionCodecS65F,
    DistilledPriorPolicyS65F,
    P3_HORIZON_TAIL_S65F,
    ResidualTerminalValueS65F,
    native_score_s65f,
    task_potential_s65f,
)
from whatif.stage65f.ac_mpc_eval_s65f import CleanEpisodeBufferS65F
from whatif.stage65f.unified_contact_eval_s65f import _edge_metrics_for_matrix
from whatif.stage65l_abduct_ctrl.abduct_loss_s65l import (
    PROSPECTIVE_INPUT_WHITELIST_S65L,
    predict_whatif_prospective_strict_s65l,
)
from whatif.stage65l_abduct_ctrl.clean_ac_mpc_v2_s65l import CleanACMPCConfigV2, solve_clean_ac_mpc_v2
from whatif.stage65l_abduct_ctrl.gpu_health_s65l import resolve_and_assert_cuda_gpu_s65l
from whatif.stage65m_seven import (
    DATA_S65M,
    RES_S65M,
    SINGLE_DOMAINS_4_S65M,
)
from whatif.stage65m_seven.collect_wide_phys_6hist_s65m import (
    SHARDS_SINGLE_TOTAL_S65M,
    SHARDS_WIDE5X_PER_DOM_S65M,
)
from whatif.stage65m_seven.ctrl_p3_online_s65m import (
    DualEpisodeBufferS65M,
    update_critic_and_prior_any_s65m,
)
from whatif.stage65m_seven.eval_abduct_deconfounded_s65m import (
    PHYS_TWIN_EVAL_PATH_S65M,
    collect_phys_twin_eval_s65m,
    eval_kin_matched_donor_decomp_s65m,
    eval_same_root_phys_twin_s65m,
)


# =============================================================================
# 1. History-Length-Agnostic & Domain-Subset-Agnostic Metric Evaluator
# =============================================================================

def align_split_hist_for_model_s65m(split_dict: dict, hist_steps: int) -> Tuple[dict, str]:
    """Align split history dimension to `hist_steps` (`hist_steps + 1` frames) with ZERO frame duplication.

    - If `cur_frames > want_frames`: cleanly slice trailing `want_frames` frames / `hist_steps` actions.
    - If `cur_frames < want_frames`: zero-pad LEADING slots and set `hist_valid[:, :pad] = 0.0` so invalid
      leading slots contribute exact `0.0` (explicitly marked `'zero_padded_leading_slots'`).
    """
    want_s = int(hist_steps)
    want_f = want_s + 1
    out = {}
    mode = 'exact_match'
    for dom, d in split_dict.items():
        cur_f = int(d['ent_hist'].shape[1])
        if cur_f == want_f:
            out[dom] = d
            continue
        d2 = dict(d)
        if cur_f > want_f:
            mode = f'sliced_trailing_{want_s}_of_{cur_f - 1}'
            d2['ent_hist'] = d['ent_hist'][:, -want_f:]
            d2['pro_hist'] = d['pro_hist'][:, -want_f:]
            d2['act_hist_node'] = d['act_hist_node'][:, -want_s:]
            if 'hist_valid' in d:
                d2['hist_valid'] = d['hist_valid'][:, -want_f:]
        else:
            pad = want_f - cur_f
            mode = f'zero_padded_{cur_f - 1}step_in_{want_s}step_slots'
            n = int(d['ent_hist'].shape[0])
            eh = torch.zeros((n, want_f, *d['ent_hist'].shape[2:]), dtype=d['ent_hist'].dtype)
            eh[:, pad:] = d['ent_hist']
            ph = torch.zeros((n, want_f, *d['pro_hist'].shape[2:]), dtype=d['pro_hist'].dtype)
            ph[:, pad:] = d['pro_hist']
            ah = torch.zeros((n, want_s, *d['act_hist_node'].shape[2:]), dtype=d['act_hist_node'].dtype)
            ah[:, pad:] = d['act_hist_node']
            hv = torch.zeros((n, want_f), dtype=torch.float32)
            if 'hist_valid' in d:
                hv[:, pad:] = d['hist_valid'].float()
            else:
                hv[:, pad:] = 1.0
            d2['ent_hist'], d2['pro_hist'], d2['act_hist_node'], d2['hist_valid'] = eh, ph, ah, hv
        out[dom] = d2
    return out, mode


def compute_decomposed_metrics_s65m(model_kind: str, split_data: dict, pred_map: dict, disp_branch_slice=slice(0, 3)) -> dict:
    """Exact Stage 63/65 decomposed metrics generalized to ANY history length (`[:, -1]`) and ANY domain subset."""
    dom_list = [d for d in OFFICIAL_DOMAINS_S54 if d in split_data and d in pred_map]
    assert len(dom_list) > 0, 'No overlapping domains in split_data and pred_map!'

    per_domain = {}
    for dom in dom_list:
        d = split_data[dom]
        y_pred_pose, y_pred_pro, ep_opt = pred_map[dom]
        y_true_pose = d['ent_fut'].float()       # (N, 3, 5, 7, 18)
        y_true_pro = d['pro_fut'].float()        # (N, 3, 5, 24)
        x0 = d['ent_hist'][:, -1].float()        # (N, 7, 18) — ALWAYS root frame `t`!
        p0 = d['pro_hist'][:, -1].float()        # (N, 24)
        vs = (d['valid_step_fut'] > 0.5)         # (N, 3, 5)
        gt_c = d.get('gt_contact_fut', None)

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
            v_b = vs[:, disp_branch_slice, h_idx]
            n_b = int(v_b.shape[1])
            v_p01 = vs[:, 0, h_idx] & vs[:, 1, h_idx]
            v_p02 = vs[:, 0, h_idx] & vs[:, 2, h_idx]
            v_p12 = vs[:, 1, h_idx] & vs[:, 2, h_idx]

            yp_b = y_pred_pose[:, disp_branch_slice, h_idx][v_b]
            yt_b = y_true_pose[:, disp_branch_slice, h_idx][v_b]
            x0_b = x0[:, None].expand(-1, n_b, -1, -1)[v_b]

            dp_pred_obj = yp_b[:, is_obj, :3] - x0_b[:, is_obj, :3]
            dp_true_obj = yt_b[:, is_obj, :3] - x0_b[:, is_obj, :3]
            dp_pred_all = yp_b[:, is_all, :3] - x0_b[:, is_all, :3]
            dp_true_all = yt_b[:, is_all, :3] - x0_b[:, is_all, :3]
            dp_pred_rob = yp_b[:, is_ee, :3] - x0_b[:, is_ee, :3]
            dp_true_rob = yt_b[:, is_ee, :3] - x0_b[:, is_ee, :3]

            def _cat_pairs(pred_t, sl_nodes, sl_dims):
                return torch.cat([
                    (pred_t[:, 0, h_idx] - pred_t[:, 1, h_idx])[v_p01][:, sl_nodes, sl_dims],
                    (pred_t[:, 0, h_idx] - pred_t[:, 2, h_idx])[v_p02][:, sl_nodes, sl_dims],
                    (pred_t[:, 1, h_idx] - pred_t[:, 2, h_idx])[v_p12][:, sl_nodes, sl_dims],
                ], dim=0)

            ep_p_obj = _cat_pairs(y_pred_pose, is_obj, slice(0, 3))
            ep_t_obj = _cat_pairs(y_true_pose, is_obj, slice(0, 3))
            ep_p_all = _cat_pairs(y_pred_pose, is_all, slice(0, 3))
            ep_t_all = _cat_pairs(y_true_pose, is_all, slice(0, 3))
            ep_p_rob = _cat_pairs(y_pred_pose, is_ee, slice(0, 3))
            ep_t_rob = _cat_pairs(y_true_pose, is_ee, slice(0, 3))

            t_eff_mag = ep_t_obj.norm(dim=-1)
            m_ct_eff = t_eff_mag > 0.02
            m_nc_eff = t_eff_mag < 0.005
            m_ct_disp = dp_true_obj.norm(dim=-1) > 0.02

            p_eff_rmse = _rmse_flat(ep_p_obj, ep_t_obj)
            p_eff_gt_rms = _rms_flat(ep_t_obj)
            p_eff_pred_rms = _rms_flat(ep_p_obj)
            p_disp_rmse = _rmse_flat(dp_pred_obj, dp_true_obj)
            p_disp_gt_rms = _rms_flat(dp_true_obj)
            a_eff_rmse = _rmse_flat(ep_p_all, ep_t_all)
            a_disp_rmse = _rmse_flat(dp_pred_all, dp_true_all)
            ct_rmse = _rmse_flat(ep_p_obj[m_nc_eff], ep_t_obj[m_nc_eff]) if m_nc_eff.any() else 0.0
            amp_ratio = float(p_eff_pred_rms / max(p_eff_gt_rms, 1e-6))

            r_p_eff = _cat_pairs(y_pred_pose, is_obj, slice(3, 9))
            r_t_eff = _cat_pairs(y_true_pose, is_obj, slice(3, 9))
            rot_deg = _rot6_geodesic_deg(yp_b[:, is_obj, 3:9], yt_b[:, is_obj, 3:9])

            if has_vel:
                v_p_eff = _cat_pairs(y_pred_pose, is_obj, slice(9, 12))
                v_t_eff = _cat_pairs(y_true_pose, is_obj, slice(9, 12))
                vel_eff_r2 = _r2_flat(v_p_eff, v_t_eff)
                vel_disp_r2 = _r2_flat(yp_b[:, is_obj, 9:12] - x0_b[:, is_obj, 9:12], yt_b[:, is_obj, 9:12] - x0_b[:, is_obj, 9:12])
            else:
                vel_eff_r2 = vel_disp_r2 = float('nan')

            if has_pro:
                pr_p_b = y_pred_pro[:, disp_branch_slice, h_idx][v_b]
                pr_t_b = y_true_pro[:, disp_branch_slice, h_idx][v_b]
                p0_b = p0[:, None].expand(-1, n_b, -1)[v_b]
                pro_disp_r2 = _r2_flat(pr_p_b - p0_b, pr_t_b - p0_b)
                pr_p_e = torch.cat([
                    (y_pred_pro[:, 0, h_idx] - y_pred_pro[:, 1, h_idx])[v_p01],
                    (y_pred_pro[:, 0, h_idx] - y_pred_pro[:, 2, h_idx])[v_p02],
                    (y_pred_pro[:, 1, h_idx] - y_pred_pro[:, 2, h_idx])[v_p12],
                ], dim=0)
                pr_t_e = torch.cat([
                    (y_true_pro[:, 0, h_idx] - y_true_pro[:, 1, h_idx])[v_p01],
                    (y_true_pro[:, 0, h_idx] - y_true_pro[:, 2, h_idx])[v_p02],
                    (y_true_pro[:, 1, h_idx] - y_true_pro[:, 2, h_idx])[v_p12],
                ], dim=0)
                pro_eff_r2 = _r2_flat(pr_p_e, pr_t_e)
            else:
                pro_disp_r2 = pro_eff_r2 = float('nan')

            gp = {}
            if ep_opt is not None:
                v_all_b = vs[:, :, h_idx]
                ep_h = ep_opt[:, :, h_idx][v_all_b]
                ep_eo = ep_h[:, is_obj][:, :, is_ee]
                ep_max_o = ep_eo.amax(dim=-1)
                yt_all_b = y_true_pose[:, :, h_idx][v_all_b]
                x0_all_b = x0[:, None].expand(-1, 3, -1, -1)[v_all_b]
                obj_mv = (yt_all_b[:, is_obj, :3] - x0_all_b[:, is_obj, :3]).norm(dim=-1) > 0.02
                gp['motion_proxy_auroc'] = _binary_auroc(ep_max_o.reshape(-1).numpy(), obj_mv.reshape(-1).float().numpy())
                gp['motion_proxy_ap'] = _binary_ap(ep_max_o.reshape(-1).numpy(), obj_mv.reshape(-1).float().numpy())
                if gt_c is not None:
                    gc_h = gt_c[:, :, h_idx][v_all_b]
                    gc_eo = (gc_h[:, is_obj][:, :, is_ee] > 0.5)
                    gc_obj = gc_eo.any(dim=-1)
                    gp['gt_sim_edge_auroc'] = _binary_auroc(ep_eo.reshape(-1).numpy(), gc_eo.reshape(-1).float().numpy())
                    gp['gt_sim_edge_ap'] = _binary_ap(ep_eo.reshape(-1).numpy(), gc_eo.reshape(-1).float().numpy())
                    gp['gt_sim_obj_auroc'] = _binary_auroc(ep_max_o.reshape(-1).numpy(), gc_obj.reshape(-1).float().numpy())
                    gp['gt_sim_obj_ap'] = _binary_ap(ep_max_o.reshape(-1).numpy(), gc_obj.reshape(-1).float().numpy())
                gp['ep_pro_to_obj'] = float(ep_h[:, is_obj, 6].abs().max().item()) if has_pro else 0.0

            dom_out[h_tag] = dict(
                phys_unit=phys_unit,
                n_valid_branches=int(v_b.sum().item()),
                n_valid_pairs=int(v_p01.sum().item() + v_p02.sum().item() + v_p12.sum().item()),
                Passive_PosEff_R2=_r2_flat(ep_p_obj, ep_t_obj),
                Passive_PosEff_RMSE=p_eff_rmse,
                Passive_PosEff_RMSE_phys=p_eff_rmse * phys_mul,
                Passive_PosEff_nRMSE=float(p_eff_rmse / max(p_eff_gt_rms, 1e-6)),
                Passive_PosAmpRatio=amp_ratio,
                Passive_PosCT_RMSE=ct_rmse,
                Passive_PosCT_RMSE_phys=ct_rmse * phys_mul,
                Passive_ContactPosEff_R2=_r2_flat(ep_p_obj[m_ct_eff], ep_t_obj[m_ct_eff]) if m_ct_eff.any() else float('nan'),
                Passive_PosDisp_R2=_r2_flat(dp_pred_obj, dp_true_obj),
                Passive_PosDisp_RMSE=p_disp_rmse,
                Passive_PosDisp_RMSE_phys=p_disp_rmse * phys_mul,
                Passive_ContactPosDisp_R2=_r2_flat(dp_pred_obj[m_ct_disp], dp_true_obj[m_ct_disp]) if m_ct_disp.any() else float('nan'),
                All_PosEff_R2=_r2_flat(ep_p_all, ep_t_all),
                All_PosEff_RMSE=a_eff_rmse,
                All_PosDisp_R2=_r2_flat(dp_pred_all, dp_true_all),
                All_PosDisp_RMSE=a_disp_rmse,
                Robot_PosEff_R2=_r2_flat(ep_p_rob, ep_t_rob),
                Robot_PosDisp_R2=_r2_flat(dp_pred_rob, dp_true_rob),
                Passive_RotEff_R2=_r2_flat(r_p_eff, r_t_eff),
                Passive_RotErr_deg=rot_deg,
                Passive_VelEff_R2=vel_eff_r2,
                Passive_VelDisp_R2=vel_disp_r2,
                Proprio_Eff_R2=pro_eff_r2,
                Proprio_Disp_R2=pro_disp_r2,
                graph_proxy=gp,
            )
        per_domain[dom] = dom_out

    def _agg(sub_doms):
        sub_doms = [d for d in sub_doms if d in per_domain]
        if not sub_doms:
            return {}
        out = {}
        for h_tag in ('H1', 'H5'):
            s = {}
            sample = per_domain[sub_doms[0]][h_tag]
            for k, v in sample.items():
                if k == 'phys_unit' or k.endswith('_phys'):
                    continue
                if k == 'graph_proxy':
                    s['graph_proxy'] = {
                        gk: float(np.nanmean([per_domain[d][h_tag]['graph_proxy'].get(gk, float('nan')) for d in sub_doms]))
                        for gk in v.keys()
                    } if v else {}
                else:
                    s[k] = float(np.nanmean([float(per_domain[d][h_tag][k]) for d in sub_doms]))
            out[h_tag] = s
        return out

    return dict(
        model=model_kind,
        domains=dom_list,
        summary=_agg(dom_list),
        summary_mujoco_pusht5=_agg(MUJOCO_PUSHT5_DOMAINS),
        summary_cw3=_agg(CW3_DOMAINS),
        per_domain=per_domain,
    )


@torch.no_grad()
def _compute_unified_contact_subset_s65m(model, split_dict: dict, dev: torch.device, gate_soft: float = 0.25) -> dict:
    model.eval()
    dom_list = [d for d in OFFICIAL_DOMAINS_S54 if d in split_dict]
    per_dom = {}
    for dom in dom_list:
        d = split_dict[dom]
        n = int(len(d['domain_id']))
        ep_m_l, ep_x_l = [], []
        for lo in range(0, n, 64):
            hi = min(n, lo + 64)
            b = {k: d[k][lo:hi].to(dev) for k in PROSPECTIVE_INPUT_WHITELIST_S65L if k in d}
            assert 'phys_params' not in b and 'ent_fut' not in b and 'gt_contact_fut' not in b
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                out = model.forward_batch(b, gate_soft=gate_soft, gate_warmup=False, return_inv=False)
            ep_m_l.append(out['e_prob'].float().cpu())
            ep_x_l.append((out['e_prob_max'] if 'e_prob_max' in out else out['e_prob']).float().cpu())
        ep_m = torch.cat(ep_m_l, dim=0)
        ep_x = torch.cat(ep_x_l, dim=0)
        role = d['role'][0]
        is_obj = role[:, 0] > 0.5
        is_ee = role[:, 1] > 0.5
        vs_h1 = d['valid_step_fut'][:, :, 0] > 0.5
        gc_h1 = (d['gt_contact_fut'][:, :, 0] > 0.5)[vs_h1]
        per_dom[dom] = dict(
            H1_mean=_edge_metrics_for_matrix(ep_m[:, :, 0][vs_h1], gc_h1, is_obj, is_ee),
            H1_max=_edge_metrics_for_matrix(ep_x[:, :, 0][vs_h1], gc_h1, is_obj, is_ee),
        )

    def _avg(sub_k, metric_k):
        vals = [per_dom[d][sub_k][metric_k] for d in dom_list if per_dom[d][sub_k].get(metric_k) is not None]
        return float(np.mean(vals)) if vals else None

    return dict(
        domains=dom_list,
        summary=dict(
            H1_max_ee_to_obj_auroc=_avg('H1_max', 'ee_to_obj_auroc'),
            H1_max_ee_to_obj_ap=_avg('H1_max', 'ee_to_obj_ap'),
            H1_mean_ee_to_obj_ap=_avg('H1_mean', 'ee_to_obj_ap'),
            H1_max_obj_obj_auroc=_avg('H1_max', 'obj_obj_sym_auroc'),
            H1_max_obj_obj_ap=_avg('H1_max', 'obj_obj_sym_ap'),
            H1_max_all_legal_ap=_avg('H1_max', 'all_legal_sym_ap'),
        ),
        per_domain=per_dom,
    )


# =============================================================================
# 2. Task 7 PWSB Streaming Episode Persistence Curve & Physics-vs-Velocity Probe
# =============================================================================

@torch.no_grad()
def eval_pwsb_episode_persistence_and_probe_s65m(
    model,
    val_split: dict,
    test_split: dict,
    dev: torch.device,
    domains: List[str],
) -> dict:
    """Evaluate Task 7 PWSB episode-level physical belief properties strictly causally:
      1. Streaming Deduplicated Episode Persistence Curve (`k=0, 1, 2, 3+` chronological roots within same episode):
         compares streaming shared-episode PWSB vs reset-every-root single-window PWSB at each rank `k`.
      2. Within-Episode Variance Ratio `rho_within = E[Var_within(z_phys)] / Var_total(z_phys)`
         (lower => stronger episode-persistent physical identity across different poses/velocities!).
      3. Post-Hoc Ridge Linear Probe (fit strictly on frozen `val_split` `z_phys`, evaluated strictly on `test_split`!):
         compares `R^2` predicting hidden physical parameters `(log mass_scale, log friction_scale)` vs
         transient root velocity `||v_obj_root||` (tests physical identifiability vs transient state shortcut!).
    """
    model.eval()
    hist_steps = int(getattr(model, 'hist_steps', 2))
    val_al, _ = align_split_hist_for_model_s65m(val_split, hist_steps)
    test_al, _ = align_split_hist_for_model_s65m(test_split, hist_steps)

    per_dom = {}
    for dom in domains:
        d_te = test_al[dom]
        d_va = val_al[dom]
        role = d_te['role'][0]
        is_obj = (role[:, 0] > 0.5)

        def _extract_streaming_and_single(d_sp):
            n = int(len(d_sp['domain_id']))
            seeds = d_sp['ep_seed'].cpu().numpy()
            steps = d_sp['ep_step'].cpu().numpy()
            by_ep = {}
            for i in range(n):
                by_ep.setdefault(int(seeds[i]), []).append((int(steps[i]), i))
            for k in by_ep:
                by_ep[k].sort(key=lambda x: x[0])

            z_stream = np.zeros((n, int(model.z_con_dim)), dtype=np.float32)
            z_single = np.zeros((n, int(model.z_con_dim)), dtype=np.float32)
            pose_stream = torch.zeros((n, 3, 5, N_SLOTS_S57, STATE_DIM_S57), dtype=torch.float32)
            pose_single = torch.zeros((n, 3, 5, N_SLOTS_S57, STATE_DIM_S57), dtype=torch.float32)
            rank_arr = np.zeros((n,), dtype=np.int64)
            within_vars = []

            for ep_s, pairs in by_ep.items():
                pwsb_state = None
                t_seen = -10**9
                ep_zs = []
                for rank_k, (t_step, idx_i) in enumerate(pairs):
                    rank_arr[idx_i] = rank_k
                    b = {k: d_sp[k][idx_i:idx_i + 1].to(dev) for k in PROSPECTIVE_INPUT_WHITELIST_S65L if k in d_sp}
                    attr, valid = extract_attr_s57(b)
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                        c_sng = model.abduct_cached(
                            b['ent_hist'], b['pro_hist'], b['act_hist_node'], attr, valid, b['domain_id'],
                            hist_valid=b.get('hist_valid', None),
                        )
                        out_sng = model.rollout_from_cache(
                            b['ent_hist'][:, -1], b['pro_hist'][:, -1], b['a_node_seq'], attr, valid, b['domain_id'],
                            c_sng, gate_soft=0.25, gate_warmup=False, return_inv=False,
                        )
                        if getattr(model, 'use_pwsb', False):
                            w_dedup = torch.tensor(
                                [[1.0 if ((t_step - hist_steps + ti + 1) > t_seen) else 0.0 for ti in range(hist_steps)]],
                                device=dev, dtype=torch.float32,
                            )
                            c_str = model.abduct_cached(
                                b['ent_hist'], b['pro_hist'], b['act_hist_node'], attr, valid, b['domain_id'],
                                hist_valid=b.get('hist_valid', None), prev_pwsb=pwsb_state, pwsb_step_weights=w_dedup,
                            )
                            pwsb_state = c_str['pwsb']
                            t_seen = t_step
                            out_str = model.rollout_from_cache(
                                b['ent_hist'][:, -1], b['pro_hist'][:, -1], b['a_node_seq'], attr, valid, b['domain_id'],
                                c_str, gate_soft=0.25, gate_warmup=False, return_inv=False,
                            )
                        else:
                            c_str, out_str = c_sng, out_sng

                    zs_np = c_str['z_con'][0, is_obj].float().mean(dim=0).cpu().numpy()
                    z1_np = c_sng['z_con'][0, is_obj].float().mean(dim=0).cpu().numpy()
                    z_stream[idx_i] = zs_np
                    z_single[idx_i] = z1_np
                    pose_stream[idx_i] = out_str['pose'][0].float().cpu()
                    pose_single[idx_i] = out_sng['pose'][0].float().cpu()
                    ep_zs.append(zs_np)
                if len(ep_zs) >= 2:
                    within_vars.append(np.var(np.stack(ep_zs, axis=0), axis=0, ddof=1))

            tot_var = np.var(z_stream, axis=0, ddof=1)
            rho_within = float(np.mean(within_vars) / max(1e-8, float(np.mean(tot_var)))) if within_vars else None
            return z_stream, z_single, pose_stream, pose_single, rank_arr, rho_within

        z_va, _, _, _, _, _ = _extract_streaming_and_single(d_va)
        z_te_str, z_te_sng, p_te_str, p_te_sng, ranks, rho_w = _extract_streaming_and_single(d_te)

        # Rank-wise H1 Passive_PosEff_R2 curve (`k=0, 1, 2, >=3`)
        pt = d_te['ent_fut'].float()
        vs = d_te['valid_step_fut'] > 0.5
        rank_curve = {}
        for rk_lbl, rk_mask in (('k0', ranks == 0), ('k1', ranks == 1), ('k2', ranks == 2), ('k3plus', ranks >= 3)):
            idx_r = np.where(rk_mask)[0]
            if len(idx_r) < 4:
                continue
            it = torch.from_numpy(idx_r).long()
            v01 = vs[it, 0, 0] & vs[it, 1, 0]
            v02 = vs[it, 0, 0] & vs[it, 2, 0]
            v12 = vs[it, 1, 0] & vs[it, 2, 0]
            def _r2_h1(pp):
                ep = torch.cat([
                    (pp[it, 0, 0] - pp[it, 1, 0])[v01][:, is_obj, :3],
                    (pp[it, 0, 0] - pp[it, 2, 0])[v02][:, is_obj, :3],
                    (pp[it, 1, 0] - pp[it, 2, 0])[v12][:, is_obj, :3],
                ], dim=0)
                et = torch.cat([
                    (pt[it, 0, 0] - pt[it, 1, 0])[v01][:, is_obj, :3],
                    (pt[it, 0, 0] - pt[it, 2, 0])[v02][:, is_obj, :3],
                    (pt[it, 1, 0] - pt[it, 2, 0])[v12][:, is_obj, :3],
                ], dim=0)
                return float(_r2_flat(ep, et))
            r_str = _r2_h1(p_te_str)
            r_sng = _r2_h1(p_te_sng)
            rank_curve[rk_lbl] = dict(
                n_roots=int(len(idx_r)),
                stream_h1_pe_r2=r_str,
                single_h1_pe_r2=r_sng,
                delta_stream_vs_single=float(r_str - r_sng),
            )

        # Post-hoc Ridge linear probe: fit strictly on val_split -> test strictly on test_split!
        def _ridge_r2(X_tr, y_tr, X_te, y_te, lam=1.0):
            if len(y_tr) < 4 or len(y_te) < 4:
                return None
            ss_tot = float(np.sum((y_te - np.mean(y_te)) ** 2))
            if (not math.isfinite(ss_tot)) or ss_tot < 1e-10:
                return None  # Strictly exclude degenerate/constant targets (NEVER emit fake R^2=1.0!)
            X_tr_a = np.concatenate([X_tr, np.ones((len(X_tr), 1), dtype=np.float32)], axis=1)
            X_te_a = np.concatenate([X_te, np.ones((len(X_te), 1), dtype=np.float32)], axis=1)
            d_in = X_tr_a.shape[1]
            reg = np.eye(d_in, dtype=np.float32) * float(lam)
            reg[-1, -1] = 0.0
            w = np.linalg.solve(X_tr_a.T @ X_tr_a + reg, X_tr_a.T @ y_tr)
            pred = X_te_a @ w
            ss_res = float(np.sum((pred - y_te) ** 2))
            return float(1.0 - ss_res / ss_tot)

        has_vel = dom not in ('pusht', 'ogbench_single', 'ogbench_double')
        ph_va = d_va['phys_params'].float().cpu().numpy()
        ph_te = d_te['phys_params'].float().cpu().numpy()
        y_mass_va = np.log(np.clip(ph_va[:, 0], 1e-3, None))
        y_mass_te = np.log(np.clip(ph_te[:, 0], 1e-3, None))
        fric_col = 3 if dom == 'pusht' else 1
        y_fric_va = ph_va[:, fric_col] if dom == 'pusht' else np.log(np.clip(ph_va[:, fric_col], 1e-3, None))
        y_fric_te = ph_te[:, fric_col] if dom == 'pusht' else np.log(np.clip(ph_te[:, fric_col], 1e-3, None))
        if has_vel:
            v_va = np.linalg.norm(d_va['ent_hist'][:, -1, is_obj, 9:12].float().mean(dim=1).cpu().numpy(), axis=-1)
            v_te = np.linalg.norm(d_te['ent_hist'][:, -1, is_obj, 9:12].float().mean(dim=1).cpu().numpy(), axis=-1)
            r2_v_root = _ridge_r2(z_va, v_va, z_te_str, v_te)
        else:
            r2_v_root = None

        # Universal pre-root finite-difference displacement speed `||p(t) - p(t-1)||` valid across ALL 8 domains!
        hv_va_ok = (d_va['hist_valid'][:, -2] > 0.5).cpu().numpy() if 'hist_valid' in d_va else np.ones(len(z_va), dtype=bool)
        hv_te_ok = (d_te['hist_valid'][:, -2] > 0.5).cpu().numpy() if 'hist_valid' in d_te else np.ones(len(z_te_str), dtype=bool)
        dp_va = np.linalg.norm((d_va['ent_hist'][:, -1, is_obj, :3] - d_va['ent_hist'][:, -2, is_obj, :3]).float().mean(dim=1).cpu().numpy(), axis=-1)
        dp_te = np.linalg.norm((d_te['ent_hist'][:, -1, is_obj, :3] - d_te['ent_hist'][:, -2, is_obj, :3]).float().mean(dim=1).cpu().numpy(), axis=-1)
        r2_dp_root = _ridge_r2(z_va[hv_va_ok], dp_va[hv_va_ok], z_te_str[hv_te_ok], dp_te[hv_te_ok])

        per_dom[dom] = dict(
            has_vel=bool(has_vel),
            within_episode_variance_ratio=rho_w,
            rank_curve=rank_curve,
            linear_probe_r2=dict(
                log_mass=_ridge_r2(z_va, y_mass_va, z_te_str, y_mass_te),
                friction=_ridge_r2(z_va, y_fric_va, z_te_str, y_fric_te),
                transient_v_root=r2_v_root,
                transient_dp_root=r2_dp_root,
            ),
        )

    def _mean_opt(vals):
        v = [x for x in vals if x is not None and math.isfinite(x)]
        return float(np.mean(v)) if v else None

    valid_vel_doms = [d for d in domains if per_dom[d]['linear_probe_r2']['transient_v_root'] is not None]
    summary = dict(
        within_episode_variance_ratio=_mean_opt([per_dom[d]['within_episode_variance_ratio'] for d in domains]),
        probe_r2_log_mass=_mean_opt([per_dom[d]['linear_probe_r2']['log_mass'] for d in domains]),
        probe_r2_friction=_mean_opt([per_dom[d]['linear_probe_r2']['friction'] for d in domains]),
        probe_r2_transient_v_root=_mean_opt([per_dom[d]['linear_probe_r2']['transient_v_root'] for d in domains]),
        probe_r2_transient_v_root_n_domains=int(len(valid_vel_doms)),
        probe_r2_transient_dp_root=_mean_opt([per_dom[d]['linear_probe_r2']['transient_dp_root'] for d in domains]),
        rank_curve={
            rk: dict(
                stream_h1_pe_r2=_mean_opt([per_dom[d]['rank_curve'][rk]['stream_h1_pe_r2'] for d in domains if rk in per_dom[d]['rank_curve']]),
                single_h1_pe_r2=_mean_opt([per_dom[d]['rank_curve'][rk]['single_h1_pe_r2'] for d in domains if rk in per_dom[d]['rank_curve']]),
                delta_stream_vs_single=_mean_opt([per_dom[d]['rank_curve'][rk]['delta_stream_vs_single'] for d in domains if rk in per_dom[d]['rank_curve']]),
            )
            for rk in ('k0', 'k1', 'k2', 'k3plus')
        },
    )
    return dict(summary=summary, per_domain=per_dom)


# =============================================================================
# 3. Full World Model Evaluator (`eval_wm_arm_s65m`)
# =============================================================================

def eval_wm_arm_s65m(arm_name: str, seed: int = 6501, device: str = 'cuda:0', gpu_uuid: str = None) -> dict:
    from whatif.stage65m_seven.train_seven_s65m import ARMS_S65M, load_model_s65m, load_stage65m_eval_split

    assert arm_name in ARMS_S65M, f'Unknown Stage 65m arm: {arm_name}'
    dev = torch.device(device)
    RES_S65M.mkdir(parents=True, exist_ok=True)
    ecc_trace = []
    ecc_p = RES_S65M / f'ecc_anomaly_eval_{arm_name}_s{int(seed)}_pid{os.getpid()}.json'
    ecc_s = resolve_and_assert_cuda_gpu_s65l(dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
                                             anomaly_save_path=ecc_p, context=f'eval_{arm_name}_start')
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    t0 = time.monotonic()
    model, ck = load_model_s65m(arm_name, dev, seed=seed)
    doms = list(ck['spec']['domains'])
    hist_steps = int(ck['model_cfg']['hist_steps'])

    # 1. Legacy Nominal Test + Unified Contact Discovery
    nom_raw = {d: load_split_all8_s65('test')[d] for d in doms}
    nom_al, nom_mode = align_split_hist_for_model_s65m(nom_raw, hist_steps)
    pm_nom, _ = predict_whatif_prospective_strict_s65l(model, nom_al, dev, bs=64)
    met_nom = compute_decomposed_metrics_s65m(arm_name, nom_al, pm_nom)
    uc_nom = _compute_unified_contact_subset_s65m(model, nom_al, dev, gate_soft=0.25)

    # 2. Wide-Physics `test_phys_id` & `test_phys_ood`
    val_pid_raw = load_stage65m_eval_split('val_phys_id', domains=doms)
    test_pid_raw = load_stage65m_eval_split('test_phys_id', domains=doms)
    test_pood_raw = load_stage65m_eval_split('test_phys_ood', domains=doms)

    pid_al, pid_mode = align_split_hist_for_model_s65m(test_pid_raw, hist_steps)
    pood_al, pood_mode = align_split_hist_for_model_s65m(test_pood_raw, hist_steps)

    pm_pid, _ = predict_whatif_prospective_strict_s65l(model, pid_al, dev, bs=64)
    met_pid = compute_decomposed_metrics_s65m(arm_name, pid_al, pm_pid)
    uc_pid = _compute_unified_contact_subset_s65m(model, pid_al, dev, gate_soft=0.25)

    pm_pood, _ = predict_whatif_prospective_strict_s65l(model, pood_al, dev, bs=64)
    met_pood = compute_decomposed_metrics_s65m(arm_name, pood_al, pm_pood)

    # 3. Task 1 Deconfounded Same-Root Physics-Twin (Protocol 1A) & Kin-Matched Donor Decomp (Protocol 1B on Wide OOD)
    if not PHYS_TWIN_EVAL_PATH_S65M.exists():
        collect_phys_twin_eval_s65m(n_per_dom=128, n_workers=32)
    twin_data = torch.load(PHYS_TWIN_EVAL_PATH_S65M, map_location='cpu', weights_only=False)
    r1a = eval_same_root_phys_twin_s65m(model, twin_data, dev, bs=32, domains=doms)
    r1b_ood = eval_kin_matched_donor_decomp_s65m(model, test_pood_raw, dev, bs=32, domains=doms)

    # 4. Episode Persistence & Physics-vs-Velocity Linear Probe (runs on ALL arms so Task 3 vs Task 7 PWSB compare apples-to-apples!)
    ep_probe_id = eval_pwsb_episode_persistence_and_probe_s65m(model, val_pid_raw, test_pid_raw, dev, domains=doms)
    val_pood_raw = load_stage65m_eval_split('val_phys_ood', domains=doms)
    ep_probe_ood = eval_pwsb_episode_persistence_and_probe_s65m(model, val_pood_raw, test_pood_raw, dev, domains=doms)

    resolve_and_assert_cuda_gpu_s65l(dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
                                     anomaly_save_path=ecc_p, context=f'eval_{arm_name}_end')

    rec = dict(
        arm_name=arm_name,
        seed=int(seed),
        domains=doms,
        hist_steps=hist_steps,
        eval_hist_modes=dict(nominal=nom_mode, wide_phys_id=pid_mode, wide_phys_ood=pood_mode),
        meta=dict(
            task=ck['spec']['task'],
            data_mode=ck['spec']['data_mode'],
            n_train_roots=int(ck['n_train_roots']),
            steps=int(ck['steps']),
            best_step=int(ck['best_step']),
            best_score=float(ck['best_score']),
            use_pwsb=bool(ck['model_cfg'].get('use_pwsb', False)),
            z_con_dim=int(ck['model_cfg'].get('z_con_dim', 24)),
            abduct_loss_weight=float(ck['spec']['abduct_loss_weight']),
            train_wall_sec=float(ck.get('wall_sec', 0.0)),
        ),
        gpu_ref=gpu_ref,
        ecc_trace=ecc_trace,
        wall_sec=float(time.monotonic() - t0),
        nominal_test=met_nom,
        nominal_unified_contact=uc_nom,
        wide_phys_id_test=met_pid,
        wide_phys_id_unified_contact=uc_pid,
        wide_phys_ood_test=met_pood,
        protocol_1a_same_root_phys_twin=r1a,
        protocol_1b_kin_matched_wide_ood=r1b_ood,
        episode_persistence_and_probe_id=ep_probe_id,
        episode_persistence_and_probe_ood=ep_probe_ood,
    )
    out_p = RES_S65M / f'eval_wm_{arm_name}_s{int(seed)}.json'
    dump_strict_json(out_p, rec)

    n1 = met_nom['summary']['H1']['Passive_PosEff_R2'] * 100
    n5 = met_nom['summary']['H5']['Passive_PosEff_R2'] * 100
    i1 = met_pid['summary']['H1']['Passive_PosEff_R2'] * 100
    i5 = met_pid['summary']['H5']['Passive_PosEff_R2'] * 100
    o1 = met_pood['summary']['H1']['Passive_PosEff_R2'] * 100
    o5 = met_pood['summary']['H5']['Passive_PosEff_R2'] * 100
    ap_m = uc_nom['summary']['H1_mean_ee_to_obj_ap']
    tw_exc = r1a['summary']['phys_excited_f0']['H1'].get('delta_pure_phys_true_vs_twin_obj_eff_r2', float('nan')) * 100
    print(
        f'[EVAL-S65M] {arm_name:28s} | Nom={n1:+5.2f}/{n5:+5.2f}% | WideID={i1:+5.2f}/{i5:+5.2f}% '
        f'| WideOOD={o1:+5.2f}/{o5:+5.2f}% | AP={ap_m:.4f} | TwinExc_dR2={tw_exc:+5.2f}pp '
        f'| MassProbeR2={ep_probe_id["summary"]["probe_r2_log_mass"]:+.3f}',
        flush=True,
    )
    return rec


# =============================================================================
# 4. Task 5 Single-Domain WM Adapter + Controller (P1 / P2 / P3 on 4 Domains)
# =============================================================================

class Stage65mWMAdapter:
    """Adapts ANY `WhatIfS65M` checkpoint (2-step, 6-step, PWSB, or single-domain) cleanly to `solve_clean_ac_mpc`."""

    def __init__(self, model, domain: str, device: str = 'cuda:0'):
        self.raw = model.eval()
        self.domain = str(domain)
        self.dev = torch.device(device)
        self.is_hold = False
        self.is_prior_only = False
        self.is_whatif = True
        self.hist_steps = int(getattr(model, 'hist_steps', 2))

    @torch.no_grad()
    def prepare_root(self, domain: str, obs: dict, prev_pwsb=None) -> dict:
        ent_h = torch.as_tensor(obs['ent_hist'], device=self.dev, dtype=torch.float32)[None]
        pro_h = torch.as_tensor(obs['pro_hist'], device=self.dev, dtype=torch.float32)[None]
        ah_n = torch.as_tensor(obs['act_hist_node'], device=self.dev, dtype=torch.float32)[None]
        hv = torch.as_tensor(obs['hist_valid'], device=self.dev, dtype=torch.float32)[None]
        role = torch.as_tensor(obs['role'], device=self.dev, dtype=torch.float32)[None]
        parts = torch.as_tensor(obs['parts'], device=self.dev, dtype=torch.float32)[None]
        pmask = torch.as_tensor(obs['part_mask'], device=self.dev, dtype=torch.float32)[None]
        dom_id = torch.tensor([DOMAIN_TO_ID[domain]], device=self.dev, dtype=torch.long)

        # Align live env 3-frame buffer to model `hist_steps` cleanly (zero-pad leading if 6-step)
        want_f = self.hist_steps + 1
        cur_f = int(ent_h.shape[1])
        if cur_f < want_f:
            pad = want_f - cur_f
            eh2 = torch.zeros((1, want_f, *ent_h.shape[2:]), device=self.dev)
            eh2[:, pad:] = ent_h
            ph2 = torch.zeros((1, want_f, *pro_h.shape[2:]), device=self.dev)
            ph2[:, pad:] = pro_h
            ah2 = torch.zeros((1, self.hist_steps, *ah_n.shape[2:]), device=self.dev)
            ah2[:, pad:] = ah_n
            hv2 = torch.zeros((1, want_f), device=self.dev)
            hv2[:, pad:] = hv
            ent_h, pro_h, ah_n, hv = eh2, ph2, ah2, hv2
        elif cur_f > want_f:
            ent_h, pro_h, ah_n, hv = ent_h[:, -want_f:], pro_h[:, -want_f:], ah_n[:, -self.hist_steps:], hv[:, -want_f:]

        b_meta = dict(role=role, parts=parts, part_mask=pmask)
        attr, valid = extract_attr_s57(b_meta)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
            cache = self.raw.abduct_cached(ent_h, pro_h, ah_n, attr, valid, dom_id, hist_valid=hv, prev_pwsb=prev_pwsb)
        return dict(
            domain=domain, dom_id=dom_id, attr=attr, valid=valid,
            x0=ent_h[:, -1], p0=pro_h[:, -1], pro0=pro_h[:, -1], cache=cache,
        )

    @torch.no_grad()
    def rollout_candidates(self, r_ctx: dict, a_cand_raw: torch.Tensor, **_kw) -> dict:
        # a_cand_raw: (P, H_tot, 5, adim)
        a_np = a_cand_raw.detach().cpu().numpy()
        a_node = torch.from_numpy(block_raw_to_pure_graph_node_action(r_ctx['domain'], a_np)).to(self.dev, dtype=torch.float32)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
            out = self.raw.rollout_from_cache(
                r_ctx['x0'], r_ctx['pro0'], a_node[None], r_ctx['attr'], r_ctx['valid'], r_ctx['dom_id'],
                r_ctx['cache'], gate_soft=0.25, gate_warmup=False, return_inv=False,
            )
        return dict(pose=out['pose'][0].float(), proprio=out['proprio'][0].float(), e_prob=out['e_prob'][0].float())

    @torch.no_grad()
    def rollout_closed_loop_prior_knots(
        self,
        r_ctx: dict,
        prior_codec: ActionCodecS65F,
        target_codec: ActionCodecS65F,
        prior_policy,
        goal_blocks_t: torch.Tensor,
        horizon: int,
        tau_blocks: int,
        n_rollouts: int = 16,
        a_anchor_pt: torch.Tensor = None,
    ) -> torch.Tensor:
        p = int(n_rollouts)
        x_cur = r_ctx['x0'].expand(p, -1, -1).clone()
        pro_cur = r_ctx['pro0'].expand(p, -1).clone()
        gb_p = goal_blocks_t[None].expand(p, -1, -1)
        a_prev_seq = []
        for hi in range(int(horizon)):
            tau_t = torch.full((p,), float(max(1, int(tau_blocks) - hi)), device=self.dev, dtype=torch.float32)
            mu, log_std = prior_policy(x_cur, pro_cur, gb_p, tau_t)
            if p > 1:
                eps = torch.randn_like(mu)
                eps[0].zero_()  # Index 0 is deterministic policy-prior mean sequence mu_pi!
                kn_flat = (mu + log_std.exp() * eps).clamp(-1.0, 1.0)
            else:
                kn_flat = mu.clamp(-1.0, 1.0)
            kn_h = kn_flat.reshape(p, prior_codec.n_knots, prior_codec.knot_dim)
            a_anc_cur = prior_codec.anchor_point_from_state(x_cur)
            a_blk = prior_codec.decode_knots(kn_h[:, None], x_cur, a_anchor_pt=a_anc_cur, tail_blocks=0)
            a_prev_seq.append(a_blk)
            if hi + 1 < int(horizon):
                out = self.rollout_candidates(r_ctx, torch.cat(a_prev_seq, dim=1))
                x_cur = out['pose'][:, -1]
                pro_cur = out['proprio'][:, -1]
        a_full = torch.cat(a_prev_seq, dim=1)
        x0_exp = r_ctx['x0'].expand(p, -1, -1)
        return target_codec.encode_seq_from_raw(a_full, x0_exp, a_anchor_pt=a_anchor_pt).clamp(-1.0, 1.0)


def _load_stage65m_single_domain_offline_episodes(dom: str, max_roots: int = 2048) -> List[dict]:
    """Load offline episodes from NEW Stage 65m single-domain shards (includes official CW GraspingPolicy + PPO2 data!)."""
    eps = []
    # Draw evenly across all 8 shards (`0..4` wide5x + `5..7` single_ext) so grasping/expert episodes are richly represented!
    per_sh = max(1, int(max_roots) // SHARDS_SINGLE_TOTAL_S65M)
    for si in range(SHARDS_SINGLE_TOTAL_S65M):
        p = (DATA_S65M / 'train_wide5x' / f'{dom}_shard{si}.pt') if si < SHARDS_WIDE5X_PER_DOM_S65M else (DATA_S65M / 'train_single_ext' / f'{dom}_shard{si}.pt')
        sh = torch.load(p, map_location='cpu', weights_only=False)
        n = int(sh['n_roots'])
        stride = max(1, n // per_sh)
        idx_sel = list(range(0, n, stride))[:per_sh]
        eh = sh['ent_hist'][:, -1].float()       # (N, 7, 18)
        ph = sh['pro_hist'][:, -1].float()       # (N, 24)
        ef = sh['ent_fut'].float()               # (N, 3, 5, 7, 18)
        pf = sh['pro_fut'].float()               # (N, 3, 5, 24)
        af = sh['a_raw_seq'].float()             # (N, 3, 5, 5, adim)
        vs = sh['valid_step_fut'].float()        # (N, 3, 5)
        for i in idx_sel:
            for bi in range(3):
                T = int((vs[i, bi] > 0.5).sum().item())
                if T < 1:
                    continue
                x_seq = torch.cat([eh[i:i + 1], ef[i, bi, :T - 1]], dim=0).numpy() if T > 1 else eh[i:i + 1].numpy()
                p_seq = torch.cat([ph[i:i + 1], pf[i, bi, :T - 1]], dim=0).numpy() if T > 1 else ph[i:i + 1].numpy()
                xn_seq = ef[i, bi, :T].numpy()
                pn_seq = pf[i, bi, :T].numpy()
                a_seq = af[i, bi, :T].numpy()
                ach = extract_achieved_goal_blocks_torch(dom, ef[i, bi, :T]).numpy()
                eps.append(dict(
                    x=x_seq, pro=p_seq, x_next=xn_seq, pro_next=pn_seq,
                    a_blk=a_seq, achieved_next=ach, goal_blocks=ach[-1],
                    T_max=T, has_real_goal=False,
                ))
    return eps


def run_task5_single_domain_ctrl_s65m(
    dom: str,
    seed: int = 6501,
    online_native_steps: int = 20000,
    n_eval: int = 32,
    offline_steps: int = 6000,
    device: str = 'cuda:0',
    gpu_uuid: str = None,
) -> dict:
    """Task 5 Complete Single-Domain Controller Training & P1 / P2 / P3 Evaluation on one of the 4 single domains!

    - Uses the trained Task 5 single-domain world model (`t5_single_<dom>_20k`).
    - On CausalWorld (`cw_pushing`, `cw_picking`, `cw_stacking2`), uses native 9-DoF delta codec (`cw_centroid_squeeze=False`)
      so 3-finger grasping & lifting learned from official `GraspingPolicy` data are 100% expressible!
    - Trains single-domain offline Critic + Distilled Prior strictly on Stage 65m single-domain data (65,536-root pool).
    - Evaluates ALL 3 protocols on strictly held-out `manifest_official_task_s65.pt` (`n_eval=32`):
        * `P1_offline_prior`: zero-planning distilled prior policy trained on new grasping-rich single-domain data.
        * `P2_prospective_mpc`: fixed symmetric-KL GMM-CEM planning with frozen single-domain WM + offline Critic/Prior (`L=0`).
        * `P3_online_any_L0`: Task 6 fixed symmetric-KL + dual-buffer (`online_ratio=0.85`) + `Any`-Bellman (`L=0`,
          `online_native_steps=20000`) with full official `Any / Final / Native / Return`!
    """
    from whatif.stage65m_seven.train_seven_s65m import load_model_s65m

    assert dom in SINGLE_DOMAINS_4_S65M, f'Not a Task 5 single domain: {dom}'
    dev = torch.device(device)
    RES_S65M.mkdir(parents=True, exist_ok=True)
    ecc_trace = []
    ecc_p = RES_S65M / f'ecc_anomaly_t5_ctrl_{dom}_s{int(seed)}_pid{os.getpid()}.json'
    ecc_s = resolve_and_assert_cuda_gpu_s65l(dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
                                             anomaly_save_path=ecc_p, context=f't5_ctrl_{dom}_start')
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    arm_name = f't5_single_{dom}_20k'
    model, ck = load_model_s65m(arm_name, dev, seed=seed)
    adapter = Stage65mWMAdapter(model, dom, device=device)

    # Full native 9-DoF delta codec on CW domains (enables 3-finger grasping/lifting!); standard delta codec on FetchSlide
    codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=False)
    eval_manifest = torch.load(DATA_S65 / 'manifest_official_task_s65.pt', map_location='cpu', weights_only=False)

    # 1. Train offline Critic + Distilled Prior on NEW Stage 65m single-domain data (includes official CW GraspingPolicy!)
    off_ckpt_p = RES_S65M / f't5_offline_wp_{dom}_s{int(seed)}.pt'
    off_eps = _load_stage65m_single_domain_offline_episodes(dom, max_roots=2048)
    s0_t = build_goal_state_features_torch(
        dom,
        torch.from_numpy(off_eps[0]['x'][0:1]).to(dev),
        torch.from_numpy(off_eps[0]['pro'][0:1]).to(dev),
        torch.from_numpy(off_eps[0]['goal_blocks'][None]).to(dev),
    )
    sdim = int(s0_t.shape[-1])
    critic = ResidualTerminalValueS65F(dom, sdim, hid=256).to(dev)
    prior = DistilledPriorPolicyS65F(dom, sdim, codec.blk_param_dim, hid=256).to(dev)

    if off_ckpt_p.exists():
        ck_wp = torch.load(off_ckpt_p, map_location='cpu', weights_only=False)
        critic.load_state_dict(ck_wp['critic_state'], strict=True)
        prior.load_state_dict(ck_wp['prior_state'], strict=True)
    else:
        critic_t = copy.deepcopy(critic).eval()
        for p in critic_t.parameters():
            p.requires_grad_(False)
        opt_c0 = torch.optim.AdamW(critic.parameters(), lr=3e-4, weight_decay=1e-4)
        opt_p0 = torch.optim.AdamW(prior.parameters(), lr=3e-4, weight_decay=1e-4)
        off_buf = DualEpisodeBufferS65M(dom, online_ratio=0.0, max_offline_eps=8000)
        for ep in off_eps:
            off_buf.add_offline_episode(ep)
        rng_off = np.random.default_rng(int(seed) + 55001 + DOMAIN_TO_ID[dom] * 31)
        critic.train()
        prior.train()
        for st in range(1, int(offline_steps) + 1):
            b = off_buf.sample_mixed_batch(256, codec, rng_off, dev, n_step=3, her_ratio=0.60)
            update_critic_and_prior_any_s65m(dom, critic, critic_t, prior, opt_c0, opt_p0, b, any_target=True)
        torch.save(dict(
            dom=dom, state_dim=sdim, blk_param_dim=codec.blk_param_dim,
            critic_state={k: v.detach().cpu() for k, v in critic.state_dict().items()},
            prior_state={k: v.detach().cpu() for k, v in prior.state_dict().items()},
        ), off_ckpt_p)

    critic.eval()
    prior.eval()

    h_base, _ = P3_HORIZON_TAIL_S65F[dom]
    env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)

    def _make_score_fn(gb_t_cur, tau_end_cur, cr_net):
        def _sc(out_r, _ac, _kn):
            poses = out_r['pose']
            x_e = poses[:, -1]
            p_e = out_r['proprio'][:, -1]
            gb_e = gb_t_cur[None].expand(x_e.shape[0], -1, -1)
            tau_e = torch.full((x_e.shape[0],), float(tau_end_cur), device=dev, dtype=torch.float32)
            w_e = cr_net.value(x_e, p_e, gb_e, tau_e)
            s_all = native_score_s65f(dom, poses, gb_e[:, None].expand(-1, poses.shape[1], -1, -1))
            j_v = torch.maximum(w_e, s_all.amax(dim=1))
            if tau_end_cur > 0:
                phi_all = task_potential_s65f(dom, poses, gb_e[:, None].expand(-1, poses.shape[1], -1, -1))
                j_v = j_v + 0.15 * phi_all.amax(dim=1)
            return j_v
        return _sc

    def _eval_policy(mode: str, cr_net, pr_net) -> dict:
        fin_s, any_s, nat_s, ret_s, anc_s, ms_s, ent_s = [], [], [], [], [], [], []
        for ei, ep_spec in enumerate(eval_manifest[dom][:int(n_eval)]):
            obs = restore_env_s65d(env, dom, ep_spec['restore_spec']) if (isinstance(ep_spec, dict) and 'restore_spec' in ep_spec) else env.reset(seed=int(ep_spec))
            gb_t = torch.as_tensor(obs['goal_blocks'].copy(), device=dev, dtype=torch.float32)
            warm_k, prev_a_end = None, None
            ep_ret, ep_any, ep_fin, ep_frac = 0.0, False, False, 0.0
            ep_anc, ep_blks = 0, 0
            for bi in range(env.max_steps):
                ep_blks += 1
                tau_rem = env.max_steps - bi
                tp0 = time.perf_counter()
                if mode == 'P1_offline_prior':
                    with torch.no_grad():
                        xt = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)[None]
                        pt = torch.as_tensor(obs['proprio'], device=dev, dtype=torch.float32)[None]
                        tt = torch.tensor([float(tau_rem)], device=dev, dtype=torch.float32)
                        mu, _ = pr_net(xt, pt, gb_t[None], tt)
                        kn = mu.clamp(-1.0, 1.0).reshape(1, 1, codec.n_knots, codec.knot_dim)
                        a_np = codec.decode_knots(kn, xt, tail_blocks=0)[0, 0].cpu().numpy().astype(np.float32)
                    ms_s.append((time.perf_counter() - tp0) * 1000.0)
                else:
                    h_eff = min(h_base, tau_rem)
                    r_ctx = adapter.prepare_root(dom, obs)
                    tau_end = max(0, tau_rem - h_eff)
                    cfg = CleanACMPCConfigV2(
                        horizon=h_eff, tail_blocks=0, num_samples=128, num_elites=16, n_iters=4, beta=2.0,
                        sampler_mode='gmm_cem', gmm_components=3, sampling_center_mode='warm',
                        reg_center_mode='brake', reg_lambda=0.02, n_prior_rollouts=16, use_anchors=True,
                    )
                    res_s = solve_clean_ac_mpc_v2(
                        adapter, codec, r_ctx, _make_score_fn(gb_t, tau_end, cr_net), cfg,
                        warm_knots=codec.pad_warm_knots(warm_k, h_eff), prev_action_end=prev_a_end,
                        prior_policy=pr_net, prior_codec=codec, goal_blocks_t=gb_t, tau_blocks=tau_rem,
                        seed=65700 + ei * 1000 + bi,
                    )
                    ms_s.append((time.perf_counter() - tp0) * 1000.0)
                    ent_s.append(float(res_s.get('gmm_entropy', 0.0)))
                    a_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
                    prev_a_end = res_s['a_exec_end_undithered'].detach().clone()
                    if res_s['executed_anchor']:
                        ep_anc += 1
                    x_prev_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)

                obs, rew, term, trunc, info = env.step(a_np)
                if mode != 'P1_offline_prior':
                    x_next_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                    warm_k = codec.shift_warm_knots(res_s['best_knots'], bool(res_s['executed_anchor']), x_prev_t, x_next_t)
                ep_ret += float(rew)
                ep_any = ep_any or bool(info.get('official_substep_any_success', False))
                ep_fin = bool(info.get('official_success', False))
                ep_frac = float(info.get('official_frac_success', float(ep_fin)))
                if term or trunc:
                    break
            fin_s.append(float(ep_fin))
            any_s.append(float(ep_any))
            ret_s.append(float(ep_ret))
            anc_s.append(float(ep_anc / max(1, ep_blks)))
            nat_s.append(float(ep_frac) if dom.startswith('cw_') else float(ep_fin))
        return dict(
            n_episodes=len(fin_s),
            official_substep_any_success_rate=float(np.mean(any_s)),
            official_final_success_rate=float(np.mean(fin_s)),
            official_native_primary_score=float(np.mean(nat_s)),
            official_return_mean=float(np.mean(ret_s)),
            anchor_exec_rate=float(np.mean(anc_s)),
            gmm_entropy_mean=(float(np.mean(ent_s)) if ent_s else 0.0),
            plan_ms_per_block=float(np.mean(ms_s)) if ms_s else 0.0,
        )

    try:
        t0 = time.monotonic()
        res_p1 = _eval_policy('P1_offline_prior', critic, prior)
        res_p2 = _eval_policy('P2_prospective_mpc', critic, prior)

        # P3 Online Adaptation (Fixed GMM-CEM v2 + Dual-Buffer 85% + Any-Bellman + L=0, 20k online native steps!)
        cr_on = copy.deepcopy(critic).to(dev)
        cr_on_t = copy.deepcopy(cr_on).eval()
        for p in cr_on_t.parameters():
            p.requires_grad_(False)
        pr_on = copy.deepcopy(prior).to(dev)
        opt_c = torch.optim.AdamW(cr_on.parameters(), lr=3e-4, weight_decay=1e-4)
        opt_p = torch.optim.AdamW(pr_on.parameters(), lr=3e-4, weight_decay=1e-4)
        dual_buf = DualEpisodeBufferS65M(dom, online_ratio=0.85, max_offline_eps=4000)
        for ep in off_eps[:1024 * 3]:
            dual_buf.add_offline_episode(ep)

        eval_seeds = {int(e['seed']) if isinstance(e, dict) and 'seed' in e else int(e)
                      for e in eval_manifest[dom][:int(n_eval)] if isinstance(e, (int, np.integer)) or (isinstance(e, dict) and 'seed' in e)}
        on_seed_base = ONLINE_TRAIN_SEED_BASE_S65D + DOMAIN_TO_ID[dom] * 10000
        rng = np.random.default_rng(int(seed) + 75001 + DOMAIN_TO_ID[dom] * 97)
        n_on_steps, n_on_eps, n_on_upd = 0, 0, 0
        target_on_upd = int(online_native_steps) // int(BLOCK_STEPS_S59)

        while n_on_steps < int(online_native_steps):
            ep_s = on_seed_base + n_on_eps
            assert ep_s not in eval_seeds
            obs = env.reset(seed=ep_s)
            gb_np = obs['goal_blocks'].copy()
            gb_t = torch.as_tensor(gb_np, device=dev, dtype=torch.float32)
            ep_x, ep_p, ep_xn, ep_pn, ep_a, ep_ach = [], [], [], [], [], []
            warm_k, prev_a_end = None, None
            for bi in range(env.max_steps):
                if n_on_steps >= int(online_native_steps):
                    break
                tau_rem = env.max_steps - bi
                h_eff = min(h_base, tau_rem)
                r_ctx = adapter.prepare_root(dom, obs)
                tau_end = max(0, tau_rem - h_eff)
                cfg = CleanACMPCConfigV2(
                    horizon=h_eff, tail_blocks=0, num_samples=128, num_elites=16, n_iters=4, beta=2.0,
                    sampler_mode='gmm_cem', gmm_components=3, sampling_center_mode='warm',
                    reg_center_mode='brake', reg_lambda=0.02, n_prior_rollouts=16, use_anchors=True,
                )
                res_s = solve_clean_ac_mpc_v2(
                    adapter, codec, r_ctx, _make_score_fn(gb_t, tau_end, cr_on), cfg,
                    warm_knots=codec.pad_warm_knots(warm_k, h_eff), prev_action_end=prev_a_end,
                    prior_policy=pr_on, prior_codec=codec, goal_blocks_t=gb_t, tau_blocks=tau_rem,
                    seed=65900 + n_on_eps * 500 + bi,
                )
                a_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
                prev_a_end = res_s['a_exec_end_undithered'].detach().clone()
                x_prev_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)

                obs_n, _, term, trunc, info = env.step(a_np)
                x_next_t = torch.as_tensor(obs_n['x'], device=dev, dtype=torch.float32)
                warm_k = codec.shift_warm_knots(res_s['best_knots'], bool(res_s['executed_anchor']), x_prev_t, x_next_t)
                n_on_steps += int(info.get('exec_len', BLOCK_STEPS_S59))
                ep_x.append(obs['x'].copy())
                ep_p.append(obs['proprio'].copy())
                ep_xn.append(obs_n['x'].copy())
                ep_pn.append(obs_n['proprio'].copy())
                ep_a.append(a_np.copy())
                ep_ach.append(extract_achieved_goal_blocks_torch(dom, torch.from_numpy(obs_n['x'])[None])[0].numpy())
                obs = obs_n
                if term or trunc:
                    break
            if ep_x:
                dual_buf.add_online_episode(dict(
                    x=np.stack(ep_x), pro=np.stack(ep_p), x_next=np.stack(ep_xn), pro_next=np.stack(ep_pn),
                    a_blk=np.stack(ep_a), achieved_next=np.stack(ep_ach), goal_blocks=gb_np,
                    T_max=env.max_steps, has_real_goal=True,
                ))
                cr_on.train()
                pr_on.train()
                n_want = min(len(ep_x), max(0, target_on_upd - n_on_upd))
                for _ in range(n_want):
                    b_mix = dual_buf.sample_mixed_batch(256, codec, rng, dev, n_step=3, her_ratio=0.60)
                    update_critic_and_prior_any_s65m(dom, cr_on, cr_on_t, pr_on, opt_c, opt_p, b_mix, any_target=True)
                    n_on_upd += 1
                cr_on.eval()
                pr_on.eval()
            n_on_eps += 1
        while n_on_upd < target_on_upd and len(dual_buf.online_buf.episodes) > 0:
            cr_on.train()
            pr_on.train()
            b_mix = dual_buf.sample_mixed_batch(256, codec, rng, dev, n_step=3, her_ratio=0.60)
            update_critic_and_prior_any_s65m(dom, cr_on, cr_on_t, pr_on, opt_c, opt_p, b_mix, any_target=True)
            n_on_upd += 1
            cr_on.eval()
            pr_on.eval()

        res_p3 = _eval_policy('P3_online_any_L0', cr_on, pr_on)
        res_p3['online_native_steps'] = int(n_on_steps)
        res_p3['online_episodes'] = int(n_on_eps)
        res_p3['online_updates'] = int(n_on_upd)
        tot_d = max(1, dual_buf.total_online_samples_drawn + dual_buf.total_offline_samples_drawn)
        res_p3['observed_online_sample_fraction'] = float(dual_buf.total_online_samples_drawn / tot_d)
    finally:
        env.close()

    resolve_and_assert_cuda_gpu_s65l(dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
                                     anomaly_save_path=ecc_p, context=f't5_ctrl_{dom}_end')

    out = dict(
        domain=dom,
        arm_name=arm_name,
        seed=int(seed),
        codec_mode=('native_9dof_delta' if dom.startswith('cw_') else 'delta_knots'),
        n_eval=int(n_eval),
        online_native_steps=int(online_native_steps),
        eval_manifest_seeds_sha256=_manifest_seeds_sha256_s65d({dom: eval_manifest[dom]}, int(n_eval)),
        gpu_ref=gpu_ref,
        ecc_trace=ecc_trace,
        wall_sec=float(time.monotonic() - t0),
        P1_offline_prior=res_p1,
        P2_prospective_mpc=res_p2,
        P3_online_any_L0=res_p3,
    )
    out_p = RES_S65M / f'task5_ctrl_{dom}_n{int(n_eval)}_s{int(seed)}.json'
    dump_strict_json(out_p, out)
    print(
        f'[TASK5-CTRL {dom:14s}] P1 Any={res_p1["official_substep_any_success_rate"]*100:5.1f}% '
        f'| P2 Any={res_p2["official_substep_any_success_rate"]*100:5.1f}% '
        f'| P3 Any={res_p3["official_substep_any_success_rate"]*100:5.1f}% '
        f'Fin={res_p3["official_final_success_rate"]*100:5.1f}% Nat={res_p3["official_native_primary_score"]*100:5.1f}% '
        f'Ret={res_p3["official_return_mean"]:+6.2f}',
        flush=True,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['eval_wm', 'ctrl_t5'])
    ap.add_argument('--arm', default='t3_actor_substep_abd_20k')
    ap.add_argument('--domain', default='cw_pushing')
    ap.add_argument('--online-native-steps', type=int, default=20000)
    ap.add_argument('--n-eval', type=int, default=32)
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--gpu-uuid', default=None)
    args = ap.parse_args()
    if args.cmd == 'eval_wm':
        eval_wm_arm_s65m(args.arm, seed=args.seed, device=args.device, gpu_uuid=args.gpu_uuid)
    elif args.cmd == 'ctrl_t5':
        run_task5_single_domain_ctrl_s65m(
            args.domain, seed=args.seed, online_native_steps=args.online_native_steps,
            n_eval=args.n_eval, device=args.device, gpu_uuid=args.gpu_uuid,
        )


if __name__ == '__main__':
    main()
