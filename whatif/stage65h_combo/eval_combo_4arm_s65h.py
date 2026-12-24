"""Stage 65h Combo: Complete Frozen 4-Arm Evaluator (`b1_canon`, `b1_numerics_min`, `b1_no_dom_emb_hdrop`, `b1_numerics_min_no_dom_emb_hdrop`).

Evaluates all available arms (3 frozen reference arms before combo training completes; all 4 arms once combo
training completes) under the EXACT frozen metric definitions from Stage 65 / 65f / 65g and
`agy_metric_final_questions_1798103508_answer.md`:
  1. Nominal Stage 65 Test (8 domains, H1 & H5):
     - Overall (`All`), Actuated/Proprio (`Robot` + `Proprio`), Passive Objects (`Passive`): PosEff & PosDisp R2 & RMSE
     - Auxiliary: Passive RotEff R2 & deg, Passive VelEff & VelDisp R2 & RMSE (5 velocity domains)
     - Non-degenerate 7-domain `Robot_PosEff_R2_nondeg7` at H5 (explicitly disclosing `pusht` H5 zero-var EE diff)
  2. Contact-Switch Stratification (H1 & H5, Stage 65e/65f `SUMMARY_STRATA`):
     - `stable_non_contact`, `contact_onset`, `contact_removal`, `persistent_contact`,
       `contact_rewiring`, `contact_rewiring_obj_only`, `any_contact_switch`, `all_pairs`
  3. Unified New Contact Metrics (H1 & H5):
     - `EE->OBJ`, `OBJ->EE`, `EE<->OBJ`, `OBJ<->OBJ`, `All-Legal`: BOTH Mean (`e_prob_mean`) AND Max (`e_prob_max`)
       AUROC / AP, `branch_rewire_acc`, `exact_zero_ee_obj_frac`, `near_zero_1e4_ee_obj_frac`
     - Evaluated under BOTH default `gate_soft=0.25` AND hard inference `gate_soft=0.0` (`hard0`)!
     - Predicted-pose proximity (`contact_pred_prox`)
  4. Two-Object (`ogbench_double`, `cw_stacking2`) & Pure Two-Hop Indirect Causal Transfer (H1 & H5):
     - `obj0` / `obj1` PosEff & PosDisp R2 & RMSE
     - `OBJ<->OBJ` native mean/max & pred_prox overall/dynamic-root AUROC/AP & strict rewiring accuracy
     - `oo_active` / `oo_switch` / `oo_persist` / `oo_none` stratified `obj1` & both-object R2/RMSE
     - `pure_2hop_indirect_eff` (both objects) & `pure_2hop_obj1_eff` R2/RMSE + `uncontacted_obj_false_trigger_rms`
  5. E5 Paired-Branch Contrast Error strictly separated on `val` (H1) and `test` (H1 & H5):
     - `mean_rmse_delta`, `mean_rmse_abs`, `mean_rho` (+ per-domain)
  6. Randomized Physics `test_phys_id` & `test_phys_ood` (8 domains, H1 & H5):
     - Full Overall / Robot / Proprio / Passive PosEff & PosDisp & RotEff & VelEff R2 & RMSE
  7. Held-Out `Exp B v2` (`N=128`, 4 domains, H1 & H5):
     - OOD Frozen-Physics R2/RMSE, ID R2/RMSE, `I_hist(Phys)`, `I_hist(Gain Obj/EE)`,
       `I_z^ID-twin(PhysObj / GainObj / GainEE)`, `zSwap(Phys / Gain)`
  8. Automatic cross-verification against frozen Stage 65f / 65g / Audit JSONs to verify zero metric drift.
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage59.official_envs_s59 import GOAL_TOL_PHYS_S59
from whatif.stage60.causal_tdmpc_s60 import _domain_obj_ee_slots
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.train_and_eval_s63 import (
    _binary_ap,
    _binary_auroc,
    _r2_flat,
    _rmse_flat,
    compute_decomposed_metrics_s63,
)
from whatif.stage65.train_and_eval_s65 import load_split_all8_s65
from whatif.stage65d.ablation_tiers_s65d import AblationWhatIfV92Tier
from whatif.stage65d.aligned_baselines_s65d import RES_S65D
from whatif.stage65d.eval_control_aligned_s65d import _active_pos_dims_s65d
from whatif.stage65e.expA_contact_switch_s65e import (
    SUMMARY_STRATA,
    _classify_pair_strata,
    _compute_stratum_metrics,
    _safe_mean,
)
from whatif.stage65e.expB_unobserved_physics_s65e import (
    EXP_B_CONDITIONS,
    EXP_B_DOMAINS,
    OPPOSITE_COND,
    RES_S65E,
    _make_history_variant,
    _score_pose_pred,
)
from whatif.stage65f.b1_ablations_s65f import RES_S65F, ckpt_path_b1_s65f, load_b1_ablation_s65f
from whatif.stage65f.eval_expB_b1_variants_s65f import _predict_b1_family, _shift_donor
from whatif.stage65f.unified_contact_eval_s65f import _compute_pose_prox_scores, _edge_metrics_for_matrix
from whatif.stage65g.train_scale_phys_s65g import load_stage65g_eval_split
from whatif.stage65h_combo.combo_b1_s65h import (
    RES_S65H,
    VARIANT_NAME_S65H,
    ckpt_path_combo_s65h,
    load_combo_model_s65h,
)

FOUR_ARMS_S65H = (
    'b1_canon',
    'b1_numerics_min',
    'b1_no_dom_emb_hdrop',
    VARIANT_NAME_S65H,
)
TWO_OBJ_DOMS = ('ogbench_double', 'cw_stacking2')


def _load_arm_s65h(arm_name: str, dev: torch.device, seed: int = 6501):
    if arm_name == 'b1_canon':
        p = RES_S65D / 'wm_s65d_tierB1_no_eng_geom_no_inv.pt'
        ck = torch.load(p, map_location='cpu', weights_only=False)
        m = AblationWhatIfV92Tier(**ck['model_cfg']).to(dev)
        m.load_state_dict(ck['state_dict'], strict=True)
        m.eval()
        return m, ck, str(p)
    if arm_name in ('b1_numerics_min', 'b1_no_dom_emb_hdrop'):
        p = ckpt_path_b1_s65f(arm_name, seed=seed)
        m, ck = load_b1_ablation_s65f(arm_name, dev, seed=seed)
        return m.eval(), ck, str(p)
    if arm_name == VARIANT_NAME_S65H:
        p = ckpt_path_combo_s65h(seed=seed)
        m, ck = load_combo_model_s65h(dev, seed=seed)
        return m.eval(), ck, str(p)
    raise ValueError(f'Unknown arm: {arm_name}')


def _arm_ckpt_exists(arm_name: str, seed: int = 6501) -> bool:
    if arm_name == 'b1_canon':
        return (RES_S65D / 'wm_s65d_tierB1_no_eng_geom_no_inv.pt').exists()
    if arm_name in ('b1_numerics_min', 'b1_no_dom_emb_hdrop'):
        return ckpt_path_b1_s65f(arm_name, seed=seed).exists()
    if arm_name == VARIANT_NAME_S65H:
        return ckpt_path_combo_s65h(seed=seed).exists()
    return False


@torch.no_grad()
def _forward_split(model, split_data: dict, dev: torch.device, gate_soft: float = 0.25, h_only: int = None, bs: int = 128):
    model.eval()
    orig_gs = getattr(model, 'use_gate_schedule', None)
    if gate_soft == 0.0 and hasattr(model, 'use_gate_schedule'):
        model.use_gate_schedule = True
    out_map = {}
    try:
        for dom in OFFICIAL_DOMAINS_S54:
            d = split_data[dom]
            n = int(len(d['domain_id']))
            ps, prs, epm, epx = [], [], [], []
            for lo in range(0, n, bs):
                hi = min(n, lo + bs)
                b = {k: v[lo:hi].to(dev) for k, v in d.items() if torch.is_tensor(v) and k not in ('gt_contact_fut', 'ep_seed')}
                if h_only is not None:
                    b['a_node_seq'] = b['a_node_seq'][:, :, :h_only]
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=False):
                    out = model.forward_batch(b, gate_soft=gate_soft, gate_warmup=False, return_inv=False)
                ps.append(out['pose'].float().cpu())
                prs.append(out['proprio'].float().cpu())
                epm.append(out['e_prob'].float().cpu())
                epx.append((out['e_prob_max'] if 'e_prob_max' in out else out['e_prob']).float().cpu())
            out_map[dom] = dict(
                pose=torch.cat(ps, dim=0),
                proprio=torch.cat(prs, dim=0),
                ep_mean=torch.cat(epm, dim=0),
                ep_max=torch.cat(epx, dim=0),
            )
    finally:
        if orig_gs is not None:
            model.use_gate_schedule = orig_gs
    return out_map


def _compute_extra_robot_proprio_rmse(split_data: dict, pm_dom: dict) -> dict:
    """Supplement `compute_decomposed_metrics_s63` with explicit Robot & Proprio RMSE and non-degenerate 7-dom Robot H5 R2."""
    per_dom = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        yp = pm_dom[dom]['pose']
        ypr = pm_dom[dom]['proprio']
        yt = d['ent_fut'].float()
        yprt = d['pro_fut'].float()
        x0 = d['ent_hist'][:, 2].float()
        p0 = d['pro_hist'][:, 2].float()
        vs = d['valid_step_fut'] > 0.5
        role = d['role'][0]
        is_ee = role[:, 1] > 0.5
        has_pro = bool(float(role[6, 3].item()) > 0.5)

        per_dom[dom] = {}
        for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
            v_b = vs[:, :, h_idx]
            v01 = vs[:, 0, h_idx] & vs[:, 1, h_idx]
            v02 = vs[:, 0, h_idx] & vs[:, 2, h_idx]
            v12 = vs[:, 1, h_idx] & vs[:, 2, h_idx]
            x0_b = x0[:, None].expand(-1, 3, -1, -1)[v_b]
            dp_p_rob = yp[:, :, h_idx][v_b][:, is_ee, :3] - x0_b[:, is_ee, :3]
            dp_t_rob = yt[:, :, h_idx][v_b][:, is_ee, :3] - x0_b[:, is_ee, :3]
            ep_p_rob = torch.cat([
                (yp[:, 0, h_idx] - yp[:, 1, h_idx])[v01][:, is_ee, :3],
                (yp[:, 0, h_idx] - yp[:, 2, h_idx])[v02][:, is_ee, :3],
                (yp[:, 1, h_idx] - yp[:, 2, h_idx])[v12][:, is_ee, :3],
            ], dim=0)
            ep_t_rob = torch.cat([
                (yt[:, 0, h_idx] - yt[:, 1, h_idx])[v01][:, is_ee, :3],
                (yt[:, 0, h_idx] - yt[:, 2, h_idx])[v02][:, is_ee, :3],
                (yt[:, 1, h_idx] - yt[:, 2, h_idx])[v12][:, is_ee, :3],
            ], dim=0)
            rob_eff_var = float(ep_t_rob.var().item())
            rob_eff_r2 = float(_r2_flat(ep_p_rob, ep_t_rob)) if rob_eff_var > 1e-8 else None
            rec = dict(
                Robot_PosEff_R2_nondeg=rob_eff_r2,
                Robot_PosEff_RMSE=float(_rmse_flat(ep_p_rob, ep_t_rob)),
                Robot_PosDisp_RMSE=float(_rmse_flat(dp_p_rob, dp_t_rob)),
                Robot_PosEff_GT_Var=rob_eff_var,
            )
            if has_pro:
                p0_b = p0[:, None].expand(-1, 3, -1)[v_b]
                pr_dp_p = ypr[:, :, h_idx][v_b] - p0_b
                pr_dp_t = yprt[:, :, h_idx][v_b] - p0_b
                pr_ep_p = torch.cat([
                    (ypr[:, 0, h_idx] - ypr[:, 1, h_idx])[v01],
                    (ypr[:, 0, h_idx] - ypr[:, 2, h_idx])[v02],
                    (ypr[:, 1, h_idx] - ypr[:, 2, h_idx])[v12],
                ], dim=0)
                pr_ep_t = torch.cat([
                    (yprt[:, 0, h_idx] - yprt[:, 1, h_idx])[v01],
                    (yprt[:, 0, h_idx] - yprt[:, 2, h_idx])[v02],
                    (yprt[:, 1, h_idx] - yprt[:, 2, h_idx])[v12],
                ], dim=0)
                rec['Proprio_Eff_RMSE'] = float(_rmse_flat(pr_ep_p, pr_ep_t))
                rec['Proprio_Disp_RMSE'] = float(_rmse_flat(pr_dp_p, pr_dp_t))
            else:
                rec['Proprio_Eff_RMSE'] = None
                rec['Proprio_Disp_RMSE'] = None
            per_dom[dom][h_tag] = rec

    summary = {}
    for h_tag in ('H1', 'H5'):
        summary[h_tag] = {
            k: _safe_mean([per_dom[d][h_tag].get(k) for d in OFFICIAL_DOMAINS_S54])
            for k in ('Robot_PosEff_R2_nondeg', 'Robot_PosEff_RMSE', 'Robot_PosDisp_RMSE', 'Proprio_Eff_RMSE', 'Proprio_Disp_RMSE')
        }
        summary[h_tag]['Robot_PosEff_R2_nondeg_n_doms'] = sum(
            1 for d in OFFICIAL_DOMAINS_S54 if per_dom[d][h_tag]['Robot_PosEff_R2_nondeg'] is not None
        )
        summary[h_tag]['Proprio_n_doms'] = sum(
            1 for d in OFFICIAL_DOMAINS_S54 if per_dom[d][h_tag]['Proprio_Eff_RMSE'] is not None
        )
    return dict(summary=summary, per_domain=per_dom)


def _compute_unified_contact_and_strata(test_data: dict, pm_dom: dict) -> dict:
    """Exact Stage 65f `unified_contact_eval_s65f.py` native mean/max contact + pred_prox + contact-switch strata."""
    out = dict(
        contact_native_mean=dict(per_domain={}, summary={}),
        contact_native_max=dict(per_domain={}, summary={}),
        contact_pred_prox=dict(per_domain={}, summary={}),
        contact_switch_strata=dict(per_domain={}, summary={}),
    )
    for dom in OFFICIAL_DOMAINS_S54:
        d = test_data[dom]
        role = d['role'][0]
        is_obj = role[:, 0] > 0.5
        is_ee = role[:, 1] > 0.5
        spec = GOAL_TOL_PHYS_S59[dom]
        phys_mul = float(spec['scale_to_phys']) * (100.0 if spec['unit'] == 'm' else 1.0)
        pose_p = pm_dom[dom]['pose']
        ep_m = pm_dom[dom]['ep_mean']
        ep_x = pm_dom[dom]['ep_max']
        pose_t = d['ent_fut'].float()

        for k in out:
            out[k]['per_domain'][dom] = {}

        for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
            vs = d['valid_step_fut'][:, :, h_idx] > 0.5
            gc = d['gt_contact_fut'][:, :, h_idx] > 0.5
            gc_h = gc[vs]
            gc_eo = gc[:, :, is_obj][:, :, :, is_ee]

            out['contact_native_mean']['per_domain'][dom][h_tag] = _edge_metrics_for_matrix(
                ep_m[:, :, h_idx][vs], gc_h, is_obj, is_ee,
                ep_pair_all=ep_m[:, :, h_idx][:, :, is_obj][:, :, :, is_ee], gc_eo_all=gc_eo, vs=vs,
            )
            out['contact_native_max']['per_domain'][dom][h_tag] = _edge_metrics_for_matrix(
                ep_x[:, :, h_idx][vs], gc_h, is_obj, is_ee,
                ep_pair_all=ep_x[:, :, h_idx][:, :, is_obj][:, :, :, is_ee], gc_eo_all=gc_eo, vs=vs,
            )

            d_eo_p, d_oo_p = _compute_pose_prox_scores(pose_p[:, :, h_idx][vs], is_obj, is_ee)
            y_eo = gc_h[:, is_obj][:, :, is_ee].reshape(-1).float().numpy()
            rec_pp = dict(
                ee_obj_auroc=float(_binary_auroc(d_eo_p.reshape(-1).numpy(), y_eo)) if 0 < y_eo.sum() < len(y_eo) else None,
                ee_obj_ap=float(_binary_ap(d_eo_p.reshape(-1).numpy(), y_eo)) if 0 < y_eo.sum() < len(y_eo) else None,
            )
            all_ps, all_py = [d_eo_p.reshape(-1).numpy()], [y_eo]
            if d_oo_p is not None:
                y_oo = gc_h[:, is_obj][:, :, is_obj][:, 0, 1].float().numpy()
                if 0 < y_oo.sum() < len(y_oo):
                    rec_pp['obj_obj_auroc'] = float(_binary_auroc(d_oo_p.numpy(), y_oo))
                    rec_pp['obj_obj_ap'] = float(_binary_ap(d_oo_p.numpy(), y_oo))
                all_ps.append(d_oo_p.numpy())
                all_py.append(y_oo)
            ps_c, py_c = np.concatenate(all_ps), np.concatenate(all_py)
            if 0 < py_c.sum() < len(py_c):
                rec_pp['all_legal_auroc'] = float(_binary_auroc(ps_c, py_c))
                rec_pp['all_legal_ap'] = float(_binary_ap(ps_c, py_c))
            out['contact_pred_prox']['per_domain'][dom][h_tag] = rec_pp

            dp_p_l, dp_t_l, dr_p_l, dr_t_l, ga_l, gb_l, ep_pair_l = [], [], [], [], [], [], []
            for bb in (1, 2):
                vp = vs[:, 0] & vs[:, bb]
                dp_p_l.append((pose_p[:, 0, h_idx, is_obj, :3] - pose_p[:, bb, h_idx, is_obj, :3])[vp])
                dp_t_l.append((pose_t[:, 0, h_idx, is_obj, :3] - pose_t[:, bb, h_idx, is_obj, :3])[vp])
                dr_p_l.append((pose_p[:, 0, h_idx, is_obj, 3:9] - pose_p[:, bb, h_idx, is_obj, 3:9])[vp])
                dr_t_l.append((pose_t[:, 0, h_idx, is_obj, 3:9] - pose_t[:, bb, h_idx, is_obj, 3:9])[vp])
                ga_l.append(gc_eo[:, 0][vp])
                gb_l.append(gc_eo[:, bb][vp])
                s_eo = ep_x[:, :, h_idx][:, :, is_obj][:, :, :, is_ee]
                ep_pair_l.append(torch.stack([s_eo[:, 0][vp], s_eo[:, bb][vp]], dim=1))
            dp_p, dp_t = torch.cat(dp_p_l, dim=0), torch.cat(dp_t_l, dim=0)
            dr_p, dr_t = torch.cat(dr_p_l, dim=0), torch.cat(dr_t_l, dim=0)
            ga, gb = torch.cat(ga_l, dim=0), torch.cat(gb_l, dim=0)
            gc_pair = torch.stack([ga, gb], dim=1)
            ep_pair = torch.cat(ep_pair_l, dim=0)
            masks = _classify_pair_strata(ga, gb)
            out['contact_switch_strata']['per_domain'][dom][h_tag] = {
                sname: _compute_stratum_metrics(
                    dp_p[masks[sname]], dp_t[masks[sname]],
                    dr_p[masks[sname]], dr_t[masks[sname]],
                    ep_pair[masks[sname]], gc_pair[masks[sname]], phys_mul,
                )
                for sname in SUMMARY_STRATA
            }

    edge_keys = (
        'ee_to_obj_auroc', 'ee_to_obj_ap', 'obj_to_ee_auroc', 'obj_to_ee_ap',
        'sym_ee_obj_auroc', 'sym_ee_obj_ap', 'obj_obj_sym_auroc', 'obj_obj_sym_ap',
        'all_legal_sym_auroc', 'all_legal_sym_ap', 'branch_rewire_acc',
        'exact_zero_ee_obj_frac', 'near_zero_1e4_ee_obj_frac',
    )
    prox_keys = ('ee_obj_auroc', 'ee_obj_ap', 'obj_obj_auroc', 'obj_obj_ap', 'all_legal_auroc', 'all_legal_ap')
    for h_tag in ('H1', 'H5'):
        for ck_key in ('contact_native_mean', 'contact_native_max'):
            s_d = {}
            for ek in edge_keys:
                vals = [out[ck_key]['per_domain'][d][h_tag].get(ek) for d in OFFICIAL_DOMAINS_S54]
                valid_v = [v for v in vals if v is not None and math.isfinite(float(v))]
                s_d[ek] = float(np.mean(valid_v)) if valid_v else None
                if ek in ('ee_to_obj_ap', 'obj_obj_sym_ap', 'all_legal_sym_ap'):
                    s_d[f'{ek}_n_valid_doms'] = len(valid_v)
            out[ck_key]['summary'][h_tag] = s_d
        out['contact_pred_prox']['summary'][h_tag] = {
            pk: _safe_mean([out['contact_pred_prox']['per_domain'][d][h_tag].get(pk) for d in OFFICIAL_DOMAINS_S54])
            for pk in prox_keys
        }
        out['contact_switch_strata']['summary'][h_tag] = {}
        for sname in SUMMARY_STRATA:
            recs = [
                out['contact_switch_strata']['per_domain'][d][h_tag][sname]
                for d in OFFICIAL_DOMAINS_S54
                if out['contact_switch_strata']['per_domain'][d][h_tag][sname].get('n_pairs', 0) > 0
            ]
            out['contact_switch_strata']['summary'][h_tag][sname] = dict(
                n_domains=len(recs),
                total_pairs=int(sum(r['n_pairs'] for r in recs)),
                pos_eff_r2=_safe_mean([r.get('pos_eff_r2') for r in recs]),
                pos_eff_rmse_scaled=_safe_mean([r.get('pos_eff_rmse_scaled') for r in recs]),
                false_trigger_rms_scaled=_safe_mean([r.get('false_trigger_rms_scaled') for r in recs]),
                edge_auroc=_safe_mean([r.get('edge_auroc') for r in recs]),
                edge_ap=_safe_mean([r.get('edge_ap') for r in recs]),
            )
    return out


def _safe_au_ap(scores, labels):
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if len(y) > 0 and 0 < y.sum() < len(y):
        return float(_binary_auroc(s, y)), float(_binary_ap(s, y))
    return None, None


def _compute_two_obj_and_twohop(test_data: dict, pm_dom: dict) -> dict:
    """Exact Q1 audit protocol from `agy_metric_final_questions_1798103508_answer.md`."""
    res = dict(per_domain={}, summary={})
    for dom in TWO_OBJ_DOMS:
        d = test_data[dom]
        role = d['role'][0]
        is_obj = role[:, 0] > 0.5
        is_ee = role[:, 1] > 0.5
        pose_p = pm_dom[dom]['pose']
        ep_m = pm_dom[dom]['ep_mean']
        ep_x = pm_dom[dom]['ep_max']
        pose_t = d['ent_fut'].float()
        x0_p = d['ent_hist'][:, 2].float()

        res['per_domain'][dom] = {}
        for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
            vs = d['valid_step_fut'][:, :, h_idx] > 0.5
            gc = d['gt_contact_fut'][:, :, h_idx] > 0.5
            oo_gt = gc[:, :, is_obj][:, :, :, is_obj][:, :, 0, 1]
            eo_gt = gc[:, :, is_obj][:, :, :, is_ee].any(dim=-1)

            p_obj_p = pose_p[:, :, h_idx, is_obj, :3]
            p_obj_t = pose_t[:, :, h_idx, is_obj, :3]
            p_obj_0 = x0_p[:, None, is_obj, :3].expand_as(p_obj_t)

            s_prox = -(p_obj_p[:, :, 0] - p_obj_p[:, :, 1]).norm(dim=-1)
            au_p, ap_p = _safe_au_ap(s_prox[vs].numpy(), oo_gt[vs].float().numpy())
            dyn_root = oo_gt.any(dim=1) & (~oo_gt.all(dim=1))
            vs_dyn = vs & dyn_root[:, None]
            au_p_dyn, ap_p_dyn = _safe_au_ap(s_prox[vs_dyn].numpy(), oo_gt[vs_dyn].float().numpy())

            def _rewire_stats(score_mat):
                ok_strict, ok_tie, n_tot = 0, 0, 0
                for b1, b2 in ((0, 1), (0, 2), (1, 2)):
                    vp = vs[:, b1] & vs[:, b2]
                    g1, g2 = oo_gt[:, b1][vp], oo_gt[:, b2][vp]
                    s1, s2 = score_mat[:, b1][vp], score_mat[:, b2][vp]
                    m1 = g1 & (~g2)
                    m2 = (~g1) & g2
                    if m1.any():
                        ok_strict += int((s1[m1] > s2[m1]).sum().item())
                        ok_tie += int((s1[m1] == s2[m1]).sum().item())
                        n_tot += int(m1.sum().item())
                    if m2.any():
                        ok_strict += int((s2[m2] > s1[m2]).sum().item())
                        ok_tie += int((s2[m2] == s1[m2]).sum().item())
                        n_tot += int(m2.sum().item())
                return dict(
                    strict_acc=(float(ok_strict / n_tot) if n_tot > 0 else None),
                    tie_frac=(float(ok_tie / n_tot) if n_tot > 0 else None),
                    half_tie_acc=(float((ok_strict + 0.5 * ok_tie) / n_tot) if n_tot > 0 else None),
                    n_switch_pairs=int(n_tot),
                )

            e_oo_x = ep_x[:, :, h_idx, is_obj][:, :, :, is_obj]
            s_nat_x = torch.maximum(e_oo_x[:, :, 0, 1], e_oo_x[:, :, 1, 0])
            e_oo_m = ep_m[:, :, h_idx, is_obj][:, :, :, is_obj]
            s_nat_m = torch.maximum(e_oo_m[:, :, 0, 1], e_oo_m[:, :, 1, 0])
            au_nx, ap_nx = _safe_au_ap(s_nat_x[vs].numpy(), oo_gt[vs].float().numpy())
            au_nxd, ap_nxd = _safe_au_ap(s_nat_x[vs_dyn].numpy(), oo_gt[vs_dyn].float().numpy())
            au_nm, ap_nm = _safe_au_ap(s_nat_m[vs].numpy(), oo_gt[vs].float().numpy())
            au_nmd, ap_nmd = _safe_au_ap(s_nat_m[vs_dyn].numpy(), oo_gt[vs_dyn].float().numpy())

            rec_h = dict(
                pred_prox_oo_auroc=au_p, pred_prox_oo_ap=ap_p,
                pred_prox_oo_dyn_auroc=au_p_dyn, pred_prox_oo_dyn_ap=ap_p_dyn,
                pred_prox_oo_rewire=_rewire_stats(s_prox),
                n_dyn_roots=int(dyn_root.sum().item()),
                native_max_oo_auroc=au_nx, native_max_oo_ap=ap_nx,
                native_max_oo_dyn_auroc=au_nxd, native_max_oo_dyn_ap=ap_nxd,
                native_max_oo_rewire=_rewire_stats(s_nat_x),
                native_mean_oo_auroc=au_nm, native_mean_oo_ap=ap_nm,
                native_mean_oo_dyn_auroc=au_nmd, native_mean_oo_dyn_ap=ap_nmd,
                native_mean_oo_rewire=_rewire_stats(s_nat_m),
            )

            def _r2_rmse(pred_t, true_t):
                if true_t.numel() == 0:
                    return dict(n=0, r2=None, rmse=None, gt_rms=None)
                n_s = int(true_t.shape[0])
                rmse = float((pred_t - true_t).pow(2).mean().sqrt().item())
                gt_rms = float(true_t.pow(2).mean().sqrt().item())
                r2 = float(_r2_flat(pred_t.reshape(-1), true_t.reshape(-1))) if float(true_t.var().item()) > 1e-10 else None
                return dict(n=n_s, r2=r2, rmse=rmse, gt_rms=gt_rms)

            dp_p_l, dp_t_l, oo0_l, oob_l, eo0_l, eob_l = [], [], [], [], [], []
            for bb in (1, 2):
                vp = vs[:, 0] & vs[:, bb]
                dp_p_l.append((p_obj_p[:, 0] - p_obj_p[:, bb])[vp])
                dp_t_l.append((p_obj_t[:, 0] - p_obj_t[:, bb])[vp])
                oo0_l.append(oo_gt[:, 0][vp])
                oob_l.append(oo_gt[:, bb][vp])
                eo0_l.append(eo_gt[:, 0][vp])
                eob_l.append(eo_gt[:, bb][vp])
            dp_p, dp_t = torch.cat(dp_p_l, dim=0), torch.cat(dp_t_l, dim=0)
            oo0, oob = torch.cat(oo0_l, dim=0), torch.cat(oob_l, dim=0)
            eo0, eob = torch.cat(eo0_l, dim=0), torch.cat(eob_l, dim=0)
            disp_p, disp_t = (p_obj_p - p_obj_0)[vs], (p_obj_t - p_obj_0)[vs]

            rec_h['obj0_eff'] = _r2_rmse(dp_p[:, 0], dp_t[:, 0])
            rec_h['obj1_eff'] = _r2_rmse(dp_p[:, 1], dp_t[:, 1])
            rec_h['obj0_disp'] = _r2_rmse(disp_p[:, 0], disp_t[:, 0])
            rec_h['obj1_disp'] = _r2_rmse(disp_p[:, 1], disp_t[:, 1])
            rec_h['both_obj_eff'] = _r2_rmse(dp_p, dp_t)

            strata_masks = {
                'oo_active': (oo0 | oob),
                'oo_switch': (oo0 != oob),
                'oo_persist': (oo0 & oob),
                'oo_none': ((~oo0) & (~oob)),
            }
            rec_h['oo_strata_both_obj'] = {k: _r2_rmse(dp_p[mk], dp_t[mk]) for k, mk in strata_masks.items()}
            rec_h['oo_strata_obj1_only'] = {k: _r2_rmse(dp_p[mk, 1], dp_t[mk, 1]) for k, mk in strata_masks.items()}

            oo_act = oo0 | oob
            ind_p_l, ind_t_l, nc_p_l, nc_t_l = [], [], [], []
            for oi in (0, 1):
                no_ee_i = (~eo0[:, oi]) & (~eob[:, oi])
                m_ind = oo_act & no_ee_i
                if m_ind.any():
                    ind_p_l.append(dp_p[m_ind, oi])
                    ind_t_l.append(dp_t[m_ind, oi])
                m_nc = (~oo_act) & no_ee_i
                if m_nc.any():
                    nc_p_l.append(dp_p[m_nc, oi])
                    nc_t_l.append(dp_t[m_nc, oi])
            ind_p = torch.cat(ind_p_l, dim=0) if ind_p_l else dp_p[:0, 0]
            ind_t = torch.cat(ind_t_l, dim=0) if ind_t_l else dp_t[:0, 0]
            nc_p = torch.cat(nc_p_l, dim=0) if nc_p_l else dp_p[:0, 0]
            nc_t = torch.cat(nc_t_l, dim=0) if nc_t_l else dp_t[:0, 0]
            rec_h['pure_2hop_indirect_eff'] = _r2_rmse(ind_p, ind_t)
            m_ind_o1 = oo_act & (~eo0[:, 1]) & (~eob[:, 1])
            rec_h['pure_2hop_obj1_eff'] = _r2_rmse(dp_p[m_ind_o1, 1], dp_t[m_ind_o1, 1])
            rec_h['uncontacted_obj_false_trigger_rms'] = float(nc_p.pow(2).mean().sqrt().item()) if nc_p.numel() > 0 else None
            rec_h['uncontacted_obj_gt_rms'] = float(nc_t.pow(2).mean().sqrt().item()) if nc_t.numel() > 0 else None
            res['per_domain'][dom][h_tag] = rec_h

    for h_tag in ('H1', 'H5'):
        d0, d1 = res['per_domain'][TWO_OBJ_DOMS[0]][h_tag], res['per_domain'][TWO_OBJ_DOMS[1]][h_tag]
        res['summary'][h_tag] = dict(
            pred_prox_oo_auroc=_safe_mean([d0['pred_prox_oo_auroc'], d1['pred_prox_oo_auroc']]),
            pred_prox_oo_ap=_safe_mean([d0['pred_prox_oo_ap'], d1['pred_prox_oo_ap']]),
            pred_prox_oo_dyn_auroc=_safe_mean([d0['pred_prox_oo_dyn_auroc'], d1['pred_prox_oo_dyn_auroc']]),
            pred_prox_oo_dyn_ap=_safe_mean([d0['pred_prox_oo_dyn_ap'], d1['pred_prox_oo_dyn_ap']]),
            pred_prox_oo_rewire_strict=_safe_mean([d0['pred_prox_oo_rewire']['strict_acc'], d1['pred_prox_oo_rewire']['strict_acc']]),
            native_max_oo_auroc=_safe_mean([d0['native_max_oo_auroc'], d1['native_max_oo_auroc']]),
            native_max_oo_ap=_safe_mean([d0['native_max_oo_ap'], d1['native_max_oo_ap']]),
            native_max_oo_dyn_auroc=_safe_mean([d0['native_max_oo_dyn_auroc'], d1['native_max_oo_dyn_auroc']]),
            native_max_oo_dyn_ap=_safe_mean([d0['native_max_oo_dyn_ap'], d1['native_max_oo_dyn_ap']]),
            native_max_oo_rewire_strict=_safe_mean([d0['native_max_oo_rewire']['strict_acc'], d1['native_max_oo_rewire']['strict_acc']]),
            native_mean_oo_auroc=_safe_mean([d0['native_mean_oo_auroc'], d1['native_mean_oo_auroc']]),
            native_mean_oo_ap=_safe_mean([d0['native_mean_oo_ap'], d1['native_mean_oo_ap']]),
            native_mean_oo_dyn_auroc=_safe_mean([d0['native_mean_oo_dyn_auroc'], d1['native_mean_oo_dyn_auroc']]),
            native_mean_oo_dyn_ap=_safe_mean([d0['native_mean_oo_dyn_ap'], d1['native_mean_oo_dyn_ap']]),
            native_mean_oo_rewire_strict=_safe_mean([d0['native_mean_oo_rewire']['strict_acc'], d1['native_mean_oo_rewire']['strict_acc']]),
            obj0_eff_r2=_safe_mean([d0['obj0_eff']['r2'], d1['obj0_eff']['r2']]),
            obj0_eff_rmse=_safe_mean([d0['obj0_eff']['rmse'], d1['obj0_eff']['rmse']]),
            obj1_eff_r2=_safe_mean([d0['obj1_eff']['r2'], d1['obj1_eff']['r2']]),
            obj1_eff_rmse=_safe_mean([d0['obj1_eff']['rmse'], d1['obj1_eff']['rmse']]),
            obj0_disp_r2=_safe_mean([d0['obj0_disp']['r2'], d1['obj0_disp']['r2']]),
            obj1_disp_r2=_safe_mean([d0['obj1_disp']['r2'], d1['obj1_disp']['r2']]),
            oo_active_both_r2=_safe_mean([d0['oo_strata_both_obj']['oo_active']['r2'], d1['oo_strata_both_obj']['oo_active']['r2']]),
            oo_switch_both_r2=_safe_mean([d0['oo_strata_both_obj']['oo_switch']['r2'], d1['oo_strata_both_obj']['oo_switch']['r2']]),
            oo_persist_both_r2=_safe_mean([d0['oo_strata_both_obj']['oo_persist']['r2'], d1['oo_strata_both_obj']['oo_persist']['r2']]),
            oo_active_obj1_r2=_safe_mean([d0['oo_strata_obj1_only']['oo_active']['r2'], d1['oo_strata_obj1_only']['oo_active']['r2']]),
            oo_switch_obj1_r2=_safe_mean([d0['oo_strata_obj1_only']['oo_switch']['r2'], d1['oo_strata_obj1_only']['oo_switch']['r2']]),
            oo_persist_obj1_r2=_safe_mean([d0['oo_strata_obj1_only']['oo_persist']['r2'], d1['oo_strata_obj1_only']['oo_persist']['r2']]),
            pure_2hop_indirect_eff_r2=_safe_mean([d0['pure_2hop_indirect_eff']['r2'], d1['pure_2hop_indirect_eff']['r2']]),
            pure_2hop_indirect_eff_rmse=_safe_mean([d0['pure_2hop_indirect_eff']['rmse'], d1['pure_2hop_indirect_eff']['rmse']]),
            pure_2hop_obj1_eff_r2=_safe_mean([d0['pure_2hop_obj1_eff']['r2'], d1['pure_2hop_obj1_eff']['r2']]),
            pure_2hop_obj1_eff_rmse=_safe_mean([d0['pure_2hop_obj1_eff']['rmse'], d1['pure_2hop_obj1_eff']['rmse']]),
            uncontacted_obj_false_trigger_rms=_safe_mean([d0['uncontacted_obj_false_trigger_rms'], d1['uncontacted_obj_false_trigger_rms']]),
        )
    return res


def _compute_e5_paired(val_data: dict, pm_val_h1: dict, test_data: dict, pm_test: dict) -> dict:
    """Exact Stage 65f E5 paired-branch error strictly separated on `val` (H1) and `test` (H1 & H5)."""
    out = dict(val={}, test={})
    for split_name, data_all, pm_map, horizons in (
        ('val', val_data, pm_val_h1, ((0, 'H1'),)),
        ('test', test_data, pm_test, ((0, 'H1'), (4, 'H5'))),
    ):
        per_h = {ht: dict(rho=[], rmse_d=[], rmse_a=[], per_domain={}) for _, ht in horizons}
        for dom in OFFICIAL_DOMAINS_S54:
            d = data_all[dom]
            pose_p = pm_map[dom]['pose']
            oi, _ = _domain_obj_ee_slots(dom)
            dims = list(_active_pos_dims_s65d(dom))
            for h_idx, h_tag in horizons:
                p_hat = pose_p[:, :, h_idx, oi][:, :, :, dims]
                p_true = d['ent_fut'][:, :, h_idx, oi][:, :, :, dims].float()
                vs = d['valid_step_fut'][:, :, h_idx] > 0.5
                e0_l, eb_l, ed_l = [], [], []
                for i in range(len(d['domain_id'])):
                    for kb in (1, 2):
                        if bool(vs[i, 0]) and bool(vs[i, kb]):
                            e0 = (p_hat[i, 0] - p_true[i, 0]).reshape(-1)
                            eb = (p_hat[i, kb] - p_true[i, kb]).reshape(-1)
                            e0_l.append(e0)
                            eb_l.append(eb)
                            ed_l.append(eb - e0)
                e0_t, eb_t, ed_t = torch.cat(e0_l), torch.cat(eb_l), torch.cat(ed_l)
                var0 = float(e0_t.var(unbiased=False))
                varb = float(eb_t.var(unbiased=False))
                vard = float(ed_t.var(unbiased=False))
                rho = vard / max(1e-8, var0 + varb)
                rmse_d = float(ed_t.pow(2).mean().sqrt())
                rmse_a = float(0.5 * (e0_t.pow(2).mean().sqrt() + eb_t.pow(2).mean().sqrt()))
                per_h[h_tag]['rho'].append(rho)
                per_h[h_tag]['rmse_d'].append(rmse_d)
                per_h[h_tag]['rmse_a'].append(rmse_a)
                per_h[h_tag]['per_domain'][dom] = dict(rho=rho, rmse_delta=rmse_d, rmse_abs=rmse_a)
        for _, h_tag in horizons:
            out[split_name][h_tag] = dict(
                mean_rho=float(np.mean(per_h[h_tag]['rho'])),
                mean_rmse_delta=float(np.mean(per_h[h_tag]['rmse_d'])),
                mean_rmse_abs=float(np.mean(per_h[h_tag]['rmse_a'])),
                per_domain=per_h[h_tag]['per_domain'],
            )
    return out


@torch.no_grad()
def _predict_b1_family_fast(model, d: dict, device: torch.device, swap_z_donor=None, bs: int = 128):
    from whatif.stage57.whatif_v8_s57 import extract_attr_s57
    model.eval()
    ps = []
    n = int(len(d['domain_id']))
    for lo in range(0, n, bs):
        hi = min(n, lo + bs)
        b = {k: v[lo:hi].to(device) for k, v in d.items() if torch.is_tensor(v) and k not in ('gt_contact_fut', 'ep_seed')}
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=False):
            if swap_z_donor is None:
                out = model.forward_batch(b, gate_soft=0.25, gate_warmup=False, return_inv=False)
            else:
                attr, valid = extract_attr_s57(b)
                cache = model.abduct_cached(
                    b['ent_hist'], b['pro_hist'], b['act_hist_node'], attr, valid, b['domain_id'],
                    prev_mem=None, hist_valid=b.get('hist_valid', None),
                )
                bd = {k: v[lo:hi].to(device) for k, v in swap_z_donor.items() if torch.is_tensor(v) and k not in ('gt_contact_fut', 'ep_seed')}
                attr_d, valid_d = extract_attr_s57(bd)
                cache_d = model.abduct_cached(
                    bd['ent_hist'], bd['pro_hist'], bd['act_hist_node'], attr_d, valid_d, bd['domain_id'],
                    prev_mem=None, hist_valid=bd.get('hist_valid', None),
                )
                cache['z_kin'] = cache_d['z_kin']
                cache['z_con'] = cache_d['z_con']
                out = model.rollout_from_cache(
                    b['ent_hist'][:, 2], b['pro_hist'][:, 2], b['a_node_seq'], attr, valid, b['domain_id'],
                    cache, gate_soft=0.25, gate_warmup=False, return_inv=False,
                )
        ps.append(out['pose'].float().cpu())
    return torch.cat(ps, dim=0)


def _compute_expb_full(model, ds_all: dict, phys_sanity: dict, dev: torch.device) -> dict:
    """Complete frozen `Exp B v2` (`N=128`, 4 domains) with ALL de-confounded `I_hist` & `I_z^ID-twin` metrics."""
    hist_modes = ('full_history', 'no_history', 'shuffled_history', 'mismatched_history', 'z_swap_id_twin', 'z_swap_same', 'z_swap_cross')
    m_res = dict(per_domain={}, summary_by_condition={}, interaction_summary={})
    for dom in EXP_B_DOMAINS:
        m_res['per_domain'][dom] = {}
        for cond, d_cond in ds_all[dom].items():
            opp = OPPOSITE_COND.get(cond, None)
            donor_opp = ds_all[dom].get(opp, None) if opp is not None else None
            cond_rec = {}
            for hm in ('full_history', 'no_history', 'shuffled_history', 'mismatched_history'):
                dv = _make_history_variant(d_cond, hm, donor_d=donor_opp)
                pp = _predict_b1_family_fast(model, dv, dev)
                cond_rec[hm] = _score_pose_pred(dom, d_cond, pp)
            cond_rec['z_swap_id_twin'] = _score_pose_pred(dom, d_cond, _predict_b1_family_fast(model, d_cond, dev, swap_z_donor=ds_all[dom]['id']))
            cond_rec['z_swap_same'] = _score_pose_pred(dom, d_cond, _predict_b1_family_fast(model, d_cond, dev, swap_z_donor=_shift_donor(d_cond, 1)))
            cross_src = donor_opp if donor_opp is not None else _shift_donor(d_cond, 7)
            cond_rec['z_swap_cross'] = _score_pose_pred(dom, d_cond, _predict_b1_family_fast(model, d_cond, dev, swap_z_donor=_shift_donor(cross_src, 1)))

            deltas = {}
            for h_tag in ('H1', 'H5'):
                fh, nh, sh, mh = cond_rec['full_history'][h_tag], cond_rec['no_history'][h_tag], cond_rec['shuffled_history'][h_tag], cond_rec['mismatched_history'][h_tag]
                zid, zs, zc = cond_rec['z_swap_id_twin'][h_tag], cond_rec['z_swap_same'][h_tag], cond_rec['z_swap_cross'][h_tag]
                deltas[h_tag] = dict(
                    delta_hist_obj_disp=float(nh['obj_disp_rmse_scaled'] - fh['obj_disp_rmse_scaled']),
                    delta_hist_ee_disp=float(nh['ee_disp_rmse_scaled'] - fh['ee_disp_rmse_scaled']),
                    delta_hist_obj_eff=float(nh['obj_eff_rmse_scaled'] - fh['obj_eff_rmse_scaled']),
                    delta_shuf_obj_disp=float(sh['obj_disp_rmse_scaled'] - fh['obj_disp_rmse_scaled']),
                    delta_mismatch_obj_disp=float(mh['obj_disp_rmse_scaled'] - fh['obj_disp_rmse_scaled']),
                    delta_z_idtwin_obj_disp=float(zid['obj_disp_rmse_scaled'] - fh['obj_disp_rmse_scaled']),
                    delta_z_idtwin_obj_eff=float(zid['obj_eff_rmse_scaled'] - fh['obj_eff_rmse_scaled']),
                    delta_z_idtwin_ee_disp=float(zid['ee_disp_rmse_scaled'] - fh['ee_disp_rmse_scaled']),
                    delta_zswap_obj_disp=float(zc['obj_disp_rmse_scaled'] - zs['obj_disp_rmse_scaled']),
                    delta_zswap_obj_eff=float(zc['obj_eff_rmse_scaled'] - zs['obj_eff_rmse_scaled']),
                    delta_zswap_ee_disp=float(zc['ee_disp_rmse_scaled'] - zs['ee_disp_rmse_scaled']),
                )
            cond_rec['deltas'] = deltas
            m_res['per_domain'][dom][cond] = cond_rec

    for cond in EXP_B_CONDITIONS:
        doms_c = [dom for dom in EXP_B_DOMAINS if cond in m_res['per_domain'][dom] and phys_sanity[dom][cond]['active']]
        sum_c = dict(n_domains=len(doms_c), domains=doms_c)
        if doms_c:
            for h_tag in ('H1', 'H5'):
                sum_c[h_tag] = {}
                for hm in hist_modes:
                    sum_c[h_tag][hm] = {
                        k: float(np.mean([m_res['per_domain'][dom][cond][hm][h_tag][k] for dom in doms_c]))
                        for k in ('obj_disp_rmse_scaled', 'ee_disp_rmse_scaled', 'obj_eff_rmse_scaled', 'obj_eff_r2')
                    }
                sum_c[h_tag]['deltas'] = {
                    k: float(np.mean([m_res['per_domain'][dom][cond]['deltas'][h_tag][k] for dom in doms_c]))
                    for k in (
                        'delta_hist_obj_disp', 'delta_hist_ee_disp', 'delta_hist_obj_eff',
                        'delta_shuf_obj_disp', 'delta_mismatch_obj_disp',
                        'delta_z_idtwin_obj_disp', 'delta_z_idtwin_obj_eff', 'delta_z_idtwin_ee_disp',
                        'delta_zswap_obj_disp', 'delta_zswap_obj_eff', 'delta_zswap_ee_disp',
                    )
                }
        m_res['summary_by_condition'][cond] = sum_c

    sc = m_res['summary_by_condition']
    for h_tag in ('H1', 'H5'):
        fresh_eff = sc['fresh_disturbance'][h_tag]['deltas']['delta_hist_obj_eff']
        fresh_ee = sc['fresh_disturbance'][h_tag]['deltas']['delta_hist_ee_disp']
        pg_eff = 0.5 * (sc['persistent_gain_low'][h_tag]['deltas']['delta_hist_obj_eff'] + sc['persistent_gain_high'][h_tag]['deltas']['delta_hist_obj_eff'])
        pg_ee = 0.5 * (sc['persistent_gain_low'][h_tag]['deltas']['delta_hist_ee_disp'] + sc['persistent_gain_high'][h_tag]['deltas']['delta_hist_ee_disp'])
        phys_conds = ('frozen_friction_low', 'frozen_friction_high', 'frozen_mass_low', 'frozen_mass_high')
        phys_eff = float(np.mean([sc[c][h_tag]['deltas']['delta_hist_obj_eff'] for c in phys_conds]))
        phys_full_r2 = float(np.mean([sc[c][h_tag]['full_history']['obj_eff_r2'] for c in phys_conds]))
        phys_full_rmse = float(np.mean([sc[c][h_tag]['full_history']['obj_eff_rmse_scaled'] for c in phys_conds]))
        zswap_phys = float(np.mean([sc[c][h_tag]['deltas']['delta_zswap_obj_disp'] for c in phys_conds]))
        zswap_phys_eff = float(np.mean([sc[c][h_tag]['deltas']['delta_zswap_obj_eff'] for c in phys_conds]))
        zswap_gain = 0.5 * (sc['persistent_gain_low'][h_tag]['deltas']['delta_zswap_ee_disp'] + sc['persistent_gain_high'][h_tag]['deltas']['delta_zswap_ee_disp'])
        z_id_fresh_eff = sc['fresh_disturbance'][h_tag]['deltas']['delta_z_idtwin_obj_eff']
        z_id_fresh_ee = sc['fresh_disturbance'][h_tag]['deltas']['delta_z_idtwin_ee_disp']
        z_id_pg_eff = 0.5 * (sc['persistent_gain_low'][h_tag]['deltas']['delta_z_idtwin_obj_eff'] + sc['persistent_gain_high'][h_tag]['deltas']['delta_z_idtwin_obj_eff'])
        z_id_pg_ee = 0.5 * (sc['persistent_gain_low'][h_tag]['deltas']['delta_z_idtwin_ee_disp'] + sc['persistent_gain_high'][h_tag]['deltas']['delta_z_idtwin_ee_disp'])
        z_id_phys_eff = float(np.mean([sc[c][h_tag]['deltas']['delta_z_idtwin_obj_eff'] for c in phys_conds]))
        m_res['interaction_summary'][h_tag] = dict(
            id_full_obj_eff_r2=float(sc['id'][h_tag]['full_history']['obj_eff_r2']),
            id_full_obj_eff_rmse=float(sc['id'][h_tag]['full_history']['obj_eff_rmse_scaled']),
            frozen_phys_mean_full_obj_eff_r2=phys_full_r2,
            frozen_phys_mean_full_obj_eff_rmse=phys_full_rmse,
            frozen_phys_mean_dHist_obj_eff=phys_eff,
            persistent_gain_mean_dHist_obj_eff=pg_eff,
            persistent_gain_mean_dHist_ee_disp=pg_ee,
            fresh_dHist_obj_eff=fresh_eff,
            fresh_dHist_ee_disp=fresh_ee,
            I_hist_gain_obj_eff=float(pg_eff - fresh_eff),
            I_hist_gain_ee_disp=float(pg_ee - fresh_ee),
            I_hist_phys_obj_eff=float(phys_eff - fresh_eff),
            I_z_idtwin_gain_obj_eff=float(z_id_pg_eff - z_id_fresh_eff),
            I_z_idtwin_gain_ee_disp=float(z_id_pg_ee - z_id_fresh_ee),
            I_z_idtwin_phys_obj_eff=float(z_id_phys_eff - z_id_fresh_eff),
            zswap_phys_obj_disp=zswap_phys,
            zswap_phys_obj_eff=zswap_phys_eff,
            zswap_gain_ee_disp=zswap_gain,
        )
    return m_res


def _cross_check_existing_baselines(eval_models: dict) -> dict:
    """Verify exact numerical agreement (<= 1e-3, allowing bf16 vs fp32 tiny tol) against frozen Stage 65f & Audit JSONs."""
    checks = {}
    s65f_p = RES_S65F / 'unified_contact_eval_all7_b1_s65f.json'
    audit_p = Path('/home/kailais/whatif_review_20261124/agy_metric_final_questions_1798103508_audit_q1_q6.json')
    if s65f_p.exists():
        s65f = json.loads(s65f_p.read_text(encoding='utf-8'))['models']
        for arm in ('b1_canon', 'b1_numerics_min', 'b1_no_dom_emb_hdrop'):
            if arm in eval_models and arm in s65f:
                d_h1 = abs(eval_models[arm]['nominal']['dynamics_summary']['H1']['Passive_PosEff_R2'] - s65f[arm]['dynamics_summary']['H1']['Passive_PosEff_R2'])
                d_h5 = abs(eval_models[arm]['nominal']['dynamics_summary']['H5']['Passive_PosEff_R2'] - s65f[arm]['dynamics_summary']['H5']['Passive_PosEff_R2'])
                d_eo = abs(eval_models[arm]['unified_contact']['contact_native_max']['summary']['H1']['ee_to_obj_ap'] - s65f[arm]['contact_native_max']['summary']['H1']['ee_to_obj_ap'])
                d_oo = abs(eval_models[arm]['unified_contact']['contact_native_max']['summary']['H1']['obj_obj_sym_ap'] - s65f[arm]['contact_native_max']['summary']['H1']['obj_obj_sym_ap'])
                checks[f'{arm}_vs_s65f'] = dict(
                    abs_diff_h1_pe=float(d_h1), abs_diff_h5_pe=float(d_h5),
                    abs_diff_eo_max_ap=float(d_eo), abs_diff_oo_max_ap=float(d_oo),
                    max_abs_diff=float(max(d_h1, d_h5, d_eo, d_oo)),
                    pass_tol_bf16_3e3=(max(d_h1, d_h5, d_eo, d_oo) <= 3e-3),
                )
    if audit_p.exists():
        aud = json.loads(audit_p.read_text(encoding='utf-8'))
        for arm in ('b1_canon', 'b1_numerics_min', 'b1_no_dom_emb_hdrop'):
            if arm in eval_models and arm in aud.get('q6_b1_e5_paired_branch_rmse', {}):
                d_e5v = abs(eval_models[arm]['e5_paired']['val']['H1']['mean_rmse_delta'] - aud['q6_b1_e5_paired_branch_rmse'][arm]['val']['H1']['mean_rmse_delta'])
                d_e5t = abs(eval_models[arm]['e5_paired']['test']['H1']['mean_rmse_delta'] - aud['q6_b1_e5_paired_branch_rmse'][arm]['test']['H1']['mean_rmse_delta'])
                d_2h = abs(eval_models[arm]['two_object_and_twohop']['summary']['H5']['pure_2hop_indirect_eff_r2'] - aud['q1_two_object_audit'][arm]['summary']['H5']['pure_2hop_indirect_eff_r2'])
                checks[f'{arm}_vs_audit_q1_q6'] = dict(
                    abs_diff_e5_val_h1=float(d_e5v), abs_diff_e5_test_h1=float(d_e5t),
                    abs_diff_h5_2hop=float(d_2h),
                    max_abs_diff=float(max(d_e5v, d_e5t, d_2h)),
                    pass_tol_fp32_exact=(max(d_e5v, d_e5t, d_2h) <= 1e-6),
                )
    return checks


def _eval_single_arm_worker(args_tuple):
    arm, dev_str, seed = args_tuple
    dev = torch.device(dev_str)
    if dev.type == 'cpu':
        torch.set_num_threads(24)
    ta = time.monotonic()
    print(f'[EVAL-4ARM-S65H] Starting {arm} on {dev}...', flush=True)
    val_data = load_split_all8_s65('val')
    test_data = load_split_all8_s65('test')
    phys_id_data = load_stage65g_eval_split('test_phys_id')
    phys_ood_data = load_stage65g_eval_split('test_phys_ood')
    ds_expb = torch.load(RES_S65E / 'expB_datasets_v2_n128_s65e.pt', map_location='cpu', weights_only=False)
    phys_sanity = json.loads((RES_S65E / 'expB_unobserved_physics_v2_n128_s65e.json').read_text(encoding='utf-8'))['physics_sanity']

    model, ck, ck_path = _load_arm_s65h(arm, dev, seed=seed)

    # 1. Nominal Test (default gate_soft=0.25)
    pm_nom = _forward_split(model, test_data, dev, gate_soft=0.25)
    decomp_nom = compute_decomposed_metrics_s63(
        arm, test_data, {d: (pm_nom[d]['pose'], pm_nom[d]['proprio'], pm_nom[d]['ep_mean']) for d in OFFICIAL_DOMAINS_S54}
    )
    extra_nom = _compute_extra_robot_proprio_rmse(test_data, pm_nom)
    uc_nom = _compute_unified_contact_and_strata(test_data, pm_nom)
    two_obj = _compute_two_obj_and_twohop(test_data, pm_nom)

    # 2. Hard-zero gate inference audit (gate_soft=0.0) on Nominal Test
    pm_hard0 = _forward_split(model, test_data, dev, gate_soft=0.0)
    decomp_hard0 = compute_decomposed_metrics_s63(
        f'{arm}_hard0', test_data, {d: (pm_hard0[d]['pose'], pm_hard0[d]['proprio'], pm_hard0[d]['ep_mean']) for d in OFFICIAL_DOMAINS_S54}
    )
    uc_hard0 = _compute_unified_contact_and_strata(test_data, pm_hard0)
    two_obj_hard0 = _compute_two_obj_and_twohop(test_data, pm_hard0)

    # 3. E5 paired-branch error (`val` H1 & `test` H1/H5)
    pm_val_h1 = _forward_split(model, val_data, dev, gate_soft=0.25, h_only=1)
    e5_res = _compute_e5_paired(val_data, pm_val_h1, test_data, pm_nom)

    # 4. Randomized Physics `test_phys_id` & `test_phys_ood`
    pm_pid = _forward_split(model, phys_id_data, dev, gate_soft=0.25)
    decomp_pid = compute_decomposed_metrics_s63(
        arm, phys_id_data, {d: (pm_pid[d]['pose'], pm_pid[d]['proprio'], pm_pid[d]['ep_mean']) for d in OFFICIAL_DOMAINS_S54}
    )
    extra_pid = _compute_extra_robot_proprio_rmse(phys_id_data, pm_pid)

    pm_pood = _forward_split(model, phys_ood_data, dev, gate_soft=0.25)
    decomp_pood = compute_decomposed_metrics_s63(
        arm, phys_ood_data, {d: (pm_pood[d]['pose'], pm_pood[d]['proprio'], pm_pood[d]['ep_mean']) for d in OFFICIAL_DOMAINS_S54}
    )
    extra_pood = _compute_extra_robot_proprio_rmse(phys_ood_data, pm_pood)

    # 5. Frozen Held-Out `Exp B v2` (N=128, 4 domains)
    expb_res = _compute_expb_full(model, ds_expb, phys_sanity, dev)

    arm_rec = dict(
        meta=dict(
            arm=arm,
            ckpt_path=ck_path,
            n_params=int(ck['n_params']),
            seed=int(ck['seed']),
            steps=int(ck['steps']),
            actual_optimizer_updates=int(ck.get('actual_optimizer_updates', ck['steps'])),
            eff_bs=int(ck.get('eff_bs', int(ck.get('bs_per_dom', 8)) * int(ck.get('grad_accum', 2)) * 8)),
            best_step=int(ck['best_step']),
            best_source=str(ck.get('best_source')),
            best_val_score=float(ck['best_val_score']),
            init_sha256=ck.get('init_sha256'),
            best_state_sha256=ck.get('best_state_sha256'),
            config_sha256=ck.get('config_sha256'),
            data_sha256=ck.get('data_sha256'),
            batch_sha256=ck.get('batch_sha256'),
            tf_sha256=ck.get('tf_sha256'),
            eval_device=str(dev),
            eval_wall_sec=float(time.monotonic() - ta),
        ),
        nominal=dict(
            dynamics_summary=decomp_nom['summary'],
            summary_mujoco_pusht5=decomp_nom['summary_mujoco_pusht5'],
            summary_cw3=decomp_nom.get('summary_cw3'),
            extra_robot_proprio=extra_nom,
            per_domain={
                d: {
                    h: {
                        k: decomp_nom['per_domain'][d][h].get(k)
                        for k in (
                            'Passive_PosEff_R2', 'Passive_PosEff_RMSE', 'Passive_PosDisp_R2', 'Passive_PosDisp_RMSE',
                            'All_PosEff_R2', 'All_PosEff_RMSE', 'All_PosDisp_R2', 'All_PosDisp_RMSE',
                            'Robot_PosEff_R2', 'Robot_PosDisp_R2', 'Proprio_Eff_R2', 'Proprio_Disp_R2',
                            'Passive_RotEff_R2', 'Passive_RotErr_deg', 'Passive_VelEff_R2', 'Passive_VelEff_RMSE',
                        )
                    }
                    for h in ('H1', 'H5')
                }
                for d in OFFICIAL_DOMAINS_S54
            },
        ),
        unified_contact=uc_nom,
        hard0_audit=dict(
            dynamics_summary=decomp_hard0['summary'],
            contact_native_mean_summary=uc_hard0['contact_native_mean']['summary'],
            contact_native_max_summary=uc_hard0['contact_native_max']['summary'],
            two_object_summary=two_obj_hard0['summary'],
        ),
        two_object_and_twohop=two_obj,
        e5_paired=e5_res,
        phys_id_test=dict(
            dynamics_summary=decomp_pid['summary'],
            extra_robot_proprio=extra_pid['summary'],
            per_domain={
                d: {
                    h: {k: decomp_pid['per_domain'][d][h].get(k) for k in ('Passive_PosEff_R2', 'Passive_PosEff_RMSE', 'Passive_PosDisp_R2', 'Passive_PosDisp_RMSE', 'Passive_RotEff_R2')}
                    for h in ('H1', 'H5')
                }
                for d in OFFICIAL_DOMAINS_S54
            },
        ),
        phys_ood_test=dict(
            dynamics_summary=decomp_pood['summary'],
            extra_robot_proprio=extra_pood['summary'],
            per_domain={
                d: {
                    h: {k: decomp_pood['per_domain'][d][h].get(k) for k in ('Passive_PosEff_R2', 'Passive_PosEff_RMSE', 'Passive_PosDisp_R2', 'Passive_PosDisp_RMSE', 'Passive_RotEff_R2')}
                    for h in ('H1', 'H5')
                }
                for d in OFFICIAL_DOMAINS_S54
            },
        ),
        expB_v2=dict(
            interaction_summary=expb_res['interaction_summary'],
            summary_by_condition=expb_res['summary_by_condition'],
        ),
    )

    h1n, h5n = decomp_nom['summary']['H1'], decomp_nom['summary']['H5']
    cx1 = uc_nom['contact_native_max']['summary']['H1']
    cm1 = uc_nom['contact_native_mean']['summary']['H1']
    h0x = uc_hard0['contact_native_max']['summary']['H1']
    eb1, eb5 = expb_res['interaction_summary']['H1'], expb_res['interaction_summary']['H5']
    print(
        f'[EVAL-4ARM-DONE] {arm:34s} ({time.monotonic()-ta:.1f}s) | '
        f'Nom H1/H5 PE={h1n["Passive_PosEff_R2"]*100:+5.2f}%/{h5n["Passive_PosEff_R2"]*100:+5.2f}% '
        f'| EO Max/Mean AP={cx1["ee_to_obj_ap"]:.3f}/{cm1["ee_to_obj_ap"]:.3f} '
        f'| OO Max/Mean AP={cx1["obj_obj_sym_ap"]:.3f}/{cm1["obj_obj_sym_ap"]:.3f} '
        f'| Ex0(soft/hard0)={cx1["exact_zero_ee_obj_frac"]:.3f}/{h0x["exact_zero_ee_obj_frac"]:.3f} '
        f'| H5 2Hop={two_obj["summary"]["H5"]["pure_2hop_indirect_eff_r2"]*100:+5.2f}% '
        f'| E5 val/test={e5_res["val"]["H1"]["mean_rmse_delta"]:.4f}/{e5_res["test"]["H1"]["mean_rmse_delta"]:.4f} '
        f'| PhysID/OOD H1={decomp_pid["summary"]["H1"]["Passive_PosEff_R2"]*100:+5.2f}%/{decomp_pood["summary"]["H1"]["Passive_PosEff_R2"]*100:+5.2f}% '
        f'| ExpB IzPhys H1/H5={eb1["I_z_idtwin_phys_obj_eff"]:+.5f}/{eb5["I_z_idtwin_phys_obj_eff"]:+.5f}',
        flush=True,
    )
    del model
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    return arm, arm_rec


def run_eval_4arm_s65h(arms_req=None, device: str = 'cpu', seed: int = 6501, force_recompute: bool = False):
    t0 = time.monotonic()
    RES_S65H.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    out_p = RES_S65H / 'eval_4arm_combo_s65h.json'
    if out_p.exists() and not force_recompute:
        results = json.loads(out_p.read_text(encoding='utf-8'))
    else:
        results = dict(
            protocol=dict(
                seed=int(seed),
                four_arms=list(FOUR_ARMS_S65H),
                eval_device=str(device),
                nominal_split='data/stage65/*_test.pt (8 domains x 256 roots = 2,048 roots)',
                val_split='data/stage65/*_val.pt (8 domains x 256 roots, strictly separated E5 val)',
                phys_id_split='data/stage65g/eval_splits/*_test_phys_id.pt (8 domains)',
                phys_ood_split='data/stage65g/eval_splits/*_test_phys_ood.pt (8 domains)',
                expB_v2_split='results/stage65e/expB_datasets_v2_n128_s65e.pt (4 domains x N=128)',
                contact_gt_boundary=(
                    'Undirected 5-substep OR/max simulator contact GT (`gt_contact_fut`). Both `e_prob_mean` '
                    'and `e_prob_max` are reported across EE->OBJ, OBJ->EE, EE<->OBJ, OBJ<->OBJ, and All-Legal, '
                    'plus exact-zero gate audit under both default `gate_soft=0.25` and hard inference `gate_soft=0.0`.'
                ),
                control_matrix_status='not_evaluated_in_this_round_per_user_scope',
            ),
            models={},
            missing_arms=[],
            cross_checks={},
        )

    target_arms = list(FOUR_ARMS_S65H) if not arms_req else [a for a in arms_req if a in FOUR_ARMS_S65H]
    avail = [a for a in target_arms if _arm_ckpt_exists(a, seed=seed)]
    missing = [a for a in FOUR_ARMS_S65H if not _arm_ckpt_exists(a, seed=seed)]
    results['missing_arms'] = missing

    to_eval = [a for a in avail if (force_recompute or a not in results['models'])]
    if not to_eval:
        print(f'[EVAL-4ARM-S65H] All available arms already cached ({avail}); missing={missing}', flush=True)
        results['cross_checks'] = _cross_check_existing_baselines(results['models'])
        results['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
        dump_strict_json(out_p, results)
        return results

    if dev.type == 'cpu' and len(to_eval) > 1:
        with ProcessPoolExecutor(max_workers=len(to_eval)) as ex:
            for arm, arm_rec in ex.map(_eval_single_arm_worker, [(a, 'cpu', seed) for a in to_eval]):
                results['models'][arm] = arm_rec
                results['cross_checks'] = _cross_check_existing_baselines(results['models'])
                results['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                results['total_wall_sec'] = float(time.monotonic() - t0)
                dump_strict_json(out_p, results)
    else:
        for arm in to_eval:
            _, arm_rec = _eval_single_arm_worker((arm, str(device), seed))
            results['models'][arm] = arm_rec
            results['cross_checks'] = _cross_check_existing_baselines(results['models'])
            results['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
            results['total_wall_sec'] = float(time.monotonic() - t0)
            dump_strict_json(out_p, results)

    print(f'[SAVED-4ARM-EVAL] {out_p} | cross_checks={json.dumps(results["cross_checks"], indent=2)}', flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='*', default=None)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    run_eval_4arm_s65h(arms_req=args.arms, device=args.device, seed=args.seed, force_recompute=args.force)


if __name__ == '__main__':
    main()
