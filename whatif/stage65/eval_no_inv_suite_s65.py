"""Stage 65c Read-Only Physical-Law Diagnostics, Raw Margin Extraction & Structural Audits for `ab_v92_no_inv`.

Runs the exact Stage 65 read-only physical-law audit (`eval_physical_laws_s65.py` protocol) and post-training
structural causality / symmetry audits (`run_audit_s65` protocol) on the ALREADY-TRAINED Stage 65 checkpoint
`wm_s65_ab_v92_no_inv.pt` (4-term objective without L_inv) without modifying any weights or architecture.

Outputs (strict RFC-8259 JSON + raw margin NPZ for publication histograms):
  - `results/stage65/physical_laws_diag_s65_no_inv.json`
  - `results/stage65/physical_laws_margins_s65_no_inv.npz`
  - `results/stage65/trained_weight_audit_s65_no_inv.json`
"""
import argparse
import copy
import json
import math

import numpy as np
import torch

from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage59.official_envs_s59 import GOAL_TOL_PHYS_S59
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.train_and_eval_s63 import (
    _binary_ap,
    _binary_auroc,
    compute_decomposed_metrics_s63,
)
from whatif.stage65.collect_official_s65 import RES_S65
from whatif.stage65.eval_physical_laws_s65 import _forward_with_mask_override, _safe_mean
from whatif.stage65.train_and_eval_s65 import (
    BASELINE_NAMES_S65,
    _se2_rotate_entities,
    load_model_s65,
    load_split_all8_s65,
    predict_whatif_v92_split,
)
from whatif.stage65.whatif_v92_s65 import VARIANTS_S65


@torch.no_grad()
def run_physical_laws_no_inv(model_key: str = 'ab_v92_no_inv', device: str = 'cuda:0', bs: int = 64):
    dev = torch.device(device)
    test_data = load_split_all8_s65('test')
    model, _, ck = load_model_s65(model_key, dev)
    model.eval()

    per_domain = {}
    act_fwd_all, act_rev_all, act_dom_all = [], [], []
    act_fwd_peak_all, act_rev_peak_all = [], []
    sup_fwd_all, sup_rev_all = [], []
    cw_oo_01_all, cw_oo_10_all = [], []
    ogb_oo_coplanar_01, ogb_oo_coplanar_10 = [], []
    ogb_oo_all_01, ogb_oo_all_10 = [], []

    for di, dom in enumerate(OFFICIAL_DOMAINS_S54):
        d = test_data[dom]
        n = int(len(d['domain_id']))
        role = d['role'][0]
        is_obj = (role[:, 0] > 0.5)
        is_ee = (role[:, 1] > 0.5)
        is_st = (role[:, 2] > 0.5)
        is_pro = (role[:, 3] > 0.5)
        is_mov = is_obj | is_ee
        n_obj = int(is_obj.sum().item())
        n_ee = int(is_ee.sum().item())
        n_st = int(is_st.sum().item())
        has_pro = bool(is_pro[6].item())

        spec = GOAL_TOL_PHYS_S59[dom]
        phys_mul = float(spec['scale_to_phys']) * (100.0 if spec['unit'] == 'm' else 1.0)
        phys_unit = 'cm' if spec['unit'] == 'm' else str(spec['unit'])

        cuts = ['none', 'cut_ee_to_obj', 'cut_obj_to_ee', 'cut_static_to_obj']
        if n_obj >= 2:
            cuts.append('cut_obj_to_obj')
        pose_by_cut = {c: [] for c in cuts}
        ep_norm_list, ep_max_list, prior_list = [], [], []

        for lo in range(0, n, bs):
            hi = min(n, lo + bs)
            b = {k: v[lo:hi].to(dev) for k, v in d.items() if k != 'gt_contact_fut'}
            for cm in cuts:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    out = _forward_with_mask_override(model, b, cut_mode=cm, gate_soft=0.25)
                pose_by_cut[cm].append(out['pose'].float().cpu())
                if cm == 'none':
                    ep_norm_list.append(out['e_prob'].float().cpu())
                    ep_max_list.append(out['e_prob_max'].float().cpu())
                    prior_list.append(out['prior_g'].float().cpu())

        poses = {c: torch.cat(pose_by_cut[c], dim=0) for c in cuts}
        ep = torch.cat(ep_norm_list, dim=0)
        ep_max = torch.cat(ep_max_list, dim=0)
        prior_g = torch.cat(prior_list, dim=0)

        vs = (d['valid_step_fut'] > 0.5)
        gt_c = (d['gt_contact_fut'] > 0.5)
        ent_fut = d['ent_fut'].float()
        x0 = d['ent_hist'][:, 2].float()

        # 1. Edge existence & action-conditioned rewiring (EE -> OBJ)
        ep_eo = ep[:, :, :, is_obj][:, :, :, :, is_ee]
        ep_oe = ep[:, :, :, is_ee][:, :, :, :, is_obj].transpose(-1, -2)
        gc_eo = gt_c[:, :, :, is_obj][:, :, :, :, is_ee]

        v_h1 = vs[:, :, 0]
        v_h5 = vs[:, :, 4]
        h1_auroc = _binary_auroc(ep_eo[:, :, 0][v_h1].reshape(-1).numpy(), gc_eo[:, :, 0][v_h1].reshape(-1).float().numpy())
        h1_ap = _binary_ap(ep_eo[:, :, 0][v_h1].reshape(-1).numpy(), gc_eo[:, :, 0][v_h1].reshape(-1).float().numpy())
        h5_auroc = _binary_auroc(ep_eo[:, :, 4][v_h5].reshape(-1).numpy(), gc_eo[:, :, 4][v_h5].reshape(-1).float().numpy())
        h5_ap = _binary_ap(ep_eo[:, :, 4][v_h5].reshape(-1).numpy(), gc_eo[:, :, 4][v_h5].reshape(-1).float().numpy())

        # New / lost contact transitions across h=1..4
        v_tr = vs[:, :, :-1] & vs[:, :, 1:]
        gc_prev = gc_eo[:, :, :-1][v_tr]
        gc_curr = gc_eo[:, :, 1:][v_tr]
        ep_prev_tr = ep_eo[:, :, :-1][v_tr]
        ep_curr_tr = ep_eo[:, :, 1:][v_tr]
        abs_dep_tr = (ep_curr_tr - ep_prev_tr).abs()

        m_prev0 = ~gc_prev
        m_prev1 = gc_prev
        n_new_pos = int((m_prev0 & gc_curr).sum().item())
        n_lost_pos = int((m_prev1 & (~gc_curr)).sum().item())
        new_contact_auroc = _binary_auroc(ep_curr_tr[m_prev0].reshape(-1).numpy(), gc_curr[m_prev0].reshape(-1).float().numpy()) if n_new_pos > 0 else float('nan')
        new_contact_ap = _binary_ap(ep_curr_tr[m_prev0].reshape(-1).numpy(), gc_curr[m_prev0].reshape(-1).float().numpy()) if n_new_pos > 0 else float('nan')
        lost_contact_auroc = _binary_auroc((1.0 - ep_curr_tr[m_prev1]).reshape(-1).numpy(), (~gc_curr[m_prev1]).reshape(-1).float().numpy()) if n_lost_pos > 0 else float('nan')
        lost_contact_ap = _binary_ap((1.0 - ep_curr_tr[m_prev1]).reshape(-1).numpy(), (~gc_curr[m_prev1]).reshape(-1).float().numpy()) if n_lost_pos > 0 else float('nan')

        m_sw_make = (~gc_prev) & gc_curr
        m_sw_break = gc_prev & (~gc_curr)
        m_sw_any = m_sw_make | m_sw_break
        m_steady_0 = (~gc_prev) & (~gc_curr)
        m_steady_1 = gc_prev & gc_curr
        switch_sig = dict(
            n_make=int(m_sw_make.sum().item()),
            n_break=int(m_sw_break.sum().item()),
            n_steady_0=int(m_steady_0.sum().item()),
            n_steady_1=int(m_steady_1.sum().item()),
            mean_abs_dep_make=float(abs_dep_tr[m_sw_make].mean().item()) if m_sw_make.any() else None,
            mean_abs_dep_break=float(abs_dep_tr[m_sw_break].mean().item()) if m_sw_break.any() else None,
            mean_abs_dep_switch=float(abs_dep_tr[m_sw_any].mean().item()) if m_sw_any.any() else None,
            mean_abs_dep_steady_0=float(abs_dep_tr[m_steady_0].mean().item()) if m_steady_0.any() else None,
            mean_abs_dep_steady_1=float(abs_dep_tr[m_steady_1].mean().item()) if m_steady_1.any() else None,
        )

        # Sibling branch rewiring accuracy
        rewire = {}
        for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
            diff_ok, diff_gaps, n_elig = [], [], 0
            for ba, bb in ((0, 1), (0, 2), (1, 2)):
                vp = vs[:, ba, h_idx] & vs[:, bb, h_idx]
                ga = gc_eo[:, ba, h_idx][vp]
                gb = gc_eo[:, bb, h_idx][vp]
                ea = ep_eo[:, ba, h_idx][vp]
                eb = ep_eo[:, bb, h_idx][vp]
                m_a1_b0 = ga & (~gb)
                m_a0_b1 = (~ga) & gb
                if m_a1_b0.any():
                    gap = (ea[m_a1_b0] - eb[m_a1_b0]).numpy()
                    diff_ok.append((gap > 0).astype(np.float64))
                    diff_gaps.append(gap)
                    n_elig += int(m_a1_b0.sum().item())
                if m_a0_b1.any():
                    gap = (eb[m_a0_b1] - ea[m_a0_b1]).numpy()
                    diff_ok.append((gap > 0).astype(np.float64))
                    diff_gaps.append(gap)
                    n_elig += int(m_a0_b1.sum().item())
            if n_elig > 0:
                all_ok = np.concatenate(diff_ok)
                all_g = np.concatenate(diff_gaps)
                rewire[h_tag] = dict(
                    n_eligible_pairs=n_elig,
                    branch_contact_order_acc=float(all_ok.mean()),
                    mean_contact_minus_noncontact_gate=float(all_g.mean()),
                )
            else:
                rewire[h_tag] = dict(n_eligible_pairs=0, branch_contact_order_acc=None, mean_contact_minus_noncontact_gate=None)

        # 2. Emergent actuation asymmetry (EE -> OBJ vs OBJ -> EE)
        act_asym = {}
        for scope, sl_h in (('H1', slice(0, 1)), ('H1_H5', slice(0, 5))):
            v_sc = vs[:, :, sl_h]
            f_eo = ep_eo[:, :, sl_h][v_sc]
            f_oe = ep_oe[:, :, sl_h][v_sc]
            g_sc = gc_eo[:, :, sl_h][v_sc]
            if g_sc.any():
                ef = f_eo[g_sc]
                er = f_oe[g_sc]
                asym_idx = ((ef - er).abs() / torch.maximum(ef, er).clamp_min(1e-6))
                act_asym[scope] = dict(
                    n_contact_pairs=int(g_sc.sum().item()),
                    mean_ee_to_obj=float(ef.mean().item()),
                    mean_obj_to_ee=float(er.mean().item()),
                    mean_margin=float((ef - er).mean().item()),
                    median_margin=float((ef - er).median().item()),
                    actor_orientation_acc=float((ef > er).float().mean().item()),
                    mean_asymmetry_idx=float(asym_idx.mean().item()),
                )
                if scope == 'H1_H5':
                    act_fwd_all.append(ef.numpy())
                    act_rev_all.append(er.numpy())
                    act_dom_all.append(np.full(len(ef), di, dtype=np.int32))
            else:
                act_asym[scope] = dict(n_contact_pairs=0)

        # Peak over H1..H5 for contacting (root, branch, obj, ee) pairs
        g_any = (gc_eo & vs[:, :, :, None, None]).any(dim=2)
        if g_any.any():
            pf_pk = (ep_eo * vs[:, :, :, None, None]).amax(dim=2)[g_any]
            pr_pk = (ep_oe * vs[:, :, :, None, None]).amax(dim=2)[g_any]
            act_fwd_peak_all.append(pf_pk.numpy())
            act_rev_peak_all.append(pr_pk.numpy())

        # 3. One-way directional edge-cut selectivity
        oneway_cut = {}
        for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
            vh = vs[:, :, h_idx]
            p_base = poses['none'][:, :, h_idx][vh]

            def _shift(cm, node_mask):
                p_c = poses[cm][:, :, h_idx][vh]
                diff = (p_base[:, node_mask, :3] - p_c[:, node_mask, :3])
                rms_m = float(diff.pow(2).mean().sqrt().item())
                return rms_m, rms_m * phys_mul

            obj_fwd, obj_fwd_p = _shift('cut_ee_to_obj', is_obj)
            ee_fwd, ee_fwd_p = _shift('cut_ee_to_obj', is_ee)
            mov_fwd, mov_fwd_p = _shift('cut_ee_to_obj', is_mov)

            obj_rev, obj_rev_p = _shift('cut_obj_to_ee', is_obj)
            ee_rev, ee_rev_p = _shift('cut_obj_to_ee', is_ee)
            mov_rev, mov_rev_p = _shift('cut_obj_to_ee', is_mov)

            obj_st, obj_st_p = _shift('cut_static_to_obj', is_obj)
            rec = dict(
                phys_unit=phys_unit,
                cut_ee_to_obj_obj_rms=obj_fwd, cut_ee_to_obj_obj_rms_phys=obj_fwd_p,
                cut_ee_to_obj_ee_rms=ee_fwd, cut_ee_to_obj_mov_rms=mov_fwd, cut_ee_to_obj_mov_rms_phys=mov_fwd_p,
                cut_obj_to_ee_obj_rms=obj_rev, cut_obj_to_ee_obj_rms_phys=obj_rev_p,
                cut_obj_to_ee_ee_rms=ee_rev, cut_obj_to_ee_mov_rms=mov_rev, cut_obj_to_ee_mov_rms_phys=mov_rev_p,
                selectivity_mov_fwd_over_rev=float(mov_fwd / max(mov_rev, 1e-8)),
                selectivity_obj_fwd_over_rev=float(obj_fwd / max(obj_rev, 1e-8)),
                cut_static_to_obj_obj_rms=obj_st, cut_static_to_obj_obj_rms_phys=obj_st_p,
            )
            if n_obj >= 2:
                obj_oo, obj_oo_p = _shift('cut_obj_to_obj', is_obj)
                rec['cut_obj_to_obj_obj_rms'] = obj_oo
                rec['cut_obj_to_obj_obj_rms_phys'] = obj_oo_p
            oneway_cut[h_tag] = rec

        # 4. Multi-object reciprocity & vertical support
        multi_obj = {}
        if n_obj >= 2:
            ep_oo = ep[:, :, :, is_obj][:, :, :, :, is_obj]
            gc_oo = gt_c[:, :, :, is_obj][:, :, :, :, is_obj]
            pos_o = ent_fut[:, :, :, is_obj, :3]
            dist_o_cm = (pos_o[:, :, :, 0] - pos_o[:, :, :, 1]).norm(dim=-1) * phys_mul
            dz_o_cm = (pos_o[:, :, :, 0, 2] - pos_o[:, :, :, 1, 2]) * phys_mul
            dxy_o_cm = (pos_o[:, :, :, 0, :2] - pos_o[:, :, :, 1, :2]).norm(dim=-1) * phys_mul

            e_01 = ep_oo[:, :, :, 1, 0]  # 0 -> 1
            e_10 = ep_oo[:, :, :, 0, 1]  # 1 -> 0
            m_close = vs & (dist_o_cm < 12.0)
            m_gt_oo = vs & (gc_oo[:, :, :, 1, 0] | gc_oo[:, :, :, 0, 1])
            m_use = m_gt_oo if int(m_gt_oo.sum().item()) >= 10 else m_close
            if m_use.any():
                a01 = e_01[m_use]
                a10 = e_10[m_use]
                asym_oo = ((a01 - a10).abs() / torch.maximum(a01, a10).clamp_min(1e-6))
                multi_obj['pair_interaction'] = dict(
                    selector=('gt_sim_obj_obj' if int(m_gt_oo.sum().item()) >= 10 else 'prox_lt_12cm'),
                    n_gt_sim_pairs=int(m_gt_oo.sum().item()),
                    n_close_lt_12cm=int(m_close.sum().item()),
                    mean_gate=float(0.5 * (a01.mean() + a10.mean()).item()),
                    mean_0_to_1=float(a01.mean().item()),
                    mean_1_to_0=float(a10.mean().item()),
                    mean_asymmetry_idx=float(asym_oo.mean().item()),
                    mean_abs_diff=float((a01 - a10).abs().mean().item()),
                    median_signed_diff=float((a01 - a10).median().item()),
                )
                if dom == 'cw_stacking2':
                    cw_oo_01_all.append(a01.numpy())
                    cw_oo_10_all.append(a10.numpy())
                elif dom == 'ogbench_double':
                    ogb_oo_all_01.append(a01.numpy())
                    ogb_oo_all_10.append(a10.numpy())
                    m_cop = m_use & (dz_o_cm.abs() <= 3.0)
                    if m_cop.any():
                        ogb_oo_coplanar_01.append(e_01[m_cop].numpy())
                        ogb_oo_coplanar_10.append(e_10[m_cop].numpy())
                        multi_obj['coplanar_interaction'] = dict(
                            n_pairs=int(m_cop.sum().item()),
                            mean_gate=float(0.5 * (e_01[m_cop].mean() + e_10[m_cop].mean()).item()),
                            mean_asymmetry_idx=float(((e_01[m_cop] - e_10[m_cop]).abs() / torch.maximum(e_01[m_cop], e_10[m_cop]).clamp_min(1e-6)).mean().item()),
                        )

            m_stack = vs & (dz_o_cm.abs() > 3.0) & (dxy_o_cm < 8.0)
            if m_stack.any():
                obj0_above = (dz_o_cm[m_stack] > 0)
                e_low_to_up = torch.where(obj0_above, e_10[m_stack], e_01[m_stack])
                e_up_to_low = torch.where(obj0_above, e_01[m_stack], e_10[m_stack])
                sup_fwd_all.append(e_low_to_up.numpy())
                sup_rev_all.append(e_up_to_low.numpy())
                multi_obj['vertical_stack'] = dict(
                    n_stacked_steps=int(m_stack.sum().item()),
                    mean_lower_to_upper=float(e_low_to_up.mean().item()),
                    mean_upper_to_lower=float(e_up_to_low.mean().item()),
                    median_margin=float((e_low_to_up - e_up_to_low).median().item()),
                    lower_to_upper_orientation_acc=float((e_low_to_up > e_up_to_low).float().mean().item()),
                )
            else:
                multi_obj['vertical_stack'] = dict(n_stacked_steps=0)

        static_gates = {}
        if n_st > 0:
            ep_so = ep[:, :, 0][v_h1][:, is_obj][:, :, is_st]
            ep_se = ep[:, :, 0][v_h1][:, is_ee][:, :, is_st]
            static_gates = dict(
                n_static_nodes=n_st,
                h1_mean_static_to_obj=float(ep_so.mean().item()),
                h1_mean_static_to_ee=float(ep_se.mean().item()),
            )
        kin_gates = {}
        if has_pro:
            ep_pe = ep[:, :, 0][v_h1][:, is_ee, 6]
            ep_ep = ep[:, :, 0][v_h1][:, 6, is_ee]
            ep_po = ep[:, :, 0][v_h1][:, is_obj, 6]
            kin_gates = dict(
                h1_mean_pro_to_ee=float(ep_pe.mean().item()),
                h1_mean_ee_to_pro=float(ep_ep.mean().item()),
                h1_max_pro_to_obj=float(ep_po.abs().max().item()),
            )

        # 5. Sibling correlation
        sibling_corr = {}
        for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
            v01 = vs[:, 0, h_idx] & vs[:, 1, h_idx]
            gt_d0 = (ent_fut[v01, 0, h_idx][:, is_obj, :3] - x0[v01][:, is_obj, :3]).reshape(-1).numpy()
            gt_d1 = (ent_fut[v01, 1, h_idx][:, is_obj, :3] - x0[v01][:, is_obj, :3]).reshape(-1).numpy()
            pr_d0 = (poses['none'][v01, 0, h_idx][:, is_obj, :3] - x0[v01][:, is_obj, :3]).reshape(-1).numpy()
            pr_d1 = (poses['none'][v01, 1, h_idx][:, is_obj, :3] - x0[v01][:, is_obj, :3]).reshape(-1).numpy()
            rho_gt = float(np.corrcoef(gt_d0, gt_d1)[0, 1]) if gt_d0.std() > 1e-8 and gt_d1.std() > 1e-8 else float('nan')
            rho_pr = float(np.corrcoef(pr_d0, pr_d1)[0, 1]) if pr_d0.std() > 1e-8 and pr_d1.std() > 1e-8 else float('nan')
            sibling_corr[h_tag] = dict(
                gt_passive_disp_corr=rho_gt,
                pred_passive_disp_corr=rho_pr,
                variance_reduction_factor_1_minus_rho=(1.0 - rho_gt) if math.isfinite(rho_gt) else None,
            )

        per_domain[dom] = dict(
            phys_unit=phys_unit,
            n_obj=n_obj, n_ee=n_ee, n_st=n_st, has_pro=has_pro,
            edge_existence=dict(
                h1_contact_auroc=h1_auroc, h1_contact_ap=h1_ap,
                h5_contact_auroc=h5_auroc, h5_contact_ap=h5_ap,
                n_new_contact_pos=n_new_pos, new_contact_auroc=new_contact_auroc, new_contact_ap=new_contact_ap,
                n_lost_contact_pos=n_lost_pos, lost_contact_auroc=lost_contact_auroc, lost_contact_ap=lost_contact_ap,
                branch_rewire=rewire,
            ),
            actuation_asymmetry=act_asym,
            oneway_edge_cut=oneway_cut,
            multi_object=multi_obj,
            static_gates=static_gates,
            kinematic_gates=kin_gates,
            switch_msg_signature=switch_sig,
            sibling_correlation=sibling_corr,
        )
        print(
            f'[PHYS-NOINV] {dom:15s} | H1 AUROC={h1_auroc:.3f} AP={h1_ap:.3f} | '
            f'H5 AUROC={h5_auroc:.3f} AP={h5_ap:.3f} | '
            f'RewireH1={rewire["H1"]["branch_contact_order_acc"]:.3f} | '
            f'ActOrient={act_asym["H1_H5"]["actor_orientation_acc"]:.3f} '
            f'(EE->O={act_asym["H1_H5"]["mean_ee_to_obj"]:.3f} vs O->EE={act_asym["H1_H5"]["mean_obj_to_ee"]:.3f}) | '
            f'CutH1={oneway_cut["H1"]["selectivity_mov_fwd_over_rev"]:.1f}x',
            flush=True,
        )

    act_f_cat = np.concatenate(act_fwd_all)
    act_r_cat = np.concatenate(act_rev_all)
    sup_f_cat = np.concatenate(sup_fwd_all) if sup_fwd_all else np.array([], dtype=np.float32)
    sup_r_cat = np.concatenate(sup_rev_all) if sup_rev_all else np.array([], dtype=np.float32)
    cw_01_cat = np.concatenate(cw_oo_01_all) if cw_oo_01_all else np.array([], dtype=np.float32)
    cw_10_cat = np.concatenate(cw_oo_10_all) if cw_oo_10_all else np.array([], dtype=np.float32)
    ogb_cop_01 = np.concatenate(ogb_oo_coplanar_01) if ogb_oo_coplanar_01 else np.array([], dtype=np.float32)
    ogb_cop_10 = np.concatenate(ogb_oo_coplanar_10) if ogb_oo_coplanar_10 else np.array([], dtype=np.float32)
    ogb_all_01 = np.concatenate(ogb_oo_all_01) if ogb_oo_all_01 else np.array([], dtype=np.float32)
    ogb_all_10 = np.concatenate(ogb_oo_all_10) if ogb_oo_all_10 else np.array([], dtype=np.float32)

    np.savez(
        RES_S65 / 'physical_laws_margins_s65_no_inv.npz',
        act_fwd=act_f_cat, act_rev=act_r_cat, act_dom=np.concatenate(act_dom_all),
        act_fwd_peak=np.concatenate(act_fwd_peak_all), act_rev_peak=np.concatenate(act_rev_peak_all),
        sup_fwd=sup_f_cat, sup_rev=sup_r_cat,
        cw_oo_01=cw_01_cat, cw_oo_10=cw_10_cat,
        ogb_oo_coplanar_01=ogb_cop_01, ogb_oo_coplanar_10=ogb_cop_10,
        ogb_oo_all_01=ogb_all_01, ogb_oo_all_10=ogb_all_10,
    )

    summary = dict(
        checkpoint=f'wm_s65_{model_key}.pt',
        model_key=model_key,
        n_test_roots_total=int(sum(len(test_data[d]['domain_id']) for d in OFFICIAL_DOMAINS_S54)),
        note_gamma_asymmetry=(
            'Impulse reaction factor in Pillar 2 is gamma_obj=1.0 on OBJ vs gamma_ee=0.15 on EE (ratio 6.67x); '
            'edge_gate itself receives zero direction labels and zero asymmetry penalty (lambda_asym=0).'
        ),
        note_contact_vs_causal=(
            'Simulator contact matrices (gt_contact_fut) are symmetric/undirected and evaluate contact-edge existence '
            'only; directed causal asymmetry is probed independently via EE->OBJ vs OBJ->EE gate margins, one-way '
            'edge-cut interventions, vertical lower->upper support, and action-differential sibling rewiring.'
        ),
        edge_existence=dict(
            h1_contact_auroc=_safe_mean([per_domain[d]['edge_existence']['h1_contact_auroc'] for d in OFFICIAL_DOMAINS_S54]),
            h1_contact_ap=_safe_mean([per_domain[d]['edge_existence']['h1_contact_ap'] for d in OFFICIAL_DOMAINS_S54]),
            h5_contact_auroc=_safe_mean([per_domain[d]['edge_existence']['h5_contact_auroc'] for d in OFFICIAL_DOMAINS_S54]),
            h5_contact_ap=_safe_mean([per_domain[d]['edge_existence']['h5_contact_ap'] for d in OFFICIAL_DOMAINS_S54]),
            new_contact_auroc=_safe_mean([per_domain[d]['edge_existence']['new_contact_auroc'] for d in OFFICIAL_DOMAINS_S54]),
            new_contact_ap=_safe_mean([per_domain[d]['edge_existence']['new_contact_ap'] for d in OFFICIAL_DOMAINS_S54]),
            lost_contact_auroc=_safe_mean([per_domain[d]['edge_existence']['lost_contact_auroc'] for d in OFFICIAL_DOMAINS_S54]),
            lost_contact_ap=_safe_mean([per_domain[d]['edge_existence']['lost_contact_ap'] for d in OFFICIAL_DOMAINS_S54]),
            branch_rewire_acc_h1=_safe_mean([per_domain[d]['edge_existence']['branch_rewire']['H1']['branch_contact_order_acc'] for d in OFFICIAL_DOMAINS_S54]),
            branch_rewire_acc_h5=_safe_mean([per_domain[d]['edge_existence']['branch_rewire']['H5']['branch_contact_order_acc'] for d in OFFICIAL_DOMAINS_S54]),
            total_branch_rewire_pairs_h1=int(sum(per_domain[d]['edge_existence']['branch_rewire']['H1']['n_eligible_pairs'] for d in OFFICIAL_DOMAINS_S54)),
            total_branch_rewire_pairs_h5=int(sum(per_domain[d]['edge_existence']['branch_rewire']['H5']['n_eligible_pairs'] for d in OFFICIAL_DOMAINS_S54)),
            pooled_branch_rewire_acc_h1=float(
                sum(per_domain[d]['edge_existence']['branch_rewire']['H1']['branch_contact_order_acc'] * per_domain[d]['edge_existence']['branch_rewire']['H1']['n_eligible_pairs'] for d in OFFICIAL_DOMAINS_S54)
                / max(1, sum(per_domain[d]['edge_existence']['branch_rewire']['H1']['n_eligible_pairs'] for d in OFFICIAL_DOMAINS_S54))
            ),
            pooled_branch_rewire_acc_h5=float(
                sum(per_domain[d]['edge_existence']['branch_rewire']['H5']['branch_contact_order_acc'] * per_domain[d]['edge_existence']['branch_rewire']['H5']['n_eligible_pairs'] for d in OFFICIAL_DOMAINS_S54)
                / max(1, sum(per_domain[d]['edge_existence']['branch_rewire']['H5']['n_eligible_pairs'] for d in OFFICIAL_DOMAINS_S54))
            ),
        ),
        actuation_asymmetry_H1_H5=dict(
            mean_ee_to_obj=_safe_mean([per_domain[d]['actuation_asymmetry']['H1_H5'].get('mean_ee_to_obj') for d in OFFICIAL_DOMAINS_S54]),
            mean_obj_to_ee=_safe_mean([per_domain[d]['actuation_asymmetry']['H1_H5'].get('mean_obj_to_ee') for d in OFFICIAL_DOMAINS_S54]),
            mean_margin=_safe_mean([per_domain[d]['actuation_asymmetry']['H1_H5'].get('mean_margin') for d in OFFICIAL_DOMAINS_S54]),
            actor_orientation_acc=_safe_mean([per_domain[d]['actuation_asymmetry']['H1_H5'].get('actor_orientation_acc') for d in OFFICIAL_DOMAINS_S54]),
            mean_asymmetry_idx=_safe_mean([per_domain[d]['actuation_asymmetry']['H1_H5'].get('mean_asymmetry_idx') for d in OFFICIAL_DOMAINS_S54]),
            pooled_n_contact_pairs=int(len(act_f_cat)),
            pooled_actor_orientation_acc=float((act_f_cat > act_r_cat).mean()),
            pooled_mean_ee_to_obj=float(act_f_cat.mean()),
            pooled_mean_obj_to_ee=float(act_r_cat.mean()),
            pooled_median_margin=float(np.median(act_f_cat - act_r_cat)),
        ),
        oneway_edge_cut=dict(
            h1_median_selectivity_mov=float(np.median([per_domain[d]['oneway_edge_cut']['H1']['selectivity_mov_fwd_over_rev'] for d in OFFICIAL_DOMAINS_S54])),
            h1_mean_selectivity_mov=_safe_mean([per_domain[d]['oneway_edge_cut']['H1']['selectivity_mov_fwd_over_rev'] for d in OFFICIAL_DOMAINS_S54]),
            h5_median_selectivity_mov=float(np.median([per_domain[d]['oneway_edge_cut']['H5']['selectivity_mov_fwd_over_rev'] for d in OFFICIAL_DOMAINS_S54])),
            h5_mean_selectivity_mov=_safe_mean([per_domain[d]['oneway_edge_cut']['H5']['selectivity_mov_fwd_over_rev'] for d in OFFICIAL_DOMAINS_S54]),
        ),
        switch_msg_signature=dict(
            mean_abs_dep_switch=_safe_mean([per_domain[d]['switch_msg_signature']['mean_abs_dep_switch'] for d in OFFICIAL_DOMAINS_S54]),
            mean_abs_dep_steady_0=_safe_mean([per_domain[d]['switch_msg_signature']['mean_abs_dep_steady_0'] for d in OFFICIAL_DOMAINS_S54]),
            mean_abs_dep_steady_1=_safe_mean([per_domain[d]['switch_msg_signature']['mean_abs_dep_steady_1'] for d in OFFICIAL_DOMAINS_S54]),
        ),
        sibling_correlation=dict(
            h1_gt_passive_corr=_safe_mean([per_domain[d]['sibling_correlation']['H1']['gt_passive_disp_corr'] for d in OFFICIAL_DOMAINS_S54]),
            h1_pred_passive_corr=_safe_mean([per_domain[d]['sibling_correlation']['H1']['pred_passive_disp_corr'] for d in OFFICIAL_DOMAINS_S54]),
            h5_gt_passive_corr=_safe_mean([per_domain[d]['sibling_correlation']['H5']['gt_passive_disp_corr'] for d in OFFICIAL_DOMAINS_S54]),
            h5_pred_passive_corr=_safe_mean([per_domain[d]['sibling_correlation']['H5']['pred_passive_disp_corr'] for d in OFFICIAL_DOMAINS_S54]),
        ),
    )

    out = dict(summary=summary, per_domain=per_domain)
    out_p = RES_S65 / 'physical_laws_diag_s65_no_inv.json'
    dump_strict_json(out_p, out)
    print(f'[SAVED-STRICT-JSON] {out_p}', flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return out


@torch.no_grad()
def run_structural_audit_no_inv(model_key: str = 'ab_v92_no_inv', device: str = 'cuda:0'):
    dev = torch.device(device)
    test_data = load_split_all8_s65('test')

    ck_noinv = torch.load(RES_S65 / f'wm_s65_{model_key}.pt', map_location='cpu', weights_only=False)
    cks_all = {
        v: torch.load(RES_S65 / f'wm_s65_{v}.pt', map_location='cpu', weights_only=False)
        for v in ('ab_v92_no_inv', 'whatif_v92_main', 'ab_v92_no_ms', 'ab_v92_no_inv_no_ms', 'ab_v92_no_switch', 'ab_v92_no_graph')
    }
    ref_init = ck_noinv['init_state_dict']
    init_align = {}
    for v, ckv in cks_all.items():
        if v == model_key:
            continue
        vi = ckv['init_state_dict']
        shared = [k for k in vi if k in ref_init and vi[k].shape == ref_init[k].shape]
        mism = [k for k in shared if float((vi[k].float() - ref_init[k].float()).abs().max().item()) > 0.0]
        init_align[v] = dict(n_shared_tensors=len(shared), n_mismatched=len(mism))

    inv_params = sum(p.numel() for n, p in load_model_s65(model_key, 'cpu')[0].named_parameters() if 'inv_act_head' in n)
    tot_params = int(ck_noinv['n_params'])
    active_params = int(tot_params - inv_params)

    parity_audit = dict(
        model_key=model_key,
        checkpoint=f'wm_s65_{model_key}.pt',
        n_params_checkpoint=tot_params,
        n_params_unused_inv_head=int(inv_params),
        n_params_active=active_params,
        best_step=int(ck_noinv['best_step']),
        best_source=str(ck_noinv['best_source']),
        all6_batch_sha256_exact_match=(len({c['batch_sha256'] for c in cks_all.values()}) == 1),
        all6_tf_sha256_exact_match=(len({c['tf_sha256'] for c in cks_all.values()}) == 1),
        batch_sha256_main=ck_noinv['batch_sha256'],
        tf_sha256_main=ck_noinv['tf_sha256'],
        shared_init_alignment=init_align,
        zero_shared_init_mismatches=all(v['n_mismatched'] == 0 for v in init_align.values()),
        zero_delta_msg_keys=not any('delta_msg' in k for k in ck_noinv['state_dict'].keys()),
        zero_neural_exo_keys=not any('neural_exo' in k for k in ck_noinv['state_dict'].keys()),
    )

    m_main, _, _ = load_model_s65(model_key, dev)
    pm_norm, _ = predict_whatif_v92_split(m_main, test_data, dev)
    ev_norm = compute_decomposed_metrics_s63(model_key, test_data, pm_norm)

    # Post-hoc contact-gate zeroing hook across all 2,048 test roots
    orig_w, orig_b = m_main.edge_gate.weight.data.clone(), m_main.edge_gate.bias.data.clone()
    m_main.edge_gate.weight.data.zero_()
    m_main.edge_gate.bias.data.fill_(-100.0)
    pm_zero, _ = predict_whatif_v92_split(m_main, test_data, dev)
    ev_zero = compute_decomposed_metrics_s63(f'{model_key}_zero_gate', test_data, pm_zero)
    max_cf_diff = 0.0
    for dom in OFFICIAL_DOMAINS_S54:
        d = test_data[dom]
        for lo in range(0, len(d['domain_id']), 64):
            b = {k: v[lo:lo + 64].to(dev) for k, v in d.items() if k != 'gt_contact_fut'}
            p_z = m_main.forward_batch(b, gate_soft=0.0)['pose']
            is_obj = (b['role'][:, :, 0] > 0.5)[:, None, :, None]
            d01 = ((p_z[:, 0] - p_z[:, 1]).abs() * is_obj).max().item()
            d02 = ((p_z[:, 0] - p_z[:, 2]).abs() * is_obj).max().item()
            max_cf_diff = max(max_cf_diff, float(d01), float(d02))
    m_main.edge_gate.weight.data.copy_(orig_w)
    m_main.edge_gate.bias.data.copy_(orig_b)
    zero_hook = dict(
        coverage='2048/2048 test roots (100%), branches k in {0,1,2}, all H=5, all 18D',
        normal_H1_Passive_PosEff_R2=float(ev_norm['summary']['H1']['Passive_PosEff_R2']),
        zeroed_H1_Passive_PosEff_R2=float(ev_zero['summary']['H1']['Passive_PosEff_R2']),
        normal_H5_Passive_PosEff_R2=float(ev_norm['summary']['H5']['Passive_PosEff_R2']),
        zeroed_H5_Passive_PosEff_R2=float(ev_zero['summary']['H5']['Passive_PosEff_R2']),
        max_passive_cf_diff_18d_when_graph_zeroed=float(max_cf_diff),
        zero_shortcut_verified=bool(max_cf_diff == 0.0),
    )

    # Proprioception Slot-6 perturbation across 7 proprio domains (1,792 test roots)
    pro_abl = {}
    for dom in OFFICIAL_DOMAINS_S54:
        if dom == 'pusht':
            continue
        d = test_data[dom]
        n = int(len(d['domain_id']))
        ee_d1, obj_d1, pr_d1 = [], [], []
        ep_po_max = 0.0
        for lo in range(0, n, 64):
            b = {k: v[lo:lo + 64].to(dev) for k, v in d.items() if k != 'gt_contact_fut'}
            b_z = dict(b)
            b_z['pro_hist'] = torch.zeros_like(b['pro_hist'])
            o_n = m_main.forward_batch(b, gate_soft=0.25)
            o_z = m_main.forward_batch(b_z, gate_soft=0.25)
            is_ee = (b['role'][:, :, 1] > 0.5)
            is_obj = (b['role'][:, :, 0] > 0.5)
            for bi in range(b['domain_id'].shape[0]):
                ee_d1.append((o_n['pose'][bi, :, 0, is_ee[bi], :3] - o_z['pose'][bi, :, 0, is_ee[bi], :3]).pow(2).mean().item())
                obj_d1.append((o_n['pose'][bi, :, 0, is_obj[bi], :3] - o_z['pose'][bi, :, 0, is_obj[bi], :3]).pow(2).mean().item())
                pr_d1.append((o_n['proprio'][bi, :, 0] - o_z['proprio'][bi, :, 0]).pow(2).mean().item())
                ep_po_max = max(ep_po_max, float(o_n['e_prob'][bi, :, :, is_obj[bi]][..., 6].max().item()))
        pro_abl[dom] = dict(
            n_roots_checked=n,
            ee_pos_delta_rms_h1=float(np.sqrt(np.mean(ee_d1))),
            obj_pos_delta_rms_h1=float(np.sqrt(np.mean(obj_d1))),
            proprio_pred_delta_rms_h1=float(np.sqrt(np.mean(pr_d1))),
            ep_pro_to_obj_max=float(ep_po_max),
        )

    # Conditional SE(2) contact equivariance diagnostic on trained ab_v92_no_inv
    m_se = copy.deepcopy(m_main).eval()
    for head in (m_se.ee_self_delta, m_se.ee_vel_damp, m_se.kin_impulse_head[-1], m_se.pro_msg_head[-1], m_se.proprio_self_delta):
        head.weight.zero_()
        head.bias.zero_()
    m_se.ee_vel_damp.bias.fill_(100.0)
    m_se.proprio_ret.weight.zero_()
    m_se.proprio_ret.bias.fill_(100.0)
    theta, shift = 1.17, (0.37, -0.52)
    se2_dom = {}
    for dom in OFFICIAL_DOMAINS_S54:
        b = {k: v[:16].to(dev) for k, v in test_data[dom].items() if k != 'gt_contact_fut'}
        b['a_node_seq'] = torch.zeros_like(b['a_node_seq'])
        b['act_hist_node'] = torch.zeros_like(b['act_hist_node'])
        b_rot = dict(b)
        b_rot['ent_hist'] = _se2_rotate_entities(b['ent_hist'], theta, shift, movable_mask=None)
        oa = m_se.forward_batch(b, gate_soft=0.25)
        ob = m_se.forward_batch(b_rot, gate_soft=0.25)
        oa_rot = _se2_rotate_entities(oa['pose'], theta, shift, movable_mask=None)
        oi_d = (b['role'][0, :, 0] > 0.5)
        se2_dom[dom] = dict(
            obj_pos_max_err=float((oa_rot[:, :, :, oi_d, 0:3] - ob['pose'][:, :, :, oi_d, 0:3]).abs().max().item()),
            obj_rot6_max_err=float((oa_rot[:, :, :, oi_d, 3:9] - ob['pose'][:, :, :, oi_d, 3:9]).abs().max().item()),
            e_prob_max_err=float((oa['e_prob'][:, :, :, oi_d] - ob['e_prob'][:, :, :, oi_d]).abs().max().item()),
        )
    se2_diag = dict(
        scope='Diagnostic only (16 test roots/domain, zero actions, selected M_kin heads zeroed, 25 substeps)',
        max_obj_pos_err_all8=max(v['obj_pos_max_err'] for v in se2_dom.values()),
        max_obj_rot6_err_all8=max(v['obj_rot6_max_err'] for v in se2_dom.values()),
        max_e_prob_err_all8=max(v['e_prob_max_err'] for v in se2_dom.values()),
        per_domain=se2_dom,
    )

    gp_summary = dict(
        contact_label_semantics=(
            'Undirected simulator contact proxy (explicitly separated from directed causal intervention evidence): '
            'PushT uses wall-free agent<->block collisions only; Fetch/OGB use MuJoCo robot-body vs object geoms; '
            'CausalWorld uses PyBullet per-finger links vs block.'
        ),
        H1=ev_norm['summary']['H1']['graph_proxy'],
        H5=ev_norm['summary']['H5']['graph_proxy'],
        per_domain_H1={d: ev_norm['per_domain'][d]['H1']['graph_proxy'] for d in OFFICIAL_DOMAINS_S54},
        per_domain_H5={d: ev_norm['per_domain'][d]['H5']['graph_proxy'] for d in OFFICIAL_DOMAINS_S54},
    )

    audit = dict(
        mainline_parity_audit=parity_audit,
        directed_causal_zeroing_hook=zero_hook,
        directed_proprio_slot6_ablation=pro_abl,
        undirected_contact_proxy_summary=gp_summary,
        trained_se2_contact_diagnostic=se2_diag,
    )
    out_p = RES_S65 / 'trained_weight_audit_s65_no_inv.json'
    dump_strict_json(out_p, audit)
    print(
        f'[AUDIT-NOINV] active_params={active_params:,} (ckpt={tot_params:,}) | '
        f'zero_shortcut={zero_hook["zero_shortcut_verified"]} | '
        f'H1_AUROC={gp_summary["H1"]["gt_sim_edge_auroc"]:.4f} AP={gp_summary["H1"]["gt_sim_edge_ap"]:.4f} | '
        f'SE2_pos={se2_diag["max_obj_pos_err_all8"]:.2e}',
        flush=True,
    )
    return audit


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--bs', type=int, default=64)
    args = ap.parse_args()
    run_physical_laws_no_inv('ab_v92_no_inv', device=args.device, bs=args.bs)
    run_structural_audit_no_inv('ab_v92_no_inv', device=args.device)


if __name__ == '__main__':
    main()
