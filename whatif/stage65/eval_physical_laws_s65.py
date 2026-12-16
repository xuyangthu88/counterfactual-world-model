"""Stage 65 Read-Only Post-Hoc Physical Laws, Emergent Directionality & Edge-Rewiring Diagnostics.

Evaluates the ALREADY-TRAINED Stage 65 `WhatIf-v9.2` checkpoint (`wm_s65_whatif_v92_main.pt`) across all 2,048
held-out test roots (8 official domains, K=3 branches, H=5 blocks) with ZERO retraining or architecture changes:
  1. Edge existence & action-conditioned rewiring:
     - H1/H5 contact edge AUROC & AP (matching `eval_all_s65.json`)
     - New-contact & lost-contact transition AUROC & AP (blocks h=1..4)
     - Branch-differential contact rewiring ordering accuracy: P(e_con(a) > e_con(b) | gt(a)=1, gt(b)=0)
  2. Emergent zero-label physical causal mechanisms:
     - Actuation asymmetry: EE->OBJ vs OBJ->EE gate probabilities, actor orientation fraction, asymmetry index
     - One-way directional edge-cut intervention selectivity: cut EE->OBJ vs cut OBJ->EE (plus OBJ->OBJ, STATIC->OBJ)
     - Multi-object OBJ<->OBJ reciprocity (OGB-Double, CW-Stacking2) & vertical lower->upper support check
     - Static environment support/boundary gates (STATIC->OBJ) and kinematic hierarchy (PRO<->EE)
  3. Topology-switch message transient signature (|Delta e| during contact make/break vs steady states)
  4. Shared-context sibling displacement correlation (common-mode variance cancellation factor 1 - rho)
"""
import argparse
import json
import math

import numpy as np
import torch

from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage59.official_envs_s59 import GOAL_TOL_PHYS_S59
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.train_and_eval_s63 import _binary_ap, _binary_auroc
from whatif.stage65.collect_official_s65 import RES_S65
from whatif.stage65.train_and_eval_s65 import load_model_s65, load_split_all8_s65


def _safe_mean(vals):
    arr = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(np.mean(arr)) if arr else None


@torch.no_grad()
def _forward_with_mask_override(model, batch, cut_mode: str = 'none', gate_soft: float = 0.25):
    """Run exact `PureNeuralSCMWhatIfV92` forward pass with optional read-only directed-edge cut mask."""
    attr, valid = extract_attr_s57(batch)
    ent_h = batch['ent_hist']
    pro_h = batch['pro_hist']
    cache = model.abduct_cached(
        ent_h, pro_h, batch['act_hist_node'], attr, valid, batch['domain_id'],
        prev_mem=None, hist_valid=batch.get('hist_valid', None),
    )
    if cut_mode != 'none':
        role = batch['role']
        is_obj = (role[:, :, 0] > 0.5)
        is_ee = (role[:, :, 1] > 0.5)
        is_st = (role[:, :, 2] > 0.5)
        mc = cache['m_contact'].clone()
        pg = cache['prior_g'].clone()
        if cut_mode == 'cut_ee_to_obj':
            mask = is_obj[:, :, None] & is_ee[:, None, :]
        elif cut_mode == 'cut_obj_to_ee':
            mask = is_ee[:, :, None] & is_obj[:, None, :]
        elif cut_mode == 'cut_obj_to_obj':
            mask = is_obj[:, :, None] & is_obj[:, None, :]
        elif cut_mode == 'cut_static_to_obj':
            mask = is_obj[:, :, None] & is_st[:, None, :]
        else:
            raise ValueError(f'Unknown cut_mode: {cut_mode}')
        mc = mc.masked_fill(mask, 0.0)
        pg = pg.masked_fill(mask, 0.0)
        cache = dict(cache, m_contact=mc, prior_g=pg)

    return model.rollout_from_cache(
        ent_h[:, 2], pro_h[:, 2], batch['a_node_seq'], attr, valid, batch['domain_id'], cache,
        gate_soft=gate_soft, gate_warmup=False, return_inv=False,
    )


@torch.no_grad()
def run_physical_laws_diagnostics(device: str = 'cuda:0', bs: int = 64):
    dev = torch.device(device)
    test_data = load_split_all8_s65('test')
    model, _, ck = load_model_s65('whatif_v92_main', dev)
    model.eval()

    per_domain = {}
    for dom in OFFICIAL_DOMAINS_S54:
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

        # Normal rollout + directional one-way edge cuts
        cuts = ['none', 'cut_ee_to_obj', 'cut_obj_to_ee', 'cut_static_to_obj']
        if n_obj >= 2:
            cuts.append('cut_obj_to_obj')
        pose_by_cut = {c: [] for c in cuts}
        ep_norm_list = []
        ep_max_list = []
        prior_list = []

        for lo in range(0, n, bs):
            hi = min(n, lo + bs)
            b = {k: v[lo:hi].to(device) for k, v in d.items() if k != 'gt_contact_fut'}
            for cm in cuts:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    out = _forward_with_mask_override(model, b, cut_mode=cm, gate_soft=0.25)
                pose_by_cut[cm].append(out['pose'].float().cpu())
                if cm == 'none':
                    ep_norm_list.append(out['e_prob'].float().cpu())
                    ep_max_list.append(out['e_prob_max'].float().cpu())
                    prior_list.append(out['prior_g'].float().cpu())

        poses = {c: torch.cat(pose_by_cut[c], dim=0) for c in cuts}  # (N, 3, 5, 7, 18)
        ep = torch.cat(ep_norm_list, dim=0)     # (N, 3, 5, 7, 7), ep[..., i, j] = edge j -> i
        ep_max = torch.cat(ep_max_list, dim=0)
        prior_g = torch.cat(prior_list, dim=0)  # (N, 7, 7)

        vs = (d['valid_step_fut'] > 0.5)        # (N, 3, 5)
        gt_c = (d['gt_contact_fut'] > 0.5)      # (N, 3, 5, 7, 7), symmetric simulator contact matrix
        ent_fut = d['ent_fut'].float()
        x0 = d['ent_hist'][:, 2].float()

        # ── 1. Edge Existence & Action-Conditioned Rewiring (EE -> OBJ) ──
        # Extract (N, 3, 5, n_obj, n_ee)
        ep_eo = ep[:, :, :, is_obj][:, :, :, :, is_ee]      # EE -> OBJ
        ep_oe = ep[:, :, :, is_ee][:, :, :, :, is_obj].transpose(-1, -2)  # OBJ -> EE aligned as (n_obj, n_ee)
        gc_eo = gt_c[:, :, :, is_obj][:, :, :, :, is_ee]

        # H1 and H5 overall contact AUROC/AP
        v_h1 = vs[:, :, 0]
        v_h5 = vs[:, :, 4]
        h1_auroc = _binary_auroc(ep_eo[:, :, 0][v_h1].reshape(-1).numpy(), gc_eo[:, :, 0][v_h1].reshape(-1).float().numpy())
        h1_ap = _binary_ap(ep_eo[:, :, 0][v_h1].reshape(-1).numpy(), gc_eo[:, :, 0][v_h1].reshape(-1).float().numpy())
        h5_auroc = _binary_auroc(ep_eo[:, :, 4][v_h5].reshape(-1).numpy(), gc_eo[:, :, 4][v_h5].reshape(-1).float().numpy())
        h5_ap = _binary_ap(ep_eo[:, :, 4][v_h5].reshape(-1).numpy(), gc_eo[:, :, 4][v_h5].reshape(-1).float().numpy())

        # New-contact & Lost-contact transitions across blocks h=1..4 (where both h-1 and h are valid)
        v_tr = vs[:, :, :-1] & vs[:, :, 1:]  # (N, 3, 4)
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

        # Switch-message physical signature: |Delta e| during contact switch vs steady non-contact vs steady contact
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

        # Action-differential contact rewiring accuracy across sibling branch pairs (a, b)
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

        # ── 2. Emergent Actuation Asymmetry (EE -> OBJ vs OBJ -> EE) ──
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
                    actor_orientation_acc=float((ef > er).float().mean().item()),
                    mean_asymmetry_idx=float(asym_idx.mean().item()),
                )
            else:
                act_asym[scope] = dict(n_contact_pairs=0)

        # ── 3. One-Way Directional Edge-Cut Selectivity ──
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

        # ── 4. Multi-Object Reciprocity / Support & Static / Kinematic Gates ──
        multi_obj = {}
        if n_obj >= 2:
            ep_oo = ep[:, :, :, is_obj][:, :, :, :, is_obj]  # (N, 3, 5, 2, 2)
            gc_oo = gt_c[:, :, :, is_obj][:, :, :, :, is_obj]
            pos_o = ent_fut[:, :, :, is_obj, :3]  # (N, 3, 5, 2, 3)
            # In model units, compute physical distance in cm
            dist_o_cm = (pos_o[:, :, :, 0] - pos_o[:, :, :, 1]).norm(dim=-1) * phys_mul
            dz_o_cm = (pos_o[:, :, :, 0, 2] - pos_o[:, :, :, 1, 2]) * phys_mul  # >0 means obj0 above obj1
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
                    mean_asymmetry_idx=float(asym_oo.mean().item()),
                    mean_abs_diff=float((a01 - a10).abs().mean().item()),
                )
            # Vertical stacking check (lower -> upper vs upper -> lower)
            m_stack = vs & (dz_o_cm.abs() > 3.0) & (dxy_o_cm < 8.0)
            if m_stack.any():
                obj0_above = (dz_o_cm[m_stack] > 0)
                e_low_to_up = torch.where(obj0_above, e_10[m_stack], e_01[m_stack])
                e_up_to_low = torch.where(obj0_above, e_01[m_stack], e_10[m_stack])
                multi_obj['vertical_stack'] = dict(
                    n_stacked_steps=int(m_stack.sum().item()),
                    mean_lower_to_upper=float(e_low_to_up.mean().item()),
                    mean_upper_to_lower=float(e_up_to_low.mean().item()),
                    lower_to_upper_orientation_acc=float((e_low_to_up > e_up_to_low).float().mean().item()),
                )
            else:
                multi_obj['vertical_stack'] = dict(n_stacked_steps=0)

        # Static -> OBJ gates & kinematic gates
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

        # ── 5. Shared-Context Sibling Correlation (Common-Mode Cancellation) ──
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
            f'[PHYS-S65] {dom:15s} | H1 AUROC={h1_auroc:.3f} AP={h1_ap:.3f} | '
            f'NewAP={new_contact_ap:.3f} LostAP={lost_contact_ap:.3f} | '
            f'RewireH1={rewire["H1"]["branch_contact_order_acc"] if rewire["H1"]["branch_contact_order_acc"] is not None else float("nan"):.3f} | '
            f'ActOrient={act_asym["H1_H5"].get("actor_orientation_acc", float("nan")):.3f} '
            f'(EE->O={act_asym["H1_H5"].get("mean_ee_to_obj", float("nan")):.3f} vs O->EE={act_asym["H1_H5"].get("mean_obj_to_ee", float("nan")):.3f}) | '
            f'CutRatioH1={oneway_cut["H1"]["selectivity_mov_fwd_over_rev"]:.1f}x',
            flush=True,
        )

    # Macro summaries across 8 domains
    summary = dict(
        checkpoint='wm_s65_whatif_v92_main.pt',
        n_test_roots_total=int(sum(len(test_data[d]['domain_id']) for d in OFFICIAL_DOMAINS_S54)),
        note_gamma_asymmetry=(
            'Impulse reaction factor in Pillar 2 is gamma_obj=1.0 on OBJ vs gamma_ee=0.15 on EE (ratio 6.67x); '
            'edge_gate itself receives zero direction labels and zero asymmetry penalty (lambda_asym=0).'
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
        ),
        actuation_asymmetry_H1_H5=dict(
            mean_ee_to_obj=_safe_mean([per_domain[d]['actuation_asymmetry']['H1_H5'].get('mean_ee_to_obj') for d in OFFICIAL_DOMAINS_S54]),
            mean_obj_to_ee=_safe_mean([per_domain[d]['actuation_asymmetry']['H1_H5'].get('mean_obj_to_ee') for d in OFFICIAL_DOMAINS_S54]),
            mean_margin=_safe_mean([per_domain[d]['actuation_asymmetry']['H1_H5'].get('mean_margin') for d in OFFICIAL_DOMAINS_S54]),
            actor_orientation_acc=_safe_mean([per_domain[d]['actuation_asymmetry']['H1_H5'].get('actor_orientation_acc') for d in OFFICIAL_DOMAINS_S54]),
            mean_asymmetry_idx=_safe_mean([per_domain[d]['actuation_asymmetry']['H1_H5'].get('mean_asymmetry_idx') for d in OFFICIAL_DOMAINS_S54]),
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
    out_p = RES_S65 / 'physical_laws_diag_s65.json'
    dump_strict_json(out_p, out)
    print(f'[SAVED-STRICT-JSON] {out_p}', flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return out


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--bs', type=int, default=64)
    args = ap.parse_args()
    run_physical_laws_diagnostics(device=args.device, bs=args.bs)


if __name__ == '__main__':
    main()
