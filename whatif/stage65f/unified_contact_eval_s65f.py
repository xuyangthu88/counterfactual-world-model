"""Stage 65f Unified New Contact AP/AUROC & Contact-Switch Evaluator (Requirement 4).

Evaluates ALL B1 variants (original B1 + Stage 65f ablations + No-Dom-Emb variants), frozen `ab_v92_no_inv`,
all 3 single-canonical JEPA/WM families (`fork_jepa_canon`, `lewm_canon`, `cf_jepa_canon` 5k & 20k), and
all 3 H5-Fix graph-edge baselines (`ncii_h5fix`, `spartan_h5fix`, `cjepa_h5fix`) on the exact unified
new contact metric definition:
  1. Separate edge families: directed `EE->OBJ`, directed `OBJ->EE`, symmetric `EE<->OBJ`,
     symmetric `OBJ<->OBJ` (2-object domains), and unified `All-Legal-Contact`.
  2. Dual aggregation matching GT: BOTH `e_prob_mean` (substep/hop mean) AND `e_prob_max`
     (max over 5 substeps x 2 hops, strictly aligned to 5-substep OR/max simulator `gt_contact_fut`).
  3. Contact-switch stratification (`stable_non_contact`, `contact_onset`, `contact_removal`,
     `persistent_contact`, `contact_rewiring`, `any_contact_switch`, `all_pairs`, plus `H5_by_H1_stratum`)
     reporting BOTH PosEff R2/RMSE/False-Trigger AND stratified contact AP/AUROC.
  4. Non-graph canonical JEPA/WM families (`fork_jepa_canon`, `lewm_canon`, `cf_jepa_canon`):
     explicitly disclose `has_native_contact_gate = False` and evaluate their zero-parameter
     predicted-pose geometric proximity (`-d(x_hat_obj, x_hat_ee)` & `-d(x_hat_o1, x_hat_o2)`)
     side-by-side with `root_pose_dist` and Oracle `gt_pose_dist` references (and B1's own predicted proximity).
  5. Exact-zero gate audit (`exact_zero_frac`, `<1e-4 frac`), per-domain positive rates & `n_valid_domains`,
     branch rewiring accuracy, and explicit undirected/symmetric simulator GT boundary disclosure.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage57.official_envs_s57 import BLOCK_FLAT_DIM_S57
from whatif.stage59.fork_jepa_s59 import PaperAlignedJEPAS59
from whatif.stage59.official_envs_s59 import GOAL_TOL_PHYS_S59
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.baselines_s63 import FrozenRidgeStateDecoderS63
from whatif.stage63.train_and_eval_s63 import _binary_ap, _binary_auroc, _r2_flat, compute_decomposed_metrics_s63
from whatif.stage65.ablation_loss_s65 import load_any_v92_model
from whatif.stage65.baselines_s65 import PaperAlignedCFJEPAS65
from whatif.stage65.train_and_eval_s65 import (
    load_split_all8_s65,
    predict_cf_jepa_split_s65,
    predict_jepa_split_s65,
)
from whatif.stage65d.ablation_tiers_s65d import AblationWhatIfV92Tier
from whatif.stage65d.aligned_baselines_s65d import RES_S65D, load_aligned_baseline_s65d
from whatif.stage65d.graph_edge_baselines_h5fix_s65d import (
    NCIIPaperSpecH5FixS65D,
    SPARTANPaperSpecH5FixS65D,
    StateAdaptedCJEPAH5FixS65D,
    _predict_h5fix,
)
from whatif.stage65e.canonical_baselines_s65e import ckpt_path_s65e
from whatif.stage65e.expA_contact_switch_s65e import (
    SUMMARY_STRATA,
    _classify_pair_strata,
    _compute_stratum_metrics,
    _safe_mean,
)
from whatif.stage65f.b1_ablations_s65f import (
    B1_ABLATION_SPECS_S65F,
    RES_S65F,
    ckpt_path_b1_s65f,
    load_b1_ablation_s65f,
)


@torch.no_grad()
def _predict_whatif_mean_and_max(model, test_data: dict, device: torch.device, gate_soft: float = 0.25, bs: int = 64):
    """Run forward pass returning `(pose, pro, e_prob_mean, e_prob_max)` per domain."""
    model.eval()
    out_map = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = test_data[dom]
        n = int(len(d['domain_id']))
        ps, prs, epm, epx = [], [], [], []
        for lo in range(0, n, bs):
            hi = min(n, lo + bs)
            b = {k: v[lo:hi].to(device) for k, v in d.items() if k != 'gt_contact_fut'}
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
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
    return out_map


def _compute_pose_prox_scores(pose_h: torch.Tensor, is_obj: torch.Tensor, is_ee: torch.Tensor):
    """Compute negative Euclidean distance `-d(x_obj, x_ee)` and `-d(x_o1, x_o2)` from predicted poses `(V, M, 18)`."""
    d_eo = -torch.cdist(pose_h[:, is_obj, :3], pose_h[:, is_ee, :3])  # (V, n_obj, n_ee)
    n_obj = int(is_obj.sum().item())
    d_oo = None
    if n_obj >= 2:
        p_obj = pose_h[:, is_obj, :3]
        d_oo = -(p_obj[:, 0] - p_obj[:, 1]).norm(dim=-1)  # (V,)
    return d_eo, d_oo


def _edge_metrics_for_matrix(ep_h: torch.Tensor, gc_h: torch.Tensor, is_obj: torch.Tensor, is_ee: torch.Tensor, ep_pair_all=None, gc_eo_all=None, vs=None):
    """Compute full unified edge AP/AUROC suite for a single score matrix `ep_h: (V, 7, 7)`."""
    n_obj = int(is_obj.sum().item())
    e_eo = ep_h[:, is_obj][:, :, is_ee].reshape(-1).numpy()
    e_oe = ep_h[:, is_ee][:, :, is_obj].transpose(-1, -2).reshape(-1).numpy()
    e_sym = np.maximum(e_eo, e_oe)
    y_eo = gc_h[:, is_obj][:, :, is_ee].reshape(-1).float().numpy()

    def _au_ap(s, y):
        if len(y) > 0 and 0 < y.sum() < len(y):
            return float(_binary_auroc(s, y)), float(_binary_ap(s, y))
        return None, None

    eo_au, eo_ap = _au_ap(e_eo, y_eo)
    oe_au, oe_ap = _au_ap(e_oe, y_eo)
    sym_au, sym_ap = _au_ap(e_sym, y_eo)

    rec = dict(
        ee_to_obj_auroc=eo_au,
        ee_to_obj_ap=eo_ap,
        obj_to_ee_auroc=oe_au,
        obj_to_ee_ap=oe_ap,
        sym_ee_obj_auroc=sym_au,
        sym_ee_obj_ap=sym_ap,
        ee_obj_n_pos=int(y_eo.sum()),
        ee_obj_n_total=int(len(y_eo)),
        ee_obj_pos_rate=float(y_eo.mean()) if len(y_eo) else None,
        exact_zero_ee_obj_frac=float((e_eo == 0.0).mean()) if len(e_eo) else None,
        near_zero_1e4_ee_obj_frac=float((e_eo < 1e-4).mean()) if len(e_eo) else None,
    )

    all_s = [e_sym]
    all_y = [y_eo]
    if n_obj >= 2:
        e_oo = ep_h[:, is_obj][:, :, is_obj]
        y_oo = gc_h[:, is_obj][:, :, is_obj][:, 0, 1].float().numpy()
        s_oo = np.maximum(e_oo[:, 0, 1].numpy(), e_oo[:, 1, 0].numpy())
        oo_au, oo_ap = _au_ap(s_oo, y_oo)
        rec['obj_obj_sym_auroc'] = oo_au
        rec['obj_obj_sym_ap'] = oo_ap
        rec['obj_obj_n_pos'] = int(y_oo.sum())
        rec['obj_obj_n_total'] = int(len(y_oo))
        rec['obj_obj_pos_rate'] = float(y_oo.mean()) if len(y_oo) else None
        all_s.append(s_oo)
        all_y.append(y_oo)

    all_s_cat = np.concatenate(all_s, axis=0)
    all_y_cat = np.concatenate(all_y, axis=0)
    al_au, al_ap = _au_ap(all_s_cat, all_y_cat)
    rec['all_legal_sym_auroc'] = al_au
    rec['all_legal_sym_ap'] = al_ap

    if ep_pair_all is not None and gc_eo_all is not None and vs is not None:
        diff_ok = []
        for b1, b2 in ((0, 1), (0, 2), (1, 2)):
            vp = vs[:, b1] & vs[:, b2]
            g1, g2 = gc_eo_all[:, b1][vp], gc_eo_all[:, b2][vp]
            s1, s2 = ep_pair_all[:, b1][vp], ep_pair_all[:, b2][vp]
            m1 = g1 & (~g2)
            m2 = (~g1) & g2
            if m1.any():
                diff_ok.append((s1[m1] > s2[m1]).float().numpy())
            if m2.any():
                diff_ok.append((s2[m2] > s1[m2]).float().numpy())
        rec['branch_rewire_acc'] = float(np.concatenate(diff_ok).mean()) if diff_ok else None
    return rec


def _collect_models_s65f(test_data: dict, device: torch.device, models_req=None, seed: int = 6501):
    """Collect forward predictions for all available B1 variants, canonical baselines, and graph-edge baselines."""
    avail = []
    avail.extend(['b1_canon', 'b1_canon_hard0', 'ab_v92_no_inv'])
    for vname in B1_ABLATION_SPECS_S65F:
        if ckpt_path_b1_s65f(vname, seed=seed).exists():
            avail.append(vname)
    if ckpt_path_s65e('fork_jepa_canon', seed=seed, steps=5000, eff_bs=128).exists():
        avail.append('fork_jepa_canon')
    avail.extend([
        'fork_jepa_s65d_5k_matched',
        'lewm_canon',
        'cf_jepa_canon_5k_prospective',
        'cf_jepa_canon_5k_eq6',
    ])
    if ckpt_path_s65e('cf_jepa_canon', seed=seed, steps=20000, eff_bs=256).exists():
        avail.extend(['cf_jepa_canon_20k_prospective', 'cf_jepa_canon_20k_eq6'])
    avail.extend(['ncii_h5fix', 'spartan_h5fix', 'cjepa_h5fix'])

    names = avail if not models_req else [m for m in avail if m in models_req]
    preds = {}
    meta = {}

    # 1. B1 canonical (both default gate_soft=0.25 and hard gate_soft=0.0!)
    if 'b1_canon' in names or 'b1_canon_hard0' in names:
        ck = torch.load(RES_S65D / 'wm_s65d_tierB1_no_eng_geom_no_inv.pt', map_location='cpu', weights_only=False)
        m = AblationWhatIfV92Tier(**ck['model_cfg']).to(device)
        m.load_state_dict(ck['state_dict'], strict=True)
        m.eval()
        if 'b1_canon' in names:
            preds['b1_canon'] = _predict_whatif_mean_and_max(m, test_data, device, gate_soft=0.25)
            meta['b1_canon'] = dict(family='whatif_b1', n_params=int(ck['n_params']), has_native_contact_gate=True, gate_soft=0.25)
        if 'b1_canon_hard0' in names:
            # Temporarily enable gate_soft argument pass-through so `gate_soft=0.0` genuinely tests exact-zero hard cutoff!
            orig_gs = m.use_gate_schedule
            m.use_gate_schedule = True
            preds['b1_canon_hard0'] = _predict_whatif_mean_and_max(m, test_data, device, gate_soft=0.0)
            m.use_gate_schedule = orig_gs
            meta['b1_canon_hard0'] = dict(family='whatif_b1', n_params=int(ck['n_params']), has_native_contact_gate=True, gate_soft=0.0)
        del m
        torch.cuda.empty_cache()

    # 2. Frozen Stage 65 anchor `ab_v92_no_inv`
    if 'ab_v92_no_inv' in names:
        m, _, ck = load_any_v92_model('ab_v92_no_inv', device)
        preds['ab_v92_no_inv'] = _predict_whatif_mean_and_max(m, test_data, device, gate_soft=0.25)
        meta['ab_v92_no_inv'] = dict(family='whatif_v92_anchor', n_params=int(sum(p.numel() for p in m.parameters())), has_native_contact_gate=True, gate_soft=0.25)
        del m
        torch.cuda.empty_cache()

    # 3. Stage 65f B1 ablation & no-dom-emb variants
    for vname in B1_ABLATION_SPECS_S65F:
        if vname in names:
            m, ck = load_b1_ablation_s65f(vname, device, seed=seed)
            preds[vname] = _predict_whatif_mean_and_max(m, test_data, device, gate_soft=0.25)
            meta[vname] = dict(
                family='whatif_b1_s65f',
                n_params=int(ck['n_params']),
                best_step=int(ck['best_step']),
                has_native_contact_gate=True,
                model_cfg=ck['model_cfg'],
            )
            del m
            torch.cuda.empty_cache()

    # 4. Canonical `fork_jepa_canon` (verbatim Alg. S2, seed 6501)
    if 'fork_jepa_canon' in names:
        p = ckpt_path_s65e('fork_jepa_canon', seed=seed, steps=5000, eff_bs=128)
        ck = torch.load(p, map_location='cpu', weights_only=False)
        m = PaperAlignedJEPAS59(act_block_dim=BLOCK_FLAT_DIM_S57, with_lookback=True).to(device)
        m.load_state_dict(ck['model_state'], strict=True)
        rd = FrozenRidgeStateDecoderS63().to(device)
        rd.load_state_dict(ck['ridge_decoder_state'], strict=True)
        pm, _ = predict_jepa_split_s65(m.eval(), rd.eval(), test_data, device)
        preds['fork_jepa_canon'] = {d: dict(pose=pm[d][0], proprio=pm[d][1], ep_mean=None, ep_max=None) for d in OFFICIAL_DOMAINS_S54}
        meta['fork_jepa_canon'] = dict(family='fork_jepa_canon', n_params=int(ck['n_params']), has_native_contact_gate=False)
        del m, rd
        torch.cuda.empty_cache()

    # 5. Stage 65d archived `fork_jepa_s65d_5k_matched` & canonical `lewm_canon`
    for name_out, name_s65d in (('fork_jepa_s65d_5k_matched', 'fork_jepa_s65d_5k_matched'), ('lewm_canon', 'lewm_s65d_5k')):
        if name_out in names:
            m, rd, ck = load_aligned_baseline_s65d(name_s65d, device)
            pm, _ = predict_jepa_split_s65(m.eval(), rd.eval(), test_data, device)
            preds[name_out] = {d: dict(pose=pm[d][0], proprio=pm[d][1], ep_mean=None, ep_max=None) for d in OFFICIAL_DOMAINS_S54}
            meta[name_out] = dict(family=name_out, n_params=int(ck['n_params']), has_native_contact_gate=False)
            del m, rd
            torch.cuda.empty_cache()

    # 6. Canonical `cf_jepa_canon` (5k & 20k/bs256)
    for tag, st_n, bs_n in (('5k', 5000, 128), ('20k', 20000, 256)):
        kp = f'cf_jepa_canon_{tag}_prospective'
        ke = f'cf_jepa_canon_{tag}_eq6'
        if kp in names or ke in names:
            p = ckpt_path_s65e('cf_jepa_canon', seed=seed, steps=st_n, eff_bs=bs_n)
            ck = torch.load(p, map_location='cpu', weights_only=False)
            m = PaperAlignedCFJEPAS65(act_block_dim=BLOCK_FLAT_DIM_S57).to(device)
            m.load_state_dict(ck['model_state'], strict=True)
            m.eval()
            if kp in names:
                pm, _ = predict_cf_jepa_split_s65(m, test_data, device, mode='prospective')
                preds[kp] = {d: dict(pose=pm[d][0], proprio=pm[d][1], ep_mean=None, ep_max=None) for d in OFFICIAL_DOMAINS_S54}
                meta[kp] = dict(family='cf_jepa_canon', steps=st_n, eff_bs=bs_n, mode='prospective', n_params=int(ck['n_params']), has_native_contact_gate=False)
            if ke in names:
                pm, _ = predict_cf_jepa_split_s65(m, test_data, device, mode='eq6_hindsight')
                preds[ke] = {d: dict(pose=pm[d][0], proprio=pm[d][1], ep_mean=None, ep_max=None) for d in OFFICIAL_DOMAINS_S54}
                meta[ke] = dict(family='cf_jepa_canon', steps=st_n, eff_bs=bs_n, mode='eq6_hindsight', n_params=int(ck['n_params']), has_native_contact_gate=False)
            del m
            torch.cuda.empty_cache()

    # 7. Graph-edge H5-Fix baselines
    edge_specs = [
        ('ncii_h5fix', 'edge_bl_ncii_h5fix_s65d.pt', NCIIPaperSpecH5FixS65D, dict(hidden=512), 'ncii_direct'),
        ('spartan_h5fix', 'edge_bl_spartan_h5fix_s65d.pt', SPARTANPaperSpecH5FixS65D, dict(d_model=512, n_layers=3, n_heads=4, mlp_dim=512, dense_only=False), 'spartan'),
        ('cjepa_h5fix', 'edge_bl_cjepa_h5fix_s65d.pt', StateAdaptedCJEPAH5FixS65D, dict(slot_dim=192, depth=6, heads=8, mlp_dim=768), 'cjepa_mask_cf'),
    ]
    for ename, fname, cls, kwargs, kind in edge_specs:
        if ename not in names:
            continue
        p = RES_S65D / fname
        if not p.exists():
            continue
        ck = torch.load(p, map_location='cpu', weights_only=False)
        m = cls(ck['stats'], **kwargs).to(device)
        m.load_state_dict(ck['state_dict'], strict=True)
        pm = _predict_h5fix(kind, m.eval(), test_data, device)
        preds[ename] = {d: dict(pose=pm[d]['pose'], proprio=pm[d].get('proprio'), ep_mean=pm[d]['edge'], ep_max=pm[d]['edge']) for d in OFFICIAL_DOMAINS_S54}
        meta[ename] = dict(family='graph_edge_baseline', n_params=int(sum(p.numel() for p in m.parameters())), has_native_contact_gate=True, note='single block edge score -> ep_mean == ep_max')
        del m
        torch.cuda.empty_cache()

    return preds, meta


def run_unified_contact_eval_s65f(device: str = 'cuda:0', models_req=None, seed: int = 6501, out_name: str = 'unified_contact_eval_s65f.json'):
    dev = torch.device(device)
    test_data = load_split_all8_s65('test')
    all_preds, all_meta = _collect_models_s65f(test_data, dev, models_req=models_req, seed=seed)

    results = dict(
        protocol=dict(
            dataset='Stage 65 frozen 8-way-disjoint test split (2,048 roots = 256/domain)',
            seed=int(seed),
            contact_gt_boundary=(
                'Simulator ground-truth `gt_contact_fut` is an UNDIRECTED (symmetric) 5-substep OR/max contact indicator '
                '(MuJoCo data.contact, PyBullet getContactPoints, Pymunk agent-block contact excluding walls). '
                'Consequently, directed EE->OBJ vs OBJ->EE cannot be separated by GT alone; we report directed EE->OBJ, '
                'directed OBJ->EE, symmetric EE<->OBJ, symmetric OBJ<->OBJ (2-object domains), and All-Legal-Contact, '
                'using BOTH `e_prob_mean` (legacy) and `e_prob_max` (aligned to 5-substep OR/max GT), plus zero-parameter '
                'predicted-pose proximity `-d(x_hat)` for non-graph canonical JEPA/WM families.'
            ),
            horizons=['H1', 'H5'],
        ),
        meta=all_meta,
        proximity_reference={},
        models={},
    )

    # 1. Proximity heuristic references (`root_pose_dist` and Oracle `gt_pose_dist`)
    prox_ref = dict(per_domain={}, summary={})
    for dom in OFFICIAL_DOMAINS_S54:
        d = test_data[dom]
        role = d['role'][0]
        is_obj = role[:, 0] > 0.5
        is_ee = role[:, 1] > 0.5
        pose_t = d['ent_fut'].float()
        x0_p = d['ent_hist'][:, -1].float()
        prox_ref['per_domain'][dom] = {}
        for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
            vs = d['valid_step_fut'][:, :, h_idx] > 0.5
            gc_h = (d['gt_contact_fut'][:, :, h_idx] > 0.5)[vs]
            y_eo = gc_h[:, is_obj][:, :, is_ee].reshape(-1).float().numpy()
            d_eo_gt, d_oo_gt = _compute_pose_prox_scores(pose_t[:, :, h_idx][vs], is_obj, is_ee)
            d_eo_r0, d_oo_r0 = _compute_pose_prox_scores(x0_p[:, None].expand(-1, 3, -1, -1)[vs], is_obj, is_ee)
            rec = dict(
                gt_pose_ee_obj_auroc=float(_binary_auroc(d_eo_gt.reshape(-1).numpy(), y_eo)) if 0 < y_eo.sum() < len(y_eo) else None,
                gt_pose_ee_obj_ap=float(_binary_ap(d_eo_gt.reshape(-1).numpy(), y_eo)) if 0 < y_eo.sum() < len(y_eo) else None,
                root_pose_ee_obj_auroc=float(_binary_auroc(d_eo_r0.reshape(-1).numpy(), y_eo)) if 0 < y_eo.sum() < len(y_eo) else None,
                root_pose_ee_obj_ap=float(_binary_ap(d_eo_r0.reshape(-1).numpy(), y_eo)) if 0 < y_eo.sum() < len(y_eo) else None,
            )
            if d_oo_gt is not None:
                y_oo = gc_h[:, is_obj][:, :, is_obj][:, 0, 1].float().numpy()
                if 0 < y_oo.sum() < len(y_oo):
                    rec['gt_pose_obj_obj_auroc'] = float(_binary_auroc(d_oo_gt.numpy(), y_oo))
                    rec['gt_pose_obj_obj_ap'] = float(_binary_ap(d_oo_gt.numpy(), y_oo))
                    rec['root_pose_obj_obj_auroc'] = float(_binary_auroc(d_oo_r0.numpy(), y_oo))
                    rec['root_pose_obj_obj_ap'] = float(_binary_ap(d_oo_r0.numpy(), y_oo))
            prox_ref['per_domain'][dom][h_tag] = rec
    for h_tag in ('H1', 'H5'):
        prox_ref['summary'][h_tag] = {
            k: _safe_mean([prox_ref['per_domain'][d][h_tag].get(k) for d in OFFICIAL_DOMAINS_S54])
            for k in ('gt_pose_ee_obj_auroc', 'gt_pose_ee_obj_ap', 'root_pose_ee_obj_auroc', 'root_pose_ee_obj_ap',
                      'gt_pose_obj_obj_auroc', 'gt_pose_obj_obj_ap', 'root_pose_obj_obj_auroc', 'root_pose_obj_obj_ap')
        }
    results['proximity_reference'] = prox_ref

    # 2. Evaluate every model across dynamics, unified contact edges (mean/max + pred_prox), and Exp A strata
    for mname, pm_dom in all_preds.items():
        has_native = bool(all_meta[mname]['has_native_contact_gate'])
        # Standard decomposed dynamics metrics (H1/H5 PosEff, PosDisp, RotEff)
        pm_for_decomp = {
            d: (pm_dom[d]['pose'], pm_dom[d]['proprio'], pm_dom[d]['ep_mean'])
            for d in OFFICIAL_DOMAINS_S54
        }
        decomp = compute_decomposed_metrics_s63(mname, test_data, pm_for_decomp)

        m_rec = dict(
            has_native_contact_gate=has_native,
            dynamics_summary=decomp['summary'],
            dynamics_per_domain={
                d: {
                    h: {
                        k: decomp['per_domain'][d][h].get(k)
                        for k in ('Passive_PosEff_R2', 'Passive_PosDisp_R2', 'Passive_RotEff_R2', 'Passive_PosEff_RMSE', 'Actuated_PosEff_R2')
                    }
                    for h in ('H1', 'H5')
                }
                for d in OFFICIAL_DOMAINS_S54
            },
            contact_native_mean=dict(per_domain={}, summary={}) if has_native else None,
            contact_native_max=dict(per_domain={}, summary={}) if has_native else None,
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

            if has_native:
                m_rec['contact_native_mean']['per_domain'][dom] = {}
                m_rec['contact_native_max']['per_domain'][dom] = {}
            m_rec['contact_pred_prox']['per_domain'][dom] = {}
            m_rec['contact_switch_strata']['per_domain'][dom] = {}

            for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
                vs = d['valid_step_fut'][:, :, h_idx] > 0.5
                gc = d['gt_contact_fut'][:, :, h_idx] > 0.5
                gc_h = gc[vs]
                gc_eo = gc[:, :, is_obj][:, :, :, is_ee]

                if has_native:
                    m_rec['contact_native_mean']['per_domain'][dom][h_tag] = _edge_metrics_for_matrix(
                        ep_m[:, :, h_idx][vs], gc_h, is_obj, is_ee,
                        ep_pair_all=ep_m[:, :, h_idx][:, :, is_obj][:, :, :, is_ee], gc_eo_all=gc_eo, vs=vs,
                    )
                    m_rec['contact_native_max']['per_domain'][dom][h_tag] = _edge_metrics_for_matrix(
                        ep_x[:, :, h_idx][vs], gc_h, is_obj, is_ee,
                        ep_pair_all=ep_x[:, :, h_idx][:, :, is_obj][:, :, :, is_ee], gc_eo_all=gc_eo, vs=vs,
                    )

                # Predicted-pose proximity contact AP/AUROC (for ALL models including non-graph JEPA/WM!)
                d_eo_p, d_oo_p = _compute_pose_prox_scores(pose_p[:, :, h_idx][vs], is_obj, is_ee)
                y_eo = gc_h[:, is_obj][:, :, is_ee].reshape(-1).float().numpy()
                rec_pp = dict(
                    ee_obj_auroc=float(_binary_auroc(d_eo_p.reshape(-1).numpy(), y_eo)) if 0 < y_eo.sum() < len(y_eo) else None,
                    ee_obj_ap=float(_binary_ap(d_eo_p.reshape(-1).numpy(), y_eo)) if 0 < y_eo.sum() < len(y_eo) else None,
                    ee_obj_pos_rate=float(y_eo.mean()) if len(y_eo) else None,
                )
                all_ps = [d_eo_p.reshape(-1).numpy()]
                all_py = [y_eo]
                if d_oo_p is not None:
                    y_oo = gc_h[:, is_obj][:, :, is_obj][:, 0, 1].float().numpy()
                    if 0 < y_oo.sum() < len(y_oo):
                        rec_pp['obj_obj_auroc'] = float(_binary_auroc(d_oo_p.numpy(), y_oo))
                        rec_pp['obj_obj_ap'] = float(_binary_ap(d_oo_p.numpy(), y_oo))
                        rec_pp['obj_obj_pos_rate'] = float(y_oo.mean())
                    all_ps.append(d_oo_p.numpy())
                    all_py.append(y_oo)
                ps_c, py_c = np.concatenate(all_ps), np.concatenate(all_py)
                if 0 < py_c.sum() < len(py_c):
                    rec_pp['all_legal_auroc'] = float(_binary_auroc(ps_c, py_c))
                    rec_pp['all_legal_ap'] = float(_binary_ap(ps_c, py_c))
                m_rec['contact_pred_prox']['per_domain'][dom][h_tag] = rec_pp

                # Stratified evaluation using `ep_max` for graph models and `pred_prox` for non-graph models!
                dp_p_l, dp_t_l, dr_p_l, dr_t_l, ga_l, gb_l, ep_pair_l = [], [], [], [], [], [], []
                for bb in (1, 2):
                    vp = vs[:, 0] & vs[:, bb]
                    dp_p_l.append((pose_p[:, 0, h_idx, is_obj, :3] - pose_p[:, bb, h_idx, is_obj, :3])[vp])
                    dp_t_l.append((pose_t[:, 0, h_idx, is_obj, :3] - pose_t[:, bb, h_idx, is_obj, :3])[vp])
                    dr_p_l.append((pose_p[:, 0, h_idx, is_obj, 3:9] - pose_p[:, bb, h_idx, is_obj, 3:9])[vp])
                    dr_t_l.append((pose_t[:, 0, h_idx, is_obj, 3:9] - pose_t[:, bb, h_idx, is_obj, 3:9])[vp])
                    ga_l.append(gc_eo[:, 0][vp])
                    gb_l.append(gc_eo[:, bb][vp])
                    if has_native:
                        s_eo = ep_x[:, :, h_idx][:, :, is_obj][:, :, :, is_ee]
                        ep_pair_l.append(torch.stack([s_eo[:, 0][vp], s_eo[:, bb][vp]], dim=1))
                    else:
                        s0 = -torch.cdist(pose_p[:, 0, h_idx, is_obj, :3][vp], pose_p[:, 0, h_idx, is_ee, :3][vp])
                        sb = -torch.cdist(pose_p[:, bb, h_idx, is_obj, :3][vp], pose_p[:, bb, h_idx, is_ee, :3][vp])
                        ep_pair_l.append(torch.stack([s0, sb], dim=1))

                dp_p, dp_t = torch.cat(dp_p_l, dim=0), torch.cat(dp_t_l, dim=0)
                dr_p, dr_t = torch.cat(dr_p_l, dim=0), torch.cat(dr_t_l, dim=0)
                ga, gb = torch.cat(ga_l, dim=0), torch.cat(gb_l, dim=0)
                gc_pair = torch.stack([ga, gb], dim=1)
                ep_pair = torch.cat(ep_pair_l, dim=0)
                masks = _classify_pair_strata(ga, gb)
                m_rec['contact_switch_strata']['per_domain'][dom][h_tag] = {
                    sname: _compute_stratum_metrics(
                        dp_p[masks[sname]], dp_t[masks[sname]],
                        dr_p[masks[sname]], dr_t[masks[sname]],
                        ep_pair[masks[sname]], gc_pair[masks[sname]], phys_mul,
                    )
                    for sname in SUMMARY_STRATA
                }

        # Macro-average summaries
        edge_keys = (
            'ee_to_obj_auroc', 'ee_to_obj_ap', 'obj_to_ee_auroc', 'obj_to_ee_ap',
            'sym_ee_obj_auroc', 'sym_ee_obj_ap', 'obj_obj_sym_auroc', 'obj_obj_sym_ap',
            'all_legal_sym_auroc', 'all_legal_sym_ap', 'branch_rewire_acc',
            'exact_zero_ee_obj_frac', 'near_zero_1e4_ee_obj_frac',
        )
        prox_keys = ('ee_obj_auroc', 'ee_obj_ap', 'obj_obj_auroc', 'obj_obj_ap', 'all_legal_auroc', 'all_legal_ap')
        for h_tag in ('H1', 'H5'):
            if has_native:
                for ck_key in ('contact_native_mean', 'contact_native_max'):
                    s_d = {}
                    for ek in edge_keys:
                        vals = [m_rec[ck_key]['per_domain'][d][h_tag].get(ek) for d in OFFICIAL_DOMAINS_S54]
                        valid_v = [v for v in vals if v is not None and math.isfinite(float(v))]
                        s_d[ek] = float(np.mean(valid_v)) if valid_v else None
                        if ek in ('ee_to_obj_ap', 'obj_obj_sym_ap', 'all_legal_sym_ap'):
                            s_d[f'{ek}_n_valid_doms'] = len(valid_v)
                    m_rec[ck_key]['summary'][h_tag] = s_d

            m_rec['contact_pred_prox']['summary'][h_tag] = {
                pk: _safe_mean([m_rec['contact_pred_prox']['per_domain'][d][h_tag].get(pk) for d in OFFICIAL_DOMAINS_S54])
                for pk in prox_keys
            }
            m_rec['contact_switch_strata']['summary'][h_tag] = {}
            for sname in SUMMARY_STRATA:
                recs = [
                    m_rec['contact_switch_strata']['per_domain'][d][h_tag][sname]
                    for d in OFFICIAL_DOMAINS_S54
                    if m_rec['contact_switch_strata']['per_domain'][d][h_tag][sname].get('n_pairs', 0) > 0
                ]
                m_rec['contact_switch_strata']['summary'][h_tag][sname] = dict(
                    n_domains=len(recs),
                    total_pairs=int(sum(r['n_pairs'] for r in recs)),
                    pos_eff_r2=_safe_mean([r.get('pos_eff_r2') for r in recs]),
                    pos_eff_rmse_scaled=_safe_mean([r.get('pos_eff_rmse_scaled') for r in recs]),
                    false_trigger_rms_scaled=_safe_mean([r.get('false_trigger_rms_scaled') for r in recs]),
                    edge_auroc=_safe_mean([r.get('edge_auroc') for r in recs]),
                    edge_ap=_safe_mean([r.get('edge_ap') for r in recs]),
                )

        results['models'][mname] = m_rec
        ds1, ds5 = m_rec['dynamics_summary']['H1'], m_rec['dynamics_summary']['H5']
        sw1 = m_rec['contact_switch_strata']['summary']['H1']['any_contact_switch']['pos_eff_r2']
        if has_native:
            c1x = m_rec['contact_native_max']['summary']['H1']
            c1m = m_rec['contact_native_mean']['summary']['H1']
            print(
                f'[UNIFIED-CONTACT] {mname:28s} | H1/H5 PE={ds1["Passive_PosEff_R2"]*100:+6.2f}%/{ds5["Passive_PosEff_R2"]*100:+6.2f}% '
                f'Rot={ds1["Passive_RotEff_R2"]*100:+5.1f}% Sw={sw1*100:+6.2f}% | '
                f'Max EO AU/AP={c1x["ee_to_obj_auroc"]:.3f}/{c1x["ee_to_obj_ap"]:.3f} (Mean AP={c1m["ee_to_obj_ap"]:.3f}) '
                f'OO AU/AP={c1x["obj_obj_sym_auroc"]:.3f}/{c1x["obj_obj_sym_ap"]:.3f} '
                f'Exact0={c1x["exact_zero_ee_obj_frac"]:.3f}',
                flush=True,
            )
        else:
            p1 = m_rec['contact_pred_prox']['summary']['H1']
            print(
                f'[UNIFIED-CONTACT] {mname:28s} | H1/H5 PE={ds1["Passive_PosEff_R2"]*100:+6.2f}%/{ds5["Passive_PosEff_R2"]*100:+6.2f}% '
                f'Rot={ds1["Passive_RotEff_R2"]*100:+5.1f}% Sw={sw1*100:+6.2f}% | '
                f'PredProx EO AU/AP={p1["ee_obj_auroc"]:.3f}/{p1["ee_obj_ap"]:.3f} '
                f'OO AU/AP={p1["obj_obj_auroc"]:.3f}/{p1["obj_obj_ap"]:.3f}',
                flush=True,
            )

    RES_S65F.mkdir(parents=True, exist_ok=True)
    out_p = RES_S65F / out_name
    dump_strict_json(out_p, results)
    print(f'[SAVED] {out_p}', flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--models', nargs='*', default=None)
    ap.add_argument('--out-name', default='unified_contact_eval_s65f.json')
    args = ap.parse_args()
    run_unified_contact_eval_s65f(device=args.device, models_req=args.models, seed=args.seed, out_name=args.out_name)


if __name__ == '__main__':
    main()
