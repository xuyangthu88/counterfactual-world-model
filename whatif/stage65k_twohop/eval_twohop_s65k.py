"""Stage 65k: Comprehensive Two-Hop Causal Chain Directional Verification Evaluator (Seed 6501).

Evaluates 12 existing frozen models (4 WhatIf B1 + 3 Graph-Edge H5-Fix Baselines + 5 Stage 65i Repaired
Non-Graph Baselines; ZERO retraining, ZERO edits to active source files) across THREE tracks:

  - Track A (Natural Held-Out Multi-Split Audit):
      Reuses existing frozen held-out dual-object datasets (`ogbench_double` & `cw_stacking2` across
      `stage65_test`, `stage65g_test_phys_id`, `stage65g_test_phys_ood`). Transparently reports the full
      filtering cascade, sample counts, small-N / empty-set warnings, 2-hop `O_far` total effect prediction
      (`EE` never touches `O_far`), 1-hop `Null-O_far` false-trigger isolation, `O2_Effect_AUROC/AP`, and
      honest graph-edge asymmetry audits (NEVER fabricating directionality from undirected contact GT!).

  - Track B (Controlled Official-Simulator Substep-Ordered Billiard Two-Hop Interventional Suite):
      Evaluates all 12 models under the exact same black-box protocol on 64 physics-verified MuJoCo
      `ogbench_double` 2-hop chains (32 `EE->O1->O2` + 32 `EE->O2->O1`, strict substep precedence
      `s_first(EE, O_mid) < s_first(O_mid, O_far)`, ZERO direct `EE-O_far` contact at all 25 substeps,
      verified simulator `CDE*(EE->O_far | do(remove O_mid)) < 0.5 mm`) + 64 matched `1-Hop Null-O_far`
      controls + 64 paired `do(remove O_mid)` black-box input mediator-removal tests (`TE_hat`, `CDE_hat`,
      `NIE_hat`, mediation drop ratio)!

  - Track C (WhatIf Internal Substep Temporal Precedence & 5-Arm Directed Edge-Blocking Mediation):
      Read-only PyTorch forward hooks on `model.edge_gate` (ZERO source edits!) testing:
        1. 25-substep contact-gate temporal precedence (`s_hat(EE->O_mid) < s_hat(O_mid->O_far)`) and
           honest forward-vs-reverse edge symmetry (`e(O_mid->O_far)` vs `e(O_far->O_mid)`).
        2. 5 directed edge-blocking interventions:
             `none`, `block_EE_to_Ofar` (shortcut), `block_Omid_to_Ofar` (forward hop-2 ONLY),
             `block_Ofar_to_Omid` (reverse hop-2 ONLY), `block_EE_to_Omid` (hop-1).
"""
import argparse
import hashlib
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from whatif.effects.collect import ROOT
from whatif.stage59.official_envs_s59 import GOAL_TOL_PHYS_S59, official_obs_to_pure_graph_torch_s59
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.train_and_eval_s63 import _binary_ap, _binary_auroc, _r2_flat
from whatif.stage65.baselines_s65 import decode_jepa_rollout_s65
from whatif.stage65.graph_edge_baselines_s65 import BASELINE_BATCH_KEYS
from whatif.stage65d.ablation_tiers_s65d import AblationWhatIfV92Tier
from whatif.stage65d.aligned_baselines_s65d import RES_S65D
from whatif.stage65d.graph_edge_baselines_h5fix_s65d import (
    NCIIPaperSpecH5FixS65D,
    SPARTANPaperSpecH5FixS65D,
    StateAdaptedCJEPAH5FixS65D,
)
from whatif.stage65f.b1_ablations_s65f import load_b1_ablation_s65f
from whatif.stage65g.train_scale_phys_s65g import load_scale_arm_s65g
from whatif.stage65i_audit_ctrl.aligned_baselines_fix_s65i import rollout_cf_jepa_aligned_s65i
from whatif.stage65i_audit_ctrl.eval_aligned_baselines_s65i import (
    ALLOWED_PHYSICAL_GPUS,
    FORBIDDEN_PHYSICAL_GPUS,
    load_aligned_baseline_s65i,
    query_gpu_ecc_snapshot_s65i,
)

RES_S65K = ROOT / 'results/stage65k_twohop'
DUAL_OBJ_DOMAINS = ('ogbench_double', 'cw_stacking2')

MODEL_LIST_S65K = (
    # WhatIf B1 family (4 existing models)
    'b1_canon',
    'b1_no_dom_emb_hdrop',
    'b1_numerics_min',
    'b1_nodom_5xphys_20k',
    # Graph-edge H5-Fix baselines (3 existing models)
    'ncii_h5fix',
    'spartan_h5fix',
    'cjepa_h5fix',
    # Stage 65i aligned-fixed non-graph world-model baselines (5 existing models)
    'fork_s2_shared_fixed',
    'fork_h1_pairmix',
    'lewm_shared_fixed',
    'cf_shared_balanced_5k',
    'cf_official_k1_20k',
)

WHATIF_MODELS_S65K = (
    'b1_canon',
    'b1_no_dom_emb_hdrop',
    'b1_numerics_min',
    'b1_nodom_5xphys_20k',
)


def _now_sg() -> str:
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S +08')


def _safe_auroc_ap(scores: np.ndarray, labels: np.ndarray):
    if len(labels) == 0 or labels.sum() == 0 or labels.sum() == len(labels):
        return None, None
    return float(_binary_auroc(scores, labels)), float(_binary_ap(scores, labels))


def _dir_cosine(dp_pred: torch.Tensor, dp_true: torch.Tensor) -> float:
    """Mean cosine similarity on pairs with non-trivial ground-truth displacement."""
    if dp_pred.numel() == 0:
        return None
    n_p = dp_pred.norm(dim=-1)
    n_t = dp_true.norm(dim=-1)
    valid = n_t > 1e-6
    if not valid.any():
        return None
    dot = (dp_pred[valid] * dp_true[valid]).sum(dim=-1)
    cos = dot / (n_p[valid].clamp_min(1e-8) * n_t[valid])
    # If model predicts exactly zero vector, cosine is 0.0 (not NaN)
    cos = torch.where(n_p[valid] > 1e-8, cos, torch.zeros_like(cos))
    return float(cos.mean().item())


def _mag_ratio(dp_pred: torch.Tensor, dp_true: torch.Tensor) -> float:
    if dp_pred.numel() == 0:
        return None
    denom = float(dp_true.norm(dim=-1).mean().item())
    if denom < 1e-8:
        return None
    return float(dp_pred.norm(dim=-1).mean().item() / denom)


def _load_model_s65k(mname: str, dev: torch.device, seed: int = 6501):
    """Load any of the 12 frozen models cleanly without mutating checkpoints."""
    if mname == 'b1_canon':
        p = RES_S65D / 'wm_s65d_tierB1_no_eng_geom_no_inv.pt'
        ck = torch.load(p, map_location='cpu', weights_only=False)
        m = AblationWhatIfV92Tier(**ck['model_cfg']).to(dev)
        m.load_state_dict(ck['state_dict'], strict=True)
        m.eval()
        return dict(kind='whatif', model=m, ckpt_path=str(p), n_params=int(ck['n_params']), has_graph=True)

    if mname in ('b1_no_dom_emb_hdrop', 'b1_numerics_min'):
        m, ck = load_b1_ablation_s65f(mname, dev, seed=seed)
        return dict(kind='whatif', model=m, ckpt_path=f'results/stage65f/checkpoints/wm_s65f_{mname}_s{seed}.pt', n_params=int(ck['n_params']), has_graph=True)

    if mname == 'b1_nodom_5xphys_20k':
        m, ck = load_scale_arm_s65g(mname, dev, seed=seed)
        return dict(kind='whatif', model=m, ckpt_path=f'results/stage65g/checkpoints/wm_s65g_{mname}_s{seed}.pt', n_params=int(ck['n_params']), has_graph=True)

    edge_specs = {
        'ncii_h5fix': ('edge_bl_ncii_h5fix_s65d.pt', NCIIPaperSpecH5FixS65D, dict(hidden=512), 'ncii_direct'),
        'spartan_h5fix': ('edge_bl_spartan_h5fix_s65d.pt', SPARTANPaperSpecH5FixS65D, dict(d_model=512, n_layers=3, n_heads=4, mlp_dim=512, dense_only=False), 'spartan'),
        'cjepa_h5fix': ('edge_bl_cjepa_h5fix_s65d.pt', StateAdaptedCJEPAH5FixS65D, dict(slot_dim=192, depth=6, heads=8, mlp_dim=768), 'cjepa_mask_cf'),
    }
    if mname in edge_specs:
        fname, cls, kwargs, h5kind = edge_specs[mname]
        p = RES_S65D / fname
        ck = torch.load(p, map_location='cpu', weights_only=False)
        m = cls(ck['stats'], **kwargs).to(dev)
        m.load_state_dict(ck['state_dict'], strict=True)
        m.eval()
        return dict(kind='h5fix', h5kind=h5kind, model=m, ckpt_path=str(p), n_params=int(sum(x.numel() for x in m.parameters())), has_graph=True)

    if mname in ('fork_s2_shared_fixed', 'fork_h1_pairmix', 'lewm_shared_fixed', 'cf_shared_balanced_5k', 'cf_official_k1_20k'):
        m, rd, ck, spec, ck_p, _ = load_aligned_baseline_s65i(mname, seed=seed, device=str(dev))
        return dict(kind=spec.family, model=m, readout=rd, ckpt_path=str(ck_p), n_params=int(ck['n_params']), has_graph=False)

    raise ValueError(f'Unknown model {mname}')


@torch.no_grad()
def _predict_dataset_single_dom(bundle: dict, dom: str, d: dict, dev: torch.device, bs: int = 32):
    """Run unified forward prediction returning `pose: (N, K, H, 7, 18)` and optional `ep_mean / ep_max: (N, K, H, 7, 7)`."""
    kind = bundle['kind']
    m = bundle['model']
    n = int(len(d['domain_id']))
    poses, epm_l, epx_l = [], [], []

    for lo in range(0, n, bs):
        hi = min(n, lo + bs)
        if kind == 'whatif':
            skip_keys = {'gt_contact_fut', 'gt_contact_sub', 'ep_seed', 'ep_step', 'phys_params',
                         'mid_slot', 'far_slot', 'is_null_ctrl', 's_first_eo1', 's_first_oo',
                         'min_ee_ofar_mm', 'te_o1_mm', 'te_o2_mm', 'cde_o2_no_o1_mm', 'target_idx'}
            b = {k: v[lo:hi].to(dev) for k, v in d.items() if torch.is_tensor(v) and k not in skip_keys}
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                out = m.forward_batch(b, gate_soft=0.25, gate_warmup=False, return_inv=False)
            poses.append(out['pose'].float().cpu())
            epm_l.append(out['e_prob'].float().cpu())
            epx_l.append((out['e_prob_max'] if 'e_prob_max' in out else out['e_prob']).float().cpu())
        elif kind == 'h5fix':
            b = {k: d[k][lo:hi].to(dev) for k in BASELINE_BATCH_KEYS}
            h5k = bundle['h5kind']
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                if h5k == 'cjepa_mask_cf':
                    res = m.rollout_open_loop(b, compute_mask_cf=True)
                    e_t = res['edge_mask_cf']
                elif h5k == 'ncii_direct':
                    res = m.rollout_open_loop(b)
                    e_t = res['edge_direct_null']
                else:
                    res = m.rollout_open_loop(b)
                    e_t = res['edge']
            poses.append(res['pose'].float().cpu())
            epm_l.append(e_t.float().cpu())
            epx_l.append(e_t.float().cpu())
        elif kind in ('lewm', 'fork_jepa'):
            rd = bundle['readout']
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                dec = decode_jepa_rollout_s65(
                    m, rd,
                    d['obs_hist'][lo:hi].to(dev),
                    d['act_hist_raw'][lo:hi].to(dev),
                    d['a_raw_seq'][lo:hi].to(dev),
                    d['obs_mask'][lo:hi].to(dev),
                    d['domain_id'][lo:hi].to(dev),
                    hist_valid=d['hist_valid'][lo:hi].to(dev),
                )
            xp, _ = official_obs_to_pure_graph_torch_s59(dom, dec['obs_seq'].float())
            poses.append(xp.cpu())
        elif kind == 'cf_jepa':
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                out = rollout_cf_jepa_aligned_s65i(
                    m,
                    d['obs_hist'][lo:hi].to(dev),
                    d['act_hist_raw'][lo:hi].to(dev),
                    d['a_raw_seq'][lo:hi].to(dev),
                    d['obs_mask'][lo:hi].to(dev),
                    d['domain_id'][lo:hi].to(dev),
                    mode='prospective',
                    obs_fut_b0_h1=None,
                    hist_valid=d['hist_valid'][lo:hi].to(dev),
                )
            xp, _ = official_obs_to_pure_graph_torch_s59(dom, out['obs_seq'].float())
            poses.append(xp.cpu())
        else:
            raise ValueError(kind)

    pose_all = torch.cat(poses, dim=0)
    ep_mean = torch.cat(epm_l, dim=0) if epm_l else None
    ep_max = torch.cat(epx_l, dim=0) if epx_l else None
    return dict(pose=pose_all, ep_mean=ep_mean, ep_max=ep_max)


# =============================================================================
# Track A: Natural Held-Out Multi-Split Two-Hop Extraction & Evaluation
# =============================================================================

def _extract_trackA_subsets(dom: str, d: dict):
    """Transparent filtering cascade for natural dual-object 2-hop chains (`EE->O_mid->O_far`, `!EE-O_far`)."""
    role = d['role'][0]
    obj_slots = torch.where(role[:, 0] > 0.5)[0].tolist()
    ee_slots = torch.where(role[:, 1] > 0.5)[0].tolist()
    assert len(obj_slots) == 2, f'{dom}: expected 2 passive objects, got {obj_slots}'
    scale_mm = float(GOAL_TOL_PHYS_S59[dom]['scale_to_phys']) * 1000.0

    gc = d['gt_contact_fut'] > 0.5  # (N, 3, 5, 7, 7)
    vs = d['valid_step_fut'] > 0.5  # (N, 3, 5)
    ent = d['ent_fut'].float()       # (N, 3, 5, 7, 18)
    n_roots = int(vs.shape[0])

    c_eo = [gc[:, :, :, obj_slots[k]][:, :, :, ee_slots].any(dim=-1) & vs for k in range(2)]  # list of (N, 3, 5)
    c_oo = gc[:, :, :, obj_slots[0], obj_slots[1]] & vs  # (N, 3, 5)

    cascade = dict(
        domain=dom,
        obj_slots=obj_slots,
        ee_slots=ee_slots,
        scale_mm_per_unit=scale_mm,
        n_roots=n_roots,
        total_dir_branch_pairs=n_roots * 3 * 2,
        valid_h5_dir_pairs=0,
        l1_no_direct_ee_ofar=0,
        l2_chain_precedence_le=0,
        l2_chain_precedence_strict_lt=0,
        l3_active_2hop_ge_2mm=0,
        l3_active_2hop_ge_5mm=0,
        l3_active_2hop_strict_lt_ge_5mm=0,
        l3_o1_to_o2_ge_5mm=0,
        l3_o2_to_o1_ge_5mm=0,
        null_1hop_ctrl_count=0,
        empty_warnings=[],
    )

    active_5mm = []
    active_2mm = []
    null_ctrl = []
    active_branches = []  # unique (n, b, mid_slot, far_slot, h_eo, h_oo) for graph-edge audit!
    seen_br = set()

    for n in range(n_roots):
        for mid_k, far_k in ((0, 1), (1, 0)):
            mid_s, far_s = obj_slots[mid_k], obj_slots[far_k]
            c_m = c_eo[mid_k][n]  # (3, 5)
            c_f = c_eo[far_k][n]  # (3, 5)
            c_o = c_oo[n]         # (3, 5)

            for b1, b2 in ((0, 1), (0, 2), (1, 2)):
                if not (vs[n, b1, 4] and vs[n, b2, 4]):
                    continue
                cascade['valid_h5_dir_pairs'] += 1
                # Level 1: ZERO direct EE <-> O_far contact in EITHER branch across all 5 blocks!
                if c_f[b1].any() or c_f[b2].any():
                    continue
                cascade['l1_no_direct_ee_ofar'] += 1

                # True interventional displacements across H=5 blocks (in mm)
                dp_mid_h = (ent[n, b1, :, mid_s, :3] - ent[n, b2, :, mid_s, :3]).norm(dim=-1) * scale_mm
                dp_far_h = (ent[n, b1, :, far_s, :3] - ent[n, b2, :, far_s, :3]).norm(dim=-1) * scale_mm
                h_peak_far = int(torch.argmax(dp_far_h).item())
                dp_mid_max = float(dp_mid_h.max().item())
                dp_far_max = float(dp_far_h[h_peak_far].item())

                def _branch_chain(b):
                    if c_m[b].any() and c_o[b].any():
                        he = int(torch.where(c_m[b])[0][0].item())
                        ho = int(torch.where(c_o[b])[0][0].item())
                        return (he <= ho), (he < ho), he, ho
                    return False, False, -1, -1

                le1, lt1, he1, ho1 = _branch_chain(b1)
                le2, lt2, he2, ho2 = _branch_chain(b2)
                if le1 or le2:
                    cascade['l2_chain_precedence_le'] += 1
                    is_lt = bool(lt1 or lt2)
                    if is_lt:
                        cascade['l2_chain_precedence_strict_lt'] += 1
                    item = dict(
                        n=n, b1=b1, b2=b2, mid_s=mid_s, far_s=far_s,
                        h_eval=h_peak_far, dp_mid_mm=dp_mid_max, dp_far_mm=dp_far_max,
                        strict_lt=is_lt,
                    )
                    if dp_far_max >= 2.0:
                        cascade['l3_active_2hop_ge_2mm'] += 1
                        active_2mm.append(item)
                    if dp_far_max >= 5.0:
                        cascade['l3_active_2hop_ge_5mm'] += 1
                        if is_lt:
                            cascade['l3_active_2hop_strict_lt_ge_5mm'] += 1
                        if mid_k == 0:
                            cascade['l3_o1_to_o2_ge_5mm'] += 1
                        else:
                            cascade['l3_o2_to_o1_ge_5mm'] += 1
                        active_5mm.append(item)
                        for b_act, ok_b, he_b, ho_b in ((b1, le1, he1, ho1), (b2, le2, he2, ho2)):
                            if ok_b and (n, b_act, mid_s, far_s) not in seen_br:
                                seen_br.add((n, b_act, mid_s, far_s))
                                active_branches.append(dict(n=n, b=b_act, mid_s=mid_s, far_s=far_s, h_eo=he_b, h_oo=ho_b))
                elif (c_m[b1].any() or c_m[b2].any()) and (not c_o[b1].any()) and (not c_o[b2].any()):
                    if dp_mid_max >= 5.0 and dp_far_max < 2.0:
                        cascade['null_1hop_ctrl_count'] += 1
                        null_ctrl.append(dict(
                            n=n, b1=b1, b2=b2, mid_s=mid_s, far_s=far_s,
                            h_eval=4, dp_mid_mm=dp_mid_max, dp_far_mm=dp_far_max,
                        ))

    if len(active_5mm) == 0:
        cascade['empty_warnings'].append('EMPTY_SET: zero active 2-hop pairs with dp_far >= 5mm')
    elif len(active_5mm) < 10:
        cascade['empty_warnings'].append(f'SMALL_N_WARNING: only {len(active_5mm)} active 2-hop pairs >= 5mm')
    if cascade['l3_active_2hop_strict_lt_ge_5mm'] == 0:
        cascade['empty_warnings'].append('EMPTY_STRICT_LT: zero pairs with strictly h_eo < h_oo and dp_far >= 5mm')

    return cascade, active_5mm, active_2mm, null_ctrl, active_branches


def _score_trackA_model(dom: str, d: dict, pred: dict, active_5mm: list, null_ctrl: list, active_branches: list):
    scale_mm = float(GOAL_TOL_PHYS_S59[dom]['scale_to_phys']) * 1000.0
    role = d['role'][0]
    ee_slots = torch.where(role[:, 1] > 0.5)[0].tolist()
    ent_t = d['ent_fut'].float()
    pose_p = pred['pose'].float()

    def _collect_vecs(items):
        p_o1, t_o1, p_o2, t_o2, mag_o2_p = [], [], [], [], []
        for it in items:
            n, b1, b2, ms, fs, he = it['n'], it['b1'], it['b2'], it['mid_s'], it['far_s'], it['h_eval']
            # Evaluate at both h_eval (peak O2 effect block) and H5 endpoint; primary = h_eval!
            dp1_p = (pose_p[n, b1, he, ms, :3] - pose_p[n, b2, he, ms, :3]) * scale_mm
            dp1_t = (ent_t[n, b1, he, ms, :3] - ent_t[n, b2, he, ms, :3]) * scale_mm
            dp2_p = (pose_p[n, b1, he, fs, :3] - pose_p[n, b2, he, fs, :3]) * scale_mm
            dp2_t = (ent_t[n, b1, he, fs, :3] - ent_t[n, b2, he, fs, :3]) * scale_mm
            # Max predicted O2 effect magnitude over H=1..5 for effect detection AUROC/AP
            m2_max = float((pose_p[n, b1, :, fs, :3] - pose_p[n, b2, :, fs, :3]).norm(dim=-1).max().item()) * scale_mm
            p_o1.append(dp1_p); t_o1.append(dp1_t)
            p_o2.append(dp2_p); t_o2.append(dp2_t)
            mag_o2_p.append(m2_max)
        if not items:
            empty = torch.zeros((0, 3))
            return empty, empty, empty, empty, np.zeros((0,), dtype=np.float32)
        return (
            torch.stack(p_o1), torch.stack(t_o1),
            torch.stack(p_o2), torch.stack(t_o2),
            np.asarray(mag_o2_p, dtype=np.float32),
        )

    p1_a, t1_a, p2_a, t2_a, m2_a = _collect_vecs(active_5mm)
    p1_n, t1_n, p2_n, t2_n, m2_n = _collect_vecs(null_ctrl)

    rec = dict(n_active_5mm=len(active_5mm), n_null_ctrl=len(null_ctrl))
    if len(active_5mm) > 0:
        rec.update(dict(
            o2_eff_r2=float(_r2_flat(p2_a, t2_a)),
            o2_eff_rmse_mm=float((p2_a - t2_a).pow(2).mean().sqrt().item()),
            o2_eff_vec_err_mm=float((p2_a - t2_a).norm(dim=-1).mean().item()),
            o2_true_mag_mm=float(t2_a.norm(dim=-1).mean().item()),
            o2_pred_mag_mm=float(p2_a.norm(dim=-1).mean().item()),
            o2_dir_cos=_dir_cosine(p2_a, t2_a),
            o2_mag_ratio=_mag_ratio(p2_a, t2_a),
            o1_eff_r2=float(_r2_flat(p1_a, t1_a)),
            o1_eff_rmse_mm=float((p1_a - t1_a).pow(2).mean().sqrt().item()),
        ))
    else:
        rec['o2_eff_r2'] = None

    if len(null_ctrl) > 0:
        rec.update(dict(
            null_o2_false_trigger_rmse_mm=float((p2_n - t2_n).pow(2).mean().sqrt().item()),
            null_o2_pred_mag_mean_mm=float(m2_n.mean()),
            null_o1_eff_r2=float(_r2_flat(p1_n, t1_n)),
        ))

    if len(active_5mm) > 0 and len(null_ctrl) > 0:
        s_det = np.concatenate([m2_a, m2_n], axis=0)
        y_det = np.concatenate([np.ones(len(m2_a)), np.zeros(len(m2_n))], axis=0)
        au, ap = _safe_auroc_ap(s_det, y_det)
        rec['o2_effect_detect_auroc'] = au
        rec['o2_effect_detect_ap'] = ap

    # Graph-edge audit (ONLY for models with native graph edges; honest forward vs reverse reporting!)
    ep = pred.get('ep_max')
    if ep is not None and len(active_branches) > 0:
        e_eo1, e_eo2, e_fwd, e_rev = [], [], [], []
        for br in active_branches:
            n, b, ms, fs = br['n'], br['b'], br['mid_s'], br['far_s']
            # Max over H=5 blocks on active branch (convention: ep[:, tgt, src] = src -> tgt)
            e_m = ep[n, b].amax(dim=0)  # (7, 7)
            e_eo1.append(float(e_m[ms, ee_slots].max().item()))
            e_eo2.append(float(e_m[fs, ee_slots].max().item()))
            e_fwd.append(float(e_m[fs, ms].item()))  # O_mid -> O_far (tgt=fs, src=ms)
            e_rev.append(float(e_m[ms, fs].item()))  # O_far -> O_mid (tgt=ms, src=fs)
        e_eo1 = np.asarray(e_eo1); e_eo2 = np.asarray(e_eo2)
        e_fwd = np.asarray(e_fwd); e_rev = np.asarray(e_rev)
        rec['graph_edge_audit'] = dict(
            n_active_branches=len(active_branches),
            e_ee_to_omid_mean=float(e_eo1.mean()),
            e_ee_to_ofar_shortcut_mean=float(e_eo2.mean()),
            e_omid_to_ofar_fwd_mean=float(e_fwd.mean()),
            e_ofar_to_omid_rev_mean=float(e_rev.mean()),
            direct_vs_shortcut_gap=float((e_eo1 - e_eo2).mean()),
            oo_fwd_minus_rev_mean=float((e_fwd - e_rev).mean()),
            oo_fwd_gt_rev_frac=float((e_fwd > e_rev + 1e-4).mean()),
            oo_near_symmetric_frac=float((np.abs(e_fwd - e_rev) <= 0.05).mean()),
            direct_vs_shortcut_auroc=_safe_auroc_ap(
                np.concatenate([e_eo1, e_eo2]),
                np.concatenate([np.ones(len(e_eo1)), np.zeros(len(e_eo2))]),
            )[0],
        )
    return rec


# =============================================================================
# Track B: Controlled Billiard Suite Evaluation (ALL 12 Models, Same Protocol)
# =============================================================================

def _score_trackB_model(ds_act: dict, ds_nm: dict, ds_null: dict, p_act: dict, p_nm: dict, p_null: dict):
    """Unified black-box 2-hop evaluation + input mediator-removal `do(remove O_mid)` mediation check."""
    scale_mm = float(GOAL_TOL_PHYS_S59['ogbench_double']['scale_to_phys']) * 1000.0
    n_act = int(len(ds_act['domain_id']))
    n_null = int(len(ds_null['domain_id']))

    def _extract_pair01(ds, pred_pose):
        # Pair (b0=push, b1=hold) at final H5 AND peak-effect block per scene!
        ent_t = ds['ent_fut'].float()
        p_o1_end, t_o1_end, p_o2_end, t_o2_end = [], [], [], []
        p_o2_max_l, t_o2_max_l = [], []
        p_o1_h1_l, p_o2_h1_l = [], []
        for i in range(int(len(ds['domain_id']))):
            ms = int(ds['mid_slot'][i].item())
            fs = int(ds['far_slot'][i].item())
            # Endpoint H5 (h=4)
            p_o1_end.append((pred_pose[i, 0, 4, ms, :3] - pred_pose[i, 1, 4, ms, :3]) * scale_mm)
            t_o1_end.append((ent_t[i, 0, 4, ms, :3] - ent_t[i, 1, 4, ms, :3]) * scale_mm)
            p_o2_end.append((pred_pose[i, 0, 4, fs, :3] - pred_pose[i, 1, 4, fs, :3]) * scale_mm)
            t_o2_end.append((ent_t[i, 0, 4, fs, :3] - ent_t[i, 1, 4, fs, :3]) * scale_mm)
            # Max magnitude across H=1..5
            p_o2_max_l.append(float((pred_pose[i, 0, :, fs, :3] - pred_pose[i, 1, :, fs, :3]).norm(dim=-1).max().item()) * scale_mm)
            t_o2_max_l.append(float((ent_t[i, 0, :, fs, :3] - ent_t[i, 1, :, fs, :3]).norm(dim=-1).max().item()) * scale_mm)
            # H1 magnitude (temporal sanity: O1 moves earlier than O2!)
            p_o1_h1_l.append(float((pred_pose[i, 0, 0, ms, :3] - pred_pose[i, 1, 0, ms, :3]).norm().item()) * scale_mm)
            p_o2_h1_l.append(float((pred_pose[i, 0, 0, fs, :3] - pred_pose[i, 1, 0, fs, :3]).norm().item()) * scale_mm)
        return (
            torch.stack(p_o1_end), torch.stack(t_o1_end),
            torch.stack(p_o2_end), torch.stack(t_o2_end),
            np.asarray(p_o2_max_l, dtype=np.float32), np.asarray(t_o2_max_l, dtype=np.float32),
            np.asarray(p_o1_h1_l, dtype=np.float32), np.asarray(p_o2_h1_l, dtype=np.float32),
        )

    p1_a, t1_a, p2_a, t2_a, te_hat_max, te_true_max, p1_h1, p2_h1 = _extract_pair01(ds_act, p_act['pose'].float())
    _, _, p2_nm, t2_nm, cde_hat_max, cde_true_max, _, _ = _extract_pair01(ds_nm, p_nm['pose'].float())
    p1_nl, t1_nl, p2_nl, t2_nl, nl_hat_max, _, _, _ = _extract_pair01(ds_null, p_null['pose'].float())

    # Role-flip split (`O1->O2` vs `O2->O1`)
    is_12 = (ds_act['mid_slot'] == 1)
    is_21 = (ds_act['mid_slot'] == 2)

    # Effect detection (64 Active vs 64 Null-O2)
    au_det, ap_det = _safe_auroc_ap(
        np.concatenate([te_hat_max, nl_hat_max]),
        np.concatenate([np.ones(n_act), np.zeros(n_null)]),
    )

    # Black-box input mediator removal (`do(remove O_mid)`): TE_hat vs CDE_hat
    te_hat_mean = float(te_hat_max.mean())
    cde_hat_mean = float(cde_hat_max.mean())
    nie_hat_mean = float(te_hat_mean - cde_hat_mean)
    med_drop_ratio = float(nie_hat_mean / max(te_hat_mean, 1e-6))

    rec = dict(
        n_active=n_act,
        n_null=n_null,
        # 2-Hop Far Object (`O_far`, ZERO direct EE-O_far contact!)
        o2_h5_eff_r2=float(_r2_flat(p2_a, t2_a)),
        o2_h5_eff_rmse_mm=float((p2_a - t2_a).pow(2).mean().sqrt().item()),
        o2_h5_vec_err_mm=float((p2_a - t2_a).norm(dim=-1).mean().item()),
        o2_h5_true_mag_mm=float(t2_a.norm(dim=-1).mean().item()),
        o2_h5_pred_mag_mm=float(p2_a.norm(dim=-1).mean().item()),
        o2_h5_dir_cos=_dir_cosine(p2_a, t2_a),
        o2_h5_mag_ratio=_mag_ratio(p2_a, t2_a),
        # Role-flip breakdown (O1->O2 vs O2->O1)
        o2_r2_dir_o1_to_o2=float(_r2_flat(p2_a[is_12], t2_a[is_12])),
        o2_r2_dir_o2_to_o1=float(_r2_flat(p2_a[is_21], t2_a[is_21])),
        # 1-Hop Mediator (`O_mid`)
        o1_h5_eff_r2=float(_r2_flat(p1_a, t1_a)),
        o1_h5_eff_rmse_mm=float((p1_a - t1_a).pow(2).mean().sqrt().item()),
        o1_h5_dir_cos=_dir_cosine(p1_a, t1_a),
        # Null-O2 Control (1-Hop Only, NO O1-O2 contact)
        null_o2_false_trigger_rmse_mm=float((p2_nl - t2_nl).pow(2).mean().sqrt().item()),
        null_o2_pred_max_mean_mm=float(nl_hat_max.mean()),
        null_o1_h5_eff_r2=float(_r2_flat(p1_nl, t1_nl)),
        # 2-Hop Effect Detection (Active vs Null-O2)
        o2_effect_detect_auroc=au_det,
        o2_effect_detect_ap=ap_det,
        # Black-Box Input Mediator Removal (`do(remove O_mid)`)
        mediator_removal_blackbox=dict(
            true_te_o2_mm=float(te_true_max.mean()),
            true_cde_o2_no_omid_mm=float(cde_true_max.mean()),
            pred_te_o2_mm=te_hat_mean,
            pred_cde_o2_no_omid_mm=cde_hat_mean,
            pred_nie_o2_mm=nie_hat_mean,
            mediation_drop_ratio=med_drop_ratio,
            cde_false_leak_rmse_mm=float((p2_nm - t2_nm).pow(2).mean().sqrt().item()),
        ),
    )

    # Graph-edge audit on Track B (for all 7 graph models)
    ep_a = p_act.get('ep_max')
    ep_n = p_null.get('ep_max')
    if ep_a is not None:
        e_eo1, e_eo2, e_fwd, e_rev = [], [], [], []
        e_nl_eo1, e_nl_eo2, e_nl_oo = [], [], []
        for i in range(n_act):
            ms = int(ds_act['mid_slot'][i].item())
            fs = int(ds_act['far_slot'][i].item())
            em = ep_a[i, 0].amax(dim=0)  # push branch max over H=5
            e_eo1.append(float(em[ms, 0].item()))
            e_eo2.append(float(em[fs, 0].item()))
            e_fwd.append(float(em[fs, ms].item()))
            e_rev.append(float(em[ms, fs].item()))
        for i in range(n_null):
            ms = int(ds_null['mid_slot'][i].item())
            fs = int(ds_null['far_slot'][i].item())
            em = ep_n[i, 0].amax(dim=0)
            e_nl_eo1.append(float(em[ms, 0].item()))
            e_nl_eo2.append(float(em[fs, 0].item()))
            e_nl_oo.append(float(em[fs, ms].item()))

        e_eo1 = np.asarray(e_eo1); e_eo2 = np.asarray(e_eo2)
        e_fwd = np.asarray(e_fwd); e_rev = np.asarray(e_rev)
        e_nl_oo = np.asarray(e_nl_oo)
        au_dir, ap_dir = _safe_auroc_ap(
            np.concatenate([e_eo1, e_eo2]),
            np.concatenate([np.ones(n_act), np.zeros(n_act)]),
        )
        au_oo, ap_oo = _safe_auroc_ap(
            np.concatenate([e_fwd, e_nl_oo]),
            np.concatenate([np.ones(n_act), np.zeros(n_null)]),
        )
        rec['graph_edge_audit'] = dict(
            e_ee_to_omid_mean=float(e_eo1.mean()),
            e_ee_to_ofar_shortcut_mean=float(e_eo2.mean()),
            e_omid_to_ofar_fwd_mean=float(e_fwd.mean()),
            e_ofar_to_omid_rev_mean=float(e_rev.mean()),
            e_null_omid_to_ofar_mean=float(e_nl_oo.mean()),
            direct_vs_shortcut_gap=float((e_eo1 - e_eo2).mean()),
            direct_vs_shortcut_auroc=au_dir,
            direct_vs_shortcut_ap=ap_dir,
            oo_active_vs_null_auroc=au_oo,
            oo_active_vs_null_ap=ap_oo,
            oo_fwd_minus_rev_mean=float((e_fwd - e_rev).mean()),
            oo_fwd_gt_rev_frac=float((e_fwd > e_rev + 1e-4).mean()),
            oo_near_symmetric_0p05_frac=float((np.abs(e_fwd - e_rev) <= 0.05).mean()),
        )
    return rec


# =============================================================================
# Track C: WhatIf Internal Substep Temporal Precedence & 5-Arm Directed Edge Blocking
# =============================================================================

@torch.no_grad()
def _run_whatif_edge_hook_eval(model, ds_act: dict, dev: torch.device, dom: str = 'ogbench_double'):
    """Read-only PyTorch forward hook on `model.edge_gate` (ZERO edits to model files!):
      1. Extracts 25-substep contact gate trajectories (max across 2 hops per substep) on `push` branch.
      2. Runs 5 exact directed edge-blocking interventions:
           `none`, `block_EE_to_Ofar`, `block_Omid_to_Ofar` (FWD ONLY),
           `block_Ofar_to_Omid` (REV ONLY), `block_EE_to_Omid` (HOP-1).
    """
    model.eval()
    scale_mm = float(GOAL_TOL_PHYS_S59[dom]['scale_to_phys']) * 1000.0
    n_tot = int(len(ds_act['domain_id']))
    skip_keys = {'gt_contact_fut', 'gt_contact_sub', 'ep_seed', 'ep_step', 'phys_params',
                 'mid_slot', 'far_slot', 'is_null_ctrl', 's_first_eo1', 's_first_oo',
                 'min_ee_ofar_mm', 'te_o1_mm', 'te_o2_mm', 'cde_o2_no_o1_mm', 'target_idx'}
    is_simple = bool(getattr(model, 'simple_gate', False))
    simple_tau = float(getattr(model, 'simple_gate_thresh', 0.05))
    role0 = ds_act['role'][0]
    ee_slots = torch.where(role0[:, 1] > 0.5)[0].tolist()

    def _gate_from_logits(logits: torch.Tensor) -> torch.Tensor:
        # Mirrors exact B1 gate formula in `ablation_tiers_s65d.py:870` & `b1_ablations_s65f.py:806`
        lg = logits.squeeze(-1).float()
        if is_simple:
            gs = torch.sigmoid(lg)
            return F.relu(gs - simple_tau) / max(1e-6, 1.0 - simple_tau)
        raw_c = 12.0 * torch.tanh(lg / 12.0)
        g_sig = torch.sigmoid(raw_c)
        g_hard = (F.relu(g_sig - 0.015) / (1.0 - 0.015)).clamp(0.0, 1.0)
        g_raw = 0.25 * g_sig + 0.75 * g_hard
        return g_raw * (g_raw > 1e-5).to(g_raw.dtype)

    interventions = ('none', 'block_EE_to_Ofar', 'block_Omid_to_Ofar', 'block_Ofar_to_Omid', 'block_EE_to_Omid')
    interv_results = {}
    substep_trajs = None

    for mode in interventions:
        poses = []
        ep_max_all = []
        sub_list = []

        for lo in range(0, n_tot, 16):
            hi = min(n_tot, lo + 16)
            bs_cur = hi - lo
            b = {k: v[lo:hi].to(dev) for k, v in ds_act.items() if torch.is_tensor(v) and k not in skip_keys}
            k_cnt = int(b['a_node_seq'].shape[1])
            ms_b = ds_act['mid_slot'][lo:hi].tolist()
            fs_b = ds_act['far_slot'][lo:hi].tolist()

            # Build per-item boolean mask `(BK, 7, 7)` of blocked directed edges `(tgt, src)`
            block_mask = None
            if mode != 'none':
                bm = torch.zeros((bs_cur, k_cnt, 7, 7), dtype=torch.bool, device=dev)
                for bi in range(bs_cur):
                    ms, fs = int(ms_b[bi]), int(fs_b[bi])
                    if mode == 'block_EE_to_Ofar':
                        for es in ee_slots:
                            bm[bi, :, fs, es] = True
                    elif mode == 'block_Omid_to_Ofar':
                        bm[bi, :, fs, ms] = True
                    elif mode == 'block_Ofar_to_Omid':
                        bm[bi, :, ms, fs] = True
                    elif mode == 'block_EE_to_Omid':
                        for es in ee_slots:
                            bm[bi, :, ms, es] = True
                block_mask = bm.reshape(bs_cur * k_cnt, 7, 7, 1)

            captured = []

            def _hook(_mod, _inp, out_t):
                if mode == 'none':
                    # Capture exact substep gate probabilities on push branch (k=0)
                    gp = _gate_from_logits(out_t.detach()).reshape(bs_cur, k_cnt, 7, 7)[:, 0].cpu()
                    captured.append(gp)
                    return out_t
                return out_t.masked_fill(block_mask, -1e9)

            handle = model.edge_gate.register_forward_hook(_hook)
            try:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    out = model.forward_batch(b, gate_soft=0.25, gate_warmup=False, return_inv=False)
            finally:
                handle.remove()

            poses.append(out['pose'].float().cpu())
            ep_max_all.append((out['e_prob_max'] if 'e_prob_max' in out else out['e_prob']).float().cpu())
            if mode == 'none':
                # 5 blocks * 5 substeps * 2 hops = 50 hook calls -> (bs_cur, 25, 2, 7, 7) -> max over 2 hops -> (bs_cur, 25, 7, 7)
                assert len(captured) == 50, f'Expected 50 edge_gate calls, got {len(captured)}'
                st_t = torch.stack(captured, dim=1).reshape(bs_cur, 25, 2, 7, 7).amax(dim=2)
                sub_list.append(st_t)

        pose_m = torch.cat(poses, dim=0)
        epm_m = torch.cat(ep_max_all, dim=0)
        if mode == 'none':
            substep_trajs = torch.cat(sub_list, dim=0)  # (N, 25, 7, 7)

        # Sanity verification that blocked directed edge is EXACTLY 0.0 in e_prob_max!
        ent_t = ds_act['ent_fut'].float()
        p1_l, t1_l, p2_l, t2_l = [], [], [], []
        blocked_max_val = 0.0
        unblocked_opp_mean = []
        for i in range(n_tot):
            ms = int(ds_act['mid_slot'][i].item())
            fs = int(ds_act['far_slot'][i].item())
            p1_l.append((pose_m[i, 0, 4, ms, :3] - pose_m[i, 1, 4, ms, :3]) * scale_mm)
            t1_l.append((ent_t[i, 0, 4, ms, :3] - ent_t[i, 1, 4, ms, :3]) * scale_mm)
            p2_l.append((pose_m[i, 0, 4, fs, :3] - pose_m[i, 1, 4, fs, :3]) * scale_mm)
            t2_l.append((ent_t[i, 0, 4, fs, :3] - ent_t[i, 1, 4, fs, :3]) * scale_mm)
            em = epm_m[i, 0].amax(dim=0)
            if mode == 'block_EE_to_Ofar':
                blocked_max_val = max(blocked_max_val, float(em[fs, ee_slots].max().item()))
            elif mode == 'block_Omid_to_Ofar':
                blocked_max_val = max(blocked_max_val, float(em[fs, ms].item()))
                unblocked_opp_mean.append(float(em[ms, fs].item()))
            elif mode == 'block_Ofar_to_Omid':
                blocked_max_val = max(blocked_max_val, float(em[ms, fs].item()))
                unblocked_opp_mean.append(float(em[fs, ms].item()))
            elif mode == 'block_EE_to_Omid':
                blocked_max_val = max(blocked_max_val, float(em[ms, ee_slots].max().item()))

        if mode != 'none':
            assert blocked_max_val < 1e-6, f'Hook block sanity failed for {mode}: max={blocked_max_val}'

        p1_t = torch.stack(p1_l); t1_t = torch.stack(t1_l)
        p2_t = torch.stack(p2_l); t2_t = torch.stack(t2_l)
        interv_results[mode] = dict(
            o1_pred_mag_mm=float(p1_t.norm(dim=-1).mean().item()),
            o1_eff_r2=float(_r2_flat(p1_t, t1_t)),
            o2_pred_mag_mm=float(p2_t.norm(dim=-1).mean().item()),
            o2_eff_r2=float(_r2_flat(p2_t, t2_t)),
            o2_eff_rmse_mm=float((p2_t - t2_t).pow(2).mean().sqrt().item()),
            o2_dir_cos=_dir_cosine(p2_t, t2_t),
            blocked_edge_max_gate=float(blocked_max_val),
            unblocked_reverse_edge_mean=(float(np.mean(unblocked_opp_mean)) if unblocked_opp_mean else None),
        )

    # Compute relative retention ratios vs `none` baseline!
    base_o1 = max(interv_results['none']['o1_pred_mag_mm'], 1e-6)
    base_o2 = max(interv_results['none']['o2_pred_mag_mm'], 1e-6)
    for mode, v in interv_results.items():
        v['o1_mag_retention'] = float(v['o1_pred_mag_mm'] / base_o1)
        v['o2_mag_retention'] = float(v['o2_pred_mag_mm'] / base_o2)

    # Analyze 25-substep temporal ordering & gate trajectories
    eo1_curves, eo2_curves, fwd_curves, rev_curves = [], [], [], []
    onset_lt_cnt, onset_le_cnt, onset_both_cnt = 0, 0, 0
    peak_lt_cnt = 0
    lags_hat, lags_gt = [], []
    zero_shortcut_cnt = 0

    for i in range(n_tot):
        ms = int(ds_act['mid_slot'][i].item())
        fs = int(ds_act['far_slot'][i].item())
        tr = substep_trajs[i]  # (25, 7, 7)
        c_eo1 = tr[:, ms, ee_slots].amax(dim=-1).numpy()
        c_eo2 = tr[:, fs, ee_slots].amax(dim=-1).numpy()
        c_fwd = tr[:, fs, ms].numpy()
        c_rev = tr[:, ms, fs].numpy()
        eo1_curves.append(c_eo1); eo2_curves.append(c_eo2)
        fwd_curves.append(c_fwd); rev_curves.append(c_rev)

        if float(c_eo2.max()) < 0.05:
            zero_shortcut_cnt += 1
        pk_eo1 = int(np.argmax(c_eo1))
        pk_fwd = int(np.argmax(c_fwd))
        if pk_eo1 < pk_fwd:
            peak_lt_cnt += 1

        on_eo1 = np.where(c_eo1 >= 0.15)[0]
        on_fwd = np.where(c_fwd >= 0.15)[0]
        if len(on_eo1) > 0 and len(on_fwd) > 0:
            onset_both_cnt += 1
            s1, s2 = int(on_eo1[0]), int(on_fwd[0])
            if s1 < s2:
                onset_lt_cnt += 1
            if s1 <= s2:
                onset_le_cnt += 1
            lags_hat.append(s2 - s1)
            lags_gt.append(int(ds_act['s_first_oo'][i].item()) - int(ds_act['s_first_eo1'][i].item()))

    eo1_arr = np.stack(eo1_curves, axis=0)
    eo2_arr = np.stack(eo2_curves, axis=0)
    fwd_arr = np.stack(fwd_curves, axis=0)
    rev_arr = np.stack(rev_curves, axis=0)

    temporal = dict(
        n_scenes=n_tot,
        threshold=0.15,
        both_edges_activated_frac=float(onset_both_cnt / max(n_tot, 1)),
        onset_strict_lt_among_activated_frac=(float(onset_lt_cnt / onset_both_cnt) if onset_both_cnt > 0 else None),
        onset_le_among_activated_frac=(float(onset_le_cnt / onset_both_cnt) if onset_both_cnt > 0 else None),
        onset_strict_lt_all_frac=float(onset_lt_cnt / max(n_tot, 1)),
        peak_strict_lt_frac=float(peak_lt_cnt / max(n_tot, 1)),
        zero_shortcut_lt_0p05_frac=float(zero_shortcut_cnt / max(n_tot, 1)),
        mean_hat_lag_substeps=(float(np.mean(lags_hat)) if lags_hat else None),
        mean_gt_lag_substeps=(float(np.mean(lags_gt)) if lags_gt else None),
        mean_curve_25sub=dict(
            ee_to_omid=[round(float(x), 5) for x in eo1_arr.mean(axis=0)],
            ee_to_ofar_shortcut=[round(float(x), 5) for x in eo2_arr.mean(axis=0)],
            omid_to_ofar_fwd=[round(float(x), 5) for x in fwd_arr.mean(axis=0)],
            ofar_to_omid_rev=[round(float(x), 5) for x in rev_arr.mean(axis=0)],
        ),
    )
    return dict(edge_interventions=interv_results, substep_temporal=temporal)


def run_all_twohop_eval_s65k(physical_gpu: int = 6, seed: int = 6501):
    assert physical_gpu in ALLOWED_PHYSICAL_GPUS and physical_gpu not in FORBIDDEN_PHYSICAL_GPUS, (
        f'GPU {physical_gpu} violates hardware policy! Allowed={ALLOWED_PHYSICAL_GPUS}, Forbidden={FORBIDDEN_PHYSICAL_GPUS}'
    )
    t_start = time.monotonic()
    ecc_start = query_gpu_ecc_snapshot_s65i(physical_gpu, fail_closed=True)
    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'[S65K-START] {_now_sg()} physical_gpu={physical_gpu} torch_dev={dev} ecc_ok=True', flush=True)

    # 1. Load Track A datasets (`stage65_test`, `stage65g_test_phys_id`, `stage65g_test_phys_ood`)
    trackA_splits = {
        'stage65_test': ROOT / 'data/stage65',
        'stage65g_test_phys_id': ROOT / 'data/stage65g/eval_splits',
        'stage65g_test_phys_ood': ROOT / 'data/stage65g/eval_splits',
    }
    split_suffix = {
        'stage65_test': '_test.pt',
        'stage65g_test_phys_id': '_test_phys_id.pt',
        'stage65g_test_phys_ood': '_test_phys_ood.pt',
    }
    trackA_data = {}
    trackA_subsets = {}
    trackA_cascades = {}
    for sp_name, sp_dir in trackA_splits.items():
        trackA_data[sp_name] = {}
        trackA_subsets[sp_name] = {}
        trackA_cascades[sp_name] = {}
        for dom in DUAL_OBJ_DOMAINS:
            p = sp_dir / f'{dom}{split_suffix[sp_name]}'
            d = torch.load(p, map_location='cpu', weights_only=False)
            trackA_data[sp_name][dom] = d
            casc, a5, a2, nl, ab = _extract_trackA_subsets(dom, d)
            trackA_subsets[sp_name][dom] = (a5, a2, nl, ab)
            trackA_cascades[sp_name][dom] = casc
            print(
                f'  [TRACK-A FILTER] {sp_name:22s} | {dom:14s}: '
                f'L1(!EE-O2)={casc["l1_no_direct_ee_ofar"]:3d}, L2(le/lt)={casc["l2_chain_precedence_le"]:2d}/{casc["l2_chain_precedence_strict_lt"]:2d}, '
                f'L3(>=5mm)={casc["l3_active_2hop_ge_5mm"]:2d} (O1->O2:{casc["l3_o1_to_o2_ge_5mm"]}, O2->O1:{casc["l3_o2_to_o1_ge_5mm"]}), '
                f'Null={casc["null_1hop_ctrl_count"]:3d}',
                flush=True,
            )

    # 2. Load Track B verified billiard dataset
    billiard_pt = RES_S65K / 'billiard_twohop_ogbench_double_n64_s65k.pt'
    assert billiard_pt.exists(), f'Missing Track B dataset: {billiard_pt}'
    billiard = torch.load(billiard_pt, map_location='cpu', weights_only=False)
    ds_act = billiard['active']
    ds_nm = billiard['nomid']
    ds_null = billiard['null_ctrl']
    print(f'  [TRACK-B LOADED] active={len(ds_act["domain_id"])}, nomid={len(ds_nm["domain_id"])}, null={len(ds_null["domain_id"])}', flush=True)

    # 3. Evaluate ALL 12 models sequentially (reusing VRAM cleanly, <1 GiB peak!)
    trackA_results = {}
    trackB_results = {}
    trackC_results = {}
    model_meta = {}

    for mname in MODEL_LIST_S65K:
        tm0 = time.monotonic()
        bundle = _load_model_s65k(mname, dev, seed=seed)
        model_meta[mname] = dict(
            kind=bundle['kind'],
            ckpt_path=bundle['ckpt_path'],
            n_params=bundle['n_params'],
            has_graph=bundle['has_graph'],
        )

        # Track A
        trackA_results[mname] = {}
        for sp_name in trackA_splits:
            trackA_results[mname][sp_name] = {}
            for dom in DUAL_OBJ_DOMAINS:
                a5, _, nl, ab = trackA_subsets[sp_name][dom]
                pred = _predict_dataset_single_dom(bundle, dom, trackA_data[sp_name][dom], dev, bs=32)
                trackA_results[mname][sp_name][dom] = _score_trackA_model(dom, trackA_data[sp_name][dom], pred, a5, nl, ab)

        # Track B
        p_act = _predict_dataset_single_dom(bundle, 'ogbench_double', ds_act, dev, bs=32)
        p_nm = _predict_dataset_single_dom(bundle, 'ogbench_double', ds_nm, dev, bs=32)
        p_null = _predict_dataset_single_dom(bundle, 'ogbench_double', ds_null, dev, bs=32)
        tb_rec = _score_trackB_model(ds_act, ds_nm, ds_null, p_act, p_nm, p_null)
        trackB_results[mname] = tb_rec

        # Track C (WhatIf models only: substep temporal precedence + 5-arm directed edge blocking!)
        if mname in WHATIF_MODELS_S65K:
            trackC_results[mname] = _run_whatif_edge_hook_eval(bundle['model'], ds_act, dev, dom='ogbench_double')

        dt_m = time.monotonic() - tm0
        mr = tb_rec['mediator_removal_blackbox']
        print(
            f'  [S65K {mname:22s}] TrackB O2_R2={tb_rec["o2_h5_eff_r2"]*100:+6.1f}% '
            f'O2_RMSE={tb_rec["o2_h5_eff_rmse_mm"]:5.1f}mm DirCos={tb_rec["o2_h5_dir_cos"]:+.3f} '
            f'DetAU={tb_rec["o2_effect_detect_auroc"]:.3f} NullFT={tb_rec["null_o2_false_trigger_rmse_mm"]:4.1f}mm | '
            f'do(rm O1): TE={mr["pred_te_o2_mm"]:4.1f}mm->CDE={mr["pred_cde_o2_no_omid_mm"]:4.1f}mm '
            f'(drop={mr["mediation_drop_ratio"]*100:+5.1f}%) ({dt_m:.1f}s)',
            flush=True,
        )
        del bundle
        torch.cuda.empty_cache()

    ecc_end = query_gpu_ecc_snapshot_s65i(physical_gpu, fail_closed=True)
    out = dict(
        protocol=dict(
            stage='stage65k_twohop',
            seed=int(seed),
            evaluated_at=_now_sg(),
            wall_sec=float(time.monotonic() - t_start),
            physical_gpu=int(physical_gpu),
            retrained=False,
            active_source_files_modified=False,
            honest_boundary_note=(
                'Simulator contact GT is undirected/symmetric; directionality in Track B is established via '
                '(1) strict substep temporal contact precedence s_first(EE, O_mid) < s_first(O_mid, O_far) with '
                'zero direct EE-O_far contact across all 25 substeps, (2) balanced role-flip scenes (32 O1->O2 + '
                '32 O2->O1), and (3) true simulator mediator-removal intervention do(remove O_mid) proving CDE* < 0.5mm. '
                'Model-side gate asymmetry is reported raw without fabricating SID or strong causal graph identifiability.'
            ),
            models=list(MODEL_LIST_S65K),
        ),
        gpu_ecc_trace=dict(start=ecc_start, end=ecc_end),
        model_meta=model_meta,
        trackA_filtering_cascades=trackA_cascades,
        trackA_results=trackA_results,
        trackB_audit=billiard['audit'],
        trackB_results=trackB_results,
        trackC_whatif_mechanistic=trackC_results,
    )

    out_p = RES_S65K / f'twohop_eval_all12_s{seed}.json'
    dump_strict_json(out_p, out)
    print(f'[SAVED-S65K] {out_p} (total {out["protocol"]["wall_sec"]:.1f}s)', flush=True)
    return out_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--physical-gpu', type=int, default=6)
    ap.add_argument('--seed', type=int, default=6501)
    args = ap.parse_args()
    run_all_twohop_eval_s65k(physical_gpu=args.physical_gpu, seed=args.seed)


if __name__ == '__main__':
    main()
