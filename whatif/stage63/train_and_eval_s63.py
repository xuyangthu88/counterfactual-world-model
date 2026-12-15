"""Stage 63 Phase 1 Unified Training, 4-Way Paper-Aligned Evaluation (`M-ID`, `M-ID-DELTA`, Physical `RMSE/R²`) & Audit.

Implements:
  1. `train_whatif`: CUDA Graph accelerated training (`CUDAGraphTrainerV9`) for the 3 clean 3-pillar mainline variants
     (`whatif_v9_main`, `ab_v9_no_switch`, `ab_v9_no_graph`) with identical `batch_sha256` & `tf_sha256`, `seed=6301`,
     per-horizon variance normalization, decoupled AdamW, Cosine LR, EMA (`0.994`), and strict `val`-only selection.
  2. `train_baseline`: Fixed paper-aligned training for `fork_jepa_s63` (Alg. S2), `lewm_s63` (`le-wm@8edfeb33`), and
     dedicated `cf_jepa_s63` (App. B.2–B.3 width-1024 factual predictor), on the EXACT SAME 8,192/domain official dataset
     with strict `val`-only checkpoint selection and Phase-2 train-only frozen `RidgeCV` readout (`drift == 0.0`).
  3. `eval_all`: Unified 4-way evaluation on the EXACT SAME 256-root/domain held-out test set (`2,048` roots, `K=3`),
     computing BOTH:
       - Fork-JEPA Appendix C.1 `RidgeCV` `M-ID` & `M-ID-DELTA` (FullObs & PassivePos3, H1 & H5, episode-level 50/50 split)
       - Physical-state decomposed `PosEff` & `PosDisp` (Passive & All Entities, H1 & H5, GT/Pred RMS, RMSE, R², Rot/Vel/Rob/Pro)
     saved in 100% strict RFC-8259 JSON (`allow_nan=False`, explicit `valid_domain_counts`).
  4. `audit`: 100%-coverage (`2048/2048`) contact-gate zeroing, `1792/1792` Slot-6 proprio ablation, wall-free PushT
     contact-proxy AUROC/AP (explicitly separated from directed causal evidence), conditional SE(2) diagnostic, and
     variant/baseline hash & drift verification.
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
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score, roc_auc_score

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage55.fork_jepa_s55 import OfficialLeWMSIGReg
from whatif.stage57.official_envs_s57 import BLOCK_FLAT_DIM_S57
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage59.fork_jepa_s59 import PaperAlignedJEPAS59
from whatif.stage59.official_envs_s59 import (
    GOAL_TOL_PHYS_S59,
    official_obs_to_pure_graph_torch_s59,
    pure_graph_to_official_obs_torch_s59,
)
from whatif.stage59.train_and_eval_s59 import (
    _r2_flat,
    _rms_flat,
    _rmse_flat,
    _rot6_geodesic_deg,
)


def _binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    y = (np.asarray(labels) > 0.5).astype(np.int32)
    if y.size == 0 or y.min() == y.max():
        return float('nan')
    return float(roc_auc_score(y, np.asarray(scores, dtype=np.float64)))


def _binary_ap(scores: np.ndarray, labels: np.ndarray) -> float:
    y = (np.asarray(labels) > 0.5).astype(np.int32)
    if y.size == 0 or y.min() == y.max():
        return float('nan')
    return float(average_precision_score(y, np.asarray(scores, dtype=np.float64)))
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage62.verify_stage62 import _se2_rotate_entities
from whatif.stage63.baselines_s63 import (
    FrozenRidgeStateDecoderS63,
    PaperAlignedCFJEPAS63,
    compute_cf_jepa_factual_loss_s63,
    compute_jepa_loss_s63,
    decode_jepa_rollout_s63,
    fit_jepa_norms_s63,
)
from whatif.stage63.collect_official_s63 import DATA_S63
from whatif.stage63.whatif_v9_s63 import (
    BATCH_TRAIN_KEYS_S63,
    CUDAGraphTrainerV9,
    PureNeuralSCMWhatIfV9,
    VARIANTS_S63,
    build_variant_s63,
    compute_whatif_v9_loss,
)

RES_S63 = ROOT / 'results/stage63'
MUJOCO_PUSHT5_DOMAINS = ('fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double', 'pusht')
CW3_DOMAINS = ('cw_pushing', 'cw_picking', 'cw_stacking2')
BASELINE_NAMES_S63 = ('fork_jepa_s63', 'lewm_s63', 'cf_jepa_s63')


def load_split_all8_s63(split: str = 'train'):
    return {
        dom: torch.load(DATA_S63 / f'{dom}_{split}.pt', map_location='cpu', weights_only=False)
        for dom in OFFICIAL_DOMAINS_S54
    }


def _sample_balanced_batch_s63(train_data, bs_per_dom: int, rng: np.random.Generator, device, keys=None):
    idx_parts = []
    if keys is None:
        keys = [k for k in train_data['fetch_push'].keys() if k != 'gt_contact_fut']
    batch = {k: [] for k in keys}
    for dom in OFFICIAL_DOMAINS_S54:
        d = train_data[dom]
        n = int(d['domain_id'].shape[0])
        sel = rng.integers(0, n, size=int(bs_per_dom))
        idx_parts.append((dom, sel.tolist()))
        sel_t = torch.from_numpy(sel)
        for k in keys:
            batch[k].append(d[k][sel_t])
    out = {k: torch.cat(v, dim=0).to(device, non_blocking=True) for k, v in batch.items()}
    return out, idx_parts


@torch.no_grad()
def _update_ema(ema_sd: dict, model: torch.nn.Module, decay: float):
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            ema_sd[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
        else:
            ema_sd[k].copy_(v)


# ── Unified K=3 Physical-State Decomposed Metric Evaluator ────────────────────────────────────

def compute_decomposed_metrics_s63(model_kind: str, split_data: dict, pred_map: dict, disp_branch_slice=slice(0, 3)):
    """Evaluate K=3 (`b0` logged + `b1/b2` block-1 forks) across ALL 8 official domains (H1 & H5, Passive & All)."""
    per_domain = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        y_pred_pose, y_pred_pro, ep_opt = pred_map[dom]
        y_true_pose = d['ent_fut'].float()       # (N, 3, 5, 7, 18)
        y_true_pro = d['pro_fut'].float()        # (N, 3, 5, 24)
        x0 = d['ent_hist'][:, 2].float()         # (N, 7, 18)
        p0 = d['pro_hist'][:, 2].float()         # (N, 24)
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

            f0_p_obj = torch.cat([
                (y_pred_pose[:, 0, h_idx] - y_pred_pose[:, 1, h_idx])[v_p01][:, is_obj, :3],
                (y_pred_pose[:, 0, h_idx] - y_pred_pose[:, 2, h_idx])[v_p02][:, is_obj, :3],
            ], dim=0)
            f0_t_obj = torch.cat([
                (y_true_pose[:, 0, h_idx] - y_true_pose[:, 1, h_idx])[v_p01][:, is_obj, :3],
                (y_true_pose[:, 0, h_idx] - y_true_pose[:, 2, h_idx])[v_p02][:, is_obj, :3],
            ], dim=0)

            t_eff_mag = ep_t_obj.norm(dim=-1)
            m_ct_eff = t_eff_mag > 0.02
            m_nc_eff = t_eff_mag < 0.005
            m_ct_disp = dp_true_obj.norm(dim=-1) > 0.02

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

            r_p_eff = _cat_pairs(y_pred_pose, is_obj, slice(3, 9))
            r_t_eff = _cat_pairs(y_true_pose, is_obj, slice(3, 9))
            rot_deg = _rot6_geodesic_deg(yp_b[:, is_obj, 3:9], yt_b[:, is_obj, 3:9])

            if has_vel:
                v_p_eff = _cat_pairs(y_pred_pose, is_obj, slice(9, 12))
                v_t_eff = _cat_pairs(y_true_pose, is_obj, slice(9, 12))
                vel_eff_r2 = _r2_flat(v_p_eff, v_t_eff)
                vel_eff_rmse = _rmse_flat(v_p_eff, v_t_eff)
                vel_disp_r2 = _r2_flat(yp_b[:, is_obj, 9:12] - x0_b[:, is_obj, 9:12], yt_b[:, is_obj, 9:12] - x0_b[:, is_obj, 9:12])
                vel_disp_rmse = _rmse_flat(yp_b[:, is_obj, 9:12] - x0_b[:, is_obj, 9:12], yt_b[:, is_obj, 9:12] - x0_b[:, is_obj, 9:12])
            else:
                vel_eff_r2 = vel_eff_rmse = vel_disp_r2 = vel_disp_rmse = float('nan')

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

            # Undirected simulator contact-proxy discovery metrics (for WhatIf graph models)
            gp = {}
            if ep_opt is not None:
                v_all_b = vs[:, :, h_idx]
                ep_h = ep_opt[:, :, h_idx][v_all_b]
                ep_eo = ep_h[:, is_obj][:, :, is_ee]
                ep_max_o = ep_eo.amax(dim=-1)
                yt_all_b = y_true_pose[:, :, h_idx][v_all_b]
                x0_all_b = x0[:, None].expand(-1, 3, -1, -1)[v_all_b]
                obj_mv = (yt_all_b[:, is_obj, :3] - x0_all_b[:, is_obj, :3]).norm(dim=-1) > 0.02
                gp['ep_ee_to_obj'] = float(ep_eo.mean().item())
                gp['ep_ee_to_obj_contact_motion'] = float(ep_max_o[obj_mv].mean().item()) if obj_mv.any() else float('nan')
                gp['ep_ee_to_obj_noncontact_motion'] = float(ep_max_o[~obj_mv].mean().item()) if (~obj_mv).any() else float('nan')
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
                gp['ep_pro_to_ee'] = float(ep_h[:, is_ee, 6].mean().item()) if has_pro else 0.0

            dom_out[h_tag] = dict(
                phys_unit=phys_unit,
                n_valid_branches=int(v_b.sum().item()),
                n_valid_pairs=int(v_p01.sum().item() + v_p02.sum().item() + v_p12.sum().item()),
                Passive_PosEff_R2=_r2_flat(ep_p_obj, ep_t_obj),
                Passive_PosEff_RMSE=p_eff_rmse,
                Passive_PosEff_RMSE_phys=p_eff_rmse * phys_mul,
                Passive_PosEff_GT_RMS=p_eff_gt_rms,
                Passive_PosEff_GT_RMS_phys=p_eff_gt_rms * phys_mul,
                Passive_PosEff_Pred_RMS=p_eff_pred_rms,
                Passive_PosEff_Pred_RMS_phys=p_eff_pred_rms * phys_mul,
                Passive_PosEff_nRMSE=float(p_eff_rmse / max(p_eff_gt_rms, 1e-6)),
                Passive_PosAmpRatio=amp_ratio,
                Passive_PosCT_RMSE=ct_rmse,
                Passive_PosCT_RMSE_phys=ct_rmse * phys_mul,
                Passive_ContactPosEff_R2=_r2_flat(ep_p_obj[m_ct_eff], ep_t_obj[m_ct_eff]) if m_ct_eff.any() else float('nan'),
                Fork01_02_Passive_PosEff_R2=_r2_flat(f0_p_obj, f0_t_obj),
                Passive_PosDisp_R2=_r2_flat(dp_pred_obj, dp_true_obj),
                Passive_PosDisp_RMSE=p_disp_rmse,
                Passive_PosDisp_RMSE_phys=p_disp_rmse * phys_mul,
                Passive_PosDisp_GT_RMS=p_disp_gt_rms,
                Passive_PosDisp_GT_RMS_phys=p_disp_gt_rms * phys_mul,
                Passive_PosDisp_Pred_RMS=p_disp_pred_rms,
                Passive_PosDisp_Pred_RMS_phys=p_disp_pred_rms * phys_mul,
                Passive_ContactPosDisp_R2=_r2_flat(dp_pred_obj[m_ct_disp], dp_true_obj[m_ct_disp]) if m_ct_disp.any() else float('nan'),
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
                Passive_RotEff_R2=_r2_flat(r_p_eff, r_t_eff),
                Passive_RotErr_deg=rot_deg,
                Passive_VelEff_R2=vel_eff_r2,
                Passive_VelEff_RMSE=vel_eff_rmse,
                Passive_VelDisp_R2=vel_disp_r2,
                Passive_VelDisp_RMSE=vel_disp_rmse,
                Proprio_Eff_R2=pro_eff_r2,
                Proprio_Disp_R2=pro_disp_r2,
                graph_proxy=gp,
            )
        per_domain[dom] = dom_out

    def _agg(dom_list):
        out = {}
        valid_counts = {}
        for h_tag in ('H1', 'H5'):
            s = {}
            vc = {}
            sample = per_domain[dom_list[0]][h_tag]
            for k, v in sample.items():
                if k == 'phys_unit' or k.endswith('_phys'):
                    continue
                if k == 'graph_proxy':
                    if isinstance(v, dict) and v:
                        s['graph_proxy'] = {
                            gk: float(np.nanmean([per_domain[d][h_tag]['graph_proxy'].get(gk, float('nan')) for d in dom_list]))
                            for gk in v.keys()
                        }
                        vc['graph_proxy'] = {
                            gk: int(sum(1 for d in dom_list if math.isfinite(float(per_domain[d][h_tag]['graph_proxy'].get(gk, float('nan'))))))
                            for gk in v.keys()
                        }
                    else:
                        s['graph_proxy'] = {}
                        vc['graph_proxy'] = {}
                else:
                    vals = [float(per_domain[d][h_tag][k]) for d in dom_list]
                    s[k] = float(np.nanmean(vals))
                    vc[k] = int(sum(1 for x in vals if math.isfinite(x)))
            out[h_tag] = s
            valid_counts[h_tag] = vc
        return out, valid_counts

    sum8, vc8 = _agg(OFFICIAL_DOMAINS_S54)
    sum5, _ = _agg(MUJOCO_PUSHT5_DOMAINS)
    sum3, _ = _agg(CW3_DOMAINS)
    return dict(
        model=model_kind,
        summary=sum8,
        valid_domain_counts=vc8,
        summary_mujoco_pusht5=sum5,
        summary_cw3=sum3,
        per_domain=per_domain,
    )


# ── Unified Fork-JEPA App. C.1 `M-ID` & `M-ID-DELTA` Probe Evaluator (All 4 Models!) ───────────

def _r2_per_dim_mean(pred_n: np.ndarray, targ_n: np.ndarray) -> float:
    """Exact Fork-JEPA App. C.1 per-dimension equal-weight R² over standardized non-constant target dims."""
    ss_res = np.sum((pred_n - targ_n) ** 2, axis=0)
    mu = np.mean(targ_n, axis=0, keepdims=True)
    ss_tot = np.sum((targ_n - mu) ** 2, axis=0)
    active = ss_tot > 1e-8
    if not np.any(active):
        return 0.0
    r2_dims = 1.0 - ss_res[active] / ss_tot[active]
    return float(np.mean(r2_dims))


@torch.no_grad()
def compute_mid_probes_s63(split_data: dict, repr_map: dict, mid_branch_idx: int = 0):
    """Exact Fork-JEPA App. C.1 `RidgeCV` `M-ID` & `M-ID-DELTA` probes across ALL 8 domains (H1 & H5).

    Strictly matches Fork-JEPA Appendix C.1:
      - Episode-disjoint 50/50 split on held-out test episodes (`uniq_eps[:M//2]` fit, remainder eval).
      - `M-ID`: fits `RidgeCV(alphas=logspace(-4, 3, 8))` on **predicted** latents `z_pred` -> `y`,
        with BOTH `X` and `Y` standardized using fit-half statistics, scored via equal-weight per-dim `R²`.
      - `M-ID-DELTA`: fits `RidgeCV(alphas=logspace(-6, 6, 25))` on **measured** fork diffs `dz_meas` -> `dy`
        and transfers zero-shot to **predicted** fork diffs `dz_pred`, with BOTH `X` and `Y` standardized on
        fit-half statistics and scored via equal-weight per-dim `R²`.
      - Note: PushT `FullObs` uses the 5D official `PushTEnv` observation (without extra velocity channels).
    """
    alphas_mid = np.logspace(-4, 3, 8)
    alphas_delta = np.logspace(-6, 6, 25)
    per_domain = {}
    bi = int(mid_branch_idx)

    def _fit_and_score_c1(x_fit: np.ndarray, y_fit: np.ndarray, x_ev: np.ndarray, y_ev: np.ndarray, alphas: np.ndarray):
        mu_x = x_fit.mean(axis=0, keepdims=True)
        sd_x = np.maximum(x_fit.std(axis=0, keepdims=True), 1e-6)
        mu_y = y_fit.mean(axis=0, keepdims=True)
        sd_y = y_fit.std(axis=0, keepdims=True)
        act_y = (sd_y[0] > 5e-3) & (y_ev.std(axis=0) > 5e-3)
        if not np.any(act_y):
            return 0.0, 0
        xf_n = (x_fit - mu_x) / sd_x
        xe_n = (x_ev - mu_x) / sd_x
        yf_n = (y_fit[:, act_y] - mu_y[:, act_y]) / sd_y[:, act_y]
        ye_n = (y_ev[:, act_y] - mu_y[:, act_y]) / sd_y[:, act_y]
        reg = RidgeCV(alphas=alphas).fit(xf_n, yf_n)
        pred_n = reg.predict(xe_n)
        return _r2_per_dim_mean(pred_n, ye_n), int(act_y.sum())

    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        z_m, z_p = repr_map[dom]  # numpy float32 (N, 3, 5, D)
        n = int(len(d['domain_id']))
        eps = d['ep_seed'].numpy()
        uniq_eps = np.unique(eps)
        fit_eps = set(uniq_eps[:len(uniq_eps) // 2].tolist())
        m_fit = np.array([e in fit_eps for e in eps], dtype=bool)
        m_ev = ~m_fit

        is_obj = (d['role'][0, :, 0] > 0.5).numpy()
        om = (d['obs_mask'][0] > 0.5).numpy()
        vs = (d['valid_step_fut'] > 0.5).numpy()  # (N, 3, 5)

        dom_p = {}
        for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
            # M-ID on branch `bi` (b0 for prospective models; b1 for Eq. 6 hindsight so observed b0 is never leaked!)
            mf0 = m_fit & vs[:, bi, h_idx]
            me0 = m_ev & vs[:, bi, h_idx]
            y_full_0 = d['obs_fut'][:, bi, h_idx, om].numpy()
            y_obj_0 = d['ent_fut'][:, bi, h_idx, is_obj, :3].numpy().reshape(n, -1)

            mid_full, n_f_dims = _fit_and_score_c1(
                z_p[mf0, bi, h_idx], y_full_0[mf0], z_p[me0, bi, h_idx], y_full_0[me0], alphas_mid,
            )
            mid_obj, n_o_dims = _fit_and_score_c1(
                z_p[mf0, bi, h_idx], y_obj_0[mf0], z_p[me0, bi, h_idx], y_obj_0[me0], alphas_mid,
            )

            # M-ID-DELTA across BOTH block-1 fork pairs `(b0, b1)` & `(b0, b2)`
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
                d['obs_fut'][m_fit & v01, 0, h_idx][:, om].numpy() - d['obs_fut'][m_fit & v01, 1, h_idx][:, om].numpy(),
                d['obs_fut'][m_fit & v02, 0, h_idx][:, om].numpy() - d['obs_fut'][m_fit & v02, 2, h_idx][:, om].numpy(),
            ], axis=0)
            dy_full_ev = np.concatenate([
                d['obs_fut'][m_ev & v01, 0, h_idx][:, om].numpy() - d['obs_fut'][m_ev & v01, 1, h_idx][:, om].numpy(),
                d['obs_fut'][m_ev & v02, 0, h_idx][:, om].numpy() - d['obs_fut'][m_ev & v02, 2, h_idx][:, om].numpy(),
            ], axis=0)

            dy_obj_fit = np.concatenate([
                (d['ent_fut'][m_fit & v01, 0, h_idx][:, is_obj, :3] - d['ent_fut'][m_fit & v01, 1, h_idx][:, is_obj, :3]).numpy().reshape(-1, int(is_obj.sum()) * 3),
                (d['ent_fut'][m_fit & v02, 0, h_idx][:, is_obj, :3] - d['ent_fut'][m_fit & v02, 2, h_idx][:, is_obj, :3]).numpy().reshape(-1, int(is_obj.sum()) * 3),
            ], axis=0)
            dy_obj_ev = np.concatenate([
                (d['ent_fut'][m_ev & v01, 0, h_idx][:, is_obj, :3] - d['ent_fut'][m_ev & v01, 1, h_idx][:, is_obj, :3]).numpy().reshape(-1, int(is_obj.sum()) * 3),
                (d['ent_fut'][m_ev & v02, 0, h_idx][:, is_obj, :3] - d['ent_fut'][m_ev & v02, 2, h_idx][:, is_obj, :3]).numpy().reshape(-1, int(is_obj.sum()) * 3),
            ], axis=0)

            mid_df, n_df_dims = _fit_and_score_c1(dz_m_fit, dy_full_fit, dz_p_ev, dy_full_ev, alphas_delta)
            mid_do, n_do_dims = _fit_and_score_c1(dz_m_fit, dy_obj_fit, dz_p_ev, dy_obj_ev, alphas_delta)

            dom_p[h_tag] = dict(
                mid_branch_idx=bi,
                n_fit_roots=int(mf0.sum()),
                n_eval_roots=int(me0.sum()),
                n_active_full_dims=n_f_dims,
                n_active_obj_dims=n_o_dims,
                n_active_delta_full_dims=n_df_dims,
                n_active_delta_obj_dims=n_do_dims,
                M_ID_FullObs_R2=mid_full,
                M_ID_PassivePos3_R2=mid_obj,
                M_ID_DELTA_FullObs_R2=mid_df,
                M_ID_DELTA_PassivePos3_R2=mid_do,
            )
        per_domain[dom] = dom_p

    summary = {}
    for h_tag in ('H1', 'H5'):
        summary[h_tag] = {
            k: float(np.mean([per_domain[d][h_tag][k] for d in OFFICIAL_DOMAINS_S54]))
            for k in ('M_ID_FullObs_R2', 'M_ID_PassivePos3_R2', 'M_ID_DELTA_FullObs_R2', 'M_ID_DELTA_PassivePos3_R2')
        }
        summary[h_tag]['total_fit_roots'] = int(sum(per_domain[d][h_tag]['n_fit_roots'] for d in OFFICIAL_DOMAINS_S54))
        summary[h_tag]['total_eval_roots'] = int(sum(per_domain[d][h_tag]['n_eval_roots'] for d in OFFICIAL_DOMAINS_S54))
    return dict(summary=summary, per_domain=per_domain)


@torch.no_grad()
def predict_whatif_v9_split(model: PureNeuralSCMWhatIfV9, split_data: dict, device, bs: int = 64):
    model.eval()
    pred_map, repr_map = {}, {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        n = int(len(d['domain_id']))
        ps, prs, eps, zm, zp = [], [], [], [], []
        om = d['obs_mask'][0] > 0.5
        for lo in range(0, n, bs):
            hi = min(n, lo + bs)
            b = {k: v[lo:hi].to(device) for k, v in d.items() if k != 'gt_contact_fut'}
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                out = model.forward_batch(b, gate_soft=0.25, gate_warmup=False, return_inv=False)
            p_f = out['pose'].float()
            pr_f = out['proprio'].float()
            ps.append(p_f.cpu())
            prs.append(pr_f.cpu())
            eps.append(out['e_prob'].float().cpu())
            # Exact symmetric physical-graph representation for unified Fork-JEPA M-ID / M-ID-DELTA RidgeCV probes
            # (keeps both z_meas and z_pred in identical dynamic graph-state coordinates; avoids static-goal zero mismatch!)
            o_pred = pure_graph_to_official_obs_torch_s59(dom, p_f, pr_f)[..., om].cpu().numpy()
            o_meas = pure_graph_to_official_obs_torch_s59(
                dom, d['ent_fut'][lo:hi].float().to(device), d['pro_fut'][lo:hi].float().to(device),
            )[..., om].cpu().numpy()
            zm.append(o_meas)
            zp.append(o_pred)
        pred_map[dom] = (torch.cat(ps, dim=0), torch.cat(prs, dim=0), torch.cat(eps, dim=0))
        repr_map[dom] = (np.concatenate(zm, axis=0), np.concatenate(zp, axis=0))
    return pred_map, repr_map


@torch.no_grad()
def predict_jepa_split(jepa_model: PaperAlignedJEPAS59, ridge_dec: FrozenRidgeStateDecoderS63, split_data: dict, device, bs: int = 64):
    jepa_model.eval()
    ridge_dec.eval()
    pred_map, repr_map = {}, {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        n = int(len(d['domain_id']))
        ps, prs, zm, zp = [], [], [], []
        for lo in range(0, n, bs):
            hi = min(n, lo + bs)
            b = {k: v[lo:hi].to(device) for k, v in d.items() if k != 'gt_contact_fut'}
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                dec = decode_jepa_rollout_s63(
                    jepa_model, ridge_dec, b['obs_hist'], b['act_hist_raw'],
                    b['a_raw_seq'], b['obs_mask'], b['domain_id'], hist_valid=b['hist_valid'],
                )
                h_meas = jepa_model.encode_obs(b['obs_fut'], b['obs_mask'], b['domain_id']).float()
            x_p, p_p = official_obs_to_pure_graph_torch_s59(dom, dec['obs_seq'].float())
            ps.append(x_p.cpu())
            prs.append(p_p.cpu())
            zm.append(h_meas.cpu().numpy())
            zp.append(dec['h_seq'].float().cpu().numpy())
        pred_map[dom] = (torch.cat(ps, dim=0), torch.cat(prs, dim=0), None)
        repr_map[dom] = (np.concatenate(zm, axis=0), np.concatenate(zp, axis=0))
    return pred_map, repr_map


@torch.no_grad()
def predict_cf_jepa_split(cf_model: PaperAlignedCFJEPAS63, split_data: dict, device, mode: str = 'prospective', bs: int = 64):
    cf_model.eval()
    pred_map, repr_map = {}, {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        n = int(len(d['domain_id']))
        ps, prs, zm, zp = [], [], [], []
        om = d['obs_mask'][0] > 0.5
        for lo in range(0, n, bs):
            hi = min(n, lo + bs)
            b = {k: v[lo:hi].to(device) for k, v in d.items() if k != 'gt_contact_fut'}
            b0_h1 = b['obs_fut'][:, 0, 0] if mode == 'eq6_hindsight' else None
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                out = cf_model.rollout_cf(
                    b['obs_hist'], b['act_hist_raw'], b['a_raw_seq'], b['obs_mask'], b['domain_id'],
                    hist_valid=b['hist_valid'], mode=mode, obs_fut_b0_h1=b0_h1,
                )
                z_meas = cf_model.encode_frozen(b['obs_fut'], b['obs_mask'], b['domain_id']).float()
            x_p, p_p = official_obs_to_pure_graph_torch_s59(dom, out['obs_seq'].float())
            ps.append(x_p.cpu())
            prs.append(p_p.cpu())
            zm.append(z_meas[..., om].cpu().numpy())
            zp.append(out['z_seq'].float()[..., om].cpu().numpy())
        pred_map[dom] = (torch.cat(ps, dim=0), torch.cat(prs, dim=0), None)
        repr_map[dom] = (np.concatenate(zm, axis=0), np.concatenate(zp, axis=0))
    return pred_map, repr_map


# ── Training: CUDA Graph Accelerated WhatIf-v9 ────────────────────────────────────────────────

def train_whatif_v9_s63(
    variant_name: str,
    steps: int = 3600,
    bs_per_dom: int = 8,
    grad_accum: int = 2,
    lr: float = 1.5e-3,
    wd_kin: float = 1e-3,
    wd_con: float = 3e-3,
    huber_beta: float = 2.5,
    ema_decay: float = 0.994,
    seed: int = 6301,
    eval_every: int = 300,
    device: str = 'cuda:0',
    use_cudagraph: bool = True,
):
    RES_S63.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_data = load_split_all8_s63('train')
    val_data = load_split_all8_s63('val')

    model = build_variant_s63(variant_name, seed=seed, device=dev)
    model.fit_scales_s63(train_data)
    init_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_eval_model = build_variant_s63(variant_name, seed=seed, device=dev).eval()
    ema_eval_model.load_state_dict(ema_sd, strict=True)

    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.get_param_groups(lr=lr, wd_kin=wd_kin, wd_con=wd_con), lr=lr)
    warmup_steps = 150

    def _lr_mult(st: int) -> float:
        if st <= warmup_steps:
            return max(0.05, float(st) / float(warmup_steps))
        prog = min(1.0, float(st - warmup_steps) / float(max(1, steps - warmup_steps)))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    rng_batch = np.random.default_rng(int(seed) + 10007)
    rng_tf = np.random.default_rng(int(seed) + 20011)
    h_batch = hashlib.sha256()
    h_tf = hashlib.sha256()

    # Build explicit CUDA Graph training engine!
    sample_b, _ = _sample_balanced_batch_s63(train_data, bs_per_dom, np.random.default_rng(0), dev, keys=BATCH_TRAIN_KEYS_S63)
    cg_trainer = None
    cg_capture_sec = 0.0
    if use_cudagraph and dev.type == 'cuda':
        tc0 = time.monotonic()
        cg_trainer = CUDAGraphTrainerV9(model, sample_b, grad_accum=grad_accum, huber_beta=huber_beta, use_bf16=True, tf_h_choices=(1, 2, 3))
        cg_capture_sec = time.monotonic() - tc0

    best_score = -1e9
    best_step = 0
    best_state = None
    best_source = 'ema'
    val_curve = []

    t0 = time.monotonic()
    print(
        f'[TRAIN-V9-S63] {variant_name} ({n_params:,} params, cg={cg_trainer is not None} [{cg_capture_sec:.1f}s]) '
        f'steps={steps} bs={bs_per_dom}x{grad_accum} lr={lr} wd=({wd_kin},{wd_con}) seed={seed}',
        flush=True,
    )

    for st in range(1, int(steps) + 1):
        model.train()
        mult = _lr_mult(st)
        for pg in opt.param_groups:
            pg['lr'] = lr * mult

        if cg_trainer is not None:
            cg_trainer.zero_grad()
        else:
            opt.zero_grad(set_to_none=True)

        loss_acc = 0.0
        for ga in range(int(grad_accum)):
            b, idx_parts = _sample_balanced_batch_s63(train_data, bs_per_dom, rng_batch, dev, keys=BATCH_TRAIN_KEYS_S63)
            h_batch.update(json.dumps(idx_parts, separators=(',', ':')).encode('utf-8'))
            tf_h = int(rng_tf.integers(1, 4))
            h_tf.update(f'{st}:{ga}:{tf_h};'.encode('utf-8'))
            if cg_trainer is not None:
                loss_acc += cg_trainer.micro_step(b, step=st, tf_h=tf_h)
            else:
                gw_t = torch.tensor(1.0 if st <= 150 else 0.0, device=dev)
                gs_t = torch.tensor(max(0.25, 0.70 - 0.45 * min(1.0, max(0.0, (st - 150.0) / 700.0))), device=dev)
                sr_t = torch.tensor(min(1.0, max(0.0, (st - 500.0) / 800.0)), device=dev)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    loss = compute_whatif_v9_loss(model, b, gs_t, gw_t, sr_t, tf_h=tf_h, huber_beta=huber_beta) / float(grad_accum)
                loss.backward()
                loss_acc += float(loss.item())

        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        if math.isfinite(loss_acc) and torch.isfinite(gnorm):
            opt.step()
            eff_decay = min(float(ema_decay), float(st + 10) / float(st + 40))
            _update_ema(ema_sd, model, decay=eff_decay)
        else:
            print(f'  [SKIP-NONFINITE {variant_name} @{st}] loss={loss_acc} gnorm={float(gnorm)}', flush=True)

        if st == 1 or st % 200 == 0:
            dt = time.monotonic() - t0
            print(f'  [{variant_name}] step={st:4d}/{steps} loss={loss_acc:.4f} lr={lr*mult:.2e} ({dt/st:.3f}s/step)', flush=True)

        if st % int(eval_every) == 0 or st == int(steps):
            ema_eval_model.load_state_dict(ema_sd, strict=True)
            ema_eval_model.eval()
            pm_e, _ = predict_whatif_v9_split(ema_eval_model, val_data, dev)
            val_ema = compute_decomposed_metrics_s63(variant_name, val_data, pm_e)
            model.eval()
            pm_r, _ = predict_whatif_v9_split(model, val_data, dev)
            val_raw = compute_decomposed_metrics_s63(variant_name, val_data, pm_r)
            model.train()

            def _sel(vr):
                h1, h5 = vr['summary']['H1'], vr['summary']['H5']
                if variant_name == 'ab_v9_no_graph':
                    return float(h1['Robot_PosEff_R2']) + 0.5 * float(h1['Passive_PosDisp_R2'])
                return 0.65 * float(h1['Passive_PosEff_R2']) + 0.25 * float(h5['Passive_PosEff_R2']) + 0.10 * float(h1['Passive_PosDisp_R2'])

            sc_ema, sc_raw = _sel(val_ema), _sel(val_raw)
            use_ema_win = (sc_ema >= sc_raw)
            sc_cur = sc_ema if use_ema_win else sc_raw
            vr_cur = val_ema if use_ema_win else val_raw
            h1c, h5c = vr_cur['summary']['H1'], vr_cur['summary']['H5']
            cw_pe = sum(vr_cur['per_domain'][d]['H1']['Passive_PosEff_R2'] for d in CW3_DOMAINS) / 3.0
            mp5_pe = vr_cur['summary_mujoco_pusht5']['H1']['Passive_PosEff_R2']
            val_curve.append(dict(
                step=st, src=('ema' if use_ema_win else 'raw'), sel_score=sc_cur,
                h1_pe=float(h1c['Passive_PosEff_R2']), h1_pd=float(h1c['Passive_PosDisp_R2']),
                h5_pe=float(h5c['Passive_PosEff_R2']), h5_pd=float(h5c['Passive_PosDisp_R2']),
                mp5_pe=float(mp5_pe), cw_pe=float(cw_pe), rob_eff=float(h1c['Robot_PosEff_R2']),
            ))
            print(
                f'  [VAL {variant_name} @{st:4d}] ({("EMA" if use_ema_win else "RAW")}) '
                f'H1_PE={h1c["Passive_PosEff_R2"]*100:+6.2f}% H1_PD={h1c["Passive_PosDisp_R2"]*100:+6.2f}% '
                f'H5_PE={h5c["Passive_PosEff_R2"]*100:+6.2f}% H5_PD={h5c["Passive_PosDisp_R2"]*100:+6.2f}% '
                f'MP5={mp5_pe*100:+6.2f}% CW={cw_pe*100:+5.2f}% Rob={h1c["Robot_PosEff_R2"]*100:5.1f}%',
                flush=True,
            )
            if sc_cur > best_score:
                best_score = sc_cur
                best_step = st
                best_source = 'ema' if use_ema_win else 'raw'
                src_sd = ema_sd if use_ema_win else model.state_dict()
                best_state = {k: v.detach().cpu().clone() for k, v in src_sd.items()}
                # Incremental safe checkpoint so progress is never lost on shared GPUs
                torch.save(dict(
                    variant=variant_name, model_cfg=dict(VARIANTS_S63[variant_name]),
                    state_dict=best_state, init_state_dict=init_sd_cpu, n_params=n_params,
                    seed=int(seed), steps=int(st), best_step=int(best_step), best_source=best_source,
                    best_val_score=float(best_score), bs_per_dom=int(bs_per_dom), grad_accum=int(grad_accum),
                    lr=float(lr), wd_kin=float(wd_kin), wd_con=float(wd_con),
                    use_cudagraph=bool(cg_trainer is not None), cudagraph_capture_sec=float(cg_capture_sec),
                    val_curve=val_curve,
                ), RES_S63 / f'wm_s63_{variant_name}.pt')

    out_p = RES_S63 / f'wm_s63_{variant_name}.pt'
    wall_sec = float(time.monotonic() - t0)
    torch.save(dict(
        variant=variant_name,
        model_cfg=dict(VARIANTS_S63[variant_name]),
        state_dict=best_state,
        init_state_dict=init_sd_cpu,
        n_params=n_params,
        seed=int(seed),
        steps=int(steps),
        best_step=int(best_step),
        best_source=best_source,
        best_val_score=float(best_score),
        bs_per_dom=int(bs_per_dom),
        grad_accum=int(grad_accum),
        lr=float(lr),
        wd_kin=float(wd_kin),
        wd_con=float(wd_con),
        use_cudagraph=bool(cg_trainer is not None),
        cudagraph_capture_sec=float(cg_capture_sec),
        sec_per_step=float(wall_sec / max(1, steps)),
        batch_sha256=h_batch.hexdigest(),
        tf_sha256=h_tf.hexdigest(),
        wall_sec=wall_sec,
        val_curve=val_curve,
    ), out_p)
    print(f'[SAVED-S63] {out_p} (best_step={best_step} [{best_source}], {wall_sec/steps:.3f}s/step, wall={wall_sec:.1f}s)', flush=True)
    return out_p


# ── Training: Paper-Aligned Baselines (`fork_jepa_s63`, `lewm_s63`, `cf_jepa_s63`) ────────────

def train_baseline_s63(variant: str, steps: int = 4000, bs_per_dom: int = 16, seed: int = 6301, eval_every: int = 500, device: str = 'cuda:0'):
    assert variant in BASELINE_NAMES_S63, f'Unknown baseline {variant}'
    RES_S63.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_data = load_split_all8_s63('train')
    val_data = load_split_all8_s63('val')

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if dev.type == 'cuda':
        torch.cuda.manual_seed_all(int(seed))

    rng_batch = np.random.default_rng(int(seed) + 30007)
    h_batch = hashlib.sha256()
    keys_b = ('obs_hist', 'act_hist_raw', 'hist_valid', 'a_raw_seq', 'obs_fut', 'valid_step_fut', 'obs_mask', 'domain_id')

    t0 = time.monotonic()
    if variant == 'cf_jepa_s63':
        # Verbatim CF-JEPA App. B.3: 2 width-1024 blocks, 4 heads, MLP ratio 1, lr=3e-4, wd=0.3, cosine, factual-only!
        model = PaperAlignedCFJEPAS63(act_block_dim=BLOCK_FLAT_DIM_S57).to(dev)
        model.fit_frozen_norms_s63(train_data)
        n_params = int(sum(p.numel() for p in model.parameters()))
        lr = 3e-4
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.3)
        warmup = 200

        def _lr_m(st):
            if st <= warmup:
                return max(0.05, st / float(warmup))
            p = min(1.0, (st - warmup) / float(max(1, steps - warmup)))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

        best_val = 1e9
        best_step = 0
        best_sd = None
        val_curve = []
        print(f'[TRAIN-CFJEPA-S63] ({n_params:,} params, width=1024, depth=2, heads=4, wd=0.3, factual-only) steps={steps}', flush=True)
        for st in range(1, int(steps) + 1):
            model.train()
            for pg in opt.param_groups:
                pg['lr'] = lr * _lr_m(st)
            b, idx_p = _sample_balanced_batch_s63(train_data, bs_per_dom, rng_batch, dev, keys=keys_b)
            h_batch.update(json.dumps(idx_p, separators=(',', ':')).encode('utf-8'))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                loss = compute_cf_jepa_factual_loss_s63(model, b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if st in (1, 500, 1000, 2000, 3000, steps):
                print(f'  [cf_jepa_s63] step={st:4d}/{steps} L_fact={float(loss):.5f} ({(time.monotonic()-t0)/st:.3f}s/step)', flush=True)
            if st % int(eval_every) == 0 or st == int(steps):
                model.eval()
                v_losses = []
                with torch.no_grad():
                    for dom in OFFICIAL_DOMAINS_S54:
                        d = val_data[dom]
                        for lo in range(0, len(d['domain_id']), 64):
                            bv = {k: d[k][lo:lo + 64].to(dev) for k in keys_b}
                            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                                v_losses.append(float(compute_cf_jepa_factual_loss_s63(model, bv).item()))
                vl = float(np.mean(v_losses))
                val_curve.append(dict(step=st, val_factual_mse_t2=vl))
                print(f'  [VAL cf_jepa_s63 @{st:4d}] val_factual_mse_t2={vl:.5f}', flush=True)
                if vl < best_val:
                    best_val = vl
                    best_step = st
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        out_p = RES_S63 / 'wm_s63_cf_jepa_s63.pt'
        torch.save(dict(
            variant='cf_jepa_s63',
            n_params=n_params,
            seed=int(seed),
            steps=int(steps),
            best_step=int(best_step),
            best_val_loss=float(best_val),
            batch_sha256=h_batch.hexdigest(),
            wall_sec=float(time.monotonic() - t0),
            model_state=best_sd,
            val_curve=val_curve,
        ), out_p)
        print(f'[SAVED-S63] {out_p} (best_step={best_step}, val_mse={best_val:.5f})', flush=True)
        return out_p

    # `fork_jepa_s63` or `lewm_s63`
    use_fork = (variant == 'fork_jepa_s63')
    lam_sig = 0.09
    lam_fork = 0.01 if use_fork else 0.0
    lam_look = 1.0 if use_fork else 0.0

    model = PaperAlignedJEPAS59(act_block_dim=BLOCK_FLAT_DIM_S57, with_lookback=use_fork).to(dev)
    fit_jepa_norms_s63(model, train_data)
    sigreg = OfficialLeWMSIGReg().to(dev)
    n_params = int(sum(p.numel() for p in model.parameters()))
    lr = 2e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    warmup = 200

    def _lr_m(st):
        if st <= warmup:
            return max(0.05, st / float(warmup))
        p = min(1.0, (st - warmup) / float(max(1, steps - warmup)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

    best_val = 1e9
    best_step = 0
    best_sd = None
    val_curve = []
    print(f'[TRAIN-JEPA-S63] {variant} ({n_params:,} params, use_fork={use_fork}, lr={lr}, grad_clip=0.5, steps={steps})', flush=True)
    for st in range(1, int(steps) + 1):
        model.train()
        for pg in opt.param_groups:
            pg['lr'] = lr * _lr_m(st)
        b, idx_p = _sample_balanced_batch_s63(train_data, bs_per_dom, rng_batch, dev, keys=keys_b)
        h_batch.update(json.dumps(idx_p, separators=(',', ':')).encode('utf-8'))
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            loss, parts = compute_jepa_loss_s63(
                model, sigreg, b, use_fork=use_fork, lam_sig=lam_sig, lam_fork=lam_fork, lam_look=lam_look, return_parts=True,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        if st in (1, 500, 1000, 2000, 3000, steps):
            p_str = ' '.join(f'{k}={float(v):.4f}' for k, v in parts.items())
            print(f'  [{variant}] step={st:4d}/{steps} L={float(loss):.4f} ({p_str}) ({(time.monotonic()-t0)/st:.3f}s/step)', flush=True)
        if st % int(eval_every) == 0 or st == int(steps):
            model.eval()
            v_tot_l, v_pred_l, v_sig_l, v_fork_l, v_look_l = [], [], [], [], []
            with torch.no_grad(), torch.random.fork_rng(devices=([dev.index] if dev.type == 'cuda' else [])):
                torch.manual_seed(6399)
                if dev.type == 'cuda':
                    torch.cuda.manual_seed_all(6399)
                for dom in OFFICIAL_DOMAINS_S54:
                    d = val_data[dom]
                    for lo in range(0, len(d['domain_id']), 64):
                        bv = {k: d[k][lo:lo + 64].to(dev) for k in keys_b}
                        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                            vt, vp = compute_jepa_loss_s63(
                                model, sigreg, bv, use_fork=use_fork, lam_sig=lam_sig, lam_fork=lam_fork, lam_look=lam_look, return_parts=True,
                            )
                        v_tot_l.append(float(vt.item()))
                        v_pred_l.append(float(vp['l_pred'].item()))
                        v_sig_l.append(float(vp['l_sig'].item()))
                        if use_fork:
                            v_fork_l.append(float(vp['l_fork'].item()))
                            v_look_l.append(float(vp['l_look'].item()))
            vt_m = float(np.mean(v_tot_l))
            vp_m = float(np.mean(v_pred_l))
            vs_m = float(np.mean(v_sig_l))
            vf_m = float(np.mean(v_fork_l)) if v_fork_l else 0.0
            vl_m = float(np.mean(v_look_l)) if v_look_l else 0.0
            val_curve.append(dict(step=st, val_total=vt_m, val_l_pred=vp_m, val_l_sig=vs_m, val_l_fork=vf_m, val_l_look=vl_m))
            print(f'  [VAL {variant} @{st:4d}] val_tot={vt_m:.4f} pred={vp_m:.4f} sig={vs_m:.4f} fork={vf_m:.4f} look={vl_m:.4f}', flush=True)
            if vt_m < best_val:
                best_val = vt_m
                best_step = st
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Restore best Phase-1 weights, freeze strictly (`drift == 0.0`), and fit Phase-2 Train-Only RidgeCV State Decoder!
    model.load_state_dict(best_sd, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    ridge_dec = FrozenRidgeStateDecoderS63().to(dev).fit_from_train_split(model, train_data, dev)
    drift = max(float((best_sd[k] - v.detach().cpu()).abs().max().item()) for k, v in model.state_dict().items())
    assert drift == 0.0, f'Phase-2 leaked into Phase-1 JEPA backbone: drift={drift}'

    out_p = RES_S63 / f'wm_s63_{variant}.pt'
    torch.save(dict(
        variant=variant,
        config=dict(use_fork=use_fork, with_lookback=use_fork, lam_sig=lam_sig, lam_fork=lam_fork, lam_look=lam_look),
        n_params=n_params,
        seed=int(seed),
        steps=int(steps),
        best_step=int(best_step),
        best_val_loss=float(best_val),
        phase1_drift=float(drift),
        batch_sha256=h_batch.hexdigest(),
        wall_sec=float(time.monotonic() - t0),
        model_state=best_sd,
        ridge_decoder_state={k: v.detach().cpu().clone() for k, v in ridge_dec.state_dict().items()},
        val_curve=val_curve,
    ), out_p)
    print(f'[SAVED-S63] {out_p} (best_step={best_step}, drift={drift:.1e}, alphas={ridge_dec.alpha_used.cpu().tolist()})', flush=True)
    return out_p


def load_model_s63(name: str, device):
    if name in VARIANTS_S63:
        ck = torch.load(RES_S63 / f'wm_s63_{name}.pt', map_location='cpu', weights_only=False)
        m = PureNeuralSCMWhatIfV9(**ck['model_cfg']).to(device)
        m.load_state_dict(ck['state_dict'], strict=True)
        m.eval()
        return m, None, ck
    if name in ('cf_jepa_s63', 'cf_jepa_s63_prospective', 'cf_jepa_s63_eq6_hindsight'):
        ck = torch.load(RES_S63 / 'wm_s63_cf_jepa_s63.pt', map_location='cpu', weights_only=False)
        m = PaperAlignedCFJEPAS63(act_block_dim=BLOCK_FLAT_DIM_S57).to(device)
        m.load_state_dict(ck['model_state'], strict=True)
        m.eval()
        return m, None, ck
    if name in ('fork_jepa_s63', 'lewm_s63'):
        ck = torch.load(RES_S63 / f'wm_s63_{name}.pt', map_location='cpu', weights_only=False)
        m = PaperAlignedJEPAS59(act_block_dim=BLOCK_FLAT_DIM_S57, with_lookback=ck['config']['with_lookback']).to(device)
        m.load_state_dict(ck['model_state'], strict=True)
        m.eval()
        rd = FrozenRidgeStateDecoderS63().to(device)
        rd.load_state_dict(ck['ridge_decoder_state'], strict=True)
        rd.eval()
        return m, rd, ck
    raise ValueError(f'Unknown Stage 63 model: {name}')


# ── Unified 4-Way Evaluation (`M-ID`, `M-ID-DELTA`, Physical `RMSE/R²`) ──────────────────────

@torch.no_grad()
def evaluate_all_s63(device: str = 'cuda:0'):
    dev = torch.device(device)
    val_data = load_split_all8_s63('val')
    test_data = load_split_all8_s63('test')

    model_order = [
        'whatif_v9_main', 'ab_v9_no_switch', 'ab_v9_no_graph',
        'fork_jepa_s63', 'lewm_s63', 'cf_jepa_s63_prospective', 'cf_jepa_s63_eq6_hindsight',
    ]
    out = dict(val={}, test={}, mid_probes_test={}, meta={})

    for mk in model_order:
        ckpt_key = 'cf_jepa_s63' if mk.startswith('cf_jepa_s63') else mk
        if not (RES_S63 / f'wm_s63_{ckpt_key}.pt').exists():
            print(f'[SKIP] missing wm_s63_{ckpt_key}.pt', flush=True)
            continue
        m, rd, ck = load_model_s63(mk, dev)
        out['meta'][mk] = dict(
            n_params=int(ck['n_params']),
            best_step=int(ck['best_step']),
            steps=int(ck['steps']),
            wall_sec=float(ck.get('wall_sec', 0.0)),
        )
        for sp_name, sp_data in (('val', val_data), ('test', test_data)):
            if mk in VARIANTS_S63:
                pm, rm = predict_whatif_v9_split(m, sp_data, dev)
                disp_sl = slice(0, 3)
            elif mk in ('fork_jepa_s63', 'lewm_s63'):
                pm, rm = predict_jepa_split(m, rd, sp_data, dev)
                disp_sl = slice(0, 3)
            elif mk == 'cf_jepa_s63_prospective':
                pm, rm = predict_cf_jepa_split(m, sp_data, dev, mode='prospective')
                disp_sl = slice(0, 3)
            else:
                pm, rm = predict_cf_jepa_split(m, sp_data, dev, mode='eq6_hindsight')
                # Strictly exclude observed b0 from direct-motion scoring so H1 doesn't get trivial 0.0 error!
                disp_sl = slice(1, 3)

            ev = compute_decomposed_metrics_s63(mk, sp_data, pm, disp_branch_slice=disp_sl)
            out[sp_name][mk] = ev
            if sp_name == 'test':
                probes = compute_mid_probes_s63(sp_data, rm, mid_branch_idx=(1 if mk == 'cf_jepa_s63_eq6_hindsight' else 0))
                out['mid_probes_test'][mk] = probes
                h1, h5 = ev['summary']['H1'], ev['summary']['H5']
                ph1, ph5 = probes['summary']['H1'], probes['summary']['H5']
                print(
                    f'[TEST-S63] {mk:25s} | H1 PosEff={h1["Passive_PosEff_R2"]*100:+6.2f}% PosDisp={h1["Passive_PosDisp_R2"]*100:+6.2f}% '
                    f'| H5 PosEff={h5["Passive_PosEff_R2"]*100:+6.2f}% PosDisp={h5["Passive_PosDisp_R2"]*100:+6.2f}% '
                    f'| M-ID={ph1["M_ID_FullObs_R2"]*100:+6.2f}% M-ID-d(Obj)={ph1["M_ID_DELTA_PassivePos3_R2"]*100:+6.2f}%',
                    flush=True,
                )

    dump_strict_json(RES_S63 / 'eval_all_s63.json', out)
    print(f'[SAVED-STRICT-JSON] {RES_S63 / "eval_all_s63.json"}', flush=True)
    return out


# ── 100%-Coverage Trained Weight & Causal Graph Audit ─────────────────────────────────────────

@torch.no_grad()
def run_audit_s63(device: str = 'cuda:0'):
    dev = torch.device(device)
    test_data = load_split_all8_s63('test')

    cks_w = {v: torch.load(RES_S63 / f'wm_s63_{v}.pt', map_location='cpu', weights_only=False) for v in VARIANTS_S63}
    b_hashes = {v: cks_w[v]['batch_sha256'] for v in VARIANTS_S63}
    tf_hashes = {v: cks_w[v]['tf_sha256'] for v in VARIANTS_S63}
    parity_audit = dict(
        all3_batch_sha256_exact_match=(len(set(b_hashes.values())) == 1),
        all3_tf_sha256_exact_match=(len(set(tf_hashes.values())) == 1),
        batch_sha256_main=b_hashes['whatif_v9_main'],
        tf_sha256_main=tf_hashes['whatif_v9_main'],
        zero_delta_msg_keys=all(not any('delta_msg' in k for k in cks_w[v]['state_dict'].keys()) for v in VARIANTS_S63),
        zero_neural_exo_keys=all(not any('neural_exo' in k for k in cks_w[v]['state_dict'].keys()) for v in VARIANTS_S63),
    )

    m_main, _, _ = load_model_s63('whatif_v9_main', dev)

    # 1. Directed Causal Intervention #1: 2048/2048 contact-gate zeroing across all H=5 & all 18D
    pm_norm, _ = predict_whatif_v9_split(m_main, test_data, dev)
    ev_norm = compute_decomposed_metrics_s63('whatif_v9_main', test_data, pm_norm)
    orig_w, orig_b = m_main.edge_gate.weight.data.clone(), m_main.edge_gate.bias.data.clone()
    m_main.edge_gate.weight.data.zero_()
    m_main.edge_gate.bias.data.fill_(-100.0)
    pm_zero, _ = predict_whatif_v9_split(m_main, test_data, dev)
    ev_zero = compute_decomposed_metrics_s63('whatif_v9_main_zero_gate', test_data, pm_zero)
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

    # 2. Directed Causal Intervention #2: 1792/1792 Slot-6 Proprio causal ablation across all 7 robot domains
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

    # 3. Trained-weight 8-domain 25-substep conditional SE(2) diagnostic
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

    # 4. Undirected simulator contact-proxy summary (PushT wall-free!)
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

    # 5. Baseline Phase-1 isolation check
    base_audit = {}
    for bn in BASELINE_NAMES_S63:
        p = RES_S63 / f'wm_s63_{bn}.pt'
        if p.exists():
            ck = torch.load(p, map_location='cpu', weights_only=False)
            base_audit[bn] = dict(
                n_params=int(ck['n_params']),
                best_step=int(ck['best_step']),
                phase1_drift=float(ck.get('phase1_drift', 0.0)),
                wall_sec=float(ck.get('wall_sec', 0.0)),
            )

    audit = dict(
        mainline_parity_audit=parity_audit,
        directed_causal_zeroing_hook=zero_hook,
        directed_proprio_slot6_ablation=pro_abl,
        undirected_contact_proxy_summary=gp_summary,
        trained_se2_contact_diagnostic=se2_diag,
        baseline_audit=base_audit,
    )
    dump_strict_json(RES_S63 / 'trained_weight_audit_s63.json', audit)
    print(
        f'[AUDIT-S63] 2048/2048 zero_shortcut={zero_hook["zero_shortcut_verified"]} | '
        f'H1_gt_sim_auroc={gp_summary["H1"].get("gt_sim_edge_auroc", 0.0):.4f} '
        f'AP={gp_summary["H1"].get("gt_sim_edge_ap", 0.0):.4f} | '
        f'SE2_diag_pos={se2_diag["max_obj_pos_err_all8"]:.2e}',
        flush=True,
    )
    return audit


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train_whatif', 'train_baseline', 'eval_all', 'audit'])
    ap.add_argument('--variant', default='whatif_v9_main')
    ap.add_argument('--steps', type=int, default=3600)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--grad-accum', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1.5e-3)
    ap.add_argument('--wd-kin', type=float, default=1e-3)
    ap.add_argument('--wd-con', type=float, default=3e-3)
    ap.add_argument('--seed', type=int, default=6301)
    ap.add_argument('--eval-every', type=int, default=300)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--no-cudagraph', action='store_true')
    args = ap.parse_args()

    if args.cmd == 'train_whatif':
        train_whatif_v9_s63(
            args.variant, steps=args.steps, bs_per_dom=args.bs, grad_accum=args.grad_accum,
            lr=args.lr, wd_kin=args.wd_kin, wd_con=args.wd_con, seed=args.seed,
            eval_every=args.eval_every, device=args.device, use_cudagraph=(not args.no_cudagraph),
        )
    elif args.cmd == 'train_baseline':
        train_baseline_s63(args.variant, steps=args.steps, bs_per_dom=args.bs, seed=args.seed, eval_every=args.eval_every, device=args.device)
    elif args.cmd == 'eval_all':
        evaluate_all_s63(device=args.device)
    elif args.cmd == 'audit':
        run_audit_s63(device=args.device)


if __name__ == '__main__':
    main()
