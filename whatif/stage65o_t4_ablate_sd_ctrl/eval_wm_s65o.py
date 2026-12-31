"""Stage 65o Comprehensive World Model Evaluator (`eval_wm_s65o.py`).

Evaluates ANY Stage 65o checkpoint (Theme 3 8-domain 4-switch ablations + Theme 4b 4 single-domain 196k WMs)
OR read-only Stage 65m `t4_hist6` reference across ALL required metrics:
  1. Nominal (`data/stage65/*_test.pt`), Wide-Physics ID (`data/stage65m/eval_splits/*_test_phys_id.pt`),
     Wide-Physics OOD (`data/stage65m/eval_splits/*_test_phys_ood.pt`):
       - Full / Ego (Robot) / Passive `PosDisp_R2`, `PosEff_R2`, `PosDisp_RMSE`, `PosEff_RMSE` for BOTH `H1` & `H5`
         (Ego/Robot RMSE computed independently in Stage 65o without modifying historical Stage 65m code!)
       - Contact AP & AUROC BOTH in identical `H1_mean` aggregation (`contact_H1_mean_ap`, `contact_H1_mean_auroc`),
         plus `H1_max` companion clearly labeled
       - `M-ID` and `M-ID-Delta` (`FullObs`, `EgoPos3`, `PassivePos3`)
  2. Deconfounded Physical Abduction:
       - Protocol 1A Exact Same-Root Physics Twin (`all_roots` & `phys_excited_f0`, H1 & H5)
       - Protocol 1B Offline Kin-Matched Donor Decomposition (Stage 65m comparability, reading exact `net_pure_phys_gap_eff_r2`)
       - Protocol 1B STRICT Causal-Past-Only Companion (`eval_protocol_1b_strict_past_only_s65o`):
           * Same-episode donors strictly require `step_j < step_i` (so donor transition `t_j -> t_j+1` ends at `<= t_i`)
           * Matching descriptor built EXCLUSIVELY from target root & past history (`ent_hist`, `hist_valid`) —
             ZERO `ent_fut`, ZERO `pro_fut`, ZERO `gt_contact_fut`, ZERO target future information!
  3. Episode persistence & physics probes (ID & OOD) + real 6-step `hist_valid` coverage stats (zero duplicated frames!).
"""
import argparse
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage65.train_and_eval_s65 import load_split_all8_s65
from whatif.stage65l_abduct_ctrl.abduct_loss_s65l import (
    PROSPECTIVE_INPUT_WHITELIST_S65L,
    predict_whatif_prospective_strict_s65l,
    recompute_prior_g_s65l,
)
from whatif.stage65m_seven.eval_abduct_deconfounded_s65m import (
    PHYS_TWIN_EVAL_PATH_S65M,
    _posthoc_abduct_one_f0,
    _score_b12_modes,
    _slice_hist_for_model,
    eval_kin_matched_donor_decomp_s65m,
    eval_same_root_phys_twin_s65m,
)
from whatif.stage65m_seven.eval_seven_s65m import (
    align_split_hist_for_model_s65m,
    compute_decomposed_metrics_s65m,
    eval_pwsb_episode_persistence_and_probe_s65m,
)
from whatif.stage65m_seven.train_seven_s65m import ckpt_path_s65m, load_model_s65m, load_stage65m_eval_split
from whatif.stage65n_hist6_pwsb_ctrl.eval_s65n import (
    _audit_canonical_p1b_future_donors_s65n,
    build_mid_repr_map_s65n,
    compute_hist_valid_stats_s65n,
    compute_mid_probes_s65n,
    compute_unified_contact_and_kin2passive_s65n,
    file_sha256_s65n,
)
from whatif.stage65n_hist6_pwsb_ctrl.model_s65n import WhatIfS65N
from whatif.stage65o_t4_ablate_sd_ctrl import CKPT_DIR_S65O, RES_S65O
from whatif.stage65o_t4_ablate_sd_ctrl.gpu_health_s65o import resolve_and_assert_cuda_gpu_s65o


def load_model_s65o(arm_name: str, device, seed: int = 6501, ref_stage65m: bool = False):
    if ref_stage65m:
        p = ckpt_path_s65m(arm_name, seed=seed)
        m, ck = load_model_s65m(arm_name, device, seed=seed)
        return m, ck, p
    p = CKPT_DIR_S65O / f'wm_s65o_{arm_name}_s{int(seed)}.pt'
    ck = torch.load(p, map_location='cpu', weights_only=False)
    m = WhatIfS65N(**ck['model_cfg']).to(device)
    m.load_state_dict(ck['state_dict'], strict=True)
    m.eval()
    return m, ck, p


def _rmse_flat(pred: torch.Tensor, true: torch.Tensor) -> float:
    if pred.numel() == 0:
        return float('nan')
    return float((pred.float() - true.float()).pow(2).mean().sqrt().item())


def compute_ego_and_full_rmse_s65o(split_al: Dict[str, dict], pred_map: Dict[str, dict]) -> dict:
    """Compute exact H1 & H5 `PosDisp_RMSE` and `PosEff_RMSE` for Robot/Ego, Passive, and All slots directly
    in Stage 65o (leaving Stage 65m untouched!), matching Stage 65m's exact branch & valid-pair definitions."""
    dom_list = [d for d in OFFICIAL_DOMAINS_S54 if d in split_al and d in pred_map]
    per_domain = {}
    for dom in dom_list:
        d = split_al[dom]
        p = pred_map[dom]
        y_pred = (p['pose'] if isinstance(p, dict) else p[0]).float().cpu()  # (N, 3, H, S, D)
        x0 = d['ent_hist'][:, -1].float()              # (N, S, D)
        y_true = d['ent_fut'].float()                  # (N, 3, H, S, D)
        vs = d['valid_step_fut'].float() > 0.5         # (N, 3, H)
        role = d['role'][0].float()                    # (S, R)
        is_obj = role[:, 0] > 0.5
        is_rob = role[:, 1] > 0.5
        is_all = is_obj | is_rob

        dom_out = {}
        for h_tag, h_idx in (('H1', 0), ('H5', 4)):
            if h_idx >= int(y_true.shape[2]):
                continue
            v_b = vs[:, :, h_idx]                                      # (N, 3)
            v_p01 = vs[:, 0, h_idx] & vs[:, 1, h_idx]
            v_p02 = vs[:, 0, h_idx] & vs[:, 2, h_idx]
            v_p12 = vs[:, 1, h_idx] & vs[:, 2, h_idx]

            yt_h = y_true[:, :, h_idx, :, :3]                          # (N, 3, S, 3)
            yp_h = y_pred[:, :, h_idx, :, :3]
            x0_e = x0[:, None, :, :3].expand_as(yt_h)

            dp_t_all_b = (yt_h - x0_e)[v_b]                            # (M_b, S, 3)
            dp_p_all_b = (yp_h - x0_e)[v_b]

            ef_t_all_p = torch.cat([
                (yt_h[:, 0] - yt_h[:, 1])[v_p01],
                (yt_h[:, 0] - yt_h[:, 2])[v_p02],
                (yt_h[:, 1] - yt_h[:, 2])[v_p12],
            ], dim=0)                                                  # (M_p, S, 3)
            ef_p_all_p = torch.cat([
                (yp_h[:, 0] - yp_h[:, 1])[v_p01],
                (yp_h[:, 0] - yp_h[:, 2])[v_p02],
                (yp_h[:, 1] - yp_h[:, 2])[v_p12],
            ], dim=0)

            dom_out[h_tag] = dict(
                Robot_PosDisp_RMSE=_rmse_flat(dp_p_all_b[:, is_rob], dp_t_all_b[:, is_rob]),
                Robot_PosEff_RMSE=_rmse_flat(ef_p_all_p[:, is_rob], ef_t_all_p[:, is_rob]),
                Passive_PosDisp_RMSE=_rmse_flat(dp_p_all_b[:, is_obj], dp_t_all_b[:, is_obj]),
                Passive_PosEff_RMSE=_rmse_flat(ef_p_all_p[:, is_obj], ef_t_all_p[:, is_obj]),
                All_PosDisp_RMSE=_rmse_flat(dp_p_all_b[:, is_all], dp_t_all_b[:, is_all]),
                All_PosEff_RMSE=_rmse_flat(ef_p_all_p[:, is_all], ef_t_all_p[:, is_all]),
            )
        per_domain[dom] = dom_out

    summary = {}
    for h_tag in ('H1', 'H5'):
        keys = [k for k in per_domain[dom_list[0]].get(h_tag, {}).keys()] if dom_list else []
        summary[h_tag] = {
            k: float(np.nanmean([per_domain[d][h_tag][k] for d in dom_list if h_tag in per_domain[d]]))
            for k in keys
        }
    return dict(domains=dom_list, summary=summary, per_domain=per_domain)


def _build_strict_past_only_descriptor_s65o(d: dict, dom: str) -> np.ndarray:
    """Build target root matching descriptor EXCLUSIVELY from THAT SINGLE ROOT's root-time `t` & past history
    (`ent_hist`, `hist_valid`) using FIXED physical/dimensionless constants (ZERO whole-split mean/std statistics,
    ZERO `ent_fut`, ZERO `pro_fut`, ZERO `gt_contact_fut`, ZERO cross-root future coupling!).
    Linear velocity is read strictly from Stage 57 channels `9:12` (NOT `3:6` 6D rotation!), zeroed on non-vel domains."""
    eh = d['ent_hist'].float().cpu().numpy()       # (N, H_f, S, D)
    hv = d['hist_valid'].float().cpu().numpy()     # (N, H_f)
    role = d['role'][0].float().cpu().numpy()      # (S, R)
    is_obj = role[:, 0] > 0.5
    is_ee = role[:, 1] > 0.5
    has_vel = dom not in ('pusht', 'ogbench_single', 'ogbench_double')

    x0 = eh[:, -1]                                 # root state at t
    p_obj = x0[:, is_obj, :3]                      # (N, n_o, 3)
    p_ee = x0[:, is_ee, :3]                        # (N, n_e, 3)
    if has_vel and x0.shape[-1] >= 12:
        v_obj = x0[:, is_obj, 9:12]                # Stage 57 channels 9:12 = linear velocity!
        v_ee = x0[:, is_ee, 9:12]
    else:
        v_obj = np.zeros_like(p_obj)
        v_ee = np.zeros_like(p_ee)

    # Past 1-step root displacement (t-1 -> t), strictly zeroed if frame t-1 is invalid
    if eh.shape[1] >= 2:
        has_prev = (hv[:, -2] > 0.5).astype(np.float32)[:, None, None]
        dp_obj_past = (p_obj - eh[:, -2][:, is_obj, :3]) * has_prev
        dp_ee_past = (p_ee - eh[:, -2][:, is_ee, :3]) * has_prev
    else:
        dp_obj_past = np.zeros_like(p_obj)
        dp_ee_past = np.zeros_like(p_ee)

    # Pairwise EE-to-object minimum distance & relative vector at root time t (purely root-observable!)
    diff_eo = p_ee[:, :, None, :] - p_obj[:, None, :, :]   # (N, n_e, n_o, 3)
    dist_eo = np.linalg.norm(diff_eo, axis=-1)              # (N, n_e, n_o)
    min_dist = dist_eo.min(axis=(1, 2), keepdims=False)[:, None]  # (N, 1)
    rel_mean = diff_eo.mean(axis=(1, 2))                    # (N, 3)

    # Fixed domain-independent dimensionless scaling (ent_hist is already Stage 57 normalized to O(1);
    # ZERO test-split mean/std estimation so future roots CANNOT influence any earlier root's descriptor!)
    feats = np.concatenate([
        min_dist / 0.5,
        rel_mean / 1.0,
        (v_obj / 1.0).reshape(eh.shape[0], -1),
        (v_ee / 1.0).reshape(eh.shape[0], -1),
        (dp_obj_past / 0.5).reshape(eh.shape[0], -1),
        (dp_ee_past / 0.5).reshape(eh.shape[0], -1),
    ], axis=-1).astype(np.float32)
    return feats


def _select_strict_past_only_donor_pair_s65o(
    d: dict,
    dom: str,
    same_phys_max_linf: float = 1e-6,
    diff_phys_min_linf: float = 0.15,
    max_kin_dist: float = 3.5,
    max_caliper_gap: float = 0.75,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """100% STRICT causal-past-only Protocol 1B donor matcher:
      - Matching descriptor uses ONLY that single root's state & past history (`ent_hist`, `hist_valid`) with
        FIXED scaling constants (ZERO whole-split stats, ZERO target future info!).
      - Linear velocity read strictly from Stage 57 channels `9:12` (zeroed on non-vel domains).
      - Exact Stage 65m/65n same-physics threshold (`same_phys_max_linf = 1e-6`).
      - Same-episode donors strictly satisfy `step_j < step_i` (so donor transition `t_j -> t_j+1` ends at `<= t_i`)."""
    n = int(len(d['domain_id']))
    seeds = d['ep_seed'].cpu().numpy()
    steps = d['ep_step'].cpu().numpy()
    phys = d['phys_params'].float().cpu().numpy()
    # Donor `j` must have a valid donor transition `f0` for post-hoc donor abduction (checked ONLY on donor `j`, never target future!)
    vf0_donor = (d['valid_step_fut'][:, 0, 0] > 0.5).cpu().numpy()
    kin_past = _build_strict_past_only_descriptor_s65o(d, dom)

    d_kin = np.linalg.norm(kin_past[:, None, :] - kin_past[None, :, :], axis=-1)
    d_phys = np.max(np.abs(phys[:, None, :] - phys[None, :, :]), axis=-1)

    same_idx = np.zeros((n,), dtype=np.int64)
    diff_idx = np.zeros((n,), dtype=np.int64)
    valid_pair = np.zeros((n,), dtype=bool)
    n_same_ep_past, n_diff_ep_same_phys = 0, 0
    max_same_phys_obs = 0.0

    for i in range(n):
        cand_same = [
            j for j in range(n)
            if j != i and vf0_donor[j]
            and d_phys[i, j] <= same_phys_max_linf and d_kin[i, j] <= max_kin_dist
            and ((int(seeds[j]) != int(seeds[i])) or (int(steps[j]) < int(steps[i])))
        ]
        cand_diff = [
            j for j in range(n)
            if j != i and vf0_donor[j]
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
        assert float(d_phys[i, js]) <= same_phys_max_linf
        max_same_phys_obs = max(max_same_phys_obs, float(d_phys[i, js]))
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
            same_phys_max_linf=float(same_phys_max_linf),
            max_matched_same_phys_linf=float(max_same_phys_obs),
            zero_target_future_in_matching=True,
            fixed_scale_no_split_stats=True,
            vel_channels='9:12',
            descriptor_inputs=['ent_hist', 'hist_valid'],
            valid_mask=torch.from_numpy(valid_pair),
        ),
    )


@torch.no_grad()
def eval_protocol_1b_strict_past_only_s65o(model, split_dict: dict, dev: torch.device, bs: int = 32, domains=None) -> dict:
    """100% STRICT causal-past-only Protocol 1B evaluation (ZERO target future state or contact in matching!)."""
    model.eval()
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)
    posthoc_keys = PROSPECTIVE_INPUT_WHITELIST_S65L + ('ent_fut', 'pro_fut', 'valid_step_fut')
    per_dom = {}
    total_valid_pairs = 0
    for dom in dom_list:
        d = split_dict[dom]
        n = int(len(d['domain_id']))
        role = d['role'][0]
        is_obj = role[:, 0] > 0.5
        is_ee = role[:, 1] > 0.5
        same_idx, diff_idx, pair_audit = _select_strict_past_only_donor_pair_s65o(d, dom)
        vm = pair_audit.pop('valid_mask')
        total_valid_pairs += int(pair_audit['n_valid_matched_pairs'])

        if int(pair_audit['n_valid_matched_pairs']) == 0:
            per_dom[dom] = dict(pair_audit=pair_audit, H1={}, H5={})
            continue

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
            donor_same_phys_strict_past_b12=torch.cat(p_same_l, dim=0),
            donor_diff_phys_strict_past_b12=torch.cat(p_diff_l, dim=0),
        )
        sc = _score_b12_modes(
            modes, d['ent_hist'][:, -1:].float(), d['ent_fut'][:, [1, 2]].float(),
            d['valid_step_fut'][:, [1, 2]] > 0.5, d['valid_step_fut'][:, 0, 0] > 0.5,
            is_obj, is_ee, subset_mask=vm,
        )
        for h_tag in ('H1', 'H5'):
            r = sc.get(h_tag, {})
            if 'donor_same_phys_strict_past_b12' in r and 'donor_diff_phys_strict_past_b12' in r:
                r['net_pure_phys_gap_eff_r2'] = float(
                    r['donor_same_phys_strict_past_b12']['obj_eff_r2'] - r['donor_diff_phys_strict_past_b12']['obj_eff_r2']
                )
        per_dom[dom] = dict(pair_audit=pair_audit, **sc)

    summary = {}
    for h_tag in ('H1', 'H5'):
        vals = [
            per_dom[d][h_tag]['net_pure_phys_gap_eff_r2']
            for d in dom_list
            if h_tag in per_dom[d]
            and 'net_pure_phys_gap_eff_r2' in per_dom[d][h_tag]
            and math.isfinite(float(per_dom[d][h_tag]['net_pure_phys_gap_eff_r2']))
        ]
        summary[h_tag] = dict(
            n_domains_valid=len(vals),
            total_valid_matched_pairs=int(total_valid_pairs),
            net_pure_phys_gap_eff_r2=(float(np.mean(vals)) if vals else None),
        )
    return dict(
        strict_causal_past_only_enforced=True,
        zero_target_future_in_matching=True,
        total_valid_matched_pairs=int(total_valid_pairs),
        summary=summary,
        per_domain=per_dom,
    )


def _extract_headline_s65o(
    met_nom, rmse_nom, uc_nom, mid_nom,
    met_pid, rmse_pid, uc_pid, mid_pid,
    met_pood, rmse_pood, uc_pood, mid_pood,
    r1a, r1b, r1b_strict,
) -> dict:
    """Flat, unambiguous, strictly validated headline summary guaranteeing:
      - Full / Ego (Robot) / Passive `disp_r2`, `eff_r2`, `disp_rmse`, `eff_rmse` for BOTH `H1` & `H5`!
      - Contact AP & AUROC in IDENTICAL `H1_mean` aggregation (`H1_mean_ee_to_obj_ap` & `H1_mean_ee_to_obj_auroc`)!
      - Exact Protocol 1B key `net_pure_phys_gap_eff_r2` with valid domain / pair disclosure!"""
    def _split_block(met, rmse_d, uc, mid):
        h1, h5 = met['summary']['H1'], met['summary']['H5']
        r1, r5 = rmse_d['summary']['H1'], rmse_d['summary']['H5']
        return dict(
            # H1 Full / Ego(Robot) / Passive: R2, effR2, disp RMSE, eff RMSE
            H1_full_disp_r2=h1['All_PosDisp_R2'],
            H1_full_eff_r2=h1['All_PosEff_R2'],
            H1_full_disp_rmse=r1['All_PosDisp_RMSE'],
            H1_full_eff_rmse=r1['All_PosEff_RMSE'],
            H1_full_rmse=r1['All_PosEff_RMSE'],
            H1_ego_disp_r2=h1['Robot_PosDisp_R2'],
            H1_ego_eff_r2=h1['Robot_PosEff_R2'],
            H1_ego_disp_rmse=r1['Robot_PosDisp_RMSE'],
            H1_ego_eff_rmse=r1['Robot_PosEff_RMSE'],
            H1_ego_rmse=r1['Robot_PosEff_RMSE'],
            H1_passive_disp_r2=h1['Passive_PosDisp_R2'],
            H1_passive_eff_r2=h1['Passive_PosEff_R2'],
            H1_passive_disp_rmse=r1['Passive_PosDisp_RMSE'],
            H1_passive_eff_rmse=r1['Passive_PosEff_RMSE'],
            # H5 Full / Ego(Robot) / Passive: R2, effR2, disp RMSE, eff RMSE
            H5_full_disp_r2=h5['All_PosDisp_R2'],
            H5_full_eff_r2=h5['All_PosEff_R2'],
            H5_full_disp_rmse=r5['All_PosDisp_RMSE'],
            H5_full_eff_rmse=r5['All_PosEff_RMSE'],
            H5_ego_disp_r2=h5['Robot_PosDisp_R2'],
            H5_ego_eff_r2=h5['Robot_PosEff_R2'],
            H5_ego_disp_rmse=r5['Robot_PosDisp_RMSE'],
            H5_ego_eff_rmse=r5['Robot_PosEff_RMSE'],
            H5_passive_disp_r2=h5['Passive_PosDisp_R2'],
            H5_passive_eff_r2=h5['Passive_PosEff_R2'],
            H5_passive_disp_rmse=r5['Passive_PosDisp_RMSE'],
            H5_passive_eff_rmse=r5['Passive_PosEff_RMSE'],
            # Contact AP & AUROC BOTH in `H1_mean` aggregation (+ explicit `H1_max` companion)
            contact_H1_mean_ap=uc['summary']['H1_mean_ee_to_obj_ap'],
            contact_H1_mean_auroc=uc['summary']['H1_mean_ee_to_obj_auroc'],
            contact_H1_max_ap=uc['summary']['H1_max_ee_to_obj_ap'],
            contact_H1_max_auroc=uc['summary']['H1_max_ee_to_obj_auroc'],
            # M-ID & M-ID-Delta
            M_ID_FullObs_R2=mid['summary']['H1']['M_ID_FullObs_R2'],
            M_ID_DELTA_FullObs_R2=mid['summary']['H1']['M_ID_DELTA_FullObs_R2'],
            M_ID_EgoPos3_R2=mid['summary']['H1']['M_ID_EgoPos3_R2'],
            M_ID_DELTA_EgoPos3_R2=mid['summary']['H1']['M_ID_DELTA_EgoPos3_R2'],
            M_ID_PassivePos3_R2=mid['summary']['H1']['M_ID_PassivePos3_R2'],
            M_ID_DELTA_PassivePos3_R2=mid['summary']['H1']['M_ID_DELTA_PassivePos3_R2'],
        )

    def _require_nonneg_int(mapping: dict, key: str, label: str) -> int:
        if not isinstance(mapping, dict) or key not in mapping:
            raise ValueError(f'Headline abduction validation failed ({label}): missing required field {key!r}')
        raw = mapping[key]
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise ValueError(
                f'Headline abduction validation failed ({label}): {key!r} must be non-bool non-negative int, '
                f'got {raw!r} ({type(raw).__name__})'
            )
        return raw

    r1b_h1 = r1b.get('summary', {}).get('H1', {})
    r1b_per_dom = r1b.get('per_domain', {})
    r1b_n_valid = _require_nonneg_int(r1b_h1, 'n_domains_valid', 'p1b_offline.H1')
    r1b_tot_pairs = int(
        r1b.get('future_donor_audit', {}).get(
            'total_valid_pairs',
            sum(int(d_v.get('pair_audit', {}).get('n_valid_matched_pairs', 0)) for d_v in r1b_per_dom.values() if isinstance(d_v, dict)),
        )
    )
    r1b_strict_h1 = r1b_strict.get('summary', {}).get('H1', {})
    r1b_strict_n_valid = _require_nonneg_int(r1b_strict_h1, 'n_domains_valid', 'p1b_strict_past.H1')

    hl = dict(
        nominal=_split_block(met_nom, rmse_nom, uc_nom, mid_nom),
        wide_phys_id=_split_block(met_pid, rmse_pid, uc_pid, mid_pid),
        wide_phys_ood=_split_block(met_pood, rmse_pood, uc_pood, mid_pood),
        abduction=dict(
            twin_1a_all_H1_delta_eff_r2=r1a['summary']['all_roots']['H1'].get('delta_pure_phys_true_vs_twin_obj_eff_r2'),
            twin_1a_exc_H1_delta_eff_r2=r1a['summary']['phys_excited_f0']['H1'].get('delta_pure_phys_true_vs_twin_obj_eff_r2'),
            twin_1a_exc_H5_delta_eff_r2=r1a['summary']['phys_excited_f0']['H5'].get('delta_pure_phys_true_vs_twin_obj_eff_r2'),
            p1b_ood_offline_net_phys_delta=r1b_h1.get('net_pure_phys_gap_eff_r2'),
            p1b_ood_offline_n_domains_valid=r1b_n_valid,
            p1b_ood_offline_total_pairs=r1b_tot_pairs,
            p1b_ood_causal_past_net_phys_delta=r1b_strict_h1.get('net_pure_phys_gap_eff_r2'),
            p1b_ood_causal_past_n_domains_valid=r1b_strict_n_valid,
            p1b_ood_causal_past_total_pairs=int(r1b_strict.get('total_valid_matched_pairs', 0)),
        ),
    )

    # Strict pre-save structural validation: prediction, contact, M-ID/Delta, AND conditional abduction integrity!
    req_split_keys = (
        'H1_full_disp_r2', 'H1_full_eff_r2', 'H1_full_disp_rmse', 'H1_full_eff_rmse',
        'H1_ego_disp_r2', 'H1_ego_eff_r2', 'H1_ego_disp_rmse', 'H1_ego_eff_rmse',
        'H1_passive_disp_r2', 'H1_passive_eff_r2', 'H1_passive_disp_rmse', 'H1_passive_eff_rmse',
        'H5_full_disp_r2', 'H5_full_eff_r2', 'H5_full_disp_rmse', 'H5_full_eff_rmse',
        'H5_ego_disp_r2', 'H5_ego_eff_r2', 'H5_ego_disp_rmse', 'H5_ego_eff_rmse',
        'H5_passive_disp_r2', 'H5_passive_eff_r2', 'H5_passive_disp_rmse', 'H5_passive_eff_rmse',
        'contact_H1_mean_ap', 'contact_H1_mean_auroc',
        'M_ID_FullObs_R2', 'M_ID_DELTA_FullObs_R2',
        'M_ID_EgoPos3_R2', 'M_ID_DELTA_EgoPos3_R2',
        'M_ID_PassivePos3_R2', 'M_ID_DELTA_PassivePos3_R2',
    )
    for sp_name in ('nominal', 'wide_phys_id', 'wide_phys_ood'):
        blk = hl[sp_name]
        for rk in req_split_keys:
            v = blk.get(rk)
            if v is None or not math.isfinite(float(v)):
                raise ValueError(f'Headline validation failed: {sp_name}.{rk} = {v!r}')

    abd = hl['abduction']
    for ak in ('twin_1a_all_H1_delta_eff_r2', 'twin_1a_exc_H1_delta_eff_r2', 'twin_1a_exc_H5_delta_eff_r2'):
        v = abd.get(ak)
        if v is None or not math.isfinite(float(v)):
            raise ValueError(f'Headline abduction validation failed: {ak} = {v!r}')
    for val_k, nd_k in (
        ('p1b_ood_offline_net_phys_delta', 'p1b_ood_offline_n_domains_valid'),
        ('p1b_ood_causal_past_net_phys_delta', 'p1b_ood_causal_past_n_domains_valid'),
    ):
        nd = abd.get(nd_k)
        if isinstance(nd, bool) or not isinstance(nd, int) or nd < 0:
            raise ValueError(f'Headline abduction validation failed: {nd_k} = {nd!r}')
        val = abd.get(val_k)
        if nd > 0:
            if val is None or not math.isfinite(float(val)):
                raise ValueError(f'Headline abduction validation failed: {nd_k}={nd} > 0 but {val_k}={val!r}')
        else:
            if val is not None and not math.isfinite(float(val)):
                raise ValueError(f'Headline abduction validation failed: non-finite {val_k}={val!r}')
    return hl


def _fmt_pp(v) -> str:
    if v is None or not math.isfinite(float(v)):
        return '  N/A '
    return f'{float(v)*100:+5.2f}pp'


def eval_wm_arm_s65o(
    arm_name: str,
    seed: int = 6501,
    device: str = 'cuda:0',
    gpu_uuid: Optional[str] = None,
    ref_stage65m: bool = False,
    out_path: Optional[Path] = None,
) -> dict:
    dev = torch.device(device)
    RES_S65O.mkdir(parents=True, exist_ok=True)
    ecc_trace = []
    ecc_p = RES_S65O / f'ecc_anomaly_eval_{arm_name}_s{int(seed)}_pid{os.getpid()}.json'
    ecc_s = resolve_and_assert_cuda_gpu_s65o(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'eval_s65o_{arm_name}_start',
    )
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    t0 = time.monotonic()
    model, ck, ckpt_p = load_model_s65o(arm_name, dev, seed=seed, ref_stage65m=ref_stage65m)
    ckpt_fsha = file_sha256_s65n(ckpt_p)
    spec = ck.get('spec', {})
    doms = list(spec.get('domains', OFFICIAL_DOMAINS_S54))
    hist_steps = int(ck['model_cfg']['hist_steps'])

    nom_all = load_split_all8_s65('test')
    nom_raw = {d: nom_all[d] for d in doms}
    nom_al, nom_mode = align_split_hist_for_model_s65m(nom_raw, hist_steps)
    nom_hstats = compute_hist_valid_stats_s65n(nom_al, doms)
    pm_nom, _ = predict_whatif_prospective_strict_s65l(model, nom_al, dev, bs=64)
    met_nom = compute_decomposed_metrics_s65m(arm_name, nom_al, pm_nom)
    rmse_nom = compute_ego_and_full_rmse_s65o(nom_al, pm_nom)
    uc_nom = compute_unified_contact_and_kin2passive_s65n(model, nom_al, dev, doms, gate_soft=0.25)
    mid_nom = compute_mid_probes_s65n(nom_al, build_mid_repr_map_s65n(nom_al, pm_nom, dev, doms), doms)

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
    rmse_pid = compute_ego_and_full_rmse_s65o(pid_al, pm_pid)
    uc_pid = compute_unified_contact_and_kin2passive_s65n(model, pid_al, dev, doms, gate_soft=0.25)
    mid_pid = compute_mid_probes_s65n(pid_al, build_mid_repr_map_s65n(pid_al, pm_pid, dev, doms), doms)

    pm_pood, _ = predict_whatif_prospective_strict_s65l(model, pood_al, dev, bs=64)
    met_pood = compute_decomposed_metrics_s65m(arm_name, pood_al, pm_pood)
    rmse_pood = compute_ego_and_full_rmse_s65o(pood_al, pm_pood)
    uc_pood = compute_unified_contact_and_kin2passive_s65n(model, pood_al, dev, doms, gate_soft=0.25)
    mid_pood = compute_mid_probes_s65n(pood_al, build_mid_repr_map_s65n(pood_al, pm_pood, dev, doms), doms)

    twin_data = torch.load(PHYS_TWIN_EVAL_PATH_S65M, map_location='cpu', weights_only=False)
    r1a = eval_same_root_phys_twin_s65m(model, twin_data, dev, bs=32, domains=doms)
    r1b_ood = eval_kin_matched_donor_decomp_s65m(model, test_pood_raw, dev, bs=32, domains=doms)
    r1b_ood['future_donor_audit'] = _audit_canonical_p1b_future_donors_s65n(test_pood_raw, doms)
    r1b_ood_strict = eval_protocol_1b_strict_past_only_s65o(model, test_pood_raw, dev, bs=32, domains=doms)

    ep_probe_id = eval_pwsb_episode_persistence_and_probe_s65m(model, val_pid_raw, test_pid_raw, dev, domains=doms)
    ep_probe_ood = eval_pwsb_episode_persistence_and_probe_s65m(model, val_pood_raw, test_pood_raw, dev, domains=doms)

    # Validate complete headline BEFORE saving JSON!
    headline = _extract_headline_s65o(
        met_nom, rmse_nom, uc_nom, mid_nom,
        met_pid, rmse_pid, uc_pid, mid_pid,
        met_pood, rmse_pood, uc_pood, mid_pood,
        r1a, r1b_ood, r1b_ood_strict,
    )

    resolve_and_assert_cuda_gpu_s65o(
        dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_p, context=f'eval_s65o_{arm_name}_end',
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
        meta=dict(
            theme=spec.get('theme', 'stage65m_ref' if ref_stage65m else None),
            role=spec.get('role', 'Stage 65m T4_hist6 reference' if ref_stage65m else None),
            init_mode=spec.get('init_mode', 'stage65m_ref' if ref_stage65m else None),
            data_mode=spec.get('data_mode', 'wide5x_all8' if ref_stage65m else None),
            n_train_roots=int(ck.get('n_train_roots', 327680)),
            abduct_loss_weight=float(spec.get('abduct_loss_weight', 1.0)),
            use_graph_hist_abd=bool(ck['model_cfg'].get('use_graph_hist_abd', False)),
            use_actor_graph_hist=bool(ck['model_cfg'].get('use_actor_graph_hist', False)),
            use_substep_act_seq=bool(ck['model_cfg'].get('use_substep_act_seq', False)),
            train_wall_sec=float(ck.get('wall_sec', 0.0)),
            cudagraph_train_meta=ck.get('cudagraph_meta', None),
        ),
        eval_hist_modes=dict(nominal=nom_mode, wide_phys_id=pid_mode, wide_phys_ood=pood_mode),
        eval_hist_stats=dict(nominal=nom_hstats, wide_phys_id=pid_hstats, wide_phys_ood=pood_hstats),
        headline_summary=headline,
        gpu_ref=gpu_ref,
        ecc_trace=ecc_trace,
        train_gpu_ref=ck.get('gpu_ref', None),
        train_ecc_trace=ck.get('ecc_trace', None),
        wall_sec=float(time.monotonic() - t0),
        nominal_test=met_nom,
        nominal_rmse_full_ego_passive=rmse_nom,
        nominal_unified_contact=uc_nom,
        nominal_mid_probes=mid_nom,
        wide_phys_id_test=met_pid,
        wide_phys_id_rmse_full_ego_passive=rmse_pid,
        wide_phys_id_unified_contact=uc_pid,
        wide_phys_id_mid_probes=mid_pid,
        wide_phys_ood_test=met_pood,
        wide_phys_ood_rmse_full_ego_passive=rmse_pood,
        wide_phys_ood_unified_contact=uc_pood,
        wide_phys_ood_mid_probes=mid_pood,
        protocol_1a_same_root_phys_twin=r1a,
        protocol_1b_kin_matched_wide_ood=r1b_ood,
        protocol_1b_strict_causal_past_only_wide_ood=r1b_ood_strict,
        episode_persistence_and_probe_id=ep_probe_id,
        episode_persistence_and_probe_ood=ep_probe_ood,
    )
    out_p = out_path if out_path is not None else (RES_S65O / f'eval_wm_{arm_name}_s{int(seed)}.json')
    tmp_p = out_p.with_name(f'{out_p.name}.pid{os.getpid()}.tmp')
    dump_strict_json(tmp_p, rec)
    os.replace(tmp_p, out_p)

    hi = headline['wide_phys_id']
    ho = headline['wide_phys_ood']
    ab = headline['abduction']
    print(
        f'[EVAL-S65O] {arm_name:30s} | ID H1/H5={hi["H1_passive_eff_r2"]*100:5.2f}/{hi["H5_passive_eff_r2"]*100:5.2f}% '
        f'EgoRMSE={hi["H1_ego_eff_rmse"]:.4f} OOD H1/H5={ho["H1_passive_eff_r2"]*100:5.2f}/{ho["H5_passive_eff_r2"]*100:5.2f}% | '
        f'ContactMean AP/AUROC={hi["contact_H1_mean_ap"]*100:5.2f}/{hi["contact_H1_mean_auroc"]*100:5.2f}% | '
        f'TwinExc={_fmt_pp(ab["twin_1a_exc_H1_delta_eff_r2"])} | '
        f'1B-off={_fmt_pp(ab["p1b_ood_offline_net_phys_delta"])}({ab["p1b_ood_offline_n_domains_valid"]}d) '
        f'1B-past={_fmt_pp(ab["p1b_ood_causal_past_net_phys_delta"])}({ab["p1b_ood_causal_past_n_domains_valid"]}d,{ab["p1b_ood_causal_past_total_pairs"]}p)',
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
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    eval_wm_arm_s65o(
        args.arm, seed=args.seed, device=args.device, gpu_uuid=args.gpu_uuid,
        ref_stage65m=args.ref_stage65m, out_path=(Path(args.out) if args.out else None),
    )


if __name__ == '__main__':
    main()
