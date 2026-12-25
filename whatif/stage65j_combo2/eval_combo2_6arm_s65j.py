"""Stage 65j Combo 2: Complete Frozen 6-Arm Unified Evaluator.

Reuses the 4 already-evaluated frozen arms verbatim from `results/stage65h_combo/eval_4arm_combo_s65h.json`:
  - `b1_canon` (Stage 65d frozen anchor)
  - `b1_numerics_min` (Stage 65f single arm)
  - `b1_no_dom_emb_hdrop` (Stage 65f single arm #1 of Combo 2)
  - `b1_numerics_min_no_dom_emb_hdrop` (Stage 65h Combo 1)

And evaluates under the EXACT SAME FP32 frozen evaluator (importing all pure scoring functions READ-ONLY from
`whatif.stage65h_combo.eval_combo_4arm_s65h`):
  - `b1_l4_true4loss` (Stage 65f single arm #2 of Combo 2)
  - `b1_no_dom_emb_hdrop_l4_true4loss` (Stage 65j Combo 2)

Cross-checks `b1_l4_true4loss` against `results/stage65f/unified_contact_eval_all7_b1_s65f.json` and
`/home/kailais/whatif_review_20261124/agy_metric_final_questions_1798103508_audit_q1_q6.json` to guarantee
zero metric drift across all evaluation suites.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.train_and_eval_s63 import compute_decomposed_metrics_s63
from whatif.stage65.train_and_eval_s65 import load_split_all8_s65
from whatif.stage65e.expB_unobserved_physics_s65e import RES_S65E
from whatif.stage65f.b1_ablations_s65f import RES_S65F, ckpt_path_b1_s65f, load_b1_ablation_s65f
from whatif.stage65g.train_scale_phys_s65g import load_stage65g_eval_split
from whatif.stage65h_combo.combo_b1_s65h import RES_S65H, VARIANT_NAME_S65H
from whatif.stage65h_combo.eval_combo_4arm_s65h import (
    _compute_e5_paired,
    _compute_expb_full,
    _compute_extra_robot_proprio_rmse,
    _compute_two_obj_and_twohop,
    _compute_unified_contact_and_strata,
    _forward_split,
)
from whatif.stage65j_combo2.combo2_b1_s65j import (
    RES_S65J,
    VARIANT_NAME_S65J,
    ckpt_path_combo2_s65j,
    load_combo2_model_s65j,
    query_gpu_ecc_snapshot,
)

SIX_ARMS_S65J = (
    'b1_canon',
    'b1_no_dom_emb_hdrop',
    'b1_l4_true4loss',
    VARIANT_NAME_S65J,
    'b1_numerics_min',
    VARIANT_NAME_S65H,
)
REUSE_FROM_S65H_ARMS = (
    'b1_canon',
    'b1_no_dom_emb_hdrop',
    'b1_numerics_min',
    VARIANT_NAME_S65H,
)
NATIVE_EVAL_ARMS = (
    'b1_l4_true4loss',
    VARIANT_NAME_S65J,
)


def _arm_ckpt_exists_s65j(arm_name: str, seed: int = 6501) -> bool:
    if arm_name == 'b1_l4_true4loss':
        return ckpt_path_b1_s65f('b1_l4_true4loss', seed=seed).exists()
    if arm_name == VARIANT_NAME_S65J:
        p = ckpt_path_combo2_s65j(seed=seed)
        if not p.exists():
            return False
        try:
            ck = torch.load(p, map_location='cpu', weights_only=False)
            return int(ck.get('actual_optimizer_updates', -1)) == 5000
        except Exception:
            return False
    return False


def _load_arm_s65j(arm_name: str, dev: torch.device, seed: int = 6501):
    if arm_name == 'b1_l4_true4loss':
        p = ckpt_path_b1_s65f('b1_l4_true4loss', seed=seed)
        m, ck = load_b1_ablation_s65f('b1_l4_true4loss', dev, seed=seed)
        return m.eval(), ck, str(p)
    if arm_name == VARIANT_NAME_S65J:
        p = ckpt_path_combo2_s65j(seed=seed)
        m, ck = load_combo2_model_s65j(dev, seed=seed)
        return m.eval(), ck, str(p)
    raise ValueError(f'Unexpected native eval arm: {arm_name}')


def _eval_one_arm_s65j(arm: str, dev_str: str, seed: int = 6501) -> dict:
    dev = torch.device(dev_str)
    if dev.type == 'cpu':
        torch.set_num_threads(16)
    ta = time.monotonic()
    ecc_before = query_gpu_ecc_snapshot() if dev.type == 'cuda' else None
    print(f'[EVAL-6ARM-S65J] Starting {arm} on {dev}...', flush=True)

    val_data = load_split_all8_s65('val')
    test_data = load_split_all8_s65('test')
    phys_id_data = load_stage65g_eval_split('test_phys_id')
    phys_ood_data = load_stage65g_eval_split('test_phys_ood')
    ds_expb = torch.load(RES_S65E / 'expB_datasets_v2_n128_s65e.pt', map_location='cpu', weights_only=False)
    phys_sanity = json.loads((RES_S65E / 'expB_unobserved_physics_v2_n128_s65e.json').read_text(encoding='utf-8'))['physics_sanity']

    model, ck, ck_path = _load_arm_s65j(arm, dev, seed=seed)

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
    ecc_after = query_gpu_ecc_snapshot() if dev.type == 'cuda' else None

    arm_rec = dict(
        meta=dict(
            arm=arm,
            ckpt_path=ck_path,
            source='evaluated_in_stage65j_fp32',
            n_params=int(ck['n_params']),
            seed=int(ck['seed']),
            steps=int(ck['steps']),
            actual_optimizer_updates=int(ck.get('actual_optimizer_updates', ck['steps'])),
            eff_bs=int(ck.get('eff_bs', 128)),
            bs_per_dom=int(ck.get('bs_per_dom', 4)),
            grad_accum=int(ck.get('grad_accum', 4)),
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
            gpu_ecc_before_eval=ecc_before,
            gpu_ecc_after_eval=ecc_after,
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
    eb1, eb5 = expb_res['interaction_summary']['H1'], expb_res['interaction_summary']['H5']
    print(
        f'[EVAL-6ARM-DONE] {arm:36s} ({time.monotonic()-ta:.1f}s) | '
        f'Nom H1/H5 PE={h1n["Passive_PosEff_R2"]*100:+5.2f}%/{h5n["Passive_PosEff_R2"]*100:+5.2f}% '
        f'| EO Max/Mean AP={cx1["ee_to_obj_ap"]:.3f}/{cm1["ee_to_obj_ap"]:.3f} '
        f'| OO Max/Mean AP={cx1["obj_obj_sym_ap"]:.3f}/{cm1["obj_obj_sym_ap"]:.3f} '
        f'| H5 2Hop={two_obj["summary"]["H5"]["pure_2hop_indirect_eff_r2"]*100:+5.2f}% '
        f'| E5 test={e5_res["test"]["H1"]["mean_rmse_delta"]:.4f} '
        f'| PhysID/OOD H1={decomp_pid["summary"]["H1"]["Passive_PosEff_R2"]*100:+5.2f}%/{decomp_pood["summary"]["H1"]["Passive_PosEff_R2"]*100:+5.2f}% '
        f'| ExpB IzPhys H1/H5={eb1["I_z_idtwin_phys_obj_eff"]:+.5f}/{eb5["I_z_idtwin_phys_obj_eff"]:+.5f}',
        flush=True,
    )
    del model
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    return arm_rec


def _cross_check_s65j(models: dict) -> dict:
    checks = {}
    s65f_p = RES_S65F / 'unified_contact_eval_all7_b1_s65f.json'
    audit_p = Path('/home/kailais/whatif_review_20261124/agy_metric_final_questions_1798103508_audit_q1_q6.json')
    if s65f_p.exists():
        s65f = json.loads(s65f_p.read_text(encoding='utf-8'))['models']
        for arm in ('b1_canon', 'b1_no_dom_emb_hdrop', 'b1_l4_true4loss', 'b1_numerics_min'):
            if arm in models and arm in s65f:
                d_h1 = abs(models[arm]['nominal']['dynamics_summary']['H1']['Passive_PosEff_R2'] - s65f[arm]['dynamics_summary']['H1']['Passive_PosEff_R2'])
                d_h5 = abs(models[arm]['nominal']['dynamics_summary']['H5']['Passive_PosEff_R2'] - s65f[arm]['dynamics_summary']['H5']['Passive_PosEff_R2'])
                d_eo = abs(models[arm]['unified_contact']['contact_native_max']['summary']['H1']['ee_to_obj_ap'] - s65f[arm]['contact_native_max']['summary']['H1']['ee_to_obj_ap'])
                d_oo = abs(models[arm]['unified_contact']['contact_native_max']['summary']['H1']['obj_obj_sym_ap'] - s65f[arm]['contact_native_max']['summary']['H1']['obj_obj_sym_ap'])
                checks[f'{arm}_vs_s65f'] = dict(
                    abs_diff_h1_pe=float(d_h1), abs_diff_h5_pe=float(d_h5),
                    abs_diff_eo_max_ap=float(d_eo), abs_diff_oo_max_ap=float(d_oo),
                    max_abs_diff=float(max(d_h1, d_h5, d_eo, d_oo)),
                    pass_tol_bf16_3e3=(max(d_h1, d_h5, d_eo, d_oo) <= 3e-3),
                )
    if audit_p.exists():
        aud = json.loads(audit_p.read_text(encoding='utf-8'))
        for arm in ('b1_canon', 'b1_no_dom_emb_hdrop', 'b1_l4_true4loss', 'b1_numerics_min'):
            if arm in models and arm in aud.get('q6_b1_e5_paired_branch_rmse', {}):
                d_e5v = abs(models[arm]['e5_paired']['val']['H1']['mean_rmse_delta'] - aud['q6_b1_e5_paired_branch_rmse'][arm]['val']['H1']['mean_rmse_delta'])
                d_e5t = abs(models[arm]['e5_paired']['test']['H1']['mean_rmse_delta'] - aud['q6_b1_e5_paired_branch_rmse'][arm]['test']['H1']['mean_rmse_delta'])
                d_2h = abs(models[arm]['two_object_and_twohop']['summary']['H5']['pure_2hop_indirect_eff_r2'] - aud['q1_two_object_audit'][arm]['summary']['H5']['pure_2hop_indirect_eff_r2'])
                rec_a = dict(
                    abs_diff_e5_val_h1=float(d_e5v), abs_diff_e5_test_h1=float(d_e5t),
                    abs_diff_h5_2hop=float(d_2h),
                )
                if arm in aud.get('q6_b1_phys_id_ood_test', {}):
                    d_pid = abs(models[arm]['phys_id_test']['dynamics_summary']['H1']['Passive_PosEff_R2'] - aud['q6_b1_phys_id_ood_test'][arm]['test_phys_id']['H1']['Passive_PosEff_R2'])
                    d_pood = abs(models[arm]['phys_ood_test']['dynamics_summary']['H1']['Passive_PosEff_R2'] - aud['q6_b1_phys_id_ood_test'][arm]['test_phys_ood']['H1']['Passive_PosEff_R2'])
                    rec_a['abs_diff_phys_id_h1'] = float(d_pid)
                    rec_a['abs_diff_phys_ood_h1'] = float(d_pood)
                rec_a['max_abs_diff'] = float(max(rec_a.values()))
                rec_a['pass_tol_fp32_exact'] = (rec_a['max_abs_diff'] <= 1e-4)
                checks[f'{arm}_vs_audit_q1_q6'] = rec_a
    return checks


def run_eval_6arm_s65j(arms_req=None, device: str = 'cpu', seed: int = 6501, force_recompute: bool = False):
    t0 = time.monotonic()
    RES_S65J.mkdir(parents=True, exist_ok=True)
    out_p = RES_S65J / 'eval_6arm_combo2_s65j.json'
    s65h_eval_p = RES_S65H / 'eval_4arm_combo_s65h.json'
    assert s65h_eval_p.exists(), f'Missing Stage 65h frozen eval JSON to reuse: {s65h_eval_p}'
    s65h_data = json.loads(s65h_eval_p.read_text(encoding='utf-8'))

    if out_p.exists() and not force_recompute:
        results = json.loads(out_p.read_text(encoding='utf-8'))
    else:
        results = dict(
            protocol=dict(
                seed=int(seed),
                six_arms=list(SIX_ARMS_S65J),
                reused_from_s65h_json=str(s65h_eval_p),
                reused_arms=list(REUSE_FROM_S65H_ARMS),
                native_eval_arms=list(NATIVE_EVAL_ARMS),
                nominal_split='data/stage65/*_test.pt (8 domains x 256 roots = 2,048 roots)',
                val_split='data/stage65/*_val.pt (8 domains x 256 roots, strictly separated E5 val)',
                phys_id_split='data/stage65g/eval_splits/*_test_phys_id.pt (8 domains)',
                phys_ood_split='data/stage65g/eval_splits/*_test_phys_ood.pt (8 domains)',
                expB_v2_split='results/stage65e/expB_datasets_v2_n128_s65e.pt (4 domains x N=128)',
                anchor_difference_disclosure=(
                    'b1_canon (wm_s65d_tierB1_no_eng_geom_no_inv.pt) used ref_init_sd_v92.pt shape-matched init '
                    'and bs_per_dom=8, grad_accum=2 (eff_bs=128), whereas all Stage 65f/65h/65j ablation & combo '
                    'arms used independent seed=6501 random init (train-only ref_scales) and bs_per_dom=4, grad_accum=4 '
                    '(eff_bs=128, bit-for-bit shared batch_sha256 & tf_sha256). No unauthorized new anchor or full control run added.'
                ),
                control_matrix_status='not_evaluated_in_this_round_per_user_scope',
            ),
            models={},
            missing_arms=[],
            cross_checks={},
        )

    # Always import/reuse the 4 already-completed frozen arms verbatim from Stage 65h
    for arm in REUSE_FROM_S65H_ARMS:
        if arm in s65h_data.get('models', {}):
            rec = dict(s65h_data['models'][arm])
            rec['meta'] = dict(rec.get('meta', {}))
            rec['meta']['reused_verbatim_from'] = str(s65h_eval_p)
            results['models'][arm] = rec

    target_native = list(NATIVE_EVAL_ARMS) if not arms_req else [a for a in arms_req if a in NATIVE_EVAL_ARMS]
    for arm in target_native:
        if not _arm_ckpt_exists_s65j(arm, seed=seed):
            continue
        if (not force_recompute) and (arm in results['models']):
            continue
        results['models'][arm] = _eval_one_arm_s65j(arm, device, seed=seed)
        results['cross_checks'] = _cross_check_s65j(results['models'])
        results['missing_arms'] = [a for a in SIX_ARMS_S65J if a not in results['models']]
        results['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
        results['total_wall_sec'] = float(time.monotonic() - t0)
        dump_strict_json(out_p, results)

    results['cross_checks'] = _cross_check_s65j(results['models'])
    results['missing_arms'] = [a for a in SIX_ARMS_S65J if a not in results['models']]
    results['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
    results['total_wall_sec'] = float(time.monotonic() - t0)
    dump_strict_json(out_p, results)
    print(
        f'[SAVED-6ARM-EVAL-S65J] {out_p} | evaluated={list(results["models"].keys())} | missing={results["missing_arms"]}',
        flush=True,
    )
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='*', default=None)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    run_eval_6arm_s65j(arms_req=args.arms, device=args.device, seed=args.seed, force_recompute=args.force)


if __name__ == '__main__':
    main()
