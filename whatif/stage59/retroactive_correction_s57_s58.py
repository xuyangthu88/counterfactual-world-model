"""Retroactive Audit Correction Script for Stage 57 & Stage 58 Historical Results.

Computes exact corrected values on frozen Stage 57 / Stage 58 JSONs & datasets (WITHOUT modifying any
Stage 57/58 historical artifact!) for every bug identified in `background_audit_20261214_041339_report.json`:
  1. FetchSlide physical scale: `OFFICIAL_SPEC_S54['fetch_slide']['scale'] == 4.0` -> `scale_to_phys = 1/4 = 0.25`
     (Stage 57/58 `planner_s57.py:48` erroneously used `1/5 = 0.20`, multiplying FetchSlide physical RMSE & distances
     by `4/5 = 0.80` and loosening the `5 cm` goal tolerance to `6.25 cm`).
     Covers ALL Stage 57 AND Stage 58 models (Passive + All-Entity RMSE, AND CEM distances + success rates).
  2. `baseline_oracle_no_act`: Stage 57/58 averaged all 4 branches `0..3` instead of the 3 scored branches `1..3`.
  3. OGBench early-termination contamination counts in `data/stage57/`.
  4. Fetch Euler rotation convention discrepancy (`R_z R_y R_x` vs upstream `gymnasium_robotics.rotations.euler2mat = R_x R_y R_z`).
"""
import json

import numpy as np
import torch
from gymnasium_robotics.utils import rotations

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54, _euler_xyz_to_rot6
from whatif.stage57.collect_official_s57 import DATA_S57
from whatif.stage57.train_and_eval_s57 import _compute_metrics_from_predictions, load_split_all8_s57

RES_S57 = ROOT / 'results/stage57'
RES_S58 = ROOT / 'results/stage58'
RES_S59 = ROOT / 'results/stage59'
DOM5 = ('fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double', 'pusht')


def _extract_fs_rmse_corr(r2_json):
    fs_corr = {}
    for mk, mv in r2_json['test'].items():
        fs_corr[mk] = {}
        for h_tag in ('H1', 'H5'):
            dm = mv['per_domain']['fetch_slide'][h_tag]
            fs_corr[mk][h_tag] = dict(
                old_passive_pos_eff_cm=float(dm['Passive_PosEff_RMSE_phys']),
                corrected_passive_pos_eff_cm=float(dm['Passive_PosEff_RMSE_phys']) * 1.25,
                old_passive_pos_disp_cm=float(dm['Passive_PosDisp_RMSE_phys']),
                corrected_passive_pos_disp_cm=float(dm['Passive_PosDisp_RMSE_phys']) * 1.25,
                old_all_pos_eff_cm=float(dm['All_PosEff_RMSE_phys']),
                corrected_all_pos_eff_cm=float(dm['All_PosEff_RMSE_phys']) * 1.25,
                old_all_pos_disp_cm=float(dm['All_PosDisp_RMSE_phys']),
                corrected_all_pos_disp_cm=float(dm['All_PosDisp_RMSE_phys']) * 1.25,
                r2_unchanged_passive_eff=float(dm['Passive_PosEff_R2']),
                r2_unchanged_passive_disp=float(dm['Passive_PosDisp_R2']),
                r2_unchanged_all_eff=float(dm['All_PosEff_R2']),
                r2_unchanged_all_disp=float(dm['All_PosDisp_R2']),
            )
    return fs_corr


def main():
    RES_S59.mkdir(parents=True, exist_ok=True)
    out = {}

    # 1. Retroactive FetchSlide CEM correction (scale 1/5 -> 1/4: distances *= 5/4, recompute <= 0.05 m!)
    cem_files = [
        ('s57_whatif_v8_full', RES_S57 / 'cem_s57_whatif_v8_full.json'),
        ('s57_whatif_v8_no_exo', RES_S57 / 'cem_s57_whatif_v8_no_exo.json'),
        ('s57_whatif_v8_no_graph', RES_S57 / 'cem_s57_whatif_v8_no_graph.json'),
        ('s57_cf_jepa_s57', RES_S57 / 'cem_s57_cf_jepa_s57.json'),
        ('s57_lewm_s57', RES_S57 / 'cem_s57_lewm_s57.json'),
        ('s57_fork_jepa_s57_forks_only', RES_S57 / 'cem_s57_fork_jepa_s57_forks_only.json'),
        ('s57_fork_jepa_s57', RES_S57 / 'cem_s57_fork_jepa_s57.json'),
        ('s57_random_ref', RES_S57 / 'cem_s57_random_ref.json'),
        ('s58_whatif_v82_full', RES_S58 / 'cem_s58_whatif_v82_full.json'),
        ('s58_whatif_v82_no_exo', RES_S58 / 'cem_s58_whatif_v82_no_exo.json'),
        ('s58_ab_v82_no_delta', RES_S58 / 'cem_s58_ab_v82_no_delta.json'),
        ('s58_whatif_v82_no_graph', RES_S58 / 'cem_s58_whatif_v82_no_graph.json'),
    ]
    cem_corr = {}
    for name, p in cem_files:
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        fs_old = d['per_domain']['fetch_slide']
        eps = fs_old['episodes']
        old_fin_cnt = int(round(fs_old['final_success_rate'] * len(eps)))
        old_any_cnt = int(round(fs_old['any_success_rate'] * len(eps)))
        new_fin_cnt = sum(1 for e in eps if float(e['final_obj_dist']) * 1.25 <= 0.05 + 1e-12)
        new_any_cnt = sum(1 for e in eps if float(e['best_obj_dist']) * 1.25 <= 0.05 + 1e-12)
        old_init_cm = float(np.mean([float(e['init_obj_dist']) for e in eps])) * 100.0
        old_fin_cm = float(np.mean([float(e['final_obj_dist']) for e in eps])) * 100.0
        old_best_cm = float(np.mean([float(e['best_obj_dist']) for e in eps])) * 100.0
        tot_fin_old = sum(int(round(d['per_domain'][dom]['final_success_rate'] * d['per_domain'][dom]['n_episodes'])) for dom in OFFICIAL_DOMAINS_S54)
        tot_any_old = sum(int(round(d['per_domain'][dom]['any_success_rate'] * d['per_domain'][dom]['n_episodes'])) for dom in OFFICIAL_DOMAINS_S54)
        tot_fin_new = tot_fin_old - old_fin_cnt + new_fin_cnt
        tot_any_new = tot_any_old - old_any_cnt + new_any_cnt
        tot_ep = sum(int(d['per_domain'][dom]['n_episodes']) for dom in OFFICIAL_DOMAINS_S54)
        tot_fin5_new = sum(
            (new_fin_cnt if dom == 'fetch_slide' else int(round(d['per_domain'][dom]['final_success_rate'] * d['per_domain'][dom]['n_episodes'])))
            for dom in DOM5
        )
        tot_any5_new = sum(
            (new_any_cnt if dom == 'fetch_slide' else int(round(d['per_domain'][dom]['any_success_rate'] * d['per_domain'][dom]['n_episodes'])))
            for dom in DOM5
        )
        cem_corr[name] = dict(
            fetch_slide_old_final=f'{old_fin_cnt}/{len(eps)} ({old_fin_cnt / len(eps) * 100:.2f}%)',
            fetch_slide_corrected_final=f'{new_fin_cnt}/{len(eps)} ({new_fin_cnt / len(eps) * 100:.2f}%)',
            fetch_slide_old_any=f'{old_any_cnt}/{len(eps)} ({old_any_cnt / len(eps) * 100:.2f}%)',
            fetch_slide_corrected_any=f'{new_any_cnt}/{len(eps)} ({new_any_cnt / len(eps) * 100:.2f}%)',
            fetch_slide_old_mean_init_dist_cm=old_init_cm,
            fetch_slide_corrected_mean_init_dist_cm=old_init_cm * 1.25,
            fetch_slide_old_mean_final_dist_cm=old_fin_cm,
            fetch_slide_corrected_mean_final_dist_cm=old_fin_cm * 1.25,
            fetch_slide_old_mean_best_dist_cm=old_best_cm,
            fetch_slide_corrected_mean_best_dist_cm=old_best_cm * 1.25,
            all8_old_final=f'{tot_fin_old}/{tot_ep} ({tot_fin_old / tot_ep * 100:.2f}%)',
            all8_corrected_final=f'{tot_fin_new}/{tot_ep} ({tot_fin_new / tot_ep * 100:.2f}%)',
            all8_old_any=f'{tot_any_old}/{tot_ep} ({tot_any_old / tot_ep * 100:.2f}%)',
            all8_corrected_any=f'{tot_any_new}/{tot_ep} ({tot_any_new / tot_ep * 100:.2f}%)',
            dom5_corrected_final=f'{tot_fin5_new}/160 ({tot_fin5_new / 160 * 100:.2f}%)',
            dom5_corrected_any=f'{tot_any5_new}/160 ({tot_any5_new / 160 * 100:.2f}%)',
        )
    out['fetch_slide_cem_corrections'] = cem_corr

    # 2. Retroactive FetchSlide Physical RMSE correction (* 5/4) for ALL Stage 57 AND Stage 58 models (Passive + All-Entity!)
    r2_s57 = json.loads((RES_S57 / 'decomposed_r2_s57.json').read_text())
    r2_s58 = json.loads((RES_S58 / 'decomposed_r2_s58.json').read_text())
    out['fetch_slide_phys_rmse_corrections_stage57'] = _extract_fs_rmse_corr(r2_s57)
    out['fetch_slide_phys_rmse_corrections_stage58'] = _extract_fs_rmse_corr(r2_s58)

    # 3. Retroactive Oracle-NoAct correction (branches 1:4 instead of 0:4) on Stage 57 TEST
    test_s57 = load_split_all8_s57('test')
    pred_old, pred_fixed = {}, {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = test_s57[dom]
        pred_old[dom] = (
            d['ent_fut'].float().mean(dim=1, keepdim=True).expand_as(d['ent_fut']),
            d['pro_fut'].float().mean(dim=1, keepdim=True).expand_as(d['pro_fut']),
            None,
        )
        pred_fixed[dom] = (
            d['ent_fut'][:, 1:4].float().mean(dim=1, keepdim=True).expand_as(d['ent_fut']),
            d['pro_fut'][:, 1:4].float().mean(dim=1, keepdim=True).expand_as(d['pro_fut']),
            None,
        )
    m_old = _compute_metrics_from_predictions('oracle_no_act_old_0to3', test_s57, pred_old)
    m_fix = _compute_metrics_from_predictions('oracle_no_act_fixed_1to3', test_s57, pred_fixed)
    out['oracle_no_act_s57_test_correction'] = dict(
        all8_H1_old=m_old['summary']['H1']['Passive_PosDisp_R2'],
        all8_H1_fixed=m_fix['summary']['H1']['Passive_PosDisp_R2'],
        dom5_H1_old=m_old['summary_mujoco_pusht5']['H1']['Passive_PosDisp_R2'],
        dom5_H1_fixed=m_fix['summary_mujoco_pusht5']['H1']['Passive_PosDisp_R2'],
        all8_H5_old=m_old['summary']['H5']['Passive_PosDisp_R2'],
        all8_H5_fixed=m_fix['summary']['H5']['Passive_PosDisp_R2'],
        dom5_H5_old=m_old['summary_mujoco_pusht5']['H5']['Passive_PosDisp_R2'],
        dom5_H5_fixed=m_fix['summary_mujoco_pusht5']['H5']['Passive_PosDisp_R2'],
    )

    # 4. Fetch Euler max element error in Stage 57 test history
    eul_audit = {}
    for dom in ('fetch_push', 'fetch_slide'):
        d = test_s57[dom]
        euls = d['obs_hist'][..., 11:14].numpy().reshape(-1, 3)
        R_true = rotations.euler2mat(euls)
        rot6_true = np.concatenate([R_true[:, :, 0], R_true[:, :, 1]], axis=-1)
        rot6_old = np.stack([_euler_xyz_to_rot6(e) for e in euls], axis=0)
        eul_audit[dom] = dict(
            max_rot6_elem_err=float(np.abs(rot6_old - rot6_true).max()),
            mean_rot6_elem_err=float(np.abs(rot6_old - rot6_true).mean()),
        )
    out['fetch_euler_s57_test_audit'] = eul_audit

    # 5. OGBench pre-H5 termination counts in data/stage57
    ogb_term = {}
    for dom in ('ogbench_single', 'ogbench_double'):
        ogb_term[dom] = {}
        for split in ('train', 'val', 'test'):
            d = torch.load(DATA_S57 / f'{dom}_{split}.pt', map_location='cpu', weights_only=False)
            r = d['rew_fut']  # (N, 4, 5)
            pre5 = (r[:, 1:4, :4] > 0).any(dim=-1)
            ogb_term[dom][split] = dict(
                n_roots=int(len(r)),
                scored_branches_pre_h5_term=int(pre5.sum().item()),
                total_scored_branches=int(pre5.numel()),
                affected_roots=int(pre5.any(dim=-1).sum().item()),
            )
    out['ogbench_s57_termination_audit'] = ogb_term

    out_p = RES_S59 / 'retroactive_s57_s58_corrections.json'
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    print(f'[SAVED] {out_p} (Stage 57 models: {len(out["fetch_slide_phys_rmse_corrections_stage57"])}, Stage 58 models: {len(out["fetch_slide_phys_rmse_corrections_stage58"])}, CEM: {len(cem_corr)})')


if __name__ == '__main__':
    main()
