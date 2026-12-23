"""Stage 65g Part 2: Unified Counterfactual & Hidden-Physics Evaluator (Nominal Test, ID/OOD Phys Test, Exp B v2).

Evaluates frozen baselines (`b1_canon`, `b1_no_dom_emb` from s65f once available) AND all trained Stage 65g
factorial scaling/physics-randomization checkpoints uniformly on 4 strictly isolated test suites:
  1. Nominal ID Counterfactual Test (`data/stage65/*_test.pt`) + Unified New Contact AP/AUROC (`EE->OBJ`, `OBJ<->OBJ`).
  2. In-Distribution Randomized Physics Test (`data/stage65g/eval_splits/*_test_phys_id.pt`).
  3. Out-of-Distribution Randomized Physics Test (`data/stage65g/eval_splits/*_test_phys_ood.pt`).
  4. Frozen Held-Out Experiment B v2 (`results/stage65e/expB_datasets_v2_n128_s65e.pt`) with full
     de-confounded `I_hist_phys`, `I_hist_gain`, `I_z_idtwin_phys`, `I_z_idtwin_gain`, `zSwap_phys/gain`.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.train_and_eval_s63 import compute_decomposed_metrics_s63
from whatif.stage65.train_and_eval_s65 import load_split_all8_s65, predict_whatif_v92_split
from whatif.stage65d.ablation_tiers_s65d import AblationWhatIfV92Tier
from whatif.stage65d.aligned_baselines_s65d import RES_S65D
from whatif.stage65e.expB_unobserved_physics_s65e import (
    EXP_B_CONDITIONS,
    EXP_B_DOMAINS,
    OPPOSITE_COND,
    RES_S65E,
    _make_history_variant,
    _score_pose_pred,
)
from whatif.stage65f.b1_ablations_s65f import ckpt_path_b1_s65f, load_b1_ablation_s65f
from whatif.stage65f.eval_expB_b1_variants_s65f import _predict_b1_family, _shift_donor
from whatif.stage65f.unified_contact_eval_s65f import (
    _edge_metrics_for_matrix,
    _predict_whatif_mean_and_max,
)
from whatif.stage65g.collect_physrand_1m_s65g import DATA_S65G, RES_S65G
from whatif.stage65g.train_scale_phys_s65g import (
    SCALE_ARMS_S65G,
    ckpt_path_s65g,
    load_scale_arm_s65g,
    load_stage65g_eval_split,
)


def _load_any_b1_arm_s65g(name: str, dev: torch.device, seed: int = 6501):
    if name == 'b1_canon':
        ck = torch.load(RES_S65D / 'wm_s65d_tierB1_no_eng_geom_no_inv.pt', map_location='cpu', weights_only=False)
        m = AblationWhatIfV92Tier(**ck['model_cfg']).to(dev)
        m.load_state_dict(ck['state_dict'], strict=True)
        return m.eval(), dict(source='stage65d_frozen', n_train_roots=65536, steps=5000, use_dom_emb=True)
    if name in ('b1_no_dom_emb', 'b1_no_dom_emb_phys_abd'):
        m, ck = load_b1_ablation_s65f(name, dev, seed=seed)
        return m.eval(), dict(source='stage65f_frozen', n_train_roots=65536, steps=int(ck.get('steps', 5000)), use_dom_emb=False)
    m, ck = load_scale_arm_s65g(name, dev, seed=seed)
    return m.eval(), dict(
        source='stage65g', n_train_roots=int(ck['n_train_roots']),
        steps=int(ck['steps']), best_step=int(ck['best_step']),
        use_dom_emb=bool(ck['spec']['use_dom_emb']), data_regime=ck['spec']['data_regime'],
    )


def _eval_expB_single_model(model, ds_all: dict, phys_sanity: dict, dev: torch.device) -> dict:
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
                pp = _predict_b1_family(model, dv, dev)
                cond_rec[hm] = _score_pose_pred(dom, d_cond, pp)
            cond_rec['z_swap_id_twin'] = _score_pose_pred(dom, d_cond, _predict_b1_family(model, d_cond, dev, swap_z_donor=ds_all[dom]['id']))
            cond_rec['z_swap_same'] = _score_pose_pred(dom, d_cond, _predict_b1_family(model, d_cond, dev, swap_z_donor=_shift_donor(d_cond, 1)))
            cross_src = donor_opp if donor_opp is not None else _shift_donor(d_cond, 7)
            cond_rec['z_swap_cross'] = _score_pose_pred(dom, d_cond, _predict_b1_family(model, d_cond, dev, swap_z_donor=_shift_donor(cross_src, 1)))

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
        z_id_pg_eff = 0.5 * (sc['persistent_gain_low'][h_tag]['deltas']['delta_z_idtwin_obj_eff'] + sc['persistent_gain_high'][h_tag]['deltas']['delta_z_idtwin_obj_eff'])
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
            I_z_idtwin_phys_obj_eff=float(z_id_phys_eff - z_id_fresh_eff),
            zswap_phys_obj_disp=zswap_phys,
            zswap_phys_obj_eff=zswap_phys_eff,
            zswap_gain_ee_disp=zswap_gain,
        )
    return m_res


def _compute_unified_contact_summary_s65g(model, test_data: dict, dev: torch.device, gate_soft: float = 0.25) -> dict:
    om = _predict_whatif_mean_and_max(model, test_data, dev, gate_soft=gate_soft, bs=64)
    per_dom = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = test_data[dom]
        role = d['role'][0]
        is_obj = role[:, 0] > 0.5
        is_ee = role[:, 1] > 0.5
        vs_h1 = d['valid_step_fut'][:, :, 0] > 0.5
        gc_h1 = (d['gt_contact_fut'][:, :, 0] > 0.5)[vs_h1]
        epm_h1 = om[dom]['ep_mean'][:, :, 0][vs_h1]
        epx_h1 = om[dom]['ep_max'][:, :, 0][vs_h1]
        per_dom[dom] = dict(
            H1_mean=_edge_metrics_for_matrix(epm_h1, gc_h1, is_obj, is_ee),
            H1_max=_edge_metrics_for_matrix(epx_h1, gc_h1, is_obj, is_ee),
        )
    def _avg(sub_k, metric_k):
        vals = [per_dom[d][sub_k][metric_k] for d in OFFICIAL_DOMAINS_S54 if per_dom[d][sub_k].get(metric_k) is not None]
        return float(np.mean(vals)) if vals else None
    summary = dict(
        H1_max_ee_to_obj_auroc=_avg('H1_max', 'ee_to_obj_auroc'),
        H1_max_ee_to_obj_ap=_avg('H1_max', 'ee_to_obj_ap'),
        H1_mean_ee_to_obj_ap=_avg('H1_mean', 'ee_to_obj_ap'),
        H1_max_obj_obj_auroc=_avg('H1_max', 'obj_obj_sym_auroc'),
        H1_max_obj_obj_ap=_avg('H1_max', 'obj_obj_sym_ap'),
        H1_max_all_legal_ap=_avg('H1_max', 'all_legal_sym_ap'),
    )
    return dict(summary=summary, per_domain=per_dom)


def eval_all_part2_s65g(arms=None, seed: int = 6501, device: str = 'cuda:0'):
    dev = torch.device(device)
    RES_S65G.mkdir(parents=True, exist_ok=True)

    test_nom = load_split_all8_s65('test')
    test_pid = load_stage65g_eval_split('test_phys_id')
    test_pood = load_stage65g_eval_split('test_phys_ood')

    ds_expb = torch.load(RES_S65E / 'expB_datasets_v2_n128_s65e.pt', map_location='cpu', weights_only=False)
    base_expb = json.loads((RES_S65E / 'expB_unobserved_physics_v2_n128_s65e.json').read_text(encoding='utf-8'))
    phys_sanity = base_expb['physics_sanity']

    avail = ['b1_canon']
    for s65f_v in ('b1_no_dom_emb', 'b1_no_dom_emb_phys_abd'):
        if ckpt_path_b1_s65f(s65f_v, seed=seed).exists():
            avail.append(s65f_v)
    for an in SCALE_ARMS_S65G:
        if ckpt_path_s65g(an, seed=seed).exists():
            avail.append(an)
    req = [a for a in (arms if arms else avail) if a in avail]

    out_p = RES_S65G / f'part2_scale_phys_eval_s{int(seed)}.json'
    results = json.loads(out_p.read_text(encoding='utf-8')) if out_p.exists() else dict(
        seed=int(seed), models={}, protocol_note='Strictly isolated Nominal / Phys-ID / Phys-OOD / Held-out Exp-B v2 evaluation.'
    )

    for name in req:
        t0 = time.monotonic()
        model, meta = _load_any_b1_arm_s65g(name, dev, seed=seed)

        # 1. Nominal Stage 65 test + unified new contact AP/AUROC
        pm_nom, _ = predict_whatif_v92_split(model, test_nom, dev)
        met_nom = compute_decomposed_metrics_s63(name, test_nom, pm_nom)
        uc_nom = _compute_unified_contact_summary_s65g(model, test_nom, dev, gate_soft=0.25)

        # 2. Stage 65g test_phys_id & test_phys_ood (all 8 domains, disjoint seeds & ranges!)
        pm_pid, _ = predict_whatif_v92_split(model, test_pid, dev)
        met_pid = compute_decomposed_metrics_s63(name, test_pid, pm_pid)
        pm_pood, _ = predict_whatif_v92_split(model, test_pood, dev)
        met_pood = compute_decomposed_metrics_s63(name, test_pood, pm_pood)

        # 3. Frozen held-out Experiment B v2 (N=128)
        expb_res = _eval_expB_single_model(model, ds_expb, phys_sanity, dev)

        results['models'][name] = dict(
            meta=meta,
            wall_sec=float(time.monotonic() - t0),
            nominal_test=dict(summary=met_nom['summary'], summary_mujoco_pusht5=met_nom['summary_mujoco_pusht5'], per_domain=met_nom['per_domain']),
            nominal_unified_contact=uc_nom['summary'],
            phys_id_test=dict(summary=met_pid['summary'], per_domain=met_pid['per_domain']),
            phys_ood_test=dict(summary=met_pood['summary'], per_domain=met_pood['per_domain']),
            expB_v2=expb_res,
        )
        n1, n5 = met_nom['summary']['H1']['Passive_PosEff_R2'], met_nom['summary']['H5']['Passive_PosEff_R2']
        i1, i5 = met_pid['summary']['H1']['Passive_PosEff_R2'], met_pid['summary']['H5']['Passive_PosEff_R2']
        o1, o5 = met_pood['summary']['H1']['Passive_PosEff_R2'], met_pood['summary']['H5']['Passive_PosEff_R2']
        eb1 = expb_res['interaction_summary']['H1']
        print(
            f'[EVAL-PART2-S65G] {name:24s} | Nom H1/H5={n1*100:+5.2f}%/{n5*100:+5.2f}% '
            f'| PhysID={i1*100:+5.2f}%/{i5*100:+5.2f}% | PhysOOD={o1*100:+5.2f}%/{o5*100:+5.2f}% '
            f'| ExpB OOD_Phys R2={eb1["frozen_phys_mean_full_obj_eff_r2"]*100:+5.2f}% '
            f'RMSE={eb1["frozen_phys_mean_full_obj_eff_rmse"]:.4f} '
            f'dHist_phys={eb1["frozen_phys_mean_dHist_obj_eff"]:+.4f} '
            f'I_phys={eb1["I_hist_phys_obj_eff"]:+.4f} zSwap_phys={eb1["zswap_phys_obj_disp"]:+.4f}',
            flush=True,
        )
        dump_strict_json(out_p, results)
        del model
        torch.cuda.empty_cache()

    print(f'[SAVED-PART2-EVAL] {out_p}', flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='*', default=None)
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    eval_all_part2_s65g(arms=args.arms, seed=args.seed, device=args.device)


if __name__ == '__main__':
    main()
