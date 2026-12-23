"""Stage 65f Experiment B v2 Evaluator for B1 Variants (`b1_no_dom_emb`, `b1_no_dom_emb_phys_abd`, etc.).

Reuses the exact frozen, physics-verified `results/stage65e/expB_datasets_v2_n128_s65e.pt` (N=128 contact-rich
shared seeds across `fetch_push`, `fetch_slide`, `cw_pushing`, `pusht`) and merges with the Stage 65e
canonical model results (`b1_canon`, `ab_v92_no_inv`, `fork_jepa`, `lewm`, `cf_jepa`) for side-by-side comparison.

Also computes:
  - `I_hist_gain = mean(dHist_persistent_gain) - dHist_fresh_disturbance`
  - `I_hist_phys = mean(dHist_frozen_friction + dHist_frozen_mass) - dHist_fresh_disturbance`
  - `z_only_swap` diagnostic (swapping ONLY abducted `(z_kin, z_con)` from opposite-physics vs same-physics
    scenes while keeping `v_carry` and `a_hist_last` fixed, isolating true physical context abduction from velocity!)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage62.official_rewards_s62 import dump_strict_json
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
from whatif.stage65f.b1_ablations_s65f import (
    B1_ABLATION_SPECS_S65F,
    RES_S65F,
    ckpt_path_b1_s65f,
    load_b1_ablation_s65f,
)


@torch.no_grad()
def _predict_b1_family(model, d: dict, device: torch.device, swap_z_donor=None):
    model.eval()
    ps = []
    n = int(len(d['domain_id']))
    for lo in range(0, n, 32):
        hi = min(n, lo + 32)
        b = {k: v[lo:hi].to(device) for k, v in d.items() if torch.is_tensor(v) and k not in ('gt_contact_fut', 'ep_seed')}
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            if swap_z_donor is None:
                out = model.forward_batch(b, gate_soft=0.25, gate_warmup=False, return_inv=False)
            else:
                from whatif.stage57.whatif_v8_s57 import extract_attr_s57
                attr, valid = extract_attr_s57(b)
                cache = model.abduct_cached(
                    b['ent_hist'], b['pro_hist'], b['act_hist_node'], attr, valid, b['domain_id'],
                    prev_mem=None, hist_valid=b.get('hist_valid', None),
                )
                # Swap ONLY abducted physical latents `(z_kin, z_con)` from donor, keeping `v_carry0`, `h_kin0`, `h_con0`, `a_hist_last` intact!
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


def _shift_donor(d: dict, shift: int = 1) -> dict:
    n = int(len(d['domain_id']))
    idx = torch.tensor([(i + shift) % n for i in range(n)], dtype=torch.long)
    return {k: (v[idx] if torch.is_tensor(v) and v.shape[0] == n else v) for k, v in d.items()}


def eval_expB_b1_variants_s65f(device: str = 'cuda:0', variants=None, seed: int = 6501):
    dev = torch.device(device)
    ds_p = RES_S65E / 'expB_datasets_v2_n128_s65e.pt'
    base_json_p = RES_S65E / 'expB_unobserved_physics_v2_n128_s65e.json'
    assert ds_p.exists() and base_json_p.exists(), f'Missing Stage 65e Exp B v2 artifacts: {ds_p}'

    ds_all = torch.load(ds_p, map_location='cpu', weights_only=False)
    base_res = json.loads(base_json_p.read_text(encoding='utf-8'))
    phys_sanity = base_res['physics_sanity']

    req = ['b1_canon'] + [v for v in B1_ABLATION_SPECS_S65F if ckpt_path_b1_s65f(v, seed=seed).exists()]
    if variants:
        req = [v for v in variants if v == 'b1_canon' or ckpt_path_b1_s65f(v, seed=seed).exists()]

    hist_modes = ('full_history', 'no_history', 'shuffled_history', 'mismatched_history', 'z_swap_id_twin', 'z_swap_same', 'z_swap_cross')
    out_res = dict(
        protocol=dict(
            dataset=str(ds_p),
            seed=int(seed),
            domains=list(EXP_B_DOMAINS),
            conditions=list(EXP_B_CONDITIONS),
            history_modes=list(hist_modes),
            z_swap_note='z_swap_id_twin swaps ONLY (z_kin, z_con) from the SAME seed ID twin (fixing the no_history v_carry/OOD confound per Claude Round 1); z_swap_same/cross swaps from another scene of the same/opposite physics regime.',
        ),
        physics_sanity=phys_sanity,
        models={},
        reference_models_from_s65e={
            k: base_res['models'][k]['summary_by_condition']
            for k in ('tierB1_no_eng_geom_no_inv', 'ab_v92_no_inv', 'fork_jepa_s65d_5k_matched', 'lewm_s65d_5k', 'cf_jepa_s65d_5k_prospective')
            if k in base_res['models']
        },
    )

    for mname in req:
        if mname == 'b1_canon':
            ck = torch.load(RES_S65D / 'wm_s65d_tierB1_no_eng_geom_no_inv.pt', map_location='cpu', weights_only=False)
            model = AblationWhatIfV92Tier(**ck['model_cfg']).to(dev)
            model.load_state_dict(ck['state_dict'], strict=True)
            model.eval()
        else:
            model, _ = load_b1_ablation_s65f(mname, dev, seed=seed)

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
                # Pure latent-z swaps (isolating physical abduction z_kin/z_con from v_carry & a_hist_last!)
                # 1. ID-twin swap: same ep_seed under nominal ID physics (Claude Round-1 de-confounded metric!)
                pp_id_twin = _predict_b1_family(model, d_cond, dev, swap_z_donor=ds_all[dom]['id'])
                cond_rec['z_swap_id_twin'] = _score_pose_pred(dom, d_cond, pp_id_twin)
                # 2. Same-condition vs opposite-condition other-scene swap
                pp_same = _predict_b1_family(model, d_cond, dev, swap_z_donor=_shift_donor(d_cond, 1))
                cond_rec['z_swap_same'] = _score_pose_pred(dom, d_cond, pp_same)
                cross_src = donor_opp if donor_opp is not None else _shift_donor(d_cond, 7)
                pp_cross = _predict_b1_family(model, d_cond, dev, swap_z_donor=_shift_donor(cross_src, 1))
                cond_rec['z_swap_cross'] = _score_pose_pred(dom, d_cond, pp_cross)

                deltas = {}
                for h_tag in ('H1', 'H5'):
                    fh = cond_rec['full_history'][h_tag]
                    nh = cond_rec['no_history'][h_tag]
                    sh = cond_rec['shuffled_history'][h_tag]
                    mh = cond_rec['mismatched_history'][h_tag]
                    zid = cond_rec['z_swap_id_twin'][h_tag]
                    zs = cond_rec['z_swap_same'][h_tag]
                    zc = cond_rec['z_swap_cross'][h_tag]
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
                        for k in ('delta_hist_obj_disp', 'delta_hist_ee_disp', 'delta_hist_obj_eff',
                                  'delta_shuf_obj_disp', 'delta_mismatch_obj_disp',
                                  'delta_z_idtwin_obj_disp', 'delta_z_idtwin_obj_eff', 'delta_z_idtwin_ee_disp',
                                  'delta_zswap_obj_disp', 'delta_zswap_obj_eff', 'delta_zswap_ee_disp')
                    }
            m_res['summary_by_condition'][cond] = sum_c

        # Interaction summaries: Persistent vs Fresh & Frozen-Physics vs Fresh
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
            zswap_gain = 0.5 * (sc['persistent_gain_low'][h_tag]['deltas']['delta_zswap_ee_disp'] + sc['persistent_gain_high'][h_tag]['deltas']['delta_zswap_ee_disp'])
            z_id_fresh_eff = sc['fresh_disturbance'][h_tag]['deltas']['delta_z_idtwin_obj_eff']
            z_id_fresh_ee = sc['fresh_disturbance'][h_tag]['deltas']['delta_z_idtwin_ee_disp']
            z_id_pg_eff = 0.5 * (sc['persistent_gain_low'][h_tag]['deltas']['delta_z_idtwin_obj_eff'] + sc['persistent_gain_high'][h_tag]['deltas']['delta_z_idtwin_obj_eff'])
            z_id_pg_ee = 0.5 * (sc['persistent_gain_low'][h_tag]['deltas']['delta_z_idtwin_ee_disp'] + sc['persistent_gain_high'][h_tag]['deltas']['delta_z_idtwin_ee_disp'])
            z_id_phys_eff = float(np.mean([sc[c][h_tag]['deltas']['delta_z_idtwin_obj_eff'] for c in phys_conds]))
            m_res['interaction_summary'][h_tag] = dict(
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
                zswap_gain_ee_disp=zswap_gain,
            )

        out_res['models'][mname] = m_res
        s1 = m_res['interaction_summary']['H1']
        print(
            f'[EXP-B-S65F] {mname:26s} | OOD Phys R2={s1["frozen_phys_mean_full_obj_eff_r2"]*100:+5.1f}% '
            f'RMSE={s1["frozen_phys_mean_full_obj_eff_rmse"]:.4f} | '
            f'dHist_phys={s1["frozen_phys_mean_dHist_obj_eff"]:+.4f} dHist_gain={s1["persistent_gain_mean_dHist_obj_eff"]:+.4f} '
            f'dHist_fresh={s1["fresh_dHist_obj_eff"]:+.4f} | '
            f'I_gain(Obj/EE)={s1["I_hist_gain_obj_eff"]:+.4f}/{s1["I_hist_gain_ee_disp"]:+.4f} '
            f'zSwap(Phys/Gain)={s1["zswap_phys_obj_disp"]:+.4f}/{s1["zswap_gain_ee_disp"]:+.4f}',
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    RES_S65F.mkdir(parents=True, exist_ok=True)
    out_p = RES_S65F / 'expB_v2_b1_variants_s65f.json'
    dump_strict_json(out_p, out_res)
    print(f'[SAVED] {out_p}', flush=True)
    return out_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--variants', nargs='*', default=None)
    args = ap.parse_args()
    eval_expB_b1_variants_s65f(device=args.device, variants=args.variants, seed=args.seed)


if __name__ == '__main__':
    main()
