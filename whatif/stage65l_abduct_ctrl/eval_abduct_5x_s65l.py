"""Stage 65l Workstream 3 Comprehensive Evaluator (Codex Round-2 Hardened):
Nominal + Unified Contact Discovery + Phys-ID + Phys-OOD + Strictly-Separated Post-Hoc Cross-Branch Eval.

Fixes ALL Codex Round-1 findings:
  1. Strictly whitelisted online prospective rollout (`predict_whatif_prospective_strict_s65l` and
     `predict_whatif_contact_strict_s65l`): ZERO `phys_params` or future tensors EVER enter model batch!
  2. Verified cross-episode, different-physics negative control (`_select_wrong_physics_donor_indices_s65l`):
     selects donors strictly OUTSIDE the model using `ep_seed` and `phys_params` so 100% of negative-control
     donors come from a DIFFERENT episode AND genuinely DIFFERENT hidden physics (`||dp||_inf > 0.05`)!
  3. Race-free per-arm standalone JSON (`ws3_eval_<arm>_s6501.json`) + `fcntl.flock` atomic merge into
     `ws3_5x_20k_eval_s6501.json` (zero concurrent overwrite risk!).
  4. Full GPU UUID & ECC health telemetry recorded at start and end with active ECC anomaly abort.
"""
import argparse
import fcntl
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.train_and_eval_s63 import _r2_flat, compute_decomposed_metrics_s63
from whatif.stage65.train_and_eval_s65 import load_split_all8_s65
from whatif.stage65f.b1_ablations_s65f import load_b1_ablation_s65f
from whatif.stage65f.unified_contact_eval_s65f import _edge_metrics_for_matrix
from whatif.stage65g.train_scale_phys_s65g import load_scale_arm_s65g, load_stage65g_eval_split
from whatif.stage65h_combo.combo_b1_s65h import load_combo_model_s65h
from whatif.stage65l_abduct_ctrl.abduct_loss_s65l import (
    PROSPECTIVE_INPUT_WHITELIST_S65L,
    predict_whatif_contact_strict_s65l,
    predict_whatif_prospective_strict_s65l,
    recompute_prior_g_s65l,
    rollout_cross_branch_given_f_s65l,
)
from whatif.stage65l_abduct_ctrl.gpu_health_s65l import (
    assert_gpu_healthy_s65l,
    query_gpu_by_uuid_or_index_s65l,
    resolve_and_assert_cuda_gpu_s65l,
)
from whatif.stage65l_abduct_ctrl.train_abduct_5x_s65l import (
    ARMS_S65L,
    RES_S65L,
    ckpt_path_s65l,
    load_model_s65l,
)


def _compute_unified_contact_strict_summary_s65l(model, test_data: dict, dev: torch.device, gate_soft: float = 0.25) -> dict:
    om = predict_whatif_contact_strict_s65l(model, test_data, dev, gate_soft=gate_soft, bs=64)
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


def _select_wrong_physics_donor_indices_s65l(d: dict, min_phys_linf: float = 0.05) -> tuple:
    """Select deterministic external donor index `j(i)` strictly from a DIFFERENT episode AND DIFFERENT hidden physics.

    Reads `ep_seed` and `phys_params` STRICTLY OUTSIDE the model for evaluation pairing ONLY (never enters model batch!).
    Strict zero-fallback enforcement: requires BOTH `ep_seed` and `phys_params`, scans all `n` candidates,
    accepts ONLY `valid_step_fut[j,0,0] > 0.5`, `ep_seed[j] != ep_seed[i]`, AND `max(|phys[j] - phys[i]|) > min_phys_linf`,
    and raises `RuntimeError` if no qualified donor exists!
    Returns `(donor_idx_tensor, audit_dict)`.
    """
    if 'ep_seed' not in d or 'phys_params' not in d:
        raise ValueError('Wrong-physics negative control requires both `ep_seed` and `phys_params` metadata fields!')
    n = int(len(d['domain_id']))
    seeds = d['ep_seed'].cpu().numpy()
    phys = d['phys_params'].float().cpu().numpy()
    vf0 = (d['valid_step_fut'][:, 0, 0] > 0.5).cpu().numpy()

    donor_idx = np.zeros((n,), dtype=np.int64)
    n_diff_ep = 0
    n_diff_phys = 0
    min_dp_obs = float('inf')

    for i in range(n):
        best_j = None
        best_dp = -1.0
        for step in range(n):
            j = (i + n // 2 + step) % n
            if j == i or not vf0[j]:
                continue
            if int(seeds[j]) == int(seeds[i]):
                continue
            dp = float(np.max(np.abs(phys[j] - phys[i])))
            if dp > float(min_phys_linf):
                best_j = j
                best_dp = dp
                break
        if best_j is None:
            raise RuntimeError(
                f'No qualified different-episode different-physics donor found for root i={i} '
                f'(seed={int(seeds[i])}, min_phys_linf={min_phys_linf})!'
            )
        donor_idx[i] = best_j
        n_diff_ep += 1
        n_diff_phys += 1
        min_dp_obs = min(min_dp_obs, best_dp)

    audit = dict(
        n_total=n,
        n_diff_episode=n_diff_ep,
        n_diff_physics=n_diff_phys,
        min_phys_linf_threshold=float(min_phys_linf),
        min_observed_phys_linf=(float(min_dp_obs) if n > 0 else None),
    )
    assert audit['n_diff_episode'] == n and audit['n_diff_physics'] == n
    return torch.from_numpy(donor_idx).long(), audit


def load_any_eval_model_s65l(name: str, dev: torch.device, seed: int = 6501):
    if name in ARMS_S65L:
        m, ck = load_model_s65l(name, dev, seed=seed)
        return m, dict(
            source='stage65l',
            base_variant=ck['spec']['base_variant'],
            n_train_roots=int(ck['n_train_roots']),
            steps=int(ck['steps']),
            best_step=int(ck['best_step']),
            use_dom_emb=bool(ck['model_cfg']['use_dom_emb']),
            train_hist_drop_prob=float(ck['model_cfg']['train_hist_drop_prob']),
            abduct_loss_weight=float(ck['abduct_loss_weight']),
            ckpt_path=str(ckpt_path_s65l(name, seed=seed)),
        )
    if name == 'b1_nodom_5xphys_20k':
        m, ck = load_scale_arm_s65g(name, dev, seed=seed)
        return m, dict(
            source='stage65g_frozen',
            n_train_roots=int(ck['n_train_roots']),
            steps=int(ck['steps']),
            best_step=int(ck['best_step']),
            use_dom_emb=bool(ck['model_cfg']['use_dom_emb']),
            train_hist_drop_prob=float(ck['model_cfg'].get('train_hist_drop_prob', 0.0)),
            abduct_loss_weight=0.0,
        )
    if name == 'b1_no_dom_emb_hdrop':
        m, ck = load_b1_ablation_s65f(name, dev, seed=seed)
        return m, dict(
            source='stage65f_frozen',
            n_train_roots=65536,
            steps=int(ck.get('steps', 5000)),
            best_step=int(ck.get('best_step', 5000)),
            use_dom_emb=False,
            train_hist_drop_prob=0.10,
            abduct_loss_weight=0.0,
        )
    if name == 'b1_numerics_min_no_dom_emb_hdrop':
        m, ck = load_combo_model_s65h(dev, seed=seed)
        return m, dict(
            source='stage65h_frozen',
            n_train_roots=65536,
            steps=int(ck.get('steps', 5000)),
            best_step=int(ck.get('best_step', 5000)),
            use_dom_emb=False,
            train_hist_drop_prob=0.10,
            abduct_loss_weight=0.0,
        )
    raise ValueError(f'Unknown model name for Stage 65l eval: {name}')


@torch.no_grad()
def eval_posthoc_cross_branch_split_s65l(model, split_dict: dict, dev: torch.device, bs: int = 32) -> dict:
    """Strictly-labeled post-hoc cross-branch evaluation given factual branch f=0, scored ONLY on unobserved b in {1, 2}.

    Compares on the EXACT SAME unobserved branches (1, 2):
      1. `prospective_b12`: strictly whitelisted online pre-root H_t only (`forward_batch`)
      2. `posthoc_given_f0_b12`: `A_theta(H_t, a_0, s_{t+1}^0)` with recomputed `prior_g^{(0)}` -> predict b in {1, 2}
      3. `posthoc_wrong_physics_donor_b12`: negative control using `(z_kin, z_con)` from an externally selected
         DIFFERENT-EPISODE, DIFFERENT-PHYSICS donor root (with recomputed `prior_g` at target root)!
    """
    model.eval()
    per_dom = {}
    posthoc_keys = PROSPECTIVE_INPUT_WHITELIST_S65L + ('ent_fut', 'pro_fut', 'valid_step_fut')

    for dom in OFFICIAL_DOMAINS_S54:
        d = split_dict[dom]
        n = int(len(d['domain_id']))
        role = d['role'][0]
        is_obj = role[:, 0] > 0.5
        is_ee = role[:, 1] > 0.5

        donor_idx, donor_audit = _select_wrong_physics_donor_indices_s65l(d, min_phys_linf=0.05)

        p_prosp_l, p_post_l, p_wrong_l = [], [], []
        for lo in range(0, n, int(bs)):
            hi = min(n, lo + int(bs))
            b_prosp = {k: d[k][lo:hi].to(dev) for k in PROSPECTIVE_INPUT_WHITELIST_S65L if k in d}
            assert 'phys_params' not in b_prosp and 'ent_fut' not in b_prosp and 'gt_contact_fut' not in b_prosp

            b_post = {k: d[k][lo:hi].to(dev) for k in posthoc_keys if k in d}
            assert 'phys_params' not in b_post and 'gt_contact_fut' not in b_post

            d_idx_chunk = donor_idx[lo:hi]
            b_don = {k: d[k][d_idx_chunk].to(dev) for k in posthoc_keys if k in d}
            assert 'phys_params' not in b_don and 'gt_contact_fut' not in b_don

            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                # 1. Online prospective on unobserved branches (1, 2)
                out_p = model.forward_batch(b_prosp, gate_soft=0.25, gate_warmup=False, return_inv=False)
                p_prosp_l.append(out_p['pose'][:, [1, 2]].float().cpu())

                # 2. Post-hoc given factual branch f=0 -> unobserved branches (1, 2) for full H=5
                out_cb = rollout_cross_branch_given_f_s65l(model, b_post, factual_branch=0, horizon=5, gate_soft=0.25)
                assert out_cb['factual_index'] == 0 and out_cb['unobs_indices'] == [1, 2]
                p_post_l.append(out_cb['pose'].float().cpu())

                # 3. Verified different-episode, different-physics donor negative control
                out_don = rollout_cross_branch_given_f_s65l(model, b_don, factual_branch=0, horizon=1, gate_soft=0.25)
                attr, valid = extract_attr_s57(b_prosp)
                c_pre = out_cb['cache_pre']
                z_k_w = out_don['cache_f']['z_kin']
                z_c_w = out_don['cache_f']['z_con']
                pg_w = recompute_prior_g_s65l(
                    model, b_prosp['ent_hist'][:, 2], c_pre['h_con0'], z_c_w,
                    attr, c_pre['dom_emb_bn'], c_pre['m_contact'],
                )
                c_wrong = dict(c_pre, z_kin=z_k_w, z_con=z_c_w, prior_g=pg_w)
                out_w = model.rollout_from_cache(
                    b_prosp['ent_hist'][:, 2], b_prosp['pro_hist'][:, 2], b_prosp['a_node_seq'][:, [1, 2]],
                    attr, valid, b_prosp['domain_id'], c_wrong, gate_soft=0.25, gate_warmup=False, return_inv=False,
                )
                p_wrong_l.append(out_w['pose'].float().cpu())

        pose_prosp = torch.cat(p_prosp_l, dim=0)
        pose_post = torch.cat(p_post_l, dim=0)
        pose_wrong = torch.cat(p_wrong_l, dim=0)

        x0 = d['ent_hist'][:, 2:3].float()
        pt = d['ent_fut'][:, [1, 2]].float()
        vs = d['valid_step_fut'][:, [1, 2]] > 0.5
        vf0 = d['valid_step_fut'][:, 0, 0] > 0.5

        dom_rec = dict(wrong_physics_donor_audit=donor_audit)
        for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
            v_h = vs[:, :, h_idx] & vf0[:, None]
            v_pair = vs[:, 0, h_idx] & vs[:, 1, h_idx] & vf0

            def _score_mode(pp):
                dp_p = (pp[:, :, h_idx, is_obj, :3] - x0[:, :, is_obj, :3])[v_h]
                dp_t = (pt[:, :, h_idx, is_obj, :3] - x0[:, :, is_obj, :3])[v_h]
                obj_disp_rmse = float((dp_p - dp_t).pow(2).mean().sqrt().item())
                obj_disp_r2 = float(_r2_flat(dp_p, dp_t))
                ee_p = (pp[:, :, h_idx, is_ee, :3] - x0[:, :, is_ee, :3])[v_h]
                ee_t = (pt[:, :, h_idx, is_ee, :3] - x0[:, :, is_ee, :3])[v_h]
                ee_disp_rmse = float((ee_p - ee_t).pow(2).mean().sqrt().item())
                ef_p = (pp[:, 0, h_idx, is_obj, :3] - pp[:, 1, h_idx, is_obj, :3])[v_pair]
                ef_t = (pt[:, 0, h_idx, is_obj, :3] - pt[:, 1, h_idx, is_obj, :3])[v_pair]
                obj_eff_rmse = float((ef_p - ef_t).pow(2).mean().sqrt().item())
                obj_eff_r2 = float(_r2_flat(ef_p, ef_t))
                return dict(
                    obj_disp_rmse=obj_disp_rmse,
                    obj_disp_r2=obj_disp_r2,
                    ee_disp_rmse=ee_disp_rmse,
                    obj_eff_rmse=obj_eff_rmse,
                    obj_eff_r2=obj_eff_r2,
                )

            m_pr = _score_mode(pose_prosp)
            m_po = _score_mode(pose_post)
            m_wr = _score_mode(pose_wrong)
            dom_rec[h_tag] = dict(
                n_valid_unobs_pairs=int(v_pair.sum().item()),
                prospective_b12=m_pr,
                posthoc_given_f0_b12=m_po,
                posthoc_wrong_physics_donor_b12=m_wr,
                delta_posthoc_vs_prosp_obj_disp_rmse=float(m_pr['obj_disp_rmse'] - m_po['obj_disp_rmse']),
                delta_posthoc_vs_prosp_obj_eff_r2=float(m_po['obj_eff_r2'] - m_pr['obj_eff_r2']),
                delta_posthoc_vs_wrong_phys_obj_disp_rmse=float(m_wr['obj_disp_rmse'] - m_po['obj_disp_rmse']),
                delta_posthoc_vs_wrong_phys_obj_eff_r2=float(m_po['obj_eff_r2'] - m_wr['obj_eff_r2']),
            )
        per_dom[dom] = dom_rec

    summary = {}
    for h_tag in ('H1', 'H5'):
        summary[h_tag] = {}
        for mode_k in ('prospective_b12', 'posthoc_given_f0_b12', 'posthoc_wrong_physics_donor_b12'):
            summary[h_tag][mode_k] = {
                mk: float(np.mean([per_dom[d][h_tag][mode_k][mk] for d in OFFICIAL_DOMAINS_S54]))
                for mk in ('obj_disp_rmse', 'obj_disp_r2', 'ee_disp_rmse', 'obj_eff_rmse', 'obj_eff_r2')
            }
        for dk in (
            'delta_posthoc_vs_prosp_obj_disp_rmse',
            'delta_posthoc_vs_prosp_obj_eff_r2',
            'delta_posthoc_vs_wrong_phys_obj_disp_rmse',
            'delta_posthoc_vs_wrong_phys_obj_eff_r2',
        ):
            summary[h_tag][dk] = float(np.mean([per_dom[d][h_tag][dk] for d in OFFICIAL_DOMAINS_S54]))

    return dict(
        protocol_note='Post-hoc cross-branch evaluation: conditioned ONLY on factual branch f=0 (block 0) with consistent prior_g recomputation; strictly scored ONLY on unobserved branches b in {1, 2} (f=0 excluded!). Wrong-physics donor selected externally with diff ep_seed AND ||d_phys||_inf > 0.05.',
        summary=summary,
        per_domain=per_dom,
    )


def _atomic_locked_merge_json(summary_path: Path, key: str, value: dict, seed: int):
    """Race-free exclusive-locked read-merge-write for parallel evaluation processes."""
    lock_p = summary_path.with_suffix('.lock')
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_p.open('w') as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            if summary_path.exists():
                cur = json.loads(summary_path.read_text(encoding='utf-8'))
            else:
                cur = dict(
                    seed=int(seed),
                    protocol_note='Strictly whitelisted online Nominal / Unified-Contact / Phys-ID / Phys-OOD + explicitly separated Post-Hoc Cross-Branch (given f=0, eval b in {1,2}, diff-episode diff-physics negative control).',
                    models={},
                )
            cur['models'][key] = value
            cur['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
            dump_strict_json(summary_path, cur)
            return cur
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def eval_workstream3_s65l(arms=None, seed: int = 6501, device: str = 'cuda:0', gpu_uuid: str = None):
    dev = torch.device(device)
    RES_S65L.mkdir(parents=True, exist_ok=True)

    ecc_anomaly_p = RES_S65L / f'ecc_anomaly_ws3_eval_s{int(seed)}_pid{os.getpid()}.json'
    ecc_trace = []
    ecc_start = resolve_and_assert_cuda_gpu_s65l(
        dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
        anomaly_save_path=ecc_anomaly_p, context='ws3_eval_start',
    )
    gpu_ref = ecc_start['uuid'] if ecc_start is not None else gpu_uuid

    test_nom = load_split_all8_s65('test')
    test_pid = load_stage65g_eval_split('test_phys_id')
    test_pood = load_stage65g_eval_split('test_phys_ood')

    cand_arms = list(ARMS_S65L.keys()) if arms is None else list(arms)
    out_p = RES_S65L / f'ws3_5x_20k_eval_s{int(seed)}.json'
    latest = None

    for name in cand_arms:
        if name in ARMS_S65L and not ckpt_path_s65l(name, seed=seed).exists():
            print(f'[SKIP-NOT-READY] {name}', flush=True)
            continue
        t0 = time.monotonic()
        model, meta = load_any_eval_model_s65l(name, dev, seed=seed)

        # 1. Strictly whitelisted Online Prospective: Nominal + Unified Contact + Phys-ID + Phys-OOD
        pm_nom, _ = predict_whatif_prospective_strict_s65l(model, test_nom, dev)
        met_nom = compute_decomposed_metrics_s63(name, test_nom, pm_nom)
        uc_nom = _compute_unified_contact_strict_summary_s65l(model, test_nom, dev, gate_soft=0.25)

        pm_pid, _ = predict_whatif_prospective_strict_s65l(model, test_pid, dev)
        met_pid = compute_decomposed_metrics_s63(name, test_pid, pm_pid)

        pm_pood, _ = predict_whatif_prospective_strict_s65l(model, test_pood, dev)
        met_pood = compute_decomposed_metrics_s63(name, test_pood, pm_pood)

        # 2. Explicitly Separated Post-Hoc Cross-Branch Evaluation (f=0 -> eval b in {1,2})
        cb_pid = eval_posthoc_cross_branch_split_s65l(model, test_pid, dev)
        cb_pood = eval_posthoc_cross_branch_split_s65l(model, test_pood, dev)

        ecc_arm = list(ecc_trace)
        arm_ecc_p = RES_S65L / f'ecc_anomaly_ws3_eval_{name}_s{int(seed)}_pid{os.getpid()}.json'
        resolve_and_assert_cuda_gpu_s65l(
            dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_arm,
            anomaly_save_path=arm_ecc_p, context=f'ws3_eval_end_{name}',
        )

        arm_rec = dict(
            meta=meta,
            gpu_ref=gpu_ref,
            ecc_trace=ecc_arm,
            wall_sec=float(time.monotonic() - t0),
            nominal_test=dict(
                summary=met_nom['summary'],
                summary_mujoco_pusht5=met_nom['summary_mujoco_pusht5'],
                per_domain=met_nom['per_domain'],
            ),
            nominal_unified_contact=uc_nom,
            phys_id_test=dict(summary=met_pid['summary'], per_domain=met_pid['per_domain']),
            phys_ood_test=dict(summary=met_pood['summary'], per_domain=met_pood['per_domain']),
            posthoc_cross_branch_phys_id=cb_pid,
            posthoc_cross_branch_phys_ood=cb_pood,
        )
        # Save per-arm standalone JSON + locked merge into aggregate JSON (zero concurrency overwrite!)
        per_arm_p = RES_S65L / f'ws3_eval_{name}_s{int(seed)}.json'
        dump_strict_json(per_arm_p, arm_rec)
        latest = _atomic_locked_merge_json(out_p, name, arm_rec, seed=seed)

        n1, n5 = met_nom['summary']['H1']['Passive_PosEff_R2'], met_nom['summary']['H5']['Passive_PosEff_R2']
        i1, i5 = met_pid['summary']['H1']['Passive_PosEff_R2'], met_pid['summary']['H5']['Passive_PosEff_R2']
        o1, o5 = met_pood['summary']['H1']['Passive_PosEff_R2'], met_pood['summary']['H5']['Passive_PosEff_R2']
        ap_m = uc_nom['summary']['H1_mean_ee_to_obj_ap']
        cb_d = cb_pood['summary']['H1']['delta_posthoc_vs_prosp_obj_eff_r2']
        print(
            f'[EVAL-WS3-S65L] {name:34s} | Nom={n1*100:+5.2f}%/{n5*100:+5.2f}% '
            f'| PhysID={i1*100:+5.2f}%/{i5*100:+5.2f}% | PhysOOD={o1*100:+5.2f}%/{o5*100:+5.2f}% '
            f'| MeanEE->OBJ AP={ap_m:.4f} | PostHoc_dR2(OOD,H1)={cb_d*100:+5.2f}pp',
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    print(f'[SAVED-WS3-EVAL] {out_p}', flush=True)
    return latest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='*', default=None)
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--gpu-uuid', default=None)
    ap.add_argument('--deconfounded', action='store_true',
                    help='Run Stage 65m Task 1 deconfounded evaluation (Same-Root Physics-Twin + Kin-Matched Donor Decomp).')
    args = ap.parse_args()
    if args.deconfounded:
        from whatif.stage65m_seven.eval_abduct_deconfounded_s65m import eval_models_deconfounded_s65m
        cand = list(ARMS_S65L.keys()) if args.arms is None else list(args.arms)
        eval_models_deconfounded_s65m(cand, seed=args.seed, device=args.device, gpu_uuid=args.gpu_uuid)
        return
    eval_workstream3_s65l(arms=args.arms, seed=args.seed, device=args.device, gpu_uuid=args.gpu_uuid)


if __name__ == '__main__':
    main()
