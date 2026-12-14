"""Stage 60 Unified Training, Evaluation, Full Audits, Latency & CEM Runner (`WhatIf-v8.4` on clean `data/stage59/`).

Strictly reuses the clean bug-fixed Stage 59 dataset (`data/stage59/`), 256-episode disjoint goal manifest
(`eval_goals_s59.pt`), action normalization (`act_norm_stats_s59.pt`), and exact `ForkJEPAAlignedCEMS59` solver,
enabling 100% apples-to-apples comparison against Stage 59's `WhatIf-v8.3.1`, `WhatIf-v8.1`, and all 4 paper-aligned
JEPA baselines WITHOUT modifying any historical Stage 48-59 file!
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

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage59.collect_official_s59 import DATA_S59
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59, OfficialEnvS59
from whatif.stage59.planner_s59 import (
    ForkJEPAAlignedCEMS59,
    Stage59GoalStateAdapter,
    evaluate_cem_goal_state_s59,
)
from whatif.stage59.train_and_eval_s59 import (
    RES_S59,
    compute_train_norm_stats_whatif_s59,
    evaluate_model_decomposed_s59,
    load_model_s59,
    load_split_all8_s59,
    sample_balanced_batch_s59,
)
from whatif.stage60.whatif_v84_s60 import (
    PureNeuralSCMWhatIfV84,
    compute_whatif_v84_loss,
)

RES_S60 = ROOT / 'results/stage60'

WHATIF_CONFIGS_S60 = {
    'whatif_v84_full': dict(
        arch_ver='v8.4', width=192, edge_dim=320, n_hops=1, substep_clip=4.5, dropout=0.05, state_noise=0.008,
        exo_mode='neural', use_graph=True, use_delta_msg=True, use_switch_msg=True,
        use_recurrent_mem=True, use_inv_act=True,
    ),
    'whatif_v84_no_exo': dict(
        arch_ver='v8.4', width=192, edge_dim=320, n_hops=1, substep_clip=4.5, dropout=0.05, state_noise=0.008,
        exo_mode='none', use_graph=True, use_delta_msg=True, use_switch_msg=True,
        use_recurrent_mem=True, use_inv_act=True,
    ),
    'ab_v84_no_delta': dict(
        arch_ver='v8.4', width=192, edge_dim=320, n_hops=1, substep_clip=4.5, dropout=0.05, state_noise=0.008,
        exo_mode='neural', use_graph=True, use_delta_msg=False, use_switch_msg=True,
        use_recurrent_mem=True, use_inv_act=True,
    ),
    'ab_v84_no_switch': dict(
        arch_ver='v8.4', width=192, edge_dim=320, n_hops=1, substep_clip=4.5, dropout=0.05, state_noise=0.008,
        exo_mode='neural', use_graph=True, use_delta_msg=True, use_switch_msg=False,
        use_recurrent_mem=True, use_inv_act=True,
    ),
    'whatif_v84_no_graph': dict(
        arch_ver='v8.4', width=192, edge_dim=320, n_hops=1, substep_clip=4.5, dropout=0.05, state_noise=0.008,
        exo_mode='none', use_graph=False, use_delta_msg=False, use_switch_msg=False,
        use_recurrent_mem=True, use_inv_act=True,
    ),
}


def load_model_s60(model_kind, device, load_readout=False):
    if model_kind in WHATIF_CONFIGS_S60 or model_kind.startswith('val_ab_'):
        p = RES_S60 / f'wm_s60_{model_kind}.pt'
        ck = torch.load(p, map_location='cpu', weights_only=False)
        m = PureNeuralSCMWhatIfV84(**ck['config']).to(device)
        m.load_state_dict(ck['model_state'], strict=True)
        m.eval()
        return m, None, ck
    return load_model_s59(model_kind, device, load_readout=load_readout)


def train_whatif_s60(
    variant, steps=2500, bs_per_dom=8, grad_accum=2, lr=1.8e-3, wd=1.2e-3, seed=6001,
    tf_k=1, contact_prob=0.0, move_w_eff=0.0, move_w_disp=0.0, huber_beta=2.5,
    n_hops_override=None, width_override=None, edge_dim_override=None,
    dropout_override=None, noise_override=None, out_name=None, device='cuda',
):
    RES_S60.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    cfg = copy.deepcopy(WHATIF_CONFIGS_S60[variant])
    if n_hops_override is not None:
        cfg['n_hops'] = int(n_hops_override)
    if width_override is not None:
        cfg['width'] = int(width_override)
    if edge_dim_override is not None:
        cfg['edge_dim'] = int(edge_dim_override)
    if dropout_override is not None:
        cfg['dropout'] = float(dropout_override)
    if noise_override is not None:
        cfg['state_noise'] = float(noise_override)
    save_name = out_name or variant

    train_data = load_split_all8_s59('train')
    val_data = load_split_all8_s59('val')
    pro_m, pro_s, sc_c, sc_d, cm_c, cm_d, sc_ec, sc_ed = compute_train_norm_stats_whatif_s59(train_data)

    # STRICT ISOLATED RNG STREAMS (identical shared init & identical batch/tf sequences across all 5 variants!)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model = PureNeuralSCMWhatIfV84(**cfg).to(dev)
    model.set_norm_stats(pro_m, pro_s, sc_c, sc_d, cm_c, cm_d, sc_ec, sc_ed)
    ema_model = copy.deepcopy(model).eval()

    batch_gen = torch.Generator(device=dev).manual_seed(int(seed) + 10000)
    tf_rng = np.random.default_rng(int(seed) + 20000)
    batch_hasher = hashlib.sha256()
    tf_hasher = hashlib.sha256()

    train_gpu, contact_idx_gpu = {}, {}
    keep_keys = (
        'ent_hist', 'pro_hist', 'act_hist_node', 'hist_valid', 'a_node_seq',
        'ent_fut', 'pro_fut', 'valid_step_fut', 'role', 'parts', 'part_mask', 'domain_id',
    )
    for dom in OFFICIAL_DOMAINS_S54:
        d = train_data[dom]
        train_gpu[dom] = {k: d[k].to(dev) for k in keep_keys}
        is_obj = (d['role'][0, :, 0] > 0.5)
        e_mag = (d['ent_fut'][:, 1, 0, is_obj, :3] - d['ent_fut'][:, 2, 0, is_obj, :3]).norm(dim=-1).amax(dim=-1)
        e_mag5 = (d['ent_fut'][:, 1, 4, is_obj, :3] - d['ent_fut'][:, 2, 4, is_obj, :3]).norm(dim=-1).amax(dim=-1)
        idx_c = torch.nonzero((e_mag > 0.02) | (e_mag5 > 0.04), as_tuple=False).squeeze(-1)
        contact_idx_gpu[dom] = idx_c.to(dev) if len(idx_c) > 0 else None

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(wd))
    def _lr_mult(st):
        if st <= 200:
            return float(st) / 200.0
        prog = float(st - 200) / max(1.0, float(steps - 200))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    best_score = -1e9
    best_state = None
    best_step = 0
    t0 = time.monotonic()
    history = []

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f'=== Training {save_name} (v8.4, {n_params:,} params, hops={cfg["n_hops"]}, steps={steps}, '
        f'bs={bs_per_dom}x{grad_accum}/dom, cp={contact_prob}, mw={move_w_eff}/{move_w_disp}, beta={huber_beta}, '
        f'drop={cfg["dropout"]}, noise={cfg["state_noise"]}, wd={wd}, tf_k={tf_k}, dev={dev}) ===',
        flush=True,
    )

    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        for _acc in range(int(grad_accum)):
            batch = sample_balanced_batch_s59(
                train_gpu, bs_per_dom, dev, contact_idx=contact_idx_gpu, contact_prob=float(contact_prob),
                torch_gen=batch_gen, hasher=batch_hasher,
            )
            tf_h = tf_rng.choice([1, 2, 3, 4], size=int(tf_k), replace=False).tolist() if tf_k > 0 else []
            tf_hasher.update(np.asarray(tf_h, dtype=np.int32).tobytes())
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                loss, _ = compute_whatif_v84_loss(
                    model, batch, step=step, total_steps=steps, tf_h_indices=tf_h,
                    huber_beta=float(huber_beta), move_w_eff=float(move_w_eff),
                    move_w_disp=float(move_w_disp), return_parts=True,
                )
                loss_scaled = loss / float(grad_accum)
            loss_scaled.backward()
            loss_val += float(loss.item()) / float(grad_accum)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        sched.step()

        ema_decay = min(0.995, 1.0 - 1.0 / max(5.0, float(step)))
        with torch.no_grad():
            for pe, pm in zip(ema_model.parameters(), model.parameters()):
                pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)

        if step in (500, 1000, 1250, 1500, 1750, 2000, 2250, 2500, steps) or (step % 500 == 0):
            ev = evaluate_model_decomposed_s59(variant, ema_model, val_data, dev, bs=64)
            s1, s5 = ev['summary']['H1'], ev['summary']['H5']
            m1 = ev['summary_mujoco_pusht5']['H1']
            val_score = (
                0.35 * s1['Passive_PosEff_R2'] + 0.35 * s5['Passive_PosEff_R2']
                + 0.15 * s1['Passive_PosDisp_R2'] + 0.15 * s5['Passive_PosDisp_R2']
            )
            gp = s1.get('graph_proxy', {})
            gt_auc = gp.get('gt_sim_edge_auroc', float('nan'))
            mot_auc = gp.get('motion_proxy_auroc', float('nan'))
            pro_ee = gp.get('ep_pro_to_ee', float('nan'))
            elapsed = time.monotonic() - t0
            cw_eff = float(np.mean([ev['per_domain'][d]['H1']['Passive_PosEff_R2'] for d in ('cw_pushing', 'cw_picking', 'cw_stacking2')]))
            cw_rob = float(np.mean([ev['per_domain'][d]['H1']['Robot_PosEff_R2'] for d in ('cw_pushing', 'cw_picking', 'cw_stacking2')]))
            fs_eff = float(ev['per_domain']['fetch_slide']['H1']['Passive_PosEff_R2'])
            print(
                f'  [{save_name}] st={step:4d}/{steps} ({elapsed/step:.2f}s) L={loss_val:.2f} '
                f'| 8D H1: PosEff={s1["Passive_PosEff_R2"]*100:5.1f}% (RMSE={s1["Passive_PosEff_RMSE"]:.3f}) '
                f'PosDisp={s1["Passive_PosDisp_R2"]*100:5.1f}% Amp={s1["Passive_PosAmpRatio"]:.2f} Rob={s1["Robot_PosEff_R2"]*100:4.1f}% '
                f'| H5: Eff={s5["Passive_PosEff_R2"]*100:5.1f}% Disp={s5["Passive_PosDisp_R2"]*100:5.1f}% '
                f'| 5D={m1["Passive_PosEff_R2"]*100:4.1f}% FS={fs_eff*100:4.1f}% CW={cw_eff*100:4.1f}%(Rob{cw_rob*100:4.1f}%) '
                f'| gtE={gt_auc:.2f} pEE={pro_ee:.2f}',
                flush=True,
            )
            history.append(dict(
                step=step, loss=loss_val, val_score=float(val_score),
                H1_PosEff=s1['Passive_PosEff_R2'], H1_PosDisp=s1['Passive_PosDisp_R2'],
                H5_PosEff=s5['Passive_PosEff_R2'], H5_PosDisp=s5['Passive_PosDisp_R2'],
                FS_H1_PosEff=fs_eff, CW_H1_PosEff=cw_eff, CW_H1_Rob=cw_rob,
            ))
            if val_score > best_score:
                best_score = val_score
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

    ckpt = dict(
        variant=save_name, base_variant=variant, config=cfg,
        n_params=n_params, seed=int(seed), steps=int(steps), best_step=int(best_step),
        best_val_score=float(best_score), bs_per_dom=int(bs_per_dom), grad_accum=int(grad_accum),
        lr=float(lr), wd=float(wd), tf_k=int(tf_k), contact_prob=float(contact_prob),
        move_w_eff=float(move_w_eff), move_w_disp=float(move_w_disp), huber_beta=float(huber_beta),
        batch_sequence_sha256=batch_hasher.hexdigest(),
        tf_h_sha256=tf_hasher.hexdigest(),
        history=history, model_state=best_state,
    )
    out_p = RES_S60 / f'wm_s60_{save_name}.pt'
    torch.save(ckpt, out_p)
    print(f'[SAVED] {out_p} (best_step={best_step}, best_val={best_score:.4f}, batch_sha={ckpt["batch_sequence_sha256"][:12]})', flush=True)


def run_eval_all_s60(device='cuda'):
    RES_S60.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    val_data = load_split_all8_s59('val')
    test_data = load_split_all8_s59('test')

    r2_s59 = json.loads((RES_S59 / 'decomposed_r2_s59.json').read_text())
    results = {'val': dict(r2_s59['val']), 'test': dict(r2_s59['test'])}

    for mk in WHATIF_CONFIGS_S60.keys():
        if not (RES_S60 / f'wm_s60_{mk}.pt').exists():
            print(f'[WARN] Missing Stage 60 checkpoint for {mk}, skipping.', flush=True)
            continue
        m, _, _ = load_model_s60(mk, dev)
        for sp_name, sp_data in (('val', val_data), ('test', test_data)):
            results[sp_name][mk] = evaluate_model_decomposed_s59(mk, m, sp_data, dev, bs=64)
        s1 = results['test'][mk]['summary']['H1']
        s5 = results['test'][mk]['summary']['H5']
        m1 = results['test'][mk]['summary_mujoco_pusht5']['H1']
        cw1 = float(np.mean([results['test'][mk]['per_domain'][d]['H1']['Passive_PosEff_R2'] for d in ('cw_pushing', 'cw_picking', 'cw_stacking2')]))
        print(
            f'  [TEST {mk:24s}] 8D H1: PosEff={s1["Passive_PosEff_R2"]*100:6.2f}% ({s1["Passive_PosEff_RMSE"]:.4f}) '
            f'PosDisp={s1["Passive_PosDisp_R2"]*100:6.2f}% ({s1["Passive_PosDisp_RMSE"]:.4f}) CT={s1["Passive_PosCT_RMSE"]:.4f} '
            f'Amp={s1["Passive_PosAmpRatio"]:.2f} RotEff={s1["Passive_RotEff_R2"]*100:+5.1f}% VelEff={s1["Passive_VelEff_R2"]*100:+5.1f}% '
            f'| H5: Eff={s5["Passive_PosEff_R2"]*100:5.2f}% Disp={s5["Passive_PosDisp_R2"]*100:5.2f}% | 5D={m1["Passive_PosEff_R2"]*100:5.2f}% CW={cw1*100:5.2f}%',
            flush=True,
        )

    out_p = RES_S60 / 'decomposed_r2_s60.json'
    out_p.write_text(json.dumps(results, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)


@torch.no_grad()
def run_full_audits_s60(device='cuda'):
    RES_S60.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    test_data = load_split_all8_s59('test')

    full_m, _, full_ckpt = load_model_s60('whatif_v84_full', dev)
    noexo_ckpt = torch.load(RES_S60 / 'wm_s60_whatif_v84_no_exo.pt', map_location='cpu', weights_only=False)
    nodel_ckpt = torch.load(RES_S60 / 'wm_s60_ab_v84_no_delta.pt', map_location='cpu', weights_only=False)
    nosw_ckpt = torch.load(RES_S60 / 'wm_s60_ab_v84_no_switch.pt', map_location='cpu', weights_only=False)
    nograph_ckpt = torch.load(RES_S60 / 'wm_s60_whatif_v84_no_graph.pt', map_location='cpu', weights_only=False)

    sf, sn = full_ckpt['model_state'], noexo_ckpt['model_state']
    diff_keys = sorted(list(set(sf.keys()) ^ set(sn.keys())))
    all_exo_only = all(k.startswith('neural_exo_') for k in diff_keys)

    seed_chk = int(full_ckpt['seed'])
    torch.manual_seed(seed_chk); m_init_f = PureNeuralSCMWhatIfV84(**full_ckpt['config'])
    torch.manual_seed(seed_chk); m_init_n = PureNeuralSCMWhatIfV84(**noexo_ckpt['config'])
    sf_i, sn_i = m_init_f.state_dict(), m_init_n.state_dict()
    max_shared_init_diff = max(float((sf_i[k] - sn_i[k]).abs().max().item()) for k in sn_i.keys())

    exo_audit = dict(
        n_diff_keys=len(diff_keys), all_neural_exo_only=all_exo_only,
        shared_init_max_diff=max_shared_init_diff,
        batch_sha256_full=full_ckpt['batch_sequence_sha256'],
        all5_batch_sha256_exact_match=bool(
            full_ckpt['batch_sequence_sha256'] == noexo_ckpt['batch_sequence_sha256']
            == nodel_ckpt['batch_sequence_sha256'] == nosw_ckpt['batch_sequence_sha256'] == nograph_ckpt['batch_sequence_sha256']
        ),
        tf_sha256_v84_full=full_ckpt['tf_h_sha256'],
        all5_tf_sha256_exact_match=bool(
            full_ckpt['tf_h_sha256'] == noexo_ckpt['tf_h_sha256']
            == nodel_ckpt['tf_h_sha256'] == nosw_ckpt['tf_h_sha256'] == nograph_ckpt['tf_h_sha256']
        ),
        ab_no_delta_exo_mode=nodel_ckpt['config']['exo_mode'],
        ab_no_switch_exo_mode=nosw_ckpt['config']['exo_mode'],
        diff_keys=diff_keys,
    )

    # 100% Full-Test 2048/2048 18D Contact-Graph Zeroing Audit (`edge_gate` controls `M_contact` ONLY!)
    ev_normal = evaluate_model_decomposed_s59('whatif_v84_full', full_m, test_data, dev)
    orig_eg = full_m.edge_gate
    class _ZeroGate(torch.nn.Module):
        def forward(self, x):
            return x.new_full((*x.shape[:-1], 1), -1e4)
    full_m.edge_gate = _ZeroGate().to(dev)
    ev_zeroed = evaluate_model_decomposed_s59('whatif_v84_full', full_m, test_data, dev)
    max_passive_diff_18d = 0.0
    total_roots = 0
    for dom in OFFICIAL_DOMAINS_S54:
        d = test_data[dom]
        n = len(d['domain_id'])
        total_roots += n
        is_obj = (d['role'][0, :, 0] > 0.5)
        for lo in range(0, n, 64):
            b = {k: v[lo:lo + 64].to(dev) for k, v in d.items() if k != 'gt_contact_fut'}
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                p_z = full_m.forward_batch(b, gate_soft=0.25, exo_weight=1.0, return_inv=False)['pose'].float()
            d12 = (p_z[:, 1, :, is_obj, :] - p_z[:, 2, :, is_obj, :]).abs().max().item()
            d23 = (p_z[:, 2, :, is_obj, :] - p_z[:, 3, :, is_obj, :]).abs().max().item()
            max_passive_diff_18d = max(max_passive_diff_18d, float(d12), float(d23))
    full_m.edge_gate = orig_eg

    graph_zero_audit = dict(
        coverage=f'{total_roots}/{total_roots} test roots (100%), branches k in {{1,2,3}}, all H=5, all 18D',
        normal_H1_Passive_PosEff_R2=ev_normal['summary']['H1']['Passive_PosEff_R2'],
        zeroed_H1_Passive_PosEff_R2=ev_zeroed['summary']['H1']['Passive_PosEff_R2'],
        normal_H5_Passive_PosEff_R2=ev_normal['summary']['H5']['Passive_PosEff_R2'],
        zeroed_H5_Passive_PosEff_R2=ev_zeroed['summary']['H5']['Passive_PosEff_R2'],
        max_passive_cf_diff_18d_when_graph_zeroed=max_passive_diff_18d,
        zero_shortcut_verified=bool(max_passive_diff_18d == 0.0),
    )

    # 100% Full-Test 1792/1792 H1 & H5 PROPRIO Slot-6 Ablation
    pro_ablation = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = test_data[dom]
        if float(d['role'][0, 6, 3].item()) < 0.5:
            continue
        is_obj = (d['role'][0, :, 0] > 0.5)
        is_ee = (d['role'][0, :, 1] > 0.5)
        n = len(d['domain_id'])
        ee1, obj1, pro1, ee5, obj5, pro5 = [], [], [], [], [], []
        ep_po_max = 0.0
        for lo in range(0, n, 64):
            b = {k: v[lo:lo + 64].to(dev) for k, v in d.items() if k != 'gt_contact_fut'}
            b_z = dict(b); b_z['pro_hist'] = torch.zeros_like(b['pro_hist'])
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                o1 = full_m.forward_batch(b, gate_soft=0.25, exo_weight=1.0, return_inv=False)
                o2 = full_m.forward_batch(b_z, gate_soft=0.25, exo_weight=1.0, return_inv=False)
            ee1.append((o1['pose'][:, 1:4, 0, is_ee, :3] - o2['pose'][:, 1:4, 0, is_ee, :3]).float().pow(2).cpu())
            obj1.append((o1['pose'][:, 1:4, 0, is_obj, :3] - o2['pose'][:, 1:4, 0, is_obj, :3]).float().pow(2).cpu())
            pro1.append((o1['proprio'][:, 1:4, 0] - o2['proprio'][:, 1:4, 0]).float().pow(2).cpu())
            ee5.append((o1['pose'][:, 1:4, 4, is_ee, :3] - o2['pose'][:, 1:4, 4, is_ee, :3]).float().pow(2).cpu())
            obj5.append((o1['pose'][:, 1:4, 4, is_obj, :3] - o2['pose'][:, 1:4, 4, is_obj, :3]).float().pow(2).cpu())
            pro5.append((o1['proprio'][:, 1:4, 4] - o2['proprio'][:, 1:4, 4]).float().pow(2).cpu())
            ep_po_max = max(ep_po_max, float(o1['e_prob'][:, :, :, is_obj, 6].max().item()))
        pro_ablation[dom] = dict(
            n_roots_checked=n,
            ee_pos_delta_rms_h1=float(torch.cat(ee1).mean().sqrt().item()),
            obj_pos_delta_rms_h1=float(torch.cat(obj1).mean().sqrt().item()),
            proprio_pred_delta_rms_h1=float(torch.cat(pro1).mean().sqrt().item()),
            ee_pos_delta_rms_h5=float(torch.cat(ee5).mean().sqrt().item()),
            obj_pos_delta_rms_h5=float(torch.cat(obj5).mean().sqrt().item()),
            proprio_pred_delta_rms_h5=float(torch.cat(pro5).mean().sqrt().item()),
            ep_pro_to_obj_max=ep_po_max,
        )

    weight_audit = {}
    for mk in WHATIF_CONFIGS_S60.keys():
        p = RES_S60 / f'wm_s60_{mk}.pt'
        if not p.exists():
            continue
        ck = torch.load(p, map_location='cpu', weights_only=False)
        sd = ck['model_state']
        n_nf = sum(int((~torch.isfinite(v)).sum().item()) for v in sd.values() if torch.is_tensor(v))
        weight_audit[mk] = dict(
            n_params=int(ck['n_params']), n_keys=len(sd), n_nonfinite=n_nf,
            best_step=ck['best_step'], batch_sha256_prefix=ck['batch_sequence_sha256'][:16],
        )

    audit_report = dict(
        exo_single_factor_audit=exo_audit,
        causal_graph_zeroing_hook=graph_zero_audit,
        final_graph_summary=dict(H1=ev_normal['summary']['H1']['graph_proxy'], H5=ev_normal['summary']['H5']['graph_proxy']),
        final_graph_per_domain_H1={dom: ev_normal['per_domain'][dom]['H1']['graph_proxy'] for dom in OFFICIAL_DOMAINS_S54},
        proprio_slot6_ablation=pro_ablation,
        weight_audit=weight_audit,
    )
    out_p = RES_S60 / 'trained_weight_audit_s60.json'
    out_p.write_text(json.dumps(audit_report, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)


def run_cem_s60(model_kind, domains=None, out_path=None, batch_envs=8, device='cuda'):
    RES_S60.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    goals = torch.load(DATA_S59 / 'eval_goals_s59.pt', map_location='cpu', weights_only=False)
    act_stats = torch.load(DATA_S59 / 'act_norm_stats_s59.pt', map_location='cpu', weights_only=False)
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)

    m, _, _ = load_model_s60(model_kind, dev, load_readout=False)
    adapter = Stage59GoalStateAdapter(model_kind, m, device=dev)

    per_domain = {}
    for dom in dom_list:
        t0 = time.monotonic()
        res = evaluate_cem_goal_state_s59(
            dom, adapter, goals[dom], act_stats[dom]['mean'], act_stats[dom]['std'],
            eval_blocks=10, horizon=5, num_samples=300, num_elites=30, num_iters=None,
            batch_envs=batch_envs, device=dev,
        )
        per_domain[dom] = res
        print(
            f'  [S60 CEM {model_kind:24s} | {dom:15s}] fin={res["final_success_rate"]*100:5.1f}% '
            f'blkAny={res["block_any_success_rate"]*100:5.1f}% subAny={res["substep_any_success_rate"]*100:5.1f}% '
            f'red={res["mean_dist_reduction_pct"]:+5.1f}% | offR={res["official_env_reward_mean"]:+6.2f} '
            f'offSubAny={res["official_env_substep_any_success_rate"]*100:4.1f}% | ms={res["plan_ms_per_block"]:6.1f} dt={time.monotonic()-t0:.1f}s',
            flush=True,
        )

    def _avg(k):
        return float(np.mean([per_domain[d][k] for d in dom_list]))

    out = dict(
        summary=dict(
            model=model_kind, n_domains=len(dom_list),
            mean_final_success_rate=_avg('final_success_rate'),
            mean_block_any_success_rate=_avg('block_any_success_rate'),
            mean_substep_any_success_rate=_avg('substep_any_success_rate'),
            mean_dist_reduction_pct=_avg('mean_dist_reduction_pct'),
            mean_best_dist_reduction_pct=_avg('mean_best_dist_reduction_pct'),
            mean_official_env_final_success_rate=_avg('official_env_final_success_rate'),
            mean_official_env_block_any_success_rate=_avg('official_env_block_endpoint_any_success_rate'),
            mean_official_env_substep_any_success_rate=_avg('official_env_substep_any_success_rate'),
            mean_plan_ms_per_block=_avg('plan_ms_per_block'),
        ),
        per_domain=per_domain,
    )
    out_p = Path(out_path) if out_path else (RES_S60 / f'cem_s60_{model_kind}.json')
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)


def merge_cem_shards_s60(model_kind, shard_paths):
    per_domain = {}
    for sp in shard_paths:
        per_domain.update(json.loads(Path(sp).read_text())['per_domain'])
    assert set(per_domain.keys()) == set(OFFICIAL_DOMAINS_S54)
    ordered = {dom: per_domain[dom] for dom in OFFICIAL_DOMAINS_S54}
    def _avg(k):
        return float(np.mean([ordered[d][k] for d in OFFICIAL_DOMAINS_S54]))
    out = dict(
        summary=dict(
            model=model_kind, n_domains=8,
            mean_final_success_rate=_avg('final_success_rate'),
            mean_block_any_success_rate=_avg('block_any_success_rate'),
            mean_substep_any_success_rate=_avg('substep_any_success_rate'),
            mean_dist_reduction_pct=_avg('mean_dist_reduction_pct'),
            mean_best_dist_reduction_pct=_avg('mean_best_dist_reduction_pct'),
            mean_official_env_final_success_rate=_avg('official_env_final_success_rate'),
            mean_official_env_block_any_success_rate=_avg('official_env_block_endpoint_any_success_rate'),
            mean_official_env_substep_any_success_rate=_avg('official_env_substep_any_success_rate'),
            mean_plan_ms_per_block=_avg('plan_ms_per_block'),
        ),
        per_domain=ordered,
    )
    out_p = RES_S60 / f'cem_s60_{model_kind}.json'
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    for sp in shard_paths:
        Path(sp).unlink(missing_ok=True)
    print(f'[MERGED] {out_p} | fin={out["summary"]["mean_final_success_rate"]*100:.1f}% blkAny={out["summary"]["mean_block_any_success_rate"]*100:.1f}% subAny={out["summary"]["mean_substep_any_success_rate"]*100:.1f}% red={out["summary"]["mean_dist_reduction_pct"]:+.1f}%', flush=True)


def run_latency_bench_s60(device='cuda'):
    from whatif.stage60.causal_mppi_diff_s60 import CausalMPPIDiffPlannerS60, Stage60TrajectoryAdapter

    RES_S60.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    goals = torch.load(DATA_S59 / 'eval_goals_s59.pt', map_location='cpu', weights_only=False)
    act_stats = torch.load(DATA_S59 / 'act_norm_stats_s59.pt', map_location='cpu', weights_only=False)
    dom = 'ogbench_single'
    env = OfficialEnvS59(dom, frameskip=BLOCK_STEPS_S59)
    ep0 = goals[dom][0]
    obs0 = env.reset(seed=int(ep0['seed']))
    for wb in ep0.get('warmup_actions', []):
        obs0, _, _, _, _ = env.step(wb)
    env.close()

    bench = {}
    for label, mk, use_fast, use_comp in (
        ('whatif_v83_full_dense_orig', 'whatif_v83_full', False, False),
        ('whatif_v83_full_fast_compile', 'whatif_v83_full', True, True),
        ('whatif_v84_full_dense_orig', 'whatif_v84_full', False, False),
        ('whatif_v84_full_fast_compile', 'whatif_v84_full', True, True),
        ('whatif_v84_no_exo_fast_compile', 'whatif_v84_no_exo', True, True),
        ('whatif_v84_no_graph_fast_compile', 'whatif_v84_no_graph', True, True),
        ('lewm_s59', 'lewm_s59', False, False),
        ('fork_jepa_s59', 'fork_jepa_s59', False, False),
        ('cf_jepa_s59', 'cf_jepa_s59', False, False),
    ):
        try:
            m, _, ck = load_model_s60(mk, dev, load_readout=False)
        except FileNotFoundError:
            continue
        ad = Stage60TrajectoryAdapter(
            mk, m, device=dev, cf_jepa_prosp=(mk == 'cf_jepa_s59'),
            use_fast_sparse=use_fast, use_compile=use_comp,
        )
        pl = CausalMPPIDiffPlannerS60(
            dom, act_stats[dom]['mean'], act_stats[dom]['std'],
            horizon=5, num_samples=300, num_elites=30, num_iters=10,
            diff_steps=0, device=dev,
        )
        ad.prepare_goals_batch(dom, [obs0], [ep0['o_goal']], [int(ep0['seed'])])
        for _ in range(3):
            pl.reset(); ad.reset_memory(); ad.prepare_goals_batch(dom, [obs0], [ep0['o_goal']], [int(ep0['seed'])])
            pl.plan_batch(ad, [obs0], [int(ep0['seed'])], rng_seed=0)
        torch.cuda.synchronize(dev)
        ts = []
        for rep in range(5):
            pl.reset(); ad.reset_memory(); ad.prepare_goals_batch(dom, [obs0], [ep0['o_goal']], [int(ep0['seed'])])
            torch.cuda.synchronize(dev)
            t0 = time.monotonic()
            pl.plan_batch(ad, [obs0], [int(ep0['seed'])], rng_seed=rep + 1)
            torch.cuda.synchronize(dev)
            ts.append((time.monotonic() - t0) * 1000.0)
        bench[label] = dict(model=mk, n_params=int(ck['n_params']), ms_mean=float(np.mean(ts)), ms_std=float(np.std(ts)))
        print(f'  [LAT bs=1 {label:34s}] {bench[label]["ms_mean"]:7.1f} +- {bench[label]["ms_std"]:4.1f} ms ({bench[label]["n_params"]:,} params)', flush=True)

    gpu_name = torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'
    out_p = RES_S60 / 'latency_bs1_same_gpu_s60.json'
    out_p.write_text(json.dumps(dict(domain=dom, gpu_name=gpu_name, budget='P=300,H=5,I=10,bs=1,Colored-MPPI', models=bench), indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['train_whatif', 'eval_all', 'audit', 'cem', 'merge_cem', 'latency'])
    ap.add_argument('--variant', type=str, default='whatif_v84_full')
    ap.add_argument('--out_name', type=str, default=None)
    ap.add_argument('--steps', type=int, default=2500)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--grad_accum', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1.8e-3)
    ap.add_argument('--wd', type=float, default=1.2e-3)
    ap.add_argument('--seed', type=int, default=6001)
    ap.add_argument('--tf_k', type=int, default=1)
    ap.add_argument('--contact_prob', type=float, default=0.0)
    ap.add_argument('--move_w_eff', type=float, default=0.0)
    ap.add_argument('--move_w_disp', type=float, default=0.0)
    ap.add_argument('--huber_beta', type=float, default=2.5)
    ap.add_argument('--n_hops', type=int, default=None)
    ap.add_argument('--width', type=int, default=None)
    ap.add_argument('--edge_dim', type=int, default=None)
    ap.add_argument('--dropout', type=float, default=None)
    ap.add_argument('--state_noise', type=float, default=None)
    ap.add_argument('--domains', nargs='+', default=None)
    ap.add_argument('--out', type=str, default=None)
    ap.add_argument('--shards', nargs='+', default=None)
    ap.add_argument('--batch_envs', type=int, default=8)
    ap.add_argument('--device', type=str, default='cuda')
    args = ap.parse_args()

    if args.mode == 'train_whatif':
        train_whatif_s60(
            args.variant, steps=args.steps, bs_per_dom=args.bs, grad_accum=args.grad_accum,
            lr=args.lr, wd=args.wd, seed=args.seed, tf_k=args.tf_k,
            contact_prob=args.contact_prob, move_w_eff=args.move_w_eff, move_w_disp=args.move_w_disp,
            huber_beta=args.huber_beta, n_hops_override=args.n_hops,
            width_override=args.width, edge_dim_override=args.edge_dim,
            dropout_override=args.dropout, noise_override=args.state_noise,
            out_name=args.out_name, device=args.device,
        )
    elif args.mode == 'eval_all':
        run_eval_all_s60(device=args.device)
    elif args.mode == 'audit':
        run_full_audits_s60(device=args.device)
    elif args.mode == 'cem':
        run_cem_s60(args.variant, domains=args.domains, out_path=args.out, batch_envs=args.batch_envs, device=args.device)
    elif args.mode == 'merge_cem':
        merge_cem_shards_s60(args.variant, args.shards)
    elif args.mode == 'latency':
        run_latency_bench_s60(device=args.device)


if __name__ == '__main__':
    main()
