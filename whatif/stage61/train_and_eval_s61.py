"""Stage 61 Unified Training, Evaluation & Full Audits (`WhatIf-v8.5` SE(2)-Equivariant Disjoint Pure-Graph SCM).

Reuses the exact Stage 59 bug-fixed dataset (`data/stage59/`), identical `evaluate_model_decomposed_s59` evaluator,
and frozen Stage 59 JEPA baselines + Stage 60 `WhatIf-v8.4` results for 100% apples-to-apples comparison
WITHOUT modifying any Stage 48-60 file!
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
from whatif.stage59.train_and_eval_s59 import (
    compute_train_norm_stats_whatif_s59,
    evaluate_model_decomposed_s59,
    load_split_all8_s59,
    sample_balanced_batch_s59,
)
from whatif.stage60.train_and_eval_s60 import RES_S60, load_model_s60
from whatif.stage61.verify_stage61 import WHATIF_CONFIGS_S61, _se2_transform_pose
from whatif.stage61.whatif_v85_s61 import (
    PureNeuralSCMWhatIfV85,
    compute_whatif_v85_loss,
)

RES_S61 = ROOT / 'results/stage61'


def load_model_s61(model_kind, device, load_readout=False):
    if model_kind in WHATIF_CONFIGS_S61 or model_kind.startswith('val_ab_v85'):
        p = RES_S61 / f'wm_s61_{model_kind}.pt'
        ck = torch.load(p, map_location='cpu', weights_only=False)
        m = PureNeuralSCMWhatIfV85(**ck['config']).to(device)
        m.load_state_dict(ck['model_state'], strict=True)
        m.eval()
        return m, None, ck
    return load_model_s60(model_kind, device, load_readout=load_readout)


def train_whatif_s61(
    variant, steps=2500, bs_per_dom=8, grad_accum=2, lr=1.8e-3, wd=3.0e-3, seed=6101,
    tf_k=1, contact_prob=0.0, move_w_eff=0.0, move_w_disp=0.0, huber_beta=2.5,
    n_hops_override=None, width_override=None, edge_dim_override=None,
    kin_hid_override=None, con_dim_override=None,
    dropout_override=None, contact_dropout_override=None, noise_override=None,
    out_name=None, device='cuda',
):
    RES_S61.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    cfg = copy.deepcopy(WHATIF_CONFIGS_S61[variant])
    if n_hops_override is not None:
        cfg['n_hops'] = int(n_hops_override)
    if width_override is not None:
        cfg['width'] = int(width_override)
    if edge_dim_override is not None:
        cfg['edge_dim'] = int(edge_dim_override)
    if kin_hid_override is not None:
        cfg['kin_hid'] = int(kin_hid_override)
    if con_dim_override is not None:
        cfg['con_dim'] = int(con_dim_override)
    if dropout_override is not None:
        cfg['dropout'] = float(dropout_override)
    if contact_dropout_override is not None:
        cfg['contact_dropout'] = float(contact_dropout_override)
    if noise_override is not None:
        cfg['state_noise'] = float(noise_override)
    save_name = out_name or variant

    train_data = load_split_all8_s59('train')
    val_data = load_split_all8_s59('val')
    pro_m, pro_s, sc_c, sc_d, cm_c, cm_d, sc_ec, sc_ed = compute_train_norm_stats_whatif_s59(train_data)

    # STRICT ISOLATED RNG STREAMS (identical shared init & identical batch/tf sequences across all 5 variants!)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model = PureNeuralSCMWhatIfV85(**cfg).to(dev)
    model.set_norm_stats(pro_m, pro_s, sc_c, sc_d, cm_c, cm_d, sc_ec, sc_ed)
    ema_model = copy.deepcopy(model).eval()
    if dev.type == 'cuda':
        model.enable_compiled_substep()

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
        f'=== Training {save_name} (v8.5 SE2, {n_params:,} params, hops={cfg["n_hops"]}, steps={steps}, '
        f'bs={bs_per_dom}x{grad_accum}/dom, cp={contact_prob}, mw={move_w_eff}/{move_w_disp}, beta={huber_beta}, '
        f'drop={cfg["dropout"]}/{cfg["contact_dropout"]}, noise={cfg["state_noise"]}, wd={wd}, tf_k={tf_k}, dev={dev}) ===',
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
                loss, _ = compute_whatif_v85_loss(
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
            ep_c = gp.get('ep_ee_to_obj', float('nan'))
            elapsed = time.monotonic() - t0
            cw_eff = float(np.mean([ev['per_domain'][d]['H1']['Passive_PosEff_R2'] for d in ('cw_pushing', 'cw_picking', 'cw_stacking2')]))
            cw_rob = float(np.mean([ev['per_domain'][d]['H1']['Robot_PosEff_R2'] for d in ('cw_pushing', 'cw_picking', 'cw_stacking2')]))
            cw_pro = float(np.mean([ev['per_domain'][d]['H1']['Proprio_Eff_R2'] for d in ('cw_pushing', 'cw_picking', 'cw_stacking2')]))
            ogd_eff = float(ev['per_domain']['ogbench_double']['H1']['Passive_PosEff_R2'])
            fs_eff = float(ev['per_domain']['fetch_slide']['H1']['Passive_PosEff_R2'])
            print(
                f'  [{save_name}] st={step:4d}/{steps} ({elapsed/step:.2f}s) L={loss_val:.2f} '
                f'| 8D H1: PosEff={s1["Passive_PosEff_R2"]*100:5.1f}% (RMSE={s1["Passive_PosEff_RMSE"]:.3f}) '
                f'PosDisp={s1["Passive_PosDisp_R2"]*100:5.1f}% Amp={s1["Passive_PosAmpRatio"]:.2f} Rob={s1["Robot_PosEff_R2"]*100:4.1f}% '
                f'| H5: Eff={s5["Passive_PosEff_R2"]*100:5.1f}% Disp={s5["Passive_PosDisp_R2"]*100:5.1f}% '
                f'| 5D={m1["Passive_PosEff_R2"]*100:4.1f}% OGD={ogd_eff*100:4.1f}% FS={fs_eff*100:4.1f}% '
                f'CW={cw_eff*100:4.1f}%(Rob{cw_rob*100:4.1f}%/Pro{cw_pro*100:4.1f}%) '
                f'| gtE={gt_auc:.2f} epC={ep_c:.2f}',
                flush=True,
            )
            history.append(dict(
                step=step, loss=loss_val, val_score=float(val_score),
                H1_PosEff=s1['Passive_PosEff_R2'], H1_PosDisp=s1['Passive_PosDisp_R2'],
                H5_PosEff=s5['Passive_PosEff_R2'], H5_PosDisp=s5['Passive_PosDisp_R2'],
                OGD_H1_PosEff=ogd_eff, FS_H1_PosEff=fs_eff,
                CW_H1_PosEff=cw_eff, CW_H1_Rob=cw_rob, CW_H1_Pro=cw_pro,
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
    out_p = RES_S61 / f'wm_s61_{save_name}.pt'
    torch.save(ckpt, out_p)
    print(f'[SAVED] {out_p} (best_step={best_step}, best_val={best_score:.4f}, batch_sha={ckpt["batch_sequence_sha256"][:12]})', flush=True)


def run_eval_all_s61(device='cuda'):
    RES_S61.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    val_data = load_split_all8_s59('val')
    test_data = load_split_all8_s59('test')

    r2_s60 = json.loads((RES_S60 / 'decomposed_r2_s60.json').read_text())
    results = {'val': dict(r2_s60['val']), 'test': dict(r2_s60['test'])}

    for mk in WHATIF_CONFIGS_S61.keys():
        if not (RES_S61 / f'wm_s61_{mk}.pt').exists():
            print(f'[WARN] Missing Stage 61 checkpoint for {mk}, skipping.', flush=True)
            continue
        m, _, _ = load_model_s61(mk, dev)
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

    out_p = RES_S61 / 'decomposed_r2_s61.json'
    out_p.write_text(json.dumps(results, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)


@torch.no_grad()
def run_full_audits_s61(device='cuda'):
    RES_S61.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    test_data = load_split_all8_s59('test')

    full_m, _, full_ckpt = load_model_s61('whatif_v85_full', dev)
    noexo_ckpt = torch.load(RES_S61 / 'wm_s61_whatif_v85_no_exo.pt', map_location='cpu', weights_only=False)
    nodel_ckpt = torch.load(RES_S61 / 'wm_s61_ab_v85_no_delta.pt', map_location='cpu', weights_only=False)
    nosw_ckpt = torch.load(RES_S61 / 'wm_s61_ab_v85_no_switch.pt', map_location='cpu', weights_only=False)
    nograph_ckpt = torch.load(RES_S61 / 'wm_s61_whatif_v85_no_graph.pt', map_location='cpu', weights_only=False)

    sf, sn = full_ckpt['model_state'], noexo_ckpt['model_state']
    diff_keys = sorted(list(set(sf.keys()) ^ set(sn.keys())))
    all_exo_only = all(k.startswith('neural_exo_') for k in diff_keys)

    seed_chk = int(full_ckpt['seed'])
    torch.manual_seed(seed_chk); m_init_f = PureNeuralSCMWhatIfV85(**full_ckpt['config'])
    torch.manual_seed(seed_chk); m_init_n = PureNeuralSCMWhatIfV85(**noexo_ckpt['config'])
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
        tf_sha256_v85_full=full_ckpt['tf_h_sha256'],
        all5_tf_sha256_exact_match=bool(
            full_ckpt['tf_h_sha256'] == noexo_ckpt['tf_h_sha256']
            == nodel_ckpt['tf_h_sha256'] == nosw_ckpt['tf_h_sha256'] == nograph_ckpt['tf_h_sha256']
        ),
        ab_no_delta_exo_mode=nodel_ckpt['config']['exo_mode'],
        ab_no_switch_exo_mode=nosw_ckpt['config']['exo_mode'],
        diff_keys=diff_keys,
    )

    # 100% Full-Test 2048/2048 18D Contact-Graph Zeroing Audit (`edge_gate` controls `M_contact` ONLY!)
    ev_normal = evaluate_model_decomposed_s59('whatif_v85_full', full_m, test_data, dev)
    orig_eg = full_m.edge_gate

    class _ZeroGate(torch.nn.Module):
        def forward(self, x):
            return x.new_full((*x.shape[:-1], 1), -1e4)

    full_m.edge_gate = _ZeroGate().to(dev)
    ev_zeroed = evaluate_model_decomposed_s59('whatif_v85_full', full_m, test_data, dev)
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

    # Trained-Weight Exact SE(2) Contact Equivariance Audit across all 8 domains (FP32)
    m_se2 = copy.deepcopy(full_m).float().eval()
    m_se2.ee_self_delta.weight.zero_(); m_se2.ee_self_delta.bias.zero_()
    m_se2.ee_vel_damp.weight.zero_(); m_se2.ee_vel_damp.bias.zero_()
    m_se2.kin_impulse_head.net[-1].weight.zero_(); m_se2.kin_impulse_head.net[-1].bias.zero_()
    m_se2.pro_msg_head.net[-1].weight.zero_(); m_se2.pro_msg_head.net[-1].bias.zero_()
    m_se2.proprio_self_delta.weight.zero_(); m_se2.proprio_self_delta.bias.zero_()
    m_se2.proprio_ret.weight.zero_(); m_se2.proprio_ret.bias.zero_()
    theta = 1.17
    shift = torch.tensor([0.37, -0.52], device=dev, dtype=torch.float32)
    se2_per_dom = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = test_data[dom]
        b = {k: v[:16].to(dev) for k, v in d.items() if k != 'gt_contact_fut'}
        b['a_node_seq'] = torch.zeros_like(b['a_node_seq'])
        b['act_hist_node'] = torch.zeros_like(b['act_hist_node'])
        b_rot = {k: v.clone() for k, v in b.items()}
        b_rot['ent_hist'] = _se2_transform_pose(b['ent_hist'], theta, shift)
        b_rot['ent_fut'] = _se2_transform_pose(b['ent_fut'], theta, shift)
        o1 = m_se2.forward_batch(b, gate_soft=0.25, exo_weight=1.0, return_inv=False)
        o2 = m_se2.forward_batch(b_rot, gate_soft=0.25, exo_weight=1.0, return_inv=False)
        p1_rot = _se2_transform_pose(o1['pose'], theta, shift)
        oi = (b['role'][0, :, 0] > 0.5)
        se2_per_dom[dom] = dict(
            obj_pos_max_err=float((p1_rot[:, :, :, oi, 0:3] - o2['pose'][:, :, :, oi, 0:3]).abs().max().item()),
            obj_rot6_max_err=float((p1_rot[:, :, :, oi, 3:9] - o2['pose'][:, :, :, oi, 3:9]).abs().max().item()),
            obj_vel_max_err=float((p1_rot[:, :, :, oi, 9:15] - o2['pose'][:, :, :, oi, 9:15]).abs().max().item()),
            e_prob_max_err=float((o1['e_prob'][:, :, :, oi] - o2['e_prob'][:, :, :, oi]).abs().max().item()),
        )
    se2_audit = dict(
        theta_rad=theta, shift_xy=[0.37, -0.52],
        max_obj_pos_err_all8=max(v['obj_pos_max_err'] for v in se2_per_dom.values()),
        max_obj_rot6_err_all8=max(v['obj_rot6_max_err'] for v in se2_per_dom.values()),
        max_e_prob_err_all8=max(v['e_prob_max_err'] for v in se2_per_dom.values()),
        per_domain=se2_per_dom,
    )

    weight_audit = {}
    for mk in WHATIF_CONFIGS_S61.keys():
        p = RES_S61 / f'wm_s61_{mk}.pt'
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
        trained_se2_contact_equivariance_audit=se2_audit,
        weight_audit=weight_audit,
    )
    out_p = RES_S61 / 'trained_weight_audit_s61.json'
    out_p.write_text(json.dumps(audit_report, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['train_whatif', 'eval_all', 'audit'])
    ap.add_argument('--variant', type=str, default='whatif_v85_full')
    ap.add_argument('--out_name', type=str, default=None)
    ap.add_argument('--steps', type=int, default=2500)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--grad_accum', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1.8e-3)
    ap.add_argument('--wd', type=float, default=3.0e-3)
    ap.add_argument('--seed', type=int, default=6101)
    ap.add_argument('--tf_k', type=int, default=1)
    ap.add_argument('--contact_prob', type=float, default=0.0)
    ap.add_argument('--move_w_eff', type=float, default=0.0)
    ap.add_argument('--move_w_disp', type=float, default=0.0)
    ap.add_argument('--huber_beta', type=float, default=2.5)
    ap.add_argument('--n_hops', type=int, default=None)
    ap.add_argument('--width', type=int, default=None)
    ap.add_argument('--edge_dim', type=int, default=None)
    ap.add_argument('--kin_hid', type=int, default=None)
    ap.add_argument('--con_dim', type=int, default=None)
    ap.add_argument('--dropout', type=float, default=None)
    ap.add_argument('--contact_dropout', type=float, default=None)
    ap.add_argument('--state_noise', type=float, default=None)
    ap.add_argument('--device', type=str, default='cuda')
    args = ap.parse_args()

    if args.mode == 'train_whatif':
        train_whatif_s61(
            args.variant, steps=args.steps, bs_per_dom=args.bs, grad_accum=args.grad_accum,
            lr=args.lr, wd=args.wd, seed=args.seed, tf_k=args.tf_k,
            contact_prob=args.contact_prob, move_w_eff=args.move_w_eff, move_w_disp=args.move_w_disp,
            huber_beta=args.huber_beta, n_hops_override=args.n_hops,
            width_override=args.width, edge_dim_override=args.edge_dim,
            kin_hid_override=args.kin_hid, con_dim_override=args.con_dim,
            dropout_override=args.dropout, contact_dropout_override=args.contact_dropout,
            noise_override=args.state_noise, out_name=args.out_name, device=args.device,
        )
    elif args.mode == 'eval_all':
        run_eval_all_s61(device=args.device)
    elif args.mode == 'audit':
        run_full_audits_s61(device=args.device)


if __name__ == '__main__':
    main()
