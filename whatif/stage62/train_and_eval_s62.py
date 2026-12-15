"""Stage 62 Training, Strict-JSON Evaluation & 100%-Coverage Trained Weight Audit (`WhatIf-v8.6`).

Key upgrades over Stage 61:
  - Per-horizon variance-normalized loss + multi-start 2-block dense rollout (`h_start in {1,2,3}`, all 4 branches).
  - Decoupled AdamW (`wd_kin=2e-3`, `wd_con=8e-3`), Cosine LR (120-step warmup), and EMA (`decay=0.992`).
  - Identical `batch_sha256` & `tf_sha256` across ALL 5 locked variants (`full`, `no_exo`, `no_delta`, `no_switch`, `no_graph`).
  - Strict RFC-8259 JSON output (`dump_strict_json`, ZERO bare `NaN`s, explicit valid-domain denominators!).
  - Fixed wall-free PushT contact labels (`results/stage62/pusht_gt_contact_fixed_s62.pt`) in trained graph audit,
    explicitly separating contact-proxy labels (noting arm/finger contact vs fingertip) from directed causal
    intervention evidence (`2048/2048` contact-gate zeroing + `1792/1792` Slot-6 proprio ablation).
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
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage59.train_and_eval_s59 import (
    evaluate_model_decomposed_s59,
    load_split_all8_s59,
)
from whatif.stage61.train_and_eval_s61 import RES_S61, load_model_s61
from whatif.stage62.official_rewards_s62 import RES_S62, dump_strict_json, recompute_pusht_gt_contact_s62
from whatif.stage62.verify_stage62 import VARIANTS_S62, _se2_rotate_entities, build_variant_s62
from whatif.stage62.whatif_v86_s62 import PureNeuralSCMWhatIfV86, compute_whatif_v86_loss

MUJOCO_PUSHT5_DOMAINS = ('fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double', 'pusht')
CW3_DOMAINS = ('cw_pushing', 'cw_picking', 'cw_stacking2')


def _strip_compile_prefix(sd: dict) -> dict:
    return {k.replace('_orig_mod.', ''): v for k, v in sd.items()}


def _sample_balanced_batch_s62(train_data, bs_per_dom: int, rng: np.random.Generator, device):
    idx_parts = []
    batch = {}
    keys = [k for k in train_data['fetch_push'].keys() if k != 'gt_contact_fut']
    for k in keys:
        batch[k] = []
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
def update_ema_s62(ema_sd: dict, model: PureNeuralSCMWhatIfV86, decay: float):
    cur_sd = _strip_compile_prefix(model.state_dict())
    for k, v in cur_sd.items():
        if v.is_floating_point():
            ema_sd[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
        else:
            ema_sd[k].copy_(v)


def load_model_s62(model_kind: str, device, load_readout: bool = False):
    if model_kind in VARIANTS_S62:
        p = RES_S62 / f'wm_s62_{model_kind}.pt'
        ck = torch.load(p, map_location='cpu', weights_only=False)
        m = PureNeuralSCMWhatIfV86(**ck['model_cfg']).to(device)
        m.load_state_dict(_strip_compile_prefix(ck['state_dict']), strict=True)
        m.eval()
        return m, None, ck
    return load_model_s61(model_kind, device, load_readout=load_readout)


def train_variant_s62(
    variant_name: str,
    steps: int = 2400,
    bs_per_dom: int = 8,
    grad_accum: int = 2,
    lr: float = 1.5e-3,
    wd_kin: float = 2e-3,
    wd_con: float = 8e-3,
    huber_beta: float = 2.5,
    ema_decay: float = 0.992,
    seed: int = 6201,
    eval_every: int = 250,
    device: str = 'cuda:0',
    out_name: str = None,
    use_compile: bool = True,
):
    RES_S62.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_data = load_split_all8_s59('train')
    val_data = load_split_all8_s59('val')

    model = build_variant_s62(variant_name, seed=seed, device=dev)
    model.fit_scales_s62(train_data)
    init_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_eval_model = build_variant_s62(variant_name, seed=seed, device=dev).eval()
    ema_eval_model.load_state_dict(ema_sd, strict=True)

    n_params = int(sum(p.numel() for p in model.parameters()))
    if use_compile and dev.type == 'cuda':
        model.enable_compiled_substep(mode='default')

    param_groups = model.get_param_groups(lr=lr, wd_kin=wd_kin, wd_con=wd_con)
    opt = torch.optim.AdamW(param_groups, lr=lr)
    warmup_steps = 120

    def _lr_mult(st: int) -> float:
        if st <= warmup_steps:
            return max(0.05, float(st) / float(warmup_steps))
        prog = min(1.0, float(st - warmup_steps) / float(max(1, steps - warmup_steps)))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))

    rng_batch = np.random.default_rng(int(seed) + 10007)
    rng_tf = np.random.default_rng(int(seed) + 20011)
    h_batch = hashlib.sha256()
    h_tf = hashlib.sha256()

    best_score = -1e9
    best_step = 0
    best_state = None
    best_val_detail = None
    best_source = 'ema'
    val_curve = []

    t0 = time.monotonic()
    print(
        f'[TRAIN-S62] start {variant_name} (n_params={n_params:,}) steps={steps} bs={bs_per_dom}x{grad_accum} '
        f'lr={lr} wd=({wd_kin},{wd_con}) beta={huber_beta} ema={ema_decay} seed={seed} dev={device}',
        flush=True,
    )

    for st in range(1, int(steps) + 1):
        model.train()
        mult = _lr_mult(st)
        for pg in opt.param_groups:
            pg['lr'] = lr * mult

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for ga in range(int(grad_accum)):
            b, idx_parts = _sample_balanced_batch_s62(train_data, bs_per_dom, rng_batch, dev)
            h_batch.update(json.dumps(idx_parts, separators=(',', ':')).encode('utf-8'))
            tf_h = int(rng_tf.integers(1, 4))  # {1, 2, 3} -> 2-block multi-start rollout!
            h_tf.update(f'{st}:{ga}:{tf_h};'.encode('utf-8'))
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                loss = compute_whatif_v86_loss(
                    model, b, step=st, total_steps=steps, tf_h_indices=[tf_h], huber_beta=huber_beta,
                ) / float(grad_accum)
            loss.backward()
            loss_acc += float(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
        opt.step()
        # Ramp EMA decay cleanly from early steps so early weights aren't dragged down by random init
        eff_decay = min(float(ema_decay), float(st + 10) / float(st + 40))
        update_ema_s62(ema_sd, model, decay=eff_decay)

        if st == 1 or st % 100 == 0:
            dt = time.monotonic() - t0
            print(f'  [{variant_name}] step={st:4d}/{steps} loss={loss_acc:.4f} lr={lr*mult:.2e} ({dt/st:.2f}s/step)', flush=True)

        if st % int(eval_every) == 0 or st == int(steps):
            # Evaluate BOTH raw model and EMA model on `val` ONLY (zero `test` access!)
            ema_eval_model.load_state_dict(ema_sd, strict=True)
            ema_eval_model.eval()
            val_ema = evaluate_model_decomposed_s59(variant_name, ema_eval_model, val_data, dev)
            model.eval()
            model.disable_compiled_substep()
            val_raw = evaluate_model_decomposed_s59(variant_name, model, val_data, dev)
            if use_compile and dev.type == 'cuda':
                model.enable_compiled_substep(mode='default')

            def _sel_score(vr):
                h1 = vr['summary']['H1']
                h5 = vr['summary']['H5']
                if variant_name == 'whatif_v86_no_graph':
                    return float(h1['Robot_PosEff_R2']) + 0.5 * float(h1['Passive_PosDisp_R2'])
                return 0.65 * float(h1['Passive_PosEff_R2']) + 0.25 * float(h5['Passive_PosEff_R2']) + 0.10 * float(h1['Passive_PosDisp_R2'])

            sc_ema = _sel_score(val_ema)
            sc_raw = _sel_score(val_raw)
            use_ema_win = (sc_ema >= sc_raw)
            sc_cur = sc_ema if use_ema_win else sc_raw
            vr_cur = val_ema if use_ema_win else val_raw
            h1c, h5c = vr_cur['summary']['H1'], vr_cur['summary']['H5']
            cw_pe = sum(vr_cur['per_domain'][d]['H1']['Passive_PosEff_R2'] for d in CW3_DOMAINS) / 3.0
            fs_pe = vr_cur['per_domain']['fetch_slide']['H1']['Passive_PosEff_R2']
            cw_rob = sum(vr_cur['per_domain'][d]['H1']['Robot_PosEff_R2'] for d in CW3_DOMAINS) / 3.0

            val_curve.append(dict(
                step=st, src=('ema' if use_ema_win else 'raw'), sel_score=sc_cur,
                h1_pe=float(h1c['Passive_PosEff_R2']), h1_pd=float(h1c['Passive_PosDisp_R2']),
                h5_pe=float(h5c['Passive_PosEff_R2']), h5_pd=float(h5c['Passive_PosDisp_R2']),
                rot_eff=float(h1c['Passive_RotEff_R2']), rob_eff=float(h1c['Robot_PosEff_R2']),
                cw_pe=float(cw_pe), cw_rob=float(cw_rob), fs_pe=float(fs_pe),
                ema_h1_pe=float(val_ema['summary']['H1']['Passive_PosEff_R2']),
                raw_h1_pe=float(val_raw['summary']['H1']['Passive_PosEff_R2']),
            ))
            print(
                f'  [VAL {variant_name} @{st:4d}] ({("EMA" if use_ema_win else "RAW")}) '
                f'H1_PE={h1c["Passive_PosEff_R2"]*100:+6.2f}% (ema={val_ema["summary"]["H1"]["Passive_PosEff_R2"]*100:+6.2f}% raw={val_raw["summary"]["H1"]["Passive_PosEff_R2"]*100:+6.2f}%) '
                f'H1_PD={h1c["Passive_PosDisp_R2"]*100:+6.2f}% H5_PE={h5c["Passive_PosEff_R2"]*100:+6.2f}% '
                f'H5_PD={h5c["Passive_PosDisp_R2"]*100:+6.2f}% Rot={h1c["Passive_RotEff_R2"]*100:+5.2f}% '
                f'Rob={h1c["Robot_PosEff_R2"]*100:5.1f}% CW_Rob={cw_rob*100:5.1f}% CW_PE={cw_pe*100:+5.2f}% FS_PE={fs_pe*100:+5.2f}%',
                flush=True,
            )
            if sc_cur > best_score:
                best_score = sc_cur
                best_step = st
                best_source = 'ema' if use_ema_win else 'raw'
                best_val_detail = vr_cur
                src_sd = ema_sd if use_ema_win else _strip_compile_prefix(model.state_dict())
                best_state = {k: v.detach().cpu().clone() for k, v in src_sd.items()}

    model_cfg = dict(VARIANTS_S62[variant_name])
    ckpt_name = out_name if out_name else f'wm_s62_{variant_name}.pt'
    out_p = RES_S62 / ckpt_name
    torch.save(dict(
        variant=variant_name,
        model_cfg=model_cfg,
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
        huber_beta=float(huber_beta),
        ema_decay=float(ema_decay),
        batch_sha256=h_batch.hexdigest(),
        tf_sha256=h_tf.hexdigest(),
        wall_sec=float(time.monotonic() - t0),
        val_curve=val_curve,
    ), out_p)
    print(f'[SAVED-S62] {out_p} (best_step={best_step} [{best_source}], wall={time.monotonic()-t0:.1f}s)', flush=True)
    return out_p


@torch.no_grad()
def evaluate_all_s62(device='cuda:3'):
    """Evaluate all 5 locked `WhatIf-v8.6` models on `val` & `test` + merge frozen S61/S60/S59 baselines (STRICT JSON!)."""
    dev = torch.device(device)
    s61_dec = json.loads((RES_S61 / 'decomposed_r2_s61.json').read_text())
    out = dict(val=dict(s61_dec['val']), test=dict(s61_dec['test']))

    val_data = load_split_all8_s59('val')
    test_data = load_split_all8_s59('test')

    for vname in VARIANTS_S62:
        p = RES_S62 / f'wm_s62_{vname}.pt'
        if not p.exists():
            print(f'[SKIP] missing {p}', flush=True)
            continue
        m, _, ck = load_model_s62(vname, dev)
        out['val'][vname] = evaluate_model_decomposed_s59(vname, m, val_data, dev)
        out['test'][vname] = evaluate_model_decomposed_s59(vname, m, test_data, dev)
        h1 = out['test'][vname]['summary']['H1']
        h5 = out['test'][vname]['summary']['H5']
        cw3 = sum(out['test'][vname]['per_domain'][d]['H1']['Passive_PosEff_R2'] for d in CW3_DOMAINS) / 3.0
        print(
            f'[TEST-S62] {vname:20s}: H1_PE={h1["Passive_PosEff_R2"]*100:+6.2f}% (RMSE {h1["Passive_PosEff_RMSE"]:.4f}) '
            f'H1_PD={h1["Passive_PosDisp_R2"]*100:+6.2f}% H5_PE={h5["Passive_PosEff_R2"]*100:+6.2f}% '
            f'H5_PD={h5["Passive_PosDisp_R2"]*100:+6.2f}% (RMSE {h5["Passive_PosDisp_RMSE"]:.4f}) '
            f'Rot={h1["Passive_RotEff_R2"]*100:+5.2f}% Rob={h1["Robot_PosEff_R2"]*100:5.1f}% CW={cw3*100:+5.2f}%',
            flush=True,
        )

    def _count_valid_domains(split_dict):
        counts = {}
        for mk, mv in split_dict.items():
            per_d = mv.get('per_domain', {})
            mc = {}
            for hk in ('H1', 'H5'):
                hc = {}
                sample = next(iter(per_d.values())).get(hk, {})
                for k, v in sample.items():
                    if k == 'graph_proxy' and isinstance(v, dict):
                        hc['graph_proxy'] = {
                            gk: int(sum(
                                1 for d in OFFICIAL_DOMAINS_S54
                                if isinstance(per_d[d][hk]['graph_proxy'].get(gk), (int, float))
                                and not isinstance(per_d[d][hk]['graph_proxy'].get(gk), bool)
                                and math.isfinite(float(per_d[d][hk]['graph_proxy'].get(gk)))
                            ))
                            for gk in v.keys()
                        }
                    elif k != 'phys_unit':
                        hc[k] = int(sum(
                            1 for d in OFFICIAL_DOMAINS_S54
                            if isinstance(per_d[d][hk].get(k), (int, float))
                            and not isinstance(per_d[d][hk].get(k), bool)
                            and math.isfinite(float(per_d[d][hk].get(k)))
                        ))
                mc[hk] = hc
            counts[mk] = mc
        return counts

    out['valid_domain_counts'] = dict(
        val=_count_valid_domains(out['val']),
        test=_count_valid_domains(out['test']),
    )
    dump_strict_json(RES_S62 / 'decomposed_r2_s62.json', out)
    print(f'[SAVED-STRICT-JSON] {RES_S62 / "decomposed_r2_s62.json"}', flush=True)
    return out


@torch.no_grad()
def run_trained_weight_audit_s62(device='cuda:3'):
    """100%-coverage Stage 62 audit: 2048/2048 zero-shortcut, 1792/1792 Slot-6 proprio, FIXED wall-free PushT
    contact labels (old vs fixed transparently separated), 8-domain 25-substep conditional SE(2) diagnostic,
    and 5-variant parity/hash checks (100% STRICT RFC-8259 JSON!)."""
    dev = torch.device(device)
    test_data = load_split_all8_s59('test')

    # Ensure fixed PushT wall-free contact tensor exists
    pusht_fix_p = RES_S62 / 'pusht_gt_contact_fixed_s62.pt'
    if not pusht_fix_p.exists():
        recompute_pusht_gt_contact_s62()
    pusht_fix = torch.load(pusht_fix_p, map_location='cpu', weights_only=False)

    # 1. Exo single-factor & 5-variant hash parity audit
    cks = {v: torch.load(RES_S62 / f'wm_s62_{v}.pt', map_location='cpu', weights_only=False) for v in VARIANTS_S62}
    sd_f = _strip_compile_prefix(cks['whatif_v86_full']['state_dict'])
    sd_ne = _strip_compile_prefix(cks['whatif_v86_no_exo']['state_dict'])
    diff_keys = sorted(set(sd_f.keys()) ^ set(sd_ne.keys()))
    init_f = _strip_compile_prefix(cks['whatif_v86_full']['init_state_dict'])
    init_ne = _strip_compile_prefix(cks['whatif_v86_no_exo']['init_state_dict'])
    shared_init_diff = max(float((init_f[k] - init_ne[k]).abs().max().item()) for k in init_ne.keys())
    b_hashes = {v: cks[v]['batch_sha256'] for v in VARIANTS_S62}
    tf_hashes = {v: cks[v]['tf_sha256'] for v in VARIANTS_S62}
    exo_audit = dict(
        n_diff_keys=len(diff_keys),
        all_neural_exo_only=all(k.startswith('neural_exo_') for k in diff_keys),
        shared_init_max_diff=shared_init_diff,
        batch_sha256_full=b_hashes['whatif_v86_full'],
        all5_batch_sha256_exact_match=(len(set(b_hashes.values())) == 1),
        tf_sha256_v86_full=tf_hashes['whatif_v86_full'],
        all5_tf_sha256_exact_match=(len(set(tf_hashes.values())) == 1),
        ab_no_delta_exo_mode=cks['ab_v86_no_delta']['model_cfg']['exo_mode'],
        ab_no_switch_exo_mode=cks['ab_v86_no_switch']['model_cfg']['exo_mode'],
        diff_keys=diff_keys,
    )

    m_full, _, _ = load_model_s62('whatif_v86_full', dev)

    # 2. Directed Causal Intervention #1: 2048/2048 contact-gate zeroing hook across all H=5 & all 18D
    res_norm = evaluate_model_decomposed_s59('whatif_v86_full', m_full, test_data, dev)
    orig_w = m_full.edge_gate.weight.data.clone()
    orig_b = m_full.edge_gate.bias.data.clone()
    m_full.edge_gate.weight.data.zero_()
    m_full.edge_gate.bias.data.fill_(-100.0)
    res_zero = evaluate_model_decomposed_s59('whatif_v86_full_zero_gate', m_full, test_data, dev)
    max_cf_diff_18d = 0.0
    for dom in OFFICIAL_DOMAINS_S54:
        d = test_data[dom]
        n = int(d['domain_id'].shape[0])
        for s in range(0, n, 64):
            b = {k: v[s:s + 64].to(dev) for k, v in d.items() if k != 'gt_contact_fut'}
            p_z = m_full.forward_batch(b, gate_soft=0.0, exo_weight=1.0)['pose']
            is_obj = (b['role'][:, :, 0] > 0.5)[:, None, :, None]
            d12 = ((p_z[:, 1] - p_z[:, 2]).abs() * is_obj).max().item()
            d23 = ((p_z[:, 2] - p_z[:, 3]).abs() * is_obj).max().item()
            max_cf_diff_18d = max(max_cf_diff_18d, float(d12), float(d23))
    m_full.edge_gate.weight.data.copy_(orig_w)
    m_full.edge_gate.bias.data.copy_(orig_b)
    zero_hook = dict(
        coverage='2048/2048 test roots (100%), branches k in {1,2,3}, all H=5, all 18D',
        normal_H1_Passive_PosEff_R2=float(res_norm['summary']['H1']['Passive_PosEff_R2']),
        zeroed_H1_Passive_PosEff_R2=float(res_zero['summary']['H1']['Passive_PosEff_R2']),
        normal_H5_Passive_PosEff_R2=float(res_norm['summary']['H5']['Passive_PosEff_R2']),
        zeroed_H5_Passive_PosEff_R2=float(res_zero['summary']['H5']['Passive_PosEff_R2']),
        max_passive_cf_diff_18d_when_graph_zeroed=float(max_cf_diff_18d),
        zero_shortcut_verified=bool(max_cf_diff_18d == 0.0),
    )

    # 3. Undirected Simulator Contact-Proxy Discovery (BOTH fixed wall-free PushT AND legacy PushT reported transparently!)
    test_data_fixed = dict(test_data)
    test_data_fixed['pusht'] = dict(test_data['pusht'])
    test_data_fixed['pusht']['gt_contact_fut'] = pusht_fix['gt_contact_fut_fixed']
    res_fixed_graph = evaluate_model_decomposed_s59('whatif_v86_full_fixed_contact', m_full, test_data_fixed, dev)

    graph_per_dom_h1 = {d: res_fixed_graph['per_domain'][d]['H1']['graph_proxy'] for d in OFFICIAL_DOMAINS_S54}
    graph_per_dom_h5 = {d: res_fixed_graph['per_domain'][d]['H5']['graph_proxy'] for d in OFFICIAL_DOMAINS_S54}
    pusht_old_h1 = res_norm['per_domain']['pusht']['H1']['graph_proxy']
    pusht_old_h5 = res_norm['per_domain']['pusht']['H5']['graph_proxy']
    pusht_new_h1 = res_fixed_graph['per_domain']['pusht']['H1']['graph_proxy']
    pusht_new_h5 = res_fixed_graph['per_domain']['pusht']['H5']['graph_proxy']

    def _agg_gp(per_d):
        keys = list(next(iter(per_d.values())).keys())
        vals = {k: float(np.nanmean([per_d[d][k] for d in OFFICIAL_DOMAINS_S54])) for k in keys}
        cnts = {
            k: int(sum(
                1 for d in OFFICIAL_DOMAINS_S54
                if isinstance(per_d[d].get(k), (int, float)) and math.isfinite(float(per_d[d].get(k)))
            ))
            for k in keys
        }
        return vals, cnts

    h1_vals, h1_cnts = _agg_gp(graph_per_dom_h1)
    h5_vals, h5_cnts = _agg_gp(graph_per_dom_h5)
    graph_summary_fixed = dict(
        contact_label_semantics=(
            'Undirected simulator contact proxy (NOT directed causal ground truth): PushT uses Stage 62 fixed '
            'agent<->block collisions only (1,551 false wall hits removed); Fetch/OGB use MuJoCo robot-body vs '
            'object geoms (whole-arm/gripper); CausalWorld uses PyBullet per-finger links 1..5/6..10/11..15 vs block.'
        ),
        H1=h1_vals,
        H1_valid_domain_counts=h1_cnts,
        H5=h5_vals,
        H5_valid_domain_counts=h5_cnts,
        pusht_old_vs_fixed=dict(
            H1_old_gt_sim_edge_auroc=pusht_old_h1['gt_sim_edge_auroc'],
            H1_fixed_gt_sim_edge_auroc=pusht_new_h1['gt_sim_edge_auroc'],
            H1_old_gt_sim_edge_ap=pusht_old_h1['gt_sim_edge_ap'],
            H1_fixed_gt_sim_edge_ap=pusht_new_h1['gt_sim_edge_ap'],
            H5_old_gt_sim_edge_auroc=pusht_old_h5['gt_sim_edge_auroc'],
            H5_fixed_gt_sim_edge_auroc=pusht_new_h5['gt_sim_edge_auroc'],
            H5_old_gt_sim_edge_ap=pusht_old_h5['gt_sim_edge_ap'],
            H5_fixed_gt_sim_edge_ap=pusht_new_h5['gt_sim_edge_ap'],
        ),
    )

    # 4. Directed Causal Intervention #2: 1792/1792 Slot-6 Proprio causal ablation across all 7 robot domains
    pro_abl = {}
    for dom in OFFICIAL_DOMAINS_S54:
        if dom == 'pusht':
            continue
        d = test_data[dom]
        n = int(d['domain_id'].shape[0])
        ee_d1, obj_d1, pr_d1 = [], [], []
        ee_d5, obj_d5, pr_d5 = [], [], []
        ep_po_max = 0.0
        for s in range(0, n, 64):
            b = {k: v[s:s + 64].to(dev) for k, v in d.items() if k != 'gt_contact_fut'}
            b_z = dict(b)
            b_z['pro_hist'] = torch.zeros_like(b['pro_hist'])
            o_n = m_full.forward_batch(b, gate_soft=0.25, exo_weight=1.0)
            o_z = m_full.forward_batch(b_z, gate_soft=0.25, exo_weight=1.0)
            is_ee = (b['role'][:, :, 1] > 0.5)
            is_obj = (b['role'][:, :, 0] > 0.5)
            for bi in range(b['domain_id'].shape[0]):
                ee_d1.append((o_n['pose'][bi, 1:, 0, is_ee[bi], :3] - o_z['pose'][bi, 1:, 0, is_ee[bi], :3]).pow(2).mean().item())
                obj_d1.append((o_n['pose'][bi, 1:, 0, is_obj[bi], :3] - o_z['pose'][bi, 1:, 0, is_obj[bi], :3]).pow(2).mean().item())
                pr_d1.append((o_n['proprio'][bi, 1:, 0] - o_z['proprio'][bi, 1:, 0]).pow(2).mean().item())
                ee_d5.append((o_n['pose'][bi, 1:, 4, is_ee[bi], :3] - o_z['pose'][bi, 1:, 4, is_ee[bi], :3]).pow(2).mean().item())
                obj_d5.append((o_n['pose'][bi, 1:, 4, is_obj[bi], :3] - o_z['pose'][bi, 1:, 4, is_obj[bi], :3]).pow(2).mean().item())
                pr_d5.append((o_n['proprio'][bi, 1:, 4] - o_z['proprio'][bi, 1:, 4]).pow(2).mean().item())
                ep_po = o_n['e_prob'][bi, :, :, is_obj[bi]][..., 6]
                ep_po_max = max(ep_po_max, float(ep_po.max().item()))
        pro_abl[dom] = dict(
            n_roots_checked=n,
            ee_pos_delta_rms_h1=float(np.sqrt(np.mean(ee_d1))),
            obj_pos_delta_rms_h1=float(np.sqrt(np.mean(obj_d1))),
            proprio_pred_delta_rms_h1=float(np.sqrt(np.mean(pr_d1))),
            ee_pos_delta_rms_h5=float(np.sqrt(np.mean(ee_d5))),
            obj_pos_delta_rms_h5=float(np.sqrt(np.mean(obj_d5))),
            proprio_pred_delta_rms_h5=float(np.sqrt(np.mean(pr_d5))),
            ep_pro_to_obj_max=float(ep_po_max),
        )

    # 5. Trained-weight 8-domain 25-substep conditional SE(2) diagnostic (disclosed as diagnostic, NOT thresholded PASS)
    m_se = copy.deepcopy(m_full).eval()
    for head in (m_se.ee_self_delta, m_se.ee_vel_damp, m_se.kin_impulse_head[-1], m_se.pro_msg_head[-1], m_se.proprio_self_delta, m_se.neural_exo_pro_head):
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
        oa = m_se.forward_batch(b, gate_soft=0.25, exo_weight=1.0)
        ob = m_se.forward_batch(b_rot, gate_soft=0.25, exo_weight=1.0)
        oa_rot = _se2_rotate_entities(oa['pose'], theta, shift, movable_mask=None)
        oi_d = (b['role'][0, :, 0] > 0.5)
        se2_dom[dom] = dict(
            obj_pos_max_err=float((oa_rot[:, :, :, oi_d, 0:3] - ob['pose'][:, :, :, oi_d, 0:3]).abs().max().item()),
            obj_rot6_max_err=float((oa_rot[:, :, :, oi_d, 3:9] - ob['pose'][:, :, :, oi_d, 3:9]).abs().max().item()),
            obj_vel_max_err=float((oa_rot[:, :, :, oi_d, 9:15] - ob['pose'][:, :, :, oi_d, 9:15]).abs().max().item()),
            e_prob_max_err=float((oa['e_prob'][:, :, :, oi_d] - ob['e_prob'][:, :, :, oi_d]).abs().max().item()),
        )
    se2_diag = dict(
        scope='Diagnostic only (16 test roots/domain, zero actions, selected M_kin heads zeroed, 25 substeps)',
        theta_rad=theta,
        shift_xy=list(shift),
        max_obj_pos_err_all8=max(v['obj_pos_max_err'] for v in se2_dom.values()),
        max_obj_rot6_err_all8=max(v['obj_rot6_max_err'] for v in se2_dom.values()),
        max_obj_vel_err_all8=max(v['obj_vel_max_err'] for v in se2_dom.values()),
        max_e_prob_err_all8=max(v['e_prob_max_err'] for v in se2_dom.values()),
        per_domain=se2_dom,
    )

    weight_audit = {}
    for v, ck in cks.items():
        sd = _strip_compile_prefix(ck['state_dict'])
        n_nf = sum(int((~torch.isfinite(t)).sum().item()) for t in sd.values() if t.is_floating_point())
        weight_audit[v] = dict(
            n_params=int(ck['n_params']),
            n_keys=int(len(sd)),
            n_nonfinite=int(n_nf),
            best_step=int(ck['best_step']),
            best_source=str(ck.get('best_source', 'unknown')),
            batch_sha256_prefix=str(ck['batch_sha256'])[:16],
        )

    audit = dict(
        exo_single_factor_audit=exo_audit,
        directed_causal_zeroing_hook=zero_hook,
        directed_proprio_slot6_ablation=pro_abl,
        undirected_contact_proxy_fixed_summary=graph_summary_fixed,
        undirected_contact_proxy_fixed_per_domain_H1=graph_per_dom_h1,
        undirected_contact_proxy_fixed_per_domain_H5=graph_per_dom_h5,
        trained_se2_contact_diagnostic=se2_diag,
        weight_audit=weight_audit,
    )
    dump_strict_json(RES_S62 / 'trained_weight_audit_s62.json', audit)
    print(
        f'[AUDIT-S62] 2048/2048 zero_shortcut={zero_hook["zero_shortcut_verified"]} | '
        f'fixed_gt_sim_auroc_H1={graph_summary_fixed["H1"]["gt_sim_edge_auroc"]:.4f} '
        f'(PushT {pusht_old_h1["gt_sim_edge_auroc"]:.4f}->{pusht_new_h1["gt_sim_edge_auroc"]:.4f}) | '
        f'fixed_AP_H1={graph_summary_fixed["H1"]["gt_sim_edge_ap"]:.4f} | '
        f'SE2_diag_pos={se2_diag["max_obj_pos_err_all8"]:.2e}',
        flush=True,
    )
    return audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train', 'eval_all', 'audit'])
    ap.add_argument('--variant', default='whatif_v86_full')
    ap.add_argument('--steps', type=int, default=2400)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--grad-accum', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1.5e-3)
    ap.add_argument('--wd-kin', type=float, default=2e-3)
    ap.add_argument('--wd-con', type=float, default=8e-3)
    ap.add_argument('--huber-beta', type=float, default=2.5)
    ap.add_argument('--ema-decay', type=float, default=0.992)
    ap.add_argument('--seed', type=int, default=6201)
    ap.add_argument('--eval-every', type=int, default=250)
    ap.add_argument('--device', default='cuda:3')
    ap.add_argument('--out-name', default=None)
    ap.add_argument('--no-compile', action='store_true')
    args = ap.parse_args()

    if args.cmd == 'train':
        train_variant_s62(
            args.variant, steps=args.steps, bs_per_dom=args.bs, grad_accum=args.grad_accum,
            lr=args.lr, wd_kin=args.wd_kin, wd_con=args.wd_con, huber_beta=args.huber_beta,
            ema_decay=args.ema_decay, seed=args.seed, eval_every=args.eval_every,
            device=args.device, out_name=args.out_name, use_compile=(not args.no_compile),
        )
    elif args.cmd == 'eval_all':
        evaluate_all_s62(device=args.device)
    elif args.cmd == 'audit':
        run_trained_weight_audit_s62(device=args.device)


if __name__ == '__main__':
    main()
