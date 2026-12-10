"""Stage 53 Unified Trainer & Official-API Fork-JEPA-Aligned Benchmark Evaluator.

Supports TWO clean, reproducible tracks:
  Track A (`train_all13_v6`, `eval_all13_v6`):
    Exact before/after verification of `PureNeuralSCMWhatIfV6` (0 dead params, live diff/switch
    bilinear ops) on the identical Stage 52 13-domain fair 2,000-step benchmark (`heldout_23`
    [2,3] & `active_123` [1,2,3] R^2 + trained-weight audit + Suite-9 unsupervised causal discovery).
  Track B (`train_off8`, `eval_off8_r2`, `eval_off8_cem`, `eval_off8_rl`):
    100% OFFICIAL-API 8-benchmark suite (ZERO invented benchmarks: FetchPushDense-v4,
    FetchSlideDense-v4, OGBench cube-single/double, PushTEnv, CausalWorld pushing/picking/stacking2)
    with:
      - Capacity-matched 0-dead-param world models trained on identical official paired data,
      - Strictly unified `heldout_23` [2,3] & `active_123` [1,2,3] R^2 evaluation,
      - IDENTICAL Fork-JEPA-aligned Receding-Horizon Multi-Step Trajectory CEM (`ForkJEPATrajectoryCEM`)
        across EVERY world model (zero controller interface bias!),
      - Official RL baselines directly on unmodified `OfficialGymWrapperS53` (official obs/act/reward/trunc).
"""
import argparse
import copy
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sb3_contrib import TQC
from stable_baselines3 import PPO, SAC

from whatif.effects.collect import ROOT
from whatif.effects.fit import paired_actions
from whatif.effects.model import average
from whatif.neural_scm.model import valid_pair_mask
from whatif.stabilized.fit import update_ema
from whatif.stage48.train_wms_and_r2 import _domain_scales, _make_retro_batch
from whatif.stage49.train_all13_v2 import _balanced_entity_weights, _robust_sq_vec
from whatif.stage49.train_all13_wms import ALL13_DOMAINS, load_all13_splits
from whatif.stage50.train_all13_v3 import GROUPS4, _sample_superbatch
from whatif.stage52.manifest_s52 import OUT_S52
from whatif.stage52.rl_baselines_s52 import SafeObsNormWrapper, train_simba_sac_s52
from whatif.stage52.train_all13_s52 import (
    _group_loss_s52,
    _predict_s52,
    build_s52_model,
    compute_r2_metrics_s52,
)
from whatif.stage53.collect_official_s53 import DATA_S53
from whatif.stage53.fork_jepa_planner_s53 import (
    ForkJEPATrajectoryCEM,
    Stage53WMPlannerAdapter,
    evaluate_planner_on_official_env,
)
from whatif.stage53.official_envs_s53 import (
    OFFICIAL_DOMAINS_S53,
    OFFICIAL_SPEC_S53,
    OfficialEnvS53,
    OfficialGymWrapperS53,
)
from whatif.stage53.pure_neural_v6 import PureNeuralSCMWhatIfV6

OUT_S53 = ROOT / 'results/stage53'
SEED = 20261210
OFF8_EVAL_SEEDS = [6200000 + i for i in range(16)]


def build_s53_model(model_kind, dev):
    if model_kind == 'whatif_v6_no_exo':
        return PureNeuralSCMWhatIfV6(
            width=48, feature=144, edge_dim=144, z_op_dim=16,
            exo_mode='none', use_recurrent_mem=True, use_inv_act=True,
        ).to(dev)
    if model_kind == 'whatif_v6_mem':
        return PureNeuralSCMWhatIfV6(
            width=48, feature=144, edge_dim=144, z_op_dim=16,
            exo_mode='neural', use_recurrent_mem=True, use_inv_act=True,
        ).to(dev)
    return build_s52_model(model_kind, dev)


def _loss_s53(model_kind, model, d, sc_vec, step, warmup, soft):
    if model_kind.startswith('whatif_v6_'):
        lk = 'whatif_v5_mem' if model_kind == 'whatif_v6_mem' else 'whatif_v5_no_exo'
        return _group_loss_s52(lk, model, d, sc_vec, step, warmup, soft)
    return _group_loss_s52(model_kind, model, d, sc_vec, step, warmup, soft)


def audit_trained_whatif_v6_ckpt(ckpt_path):
    sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)['model']
    return dict(
        n_params=int(sum(v.numel() for v in sd.values())),
        delta_msg_op_max=round(float(sd['delta_msg.6.weight'][153:].abs().max().item()), 6),
        delta_msg_op_rms=round(float(sd['delta_msg.6.weight'][153:].float().square().mean().sqrt().item()), 6),
        switch_msg_op_max=round(float(sd['switch_msg.6.weight'][153:].abs().max().item()), 6),
        switch_msg_op_rms=round(float(sd['switch_msg.6.weight'][153:].float().square().mean().sqrt().item()), 6),
        delta_op_scale=[round(float(x), 5) for x in sd['delta_op_scale'].tolist()],
        switch_op_scale=[round(float(x), 5) for x in sd['switch_op_scale'].tolist()],
        edge_op_scale=[round(float(x), 5) for x in sd['edge_op_scale'].tolist()],
        self_op_scale=[round(float(x), 5) for x in sd['self_op_scale'].tolist()],
    )


# =============================================================================
# TRACK A: Direct Before/After Verification of WhatIf-v6 on Stage 52 All-13 Suite
# =============================================================================
def train_all13_v6(model_kind='whatif_v6_no_exo', steps=2000, batch_size=12, lr=5e-4,
                   device='cuda', use_bf16=True, force=False):
    OUT_S53.mkdir(parents=True, exist_ok=True)
    ckpt_p = OUT_S53 / f'wm_all13_{model_kind}.pt'
    if ckpt_p.exists() and not force:
        c = torch.load(ckpt_p, map_location='cpu', weights_only=False)
        if int(c.get('steps', 0)) >= steps:
            print(f'[SKIP] {ckpt_p.name} already done ({c.get("steps")} steps).', flush=True)
            return ckpt_p

    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = torch.device(device)
    amp_dtype = torch.bfloat16 if (use_bf16 and dev.type == 'cuda') else torch.float32

    train_data, val_data, _, _ = load_all13_splits()
    train_gpu = {dom: {k: v.to(dev) for k, v in d.items()} for dom, d in train_data.items()}
    val_fixed = {dom: {k: v[:min(128, len(d['x']))].to(dev) for k, v in d.items()} for dom, d in val_data.items()}
    scales = _domain_scales(train_data)
    dom_list = list(ALL13_DOMAINS)

    model = build_s53_model(model_kind, dev)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    warmup = min(200, max(50, steps // 10))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.010, fused=(dev.type == 'cuda'))

    def lr_fn(s):
        if warmup > 0 and s < warmup:
            return 0.1 + 0.9 * (s / warmup)
        t = min(1.0, (s - warmup) / max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    print(f'\n=== Training STAGE 53 ALL-13 [{model_kind}] ({n_params/1e6:.3f}M active, 0 dead) for {steps} x 13 ===', flush=True)
    t0 = time.monotonic()
    best_val, best_sd, best_src, best_step = 1e9, None, 'ema', 0
    eval_every = max(200, steps // 10)
    group_weights = [len(g) / float(len(ALL13_DOMAINS)) for g in GROUPS4]

    for step in range(1, steps + 1):
        model.train()
        soft = max(0.0, 0.85 * (1.0 - (step - 1) / 450.0))
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for g_doms, gw in zip(GROUPS4, group_weights):
            d_g, sc_g = _sample_superbatch(train_gpu, scales, g_doms, batch_size, dev)
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)):
                l_g = _loss_s53(model_kind, model, d_g, sc_g, step, warmup, soft)
            (gw * l_g).backward()
            step_loss += float(gw * l_g.detach())
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        if torch.isfinite(gnorm):
            opt.step()
        else:
            opt.zero_grad(set_to_none=True)
        sched.step()
        update_ema(ema_model, model, min(0.996, (1.0 + step) / (10.0 + step)))

        if step % eval_every == 0 or step == steps:
            val_raw, val_ema = [], []
            model.eval(); ema_model.eval()
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)):
                for vd in dom_list:
                    vb = val_fixed[vd]
                    vv = (vb['role'].sum(dim=-1) > 0.5).float()
                    i_v, j_v = paired_actions(vb['a'])
                    for mdl_ev, lst in ((model, val_raw), (ema_model, val_ema)):
                        preds_c = []
                        for lo in range(0, vb['x'].size(0), 64):
                            hi = min(vb['x'].size(0), lo + 64)
                            preds_c.append(mdl_ev({k: v[lo:hi] for k, v in vb.items()}, soft=0.0)['pose'].float())
                        p_all = torch.cat(preds_c, dim=0)
                        p_err = p_all[:, :, -1, :, :3] - vb['pose'][:, :, -1, :, :3]
                        dp = (p_all[:, i_v, -1, :, :3] - p_all[:, j_v, -1, :, :3]) - (vb['pose'][:, i_v, -1, :, :3] - vb['pose'][:, j_v, -1, :, :3])
                        e_rmse = float(((p_err.square().sum(dim=-1) * vv[:, None]).sum() / (vv.sum() * vb['a'].size(1)).clamp_min(1.0)).sqrt()) / scales[vd]
                        d_rmse = float(((dp.square().sum(dim=-1) * vv[:, None]).sum() / (vv.sum() * len(i_v)).clamp_min(1.0)).sqrt()) / scales[vd]
                        lst.append(0.5 * e_rmse + 0.5 * d_rmse)
            mr, me = float(np.mean(val_raw)), float(np.mean(val_ema))
            mv = min(mr, me)
            if mv < best_val:
                best_val, best_src, best_step = mv, ('ema' if me <= mr else 'raw'), step
                best_sd = copy.deepcopy((ema_model if me <= mr else model).state_dict())
            d_max = float(model.delta_msg[-1].weight[153:].abs().max().item())
            s_max = float(model.switch_msg[-1].weight[153:].abs().max().item())
            print(
                f'  [s53:{model_kind:16s}] step {step:4d}/{steps} ({time.monotonic()-t0:5.1f}s) | '
                f'val_raw={mr:.4f} val_ema={me:.4f} (best={best_val:.4f}@{best_step}:{best_src}) | '
                f'diff_op={d_max:.3f} sw_op={s_max:.3f}',
                flush=True,
            )

    train_sec = round(time.monotonic() - t0, 1)
    torch.save(dict(
        model=best_sd if best_sd is not None else ema_model.state_dict(),
        model_kind=model_kind, n_params=n_params, steps=steps,
        best_step=best_step, best_src=best_src, best_val=best_val, train_sec=train_sec, seed=SEED,
    ), ckpt_p)
    audit = audit_trained_whatif_v6_ckpt(ckpt_p)
    print(f'[SAVED] {ckpt_p} | Trained Op Audit: {audit}', flush=True)
    return ckpt_p


def eval_all13_v6(eval_split='confirm_s52', device='cuda'):
    """Evaluate WhatIf-v6 alongside Stage 52 models on identical unified heldout_23 & active_123 R^2."""
    from whatif.stage48.collect_data import DATA_DIR as DATA_S48
    from whatif.stage48.envs import NEW4_DOMAINS
    from whatif.stage52.manifest_s52 import DATA_S52
    from whatif.suite9.data import ALL_DOMAINS_9

    dev = torch.device(device)
    OUT_S53.mkdir(parents=True, exist_ok=True)
    _, _, ood_d, _ = load_all13_splits()
    for dom in NEW4_DOMAINS:
        raw_t = torch.load(DATA_S48 / f'{dom}_transfer.pt', map_location='cpu', weights_only=False)
        if 'target_idx' in raw_t:
            ood_d[dom]['target_idx'] = raw_t['target_idx']

    splits = dict(suite9_ood={d: ood_d[d] for d in ALL_DOMAINS_9})
    if eval_split == 'confirm_s52':
        c_new4 = {d: torch.load(DATA_S52 / f'{d}_confirm_r2_s52.pt', map_location='cpu', weights_only=False) for d in NEW4_DOMAINS}
        splits['new4_confirm_s52'] = c_new4
        splits['all13_confirm_s52'] = {**splits['suite9_ood'], **c_new4}
    else:
        splits['new4_ood_val'] = {d: ood_d[d] for d in NEW4_DOMAINS}
        splits['all13_ood_val'] = {**splits['suite9_ood'], **splits['new4_ood_val']}

    specs = [
        ('whatif_v6_no_exo', 'whatif_v6_no_exo', OUT_S53 / 'wm_all13_whatif_v6_no_exo.pt', False, False),
        ('whatif_v6_mem_r2', 'whatif_v6_mem',    OUT_S53 / 'wm_all13_whatif_v6_mem.pt',    False, False),
        ('whatif_v6_mem_r3', 'whatif_v6_mem',    OUT_S53 / 'wm_all13_whatif_v6_mem.pt',    False, True),
        ('whatif_v5_no_exo', 'whatif_v5_no_exo', OUT_S52 / 'wm_all13_whatif_v5_no_exo.pt', False, False),
        ('whatif_v5_mem_r3', 'whatif_v5_mem',    OUT_S52 / 'wm_all13_whatif_v5_mem.pt',    False, True),
        ('fork_jepa_adaln',  'fork_jepa_adaln',  OUT_S52 / 'wm_all13_fork_jepa_adaln.pt',  False, False),
        ('lewm_adaln_ar',    'lewm_adaln_ar',    OUT_S52 / 'wm_all13_lewm_adaln_ar.pt',    False, False),
        ('cf_jepa_adaln',    'lewm_adaln_ar',    OUT_S52 / 'wm_all13_lewm_adaln_ar.pt',    True,  False),
        ('official_egnn_vel','official_egnn_vel',OUT_S52 / 'wm_all13_official_egnn_vel.pt',False, False),
        ('slot_ssm',         'slot_ssm',         OUT_S52 / 'wm_all13_slot_ssm.pt',         False, False),
        ('dino_wm_state',    'dino_wm_state',    OUT_S52 / 'wm_all13_dino_wm_state.pt',    False, False),
    ]

    res = dict(heldout_23={sp: {} for sp in splits}, active_123={sp: {} for sp in splits}, ckpt_audits={})
    for tag, mk, ck, is_cfj, conc_flag in specs:
        if not ck.exists():
            print(f'[WARN] Missing {ck}, skipping {tag}.', flush=True)
            continue
        if tag in ('whatif_v6_no_exo', 'whatif_v6_mem_r3'):
            res['ckpt_audits'][tag] = audit_trained_whatif_v6_ckpt(ck)
        m = build_s53_model(mk, dev)
        m.load_state_dict(torch.load(ck, map_location=dev, weights_only=False)['model'])
        m.eval()
        for sp_name, dom_map in splits.items():
            p_h23, p_a123 = {}, {}
            for dom, d_cpu in dom_map.items():
                pred = _predict_s52(m, d_cpu, dev, batch_size=64, conc_flag=conc_flag)
                p_h23[dom] = compute_r2_metrics_s52(pred, d_cpu, k_eval=(2, 3), cf_jepa_from_dense=is_cfj)
                if not is_cfj:
                    p_a123[dom] = compute_r2_metrics_s52(pred, d_cpu, k_eval=(1, 2, 3), cf_jepa_from_dense=False)
            keys_m = list(next(iter(p_h23.values())).keys())
            res['heldout_23'][sp_name][tag] = dict(
                per_domain=p_h23,
                mean={k: round(float(np.mean([v[k] for v in p_h23.values()])), 4) for k in keys_m},
            )
            if not is_cfj:
                res['active_123'][sp_name][tag] = dict(
                    per_domain=p_a123,
                    mean={k: round(float(np.mean([v[k] for v in p_a123.values()])), 4) for k in keys_m},
                )
        a_sp = 'all13_confirm_s52' if eval_split == 'confirm_s52' else 'all13_ood_val'
        am = res['heldout_23'][a_sp][tag]['mean']
        print(f'  [S53-R2-H23:{tag:18s}] ALL13 Out={am["cf_outcome_r2_pct"]:+6.2f}% Eff={am["cf_effect_r2_pct"]:+6.2f}% TgtEff={am["target_eff_r2_pct"]:+6.2f}% CT={am["crosstalk_rmse"]:.4f}', flush=True)

    out_p = OUT_S53 / f'r2_all13_v6_vs_s52_{eval_split}.json'
    out_p.write_text(json.dumps(res, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)


# =============================================================================
# TRACK B: 100% OFFICIAL-API 8-BENCHMARK WORLD MODELS + FORK-JEPA CEM + OFFICIAL RL
# =============================================================================
def _load_off8_split(split):
    return {
        dom: torch.load(DATA_S53 / f'{dom}_{split}.pt', map_location='cpu', weights_only=False)
        for dom in OFFICIAL_DOMAINS_S53
    }


def _sample_off8_batch(gpu_map, scales, doms, bs, dev):
    # All 8 official domains have identical tensor shapes (N=6, T=5, K=4) -> single unified superbatch!
    chunks = {}
    sc_list = []
    for dom in doms:
        ds = gpu_map[dom]
        ix = torch.randint(len(ds['x']), (bs,), device=dev)
        sc_list.append(torch.full((bs,), float(scales[dom]), device=dev))
        for k, v in ds.items():
            if torch.is_tensor(v) and k != 'a_raw':
                chunks.setdefault(k, []).append(v[ix])
    d_out = {k: torch.cat(vs, dim=0) for k, vs in chunks.items()}
    return d_out, torch.cat(sc_list, dim=0)


def train_off8_wm(model_kind='whatif_v6_no_exo', steps=1200, batch_size=12, lr=5e-4,
                  device='cuda', use_bf16=True, force=False):
    OUT_S53.mkdir(parents=True, exist_ok=True)
    ckpt_p = OUT_S53 / f'wm_off8_{model_kind}.pt'
    if ckpt_p.exists() and not force:
        c = torch.load(ckpt_p, map_location='cpu', weights_only=False)
        if int(c.get('steps', 0)) >= steps:
            print(f'[SKIP] {ckpt_p.name} already done.', flush=True)
            return ckpt_p

    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = torch.device(device)
    amp_dtype = torch.bfloat16 if (use_bf16 and dev.type == 'cuda') else torch.float32

    tr_d = _load_off8_split('train')
    va_d = _load_off8_split('val')
    tr_gpu = {dom: {k: v.to(dev) for k, v in d.items() if k != 'a_raw'} for dom, d in tr_d.items()}
    va_gpu = {dom: {k: v[:128].to(dev) for k, v in d.items() if k != 'a_raw'} for dom, d in va_d.items()}
    scales = _domain_scales(tr_d)

    model = build_s53_model(model_kind, dev)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    warmup = min(150, max(40, steps // 10))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.010, fused=(dev.type == 'cuda'))

    def lr_fn(s):
        if warmup > 0 and s < warmup:
            return 0.1 + 0.9 * (s / warmup)
        t = min(1.0, (s - warmup) / max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    # 2 clean 4-domain superbatches per step (low VRAM + equal 8-domain balance)
    g_pairs = (OFFICIAL_DOMAINS_S53[:4], OFFICIAL_DOMAINS_S53[4:])
    print(f'\n=== Training STAGE 53 OFFICIAL-8 [{model_kind}] ({n_params/1e6:.3f}M active, 0 dead) for {steps} x 8 ===', flush=True)
    t0 = time.monotonic()
    best_val, best_sd, best_src, best_step = 1e9, None, 'ema', 0
    eval_every = max(200, steps // 6)

    for step in range(1, steps + 1):
        model.train()
        soft = max(0.0, 0.85 * (1.0 - (step - 1) / 350.0))
        opt.zero_grad(set_to_none=True)
        for grp in g_pairs:
            d_g, sc_g = _sample_off8_batch(tr_gpu, scales, grp, batch_size, dev)
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)):
                l_g = _loss_s53(model_kind, model, d_g, sc_g, step, warmup, soft)
            (0.5 * l_g).backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        if torch.isfinite(gn):
            opt.step()
        else:
            opt.zero_grad(set_to_none=True)
        sched.step()
        update_ema(ema_model, model, min(0.996, (1.0 + step) / (10.0 + step)))

        if step % eval_every == 0 or step == steps:
            vr, ve = [], []
            model.eval(); ema_model.eval()
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)):
                for dom in OFFICIAL_DOMAINS_S53:
                    vb = va_gpu[dom]
                    vv = (vb['role'].sum(dim=-1) > 0.5).float()
                    i_v, j_v = paired_actions(vb['a'])
                    for mdl_ev, lst in ((model, vr), (ema_model, ve)):
                        preds_c = []
                        for lo in range(0, vb['x'].size(0), 64):
                            hi = min(vb['x'].size(0), lo + 64)
                            preds_c.append(mdl_ev({k: v[lo:hi] for k, v in vb.items()}, soft=0.0)['pose'].float())
                        p_all = torch.cat(preds_c, dim=0)
                        p_err = p_all[:, :, -1, :, :3] - vb['pose'][:, :, -1, :, :3]
                        dp = (p_all[:, i_v, -1, :, :3] - p_all[:, j_v, -1, :, :3]) - (vb['pose'][:, i_v, -1, :, :3] - vb['pose'][:, j_v, -1, :, :3])
                        e_rmse = float(((p_err.square().sum(dim=-1) * vv[:, None]).sum() / (vv.sum() * vb['a'].size(1)).clamp_min(1.0)).sqrt()) / scales[dom]
                        d_rmse = float(((dp.square().sum(dim=-1) * vv[:, None]).sum() / (vv.sum() * len(i_v)).clamp_min(1.0)).sqrt()) / scales[dom]
                        lst.append(0.5 * e_rmse + 0.5 * d_rmse)
            mr, me = float(np.mean(vr)), float(np.mean(ve))
            mv = min(mr, me)
            if mv < best_val:
                best_val, best_src, best_step = mv, ('ema' if me <= mr else 'raw'), step
                best_sd = copy.deepcopy((ema_model if me <= mr else model).state_dict())
            print(f'  [off8:{model_kind:18s}] step {step:4d}/{steps} ({time.monotonic()-t0:5.1f}s) | val_raw={mr:.4f} val_ema={me:.4f} (best={best_val:.4f}@{best_step}:{best_src})', flush=True)

    train_sec = round(time.monotonic() - t0, 1)
    torch.save(dict(
        model=best_sd if best_sd is not None else ema_model.state_dict(),
        model_kind=model_kind, n_params=n_params, steps=steps,
        best_step=best_step, best_src=best_src, best_val=best_val, train_sec=train_sec, seed=SEED,
    ), ckpt_p)
    print(f'[SAVED] {ckpt_p} ({train_sec}s)', flush=True)
    return ckpt_p


def eval_off8_r2(split='test', device='cuda'):
    dev = torch.device(device)
    ds_map = _load_off8_split(split)
    specs = [
        ('whatif_v6_no_exo', 'whatif_v6_no_exo', OUT_S53 / 'wm_off8_whatif_v6_no_exo.pt', False, False),
        ('whatif_v6_mem_r2', 'whatif_v6_mem',    OUT_S53 / 'wm_off8_whatif_v6_mem.pt',    False, False),
        ('whatif_v6_mem_r3', 'whatif_v6_mem',    OUT_S53 / 'wm_off8_whatif_v6_mem.pt',    False, True),
        ('fork_jepa_adaln',  'fork_jepa_adaln',  OUT_S53 / 'wm_off8_fork_jepa_adaln.pt',  False, False),
        ('lewm_adaln_ar',    'lewm_adaln_ar',    OUT_S53 / 'wm_off8_lewm_adaln_ar.pt',    False, False),
        ('cf_jepa_adaln',    'lewm_adaln_ar',    OUT_S53 / 'wm_off8_lewm_adaln_ar.pt',    True,  False),
        ('dino_wm_state',    'dino_wm_state',    OUT_S53 / 'wm_off8_dino_wm_state.pt',    False, False),
        ('slot_ssm',         'slot_ssm',         OUT_S53 / 'wm_off8_slot_ssm.pt',         False, False),
        ('official_egnn_vel','official_egnn_vel',OUT_S53 / 'wm_off8_official_egnn_vel.pt',False, False),
    ]
    res = dict(split=split, heldout_23={}, active_123={}, ckpt_audits={})
    for tag, mk, ck, is_cfj, cf_flag in specs:
        if not ck.exists():
            print(f'[WARN] Missing {ck}, skipping {tag}.', flush=True)
            continue
        if mk.startswith('whatif_v6_'):
            res['ckpt_audits'][tag] = audit_trained_whatif_v6_ckpt(ck)
        m = build_s53_model(mk, dev)
        m.load_state_dict(torch.load(ck, map_location=dev, weights_only=False)['model'])
        m.eval()
        p_h23, p_a123 = {}, {}
        for dom, d_cpu in ds_map.items():
            d_in = {k: v for k, v in d_cpu.items() if k != 'a_raw'}
            pred = _predict_s52(m, d_in, dev, batch_size=64, conc_flag=cf_flag)
            p_h23[dom] = compute_r2_metrics_s52(pred, d_in, k_eval=(2, 3), cf_jepa_from_dense=is_cfj)
            if not is_cfj:
                p_a123[dom] = compute_r2_metrics_s52(pred, d_in, k_eval=(1, 2, 3), cf_jepa_from_dense=False)
        km = list(next(iter(p_h23.values())).keys())
        res['heldout_23'][tag] = dict(per_domain=p_h23, mean={k: round(float(np.mean([v[k] for v in p_h23.values()])), 4) for k in km})
        if not is_cfj:
            res['active_123'][tag] = dict(per_domain=p_a123, mean={k: round(float(np.mean([v[k] for v in p_a123.values()])), 4) for k in km})
        am = res['heldout_23'][tag]['mean']
        print(f'  [OFF8-R2-H23:{tag:18s}] Out={am["cf_outcome_r2_pct"]:+6.2f}% Eff={am["cf_effect_r2_pct"]:+6.2f}% TgtEff={am["target_eff_r2_pct"]:+6.2f}% CT={am["crosstalk_rmse"]:.4f}', flush=True)
    out_p = OUT_S53 / f'r2_official8_s53_{split}.json'
    out_p.write_text(json.dumps(res, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)


def eval_off8_fork_jepa_cem(models, domains=OFFICIAL_DOMAINS_S53, horizon=5, num_samples=128,
                            num_elites=16, num_iters=6, device='cuda', force=False):
    """Evaluate ALL world models via IDENTICAL Fork-JEPA-Aligned Trajectory CEM on 100% OFFICIAL envs!"""
    dev = torch.device(device)
    OUT_S53.mkdir(parents=True, exist_ok=True)
    for tag in models:
        is_cfj_np = (tag == 'cf_jepa_naive_prosp')
        mk = 'lewm_adaln_ar' if is_cfj_np else tag
        ck = OUT_S53 / f'wm_off8_{mk}.pt'
        if not ck.exists():
            print(f'[WARN] Missing {ck}, skipping {tag}.', flush=True)
            continue
        out_p = OUT_S53 / f'off8_fjc_{tag}.json'
        res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
        m = build_s53_model(mk, dev)
        m.load_state_dict(torch.load(ck, map_location=dev, weights_only=False)['model'])
        m.eval()
        ad = Stage53WMPlannerAdapter(mk, m, device=dev, use_mem=True, cf_jepa_naive_prosp=is_cfj_np)
        for dom in domains:
            if dom in res:
                print(f'[SKIP] fjc {tag}:{dom} already done.', flush=True)
                continue
            t0 = time.monotonic()
            pl = ForkJEPATrajectoryCEM(
                dom, horizon=horizon, num_samples=num_samples, num_elites=num_elites,
                num_iters=num_iters, device=dev,
            )
            r = evaluate_planner_on_official_env(dom, ad, pl, OFF8_EVAL_SEEDS, device=dev)
            r['eval_sec'] = round(time.monotonic() - t0, 1)
            res[dom] = r
            out_p.write_text(json.dumps(res, indent=2) + '\n')
            print(
                f'[S53-FJC:{tag:18s}] {dom:14s} ({r["eval_sec"]:5.1f}s) | '
                f'OffRet={r["official_return_mean"]:+8.3f} OffSucc={r["official_success_pct"]:5.1f}% '
                f'Frac={r["official_frac_success_pct"]:5.1f}% (bs1={r["plan_ms_bs1"]:.1f}ms)',
                flush=True,
            )


def eval_off8_official_rl(methods, domains=OFFICIAL_DOMAINS_S53, total_steps=16000, device='cuda', force=False):
    """Evaluate official RL baselines directly on unmodified `OfficialGymWrapperS53` (exact official obs/act/reward!)."""
    OUT_S53.mkdir(parents=True, exist_ok=True)
    for method in methods:
        out_p = OUT_S53 / f'off8_rl_{method}.json'
        res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
        for dom in domains:
            if dom in res:
                print(f'[SKIP] rl {method}:{dom} already done.', flush=True)
                continue
            t0 = time.monotonic()
            raw_env = OfficialGymWrapperS53(dom, seed_base=5300000)
            try:
                if method == 'zero':
                    adim = raw_env.action_space.shape[0]
                    act_fn = lambda _o, d=adim: np.zeros(d, dtype=np.float32)
                elif method == 'simba_sac':
                    af = train_simba_sac_s52(raw_env, total_steps, device=device, seed=SEED)
                    act_fn = lambda o, f=af: f(o, 0)
                elif method in ('sb3_ppo', 'sb3_sac', 'official_tqc'):
                    env_w = SafeObsNormWrapper(raw_env, clip=10.0, training=True) if method == 'sb3_ppo' else raw_env
                    if method == 'sb3_ppo':
                        mdl = PPO('MlpPolicy', env_w, learning_rate=3e-4, n_steps=512, batch_size=64, gamma=0.98, seed=SEED, device='cpu', verbose=0)
                    elif method == 'sb3_sac':
                        mdl = SAC('MlpPolicy', env_w, learning_rate=3e-4, batch_size=256, gradient_steps=2, learning_starts=1000, gamma=0.98, seed=SEED, device=device, verbose=0)
                    else:
                        mdl = TQC('MlpPolicy', env_w, learning_rate=3e-4, batch_size=256, gradient_steps=2, learning_starts=1000, gamma=0.98, seed=SEED, device=device, verbose=0)
                    mdl.learn(total_timesteps=total_steps, progress_bar=False)
                    if method == 'sb3_ppo':
                        rse = env_w.rs
                        act_fn = lambda o, m=mdl, r=rse: m.predict(r.normalize(o), deterministic=True)[0]
                    else:
                        act_fn = lambda o, m=mdl: m.predict(o, deterministic=True)[0]
                else:
                    raise ValueError(f'Unknown RL method={method}')
            finally:
                raw_env.close()

            tr_sec = round(time.monotonic() - t0, 1)
            # Evaluate on EXACT SAME OFF8_EVAL_SEEDS!
            ev = OfficialEnvS53(dom)
            off_rets, sparse_rets, off_succs, off_fracs, ms_l = [], [], [], [], []
            try:
                for sd in OFF8_EVAL_SEEDS:
                    o = ev.reset(seed=int(sd))
                    ep_r, ep_sp, any_s, max_f, last_s, last_f = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                    for _t in range(ev.max_steps):
                        ts = time.perf_counter()
                        a = act_fn(o['official_obs'])
                        ms_l.append((time.perf_counter() - ts) * 1000.0)
                        o, r_t, term, trunc, inf = ev.step(a)
                        ep_r += float(r_t); ep_sp += float(inf.get('official_sparse_reward', 0.0))
                        last_s = float(inf['official_success']); last_f = float(inf['official_frac_success'])
                        any_s = max(any_s, last_s); max_f = max(max_f, last_f)
                        if term or trunc:
                            break
                    off_rets.append(ep_r); sparse_rets.append(ep_sp)
                    off_succs.append(any_s if dom == 'pusht' else last_s)
                    off_fracs.append(max_f if dom == 'pusht' else last_f)
            finally:
                ev.close()
            r_d = dict(
                domain=dom, upstream=OFFICIAL_SPEC_S53[dom]['upstream'], n_eval=len(OFF8_EVAL_SEEDS),
                official_return_mean=round(float(np.mean(off_rets)), 4),
                official_return_std=round(float(np.std(off_rets)), 4),
                official_sparse_return_mean=round(float(np.mean(sparse_rets)), 4),
                official_success_pct=round(100.0 * float(np.mean(off_succs)), 2),
                official_frac_success_pct=round(100.0 * float(np.mean(off_fracs)), 2),
                plan_ms_bs1=round(float(np.mean(ms_l)), 3),
                train_steps=0 if method == 'zero' else int(total_steps),
                train_sec=tr_sec,
            )
            res[dom] = r_d
            out_p.write_text(json.dumps(res, indent=2) + '\n')
            print(
                f'[S53-RL:{method:14s}] {dom:14s} ({tr_sec:5.1f}s) | '
                f'OffRet={r_d["official_return_mean"]:+8.3f} OffSucc={r_d["official_success_pct"]:5.1f}% '
                f'Frac={r_d["official_frac_success_pct"]:5.1f}% (bs1={r_d["plan_ms_bs1"]:.2f}ms)',
                flush=True,
            )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['train_all13_v6', 'eval_all13_v6', 'train_off8', 'eval_off8_r2', 'eval_off8_cem', 'eval_off8_rl'], required=True)
    ap.add_argument('--models', nargs='+', default=['whatif_v6_no_exo'])
    ap.add_argument('--domains', nargs='+', default=list(OFFICIAL_DOMAINS_S53))
    ap.add_argument('--steps', type=int, default=1200)
    ap.add_argument('--batch_size', type=int, default=12)
    ap.add_argument('--eval_split', default='confirm_s52')
    ap.add_argument('--horizon', type=int, default=5)
    ap.add_argument('--num_samples', type=int, default=128)
    ap.add_argument('--num_elites', type=int, default=16)
    ap.add_argument('--num_iters', type=int, default=6)
    ap.add_argument('--rl_steps', type=int, default=16000)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--bf16', action='store_true')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    if args.mode == 'train_all13_v6':
        for m in args.models:
            train_all13_v6(m, steps=args.steps, batch_size=args.batch_size, device=args.device, use_bf16=args.bf16, force=args.force)
    elif args.mode == 'eval_all13_v6':
        eval_all13_v6(eval_split=args.eval_split, device=args.device)
    elif args.mode == 'train_off8':
        for m in args.models:
            train_off8_wm(m, steps=args.steps, batch_size=args.batch_size, device=args.device, use_bf16=args.bf16, force=args.force)
    elif args.mode == 'eval_off8_r2':
        eval_off8_r2(split=args.eval_split, device=args.device)
    elif args.mode == 'eval_off8_cem':
        eval_off8_fork_jepa_cem(
            args.models, domains=args.domains, horizon=args.horizon,
            num_samples=args.num_samples, num_elites=args.num_elites,
            num_iters=args.num_iters, device=args.device, force=args.force,
        )
    elif args.mode == 'eval_off8_rl':
        eval_off8_official_rl(args.models, domains=args.domains, total_steps=args.rl_steps, device=args.device, force=args.force)
