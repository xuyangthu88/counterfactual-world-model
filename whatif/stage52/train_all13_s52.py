"""Stage 52 Fair Unified 13-Domain World-Model Trainer & Dual-Protocol Counterfactual R^2 Evaluator.

Enforces 100% fair, leak-free experimental symmetry across ALL Stage 52 world models:
  1. IDENTICAL factual input `(x, fact[0..5], fa, role, parts, part_mask, widths)` across EVERY model.
  2. IDENTICAL ~2.85M-2.95M active parameter budget (ZERO dead parameters!).
  3. EQUAL data exposure for observational baselines (`lewm_adaln_ar`, `dino_wm_state`, `slot_ssm`,
     `official_egnn_vel`): every step trains on ALL `K=4` branches of independent single-branch MSE
     (NO paired contrastive diff loss `dp_err` -> preserves observational paradigm while eliminating
     Stage 51's 1/4 sample-exposure disadvantage!).
  4. IDENTICAL `2,000 x 13` training steps (`bs=12/dom`), BF16, cosine LR, EMA, and DETERMINISTIC
     128-scene/dom validation early-stopping slice (logs exact raw vs EMA winner!).
  5. STRICT UNIFIED `R^2` PROTOCOLS (retaining our meaningful target-inclusive `R^2`):
       - `heldout_23`: ALL models (including `cf_jepa_adaln` Eq. 2!) evaluated on the EXACT SAME
         held-out branches `k_eval = [2, 3]` (excluding `k_log = 1` from `cf_state_r2` too!).
       - `active_123`: All prospective models evaluated on `k_eval = [1, 2, 3]` in a separate table!
"""
import argparse
import copy
import json
import time

import numpy as np
import torch

from whatif.effects.fit import paired_actions
from whatif.effects.model import average
from whatif.neural_scm.model import valid_pair_mask
from whatif.stabilized.fit import update_ema
from whatif.stage48.collect_data import DATA_DIR as DATA_S48
from whatif.stage48.envs import NEW4_DOMAINS
from whatif.stage48.train_wms_and_r2 import _domain_scales, _make_retro_batch
from whatif.stage49.train_all13_v2 import _balanced_entity_weights, _robust_sq_vec
from whatif.stage49.train_all13_wms import ALL13_DOMAINS, load_all13_splits
from whatif.stage50.train_all13_v3 import GROUPS4, _sample_superbatch
from whatif.stage51.pure_neural_v4 import PureNeuralSCMWhatIfV4
from whatif.suite9.data import ALL_DOMAINS_9
from .baselines_wm_s52 import (
    DINOWMStateTokenPredictor,
    LeWMAdaLNARPredictorS52,
    OfficialEGNNVelPredictor,
    SlotSSMPredictorS52,
)
from .manifest_s52 import DATA_S52, OUT_S52
from .pure_neural_v5 import PureNeuralSCMWhatIfV5

SEED = 20261210


def build_s52_model(model_kind, dev):
    """Build Stage 52 capacity-matched (~2.85-2.95M active params, 0 dead params) world models."""
    if model_kind == 'whatif_v5_mem':
        m = PureNeuralSCMWhatIfV5(
            width=48, feature=144, edge_dim=144, z_op_dim=16,
            exo_mode='neural', use_recurrent_mem=True,
        )
    elif model_kind == 'whatif_v5_no_exo':
        m = PureNeuralSCMWhatIfV5(
            width=48, feature=144, edge_dim=144, z_op_dim=16,
            exo_mode='none', use_recurrent_mem=True,
        )
    elif model_kind == 'whatif_v4_mem':
        m = PureNeuralSCMWhatIfV4(
            width=48, feature=144, edge_dim=144, z_op_dim=16,
            exo_mode='neural', use_recurrent_mem=True,
        )
    elif model_kind == 'lewm_adaln_ar':
        # Repaired permutation-equivariant LeWM AdaLN-Zero AR Transformer (~2.93M active params)
        m = LeWMAdaLNARPredictorS52(dim=160, depth=6, heads=8, mlp_ratio=4.0, dropout=0.05, with_lookback=False)
    elif model_kind == 'fork_jepa_adaln':
        # Repaired Fork-JEPA multi-branch contrastive + lookback on identical LeWM AdaLN-Zero AR backbone (~2.97M)
        m = LeWMAdaLNARPredictorS52(dim=160, depth=6, heads=8, mlp_ratio=4.0, dropout=0.05, with_lookback=True)
    elif model_kind == 'dino_wm_state':
        # Repaired permutation-equivariant tokenized DINO-WM-State (~2.86M active params)
        m = DINOWMStateTokenPredictor(d_model=224, nhead=8, num_layers=5, dim_ff=768, dropout=0.05)
    elif model_kind == 'slot_ssm':
        # Repaired Slot-SSM with aligned history `widths` (~2.81M active params)
        m = SlotSSMPredictorS52(d_model=216, d_state=64, n_layers=4, nhead=8, dropout=0.05)
    elif model_kind == 'official_egnn_vel':
        # Repaired Official EGNN_vel wrapping unmodified upstream `E_GCL_vel` (~2.88M active params)
        m = OfficialEGNNVelPredictor(hidden_nf=288, n_layers=4, dropout=0.05)
    else:
        raise ValueError(f'Unknown Stage 52 model_kind={model_kind}')
    return m.to(dev)


def _group_loss_s52(model_kind, model, d, sc_vec, step, warmup, soft):
    inv_s2 = 1.0 / (sc_vec * sc_vec)
    beta_pos = (4.5 * sc_vec).clamp_min(2.5)
    valid, nw = _balanced_entity_weights(d)

    def _w4(t):
        return t[:, None, None, None, None]

    def _w3(t):
        return t[:, None, None, None]

    # 1. Observational baselines: EQUAL K=4 branch sample exposure, ZERO paired contrastive diff loss!
    if model_kind in ('lewm_adaln_ar', 'dino_wm_state', 'slot_ssm', 'official_egnn_vel'):
        o = model(d, soft=0.0)
        err = o['pose'] - d['pose']
        l_pos = average(_w4(inv_s2) * _robust_sq_vec(err[..., :3], _w4(beta_pos)), nw)
        l_end = average(_w3(inv_s2) * _robust_sq_vec(err[:, :, -1, :, :3], _w3(beta_pos)), nw[:, :, 0])
        l_rot = average(err[..., 3:].square(), nw)
        return 1.0 * l_pos + 2.4 * l_end + 0.45 * l_rot

    # 2. Fork-JEPA (AdaLN-AR): multi-branch contrastive + action lookback on identical AdaLN-Zero AR backbone
    if model_kind == 'fork_jepa_adaln':
        o = model(d, soft=0.0)
        p_err = o['pose'] - d['pose']
        l_anchor = (
            1.0 * average(_w4(inv_s2) * _robust_sq_vec(p_err[..., :3], _w4(beta_pos)), nw)
            + 2.4 * average(_w3(inv_s2) * _robust_sq_vec(p_err[:, :, -1, :, :3], _w3(beta_pos)), nw[:, :, 0])
            + 0.45 * average(p_err[..., 3:].square(), nw)
        )
        i, j = paired_actions(d['a'])
        dp_err = (o['pose'][:, i] - o['pose'][:, j]) - (d['pose'][:, i] - d['pose'][:, j])
        l_fork = (
            2.0 * average(_w4(inv_s2) * _robust_sq_vec(dp_err[..., :3], _w4(beta_pos)), nw)
            + 2.4 * average(_w3(inv_s2) * _robust_sq_vec(dp_err[:, :, -1, :, :3], _w3(beta_pos)), nw[:, :, 0])
        )
        l_fork_rot = 0.5 * average(dp_err[..., 3:].square(), nw)
        l_lookback = average((o['lookback_a'] - d['a']).square(), valid[:, None, :, None])
        return l_anchor + l_fork + l_fork_rot + 0.35 * l_lookback

    # 3. WhatIf-v4 / WhatIf-v5 (pure-neural directed causal world model)
    if model_kind.startswith('whatif_v4_') or model_kind.startswith('whatif_v5_'):
        is_retro = (step % 8 == 0) and (d['a'].size(1) >= 4)
        d_in = _make_retro_batch(d, k_log=int(1 + ((step // 8) % 3))) if is_retro else dict(d)
        b_sz = d_in['x'].size(0)
        dev = d_in['x'].device

        if model.exo_mode == 'neural':
            conc_mask = (torch.arange(b_sz, device=dev) % 2 == 0).float()
        else:
            conc_mask = torch.zeros(b_sz, device=dev)
        d_in['conc_mask'] = conc_mask

        prev_mem = None
        if model.use_recurrent_mem and (not is_retro) and (step % 3 == 0) and (d_in['a'].size(1) >= 4):
            k_ctx = int(((step // 3) % 3) + 1)
            ctx_fact = torch.cat([d_in['x'][:, None], d_in['pose'][:, k_ctx]], dim=1)
            null_fact = d_in['x'][:, None].expand_as(d_in['fact']).clone()
            null_fa = torch.zeros_like(d_in['fa'])
            if step % 9 == 6:
                d_ctx = dict(d_in, fact=null_fact, fa=null_fa)
                with torch.no_grad():
                    prev_mem = model.abduct_cached(d_ctx, prev_mem=None, soft=0.0)['mem_next']
                d_in['fact'] = ctx_fact
                d_in['fa'] = d_in['a'][:, k_ctx]
            else:
                d_ctx = dict(d_in, fact=ctx_fact, fa=d_in['a'][:, k_ctx])
                with torch.no_grad():
                    prev_mem = model.abduct_cached(d_ctx, prev_mem=None, soft=0.0)['mem_next']
                if step % 9 == 3:
                    d_in['fact'] = null_fact
                    d_in['fa'] = null_fa
                    d_in['conc_mask'] = torch.zeros(b_sz, device=dev)
            keep_k = [k for k in range(d_in['a'].size(1)) if k != k_ctx]
            d_in['a'] = d_in['a'][:, keep_k]
            d_in['reset'] = d_in['reset'][:, keep_k]
            d_in['pose'] = d_in['pose'][:, keep_k]
            valid, nw = _balanced_entity_weights(d_in)

        o = model(
            d_in, soft=soft, detach_dist=True,
            return_fact_rollout=(step % 2 == 1),
            return_round_trip=(step % 2 == 0),
            prev_mem=prev_mem,
        )
        p_err = o['pose'] - d_in['pose']
        loss_pos = average(_w4(inv_s2) * _robust_sq_vec(p_err[..., :3], _w4(beta_pos)), nw)
        loss_end = average(_w3(inv_s2) * _robust_sq_vec(p_err[:, :, -1, :, :3], _w3(beta_pos)), nw[:, :, 0])
        loss_end_l1 = average(p_err[:, :, -1, :, :3].abs() / _w3(sc_vec), nw[:, :, 0])
        loss_rest = average(p_err[..., 3:].square(), nw)

        i, j = paired_actions(d_in['a'])
        dp_err = (o['pose'][:, i] - o['pose'][:, j]) - (d_in['pose'][:, i] - d_in['pose'][:, j])
        loss_diff_pos = average(_w4(inv_s2) * _robust_sq_vec(dp_err[..., :3], _w4(beta_pos)), nw)
        loss_diff_end = average(_w3(inv_s2) * _robust_sq_vec(dp_err[:, :, -1, :, :3], _w3(beta_pos)), nw[:, :, 0])
        loss_diff_l1 = average(dp_err[:, :, -1, :, :3].abs() / _w3(sc_vec), nw[:, :, 0])
        loss_diff_rest = average(dp_err[..., 3:].square(), nw)

        loss = (
            1.0 * loss_pos + 2.4 * loss_end + 0.05 * loss_end_l1
            + 2.0 * loss_diff_pos + 2.4 * loss_diff_end + 0.05 * loss_diff_l1
            + 0.55 * (loss_rest + 1.1 * loss_diff_rest)
        )

        # Stage 52 general self-supervised inverse-dynamics consistency on `z_op` (WhatIf-v5)
        if 'inv_a_cf' in o:
            l_inv_cf = average((o['inv_a_cf'] - d_in['a']).square(), valid[:, None, :, None])
            l_inv_fa = average((o['inv_a_fact'] - d_in['fa']).square(), valid[:, :, None])
            loss = loss + 0.25 * l_inv_cf + 0.20 * l_inv_fa

        ramp = min(1.0, max(0.0, (step - warmup) / 400.0))
        if 'innovation' in o:
            loss = loss + 0.04 * average(o['innovation'].square(), valid[:, None, :, None])
        if 'kl' in o:
            loss = loss + 0.002 * average(o['kl'], valid[..., None])
        if 'mech_entropy' in o:
            loss = loss - 0.004 * o['mech_entropy']
        if 'rt_m' in o:
            rt_mse = average((o['rt_m'] - o['m'].detach()).square(), valid[..., None])
            rt_kl = average(
                (o['probs'].detach() * (o['probs'].detach().clamp_min(1e-7).log() - o['rt_probs'].clamp_min(1e-7).log())).sum(-1),
                valid,
            )
            loss = loss + 0.10 * (rt_mse + 0.25 * rt_kl)

        pm = valid_pair_mask(valid)
        sp_w, asym_w = 0.050, 0.015
        if 'dir_edge' in o:
            ep = o['dir_edge'].sigmoid()
            pm_e = pm[:, None, None]
            loss = loss + ramp * (sp_w * average(ep, pm_e) + asym_w * average(ep * ep.transpose(-1, -2), pm_e))
        if 'dir_graph' in o:
            gp = o['dir_graph'].sigmoid()
            loss = loss + ramp * (0.5 * sp_w * average(gp, pm) + 0.5 * asym_w * average(gp * gp.transpose(-1, -2), pm))

        if 'exo_gate_mean' in o:
            loss = loss + ramp * 0.015 * o['exo_gate_mean']

        if 'fact_pose' in o:
            f_err = o['fact_pose'] - d_in['fact'][:, 1:]
            loss = loss + 0.55 * average(_w3(inv_s2) * _robust_sq_vec(f_err[..., :3], _w3(beta_pos)), nw[:, 0])
            loss = loss + 0.15 * average(f_err[..., 3:].square(), nw[:, 0])
        if 'z_op' in o:
            loss = loss + 1e-4 * average(o['z_op'].square(), valid[..., None])
        return loss

    raise ValueError(model_kind)


def train_s52_model(model_kind, steps=2000, batch_size=12, lr=8e-4, device='cuda', seed=SEED,
                    use_bf16=True, force=False):
    OUT_S52.mkdir(parents=True, exist_ok=True)
    ckpt_p = OUT_S52 / f'wm_all13_{model_kind}.pt'
    if ckpt_p.exists() and not force:
        c = torch.load(ckpt_p, map_location='cpu', weights_only=False)
        if int(c.get('steps', 0)) >= steps:
            print(f'[SKIP] {ckpt_p.name} already finished ({c.get("steps")} steps).', flush=True)
            return ckpt_p

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    amp_dtype = torch.bfloat16 if (use_bf16 and dev.type == 'cuda') else torch.float32

    train_data, val_data, _, _ = load_all13_splits()
    train_gpu = {dom: {k: v.to(dev) for k, v in d.items()} for dom, d in train_data.items()}
    # Deterministic fixed validation slice (first 128 scenes per domain -> ZERO early-stopping sampling noise!)
    val_fixed = {
        dom: {k: v[:min(128, len(d['x']))].to(dev) for k, v in d.items()}
        for dom, d in val_data.items()
    }
    scales = _domain_scales(train_data)
    dom_list = list(ALL13_DOMAINS)

    model = build_s52_model(model_kind, dev)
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
    print(
        f'\n=== Training STAGE 52 FAIR ALL-13 [{model_kind}] ({n_params/1e6:.3f}M active params, '
        f'bf16={use_bf16}) for {steps} x 13-dom steps (bs={batch_size}/dom, K=4 equal exposure) ===',
        flush=True,
    )
    t0 = time.monotonic()
    best_val = 1e9
    best_sd = None
    best_src = 'ema'
    best_step = 0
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
                l_g = _group_loss_s52(model_kind, model, d_g, sc_g, step, warmup, soft)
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
            model.eval()
            ema_model.eval()
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)):
                for vd in dom_list:
                    vb = val_fixed[vd]
                    vv = (vb['role'].sum(dim=-1) > 0.5).float()
                    i_v, j_v = paired_actions(vb['a'])
                    for mdl_ev, lst in ((model, val_raw), (ema_model, val_ema)):
                        # Chunk by 64 for low VRAM even on tokenized DINO-WM
                        preds_c = []
                        n_v = vb['x'].size(0)
                        for lo in range(0, n_v, 64):
                            hi = min(n_v, lo + 64)
                            sub_v = {k: v[lo:hi] for k, v in vb.items()}
                            preds_c.append(mdl_ev(sub_v, soft=0.0)['pose'].float())
                        p_all = torch.cat(preds_c, dim=0)
                        p_err = p_all[:, :, -1, :, :3] - vb['pose'][:, :, -1, :, :3]
                        dp = (p_all[:, i_v, -1, :, :3] - p_all[:, j_v, -1, :, :3]) - (vb['pose'][:, i_v, -1, :, :3] - vb['pose'][:, j_v, -1, :, :3])
                        e_rmse = float(((p_err.square().sum(dim=-1) * vv[:, None]).sum() / (vv.sum() * vb['a'].size(1)).clamp_min(1.0)).sqrt()) / scales[vd]
                        d_rmse = float(((dp.square().sum(dim=-1) * vv[:, None]).sum() / (vv.sum() * len(i_v)).clamp_min(1.0)).sqrt()) / scales[vd]
                        lst.append(0.5 * e_rmse + 0.5 * d_rmse)
            mr, me = float(np.mean(val_raw)), float(np.mean(val_ema))
            mv = min(mr, me)
            if mv < best_val:
                best_val = mv
                best_src = 'ema' if me <= mr else 'raw'
                best_step = step
                best_sd = copy.deepcopy((ema_model if me <= mr else model).state_dict())
            print(
                f'  [s52:{model_kind:18s}] step {step:4d}/{steps} ({time.monotonic()-t0:5.1f}s) | '
                f'loss={step_loss:.4f} | val_raw={mr:.4f} val_ema={me:.4f} (best={best_val:.4f}@{best_step}:{best_src})',
                flush=True,
            )

    train_sec = round(time.monotonic() - t0, 1)
    torch.save(dict(
        model=best_sd if best_sd is not None else ema_model.state_dict(),
        model_kind=model_kind,
        domains=list(ALL13_DOMAINS),
        n_params=n_params,
        steps=steps,
        best_step=best_step,
        best_src=best_src,
        dom_batches=steps * len(ALL13_DOMAINS),
        batch_size=batch_size,
        use_bf16=use_bf16,
        best_val=best_val,
        train_sec=train_sec,
        seed=seed,
    ), ckpt_p)
    print(f'[SAVED] {ckpt_p} (best={best_val:.4f}@{best_step}:{best_src}, {train_sec}s)', flush=True)
    return ckpt_p


@torch.no_grad()
def _predict_s52(model, d_cpu, dev, batch_size=64, conc_flag=True, use_bf16=False):
    n = len(d_cpu['x'])
    preds = []
    amp_en = bool(use_bf16 and dev.type == 'cuda')
    for lo in range(0, n, batch_size):
        hi = min(n, lo + batch_size)
        sub = {k: v[lo:hi].to(dev) for k, v in d_cpu.items()}
        sub['has_concurrent_fact'] = bool(conc_flag)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=amp_en):
            p = model(sub, soft=0.0)['pose'].float()
        preds.append(p.cpu())
    return torch.cat(preds, dim=0)


def compute_r2_metrics_s52(pred_pose, d_cpu, k_eval=(2, 3), cf_jepa_from_dense=False):
    """Strictly Unified Meaningful Counterfactual R^2 Evaluator (Stage 52).

    EVERY model passed the SAME `k_eval` is scored on the EXACT SAME branch subset & object masks:
      - `heldout_23` (`k_eval=(2, 3)`): compares ALL models (including CF-JEPA Eq. 2!) on identical
        held-out branches `[2, 3]` (excluding `k_log=1` from EVERY metric, including `cf_state_r2`!).
      - `active_123` (`k_eval=(1, 2, 3)`): compares all prospective models on all active branches.
    """
    true_end = d_cpu['pose'][:, :, -1, :, :3]
    pred_end = pred_pose[:, :, -1, :, :3].clone()
    x0 = d_cpu['x'][:, :, :3]
    valid = (d_cpu['role'].sum(dim=-1) > 0.5)
    non_static = valid & (d_cpu['role'][..., 2] < 0.5)
    dyn_only = valid & (d_cpu['role'][..., 0] > 0.5)

    if 'target_idx' in d_cpu:
        tgt_mask = torch.zeros_like(valid)
        ti = d_cpu['target_idx'].long()
        tgt_mask[torch.arange(len(x0)), ti] = True
        tgt_mask = tgt_mask & valid
    else:
        tgt_mask = dyn_only if dyn_only.any() else non_static
    target_dyn = (dyn_only | tgt_mask) if (dyn_only | tgt_mask).any() else non_static

    k_cnt = true_end.size(1)
    k_log = 1 if k_cnt >= 3 else 0
    k_ev = [k for k in k_eval if k < k_cnt]
    if cf_jepa_from_dense:
        assert k_log not in k_ev, f'CF-JEPA Eq. 2 cannot be evaluated on its own logged factual branch k_log={k_log}!'
        res_fact = (true_end[:, k_log] - pred_end[:, k_log]) * valid[..., None]
        pred_end = pred_end + res_fact[:, None, :, :]

    def _r2(yt, yp):
        ss_res = (yt - yp).square().sum().item()
        ss_tot = (yt - yt.mean(dim=0, keepdim=True)).square().sum().item()
        return 100.0 * (1.0 - ss_res / max(ss_tot, 1e-8))

    m_ev = non_static[:, None, :].expand(-1, len(k_ev), -1)
    cf_state_r2 = _r2(true_end[:, k_ev][m_ev], pred_end[:, k_ev][m_ev])
    cf_outcome_r2 = _r2((true_end[:, k_ev] - x0[:, None])[m_ev], (pred_end[:, k_ev] - x0[:, None])[m_ev])
    cf_effect_r2 = _r2((true_end[:, k_ev] - true_end[:, 0:1])[m_ev], (pred_end[:, k_ev] - pred_end[:, 0:1])[m_ev])

    m_td = target_dyn[:, None, :].expand(-1, len(k_ev), -1)
    target_dyn_r2 = _r2((true_end[:, k_ev] - x0[:, None])[m_td], (pred_end[:, k_ev] - x0[:, None])[m_td])
    m_tg = tgt_mask[:, None, :].expand(-1, len(k_ev), -1)
    target_eff_r2 = _r2((true_end[:, k_ev] - true_end[:, 0:1])[m_tg], (pred_end[:, k_ev] - pred_end[:, 0:1])[m_tg])

    # Pairwise Delta-RMSE strictly over pairs drawn from `[0] + k_ev` (no k_log=1 leak!)
    pool_k = sorted(set([0] + list(k_ev)))
    ii, jj = [], []
    for a_i in range(len(pool_k)):
        for b_i in range(a_i + 1, len(pool_k)):
            ii.append(pool_k[a_i]); jj.append(pool_k[b_i])
    dp_t = true_end[:, ii] - true_end[:, jj]
    dp_p = pred_end[:, ii] - pred_end[:, jj]
    m_pair = non_static[:, None, :].expand(-1, len(ii), -1)
    delta_rmse = float((dp_t - dp_p)[m_pair].square().sum(dim=-1).mean().sqrt().item())

    true_move = (true_end[:, k_ev] - x0[:, None]).norm(dim=-1)
    untouched = dyn_only[:, None, :] & (true_move < 0.015)
    ct_err = float((pred_end[:, k_ev] - true_end[:, k_ev])[untouched].square().sum(dim=-1).mean().sqrt().item()) if untouched.any() else 0.0

    return dict(
        cf_state_r2_pct=round(cf_state_r2, 2),
        cf_outcome_r2_pct=round(cf_outcome_r2, 2),
        cf_effect_r2_pct=round(cf_effect_r2, 2),
        target_dyn_r2_pct=round(target_dyn_r2, 2),
        target_eff_r2_pct=round(target_eff_r2, 2),
        delta_rmse=round(delta_rmse, 4),
        crosstalk_rmse=round(ct_err, 4),
    )


def evaluate_s52_r2(eval_split='val', models=None, device='cuda', out_name=None):
    dev = torch.device(device)
    OUT_S52.mkdir(parents=True, exist_ok=True)
    _, _, ood_d, _ = load_all13_splits()
    for dom in NEW4_DOMAINS:
        raw_t = torch.load(DATA_S48 / f'{dom}_transfer.pt', map_location='cpu', weights_only=False)
        if 'target_idx' in raw_t:
            ood_d[dom]['target_idx'] = raw_t['target_idx']

    splits = dict(
        suite9_ood={d: ood_d[d] for d in ALL_DOMAINS_9},
        new4_ood_val={d: ood_d[d] for d in NEW4_DOMAINS},
        all13_ood_val=ood_d,
    )
    if eval_split == 'confirm_s52':
        confirm_n4 = {}
        for dom in NEW4_DOMAINS:
            p = DATA_S52 / f'{dom}_confirm_r2_s52.pt'
            assert p.exists(), f'Missing Stage 52 confirm R^2 split: {p}'
            confirm_n4[dom] = torch.load(p, map_location='cpu', weights_only=False)
        splits['new4_confirm_s52'] = confirm_n4
        splits['all13_confirm_s52'] = dict({d: ood_d[d] for d in ALL_DOMAINS_9}, **confirm_n4)

    all_specs = [
        ('official_egnn_vel', 'official_egnn_vel', False, True),
        ('dino_wm_state',     'dino_wm_state',     False, True),
        ('slot_ssm',          'slot_ssm',          False, True),
        ('lewm_adaln_ar',     'lewm_adaln_ar',     False, True),
        ('cf_jepa_adaln',     'lewm_adaln_ar',     True,  True),
        ('fork_jepa_adaln',   'fork_jepa_adaln',   False, True),
        ('whatif_v4_mem_r2',  'whatif_v4_mem',     False, False),
        ('whatif_v4_mem_r3',  'whatif_v4_mem',     False, True),
        ('whatif_v5_no_exo',  'whatif_v5_no_exo',  False, False),
        ('whatif_v5_mem_r2',  'whatif_v5_mem',     False, False),
        ('whatif_v5_mem_r3',  'whatif_v5_mem',     False, True),
    ]

    def _ckpt_p(mk):
        return OUT_S52 / f'wm_all13_{mk}.pt'

    if models is not None:
        mset = set(models)
        specs = [s for s in all_specs if (s[0] in mset or s[1] in mset)]
    else:
        specs = [s for s in all_specs if _ckpt_p(s[1]).exists()]

    summary = {'heldout_23': {sp: {} for sp in splits}, 'active_123': {sp: {} for sp in splits}, 'meta': {}}
    loaded, pred_cache = {}, {}

    for tag, mk, is_cfj, conc_flag in specs:
        ck_p = _ckpt_p(mk)
        if not ck_p.exists():
            continue
        if mk not in loaded:
            ck = torch.load(ck_p, map_location=dev, weights_only=False)
            m = build_s52_model(mk, dev)
            m.load_state_dict(ck['model'])
            m.eval()
            loaded[mk] = m
            summary['meta'][mk] = dict(
                n_params=int(ck.get('n_params', sum(p.numel() for p in m.parameters()))),
                steps=int(ck.get('steps', 0)),
                best_step=int(ck.get('best_step', 0)),
                best_src=str(ck.get('best_src', '')),
                best_val=round(float(ck.get('best_val', 0.0)), 4),
                train_sec=float(ck.get('train_sec', 0.0)),
            )
        mdl = loaded[mk]

        for sp_name, dom_dict in splits.items():
            pd23, pd123 = {}, {}
            for dom, d_cpu in dom_dict.items():
                ckey = (mk, conc_flag, sp_name, dom)
                if ckey not in pred_cache:
                    pred_cache[ckey] = _predict_s52(mdl, d_cpu, dev, batch_size=64, conc_flag=conc_flag)
                pd23[dom] = compute_r2_metrics_s52(pred_cache[ckey], d_cpu, k_eval=(2, 3), cf_jepa_from_dense=is_cfj)
                if not is_cfj:
                    pd123[dom] = compute_r2_metrics_s52(pred_cache[ckey], d_cpu, k_eval=(1, 2, 3), cf_jepa_from_dense=False)
            keys = list(next(iter(pd23.values())).keys())
            m23 = {k: round(float(np.mean([pd23[d][k] for d in pd23])), 4) for k in keys}
            summary['heldout_23'][sp_name][tag] = dict(mean=m23, per_domain=pd23)
            if not is_cfj:
                m123 = {k: round(float(np.mean([pd123[d][k] for d in pd123])), 4) for k in keys}
                summary['active_123'][sp_name][tag] = dict(mean=m123, per_domain=pd123)

        sp_key = 'all13_confirm_s52' if eval_split == 'confirm_s52' else 'all13_ood_val'
        n4_key = 'new4_confirm_s52' if eval_split == 'confirm_s52' else 'new4_ood_val'
        m_all = summary['heldout_23'][sp_key][tag]['mean']
        m_s9 = summary['heldout_23']['suite9_ood'][tag]['mean']
        m_n4 = summary['heldout_23'][n4_key][tag]['mean']
        tr_eff = summary['heldout_23'][n4_key][tag]['per_domain']['tworoom']['target_eff_r2_pct']
        print(
            f'  [R2-H23:{tag:18s}] ALL13 Out={m_all["cf_outcome_r2_pct"]:+6.2f}% Eff={m_all["cf_effect_r2_pct"]:+6.2f}% '
            f'TgtEff={m_all["target_eff_r2_pct"]:+6.2f}% CT={m_all["crosstalk_rmse"]:.4f} | '
            f'S9 TgtEff={m_s9["target_eff_r2_pct"]:+6.2f}% | N4 TgtEff={m_n4["target_eff_r2_pct"]:+6.2f}% '
            f'(TwoRoom={tr_eff:+6.2f}%)',
            flush=True,
        )

    out_p = OUT_S52 / (out_name or f'r2_all13_s52_{eval_split}.json')
    out_p.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'\n[SAVED] {out_p}', flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['train', 'eval_r2'], required=True)
    p.add_argument('--models', nargs='+', default=['whatif_v5_mem'])
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--batch_size', type=int, default=12)
    p.add_argument('--lr', type=float, default=8e-4)
    p.add_argument('--bf16', action='store_true')
    p.add_argument('--eval_split', choices=['val', 'confirm_s52'], default='val')
    p.add_argument('--out_name', default=None)
    p.add_argument('--device', default='cuda')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    if args.mode == 'train':
        for mk in args.models:
            train_s52_model(mk, steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                            device=args.device, use_bf16=args.bf16, force=args.force)
    else:
        evaluate_s52_r2(eval_split=args.eval_split, models=(None if args.models == ['all'] else args.models),
                        device=args.device, out_name=args.out_name)
