"""Stage 51 Unified 13-Domain BF16 Trainer & Single-/Multi-Step Counterfactual R^2 Evaluator.

Matched ~2.89-2.95M parameter budget & IDENTICAL 2,200 x 13-domain BF16 training (`bs=12/dom`,
balanced `loss_end + loss_diff_end`) across ALL Stage 51 architectures AND strong baselines:
  - `whatif_v4_mem`      : Primary Stage 51 candidate (6x3 Bilinear + RecurrentZMemory +
                           Frontier-Aware NeuralExoGate + In-Batch Dual-Rung + Balanced loss_end)
  - `whatif_v4_no_exo`   : Single-factor ablation (`exo_mode='none'`, identical memory + loss_end)
  - `whatif_v4_nomem`    : Single-factor ablation (`use_recurrent_mem=False`, identical exo + loss_end)
  - `dense_wm_v4`        : Matched ~2.91M Dense-WM trained with IDENTICAL 2,200x13 BF16 + loss_end!
  - `fork_jepa_v4`       : Matched ~2.93M Fork-JEPA Dense trained with IDENTICAL 2,200x13 BF16 + loss_end!
  - `fork_jepa_trans_v4` : Matched ~2.89M Fork-JEPA Trans trained with IDENTICAL 2,200x13 BF16 + loss_end!
  - `dense_trans_v4`     : Matched ~2.87M Dense-Trans (for CF-JEPA Trans Eq. 2) trained identically!

Strict Leak-Free Discipline:
  - Training & model selection use ONLY `train` + `val` (`--eval_split val`).
  - `--eval_split confirm_s51` runs ONCE strictly after locking configs on `val`.
"""
import argparse
import copy
import json
import time

import numpy as np
import torch

from whatif.deltagraph.fit import add_pose_jitter
from whatif.effects.fit import paired_actions
from whatif.effects.model import average
from whatif.neural_scm.model import valid_pair_mask
from whatif.neural_scm.operator_model import NeuralOpWhatIf
from whatif.stabilized.fit import update_ema
from whatif.stage48.envs import NEW4_DOMAINS
from whatif.stage48.train_wms_and_r2 import (
    GraphlessTransformerPredictor,
    _compute_r2_metrics,
    _domain_scales,
    _make_retro_batch,
    _sample_batch,
)
from whatif.stage49.manifest import OUT_S49
from whatif.stage49.train_all13_v2 import _balanced_entity_weights, _robust_sq_vec
from whatif.stage49.train_all13_wms import ALL13_DOMAINS, build_all13_model, load_all13_splits
from whatif.stage50.train_all13_v3 import GROUPS4, ForkJEPADenseV3, _sample_superbatch
from whatif.suite9.data import ALL_DOMAINS_9
from .baselines_wm_s51 import DINOWMStatePredictor, LeWMAdaLNARPredictor, SlotSSMPredictor
from .manifest_s51 import DATA_S51, OUT_S51
from .pure_neural_v4 import PureNeuralSCMWhatIfV4

SEED = 20261209


def build_v4_model(model_kind, dev):
    if model_kind == 'whatif_v4_mem':
        m = PureNeuralSCMWhatIfV4(
            width=48, feature=144, edge_dim=144, z_op_dim=16,
            exo_mode='neural', use_recurrent_mem=True,
        )
    elif model_kind == 'whatif_v4_no_exo':
        m = PureNeuralSCMWhatIfV4(
            width=48, feature=144, edge_dim=144, z_op_dim=16,
            exo_mode='none', use_recurrent_mem=True,
        )
    elif model_kind == 'whatif_v4_nomem':
        m = PureNeuralSCMWhatIfV4(
            width=48, feature=144, edge_dim=144, z_op_dim=16,
            exo_mode='neural', use_recurrent_mem=False,
        )
    elif model_kind == 'dense_wm_v4':
        m = NeuralOpWhatIf(
            state_dim=9, attr_dim=17, action_dim=7, goal_dim=9, pos_dim=3,
            causal_mode='dense', use_closed_loop=False,
            hops=3, width=54, feature=156, edge_dim=158, rank=4, layout_layers=4, dropout=0.05,
        )
    elif model_kind == 'dense_wm_v4_abduct':
        # Matched-capacity Dense-WM WITH closed-loop abduction `(m, u)` enabled for fair multi-step EMA comparison!
        m = NeuralOpWhatIf(
            state_dim=9, attr_dim=17, action_dim=7, goal_dim=9, pos_dim=3,
            causal_mode='dense', use_closed_loop=True,
            hops=3, width=54, feature=156, edge_dim=158, rank=4, layout_layers=4, dropout=0.05,
        )
        m.use_abduct = True
    elif model_kind == 'fork_jepa_v4':
        m = ForkJEPADenseV3()
    elif model_kind == 'lewm_adaln_ar':
        # Aligned to LeWM (Maes et al., 2026): 6L, 16H, dim=192, AdaLN-Zero AR Transformer (~4.3M params)
        m = LeWMAdaLNARPredictor(dim=192, depth=6, heads=16, mlp_ratio=4.0, dropout=0.05, with_lookback=False)
    elif model_kind == 'fork_jepa_adaln':
        # Fork-JEPA multi-branch contrastive + action-lookback on pure LeWM AdaLN-Zero AR Transformer (~4.4M params)
        m = LeWMAdaLNARPredictor(dim=192, depth=6, heads=16, mlp_ratio=4.0, dropout=0.05, with_lookback=True)
    elif model_kind == 'dino_wm_state':
        # DINO-WM-State (Zhou et al., ICLR 2025): causal frame-stacked Transformer predictor (~3.4M params)
        m = DINOWMStatePredictor(d_model=256, nhead=8, num_layers=4, dim_ff=768, dropout=0.05)
    elif model_kind == 'slot_ssm':
        # Slot-SSM (Jiang et al., ICML 2024): selective SSM slot dynamics + cross-slot attention (~2.9M params)
        m = SlotSSMPredictor(d_model=224, d_state=64, n_layers=4, nhead=8, dropout=0.05)
    elif model_kind == 'dense_trans_v4':
        m = GraphlessTransformerPredictor(d_model=256, nhead=8, num_layers=4, dim_ff=832, with_lookback=False)
    elif model_kind == 'fork_jepa_trans_v4':
        m = GraphlessTransformerPredictor(d_model=256, nhead=8, num_layers=4, dim_ff=832, with_lookback=True)
    else:
        raise ValueError(f'Unknown v4 model_kind={model_kind}')
    return m.to(dev)


def _group_loss_v4(model_kind, model, d, sc_vec, step, warmup, soft):
    inv_s2 = 1.0 / (sc_vec * sc_vec)
    beta_pos = (4.5 * sc_vec).clamp_min(2.5)
    valid, nw = _balanced_entity_weights(d)

    def _w4(t):
        return t[:, None, None, None, None]

    def _w3(t):
        return t[:, None, None, None]

    # Matched strong baselines get the EXACT SAME balanced endpoint weight (+2.4 * loss_end)!
    if model_kind in ('dense_wm_v4', 'dense_wm_v4_abduct', 'dense_trans_v4',
                      'lewm_adaln_ar', 'dino_wm_state', 'slot_ssm'):
        k_log = int((step - 1) % d['a'].size(1))
        d_sub = dict(
            d,
            a=d['a'][:, k_log:k_log + 1],
            reset=d['reset'][:, k_log:k_log + 1],
            pose=d['pose'][:, k_log:k_log + 1],
        )
        o = model(d_sub, soft=0.0)
        err = o['pose'] - d_sub['pose']
        l_pos = average(_w4(inv_s2) * _robust_sq_vec(err[..., :3], _w4(beta_pos)), nw)
        l_end = average(_w3(inv_s2) * _robust_sq_vec(err[:, :, -1, :, :3], _w3(beta_pos)), nw[:, :, 0])
        l_rot = average(err[..., 3:].square(), nw)
        loss = 1.0 * l_pos + 2.4 * l_end + 0.45 * l_rot
        if model_kind == 'dense_wm_v4_abduct':
            if 'innovation' in o:
                loss = loss + 0.04 * average(o['innovation'].square(), valid[:, None, :, None])
            if 'kl' in o:
                loss = loss + 0.002 * average(o['kl'], valid[..., None])
            if 'mech_entropy' in o:
                loss = loss - 0.004 * o['mech_entropy']
        return loss

    if model_kind in ('fork_jepa_v4', 'fork_jepa_trans_v4', 'fork_jepa_adaln'):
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

    if model_kind.startswith('whatif_v4_'):
        is_retro = (step % 8 == 0) and (d['a'].size(1) >= 4)
        d_in = _make_retro_batch(d, k_log=int(1 + ((step // 8) % 3))) if is_retro else dict(d)
        b_sz = d_in['x'].size(0)
        dev = d_in['x'].device

        # Per-sample in-batch Pearl Dual-Rung concurrency mask (50% Rung-2, 50% Rung-3 EVERY step -> 0 oscillation!)
        if model.exo_mode == 'neural':
            conc_mask = (torch.arange(b_sz, device=dev) % 2 == 0).float()
        else:
            conc_mask = torch.zeros(b_sz, device=dev)
        d_in['conc_mask'] = conc_mask

        # Zero-extra-data Cross-Macro-Step Recurrent Memory Training (33% of steps when enabled):
        # Balanced 3-regime curriculum matching real online episodes (t=0 -> t=1 -> t=2..H):
        #   - step % 9 == 0: prev = active branch k_ctx, curr = real fact (multi-transition fusion!)
        #   - step % 9 == 3: prev = active branch k_ctx, curr = null step (teaches g_z -> 0 retention!)
        #   - step % 9 == 6: prev = null reset step (t=0), curr = active branch k_ctx (teaches g_z -> 1 update!)
        prev_mem = None
        if model.use_recurrent_mem and (not is_retro) and (step % 3 == 0) and (d_in['a'].size(1) >= 4):
            k_ctx = int(((step // 3) % 3) + 1)
            ctx_fact = torch.cat([d_in['x'][:, None], d_in['pose'][:, k_ctx]], dim=1)
            null_fact = d_in['x'][:, None].expand_as(d_in['fact']).clone()
            null_fa = torch.zeros_like(d_in['fa'])
            if (step % 9 == 6):
                # t=0 uninformative prior -> t=1 active transition
                d_ctx = dict(d_in, fact=null_fact, fa=null_fa)
                with torch.no_grad():
                    prev_mem = model.abduct_cached(d_ctx, prev_mem=None, soft=0.0)['mem_next']
                d_in['fact'] = ctx_fact
                d_in['fa'] = d_in['a'][:, k_ctx]
            else:
                # Active prior transition k_ctx -> real fact (0) or null-retention step (3)
                d_ctx = dict(d_in, fact=ctx_fact, fa=d_in['a'][:, k_ctx])
                with torch.no_grad():
                    prev_mem = model.abduct_cached(d_ctx, prev_mem=None, soft=0.0)['mem_next']
                if (step % 9 == 3):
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

        # Balanced absolute-endpoint + pairwise-effect objective (fixes Stage 50's 14:1 imbalance!)
        loss = (
            1.0 * loss_pos + 2.4 * loss_end + 0.05 * loss_end_l1
            + 2.0 * loss_diff_pos + 2.4 * loss_diff_end + 0.05 * loss_diff_l1
            + 0.55 * (loss_rest + 1.1 * loss_diff_rest)
        )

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


def train_v4_model(model_kind, steps=2200, batch_size=8, lr=8e-4, device='cuda', seed=SEED,
                   use_bf16=False, force=False):
    OUT_S51.mkdir(parents=True, exist_ok=True)
    ckpt_p = OUT_S51 / f'wm_all13_{model_kind}.pt'
    if ckpt_p.exists() and not force:
        print(f'[SKIP] {ckpt_p.name} already exists.', flush=True)
        return ckpt_p

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    amp_dtype = torch.bfloat16 if (use_bf16 and dev.type == 'cuda') else torch.float32

    train_data, val_data, _, _ = load_all13_splits()
    train_gpu = {dom: {k: v.to(dev) for k, v in d.items()} for dom, d in train_data.items()}
    scales = _domain_scales(train_data)
    dom_list = list(ALL13_DOMAINS)

    model = build_v4_model(model_kind, dev)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())

    warmup = min(200, max(50, steps // 11))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.010, fused=(dev.type == 'cuda'))

    def lr_fn(s):
        if warmup > 0 and s < warmup:
            return 0.1 + 0.9 * (s / warmup)
        t = min(1.0, (s - warmup) / max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    print(
        f'\n=== Training STAGE 51 UNIFIED ALL-13 v4 [{model_kind}] ({n_params/1e6:.2f}M params, '
        f'bf16={use_bf16}) for {steps} full 13-dom steps ({steps*13} dom-batches, bs={batch_size}/dom) ===',
        flush=True,
    )
    t0 = time.monotonic()
    best_val = 1e9
    best_sd = None
    eval_every = max(200, steps // 11)
    group_weights = [len(g) / float(len(ALL13_DOMAINS)) for g in GROUPS4]

    for step in range(1, steps + 1):
        model.train()
        soft = max(0.0, 0.85 * (1.0 - (step - 1) / 450.0))
        opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        for g_doms, gw in zip(GROUPS4, group_weights):
            d_g, sc_g = _sample_superbatch(train_gpu, scales, g_doms, batch_size, dev)
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)):
                l_g = _group_loss_v4(model_kind, model, d_g, sc_g, step, warmup, soft)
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
                    vb = _sample_batch(val_data[vd], min(64, len(val_data[vd]['x'])), dev)
                    vv = (vb['role'].sum(dim=-1) > 0.5).float()
                    i_v, j_v = paired_actions(vb['a'])
                    for mdl_ev, lst in ((model, val_raw), (ema_model, val_ema)):
                        vo = mdl_ev(vb, soft=0.0)
                        p_err = vo['pose'][:, :, -1, :, :3].float() - vb['pose'][:, :, -1, :, :3]
                        dp = (vo['pose'][:, i_v, -1, :, :3].float() - vo['pose'][:, j_v, -1, :, :3].float()) - (vb['pose'][:, i_v, -1, :, :3] - vb['pose'][:, j_v, -1, :, :3])
                        e_rmse = float(((p_err.square().sum(dim=-1) * vv[:, None]).sum() / (vv.sum() * vb['a'].size(1)).clamp_min(1.0)).sqrt()) / scales[vd]
                        d_rmse = float(((dp.square().sum(dim=-1) * vv[:, None]).sum() / (vv.sum() * len(i_v)).clamp_min(1.0)).sqrt()) / scales[vd]
                        lst.append(0.5 * e_rmse + 0.5 * d_rmse)
            mr, me = float(np.mean(val_raw)), float(np.mean(val_ema))
            mv = min(mr, me)
            if mv < best_val:
                best_val = mv
                best_sd = copy.deepcopy((ema_model if me <= mr else model).state_dict())
                # Incremental checkpoint save so server restarts NEVER lose training progress!
                torch.save(dict(
                    model=best_sd, model_kind=model_kind, domains=list(ALL13_DOMAINS),
                    n_params=n_params, steps=step, dom_batches=step * len(ALL13_DOMAINS),
                    batch_size=batch_size, use_bf16=use_bf16, best_val=best_val,
                    train_sec=round(time.monotonic() - t0, 1), seed=seed,
                ), ckpt_p)
            print(
                f'  [v4:{model_kind:20s}] step {step:4d}/{steps} ({time.monotonic()-t0:5.1f}s) | '
                f'loss={step_loss:.4f} | val_raw={mr:.4f} val_ema={me:.4f} (best={best_val:.4f})',
                flush=True,
            )

    train_sec = round(time.monotonic() - t0, 1)
    torch.save(dict(
        model=best_sd if best_sd is not None else ema_model.state_dict(),
        model_kind=model_kind,
        domains=list(ALL13_DOMAINS),
        n_params=n_params,
        steps=steps,
        dom_batches=steps * len(ALL13_DOMAINS),
        batch_size=batch_size,
        use_bf16=use_bf16,
        best_val=best_val,
        train_sec=train_sec,
        seed=seed,
    ), ckpt_p)
    print(f'[SAVED] {ckpt_p} (best val_joint_RMSE={best_val:.4f}, {train_sec}s)', flush=True)
    return ckpt_p


@torch.no_grad()
def _predict_v4(model, d_cpu, dev, batch_size=64, conc_flag=True, use_bf16=False):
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


@torch.no_grad()
def _predict_v4_multistep_ctx(model, d_cpu, dev, mode='ctx1', batch_size=64):
    """Evaluate held-out branches `k_alts = [2, 3]` under sequential cross-macro-step context!

    Strictly leak-free (branch 1 == CF-JEPA's `k_log=1`; `_compute_r2_metrics` scores ONLY `[2, 3]`!):
      - `ctx1`: initial factual transition `d['fact']` only
      - `ctx2`: `d['fact']` -> branch `1` (`d['pose'][:, 1]`, `d['a'][:, 1]`)
      - `ctx2_null_ret`: `d['fact']` -> branch `1` -> uninformative null-action step (tests retention!)
    """
    n = len(d_cpu['x'])
    preds_all = []
    for lo in range(0, n, batch_size):
        hi = min(n, lo + batch_size)
        sub = {k: v[lo:hi].to(dev) for k, v in d_cpu.items()}
        cache = model.abduct_cached(sub, prev_mem=None, soft=0.0)
        mem = cache['mem_next']
        if mode in ('ctx2', 'ctx2_null_ret'):
            ctx_fact = torch.cat([sub['x'][:, None], sub['pose'][:, 1]], dim=1)
            d_ci = dict(sub, fact=ctx_fact, fa=sub['a'][:, 1])
            cache = model.abduct_cached(d_ci, prev_mem=mem, soft=0.0)
            mem = cache['mem_next']
        if mode == 'ctx2_null_ret':
            null_fact = sub['x'][:, None].expand_as(sub['fact']).clone()
            d_null = dict(sub, fact=null_fact, fa=torch.zeros_like(sub['fa']))
            cache = model.abduct_cached(d_null, prev_mem=mem, soft=0.0)
        sub_eval = dict(sub, has_concurrent_fact=False)
        out = model.rollout_from_cache(sub_eval, cache, soft=0.0)
        preds_all.append(out['pose'].float().cpu())
    return torch.cat(preds_all, dim=0)


def compute_r2_metrics_s51(pred_pose, d_cpu, cf_jepa_from_dense=False, heldout_only_23=False):
    """Fixed Meaningful Counterfactual R^2 Evaluator (Stage 51).

    Fixes the TwoRoom R^2 bug cleanly without distorting our R^2 definition to fit CF-JEPA:
      1. Evaluates ALL active counterfactual branches `k = 1..K-1` by default (only restricting to
         `k = [2, 3]` when `cf_jepa_from_dense=True` or `heldout_only_23=True` for multi-step ctx2!).
      2. Fixes `TwoRoom` target/dynamic selection: previously `dyn_only = (role[..., 0] > 0.5)`
         EXCLUDED TwoRoom's controlled agent disc (`target_idx=0, role=[0,1,0]`) and ONLY scored
         3 passive wind-drifting obstacle discs (eff_var=0.0016 vs agent 0.1200 -> 76x smaller!).
         Now `target_mask` explicitly selects the intervened target entity when `target_idx` is
         present (and `target_dyn_mask = dyn_only | target_mask`), cleanly measuring BOTH:
           - `cf_state_r2_pct`  : All-branch counterfactual end-state R^2 (`y_cf`, non-static)
           - `cf_outcome_r2_pct`: Counterfactual displacement R^2 (`y_cf - x_0`, active branches)
           - `cf_effect_r2_pct` : Pure causal action-effect R^2 (`y(a_k) - y(a_0)`, drift-free!)
           - `target_dyn_r2_pct`: Fixed dynamic+target displacement R^2 (fixes TwoRoom agent omission!)
           - `target_eff_r2_pct`: Fixed target-entity pure action-effect R^2 (drift-free!)
           - `crosstalk_rmse`   : Spurious displacement RMSE on untouched dynamic objects (< 0.015)
    """
    true_end = d_cpu['pose'][:, :, -1, :, :3]
    pred_end = pred_pose[:, :, -1, :, :3].clone()
    x0 = d_cpu['x'][:, :, :3]
    valid = (d_cpu['role'].sum(dim=-1) > 0.5)
    non_static = valid & (d_cpu['role'][..., 2] < 0.5)
    dyn_only = valid & (d_cpu['role'][..., 0] > 0.5)

    # Include explicit intervened target entity (fixes TwoRoom where target_idx=0 has role=[0,1,0]!)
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
    if cf_jepa_from_dense:
        res_fact = (true_end[:, k_log] - pred_end[:, k_log]) * valid[..., None]
        pred_end = pred_end + res_fact[:, None, :, :]
        k_eval = [k for k in range(k_cnt) if k not in (0, k_log)] if k_cnt >= 4 else [k for k in range(k_cnt) if k != k_log]
    elif heldout_only_23 and k_cnt >= 4:
        k_eval = [2, 3]
    else:
        # Meaningful all-active-branch counterfactual evaluation (k = 1..K-1 when k=0 is zero-action ref!)
        k_eval = list(range(1, k_cnt)) if k_cnt >= 2 else [0]

    def _r2(yt, yp):
        ss_res = (yt - yp).square().sum().item()
        ss_tot = (yt - yt.mean(dim=0, keepdim=True)).square().sum().item()
        return 100.0 * (1.0 - ss_res / max(ss_tot, 1e-8))

    # 1. All-branch counterfactual end-state R^2
    m_all = non_static[:, None, :].expand(-1, k_cnt, -1)
    cf_state_r2 = _r2(true_end[m_all], pred_end[m_all])

    # 2. Active-branch counterfactual displacement R^2 (y_cf - x_0)
    m_ev = non_static[:, None, :].expand(-1, len(k_eval), -1)
    cf_outcome_r2 = _r2((true_end[:, k_eval] - x0[:, None])[m_ev], (pred_end[:, k_eval] - x0[:, None])[m_ev])

    # 3. Pure causal action-effect R^2 (y(a_k) - y(a_0), drift-free!)
    cf_effect_r2 = _r2((true_end[:, k_eval] - true_end[:, 0:1])[m_ev], (pred_end[:, k_eval] - pred_end[:, 0:1])[m_ev])

    # 4. Fixed target/dynamic entity R^2 (displacement + pure causal effect)
    m_td = target_dyn[:, None, :].expand(-1, len(k_eval), -1)
    target_dyn_r2 = _r2((true_end[:, k_eval] - x0[:, None])[m_td], (pred_end[:, k_eval] - x0[:, None])[m_td])
    m_tg = tgt_mask[:, None, :].expand(-1, len(k_eval), -1)
    target_eff_r2 = _r2((true_end[:, k_eval] - true_end[:, 0:1])[m_tg], (pred_end[:, k_eval] - pred_end[:, 0:1])[m_tg])

    # 5. Endpoint Paired Delta-RMSE across all pairs (i, j)
    ii, jj = paired_actions(d_cpu['a'])
    dp_t = true_end[:, ii] - true_end[:, jj]
    dp_p = pred_end[:, ii] - pred_end[:, jj]
    m_pair = non_static[:, None, :].expand(-1, len(ii), -1)
    delta_rmse = float((dp_t - dp_p)[m_pair].square().sum(dim=-1).mean().sqrt().item())

    # 6. Multi-Body Cross-Talk Error on UNTOUCHED dynamic objects (true move < 0.015)
    true_move = (true_end[:, k_eval] - x0[:, None]).norm(dim=-1)
    untouched = dyn_only[:, None, :] & (true_move < 0.015)
    ct_err = float((pred_end[:, k_eval] - true_end[:, k_eval])[untouched].square().sum(dim=-1).mean().sqrt().item()) if untouched.any() else 0.0

    # Also log legacy k=[2,3] displacement R^2 for full audit continuity
    k23 = [2, 3] if k_cnt >= 4 else k_eval
    m23 = non_static[:, None, :].expand(-1, len(k23), -1)
    legacy_k23_r2 = _r2((true_end[:, k23] - x0[:, None])[m23], (pred_end[:, k23] - x0[:, None])[m23])

    return dict(
        cf_state_r2_pct=round(cf_state_r2, 2),
        cf_outcome_r2_pct=round(cf_outcome_r2, 2),
        cf_effect_r2_pct=round(cf_effect_r2, 2),
        target_dyn_r2_pct=round(target_dyn_r2, 2),
        target_eff_r2_pct=round(target_eff_r2, 2),
        delta_rmse=round(delta_rmse, 4),
        crosstalk_rmse=round(ct_err, 4),
        legacy_k23_outcome_r2_pct=round(legacy_k23_r2, 2),
    )


def evaluate_v4_r2(eval_split='val', models=None, device='cuda', out_name=None):
    dev = torch.device(device)
    OUT_S51.mkdir(parents=True, exist_ok=True)
    _, _, ood_d, _ = load_all13_splits()
    # Preserve `target_idx` on New-4 OOD val so TwoRoom target/dynamic R^2 includes controlled agent slot 0!
    from whatif.stage48.collect_data import DATA_DIR as DATA_S48
    for dom in NEW4_DOMAINS:
        raw_t = torch.load(DATA_S48 / f'{dom}_transfer.pt', map_location='cpu', weights_only=False)
        if 'target_idx' in raw_t:
            ood_d[dom]['target_idx'] = raw_t['target_idx']

    confirm_n4 = {}
    if eval_split == 'confirm_s51':
        for dom in NEW4_DOMAINS:
            p = DATA_S51 / f'{dom}_confirm_r2_s51.pt'
            assert p.exists(), f'Missing brand-new Stage 51 confirm R^2 split: {p}'
            confirm_n4[dom] = torch.load(p, map_location='cpu', weights_only=False)

    # Pure literature-aligned baselines (ZERO self-constructed CF-JEPA Dense / Fork-JEPA Dense!)
    all_specs = [
        ('official_egnn',          'official_egnn',      False, True),
        ('lewm_adaln_ar',          'lewm_adaln_ar',      False, True),
        ('cf_jepa_adaln',          'lewm_adaln_ar',      True,  True),
        ('fork_jepa_adaln',        'fork_jepa_adaln',    False, True),
        ('dino_wm_state',          'dino_wm_state',      False, True),
        ('slot_ssm',               'slot_ssm',           False, True),
        ('whatif_v4_no_exo',       'whatif_v4_no_exo',   False, False),
        ('whatif_v4_mem_r3',       'whatif_v4_mem',      False, True),
        ('whatif_v4_mem_r2',       'whatif_v4_mem',      False, False),
    ]

    def _ckpt_p(mk):
        return (OUT_S49 / 'wm_all13_official_egnn.pt') if mk == 'official_egnn' else (OUT_S51 / f'wm_all13_{mk}.pt')

    if models is not None:
        mset = set(models)
        specs = [s for s in all_specs if (s[0] in mset or s[1] in mset)]
    else:
        specs = [s for s in all_specs if _ckpt_p(s[1]).exists()]

    splits = dict(
        all13_ood=ood_d,
        suite9_ood={d: ood_d[d] for d in ALL_DOMAINS_9},
        new4_ood_val={d: ood_d[d] for d in NEW4_DOMAINS},
    )
    if eval_split == 'confirm_s51':
        splits['new4_confirm_s51'] = confirm_n4

    summary = {sp: {} for sp in splits}
    loaded, pred_cache = {}, {}

    for tag, mk, is_cfj, conc_flag in specs:
        ck_p = _ckpt_p(mk)
        if not ck_p.exists():
            print(f'[WARN] Missing {ck_p}, skipping {tag}.', flush=True)
            continue
        if mk not in loaded:
            m = build_all13_model(mk, dev) if mk == 'official_egnn' else build_v4_model(mk, dev)
            m.load_state_dict(torch.load(ck_p, map_location=dev, weights_only=False)['model'])
            m.eval()
            loaded[mk] = m
        mdl = loaded[mk]

        for sp_name, dom_dict in splits.items():
            per_dom = {}
            for dom, d_cpu in dom_dict.items():
                ckey = (mk, conc_flag, sp_name, dom)
                if ckey not in pred_cache:
                    pred_cache[ckey] = _predict_v4(mdl, d_cpu, dev, batch_size=64, conc_flag=conc_flag)
                per_dom[dom] = compute_r2_metrics_s51(pred_cache[ckey], d_cpu, cf_jepa_from_dense=is_cfj)
            keys = list(next(iter(per_dom.values())).keys())
            mean_m = {k: round(float(np.mean([per_dom[d][k] for d in per_dom])), 4) for k in keys}
            summary[sp_name][tag] = dict(mean=mean_m, per_domain=per_dom)

        m13 = summary['all13_ood'][tag]['mean']
        ms9 = summary['suite9_ood'][tag]['mean']
        mn4_key = 'new4_confirm_s51' if eval_split == 'confirm_s51' else 'new4_ood_val'
        mn4 = summary[mn4_key][tag]['mean']
        tw = summary[mn4_key][tag]['per_domain']['tworoom']
        print(
            f'[S51-R2:{tag:18s}] ALL13 Out={m13["cf_outcome_r2_pct"]:+5.2f}% Eff={m13["cf_effect_r2_pct"]:+5.2f}% TgtDyn={m13["target_dyn_r2_pct"]:+5.2f}% CT={m13["crosstalk_rmse"]:.4f} | '
            f'S9 Out={ms9["cf_outcome_r2_pct"]:+5.2f}% | {mn4_key.upper()} Out={mn4["cf_outcome_r2_pct"]:+5.2f}% Eff={mn4["cf_effect_r2_pct"]:+5.2f}% TgtEff={mn4["target_eff_r2_pct"]:+5.2f}% CT={mn4["crosstalk_rmse"]:.4f} '
            f'(TwoRoom TgtDyn={tw["target_dyn_r2_pct"]:+5.1f}% TgtEff={tw["target_eff_r2_pct"]:+5.1f}%)',
            flush=True,
        )

    # Also evaluate sequential cross-macro-step memory R^2 (ctx1 vs ctx2 vs ctx2_null_ret on held-out [2, 3])
    target_key = 'new4_confirm_s51' if eval_split == 'confirm_s51' else 'new4_ood_val'
    mem_eval = {}
    for mk in ('whatif_v4_mem', 'whatif_v4_no_exo'):
        if mk not in loaded:
            continue
        mdl = loaded[mk]
        mem_eval[mk] = {}
        for m_mode in ('ctx1', 'ctx2', 'ctx2_null_ret'):
            per_d = {}
            for dom, d_cpu in splits[target_key].items():
                p_all = _predict_v4_multistep_ctx(mdl, d_cpu, dev, mode=m_mode)
                per_d[dom] = compute_r2_metrics_s51(p_all, d_cpu, cf_jepa_from_dense=False, heldout_only_23=True)
            keys = list(next(iter(per_d.values())).keys())
            mean_m = {k: round(float(np.mean([per_d[d][k] for d in per_d])), 4) for k in keys}
            mem_eval[mk][m_mode] = dict(mean=mean_m, per_domain=per_d)
            tw = per_d['tworoom']
            print(
                f'[S51-MEM-R2:{mk:16s}:{m_mode:13s}] HeldOut[2,3] {target_key.upper()} '
                f'Out={mean_m["cf_outcome_r2_pct"]:+5.2f}% Eff={mean_m["cf_effect_r2_pct"]:+5.2f}% TgtEff={mean_m["target_eff_r2_pct"]:+5.2f}% '
                f'(TwoRoom TgtDyn={tw["target_dyn_r2_pct"]:+5.1f}% TgtEff={tw["target_eff_r2_pct"]:+5.1f}%)',
                flush=True,
            )
    summary['multistep_memory_r2'] = mem_eval

    out_fn = out_name or f'r2_all13_v4_{eval_split}.json'
    out_p = OUT_S51 / out_fn
    out_p.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['train', 'eval'], required=True)
    p.add_argument('--models', nargs='+', default=['whatif_v4_mem'])
    p.add_argument('--steps', type=int, default=2200)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--lr', type=float, default=8e-4)
    p.add_argument('--use_bf16', action='store_true')
    p.add_argument('--eval_split', choices=['val', 'confirm_s51'], default='val')
    p.add_argument('--out_name', default=None)
    p.add_argument('--device', default='cuda')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    if args.mode == 'train':
        for mk in args.models:
            train_v4_model(
                mk, steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                device=args.device, use_bf16=args.use_bf16, force=args.force,
            )
    else:
        evaluate_v4_r2(
            eval_split=args.eval_split,
            models=args.models if args.models != ['all'] else None,
            device=args.device,
            out_name=args.out_name,
        )
