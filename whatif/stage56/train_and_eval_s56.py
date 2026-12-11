"""Stage 56 Trainer, Evaluator, Native-Obs Audit, Same-GPU Latency Bench & Multi-Action-Block CEM Runner.

Key invariants:
  - Uses Stage 56 multi-action-block datasets (`data/stage56/`: `m=10` PushT, `m=25` OGBench, lossless `F=1` Fetch/CW).
  - Trains ALL 5 shared 8-domain models from scratch on `data/stage56/`:
      * `whatif_v6_full` (`exo_mode='neural'`, `n_substeps=5`, ~2.04M params, default `--steps 1000`, `bs=12/dom`)
      * `ab_no_exo`      (`exo_mode='none'`,   `n_substeps=5`, ONLY differs in exo residual branch!)
      * `lewm_s56`       (pure Phase-1 `L_pred + 0.09*SIGReg`, `bs=128/dom`, `3000` steps + `1500` frozen readout)
      * `fork_jepa_s56_forks_only` (`+forks`, `lam_fork=0.01`, `lam_look=0.0`, `3000` + `1500` frozen readout)
      * `fork_jepa_s56`  (exact Alg. S2, `lam_fork=0.01`, `lam_look=1.0`, `3000` + `1500` frozen readout)
      * `cf_jepa_s56`    (retrospective/prospective linear residual on `lewm_s56`)
  - Preserves 100% of Stage 55 verified paper-aligned loss/stop-grad/SIGReg/two-phase & official-reward rules!
"""
import argparse
import copy
import json
import time

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.train_and_eval_s54 import (
    EVAL_SEEDS_S54,
    OUT_S54,
    SEED,
    _domain_obs_stats_s54,
    _r2_at_step,
    build_s54_model,
)
from whatif.stage55.fork_jepa_s55 import OfficialLeWMSIGReg, PostHocStateReadoutS55
from whatif.stage55.planner_s55 import (
    PaperAlignedOfficialCEMS55,
    Stage55UnifiedAdapter,
    paper_cem_iters_for_domain,
)
from whatif.stage55.train_and_eval_s55 import _fit_ridge_r2
from whatif.stage56.collect_official_s56 import DATA_S56
from whatif.stage56.fork_jepa_s56 import (
    PaperAlignedJEPAS56,
    compute_paper_aligned_jepa_loss_s56,
    decode_rollout_with_readout_s56,
)
from whatif.stage56.official_envs_s56 import (
    OFFICIAL_DOMAINS_S54,
    OFFICIAL_SPEC_S54,
    OfficialEnvS56,
    block_act_dim,
    hold_still_action_block,
    official_obs_to_entities_torch,
)
from whatif.stage56.planner_s56 import (
    PaperAlignedBlockCEMS56,
    Stage56UnifiedAdapter,
    evaluate_planner_s56,
)
from whatif.stage56.whatif_v6_s56 import PureNeuralSCMWhatIfV6S56, compute_whatif_s56_loss

OUT_S56 = ROOT / 'results/stage56'

WHATIF_REGISTRY_S56 = {
    'whatif_v6_full': dict(
        exo_mode='neural', n_substeps=5, n_hops=2,
        use_recurrent_mem=True, use_delta_msg=True, use_switch_msg=True, use_inv_act=True,
    ),
    # Strict single-factor exogenous residual ablation: ONLY `exo_mode` differs!
    'ab_no_exo': dict(
        exo_mode='none', n_substeps=5, n_hops=2,
        use_recurrent_mem=True, use_delta_msg=True, use_switch_msg=True, use_inv_act=True,
    ),
}

JEPA_REGISTRY_S56 = {
    'fork_jepa_s56': dict(
        use_fork=True, with_lookback=True, lam_sig=0.09, lam_fork=0.01, lam_look=1.0,
        embed_dim=192, depth=6, heads=16, dim_head=64, mlp_dim=2048, proj_hidden=2048, dropout=0.1,
        grad_clip=1.0,
    ),
    'fork_jepa_s56_forks_only': dict(
        use_fork=True, with_lookback=False, lam_sig=0.09, lam_fork=0.01, lam_look=0.0,
        embed_dim=192, depth=6, heads=16, dim_head=64, mlp_dim=2048, proj_hidden=2048, dropout=0.1,
        grad_clip=1.0,
    ),
    'lewm_s56': dict(
        use_fork=False, with_lookback=False, lam_sig=0.09, lam_fork=0.0, lam_look=0.0,
        embed_dim=192, depth=6, heads=16, dim_head=64, mlp_dim=2048, proj_hidden=2048, dropout=0.1,
        grad_clip=1.0,
    ),
}


def _load_split_s56(split):
    return {
        dom: torch.load(DATA_S56 / f'{dom}_{split}.pt', map_location='cpu', weights_only=False)
        for dom in OFFICIAL_DOMAINS_S54
    }


def _domain_scales_s56(tr_d, dev):
    scales = torch.ones(len(OFFICIAL_DOMAINS_S54), device=dev)
    for idx, dom in enumerate(OFFICIAL_DOMAINS_S54):
        d = tr_d[dom]
        v = (d['role'].sum(-1) > 0.5).float()
        x0 = d['ent_hist'][:, 2, :, :3]
        xf = d['ent_fut'][:, 1:, -1, :, :3]
        disp = (xf - x0[:, None]).norm(dim=-1)
        m = v[:, None].expand_as(disp) > 0.5
        rms = float(disp[m].square().mean().sqrt().item()) if m.any() else 1.0
        scales[idx] = max(rms, 0.05)
    return scales


def _sample_superbatch_s56(gpu_map, doms, bs, dev):
    chunks = {}
    for dom in doms:
        ds = gpu_map[dom]
        ix = torch.randint(len(ds['domain_id']), (bs,), device=dev)
        for k, v in ds.items():
            if torch.is_tensor(v):
                chunks.setdefault(k, []).append(v[ix])
    return {k: torch.cat(vs, dim=0) for k, vs in chunks.items()}


def build_whatif_s56(tag, dev):
    cfg = WHATIF_REGISTRY_S56[tag]
    return PureNeuralSCMWhatIfV6S56(**cfg).to(dev)


def build_jepa_s56(tag, dev):
    cfg = JEPA_REGISTRY_S56[tag]
    return PaperAlignedJEPAS56(
        embed_dim=cfg['embed_dim'],
        depth=cfg['depth'],
        heads=cfg['heads'],
        dim_head=cfg['dim_head'],
        mlp_dim=cfg['mlp_dim'],
        proj_hidden=cfg['proj_hidden'],
        dropout=cfg['dropout'],
        with_lookback=cfg['with_lookback'],
    ).to(dev)


def load_model_s56(tag, dev):
    if tag == 'cf_jepa_s56':
        return load_model_s56('lewm_s56', dev)
    if tag in JEPA_REGISTRY_S56:
        ck = torch.load(OUT_S56 / f'wm_s56_{tag}.pt', map_location=dev, weights_only=False)
        m = build_jepa_s56(tag, dev)
        m.load_state_dict(ck['jepa_model'])
        m.eval()
        rh = PostHocStateReadoutS55(embed_dim=m.embed_dim).to(dev)
        rh.load_state_dict(ck['readout_head'])
        rh.eval()
        return m, rh
    if tag in WHATIF_REGISTRY_S56:
        ck = torch.load(OUT_S56 / f'wm_s56_{tag}.pt', map_location=dev, weights_only=False)
        m = build_whatif_s56(tag, dev)
        m.load_state_dict(ck['model'])
        m.eval()
        return m, None
    raise ValueError(f'Unknown Stage 56 model tag={tag}')


def train_whatif_s56(
    tag,
    steps=1000,
    batch_size=12,
    lr=5e-4,
    device='cuda',
    use_bf16=True,
    force=False,
):
    OUT_S56.mkdir(parents=True, exist_ok=True)
    ckpt_p = OUT_S56 / f'wm_s56_{tag}.pt'
    if ckpt_p.exists() and not force:
        c = torch.load(ckpt_p, map_location='cpu', weights_only=False)
        if int(c.get('steps', 0)) >= steps:
            print(f'[SKIP] {ckpt_p.name} already done ({c.get("steps")} steps).', flush=True)
            return ckpt_p

    cfg = WHATIF_REGISTRY_S56[tag]
    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = torch.device(device)
    amp_dtype = torch.bfloat16 if (use_bf16 and dev.type == 'cuda') else torch.float32

    tr_d = _load_split_s56('train')
    va_d = _load_split_s56('val')
    tr_gpu = {dom: {k: v.to(dev) for k, v in d.items() if torch.is_tensor(v)} for dom, d in tr_d.items()}
    va_gpu = {dom: {k: v[:128].to(dev) for k, v in d.items() if torch.is_tensor(v)} for dom, d in va_d.items()}

    model = build_whatif_s56(tag, dev)
    obs_m, obs_s = _domain_obs_stats_s54(tr_d)
    model.set_obs_norm(obs_m, obs_s)
    dom_scales = _domain_scales_s56(tr_d, dev)

    n_params = sum(p.numel() for p in model.parameters())
    warmup = min(120, max(30, steps // 10))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=(dev.type == 'cuda'))

    def lr_fn(s):
        if warmup > 0 and s < warmup:
            return 0.1 + 0.9 * (s / warmup)
        t = min(1.0, (s - warmup) / max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    dom_g1 = OFFICIAL_DOMAINS_S54[:4]
    dom_g2 = OFFICIAL_DOMAINS_S54[4:]
    print(
        f'\n=== TRAIN STAGE 56 WHATIF [{tag}] ({n_params/1e6:.3f}M params, exo={cfg["exo_mode"]}, '
        f'sub={cfg["n_substeps"]}) for {steps} steps x 8 domains (bs={batch_size}/dom) ===',
        flush=True,
    )
    t0 = time.monotonic()
    best_val, best_sd, best_step = 1e9, None, 0
    eval_every = max(100, steps // 5)

    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        for dom_g in (dom_g1, dom_g2):
            bg = _sample_superbatch_s56(tr_gpu, dom_g, batch_size, dev)
            sc = dom_scales[bg['domain_id']]
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)):
                loss = 0.5 * compute_whatif_s56_loss(model, bg, step, warmup, sc)
            loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        if torch.isfinite(gn):
            opt.step()
        else:
            opt.zero_grad(set_to_none=True)
        sched.step()

        if step % eval_every == 0 or step == steps:
            model.eval()
            v_losses = []
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)):
                for dom in OFFICIAL_DOMAINS_S54:
                    vb = va_gpu[dom]
                    sc_v = dom_scales[vb['domain_id']]
                    lv = compute_whatif_s56_loss(model, vb, step, warmup, sc_v)
                    v_losses.append(float(lv.item()))
            mv = float(np.mean(v_losses))
            if mv < best_val:
                best_val, best_step = mv, step
                best_sd = copy.deepcopy(model.state_dict())
            print(
                f'  [s56-wi:{tag:14s}] step {step:4d}/{steps} ({time.monotonic()-t0:5.1f}s) | '
                f'val_loss={mv:.4f} (best={best_val:.4f}@{best_step})',
                flush=True,
            )

    train_sec = round(time.monotonic() - t0, 1)
    if best_sd is not None:
        model.load_state_dict(best_sd)

    torch.save(dict(
        model=model.state_dict(),
        tag=tag,
        config=cfg,
        n_params=n_params,
        steps=steps,
        batch_size_per_dom=batch_size,
        lr=lr,
        best_step=best_step,
        best_val_loss=best_val,
        train_sec=train_sec,
        seed=SEED,
    ), ckpt_p)
    print(f'[SAVED] {ckpt_p} ({train_sec}s, best_val={best_val:.4f}@{best_step})', flush=True)
    return ckpt_p


def train_jepa_two_phase_s56(
    tag,
    steps=3000,
    readout_steps=1500,
    batch_size=128,
    lr=2e-4,
    readout_lr=1e-3,
    device='cuda',
    use_bf16=True,
    force=False,
):
    """Exact Stage 55 two-phase pure-JEPA training upgraded to Stage 56 45D multi-action blocks!"""
    OUT_S56.mkdir(parents=True, exist_ok=True)
    ckpt_p = OUT_S56 / f'wm_s56_{tag}.pt'
    if ckpt_p.exists() and not force:
        c = torch.load(ckpt_p, map_location='cpu', weights_only=False)
        if int(c.get('steps', 0)) >= steps and 'readout_head' in c:
            print(f'[SKIP] {ckpt_p.name} already done ({c.get("steps")} steps).', flush=True)
            return ckpt_p

    cfg = JEPA_REGISTRY_S56[tag]
    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = torch.device(device)
    amp_dtype = torch.bfloat16 if (use_bf16 and dev.type == 'cuda') else torch.float32

    tr_d = _load_split_s56('train')
    va_d = _load_split_s56('val')
    tr_gpu = {dom: {k: v.to(dev) for k, v in d.items() if torch.is_tensor(v)} for dom, d in tr_d.items()}
    va_gpu = {dom: {k: v[:128].to(dev) for k, v in d.items() if torch.is_tensor(v)} for dom, d in va_d.items()}

    model = build_jepa_s56(tag, dev)
    obs_m, obs_s = _domain_obs_stats_s54(tr_d)
    model.set_obs_norm(obs_m, obs_s)
    sigreg_mod = OfficialLeWMSIGReg(knots=17, num_proj=1024).to(dev)

    n_params = sum(p.numel() for p in model.parameters())
    warmup = min(150, max(40, steps // 10))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3, fused=(dev.type == 'cuda'))

    def lr_fn(s):
        if warmup > 0 and s < warmup:
            return 0.1 + 0.9 * (s / warmup)
        t = min(1.0, (s - warmup) / max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    print(
        f'\n=== PHASE 1 (PURE JEPA 45D-BLOCK, ZERO PROBE LOSS): [{tag}] ({n_params/1e6:.3f}M params) '
        f'for {steps} steps x 8 domains (bs={batch_size}/dom, lam_sig={cfg["lam_sig"]}, '
        f'lam_fork={cfg["lam_fork"]}, lam_look={cfg["lam_look"]}) ===',
        flush=True,
    )
    t0 = time.monotonic()
    best_val, best_sd, best_step = 1e9, None, 0
    eval_every = max(300, steps // 5)

    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        d_all = _sample_superbatch_s56(tr_gpu, OFFICIAL_DOMAINS_S54, batch_size, dev)
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)):
            l_all = compute_paper_aligned_jepa_loss_s56(
                model, sigreg_mod, d_all,
                use_fork=cfg['use_fork'],
                lam_sig=cfg['lam_sig'],
                lam_fork=cfg['lam_fork'],
                lam_look=cfg['lam_look'],
            )
        l_all.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
        if torch.isfinite(gn):
            opt.step()
        else:
            opt.zero_grad(set_to_none=True)
        sched.step()

        if step % eval_every == 0 or step == steps:
            model.eval()
            v_losses, v_preds, v_sigs, v_forks, v_looks, z_stds = [], [], [], [], [], []
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)):
                for dom in OFFICIAL_DOMAINS_S54:
                    vb = va_gpu[dom]
                    lv, parts = compute_paper_aligned_jepa_loss_s56(
                        model, sigreg_mod, vb,
                        use_fork=cfg['use_fork'],
                        lam_sig=cfg['lam_sig'],
                        lam_fork=cfg['lam_fork'],
                        lam_look=cfg['lam_look'],
                        return_parts=True,
                    )
                    v_losses.append(float(lv.item()))
                    v_preds.append(float(parts['l_pred'].item()))
                    v_sigs.append(float(parts['l_sig'].item()))
                    if cfg['use_fork']:
                        v_forks.append(float(parts['l_fork'].item()))
                        v_looks.append(float(parts['l_look'].item()))
                    h_chk = model.encode_obs(vb['obs_hist'], vb['obs_mask'], vb['domain_id']).float()
                    z_stds.append(float(h_chk.reshape(-1, model.embed_dim).std(dim=0).mean().item()))
            mv = float(np.mean(v_losses))
            if mv < best_val:
                best_val, best_step = mv, step
                best_sd = copy.deepcopy(model.state_dict())
            fk_s = f' fork={np.mean(v_forks):.4f} look={np.mean(v_looks):.4f}' if cfg['use_fork'] else ''
            print(
                f'  [s56-p1:{tag:22s}] step {step:4d}/{steps} ({time.monotonic()-t0:5.1f}s) | '
                f'val_jepa={mv:.4f} (pred={np.mean(v_preds):.4f} sig={np.mean(v_sigs):.4f}{fk_s}) '
                f'z_std={np.mean(z_stds):.3f} (best={best_val:.4f}@{best_step})',
                flush=True,
            )

    phase1_sec = round(time.monotonic() - t0, 1)
    if best_sd is not None:
        model.load_state_dict(best_sd)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    frozen_snap = {k: v.detach().clone() for k, v in model.state_dict().items()}

    print(f'=== PHASE 2 (FROZEN BACKBONE POST-HOC READOUT): [{tag}] for {readout_steps} steps ===', flush=True)
    t1 = time.monotonic()
    readout = PostHocStateReadoutS55(embed_dim=model.embed_dim).to(dev)
    r_params = sum(p.numel() for p in readout.parameters())
    r_opt = torch.optim.AdamW(readout.parameters(), lr=readout_lr, weight_decay=1e-4, fused=(dev.type == 'cuda'))
    r_sched = torch.optim.lr_scheduler.CosineAnnealingLR(r_opt, T_max=readout_steps, eta_min=readout_lr * 0.05)

    best_rval, best_rsd = 1e9, None
    for rstep in range(1, readout_steps + 1):
        readout.train()
        r_opt.zero_grad(set_to_none=True)
        d_g = _sample_superbatch_s56(tr_gpu, OFFICIAL_DOMAINS_S54, batch_size, dev)
        o_beh = torch.cat([d_g['obs_hist'], d_g['obs_fut'][:, 1]], dim=1)
        o_all = torch.cat([o_beh, d_g['obs_fut'][:, 2, 0:1]], dim=1) if cfg['use_fork'] else o_beh
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)):
            h_all = model.encode_obs(o_all, d_g['obs_mask'], d_g['domain_id'])
            o_all_n = model.normalize_obs(o_all, d_g['obs_mask'], d_g['domain_id'])
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)):
            o_hat_n = readout(h_all.detach(), d_g['obs_mask'], d_g['domain_id'])
            msum = d_g['obs_mask'].sum(dim=-1, keepdim=True).clamp_min(1.0)
            l_r = (((o_hat_n - o_all_n) * d_g['obs_mask'][:, None, :]).square().sum(dim=-1) / msum).mean()
        l_r.backward()
        torch.nn.utils.clip_grad_norm_(readout.parameters(), 1.0)
        r_opt.step()
        r_sched.step()

        if rstep % max(250, readout_steps // 4) == 0 or rstep == readout_steps:
            readout.eval()
            v_mses = []
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)):
                for dom in OFFICIAL_DOMAINS_S54:
                    vb = va_gpu[dom]
                    o_v = torch.cat([vb['obs_hist'], vb['obs_fut'][:, 1]], dim=1)
                    h_v = model.encode_obs(o_v, vb['obs_mask'], vb['domain_id'])
                    o_vn = model.normalize_obs(o_v, vb['obs_mask'], vb['domain_id'])
                    oh = readout(h_v, vb['obs_mask'], vb['domain_id'])
                    msum = vb['obs_mask'].sum(dim=-1, keepdim=True).clamp_min(1.0)
                    v_mses.append(float((((oh - o_vn) * vb['obs_mask'][:, None, :]).square().sum(dim=-1) / msum).mean().item()))
            mrv = float(np.mean(v_mses))
            if mrv < best_rval:
                best_rval = mrv
                best_rsd = copy.deepcopy(readout.state_dict())
            print(f'  [s56-p2:{tag:22s}] rstep {rstep:4d}/{readout_steps} ({time.monotonic()-t1:4.1f}s) | val_readout_mse={mrv:.4f} (best={best_rval:.4f})', flush=True)

    phase2_sec = round(time.monotonic() - t1, 1)
    max_drift = max(float((v - frozen_snap[k]).abs().max().item()) for k, v in model.state_dict().items())
    assert max_drift == 0.0, f'Phase 2 mutated frozen JEPA backbone! max_drift={max_drift}'

    torch.save(dict(
        jepa_model=model.state_dict(),
        readout_head=best_rsd if best_rsd is not None else readout.state_dict(),
        tag=tag,
        config=cfg,
        jepa_n_params=n_params,
        readout_n_params=r_params,
        steps=steps,
        readout_steps=readout_steps,
        batch_size_per_dom=batch_size,
        lr=lr,
        best_step=best_step,
        best_val_jepa=best_val,
        best_val_readout_mse=best_rval,
        phase1_sec=phase1_sec,
        phase2_sec=phase2_sec,
        phase2_backbone_max_drift=max_drift,
        seed=SEED,
    ), ckpt_p)
    print(f'[SAVED] {ckpt_p} (p1={phase1_sec}s, p2={phase2_sec}s, backbone_drift={max_drift})', flush=True)
    return ckpt_p


def _predict_entities_s56(tag, model, readout_head, ds_cpu, dom, dev, batch_size=64, use_conc_fact=False, k_fact=1):
    n_sc = len(ds_cpu['domain_id'])
    preds = []
    is_jepa = (tag in JEPA_REGISTRY_S56) or (tag == 'cf_jepa_s56')
    with torch.no_grad():
        for lo in range(0, n_sc, batch_size):
            hi = min(n_sc, lo + batch_size)
            sub = {k: v[lo:hi].to(dev) for k, v in ds_cpu.items() if torch.is_tensor(v)}
            if is_jepa:
                obs_pred = decode_rollout_with_readout_s56(
                    model, readout_head, sub['obs_hist'], sub['act_hist_raw'],
                    sub['a_raw_seq'], sub['obs_mask'], sub['domain_id'],
                )['obs_seq'].float()
                ent_pred = official_obs_to_entities_torch(dom, obs_pred)
            else:
                ew = 1.0 if model.exo_mode == 'neural' else 0.0
                ent_pred = model.forward_multistep(
                    sub, exo_weight=ew, use_concurrent_fact=use_conc_fact, k_fact=k_fact, return_inv=False,
                )['pose'].float()
            preds.append(ent_pred.cpu())
    return torch.cat(preds, dim=0)


def eval_r2_s56(split='test', models=None, device='cuda'):
    dev = torch.device(device)
    ds_map = _load_split_s56(split)
    if models is None:
        models = ['whatif_v6_full', 'ab_no_exo', 'fork_jepa_s56', 'fork_jepa_s56_forks_only', 'lewm_s56', 'cf_jepa_s56']
    res = dict(split=split, h1_heldout23={}, h5_heldout23={}, h1_active123={}, h5_active123={})

    for tag in models:
        specs = []
        if tag == 'cf_jepa_s56':
            specs.append(('cf_jepa_s56', 'lewm_s56', True, False))
        elif tag in WHATIF_REGISTRY_S56:
            specs.append((tag, tag, False, False))
            specs.append((f'{tag}_r3', tag, False, True))
        else:
            specs.append((tag, tag, False, False))

        for out_tag, load_tag, is_cfj, use_conc in specs:
            m, rh = load_model_s56(load_tag, dev)
            p_h1_23, p_h5_23, p_h1_123, p_h5_123 = {}, {}, {}, {}
            for dom, d_cpu in ds_map.items():
                pred = _predict_entities_s56(load_tag, m, rh, d_cpu, dom, dev, batch_size=64, use_conc_fact=use_conc, k_fact=1)
                valid = (d_cpu['role'].sum(-1) > 0.5).float()
                dyn = (d_cpu['role'][..., 0] > 0.5).float()
                x0_p = d_cpu['ent_hist'][:, 2, :, :3]
                p_h1_23[dom] = _r2_at_step(pred[:, :, 0, :, :3], d_cpu['ent_fut'][:, :, 0, :, :3], x0_p, valid, dyn, k_eval=(2, 3), cf_jepa_from_k1=is_cfj)
                p_h5_23[dom] = _r2_at_step(pred[:, :, -1, :, :3], d_cpu['ent_fut'][:, :, -1, :, :3], x0_p, valid, dyn, k_eval=(2, 3), cf_jepa_from_k1=is_cfj)
                if not (is_cfj or use_conc):
                    p_h1_123[dom] = _r2_at_step(pred[:, :, 0, :, :3], d_cpu['ent_fut'][:, :, 0, :, :3], x0_p, valid, dyn, k_eval=(1, 2, 3), cf_jepa_from_k1=False)
                    p_h5_123[dom] = _r2_at_step(pred[:, :, -1, :, :3], d_cpu['ent_fut'][:, :, -1, :, :3], x0_p, valid, dyn, k_eval=(1, 2, 3), cf_jepa_from_k1=False)

            def _pack(pd):
                km = list(next(iter(pd.values())).keys())
                return dict(per_domain=pd, mean={k: round(float(np.mean([v[k] for v in pd.values()])), 4) for k in km})

            res['h1_heldout23'][out_tag] = _pack(p_h1_23)
            res['h5_heldout23'][out_tag] = _pack(p_h5_23)
            if p_h1_123:
                res['h1_active123'][out_tag] = _pack(p_h1_123)
                res['h5_active123'][out_tag] = _pack(p_h5_123)

            m1 = res['h1_heldout23'][out_tag]['mean']
            m5 = res['h5_heldout23'][out_tag]['mean']
            print(
                f'  [S56-R2:{out_tag:24s}] H1: Out={m1["cf_outcome_r2_pct"]:+6.2f}% Eff={m1["cf_effect_r2_pct"]:+6.2f}% '
                f'TgtEff={m1["target_eff_r2_pct"]:+6.2f}% CT={m1["crosstalk_rmse"]:.4f} | '
                f'H5: Out={m5["cf_outcome_r2_pct"]:+6.2f}% Eff={m5["cf_effect_r2_pct"]:+6.2f}% '
                f'TgtEff={m5["target_eff_r2_pct"]:+6.2f}% CT={m5["crosstalk_rmse"]:.4f}',
                flush=True,
            )

    OUT_S56.mkdir(parents=True, exist_ok=True)
    out_p = OUT_S56 / f'r2_s56_{split}.json'
    out_p.write_text(json.dumps(res, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)
    return res


def eval_fork_paper_mid_probes_s56(split='test', device='cuda'):
    dev = torch.device(device)
    ds_map = _load_split_s56(split)
    out = dict(split=split, protocol='Fork-JEPA App. C.1 RidgeCV on Stage 56 multi-action-block frozen latents (128 fit / 128 test roots)', models={})

    for tag in ('fork_jepa_s56', 'fork_jepa_s56_forks_only', 'lewm_s56'):
        if not (OUT_S56 / f'wm_s56_{tag}.pt').exists():
            continue
        m, _ = load_model_s56(tag, dev)
        per_dom = {}
        for dom, d_cpu in ds_map.items():
            n = len(d_cpu['domain_id'])
            half = n // 2
            obs_dim = int(OFFICIAL_SPEC_S54[dom]['obs_dim'])
            h_pred_list, h_meas_list = [], []
            with torch.no_grad():
                for lo in range(0, n, 64):
                    hi = min(n, lo + 64)
                    sub = {k: v[lo:hi].to(dev) for k, v in d_cpu.items() if torch.is_tensor(v)}
                    a_12 = sub['a_raw_seq'][:, 1:3]
                    o_12 = sub['obs_fut'][:, 1:3]
                    ro = m.rollout_latents(sub['obs_hist'], sub['act_hist_raw'], a_12, sub['obs_mask'], sub['domain_id'])
                    h_pred_list.append(ro['h_seq'].float().cpu())
                    b_s = o_12.size(0)
                    h_m = m.encode_obs(
                        o_12.reshape(b_s, 10, -1), sub['obs_mask'], sub['domain_id'],
                    ).float().reshape(b_s, 2, 5, -1).cpu()
                    h_meas_list.append(h_m)
            hp = torch.cat(h_pred_list, dim=0)
            hm = torch.cat(h_meas_list, dim=0)
            ox = d_cpu['obs_fut'][:, 1:3, :, :obs_dim].float()

            mid_h, mid_d_meas_h, mid_d_pred_h = [], [], []
            for hi in range(5):
                r2_mid, _, _ = _fit_ridge_r2(
                    hp[:half, :, hi].reshape(-1, hp.size(-1)), ox[:half, :, hi].reshape(-1, obs_dim),
                    hp[half:, :, hi].reshape(-1, hp.size(-1)), ox[half:, :, hi].reshape(-1, obs_dim),
                    fit_intercept=True,
                )
                mid_h.append(r2_mid)

                dh_m_tr = hm[:half, 0, hi] - hm[:half, 1, hi]
                do_tr = ox[:half, 0, hi] - ox[:half, 1, hi]
                dh_m_te = hm[half:, 0, hi] - hm[half:, 1, hi]
                dh_p_te = hp[half:, 0, hi] - hp[half:, 1, hi]
                do_te = ox[half:, 0, hi] - ox[half:, 1, hi]
                r2_dm, w_d, (xm, xs, ym, ys) = _fit_ridge_r2(dh_m_tr, do_tr, dh_m_te, do_te, fit_intercept=False)
                xp_te = (dh_p_te - xm) / xs
                yp_hat = (xp_te.double() @ w_d).float()
                yte_s = (do_te - ym) / ys
                keep = (yte_s - yte_s.mean(0, keepdim=True)).square().mean(0) > 1e-6
                if int(keep.sum()) > 0:
                    ss_r = (yp_hat[:, keep] - yte_s[:, keep]).square().sum(0)
                    ss_t = (yte_s[:, keep] - yte_s[:, keep].mean(0, keepdim=True)).square().sum(0).clamp_min(1e-8)
                    r2_dp = round(float((1.0 - ss_r / ss_t).mean().item()), 4)
                else:
                    r2_dp = 0.0
                mid_d_meas_h.append(r2_dm)
                mid_d_pred_h.append(r2_dp)

            per_dom[dom] = dict(
                m_id_h1=mid_h[0], m_id_mean_h1_5=round(float(np.mean(mid_h)), 4),
                m_id_delta_meas_h1=mid_d_meas_h[0], m_id_delta_meas_h1_5=round(float(np.mean(mid_d_meas_h)), 4),
                m_id_delta_pred_h1=mid_d_pred_h[0], m_id_delta_pred_h1_5=round(float(np.mean(mid_d_pred_h)), 4),
            )
        keys = list(next(iter(per_dom.values())).keys())
        out['models'][tag] = dict(
            per_domain=per_dom,
            mean={k: round(float(np.mean([v[k] for v in per_dom.values()])), 4) for k in keys},
        )
        mm = out['models'][tag]['mean']
        print(
            f'  [S56-MID:{tag:24s}] M-ID(h1/1-5)={mm["m_id_h1"]:+.4f}/{mm["m_id_mean_h1_5"]:+.4f} | '
            f'M-ID-Delta_meas(h1/1-5)={mm["m_id_delta_meas_h1"]:+.4f}/{mm["m_id_delta_meas_h1_5"]:+.4f} | '
            f'M-ID-Delta_pred(h1/1-5)={mm["m_id_delta_pred_h1"]:+.4f}/{mm["m_id_delta_pred_h1_5"]:+.4f}',
            flush=True,
        )

    out_p = OUT_S56 / f'mid_probes_s56_{split}.json'
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)
    return out


def audit_trained_whatif_native_channels_s56(split='test', device='cuda'):
    """Zero-retraining acceptance audit on final `results/stage56/wm_s56_whatif_v6_full.pt`."""
    dev = torch.device(device)
    ds_map = _load_split_s56(split)
    m, _ = load_model_s56('whatif_v6_full', dev)

    robot_channel_specs = {
        'fetch_push':     ('vel_channels_14_25', list(range(14, 25))),
        'fetch_slide':    ('vel_channels_14_25', list(range(14, 25))),
        'ogbench_single': ('joint_pos_vel_0_12_18', list(range(0, 12)) + [18]),
        'ogbench_double': ('joint_pos_vel_0_12_18', list(range(0, 12)) + [18]),
        'pusht':          ('native_5d_obs_0_5', list(range(0, 5))),
        'cw_pushing':     ('trifinger_joints_1_19', list(range(1, 19))),
        'cw_picking':     ('trifinger_joints_1_19', list(range(1, 19))),
        'cw_stacking2':   ('trifinger_joints_1_19', list(range(1, 19))),
    }
    sub_groups = {
        'fetch_push':     [('grip_lin_vel_20_23', list(range(20, 23))), ('obj_lin_vel_14_17', list(range(14, 17))), ('obj_ang_vel_17_20', list(range(17, 20))), ('finger_vel_23_25', list(range(23, 25)))],
        'fetch_slide':    [('grip_lin_vel_20_23', list(range(20, 23))), ('obj_lin_vel_14_17', list(range(14, 17))), ('obj_ang_vel_17_20', list(range(17, 20))), ('finger_vel_23_25', list(range(23, 25)))],
        'ogbench_single': [('joint_pos_0_6', list(range(0, 6))), ('joint_vel_6_12', list(range(6, 12))), ('gripper_vel_18', [18])],
        'ogbench_double': [('joint_pos_0_6', list(range(0, 6))), ('joint_vel_6_12', list(range(6, 12))), ('gripper_vel_18', [18])],
        'pusht':          [('native_5d_obs_0_5', list(range(0, 5)))],
        'cw_pushing':     [('joint_pos_1_10', list(range(1, 10))), ('joint_vel_10_19', list(range(10, 19)))],
        'cw_picking':     [('joint_pos_1_10', list(range(1, 10))), ('joint_vel_10_19', list(range(10, 19)))],
        'cw_stacking2':   [('joint_pos_1_10', list(range(1, 10))), ('joint_vel_10_19', list(range(10, 19)))],
    }

    report = dict(
        checkpoint='results/stage56/wm_s56_whatif_v6_full.pt',
        split=split,
        zero_retraining=True,
        protocol='Hold ent_hist bit-identical; replace ONLY robot-specific native channels in obs_hist with per-domain train mean and measure entity & native-channel prediction delta + R^2 shift on Stage 56 held-out test split.',
        per_domain={},
    )

    for dom in OFFICIAL_DOMAINS_S54:
        ch_name, ch_idx = robot_channel_specs[dom]
        d_cpu = ds_map[dom]
        n = len(d_cpu['domain_id'])
        dom_id_int = int(d_cpu['domain_id'][0].item())
        obs_mu = m.obs_mean[dom_id_int].cpu()

        pose_intact, pose_ablat, obs_intact, obs_ablat = [], [], [], []
        with torch.no_grad():
            for lo in range(0, n, 64):
                hi = min(n, lo + 64)
                sub = {k: v[lo:hi].to(dev) for k, v in d_cpu.items() if torch.is_tensor(v)}
                out_ok = m.forward_multistep(sub, exo_weight=1.0, use_concurrent_fact=False)
                sub_ab = dict(sub)
                oh_ab = sub['obs_hist'].clone()
                oh_ab[:, :, ch_idx] = obs_mu[ch_idx].to(dev)
                sub_ab['obs_hist'] = oh_ab
                out_ab = m.forward_multistep(sub_ab, exo_weight=1.0, use_concurrent_fact=False)
                pose_intact.append(out_ok['pose'].float().cpu())
                pose_ablat.append(out_ab['pose'].float().cpu())
                obs_intact.append(out_ok['obs_pred'].float().cpu())
                obs_ablat.append(out_ab['obs_pred'].float().cpu())

        p_ok = torch.cat(pose_intact, dim=0)
        p_ab = torch.cat(pose_ablat, dim=0)
        o_ok = torch.cat(obs_intact, dim=0)
        o_ab = torch.cat(obs_ablat, dim=0)
        o_gt = d_cpu['obs_fut'].float()
        valid = (d_cpu['role'].sum(-1) > 0.5).float()
        dyn = (d_cpu['role'][..., 0] > 0.5).float()
        x0_p = d_cpu['ent_hist'][:, 2, :, :3]

        vm = valid[:, None, None, :, None].expand(-1, 4, 5, -1, 3) > 0.5
        p_diff = (p_ok[..., :3] - p_ab[..., :3])[vm]

        r2_ok_h1 = _r2_at_step(p_ok[:, :, 0, :, :3], d_cpu['ent_fut'][:, :, 0, :, :3], x0_p, valid, dyn, k_eval=(2, 3))
        r2_ab_h1 = _r2_at_step(p_ab[:, :, 0, :, :3], d_cpu['ent_fut'][:, :, 0, :, :3], x0_p, valid, dyn, k_eval=(2, 3))
        r2_ok_h5 = _r2_at_step(p_ok[:, :, -1, :, :3], d_cpu['ent_fut'][:, :, -1, :, :3], x0_p, valid, dyn, k_eval=(2, 3))
        r2_ab_h5 = _r2_at_step(p_ab[:, :, -1, :, :3], d_cpu['ent_fut'][:, :, -1, :, :3], x0_p, valid, dyn, k_eval=(2, 3))

        def _ch_r2(pred_o, gt_o, hi, idxs):
            yh = pred_o[:, 1:4, hi, :][..., idxs]
            yg = gt_o[:, 1:4, hi, :][..., idxs]
            ss_r = (yh - yg).square().sum().item()
            ss_t = (yg - yg.mean(dim=(0, 1), keepdim=True)).square().sum().item()
            return round(100.0 * (1.0 - ss_r / max(ss_t, 1e-8)), 2)

        subchannel_breakdown = {
            sname: dict(h1_r2_pct=_ch_r2(o_ok, o_gt, 0, sidx), h5_r2_pct=_ch_r2(o_ok, o_gt, 4, sidx))
            for sname, sidx in sub_groups[dom]
        }
        report['per_domain'][dom] = dict(
            channel_group=ch_name,
            n_channels=len(ch_idx),
            channel_indices=ch_idx,
            ent_pos_max_abs_delta=round(float(p_diff.abs().max().item()), 5),
            ent_pos_rms_delta=round(float(p_diff.square().mean().sqrt().item()), 5),
            obs_ch_max_abs_delta=round(float((o_ok[..., ch_idx] - o_ab[..., ch_idx]).abs().max().item()), 5),
            robot_ch_pred_r2_h1_intact=_ch_r2(o_ok, o_gt, 0, ch_idx),
            robot_ch_pred_r2_h1_ablated=_ch_r2(o_ab, o_gt, 0, ch_idx),
            robot_ch_pred_r2_h5_intact=_ch_r2(o_ok, o_gt, 4, ch_idx),
            robot_ch_pred_r2_h5_ablated=_ch_r2(o_ab, o_gt, 4, ch_idx),
            ent_h1_out_r2_intact=r2_ok_h1['cf_outcome_r2_pct'],
            ent_h1_out_r2_ablated=r2_ab_h1['cf_outcome_r2_pct'],
            ent_h1_out_r2_drop=round(r2_ok_h1['cf_outcome_r2_pct'] - r2_ab_h1['cf_outcome_r2_pct'], 2),
            ent_h5_out_r2_intact=r2_ok_h5['cf_outcome_r2_pct'],
            ent_h5_out_r2_ablated=r2_ab_h5['cf_outcome_r2_pct'],
            ent_h5_out_r2_drop=round(r2_ok_h5['cf_outcome_r2_pct'] - r2_ab_h5['cf_outcome_r2_pct'], 2),
            subchannel_r2_breakdown=subchannel_breakdown,
        )
        r = report['per_domain'][dom]
        print(
            f'  [S56-NATIVE:{dom:14s}] {ch_name:22s} | ent_max_d={r["ent_pos_max_abs_delta"]:.4f} rms_d={r["ent_pos_rms_delta"]:.4f} | '
            f'ch_R2(h1/h5)={r["robot_ch_pred_r2_h1_intact"]:+6.2f}%/{r["robot_ch_pred_r2_h5_intact"]:+6.2f}% '
            f'| ent_H5_drop={r["ent_h5_out_r2_drop"]:+5.2f}pp',
            flush=True,
        )

    out_p = OUT_S56 / f'whatif_native_obs_audit_s56_{split}.json'
    out_p.write_text(json.dumps(report, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)
    return report


def eval_cem_s56(
    models,
    domains=OFFICIAL_DOMAINS_S54,
    horizon=5,
    num_samples=300,
    num_elites=30,
    num_iters=None,
    init_std=1.0,
    seed_slice=None,
    out_suffix='',
    batch_envs=8,
    device='cuda',
    force=False,
):
    dev = torch.device(device)
    OUT_S56.mkdir(parents=True, exist_ok=True)
    if seed_slice:
        s_lo, s_hi = [int(x) for x in seed_slice.split(':')]
        eval_seeds = EVAL_SEEDS_S54[s_lo:s_hi]
        seed_offset = s_lo
    else:
        eval_seeds = list(EVAL_SEEDS_S54)
        seed_offset = 0

    for tag in models:
        if tag == 'hold_still':
            out_p = OUT_S56 / f'off8_cem_s56_hold_still{out_suffix}.json'
            res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
            for dom in domains:
                if dom in res:
                    continue
                env = OfficialEnvS56(dom)
                off_rets, sparse_rets, off_succs, off_fracs = [], [], [], []
                try:
                    for sd in eval_seeds:
                        o = env.reset(seed=int(sd))
                        ep_r, ep_sp, any_s, max_f, ls, lf = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                        for _ in range(env.max_steps):
                            a_blk = hold_still_action_block(dom, o['official_obs'])
                            o, r_t, term, trunc, inf = env.step(a_blk)
                            ep_r += float(r_t); ep_sp += float(inf.get('official_sparse_reward', 0.0))
                            ls = float(inf['official_success']); lf = float(inf['official_frac_success'])
                            any_s = max(any_s, ls); max_f = max(max_f, lf)
                            if term or trunc:
                                break
                        off_rets.append(ep_r); sparse_rets.append(ep_sp)
                        off_succs.append(any_s if dom == 'pusht' else ls)
                        off_fracs.append(max_f if dom == 'pusht' else lf)
                finally:
                    env.close()
                res[dom] = dict(
                    domain=dom, upstream=OFFICIAL_SPEC_S54[dom]['upstream'],
                    frameskip=int(OFFICIAL_SPEC_S54[dom]['frameskip']),
                    native_act_dim=int(OFFICIAL_SPEC_S54[dom]['act_dim']),
                    block_act_dim=int(block_act_dim(dom)),
                    eval_seeds=[int(s) for s in eval_seeds], n_eval=len(eval_seeds),
                    per_seed_return=[round(float(v), 5) for v in off_rets],
                    per_seed_sparse_return=[round(float(v), 5) for v in sparse_rets],
                    per_seed_success=[round(float(v), 4) for v in off_succs],
                    per_seed_frac_success=[round(float(v), 4) for v in off_fracs],
                    official_return_mean=round(float(np.mean(off_rets)), 4),
                    official_return_std=round(float(np.std(off_rets)), 4),
                    official_sparse_return_mean=round(float(np.mean(sparse_rets)), 4),
                    official_success_pct=round(100.0 * float(np.mean(off_succs)), 2),
                    official_frac_success_pct=round(100.0 * float(np.mean(off_fracs)), 2),
                    plan_ms_bs1=0.0,
                )
                out_p.write_text(json.dumps(res, indent=2) + '\n')
                print(
                    f'[S56-HOLD:{dom:14s}] OffRet={res[dom]["official_return_mean"]:+8.3f} '
                    f'OffSucc={res[dom]["official_success_pct"]:5.1f}% Frac={res[dom]["official_frac_success_pct"]:5.1f}%',
                    flush=True,
                )
            continue

        is_cfj = (tag == 'cf_jepa_s56')
        m, rh = load_model_s56(tag, dev)
        ad = Stage56UnifiedAdapter(tag, m, readout_head=rh, device=dev, cf_jepa_prosp=is_cfj, chunk_size=2400)
        out_p = OUT_S56 / f'off8_cem_s56_{tag}{out_suffix}.json'
        res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
        for dom in domains:
            if dom in res:
                print(f'[SKIP] s56 cem {tag}:{dom}{out_suffix} already done.', flush=True)
                continue
            t0 = time.monotonic()
            it_d = paper_cem_iters_for_domain(dom) if num_iters is None else int(num_iters)
            pl = PaperAlignedBlockCEMS56(
                dom, horizon=horizon, num_samples=num_samples, num_elites=num_elites,
                num_iters=it_d, init_std=init_std, device=dev,
            )
            r = evaluate_planner_s56(
                dom, ad, pl, eval_seeds, seed_offset=seed_offset,
                device=dev, benchmark_latency=(seed_offset == 0), batch_envs=batch_envs,
            )
            r['eval_sec'] = round(time.monotonic() - t0, 1)
            res[dom] = r
            out_p.write_text(json.dumps(res, indent=2) + '\n')
            print(
                f'[S56-CEM:{tag:24s}] {dom:14s} (m={pl.block_dim:2d},P={num_samples},E={num_elites},I={it_d}, {r["eval_sec"]:5.1f}s) | '
                f'OffRet={r["official_return_mean"]:+8.3f} OffSucc={r["official_success_pct"]:5.1f}% '
                f'Frac={r["official_frac_success_pct"]:5.1f}% (bs1={r["plan_ms_bs1"]}ms)',
                flush=True,
            )


def merge_cem_shards_s56(tag, shard_suffixes, cleanup=False):
    parts = [json.loads((OUT_S56 / f'off8_cem_s56_{tag}{sf}.json').read_text()) for sf in shard_suffixes]
    merged = {}
    for dom in OFFICIAL_DOMAINS_S54:
        if not all(dom in p for p in parts):
            continue
        seeds, rets, sps, succs, fracs = [], [], [], [], []
        bs1_ms = None
        eval_sec = 0.0
        for p in parts:
            d = p[dom]
            seeds.extend(d['eval_seeds'])
            rets.extend(d['per_seed_return'])
            sps.extend(d['per_seed_sparse_return'])
            succs.extend(d['per_seed_success'])
            fracs.extend(d['per_seed_frac_success'])
            if d.get('plan_ms_bs1') is not None and bs1_ms is None:
                bs1_ms = d['plan_ms_bs1']
            eval_sec += float(d.get('eval_sec', 0.0))
        assert seeds == list(EVAL_SEEDS_S54), f'Seed mismatch merging {tag}:{dom}: {seeds}'
        base = dict(parts[0][dom])
        base.update(
            eval_seeds=seeds, n_eval=len(seeds),
            per_seed_return=rets, per_seed_sparse_return=sps,
            per_seed_success=succs, per_seed_frac_success=fracs,
            official_return_mean=round(float(np.mean(rets)), 4),
            official_return_std=round(float(np.std(rets)), 4),
            official_sparse_return_mean=round(float(np.mean(sps)), 4),
            official_success_pct=round(100.0 * float(np.mean(succs)), 2),
            official_frac_success_pct=round(100.0 * float(np.mean(fracs)), 2),
            plan_ms_bs1=bs1_ms,
            eval_sec=round(eval_sec, 1),
        )
        merged[dom] = base
    out_p = OUT_S56 / f'off8_cem_s56_{tag}.json'
    out_p.write_text(json.dumps(merged, indent=2) + '\n')
    if cleanup:
        for sf in shard_suffixes:
            sp = OUT_S56 / f'off8_cem_s56_{tag}{sf}.json'
            if sp.exists():
                sp.unlink()
    print(f'[MERGED] {out_p} ({len(merged)} domains x {len(EVAL_SEEDS_S54)} seeds)', flush=True)
    return merged


def benchmark_same_gpu_latency_s56(device='cuda'):
    """Controlled single-GPU `bs=1` latency comparison: ALL Stage 56 models + Stage 54 WhatIf baseline!"""
    dev = torch.device(device)
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'
    bench_doms = [('cw_pushing', 10), ('ogbench_single', 10), ('pusht', 30)]
    obs_s56 = {}
    for dom, _ in bench_doms:
        e = OfficialEnvS56(dom)
        try:
            obs_s56[dom] = e.reset(seed=EVAL_SEEDS_S54[0])
        finally:
            e.close()

    res = dict(gpu=gpu_name, protocol='Same-GPU bs=1 CEM (P=300, E=30, H=5, 1 warmup + 3 timed runs)', models={})

    # 1. All Stage 56 models
    s56_tags = ['whatif_v6_full', 'ab_no_exo', 'lewm_s56', 'fork_jepa_s56_forks_only', 'fork_jepa_s56', 'cf_jepa_s56']
    for tag in s56_tags:
        if tag != 'cf_jepa_s56' and not (OUT_S56 / f'wm_s56_{tag}.pt').exists():
            continue
        m, rh = load_model_s56(tag, dev)
        ad = Stage56UnifiedAdapter(tag, m, readout_head=rh, device=dev, cf_jepa_prosp=(tag == 'cf_jepa_s56'), chunk_size=2400)
        per = {}
        for dom, it_d in bench_doms:
            pl = PaperAlignedBlockCEMS56(dom, horizon=5, num_samples=300, num_elites=30, num_iters=it_d, init_std=1.0, device=dev)
            ad.reset_memory(); pl.reset()
            _ = pl.plan(ad, obs_s56[dom], seed=999)
            ts = []
            for r in range(3):
                ad.reset_memory(); pl.reset()
                if dev.type == 'cuda':
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                _ = pl.plan(ad, obs_s56[dom], seed=999 + r)
                if dev.type == 'cuda':
                    torch.cuda.synchronize(dev)
                ts.append((time.perf_counter() - t0) * 1000.0)
            per[f'{dom}_I{it_d}_ms'] = round(float(np.mean(ts)), 2)
        res['models'][tag] = per
        print(f'  [LAT-S56:{tag:24s}] {per}', flush=True)

    # 2. Stage 54/55 WhatIf-v6 baseline (`n_substeps=8`, 4-iter Python factor loop, same GPU!)
    s54_ck_p = OUT_S54 / 'wm_s54_whatif_v6_full.pt'
    if s54_ck_p.exists():
        from whatif.stage55.official_rewards_s55 import OfficialEnvS55
        ck54 = torch.load(s54_ck_p, map_location=dev, weights_only=False)
        m54 = build_s54_model('whatif_v6_full', dev)
        m54.load_state_dict(ck54['model'])
        m54.eval()
        ad54 = Stage55UnifiedAdapter('whatif_v6_full', m54, readout_head=None, device=dev, chunk_size=2400)
        per54 = {}
        for dom, it_d in bench_doms:
            e55 = OfficialEnvS55(dom)
            try:
                o55 = e55.reset(seed=EVAL_SEEDS_S54[0])
            finally:
                e55.close()
            pl55 = PaperAlignedOfficialCEMS55(dom, horizon=5, num_samples=300, num_elites=30, num_iters=it_d, init_std=1.0, device=dev)
            ad54.reset_memory(); pl55.reset()
            _ = pl55.plan(ad54, o55, seed=999)
            ts = []
            for r in range(3):
                ad54.reset_memory(); pl55.reset()
                if dev.type == 'cuda':
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                _ = pl55.plan(ad54, o55, seed=999 + r)
                if dev.type == 'cuda':
                    torch.cuda.synchronize(dev)
                ts.append((time.perf_counter() - t0) * 1000.0)
            per54[f'{dom}_I{it_d}_ms'] = round(float(np.mean(ts)), 2)
        res['models']['whatif_v6_full_s54_baseline'] = per54
        if 'whatif_v6_full' in res['models']:
            res['whatif_speedup_vs_s54'] = {
                k: round(float(per54[k] / max(res['models']['whatif_v6_full'][k], 1e-6)), 3)
                for k in per54
            }
        print(f'  [LAT-S54:whatif_v6_full_s54     ] {per54} | speedup={res.get("whatif_speedup_vs_s54")}', flush=True)

    OUT_S56.mkdir(parents=True, exist_ok=True)
    out_p = OUT_S56 / 'latency_bs1_same_gpu_s56.json'
    out_p.write_text(json.dumps(res, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)
    return res


def audit_trained_weights_s56():
    """Inspect all 5 final Stage 56 checkpoints for parameter counts, nonzero norms, and full-vs-noexo parity."""
    out = dict(checkpoints={})
    for tag in list(WHATIF_REGISTRY_S56.keys()) + list(JEPA_REGISTRY_S56.keys()):
        p = OUT_S56 / f'wm_s56_{tag}.pt'
        if not p.exists():
            continue
        ck = torch.load(p, map_location='cpu', weights_only=False)
        if tag in WHATIF_REGISTRY_S56:
            sd = ck['model']
            param_keys = [k for k in sd.keys() if not k.endswith(('obs_mean', 'obs_std'))]
            out['checkpoints'][tag] = dict(
                n_params=int(ck['n_params']),
                steps=int(ck['steps']),
                best_step=int(ck['best_step']),
                best_val_loss=round(float(ck['best_val_loss']), 4),
                train_sec=float(ck['train_sec']),
                n_state_keys=len(param_keys),
                prev_blk_enc_norm=round(float(sd['prev_blk_enc.0.weight'].float().norm().item()), 4),
                obs_upd_norm=round(float(sd['obs_upd.0.weight'].float().norm().item()), 4),
                factor_upd_w1_norm=round(float(sd['factor_upd.w1'].float().norm().item()), 4),
                has_exo_branch=('neural_exo_proj.0.weight' in sd),
            )
        else:
            sd = ck['jepa_model']
            out['checkpoints'][tag] = dict(
                jepa_n_params=int(ck['jepa_n_params']),
                readout_n_params=int(ck['readout_n_params']),
                steps=int(ck['steps']),
                readout_steps=int(ck['readout_steps']),
                best_step=int(ck['best_step']),
                best_val_jepa=round(float(ck['best_val_jepa']), 4),
                best_val_readout_mse=round(float(ck['best_val_readout_mse']), 4),
                phase1_sec=float(ck['phase1_sec']),
                phase2_sec=float(ck['phase2_sec']),
                phase2_backbone_max_drift=float(ck['phase2_backbone_max_drift']),
                act_enc_in_dim=int(sd['action_encoder.patch_embed.weight'].shape[1]),
                has_lookback=('reverse_head.0.weight' in sd),
            )
    if 'whatif_v6_full' in out['checkpoints'] and 'ab_no_exo' in out['checkpoints']:
        sd_f = torch.load(OUT_S56 / 'wm_s56_whatif_v6_full.pt', map_location='cpu', weights_only=False)['model']
        sd_n = torch.load(OUT_S56 / 'wm_s56_ab_no_exo.pt', map_location='cpu', weights_only=False)['model']
        diff_only_full = sorted(set(sd_f.keys()) - set(sd_n.keys()))
        diff_only_noexo = sorted(set(sd_n.keys()) - set(sd_f.keys()))
        out['exo_single_factor_diff'] = dict(
            keys_only_in_full=diff_only_full,
            keys_only_in_no_exo=diff_only_noexo,
            strictly_exo_only=all(k.startswith('neural_exo_') for k in diff_only_full) and len(diff_only_noexo) == 0,
        )
    out_p = OUT_S56 / 'trained_weight_audit_s56.json'
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=[
        'train_whatif', 'train_jepa', 'eval_r2', 'eval_mid', 'audit_native',
        'eval_cem', 'merge_cem', 'bench_latency', 'audit_weights',
    ])
    p.add_argument('--models', nargs='+', default=None)
    p.add_argument('--domains', nargs='+', default=list(OFFICIAL_DOMAINS_S54))
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--readout_steps', type=int, default=1500)
    p.add_argument('--batch_size', type=int, default=12)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--split', default='test')
    p.add_argument('--horizon', type=int, default=5)
    p.add_argument('--num_samples', type=int, default=300)
    p.add_argument('--num_elites', type=int, default=30)
    p.add_argument('--num_iters', type=int, default=None)
    p.add_argument('--init_std', type=float, default=1.0)
    p.add_argument('--seed_slice', default=None)
    p.add_argument('--out_suffix', default='')
    p.add_argument('--shards', nargs='+', default=None)
    p.add_argument('--cleanup_shards', action='store_true')
    p.add_argument('--batch_envs', type=int, default=8)
    p.add_argument('--device', default='cuda')
    p.add_argument('--bf16', action='store_true')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()

    if args.mode == 'train_whatif':
        for tag in (args.models or ['whatif_v6_full', 'ab_no_exo']):
            train_whatif_s56(tag, steps=args.steps, batch_size=args.batch_size, lr=args.lr, device=args.device, use_bf16=args.bf16, force=args.force)
    elif args.mode == 'train_jepa':
        for tag in (args.models or ['lewm_s56', 'fork_jepa_s56_forks_only', 'fork_jepa_s56']):
            train_jepa_two_phase_s56(
                tag, steps=args.steps, readout_steps=args.readout_steps,
                batch_size=args.batch_size, lr=args.lr, device=args.device, use_bf16=args.bf16, force=args.force,
            )
    elif args.mode == 'eval_r2':
        eval_r2_s56(split=args.split, models=args.models, device=args.device)
    elif args.mode == 'eval_mid':
        eval_fork_paper_mid_probes_s56(split=args.split, device=args.device)
    elif args.mode == 'audit_native':
        audit_trained_whatif_native_channels_s56(split=args.split, device=args.device)
    elif args.mode == 'eval_cem':
        eval_cem_s56(
            args.models or ['whatif_v6_full', 'ab_no_exo', 'fork_jepa_s56', 'fork_jepa_s56_forks_only', 'lewm_s56', 'cf_jepa_s56', 'hold_still'],
            domains=args.domains, horizon=args.horizon, num_samples=args.num_samples,
            num_elites=args.num_elites, num_iters=args.num_iters, init_std=args.init_std,
            seed_slice=args.seed_slice, out_suffix=args.out_suffix, batch_envs=args.batch_envs,
            device=args.device, force=args.force,
        )
    elif args.mode == 'merge_cem':
        for tag in (args.models or []):
            merge_cem_shards_s56(tag, args.shards, cleanup=args.cleanup_shards)
    elif args.mode == 'bench_latency':
        benchmark_same_gpu_latency_s56(device=args.device)
    elif args.mode == 'audit_weights':
        audit_trained_weights_s56()
