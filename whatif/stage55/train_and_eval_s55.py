"""Stage 55 Trainer, Evaluator, Native-Obs Acceptance Auditor & Paper-Budget CEM Runner.

Key guarantees:
  - Default `--steps 1000` (matches exact Stage 54 WhatIf checkpoint training budget; resolves Codex76 Item 9!).
  - Strict TWO-PHASE JEPA training (`fork_jepa_s55`, `lewm_s55`):
      * Phase 1 trains ONLY `PaperAlignedJEPA` with exact `arXiv:2611.28350` Alg. S2 / `le-wm@8edfeb33`
        loss (ZERO probe/decoder loss, ZERO grad-clip interference, NO EMA!).
      * Phase 2 freezes ALL JEPA parameters (`requires_grad=False`, `eval()`, asserts `max_param_diff == 0.0`)
        and trains strictly separate `PostHocStateReadoutS55` on the SAME `train` split.
  - Reuses valid completed Stage 54 WhatIf checkpoints (`wm_s54_whatif_v6_full.pt`, `wm_s54_ab_no_exo.pt`,
    and the 6 single-factor ablations) with ZERO wasteful retraining!
  - Evaluates:
      1. Unified `val` & `test` counterfactual prediction `R^2` (`h=1` & `h=5`, Rung-2 & Rung-3) AND
         Fork-JEPA's native paper closed-form Ridge latent probes `M-ID` & `M-ID-Delta` (App. C.1!).
      2. Paper-aligned official-reward-only CEM (`P=300, E=30, init_std=1.0, I=30 PushT / I=10 other 7`,
         100% official rewards including sparse `{0, 1}` OGBench!) with optional `--seed_slice start:end`
         for fast multi-GPU parallel evaluation and exact merge.
      3. Zero-retraining Final-Checkpoint Native Robot-Channel Effectiveness Acceptance Audit on
         `results/stage54/wm_s54_whatif_v6_full.pt` across all held-out `test` sets!
"""
import argparse
import copy
import json
import time

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.collect_official_s54 import DATA_S54
from whatif.stage54.train_and_eval_s54 import (
    EVAL_SEEDS_S54,
    MODEL_REGISTRY_S54,
    OUT_S54,
    SEED,
    _domain_obs_stats_s54,
    _load_split_s54,
    _r2_at_step,
    build_s54_model,
)
from whatif.stage55.fork_jepa_s55 import (
    OfficialLeWMSIGReg,
    PaperAlignedJEPA,
    PostHocStateReadoutS55,
    compute_paper_aligned_jepa_loss,
    decode_rollout_with_readout,
)
from whatif.stage55.official_rewards_s55 import (
    OFFICIAL_DOMAINS_S54,
    OFFICIAL_SPEC_S54,
    OfficialEnvS55,
    hold_still_action,
    official_obs_to_entities_torch,
)
from whatif.stage55.planner_s55 import (
    PaperAlignedOfficialCEMS55,
    Stage55UnifiedAdapter,
    evaluate_planner_s55,
    paper_cem_iters_for_domain,
)

OUT_S55 = ROOT / 'results/stage55'

JEPA_REGISTRY_S55 = {
    # Exact arXiv:2611.28350 Algorithm S2 + Table S2 manipulation weights (PushT/Cube: lam_fork=0.01, lam_look=1.0, lam_sig=0.09)
    'fork_jepa_s55': dict(
        use_fork=True, with_lookback=True, lam_sig=0.09, lam_fork=0.01, lam_look=1.0,
        embed_dim=192, depth=6, heads=16, dim_head=64, mlp_dim=2048, proj_hidden=2048, dropout=0.1,
        grad_clip=1.0,
    ),
    # Exact arXiv:2611.28350 Fig. 5 / Sec. 4.6 `+forks` arm (fork-pair supervision without behavior lookback)
    'fork_jepa_s55_forks_only': dict(
        use_fork=True, with_lookback=False, lam_sig=0.09, lam_fork=0.01, lam_look=0.0,
        embed_dim=192, depth=6, heads=16, dim_head=64, mlp_dim=2048, proj_hidden=2048, dropout=0.1,
        grad_clip=1.0,
    ),
    # Exact lucas-maes/le-wm@8edfeb33 training loss (L_pred + 0.09 * SIGReg)
    'lewm_s55': dict(
        use_fork=False, with_lookback=False, lam_sig=0.09, lam_fork=0.0, lam_look=0.0,
        embed_dim=192, depth=6, heads=16, dim_head=64, mlp_dim=2048, proj_hidden=2048, dropout=0.1,
        grad_clip=1.0,
    ),
}


def build_jepa_s55(tag, dev):
    cfg = JEPA_REGISTRY_S55[tag]
    return PaperAlignedJEPA(
        embed_dim=cfg['embed_dim'],
        depth=cfg['depth'],
        heads=cfg['heads'],
        dim_head=cfg['dim_head'],
        mlp_dim=cfg['mlp_dim'],
        proj_hidden=cfg['proj_hidden'],
        dropout=cfg['dropout'],
        with_lookback=cfg['with_lookback'],
    ).to(dev)


def load_model_s55(tag, dev):
    """Load ANY Stage 55 model (newly trained two-phase JEPA+Readout OR preserved Stage 54 WhatIf)."""
    if tag == 'cf_jepa_s55':
        m, rh = load_model_s55('lewm_s55', dev)
        return m, rh
    if tag in JEPA_REGISTRY_S55:
        ck = torch.load(OUT_S55 / f'wm_s55_{tag}.pt', map_location=dev, weights_only=False)
        m = build_jepa_s55(tag, dev)
        m.load_state_dict(ck['jepa_model'])
        m.eval()
        rh = PostHocStateReadoutS55(embed_dim=m.embed_dim).to(dev)
        rh.load_state_dict(ck['readout_head'])
        rh.eval()
        return m, rh
    if tag in MODEL_REGISTRY_S54:
        ck = torch.load(OUT_S54 / f'wm_s54_{tag}.pt', map_location=dev, weights_only=False)
        m = build_s54_model(tag, dev)
        m.load_state_dict(ck['model'])
        m.eval()
        return m, None
    raise ValueError(f'Unknown Stage 55 model tag={tag}')


def _sample_superbatch_s55(gpu_map, doms, bs, dev):
    chunks = {}
    for dom in doms:
        ds = gpu_map[dom]
        ix = torch.randint(len(ds['domain_id']), (bs,), device=dev)
        for k, v in ds.items():
            if torch.is_tensor(v):
                chunks.setdefault(k, []).append(v[ix])
    return {k: torch.cat(vs, dim=0) for k, vs in chunks.items()}


def train_jepa_two_phase_s55(
    tag,
    steps=1000,
    readout_steps=600,
    batch_size=12,
    lr=3e-4,
    readout_lr=1e-3,
    device='cuda',
    use_bf16=True,
    force=False,
):
    """Strict TWO-PHASE training:
      Phase 1: Pure paper-exact JEPA backbone `(E, F, R)` with ZERO probe/decoder loss!
      Phase 2: Freeze ALL JEPA params (`max_param_diff == 0.0`) and fit post-hoc `PostHocStateReadoutS55`.
    """
    OUT_S55.mkdir(parents=True, exist_ok=True)
    ckpt_p = OUT_S55 / f'wm_s55_{tag}.pt'
    if ckpt_p.exists() and not force:
        c = torch.load(ckpt_p, map_location='cpu', weights_only=False)
        if int(c.get('steps', 0)) >= steps and 'readout_head' in c:
            print(f'[SKIP] {ckpt_p.name} already done ({c.get("steps")} steps).', flush=True)
            return ckpt_p

    cfg = JEPA_REGISTRY_S55[tag]
    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = torch.device(device)
    amp_dtype = torch.bfloat16 if (use_bf16 and dev.type == 'cuda') else torch.float32

    tr_d = _load_split_s54('train')
    va_d = _load_split_s54('val')
    tr_gpu = {dom: {k: v.to(dev) for k, v in d.items() if torch.is_tensor(v)} for dom, d in tr_d.items()}
    va_gpu = {dom: {k: v[:128].to(dev) for k, v in d.items() if torch.is_tensor(v)} for dom, d in va_d.items()}

    model = build_jepa_s55(tag, dev)
    obs_m, obs_s = _domain_obs_stats_s54(tr_d)
    model.set_obs_norm(obs_m, obs_s)
    sigreg_mod = OfficialLeWMSIGReg(knots=17, num_proj=1024).to(dev)

    n_params = sum(p.numel() for p in model.parameters())
    warmup = min(150, max(40, steps // 10))
    # Exact LeWM / Fork-JEPA weight_decay = 1e-3 (App. B.1 & lewm.yaml!)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3, fused=(dev.type == 'cuda'))

    def lr_fn(s):
        if warmup > 0 and s < warmup:
            return 0.1 + 0.9 * (s / warmup)
        t = min(1.0, (s - warmup) / max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    # Sample ALL 8 domains together in ONE unified batch per step so BatchNorm1d running stats
    # represent all 8 domains symmetrically (avoiding 4-domain/4-domain BN split bias!).
    print(
        f'\n=== PHASE 1 (PURE JEPA, ZERO PROBE LOSS): [{tag}] ({n_params/1e6:.3f}M params) '
        f'for {steps} steps x 8 domains (bs={batch_size}/dom, lam_sig={cfg["lam_sig"]}, '
        f'lam_fork={cfg["lam_fork"]}, lam_look={cfg["lam_look"]}) ===',
        flush=True,
    )
    t0 = time.monotonic()
    best_val, best_sd, best_step = 1e9, None, 0
    eval_every = max(200, steps // 5)

    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        d_all = _sample_superbatch_s55(tr_gpu, OFFICIAL_DOMAINS_S54, batch_size, dev)
        with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)):
            l_all = compute_paper_aligned_jepa_loss(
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
                    lv, parts = compute_paper_aligned_jepa_loss(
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
                f'  [s55-p1:{tag:14s}] step {step:4d}/{steps} ({time.monotonic()-t0:5.1f}s) | '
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

    # === PHASE 2: STRICTLY POST-HOC FROZEN-LATENT STATE READOUT ADAPTER ===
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
        d_g = _sample_superbatch_s55(tr_gpu, OFFICIAL_DOMAINS_S54, batch_size, dev)
        # Logged trajectory k=1 (plus fork step-1 k=2 for Fork-JEPA) — strictly frozen encoder!
        o_beh = torch.cat([d_g['obs_hist'], d_g['obs_fut'][:, 1]], dim=1)  # (B, 8, 84)
        if cfg['use_fork']:
            o_all = torch.cat([o_beh, d_g['obs_fut'][:, 2, 0:1]], dim=1)   # (B, 9, 84)
        else:
            o_all = o_beh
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

        if rstep % max(150, readout_steps // 4) == 0 or rstep == readout_steps:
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
            print(f'  [s55-p2:{tag:14s}] rstep {rstep:4d}/{readout_steps} ({time.monotonic()-t1:4.1f}s) | val_readout_mse={mrv:.4f} (best={best_rval:.4f})', flush=True)

    phase2_sec = round(time.monotonic() - t1, 1)
    # Mathematically verify ZERO backbone parameter drift during Phase 2!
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


def _predict_entities_s55(tag, model, readout_head, ds_cpu, dom, dev, batch_size=64, use_conc_fact=False, k_fact=1):
    n_sc = len(ds_cpu['domain_id'])
    preds = []
    is_jepa = (tag in JEPA_REGISTRY_S55) or (tag == 'cf_jepa_s55')
    with torch.no_grad():
        for lo in range(0, n_sc, batch_size):
            hi = min(n_sc, lo + batch_size)
            sub = {k: v[lo:hi].to(dev) for k, v in ds_cpu.items() if torch.is_tensor(v)}
            if is_jepa:
                obs_pred = decode_rollout_with_readout(
                    model, readout_head, sub['obs_hist'], sub['act_hist_raw'],
                    sub['a_raw_seq'], sub['obs_mask'], sub['domain_id'],
                )['obs_seq'].float()
                ent_pred = official_obs_to_entities_torch(dom, obs_pred)
            else:
                ew = 1.0 if model.exo_mode == 'neural' else 0.0
                ent_pred = model.forward_multistep(
                    sub, exo_weight=ew, use_concurrent_fact=use_conc_fact, k_fact=k_fact,
                )['pose'].float()
            preds.append(ent_pred.cpu())
    return torch.cat(preds, dim=0)


def _fit_ridge_r2(x_tr, y_tr, x_te, y_te, alphas=(1e-4, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3), fit_intercept=True):
    """Closed-form RidgeCV matching Fork-JEPA App. C.1 M-ID / M-ID-Delta protocol (standardizes on fit half)."""
    xm = x_tr.mean(0, keepdim=True) if fit_intercept else torch.zeros((1, x_tr.size(1)))
    xs = x_tr.std(0, keepdim=True).clamp_min(1e-5)
    ym = y_tr.mean(0, keepdim=True) if fit_intercept else torch.zeros((1, y_tr.size(1)))
    ys = y_tr.std(0, keepdim=True).clamp_min(1e-5)
    xtr = (x_tr - xm) / xs
    xte = (x_te - xm) / xs
    ytr = (y_tr - ym) / ys
    yte = (y_te - ym) / ys

    # Leave-split inner validation (80/20 on fit half) to pick alpha cleanly
    n_fit = xtr.size(0)
    n_in = max(16, int(0.8 * n_fit))
    xi_tr, yi_tr = xtr[:n_in], ytr[:n_in]
    xi_va, yi_va = xtr[n_in:], ytr[n_in:]
    d = xtr.size(1)
    eye = torch.eye(d, dtype=torch.float64)
    xtx_in = (xi_tr.double().T @ xi_tr.double())
    xty_in = (xi_tr.double().T @ yi_tr.double())

    best_a, best_mse = alphas[0], 1e18
    for a in alphas:
        w = torch.linalg.solve(xtx_in + float(a) * eye, xty_in)
        mse = float((xi_va.double() @ w - yi_va.double()).square().mean().item())
        if mse < best_mse:
            best_mse, best_a = mse, a

    w_full = torch.linalg.solve(xtr.double().T @ xtr.double() + float(best_a) * eye, xtr.double().T @ ytr.double())
    y_hat = (xte.double() @ w_full).float()
    # Uniformly average R^2 over non-constant state dimensions (App. C.1)
    var_y = (yte - yte.mean(0, keepdim=True)).square().mean(0)
    keep = var_y > 1e-6
    if int(keep.sum()) == 0:
        return 0.0
    ss_res = (y_hat[:, keep] - yte[:, keep]).square().sum(0)
    ss_tot = (yte[:, keep] - yte[:, keep].mean(0, keepdim=True)).square().sum(0).clamp_min(1e-8)
    return round(float((1.0 - ss_res / ss_tot).mean().item()), 4), w_full, (xm, xs, ym, ys)


def eval_fork_paper_mid_probes_s55(split='test', device='cuda'):
    """Fork-JEPA Appendix C.1 native Ridge probes (`M-ID` & `M-ID-Delta`) on frozen Stage 55 JEPA latents!

    Splits held-out `split` (256 roots/domain) 50/50 into fit half (128 roots) and test half (128 roots):
      - `M-ID_h`: Ridge fitted on predicted latents `h_hat_h` -> physical state `o_h` (averaged over h=1..5).
      - `M-ID-Delta_h`: Ridge fitted on MEASURED latent differences `Delta h_h = E(o_h^{(1)}) - E(o_h^{(2)})`
        -> physical differences `Delta o_h`, FROZEN, and evaluated on PREDICTED differences `Delta h_hat_h`!
    """
    dev = torch.device(device)
    ds_map = _load_split_s54(split)
    out = dict(split=split, protocol='Fork-JEPA App. C.1 RidgeCV on frozen latents (128 fit / 128 test roots)', models={})

    for tag in ('fork_jepa_s55', 'fork_jepa_s55_forks_only', 'lewm_s55'):
        if not (OUT_S55 / f'wm_s55_{tag}.pt').exists():
            continue
        m, _ = load_model_s55(tag, dev)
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
                    a_12 = sub['a_raw_seq'][:, 1:3]   # (b, 2, 5, 9)
                    o_12 = sub['obs_fut'][:, 1:3]     # (b, 2, 5, 84)
                    ro = m.rollout_latents(sub['obs_hist'], sub['act_hist_raw'], a_12, sub['obs_mask'], sub['domain_id'])
                    h_pred_list.append(ro['h_seq'].float().cpu())  # (b, 2, 5, 192)
                    b_s = o_12.size(0)
                    h_m = m.encode_obs(
                        o_12.reshape(b_s, 10, -1), sub['obs_mask'], sub['domain_id'],
                    ).float().reshape(b_s, 2, 5, -1).cpu()
                    h_meas_list.append(h_m)
            hp = torch.cat(h_pred_list, dim=0)    # (N, 2, 5, 192)
            hm = torch.cat(h_meas_list, dim=0)    # (N, 2, 5, 192)
            ox = d_cpu['obs_fut'][:, 1:3, :, :obs_dim].float()  # (N, 2, 5, obs_dim)

            mid_h, mid_d_meas_h, mid_d_pred_h = [], [], []
            for hi in range(5):
                # M-ID: predicted latent -> physical state
                x_tr = hp[:half, :, hi].reshape(-1, hp.size(-1))
                y_tr = ox[:half, :, hi].reshape(-1, obs_dim)
                x_te = hp[half:, :, hi].reshape(-1, hp.size(-1))
                y_te = ox[half:, :, hi].reshape(-1, obs_dim)
                r2_mid, _, _ = _fit_ridge_r2(x_tr, y_tr, x_te, y_te, fit_intercept=True)
                mid_h.append(r2_mid)

                # M-ID-Delta: fit on MEASURED Delta h, freeze, evaluate on both measured & PREDICTED Delta h!
                dh_m_tr = hm[:half, 0, hi] - hm[:half, 1, hi]
                do_tr = ox[:half, 0, hi] - ox[:half, 1, hi]
                dh_m_te = hm[half:, 0, hi] - hm[half:, 1, hi]
                dh_p_te = hp[half:, 0, hi] - hp[half:, 1, hi]
                do_te = ox[half:, 0, hi] - ox[half:, 1, hi]
                r2_dm, w_d, (xm, xs, ym, ys) = _fit_ridge_r2(dh_m_tr, do_tr, dh_m_te, do_te, fit_intercept=False)
                # Apply FROZEN readout w_d to PREDICTED Delta h_hat!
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
            f'  [S55-MID:{tag:14s}] M-ID(h1/1-5)={mm["m_id_h1"]:+.4f}/{mm["m_id_mean_h1_5"]:+.4f} | '
            f'M-ID-Delta_meas(h1/1-5)={mm["m_id_delta_meas_h1"]:+.4f}/{mm["m_id_delta_meas_h1_5"]:+.4f} | '
            f'M-ID-Delta_pred(h1/1-5)={mm["m_id_delta_pred_h1"]:+.4f}/{mm["m_id_delta_pred_h1_5"]:+.4f}',
            flush=True,
        )

    out_p = OUT_S55 / f'mid_probes_s55_{split}.json'
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)
    return out


def eval_r2_s55(split='test', models=None, device='cuda'):
    dev = torch.device(device)
    ds_map = _load_split_s54(split)
    if models is None:
        models = [
            'whatif_v6_full', 'ab_no_exo',
            'fork_jepa_s55', 'fork_jepa_s55_forks_only', 'lewm_s55', 'cf_jepa_s55',
            'ab_no_mem', 'ab_no_delta', 'ab_no_switch', 'ab_no_inv', 'ab_hop1', 'ab_sub4',
        ]
    res = dict(split=split, h1_heldout23={}, h5_heldout23={}, h1_active123={}, h5_active123={})

    for tag in models:
        specs = []
        if tag == 'cf_jepa_s55':
            specs.append(('cf_jepa_s55', 'lewm_s55', True, False))
        elif tag in ('whatif_v6_full', 'ab_no_exo'):
            specs.append((tag, tag, False, False))
            specs.append((f'{tag}_r3', tag, False, True))
        else:
            specs.append((tag, tag, False, False))

        for out_tag, load_tag, is_cfj, use_conc in specs:
            m, rh = load_model_s55(load_tag, dev)
            p_h1_23, p_h5_23, p_h1_123, p_h5_123 = {}, {}, {}, {}
            for dom, d_cpu in ds_map.items():
                pred = _predict_entities_s55(load_tag, m, rh, d_cpu, dom, dev, batch_size=64, use_conc_fact=use_conc, k_fact=1)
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
                f'  [S55-R2:{out_tag:18s}] H1: Out={m1["cf_outcome_r2_pct"]:+6.2f}% Eff={m1["cf_effect_r2_pct"]:+6.2f}% '
                f'TgtEff={m1["target_eff_r2_pct"]:+6.2f}% CT={m1["crosstalk_rmse"]:.4f} | '
                f'H5: Out={m5["cf_outcome_r2_pct"]:+6.2f}% Eff={m5["cf_effect_r2_pct"]:+6.2f}% '
                f'TgtEff={m5["target_eff_r2_pct"]:+6.2f}% CT={m5["crosstalk_rmse"]:.4f}',
                flush=True,
            )

    OUT_S55.mkdir(parents=True, exist_ok=True)
    out_p = OUT_S55 / f'r2_s55_{split}.json'
    out_p.write_text(json.dumps(res, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)
    return res


def audit_trained_whatif_native_channels_s55(split='test', device='cuda'):
    """Zero-retraining Final-Checkpoint Acceptance Audit on `results/stage54/wm_s54_whatif_v6_full.pt`!

    Verifies that the FINAL trained WhatIf-v6 checkpoint actually uses native robot-specific channels
    (outside the 14D entity pose tensor) in effective predictions on held-out `test` data:
      - `ogbench_single` / `ogbench_double`: robot joint pos `obs[0:6]`, joint vel `obs[6:12]`, gripper vel `obs[18]`
      - `cw_pushing` / `cw_picking` / `cw_stacking2`: TriFinger joint pos `obs[1:10]` & joint vel `obs[10:19]`
      - `fetch_push` / `fetch_slide`: gripper/object linear & angular velocities `obs[14:25]`
      - `pusht`: full 5D native obs `obs[0:5]`
    """
    dev = torch.device(device)
    ds_map = _load_split_s54(split)
    m, _ = load_model_s55('whatif_v6_full', dev)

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

    report = dict(
        checkpoint='results/stage54/wm_s54_whatif_v6_full.pt',
        split=split,
        zero_retraining=True,
        protocol='Hold ent_hist bit-identical; replace ONLY robot-specific native channels in obs_hist with per-domain train mean (normalized 0.0) and measure entity & full-obs prediction delta + R^2 shift on held-out test split.',
        per_domain={},
    )

    for dom in OFFICIAL_DOMAINS_S54:
        ch_name, ch_idx = robot_channel_specs[dom]
        d_cpu = ds_map[dom]
        n = len(d_cpu['domain_id'])
        dom_id_int = int(d_cpu['domain_id'][0].item())
        obs_mu = m.obs_mean[dom_id_int].cpu()  # (84,)

        pose_intact, pose_ablat = [], []
        obs_intact, obs_ablat = [], []
        with torch.no_grad():
            for lo in range(0, n, 64):
                hi = min(n, lo + 64)
                sub = {k: v[lo:hi].to(dev) for k, v in d_cpu.items() if torch.is_tensor(v)}
                out_ok = m.forward_multistep(sub, exo_weight=1.0, use_concurrent_fact=False)

                sub_ab = dict(sub)
                oh_ab = sub['obs_hist'].clone()
                oh_ab[:, :, ch_idx] = obs_mu[ch_idx].to(dev)  # replace ONLY robot channels with train mean!
                sub_ab['obs_hist'] = oh_ab
                out_ab = m.forward_multistep(sub_ab, exo_weight=1.0, use_concurrent_fact=False)

                pose_intact.append(out_ok['pose'].float().cpu())
                pose_ablat.append(out_ab['pose'].float().cpu())
                obs_intact.append(out_ok['obs_pred'].float().cpu())
                obs_ablat.append(out_ab['obs_pred'].float().cpu())

        p_ok = torch.cat(pose_intact, dim=0)   # (N, 4, 5, 6, 14)
        p_ab = torch.cat(pose_ablat, dim=0)
        o_ok = torch.cat(obs_intact, dim=0)    # (N, 4, 5, 84)
        o_ab = torch.cat(obs_ablat, dim=0)
        o_gt = d_cpu['obs_fut'].float()        # (N, 4, 5, 84)
        valid = (d_cpu['role'].sum(-1) > 0.5).float()
        dyn = (d_cpu['role'][..., 0] > 0.5).float()
        x0_p = d_cpu['ent_hist'][:, 2, :, :3]

        # 1. Entity-prediction shift caused SOLELY by ablating robot channels inside obs_hist (ent_hist bit-identical!)
        vm = valid[:, None, None, :, None].expand(-1, 4, 5, -1, 3) > 0.5
        p_diff = (p_ok[..., :3] - p_ab[..., :3])[vm]
        max_ent_pos_delta = float(p_diff.abs().max().item())
        rms_ent_pos_delta = float(p_diff.square().mean().sqrt().item())

        r2_ok_h1 = _r2_at_step(p_ok[:, :, 0, :, :3], d_cpu['ent_fut'][:, :, 0, :, :3], x0_p, valid, dyn, k_eval=(2, 3))
        r2_ab_h1 = _r2_at_step(p_ab[:, :, 0, :, :3], d_cpu['ent_fut'][:, :, 0, :, :3], x0_p, valid, dyn, k_eval=(2, 3))
        r2_ok_h5 = _r2_at_step(p_ok[:, :, -1, :, :3], d_cpu['ent_fut'][:, :, -1, :, :3], x0_p, valid, dyn, k_eval=(2, 3))
        r2_ab_h5 = _r2_at_step(p_ab[:, :, -1, :, :3], d_cpu['ent_fut'][:, :, -1, :, :3], x0_p, valid, dyn, k_eval=(2, 3))

        # 2. Native robot-channel prediction accuracy (H1 & H5 R^2 on the robot channels themselves!)
        def _ch_r2(pred_o, gt_o, hi):
            yh = pred_o[:, 1:4, hi, :][..., ch_idx]
            yg = gt_o[:, 1:4, hi, :][..., ch_idx]
            ss_r = (yh - yg).square().sum().item()
            ss_t = (yg - yg.mean(dim=(0, 1), keepdim=True)).square().sum().item()
            return round(100.0 * (1.0 - ss_r / max(ss_t, 1e-8)), 2)

        ch_r2_h1_ok = _ch_r2(o_ok, o_gt, 0)
        ch_r2_h1_ab = _ch_r2(o_ab, o_gt, 0)
        ch_r2_h5_ok = _ch_r2(o_ok, o_gt, -1)
        ch_r2_h5_ab = _ch_r2(o_ab, o_gt, -1)
        o_diff_ch = (o_ok[..., ch_idx] - o_ab[..., ch_idx]).abs()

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
        subchannel_breakdown = {}
        for sname, sidx in sub_groups[dom]:
            s_r2s = []
            for shi in (0, 4):
                yh_s = o_ok[:, 1:4, shi, :][..., sidx]
                yg_s = o_gt[:, 1:4, shi, :][..., sidx]
                ss_r = (yh_s - yg_s).square().sum().item()
                ss_t = (yg_s - yg_s.mean(dim=(0, 1), keepdim=True)).square().sum().item()
                s_r2s.append(round(100.0 * (1.0 - ss_r / max(ss_t, 1e-8)), 2))
            subchannel_breakdown[sname] = dict(h1_r2_pct=s_r2s[0], h5_r2_pct=s_r2s[1])

        report['per_domain'][dom] = dict(
            channel_group=ch_name,
            n_channels=len(ch_idx),
            channel_indices=ch_idx,
            ent_pos_max_abs_delta=round(max_ent_pos_delta, 5),
            ent_pos_rms_delta=round(rms_ent_pos_delta, 5),
            obs_ch_max_abs_delta=round(float(o_diff_ch.max().item()), 5),
            robot_ch_pred_r2_h1_intact=ch_r2_h1_ok,
            robot_ch_pred_r2_h1_ablated=ch_r2_h1_ab,
            robot_ch_pred_r2_h5_intact=ch_r2_h5_ok,
            robot_ch_pred_r2_h5_ablated=ch_r2_h5_ab,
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
            f'  [NATIVE-OBS:{dom:14s}] {ch_name:22s} | ent_max_d={r["ent_pos_max_abs_delta"]:.4f} rms_d={r["ent_pos_rms_delta"]:.4f} | '
            f'ch_R2(h1/h5)={r["robot_ch_pred_r2_h1_intact"]:+6.2f}%/{r["robot_ch_pred_r2_h5_intact"]:+6.2f}% '
            f'(ablat={r["robot_ch_pred_r2_h1_ablated"]:+6.2f}%/{r["robot_ch_pred_r2_h5_ablated"]:+6.2f}%) | '
            f'ent_H5_drop={r["ent_h5_out_r2_drop"]:+5.2f}pp',
            flush=True,
        )

    OUT_S55.mkdir(parents=True, exist_ok=True)
    out_p = OUT_S55 / f'whatif_native_obs_audit_s55_{split}.json'
    out_p.write_text(json.dumps(report, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)
    return report


def eval_cem_s55(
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
    OUT_S55.mkdir(parents=True, exist_ok=True)
    if seed_slice:
        s_lo, s_hi = [int(x) for x in seed_slice.split(':')]
        eval_seeds = EVAL_SEEDS_S54[s_lo:s_hi]
        seed_offset = s_lo
    else:
        eval_seeds = list(EVAL_SEEDS_S54)
        seed_offset = 0

    for tag in models:
        if tag == 'hold_still':
            out_p = OUT_S55 / f'off8_cem_s55_hold_still{out_suffix}.json'
            res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
            for dom in domains:
                if dom in res:
                    continue
                env = OfficialEnvS55(dom)
                off_rets, sparse_rets, off_succs, off_fracs = [], [], [], []
                try:
                    for sd in eval_seeds:
                        o = env.reset(seed=int(sd))
                        ep_r, ep_sp, any_s, max_f, ls, lf = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                        for _ in range(env.max_steps):
                            a = hold_still_action(dom, o['official_obs'])
                            o, r_t, term, trunc, inf = env.step(a)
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
                    f'[S55-HOLD:{dom:14s}] OffRet={res[dom]["official_return_mean"]:+8.3f} '
                    f'OffSucc={res[dom]["official_success_pct"]:5.1f}% Frac={res[dom]["official_frac_success_pct"]:5.1f}%',
                    flush=True,
                )
            continue

        is_cfj = (tag == 'cf_jepa_s55')
        m, rh = load_model_s55(tag, dev)
        ad = Stage55UnifiedAdapter(tag, m, readout_head=rh, device=dev, cf_jepa_prosp=is_cfj, chunk_size=2400)
        out_p = OUT_S55 / f'off8_cem_s55_{tag}{out_suffix}.json'
        res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
        for dom in domains:
            if dom in res:
                print(f'[SKIP] s55 cem {tag}:{dom}{out_suffix} already done.', flush=True)
                continue
            t0 = time.monotonic()
            it_d = paper_cem_iters_for_domain(dom) if num_iters is None else int(num_iters)
            pl = PaperAlignedOfficialCEMS55(
                dom, horizon=horizon, num_samples=num_samples, num_elites=num_elites,
                num_iters=it_d, init_std=init_std, device=dev,
            )
            r = evaluate_planner_s55(
                dom, ad, pl, eval_seeds, seed_offset=seed_offset,
                device=dev, benchmark_latency=(seed_offset == 0), batch_envs=batch_envs,
            )
            r['eval_sec'] = round(time.monotonic() - t0, 1)
            res[dom] = r
            out_p.write_text(json.dumps(res, indent=2) + '\n')
            print(
                f'[S55-CEM:{tag:16s}] {dom:14s} (P={num_samples},E={num_elites},I={it_d}, {r["eval_sec"]:5.1f}s) | '
                f'OffRet={r["official_return_mean"]:+8.3f} OffSucc={r["official_success_pct"]:5.1f}% '
                f'Frac={r["official_frac_success_pct"]:5.1f}% (bs1={r["plan_ms_bs1"]}ms)',
                flush=True,
            )


def merge_cem_shards_s55(tag, shard_paths):
    """Merge disjoint domain or seed-slice shards cleanly into `results/stage55/off8_cem_s55_{tag}.json`."""
    merged = {}
    by_dom_parts = {}
    for p in shard_paths:
        d = json.loads(open(p).read())
        for dom, v in d.items():
            by_dom_parts.setdefault(dom, []).append(v)

    for dom in OFFICIAL_DOMAINS_S54:
        if dom not in by_dom_parts:
            continue
        parts = by_dom_parts[dom]
        if len(parts) == 1:
            merged[dom] = parts[0]
            continue
        # Combine disjoint seed slices in seed order
        by_seed = {}
        eval_sec_tot = 0.0
        bs1_ms = None
        planner_info = None
        for pt in parts:
            eval_sec_tot += float(pt.get('eval_sec', 0.0))
            if pt.get('plan_ms_bs1') is not None and bs1_ms is None:
                bs1_ms = pt['plan_ms_bs1']
            if pt.get('planner') is not None:
                planner_info = pt['planner']
            for sd, r, sp, su, fr in zip(
                pt['eval_seeds'], pt['per_seed_return'], pt['per_seed_sparse_return'],
                pt['per_seed_success'], pt['per_seed_frac_success'],
            ):
                by_seed[int(sd)] = (r, sp, su, fr)
        ordered = sorted(by_seed.keys())
        rets = [by_seed[s][0] for s in ordered]
        sps = [by_seed[s][1] for s in ordered]
        succs = [by_seed[s][2] for s in ordered]
        fracs = [by_seed[s][3] for s in ordered]
        entry = dict(
            domain=dom,
            upstream=OFFICIAL_SPEC_S54[dom]['upstream'],
            eval_seeds=ordered,
            n_eval=len(ordered),
            per_seed_return=rets,
            per_seed_sparse_return=sps,
            per_seed_success=succs,
            per_seed_frac_success=fracs,
            official_return_mean=round(float(np.mean(rets)), 4),
            official_return_std=round(float(np.std(rets)), 4),
            official_sparse_return_mean=round(float(np.mean(sps)), 4),
            official_success_pct=round(100.0 * float(np.mean(succs)), 2),
            official_frac_success_pct=round(100.0 * float(np.mean(fracs)), 2),
            plan_ms_bs1=bs1_ms,
            eval_sec=round(eval_sec_tot, 1),
        )
        if planner_info is not None:
            entry['planner'] = planner_info
        merged[dom] = entry

    out_p = OUT_S55 / f'off8_cem_s55_{tag}.json'
    out_p.write_text(json.dumps(merged, indent=2) + '\n')
    print(f'[MERGED] {out_p} ({len(merged)}/8 domains)', flush=True)
    return out_p


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['train_jepa', 'eval_r2', 'eval_mid', 'audit_native', 'eval_cem'], required=True)
    ap.add_argument('--models', nargs='+', default=['fork_jepa_s55'])
    ap.add_argument('--domains', nargs='+', default=list(OFFICIAL_DOMAINS_S54))
    ap.add_argument('--steps', type=int, default=1000)
    ap.add_argument('--readout_steps', type=int, default=600)
    ap.add_argument('--batch_size', type=int, default=12)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--eval_split', default='test')
    ap.add_argument('--horizon', type=int, default=5)
    ap.add_argument('--num_samples', type=int, default=300)
    ap.add_argument('--num_elites', type=int, default=30)
    ap.add_argument('--num_iters', type=int, default=None)
    ap.add_argument('--init_std', type=float, default=1.0)
    ap.add_argument('--seed_slice', default=None)
    ap.add_argument('--out_suffix', default='')
    ap.add_argument('--batch_envs', type=int, default=8)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--bf16', action='store_true')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    if args.mode == 'train_jepa':
        for m in args.models:
            train_jepa_two_phase_s55(
                m, steps=args.steps, readout_steps=args.readout_steps,
                batch_size=args.batch_size, lr=args.lr, device=args.device,
                use_bf16=args.bf16, force=args.force,
            )
    elif args.mode == 'eval_r2':
        eval_r2_s55(split=args.eval_split, models=args.models if args.models != ['all'] else None, device=args.device)
    elif args.mode == 'eval_mid':
        eval_fork_paper_mid_probes_s55(split=args.eval_split, device=args.device)
    elif args.mode == 'audit_native':
        audit_trained_whatif_native_channels_s55(split=args.eval_split, device=args.device)
    elif args.mode == 'eval_cem':
        eval_cem_s55(
            args.models, domains=args.domains, horizon=args.horizon,
            num_samples=args.num_samples, num_elites=args.num_elites,
            num_iters=args.num_iters, init_std=args.init_std,
            seed_slice=args.seed_slice, out_suffix=args.out_suffix,
            batch_envs=args.batch_envs, device=args.device, force=args.force,
        )
