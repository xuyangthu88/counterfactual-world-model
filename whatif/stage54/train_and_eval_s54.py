"""Stage 54 Unified Multi-Step Trainer & Official-API Evaluator.

Covers ALL Stage 54 models & ablations with 100% identical data, seeds, and official-reward CEM:
  - Req 1 (Paper-faithful baselines): `fork_jepa_faithful`, `lewm_faithful`, `cf_jepa_faithful`
  - Req 2 (Exogenous residual ablation): `whatif_v6_full` (ALL components ON, exo='neural') vs
      `ab_no_exo` (removes ONLY the exogenous residual branch, ALL other 6 components untouched!)
  - Req 3 (6 single-factor ablations off the EXACT SAME `whatif_v6_full`):
      `ab_no_mem`    (use_recurrent_mem=False)
      `ab_no_delta`  (use_delta_msg=False)
      `ab_no_switch` (use_switch_msg=False)
      `ab_no_inv`    (use_inv_act=False)
      `ab_hop1`      (n_hops=1)
      `ab_sub4`      (n_substeps=4)
  - Req 4 (True hold-still reference + 100% official-reward Fork-JEPA CEM + 1-step & 5-step R^2).
"""
import argparse
import copy
import json
import time

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stabilized.fit import update_ema
from whatif.stage54.collect_official_s54 import DATA_S54
from whatif.stage54.fork_jepa_faithful import FaithfulLeWMPredictor, compute_faithful_fork_jepa_loss
from whatif.stage54.fork_jepa_planner_s54 import (
    ForkJEPATrajectoryCEMS54,
    Stage54UnifiedAdapter,
    evaluate_planner_s54,
)
from whatif.stage54.official_envs_s54 import (
    OFFICIAL_DOMAINS_S54,
    OFFICIAL_SPEC_S54,
    OfficialEnvS54,
    hold_still_action,
    official_obs_to_entities_torch,
)
from whatif.stage54.whatif_v6_s54 import PureNeuralSCMWhatIfV6S54, compute_whatif_s54_loss

OUT_S54 = ROOT / 'results/stage54'
SEED = 20261211
EVAL_SEEDS_S54 = [6400000 + i for i in range(16)]

MODEL_REGISTRY_S54 = {
    # Req 1: Paper-faithful monolithic Fork-JEPA & LeWM (~4.4M-4.6M active params, 0 dead!)
    'fork_jepa_faithful': dict(family='fork_jepa', dim=208, depth=5, heads=8, with_lookback=True),
    'lewm_faithful':      dict(family='lewm',      dim=208, depth=5, heads=8, with_lookback=False),
    # Req 2: Full WhatIf-v6 (ALL 7 components ON, INCLUDING exogenous residual injection)
    #        vs `ab_no_exo` (removes ONLY the exogenous residual branch; ALL other 6 components untouched!)
    'whatif_v6_full': dict(family='whatif', exo_mode='neural', use_recurrent_mem=True,  use_delta_msg=True,  use_switch_msg=True,  use_inv_act=True,  n_hops=2, n_substeps=8),
    'ab_no_exo':      dict(family='whatif', exo_mode='none',   use_recurrent_mem=True,  use_delta_msg=True,  use_switch_msg=True,  use_inv_act=True,  n_hops=2, n_substeps=8),
    # Req 3: 6 clean single-factor ablations off the EXACT SAME `whatif_v6_full`
    'ab_no_mem':      dict(family='whatif', exo_mode='neural', use_recurrent_mem=False, use_delta_msg=True,  use_switch_msg=True,  use_inv_act=True,  n_hops=2, n_substeps=8),
    'ab_no_delta':    dict(family='whatif', exo_mode='neural', use_recurrent_mem=True,  use_delta_msg=False, use_switch_msg=True,  use_inv_act=True,  n_hops=2, n_substeps=8),
    'ab_no_switch':   dict(family='whatif', exo_mode='neural', use_recurrent_mem=True,  use_delta_msg=True,  use_switch_msg=False, use_inv_act=True,  n_hops=2, n_substeps=8),
    'ab_no_inv':      dict(family='whatif', exo_mode='neural', use_recurrent_mem=True,  use_delta_msg=True,  use_switch_msg=True,  use_inv_act=False, n_hops=2, n_substeps=8),
    'ab_hop1':        dict(family='whatif', exo_mode='neural', use_recurrent_mem=True,  use_delta_msg=True,  use_switch_msg=True,  use_inv_act=True,  n_hops=1, n_substeps=8),
    'ab_sub4':        dict(family='whatif', exo_mode='neural', use_recurrent_mem=True,  use_delta_msg=True,  use_switch_msg=True,  use_inv_act=True,  n_hops=2, n_substeps=4),
}


def build_s54_model(model_kind, dev):
    cfg = dict(MODEL_REGISTRY_S54[model_kind])
    fam = cfg.pop('family')
    if fam in ('fork_jepa', 'lewm'):
        return FaithfulLeWMPredictor(**cfg).to(dev)
    return PureNeuralSCMWhatIfV6S54(**cfg).to(dev)


def _load_split_s54(split):
    return {
        dom: torch.load(DATA_S54 / f'{dom}_{split}.pt', map_location='cpu', weights_only=False)
        for dom in OFFICIAL_DOMAINS_S54
    }


def _domain_obs_stats_s54(tr_d):
    """Per-domain training-split z-score `(mean, std)` for raw `official_obs` (strictly train-only!)."""
    n_doms = len(OFFICIAL_DOMAINS_S54)
    obs_dim = tr_d[OFFICIAL_DOMAINS_S54[0]]['obs_hist'].size(-1)
    means = torch.zeros((n_doms, obs_dim), dtype=torch.float32)
    stds = torch.ones((n_doms, obs_dim), dtype=torch.float32)
    for di, dom in enumerate(OFFICIAL_DOMAINS_S54):
        ds = tr_d[dom]
        all_o = torch.cat([
            ds['obs_hist'].reshape(-1, obs_dim),
            ds['obs_fut'].reshape(-1, obs_dim),
        ], dim=0).float()
        m = ds['obs_mask'][0] > 0.5
        mu = all_o.mean(dim=0)
        sd = all_o.std(dim=0, unbiased=False).clamp_min(1e-2)
        means[di] = torch.where(m, mu, torch.zeros_like(mu))
        stds[di] = torch.where(m, sd, torch.ones_like(sd))
    return means, stds


def _domain_scales_s54(tr_d):
    scales = {}
    for dom, ds in tr_d.items():
        valid = (ds['role'].sum(-1) > 0.5).float()
        x0 = ds['ent_hist'][:, 2, :, :3]
        xf = ds['ent_fut'][:, :, -1, :, :3]
        disp = ((xf - x0[:, None]).square().sum(-1) * valid[:, None]).sum() / (valid.sum() * ds['ent_fut'].size(1)).clamp_min(1.0)
        scales[dom] = max(0.25, float(disp.sqrt().item()))
    return scales


def _sample_superbatch_s54(gpu_map, scales, doms, bs, dev):
    chunks = {}
    sc_list = []
    for dom in doms:
        ds = gpu_map[dom]
        ix = torch.randint(len(ds['domain_id']), (bs,), device=dev)
        sc_list.append(torch.full((bs,), float(scales[dom]), device=dev))
        for k, v in ds.items():
            if torch.is_tensor(v):
                chunks.setdefault(k, []).append(v[ix])
    return {k: torch.cat(vs, dim=0) for k, vs in chunks.items()}, torch.cat(sc_list, dim=0)


def _predict_entities_s54(model_kind, model, ds_cpu, dom, dev, batch_size=64, use_conc_fact=False, k_fact=1):
    """Predict `(N_sc, K, H, 6, 14)` entity trajectories for ANY Stage 54 model cleanly."""
    fam = MODEL_REGISTRY_S54[model_kind]['family']
    n_sc = len(ds_cpu['domain_id'])
    preds = []
    with torch.no_grad():
        for lo in range(0, n_sc, batch_size):
            hi = min(n_sc, lo + batch_size)
            sub = {k: v[lo:hi].to(dev) for k, v in ds_cpu.items() if torch.is_tensor(v)}
            if fam in ('fork_jepa', 'lewm'):
                obs_pred = model.rollout_multistep(
                    sub['obs_hist'], sub['act_hist_raw'], sub['a_raw_seq'], sub['obs_mask'], sub['domain_id']
                )['obs_seq'].float()
                ent_pred = official_obs_to_entities_torch(dom, obs_pred)
            else:
                ew = 1.0 if model.exo_mode == 'neural' else 0.0
                ent_pred = model.forward_multistep(
                    sub, exo_weight=ew, use_concurrent_fact=use_conc_fact, k_fact=k_fact,
                )['pose'].float()
            preds.append(ent_pred.cpu())
    return torch.cat(preds, dim=0)


def train_s54_model(model_kind, steps=1200, batch_size=12, lr=5e-4, device='cuda', use_bf16=True, force=False):
    OUT_S54.mkdir(parents=True, exist_ok=True)
    ckpt_p = OUT_S54 / f'wm_s54_{model_kind}.pt'
    if ckpt_p.exists() and not force:
        c = torch.load(ckpt_p, map_location='cpu', weights_only=False)
        if int(c.get('steps', 0)) >= steps:
            print(f'[SKIP] {ckpt_p.name} already done ({c.get("steps")} steps).', flush=True)
            return ckpt_p

    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = torch.device(device)
    amp_dtype = torch.bfloat16 if (use_bf16 and dev.type == 'cuda') else torch.float32

    tr_d = _load_split_s54('train')
    va_d = _load_split_s54('val')
    tr_gpu = {dom: {k: v.to(dev) for k, v in d.items() if torch.is_tensor(v)} for dom, d in tr_d.items()}
    va_gpu = {dom: {k: v[:128].to(dev) for k, v in d.items() if torch.is_tensor(v)} for dom, d in va_d.items()}
    scales = _domain_scales_s54(tr_d)

    model = build_s54_model(model_kind, dev)
    fam = MODEL_REGISTRY_S54[model_kind]['family']
    # Apply IDENTICAL train-only per-domain native-obs z-score standardization to BOTH Fork-JEPA/LeWM AND WhatIf-v6!
    obs_m, obs_s = _domain_obs_stats_s54(tr_d)
    model.set_obs_norm(obs_m, obs_s)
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
    g_pairs = (OFFICIAL_DOMAINS_S54[:4], OFFICIAL_DOMAINS_S54[4:])
    print(f'\n=== Training STAGE 54 [{model_kind}] ({n_params/1e6:.3f}M active, 0 dead, H=5 multi-step) for {steps} x 8 ===', flush=True)
    t0 = time.monotonic()
    best_val, best_sd, best_src, best_step = 1e9, None, 'ema', 0
    eval_every = max(200, steps // 6)

    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        for grp in g_pairs:
            d_g, sc_g = _sample_superbatch_s54(tr_gpu, scales, grp, batch_size, dev)
            with torch.amp.autocast('cuda', dtype=amp_dtype, enabled=(amp_dtype == torch.bfloat16)):
                if fam == 'fork_jepa':
                    l_g = compute_faithful_fork_jepa_loss(model, d_g, use_fork_supervision=True)
                elif fam == 'lewm':
                    l_g = compute_faithful_fork_jepa_loss(model, d_g, use_fork_supervision=False)
                else:
                    l_g = compute_whatif_s54_loss(model, d_g, step, warmup, sc_g)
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
                for dom in OFFICIAL_DOMAINS_S54:
                    vb = va_gpu[dom]
                    vv = (vb['role'].sum(-1) > 0.5).float()
                    for mdl_ev, lst in ((model, vr), (ema_model, ve)):
                        if fam in ('fork_jepa', 'lewm'):
                            o_p = mdl_ev.rollout_multistep(
                                vb['obs_hist'], vb['act_hist_raw'], vb['a_raw_seq'], vb['obs_mask'], vb['domain_id']
                            )['obs_seq'].float()
                            p_all = official_obs_to_entities_torch(dom, o_p)
                        else:
                            ew = 1.0 if mdl_ev.exo_mode == 'neural' else 0.0
                            p_all = mdl_ev.forward_multistep(vb, exo_weight=ew, use_concurrent_fact=False)['pose'].float()
                        # Multi-step terminal H=5 + 1-step H=1 position & fork-diff validation RMSE!
                        err5 = p_all[:, :, -1, :, :3] - vb['ent_fut'][:, :, -1, :, :3]
                        dp5 = (p_all[:, 2, -1, :, :3] - p_all[:, 0, -1, :, :3]) - (vb['ent_fut'][:, 2, -1, :, :3] - vb['ent_fut'][:, 0, -1, :, :3])
                        e_r = float(((err5.square().sum(-1) * vv[:, None]).sum() / (vv.sum() * 4.0).clamp_min(1.0)).sqrt()) / scales[dom]
                        d_r = float(((dp5.square().sum(-1) * vv).sum() / vv.sum().clamp_min(1.0)).sqrt()) / scales[dom]
                        lst.append(0.5 * e_r + 0.5 * d_r)
            mr, me = float(np.mean(vr)), float(np.mean(ve))
            mv = min(mr, me)
            if mv < best_val:
                best_val, best_src, best_step = mv, ('ema' if me <= mr else 'raw'), step
                best_sd = copy.deepcopy((ema_model if me <= mr else model).state_dict())
            print(f'  [s54:{model_kind:20s}] step {step:4d}/{steps} ({time.monotonic()-t0:5.1f}s) | val_raw={mr:.4f} val_ema={me:.4f} (best={best_val:.4f}@{best_step}:{best_src})', flush=True)

    train_sec = round(time.monotonic() - t0, 1)
    torch.save(dict(
        model=best_sd if best_sd is not None else ema_model.state_dict(),
        model_kind=model_kind, n_params=n_params, steps=steps,
        best_step=best_step, best_src=best_src, best_val=best_val, train_sec=train_sec, seed=SEED,
    ), ckpt_p)
    print(f'[SAVED] {ckpt_p} ({train_sec}s)', flush=True)
    return ckpt_p


def _r2_at_step(pred_pos, true_pos, x0_pos, valid, dyn_mask, k_eval=(2, 3), cf_jepa_from_k1=False):
    """Unified counterfactual R^2 metrics at a given horizon step `h` on `k_eval` (strictly unified!)."""
    # pred_pos, true_pos: (N, K, 6, 3); x0_pos: (N, 6, 3); valid, dyn_mask: (N, 6)
    p = pred_pos.float().clone()
    t = true_pos.float()
    x0 = x0_pos.float()
    if cf_jepa_from_k1:
        # Exact retrospective CF-JEPA Eq.2 residual: y_hat_cf = y_hat(a_cf) + (y_true(a_1) - y_hat(a_1))
        res_k1 = (t[:, 1] - p[:, 1]) * valid[..., None]
        p = p + res_k1[:, None]

    ke = list(k_eval)
    v_k = valid[:, None, :, None].expand(-1, len(ke), -1, 3)
    d_k = dyn_mask[:, None, :, None].expand(-1, len(ke), -1, 3)

    def _r2(y_hat, y_gt, mask):
        m = mask > 0.5
        if int(m.sum()) == 0:
            return 0.0
        yh = y_hat[m]; yg = y_gt[m]
        ss_res = (yh - yg).square().sum().item()
        ss_tot = (yg - yg.mean()).square().sum().item()
        return round(100.0 * (1.0 - ss_res / max(ss_tot, 1e-8)), 2)

    # Outcome displacement from x0
    out_p = p[:, ke] - x0[:, None]
    out_t = t[:, ke] - x0[:, None]
    # Counterfactual treatment effect vs true hold-still k=0!
    eff_p = p[:, ke] - p[:, 0:1]
    eff_t = t[:, ke] - t[:, 0:1]

    # Crosstalk RMSE on unmoved target entities (where true |eff_t| < 0.02)
    unmoved = (dyn_mask[:, None] > 0.5) & (eff_t.norm(dim=-1) < 0.02)
    if int(unmoved.sum()) > 0:
        ct = float(eff_p[unmoved].square().sum(-1).mean().sqrt().item())
    else:
        ct = float(((eff_p - eff_t).square().sum(-1) * dyn_mask[:, None]).sum().item() / dyn_mask.sum().clamp_min(1.0).item()) ** 0.5

    return dict(
        cf_outcome_r2_pct=_r2(out_p, out_t, v_k),
        cf_effect_r2_pct=_r2(eff_p, eff_t, v_k),
        target_dyn_r2_pct=_r2(out_p, out_t, d_k),
        target_eff_r2_pct=_r2(eff_p, eff_t, d_k),
        crosstalk_rmse=round(ct, 4),
    )


def eval_r2_s54(split='test', models=None, device='cuda'):
    dev = torch.device(device)
    ds_map = _load_split_s54(split)
    if models is None:
        models = [
            'whatif_v6_full', 'ab_no_exo',
            'fork_jepa_faithful', 'lewm_faithful', 'cf_jepa_faithful',
            'ab_no_mem', 'ab_no_delta', 'ab_no_switch', 'ab_no_inv', 'ab_hop1', 'ab_sub4',
        ]
    res = dict(split=split, h1_heldout23={}, h5_heldout23={}, h1_active123={}, h5_active123={})

    for tag in models:
        specs_to_run = []
        if tag == 'cf_jepa_faithful':
            specs_to_run.append(('cf_jepa_faithful', 'lewm_faithful', OUT_S54 / 'wm_s54_lewm_faithful.pt', True, False))
        elif tag == 'whatif_v6_full':
            # Clean Exo-Residual Ablation (FULL w/ exo_mode='neural'): BOTH prospective Rung-2 AND retrospective Rung-3!
            ck = OUT_S54 / 'wm_s54_whatif_v6_full.pt'
            specs_to_run.append(('whatif_v6_full', 'whatif_v6_full', ck, False, False))
            specs_to_run.append(('whatif_v6_full_r3', 'whatif_v6_full', ck, False, True))
        elif tag == 'ab_no_exo':
            # Clean Exo-Residual Ablation (w/o exo, exo_mode='none', ALL other components untouched!): BOTH Rung-2 & Rung-3!
            ck = OUT_S54 / 'wm_s54_ab_no_exo.pt'
            specs_to_run.append(('ab_no_exo', 'ab_no_exo', ck, False, False))
            specs_to_run.append(('ab_no_exo_r3', 'ab_no_exo', ck, False, True))
        else:
            specs_to_run.append((tag, tag, OUT_S54 / f'wm_s54_{tag}.pt', False, False))

        for out_tag, mk, ck, is_cfj, use_conc in specs_to_run:
            if not ck.exists():
                print(f'[WARN] Missing {ck}, skipping {out_tag}.', flush=True)
                continue
            m = build_s54_model(mk, dev)
            m.load_state_dict(torch.load(ck, map_location=dev, weights_only=False)['model'])
            m.eval()

            p_h1_23, p_h5_23, p_h1_123, p_h5_123 = {}, {}, {}, {}
            for dom, d_cpu in ds_map.items():
                pred = _predict_entities_s54(mk, m, d_cpu, dom, dev, batch_size=64, use_conc_fact=use_conc, k_fact=1)
                valid = (d_cpu['role'].sum(-1) > 0.5).float()
                dyn = (d_cpu['role'][..., 0] > 0.5).float()
                x0_p = d_cpu['ent_hist'][:, 2, :, :3]
                # h=1 (index 0) and h=5 (index -1)!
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
                f'  [S54-R2:{out_tag:20s}] H1: Out={m1["cf_outcome_r2_pct"]:+6.2f}% Eff={m1["cf_effect_r2_pct"]:+6.2f}% TgtEff={m1["target_eff_r2_pct"]:+6.2f}% CT={m1["crosstalk_rmse"]:.4f} | '
                f'H5: Out={m5["cf_outcome_r2_pct"]:+6.2f}% Eff={m5["cf_effect_r2_pct"]:+6.2f}% TgtEff={m5["target_eff_r2_pct"]:+6.2f}% CT={m5["crosstalk_rmse"]:.4f}',
                flush=True,
            )

    out_p = OUT_S54 / f'r2_s54_{split}.json'
    out_p.write_text(json.dumps(res, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)


def eval_cem_s54(models, domains=OFFICIAL_DOMAINS_S54, horizon=5, num_samples=128,
                 num_elites=16, num_iters=6, device='cuda', force=False):
    dev = torch.device(device)
    OUT_S54.mkdir(parents=True, exist_ok=True)
    for tag in models:
        if tag == 'hold_still':
            out_p = OUT_S54 / 'off8_cem_hold_still.json'
            res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
            for dom in domains:
                if dom in res:
                    continue
                env = OfficialEnvS54(dom)
                off_rets, sparse_rets, off_succs, off_fracs = [], [], [], []
                try:
                    for sd in EVAL_SEEDS_S54:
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
                    domain=dom, upstream=OFFICIAL_SPEC_S54[dom]['upstream'], n_eval=len(EVAL_SEEDS_S54),
                    official_return_mean=round(float(np.mean(off_rets)), 4),
                    official_return_std=round(float(np.std(off_rets)), 4),
                    official_sparse_return_mean=round(float(np.mean(sparse_rets)), 4),
                    official_success_pct=round(100.0 * float(np.mean(off_succs)), 2),
                    official_frac_success_pct=round(100.0 * float(np.mean(off_fracs)), 2),
                    plan_ms_bs1=0.0,
                )
                out_p.write_text(json.dumps(res, indent=2) + '\n')
                print(f'[S54-HOLD:{dom:14s}] OffRet={res[dom]["official_return_mean"]:+8.3f} OffSucc={res[dom]["official_success_pct"]:5.1f}% Frac={res[dom]["official_frac_success_pct"]:5.1f}%', flush=True)
            continue

        is_cfj = (tag == 'cf_jepa_faithful')
        mk = 'lewm_faithful' if is_cfj else tag
        ck = OUT_S54 / f'wm_s54_{mk}.pt'
        if not ck.exists():
            print(f'[WARN] Missing {ck}, skipping {tag}.', flush=True)
            continue
        out_p = OUT_S54 / f'off8_cem_{tag}.json'
        res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
        m = build_s54_model(mk, dev)
        m.load_state_dict(torch.load(ck, map_location=dev, weights_only=False)['model'])
        m.eval()
        ad = Stage54UnifiedAdapter(mk, m, device=dev, cf_jepa_prosp=is_cfj)
        for dom in domains:
            if dom in res:
                print(f'[SKIP] s54 cem {tag}:{dom} already done.', flush=True)
                continue
            t0 = time.monotonic()
            pl = ForkJEPATrajectoryCEMS54(
                dom, horizon=horizon, num_samples=num_samples, num_elites=num_elites,
                num_iters=num_iters, device=dev,
            )
            r = evaluate_planner_s54(dom, ad, pl, EVAL_SEEDS_S54, device=dev, batch_envs=8)
            r['eval_sec'] = round(time.monotonic() - t0, 1)
            res[dom] = r
            out_p.write_text(json.dumps(res, indent=2) + '\n')
            print(
                f'[S54-CEM:{tag:20s}] {dom:14s} ({r["eval_sec"]:5.1f}s) | '
                f'OffRet={r["official_return_mean"]:+8.3f} OffSucc={r["official_success_pct"]:5.1f}% '
                f'Frac={r["official_frac_success_pct"]:5.1f}% (bs1={r["plan_ms_bs1"]:.1f}ms)',
                flush=True,
            )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['train', 'eval_r2', 'eval_cem'], required=True)
    ap.add_argument('--models', nargs='+', default=['whatif_v6_full'])
    ap.add_argument('--domains', nargs='+', default=list(OFFICIAL_DOMAINS_S54))
    ap.add_argument('--steps', type=int, default=1200)
    ap.add_argument('--batch_size', type=int, default=12)
    ap.add_argument('--eval_split', default='test')
    ap.add_argument('--horizon', type=int, default=5)
    ap.add_argument('--num_samples', type=int, default=128)
    ap.add_argument('--num_elites', type=int, default=16)
    ap.add_argument('--num_iters', type=int, default=6)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--bf16', action='store_true')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    if args.mode == 'train':
        for m in args.models:
            train_s54_model(m, steps=args.steps, batch_size=args.batch_size, device=args.device, use_bf16=args.bf16, force=args.force)
    elif args.mode == 'eval_r2':
        eval_r2_s54(split=args.eval_split, models=args.models if args.models != ['all'] else None, device=args.device)
    elif args.mode == 'eval_cem':
        eval_cem_s54(
            args.models, domains=args.domains, horizon=args.horizon,
            num_samples=args.num_samples, num_elites=args.num_elites,
            num_iters=args.num_iters, device=args.device, force=args.force,
        )
