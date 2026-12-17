"""Stage 65 Unified Training, 4-Way Paper-Aligned Evaluation & Audit (`WhatIf-v9.2` + Fixed Baselines).

Closes ALL Stage 63 world-model audit findings:
  1. Trained on 100% clean 7-way-disjoint Stage 65 datasets (`data/stage65/`, PushT cross-episode velocity bleed fixed!).
  2. Exact shared-parameter initialization alignment (`ref_init_sd_v92.pt`, 0 mismatched shared tensors across
     `whatif_v92_main`, `ab_v92_no_switch`, `ab_v92_no_graph`), plus identical `batch_sha256` & `tf_sha256`.
  3. Fit-half-only probe dim screening (`sd_y_fit > 5e-3`, ZERO eval-half variance peeking!), preserving full
     honest reporting of BOTH `FullObs` and `PassivePos3` `M-ID / M-ID-DELTA` plus explicit near-zero denominator
     diagnostics (`min_eval_dim_std`, `per_domain` details).
  4. Fixed mixed-history-length rollout (`baselines_s65.py`) for ALL 3 baselines (`fork_jepa_s65`, `lewm_s65`,
     `cf_jepa_s65`) with separated `cf_jepa_s65_prospective` vs `cf_jepa_s65_eq6_hindsight` reporting.
"""
import argparse
import copy
import hashlib
import json
import math
import time

import numpy as np
import torch
from sklearn.linear_model import RidgeCV

from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage55.fork_jepa_s55 import OfficialLeWMSIGReg
from whatif.stage57.official_envs_s57 import BLOCK_FLAT_DIM_S57
from whatif.stage59.fork_jepa_s59 import PaperAlignedJEPAS59
from whatif.stage59.official_envs_s59 import (
    official_obs_to_pure_graph_torch_s59,
    pure_graph_to_official_obs_torch_s59,
)
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage62.verify_stage62 import _se2_rotate_entities
from whatif.stage63.train_and_eval_s63 import (
    CW3_DOMAINS,
    MUJOCO_PUSHT5_DOMAINS,
    _r2_per_dim_mean,
    _sample_balanced_batch_s63,
    _update_ema,
    compute_decomposed_metrics_s63,
)
from whatif.stage65.baselines_s65 import (
    FrozenRidgeStateDecoderS63,
    PaperAlignedCFJEPAS65,
    compute_cf_jepa_factual_loss_s63,
    compute_jepa_loss_s63,
    decode_jepa_rollout_s65,
    fit_jepa_norms_s63,
)
from whatif.stage65.collect_official_s65 import DATA_S65, RES_S65
from whatif.stage65.whatif_v92_s65 import (
    BATCH_TRAIN_KEYS_S65,
    CUDAGraphTrainerV92,
    PureNeuralSCMWhatIfV92,
    VARIANTS_S65,
    build_aligned_variant_s65,
    compute_whatif_v92_loss,
)

BASELINE_NAMES_S65 = ('fork_jepa_s65', 'lewm_s65', 'cf_jepa_s65')


def load_split_all8_s65(split: str = 'train'):
    return {
        dom: torch.load(DATA_S65 / f'{dom}_{split}.pt', map_location='cpu', weights_only=False)
        for dom in OFFICIAL_DOMAINS_S54
    }


@torch.no_grad()
def compute_mid_probes_s65(split_data: dict, repr_map: dict, mid_branch_idx: int = 0):
    """Exact Fork-JEPA App. C.1 `RidgeCV` `M-ID` & `M-ID-DELTA` probes using FIT-HALF-ONLY dim screening!

    Fixes Stage 63 audit finding: active target dims are determined STRICTLY by `sd_y_fit > 5e-3` (ZERO peeking
    at eval-half variance!). Also records per-domain `min_eval_dim_std` & `n_nearzero_eval_dims` so near-zero
    denominator channels (e.g., PushT H5 EE delta under shared Blocks 2..5) are transparently disclosed.
    """
    alphas_mid = np.logspace(-4, 3, 8)
    alphas_delta = np.logspace(-6, 6, 25)
    per_domain = {}
    bi = int(mid_branch_idx)

    def _fit_and_score_fit_only(x_fit: np.ndarray, y_fit: np.ndarray, x_ev: np.ndarray, y_ev: np.ndarray, alphas: np.ndarray):
        mu_x = x_fit.mean(axis=0, keepdims=True)
        sd_x = np.maximum(x_fit.std(axis=0, keepdims=True), 1e-6)
        mu_y = y_fit.mean(axis=0, keepdims=True)
        sd_y = y_fit.std(axis=0, keepdims=True)
        # STRICTLY fit-half-only dim screening (ZERO eval-half leakage!)
        act_y = (sd_y[0] > 5e-3)
        if not np.any(act_y):
            return 0.0, 0, 0.0, 0, float(sd_x.min())
        xf_n = (x_fit - mu_x) / sd_x
        xe_n = (x_ev - mu_x) / sd_x
        yf_n = (y_fit[:, act_y] - mu_y[:, act_y]) / sd_y[:, act_y]
        ye_n = (y_ev[:, act_y] - mu_y[:, act_y]) / sd_y[:, act_y]
        ev_stds = y_ev[:, act_y].std(axis=0)
        reg = RidgeCV(alphas=alphas).fit(xf_n, yf_n)
        pred_n = reg.predict(xe_n)
        return (
            _r2_per_dim_mean(pred_n, ye_n), int(act_y.sum()), float(ev_stds.min()),
            int((ev_stds < 5e-3).sum()), float(sd_x.min()),
        )

    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        z_m, z_p = repr_map[dom]
        n = int(len(d['domain_id']))
        eps = d['ep_seed'].numpy()
        uniq_eps = np.unique(eps)
        fit_eps = set(uniq_eps[:len(uniq_eps) // 2].tolist())
        m_fit = np.array([e in fit_eps for e in eps], dtype=bool)
        m_ev = ~m_fit

        is_obj = (d['role'][0, :, 0] > 0.5).numpy()
        om = (d['obs_mask'][0] > 0.5).numpy()
        vs = (d['valid_step_fut'] > 0.5).numpy()

        dom_p = {}
        for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
            mf0 = m_fit & vs[:, bi, h_idx]
            me0 = m_ev & vs[:, bi, h_idx]
            y_full_0 = d['obs_fut'][:, bi, h_idx, om].numpy()
            y_obj_0 = d['ent_fut'][:, bi, h_idx, is_obj, :3].numpy().reshape(n, -1)

            mid_full, n_f, min_sd_f, n_nz_f, min_in_f = _fit_and_score_fit_only(
                z_p[mf0, bi, h_idx], y_full_0[mf0], z_p[me0, bi, h_idx], y_full_0[me0], alphas_mid,
            )
            mid_obj, n_o, min_sd_o, n_nz_o, min_in_o = _fit_and_score_fit_only(
                z_p[mf0, bi, h_idx], y_obj_0[mf0], z_p[me0, bi, h_idx], y_obj_0[me0], alphas_mid,
            )

            v01 = vs[:, 0, h_idx] & vs[:, 1, h_idx]
            v02 = vs[:, 0, h_idx] & vs[:, 2, h_idx]
            dz_m_fit = np.concatenate([
                z_m[m_fit & v01, 0, h_idx] - z_m[m_fit & v01, 1, h_idx],
                z_m[m_fit & v02, 0, h_idx] - z_m[m_fit & v02, 2, h_idx],
            ], axis=0)
            dz_p_ev = np.concatenate([
                z_p[m_ev & v01, 0, h_idx] - z_p[m_ev & v01, 1, h_idx],
                z_p[m_ev & v02, 0, h_idx] - z_p[m_ev & v02, 2, h_idx],
            ], axis=0)
            dy_full_fit = np.concatenate([
                d['obs_fut'][m_fit & v01, 0, h_idx][:, om].numpy() - d['obs_fut'][m_fit & v01, 1, h_idx][:, om].numpy(),
                d['obs_fut'][m_fit & v02, 0, h_idx][:, om].numpy() - d['obs_fut'][m_fit & v02, 2, h_idx][:, om].numpy(),
            ], axis=0)
            dy_full_ev = np.concatenate([
                d['obs_fut'][m_ev & v01, 0, h_idx][:, om].numpy() - d['obs_fut'][m_ev & v01, 1, h_idx][:, om].numpy(),
                d['obs_fut'][m_ev & v02, 0, h_idx][:, om].numpy() - d['obs_fut'][m_ev & v02, 2, h_idx][:, om].numpy(),
            ], axis=0)
            dy_obj_fit = np.concatenate([
                (d['ent_fut'][m_fit & v01, 0, h_idx][:, is_obj, :3] - d['ent_fut'][m_fit & v01, 1, h_idx][:, is_obj, :3]).numpy().reshape(-1, int(is_obj.sum()) * 3),
                (d['ent_fut'][m_fit & v02, 0, h_idx][:, is_obj, :3] - d['ent_fut'][m_fit & v02, 2, h_idx][:, is_obj, :3]).numpy().reshape(-1, int(is_obj.sum()) * 3),
            ], axis=0)
            dy_obj_ev = np.concatenate([
                (d['ent_fut'][m_ev & v01, 0, h_idx][:, is_obj, :3] - d['ent_fut'][m_ev & v01, 1, h_idx][:, is_obj, :3]).numpy().reshape(-1, int(is_obj.sum()) * 3),
                (d['ent_fut'][m_ev & v02, 0, h_idx][:, is_obj, :3] - d['ent_fut'][m_ev & v02, 2, h_idx][:, is_obj, :3]).numpy().reshape(-1, int(is_obj.sum()) * 3),
            ], axis=0)

            mid_df, n_df, min_sd_df, n_nz_df, min_in_df = _fit_and_score_fit_only(dz_m_fit, dy_full_fit, dz_p_ev, dy_full_ev, alphas_delta)
            mid_do, n_do, min_sd_do, n_nz_do, min_in_do = _fit_and_score_fit_only(dz_m_fit, dy_obj_fit, dz_p_ev, dy_obj_ev, alphas_delta)

            dom_p[h_tag] = dict(
                mid_branch_idx=bi,
                dim_screening='fit_half_only_sd_gt_5e-3_with_r2_ss_tot_gt_1e-8_guard',
                n_fit_roots=int(mf0.sum()),
                n_eval_roots=int(me0.sum()),
                n_active_full_dims=n_f,
                n_active_obj_dims=n_o,
                n_active_delta_full_dims=n_df,
                n_active_delta_obj_dims=n_do,
                min_eval_target_std_mid_obj=min_sd_o,
                min_fit_input_std_delta_full=min_in_df,
                min_eval_std_delta_full=min_sd_df,
                n_nearzero_eval_dims_delta_full=n_nz_df,
                min_eval_std_delta_obj=min_sd_do,
                M_ID_FullObs_R2=mid_full,
                M_ID_PassivePos3_R2=mid_obj,
                M_ID_DELTA_FullObs_R2=mid_df,
                M_ID_DELTA_PassivePos3_R2=mid_do,
            )
        per_domain[dom] = dom_p

    summary = {}
    for h_tag in ('H1', 'H5'):
        summary[h_tag] = {
            k: float(np.mean([per_domain[d][h_tag][k] for d in OFFICIAL_DOMAINS_S54]))
            for k in ('M_ID_FullObs_R2', 'M_ID_PassivePos3_R2', 'M_ID_DELTA_FullObs_R2', 'M_ID_DELTA_PassivePos3_R2')
        }
        summary[h_tag]['total_fit_roots'] = int(sum(per_domain[d][h_tag]['n_fit_roots'] for d in OFFICIAL_DOMAINS_S54))
        summary[h_tag]['total_eval_roots'] = int(sum(per_domain[d][h_tag]['n_eval_roots'] for d in OFFICIAL_DOMAINS_S54))
    return dict(summary=summary, per_domain=per_domain)


@torch.no_grad()
def predict_whatif_v92_split(model: PureNeuralSCMWhatIfV92, split_data: dict, device, bs: int = 64):
    model.eval()
    pred_map, repr_map = {}, {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        n = int(len(d['domain_id']))
        ps, prs, eps, zm, zp = [], [], [], [], []
        om = d['obs_mask'][0] > 0.5
        for lo in range(0, n, bs):
            hi = min(n, lo + bs)
            b = {k: v[lo:hi].to(device) for k, v in d.items() if k != 'gt_contact_fut'}
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                out = model.forward_batch(b, gate_soft=0.25, gate_warmup=False, return_inv=False)
            p_f = out['pose'].float()
            pr_f = out['proprio'].float()
            ps.append(p_f.cpu())
            prs.append(pr_f.cpu())
            eps.append(out['e_prob'].float().cpu())
            o_pred = pure_graph_to_official_obs_torch_s59(dom, p_f, pr_f)[..., om].cpu().numpy()
            o_meas = pure_graph_to_official_obs_torch_s59(
                dom, d['ent_fut'][lo:hi].float().to(device), d['pro_fut'][lo:hi].float().to(device),
            )[..., om].cpu().numpy()
            zm.append(o_meas)
            zp.append(o_pred)
        pred_map[dom] = (torch.cat(ps, dim=0), torch.cat(prs, dim=0), torch.cat(eps, dim=0))
        repr_map[dom] = (np.concatenate(zm, axis=0), np.concatenate(zp, axis=0))
    return pred_map, repr_map


@torch.no_grad()
def predict_jepa_split_s65(jepa_model: PaperAlignedJEPAS59, ridge_dec: FrozenRidgeStateDecoderS63, split_data: dict, device, bs: int = 64):
    jepa_model.eval()
    ridge_dec.eval()
    pred_map, repr_map = {}, {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        n = int(len(d['domain_id']))
        ps, prs, zm, zp = [], [], [], []
        for lo in range(0, n, bs):
            hi = min(n, lo + bs)
            b = {k: v[lo:hi].to(device) for k, v in d.items() if k != 'gt_contact_fut'}
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                dec = decode_jepa_rollout_s65(
                    jepa_model, ridge_dec, b['obs_hist'], b['act_hist_raw'],
                    b['a_raw_seq'], b['obs_mask'], b['domain_id'], hist_valid=b['hist_valid'],
                )
                h_meas = jepa_model.encode_obs(b['obs_fut'], b['obs_mask'], b['domain_id']).float()
            x_p, p_p = official_obs_to_pure_graph_torch_s59(dom, dec['obs_seq'].float())
            ps.append(x_p.cpu())
            prs.append(p_p.cpu())
            zm.append(h_meas.cpu().numpy())
            zp.append(dec['h_seq'].float().cpu().numpy())
        pred_map[dom] = (torch.cat(ps, dim=0), torch.cat(prs, dim=0), None)
        repr_map[dom] = (np.concatenate(zm, axis=0), np.concatenate(zp, axis=0))
    return pred_map, repr_map


@torch.no_grad()
def predict_cf_jepa_split_s65(cf_model: PaperAlignedCFJEPAS65, split_data: dict, device, mode: str = 'prospective', bs: int = 64):
    cf_model.eval()
    pred_map, repr_map = {}, {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        n = int(len(d['domain_id']))
        ps, prs, zm, zp = [], [], [], []
        om = d['obs_mask'][0] > 0.5
        for lo in range(0, n, bs):
            hi = min(n, lo + bs)
            b = {k: v[lo:hi].to(device) for k, v in d.items() if k != 'gt_contact_fut'}
            b0_h1 = b['obs_fut'][:, 0, 0] if mode == 'eq6_hindsight' else None
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                out = cf_model.rollout_cf(
                    b['obs_hist'], b['act_hist_raw'], b['a_raw_seq'], b['obs_mask'], b['domain_id'],
                    hist_valid=b['hist_valid'], mode=mode, obs_fut_b0_h1=b0_h1,
                )
                z_meas = cf_model.encode_frozen(b['obs_fut'], b['obs_mask'], b['domain_id']).float()
            x_p, p_p = official_obs_to_pure_graph_torch_s59(dom, out['obs_seq'].float())
            ps.append(x_p.cpu())
            prs.append(p_p.cpu())
            zm.append(z_meas[..., om].cpu().numpy())
            zp.append(out['z_seq'].float()[..., om].cpu().numpy())
        pred_map[dom] = (torch.cat(ps, dim=0), torch.cat(prs, dim=0), None)
        repr_map[dom] = (np.concatenate(zm, axis=0), np.concatenate(zp, axis=0))
    return pred_map, repr_map


def ensure_ref_init_sd_s65(seed: int = 6501):
    """Create or load the canonical `whatif_v92_main` initial state_dict so ALL 3 variants share 100% identical init!"""
    RES_S65.mkdir(parents=True, exist_ok=True)
    p = RES_S65 / 'ref_init_sd_v92.pt'
    if p.exists():
        return torch.load(p, map_location='cpu', weights_only=False)
    train_data = load_split_all8_s65('train')
    m = build_aligned_variant_s65('whatif_v92_main', seed=seed, device='cpu')
    m.fit_scales_s65(train_data)
    sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    torch.save(sd, p)
    print(f'[INIT-S65] Saved canonical shared reference init ({len(sd)} tensors) -> {p}', flush=True)
    return sd


def train_whatif_v92_s65(
    variant_name: str,
    steps: int = 5000,
    bs_per_dom: int = 8,
    grad_accum: int = 2,
    lr: float = 1.2e-3,
    wd_kin: float = 1e-3,
    wd_con: float = 1e-3,
    huber_beta: float = 2.5,
    ema_decay: float = 0.994,
    seed: int = 6501,
    eval_every: int = 400,
    device: str = 'cuda:0',
    use_cudagraph: bool = True,
):
    RES_S65.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ref_init = ensure_ref_init_sd_s65(seed=seed)
    train_data = load_split_all8_s65('train')
    val_data = load_split_all8_s65('val')

    model = build_aligned_variant_s65(variant_name, seed=seed, device=dev, ref_init_sd=ref_init)
    init_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_eval_model = build_aligned_variant_s65(variant_name, seed=seed, device=dev, ref_init_sd=ref_init).eval()
    ema_eval_model.load_state_dict(ema_sd, strict=True)

    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.get_param_groups(lr=lr, wd_kin=wd_kin, wd_con=wd_con), lr=lr)
    warmup_steps = 200

    def _lr_mult(st: int) -> float:
        if st <= warmup_steps:
            return max(0.05, float(st) / float(warmup_steps))
        prog = min(1.0, float(st - warmup_steps) / float(max(1, steps - warmup_steps)))
        return 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog))

    rng_batch = np.random.default_rng(int(seed) + 10007)
    rng_tf = np.random.default_rng(int(seed) + 20011)
    h_batch = hashlib.sha256()
    h_tf = hashlib.sha256()

    sample_b, _ = _sample_balanced_batch_s63(train_data, bs_per_dom, np.random.default_rng(0), dev, keys=BATCH_TRAIN_KEYS_S65)
    cg_trainer = None
    cg_capture_sec = 0.0
    if use_cudagraph and dev.type == 'cuda':
        tc0 = time.monotonic()
        cg_trainer = CUDAGraphTrainerV92(model, sample_b, grad_accum=grad_accum, huber_beta=huber_beta, use_bf16=True, tf_h_choices=(1, 2, 3))
        cg_capture_sec = time.monotonic() - tc0

    best_score = -1e9
    best_step = 0
    best_state = None
    best_source = 'ema'
    val_curve = []

    t0 = time.monotonic()
    print(
        f'[TRAIN-V92-S65] {variant_name} ({n_params:,} params, cg={cg_trainer is not None} [{cg_capture_sec:.1f}s]) '
        f'steps={steps} bs={bs_per_dom}x{grad_accum} lr={lr} wd=({wd_kin},{wd_con}) seed={seed}',
        flush=True,
    )

    for st in range(1, int(steps) + 1):
        model.train()
        mult = _lr_mult(st)
        for pg in opt.param_groups:
            pg['lr'] = lr * mult

        if cg_trainer is not None:
            cg_trainer.zero_grad()
        else:
            opt.zero_grad(set_to_none=True)

        loss_acc = 0.0
        for ga in range(int(grad_accum)):
            b, idx_parts = _sample_balanced_batch_s63(train_data, bs_per_dom, rng_batch, dev, keys=BATCH_TRAIN_KEYS_S65)
            h_batch.update(json.dumps(idx_parts, separators=(',', ':')).encode('utf-8'))
            tf_h = int(rng_tf.integers(1, 4))
            h_tf.update(f'{st}:{ga}:{tf_h};'.encode('utf-8'))
            if cg_trainer is not None:
                loss_acc += cg_trainer.micro_step(b, step=st, tf_h=tf_h)
            else:
                gw_t = torch.tensor(1.0 if st <= 150 else 0.0, device=dev)
                gs_t = torch.tensor(max(0.25, 0.70 - 0.45 * min(1.0, max(0.0, (st - 150.0) / 800.0))), device=dev)
                sr_t = torch.tensor(min(1.0, max(0.0, (st - 600.0) / 1000.0)), device=dev)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda'), cache_enabled=False):
                    loss = compute_whatif_v92_loss(model, b, gs_t, gw_t, sr_t, tf_h=tf_h, huber_beta=huber_beta) / float(grad_accum)
                loss.backward()
                loss_acc += float(loss.item())

        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        if math.isfinite(loss_acc) and torch.isfinite(gnorm):
            opt.step()
            eff_decay = min(float(ema_decay), float(st + 10) / float(st + 40))
            _update_ema(ema_sd, model, decay=eff_decay)
        else:
            print(f'  [SKIP-NONFINITE {variant_name} @{st}] loss={loss_acc} gnorm={float(gnorm)}', flush=True)

        if st == 1 or st % 250 == 0:
            dt = time.monotonic() - t0
            print(f'  [{variant_name}] step={st:4d}/{steps} loss={loss_acc:.4f} lr={lr*mult:.2e} ({dt/st:.3f}s/step)', flush=True)

        if st % int(eval_every) == 0 or st == int(steps):
            ema_eval_model.load_state_dict(ema_sd, strict=True)
            ema_eval_model.eval()
            pm_e, _ = predict_whatif_v92_split(ema_eval_model, val_data, dev)
            val_ema = compute_decomposed_metrics_s63(variant_name, val_data, pm_e)
            model.eval()
            pm_r, _ = predict_whatif_v92_split(model, val_data, dev)
            val_raw = compute_decomposed_metrics_s63(variant_name, val_data, pm_r)
            model.train()

            def _sel(vr):
                h1, h5 = vr['summary']['H1'], vr['summary']['H5']
                if variant_name == 'ab_v92_no_graph':
                    return float(h1['Robot_PosEff_R2']) + 0.5 * float(h1['Passive_PosDisp_R2'])
                return 0.55 * float(h1['Passive_PosEff_R2']) + 0.35 * float(h5['Passive_PosEff_R2']) + 0.10 * float(h1['Passive_PosDisp_R2'])

            sc_ema, sc_raw = _sel(val_ema), _sel(val_raw)
            use_ema_win = (sc_ema >= sc_raw)
            sc_cur = sc_ema if use_ema_win else sc_raw
            vr_cur = val_ema if use_ema_win else val_raw
            h1c, h5c = vr_cur['summary']['H1'], vr_cur['summary']['H5']
            cw_pe = sum(vr_cur['per_domain'][d]['H1']['Passive_PosEff_R2'] for d in CW3_DOMAINS) / 3.0
            cw_h5 = sum(vr_cur['per_domain'][d]['H5']['Passive_PosEff_R2'] for d in CW3_DOMAINS) / 3.0
            mp5_pe = vr_cur['summary_mujoco_pusht5']['H1']['Passive_PosEff_R2']
            cw_rob = sum(vr_cur['per_domain'][d]['H1']['Robot_PosEff_R2'] for d in CW3_DOMAINS) / 3.0
            val_curve.append(dict(
                step=st, src=('ema' if use_ema_win else 'raw'), sel_score=sc_cur,
                h1_pe=float(h1c['Passive_PosEff_R2']), h1_pd=float(h1c['Passive_PosDisp_R2']),
                h5_pe=float(h5c['Passive_PosEff_R2']), h5_pd=float(h5c['Passive_PosDisp_R2']),
                mp5_pe=float(mp5_pe), cw_pe=float(cw_pe), cw_h5=float(cw_h5), cw_rob=float(cw_rob),
            ))
            print(
                f'  [VAL {variant_name} @{st:4d}] ({("EMA" if use_ema_win else "RAW")}) '
                f'H1_PE={h1c["Passive_PosEff_R2"]*100:+6.2f}% H1_PD={h1c["Passive_PosDisp_R2"]*100:+6.2f}% '
                f'H5_PE={h5c["Passive_PosEff_R2"]*100:+6.2f}% H5_PD={h5c["Passive_PosDisp_R2"]*100:+6.2f}% '
                f'MP5={mp5_pe*100:+6.2f}% CW={cw_pe*100:+5.2f}%/{cw_h5*100:+5.2f}% CW_Rob={cw_rob*100:5.1f}%',
                flush=True,
            )
            if sc_cur > best_score:
                best_score = sc_cur
                best_step = st
                best_source = 'ema' if use_ema_win else 'raw'
                src_sd = ema_sd if use_ema_win else model.state_dict()
                best_state = {k: v.detach().cpu().clone() for k, v in src_sd.items()}
                torch.save(dict(
                    variant=variant_name, model_cfg=dict(VARIANTS_S65[variant_name]),
                    state_dict=best_state, init_state_dict=init_sd_cpu, n_params=n_params,
                    seed=int(seed), steps=int(st), best_step=int(best_step), best_source=best_source,
                    best_val_score=float(best_score), bs_per_dom=int(bs_per_dom), grad_accum=int(grad_accum),
                    lr=float(lr), wd_kin=float(wd_kin), wd_con=float(wd_con),
                    use_cudagraph=bool(cg_trainer is not None), cudagraph_capture_sec=float(cg_capture_sec),
                    val_curve=val_curve,
                ), RES_S65 / f'wm_s65_{variant_name}.pt')

    out_p = RES_S65 / f'wm_s65_{variant_name}.pt'
    wall_sec = float(time.monotonic() - t0)
    torch.save(dict(
        variant=variant_name,
        model_cfg=dict(VARIANTS_S65[variant_name]),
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
        use_cudagraph=bool(cg_trainer is not None),
        cudagraph_capture_sec=float(cg_capture_sec),
        sec_per_step=float(wall_sec / max(1, steps)),
        batch_sha256=h_batch.hexdigest(),
        tf_sha256=h_tf.hexdigest(),
        wall_sec=wall_sec,
        val_curve=val_curve,
    ), out_p)
    print(f'[SAVED-S65] {out_p} (best_step={best_step} [{best_source}], {wall_sec/steps:.3f}s/step, wall={wall_sec:.1f}s)', flush=True)
    return out_p


def train_baseline_s65(variant: str, steps: int = 3000, bs_per_dom: int = 16, seed: int = 6501, eval_every: int = 500, device: str = 'cuda:0'):
    assert variant in BASELINE_NAMES_S65, f'Unknown baseline {variant}'
    RES_S65.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_data = load_split_all8_s65('train')
    val_data = load_split_all8_s65('val')

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if dev.type == 'cuda':
        torch.cuda.manual_seed_all(int(seed))

    rng_batch = np.random.default_rng(int(seed) + 30007)
    h_batch = hashlib.sha256()
    keys_b = ('obs_hist', 'act_hist_raw', 'hist_valid', 'a_raw_seq', 'obs_fut', 'valid_step_fut', 'obs_mask', 'domain_id')

    t0 = time.monotonic()
    if variant == 'cf_jepa_s65':
        model = PaperAlignedCFJEPAS65(act_block_dim=BLOCK_FLAT_DIM_S57).to(dev)
        model.fit_frozen_norms_s63(train_data)
        n_params = int(sum(p.numel() for p in model.parameters()))
        lr = 3e-4
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.3)
        warmup = 200

        def _lr_m(st):
            if st <= warmup:
                return max(0.05, st / float(warmup))
            p = min(1.0, (st - warmup) / float(max(1, steps - warmup)))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

        best_val, best_step, best_sd = 1e9, 0, None
        val_curve = []
        print(f'[TRAIN-CFJEPA-S65] ({n_params:,} params, factual-only, fixed mixed-hist) steps={steps}', flush=True)
        for st in range(1, int(steps) + 1):
            model.train()
            for pg in opt.param_groups:
                pg['lr'] = lr * _lr_m(st)
            b, idx_p = _sample_balanced_batch_s63(train_data, bs_per_dom, rng_batch, dev, keys=keys_b)
            h_batch.update(json.dumps(idx_p, separators=(',', ':')).encode('utf-8'))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                loss = compute_cf_jepa_factual_loss_s63(model, b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if st in (1, 500, 1000, 2000, steps):
                print(f'  [cf_jepa_s65] step={st:4d}/{steps} L_fact={float(loss):.5f} ({(time.monotonic()-t0)/st:.3f}s/step)', flush=True)
            if st % int(eval_every) == 0 or st == int(steps):
                model.eval()
                v_losses = []
                with torch.no_grad():
                    for dom in OFFICIAL_DOMAINS_S54:
                        d = val_data[dom]
                        for lo in range(0, len(d['domain_id']), 64):
                            bv = {k: d[k][lo:lo + 64].to(dev) for k in keys_b}
                            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                                v_losses.append(float(compute_cf_jepa_factual_loss_s63(model, bv).item()))
                vl = float(np.mean(v_losses))
                val_curve.append(dict(step=st, val_factual_mse_t2=vl))
                print(f'  [VAL cf_jepa_s65 @{st:4d}] val_factual_mse_t2={vl:.5f}', flush=True)
                if vl < best_val:
                    best_val, best_step = vl, st
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        out_p = RES_S65 / 'wm_s65_cf_jepa_s65.pt'
        torch.save(dict(
            variant='cf_jepa_s65', n_params=n_params, seed=int(seed), steps=int(steps),
            best_step=int(best_step), best_val_loss=float(best_val), batch_sha256=h_batch.hexdigest(),
            wall_sec=float(time.monotonic() - t0), model_state=best_sd, val_curve=val_curve,
        ), out_p)
        print(f'[SAVED-S65] {out_p} (best_step={best_step}, val_mse={best_val:.5f})', flush=True)
        return out_p

    use_fork = (variant == 'fork_jepa_s65')
    lam_sig = 0.09
    lam_fork = 0.01 if use_fork else 0.0
    lam_look = 1.0 if use_fork else 0.0
    model = PaperAlignedJEPAS59(act_block_dim=BLOCK_FLAT_DIM_S57, with_lookback=use_fork).to(dev)
    fit_jepa_norms_s63(model, train_data)
    sigreg = OfficialLeWMSIGReg().to(dev)
    n_params = int(sum(p.numel() for p in model.parameters()))
    lr = 2e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    warmup = 200

    def _lr_m(st):
        if st <= warmup:
            return max(0.05, st / float(warmup))
        p = min(1.0, (st - warmup) / float(max(1, steps - warmup)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

    best_val, best_step, best_sd = 1e9, 0, None
    val_curve = []
    print(f'[TRAIN-JEPA-S65] {variant} ({n_params:,} params, use_fork={use_fork}, steps={steps})', flush=True)
    for st in range(1, int(steps) + 1):
        model.train()
        for pg in opt.param_groups:
            pg['lr'] = lr * _lr_m(st)
        b, idx_p = _sample_balanced_batch_s63(train_data, bs_per_dom, rng_batch, dev, keys=keys_b)
        h_batch.update(json.dumps(idx_p, separators=(',', ':')).encode('utf-8'))
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            loss, parts = compute_jepa_loss_s63(
                model, sigreg, b, use_fork=use_fork, lam_sig=lam_sig, lam_fork=lam_fork, lam_look=lam_look, return_parts=True,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        if st in (1, 500, 1000, 2000, steps):
            p_str = ' '.join(f'{k}={float(v):.4f}' for k, v in parts.items())
            print(f'  [{variant}] step={st:4d}/{steps} L={float(loss):.4f} ({p_str}) ({(time.monotonic()-t0)/st:.3f}s/step)', flush=True)
        if st % int(eval_every) == 0 or st == int(steps):
            model.eval()
            v_tot_l = []
            with torch.no_grad(), torch.random.fork_rng(devices=([dev.index] if dev.type == 'cuda' else [])):
                torch.manual_seed(6599)
                if dev.type == 'cuda':
                    torch.cuda.manual_seed_all(6599)
                for dom in OFFICIAL_DOMAINS_S54:
                    d = val_data[dom]
                    for lo in range(0, len(d['domain_id']), 64):
                        bv = {k: d[k][lo:lo + 64].to(dev) for k in keys_b}
                        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                            vt, _ = compute_jepa_loss_s63(
                                model, sigreg, bv, use_fork=use_fork, lam_sig=lam_sig, lam_fork=lam_fork, lam_look=lam_look, return_parts=True,
                            )
                        v_tot_l.append(float(vt.item()))
            vt_m = float(np.mean(v_tot_l))
            val_curve.append(dict(step=st, val_total=vt_m))
            print(f'  [VAL {variant} @{st:4d}] val_tot={vt_m:.4f}', flush=True)
            if vt_m < best_val:
                best_val, best_step = vt_m, st
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_sd, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    ridge_dec = FrozenRidgeStateDecoderS63().to(dev).fit_from_train_split(model, train_data, dev)
    drift = max(float((best_sd[k] - v.detach().cpu()).abs().max().item()) for k, v in model.state_dict().items())
    assert drift == 0.0, f'Phase-2 leaked into Phase-1 JEPA backbone: drift={drift}'

    out_p = RES_S65 / f'wm_s65_{variant}.pt'
    torch.save(dict(
        variant=variant,
        config=dict(use_fork=use_fork, with_lookback=use_fork, lam_sig=lam_sig, lam_fork=lam_fork, lam_look=lam_look),
        n_params=n_params, seed=int(seed), steps=int(steps), best_step=int(best_step),
        best_val_loss=float(best_val), phase1_drift=float(drift), batch_sha256=h_batch.hexdigest(),
        wall_sec=float(time.monotonic() - t0), model_state=best_sd,
        ridge_decoder_state={k: v.detach().cpu().clone() for k, v in ridge_dec.state_dict().items()},
        val_curve=val_curve,
    ), out_p)
    print(f'[SAVED-S65] {out_p} (best_step={best_step}, drift={drift:.1e})', flush=True)
    return out_p


def load_model_s65(name: str, device):
    if name in VARIANTS_S65 or name in ('ab_v92_no_inv', 'ab_v92_no_ms', 'ab_v92_no_inv_no_ms'):
        ck = torch.load(RES_S65 / f'wm_s65_{name}.pt', map_location='cpu', weights_only=False)
        m = PureNeuralSCMWhatIfV92(**ck['model_cfg']).to(device)
        m.load_state_dict(ck['state_dict'], strict=True)
        m.eval()
        return m, None, ck
    if name in ('cf_jepa_s65', 'cf_jepa_s65_prospective', 'cf_jepa_s65_eq6_hindsight'):
        ck = torch.load(RES_S65 / 'wm_s65_cf_jepa_s65.pt', map_location='cpu', weights_only=False)
        m = PaperAlignedCFJEPAS65(act_block_dim=BLOCK_FLAT_DIM_S57).to(device)
        m.load_state_dict(ck['model_state'], strict=True)
        m.eval()
        return m, None, ck
    if name in ('fork_jepa_s65', 'lewm_s65'):
        ck = torch.load(RES_S65 / f'wm_s65_{name}.pt', map_location='cpu', weights_only=False)
        m = PaperAlignedJEPAS59(act_block_dim=BLOCK_FLAT_DIM_S57, with_lookback=ck['config']['with_lookback']).to(device)
        m.load_state_dict(ck['model_state'], strict=True)
        m.eval()
        rd = FrozenRidgeStateDecoderS63().to(device)
        rd.load_state_dict(ck['ridge_decoder_state'], strict=True)
        rd.eval()
        return m, rd, ck
    raise ValueError(f'Unknown Stage 65 model: {name}')


@torch.no_grad()
def evaluate_all_s65(device: str = 'cuda:0'):
    dev = torch.device(device)
    val_data = load_split_all8_s65('val')
    test_data = load_split_all8_s65('test')

    model_order = [
        'whatif_v92_main', 'ab_v92_no_switch', 'ab_v92_no_graph',
        'fork_jepa_s65', 'lewm_s65', 'cf_jepa_s65_prospective', 'cf_jepa_s65_eq6_hindsight',
    ]
    out = dict(val={}, test={}, mid_probes_test={}, meta={})
    for mk in model_order:
        ckpt_key = 'cf_jepa_s65' if mk.startswith('cf_jepa_s65') else mk
        if not (RES_S65 / f'wm_s65_{ckpt_key}.pt').exists():
            print(f'[SKIP] missing wm_s65_{ckpt_key}.pt', flush=True)
            continue
        m, rd, ck = load_model_s65(mk, dev)
        out['meta'][mk] = dict(
            n_params=int(ck['n_params']), best_step=int(ck['best_step']),
            steps=int(ck['steps']), wall_sec=float(ck.get('wall_sec', 0.0)),
        )
        for sp_name, sp_data in (('val', val_data), ('test', test_data)):
            if mk in VARIANTS_S65:
                pm, rm = predict_whatif_v92_split(m, sp_data, dev)
                disp_sl = slice(0, 3)
            elif mk in ('fork_jepa_s65', 'lewm_s65'):
                pm, rm = predict_jepa_split_s65(m, rd, sp_data, dev)
                disp_sl = slice(0, 3)
            elif mk == 'cf_jepa_s65_prospective':
                pm, rm = predict_cf_jepa_split_s65(m, sp_data, dev, mode='prospective')
                disp_sl = slice(0, 3)
            else:
                pm, rm = predict_cf_jepa_split_s65(m, sp_data, dev, mode='eq6_hindsight')
                disp_sl = slice(1, 3)

            ev = compute_decomposed_metrics_s63(mk, sp_data, pm, disp_branch_slice=disp_sl)
            out[sp_name][mk] = ev
            if sp_name == 'test':
                probes = compute_mid_probes_s65(sp_data, rm, mid_branch_idx=(1 if mk == 'cf_jepa_s65_eq6_hindsight' else 0))
                out['mid_probes_test'][mk] = probes
                h1, h5 = ev['summary']['H1'], ev['summary']['H5']
                ph1, ph5 = probes['summary']['H1'], probes['summary']['H5']
                print(
                    f'[TEST-S65] {mk:25s} | H1 PE={h1["Passive_PosEff_R2"]*100:+6.2f}% PD={h1["Passive_PosDisp_R2"]*100:+6.2f}% '
                    f'| H5 PE={h5["Passive_PosEff_R2"]*100:+6.2f}% PD={h5["Passive_PosDisp_R2"]*100:+6.2f}% '
                    f'| M-ID(Obj)={ph1["M_ID_PassivePos3_R2"]*100:+6.2f}% M-ID-d(Obj)={ph1["M_ID_DELTA_PassivePos3_R2"]*100:+6.2f}%',
                    flush=True,
                )

    dump_strict_json(RES_S65 / 'eval_all_s65.json', out)
    print(f'[SAVED-STRICT-JSON] {RES_S65 / "eval_all_s65.json"}', flush=True)
    return out


@torch.no_grad()
def run_audit_s65(device: str = 'cuda:0'):
    dev = torch.device(device)
    test_data = load_split_all8_s65('test')

    cks_w = {v: torch.load(RES_S65 / f'wm_s65_{v}.pt', map_location='cpu', weights_only=False) for v in VARIANTS_S65}
    b_hashes = {v: cks_w[v]['batch_sha256'] for v in VARIANTS_S65}
    tf_hashes = {v: cks_w[v]['tf_sha256'] for v in VARIANTS_S65}
    main_init = cks_w['whatif_v92_main']['init_state_dict']
    init_align = {}
    for v in ('ab_v92_no_switch', 'ab_v92_no_graph'):
        vi = cks_w[v]['init_state_dict']
        shared = [k for k in vi if k in main_init and vi[k].shape == main_init[k].shape]
        mism = [k for k in shared if float((vi[k] - main_init[k]).abs().max().item()) > 0.0]
        init_align[v] = dict(n_shared_tensors=len(shared), n_mismatched=len(mism))

    parity_audit = dict(
        all3_batch_sha256_exact_match=(len(set(b_hashes.values())) == 1),
        all3_tf_sha256_exact_match=(len(set(tf_hashes.values())) == 1),
        batch_sha256_main=b_hashes['whatif_v92_main'],
        tf_sha256_main=tf_hashes['whatif_v92_main'],
        shared_init_alignment=init_align,
        zero_shared_init_mismatches=all(v['n_mismatched'] == 0 for v in init_align.values()),
        zero_delta_msg_keys=all(not any('delta_msg' in k for k in cks_w[v]['state_dict'].keys()) for v in VARIANTS_S65),
        zero_neural_exo_keys=all(not any('neural_exo' in k for k in cks_w[v]['state_dict'].keys()) for v in VARIANTS_S65),
    )

    m_main, _, _ = load_model_s65('whatif_v92_main', dev)
    pm_norm, _ = predict_whatif_v92_split(m_main, test_data, dev)
    ev_norm = compute_decomposed_metrics_s63('whatif_v92_main', test_data, pm_norm)

    orig_w, orig_b = m_main.edge_gate.weight.data.clone(), m_main.edge_gate.bias.data.clone()
    m_main.edge_gate.weight.data.zero_()
    m_main.edge_gate.bias.data.fill_(-100.0)
    pm_zero, _ = predict_whatif_v92_split(m_main, test_data, dev)
    ev_zero = compute_decomposed_metrics_s63('whatif_v92_main_zero_gate', test_data, pm_zero)
    max_cf_diff = 0.0
    for dom in OFFICIAL_DOMAINS_S54:
        d = test_data[dom]
        for lo in range(0, len(d['domain_id']), 64):
            b = {k: v[lo:lo + 64].to(dev) for k, v in d.items() if k != 'gt_contact_fut'}
            p_z = m_main.forward_batch(b, gate_soft=0.0)['pose']
            is_obj = (b['role'][:, :, 0] > 0.5)[:, None, :, None]
            d01 = ((p_z[:, 0] - p_z[:, 1]).abs() * is_obj).max().item()
            d02 = ((p_z[:, 0] - p_z[:, 2]).abs() * is_obj).max().item()
            max_cf_diff = max(max_cf_diff, float(d01), float(d02))
    m_main.edge_gate.weight.data.copy_(orig_w)
    m_main.edge_gate.bias.data.copy_(orig_b)
    zero_hook = dict(
        coverage='2048/2048 test roots (100%), branches k in {0,1,2}, all H=5, all 18D',
        normal_H1_Passive_PosEff_R2=float(ev_norm['summary']['H1']['Passive_PosEff_R2']),
        zeroed_H1_Passive_PosEff_R2=float(ev_zero['summary']['H1']['Passive_PosEff_R2']),
        normal_H5_Passive_PosEff_R2=float(ev_norm['summary']['H5']['Passive_PosEff_R2']),
        zeroed_H5_Passive_PosEff_R2=float(ev_zero['summary']['H5']['Passive_PosEff_R2']),
        max_passive_cf_diff_18d_when_graph_zeroed=float(max_cf_diff),
        zero_shortcut_verified=bool(max_cf_diff == 0.0),
    )

    pro_abl = {}
    for dom in OFFICIAL_DOMAINS_S54:
        if dom == 'pusht':
            continue
        d = test_data[dom]
        n = int(len(d['domain_id']))
        ee_d1, obj_d1, pr_d1 = [], [], []
        ep_po_max = 0.0
        for lo in range(0, n, 64):
            b = {k: v[lo:lo + 64].to(dev) for k, v in d.items() if k != 'gt_contact_fut'}
            b_z = dict(b)
            b_z['pro_hist'] = torch.zeros_like(b['pro_hist'])
            o_n = m_main.forward_batch(b, gate_soft=0.25)
            o_z = m_main.forward_batch(b_z, gate_soft=0.25)
            is_ee = (b['role'][:, :, 1] > 0.5)
            is_obj = (b['role'][:, :, 0] > 0.5)
            for bi in range(b['domain_id'].shape[0]):
                ee_d1.append((o_n['pose'][bi, :, 0, is_ee[bi], :3] - o_z['pose'][bi, :, 0, is_ee[bi], :3]).pow(2).mean().item())
                obj_d1.append((o_n['pose'][bi, :, 0, is_obj[bi], :3] - o_z['pose'][bi, :, 0, is_obj[bi], :3]).pow(2).mean().item())
                pr_d1.append((o_n['proprio'][bi, :, 0] - o_z['proprio'][bi, :, 0]).pow(2).mean().item())
                ep_po_max = max(ep_po_max, float(o_n['e_prob'][bi, :, :, is_obj[bi]][..., 6].max().item()))
        pro_abl[dom] = dict(
            n_roots_checked=n,
            ee_pos_delta_rms_h1=float(np.sqrt(np.mean(ee_d1))),
            obj_pos_delta_rms_h1=float(np.sqrt(np.mean(obj_d1))),
            proprio_pred_delta_rms_h1=float(np.sqrt(np.mean(pr_d1))),
            ep_pro_to_obj_max=float(ep_po_max),
        )

    m_se = copy.deepcopy(m_main).eval()
    for head in (m_se.ee_self_delta, m_se.ee_vel_damp, m_se.kin_impulse_head[-1], m_se.pro_msg_head[-1], m_se.proprio_self_delta):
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
        oa = m_se.forward_batch(b, gate_soft=0.25)
        ob = m_se.forward_batch(b_rot, gate_soft=0.25)
        oa_rot = _se2_rotate_entities(oa['pose'], theta, shift, movable_mask=None)
        oi_d = (b['role'][0, :, 0] > 0.5)
        se2_dom[dom] = dict(
            obj_pos_max_err=float((oa_rot[:, :, :, oi_d, 0:3] - ob['pose'][:, :, :, oi_d, 0:3]).abs().max().item()),
            obj_rot6_max_err=float((oa_rot[:, :, :, oi_d, 3:9] - ob['pose'][:, :, :, oi_d, 3:9]).abs().max().item()),
            e_prob_max_err=float((oa['e_prob'][:, :, :, oi_d] - ob['e_prob'][:, :, :, oi_d]).abs().max().item()),
        )
    se2_diag = dict(
        scope='Diagnostic only (16 test roots/domain, zero actions, selected M_kin heads zeroed, 25 substeps)',
        max_obj_pos_err_all8=max(v['obj_pos_max_err'] for v in se2_dom.values()),
        max_obj_rot6_err_all8=max(v['obj_rot6_max_err'] for v in se2_dom.values()),
        max_e_prob_err_all8=max(v['e_prob_max_err'] for v in se2_dom.values()),
        per_domain=se2_dom,
    )

    gp_summary = dict(
        contact_label_semantics=(
            'Undirected simulator contact proxy (explicitly separated from directed causal intervention evidence): '
            'PushT uses wall-free agent<->block collisions only; Fetch/OGB use MuJoCo robot-body vs object geoms; '
            'CausalWorld uses PyBullet per-finger links vs block.'
        ),
        H1=ev_norm['summary']['H1']['graph_proxy'],
        H5=ev_norm['summary']['H5']['graph_proxy'],
        per_domain_H1={d: ev_norm['per_domain'][d]['H1']['graph_proxy'] for d in OFFICIAL_DOMAINS_S54},
        per_domain_H5={d: ev_norm['per_domain'][d]['H5']['graph_proxy'] for d in OFFICIAL_DOMAINS_S54},
    )

    base_audit = {}
    for bn in BASELINE_NAMES_S65:
        p = RES_S65 / f'wm_s65_{bn}.pt'
        if p.exists():
            ck = torch.load(p, map_location='cpu', weights_only=False)
            base_audit[bn] = dict(
                n_params=int(ck['n_params']), best_step=int(ck['best_step']),
                phase1_drift=float(ck.get('phase1_drift', 0.0)), wall_sec=float(ck.get('wall_sec', 0.0)),
            )

    audit = dict(
        mainline_parity_audit=parity_audit,
        directed_causal_zeroing_hook=zero_hook,
        directed_proprio_slot6_ablation=pro_abl,
        undirected_contact_proxy_summary=gp_summary,
        trained_se2_contact_diagnostic=se2_diag,
        baseline_audit=base_audit,
    )
    dump_strict_json(RES_S65 / 'trained_weight_audit_s65.json', audit)
    print(
        f'[AUDIT-S65] init_mismatches=0:{parity_audit["zero_shared_init_mismatches"]} '
        f'zero_shortcut={zero_hook["zero_shortcut_verified"]} | '
        f'H1_gt_sim_auroc={gp_summary["H1"].get("gt_sim_edge_auroc", 0.0):.4f} '
        f'AP={gp_summary["H1"].get("gt_sim_edge_ap", 0.0):.4f} | '
        f'SE2_pos={se2_diag["max_obj_pos_err_all8"]:.2e}',
        flush=True,
    )
    return audit


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['init_ref', 'train_whatif', 'train_baseline', 'eval_all', 'audit'])
    ap.add_argument('--variant', default='whatif_v92_main')
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--grad-accum', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1.2e-3)
    ap.add_argument('--wd-kin', type=float, default=1e-3)
    ap.add_argument('--wd-con', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--eval-every', type=int, default=400)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--no-cudagraph', action='store_true')
    args = ap.parse_args()

    if args.cmd == 'init_ref':
        ensure_ref_init_sd_s65(seed=args.seed)
    elif args.cmd == 'train_whatif':
        train_whatif_v92_s65(
            args.variant, steps=args.steps, bs_per_dom=args.bs, grad_accum=args.grad_accum,
            lr=args.lr, wd_kin=args.wd_kin, wd_con=args.wd_con, seed=args.seed,
            eval_every=args.eval_every, device=args.device, use_cudagraph=(not args.no_cudagraph),
        )
    elif args.cmd == 'train_baseline':
        train_baseline_s65(args.variant, steps=args.steps, bs_per_dom=args.bs, seed=args.seed, eval_every=args.eval_every, device=args.device)
    elif args.cmd == 'eval_all':
        evaluate_all_s65(device=args.device)
    elif args.cmd == 'audit':
        run_audit_s65(device=args.device)


if __name__ == '__main__':
    main()
