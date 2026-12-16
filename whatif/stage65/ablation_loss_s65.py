"""Stage 65 Clean Single-Seed Loss-Term Ablations on `WhatIf-v9.2`.

Strict controlled ablation benchmark against Stage 65 `whatif_v92_main` (Full):
  - `ab_v92_no_inv`        : use_inv_loss=False, use_ms_loss=True   (w/o L_inv; inv_act_head kept, 0 grad)
  - `ab_v92_no_ms`         : use_inv_loss=True,  use_ms_loss=False  (w/o L_ms)
  - `ab_v92_no_inv_no_ms`  : use_inv_loss=False, use_ms_loss=False  (w/o L_inv & L_ms; inv_act_head kept, 0 grad)

All 4 groups share 100% identical:
  - Stage 65 8-way-disjoint train/val/test datasets (`data/stage65/`)
  - Exact model architecture (`VARIANTS_S65['whatif_v92_main']`, 2,634,495 params, auxiliary `inv_act_head` retained)
  - Exact parameter initialization (`results/stage65/ref_init_sd_v92.pt`, 0/167 mismatched tensors, max_diff == 0.0)
  - Exact minibatch & multi-start random streams (`seed=6501`, identical `batch_sha256` and `tf_sha256`)
  - Exact optimizer, LR schedule, weight decay, EMA decay, gradient clipping, primary loss weights, steps=5000,
    eval_every=400, and val selection rule (`0.55*H1_PE + 0.35*H5_PE + 0.10*H1_PD`).
"""
import argparse
import hashlib
import json
import math
import time

import numpy as np
import torch

from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage59.official_envs_s59 import GOAL_TOL_PHYS_S59
from whatif.stage59.train_and_eval_s59 import _rms_flat, _rmse_flat
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.train_and_eval_s63 import (
    CW3_DOMAINS,
    _sample_balanced_batch_s63,
    _update_ema,
    compute_decomposed_metrics_s63,
)
from whatif.stage65.collect_official_s65 import RES_S65
from whatif.stage65.train_and_eval_s65 import (
    compute_mid_probes_s65,
    ensure_ref_init_sd_s65,
    load_model_s65,
    load_split_all8_s65,
    predict_cf_jepa_split_s65,
    predict_jepa_split_s65,
    predict_whatif_v92_split,
)
from whatif.stage65.whatif_v92_s65 import (
    BATCH_TRAIN_KEYS_S65,
    CUDAGraphTrainerV92,
    PureNeuralSCMWhatIfV92,
    VARIANTS_S65,
    build_aligned_variant_s65,
    compute_whatif_v92_loss,
)

LOSS_ABLATION_CFGS_S65 = {
    'whatif_v92_main': dict(use_inv_loss=True, use_ms_loss=True),
    'ab_v92_no_inv': dict(use_inv_loss=False, use_ms_loss=True),
    'ab_v92_no_ms': dict(use_inv_loss=True, use_ms_loss=False),
    'ab_v92_no_inv_no_ms': dict(use_inv_loss=False, use_ms_loss=False),
}


def verify_loss_ablation_parity(device: str = 'cuda:0'):
    """Verify algebraic exactness of loss switches, zero grad on disabled inv_act_head, and 0/167 init mismatch."""
    dev = torch.device(device)
    train_data = load_split_all8_s65('train')
    ref_init = ensure_ref_init_sd_s65(seed=6501)
    main_ck = torch.load(RES_S65 / 'wm_s65_whatif_v92_main.pt', map_location='cpu', weights_only=False)
    main_init = main_ck['init_state_dict']

    m = build_aligned_variant_s65('whatif_v92_main', seed=6501, device=dev, ref_init_sd=ref_init)
    sd = m.state_dict()
    assert set(sd.keys()) == set(main_init.keys()), 'State dict keys differ from whatif_v92_main!'
    max_init_diff = max(float((sd[k].cpu().float() - main_init[k].float()).abs().max().item()) for k in sd)
    assert max_init_diff == 0.0, f'Init mismatch vs whatif_v92_main: {max_init_diff}'

    # Put model in eval mode ONLY during algebraic check so contact_dropout=0.03 is deterministic across calls
    m.eval()
    b, _ = _sample_balanced_batch_s63(train_data, 4, np.random.default_rng(123), dev, keys=BATCH_TRAIN_KEYS_S65)
    gs = torch.tensor(0.25, device=dev)
    gw = torch.tensor(0.0, device=dev)
    sr = torch.tensor(1.0, device=dev)

    losses = {}
    parts_full = None
    inv_grad_norms = {}
    for name, lcfg in LOSS_ABLATION_CFGS_S65.items():
        m.zero_grad(set_to_none=True)
        loss, parts = compute_whatif_v92_loss(
            m, b, gs, gw, sr, tf_h=2, huber_beta=2.5, return_parts=True,
            use_inv_loss=lcfg['use_inv_loss'], use_ms_loss=lcfg['use_ms_loss'],
        )
        loss.backward()
        inv_gn = max(
            0.0 if p.grad is None else float(p.grad.abs().max().item())
            for p in m.inv_act_head.parameters()
        )
        inv_grad_norms[name] = inv_gn
        losses[name] = float(loss.item())
        if name == 'whatif_v92_main':
            parts_full = {k: float(v.item()) for k, v in parts.items()}

    l_inv_term = 0.05 * parts_full['l_inv']
    l_ms_term = (
        3.0 * parts_full['l_tf_dyn']
        + 3.5 * parts_full['l_tf_eff_dyn']
        + 2.5 * parts_full['l_tf_ctrl']
        + 2.0 * parts_full['l_tf_pro']
    )
    err_no_inv = abs((losses['whatif_v92_main'] - l_inv_term) - losses['ab_v92_no_inv'])
    err_no_ms = abs((losses['whatif_v92_main'] - l_ms_term) - losses['ab_v92_no_ms'])
    err_no_both = abs((losses['whatif_v92_main'] - l_inv_term - l_ms_term) - losses['ab_v92_no_inv_no_ms'])

    assert err_no_inv < 1e-5, f'no_inv algebraic mismatch: {err_no_inv}'
    assert err_no_ms < 1e-5, f'no_ms algebraic mismatch: {err_no_ms}'
    assert err_no_both < 1e-5, f'no_both algebraic mismatch: {err_no_both}'
    assert inv_grad_norms['ab_v92_no_inv'] == 0.0, f'inv_act_head got grad in no_inv: {inv_grad_norms["ab_v92_no_inv"]}'
    assert inv_grad_norms['ab_v92_no_inv_no_ms'] == 0.0, f'inv_act_head got grad in no_both'
    assert inv_grad_norms['whatif_v92_main'] > 0.0 and inv_grad_norms['ab_v92_no_ms'] > 0.0

    report = dict(
        n_params=int(sum(p.numel() for p in m.parameters())),
        n_tensors_matched=len(sd),
        max_init_diff_vs_main=max_init_diff,
        losses_fp32_eval=losses,
        l_inv_weighted=l_inv_term,
        l_ms_weighted=l_ms_term,
        algebraic_err_no_inv=err_no_inv,
        algebraic_err_no_ms=err_no_ms,
        algebraic_err_no_both=err_no_both,
        inv_act_head_max_abs_grad=inv_grad_norms,
        all_checks_passed=True,
    )
    out_p = RES_S65 / 'loss_ablation_verify_s65.json'
    out_p.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('[VERIFY-LOSS-ABLATION-S65] PASS:', json.dumps(report, indent=2), flush=True)
    return report


def train_loss_ablation_s65(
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
    """Exact mirror of `train_whatif_v92_s65` toggling ONLY `use_inv_loss` / `use_ms_loss`."""
    assert variant_name in ('ab_v92_no_inv', 'ab_v92_no_ms', 'ab_v92_no_inv_no_ms'), (
        f'Expected one of the 3 clean loss ablations, got {variant_name}'
    )
    lcfg = LOSS_ABLATION_CFGS_S65[variant_name]
    use_inv_loss = bool(lcfg['use_inv_loss'])
    use_ms_loss = bool(lcfg['use_ms_loss'])

    RES_S65.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ref_init = ensure_ref_init_sd_s65(seed=seed)
    train_data = load_split_all8_s65('train')
    val_data = load_split_all8_s65('val')

    # Exact `whatif_v92_main` architecture (inv_act_head kept!) + exact shared reference init
    model = build_aligned_variant_s65('whatif_v92_main', seed=seed, device=dev, ref_init_sd=ref_init)
    init_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_eval_model = build_aligned_variant_s65('whatif_v92_main', seed=seed, device=dev, ref_init_sd=ref_init).eval()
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
        cg_trainer = CUDAGraphTrainerV92(
            model, sample_b, grad_accum=grad_accum, huber_beta=huber_beta, use_bf16=True,
            tf_h_choices=(1, 2, 3), use_inv_loss=use_inv_loss, use_ms_loss=use_ms_loss,
        )
        cg_capture_sec = time.monotonic() - tc0

    best_score = -1e9
    best_step = 0
    best_state = None
    best_source = 'ema'
    val_curve = []

    t0 = time.monotonic()
    print(
        f'[TRAIN-LOSS-AB-S65] {variant_name} (use_inv={use_inv_loss}, use_ms={use_ms_loss}, '
        f'{n_params:,} params, cg={cg_trainer is not None} [{cg_capture_sec:.1f}s]) '
        f'steps={steps} bs={bs_per_dom}x{grad_accum} lr={lr} wd=({wd_kin},{wd_con}) seed={seed}',
        flush=True,
    )

    out_p = RES_S65 / f'wm_s65_{variant_name}.pt'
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
                    loss = compute_whatif_v92_loss(
                        model, b, gs_t, gw_t, sr_t, tf_h=tf_h, huber_beta=huber_beta,
                        use_inv_loss=use_inv_loss, use_ms_loss=use_ms_loss,
                    ) / float(grad_accum)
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
                    variant=variant_name,
                    model_cfg=dict(VARIANTS_S65['whatif_v92_main']),
                    loss_cfg=dict(lcfg),
                    state_dict=best_state,
                    init_state_dict=init_sd_cpu,
                    n_params=n_params,
                    seed=int(seed),
                    steps=int(st),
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
                    val_curve=val_curve,
                ), out_p)

    wall_sec = float(time.monotonic() - t0)
    torch.save(dict(
        variant=variant_name,
        model_cfg=dict(VARIANTS_S65['whatif_v92_main']),
        loss_cfg=dict(lcfg),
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
    print(f'[SAVED-LOSS-AB-S65] {out_p} (best_step={best_step} [{best_source}], {wall_sec/steps:.3f}s/step, wall={wall_sec:.1f}s)', flush=True)
    return out_p


@torch.no_grad()
def _extra_subject_rmses(split_data: dict, pred_map: dict, disp_branch_slice=slice(0, 3)):
    """Compute Robot EE & Proprio RMSE / GT RMS (in model and physical units) omitted from base summary."""
    per_domain = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        y_pred_pose, y_pred_pro, _ = pred_map[dom]
        y_true_pose = d['ent_fut'].float()
        y_true_pro = d['pro_fut'].float()
        x0 = d['ent_hist'][:, 2].float()
        p0 = d['pro_hist'][:, 2].float()
        vs = (d['valid_step_fut'] > 0.5)
        role = d['role'][0]
        is_ee = (role[:, 1] > 0.5)
        has_pro = bool(float(role[6, 3].item()) > 0.5)
        spec = GOAL_TOL_PHYS_S59[dom]
        phys_mul = float(spec['scale_to_phys']) * (100.0 if spec['unit'] == 'm' else 1.0)
        phys_unit = 'cm' if spec['unit'] == 'm' else str(spec['unit'])

        dom_out = {}
        for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
            v_b = vs[:, disp_branch_slice, h_idx]
            n_b = int(v_b.shape[1])
            v_p01 = vs[:, 0, h_idx] & vs[:, 1, h_idx]
            v_p02 = vs[:, 0, h_idx] & vs[:, 2, h_idx]
            v_p12 = vs[:, 1, h_idx] & vs[:, 2, h_idx]

            yp_b = y_pred_pose[:, disp_branch_slice, h_idx][v_b]
            yt_b = y_true_pose[:, disp_branch_slice, h_idx][v_b]
            x0_b = x0[:, None].expand(-1, n_b, -1, -1)[v_b]
            dp_p_ee = yp_b[:, is_ee, :3] - x0_b[:, is_ee, :3]
            dp_t_ee = yt_b[:, is_ee, :3] - x0_b[:, is_ee, :3]

            ep_p_ee = torch.cat([
                (y_pred_pose[:, 0, h_idx] - y_pred_pose[:, 1, h_idx])[v_p01][:, is_ee, :3],
                (y_pred_pose[:, 0, h_idx] - y_pred_pose[:, 2, h_idx])[v_p02][:, is_ee, :3],
                (y_pred_pose[:, 1, h_idx] - y_pred_pose[:, 2, h_idx])[v_p12][:, is_ee, :3],
            ], dim=0)
            ep_t_ee = torch.cat([
                (y_true_pose[:, 0, h_idx] - y_true_pose[:, 1, h_idx])[v_p01][:, is_ee, :3],
                (y_true_pose[:, 0, h_idx] - y_true_pose[:, 2, h_idx])[v_p02][:, is_ee, :3],
                (y_true_pose[:, 1, h_idx] - y_true_pose[:, 2, h_idx])[v_p12][:, is_ee, :3],
            ], dim=0)

            ee_disp_rmse = _rmse_flat(dp_p_ee, dp_t_ee)
            ee_disp_gt_rms = _rms_flat(dp_t_ee)
            ee_eff_rmse = _rmse_flat(ep_p_ee, ep_t_ee)
            ee_eff_gt_rms = _rms_flat(ep_t_ee)

            if has_pro:
                pr_p_b = y_pred_pro[:, disp_branch_slice, h_idx][v_b]
                pr_t_b = y_true_pro[:, disp_branch_slice, h_idx][v_b]
                p0_b = p0[:, None].expand(-1, n_b, -1)[v_b]
                pro_disp_rmse = _rmse_flat(pr_p_b - p0_b, pr_t_b - p0_b)
                pro_disp_gt_rms = _rms_flat(pr_t_b - p0_b)
                pr_p_e = torch.cat([
                    (y_pred_pro[:, 0, h_idx] - y_pred_pro[:, 1, h_idx])[v_p01],
                    (y_pred_pro[:, 0, h_idx] - y_pred_pro[:, 2, h_idx])[v_p02],
                    (y_pred_pro[:, 1, h_idx] - y_pred_pro[:, 2, h_idx])[v_p12],
                ], dim=0)
                pr_t_e = torch.cat([
                    (y_true_pro[:, 0, h_idx] - y_true_pro[:, 1, h_idx])[v_p01],
                    (y_true_pro[:, 0, h_idx] - y_true_pro[:, 2, h_idx])[v_p02],
                    (y_true_pro[:, 1, h_idx] - y_true_pro[:, 2, h_idx])[v_p12],
                ], dim=0)
                pro_eff_rmse = _rmse_flat(pr_p_e, pr_t_e)
                pro_eff_gt_rms = _rms_flat(pr_t_e)
            else:
                pro_disp_rmse = pro_disp_gt_rms = pro_eff_rmse = pro_eff_gt_rms = None

            dom_out[h_tag] = dict(
                phys_unit=phys_unit,
                Robot_PosDisp_RMSE=ee_disp_rmse,
                Robot_PosDisp_RMSE_phys=ee_disp_rmse * phys_mul,
                Robot_PosDisp_GT_RMS_phys=ee_disp_gt_rms * phys_mul,
                Robot_PosEff_RMSE=ee_eff_rmse,
                Robot_PosEff_RMSE_phys=ee_eff_rmse * phys_mul,
                Robot_PosEff_GT_RMS_phys=ee_eff_gt_rms * phys_mul,
                Proprio_Disp_RMSE=pro_disp_rmse,
                Proprio_Disp_GT_RMS=pro_disp_gt_rms,
                Proprio_Eff_RMSE=pro_eff_rmse,
                Proprio_Eff_GT_RMS=pro_eff_gt_rms,
            )
        per_domain[dom] = dom_out

    summary = {}
    for h_tag in ('H1', 'H5'):
        summary[h_tag] = dict(
            Robot_PosDisp_RMSE=float(np.mean([per_domain[d][h_tag]['Robot_PosDisp_RMSE'] for d in OFFICIAL_DOMAINS_S54])),
            Robot_PosEff_RMSE=float(np.mean([per_domain[d][h_tag]['Robot_PosEff_RMSE'] for d in OFFICIAL_DOMAINS_S54])),
            Proprio_Disp_RMSE=float(np.mean([per_domain[d][h_tag]['Proprio_Disp_RMSE'] for d in OFFICIAL_DOMAINS_S54 if per_domain[d][h_tag]['Proprio_Disp_RMSE'] is not None])),
            Proprio_Eff_RMSE=float(np.mean([per_domain[d][h_tag]['Proprio_Eff_RMSE'] for d in OFFICIAL_DOMAINS_S54 if per_domain[d][h_tag]['Proprio_Eff_RMSE'] is not None])),
            n_proprio_domains=7,
        )
    return dict(summary=summary, per_domain=per_domain)


def load_any_v92_model(name: str, device):
    if name in ('ab_v92_no_inv', 'ab_v92_no_ms', 'ab_v92_no_inv_no_ms'):
        ck = torch.load(RES_S65 / f'wm_s65_{name}.pt', map_location='cpu', weights_only=False)
        m = PureNeuralSCMWhatIfV92(**ck['model_cfg']).to(device)
        m.load_state_dict(ck['state_dict'], strict=True)
        m.eval()
        return m, None, ck
    return load_model_s65(name, device)


@torch.no_grad()
def evaluate_loss_ablations_s65(device: str = 'cuda:0'):
    """Evaluate all 4 loss-ablation arms + structural ablations + 4 baselines with parity audit & subject RMSEs."""
    dev = torch.device(device)
    val_data = load_split_all8_s65('val')
    test_data = load_split_all8_s65('test')

    ablation_models = [
        'whatif_v92_main', 'ab_v92_no_inv', 'ab_v92_no_ms', 'ab_v92_no_inv_no_ms',
        'ab_v92_no_switch', 'ab_v92_no_graph',
    ]
    all_models = ablation_models + [
        'fork_jepa_s65', 'lewm_s65', 'cf_jepa_s65_prospective', 'cf_jepa_s65_eq6_hindsight',
    ]

    # 1. Parity audit across the 4 clean loss-ablation arms
    main_ck = torch.load(RES_S65 / 'wm_s65_whatif_v92_main.pt', map_location='cpu', weights_only=False)
    ref_init = torch.load(RES_S65 / 'ref_init_sd_v92.pt', map_location='cpu', weights_only=False)
    parity = {}
    for mk in ('whatif_v92_main', 'ab_v92_no_inv', 'ab_v92_no_ms', 'ab_v92_no_inv_no_ms'):
        p = RES_S65 / f'wm_s65_{mk}.pt'
        if not p.exists():
            parity[mk] = dict(completed=False)
            continue
        ck = torch.load(p, map_location='cpu', weights_only=False)
        init_sd = ck['init_state_dict']
        shared = [k for k in ref_init if k in init_sd and ref_init[k].shape == init_sd[k].shape]
        mism = [k for k in shared if float((init_sd[k].float() - ref_init[k].float()).abs().max().item()) > 0.0]
        parity[mk] = dict(
            completed=bool(ck.get('steps', 0) == 5000 and 'batch_sha256' in ck),
            steps=int(ck.get('steps', 0)),
            best_step=int(ck.get('best_step', 0)),
            best_source=str(ck.get('best_source', '')),
            best_val_score=float(ck.get('best_val_score', 0.0)),
            n_params=int(ck['n_params']),
            seed=int(ck['seed']),
            n_shared_init_tensors=len(shared),
            n_mismatched_init_tensors=len(mism),
            batch_sha256_matches_main=bool(ck.get('batch_sha256') == main_ck['batch_sha256']),
            tf_sha256_matches_main=bool(ck.get('tf_sha256') == main_ck['tf_sha256']),
            batch_sha256=str(ck.get('batch_sha256', '')),
            tf_sha256=str(ck.get('tf_sha256', '')),
            loss_cfg=ck.get('loss_cfg', LOSS_ABLATION_CFGS_S65[mk]),
            wall_sec=float(ck.get('wall_sec', 0.0)),
            sec_per_step=float(ck.get('sec_per_step', 0.0)),
        )

    # 2. Full evaluation on val & test
    out = dict(
        parity_audit=parity,
        meta={},
        val={},
        test={},
        mid_probes_test={},
        subject_rmses_test={},
    )
    for mk in all_models:
        ckpt_key = 'cf_jepa_s65' if mk.startswith('cf_jepa_s65') else mk
        p = RES_S65 / f'wm_s65_{ckpt_key}.pt'
        if not p.exists():
            print(f'[SKIP] missing {p}', flush=True)
            continue
        m, rd, ck = load_any_v92_model(mk, dev)
        out['meta'][mk] = dict(
            n_params=int(ck['n_params']),
            best_step=int(ck['best_step']),
            steps=int(ck['steps']),
            best_source=str(ck.get('best_source', 'n/a')),
            wall_sec=float(ck.get('wall_sec', 0.0)),
        )
        for sp_name, sp_data in (('val', val_data), ('test', test_data)):
            if mk in ablation_models:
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
                out['subject_rmses_test'][mk] = _extra_subject_rmses(sp_data, pm, disp_branch_slice=disp_sl)
                h1, h5 = ev['summary']['H1'], ev['summary']['H5']
                ph1, ph5 = probes['summary']['H1'], probes['summary']['H5']
                gp1 = h1.get('graph_proxy', {})
                print(
                    f'[EVAL-S65-AB] {mk:25s} | H1 PE={h1["Passive_PosEff_R2"]*100:+6.2f}% PD={h1["Passive_PosDisp_R2"]*100:+6.2f}% '
                    f'| H5 PE={h5["Passive_PosEff_R2"]*100:+6.2f}% PD={h5["Passive_PosDisp_R2"]*100:+6.2f}% '
                    f'| M-ID-d(Obj)={ph1["M_ID_DELTA_PassivePos3_R2"]*100:+6.2f}%/{ph5["M_ID_DELTA_PassivePos3_R2"]*100:+6.2f}% '
                    f'| AUROC={gp1.get("gt_sim_edge_auroc", float("nan")):.4f} AP={gp1.get("gt_sim_edge_ap", float("nan")):.4f}',
                    flush=True,
                )

    out_json = RES_S65 / 'loss_ablation_eval_s65.json'
    dump_strict_json(out_json, out)
    print(f'[SAVED-STRICT-JSON] {out_json}', flush=True)
    return out


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['verify', 'train', 'eval'])
    ap.add_argument('--variant', default='ab_v92_no_inv')
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--no-cudagraph', action='store_true')
    args = ap.parse_args()

    if args.cmd == 'verify':
        verify_loss_ablation_parity(device=args.device)
    elif args.cmd == 'train':
        train_loss_ablation_s65(
            args.variant, steps=args.steps, device=args.device, use_cudagraph=(not args.no_cudagraph),
        )
    elif args.cmd == 'eval':
        evaluate_loss_ablations_s65(device=args.device)


if __name__ == '__main__':
    main()
