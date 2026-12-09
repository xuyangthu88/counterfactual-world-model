"""Stage 50 Unified 13-Domain Super-Batched Multi-Domain Trainer & R^2 Evaluation Suite.

Matched ~2.81-2.93M parameter budget across ALL architectures:
  - `whatif_v3_neural_exo` : Stage 50 Variant A (100% pure-neural `NeuralExoGate` + Bilinear `z_op` +
                             State-Conditioned `exp(K)*S HyperAct` + `FiLM`, ZERO `fa==0`/SO(3)/angle rules)
  - `whatif_v3_unconstr`   : Stage 50 Variant B (100% pure-neural `NeuralExoGate` + Bilinear `z_op` +
                             State-Conditioned `I+W_a` HyperAct + `FiLM`, ZERO `fa==0`/matrix_exp/rules)
  - `whatif_v3_no_exo`     : Single-factor ablation (`exo_mode='none'`)
  - `whatif_v3_rule_exo`   : Single-factor ablation (`exo_mode='rule_s49'`, Stage 49 `fa==0` branch)
  - `fork_jepa_v3`         : Matched ~2.93M Fork-JEPA (Dense-Op 3-loss)
  - `fork_jepa_trans_v3`   : Matched ~2.89M Fork-JEPA (Transformer 3-loss)
  - `dense_wm_v3`          : Matched ~2.91M Dense-WM (also evaluates `cf_jepa_dense_v3` via Eq. 2)
  - `dense_trans_v3`       : Matched ~2.87M Dense-Trans (also evaluates `cf_jepa_trans_v3` via Eq. 2)

Strict Leak-Free Protocol:
  - Training & checkpoint selection use ONLY `train` and `val` (`load_all13_splits()`).
  - `--eval_split val` evaluates strictly on `all13_ood / suite9_ood / new4_ood_val` (for ablations).
  - `--eval_split confirm` evaluates ONCE after locking models on brand-new `data/stage50/*_confirm_r2.pt`.
"""
import argparse
import copy
import json
import time

import numpy as np
import torch
from torch import nn

from whatif.deltagraph.fit import add_pose_jitter
from whatif.effects.fit import paired_actions
from whatif.effects.model import average
from whatif.neural_scm.model import mlp, symlog, valid_pair_mask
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
from whatif.suite9.data import ALL_DOMAINS_9
from .manifest_s50 import DATA_S50, OUT_S50
from .pure_neural_v3 import PureNeuralSCMWhatIfV3

SEED = 20261127

# 4 exact shape-compatible groups across all 13 domains (keeps peak VRAM < 4.5 GB on shared L40S!)
GROUPS4 = (
    ('cophy', 'ballscf', 'collisioncf'),
    ('causalworld', 'stacking2', 'pickandplace'),
    ('pusht', 'picking', 'multipush2d'),
    ('fetch_push', 'fetch_slide', 'ogbench_cube', 'tworoom'),
)


class ForkJEPADenseV3(nn.Module):
    """Matched ~2.92M Fork-JEPA Dense-Op 3-loss baseline."""

    def __init__(self):
        super().__init__()
        self.backbone = NeuralOpWhatIf(
            state_dim=9, attr_dim=17, action_dim=7, goal_dim=9, pos_dim=3,
            causal_mode='dense', use_closed_loop=False,
            hops=3, width=54, feature=156, edge_dim=158, rank=4, layout_layers=4, dropout=0.05,
        )
        self.lookback = mlp(9 + 9 + 3, 7, 128, dropout=0.05)

    def forward(self, d, soft=0.0):
        o = self.backbone(d, soft=soft)
        x0 = d['x'][:, None].expand(-1, o['pose'].size(1), -1, -1)
        y_end = o['pose'][:, :, -1]
        role = d['role'][:, None].expand(-1, o['pose'].size(1), -1, -1)
        o['lookback_a'] = self.lookback(torch.cat([symlog(x0), symlog(y_end - x0), role], dim=-1))
        return o


def build_v3_model(model_kind, dev):
    if model_kind in ('whatif_v3_neural_exo', 'whatif_v3_dualrung_cayley'):
        m = PureNeuralSCMWhatIfV3(
            width=48, feature=144, edge_dim=144, z_op_dim=16,
            exo_mode='neural', act_mode='cayley_sym', state_cond_op=True,
        )
    elif model_kind == 'whatif_v3_no_exo':
        m = PureNeuralSCMWhatIfV3(
            width=48, feature=144, edge_dim=144, z_op_dim=16,
            exo_mode='none', act_mode='cayley_sym', state_cond_op=True,
        )
    elif model_kind == 'whatif_v3_rule_exo':
        m = PureNeuralSCMWhatIfV3(
            width=48, feature=144, edge_dim=144, z_op_dim=16,
            exo_mode='rule_s49', act_mode='cayley_sym', state_cond_op=True,
        )
    elif model_kind in ('whatif_v3_unconstr', 'whatif_v3_dualrung'):
        m = PureNeuralSCMWhatIfV3(
            width=48, feature=144, edge_dim=144, z_op_dim=16,
            exo_mode='neural', act_mode='unconstrained', state_cond_op=True,
        )
    elif model_kind == 'dense_wm_v3':
        m = NeuralOpWhatIf(
            state_dim=9, attr_dim=17, action_dim=7, goal_dim=9, pos_dim=3,
            causal_mode='dense', use_closed_loop=False,
            hops=3, width=54, feature=156, edge_dim=158, rank=4, layout_layers=4, dropout=0.05,
        )
    elif model_kind == 'fork_jepa_v3':
        m = ForkJEPADenseV3()
    elif model_kind == 'dense_trans_v3':
        m = GraphlessTransformerPredictor(d_model=256, nhead=8, num_layers=4, dim_ff=832, with_lookback=False)
    elif model_kind == 'fork_jepa_trans_v3':
        m = GraphlessTransformerPredictor(d_model=256, nhead=8, num_layers=4, dim_ff=832, with_lookback=True)
    else:
        raise ValueError(f'Unknown v3 model_kind={model_kind}')
    return m.to(dev)


def _sample_superbatch(train_gpu, scales, dom_group, bs, dev):
    keys = list(train_gpu[dom_group[0]].keys())
    chunks = {k: [] for k in keys}
    sc_list = []
    for dom in dom_group:
        d_raw = train_gpu[dom]
        idx = torch.randint(0, len(d_raw['x']), (bs,), device=dev)
        sub = add_pose_jitter({k: d_raw[k][idx] for k in keys}, 0.003)
        for k in keys:
            chunks[k].append(sub[k])
        sc_list.append(torch.full((bs,), float(scales[dom]), device=dev, dtype=torch.float32))
    batch = {k: torch.cat(chunks[k], dim=0) for k in keys}
    sc_vec = torch.cat(sc_list, dim=0)
    return batch, sc_vec


def _group_loss_v3(model_kind, model, d, sc_vec, step, warmup, soft):
    inv_s2 = 1.0 / (sc_vec * sc_vec)
    beta_pos = (4.5 * sc_vec).clamp_min(2.5)
    valid, nw = _balanced_entity_weights(d)

    def _w4(t):
        return t[:, None, None, None, None]

    def _w3(t):
        return t[:, None, None, None]

    if model_kind in ('dense_wm_v3', 'dense_trans_v3'):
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
        l_rot = average(err[..., 3:].square(), nw)
        return l_pos + 0.4 * l_rot

    if model_kind in ('fork_jepa_v3', 'fork_jepa_trans_v3'):
        o = model(d, soft=0.0)
        p_err = o['pose'] - d['pose']
        l_anchor = (
            average(_w4(inv_s2) * _robust_sq_vec(p_err[..., :3], _w4(beta_pos)), nw)
            + 0.4 * average(p_err[..., 3:].square(), nw)
        )
        i, j = paired_actions(d['a'])
        dp_err = (o['pose'][:, i] - o['pose'][:, j]) - (d['pose'][:, i] - d['pose'][:, j])
        l_fork = (
            2.0 * average(_w4(inv_s2) * _robust_sq_vec(dp_err[..., :3], _w4(beta_pos)), nw)
            + 2.8 * average(_w3(inv_s2) * _robust_sq_vec(dp_err[:, :, -1, :, :3], _w3(beta_pos)), nw[:, :, 0])
        )
        l_fork_rot = 0.5 * average(dp_err[..., 3:].square(), nw)
        l_lookback = average((o['lookback_a'] - d['a']).square(), valid[:, None, :, None])
        return l_anchor + l_fork + l_fork_rot + 0.35 * l_lookback

    if model_kind.startswith('whatif_v3_'):
        # 12.5% retrospective batch augmentation (preserves retro fidelity while spending 87.5% on true prospective!)
        is_retro = (step % 8 == 0) and (d['a'].size(1) >= 4)
        d_in = _make_retro_batch(d, k_log=int(1 + ((step // 8) % 3))) if is_retro else d
        o = model(
            d_in, soft=soft, detach_dist=True,
            return_fact_rollout=True,
            return_round_trip=(step % 2 == 0),
        )
        p_err = o['pose'] - d_in['pose']
        loss_pos = average(_w4(inv_s2) * _robust_sq_vec(p_err[..., :3], _w4(beta_pos)), nw)
        loss_rest = average(p_err[..., 3:].square(), nw)

        i, j = paired_actions(d_in['a'])
        dp_err = (o['pose'][:, i] - o['pose'][:, j]) - (d_in['pose'][:, i] - d_in['pose'][:, j])
        loss_diff_pos = average(_w4(inv_s2) * _robust_sq_vec(dp_err[..., :3], _w4(beta_pos)), nw)
        loss_diff_end = average(_w3(inv_s2) * _robust_sq_vec(dp_err[:, :, -1, :, :3], _w3(beta_pos)), nw[:, :, 0])
        loss_diff_l1 = average(dp_err[:, :, -1, :, :3].abs() / _w3(sc_vec), nw[:, :, 0])
        loss_diff_rest = average(dp_err[..., 3:].square(), nw)

        loss = (
            1.0 * loss_pos + 2.0 * loss_diff_pos + 2.8 * loss_diff_end
            + 0.05 * loss_diff_l1
            + 0.60 * (loss_rest + 1.2 * loss_diff_rest)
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

        # 0-label directed causal sparsity + soft anti-reciprocity
        pm = valid_pair_mask(valid)
        sp_w, asym_w = 0.050, 0.015
        if 'dir_edge' in o:
            ep = o['dir_edge'].sigmoid()
            pm_e = pm[:, None, None]
            loss = loss + ramp * (sp_w * average(ep, pm_e) + asym_w * average(ep * ep.transpose(-1, -2), pm_e))
        if 'dir_graph' in o:
            gp = o['dir_graph'].sigmoid()
            loss = loss + ramp * (0.5 * sp_w * average(gp, pm) + 0.5 * asym_w * average(gp * gp.transpose(-1, -2), pm))

        if 'fact_pose' in o:
            f_err = o['fact_pose'] - d_in['fact'][:, 1:]
            loss = loss + 0.55 * average(_w3(inv_s2) * _robust_sq_vec(f_err[..., :3], _w3(beta_pos)), nw[:, 0])
            loss = loss + 0.15 * average(f_err[..., 3:].square(), nw[:, 0])
        # Very gentle L2 reg on z_op (1e-4 instead of Stage 49's crushing 2e-3 so hypernetwork stays active!)
        if 'z_op' in o:
            loss = loss + 1e-4 * average(o['z_op'].square(), valid[..., None])
        return loss

    raise ValueError(model_kind)


def train_v3_model(model_kind, steps=2200, batch_size=8, lr=8e-4, device='cuda', seed=SEED, force=False):
    OUT_S50.mkdir(parents=True, exist_ok=True)
    ckpt_p = OUT_S50 / f'wm_all13_{model_kind}.pt'
    if ckpt_p.exists() and not force:
        print(f'[SKIP] {ckpt_p.name} already exists.', flush=True)
        return ckpt_p

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    train_data, val_data, _, _ = load_all13_splits()
    train_gpu = {dom: {k: v.to(dev) for k, v in d.items()} for dom, d in train_data.items()}
    scales = _domain_scales(train_data)
    dom_list = list(ALL13_DOMAINS)

    model = build_v3_model(model_kind, dev)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())

    warmup = min(180, max(40, steps // 12))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.010, fused=True)

    def lr_fn(s):
        if warmup > 0 and s < warmup:
            return 0.1 + 0.9 * (s / warmup)
        t = min(1.0, (s - warmup) / max(1, steps - warmup))
        return 0.06 + 0.94 * 0.5 * (1.0 + np.cos(np.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    print(
        f'\n=== Training STAGE 50 UNIFIED ALL-13 v3 [{model_kind}] ({n_params/1e6:.2f}M params) '
        f'for {steps} full 13-dom steps ({steps*13} dom-batches, bs={batch_size}/dom) ===',
        flush=True,
    )
    t0 = time.monotonic()
    best_val = 1e9
    best_sd = None
    eval_every = max(200, steps // 11)
    group_weights = [len(g) / float(len(ALL13_DOMAINS)) for g in GROUPS4]

    for step in range(1, steps + 1):
        model.train()
        soft = max(0.0, 0.85 * (1.0 - (step - 1) / 400.0))
        opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        for g_doms, gw in zip(GROUPS4, group_weights):
            d_g, sc_g = _sample_superbatch(train_gpu, scales, g_doms, batch_size, dev)
            if model_kind in ('whatif_v3_dualrung', 'whatif_v3_dualrung_cayley'):
                # Pearl Dual-Rung Training: 50% Rung-3 (concurrent factual exo) + 50% Rung-2 (prospective base transition)
                d_g['has_concurrent_fact'] = (step % 2 == 0)
            l_g = _group_loss_v3(model_kind, model, d_g, sc_g, step, warmup, soft)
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
            with torch.no_grad():
                for vd in dom_list:
                    vb = _sample_batch(val_data[vd], min(64, len(val_data[vd]['x'])), dev)
                    vv = (vb['role'].sum(dim=-1) > 0.5).float()
                    i_v, j_v = paired_actions(vb['a'])
                    for mdl_ev, lst in ((model, val_raw), (ema_model, val_ema)):
                        vo = mdl_ev(vb, soft=0.0)
                        dp = (vo['pose'][:, i_v, -1, :, :3] - vo['pose'][:, j_v, -1, :, :3]) - (vb['pose'][:, i_v, -1, :, :3] - vb['pose'][:, j_v, -1, :, :3])
                        vrmse = float(((dp.square().sum(dim=-1) * vv[:, None]).sum() / (vv.sum() * len(i_v)).clamp_min(1.0)).sqrt()) / scales[vd]
                        lst.append(vrmse)
            mr, me = float(np.mean(val_raw)), float(np.mean(val_ema))
            mv = min(mr, me)
            if mv < best_val:
                best_val = mv
                best_sd = copy.deepcopy((ema_model if me <= mr else model).state_dict())
            print(
                f'  [v3:{model_kind:20s}] step {step:4d}/{steps} ({time.monotonic()-t0:5.1f}s) | '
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
        best_val=best_val,
        train_sec=train_sec,
        seed=seed,
    ), ckpt_p)
    print(f'[SAVED] {ckpt_p} (best val_norm_dRMSE={best_val:.4f}, {train_sec}s)', flush=True)
    return ckpt_p


@torch.no_grad()
def _predict_v3(model, d_cpu, dev, batch_size=64, map_steps=0, retro_k_log=None):
    n = len(d_cpu['x'])
    preds = []
    for lo in range(0, n, batch_size):
        hi = min(n, lo + batch_size)
        sub_orig = {k: v[lo:hi].to(dev) for k, v in d_cpu.items()}
        sub = _make_retro_batch(sub_orig, k_log=retro_k_log) if retro_k_log is not None else sub_orig
        if map_steps > 0 and hasattr(model, 'abduct_map_joint'):
            lat_ov, _, _ = model.abduct_map_joint(sub, steps=map_steps)
            p = model(sub, soft=0.0, latent_override=lat_ov)['pose']
        else:
            p = model(sub, soft=0.0)['pose']
        preds.append(p.cpu())
    return torch.cat(preds, dim=0)


def evaluate_v3_r2(eval_split='val', models=None, device='cuda', out_name=None):
    """Evaluate v3 models strictly on `val` (all13_ood/suite9_ood/new4_ood_val) OR locked `confirm`!"""
    dev = torch.device(device)
    OUT_S50.mkdir(parents=True, exist_ok=True)
    _, _, ood_d, _ = load_all13_splits()

    confirm_n4 = {}
    if eval_split == 'confirm':
        for dom in NEW4_DOMAINS:
            p = DATA_S50 / f'{dom}_confirm_r2.pt'
            assert p.exists(), f'Missing brand-new confirm R^2 split: {p}'
            confirm_n4[dom] = torch.load(p, map_location='cpu', weights_only=False)

    all_specs = [
        ('official_egnn',               'official_egnn',        0, False, None),
        ('dense_trans_v3',              'dense_trans_v3',       0, False, None),
        ('cf_jepa_trans_v3',            'dense_trans_v3',       0, True,  None),
        ('dense_wm_v3',                 'dense_wm_v3',          0, False, None),
        ('cf_jepa_dense_v3',            'dense_wm_v3',          0, True,  None),
        ('fork_jepa_trans_v3',          'fork_jepa_trans_v3',   0, False, None),
        ('fork_jepa_dense_v3',          'fork_jepa_v3',         0, False, None),
        ('whatif_v3_no_exo_k0',         'whatif_v3_no_exo',     0, False, None),
        ('whatif_v3_rule_exo_k0',       'whatif_v3_rule_exo',   0, False, None),
        ('whatif_v3_unconstr_k0',       'whatif_v3_unconstr',   0, False, None),
        ('whatif_v3_unconstr_pm8',      'whatif_v3_unconstr',   8, False, None),
        ('whatif_v3_unconstr_rm8',      'whatif_v3_unconstr',   8, False, 1),
        ('whatif_v3_dualrung_k0',       'whatif_v3_dualrung',   0, False, None),
        ('whatif_v3_dualrung_pm8',      'whatif_v3_dualrung',   8, False, None),
        ('whatif_v3_dualrung_rm8',      'whatif_v3_dualrung',   8, False, 1),
        ('whatif_v3_dualrung_cayley_k0',  'whatif_v3_dualrung_cayley', 0, False, None),
        ('whatif_v3_dualrung_cayley_pm8', 'whatif_v3_dualrung_cayley', 8, False, None),
        ('whatif_v3_dualrung_cayley_rm8', 'whatif_v3_dualrung_cayley', 8, False, 1),
        ('whatif_v3_neural_exo_k0',     'whatif_v3_neural_exo', 0, False, None),
        ('whatif_v3_neural_exo_pm8',    'whatif_v3_neural_exo', 8, False, None),
        ('whatif_v3_neural_exo_rm8',    'whatif_v3_neural_exo', 8, False, 1),
    ]
    def _ckpt_path(mk):
        return (OUT_S49 / 'wm_all13_official_egnn.pt') if mk == 'official_egnn' else (OUT_S50 / f'wm_all13_{mk}.pt')

    if models is not None:
        mset = set(models)
        specs = [s for s in all_specs if (s[0] in mset or s[1] in mset)]
    else:
        specs = [s for s in all_specs if _ckpt_path(s[1]).exists()]

    splits = dict(all13_ood=ood_d, suite9_ood={d: ood_d[d] for d in ALL_DOMAINS_9}, new4_ood_val={d: ood_d[d] for d in NEW4_DOMAINS})
    if eval_split == 'confirm':
        splits['new4_confirm'] = confirm_n4

    summary = {sp: {} for sp in splits}
    loaded, pred_cache = {}, {}

    for tag, mk, map_k, is_cfj, rk in specs:
        ck_p = _ckpt_path(mk)
        if not ck_p.exists():
            print(f'[WARN] Missing {ck_p}, skipping {tag}.', flush=True)
            continue
        if mk not in loaded:
            m = build_all13_model(mk, dev) if mk == 'official_egnn' else build_v3_model(mk, dev)
            m.load_state_dict(torch.load(ck_p, map_location=dev, weights_only=False)['model'])
            m.eval()
            loaded[mk] = m
        mdl = loaded[mk]

        for sp_name, dom_dict in splits.items():
            per_dom = {}
            for dom, d_cpu in dom_dict.items():
                ckey = (mk, map_k, rk, sp_name, dom)
                if ckey not in pred_cache:
                    pred_cache[ckey] = _predict_v3(mdl, d_cpu, dev, batch_size=64, map_steps=map_k, retro_k_log=rk)
                per_dom[dom] = _compute_r2_metrics(pred_cache[ckey], d_cpu, cf_jepa_from_dense=is_cfj)
            keys = list(next(iter(per_dom.values())).keys())
            mean_m = {k: round(float(np.mean([per_dom[d][k] for d in per_dom])), 4) for k in keys}
            summary[sp_name][tag] = dict(mean=mean_m, per_domain=per_dom)

        m13 = summary['all13_ood'][tag]['mean']
        ms9 = summary['suite9_ood'][tag]['mean']
        mn4_key = 'new4_confirm' if eval_split == 'confirm' else 'new4_ood_val'
        mn4 = summary[mn4_key][tag]['mean']
        tw = summary[mn4_key][tag]['per_domain']['tworoom']
        print(
            f'[S50-R2:{tag:26s}] ALL13 Out={m13["cf_outcome_r2_pct"]:+5.2f}% Eff={m13["cf_effect_r2_pct"]:+5.2f}% Dyn={m13["dyn_outcome_r2_pct"]:+5.2f}% CT={m13["crosstalk_rmse"]:.4f} | '
            f'S9 Out={ms9["cf_outcome_r2_pct"]:+5.2f}% | {mn4_key.upper()} Out={mn4["cf_outcome_r2_pct"]:+5.2f}% Eff={mn4["cf_effect_r2_pct"]:+5.2f}% Dyn={mn4["dyn_outcome_r2_pct"]:+5.2f}% CT={mn4["crosstalk_rmse"]:.4f} '
            f'(TwoRoom Out={tw["cf_outcome_r2_pct"]:+5.1f}% Eff={tw["cf_effect_r2_pct"]:+5.1f}%)',
            flush=True,
        )

    out_fn = out_name or (f'r2_all13_v3_{eval_split}.json')
    out_p = OUT_S50 / out_fn
    out_p.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['train', 'eval'], required=True)
    p.add_argument('--models', nargs='+', default=['whatif_v3_neural_exo'])
    p.add_argument('--steps', type=int, default=2200)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--lr', type=float, default=8e-4)
    p.add_argument('--eval_split', choices=['val', 'confirm'], default='val')
    p.add_argument('--out_name', default=None)
    p.add_argument('--device', default='cuda')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    if args.mode == 'train':
        for mk in args.models:
            train_v3_model(mk, steps=args.steps, batch_size=args.batch_size, lr=args.lr, device=args.device, force=args.force)
    else:
        evaluate_v3_r2(eval_split=args.eval_split, models=args.models if args.models != ['all'] else None, device=args.device, out_name=args.out_name)
