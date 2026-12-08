"""Stage 49 Unified 13-Domain World-Model Training & Counterfactual R^2 Evaluation Suite.

Trains ONE SINGLE SHARED WEIGHT CHECKPOINT across ALL 13 benchmarks simultaneously
(9 Suite-9 domains + 4 New-4 domains = 5 physics engines, ZERO domain IDs, ZERO graph labels!)
for EVERY architecture under matched capacity (~2.7-2.9M params) & matched training budget:
  1. `dense_trans`     -> `cf_jepa_trans` (CF-JEPA Eq. 2 on graphless Transformer)
  2. `dense_wm`        -> `cf_jepa_dense` (CF-JEPA Eq. 2 on graphless Dense-Op)
  3. `fork_jepa_trans` -> Fork-JEPA 3-loss on graphless Transformer
  4. `fork_jepa`       -> Fork-JEPA 3-loss on graphless Dense-Op
  5. `official_egnn`   -> Official `vgsatorras/egnn` (commit e9ca6c0)
  6. `whatif_pure`     -> OUR 100% Strictly Pure-Neural `PureNeuralHyperOpWhatIf`
                          (ZERO SO(3)/Rodrigues, ZERO physics scalars, ZERO cosine-angle threshold!)
  7. `whatif_sim3`     -> Stage 48 Structured `Sim3OpWhatIf` (clean ablation: pure-neural vs geometric bias!)

Evaluates EVERY single shared 13-domain checkpoint on:
  - `All-13 OOD` (`Suite-9 OOD` + `New-4 OOD val`) + per-suite breakdown
  - `New-4 Blind OOD Test` (`data/stage49/{dom}_blind_test.pt`, 512 scenes x 4 branches/dom — strictly held-out!)
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from whatif.effects.fit import paired_actions
from whatif.effects.model import average
from whatif.neural_scm.fit_dir import directed_scm_loss
from whatif.stabilized.fit import robust_sq
from whatif.stage48.collect_data import DATA_DIR as DATA_S48
from whatif.stage48.envs import NEW4_DOMAINS
from whatif.stage48.latent_op_whatif import Sim3OpWhatIf
from whatif.stage48.train_wms_and_r2 import (
    ForkJEPAModel,
    GraphlessTransformerPredictor,
    OfficialEGNNPredictor,
    _compute_r2_metrics,
    _domain_scales,
    _make_retro_batch,
    _sample_batch,
)
from whatif.neural_scm.operator_model import NeuralOpWhatIf
from whatif.suite9.data import ALL_DOMAINS_9, load_9, transfer_split_9
from .manifest import DATA_S49, OUT_S49
from .pure_neural_wm import PureNeuralHyperOpWhatIf, PureNeuralHyperOpWhatIfV2

ALL13_DOMAINS = tuple(ALL_DOMAINS_9) + tuple(NEW4_DOMAINS)
SEED = 20261127

# Common keys shared across ALL 13 domains (Suite-9 + New-4)
COMMON_KEYS = (
    'x', 'fact', 'fa', 'role', 'geom', 'parts', 'part_mask', 'goal',
    'a', 'reset', 'pose', 'widths', 'native_widths', 'nominal_widths', 'end_idx', 'window',
)


def _strip_common(d):
    return {k: d[k] for k in COMMON_KEYS if k in d}


def load_all13_splits():
    """Load unified train, val/id, ood_val, and blind_new4 splits across ALL 13 benchmarks."""
    train_d, val_d, ood_d, blind_n4 = {}, {}, {}, {}
    for dom in ALL_DOMAINS_9:
        train_d[dom] = _strip_common(load_9(dom, 'train', device='cpu'))
        val_d[dom] = _strip_common(load_9(dom, 'val', device='cpu'))
        ood_d[dom] = _strip_common(load_9(dom, transfer_split_9(dom), device='cpu'))
    for dom in NEW4_DOMAINS:
        train_d[dom] = _strip_common(torch.load(DATA_S48 / f'{dom}_train.pt', weights_only=False))
        val_d[dom] = _strip_common(torch.load(DATA_S48 / f'{dom}_id.pt', weights_only=False))
        ood_d[dom] = _strip_common(torch.load(DATA_S48 / f'{dom}_transfer.pt', weights_only=False))
        bp = DATA_S49 / f'{dom}_blind_test.pt'
        if bp.exists():
            blind_n4[dom] = _strip_common(torch.load(bp, weights_only=False))
    return train_d, val_d, ood_d, blind_n4


def build_all13_model(model_kind, dev):
    if model_kind in ('dense_wm', 'dense_wm_v2'):
        m = NeuralOpWhatIf(
            state_dim=9, attr_dim=17, action_dim=7, goal_dim=9, pos_dim=3,
            causal_mode='dense', use_closed_loop=False,
            hops=3, width=52, feature=152, edge_dim=154, rank=4, layout_layers=4, dropout=0.05,
        )
    elif model_kind in ('fork_jepa', 'fork_jepa_v2'):
        m = ForkJEPAModel()
    elif model_kind in ('dense_trans', 'dense_trans_v2'):
        m = GraphlessTransformerPredictor(with_lookback=False)
    elif model_kind in ('fork_jepa_trans', 'fork_jepa_trans_v2'):
        m = GraphlessTransformerPredictor(with_lookback=True)
    elif model_kind == 'official_egnn':
        m = OfficialEGNNPredictor(hidden_nf=192, n_layers=4)
    elif model_kind == 'whatif_pure':
        m = PureNeuralHyperOpWhatIf(
            state_dim=9, attr_dim=17, action_dim=7, goal_dim=9, pos_dim=3,
            hops=3, width=48, feature=144, edge_dim=144, rank=4, layout_layers=4, dropout=0.05, z_op_dim=8,
        )
    elif model_kind == 'whatif_pure_v2':
        m = PureNeuralHyperOpWhatIfV2(
            state_dim=9, attr_dim=17, action_dim=7, goal_dim=9, pos_dim=3,
            hops=3, width=48, feature=144, edge_dim=144, rank=4, layout_layers=4, dropout=0.05, z_op_dim=8,
        )
    elif model_kind in ('whatif_sim3', 'whatif_sim3_v2'):
        m = Sim3OpWhatIf(
            state_dim=9, attr_dim=17, action_dim=7, goal_dim=9, pos_dim=3,
            hops=3, width=48, feature=144, edge_dim=144, rank=4, layout_layers=4, dropout=0.05,
        )
    else:
        raise ValueError(f'Unknown Stage 49 model_kind={model_kind}')
    return m.to(dev)


def train_all13_world_model(model_kind, steps=5200, batch_size=24, lr=8e-4, device='cuda', seed=SEED, force=False):
    OUT_S49.mkdir(parents=True, exist_ok=True)
    ckpt_p = OUT_S49 / f'wm_all13_{model_kind}.pt'
    if ckpt_p.exists() and not force:
        print(f'[SKIP] {ckpt_p.name} already exists.', flush=True)
        return ckpt_p

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    train_data, val_data, _, _ = load_all13_splits()
    scales = _domain_scales(train_data)
    model = build_all13_model(model_kind, dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.08)

    dom_list = list(ALL13_DOMAINS)
    # Give New-4 slightly balanced sampling frequency (4/13 -> ~42% vs 58% Suite-9) so all 13 domains converge evenly
    dom_weights = np.array([1.0 if d in ALL_DOMAINS_9 else 1.5 for d in dom_list], dtype=np.float64)
    dom_weights /= dom_weights.sum()
    rng = np.random.default_rng(seed)

    print(f'\n=== Training UNIFIED ALL-13 [{model_kind}] ({n_params/1e6:.2f}M params) for {steps} steps ===', flush=True)
    t0 = time.monotonic()
    best_val = 1e9
    best_sd = None

    for step in range(1, steps + 1):
        model.train()
        # Deterministic cyclic coverage + mild weight balance across all 13 domains
        dom = dom_list[(step - 1) % len(dom_list)] if (step % 3 != 0) else str(rng.choice(dom_list, p=dom_weights))
        d = _sample_batch(train_data[dom], batch_size, dev)
        sc = scales[dom]
        inv_s2 = 1.0 / (sc * sc)
        valid = (d['role'].sum(dim=-1) > 0.5).float()
        mov = d['role'][..., 0]
        nw = (2.5 * mov + 0.5 * valid)[:, None, None, :, None]

        if model_kind in ('dense_wm', 'dense_trans'):
            # Factual behavior-only training (single logged action branch per step -> exact CF-JEPA base!)
            k_log = int((step - 1) % d['a'].size(1))
            d_sub = dict(d, a=d['a'][:, k_log:k_log + 1], reset=d['reset'][:, k_log:k_log + 1], pose=d['pose'][:, k_log:k_log + 1])
            o = model(d_sub, soft=0.0)
            err = o['pose'] - d_sub['pose']
            loss = inv_s2 * average(robust_sq(err[..., :3], max(2.5, 4.5 * sc)), nw) + 0.4 * average(err[..., 3:].square(), nw)

        elif model_kind in ('fork_jepa', 'fork_jepa_trans'):
            # Exact Fork-JEPA 3-loss objective (anchor + paired fork difference + lookback inverse-dynamics)
            o = model(d, soft=0.0)
            p_err = o['pose'] - d['pose']
            l_anchor = inv_s2 * average(robust_sq(p_err[..., :3], max(2.5, 4.5 * sc)), nw) + 0.4 * average(p_err[..., 3:].square(), nw)
            i, j = paired_actions(d['a'])
            dp_err = (o['pose'][:, i] - o['pose'][:, j]) - (d['pose'][:, i] - d['pose'][:, j])
            l_fork = inv_s2 * (2.0 * average(robust_sq(dp_err[..., :3], max(2.5, 4.5 * sc)), nw)
                               + 2.5 * average(robust_sq(dp_err[:, :, -1, :, :3], max(2.5, 4.5 * sc)), nw[:, :, 0]))
            l_fork_rot = 0.5 * average(dp_err[..., 3:].square(), nw)
            l_lookback = average((o['lookback_a'] - d['a']).square(), valid[:, None, :, None])
            loss = l_anchor + l_fork + l_fork_rot + 0.35 * l_lookback

        elif model_kind == 'official_egnn':
            o = model(d)
            p_err = o['pose'] - d['pose']
            i, j = paired_actions(d['a'])
            dp_err = (o['pose'][:, i] - o['pose'][:, j]) - (d['pose'][:, i] - d['pose'][:, j])
            loss = (
                inv_s2 * (average(robust_sq(p_err[..., :3], max(2.5, 4.5 * sc)), nw)
                          + 2.0 * average(robust_sq(dp_err[..., :3], max(2.5, 4.5 * sc)), nw))
                + 0.4 * average(p_err[..., 3:].square(), nw)
            )

        elif model_kind in ('whatif_pure', 'whatif_sim3'):
            # 100% 0-graph-label, NEVER mutating d['role'], keeping strong directed sparsity (sp_w=0.055)
            # so untouched bodies stay strictly isolated (low CrossTalk) AND matched endpoint dynamic paired loss!
            is_retro_step = (step % 3 == 0) and (d['a'].size(1) >= 4)
            d_in = _make_retro_batch(d, k_log=int(1 + ((step // 3) % 3))) if is_retro_step else d
            soft = max(0.0, 0.90 * (1.0 - (step - 1) / 800.0))
            o = model(
                d_in, soft=soft, detach_dist=True,
                return_fact_rollout=True,
                return_round_trip=(step % 2 == 0),
            )
            loss = directed_scm_loss(
                o, d_in, domain_scale=sc, step=step, warmup=200,
                use_graph_sup=False, rt_w=0.10, sp_w=0.055, asym_w=0.0, pos_dim=3,
            )
            # Matched endpoint paired-effect focus on dynamic & active entities (same signal as Fork-JEPA, 0 extra labels!)
            i, j = paired_actions(d_in['a'])
            dp_end = (o['pose'][:, i, -1, :, :3] - o['pose'][:, j, -1, :, :3]) - (d_in['pose'][:, i, -1, :, :3] - d_in['pose'][:, j, -1, :, :3])
            loss = loss + 1.4 * inv_s2 * average(robust_sq(dp_end, max(2.5, 4.5 * sc)), nw[:, :, 0])
            # Factual rollout reconstruction so closed-loop abduction + test-time MAP lock tightly onto hidden dynamics
            f_err = o['fact_pose'] - d_in['fact'][:, 1:]
            fw = (2.0 * mov + 1.0 * (d_in['role'][..., 1]) + 0.5 * valid)[:, None, :, None]
            loss = loss + 0.50 * inv_s2 * average(robust_sq(f_err[..., :3], max(2.5, 4.5 * sc)), fw)
            if 'z_op' in o:
                loss = loss + 0.002 * average(o['z_op'].square(), valid[..., None])
            elif 'sim3' in o:
                loss = loss + 0.002 * average(o['sim3'].square(), valid[..., None])

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()

        if step % 650 == 0 or step == steps:
            model.eval()
            val_errs = []
            with torch.no_grad():
                for vd in dom_list:
                    vb = _sample_batch(val_data[vd], min(64, len(val_data[vd]['x'])), dev)
                    vo = model(vb) if model_kind == 'official_egnn' else model(vb, soft=0.0)
                    vv = (vb['role'].sum(dim=-1) > 0.5).float()
                    i_v, j_v = paired_actions(vb['a'])
                    dp = (vo['pose'][:, i_v, -1, :, :3] - vo['pose'][:, j_v, -1, :, :3]) - (vb['pose'][:, i_v, -1, :, :3] - vb['pose'][:, j_v, -1, :, :3])
                    vrmse = float(((dp.square().sum(dim=-1) * vv[:, None]).sum() / (vv.sum() * len(i_v)).clamp_min(1.0)).sqrt()) / scales[vd]
                    val_errs.append(vrmse)
            mv = float(np.mean(val_errs))
            if mv < best_val:
                best_val = mv
                best_sd = copy.deepcopy(model.state_dict())
            print(
                f'  [all13:{model_kind:15s}] step {step:4d}/{steps} ({time.monotonic()-t0:5.1f}s) | '
                f'loss={loss.item():.4f} | val_norm_dRMSE={mv:.4f} (best={best_val:.4f})',
                flush=True,
            )

    torch.save(dict(
        model=best_sd if best_sd is not None else model.state_dict(),
        model_kind=model_kind,
        domains=list(ALL13_DOMAINS),
        n_params=n_params,
        steps=steps,
        best_val=best_val,
        seed=seed,
    ), ckpt_p)
    print(f'[SAVED] {ckpt_p} (best val_norm_dRMSE={best_val:.4f})', flush=True)
    return ckpt_p


@torch.no_grad()
def _predict_unified(model, d_cpu, dev, batch_size=64, is_egnn=False, map_steps=0, retro_k_log=None, map_kwargs=None):
    """Unconditional forward / Bayesian MAP prediction (ZERO `if is_rot` switching for pure-neural model!)."""
    n = len(d_cpu['x'])
    preds = []
    mkw = map_kwargs or {}
    for lo in range(0, n, batch_size):
        hi = min(n, lo + batch_size)
        sub_orig = {k: v[lo:hi].to(dev) for k, v in d_cpu.items()}
        sub = _make_retro_batch(sub_orig, k_log=retro_k_log) if retro_k_log is not None else sub_orig
        if map_steps > 0 and hasattr(model, 'abduct_map_joint'):
            lat_ov, _, _ = model.abduct_map_joint(sub, steps=map_steps, **mkw)
            p = model(sub, soft=0.0, latent_override=lat_ov)['pose']
        elif is_egnn:
            p = model(sub)['pose']
        else:
            p = model(sub, soft=0.0)['pose']
        preds.append(p.cpu())
    return torch.cat(preds, dim=0)


def evaluate_all13_r2(device='cuda'):
    dev = torch.device(device)
    OUT_S49.mkdir(parents=True, exist_ok=True)
    _, _, ood_d, blind_n4 = load_all13_splits()

    # Exact apples-to-apples model table using SINGLE shared 13-domain checkpoints!
    model_specs = [
        # (name, ckpt_kind, is_egnn, map_k, is_cfj, retro_k)
        ('official_egnn',      'official_egnn',   True,  0,  False, None),
        ('dense_trans',        'dense_trans',     False, 0,  False, None),
        ('cf_jepa_trans',      'dense_trans',     False, 0,  True,  None),
        ('dense_wm',           'dense_wm',        False, 0,  False, None),
        ('cf_jepa_dense',      'dense_wm',        False, 0,  True,  None),
        ('fork_jepa_trans',    'fork_jepa_trans', False, 0,  False, None),
        ('fork_jepa_tr_ret',   'fork_jepa_trans', False, 0,  False, 1),
        ('fork_jepa_dense',    'fork_jepa',       False, 0,  False, None),
        ('fork_jepa_d_ret',    'fork_jepa',       False, 0,  False, 1),
        ('whatif_pure_k0',     'whatif_pure',     False, 0,  False, None),
        ('whatif_pure_pm10',   'whatif_pure',     False, 10, False, None),
        ('whatif_pure_ret_k0', 'whatif_pure',     False, 0,  False, 1),
        ('whatif_pure_rm10',   'whatif_pure',     False, 10, False, 1),
        ('whatif_sim3_k0',     'whatif_sim3',     False, 0,  False, None),
        ('whatif_sim3_pm10',   'whatif_sim3',     False, 10, False, None),
        ('whatif_sim3_rm10',   'whatif_sim3',     False, 10, False, 1),
    ]

    summary = dict(all13_ood={}, suite9_ood={}, new4_ood_val={}, new4_blind_test={})
    loaded_models = {}
    pred_cache = {}

    for mname, mkind, is_egnn, map_k, is_cfj, retro_k in model_specs:
        ckpt_p = OUT_S49 / f'wm_all13_{mkind}.pt'
        if not ckpt_p.exists():
            print(f'[WARN] Missing {ckpt_p.name}, skipping {mname}.', flush=True)
            continue
        if mkind not in loaded_models:
            mdl = build_all13_model(mkind, dev)
            mdl.load_state_dict(torch.load(ckpt_p, map_location=dev, weights_only=False)['model'])
            mdl.eval()
            loaded_models[mkind] = mdl
        mdl = loaded_models[mkind]

        def _eval_doms(data_dict, doms, tag_key):
            per = {}
            for dom in doms:
                ck = (mkind, tag_key, dom, map_k, retro_k)
                if ck not in pred_cache:
                    pred_cache[ck] = _predict_unified(
                        mdl, data_dict[dom], dev, is_egnn=is_egnn, map_steps=map_k, retro_k_log=retro_k,
                    )
                per[dom] = _compute_r2_metrics(pred_cache[ck], data_dict[dom], cf_jepa_from_dense=is_cfj)
            agg = {
                k: round(float(np.mean([per[d][k] for d in doms])), 2 if 'pct' in k else 4)
                for k in ('cf_outcome_r2_pct', 'cf_effect_r2_pct', 'dyn_outcome_r2_pct', 'delta_rmse', 'crosstalk_rmse')
            }
            return dict(mean=agg, per_domain=per)

        r_all13 = _eval_doms(ood_d, ALL13_DOMAINS, 'ood')
        r_s9 = dict(
            mean={k: round(float(np.mean([r_all13['per_domain'][d][k] for d in ALL_DOMAINS_9])), 2 if 'pct' in k else 4)
                  for k in ('cf_outcome_r2_pct', 'cf_effect_r2_pct', 'dyn_outcome_r2_pct', 'delta_rmse', 'crosstalk_rmse')},
            per_domain={d: r_all13['per_domain'][d] for d in ALL_DOMAINS_9},
        )
        r_n4 = dict(
            mean={k: round(float(np.mean([r_all13['per_domain'][d][k] for d in NEW4_DOMAINS])), 2 if 'pct' in k else 4)
                  for k in ('cf_outcome_r2_pct', 'cf_effect_r2_pct', 'dyn_outcome_r2_pct', 'delta_rmse', 'crosstalk_rmse')},
            per_domain={d: r_all13['per_domain'][d] for d in NEW4_DOMAINS},
        )
        summary['all13_ood'][mname] = r_all13
        summary['suite9_ood'][mname] = r_s9
        summary['new4_ood_val'][mname] = r_n4
        if len(blind_n4) == len(NEW4_DOMAINS):
            r_blind = _eval_doms(blind_n4, NEW4_DOMAINS, 'blind')
            summary['new4_blind_test'][mname] = r_blind
        else:
            r_blind = None

        m13, m9, m4 = r_all13['mean'], r_s9['mean'], r_n4['mean']
        b_str = ''
        if r_blind is not None:
            mb = r_blind['mean']
            b_str = f' | BLIND4 Out={mb["cf_outcome_r2_pct"]:+6.2f}% Eff={mb["cf_effect_r2_pct"]:+6.2f}% Dyn={mb["dyn_outcome_r2_pct"]:+6.2f}% CT={mb["crosstalk_rmse"]:.4f}'
        print(
            f'[ALL13-R2] {mname:18s} | ALL13 Out={m13["cf_outcome_r2_pct"]:+6.2f}% Eff={m13["cf_effect_r2_pct"]:+6.2f}% CT={m13["crosstalk_rmse"]:.4f} '
            f'| S9 Out={m9["cf_outcome_r2_pct"]:+6.2f}% | N4 Out={m4["cf_outcome_r2_pct"]:+6.2f}% Dyn={m4["dyn_outcome_r2_pct"]:+6.2f}% CT={m4["crosstalk_rmse"]:.4f}{b_str}',
            flush=True,
        )

    out_p = OUT_S49 / 'r2_all13_unified.json'
    out_p.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'[SAVED] {out_p}', flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['train', 'eval', 'all'], required=True)
    p.add_argument('--models', nargs='+', default=[
        'whatif_pure', 'whatif_sim3', 'fork_jepa', 'fork_jepa_trans', 'dense_wm', 'dense_trans', 'official_egnn',
    ])
    p.add_argument('--steps', type=int, default=5200)
    p.add_argument('--batch_size', type=int, default=20)
    p.add_argument('--device', default='cuda')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    if args.mode in ('train', 'all'):
        for mk in args.models:
            train_all13_world_model(mk, steps=args.steps, batch_size=args.batch_size, device=args.device, force=args.force)
    if args.mode in ('eval', 'all'):
        evaluate_all13_r2(device=args.device)
