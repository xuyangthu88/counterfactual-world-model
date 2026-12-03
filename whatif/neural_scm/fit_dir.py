"""Stage 40: Train 100% Pure-Neural Native Directed Causal Graph World Model (DirectedNeuralOpWhatIf)
under the EXACT SAME budget, seed, data, and supervision protocol as NeuralOpWhatIf (ZERO extra labels!)
for a rigorous head-to-head Undirected vs Native Directed Causal Graph comparison."""
import argparse
import copy
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from whatif.deltagraph.fit import add_pose_jitter
from whatif.effects.calibrate import loss as cal_loss
from whatif.effects.collect import ROOT
from whatif.effects.data import subset
from whatif.effects.fit import paired_actions, validation
from whatif.effects.model import average
from whatif.mechanism.model import labeled
from whatif.shortstep.augment import rotate_layouts
from whatif.shortstep.data import paired_removal
from whatif.shortstep.fit import edit_loss
from whatif.stabilized.fit import domain_rms_scales, robust_sq, update_ema
from whatif.suite6.data import ALL_DOMAINS_7
from whatif.suite9.data import ALL_DOMAINS_9, load_9
from .directed_model import DirectedNeuralOpWhatIf
from .model import valid_pair_mask

OUT = ROOT / 'results/neural_scm'
SEED = 20261127

DIR_CONFIGS = {
    'dnop_shared7_s1': dict(
        domains=ALL_DOMAINS_7, causal_mode='full', use_closed_loop=True, use_graph_sup=True,
        hops=3, width=48, feature=144, edge_dim=144, rank=4, layout_layers=4, dropout=0.07,
        steps=3000, seed=SEED, lr=0.0008, clip=1.5, warmup=150, soft_steps=500,
        rt_w=0.08, sp_w=0.008, asym_w=0.015, rot_prob=0.25,
    ),
    'dnop_shared7_unsup': dict(
        domains=ALL_DOMAINS_7, causal_mode='full', use_closed_loop=True, use_graph_sup=False,
        hops=3, width=48, feature=144, edge_dim=144, rank=4, layout_layers=4, dropout=0.07,
        steps=3000, seed=SEED, lr=0.0008, clip=1.5, warmup=150, soft_steps=600,
        rt_w=0.08, sp_w=0.07, asym_w=0.020, rot_prob=0.25,
    ),
    'dnop_shared9_s1': dict(
        domains=ALL_DOMAINS_9, causal_mode='full', use_closed_loop=True, use_graph_sup=True,
        hops=3, width=48, feature=144, edge_dim=144, rank=4, layout_layers=4, dropout=0.07,
        steps=3300, seed=SEED, lr=0.0008, clip=1.5, warmup=150, soft_steps=550,
        rt_w=0.08, sp_w=0.008, asym_w=0.015, rot_prob=0.25,
    ),
    'dnop_shared9_free': dict(
        domains=ALL_DOMAINS_9, causal_mode='full', use_closed_loop=True, use_graph_sup=True,
        hops=3, width=48, feature=144, edge_dim=144, rank=4, layout_layers=4, dropout=0.07,
        steps=3300, seed=SEED, lr=0.0008, clip=1.5, warmup=150, soft_steps=550,
        rt_w=0.08, sp_w=0.0, asym_w=0.0, rot_prob=0.25,
    ),
    'dnop_shared9_unsup': dict(
        domains=ALL_DOMAINS_9, causal_mode='full', use_closed_loop=True, use_graph_sup=False,
        hops=3, width=48, feature=144, edge_dim=144, rank=4, layout_layers=4, dropout=0.07,
        steps=3300, seed=SEED, lr=0.0008, clip=1.5, warmup=150, soft_steps=600,
        rt_w=0.08, sp_w=0.07, asym_w=0.020, rot_prob=0.25,
    ),
    'dnop_unseen_pusht6': dict(
        domains=('cophy', 'ballscf', 'collisioncf', 'causalworld', 'stacking2', 'pickandplace'),
        causal_mode='full', use_closed_loop=True, use_graph_sup=True,
        hops=3, width=48, feature=144, edge_dim=144, rank=4, layout_layers=4, dropout=0.07,
        steps=2700, seed=SEED, lr=0.0008, clip=1.5, warmup=150, soft_steps=500,
        rt_w=0.08, sp_w=0.008, asym_w=0.015, rot_prob=0.25,
    ),
}


def build_dir_model(kind):
    cfg = DIR_CONFIGS[kind]
    return DirectedNeuralOpWhatIf(
        state_dim=9, attr_dim=17, action_dim=7, goal_dim=9, pos_dim=3,
        causal_mode=cfg['causal_mode'],
        use_closed_loop=cfg['use_closed_loop'],
        hops=cfg['hops'],
        width=cfg['width'],
        feature=cfg['feature'],
        edge_dim=cfg['edge_dim'],
        rank=cfg['rank'],
        layout_layers=cfg['layout_layers'],
        dropout=cfg['dropout'],
    )


def directed_scm_loss(o, d, domain_scale, step, warmup=150, use_graph_sup=True,
                      rt_w=0.08, sp_w=0.008, asym_w=0.015, pos_dim=3):
    """Exact same prediction, counterfactual difference, round-trip & contact-union supervision
    as op_scm_loss (ZERO extra directed labels!), plus gentle directed parsimony (soft 2-cycle
    anti-reciprocal penalty) so directionality i -> j emerges purely from counterfactual dynamics."""
    inv_s2 = 1.0 / (domain_scale ** 2)
    beta_pos = max(2.5, 4.5 * float(domain_scale))
    valid = (d['valid'] if 'valid' in d else (d['role'].sum(dim=-1) > 0.5).float())
    mov = d['role'][..., 0] if 'role' in d else valid
    node_w = (2.5 * mov + 0.5 * valid)[:, None, None, :, None]

    p_err = o['pose'] - d['pose']
    loss_pos = average(robust_sq(p_err[..., :pos_dim], beta_pos), node_w)
    loss_rest = average(p_err[..., pos_dim:].square(), node_w)

    i, j = paired_actions(d['a'])
    dp_err = (o['pose'][:, i] - o['pose'][:, j]) - (d['pose'][:, i] - d['pose'][:, j])
    pair_w = (2.5 * mov + 0.5 * valid)[:, None, None, :, None]
    loss_diff_pos = average(robust_sq(dp_err[..., :pos_dim], beta_pos), pair_w)
    loss_diff_end = average(robust_sq(dp_err[:, :, -1, :, :pos_dim], beta_pos), pair_w[:, :, 0])
    loss_diff_l1 = average(dp_err[:, :, -1, :, :pos_dim].abs(), pair_w[:, :, 0]) / domain_scale
    loss_diff_rest = average(dp_err[..., pos_dim:].square(), pair_w)

    loss = (
        inv_s2 * (1.0 * loss_pos + 2.0 * loss_diff_pos + 2.8 * loss_diff_end)
        + 0.05 * loss_diff_l1
        + 0.60 * (loss_rest + 1.2 * loss_diff_rest)
    )

    if 'native' in o and 'native_pose' in d:
        n_err = o['native']['pose'] - d['native_pose']
        loss_npos = average(robust_sq(n_err[..., :pos_dim], beta_pos), node_w)
        loss_nrest = average(n_err[..., pos_dim:].square(), node_w)
        ndp_err = (o['native']['pose'][:, i] - o['native']['pose'][:, j]) - (d['native_pose'][:, i] - d['native_pose'][:, j])
        loss_ndiff = average(robust_sq(ndp_err[..., :pos_dim], beta_pos), pair_w)
        loss = loss + inv_s2 * (0.75 * loss_npos + 1.25 * loss_ndiff) + 0.35 * loss_nrest

    if 'reward' in d:
        loss = loss + 0.35 * (o['reward'] - d['reward']).square().mean()
        if 'native' in o and 'native_reward' in d:
            loss = loss + 0.25 * (o['native']['reward'] - d['native_reward']).square().mean()

    if 'fact_pose' in o:
        f_err = o['fact_pose'] - d['fact'][:, 1:]
        fw = (2.5 * mov + 0.5 * valid)[:, None, :, None]
        loss = loss + 0.35 * inv_s2 * average(robust_sq(f_err[..., :pos_dim], beta_pos), fw)
        loss = loss + 0.15 * average(f_err[..., pos_dim:].square(), fw)

    if rt_w > 0.0 and 'rt_m' in o:
        rt_mse = average((o['rt_m'] - o['m'].detach()).square(), valid[..., None])
        rt_kl = average(
            (o['probs'].detach() * (o['probs'].detach().clamp_min(1e-7).log() - o['rt_probs'].clamp_min(1e-7).log())).sum(-1),
            valid,
        )
        loss = loss + rt_w * (rt_mse + 0.25 * rt_kl)

    loss = loss + 0.04 * average(o['innovation'].square(), valid[:, None, :, None])
    loss = loss + 0.002 * average(o['kl'], valid[..., None])
    loss = loss - 0.004 * o['mech_entropy']

    pm = valid_pair_mask(valid)
    ramp = min(1.0, max(0.0, (step - warmup) / 400.0))
    p_dir = o['native']['dir_edge'].sigmoid() if ('native' in o and 'dir_edge' in o['native']) else o['dir_edge'].sigmoid()
    p_fdir = o['dir_graph'].sigmoid()

    if use_graph_sup:
        em = labeled(d['role'])
        # Noisy-OR contact supervision: requires >=1 directed edge if contact=1, closes BOTH if contact=0!
        loss = loss + 0.25 * average(F.binary_cross_entropy_with_logits(o['edge'], d['edge'], reduction='none'), em[:, None, None])
        loss = loss + 0.15 * average(F.binary_cross_entropy_with_logits(o['graph'], d['fe'], reduction='none'), em)
        if 'native' in o and 'native_edge' in d:
            loss = loss + 0.25 * average(F.binary_cross_entropy_with_logits(o['native']['edge'], d['native_edge'], reduction='none'), em[:, None, None])
        if 'fact_edge' in o:
            loss = loss + 0.08 * average(F.binary_cross_entropy_with_logits(o['fact_edge'].amax(dim=1), d['fe'], reduction='none'), em)
        # Gentle directed parsimony (soft 2-cycle anti-reciprocal + mild directed sparsity)
        if asym_w > 0.0 or sp_w > 0.0:
            anti_recip = average(p_dir * p_dir.transpose(-1, -2), pm[:, None, None])
            anti_recip_f = average(p_fdir * p_fdir.transpose(-1, -2), pm)
            sp_dir = average(p_dir, pm[:, None, None])
            loss = loss + ramp * (asym_w * (anti_recip + 0.5 * anti_recip_f) + sp_w * sp_dir)
    elif sp_w > 0.0:
        sp_dyn = average(p_dir, pm[:, None, None])
        sp_fact = average(p_fdir, pm)
        ent = -(p_dir * p_dir.clamp_min(1e-6).log() + (1.0 - p_dir) * (1.0 - p_dir).clamp_min(1e-6).log())
        smooth = (p_dir[:, :, 1:] - p_dir[:, :, :-1]).square()
        anti_recip = average(p_dir * p_dir.transpose(-1, -2), pm[:, None, None])
        anti_recip_f = average(p_fdir * p_fdir.transpose(-1, -2), pm)
        loss = loss + ramp * (
            sp_w * (sp_dyn + 0.5 * sp_fact + 0.15 * average(ent, pm[:, None, None]) + 0.20 * average(smooth, pm[:, None, None]))
            + asym_w * (anti_recip + 0.5 * anti_recip_f)
        )
    return loss


def fit(kind):
    dev = 'cuda'
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    cfg = DIR_CONFIGS[kind]
    torch.manual_seed(cfg['seed'])
    domains = cfg['domains']

    train_data = {dom: load_9(dom, 'train', dev, labels=True) for dom in domains}
    valid_data = {dom: load_9(dom, 'val', dev, labels=False) for dom in domains}
    scales = domain_rms_scales(train_data)
    val_scales = domain_rms_scales(valid_data)
    max_n = max(len(d['x']) for d in train_data.values())
    base_bs = 16 if len(domains) <= 7 else 13
    batch_sizes = {dom: max(8, min(base_bs, int(round(base_bs * len(d['x']) / max_n))))
                   for dom, d in train_data.items()}
    print(f'{kind} [DIRECTED] domains={domains} sup={cfg["use_graph_sup"]} scales={scales} batch_sizes={batch_sizes}', flush=True)

    model = build_dir_model(kind).to(dev)
    ema_model = copy.deepcopy(model).eval()
    print(f'{kind} params={sum(p.numel() for p in model.parameters()):,}', flush=True)

    steps = cfg['steps']
    warmup = cfg['warmup']
    soft_steps = float(cfg['soft_steps'])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=0.015, fused=True)

    def lr_fn(s):
        if warmup > 0 and s < warmup:
            return 0.1 + 0.9 * (s / warmup)
        t = min(1.0, (s - warmup) / max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    best = float('inf')
    history = []
    start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)

    for step in range(1, steps + 1):
        model.train()
        soft = max(0.0, 0.85 * (1.0 - (step - 1) / soft_steps)) if soft_steps > 0 else 0.0
        opt.zero_grad(set_to_none=True)
        values = []
        for dom, d in train_data.items():
            bs = batch_sizes[dom]
            batch = subset(d, torch.randint(len(d['x']), (bs,), device=dev))
            geom_save, parts_save, pmask_save = batch['geom'], batch['parts'], batch['part_mask']
            batch = rotate_layouts(batch, cfg['rot_prob'])
            batch['geom'], batch['parts'], batch['part_mask'] = geom_save, parts_save, pmask_save
            batch = add_pose_jitter(batch, 0.003)

            if cfg['use_graph_sup']:
                removed, target = paired_removal(batch)
            else:
                removed, target = None, None

            o = model(
                batch, removed, soft=soft, native=True, detach_dist=True,
                return_fact_rollout=cfg['use_closed_loop'],
                return_round_trip=(cfg['rt_w'] > 0.0 and (step % 2 == 0)),
            )
            loss = directed_scm_loss(
                o, batch, scales[dom], step=step, warmup=warmup,
                use_graph_sup=cfg['use_graph_sup'],
                rt_w=cfg['rt_w'], sp_w=cfg['sp_w'], asym_w=cfg['asym_w'],
            )
            if cfg['use_graph_sup'] and removed is not None:
                e_loss = edit_loss(o['native']['edge_effect'][:, :, 0], target, removed, batch, batch['native_widths'])
                loss = loss + 0.70 * e_loss / scales[dom]
            (loss / len(domains)).backward()
            values.append(loss.detach())

        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip'])
        if torch.isfinite(gnorm):
            opt.step()
        else:
            opt.zero_grad(set_to_none=True)
        sched.step()
        update_ema(ema_model, model, min(0.995, (1.0 + step) / (10.0 + step)))

        if step % 150 == 0 or step == steps:
            metrics_raw = validation(model, valid_data)
            metrics_ema = validation(ema_model, valid_data)
            crit_raw = float(np.mean([v / val_scales[k] for k, v in metrics_raw.items()]))
            crit_ema = float(np.mean([v / val_scales[k] for k, v in metrics_ema.items()]))
            use_ema = crit_ema <= crit_raw
            criterion = crit_ema if use_ema else crit_raw
            metrics = metrics_ema if use_ema else metrics_raw
            if criterion < best:
                best = criterion
                chosen = ema_model if use_ema else model
                torch.save(dict(
                    model=chosen.state_dict(), step=step, used_ema=use_ema,
                    domains=list(domains), kind=kind, seed=cfg['seed'],
                    domain_scales=scales, val_scales=val_scales, directed=True,
                ), OUT / f'{kind}.pt')
            record = dict(step=step, loss=float(torch.stack(values).mean()),
                          validation=metrics, criterion=criterion, used_ema=use_ema,
                          seconds=round(time.monotonic() - start, 1))
            history.append(record)
            print(kind, dict(step=step, loss=round(record['loss'], 3),
                             val={k: round(v, 4) for k, v in metrics.items()},
                             crit=round(criterion, 4), ema=use_ema, sec=record['seconds']), flush=True)
            (OUT / f'{kind}-fit.json').write_text(json.dumps(history, indent=2) + '\n')


def calibrate_model(kind):
    dev = 'cuda'
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    cfg = DIR_CONFIGS[kind]
    torch.manual_seed(cfg['seed'])
    domains = cfg['domains']
    ckpt = torch.load(OUT / f'{kind}.pt', map_location=dev)
    model = build_dir_model(kind).to(dev)
    model.load_state_dict(ckpt['model'])
    model.eval().requires_grad_(False)
    for head in (model.position_dist, model.reward_dist, model.regime):
        head.requires_grad_(True)

    cal_steps = 1200
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.0020, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cal_steps, eta_min=0.0002)
    tr = {d: load_9(d, 'train', dev, labels=False) for d in domains}
    va = {d: load_9(d, 'val', dev, labels=False) for d in domains}
    log = []
    best = float('inf')
    for st in range(1, cal_steps + 1):
        rows = [subset(d, torch.randint(len(d['x']), (18,), device=dev)) for d in tr.values()]
        obj = torch.stack([cal_loss(model, d) for d in rows]).mean()
        if not torch.isfinite(obj):
            continue
        opt.zero_grad(set_to_none=True)
        obj.backward()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 3.0)
        opt.step()
        sched.step()
        if st % 150 == 0 or st == cal_steps:
            with torch.no_grad():
                vals = {d: float(cal_loss(model, b)) for d, b in va.items()}
            val_mean = sum(vals.values()) / len(vals)
            if np.isfinite(val_mean) and val_mean < best:
                best = val_mean
                torch.save(dict(ckpt, model=model.state_dict(), calibration_step=st),
                           OUT / f'{kind}-calibrated.pt')
            log.append(dict(step=st, validation=vals, value=val_mean))
            print(kind, 'cal', log[-1], flush=True)
            (OUT / f'{kind}-calibration.json').write_text(json.dumps(log, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('kind', choices=tuple(DIR_CONFIGS))
    p.add_argument('--calibrate', action='store_true')
    args = p.parse_args()
    if args.calibrate:
        calibrate_model(args.kind)
    else:
        fit(args.kind)
