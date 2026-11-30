"""Stage 37: Train LieContactDeltaGraphWorld across all 7 benchmarks + controlled ablations."""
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
from whatif.effects.fit import directed_truth, paired_actions, validation
from whatif.effects.model import average
from whatif.mechanism.model import labeled, pairmask
from whatif.shortstep.augment import rotate_layouts
from whatif.shortstep.data import paired_removal
from whatif.shortstep.fit import edit_loss, step_delta
from whatif.stabilized.fit import domain_rms_scales, robust_sq, update_ema
from whatif.suite6.data import ALL_DOMAINS_7, load_7
from .model import LieContactDeltaGraphWorld

OUT = ROOT / 'results/liecontact'
SEED = 20261127

CONFIGS = {
    'lc_shared7_sub2': dict(
        domains=ALL_DOMAINS_7, use_delta_prop=True, use_exo=True, use_substep=True,
        hops=2, width=36, feature=112, dropout=0.08, layout_layers=4,
        steps=3000, seed=SEED, lr=0.0009, clip=2.0,
    ),
    'lc_shared7_sub2_s2': dict(
        domains=ALL_DOMAINS_7, use_delta_prop=True, use_exo=True, use_substep=True,
        hops=2, width=36, feature=112, dropout=0.08, layout_layers=4,
        steps=2700, seed=20270101, lr=0.00085, clip=2.0,
    ),
    'lc_shared7_sub2_w40': dict(
        domains=ALL_DOMAINS_7, use_delta_prop=True, use_exo=True, use_substep=True,
        hops=2, width=40, feature=128, dropout=0.09, layout_layers=4,
        steps=2700, seed=20270101, lr=0.00075, clip=1.5, warmup=150, soft_steps=500,
        de_l1=0.04, rot_scale=0.80,
    ),
    'lc_unseen_pickandplace6': dict(
        domains=('cophy', 'ballscf', 'collisioncf', 'causalworld', 'stacking2', 'pusht'),
        use_delta_prop=True, use_exo=True, use_substep=True,
        hops=2, width=32, feature=96, dropout=0.08, layout_layers=4,
        steps=2400, seed=SEED, lr=0.00085, clip=1.8, warmup=100, soft_steps=450,
    ),
    'lc_unseen_collisioncf6': dict(
        domains=('cophy', 'ballscf', 'causalworld', 'stacking2', 'pickandplace', 'pusht'),
        use_delta_prop=True, use_exo=True, use_substep=True,
        hops=2, width=32, feature=96, dropout=0.08, layout_layers=4,
        steps=2100, seed=SEED, lr=0.00085, clip=1.8, warmup=100, soft_steps=450,
    ),
    'lc_shared7_nosub': dict(
        domains=ALL_DOMAINS_7, use_delta_prop=True, use_exo=True, use_substep=False,
        hops=3, width=36, feature=112, dropout=0.08, layout_layers=4,
        steps=3000, seed=SEED, lr=0.0009, clip=2.0,
    ),
    'lc_shared7_nosub_w40': dict(
        domains=ALL_DOMAINS_7, use_delta_prop=True, use_exo=True, use_substep=False,
        hops=3, width=40, feature=128, dropout=0.09, layout_layers=4,
        steps=3600, seed=SEED, lr=0.00070, clip=1.5, warmup=150, soft_steps=600,
        de_l1=0.08, rot_scale=0.65,
    ),
    'lc_shared7_nosub_w40_s2': dict(
        domains=ALL_DOMAINS_7, use_delta_prop=True, use_exo=True, use_substep=False,
        hops=3, width=40, feature=128, dropout=0.09, layout_layers=4,
        steps=3000, seed=20270101, lr=0.00070, clip=1.5, warmup=150, soft_steps=600,
        de_l1=0.08, rot_scale=0.65,
    ),
    'lc_shared7_nosub_s2': dict(
        domains=ALL_DOMAINS_7, use_delta_prop=True, use_exo=True, use_substep=False,
        hops=3, width=36, feature=112, dropout=0.08, layout_layers=4,
        steps=2700, seed=20270101, lr=0.00085, clip=2.0,
    ),
    'lc_shared3_sub2': dict(
        domains=('cophy', 'causalworld', 'pusht'), use_delta_prop=True, use_exo=True, use_substep=True,
        hops=2, width=36, feature=112, dropout=0.08, layout_layers=4,
        steps=3000, seed=SEED, lr=0.0009, clip=2.0,
    ),
    'lc_unseen_pusht6': dict(
        domains=('cophy', 'ballscf', 'collisioncf', 'causalworld', 'stacking2', 'pickandplace'),
        use_delta_prop=True, use_exo=True, use_substep=True,
        hops=2, width=32, feature=96, dropout=0.08, layout_layers=4,
        steps=2700, seed=SEED, lr=0.0009, clip=2.0,
    ),
}


def build_model(kind):
    cfg = CONFIGS[kind]
    return LieContactDeltaGraphWorld(
        use_delta_prop=cfg['use_delta_prop'],
        use_exo=cfg['use_exo'],
        use_substep=cfg['use_substep'],
        hops=cfg['hops'],
        width=cfg['width'],
        feature=cfg['feature'],
        dropout=cfg['dropout'],
        layout_layers=cfg['layout_layers'],
    )


def liecontact_loss(o, d, domain_scale, beta_rel=4.5, de_l1=0.0, rot_scale=1.0):
    """Dimensionally consistent DeltaGraph loss:
      - Position & action-difference Huber threshold scales with domain_scale (prevents clipping CoPhy collapses)
      - Optional mild scale-normalized L1 polishing de_l1 on action difference for millimeter precision
      - Dimensionless SO(3) rotation columns e1, e2 weighted OUTSIDE 1/domain_scale^2 (equal rot supervision across all 7 domains!)
    """
    i, j = paired_actions(d['a'])
    movable = d['role'][:, None, None, :, 0:1]
    actor = d['role'][:, None, None, :, 1:2]
    active = 3.0 * movable + 1.5 * actor
    edge = labeled(d['role'])[:, None, None]
    last = d['widths'].new_tensor([0.7, 0.7, 1.0, 1.2, 1.4])[None, None, :, None, None]

    err = o['pose'] - d['pose']
    de = err[:, i] - err[:, j]
    receiver = (d['a'][:, i, :, 0] + d['a'][:, j, :, 0] == 0)[:, :, None, :, None]
    discord = (d['edge'][:, i] - d['edge'][:, j]).abs()
    affected = discord.any(-2) | discord.any(-1)
    move_w = movable * (1.0 + 0.7 * receiver + 0.8 * affected[..., None])

    contact = F.binary_cross_entropy_with_logits(o['edge'], d['edge'], reduction='none')
    change = (d['edge'][:, :, 1:] - d['edge'][:, :, :-1]).abs()

    beta_pos = max(2.5, beta_rel * float(domain_scale))
    inv_s2 = 1.0 / (domain_scale ** 2)

    de_term = robust_sq(de[..., :3], beta_pos)
    if de_l1 > 0.0:
        de_term = de_term + (de_l1 * domain_scale) * F.smooth_l1_loss(
            de[..., :3], torch.zeros_like(de[..., :3]), beta=0.08 * float(domain_scale), reduction='none'
        )

    pos_coarse = (
        average(robust_sq(err[..., :3], beta_pos) + 0.06 * domain_scale * err[..., :3].abs(), active * last)
        + 1.15 * average(de_term, move_w * last)
        + 0.60 * average(robust_sq(de[..., :3], beta_pos), actor * last)
    )
    rot_coarse = rot_scale * (
        0.35 * average(err[..., 3:].square(), active * last)
        + 0.25 * average(de[..., 3:].square(), move_w * last)
    )

    if 'off' in d:
        fc_err = (o['pose'][..., :3] - o['ref_pose'][..., :3]) - (
            d['pose'][..., :3] - d['fact'][:, None, 1:, :, :3]
        )
        ref_err = o['ref_pose'][:, 0, ..., :3] - d['fact'][:, 1:, :, :3]
        pos_coarse = (
            pos_coarse
            + 0.45 * average(robust_sq(fc_err, beta_pos), movable * last)
            + 0.35 * average(robust_sq(ref_err, beta_pos), movable[:, 0] * last[:, 0])
        )

    graph_coarse = (
        0.58 * average(contact, edge)
        + 0.25 * average(contact[:, :, 1:], edge * change)
        + 0.20 * average(0.5 * (contact[:, i] + contact[:, j]), edge * discord)
        + 0.10 * average(F.binary_cross_entropy_with_logits(o['graph'], d['fe'], reduction='none'), edge[:, 0, 0])
        + 0.004 * average(o['edge'].sigmoid(), pairmask(d['role'])[:, None, None])
    )
    fact_loss = (
        0.10 * average(F.smooth_l1_loss(o['innovation'], torch.zeros_like(o['innovation']), beta=0.15, reduction='none'),
                       d['role'].sum(-1)[:, None, :, None])
        + 0.002 * o['kl']
        - 0.015 * o['mech_entropy']
    )

    loss = inv_s2 * pos_coarse + rot_coarse + graph_coarse + fact_loss

    if 'off' in d:
        true_dir = directed_truth(d)
        loss = loss + 0.40 * average(F.binary_cross_entropy_with_logits(o['causal'], (true_dir > 0.1).to(true_dir),
                                                                        reduction='none'), edge)
        loss = loss + 0.10 * average(F.smooth_l1_loss(o['strength'], true_dir.log1p(), beta=0.15, reduction='none'), edge)
    else:
        rew = o['reward'] - d['reward']
        loss = loss + rew.square().mean() + 0.8 * (rew[:, i] - rew[:, j]).square().mean()

    nat = o['native']
    n_err = nat['pose'] - d['native_pose']
    n_pos = n_err[..., :3]
    n_delta = n_pos[:, i] - n_pos[:, j]
    dt_w = d['native_widths'][:, None, :, None, None].clamp_min(1e-3)
    n_vel_diff = step_delta(n_delta) / dt_w.sqrt()
    n_imp_diff = step_delta(step_delta(n_delta) / dt_w)
    n_edge_true = d['native_edge'].to(n_pos)
    n_ce = F.binary_cross_entropy_with_logits(nat['edge'], n_edge_true, reduction='none')
    n_change = (n_edge_true[:, :, 1:] - n_edge_true[:, :, :-1]).abs()
    n_discord = (n_edge_true[:, i] - n_edge_true[:, j]).abs()
    n_affected = (n_discord.any(-2) | n_discord.any(-1)).to(n_pos)
    n_affected_cum = n_affected.cummax(dim=2).values
    n_move_w = movable * (1.0 + 0.6 * receiver + 0.8 * n_affected_cum[..., None])
    n_imp_w = movable * (1.0 + 0.8 * receiver + 1.2 * n_affected[..., None])

    pos_native = (
        0.40 * average(robust_sq(n_pos, beta_pos), 2.5 * movable + 1.5 * actor)
        + 0.75 * average(robust_sq(n_delta, beta_pos), n_move_w)
        + 0.55 * average(robust_sq(n_vel_diff, beta_pos), n_move_w)
        + 0.35 * average(robust_sq(n_imp_diff, beta_pos), n_imp_w)
        + 0.45 * average(robust_sq(n_delta, beta_pos), actor)
        + 0.35 * average(robust_sq(n_vel_diff, beta_pos), actor)
    )
    rot_native = 0.12 * average(n_err[..., 3:].square(), 2.5 * movable + 1.0 * actor)
    graph_native = (
        0.34 * average(n_ce, edge)
        + 0.18 * average(n_ce[:, :, 1:], edge * n_change)
        + 0.16 * average(0.5 * (n_ce[:, i] + n_ce[:, j]), edge * n_discord)
    )
    loss = loss + inv_s2 * pos_native + rot_native + graph_native
    if 'native_reward' in d:
        ne = nat['reward'] - d['native_reward']
        loss = loss + 0.18 * (ne.square().mean() + (ne[:, i] - ne[:, j]).square().mean())
    return loss


def fit(kind):
    dev = 'cuda'
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    cfg = CONFIGS[kind]
    torch.manual_seed(cfg['seed'])
    domains = cfg['domains']

    train_data = {dom: load_7(dom, 'train', dev) for dom in domains}
    valid_data = {dom: load_7(dom, 'val', dev, labels=False) for dom in domains}
    scales = domain_rms_scales(train_data)
    val_scales = domain_rms_scales(valid_data)
    max_n = max(len(d['x']) for d in train_data.values())
    base_bs = 18
    batch_sizes = {dom: max(9, min(base_bs, int(round(base_bs * len(d['x']) / max_n))))
                   for dom, d in train_data.items()}
    print(f'{kind} domains={domains} scales={scales} batch_sizes={batch_sizes}', flush=True)

    model = build_model(kind).to(dev)
    ema_model = copy.deepcopy(model).eval()
    print(f'{kind} params={sum(p.numel() for p in model.parameters()):,}', flush=True)

    steps = cfg['steps']
    lr = cfg.get('lr', 0.0009)
    clip = cfg.get('clip', 2.0)
    warmup = cfg.get('warmup', 0)
    soft_steps = float(cfg.get('soft_steps', 400.0))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.015, fused=True)
    if warmup > 0:
        def lr_fn(s):
            if s < warmup:
                return 0.1 + 0.9 * (s / warmup)
            t = min(1.0, (s - warmup) / max(1, steps - warmup))
            return 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * t))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.1)

    best = float('inf')
    history = []
    start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)

    for step in range(1, steps + 1):
        model.train()
        soft = max(0.0, 0.85 * (1.0 - (step - 1) / soft_steps))
        opt.zero_grad(set_to_none=True)
        values = []
        for dom, d in train_data.items():
            bs = batch_sizes[dom]
            batch = subset(d, torch.randint(len(d['x']), (bs,), device=dev))
            geom_save = batch['geom']
            parts_save = batch['parts']
            pmask_save = batch['part_mask']
            batch = rotate_layouts(batch, 0.5)
            batch['geom'] = geom_save
            batch['parts'] = parts_save
            batch['part_mask'] = pmask_save
            batch = add_pose_jitter(batch, 0.003)
            removed, target = paired_removal(batch)
            o = model(batch, removed, soft=soft, native=True, detach_dist=True)
            loss = liecontact_loss(o, batch, scales[dom], beta_rel=4.5,
                                   de_l1=cfg.get('de_l1', 0.0), rot_scale=cfg.get('rot_scale', 1.0))
            e_loss = edit_loss(o['native']['edge_effect'][:, :, 0], target, removed, batch, batch['native_widths'])
            loss = loss + e_loss / scales[dom]
            (loss / len(domains)).backward()
            values.append(loss.detach())
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        if torch.isfinite(gnorm):
            opt.step()
        else:
            opt.zero_grad(set_to_none=True)
        sched.step()
        ema_decay = min(0.995, (1.0 + step) / (10.0 + step))
        update_ema(ema_model, model, ema_decay)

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
                    model=chosen.state_dict(),
                    step=step,
                    used_ema=use_ema,
                    domains=list(domains),
                    kind=kind,
                    seed=cfg['seed'],
                    domain_scales=scales,
                    val_scales=val_scales,
                ), OUT / f'{kind}.pt')
            record = dict(
                step=step,
                loss=float(torch.stack(values).mean()),
                validation=metrics,
                criterion=criterion,
                used_ema=use_ema,
                seconds=round(time.monotonic() - start, 1),
            )
            history.append(record)
            print(kind, dict(step=step, loss=round(record['loss'], 3),
                             val={k: round(v, 4) for k, v in metrics.items()},
                             crit=round(criterion, 4), ema=use_ema, sec=record['seconds']), flush=True)
            (OUT / f'{kind}-fit.json').write_text(json.dumps(history, indent=2) + '\n')


def calibrate_model(kind):
    dev = 'cuda'
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    cfg = CONFIGS[kind]
    torch.manual_seed(cfg['seed'])
    domains = cfg['domains']
    ckpt = torch.load(OUT / f'{kind}.pt', map_location=dev)
    model = build_model(kind).to(dev)
    model.load_state_dict(ckpt['model'])
    model.eval().requires_grad_(False)
    for head in (model.position_dist, model.reward_dist, model.regime):
        head.requires_grad_(True)

    cal_steps = 1200
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.0020, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cal_steps, eta_min=0.0002)
    tr = {d: load_7(d, 'train', dev, labels=False) for d in domains}
    va = {d: load_7(d, 'val', dev, labels=False) for d in domains}
    log = []
    best = float('inf')
    for st in range(1, cal_steps + 1):
        rows = [subset(d, torch.randint(len(d['x']), (24,), device=dev)) for d in tr.values()]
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
    p.add_argument('kind', choices=tuple(CONFIGS))
    p.add_argument('--calibrate', action='store_true')
    args = p.parse_args()
    if args.calibrate:
        calibrate_model(args.kind)
    else:
        fit(args.kind)
