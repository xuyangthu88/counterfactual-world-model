"""Stage 39: Train unified 9-benchmark x 3-simulator PBDAbductDeltaGraphWorld (3 CoPhy + 4 CW + 2 PyMunk)."""
import argparse
import copy
import json
import time

import numpy as np
import torch

from whatif.deltagraph.fit import add_pose_jitter
from whatif.effects.calibrate import loss as cal_loss
from whatif.effects.collect import ROOT
from whatif.effects.data import subset
from whatif.effects.fit import validation
from whatif.pbdabduct.fit import pbdabduct_loss
from whatif.pbdabduct.model import PBDAbductDeltaGraphWorld
from whatif.shortstep.augment import rotate_layouts
from whatif.shortstep.data import paired_removal
from whatif.shortstep.fit import edit_loss
from whatif.stabilized.fit import domain_rms_scales, update_ema
from .data import ALL_DOMAINS_9, load_9

OUT = ROOT / 'results/suite9'
SEED = 20261127

CONFIGS = {
    'pbd_shared9_s1': dict(
        domains=ALL_DOMAINS_9, use_delta_prop=True, use_exo=True, use_substep=True,
        use_pbd=True, use_closed_loop=True, hops=2, width=36, feature=112, dropout=0.08,
        layout_layers=4, steps=3000, seed=SEED, lr=0.00075, clip=1.5, warmup=150,
        soft_steps=550, de_l1=0.04, rot_scale=0.80,
    ),
    'pbd_shared9_s2': dict(
        domains=ALL_DOMAINS_9, use_delta_prop=True, use_exo=True, use_substep=True,
        use_pbd=True, use_closed_loop=True, hops=2, width=36, feature=112, dropout=0.08,
        layout_layers=4, steps=3000, seed=20270101, lr=0.00075, clip=1.5, warmup=150,
        soft_steps=550, de_l1=0.04, rot_scale=0.80,
    ),
    'pbd_shared9_nosub_w40': dict(
        domains=ALL_DOMAINS_9, use_delta_prop=True, use_exo=True, use_substep=False,
        use_pbd=True, use_closed_loop=True, hops=3, width=40, feature=128, dropout=0.09,
        layout_layers=4, steps=3300, seed=SEED, lr=0.00070, clip=1.5, warmup=150,
        soft_steps=550, de_l1=0.06, rot_scale=0.70,
    ),
}


def build_model(kind):
    cfg = CONFIGS[kind]
    return PBDAbductDeltaGraphWorld(
        use_delta_prop=cfg['use_delta_prop'],
        use_exo=cfg['use_exo'],
        use_substep=cfg['use_substep'],
        use_pbd=cfg['use_pbd'],
        use_closed_loop=cfg['use_closed_loop'],
        hops=cfg['hops'],
        width=cfg['width'],
        feature=cfg['feature'],
        dropout=cfg['dropout'],
        layout_layers=cfg['layout_layers'],
    )


def fit(kind):
    dev = 'cuda'
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    cfg = CONFIGS[kind]
    torch.manual_seed(cfg['seed'])
    domains = cfg['domains']

    train_data = {dom: load_9(dom, 'train', dev) for dom in domains}
    valid_data = {dom: load_9(dom, 'val', dev, labels=False) for dom in domains}
    scales = domain_rms_scales(train_data)
    val_scales = domain_rms_scales(valid_data)
    max_n = max(len(d['x']) for d in train_data.values())
    base_bs = 14
    batch_sizes = {dom: max(8, min(base_bs, int(round(base_bs * len(d['x']) / max_n))))
                   for dom, d in train_data.items()}
    print(f'{kind} domains={domains} scales={scales} batch_sizes={batch_sizes}', flush=True)

    model = build_model(kind).to(dev)
    ema_model = copy.deepcopy(model).eval()
    print(f'{kind} params={sum(p.numel() for p in model.parameters()):,}', flush=True)

    steps = cfg['steps']
    lr = cfg.get('lr', 0.00075)
    clip = cfg.get('clip', 1.5)
    warmup = cfg.get('warmup', 150)
    soft_steps = float(cfg.get('soft_steps', 550.0))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.015, fused=True)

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
            o = model(batch, removed, soft=soft, native=True, detach_dist=True, return_fact_rollout=True)
            loss = pbdabduct_loss(
                o, batch, scales[dom],
                de_l1=cfg.get('de_l1', 0.04),
                rot_scale=cfg.get('rot_scale', 0.80),
                use_pen_loss=cfg['use_pbd'],
            )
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
    tr = {d: load_9(d, 'train', dev, labels=False) for d in domains}
    va = {d: load_9(d, 'val', dev, labels=False) for d in domains}
    log = []
    best = float('inf')
    for st in range(1, cal_steps + 1):
        rows = [subset(d, torch.randint(len(d['x']), (16,), device=dev)) for d in tr.values()]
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
