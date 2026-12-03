"""Stage 40 Ablation: Test asym_w=0.0 (ZERO anti-reciprocal regularizer) on BOTH
Asymmetric DirectedSpringCF and Symmetric SpringChargeCF (100% UNSUPERVISED — ZERO graph labels!).

Answers two critical ICML reviewer questions:
  1. Does DirectedNeuralOpWhatIf STILL discover directed causal order (orientation_acc, Directed AP)
     purely from counterfactual dynamics with ZERO anti-reciprocal bias (asym_w=0.0)?
  2. Under strictly reciprocal Newton's-3rd-law physics (SpringChargeCF), does removing asym_w
     eliminate the tiny +0.0086 OOD generalization tax vs the hard-symmetrized undirected model?
"""
import copy
import json
import time

import torch

from whatif.effects.data import subset
from whatif.effects.fit import normal_nll, paired_actions
from whatif.effects.model import average, contrast
from whatif.stabilized.fit import update_ema
from .directed_bench import (
    DIR_OUT,
    SEED,
    SPRING_OUT,
    eval_directed_nonrigid,
    load_dirspring,
)
from .directed_model import DirectedNeuralOpWhatIf
from .evaluate import round_trip_and_harm_diagnostics, zero_edge_leak_test
from .fit_dir import directed_scm_loss
from .nri_bench import load_springcf


def train_eval_asym0(name, tr, va, te, ood, dev, out_dir, steps=1600):
    torch.manual_seed(SEED)
    model = DirectedNeuralOpWhatIf(
        state_dim=4, attr_dim=2, action_dim=2, goal_dim=4, pos_dim=2,
        causal_mode='full', use_closed_loop=True,
        hops=3, width=32, feature=84, edge_dim=84, rank=4, layout_layers=3, dropout=0.05,
    ).to(dev)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-4)

    i, j = paired_actions(tr['a'])
    dp = tr['pose'][:, i, -1, :, :2] - tr['pose'][:, j, -1, :, :2]
    scale = float(dp.square().sum(-1)[tr['valid'][:, None].expand_as(dp[..., 0]) > 0.5].mean().sqrt().item())

    best_val = float('inf')
    best_state = None
    t0 = time.monotonic()
    for step in range(1, steps + 1):
        model.train()
        soft = max(0.0, 0.85 * (1.0 - (step - 1) / 350.0))
        b = subset(tr, torch.randint(len(tr['x']), (24,), device=dev))
        o = model(b, None, soft=soft, native=False, detach_dist=True,
                  return_fact_rollout=True, return_round_trip=(step % 2 == 0))
        # EXACTLY asym_w = 0.0 (zero anti-reciprocal prior!)
        loss = directed_scm_loss(o, b, scale, step=step, warmup=100, use_graph_sup=False,
                                 rt_w=0.06, sp_w=0.04, asym_w=0.0, pos_dim=2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        update_ema(ema, model, min(0.992, (1.0 + step) / (10.0 + step)))
        if step % 400 == 0 or step == steps:
            ema.eval()
            with torch.no_grad():
                ov = ema(va)
                vm = eval_directed_nonrigid(ema, va, ov)
            if vm['delta_rmse'] < best_val:
                best_val = vm['delta_rmse']
                best_state = copy.deepcopy(ema.state_dict())
            print(f'[{name:24s}] step={step:4d} val={vm} sec={time.monotonic()-t0:.1f}s', flush=True)

    model.load_state_dict(best_state)
    model.eval().requires_grad_(False)
    for head in (model.position_dist, model.reward_dist, model.regime):
        head.requires_grad_(True)
    opt_c = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-3)
    for _ in range(300):
        b = subset(tr, torch.randint(len(tr['x']), (32,), device=dev))
        oc = model(b)
        ii, jj = paired_actions(b['a'])
        ww = oc['w']
        def tlaw(truth, mean, dist, mask):
            off, sd, load = dist
            marg = normal_nll(truth, mean[..., None] + off, (sd.square() + load.square()).sqrt(), ww)
            jnt = normal_nll(truth[:, ii] - truth[:, jj], *contrast(mean, dist, ww, ii, jj))
            return average(marg, mask) + average(jnt, mask)
        cl = (tlaw(b['pose'][..., :2], oc['pose'][..., :2], oc['p_dist'], b['valid'][:, None, None, :, None])
              + 0.5 * tlaw(b['reward'], oc['reward'], oc['r_dist'], ww.new_ones(1)))
        opt_c.zero_grad(set_to_none=True)
        cl.backward()
        opt_c.step()

    model.eval().requires_grad_(False)
    torch.save(model.state_dict(), out_dir / f'{name}.pt')

    res = {'params': sum(p.numel() for p in model.parameters()),
           'zero_edge_leak': zero_edge_leak_test(model, te)}
    for sp_name, ds in (('test', te), ('transfer', ood)):
        with torch.no_grad():
            o0 = model(ds)
        m0 = eval_directed_nonrigid(model, ds, o0)
        m0['rt_harm'] = round_trip_and_harm_diagnostics(model, ds, o0)
        res[sp_name] = m0
        om = model.pearl_abduct(ds, steps=5, lr=0.05)
        res[f'{sp_name}_map5'] = eval_directed_nonrigid(model, ds, om)
    print(f'DONE {name}: {json.dumps(res)}', flush=True)
    return res


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = {}

    tr_d = load_dirspring('train', dev)
    va_d = load_dirspring('val', dev)
    te_d = load_dirspring('test', dev)
    oo_d = load_dirspring('transfer', dev)
    out['asymmetric_dirspringcf_asym0'] = train_eval_asym0(
        'dirspring_dir_asym0_unsup', tr_d, va_d, te_d, oo_d, dev, DIR_OUT, steps=1600
    )

    tr_s = load_springcf('train', dev)
    va_s = load_springcf('val', dev)
    te_s = load_springcf('test', dev)
    oo_s = load_springcf('transfer', dev)
    out['symmetric_springcf_asym0'] = train_eval_asym0(
        'symspring_dir_asym0_unsup', tr_s, va_s, te_s, oo_s, dev, SPRING_OUT, steps=1600
    )

    (DIR_OUT / 'ablation_asym0_summary.json').write_text(json.dumps(out, indent=2))
    print('Saved', DIR_OUT / 'ablation_asym0_summary.json', flush=True)


if __name__ == '__main__':
    main()
