"""Stage 40: 3-Seed Statistical Verification (mean ± std) of Cross-Paradigm 2x3 Matrix
{Asymmetric DirectedSpringCF, Symmetric SpringChargeCF} x
{Undirected NeuralOpWhatIf, Native Directed (asym_w=0.025), Native Directed (asym_w=0.0)}
100% UNSUPERVISED (ZERO graph labels!) across 3 independent random seeds."""
import copy
import json
import time

import numpy as np
import torch

from whatif.effects.data import subset
from whatif.effects.fit import normal_nll, paired_actions
from whatif.effects.model import average, contrast
from whatif.stabilized.fit import update_ema
from .directed_bench import (
    DIR_OUT,
    SEED as SEED0,
    eval_directed_nonrigid,
    load_dirspring,
)
from .directed_model import DirectedNeuralOpWhatIf
from .evaluate import zero_edge_leak_test
from .fit_dir import directed_scm_loss
from .fit_op import op_scm_loss
from .nri_bench import OUT_DIR as SPRING_OUT, load_springcf
from .operator_model import NeuralOpWhatIf

EXTRA_SEEDS = [20270101, 20270515]


def run_single(model_cls, name, tr, va, te, ood, dev, seed, is_directed=False, asym_w=0.025, steps=1600):
    torch.manual_seed(seed)
    np.random.seed(seed % (2**31 - 1))
    model = model_cls(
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
        if is_directed:
            loss = directed_scm_loss(o, b, scale, step=step, warmup=100, use_graph_sup=False,
                                     rt_w=0.06, sp_w=0.04, asym_w=asym_w, pos_dim=2)
        else:
            loss = op_scm_loss(o, b, scale, step=step, warmup=100, use_graph_sup=False,
                               rt_w=0.06, sp_w=0.04, pos_dim=2)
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

    model.load_state_dict(best_state)
    model.eval()
    res = {'seed': seed, 'zero_edge_leak': zero_edge_leak_test(model, te), 'sec': round(time.monotonic() - t0, 1)}
    for sp_name, ds in (('test', te), ('transfer', ood)):
        with torch.no_grad():
            o0 = model(ds)
        res[sp_name] = eval_directed_nonrigid(model, ds, o0)
        o5 = model.pearl_abduct(ds, steps=5, lr=0.08, reg_alpha=0.20, reg_u=0.30)
        res[f'{sp_name}_map5'] = eval_directed_nonrigid(model, ds, o5)
    print(f'[{name} s={seed}] test_d={res["test"]["delta_rmse"]:.4f} ood_d={res["transfer"]["delta_rmse"]:.4f} '
          f'test_ap={res["test"]["graph_ap"]:.4f} ood_ap={res["transfer"]["graph_ap"]:.4f} '
          f'ori={res["test"]["orientation_acc"]}/{res["transfer"]["orientation_acc"]} '
          f'asym={res["test"]["edge_asymmetry"]:.3f}/{res["transfer"]["edge_asymmetry"]:.3f} ({res["sec"]}s)', flush=True)
    return res


def agg_stats(records):
    out = {}
    for sp in ('test', 'transfer', 'test_map5', 'transfer_map5'):
        out[sp] = {}
        for k in ('delta_rmse', 'traj_rmse', 'graph_ap', 'graph_auroc', 'orientation_acc', 'edge_asymmetry'):
            vals = [r[sp][k] for r in records if r[sp].get(k) is not None]
            if vals:
                out[sp][k] = {
                    'mean': round(float(np.mean(vals)), 4),
                    'std': round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                    'vals': [round(float(v), 4) for v in vals],
                }
    return out


def main():
    dev = 'cuda'
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')

    s0_dir = json.loads((DIR_OUT / 'summary.json').read_text())
    s0_ab0 = json.loads((DIR_OUT / 'ablation_asym0_summary.json').read_text())
    s0_sym_all = json.loads((SPRING_OUT / 'neuralop_summary.json').read_text())

    dtr, dva, dte, dood = [load_dirspring(s, dev) for s in ('train', 'val', 'test', 'transfer')]
    str_, sva, ste, sood = [load_springcf(s, dev) for s in ('train', 'val', 'test', 'transfer')]

    # Build seed-0 records from existing saved runs (adding edge_asymmetry=0.0 for sym undir if absent)
    sym_u0 = copy.deepcopy(s0_sym_all['neuralop_unsup'])
    for sp in ('test', 'transfer', 'test_map5', 'transfer_map5'):
        sym_u0[sp].setdefault('edge_asymmetry', 0.0)
        sym_u0[sp].setdefault('orientation_acc', None)
    sym_u0['seed'] = SEED0

    runs = {
        'dirspring_undir': [dict(s0_dir['asymmetric_dirspringcf']['undirected_neuralop_unsup'], seed=SEED0)],
        'dirspring_dir_asym025': [dict(s0_dir['asymmetric_dirspringcf']['directed_neuralop_unsup'], seed=SEED0)],
        'dirspring_dir_asym0': [dict(s0_ab0['asymmetric_dirspringcf_asym0'], seed=SEED0)],
        'symspring_undir': [sym_u0],
        'symspring_dir_asym025': [dict(s0_dir['symmetric_springcf']['directed_neuralop_unsup'], seed=SEED0)],
        'symspring_dir_asym0': [dict(s0_ab0['symmetric_springcf_asym0'], seed=SEED0)],
    }

    for seed in EXTRA_SEEDS:
        runs['dirspring_undir'].append(run_single(NeuralOpWhatIf, 'dirspring_undir', dtr, dva, dte, dood, dev, seed, is_directed=False))
        runs['dirspring_dir_asym025'].append(run_single(DirectedNeuralOpWhatIf, 'dirspring_dir_025', dtr, dva, dte, dood, dev, seed, is_directed=True, asym_w=0.025))
        runs['dirspring_dir_asym0'].append(run_single(DirectedNeuralOpWhatIf, 'dirspring_dir_0', dtr, dva, dte, dood, dev, seed, is_directed=True, asym_w=0.0))
        runs['symspring_undir'].append(run_single(NeuralOpWhatIf, 'symspring_undir', str_, sva, ste, sood, dev, seed, is_directed=False))
        runs['symspring_dir_asym025'].append(run_single(DirectedNeuralOpWhatIf, 'symspring_dir_025', str_, sva, ste, sood, dev, seed, is_directed=True, asym_w=0.025))
        runs['symspring_dir_asym0'].append(run_single(DirectedNeuralOpWhatIf, 'symspring_dir_0', str_, sva, ste, sood, dev, seed, is_directed=True, asym_w=0.0))

    summary = {k: {'seeds': [r['seed'] for r in v], 'stats': agg_stats(v), 'raw': v} for k, v in runs.items()}
    out_path = DIR_OUT / 'multiseed_3seed_summary.json'
    out_path.write_text(json.dumps(summary, indent=2) + '\n')
    print('\n=== 3-SEED SUMMARY ===', flush=True)
    for k, v in summary.items():
        st = v['stats']
        print(f"{k:22s} | Test d={st['test']['delta_rmse']['mean']:.4f}±{st['test']['delta_rmse']['std']:.4f} "
              f"AP={st['test']['graph_ap']['mean']:.4f}±{st['test']['graph_ap']['std']:.4f} "
              f"| OOD d={st['transfer']['delta_rmse']['mean']:.4f}±{st['transfer']['delta_rmse']['std']:.4f} "
              f"AP={st['transfer']['graph_ap']['mean']:.4f}±{st['transfer']['graph_ap']['std']:.4f} "
              f"| asym={st['test']['edge_asymmetry']['mean']:.3f}/{st['transfer']['edge_asymmetry']['mean']:.3f}", flush=True)


if __name__ == '__main__':
    main()
