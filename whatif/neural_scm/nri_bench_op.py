"""Stage 39: Cross-paradigm verification of 100% Pure-Neural Bilinear Dynamic-Operator
(NeuralOpWhatIf) on Non-Rigid-Body / Non-Contact SpringChargeCF with ZERO code changes."""
import copy
import json
import time

import torch

from whatif.effects.data import subset
from whatif.effects.fit import normal_nll, paired_actions
from whatif.effects.model import average, contrast
from whatif.stabilized.fit import update_ema
from .evaluate import round_trip_and_harm_diagnostics, zero_edge_leak_test
from .fit_op import op_scm_loss
from .nri_bench import OUT_DIR, SEED, eval_springcf_metrics, load_springcf
from .operator_model import NeuralOpWhatIf


def main():
    dev = 'cuda'
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    tr, va, te, ood = [load_springcf(s, dev) for s in ('train', 'val', 'test', 'transfer')]
    i, j = paired_actions(tr['a'])
    dp = tr['pose'][:, i, -1, :, :2] - tr['pose'][:, j, -1, :, :2]
    scale = float(dp.square().sum(-1)[tr['valid'][:, None].expand_as(dp[..., 0]) > 0.5].mean().sqrt().item())

    out_summary = {}
    for name, sup, sp_w in (('neuralop_unsup', False, 0.04), ('neuralop_sup', True, 0.0)):
        torch.manual_seed(SEED)
        model = NeuralOpWhatIf(
            state_dim=4, attr_dim=2, action_dim=2, goal_dim=4, pos_dim=2,
            causal_mode='full', use_closed_loop=True,
            hops=3, width=32, feature=84, edge_dim=84, rank=4, layout_layers=3, dropout=0.05,
        ).to(dev)
        ema = copy.deepcopy(model).eval()
        opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.01, fused=True)
        steps = 1600
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-4)

        best_val = float('inf')
        best_state = None
        t0 = time.monotonic()
        for step in range(1, steps + 1):
            model.train()
            soft = max(0.0, 0.85 * (1.0 - (step - 1) / 350.0))
            b = subset(tr, torch.randint(len(tr['x']), (24,), device=dev))
            o = model(b, None, soft=soft, native=False, detach_dist=True,
                      return_fact_rollout=True, return_round_trip=(step % 2 == 0))
            loss = op_scm_loss(o, b, scale, step=step, warmup=100, use_graph_sup=sup, rt_w=0.06, sp_w=sp_w, pos_dim=2)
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
                    vm = eval_springcf_metrics(ov['pose'], va, ov['edge'].amax(dim=(1, 2)))
                if vm['delta_rmse'] < best_val:
                    best_val = vm['delta_rmse']
                    best_state = copy.deepcopy(ema.state_dict())
                print(f'springcf [{name}] step={step:4d} val={vm} sec={time.monotonic()-t0:.1f}s', flush=True)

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
            if torch.isfinite(cl):
                opt_c.zero_grad(set_to_none=True); cl.backward(); opt_c.step()

        model.eval()
        torch.save(model.state_dict(), OUT_DIR / f'{name}.pt')
        leak = zero_edge_leak_test(model, te)
        res = {'params': sum(p.numel() for p in model.parameters()), 'zero_edge_leak': leak}
        for sp_name, ds in (('test', te), ('transfer', ood)):
            with torch.no_grad():
                o0 = model(ds)
            r0 = eval_springcf_metrics(o0['pose'], ds, o0['edge'].amax(dim=(1, 2)))
            r0['rt_harm'] = round_trip_and_harm_diagnostics(model, ds, o0)
            res[sp_name] = r0
            o5 = model.pearl_abduct(ds, steps=5, lr=0.10, reg_alpha=0.20, reg_u=0.30)
            res[f'{sp_name}_map5'] = eval_springcf_metrics(o5['pose'], ds, o5['edge'].amax(dim=(1, 2)))
        out_summary[name] = res
        print(f'SpringChargeCF {name}:', json.dumps(res), flush=True)

    (OUT_DIR / 'neuralop_summary.json').write_text(json.dumps(out_summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
