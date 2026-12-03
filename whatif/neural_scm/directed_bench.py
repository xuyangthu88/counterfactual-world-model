"""Stage 40: Head-to-Head Cross-Paradigm Verification of Undirected NeuralOpWhatIf vs
Native Directed DirectedNeuralOpWhatIf (100% UNSUPERVISED — ZERO graph labels!) on:
  1. Asymmetric Directed Non-Reciprocal Dynamical System (DirectedSpringCF: G*_{i->j} != G*_{j->i},
     N=5 -> N=7 OOD, unseen coupling k=3.2) — tests true causal direction discovery & counterfactual prediction!
  2. Existing Symmetric Reciprocal SpringChargeCF (G* = G*^T) — verifies Native Directed preserves
     bidirectional couplings without degradation when true physics IS reciprocal!
"""
import copy
import json
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from whatif.effects.collect import ROOT
from whatif.effects.data import subset
from whatif.effects.fit import normal_nll, paired_actions
from whatif.effects.model import average, contrast
from whatif.stabilized.fit import update_ema
from .directed_model import DirectedNeuralOpWhatIf
from .evaluate import round_trip_and_harm_diagnostics, zero_edge_leak_test
from .fit_dir import directed_scm_loss
from .fit_op import op_scm_loss
from .model import valid_pair_mask
from .nri_bench import (
    K_BRANCHES as BRANCHES,
    OUT_DIR as SPRING_OUT,
    SEED,
    WINDOWS,
    eval_springcf_metrics,
    load_springcf,
)
from .operator_model import NeuralOpWhatIf

DT = 0.25
SUBSTEPS = 5

DIR_DATA = ROOT / 'data/dirspringcf'
DIR_OUT = ROOT / 'results/dirspringcf'


def _simulate_directed(x0, act, G_dir, k_stiff, damp, masses, steps=WINDOWS):
    """Simulate non-reciprocal directed dynamical network: edge G_dir[i, j] = 1 means
    source i causally drives target j (asymmetric i -> j != j -> i!)."""
    n = x0.shape[0]
    p = x0[:, :2].astype(np.float64).copy()
    v = x0[:, 2:4].astype(np.float64).copy()
    out = np.zeros((steps + 1, n, 4), dtype=np.float32)
    out[0] = x0
    dt_sub = DT / SUBSTEPS
    for t in range(steps):
        for _ in range(SUBSTEPS):
            # diff[i, j] = p[i] - p[j]; source i drives target j via G_dir[i, j]
            diff = p[:, None, :] - p[None, :, :]
            dvel = v[:, None, :] - v[None, :, :]
            r2 = (diff ** 2).sum(axis=-1, keepdims=True)
            # Nonlinear directed attraction + velocity alignment along i -> j
            f_ij = G_dir[:, :, None] * (k_stiff * (1.0 + 0.15 * np.minimum(r2, 6.0)) * diff + 0.18 * dvel)
            # Sum incoming forces from sources i onto target j (axis=0)
            force = f_ij.sum(axis=0) + act - damp * v
            acc = np.clip(force / masses[:, None], -25.0, 25.0)
            v = np.clip(v + dt_sub * acc, -12.0, 12.0)
            p = p + dt_sub * v
        out[t + 1, :, :2] = p
        out[t + 1, :, 2:4] = v
    return out


def generate_dirspring_split(split, count, seed, n_nodes, k_choices, damp_choices):
    rng = np.random.default_rng(seed)
    n_max = 7
    fact = np.zeros((count, WINDOWS + 1, n_max, 4), dtype=np.float32)
    fa = np.zeros((count, n_max, 2), dtype=np.float32)
    pose = np.zeros((count, BRANCHES, WINDOWS, n_max, 4), dtype=np.float32)
    a = np.zeros((count, BRANCHES, n_max, 2), dtype=np.float32)
    fe = np.zeros((count, n_max, n_max), dtype=np.float32)           # TRUE ASYMMETRIC DIRECTED GRAPH G*[i->j]
    edge = np.zeros((count, BRANCHES, WINDOWS, n_max, n_max), dtype=np.float32)
    attr = np.zeros((count, n_max, 2), dtype=np.float32)
    valid = np.zeros((count, n_max), dtype=np.float32)
    goal = np.zeros((count, 4), dtype=np.float32)
    reward = np.zeros((count, BRANCHES, WINDOWS), dtype=np.float32)
    widths = np.full((count, WINDOWS), DT, dtype=np.float32)
    end_idx = np.arange(WINDOWS, dtype=np.int64)[None].repeat(count, axis=0)
    window = np.eye(WINDOWS, dtype=bool)[None].repeat(count, axis=0)

    for s in range(count):
        k_stiff = float(rng.choice(k_choices))
        damp = float(rng.choice(damp_choices))
        masses = rng.uniform(0.7, 1.5, size=(n_nodes,)).astype(np.float64)
        # Build genuinely ASYMMETRIC directed causal network:
        # ~75% one-way directed edges (i->j only), ~15% bidirectional, guaranteed path from node 0!
        G = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        perm = rng.permutation(np.arange(1, n_nodes))
        # Seed a directed causal chain starting from acted root 0 -> perm[0] -> perm[1]
        G[0, perm[0]] = 1.0
        G[perm[0], perm[1]] = 1.0
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                if G[i, j] > 0 or G[j, i] > 0:
                    if rng.random() < 0.15:
                        G[j, i] = 1.0
                    continue
                u = rng.random()
                if u < 0.22:
                    G[i, j] = 1.0
                elif u < 0.44:
                    G[j, i] = 1.0
                elif u < 0.50:
                    G[i, j] = 1.0
                    G[j, i] = 1.0

        x0 = np.zeros((n_nodes, 4), dtype=np.float32)
        x0[:, :2] = rng.uniform(-1.5, 1.5, size=(n_nodes, 2))
        x0[:, 2:4] = rng.uniform(-0.4, 0.4, size=(n_nodes, 2))

        act_f = np.zeros((n_nodes, 2), dtype=np.float64)
        act_f[0] = rng.uniform(-3.0, 3.0, size=(2,))
        tr_f = _simulate_directed(x0, act_f, G, k_stiff, damp, masses)
        fact[s, :, :n_nodes] = tr_f
        fa[s, :n_nodes] = act_f
        fe[s, :n_nodes, :n_nodes] = G
        valid[s, :n_nodes] = 1.0
        attr[s, :n_nodes, 0] = masses
        attr[s, 0, 1] = 1.0
        goal[s, :2] = rng.uniform(-1.2, 1.2, size=(2,))

        for b_idx in range(BRANCHES):
            act_c = np.zeros((n_nodes, 2), dtype=np.float64)
            act_c[0] = rng.uniform(-3.2, 3.2, size=(2,))
            tr_c = _simulate_directed(x0, act_c, G, k_stiff, damp, masses)
            pose[s, b_idx, :, :n_nodes] = tr_c[1:]
            a[s, b_idx, :n_nodes] = act_c
            edge[s, b_idx, :, :n_nodes, :n_nodes] = G[None]
            target_p = tr_c[1:, 1:n_nodes, :2].mean(axis=1)
            reward[s, b_idx] = -np.linalg.norm(target_p - goal[s, :2], axis=-1)

    DIR_DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        DIR_DATA / f'dirspringcf-{split}.npz',
        x=fact[:, 0], fact=fact, fa=fa, pose=pose, a=a, fe=fe, edge=edge,
        attr=attr, valid=valid, goal=goal, reward=reward, widths=widths,
        native_widths=widths, nominal_widths=widths, end_idx=end_idx, window=window,
        same=np.ones((count,), dtype=np.float32),
        reset=np.zeros((count, BRANCHES, n_max, 4), dtype=np.float32),
    )


def load_dirspring(split, device):
    raw = np.load(DIR_DATA / f'dirspringcf-{split}.npz')
    d = {k: torch.as_tensor(raw[k], device=device) for k in raw.files}
    b, n = d['valid'].shape
    role = torch.zeros((b, n, 3), device=device)
    role[..., 0] = d['valid']
    d['role'] = role
    return d


@torch.no_grad()
def eval_directed_nonrigid(model, d, o):
    """Evaluate counterfactual delta_rmse, trajectory RMSE, DIRECTED AP/AUROC, and orientation accuracy."""
    score_key = 'dir_edge' if 'dir_edge' in o else 'edge'
    g_score = o[score_key].amax(dim=(1, 2))                          # (B, N, N)
    base = eval_springcf_metrics(o['pose'], d, g_score)

    # Directed orientation accuracy on strictly asymmetric ground-truth edges (G[i,j]=1 & G[j,i]=0)
    pm = valid_pair_mask(d['valid']) > 0.5
    G = d['fe'] > 0.5
    asym_true = pm & G & (~G.transpose(-1, -2))
    p_dir = g_score.sigmoid()
    p_rev = p_dir.transpose(-1, -2)
    if asym_true.any():
        gap = (p_dir - p_rev)[asym_true]
        ori_acc = float(((gap > 1e-4).float() + 0.5 * (gap.abs() <= 1e-4).float()).mean().item())
        base['orientation_acc'] = round(ori_acc * 100.0, 2)
    else:
        base['orientation_acc'] = None
    active = pm & (torch.maximum(p_dir, p_rev) > 0.25)
    base['edge_asymmetry'] = round(float(((p_dir - p_rev).abs() / torch.maximum(p_dir, p_rev).clamp_min(1e-4))[active].mean().item()), 4) if active.any() else 0.0
    return base


def train_and_eval_4d(model_cls, name, tr, va, te, ood, dev, out_dir, is_directed=False, steps=1600):
    torch.manual_seed(SEED)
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
                                     rt_w=0.06, sp_w=0.04, asym_w=0.025, pos_dim=2)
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
            print(f'[{name:22s}] step={step:4d} val={vm} sec={time.monotonic()-t0:.1f}s', flush=True)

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
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / f'{name}.pt')
    leak = zero_edge_leak_test(model, te)
    res = {'params': sum(p.numel() for p in model.parameters()), 'zero_edge_leak': leak}
    for sp_name, ds in (('test', te), ('transfer', ood)):
        with torch.no_grad():
            o0 = model(ds)
        r0 = eval_directed_nonrigid(model, ds, o0)
        r0['rt_harm'] = round_trip_and_harm_diagnostics(model, ds, o0)
        res[sp_name] = r0
        o5 = model.pearl_abduct(ds, steps=5, lr=0.10, reg_alpha=0.20, reg_u=0.30)
        res[f'{sp_name}_map5'] = eval_directed_nonrigid(model, ds, o5)
    print(f'DONE {name}:', json.dumps(res), flush=True)
    return res


def main():
    dev = 'cuda'
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')

    if not (DIR_DATA / 'dirspringcf-transfer.npz').exists():
        print('Generating Asymmetric DirectedSpringCF dataset (train=600, val=128, test=192, transfer=192)...', flush=True)
        generate_dirspring_split('train', 600, 600000, n_nodes=5, k_choices=(0.6, 1.4, 2.2), damp_choices=(0.10, 0.25))
        generate_dirspring_split('val', 128, 610000, n_nodes=5, k_choices=(0.6, 1.4, 2.2), damp_choices=(0.10, 0.25))
        generate_dirspring_split('test', 192, 620000, n_nodes=5, k_choices=(0.6, 1.4, 2.2), damp_choices=(0.10, 0.25))
        generate_dirspring_split('transfer', 192, 630000, n_nodes=7, k_choices=(3.2,), damp_choices=(0.18,))

    # 1. Asymmetric DirectedSpringCF: Undirected NeuralOpWhatIf vs Native Directed DirectedNeuralOpWhatIf (100% UNSUP!)
    dtr, dva, dte, dood = [load_dirspring(s, dev) for s in ('train', 'val', 'test', 'transfer')]
    summary = {'asymmetric_dirspringcf': {}, 'symmetric_springcf': {}}
    summary['asymmetric_dirspringcf']['undirected_neuralop_unsup'] = train_and_eval_4d(
        NeuralOpWhatIf, 'dirspring_undir_unsup', dtr, dva, dte, dood, dev, DIR_OUT, is_directed=False)
    summary['asymmetric_dirspringcf']['directed_neuralop_unsup'] = train_and_eval_4d(
        DirectedNeuralOpWhatIf, 'dirspring_dir_unsup', dtr, dva, dte, dood, dev, DIR_OUT, is_directed=True)

    # 2. Symmetric SpringChargeCF: Verify Native Directed preserves bidirectional symmetry cleanly!
    str_, sva, ste, sood = [load_springcf(s, dev) for s in ('train', 'val', 'test', 'transfer')]
    summary['symmetric_springcf']['directed_neuralop_unsup'] = train_and_eval_4d(
        DirectedNeuralOpWhatIf, 'symspring_dir_unsup', str_, sva, ste, sood, dev, SPRING_OUT, is_directed=True)

    DIR_OUT.mkdir(parents=True, exist_ok=True)
    (DIR_OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
