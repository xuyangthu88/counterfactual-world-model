"""Stage 38 Cross-Paradigm Generalization Benchmark: SpringChargeCF (Non-Rigid-Body / Non-Contact Causal World).

Follows NRI (Kipf et al., ICML 2018) & ACD (Lowe et al., CLeaR 2022), extended to counterfactual
continuous action interventions & unobserved stiffness regimes:
  - ZERO rigid bodies, ZERO boxes, ZERO spatial contact, ZERO SE(3) poses!
  - N interacting 2D continuous particles (N=5 train/val/test -> N=7 OOD transfer) with 4D state [px, py, vx, vy].
  - Hidden sparse non-contact spring graph G* (edge prob ~0.32, completely independent of spatial distance!).
  - Unobserved per-scene nonlinear stiffness k_scene in {0.6, 1.4, 2.2} (train/test) -> unseen k=3.2 & N=7 (transfer!).
  - Evaluates the EXACT SAME PureNeuralWhatIf class (ZERO code changes!) trained 100% UNSUPERVISED
    (ZERO G* edge labels during training!) vs PETS, NCII, Dense Relational GNN, Marginal, and No-Abduction.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F

from whatif.effects.calibrate import loss as cal_loss
from whatif.effects.collect import ROOT
if str(ROOT / 'work/stage7/upstream/mbrl') not in sys.path:
    sys.path.insert(0, str(ROOT / 'work/stage7/upstream/mbrl'))
from whatif.effects.baseline import pets_batch, pets_build, pets_context
from whatif.effects.data import subset
from whatif.effects.fit import normal_nll, paired_actions
from whatif.effects.model import average, contrast
from whatif.stabilized.fit import update_ema
from .evaluate import round_trip_and_harm_diagnostics, zero_edge_leak_test
from .fit import neural_scm_loss
from .model import PureNeuralWhatIf, valid_pair_mask

DATA_DIR = ROOT / 'data/springcf'
OUT_DIR = ROOT / 'results/springcf'
MAX_N = 7
WINDOWS = 5
K_BRANCHES = 4
SEED = 20261127


def _rk4_step(pos, vel, adj, k_stiff, damp, force_ext, dt):
    """Exact 4th-order Runge-Kutta step for coupled nonlinear spring oscillators (N, 2)."""
    def accel(p, v):
        dp = p[:, None, :] - p[None, :, :]                   # (N, N, 2) = p_i - p_j
        r2 = (dp * dp).sum(axis=-1, keepdims=True)
        f_pair = -adj[..., None] * k_stiff * (1.0 + 0.12 * r2) * dp
        return f_pair.sum(axis=1) - damp * v + force_ext

    k1_p, k1_v = vel, accel(pos, vel)
    k2_p, k2_v = vel + 0.5 * dt * k1_v, accel(pos + 0.5 * dt * k1_p, vel + 0.5 * dt * k1_v)
    k3_p, k3_v = vel + 0.5 * dt * k2_v, accel(pos + 0.5 * dt * k2_p, vel + 0.5 * dt * k2_v)
    k4_p, k4_v = vel + dt * k3_v, accel(pos + dt * k3_p, vel + dt * k3_v)
    p_next = pos + (dt / 6.0) * (k1_p + 2 * k2_p + 2 * k3_p + k4_p)
    v_next = vel + (dt / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)
    return p_next, v_next


def _simulate_window(pos, vel, adj, k_stiff, damp, force_ext, substeps=4, dt=0.05):
    p, v = pos.copy(), vel.copy()
    for _ in range(substeps):
        p, v = _rk4_step(p, v, adj, k_stiff, damp, force_ext, dt)
    return p, v


def generate_split(split, count, seed_base, n_nodes, k_choices, damp_choices):
    rng = np.random.default_rng(seed_base)
    x_arr = np.zeros((count, MAX_N, 4), np.float32)
    fact_arr = np.zeros((count, WINDOWS + 1, MAX_N, 4), np.float32)
    fa_arr = np.zeros((count, MAX_N, 2), np.float32)
    a_arr = np.zeros((count, K_BRANCHES, MAX_N, 2), np.float32)
    pose_arr = np.zeros((count, K_BRANCHES, WINDOWS, MAX_N, 4), np.float32)
    edge_arr = np.zeros((count, K_BRANCHES, WINDOWS, MAX_N, MAX_N), np.float32)
    fe_arr = np.zeros((count, MAX_N, MAX_N), np.float32)
    rew_arr = np.zeros((count, K_BRANCHES, WINDOWS), np.float32)
    valid_arr = np.zeros((count, MAX_N), np.float32)
    attr_arr = np.zeros((count, MAX_N, 2), np.float32)
    goal_arr = np.zeros((count, 4), np.float32)
    k_arr = np.zeros((count,), np.float32)
    seed_arr = np.arange(seed_base, seed_base + count, dtype=np.int64)

    for idx in range(count):
        # Sample sparse hidden non-contact causal graph (at least 1 edge per connected pair, ~32% density)
        adj = np.zeros((n_nodes, n_nodes), np.float32)
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                if rng.random() < 0.34:
                    adj[i, j] = adj[j, i] = 1.0
        # Ensure acted node 0 has at least 1-2 hidden springs so interventions propagate non-trivially
        if adj[0].sum() == 0:
            nbr = int(rng.integers(1, n_nodes))
            adj[0, nbr] = adj[nbr, 0] = 1.0
        if adj.sum() < 2 * (n_nodes - 1):
            for i in range(1, n_nodes):
                if adj[i].sum() == 0 and rng.random() < 0.6:
                    j = int(rng.integers(0, n_nodes))
                    if j != i:
                        adj[i, j] = adj[j, i] = 1.0

        k_stiff = float(rng.choice(k_choices)) * float(rng.uniform(0.92, 1.08))
        damp = float(rng.choice(damp_choices))
        k_arr[idx] = k_stiff

        pos0 = rng.uniform(-1.5, 1.5, size=(n_nodes, 2)).astype(np.float32)
        vel0 = rng.uniform(-0.8, 0.8, size=(n_nodes, 2)).astype(np.float32)

        # Factual trajectory under continuous force fa on node 0 (reveals hidden graph & stiffness k!)
        fa_f = np.zeros((n_nodes, 2), np.float32)
        fa_f[0] = rng.uniform(-3.0, 3.0, size=(2,))
        fact_arr[idx, 0, :n_nodes, :2] = pos0
        fact_arr[idx, 0, :n_nodes, 2:] = vel0
        p_c, v_c = pos0.copy(), vel0.copy()
        for t in range(WINDOWS):
            p_c, v_c = _simulate_window(p_c, v_c, adj, k_stiff, damp, fa_f)
            fact_arr[idx, t + 1, :n_nodes, :2] = p_c
            fact_arr[idx, t + 1, :n_nodes, 2:] = v_c

        # Counterfactual continuation from x = fact[-1] under K=4 distinct external force interventions
        x_start_p, x_start_v = p_c.copy(), v_c.copy()
        x_arr[idx, :n_nodes, :2] = x_start_p
        x_arr[idx, :n_nodes, 2:] = x_start_v
        fa_arr[idx, :n_nodes] = fa_f
        fe_arr[idx, :n_nodes, :n_nodes] = adj
        valid_arr[idx, :n_nodes] = 1.0

        # Designate a goal position & target node (node 1) for reward / Probability-of-Harm evaluation
        tgt_node = 1
        attr_arr[idx, :n_nodes, 0] = 1.0
        attr_arr[idx, tgt_node, 1] = 1.0
        goal_pos = rng.uniform(-1.5, 1.5, size=(2,)).astype(np.float32)
        goal_arr[idx, :2] = goal_pos

        act_node = int(rng.integers(0, n_nodes))
        for b_i in range(K_BRANCHES):
            f_ext = np.zeros((n_nodes, 2), np.float32)
            # Diverse directional forces including a gentle vs strong push
            ang = 2.0 * np.pi * (b_i / K_BRANCHES) + rng.uniform(-0.35, 0.35)
            mag = rng.uniform(1.8, 4.5)
            f_ext[act_node] = np.array([mag * np.cos(ang), mag * np.sin(ang)], np.float32)
            a_arr[idx, b_i, :n_nodes] = f_ext
            pb, vb = x_start_p.copy(), x_start_v.copy()
            for t in range(WINDOWS):
                pb, vb = _simulate_window(pb, vb, adj, k_stiff, damp, f_ext)
                pose_arr[idx, b_i, t, :n_nodes, :2] = pb
                pose_arr[idx, b_i, t, :n_nodes, 2:] = vb
                edge_arr[idx, b_i, t, :n_nodes, :n_nodes] = adj
                dist_g = float(np.linalg.norm(pb[tgt_node] - goal_pos))
                rew_arr[idx, b_i, t] = -0.25 * dist_g

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / f'springcf-{split}.npz'
    np.savez_compressed(
        out_path,
        x=x_arr, fact=fact_arr, fa=fa_arr, a=a_arr, pose=pose_arr,
        edge=edge_arr, fe=fe_arr, reward=rew_arr, valid=valid_arr,
        attr=attr_arr, goal=goal_arr, k_stiff=k_arr, seed=seed_arr,
    )
    return out_path


def load_springcf(split, device='cpu'):
    with np.load(DATA_DIR / f'springcf-{split}.npz') as f:
        d = {k: torch.as_tensor(f[k], device=device) for k in f.files}
    b = d['x'].size(0)
    d['reset'] = torch.zeros((b, K_BRANCHES, MAX_N, 4), device=device)
    d['widths'] = torch.ones((b, WINDOWS), device=device)
    d['native_widths'] = torch.ones((b, WINDOWS), device=device)
    d['nominal_widths'] = torch.ones((b, WINDOWS), device=device)
    d['window'] = torch.eye(WINDOWS, dtype=torch.bool, device=device)[None].expand(b, -1, -1)
    d['end_idx'] = torch.arange(WINDOWS, device=device)[None].expand(b, -1)
    # Provide role with col 0 = valid so generic evaluation helpers work seamlessly
    role = torch.zeros((b, MAX_N, 3), device=device)
    role[..., 0] = d['valid']
    d['role'] = role
    return d


def eval_springcf_metrics(pred_pose, d, pred_graph_logits=None):
    """Compute counterfactual endpoint action-difference RMSE (pos_dim=2) & hidden graph AP/AUROC."""
    valid = d['valid'] > 0.5                                  # (B, N)
    i, j = paired_actions(d['a'])
    dp_pred = pred_pose[:, i, -1, :, :2] - pred_pose[:, j, -1, :, :2]
    dp_true = d['pose'][:, i, -1, :, :2] - d['pose'][:, j, -1, :, :2]
    err_sq = (dp_pred - dp_true).square().sum(dim=-1)         # (B, P, N)
    m = valid[:, None].expand_as(err_sq)
    delta_rmse = float(err_sq[m].mean().sqrt().item())

    # Also full trajectory RMSE
    pos_err = (pred_pose[..., :2] - d['pose'][..., :2]).square().sum(dim=-1)
    mv = valid[:, None, None].expand_as(pos_err)
    traj_rmse = float(pos_err[mv].mean().sqrt().item())

    res = dict(delta_rmse=round(delta_rmse, 4), traj_rmse=round(traj_rmse, 4))
    if pred_graph_logits is not None:
        pm = (valid_pair_mask(d['valid']) > 0.5)
        y_true = d['fe'][pm].cpu().numpy()
        y_score = pred_graph_logits.sigmoid()[pm].cpu().numpy()
        if len(np.unique(y_true)) == 2:
            res['graph_ap'] = round(float(average_precision_score(y_true, y_score)), 4)
            res['graph_auroc'] = round(float(roc_auc_score(y_true, y_score)), 4)
    return res


def train_pets_springcf(train_d, dev):
    """Original unmodified upstream PETS (mbrl probabilistic MLP ensemble) baseline on SpringChargeCF."""
    from mbrl.models import ModelTrainer
    from mbrl.util.replay_buffer import BootstrapIterator

    ckpt_path = OUT_DIR / 'pets_orig.pt'
    batch = pets_batch(train_d)
    in_size = batch.obs.shape[-1] + batch.act.shape[-1]
    out_size = batch.obs.shape[-1] + 1
    model = pets_build(in_size, out_size, dev, True)
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev)
        model.load_state_dict(ck['model'])
        model.input_normalizer.mean, model.input_normalizer.std = ck['mean'], ck['std']
        model.model.set_elite(ck['elites'])
        return model.eval()
    model.update_normalizer(batch)
    it = BootstrapIterator(batch, 64, 7, shuffle_each_epoch=True, permute_indices=True,
                           rng=np.random.default_rng(SEED))
    trainer = ModelTrainer(model, optim_lr=1e-4, weight_decay=5e-4)
    trainer.train(it, num_epochs=120, patience=20, silent=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    norm = model.input_normalizer
    torch.save(dict(model=model.state_dict(), mean=norm.mean, std=norm.std,
                    elites=[int(i) for i in model.model.elite_models]), ckpt_path)
    return model.eval()


@torch.no_grad()
def predict_pets_springcf(model, d, dev):
    b, k, n = d['a'].shape[:3]
    dx = d['x'].size(-1)
    particles = 20
    torch.manual_seed(345)
    rng = torch.Generator(device=dev).manual_seed(345)
    initial = (d['x'][:, None] + d['reset']).flatten(-2)
    position = initial[:, :, None].expand(-1, -1, particles, -1).reshape(-1, n * dx)
    state = model.reset(position, rng=rng)
    results = []
    for cmd in pets_context(d).unbind(2):
        cmd = cmd[:, :, None].expand(-1, -1, particles, -1).flatten(0, 2)
        pose, _, _, state = model.sample(cmd, state, deterministic=False, rng=rng)
        results.append(pose.reshape(b, k, particles, n, dx))
    return torch.stack(results, dim=3).mean(dim=2)


class SimpleNCII4D(torch.nn.Module):
    """Original NCII-style unsupervised interaction detector adapted cleanly to 4D states & 2D actions."""

    def __init__(self, n=MAX_N, h=96):
        super().__init__()
        self.n = n
        self.self_enc = torch.nn.Sequential(torch.nn.Linear(4 + 2 + 2, h), torch.nn.ReLU(), torch.nn.Linear(h, h))
        self.pair_enc = torch.nn.Sequential(torch.nn.Linear(8 + 2 + 2, h), torch.nn.ReLU(), torch.nn.Linear(h, h))
        self.fwd = torch.nn.Sequential(torch.nn.Linear(2 * h, h), torch.nn.ReLU(), torch.nn.Linear(h, 8))
        self.inter = torch.nn.Sequential(torch.nn.Linear(8 + 2 + 2, h), torch.nn.ReLU(), torch.nn.Linear(h, 1))

    def embed(self, x, a, attr):
        n = x.size(1)
        own = self.self_enc(torch.cat([x, a, attr], dim=-1))
        xi = x[:, :, None].expand(-1, -1, n, -1)
        xj = x[:, None].expand(-1, n, -1, -1)
        ai = a[:, :, None].expand(-1, -1, n, -1)
        ti = attr[:, :, None].expand(-1, -1, n, -1)
        pair = self.pair_enc(torch.cat([xi, xj - xi, ai, ti], dim=-1))
        return own, pair

    def logits(self, x, a, attr):
        n = x.size(1)
        xi = x[:, :, None].expand(-1, -1, n, -1)
        xj = x[:, None].expand(-1, n, -1, -1)
        ai = a[:, :, None].expand(-1, -1, n, -1)
        ti = attr[:, :, None].expand(-1, -1, n, -1)
        l = self.inter(torch.cat([xi, xj - xi, ai, ti], dim=-1))[..., 0]
        return 0.5 * (l + l.transpose(-1, -2))


def train_ncii_springcf(train_d, dev):
    model = SimpleNCII4D().to(dev)
    b, t_f, n, dx = train_d['fact'].shape
    prev = train_d['fact'][:, :-1].flatten(0, 1)
    nxt = train_d['fact'][:, 1:].flatten(0, 1)
    act = train_d['fa'][:, None].expand(b, t_f - 1, n, 2).flatten(0, 1)
    attr = train_d['attr'][:, None].expand(b, t_f - 1, n, 2).flatten(0, 1)
    valid = train_d['valid'][:, None].expand(b, t_f - 1, n).flatten(0, 1)
    tgt = nxt - prev
    scale = tgt[valid > 0.5].std(0).clamp_min(0.05)

    of = torch.optim.Adam([*model.self_enc.parameters(), *model.pair_enc.parameters(), *model.fwd.parameters()], lr=1e-3)
    oh = torch.optim.Adam(model.inter.parameters(), lr=1e-3)
    eye = torch.eye(n, device=dev, dtype=torch.bool)

    for step in range(1, 1601):
        ix = torch.randint(len(prev), (64,), device=dev)
        xb, ab, tb, vb, yb = prev[ix], act[ix], attr[ix], valid[ix], tgt[ix] / scale
        pm = (valid_pair_mask(vb) > 0.5)
        own, pair = model.embed(xb, ab, tb)
        # Max-pool over valid incoming pairs
        full_p = pair.masked_fill(~pm[..., None], -1e4).amax(dim=1)
        mu_f, lsd_f = model.fwd(torch.cat([own, full_p], dim=-1)).chunk(2, dim=-1)
        sd_f = F.softplus(lsd_f) + 0.05
        nll_f = 0.5 * (((yb - mu_f) / sd_f).square() + 2 * sd_f.log()).sum(-1)
        mu_0, lsd_0 = model.fwd(torch.cat([own, torch.zeros_like(full_p)], dim=-1)).chunk(2, dim=-1)
        sd_0 = F.softplus(lsd_0) + 0.05
        nll_0 = 0.5 * (((yb - mu_0) / sd_0).square() + 2 * sd_0.log()).sum(-1)
        loss = (nll_f + 0.5 * nll_0)[vb > 0.5].mean()
        of.zero_grad(set_to_none=True); loss.backward(); of.step()

        if step >= 300:
            with torch.no_grad():
                own, pair = model.embed(xb, ab, tb)
                vals, srcs = pair.masked_fill(~pm[..., None], -1e4).topk(2, dim=1)
                inds = torch.arange(n, device=dev)[None, :, None, None]
                omit = torch.where(inds == srcs[:, :1], vals[:, 1:2], vals[:, :1])
                mf, lf = model.fwd(torch.cat([own, vals[:, 0]], dim=-1)).chunk(2, dim=-1)
                sf = F.softplus(lf) + 0.05
                nf = 0.5 * (((yb - mf) / sf).square() + 2 * sf.log()).sum(-1)
                mn, ln = model.fwd(torch.cat([own[:, None].expand(-1, n, -1, -1), omit], dim=-1)).chunk(2, dim=-1)
                sn = F.softplus(ln) + 0.05
                nn_l = 0.5 * (((yb[:, None] - mn) / sn).square() + 2 * sn.log()).sum(-1)
                lbl = (nn_l - nf[:, None] > 0.5).float()
            lg = model.logits(xb, ab, tb)
            hl = F.binary_cross_entropy_with_logits(lg, lbl, reduction='none')[pm].mean()
            oh.zero_grad(set_to_none=True); hl.backward(); oh.step()
    return model.eval()


def train_pure_neural_springcf(mode, train_d, val_d, dev, steps=1600, sp_w=0.04, rt_w=0.06, use_graph_sup=False):
    torch.manual_seed(SEED)
    # Strictly matched capacity across full / dense / marginal / no_abduct!
    w_dim = 36 if mode in ('dense', 'marginal') else 32
    e_dim = 96 if mode in ('dense', 'marginal') else 84
    model = PureNeuralWhatIf(
        state_dim=4, attr_dim=2, action_dim=2, goal_dim=4, pos_dim=2,
        causal_mode=mode, use_closed_loop=(mode in ('full', 'marginal')),
        hops=3, width=w_dim, feature=84, edge_dim=e_dim, layout_layers=2, dropout=0.05,
    ).to(dev)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-4)

    # Scale from training data action-diff RMS
    i, j = paired_actions(train_d['a'])
    dp = train_d['pose'][:, i, -1, :, :2] - train_d['pose'][:, j, -1, :, :2]
    scale = float(dp.square().sum(-1)[train_d['valid'][:, None].expand_as(dp[..., 0]) > 0.5].mean().sqrt().item())

    best_val = float('inf')
    best_state = None
    t0 = time.monotonic()
    for step in range(1, steps + 1):
        model.train()
        soft = max(0.0, 0.85 * (1.0 - (step - 1) / 350.0))
        b = subset(train_d, torch.randint(len(train_d['x']), (24,), device=dev))
        o = model(b, None, soft=soft, native=False, detach_dist=True,
                  return_fact_rollout=(mode in ('full', 'marginal')),
                  return_round_trip=(rt_w > 0 and mode in ('full', 'marginal') and step % 2 == 0))
        loss = neural_scm_loss(
            o, b, scale, step=step, warmup=100,
            use_graph_sup=use_graph_sup, rt_w=rt_w, sp_w=(sp_w if mode != 'dense' else 0.0), pos_dim=2,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        update_ema(ema, model, min(0.992, (1.0 + step) / (10.0 + step)))

        if step % 200 == 0 or step == steps:
            ema.eval()
            with torch.no_grad():
                ov = ema(val_d)
                vm = eval_springcf_metrics(ov['pose'], val_d, ov['edge'].amax(dim=(1, 2)))
            if vm['delta_rmse'] < best_val:
                best_val = vm['delta_rmse']
                best_state = copy.deepcopy(ema.state_dict())
            print(f'springcf [{mode:9s} sup={int(use_graph_sup)}] step={step:4d} val={vm} sec={time.monotonic()-t0:.1f}s', flush=True)

    model.load_state_dict(best_state)
    # Lightweight generic calibration pass (300 steps, arbitrary pos_dim=2!) for coupled Probability-of-Harm
    model.eval().requires_grad_(False)
    for head in (model.position_dist, model.reward_dist, model.regime):
        head.requires_grad_(True)
    opt_c = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-3)
    for _ in range(300):
        b = subset(train_d, torch.randint(len(train_d['x']), (32,), device=dev))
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
    return model.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--collect-only', action='store_true')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()

    if not (DATA_DIR / 'springcf-transfer.npz').exists() or args.collect_only:
        print('Collecting SpringChargeCF non-rigid-body dataset (train=600, val=128, test=192, transfer=192)...', flush=True)
        generate_split('train', 600, 500000, n_nodes=5, k_choices=(0.6, 1.4, 2.2), damp_choices=(0.10, 0.25))
        generate_split('val', 128, 510000, n_nodes=5, k_choices=(0.6, 1.4, 2.2), damp_choices=(0.10, 0.25))
        generate_split('test', 192, 520000, n_nodes=5, k_choices=(0.6, 1.4, 2.2), damp_choices=(0.10, 0.25))
        generate_split('transfer', 192, 530000, n_nodes=7, k_choices=(3.2,), damp_choices=(0.18,))
        print('SpringChargeCF dataset saved to', DATA_DIR, flush=True)
        if args.collect_only:
            return

    dev = args.device
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    tr, va, te, ood = [load_springcf(s, dev) for s in ('train', 'val', 'test', 'transfer')]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}

    # 1. Original unmodified PETS baseline
    pets = train_pets_springcf(tr, dev)
    summary['pets_orig'] = {
        'test': eval_springcf_metrics(predict_pets_springcf(pets, te, dev), te),
        'transfer': eval_springcf_metrics(predict_pets_springcf(pets, ood, dev), ood),
    }
    print('SpringChargeCF pets_orig:', summary['pets_orig'], flush=True)

    # 2. Unsupervised NCII baseline (hidden graph AP/AUROC)
    ncii = train_ncii_springcf(tr, dev)
    with torch.no_grad():
        for sp_name, ds in (('test', te), ('transfer', ood)):
            gl = ncii.logits(ds['fact'][:, :-1].flatten(0, 1),
                             ds['fa'][:, None].expand(-1, WINDOWS, -1, -1).flatten(0, 1),
                             ds['attr'][:, None].expand(-1, WINDOWS, -1, -1).flatten(0, 1))
            gl = gl.unflatten(0, (len(ds['x']), WINDOWS)).mean(dim=1)
            pm = valid_pair_mask(ds['valid']) > 0.5
            y_t, y_s = ds['fe'][pm].cpu().numpy(), gl.sigmoid()[pm].cpu().numpy()
            summary.setdefault('ncii_unsup', {})[sp_name] = dict(
                graph_ap=round(float(average_precision_score(y_t, y_s)), 4),
                graph_auroc=round(float(roc_auc_score(y_t, y_s)), 4),
            )
    print('SpringChargeCF ncii_unsup:', summary['ncii_unsup'], flush=True)

    # 3. PureNeuralWhatIf (100% UNSUPERVISED!) + Matched-Capacity Ablations + Supervised Upper Bound
    runs = [
        ('pure_whatif_unsup', 'full', False, 0.04, 0.06),
        ('dense_gnn', 'dense', False, 0.0, 0.0),
        ('marginal_unsup', 'marginal', False, 0.04, 0.06),
        ('no_abduct_unsup', 'no_abduct', False, 0.04, 0.0),
        ('pure_whatif_sup', 'full', True, 0.0, 0.06),
    ]
    for name, mode, sup, sp_w, rt_w in runs:
        m = train_pure_neural_springcf(mode, tr, va, dev, steps=1600, sp_w=sp_w, rt_w=rt_w, use_graph_sup=sup)
        torch.save(m.state_dict(), OUT_DIR / f'{name}.pt')
        leak = zero_edge_leak_test(m, te)
        res = {'params': sum(p.numel() for p in m.parameters()), 'zero_edge_leak': leak}
        for sp_name, ds in (('test', te), ('transfer', ood)):
            with torch.no_grad():
                o0 = m(ds)
            g_score = o0['edge'].amax(dim=(1, 2)) if mode != 'dense' else None
            r0 = eval_springcf_metrics(o0['pose'], ds, g_score)
            r0['rt_harm'] = round_trip_and_harm_diagnostics(m, ds, o0)
            res[sp_name] = r0
            if mode == 'full':
                o5 = m.pearl_abduct(ds, steps=5, lr=0.12, reg_alpha=0.20, reg_u=0.30)
                g5 = o5['edge'].amax(dim=(1, 2))
                res[f'{sp_name}_map5'] = eval_springcf_metrics(o5['pose'], ds, g5)
        summary[name] = res
        print(f'SpringChargeCF {name}:', json.dumps(res), flush=True)

    (OUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
