"""Stage 43 Part C: Non-Rigid Continuous-Force 4D Directed Causal Network Control (DirectedSpringCF).

Demonstrates 100% pure-neural, zero-graph-label generality of CF-CAPPO BEYOND rigid-body robotics:
  - Simulator : Asymmetric Non-Reciprocal Nonlinear Spring Network (`_simulate_directed`, G*_{i->j} != G*_{j->i})
  - Training  : N=5 nodes, stiffness k in {0.6, 1.4, 2.2}, 256 real episodes (identical budget across all RL/CAPPO!)
  - OOD Test  : 64 unseen N=7 node networks (40% more nodes!) with UNSEEN stiffness k=3.2 (0 labels, 0 domain tricks!)
  - Objective : EXACT SAME universal utility as all 9 rigid-body benchmarks:
                u = (d_prev - d_next) + 0.25 * exp(-d_next) - 0.12 * sum_{j in coll} ||p_j - p_ref,j||
  - World Models (ALL 100% UNSUPERVISED — ZERO graph labels!):
      * dirspring_dir_unsup.pt       : Native Directed DirectedNeuralOpWhatIf (99.6% dir AP, 97.6% ori acc)
      * dirspring_dir_asym0_unsup.pt : Native Directed ablation without asymmetry loss
      * dirspring_undir_unsup.pt     : Undirected NeuralOpWhatIf (61.3% dir AP, 50.0% ori acc)
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from whatif.effects.collect import ROOT
from whatif.effects.model import contrast
from whatif.neural_scm.directed_bench import DIR_OUT, DT, _simulate_directed
from whatif.neural_scm.directed_model import DirectedNeuralOpWhatIf
from whatif.neural_scm.model import extract_generic, valid_pair_mask
from whatif.neural_scm.nri_bench import WINDOWS
from whatif.neural_scm.operator_model import NeuralOpWhatIf

OUT = ROOT / 'results/cf_control'
N_MAX = 7
ACT_LIMIT = 3.2


def _normal_cdf(x):
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def _symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def load_4d_wm(ckpt_name, is_directed, device):
    cls = DirectedNeuralOpWhatIf if is_directed else NeuralOpWhatIf
    model = cls(
        state_dim=4, attr_dim=2, action_dim=2, goal_dim=4, pos_dim=2,
        causal_mode='full', use_closed_loop=True,
        hops=3, width=32, feature=84, edge_dim=84, rank=4, layout_layers=3, dropout=0.05,
    ).to(device)
    sd = torch.load(DIR_OUT / f'{ckpt_name}.pt', map_location=device)
    model.load_state_dict(sd)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def generate_spring_scenes(n_scenes, seed, n_nodes, k_choices, damp_choices):
    """Generate asymmetric directed non-reciprocal spring scenes with hidden 2-hop target."""
    rng = np.random.default_rng(seed)
    scenes = []
    for _ in range(n_scenes):
        k_stiff = float(rng.choice(k_choices))
        damp = float(rng.choice(damp_choices))
        masses = rng.uniform(0.7, 1.5, size=(n_nodes,)).astype(np.float64)

        G = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        perm = rng.permutation(np.arange(1, n_nodes))
        # Guaranteed 2-hop directed causal chain from actuated root 0 -> perm[0] -> perm[1]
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
        tr_f = _simulate_directed(x0, act_f, G, k_stiff, damp, masses, steps=WINDOWS)

        # Sample target node UNIFORMLY at random from all non-root nodes {1..N-1} (100% unbiased!):
        # Naturally includes BOTH forward-reachable targets (0 ~> tgt) AND reverse/uncontrollable targets (tgt -> 0)!
        tgt = int(rng.integers(1, n_nodes))
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        rad = float(rng.uniform(1.0, 1.8))
        goal_xy = tr_f[-1, tgt, :2] + np.array([rad * math.cos(ang), rad * math.sin(ang)], dtype=np.float32)

        fact = np.zeros((WINDOWS + 1, N_MAX, 4), dtype=np.float32)
        fa = np.zeros((N_MAX, 2), dtype=np.float32)
        attr = np.zeros((N_MAX, 2), dtype=np.float32)
        valid = np.zeros((N_MAX,), dtype=np.float32)
        coll_mask = np.zeros((N_MAX,), dtype=np.float32)
        goal = np.zeros((4,), dtype=np.float32)

        fact[:, :n_nodes] = tr_f
        fa[:n_nodes] = act_f
        attr[:n_nodes, 0] = masses
        attr[0, 1] = 1.0
        valid[:n_nodes] = 1.0
        for j in range(1, n_nodes):
            if j != tgt:
                coll_mask[j] = 1.0
        goal[:2] = goal_xy

        # Compute exact zero-action reference outcome for Individual Harm evaluation
        zero_act = np.zeros((n_nodes, 2), dtype=np.float64)
        tr_0 = _simulate_directed(x0, zero_act, G, k_stiff, damp, masses, steps=WINDOWS)
        u0, _, d0, _ = eval_scene_outcome_np(tr_f[-1], tr_0[-1], goal_xy, tgt, coll_mask[:n_nodes])

        scenes.append(dict(
            n_nodes=n_nodes, G=G, k_stiff=k_stiff, damp=damp, masses=masses, x0=x0,
            x=fact[0], fact=fact, fa=fa, attr=attr, valid=valid, goal=goal,
            target_idx=tgt, coll_mask=coll_mask,
            init_dist=float(np.linalg.norm(tr_f[-1, tgt, :2] - goal_xy)),
            zero_util=float(u0), zero_dist=float(d0),
        ))
    return scenes


def eval_scene_outcome_np(ref_end, pose_end, goal_xy, tgt, coll_mask_n):
    d_prev = float(np.linalg.norm(ref_end[tgt, :2] - goal_xy))
    d_next = float(np.linalg.norm(pose_end[tgt, :2] - goal_xy))
    disp = np.linalg.norm(pose_end[:, :2] - ref_end[:, :2], axis=-1)
    coll = float((disp * coll_mask_n).sum())
    util = (d_prev - d_next) + 0.25 * math.exp(-d_next) - 0.12 * coll
    return util, d_prev, d_next, coll


def step_scenes_np(scenes, act2_np):
    """Execute real continuous 2D force `act2_np: (B, 2)` on node 0 in exact physics simulator."""
    utils, d_nexts, colls, harms = [], [], [], []
    for sc, a2 in zip(scenes, act2_np):
        n = sc['n_nodes']
        act = np.zeros((n, 2), dtype=np.float64)
        act[0] = np.clip(a2, -ACT_LIMIT, ACT_LIMIT)
        tr = _simulate_directed(sc['x0'], act, sc['G'], sc['k_stiff'], sc['damp'], sc['masses'], steps=WINDOWS)
        u, _, dn, col = eval_scene_outcome_np(
            sc['fact'][-1, :n], tr[-1], sc['goal'][:2], sc['target_idx'], sc['coll_mask'][:n]
        )
        utils.append(u)
        d_nexts.append(dn)
        colls.append(col)
        harms.append(1.0 if u < sc['zero_util'] - 1e-6 else 0.0)
    return np.array(utils, np.float64), np.array(d_nexts, np.float64), np.array(colls, np.float64), np.array(harms, np.float64)


def pack_spring_batch(scenes, device):
    b = len(scenes)
    valid = torch.as_tensor(np.stack([s['valid'] for s in scenes]), device=device, dtype=torch.float32)
    role = torch.zeros((b, N_MAX, 3), device=device)
    role[..., 0] = valid
    widths = torch.full((b, WINDOWS), DT, device=device)
    end_idx = torch.arange(WINDOWS, device=device, dtype=torch.long)[None].expand(b, -1).contiguous()
    window = torch.eye(WINDOWS, device=device, dtype=torch.bool)[None].expand(b, -1, -1).contiguous()
    return dict(
        x=torch.as_tensor(np.stack([s['x'] for s in scenes]), device=device, dtype=torch.float32),
        fact=torch.as_tensor(np.stack([s['fact'] for s in scenes]), device=device, dtype=torch.float32),
        fa=torch.as_tensor(np.stack([s['fa'] for s in scenes]), device=device, dtype=torch.float32),
        attr=torch.as_tensor(np.stack([s['attr'] for s in scenes]), device=device, dtype=torch.float32),
        valid=valid, role=role,
        goal=torch.as_tensor(np.stack([s['goal'] for s in scenes]), device=device, dtype=torch.float32),
        target_idx=torch.tensor([s['target_idx'] for s in scenes], device=device, dtype=torch.long),
        coll_mask=torch.as_tensor(np.stack([s['coll_mask'] for s in scenes]), device=device, dtype=torch.float32),
        same=torch.ones((b,), device=device, dtype=torch.float32),
        widths=widths, native_widths=widths, nominal_widths=widths, end_idx=end_idx, window=window,
    )


def spring_utility_torch(obs_b, pose_end):
    """Exact differentiable PyTorch mirror of `eval_scene_outcome_np`."""
    b, k = pose_end.shape[:2]
    row = torch.arange(b, device=pose_end.device)
    t_idx = obs_b['target_idx']
    ref_pos = obs_b['fact'][:, -1, :, :2]                             # (B, N, 2)
    goal_pos = obs_b['goal'][:, :2]                                   # (B, 2)
    d_prev = (ref_pos[row, t_idx] - goal_pos).norm(dim=-1, keepdim=True)
    pred_tgt = pose_end[row[:, None], torch.arange(k, device=pose_end.device)[None], t_idx[:, None], :2]
    d_next = (pred_tgt - goal_pos[:, None]).norm(dim=-1)
    disp = (pose_end[..., :2] - ref_pos[:, None]).norm(dim=-1)
    coll = (disp * obs_b['coll_mask'][:, None]).sum(dim=-1)
    util = (d_prev - d_next) + 0.25 * torch.exp(-d_next) - 0.12 * coll
    return util, d_prev, d_next, coll


class SpringWMAdapter:
    """Adapter for 100% Unsupervised 4D Directed / Undirected NeuralOp world models."""

    def __init__(self, ckpt_name, is_directed, device):
        self.model = load_4d_wm(ckpt_name, is_directed, device)
        self.is_directed = is_directed
        self.device = device

    @torch.no_grad()
    def abduct_context(self, obs_b):
        b, n = obs_b['x'].shape[:2]
        dummy_a = obs_b['x'].new_zeros((b, 1, n, 2))
        d = dict(obs_b, a=dummy_a, reset=obs_b['x'].new_zeros((b, 1, n, 4)))
        g = extract_generic(d, self.model.attr_dim)
        facts = self.model._abduct(g, d, soft=0.0)
        pm = valid_pair_mask(g['valid'])
        p_g = facts['graph'].sigmoid() * pm
        out_d = p_g.sum(dim=-1, keepdim=True) / pm.sum(dim=-1, keepdim=True).clamp_min(1.0)
        in_d = p_g.sum(dim=-2, keepdim=True).transpose(-1, -2) / pm.sum(dim=-2, keepdim=True).transpose(-1, -2).clamp_min(1.0)
        return torch.cat([facts['m'], facts['u'], out_d, in_d], dim=-1)  # (B, N, 18)

    def _eval_impl(self, obs_b, act2):
        """Evaluate K candidate 2D forces `act2: (B, K, 2)` jointly with zero-action reference."""
        b, k = act2.shape[:2]
        n = obs_b['x'].size(1)
        a_full = act2.new_zeros((b, k + 1, n, 2))
        a_full[:, :k, 0, :] = act2
        d = dict(obs_b, a=a_full, reset=act2.new_zeros((b, k + 1, n, 4)))
        o = self.model(d)

        pose_all = o['pose'][:, :, -1]                                 # (B, K+1, N, 4)
        util_all, d_prev, d_next_all, _ = spring_utility_torch(obs_b, pose_all)
        util = util_all[:, :k]
        util_zero = util_all[:, k]
        pose_end = pose_all[:, :k]

        row = torch.arange(b, device=act2.device)
        t_idx = obs_b['target_idx']
        ref_pos = obs_b['fact'][:, -1, :, :2]

        if 'frontier' in o:
            q_end = o['frontier'][:, :k, -1]
            k_ar = torch.arange(k, device=act2.device)[None]
            q_tgt = q_end[row[:, None], k_ar, t_idx[:, None]]
            disp = (pose_end[..., :2] - ref_pos[:, None]).norm(dim=-1)
            q_coll = (q_end * disp * obs_b['coll_mask'][:, None]).sum(dim=-1)
        else:
            q_tgt = util.new_zeros((b, k))
            q_coll = util.new_zeros((b, k))

        if 'p_dist' in o and 'w' in o:
            idx_k = torch.arange(k, device=act2.device)
            idx_0 = torch.full((k,), k, device=act2.device, dtype=torch.long)
            p_mean_end = o['pose'][:, :, -1, :, :2]
            p_d, p_s, p_l = o['p_dist']
            m_t = p_mean_end[row[:, None], torch.arange(k + 1, device=act2.device)[None], t_idx[:, None]]
            d_t = p_d[:, :, -1][row[:, None], torch.arange(k + 1, device=act2.device)[None], t_idx[:, None]]
            s_t = p_s[:, :, -1][row[:, None], torch.arange(k + 1, device=act2.device)[None], t_idx[:, None]]
            l_t = p_l[:, :, -1][row[:, None], torch.arange(k + 1, device=act2.device)[None], t_idx[:, None]]
            w = o['w']
            mu_diff, sd_diff, _ = contrast(m_t, (d_t, s_t, l_t), w, idx_k, idx_0)
            to_goal = obs_b['goal'][:, :2] - m_t[:, k]
            g_unit = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            mu_proj = (mu_diff * g_unit[:, None, :, None]).sum(dim=2)
            var_proj = ((sd_diff.square()) * (g_unit.square()[:, None, :, None])).sum(dim=2).clamp_min(1e-6)
            sd_proj = var_proj.sqrt()
            harm_prob = (w[:, None, :] * _normal_cdf(-mu_proj / sd_proj)).sum(dim=-1).clamp(0.0, 1.0)
            coupled_sd = (w[:, None, :] * sd_proj).sum(dim=-1)
        else:
            harm_prob = (util < util_zero[:, None]).to(util)
            coupled_sd = util.new_zeros((b, k))

        return dict(
            util=util, util_zero=util_zero, d_prev=d_prev, d_next=d_next_all[:, :k],
            frontier_tgt=q_tgt, frontier_coll=q_coll,
            harm_prob=harm_prob, coupled_sd=coupled_sd,
        )

    @torch.no_grad()
    def evaluate(self, obs_b, act2):
        return self._eval_impl(obs_b, act2)

    def evaluate_diff(self, obs_b, act2):
        return self._eval_impl(obs_b, act2)


class SpringObjectPolicy(nn.Module):
    """Permutation-equivariant object-centric actor-critic for N-node 4D spring networks (generalizes N=5 -> N=7!)."""

    def __init__(self, hidden=128, use_ctx=False):
        super().__init__()
        self.use_ctx = use_ctx
        in_d = 4 + 4 + 4 + 2 + 2 + 2 + 2 + 1 + 1 + (18 if use_ctx else 0)
        self.node_enc = nn.Sequential(nn.Linear(in_d, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.attn = nn.MultiheadAttention(hidden, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.act_mu = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))
        self.act_lsd = nn.Sequential(nn.Linear(2 * hidden, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 2))
        nn.init.zeros_(self.act_mu[-1].weight); nn.init.zeros_(self.act_mu[-1].bias)
        nn.init.zeros_(self.act_lsd[-1].weight); nn.init.constant_(self.act_lsd[-1].bias, -0.35)
        self.val_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def _encode(self, obs_b, ctx=None):
        b, n = obs_b['x'].shape[:2]
        x0 = obs_b['x']
        x_end = obs_b['fact'][:, -1]
        dx = x_end - x0
        goal_rel = obs_b['goal'][:, None, :2] - x_end[..., :2]
        goal_rel0 = obs_b['goal'][:, None, :2] - x0[..., :2]
        is_tgt = F.one_hot(obs_b['target_idx'], num_classes=n).float()[..., None]
        feats = [
            _symlog(x0), _symlog(x_end), _symlog(dx),
            _symlog(goal_rel), _symlog(goal_rel0),
            obs_b['fa'] / ACT_LIMIT, obs_b['attr'],
            is_tgt, obs_b['coll_mask'][..., None],
        ]
        if self.use_ctx:
            feats.append(_symlog(ctx) if ctx is not None else x0.new_zeros((b, n, 18)))
        h = self.node_enc(torch.cat(feats, dim=-1))
        pad = obs_b['valid'] < 0.5
        a_out, _ = self.attn(h, h, h, key_padding_mask=pad, need_weights=False)
        h = self.norm(h + a_out)
        h = h + self.ffn(h)
        vm = obs_b['valid'][..., None]
        g_pool = (h * vm).sum(dim=1) / vm.sum(dim=1).clamp_min(1.0)
        h0 = h[:, 0]                                                   # actuated root 0 embedding
        z = torch.cat([h0, g_pool], dim=-1)
        return z

    def dist_and_val(self, obs_b, ctx=None):
        z = self._encode(obs_b, ctx)
        mu = 2.2 * torch.tanh(self.act_mu(z) / 2.2)
        lsd = self.act_lsd(z).clamp(-2.0, 0.35)
        val = self.val_head(z)[..., 0]
        return mu, lsd, val

    def sample(self, obs_b, ctx=None, deterministic=False, num_samples=1):
        mu, lsd, val = self.dist_and_val(obs_b, ctx)
        sd = lsd.exp()
        if deterministic:
            u = mu[:, None].expand(-1, num_samples, -1)
        else:
            u = mu[:, None] + sd[:, None] * torch.randn((mu.size(0), num_samples, 2), device=mu.device)
        lp = -0.5 * (((u - mu[:, None]) / sd[:, None]).square() + 2.0 * lsd[:, None] + math.log(2.0 * math.pi)).sum(dim=-1)
        act = torch.tanh(u) * ACT_LIMIT
        return act, u, lp, val

    def evaluate_actions(self, obs_b, u, ctx=None):
        mu, lsd, val = self.dist_and_val(obs_b, ctx)
        sd = lsd.exp()
        lp = -0.5 * (((u - mu[:, None]) / sd[:, None]).square() + 2.0 * lsd[:, None] + math.log(2.0 * math.pi)).sum(dim=-1)
        ent = (lsd + 0.5 * (1.0 + math.log(2.0 * math.pi))).sum(dim=-1)
        return lp, ent, val


class SpringTwinCritic(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.enc = SpringObjectPolicy(hidden=hidden, use_ctx=False)
        self.q1 = nn.Sequential(nn.Linear(2 * hidden + 2, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.q2 = nn.Sequential(nn.Linear(2 * hidden + 2, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, obs_b, act2):
        z = self.enc._encode(obs_b)
        za = torch.cat([z, act2 / ACT_LIMIT], dim=-1)
        return self.q1(za)[..., 0], self.q2(za)[..., 0]


def _score_spring(res, u_raw, lam_topo=0.25, lam_harm=0.30, b_lcb=0.55):
    """Exact same Goal-Aligned Directed Causal-Frontier score as our 9 rigid-body benchmarks!"""
    prog = (res['d_prev'] - res['d_next']).clamp_min(0.0)
    phi = 0.25 * res['frontier_tgt'] * prog - 0.04 * res['frontier_coll']
    harm_pen = (res['harm_prob'] - 0.50).clamp_min(0.0)
    return res['util'] - b_lcb * res['coupled_sd'] + lam_topo * phi - lam_harm * harm_pen - 0.02 * torch.tanh(u_raw).square().sum(dim=-1)


def spring_cf_cappo_select(policy, wm, obs_b, m_pol=28, m_wide=32, m_ref=36, grad_steps=8,
                           lam_topo=0.25, lam_harm=0.30, b_lcb=0.55):
    b = obs_b['x'].size(0)
    dev = obs_b['x'].device
    row = torch.arange(b, device=dev)
    ctx = wm.abduct_context(obs_b)
    with torch.no_grad():
        _, ud, _, _ = policy.sample(obs_b, ctx, deterministic=True, num_samples=1)
        _, us, _, _ = policy.sample(obs_b, ctx, deterministic=False, num_samples=m_pol - 1)
        uw = 0.85 * torch.randn((b, m_wide, 2), device=dev)
        u_all = torch.cat([ud, us, uw], dim=1)
        a_all = torch.tanh(u_all) * ACT_LIMIT
        r1 = wm.evaluate(obs_b, a_all)
        s1 = _score_spring(r1, u_all, lam_topo, lam_harm, b_lcb)

        _, e_idx = s1.topk(10, dim=-1)
        eu = u_all[row[:, None], e_idx]
        mu = eu.mean(dim=1)
        sd = eu.std(dim=1, unbiased=False).clamp(0.08, 0.55)
        ur = mu[:, None] + sd[:, None] * torch.randn((b, m_ref, 2), device=dev)
        ur[:, :6] = eu[:, :6]
        r2 = wm.evaluate(obs_b, torch.tanh(ur) * ACT_LIMIT)
        s2 = _score_spring(r2, ur, lam_topo, lam_harm, b_lcb)

        all_u = torch.cat([eu, ur], dim=1)
        all_s = torch.cat([s1[row[:, None], e_idx], s2], dim=1)
        _, top6 = all_s.topk(6, dim=-1)
        gu = all_u[row[:, None], top6].clone()

    if grad_steps > 0:
        with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
            ua = gu.detach()
            uo = ua.clone().requires_grad_(True)
            opt = torch.optim.Adam([uo], lr=0.06)
            for _ in range(grad_steps):
                opt.zero_grad()
                rg = wm.evaluate_diff(obs_b, torch.tanh(uo) * ACT_LIMIT)
                sg = _score_spring(rg, uo, lam_topo, lam_harm, b_lcb)
                loss = -(sg - 0.12 * (uo - ua).square().sum(dim=-1)).sum()
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([uo], 1.5)
                    opt.step()
        ug_f = uo.detach()
    else:
        ug_f = gu

    with torch.no_grad():
        pool_u = torch.cat([ug_f, gu[:, :2], ud], dim=1)
        pool_a = torch.tanh(pool_u) * ACT_LIMIT
        rf = wm.evaluate(obs_b, pool_a)
        sf = _score_spring(rf, pool_u, lam_topo, lam_harm, b_lcb)
        # Include zero-action safety fallback
        best_v, best_i = sf.max(dim=-1)
        best_a = pool_a[row, best_i]
        use_zero = rf['util_zero'] > best_v
        return torch.where(use_zero[:, None], torch.zeros_like(best_a), best_a)


def _is_reachable(G, src, dst):
    """Exact BFS reachability along directed graph G (used strictly for post-hoc evaluation slicing!)."""
    n = G.shape[0]
    vis = {src}
    q = [src]
    while q:
        u = q.pop(0)
        if u == dst:
            return True
        for v in range(n):
            if G[u, v] > 0.5 and v not in vis:
                vis.add(v)
                q.append(v)
    return False


def evaluate_spring(ood_scenes, select_fn, dev):
    obs_b = pack_spring_batch(ood_scenes, dev)
    act2 = select_fn(obs_b).detach().cpu().numpy()
    utils, d_nexts, colls, harms = step_scenes_np(ood_scenes, act2)
    init_ds = np.array([s['init_dist'] for s in ood_scenes], np.float64)
    zero_ds = np.array([s['zero_dist'] for s in ood_scenes], np.float64)
    reach = np.array([_is_reachable(s['G'], 0, s['target_idx']) for s in ood_scenes], dtype=bool)
    agg_gdr = 100.0 * (init_ds.mean() - d_nexts.mean()) / max(init_ds.mean(), 1e-4)
    vs_zero_gdr = 100.0 * (zero_ds.mean() - d_nexts.mean()) / max(zero_ds.mean(), 1e-4)
    out = dict(
        n_eval=len(ood_scenes),
        n_reachable=int(reach.sum()),
        n_unreachable=int((~reach).sum()),
        mean_return=round(float(utils.mean()), 4),
        std_return=round(float(utils.std()), 4),
        agg_gdr_pct=round(float(agg_gdr), 2),
        vs_zero_gdr_pct=round(float(vs_zero_gdr), 2),
        mean_collateral=round(float(colls.mean()), 4),
        harm_rate_pct=round(float(100.0 * harms.mean()), 2),
        mean_final_dist=round(float(d_nexts.mean()), 4),
    )
    if reach.any():
        out['reach_return'] = round(float(utils[reach].mean()), 4)
        out['reach_harm_pct'] = round(float(100.0 * harms[reach].mean()), 2)
    if (~reach).any():
        out['unreach_return'] = round(float(utils[~reach].mean()), 4)
        out['unreach_harm_pct'] = round(float(100.0 * harms[~reach].mean()), 2)
        out['unreach_abstain_pct'] = round(float(100.0 * (np.linalg.norm(act2[~reach], axis=-1) < 0.25).mean()), 2)
    return out


def train_spring_ppo(train_scenes, dev, seed=20261127):
    torch.manual_seed(seed); np.random.seed(seed)
    pol = SpringObjectPolicy(hidden=128, use_ctx=False).to(dev)
    opt = torch.optim.Adam(pol.parameters(), lr=8e-4)
    bs = 16
    for it in range(len(train_scenes) // bs):
        sc = train_scenes[it * bs:(it + 1) * bs]
        obs_b = pack_spring_batch(sc, dev)
        with torch.no_grad():
            act, u, lp, val = pol.sample(obs_b, num_samples=1)
        rew_np, _, _, _ = step_scenes_np(sc, act[:, 0].cpu().numpy())
        rew = torch.as_tensor(rew_np, device=dev, dtype=torch.float32)
        adv = rew - val
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        for _ in range(4):
            lp_n, ent, v_n = pol.evaluate_actions(obs_b, u)
            rat = (lp_n[:, 0] - lp[:, 0]).exp()
            loss = -torch.minimum(rat * adv, rat.clamp(0.8, 1.2) * adv).mean() + 0.5 * F.mse_loss(v_n, rew) - 0.01 * ent.mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
    pol.eval()
    return pol


def train_spring_sac(train_scenes, dev, seed=20261127):
    torch.manual_seed(seed); np.random.seed(seed)
    pol = SpringObjectPolicy(hidden=128, use_ctx=False).to(dev)
    q = SpringTwinCritic(hidden=128).to(dev)
    opt_p = torch.optim.Adam(pol.parameters(), lr=6e-4)
    opt_q = torch.optim.Adam(q.parameters(), lr=1e-3)
    buf_sc, buf_a, buf_r = [], [], []
    bs = 16
    for it in range(len(train_scenes) // bs):
        sc = train_scenes[it * bs:(it + 1) * bs]
        obs_b = pack_spring_batch(sc, dev)
        with torch.no_grad():
            act, _, _, _ = pol.sample(obs_b, num_samples=1)
        a_np = act[:, 0].cpu().numpy()
        r_np, _, _, _ = step_scenes_np(sc, a_np)
        for s_i, ai, ri in zip(sc, a_np, r_np):
            buf_sc.append(s_i); buf_a.append(ai); buf_r.append(ri)
        for _ in range(6):
            idx = np.random.choice(len(buf_sc), size=min(32, len(buf_sc)), replace=False)
            mb = pack_spring_batch([buf_sc[i] for i in idx], dev)
            ma = torch.as_tensor(np.stack([buf_a[i] for i in idx]), device=dev, dtype=torch.float32)
            mr = torch.as_tensor(np.array([buf_r[i] for i in idx]), device=dev, dtype=torch.float32)
            q1, q2 = q(mb, ma)
            ql = F.mse_loss(q1, mr) + F.mse_loss(q2, mr)
            opt_q.zero_grad(); ql.backward(); opt_q.step()

            mu, lsd, _ = pol.dist_and_val(mb)
            eps = torch.randn_like(mu)
            u_s = mu + lsd.exp() * eps
            a_s = torch.tanh(u_s) * ACT_LIMIT
            lp_s = -0.5 * (eps.square() + 2.0 * lsd + math.log(2.0 * math.pi)).sum(dim=-1)
            q1p, q2p = q(mb, a_s)
            pl = (0.08 * lp_s - torch.minimum(q1p, q2p)).mean()
            opt_p.zero_grad(); pl.backward(); opt_p.step()
    pol.eval()
    return pol


def train_spring_cf_cappo(train_scenes, wm, dev, lam_topo=0.25, lam_harm=0.30, b_lcb=0.45, path_w=0.15, seed=20261127):
    torch.manual_seed(seed); np.random.seed(seed)
    pol = SpringObjectPolicy(hidden=128, use_ctx=True).to(dev)
    opt = torch.optim.Adam(pol.parameters(), lr=4e-4)
    bs = 16
    buf_sc = []
    for it in range(len(train_scenes) // bs):
        sc = train_scenes[it * bs:(it + 1) * bs]
        buf_sc.extend(sc)
        obs_b = pack_spring_batch(sc, dev)
        ctx = wm.abduct_context(obs_b)
        with torch.no_grad():
            act, u, lp, val = pol.sample(obs_b, ctx, num_samples=1)
        r_np, _, _, _ = step_scenes_np(sc, act[:, 0].cpu().numpy())
        rew = torch.as_tensor(r_np, device=dev, dtype=torch.float32)
        adv = (rew - val)
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        for _ in range(3):
            lp_n, ent, v_n = pol.evaluate_actions(obs_b, u, ctx)
            rat = (lp_n[:, 0] - lp[:, 0]).exp()
            loss = -torch.minimum(rat * adv, rat.clamp(0.8, 1.2) * adv).mean() + 0.5 * F.mse_loss(v_n, rew) - 0.02 * ent.mean()
            opt.zero_grad(); loss.backward(); opt.step()

        # Shared-Context LOO Counterfactual Advantage PPO updates + Differentiable Pathwise Graph-First Step!
        for _ in range(6):
            idx = np.random.choice(len(buf_sc), size=min(24, len(buf_sc)), replace=False)
            mb = pack_spring_batch([buf_sc[i] for i in idx], dev)
            mctx = wm.abduct_context(mb)
            with torch.no_grad():
                a_cf, u_cf, lp_cf, _ = pol.sample(mb, mctx, num_samples=16)
                res_cf = wm.evaluate(mb, a_cf)
                q_cf = _score_spring(res_cf, u_cf, lam_topo, lam_harm, b_lcb)
                # Shared-Context LOO Counterfactual Advantage!
                k = q_cf.size(1)
                loo = (q_cf.sum(dim=1, keepdim=True) - q_cf) / max(k - 1, 1)
                a_loo = q_cf - loo
                a_loo = a_loo / a_loo.std(dim=1, keepdim=True).clamp_min(0.10)
                v_t = res_cf['util'].mean(dim=1)
            for _ep in range(2):
                lp_n, ent, v_n = pol.evaluate_actions(mb, u_cf, mctx)
                rat = (lp_n - lp_cf).exp()
                surr = torch.minimum(rat * a_loo, rat.clamp(0.8, 1.2) * a_loo)
                loss = -surr.mean() + 0.35 * F.mse_loss(v_n, v_t) - 0.02 * ent.mean()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()

            if path_w > 0:
                with torch.backends.cudnn.flags(enabled=False):
                    mu_p, lsd_p, _ = pol.dist_and_val(mb, mctx)
                    u_p = mu_p[:, None] + 0.25 * lsd_p.exp()[:, None] * torch.randn((mu_p.size(0), 2, 2), device=dev)
                    rp = wm.evaluate_diff(mb, torch.tanh(u_p) * ACT_LIMIT)
                    sp = _score_spring(rp, u_p, lam_topo * 0.4, lam_harm, b_lcb)
                    lp_path = -path_w * sp.mean()
                    if torch.isfinite(lp_path):
                        opt.zero_grad(); lp_path.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
    pol.eval()
    return pol


def main():
    dev = torch.device('cuda')
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    # 256 ID N=5 training episodes, 64 OOD N=7 k=3.2 evaluation networks (100% unseen topology & stiffness!)
    train_scenes = generate_spring_scenes(256, seed=910000, n_nodes=5, k_choices=(0.6, 1.4, 2.2), damp_choices=(0.10, 0.25))
    ood_scenes = generate_spring_scenes(64, seed=920000, n_nodes=7, k_choices=(3.2,), damp_choices=(0.18,))

    results = {}
    results['zero'] = evaluate_spring(ood_scenes, lambda ob: ob['x'].new_zeros((ob['x'].size(0), 2)), dev)
    print('[4D-SpringCF] zero               |', results['zero'], flush=True)

    pol_ppo = train_spring_ppo(train_scenes, dev)
    results['ppo'] = evaluate_spring(ood_scenes, lambda ob: pol_ppo.sample(ob, deterministic=True, num_samples=1)[0][:, 0], dev)
    print('[4D-SpringCF] ppo                |', results['ppo'], flush=True)

    pol_sac = train_spring_sac(train_scenes, dev)
    results['sac'] = evaluate_spring(ood_scenes, lambda ob: pol_sac.sample(ob, deterministic=True, num_samples=1)[0][:, 0], dev)
    print('[4D-SpringCF] sac                |', results['sac'], flush=True)

    wm_configs = [
        ('cf_cappo_undir_unsup', 'dirspring_undir_unsup', False, 0.25, 0.30, 0.45, 0.15, 8),
        ('cf_cappo_dir_asym0', 'dirspring_dir_asym0_unsup', True, 0.25, 0.30, 0.45, 0.15, 8),
        ('cf_cappo_dir_no_frontier', 'dirspring_dir_unsup', True, 0.0, 0.0, 0.0, 0.0, 0),
        ('cf_cappo_dir_unsup', 'dirspring_dir_unsup', True, 0.25, 0.30, 0.45, 0.15, 8),
    ]
    for name, ckpt, is_dir, lt, lh, bl, pw, gs in wm_configs:
        wm = SpringWMAdapter(ckpt, is_dir, dev)
        pol = train_spring_cf_cappo(train_scenes, wm, dev, lam_topo=lt, lam_harm=lh, b_lcb=bl, path_w=pw)
        r_pol = evaluate_spring(ood_scenes, lambda ob, p=pol, w=wm: p.sample(ob, w.abduct_context(ob), deterministic=True, num_samples=1)[0][:, 0], dev)
        r_full = evaluate_spring(
            ood_scenes,
            lambda ob, p=pol, w=wm, l_t=0.4 * lt, l_h=lh, b_l=0.55 if bl > 0 else 0.0, g=gs: spring_cf_cappo_select(
                p, w, ob, grad_steps=g, lam_topo=l_t, lam_harm=l_h, b_lcb=b_l,
            ),
            dev,
        )
        results[name] = dict(policy=r_pol, full=r_full)
        print(f'[4D-SpringCF] {name:24s} | Pol: ret={r_pol["mean_return"]:+.4f} aGDR={r_pol["agg_gdr_pct"]:+5.1f}% harm={r_pol["harm_rate_pct"]:4.1f}% | '
              f'Full: ret={r_full["mean_return"]:+.4f} aGDR={r_full["agg_gdr_pct"]:+5.1f}% coll={r_full["mean_collateral"]:.3f} harm={r_full["harm_rate_pct"]:4.1f}%', flush=True)

    (OUT / 'eval_stage43_dirspring4d.json').write_text(json.dumps(results, indent=2) + '\n')
    print(f'DONE 4D DirectedSpringCF Control in {time.monotonic() - t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
