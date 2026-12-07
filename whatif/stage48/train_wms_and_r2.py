"""Stage 48 World-Model Training & Counterfactual Prediction R^2 Evaluation Suite.

Trains and evaluates 5 methods on the EXACT SAME paired counterfactual datasets (ZERO domain IDs, ZERO graph labels):
  1. `dense_wm`         : Matched-capacity (2.70M) graphless factual predictor (single behavior branch)
  2. `cf_jepa`          : Exact Balestriero & LeCun (arXiv:2611.24778) Eq. 2 additive residual reuse on `dense_wm`:
                          y_hat_cf(a') = f_dense(x_0, a') + [y_obs_true(a_fact) - f_dense(x_0, a_fact)]
  3. `fork_jepa`        : Exact Fork-JEPA (arXiv:2611.28350) core paired fork-future difference matching +
                          behavior anchor + lookback inverse-dynamics head on matched-capacity graphless backbone
  4. `official_egnn`    : Official E(n)-Equivariant GNN (`work/stage48/upstream/egnn`, Satorras et al. ICML 2021)
  5. `whatif_dir_unsup` : Native Directed Causal Graph World Model (`DirectedNeuralOpWhatIf`, 0 graph labels!)
                          evaluated at K=0 (amortized) and K=5 (closed-loop Pearl MAP abduction)

Computes exact Counterfactual R^2 (both `CF_Outcome_R2` verbatim CF-JEPA metric & `CF_Effect_R2`),
paired `delta_rmse`, and Multi-Body Compositional `CrossTalk_Err` on untouched objects across:
  - Suite A: ALL 4 NEW benchmarks (`fetch_push`, `fetch_slide`, `ogbench_cube`, `tworoom`)
  - Suite B: ALL 9 EXISTING OOD benchmarks (`load_9()`), giving 13 benchmarks across 5 physics engines!
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from whatif.effects.collect import ROOT
from whatif.effects.fit import paired_actions
from whatif.effects.model import average
from whatif.neural_scm.directed_model import DirectedNeuralOpWhatIf
from whatif.neural_scm.fit_dir import directed_scm_loss
from whatif.neural_scm.model import extract_generic, mlp, symlog, valid_pair_mask
from whatif.neural_scm.operator_model import NeuralOpWhatIf
from whatif.stabilized.fit import robust_sq
from .collect_data import DATA_DIR
from .envs import NEW4_DOMAINS
from .latent_op_whatif import Sim3OpWhatIf

EGNN_ROOT = ROOT / 'work/stage48/upstream/egnn'
if str(EGNN_ROOT) not in sys.path:
    sys.path.insert(0, str(EGNN_ROOT))
from models.egnn_clean.egnn_clean import EGNN as OfficialEGNN  # noqa: E402

OUT_S48 = ROOT / 'results/stage48'
SEED = 20261127


# =============================================================================
# 1. Exact Fork-JEPA Core Model (Graphless Matched Backbone + Lookback Head)
# =============================================================================
class ForkJEPAModel(nn.Module):
    """Exact Fork-JEPA (arXiv:2611.28350) core mechanism on a matched-capacity graphless backbone:
      - Graphless all-pairs dense predictor (`NeuralOpWhatIf(causal_mode='dense', use_closed_loop=False)`)
      - Lookback inverse-dynamics head predicting the applied action from `(x_0, y_end)`
      - Trained with Fork-JEPA's 3 exact losses:
          (1) Behavior anchor MSE on logged branch `a_log`
          (2) Paired fork-future difference matching MSE on `(f(a_alt) - f(a_log))` vs `(y_alt - y_log)`
          (3) Lookback inverse-dynamics MSE on `g_lookback(x_0, f(a))` vs `a`
    """

    def __init__(self):
        super().__init__()
        self.backbone = NeuralOpWhatIf(
            state_dim=9, attr_dim=17, action_dim=7, goal_dim=9, pos_dim=3,
            causal_mode='dense', use_closed_loop=False,
            hops=3, width=52, feature=152, edge_dim=154, rank=4, layout_layers=4, dropout=0.05,
        )
        # Lookback head: reads (x_0, y_hat_end - x_0, role) per node -> predicts 7D action
        self.lookback = mlp(9 + 9 + 3, 7, 128, dropout=0.05)

    def forward(self, d, soft=0.0):
        o = self.backbone(d, soft=soft)
        # Lookback prediction from initial pose + predicted endpoint displacement
        x0 = d['x'][:, None].expand(-1, o['pose'].size(1), -1, -1)
        y_end = o['pose'][:, :, -1]
        role = d['role'][:, None].expand(-1, o['pose'].size(1), -1, -1)
        lb_in = torch.cat([symlog(x0), symlog(y_end - x0), role], dim=-1)
        o['lookback_a'] = self.lookback(lb_in)
        return o


# =============================================================================
# 1b. Faithful Graphless Transformer Predictor for CF-JEPA & Fork-JEPA
# =============================================================================
class GraphlessTransformerPredictor(nn.Module):
    """Faithful graphless multi-token Transformer dynamics predictor (~2.8M params)
    matching the token-attention backbone of CF-JEPA (arXiv:2611.24778) & Fork-JEPA (arXiv:2611.28350),
    with ZERO sparse directed causal graph and ZERO Pearl closed-loop abduction."""

    def __init__(self, d_model=256, nhead=8, num_layers=4, dim_ff=768, dropout=0.05, with_lookback=False):
        super().__init__()
        self.with_lookback = bool(with_lookback)
        self.state_dim = 9
        self.attr_dim = 17
        self.use_abduct = False
        # Token input: x0(9) + v0(3) + attr(17) + action(7) + reset(9) + valid(1) + fact_diffs(5*9=45) = 91
        self.in_proj = nn.Sequential(
            nn.Linear(91, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, 5 * 9)
        if self.with_lookback:
            self.lookback = mlp(9 + 9 + 3, 7, 128, dropout=dropout)

    def forward(self, d, soft=0.0):
        x0 = d['x']                                     # (B, N, 9)
        a = d['a']                                      # (B, K, N, 7)
        reset = d['reset']                              # (B, K, N, 9)
        role = d['role']
        parts = d['parts']
        pmask = d['part_mask']
        fact = d['fact']                                # (B, 6, N, 9)
        b, k, n, _ = a.shape
        valid = (role.sum(dim=-1) > 0.5)                # (B, N)
        v_f = valid.to(x0)[..., None]
        attr = torch.cat([role, parts.flatten(-2), pmask], dim=-1)  # (B, N, 17)
        v0 = fact[:, -1, :, :3] - fact[:, -2, :, :3]
        f_diff = (fact[:, 1:] - fact[:, :-1]).permute(0, 2, 1, 3).reshape(b, n, 45)

        bk = b * k
        base_x = (x0[:, None] + reset).reshape(bk, n, 9)
        x0_e = x0[:, None].expand(b, k, n, 9).reshape(bk, n, 9)
        v0_e = v0[:, None].expand(b, k, n, 3).reshape(bk, n, 3)
        attr_e = attr[:, None].expand(b, k, n, 17).reshape(bk, n, 17)
        vf_e = v_f[:, None].expand(b, k, n, 1).reshape(bk, n, 1)
        fd_e = f_diff[:, None].expand(b, k, n, 45).reshape(bk, n, 45)
        a_e = a.reshape(bk, n, 7)
        rst_e = reset.reshape(bk, n, 9)
        pad_mask = (~valid)[:, None].expand(b, k, n).reshape(bk, n)

        tok = torch.cat([
            symlog(x0_e), symlog(v0_e), attr_e, a_e, symlog(rst_e), vf_e, symlog(fd_e),
        ], dim=-1)
        h = self.in_proj(tok)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        delta = self.out_head(self.out_norm(h)).reshape(bk, n, 5, 9).permute(0, 2, 1, 3)  # (BK, 5, N, 9)
        pose_seq = (base_x[:, None] + delta * vf_e[:, None]).reshape(b, k, 5, n, 9)
        out = dict(pose=pose_seq)
        if self.with_lookback:
            y_end = pose_seq[:, :, -1]
            x0_k = x0[:, None].expand(-1, k, -1, -1)
            role_k = role[:, None].expand(-1, k, -1, -1)
            out['lookback_a'] = self.lookback(torch.cat([symlog(x0_k), symlog(y_end - x0_k), role_k], dim=-1))
        return out


# =============================================================================
# 2. Official EGNN Multi-Step Physics Predictor (Satorras et al. ICML 2021)
# =============================================================================
class OfficialEGNNPredictor(nn.Module):
    """Wraps unmodified official `vgsatorras/egnn` (`EGNN`) for 5-step multi-object dynamics rollout."""

    def __init__(self, hidden_nf=192, n_layers=4):
        super().__init__()
        # Node features: vel(3) + rot6(6) + attr(17) + action(7) = 33
        self.egnn = OfficialEGNN(
            in_node_nf=33, hidden_nf=hidden_nf, out_node_nf=hidden_nf,
            in_edge_nf=0, device='cpu', n_layers=n_layers,
            residual=True, attention=True, normalize=True, tanh=True,
        )
        self.rot_head = nn.Linear(hidden_nf, 6)
        self.pos_scale = nn.Parameter(torch.tensor(0.25))
        self.attr_dim = 17
        self.state_dim = 9
        self.use_abduct = False

    def _build_edges(self, batch_size, n_nodes, device):
        # Fully connected all-pairs graph per batch item (no sparse causal pruning)
        rows, cols = [], []
        for i in range(n_nodes):
            for j in range(n_nodes):
                if i != j:
                    rows.append(i); cols.append(j)
        r0 = torch.tensor(rows, device=device, dtype=torch.long)
        c0 = torch.tensor(cols, device=device, dtype=torch.long)
        off = (torch.arange(batch_size, device=device, dtype=torch.long) * n_nodes)[:, None]
        return [(off + r0[None]).reshape(-1), (off + c0[None]).reshape(-1)]

    def forward(self, d, soft=0.0):
        x0 = d['x']                                     # (B, N, 9)
        a = d['a']                                      # (B, K, N, 7)
        reset = d['reset']                              # (B, K, N, 9)
        role = d['role']
        parts = d['parts']
        pmask = d['part_mask']
        b, k, n, _ = a.shape
        dev = x0.device
        valid = (role.sum(dim=-1) > 0.5).to(x0)         # (B, N)
        attr = torch.cat([role, parts.flatten(-2), pmask], dim=-1)  # (B, N, 17)

        bk = b * k
        cur = (x0[:, None] + reset).reshape(bk, n, 9)
        v0 = (d['fact'][:, -1, :, :3] - d['fact'][:, -2, :, :3])[:, None].expand(b, k, n, 3).reshape(bk, n, 3)
        attr_e = attr[:, None].expand(b, k, n, 17).reshape(bk, n, 17)
        valid_e = valid[:, None].expand(b, k, n).reshape(bk, n, 1)
        act_e = a.reshape(bk, n, 7)
        edges = self._build_edges(bk, n, dev)

        poses = []
        vel = v0
        pad_off = torch.arange(n, device=dev, dtype=x0.dtype)[None, :, None] * 10.0 + 50.0
        for _t in range(5):
            pos = cur[..., :3]
            rot = cur[..., 3:9]
            h_in = torch.cat([vel, rot, attr_e, act_e], dim=-1).reshape(bk * n, 33)
            # Keep invalid padded nodes at distinct far coordinates so EGNN never divides by 0-distance!
            safe_pos = torch.where(valid_e > 0.5, pos, pad_off.expand_as(pos))
            coord_in = safe_pos.reshape(bk * n, 3)
            h_out, coord_out = self.egnn(h_in, coord_in, edges, None)
            coord_out = coord_out.reshape(bk, n, 3)
            h_out = h_out.reshape(bk, n, -1)
            d_pos = (coord_out - safe_pos) * self.pos_scale * valid_e
            next_pos = pos + d_pos
            next_rot = rot + 0.1 * self.rot_head(h_out) * valid_e
            vel = d_pos
            cur = torch.cat([next_pos, next_rot], dim=-1)
            poses.append(cur)
        pose_seq = torch.stack(poses, dim=1).reshape(b, k, 5, n, 9)
        return dict(pose=pose_seq)


# =============================================================================
# 3. Unified Data Loader & Trainer for All 4 Architectures
# =============================================================================
def load_stage48_splits(domains=NEW4_DOMAINS):
    data = {sp: {} for sp in ('train', 'id', 'transfer')}
    for dom in domains:
        for sp in ('train', 'id', 'transfer'):
            data[sp][dom] = torch.load(DATA_DIR / f'{dom}_{sp}.pt', weights_only=False)
    return data


def _sample_batch(dom_dict, batch_size, dev):
    n = len(dom_dict['x'])
    idx = torch.randint(0, n, (batch_size,))
    return {k: v[idx].to(dev) for k, v in dom_dict.items()}


def _align_uniform_timing(d):
    """Align 5-frame uniform Stage 48 datasets so factual pass (`widths`) and counterfactual
    rollout (`native_widths`) share the EXACT same 5-step dt=1.0 integrator (zero dt mismatch for Pearl MAP!)."""
    out = dict(d)
    b = d['x'].size(0)
    dev = d['x'].device
    out['widths'] = torch.ones((b, 5), dtype=torch.float32, device=dev)
    out['native_widths'] = torch.ones((b, 5), dtype=torch.float32, device=dev)
    out['nominal_widths'] = torch.ones((b, 5), dtype=torch.float32, device=dev)
    out['end_idx'] = torch.arange(5, dtype=torch.long, device=dev)[None].expand(b, -1).contiguous()
    out['window'] = torch.eye(5, dtype=torch.bool, device=dev)[None].expand(b, -1, -1).contiguous()
    return out


def _make_retro_batch(d, k_log=1):
    """Pearl Ladder-3 retrospective counterfactual query P(Y_{a'} | x_0, A=a_log, Y=y_obs):
    Replaces `fact` with `[x_0, pose[:, k_log]]` and `fa` with `a[:, k_log]` (EXACT same logged
    branch observed by CF-JEPA Eq. 2!), triggering `same_start=1` inside `extract_generic()`."""
    out = dict(d)
    out['fact'] = torch.cat([d['x'][:, None], d['pose'][:, k_log]], dim=1)
    out['fa'] = d['a'][:, k_log]
    return out


def build_s48_model(model_kind, dev):
    if model_kind == 'dense_wm':
        m = NeuralOpWhatIf(
            state_dim=9, attr_dim=17, action_dim=7, goal_dim=9, pos_dim=3,
            causal_mode='dense', use_closed_loop=False,
            hops=3, width=52, feature=152, edge_dim=154, rank=4, layout_layers=4, dropout=0.05,
        )
    elif model_kind == 'fork_jepa':
        m = ForkJEPAModel()
    elif model_kind == 'dense_trans':
        m = GraphlessTransformerPredictor(with_lookback=False)
    elif model_kind == 'fork_jepa_trans':
        m = GraphlessTransformerPredictor(with_lookback=True)
    elif model_kind == 'official_egnn':
        m = OfficialEGNNPredictor(hidden_nf=192, n_layers=4)
    elif model_kind in ('whatif_dir_sim3_dual', 'whatif_dir_sim3_ft', 'whatif_dir_latop'):
        m = Sim3OpWhatIf(
            state_dim=9, attr_dim=17, action_dim=7, goal_dim=9, pos_dim=3,
            hops=3, width=48, feature=144, edge_dim=144, rank=4, layout_layers=4, dropout=0.05,
        )
    elif model_kind in ('whatif_dir_unsup', 'whatif_dir_opt', 'whatif_dir_pearl', 'whatif_dir_pearl_fast', 'whatif_dir_pearl_dual'):
        m = DirectedNeuralOpWhatIf(
            state_dim=9, attr_dim=17, action_dim=7, goal_dim=9, pos_dim=3,
            causal_mode='full', use_closed_loop=True,
            hops=3, width=48, feature=144, edge_dim=144, rank=4, layout_layers=4, dropout=0.05,
        )
    else:
        raise ValueError(f'Unknown model_kind={model_kind}')
    return m.to(dev)


def _domain_scales(train_data):
    scales = {}
    for dom, d in train_data.items():
        valid = (d['role'].sum(dim=-1) > 0.5).float()
        disp = (d['pose'][:, :, -1, :, :3] - d['x'][:, None, :, :3]).square().sum(dim=-1)
        rms = float((disp * valid[:, None]).sum().div(valid.sum() * d['pose'].size(1)).sqrt().clamp_min(0.25))
        scales[dom] = rms
    return scales


def train_s48_world_model(model_kind, domains=NEW4_DOMAINS, steps=2400, batch_size=24, lr=8e-4, device='cuda', tag='new4', seed=SEED):
    OUT_S48.mkdir(parents=True, exist_ok=True)
    ckpt_p = OUT_S48 / f'wm_{tag}_{model_kind}.pt'
    if ckpt_p.exists():
        print(f'[SKIP] {ckpt_p.name} already exists.', flush=True)
        return ckpt_p

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    if tag == 'new4':
        splits = load_stage48_splits(domains)
        train_data = splits['train']
        val_data = splits['id']
    else:
        from whatif.suite9.data import ALL_DOMAINS_9, load_9
        domains = ALL_DOMAINS_9
        train_data = {d: load_9(d, 'train', device='cpu') for d in domains}
        val_data = {d: load_9(d, 'val', device='cpu') for d in domains}

    scales = _domain_scales(train_data)
    model = build_s48_model(model_kind, dev)
    if model_kind == 'whatif_dir_sim3_ft':
        base_p = OUT_S48 / f'wm_{tag}_whatif_dir_unsup.pt'
        if base_p.exists():
            sd_base = torch.load(base_p, map_location=dev, weights_only=False)['model']
            miss, unexp = model.load_state_dict(sd_base, strict=False)
            print(f'  Warm-started {model_kind} from {base_p.name} (new Sim3 heads={len(miss)})', flush=True)
            lr = 4e-4
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.08)

    print(f'\n=== Training [{tag}:{model_kind}] ({n_params/1e6:.2f}M params) on {len(domains)} domains for {steps} steps ===', flush=True)
    t0 = time.monotonic()
    best_val = 1e9
    best_sd = None
    dom_list = list(domains)

    for step in range(1, steps + 1):
        model.train()
        if model_kind == 'whatif_dir_pearl':
            # Multi-domain batched Pearl training (matching fit_dir.py):
            #   - Uniform aligned dt=[1,1,1,1,1] so factual & counterfactual rollouts share exact integrator
            #   - return_fact_rollout=True + return_round_trip=True so (M, U) actively learns to abduce
            #     hidden friction/mass/rotation/wind from factual trajectories!
            #   - Equal non-static entity weighting + gentle directed sparsity (0 graph labels!)
            opt.zero_grad(set_to_none=True)
            soft = max(0.0, 0.85 * (1.0 - (step - 1) / 450.0))
            mb = 18
            for dom in dom_list:
                d = _sample_batch(train_data[dom], mb, dev)
                if tag == 'new4':
                    d = _align_uniform_timing(d)
                sc = scales[dom]
                inv_s2 = 1.0 / (sc * sc)
                valid = (d['role'].sum(dim=-1) > 0.5).float()
                d_eq = dict(d)
                role_eq = d['role'].clone()
                role_eq[..., 0] = (d['role'][..., 0] + d['role'][..., 1]).clamp_max(1.0)
                d_eq['role'] = role_eq
                o = model(
                    d_eq, soft=soft, detach_dist=True,
                    return_fact_rollout=True,
                    return_round_trip=(step % 2 == 0),
                )
                l_dom = directed_scm_loss(
                    o, d_eq, domain_scale=sc, step=step, warmup=150,
                    use_graph_sup=False, rt_w=0.14, sp_w=0.015, asym_w=0.010, pos_dim=3,
                )
                # Extra factual history reconstruction weight so MAP abduction locks onto hidden physics tightly!
                f_err = o['fact_pose'] - d['fact'][:, 1:]
                fw = (2.5 * role_eq[..., 0] + 0.5 * valid)[:, None, :, None]
                l_dom = l_dom + 0.65 * inv_s2 * average(robust_sq(f_err[..., :3], max(2.5, 4.5 * sc)), fw)
                (l_dom / len(dom_list)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()
        else:
            dom = dom_list[(step - 1) % len(dom_list)]
            d = _sample_batch(train_data[dom], batch_size, dev)
            sc = scales[dom]
            inv_s2 = 1.0 / (sc * sc)
            valid = (d['role'].sum(dim=-1) > 0.5).float()
            mov = d['role'][..., 0]
            nw = (2.5 * mov + 0.5 * valid)[:, None, None, :, None]

            if model_kind in ('dense_wm', 'dense_trans'):
                # Factual behavior-only training (randomly pick 1 logged action branch per step -> exact CF-JEPA base!)
                k_log = int((step - 1) % d['a'].size(1))
                d_sub = dict(d, a=d['a'][:, k_log:k_log + 1], reset=d['reset'][:, k_log:k_log + 1], pose=d['pose'][:, k_log:k_log + 1])
                o = model(d_sub, soft=0.0)
                err = o['pose'] - d_sub['pose']
                loss = inv_s2 * average(robust_sq(err[..., :3], max(2.5, 4.5 * sc)), nw) + 0.4 * average(err[..., 3:].square(), nw)

            elif model_kind in ('fork_jepa', 'fork_jepa_trans'):
                # EXACT Fork-JEPA (arXiv:2611.28350) 3-term objective on paired fork futures (a_log, a_alt):
                #   (1) Behavior anchor MSE on factual branch k=1
                #   (2) Paired fork-future difference matching MSE on [f(a_alt) - f(a_log)] vs [y_alt - y_log]
                #   (3) Lookback inverse-dynamics head MSE on g_lookback(x0, f(a)) -> a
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

            elif model_kind in ('whatif_dir_pearl_dual', 'whatif_dir_sim3_dual', 'whatif_dir_sim3_ft'):
                # Dual-mode (50% prospective + 50% Pearl Ladder-3 retrospective!) with full 8-substep
                # integrator, return_fact_rollout=True, return_round_trip=True, balanced entity weighting,
                # and 0 graph supervision labels!
                is_retro_step = (step % 2 == 0)
                d_in = _make_retro_batch(d, k_log=int(1 + ((step // 2) % 3))) if is_retro_step else d
                soft = 0.0 if model_kind == 'whatif_dir_sim3_ft' else max(0.0, 0.85 * (1.0 - (step - 1) / 550.0))
                d_eq = dict(d_in)
                role_eq = d_in['role'].clone()
                if model_kind == 'whatif_dir_sim3_ft':
                    # Balanced weighting: preserve strong dynamic-object accuracy (1.0) while keeping actuators (0.45) sharp!
                    role_eq[..., 0] = (d_in['role'][..., 0] + 0.45 * d_in['role'][..., 1]).clamp_max(1.0)
                else:
                    role_eq[..., 0] = (d_in['role'][..., 0] + d_in['role'][..., 1]).clamp_max(1.0)
                d_eq['role'] = role_eq
                o = model(
                    d_eq, soft=soft, detach_dist=True,
                    return_fact_rollout=is_retro_step if model_kind == 'whatif_dir_sim3_ft' else True,
                    return_round_trip=(step % 2 == 1),
                )
                loss = directed_scm_loss(
                    o, d_eq, domain_scale=sc, step=step, warmup=50 if model_kind == 'whatif_dir_sim3_ft' else 150,
                    use_graph_sup=False, rt_w=0.10, sp_w=0.015, asym_w=0.008, pos_dim=3,
                )
                if 'fact_pose' in o:
                    f_err = o['fact_pose'] - d_in['fact'][:, 1:]
                    fw = (2.5 * role_eq[..., 0] + 0.5 * valid)[:, None, :, None]
                    loss = loss + 0.55 * inv_s2 * average(robust_sq(f_err[..., :3], max(2.5, 4.5 * sc)), fw)
                if 'sim3' in o:
                    loss = loss + 0.002 * average(o['sim3'].square(), valid[..., None])

            elif model_kind in ('whatif_dir_pearl_fast', 'whatif_dir_latop'):
                # Fast high-throughput Pearl training (4x more AdamW updates/min, aligned 5-step dt,
                # return_fact_rollout=True + return_round_trip=True + equal non-static weighting, 0 graph labels!)
                if tag == 'new4':
                    d = _align_uniform_timing(d)
                soft = max(0.0, 0.85 * (1.0 - (step - 1) / 550.0))
                d_eq = dict(d)
                role_eq = d['role'].clone()
                role_eq[..., 0] = (d['role'][..., 0] + d['role'][..., 1]).clamp_max(1.0)
                d_eq['role'] = role_eq
                o = model(
                    d_eq, soft=soft, detach_dist=True,
                    return_fact_rollout=True,
                    return_round_trip=(step % 2 == 0),
                )
                loss = directed_scm_loss(
                    o, d_eq, domain_scale=sc, step=step, warmup=150,
                    use_graph_sup=False, rt_w=0.14, sp_w=0.015, asym_w=0.010, pos_dim=3,
                )
                f_err = o['fact_pose'] - d['fact'][:, 1:]
                fw = (2.5 * role_eq[..., 0] + 0.5 * valid)[:, None, :, None]
                loss = loss + 0.70 * inv_s2 * average(robust_sq(f_err[..., :3], max(2.5, 4.5 * sc)), fw)
                if 'z_u' in o:
                    loss = loss + 0.0015 * average(o['z_u'].square(), valid[..., None])

            elif model_kind in ('whatif_dir_unsup', 'whatif_dir_opt'):
                soft = max(0.0, 1.0 - step / 500.0)
                o = model(d, soft=soft, return_fact_rollout=True, return_round_trip=(step % 2 == 0))
                loss = directed_scm_loss(
                    o, d, domain_scale=sc, step=step, warmup=150,
                    use_graph_sup=False, rt_w=0.08, sp_w=0.06, asym_w=0.0, pos_dim=3,
                )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()

        if step % 400 == 0 or step == steps:
            model.eval()
            val_errs = []
            with torch.no_grad():
                for vd in domains:
                    vb = _sample_batch(val_data[vd], min(64, len(val_data[vd]['x'])), dev)
                    if model_kind in ('whatif_dir_pearl', 'whatif_dir_pearl_fast') and tag == 'new4':
                        vb = _align_uniform_timing(vb)
                    vo = model(vb, soft=0.0) if model_kind != 'official_egnn' else model(vb)
                    vv = (vb['role'].sum(dim=-1) > 0.5).float()
                    i_v, j_v = paired_actions(vb['a'])
                    dp = (vo['pose'][:, i_v, -1, :, :3] - vo['pose'][:, j_v, -1, :, :3]) - (vb['pose'][:, i_v, -1, :, :3] - vb['pose'][:, j_v, -1, :, :3])
                    vrmse = float(((dp.square().sum(dim=-1) * vv[:, None]).sum() / (vv.sum() * len(i_v)).clamp_min(1.0)).sqrt()) / scales[vd]
                    val_errs.append(vrmse)
            mv = float(np.mean(val_errs))
            if mv < best_val:
                best_val = mv
                best_sd = copy.deepcopy(model.state_dict())
                torch.save(dict(model=best_sd, model_kind=model_kind, tag=tag, domains=list(domains), best_val=best_val, step=step), ckpt_p)
            print(f'  [{tag}:{model_kind:16s}] step {step:4d}/{steps} ({time.monotonic()-t0:5.1f}s) | norm_val_dRMSE={mv:.4f} (best={best_val:.4f})', flush=True)

    torch.save(dict(model=best_sd, model_kind=model_kind, tag=tag, domains=list(domains), best_val=best_val), ckpt_p)
    print(f'Saved {ckpt_p} (best norm_val_dRMSE={best_val:.4f})', flush=True)
    return ckpt_p


# =============================================================================
# 4. Exact Counterfactual R^2, Delta-RMSE & Multi-Body Cross-Talk Evaluator
# =============================================================================
def _whatif_map_predict(model, d, map_steps=10, lr=0.08, reg_alpha=0.05, reg_u=0.05, orig_pro_d=None):
    """Test-time Pearl MAP abduction on live factual history `d['fact']` with frozen model weights."""
    if hasattr(model, 'abduct_map_joint'):
        lat_ov, _, is_rot = model.abduct_map_joint(d, steps=map_steps, lr=lr)
        with torch.no_grad():
            if orig_pro_d is not None:
                prev_exo = model.use_exo
                model.use_exo = False
                p_pro = model(orig_pro_d, soft=0.0)['pose']
                model.use_exo = True
                p_ret = model(d, soft=0.0, latent_override=lat_ov)['pose']
                model.use_exo = prev_exo
                return torch.where(is_rot[:, None, None, None, None], p_ret, p_pro)
            return model(d, soft=0.0, latent_override=lat_ov)['pose']
    g = extract_generic(d, model.attr_dim)
    with torch.no_grad():
        facts0 = model._abduct(g, d, soft=0.0)
    if map_steps <= 0 or not getattr(model, 'use_abduct', False):
        with torch.no_grad():
            return model(d, soft=0.0)['pose']

    b, n = g['x'].shape[:2]
    alpha_opt = facts0['alpha'].detach().clone().requires_grad_(True)
    u_opt = facts0['u'].detach().clone().requires_grad_(True)
    fa_act = g['fa'][:, None]
    fa_rst = g['x'].new_zeros((b, 1, n, model.state_dim))
    true_fact = g['fact'][:, 1:]
    vm = g['valid'][:, None, :, None]
    f_sc = ((true_fact - g['fact'][:, 0:1]).square() * vm).sum(dim=(1, 2, 3))
    f_sc = (f_sc / (vm.sum(dim=(1, 2, 3)) * model.state_dim).clamp_min(1.0)).sqrt().clamp_min(0.15)
    inv_s2 = (1.0 / f_sc.square())[:, None, None, None]
    opt = torch.optim.Adam([alpha_opt, u_opt], lr=lr)
    with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
        for _ in range(map_steps):
            opt.zero_grad()
            probs = alpha_opt.softmax(dim=-1)
            m_cur = probs @ model.abduction.mechanisms
            f_cur = dict(facts0, alpha=alpha_opt, probs=probs, m=m_cur, u=u_opt)
            f_out = model._rollout(
                g, d, f_cur, fa_act, fa_rst, ref_slot=0, keep=None, soft=0.0,
                x_start=g['fact'][:, 0], widths_override=d['widths'], nominal_override=d['widths'],
                is_factual_pass=True,
            )
            rec = ((f_out['pose'][:, 0] - true_fact).square() * inv_s2 * vm).sum() / (vm.sum() * model.state_dim).clamp_min(1.0)
            prior = 0.5 * reg_alpha * (alpha_opt - facts0['alpha'].detach()).square().mean() + 0.5 * reg_u * (u_opt - facts0['u'].detach()).square().mean()
            loss_m = rec + prior
            if torch.isfinite(loss_m):
                loss_m.backward()
                torch.nn.utils.clip_grad_norm_([alpha_opt, u_opt], 2.0)
                opt.step()
    with torch.no_grad():
        return model(d, soft=0.0, latent_override=(alpha_opt.detach(), u_opt.detach()))['pose']


@torch.no_grad()
def _predict_all_batches(model, d_cpu, dev, batch_size=64, is_egnn=False, map_steps=0, uniform_timing=False, retro_k_log=None):
    n = len(d_cpu['x'])
    preds = []
    for lo in range(0, n, batch_size):
        hi = min(n, lo + batch_size)
        sub_orig = {k: v[lo:hi].to(dev) for k, v in d_cpu.items()}
        sub = _make_retro_batch(sub_orig, k_log=retro_k_log) if retro_k_log is not None else sub_orig
        if uniform_timing:
            sub = _align_uniform_timing(sub)
        if map_steps > 0:
            p = _whatif_map_predict(model, sub, map_steps=map_steps, orig_pro_d=(sub_orig if retro_k_log is not None else None))
        elif is_egnn:
            p = model(sub)['pose']
        else:
            p = model(sub, soft=0.0)['pose']
        preds.append(p.cpu())
    return torch.cat(preds, dim=0)


def _compute_r2_metrics(pred_pose, d_cpu, cf_jepa_from_dense=False):
    """Compute exact Counterfactual R^2 metrics on OOD paired branches:
      - `cf_outcome_r2_pct`: Verbatim CF-JEPA R^2 (%) of counterfactual displacement `y_cf - x_0`
                             on active alternative branches `k_alt in {2, 3}` (using `k_log=1` as
                             observed factual rollout for CF-JEPA exact Eq. 2!).
      - `cf_effect_r2_pct` : Paired counterfactual action-effect contrast R^2 (%) on `y(a_alt) - y(a_0)`.
      - `delta_rmse`       : Endpoint paired counterfactual difference RMSE.
      - `crosstalk_rmse`   : Spurious displacement error on UNTOUCHED dynamic objects (true move < 0.01)!
    """
    true_end = d_cpu['pose'][:, :, -1, :, :3]       # (M, K, N, 3)
    pred_end = pred_pose[:, :, -1, :, :3].clone()   # (M, K, N, 3)
    x0 = d_cpu['x'][:, :, :3]                       # (M, N, 3)
    valid = (d_cpu['role'].sum(dim=-1) > 0.5)       # (M, N)
    # Focus R^2 on non-static (dynamic + actuator) objects!
    non_static = valid & (d_cpu['role'][..., 2] < 0.5)
    dyn_only = valid & (d_cpu['role'][..., 0] > 0.5)

    k_cnt = true_end.size(1)
    # Branch indices: k_log = 1 (observed factual active action), k_alt = [2, 3] (alternative counterfactuals!)
    k_log = 1 if k_cnt >= 3 else 0
    k_alts = [k for k in range(k_cnt) if k not in (0, k_log)] if k_cnt >= 4 else [k for k in range(k_cnt) if k != k_log]

    if cf_jepa_from_dense:
        # Verbatim CF-JEPA Eq. 2: y_hat_cf(a') = f_dense(x0, a') + [y_obs_true(a_log) - f_dense(x0, a_log)]
        res_fact = (true_end[:, k_log] - pred_end[:, k_log]) * valid[..., None]   # (M, N, 3)
        pred_end = pred_end + res_fact[:, None, :, :]

    # 1. Verbatim CF-JEPA Counterfactual Outcome R^2 on alternative branches k_alts
    mask_alt = non_static[:, None, :].expand(-1, len(k_alts), -1)                 # (M, K_alt, N)
    y_true_disp = (true_end[:, k_alts] - x0[:, None])[mask_alt]                   # (P, 3)
    y_pred_disp = (pred_end[:, k_alts] - x0[:, None])[mask_alt]                   # (P, 3)
    ss_res = (y_true_disp - y_pred_disp).square().sum().item()
    ss_tot = (y_true_disp - y_true_disp.mean(dim=0, keepdim=True)).square().sum().item()
    cf_outcome_r2 = 100.0 * (1.0 - ss_res / max(ss_tot, 1e-8))

    # 2. Paired Counterfactual Action-Effect R^2 (y(a_alt) - y(a_0) contrast!)
    t_eff = (true_end[:, k_alts] - true_end[:, 0:1])[mask_alt]
    p_eff = (pred_end[:, k_alts] - pred_end[:, 0:1])[mask_alt]
    ss_res_e = (t_eff - p_eff).square().sum().item()
    ss_tot_e = (t_eff - t_eff.mean(dim=0, keepdim=True)).square().sum().item()
    cf_effect_r2 = 100.0 * (1.0 - ss_res_e / max(ss_tot_e, 1e-8))

    # 3. Dynamic-Object Counterfactual Outcome R^2 (specifically moving/contacted objects, not just robot arm!)
    if dyn_only.any():
        md = dyn_only[:, None, :].expand(-1, len(k_alts), -1)
        yd_t = (true_end[:, k_alts] - x0[:, None])[md]
        yd_p = (pred_end[:, k_alts] - x0[:, None])[md]
        dyn_r2 = 100.0 * (1.0 - (yd_t - yd_p).square().sum().item() / max((yd_t - yd_t.mean(0, keepdim=True)).square().sum().item(), 1e-8))
    else:
        dyn_r2 = cf_outcome_r2

    # 4. Endpoint Paired Delta-RMSE across all pairs (i, j)
    ii, jj = paired_actions(d_cpu['a'])
    dp_t = true_end[:, ii] - true_end[:, jj]
    dp_p = pred_end[:, ii] - pred_end[:, jj]
    m_pair = non_static[:, None, :].expand(-1, len(ii), -1)
    delta_rmse = float((dp_t - dp_p)[m_pair].square().sum(dim=-1).mean().sqrt().item())

    # 5. Multi-Body Cross-Talk Error on UNTOUCHED dynamic objects (true move < 0.015)!
    true_move = (true_end[:, k_alts] - x0[:, None]).norm(dim=-1)                  # (M, K_alt, N)
    untouched = dyn_only[:, None, :] & (true_move < 0.015)
    if untouched.any():
        ct_err = float((pred_end[:, k_alts] - true_end[:, k_alts])[untouched].square().sum(dim=-1).mean().sqrt().item())
    else:
        ct_err = 0.0

    return dict(
        cf_outcome_r2_pct=round(cf_outcome_r2, 2),
        cf_effect_r2_pct=round(cf_effect_r2, 2),
        dyn_outcome_r2_pct=round(dyn_r2, 2),
        delta_rmse=round(delta_rmse, 4),
        crosstalk_rmse=round(ct_err, 4),
    )


def evaluate_r2_suite(tag='new4', device='cuda'):
    dev = torch.device(device)
    OUT_S48.mkdir(parents=True, exist_ok=True)

    if tag == 'new4':
        domains = NEW4_DOMAINS
        splits = load_stage48_splits(domains)
        eval_data = splits['transfer']
        model_specs = [
            ('dense_trans',       OUT_S48 / 'wm_new4_dense_trans.pt',            'dense_trans',           False, 0,  False, None),
            ('cf_jepa_trans',     OUT_S48 / 'wm_new4_dense_trans.pt',            'dense_trans',           False, 0,  True,  None),
            ('fork_jepa_trans',   OUT_S48 / 'wm_new4_fork_jepa_trans.pt',        'fork_jepa_trans',       False, 0,  False, None),
            ('dense_wm',          OUT_S48 / 'wm_new4_dense_wm.pt',               'dense_wm',              False, 0,  False, None),
            ('cf_jepa',           OUT_S48 / 'wm_new4_dense_wm.pt',               'dense_wm',              False, 0,  True,  None),
            ('fork_jepa',         OUT_S48 / 'wm_new4_fork_jepa.pt',              'fork_jepa',             False, 0,  False, None),
            ('official_egnn',     OUT_S48 / 'wm_new4_official_egnn.pt',          'official_egnn',         True,  0,  False, None),
            ('whatif_dir_unsup',  OUT_S48 / 'wm_new4_whatif_dir_unsup.pt',       'whatif_dir_unsup',      False, 0,  False, None),
            ('whatif_pearl_pro',  OUT_S48 / 'wm_new4_whatif_dir_pearl_dual.pt',  'whatif_dir_pearl_dual', False, 0,  False, None),
            ('whatif_pearl_ret',  OUT_S48 / 'wm_new4_whatif_dir_pearl_dual.pt',  'whatif_dir_pearl_dual', False, 0,  False, 1),
            ('whatif_pearl_rm8',  OUT_S48 / 'wm_new4_whatif_dir_pearl_dual.pt',  'whatif_dir_pearl_dual', False, 8,  False, 1),
            ('whatif_sim3_pro',   OUT_S48 / 'wm_new4_whatif_dir_sim3_dual.pt',   'whatif_dir_sim3_dual',  False, 0,  False, None),
            ('whatif_sim3_pm10',  OUT_S48 / 'wm_new4_whatif_dir_sim3_dual.pt',   'whatif_dir_sim3_dual',  False, 10, False, None),
            ('whatif_sim3_ret',   OUT_S48 / 'wm_new4_whatif_dir_sim3_dual.pt',   'whatif_dir_sim3_dual',  False, 0,  False, 1),
            ('whatif_sim3_rm10',  OUT_S48 / 'wm_new4_whatif_dir_sim3_dual.pt',   'whatif_dir_sim3_dual',  False, 10, False, 1),
            ('whatif_s3ft_pro',   OUT_S48 / 'wm_new4_whatif_dir_sim3_ft.pt',     'whatif_dir_sim3_ft',    False, 0,  False, None),
            ('whatif_s3ft_pm10',  OUT_S48 / 'wm_new4_whatif_dir_sim3_ft.pt',     'whatif_dir_sim3_ft',    False, 10, False, None),
            ('whatif_s3ft_ret',   OUT_S48 / 'wm_new4_whatif_dir_sim3_ft.pt',     'whatif_dir_sim3_ft',    False, 0,  False, 1),
            ('whatif_s3ft_rm10',  OUT_S48 / 'wm_new4_whatif_dir_sim3_ft.pt',     'whatif_dir_sim3_ft',    False, 10, False, 1),
        ]
    else:
        from whatif.suite9.data import ALL_DOMAINS_9, load_9, transfer_split_9
        domains = ALL_DOMAINS_9
        eval_data = {d: load_9(d, transfer_split_9(d), device='cpu') for d in domains}
        model_specs = [
            ('dense_trans',       OUT_S48 / 'wm_suite9_dense_trans.pt',     'dense_trans',       False, 0, False, None),
            ('cf_jepa_trans',     OUT_S48 / 'wm_suite9_dense_trans.pt',     'dense_trans',       False, 0, True,  None),
            ('fork_jepa_trans',   OUT_S48 / 'wm_suite9_fork_jepa_trans.pt', 'fork_jepa_trans',   False, 0, False, None),
            ('dense_wm',          'nop_dense9-calibrated',                  'nscm',              False, 0, False, None),
            ('cf_jepa',           'nop_dense9-calibrated',                  'nscm',              False, 0, True,  None),
            ('fork_jepa',         OUT_S48 / 'wm_suite9_fork_jepa.pt',       'fork_jepa',         False, 0, False, None),
            ('official_egnn',     OUT_S48 / 'wm_suite9_official_egnn.pt',   'official_egnn',     True,  0, False, None),
            ('whatif_dir_unsup',  'dnop_shared9_unsup-calibrated',          'nscm',              False, 0, False, None),
            ('whatif_dir_full',   'dnop_shared9_free-calibrated',           'nscm',              False, 0, False, None),
            ('whatif_dir_map5',   'dnop_shared9_free-calibrated',           'nscm',              False, 5, False, None),
        ]

    summary = {}
    pred_cache = {}
    for mname, ckpt, mkind, is_egnn, map_k, is_cfj, retro_k in model_specs:
        if mkind == 'nscm':
            from whatif.neural_scm.evaluate import restore_nscm
            model = restore_nscm(ckpt, dev)
        else:
            if not Path(ckpt).exists():
                print(f'[WARN] Missing {ckpt}, skipping {mname}.', flush=True)
                continue
            model = build_s48_model(mkind, dev)
            model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)['model'])
            model.eval()

        per_dom = {}
        for dom in domains:
            ckey = (str(ckpt), dom, map_k, retro_k)
            if ckey not in pred_cache:
                use_unif = (mkind in ('whatif_dir_pearl', 'whatif_dir_pearl_fast') and tag == 'new4')
                pred_cache[ckey] = _predict_all_batches(
                    model, eval_data[dom], dev, is_egnn=is_egnn, map_steps=map_k,
                    uniform_timing=use_unif, retro_k_log=retro_k,
                )
            per_dom[dom] = _compute_r2_metrics(pred_cache[ckey], eval_data[dom], cf_jepa_from_dense=is_cfj)

        agg = {
            k: round(float(np.mean([per_dom[d][k] for d in domains])), 2 if 'pct' in k else 4)
            for k in ('cf_outcome_r2_pct', 'cf_effect_r2_pct', 'dyn_outcome_r2_pct', 'delta_rmse', 'crosstalk_rmse')
        }
        summary[mname] = dict(mean=agg, per_domain=per_dom)
        print(
            f'[R2:{tag}] {mname:18s} | Out_R2={agg["cf_outcome_r2_pct"]:+6.2f}% | '
            f'Eff_R2={agg["cf_effect_r2_pct"]:+6.2f}% | Dyn_R2={agg["dyn_outcome_r2_pct"]:+6.2f}% | '
            f'dRMSE={agg["delta_rmse"]:.4f} | CrossTalk={agg["crosstalk_rmse"]:.4f}',
            flush=True,
        )

    out_p = OUT_S48 / f'r2_eval_{tag}.json'
    out_p.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Saved {out_p}', flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['train', 'eval'], required=True)
    p.add_argument('--tag', choices=['new4', 'suite9'], default='new4')
    p.add_argument('--model', choices=[
        'dense_wm', 'fork_jepa', 'dense_trans', 'fork_jepa_trans',
        'official_egnn', 'whatif_dir_unsup', 'whatif_dir_opt', 'whatif_dir_pearl',
        'whatif_dir_pearl_fast', 'whatif_dir_pearl_dual', 'whatif_dir_sim3_dual', 'whatif_dir_sim3_ft',
    ], default='whatif_dir_sim3_ft')
    p.add_argument('--steps', type=int, default=2400)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.mode == 'train':
        train_s48_world_model(args.model, steps=args.steps, device=args.device, tag=args.tag)
    else:
        evaluate_r2_suite(tag=args.tag, device=args.device)
