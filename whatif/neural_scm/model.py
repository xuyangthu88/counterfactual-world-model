"""Stage 38: PureNeuralWhatIf — 100% Pure-Neural Domain-Agnostic Causal Counterfactual World Model.

Zero hardcoded rigid-body physics (NO SAT, NO SE(3)/Rodrigues, NO Newton-Euler, NO Coulomb friction,
NO PBD solver, NO 2-waypoint PD controller) and zero benchmark-specific tricks (NO z_enc, NO XY-only
centering, NO static-mass role branches, NO d['same'] dataset flag).

Works identically for ANY object-centric continuous dynamical system with arbitrary dimensions
(state_dim, attr_dim, action_dim, goal_dim), e.g., 9D multi-simulator robotics benchmarks OR 4D
non-rigid-body NRI interacting spring-charged particle worlds.
"""
import torch
from torch import nn
from torch.nn import functional as F

from whatif.effects.data import clock, pair_ids
from whatif.effects.model import COMPONENTS, FACTORS
from whatif.mechanism.model import K, U, pairs, pool, tile


def symlog(x):
    """Universal domain-agnostic smooth logarithmic compression across all state dimensions."""
    return torch.sign(x) * torch.log1p(x.abs())


def sparse_gate(p, threshold=0.08, soft=0.0):
    """Exact zero below threshold, continuous confidence above, with smooth STE gradient."""
    active = (p >= threshold).to(p)
    ste = p * active + 0.5 * (p - p.detach()) * (1.0 - active)
    return soft * p + (1.0 - soft) * ste


def mlp(in_dim, out_dim, hidden, dropout=0.0, layers=2):
    mods = [nn.Linear(in_dim, hidden), nn.SiLU()]
    if dropout > 0:
        mods.append(nn.Dropout(dropout))
    for _ in range(layers - 1):
        mods.extend([nn.Linear(hidden, hidden), nn.SiLU()])
        if dropout > 0:
            mods.append(nn.Dropout(dropout))
    mods.append(nn.Linear(hidden, out_dim))
    return nn.Sequential(*mods)


def valid_pair_mask(valid):
    """(B, N) -> (B, N, N) off-diagonal mask over present objects."""
    n = valid.size(1)
    eye = torch.eye(n, device=valid.device, dtype=valid.dtype)[None]
    return valid[:, :, None] * valid[:, None, :] * (1.0 - eye)


def extract_generic(d, attr_dim):
    """Extract purely generic domain-agnostic tensors from any benchmark dictionary."""
    x = d['x']                                          # (B, N, d_x)
    fact = d['fact']                                    # (B, T_f+1, N, d_x)
    fa = d['fa']                                        # (B, N, d_a)
    a = d['a']                                          # (B, K, N, d_a)
    reset = d.get('reset')
    if reset is None:
        reset = x.new_zeros(a.shape[:3] + (x.size(-1),))
    if 'valid' in d:
        valid = d['valid'].to(x)
    else:
        valid = (d['role'].sum(dim=-1) > 0.5).to(x)
    if 'attr' in d:
        attr = d['attr'].to(x)
    elif attr_dim > 3 and 'parts' in d and 'part_mask' in d:
        attr = torch.cat([d['role'], d['parts'].flatten(-2), d['part_mask']], dim=-1)
    else:
        attr = d['role']
    goal = d.get('goal')
    if goal is None:
        goal = x.new_zeros((x.size(0), x.size(-1)))
    # Detect retrospective (same-start) vs prospective (continue-after-fact) purely from state equality!
    same_start = ((x - fact[:, 0]).abs().amax(dim=(-1, -2)) < 1e-4).to(x)
    cont_after = ((x - fact[:, -1]).abs().amax(dim=(-1, -2)) < 1e-4).to(x) * (1.0 - same_start)
    return dict(x=x, fact=fact, fa=fa, a=a, reset=reset, valid=valid, attr=attr, goal=goal,
                same_start=same_start, cont_after=cont_after)


def interpolate_linear_rates(fact, coarse_widths, target_widths):
    """Generic piecewise-linear state-rate interpolation in R^{d_x} over arbitrary timestamps."""
    b, t_f, n, dx = fact.shape
    dev = fact.device
    tau_f = F.pad(coarse_widths.cumsum(dim=1), (1, 0))           # (B, T_f)
    tau_n = F.pad(target_widths.cumsum(dim=1), (1, 0))           # (B, T_n + 1)
    idx_hi = torch.searchsorted(tau_f.contiguous(), tau_n.contiguous(), right=False).clamp(1, t_f - 1)
    idx_lo = idx_hi - 1
    row = torch.arange(b, device=dev)[:, None]
    t0, t1 = tau_f[row, idx_lo], tau_f[row, idx_hi]
    frac = ((tau_n - t0) / (t1 - t0).clamp_min(1e-5)).clamp(0.0, 1.0)[..., None, None]
    f_n = fact[row, idx_lo] + frac * (fact[row, idx_hi] - fact[row, idx_lo])
    dt = target_widths.clamp_min(1e-4)[..., None, None]
    return (f_n[:, 1:] - f_n[:, :-1]) / dt                       # (B, T_n, N, d_x)


class NeuralContextGNN(nn.Module):
    """Strictly t=0 pure-neural relational encoder over generic relative states & static attributes.

    Zero physics formulas; strictly masked by edge_mask (= pair_mask * omit) for 0.00e+00 leakage.
    """

    def __init__(self, state_dim, attr_dim, hidden=128, layers=3, dropout=0.06):
        super().__init__()
        self.node_in = mlp(attr_dim + state_dim + 1, hidden, hidden, dropout)
        edge_dim = 2 * hidden + 2 * state_dim + 1
        self.edges = nn.ModuleList([mlp(edge_dim, hidden, hidden, dropout) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])

    def forward(self, x, attr, valid, edge_mask):
        dx = x[..., None, :, :] - x[..., :, None, :]             # (BM, N, N, d_x)
        dist = dx.norm(dim=-1, keepdim=True)
        rel = torch.cat([dx, symlog(dx), dist], dim=-1)
        h = self.node_in(torch.cat([attr, symlog(x), valid[..., None]], dim=-1))
        deg = edge_mask.sum(dim=-2, keepdim=True).transpose(-1, -2).clamp_min(1.0)  # in-degree per j
        for layer, norm in zip(self.edges, self.norms):
            m_ij = layer(torch.cat([pairs(h), rel], dim=-1))
            agg = (m_ij * edge_mask[..., None]).sum(dim=-3) / deg
            h = norm(h + agg)
        return h


class NeuralPearlAbduction(nn.Module):
    """Pure-neural Pearl Step-1 Abduction: amortized temporal-graph encoder + closed-loop reviser.

    Jointly infers:
      - 16 learnable neural mechanism bases m_i = sum_k pi_{ik} b_k (with logits alpha_i)
      - Gaussian exogenous disturbance latent u_i ~ N(mu_i, sigma_i^2)
      - Explicitly revised factual causal graph G_fact
    Also exposes encode_mechanisms() for label-free Action-Invariant Round-Trip consistency.
    """

    def __init__(self, state_dim, attr_dim, action_dim, hidden=128, mech_dim=12, dropout=0.06):
        super().__init__()
        self.state_dim = state_dim
        self.mech_dim = mech_dim
        self.hidden = hidden

        # Per-step node input: symlog(x), x-x0, symlog(v), symlog(acc), fa, attr, clk(2), valid(1)
        step_in = 4 * state_dim + action_dim + attr_dim + 3
        self.step_node = mlp(step_in, hidden, hidden, dropout)
        self.prior_edge = mlp(2 * hidden + 2 * state_dim + 1, 1, hidden, dropout)
        self.step_dyn = mlp(2 * hidden + state_dim, state_dim, hidden, dropout)
        self.step_enc = mlp(hidden + 3 * state_dim, hidden, hidden, dropout)
        self.temporal = nn.GRU(hidden, hidden, batch_first=True)
        self.hist_norm = nn.LayerNorm(hidden)
        self.attend = nn.Linear(hidden, 1)

        self.latent_head = mlp(hidden + 1, K + 2 * U, hidden, dropout)
        self.mechanisms = nn.Parameter(torch.randn(K, mech_dim) * 0.25)
        self.graph_revise = mlp(2 * (hidden + mech_dim + U + state_dim) + 1, 1, hidden, dropout)
        self.latent_refine = mlp(hidden + 2, K + 2 * U, hidden, dropout)

        # Closed-loop residual reviser (reads generic neural prediction error eps = x_true - x_pred!)
        cl_in = hidden + 3 * state_dim + 1
        self.cl_step = mlp(cl_in, hidden, hidden, dropout)
        self.cl_gru = nn.GRU(hidden, hidden, batch_first=True)
        self.cl_norm = nn.LayerNorm(hidden)
        self.cl_att = nn.Linear(hidden, 1)
        self.cl_latent = mlp(hidden + mech_dim + U + attr_dim, K + 2 * U, hidden, dropout)
        self.cl_graph = mlp(2 * (hidden + mech_dim + U) + 1, 1, hidden, dropout)
        nn.init.normal_(self.cl_latent[-1].weight, std=1e-3)
        nn.init.zeros_(self.cl_latent[-1].bias)
        nn.init.normal_(self.cl_graph[-1].weight, std=1e-3)
        nn.init.zeros_(self.cl_graph[-1].bias)

    def _posterior(self, raw_params):
        alpha, mean, log_sd = raw_params.split([K, U, U], dim=-1)
        probs = alpha.softmax(dim=-1)
        m = probs @ self.mechanisms
        return alpha, probs, m, mean, log_sd.clamp(-4.0, 1.0)

    def _encode_sequence(self, seq, act, widths, attr, valid):
        """Run amortized temporal-graph encoder on any trajectory (seq, act)."""
        cur, nxt = seq[:, :-1], seq[:, 1:]                       # (B, T, N, d_x)
        b, t, n, dx = cur.shape
        dt = widths[:, :, None, None].clamp_min(1e-3)
        vel = (nxt - cur) / dt
        prev_vel = torch.cat([torch.zeros_like(vel[:, :1]), vel[:, :-1]], dim=1)
        acc = vel - prev_vel
        disp0 = cur - seq[:, 0:1]

        act_t = act[:, None].expand(-1, t, -1, -1)
        attr_t = attr[:, None].expand(-1, t, -1, -1)
        valid_t = valid[:, None, :, None].expand(-1, t, -1, 1)
        clk_t = clock(widths)[:, :, None].expand(-1, -1, n, -1)
        local = self.step_node(torch.cat([
            symlog(cur), symlog(disp0), symlog(vel), symlog(acc), act_t, attr_t, clk_t, valid_t,
        ], dim=-1))

        rel_x = cur[:, :, None, :, :] - cur[:, :, :, None, :]
        rel_f = torch.cat([rel_x, symlog(rel_x), rel_x.norm(dim=-1, keepdim=True)], dim=-1)
        prior_t = self.prior_edge(torch.cat([pairs(local), rel_f], dim=-1))[..., 0]
        pm = valid_pair_mask(valid)
        prob = prior_t.sigmoid() * pm[:, None]
        msg = torch.einsum('btij,btih->btjh', prob, local) / prob.sum(-2).clamp_min(1.0)[..., None]
        pred_delta = self.step_dyn(torch.cat([local, msg, symlog(vel)], dim=-1))
        innovation = nxt - cur - pred_delta

        enc = self.step_enc(torch.cat([local, symlog(vel), symlog(pred_delta), symlog(innovation)], dim=-1))
        self.temporal.flatten_parameters()
        _, h_last = self.temporal(enc.transpose(1, 2).reshape(b * n, t, self.hidden))
        history = self.hist_norm(h_last.squeeze(0).reshape(b, n, self.hidden))

        w_t = self.attend(enc).softmax(dim=1)
        innov_avg = (innovation * w_t).sum(dim=1)
        ws = w_t[..., 0]
        init_graph = (prior_t * 0.5 * (ws[..., None] + ws[:, :, None, :])).sum(dim=1)
        init_graph = 0.5 * (init_graph + init_graph.transpose(-1, -2))

        def deg_norm(logit):
            return (logit.sigmoid() * pm).sum(-1, keepdim=True) / pm.sum(-1, keepdim=True).clamp_min(1.0)

        raw0 = self.latent_head(torch.cat([history, deg_norm(init_graph)], dim=-1))
        alpha0, probs0, m0, mu0, lsd0 = self._posterior(raw0)

        rev_in = torch.cat([pairs(torch.cat([history, m0, mu0, symlog(innov_avg)], dim=-1)),
                            init_graph[..., None]], dim=-1)
        graph1 = init_graph + self.graph_revise(rev_in)[..., 0]
        graph1 = 0.5 * (graph1 + graph1.transpose(-1, -2))

        raw1 = raw0 + self.latent_refine(torch.cat([history, deg_norm(init_graph), deg_norm(graph1)], dim=-1))
        alpha1, probs1, m1, mu1, lsd1 = self._posterior(raw1)
        return dict(
            enc=enc, history=history, innovation=innovation, graph=graph1, raw=raw1,
            alpha=alpha1, probs=probs1, m=m1, mu=mu1, log_sd=lsd1,
        )

    def encode_mechanisms(self, seq, act, widths, attr, valid):
        """Lightweight mechanism readout for label-free Action-Invariant Round-Trip consistency."""
        out = self._encode_sequence(seq, act, widths, attr, valid)
        return out['alpha'], out['probs'], out['m']

    def revise_closed_loop(self, base, true_fact, pred_fact, widths, attr, valid):
        """Closed-loop refinement from the world model's own prior factual rollout residual."""
        b, t, n, dx = pred_fact.shape
        true_next = true_fact[:, 1:]
        true_prev = true_fact[:, :-1]
        pred_prev = torch.cat([true_fact[:, 0:1], pred_fact[:, :-1]], dim=1)
        dt = widths[:, :, None, None].clamp_min(1e-3)

        eps_x = (true_next - pred_fact).clamp(-10.0, 10.0)
        eps_v = (((true_next - true_prev) - (pred_fact - pred_prev)) / dt).clamp(-20.0, 20.0)
        d_true = true_next - true_prev
        dt_log = torch.log1p(widths[:, :, None, None] / 8.0).expand(b, t, n, 1)

        cl_feat = self.cl_step(torch.cat([
            base['enc'], symlog(eps_x), symlog(eps_v), symlog(d_true), dt_log,
        ], dim=-1))
        self.cl_gru.flatten_parameters()
        _, h_last = self.cl_gru(cl_feat.transpose(1, 2).reshape(b * n, t, self.hidden))
        h_gru = self.cl_norm(h_last.squeeze(0).reshape(b, n, self.hidden))
        h_att = (cl_feat * self.cl_att(cl_feat).softmax(dim=1)).sum(dim=1)
        h_cl = 0.5 * (h_gru + h_att)

        d_raw = self.cl_latent(torch.cat([h_cl, base['m'], base['mu'], attr], dim=-1))
        raw_star = base['raw'] + 1.5 * torch.tanh(d_raw)
        alpha, probs, m, mu, log_sd = self._posterior(raw_star)

        g_in = torch.cat([pairs(torch.cat([h_cl, m, mu], dim=-1)), base['graph'][..., None]], dim=-1)
        graph_star = base['graph'] + self.cl_graph(g_in)[..., 0]
        graph_star = 0.5 * (graph_star + graph_star.transpose(-1, -2))

        eps = torch.randn_like(mu) if self.training else torch.zeros_like(mu)
        u = mu + eps * log_sd.exp()
        kl = 0.5 * (mu.square() + (2.0 * log_sd).exp() - 1.0 - 2.0 * log_sd)
        vmask = valid > 0.5
        if vmask.any():
            mp = probs[vmask].mean(dim=0)
            mech_entropy = -(mp * mp.clamp_min(1e-9).log()).sum()
        else:
            mech_entropy = probs.new_tensor(0.0)
        return dict(
            alpha=alpha, probs=probs, m=m, u=u, mu=mu, log_sd=log_sd, graph=graph_star,
            innovation=base['innovation'], kl=kl, mech_entropy=mech_entropy,
        )

    def finalize_open_loop(self, base, valid):
        eps = torch.randn_like(base['mu']) if self.training else torch.zeros_like(base['mu'])
        u = base['mu'] + eps * base['log_sd'].exp()
        kl = 0.5 * (base['mu'].square() + (2.0 * base['log_sd']).exp() - 1.0 - 2.0 * base['log_sd'])
        vmask = valid > 0.5
        if vmask.any():
            mp = base['probs'][vmask].mean(dim=0)
            mech_entropy = -(mp * mp.clamp_min(1e-9).log()).sum()
        else:
            mech_entropy = base['probs'].new_tensor(0.0)
        return dict(
            alpha=base['alpha'], probs=base['probs'], m=base['m'], u=u,
            mu=base['mu'], log_sd=base['log_sd'], graph=base['graph'],
            innovation=base['innovation'], kl=kl, mech_entropy=mech_entropy,
        )


class PureNeuralWhatIf(nn.Module):
    """100% Pure-Neural General Causal Counterfactual World Model.

    Supports four clean scientific ablation modes under the EXACT SAME backbone:
      - causal_mode='full'     : Sparse action-generated causal graph + closed-loop Pearl abduction
                                 + coupled Neural DeltaGraph + latent exogenous anchoring.
      - causal_mode='marginal' : Sparse causal graph + Pearl abduction, WITHOUT coupled DeltaGraph
                                 or shared exogenous anchoring (proves joint coupling value).
      - causal_mode='no_abduct': Sparse causal graph + coupled DeltaGraph, WITHOUT Pearl abduction.
      - causal_mode='dense'    : Matched-capacity Dense Relational GNN (all edges always open,
                                 no abduction, no coupled DeltaGraph).
    """

    def __init__(self, state_dim=9, attr_dim=17, action_dim=7, goal_dim=9, pos_dim=3,
                 causal_mode='full', use_closed_loop=True, hops=3, width=48, feature=128,
                 edge_dim=128, layout_layers=3, dropout=0.07, gate_threshold=0.08):
        super().__init__()
        self.state_dim = state_dim
        self.attr_dim = attr_dim
        self.action_dim = action_dim
        self.goal_dim = goal_dim
        self.pos_dim = pos_dim
        self.causal_mode = causal_mode
        self.use_sparse_graph = (causal_mode != 'dense')
        self.use_abduct = (causal_mode in ('full', 'marginal'))
        self.use_delta_prop = (causal_mode in ('full', 'no_abduct'))
        self.use_exo = (causal_mode == 'full')
        self.use_closed_loop = bool(use_closed_loop and self.use_abduct)
        self.hops = int(hops)
        self.width = width
        self.feature = feature
        self.edge_dim = edge_dim
        self.mech_dim = 12
        self.gate_threshold = gate_threshold
        mu_dim = self.mech_dim + U

        self.abduction = NeuralPearlAbduction(state_dim, attr_dim, action_dim,
                                              hidden=feature, mech_dim=self.mech_dim, dropout=dropout)
        self.context_gnn = NeuralContextGNN(state_dim, attr_dim, hidden=feature,
                                            layers=layout_layers, dropout=dropout)

        # Generic node & object-factor initialization (zero state-dimension assumptions!)
        node_in = 2 * state_dim + attr_dim + mu_dim + feature
        self.node_enc = mlp(node_in, feature, feature, dropout)
        self.factor_init = nn.ModuleList([mlp(feature + state_dim, width, feature, dropout) for _ in range(FACTORS)])
        self.state_norm = nn.LayerNorm(width)

        # Pure-neural local action injection (zero waypoint / PD tracking assumptions!)
        self.action_enc = mlp(FACTORS * width + state_dim + action_dim + 2, FACTORS * width, feature, dropout)

        # Pure-neural local self-dynamics (no neighbor access -> strict causal isolation!)
        self.retention = mlp(FACTORS * width + mu_dim + 2, state_dim, feature // 2, dropout)
        nn.init.zeros_(self.retention[-1].weight)
        nn.init.constant_(self.retention[-1].bias, 0.5)
        self.self_dyn = mlp(FACTORS * width + 2 * state_dim + action_dim + 1 + mu_dim + 2,
                            state_dim, feature, dropout)
        nn.init.normal_(self.self_dyn[-1].weight, std=0.02)
        nn.init.zeros_(self.self_dyn[-1].bias)

        # Dynamic edge & nested object-factor causal graph generator
        q_in = 2 * FACTORS * width + 3 * state_dim + mu_dim + feature + attr_dim
        self.node_query = mlp(q_in, feature, feature, dropout)
        self.node_query_norm = nn.LayerNorm(feature)

        rel_in = 2 * feature + 4 * state_dim + 2 + 2 * attr_dim + 2 * mu_dim + 1 + 2
        self.rel_enc = mlp(rel_in, edge_dim, edge_dim, dropout)
        self.rel_norm = nn.LayerNorm(edge_dim)

        # Edge outputs: logit(1), conduct(1), strength(1), persist(1), opening(F*F), value(F*F)
        self.edge_gate_head = mlp(edge_dim, 4 + 2 * (FACTORS ** 2), edge_dim, dropout)
        # Fused edge-conditioned factor message + direct neural velocity impulse (ZERO direction bases!)
        self.edge_msg = mlp(edge_dim + FACTORS * width, FACTORS * width + state_dim, edge_dim, dropout)
        nn.init.normal_(self.edge_msg[-1].weight[-state_dim:], std=0.02)
        nn.init.zeros_(self.edge_msg[-1].bias[-state_dim:])

        # Coupled Neural DeltaGraph difference & topology-switch propagation (zero-init for smooth start)
        if self.use_delta_prop:
            d_in = edge_dim + FACTORS * width + 3 * state_dim
            self.delta_msg = mlp(d_in, FACTORS * width + state_dim, edge_dim, dropout)
            self.switch_msg = mlp(edge_dim + FACTORS * width, FACTORS * width + state_dim, edge_dim, dropout)
            for mod in (self.delta_msg, self.switch_msg):
                nn.init.zeros_(mod[-1].weight)
                nn.init.zeros_(mod[-1].bias)

        # Factor-wise recurrent update + zero-anchored neural response decoder
        self.recurrent = nn.GRUCell(width + mu_dim + 2, width)
        self.vel_resp = mlp(2 * FACTORS * width + mu_dim + 2, state_dim, feature, dropout)
        nn.init.normal_(self.vel_resp[-1].weight, std=0.02)
        nn.init.zeros_(self.vel_resp[-1].bias)

        # Generic neural divergence-gated exogenous noise preservation
        if self.use_exo:
            self.exo_gate = mlp(5 + mu_dim, state_dim, feature // 2, dropout)
            self.exo_log_decay = nn.Parameter(torch.tensor(0.5))
            nn.init.zeros_(self.exo_gate[-1].weight)
            nn.init.constant_(self.exo_gate[-1].bias, 1.5)

        # Reward & coupled 4-component counterfactual action-effect mixture distribution heads
        self.reward_head = mlp(FACTORS * width + state_dim + goal_dim, feature, feature, dropout)
        self.reward_mean = nn.Linear(feature, 1)
        self.regime = mlp(feature, COMPONENTS, feature, dropout)
        self.position_dist = mlp(width, self.pos_dim * 3 * COMPONENTS, feature, dropout)
        self.reward_dist = nn.Linear(feature, 3 * COMPONENTS)

    def _abduct(self, g, d, soft=0.0):
        b, n, _ = g['x'].shape
        if not self.use_abduct:
            z_m = g['x'].new_zeros((b, n, self.mech_dim))
            z_u = g['x'].new_zeros((b, n, U))
            z_a = g['x'].new_zeros((b, n, K))
            z_g = g['x'].new_zeros((b, n, n))
            return dict(alpha=z_a, probs=z_a.softmax(-1), m=z_m, u=z_u, mu=z_u, log_sd=z_u,
                        graph=z_g, innovation=g['x'].new_zeros((b, g['fact'].size(1) - 1, n, self.state_dim)),
                        kl=z_u, mech_entropy=g['x'].new_tensor(0.0))

        base = self.abduction._encode_sequence(g['fact'], g['fa'], d['widths'], g['attr'], g['valid'])
        if not self.use_closed_loop:
            return self.abduction.finalize_open_loop(base, g['valid'])

        # Detached single-branch prior rollout of observed factual episode (fact[:, 0], fa)
        facts0 = dict(m=base['m'], u=base['mu'], graph=base['graph'])
        fa_act = g['fa'][:, None]
        fa_rst = g['x'].new_zeros((b, 1, n, self.state_dim))
        with torch.no_grad():
            prior_out = self._rollout(
                g, d, facts0, fa_act, fa_rst, ref_slot=0, keep=None, soft=0.0,
                x_start=g['fact'][:, 0], widths_override=d['widths'], nominal_override=d['widths'],
                is_factual_pass=True,
            )
            pred_fact0 = prior_out['pose'][:, 0]
        return self.abduction.revise_closed_loop(base, g['fact'], pred_fact0, d['widths'], g['attr'], g['valid'])

    def _rollout(self, g, d, facts, action_all, reset_all, ref_slot, keep=None, soft=0.0,
                 x_start=None, widths_override=None, nominal_override=None, is_factual_pass=False):
        x_base = g['x'] if x_start is None else x_start
        b, n, dx = x_base.shape
        m_br = action_all.size(1)

        cmd = action_all.flatten(0, 1)                           # (BM, N, d_a)
        reset_flat = reset_all.flatten(0, 1)                     # (BM, N, d_x)
        x0 = tile(x_base, m_br)
        pose = x0 + reset_flat
        valid_tile = tile(g['valid'], m_br)
        attr_tile = tile(g['attr'], m_br)
        pm = tile(valid_pair_mask(g['valid']), m_br)
        omit = torch.ones_like(pm) if keep is None else keep.flatten(0, 1)
        edge_mask = pm * omit

        # Static t=0 relational context (recomputed per branch if reset or edge removal is active!)
        has_reset = bool((reset_flat.abs().max() > 1e-6).item()) if reset_flat.numel() else False
        if has_reset or (keep is not None):
            ctx = self.context_gnn(pose, attr_tile, valid_tile, edge_mask)
        else:
            ctx0 = self.context_gnn(x_base, g['attr'], g['valid'], valid_pair_mask(g['valid']))
            ctx = tile(ctx0, m_br)

        m_tile = tile(facts['m'], m_br)
        u_tile = tile(facts['u'], m_br)
        mu_node = torch.cat([m_tile, u_tile], dim=-1)
        mu_pair = pairs(mu_node)
        mu_factor = mu_node[:, :, None].expand(-1, -1, FACTORS, -1)
        prior_feat = torch.tanh(tile(facts['graph'], m_br) / 3.0)
        fact_disp = tile(g['fact'][:, -1] - g['fact'][:, 0], m_br)

        node_h = self.node_enc(torch.cat([
            symlog(pose), symlog(fact_disp), attr_tile, mu_node, ctx,
        ], dim=-1))
        state = torch.stack([f(torch.cat([node_h, symlog(pose)], dim=-1)) for f in self.factor_init], dim=-2)
        state = self.state_norm(state)
        message = torch.zeros_like(state)

        # Generic initial rate: observed terminal finite-difference rate ONLY when continuing after fact!
        if is_factual_pass:
            vel = torch.zeros_like(pose)
        else:
            dt_last = d['widths'][:, -1, None, None].clamp_min(1e-3)
            obs_v = ((g['fact'][:, -1] - g['fact'][:, -2]) / dt_last) * g['cont_after'][:, None, None]
            vel = tile(obs_v, m_br)

        widths = d['native_widths'] if widths_override is None else widths_override
        nominal = d['nominal_widths'] if nominal_override is None else nominal_override
        elapsed = widths.cumsum(1) / widths.sum(1, keepdim=True).clamp_min(1e-4)
        times = torch.stack([torch.log1p(nominal / 8.0), elapsed], dim=-1)

        do_exo = self.use_exo and (not is_factual_pass)
        if do_exo:
            v_fact_steps = interpolate_linear_rates(g['fact'], d['widths'], widths)
            same_tile = tile(g['same_start'], m_br)[:, None]
            reset_norm = reset_flat.norm(dim=-1)
            is_non_ref = torch.ones((b, m_br), device=x_base.device, dtype=x_base.dtype)
            is_non_ref[:, ref_slot] = 0.0
            is_non_ref = is_non_ref.flatten(0, 1)[:, None]
            has_omit_node = ((1.0 - omit) * pm).sum(dim=-2).clamp(0.0, 1.0)

        acted = (cmd.abs().sum(dim=-1) > 1e-6).to(cmd)           # (BM, N) domain-agnostic action mask!
        carry = torch.zeros_like(prior_feat)
        outputs = []

        for step_idx, (t_clk, dt_raw, parent_raw) in enumerate(zip(
                times.unbind(1), widths.unbind(1), nominal.unbind(1))):
            time = tile(t_clk, m_br)[:, None].expand(-1, n, -1)
            dt = tile(dt_raw, m_br)[:, None, None]
            parent = tile(parent_raw, m_br)[:, None, None]
            fraction = (dt / parent).clamp(0.0, 1.0)
            node_time = time[:, :, None].expand(-1, -1, FACTORS, -1)

            # 1. Pure-neural local action injection (zero hardcoded waypoint/PD formula!)
            disp0 = pose - x0
            act_in = torch.cat([state.flatten(-2), symlog(disp0), cmd, time], dim=-1)
            act_src = self.action_enc(act_in).unflatten(-1, (FACTORS, self.width))
            state = self.state_norm(state + acted[..., None, None] * act_src * fraction[..., None])

            # 2. Pure-neural local self-dynamics (strictly local -> zero cross-node leak!)
            ret = self.retention(torch.cat([state.flatten(-2), mu_node, time], dim=-1)).sigmoid()
            retain = ret.clamp(1e-4, 1.0 - 1e-4).pow(dt)
            self_acc = self.self_dyn(torch.cat([
                state.flatten(-2), symlog(disp0), symlog(vel), cmd, acted[..., None], mu_node, time,
            ], dim=-1))
            v_curr = (retain * vel + dt * self_acc).clamp(-50.0, 50.0)
            proposed = pose + dt * v_curr

            hop_logits, hop_conducts, hop_persists, hop_strengths = [], [], [], []
            alpha_hop = (fraction / self.hops)[..., None]
            last_dw_in = None
            attr_pair = pairs(attr_tile)
            time_pair = time[:, None].expand(-1, n, -1, -1)

            # 3. L-hop shared-weight pure-neural causal graph & coupled Neural DeltaGraph propagation
            for _ in range(self.hops):
                q_node = self.node_query_norm(self.node_query(torch.cat([
                    state.flatten(-2), message.flatten(-2), symlog(proposed),
                    symlog(proposed - x0), symlog(v_curr), mu_node, ctx, attr_tile,
                ], dim=-1)))

                rel_x = proposed[:, None, :, :] - proposed[:, :, None, :]
                rel_v = v_curr[:, None, :, :] - v_curr[:, :, None, :]
                r_ij = self.rel_norm(self.rel_enc(torch.cat([
                    pairs(q_node), rel_x, symlog(rel_x), rel_x.norm(dim=-1, keepdim=True),
                    rel_v, symlog(rel_v), rel_v.norm(dim=-1, keepdim=True),
                    attr_pair, mu_pair, prior_feat[..., None], time_pair,
                ], dim=-1)))

                p_l, c_l, s_l, per_l, op_l, va_l = self.edge_gate_head(r_ij).split(
                    [1, 1, 1, 1, FACTORS ** 2, FACTORS ** 2], dim=-1)
                logit_h = 0.5 * (p_l[..., 0] + p_l[..., 0].transpose(-1, -2))
                contact = logit_h.sigmoid()
                conduct_h = (c_l[..., 0] + 1.5).sigmoid()
                strength_h = F.softplus(s_l[..., 0])
                persist_h = per_l[..., 0].sigmoid()

                if self.use_sparse_graph:
                    gate = sparse_gate(contact, self.gate_threshold, soft)
                    edge_g = edge_mask * gate * conduct_h * (1.0 + strength_h.tanh())
                else:
                    edge_g = edge_mask * conduct_h * (1.0 + strength_h.tanh())
                factor_g = op_l.sigmoid() * va_l.tanh()
                weights = edge_g[..., None, None] * factor_g.unflatten(-1, (FACTORS, FACTORS))

                z_src = state.flatten(-2)[:, :, None].expand(-1, -1, n, -1)
                edge_in = torch.cat([r_ij, z_src], dim=-1)
                e_out = self.edge_msg(edge_in)
                val_ij = e_out[..., :-dx].unflatten(-1, (FACTORS, self.width))
                vel_ij = e_out[..., -dx:]

                base_msg = torch.einsum('bijfg,bijfh->bjgh', weights, val_ij)
                w_scalar = weights.mean(dim=(-1, -2))
                dv_edge = torch.einsum('bij,bijc->bjc', w_scalar, vel_ij)

                if (not is_factual_pass) and (self.use_delta_prop or do_exo):
                    w_b = weights.unflatten(0, (b, m_br))
                    w_ref = w_b[:, ref_slot:ref_slot + 1].expand_as(w_b).flatten(0, 1)
                    d_weights = (weights - w_ref) * omit[..., None, None]
                    last_dw_in = d_weights.abs().sum(dim=(-1, -2)).sum(dim=-2)

                if (not is_factual_pass) and self.use_delta_prop:
                    st_b = state.unflatten(0, (b, m_br))
                    st_ref = st_b[:, ref_slot:ref_slot + 1].expand_as(st_b).flatten(0, 1)
                    d_state = state - st_ref

                    po_b = proposed.unflatten(0, (b, m_br))
                    d_pose = (po_b - po_b[:, ref_slot:ref_slot + 1]).flatten(0, 1)

                    ve_b = v_curr.unflatten(0, (b, m_br))
                    d_vel = (ve_b - ve_b[:, ref_slot:ref_slot + 1]).flatten(0, 1)

                    # Exact zero sender gate when sender i hasn't changed relative to ref!
                    s_mag = d_pose.norm(dim=-1) + d_vel.norm(dim=-1) + 0.2 * d_state.flatten(-2).norm(dim=-1)
                    s_gate = (s_mag / (0.1 + s_mag))[:, :, None]  # (BM, N, 1)

                    d_st_src = d_state.flatten(-2)[:, :, None].expand(-1, -1, n, -1)
                    d_po_src = d_pose[:, :, None].expand(-1, -1, n, -1)
                    d_ve_src = d_vel[:, :, None].expand(-1, -1, n, -1)
                    d_rel_po = d_pose[:, None, :, :] - d_pose[:, :, None, :]
                    delta_in = torch.cat([r_ij, d_st_src, symlog(d_po_src), symlog(d_ve_src), symlog(d_rel_po)], dim=-1)

                    d_out = self.delta_msg(delta_in)
                    d_val_ij = d_out[..., :-dx].unflatten(-1, (FACTORS, self.width))
                    d_vel_ij = d_out[..., -dx:]

                    r_ref = r_ij.unflatten(0, (b, m_br))[:, ref_slot:ref_slot + 1].expand(b, m_br, n, n, -1).flatten(0, 1)
                    z_ref_src = st_ref.flatten(-2)[:, :, None].expand(-1, -1, n, -1)
                    sw_out = self.switch_msg(torch.cat([r_ref, z_ref_src], dim=-1))
                    sw_val_ij = sw_out[..., :-dx].unflatten(-1, (FACTORS, self.width))
                    sw_vel_ij = sw_out[..., -dx:]

                    w_trans = weights * s_gate[..., None, None]
                    delta_msg = (
                        torch.einsum('bijfg,bijfh->bjgh', w_trans, d_val_ij)
                        + torch.einsum('bijfg,bijfh->bjgh', d_weights, sw_val_ij)
                    )
                    dw_scalar = d_weights.mean(dim=(-1, -2))
                    delta_dv = (
                        torch.einsum('bij,bijc->bjc', w_scalar * s_gate, d_vel_ij)
                        + torch.einsum('bij,bijc->bjc', dw_scalar, sw_vel_ij)
                    )
                    message = base_msg + delta_msg
                    dv_edge = dv_edge + delta_dv
                else:
                    message = base_msg

                rec_in = torch.cat([message, mu_factor, node_time], dim=-1).flatten(0, 2)
                h_cand = self.recurrent(rec_in, state.flatten(0, 2)).unflatten(0, state.shape[:3])
                state = self.state_norm((1.0 - alpha_hop) * state + alpha_hop * h_cand)

                # Zero-baseline response subtraction guarantees exact 0.00e+00 velocity leak when msg == 0!
                sf = state.flatten(-2)
                mf = message.flatten(-2)
                dv_resp = (
                    self.vel_resp(torch.cat([sf, mf, mu_node, time], dim=-1))
                    - self.vel_resp(torch.cat([sf, torch.zeros_like(mf), mu_node, time], dim=-1))
                )
                v_curr = (v_curr + (dv_edge + dv_resp) / self.hops).clamp(-50.0, 50.0)
                proposed = pose + dt * v_curr

                hop_logits.append(logit_h)
                hop_conducts.append(conduct_h)
                hop_persists.append(persist_h)
                hop_strengths.append(strength_h)

            # 4. Generic pure-neural divergence-gated exogenous noise preservation (zero same flag / spline!)
            if do_exo:
                v_ref_t = v_curr.unflatten(0, (b, m_br))[:, ref_slot:ref_slot + 1].detach().expand(b, m_br, n, dx).flatten(0, 1)
                p_ref_t = proposed.unflatten(0, (b, m_br))[:, ref_slot:ref_slot + 1].detach().expand(b, m_br, n, dx).flatten(0, 1)
                vf_t = tile(v_fact_steps[:, step_idx], m_br)
                e_exo = (vf_t - v_ref_t).clamp(-15.0, 15.0)

                dp_div = (proposed - p_ref_t).norm(dim=-1)
                dv_div = (v_curr - v_ref_t).norm(dim=-1)
                dw_div = last_dw_in if last_dw_in is not None else torch.zeros_like(dp_div)
                div_feat = torch.stack([dp_div, dv_div, dw_div, reset_norm, has_omit_node], dim=-1)
                g_exo = self.exo_gate(torch.cat([div_feat, mu_node], dim=-1)).sigmoid()
                decay_r = F.softplus(self.exo_log_decay)
                div_mag = dp_div + 0.5 * dv_div + 0.5 * dw_div + 2.0 * reset_norm + 3.0 * has_omit_node
                env = torch.exp(-decay_r * div_mag)[..., None] * (same_tile * is_non_ref * (1.0 - has_omit_node))[..., None]
                v_curr = (v_curr + g_exo * env * e_exo).clamp(-50.0, 50.0)
                proposed = pose + dt * v_curr

            logit = torch.stack(hop_logits, dim=0).amax(dim=0)
            conduct = torch.stack(hop_conducts, dim=0).amax(dim=0)
            persist_p = torch.stack(hop_persists, dim=0).amax(dim=0)
            magnitude = torch.stack(hop_strengths, dim=0).amax(dim=0)

            pose = proposed
            vel = v_curr

            decay = persist_p.clamp(1e-4, 1.0 - 1e-4).pow(dt)
            present_edge = logit.sigmoid() * conduct * edge_mask
            carry = torch.maximum(carry * decay, present_edge)
            causal = torch.logit(carry.clamp(1e-4, 1.0 - 1e-4))

            # Generic pooled reward feature over all valid nodes (no role[...,0] assumption!)
            pool_w = valid_tile
            summary = pool(state.flatten(-2), pool_w)
            pool_x = pool(symlog(pose), pool_w)
            goal_t = tile(symlog(g['goal']), m_br)
            rew_feat = self.reward_head(torch.cat([summary, pool_x, goal_t], dim=-1))
            rew = self.reward_mean(rew_feat)[..., 0]
            outputs.append((pose, logit, causal, magnitude, rew, state, rew_feat))

        poses, logits, causals, strengths, rewards, states, rew_feats = [
            torch.stack(item, dim=1).unflatten(0, (b, m_br)) for item in zip(*outputs)
        ]
        return dict(pose=poses, edge=logits, causal=causals, strength=strengths,
                    reward=rewards, state=states, reward_feature=rew_feats)

    def forward(self, d, removed=None, soft=0.0, native=False, detach_dist=False,
                return_fact_rollout=False, return_round_trip=False, latent_override=None):
        g = extract_generic(d, self.attr_dim)
        facts = self._abduct(g, d, soft=soft)
        if latent_override is not None:
            alpha_ov, u_ov = latent_override
            probs_ov = alpha_ov.softmax(dim=-1)
            m_ov = probs_ov @ self.abduction.mechanisms
            facts = dict(facts, alpha=alpha_ov, probs=probs_ov, m=m_ov, u=u_ov)

        action, reset = g['a'], g['reset']
        b, k, n = action.shape[:3]
        ref_action = torch.zeros_like(action[:, :1])
        ref_reset = torch.zeros_like(reset[:, :1])

        if removed is not None:
            r = removed.size(-1)
            action_all = torch.cat([action, action[:, :, None].expand(-1, -1, r, -1, -1).flatten(1, 2), ref_action], dim=1)
            reset_all = torch.cat([reset, reset[:, :, None].expand(-1, -1, r, -1, -1).flatten(1, 2), ref_reset], dim=1)
            keep = torch.ones((b, k * (1 + r) + 1, n, n), device=action.device)
            ps, pd = pair_ids(n, action.device)
            src, dst = ps[removed].flatten(1), pd[removed].flatten(1)
            row = torch.arange(b, device=action.device)[:, None]
            branch = torch.arange(k, k * (1 + r), device=action.device)[None]
            keep[row, branch, src, dst] = 0.0
            keep[row, branch, dst, src] = 0.0
        else:
            action_all = torch.cat([action, ref_action], dim=1)
            reset_all = torch.cat([reset, ref_reset], dim=1)
            keep = None

        ref_slot = action_all.size(1) - 1
        out = self._rollout(g, d, facts, action_all, reset_all, ref_slot, keep=keep, soft=soft)
        base = {key: value[:, :k] for key, value in out.items()}
        ref_pose_full = out['pose'][:, ref_slot:ref_slot + 1]

        if removed is not None:
            edited = out['pose'][:, k:k * (1 + r)].unflatten(1, (k, r))
            base['edge_effect'] = base['pose'][:, :, None, ..., :self.pos_dim] - edited[..., :self.pos_dim]

        w_map = d['window'][:, None]
        widths = d['native_widths'][:, None]
        end_idx = d['end_idx'][0]
        weight = (w_map * widths[:, :, None]).clamp_min(0.0)
        weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-6)
        coarse = dict(
            pose=base['pose'][:, :, end_idx],
            ref_pose=ref_pose_full[:, :, end_idx],
            edge=base['edge'][:, :, None].masked_fill(~w_map[..., None, None], -1e4).amax(3),
            causal=base['causal'][:, :, end_idx],
            strength=base['strength'][:, :, None].masked_fill(~w_map[..., None, None], 0.0).amax(3),
            reward=(base['reward'][:, :, None] * weight).sum(-1),
            state=base['state'][:, :, end_idx],
            reward_feature=(base['reward_feature'][:, :, None] * weight[..., None]).sum(-2),
        )
        if 'edge_effect' in base:
            coarse['edge_effect'] = base['edge_effect'][:, :, :, end_idx]

        st_in = coarse['state'].detach() if detach_dist else coarse['state']
        rf_in = coarse['reward_feature'].detach() if detach_dist else coarse['reward_feature']
        p_d, p_s, p_l = self.position_dist(st_in[..., 0, :]).unflatten(-1, (self.pos_dim, 3, COMPONENTS)).unbind(-2)
        r_d, r_s, r_l = self.reward_dist(rf_in).unflatten(-1, (3, COMPONENTS)).unbind(-2)
        regime = self.regime(rf_in.mean((1, 2))).softmax(-1)
        p_d = p_d - (p_d * regime[:, None, None, None, None, :]).sum(dim=-1, keepdim=True)
        r_d = r_d - (r_d * regime[:, None, None, :]).sum(dim=-1, keepdim=True)
        coarse.update(
            graph=facts['graph'],
            alpha=facts['alpha'],
            probs=facts['probs'],
            m=facts['m'],
            u=facts['u'],
            innovation=facts['innovation'],
            kl=facts['kl'],
            mech_entropy=facts['mech_entropy'],
            w=regime,
            p_dist=(p_d, F.softplus(p_s) + 0.025, p_l),
            r_dist=(r_d, F.softplus(r_s) + 0.020, r_l),
        )

        # Differentiable factual rollout supervision on ALL domains (trains Pearl abduction end-to-end!)
        if return_fact_rollout and self.use_abduct:
            fa_act = g['fa'][:, None]
            fa_rst = g['x'].new_zeros((b, 1, n, self.state_dim))
            f_out = self._rollout(
                g, d, facts, fa_act, fa_rst, ref_slot=0, keep=None, soft=soft,
                x_start=g['fact'][:, 0], widths_override=d['widths'], nominal_override=d['widths'],
                is_factual_pass=True,
            )
            coarse['fact_pose'] = f_out['pose'][:, 0]
            coarse['fact_edge'] = f_out['edge'][:, 0]

        # Label-free Action-Invariant Round-Trip abduction consistency (main.tex!)
        if return_round_trip and self.use_abduct:
            br = int(torch.randint(k, (1,), device=action.device).item())
            cf_seq = torch.cat([(g['x'] + reset[:, br])[:, None], coarse['pose'][:, br].detach()], dim=1)
            rt_alpha, rt_probs, rt_m = self.abduction.encode_mechanisms(
                cf_seq, action[:, br], d['widths'], g['attr'], g['valid']
            )
            coarse['rt_alpha'] = rt_alpha
            coarse['rt_probs'] = rt_probs
            coarse['rt_m'] = rt_m

        if native:
            coarse['native'] = {key: base[key] for key in ('pose', 'edge', 'causal', 'strength', 'reward') if key in base}
            if 'edge_effect' in base:
                coarse['native']['edge_effect'] = base['edge_effect']
        return coarse

    def pearl_abduct(self, d, steps=5, lr=0.12, reg_alpha=0.25, reg_u=0.35):
        """Pure-neural Test-Time Pearl Step-1 MAP Abduction strictly over generic latents (alpha, u).

        100% frozen weights theta; NEVER accesses candidate actions d['a'] or targets d['pose']!
        Zero hardcoded physical parameters (no mass/damping/gain): optimizes ONLY the 16 mechanism-basis
        mixing logits alpha_i and exogenous latent u_i to minimize factual rollout error.
        """
        if steps <= 0 or not self.use_abduct:
            return self.forward(d)

        g = extract_generic(d, self.attr_dim)
        with torch.no_grad():
            facts0 = self._abduct(g, d, soft=0.0)
        alpha0 = facts0['alpha'].detach()
        u0 = facts0['u'].detach()
        alpha_opt = alpha0.clone().requires_grad_(True)
        u_opt = u0.clone().requires_grad_(True)

        b, n, _ = g['x'].shape
        fa_act = g['fa'][:, None]
        fa_rst = g['x'].new_zeros((b, 1, n, self.state_dim))
        true_fact = g['fact'][:, 1:]
        v_mask = g['valid'][:, None, :, None]
        # Scale normalization strictly from observed factual motion (zero domain/role semantics!)
        f_scale = ((true_fact - g['fact'][:, 0:1]).square() * v_mask).sum(dim=(1, 2, 3))
        f_scale = (f_scale / (v_mask.sum(dim=(1, 2, 3)) * self.state_dim).clamp_min(1.0)).sqrt().clamp_min(0.15)
        inv_s2 = (1.0 / f_scale.square())[:, None, None, None]

        prev_grads = [p.requires_grad for p in self.parameters()]
        for p in self.parameters():
            p.requires_grad_(False)
        try:
            opt = torch.optim.Adam([alpha_opt, u_opt], lr=lr)
            for _ in range(steps):
                opt.zero_grad()
                probs = alpha_opt.softmax(dim=-1)
                m_cur = probs @ self.abduction.mechanisms
                f_cur = dict(facts0, alpha=alpha_opt, probs=probs, m=m_cur, u=u_opt)
                f_out = self._rollout(
                    g, d, f_cur, fa_act, fa_rst, ref_slot=0, keep=None, soft=0.0,
                    x_start=g['fact'][:, 0], widths_override=d['widths'], nominal_override=d['widths'],
                    is_factual_pass=True,
                )
                rec = ((f_out['pose'][:, 0] - true_fact).square() * inv_s2 * v_mask).sum() / (
                    v_mask.sum() * self.state_dim
                ).clamp_min(1.0)
                prior = 0.5 * reg_alpha * (alpha_opt - alpha0).square().mean() + 0.5 * reg_u * (u_opt - u0).square().mean()
                (rec + prior).backward()
                torch.nn.utils.clip_grad_norm_([alpha_opt, u_opt], 2.0)
                opt.step()
        finally:
            for p, gr in zip(self.parameters(), prev_grads):
                p.requires_grad_(gr)

        with torch.no_grad():
            return self.forward(d, latent_override=(alpha_opt.detach(), u_opt.detach()))
