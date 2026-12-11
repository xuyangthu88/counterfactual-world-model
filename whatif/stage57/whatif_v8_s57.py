"""Stage 57 Pure `{PROPRIO + EE + OBJ + STATIC}` Causal Counterfactual World Model (`PureNeuralSCMWhatIfV8`, v8.1).

Upgrades v8.0 -> v8.1 uniformly across ALL 5 graph variants (`full`, `no_exo`, `no_graph`, `no_delta`, `no_switch`)
while preserving 100% backward loading of archived `v8.0` checkpoints via `arch_ver`:
  1. Pure Graph `{PROPRIO + EE + OBJ + STATIC}` — ZERO global `g_obs` shortcut; `STRUCT_MASK` hard-zeros
     `PROPRIO -> OBJ`, `OBJ -> PROPRIO`, `STATIC -> PROPRIO`, `* -> STATIC`, and self-loops.
  2. Strict Single-Factor Exogenous Residual Alignment (Codex 87 Item 9 fix):
     `neural_exo_*` modules are instantiated strictly AT THE VERY END of `__init__` (after ALL shared layers!),
     guaranteeing BIT-FOR-BIT IDENTICAL initial weights (`max_diff == 0.0`) on 100% of shared parameters between
     `whatif_v8_full` and `whatif_v8_no_exo` under the same seed!
  3. Swept-Segment Closest-Point-of-Approach (`CPA`) Generic Euclidean Geometry (`v8.1`):
     For each substep segment `r(tau) = r_0 + tau*(r_1 - r_0), tau in [0, 1]`, computes elementary closest-approach
     vector `r_cpa`, distance `d_cpa`, smooth multi-scale RBF basis on `d_cpa`, and target body-frame `R_i^T r_cpa`.
     Eliminates high-speed substep tunneling on CausalWorld / FetchSlide / PushT / OGBench using pure generic
     Euclidean segment geometry (ZERO rigid-body physics constants or benchmark rules!).
  4. User 89 + Codex 87 Item 8 Rebalanced 3D-Position-Focused Counterfactual Loss (`v8.1`):
     - Keeps full 18D node state + 24D PROPRIO internal representation intact.
     - Rebalances per-channel loss (`pos: 3.0, rot6: 0.75, lin_vel: 0.75, ang_vel: 0.35, aux: 0.25`) + dedicated
       passive 3D counterfactual effect (`l_pos_eff_dyn`) and 3D direct displacement (`l_pos_disp_dyn`).
     - Normalizes counterfactual effect differences by a dedicated strictly train-only pairwise scale `scale_eff_dyn`
       (never diluted by large absolute inertial drift!).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage57.official_envs_s57 import (
    ACT_DIM_NODE_S57,
    BLOCK_STEPS_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    ROLE_DIM_S57,
    STATE_DIM_S57,
    build_structural_graph_mask,
)

N_DOMAINS_S57 = len(OFFICIAL_DOMAINS_S54)


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def rot6_to_mat(r6):
    """Build exact 3x3 orthonormal rotation matrix `[r1, r2, r3]` from 6D rotation `(..., 6)`."""
    r1 = r6[..., 0:3]
    r2 = r6[..., 3:6]
    r3 = torch.cross(r1, r2, dim=-1)
    return torch.stack([r1, r2, r3], dim=-1)


def world_to_local(r6_target, vec_ij):
    """Project world-frame edge vector `vec_ij (BK, N_tgt, N_src, 3)` into target node `i`'s SE(3) body frame `R_i^T vec`."""
    R_i = rot6_to_mat(r6_target)
    return torch.einsum('bikc,bijk->bijc', R_i, vec_ij)


def ortho_rot6(r6):
    """Differentiable Gram-Schmidt orthonormalization of 6D rotation `(..., 6)`."""
    a1 = r6[..., 0:3]
    a2 = r6[..., 3:6]
    b1 = a1 / a1.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    proj = (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2_raw = a2 - proj
    b2_n = b2_raw.norm(dim=-1, keepdim=True)
    fb = torch.stack([-b1[..., 1], b1[..., 0], torch.zeros_like(b1[..., 2])], dim=-1)
    fb_n = fb.norm(dim=-1, keepdim=True)
    fb2 = torch.stack([torch.zeros_like(b1[..., 0]), -b1[..., 2], b1[..., 1]], dim=-1)
    fb = torch.where(fb_n > 1e-4, fb / fb_n.clamp_min(1e-6), fb2 / fb2.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    b2 = torch.where(b2_n > 1e-4, b2_raw / b2_n.clamp_min(1e-6), fb)
    return torch.cat([b1, b2], dim=-1)


def sparse_edge_gate(logits, thresh=0.02, soft=1.0):
    p = torch.sigmoid(logits)
    p_sp = F.relu(p - thresh) / (1.0 - thresh)
    return float(soft) * p + (1.0 - float(soft)) * p_sp


def extract_attr_s57(batch):
    """Build node static attributes `(B, N=7, 16)` = `[role(4), part0(6), part1(6)]` and `valid (B, N)`."""
    role = batch['role']
    parts = batch['parts']
    pmask = batch['part_mask']
    p0 = parts[:, :, 0] * pmask[:, :, 0:1]
    p1 = parts[:, :, 1] * pmask[:, :, 1:2]
    attr = torch.cat([role, p0, p1], dim=-1)
    valid = (role.sum(dim=-1) > 0.5).to(role.dtype)
    return attr, valid


def _robust_sq_vec(err, beta=2.5):
    ae = err.abs()
    return torch.where(ae <= beta, 0.5 * err * err, beta * (ae - 0.5 * beta))


class _MLP(nn.Module):
    def __init__(self, in_d, hid_d, out_d, depth=2, layernorm=True):
        super().__init__()
        layers = []
        d = in_d
        for _ in range(depth - 1):
            layers.append(nn.Linear(d, hid_d))
            if layernorm:
                layers.append(nn.LayerNorm(hid_d))
            layers.append(nn.SiLU())
            d = hid_d
        layers.append(nn.Linear(d, out_d))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class PureNeuralSCMWhatIfV8(nn.Module):
    """Pure `{PROPRIO + EE + OBJ + STATIC}` Causal Counterfactual World Model (ZERO Global Shortcut!)."""

    def __init__(
        self,
        n_domains=N_DOMAINS_S57,
        width=128,
        edge_dim=256,
        z_phys_dim=16,
        dom_dim=24,
        n_substeps=BLOCK_STEPS_S57,
        n_hops=2,
        exo_mode='neural',
        use_graph=True,
        use_delta_msg=True,
        use_switch_msg=True,
        use_recurrent_mem=True,
        use_inv_act=True,
        arch_ver='v8.1',
    ):
        super().__init__()
        assert exo_mode in ('none', 'neural'), f'Invalid exo_mode={exo_mode}'
        assert arch_ver in ('v8.0', 'v8.1'), f'Invalid arch_ver={arch_ver}'
        self.n_domains = int(n_domains)
        self.width = int(width)
        self.edge_dim = int(edge_dim)
        self.z_phys_dim = int(z_phys_dim)
        self.dom_dim = int(dom_dim)
        self.n_substeps = int(n_substeps)
        self.n_hops = int(n_hops)
        self.exo_mode = str(exo_mode)
        self.use_graph = bool(use_graph)
        self.use_delta_msg = bool(use_delta_msg and use_graph)
        self.use_switch_msg = bool(use_switch_msg and use_graph)
        self.use_recurrent_mem = bool(use_recurrent_mem)
        self.use_inv_act = bool(use_inv_act)
        self.arch_ver = str(arch_ver)
        self._is_v81 = (self.arch_ver == 'v8.1')

        # Train-only normalization buffers (strictly fit on train split; zero val/test leakage!)
        self.register_buffer('pro_mean', torch.zeros(n_domains, PROPRIO_DIM_S57))
        self.register_buffer('pro_std', torch.ones(n_domains, PROPRIO_DIM_S57))
        self.register_buffer('scale_ctrl', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('scale_dyn', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('ch_mask_ctrl', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('ch_mask_dyn', torch.ones(n_domains, STATE_DIM_S57))
        if self._is_v81:
            # Dedicated pairwise counterfactual effect scales (Codex 87 Item 8: never diluted by inertial drift!)
            self.register_buffer('scale_eff_ctrl', torch.ones(n_domains, STATE_DIM_S57))
            self.register_buffer('scale_eff_dyn', torch.ones(n_domains, STATE_DIM_S57))

        self.dom_emb = nn.Embedding(n_domains, dom_dim)
        attr_dim = ROLE_DIM_S57 + 12  # 16

        # 1. Node & Proprioception Encoders (STRICTLY local per node — ZERO cross-node global pooling!)
        self.node_enc = _MLP(STATE_DIM_S57 + attr_dim + dom_dim, width * 2, width, depth=2)
        self.proprio_enc = _MLP(PROPRIO_DIM_S57 + dom_dim, width * 2, width, depth=2)

        # 2. Factual History Abductor (Reads ONLY factual `(t-1 -> t)` transitions on each node!)
        abd_node_in = STATE_DIM_S57 * 3 + ACT_DIM_NODE_S57 + attr_dim + dom_dim + width
        self.abd_node_enc = _MLP(abd_node_in, width * 2, width, depth=2)
        if self.use_recurrent_mem:
            self.mem_gru = nn.GRUCell(width, width)
        self.z_phys_head = _MLP(width, width, z_phys_dim, depth=2, layernorm=False)

        if self.use_graph:
            pg_in = width * 2 + 17
            self.prior_graph_head = _MLP(pg_in, edge_dim, 1, depth=2)
            nn.init.constant_(self.prior_graph_head.net[-1].bias, 0.2)

        # Legacy v8.0 placement of neural_exo_* (preserved strictly for loading archived v8.0 checkpoints)
        if (not self._is_v81) and self.exo_mode == 'neural':
            self._init_neural_exo_modules(width, z_phys_dim, dom_dim)

        # 3. Phase A: Action-First Node Self-Dynamics (strictly per-node, ZERO cross-node mixing!)
        self_in = STATE_DIM_S57 + ACT_DIM_NODE_S57 + attr_dim + width + z_phys_dim + dom_dim
        self.self_dyn_hid = _MLP(self_in, width * 2, width, depth=3 if self._is_v81 else 2)
        self.self_dyn_delta = nn.Linear(width, STATE_DIM_S57)
        nn.init.normal_(self.self_dyn_delta.weight, std=1e-2)
        nn.init.zeros_(self.self_dyn_delta.bias)

        # Dedicated Slot-6 PROPRIO self-dynamics (runs strictly on Slot 6; NEVER reads or writes OBJ!)
        pro_self_in = PROPRIO_DIM_S57 + ACT_DIM_NODE_S57 + width + z_phys_dim + dom_dim
        self.proprio_self_hid = _MLP(pro_self_in, width * 2, width, depth=2)
        self.proprio_self_delta = nn.Linear(width, PROPRIO_DIM_S57)
        nn.init.normal_(self.proprio_self_delta.weight, std=1e-2)
        nn.init.zeros_(self.proprio_self_delta.bias)

        # 4. Phase B & C: Strictly Masked Pure-Graph Contact & Coupling Message Passing (`STRUCT_MASK`)
        if self.use_graph:
            if self._is_v81:
                # Swept-segment Closest Point of Approach (`CPA`) + smooth RBF + target body-frame geometry:
                #   rel_p(3), u_p(3), rel_p_loc(3), r_cpa(3), r_cpa_loc(3), prox_end(6), prox_cpa(6),
                #   rel_v(3), rel_v_loc(3), v_src(3), dist_v(1), closing(1), symlog(rel_x)(18),
                #   a_src(10), h_i(W), h_j(W), z_i(Z), z_j(Z), role_i(4), role_j(4), prior_g(1), dom(D)
                edge_in = 3 + 3 + 3 + 3 + 3 + 6 + 6 + 3 + 3 + 3 + 1 + 1 + STATE_DIM_S57 + ACT_DIM_NODE_S57 + width * 2 + z_phys_dim * 2 + ROLE_DIM_S57 * 2 + 1 + dom_dim
                imp_extra = 25  # rel_p(3), u_p(3), rel_p_loc(3), r_cpa(3), r_cpa_loc(3), rel_v(3), rel_v_loc(3), v_src(3), closing(1)
                e_depth = 3
            else:
                edge_in = 3 + 3 + 3 + 6 + 3 + 3 + 3 + 1 + 1 + STATE_DIM_S57 + ACT_DIM_NODE_S57 + width * 2 + z_phys_dim * 2 + ROLE_DIM_S57 * 2 + 1 + dom_dim
                imp_extra = 19
                e_depth = 2
            self.edge_enc = _MLP(edge_in, edge_dim, edge_dim, depth=e_depth)
            self.edge_gate = nn.Linear(edge_dim, 1)
            nn.init.constant_(self.edge_gate.bias, 0.0)

            self.base_msg = _MLP(edge_dim, edge_dim, width, depth=2)
            if self.use_delta_msg:
                self.delta_msg = _MLP(edge_dim + 6, edge_dim, width, depth=2)
            if self.use_switch_msg:
                self.switch_msg = _MLP(edge_dim + 2, edge_dim, width, depth=2)

            self.edge_impulse_head = _MLP(width + imp_extra, edge_dim, STATE_DIM_S57, depth=e_depth, layernorm=self._is_v81)
            nn.init.normal_(self.edge_impulse_head.net[-1].weight, std=1e-2)
            nn.init.zeros_(self.edge_impulse_head.net[-1].bias)

            self.pro_msg_head = _MLP(width + PROPRIO_DIM_S57, width * 2, PROPRIO_DIM_S57, depth=2, layernorm=False)
            nn.init.normal_(self.pro_msg_head.net[-1].weight, std=1e-2)
            nn.init.zeros_(self.pro_msg_head.net[-1].bias)

            self.node_upd = _MLP(width * 2 + STATE_DIM_S57, width * 2, width, depth=2)
            if self._is_v81:
                self.h_norm = nn.LayerNorm(width)

        # 5. Optional Inverse-Dynamics Auxiliary Head on actuated nodes (`EE` & `PROPRIO` ONLY!)
        if self.use_inv_act:
            self.inv_act_head = _MLP(STATE_DIM_S57 * 2 + width + dom_dim, width * 2, ACT_DIM_NODE_S57 - 1, depth=2, layernorm=False)

        # 6. STRICT Single-Factor Exogenous Residual Modules instantiated LAST (`v8.1`!)
        #    Guarantees 100% BIT-FOR-BIT IDENTICAL initialization of ALL shared layers between `full` and `no_exo`!
        if self._is_v81 and self.exo_mode == 'neural':
            self._init_neural_exo_modules(width, z_phys_dim, dom_dim)

    def _init_neural_exo_modules(self, width, z_phys_dim, dom_dim):
        exo_in = STATE_DIM_S57 * 2 + width + z_phys_dim + dom_dim
        self.neural_exo_enc = _MLP(exo_in, width, z_phys_dim, depth=2)
        self.neural_exo_pro_enc = _MLP(PROPRIO_DIM_S57 * 2 + width + dom_dim, width, z_phys_dim, depth=2)
        self.neural_exo_head = nn.Linear(z_phys_dim + width, 12)
        self.neural_exo_pro_head = nn.Linear(z_phys_dim + width, PROPRIO_DIM_S57)
        nn.init.normal_(self.neural_exo_head.weight, std=1e-3)
        nn.init.zeros_(self.neural_exo_head.bias)
        nn.init.normal_(self.neural_exo_pro_head.weight, std=1e-3)
        nn.init.zeros_(self.neural_exo_pro_head.bias)

    def set_norm_stats(self, pro_mean, pro_std, scale_ctrl, scale_dyn, ch_mask_ctrl=None, ch_mask_dyn=None,
                       scale_eff_ctrl=None, scale_eff_dyn=None):
        dev = self.pro_mean.device
        dt = self.pro_mean.dtype
        self.pro_mean.copy_(pro_mean.to(dev, dt))
        self.pro_std.copy_(pro_std.to(dev, dt).clamp_min(1e-2))
        self.scale_ctrl.copy_(scale_ctrl.to(dev, dt).clamp_min(1e-2))
        self.scale_dyn.copy_(scale_dyn.to(dev, dt).clamp_min(1e-2))
        if ch_mask_ctrl is not None:
            self.ch_mask_ctrl.copy_(ch_mask_ctrl.to(dev, dt))
        if ch_mask_dyn is not None:
            self.ch_mask_dyn.copy_(ch_mask_dyn.to(dev, dt))
        if self._is_v81:
            sc_ec = scale_ctrl if scale_eff_ctrl is None else scale_eff_ctrl
            sc_ed = scale_dyn if scale_eff_dyn is None else scale_eff_dyn
            self.scale_eff_ctrl.copy_(sc_ec.to(dev, dt).clamp_min(1e-2))
            self.scale_eff_dyn.copy_(sc_ed.to(dev, dt).clamp_min(1e-2))

    def norm_pro(self, pro, dom_id):
        mu = self.pro_mean[dom_id]
        sd = self.pro_std[dom_id]
        while mu.ndim < pro.ndim:
            mu = mu.unsqueeze(-2)
            sd = sd.unsqueeze(-2)
        return ((pro - mu) / sd).clamp(-15.0, 15.0)

    def denorm_pro(self, pro_n, dom_id):
        mu = self.pro_mean[dom_id]
        sd = self.pro_std[dom_id]
        while mu.ndim < pro_n.ndim:
            mu = mu.unsqueeze(-2)
            sd = sd.unsqueeze(-2)
        return pro_n * sd + mu

    def _encode_nodes_local(self, x, pro_n, attr, valid, dom_emb_bn):
        is_pro = attr[..., 3:4]
        h = self.node_enc(torch.cat([symlog(x), attr, dom_emb_bn], dim=-1))
        h_pro = self.proprio_enc(torch.cat([pro_n, dom_emb_bn[..., 0, :]], dim=-1))
        h = h + is_pro * h_pro.unsqueeze(-2)
        return h * valid.unsqueeze(-1)

    def _abduct_one_transition(self, x_prev, x_curr, pro_prev, pro_curr, a_prev_blk, attr, valid, dom_id, prev_mem=None, has_prev=None):
        b, n, _ = x_curr.shape
        de = self.dom_emb(dom_id)
        de_bn = de[:, None, :].expand(b, n, -1)
        pro_prev_n = self.norm_pro(pro_prev, dom_id)
        pro_curr_n = self.norm_pro(pro_curr, dom_id)

        h_curr = self._encode_nodes_local(x_curr, pro_curr_n, attr, valid, de_bn)
        hp = torch.ones((b,), device=x_curr.device, dtype=x_curr.dtype) if has_prev is None else has_prev.to(x_curr.dtype)
        hp_bn = hp[:, None, None]

        dx = (x_curr - x_prev) * hp_bn
        a_mean = a_prev_blk.mean(dim=1) * hp_bn
        abd_in = torch.cat([
            symlog(x_prev) * hp_bn + symlog(x_curr) * (1.0 - hp_bn),
            symlog(x_curr), symlog(dx), a_mean, attr, de_bn, h_curr,
        ], dim=-1)
        h_obs = self.abd_node_enc(abd_in) * valid.unsqueeze(-1)

        if self.use_recurrent_mem:
            m0 = torch.zeros_like(h_obs) if prev_mem is None else (prev_mem * hp_bn)
            mem_next = self.mem_gru(h_obs.reshape(b * n, self.width), m0.reshape(b * n, self.width)).reshape(b, n, self.width)
            mem_next = mem_next * valid.unsqueeze(-1)
        else:
            mem_next = h_obs

        z_phys = self.z_phys_head(mem_next) * valid.unsqueeze(-1)

        role = attr[..., :ROLE_DIM_S57]
        struct_mask = build_structural_graph_mask(role)
        if self.use_graph:
            hi = mem_next[:, :, None, :].expand(b, n, n, self.width)
            hj = mem_next[:, None, :, :].expand(b, n, n, self.width)
            rel_p_prev = x_prev[:, None, :, :3] - x_prev[:, :, None, :3]
            rel_p_curr = x_curr[:, None, :, :3] - x_curr[:, :, None, :3]
            dist_prev = rel_p_prev.norm(dim=-1, keepdim=True)
            dist_curr = rel_p_curr.norm(dim=-1, keepdim=True)
            d_dist = (dist_curr - dist_prev) * hp[:, None, None, None]
            rel_v_curr = x_curr[:, None, :, 9:12] - x_curr[:, :, None, 9:12]
            closing = (rel_p_curr * rel_v_curr).sum(dim=-1, keepdim=True) / (dist_curr + 0.05)
            ri = role[:, :, None, :].expand(b, n, n, ROLE_DIM_S57)
            rj = role[:, None, :, :].expand(b, n, n, ROLE_DIM_S57)
            pg_in = torch.cat([hi, hj, rel_p_prev, rel_p_curr, dist_curr, d_dist, closing, ri, rj], dim=-1)
            pg_logit = 8.0 * torch.tanh(self.prior_graph_head(pg_in).squeeze(-1) / 8.0)
            prior_g = torch.sigmoid(pg_logit) * struct_mask
        else:
            prior_g = x_curr.new_zeros((b, n, n))

        if self.exo_mode == 'neural':
            exo_node_in = torch.cat([symlog(x_curr), symlog(dx), mem_next, z_phys, de_bn], dim=-1)
            u_exo_node = self.neural_exo_enc(exo_node_in) * valid.unsqueeze(-1) * hp_bn
            dpro = (pro_curr_n - pro_prev_n) * hp[:, None]
            u_exo_pro = self.neural_exo_pro_enc(torch.cat([pro_curr_n, dpro, mem_next[:, 6], de], dim=-1)) * hp[:, None]
        else:
            u_exo_node = None
            u_exo_pro = None

        return dict(
            z_phys=z_phys, mem_next=mem_next, prior_g=prior_g, struct_mask=struct_mask,
            u_exo_node=u_exo_node, u_exo_pro=u_exo_pro,
        )

    def abduct_cached(self, x_hist, pro_hist, a_hist_node, attr, valid, dom_id, prev_mem=None, hist_valid=None):
        b = x_hist.size(0)
        if hist_valid is None:
            hv0 = torch.ones((b,), device=x_hist.device, dtype=x_hist.dtype)
            hv1 = torch.ones((b,), device=x_hist.device, dtype=x_hist.dtype)
        else:
            hv0 = hist_valid[:, 0]
            hv1 = hist_valid[:, 1]

        if prev_mem is None and self.use_recurrent_mem and bool((hv0 > 0.5).any().item()):
            c0 = self._abduct_one_transition(
                x_hist[:, 0], x_hist[:, 1], pro_hist[:, 0], pro_hist[:, 1],
                a_hist_node[:, 0], attr, valid, dom_id, prev_mem=None, has_prev=hv0,
            )
            m_mid = c0['mem_next'] * hv0[:, None, None]
        else:
            m_mid = prev_mem

        return self._abduct_one_transition(
            x_hist[:, 1], x_hist[:, 2], pro_hist[:, 1], pro_hist[:, 2],
            a_hist_node[:, 1], attr, valid, dom_id, prev_mem=m_mid, has_prev=hv1,
        )

    @staticmethod
    def _rbf_prox(dist_sq, dist_p):
        return torch.cat([
            torch.log1p(dist_p),
            torch.exp(-dist_sq / (2.0 * 0.20 * 0.20)),
            torch.exp(-dist_sq / (2.0 * 0.50 * 0.50)),
            torch.exp(-dist_sq / (2.0 * 1.25 * 1.25)),
            torch.exp(-dist_sq / (2.0 * 3.00 * 3.00)),
            torch.exp(-dist_sq / (2.0 * 6.00 * 6.00)),
        ], dim=-1)

    def _step_one_block(self, x_in, pro_n_in, h_in, a_blk_node, attr, valid, dom_emb_bn, sc_node_bn, cache_bk,
                        gate_soft=1.0, gate_warmup=False, exo_weight=1.0, prev_ep_in=None, prev_rel_p=None, prev_rel_v=None):
        bk, n, _ = x_in.shape
        role = attr[..., :ROLE_DIM_S57]
        is_obj = role[..., 0:1]
        is_ee = role[..., 1:2]
        is_pro = role[..., 3:4]
        movable = (is_obj + is_ee + is_pro).clamp(0.0, 1.0) * valid.unsqueeze(-1)
        has_pro_slot = is_pro[:, 6, 0:1]

        z_phys = cache_bk['z_phys']
        prior_g = cache_bk['prior_g']
        struct_mask = cache_bk['struct_mask']
        u_exo_node = cache_bk['u_exo_node']
        u_exo_pro = cache_bk['u_exo_pro']

        x_cur = x_in
        pro_n = pro_n_in
        h_cur = h_in
        prev_ep = prev_ep_in
        dt_sub = 1.0 / float(self.n_substeps)

        ep_accum = x_in.new_zeros((bk, n, n))
        ep_count = 0

        for si in range(self.n_substeps):
            a_s = a_blk_node[:, si] * (is_ee + is_pro)  # STRICTLY 0.0 on OBJ & STATIC!
            p_before = x_cur[..., 0:3]

            # ---- Phase A: Action-First Self-Dynamics (strictly per-node, ZERO cross-node mixing!) ----
            self_in = torch.cat([symlog(x_cur), a_s, attr, h_cur, z_phys, dom_emb_bn], dim=-1)
            h_self = self.self_dyn_hid(self_in)
            d_self = (3.5 * sc_node_bn) * torch.tanh(self.self_dyn_delta(h_self) / 3.5) * movable
            h_cur = (h_cur + 0.35 * h_self * dt_sub) * valid.unsqueeze(-1)

            p_prop = p_before + dt_sub * d_self[..., 0:3]
            r6_prop = x_cur[..., 3:9] + dt_sub * d_self[..., 3:9]
            v_lin = 0.85 * x_cur[..., 9:12] + dt_sub * d_self[..., 9:12]
            v_ang = 0.85 * x_cur[..., 12:15] + dt_sub * d_self[..., 12:15]
            aux_prop = x_cur[..., 15:18] + dt_sub * d_self[..., 15:18]
            x_cur = torch.cat([p_prop, r6_prop, v_lin, v_ang, aux_prop], dim=-1) * movable + x_cur * (1.0 - movable)

            # Dedicated Slot-6 PROPRIO self-update (depends ONLY on Slot 6 state/action — NEVER touches OBJ!)
            pro_in = torch.cat([pro_n, a_s[:, 6], h_cur[:, 6], z_phys[:, 6], dom_emb_bn[:, 6]], dim=-1)
            hp_self = self.proprio_self_hid(pro_in)
            pro_n = pro_n + self.proprio_self_delta(hp_self) * dt_sub * has_pro_slot
            h_cur = (h_cur + 0.35 * is_pro * hp_self.unsqueeze(-2) * dt_sub) * valid.unsqueeze(-1)

            # ---- Phase B & C: Strictly Masked Pure-Graph Contact & Coupling Message Passing (`STRUCT_MASK`) ----
            if self.use_graph:
                rel_p0 = p_before[:, None, :, :] - p_before[:, :, None, :]  # Start-of-substep relative pos (for CPA!)
                for _hop in range(self.n_hops):
                    pos = x_cur[..., 0:3]
                    r6_cur = x_cur[..., 3:9]
                    v_live = (pos - p_before) / dt_sub
                    rel_p = pos[:, None, :, :] - pos[:, :, None, :]
                    dist_sq = (rel_p * rel_p).sum(dim=-1, keepdim=True)
                    dist_p = (dist_sq + 1e-6).sqrt()
                    u_p = rel_p / (dist_p + 0.05)
                    prox = self._rbf_prox(dist_sq, dist_p)

                    rel_v = v_live[:, None, :, :] - v_live[:, :, None, :]
                    v_src = v_live[:, None, :, :].expand(bk, n, n, 3)
                    r6_orth = ortho_rot6(r6_cur.detach())
                    rel_p_loc = world_to_local(r6_orth, rel_p)
                    rel_v_loc = world_to_local(r6_orth, rel_v)
                    dist_v = (rel_v * rel_v).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
                    closing = (rel_p * rel_v).sum(dim=-1, keepdim=True) / (dist_p + 0.05)
                    rel_x = symlog(x_cur[:, None, :, :] - x_cur[:, :, None, :])

                    a_src = a_s[:, None, :, :].expand(bk, n, n, ACT_DIM_NODE_S57)
                    hi = h_cur[:, :, None, :].expand(bk, n, n, self.width)
                    hj = h_cur[:, None, :, :].expand(bk, n, n, self.width)
                    zi = z_phys[:, :, None, :].expand(bk, n, n, self.z_phys_dim)
                    zj = z_phys[:, None, :, :].expand(bk, n, n, self.z_phys_dim)
                    ri = role[:, :, None, :].expand(bk, n, n, ROLE_DIM_S57)
                    rj = role[:, None, :, :].expand(bk, n, n, ROLE_DIM_S57)
                    de_ij = dom_emb_bn[:, :, None, :].expand(bk, n, n, self.dom_dim)

                    if self._is_v81:
                        # Elementary Euclidean Closest Point of Approach (CPA) along linear substep segment r(tau)=r0+tau*dr!
                        dr_seg = rel_p - rel_p0
                        dr_sq = (dr_seg * dr_seg).sum(dim=-1, keepdim=True)
                        tau = (-(rel_p0 * dr_seg).sum(dim=-1, keepdim=True) / (dr_sq + 1e-5)).clamp(0.0, 1.0)
                        r_cpa = rel_p0 + tau * dr_seg
                        cpa_sq = (r_cpa * r_cpa).sum(dim=-1, keepdim=True)
                        cpa_d = (cpa_sq + 1e-6).sqrt()
                        prox_cpa = self._rbf_prox(cpa_sq, cpa_d)
                        r_cpa_loc = world_to_local(r6_orth, r_cpa)
                        e_in = torch.cat([
                            rel_p, u_p, rel_p_loc, r_cpa, r_cpa_loc, prox, prox_cpa,
                            rel_v, rel_v_loc, v_src, dist_v, closing, rel_x,
                            a_src, hi, hj, zi, zj, ri, rj, prior_g.unsqueeze(-1), de_ij,
                        ], dim=-1)
                    else:
                        e_in = torch.cat([
                            rel_p, u_p, rel_p_loc, prox, rel_v, rel_v_loc, v_src, dist_v, closing, rel_x,
                            a_src, hi, hj, zi, zj, ri, rj, prior_g.unsqueeze(-1), de_ij,
                        ], dim=-1)

                    e_feat = self.edge_enc(e_in)
                    raw_logit = 8.0 * torch.tanh(self.edge_gate(e_feat).squeeze(-1) / 8.0)
                    # HARD STRUCTURAL ANTI-SHORTCUT MASK (`PROPRIO -> OBJ == 0.0`, `OBJ -> PROPRIO == 0.0`!)
                    if gate_warmup:
                        e_prob = 0.5 * struct_mask
                    else:
                        e_prob = sparse_edge_gate(raw_logit, thresh=0.02, soft=gate_soft) * struct_mask
                    ep_accum = ep_accum + e_prob
                    ep_count += 1

                    m_tot = self.base_msg(e_feat)
                    if self.use_delta_msg:
                        d_rp = (rel_p - prev_rel_p) if prev_rel_p is not None else torch.zeros_like(rel_p)
                        d_rv = (rel_v - prev_rel_v) if prev_rel_v is not None else torch.zeros_like(rel_v)
                        m_tot = m_tot + self.delta_msg(torch.cat([e_feat, d_rp, d_rv], dim=-1))
                    if self.use_switch_msg:
                        d_ep = (e_prob - prev_ep) if prev_ep is not None else torch.zeros_like(e_prob)
                        m_tot = m_tot + self.switch_msg(torch.cat([e_feat, e_prob.unsqueeze(-1), d_ep.unsqueeze(-1)], dim=-1))

                    prev_ep = e_prob
                    prev_rel_p = rel_p
                    prev_rel_v = rel_v

                    if self._is_v81:
                        imp_in = torch.cat([m_tot, rel_p, u_p, rel_p_loc, r_cpa, r_cpa_loc, rel_v, rel_v_loc, v_src, closing], dim=-1)
                    else:
                        imp_in = torch.cat([m_tot, rel_p, u_p, rel_p_loc, rel_v, rel_v_loc, v_src, closing], dim=-1)
                    d_imp_ij = (4.0 * sc_node_bn[:, :, None, :]) * torch.tanh(self.edge_impulse_head(imp_in) / 4.0) * e_prob.unsqueeze(-1)
                    d_imp = d_imp_ij.sum(dim=-2) * dt_sub * movable

                    p_new = x_cur[..., 0:3] + d_imp[..., 0:3]
                    r6_new = x_cur[..., 3:9] + d_imp[..., 3:9]
                    v_lin = x_cur[..., 9:12] + d_imp[..., 9:12]
                    v_ang = x_cur[..., 12:15] + d_imp[..., 12:15]
                    aux_new = x_cur[..., 15:18] + d_imp[..., 15:18]
                    x_cur = torch.cat([p_new, r6_new, v_lin, v_ang, aux_new], dim=-1) * movable + x_cur * (1.0 - movable)

                    m_agg = (m_tot * e_prob.unsqueeze(-1)).sum(dim=-2)
                    pro_n = pro_n + self.pro_msg_head(torch.cat([m_agg[:, 6], pro_n], dim=-1)) * (dt_sub / float(self.n_hops)) * has_pro_slot
                    h_next = h_cur + 0.35 * self.node_upd(torch.cat([h_cur, m_agg, symlog(x_cur)], dim=-1)) * dt_sub
                    if self._is_v81:
                        h_next = self.h_norm(h_next)
                    h_cur = h_next * valid.unsqueeze(-1)

        # ---- Optional Exogenous Residual Injection (ONLY active when `exo_mode == 'neural'` and `exo_weight > 0`) ----
        if self.exo_mode == 'neural' and float(exo_weight) > 0.0 and u_exo_node is not None:
            ew = float(exo_weight)
            d_exo = self.neural_exo_head(torch.cat([u_exo_node, h_cur], dim=-1)) * (ew * 0.25) * movable
            p_e = x_cur[..., 0:3] + d_exo[..., 0:3]
            v_e = x_cur[..., 9:12] + d_exo[..., 3:6]
            w_e = x_cur[..., 12:15] + d_exo[..., 6:9]
            a_e = x_cur[..., 15:18] + d_exo[..., 9:12]
            x_cur = torch.cat([p_e, x_cur[..., 3:9], v_e, w_e, a_e], dim=-1) * movable + x_cur * (1.0 - movable)
            pro_n = pro_n + self.neural_exo_pro_head(torch.cat([u_exo_pro, h_cur[:, 6]], dim=-1)) * (ew * 0.25) * has_pro_slot

        r6_out = ortho_rot6(x_cur[..., 3:9])
        x_cur = torch.cat([x_cur[..., 0:3], r6_out, x_cur[..., 9:18]], dim=-1) * movable + x_cur * (1.0 - movable)

        ep_mean = ep_accum / float(max(1, ep_count))
        return x_cur, pro_n, h_cur, ep_mean, prev_ep, prev_rel_p, prev_rel_v

    def rollout_from_cache(self, x_start, pro_start, a_node_seq, attr, valid, dom_id, cache,
                           gate_soft=1.0, gate_warmup=False, exo_weight=1.0, return_inv=False):
        b, k_cnt, h_len = a_node_seq.shape[:3]
        bk = b * k_cnt
        n = x_start.size(1)

        def _exp(t):
            if t is None:
                return None
            return t[:, None].expand(b, k_cnt, *t.shape[1:]).reshape(bk, *t.shape[1:])

        x_cur = _exp(x_start)
        pro_n = _exp(self.norm_pro(pro_start, dom_id))
        attr_bk = _exp(attr)
        valid_bk = _exp(valid)
        dom_bk = dom_id[:, None].expand(b, k_cnt).reshape(bk)
        de_bn = self.dom_emb(dom_bk)[:, None, :].expand(bk, n, -1)
        h_cur = self._encode_nodes_local(x_cur, pro_n, attr_bk, valid_bk, de_bn)

        cache_bk = {k: _exp(v) for k, v in cache.items()}
        a_flat = a_node_seq.reshape(bk, h_len, self.n_substeps, n, ACT_DIM_NODE_S57)

        poses, pros, eps, invs = [], [], [], []
        prev_ep, prev_rp, prev_rv = None, None, None
        role_bk = attr_bk[..., :ROLE_DIM_S57]
        cm_bk = (
            role_bk[..., 0:1] * self.ch_mask_dyn[dom_bk][:, None, :]
            + (role_bk[..., 1:2] + role_bk[..., 3:4]) * self.ch_mask_ctrl[dom_bk][:, None, :]
        ).clamp(0.0, 1.0)
        sc_node_bn = (
            role_bk[..., 0:1] * self.scale_dyn[dom_bk][:, None, :]
            + (role_bk[..., 1:2] + role_bk[..., 3:4]) * self.scale_ctrl[dom_bk][:, None, :]
            + role_bk[..., 2:3]
        ).clamp_min(0.05)
        x_init_bk = x_cur
        for hi in range(h_len):
            x_prev_h = x_cur
            x_cur, pro_n, h_cur, ep_h, prev_ep, prev_rp, prev_rv = self._step_one_block(
                x_cur, pro_n, h_cur, a_flat[:, hi], attr_bk, valid_bk, de_bn, sc_node_bn, cache_bk,
                gate_soft=gate_soft, gate_warmup=gate_warmup, exo_weight=exo_weight,
                prev_ep_in=prev_ep, prev_rel_p=prev_rp, prev_rel_v=prev_rv,
            )
            x_cur = x_cur * cm_bk + x_init_bk * (1.0 - cm_bk)
            poses.append(x_cur)
            pros.append(self.denorm_pro(pro_n, dom_bk))
            eps.append(ep_h)
            if return_inv and self.use_inv_act:
                inv_in = torch.cat([symlog(x_prev_h), symlog(x_cur), h_cur, de_bn], dim=-1)
                invs.append(self.inv_act_head(inv_in))

        out = dict(
            pose=torch.stack(poses, dim=1).unflatten(0, (b, k_cnt)),
            proprio=torch.stack(pros, dim=1).unflatten(0, (b, k_cnt)),
            e_prob=torch.stack(eps, dim=1).unflatten(0, (b, k_cnt)),
            prior_g=cache['prior_g'],
            struct_mask=cache['struct_mask'],
        )
        if return_inv and self.use_inv_act:
            out['inv_act'] = torch.stack(invs, dim=1).unflatten(0, (b, k_cnt))
        return out

    def forward_batch(self, batch, gate_soft=1.0, gate_warmup=False, exo_weight=1.0, return_inv=True):
        attr, valid = extract_attr_s57(batch)
        cache = self.abduct_cached(
            batch['ent_hist'], batch['pro_hist'], batch['act_hist_node'],
            attr, valid, batch['domain_id'], prev_mem=None, hist_valid=batch['hist_valid'],
        )
        return self.rollout_from_cache(
            batch['ent_hist'][:, 2], batch['pro_hist'][:, 2], batch['a_node_seq'],
            attr, valid, batch['domain_id'], cache,
            gate_soft=gate_soft, gate_warmup=gate_warmup, exo_weight=exo_weight, return_inv=return_inv,
        )


def compute_whatif_v8_loss(model, batch, step=0, total_steps=4000, return_parts=False):
    """User 89 + Codex 87 Rebalanced 3D-Focused Independent-Action Counterfactual Loss (`ZERO hold_still!`)."""
    gate_warmup = bool(step > 0 and step <= 250)
    gate_soft = max(0.25, 1.0 - max(0.0, (step - 600.0) / max(1.0, total_steps - 600.0)) * 0.75)
    exo_w = 1.0 if model.exo_mode == 'neural' else 0.0
    out = model.forward_batch(batch, gate_soft=gate_soft, gate_warmup=gate_warmup, exo_weight=exo_w, return_inv=True)

    pose_pred = out['pose']         # (B, 4, 5, 7, 18)
    pro_pred = out['proprio']       # (B, 4, 5, 24)
    ep = out['e_prob']              # (B, 4, 5, 7, 7)
    prior_g = out['prior_g']        # (B, 7, 7)
    struct_mask = out['struct_mask']  # (B, 7, 7)

    pose_true = batch['ent_fut']
    pro_true = batch['pro_fut']
    dom_id = batch['domain_id']
    role = batch['role']

    is_obj = (role[:, :, 0] > 0.5).float()
    is_ee = (role[:, :, 1] > 0.5).float()
    has_pro = (role[:, 6, 3] > 0.5).float()

    sc_ctrl = model.scale_ctrl[dom_id][:, None, None, None, :]
    sc_dyn = model.scale_dyn[dom_id][:, None, None, None, :]
    # Dedicated pairwise effect scale (`v8.1`, Codex 87 Item 8: never diluted by large absolute inertial drift!)
    if getattr(model, '_is_v81', False):
        sc_eff_ctrl = model.scale_eff_ctrl[dom_id][:, None, None, None, :]
        sc_eff_dyn = model.scale_eff_dyn[dom_id][:, None, None, None, :]
    else:
        sc_eff_ctrl = sc_ctrl
        sc_eff_dyn = sc_dyn
    cm_ctrl = model.ch_mask_ctrl[dom_id][:, None, None, None, :]
    cm_dyn = model.ch_mask_dyn[dom_id][:, None, None, None, :]
    pro_sd = model.pro_std[dom_id][:, None, None, :]

    hw = pose_pred.new_tensor([1.6, 1.2, 1.2, 1.35, 1.6])[None, None, :, None, None]
    # User 89 rebalanced channel weights: prioritize 3D pos (`3*3.0=9.0`) over 6D rot6 (`6*0.75=4.5`) & vel (`3*0.75=2.25`)!
    cw = pose_pred.new_tensor([3.0] * 3 + [0.75] * 6 + [0.75] * 3 + [0.35] * 3 + [0.25] * 3)[None, None, None, None, :]

    def _dom_weighted_mean(val_t, wt_t):
        dims = tuple(range(1, val_t.ndim))
        num_b = (val_t * wt_t).sum(dim=dims)
        den_b = wt_t.sum(dim=dims)
        terms = []
        for dv in dom_id.unique():
            sel = (dom_id == dv)
            ds = den_b[sel].sum()
            if float(ds.item()) > 1e-6:
                terms.append(num_b[sel].sum() / ds)
        return torch.stack(terms).mean() if terms else (num_b.sum() / den_b.sum().clamp_min(1.0))

    err_abs = pose_pred - pose_true
    w_ee = is_ee[:, None, None, :, None] * hw * cw * cm_ctrl
    w_obj = is_obj[:, None, None, :, None] * hw * cw * cm_dyn

    l_state_ctrl = _dom_weighted_mean(_robust_sq_vec(err_abs / sc_ctrl, beta=2.5), w_ee)
    l_state_dyn = _dom_weighted_mean(_robust_sq_vec(err_abs / sc_dyn, beta=2.5), w_obj)

    # Dedicated passive 3D direct displacement accuracy (`p_hat - p_true` weighted toward moving branches)
    disp_moved = ((pose_true[..., :3] - batch['ent_hist'][:, 2:3, None, :, :3]).norm(dim=-1, keepdim=True) > 0.015).float()
    w_pos_disp_obj = is_obj[:, None, None, :, None] * (1.0 + 3.0 * disp_moved) * hw * cm_dyn[..., :3]
    l_pos_disp_dyn = _dom_weighted_mean(_robust_sq_vec(err_abs[..., :3] / sc_dyn[..., :3], beta=2.5), w_pos_disp_obj)

    hw_p = hw[:, :, :, 0, 0][..., None]
    w_pro = has_pro[:, None, None, None] * hw_p
    l_pro = (_robust_sq_vec((pro_pred - pro_true) / pro_sd, beta=2.5) * w_pro).sum() / (w_pro.sum() * PROPRIO_DIM_S57).clamp_min(1.0)

    # All-6-Pairs Independent-Action Counterfactual Trajectory Difference Loss (ZERO hold_still!)
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    pa = torch.tensor([p[0] for p in pairs], device=pose_pred.device)
    pb = torch.tensor([p[1] for p in pairs], device=pose_pred.device)

    d_pred = pose_pred[:, pa] - pose_pred[:, pb]
    d_true = pose_true[:, pa] - pose_true[:, pb]
    d_err = d_pred - d_true

    dp_norm = d_true[..., :3].norm(dim=-1, keepdim=True)
    pair_moved = (dp_norm > 0.015).float()
    w_eff_obj = is_obj[:, None, None, :, None] * (1.0 + 4.5 * pair_moved) * hw * cw * cm_dyn
    w_eff_ee = is_ee[:, None, None, :, None] * hw * cw * cm_ctrl

    l_eff_ctrl = _dom_weighted_mean(_robust_sq_vec(d_err / sc_eff_ctrl, beta=2.5), w_eff_ee)
    l_eff_dyn = _dom_weighted_mean(_robust_sq_vec(d_err / sc_eff_dyn, beta=2.5), w_eff_obj)

    # Dedicated 3D passive-object counterfactual action-effect difference term (`Δp`, normalized by `sc_eff_dyn`!)
    w_pos_eff_obj = is_obj[:, None, None, :, None] * (1.0 + 5.0 * pair_moved) * hw * cm_dyn[..., :3]
    l_pos_eff_dyn = _dom_weighted_mean(_robust_sq_vec(d_err[..., :3] / sc_eff_dyn[..., :3], beta=2.5), w_pos_eff_obj)

    # Auxiliary 6D rotation effect term (keeps orientation accurate for PushT / CW goals without starving 3D pos!)
    w_rot_obj = is_obj[:, None, None, :, None] * (1.0 + 4.0 * pair_moved) * hw * cm_dyn[..., 3:9]
    l_rot_eff_dyn = _dom_weighted_mean(_robust_sq_vec(d_err[..., 3:9] / sc_eff_dyn[..., 3:9], beta=2.5), w_rot_obj)

    dp_pro_err = (pro_pred[:, pa] - pro_pred[:, pb]) - (pro_true[:, pa] - pro_true[:, pb])
    l_eff_pro = (_robust_sq_vec(dp_pro_err / pro_sd, beta=2.5) * w_pro).sum() / (w_pro.sum() * PROPRIO_DIM_S57).clamp_min(1.0)

    if model.use_graph:
        sm_sum = struct_mask.sum().clamp_min(1.0)
        mean_ep = (ep * struct_mask[:, None, None]).sum() / (ep.size(1) * ep.size(2) * sm_sum)
        mean_gp = (prior_g * struct_mask).sum() / sm_sum
        sp_ramp = min(1.0, max(0.0, (step - 700.0) / 800.0))
        l_sparse = (
            sp_ramp * 0.025 * (F.relu(mean_ep - 0.22) + F.relu(mean_gp - 0.22))
            + 1e-4 * (prior_g.pow(2).mean())
        )
    else:
        l_sparse = pose_pred.new_zeros(())

    if model.use_inv_act and 'inv_act' in out:
        a_mean_tgt = batch['a_node_seq'][..., 1:].mean(dim=3)
        act_m = (batch['a_node_seq'][..., 0:1].mean(dim=3) > 0.5).float()
        l_inv = ((out['inv_act'] - a_mean_tgt).pow(2) * act_m).sum() / (act_m.sum() * (ACT_DIM_NODE_S57 - 1)).clamp_min(1.0)
    else:
        l_inv = pose_pred.new_zeros(())

    loss = (
        1.0 * l_state_ctrl
        + 2.0 * l_state_dyn
        + 2.5 * l_pos_disp_dyn
        + 0.6 * l_pro
        + 1.0 * l_eff_ctrl
        + 5.0 * l_eff_dyn
        + 5.0 * l_pos_eff_dyn
        + 1.0 * l_rot_eff_dyn
        + 0.6 * l_eff_pro
        + l_sparse
        + 0.05 * l_inv
    )
    if return_parts:
        return loss, dict(
            l_state_ctrl=l_state_ctrl,
            l_state_dyn=l_state_dyn,
            l_pos_disp_dyn=l_pos_disp_dyn,
            l_pro=l_pro,
            l_eff_ctrl=l_eff_ctrl,
            l_eff_dyn=l_eff_dyn,
            l_pos_eff_dyn=l_pos_eff_dyn,
            l_rot_eff_dyn=l_rot_eff_dyn,
            l_eff_pro=l_eff_pro,
            l_sparse=l_sparse,
            l_inv=l_inv,
        )
    return loss


__all__ = [
    'PureNeuralSCMWhatIfV8',
    'compute_whatif_v8_loss',
    'extract_attr_s57',
    'ortho_rot6',
    'rot6_to_mat',
    'symlog',
    'world_to_local',
]
