"""Stage 58 Pure `{PROPRIO + EE + OBJ + STATIC}` Causal Counterfactual World Model (`PureNeuralSCMWhatIfV82`, v8.2).

Builds strictly upon Stage 57's verified pure-graph foundation (`WhatIf-v8.1`) with SIX principled, 100% generic
neural pure-graph upgrades (ZERO benchmark-specific tricks, ZERO rigid-body hardcoding, ZERO global shortcuts):
  1. Unclipped Substep Dynamics (`10.0 * sc * tanh(/10.0)`) + Persistent Carried Momentum `v_carry`:
       - Removes the `0.7*sc` / `0.8*sc*e_prob` substep amplitude ceiling that starved fast EE sweeps and sharp
         1-substep contact impulses in `v8.1`.
       - Tracks continuous carried velocity `v_carry` across substeps AND blocks (initialized from history finite
         difference when `hv1 > 0.5`, never wiped by `cm_bk` at block boundaries on non-velocity domains!).
  2. Two-Stage Causally Ordered Substep + Generic Node Identity (`slot_emb`) + Action Lag (`a_prev_s`):
       - Stage 2a (`M_kin`): `PROPRIO <-> EE` & `EE <-> EE` kinematic coupling runs FIRST (strictly `0.0` on all
         edges touching `OBJ`!), so multi-joint/multi-finger effectors update using proprioception & inter-finger
         constraints BEFORE contact geometry is evaluated.
       - Stage 2b (`M_contact = STRUCT_MASK`): `EE <-> OBJ`, `OBJ <-> OBJ`, `STATIC -> {EE, OBJ}` contact message
         passing (`n_hops = 2`) with exact swept-segment Euclidean `CPA` (`r_cpa, d_cpa, prox_cpa, r_cpa_loc`).
       - Strictly maintains `PROPRIO -> OBJ == 0.0`, `OBJ -> PROPRIO == 0.0`, and `OBJ/STATIC` action `== 0.0`.
  3. Horizontal Translation Equivariance for Passive `OBJ` Nodes + Decoupled `src/tgt` Local State:
       - Masks absolute world `(x, y)` inside `OBJ` node encoders/updaters (retaining `z`, `rot6`, `vel`, `aux`,
         and translation-invariant `dx`, `v_carry`), so all horizontal interaction geometry flows strictly through
         relative edges (`rel_p`, `r_cpa`, `STATIC -> OBJ`).
       - Passes `x_src[..., 3:]` and `x_tgt[..., 3:]` separately to `edge_enc` (never subtracting heterogeneous
         auxiliary channels like gripper openness minus cube yaw!).
  4. Crisp Non-Starving Causal Edge Gate (`temp`-annealed sigmoid + mild binary commitment regularizer):
       - Prevents contact edges from collapsing into low-probability (`0.01–0.08`) impulse-starved regimes while
         keeping non-contact edges sparse and near zero; reports both block-mean and block-max edge activity.
  5. Teacher-Forced All-Blocks 1-Step Supervision (`h_tf in {1, 2, 3, 4}`) on the EXACT Same Stage 57 Training Data:
       - Unlocks `2x–3.5x` more clean on-manifold ground-truth contact transitions already stored in
         `data/stage57/*_train.pt` (ZERO extra simulator steps, deterministic via `batch_gen`!).
  6. Strict Single-Factor Exogenous Residual Parity (`full` vs `no_exo`):
       - `neural_exo_*` instantiated strictly AT THE VERY END of `__init__` -> `0.0` bit-identical shared init
         and `0.0` bit-identical minibatch & `h_tf` sampling streams.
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
from whatif.stage57.whatif_v8_s57 import (
    _MLP,
    _robust_sq_vec,
    extract_attr_s57,
    ortho_rot6,
    rot6_to_mat,
    sparse_edge_gate,
    symlog,
    world_to_local,
)

N_DOMAINS_S58 = len(OFFICIAL_DOMAINS_S54)


def build_kinematic_graph_mask(role):
    """Sub-mask of `STRUCT_MASK` restricted STRICTLY to actuated robot nodes (`PROPRIO <-> EE`, `EE <-> EE`, `STATIC -> EE`).

    GUARANTEE: Every edge targeting OR originating from passive `OBJ` is strictly `0.0`!
    """
    sm = build_structural_graph_mask(role)
    is_obj = (role[..., 0] > 0.5)
    no_obj_i = (~is_obj).unsqueeze(-1)
    no_obj_j = (~is_obj).unsqueeze(-2)
    return sm * (no_obj_i & no_obj_j).to(role.dtype)


def _mask_obj_xy(x, is_obj):
    """Horizontal translation-equivariant view of node state: zeroes world `(x, y)` on passive `OBJ` nodes only."""
    xy_keep = 1.0 - is_obj  # (..., N, 1)
    return torch.cat([x[..., 0:2] * xy_keep, x[..., 2:]], dim=-1)


class PureNeuralSCMWhatIfV82(nn.Module):
    """Stage 58 Pure `{PROPRIO + EE + OBJ + STATIC}` Causal Counterfactual World Model (`v8.2`)."""

    def __init__(
        self,
        n_domains=N_DOMAINS_S58,
        width=128,
        edge_dim=256,
        z_phys_dim=16,
        dom_dim=24,
        slot_dim=16,
        n_substeps=BLOCK_STEPS_S57,
        n_hops=2,
        exo_mode='neural',
        use_graph=True,
        use_delta_msg=True,
        use_switch_msg=True,
        use_recurrent_mem=True,
        use_inv_act=True,
        dropout=0.02,
        arch_ver='v8.2',
    ):
        super().__init__()
        assert exo_mode in ('none', 'neural'), f'Invalid exo_mode={exo_mode}'
        assert arch_ver == 'v8.2', f'Invalid arch_ver={arch_ver}'
        self.n_domains = int(n_domains)
        self.width = int(width)
        self.edge_dim = int(edge_dim)
        self.z_phys_dim = int(z_phys_dim)
        self.dom_dim = int(dom_dim)
        self.slot_dim = int(slot_dim)
        self.n_substeps = int(n_substeps)
        self.n_hops = int(n_hops)
        self.exo_mode = str(exo_mode)
        self.use_graph = bool(use_graph)
        self.use_delta_msg = bool(use_delta_msg and use_graph)
        self.use_switch_msg = bool(use_switch_msg and use_graph)
        self.use_recurrent_mem = bool(use_recurrent_mem)
        self.use_inv_act = bool(use_inv_act)
        self.dropout = float(dropout)
        self.arch_ver = str(arch_ver)

        # Train-only normalization buffers (strictly fit on train split; zero val/test leakage!)
        self.register_buffer('pro_mean', torch.zeros(n_domains, PROPRIO_DIM_S57))
        self.register_buffer('pro_std', torch.ones(n_domains, PROPRIO_DIM_S57))
        self.register_buffer('scale_ctrl', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('scale_dyn', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('scale_eff_ctrl', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('scale_eff_dyn', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('ch_mask_ctrl', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('ch_mask_dyn', torch.ones(n_domains, STATE_DIM_S57))

        self.dom_emb = nn.Embedding(n_domains, dom_dim)
        self.slot_emb = nn.Embedding(N_SLOTS_S57, slot_dim)
        attr_dim = ROLE_DIM_S57 + 12  # role(4) + part0(6) + part1(6) = 16

        # 1. Local Per-Node Encoders (horizontal XY masked on passive OBJ for translation equivariance!)
        self.node_enc = _MLP(STATE_DIM_S57 + 3 + attr_dim + slot_dim + dom_dim, width * 2, width, depth=2)
        self.proprio_enc = _MLP(PROPRIO_DIM_S57 + dom_dim, width * 2, width, depth=2)

        # 2. Abduction & Recurrent Physical Memory (uses full 5-substep action summary [a_first, a_mean, a_last])
        abd_in = STATE_DIM_S57 * 3 + ACT_DIM_NODE_S57 * 3 + attr_dim + slot_dim + dom_dim + width
        self.abd_node_enc = _MLP(abd_in, width * 2, width, depth=2)
        if self.use_recurrent_mem:
            self.mem_gru = nn.GRUCell(width, width)
        self.z_phys_head = _MLP(width, width, z_phys_dim, depth=2, layernorm=False)

        if self.use_graph:
            # Prior graph over valid structural pairs (j -> i)
            pg_in = width * 2 + 3 + 3 + 1 + 1 + 1 + ROLE_DIM_S57 * 2 + slot_dim * 2
            self.prior_graph_head = _MLP(pg_in, edge_dim, 1, depth=2, layernorm=False)
            nn.init.constant_(self.prior_graph_head.net[-1].bias, -0.5)

        # 3. Action-First Self-Dynamics (strictly per-node, ZERO cross-node mixing; receives a_s & a_prev_s + v_carry!)
        self_in = STATE_DIM_S57 + 3 + ACT_DIM_NODE_S57 * 2 + attr_dim + slot_dim + width + z_phys_dim + dom_dim
        self.self_dyn_hid = _MLP(self_in, width * 2, width, depth=3)
        self.self_dyn_delta = nn.Linear(width, STATE_DIM_S57)
        nn.init.normal_(self.self_dyn_delta.weight, std=1e-2)
        nn.init.zeros_(self.self_dyn_delta.bias)

        pro_self_in = PROPRIO_DIM_S57 + ACT_DIM_NODE_S57 * 2 + width + z_phys_dim + dom_dim
        self.proprio_self_hid = _MLP(pro_self_in, width * 2, width, depth=2)
        self.proprio_self_delta = nn.Linear(width, PROPRIO_DIM_S57)
        nn.init.normal_(self.proprio_self_delta.weight, std=1e-2)
        nn.init.zeros_(self.proprio_self_delta.bias)

        # 4. Two-Stage Pure-Graph Message Passing (Stage 2a: Kinematic Robot Coupling; Stage 2b: Contact Graph)
        if self.use_graph:
            # Stage 2a: Lightweight Kinematic Coupling (PROPRIO <-> EE, EE <-> EE, STATIC -> EE; NEVER touches OBJ!)
            kin_in = (
                3 + 3 + 6             # rel_p(3), u_p(3), prox(6)
                + 3 + 3               # rel_v(3), v_src(3)
                + ACT_DIM_NODE_S57    # a_src(10)
                + width * 2           # hi, hj
                + slot_dim * 2        # slot_i, slot_j
                + ROLE_DIM_S57 * 2    # ri, rj
                + dom_dim
            )
            self.kin_edge_enc = _MLP(kin_in, width, width, depth=2)
            self.kin_impulse_head = _MLP(width + 3 + 3 + 3, width, STATE_DIM_S57, depth=2, layernorm=False)
            nn.init.normal_(self.kin_impulse_head.net[-1].weight, std=1e-2)
            nn.init.zeros_(self.kin_impulse_head.net[-1].bias)
            self.kin_pro_head = _MLP(width + PROPRIO_DIM_S57, width, PROPRIO_DIM_S57, depth=2, layernorm=False)
            nn.init.normal_(self.kin_pro_head.net[-1].weight, std=1e-2)
            nn.init.zeros_(self.kin_pro_head.net[-1].bias)
            self.kin_node_upd = _MLP(width * 2 + STATE_DIM_S57 + 3, width, width, depth=2)
            self.kin_h_norm = nn.LayerNorm(width)

            # Stage 2b: Full Contact & Multi-Body Graph (`STRUCT_MASK`, swept CPA + decoupled src/tgt local state!)
            local_nonpos = STATE_DIM_S57 - 3  # 15D: rot6(6) + lin_vel(3) + ang_vel(3) + aux(3)
            e_in = (
                3 + 3 + 3             # rel_p(3), u_p(3), rel_p_loc(3)
                + 3 + 3               # r_cpa(3), r_cpa_loc(3)
                + 6 + 6               # prox(6), prox_cpa(6)
                + 3 + 3 + 3 + 1 + 1   # rel_v(3), rel_v_loc(3), v_src(3), dist_v(1), closing(1)
                + 3 + 3               # rel_vc(3), vc_src(3) (carried momentum!)
                + local_nonpos * 2    # x_src_nonpos(15), x_tgt_nonpos(15) (NO heterogeneous subtraction!)
                + ACT_DIM_NODE_S57    # a_src(10)
                + width * 2           # hi, hj
                + z_phys_dim * 2      # zi, zj
                + ROLE_DIM_S57 * 2    # ri, rj
                + slot_dim * 2        # slot_i, slot_j
                + 1                   # prior_g(1)
                + dom_dim             # dom_emb
            )
            self.edge_enc = _MLP(e_in, edge_dim, width, depth=2)
            self.edge_gate = nn.Linear(width, 1)
            nn.init.constant_(self.edge_gate.bias, 0.0)

            self.base_msg = _MLP(width, width, width, depth=2)
            if self.use_delta_msg:
                self.delta_msg = _MLP(width + 3 + 3 + 3, width, width, depth=2)
            if self.use_switch_msg:
                self.switch_msg = _MLP(width + 2, width, width, depth=2)

            imp_in = width + 3 + 3 + 3 + 3 + 3 + 3 + 3 + 3 + 3 + 3 + 1  # m_tot + geom + cpa + v_live + v_carry + closing
            self.edge_impulse_head = _MLP(imp_in, edge_dim, STATE_DIM_S57, depth=2, layernorm=False)
            nn.init.normal_(self.edge_impulse_head.net[-1].weight, std=1e-2)
            nn.init.zeros_(self.edge_impulse_head.net[-1].bias)

            self.pro_msg_head = _MLP(width + PROPRIO_DIM_S57, width * 2, PROPRIO_DIM_S57, depth=2, layernorm=False)
            nn.init.normal_(self.pro_msg_head.net[-1].weight, std=1e-2)
            nn.init.zeros_(self.pro_msg_head.net[-1].bias)

            self.node_upd = _MLP(width * 2 + STATE_DIM_S57 + 3, width * 2, width, depth=2)
            self.h_norm = nn.LayerNorm(width)

        # 5. Optional Inverse-Dynamics Auxiliary Head on actuated nodes (`EE` & `PROPRIO` ONLY!)
        if self.use_inv_act:
            self.inv_act_head = _MLP(STATE_DIM_S57 * 2 + width + dom_dim, width * 2, ACT_DIM_NODE_S57 - 1, depth=2, layernorm=False)

        # 6. STRICT Single-Factor Exogenous Residual Modules instantiated LAST!
        #    Guarantees 0.0 BIT-IDENTICAL initialization of ALL shared layers between `full` and `no_exo`!
        if self.exo_mode == 'neural':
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
        dev, dt = self.pro_mean.device, self.pro_mean.dtype
        self.pro_mean.copy_(pro_mean.to(dev, dt))
        self.pro_std.copy_(pro_std.to(dev, dt).clamp_min(1e-2))
        self.scale_ctrl.copy_(scale_ctrl.to(dev, dt).clamp_min(1e-2))
        self.scale_dyn.copy_(scale_dyn.to(dev, dt).clamp_min(1e-2))
        if ch_mask_ctrl is not None:
            self.ch_mask_ctrl.copy_(ch_mask_ctrl.to(dev, dt))
        if ch_mask_dyn is not None:
            self.ch_mask_dyn.copy_(ch_mask_dyn.to(dev, dt))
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

    def _slot_emb_bn(self, b, n, dev):
        return self.slot_emb(torch.arange(n, device=dev))[None, :, :].expand(b, n, -1)

    def _encode_nodes_local(self, x, v_carry, pro_n, attr, valid, dom_emb_bn, slot_bn):
        is_obj = attr[..., 0:1]
        is_pro = attr[..., 3:4]
        x_in = _mask_obj_xy(x, is_obj)
        h = self.node_enc(torch.cat([symlog(x_in), symlog(v_carry), attr, slot_bn, dom_emb_bn], dim=-1))
        h_pro = self.proprio_enc(torch.cat([pro_n, dom_emb_bn[..., 0, :]], dim=-1))
        h = h + is_pro * h_pro.unsqueeze(-2)
        return h * valid.unsqueeze(-1)

    def _abduct_one_transition(self, x_prev, x_curr, pro_prev, pro_curr, a_prev_blk, attr, valid, dom_id, prev_mem=None, has_prev=None):
        b, n, _ = x_curr.shape
        de = self.dom_emb(dom_id)
        de_bn = de[:, None, :].expand(b, n, -1)
        slot_bn = self._slot_emb_bn(b, n, x_curr.device)
        pro_prev_n = self.norm_pro(pro_prev, dom_id)
        pro_curr_n = self.norm_pro(pro_curr, dom_id)

        hp = torch.ones((b,), device=x_curr.device, dtype=x_curr.dtype) if has_prev is None else has_prev.to(x_curr.dtype)
        hp_bn = hp[:, None, None]

        dx = (x_curr - x_prev) * hp_bn
        v_carry = dx[..., :3]  # block-scale finite-difference velocity (translation-invariant!)
        h_curr = self._encode_nodes_local(x_curr, v_carry, pro_curr_n, attr, valid, de_bn, slot_bn)

        is_obj = attr[..., 0:1]
        xp_in = _mask_obj_xy(x_prev, is_obj)
        xc_in = _mask_obj_xy(x_curr, is_obj)
        a_first = a_prev_blk[:, 0] * hp_bn
        a_mean = a_prev_blk.mean(dim=1) * hp_bn
        a_last = a_prev_blk[:, -1] * hp_bn

        abd_in = torch.cat([
            symlog(xp_in) * hp_bn + symlog(xc_in) * (1.0 - hp_bn),
            symlog(xc_in), symlog(dx), a_first, a_mean, a_last, attr, slot_bn, de_bn, h_curr,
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
        kin_mask = build_kinematic_graph_mask(role)
        if self.use_graph:
            hi = mem_next[:, :, None, :].expand(b, n, n, self.width)
            hj = mem_next[:, None, :, :].expand(b, n, n, self.width)
            rel_p_prev = x_prev[:, None, :, :3] - x_prev[:, :, None, :3]
            rel_p_curr = x_curr[:, None, :, :3] - x_curr[:, :, None, :3]
            dist_prev = rel_p_prev.norm(dim=-1, keepdim=True)
            dist_curr = rel_p_curr.norm(dim=-1, keepdim=True)
            d_dist = (dist_curr - dist_prev) * hp[:, None, None, None]
            rel_v_curr = v_carry[:, None, :, :] - v_carry[:, :, None, :]
            closing = (rel_p_curr * rel_v_curr).sum(dim=-1, keepdim=True) / (dist_curr + 0.05)
            ri = role[:, :, None, :].expand(b, n, n, ROLE_DIM_S57)
            rj = role[:, None, :, :].expand(b, n, n, ROLE_DIM_S57)
            si_e = slot_bn[:, :, None, :].expand(b, n, n, self.slot_dim)
            sj_e = slot_bn[:, None, :, :].expand(b, n, n, self.slot_dim)
            pg_in = torch.cat([hi, hj, rel_p_prev, rel_p_curr, dist_curr, d_dist, closing, ri, rj, si_e, sj_e], dim=-1)
            pg_logit = 8.0 * torch.tanh(self.prior_graph_head(pg_in).squeeze(-1) / 8.0)
            prior_g = torch.sigmoid(pg_logit) * struct_mask
        else:
            prior_g = x_curr.new_zeros((b, n, n))

        if self.exo_mode == 'neural':
            exo_node_in = torch.cat([symlog(xc_in), symlog(dx), mem_next, z_phys, de_bn], dim=-1)
            u_exo_node = self.neural_exo_enc(exo_node_in) * valid.unsqueeze(-1) * hp_bn
            dpro = (pro_curr_n - pro_prev_n) * hp[:, None]
            u_exo_pro = self.neural_exo_pro_enc(torch.cat([pro_curr_n, dpro, mem_next[:, 6], de], dim=-1)) * hp[:, None]
        else:
            u_exo_node = None
            u_exo_pro = None

        return dict(
            z_phys=z_phys, mem_next=mem_next, prior_g=prior_g, struct_mask=struct_mask, kin_mask=kin_mask,
            u_exo_node=u_exo_node, u_exo_pro=u_exo_pro, v_carry_init=v_carry, a_last_init=a_last,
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

    def _step_one_block(self, x_in, v_carry_in, pro_n_in, h_in, a_blk_node, a_prev_last, attr, valid, dom_emb_bn,
                        slot_bn, sc_node_bn, cache_bk, gate_soft=1.0, gate_temp=1.0, gate_warmup=False,
                        exo_weight=1.0, prev_ep_in=None, prev_rel_p=None, prev_rel_v=None):
        bk, n, _ = x_in.shape
        role = attr[..., :ROLE_DIM_S57]
        is_obj = role[..., 0:1]
        is_ee = role[..., 1:2]
        is_pro = role[..., 3:4]
        is_actuated = (is_ee + is_pro).clamp(0.0, 1.0)
        movable = (is_obj + is_ee + is_pro).clamp(0.0, 1.0) * valid.unsqueeze(-1)
        has_pro_slot = is_pro[:, 6, 0:1]

        z_phys = cache_bk['z_phys']
        prior_g = cache_bk['prior_g']
        struct_mask = cache_bk['struct_mask']
        kin_mask = cache_bk['kin_mask']
        u_exo_node = cache_bk['u_exo_node']
        u_exo_pro = cache_bk['u_exo_pro']

        x_cur = x_in
        v_carry = v_carry_in
        pro_n = pro_n_in
        h_cur = h_in
        prev_ep = prev_ep_in
        a_prev_s = a_prev_last
        dt_sub = 1.0 / float(self.n_substeps)

        ep_accum = x_in.new_zeros((bk, n, n))
        ep_max = x_in.new_zeros((bk, n, n))
        ep_count = 0

        ri = role[:, :, None, :].expand(bk, n, n, ROLE_DIM_S57)
        rj = role[:, None, :, :].expand(bk, n, n, ROLE_DIM_S57)
        si_e = slot_bn[:, :, None, :].expand(bk, n, n, self.slot_dim)
        sj_e = slot_bn[:, None, :, :].expand(bk, n, n, self.slot_dim)
        de_ij = dom_emb_bn[:, :, None, :].expand(bk, n, n, self.dom_dim)
        zi = z_phys[:, :, None, :].expand(bk, n, n, self.z_phys_dim)
        zj = z_phys[:, None, :, :].expand(bk, n, n, self.z_phys_dim)

        for si in range(self.n_substeps):
            a_s = a_blk_node[:, si] * is_actuated         # STRICTLY 0.0 on OBJ & STATIC!
            a_ps = a_prev_s * is_actuated                 # STRICTLY 0.0 on OBJ & STATIC!
            p_before = x_cur[..., 0:3]

            # ---- Phase A: Action-First Self-Dynamics (strictly per-node, unclipped 10*sc ceiling, XY-masked on OBJ!) ----
            x_self_in = _mask_obj_xy(x_cur, is_obj)
            self_in = torch.cat([symlog(x_self_in), symlog(v_carry), a_s, a_ps, attr, slot_bn, h_cur, z_phys, dom_emb_bn], dim=-1)
            h_self = self.self_dyn_hid(self_in)
            if self.training and self.dropout > 0.0:
                h_self = F.dropout(h_self, p=self.dropout, training=True)
            d_self = (10.0 * sc_node_bn) * torch.tanh(self.self_dyn_delta(h_self) / 10.0) * movable
            h_cur = (h_cur + 0.35 * h_self * dt_sub) * valid.unsqueeze(-1)

            p_prop = p_before + dt_sub * d_self[..., 0:3]
            r6_prop = x_cur[..., 3:9] + dt_sub * d_self[..., 3:9]
            v_lin = 0.85 * x_cur[..., 9:12] + dt_sub * d_self[..., 9:12]
            v_ang = 0.85 * x_cur[..., 12:15] + dt_sub * d_self[..., 12:15]
            aux_prop = x_cur[..., 15:18] + dt_sub * d_self[..., 15:18]
            x_cur = torch.cat([p_prop, r6_prop, v_lin, v_ang, aux_prop], dim=-1) * movable + x_cur * (1.0 - movable)

            # Dedicated Slot-6 PROPRIO self-update (depends ONLY on Slot 6 state/action — NEVER touches OBJ!)
            pro_in = torch.cat([pro_n, a_s[:, 6], a_ps[:, 6], h_cur[:, 6], z_phys[:, 6], dom_emb_bn[:, 6]], dim=-1)
            hp_self = self.proprio_self_hid(pro_in)
            pro_n = pro_n + self.proprio_self_delta(hp_self) * dt_sub * has_pro_slot
            h_cur = (h_cur + 0.35 * is_pro * hp_self.unsqueeze(-2) * dt_sub) * valid.unsqueeze(-1)

            # ---- Phase B1: Robot Kinematic Coupling (`M_kin`: PROPRIO <-> EE, EE <-> EE, STATIC -> EE; ZERO edges touch OBJ!) ----
            if self.use_graph:
                pos_k = x_cur[..., 0:3]
                v_live_k = (pos_k - p_before) / dt_sub
                rel_pk = pos_k[:, None, :, :] - pos_k[:, :, None, :]
                dsq_k = (rel_pk * rel_pk).sum(dim=-1, keepdim=True)
                dp_k = (dsq_k + 1e-6).sqrt()
                up_k = rel_pk / (dp_k + 0.05)
                prox_k = self._rbf_prox(dsq_k, dp_k)
                rel_vk = v_live_k[:, None, :, :] - v_live_k[:, :, None, :]
                vsrc_k = v_live_k[:, None, :, :].expand(bk, n, n, 3)
                asrc_k = a_s[:, None, :, :].expand(bk, n, n, ACT_DIM_NODE_S57)
                hi_k = h_cur[:, :, None, :].expand(bk, n, n, self.width)
                hj_k = h_cur[:, None, :, :].expand(bk, n, n, self.width)

                k_in = torch.cat([rel_pk, up_k, prox_k, rel_vk, vsrc_k, asrc_k, hi_k, hj_k, si_e, sj_e, ri, rj, de_ij], dim=-1)
                km = self.kin_edge_enc(k_in) * kin_mask.unsqueeze(-1)
                d_kin_ij = (10.0 * sc_node_bn[:, :, None, :]) * torch.tanh(
                    self.kin_impulse_head(torch.cat([km, rel_pk, up_k, rel_vk], dim=-1)) / 10.0
                ) * kin_mask.unsqueeze(-1)
                # Strictly applies ONLY to actuated nodes (`is_actuated` — OBJ is mathematically untouched!)
                d_kin = d_kin_ij.sum(dim=-2) * dt_sub * is_actuated * valid.unsqueeze(-1)
                x_cur = torch.cat([
                    x_cur[..., 0:3] + d_kin[..., 0:3],
                    x_cur[..., 3:9] + d_kin[..., 3:9],
                    x_cur[..., 9:12] + d_kin[..., 9:12],
                    x_cur[..., 12:15] + d_kin[..., 12:15],
                    x_cur[..., 15:18] + d_kin[..., 15:18],
                ], dim=-1) * is_actuated + x_cur * (1.0 - is_actuated)

                km_agg = km.sum(dim=-2)
                pro_n = pro_n + self.kin_pro_head(torch.cat([km_agg[:, 6], pro_n], dim=-1)) * dt_sub * has_pro_slot
                h_kin_next = self.kin_h_norm(
                    h_cur + 0.35 * self.kin_node_upd(torch.cat([h_cur, km_agg, symlog(_mask_obj_xy(x_cur, is_obj)), symlog(v_carry)], dim=-1)) * dt_sub
                )
                h_cur = (h_kin_next * is_actuated + h_cur * (1.0 - is_actuated)) * valid.unsqueeze(-1)

                # ---- Phase B2 & C: Strictly Masked Pure-Graph Contact Message Passing (`STRUCT_MASK`, `PROPRIO<->OBJ == 0`) ----
                rel_p0 = p_before[:, None, :, :] - p_before[:, :, None, :]
                for _hop in range(self.n_hops):
                    pos = x_cur[..., 0:3]
                    r6_cur = x_cur[..., 3:9]
                    v_live = (pos - p_before) / dt_sub
                    rel_p = pos[:, None, :, :] - pos[:, :, None, :]
                    dist_sq = (rel_p * rel_p).sum(dim=-1, keepdim=True)
                    dist_p = (dist_sq + 1e-6).sqrt()
                    u_p = rel_p / (dist_p + 0.05)
                    prox = self._rbf_prox(dist_sq, dist_p)

                    # Elementary Euclidean Closest Point of Approach (CPA) along linear substep sweep r(tau)=r0+tau*dr!
                    dr_seg = rel_p - rel_p0
                    dr_sq = (dr_seg * dr_seg).sum(dim=-1, keepdim=True)
                    tau = (-(rel_p0 * dr_seg).sum(dim=-1, keepdim=True) / (dr_sq + 1e-5)).clamp(0.0, 1.0)
                    r_cpa = rel_p0 + tau * dr_seg
                    cpa_sq = (r_cpa * r_cpa).sum(dim=-1, keepdim=True)
                    cpa_d = (cpa_sq + 1e-6).sqrt()
                    prox_cpa = self._rbf_prox(cpa_sq, cpa_d)

                    r6_orth = ortho_rot6(r6_cur.detach())
                    rel_p_loc = world_to_local(r6_orth, rel_p)
                    r_cpa_loc = world_to_local(r6_orth, r_cpa)

                    rel_v = v_live[:, None, :, :] - v_live[:, :, None, :]
                    v_src = v_live[:, None, :, :].expand(bk, n, n, 3)
                    rel_v_loc = world_to_local(r6_orth, rel_v)
                    dist_v = (rel_v * rel_v).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
                    closing = (rel_p * rel_v).sum(dim=-1, keepdim=True) / (dist_p + 0.05)

                    rel_vc = v_carry[:, None, :, :] - v_carry[:, :, None, :]
                    vc_src = v_carry[:, None, :, :].expand(bk, n, n, 3)

                    x_np = symlog(x_cur[..., 3:])  # 15D non-position state (rot6, lin_vel, ang_vel, aux)
                    x_src_np = x_np[:, None, :, :].expand(bk, n, n, STATE_DIM_S57 - 3)
                    x_tgt_np = x_np[:, :, None, :].expand(bk, n, n, STATE_DIM_S57 - 3)

                    a_src = a_s[:, None, :, :].expand(bk, n, n, ACT_DIM_NODE_S57)
                    hi = h_cur[:, :, None, :].expand(bk, n, n, self.width)
                    hj = h_cur[:, None, :, :].expand(bk, n, n, self.width)

                    e_in = torch.cat([
                        rel_p, u_p, rel_p_loc, r_cpa, r_cpa_loc, prox, prox_cpa,
                        rel_v, rel_v_loc, v_src, dist_v, closing, rel_vc, vc_src,
                        x_src_np, x_tgt_np, a_src, hi, hj, zi, zj, ri, rj, si_e, sj_e,
                        prior_g.unsqueeze(-1), de_ij,
                    ], dim=-1)

                    e_feat = self.edge_enc(e_in)
                    if self.training and self.dropout > 0.0:
                        e_feat = F.dropout(e_feat, p=self.dropout, training=True)
                    raw_logit = 10.0 * torch.tanh(self.edge_gate(e_feat).squeeze(-1) / 10.0)
                    # HARD STRUCTURAL ANTI-SHORTCUT MASK (`PROPRIO -> OBJ == 0.0`, `OBJ -> PROPRIO == 0.0`!)
                    if gate_warmup:
                        e_prob = 0.5 * struct_mask
                    else:
                        g_raw = sparse_edge_gate(raw_logit / max(float(gate_temp), 0.25), thresh=0.02, soft=gate_soft)
                        e_prob = g_raw * (g_raw > 1e-5).to(g_raw.dtype) * struct_mask
                    ep_accum = ep_accum + e_prob
                    ep_max = torch.maximum(ep_max, e_prob)
                    ep_count += 1

                    m_tot = self.base_msg(e_feat)
                    if self.use_delta_msg:
                        d_rp = (rel_p - prev_rel_p) if prev_rel_p is not None else torch.zeros_like(rel_p)
                        d_rv = (rel_v - prev_rel_v) if prev_rel_v is not None else torch.zeros_like(rel_v)
                        m_tot = m_tot + self.delta_msg(torch.cat([e_feat, d_rp, d_rv, dr_seg], dim=-1))
                    if self.use_switch_msg:
                        d_ep = (e_prob - prev_ep) if prev_ep is not None else torch.zeros_like(e_prob)
                        m_tot = m_tot + self.switch_msg(torch.cat([e_feat, e_prob.unsqueeze(-1), d_ep.unsqueeze(-1)], dim=-1))

                    prev_ep = e_prob
                    prev_rel_p = rel_p
                    prev_rel_v = rel_v

                    imp_in = torch.cat([
                        m_tot, rel_p, u_p, rel_p_loc, r_cpa, r_cpa_loc,
                        rel_v, rel_v_loc, v_src, rel_vc, vc_src, closing,
                    ], dim=-1)
                    d_imp_ij = (10.0 * sc_node_bn[:, :, None, :]) * torch.tanh(
                        self.edge_impulse_head(imp_in) / 10.0
                    ) * e_prob.unsqueeze(-1)
                    d_imp = d_imp_ij.sum(dim=-2) * dt_sub * movable

                    x_cur = torch.cat([
                        x_cur[..., 0:3] + d_imp[..., 0:3],
                        x_cur[..., 3:9] + d_imp[..., 3:9],
                        x_cur[..., 9:12] + d_imp[..., 9:12],
                        x_cur[..., 12:15] + d_imp[..., 12:15],
                        x_cur[..., 15:18] + d_imp[..., 15:18],
                    ], dim=-1) * movable + x_cur * (1.0 - movable)

                    m_agg = (m_tot * e_prob.unsqueeze(-1)).sum(dim=-2)
                    pro_n = pro_n + self.pro_msg_head(torch.cat([m_agg[:, 6], pro_n], dim=-1)) * (dt_sub / float(self.n_hops)) * has_pro_slot
                    h_next = self.h_norm(
                        h_cur + 0.35 * self.node_upd(torch.cat([h_cur, m_agg, symlog(_mask_obj_xy(x_cur, is_obj)), symlog(v_carry)], dim=-1)) * dt_sub
                    )
                    h_cur = h_next * valid.unsqueeze(-1)

            # Update persistent carried velocity across substeps (captures post-impact momentum on non-vel domains!)
            v_step = (x_cur[..., 0:3] - p_before) / dt_sub
            v_carry = (0.55 * v_carry + 0.45 * v_step) * movable
            a_prev_s = a_s

        # ---- Optional Exogenous Residual Injection (ONLY active when `exo_mode == 'neural'` and `exo_weight > 0`) ----
        if self.exo_mode == 'neural' and float(exo_weight) > 0.0 and u_exo_node is not None:
            ew = float(exo_weight)
            d_exo = self.neural_exo_head(torch.cat([u_exo_node, h_cur], dim=-1)) * (ew * 0.25) * movable
            x_cur = torch.cat([
                x_cur[..., 0:3] + d_exo[..., 0:3],
                x_cur[..., 3:9],
                x_cur[..., 9:12] + d_exo[..., 3:6],
                x_cur[..., 12:15] + d_exo[..., 6:9],
                x_cur[..., 15:18] + d_exo[..., 9:12],
            ], dim=-1) * movable + x_cur * (1.0 - movable)
            pro_n = pro_n + self.neural_exo_pro_head(torch.cat([u_exo_pro, h_cur[:, 6]], dim=-1)) * (ew * 0.25) * has_pro_slot

        r6_out = ortho_rot6(x_cur[..., 3:9])
        x_cur = torch.cat([x_cur[..., 0:3], r6_out, x_cur[..., 9:18]], dim=-1) * movable + x_cur * (1.0 - movable)

        ep_mean = ep_accum / float(max(1, ep_count))
        return x_cur, v_carry, pro_n, h_cur, ep_mean, ep_max, a_prev_s, prev_ep, prev_rel_p, prev_rel_v

    def rollout_from_cache(self, x_start, pro_start, a_node_seq, attr, valid, dom_id, cache,
                           gate_soft=0.25, gate_temp=0.50, gate_warmup=False, exo_weight=1.0, return_inv=False):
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
        slot_bn = self._slot_emb_bn(bk, n, x_cur.device)

        cache_bk = {k: _exp(v) for k, v in cache.items()}
        v_carry = cache_bk['v_carry_init']
        a_prev_last = cache_bk['a_last_init']
        h_cur = self._encode_nodes_local(x_cur, v_carry, pro_n, attr_bk, valid_bk, de_bn, slot_bn)
        a_flat = a_node_seq.reshape(bk, h_len, self.n_substeps, n, ACT_DIM_NODE_S57)

        poses, pros, eps, ep_maxs, invs = [], [], [], [], []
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
            # Decay exogenous residual gently over multi-step horizon `0.7^hi`
            ew_h = float(exo_weight) * (0.7 ** hi)
            x_cur, v_carry, pro_n, h_cur, ep_h, ep_mx_h, a_prev_last, prev_ep, prev_rp, prev_rv = self._step_one_block(
                x_cur, v_carry, pro_n, h_cur, a_flat[:, hi], a_prev_last, attr_bk, valid_bk, de_bn, slot_bn,
                sc_node_bn, cache_bk, gate_soft=gate_soft, gate_temp=gate_temp, gate_warmup=gate_warmup,
                exo_weight=ew_h, prev_ep_in=prev_ep, prev_rel_p=prev_rp, prev_rel_v=prev_rv,
            )
            # Note: `v_carry` is NEVER wiped by `cm_bk` — carried momentum persists across blocks!
            x_cur = x_cur * cm_bk + x_init_bk * (1.0 - cm_bk)
            poses.append(x_cur)
            pros.append(self.denorm_pro(pro_n, dom_bk))
            eps.append(ep_h)
            ep_maxs.append(ep_mx_h)
            if return_inv and self.use_inv_act:
                inv_in = torch.cat([symlog(x_prev_h), symlog(x_cur), h_cur, de_bn], dim=-1)
                invs.append(self.inv_act_head(inv_in))

        out = dict(
            pose=torch.stack(poses, dim=1).unflatten(0, (b, k_cnt)),
            proprio=torch.stack(pros, dim=1).unflatten(0, (b, k_cnt)),
            e_prob=torch.stack(eps, dim=1).unflatten(0, (b, k_cnt)),
            e_prob_max=torch.stack(ep_maxs, dim=1).unflatten(0, (b, k_cnt)),
            prior_g=cache['prior_g'],
            struct_mask=cache['struct_mask'],
        )
        if return_inv and self.use_inv_act:
            out['inv_act'] = torch.stack(invs, dim=1).unflatten(0, (b, k_cnt))
        return out

    def forward_batch(self, batch, gate_soft=0.25, gate_temp=0.50, gate_warmup=False, exo_weight=1.0, return_inv=True):
        attr, valid = extract_attr_s57(batch)
        cache = self.abduct_cached(
            batch['ent_hist'], batch['pro_hist'], batch['act_hist_node'],
            attr, valid, batch['domain_id'], prev_mem=None, hist_valid=batch['hist_valid'],
        )
        return self.rollout_from_cache(
            batch['ent_hist'][:, 2], batch['pro_hist'][:, 2], batch['a_node_seq'],
            attr, valid, batch['domain_id'], cache,
            gate_soft=gate_soft, gate_temp=gate_temp, gate_warmup=gate_warmup, exo_weight=exo_weight, return_inv=return_inv,
        )


def compute_whatif_v82_loss(model, batch, step=0, total_steps=5000, tf_h_indices=None, return_parts=False):
    """Stage 58 Generic 3D-Focused Counterfactual + Teacher-Forced 1-Block Loss (`ZERO hold_still!`)."""
    gate_warmup = bool(step > 0 and step <= 250)
    gate_soft = max(0.25, 1.0 - max(0.0, (step - 600.0) / max(1.0, total_steps - 600.0)) * 0.75)
    gate_temp = max(0.50, 1.0 - max(0.0, (step - 500.0) / max(1.0, total_steps - 500.0)) * 0.50)
    exo_w = 1.0 if model.exo_mode == 'neural' else 0.0
    out = model.forward_batch(
        batch, gate_soft=gate_soft, gate_temp=gate_temp, gate_warmup=gate_warmup, exo_weight=exo_w, return_inv=True,
    )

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
    sc_eff_ctrl = model.scale_eff_ctrl[dom_id][:, None, None, None, :]
    sc_eff_dyn = model.scale_eff_dyn[dom_id][:, None, None, None, :]
    cm_ctrl = model.ch_mask_ctrl[dom_id][:, None, None, None, :]
    cm_dyn = model.ch_mask_dyn[dom_id][:, None, None, None, :]
    pro_sd = model.pro_std[dom_id][:, None, None, :]

    hw = pose_pred.new_tensor([1.6, 1.2, 1.2, 1.35, 1.6])[None, None, :, None, None]
    # Primary 3D pos (`3.0`) + gently restored rot6 (`1.2`) & lin_vel (`1.0`) for balanced full-state accuracy
    cw = pose_pred.new_tensor([3.0] * 3 + [1.2] * 6 + [1.0] * 3 + [0.40] * 3 + [0.25] * 3)[None, None, None, None, :]

    def _dom_weighted_mean(val_t, wt_t, dom_vec=dom_id):
        dims = tuple(range(1, val_t.ndim))
        num_b = (val_t * wt_t).sum(dim=dims)
        den_b = wt_t.sum(dim=dims)
        terms = []
        for dv in dom_vec.unique():
            sel = (dom_vec == dv)
            ds = den_b[sel].sum()
            if float(ds.item()) > 1e-6:
                terms.append(num_b[sel].sum() / ds)
        return torch.stack(terms).mean() if terms else (num_b.sum() / den_b.sum().clamp_min(1.0))

    err_abs = pose_pred - pose_true
    w_ee = is_ee[:, None, None, :, None] * hw * cw * cm_ctrl
    w_obj = is_obj[:, None, None, :, None] * hw * cw * cm_dyn

    l_state_ctrl = _dom_weighted_mean(_robust_sq_vec(err_abs / sc_ctrl, beta=2.5), w_ee)
    l_state_dyn = _dom_weighted_mean(_robust_sq_vec(err_abs / sc_dyn, beta=2.5), w_obj)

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

    w_pos_eff_obj = is_obj[:, None, None, :, None] * (1.0 + 5.0 * pair_moved) * hw * cm_dyn[..., :3]
    l_pos_eff_dyn = _dom_weighted_mean(_robust_sq_vec(d_err[..., :3] / sc_eff_dyn[..., :3], beta=2.5), w_pos_eff_obj)

    w_rot_obj = is_obj[:, None, None, :, None] * (1.0 + 4.0 * pair_moved) * hw * cm_dyn[..., 3:9]
    l_rot_eff_dyn = _dom_weighted_mean(_robust_sq_vec(d_err[..., 3:9] / sc_eff_dyn[..., 3:9], beta=2.5), w_rot_obj)

    dp_pro_err = (pro_pred[:, pa] - pro_pred[:, pb]) - (pro_true[:, pa] - pro_true[:, pb])
    l_eff_pro = (_robust_sq_vec(dp_pro_err / pro_sd, beta=2.5) * w_pro).sum() / (w_pro.sum() * PROPRIO_DIM_S57).clamp_min(1.0)

    # ---- Upgrade 5: Teacher-Forced 1-Block Supervision on Intermediate Blocks `h_tf in {1, 2, 3, 4}` (SAME DATA!) ----
    # Samples 2 branches per root (`B*2` instead of `B*4`, alternating `(0,1)` / `(2,3)` by step!) -> fast & unbiased!
    l_tf_dyn = pose_pred.new_zeros(())
    l_tf_ctrl = pose_pred.new_zeros(())
    if tf_h_indices:
        attr_b, valid_b = extract_attr_s57(batch)
        b_sz = dom_id.size(0)
        ks_tf = [0, 1] if (int(step) % 2 == 0) else [2, 3]
        k_sub = len(ks_tf)
        tf_terms_d, tf_terms_c = [], []
        for h_tf in tf_h_indices:
            h_tf = int(h_tf)
            assert 1 <= h_tf <= 4
            xh_list, ph_list, ah_list = [], [], []
            for off in (h_tf - 3, h_tf - 2, h_tf - 1):
                if off < 0:
                    idx_h = 3 + off
                    xh_list.append(batch['ent_hist'][:, idx_h:idx_h + 1].expand(-1, k_sub, -1, -1))
                    ph_list.append(batch['pro_hist'][:, idx_h:idx_h + 1].expand(-1, k_sub, -1))
                else:
                    xh_list.append(pose_true[:, ks_tf, off])
                    ph_list.append(pro_true[:, ks_tf, off])
            for off_a in (h_tf - 2, h_tf - 1):
                if off_a < 0:
                    idx_a = 2 + off_a
                    ah_list.append(batch['act_hist_node'][:, idx_a:idx_a + 1].expand(-1, k_sub, -1, -1, -1))
                else:
                    ah_list.append(batch['a_node_seq'][:, ks_tf, off_a])

            xh_tf = torch.stack(xh_list, dim=2).reshape(b_sz * k_sub, 3, N_SLOTS_S57, STATE_DIM_S57)
            ph_tf = torch.stack(ph_list, dim=2).reshape(b_sz * k_sub, 3, PROPRIO_DIM_S57)
            ah_tf = torch.stack(ah_list, dim=2).reshape(b_sz * k_sub, 2, BLOCK_STEPS_S57, N_SLOTS_S57, ACT_DIM_NODE_S57)
            hv_tf = torch.ones((b_sz * k_sub, 3), device=dom_id.device, dtype=pose_pred.dtype)
            if h_tf == 1:
                hv_tf[:, 0] = batch['hist_valid'][:, 1:2].expand(-1, k_sub).reshape(-1)

            attr_tf = attr_b[:, None].expand(-1, k_sub, -1, -1).reshape(b_sz * k_sub, N_SLOTS_S57, -1)
            valid_tf = valid_b[:, None].expand(-1, k_sub, -1).reshape(b_sz * k_sub, N_SLOTS_S57)
            dom_tf = dom_id[:, None].expand(-1, k_sub).reshape(b_sz * k_sub)
            a_next_tf = batch['a_node_seq'][:, ks_tf, h_tf:h_tf + 1].reshape(b_sz * k_sub, 1, 1, BLOCK_STEPS_S57, N_SLOTS_S57, ACT_DIM_NODE_S57)

            cache_tf = model.abduct_cached(xh_tf, ph_tf, ah_tf, attr_tf, valid_tf, dom_tf, prev_mem=None, hist_valid=hv_tf)
            out_tf = model.rollout_from_cache(
                xh_tf[:, 2], ph_tf[:, 2], a_next_tf, attr_tf, valid_tf, dom_tf, cache_tf,
                gate_soft=gate_soft, gate_temp=gate_temp, gate_warmup=gate_warmup, exo_weight=exo_w, return_inv=False,
            )
            p_hat_tf = out_tf['pose'][:, 0, 0].unflatten(0, (b_sz, k_sub))
            p_tru_tf = pose_true[:, ks_tf, h_tf]
            p_prev_tf = xh_tf[:, 2].unflatten(0, (b_sz, k_sub))
            err_tf = p_hat_tf - p_tru_tf
            mv_tf = ((p_tru_tf[..., :3] - p_prev_tf[..., :3]).norm(dim=-1, keepdim=True) > 0.015).float()

            w_d_tf = is_obj[:, None, :, None] * (1.0 + 3.5 * mv_tf) * cw[:, 0] * cm_dyn[:, 0]
            w_c_tf = is_ee[:, None, :, None] * cw[:, 0] * cm_ctrl[:, 0]
            tf_terms_d.append(_dom_weighted_mean(_robust_sq_vec(err_tf / sc_dyn[:, 0], beta=2.5), w_d_tf))
            tf_terms_c.append(_dom_weighted_mean(_robust_sq_vec(err_tf / sc_ctrl[:, 0], beta=2.5), w_c_tf))
        l_tf_dyn = torch.stack(tf_terms_d).mean()
        l_tf_ctrl = torch.stack(tf_terms_c).mean()

    if model.use_graph:
        sm_sum = struct_mask.sum().clamp_min(1.0)
        mean_ep = (ep * struct_mask[:, None, None]).sum() / (ep.size(1) * ep.size(2) * sm_sum)
        mean_gp = (prior_g * struct_mask).sum() / sm_sum
        # Mild binary commitment regularizer encourages crisp ~0 / ~1 contact gates without starving contact magnitude
        bin_ent = ((ep * (1.0 - ep)) * struct_mask[:, None, None]).sum() / (ep.size(1) * ep.size(2) * sm_sum)
        sp_ramp = min(1.0, max(0.0, (step - 800.0) / 800.0))
        l_sparse = (
            sp_ramp * 0.020 * (F.relu(mean_ep - 0.18) + F.relu(mean_gp - 0.18))
            + sp_ramp * 0.004 * bin_ent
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
        + 1.2 * l_rot_eff_dyn
        + 0.6 * l_eff_pro
        + 2.0 * l_tf_dyn
        + 0.8 * l_tf_ctrl
        + l_sparse
        + 0.05 * l_inv
    )
    if return_parts:
        return loss, dict(
            l_state_ctrl=l_state_ctrl, l_state_dyn=l_state_dyn, l_pos_disp_dyn=l_pos_disp_dyn,
            l_pro=l_pro, l_eff_ctrl=l_eff_ctrl, l_eff_dyn=l_eff_dyn, l_pos_eff_dyn=l_pos_eff_dyn,
            l_rot_eff_dyn=l_rot_eff_dyn, l_eff_pro=l_eff_pro, l_tf_dyn=l_tf_dyn, l_tf_ctrl=l_tf_ctrl,
            l_sparse=l_sparse, l_inv=l_inv,
        )
    return loss


__all__ = [
    'PureNeuralSCMWhatIfV82',
    'build_kinematic_graph_mask',
    'compute_whatif_v82_loss',
]
