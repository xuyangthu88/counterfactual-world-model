"""Stage 61: Pure-Neural SE(2)-Equivariant Disjoint Pure-Graph SCM (`WhatIf-v8.5`).

100% Universal Neural Pure-Graph Architecture (ZERO rigid-body hardcoding, ZERO benchmark tricks):
  1. Decoupled Robot Kinematic Subsystem (`Phase A` + `Stage B1 M_kin`: `PROPRIO <-> EE`, `EE <-> EE`, ZERO `OBJ`):
     - Separate kinematic latent `h_kin` isolated from noisy `M_contact` hidden updates.
     - Uncompressed standardized proprio (`pro_n.clamp(-10, 10)`, no `symlog` distortion) + full-range
       learned retention `sigmoid(proprio_ret) in (0, 1)` & `sigmoid(self_vel_damp) in (0, 1)` so high-frequency
       joint velocities can reverse cleanly within a 5-substep block.
     - Straight-through gradient damping (`0.20`) on `EE` pose entering `M_contact` + damped `OBJ->EE` reaction
       (`0.35`) so 15x passive-object collision gradients never degrade robot kinematics.
  2. Exact SE(2)-Equivariant Gravity-Aligned Contact Subgraph (`Stage B2 M_contact`: `EE<->OBJ`, `OBJ<->OBJ`,
     `STATIC->{EE,OBJ}`, STRICTLY ZERO `PROPRIO` & ZERO `slot_emb` on passive `OBJ` and `M_contact`):
     - Canonical edge-local gravity-aligned orthonormal basis `Q_ij = [e_r, e_t, e_z] in SO(3)` constructed from
       horizontal relative displacement (with velocity fallback when `||r_xy|| < 1e-4`).
     - ALL geometric edge features, object node features, contact latent `h_con`, and contact abduction `z_phys_con`
       are strictly SE(2)-invariant (body-frame velocities, gravity alignment `R^T e_z`, dual AABB surface
       clearances/normals in `Q_ij`, relative orientation `Q_ij^T R_i`, `Q_ij^T R_j`, `R_i^T R_j`).
     - Equivariant impulse decoding: `d_world = Q_ij @ d_q + R_i @ d_loc`, PLUS equivariant 3D rotation Lie
       tangent step `R_new = ortho(R_i + [d_theta]_x R_i)`!
     - Exact SE(2) yaw equivariance AND exact multi-object slot permutation equivariance!
  3. Domain-Balanced Sparsity Regularization + Quadratic-Aligned `huber_beta=5.0` Loss:
     - Computes contact edge sparsity per domain before averaging, preventing multi-effector graphs (e.g., 3-finger
       `CausalWorld`) from being penalized 3-4x harder than 1-effector graphs.
  4. Exact Single-Factor Exogenous Parity (`full` vs `no_exo` differ ONLY in 16 `neural_exo_*` keys instantiated LAST;
     `OBJ` exogenous correction is also SE(2)-equivariant in object body frame!).
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from whatif.stage57.official_envs_s57 import (
    ACT_DIM_NODE_S57,
    BLOCK_STEPS_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    ROLE_DIM_S57,
    STATE_DIM_S57,
)
from whatif.stage57.whatif_v8_s57 import (
    _MLP,
    extract_attr_s57,
    ortho_rot6,
    rot6_to_mat,
    sparse_edge_gate,
    symlog,
    world_to_local,
)
from whatif.stage60.whatif_v84_s60 import (
    _dual_part_surface_clearance,
    _local_to_world_nodes,
    _robust_sq_vec,
    build_kinematic_and_contact_masks_s60,
)


def _se2_edge_basis(rel_p, rel_v):
    """Build exact gravity-aligned horizontal orthonormal edge basis `(er_x, er_y)` in XY plane.

    `Q_ij = [e_r, e_t, e_z]` where `e_r = (er_x, er_y, 0)`, `e_t = (-er_y, er_x, 0)`, `e_z = (0, 0, 1)`.
    When `||rel_p_xy|| < 1e-4` (collinear vertical pair), smoothly falls back to `rel_v_xy` direction
    so horizontal friction / impulse stays SE(2)-equivariant even directly over the origin!
    """
    rx, ry = rel_p[..., 0], rel_p[..., 1]
    rn = (rx * rx + ry * ry).add(1e-12).sqrt()
    vx, vy = rel_v[..., 0], rel_v[..., 1]
    vn = (vx * vx + vy * vy).add(1e-12).sqrt()

    use_p = (rn > 1e-4)
    use_v = (~use_p) & (vn > 1e-4)
    er_x = torch.where(use_p, rx / rn, torch.where(use_v, vx / vn, torch.ones_like(rx)))
    er_y = torch.where(use_p, ry / rn, torch.where(use_v, vy / vn, torch.zeros_like(ry)))
    return er_x, er_y


def _world_to_se2(v, er_x, er_y):
    """Rotate world-frame 3-vector `v (..., 3)` into edge frame `Q_ij^T v`."""
    vr = er_x * v[..., 0] + er_y * v[..., 1]
    vt = -er_y * v[..., 0] + er_x * v[..., 1]
    vz = v[..., 2]
    return torch.stack([vr, vt, vz], dim=-1)


def _se2_to_world(u, er_x, er_y):
    """Rotate edge-frame 3-vector `u (..., 3)` back into world frame `Q_ij u`."""
    wx = er_x * u[..., 0] - er_y * u[..., 1]
    wy = er_y * u[..., 0] + er_x * u[..., 1]
    wz = u[..., 2]
    return torch.stack([wx, wy, wz], dim=-1)


def _rotmat_to_se2_6d(R, er_x, er_y):
    """Compute first two columns of `Q_ij^T R` (6D SE(2)-invariant orientation in edge frame)."""
    c0 = _world_to_se2(R[..., :, 0], er_x, er_y)
    c1 = _world_to_se2(R[..., :, 1], er_x, er_y)
    return torch.cat([c0, c1], dim=-1)


def _world_vec_to_body(R, v):
    """Project world 3-vector `v (..., 3)` into body frame `R^T v`."""
    # R: (..., 3, 3), v: (..., 3) -> (R^T v)_a = sum_b R_{b,a} v_b
    return torch.einsum('...ba,...b->...a', R, v)


def _body_vec_to_world(R, v_loc):
    """Rotate body-frame 3-vector `v_loc (..., 3)` into world frame `R v_loc`."""
    return torch.einsum('...ab,...b->...a', R, v_loc)


def _equiv_softclip(v, limit):
    """Exact SO(3)/SE(2)-equivariant norm-preserving smooth saturation."""
    lim = float(limit)
    nrm = (v * v).sum(dim=-1, keepdim=True).add(1e-10).sqrt()
    return v * (lim * torch.tanh(nrm / lim) / nrm)


def _iso_xy_scale(sc3):
    """Isotropic horizontal scale `(sqrt(0.5*(sx^2+sy^2)), sqrt(0.5*(sx^2+sy^2)), sz)` preserving exact SE(2)."""
    sxy = ((sc3[..., 0:1] * sc3[..., 0:1] + sc3[..., 1:2] * sc3[..., 1:2]) * 0.5).clamp_min(1e-12).sqrt()
    return torch.cat([sxy, sxy, sc3[..., 2:3]], dim=-1)


def _apply_equivariant_rot_step(R_cur, d_theta, max_rad=1.2):
    """Apply smooth SE(3)/SE(2)-equivariant Lie tangent rotation update `ortho(R + [d_theta]_x R)` -> rot6."""
    ang = (d_theta * d_theta).sum(dim=-1, keepdim=True).add(1e-10).sqrt()
    scale = (float(max_rad) * torch.tanh(ang / float(max_rad))) / ang
    w = d_theta * scale  # (..., 3)
    # Column c of [w]_x R is w x R[..., :, c]
    c0 = R_cur[..., :, 0]
    c1 = R_cur[..., :, 1]
    c0_new = c0 + torch.cross(w, c0, dim=-1)
    c1_new = c1 + torch.cross(w, c1, dim=-1)
    return ortho_rot6(torch.cat([c0_new, c1_new], dim=-1))


def _se2_invariant_node_state(x, v_carry, is_obj):
    """Build strictly SE(2)-invariant local node kinematics `(15D)` for contact subgraph (`OBJ` & `EE` & `STATIC`):
    `[z(1), g_loc(3), v_body(3), w_body(3), v_carry_body(3), speed_scalars(2), aux(3)]` -> 18D invariant vector!
    Note: for `EE` nodes with identity `R=I`, we avoid leaking raw world XY velocity directions by using
    horizontal speed magnitude + vertical velocity (`||v_xy||, v_z`) rather than `(v_x, v_y)`!
    """
    R = rot6_to_mat(ortho_rot6(x[..., 3:9]))
    g_loc = R[..., 2, :]  # R^T e_z (3D, SE(2)-invariant for ANY rotated body!)
    z = x[..., 2:3]
    v_lin = x[..., 9:12]
    v_ang = x[..., 12:15]
    aux = x[..., 15:18]

    # For OBJ (true body orientation R_i): exact body-frame velocities R_i^T v (100% SE(2)-invariant!)
    v_b = _world_vec_to_body(R, v_lin)
    w_b = _world_vec_to_body(R, v_ang)
    vc_b = _world_vec_to_body(R, v_carry)

    # For non-OBJ (EE / STATIC whose R may be fixed world I): replace world XY with yaw-invariant speed magnitudes!
    v_xy_mag = (v_lin[..., 0:2].pow(2).sum(dim=-1, keepdim=True) + 1e-8).sqrt()
    w_xy_mag = (v_ang[..., 0:2].pow(2).sum(dim=-1, keepdim=True) + 1e-8).sqrt()
    vc_xy_mag = (v_carry[..., 0:2].pow(2).sum(dim=-1, keepdim=True) + 1e-8).sqrt()
    zero1 = torch.zeros_like(z)

    v_non = torch.cat([v_xy_mag, zero1, v_lin[..., 2:3]], dim=-1)
    w_non = torch.cat([w_xy_mag, zero1, v_ang[..., 2:3]], dim=-1)
    vc_non = torch.cat([vc_xy_mag, zero1, v_carry[..., 2:3]], dim=-1)

    v_inv = is_obj * v_b + (1.0 - is_obj) * v_non
    w_inv = is_obj * w_b + (1.0 - is_obj) * w_non
    vc_inv = is_obj * vc_b + (1.0 - is_obj) * vc_non

    return torch.cat([
        symlog(z), g_loc, symlog(v_inv), symlog(w_inv), symlog(vc_inv),
        symlog(v_xy_mag), symlog(vc_xy_mag), symlog(aux),
    ], dim=-1)  # 1 + 3 + 3 + 3 + 3 + 2 + 3 = 18D strictly SE(2)-invariant!


class PureNeuralSCMWhatIfV85(nn.Module):
    """Stage 61 SE(2)-Equivariant Disjoint Pure-Graph Causal World Model (`WhatIf-v8.5`)."""

    def __init__(
        self,
        arch_ver='v8.5',
        n_domains=8,
        width=192,
        edge_dim=192,
        kin_hid=224,
        con_dim=64,
        z_phys_dim=16,
        dom_dim=16,
        slot_dim=16,
        n_hops=1,
        substep_clip=4.5,
        dropout=0.05,
        contact_dropout=0.20,
        state_noise=0.008,
        exo_mode='neural',
        use_graph=True,
        use_delta_msg=True,
        use_switch_msg=True,
        use_recurrent_mem=True,
        use_inv_act=True,
    ):
        super().__init__()
        self.arch_ver = str(arch_ver)
        self.n_domains = int(n_domains)
        self.width = int(width)
        self.edge_dim = int(edge_dim)
        self.kin_hid = int(kin_hid)
        self.con_dim = int(con_dim)
        self.z_phys_dim = int(z_phys_dim)
        self.dom_dim = int(dom_dim)
        self.slot_dim = int(slot_dim)
        self.n_substeps = BLOCK_STEPS_S57
        self.n_hops = int(n_hops)
        self.substep_clip = float(substep_clip)
        self.dropout = float(dropout)
        self.contact_dropout = float(contact_dropout)
        self.state_noise = float(state_noise)
        self.exo_mode = str(exo_mode)
        self.use_graph = bool(use_graph)
        self.use_delta_msg = bool(use_delta_msg and use_graph)
        self.use_switch_msg = bool(use_switch_msg and use_graph)
        self.use_recurrent_mem = bool(use_recurrent_mem)
        self.use_inv_act = bool(use_inv_act)

        # Normalization buffers (fit strictly on train split)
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
        attr_dim = ROLE_DIM_S57 + 12  # 16D

        # 1a. Kinematic Node Encoders (full native world state for robot `EE` & uncompressed z-scored `PROPRIO`)
        self.kin_node_enc = _MLP(STATE_DIM_S57 + 3 + 3 + attr_dim + slot_dim + dom_dim, width * 2, width, depth=2)
        self.proprio_enc = _MLP(PROPRIO_DIM_S57 + dom_dim, kin_hid * 2, width, depth=2)

        # 1b. Strictly SE(2)-Invariant Contact Node Encoder (`OBJ` + `EE` + `STATIC`, ZERO world XY/yaw, ZERO slot_emb!)
        self.con_node_enc = _MLP(18 + attr_dim + dom_dim, con_dim * 2, con_dim, depth=2)

        # 2a. Kinematic Abduction & Recurrent Physical Memory (for robot `EE` / `PROPRIO` dynamics)
        abd_kin_in = STATE_DIM_S57 * 3 + ACT_DIM_NODE_S57 * 3 + PROPRIO_DIM_S57 * 2 + attr_dim + slot_dim + dom_dim + width
        self.abd_kin_enc = _MLP(abd_kin_in, width * 2, width, depth=2)
        if self.use_recurrent_mem:
            self.mem_kin_gru = nn.GRUCell(width, width)
        self.z_kin_head = _MLP(width, width, z_phys_dim, depth=2, layernorm=False)

        # 2b. Strictly SE(2)-Invariant Contact Physical Abduction (for `OBJ` & `M_contact`, ZERO world XY/yaw, ZERO slot_emb!)
        abd_con_in = 18 * 3 + 3 + attr_dim + dom_dim + con_dim  # 3 invariant frames + 3 action norms + attr + dom + h_con
        self.abd_con_enc = _MLP(abd_con_in, con_dim * 2, con_dim, depth=2)
        if self.use_recurrent_mem:
            self.mem_con_gru = nn.GRUCell(con_dim, con_dim)
        self.z_con_head = _MLP(con_dim, con_dim, z_phys_dim, depth=2, layernorm=False)

        if self.use_graph:
            # SE(2)-invariant prior contact graph head (takes edge-frame `r_q, v_q` + invariant `h_con`!)
            pg_in = con_dim * 2 + 3 + 3 + 1 + 1 + 1 + ROLE_DIM_S57 * 2 + dom_dim
            self.prior_graph_head = _MLP(pg_in, edge_dim, 1, depth=2, layernorm=False)
            nn.init.constant_(self.prior_graph_head.net[-1].bias, -0.5)

        # 3. Clean Decoupled Self-Dynamics:
        #    3a. Robot `EE` self-dynamics (world-frame pose + action + `h_kin`)
        ee_self_in = STATE_DIM_S57 + 3 + 3 + ACT_DIM_NODE_S57 * 2 + attr_dim + slot_dim + width + z_phys_dim + dom_dim
        self.ee_self_hid = _MLP(ee_self_in, kin_hid * 2, width, depth=3)
        self.ee_self_delta = nn.Linear(width, STATE_DIM_S57)
        self.ee_vel_damp = nn.Linear(width, 6)
        nn.init.normal_(self.ee_self_delta.weight, std=1e-2)
        nn.init.zeros_(self.ee_self_delta.bias)
        nn.init.zeros_(self.ee_vel_damp.weight)
        nn.init.constant_(self.ee_vel_damp.bias, 1.5)

        #    3b. Passive `OBJ` SE(2)-Equivariant self-dynamics (gravity/inertia/friction in body frame!)
        obj_self_in = 18 + attr_dim + con_dim + z_phys_dim + dom_dim
        self.obj_self_hid = _MLP(obj_self_in, con_dim * 2, con_dim, depth=2)
        self.obj_self_delta_loc = nn.Linear(con_dim, 15)  # dp_loc(3), dtheta_loc(3), dv_loc(3), dw_loc(3), daux(3)
        self.obj_vel_damp = nn.Linear(con_dim, 6)
        nn.init.normal_(self.obj_self_delta_loc.weight, std=1e-2)
        nn.init.zeros_(self.obj_self_delta_loc.bias)
        nn.init.zeros_(self.obj_vel_damp.weight)
        nn.init.constant_(self.obj_vel_damp.bias, 1.5)

        #    3c. Uncompressed High-Capacity Proprio Self-Dynamics (`ret_pro` free in `(0, 1)`, no `symlog`!)
        pro_self_in = PROPRIO_DIM_S57 + ACT_DIM_NODE_S57 * 2 + width + z_phys_dim + dom_dim
        self.proprio_self_hid = _MLP(pro_self_in, kin_hid * 2, width, depth=3)
        self.proprio_self_delta = nn.Linear(width, PROPRIO_DIM_S57)
        self.proprio_ret = nn.Linear(width, PROPRIO_DIM_S57)
        nn.init.normal_(self.proprio_self_delta.weight, std=1e-2)
        nn.init.zeros_(self.proprio_self_delta.bias)
        nn.init.zeros_(self.proprio_ret.weight)
        nn.init.constant_(self.proprio_ret.bias, 1.0)  # init sigmoid ~0.73, free to drop to ~0 for fast velocity flips!

        # 4. Sequential Disjoint Pure-Graph Propagation:
        if self.use_graph:
            # Stage B1: Unchoked High-Capacity Robot Kinematic Subgraph (`M_kin`: `PROPRIO <-> EE`, `EE <-> EE`, ZERO OBJ!)
            kin_in = (
                3 + 3 + 3                 # rel_p, rel_v, rel_vc
                + STATE_DIM_S57 * 2       # x_src_symlog, x_tgt_symlog
                + ACT_DIM_NODE_S57 * 2    # a_src, a_tgt
                + PROPRIO_DIM_S57         # uncompressed clamped pro_n * is_pro_j
                + width * 2               # hi_kin, hj_kin
                + z_phys_dim * 2          # zi_kin, zj_kin
                + ROLE_DIM_S57 * 2        # ri, rj
                + slot_dim * 2            # slot_i, slot_j
                + dom_dim                 # dom_emb
            )
            self.kin_edge_enc = _MLP(kin_in, kin_hid * 2, kin_hid, depth=3)
            self.kin_edge_gate = nn.Linear(kin_hid, 1)
            nn.init.constant_(self.kin_edge_gate.bias, 1.5)
            self.kin_impulse_head = _MLP(kin_hid + 3 + 3 + ACT_DIM_NODE_S57, kin_hid, STATE_DIM_S57, depth=2, layernorm=False)
            nn.init.normal_(self.kin_impulse_head.net[-1].weight, std=1e-2)
            nn.init.zeros_(self.kin_impulse_head.net[-1].bias)
            self.kin_node_upd = _MLP(width + kin_hid, width * 2, width, depth=2)
            self.pro_msg_head = _MLP(kin_hid + PROPRIO_DIM_S57, kin_hid * 2, PROPRIO_DIM_S57, depth=2, layernorm=False)
            nn.init.normal_(self.pro_msg_head.net[-1].weight, std=1e-2)
            nn.init.zeros_(self.pro_msg_head.net[-1].bias)
            self.h_kin_norm = nn.LayerNorm(width)
            # Strictly SE(2)-invariant & zero-shortcut `PROPRIO --(M_kin)--> EE` bridge (activated ONLY on EE with M_kin edge!)
            self.pro_to_ee_con = _MLP(PROPRIO_DIM_S57 + dom_dim, 128, con_dim, depth=2)

            # Stage B2: Exact SE(2)-Equivariant Sparse Contact Subgraph (`M_contact`, ZERO PROPRIO & ZERO slot_emb!)
            # Every vector in `e_in` is expressed in edge frame `Q_ij` or body frames `R_i / R_j`!
            e_in = (
                3 + 3 + 3             # rel_p_q(3), u_p_q(3), rel_p_loc_i(3)
                + 3 + 3               # r_cpa_q(3), r_cpa_loc_i(3)
                + 6 + 6               # prox(6), prox_cpa(6)
                + 1 + 3 + 4           # gap_i(1), u_i_q(3), prox_i(4)
                + 1 + 3 + 4           # gap_j(1), u_j_q(3), prox_j(4)
                + 1 + 3 + 4           # gap_ci(1), u_ci_q(3), prox_ci(4)
                + 1 + 3 + 4           # gap_cj(1), u_cj_q(3), prox_cj(4)
                + 2                   # gap_min(1), gap_cpa_min(1)
                + 6 + 6 + 6           # R_i_in_q(6), R_j_in_q(6), R_rel_6(6)
                + 3 + 3               # g_loc_i(3), g_loc_j(3)
                + 3 + 3 + 3 + 3 + 3 + 1 + 1  # rel_v_q(3), rel_v_loc_i(3), v_src_q(3), v_tgt_q(3), d_kin_p_q(3), dist_v(1), closing(1)
                + 3 + 3 + 3           # symlog native linear vel: vlin_src_q(3), vlin_tgt_q(3), rel_vlin_q(3)
                + 3 + 3 + 3 + 3       # w_src_q(3), w_tgt_q(3), rel_vc_q(3), vc_src_q(3)
                + 2 + 6 + 1           # z_i, z_j(2), aux_src(3), aux_tgt(3), a_src_norm(1)
                + con_dim * 2         # hi_con, hj_con
                + z_phys_dim * 2      # zi_con, zj_con
                + ROLE_DIM_S57 * 2    # ri, rj
                + 1                   # prior_g(1)
                + dom_dim             # dom_emb
            )
            self.edge_enc = _MLP(e_in, edge_dim, con_dim, depth=2)
            self.edge_gate = nn.Linear(con_dim, 1)
            nn.init.constant_(self.edge_gate.bias, 0.0)

            self.base_msg = _MLP(con_dim, con_dim, con_dim, depth=2)
            if self.use_delta_msg:
                # Edge-frame temporal differences `(d_rp_q, d_rv_q, dr_seg_q)` -> SE(2)-invariant!
                self.delta_msg = _MLP(con_dim + 3 + 3 + 3, con_dim, con_dim, depth=2)
            if self.use_switch_msg:
                self.switch_msg = _MLP(con_dim + 2, con_dim, con_dim, depth=2)

            # Equivariant Impulse Heads (edge-frame `Q_ij` + body-frame `R_i`!)
            imp_in = con_dim + 3 + 3 + 3 + 3 + 3 + 3 + 3 + 3 + 3 + 3 + 3 + 9 + 1 + 3 + 3 + 3 + 3 + 4
            self.edge_imp_q_head = _MLP(imp_in, edge_dim, 15, depth=2, layernorm=False)  # dp_q(3), dtheta_q(3), dv_q(3), dw_q(3), daux(3)
            self.edge_imp_loc_head = _MLP(imp_in, edge_dim, 12, depth=2, layernorm=False)  # dp_loc(3), dtheta_loc(3), dv_loc(3), dw_loc(3)
            nn.init.normal_(self.edge_imp_q_head.net[-1].weight, std=1e-2)
            nn.init.zeros_(self.edge_imp_q_head.net[-1].bias)
            nn.init.normal_(self.edge_imp_loc_head.net[-1].weight, std=1e-2)
            nn.init.zeros_(self.edge_imp_loc_head.net[-1].bias)

            self.con_node_upd = _MLP(con_dim * 2 + 18, con_dim * 2, con_dim, depth=2)
            self.h_con_norm = nn.LayerNorm(con_dim)

        # 5. Optional Inverse-Dynamics Auxiliary Head (on actuated robot nodes)
        if self.use_inv_act:
            self.inv_act_head = _MLP(STATE_DIM_S57 * 2 + width + dom_dim, width * 2, ACT_DIM_NODE_S57 - 1, depth=2, layernorm=False)

        # 6. STRICT Single-Factor Exogenous Residual Modules instantiated LAST!
        if self.exo_mode == 'neural':
            self._init_neural_exo_modules(width, con_dim, z_phys_dim, dom_dim)
        self._compiled_substep_fn = None

    def enable_compiled_substep(self):
        """Compile a SINGLE substep (`1/5` graph size, static shapes `bk=256/128`) for ~6x faster training."""
        self._compiled_substep_fn = torch.compile(self._one_substep, mode='default', dynamic=False, fullgraph=False)

    def _init_neural_exo_modules(self, width, con_dim, z_phys_dim, dom_dim):
        # Strictly causal past-history SE(2)-invariant exogenous abduction (ZERO future leakage, identical to v8.4!)
        exo_in = 18 + 18 + con_dim + z_phys_dim + dom_dim
        self.neural_exo_enc = _MLP(exo_in, width, z_phys_dim, depth=2)
        self.neural_exo_pro_enc = _MLP(PROPRIO_DIM_S57 * 2 + width + dom_dim, width, z_phys_dim, depth=2)
        self.neural_exo_head = nn.Linear(z_phys_dim + con_dim, 12)  # dp(3), dtheta(3), dv(3), dw(3)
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
        return ((pro - mu) / sd).clamp(-12.0, 12.0)

    def denorm_pro(self, pro_n, dom_id):
        mu = self.pro_mean[dom_id]
        sd = self.pro_std[dom_id]
        while mu.ndim < pro_n.ndim:
            mu = mu.unsqueeze(-2)
            sd = sd.unsqueeze(-2)
        return pro_n * sd + mu

    def _slot_emb_bn(self, b, n, dev):
        return self.slot_emb(torch.arange(n, device=dev))[None, :, :].expand(b, n, -1)

    def _encode_kin_nodes(self, x, v_carry, pro_n, attr, valid, dom_emb_bn, slot_bn):
        is_obj = attr[..., 0:1]
        is_pro = attr[..., 3:4]
        # Mask OBJ world XY in kinematic encoder too (though OBJ is strictly masked out of M_kin!)
        R_n = rot6_to_mat(ortho_rot6(x[..., 3:9]))
        g_loc = R_n[..., 2, :]
        x_in = torch.cat([x[..., 0:2] * (1.0 - is_obj), x[..., 2:]], dim=-1)
        slot_eff = slot_bn * (1.0 - is_obj)
        h = self.kin_node_enc(torch.cat([symlog(x_in), symlog(v_carry), g_loc, attr, slot_eff, dom_emb_bn], dim=-1))
        h_pro = self.proprio_enc(torch.cat([pro_n.clamp(-10.0, 10.0), dom_emb_bn[..., 0, :]], dim=-1))
        h = h + is_pro * h_pro.unsqueeze(-2)
        return h * valid.unsqueeze(-1)

    def _encode_con_nodes(self, x, v_carry, attr, valid, dom_emb_bn):
        is_obj = attr[..., 0:1]
        inv_s = _se2_invariant_node_state(x, v_carry, is_obj)
        h_c = self.con_node_enc(torch.cat([inv_s, attr, dom_emb_bn], dim=-1))
        return h_c * valid.unsqueeze(-1)

    def _abduct_one_transition(self, x_prev, x_curr, pro_prev, pro_curr, a_prev_blk, attr, valid, dom_id,
                               prev_mem_kin=None, prev_mem_con=None, has_prev=None):
        b, n, _ = x_curr.shape
        de = self.dom_emb(dom_id)
        de_bn = de[:, None, :].expand(b, n, -1)
        slot_bn = self._slot_emb_bn(b, n, x_curr.device)
        pro_prev_n = self.norm_pro(pro_prev, dom_id)
        pro_curr_n = self.norm_pro(pro_curr, dom_id)

        hp = torch.ones((b,), device=x_curr.device, dtype=x_curr.dtype) if has_prev is None else has_prev.to(x_curr.dtype)
        hp_bn = hp[:, None, None]

        dx = (x_curr - x_prev) * hp_bn
        v_carry = dx[..., :3]
        h_kin_c = self._encode_kin_nodes(x_curr, v_carry, pro_curr_n, attr, valid, de_bn, slot_bn)
        h_con_c = self._encode_con_nodes(x_curr, v_carry, attr, valid, de_bn)

        is_obj = attr[..., 0:1]
        is_pro = attr[..., 3:4]
        xp_in = torch.cat([x_prev[..., 0:2] * (1.0 - is_obj), x_prev[..., 2:]], dim=-1)
        xc_in = torch.cat([x_curr[..., 0:2] * (1.0 - is_obj), x_curr[..., 2:]], dim=-1)
        a_first = a_prev_blk[:, 0] * hp_bn
        a_mean = a_prev_blk.mean(dim=1) * hp_bn
        a_last = a_prev_blk[:, -1] * hp_bn
        dpro = (pro_curr_n - pro_prev_n) * hp[:, None]
        pro_c_bn = pro_curr_n.clamp(-10.0, 10.0)[:, None, :].expand(b, n, PROPRIO_DIM_S57) * is_pro
        dpro_bn = dpro.clamp(-10.0, 10.0)[:, None, :].expand(b, n, PROPRIO_DIM_S57) * is_pro
        slot_eff = slot_bn * (1.0 - is_obj)

        # Kinematic abduction
        obs_kin = self.abd_kin_enc(torch.cat([
            symlog(xp_in), symlog(xc_in), symlog(dx),
            a_first, a_mean, a_last,
            pro_c_bn, dpro_bn, attr, slot_eff, de_bn, h_kin_c,
        ], dim=-1)) * valid.unsqueeze(-1)
        if self.use_recurrent_mem:
            if prev_mem_kin is None:
                prev_mem_kin = torch.zeros_like(obs_kin)
            mem_kin = self.mem_kin_gru(obs_kin.reshape(b * n, self.width), prev_mem_kin.reshape(b * n, self.width)).reshape(b, n, self.width)
            mem_kin = mem_kin * valid.unsqueeze(-1)
        else:
            mem_kin = obs_kin

        # Strictly SE(2)-invariant Contact abduction
        inv_prev = _se2_invariant_node_state(x_prev, torch.zeros_like(v_carry), is_obj)
        inv_curr = _se2_invariant_node_state(x_curr, v_carry, is_obj)
        inv_diff = (inv_curr - inv_prev) * hp_bn
        a_norms = torch.stack([
            a_first[..., 1:].norm(dim=-1),
            a_mean[..., 1:].norm(dim=-1),
            a_last[..., 1:].norm(dim=-1),
        ], dim=-1)
        obs_con = self.abd_con_enc(torch.cat([
            inv_prev, inv_curr, inv_diff, a_norms, attr, de_bn, h_con_c,
        ], dim=-1)) * valid.unsqueeze(-1)
        if self.use_recurrent_mem:
            if prev_mem_con is None:
                prev_mem_con = torch.zeros_like(obs_con)
            mem_con = self.mem_con_gru(obs_con.reshape(b * n, self.con_dim), prev_mem_con.reshape(b * n, self.con_dim)).reshape(b, n, self.con_dim)
            mem_con = mem_con * valid.unsqueeze(-1)
        else:
            mem_con = obs_con

        return mem_kin, mem_con, h_kin_c, h_con_c, v_carry, de_bn, slot_bn, inv_curr, inv_diff, pro_curr_n, dpro

    def abduct_cached(self, ent_hist, pro_hist, act_hist_node, attr, valid, dom_id, prev_mem=None, hist_valid=None):
        b, _, n, _ = ent_hist.shape
        if hist_valid is None:
            hv01 = torch.ones((b,), device=ent_hist.device, dtype=ent_hist.dtype)
            hv12 = torch.ones((b,), device=ent_hist.device, dtype=ent_hist.dtype)
        else:
            hv01 = (hist_valid[:, 0] * hist_valid[:, 1]).to(ent_hist.dtype)
            hv12 = (hist_valid[:, 1] * hist_valid[:, 2]).to(ent_hist.dtype)

        pm_k = prev_mem[0] if (isinstance(prev_mem, tuple) and prev_mem[0] is not None) else None
        pm_c = prev_mem[1] if (isinstance(prev_mem, tuple) and prev_mem[1] is not None) else None
        mem_k, mem_c, _, _, _, _, _, _, _, _, _ = self._abduct_one_transition(
            ent_hist[:, 0], ent_hist[:, 1], pro_hist[:, 0], pro_hist[:, 1], act_hist_node[:, 0],
            attr, valid, dom_id, prev_mem_kin=pm_k, prev_mem_con=pm_c, has_prev=hv01,
        )
        mem_k, mem_c, h_kin0, h_con0, v_carry0, de_bn, slot_bn, inv_c, inv_d, pro_cn, dpro = self._abduct_one_transition(
            ent_hist[:, 1], ent_hist[:, 2], pro_hist[:, 1], pro_hist[:, 2], act_hist_node[:, 1],
            attr, valid, dom_id, prev_mem_kin=mem_k, prev_mem_con=mem_c, has_prev=hv12,
        )
        z_kin = self.z_kin_head(mem_k) * valid.unsqueeze(-1)
        z_con = self.z_con_head(mem_c) * valid.unsqueeze(-1)
        role = attr[..., :ROLE_DIM_S57]
        m_kin, m_contact = build_kinematic_and_contact_masks_s60(role)

        if self.use_graph:
            pos = ent_hist[:, 2, :, 0:3]
            vel = ent_hist[:, 2, :, 9:12]
            rel_p = pos[:, None, :, :] - pos[:, :, None, :]
            rel_v = vel[:, None, :, :] - vel[:, :, None, :]
            er_x, er_y = _se2_edge_basis(rel_p, rel_v)
            rel_p_q = _world_to_se2(rel_p, er_x, er_y)
            rel_v_q = _world_to_se2(rel_v, er_x, er_y)
            dist = (rel_p * rel_p).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
            speed = (rel_v * rel_v).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
            closing = (rel_p * rel_v).sum(dim=-1, keepdim=True) / (dist + 0.05)
            hi = h_con0[:, :, None, :].expand(b, n, n, self.con_dim)
            hj = h_con0[:, None, :, :].expand(b, n, n, self.con_dim)
            ri = role[:, :, None, :].expand(b, n, n, ROLE_DIM_S57)
            rj = role[:, None, :, :].expand(b, n, n, ROLE_DIM_S57)
            de_ij = de_bn[:, :, None, :].expand(b, n, n, self.dom_dim)
            pg_in = torch.cat([hi, hj, symlog(rel_p_q), symlog(rel_v_q), dist, speed, closing, ri, rj, de_ij], dim=-1)
            prior_g = torch.sigmoid(8.0 * torch.tanh(self.prior_graph_head(pg_in).squeeze(-1) / 8.0)) * m_contact
        else:
            prior_g = torch.zeros((b, n, n), device=ent_hist.device, dtype=ent_hist.dtype)

        if self.exo_mode == 'neural':
            hp_bn = hv12[:, None, None]
            u_exo_node = self.neural_exo_enc(torch.cat([inv_c, inv_d, mem_c, z_con, de_bn], dim=-1)) * valid.unsqueeze(-1) * hp_bn
            u_exo_pro = self.neural_exo_pro_enc(
                torch.cat([pro_cn.clamp(-10.0, 10.0), dpro.clamp(-10.0, 10.0), mem_k[:, 6], de_bn[:, 6]], dim=-1)
            ) * hv12[:, None]
        else:
            u_exo_node = None
            u_exo_pro = None

        return dict(
            mem=(mem_k, mem_c), z_kin=z_kin, z_con=z_con, h_kin0=h_kin0, h_con0=h_con0, v_carry0=v_carry0,
            de_bn=de_bn, slot_bn=slot_bn, m_kin=m_kin, m_contact=m_contact, prior_g=prior_g,
            u_exo_node=u_exo_node, u_exo_pro=u_exo_pro,
        )

    def _rbf_prox(self, dist_sq, dist):
        # Wide multi-scale radial proximity basis covering 0.2..6.0 (Fetch, OGBench, PushT, and 3-link CW reach!)
        return torch.cat([
            torch.log1p(dist),
            torch.exp(-dist_sq / (2.0 * 0.20 * 0.20)),
            torch.exp(-dist_sq / (2.0 * 0.50 * 0.50)),
            torch.exp(-dist_sq / (2.0 * 1.25 * 1.25)),
            torch.exp(-dist_sq / (2.0 * 3.00 * 3.00)),
            torch.exp(-dist_sq / (2.0 * 6.00 * 6.00)),
        ], dim=-1)

    def _one_substep(
        self, x_cur, pro_n, h_k, h_c, v_carry, a_s, a_ps,
        prev_ep, prev_rel_p_q, prev_rel_v_q, has_prev_t,
        attr, valid, parts_bk, pmask_bk, dom_emb_bn, slot_node_eff,
        sc_ctrl_bn, sc_dyn_bn, sc_node_bn, z_kin, z_con, m_kin, m_contact, prior_g,
        is_obj, is_ee, is_pro, movable, is_actuated, has_pro_slot,
        ri, rj, is_pro_j, si_kin, sj_kin, de_ij, zi_k, zj_k, zi_c, zj_c,
        gate_soft_t, gate_warmup_t,
    ):
        bk, n, _ = x_cur.shape
        dt_sub = 1.0 / float(self.n_substeps)
        dt_h = 0.25
        sclip = self.substep_clip
        p_before = x_cur[..., 0:3]
        R_before = rot6_to_mat(ortho_rot6(x_cur[..., 3:9]))
        g_loc_self = R_before[..., 2, :]

        # ---- Phase A1: Robot `EE` & `PROPRIO` Clean Self-Dynamics ----
        x_ee_in = torch.cat([x_cur[..., 0:2] * (1.0 - is_obj), x_cur[..., 2:]], dim=-1)
        ee_in = torch.cat([
            symlog(x_ee_in), symlog(v_carry), g_loc_self, a_s, a_ps, attr, slot_node_eff, h_k, z_kin, dom_emb_bn,
        ], dim=-1)
        h_ee_s = self.ee_self_hid(ee_in)
        if self.training and self.dropout > 0.0:
            h_ee_s = F.dropout(h_ee_s, p=self.dropout, training=True)
        d_ee_s = (sclip * sc_ctrl_bn) * torch.tanh(self.ee_self_delta(h_ee_s) / sclip) * is_ee
        ret_ee_v = torch.sigmoid(self.ee_vel_damp(h_ee_s))
        h_k = (h_k + dt_h * h_ee_s * is_ee) * valid.unsqueeze(-1)

        # ---- Phase A2: Passive `OBJ` Strictly SE(2)-Equivariant Self-Dynamics ----
        inv_obj = _se2_invariant_node_state(x_cur, v_carry, is_obj)
        h_obj_s = self.obj_self_hid(torch.cat([inv_obj, attr, h_c, z_con, dom_emb_bn], dim=-1))
        if self.training and self.dropout > 0.0:
            h_obj_s = F.dropout(h_obj_s, p=self.dropout, training=True)
        d_loc_obj = self.obj_self_delta_loc(h_obj_s)
        dp_obj_w = _body_vec_to_world(R_before, d_loc_obj[..., 0:3])
        dth_obj_w = _body_vec_to_world(R_before, d_loc_obj[..., 3:6])
        dv_obj_w = _body_vec_to_world(R_before, d_loc_obj[..., 6:9])
        dw_obj_w = _body_vec_to_world(R_before, d_loc_obj[..., 9:12])
        daux_obj = d_loc_obj[..., 12:15]

        dp_obj_s = _iso_xy_scale(sc_dyn_bn[..., 0:3]) * _equiv_softclip(dp_obj_w, sclip)
        dv_obj_s = _iso_xy_scale(sc_dyn_bn[..., 9:12]) * _equiv_softclip(dv_obj_w, sclip)
        dw_obj_s = _iso_xy_scale(sc_dyn_bn[..., 12:15]) * _equiv_softclip(dw_obj_w, sclip)
        daux_obj_s = (sclip * sc_dyn_bn[..., 15:18]) * torch.tanh(daux_obj / sclip)
        ret_obj_v = torch.sigmoid(self.obj_vel_damp(h_obj_s))
        h_c = (h_c + dt_h * h_obj_s * is_obj) * valid.unsqueeze(-1)

        p_prop = p_before + dt_sub * (is_ee * d_ee_s[..., 0:3] + is_obj * dp_obj_s)
        r6_ee = x_cur[..., 3:9] + dt_sub * d_ee_s[..., 3:9]
        r6_obj = _apply_equivariant_rot_step(R_before, dt_sub * dth_obj_w * is_obj)
        r6_prop = is_obj * r6_obj + is_ee * r6_ee + (1.0 - movable) * x_cur[..., 3:9]
        v_lin_obj_ret = _body_vec_to_world(R_before, ret_obj_v[..., 0:3] * _world_vec_to_body(R_before, x_cur[..., 9:12]))
        v_ang_obj_ret = _body_vec_to_world(R_before, ret_obj_v[..., 3:6] * _world_vec_to_body(R_before, x_cur[..., 12:15]))
        v_lin_ret = is_obj * v_lin_obj_ret + is_ee * (ret_ee_v[..., 0:3] * x_cur[..., 9:12]) + (1.0 - movable) * x_cur[..., 9:12]
        v_ang_ret = is_obj * v_ang_obj_ret + is_ee * (ret_ee_v[..., 3:6] * x_cur[..., 12:15]) + (1.0 - movable) * x_cur[..., 12:15]
        v_lin = v_lin_ret + dt_sub * (is_ee * d_ee_s[..., 9:12] + is_obj * dv_obj_s)
        v_ang = v_ang_ret + dt_sub * (is_ee * d_ee_s[..., 12:15] + is_obj * dw_obj_s)
        aux_prop = x_cur[..., 15:18] + dt_sub * (is_ee * d_ee_s[..., 15:18] + is_obj * daux_obj_s)
        x_cur = torch.cat([p_prop, r6_prop, v_lin, v_ang, aux_prop], dim=-1) * movable + x_cur * (1.0 - movable)

        # ---- Phase A3: Uncompressed High-Capacity Proprio Self-Dynamics ----
        pro_in = torch.cat([pro_n.clamp(-10.0, 10.0), a_s[:, 6], a_ps[:, 6], h_k[:, 6], z_kin[:, 6], dom_emb_bn[:, 6]], dim=-1)
        hp_self = self.proprio_self_hid(pro_in)
        if self.training and self.dropout > 0.0:
            hp_self = F.dropout(hp_self, p=self.dropout, training=True)
        ret_pro = torch.sigmoid(self.proprio_ret(hp_self))
        pro_next = ret_pro * pro_n + self.proprio_self_delta(hp_self) * dt_sub
        pro_n = (pro_next * has_pro_slot + pro_n * (1.0 - has_pro_slot)).clamp(-12.0, 12.0)
        h_k = (h_k + dt_h * is_pro * hp_self.unsqueeze(-2)) * valid.unsqueeze(-1)

        ep_sub_acc = x_cur.new_zeros((bk, n, n))
        ep_sub_max = x_cur.new_zeros((bk, n, n))

        # ---- Phase B: Sequential Disjoint Pure-Graph Propagation ----
        if self.use_graph:
            pos_k = x_cur[..., 0:3]
            v_live_k = (pos_k - p_before) / dt_sub
            rel_pk = pos_k[:, None, :, :] - pos_k[:, :, None, :]
            rel_vk = v_live_k[:, None, :, :] - v_live_k[:, :, None, :]
            rel_vck = v_carry[:, None, :, :] - v_carry[:, :, None, :]
            x_sym = symlog(x_cur)
            xs_k = x_sym[:, None, :, :].expand(bk, n, n, STATE_DIM_S57)
            xt_k = x_sym[:, :, None, :].expand(bk, n, n, STATE_DIM_S57)
            as_k = a_s[:, None, :, :].expand(bk, n, n, ACT_DIM_NODE_S57)
            at_k = a_s[:, :, None, :].expand(bk, n, n, ACT_DIM_NODE_S57)
            pro_src_k = pro_n.clamp(-10.0, 10.0)[:, None, None, :].expand(bk, n, n, PROPRIO_DIM_S57) * is_pro_j
            hi_k = h_k[:, :, None, :].expand(bk, n, n, self.width)
            hj_k = h_k[:, None, :, :].expand(bk, n, n, self.width)

            kin_in = torch.cat([
                rel_pk, rel_vk, rel_vck, xs_k, xt_k, as_k, at_k, pro_src_k,
                hi_k, hj_k, zi_k, zj_k, ri, rj, si_kin, sj_kin, de_ij,
            ], dim=-1)
            k_feat = self.kin_edge_enc(kin_in)
            if self.training and self.dropout > 0.0:
                k_feat = F.dropout(k_feat, p=self.dropout, training=True)
            ep_k = torch.sigmoid(8.0 * torch.tanh(self.kin_edge_gate(k_feat).squeeze(-1) / 8.0)) * m_kin
            d_kin_raw = self.kin_impulse_head(torch.cat([k_feat, rel_pk, rel_vk, at_k], dim=-1))
            d_kin_ij = (sclip * sc_node_bn[:, :, None, :]) * torch.tanh(d_kin_raw / sclip) * ep_k.unsqueeze(-1)
            d_kin = d_kin_ij.sum(dim=-2) * dt_sub * is_actuated
            x_cur = (x_cur + d_kin) * movable + x_cur * (1.0 - movable)
            k_agg = (k_feat * ep_k.unsqueeze(-1)).sum(dim=-2)
            pro_n = (pro_n + self.pro_msg_head(torch.cat([k_agg[:, 6], pro_n.clamp(-10.0, 10.0)], dim=-1)) * dt_sub * has_pro_slot).clamp(-12.0, 12.0)
            h_k = self.h_kin_norm(
                h_k + dt_h * self.kin_node_upd(torch.cat([h_k, k_agg], dim=-1)) * is_actuated
            ) * valid.unsqueeze(-1)

            v_live_ee = (x_cur[..., 0:3] - p_before) / dt_sub
            d_kin_p_vel = d_kin[..., 0:3] / dt_sub
            h_c_ee = self._encode_con_nodes(
                x_cur, is_ee * v_live_ee + (1.0 - is_ee) * v_carry, attr, valid, dom_emb_bn,
            )
            # Strictly SE(2)-invariant `PROPRIO --(M_kin)--> EE` joint/gripper posture bridge (ZERO on OBJ!)
            has_pro_kin_ee = (m_kin[:, :, 6:7] > 0.5).to(x_cur.dtype) * is_ee
            pro_ee_ctx = self.pro_to_ee_con(torch.cat([pro_n.clamp(-10.0, 10.0), dom_emb_bn[:, 0]], dim=-1))
            h_c_ee = h_c_ee + has_pro_kin_ee * pro_ee_ctx.unsqueeze(-2)
            h_c = (is_obj * h_c + (1.0 - is_obj) * h_c_ee) * valid.unsqueeze(-1)

            x_for_con = is_ee * (0.20 * x_cur + 0.80 * x_cur.detach()) + (1.0 - is_ee) * x_cur
            p_before_con = is_ee * (0.20 * p_before + 0.80 * p_before.detach()) + (1.0 - is_ee) * p_before
            d_kin_con = is_ee * (0.20 * d_kin_p_vel + 0.80 * d_kin_p_vel.detach())
            rel_p0 = p_before_con[:, None, :, :] - p_before_con[:, :, None, :]

            for _hop in range(self.n_hops):
                pos = x_for_con[..., 0:3]
                r6_orth = ortho_rot6(x_for_con[..., 3:9])
                R_all = rot6_to_mat(r6_orth)
                v_live = (pos - p_before_con) / dt_sub

                rel_p = pos[:, None, :, :] - pos[:, :, None, :]
                rel_v = v_live[:, None, :, :] - v_live[:, :, None, :]
                er_x, er_y = _se2_edge_basis(rel_p, rel_v)

                dist_sq = (rel_p * rel_p).sum(dim=-1, keepdim=True)
                dist_p = (dist_sq + 1e-6).sqrt()
                u_p = rel_p / (dist_p + 0.05)
                prox = self._rbf_prox(dist_sq, dist_p)

                dr_seg = rel_p - rel_p0
                dr_sq = (dr_seg * dr_seg).sum(dim=-1, keepdim=True)
                tau = (-(rel_p0 * dr_seg).sum(dim=-1, keepdim=True) / (dr_sq + 1e-5)).clamp(0.0, 1.0)
                r_cpa = rel_p0 + tau * dr_seg
                cpa_sq = (r_cpa * r_cpa).sum(dim=-1, keepdim=True)
                cpa_d = (cpa_sq + 1e-6).sqrt()
                prox_cpa = self._rbf_prox(cpa_sq, cpa_d)

                rel_p_loc_i = world_to_local(r6_orth, rel_p)
                r_cpa_loc_i = world_to_local(r6_orth, r_cpa)
                rel_p_loc_j = world_to_local(r6_orth, -rel_p.transpose(1, 2)).transpose(1, 2)
                r_cpa_loc_j = world_to_local(r6_orth, -r_cpa.transpose(1, 2)).transpose(1, 2)

                gap_i, u_i, prox_i, gap_j, u_j, prox_j, gap_min = _dual_part_surface_clearance(
                    rel_p_loc_i, rel_p_loc_j, parts_bk, pmask_bk,
                )
                gap_ci, u_ci, prox_ci, gap_cj, u_cj, prox_cj, gap_cpa_min = _dual_part_surface_clearance(
                    r_cpa_loc_i, r_cpa_loc_j, parts_bk, pmask_bk,
                )

                rel_p_q = _world_to_se2(rel_p, er_x, er_y)
                u_p_q = _world_to_se2(u_p, er_x, er_y)
                r_cpa_q = _world_to_se2(r_cpa, er_x, er_y)
                dr_seg_q = _world_to_se2(dr_seg, er_x, er_y)

                u_i_q = _world_to_se2(_local_to_world_nodes(R_all, u_i), er_x, er_y)
                u_ci_q = _world_to_se2(_local_to_world_nodes(R_all, u_ci), er_x, er_y)
                R_j_exp = R_all[:, None, :, :, :].expand(bk, n, n, 3, 3)
                R_i_exp = R_all[:, :, None, :, :].expand(bk, n, n, 3, 3)
                u_j_q = _world_to_se2(torch.einsum('bnmpq,bnmq->bnmp', R_j_exp, u_j), er_x, er_y)
                u_cj_q = _world_to_se2(torch.einsum('bnmpq,bnmq->bnmp', R_j_exp, u_cj), er_x, er_y)

                r_i_in_q = _rotmat_to_se2_6d(R_i_exp, er_x, er_y)
                r_j_in_q = _rotmat_to_se2_6d(R_j_exp, er_x, er_y)
                R_rel = torch.matmul(R_i_exp.transpose(-1, -2), R_j_exp)
                r_rel_6 = torch.cat([R_rel[..., :, 0], R_rel[..., :, 1]], dim=-1)
                g_loc_i = R_all[:, :, None, 2, :].expand(bk, n, n, 3)
                g_loc_j = R_all[:, None, :, 2, :].expand(bk, n, n, 3)

                rel_v_q = _world_to_se2(rel_v, er_x, er_y)
                v_src_q = _world_to_se2(v_live[:, None, :, :].expand(bk, n, n, 3), er_x, er_y)
                v_tgt_q = _world_to_se2(v_live[:, :, None, :].expand(bk, n, n, 3), er_x, er_y)
                d_kin_p_q = _world_to_se2(d_kin_con[:, None, :, :].expand(bk, n, n, 3), er_x, er_y)
                rel_v_loc_i = world_to_local(r6_orth, rel_v)
                dist_v = (rel_v * rel_v).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
                closing = (rel_p * rel_v).sum(dim=-1, keepdim=True) / (dist_p + 0.05)

                w_src_q = _world_to_se2(x_for_con[:, None, :, 12:15].expand(bk, n, n, 3), er_x, er_y)
                w_tgt_q = _world_to_se2(x_for_con[:, :, None, 12:15].expand(bk, n, n, 3), er_x, er_y)
                vlin_src_q = symlog(_world_to_se2(x_for_con[:, None, :, 9:12].expand(bk, n, n, 3), er_x, er_y))
                vlin_tgt_q = symlog(_world_to_se2(x_for_con[:, :, None, 9:12].expand(bk, n, n, 3), er_x, er_y))
                rel_vlin_q = symlog(_world_to_se2(x_for_con[:, None, :, 9:12] - x_for_con[:, :, None, 9:12], er_x, er_y))
                rel_vc = v_carry[:, None, :, :] - v_carry[:, :, None, :]
                rel_vc_q = _world_to_se2(rel_vc, er_x, er_y)
                vc_src_q = _world_to_se2(v_carry[:, None, :, :].expand(bk, n, n, 3), er_x, er_y)

                z_i = symlog(pos[:, :, None, 2:3].expand(bk, n, n, 1))
                z_j = symlog(pos[:, None, :, 2:3].expand(bk, n, n, 1))
                aux_src = symlog(x_for_con[:, None, :, 15:18].expand(bk, n, n, 3))
                aux_tgt = symlog(x_for_con[:, :, None, 15:18].expand(bk, n, n, 3))
                a_src_norm = a_s[:, None, :, 1:].norm(dim=-1, keepdim=True).expand(bk, n, n, 1)

                hi_c = h_c[:, :, None, :].expand(bk, n, n, self.con_dim)
                hj_c = h_c[:, None, :, :].expand(bk, n, n, self.con_dim)

                e_in = torch.cat([
                    rel_p_q, u_p_q, rel_p_loc_i, r_cpa_q, r_cpa_loc_i, prox, prox_cpa,
                    gap_i, u_i_q, prox_i, gap_j, u_j_q, prox_j,
                    gap_ci, u_ci_q, prox_ci, gap_cj, u_cj_q, prox_cj, gap_min, gap_cpa_min,
                    r_i_in_q, r_j_in_q, r_rel_6, g_loc_i, g_loc_j,
                    rel_v_q, rel_v_loc_i, v_src_q, v_tgt_q, d_kin_p_q, dist_v, closing,
                    vlin_src_q, vlin_tgt_q, rel_vlin_q,
                    w_src_q, w_tgt_q, rel_vc_q, vc_src_q,
                    z_i, z_j, aux_src, aux_tgt, a_src_norm,
                    hi_c, hj_c, zi_c, zj_c, ri, rj,
                    prior_g.unsqueeze(-1), de_ij,
                ], dim=-1)

                e_feat = self.edge_enc(e_in)
                if self.training and self.contact_dropout > 0.0:
                    e_feat = F.dropout(e_feat, p=self.contact_dropout, training=True)

                raw_c = 12.0 * torch.tanh(self.edge_gate(e_feat).squeeze(-1) / 12.0)
                # Tensor-branch sparse gate (zero graph breaks when gate_soft / gate_warmup change!)
                g_sig = torch.sigmoid(raw_c)
                g_hard = (F.relu(g_sig - 0.02) / (1.0 - 0.02)).clamp(0.0, 1.0)
                g_raw = gate_soft_t * g_sig + (1.0 - gate_soft_t) * g_hard
                ep_c_normal = g_raw * (g_raw > 1e-5).to(g_raw.dtype) * m_contact
                ep_c = gate_warmup_t * (0.5 * m_contact) + (1.0 - gate_warmup_t) * ep_c_normal
                e_prob_full = ep_c + ep_k

                ep_sub_acc = ep_sub_acc + e_prob_full
                ep_sub_max = torch.maximum(ep_sub_max, e_prob_full)

                m_tot = self.base_msg(e_feat)
                if self.use_delta_msg:
                    d_rp_q = (rel_p_q - prev_rel_p_q) * has_prev_t
                    d_rv_q = (rel_v_q - prev_rel_v_q) * has_prev_t
                    m_tot = m_tot + self.delta_msg(torch.cat([e_feat, d_rp_q, d_rv_q, dr_seg_q], dim=-1))
                if self.use_switch_msg:
                    d_ep = (ep_c - prev_ep) * has_prev_t.squeeze(-1)
                    m_tot = m_tot + self.switch_msg(torch.cat([e_feat, ep_c.unsqueeze(-1), d_ep.unsqueeze(-1)], dim=-1))

                prev_ep = ep_c
                prev_rel_p_q = rel_p_q
                prev_rel_v_q = rel_v_q
                has_prev_t = torch.ones_like(has_prev_t)

                imp_in = torch.cat([
                    m_tot, rel_p_q, u_p_q, rel_p_loc_i, r_cpa_q, r_cpa_loc_i,
                    rel_v_q, rel_v_loc_i, v_src_q, d_kin_p_q, vlin_src_q, vlin_tgt_q, rel_vlin_q,
                    rel_vc_q, vc_src_q, closing,
                    u_i_q, u_j_q, u_ci_q, u_cj_q, gap_i, gap_j, gap_ci, gap_cj,
                ], dim=-1)
                dq = self.edge_imp_q_head(imp_in)
                dloc = self.edge_imp_loc_head(imp_in)

                dp_w = _se2_to_world(dq[..., 0:3], er_x, er_y) + _local_to_world_nodes(R_all, dloc[..., 0:3])
                dth_w = _se2_to_world(dq[..., 3:6], er_x, er_y) + _local_to_world_nodes(R_all, dloc[..., 3:6])
                dv_w = _se2_to_world(dq[..., 6:9], er_x, er_y) + _local_to_world_nodes(R_all, dloc[..., 6:9])
                dw_w = _se2_to_world(dq[..., 9:12], er_x, er_y) + _local_to_world_nodes(R_all, dloc[..., 9:12])
                daux = dq[..., 12:15]

                react_scale = is_obj + 0.35 * is_ee
                ep_c_u = ep_c.unsqueeze(-1)
                dp_ij = _iso_xy_scale(sc_node_bn[:, :, None, 0:3]) * _equiv_softclip(dp_w, sclip) * ep_c_u
                dth_ij = _equiv_softclip(dth_w, 1.2) * ep_c_u
                dv_ij = _iso_xy_scale(sc_node_bn[:, :, None, 9:12]) * _equiv_softclip(dv_w, sclip) * ep_c_u
                dw_ij = _iso_xy_scale(sc_node_bn[:, :, None, 12:15]) * _equiv_softclip(dw_w, sclip) * ep_c_u
                daux_ij = (sclip * sc_node_bn[:, :, None, 15:18]) * torch.tanh(daux / sclip) * ep_c_u

                dp_sum = dp_ij.sum(dim=-2) * dt_sub * react_scale
                dth_sum = dth_ij.sum(dim=-2) * dt_sub * react_scale
                dv_sum = dv_ij.sum(dim=-2) * dt_sub * react_scale
                dw_sum = dw_ij.sum(dim=-2) * dt_sub * react_scale
                daux_sum = daux_ij.sum(dim=-2) * dt_sub * react_scale

                R_cur_now = rot6_to_mat(ortho_rot6(x_cur[..., 3:9]))
                r6_after = _apply_equivariant_rot_step(R_cur_now, dth_sum * is_obj)
                r6_next = is_obj * r6_after + (1.0 - is_obj) * x_cur[..., 3:9]
                x_cur = torch.cat([
                    x_cur[..., 0:3] + dp_sum,
                    r6_next,
                    x_cur[..., 9:12] + dv_sum,
                    x_cur[..., 12:15] + dw_sum,
                    x_cur[..., 15:18] + daux_sum,
                ], dim=-1) * movable + x_cur * (1.0 - movable)

                m_agg = (m_tot * ep_c_u).sum(dim=-2)
                inv_after = _se2_invariant_node_state(x_cur, v_carry, is_obj)
                h_c_next = self.h_con_norm(
                    h_c + dt_h * self.con_node_upd(torch.cat([h_c, m_agg, inv_after], dim=-1)) * is_obj
                )
                h_c = (is_obj * h_c_next + (1.0 - is_obj) * h_c) * valid.unsqueeze(-1)

        v_step = (x_cur[..., 0:3] - p_before) / dt_sub
        v_carry = (0.55 * v_carry + 0.45 * v_step) * movable
        return x_cur, pro_n, h_k, h_c, v_carry, prev_ep, prev_rel_p_q, prev_rel_v_q, has_prev_t, ep_sub_acc, ep_sub_max

    def _step_one_block(
        self, x_init, pro_init, a_blk_node, attr, valid, dom_id, h_kin, h_con, z_kin, z_con, v_carry,
        dom_emb_bn, slot_bn, m_kin, m_contact, prior_g,
        gate_soft=0.25, gate_warmup=False, u_exo_node=None, u_exo_pro=None, exo_weight=1.0,
    ):
        bk, n, _ = x_init.shape
        role = attr[..., :ROLE_DIM_S57]
        parts_bk = attr[..., ROLE_DIM_S57:].reshape(bk, n, 2, 6)
        pmask_bk = (parts_bk.abs().sum(dim=-1) > 1e-6).to(x_init.dtype)

        is_obj = role[..., 0:1]
        is_ee = role[..., 1:2]
        is_pro = role[..., 3:4]
        movable = (is_obj + is_ee).clamp(0.0, 1.0)
        is_actuated = (is_ee + is_pro).clamp(0.0, 1.0)
        has_pro_slot = is_pro[:, 6, 0:1]

        sc_ctrl_bn = self.scale_ctrl[dom_id][:, None, :].expand(bk, n, STATE_DIM_S57)
        sc_dyn_bn = self.scale_dyn[dom_id][:, None, :].expand(bk, n, STATE_DIM_S57)
        sc_node_bn = is_obj * sc_dyn_bn + (1.0 - is_obj) * sc_ctrl_bn

        x_cur = x_init
        pro_n = self.norm_pro(pro_init, dom_id)
        h_k = h_kin
        h_c = h_con
        a_prev_s = torch.zeros_like(a_blk_node[:, 0])
        slot_node_eff = slot_bn * (1.0 - is_obj)

        prev_ep = x_init.new_zeros((bk, n, n))
        prev_rel_p_q = x_init.new_zeros((bk, n, n, 3))
        prev_rel_v_q = x_init.new_zeros((bk, n, n, 3))
        has_prev_t = x_init.new_zeros((1, 1, 1, 1))
        gate_soft_t = x_init.new_tensor(float(gate_soft))
        gate_warmup_t = x_init.new_tensor(1.0 if gate_warmup else 0.0)
        ep_accum = x_init.new_zeros((bk, n, n))
        ep_max = x_init.new_zeros((bk, n, n))
        ep_count = self.n_substeps * self.n_hops if self.use_graph else 1

        ri = role[:, :, None, :].expand(bk, n, n, ROLE_DIM_S57)
        rj = role[:, None, :, :].expand(bk, n, n, ROLE_DIM_S57)
        is_pro_j = rj[..., 3:4]
        si_kin = slot_bn[:, :, None, :].expand(bk, n, n, self.slot_dim)
        sj_kin = slot_bn[:, None, :, :].expand(bk, n, n, self.slot_dim)
        de_ij = dom_emb_bn[:, :, None, :].expand(bk, n, n, self.dom_dim)
        zi_k = z_kin[:, :, None, :].expand(bk, n, n, self.z_phys_dim)
        zj_k = z_kin[:, None, :, :].expand(bk, n, n, self.z_phys_dim)
        zi_c = z_con[:, :, None, :].expand(bk, n, n, self.z_phys_dim)
        zj_c = z_con[:, None, :, :].expand(bk, n, n, self.z_phys_dim)

        step_fn = self._compiled_substep_fn if (self._compiled_substep_fn is not None and self.training) else self._one_substep
        for si in range(self.n_substeps):
            a_s = a_blk_node[:, si] * is_actuated
            a_ps = a_prev_s * is_actuated
            x_cur, pro_n, h_k, h_c, v_carry, prev_ep, prev_rel_p_q, prev_rel_v_q, has_prev_t, ep_sa, ep_sm = step_fn(
                x_cur, pro_n, h_k, h_c, v_carry, a_s, a_ps,
                prev_ep, prev_rel_p_q, prev_rel_v_q, has_prev_t,
                attr, valid, parts_bk, pmask_bk, dom_emb_bn, slot_node_eff,
                sc_ctrl_bn, sc_dyn_bn, sc_node_bn, z_kin, z_con, m_kin, m_contact, prior_g,
                is_obj, is_ee, is_pro, movable, is_actuated, has_pro_slot,
                ri, rj, is_pro_j, si_kin, sj_kin, de_ij, zi_k, zj_k, zi_c, zj_c,
                gate_soft_t, gate_warmup_t,
            )
            ep_accum = ep_accum + ep_sa
            ep_max = torch.maximum(ep_max, ep_sm)
            a_prev_s = a_s

        if self.exo_mode == 'neural' and float(exo_weight) > 0.0 and u_exo_node is not None:
            ew = float(exo_weight)
            d_exo_raw = self.neural_exo_head(torch.cat([u_exo_node, h_c], dim=-1)) * (ew * 0.25) * movable
            R_fin = rot6_to_mat(ortho_rot6(x_cur[..., 3:9]))
            dp_exo = _body_vec_to_world(R_fin, d_exo_raw[..., 0:3])
            dth_exo = is_obj * _body_vec_to_world(R_fin, d_exo_raw[..., 3:6])
            dv_exo = _body_vec_to_world(R_fin, d_exo_raw[..., 6:9])
            dw_exo = _body_vec_to_world(R_fin, d_exo_raw[..., 9:12])
            r6_exo = is_obj * _apply_equivariant_rot_step(R_fin, dth_exo) + (1.0 - is_obj) * x_cur[..., 3:9]
            x_cur = torch.cat([
                x_cur[..., 0:3] + dp_exo,
                r6_exo,
                x_cur[..., 9:12] + dv_exo,
                x_cur[..., 12:15] + dw_exo,
                x_cur[..., 15:18],
            ], dim=-1) * movable + x_cur * (1.0 - movable)
            if u_exo_pro is not None:
                d_exo_pro = self.neural_exo_pro_head(torch.cat([u_exo_pro, h_k[:, 6]], dim=-1)) * (ew * 0.25) * has_pro_slot
                pro_n = (pro_n + d_exo_pro).clamp(-12.0, 12.0)

        cm_bk = (
            is_obj * self.ch_mask_dyn[dom_id][:, None, :]
            + (is_ee + is_pro) * self.ch_mask_ctrl[dom_id][:, None, :]
        ).clamp(0.0, 1.0)
        x_cur = torch.cat([
            x_cur[..., 0:3],
            ortho_rot6(x_cur[..., 3:9]) * movable + x_cur[..., 3:9] * (1.0 - movable),
            x_cur[..., 9:18],
        ], dim=-1)
        x_cur = (x_cur * cm_bk + x_init * (1.0 - cm_bk)) * valid.unsqueeze(-1)
        pro_out = self.denorm_pro(pro_n, dom_id) * has_pro_slot
        ep_mean = (ep_accum / float(max(1, ep_count))) if self.use_graph else ep_accum
        return x_cur, pro_out, h_k, h_c, v_carry, ep_mean, ep_max

    def rollout_from_cache(
        self, x0, pro0, a_node_seq, attr, valid, dom_id, cache,
        factual_obs_fut=None, factual_pro_fut=None, gate_soft=0.25, gate_warmup=False,
        exo_weight=1.0, return_inv=False,
    ):
        b, k_cnt, h_len, _, n, _ = a_node_seq.shape
        bk = b * k_cnt
        attr_bk = attr[:, None].expand(b, k_cnt, n, -1).reshape(bk, n, -1)
        valid_bk = valid[:, None].expand(b, k_cnt, n).reshape(bk, n)
        dom_bk = dom_id[:, None].expand(b, k_cnt).reshape(bk)
        de_bk = cache['de_bn'][:, None].expand(b, k_cnt, n, self.dom_dim).reshape(bk, n, self.dom_dim)
        sl_bk = cache['slot_bn'][:, None].expand(b, k_cnt, n, self.slot_dim).reshape(bk, n, self.slot_dim)
        zk_bk = cache['z_kin'][:, None].expand(b, k_cnt, n, self.z_phys_dim).reshape(bk, n, self.z_phys_dim)
        zc_bk = cache['z_con'][:, None].expand(b, k_cnt, n, self.z_phys_dim).reshape(bk, n, self.z_phys_dim)
        mk_bk = cache['m_kin'][:, None].expand(b, k_cnt, n, n).reshape(bk, n, n)
        mc_bk = cache['m_contact'][:, None].expand(b, k_cnt, n, n).reshape(bk, n, n)
        pg_bk = cache['prior_g'][:, None].expand(b, k_cnt, n, n).reshape(bk, n, n)

        x_cur = x0[:, None].expand(b, k_cnt, n, STATE_DIM_S57).reshape(bk, n, STATE_DIM_S57)
        pro_cur = pro0[:, None].expand(b, k_cnt, PROPRIO_DIM_S57).reshape(bk, PROPRIO_DIM_S57)
        h_k = cache['h_kin0'][:, None].expand(b, k_cnt, n, self.width).reshape(bk, n, self.width)
        h_c = cache['h_con0'][:, None].expand(b, k_cnt, n, self.con_dim).reshape(bk, n, self.con_dim)
        v_carry = cache['v_carry0'][:, None].expand(b, k_cnt, n, 3).reshape(bk, n, 3)

        use_exo_now = (
            self.exo_mode == 'neural'
            and float(exo_weight) > 0.0
            and cache.get('u_exo_node') is not None
        )
        u_exo_node_bk = (
            cache['u_exo_node'][:, None].expand(b, k_cnt, n, self.z_phys_dim).reshape(bk, n, self.z_phys_dim)
            if use_exo_now else None
        )
        u_exo_pro_bk = (
            cache['u_exo_pro'][:, None].expand(b, k_cnt, self.z_phys_dim).reshape(bk, self.z_phys_dim)
            if (use_exo_now and cache.get('u_exo_pro') is not None) else None
        )

        poses, pros, e_probs, e_maxs, inv_preds = [], [], [], [], []
        for hi in range(h_len):
            x_prev_b = x_cur
            a_blk = a_node_seq[:, :, hi].reshape(bk, self.n_substeps, n, ACT_DIM_NODE_S57)
            ew_hi = float(exo_weight) * (0.7 ** hi) if use_exo_now else 0.0
            x_cur, pro_cur, h_k, h_c, v_carry, ep_m, ep_x = self._step_one_block(
                x_cur, pro_cur, a_blk, attr_bk, valid_bk, dom_bk, h_k, h_c, zk_bk, zc_bk, v_carry,
                de_bk, sl_bk, mk_bk, mc_bk, pg_bk,
                gate_soft=gate_soft, gate_warmup=gate_warmup,
                u_exo_node=u_exo_node_bk, u_exo_pro=u_exo_pro_bk, exo_weight=ew_hi,
            )
            poses.append(x_cur.reshape(b, k_cnt, n, STATE_DIM_S57))
            pros.append(pro_cur.reshape(b, k_cnt, PROPRIO_DIM_S57))
            e_probs.append(ep_m.reshape(b, k_cnt, n, n))
            e_maxs.append(ep_x.reshape(b, k_cnt, n, n))
            if return_inv and self.use_inv_act:
                inv_in = torch.cat([symlog(x_prev_b), symlog(x_cur - x_prev_b), h_k, de_bk], dim=-1)
                inv_preds.append(self.inv_act_head(inv_in).reshape(b, k_cnt, n, ACT_DIM_NODE_S57 - 1))

        out = dict(
            pose=torch.stack(poses, dim=2),
            proprio=torch.stack(pros, dim=2),
            e_prob=torch.stack(e_probs, dim=2),
            e_prob_max=torch.stack(e_maxs, dim=2),
            prior_g=cache['prior_g'],
            m_kin=cache['m_kin'],
            m_contact=cache['m_contact'],
            z_phys=cache['z_con'],
            mem=cache['mem'],
        )
        if inv_preds:
            out['inv_act'] = torch.stack(inv_preds, dim=2)
        return out

    def forward_batch(self, batch, gate_soft=0.25, gate_warmup=False, exo_weight=1.0, return_inv=True):
        attr, valid = extract_attr_s57(batch)
        ent_h = batch['ent_hist']
        pro_h = batch['pro_hist']
        if self.training and self.state_noise > 0.0:
            is_mov = ((attr[..., 0:1] + attr[..., 1:2]).clamp(0.0, 1.0))[:, None, :, :]
            noise_p = torch.randn_like(ent_h[..., :3]) * self.state_noise * is_mov
            ent_h = torch.cat([ent_h[..., :3] + noise_p, ent_h[..., 3:]], dim=-1)
            has_p = attr[:, 6, 3:4][:, None, :]
            pro_sd = self.pro_std[batch['domain_id']][:, None, :]
            pro_h = pro_h + torch.randn_like(pro_h) * (self.state_noise * pro_sd) * has_p

        cache = self.abduct_cached(
            ent_h, pro_h, batch['act_hist_node'], attr, valid, batch['domain_id'],
            prev_mem=None, hist_valid=batch.get('hist_valid', None),
        )
        return self.rollout_from_cache(
            ent_h[:, 2], pro_h[:, 2], batch['a_node_seq'], attr, valid, batch['domain_id'], cache,
            gate_soft=gate_soft, gate_warmup=gate_warmup, exo_weight=exo_weight, return_inv=return_inv,
        )


def compute_whatif_v85_loss(
    model: PureNeuralSCMWhatIfV85,
    batch,
    step: int,
    total_steps: int,
    tf_h_indices=None,
    huber_beta: float = 5.0,
    move_w_eff: float = 0.0,
    move_w_disp: float = 0.0,
    return_parts: bool = False,
):
    """Stage 61 Domain-Balanced Pure-Graph Counterfactual Loss (quadratic-aligned `huber_beta=5.0`,
    balanced kinematic/passive supervision, and per-domain contact edge sparsity!)."""
    gate_warmup = (int(step) <= 150)
    gate_soft = max(0.25, 0.70 - 0.45 * min(1.0, max(0.0, (step - 150.0) / 700.0)))
    exo_w = 1.0 if (model.exo_mode == 'neural' and int(step) > 250) else 0.0

    out = model.forward_batch(batch, gate_soft=gate_soft, gate_warmup=gate_warmup, exo_weight=exo_w, return_inv=True)
    pose_pred = out['pose']
    pro_pred = out['proprio']
    ep = out['e_prob']
    prior_g = out['prior_g']
    m_contact = out['m_contact']

    pose_true = batch['ent_fut']
    pro_true = batch['pro_fut']
    dom_id = batch['domain_id']
    role = batch['role']
    v_step = batch.get('valid_step_fut', None)
    v_step = pose_pred.new_ones(pose_pred.shape[:3]) if v_step is None else v_step.to(pose_pred.dtype)
    v_5d = v_step[:, :, :, None, None]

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

    hw = pose_pred.new_tensor([1.7, 1.25, 1.25, 1.35, 1.65])[None, None, :, None, None]
    cw = pose_pred.new_tensor([3.0] * 3 + [1.2] * 6 + [0.9] * 3 + [0.40] * 3 + [0.25] * 3)[None, None, None, None, :]

    dom_oh = F.one_hot(dom_id, num_classes=model.n_domains).to(pose_pred.dtype)  # (B, D)

    def _dom_weighted_mean(val_t, wt_t):
        dims = tuple(range(1, val_t.ndim))
        num_b = (val_t * wt_t).sum(dim=dims)
        den_b = wt_t.sum(dim=dims)
        dom_num = (num_b[:, None] * dom_oh).sum(dim=0)
        dom_den = (den_b[:, None] * dom_oh).sum(dim=0)
        has_d = (dom_den > 1e-6).to(val_t.dtype)
        return ((dom_num / dom_den.clamp_min(1e-6)) * has_d).sum() / has_d.sum().clamp_min(1.0)

    err_abs = pose_pred - pose_true
    w_ee = is_ee[:, None, None, :, None] * hw * cw * cm_ctrl * v_5d
    w_obj = is_obj[:, None, None, :, None] * hw * cw * cm_dyn * v_5d

    l_state_ctrl = _dom_weighted_mean(_robust_sq_vec(err_abs / sc_ctrl, beta=huber_beta), w_ee)
    l_state_dyn = _dom_weighted_mean(_robust_sq_vec(err_abs / sc_dyn, beta=huber_beta), w_obj)

    disp_moved = ((pose_true[..., :3] - batch['ent_hist'][:, 2:3, None, :, :3]).norm(dim=-1, keepdim=True) > 0.015).float()
    w_pos_disp_obj = is_obj[:, None, None, :, None] * (1.0 + move_w_disp * disp_moved) * hw * cm_dyn[..., :3] * v_5d
    l_pos_disp_dyn = _dom_weighted_mean(_robust_sq_vec(err_abs[..., :3] / sc_dyn[..., :3], beta=huber_beta), w_pos_disp_obj)

    hw_p = hw[:, :, :, 0, 0][..., None]
    w_pro = has_pro[:, None, None, None] * hw_p * v_step[..., None]
    l_pro = _dom_weighted_mean(_robust_sq_vec((pro_pred - pro_true) / pro_sd, beta=huber_beta), w_pro.expand_as(pro_pred))

    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    pa = torch.tensor([p[0] for p in pairs], device=pose_pred.device)
    pb = torch.tensor([p[1] for p in pairs], device=pose_pred.device)
    v_pair = v_step[:, pa] * v_step[:, pb]
    v_pair_5d = v_pair[:, :, :, None, None]

    d_pred = pose_pred[:, pa] - pose_pred[:, pb]
    d_true = pose_true[:, pa] - pose_true[:, pb]
    d_err = d_pred - d_true

    dp_norm = d_true[..., :3].norm(dim=-1, keepdim=True)
    pair_moved = (dp_norm > 0.015).float()
    w_eff_obj = is_obj[:, None, None, :, None] * (1.0 + move_w_eff * pair_moved) * hw * cw * cm_dyn * v_pair_5d
    w_eff_ee = is_ee[:, None, None, :, None] * hw * cw * cm_ctrl * v_pair_5d

    l_eff_ctrl = _dom_weighted_mean(_robust_sq_vec(d_err / sc_eff_ctrl, beta=huber_beta), w_eff_ee)
    l_eff_dyn = _dom_weighted_mean(_robust_sq_vec(d_err / sc_eff_dyn, beta=huber_beta), w_eff_obj)

    w_pos_eff_obj = is_obj[:, None, None, :, None] * (1.0 + move_w_eff * pair_moved) * hw * cm_dyn[..., :3] * v_pair_5d
    l_pos_eff_dyn = _dom_weighted_mean(_robust_sq_vec(d_err[..., :3] / sc_eff_dyn[..., :3], beta=huber_beta), w_pos_eff_obj)

    w_rot_obj = is_obj[:, None, None, :, None] * (1.0 + move_w_eff * pair_moved) * hw * cm_dyn[..., 3:9] * v_pair_5d
    l_rot_eff_dyn = _dom_weighted_mean(_robust_sq_vec(d_err[..., 3:9] / sc_eff_dyn[..., 3:9], beta=huber_beta), w_rot_obj)

    w_pro_pair = has_pro[:, None, None, None] * hw_p * v_pair[..., None]
    dp_pro_err = (pro_pred[:, pa] - pro_pred[:, pb]) - (pro_true[:, pa] - pro_true[:, pb])
    l_eff_pro = _dom_weighted_mean(_robust_sq_vec(dp_pro_err / pro_sd, beta=huber_beta), w_pro_pair.expand_as(dp_pro_err))

    # Teacher-forced intermediate-block supervision (`valid_step_fut`-masked!)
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
            v_tf = (v_step[:, ks_tf, h_tf - 1] * v_step[:, ks_tf, h_tf])[:, :, None, None]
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
                gate_soft=gate_soft, gate_warmup=gate_warmup, exo_weight=exo_w, return_inv=False,
            )
            p_hat_tf = out_tf['pose'][:, 0, 0].unflatten(0, (b_sz, k_sub))
            p_tru_tf = pose_true[:, ks_tf, h_tf]
            p_prev_tf = xh_tf[:, 2].unflatten(0, (b_sz, k_sub))
            err_tf = p_hat_tf - p_tru_tf
            mv_tf = ((p_tru_tf[..., :3] - p_prev_tf[..., :3]).norm(dim=-1, keepdim=True) > 0.015).float()

            w_d_tf = is_obj[:, None, :, None] * (1.0 + move_w_disp * mv_tf) * cw[:, 0] * cm_dyn[:, 0] * v_tf
            w_c_tf = is_ee[:, None, :, None] * cw[:, 0] * cm_ctrl[:, 0] * v_tf
            tf_terms_d.append(_dom_weighted_mean(_robust_sq_vec(err_tf / sc_dyn[:, 0], beta=huber_beta), w_d_tf))
            tf_terms_c.append(_dom_weighted_mean(_robust_sq_vec(err_tf / sc_ctrl[:, 0], beta=huber_beta), w_c_tf))
        l_tf_dyn = torch.stack(tf_terms_d).mean()
        l_tf_ctrl = torch.stack(tf_terms_c).mean()

    # Domain-balanced contact sparsity (fully vectorized, ZERO CPU-GPU syncs!)
    if model.use_graph:
        v_ep = v_step[:, :, :, None, None]
        mc_5d = m_contact[:, None, None]
        ep_num_b = (ep * mc_5d * v_ep).sum(dim=(1, 2, 3, 4))
        ep_den_b = (mc_5d * v_ep).sum(dim=(1, 2, 3, 4))
        gp_num_b = (prior_g * m_contact).sum(dim=(1, 2))
        gp_den_b = m_contact.sum(dim=(1, 2))
        d_ep_den = (ep_den_b[:, None] * dom_oh).sum(dim=0)
        d_gp_den = (gp_den_b[:, None] * dom_oh).sum(dim=0)
        has_ep = (d_ep_den > 1e-6).to(pose_pred.dtype)
        has_gp = (d_gp_den > 1e-6).to(pose_pred.dtype)
        m_ep_d = (ep_num_b[:, None] * dom_oh).sum(dim=0) / d_ep_den.clamp_min(1.0)
        m_gp_d = (gp_num_b[:, None] * dom_oh).sum(dim=0) / d_gp_den.clamp_min(1.0)
        ep_pen = (F.relu(m_ep_d - 0.08) * has_ep).sum() / has_ep.sum().clamp_min(1.0)
        gp_pen = (F.relu(m_gp_d - 0.08) * has_gp).sum() / has_gp.sum().clamp_min(1.0)
        sp_ramp = min(1.0, max(0.0, (step - 500.0) / 800.0))
        l_sparse = sp_ramp * 0.030 * (ep_pen + gp_pen) + 1e-4 * (prior_g.pow(2).mean())
    else:
        l_sparse = pose_pred.new_zeros(())

    if model.use_inv_act and 'inv_act' in out:
        a_mean_tgt = batch['a_node_seq'][..., 1:].mean(dim=3)
        act_m = (batch['a_node_seq'][..., 0:1].mean(dim=3) > 0.5).float() * v_5d
        l_inv = ((out['inv_act'] - a_mean_tgt).pow(2) * act_m).sum() / (act_m.sum() * (ACT_DIM_NODE_S57 - 1)).clamp_min(1.0)
    else:
        l_inv = pose_pred.new_zeros(())

    loss = (
        2.5 * l_state_ctrl
        + 2.0 * l_state_dyn
        + 3.0 * l_pos_disp_dyn
        + 2.5 * l_pro
        + 3.5 * l_eff_ctrl
        + 5.0 * l_eff_dyn
        + 6.0 * l_pos_eff_dyn
        + 1.5 * l_rot_eff_dyn
        + 3.0 * l_eff_pro
        + 2.5 * l_tf_dyn
        + 1.2 * l_tf_ctrl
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
