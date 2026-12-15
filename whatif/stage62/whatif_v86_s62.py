"""Stage 62 Universal Neural Pure-Graph SCM (`WhatIf-v8.6`) — Per-Horizon Variance Normalization,
Uncorrupted Slot-Agnostic `M_kin`, Swept-Segment Conditional SE(2) `M_contact` & Multi-Start Supervision.

100% universal pure-graph architecture (ZERO benchmark-specific branches, ZERO hardcoded rigid-body laws,
ZERO test-set tuning, FULL 18D entity + 24D proprio native observations retained, strict disjoint masks
`M_kin ∩ M_contact = ∅`, strict zero-shortcut `PROPRIO -> OBJ == 0`):
  1. Per-Domain, Per-Horizon Variance Normalization (`scale_{dyn,ctrl,eff_dyn,eff_ctrl}_h[D, H, 18]`):
     Eliminates the 25x H5-vs-H1 MSE scale imbalance that caused FetchSlide H1 overshoot (`Amp 1.43`)
     and calibrates single-block internal step scales directly to `H=1` (`scale_*_h[:, 0]`).
  2. Uncorrupted Slot-Agnostic Robot Kinematics (`M_kin`, `width=224`, `kin_dropout=0.0`):
     - Removes `slot_emb` from `EE` self/kinematic nets so multi-limb fingers share weights cleanly across
       slot shifts (e.g. slots 1..3 vs 2..4) via role + geometry + action.
     - Feeds BOTH linear `x_cur.clamp(-10, 10)` and `symlog(x_cur)` plus action derivative `a_s - a_ps`.
     - Detaches `EE` state/kinematic impulse & `pro_n` at the `M_kin -> M_contact` boundary (`0.0` gradient
       leak from noisy contact loss into `M_kin`, gentle `0.15` reaction on `EE`), keeping forward causal
       propagation `PROPRIO --(M_kin)--> EE --(M_contact)--> OBJ` 100% intact!
  3. Swept-Segment Conditional SE(2)-Equivariant Contact Subnetwork (`M_contact`, `con_dim=64`, `edge_dim=128`):
     - Adds universal 3-point swept-segment midpoint (`tau=0.5`) dual-part surface clearances alongside
       endpoint (`tau=1.0`) and closest-point-of-approach (`r_cpa`) for fast sweeping contacts.
     - Small-init learnable residual gates on `delta_msg` (`0.15`) and `switch_msg` (`0.25`) + stronger
       contact regularization (`contact_dropout=0.25`, separate `wd=8e-3` on contact vs `2e-3` on `M_kin`)
       to curb overfitting while keeping 0 dead parameters.
     - Conditional gravity-aligned SE(2) equivariance on `M_contact` & object-side `NeuralExo` (away from
       degenerate `||r_xy|| < 1e-4` & `||v_xy|| < 1e-4` fallback `(1,0)`); fixed-base `M_kin` & proprio-side
       `NeuralExo` operate in world/joint coordinates.
  4. Strictly Causal Past-History `NeuralExo` + Exact 16-Key Single-Factor Parity:
     - Exact 16 `neural_exo_*` parameter keys instantiated LAST; `Full` vs `No-Exo` shared init diff = `0.0`.
  5. Multi-Start Dense 2-Block Rollout Supervision (`h_start in {1, 2, 3}`, all 4 branches) + Static
     `torch.compile(dynamic=False)` single-substep acceleration.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID
from whatif.stage57.official_py310_worker_s57 import (
    ACT_DIM_NODE_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    ROLE_DIM_S57,
    STATE_DIM_S57,
)
from whatif.stage57.whatif_v8_s57 import (
    BLOCK_STEPS_S57,
    extract_attr_s57,
    ortho_rot6,
    rot6_to_mat,
    symlog,
    world_to_local,
)
from whatif.stage60.whatif_v84_s60 import (
    _dual_part_surface_clearance,
    _robust_sq_vec,
    build_kinematic_and_contact_masks_s60,
)
from whatif.stage61.whatif_v85_s61 import (
    _apply_equivariant_rot_step,
    _body_vec_to_world,
    _equiv_softclip,
    _iso_xy_scale,
    _local_to_world_nodes,
    _rotmat_to_se2_6d,
    _se2_edge_basis,
    _se2_invariant_node_state,
    _se2_to_world,
    _world_to_se2,
    _world_vec_to_body,
)

HORIZON_S62 = 5


class PureNeuralSCMWhatIfV86(nn.Module):
    """Stage 62 Universal Neural Pure-Graph SCM (`WhatIf-v8.6`)."""

    def __init__(
        self,
        n_domains: int = 8,
        width: int = 224,
        con_dim: int = 64,
        edge_dim: int = 128,
        z_phys_dim: int = 16,
        dom_dim: int = 16,
        slot_dim: int = 16,
        n_hops: int = 2,
        n_substeps: int = BLOCK_STEPS_S57,
        exo_mode: str = 'neural',
        use_graph: bool = True,
        use_recurrent_mem: bool = True,
        use_delta_msg: bool = True,
        use_switch_msg: bool = True,
        use_inv_act: bool = True,
        dropout: float = 0.0,
        contact_dropout: float = 0.25,
    ):
        super().__init__()
        self.n_domains = int(n_domains)
        self.width = int(width)
        self.con_dim = int(con_dim)
        self.edge_dim = int(edge_dim)
        self.z_phys_dim = int(z_phys_dim)
        self.dom_dim = int(dom_dim)
        self.slot_dim = int(slot_dim)
        self.n_hops = int(n_hops)
        self.n_substeps = int(n_substeps)
        self.exo_mode = str(exo_mode)
        self.use_graph = bool(use_graph)
        self.use_recurrent_mem = bool(use_recurrent_mem)
        self.use_delta_msg = bool(use_delta_msg)
        self.use_switch_msg = bool(use_switch_msg)
        self.use_inv_act = bool(use_inv_act)
        self.dropout = float(dropout)
        self.contact_dropout = float(contact_dropout)
        self.attr_dim = ROLE_DIM_S57 + 12

        # Per-domain, per-horizon training-set scales (H=5) + 1-block internal scales (`scale_*_h[:, 0]`)
        self.register_buffer('scale_ctrl', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('scale_dyn', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('scale_eff_ctrl', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('scale_eff_dyn', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('scale_ctrl_h', torch.ones(n_domains, HORIZON_S62, STATE_DIM_S57))
        self.register_buffer('scale_dyn_h', torch.ones(n_domains, HORIZON_S62, STATE_DIM_S57))
        self.register_buffer('scale_eff_ctrl_h', torch.ones(n_domains, HORIZON_S62, STATE_DIM_S57))
        self.register_buffer('scale_eff_dyn_h', torch.ones(n_domains, HORIZON_S62, STATE_DIM_S57))
        self.register_buffer('ch_mask_ctrl', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('ch_mask_dyn', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('pro_mean', torch.zeros(n_domains, PROPRIO_DIM_S57))
        self.register_buffer('pro_std', torch.ones(n_domains, PROPRIO_DIM_S57))

        # Domain embedding ONLY (no `slot_emb` on EE or OBJ -> full weight sharing across multi-limb/multi-cube slots!)
        self.dom_emb = nn.Embedding(n_domains, dom_dim)

        # ---- 1. Decoupled Kinematics (`h_kin`, 224D) & Conditional SE(2)-Invariant Contact (`h_con`, 64D) Encoders ----
        # Kinematics node encoder receives BOTH linear clamped & symlog state (zero slot fragmentation!)
        kin_node_in = 2 * STATE_DIM_S57 + 3 + self.attr_dim + dom_dim
        self.kin_node_enc = nn.Sequential(
            nn.Linear(kin_node_in, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        # SE(2)-invariant contact node encoder (18D inv state + attr + dom)
        self.con_node_enc = nn.Sequential(
            nn.Linear(18 + self.attr_dim + dom_dim, con_dim),
            nn.LayerNorm(con_dim),
            nn.SiLU(),
            nn.Linear(con_dim, con_dim),
            nn.LayerNorm(con_dim),
            nn.SiLU(),
        )

        # ---- 2. Decoupled Past-History Abduction ----
        kin_ab_in = 2 * width + 2 * STATE_DIM_S57 + ACT_DIM_NODE_S57 + 2 * PROPRIO_DIM_S57 + dom_dim
        self.kin_abduct_enc = nn.Sequential(
            nn.Linear(kin_ab_in, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        self.mem_kin_gru = nn.GRUCell(width, width) if use_recurrent_mem else None
        self.z_kin_head = nn.Linear(width, z_phys_dim)

        # SE(2)-invariant contact abduction
        con_ab_in = 2 * con_dim + 18 + 18 + 1 + dom_dim
        self.con_abduct_enc = nn.Sequential(
            nn.Linear(con_ab_in, con_dim),
            nn.LayerNorm(con_dim),
            nn.SiLU(),
            nn.Linear(con_dim, con_dim),
            nn.LayerNorm(con_dim),
            nn.SiLU(),
        )
        self.mem_con_gru = nn.GRUCell(con_dim, con_dim) if use_recurrent_mem else None
        self.z_con_head = nn.Linear(con_dim, z_phys_dim)

        # ---- 3. Robot Self-Dynamics (EE & PROPRIO, Uncorrupted Slot-Agnostic) ----
        # EE self input: linear x_ee(18) + symlog x_ee(18) + linear v_carry(3) + symlog v_carry(3) + g_loc(3)
        #   + a_s(10) + a_ps(10) + (a_s - a_ps)(10) + attr(16) + h_k(224) + z_kin(16) + dom(16)
        ee_self_in = 2 * STATE_DIM_S57 + 6 + 3 + 3 * ACT_DIM_NODE_S57 + self.attr_dim + width + z_phys_dim + dom_dim
        self.ee_self_hid = nn.Sequential(
            nn.Linear(ee_self_in, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        self.ee_self_delta = nn.Linear(width, STATE_DIM_S57)
        self.ee_vel_damp = nn.Linear(width, 6)
        nn.init.normal_(self.ee_self_delta.weight, std=1e-3)
        nn.init.zeros_(self.ee_self_delta.bias)
        nn.init.normal_(self.ee_vel_damp.weight, std=1e-3)
        nn.init.constant_(self.ee_vel_damp.bias, 1.0)

        # PROPRIO self-dynamics (uncompressed normalized pro_n + action derivative)
        pro_self_in = PROPRIO_DIM_S57 + 3 * ACT_DIM_NODE_S57 + width + z_phys_dim + dom_dim
        self.proprio_self_hid = nn.Sequential(
            nn.Linear(pro_self_in, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
        )
        self.proprio_self_delta = nn.Linear(width, PROPRIO_DIM_S57)
        self.proprio_ret = nn.Linear(width, PROPRIO_DIM_S57)
        nn.init.normal_(self.proprio_self_delta.weight, std=1e-3)
        nn.init.zeros_(self.proprio_self_delta.bias)
        nn.init.normal_(self.proprio_ret.weight, std=1e-3)
        nn.init.constant_(self.proprio_ret.bias, 1.5)

        # ---- 4. Passive OBJ Conditional SE(2)-Equivariant Self-Dynamics ----
        obj_self_in = 18 + self.attr_dim + con_dim + z_phys_dim + dom_dim
        self.obj_self_hid = nn.Sequential(
            nn.Linear(obj_self_in, con_dim),
            nn.LayerNorm(con_dim),
            nn.SiLU(),
            nn.Linear(con_dim, con_dim),
            nn.LayerNorm(con_dim),
            nn.SiLU(),
        )
        self.obj_self_delta_loc = nn.Linear(con_dim, 15)
        self.obj_vel_damp = nn.Linear(con_dim, 6)
        nn.init.normal_(self.obj_self_delta_loc.weight, std=1e-3)
        nn.init.zeros_(self.obj_self_delta_loc.bias)
        nn.init.normal_(self.obj_vel_damp.weight, std=1e-3)
        nn.init.constant_(self.obj_vel_damp.bias, 1.2)

        # ---- 5. Disjoint Pure-Graph Subnetworks (`M_kin` + Swept-Segment SE(2) `M_contact`) ----
        if use_graph:
            # Stage B1: Kinematic edges `M_kin` (`PROPRIO <-> EE`, `EE <-> EE`, ZERO `OBJ`, NO `slot_emb`!)
            kin_edge_in = (
                9 + 4 * STATE_DIM_S57 + 2 * ACT_DIM_NODE_S57 + PROPRIO_DIM_S57
                + 2 * width + 2 * z_phys_dim + 2 * ROLE_DIM_S57 + dom_dim
            )
            self.kin_edge_enc = nn.Sequential(
                nn.Linear(kin_edge_in, width),
                nn.LayerNorm(width),
                nn.SiLU(),
                nn.Linear(width, width),
                nn.LayerNorm(width),
                nn.SiLU(),
            )
            self.kin_edge_gate = nn.Linear(width, 1)
            nn.init.constant_(self.kin_edge_gate.bias, 1.0)
            self.kin_impulse_head = nn.Sequential(
                nn.Linear(width + 6 + ACT_DIM_NODE_S57, width),
                nn.SiLU(),
                nn.Linear(width, STATE_DIM_S57),
            )
            nn.init.normal_(self.kin_impulse_head[-1].weight, std=1e-3)
            nn.init.zeros_(self.kin_impulse_head[-1].bias)
            self.pro_msg_head = nn.Sequential(
                nn.Linear(width + PROPRIO_DIM_S57, width),
                nn.SiLU(),
                nn.Linear(width, PROPRIO_DIM_S57),
            )
            nn.init.normal_(self.pro_msg_head[-1].weight, std=1e-3)
            nn.init.zeros_(self.pro_msg_head[-1].bias)
            self.kin_node_upd = nn.Sequential(
                nn.Linear(2 * width, width),
                nn.SiLU(),
                nn.Linear(width, width),
            )
            self.h_kin_norm = nn.LayerNorm(width)

            # Causal `PROPRIO --(M_kin)--> EE` posture context bridge (ZERO on OBJ!)
            self.pro_to_ee_con = nn.Sequential(
                nn.Linear(PROPRIO_DIM_S57 + dom_dim, con_dim),
                nn.LayerNorm(con_dim),
                nn.SiLU(),
                nn.Linear(con_dim, con_dim),
            )
            nn.init.normal_(self.pro_to_ee_con[-1].weight, std=1e-3)
            nn.init.zeros_(self.pro_to_ee_con[-1].bias)

            # Stage B2: Swept-Segment Conditional SE(2)-Equivariant Contact Subnetwork `M_contact`
            self.prior_graph_head = nn.Sequential(
                nn.Linear(2 * con_dim + 2 * z_phys_dim + 2 * ROLE_DIM_S57 + 9 + dom_dim, edge_dim),
                nn.LayerNorm(edge_dim),
                nn.SiLU(),
                nn.Linear(edge_dim, 1),
            )
            nn.init.constant_(self.prior_graph_head[-1].bias, -1.5)

            # `e_in` dimension:
            #   rel_p_q(3) + u_p_q(3) + rel_p_loc_i(3) + r_cpa_q(3) + r_cpa_loc_i(3)
            #   + r_mid_q(3) + r_mid_loc_i(3)                                 = 21
            #   + prox(5) + prox_cpa(5) + prox_mid(5)                         = 15
            #   + dual_part(rel:17, cpa:17, mid:17)                           = 51
            #   + r_i_in_q(6) + r_j_in_q(6) + r_rel_6(6) + g_loc_i(3) + g_loc_j(3) = 24
            #   + rel_v_q(3) + rel_v_loc_i(3) + v_src_q(3) + v_tgt_q(3) + d_kin_p_q(3) + dist_v(1) + closing(1) = 17
            #   + vlin_src_q(3) + vlin_tgt_q(3) + rel_vlin_q(3)               = 9
            #   + w_src_q(3) + w_tgt_q(3) + rel_vc_q(3) + vc_src_q(3)         = 12
            #   + z_i(1) + z_j(1) + aux_src(3) + aux_tgt(3) + a_src_norm(1)   = 9
            #   + hi_c(64) + hj_c(64) + zi_c(16) + zj_c(16) + ri(4) + rj(4) + prior_g(1) + de(16) = 185
            e_in_dim = 21 + 15 + 51 + 24 + 17 + 9 + 12 + 9 + 2 * con_dim + 2 * z_phys_dim + 2 * ROLE_DIM_S57 + 1 + dom_dim
            self.edge_enc = nn.Sequential(
                nn.Linear(e_in_dim, 2 * edge_dim),
                nn.LayerNorm(2 * edge_dim),
                nn.SiLU(),
                nn.Linear(2 * edge_dim, edge_dim),
                nn.LayerNorm(edge_dim),
                nn.SiLU(),
            )
            self.edge_gate = nn.Linear(edge_dim, 1)
            nn.init.constant_(self.edge_gate.bias, -1.2)

            self.base_msg = nn.Sequential(
                nn.Linear(edge_dim, edge_dim),
                nn.SiLU(),
                nn.Linear(edge_dim, con_dim),
            )
            if use_delta_msg:
                self.delta_msg = nn.Sequential(
                    nn.Linear(edge_dim + 9, edge_dim // 2),
                    nn.SiLU(),
                    nn.Linear(edge_dim // 2, con_dim),
                )
                self.delta_msg_scale = nn.Parameter(torch.tensor(0.15))
            if use_switch_msg:
                self.switch_msg = nn.Sequential(
                    nn.Linear(edge_dim + 2, edge_dim // 2),
                    nn.SiLU(),
                    nn.Linear(edge_dim // 2, con_dim),
                )
                self.switch_msg_scale = nn.Parameter(torch.tensor(0.25))

            # Equivariant impulse heads: `m_tot` + local geometry including midpoint swept features!
            # m_tot(64) + rel_p_q(3)+u_p_q(3)+rel_p_loc_i(3)+r_cpa_q(3)+r_cpa_loc_i(3)+r_mid_q(3)+r_mid_loc_i(3) [21]
            # + rel_v_q(3)+rel_v_loc_i(3)+v_src_q(3)+d_kin_p_q(3)+vlin_src_q(3)+vlin_tgt_q(3)+rel_vlin_q(3)+rel_vc_q(3)+vc_src_q(3)+closing(1) [28]
            # + u_i_q(3)+u_j_q(3)+u_ci_q(3)+u_cj_q(3)+u_mi_q(3)+u_mj_q(3)+gap_i(1)+gap_j(1)+gap_ci(1)+gap_cj(1)+gap_mi(1)+gap_mj(1) [24]
            imp_in_dim = con_dim + 21 + 28 + 24
            self.edge_imp_q_head = nn.Sequential(
                nn.Linear(imp_in_dim, edge_dim),
                nn.SiLU(),
                nn.Linear(edge_dim, 15),
            )
            self.edge_imp_loc_head = nn.Sequential(
                nn.Linear(imp_in_dim, edge_dim),
                nn.SiLU(),
                nn.Linear(edge_dim, 12),
            )
            nn.init.normal_(self.edge_imp_q_head[-1].weight, std=1e-3)
            nn.init.zeros_(self.edge_imp_q_head[-1].bias)
            nn.init.normal_(self.edge_imp_loc_head[-1].weight, std=1e-3)
            nn.init.zeros_(self.edge_imp_loc_head[-1].bias)

            self.con_node_upd = nn.Sequential(
                nn.Linear(2 * con_dim + 18, con_dim),
                nn.SiLU(),
                nn.Linear(con_dim, con_dim),
            )
            self.h_con_norm = nn.LayerNorm(con_dim)

        if use_inv_act:
            self.inv_act_head = nn.Sequential(
                nn.Linear(2 * STATE_DIM_S57 + width + dom_dim, width // 2),
                nn.SiLU(),
                nn.Linear(width // 2, ACT_DIM_NODE_S57 - 1),
            )

        # ---- 6. Strictly Causal Past-History `NeuralExo` (EXACTLY 16 keys, instantiated LAST!) ----
        if self.exo_mode == 'neural':
            self.neural_exo_enc = nn.Sequential(
                nn.Linear(con_dim + z_phys_dim + 36 + dom_dim, con_dim),
                nn.LayerNorm(con_dim),
                nn.SiLU(),
                nn.Linear(con_dim, con_dim),
            )
            self.neural_exo_head = nn.Linear(con_dim, 15)
            nn.init.normal_(self.neural_exo_head.weight, std=1e-3)
            nn.init.zeros_(self.neural_exo_head.bias)

            self.neural_exo_pro_enc = nn.Sequential(
                nn.Linear(width + z_phys_dim + 2 * PROPRIO_DIM_S57 + dom_dim, con_dim),
                nn.LayerNorm(con_dim),
                nn.SiLU(),
                nn.Linear(con_dim, con_dim),
            )
            self.neural_exo_pro_head = nn.Linear(con_dim, PROPRIO_DIM_S57)
            nn.init.normal_(self.neural_exo_pro_head.weight, std=1e-3)
            nn.init.zeros_(self.neural_exo_pro_head.bias)

        self._compiled_substep_fn = None

    def get_param_groups(self, lr: float, wd_kin: float = 2e-3, wd_con: float = 8e-3):
        """Universal decoupled weight decay: lighter on underfit `M_kin`, stronger on `M_contact`."""
        con_prefixes = (
            'con_node_enc', 'con_abduct_enc', 'mem_con_gru', 'z_con_head',
            'obj_self_', 'pro_to_ee_con', 'prior_graph_head', 'edge_enc',
            'edge_gate', 'base_msg', 'delta_msg', 'switch_msg',
            'edge_imp_', 'con_node_upd', 'h_con_norm', 'neural_exo_',
        )
        kin_decay, kin_nodecay, con_decay, con_nodecay = [], [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_con = any(name.startswith(pref) for pref in con_prefixes)
            no_wd = (p.ndim <= 1) or name.endswith('.bias') or ('norm' in name.lower())
            if is_con:
                (con_nodecay if no_wd else con_decay).append(p)
            else:
                (kin_nodecay if no_wd else kin_decay).append(p)
        groups = []
        if kin_decay:
            groups.append(dict(params=kin_decay, lr=lr, weight_decay=wd_kin))
        if kin_nodecay:
            groups.append(dict(params=kin_nodecay, lr=lr, weight_decay=0.0))
        if con_decay:
            groups.append(dict(params=con_decay, lr=lr, weight_decay=wd_con))
        if con_nodecay:
            groups.append(dict(params=con_nodecay, lr=lr, weight_decay=0.0))
        return groups

    def enable_compiled_substep(self, mode: str = 'default'):
        if self._compiled_substep_fn is None:
            self._compiled_substep_fn = torch.compile(self._one_substep, mode=mode, dynamic=False)

    def disable_compiled_substep(self):
        self._compiled_substep_fn = None

    @torch.no_grad()
    def fit_scales_s62(self, domain_data_dict):
        """Fit per-domain AND per-horizon (`H=0..4`) training scales STRICTLY on `train` split."""
        sc_c = torch.ones_like(self.scale_ctrl)
        sc_d = torch.ones_like(self.scale_dyn)
        se_c = torch.ones_like(self.scale_eff_ctrl)
        se_d = torch.ones_like(self.scale_eff_dyn)
        sc_ch = torch.ones_like(self.scale_ctrl_h)
        sc_dh = torch.ones_like(self.scale_dyn_h)
        se_ch = torch.ones_like(self.scale_eff_ctrl_h)
        se_dh = torch.ones_like(self.scale_eff_dyn_h)
        cm_c = torch.ones_like(self.ch_mask_ctrl)
        cm_d = torch.ones_like(self.ch_mask_dyn)
        pm = torch.zeros_like(self.pro_mean)
        ps = torch.ones_like(self.pro_std)

        pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        pa = torch.tensor([p[0] for p in pairs])
        pb = torch.tensor([p[1] for p in pairs])

        for dom, d in domain_data_dict.items():
            did = DOMAIN_TO_ID[dom]
            x0 = d['ent_hist'][:, 2]         # (N, 7, 18)
            xf = d['ent_fut']                # (N, 4, 5, 7, 18)
            role = d['role']                 # (N, 7, 4)
            v = d.get('valid_step_fut', torch.ones(xf.shape[:3])) > 0.5
            is_obj = role[0, :, 0] > 0.5
            is_ee = role[0, :, 1] > 0.5

            disp = xf - x0[:, None, None]    # (N, 4, 5, 7, 18)
            eff = xf[:, pa] - xf[:, pb]      # (N, 6, 5, 7, 18)
            v_p = v[:, pa] & v[:, pb]        # (N, 6, 5)

            for h in range(HORIZON_S62):
                vh = v[:, :, h]
                vph = v_p[:, :, h]
                if is_ee.any():
                    de_h = disp[:, :, h][vh][:, is_ee].reshape(-1, STATE_DIM_S57)
                    ee_h = eff[:, :, h][vph][:, is_ee].reshape(-1, STATE_DIM_S57)
                    sc_ch[did, h] = de_h.pow(2).mean(dim=0).sqrt().clamp(0.05, 8.0)
                    se_ch[did, h] = ee_h.pow(2).mean(dim=0).sqrt().clamp(0.05, 8.0)
                if is_obj.any():
                    do_h = disp[:, :, h][vh][:, is_obj].reshape(-1, STATE_DIM_S57)
                    eo_h = eff[:, :, h][vph][:, is_obj].reshape(-1, STATE_DIM_S57)
                    sc_dh[did, h] = do_h.pow(2).mean(dim=0).sqrt().clamp(0.05, 8.0)
                    se_dh[did, h] = eo_h.pow(2).mean(dim=0).sqrt().clamp(0.05, 8.0)

            # Internal single-block step scale calibrated to H1 (`h=0`), NOT pooled H1..H5!
            sc_c[did] = sc_ch[did, 0]
            sc_d[did] = sc_dh[did, 0]
            se_c[did] = se_ch[did, 0]
            se_d[did] = se_dh[did, 0]

            if is_ee.any():
                de_all = disp[v][:, is_ee].reshape(-1, STATE_DIM_S57)
                cm_c[did] = (de_all.abs().amax(dim=0) > 1e-4).to(cm_c.dtype)
            if is_obj.any():
                do_all = disp[v][:, is_obj].reshape(-1, STATE_DIM_S57)
                cm_d[did] = (do_all.abs().amax(dim=0) > 1e-4).to(cm_d.dtype)

            pro_all = torch.cat([d['pro_hist'].reshape(-1, PROPRIO_DIM_S57), d['pro_fut'][v].reshape(-1, PROPRIO_DIM_S57)], dim=0)
            pm[did] = pro_all.mean(dim=0)
            ps[did] = pro_all.std(dim=0).clamp(0.05, 50.0)

        self.scale_ctrl.copy_(sc_c.to(self.scale_ctrl.device))
        self.scale_dyn.copy_(sc_d.to(self.scale_dyn.device))
        self.scale_eff_ctrl.copy_(se_c.to(self.scale_eff_ctrl.device))
        self.scale_eff_dyn.copy_(se_d.to(self.scale_eff_dyn.device))
        self.scale_ctrl_h.copy_(sc_ch.to(self.scale_ctrl_h.device))
        self.scale_dyn_h.copy_(sc_dh.to(self.scale_dyn_h.device))
        self.scale_eff_ctrl_h.copy_(se_ch.to(self.scale_eff_ctrl_h.device))
        self.scale_eff_dyn_h.copy_(se_dh.to(self.scale_eff_dyn_h.device))
        self.ch_mask_ctrl.copy_(cm_c.to(self.ch_mask_ctrl.device))
        self.ch_mask_dyn.copy_(cm_d.to(self.ch_mask_dyn.device))
        self.pro_mean.copy_(pm.to(self.pro_mean.device))
        self.pro_std.copy_(ps.to(self.pro_std.device))

    def norm_pro(self, pro, dom_id):
        return (pro - self.pro_mean[dom_id]) / self.pro_std[dom_id]

    def denorm_pro(self, pro_n, dom_id):
        return pro_n * self.pro_std[dom_id] + self.pro_mean[dom_id]

    def _encode_kin_nodes(self, x, v_carry, attr, valid, dom_emb_bn):
        is_obj = attr[..., 0:1]
        x_in = torch.cat([x[..., 0:2] * (1.0 - is_obj), x[..., 2:]], dim=-1)
        feat = torch.cat([x_in.clamp(-10.0, 10.0), symlog(x_in), symlog(v_carry), attr, dom_emb_bn], dim=-1)
        return self.kin_node_enc(feat) * valid.unsqueeze(-1)

    def _encode_con_nodes(self, x, v_carry, attr, valid, dom_emb_bn):
        is_obj = attr[..., 0:1]
        inv = _se2_invariant_node_state(x, v_carry, is_obj)
        feat = torch.cat([inv, attr, dom_emb_bn], dim=-1)
        return self.con_node_enc(feat) * valid.unsqueeze(-1)

    def _rbf_prox(self, dist_sq, dist_p):
        p0 = torch.exp(-dist_sq / (2.0 * 0.20 * 0.20))
        p1 = torch.exp(-dist_sq / (2.0 * 0.60 * 0.60))
        p2 = torch.exp(-dist_sq / (2.0 * 1.50 * 1.50))
        p3 = torch.exp(-dist_sq / (2.0 * 3.50 * 3.50))
        p4 = torch.exp(-dist_p / 6.0)
        return torch.cat([p0, p1, p2, p3, p4], dim=-1)

    def _abduct_one_transition(
        self, x_prev, x_curr, pro_prev, pro_curr, a_blk_node, attr, valid, dom_id,
        prev_mem_kin=None, prev_mem_con=None, has_prev=None,
    ):
        b, n, _ = x_curr.shape
        if has_prev is None:
            hp = torch.ones((b, 1, 1), device=x_curr.device, dtype=x_curr.dtype)
        else:
            hp = has_prev.to(x_curr.dtype).view(b, 1, 1)

        is_obj = attr[..., 0:1]
        is_pro = attr[..., 3:4]
        de_bn = self.dom_emb(dom_id)[:, None, :].expand(b, n, self.dom_dim)
        v_carry = (x_curr[..., 0:3] - x_prev[..., 0:3]) * hp

        h_kin_p = self._encode_kin_nodes(x_prev, torch.zeros_like(v_carry), attr, valid, de_bn)
        h_kin_c = self._encode_kin_nodes(x_curr, v_carry, attr, valid, de_bn)
        dx_k = (x_curr - x_prev) * hp
        a_mean = a_blk_node.mean(dim=1) * hp
        pro_prev_n = self.norm_pro(pro_prev, dom_id).clamp(-10.0, 10.0)
        pro_curr_n = self.norm_pro(pro_curr, dom_id).clamp(-10.0, 10.0)
        dpro = (pro_curr_n - pro_prev_n) * hp.squeeze(-1)
        pro_bn = pro_curr_n[:, None, :].expand(b, n, PROPRIO_DIM_S57) * is_pro
        dpro_bn = dpro[:, None, :].expand(b, n, PROPRIO_DIM_S57) * is_pro

        x_curr_k = torch.cat([x_curr[..., 0:2] * (1.0 - is_obj), x_curr[..., 2:]], dim=-1)
        obs_kin = self.kin_abduct_enc(torch.cat([
            h_kin_p, h_kin_c, symlog(dx_k), symlog(x_curr_k), a_mean, pro_bn, dpro_bn, de_bn,
        ], dim=-1)) * valid.unsqueeze(-1)
        if self.mem_kin_gru is not None:
            if prev_mem_kin is None:
                prev_mem_kin = torch.zeros_like(obs_kin)
            mem_kin = self.mem_kin_gru(obs_kin.reshape(b * n, self.width), prev_mem_kin.reshape(b * n, self.width)).reshape(b, n, self.width)
            mem_kin = mem_kin * valid.unsqueeze(-1)
        else:
            mem_kin = obs_kin

        h_con_p = self._encode_con_nodes(x_prev, torch.zeros_like(v_carry), attr, valid, de_bn)
        h_con_c = self._encode_con_nodes(x_curr, v_carry, attr, valid, de_bn)
        inv_prev = _se2_invariant_node_state(x_prev, torch.zeros_like(v_carry), is_obj)
        inv_curr = _se2_invariant_node_state(x_curr, v_carry, is_obj)
        inv_diff = (inv_curr - inv_prev) * hp
        a_norm = a_mean[..., 1:].norm(dim=-1, keepdim=True)
        obs_con = self.con_abduct_enc(torch.cat([
            h_con_p, h_con_c, inv_curr, inv_diff, a_norm, de_bn,
        ], dim=-1)) * valid.unsqueeze(-1)
        if self.mem_con_gru is not None:
            if prev_mem_con is None:
                prev_mem_con = torch.zeros_like(obs_con)
            mem_con = self.mem_con_gru(obs_con.reshape(b * n, self.con_dim), prev_mem_con.reshape(b * n, self.con_dim)).reshape(b, n, self.con_dim)
            mem_con = mem_con * valid.unsqueeze(-1)
        else:
            mem_con = obs_con

        return mem_kin, mem_con, h_kin_c, h_con_c, v_carry, de_bn, inv_curr, inv_diff, pro_curr_n, dpro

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
        mem_k, mem_c, _, _, _, _, _, _, _, _ = self._abduct_one_transition(
            ent_hist[:, 0], ent_hist[:, 1], pro_hist[:, 0], pro_hist[:, 1], act_hist_node[:, 0],
            attr, valid, dom_id, prev_mem_kin=pm_k, prev_mem_con=pm_c, has_prev=hv01,
        )
        mem_k, mem_c, h_kin0, h_con0, v_carry0, de_bn, inv_c, inv_d, pro_cn, dpro = self._abduct_one_transition(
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
            zi = z_con[:, :, None, :].expand(b, n, n, self.z_phys_dim)
            zj = z_con[:, None, :, :].expand(b, n, n, self.z_phys_dim)
            ri = role[:, :, None, :].expand(b, n, n, ROLE_DIM_S57)
            rj = role[:, None, :, :].expand(b, n, n, ROLE_DIM_S57)
            de = de_bn[:, :, None, :].expand(b, n, n, self.dom_dim)
            g_in = torch.cat([hi, hj, zi, zj, ri, rj, rel_p_q, rel_v_q, dist, speed, closing, de], dim=-1)
            prior_g = torch.sigmoid(self.prior_graph_head(g_in).squeeze(-1)) * m_contact
        else:
            prior_g = ent_hist.new_zeros((b, n, n))

        u_exo_node, u_exo_pro = None, None
        if self.exo_mode == 'neural':
            u_exo_node = self.neural_exo_enc(torch.cat([h_con0, z_con, inv_c, inv_d, de_bn], dim=-1)) * valid.unsqueeze(-1)
            u_exo_pro = self.neural_exo_pro_enc(torch.cat([h_kin0[:, 6], z_kin[:, 6], pro_cn, dpro, de_bn[:, 6]], dim=-1))

        return dict(
            h_kin0=h_kin0, h_con0=h_con0, z_kin=z_kin, z_con=z_con, v_carry0=v_carry0,
            dom_emb_bn=de_bn, m_kin=m_kin, m_contact=m_contact, prior_g=prior_g,
            mem=(mem_k, mem_c), u_exo_node=u_exo_node, u_exo_pro=u_exo_pro,
        )

    def _one_substep(
        self,
        x_cur, pro_n, h_k, h_c, v_carry, a_s, a_ps,
        attr, valid, de_bn, sc_ctrl_bn, sc_dyn_bn, sc_node_bn,
        is_obj, is_ee, is_pro, movable, is_actuated, has_pro_slot,
        parts_bk, pmask_bk, m_kin, m_contact, prior_g,
        ri, rj, is_pro_j, de_ij, zi_k, zj_k, zi_c, zj_c, z_kin, z_con,
        prev_ep, prev_rel_p_q, prev_rel_v_q, has_prev_t, gate_soft_t, gate_warmup_t,
    ):
        bk, n, _ = x_cur.shape
        dt_sub = 1.0 / float(self.n_substeps)
        dt_h_kin = 0.35
        dt_h_con = 0.22
        sclip = 16.0

        p_before = x_cur[..., 0:3]
        R_before = rot6_to_mat(ortho_rot6(x_cur[..., 3:9]))
        g_loc_self = R_before[..., 2, :]
        da_s = a_s - a_ps

        # ---- Phase A1: Uncorrupted Slot-Agnostic Robot `EE` Self-Dynamics ----
        x_ee_in = torch.cat([x_cur[..., 0:2] * (1.0 - is_obj), x_cur[..., 2:]], dim=-1)
        ee_in = torch.cat([
            x_ee_in.clamp(-10.0, 10.0), symlog(x_ee_in),
            v_carry.clamp(-10.0, 10.0), symlog(v_carry), g_loc_self,
            a_s, a_ps, da_s, attr, h_k, z_kin, de_bn,
        ], dim=-1)
        h_ee_s = self.ee_self_hid(ee_in)
        if self.training and self.dropout > 0.0:
            h_ee_s = F.dropout(h_ee_s, p=self.dropout, training=True)
        d_ee_s = (sclip * sc_ctrl_bn) * torch.tanh(self.ee_self_delta(h_ee_s) / sclip) * is_ee
        ret_ee_v = torch.sigmoid(self.ee_vel_damp(h_ee_s))
        h_k = (h_k + dt_h_kin * h_ee_s * is_ee) * valid.unsqueeze(-1)

        # ---- Phase A2: Passive `OBJ` Conditional SE(2)-Equivariant Self-Dynamics ----
        inv_obj = _se2_invariant_node_state(x_cur, v_carry, is_obj)
        h_obj_s = self.obj_self_hid(torch.cat([inv_obj, attr, h_c, z_con, de_bn], dim=-1))
        if self.training and self.contact_dropout > 0.0:
            h_obj_s = F.dropout(h_obj_s, p=0.5 * self.contact_dropout, training=True)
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
        h_c = (h_c + dt_h_con * h_obj_s * is_obj) * valid.unsqueeze(-1)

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
        pro_in = torch.cat([pro_n.clamp(-10.0, 10.0), a_s[:, 6], a_ps[:, 6], da_s[:, 6], h_k[:, 6], z_kin[:, 6], de_bn[:, 6]], dim=-1)
        hp_self = self.proprio_self_hid(pro_in)
        if self.training and self.dropout > 0.0:
            hp_self = F.dropout(hp_self, p=self.dropout, training=True)
        ret_pro = torch.sigmoid(self.proprio_ret(hp_self))
        pro_next = ret_pro * pro_n + self.proprio_self_delta(hp_self) * dt_sub
        pro_n = (pro_next * has_pro_slot + pro_n * (1.0 - has_pro_slot)).clamp(-12.0, 12.0)
        h_k = (h_k + dt_h_kin * is_pro * hp_self.unsqueeze(-2)) * valid.unsqueeze(-1)

        ep_sub_acc = x_cur.new_zeros((bk, n, n))
        ep_sub_max = x_cur.new_zeros((bk, n, n))

        # ---- Phase B: Sequential Disjoint Pure-Graph Propagation ----
        if self.use_graph:
            # Stage B1: Kinematic Subgraph `M_kin` (slot-agnostic, linear + symlog!)
            pos_k = x_cur[..., 0:3]
            v_live_k = (pos_k - p_before) / dt_sub
            rel_pk = pos_k[:, None, :, :] - pos_k[:, :, None, :]
            rel_vk = v_live_k[:, None, :, :] - v_live_k[:, :, None, :]
            rel_vck = v_carry[:, None, :, :] - v_carry[:, :, None, :]
            x_lin_k = x_cur.clamp(-10.0, 10.0)
            x_sym_k = symlog(x_cur)
            xsl_k = x_lin_k[:, None, :, :].expand(bk, n, n, STATE_DIM_S57)
            xtl_k = x_lin_k[:, :, None, :].expand(bk, n, n, STATE_DIM_S57)
            xss_k = x_sym_k[:, None, :, :].expand(bk, n, n, STATE_DIM_S57)
            xts_k = x_sym_k[:, :, None, :].expand(bk, n, n, STATE_DIM_S57)
            as_k = a_s[:, None, :, :].expand(bk, n, n, ACT_DIM_NODE_S57)
            at_k = a_s[:, :, None, :].expand(bk, n, n, ACT_DIM_NODE_S57)
            pro_src_k = pro_n.clamp(-10.0, 10.0)[:, None, None, :].expand(bk, n, n, PROPRIO_DIM_S57) * is_pro_j
            hi_k = h_k[:, :, None, :].expand(bk, n, n, self.width)
            hj_k = h_k[:, None, :, :].expand(bk, n, n, self.width)

            kin_in = torch.cat([
                rel_pk, rel_vk, rel_vck, xsl_k, xtl_k, xss_k, xts_k, as_k, at_k, pro_src_k,
                hi_k, hj_k, zi_k, zj_k, ri, rj, de_ij,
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
                h_k + dt_h_kin * self.kin_node_upd(torch.cat([h_k, k_agg], dim=-1)) * is_actuated
            ) * valid.unsqueeze(-1)

            # Detach `EE` kinematics & `pro_n` entering `M_contact` (`0.0` gradient leak into `M_kin`,
            # while 100% preserving forward causal chain `PROPRIO -> EE -> OBJ`!)
            x_for_con = is_ee * x_cur.detach() + (1.0 - is_ee) * x_cur
            p_before_con = is_ee * p_before.detach() + (1.0 - is_ee) * p_before
            v_live_ee = (x_for_con[..., 0:3] - p_before_con) / dt_sub
            d_kin_con = is_ee * (d_kin[..., 0:3].detach() / dt_sub)
            h_c_ee = self._encode_con_nodes(
                x_for_con, is_ee * v_live_ee + (1.0 - is_ee) * v_carry, attr, valid, de_bn,
            )
            has_pro_kin_ee = (m_kin[:, :, 6:7] > 0.5).to(x_cur.dtype) * is_ee
            pro_ee_ctx = self.pro_to_ee_con(torch.cat([pro_n.detach().clamp(-10.0, 10.0), de_bn[:, 0]], dim=-1))
            h_c_ee = h_c_ee + has_pro_kin_ee * pro_ee_ctx.unsqueeze(-2)
            h_c = (is_obj * h_c + (1.0 - is_obj) * h_c_ee) * valid.unsqueeze(-1)
            rel_p0 = p_before_con[:, None, :, :] - p_before_con[:, :, None, :]

            # Stage B2: Swept-Segment Conditional SE(2)-Equivariant Contact Subgraph `M_contact`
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

                # Universal swept-segment midpoint (`tau = 0.5`)!
                r_mid = 0.5 * (rel_p0 + rel_p)
                mid_sq = (r_mid * r_mid).sum(dim=-1, keepdim=True)
                mid_d = (mid_sq + 1e-6).sqrt()
                prox_mid = self._rbf_prox(mid_sq, mid_d)

                rel_p_loc_i = world_to_local(r6_orth, rel_p)
                r_cpa_loc_i = world_to_local(r6_orth, r_cpa)
                r_mid_loc_i = world_to_local(r6_orth, r_mid)
                rel_p_loc_j = world_to_local(r6_orth, -rel_p.transpose(1, 2)).transpose(1, 2)
                r_cpa_loc_j = world_to_local(r6_orth, -r_cpa.transpose(1, 2)).transpose(1, 2)
                r_mid_loc_j = world_to_local(r6_orth, -r_mid.transpose(1, 2)).transpose(1, 2)

                gap_i, u_i, prox_i, gap_j, u_j, prox_j, gap_min = _dual_part_surface_clearance(
                    rel_p_loc_i, rel_p_loc_j, parts_bk, pmask_bk,
                )
                gap_ci, u_ci, prox_ci, gap_cj, u_cj, prox_cj, gap_cpa_min = _dual_part_surface_clearance(
                    r_cpa_loc_i, r_cpa_loc_j, parts_bk, pmask_bk,
                )
                gap_mi, u_mi, prox_mi, gap_mj, u_mj, prox_mj, gap_mid_min = _dual_part_surface_clearance(
                    r_mid_loc_i, r_mid_loc_j, parts_bk, pmask_bk,
                )

                rel_p_q = _world_to_se2(rel_p, er_x, er_y)
                u_p_q = _world_to_se2(u_p, er_x, er_y)
                r_cpa_q = _world_to_se2(r_cpa, er_x, er_y)
                r_mid_q = _world_to_se2(r_mid, er_x, er_y)
                dr_seg_q = _world_to_se2(dr_seg, er_x, er_y)

                u_i_q = _world_to_se2(_local_to_world_nodes(R_all, u_i), er_x, er_y)
                u_ci_q = _world_to_se2(_local_to_world_nodes(R_all, u_ci), er_x, er_y)
                u_mi_q = _world_to_se2(_local_to_world_nodes(R_all, u_mi), er_x, er_y)
                R_j_exp = R_all[:, None, :, :, :].expand(bk, n, n, 3, 3)
                R_i_exp = R_all[:, :, None, :, :].expand(bk, n, n, 3, 3)
                u_j_q = _world_to_se2(torch.einsum('bnmpq,bnmq->bnmp', R_j_exp, u_j), er_x, er_y)
                u_cj_q = _world_to_se2(torch.einsum('bnmpq,bnmq->bnmp', R_j_exp, u_cj), er_x, er_y)
                u_mj_q = _world_to_se2(torch.einsum('bnmpq,bnmq->bnmp', R_j_exp, u_mj), er_x, er_y)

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
                    rel_p_q, u_p_q, rel_p_loc_i, r_cpa_q, r_cpa_loc_i, r_mid_q, r_mid_loc_i,
                    prox, prox_cpa, prox_mid,
                    gap_i, u_i_q, prox_i, gap_j, u_j_q, prox_j, gap_min,
                    gap_ci, u_ci_q, prox_ci, gap_cj, u_cj_q, prox_cj, gap_cpa_min,
                    gap_mi, u_mi_q, prox_mi, gap_mj, u_mj_q, prox_mj, gap_mid_min,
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
                    m_tot = m_tot + self.delta_msg_scale * self.delta_msg(torch.cat([e_feat, d_rp_q, d_rv_q, dr_seg_q], dim=-1))
                if self.use_switch_msg:
                    d_ep = (ep_c - prev_ep) * has_prev_t.squeeze(-1)
                    m_tot = m_tot + self.switch_msg_scale * self.switch_msg(torch.cat([e_feat, ep_c.unsqueeze(-1), d_ep.unsqueeze(-1)], dim=-1))

                prev_ep = ep_c
                prev_rel_p_q = rel_p_q
                prev_rel_v_q = rel_v_q
                has_prev_t = torch.ones_like(has_prev_t)

                imp_in = torch.cat([
                    m_tot, rel_p_q, u_p_q, rel_p_loc_i, r_cpa_q, r_cpa_loc_i, r_mid_q, r_mid_loc_i,
                    rel_v_q, rel_v_loc_i, v_src_q, d_kin_p_q, vlin_src_q, vlin_tgt_q, rel_vlin_q,
                    rel_vc_q, vc_src_q, closing,
                    u_i_q, u_j_q, u_ci_q, u_cj_q, u_mi_q, u_mj_q,
                    gap_i, gap_j, gap_ci, gap_cj, gap_mi, gap_mj,
                ], dim=-1)
                dq = self.edge_imp_q_head(imp_in)
                dloc = self.edge_imp_loc_head(imp_in)

                dp_w = _se2_to_world(dq[..., 0:3], er_x, er_y) + _local_to_world_nodes(R_all, dloc[..., 0:3])
                dth_w = _se2_to_world(dq[..., 3:6], er_x, er_y) + _local_to_world_nodes(R_all, dloc[..., 3:6])
                dv_w = _se2_to_world(dq[..., 6:9], er_x, er_y) + _local_to_world_nodes(R_all, dloc[..., 6:9])
                dw_w = _se2_to_world(dq[..., 9:12], er_x, er_y) + _local_to_world_nodes(R_all, dloc[..., 9:12])
                daux = dq[..., 12:15]

                react_scale = is_obj + 0.15 * is_ee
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
                # Update `x_for_con` for hop 2 (still detached on EE!)
                x_for_con = is_ee * x_cur.detach() + (1.0 - is_ee) * x_cur

                m_agg = (m_tot * ep_c_u).sum(dim=-2)
                inv_after = _se2_invariant_node_state(x_for_con, v_carry, is_obj)
                h_c_next = self.h_con_norm(
                    h_c + dt_h_con * self.con_node_upd(torch.cat([h_c, m_agg, inv_after], dim=-1)) * is_obj
                )
                h_c = (is_obj * h_c_next + (1.0 - is_obj) * h_c) * valid.unsqueeze(-1)

        v_step = (x_cur[..., 0:3] - p_before) / dt_sub
        v_carry = (0.55 * v_carry + 0.45 * v_step) * movable
        return x_cur, pro_n, h_k, h_c, v_carry, prev_ep, prev_rel_p_q, prev_rel_v_q, has_prev_t, ep_sub_acc, ep_sub_max

    def _step_one_block(
        self, x_init, pro_init, a_blk_node, attr, valid, dom_id, h_kin, h_con, z_kin, z_con, v_carry,
        dom_emb_bn, m_kin, m_contact, prior_g,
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
        de_ij = dom_emb_bn[:, :, None, :].expand(bk, n, n, self.dom_dim)
        zi_k = z_kin[:, :, None, :].expand(bk, n, n, self.z_phys_dim)
        zj_k = z_kin[:, None, :, :].expand(bk, n, n, self.z_phys_dim)
        zi_c = z_con[:, :, None, :].expand(bk, n, n, self.z_phys_dim)
        zj_c = z_con[:, None, :, :].expand(bk, n, n, self.z_phys_dim)

        step_fn = self._compiled_substep_fn if self._compiled_substep_fn is not None else self._one_substep
        for sub in range(self.n_substeps):
            a_s = a_blk_node[:, sub]
            (
                x_cur, pro_n, h_k, h_c, v_carry,
                prev_ep, prev_rel_p_q, prev_rel_v_q, has_prev_t, ep_sub_acc, ep_sub_max,
            ) = step_fn(
                x_cur, pro_n, h_k, h_c, v_carry, a_s, a_prev_s,
                attr, valid, dom_emb_bn, sc_ctrl_bn, sc_dyn_bn, sc_node_bn,
                is_obj, is_ee, is_pro, movable, is_actuated, has_pro_slot,
                parts_bk, pmask_bk, m_kin, m_contact, prior_g,
                ri, rj, is_pro_j, de_ij, zi_k, zj_k, zi_c, zj_c, z_kin, z_con,
                prev_ep, prev_rel_p_q, prev_rel_v_q, has_prev_t, gate_soft_t, gate_warmup_t,
            )
            ep_accum = ep_accum + ep_sub_acc
            ep_max = torch.maximum(ep_max, ep_sub_max)
            a_prev_s = a_s

        # Strictly causal past-history `NeuralExo` block-level correction
        if self.exo_mode == 'neural' and (u_exo_node is not None) and (exo_weight > 0.0):
            exo_raw = self.neural_exo_head(u_exo_node)
            R_fin = rot6_to_mat(ortho_rot6(x_cur[..., 3:9]))
            dp_exo = _iso_xy_scale(sc_node_bn[..., 0:3]) * _equiv_softclip(_body_vec_to_world(R_fin, exo_raw[..., 0:3]), 2.5)
            dth_exo = _equiv_softclip(_body_vec_to_world(R_fin, exo_raw[..., 3:6]), 0.5)
            dv_exo = _iso_xy_scale(sc_node_bn[..., 9:12]) * _equiv_softclip(_body_vec_to_world(R_fin, exo_raw[..., 6:9]), 2.5)
            dw_exo = _iso_xy_scale(sc_node_bn[..., 12:15]) * _equiv_softclip(_body_vec_to_world(R_fin, exo_raw[..., 9:12]), 2.5)
            daux_exo = (2.5 * sc_node_bn[..., 15:18]) * torch.tanh(exo_raw[..., 12:15] / 2.5)
            ew = float(exo_weight)
            r6_exo = _apply_equivariant_rot_step(R_fin, ew * dth_exo * is_obj)
            x_cur = torch.cat([
                x_cur[..., 0:3] + ew * dp_exo,
                is_obj * r6_exo + (1.0 - is_obj) * x_cur[..., 3:9],
                x_cur[..., 9:12] + ew * dv_exo,
                x_cur[..., 12:15] + ew * dw_exo,
                x_cur[..., 15:18] + ew * daux_exo,
            ], dim=-1) * movable + x_cur * (1.0 - movable)
            if u_exo_pro is not None:
                pro_n = (pro_n + ew * 0.5 * torch.tanh(self.neural_exo_pro_head(u_exo_pro)) * has_pro_slot).clamp(-12.0, 12.0)

        # Normalize rot6 + zero unobserved channels
        r6_fin = ortho_rot6(x_cur[..., 3:9])
        cm_ctrl_bn = self.ch_mask_ctrl[dom_id][:, None, :].expand(bk, n, STATE_DIM_S57)
        cm_dyn_bn = self.ch_mask_dyn[dom_id][:, None, :].expand(bk, n, STATE_DIM_S57)
        cm_bn = is_obj * cm_dyn_bn + (1.0 - is_obj) * cm_ctrl_bn
        x_raw_fin = torch.cat([x_cur[..., 0:3], r6_fin, x_cur[..., 9:18]], dim=-1) * movable + x_cur * (1.0 - movable)
        x_cur = x_raw_fin * cm_bn + x_init * (1.0 - cm_bn)

        pro_out = self.denorm_pro(pro_n, dom_id) * has_pro_slot
        e_prob_blk = ep_accum / float(ep_count)
        return x_cur, pro_out, h_k, h_c, v_carry, e_prob_blk, ep_max

    def rollout_from_cache(
        self, x0, pro0, a_node_seq, attr, valid, dom_id, cache,
        gate_soft=0.25, gate_warmup=False, exo_weight=1.0, return_inv=False,
    ):
        b_sz, k_cnt, h_len = a_node_seq.shape[:3]
        bk = b_sz * k_cnt
        n = x0.shape[1]

        def _exp_b(t):
            return t[:, None].expand(b_sz, k_cnt, *t.shape[1:]).reshape(bk, *t.shape[1:])

        x_cur = _exp_b(x0)
        pro_cur = _exp_b(pro0)
        attr_bk = _exp_b(attr)
        valid_bk = _exp_b(valid)
        dom_bk = _exp_b(dom_id)
        h_k = _exp_b(cache['h_kin0'])
        h_c = _exp_b(cache['h_con0'])
        z_k = _exp_b(cache['z_kin'])
        z_c = _exp_b(cache['z_con'])
        v_carry = _exp_b(cache['v_carry0'])
        de_bn = _exp_b(cache['dom_emb_bn'])
        m_kin = _exp_b(cache['m_kin'])
        m_contact = _exp_b(cache['m_contact'])
        prior_g = _exp_b(cache['prior_g'])
        u_exo_node = _exp_b(cache['u_exo_node']) if cache.get('u_exo_node') is not None else None
        u_exo_pro = _exp_b(cache['u_exo_pro']) if cache.get('u_exo_pro') is not None else None

        a_flat = a_node_seq.reshape(bk, h_len, self.n_substeps, n, ACT_DIM_NODE_S57)
        poses, pros, eps, ep_maxs, invs = [], [], [], [], []
        for hi in range(h_len):
            x_prev = x_cur
            ew_h = float(exo_weight) * (0.7 ** hi) if (self.exo_mode == 'neural' and exo_weight > 0.0) else 0.0
            x_cur, pro_cur, h_k, h_c, v_carry, ep_b, epm_b = self._step_one_block(
                x_cur, pro_cur, a_flat[:, hi], attr_bk, valid_bk, dom_bk,
                h_k, h_c, z_k, z_c, v_carry, de_bn, m_kin, m_contact, prior_g,
                gate_soft=gate_soft, gate_warmup=gate_warmup,
                u_exo_node=u_exo_node, u_exo_pro=u_exo_pro, exo_weight=ew_h,
            )
            poses.append(x_cur)
            pros.append(pro_cur)
            eps.append(ep_b)
            ep_maxs.append(epm_b)
            if return_inv and self.use_inv_act:
                invs.append(self.inv_act_head(torch.cat([symlog(x_prev), symlog(x_cur), h_k, de_bn], dim=-1)))

        out = dict(
            pose=torch.stack(poses, dim=1).unflatten(0, (b_sz, k_cnt)),
            proprio=torch.stack(pros, dim=1).unflatten(0, (b_sz, k_cnt)),
            e_prob=torch.stack(eps, dim=1).unflatten(0, (b_sz, k_cnt)),
            e_prob_max=torch.stack(ep_maxs, dim=1).unflatten(0, (b_sz, k_cnt)),
            prior_g=cache['prior_g'],
            m_kin=cache['m_kin'],
            m_contact=cache['m_contact'],
        )
        if return_inv and self.use_inv_act:
            out['inv_act'] = torch.stack(invs, dim=1).unflatten(0, (b_sz, k_cnt))
        return out

    def forward_batch(self, batch, gate_soft=0.25, gate_warmup=False, exo_weight=1.0, return_inv=False):
        attr, valid = extract_attr_s57(batch)
        ent_h = batch['ent_hist']
        pro_h = batch['pro_hist']
        cache = self.abduct_cached(
            ent_h, pro_h, batch['act_hist_node'], attr, valid, batch['domain_id'],
            prev_mem=None, hist_valid=batch.get('hist_valid', None),
        )
        return self.rollout_from_cache(
            ent_h[:, 2], pro_h[:, 2], batch['a_node_seq'], attr, valid, batch['domain_id'], cache,
            gate_soft=gate_soft, gate_warmup=gate_warmup, exo_weight=exo_weight, return_inv=return_inv,
        )


def compute_whatif_v86_loss(
    model: PureNeuralSCMWhatIfV86,
    batch,
    step: int,
    total_steps: int,
    tf_h_indices=None,
    huber_beta: float = 2.5,
    move_w_eff: float = 0.0,
    move_w_disp: float = 0.0,
    return_parts: bool = False,
):
    """Stage 62 Per-Horizon Variance-Normalized Pure-Graph Counterfactual Loss + Multi-Start 2-Block Supervision."""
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

    # PER-HORIZON exact variance scales `(B, 1, H, 1, 18)` — equalizes H1..H5 gradients!
    sc_ctrl_h = model.scale_ctrl_h[dom_id][:, None, :, None, :]
    sc_dyn_h = model.scale_dyn_h[dom_id][:, None, :, None, :]
    sc_eff_ctrl_h = model.scale_eff_ctrl_h[dom_id][:, None, :, None, :]
    sc_eff_dyn_h = model.scale_eff_dyn_h[dom_id][:, None, :, None, :]
    cm_ctrl = model.ch_mask_ctrl[dom_id][:, None, None, None, :]
    cm_dyn = model.ch_mask_dyn[dom_id][:, None, None, None, :]
    pro_sd = model.pro_std[dom_id][:, None, None, :]

    hw = pose_pred.new_tensor([2.0, 1.35, 1.25, 1.25, 1.45])[None, None, :, None, None]
    cw = pose_pred.new_tensor([3.2] * 3 + [1.2] * 6 + [0.9] * 3 + [0.40] * 3 + [0.25] * 3)[None, None, None, None, :]

    dom_oh = F.one_hot(dom_id, num_classes=model.n_domains).to(pose_pred.dtype)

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

    l_state_ctrl = _dom_weighted_mean(_robust_sq_vec(err_abs / sc_ctrl_h, beta=huber_beta), w_ee)
    l_state_dyn = _dom_weighted_mean(_robust_sq_vec(err_abs / sc_dyn_h, beta=huber_beta), w_obj)

    disp_moved = ((pose_true[..., :3] - batch['ent_hist'][:, 2:3, None, :, :3]).norm(dim=-1, keepdim=True) > 0.015).float()
    w_pos_disp_obj = is_obj[:, None, None, :, None] * (1.0 + move_w_disp * disp_moved) * hw * cm_dyn[..., :3] * v_5d
    l_pos_disp_dyn = _dom_weighted_mean(_robust_sq_vec(err_abs[..., :3] / sc_dyn_h[..., :3], beta=huber_beta), w_pos_disp_obj)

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

    l_eff_ctrl = _dom_weighted_mean(_robust_sq_vec(d_err / sc_eff_ctrl_h, beta=huber_beta), w_eff_ee)
    l_eff_dyn = _dom_weighted_mean(_robust_sq_vec(d_err / sc_eff_dyn_h, beta=huber_beta), w_eff_obj)

    w_pos_eff_obj = is_obj[:, None, None, :, None] * (1.0 + move_w_eff * pair_moved) * hw * cm_dyn[..., :3] * v_pair_5d
    l_pos_eff_dyn = _dom_weighted_mean(_robust_sq_vec(d_err[..., :3] / sc_eff_dyn_h[..., :3], beta=huber_beta), w_pos_eff_obj)

    w_rot_obj = is_obj[:, None, None, :, None] * (1.0 + move_w_eff * pair_moved) * hw * cm_dyn[..., 3:9] * v_pair_5d
    l_rot_eff_dyn = _dom_weighted_mean(_robust_sq_vec(d_err[..., 3:9] / sc_eff_dyn_h[..., 3:9], beta=huber_beta), w_rot_obj)

    w_pro_pair = has_pro[:, None, None, None] * hw_p * v_pair[..., None]
    dp_pro_err = (pro_pred[:, pa] - pro_pred[:, pb]) - (pro_true[:, pa] - pro_true[:, pb])
    l_eff_pro = _dom_weighted_mean(_robust_sq_vec(dp_pro_err / pro_sd, beta=huber_beta), w_pro_pair.expand_as(dp_pro_err))

    # Multi-Start Dense 2-Block Rollout Supervision across ALL 4 branches (4x more contact geometries, ZERO extra data!)
    l_tf_dyn = pose_pred.new_zeros(())
    l_tf_ctrl = pose_pred.new_zeros(())
    l_tf_pro = pose_pred.new_zeros(())
    if tf_h_indices:
        attr_b, valid_b = extract_attr_s57(batch)
        b_sz = dom_id.size(0)
        k_sub = 4  # ALL 4 branches!
        tf_terms_d, tf_terms_c, tf_terms_p = [], [], []
        for h_tf in tf_h_indices:
            h_tf = int(h_tf)
            assert 1 <= h_tf <= 4
            h_roll = 2 if (h_tf <= 3) else 1
            v_hist_ok = v_step[:, :, h_tf - 1:h_tf]  # (B, 4, 1)
            v_tf_seq = v_hist_ok * v_step[:, :, h_tf:h_tf + h_roll]  # (B, 4, h_roll)
            v_tf_5d = v_tf_seq[:, :, :, None, None]

            xh_list, ph_list, ah_list = [], [], []
            for off in (h_tf - 3, h_tf - 2, h_tf - 1):
                if off < 0:
                    idx_h = 3 + off
                    xh_list.append(batch['ent_hist'][:, idx_h:idx_h + 1].expand(-1, k_sub, -1, -1))
                    ph_list.append(batch['pro_hist'][:, idx_h:idx_h + 1].expand(-1, k_sub, -1))
                else:
                    xh_list.append(pose_true[:, :, off])
                    ph_list.append(pro_true[:, :, off])
            for off_a in (h_tf - 2, h_tf - 1):
                if off_a < 0:
                    idx_a = 2 + off_a
                    ah_list.append(batch['act_hist_node'][:, idx_a:idx_a + 1].expand(-1, k_sub, -1, -1, -1))
                else:
                    ah_list.append(batch['a_node_seq'][:, :, off_a])

            xh_tf = torch.stack(xh_list, dim=2).reshape(b_sz * k_sub, 3, N_SLOTS_S57, STATE_DIM_S57)
            ph_tf = torch.stack(ph_list, dim=2).reshape(b_sz * k_sub, 3, PROPRIO_DIM_S57)
            ah_tf = torch.stack(ah_list, dim=2).reshape(b_sz * k_sub, 2, BLOCK_STEPS_S57, N_SLOTS_S57, ACT_DIM_NODE_S57)
            hv_tf = torch.ones((b_sz * k_sub, 3), device=dom_id.device, dtype=pose_pred.dtype)
            if h_tf == 1:
                hv_tf[:, 0] = batch['hist_valid'][:, 1:2].expand(-1, k_sub).reshape(-1)

            attr_tf = attr_b[:, None].expand(-1, k_sub, -1, -1).reshape(b_sz * k_sub, N_SLOTS_S57, -1)
            valid_tf = valid_b[:, None].expand(-1, k_sub, -1).reshape(b_sz * k_sub, N_SLOTS_S57)
            dom_tf = dom_id[:, None].expand(-1, k_sub).reshape(b_sz * k_sub)
            a_next_tf = batch['a_node_seq'][:, :, h_tf:h_tf + h_roll].reshape(
                b_sz * k_sub, 1, h_roll, BLOCK_STEPS_S57, N_SLOTS_S57, ACT_DIM_NODE_S57
            )

            cache_tf = model.abduct_cached(xh_tf, ph_tf, ah_tf, attr_tf, valid_tf, dom_tf, prev_mem=None, hist_valid=hv_tf)
            out_tf = model.rollout_from_cache(
                xh_tf[:, 2], ph_tf[:, 2], a_next_tf, attr_tf, valid_tf, dom_tf, cache_tf,
                gate_soft=gate_soft, gate_warmup=gate_warmup, exo_weight=exo_w, return_inv=False,
            )
            p_hat_tf = out_tf['pose'][:, 0].unflatten(0, (b_sz, k_sub))      # (B, 4, h_roll, 7, 18)
            pro_hat_tf = out_tf['proprio'][:, 0].unflatten(0, (b_sz, k_sub)) # (B, 4, h_roll, 24)
            p_tru_tf = pose_true[:, :, h_tf:h_tf + h_roll]
            pro_tru_tf = pro_true[:, :, h_tf:h_tf + h_roll]
            err_tf = p_hat_tf - p_tru_tf
            sc_d_tf = sc_dyn_h[:, :, :h_roll]
            sc_c_tf = sc_ctrl_h[:, :, :h_roll]

            w_d_tf = is_obj[:, None, None, :, None] * cw * cm_dyn * v_tf_5d
            w_c_tf = is_ee[:, None, None, :, None] * cw * cm_ctrl * v_tf_5d
            w_p_tf = has_pro[:, None, None, None] * v_tf_seq[..., None]
            tf_terms_d.append(_dom_weighted_mean(_robust_sq_vec(err_tf / sc_d_tf, beta=huber_beta), w_d_tf))
            tf_terms_c.append(_dom_weighted_mean(_robust_sq_vec(err_tf / sc_c_tf, beta=huber_beta), w_c_tf))
            tf_terms_p.append(_dom_weighted_mean(_robust_sq_vec((pro_hat_tf - pro_tru_tf) / pro_sd, beta=huber_beta), w_p_tf.expand_as(pro_hat_tf)))
        l_tf_dyn = torch.stack(tf_terms_d).mean()
        l_tf_ctrl = torch.stack(tf_terms_c).mean()
        l_tf_pro = torch.stack(tf_terms_p).mean()

    # Domain-balanced contact sparsity (vectorized, zero syncs)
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
        l_sparse = sp_ramp * 0.025 * (ep_pen + gp_pen) + 1e-4 * (prior_g.pow(2).mean())
    else:
        l_sparse = pose_pred.new_zeros(())

    if model.use_inv_act and 'inv_act' in out:
        a_mean_tgt = batch['a_node_seq'][..., 1:].mean(dim=3)
        act_m = (batch['a_node_seq'][..., 0:1].mean(dim=3) > 0.5).float() * v_5d
        l_inv = ((out['inv_act'] - a_mean_tgt).pow(2) * act_m).sum() / (act_m.sum() * (ACT_DIM_NODE_S57 - 1)).clamp_min(1.0)
    else:
        l_inv = pose_pred.new_zeros(())

    loss = (
        3.0 * l_state_ctrl
        + 2.0 * l_state_dyn
        + 3.0 * l_pos_disp_dyn
        + 3.0 * l_pro
        + 4.5 * l_eff_ctrl
        + 5.0 * l_eff_dyn
        + 6.5 * l_pos_eff_dyn
        + 1.5 * l_rot_eff_dyn
        + 3.5 * l_eff_pro
        + 3.0 * l_tf_dyn
        + 2.0 * l_tf_ctrl
        + 1.5 * l_tf_pro
        + l_sparse
        + 0.05 * l_inv
    )
    if return_parts:
        return loss, dict(
            l_state_ctrl=l_state_ctrl, l_state_dyn=l_state_dyn, l_pos_disp_dyn=l_pos_disp_dyn,
            l_pro=l_pro, l_eff_ctrl=l_eff_ctrl, l_eff_dyn=l_eff_dyn, l_pos_eff_dyn=l_pos_eff_dyn,
            l_rot_eff_dyn=l_rot_eff_dyn, l_eff_pro=l_eff_pro, l_tf_dyn=l_tf_dyn, l_tf_ctrl=l_tf_ctrl,
            l_tf_pro=l_tf_pro, l_sparse=l_sparse, l_inv=l_inv,
        )
    return loss
