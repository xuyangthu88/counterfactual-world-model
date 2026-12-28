"""Stage 65m Tasks 3, 4, and 7 Core Model & Losses (`model_abduct_pwsb_s65m.py`).

Clean, strictly-isolated causal counterfactual world model building directly on `b1_s65h_combo` (`B1_COMBO_CFG_S65H`):
  - **Task 3 (`use_graph_hist_abd=True`, `use_actor_graph_hist=True`, `use_substep_act_seq=True`, `hist_steps=2`)**:
      1. Actor-aware, strictly action-free contact-graph history encoder over `M_contact` (includes relative pose,
         start/end proximity `min(dist_pp^2, dist_pc^2)`, closing velocities, actor & passive velocities/accelerations
         `v_prev, v_curr, dv`, and action-free actor node embeddings `h_con_p/c[src]`). Passive `OBJ` nodes NEVER
         read raw actions directly (zero action-to-passive shortcut!).
      2. Temporally-ordered 5-substep action encoder preserving ALL 5 ordered substeps `(a_0..a_4)` and 4 deltas
         `(a_1-a_0 .. a_4-a_3)` (NO `a_mean` averaging, NO scalar `a_norm` collapse!); strictly masked by
         `is_actuated` on kinematic stream and `is_ee` on contact stream (exact `0.0` on passive `OBJ`!).
      3. Paired with cross-branch factual-conditioned abduction loss `L_abduct` (`b != f`, consistent `prior_g` recompute).
  - **Task 4 (`hist_steps=6`, CUDA-Graph accelerated)**:
      Exact Task 3 architecture generalized cleanly to `6` real history transitions (`7` frames + exact `hist_valid`
      gating so invalid leading slots leave memory untouched — zero frame duplication!), generalized multi-start `l_tf`,
      and static-shape `torch.cuda.CUDAGraph` acceleration.
  - **Task 7 (`use_pwsb=True`, `z_con_dim=8`, on exact Task 3 base with ZERO extra unrelated modules)**:
      Replaces redundant 24D `z_con` + `mem_con_gru` with **Precision-Weighted Shared-Episode Bayesian Belief (PWSB)**
      for passive physical latent `z_phys_i in R^8` (while keeping `z_kin in R^24`, live `h_con0`, `v_carry0`,
      dynamically recomputed `prior_g`, and live `edge_gate` 100% unfrozen!).
      - Bounded per-step precision `pi_i^{(tau)} in [0, pi_max)^8` is an explicit modeling approximation addressing
        correlated/repeated evidence (NOT claiming a calibrated exact posterior!).
      - Exact transition deduplication mask `w_t = 1[tau > t_seen] * h_valid` across same-episode ascending roots
        prevents double-counting overlapping transitions (e.g., Fetch `dt=1`).
      - Cold start (`w=0` / `t=0` / `hist_drop`) cleanly initializes to learnable prior `(mu_0, pi_0 > 0)`.
      - Strictly-earlier causal prefix cross-root prediction (`z_phys^{(t1)} -> rollout at t2` with live `t2` kinematics
        and dynamically recomputed `prior_g`) closes transient shortcuts structurally without fragile L2 collapse terms!
"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from whatif.stage57.official_envs_s57 import (
    ACT_DIM_NODE_S57,
    BLOCK_STEPS_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    ROLE_DIM_S57,
    STATE_DIM_S57,
)
from whatif.stage57.whatif_v8_s57 import extract_attr_s57, ortho_rot6, symlog
from whatif.stage60.whatif_v84_s60 import _robust_sq_vec, build_kinematic_and_contact_masks_s60
from whatif.stage65.whatif_v92_s65 import HORIZON_S65
from whatif.stage65h_combo.combo_b1_s65h import B1_COMBO_CFG_S65H
from whatif.stage65l_abduct_ctrl.abduct_loss_s65l import (
    PROSPECTIVE_INPUT_WHITELIST_S65L,
    UNOBS_BRANCH_IDX_K3,
    _get_unobs_idx_k3,
    recompute_prior_g_s65l,
)


def build_base_combo_cfg_s65m(**overrides) -> dict:
    """Start strictly from `B1_COMBO_CFG_S65H` (`b1_s65h_combo_5xphys_20k` exact base) with explicit Task 3/4/7 flags."""
    cfg = dict(B1_COMBO_CFG_S65H)
    cfg.setdefault('hist_steps', 2)
    cfg.setdefault('use_actor_graph_hist', False)
    cfg.setdefault('use_substep_act_seq', False)
    cfg.setdefault('use_pwsb', False)
    cfg.setdefault('z_con_dim', int(cfg.get('z_phys_dim', 24)))
    cfg.setdefault('pwsb_prec_max', 10.0)
    cfg.update(overrides)
    return cfg


class WhatIfS65M(nn.Module):
    """Unified Stage 65m Causal Counterfactual World Model supporting Tasks 3, 4, 5, and 7."""

    def __init__(
        self,
        n_domains: int = 8,
        width: int = 256,
        con_dim: int = 128,
        edge_dim: int = 224,
        z_phys_dim: int = 24,
        z_con_dim: Optional[int] = None,
        dom_dim: int = 16,
        n_hops: int = 2,
        n_substeps: int = BLOCK_STEPS_S57,
        use_dom_emb: bool = False,
        use_prior_graph: bool = True,
        fixed_kin_graph: bool = False,
        simple_gate: bool = False,
        simple_gate_thresh: float = 0.05,
        contact_dropout: float = 0.03,
        use_static_parts: bool = False,
        use_imp_geom_shortcut: bool = False,
        use_dual_clamp_symlog: bool = False,
        use_v_carry_ema: bool = False,
        use_vel_damp_heads: bool = False,
        use_action_triplet: bool = False,
        use_graph_hist_abd: bool = True,
        use_actor_graph_hist: bool = True,
        use_substep_act_seq: bool = True,
        hist_steps: int = 2,
        use_pwsb: bool = False,
        pwsb_prec_max: float = 10.0,
        **_extra_cfg,
    ):
        super().__init__()
        self.n_domains = int(n_domains)
        self.width = int(width)
        self.con_dim = int(con_dim)
        self.edge_dim = int(edge_dim)
        self.z_kin_dim = int(z_phys_dim)
        self.z_con_dim = int(z_phys_dim if z_con_dim is None else z_con_dim)
        self.z_phys_dim = self.z_con_dim  # Compat attribute for `recompute_prior_g_s65l`
        self.use_dom_emb = bool(use_dom_emb)
        self.dom_dim = int(dom_dim) if self.use_dom_emb else 0
        self.n_hops = int(n_hops)
        self.n_substeps = int(n_substeps)
        assert self.n_substeps == BLOCK_STEPS_S57
        self.use_graph = True
        self.use_eng_geom = False  # Raw-world `rel_p / rel_v`, matching `AblationWhatIfB1S65F`!
        self.use_inv_act = False
        self.single_abduct_gru = False
        self.use_prior_graph = bool(use_prior_graph)
        self.fixed_kin_graph = bool(fixed_kin_graph)
        self.simple_gate = bool(simple_gate)
        self.simple_gate_thresh = float(simple_gate_thresh)
        self.contact_dropout = float(contact_dropout)
        self.use_static_parts = bool(use_static_parts)
        self.use_imp_geom_shortcut = bool(use_imp_geom_shortcut)
        self.use_dual_clamp_symlog = bool(use_dual_clamp_symlog)
        self.use_v_carry_ema = bool(use_v_carry_ema)
        self.use_vel_damp_heads = bool(use_vel_damp_heads)
        self.use_action_triplet = bool(use_action_triplet)
        self.use_graph_hist_abd = bool(use_graph_hist_abd)
        self.use_actor_graph_hist = bool(use_actor_graph_hist and self.use_graph_hist_abd)
        self.use_substep_act_seq = bool(use_substep_act_seq)
        self.hist_steps = int(hist_steps)
        assert self.hist_steps >= 1
        self.use_pwsb = bool(use_pwsb)
        self.pwsb_prec_max = float(pwsb_prec_max)

        self.step_act_dim = ACT_DIM_NODE_S57
        self.attr_dim = ROLE_DIM_S57 + (12 if self.use_static_parts else 0)
        self.state_feat_dim = (2 * STATE_DIM_S57) if self.use_dual_clamp_symlog else STATE_DIM_S57
        self.con_state_dim = self.state_feat_dim + 3
        self.vc_self_dim = 6 if self.use_dual_clamp_symlog else 3
        self.act_terms = 3 if self.use_action_triplet else 1

        # Exact Stage 65/65f per-domain & per-horizon variance scales
        self.register_buffer('scale_ctrl', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('scale_dyn', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('scale_eff_ctrl', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('scale_eff_dyn', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('scale_ctrl_h', torch.ones(n_domains, HORIZON_S65, STATE_DIM_S57))
        self.register_buffer('scale_dyn_h', torch.ones(n_domains, HORIZON_S65, STATE_DIM_S57))
        self.register_buffer('scale_eff_ctrl_h', torch.ones(n_domains, HORIZON_S65, STATE_DIM_S57))
        self.register_buffer('scale_eff_dyn_h', torch.ones(n_domains, HORIZON_S65, STATE_DIM_S57))
        self.register_buffer('ch_mask_ctrl', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('ch_mask_dyn', torch.ones(n_domains, STATE_DIM_S57))
        self.register_buffer('pro_mean', torch.zeros(n_domains, PROPRIO_DIM_S57))
        self.register_buffer('pro_std', torch.ones(n_domains, PROPRIO_DIM_S57))

        self.register_buffer('_loss_hw', torch.tensor([2.0, 1.45, 1.45, 1.50, 1.75]).view(1, 1, 5, 1, 1), persistent=False)
        self.register_buffer('_loss_cw', torch.tensor([3.4] * 3 + [1.2] * 6 + [0.9] * 3 + [0.40] * 3 + [0.25] * 3).view(1, 1, 1, 1, 18), persistent=False)
        self.register_buffer('_pair_a3', torch.tensor([0, 0, 1], dtype=torch.long), persistent=False)
        self.register_buffer('_pair_b3', torch.tensor([1, 2, 2], dtype=torch.long), persistent=False)

        self.dom_emb = nn.Embedding(n_domains, self.dom_dim) if self.use_dom_emb else None

        # ---- Pillar 1: Node Encoders & Temporal Order-Preserving Sub-Step Action Encoders ----
        node_in = self.con_state_dim + self.attr_dim + self.dom_dim
        self.kin_node_enc = nn.Sequential(
            nn.Linear(node_in, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
        )
        self.con_node_enc = nn.Sequential(
            nn.Linear(node_in, con_dim), nn.LayerNorm(con_dim), nn.SiLU(),
            nn.Linear(con_dim, con_dim), nn.LayerNorm(con_dim), nn.SiLU(),
        )

        # Ordered 5-substep action sequence encoder (5 * 10 + 4 * 10 = 90D -> NO mean pooling / NO norm collapse!)
        if self.use_substep_act_seq:
            ord_act_in = BLOCK_STEPS_S57 * ACT_DIM_NODE_S57 + (BLOCK_STEPS_S57 - 1) * ACT_DIM_NODE_S57  # 90
            kin_act_feat_dim = 32
            con_act_feat_dim = 16
            self.kin_act_seq_enc = nn.Sequential(
                nn.Linear(ord_act_in, 48), nn.LayerNorm(48), nn.SiLU(),
                nn.Linear(48, kin_act_feat_dim), nn.LayerNorm(kin_act_feat_dim), nn.SiLU(),
            )
            self.con_act_seq_enc = nn.Sequential(
                nn.Linear(ord_act_in, 32), nn.LayerNorm(32), nn.SiLU(),
                nn.Linear(32, con_act_feat_dim), nn.LayerNorm(con_act_feat_dim), nn.SiLU(),
            )
        else:
            self.kin_act_seq_enc = None
            self.con_act_seq_enc = None
            kin_act_feat_dim = ACT_DIM_NODE_S57
            con_act_feat_dim = 1

        kin_ab_in = 2 * width + 2 * STATE_DIM_S57 + kin_act_feat_dim + 2 * PROPRIO_DIM_S57 + self.dom_dim
        self.kin_abduct_enc = nn.Sequential(
            nn.Linear(kin_ab_in, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
        )
        self.mem_kin_gru = nn.GRUCell(width, width)
        self.z_kin_head = nn.Linear(width, self.z_kin_dim)

        # Actor-aware, STRICTLY ACTION-FREE contact-graph history encoder over `M_contact`
        hist_g_dim = 0
        if self.use_graph_hist_abd:
            hist_g_dim = 64
            if self.use_actor_graph_hist:
                # Action-free source node state projection (from `con_node_enc` which NEVER sees actions!)
                self.hist_src_state_proj = nn.Sequential(
                    nn.Linear(2 * con_dim, 32), nn.LayerNorm(32), nn.SiLU(),
                )
                # Edge feat: rel_pp(3), rel_pc(3), dist_pp(1), dist_pc(1), closing_p(1), closing_c(1),
                # dx_src(3), dx_tgt(3), v_src_p(3), v_src_c(3), dv_src(3), v_tgt_p(3), v_tgt_c(3), dv_tgt(3),
                # rel_vp(3), rel_vc(3), src_state_32(32), role_i(4), role_j(4) = 80D!
                hist_edge_in = 80
            else:
                self.hist_src_state_proj = None
                hist_edge_in = 25
            self.hist_con_edge_enc = nn.Sequential(
                nn.Linear(hist_edge_in, 128), nn.LayerNorm(128), nn.SiLU(),
                nn.Linear(128, hist_g_dim), nn.LayerNorm(hist_g_dim), nn.SiLU(),
            )
            self.hist_con_edge_gate = nn.Linear(hist_g_dim, 1)
            nn.init.constant_(self.hist_con_edge_gate.bias, -0.5)
            self.hist_con_out_proj = nn.Linear(hist_g_dim, hist_g_dim)
            nn.init.normal_(self.hist_con_out_proj.weight, std=0.02)
            nn.init.zeros_(self.hist_con_out_proj.bias)
        else:
            self.hist_src_state_proj = None

        con_ab_in = 2 * con_dim + 2 * self.con_state_dim + con_act_feat_dim + self.dom_dim + hist_g_dim
        self.con_abduct_enc = nn.Sequential(
            nn.Linear(con_ab_in, con_dim), nn.LayerNorm(con_dim), nn.SiLU(),
            nn.Linear(con_dim, con_dim), nn.LayerNorm(con_dim), nn.SiLU(),
        )

        # Contact-stream physical latent head: EITHER Task 7 PWSB (`d_p=8`, NO `mem_con_gru`) OR standard GRU (`z_con_dim`)
        if self.use_pwsb:
            self.mem_con_gru = None
            self.z_con_head = None
            self.pwsb_mu_head = nn.Linear(con_dim, self.z_con_dim)
            self.pwsb_prec_head = nn.Linear(con_dim, self.z_con_dim)
            nn.init.normal_(self.pwsb_prec_head.weight, std=0.02)
            nn.init.constant_(self.pwsb_prec_head.bias, -0.5)
            # Learnable episode prior mean `mu_0` and positive prior precision `pi_0 = softplus(alpha_0) + 1e-3`
            self.pwsb_prior_mu = nn.Parameter(torch.zeros(self.z_con_dim))
            self.pwsb_prior_alpha = nn.Parameter(torch.full((self.z_con_dim,), -1.5))
        else:
            self.mem_con_gru = nn.GRUCell(con_dim, con_dim)
            self.z_con_head = nn.Linear(con_dim, self.z_con_dim)
            self.pwsb_mu_head = None
            self.pwsb_prec_head = None
            self.pwsb_prior_mu = None
            self.pwsb_prior_alpha = None

        # ---- Node Self-Dynamics (EE, PROPRIO, OBJ) ----
        ee_self_in = (
            self.state_feat_dim + self.vc_self_dim + 3 + self.act_terms * self.step_act_dim
            + self.attr_dim + width + self.z_kin_dim + self.dom_dim
        )
        self.ee_self_hid = nn.Sequential(
            nn.Linear(ee_self_in, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
        )
        self.ee_self_delta = nn.Linear(width, STATE_DIM_S57)
        nn.init.normal_(self.ee_self_delta.weight, std=1e-3)
        nn.init.zeros_(self.ee_self_delta.bias)
        self.ee_vel_damp = nn.Linear(width, 6) if self.use_vel_damp_heads else None

        pro_self_in = PROPRIO_DIM_S57 + self.act_terms * self.step_act_dim + width + self.z_kin_dim + self.dom_dim
        self.proprio_self_hid = nn.Sequential(
            nn.Linear(pro_self_in, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
        )
        self.proprio_self_delta = nn.Linear(width, PROPRIO_DIM_S57)
        nn.init.normal_(self.proprio_self_delta.weight, std=1e-3)
        nn.init.zeros_(self.proprio_self_delta.bias)
        self.proprio_ret = nn.Linear(width, PROPRIO_DIM_S57) if self.use_vel_damp_heads else None

        obj_self_in = self.con_state_dim + self.attr_dim + con_dim + self.z_con_dim + self.dom_dim
        self.obj_self_hid = nn.Sequential(
            nn.Linear(obj_self_in, con_dim), nn.LayerNorm(con_dim), nn.SiLU(),
            nn.Linear(con_dim, con_dim), nn.LayerNorm(con_dim), nn.SiLU(),
        )
        self.obj_self_delta_world = nn.Linear(con_dim, STATE_DIM_S57)
        nn.init.normal_(self.obj_self_delta_world.weight, std=1e-3)
        nn.init.zeros_(self.obj_self_delta_world.bias)
        self.obj_vel_damp = nn.Linear(con_dim, 6) if self.use_vel_damp_heads else None

        # ---- Pillar 2: Disjoint Pure-Graph (`M_kin`, `M_contact`) ----
        kin_x_pair_dim = (4 * STATE_DIM_S57) if self.use_dual_clamp_symlog else (2 * STATE_DIM_S57)
        kin_edge_in = (
            9 + kin_x_pair_dim + 2 * self.step_act_dim + PROPRIO_DIM_S57
            + 2 * width + 2 * self.z_kin_dim + 2 * ROLE_DIM_S57 + self.dom_dim
        )
        self.kin_edge_enc = nn.Sequential(
            nn.Linear(kin_edge_in, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
        )
        if not self.fixed_kin_graph:
            self.kin_edge_gate = nn.Linear(width, 1)
            nn.init.constant_(self.kin_edge_gate.bias, 1.0)
        else:
            self.kin_edge_gate = None

        self.kin_impulse_head = nn.Sequential(
            nn.Linear(width + 6 + self.step_act_dim, width), nn.SiLU(),
            nn.Linear(width, STATE_DIM_S57),
        )
        nn.init.normal_(self.kin_impulse_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.kin_impulse_head[-1].bias)
        self.pro_msg_head = nn.Sequential(
            nn.Linear(width + PROPRIO_DIM_S57, width), nn.SiLU(),
            nn.Linear(width, PROPRIO_DIM_S57),
        )
        nn.init.normal_(self.pro_msg_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.pro_msg_head[-1].bias)
        self.kin_node_upd = nn.Sequential(
            nn.Linear(2 * width, width), nn.SiLU(),
            nn.Linear(width, width),
        )
        self.h_kin_norm = nn.LayerNorm(width)

        if self.use_prior_graph:
            self.prior_graph_head = nn.Sequential(
                nn.Linear(2 * con_dim + 2 * self.z_con_dim + 2 * ROLE_DIM_S57 + 9 + self.dom_dim, edge_dim),
                nn.LayerNorm(edge_dim), nn.SiLU(),
                nn.Linear(edge_dim, 1),
            )
            nn.init.constant_(self.prior_graph_head[-1].bias, -1.2)
        else:
            self.prior_graph_head = None

        prior_in_dim = 1 if self.use_prior_graph else 0
        e_in_dim = 57 + 2 * con_dim + 2 * self.z_con_dim + 2 * ROLE_DIM_S57 + prior_in_dim + self.dom_dim
        self.edge_enc = nn.Sequential(
            nn.Linear(e_in_dim, 2 * edge_dim), nn.LayerNorm(2 * edge_dim), nn.SiLU(),
            nn.Linear(2 * edge_dim, edge_dim), nn.LayerNorm(edge_dim), nn.SiLU(),
        )
        self.edge_gate = nn.Linear(edge_dim, 1)
        nn.init.constant_(self.edge_gate.bias, -1.0)
        self.base_msg = nn.Sequential(
            nn.Linear(edge_dim, edge_dim), nn.SiLU(),
            nn.Linear(edge_dim, con_dim),
        )

        imp_in_dim = (con_dim + 14) if self.use_imp_geom_shortcut else con_dim
        self.edge_imp_world_head = nn.Sequential(
            nn.Linear(imp_in_dim, edge_dim), nn.SiLU(),
            nn.Linear(edge_dim, STATE_DIM_S57),
        )
        nn.init.normal_(self.edge_imp_world_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.edge_imp_world_head[-1].bias)
        self.con_node_upd = nn.Sequential(
            nn.Linear(2 * con_dim + self.con_state_dim, con_dim), nn.SiLU(),
            nn.Linear(con_dim, con_dim),
        )
        self.h_con_norm = nn.LayerNorm(con_dim)

    def _dom_feat(self, dom_id: torch.Tensor, b: int, n: int, dtype: torch.dtype) -> torch.Tensor:
        if not self.use_dom_emb:
            return torch.zeros((b, n, 0), device=dom_id.device, dtype=dtype)
        return self.dom_emb(dom_id)[:, None, :].expand(b, n, self.dom_dim)

    def _attr_feat(self, attr: torch.Tensor) -> torch.Tensor:
        return attr if self.use_static_parts else attr[..., :ROLE_DIM_S57]

    def _x_state_feat(self, x: torch.Tensor, is_obj: torch.Tensor) -> torch.Tensor:
        x_in = torch.cat([x[..., 0:2] * (1.0 - is_obj), x[..., 2:]], dim=-1)
        if self.use_dual_clamp_symlog:
            return torch.cat([x_in.clamp(-10.0, 10.0), symlog(x_in)], dim=-1)
        return symlog(x_in)

    def _con_state_feat(self, x: torch.Tensor, v_carry: torch.Tensor, is_obj: torch.Tensor) -> torch.Tensor:
        return torch.cat([self._x_state_feat(x, is_obj), symlog(v_carry)], dim=-1)

    def get_param_groups(self, lr: float, wd_kin: float = 1e-3, wd_con: float = 1e-3):
        con_prefixes = (
            'con_node_enc', 'con_abduct_enc', 'con_act_seq_enc', 'mem_con_gru', 'z_con_head',
            'pwsb_', 'hist_con_', 'hist_src_', 'obj_self_', 'prior_graph_head', 'edge_enc',
            'edge_gate', 'base_msg', 'edge_imp_', 'con_node_upd', 'h_con_norm',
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

    @torch.no_grad()
    def load_scales_from_ref(self, ref_sd: dict):
        scale_keys = (
            'scale_ctrl', 'scale_dyn', 'scale_eff_ctrl', 'scale_eff_dyn',
            'scale_ctrl_h', 'scale_dyn_h', 'scale_eff_ctrl_h', 'scale_eff_dyn_h',
            'ch_mask_ctrl', 'ch_mask_dyn', 'pro_mean', 'pro_std',
        )
        sd = self.state_dict()
        for k in scale_keys:
            sd[k].copy_(ref_sd[k].to(sd[k].device, dtype=sd[k].dtype))

    def norm_pro(self, pro, dom_id):
        return (pro - self.pro_mean[dom_id]) / self.pro_std[dom_id]

    def denorm_pro(self, pro_n, dom_id):
        return pro_n * self.pro_std[dom_id] + self.pro_mean[dom_id]

    def _encode_kin_nodes(self, x, v_carry, attr_u, valid, dom_emb_bn):
        is_obj = attr_u[..., 0:1]
        cf = self._con_state_feat(x, v_carry, is_obj)
        return self.kin_node_enc(torch.cat([cf, attr_u, dom_emb_bn], dim=-1)) * valid.unsqueeze(-1)

    def _encode_con_nodes(self, x, v_carry, attr_u, valid, dom_emb_bn):
        is_obj = attr_u[..., 0:1]
        cf = self._con_state_feat(x, v_carry, is_obj)
        return self.con_node_enc(torch.cat([cf, attr_u, dom_emb_bn], dim=-1)) * valid.unsqueeze(-1)

    def init_pwsb_prior(self, b: int, n: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        """Initialize episode PWSB natural parameters `(Lambda_0, eta_0)` from learnable `(mu_0, pi_0 > 0)`."""
        assert self.use_pwsb
        pi0 = (F.softplus(self.pwsb_prior_alpha) + 1e-3).to(device=device, dtype=dtype)
        mu0 = self.pwsb_prior_mu.to(device=device, dtype=dtype)
        lam0 = pi0.view(1, 1, self.z_con_dim).expand(b, n, self.z_con_dim).clone()
        eta0 = (pi0 * mu0).view(1, 1, self.z_con_dim).expand(b, n, self.z_con_dim).clone()
        return lam0, eta0

    def pwsb_posterior_mean(self, lam: torch.Tensor, eta: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return (eta / lam.clamp_min(1e-6)) * valid.unsqueeze(-1)

    def _encode_ordered_substep_actions(self, a_blk_node: torch.Tensor) -> torch.Tensor:
        """Preserve exact 5-substep chronological ordering `(a_0..a_4, da_1..da_4)` (`90D`, ZERO mean/norm collapse!)."""
        # a_blk_node: (B, 5, N, 10) -> (B, N, 5, 10)
        b, s_cnt, n, ad = a_blk_node.shape
        assert s_cnt == BLOCK_STEPS_S57 and ad == ACT_DIM_NODE_S57
        a_bn = a_blk_node.permute(0, 2, 1, 3).contiguous()
        da_bn = a_bn[:, :, 1:, :] - a_bn[:, :, :-1, :]
        return torch.cat([a_bn.reshape(b, n, s_cnt * ad), da_bn.reshape(b, n, (s_cnt - 1) * ad)], dim=-1)

    def _abduct_one_transition(
        self, x_prev, x_curr, pro_prev, pro_curr, a_blk_node, attr, valid, dom_id, m_contact,
        prev_mem_kin=None, prev_mem_con=None, prev_pwsb=None, has_prev=None,
    ):
        b, n, _ = x_curr.shape
        hp_1d = torch.ones((b,), device=x_curr.device, dtype=x_curr.dtype) if has_prev is None else has_prev.to(x_curr.dtype).view(b)
        hp = hp_1d.view(b, 1, 1)
        hp_bool = (hp_1d > 0.5).view(b, 1, 1)

        attr_u = self._attr_feat(attr)
        role = attr[..., :ROLE_DIM_S57]
        is_obj = role[..., 0:1]
        is_ee = role[..., 1:2]
        is_pro = role[..., 3:4]
        is_actuated = (is_ee + is_pro).clamp(0.0, 1.0)
        de_bn = self._dom_feat(dom_id, b, n, x_curr.dtype)
        v_carry = (x_curr[..., 0:3] - x_prev[..., 0:3]) * hp

        dx_k = (x_curr - x_prev) * hp
        pro_prev_n = self.norm_pro(pro_prev, dom_id).clamp(-10.0, 10.0)
        pro_curr_n = self.norm_pro(pro_curr, dom_id).clamp(-10.0, 10.0)
        dpro = (pro_curr_n - pro_prev_n) * hp_1d.view(b, 1)
        pro_bn = pro_curr_n[:, None, :].expand(b, n, PROPRIO_DIM_S57) * is_pro
        dpro_bn = dpro[:, None, :].expand(b, n, PROPRIO_DIM_S57) * is_pro
        x_curr_k = torch.cat([x_curr[..., 0:2] * (1.0 - is_obj), x_curr[..., 2:]], dim=-1)

        # Temporally-ordered 5-substep action features (strictly masked so passive OBJ gets EXACT 0.0!)
        if self.use_substep_act_seq:
            a_ord = self._encode_ordered_substep_actions(a_blk_node)
            act_kin_feat = self.kin_act_seq_enc(a_ord) * is_actuated * hp
            # Strictly masked by `is_ee` so passive `OBJ` NEVER reads any raw action directly!
            act_con_feat = self.con_act_seq_enc(a_ord) * is_ee * hp
        else:
            a_mean = a_blk_node.mean(dim=1) * hp
            act_kin_feat = a_mean
            act_con_feat = a_mean[..., 1:].norm(dim=-1, keepdim=True) * is_ee

        h_kin_p = self._encode_kin_nodes(x_prev, torch.zeros_like(v_carry), attr_u, valid, de_bn)
        h_kin_c = self._encode_kin_nodes(x_curr, v_carry, attr_u, valid, de_bn)
        obs_kin = self.kin_abduct_enc(torch.cat([
            h_kin_p, h_kin_c, symlog(dx_k), symlog(x_curr_k), act_kin_feat, pro_bn, dpro_bn, de_bn,
        ], dim=-1)) * valid.unsqueeze(-1)
        if prev_mem_kin is None:
            prev_mem_kin = torch.zeros_like(obs_kin)
        mem_kin_upd = self.mem_kin_gru(
            obs_kin.reshape(b * n, self.width), prev_mem_kin.reshape(b * n, self.width),
        ).reshape(b, n, self.width) * valid.unsqueeze(-1)
        # Strict valid gating: invalid leading/dropped transitions leave memory strictly untouched!
        mem_kin = torch.where(hp_bool, mem_kin_upd, prev_mem_kin)

        h_con_p = self._encode_con_nodes(x_prev, torch.zeros_like(v_carry), attr_u, valid, de_bn)
        h_con_c = self._encode_con_nodes(x_curr, v_carry, attr_u, valid, de_bn)
        cf_prev = self._con_state_feat(x_prev, torch.zeros_like(v_carry), is_obj)
        cf_curr = self._con_state_feat(x_curr, v_carry, is_obj)
        cf_diff = (cf_curr - cf_prev) * hp

        con_ab_parts = [h_con_p, h_con_c, cf_curr, cf_diff, act_con_feat, de_bn]
        if self.use_graph_hist_abd:
            pp = x_prev[..., 0:3]
            pc = x_curr[..., 0:3]
            rel_pp = pp[:, None, :, :] - pp[:, :, None, :]
            rel_pc = pc[:, None, :, :] - pc[:, :, None, :]
            dist_pp_sq = (rel_pp * rel_pp).sum(dim=-1, keepdim=True)
            dist_pc_sq = (rel_pc * rel_pc).sum(dim=-1, keepdim=True)
            dist_pp = (dist_pp_sq + 1e-6).sqrt()
            dist_pc = (dist_pc_sq + 1e-6).sqrt()
            dx_p = dx_k[..., 0:3]
            dx_src = symlog(dx_p[:, None, :, :].expand(b, n, n, 3))
            dx_tgt = symlog(dx_p[:, :, None, :].expand(b, n, n, 3))
            ri = role[:, :, None, :].expand(b, n, n, ROLE_DIM_S57)
            rj = role[:, None, :, :].expand(b, n, n, ROLE_DIM_S57)

            if self.use_actor_graph_hist:
                # Start/end minimum squared distance catches BOTH start-of-block and end-of-block contacts!
                dmin_sq = torch.minimum(dist_pp_sq, dist_pc_sq).squeeze(-1)
                prox_w = torch.exp(-dmin_sq / (2.0 * 0.60 * 0.60))
                vp = x_prev[..., 9:12]
                vc = x_curr[..., 9:12]
                dv = (vc - vp) * hp
                rel_vp = vp[:, None, :, :] - vp[:, :, None, :]
                rel_vc = vc[:, None, :, :] - vc[:, :, None, :]
                closing_p = (rel_pp * rel_vp).sum(dim=-1, keepdim=True) / (dist_pp + 0.05)
                closing_c = (rel_pc * rel_vc).sum(dim=-1, keepdim=True) / (dist_pc + 0.05)
                # Strictly action-free actor node state projection from `con_node_enc`!
                src_st = self.hist_src_state_proj(torch.cat([h_con_p, h_con_c], dim=-1))  # (B, N, 32)
                src_st_e = src_st[:, None, :, :].expand(b, n, n, 32)
                he_in = torch.cat([
                    symlog(rel_pp), symlog(rel_pc), dist_pp, dist_pc, symlog(closing_p), symlog(closing_c),
                    dx_src, dx_tgt,
                    symlog(vp[:, None, :, :].expand(b, n, n, 3)),
                    symlog(vc[:, None, :, :].expand(b, n, n, 3)),
                    symlog(dv[:, None, :, :].expand(b, n, n, 3)),
                    symlog(vp[:, :, None, :].expand(b, n, n, 3)),
                    symlog(vc[:, :, None, :].expand(b, n, n, 3)),
                    symlog(dv[:, :, None, :].expand(b, n, n, 3)),
                    symlog(rel_vp * hp[:, None]), symlog(rel_vc * hp[:, None]),
                    src_st_e, ri, rj,
                ], dim=-1)
            else:
                prox_w = torch.exp(-dist_pc_sq.squeeze(-1) / (2.0 * 0.60 * 0.60))
                vc_rel = symlog((x_curr[..., 9:12][:, None, :, :] - x_curr[..., 9:12][:, :, None, :]) * hp[:, None])
                he_in = torch.cat([
                    symlog(rel_pp), symlog(rel_pc), dist_pp, dist_pc,
                    dx_src, dx_tgt, vc_rel, ri, rj,
                ], dim=-1)

            he_f = self.hist_con_edge_enc(he_in)
            he_g = torch.sigmoid(self.hist_con_edge_gate(he_f).squeeze(-1)) * prox_w * m_contact * hp_1d.view(b, 1, 1)
            h_g_agg = self.hist_con_out_proj((he_f * he_g.unsqueeze(-1)).sum(dim=-2)) * valid.unsqueeze(-1)
            con_ab_parts.append(h_g_agg)

        obs_con = self.con_abduct_enc(torch.cat(con_ab_parts, dim=-1)) * valid.unsqueeze(-1)

        if self.use_pwsb:
            if prev_pwsb is None:
                lam_prev, eta_prev = self.init_pwsb_prior(b, n, x_curr.device, obs_con.dtype)
            else:
                lam_prev, eta_prev = prev_pwsb
            z_tilde = self.pwsb_mu_head(obs_con) * valid.unsqueeze(-1)
            # Bounded non-negative precision modeling approximation for correlated/repeated evidence
            raw_prec = F.softplus(self.pwsb_prec_head(obs_con))
            prec = (self.pwsb_prec_max * torch.tanh(raw_prec / self.pwsb_prec_max)) * valid.unsqueeze(-1)
            w_step = hp * valid.unsqueeze(-1)
            lam_new = lam_prev + w_step * prec
            eta_new = eta_prev + w_step * prec * z_tilde
            return mem_kin, (lam_new, eta_new), h_kin_c, h_con_c, v_carry, de_bn

        if prev_mem_con is None:
            prev_mem_con = torch.zeros_like(obs_con)
        mem_con_upd = self.mem_con_gru(
            obs_con.reshape(b * n, self.con_dim), prev_mem_con.reshape(b * n, self.con_dim),
        ).reshape(b, n, self.con_dim) * valid.unsqueeze(-1)
        mem_con = torch.where(hp_bool, mem_con_upd, prev_mem_con)
        return mem_kin, mem_con, h_kin_c, h_con_c, v_carry, de_bn

    def _compute_prior_g(self, x_root, h_con0, z_con, role, de_bn, m_contact):
        b, n, _ = x_root.shape
        if not self.use_prior_graph:
            return x_root.new_zeros((b, n, n))
        pos = x_root[:, :, 0:3]
        vel = x_root[:, :, 9:12]
        rel_p = pos[:, None, :, :] - pos[:, :, None, :]
        rel_v = vel[:, None, :, :] - vel[:, :, None, :]
        dist = (rel_p * rel_p).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
        speed = (rel_v * rel_v).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
        closing = (rel_p * rel_v).sum(dim=-1, keepdim=True) / (dist + 0.05)
        hi = h_con0[:, :, None, :].expand(b, n, n, self.con_dim)
        hj = h_con0[:, None, :, :].expand(b, n, n, self.con_dim)
        zi = z_con[:, :, None, :].expand(b, n, n, self.z_con_dim)
        zj = z_con[:, None, :, :].expand(b, n, n, self.z_con_dim)
        ri = role[:, :, None, :].expand(b, n, n, ROLE_DIM_S57)
        rj = role[:, None, :, :].expand(b, n, n, ROLE_DIM_S57)
        de = de_bn[:, :, None, :].expand(b, n, n, self.dom_dim)
        g_in = torch.cat([hi, hj, zi, zj, ri, rj, rel_p, rel_v, dist, speed, closing, de], dim=-1)
        return torch.sigmoid(self.prior_graph_head(g_in).squeeze(-1)) * m_contact

    def abduct_cached(
        self,
        ent_hist: torch.Tensor,       # (B, T+1, N, 18)
        pro_hist: torch.Tensor,       # (B, T+1, 24)
        act_hist_node: torch.Tensor,  # (B, T, 5, N, 10)
        attr: torch.Tensor,
        valid: torch.Tensor,
        dom_id: torch.Tensor,
        prev_mem=None,
        hist_valid: Optional[torch.Tensor] = None,
        prev_pwsb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        pwsb_step_weights: Optional[torch.Tensor] = None,  # (B, T) deduplication mask for PWSB!
    ) -> dict:
        b, t_frames, n, _ = ent_hist.shape
        t_trans = t_frames - 1
        assert int(act_hist_node.shape[1]) == t_trans, f'Expected {t_trans} act blocks, got {act_hist_node.shape[1]}'

        if hist_valid is None:
            hv_trans = torch.ones((b, t_trans), device=ent_hist.device, dtype=ent_hist.dtype)
        else:
            hv_trans = (hist_valid[:, :-1] * hist_valid[:, 1:]).to(ent_hist.dtype)

        role = attr[..., :ROLE_DIM_S57]
        m_kin, m_contact = build_kinematic_and_contact_masks_s60(role)

        mem_k = prev_mem[0] if (isinstance(prev_mem, tuple) and prev_mem[0] is not None) else None
        mem_c = prev_mem[1] if (isinstance(prev_mem, tuple) and prev_mem[1] is not None and not self.use_pwsb) else None
        pwsb_st = prev_pwsb if self.use_pwsb else None

        h_kin0 = h_con0 = v_carry0 = de_bn = None
        for ti in range(t_trans):
            w_ti = hv_trans[:, ti]
            if self.use_pwsb and pwsb_step_weights is not None:
                # For PWSB deduplication: kinematic stream still tracks live step validity `hv_trans[:, ti]`,
                # while PWSB natural-parameter update uses strictly deduplicated `w_pwsb = hv_trans[:, ti] * pwsb_step_weights[:, ti]`!
                w_pwsb = w_ti * pwsb_step_weights[:, ti].to(ent_hist.dtype)
                # Run kin + con with w_ti for kinematics, and scale PWSB precision by deduplication mask cleanly:
                lam_before, eta_before = pwsb_st if pwsb_st is not None else self.init_pwsb_prior(b, n, ent_hist.device, ent_hist.dtype)
                mem_k, (lam_after, eta_after), h_kin0, h_con0, v_carry0, de_bn = self._abduct_one_transition(
                    ent_hist[:, ti], ent_hist[:, ti + 1], pro_hist[:, ti], pro_hist[:, ti + 1], act_hist_node[:, ti],
                    attr, valid, dom_id, m_contact,
                    prev_mem_kin=mem_k, prev_pwsb=(lam_before, eta_before), has_prev=w_ti,
                )
                dedup_m = (w_pwsb > 0.5).view(b, 1, 1)
                pwsb_st = (torch.where(dedup_m, lam_after, lam_before), torch.where(dedup_m, eta_after, eta_before))
            else:
                mem_k, st_c, h_kin0, h_con0, v_carry0, de_bn = self._abduct_one_transition(
                    ent_hist[:, ti], ent_hist[:, ti + 1], pro_hist[:, ti], pro_hist[:, ti + 1], act_hist_node[:, ti],
                    attr, valid, dom_id, m_contact,
                    prev_mem_kin=mem_k, prev_mem_con=mem_c, prev_pwsb=pwsb_st, has_prev=w_ti,
                )
                if self.use_pwsb:
                    pwsb_st = st_c
                else:
                    mem_c = st_c

        z_kin = self.z_kin_head(mem_k) * valid.unsqueeze(-1)
        if self.use_pwsb:
            lam_f, eta_f = pwsb_st
            z_con = self.pwsb_posterior_mean(lam_f, eta_f, valid)
        else:
            lam_f, eta_f = None, None
            z_con = self.z_con_head(mem_c) * valid.unsqueeze(-1)

        hv_last = hv_trans[:, -1]
        a_hist_last = act_hist_node[:, -1, -1] * hv_last.view(b, 1, 1)
        prior_g = self._compute_prior_g(ent_hist[:, -1], h_con0, z_con, role, de_bn, m_contact)

        return dict(
            h_kin0=h_kin0, h_con0=h_con0, z_kin=z_kin, z_con=z_con, v_carry0=v_carry0,
            dom_emb_bn=de_bn, a_hist_last=a_hist_last, m_kin=m_kin, m_contact=m_contact,
            prior_g=prior_g, mem=(mem_k, mem_c), pwsb=(lam_f, eta_f),
        )

    def abduct_posthoc_factual_cache_s65m(
        self,
        x_root: torch.Tensor,
        pro_root: torch.Tensor,
        x_fact_next: torch.Tensor,
        pro_fact_next: torch.Tensor,
        a_fact_blk0: torch.Tensor,
        fact_valid: torch.Tensor,
        attr: torch.Tensor,
        valid: torch.Tensor,
        dom_id: torch.Tensor,
        cache_pre: dict,
    ) -> dict:
        """Post-hoc factual-conditioned abduction for BOTH GRU (Tasks 3/4) and PWSB (Task 7)!

        Strict Cache-Surgery Invariant:
          - Keeps `h_kin0, h_con0, v_carry0, a_hist_last, dom_emb_bn, m_kin, m_contact` STRICTLY from root time `t`.
          - Updates ONLY `(z_kin, z_con)` (under PWSB: exact 1-step additive precision update from `(lam_pre, eta_pre)`)
            and dynamically recomputes `prior_g^{(f)}` at `x_root`!
        """
        fv_mask = fact_valid > 0.5
        x_fact_safe = torch.where(fv_mask[:, None, None], x_fact_next, x_root)
        pro_fact_safe = torch.where(fv_mask[:, None], pro_fact_next, pro_root)
        a_fact_safe = torch.where(fv_mask[:, None, None, None], a_fact_blk0, torch.zeros_like(a_fact_blk0))

        mem_k_pre, mem_c_pre = cache_pre['mem']
        pwsb_pre = cache_pre['pwsb'] if self.use_pwsb else None

        mem_k_f, st_c_f, _, _, _, _ = self._abduct_one_transition(
            x_root, x_fact_safe, pro_root, pro_fact_safe, a_fact_safe,
            attr, valid, dom_id, cache_pre['m_contact'],
            prev_mem_kin=mem_k_pre, prev_mem_con=mem_c_pre, prev_pwsb=pwsb_pre, has_prev=fact_valid,
        )
        z_kin_f = self.z_kin_head(mem_k_f) * valid.unsqueeze(-1)
        if self.use_pwsb:
            lam_f, eta_f = st_c_f
            z_con_f = self.pwsb_posterior_mean(lam_f, eta_f, valid)
        else:
            lam_f, eta_f = None, None
            z_con_f = self.z_con_head(st_c_f) * valid.unsqueeze(-1)

        role = attr[..., :ROLE_DIM_S57]
        prior_g_f = self._compute_prior_g(x_root, cache_pre['h_con0'], z_con_f, role, cache_pre['dom_emb_bn'], cache_pre['m_contact'])
        return dict(
            h_kin0=cache_pre['h_kin0'], h_con0=cache_pre['h_con0'],
            z_kin=z_kin_f, z_con=z_con_f, v_carry0=cache_pre['v_carry0'],
            dom_emb_bn=cache_pre['dom_emb_bn'], a_hist_last=cache_pre['a_hist_last'],
            m_kin=cache_pre['m_kin'], m_contact=cache_pre['m_contact'],
            prior_g=prior_g_f, mem=cache_pre['mem'], pwsb=(lam_f, eta_f),
        )

    def _one_substep(
        self,
        x_cur, pro_n, h_k, h_c, v_carry, a_s, a_ps, a_mag_bn,
        attr_u, valid, de_bn, sc_ctrl_bn, sc_dyn_bn, sc_node_bn,
        is_obj, is_ee, is_pro, movable, is_actuated, has_pro_slot,
        m_kin, m_contact, prior_g,
        ri, rj, is_pro_j, de_ij, zi_k, zj_k, zi_c, zj_c, z_kin, z_con,
        gate_soft_t,
    ):
        bk, n, _ = x_cur.shape
        dt_sub = 1.0 / float(self.n_substeps)
        dt_h_kin = 0.35
        dt_h_con = 0.22
        sclip = 16.0

        p_before = x_cur[..., 0:3]
        from whatif.stage57.whatif_v8_s57 import rot6_to_mat
        R_before = rot6_to_mat(ortho_rot6(x_cur[..., 3:9]))
        g_loc_self = R_before[..., 2, :]
        da_s = a_s - a_ps

        x_ee_feat = self._x_state_feat(x_cur, is_obj)
        vc_feat = torch.cat([v_carry.clamp(-10.0, 10.0), symlog(v_carry)], dim=-1) if self.use_dual_clamp_symlog else symlog(v_carry)
        act_ee_feat = torch.cat([a_s, a_ps, da_s], dim=-1) if self.use_action_triplet else a_s
        ee_in = torch.cat([x_ee_feat, vc_feat, g_loc_self, act_ee_feat, attr_u, h_k, z_kin, de_bn], dim=-1)
        h_ee_s = self.ee_self_hid(ee_in)
        d_ee_s = (sclip * sc_ctrl_bn) * torch.tanh(self.ee_self_delta(h_ee_s) / sclip) * is_ee
        ret_ee_v = torch.sigmoid(self.ee_vel_damp(h_ee_s)) if self.use_vel_damp_heads else torch.ones((bk, n, 6), device=x_cur.device, dtype=x_cur.dtype)
        h_k = (h_k + dt_h_kin * h_ee_s * is_ee) * valid.unsqueeze(-1)

        cf_obj = self._con_state_feat(x_cur, v_carry, is_obj)
        h_obj_s = self.obj_self_hid(torch.cat([cf_obj, attr_u, h_c, z_con, de_bn], dim=-1))
        if self.training and self.contact_dropout > 0.0:
            h_obj_s = F.dropout(h_obj_s, p=0.5 * self.contact_dropout, training=True)
        ret_obj_v = torch.sigmoid(self.obj_vel_damp(h_obj_s)) if self.use_vel_damp_heads else torch.ones((bk, n, 6), device=x_cur.device, dtype=x_cur.dtype)
        h_c = (h_c + dt_h_con * h_obj_s * is_obj) * valid.unsqueeze(-1)

        d_obj_s = (sclip * sc_dyn_bn) * torch.tanh(self.obj_self_delta_world(h_obj_s) / sclip) * is_obj
        p_prop = p_before + dt_sub * (is_ee * d_ee_s[..., 0:3] + is_obj * d_obj_s[..., 0:3])
        r6_prop = x_cur[..., 3:9] + dt_sub * (is_ee * d_ee_s[..., 3:9] + is_obj * d_obj_s[..., 3:9])
        v_lin_ret = is_obj * (ret_obj_v[..., 0:3] * x_cur[..., 9:12]) + is_ee * (ret_ee_v[..., 0:3] * x_cur[..., 9:12]) + (1.0 - movable) * x_cur[..., 9:12]
        v_ang_ret = is_obj * (ret_obj_v[..., 3:6] * x_cur[..., 12:15]) + is_ee * (ret_ee_v[..., 3:6] * x_cur[..., 12:15]) + (1.0 - movable) * x_cur[..., 12:15]
        v_lin = v_lin_ret + dt_sub * (is_ee * d_ee_s[..., 9:12] + is_obj * d_obj_s[..., 9:12])
        v_ang = v_ang_ret + dt_sub * (is_ee * d_ee_s[..., 12:15] + is_obj * d_obj_s[..., 12:15])
        aux_prop = x_cur[..., 15:18] + dt_sub * (is_ee * d_ee_s[..., 15:18] + is_obj * d_obj_s[..., 15:18])
        x_cur = torch.cat([p_prop, r6_prop, v_lin, v_ang, aux_prop], dim=-1) * movable + x_cur * (1.0 - movable)

        act_pro_feat = torch.cat([a_s[:, 6], a_ps[:, 6], da_s[:, 6]], dim=-1) if self.use_action_triplet else a_s[:, 6]
        pro_in = torch.cat([pro_n.clamp(-10.0, 10.0), act_pro_feat, h_k[:, 6], z_kin[:, 6], de_bn[:, 6]], dim=-1)
        hp_self = self.proprio_self_hid(pro_in)
        ret_pro = torch.sigmoid(self.proprio_ret(hp_self)) if self.use_vel_damp_heads else torch.ones_like(pro_n)
        pro_next = ret_pro * pro_n + self.proprio_self_delta(hp_self) * dt_sub
        pro_n = (pro_next * has_pro_slot + pro_n * (1.0 - has_pro_slot)).clamp(-12.0, 12.0)
        h_k = (h_k + dt_h_kin * is_pro * hp_self.unsqueeze(-2)) * valid.unsqueeze(-1)

        ep_sub_acc = x_cur.new_zeros((bk, n, n))
        ep_sub_max = x_cur.new_zeros((bk, n, n))

        # Kinematic Subgraph `M_kin`
        pos_k = x_cur[..., 0:3]
        v_live_k = (pos_k - p_before) / dt_sub
        rel_pk = pos_k[:, None, :, :] - pos_k[:, :, None, :]
        rel_vk = v_live_k[:, None, :, :] - v_live_k[:, :, None, :]
        rel_vck = v_carry[:, None, :, :] - v_carry[:, :, None, :]
        x_sym_k = symlog(x_cur)
        xss_k = x_sym_k[:, None, :, :].expand(bk, n, n, STATE_DIM_S57)
        xts_k = x_sym_k[:, :, None, :].expand(bk, n, n, STATE_DIM_S57)
        if self.use_dual_clamp_symlog:
            x_lin_k = x_cur.clamp(-10.0, 10.0)
            x_pair_k = [x_lin_k[:, None, :, :].expand(bk, n, n, STATE_DIM_S57),
                        x_lin_k[:, :, None, :].expand(bk, n, n, STATE_DIM_S57), xss_k, xts_k]
        else:
            x_pair_k = [xss_k, xts_k]
        as_k = a_s[:, None, :, :].expand(bk, n, n, self.step_act_dim)
        at_k = a_s[:, :, None, :].expand(bk, n, n, self.step_act_dim)
        pro_src_k = pro_n.clamp(-10.0, 10.0)[:, None, None, :].expand(bk, n, n, PROPRIO_DIM_S57) * is_pro_j
        hi_k = h_k[:, :, None, :].expand(bk, n, n, self.width)
        hj_k = h_k[:, None, :, :].expand(bk, n, n, self.width)

        kin_in = torch.cat([
            rel_pk, rel_vk, rel_vck, *x_pair_k, as_k, at_k, pro_src_k,
            hi_k, hj_k, zi_k, zj_k, ri, rj, de_ij,
        ], dim=-1)
        k_feat = self.kin_edge_enc(kin_in)
        ep_k = m_kin if self.fixed_kin_graph else (torch.sigmoid(8.0 * torch.tanh(self.kin_edge_gate(k_feat).squeeze(-1) / 8.0)) * m_kin)
        d_kin_raw = self.kin_impulse_head(torch.cat([k_feat, rel_pk, rel_vk, at_k], dim=-1))
        d_kin_ij = (sclip * sc_node_bn[:, :, None, :]) * torch.tanh(d_kin_raw / sclip) * ep_k.unsqueeze(-1)
        d_kin = d_kin_ij.sum(dim=-2) * dt_sub * is_actuated
        x_cur = (x_cur + d_kin) * movable + x_cur * (1.0 - movable)
        k_agg = (k_feat * ep_k.unsqueeze(-1)).sum(dim=-2)
        pro_n = (pro_n + self.pro_msg_head(torch.cat([k_agg[:, 6], pro_n.clamp(-10.0, 10.0)], dim=-1)) * dt_sub * has_pro_slot).clamp(-12.0, 12.0)
        h_k = self.h_kin_norm(h_k + dt_h_kin * self.kin_node_upd(torch.cat([h_k, k_agg], dim=-1)) * is_actuated) * valid.unsqueeze(-1)

        # Detach EE kinematics at `M_kin -> M_contact` boundary
        x_for_con = is_ee * x_cur.detach() + (1.0 - is_ee) * x_cur
        p_before_con = is_ee * p_before.detach() + (1.0 - is_ee) * p_before
        v_live_ee = (x_for_con[..., 0:3] - p_before_con) / dt_sub
        d_kin_con = is_ee * (d_kin[..., 0:3].detach() / dt_sub)
        h_c_ee = self._encode_con_nodes(x_for_con, is_ee * v_live_ee + (1.0 - is_ee) * v_carry, attr_u, valid, de_bn)
        h_c = (is_obj * h_c + (1.0 - is_obj) * h_c_ee) * valid.unsqueeze(-1)

        # Contact Subgraph `M_contact` (L=2 hops)
        for _hop in range(self.n_hops):
            pos = x_for_con[..., 0:3]
            v_live = (pos - p_before_con) / dt_sub
            rel_p = pos[:, None, :, :] - pos[:, :, None, :]
            rel_v = v_live[:, None, :, :] - v_live[:, :, None, :]
            dist_sq = (rel_p * rel_p).sum(dim=-1, keepdim=True)
            dist_p = (dist_sq + 1e-6).sqrt()
            dist_v = (rel_v * rel_v).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
            closing = (rel_p * rel_v).sum(dim=-1, keepdim=True) / (dist_p + 0.05)

            z_i = symlog(pos[:, :, None, 2:3].expand(bk, n, n, 1))
            z_j = symlog(pos[:, None, :, 2:3].expand(bk, n, n, 1))
            aux_src = symlog(x_for_con[:, None, :, 15:18].expand(bk, n, n, 3))
            aux_tgt = symlog(x_for_con[:, :, None, 15:18].expand(bk, n, n, 3))
            a_src_norm = a_mag_bn[:, None, :, :].expand(bk, n, n, 1)
            hi_c = h_c[:, :, None, :].expand(bk, n, n, self.con_dim)
            hj_c = h_c[:, None, :, :].expand(bk, n, n, self.con_dim)

            v_src_w = v_live[:, None, :, :].expand(bk, n, n, 3)
            v_tgt_w = v_live[:, :, None, :].expand(bk, n, n, 3)
            d_kin_w = d_kin_con[:, None, :, :].expand(bk, n, n, 3)
            r6_src_w = x_for_con[:, None, :, 3:9].expand(bk, n, n, 6)
            r6_tgt_w = x_for_con[:, :, None, 3:9].expand(bk, n, n, 6)
            vlin_src_w = symlog(x_for_con[:, None, :, 9:12].expand(bk, n, n, 3))
            vlin_tgt_w = symlog(x_for_con[:, :, None, 9:12].expand(bk, n, n, 3))
            w_src_w = x_for_con[:, None, :, 12:15].expand(bk, n, n, 3)
            w_tgt_w = x_for_con[:, :, None, 12:15].expand(bk, n, n, 3)
            rel_vc_w = v_carry[:, None, :, :] - v_carry[:, :, None, :]
            vc_src_w = v_carry[:, None, :, :].expand(bk, n, n, 3)

            e_parts = [
                rel_p, dist_p, rel_v, dist_v, closing, v_src_w, v_tgt_w, d_kin_w,
                r6_src_w, r6_tgt_w, vlin_src_w, vlin_tgt_w, w_src_w, w_tgt_w,
                rel_vc_w, vc_src_w, z_i, z_j, aux_src, aux_tgt, a_src_norm,
                hi_c, hj_c, zi_c, zj_c, ri, rj,
            ]
            if self.use_prior_graph:
                e_parts.append(prior_g.unsqueeze(-1))
            e_parts.append(de_ij)
            e_feat = self.edge_enc(torch.cat(e_parts, dim=-1))
            if self.training and self.contact_dropout > 0.0:
                e_feat = F.dropout(e_feat, p=self.contact_dropout, training=True)

            if self.simple_gate:
                g_sig = torch.sigmoid(self.edge_gate(e_feat).squeeze(-1))
                tau = self.simple_gate_thresh
                ep_c = (F.relu(g_sig - tau) / max(1e-6, 1.0 - tau)) * m_contact
            else:
                raw_c = 12.0 * torch.tanh(self.edge_gate(e_feat).squeeze(-1) / 12.0)
                g_sig = torch.sigmoid(raw_c)
                g_hard = (F.relu(g_sig - 0.015) / (1.0 - 0.015)).clamp(0.0, 1.0)
                g_raw = gate_soft_t * g_sig + (1.0 - gate_soft_t) * g_hard
                ep_c = g_raw * (g_raw > 1e-5).to(g_raw.dtype) * m_contact

            e_prob_full = ep_c + ep_k
            ep_sub_acc = ep_sub_acc + e_prob_full
            ep_sub_max = torch.maximum(ep_sub_max, e_prob_full)

            m_tot = self.base_msg(e_feat)
            ep_c_u = ep_c.unsqueeze(-1)
            imp_in = torch.cat([m_tot, rel_p, dist_p, rel_v, v_src_w, d_kin_w, closing], dim=-1) if self.use_imp_geom_shortcut else m_tot
            d_raw = self.edge_imp_world_head(imp_in)
            d_ij = (sclip * sc_node_bn[:, :, None, :]) * torch.tanh(d_raw / sclip) * ep_c_u
            d_sum = d_ij.sum(dim=-2) * dt_sub
            r6_next = x_cur[..., 3:9] + d_sum[..., 3:9] * is_obj
            x_cur = torch.cat([
                x_cur[..., 0:3] + d_sum[..., 0:3], r6_next, x_cur[..., 9:18] + d_sum[..., 9:18],
            ], dim=-1) * movable + x_cur * (1.0 - movable)

            x_for_con = is_ee * x_cur.detach() + (1.0 - is_ee) * x_cur
            m_agg = (m_tot * ep_c_u).sum(dim=-2)
            cf_after = self._con_state_feat(x_for_con, v_carry, is_obj)
            h_c_next = self.h_con_norm(
                h_c + dt_h_con * self.con_node_upd(torch.cat([h_c, m_agg, cf_after], dim=-1)) * is_obj
            )
            h_c = (is_obj * h_c_next + (1.0 - is_obj) * h_c) * valid.unsqueeze(-1)

        v_step = (x_cur[..., 0:3] - p_before) / dt_sub
        v_carry = ((0.55 * v_carry + 0.45 * v_step) if self.use_v_carry_ema else v_step) * movable
        return x_cur, pro_n, h_k, h_c, v_carry, ep_sub_acc, ep_sub_max

    def _step_one_block(
        self, x_init, pro_init, a_blk_node, a_prev_init,
        attr, valid, dom_id, h_kin, h_con, z_kin, z_con, v_carry,
        dom_emb_bn, m_kin, m_contact, prior_g, gate_soft=0.25,
    ):
        bk, n, _ = x_init.shape
        attr_u = self._attr_feat(attr)
        role = attr[..., :ROLE_DIM_S57]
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
        a_prev_s = a_prev_init
        gate_soft_t = gate_soft if isinstance(gate_soft, torch.Tensor) else x_init.new_tensor(float(gate_soft))

        ep_accum = x_init.new_zeros((bk, n, n))
        ep_max = x_init.new_zeros((bk, n, n))
        ep_count = self.n_substeps * self.n_hops

        ri = role[:, :, None, :].expand(bk, n, n, ROLE_DIM_S57)
        rj = role[:, None, :, :].expand(bk, n, n, ROLE_DIM_S57)
        is_pro_j = rj[..., 3:4]
        de_ij = dom_emb_bn[:, :, None, :].expand(bk, n, n, self.dom_dim)
        zi_k = z_kin[:, :, None, :].expand(bk, n, n, self.z_kin_dim)
        zj_k = z_kin[:, None, :, :].expand(bk, n, n, self.z_kin_dim)
        zi_c = z_con[:, :, None, :].expand(bk, n, n, self.z_con_dim)
        zj_c = z_con[:, None, :, :].expand(bk, n, n, self.z_con_dim)

        for sub in range(BLOCK_STEPS_S57):
            a_s = a_blk_node[:, sub]
            a_mag = a_s[..., 1:].norm(dim=-1, keepdim=True)
            x_cur, pro_n, h_k, h_c, v_carry, ep_sub_acc, ep_sub_max = self._one_substep(
                x_cur, pro_n, h_k, h_c, v_carry, a_s, a_prev_s, a_mag,
                attr_u, valid, dom_emb_bn, sc_ctrl_bn, sc_dyn_bn, sc_node_bn,
                is_obj, is_ee, is_pro, movable, is_actuated, has_pro_slot,
                m_kin, m_contact, prior_g,
                ri, rj, is_pro_j, de_ij, zi_k, zj_k, zi_c, zj_c, z_kin, z_con,
                gate_soft_t,
            )
            ep_accum = ep_accum + ep_sub_acc
            ep_max = torch.maximum(ep_max, ep_sub_max)
            a_prev_s = a_s

        r6_fin = ortho_rot6(x_cur[..., 3:9])
        cm_ctrl_bn = self.ch_mask_ctrl[dom_id][:, None, :].expand(bk, n, STATE_DIM_S57)
        cm_dyn_bn = self.ch_mask_dyn[dom_id][:, None, :].expand(bk, n, STATE_DIM_S57)
        cm_bn = is_obj * cm_dyn_bn + (1.0 - is_obj) * cm_ctrl_bn
        x_raw_fin = torch.cat([x_cur[..., 0:3], r6_fin, x_cur[..., 9:18]], dim=-1) * movable + x_cur * (1.0 - movable)
        x_cur = x_raw_fin * cm_bn + x_init * (1.0 - cm_bn)

        pro_out = self.denorm_pro(pro_n, dom_id) * has_pro_slot
        return x_cur, pro_out, h_k, h_c, v_carry, a_prev_s, ep_accum / float(ep_count), ep_max

    def rollout_from_cache(
        self, x0, pro0, a_node_seq, attr, valid, dom_id, cache,
        gate_soft=0.25, gate_warmup=False, return_inv=False,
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
        a_prev_s = _exp_b(cache['a_hist_last'])
        m_kin = _exp_b(cache['m_kin'])
        m_contact = _exp_b(cache['m_contact'])
        prior_g = _exp_b(cache['prior_g'])

        a_flat = a_node_seq.reshape(bk, h_len, BLOCK_STEPS_S57, n, ACT_DIM_NODE_S57)
        poses, pros, eps, ep_maxs = [], [], [], []
        for hi in range(h_len):
            x_cur, pro_cur, h_k, h_c, v_carry, a_prev_s, ep_b, epm_b = self._step_one_block(
                x_cur, pro_cur, a_flat[:, hi], a_prev_s,
                attr_bk, valid_bk, dom_bk,
                h_k, h_c, z_k, z_c, v_carry, de_bn, m_kin, m_contact, prior_g,
                gate_soft=gate_soft,
            )
            poses.append(x_cur)
            pros.append(pro_cur)
            eps.append(ep_b)
            ep_maxs.append(epm_b)

        return dict(
            pose=torch.stack(poses, dim=1).unflatten(0, (b_sz, k_cnt)),
            proprio=torch.stack(pros, dim=1).unflatten(0, (b_sz, k_cnt)),
            e_prob=torch.stack(eps, dim=1).unflatten(0, (b_sz, k_cnt)),
            e_prob_max=torch.stack(ep_maxs, dim=1).unflatten(0, (b_sz, k_cnt)),
            prior_g=cache['prior_g'],
            m_kin=cache['m_kin'],
            m_contact=cache['m_contact'],
            z_con=cache['z_con'],
            z_kin=cache['z_kin'],
            pwsb=cache['pwsb'],
        )

    def forward_batch(self, batch, gate_soft=0.25, gate_warmup=False, return_inv=False, prev_pwsb=None, pwsb_step_weights=None):
        attr, valid = extract_attr_s57(batch)
        ent_h = batch['ent_hist']
        pro_h = batch['pro_hist']
        cache = self.abduct_cached(
            ent_h, pro_h, batch['act_hist_node'], attr, valid, batch['domain_id'],
            prev_mem=None, hist_valid=batch.get('hist_valid', None),
            prev_pwsb=prev_pwsb, pwsb_step_weights=pwsb_step_weights,
        )
        return self.rollout_from_cache(
            ent_h[:, -1], pro_h[:, -1], batch['a_node_seq'], attr, valid, batch['domain_id'], cache,
            gate_soft=gate_soft, gate_warmup=gate_warmup, return_inv=False,
        )


def _dom_weighted_mean(val_t: torch.Tensor, wt_t: torch.Tensor, dom_oh: torch.Tensor) -> torch.Tensor:
    dims = tuple(range(1, val_t.ndim))
    num_b = (val_t * wt_t).sum(dim=dims)
    den_b = wt_t.sum(dim=dims)
    dom_num = (num_b[:, None] * dom_oh).sum(dim=0)
    dom_den = (den_b[:, None] * dom_oh).sum(dim=0)
    has_d = (dom_den > 1e-6).to(val_t.dtype)
    return ((dom_num / dom_den.clamp_min(1e-6)) * has_d).sum() / has_d.sum().clamp_min(1.0)


def compute_main_and_ms_loss_s65m(
    model: WhatIfS65M,
    batch: dict,
    gate_soft_t: torch.Tensor,
    gate_warmup_t: torch.Tensor,
    sp_ramp_t: torch.Tensor,
    tf_h: int = 1,
    huber_beta: float = 2.5,
    cache_override: Optional[dict] = None,
) -> Tuple[torch.Tensor, dict]:
    """Generalized prospective counterfactual + multi-start `l_tf` loss supporting ANY `hist_steps` (`2` or `6`) & PWSB!"""
    attr_b, valid_b = extract_attr_s57(batch)
    ent_h = batch['ent_hist']
    pro_h = batch['pro_hist']
    t_frames = int(ent_h.shape[1])
    t_steps = t_frames - 1

    if cache_override is None:
        cache0 = model.abduct_cached(
            ent_h, pro_h, batch['act_hist_node'], attr_b, valid_b, batch['domain_id'],
            prev_mem=None, hist_valid=batch.get('hist_valid', None),
        )
    else:
        cache0 = cache_override

    out = model.rollout_from_cache(
        ent_h[:, -1], pro_h[:, -1], batch['a_node_seq'], attr_b, valid_b, batch['domain_id'], cache0,
        gate_soft=gate_soft_t, gate_warmup=gate_warmup_t, return_inv=False,
    )
    pose_pred = out['pose']
    pro_pred = out['proprio']
    ep = out['e_prob']
    prior_g = out['prior_g']
    m_contact = out['m_contact']

    pose_true = batch['ent_fut']
    pro_true = batch['pro_fut']
    dom_id = batch['domain_id']
    role = batch['role']
    k_cnt = int(pose_pred.shape[1])
    v_step = batch.get('valid_step_fut', None)
    v_step = pose_pred.new_ones(pose_pred.shape[:3]) if v_step is None else v_step.to(pose_pred.dtype)
    v_5d = v_step[:, :, :, None, None]

    is_obj = (role[:, :, 0] > 0.5).to(pose_pred.dtype)
    is_ee = (role[:, :, 1] > 0.5).to(pose_pred.dtype)
    has_pro = (role[:, 6, 3] > 0.5).to(pose_pred.dtype)

    sc_ctrl_h = model.scale_ctrl_h[dom_id][:, None, :, None, :]
    sc_dyn_h = model.scale_dyn_h[dom_id][:, None, :, None, :]
    sc_eff_ctrl_h = model.scale_eff_ctrl_h[dom_id][:, None, :, None, :]
    sc_eff_dyn_h = model.scale_eff_dyn_h[dom_id][:, None, :, None, :]
    cm_ctrl = model.ch_mask_ctrl[dom_id][:, None, None, None, :]
    cm_dyn = model.ch_mask_dyn[dom_id][:, None, None, None, :]
    pro_sd = model.pro_std[dom_id][:, None, None, :]
    hw = model._loss_hw.to(pose_pred.dtype)
    cw = model._loss_cw.to(pose_pred.dtype)
    dom_oh = F.one_hot(dom_id, num_classes=model.n_domains).to(pose_pred.dtype)

    err_abs = pose_pred - pose_true
    l_state_ctrl = _dom_weighted_mean(_robust_sq_vec(err_abs / sc_ctrl_h, beta=huber_beta), is_ee[:, None, None, :, None] * hw * cw * cm_ctrl * v_5d, dom_oh)
    l_state_dyn = _dom_weighted_mean(_robust_sq_vec(err_abs / sc_dyn_h, beta=huber_beta), is_obj[:, None, None, :, None] * hw * cw * cm_dyn * v_5d, dom_oh)
    l_pos_disp_dyn = _dom_weighted_mean(_robust_sq_vec(err_abs[..., :3] / sc_dyn_h[..., :3], beta=huber_beta), is_obj[:, None, None, :, None] * hw * cm_dyn[..., :3] * v_5d, dom_oh)
    hw_p = hw[:, :, :, 0, 0][..., None]
    l_pro = _dom_weighted_mean(_robust_sq_vec((pro_pred - pro_true) / pro_sd, beta=huber_beta), (has_pro[:, None, None, None] * hw_p * v_step[..., None]).expand_as(pro_pred), dom_oh)

    pa, pb = model._pair_a3, model._pair_b3
    v_pair = v_step[:, pa] * v_step[:, pb]
    v_pair_5d = v_pair[:, :, :, None, None]
    d_err = (pose_pred[:, pa] - pose_pred[:, pb]) - (pose_true[:, pa] - pose_true[:, pb])
    l_eff_ctrl = _dom_weighted_mean(_robust_sq_vec(d_err / sc_eff_ctrl_h, beta=huber_beta), is_ee[:, None, None, :, None] * hw * cw * cm_ctrl * v_pair_5d, dom_oh)
    l_eff_dyn = _dom_weighted_mean(_robust_sq_vec(d_err / sc_eff_dyn_h, beta=huber_beta), is_obj[:, None, None, :, None] * hw * cw * cm_dyn * v_pair_5d, dom_oh)
    l_pos_eff_dyn = _dom_weighted_mean(_robust_sq_vec(d_err[..., :3] / sc_eff_dyn_h[..., :3], beta=huber_beta), is_obj[:, None, None, :, None] * hw * cm_dyn[..., :3] * v_pair_5d, dom_oh)
    l_rot_eff_dyn = _dom_weighted_mean(_robust_sq_vec(d_err[..., 3:9] / sc_eff_dyn_h[..., 3:9], beta=huber_beta), is_obj[:, None, None, :, None] * hw * cm_dyn[..., 3:9] * v_pair_5d, dom_oh)
    dp_pro_err = (pro_pred[:, pa] - pro_pred[:, pb]) - (pro_true[:, pa] - pro_true[:, pb])
    l_eff_pro = _dom_weighted_mean(_robust_sq_vec(dp_pro_err / pro_sd, beta=huber_beta), (has_pro[:, None, None, None] * hw_p * v_pair[..., None]).expand_as(dp_pro_err), dom_oh)

    # Generalized Multi-Start `l_tf` supporting arbitrary `hist_steps` (`2` or `6`!)
    h_tf = int(tf_h)
    h_roll = 2 if (h_tf <= 3) else 1
    b_sz = int(dom_id.size(0))
    v_hist_ok = v_step[:, :, h_tf - 1:h_tf]
    v_tf_seq = v_hist_ok * v_step[:, :, h_tf:h_tf + h_roll]
    v_tf_5d = v_tf_seq[:, :, :, None, None]

    xh_list, ph_list, ah_list, hv_list = [], [], [], []
    hv_in = batch.get('hist_valid', None)
    for off in range(h_tf - t_frames, h_tf):
        if off < 0:
            idx_h = t_frames + off
            xh_list.append(ent_h[:, idx_h:idx_h + 1].expand(-1, k_cnt, -1, -1))
            ph_list.append(pro_h[:, idx_h:idx_h + 1].expand(-1, k_cnt, -1))
            if hv_in is not None:
                hv_list.append(hv_in[:, idx_h:idx_h + 1].expand(-1, k_cnt))
            else:
                hv_list.append(pose_pred.new_ones((b_sz, k_cnt)))
        else:
            xh_list.append(pose_true[:, :, off])
            ph_list.append(pro_true[:, :, off])
            hv_list.append(v_step[:, :, off])
    for off_a in range(h_tf - t_steps, h_tf):
        if off_a < 0:
            idx_a = t_steps + off_a
            ah_list.append(batch['act_hist_node'][:, idx_a:idx_a + 1].expand(-1, k_cnt, -1, -1, -1))
        else:
            ah_list.append(batch['a_node_seq'][:, :, off_a])

    xh_tf = torch.stack(xh_list, dim=2).reshape(b_sz * k_cnt, t_frames, N_SLOTS_S57, STATE_DIM_S57)
    ph_tf = torch.stack(ph_list, dim=2).reshape(b_sz * k_cnt, t_frames, PROPRIO_DIM_S57)
    ah_tf = torch.stack(ah_list, dim=2).reshape(b_sz * k_cnt, t_steps, BLOCK_STEPS_S57, N_SLOTS_S57, ACT_DIM_NODE_S57)
    hv_tf = torch.stack(hv_list, dim=2).reshape(b_sz * k_cnt, t_frames).to(pose_pred.dtype)

    attr_tf = attr_b[:, None].expand(-1, k_cnt, -1, -1).reshape(b_sz * k_cnt, N_SLOTS_S57, -1)
    valid_tf = valid_b[:, None].expand(-1, k_cnt, -1).reshape(b_sz * k_cnt, N_SLOTS_S57)
    dom_tf = dom_id[:, None].expand(-1, k_cnt).reshape(b_sz * k_cnt)
    a_next_tf = batch['a_node_seq'][:, :, h_tf:h_tf + h_roll].reshape(b_sz * k_cnt, 1, h_roll, BLOCK_STEPS_S57, N_SLOTS_S57, ACT_DIM_NODE_S57)

    cache_tf = model.abduct_cached(xh_tf, ph_tf, ah_tf, attr_tf, valid_tf, dom_tf, prev_mem=None, hist_valid=hv_tf)
    out_tf = model.rollout_from_cache(
        xh_tf[:, -1], ph_tf[:, -1], a_next_tf, attr_tf, valid_tf, dom_tf, cache_tf,
        gate_soft=gate_soft_t, gate_warmup=gate_warmup_t, return_inv=False,
    )
    p_hat_tf = out_tf['pose'][:, 0].unflatten(0, (b_sz, k_cnt))
    pro_hat_tf = out_tf['proprio'][:, 0].unflatten(0, (b_sz, k_cnt))
    p_true_tf = pose_true[:, :, h_tf:h_tf + h_roll]
    err_tf = p_hat_tf - p_true_tf
    pro_err_tf = pro_hat_tf - pro_true[:, :, h_tf:h_tf + h_roll]

    l_tf_dyn = _dom_weighted_mean(_robust_sq_vec(err_tf / sc_dyn_h[:, :, :h_roll], beta=huber_beta), is_obj[:, None, None, :, None] * cw * cm_dyn * v_tf_5d, dom_oh)
    l_tf_ctrl = _dom_weighted_mean(_robust_sq_vec(err_tf / sc_ctrl_h[:, :, :h_roll], beta=huber_beta), is_ee[:, None, None, :, None] * cw * cm_ctrl * v_tf_5d, dom_oh)
    l_tf_pro = _dom_weighted_mean(_robust_sq_vec(pro_err_tf / pro_sd, beta=huber_beta), (has_pro[:, None, None, None] * v_tf_seq[..., None]).expand_as(pro_hat_tf), dom_oh)
    v_tf_pair = (v_tf_seq[:, pa] * v_tf_seq[:, pb])[:, :, :, None, None]
    de_tf = (p_hat_tf[:, pa] - p_hat_tf[:, pb]) - (p_true_tf[:, pa] - p_true_tf[:, pb])
    l_tf_eff_dyn = _dom_weighted_mean(_robust_sq_vec(de_tf[..., :3] / sc_eff_dyn_h[:, :, h_tf:h_tf + h_roll, :, :3], beta=huber_beta), is_obj[:, None, None, :, None] * cm_dyn[..., :3] * v_tf_pair, dom_oh)

    # Gentle unbiased L1 contact-gate regularizer (identical to Stage 65/65f/65h/65l)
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
    ep_pen = (m_ep_d * has_ep).sum() / has_ep.sum().clamp_min(1.0)
    gp_pen = (m_gp_d * has_gp).sum() / has_gp.sum().clamp_min(1.0)
    l_sparse = sp_ramp_t * 0.004 * (ep_pen + gp_pen) + 1e-4 * (prior_g.pow(2).mean())

    loss = (
        3.5 * l_state_ctrl + 2.0 * l_state_dyn + 3.5 * l_pos_disp_dyn + 3.5 * l_pro
        + 5.0 * l_eff_ctrl + 5.0 * l_eff_dyn + 7.5 * l_pos_eff_dyn + 1.5 * l_rot_eff_dyn + 4.0 * l_eff_pro
        + 3.0 * l_tf_dyn + 3.5 * l_tf_eff_dyn + 2.5 * l_tf_ctrl + 2.0 * l_tf_pro + l_sparse
    )
    return loss, dict(cache0=cache0, l_main=loss)


def compute_cross_branch_abduct_loss_s65m(
    model: WhatIfS65M,
    batch: dict,
    cache_pre: dict,
    gate_soft_t: torch.Tensor,
    sp_ramp_t: torch.Tensor,
    huber_beta: float = 2.5,
) -> torch.Tensor:
    """Exact cross-branch `L_abduct` over all ordered pairs `(f, b), b != f` for BOTH GRU (Tasks 3/4) & PWSB (Task 7)!"""
    attr, valid = extract_attr_s57(batch)
    ent_h = batch['ent_hist']
    pro_h = batch['pro_hist']
    dom_id = batch['domain_id']
    role = batch['role']
    b_sz, k_cnt = int(batch['a_node_seq'].shape[0]), int(batch['a_node_seq'].shape[1])
    assert k_cnt == 3

    v_step = batch.get('valid_step_fut', None)
    v_h0 = ent_h.new_ones((b_sz, k_cnt)) if v_step is None else v_step[:, :, 0].to(ent_h.dtype)

    def _exp3(t):
        if t is None:
            return None
        return t[:, None].expand(b_sz, 3, *t.shape[1:]).reshape(b_sz * 3, *t.shape[1:])

    cache_pre_3 = dict(
        h_kin0=_exp3(cache_pre['h_kin0']),
        h_con0=_exp3(cache_pre['h_con0']),
        v_carry0=_exp3(cache_pre['v_carry0']),
        dom_emb_bn=_exp3(cache_pre['dom_emb_bn']),
        a_hist_last=_exp3(cache_pre['a_hist_last']),
        m_kin=_exp3(cache_pre['m_kin']),
        m_contact=_exp3(cache_pre['m_contact']),
        mem=(_exp3(cache_pre['mem'][0]), _exp3(cache_pre['mem'][1])),
        pwsb=(_exp3(cache_pre['pwsb'][0]), _exp3(cache_pre['pwsb'][1])) if model.use_pwsb else (None, None),
    )

    x_root_3 = _exp3(ent_h[:, -1])
    pro_root_3 = _exp3(pro_h[:, -1])
    attr_3 = _exp3(attr)
    valid_3 = _exp3(valid)
    dom_3 = _exp3(dom_id)

    cache_f_3 = model.abduct_posthoc_factual_cache_s65m(
        x_root=x_root_3, pro_root=pro_root_3,
        x_fact_next=batch['ent_fut'][:, :, 0].reshape(b_sz * 3, N_SLOTS_S57, STATE_DIM_S57),
        pro_fact_next=batch['pro_fut'][:, :, 0].reshape(b_sz * 3, PROPRIO_DIM_S57),
        a_fact_blk0=batch['a_node_seq'][:, :, 0].reshape(b_sz * 3, BLOCK_STEPS_S57, N_SLOTS_S57, ACT_DIM_NODE_S57),
        fact_valid=v_h0.reshape(b_sz * 3),
        attr=attr_3, valid=valid_3, dom_id=dom_3, cache_pre=cache_pre_3,
    )

    unobs_idx = _get_unobs_idx_k3(ent_h.device)
    a_unobs_3 = batch['a_node_seq'][:, unobs_idx, 0:1].reshape(b_sz * 3, 2, 1, BLOCK_STEPS_S57, N_SLOTS_S57, ACT_DIM_NODE_S57)
    out_unobs = model.rollout_from_cache(
        x_root_3, pro_root_3, a_unobs_3, attr_3, valid_3, dom_3, cache_f_3,
        gate_soft=gate_soft_t, gate_warmup=False, return_inv=False,
    )
    pose_hat = out_unobs['pose'][:, :, 0].reshape(b_sz, 6, N_SLOTS_S57, STATE_DIM_S57)
    pro_hat = out_unobs['proprio'][:, :, 0].reshape(b_sz, 6, PROPRIO_DIM_S57)
    pose_true = batch['ent_fut'][:, unobs_idx, 0].reshape(b_sz, 6, N_SLOTS_S57, STATE_DIM_S57)
    pro_true = batch['pro_fut'][:, unobs_idx, 0].reshape(b_sz, 6, PROPRIO_DIM_S57)

    v_fb = (v_h0[:, :, None] * v_h0[:, unobs_idx]).reshape(b_sz, 6)
    v_fb_4d = v_fb[:, :, None, None]
    is_obj = (role[:, :, 0] > 0.5).to(pose_hat.dtype)
    is_ee = (role[:, :, 1] > 0.5).to(pose_hat.dtype)
    has_pro = (role[:, 6, 3] > 0.5).to(pose_hat.dtype)
    sc_ctrl_h0 = model.scale_ctrl_h[dom_id, 0][:, None, None, :]
    sc_dyn_h0 = model.scale_dyn_h[dom_id, 0][:, None, None, :]
    cm_ctrl = model.ch_mask_ctrl[dom_id][:, None, None, :]
    cm_dyn = model.ch_mask_dyn[dom_id][:, None, None, :]
    pro_sd = model.pro_std[dom_id][:, None, :]
    cw = model._loss_cw.to(pose_hat.dtype).view(1, 1, 1, STATE_DIM_S57)
    dom_oh = F.one_hot(dom_id, num_classes=model.n_domains).to(pose_hat.dtype)

    err = pose_hat - pose_true
    l_abd_ctrl = _dom_weighted_mean(_robust_sq_vec(err / sc_ctrl_h0, beta=huber_beta), is_ee[:, None, :, None] * cw * cm_ctrl * v_fb_4d, dom_oh)
    l_abd_dyn = _dom_weighted_mean(_robust_sq_vec(err / sc_dyn_h0, beta=huber_beta), is_obj[:, None, :, None] * cw * cm_dyn * v_fb_4d, dom_oh)
    l_abd_pos = _dom_weighted_mean(_robust_sq_vec(err[..., :3] / sc_dyn_h0[..., :3], beta=huber_beta), is_obj[:, None, :, None] * cm_dyn[..., :3] * v_fb_4d, dom_oh)
    l_abd_pro = _dom_weighted_mean(_robust_sq_vec((pro_hat - pro_true) / pro_sd, beta=huber_beta), (has_pro[:, None, None] * v_fb[:, :, None]).expand_as(pro_hat), dom_oh)

    if model.use_prior_graph:
        prior_g_f = cache_f_3['prior_g'].reshape(b_sz, 3, N_SLOTS_S57, N_SLOTS_S57)
        mc_4d = cache_pre['m_contact'][:, None] * v_h0[:, :, None, None]
        gp_num_b = (prior_g_f * mc_4d).sum(dim=(1, 2, 3))
        gp_den_b = mc_4d.sum(dim=(1, 2, 3))
        d_gp_den = (gp_den_b[:, None] * dom_oh).sum(dim=0)
        has_gp = (d_gp_den > 1e-6).to(pose_hat.dtype)
        m_gp_d = (gp_num_b[:, None] * dom_oh).sum(dim=0) / d_gp_den.clamp_min(1.0)
        gp_pen = (m_gp_d * has_gp).sum() / has_gp.sum().clamp_min(1.0)
        gp_l2 = (prior_g_f.pow(2) * mc_4d).sum() / mc_4d.sum().clamp_min(1.0)
        l_abd_sp = sp_ramp_t * 0.004 * gp_pen + 1e-4 * gp_l2
    else:
        l_abd_sp = pose_hat.new_zeros(())

    return 1.5 * l_abd_ctrl + 2.5 * l_abd_dyn + 4.0 * l_abd_pos + 1.5 * l_abd_pro + l_abd_sp


def compute_total_loss_s65m(
    model: WhatIfS65M,
    batch: dict,
    gate_soft_t: torch.Tensor,
    gate_warmup_t: torch.Tensor,
    sp_ramp_t: torch.Tensor,
    tf_h: int = 1,
    huber_beta: float = 2.5,
    abduct_loss_weight: float = 1.0,
    pwsb_prefix_xroot_weight: float = 0.5,
) -> torch.Tensor:
    """Complete CUDA-Graph-compatible loss for Tasks 3, 4, 5, and 7 (including PWSB deduplicated episode pairs!)."""
    if not model.use_pwsb:
        l_base, info = compute_main_and_ms_loss_s65m(model, batch, gate_soft_t, gate_warmup_t, sp_ramp_t, tf_h=tf_h, huber_beta=huber_beta)
        if float(abduct_loss_weight) > 0.0:
            l_abd = compute_cross_branch_abduct_loss_s65m(model, batch, info['cache0'], gate_soft_t, sp_ramp_t, huber_beta=huber_beta)
            return l_base + float(abduct_loss_weight) * l_abd
        return l_base

    # ---- Task 7 PWSB Path: Ordered Episode-Pair Batch `(t1, t2)` with Exact Causal Deduplication! ----
    # Batch is interleaved `[ep0_t1, ep0_t2, ep1_t1, ep1_t2, ...]` (`even` = earlier root t1, `odd` = later root t2 > t1)
    # with `pwsb_dedup_w2: (B//2, T_hist)` equal to `[1[t2-1 > t1], 1[t2 > t1]]` (strictly ZERO double-counting!).
    b_tot = int(batch['domain_id'].shape[0])
    assert b_tot % 2 == 0 and 'pwsb_dedup_w2' in batch, 'PWSB training batch requires even episode-paired roots + pwsb_dedup_w2!'
    attr_all, valid_all = extract_attr_s57(batch)
    role_all = batch['role']

    # Split even (t1) and odd (t2) roots cleanly with static shapes!
    eh1, eh2 = batch['ent_hist'][0::2], batch['ent_hist'][1::2]
    ph1, ph2 = batch['pro_hist'][0::2], batch['pro_hist'][1::2]
    ah1, ah2 = batch['act_hist_node'][0::2], batch['act_hist_node'][1::2]
    hv1, hv2 = batch['hist_valid'][0::2], batch['hist_valid'][1::2]
    at1, at2 = attr_all[0::2], attr_all[1::2]
    va1, va2 = valid_all[0::2], valid_all[1::2]
    d1, d2 = batch['domain_id'][0::2], batch['domain_id'][1::2]

    # 1. Earlier root t1 belief from prior `(mu_0, pi_0)`
    c1 = model.abduct_cached(eh1, ph1, ah1, at1, va1, d1, prev_mem=None, hist_valid=hv1, prev_pwsb=None)
    # 2. Later root t2 belief continuing causally from t1's `(Lambda^{(t1)}, eta^{(t1)})` ONLY when `pwsb_pair_valid == 1`
    #    (if an episode has only 1 root and could not be paired, cleanly reset t2 to prior so cross-episode beliefs NEVER mix!)
    lam0_2, eta0_2 = model.init_pwsb_prior(eh2.shape[0], eh2.shape[2], eh2.device, c1['pwsb'][0].dtype)
    pv_m = (batch['pwsb_pair_valid'] > 0.5).view(-1, 1, 1)
    prev_pwsb_2 = (
        torch.where(pv_m, c1['pwsb'][0], lam0_2),
        torch.where(pv_m, c1['pwsb'][1], eta0_2),
    )
    c2 = model.abduct_cached(
        eh2, ph2, ah2, at2, va2, d2, prev_mem=None, hist_valid=hv2,
        prev_pwsb=prev_pwsb_2, pwsb_step_weights=batch['pwsb_dedup_w2'],
    )

    # Re-interleave `(c1, c2)` back to `(B, ...)` in exact static order `[0, 1, 2, 3, ...]`
    def _interleave(t1, t2):
        return torch.stack([t1, t2], dim=1).reshape(b_tot, *t1.shape[1:])

    cache_all = dict(
        h_kin0=_interleave(c1['h_kin0'], c2['h_kin0']),
        h_con0=_interleave(c1['h_con0'], c2['h_con0']),
        z_kin=_interleave(c1['z_kin'], c2['z_kin']),
        z_con=_interleave(c1['z_con'], c2['z_con']),
        v_carry0=_interleave(c1['v_carry0'], c2['v_carry0']),
        dom_emb_bn=_interleave(c1['dom_emb_bn'], c2['dom_emb_bn']),
        a_hist_last=_interleave(c1['a_hist_last'], c2['a_hist_last']),
        m_kin=_interleave(c1['m_kin'], c2['m_kin']),
        m_contact=_interleave(c1['m_contact'], c2['m_contact']),
        prior_g=_interleave(c1['prior_g'], c2['prior_g']),
        mem=(_interleave(c1['mem'][0], c2['mem'][0]), None),
        pwsb=(_interleave(c1['pwsb'][0], c2['pwsb'][0]), _interleave(c1['pwsb'][1], c2['pwsb'][1])),
    )

    l_base, _ = compute_main_and_ms_loss_s65m(
        model, batch, gate_soft_t, gate_warmup_t, sp_ramp_t, tf_h=tf_h, huber_beta=huber_beta, cache_override=cache_all,
    )
    loss = l_base
    if float(abduct_loss_weight) > 0.0:
        l_abd = compute_cross_branch_abduct_loss_s65m(model, batch, cache_all, gate_soft_t, sp_ramp_t, huber_beta=huber_beta)
        loss = loss + float(abduct_loss_weight) * l_abd

    # 3. Strictly-earlier causal-prefix cross-root supervision (`z_phys^{(t1)}` drives `t2`'s rollout with live `t2` kinematics & dynamic `prior_g`!)
    #    Closes transient kinematics shortcuts structurally without locking dynamic graph state or adding L2 collapse!
    if float(pwsb_prefix_xroot_weight) > 0.0:
        z_con_from_t1 = c1['z_con']
        pg_t2_from_t1 = model._compute_prior_g(eh2[:, -1], c2['h_con0'], z_con_from_t1, role_all[1::2], c2['dom_emb_bn'], c2['m_contact'])
        c2_pref = dict(c2, z_con=z_con_from_t1, prior_g=pg_t2_from_t1)
        out_x = model.rollout_from_cache(
            eh2[:, -1], ph2[:, -1], batch['a_node_seq'][1::2, :, 0:1], at2, va2, d2, c2_pref,
            gate_soft=gate_soft_t, gate_warmup=False, return_inv=False,
        )
        p_hat_x = out_x['pose'][:, :, 0]        # (B/2, 3, N, 18)
        p_true_x = batch['ent_fut'][1::2, :, 0]
        v_x = batch['valid_step_fut'][1::2, :, 0].to(p_hat_x.dtype)
        # Only supervise pairs where t1 strictly precedes t2 AND `same_ep_pair_valid == 1`!
        v_pair_ep = batch['pwsb_pair_valid'].to(p_hat_x.dtype)[:, None] * v_x
        v_x4 = v_pair_ep[:, :, None, None]
        is_obj2 = (role_all[1::2, :, 0] > 0.5).to(p_hat_x.dtype)
        sc_d0 = model.scale_dyn_h[d2, 0][:, None, None, :]
        cm_d2 = model.ch_mask_dyn[d2][:, None, None, :]
        cw = model._loss_cw.to(p_hat_x.dtype).view(1, 1, 1, STATE_DIM_S57)
        dom_oh2 = F.one_hot(d2, num_classes=model.n_domains).to(p_hat_x.dtype)
        err_x = p_hat_x - p_true_x
        l_x_dyn = _dom_weighted_mean(_robust_sq_vec(err_x / sc_d0, beta=huber_beta), is_obj2[:, None, :, None] * cw * cm_d2 * v_x4, dom_oh2)
        l_x_pos = _dom_weighted_mean(_robust_sq_vec(err_x[..., :3] / sc_d0[..., :3], beta=huber_beta), is_obj2[:, None, :, None] * cm_d2[..., :3] * v_x4, dom_oh2)
        # Also counterfactual pairwise effect at H=1 on t2 using strictly earlier prefix z_phys^{(t1)}!
        pa, pb = model._pair_a3, model._pair_b3
        v_xp = (v_pair_ep[:, pa] * v_pair_ep[:, pb])[:, :, None, None]
        de_x = (p_hat_x[:, pa] - p_hat_x[:, pb]) - (p_true_x[:, pa] - p_true_x[:, pb])
        sc_ed0 = model.scale_eff_dyn_h[d2, 0][:, None, None, :3]
        l_x_eff = _dom_weighted_mean(_robust_sq_vec(de_x[..., :3] / sc_ed0, beta=huber_beta), is_obj2[:, None, :, None] * cm_d2[..., :3] * v_xp, dom_oh2)
        loss = loss + float(pwsb_prefix_xroot_weight) * (2.0 * l_x_dyn + 3.5 * l_x_pos + 4.0 * l_x_eff)

    return loss
