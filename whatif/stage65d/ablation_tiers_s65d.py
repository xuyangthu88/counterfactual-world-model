"""Stage 65d Phase 1: Tier A & Tier B Architecture Ablations on `WhatIf-v9.2 (w/o L_inv)`.

User-specified ablation design (strictly keeping `L_ms=True`, `L_inv=False`, NO Dense-GNN, ZERO edits to main `ab_v92_no_inv`):
  - Anchor (read-only frozen): `ab_v92_no_inv` (`results/stage65/wm_s65_ab_v92_no_inv.pt`, 2.59M active params)
  - `tierA_no_patches_no_inv`:
      Strips low-yield/fragile patches ONLY: `switch_msg=False`, `ee_link_emb=False`, `pro_to_ee_con=False`,
      `gamma_ee=1.0` (symmetric reaction), `gate_schedule=False` (constant `gate_soft=0.25, gate_warmup=0.0`).
      Keeps core disjoint sparse graph (`M_kin`, `M_contact`), dual-GRU abduction, swept CPA + dual-part multi-AABB +
      conditional SE(2) local frame, 5 substeps, 2 hops, and 4-term `no_inv` loss (`L_state + L_cf + L_ms + L_sp`).
  - `tierB1_no_eng_geom_no_inv`:
      On top of Tier A, strips complex engineered geometry ONLY (NO swept CPA/midpoint, NO dual-part multi-AABB
      surface clearance, NO SE(2) local frame/dual impulse heads/Lie tangent rotation; uses simple world-frame
      relative geometry + single world-frame impulse head). Keeps `n_substeps=5, n_hops=2`, `L_ms=True`.
  - `tierB2_1sub_1hop_no_inv`:
      On top of Tier A, strips multi-substep & multi-hop ONLY (`n_substeps=1, n_hops=1`, passing the full 5-step
      action block flattened `(5*7=35D)` into the 1-step kinematic/self update so zero action info is hidden).
      Keeps swept SE(2) geometry, `L_ms=True`.
  - `tierB_full_minimal_no_inv`:
      Full Tier B: on top of Tier A, strips BOTH complex engineered geometry AND multi-substep/multi-hop
      (`n_substeps=1, n_hops=1`, simple world-frame relative geometry). Keeps core disjoint sparse graph,
      dual-GRU abduction, `L_cf`, and `L_ms` (`L_inv=False`).

All 4 variants share 100% identical Stage 65 8-way-disjoint datasets (`data/stage65/`), `seed=6501`, `steps=5000`,
`bs_per_dom=8, grad_accum=2` (128 roots/update), identical `batch_sha256` & `tf_sha256`, identical 4-term `no_inv`
loss (`L_ms=True, L_inv=False`), identical AdamW/cosine/EMA schedule, and identical val selection rule.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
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
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.train_and_eval_s63 import (
    CW3_DOMAINS,
    _sample_balanced_batch_s63,
    _update_ema,
    compute_decomposed_metrics_s63,
)
from whatif.stage65.ablation_loss_s65 import _extra_subject_rmses, load_any_v92_model
from whatif.stage65.collect_official_s65 import RES_S65
from whatif.stage65.train_and_eval_s65 import (
    compute_mid_probes_s65,
    ensure_ref_init_sd_s65,
    load_split_all8_s65,
    predict_whatif_v92_split,
)
from whatif.stage65.whatif_v92_s65 import (
    BATCH_TRAIN_KEYS_S65,
    HORIZON_S65,
    compute_whatif_v92_loss,
)

RES_S65D = ROOT / 'results/stage65d'

TIER_VARIANTS_S65D = {
    'tierA_no_patches_no_inv': dict(
        use_switch_msg=False,
        use_ee_link_emb=False,
        use_pro_to_ee_con=False,
        gamma_ee=1.0,
        use_gate_schedule=False,
        use_eng_geom=True,
        n_substeps=5,
        n_hops=2,
        contact_dropout=0.03,
    ),
    'tierB1_no_eng_geom_no_inv': dict(
        use_switch_msg=False,
        use_ee_link_emb=False,
        use_pro_to_ee_con=False,
        gamma_ee=1.0,
        use_gate_schedule=False,
        use_eng_geom=False,
        n_substeps=5,
        n_hops=2,
        contact_dropout=0.03,
    ),
    'tierB2_1sub_1hop_no_inv': dict(
        use_switch_msg=False,
        use_ee_link_emb=False,
        use_pro_to_ee_con=False,
        gamma_ee=1.0,
        use_gate_schedule=False,
        use_eng_geom=True,
        n_substeps=1,
        n_hops=1,
        contact_dropout=0.03,
    ),
    'tierB_full_minimal_no_inv': dict(
        use_switch_msg=False,
        use_ee_link_emb=False,
        use_pro_to_ee_con=False,
        gamma_ee=1.0,
        use_gate_schedule=False,
        use_eng_geom=False,
        n_substeps=1,
        n_hops=1,
        contact_dropout=0.03,
    ),
}


class AblationWhatIfV92Tier(nn.Module):
    """Independent Tier A / Tier B ablation model mirroring `PureNeuralSCMWhatIfV92` (w/o L_inv, keeping L_ms).

    Preserves the core 3-pillar causal structure (`M_kin * M_contact == 0`, `PROPRIO <-> OBJ == 0`, zero action on OBJ,
    dual-GRU abduction, sparse directed contact gate `edge_gate` + `L_sp`, zero-shortcut theorem `max|Delta| == 0.0`).
    """

    def __init__(
        self,
        n_domains: int = 8,
        width: int = 256,
        con_dim: int = 128,
        edge_dim: int = 224,
        z_phys_dim: int = 24,
        dom_dim: int = 16,
        ee_id_dim: int = 16,
        n_hops: int = 2,
        n_substeps: int = BLOCK_STEPS_S57,
        use_graph: bool = True,
        use_recurrent_mem: bool = True,
        use_switch_msg: bool = False,
        use_ee_link_emb: bool = False,
        use_pro_to_ee_con: bool = False,
        gamma_ee: float = 1.0,
        use_gate_schedule: bool = False,
        use_eng_geom: bool = True,
        dropout: float = 0.0,
        contact_dropout: float = 0.03,
    ):
        super().__init__()
        self.n_domains = int(n_domains)
        self.width = int(width)
        self.con_dim = int(con_dim)
        self.edge_dim = int(edge_dim)
        self.z_phys_dim = int(z_phys_dim)
        self.dom_dim = int(dom_dim)
        self.use_ee_link_emb = bool(use_ee_link_emb)
        self.ee_id_dim = int(ee_id_dim) if self.use_ee_link_emb else 0
        self.n_hops = int(n_hops)
        self.n_substeps = int(n_substeps)
        assert self.n_substeps in (1, BLOCK_STEPS_S57), f'Unsupported n_substeps={self.n_substeps}'
        self.use_graph = bool(use_graph)
        self.use_recurrent_mem = bool(use_recurrent_mem)
        self.use_switch_msg = bool(use_switch_msg)
        self.use_pro_to_ee_con = bool(use_pro_to_ee_con)
        self.gamma_ee = float(gamma_ee)
        self.use_gate_schedule = bool(use_gate_schedule)
        self.use_eng_geom = bool(use_eng_geom)
        self.use_inv_act = False  # All Tier A/B ablations are strictly w/o L_inv!
        self.dropout = float(dropout)
        self.contact_dropout = float(contact_dropout)
        self.attr_dim = ROLE_DIM_S57 + 12

        # When n_substeps==1, pass all 5 native substeps flattened (5*7=35D) into the 1-step kinematic/self update
        # so 1-substep vs 5-substep isolates integration granularity without hiding 4/5 of the action block!
        self.step_act_dim = ACT_DIM_NODE_S57 if self.n_substeps == BLOCK_STEPS_S57 else (BLOCK_STEPS_S57 * ACT_DIM_NODE_S57)
        self.con_state_dim = 18 if self.use_eng_geom else (2 * STATE_DIM_S57 + 3)

        # Training-set per-domain & per-horizon scales (identical buffers to PureNeuralSCMWhatIfV92)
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

        # Static CUDA-Graph-safe loss weights & pair buffers (identical to ab_v92_no_inv!)
        self.register_buffer('_loss_hw', torch.tensor([2.0, 1.45, 1.45, 1.50, 1.75]).view(1, 1, 5, 1, 1), persistent=False)
        self.register_buffer('_loss_cw', torch.tensor([3.4] * 3 + [1.2] * 6 + [0.9] * 3 + [0.40] * 3 + [0.25] * 3).view(1, 1, 1, 1, 18), persistent=False)
        self.register_buffer('_pair_a3', torch.tensor([0, 0, 1], dtype=torch.long), persistent=False)
        self.register_buffer('_pair_b3', torch.tensor([1, 2, 2], dtype=torch.long), persistent=False)
        self.register_buffer('_pair_a4', torch.tensor([0, 0, 0, 1, 1, 2], dtype=torch.long), persistent=False)
        self.register_buffer('_pair_b4', torch.tensor([1, 2, 3, 2, 3, 3], dtype=torch.long), persistent=False)

        self.dom_emb = nn.Embedding(n_domains, dom_dim)
        if self.use_ee_link_emb:
            self.ee_link_emb = nn.Embedding(N_SLOTS_S57, self.ee_id_dim)

        # ---- Pillar 1: Closed-Loop Dual-GRU Physical Abduction ----
        kin_node_in = 2 * STATE_DIM_S57 + 3 + self.attr_dim + dom_dim + self.ee_id_dim
        self.kin_node_enc = nn.Sequential(
            nn.Linear(kin_node_in, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
        )
        self.con_node_enc = nn.Sequential(
            nn.Linear(self.con_state_dim + self.attr_dim + dom_dim, con_dim), nn.LayerNorm(con_dim), nn.SiLU(),
            nn.Linear(con_dim, con_dim), nn.LayerNorm(con_dim), nn.SiLU(),
        )

        kin_ab_in = 2 * width + 2 * STATE_DIM_S57 + ACT_DIM_NODE_S57 + 2 * PROPRIO_DIM_S57 + dom_dim + self.ee_id_dim
        self.kin_abduct_enc = nn.Sequential(
            nn.Linear(kin_ab_in, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
        )
        self.mem_kin_gru = nn.GRUCell(width, width) if use_recurrent_mem else None
        self.z_kin_head = nn.Linear(width, z_phys_dim)

        con_ab_in = 2 * con_dim + 2 * self.con_state_dim + 1 + dom_dim
        self.con_abduct_enc = nn.Sequential(
            nn.Linear(con_ab_in, con_dim), nn.LayerNorm(con_dim), nn.SiLU(),
            nn.Linear(con_dim, con_dim), nn.LayerNorm(con_dim), nn.SiLU(),
        )
        self.mem_con_gru = nn.GRUCell(con_dim, con_dim) if use_recurrent_mem else None
        self.z_con_head = nn.Linear(con_dim, z_phys_dim)

        # ---- Node Self-Dynamics (EE, PROPRIO, OBJ) ----
        ee_self_in = 2 * STATE_DIM_S57 + 6 + 3 + 3 * self.step_act_dim + self.attr_dim + width + z_phys_dim + dom_dim + self.ee_id_dim
        self.ee_self_hid = nn.Sequential(
            nn.Linear(ee_self_in, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
        )
        self.ee_self_delta = nn.Linear(width, STATE_DIM_S57)
        self.ee_vel_damp = nn.Linear(width, 6)
        nn.init.normal_(self.ee_self_delta.weight, std=1e-3)
        nn.init.zeros_(self.ee_self_delta.bias)
        nn.init.normal_(self.ee_vel_damp.weight, std=1e-3)
        nn.init.constant_(self.ee_vel_damp.bias, 1.0)

        pro_self_in = PROPRIO_DIM_S57 + 3 * self.step_act_dim + width + z_phys_dim + dom_dim
        self.proprio_self_hid = nn.Sequential(
            nn.Linear(pro_self_in, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
        )
        self.proprio_self_delta = nn.Linear(width, PROPRIO_DIM_S57)
        self.proprio_ret = nn.Linear(width, PROPRIO_DIM_S57)
        nn.init.normal_(self.proprio_self_delta.weight, std=1e-3)
        nn.init.zeros_(self.proprio_self_delta.bias)
        nn.init.normal_(self.proprio_ret.weight, std=1e-3)
        nn.init.constant_(self.proprio_ret.bias, 1.5)

        obj_self_in = self.con_state_dim + self.attr_dim + con_dim + z_phys_dim + dom_dim
        self.obj_self_hid = nn.Sequential(
            nn.Linear(obj_self_in, con_dim), nn.LayerNorm(con_dim), nn.SiLU(),
            nn.Linear(con_dim, con_dim), nn.LayerNorm(con_dim), nn.SiLU(),
        )
        if self.use_eng_geom:
            self.obj_self_delta_loc = nn.Linear(con_dim, 15)
            nn.init.normal_(self.obj_self_delta_loc.weight, std=1e-3)
            nn.init.zeros_(self.obj_self_delta_loc.bias)
        else:
            self.obj_self_delta_world = nn.Linear(con_dim, STATE_DIM_S57)
            nn.init.normal_(self.obj_self_delta_world.weight, std=1e-3)
            nn.init.zeros_(self.obj_self_delta_world.bias)
        self.obj_vel_damp = nn.Linear(con_dim, 6)
        nn.init.normal_(self.obj_vel_damp.weight, std=1e-3)
        nn.init.constant_(self.obj_vel_damp.bias, 1.2)

        # ---- Pillar 2: Hierarchical Disjoint Pure-Graph (`M_kin`, `M_contact`) ----
        if self.use_graph:
            kin_edge_in = (
                9 + 4 * STATE_DIM_S57 + 2 * self.step_act_dim + PROPRIO_DIM_S57
                + 2 * width + 2 * z_phys_dim + 2 * ROLE_DIM_S57 + 2 * self.ee_id_dim + dom_dim
            )
            self.kin_edge_enc = nn.Sequential(
                nn.Linear(kin_edge_in, width), nn.LayerNorm(width), nn.SiLU(),
                nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
            )
            self.kin_edge_gate = nn.Linear(width, 1)
            nn.init.constant_(self.kin_edge_gate.bias, 1.0)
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

            if self.use_pro_to_ee_con:
                self.pro_to_ee_con = nn.Sequential(
                    nn.Linear(2 * PROPRIO_DIM_S57 + self.ee_id_dim + 1 + dom_dim, con_dim),
                    nn.LayerNorm(con_dim), nn.SiLU(),
                    nn.Linear(con_dim, con_dim),
                )
                nn.init.normal_(self.pro_to_ee_con[-1].weight, std=1e-3)
                nn.init.zeros_(self.pro_to_ee_con[-1].bias)

            self.prior_graph_head = nn.Sequential(
                nn.Linear(2 * con_dim + 2 * z_phys_dim + 2 * ROLE_DIM_S57 + 9 + dom_dim, edge_dim),
                nn.LayerNorm(edge_dim), nn.SiLU(),
                nn.Linear(edge_dim, 1),
            )
            nn.init.constant_(self.prior_graph_head[-1].bias, -1.2)

            if self.use_eng_geom:
                e_in_dim = 21 + 15 + 51 + 24 + 17 + 9 + 12 + 9 + 2 * con_dim + 2 * z_phys_dim + 2 * ROLE_DIM_S57 + 1 + dom_dim
            else:
                # Minimal world-frame pairwise geometry (NO swept CPA/mid, NO dual multi-AABB, NO SE(2) frame):
                # rel_p(3) + dist(1) + rel_v(3) + dist_v(1) + closing(1) + v_src(3) + v_tgt(3) + d_kin(3)
                # + r6_src(6) + r6_tgt(6) + vlin_src(3) + vlin_tgt(3) + w_src(3) + w_tgt(3)
                # + rel_vc(3) + vc_src(3) + z_i(1) + z_j(1) + aux_src(3) + aux_tgt(3) + a_src_norm(1) = 57D
                e_in_dim = 57 + 2 * con_dim + 2 * z_phys_dim + 2 * ROLE_DIM_S57 + 1 + dom_dim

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
            if self.use_switch_msg:
                self.switch_msg = nn.Sequential(
                    nn.Linear(edge_dim + 2, edge_dim // 2), nn.SiLU(),
                    nn.Linear(edge_dim // 2, con_dim),
                )
                nn.init.normal_(self.switch_msg[-1].weight, std=1e-3)
                nn.init.zeros_(self.switch_msg[-1].bias)
                self.switch_msg_scale = nn.Parameter(torch.tensor(0.35))

            if self.use_eng_geom:
                imp_in_dim = con_dim + 21 + 28 + 24
                self.edge_imp_q_head = nn.Sequential(
                    nn.Linear(imp_in_dim, edge_dim), nn.SiLU(),
                    nn.Linear(edge_dim, 15),
                )
                self.edge_imp_loc_head = nn.Sequential(
                    nn.Linear(imp_in_dim, edge_dim), nn.SiLU(),
                    nn.Linear(edge_dim, 12),
                )
                nn.init.normal_(self.edge_imp_q_head[-1].weight, std=1e-3)
                nn.init.zeros_(self.edge_imp_q_head[-1].bias)
                nn.init.normal_(self.edge_imp_loc_head[-1].weight, std=1e-3)
                nn.init.zeros_(self.edge_imp_loc_head[-1].bias)
            else:
                # Single simple world-frame impulse head (NO SE(2) Q-frame, NO dual body-frame head!)
                # m_tot(con_dim) + rel_p(3) + dist(1) + rel_v(3) + v_src(3) + d_kin(3) + closing(1) = con_dim + 14
                self.edge_imp_world_head = nn.Sequential(
                    nn.Linear(con_dim + 14, edge_dim), nn.SiLU(),
                    nn.Linear(edge_dim, STATE_DIM_S57),
                )
                nn.init.normal_(self.edge_imp_world_head[-1].weight, std=1e-3)
                nn.init.zeros_(self.edge_imp_world_head[-1].bias)

            self.con_node_upd = nn.Sequential(
                nn.Linear(2 * con_dim + self.con_state_dim, con_dim), nn.SiLU(),
                nn.Linear(con_dim, con_dim),
            )
            self.h_con_norm = nn.LayerNorm(con_dim)

    def _ee_id_emb(self, is_ee: torch.Tensor) -> torch.Tensor:
        if not self.use_ee_link_emb:
            return is_ee.new_zeros((*is_ee.shape[:-1], 0))
        ee_rank = (is_ee.squeeze(-1).cumsum(dim=-1).long() - 1).clamp(0, N_SLOTS_S57 - 1)
        return self.ee_link_emb(ee_rank) * is_ee

    def _con_state_feat(self, x: torch.Tensor, v_carry: torch.Tensor, is_obj: torch.Tensor) -> torch.Tensor:
        if self.use_eng_geom:
            return _se2_invariant_node_state(x, v_carry, is_obj)
        # Non-SE(2) world-frame contact node state (still translation-invariant on OBJ XY like kin_node_enc)
        x_in = torch.cat([x[..., 0:2] * (1.0 - is_obj), x[..., 2:]], dim=-1)
        return torch.cat([x_in.clamp(-10.0, 10.0), symlog(x_in), symlog(v_carry)], dim=-1)

    def get_param_groups(self, lr: float, wd_kin: float = 1e-3, wd_con: float = 1e-3):
        con_prefixes = (
            'con_node_enc', 'con_abduct_enc', 'mem_con_gru', 'z_con_head',
            'obj_self_', 'pro_to_ee_con', 'prior_graph_head', 'edge_enc',
            'edge_gate', 'base_msg', 'switch_msg',
            'edge_imp_', 'con_node_upd', 'h_con_norm',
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

    def _encode_kin_nodes(self, x, v_carry, attr, valid, dom_emb_bn, ee_id_bn):
        is_obj = attr[..., 0:1]
        x_in = torch.cat([x[..., 0:2] * (1.0 - is_obj), x[..., 2:]], dim=-1)
        feat = torch.cat([x_in.clamp(-10.0, 10.0), symlog(x_in), symlog(v_carry), attr, dom_emb_bn, ee_id_bn], dim=-1)
        return self.kin_node_enc(feat) * valid.unsqueeze(-1)

    def _encode_con_nodes(self, x, v_carry, attr, valid, dom_emb_bn):
        is_obj = attr[..., 0:1]
        cf = self._con_state_feat(x, v_carry, is_obj)
        feat = torch.cat([cf, attr, dom_emb_bn], dim=-1)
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
        hp = torch.ones((b, 1, 1), device=x_curr.device, dtype=x_curr.dtype) if has_prev is None else has_prev.to(x_curr.dtype).view(b, 1, 1)
        is_obj = attr[..., 0:1]
        is_ee = attr[..., 1:2]
        is_pro = attr[..., 3:4]
        de_bn = self.dom_emb(dom_id)[:, None, :].expand(b, n, self.dom_dim)
        ee_id_bn = self._ee_id_emb(is_ee)
        v_carry = (x_curr[..., 0:3] - x_prev[..., 0:3]) * hp

        h_kin_p = self._encode_kin_nodes(x_prev, torch.zeros_like(v_carry), attr, valid, de_bn, ee_id_bn)
        h_kin_c = self._encode_kin_nodes(x_curr, v_carry, attr, valid, de_bn, ee_id_bn)
        dx_k = (x_curr - x_prev) * hp
        a_mean = a_blk_node.mean(dim=1) * hp
        pro_prev_n = self.norm_pro(pro_prev, dom_id).clamp(-10.0, 10.0)
        pro_curr_n = self.norm_pro(pro_curr, dom_id).clamp(-10.0, 10.0)
        dpro = (pro_curr_n - pro_prev_n) * hp.squeeze(-1)
        pro_bn = pro_curr_n[:, None, :].expand(b, n, PROPRIO_DIM_S57) * is_pro
        dpro_bn = dpro[:, None, :].expand(b, n, PROPRIO_DIM_S57) * is_pro

        x_curr_k = torch.cat([x_curr[..., 0:2] * (1.0 - is_obj), x_curr[..., 2:]], dim=-1)
        obs_kin = self.kin_abduct_enc(torch.cat([
            h_kin_p, h_kin_c, symlog(dx_k), symlog(x_curr_k), a_mean, pro_bn, dpro_bn, de_bn, ee_id_bn,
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
        cf_prev = self._con_state_feat(x_prev, torch.zeros_like(v_carry), is_obj)
        cf_curr = self._con_state_feat(x_curr, v_carry, is_obj)
        cf_diff = (cf_curr - cf_prev) * hp
        a_norm = a_mean[..., 1:].norm(dim=-1, keepdim=True)
        obs_con = self.con_abduct_enc(torch.cat([
            h_con_p, h_con_c, cf_curr, cf_diff, a_norm, de_bn,
        ], dim=-1)) * valid.unsqueeze(-1)
        if self.mem_con_gru is not None:
            if prev_mem_con is None:
                prev_mem_con = torch.zeros_like(obs_con)
            mem_con = self.mem_con_gru(obs_con.reshape(b * n, self.con_dim), prev_mem_con.reshape(b * n, self.con_dim)).reshape(b, n, self.con_dim)
            mem_con = mem_con * valid.unsqueeze(-1)
        else:
            mem_con = obs_con

        return mem_kin, mem_con, h_kin_c, h_con_c, v_carry, de_bn, ee_id_bn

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
        mem_k, mem_c, _, _, _, _, _ = self._abduct_one_transition(
            ent_hist[:, 0], ent_hist[:, 1], pro_hist[:, 0], pro_hist[:, 1], act_hist_node[:, 0],
            attr, valid, dom_id, prev_mem_kin=pm_k, prev_mem_con=pm_c, has_prev=hv01,
        )
        mem_k, mem_c, h_kin0, h_con0, v_carry0, de_bn, ee_id_bn = self._abduct_one_transition(
            ent_hist[:, 1], ent_hist[:, 2], pro_hist[:, 1], pro_hist[:, 2], act_hist_node[:, 1],
            attr, valid, dom_id, prev_mem_kin=mem_k, prev_mem_con=mem_c, has_prev=hv12,
        )
        z_kin = self.z_kin_head(mem_k) * valid.unsqueeze(-1)
        z_con = self.z_con_head(mem_c) * valid.unsqueeze(-1)
        role = attr[..., :ROLE_DIM_S57]
        m_kin, m_contact = build_kinematic_and_contact_masks_s60(role)

        if self.n_substeps == BLOCK_STEPS_S57:
            a_hist_last = act_hist_node[:, 1, -1] * hv12.view(b, 1, 1)
        else:
            # Flattened 5-substep action block `(B, N, 35)` from last observed history block
            a_hist_last = act_hist_node[:, 1].permute(0, 2, 1, 3).reshape(b, n, self.step_act_dim) * hv12.view(b, 1, 1)

        if self.use_graph:
            pos = ent_hist[:, 2, :, 0:3]
            vel = ent_hist[:, 2, :, 9:12]
            rel_p = pos[:, None, :, :] - pos[:, :, None, :]
            rel_v = vel[:, None, :, :] - vel[:, :, None, :]
            if self.use_eng_geom:
                er_x, er_y = _se2_edge_basis(rel_p, rel_v)
                rel_p_f = _world_to_se2(rel_p, er_x, er_y)
                rel_v_f = _world_to_se2(rel_v, er_x, er_y)
            else:
                rel_p_f = rel_p
                rel_v_f = rel_v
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
            g_in = torch.cat([hi, hj, zi, zj, ri, rj, rel_p_f, rel_v_f, dist, speed, closing, de], dim=-1)
            prior_g = torch.sigmoid(self.prior_graph_head(g_in).squeeze(-1)) * m_contact
        else:
            prior_g = ent_hist.new_zeros((b, n, n))

        return dict(
            h_kin0=h_kin0, h_con0=h_con0, z_kin=z_kin, z_con=z_con, v_carry0=v_carry0,
            dom_emb_bn=de_bn, ee_id_bn=ee_id_bn, a_hist_last=a_hist_last,
            m_kin=m_kin, m_contact=m_contact, prior_g=prior_g,
            mem=(mem_k, mem_c),
        )

    def _one_substep(
        self,
        x_cur, pro_n, h_k, h_c, v_carry, a_s, a_ps, a_mag_bn,
        attr, valid, de_bn, ee_id_bn, sc_ctrl_bn, sc_dyn_bn, sc_node_bn,
        is_obj, is_ee, is_pro, movable, is_actuated, has_pro_slot,
        parts_bk, pmask_bk, m_kin, m_contact, prior_g,
        ri, rj, ee_id_i, ee_id_j, is_pro_j, de_ij, zi_k, zj_k, zi_c, zj_c, z_kin, z_con,
        prev_ep, has_prev_t, gate_soft_t, gate_warmup_t,
    ):
        bk, n, _ = x_cur.shape
        dt_sub = 1.0 / float(self.n_substeps)
        dt_h_kin = 0.35
        dt_h_con = 0.22
        sclip = 16.0

        p_before = x_cur[..., 0:3]
        pro_before = pro_n
        R_before = rot6_to_mat(ortho_rot6(x_cur[..., 3:9]))
        g_loc_self = R_before[..., 2, :]
        da_s = a_s - a_ps

        # ---- Phase A1: Actuated-Link Robot `EE` Self-Dynamics ----
        x_ee_in = torch.cat([x_cur[..., 0:2] * (1.0 - is_obj), x_cur[..., 2:]], dim=-1)
        ee_in = torch.cat([
            x_ee_in.clamp(-10.0, 10.0), symlog(x_ee_in),
            v_carry.clamp(-10.0, 10.0), symlog(v_carry), g_loc_self,
            a_s, a_ps, da_s, attr, h_k, z_kin, de_bn, ee_id_bn,
        ], dim=-1)
        h_ee_s = self.ee_self_hid(ee_in)
        if self.training and self.dropout > 0.0:
            h_ee_s = F.dropout(h_ee_s, p=self.dropout, training=True)
        d_ee_s = (sclip * sc_ctrl_bn) * torch.tanh(self.ee_self_delta(h_ee_s) / sclip) * is_ee
        ret_ee_v = torch.sigmoid(self.ee_vel_damp(h_ee_s))
        h_k = (h_k + dt_h_kin * h_ee_s * is_ee) * valid.unsqueeze(-1)

        # ---- Phase A2: Passive `OBJ` Self-Dynamics (NEVER reads action/proprio!) ----
        cf_obj = self._con_state_feat(x_cur, v_carry, is_obj)
        h_obj_s = self.obj_self_hid(torch.cat([cf_obj, attr, h_c, z_con, de_bn], dim=-1))
        if self.training and self.contact_dropout > 0.0:
            h_obj_s = F.dropout(h_obj_s, p=0.5 * self.contact_dropout, training=True)
        ret_obj_v = torch.sigmoid(self.obj_vel_damp(h_obj_s))
        h_c = (h_c + dt_h_con * h_obj_s * is_obj) * valid.unsqueeze(-1)

        if self.use_eng_geom:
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
        else:
            d_obj_s = (sclip * sc_dyn_bn) * torch.tanh(self.obj_self_delta_world(h_obj_s) / sclip) * is_obj
            p_prop = p_before + dt_sub * (is_ee * d_ee_s[..., 0:3] + is_obj * d_obj_s[..., 0:3])
            r6_prop = x_cur[..., 3:9] + dt_sub * (is_ee * d_ee_s[..., 3:9] + is_obj * d_obj_s[..., 3:9])
            v_lin_ret = is_obj * (ret_obj_v[..., 0:3] * x_cur[..., 9:12]) + is_ee * (ret_ee_v[..., 0:3] * x_cur[..., 9:12]) + (1.0 - movable) * x_cur[..., 9:12]
            v_ang_ret = is_obj * (ret_obj_v[..., 3:6] * x_cur[..., 12:15]) + is_ee * (ret_ee_v[..., 3:6] * x_cur[..., 12:15]) + (1.0 - movable) * x_cur[..., 12:15]
            v_lin = v_lin_ret + dt_sub * (is_ee * d_ee_s[..., 9:12] + is_obj * d_obj_s[..., 9:12])
            v_ang = v_ang_ret + dt_sub * (is_ee * d_ee_s[..., 12:15] + is_obj * d_obj_s[..., 12:15])
            aux_prop = x_cur[..., 15:18] + dt_sub * (is_ee * d_ee_s[..., 15:18] + is_obj * d_obj_s[..., 15:18])

        x_cur = torch.cat([p_prop, r6_prop, v_lin, v_ang, aux_prop], dim=-1) * movable + x_cur * (1.0 - movable)

        # ---- Phase A3: Proprio Self-Dynamics ----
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

        # ---- Phase B: Disjoint Pure-Graph Propagation ----
        if self.use_graph:
            # Stage B1: Kinematic Subgraph `M_kin`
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
            as_k = a_s[:, None, :, :].expand(bk, n, n, self.step_act_dim)
            at_k = a_s[:, :, None, :].expand(bk, n, n, self.step_act_dim)
            pro_src_k = pro_n.clamp(-10.0, 10.0)[:, None, None, :].expand(bk, n, n, PROPRIO_DIM_S57) * is_pro_j
            hi_k = h_k[:, :, None, :].expand(bk, n, n, self.width)
            hj_k = h_k[:, None, :, :].expand(bk, n, n, self.width)

            kin_in = torch.cat([
                rel_pk, rel_vk, rel_vck, xsl_k, xtl_k, xss_k, xts_k, as_k, at_k, pro_src_k,
                hi_k, hj_k, zi_k, zj_k, ri, rj, ee_id_i, ee_id_j, de_ij,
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

            # Detach `EE` kinematics at `M_kin -> M_contact` boundary (NO `pro_to_ee_con` in Tier A/B!)
            x_for_con = is_ee * x_cur.detach() + (1.0 - is_ee) * x_cur
            p_before_con = is_ee * p_before.detach() + (1.0 - is_ee) * p_before
            v_live_ee = (x_for_con[..., 0:3] - p_before_con) / dt_sub
            d_kin_con = is_ee * (d_kin[..., 0:3].detach() / dt_sub)
            h_c_ee = self._encode_con_nodes(
                x_for_con, is_ee * v_live_ee + (1.0 - is_ee) * v_carry, attr, valid, de_bn,
            )
            if self.use_pro_to_ee_con:
                has_pro_kin_ee = (m_kin[:, :, 6:7] > 0.5).to(x_cur.dtype) * is_ee
                pro_det = pro_n.detach().clamp(-10.0, 10.0)[:, None, :].expand(bk, n, PROPRIO_DIM_S57)
                dpro_det = ((pro_n - pro_before) / dt_sub).detach().clamp(-10.0, 10.0)[:, None, :].expand(bk, n, PROPRIO_DIM_S57)
                pro_ee_ctx = self.pro_to_ee_con(torch.cat([pro_det, dpro_det, ee_id_bn, a_mag_bn, de_bn], dim=-1))
                h_c_ee = h_c_ee + has_pro_kin_ee * pro_ee_ctx
            h_c = (is_obj * h_c + (1.0 - is_obj) * h_c_ee) * valid.unsqueeze(-1)
            rel_p0 = p_before_con[:, None, :, :] - p_before_con[:, :, None, :]

            # Stage B2: Contact Subgraph `M_contact`
            ep_c_last = prev_ep
            react_scale = is_obj + self.gamma_ee * is_ee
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

                if self.use_eng_geom:
                    r6_orth = ortho_rot6(x_for_con[..., 3:9])
                    R_all = rot6_to_mat(r6_orth)
                    er_x, er_y = _se2_edge_basis(rel_p, rel_v)
                    u_p = rel_p / (dist_p + 0.05)
                    prox = self._rbf_prox(dist_sq, dist_p)

                    dr_seg = rel_p - rel_p0
                    dr_sq = (dr_seg * dr_seg).sum(dim=-1, keepdim=True)
                    tau = (-(rel_p0 * dr_seg).sum(dim=-1, keepdim=True) / (dr_sq + 1e-5)).clamp(0.0, 1.0)
                    r_cpa = rel_p0 + tau * dr_seg
                    cpa_sq = (r_cpa * r_cpa).sum(dim=-1, keepdim=True)
                    cpa_d = (cpa_sq + 1e-6).sqrt()
                    prox_cpa = self._rbf_prox(cpa_sq, cpa_d)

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

                    gap_i, u_i, prox_i, gap_j, u_j, prox_j, gap_min = _dual_part_surface_clearance(rel_p_loc_i, rel_p_loc_j, parts_bk, pmask_bk)
                    gap_ci, u_ci, prox_ci, gap_cj, u_cj, prox_cj, gap_cpa_min = _dual_part_surface_clearance(r_cpa_loc_i, r_cpa_loc_j, parts_bk, pmask_bk)
                    gap_mi, u_mi, prox_mi, gap_mj, u_mj, prox_mj, gap_mid_min = _dual_part_surface_clearance(r_mid_loc_i, r_mid_loc_j, parts_bk, pmask_bk)

                    rel_p_q = _world_to_se2(rel_p, er_x, er_y)
                    u_p_q = _world_to_se2(u_p, er_x, er_y)
                    r_cpa_q = _world_to_se2(r_cpa, er_x, er_y)
                    r_mid_q = _world_to_se2(r_mid, er_x, er_y)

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
                    w_src_q = _world_to_se2(x_for_con[:, None, :, 12:15].expand(bk, n, n, 3), er_x, er_y)
                    w_tgt_q = _world_to_se2(x_for_con[:, :, None, 12:15].expand(bk, n, n, 3), er_x, er_y)
                    vlin_src_q = symlog(_world_to_se2(x_for_con[:, None, :, 9:12].expand(bk, n, n, 3), er_x, er_y))
                    vlin_tgt_q = symlog(_world_to_se2(x_for_con[:, :, None, 9:12].expand(bk, n, n, 3), er_x, er_y))
                    rel_vlin_q = symlog(_world_to_se2(x_for_con[:, None, :, 9:12] - x_for_con[:, :, None, 9:12], er_x, er_y))
                    rel_vc = v_carry[:, None, :, :] - v_carry[:, :, None, :]
                    rel_vc_q = _world_to_se2(rel_vc, er_x, er_y)
                    vc_src_q = _world_to_se2(v_carry[:, None, :, :].expand(bk, n, n, 3), er_x, er_y)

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
                else:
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
                    e_in = torch.cat([
                        rel_p, dist_p, rel_v, dist_v, closing, v_src_w, v_tgt_w, d_kin_w,
                        r6_src_w, r6_tgt_w, vlin_src_w, vlin_tgt_w, w_src_w, w_tgt_w,
                        rel_vc_w, vc_src_w, z_i, z_j, aux_src, aux_tgt, a_src_norm,
                        hi_c, hj_c, zi_c, zj_c, ri, rj,
                        prior_g.unsqueeze(-1), de_ij,
                    ], dim=-1)

                e_feat = self.edge_enc(e_in)
                if self.training and self.contact_dropout > 0.0:
                    e_feat = F.dropout(e_feat, p=self.contact_dropout, training=True)

                raw_c = 12.0 * torch.tanh(self.edge_gate(e_feat).squeeze(-1) / 12.0)
                g_sig = torch.sigmoid(raw_c)
                g_hard = (F.relu(g_sig - 0.015) / (1.0 - 0.015)).clamp(0.0, 1.0)
                g_raw = gate_soft_t * g_sig + (1.0 - gate_soft_t) * g_hard
                ep_c_normal = g_raw * (g_raw > 1e-5).to(g_raw.dtype) * m_contact
                ep_c = gate_warmup_t * (0.5 * m_contact) + (1.0 - gate_warmup_t) * ep_c_normal
                e_prob_full = ep_c + ep_k

                ep_sub_acc = ep_sub_acc + e_prob_full
                ep_sub_max = torch.maximum(ep_sub_max, e_prob_full)
                ep_c_last = ep_c

                m_tot = self.base_msg(e_feat)
                if self.use_switch_msg:
                    d_ep = (ep_c - prev_ep) * has_prev_t.squeeze(-1)
                    sw_mag = d_ep.abs().unsqueeze(-1)
                    m_tot = m_tot + self.switch_msg_scale * sw_mag * self.switch_msg(
                        torch.cat([e_feat, ep_c.unsqueeze(-1), d_ep.unsqueeze(-1)], dim=-1)
                    )

                ep_c_u = ep_c.unsqueeze(-1)
                if self.use_eng_geom:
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
                else:
                    imp_in = torch.cat([m_tot, rel_p, dist_p, rel_v, v_src_w, d_kin_w, closing], dim=-1)
                    d_raw = self.edge_imp_world_head(imp_in)
                    d_ij = (sclip * sc_node_bn[:, :, None, :]) * torch.tanh(d_raw / sclip) * ep_c_u
                    d_sum = d_ij.sum(dim=-2) * dt_sub * react_scale
                    # Match rot6 update strictly on OBJ (EE rot unchanged by contact)
                    r6_next = x_cur[..., 3:9] + d_sum[..., 3:9] * is_obj
                    x_cur = torch.cat([
                        x_cur[..., 0:3] + d_sum[..., 0:3],
                        r6_next,
                        x_cur[..., 9:18] + d_sum[..., 9:18],
                    ], dim=-1) * movable + x_cur * (1.0 - movable)

                x_for_con = is_ee * x_cur.detach() + (1.0 - is_ee) * x_cur

                m_agg = (m_tot * ep_c_u).sum(dim=-2)
                cf_after = self._con_state_feat(x_for_con, v_carry, is_obj)
                h_c_next = self.h_con_norm(
                    h_c + dt_h_con * self.con_node_upd(torch.cat([h_c, m_agg, cf_after], dim=-1)) * is_obj
                )
                h_c = (is_obj * h_c_next + (1.0 - is_obj) * h_c) * valid.unsqueeze(-1)

            prev_ep = ep_c_last
            has_prev_t = torch.ones_like(has_prev_t)

        v_step = (x_cur[..., 0:3] - p_before) / dt_sub
        v_carry = (0.55 * v_carry + 0.45 * v_step) * movable
        return x_cur, pro_n, h_k, h_c, v_carry, prev_ep, has_prev_t, ep_sub_acc, ep_sub_max

    def _step_one_block(
        self, x_init, pro_init, a_blk_node, a_prev_init, prev_ep_init, has_prev_init,
        attr, valid, dom_id, h_kin, h_con, z_kin, z_con, v_carry,
        dom_emb_bn, ee_id_bn, m_kin, m_contact, prior_g,
        gate_soft=0.25, gate_warmup=False,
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
        a_prev_s = a_prev_init
        prev_ep = prev_ep_init
        has_prev_t = has_prev_init

        if self.use_gate_schedule:
            gate_soft_t = gate_soft if isinstance(gate_soft, torch.Tensor) else x_init.new_tensor(float(gate_soft))
            gate_warmup_t = gate_warmup if isinstance(gate_warmup, torch.Tensor) else x_init.new_tensor(1.0 if gate_warmup else 0.0)
        else:
            # Strip 3-stage gate warmup/annealing: fixed constant `gate_soft=0.25, gate_warmup=0.0` (matches eval!)
            gate_soft_t = x_init.new_tensor(0.25) if not isinstance(gate_soft, torch.Tensor) else (gate_soft * 0.0 + 0.25)
            gate_warmup_t = x_init.new_tensor(0.0) if not isinstance(gate_warmup, torch.Tensor) else (gate_warmup * 0.0)

        ep_accum = x_init.new_zeros((bk, n, n))
        ep_max = x_init.new_zeros((bk, n, n))
        ep_count = self.n_substeps * self.n_hops if self.use_graph else 1

        ri = role[:, :, None, :].expand(bk, n, n, ROLE_DIM_S57)
        rj = role[:, None, :, :].expand(bk, n, n, ROLE_DIM_S57)
        ee_id_i = ee_id_bn[:, :, None, :].expand(bk, n, n, self.ee_id_dim)
        ee_id_j = ee_id_bn[:, None, :, :].expand(bk, n, n, self.ee_id_dim)
        is_pro_j = rj[..., 3:4]
        de_ij = dom_emb_bn[:, :, None, :].expand(bk, n, n, self.dom_dim)
        zi_k = z_kin[:, :, None, :].expand(bk, n, n, self.z_phys_dim)
        zj_k = z_kin[:, None, :, :].expand(bk, n, n, self.z_phys_dim)
        zi_c = z_con[:, :, None, :].expand(bk, n, n, self.z_phys_dim)
        zj_c = z_con[:, None, :, :].expand(bk, n, n, self.z_phys_dim)

        if self.n_substeps == BLOCK_STEPS_S57:
            for sub in range(BLOCK_STEPS_S57):
                a_s = a_blk_node[:, sub]
                a_mag = a_s[..., 1:].norm(dim=-1, keepdim=True)
                (
                    x_cur, pro_n, h_k, h_c, v_carry,
                    prev_ep, has_prev_t, ep_sub_acc, ep_sub_max,
                ) = self._one_substep(
                    x_cur, pro_n, h_k, h_c, v_carry, a_s, a_prev_s, a_mag,
                    attr, valid, dom_emb_bn, ee_id_bn, sc_ctrl_bn, sc_dyn_bn, sc_node_bn,
                    is_obj, is_ee, is_pro, movable, is_actuated, has_pro_slot,
                    parts_bk, pmask_bk, m_kin, m_contact, prior_g,
                    ri, rj, ee_id_i, ee_id_j, is_pro_j, de_ij, zi_k, zj_k, zi_c, zj_c, z_kin, z_con,
                    prev_ep, has_prev_t, gate_soft_t, gate_warmup_t,
                )
                ep_accum = ep_accum + ep_sub_acc
                ep_max = torch.maximum(ep_max, ep_sub_max)
                a_prev_s = a_s
        else:
            # Coarse 1-step integration: full 5-substep action block flattened `(BK, N, 35)`
            a_s = a_blk_node.permute(0, 2, 1, 3).reshape(bk, n, self.step_act_dim)
            a_mag = a_blk_node[..., 1:].norm(dim=-1, keepdim=True).mean(dim=1)
            (
                x_cur, pro_n, h_k, h_c, v_carry,
                prev_ep, has_prev_t, ep_sub_acc, ep_sub_max,
            ) = self._one_substep(
                x_cur, pro_n, h_k, h_c, v_carry, a_s, a_prev_s, a_mag,
                attr, valid, dom_emb_bn, ee_id_bn, sc_ctrl_bn, sc_dyn_bn, sc_node_bn,
                is_obj, is_ee, is_pro, movable, is_actuated, has_pro_slot,
                parts_bk, pmask_bk, m_kin, m_contact, prior_g,
                ri, rj, ee_id_i, ee_id_j, is_pro_j, de_ij, zi_k, zj_k, zi_c, zj_c, z_kin, z_con,
                prev_ep, has_prev_t, gate_soft_t, gate_warmup_t,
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
        e_prob_blk = ep_accum / float(ep_count)
        return x_cur, pro_out, h_k, h_c, v_carry, a_prev_s, prev_ep, has_prev_t, e_prob_blk, ep_max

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
        ee_id_bn = _exp_b(cache['ee_id_bn'])
        a_prev_s = _exp_b(cache['a_hist_last'])
        m_kin = _exp_b(cache['m_kin'])
        m_contact = _exp_b(cache['m_contact'])
        prior_g = _exp_b(cache['prior_g'])
        prev_ep = prior_g.clone()
        has_prev_t = x_cur.new_zeros((1, 1, 1, 1))

        a_flat = a_node_seq.reshape(bk, h_len, BLOCK_STEPS_S57, n, ACT_DIM_NODE_S57)
        poses, pros, eps, ep_maxs = [], [], [], []
        for hi in range(h_len):
            x_cur, pro_cur, h_k, h_c, v_carry, a_prev_s, prev_ep, has_prev_t, ep_b, epm_b = self._step_one_block(
                x_cur, pro_cur, a_flat[:, hi], a_prev_s, prev_ep, has_prev_t,
                attr_bk, valid_bk, dom_bk,
                h_k, h_c, z_k, z_c, v_carry, de_bn, ee_id_bn, m_kin, m_contact, prior_g,
                gate_soft=gate_soft, gate_warmup=gate_warmup,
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
        )

    def forward_batch(self, batch, gate_soft=0.25, gate_warmup=False, return_inv=False):
        attr, valid = extract_attr_s57(batch)
        ent_h = batch['ent_hist']
        pro_h = batch['pro_hist']
        cache = self.abduct_cached(
            ent_h, pro_h, batch['act_hist_node'], attr, valid, batch['domain_id'],
            prev_mem=None, hist_valid=batch.get('hist_valid', None),
        )
        return self.rollout_from_cache(
            ent_h[:, 2], pro_h[:, 2], batch['a_node_seq'], attr, valid, batch['domain_id'], cache,
            gate_soft=gate_soft, gate_warmup=gate_warmup, return_inv=False,
        )


def build_tier_model_s65d(variant_name: str, seed: int = 6501, device='cuda:0', ref_init_sd: dict = None):
    assert variant_name in TIER_VARIANTS_S65D, f'Unknown tier variant: {variant_name}'
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    cfg = dict(TIER_VARIANTS_S65D[variant_name])
    model = AblationWhatIfV92Tier(**cfg).to(device)
    if ref_init_sd is not None:
        model.load_scales_from_ref(ref_init_sd)
        # Share identical initial weights for all shape-matching layers vs canonical `ref_init_sd_v92.pt`
        with torch.no_grad():
            sd = model.state_dict()
            for k, v in sd.items():
                if k in ref_init_sd and ref_init_sd[k].shape == v.shape:
                    v.copy_(ref_init_sd[k].to(v.device, dtype=v.dtype))
    return model


class CUDAGraphTrainerTierS65D:
    """CUDA Graph training engine for `AblationWhatIfV92Tier` (`use_inv_loss=False`, `use_ms_loss=True`)."""

    def __init__(self, model: AblationWhatIfV92Tier, sample_batch: dict, grad_accum: int = 2, huber_beta: float = 2.5, use_bf16: bool = True):
        self.model = model
        self.dev = next(model.parameters()).device
        self.grad_accum = int(grad_accum)
        self.huber_beta = float(huber_beta)
        self.use_bf16 = bool(use_bf16)
        self.tf_h_choices = (1, 2, 3)

        self.static_batch = {k: sample_batch[k].detach().clone().to(self.dev) for k in BATCH_TRAIN_KEYS_S65}
        self.gate_soft_t = torch.tensor(0.25, device=self.dev, dtype=torch.float32)
        self.gate_warmup_t = torch.tensor(0.0, device=self.dev, dtype=torch.float32)
        self.sp_ramp_t = torch.tensor(0.0, device=self.dev, dtype=torch.float32)
        self.static_losses = {}
        self.graphs = {}

        for p in self.model.parameters():
            if p.requires_grad and p.grad is None:
                p.grad = torch.zeros_like(p)
        self._capture_all()

    def _capture_all(self):
        self.model.train()
        stream = torch.cuda.Stream(device=self.dev)
        stream.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(stream):
            for h_tf in self.tf_h_choices:
                for _ in range(3):
                    self.zero_grad()
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16, cache_enabled=False):
                        loss = compute_whatif_v92_loss(
                            self.model, self.static_batch,
                            self.gate_soft_t, self.gate_warmup_t, self.sp_ramp_t,
                            tf_h=h_tf, huber_beta=self.huber_beta,
                            use_inv_loss=False, use_ms_loss=True,
                        ) / float(self.grad_accum)
                    loss.backward()
                    del loss
        torch.cuda.current_stream(self.dev).wait_stream(stream)
        torch.cuda.synchronize(self.dev)
        if hasattr(torch.autograd.graph, 'set_override_stale_capture_stream'):
            torch.autograd.graph.set_override_stale_capture_stream(True)

        graph_pool = torch.cuda.graphs.graph_pool_handle()
        for h_tf in self.tf_h_choices:
            self.zero_grad()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=graph_pool):
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16, cache_enabled=False):
                    loss_t = compute_whatif_v92_loss(
                        self.model, self.static_batch,
                        self.gate_soft_t, self.gate_warmup_t, self.sp_ramp_t,
                        tf_h=h_tf, huber_beta=self.huber_beta,
                        use_inv_loss=False, use_ms_loss=True,
                    ) / float(self.grad_accum)
                loss_t.backward()
            self.graphs[h_tf] = g
            self.static_losses[h_tf] = loss_t
        self.zero_grad()
        torch.cuda.synchronize(self.dev)

    def zero_grad(self):
        for p in self.model.parameters():
            if p.grad is not None:
                p.grad.zero_()

    def micro_step(self, batch: dict, step: int, tf_h: int) -> float:
        self.model.train()
        for k in BATCH_TRAIN_KEYS_S65:
            self.static_batch[k].copy_(batch[k])
        if self.model.use_gate_schedule:
            gw = 1.0 if int(step) <= 150 else 0.0
            gs = max(0.25, 0.70 - 0.45 * min(1.0, max(0.0, (float(step) - 150.0) / 800.0)))
        else:
            gw = 0.0
            gs = 0.25
        sr = min(1.0, max(0.0, (float(step) - 600.0) / 1000.0))
        self.gate_warmup_t.fill_(gw)
        self.gate_soft_t.fill_(gs)
        self.sp_ramp_t.fill_(sr)
        self.graphs[int(tf_h)].replay()
        return float(self.static_losses[int(tf_h)].item())


def verify_tier_models_s65d(device: str = 'cuda:0'):
    """Smoke & structural-invariant test for all 4 Tier A/B models (forward/backward/zero-shortcut == 0.0)."""
    dev = torch.device(device)
    ref_init = ensure_ref_init_sd_s65(seed=6501)
    val_data = load_split_all8_s65('val')
    b, _ = _sample_balanced_batch_s63(val_data, 2, np.random.default_rng(7), dev, keys=BATCH_TRAIN_KEYS_S65)
    gs = torch.tensor(0.25, device=dev)
    gw = torch.tensor(0.0, device=dev)
    sr = torch.tensor(1.0, device=dev)

    rep = {}
    for vname in TIER_VARIANTS_S65D:
        m = build_tier_model_s65d(vname, seed=6501, device=dev, ref_init_sd=ref_init)
        m.train()
        loss = compute_whatif_v92_loss(m, b, gs, gw, sr, tf_h=2, huber_beta=2.5, use_inv_loss=False, use_ms_loss=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0).item())
        assert math.isfinite(float(loss.item())) and math.isfinite(gn), f'Nonfinite loss/grad on {vname}'

        # Zero-shortcut structural invariant test (edge_gate zeroed -> passive 18D CF diff == 0.0!)
        m.eval()
        orig_w, orig_b = m.edge_gate.weight.data.clone(), m.edge_gate.bias.data.clone()
        m.edge_gate.weight.data.zero_()
        m.edge_gate.bias.data.fill_(-100.0)
        with torch.no_grad():
            p_z = m.forward_batch(b, gate_soft=0.0)['pose']
            is_obj = (b['role'][:, :, 0] > 0.5)[:, None, :, None]
            d_max = max(
                float(((p_z[:, 0] - p_z[:, 1]).abs() * is_obj).max().item()),
                float(((p_z[:, 0] - p_z[:, 2]).abs() * is_obj).max().item()),
            )
        m.edge_gate.weight.data.copy_(orig_w)
        m.edge_gate.bias.data.copy_(orig_b)
        assert d_max == 0.0, f'Shortcut detected on {vname}: d_max={d_max}'

        rep[vname] = dict(
            n_params=int(sum(p.numel() for p in m.parameters())),
            init_loss=float(loss.item()),
            grad_norm=gn,
            zero_shortcut_max_diff=d_max,
            cfg=dict(TIER_VARIANTS_S65D[vname]),
        )
    RES_S65D.mkdir(parents=True, exist_ok=True)
    dump_strict_json(RES_S65D / 'tier_ab_verify_s65d.json', rep)
    print('[VERIFY-TIER-AB-S65D] PASS:', json.dumps(rep, indent=2), flush=True)
    return rep


def train_tier_s65d(
    variant_name: str,
    steps: int = 5000,
    bs_per_dom: int = 8,
    grad_accum: int = 2,
    lr: float = 1.2e-3,
    wd_kin: float = 1e-3,
    wd_con: float = 1e-3,
    huber_beta: float = 2.5,
    ema_decay: float = 0.994,
    seed: int = 6501,
    eval_every: int = 400,
    device: str = 'cuda:0',
    use_cudagraph: bool = True,
):
    assert variant_name in TIER_VARIANTS_S65D, f'Unknown variant {variant_name}'
    RES_S65D.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ref_init = ensure_ref_init_sd_s65(seed=seed)
    train_data = load_split_all8_s65('train')
    val_data = load_split_all8_s65('val')

    model = build_tier_model_s65d(variant_name, seed=seed, device=dev, ref_init_sd=ref_init)
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_eval_model = build_tier_model_s65d(variant_name, seed=seed, device=dev, ref_init_sd=ref_init).eval()
    ema_eval_model.load_state_dict(ema_sd, strict=True)

    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.get_param_groups(lr=lr, wd_kin=wd_kin, wd_con=wd_con), lr=lr)
    warmup_steps = 200

    def _lr_mult(st: int) -> float:
        if st <= warmup_steps:
            return max(0.05, float(st) / float(warmup_steps))
        prog = min(1.0, float(st - warmup_steps) / float(max(1, steps - warmup_steps)))
        return 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog))

    # Identical RNG seeds as `ablation_loss_s65.py` -> exact same `batch_sha256` & `tf_sha256` as `ab_v92_no_inv`!
    rng_batch = np.random.default_rng(int(seed) + 10007)
    rng_tf = np.random.default_rng(int(seed) + 20011)
    h_batch = hashlib.sha256()
    h_tf = hashlib.sha256()

    sample_b, _ = _sample_balanced_batch_s63(train_data, bs_per_dom, np.random.default_rng(0), dev, keys=BATCH_TRAIN_KEYS_S65)
    cg_trainer = None
    cg_capture_sec = 0.0
    if use_cudagraph and dev.type == 'cuda':
        tc0 = time.monotonic()
        cg_trainer = CUDAGraphTrainerTierS65D(model, sample_b, grad_accum=grad_accum, huber_beta=huber_beta, use_bf16=True)
        cg_capture_sec = time.monotonic() - tc0

    best_score = -1e9
    best_step = 0
    best_state = None
    best_source = 'ema'
    val_curve = []
    out_p = RES_S65D / f'wm_s65d_{variant_name}.pt'

    t0 = time.monotonic()
    print(
        f'[TRAIN-TIER-S65D] {variant_name} ({n_params:,} params, cg={cg_trainer is not None} [{cg_capture_sec:.1f}s]) '
        f'steps={steps} bs={bs_per_dom}x{grad_accum} (eff=128) seed={seed} cfg={TIER_VARIANTS_S65D[variant_name]}',
        flush=True,
    )

    for st in range(1, int(steps) + 1):
        model.train()
        mult = _lr_mult(st)
        for pg in opt.param_groups:
            pg['lr'] = lr * mult

        if cg_trainer is not None:
            cg_trainer.zero_grad()
        else:
            opt.zero_grad(set_to_none=True)

        loss_acc = 0.0
        for ga in range(int(grad_accum)):
            b, idx_parts = _sample_balanced_batch_s63(train_data, bs_per_dom, rng_batch, dev, keys=BATCH_TRAIN_KEYS_S65)
            h_batch.update(json.dumps(idx_parts, separators=(',', ':')).encode('utf-8'))
            tf_h = int(rng_tf.integers(1, 4))
            h_tf.update(f'{st}:{ga}:{tf_h};'.encode('utf-8'))
            if cg_trainer is not None:
                loss_acc += cg_trainer.micro_step(b, step=st, tf_h=tf_h)
            else:
                gw = (1.0 if st <= 150 else 0.0) if model.use_gate_schedule else 0.0
                gs = max(0.25, 0.70 - 0.45 * min(1.0, max(0.0, (st - 150.0) / 800.0))) if model.use_gate_schedule else 0.25
                sr = min(1.0, max(0.0, (st - 600.0) / 1000.0))
                gw_t = torch.tensor(gw, device=dev)
                gs_t = torch.tensor(gs, device=dev)
                sr_t = torch.tensor(sr, device=dev)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda'), cache_enabled=False):
                    loss = compute_whatif_v92_loss(
                        model, b, gs_t, gw_t, sr_t, tf_h=tf_h, huber_beta=huber_beta,
                        use_inv_loss=False, use_ms_loss=True,
                    ) / float(grad_accum)
                loss.backward()
                loss_acc += float(loss.item())

        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        if math.isfinite(loss_acc) and torch.isfinite(gnorm):
            opt.step()
            eff_decay = min(float(ema_decay), float(st + 10) / float(st + 40))
            _update_ema(ema_sd, model, decay=eff_decay)
        else:
            print(f'  [SKIP-NONFINITE {variant_name} @{st}] loss={loss_acc} gnorm={float(gnorm)}', flush=True)

        if st == 1 or st % 250 == 0:
            dt = time.monotonic() - t0
            print(f'  [{variant_name}] step={st:4d}/{steps} loss={loss_acc:.4f} lr={lr*mult:.2e} ({dt/st:.3f}s/step)', flush=True)

        if st % int(eval_every) == 0 or st == int(steps):
            ema_eval_model.load_state_dict(ema_sd, strict=True)
            ema_eval_model.eval()
            pm_e, _ = predict_whatif_v92_split(ema_eval_model, val_data, dev)
            val_ema = compute_decomposed_metrics_s63(variant_name, val_data, pm_e)
            model.eval()
            pm_r, _ = predict_whatif_v92_split(model, val_data, dev)
            val_raw = compute_decomposed_metrics_s63(variant_name, val_data, pm_r)
            model.train()

            def _sel(vr):
                h1, h5 = vr['summary']['H1'], vr['summary']['H5']
                return 0.55 * float(h1['Passive_PosEff_R2']) + 0.35 * float(h5['Passive_PosEff_R2']) + 0.10 * float(h1['Passive_PosDisp_R2'])

            sc_ema, sc_raw = _sel(val_ema), _sel(val_raw)
            use_ema_win = (sc_ema >= sc_raw)
            sc_cur = sc_ema if use_ema_win else sc_raw
            vr_cur = val_ema if use_ema_win else val_raw
            h1c, h5c = vr_cur['summary']['H1'], vr_cur['summary']['H5']
            cw_pe = sum(vr_cur['per_domain'][d]['H1']['Passive_PosEff_R2'] for d in CW3_DOMAINS) / 3.0
            cw_h5 = sum(vr_cur['per_domain'][d]['H5']['Passive_PosEff_R2'] for d in CW3_DOMAINS) / 3.0
            mp5_pe = vr_cur['summary_mujoco_pusht5']['H1']['Passive_PosEff_R2']
            val_curve.append(dict(
                step=st, src=('ema' if use_ema_win else 'raw'), sel_score=sc_cur,
                h1_pe=float(h1c['Passive_PosEff_R2']), h1_pd=float(h1c['Passive_PosDisp_R2']),
                h5_pe=float(h5c['Passive_PosEff_R2']), h5_pd=float(h5c['Passive_PosDisp_R2']),
                mp5_pe=float(mp5_pe), cw_pe=float(cw_pe), cw_h5=float(cw_h5),
            ))
            print(
                f'  [VAL {variant_name} @{st:4d}] ({("EMA" if use_ema_win else "RAW")}) '
                f'H1_PE={h1c["Passive_PosEff_R2"]*100:+6.2f}% H1_PD={h1c["Passive_PosDisp_R2"]*100:+6.2f}% '
                f'H5_PE={h5c["Passive_PosEff_R2"]*100:+6.2f}% H5_PD={h5c["Passive_PosDisp_R2"]*100:+6.2f}% '
                f'MP5={mp5_pe*100:+6.2f}% CW={cw_pe*100:+5.2f}%/{cw_h5*100:+5.2f}%',
                flush=True,
            )
            if sc_cur > best_score:
                best_score = sc_cur
                best_step = st
                best_source = 'ema' if use_ema_win else 'raw'
                src_sd = ema_sd if use_ema_win else model.state_dict()
                best_state = {k: v.detach().cpu().clone() for k, v in src_sd.items()}
                torch.save(dict(
                    variant=variant_name,
                    model_cfg=dict(TIER_VARIANTS_S65D[variant_name]),
                    loss_cfg=dict(use_inv_loss=False, use_ms_loss=True),
                    state_dict=best_state,
                    n_params=n_params,
                    seed=int(seed),
                    steps=int(st),
                    best_step=int(best_step),
                    best_source=best_source,
                    best_val_score=float(best_score),
                    bs_per_dom=int(bs_per_dom),
                    grad_accum=int(grad_accum),
                    lr=float(lr),
                    wd_kin=float(wd_kin),
                    wd_con=float(wd_con),
                    val_curve=val_curve,
                ), out_p)

    wall_sec = float(time.monotonic() - t0)
    torch.save(dict(
        variant=variant_name,
        model_cfg=dict(TIER_VARIANTS_S65D[variant_name]),
        loss_cfg=dict(use_inv_loss=False, use_ms_loss=True),
        state_dict=best_state,
        n_params=n_params,
        seed=int(seed),
        steps=int(steps),
        best_step=int(best_step),
        best_source=best_source,
        best_val_score=float(best_score),
        bs_per_dom=int(bs_per_dom),
        grad_accum=int(grad_accum),
        lr=float(lr),
        wd_kin=float(wd_kin),
        wd_con=float(wd_con),
        sec_per_step=float(wall_sec / max(1, steps)),
        batch_sha256=h_batch.hexdigest(),
        tf_sha256=h_tf.hexdigest(),
        wall_sec=wall_sec,
        val_curve=val_curve,
    ), out_p)
    print(f'[SAVED-TIER-S65D] {out_p} (best_step={best_step} [{best_source}], {wall_sec/steps:.3f}s/step, wall={wall_sec:.1f}s)', flush=True)
    return out_p


@torch.no_grad()
def evaluate_tier_ablations_s65d(device: str = 'cuda:0'):
    """Evaluate Anchor (`ab_v92_no_inv`, read-only) + all 4 Tier A/B variants on Stage 65 val & test."""
    dev = torch.device(device)
    val_data = load_split_all8_s65('val')
    test_data = load_split_all8_s65('test')

    main_ck = torch.load(RES_S65 / 'wm_s65_ab_v92_no_inv.pt', map_location='cpu', weights_only=False)
    models_to_eval = ['ab_v92_no_inv'] + list(TIER_VARIANTS_S65D.keys())

    out = dict(
        protocol=dict(
            dataset='Stage 65 frozen 8-way-disjoint splits (2,048 test roots across 8 domains)',
            seed=6501,
            optimizer_updates=5000,
            effective_batch_roots=128,
            loss_regime='4-term w/o L_inv, keeping L_ms=True across ALL variants (no Dense-GNN)',
            main_model_untouched=True,
        ),
        parity_audit={},
        meta={},
        val={},
        test={},
        mid_probes_test={},
        subject_rmses_test={},
        zero_shortcut_audit={},
    )

    for mk in models_to_eval:
        if mk == 'ab_v92_no_inv':
            m, _, ck = load_any_v92_model(mk, dev)
            inv_p = sum(p.numel() for n, p in m.named_parameters() if 'inv_act_head' in n)
            n_active = int(ck['n_params'] - inv_p)
        else:
            p = RES_S65D / f'wm_s65d_{mk}.pt'
            if not p.exists():
                print(f'[SKIP] missing {p}', flush=True)
                continue
            ck = torch.load(p, map_location='cpu', weights_only=False)
            m = AblationWhatIfV92Tier(**ck['model_cfg']).to(dev)
            m.load_state_dict(ck['state_dict'], strict=True)
            m.eval()
            n_active = int(ck['n_params'])

        out['parity_audit'][mk] = dict(
            steps=int(ck['steps']),
            best_step=int(ck['best_step']),
            best_source=str(ck.get('best_source', '')),
            best_val_score=float(ck.get('best_val_score', 0.0)),
            n_params_active=n_active,
            batch_sha256_matches_no_inv=bool(ck.get('batch_sha256') == main_ck.get('batch_sha256')),
            tf_sha256_matches_no_inv=bool(ck.get('tf_sha256') == main_ck.get('tf_sha256')),
            wall_sec=float(ck.get('wall_sec', 0.0)),
            model_cfg=ck.get('model_cfg', {}),
        )
        out['meta'][mk] = dict(
            n_params_active=n_active,
            best_step=int(ck['best_step']),
            steps=int(ck['steps']),
            best_source=str(ck.get('best_source', '')),
            wall_sec=float(ck.get('wall_sec', 0.0)),
        )

        # Zero-shortcut test on all 2,048 test roots
        orig_w, orig_b = m.edge_gate.weight.data.clone(), m.edge_gate.bias.data.clone()
        m.edge_gate.weight.data.zero_()
        m.edge_gate.bias.data.fill_(-100.0)
        max_cf_diff = 0.0
        for dom in OFFICIAL_DOMAINS_S54:
            d = test_data[dom]
            for lo in range(0, len(d['domain_id']), 64):
                b = {k: v[lo:lo + 64].to(dev) for k, v in d.items() if k != 'gt_contact_fut'}
                p_z = m.forward_batch(b, gate_soft=0.0)['pose']
                is_obj = (b['role'][:, :, 0] > 0.5)[:, None, :, None]
                d01 = ((p_z[:, 0] - p_z[:, 1]).abs() * is_obj).max().item()
                d02 = ((p_z[:, 0] - p_z[:, 2]).abs() * is_obj).max().item()
                max_cf_diff = max(max_cf_diff, float(d01), float(d02))
        m.edge_gate.weight.data.copy_(orig_w)
        m.edge_gate.bias.data.copy_(orig_b)
        out['zero_shortcut_audit'][mk] = dict(max_passive_cf_diff_18d=max_cf_diff, zero_shortcut_verified=(max_cf_diff == 0.0))

        for sp_name, sp_data in (('val', val_data), ('test', test_data)):
            pm, rm = predict_whatif_v92_split(m, sp_data, dev)
            ev = compute_decomposed_metrics_s63(mk, sp_data, pm, disp_branch_slice=slice(0, 3))
            out[sp_name][mk] = ev
            if sp_name == 'test':
                probes = compute_mid_probes_s65(sp_data, rm, mid_branch_idx=0)
                out['mid_probes_test'][mk] = probes
                out['subject_rmses_test'][mk] = _extra_subject_rmses(sp_data, pm, disp_branch_slice=slice(0, 3))
                h1, h5 = ev['summary']['H1'], ev['summary']['H5']
                ph1, ph5 = probes['summary']['H1'], probes['summary']['H5']
                gp1 = h1.get('graph_proxy', {})
                gp5 = h5.get('graph_proxy', {})
                print(
                    f'[EVAL-TIER-S65D] {mk:26s} | H1 PE={h1["Passive_PosEff_R2"]*100:+6.2f}% PD={h1["Passive_PosDisp_R2"]*100:+6.2f}% '
                    f'| H5 PE={h5["Passive_PosEff_R2"]*100:+6.2f}% PD={h5["Passive_PosDisp_R2"]*100:+6.2f}% '
                    f'| Rot={h1["Passive_RotEff_R2"]*100:+5.1f}% | M-ID-d={ph1["M_ID_DELTA_PassivePos3_R2"]*100:+5.1f}%/{ph5["M_ID_DELTA_PassivePos3_R2"]*100:+5.1f}% '
                    f'| H1/H5 AP={gp1.get("gt_sim_edge_ap", float("nan")):.3f}/{gp5.get("gt_sim_edge_ap", float("nan")):.3f}',
                    flush=True,
                )

    out_p = RES_S65D / 'tier_ab_eval_s65d.json'
    dump_strict_json(out_p, out)
    print(f'[SAVED-STRICT-JSON] {out_p}', flush=True)
    return out


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['verify', 'train', 'eval'])
    ap.add_argument('--variant', default='tierA_no_patches_no_inv')
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--no-cudagraph', action='store_true')
    args = ap.parse_args()

    if args.cmd == 'verify':
        verify_tier_models_s65d(device=args.device)
    elif args.cmd == 'train':
        train_tier_s65d(args.variant, steps=args.steps, device=args.device, use_cudagraph=(not args.no_cudagraph))
    elif args.cmd == 'eval':
        evaluate_tier_ablations_s65d(device=args.device)


if __name__ == '__main__':
    main()
