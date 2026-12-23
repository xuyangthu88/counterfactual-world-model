"""Stage 65f: Independent Single-Seed (6501) B1 Ablations & No-Dom-Emb Hidden-Physics Variants.

Preserves frozen `wm_s65d_tierB1_no_eng_geom_no_inv.pt` and all Stage 65/65d/65e files strictly read-only.
Every variant uses identical Stage 65 8-way-disjoint datasets (`data/stage65/`), `seed=6501`, `steps=5000`,
`bs_per_dom=8, grad_accum=2` (`eff_bs=128`), identical `batch_sha256` & `tf_sha256`, and train-only
normalization scales copied from `ref_init_sd_v92.pt` (fresh random weight init per variant, recorded via
`init_sha256`, with structural zero-shortcut invariant `max|Delta_obj| == 0.0` verified before training).

Variants:
  1. `b1_l4_true4loss` (P0): Compresses 13 hand-weighted sub-losses + hand-tuned horizon/channel weights
     into the exact 4-term loss `L_state + 2.0 * L_cf + 0.5 * L_ms + L_sp` (uniform horizon/channel weights,
     no duplicate pos/rot/ctrl/pro subterms, no post-divergence `l_tf_eff_dyn`).
  2. `b1_single_gru` (P0): Merges dual-stream `kin`/`con` abduction GRUs into one unified single-stream
     abduction GRU + single shared `z_phys` (strictly preserving OBJ action/proprio isolation).
  3. `b1_simple_gate_noprior` (P1): Strips `prior_graph_head` (`A_prior == 0`), fixes kinematic edges
     (`e_kin == M_kin`), removes `12*tanh`, `0.015` shift, `0.25/0.75` soft-hard blend & `contact_dropout`,
     using clean shifted ReLU-sigmoid `ReLU(sigmoid(l) - 0.05) / 0.95 * M_con` with exact zeros in train & eval.
  4. `b1_numerics_min` (P2): Packed numerical-engineering ablation stripping 12D static dual-part AABB dims
     in `attr`, redundant 14D geom concat in `edge_imp_world_head`, double `clamp+symlog` concat,
     `0.55/0.45` `v_carry` EMA, 3 learnable damping heads, and `(a_s, a_ps, da_s)` action triplet.
  5. `b1_no_dom_emb` (Q5a): Pure B1 with `use_dom_emb=False` (removes domain embedding from all encoders,
     abduction, dynamics, edges, gates, and prior graph; keeps only train-set normalization buffers).
  6. `b1_no_dom_emb_phys_abd` (Q5b): B1 w/o `dom_emb` + contact-graph-aware history abduction (letting passive
     OBJ nodes observe relative contacting EE motion/impulse across `M_contact` during the 2 factual history
     transitions) + optional exact persistent-gain action re-parameterization during training.
"""
import argparse
import hashlib
import json
import math
import os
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
)
from whatif.stage60.whatif_v84_s60 import (
    _robust_sq_vec,
    build_kinematic_and_contact_masks_s60,
)
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.train_and_eval_s63 import (
    CW3_DOMAINS,
    _sample_balanced_batch_s63,
    _update_ema,
    compute_decomposed_metrics_s63,
)
from whatif.stage65.train_and_eval_s65 import (
    ensure_ref_init_sd_s65,
    load_split_all8_s65,
    predict_whatif_v92_split,
)
from whatif.stage65.whatif_v92_s65 import (
    BATCH_TRAIN_KEYS_S65,
    HORIZON_S65,
    compute_whatif_v92_loss,
)

RES_S65F = ROOT / 'results/stage65f'

# Default B1 base config (mirrors `tierB1_no_eng_geom_no_inv` identically)
B1_BASE_CFG_S65F = dict(
    use_dom_emb=True,
    single_abduct_gru=False,
    use_prior_graph=True,
    fixed_kin_graph=False,
    simple_gate=False,
    simple_gate_thresh=0.05,
    contact_dropout=0.03,
    use_static_parts=True,
    use_imp_geom_shortcut=True,
    use_dual_clamp_symlog=True,
    use_v_carry_ema=True,
    use_vel_damp_heads=True,
    use_action_triplet=True,
    use_graph_hist_abd=False,
    use_hist_res_abd=False,
    loss_mode='b1_legacy',
    train_gain_aug_prob=0.0,
    train_hist_drop_prob=0.0,
)

B1_ABLATION_SPECS_S65F = {
    'b1_l4_true4loss': dict(B1_BASE_CFG_S65F, loss_mode='true4loss'),
    'b1_single_gru': dict(B1_BASE_CFG_S65F, single_abduct_gru=True),
    'b1_simple_gate_noprior': dict(
        B1_BASE_CFG_S65F,
        use_prior_graph=False,
        fixed_kin_graph=True,
        simple_gate=True,
        simple_gate_thresh=0.05,
        contact_dropout=0.0,
    ),
    'b1_numerics_min': dict(
        B1_BASE_CFG_S65F,
        use_static_parts=False,
        use_imp_geom_shortcut=False,
        use_dual_clamp_symlog=False,
        use_v_carry_ema=False,
        use_vel_damp_heads=False,
        use_action_triplet=False,
    ),
    'b1_no_dom_emb': dict(B1_BASE_CFG_S65F, use_dom_emb=False),
    'b1_no_dom_emb_hdrop': dict(
        B1_BASE_CFG_S65F,
        use_dom_emb=False,
        train_hist_drop_prob=0.10,
    ),
    'b1_no_dom_emb_phys_abd': dict(
        B1_BASE_CFG_S65F,
        use_dom_emb=False,
        use_graph_hist_abd=True,
        train_gain_aug_prob=0.35,
        train_hist_drop_prob=0.10,
    ),
}


def _state_dict_sha256(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        v = sd[k].detach().cpu().contiguous().numpy().tobytes()
        h.update(k.encode('utf-8'))
        h.update(v)
    return h.hexdigest()


class AblationWhatIfB1S65F(nn.Module):
    """Clean, modular B1 ablation family preserving exact B1 core (S=5 substeps, L=2 hops, world-frame contact)."""

    def __init__(
        self,
        n_domains: int = 8,
        width: int = 256,
        con_dim: int = 128,
        edge_dim: int = 224,
        z_phys_dim: int = 24,
        dom_dim: int = 16,
        n_hops: int = 2,
        n_substeps: int = BLOCK_STEPS_S57,
        use_dom_emb: bool = True,
        single_abduct_gru: bool = False,
        use_prior_graph: bool = True,
        fixed_kin_graph: bool = False,
        simple_gate: bool = False,
        simple_gate_thresh: float = 0.05,
        contact_dropout: float = 0.03,
        use_static_parts: bool = True,
        use_imp_geom_shortcut: bool = True,
        use_dual_clamp_symlog: bool = True,
        use_v_carry_ema: bool = True,
        use_vel_damp_heads: bool = True,
        use_action_triplet: bool = True,
        use_graph_hist_abd: bool = False,
        use_hist_res_abd: bool = False,
        dropout: float = 0.0,
        **_extra_cfg,
    ):
        super().__init__()
        self.n_domains = int(n_domains)
        self.width = int(width)
        self.con_dim = int(con_dim)
        self.edge_dim = int(edge_dim)
        self.z_phys_dim = int(z_phys_dim)
        self.use_dom_emb = bool(use_dom_emb)
        self.dom_dim = int(dom_dim) if self.use_dom_emb else 0
        self.n_hops = int(n_hops)
        self.n_substeps = int(n_substeps)
        assert self.n_substeps == BLOCK_STEPS_S57
        self.use_graph = True
        self.use_inv_act = False
        self.use_gate_schedule = False
        self.single_abduct_gru = bool(single_abduct_gru)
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
        self.use_hist_res_abd = bool(use_hist_res_abd)
        self.dropout = float(dropout)

        self.step_act_dim = ACT_DIM_NODE_S57
        self.attr_dim = ROLE_DIM_S57 + (12 if self.use_static_parts else 0)
        self.state_feat_dim = (2 * STATE_DIM_S57) if self.use_dual_clamp_symlog else STATE_DIM_S57
        self.con_state_dim = self.state_feat_dim + 3
        self.vc_self_dim = 6 if self.use_dual_clamp_symlog else 3
        self.act_terms = 3 if self.use_action_triplet else 1

        # Training-set per-domain & per-horizon scales (identical buffers to B1 / PureNeuralSCMWhatIfV92)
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

        # Loss buffers compatible with `compute_whatif_v92_loss`
        self.register_buffer('_loss_hw', torch.tensor([2.0, 1.45, 1.45, 1.50, 1.75]).view(1, 1, 5, 1, 1), persistent=False)
        self.register_buffer('_loss_cw', torch.tensor([3.4] * 3 + [1.2] * 6 + [0.9] * 3 + [0.40] * 3 + [0.25] * 3).view(1, 1, 1, 1, 18), persistent=False)
        self.register_buffer('_pair_a3', torch.tensor([0, 0, 1], dtype=torch.long), persistent=False)
        self.register_buffer('_pair_b3', torch.tensor([1, 2, 2], dtype=torch.long), persistent=False)
        self.register_buffer('_pair_a4', torch.tensor([0, 0, 0, 1, 1, 2], dtype=torch.long), persistent=False)
        self.register_buffer('_pair_b4', torch.tensor([1, 2, 3, 2, 3, 3], dtype=torch.long), persistent=False)

        if self.use_dom_emb:
            self.dom_emb = nn.Embedding(n_domains, self.dom_dim)
        else:
            self.dom_emb = None

        # ---- Pillar 1: Physical Abduction (Dual-GRU or Unified Single-GRU) ----
        if self.single_abduct_gru:
            node_in = self.con_state_dim + self.attr_dim + self.dom_dim
            self.single_node_enc = nn.Sequential(
                nn.Linear(node_in, width), nn.LayerNorm(width), nn.SiLU(),
                nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
            )
            self.single_to_con = nn.Linear(width, con_dim)
            ab_in = 2 * width + 2 * STATE_DIM_S57 + ACT_DIM_NODE_S57 + 2 * PROPRIO_DIM_S57 + self.dom_dim
            self.single_abduct_enc = nn.Sequential(
                nn.Linear(ab_in, width), nn.LayerNorm(width), nn.SiLU(),
                nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
            )
            self.mem_gru = nn.GRUCell(width, width)
            self.z_phys_head = nn.Linear(width, z_phys_dim)
        else:
            kin_node_in = self.con_state_dim + self.attr_dim + self.dom_dim
            self.kin_node_enc = nn.Sequential(
                nn.Linear(kin_node_in, width), nn.LayerNorm(width), nn.SiLU(),
                nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
            )
            self.con_node_enc = nn.Sequential(
                nn.Linear(self.con_state_dim + self.attr_dim + self.dom_dim, con_dim), nn.LayerNorm(con_dim), nn.SiLU(),
                nn.Linear(con_dim, con_dim), nn.LayerNorm(con_dim), nn.SiLU(),
            )
            kin_ab_in = 2 * width + 2 * STATE_DIM_S57 + ACT_DIM_NODE_S57 + 2 * PROPRIO_DIM_S57 + self.dom_dim
            self.kin_abduct_enc = nn.Sequential(
                nn.Linear(kin_ab_in, width), nn.LayerNorm(width), nn.SiLU(),
                nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
            )
            self.mem_kin_gru = nn.GRUCell(width, width)
            self.z_kin_head = nn.Linear(width, z_phys_dim)

            hist_g_dim = 0
            if self.use_graph_hist_abd:
                # Claude Round-1 hardened action-free contact-graph history encoder:
                #   - Strictly drops `a_src` (preserves OBJ-never-reads-action invariant!)
                #   - Proximity-weighted gate `exp(-dist_c^2 / (2*0.6^2))` prevents far pairs dominating
                #   - Zero-initialized output projection starts silent for clean comparison vs NoDomEmb!
                # Pairwise edge feat: rel_p_prev(3), rel_p_curr(3), dist_p(1), dist_c(1), dx_src_p(3), dx_tgt_p(3),
                # rel_v_curr(3), role_i(4), role_j(4) = 25D
                hist_g_dim = 64
                self.hist_con_edge_enc = nn.Sequential(
                    nn.Linear(25, 96), nn.LayerNorm(96), nn.SiLU(),
                    nn.Linear(96, hist_g_dim), nn.LayerNorm(hist_g_dim), nn.SiLU(),
                )
                self.hist_con_edge_gate = nn.Linear(hist_g_dim, 1)
                nn.init.constant_(self.hist_con_edge_gate.bias, -0.5)
                self.hist_con_out_proj = nn.Linear(hist_g_dim, hist_g_dim)
                nn.init.zeros_(self.hist_con_out_proj.weight)
                nn.init.zeros_(self.hist_con_out_proj.bias)

            con_ab_in = 2 * con_dim + 2 * self.con_state_dim + 1 + self.dom_dim + hist_g_dim
            self.con_abduct_enc = nn.Sequential(
                nn.Linear(con_ab_in, con_dim), nn.LayerNorm(con_dim), nn.SiLU(),
                nn.Linear(con_dim, con_dim), nn.LayerNorm(con_dim), nn.SiLU(),
            )
            self.mem_con_gru = nn.GRUCell(con_dim, con_dim)
            self.z_con_head = nn.Linear(con_dim, z_phys_dim)

        # ---- Node Self-Dynamics (EE, PROPRIO, OBJ) ----
        ee_self_in = (
            self.state_feat_dim + self.vc_self_dim + 3 + self.act_terms * self.step_act_dim
            + self.attr_dim + width + z_phys_dim + self.dom_dim
        )
        self.ee_self_hid = nn.Sequential(
            nn.Linear(ee_self_in, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
        )
        self.ee_self_delta = nn.Linear(width, STATE_DIM_S57)
        nn.init.normal_(self.ee_self_delta.weight, std=1e-3)
        nn.init.zeros_(self.ee_self_delta.bias)
        if self.use_vel_damp_heads:
            self.ee_vel_damp = nn.Linear(width, 6)
            nn.init.normal_(self.ee_vel_damp.weight, std=1e-3)
            nn.init.constant_(self.ee_vel_damp.bias, 1.0)
        else:
            self.ee_vel_damp = None

        pro_self_in = PROPRIO_DIM_S57 + self.act_terms * self.step_act_dim + width + z_phys_dim + self.dom_dim
        self.proprio_self_hid = nn.Sequential(
            nn.Linear(pro_self_in, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU(),
        )
        self.proprio_self_delta = nn.Linear(width, PROPRIO_DIM_S57)
        nn.init.normal_(self.proprio_self_delta.weight, std=1e-3)
        nn.init.zeros_(self.proprio_self_delta.bias)
        if self.use_vel_damp_heads:
            self.proprio_ret = nn.Linear(width, PROPRIO_DIM_S57)
            nn.init.normal_(self.proprio_ret.weight, std=1e-3)
            nn.init.constant_(self.proprio_ret.bias, 1.5)
        else:
            self.proprio_ret = None

        obj_self_in = self.con_state_dim + self.attr_dim + con_dim + z_phys_dim + self.dom_dim
        self.obj_self_hid = nn.Sequential(
            nn.Linear(obj_self_in, con_dim), nn.LayerNorm(con_dim), nn.SiLU(),
            nn.Linear(con_dim, con_dim), nn.LayerNorm(con_dim), nn.SiLU(),
        )
        self.obj_self_delta_world = nn.Linear(con_dim, STATE_DIM_S57)
        nn.init.normal_(self.obj_self_delta_world.weight, std=1e-3)
        nn.init.zeros_(self.obj_self_delta_world.bias)
        if self.use_vel_damp_heads:
            self.obj_vel_damp = nn.Linear(con_dim, 6)
            nn.init.normal_(self.obj_vel_damp.weight, std=1e-3)
            nn.init.constant_(self.obj_vel_damp.bias, 1.2)
        else:
            self.obj_vel_damp = None

        # ---- Pillar 2: Disjoint Pure-Graph (`M_kin`, `M_contact`) ----
        kin_x_pair_dim = (4 * STATE_DIM_S57) if self.use_dual_clamp_symlog else (2 * STATE_DIM_S57)
        kin_edge_in = (
            9 + kin_x_pair_dim + 2 * self.step_act_dim + PROPRIO_DIM_S57
            + 2 * width + 2 * z_phys_dim + 2 * ROLE_DIM_S57 + self.dom_dim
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
                nn.Linear(2 * con_dim + 2 * z_phys_dim + 2 * ROLE_DIM_S57 + 9 + self.dom_dim, edge_dim),
                nn.LayerNorm(edge_dim), nn.SiLU(),
                nn.Linear(edge_dim, 1),
            )
            nn.init.constant_(self.prior_graph_head[-1].bias, -1.2)
        else:
            self.prior_graph_head = None

        prior_in_dim = 1 if self.use_prior_graph else 0
        e_in_dim = 57 + 2 * con_dim + 2 * z_phys_dim + 2 * ROLE_DIM_S57 + prior_in_dim + self.dom_dim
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
            'con_node_enc', 'con_abduct_enc', 'mem_con_gru', 'z_con_head',
            'hist_con_edge_', 'obj_self_', 'prior_graph_head', 'edge_enc',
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
        feat = torch.cat([cf, attr_u, dom_emb_bn], dim=-1)
        if self.single_abduct_gru:
            return self.single_node_enc(feat) * valid.unsqueeze(-1)
        return self.kin_node_enc(feat) * valid.unsqueeze(-1)

    def _encode_con_nodes(self, x, v_carry, attr_u, valid, dom_emb_bn):
        is_obj = attr_u[..., 0:1]
        cf = self._con_state_feat(x, v_carry, is_obj)
        feat = torch.cat([cf, attr_u, dom_emb_bn], dim=-1)
        if self.single_abduct_gru:
            return self.single_to_con(self.single_node_enc(feat)) * valid.unsqueeze(-1)
        return self.con_node_enc(feat) * valid.unsqueeze(-1)

    def _abduct_one_transition(
        self, x_prev, x_curr, pro_prev, pro_curr, a_blk_node, attr, valid, dom_id, m_contact,
        prev_mem_kin=None, prev_mem_con=None, has_prev=None,
    ):
        b, n, _ = x_curr.shape
        hp = torch.ones((b, 1, 1), device=x_curr.device, dtype=x_curr.dtype) if has_prev is None else has_prev.to(x_curr.dtype).view(b, 1, 1)
        attr_u = self._attr_feat(attr)
        role = attr[..., :ROLE_DIM_S57]
        is_obj = role[..., 0:1]
        is_ee = role[..., 1:2]
        is_pro = role[..., 3:4]
        de_bn = self._dom_feat(dom_id, b, n, x_curr.dtype)
        v_carry = (x_curr[..., 0:3] - x_prev[..., 0:3]) * hp

        dx_k = (x_curr - x_prev) * hp
        a_mean = a_blk_node.mean(dim=1) * hp
        pro_prev_n = self.norm_pro(pro_prev, dom_id).clamp(-10.0, 10.0)
        pro_curr_n = self.norm_pro(pro_curr, dom_id).clamp(-10.0, 10.0)
        dpro = (pro_curr_n - pro_prev_n) * hp.squeeze(-1)
        pro_bn = pro_curr_n[:, None, :].expand(b, n, PROPRIO_DIM_S57) * is_pro
        dpro_bn = dpro[:, None, :].expand(b, n, PROPRIO_DIM_S57) * is_pro
        x_curr_k = torch.cat([x_curr[..., 0:2] * (1.0 - is_obj), x_curr[..., 2:]], dim=-1)

        if self.single_abduct_gru:
            h_p = self._encode_kin_nodes(x_prev, torch.zeros_like(v_carry), attr_u, valid, de_bn)
            h_c = self._encode_kin_nodes(x_curr, v_carry, attr_u, valid, de_bn)
            # Strictly mask action to EE so passive OBJ NEVER reads action or proprio!
            a_masked = a_mean * is_ee
            obs_s = self.single_abduct_enc(torch.cat([
                h_p, h_c, symlog(dx_k), symlog(x_curr_k), a_masked, pro_bn, dpro_bn, de_bn,
            ], dim=-1)) * valid.unsqueeze(-1)
            if prev_mem_kin is None:
                prev_mem_kin = torch.zeros_like(obs_s)
            mem = self.mem_gru(obs_s.reshape(b * n, self.width), prev_mem_kin.reshape(b * n, self.width)).reshape(b, n, self.width)
            mem = mem * valid.unsqueeze(-1)
            h_con_c = self.single_to_con(h_c) * valid.unsqueeze(-1)
            return mem, mem, h_c, h_con_c, v_carry, de_bn

        h_kin_p = self._encode_kin_nodes(x_prev, torch.zeros_like(v_carry), attr_u, valid, de_bn)
        h_kin_c = self._encode_kin_nodes(x_curr, v_carry, attr_u, valid, de_bn)
        obs_kin = self.kin_abduct_enc(torch.cat([
            h_kin_p, h_kin_c, symlog(dx_k), symlog(x_curr_k), a_mean, pro_bn, dpro_bn, de_bn,
        ], dim=-1)) * valid.unsqueeze(-1)
        if prev_mem_kin is None:
            prev_mem_kin = torch.zeros_like(obs_kin)
        mem_kin = self.mem_kin_gru(obs_kin.reshape(b * n, self.width), prev_mem_kin.reshape(b * n, self.width)).reshape(b, n, self.width)
        mem_kin = mem_kin * valid.unsqueeze(-1)

        h_con_p = self._encode_con_nodes(x_prev, torch.zeros_like(v_carry), attr_u, valid, de_bn)
        h_con_c = self._encode_con_nodes(x_curr, v_carry, attr_u, valid, de_bn)
        cf_prev = self._con_state_feat(x_prev, torch.zeros_like(v_carry), is_obj)
        cf_curr = self._con_state_feat(x_curr, v_carry, is_obj)
        cf_diff = (cf_curr - cf_prev) * hp
        a_norm = a_mean[..., 1:].norm(dim=-1, keepdim=True)

        con_ab_parts = [h_con_p, h_con_c, cf_curr, cf_diff, a_norm, de_bn]
        if self.use_graph_hist_abd:
            # Action-free proximity-weighted contact-graph history context over `M_contact`
            pp = x_prev[..., 0:3]
            pc = x_curr[..., 0:3]
            rel_pp = pp[:, None, :, :] - pp[:, :, None, :]
            rel_pc = pc[:, None, :, :] - pc[:, :, None, :]
            dist_pp = (rel_pp * rel_pp).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
            dist_pc_sq = (rel_pc * rel_pc).sum(dim=-1, keepdim=True)
            dist_pc = (dist_pc_sq + 1e-6).sqrt()
            prox_w = torch.exp(-dist_pc_sq.squeeze(-1) / (2.0 * 0.60 * 0.60))
            dx_p = dx_k[..., 0:3]
            dx_src = symlog(dx_p[:, None, :, :].expand(b, n, n, 3))
            dx_tgt = symlog(dx_p[:, :, None, :].expand(b, n, n, 3))
            vc_rel = symlog((x_curr[..., 9:12][:, None, :, :] - x_curr[..., 9:12][:, :, None, :]) * hp[:, None])
            ri = role[:, :, None, :].expand(b, n, n, ROLE_DIM_S57)
            rj = role[:, None, :, :].expand(b, n, n, ROLE_DIM_S57)
            he_in = torch.cat([
                symlog(rel_pp), symlog(rel_pc), dist_pp, dist_pc,
                dx_src, dx_tgt, vc_rel, ri, rj,
            ], dim=-1)
            he_f = self.hist_con_edge_enc(he_in)
            he_g = torch.sigmoid(self.hist_con_edge_gate(he_f).squeeze(-1)) * prox_w * m_contact * hp.squeeze(-1).unsqueeze(-1)
            h_g_agg = self.hist_con_out_proj((he_f * he_g.unsqueeze(-1)).sum(dim=-2)) * valid.unsqueeze(-1)
            con_ab_parts.append(h_g_agg)

        obs_con = self.con_abduct_enc(torch.cat(con_ab_parts, dim=-1)) * valid.unsqueeze(-1)
        if prev_mem_con is None:
            prev_mem_con = torch.zeros_like(obs_con)
        mem_con = self.mem_con_gru(obs_con.reshape(b * n, self.con_dim), prev_mem_con.reshape(b * n, self.con_dim)).reshape(b, n, self.con_dim)
        mem_con = mem_con * valid.unsqueeze(-1)

        return mem_kin, mem_con, h_kin_c, h_con_c, v_carry, de_bn

    def abduct_cached(self, ent_hist, pro_hist, act_hist_node, attr, valid, dom_id, prev_mem=None, hist_valid=None):
        b, _, n, _ = ent_hist.shape
        if hist_valid is None:
            hv01 = torch.ones((b,), device=ent_hist.device, dtype=ent_hist.dtype)
            hv12 = torch.ones((b,), device=ent_hist.device, dtype=ent_hist.dtype)
        else:
            hv01 = (hist_valid[:, 0] * hist_valid[:, 1]).to(ent_hist.dtype)
            hv12 = (hist_valid[:, 1] * hist_valid[:, 2]).to(ent_hist.dtype)

        role = attr[..., :ROLE_DIM_S57]
        m_kin, m_contact = build_kinematic_and_contact_masks_s60(role)
        pm_k = prev_mem[0] if (isinstance(prev_mem, tuple) and prev_mem[0] is not None) else None
        pm_c = prev_mem[1] if (isinstance(prev_mem, tuple) and prev_mem[1] is not None) else None

        mem_k, mem_c, _, _, _, _ = self._abduct_one_transition(
            ent_hist[:, 0], ent_hist[:, 1], pro_hist[:, 0], pro_hist[:, 1], act_hist_node[:, 0],
            attr, valid, dom_id, m_contact, prev_mem_kin=pm_k, prev_mem_con=pm_c, has_prev=hv01,
        )
        mem_k, mem_c, h_kin0, h_con0, v_carry0, de_bn = self._abduct_one_transition(
            ent_hist[:, 1], ent_hist[:, 2], pro_hist[:, 1], pro_hist[:, 2], act_hist_node[:, 1],
            attr, valid, dom_id, m_contact, prev_mem_kin=mem_k, prev_mem_con=mem_c, has_prev=hv12,
        )

        if self.single_abduct_gru:
            z_phys = self.z_phys_head(mem_k) * valid.unsqueeze(-1)
            z_kin = z_phys
            z_con = z_phys
        else:
            z_kin = self.z_kin_head(mem_k) * valid.unsqueeze(-1)
            z_con = self.z_con_head(mem_c) * valid.unsqueeze(-1)

        a_hist_last = act_hist_node[:, 1, -1] * hv12.view(b, 1, 1)

        if self.use_prior_graph:
            pos = ent_hist[:, 2, :, 0:3]
            vel = ent_hist[:, 2, :, 9:12]
            rel_p = pos[:, None, :, :] - pos[:, :, None, :]
            rel_v = vel[:, None, :, :] - vel[:, :, None, :]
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
            g_in = torch.cat([hi, hj, zi, zj, ri, rj, rel_p, rel_v, dist, speed, closing, de], dim=-1)
            prior_g = torch.sigmoid(self.prior_graph_head(g_in).squeeze(-1)) * m_contact
        else:
            prior_g = ent_hist.new_zeros((b, n, n))

        return dict(
            h_kin0=h_kin0, h_con0=h_con0, z_kin=z_kin, z_con=z_con, v_carry0=v_carry0,
            dom_emb_bn=de_bn, a_hist_last=a_hist_last,
            m_kin=m_kin, m_contact=m_contact, prior_g=prior_g,
            mem=(mem_k, mem_c),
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
        R_before = rot6_to_mat(ortho_rot6(x_cur[..., 3:9]))
        g_loc_self = R_before[..., 2, :]
        da_s = a_s - a_ps

        # ---- Phase A1: Actuated-Link Robot `EE` Self-Dynamics ----
        x_ee_feat = self._x_state_feat(x_cur, is_obj)
        vc_feat = torch.cat([v_carry.clamp(-10.0, 10.0), symlog(v_carry)], dim=-1) if self.use_dual_clamp_symlog else symlog(v_carry)
        act_ee_feat = torch.cat([a_s, a_ps, da_s], dim=-1) if self.use_action_triplet else a_s
        ee_in = torch.cat([x_ee_feat, vc_feat, g_loc_self, act_ee_feat, attr_u, h_k, z_kin, de_bn], dim=-1)
        h_ee_s = self.ee_self_hid(ee_in)
        d_ee_s = (sclip * sc_ctrl_bn) * torch.tanh(self.ee_self_delta(h_ee_s) / sclip) * is_ee
        ret_ee_v = torch.sigmoid(self.ee_vel_damp(h_ee_s)) if self.use_vel_damp_heads else torch.ones((bk, n, 6), device=x_cur.device, dtype=x_cur.dtype)
        h_k = (h_k + dt_h_kin * h_ee_s * is_ee) * valid.unsqueeze(-1)

        # ---- Phase A2: Passive `OBJ` Self-Dynamics (NEVER reads action/proprio!) ----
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

        # ---- Phase A3: Proprio Self-Dynamics ----
        act_pro_feat = torch.cat([a_s[:, 6], a_ps[:, 6], da_s[:, 6]], dim=-1) if self.use_action_triplet else a_s[:, 6]
        pro_in = torch.cat([pro_n.clamp(-10.0, 10.0), act_pro_feat, h_k[:, 6], z_kin[:, 6], de_bn[:, 6]], dim=-1)
        hp_self = self.proprio_self_hid(pro_in)
        ret_pro = torch.sigmoid(self.proprio_ret(hp_self)) if self.use_vel_damp_heads else torch.ones_like(pro_n)
        pro_next = ret_pro * pro_n + self.proprio_self_delta(hp_self) * dt_sub
        pro_n = (pro_next * has_pro_slot + pro_n * (1.0 - has_pro_slot)).clamp(-12.0, 12.0)
        h_k = (h_k + dt_h_kin * is_pro * hp_self.unsqueeze(-2)) * valid.unsqueeze(-1)

        ep_sub_acc = x_cur.new_zeros((bk, n, n))
        ep_sub_max = x_cur.new_zeros((bk, n, n))

        # ---- Stage B1: Kinematic Subgraph `M_kin` ----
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
            xsl_k = x_lin_k[:, None, :, :].expand(bk, n, n, STATE_DIM_S57)
            xtl_k = x_lin_k[:, :, None, :].expand(bk, n, n, STATE_DIM_S57)
            x_pair_k = [xsl_k, xtl_k, xss_k, xts_k]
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
        if self.fixed_kin_graph:
            ep_k = m_kin
        else:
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

        # Detach `EE` kinematics at `M_kin -> M_contact` boundary
        x_for_con = is_ee * x_cur.detach() + (1.0 - is_ee) * x_cur
        p_before_con = is_ee * p_before.detach() + (1.0 - is_ee) * p_before
        v_live_ee = (x_for_con[..., 0:3] - p_before_con) / dt_sub
        d_kin_con = is_ee * (d_kin[..., 0:3].detach() / dt_sub)
        h_c_ee = self._encode_con_nodes(
            x_for_con, is_ee * v_live_ee + (1.0 - is_ee) * v_carry, attr_u, valid, de_bn,
        )
        h_c = (is_obj * h_c + (1.0 - is_obj) * h_c_ee) * valid.unsqueeze(-1)

        # ---- Stage B2: Contact Subgraph `M_contact` (L=2 hops) ----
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
            e_in = torch.cat(e_parts, dim=-1)

            e_feat = self.edge_enc(e_in)
            if self.training and self.contact_dropout > 0.0:
                e_feat = F.dropout(e_feat, p=self.contact_dropout, training=True)

            if self.simple_gate:
                # Pure shifted ReLU-sigmoid with exact zeros (no 12*tanh, no 0.25/0.75 blend, no 1e-5 mask!)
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
            if self.use_imp_geom_shortcut:
                imp_in = torch.cat([m_tot, rel_p, dist_p, rel_v, v_src_w, d_kin_w, closing], dim=-1)
            else:
                imp_in = m_tot
            d_raw = self.edge_imp_world_head(imp_in)
            d_ij = (sclip * sc_node_bn[:, :, None, :]) * torch.tanh(d_raw / sclip) * ep_c_u
            d_sum = d_ij.sum(dim=-2) * dt_sub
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

        v_step = (x_cur[..., 0:3] - p_before) / dt_sub
        if self.use_v_carry_ema:
            v_carry = (0.55 * v_carry + 0.45 * v_step) * movable
        else:
            v_carry = v_step * movable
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
        zi_k = z_kin[:, :, None, :].expand(bk, n, n, self.z_phys_dim)
        zj_k = z_kin[:, None, :, :].expand(bk, n, n, self.z_phys_dim)
        zi_c = z_con[:, :, None, :].expand(bk, n, n, self.z_phys_dim)
        zj_c = z_con[:, None, :, :].expand(bk, n, n, self.z_phys_dim)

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
        e_prob_blk = ep_accum / float(ep_count)
        return x_cur, pro_out, h_k, h_c, v_carry, a_prev_s, e_prob_blk, ep_max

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


def compute_b1_true4_loss_s65f(
    model: AblationWhatIfB1S65F,
    batch: dict,
    gate_soft_t: torch.Tensor,
    gate_warmup_t: torch.Tensor,
    sp_ramp_t: torch.Tensor,
    tf_h: int = 2,
    huber_beta: float = 2.5,
    lam_cf: float = 2.0,
    lam_ms: float = 0.5,
    lam_sp: float = 0.004,
):
    """Exact 4-term loss (B1-L4): NO hand-tuned horizon weights, NO hand-tuned channel weights,
    NO duplicate pos/rot/ctrl/pro subterms, NO post-divergence `l_tf_eff_dyn`.

    L = L_state + lam_cf * L_cf + lam_ms * L_ms + lam_sp * L_sp
    """
    out = model.forward_batch(batch, gate_soft=gate_soft_t, gate_warmup=gate_warmup_t, return_inv=False)
    pose_pred = out['pose']        # (B, K, H, 7, 18)
    pro_pred = out['proprio']      # (B, K, H, 24)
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
    dom_oh = F.one_hot(dom_id, num_classes=model.n_domains).to(pose_pred.dtype)

    def _dom_pool_mean(val_ent, wt_ent, val_pro, wt_pro):
        num_b = (val_ent * wt_ent).sum(dim=(1, 2, 3, 4)) + (val_pro * wt_pro).sum(dim=(1, 2, 3))
        den_b = wt_ent.sum(dim=(1, 2, 3, 4)) + wt_pro.sum(dim=(1, 2, 3))
        dom_num = (num_b[:, None] * dom_oh).sum(dim=0)
        dom_den = (den_b[:, None] * dom_oh).sum(dim=0)
        has_d = (dom_den > 1e-6).to(val_ent.dtype)
        return ((dom_num / dom_den.clamp_min(1e-6)) * has_d).sum() / has_d.sum().clamp_min(1.0)

    # Term 1: Unified factual + counterfactual state prediction loss (uniform hw=1, cw=1)
    is_obj_5d = is_obj[:, None, None, :, None]
    is_ee_5d = is_ee[:, None, None, :, None]
    sc_state = is_obj_5d * sc_dyn_h + (1.0 - is_obj_5d) * sc_ctrl_h
    w_ent_state = (is_obj_5d * cm_dyn + is_ee_5d * cm_ctrl) * v_5d
    w_pro_state = (has_pro[:, None, None, None] * v_step[..., None]).expand_as(pro_pred)
    l_state = _dom_pool_mean(
        _robust_sq_vec((pose_pred - pose_true) / sc_state, beta=huber_beta), w_ent_state,
        _robust_sq_vec((pro_pred - pro_true) / pro_sd, beta=huber_beta), w_pro_state,
    )

    # Term 2: Unified paired counterfactual effect loss (uniform hw=1, cw=1)
    pa, pb = (model._pair_a3, model._pair_b3) if k_cnt == 3 else (model._pair_a4, model._pair_b4)
    v_pair = v_step[:, pa] * v_step[:, pb]
    v_pair_5d = v_pair[:, :, :, None, None]
    d_err = (pose_pred[:, pa] - pose_pred[:, pb]) - (pose_true[:, pa] - pose_true[:, pb])
    dp_pro_err = (pro_pred[:, pa] - pro_pred[:, pb]) - (pro_true[:, pa] - pro_true[:, pb])
    sc_eff = is_obj_5d * sc_eff_dyn_h + (1.0 - is_obj_5d) * sc_eff_ctrl_h
    w_ent_cf = (is_obj_5d * cm_dyn + is_ee_5d * cm_ctrl) * v_pair_5d
    w_pro_cf = (has_pro[:, None, None, None] * v_pair[..., None]).expand_as(dp_pro_err)
    l_cf = _dom_pool_mean(
        _robust_sq_vec(d_err / sc_eff, beta=huber_beta), w_ent_cf,
        _robust_sq_vec(dp_pro_err / pro_sd, beta=huber_beta), w_pro_cf,
    )

    # Term 3: Unified multi-start 2-block state consistency loss (NO post-divergence l_tf_eff_dyn!)
    h_tf = int(tf_h)
    h_roll = 2 if (h_tf <= 3) else 1
    attr_b, valid_b = extract_attr_s57(batch)
    b_sz = dom_id.size(0)
    v_hist_ok = v_step[:, :, h_tf - 1:h_tf]
    v_tf_seq = v_hist_ok * v_step[:, :, h_tf:h_tf + h_roll]
    v_tf_5d = v_tf_seq[:, :, :, None, None]

    xh_list, ph_list, ah_list = [], [], []
    for off in (h_tf - 3, h_tf - 2, h_tf - 1):
        if off < 0:
            idx_h = 3 + off
            xh_list.append(batch['ent_hist'][:, idx_h:idx_h + 1].expand(-1, k_cnt, -1, -1))
            ph_list.append(batch['pro_hist'][:, idx_h:idx_h + 1].expand(-1, k_cnt, -1))
        else:
            xh_list.append(pose_true[:, :, off])
            ph_list.append(pro_true[:, :, off])
    for off_a in (h_tf - 2, h_tf - 1):
        if off_a < 0:
            idx_a = 2 + off_a
            ah_list.append(batch['act_hist_node'][:, idx_a:idx_a + 1].expand(-1, k_cnt, -1, -1, -1))
        else:
            ah_list.append(batch['a_node_seq'][:, :, off_a])

    xh_tf = torch.stack(xh_list, dim=2).reshape(b_sz * k_cnt, 3, N_SLOTS_S57, STATE_DIM_S57)
    ph_tf = torch.stack(ph_list, dim=2).reshape(b_sz * k_cnt, 3, PROPRIO_DIM_S57)
    ah_tf = torch.stack(ah_list, dim=2).reshape(b_sz * k_cnt, 2, BLOCK_STEPS_S57, N_SLOTS_S57, ACT_DIM_NODE_S57)
    hv_tf = torch.ones((b_sz * k_cnt, 3), device=dom_id.device, dtype=pose_pred.dtype)
    if h_tf == 1:
        hv_tf[:, 0] = batch['hist_valid'][:, 1:2].expand(-1, k_cnt).reshape(-1)

    attr_tf = attr_b[:, None].expand(-1, k_cnt, -1, -1).reshape(b_sz * k_cnt, N_SLOTS_S57, -1)
    valid_tf = valid_b[:, None].expand(-1, k_cnt, -1).reshape(b_sz * k_cnt, N_SLOTS_S57)
    dom_tf = dom_id[:, None].expand(-1, k_cnt).reshape(b_sz * k_cnt)
    a_next_tf = batch['a_node_seq'][:, :, h_tf:h_tf + h_roll].reshape(
        b_sz * k_cnt, 1, h_roll, BLOCK_STEPS_S57, N_SLOTS_S57, ACT_DIM_NODE_S57
    )
    cache_tf = model.abduct_cached(xh_tf, ph_tf, ah_tf, attr_tf, valid_tf, dom_tf, prev_mem=None, hist_valid=hv_tf)
    out_tf = model.rollout_from_cache(
        xh_tf[:, 2], ph_tf[:, 2], a_next_tf, attr_tf, valid_tf, dom_tf, cache_tf,
        gate_soft=gate_soft_t, gate_warmup=gate_warmup_t, return_inv=False,
    )
    p_hat_tf = out_tf['pose'][:, 0].unflatten(0, (b_sz, k_cnt))
    pro_hat_tf = out_tf['proprio'][:, 0].unflatten(0, (b_sz, k_cnt))
    sc_ms = is_obj_5d * sc_dyn_h[:, :, :h_roll] + (1.0 - is_obj_5d) * sc_ctrl_h[:, :, :h_roll]
    w_ent_ms = (is_obj_5d * cm_dyn + is_ee_5d * cm_ctrl) * v_tf_5d
    w_pro_ms = (has_pro[:, None, None, None] * v_tf_seq[..., None]).expand_as(pro_hat_tf)
    l_ms = _dom_pool_mean(
        _robust_sq_vec((p_hat_tf - pose_true[:, :, h_tf:h_tf + h_roll]) / sc_ms, beta=huber_beta), w_ent_ms,
        _robust_sq_vec((pro_hat_tf - pro_true[:, :, h_tf:h_tf + h_roll]) / pro_sd, beta=huber_beta), w_pro_ms,
    )

    # Term 4: Unbiased L1 sparsity on legal contact edges
    v_ep = v_step[:, :, :, None, None]
    mc_5d = m_contact[:, None, None]
    ep_num_b = (ep * mc_5d * v_ep).sum(dim=(1, 2, 3, 4))
    ep_den_b = (mc_5d * v_ep).sum(dim=(1, 2, 3, 4))
    d_ep_den = (ep_den_b[:, None] * dom_oh).sum(dim=0)
    has_ep = (d_ep_den > 1e-6).to(pose_pred.dtype)
    m_ep_d = (ep_num_b[:, None] * dom_oh).sum(dim=0) / d_ep_den.clamp_min(1.0)
    ep_pen = (m_ep_d * has_ep).sum() / has_ep.sum().clamp_min(1.0)
    if model.use_prior_graph:
        gp_num_b = (prior_g * m_contact).sum(dim=(1, 2))
        gp_den_b = m_contact.sum(dim=(1, 2))
        d_gp_den = (gp_den_b[:, None] * dom_oh).sum(dim=0)
        has_gp = (d_gp_den > 1e-6).to(pose_pred.dtype)
        m_gp_d = (gp_num_b[:, None] * dom_oh).sum(dim=0) / d_gp_den.clamp_min(1.0)
        gp_pen = (m_gp_d * has_gp).sum() / has_gp.sum().clamp_min(1.0)
        l_sp = sp_ramp_t * float(lam_sp) * (ep_pen + gp_pen)
    else:
        l_sp = sp_ramp_t * float(lam_sp) * ep_pen

    # Global scale factor 10.0 matches B1's legacy total loss/grad-clip/sparsity calibration without adding any per-channel/horizon weights!
    return 10.0 * (l_state + float(lam_cf) * l_cf + float(lam_ms) * l_ms) + l_sp


def _apply_persistent_gain_aug_s65f(batch: dict, prob: float, rng: np.random.Generator, hist_drop_prob: float = 0.0):
    """Claude Round-1 hardened exact action relabeling mixture (persistent gain + fresh noise) across ALL 8 domains.

    Fixes ALL 5 issues flagged in Claude Round 1 review:
      1. Covers BOTH delta-action domains (Fetch/OGB) AND absolute-target domains (PushT/CW) via exact affine
         relabel `a' = a0(x_start) + (a - a0(x_start)) / g` using each block's exact start state!
      2. Excludes Fetch's physically blocked gripper channel (node action dim 4, since `block_gripper=True`)
         so `g < 1` is NOT rejected by constant `-1` gripper commands!
      3. Uses strictly held-out training gain range `g ~ U[0.80, 1.25]` so Exp B's `0.65 / 1.35` are genuine
         out-of-distribution extrapolations!
      4. Mixes persistent episode gain (70% of augmented samples) with exact per-block fresh action noise
         `a' = a - eps` (30% of augmented samples) so the abduction encoder learns to distinguish persistent
         hidden dynamics from transient per-block disturbances (improving `I_hist` genuinely!).
      5. Strictly enforces `max|a'| <= 1.0` so every relabeled trajectory is 100% physically exact (zero clip error!).
    """
    if prob <= 0.0 and hist_drop_prob <= 0.0:
        return batch
    out = {k: (v.clone() if k in ('act_hist_node', 'a_node_seq', 'ent_hist', 'pro_hist', 'hist_valid') else v) for k, v in batch.items()}
    b_sz = int(out['domain_id'].shape[0])
    dom_ids = out['domain_id'].detach().cpu().numpy()
    fetch_doms = {DOMAIN_TO_ID['fetch_push'], DOMAIN_TO_ID['fetch_slide']}
    ogb_doms = {DOMAIN_TO_ID['ogbench_single'], DOMAIN_TO_ID['ogbench_double']}
    pusht_id = DOMAIN_TO_ID['pusht']
    cw_doms = {DOMAIN_TO_ID['cw_pushing'], DOMAIN_TO_ID['cw_picking'], DOMAIN_TO_ID['cw_stacking2']}

    if prob > 0.0:
        for i in range(b_sz):
            if float(rng.random()) >= prob:
                continue
            did = int(dom_ids[i])
            is_fresh = (float(rng.random()) < 0.30)
            # Active coordinate slice inside `act_node[..., 1:7]` (channel 0 is active indicator, never scaled!)
            if did in fetch_doms:
                # Exclude physically blocked gripper channel (index 4 in node action = raw dim 3)!
                c_sl = slice(1, 4)
                ee_slots = [0]
            elif did in ogb_doms:
                c_sl = slice(1, 6)
                ee_slots = [0]
            elif did == pusht_id:
                c_sl = slice(1, 3)
                ee_slots = [1]
            elif did in cw_doms:
                c_sl = slice(1, 4)
                ee_slots = [2, 3, 4] if did == DOMAIN_TO_ID['cw_stacking2'] else [1, 2, 3]
            else:
                continue

            if not is_fresh:
                # Persistent gain `g ~ U[0.80, 1.25]` (strictly interior to Exp B's 0.65 / 1.35 test values!)
                g = float(rng.uniform(0.80, 1.25))
                inv_g = 1.0 / g
                if did in fetch_doms or did in ogb_doms:
                    ah = out['act_hist_node'][i, :, :, ee_slots, c_sl]
                    af = out['a_node_seq'][i, :, :, :, ee_slots, c_sl]
                    if max(float(ah.abs().max().item()), float(af.abs().max().item())) * inv_g <= 1.0:
                        out['act_hist_node'][i, :, :, ee_slots, c_sl] = ah * inv_g
                        out['a_node_seq'][i, :, :, :, ee_slots, c_sl] = af * inv_g
                else:
                    # Exact affine relabel around each block's own start-state hold anchor a0(x_start)!
                    def _a0_from_x(x_frame):
                        if did == pusht_id:
                            return ((100.0 / 256.0) * x_frame[1:2, 0:2]).clamp(-1.0, 1.0)  # (1, 2)
                        pm = x_frame[ee_slots, 0:3] * 0.065  # (3, 3)
                        return torch.stack([
                            (pm[:, 0] / 0.5).clamp(-1.0, 1.0),
                            (pm[:, 1] / 0.5).clamp(-1.0, 1.0),
                            ((pm[:, 2] - 0.25) / 0.25).clamp(-1.0, 1.0),
                        ], dim=-1)  # (3, 3)

                    ok = True
                    new_ah = out['act_hist_node'][i, :, :, ee_slots, c_sl].clone()
                    for hb in range(2):
                        a0_b = _a0_from_x(out['ent_hist'][i, hb])[:, None, :]  # (n_ee, 1, d) -> transpose
                        a0_b = a0_b.transpose(0, 1)  # (1, n_ee, d)
                        cand = a0_b + (new_ah[hb] - a0_b) * inv_g
                        if float(cand.abs().max().item()) > 1.0:
                            ok = False
                            break
                        new_ah[hb] = cand
                    new_af = out['a_node_seq'][i, :, :, :, ee_slots, c_sl].clone()
                    if ok:
                        k_c, h_c = new_af.shape[0], new_af.shape[1]
                        for ki in range(k_c):
                            for hi in range(h_c):
                                xf = out['ent_hist'][i, 2] if hi == 0 else batch['ent_fut'][i, ki, hi - 1]
                                a0_b = _a0_from_x(xf).unsqueeze(0)  # (1, n_ee, d)
                                cand = a0_b + (new_af[ki, hi] - a0_b) * inv_g
                                if float(cand.abs().max().item()) > 1.0:
                                    ok = False
                                    break
                                new_af[ki, hi] = cand
                            if not ok:
                                break
                    if ok:
                        out['act_hist_node'][i, :, :, ee_slots, c_sl] = new_ah
                        out['a_node_seq'][i, :, :, :, ee_slots, c_sl] = new_af
            else:
                # Exact fresh per-block additive noise relabel `a' = a - eps` (unclipped!)
                ah = out['act_hist_node'][i, :, :, ee_slots, c_sl]
                af = out['a_node_seq'][i, :, :, :, ee_slots, c_sl]
                d_c = ah.shape[-1]
                eps_h = torch.as_tensor(rng.uniform(-0.15, 0.15, size=(2, 1, len(ee_slots), d_c)), device=ah.device, dtype=ah.dtype)
                eps_f = torch.as_tensor(rng.uniform(-0.15, 0.15, size=(af.shape[0], af.shape[1], 1, len(ee_slots), d_c)), device=af.device, dtype=af.dtype)
                cand_h = ah - eps_h
                cand_f = af - eps_f
                if float(cand_h.abs().max().item()) <= 1.0 and float(cand_f.abs().max().item()) <= 1.0:
                    out['act_hist_node'][i, :, :, ee_slots, c_sl] = cand_h
                    out['a_node_seq'][i, :, :, :, ee_slots, c_sl] = cand_f

    if hist_drop_prob > 0.0:
        for i in range(b_sz):
            if float(rng.random()) < hist_drop_prob:
                out['ent_hist'][i, 0] = out['ent_hist'][i, 2]
                out['ent_hist'][i, 1] = out['ent_hist'][i, 2]
                out['pro_hist'][i, 0] = out['pro_hist'][i, 2]
                out['pro_hist'][i, 1] = out['pro_hist'][i, 2]
                out['act_hist_node'][i].zero_()
                out['hist_valid'][i, 0] = 0.0
                out['hist_valid'][i, 1] = 0.0
                out['hist_valid'][i, 2] = 1.0
    return out


class CUDAGraphTrainerB1S65F:
    """CUDA Graph trainer for Stage 65f B1 ablations supporting both legacy and true 4-term losses."""

    def __init__(self, model: AblationWhatIfB1S65F, sample_batch: dict, loss_mode: str = 'b1_legacy', grad_accum: int = 2, huber_beta: float = 2.5, use_bf16: bool = True):
        self.model = model
        self.loss_mode = str(loss_mode)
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

    def _compute_loss(self, h_tf: int):
        if self.loss_mode == 'true4loss':
            return compute_b1_true4_loss_s65f(
                self.model, self.static_batch,
                self.gate_soft_t, self.gate_warmup_t, self.sp_ramp_t,
                tf_h=h_tf, huber_beta=self.huber_beta,
            ) / float(self.grad_accum)
        return compute_whatif_v92_loss(
            self.model, self.static_batch,
            self.gate_soft_t, self.gate_warmup_t, self.sp_ramp_t,
            tf_h=h_tf, huber_beta=self.huber_beta,
            use_inv_loss=False, use_ms_loss=True,
        ) / float(self.grad_accum)

    def _capture_all(self):
        self.model.train()
        stream = torch.cuda.Stream(device=self.dev)
        stream.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(stream):
            for h_tf in self.tf_h_choices:
                for _ in range(3):
                    self.zero_grad()
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_bf16, cache_enabled=False):
                        loss = self._compute_loss(h_tf)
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
                    loss_t = self._compute_loss(h_tf)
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
        self.gate_warmup_t.fill_(0.0)
        self.gate_soft_t.fill_(0.25)
        sr = min(1.0, max(0.0, (float(step) - 600.0) / 1000.0))
        self.sp_ramp_t.fill_(sr)
        self.graphs[int(tf_h)].replay()
        return float(self.static_losses[int(tf_h)].item())


def build_b1_ablation_s65f(variant_name: str, seed: int = 6501, device='cuda:0', ref_scales: dict = None):
    assert variant_name in B1_ABLATION_SPECS_S65F, f'Unknown variant: {variant_name}'
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    cfg = dict(B1_ABLATION_SPECS_S65F[variant_name])
    model = AblationWhatIfB1S65F(**cfg).to(device)
    if ref_scales is not None:
        model.load_scales_from_ref(ref_scales)
    return model, cfg


def verify_all_b1_ablations_s65f(device: str = 'cuda:0'):
    """Structural invariant + forward/backward/zero-shortcut audit across ALL Stage 65f B1 ablations."""
    dev = torch.device(device)
    ref_scales = ensure_ref_init_sd_s65(seed=6501)
    val_data = load_split_all8_s65('val')
    b, _ = _sample_balanced_batch_s63(val_data, 2, np.random.default_rng(7), dev, keys=BATCH_TRAIN_KEYS_S65)
    gs = torch.tensor(0.25, device=dev)
    gw = torch.tensor(0.0, device=dev)
    sr = torch.tensor(1.0, device=dev)

    rep = {}
    for vname in B1_ABLATION_SPECS_S65F:
        m, cfg = build_b1_ablation_s65f(vname, seed=6501, device=dev, ref_scales=ref_scales)
        m.train()
        if cfg['loss_mode'] == 'true4loss':
            loss = compute_b1_true4_loss_s65f(m, b, gs, gw, sr, tf_h=2, huber_beta=2.5)
        else:
            loss = compute_whatif_v92_loss(m, b, gs, gw, sr, tf_h=2, huber_beta=2.5, use_inv_loss=False, use_ms_loss=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0).item())
        assert math.isfinite(float(loss.item())) and math.isfinite(gn), f'Nonfinite loss/grad on {vname}'

        # Zero-shortcut invariant check: zero contact gate -> passive 18D CF diff == 0.0!
        m.eval()
        orig_w, orig_b = m.edge_gate.weight.data.clone(), m.edge_gate.bias.data.clone()
        m.edge_gate.weight.data.zero_()
        m.edge_gate.bias.data.fill_(-100.0)
        with torch.no_grad():
            out_z = m.forward_batch(b, gate_soft=0.0)
            p_z = out_z['pose']
            is_obj = (b['role'][:, :, 0] > 0.5)[:, None, :, None]
            d_max = max(
                float(((p_z[:, 0] - p_z[:, 1]).abs() * is_obj).max().item()),
                float(((p_z[:, 0] - p_z[:, 2]).abs() * is_obj).max().item()),
            )
            # Also check exact zero gate fraction on `b1_simple_gate_noprior`!
            ep_c_z = (out_z['e_prob'] * out_z['m_contact'][:, None, None]).max().item()
        m.edge_gate.weight.data.copy_(orig_w)
        m.edge_gate.bias.data.copy_(orig_b)
        assert d_max == 0.0, f'Shortcut detected on {vname}: d_max={d_max}'
        assert ep_c_z == 0.0, f'Nonzero gate under -100 bias on {vname}: ep_c_z={ep_c_z}'

        # Verify `b1_no_dom_emb` has ZERO dom_emb parameters
        if not cfg['use_dom_emb']:
            assert m.dom_emb is None and not any('dom_emb' in k for k in m.state_dict().keys())

        rep[vname] = dict(
            n_params=int(sum(p.numel() for p in m.parameters())),
            init_loss=float(loss.item()),
            grad_norm=gn,
            zero_shortcut_max_diff=d_max,
            cfg=cfg,
        )
    RES_S65F.mkdir(parents=True, exist_ok=True)
    dump_strict_json(RES_S65F / 'b1_ablations_verify_s65f.json', rep)
    print('[VERIFY-B1-S65F] PASS:', json.dumps(rep, indent=2), flush=True)
    return rep


def ckpt_path_b1_s65f(variant_name: str, seed: int = 6501):
    return RES_S65F / 'checkpoints' / f'wm_s65f_{variant_name}_s{int(seed)}.pt'


def train_b1_ablation_s65f(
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
    assert variant_name in B1_ABLATION_SPECS_S65F, f'Unknown variant {variant_name}'
    out_p = ckpt_path_b1_s65f(variant_name, seed=seed)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.exists():
        ck_ex = torch.load(out_p, map_location='cpu', weights_only=False)
        if int(ck_ex.get('actual_optimizer_updates', -1)) == int(steps):
            print(f'[SKIP-EXISTS] {out_p} (steps={steps})', flush=True)
            return out_p

    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ref_scales = ensure_ref_init_sd_s65(seed=6501)
    train_data = load_split_all8_s65('train')
    val_data = load_split_all8_s65('val')

    model, cfg = build_b1_ablation_s65f(variant_name, seed=seed, device=dev, ref_scales=ref_scales)
    init_sha = _state_dict_sha256(model.state_dict())
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema_eval_model, _ = build_b1_ablation_s65f(variant_name, seed=seed, device=dev, ref_scales=ref_scales)
    ema_eval_model.eval()
    ema_eval_model.load_state_dict(ema_sd, strict=True)

    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.get_param_groups(lr=lr, wd_kin=wd_kin, wd_con=wd_con), lr=lr)
    warmup_steps = 200

    def _lr_mult(st: int) -> float:
        if st <= warmup_steps:
            return max(0.05, float(st) / float(warmup_steps))
        prog = min(1.0, float(st - warmup_steps) / float(max(1, steps - warmup_steps)))
        return 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog))

    rng_batch = np.random.default_rng(int(seed) + 10007)
    rng_tf = np.random.default_rng(int(seed) + 20011)
    rng_aug = np.random.default_rng(int(seed) + 30013)
    h_batch = hashlib.sha256()
    h_tf = hashlib.sha256()

    sample_b, _ = _sample_balanced_batch_s63(train_data, bs_per_dom, np.random.default_rng(0), dev, keys=BATCH_TRAIN_KEYS_S65)
    cg_trainer = None
    cg_capture_sec = 0.0
    if use_cudagraph and dev.type == 'cuda':
        tc0 = time.monotonic()
        cg_trainer = CUDAGraphTrainerB1S65F(
            model, sample_b, loss_mode=cfg['loss_mode'], grad_accum=grad_accum, huber_beta=huber_beta, use_bf16=True,
        )
        cg_capture_sec = time.monotonic() - tc0

    best_score, best_step, best_state, best_source = -1e9, 0, None, 'ema'
    val_curve = []
    n_updates = 0
    t0 = time.monotonic()
    print(
        f'[TRAIN-B1-S65F] {variant_name} ({n_params:,} params, cg={cg_trainer is not None} [{cg_capture_sec:.1f}s]) '
        f'steps={steps} eff_bs={bs_per_dom * grad_accum * 8} seed={seed} init_sha={init_sha[:12]}',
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
            if cfg['train_gain_aug_prob'] > 0.0 or cfg['train_hist_drop_prob'] > 0.0:
                b = _apply_persistent_gain_aug_s65f(b, cfg['train_gain_aug_prob'], rng_aug, cfg['train_hist_drop_prob'])
            if cg_trainer is not None:
                loss_acc += cg_trainer.micro_step(b, step=st, tf_h=tf_h)
            else:
                sr = min(1.0, max(0.0, (st - 600.0) / 1000.0))
                gs_t = torch.tensor(0.25, device=dev)
                gw_t = torch.tensor(0.0, device=dev)
                sr_t = torch.tensor(sr, device=dev)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda'), cache_enabled=False):
                    if cfg['loss_mode'] == 'true4loss':
                        loss = compute_b1_true4_loss_s65f(model, b, gs_t, gw_t, sr_t, tf_h=tf_h, huber_beta=huber_beta) / float(grad_accum)
                    else:
                        loss = compute_whatif_v92_loss(model, b, gs_t, gw_t, sr_t, tf_h=tf_h, huber_beta=huber_beta, use_inv_loss=False, use_ms_loss=True) / float(grad_accum)
                loss.backward()
                loss_acc += float(loss.item())

        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        if (not math.isfinite(loss_acc)) or (not torch.isfinite(gnorm)):
            raise FloatingPointError(f'Non-finite loss/grad on {variant_name} @{st}: loss={loss_acc}, gnorm={float(gnorm)}')
        opt.step()
        n_updates += 1
        eff_decay = min(float(ema_decay), float(st + 10) / float(st + 40))
        _update_ema(ema_sd, model, decay=eff_decay)

        if st == 1 or st % 250 == 0:
            dt = time.monotonic() - t0
            print(f'  [{variant_name}] step={st:4d}/{steps} loss={loss_acc:.4f} gnorm={float(gnorm):.3f} lr={lr*mult:.2e} ({dt/st:.3f}s/step)', flush=True)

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
                best_score, best_step = sc_cur, st
                best_source = 'ema' if use_ema_win else 'raw'
                src_sd = ema_sd if use_ema_win else model.state_dict()
                best_state = {k: v.detach().cpu().clone() for k, v in src_sd.items()}

    assert n_updates == int(steps), f'Update count mismatch: {n_updates} != {steps}'
    wall_sec = float(time.monotonic() - t0)
    tmp_p = out_p.with_suffix('.pt.tmp')
    torch.save(dict(
        variant=variant_name,
        model_cfg=cfg,
        state_dict=best_state,
        final_step_state_dict={k: v.detach().cpu().clone() for k, v in ema_sd.items()},
        init_sha256=init_sha,
        n_params=n_params,
        seed=int(seed),
        steps=int(steps),
        actual_optimizer_updates=int(n_updates),
        eff_bs=int(bs_per_dom * grad_accum * 8),
        best_step=int(best_step),
        best_source=best_source,
        best_val_score=float(best_score),
        batch_sha256=h_batch.hexdigest(),
        tf_sha256=h_tf.hexdigest(),
        wall_sec=wall_sec,
        val_curve=val_curve,
    ), tmp_p)
    os.replace(tmp_p, out_p)
    print(f'[SAVED-B1-S65F] {out_p} (best@{best_step}, {wall_sec:.1f}s)', flush=True)
    return out_p


def load_b1_ablation_s65f(variant_name: str, device, seed: int = 6501):
    p = ckpt_path_b1_s65f(variant_name, seed=seed)
    ck = torch.load(p, map_location='cpu', weights_only=False)
    m = AblationWhatIfB1S65F(**ck['model_cfg']).to(device)
    m.load_state_dict(ck['state_dict'], strict=True)
    m.eval()
    return m, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['verify', 'train'])
    ap.add_argument('--variant', default='b1_l4_true4loss', choices=list(B1_ABLATION_SPECS_S65F.keys()))
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--bs-per-dom', type=int, default=4)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--no-cudagraph', action='store_true')
    args = ap.parse_args()
    if args.mode == 'verify':
        verify_all_b1_ablations_s65f(device=args.device)
    else:
        assert int(args.bs_per_dom) * int(args.grad_accum) * 8 == 128, 'eff_bs must equal 128'
        train_b1_ablation_s65f(
            args.variant, steps=args.steps, bs_per_dom=args.bs_per_dom, grad_accum=args.grad_accum,
            seed=args.seed, device=args.device, use_cudagraph=(not args.no_cudagraph),
        )


if __name__ == '__main__':
    main()
