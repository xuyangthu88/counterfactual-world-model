"""Stage 65d Phase 2B: H5 Multi-Step Proprioception-Fixed & Budget-Aligned 2025-2026 Graph-Edge Baselines
(`NCII ICLR 2025`, `SPARTAN NeurIPS 2025`, `Causal-JEPA ICML 2026`).

Fixes the exact H5 multi-step rollout bug identified in Stage 65 (`whatif/stage65/graph_edge_baselines_s65.py`)
WITHOUT touching `whatif/stage65/` or `ab_v92_no_inv`:
  - Previous bug:
      * `NCIIPaperSpecS65.rollout_open_loop` (L1268): froze `pro_cur = pro_hist[:, 2]` for all `h = 0..4` while
        training saw true intermediate `pro_fut`!
      * `SPARTANPaperSpecS65.rollout_open_loop` (L1579-1592): froze `pro_cur = pro_hist[:, 2]` for all `h = 0..4`!
      * `StateAdaptedCJEPAS65.rollout_open_loop` (L748): repeated `pro_hist[:, 2:3]` for all `h = 0..4`!
  - Stage 65d fix:
      * ALL THREE baselines jointly predict proprioception delta `dpro_next` on the proprioception slot (slot 6
        in NCII/SPARTAN, proprio slot 7 in C-JEPA) using their native training objective (24D diagonal Gaussian NLL
        in NCII; MSE in SPARTAN; state+latent MSE in C-JEPA), masked strictly to the 7 domains with proprioception
        (`has_pro = role[:, 6, 3] > 0.5`).
      * During `rollout_open_loop`, ALL THREE autoregressively update `pro_cur` / `pro_hist` at every step `h = 0..4`,
        eliminating the H5 train/test distribution mismatch!
      * ALL THREE align per-stage outer updates to `5,000` at effective batch `128` roots/update (`bs_per_dom=8 × 8 × grad_accum=2 = 128`
        roots/update = `640,000` root draws per stage), with exact per-optimizer and full-pipeline budget separation:
          - NCII: `5,000` outer updates (`640,000` shared root draws; `opt_f` 5,000 steps + `opt_h` 4,401 steps = 9,401 optimizer calls).
          - SPARTAN two-stage GECO: auxiliary dense reference `5,000` updates + sparse GECO `5,000` updates (`10,000` pipeline updates,
            `1,280,000` total root draws), with unified per-domain equal-weight loss and strictly train-only final-step dense `tau_target`.
          - C-JEPA: `5,000` outer / optimizer updates (`640,000` root draws).
      * Explicitly audits H1 & H5 `Proprio_Disp_R2` / `Proprio_Eff_R2` / `pro_frozen_bug_eliminated` alongside all
        contact AUROC / AP / val-F1 / rewiring / orientation / passive dynamics R2 metrics!
"""
import argparse
import hashlib
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.train_and_eval_s63 import _sample_balanced_batch_s63
from whatif.stage65.cjepa_official_predictor import MaskedSlot_AP_Predictor
from whatif.stage65.collect_official_s65 import RES_S65
from whatif.stage65.graph_edge_baselines_s65 import (
    ACT_BLK_DIM,
    ACT_NODE_BLK_DIM,
    ATTR_DIM,
    BASELINE_BATCH_KEYS,
    N_DOMAINS,
    N_SLOTS,
    PRO_DIM,
    STATE_DIM,
    SparseAttentionBlockSPARTANPaperSpec,
    _make_attr_vec,
    _movable_mask,
    _node_valid_mask,
    _r2_flat,
    evaluate_edge_method,
    fit_train_stats_s65,
)
from whatif.stage65.train_and_eval_s65 import load_model_s65, load_split_all8_s65

RES_S65D = ROOT / 'results/stage65d'
DATA_SPLIT_ID_S65D = 'data/stage65'


def _stats_sha256_s65d(stats: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(stats.keys()):
        v = stats[k]
        h.update(str(k).encode('utf-8'))
        if isinstance(v, torch.Tensor):
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        else:
            h.update(json.dumps(v, sort_keys=True).encode('utf-8'))
    return h.hexdigest()


def _compute_spartan_per_domain_dyn_loss_s65d(
    mse_node: torch.Tensor,
    mse_pro: torch.Tensor,
    mov: torch.Tensor,
    has_pro: torch.Tensor,
    dom_id: torch.Tensor,
) -> torch.Tensor:
    """Exact per-domain equal-weight dynamics MSE matching `_eval_1step_spartan_h5fix` identically (fixes P0-4)."""
    dom_oh = F.one_hot(dom_id, num_classes=N_DOMAINS).to(mse_node.dtype)  # (M, 8)
    num_m = (mse_node * mov).sum(dim=-1) + mse_pro * has_pro             # (M,)
    den_m = mov.sum(dim=-1) + has_pro                                    # (M,)
    dom_num = (num_m[:, None] * dom_oh).sum(dim=0)                       # (8,)
    dom_den = (den_m[:, None] * dom_oh).sum(dim=0)                       # (8,)
    present = (dom_den > 0.5).to(mse_node.dtype)
    return ((dom_num / dom_den.clamp_min(1.0)) * present).sum() / present.sum().clamp_min(1.0)


def fit_train_stats_with_pro_delta_s65d(train_data: dict) -> dict:
    """Extend Stage 65 train-only normalization stats with per-domain proprioception delta std `pro_del_sd`."""
    stats = fit_train_stats_s65(train_data)
    pro_del_sd = torch.ones(N_DOMAINS, PRO_DIM)
    for dom in OFFICIAL_DOMAINS_S54:
        did = DOMAIN_TO_ID[dom]
        d = train_data[dom]
        has_pro = bool(float(d['role'][0, 6, 3].item()) > 0.5)
        if not has_pro:
            continue
        vs = (d['valid_step_fut'] > 0.5)
        p_h2 = d['pro_hist'][:, 2:3, None].expand(-1, 3, 1, PRO_DIM)
        p_cur = torch.cat([p_h2, d['pro_fut'][:, :, :-1]], dim=2)
        dp = (d['pro_fut'] - p_cur)[vs].reshape(-1, PRO_DIM).float()
        pro_del_sd[did] = dp.std(dim=0).clamp_min(0.05)
    stats['pro_del_sd'] = pro_del_sd
    return stats


def _build_all_transitions_with_pro_s65d(batch: dict):
    """Extract all valid block transitions (M <= B*K*H) WITH ground-truth `pro_cur` AND `dpro_tgt`."""
    B, K, H = batch['a_raw_seq'].shape[:3]
    ent_h2 = batch['ent_hist'][:, 2:3, None].expand(B, K, 1, N_SLOTS, STATE_DIM)
    ent_h1 = batch['ent_hist'][:, 1:2, None].expand(B, K, 1, N_SLOTS, STATE_DIM)
    hv1 = batch['hist_valid'][:, 1:2, None, None, None].expand(B, K, 1, 1, 1)

    x_cur = torch.cat([ent_h2, batch['ent_fut'][:, :, :-1]], dim=2)
    x_prev = torch.cat([ent_h1, ent_h2, batch['ent_fut'][:, :, :-2]], dim=2)
    dx_prev = x_cur - x_prev
    dx_prev[:, :, :1] = dx_prev[:, :, :1] * hv1
    dx_tgt = batch['ent_fut'] - x_cur

    pro_h2 = batch['pro_hist'][:, 2:3, None].expand(B, K, 1, PRO_DIM)
    pro_cur = torch.cat([pro_h2, batch['pro_fut'][:, :, :-1]], dim=2)
    dpro_tgt = batch['pro_fut'] - pro_cur

    a_blk = batch['a_raw_seq'].reshape(B, K, H, ACT_BLK_DIM)
    a_node_blk = batch['a_node_seq'].permute(0, 1, 2, 4, 3, 5).reshape(B, K, H, N_SLOTS, ACT_NODE_BLK_DIM)
    role = batch['role'][:, None, None].expand(B, K, H, N_SLOTS, 4)
    attr = _make_attr_vec(batch)[:, None, None].expand(B, K, H, N_SLOTS, ATTR_DIM)
    dom_id = batch['domain_id'][:, None, None].expand(B, K, H)
    vs = (batch['valid_step_fut'] > 0.5)

    return (
        x_cur[vs], dx_prev[vs], pro_cur[vs], dpro_tgt[vs], a_blk[vs], a_node_blk[vs],
        dx_tgt[vs], attr[vs], role[vs], dom_id[vs],
    )


# ── 1. NCII (ICLR 2025, Paper-Spec + Autoregressive H5 Proprioception Fix) ────────────────────

class NCIIPaperSpecH5FixS65D(nn.Module):
    """Paper-spec NCII with dedicated 24D diagonal-Gaussian proprioception predictor updating `pro_cur` across H1..H5."""
    VAR_FLOOR = 1e-3
    VAR_CEIL = 4.0
    EPS_NULL = 1.0

    def __init__(self, stats: dict, hidden: int = 512, dom_dim: int = 16):
        super().__init__()
        self.hidden = int(hidden)
        for k, v in stats.items():
            self.register_buffer(k, v.clone())
        self.dom_emb = nn.Embedding(N_DOMAINS, dom_dim)
        node_in = STATE_DIM + STATE_DIM + ATTR_DIM + ACT_NODE_BLK_DIM + PRO_DIM + dom_dim
        act_in = ACT_BLK_DIM + dom_dim

        self.f_node_enc = nn.Sequential(nn.Linear(node_in, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1))
        self.f_act_enc = nn.Sequential(nn.Linear(act_in, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1))
        self.f_pair = nn.Sequential(
            nn.Linear(2 * hidden + 6, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
        )
        self.f_out = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, 2 * STATE_DIM),
        )
        # Autoregressive proprioception prediction head on slot 6 (PROPRIO)
        self.f_out_pro = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, 2 * PRO_DIM),
        )

        self.h_node_enc = nn.Sequential(nn.Linear(node_in, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1))
        self.h_act_enc = nn.Sequential(nn.Linear(act_in, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1))
        self.h_pair = nn.Sequential(
            nn.Linear(3 * hidden + 6, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
        )
        self.h_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, 1),
        )
        nn.init.constant_(self.h_head[-1].bias, -1.5)

    def _build_inputs(self, x_cur, dx_prev, pro_cur, a_blk, a_node_blk, attr, role, dom_id):
        mu = self.ent_mu[dom_id][:, None, :]
        sd = self.ent_sd[dom_id][:, None, :]
        dsd = self.del_sd[dom_id][:, None, :]
        pmu = self.pro_mu[dom_id]
        psd = self.pro_sd[dom_id]
        x_n = ((x_cur - mu) / sd).clamp(-10.0, 10.0)
        dx_n = (dx_prev / dsd).clamp(-10.0, 10.0)
        pro_n = ((pro_cur - pmu) / psd).clamp(-10.0, 10.0)
        is_pro = (role[..., 3:4] > 0.5).float()
        pro_node = pro_n[:, None, :] * is_pro
        de = self.dom_emb(dom_id)
        is_ee = (role[..., 1:2] > 0.5).float()
        a_node_masked = a_node_blk * is_ee
        node_feat = torch.cat([x_n, dx_n, attr, a_node_masked, pro_node, de[:, None, :].expand(-1, N_SLOTS, -1)], dim=-1)
        act_feat = torch.cat([a_blk, de], dim=-1)
        rel_p = x_n[:, None, :, :3] - x_n[:, :, None, :3]
        rel_v = x_n[:, None, :, 9:12] - x_n[:, :, None, 9:12]
        rel_pv = F.pad(torch.cat([rel_p, rel_v], dim=-1), (0, 0, 0, 1))
        return node_feat, act_feat, rel_pv

    def forward_pair_embed(self, node_feat, act_feat, rel_pv):
        own = self.f_node_enc(node_feat)
        act = self.f_act_enc(act_feat)[:, None, :]
        src = torch.cat([own, act], dim=1)
        pair_in = torch.cat([
            own[:, :, None, :].expand(-1, N_SLOTS, N_SLOTS + 1, -1),
            src[:, None, :, :].expand(-1, N_SLOTS, N_SLOTS + 1, -1),
            rel_pv,
        ], dim=-1)
        pair = self.f_pair(pair_in)
        return own, pair

    def _raw_to_mu_var(self, out_2d):
        mu, raw_v = out_2d.chunk(2, dim=-1)
        var = F.softplus(raw_v).clamp(self.VAR_FLOOR, self.VAR_CEIL)
        return mu, var

    def predict_dist(self, own, pair, mask_ij):
        pooled = pair.masked_fill(~mask_ij[..., None], -1e4).amax(dim=2)
        mu_e, var_e = self._raw_to_mu_var(self.f_out(torch.cat([own, pooled], dim=-1)))
        # Slot 6 proprioception distribution
        mu_p, var_p = self._raw_to_mu_var(self.f_out_pro(torch.cat([own[:, 6], pooled[:, 6]], dim=-1)))
        return mu_e, var_e, mu_p, var_p

    def interaction_logits(self, node_feat, act_feat, rel_pv):
        own = self.h_node_enc(node_feat)
        act = self.h_act_enc(act_feat)[:, None, :]
        src = torch.cat([own, act], dim=1)
        pair_in = torch.cat([
            own[:, :, None, :].expand(-1, N_SLOTS, N_SLOTS + 1, -1),
            src[:, None, :, :].expand(-1, N_SLOTS, N_SLOTS + 1, -1),
            act[:, :, None, :].expand(-1, N_SLOTS, N_SLOTS + 1, -1),
            rel_pv,
        ], dim=-1)
        return self.h_head(self.h_pair(pair_in))[..., 0]

    @staticmethod
    def diag_gaussian_nll(mu, var, target):
        d = target.float() - mu.float()
        v = var.float().clamp_min(1e-3)
        return 0.5 * (d.square() / v + v.log()).sum(dim=-1)

    @torch.no_grad()
    def rollout_open_loop(self, batch: dict):
        B, K, H = batch['a_raw_seq'].shape[:3]
        role = batch['role'][:, None].expand(B, K, N_SLOTS, 4).reshape(B * K, N_SLOTS, 4)
        attr = _make_attr_vec(batch)[:, None].expand(B, K, N_SLOTS, ATTR_DIM).reshape(B * K, N_SLOTS, ATTR_DIM)
        dom_id = batch['domain_id'][:, None].expand(B, K).reshape(B * K)
        valid_n = _node_valid_mask(role)
        valid_src = F.pad(valid_n, (0, 1), value=True)
        mask_full = valid_src[:, None, :].expand(B * K, N_SLOTS, N_SLOTS + 1)
        mov = _movable_mask(role)[..., None].float()
        has_pro = (role[:, 6, 3:4] > 0.5).float()
        dsd = self.del_sd[dom_id][:, None, :]
        pdsd = self.pro_del_sd[dom_id]

        x_cur = batch['ent_hist'][:, 2:3].expand(B, K, N_SLOTS, STATE_DIM).reshape(B * K, N_SLOTS, STATE_DIM).clone()
        x_prev = batch['ent_hist'][:, 1:2].expand(B, K, N_SLOTS, STATE_DIM).reshape(B * K, N_SLOTS, STATE_DIM)
        hv1 = batch['hist_valid'][:, 1:2].expand(B, K).reshape(B * K, 1, 1)
        dx_prev = (x_cur - x_prev) * hv1
        pro_cur = batch['pro_hist'][:, 2:3].expand(B, K, PRO_DIM).reshape(B * K, PRO_DIM).clone()
        a_seq = batch['a_raw_seq'].reshape(B * K, H, ACT_BLK_DIM)
        a_node_seq = batch['a_node_seq'].permute(0, 1, 2, 4, 3, 5).reshape(B * K, H, N_SLOTS, ACT_NODE_BLK_DIM)

        poses, pros, edges, edges_direct = [], [], [], []
        self_e = F.pad(torch.eye(N_SLOTS, device=x_cur.device, dtype=torch.bool), (0, 1, 0, 0))[None]
        for h in range(H):
            nf, af, rpv = self._build_inputs(x_cur, dx_prev, pro_cur, a_seq[:, h], a_node_seq[:, h], attr, role, dom_id)
            e_prob = self.interaction_logits(nf, af, rpv)[:, :, :N_SLOTS].sigmoid()
            own, pair = self.forward_pair_embed(nf, af, rpv)
            mu, _, mu_p, _ = self.predict_dist(own, pair, mask_full)

            # Prospective direct null-counterfactual shift ||mu_full - mu_null(j)|| on 3D pos
            p_m = pair.masked_fill(~mask_full[..., None], -1e4)
            t2v, t2i = p_m.topk(2, dim=2)
            j_g = torch.arange(N_SLOTS + 1, device=x_cur.device)[None, None, :, None]
            om = torch.where(t2i[:, :, 0:1, :] == j_g, t2v[:, :, 1:2, :], t2v[:, :, 0:1, :])
            om = torch.where(self_e[..., None], t2v[:, :, 0:1, :], om)
            oe = own[:, :, None, :].expand(B * K, N_SLOTS, N_SLOTS + 1, self.hidden)
            mu_n, _ = self._raw_to_mu_var(self.f_out(torch.cat([oe, om], dim=-1)))
            dir_cf = (mu[:, :, None, :3] - mu_n[:, :, :N_SLOTS, :3]).pow(2).sum(dim=-1).sqrt()

            dx_pred = (mu * dsd) * mov
            x_next = x_cur + dx_pred
            # FIXED: Autoregressively update `pro_cur` at every step h=0..4!
            dpro_pred = (mu_p * pdsd) * has_pro
            pro_next = pro_cur + dpro_pred

            poses.append(x_next.reshape(B, K, N_SLOTS, STATE_DIM))
            pros.append(pro_next.reshape(B, K, PRO_DIM))
            edges.append(e_prob.reshape(B, K, N_SLOTS, N_SLOTS))
            edges_direct.append(dir_cf.reshape(B, K, N_SLOTS, N_SLOTS))
            dx_prev = dx_pred
            x_cur = x_next
            pro_cur = pro_next

        return dict(
            pose=torch.stack(poses, dim=2),
            proprio=torch.stack(pros, dim=2),
            edge=torch.stack(edges, dim=2),
            edge_direct_null=torch.stack(edges_direct, dim=2),
        )


# ── 2. SPARTAN (NeurIPS 2025, Paper-Spec + Autoregressive H5 Proprioception Fix) ──────────────

class SPARTANPaperSpecH5FixS65D(nn.Module):
    """Paper-spec SPARTAN with autoregressive proprioception delta head on slot 6 updating `pro_cur` across H1..H5."""

    def __init__(self, stats: dict, d_model: int = 512, n_layers: int = 3, n_heads: int = 4, mlp_dim: int = 512, dom_dim: int = 16, dense_only: bool = False):
        super().__init__()
        self.dense_only = bool(dense_only)
        for k, v in stats.items():
            self.register_buffer(k, v.clone())
        self.dom_emb = nn.Embedding(N_DOMAINS, dom_dim)
        node_in = STATE_DIM + STATE_DIM + ATTR_DIM + ACT_NODE_BLK_DIM + PRO_DIM + dom_dim
        act_in = ACT_BLK_DIM + dom_dim
        self.node_enc = nn.Sequential(nn.Linear(node_in, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.act_enc = nn.Sequential(nn.Linear(act_in, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.layers = nn.ModuleList([SparseAttentionBlockSPARTANPaperSpec(d_model, n_heads, mlp_dim) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.delta_head = nn.Linear(d_model, STATE_DIM)
        self.pro_delta_head = nn.Linear(d_model, PRO_DIM)

    def step_block(self, x_cur, dx_prev, pro_cur, a_blk, a_node_blk, attr, role, dom_id, tau_g: float = 0.5):
        mu = self.ent_mu[dom_id][:, None, :]
        sd = self.ent_sd[dom_id][:, None, :]
        dsd = self.del_sd[dom_id][:, None, :]
        pmu = self.pro_mu[dom_id]
        psd = self.pro_sd[dom_id]

        x_n = ((x_cur - mu) / sd).clamp(-10.0, 10.0)
        dx_n = (dx_prev / dsd).clamp(-10.0, 10.0)
        pro_n = ((pro_cur - pmu) / psd).clamp(-10.0, 10.0)
        is_pro = (role[..., 3:4] > 0.5).float()
        pro_node = pro_n[:, None, :] * is_pro
        is_ee = (role[..., 1:2] > 0.5).float()
        a_node_masked = a_node_blk * is_ee
        de = self.dom_emb(dom_id)

        node_feat = torch.cat([x_n, dx_n, attr, a_node_masked, pro_node, de[:, None, :].expand(-1, N_SLOTS, -1)], dim=-1)
        act_feat = torch.cat([a_blk, de], dim=-1)
        tok = torch.cat([self.node_enc(node_feat), self.act_enc(act_feat)[:, None, :]], dim=1)
        valid_n = _node_valid_mask(role)
        valid_tok = F.pad(valid_n, (0, 1), value=True)

        eye = torch.eye(N_SLOTS + 1, device=x_cur.device, dtype=x_cur.dtype)[None]
        path_hard = eye.expand(x_cur.size(0), -1, -1)
        path_prob = eye.expand(x_cur.size(0), -1, -1)
        for layer in self.layers:
            tok, adj, prob = layer(tok, valid_tok, tau_g=tau_g, dense_only=self.dense_only)
            path_hard = torch.bmm(adj + eye, path_hard)
            path_prob = torch.bmm(prob + eye, path_prob)

        tok_n = self.out_norm(tok[:, :N_SLOTS])
        dx_norm_pred = self.delta_head(tok_n)
        dpro_norm_pred = self.pro_delta_head(tok_n[:, 6])

        eye_ent = (eye[:, :N_SLOTS, :] > 0.5)
        sp_mask = (valid_n[:, :, None] & valid_tok[:, None, :] & (~eye_ent)).float()
        sp_path = (path_hard[:, :N_SLOTS, :] * sp_mask).sum() / sp_mask.sum().clamp_min(1.0)

        eye7 = torch.eye(N_SLOTS, device=x_cur.device, dtype=torch.bool)[None]
        p_hard_7 = path_hard[:, :N_SLOTS, :N_SLOTS].masked_fill(eye7, 0.0)
        p_prob_7 = path_prob[:, :N_SLOTS, :N_SLOTS].masked_fill(eye7, 0.0)
        return dx_norm_pred, dpro_norm_pred, sp_path, p_hard_7, p_prob_7

    @torch.no_grad()
    def rollout_open_loop(self, batch: dict):
        B, K, H = batch['a_raw_seq'].shape[:3]
        role = batch['role'][:, None].expand(B, K, N_SLOTS, 4).reshape(B * K, N_SLOTS, 4)
        attr = _make_attr_vec(batch)[:, None].expand(B, K, N_SLOTS, ATTR_DIM).reshape(B * K, N_SLOTS, ATTR_DIM)
        dom_id = batch['domain_id'][:, None].expand(B, K).reshape(B * K)
        mov = _movable_mask(role)[..., None].float()
        has_pro = (role[:, 6, 3:4] > 0.5).float()
        dsd = self.del_sd[dom_id][:, None, :]
        pdsd = self.pro_del_sd[dom_id]

        x_cur = batch['ent_hist'][:, 2:3].expand(B, K, N_SLOTS, STATE_DIM).reshape(B * K, N_SLOTS, STATE_DIM).clone()
        x_prev = batch['ent_hist'][:, 1:2].expand(B, K, N_SLOTS, STATE_DIM).reshape(B * K, N_SLOTS, STATE_DIM)
        hv1 = batch['hist_valid'][:, 1:2].expand(B, K).reshape(B * K, 1, 1)
        dx_prev = (x_cur - x_prev) * hv1
        pro_cur = batch['pro_hist'][:, 2:3].expand(B, K, PRO_DIM).reshape(B * K, PRO_DIM).clone()
        a_seq = batch['a_raw_seq'].reshape(B * K, H, ACT_BLK_DIM)
        a_node_seq = batch['a_node_seq'].permute(0, 1, 2, 4, 3, 5).reshape(B * K, H, N_SLOTS, ACT_NODE_BLK_DIM)

        poses, pros, edges_hard, edges_prob = [], [], [], []
        for h in range(H):
            dx_n, dpro_n, _, p_hard, p_prob = self.step_block(
                x_cur, dx_prev, pro_cur, a_seq[:, h], a_node_seq[:, h], attr, role, dom_id,
            )
            dx_pred = (dx_n * dsd) * mov
            x_next = x_cur + dx_pred
            # FIXED: Autoregressively update `pro_cur` at every step h=0..4!
            dpro_pred = (dpro_n * pdsd) * has_pro
            pro_next = pro_cur + dpro_pred

            poses.append(x_next.reshape(B, K, N_SLOTS, STATE_DIM))
            pros.append(pro_next.reshape(B, K, PRO_DIM))
            edges_hard.append(p_hard.reshape(B, K, N_SLOTS, N_SLOTS))
            edges_prob.append(p_prob.reshape(B, K, N_SLOTS, N_SLOTS))
            dx_prev = dx_pred
            x_cur = x_next
            pro_cur = pro_next

        return dict(
            pose=torch.stack(poses, dim=2),
            proprio=torch.stack(pros, dim=2),
            edge=torch.stack(edges_prob, dim=2),
            edge_hard=torch.stack(edges_hard, dim=2),
        )


# ── 3. Causal-JEPA (ICML 2026, Official Predictor + Autoregressive H5 Proprioception Fix) ─────

class StateAdaptedCJEPAH5FixS65D(nn.Module):
    """Official Causal-JEPA `MaskedSlot_AP_Predictor` + decoded future proprio slot updating `pro_hist` across H1..H5."""

    def __init__(self, stats: dict, slot_dim: int = 192, depth: int = 6, heads: int = 8, mlp_dim: int = 768, dom_dim: int = 16):
        super().__init__()
        self.slot_dim = int(slot_dim)
        self.num_slots = N_SLOTS + 2  # 0..6 entity, 7 proprio, 8 action
        for k, v in stats.items():
            self.register_buffer(k, v.clone())
        self.dom_emb = nn.Embedding(N_DOMAINS, dom_dim)

        self.entity_enc = nn.Sequential(
            nn.Linear(STATE_DIM + ATTR_DIM + dom_dim, slot_dim), nn.LayerNorm(slot_dim), nn.GELU(),
            nn.Linear(slot_dim, slot_dim),
        )
        self.pro_enc = nn.Sequential(
            nn.Linear(PRO_DIM + dom_dim, slot_dim), nn.LayerNorm(slot_dim), nn.GELU(),
            nn.Linear(slot_dim, slot_dim),
        )
        self.act_enc = nn.Sequential(
            nn.Linear(ACT_BLK_DIM + dom_dim, slot_dim), nn.LayerNorm(slot_dim), nn.GELU(),
            nn.Linear(slot_dim, slot_dim),
        )
        self.entity_dec = nn.Sequential(
            nn.LayerNorm(slot_dim), nn.Linear(slot_dim, slot_dim), nn.GELU(),
            nn.Linear(slot_dim, STATE_DIM),
        )
        # Autoregressive proprioception delta decoder reading future proprio slot `out[:, 3, N_SLOTS, :]`
        self.pro_dec = nn.Sequential(
            nn.LayerNorm(slot_dim), nn.Linear(slot_dim, slot_dim), nn.GELU(),
            nn.Linear(slot_dim, PRO_DIM),
        )
        self.predictor = MaskedSlot_AP_Predictor(
            num_slots=self.num_slots, slot_dim=slot_dim, history_frames=3, pred_frames=1,
            num_masked_slots=2, seed=6501, depth=depth, heads=heads,
            dim_head=slot_dim // heads, mlp_dim=mlp_dim, dropout=0.05, future_action_conditioning=True,
        )

    def encode_frame_slots(self, x_seq, pro_seq, act_seq, attr, role, dom_id):
        M, T = x_seq.shape[:2]
        mu = self.ent_mu[dom_id][:, None, None, :]
        sd = self.ent_sd[dom_id][:, None, None, :]
        pmu = self.pro_mu[dom_id][:, None, :]
        psd = self.pro_sd[dom_id][:, None, :]
        de = self.dom_emb(dom_id)

        x_n = ((x_seq - mu) / sd).clamp(-10.0, 10.0)
        attr_t = attr[:, None, :, :].expand(M, T, N_SLOTS, ATTR_DIM)
        de_n = de[:, None, None, :].expand(M, T, N_SLOTS, -1)
        valid_n = _node_valid_mask(role)[:, None, :, None].float()
        e_slots = self.entity_enc(torch.cat([x_n, attr_t, de_n], dim=-1)) * valid_n

        pro_n = ((pro_seq - pmu) / psd).clamp(-10.0, 10.0)
        de_t = de[:, None, :].expand(M, T, -1)
        has_pro_m = (role[:, 6, 3] > 0.5)[:, None, None, None].to(pro_n.dtype)
        p_slot = self.pro_enc(torch.cat([pro_n, de_t], dim=-1))[:, :, None, :] * has_pro_m
        a_slot = self.act_enc(torch.cat([act_seq, de_t], dim=-1))[:, :, None, :]
        return torch.cat([e_slots, p_slot, a_slot], dim=2)

    def forward_with_future_action(self, hist_slots, fut_act_slot, apply_slot_mask: bool, return_attention: bool = False):
        M, T_hist, S, D = hist_slots.shape
        T_total = T_hist + 1
        pred = self.predictor
        if apply_slot_mask:
            pred.seed = int(torch.randint(0, 1000000, (1,)).item())
            full_input, masked_indices = pred.prepare_input(hist_slots)
        else:
            anchors = hist_slots[:, 0, :, :]
            anchor_queries = pred.id_projector(anchors)
            input_hist = hist_slots + pred.time_pos_embed[:, :T_hist, :, :]
            input_fut = (
                pred.mask_token.expand(M, 1, S, D)
                + pred.time_pos_embed[:, T_hist:T_total, :, :].expand(M, 1, S, D)
                + anchor_queries.unsqueeze(1)
            )
            full_input = torch.cat([input_hist, input_fut], dim=1)
            masked_indices = torch.tensor([], dtype=torch.long, device=hist_slots.device)

        full_input[:, T_hist, S - 1, :] = fut_act_slot + pred.time_pos_embed[:, T_hist, 0, :]
        x_flat = full_input.reshape(M, T_total * S, D)
        if return_attention:
            out_flat, attn_list = pred.transformer(x_flat, return_attention=True)
        else:
            out_flat = pred.transformer(x_flat, return_attention=False)
            attn_list = None
        out = pred.to_out(out_flat.reshape(M, T_total, S, D))
        return out, masked_indices, attn_list

    @torch.no_grad()
    def rollout_open_loop(self, batch: dict, compute_mask_cf: bool = True):
        B, K, H = batch['a_raw_seq'].shape[:3]
        dev = batch['ent_hist'].device
        role = batch['role'][:, None].expand(B, K, N_SLOTS, 4).reshape(B * K, N_SLOTS, 4)
        attr = _make_attr_vec(batch)[:, None].expand(B, K, N_SLOTS, ATTR_DIM).reshape(B * K, N_SLOTS, ATTR_DIM)
        dom_id = batch['domain_id'][:, None].expand(B, K).reshape(B * K)
        mov = _movable_mask(role)[..., None].float()
        has_pro = (role[:, 6, 3:4] > 0.5).float()
        dsd = self.del_sd[dom_id][:, None, :]
        pdsd = self.pro_del_sd[dom_id]
        de = self.dom_emb(dom_id)

        x_hist = batch['ent_hist'][:, None].expand(B, K, 3, N_SLOTS, STATE_DIM).reshape(B * K, 3, N_SLOTS, STATE_DIM).clone()
        pro_hist = batch['pro_hist'][:, None].expand(B, K, 3, PRO_DIM).reshape(B * K, 3, PRO_DIM).clone()
        ah = batch['act_hist_raw'][:, None].expand(B, K, 2, 5, 9).reshape(B * K, 2, ACT_BLK_DIM)
        a_hist = torch.cat([torch.zeros_like(ah[:, :1]), ah], dim=1)
        a_fut = batch['a_raw_seq'].reshape(B * K, H, ACT_BLK_DIM)

        poses, pros, edges_attn_last, edges_attn_mean, edges_mask_cf = [], [], [], [], []
        S = self.num_slots
        T_tot = 4

        for h in range(H):
            hist_slots = self.encode_frame_slots(x_hist, pro_hist, a_hist, attr, role, dom_id)
            fut_act_slot = self.act_enc(torch.cat([a_fut[:, h], de], dim=-1))
            out, _, attn_list = self.forward_with_future_action(
                hist_slots, fut_act_slot, apply_slot_mask=False, return_attention=True,
            )
            fut_ent_slots = out[:, 3, :N_SLOTS, :]
            fut_pro_slot = out[:, 3, N_SLOTS, :]
            dx_pred = (self.entity_dec(fut_ent_slots) * dsd) * mov
            x_next = x_hist[:, 2] + dx_pred
            # FIXED: Autoregressively predict & shift `pro_next` into `pro_hist` at every step h=0..4!
            dpro_pred = (self.pro_dec(fut_pro_slot) * pdsd) * has_pro
            pro_next = pro_hist[:, 2] + dpro_pred

            poses.append(x_next.reshape(B, K, N_SLOTS, STATE_DIM))
            pros.append(pro_next.reshape(B, K, PRO_DIM))

            attn_last = attn_list[-1].reshape(B * K, T_tot, S, T_tot, S)
            a_ij_last = attn_last[:, 3, :N_SLOTS, :3, :N_SLOTS].sum(dim=2)
            edges_attn_last.append(a_ij_last.reshape(B, K, N_SLOTS, N_SLOTS))

            attn_all = torch.stack([al.reshape(B * K, T_tot, S, T_tot, S) for al in attn_list], dim=0).mean(dim=0)
            a_ij_mean = attn_all[:, 3, :N_SLOTS, :3, :N_SLOTS].sum(dim=2)
            edges_attn_mean.append(a_ij_mean.reshape(B, K, N_SLOTS, N_SLOTS))

            if compute_mask_cf and h in (0, H - 1):
                cf_mat = torch.zeros(B * K, N_SLOTS, N_SLOTS, device=dev)
                anchors = hist_slots[:, 0, :, :]
                aq = self.predictor.id_projector(anchors)
                for j in range(N_SLOTS):
                    hs_m = hist_slots.clone()
                    hs_m[:, 1:, j, :] = self.predictor.mask_token[:, 0, :] + aq[:, j:j + 1, :]
                    out_m, _, _ = self.forward_with_future_action(
                        hs_m, fut_act_slot, apply_slot_mask=False, return_attention=False,
                    )
                    dx_m = (self.entity_dec(out_m[:, 3, :N_SLOTS, :]) * dsd) * mov
                    shift_i = ((dx_pred - dx_m) / dsd).pow(2).mean(dim=-1).sqrt()
                    cf_mat[:, :, j] = shift_i
                edges_mask_cf.append(cf_mat.reshape(B, K, N_SLOTS, N_SLOTS))
            else:
                edges_mask_cf.append(torch.zeros(B, K, N_SLOTS, N_SLOTS, device=dev))

            x_hist = torch.cat([x_hist[:, 1:], x_next[:, None]], dim=1)
            pro_hist = torch.cat([pro_hist[:, 1:], pro_next[:, None]], dim=1)
            a_hist = torch.cat([a_hist[:, 1:], a_fut[:, h:h + 1]], dim=1)

        return dict(
            pose=torch.stack(poses, dim=2),
            proprio=torch.stack(pros, dim=2),
            edge=torch.stack(edges_attn_last, dim=2),
            edge_attn_mean=torch.stack(edges_attn_mean, dim=2),
            edge_mask_cf=torch.stack(edges_mask_cf, dim=2),
        )


# ── Unified Val Helpers & 5,000-Update Trainers (bs_per_dom=8 x grad_accum=2 = 128 roots/update!) ──

@torch.no_grad()
def _eval_val_open_loop_mse_s65d(model, val_data: dict, dev: torch.device, bs: int = 64):
    model.eval()
    mses, pro_mses = [], []
    for dom in OFFICIAL_DOMAINS_S54:
        d = val_data[dom]
        n = len(d['domain_id'])
        sq_e, cnt_e, sq_p, cnt_p = 0.0, 0, 0.0, 0
        has_pro = bool(float(d['role'][0, 6, 3].item()) > 0.5)
        for lo in range(0, n, bs):
            b = {k: d[k][lo:lo + bs].to(dev) for k in BASELINE_BATCH_KEYS}
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                if isinstance(model, StateAdaptedCJEPAH5FixS65D):
                    out = model.rollout_open_loop(b, compute_mask_cf=False)
                else:
                    out = model.rollout_open_loop(b)
            vs = (b['valid_step_fut'] > 0.5)
            mov = _movable_mask(b['role'])[:, None, None, :] & vs[:, :, :, None]
            diff = (out['pose'].float() - b['ent_fut'].float())[mov][:, :3]
            sq_e += float(diff.pow(2).sum().item())
            cnt_e += int(diff.numel())
            if has_pro:
                pdiff = (out['proprio'].float() - b['pro_fut'].float())[vs]
                sq_p += float(pdiff.pow(2).sum().item())
                cnt_p += int(pdiff.numel())
        mses.append(sq_e / max(1, cnt_e))
        if has_pro:
            pro_mses.append(sq_p / max(1, cnt_p))
    model.train()
    return float(np.mean(mses)), float(np.mean(pro_mses))


@torch.no_grad()
def _eval_val_spartan_h5fix(model: SPARTANPaperSpecH5FixS65D, val_data: dict, dev: torch.device, bs: int = 64):
    model.eval()
    mses, pro_mses, path_dens, edge_rates = [], [], [], []
    eye7 = torch.eye(N_SLOTS, device=dev, dtype=torch.bool)
    for dom in OFFICIAL_DOMAINS_S54:
        d = val_data[dom]
        n = len(d['domain_id'])
        sq_e, cnt_e, sq_p, cnt_p = 0.0, 0, 0.0, 0
        p_sum, e_sum, p_cnt = 0.0, 0.0, 0.0
        has_pro = bool(float(d['role'][0, 6, 3].item()) > 0.5)
        for lo in range(0, n, bs):
            b = {k: d[k][lo:lo + bs].to(dev) for k in BASELINE_BATCH_KEYS}
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                out = model.rollout_open_loop(b)
            vs = (b['valid_step_fut'] > 0.5)
            mov = _movable_mask(b['role'])[:, None, None, :] & vs[:, :, :, None]
            diff = (out['pose'].float() - b['ent_fut'].float())[mov][:, :3]
            sq_e += float(diff.pow(2).sum().item())
            cnt_e += int(diff.numel())
            if has_pro:
                pdiff = (out['proprio'].float() - b['pro_fut'].float())[vs]
                sq_p += float(pdiff.pow(2).sum().item())
                cnt_p += int(pdiff.numel())
            vn = _node_valid_mask(b['role'])
            off7 = vn[:, :, None] & vn[:, None, :] & (~eye7[None])
            mask = vs[:, :, :, None, None] & off7[:, None, None, :, :]
            eh = out['edge_hard'].float()
            p_sum += float((eh * mask.float()).sum().item())
            e_sum += float(((eh >= 1.0) & mask).float().sum().item())
            p_cnt += float(mask.float().sum().item())
        mses.append(sq_e / max(1, cnt_e))
        if has_pro:
            pro_mses.append(sq_p / max(1, cnt_p))
        path_dens.append(p_sum / max(1.0, p_cnt))
        edge_rates.append(e_sum / max(1.0, p_cnt))
    model.train()
    return float(np.mean(mses)), float(np.mean(pro_mses)), float(np.mean(path_dens)), float(np.mean(edge_rates))


@torch.no_grad()
def _eval_1step_spartan_h5fix(model: SPARTANPaperSpecH5FixS65D, split_data: dict, dev: torch.device, bs: int = 64, max_batches: int = None):
    was_train = model.training
    model.eval()
    dom_losses = []
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        n = len(d['domain_id'])
        num, den = 0.0, 0.0
        for bi, lo in enumerate(range(0, n, bs)):
            if max_batches is not None and bi >= max_batches:
                break
            b = {k: d[k][lo:lo + bs].to(dev) for k in BASELINE_BATCH_KEYS}
            x_c, dx_p, pro_c, dpro_t, a_b, a_nb, dx_t, attr, role, dom_id = _build_all_transitions_with_pro_s65d(b)
            dsd = model.del_sd[dom_id][:, None, :]
            pdsd = model.pro_del_sd[dom_id]
            tgt = (dx_t / dsd).clamp(-10.0, 10.0)
            ptgt = (dpro_t / pdsd).clamp(-10.0, 10.0)
            mov = _movable_mask(role).float()
            has_pro = (role[:, 6, 3] > 0.5).float()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                dx_pred, dpro_pred, _, _, _ = model.step_block(x_c, dx_p, pro_c, a_b, a_nb, attr, role, dom_id)
            mse_node = (dx_pred.float() - tgt).pow(2).mean(dim=-1)
            mse_pro = (dpro_pred.float() - ptgt).pow(2).mean(dim=-1)
            num += float((mse_node * mov).sum().item()) + float((mse_pro * has_pro).sum().item())
            den += float(mov.sum().item()) + float(has_pro.sum().item())
        dom_losses.append(num / max(1.0, den))
    if was_train:
        model.train()
    return float(np.mean(dom_losses))


def train_ncii_h5fix_s65d(train_data, val_data, stats, device='cuda:0', steps=5000, bs_per_dom=8, grad_accum=2, seed=6501, eval_every=400):
    """5,000 optimizer updates x 128 roots/update (exact match to ab_v92_no_inv) with H5 proprioception fix."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = NCIIPaperSpecH5FixS65D(stats, hidden=512).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    f_params = [*model.dom_emb.parameters(), *model.f_node_enc.parameters(), *model.f_act_enc.parameters(),
                *model.f_pair.parameters(), *model.f_out.parameters(), *model.f_out_pro.parameters()]
    h_params = [*model.h_node_enc.parameters(), *model.h_act_enc.parameters(),
                *model.h_pair.parameters(), *model.h_head.parameters()]
    # Sqrt-scaled lr=2e-4 for 4x larger batch (128 roots vs old 32 roots)
    opt_f = torch.optim.Adam(f_params, lr=2e-4)
    opt_h = torch.optim.Adam(h_params, lr=2e-4)

    self_edges = F.pad(torch.eye(N_SLOTS, device=dev, dtype=torch.bool), (0, 1, 0, 0))[None]
    h_warmup = 600
    min_sel_step = 1200
    best_val, best_step = 1e18, 0
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    val_history = []
    opt_f_steps, opt_h_steps, n_skipped_nonfinite = 0, 0, 0
    t0 = time.monotonic()

    for step in range(1, int(steps) + 1):
        opt_f.zero_grad(set_to_none=True)
        if step >= h_warmup:
            opt_h.zero_grad(set_to_none=True)
        lf_acc, lh_acc, pos_acc = 0.0, 0.0, 0.0
        f_ok, h_ok = True, True

        for _ga in range(int(grad_accum)):
            b, _ = _sample_balanced_batch_s63(train_data, bs_per_dom, rng, dev, keys=BASELINE_BATCH_KEYS)
            x_c, dx_p, pro_c, dpro_t, a_b, a_nb, dx_t, attr, role, dom_id = _build_all_transitions_with_pro_s65d(b)
            M = x_c.size(0)
            dsd = model.del_sd[dom_id][:, None, :]
            pdsd = model.pro_del_sd[dom_id]
            tgt = (dx_t / dsd).clamp(-10.0, 10.0)
            ptgt = (dpro_t / pdsd).clamp(-10.0, 10.0)
            mov = _movable_mask(role).float()
            mov_bool = (mov > 0.5)
            has_pro = (role[:, 6, 3] > 0.5).float()
            valid_n = _node_valid_mask(role)
            valid_src = F.pad(valid_n, (0, 1), value=True)
            mask_full = valid_src[:, None, :].expand(M, N_SLOTS, N_SLOTS + 1)
            mask_self = self_edges.expand(M, N_SLOTS, N_SLOTS + 1)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                nf, af, rpv = model._build_inputs(x_c, dx_p, pro_c, a_b, a_nb, attr, role, dom_id)
                own, pair = model.forward_pair_embed(nf, af, rpv)
                mu_full, var_full, mup_full, varp_full = model.predict_dist(own, pair, mask_full)
                mu_pass, var_pass, mup_pass, varp_pass = model.predict_dist(own, pair, mask_self)

                nll_full = model.diag_gaussian_nll(mu_full, var_full, tgt)
                nll_pass = model.diag_gaussian_nll(mu_pass, var_pass, tgt)
                nll_pro_full = model.diag_gaussian_nll(mup_full, varp_full, ptgt)
                nll_pro_pass = model.diag_gaussian_nll(mup_pass, varp_pass, ptgt)
                denom_m = mov.sum().clamp_min(1.0)
                denom_p = has_pro.sum().clamp_min(1.0)

                with torch.no_grad():
                    q90 = torch.quantile(nll_pass[mov_bool].float(), 0.90)
                    is_low_pass = mov_bool & (nll_pass >= q90)
                    is_high_pass = mov_bool & (~is_low_pass)
                    n_low = is_low_pass.float().sum()
                    n_high = is_high_pass.float().sum()
                    if n_low > 0 and n_high > 0:
                        w_mi = is_low_pass.float() * (0.20 / n_low) + is_high_pass.float() * (0.80 / n_high)
                    else:
                        w_mi = mov / denom_m
                    null_ok = is_high_pass[:, :, None]
                    drop = (torch.rand(M, N_SLOTS, N_SLOTS + 1, device=dev) < 0.25)
                    keep = mask_full & ((~(drop & null_ok)) | mask_self)
                    if step >= h_warmup:
                        learned = mask_full & ((model.interaction_logits(nf, af, rpv) >= 0.0) | mask_self)
                        keep = torch.where(null_ok, keep, learned)
                    # Slot 6 PROPRIO is not movable and receives no h_int nulling supervision; keep full valid context on slot 6!
                    keep = keep.clone()
                    keep[:, 6, :] = mask_full[:, 6, :]

                mu_m, var_m, mup_m, varp_m = model.predict_dist(own, pair, keep)
                nll_m = model.diag_gaussian_nll(mu_m, var_m, tgt)
                nll_pro_m = model.diag_gaussian_nll(mup_m, varp_m, ptgt)
                loss_pro = (
                    (nll_pro_full * has_pro).sum() / denom_p
                    + 0.5 * (nll_pro_pass * has_pro).sum() / denom_p
                    + 0.5 * (nll_pro_m * has_pro).sum() / denom_p
                ) * (float(STATE_DIM) / float(PRO_DIM))
                loss_f = (
                    (w_mi * nll_full).sum()
                    + 0.5 * (nll_pass * mov).sum() / denom_m
                    + 0.5 * (w_mi * nll_m).sum()
                    + 0.5 * loss_pro
                ) / float(grad_accum)
            if torch.isfinite(loss_f):
                loss_f.backward()
                lf_acc += float(loss_f.item())
            else:
                f_ok = False

            if step >= h_warmup:
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    nf_d, af_d, rpv_d = model._build_inputs(x_c, dx_p, pro_c, a_b, a_nb, attr, role, dom_id)
                    own_d, pair_d = model.forward_pair_embed(nf_d, af_d, rpv_d)
                    p_masked = pair_d.masked_fill(~mask_full[..., None], -1e4)
                    top2_val, top2_idx = p_masked.topk(2, dim=2)
                    mu_f0, var_f0 = model._raw_to_mu_var(model.f_out(torch.cat([own_d, top2_val[:, :, 0]], dim=-1)))
                    nll_f0 = model.diag_gaussian_nll(mu_f0, var_f0, tgt)
                    j_grid = torch.arange(N_SLOTS + 1, device=dev)[None, None, :, None]
                    omitted = torch.where(top2_idx[:, :, 0:1, :] == j_grid, top2_val[:, :, 1:2, :], top2_val[:, :, 0:1, :])
                    omitted = torch.where(mask_self[..., None], top2_val[:, :, 0:1, :], omitted)
                    own_exp = own_d[:, :, None, :].expand(M, N_SLOTS, N_SLOTS + 1, model.hidden)
                    mu_null, var_null = model._raw_to_mu_var(model.f_out(torch.cat([own_exp, omitted], dim=-1)))
                    delta_nll = model.diag_gaussian_nll(mu_null, var_null, tgt[:, :, None, :]) - nll_f0[:, :, None]
                    pseudo = (delta_nll > model.EPS_NULL).float()
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    logits_h = model.interaction_logits(nf_d.detach(), af_d.detach(), rpv_d.detach())
                    edge_valid = (mask_full & (~mask_self)).float()
                    edge_mask = edge_valid * mov[:, :, None]
                    pos_acc += float(((pseudo * edge_mask).sum() / edge_mask.sum().clamp_min(1.0)).item()) / float(grad_accum)
                    bce = F.binary_cross_entropy_with_logits(logits_h, pseudo, reduction='none')
                    bce_per_node = (bce * edge_valid).sum(dim=-1) / edge_valid.sum(dim=-1).clamp_min(1.0)
                    loss_h = (w_mi * bce_per_node).sum() / float(grad_accum)
                if torch.isfinite(loss_h):
                    loss_h.backward()
                    lh_acc += float(loss_h.item())
                else:
                    h_ok = False

        if f_ok:
            gn_f = torch.nn.utils.clip_grad_norm_(f_params, 2.0)
            if torch.isfinite(gn_f):
                opt_f.step()
                opt_f_steps += 1
            else:
                n_skipped_nonfinite += 1
                opt_f.zero_grad(set_to_none=True)
        else:
            n_skipped_nonfinite += 1
            opt_f.zero_grad(set_to_none=True)
        if step >= h_warmup:
            if h_ok:
                gn_h = torch.nn.utils.clip_grad_norm_(h_params, 2.0)
                if torch.isfinite(gn_h):
                    opt_h.step()
                    opt_h_steps += 1
                else:
                    n_skipped_nonfinite += 1
                    opt_h.zero_grad(set_to_none=True)
            else:
                n_skipped_nonfinite += 1
                opt_h.zero_grad(set_to_none=True)

        if step % int(eval_every) == 0 or step == int(steps):
            vmse, vpmse = _eval_val_open_loop_mse_s65d(model, val_data, dev)
            val_history.append(dict(step=step, val_mse=vmse, val_pro_mse=vpmse, f_loss=lf_acc, h_loss=lh_acc, null_pos=pos_acc))
            if math.isfinite(vmse) and (step >= min_sel_step or int(steps) < min_sel_step) and vmse < best_val:
                best_val, best_step = vmse, step
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f'[NCII-H5Fix] step={step:4d}/{steps} f={lf_acc:.3f} h={lh_acc:.3f} skip={n_skipped_nonfinite} '
                f'val_mse={vmse:.4f} val_pro_mse={vpmse:.4f} (best={best_val:.4f}@{best_step})',
                flush=True,
            )

    model.load_state_dict(best_sd)
    wall = time.monotonic() - t0
    eff_roots = int(bs_per_dom * 8 * grad_accum)
    budget_accounting = dict(
        data_split=DATA_SPLIT_ID_S65D,
        outer_updates=int(steps),
        opt_f_steps=int(opt_f_steps),
        opt_h_steps=int(opt_h_steps),
        total_optimizer_step_calls=int(opt_f_steps + opt_h_steps),
        bs_per_dom=int(bs_per_dom),
        grad_accum=int(grad_accum),
        effective_roots_per_update=eff_roots,
        total_root_draws=int(steps) * eff_roots,
        n_skipped_nonfinite_steps=int(n_skipped_nonfinite),
        note='NCII runs decoupled opt_f (all steps) and opt_h (from h_warmup=600) on the same shared root draws.',
    )
    ckpt = dict(
        name='ncii_paperspec_h5fix_5k',
        n_params=int(n_params), seed=int(seed), steps=int(steps),
        bs_per_dom=int(bs_per_dom), grad_accum=int(grad_accum), effective_roots_per_update=eff_roots,
        budget_accounting=budget_accounting, stats_sha256=_stats_sha256_s65d(stats),
        best_step=int(best_step), selected_val_mse=float(best_val),
        val_history=val_history, wall_sec=float(wall), state_dict=best_sd, stats=stats,
    )
    RES_S65D.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, RES_S65D / 'edge_bl_ncii_h5fix_s65d.pt')
    return model.eval(), ckpt


def train_spartan_h5fix_s65d(train_data, val_data, stats, device='cuda:0', dense_steps=5000, sparse_steps=5000, bs_per_dom=8, grad_accum=2, seed=6501, eval_every=400):
    """SPARTAN paper-spec with H5 proprioception fix, unified per-domain loss aggregation, and strictly train-only GECO tau."""
    dev = torch.device(device)
    RES_S65D.mkdir(parents=True, exist_ok=True)
    stats_sha = _stats_sha256_s65d(stats)
    eff_roots = int(bs_per_dom * 8 * grad_accum)

    # Stage 1: Auxiliary Dense Reference (strictly validate cache metadata before reuse!)
    dense_p = RES_S65D / 'edge_bl_spartan_dense_ref_h5fix_s65d.pt'
    dense_ck = None
    if dense_p.exists():
        cand = torch.load(dense_p, map_location='cpu', weights_only=False)
        ok_cache = (
            int(cand.get('steps', -1)) == int(dense_steps)
            and 'opt_steps' in cand
            and int(cand.get('bs_per_dom', -1)) == int(bs_per_dom)
            and int(cand.get('grad_accum', -1)) == int(grad_accum)
            and int(cand.get('seed', -1)) == int(seed)
            and str(cand.get('data_split', '')) == DATA_SPLIT_ID_S65D
            and str(cand.get('stats_sha256', '')) == stats_sha
            and str(cand.get('loss_aggregation', '')) == 'per_domain_equal_weight'
            and str(cand.get('geco_tau_source', '')) == 'strictly_train_only_final_step_dense_ref_1step'
        )
        if ok_cache:
            dense_ck = cand
            print(f'[SPARTAN-DenseRef-H5Fix] Verified & loaded {dense_p} (tau_train={dense_ck["tau_fc_train_1step"]:.4f})', flush=True)
        else:
            print(f'[SPARTAN-DenseRef-H5Fix] Cache metadata mismatch in {dense_p}; retraining cleanly.', flush=True)

    if dense_ck is None:
        torch.manual_seed(seed); np.random.seed(seed)
        rng = np.random.default_rng(seed)
        dm = SPARTANPaperSpecH5FixS65D(stats, d_model=512, n_layers=3, n_heads=4, mlp_dim=512, dense_only=True).to(dev)
        opt = torch.optim.Adam(dm.parameters(), lr=1e-4)  # sqrt-scaled for 4x batch (128 vs 32)
        best_v, best_st, vh = 1e18, 0, []
        best_sd = {k: v.detach().cpu().clone() for k, v in dm.state_dict().items()}
        dense_opt_steps, dense_skipped = 0, 0
        t0 = time.monotonic()
        for step in range(1, int(dense_steps) + 1):
            opt.zero_grad(set_to_none=True)
            l_acc = 0.0
            step_ok = True
            for _ga in range(int(grad_accum)):
                b, _ = _sample_balanced_batch_s63(train_data, bs_per_dom, rng, dev, keys=BASELINE_BATCH_KEYS)
                x_c, dx_p, pro_c, dpro_t, a_b, a_nb, dx_t, attr, role, dom_id = _build_all_transitions_with_pro_s65d(b)
                dsd = dm.del_sd[dom_id][:, None, :]
                pdsd = dm.pro_del_sd[dom_id]
                tgt = (dx_t / dsd).clamp(-10.0, 10.0)
                ptgt = (dpro_t / pdsd).clamp(-10.0, 10.0)
                mov = _movable_mask(role).float()
                has_pro = (role[:, 6, 3] > 0.5).float()
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    dx_pred, dpro_pred, _, _, _ = dm.step_block(x_c, dx_p, pro_c, a_b, a_nb, attr, role, dom_id)
                    mse_node = (dx_pred.float() - tgt).pow(2).mean(dim=-1)
                    mse_pro = (dpro_pred.float() - ptgt).pow(2).mean(dim=-1)
                    loss = _compute_spartan_per_domain_dyn_loss_s65d(mse_node, mse_pro, mov, has_pro, dom_id) / float(grad_accum)
                if torch.isfinite(loss):
                    loss.backward()
                    l_acc += float(loss.item())
                else:
                    step_ok = False
            if step_ok:
                gn = torch.nn.utils.clip_grad_norm_(dm.parameters(), 2.0)
                if torch.isfinite(gn):
                    opt.step()
                    dense_opt_steps += 1
                else:
                    dense_skipped += 1
                    opt.zero_grad(set_to_none=True)
            else:
                dense_skipped += 1
                opt.zero_grad(set_to_none=True)
            if step % int(eval_every) == 0 or step == int(dense_steps):
                vm, vpm, _, _ = _eval_val_spartan_h5fix(dm, val_data, dev)
                v1 = _eval_1step_spartan_h5fix(dm, val_data, dev)
                vh.append(dict(step=step, val_mse=vm, val_pro_mse=vpm, val_1step=v1, train_loss=l_acc))
                if math.isfinite(vm) and vm < best_v:
                    best_v, best_st = vm, step
                    best_sd = {k: v.detach().cpu().clone() for k, v in dm.state_dict().items()}
                print(f'[SPARTAN-DenseRef-H5Fix] step={step:4d}/{dense_steps} L={l_acc:.4f} skip={dense_skipped} val_mse={vm:.4f} val_pro={vpm:.4f} (best={best_v:.4f}@{best_st})', flush=True)
        # FIXED P0-4: compute strictly train-only GECO `tau_tr_1s` on the FINAL dense step weights
        # BEFORE loading val-selected `best_sd`, so `val_data` has ZERO direct OR indirect influence on `tau_target`!
        tau_tr_1s = _eval_1step_spartan_h5fix(dm, train_data, dev, max_batches=16)
        dm.load_state_dict(best_sd)
        tau_val_1s = _eval_1step_spartan_h5fix(dm, val_data, dev)
        dense_ck = dict(
            name='spartan_dense_ref_h5fix_5k', n_params=sum(p.numel() for p in dm.parameters()),
            seed=int(seed), steps=int(dense_steps), opt_steps=int(dense_opt_steps), n_skipped_nonfinite=int(dense_skipped),
            best_step=int(best_st), bs_per_dom=int(bs_per_dom), grad_accum=int(grad_accum),
            effective_roots_per_update=eff_roots, data_split=DATA_SPLIT_ID_S65D, stats_sha256=stats_sha,
            loss_aggregation='per_domain_equal_weight',
            geco_tau_source='strictly_train_only_final_step_dense_ref_1step',
            tau_fc_val=float(best_v), tau_fc_val_1step=float(tau_val_1s), tau_fc_train_1step=float(tau_tr_1s),
            val_history=vh, wall_sec=float(time.monotonic() - t0), state_dict=best_sd, stats=stats,
        )
        torch.save(dense_ck, dense_p)

    # Stage 2: Sparse GECO (strictly train-only `tau_target`, unified per-domain equal-weight aggregation!)
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = SPARTANPaperSpecH5FixS65D(stats, d_model=512, n_layers=3, n_heads=4, mlp_dim=512, dense_only=False).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    tau_fc_val = float(dense_ck['tau_fc_val'])
    # FIXED P0-4: strictly train-only GECO constraint target (ZERO val split leakage into training control!)
    tau_target = float(dense_ck['tau_fc_train_1step'])
    val_mse_thresh = 1.05 * tau_fc_val
    lam_geco = 200.0
    ema_dyn = None
    sel_vm, sel_vp, sel_ve, sel_st, sel_sd = 1e18, 1e18, 1.0, 0, None
    min_vm, min_vp, min_ve, min_st = 1e18, 1e18, 1.0, 0
    min_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    vh = []
    sparse_opt_steps, sparse_skipped = 0, 0
    t0 = time.monotonic()

    for step in range(1, int(sparse_steps) + 1):
        opt.zero_grad(set_to_none=True)
        dyn_acc = 0.0
        step_ok = True
        tau_g = max(0.5, 1.0 - 0.5 * (step / float(sparse_steps)))
        for _ga in range(int(grad_accum)):
            b, _ = _sample_balanced_batch_s63(train_data, bs_per_dom, rng, dev, keys=BASELINE_BATCH_KEYS)
            x_c, dx_p, pro_c, dpro_t, a_b, a_nb, dx_t, attr, role, dom_id = _build_all_transitions_with_pro_s65d(b)
            dsd = model.del_sd[dom_id][:, None, :]
            pdsd = model.pro_del_sd[dom_id]
            tgt = (dx_t / dsd).clamp(-10.0, 10.0)
            ptgt = (dpro_t / pdsd).clamp(-10.0, 10.0)
            mov = _movable_mask(role).float()
            has_pro = (role[:, 6, 3] > 0.5).float()
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                dx_pred, dpro_pred, sp_path, _, _ = model.step_block(x_c, dx_p, pro_c, a_b, a_nb, attr, role, dom_id, tau_g=tau_g)
                mse_node = (dx_pred.float() - tgt).pow(2).mean(dim=-1)
                mse_pro = (dpro_pred.float() - ptgt).pow(2).mean(dim=-1)
                loss_dyn = _compute_spartan_per_domain_dyn_loss_s65d(mse_node, mse_pro, mov, has_pro, dom_id)
                loss = ((loss_dyn - tau_target) + sp_path.float() / lam_geco) / float(grad_accum)
            if torch.isfinite(loss) and torch.isfinite(loss_dyn):
                loss.backward()
                dyn_acc += float(loss_dyn.detach().item()) / float(grad_accum)
            else:
                step_ok = False
        if step_ok:
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            if torch.isfinite(gn):
                opt.step()
                sparse_opt_steps += 1
            else:
                step_ok = False
                sparse_skipped += 1
                opt.zero_grad(set_to_none=True)
        else:
            sparse_skipped += 1
            opt.zero_grad(set_to_none=True)

        if step_ok and math.isfinite(dyn_acc):
            ema_dyn = dyn_acc if ema_dyn is None else (0.95 * ema_dyn + 0.05 * dyn_acc)
            if step >= 200 and math.isfinite(ema_dyn):
                geco_exp = float(np.clip(0.08 * (ema_dyn - tau_target), -2.0, 2.0))
                lam_geco = float(np.clip(lam_geco * math.exp(geco_exp), 0.5, 5000.0))

        if step % int(eval_every) == 0 or step == int(sparse_steps):
            vm, vpm, vpath, verate = _eval_val_spartan_h5fix(model, val_data, dev)
            vh.append(dict(step=step, val_mse=vm, val_pro_mse=vpm, val_path_density=vpath, val_edge_rate=verate, lam_geco=lam_geco, ema_dyn=ema_dyn))
            if math.isfinite(vm) and vm < min_vm:
                min_vm, min_vp, min_ve, min_st = vm, vpath, verate, step
                min_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if math.isfinite(vm) and vm <= val_mse_thresh and vpath < sel_vp:
                sel_vm, sel_vp, sel_ve, sel_st = vm, vpath, verate, step
                sel_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f'[SPARTAN-H5Fix] step={step:4d}/{sparse_steps} ema={(ema_dyn or 0.0):.4f}(tau_tr={tau_target:.4f}) lam={lam_geco:.2f} '
                f'skip={sparse_skipped} val_mse={vm:.4f}(thr={val_mse_thresh:.4f}) pro={vpm:.4f} path={vpath:.3f} (sel@{sel_st})',
                flush=True,
            )

    fallback = (sel_sd is None)
    if fallback:
        sel_sd, sel_st, sel_vm, sel_vp, sel_ve = min_sd, min_st, min_vm, min_vp, min_ve
    model.load_state_dict(sel_sd)
    aux_steps = int(dense_ck['steps'])
    assert 'opt_steps' in dense_ck, 'Missing exact opt_steps in dense reference checkpoint!'
    aux_opt_steps = int(dense_ck['opt_steps'])
    budget_accounting = dict(
        data_split=DATA_SPLIT_ID_S65D,
        loss_aggregation='per_domain_equal_weight',
        geco_tau_source='strictly_train_only_final_step_dense_ref_1step',
        sparse_stage_updates=int(sparse_steps),
        sparse_stage_opt_steps=int(sparse_opt_steps),
        sparse_stage_root_draws=int(sparse_steps) * eff_roots,
        auxiliary_dense_ref_updates=aux_steps,
        auxiliary_dense_ref_opt_steps=aux_opt_steps,
        auxiliary_dense_ref_root_draws=aux_steps * eff_roots,
        total_pipeline_updates=int(sparse_steps) + aux_steps,
        total_pipeline_root_draws=(int(sparse_steps) + aux_steps) * eff_roots,
        bs_per_dom=int(bs_per_dom),
        grad_accum=int(grad_accum),
        effective_roots_per_update=eff_roots,
        n_skipped_nonfinite_steps=int(sparse_skipped),
        note='SPARTAN two-stage GECO: Stage 1 dense ref (train-only final-step tau) + Stage 2 sparse model are both transparently accounted.',
    )
    ckpt = dict(
        name='spartan_paperspec_h5fix_5k', n_params=int(n_params), seed=int(seed),
        steps=int(sparse_steps), dense_ref_steps=aux_steps,
        bs_per_dom=int(bs_per_dom), grad_accum=int(grad_accum), effective_roots_per_update=eff_roots,
        budget_accounting=budget_accounting, stats_sha256=stats_sha,
        best_step=int(sel_st), selected_val_mse=float(sel_vm), selected_val_path_density=float(sel_vp),
        selected_val_edge_rate=float(sel_ve), min_val_mse_observed=float(min_vm), min_val_mse_step=int(min_st),
        tau_fc_val=float(tau_fc_val), tau_target=float(tau_target), val_mse_constraint_threshold=float(val_mse_thresh),
        selection_fallback_used=bool(fallback), val_history=vh, wall_sec=float(time.monotonic() - t0),
        state_dict=sel_sd, stats=stats,
    )
    torch.save(ckpt, RES_S65D / 'edge_bl_spartan_h5fix_s65d.pt')
    return model.eval(), ckpt


def train_cjepa_h5fix_s65d(train_data, val_data, stats, device='cuda:0', steps=5000, bs_per_dom=8, grad_accum=2, seed=6501, eval_every=400):
    """Causal-JEPA with autoregressive H5 proprioception fix, 5,000 optimizer updates x 128 roots/update."""
    dev = torch.device(device)
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = StateAdaptedCJEPAH5FixS65D(stats, slot_dim=192, depth=6, heads=8, mlp_dim=768).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(steps), eta_min=2e-5)

    best_val, best_step = 1e18, 0
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    vh = []
    opt_steps, n_skipped_nonfinite = 0, 0
    t0 = time.monotonic()

    for step in range(1, int(steps) + 1):
        opt.zero_grad(set_to_none=True)
        l_acc = 0.0
        step_ok = True
        for _ga in range(int(grad_accum)):
            b, _ = _sample_balanced_batch_s63(train_data, bs_per_dom, rng, dev, keys=BASELINE_BATCH_KEYS)
            B, K, H = b['a_raw_seq'].shape[:3]
            role = b['role'][:, None].expand(B, K, N_SLOTS, 4).reshape(B * K, N_SLOTS, 4)
            attr = _make_attr_vec(b)[:, None].expand(B, K, N_SLOTS, ATTR_DIM).reshape(B * K, N_SLOTS, ATTR_DIM)
            dom_id = b['domain_id'][:, None].expand(B, K).reshape(B * K)
            de = model.dom_emb(dom_id)
            dsd = model.del_sd[dom_id][:, None, :]
            pdsd = model.pro_del_sd[dom_id]
            mov = _movable_mask(role).float()
            has_pro = (role[:, 6, 3] > 0.5).float()

            x_all = torch.cat([b['ent_hist'][:, None].expand(B, K, 3, N_SLOTS, STATE_DIM), b['ent_fut']], dim=2).reshape(B * K, 8, N_SLOTS, STATE_DIM)
            pro_all = torch.cat([b['pro_hist'][:, None].expand(B, K, 3, PRO_DIM), b['pro_fut']], dim=2).reshape(B * K, 8, PRO_DIM)
            ah = b['act_hist_raw'][:, None].expand(B, K, 2, 5, 9).reshape(B * K, 2, ACT_BLK_DIM)
            a_all = torch.cat([torch.zeros_like(ah[:, :1]), ah, b['a_raw_seq'].reshape(B * K, H, ACT_BLK_DIM)], dim=1)
            vs = (b['valid_step_fut'] > 0.5).reshape(B * K, H)

            h_pick = [0, int(rng.integers(1, H))]
            total_loss = 0.0
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                for h in h_pick:
                    vh_m = vs[:, h]
                    if not vh_m.any():
                        continue
                    xh = x_all[vh_m, h:h + 3]
                    ph = pro_all[vh_m, h:h + 3]
                    ah_w = a_all[vh_m, h:h + 3]
                    dx_tgt = ((x_all[vh_m, h + 3] - xh[:, 2]) / dsd[vh_m]).clamp(-10.0, 10.0)
                    dpro_tgt = ((pro_all[vh_m, h + 3] - ph[:, 2]) / pdsd[vh_m]).clamp(-10.0, 10.0)

                    hist_slots = model.encode_frame_slots(xh, ph, ah_w, attr[vh_m], role[vh_m], dom_id[vh_m])
                    fut_act_slot = model.act_enc(torch.cat([a_all[vh_m, h + 3], de[vh_m]], dim=-1))
                    out, masked_idx, _ = model.forward_with_future_action(hist_slots, fut_act_slot, apply_slot_mask=True, return_attention=False)

                    with torch.no_grad():
                        fut_slots_gt = model.encode_frame_slots(
                            x_all[vh_m, h + 3:h + 4], pro_all[vh_m, h + 3:h + 4], a_all[vh_m, h + 3:h + 4],
                            attr[vh_m], role[vh_m], dom_id[vh_m],
                        )[:, 0]
                    l_lat_fut = ((out[:, 3, :N_SLOTS] - fut_slots_gt[:, :N_SLOTS]).pow(2).mean(dim=-1) * mov[vh_m]).sum() / mov[vh_m].sum().clamp_min(1.0)
                    l_lat_pro = ((out[:, 3, N_SLOTS] - fut_slots_gt[:, N_SLOTS]).pow(2).mean(dim=-1) * has_pro[vh_m]).sum() / has_pro[vh_m].sum().clamp_min(1.0)

                    l_lat_mask = 0.0
                    if len(masked_idx) > 0:
                        ent_idx = [int(i) for i in masked_idx if int(i) < N_SLOTS]
                        if ent_idx:
                            valid_m = _node_valid_mask(role[vh_m])[:, ent_idx].float()
                            diff_m = (out[:, 1:3, ent_idx] - hist_slots[:, 1:3, ent_idx].detach()).pow(2).mean(dim=-1)
                            l_lat_mask = (diff_m * valid_m[:, None, :]).sum() / (2.0 * valid_m.sum().clamp_min(1.0))

                    dx_pred = model.entity_dec(out[:, 3, :N_SLOTS])
                    dpro_pred = model.pro_dec(out[:, 3, N_SLOTS])
                    l_state = ((dx_pred - dx_tgt).pow(2).mean(dim=-1) * mov[vh_m]).sum() / mov[vh_m].sum().clamp_min(1.0)
                    l_pro = ((dpro_pred - dpro_tgt).pow(2).mean(dim=-1) * has_pro[vh_m]).sum() / has_pro[vh_m].sum().clamp_min(1.0)
                    total_loss = total_loss + l_state + 0.5 * l_pro + 0.5 * l_lat_fut + 0.25 * l_lat_pro + 0.5 * l_lat_mask
                loss = (total_loss / float(len(h_pick))) / float(grad_accum)
            if torch.isfinite(loss):
                loss.backward()
                l_acc += float(loss.item())
            else:
                step_ok = False
        if step_ok:
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            if torch.isfinite(gn):
                opt.step()
                opt_steps += 1
                sch.step()
            else:
                n_skipped_nonfinite += 1
                opt.zero_grad(set_to_none=True)
        else:
            n_skipped_nonfinite += 1
            opt.zero_grad(set_to_none=True)

        if step % int(eval_every) == 0 or step == int(steps):
            vm, vpm = _eval_val_open_loop_mse_s65d(model, val_data, dev)
            vh.append(dict(step=step, val_mse=vm, val_pro_mse=vpm, train_loss=l_acc))
            if math.isfinite(vm) and (step >= 800 or int(steps) < 800) and vm < best_val:
                best_val, best_step = vm, step
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f'[CJEPA-H5Fix] step={step:4d}/{steps} L={l_acc:.4f} skip={n_skipped_nonfinite} val_mse={vm:.4f} val_pro={vpm:.4f} (best={best_val:.4f}@{best_step})', flush=True)

    model.load_state_dict(best_sd)
    eff_roots = int(bs_per_dom * 8 * grad_accum)
    budget_accounting = dict(
        data_split=DATA_SPLIT_ID_S65D,
        outer_updates=int(steps),
        total_optimizer_step_calls=int(opt_steps),
        bs_per_dom=int(bs_per_dom),
        grad_accum=int(grad_accum),
        effective_roots_per_update=eff_roots,
        total_root_draws=int(steps) * eff_roots,
        n_skipped_nonfinite_steps=int(n_skipped_nonfinite),
    )
    ckpt = dict(
        name='cjepa_h5fix_5k', n_params=int(n_params), seed=int(seed), steps=int(steps),
        bs_per_dom=int(bs_per_dom), grad_accum=int(grad_accum), effective_roots_per_update=eff_roots,
        budget_accounting=budget_accounting, stats_sha256=_stats_sha256_s65d(stats),
        best_step=int(best_step), selected_val_mse=float(best_val),
        val_history=vh, wall_sec=float(time.monotonic() - t0), state_dict=best_sd, stats=stats,
    )
    RES_S65D.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, RES_S65D / 'edge_bl_cjepa_h5fix_s65d.pt')
    return model.eval(), ckpt


@torch.no_grad()
def _predict_h5fix(kind: str, model, split_data: dict, dev: torch.device, bs: int = 64):
    out_map = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        n = len(d['domain_id'])
        poses, pros, edges = [], [], []
        for lo in range(0, n, bs):
            hi = min(n, lo + bs)
            if kind == 'whatif':
                b = {k: v[lo:hi].to(dev) for k, v in d.items() if k != 'gt_contact_fut'}
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    res = model.forward_batch(b, gate_soft=0.25)
                poses.append(res['pose'].float().cpu())
                pros.append(res['proprio'].float().cpu())
                edges.append(res['e_prob'].float().cpu())
            else:
                b = {k: d[k][lo:hi].to(dev) for k in BASELINE_BATCH_KEYS}
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    if kind == 'cjepa_mask_cf':
                        res = model.rollout_open_loop(b, compute_mask_cf=True)
                        e_t = res['edge_mask_cf']
                    elif kind == 'cjepa_attn':
                        res = model.rollout_open_loop(b, compute_mask_cf=False)
                        e_t = res['edge']
                    elif kind == 'ncii_direct':
                        res = model.rollout_open_loop(b)
                        e_t = res['edge_direct_null']
                    elif kind == 'spartan_hard':
                        res = model.rollout_open_loop(b)
                        e_t = res['edge_hard']
                    else:
                        res = model.rollout_open_loop(b)
                        e_t = res['edge']
                poses.append(res['pose'].float().cpu())
                pros.append(res['proprio'].float().cpu())
                edges.append(e_t.float().cpu())
        out_map[dom] = dict(pose=torch.cat(poses, dim=0), proprio=torch.cat(pros, dim=0), edge=torch.cat(edges, dim=0))
    return out_map


def _verify_ckpt_budget_accounting_s65d(kind: str, ck: dict) -> dict:
    """Strictly cross-verify checkpoint budget identities before reporting in final JSON (closes P0-1)."""
    ba = ck['budget_accounting']
    eff = int(ba['bs_per_dom']) * 8 * int(ba['grad_accum'])
    assert int(ba['effective_roots_per_update']) == eff == int(ck['effective_roots_per_update']), (
        f'{kind}: effective_roots_per_update mismatch'
    )
    assert int(ba['bs_per_dom']) == int(ck['bs_per_dom']) and int(ba['grad_accum']) == int(ck['grad_accum'])
    if kind == 'ncii':
        assert int(ba['outer_updates']) == int(ck['steps'])
        assert int(ba['total_optimizer_step_calls']) == int(ba['opt_f_steps']) + int(ba['opt_h_steps'])
        assert int(ba['total_root_draws']) == int(ba['outer_updates']) * eff
    elif kind == 'spartan':
        assert int(ba['sparse_stage_updates']) == int(ck['steps'])
        assert int(ba['auxiliary_dense_ref_updates']) == int(ck['dense_ref_steps'])
        assert int(ba['total_pipeline_updates']) == int(ba['sparse_stage_updates']) + int(ba['auxiliary_dense_ref_updates'])
        assert int(ba['sparse_stage_root_draws']) == int(ba['sparse_stage_updates']) * eff
        assert int(ba['auxiliary_dense_ref_root_draws']) == int(ba['auxiliary_dense_ref_updates']) * eff
        assert int(ba['total_pipeline_root_draws']) == int(ba['total_pipeline_updates']) * eff
        assert str(ba['geco_tau_source']) == 'strictly_train_only_final_step_dense_ref_1step'
        assert str(ba['loss_aggregation']) == 'per_domain_equal_weight'
    elif kind == 'cjepa':
        assert int(ba['outer_updates']) == int(ck['steps'])
        assert int(ba['total_root_draws']) == int(ba['outer_updates']) * eff
    else:
        raise ValueError(kind)
    return ba


def _audit_proprio_tracking(preds: dict, test_data: dict) -> dict:
    """Verify H1 & H5 proprioception Disp/Eff R2 and confirm `pro_cur` genuinely updates on JOINTLY VALID H1/H5 branches!"""
    per_dom = {}
    for dom in OFFICIAL_DOMAINS_S54:
        dt = test_data[dom]
        if float(dt['role'][0, 6, 3].item()) < 0.5:
            continue
        pr = preds[dom]['proprio']       # (N, 3, 5, 24)
        gt = dt['pro_fut'].float()       # (N, 3, 5, 24)
        p0 = dt['pro_hist'][:, 2:3].float()  # (N, 1, 24)
        vs = (dt['valid_step_fut'] > 0.5)
        dom_d = {}
        v_h15 = vs[:, :, 0] & vs[:, :, 4]
        h5_minus_h1 = float((pr[:, :, 4] - pr[:, :, 0])[v_h15].abs().max().item()) if v_h15.any() else 0.0
        for hi, ht in ((0, 'H1'), (4, 'H5')):
            vh = vs[:, :, hi]
            dp_p = (pr[:, :, hi] - p0)[vh]
            dp_t = (gt[:, :, hi] - p0)[vh]
            eff_p, eff_t = [], []
            for ba, bb in ((0, 1), (0, 2), (1, 2)):
                vp = vs[:, ba, hi] & vs[:, bb, hi]
                eff_p.append((pr[:, ba, hi] - pr[:, bb, hi])[vp])
                eff_t.append((gt[:, ba, hi] - gt[:, bb, hi])[vp])
            dom_d[ht] = dict(
                proprio_disp_r2=float(_r2_flat(dp_p, dp_t)),
                proprio_eff_r2=float(_r2_flat(torch.cat(eff_p, dim=0), torch.cat(eff_t, dim=0))),
                max_abs_delta_from_root=float(dp_p.abs().max().item()) if dp_p.numel() > 0 else 0.0,
            )
        dom_d['max_abs_delta_h5_minus_h1'] = h5_minus_h1
        dom_d['proprio_updates_h1_to_h5'] = bool(h5_minus_h1 > 1e-3)
        per_dom[dom] = dom_d
    summary = {}
    for ht in ('H1', 'H5'):
        summary[ht] = dict(
            proprio_disp_r2=float(np.mean([v[ht]['proprio_disp_r2'] for v in per_dom.values()])),
            proprio_eff_r2=float(np.mean([v[ht]['proprio_eff_r2'] for v in per_dom.values()])),
            min_max_delta_from_root=float(min(v[ht]['max_abs_delta_from_root'] for v in per_dom.values())),
            proprio_not_frozen_vs_root=bool(min(v[ht]['max_abs_delta_from_root'] for v in per_dom.values()) > 1e-3),
        )
    summary['min_max_delta_h5_minus_h1'] = float(min(v['max_abs_delta_h5_minus_h1'] for v in per_dom.values()))
    summary['proprio_updates_across_h1_to_h5'] = bool(all(v['proprio_updates_h1_to_h5'] for v in per_dom.values()))
    return dict(summary=summary, per_domain=per_dom)


def evaluate_all_h5fix_s65d(device: str = 'cuda:0', allow_partial: bool = False):
    dev = torch.device(device)
    val_data = load_split_all8_s65('val')
    test_data = load_split_all8_s65('test')

    results, meta, pro_audit, budget_by_model = {}, {}, {}, {}

    # Read-only Main `ab_v92_no_inv`
    wm, _, wck = load_model_s65('ab_v92_no_inv', dev)
    inv_p = sum(p.numel() for n, p in wm.named_parameters() if 'inv_act_head' in n)
    w_eff = int(wck['bs_per_dom']) * 8 * int(wck['grad_accum'])
    budget_by_model['whatif_v92_no_inv'] = dict(
        outer_updates=int(wck['steps']),
        total_optimizer_step_calls=int(wck['steps']),
        effective_roots_per_update=w_eff,
        total_root_draws=int(wck['steps']) * w_eff,
    )
    meta['whatif_v92_no_inv'] = dict(
        n_params_active=int(wck['n_params'] - inv_p), best_step=int(wck['best_step']),
        steps=int(wck['steps']), budget_accounting=budget_by_model['whatif_v92_no_inv'],
    )
    vp = _predict_h5fix('whatif', wm, val_data, dev)
    tp = _predict_h5fix('whatif', wm, test_data, dev)
    results['whatif_v92_no_inv'] = evaluate_edge_method('whatif_v92_no_inv', vp, tp, val_data, test_data)
    pro_audit['whatif_v92_no_inv'] = _audit_proprio_tracking(tp, test_data)

    # NCII H5-Fixed
    p_n = RES_S65D / 'edge_bl_ncii_h5fix_s65d.pt'
    if not p_n.exists():
        if not allow_partial:
            raise FileNotFoundError(f'Missing required checkpoint: {p_n}')
    else:
        ck = torch.load(p_n, map_location='cpu', weights_only=False)
        m = NCIIPaperSpecH5FixS65D(ck['stats'], hidden=512).to(dev)
        m.load_state_dict(ck['state_dict'], strict=True); m.eval()
        meta['ncii_h5fix_5k'] = {k: v for k, v in ck.items() if k not in ('state_dict', 'stats')}
        budget_by_model['ncii_h5fix_5k'] = _verify_ckpt_budget_accounting_s65d('ncii', ck)
        vp = _predict_h5fix('ncii', m, val_data, dev)
        tp = _predict_h5fix('ncii', m, test_data, dev)
        results['ncii_h5fix_5k'] = evaluate_edge_method('ncii_h5fix_5k', vp, tp, val_data, test_data)
        pro_audit['ncii_h5fix_5k'] = _audit_proprio_tracking(tp, test_data)

        vp_d = _predict_h5fix('ncii_direct', m, val_data, dev)
        tp_d = _predict_h5fix('ncii_direct', m, test_data, dev)
        results['ncii_h5fix_5k_direct_null'] = evaluate_edge_method('ncii_h5fix_5k_direct_null', vp_d, tp_d, val_data, test_data)

    # SPARTAN H5-Fixed
    p_s = RES_S65D / 'edge_bl_spartan_h5fix_s65d.pt'
    if not p_s.exists():
        if not allow_partial:
            raise FileNotFoundError(f'Missing required checkpoint: {p_s}')
    else:
        ck = torch.load(p_s, map_location='cpu', weights_only=False)
        m = SPARTANPaperSpecH5FixS65D(ck['stats'], d_model=512, n_layers=3, n_heads=4, mlp_dim=512, dense_only=False).to(dev)
        m.load_state_dict(ck['state_dict'], strict=True); m.eval()
        meta['spartan_h5fix_5k'] = {k: v for k, v in ck.items() if k not in ('state_dict', 'stats')}
        budget_by_model['spartan_h5fix_5k'] = _verify_ckpt_budget_accounting_s65d('spartan', ck)
        vp = _predict_h5fix('spartan', m, val_data, dev)
        tp = _predict_h5fix('spartan', m, test_data, dev)
        results['spartan_h5fix_5k'] = evaluate_edge_method('spartan_h5fix_5k', vp, tp, val_data, test_data)
        pro_audit['spartan_h5fix_5k'] = _audit_proprio_tracking(tp, test_data)

        vp_h = _predict_h5fix('spartan_hard', m, val_data, dev)
        tp_h = _predict_h5fix('spartan_hard', m, test_data, dev)
        results['spartan_h5fix_5k_hard'] = evaluate_edge_method('spartan_h5fix_5k_hard', vp_h, tp_h, val_data, test_data, include_hard_ge1=True)

    # C-JEPA H5-Fixed
    p_c = RES_S65D / 'edge_bl_cjepa_h5fix_s65d.pt'
    if not p_c.exists():
        if not allow_partial:
            raise FileNotFoundError(f'Missing required checkpoint: {p_c}')
    else:
        ck = torch.load(p_c, map_location='cpu', weights_only=False)
        m = StateAdaptedCJEPAH5FixS65D(ck['stats'], slot_dim=192, depth=6, heads=8, mlp_dim=768).to(dev)
        m.load_state_dict(ck['state_dict'], strict=True); m.eval()
        meta['cjepa_h5fix_5k'] = {k: v for k, v in ck.items() if k not in ('state_dict', 'stats')}
        budget_by_model['cjepa_h5fix_5k'] = _verify_ckpt_budget_accounting_s65d('cjepa', ck)
        vp = _predict_h5fix('cjepa_attn', m, val_data, dev)
        tp = _predict_h5fix('cjepa_attn', m, test_data, dev)
        results['cjepa_h5fix_5k_attn'] = evaluate_edge_method('cjepa_h5fix_5k_attn', vp, tp, val_data, test_data)
        pro_audit['cjepa_h5fix_5k'] = _audit_proprio_tracking(tp, test_data)

        vp_cf = _predict_h5fix('cjepa_mask_cf', m, val_data, dev)
        tp_cf = _predict_h5fix('cjepa_mask_cf', m, test_data, dev)
        results['cjepa_h5fix_5k_mask_cf'] = evaluate_edge_method('cjepa_h5fix_5k_mask_cf', vp_cf, tp_cf, val_data, test_data)

    out = dict(
        protocol=dict(
            dataset='Stage 65 frozen 8-way-disjoint splits (2,048 test roots across 8 domains)',
            h5_fix='Autoregressive proprioception prediction & update across h=0..4 in NCII, SPARTAN, and Causal-JEPA',
            per_model_budget_accounting=budget_by_model,
            main_model_untouched=True,
        ),
        meta=meta,
        proprio_tracking_audit=pro_audit,
        results=results,
    )
    out_p = RES_S65D / 'graph_edge_baselines_h5fix_s65d.json'
    dump_strict_json(out_p, out)
    print(f'[SAVED-STRICT-JSON] {out_p}', flush=True)
    return out


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train', 'eval'])
    ap.add_argument('--model', default='ncii', choices=['ncii', 'spartan', 'cjepa'])
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--allow-partial', action='store_true')
    args = ap.parse_args()

    if args.cmd == 'eval':
        evaluate_all_h5fix_s65d(device=args.device, allow_partial=args.allow_partial)
        return

    train_data = load_split_all8_s65('train')
    val_data = load_split_all8_s65('val')
    stats = fit_train_stats_with_pro_delta_s65d(train_data)
    if args.model == 'ncii':
        train_ncii_h5fix_s65d(train_data, val_data, stats, device=args.device, steps=args.steps, seed=args.seed)
    elif args.model == 'spartan':
        train_spartan_h5fix_s65d(train_data, val_data, stats, device=args.device, dense_steps=args.steps, sparse_steps=args.steps, seed=args.seed)
    elif args.model == 'cjepa':
        train_cjepa_h5fix_s65d(train_data, val_data, stats, device=args.device, steps=args.steps, seed=args.seed)


if __name__ == '__main__':
    main()
