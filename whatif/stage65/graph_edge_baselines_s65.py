"""Stage 65c Graph-Edge Contact Prediction Baselines (2025-2026 Top Venues) on Frozen Stage 65 Splits.

Evaluates zero-label entity-interaction / local-causal-graph baselines from 2025-2026 top venues against
Stage 65 `WhatIf-v9.2 (w/o L_inv)` (`ab_v92_no_inv`) and `WhatIf-v9.2 (+L_inv)` (`whatif_v92_main`):

  1. NCII (ICLR 2025): Chuck, Feng, Qi, Shi, Agarwal, Zhang, Niekum,
     "Null Counterfactual Factor Interactions for Goal-Conditioned Reinforcement Learning",
     ICLR 2025 (arXiv:2505.03172).
     - Provenance: Paper-guided state-space adaptation of Sec. 4.1 (Eqs. 2-4), App. D (simulated
       passive nulling + capped rare-interaction reweighting), and App. G.1 (masked PointNet
       dynamics + PointNet interaction classifier h_phi), adapted to 18D standardized Stage 65
       states with kinematic-channel NLL + MSE anchor, variance floor 0.02 (vs. 1e-3 in NCII
       Table 5), and lr=3e-4 (vs. 1e-4). Official OpenReview supplementary zip (id=2uPZ4aX1VV) is
       gated by an anti-bot challenge and no standalone public GitHub repository exists.
  2. SPARTAN (NeurIPS 2025): Lei, Scholkopf, Posner,
     "SPARTAN: A Sparse Transformer World Model Attending to What Matters",
     NeurIPS 2025 (arXiv:2411.06890).
     - Provenance: Paper-guided state-space adaptation of Sec. 3.1 (Eqs. 3-5: 3-layer
       Gumbel-Bernoulli Sparse Transformer + multi-layer path matrix A_bar), using soft evaluation
       gates, a mixed log-path + direct-gate sparsity penalty, GECO target 1.06x step-600 sparse
       EMA (vs. fully connected reference in App. A.2), and Eq. 7-style sparsest-within-8%-val-MSE
       checkpoint selection. No official public GitHub repository exists.
  3. Causal-JEPA / C-JEPA (ICML 2026): Nam, Le Lidec, Maes, LeCun, Balestriero,
     "Causal-JEPA: Learning World Models through Object-Level Latent Interventions",
     ICML 2026 (arXiv:2602.11389).
     - Provenance: Official `NonCausalTransformer` and `MaskedSlot_AP_Predictor` vendored verbatim
       from `https://github.com/galilai-group/cjepa/blob/main/src/cjepa_predictor.py`
       (`cjepa_official_predictor.py`), wrapped with Stage 65 slot projections, custom action
       conditioning, decoded-state loss, direct unmasked predictor self-attention extraction
       (`cjepa_attn`, distinct from masked `attention_probing()`), and object-level slot-masking
       counterfactual intervention shift (`cjepa_mask_cf`).

Strict Fairness & Anti-Leakage Protocol:
  - Identical frozen Stage 65 8-way-disjoint datasets (`data/stage65/*_{train,val,test}.pt`),
    single seed `6501`, balanced 8-domain batches, ZERO contact labels during training or model
    selection (NCII & Causal-JEPA select by min val MSE; SPARTAN selects the sparsest checkpoint
    within +8% of min val MSE, with min-val-MSE step 1200 also disclosed in JSON/paper).
  - Evaluates exact same undirected simulator contact matrix `gt_contact_fut` over H1 and H5 open-loop
    rollouts across all 2,048 held-out test roots (8 domains x 256 roots x K=3 branches).
  - Reports AUROC, AP, and val-calibrated F1 (decision threshold calibrated strictly on disjoint `val`
    split per domain, zero test peeking), per-domain and 8-domain macro average, plus symmetrized
    `max(EE->OBJ, OBJ->EE)` verification, OBJ<->OBJ contacts on multi-object domains, sibling branch
    rewiring accuracy, and zero-label actuation orientation.
  - Scientific caveat explicitly stored in output JSON: symmetric simulator contact ground truth
    evaluates undirected contact existence and CANNOT by itself prove directed causal ground truth.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.train_and_eval_s63 import (
    _binary_ap,
    _binary_auroc,
    _r2_flat,
    _sample_balanced_batch_s63,
)
from whatif.stage65.cjepa_official_predictor import MaskedSlot_AP_Predictor
from whatif.stage65.collect_official_s65 import RES_S65
from whatif.stage65.train_and_eval_s65 import load_model_s65, load_split_all8_s65

N_SLOTS = 7
STATE_DIM = 18
PRO_DIM = 24
ACT_BLK_DIM = 45   # 5 substeps x 9D raw action
ATTR_DIM = 18      # role(4) + parts(12) + part_mask(2)
N_DOMAINS = 8

BASELINE_BATCH_KEYS = (
    'ent_hist', 'pro_hist', 'act_hist_raw', 'hist_valid',
    'a_raw_seq', 'a_node_seq', 'ent_fut', 'pro_fut', 'valid_step_fut',
    'role', 'parts', 'part_mask', 'domain_id',
)
ACT_NODE_BLK_DIM = 50  # 5 substeps x 10D node-routed action (strictly zero on OBJ/STATIC)


def fit_train_stats_s65(train_data: dict):
    """Fit per-domain entity state & delta standardization stats strictly on `train` split."""
    ent_mu = torch.zeros(N_DOMAINS, STATE_DIM)
    ent_sd = torch.ones(N_DOMAINS, STATE_DIM)
    del_sd = torch.ones(N_DOMAINS, STATE_DIM)
    pro_mu = torch.zeros(N_DOMAINS, PRO_DIM)
    pro_sd = torch.ones(N_DOMAINS, PRO_DIM)

    for di, dom in enumerate(OFFICIAL_DOMAINS_S54):
        d = train_data[dom]
        valid = (d['role'][0].sum(-1) > 0.5)   # (7,)
        x_hist = d['ent_hist'][:, :, valid]    # (N, 3, V, 18)
        ent_mu[di] = x_hist.reshape(-1, STATE_DIM).mean(0)
        ent_sd[di] = x_hist.reshape(-1, STATE_DIM).std(0).clamp_min(0.05)

        x_prev = torch.cat([d['ent_hist'][:, 2:3, None].expand(-1, 3, 1, -1, -1), d['ent_fut'][:, :, :-1]], dim=2)
        dx = d['ent_fut'] - x_prev             # (N, 3, 5, 7, 18)
        vs = (d['valid_step_fut'] > 0.5)
        dx_v = dx[vs][:, valid].reshape(-1, STATE_DIM)
        del_sd[di] = dx_v.std(0).clamp_min(0.02)

        ph = d['pro_hist'].reshape(-1, PRO_DIM)
        pro_mu[di] = ph.mean(0)
        pro_sd[di] = ph.std(0).clamp_min(0.05)

    return dict(ent_mu=ent_mu, ent_sd=ent_sd, del_sd=del_sd, pro_mu=pro_mu, pro_sd=pro_sd)


def _node_valid_mask(role: torch.Tensor) -> torch.Tensor:
    return role.sum(dim=-1) > 0.5  # (B, 7)


def _movable_mask(role: torch.Tensor) -> torch.Tensor:
    return (role[..., 0] > 0.5) | (role[..., 1] > 0.5)  # OBJ or EE


def _make_attr_vec(batch: dict) -> torch.Tensor:
    return torch.cat([batch['role'], batch['parts'].flatten(-2), batch['part_mask']], dim=-1)  # (B, 7, 18)


def _best_val_f1_threshold(scores: np.ndarray, labels: np.ndarray):
    """Calibrate binary F1 threshold strictly on validation split (zero test peeking)."""
    y = (labels > 0.5).astype(np.int32)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        return 0.5, 0.0
    qs = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 99)))
    best_f1, best_th = -1.0, float(qs[len(qs) // 2])
    for th in qs:
        pred = (scores >= th).astype(np.int32)
        tp = int((pred & y).sum())
        fp = int((pred & (1 - y)).sum())
        fn = int(((1 - pred) & y).sum())
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return best_th, float(best_f1)


def _binary_f1_prec_rec(scores: np.ndarray, labels: np.ndarray, threshold: float):
    y = (labels > 0.5).astype(np.int32)
    pred = (scores >= threshold).astype(np.int32)
    tp = int((pred & y).sum())
    fp = int((pred & (1 - y)).sum())
    fn = int(((1 - pred) & y).sum())
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    return float(f1), float(prec), float(rec)


# ═══════════════════════════════════════════════════════════════════════════════════════════════
# Baseline 1: NCII (ICLR 2025, Chuck et al., arXiv:2505.03172)
# ═══════════════════════════════════════════════════════════════════════════════════════════════

class NCIIPointNetS65(nn.Module):
    """Faithful paper-spec state-space adaptation of NCII (ICLR 2025, Sec. 4.1 Eqs. 2-4, App. D & G.1)."""

    def __init__(self, stats: dict, hidden: int = 384, dom_dim: int = 16):
        super().__init__()
        self.hidden = int(hidden)
        for k, v in stats.items():
            self.register_buffer(k, v.clone())
        self.dom_emb = nn.Embedding(N_DOMAINS, dom_dim)
        # Per-node features: x_norm(18) + dx_prev_norm(18) + attr(18) + a_node(50, 0 on OBJ) + pro_if_pro(24) + dom(16) = 144
        node_in = STATE_DIM + STATE_DIM + ATTR_DIM + ACT_NODE_BLK_DIM + PRO_DIM + dom_dim
        act_in = ACT_BLK_DIM + dom_dim

        # Forward dynamics masked PointNet f_theta (App. G.1 + Fig. 8 action-conditioned factor embeddings)
        self.f_node_enc = nn.Sequential(nn.Linear(node_in, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1))
        self.f_act_enc = nn.Sequential(nn.Linear(act_in, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1))
        self.f_pair = nn.Sequential(
            nn.Linear(2 * hidden + 6, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
        )
        self.f_out = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, 2 * STATE_DIM),
        )

        # Interaction classifier PointNet h_phi(s, a) (Eq. 4, App. G.1)
        self.h_node_enc = nn.Sequential(nn.Linear(node_in, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1))
        self.h_act_enc = nn.Sequential(nn.Linear(act_in, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1))
        self.h_pair = nn.Sequential(
            nn.Linear(3 * hidden + 6, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
        )
        self.h_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.LeakyReLU(0.1),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.constant_(self.h_head[-1].bias, -1.5)

    def _build_inputs(self, x_cur, dx_prev, pro_cur, a_blk, a_node_blk, attr, role, dom_id):
        # x_cur: (M, 7, 18), dx_prev: (M, 7, 18), pro_cur: (M, 24), a_blk: (M, 45), a_node_blk: (M, 7, 50)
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
        de = self.dom_emb(dom_id)  # (M, dom_dim)
        # Strictly zero action on passive OBJ/STATIC slots so passive self-model cannot cheat on EE actions
        is_ee = (role[..., 1:2] > 0.5).float()
        a_node_masked = a_node_blk * is_ee
        node_feat = torch.cat([x_n, dx_n, attr, a_node_masked, pro_node, de[:, None, :].expand(-1, N_SLOTS, -1)], dim=-1)
        act_feat = torch.cat([a_blk, de], dim=-1)
        # Relative 3D pos & vel between source j (0..6) and target i (0..6); zeros for action source 7
        rel_p = x_n[:, None, :, :3] - x_n[:, :, None, :3]  # (M, 7, 7, 3) p_j - p_i
        rel_v = x_n[:, None, :, 9:12] - x_n[:, :, None, 9:12]
        rel_pv = F.pad(torch.cat([rel_p, rel_v], dim=-1), (0, 0, 0, 1))  # (M, 7, 8, 6)
        return node_feat, act_feat, rel_pv

    def forward_pair_embed(self, node_feat, act_feat, rel_pv):
        own = self.f_node_enc(node_feat)                  # (M, 7, H)
        act = self.f_act_enc(act_feat)[:, None, :]        # (M, 1, H)
        src = torch.cat([own, act], dim=1)                # (M, 8, H)
        pair_in = torch.cat([
            own[:, :, None, :].expand(-1, N_SLOTS, N_SLOTS + 1, -1),
            src[:, None, :, :].expand(-1, N_SLOTS, N_SLOTS + 1, -1),
            rel_pv,
        ], dim=-1)
        pair = self.f_pair(pair_in)                       # (M, 7, 8, H)
        return own, pair

    def predict_dist(self, own, pair, mask_ij):
        pooled = pair.masked_fill(~mask_ij[..., None], -1e4).amax(dim=2)  # (M, 7, H)
        mu, raw_v = self.f_out(torch.cat([own, pooled], dim=-1)).chunk(2, dim=-1)
        # Clamp variance floor to 0.02 so static/constant channels cannot dominate NLL via log(var) -> -inf
        var = F.softplus(raw_v).clamp(0.02, 4.0)
        return mu, var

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
        pair = self.h_pair(pair_in)                       # (M, 7, 8, H)
        return self.h_head(pair)[..., 0]                  # (M, 7 target i, 8 source j)

    @staticmethod
    def diag_gaussian_nll(mu, var, target):
        # Evaluate Gaussian NLL over kinematic channels (pos 0:3 + rot 3:9 + lin_vel 9:12)
        idx_kin = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        d = (target[..., idx_kin] - mu[..., idx_kin])
        v = var[..., idx_kin]
        return 0.5 * (d.square() / v + v.log()).sum(dim=-1)  # (M, 7)

    @torch.no_grad()
    def rollout_open_loop(self, batch: dict):
        """Autoregressive open-loop H=5 rollout returning predicted poses and directed edge scores e[..., i, j] (j->i)."""
        B, K, H = batch['a_raw_seq'].shape[:3]
        role = batch['role'][:, None].expand(B, K, N_SLOTS, 4).reshape(B * K, N_SLOTS, 4)
        attr = _make_attr_vec(batch)[:, None].expand(B, K, N_SLOTS, ATTR_DIM).reshape(B * K, N_SLOTS, ATTR_DIM)
        dom_id = batch['domain_id'][:, None].expand(B, K).reshape(B * K)
        valid_n = _node_valid_mask(role)
        valid_src = F.pad(valid_n, (0, 1), value=True)
        mask_full = valid_src[:, None, :].expand(B * K, N_SLOTS, N_SLOTS + 1)
        mov = _movable_mask(role)[..., None].float()
        dsd = self.del_sd[dom_id][:, None, :]

        x_cur = batch['ent_hist'][:, 2:3].expand(B, K, N_SLOTS, STATE_DIM).reshape(B * K, N_SLOTS, STATE_DIM).clone()
        x_prev = batch['ent_hist'][:, 1:2].expand(B, K, N_SLOTS, STATE_DIM).reshape(B * K, N_SLOTS, STATE_DIM)
        hv1 = batch['hist_valid'][:, 1:2].expand(B, K).reshape(B * K, 1, 1)
        dx_prev = (x_cur - x_prev) * hv1
        pro_cur = batch['pro_hist'][:, 2:3].expand(B, K, PRO_DIM).reshape(B * K, PRO_DIM).clone()
        a_seq = batch['a_raw_seq'].reshape(B * K, H, ACT_BLK_DIM)
        a_node_seq = batch['a_node_seq'].permute(0, 1, 2, 4, 3, 5).reshape(B * K, H, N_SLOTS, ACT_NODE_BLK_DIM)

        poses, edges, edges_direct = [], [], []
        self_e = F.pad(torch.eye(N_SLOTS, device=x_cur.device, dtype=torch.bool), (0, 1, 0, 0))[None]
        for h in range(H):
            nf, af, rpv = self._build_inputs(x_cur, dx_prev, pro_cur, a_seq[:, h], a_node_seq[:, h], attr, role, dom_id)
            e_prob = self.interaction_logits(nf, af, rpv)[:, :, :N_SLOTS].sigmoid()
            own, pair = self.forward_pair_embed(nf, af, rpv)
            mu, _ = self.predict_dist(own, pair, mask_full)
            # Also compute exact prospective direct null-counterfactual shift ||mu_full - mu_null(j)|| on 3D pos
            p_m = pair.masked_fill(~mask_full[..., None], -1e4)
            t2v, t2i = p_m.topk(2, dim=2)
            j_g = torch.arange(N_SLOTS + 1, device=x_cur.device)[None, None, :, None]
            om = torch.where(t2i[:, :, 0:1, :] == j_g, t2v[:, :, 1:2, :], t2v[:, :, 0:1, :])
            om = torch.where(self_e[..., None], t2v[:, :, 0:1, :], om)
            oe = own[:, :, None, :].expand(B * K, N_SLOTS, N_SLOTS + 1, self.hidden)
            mu_n, _ = self.f_out(torch.cat([oe, om], dim=-1)).chunk(2, dim=-1)
            dir_cf = (mu[:, :, None, :3] - mu_n[:, :, :N_SLOTS, :3]).pow(2).sum(dim=-1).sqrt()

            dx_pred = (mu * dsd) * mov
            x_next = x_cur + dx_pred
            poses.append(x_next.reshape(B, K, N_SLOTS, STATE_DIM))
            edges.append(e_prob.reshape(B, K, N_SLOTS, N_SLOTS))
            edges_direct.append(dir_cf.reshape(B, K, N_SLOTS, N_SLOTS))
            dx_prev = dx_pred
            x_cur = x_next
        return dict(pose=torch.stack(poses, dim=2), edge=torch.stack(edges, dim=2), edge_direct_null=torch.stack(edges_direct, dim=2))


# ═══════════════════════════════════════════════════════════════════════════════════════════════
# Baseline 2: SPARTAN (NeurIPS 2025, Lei, Scholkopf, Posner, arXiv:2411.06890)
# ═══════════════════════════════════════════════════════════════════════════════════════════════

class SparseAttentionBlockSPARTAN(nn.Module):
    """Single SPARTAN layer (Sec. 3.1 Eqs. 3-4): Gumbel-Bernoulli hard-attention adjacency + masked SDPA + MLP."""

    def __init__(self, d_model: int = 256, n_heads: int = 4, mlp_dim: int = 512):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        # Dedicated gate query/key for clean local causal graph sampling A_ij ~ Bern(sigma(q_i^T k_j / sqrt(d)))
        self.qg_proj = nn.Linear(d_model, d_model // 2)
        self.kg_proj = nn.Linear(d_model, d_model // 2)
        # Initialize gates open (+1.5 -> sigmoid ~0.82) per SPARTAN App. A.2 so Gumbel gradients flow from step 1
        self.gate_bias = nn.Parameter(torch.tensor(1.5))

        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_dim), nn.GELU(),
            nn.Linear(mlp_dim, mlp_dim), nn.GELU(),
            nn.Linear(mlp_dim, d_model),
        )

    def forward(self, x, valid_tok, tau_g: float = 0.5, dense_warmup: bool = False):
        # x: (M, T, D), valid_tok: (M, T) bool
        M, T, D = x.shape
        xn = self.ln1(x)
        qg = self.qg_proj(xn)
        kg = self.kg_proj(xn)
        logits = torch.matmul(qg, kg.transpose(-1, -2)) / math.sqrt(D // 2) + self.gate_bias  # (M, T, T) [i, j] = j->i
        pair_valid = valid_tok[:, :, None] & valid_tok[:, None, :]
        eye = torch.eye(T, device=x.device, dtype=torch.bool)[None]
        off_valid = pair_valid & (~eye)

        prob = torch.sigmoid(logits) * off_valid.float()
        if dense_warmup:
            adj = off_valid.float()
        elif self.training:
            # Straight-through Gumbel-Sigmoid (Eq. 3 differentiable Bernoulli sampling)
            u = torch.rand_like(logits).clamp(1e-5, 1.0 - 1e-5)
            gumbel = torch.log(u) - torch.log(1.0 - u)
            y_soft = torch.sigmoid((logits + gumbel) / tau_g) * off_valid.float()
            y_hard = (y_soft > 0.5).float()
            adj = y_hard - y_soft.detach() + y_soft
        else:
            adj = prob

        # Eq. 4: masked scaled dot-product attention over A_ij (self-connection handled by residual + I)
        q = self.q_proj(xn).reshape(M, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(xn).reshape(M, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(xn).reshape(M, T, self.n_heads, self.d_head).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_head)  # (M, H, T, T)
        # Mask out inactive edges smoothly via multiplicative weights A_ij (exact Eq. 4)
        scores = scores.masked_fill(~pair_valid[:, None, :, :], -1e4)
        exp_s = torch.exp(scores - scores.amax(dim=-1, keepdim=True)) * adj[:, None, :, :]
        denom = exp_s.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        w_attn = exp_s / denom
        h = torch.matmul(w_attn, v).transpose(1, 2).reshape(M, T, D)
        h = self.out_proj(h)
        x = x + h
        x = x + self.mlp(self.ln2(x))
        return x, adj, prob


class SPARTANWorldModelS65(nn.Module):
    """Faithful paper-spec state-space adaptation of SPARTAN (NeurIPS 2025, Sec. 3.1 Eqs. 3-5, App. A.2 Eqs. 7-8)."""

    def __init__(self, stats: dict, d_model: int = 256, n_layers: int = 3, n_heads: int = 4, mlp_dim: int = 512, dom_dim: int = 16):
        super().__init__()
        for k, v in stats.items():
            self.register_buffer(k, v.clone())
        self.dom_emb = nn.Embedding(N_DOMAINS, dom_dim)
        node_in = STATE_DIM + STATE_DIM + ATTR_DIM + ACT_NODE_BLK_DIM + PRO_DIM + dom_dim
        act_in = ACT_BLK_DIM + dom_dim
        self.node_enc = nn.Sequential(nn.Linear(node_in, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.act_enc = nn.Sequential(nn.Linear(act_in, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.layers = nn.ModuleList([SparseAttentionBlockSPARTAN(d_model, n_heads, mlp_dim) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.delta_head = nn.Linear(d_model, STATE_DIM)

    def step_block(self, x_cur, dx_prev, pro_cur, a_blk, a_node_blk, attr, role, dom_id, tau_g: float = 0.5, dense_warmup: bool = False):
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
        tok = torch.cat([self.node_enc(node_feat), self.act_enc(act_feat)[:, None, :]], dim=1)  # (M, 8, D)
        valid_tok = F.pad(_node_valid_mask(role), (0, 1), value=True)

        eye = torch.eye(N_SLOTS + 1, device=x_cur.device, dtype=x_cur.dtype)[None]
        path_hard = eye.expand(x_cur.size(0), -1, -1)
        path_prob = eye.expand(x_cur.size(0), -1, -1)
        layer_probs = []
        for layer in self.layers:
            tok, adj, prob = layer(tok, valid_tok, tau_g=tau_g, dense_warmup=dense_warmup)
            # Eq. 5: multi-layer path matrix A_bar = (A^L + I)...(A^1 + I)
            path_hard = torch.bmm(adj + eye, path_hard)
            path_prob = torch.bmm(prob + eye, path_prob)
            layer_probs.append(prob[:, :N_SLOTS, :N_SLOTS])

        dx_norm_pred = self.delta_head(self.out_norm(tok[:, :N_SLOTS]))
        eye7 = torch.eye(N_SLOTS, device=x_cur.device, dtype=torch.bool)[None]
        # Non-saturating monotone path strength log(1 + A_bar_off) (exact O(1) gradient everywhere) + direct layer probs
        p_path_log = torch.log1p(path_prob[:, :N_SLOTS, :N_SLOTS].clamp_min(0.0)).masked_fill(eye7, 0.0)
        p_layer_mean = torch.stack(layer_probs, dim=0).mean(dim=0).masked_fill(eye7, 0.0)
        return dx_norm_pred, p_path_log, p_layer_mean

    @torch.no_grad()
    def rollout_open_loop(self, batch: dict):
        B, K, H = batch['a_raw_seq'].shape[:3]
        role = batch['role'][:, None].expand(B, K, N_SLOTS, 4).reshape(B * K, N_SLOTS, 4)
        attr = _make_attr_vec(batch)[:, None].expand(B, K, N_SLOTS, ATTR_DIM).reshape(B * K, N_SLOTS, ATTR_DIM)
        dom_id = batch['domain_id'][:, None].expand(B, K).reshape(B * K)
        mov = _movable_mask(role)[..., None].float()
        dsd = self.del_sd[dom_id][:, None, :]

        x_cur = batch['ent_hist'][:, 2:3].expand(B, K, N_SLOTS, STATE_DIM).reshape(B * K, N_SLOTS, STATE_DIM).clone()
        x_prev = batch['ent_hist'][:, 1:2].expand(B, K, N_SLOTS, STATE_DIM).reshape(B * K, N_SLOTS, STATE_DIM)
        hv1 = batch['hist_valid'][:, 1:2].expand(B, K).reshape(B * K, 1, 1)
        dx_prev = (x_cur - x_prev) * hv1
        pro_cur = batch['pro_hist'][:, 2:3].expand(B, K, PRO_DIM).reshape(B * K, PRO_DIM).clone()
        a_seq = batch['a_raw_seq'].reshape(B * K, H, ACT_BLK_DIM)
        a_node_seq = batch['a_node_seq'].permute(0, 1, 2, 4, 3, 5).reshape(B * K, H, N_SLOTS, ACT_NODE_BLK_DIM)

        poses, edges = [], []
        for h in range(H):
            dx_n, p_off, _ = self.step_block(x_cur, dx_prev, pro_cur, a_seq[:, h], a_node_seq[:, h], attr, role, dom_id, dense_warmup=False)
            dx_pred = (dx_n * dsd) * mov
            x_next = x_cur + dx_pred
            poses.append(x_next.reshape(B, K, N_SLOTS, STATE_DIM))
            edges.append(p_off.reshape(B, K, N_SLOTS, N_SLOTS))
            dx_prev = dx_pred
            x_cur = x_next
        return dict(pose=torch.stack(poses, dim=2), edge=torch.stack(edges, dim=2))


# ═══════════════════════════════════════════════════════════════════════════════════════════════
# Baseline 3: Causal-JEPA / C-JEPA (ICML 2026, Nam et al., arXiv:2602.11389)
# Uses OFFICIAL `MaskedSlot_AP_Predictor` from `https://github.com/galilai-group/cjepa`
# ═══════════════════════════════════════════════════════════════════════════════════════════════

class StateAdaptedCJEPAS65(nn.Module):
    """Official Causal-JEPA `MaskedSlot_AP_Predictor` adapted to Stage 65 native entity/proprio/action slots."""

    def __init__(self, stats: dict, slot_dim: int = 192, depth: int = 6, heads: int = 8, mlp_dim: int = 768, dom_dim: int = 16):
        super().__init__()
        self.slot_dim = int(slot_dim)
        self.num_slots = N_SLOTS + 2  # 7 entity slots + proprio slot (7) + action slot (8)
        for k, v in stats.items():
            self.register_buffer(k, v.clone())
        self.dom_emb = nn.Embedding(N_DOMAINS, dom_dim)

        # State-space slot encoders (replacing visual SAVi/VideoSAUR slot extractors)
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

        # Official `MaskedSlot_AP_Predictor` from galilai-group/cjepa/src/cjepa_predictor.py
        self.predictor = MaskedSlot_AP_Predictor(
            num_slots=self.num_slots,
            slot_dim=slot_dim,
            history_frames=3,
            pred_frames=1,
            num_masked_slots=2,
            seed=6501,
            depth=depth,
            heads=heads,
            dim_head=slot_dim // heads,
            mlp_dim=mlp_dim,
            dropout=0.05,
            future_action_conditioning=True,
        )

    def encode_frame_slots(self, x_seq, pro_seq, act_seq, attr, role, dom_id):
        # x_seq: (M, T, 7, 18), pro_seq: (M, T, 24), act_seq: (M, T, 45)
        M, T = x_seq.shape[:2]
        mu = self.ent_mu[dom_id][:, None, None, :]
        sd = self.ent_sd[dom_id][:, None, None, :]
        pmu = self.pro_mu[dom_id][:, None, :]
        psd = self.pro_sd[dom_id][:, None, :]
        de = self.dom_emb(dom_id)  # (M, dom_dim)

        x_n = ((x_seq - mu) / sd).clamp(-10.0, 10.0)
        attr_t = attr[:, None, :, :].expand(M, T, N_SLOTS, ATTR_DIM)
        de_n = de[:, None, None, :].expand(M, T, N_SLOTS, -1)
        valid_n = _node_valid_mask(role)[:, None, :, None].float()
        e_slots = self.entity_enc(torch.cat([x_n, attr_t, de_n], dim=-1)) * valid_n  # (M, T, 7, D)

        pro_n = ((pro_seq - pmu) / psd).clamp(-10.0, 10.0)
        de_t = de[:, None, :].expand(M, T, -1)
        p_slot = self.pro_enc(torch.cat([pro_n, de_t], dim=-1))[:, :, None, :]       # (M, T, 1, D)
        a_slot = self.act_enc(torch.cat([act_seq, de_t], dim=-1))[:, :, None, :]     # (M, T, 1, D)
        return torch.cat([e_slots, p_slot, a_slot], dim=2)                           # (M, T, 9, D)

    def forward_with_future_action(self, hist_slots, fut_act_slot, apply_slot_mask: bool, return_attention: bool = False):
        """Run official `MaskedSlot_AP_Predictor` with candidate future action placed in the future action slot."""
        M, T_hist, S, D = hist_slots.shape
        T_total = T_hist + 1
        pred = self.predictor

        if apply_slot_mask:
            # Sample random mask seed per step (fixing official single-seed batch limitation while keeping exact API)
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

        # Action conditioning: place candidate block action into future action slot (index S-1 = 8)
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
        """Autoregressive H=5 rollout extracting BOTH official attention_probing scores and slot-masking CF shifts."""
        B, K, H = batch['a_raw_seq'].shape[:3]
        dev = batch['ent_hist'].device
        role = batch['role'][:, None].expand(B, K, N_SLOTS, 4).reshape(B * K, N_SLOTS, 4)
        attr = _make_attr_vec(batch)[:, None].expand(B, K, N_SLOTS, ATTR_DIM).reshape(B * K, N_SLOTS, ATTR_DIM)
        dom_id = batch['domain_id'][:, None].expand(B, K).reshape(B * K)
        mov = _movable_mask(role)[..., None].float()
        dsd = self.del_sd[dom_id][:, None, :]
        de = self.dom_emb(dom_id)

        x_hist = batch['ent_hist'][:, None].expand(B, K, 3, N_SLOTS, STATE_DIM).reshape(B * K, 3, N_SLOTS, STATE_DIM).clone()
        pro_hist = batch['pro_hist'][:, None].expand(B, K, 3, PRO_DIM).reshape(B * K, 3, PRO_DIM).clone()
        ah = batch['act_hist_raw'][:, None].expand(B, K, 2, 5, 9).reshape(B * K, 2, ACT_BLK_DIM)
        a_hist = torch.cat([torch.zeros_like(ah[:, :1]), ah], dim=1)  # (BK, 3, 45)
        a_fut = batch['a_raw_seq'].reshape(B * K, H, ACT_BLK_DIM)

        poses, edges_attn_last, edges_attn_mean, edges_mask_cf = [], [], [], []
        S = self.num_slots
        T_tot = 4

        for h in range(H):
            hist_slots = self.encode_frame_slots(x_hist, pro_hist, a_hist, attr, role, dom_id)
            fut_act_slot = self.act_enc(torch.cat([a_fut[:, h], de], dim=-1))
            out, _, attn_list = self.forward_with_future_action(
                hist_slots, fut_act_slot, apply_slot_mask=False, return_attention=True,
            )
            fut_ent_slots = out[:, 3, :N_SLOTS, :]
            dx_pred = (self.entity_dec(fut_ent_slots) * dsd) * mov
            x_next = x_hist[:, 2] + dx_pred
            poses.append(x_next.reshape(B, K, N_SLOTS, STATE_DIM))

            # Official attention probing (cjepa_predictor.py attention_probing):
            # attn[b, t_q=3 (future), s_q=i (target), t_k=0..2 (history), s_k=j (source)]
            attn_last = attn_list[-1].reshape(B * K, T_tot, S, T_tot, S)
            # Sum attention paid by future slot i to source slot j across history frames 0..2 (and current t=2)
            a_ij_last = attn_last[:, 3, :N_SLOTS, :3, :N_SLOTS].sum(dim=2)  # (BK, 7, 7) [i, j] = j->i
            edges_attn_last.append(a_ij_last.reshape(B, K, N_SLOTS, N_SLOTS))

            attn_all = torch.stack([al.reshape(B * K, T_tot, S, T_tot, S) for al in attn_list], dim=0).mean(dim=0)
            a_ij_mean = attn_all[:, 3, :N_SLOTS, :3, :N_SLOTS].sum(dim=2)
            edges_attn_mean.append(a_ij_mean.reshape(B, K, N_SLOTS, N_SLOTS))

            # Object-level latent masking counterfactual shift (only at H1 and H5 to keep eval fast)
            if compute_mask_cf and h in (0, H - 1):
                cf_mat = torch.zeros(B * K, N_SLOTS, N_SLOTS, device=dev)
                # Intervene by replacing source slot j at t=1,2 with mask_token + anchor query
                anchors = hist_slots[:, 0, :, :]
                aq = self.predictor.id_projector(anchors)
                for j in range(N_SLOTS):
                    hs_m = hist_slots.clone()
                    hs_m[:, 1:, j, :] = self.predictor.mask_token[:, 0, :] + aq[:, j:j + 1, :]
                    out_m, _, _ = self.forward_with_future_action(
                        hs_m, fut_act_slot, apply_slot_mask=False, return_attention=False,
                    )
                    dx_m = (self.entity_dec(out_m[:, 3, :N_SLOTS, :]) * dsd) * mov
                    # L2 shift on standardized entity position+vel of target i when source j is masked
                    shift_i = ((dx_pred - dx_m) / dsd).pow(2).mean(dim=-1).sqrt()  # (BK, 7)
                    cf_mat[:, :, j] = shift_i
                edges_mask_cf.append(cf_mat.reshape(B, K, N_SLOTS, N_SLOTS))
            else:
                edges_mask_cf.append(torch.zeros(B, K, N_SLOTS, N_SLOTS, device=dev))

            # Shift history window forward by 1 block
            x_hist = torch.cat([x_hist[:, 1:], x_next[:, None]], dim=1)
            pro_hist = torch.cat([pro_hist[:, 1:], pro_hist[:, 2:3]], dim=1)
            a_hist = torch.cat([a_hist[:, 1:], a_fut[:, h:h + 1]], dim=1)

        return dict(
            pose=torch.stack(poses, dim=2),
            edge=torch.stack(edges_attn_last, dim=2),
            edge_attn_mean=torch.stack(edges_attn_mean, dim=2),
            edge_mask_cf=torch.stack(edges_mask_cf, dim=2),
        )


# ═══════════════════════════════════════════════════════════════════════════════════════════════
# Unified Training Loops (Zero Contact Labels; Best Checkpoint Selected Strictly on Val Dynamics)
# ═══════════════════════════════════════════════════════════════════════════════════════════════

def _build_all_transitions(batch: dict):
    """Extract all valid block transitions (M = B*K*H) with ground-truth history deltas."""
    B, K, H = batch['a_raw_seq'].shape[:3]
    ent_h2 = batch['ent_hist'][:, 2:3, None].expand(B, K, 1, N_SLOTS, STATE_DIM)
    ent_h1 = batch['ent_hist'][:, 1:2, None].expand(B, K, 1, N_SLOTS, STATE_DIM)
    hv1 = batch['hist_valid'][:, 1:2, None, None, None].expand(B, K, 1, 1, 1)

    x_cur = torch.cat([ent_h2, batch['ent_fut'][:, :, :-1]], dim=2)     # (B, K, H, 7, 18)
    x_prev = torch.cat([ent_h1, ent_h2, batch['ent_fut'][:, :, :-2]], dim=2)
    dx_prev = x_cur - x_prev
    dx_prev[:, :, :1] = dx_prev[:, :, :1] * hv1
    dx_tgt = batch['ent_fut'] - x_cur                                   # (B, K, H, 7, 18)

    pro_h2 = batch['pro_hist'][:, 2:3, None].expand(B, K, 1, PRO_DIM)
    pro_cur = torch.cat([pro_h2, batch['pro_fut'][:, :, :-1]], dim=2)   # (B, K, H, 24)
    a_blk = batch['a_raw_seq'].reshape(B, K, H, ACT_BLK_DIM)
    a_node_blk = batch['a_node_seq'].permute(0, 1, 2, 4, 3, 5).reshape(B, K, H, N_SLOTS, ACT_NODE_BLK_DIM)

    role = batch['role'][:, None, None].expand(B, K, H, N_SLOTS, 4)
    attr = _make_attr_vec(batch)[:, None, None].expand(B, K, H, N_SLOTS, ATTR_DIM)
    dom_id = batch['domain_id'][:, None, None].expand(B, K, H)
    vs = (batch['valid_step_fut'] > 0.5)                                # (B, K, H)

    return (
        x_cur[vs], dx_prev[vs], pro_cur[vs], a_blk[vs], a_node_blk[vs],
        dx_tgt[vs], attr[vs], role[vs], dom_id[vs],
    )


def _eval_val_dynamics_mse(model, val_data: dict, dev: torch.device, bs: int = 64):
    """Evaluate open-loop H1+H5 passive+movable standardized MSE strictly on `val` (zero contact labels)."""
    model.eval()
    mses = []
    with torch.no_grad():
        for dom in OFFICIAL_DOMAINS_S54:
            d = val_data[dom]
            n = len(d['domain_id'])
            sq_sum, cnt = 0.0, 0
            for lo in range(0, n, bs):
                b = {k: d[k][lo:lo + bs].to(dev) for k in BASELINE_BATCH_KEYS}
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    if isinstance(model, StateAdaptedCJEPAS65):
                        out = model.rollout_open_loop(b, compute_mask_cf=False)
                    else:
                        out = model.rollout_open_loop(b)
                pred = out['pose'].float()
                gt = b['ent_fut'].float()
                vs = (b['valid_step_fut'] > 0.5)
                mov = _movable_mask(b['role'])[:, None, None, :] & vs[:, :, :, None]
                diff = (pred - gt)[mov][:, :3]
                sq_sum += float(diff.pow(2).sum().item())
                cnt += int(diff.numel())
            mses.append(sq_sum / max(1, cnt))
    model.train()
    return float(np.mean(mses))


def train_ncii_s65(train_data, val_data, stats, device='cuda:0', steps=3000, seed=6501):
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = NCIIPointNetS65(stats, hidden=384).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    f_params = [*model.dom_emb.parameters(), *model.f_node_enc.parameters(), *model.f_act_enc.parameters(),
                *model.f_pair.parameters(), *model.f_out.parameters()]
    h_params = [*model.h_node_enc.parameters(), *model.h_act_enc.parameters(),
                *model.h_pair.parameters(), *model.h_head.parameters()]
    opt_f = torch.optim.AdamW(f_params, lr=3e-4, weight_decay=1e-4)
    opt_h = torch.optim.AdamW(h_params, lr=3e-4, weight_decay=1e-4)
    sch_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=steps, eta_min=2e-5)
    sch_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, T_max=max(1, steps - 600), eta_min=2e-5)

    self_edges = F.pad(torch.eye(N_SLOTS, device=dev, dtype=torch.bool), (0, 1, 0, 0))[None]  # (1, 7, 8)
    best_val, best_step, best_sd = 1e18, 0, None
    t0 = time.monotonic()

    for step in range(1, steps + 1):
        b, _ = _sample_balanced_batch_s63(train_data, 4, rng, dev, keys=BASELINE_BATCH_KEYS)
        x_c, dx_p, pro_c, a_b, a_nb, dx_t, attr, role, dom_id = _build_all_transitions(b)
        M = x_c.size(0)
        dsd = model.del_sd[dom_id][:, None, :]
        tgt = (dx_t / dsd).clamp(-10.0, 10.0)
        mov = _movable_mask(role).float()                  # (M, 7)
        valid_n = _node_valid_mask(role)                   # (M, 7)
        valid_src = F.pad(valid_n, (0, 1), value=True)     # (M, 8)
        mask_full = valid_src[:, None, :].expand(M, N_SLOTS, N_SLOTS + 1)
        mask_self = self_edges.expand(M, N_SLOTS, N_SLOTS + 1)

        nf, af, rpv = model._build_inputs(x_c, dx_p, pro_c, a_b, a_nb, attr, role, dom_id)
        own, pair = model.forward_pair_embed(nf, af, rpv)
        mu_full, var_full = model.predict_dist(own, pair, mask_full)
        mu_pass, var_pass = model.predict_dist(own, pair, mask_self)

        nll_full = model.diag_gaussian_nll(mu_full, var_full, tgt)
        nll_pass = model.diag_gaussian_nll(mu_pass, var_pass, tgt)
        mse_full = (mu_full - tgt).pow(2).mean(dim=-1)
        denom_m = mov.sum().clamp_min(1.0)
        loss_f = ((nll_full + 0.5 * nll_pass + 2.0 * mse_full) * mov).sum() / denom_m

        # App. D simulated nulling + Sec. 4.1 iterative masking via h_phi
        with torch.no_grad():
            med_pass = nll_pass[mov > 0.5].median()
            null_ok = (nll_pass <= med_pass)[:, :, None]   # (M, 7, 1)
            drop = (torch.rand(M, N_SLOTS, N_SLOTS + 1, device=dev) < 0.25)
            keep = mask_full & ((~(drop & null_ok)) | mask_self)
            if step >= 600:
                learned = mask_full & ((model.interaction_logits(nf, af, rpv) >= 0.0) | mask_self)
                keep = torch.where(null_ok, keep, learned)
        mu_m, var_m = model.predict_dist(own, pair, keep)
        nll_m = model.diag_gaussian_nll(mu_m, var_m, tgt)
        loss_f = loss_f + 0.5 * (nll_m * mov).sum() / denom_m

        opt_f.zero_grad(set_to_none=True)
        loss_f.backward()
        torch.nn.utils.clip_grad_norm_(f_params, 2.0)
        opt_f.step()
        sch_f.step()

        h_loss_val, pos_rate_val = 0.0, 0.0
        if step >= 600:
            # Exact O(1) top-2 leave-one-out null counterfactual NLL test (Eq. 3, Table 5 eps_null=1.0)
            with torch.no_grad():
                nf_d, af_d, rpv_d = model._build_inputs(x_c, dx_p, pro_c, a_b, a_nb, attr, role, dom_id)
                own_d, pair_d = model.forward_pair_embed(nf_d, af_d, rpv_d)
                p_masked = pair_d.masked_fill(~mask_full[..., None], -1e4)
                top2_val, top2_idx = p_masked.topk(2, dim=2)  # (M, 7, 2, H)
                mu_f0, var_f0 = model.f_out(torch.cat([own_d, top2_val[:, :, 0]], dim=-1)).chunk(2, dim=-1)
                var_f0 = F.softplus(var_f0).clamp(0.02, 4.0)
                nll_f0 = model.diag_gaussian_nll(mu_f0, var_f0, tgt)  # (M, 7)

                j_grid = torch.arange(N_SLOTS + 1, device=dev)[None, None, :, None]
                is_arg = (top2_idx[:, :, 0:1, :] == j_grid)  # (M, 7, 8, H)
                omitted = torch.where(is_arg, top2_val[:, :, 1:2, :], top2_val[:, :, 0:1, :])
                omitted = torch.where(mask_self[..., None], top2_val[:, :, 0:1, :], omitted)
                own_exp = own_d[:, :, None, :].expand(M, N_SLOTS, N_SLOTS + 1, model.hidden)
                mu_null, var_null = model.f_out(torch.cat([own_exp, omitted], dim=-1)).chunk(2, dim=-1)
                var_null = F.softplus(var_null).clamp(0.02, 4.0)
                nll_null = model.diag_gaussian_nll(mu_null, var_null, tgt[:, :, None, :])  # (M, 7, 8)
                delta_nll = nll_null - nll_f0[:, :, None]
                pseudo = (delta_nll > 1.0).float()  # exact NCII Table 5 eps_null = 1.0

            logits_h = model.interaction_logits(nf_d.detach(), af_d.detach(), rpv_d.detach())
            edge_mask = (mask_full & (~mask_self)) * mov[:, :, None]
            pos_rate = (pseudo * edge_mask).sum() / edge_mask.sum().clamp_min(1.0)
            pos_rate_val = float(pos_rate.item())
            # App. D rare-interaction reweighting (capped cleanly at 5.0)
            pw = ((1.0 - pos_rate) / pos_rate.clamp_min(0.02)).clamp(1.0, 5.0)
            bce = F.binary_cross_entropy_with_logits(logits_h, pseudo, pos_weight=pw, reduction='none')
            loss_h = (bce * edge_mask).sum() / edge_mask.sum().clamp_min(1.0)
            opt_h.zero_grad(set_to_none=True)
            loss_h.backward()
            torch.nn.utils.clip_grad_norm_(h_params, 2.0)
            opt_h.step()
            sch_h.step()
            h_loss_val = float(loss_h.item())

        if step % 300 == 0 or step == steps:
            vmse = _eval_val_dynamics_mse(model, val_data, dev)
            # Only allow checkpoint selection after h_phi has trained (>= 1200 steps)
            if step >= 1200 and vmse < best_val:
                best_val, best_step = vmse, step
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f'[NCII-ICLR25] step={step:4d}/{steps} f_loss={loss_f.item():.3f} '
                f'h_loss={h_loss_val:.3f} null_pos={pos_rate_val:.3f} val_mse={vmse:.4f} (best={best_val:.4f}@{best_step})',
                flush=True,
            )

    model.load_state_dict(best_sd)
    wall = time.monotonic() - t0
    ckpt = dict(
        name='ncii_iclr25', n_params=int(n_params), seed=int(seed), steps=int(steps),
        best_step=int(best_step), best_val_mse=float(best_val), wall_sec=float(wall),
        state_dict=best_sd, stats=stats,
    )
    torch.save(ckpt, RES_S65 / 'edge_bl_ncii_s65.pt')
    return model.eval(), ckpt


def train_spartan_s65(train_data, val_data, stats, device='cuda:0', steps=3000, seed=6501):
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = SPARTANWorldModelS65(stats, d_model=256, n_layers=3, n_heads=4, mlp_dim=512).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-5)

    # App. A.2 exact smooth GECO Lagrangian relaxation: start with high lambda (tiny sparsity penalty)
    # and Gumbel gates active from step 1; once dynamics converge, GECO smoothly decreases lambda to prune edges.
    lam_geco = 100.0
    ema_dyn = None
    tau_target = None
    best_val, best_sp, best_step, best_sd = 1e18, 1e18, 0, None
    min_val_seen = 1e18
    t0 = time.monotonic()

    for step in range(1, steps + 1):
        b, _ = _sample_balanced_batch_s63(train_data, 4, rng, dev, keys=BASELINE_BATCH_KEYS)
        x_c, dx_p, pro_c, a_b, a_nb, dx_t, attr, role, dom_id = _build_all_transitions(b)
        dsd = model.del_sd[dom_id][:, None, :]
        tgt = (dx_t / dsd).clamp(-10.0, 10.0)
        mov = _movable_mask(role).float()  # (M, 7)
        valid_n = _node_valid_mask(role)
        off_valid = valid_n[:, :, None] & valid_n[:, None, :] & (~torch.eye(N_SLOTS, device=dev, dtype=torch.bool)[None])

        tau_g = max(0.5, 1.2 - 0.7 * (step / steps))
        dx_pred, p_path_log, p_layer = model.step_block(x_c, dx_p, pro_c, a_b, a_nb, attr, role, dom_id, tau_g=tau_g, dense_warmup=False)

        mse_node = (dx_pred - tgt).pow(2).mean(dim=-1)
        loss_dyn = (mse_node * mov).sum() / mov.sum().clamp_min(1.0)
        # Non-saturating sparsity over both path connectivity log(1 + A_bar) and direct layer gates
        sp_path = ((0.5 * p_path_log + 0.5 * p_layer) * off_valid.float()).sum() / off_valid.float().sum().clamp_min(1.0)

        dyn_val = float(loss_dyn.detach().item())
        ema_dyn = dyn_val if ema_dyn is None else (0.95 * ema_dyn + 0.05 * dyn_val)
        if step == 600:
            tau_target = ema_dyn * 1.06  # exact App. A.2: target = converged dense error (+6% margin)

        if step < 600:
            loss = loss_dyn + sp_path / lam_geco
        else:
            loss = loss_dyn + sp_path / lam_geco
            lam_geco = float(np.clip(lam_geco * math.exp(0.04 * (ema_dyn - tau_target)), 1.5, 200.0))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sch.step()

        if step % 300 == 0 or step == steps:
            vmse = _eval_val_dynamics_mse(model, val_data, dev)
            min_val_seen = min(min_val_seen, vmse)
            sp_v = float(sp_path.detach().item())
            # Exact SPARTAN Eq. 7 val selection (zero contact labels): sparsest model within +8% of best val MSE
            if step >= 1200 and vmse <= min_val_seen * 1.08 and sp_v < best_sp:
                best_val, best_sp, best_step = vmse, sp_v, step
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f'[SPARTAN-NIPS25] step={step:4d}/{steps} dyn={dyn_val:.4f} sp_path={sp_v:.3f} '
                f'lam={lam_geco:.2f} val_mse={vmse:.4f} (sel={best_val:.4f}/sp={best_sp:.3f}@{best_step})',
                flush=True,
            )

    if best_sd is None:
        best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_step = steps
        best_val = vmse

    model.load_state_dict(best_sd)
    wall = time.monotonic() - t0
    ckpt = dict(
        name='spartan_neurips25', n_params=int(n_params), seed=int(seed), steps=int(steps),
        best_step=int(best_step), best_val_mse=float(best_val), tau_target=float(tau_target),
        final_lam_geco=float(lam_geco), wall_sec=float(wall), state_dict=best_sd, stats=stats,
    )
    torch.save(ckpt, RES_S65 / 'edge_bl_spartan_s65.pt')
    return model.eval(), ckpt


def train_cjepa_s65(train_data, val_data, stats, device='cuda:0', steps=3000, seed=6501):
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = StateAdaptedCJEPAS65(stats, slot_dim=192, depth=6, heads=8, mlp_dim=768).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)

    best_val, best_step, best_sd = 1e18, 0, None
    t0 = time.monotonic()

    for step in range(1, steps + 1):
        b, _ = _sample_balanced_batch_s63(train_data, 4, rng, dev, keys=BASELINE_BATCH_KEYS)
        B, K, H = b['a_raw_seq'].shape[:3]
        # Build sliding 3-frame history + 1-frame future windows across h=0..4 for all branches
        role = b['role'][:, None].expand(B, K, N_SLOTS, 4).reshape(B * K, N_SLOTS, 4)
        attr = _make_attr_vec(b)[:, None].expand(B, K, N_SLOTS, ATTR_DIM).reshape(B * K, N_SLOTS, ATTR_DIM)
        dom_id = b['domain_id'][:, None].expand(B, K).reshape(B * K)
        de = model.dom_emb(dom_id)
        dsd = model.del_sd[dom_id][:, None, :]
        mov = _movable_mask(role).float()

        x_all = torch.cat([
            b['ent_hist'][:, None].expand(B, K, 3, N_SLOTS, STATE_DIM),
            b['ent_fut'],
        ], dim=2).reshape(B * K, 8, N_SLOTS, STATE_DIM)
        pro_all = torch.cat([
            b['pro_hist'][:, None].expand(B, K, 3, PRO_DIM),
            b['pro_fut'],
        ], dim=2).reshape(B * K, 8, PRO_DIM)
        ah = b['act_hist_raw'][:, None].expand(B, K, 2, 5, 9).reshape(B * K, 2, ACT_BLK_DIM)
        a_all = torch.cat([
            torch.zeros_like(ah[:, :1]), ah, b['a_raw_seq'].reshape(B * K, H, ACT_BLK_DIM),
        ], dim=1)  # (BK, 8, 45)
        vs = (b['valid_step_fut'] > 0.5).reshape(B * K, H)

        # Sample 2 random horizons per step (h=0 always + 1 random h in 1..4) for fast clean convergence
        h_pick = [0, int(rng.integers(1, H))]
        total_loss = 0.0
        for h in h_pick:
            vh = vs[:, h]
            if not vh.any():
                continue
            xh = x_all[vh, h:h + 3]
            ph = pro_all[vh, h:h + 3]
            ah_w = a_all[vh, h:h + 3]
            x_tgt = x_all[vh, h + 3]
            dx_tgt = ((x_tgt - xh[:, 2]) / dsd[vh]).clamp(-10.0, 10.0)

            hist_slots = model.encode_frame_slots(xh, ph, ah_w, attr[vh], role[vh], dom_id[vh])
            fut_act_slot = model.act_enc(torch.cat([a_all[vh, h + 3], de[vh]], dim=-1))

            # Causal-JEPA object-level latent masking (num_masked_slots=2)
            out, masked_idx, _ = model.forward_with_future_action(
                hist_slots, fut_act_slot, apply_slot_mask=True, return_attention=False,
            )
            # 1) Latent JEPA reconstruction on masked history slots + future target slots (stop-grad target)
            with torch.no_grad():
                fut_slots_gt = model.encode_frame_slots(
                    x_all[vh, h + 3:h + 4], pro_all[vh, h + 3:h + 4], a_all[vh, h + 3:h + 4],
                    attr[vh], role[vh], dom_id[vh],
                )[:, 0, :N_SLOTS]
            l_lat_fut = (out[:, 3, :N_SLOTS] - fut_slots_gt).pow(2).mean(dim=-1)
            l_lat_fut = (l_lat_fut * mov[vh]).sum() / mov[vh].sum().clamp_min(1.0)

            l_lat_mask = 0.0
            if len(masked_idx) > 0:
                valid_m = _node_valid_mask(role[vh])[:, masked_idx].float()
                diff_m = (out[:, 1:3, masked_idx] - hist_slots[:, 1:3, masked_idx].detach()).pow(2).mean(dim=-1)
                l_lat_mask = (diff_m * valid_m[:, None, :]).sum() / (2.0 * valid_m.sum().clamp_min(1.0))

            # 2) Decoded state delta loss (to keep physical state rollout sharp for H1..H5 open-loop)
            dx_pred = model.entity_dec(out[:, 3, :N_SLOTS])
            l_state = ((dx_pred - dx_tgt).pow(2).mean(dim=-1) * mov[vh]).sum() / mov[vh].sum().clamp_min(1.0)
            total_loss = total_loss + l_state + 0.5 * l_lat_fut + 0.5 * l_lat_mask

        loss = total_loss / len(h_pick)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sch.step()

        if step % 300 == 0 or step == steps:
            vmse = _eval_val_dynamics_mse(model, val_data, dev)
            if step >= 900 and vmse < best_val:
                best_val, best_step = vmse, step
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f'[CJEPA-ICML26] step={step:4d}/{steps} loss={loss.item():.4f} '
                f'val_mse={vmse:.4f} (best={best_val:.4f}@{best_step})',
                flush=True,
            )

    model.load_state_dict(best_sd)
    wall = time.monotonic() - t0
    ckpt = dict(
        name='cjepa_icml26', n_params=int(n_params), seed=int(seed), steps=int(steps),
        best_step=int(best_step), best_val_mse=float(best_val), wall_sec=float(wall),
        state_dict=best_sd, stats=stats,
    )
    torch.save(ckpt, RES_S65 / 'edge_bl_cjepa_s65.pt')
    return model.eval(), ckpt


# ═══════════════════════════════════════════════════════════════════════════════════════════════
# Unified Evaluation of All Methods on Exact Same Stage 65 Val/Test Contact GT & Horizons
# ═══════════════════════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def _predict_edges_and_poses(kind: str, model, split_data: dict, dev: torch.device, bs: int = 64):
    """Return per-domain dicts with `pose` (N,3,5,7,18) and `edge` (N,3,5,7,7) [i, j] = j->i."""
    out_map = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = split_data[dom]
        n = len(d['domain_id'])
        poses, edges, edges_aux = [], [], []
        for lo in range(0, n, bs):
            hi = min(n, lo + bs)
            if kind.startswith('whatif'):
                b = {k: v[lo:hi].to(dev) for k, v in d.items() if k != 'gt_contact_fut'}
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    res = model.forward_batch(b, gate_soft=0.25)
                poses.append(res['pose'].float().cpu())
                edges.append(res['e_prob'].float().cpu())
            elif kind == 'cjepa_mask_cf':
                b = {k: d[k][lo:hi].to(dev) for k in BASELINE_BATCH_KEYS}
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    res = model.rollout_open_loop(b, compute_mask_cf=True)
                poses.append(res['pose'].float().cpu())
                edges.append(res['edge_mask_cf'].float().cpu())
                edges_aux.append(res['edge'].float().cpu())
            elif kind == 'cjepa_attn':
                b = {k: d[k][lo:hi].to(dev) for k in BASELINE_BATCH_KEYS}
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    res = model.rollout_open_loop(b, compute_mask_cf=False)
                poses.append(res['pose'].float().cpu())
                edges.append(res['edge'].float().cpu())
                edges_aux.append(res['edge_attn_mean'].float().cpu())
            elif kind == 'ncii_direct':
                b = {k: d[k][lo:hi].to(dev) for k in BASELINE_BATCH_KEYS}
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    res = model.rollout_open_loop(b)
                poses.append(res['pose'].float().cpu())
                edges.append(res['edge_direct_null'].float().cpu())
            else:
                b = {k: d[k][lo:hi].to(dev) for k in BASELINE_BATCH_KEYS}
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    res = model.rollout_open_loop(b)
                poses.append(res['pose'].float().cpu())
                edges.append(res['edge'].float().cpu())
        rec = dict(pose=torch.cat(poses, dim=0), edge=torch.cat(edges, dim=0))
        if edges_aux:
            rec['edge_aux'] = torch.cat(edges_aux, dim=0)
        out_map[dom] = rec
    return out_map


def evaluate_edge_method(name: str, val_preds: dict, test_preds: dict, val_data: dict, test_data: dict):
    """Compute AUROC, AP, val-calibrated F1 (directed & symmetrized), OBJ<->OBJ, rewiring, orientation & dynamics R2."""
    per_domain = {}
    for dom in OFFICIAL_DOMAINS_S54:
        dv, dt = val_data[dom], test_data[dom]
        pv, pt = val_preds[dom], test_preds[dom]
        role = dt['role'][0]
        is_obj = (role[:, 0] > 0.5)
        is_ee = (role[:, 1] > 0.5)
        n_obj = int(is_obj.sum().item())

        dom_res = {}
        for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
            # Val calibration (STRICTLY on val split!)
            vv = (dv['valid_step_fut'][:, :, h_idx] > 0.5)
            gcv = (dv['gt_contact_fut'][:, :, h_idx] > 0.5)[vv][:, is_obj][:, :, is_ee].reshape(-1).float().numpy()
            ev_eo = pv['edge'][:, :, h_idx][vv][:, is_obj][:, :, is_ee].reshape(-1).numpy()
            ev_oe = pv['edge'][:, :, h_idx][vv][:, is_ee][:, :, is_obj].transpose(-1, -2).reshape(-1).numpy()
            ev_sym = np.maximum(ev_eo, ev_oe)

            th_dir, val_f1_dir = _best_val_f1_threshold(ev_eo, gcv)
            th_sym, val_f1_sym = _best_val_f1_threshold(ev_sym, gcv)

            # Test evaluation
            vt = (dt['valid_step_fut'][:, :, h_idx] > 0.5)
            gct_full = (dt['gt_contact_fut'][:, :, h_idx] > 0.5)
            gct_eo = gct_full[vt][:, is_obj][:, :, is_ee].reshape(-1).float().numpy()
            et_eo = pt['edge'][:, :, h_idx][vt][:, is_obj][:, :, is_ee].reshape(-1).numpy()
            et_oe = pt['edge'][:, :, h_idx][vt][:, is_ee][:, :, is_obj].transpose(-1, -2).reshape(-1).numpy()
            et_sym = np.maximum(et_eo, et_oe)

            auroc_dir = _binary_auroc(et_eo, gct_eo)
            ap_dir = _binary_ap(et_eo, gct_eo)
            f1_dir, prec_dir, rec_dir = _binary_f1_prec_rec(et_eo, gct_eo, th_dir)

            auroc_sym = _binary_auroc(et_sym, gct_eo)
            ap_sym = _binary_ap(et_sym, gct_eo)
            f1_sym, _, _ = _binary_f1_prec_rec(et_sym, gct_eo, th_sym)

            # Action-differential sibling rewiring accuracy
            ep_eo_h = pt['edge'][:, :, h_idx][:, :, is_obj][:, :, :, is_ee]
            gc_eo_h = gct_full[:, :, is_obj][:, :, :, is_ee]
            vs_h = (dt['valid_step_fut'][:, :, h_idx] > 0.5)
            diff_ok = []
            for ba, bb in ((0, 1), (0, 2), (1, 2)):
                vp = vs_h[:, ba] & vs_h[:, bb]
                ga, gb = gc_eo_h[:, ba][vp], gc_eo_h[:, bb][vp]
                ea, eb = ep_eo_h[:, ba][vp], ep_eo_h[:, bb][vp]
                m1 = ga & (~gb)
                m2 = (~ga) & gb
                if m1.any():
                    diff_ok.append((ea[m1] > eb[m1]).float().numpy())
                if m2.any():
                    diff_ok.append((eb[m2] > ea[m2]).float().numpy())
            rewire_acc = float(np.concatenate(diff_ok).mean()) if diff_ok else None

            # Actuation orientation on contacting pairs (EE->OBJ > OBJ->EE)
            m_pos = gct_eo > 0.5
            act_orient = float((et_eo[m_pos] > et_oe[m_pos]).mean()) if m_pos.any() else None

            # Forward dynamics diagnostic (Passive PosDisp & PosEff R2)
            x0 = dt['ent_hist'][:, 2:3, is_obj, :3]
            gt_p = dt['ent_fut'][:, :, h_idx][:, :, is_obj, :3]
            pr_p = pt['pose'][:, :, h_idx][:, :, is_obj, :3]
            dp_gt = (gt_p - x0)[vt]
            dp_pr = (pr_p - x0)[vt]
            pos_disp_r2 = _r2_flat(dp_pr, dp_gt)

            eff_p, eff_t = [], []
            for ba, bb in ((0, 1), (0, 2), (1, 2)):
                vp = vs_h[:, ba] & vs_h[:, bb]
                eff_p.append((pr_p[:, ba] - pr_p[:, bb])[vp])
                eff_t.append((gt_p[:, ba] - gt_p[:, bb])[vp])
            pos_eff_r2 = _r2_flat(torch.cat(eff_p, dim=0), torch.cat(eff_t, dim=0))

            h_rec = dict(
                n_edges=int(len(gct_eo)),
                pos_rate=float(gct_eo.mean()),
                auroc=float(auroc_dir),
                ap=float(ap_dir),
                f1_val_cal=float(f1_dir),
                precision_val_cal=float(prec_dir),
                recall_val_cal=float(rec_dir),
                val_threshold=float(th_dir),
                val_f1_best=float(val_f1_dir),
                sym_auroc=float(auroc_sym),
                sym_ap=float(ap_sym),
                sym_f1_val_cal=float(f1_sym),
                branch_rewire_acc=rewire_acc,
                act_orient_acc=act_orient,
                passive_pos_disp_r2=float(pos_disp_r2),
                passive_pos_eff_r2=float(pos_eff_r2),
            )

            # OBJ <-> OBJ on multi-object domains
            if n_obj >= 2:
                gc_oo = gct_full[vt][:, is_obj][:, :, is_obj]
                et_oo = pt['edge'][:, :, h_idx][vt][:, is_obj][:, :, is_obj]
                y_oo = gc_oo[:, 0, 1].float().numpy()
                s_oo = np.maximum(et_oo[:, 0, 1].numpy(), et_oo[:, 1, 0].numpy())
                if y_oo.sum() > 0 and y_oo.sum() < len(y_oo):
                    h_rec['obj_obj_sym_auroc'] = float(_binary_auroc(s_oo, y_oo))
                    h_rec['obj_obj_sym_ap'] = float(_binary_ap(s_oo, y_oo))
                    h_rec['obj_obj_pos_rate'] = float(y_oo.mean())

            dom_res[h_tag] = h_rec
        per_domain[dom] = dom_res

    summary = {}
    for h_tag in ('H1', 'H5'):
        def _m(k):
            vals = [per_domain[d][h_tag][k] for d in OFFICIAL_DOMAINS_S54 if per_domain[d][h_tag].get(k) is not None and math.isfinite(per_domain[d][h_tag][k])]
            return float(np.mean(vals)) if vals else None
        summary[h_tag] = dict(
            auroc=_m('auroc'),
            ap=_m('ap'),
            f1_val_cal=_m('f1_val_cal'),
            sym_auroc=_m('sym_auroc'),
            sym_ap=_m('sym_ap'),
            sym_f1_val_cal=_m('sym_f1_val_cal'),
            branch_rewire_acc=_m('branch_rewire_acc'),
            act_orient_acc=_m('act_orient_acc'),
            passive_pos_disp_r2=_m('passive_pos_disp_r2'),
            passive_pos_eff_r2=_m('passive_pos_eff_r2'),
        )
    print(
        f'[EDGE-EVAL] {name:22s} | H1 AUROC={summary["H1"]["auroc"]:.3f} AP={summary["H1"]["ap"]:.3f} F1={summary["H1"]["f1_val_cal"]:.3f} '
        f'(sym={summary["H1"]["sym_auroc"]:.3f}/{summary["H1"]["sym_ap"]:.3f}) Rew={summary["H1"]["branch_rewire_acc"]*100:.1f}% '
        f'| H5 AUROC={summary["H5"]["auroc"]:.3f} AP={summary["H5"]["ap"]:.3f} F1={summary["H5"]["f1_val_cal"]:.3f} '
        f'| Dyn(H1 Disp/Eff)={summary["H1"]["passive_pos_disp_r2"]*100:+.1f}%/{summary["H1"]["passive_pos_eff_r2"]*100:+.1f}%',
        flush=True,
    )
    return dict(summary=summary, per_domain=per_domain)


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['ncii', 'spartan', 'cjepa'])
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--eval-only', action='store_true')
    args = ap.parse_args()

    dev = torch.device(args.device)
    train_data = load_split_all8_s65('train')
    val_data = load_split_all8_s65('val')
    test_data = load_split_all8_s65('test')
    stats = fit_train_stats_s65(train_data)

    provenance = {
        'whatif_v92_no_inv': dict(
            display='WhatIf-v9.2 (w/o L_inv, Main)',
            venue='Ours (Stage 65)',
            source='results/stage65/wm_s65_ab_v92_no_inv.pt',
            adaptation='Native Stage 65 4-term model (active 2.59M params; 2.63M shared-init checkpoint).',
        ),
        'whatif_v92_plus_inv': dict(
            display='WhatIf-v9.2 (+L_inv, Ablation)',
            venue='Ours (Stage 65 Ablation)',
            source='results/stage65/wm_s65_whatif_v92_main.pt',
            adaptation='Stage 65 5-term ablation arm with lambda_inv=0.05 (2.63M params).',
        ),
        'ncii_iclr25': dict(
            display='NCII (ICLR 2025)',
            paper='Caleb Chuck, Fan Feng, Carl Qi, Chang Shi, Siddhant Agarwal, Amy Zhang, Scott Niekum, "Null Counterfactual Factor Interactions for Goal-Conditioned Reinforcement Learning", ICLR 2025 (arXiv:2505.03172)',
            official_code_status='OpenReview supplementary zip (id=2uPZ4aX1VV) is gated behind an anti-bot challenge; no standalone public GitHub repository exists.',
            adaptation='Paper-guided state-space adaptation of Sec. 4.1 (Eqs. 2-4), App. D (simulated passive nulling + capped rare-interaction reweighting), and App. G.1 (masked PointNet dynamics + interaction classifier h_phi) on frozen Stage 65 7-entity + action-block states; adapted for 18D standardized kinematics with variance floor 0.02 (vs. 1e-3 in NCII Table 5), lr=3e-4 (vs. 1e-4), and MSE anchor.',
        ),
        'spartan_neurips25': dict(
            display='SPARTAN (NeurIPS 2025)',
            paper='Anson Lei, Bernhard Scholkopf, Ingmar Posner, "SPARTAN: A Sparse Transformer World Model Attending to What Matters", NeurIPS 2025 (arXiv:2411.06890)',
            official_code_status='No official public GitHub repository released by the authors.',
            adaptation='Paper-guided state-space adaptation of Sec. 3.1 (3-layer Gumbel-Bernoulli Sparse Transformer + multi-layer path matrix A_bar) and App. A.2 (GECO relaxation) on Stage 65 tokens; uses soft evaluation gates, mixed log-path/gate sparsity penalty, GECO target 1.06x step-600 sparse EMA (vs. dense reference), and Eq. 7-style sparsest-within-8%-val-MSE selection (step 3000, val_mse=0.1117 vs. min val_mse=0.1078 at step 1200, which achieved H1 0.555/0.321/0.403 and H5 0.649/0.175/0.258).',
        ),
        'cjepa_icml26_attn': dict(
            display='Causal-JEPA Attn (ICML 2026)',
            paper='Heejeong Nam, Quentin Le Lidec, Lucas Maes, Yann LeCun, Randall Balestriero, "Causal-JEPA: Learning World Models through Object-Level Latent Interventions", ICML 2026 (arXiv:2602.11389)',
            official_code_status='Official GitHub repo https://github.com/galilai-group/cjepa (`src/cjepa_predictor.py` NonCausalTransformer & MaskedSlot_AP_Predictor vendored verbatim into cjepa_official_predictor.py).',
            adaptation='Vendored official predictor backbone wrapped with Stage 65 entity/proprio slot projections, custom action conditioning, and decoded-state loss; edge scores extracted via direct unmasked last-layer predictor self-attention (query=future target entity, key=history source entity; distinct from masked attention_probing()).',
        ),
        'cjepa_icml26_mask_cf': dict(
            display='Causal-JEPA Mask-CF (ICML 2026)',
            paper='Heejeong Nam et al., "Causal-JEPA: Learning World Models through Object-Level Latent Interventions", ICML 2026 (arXiv:2602.11389)',
            official_code_status='Same trained official MaskedSlot_AP_Predictor checkpoint as cjepa_icml26_attn.',
            adaptation='Object-level latent intervention score: masks source entity slot j at t=1..2 with learned mask_token and measures L2 shift on predicted future state of target entity i.',
        ),
    }

    trained_models = {}
    meta = {}

    if 'ncii' in args.models:
        p = RES_S65 / 'edge_bl_ncii_s65.pt'
        if args.eval_only and p.exists():
            ck = torch.load(p, map_location='cpu', weights_only=False)
            m = NCIIPointNetS65(ck['stats'], hidden=384).to(dev)
            m.load_state_dict(ck['state_dict'])
            m.eval()
        else:
            m, ck = train_ncii_s65(train_data, val_data, stats, device=args.device, steps=args.steps, seed=args.seed)
        trained_models['ncii_iclr25'] = m
        meta['ncii_iclr25'] = {k: v for k, v in ck.items() if k not in ('state_dict', 'stats')}

    if 'spartan' in args.models:
        p = RES_S65 / 'edge_bl_spartan_s65.pt'
        if args.eval_only and p.exists():
            ck = torch.load(p, map_location='cpu', weights_only=False)
            m = SPARTANWorldModelS65(ck['stats'], d_model=256, n_layers=3, n_heads=4, mlp_dim=512).to(dev)
            m.load_state_dict(ck['state_dict'])
            m.eval()
        else:
            m, ck = train_spartan_s65(train_data, val_data, stats, device=args.device, steps=args.steps, seed=args.seed)
        trained_models['spartan_neurips25'] = m
        meta['spartan_neurips25'] = {k: v for k, v in ck.items() if k not in ('state_dict', 'stats')}

    if 'cjepa' in args.models:
        p = RES_S65 / 'edge_bl_cjepa_s65.pt'
        if args.eval_only and p.exists():
            ck = torch.load(p, map_location='cpu', weights_only=False)
            m = StateAdaptedCJEPAS65(ck['stats'], slot_dim=192, depth=6, heads=8, mlp_dim=768).to(dev)
            m.load_state_dict(ck['state_dict'])
            m.eval()
        else:
            m, ck = train_cjepa_s65(train_data, val_data, stats, device=args.device, steps=args.steps, seed=args.seed)
        trained_models['cjepa_icml26'] = m
        meta['cjepa_icml26_attn'] = {k: v for k, v in ck.items() if k not in ('state_dict', 'stats')}
        meta['cjepa_icml26_mask_cf'] = dict(meta['cjepa_icml26_attn'])

    # Evaluate WhatIf-v9.2 (w/o L_inv, Main) & WhatIf-v9.2 (+L_inv) under exact same protocol
    results = {}
    for wkey, rkey in (('ab_v92_no_inv', 'whatif_v92_no_inv'), ('whatif_v92_main', 'whatif_v92_plus_inv')):
        wm, _, wck = load_model_s65(wkey, dev)
        inv_p = sum(p.numel() for n, p in wm.named_parameters() if 'inv_act_head' in n)
        meta[rkey] = dict(
            n_params=int(wck['n_params']),
            n_params_active=int(wck['n_params'] - inv_p) if wkey == 'ab_v92_no_inv' else int(wck['n_params']),
            best_step=int(wck['best_step']),
            steps=int(wck['steps']),
            seed=int(wck['seed']),
        )
        vp = _predict_edges_and_poses('whatif', wm, val_data, dev)
        tp = _predict_edges_and_poses('whatif', wm, test_data, dev)
        results[rkey] = evaluate_edge_method(rkey, vp, tp, val_data, test_data)

    if 'ncii_iclr25' in trained_models:
        vp = _predict_edges_and_poses('ncii', trained_models['ncii_iclr25'], val_data, dev)
        tp = _predict_edges_and_poses('ncii', trained_models['ncii_iclr25'], test_data, dev)
        results['ncii_iclr25'] = evaluate_edge_method('ncii_iclr25', vp, tp, val_data, test_data)

        vp_d = _predict_edges_and_poses('ncii_direct', trained_models['ncii_iclr25'], val_data, dev)
        tp_d = _predict_edges_and_poses('ncii_direct', trained_models['ncii_iclr25'], test_data, dev)
        results['ncii_iclr25_direct_null'] = evaluate_edge_method('ncii_iclr25_direct_null', vp_d, tp_d, val_data, test_data)
        meta['ncii_iclr25_direct_null'] = dict(meta['ncii_iclr25'])
        provenance['ncii_iclr25_direct_null'] = dict(
            provenance['ncii_iclr25'],
            display='NCII Direct-Null (ICLR 2025)',
            adaptation=provenance['ncii_iclr25']['adaptation'] + ' Direct prospective null-counterfactual shift ||mu_full - mu_null(j)|| on 3D position.',
        )

    if 'spartan_neurips25' in trained_models:
        vp = _predict_edges_and_poses('spartan', trained_models['spartan_neurips25'], val_data, dev)
        tp = _predict_edges_and_poses('spartan', trained_models['spartan_neurips25'], test_data, dev)
        results['spartan_neurips25'] = evaluate_edge_method('spartan_neurips25', vp, tp, val_data, test_data)

    if 'cjepa_icml26' in trained_models:
        vp = _predict_edges_and_poses('cjepa_attn', trained_models['cjepa_icml26'], val_data, dev)
        tp = _predict_edges_and_poses('cjepa_attn', trained_models['cjepa_icml26'], test_data, dev)
        results['cjepa_icml26_attn'] = evaluate_edge_method('cjepa_icml26_attn', vp, tp, val_data, test_data)

        vp_cf = _predict_edges_and_poses('cjepa_mask_cf', trained_models['cjepa_icml26'], val_data, dev)
        tp_cf = _predict_edges_and_poses('cjepa_mask_cf', trained_models['cjepa_icml26'], test_data, dev)
        results['cjepa_icml26_mask_cf'] = evaluate_edge_method('cjepa_icml26_mask_cf', vp_cf, tp_cf, val_data, test_data)

    out = dict(
        protocol=dict(
            dataset='Stage 65 frozen 8-way-disjoint splits (data/stage65/*_{train,val,test}.pt)',
            n_domains=8,
            n_test_roots=2048,
            horizons=['H1 (1 block = 5 native steps)', 'H5 (5 blocks = 25 native steps)'],
            seed=int(args.seed),
            zero_contact_label_training=True,
            f1_threshold_calibration='Per-domain scalar threshold calibrated strictly on held-out val split; zero test peeking.',
            scientific_caveat=(
                'Ground-truth contact matrices (gt_contact_fut) are symmetric undirected simulator contacts. '
                'Matching gt_contact_fut evaluates contact-edge existence / interaction structure recovery and '
                'CANNOT by itself prove directed causal ground truth; directional causality requires separate '
                'interventional tests (EE->OBJ vs OBJ->EE asymmetry, one-way edge cuts, vertical support, sibling rewiring).'
            ),
        ),
        provenance=provenance,
        meta=meta,
        results=results,
    )
    out_p = RES_S65 / 'graph_edge_baselines_s65.json'
    dump_strict_json(out_p, out)
    print(f'[SAVED-STRICT-JSON] {out_p}', flush=True)


if __name__ == '__main__':
    main()
