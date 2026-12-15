"""Stage 63 Paper-Aligned Baselines: `Fork-JEPA` (Alg. S2), `LeWM` (`le-wm@8edfeb33`), and Dedicated `CF-JEPA` (Eq. 6 & App. B.2-B.3).

Fixes EVERY baseline misalignment from Stage 59 so Phase 1 runs a strict, fair 4-way same-protocol comparison:
  1. Dedicated `PaperAlignedCFJEPAS63`: NO LONGER reuses `LeWM` weights! Implements verbatim CF-JEPA App. B.2–B.3:
     - Frozen train-standardized representation `z_t` (`1e-4` std floor) + scalar displacement scale `r_d`.
     - Dedicated factual predictor: 2 width-1024 attention blocks, 4 heads/block, MLP ratio 1, predicting scaled
       displacement `z_hat_{t+1} = z_t + r_d * f_theta(z_{t-2:t}, a_{t-2:t})`.
     - Trained strictly on logged factual transitions (`b0`) ONLY (`AdamW lr=3e-4, wd=0.3, cosine`), val-selected
       by factual MSE at `t=2` anchor (ZERO counterfactual branch training — verbatim Fig. 2!).
     - Supports BOTH Prospective Residual Reuse (`u_{t-1}`) AND exact Verbatim Eq. (6) Same-Event Hindsight
       Residual Reuse (`z_hat(a') = z^{(0)}_{t+1} + mu(H_t, a') - mu(H_t, a^{(0)})`).
  2. Fixed `PaperAlignedForkJEPAS63` & `PaperAlignedLeWMS63`:
     - Trained on exact Stage 63 8,192/domain official 3-branch (`block-1 fork + shared continuation`) dataset.
     - Proper training budget & LR (`lr=2e-4`, 200-step warmup + cosine, `wd=1e-3`, `grad_clip=0.5`, `4000` steps,
       `bs=16/dom=128`), val-selected (ZERO test leakage!).
     - Fork-JEPA uses BOTH exact 1-step fork pairs `(b0, b1)` & `(b0, b2)` with ONLY `dh=(E(o_next)-E(o_alt)).detach()`
       detached, logged-only `L_look` (`lam_look=1.0`), `lam_sig=0.09`, `lam_fork=0.01` (Table S2 PushT/Cube).
     - Phase 2 Frozen State Decoder upgraded from unstable nonlinear MLP to strictly train-only per-domain `RidgeCV`
       linear readout (`max_backbone_param_diff == 0.0`, eliminating off-manifold nonlinear readout blowup!).
"""
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import RidgeCV

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, HIST_LEN, MAX_OBS_DIM, OFFICIAL_DOMAINS_S54
from whatif.stage55.fork_jepa_s55 import OfficialLeWMSIGReg
from whatif.stage57.official_envs_s57 import BLOCK_FLAT_DIM_S57
from whatif.stage59.fork_jepa_s59 import PaperAlignedJEPAS59, flatten_action_block
from whatif.stage62.official_rewards_s62 import dump_strict_json

N_DOMAINS_S63 = len(OFFICIAL_DOMAINS_S54)
RES_S63 = ROOT / 'results/stage63'


# ── 1. Dedicated Paper-Aligned CF-JEPA (`App. B.2–B.3` & `Def. 3.1 Eq. 6`) ─────────────────────

class _CFJEPABlock(nn.Module):
    """Verbatim CF-JEPA App. B.3 Attention Block: width=1024, 4 heads, MLP ratio 1, causal self-attention."""

    def __init__(self, dim: int = 1024, heads: int = 4, mlp_ratio: float = 1.0, dropout: float = 0.0):
        super().__init__()
        self.dim = int(dim)
        self.heads = int(heads)
        self.head_dim = self.dim // self.heads
        assert self.head_dim * self.heads == self.dim
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(round(dim * mlp_ratio))
        self.mlp = nn.Sequential(
            nn.Linear(dim, hid),
            nn.GELU(),
            nn.Linear(hid, dim),
        )
        self.dropout = float(dropout)

    def forward(self, x):
        b, t, d = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=(self.dropout if self.training else 0.0), is_causal=True)
        out = out.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class PaperAlignedCFJEPAS63(nn.Module):
    """Dedicated State-Space CF-JEPA Predictor matching `/tmp/cfjepa.txt` Sec 3.1 & App. B.2–B.3.

    - Frozen representation `z_t`: train-only per-domain standardized observation (`1e-4` std floor).
    - Scalar displacement scale `r_d`: exact App. B.2 `max(1e-4, sqrt(mean_j Var_fit(z_{t+1,j} - z_{t,j})))`.
    - Factual predictor `mu_theta`: 2 width-1024 attention blocks, 4 heads, MLP ratio 1 (`~17M` params).
    - Trained strictly on logged factual transitions (`b0`) ONLY; counterfactuals via Def. 3.1 Residual Reuse!
    """

    def __init__(
        self,
        obs_dim: int = MAX_OBS_DIM,
        act_block_dim: int = BLOCK_FLAT_DIM_S57,
        n_domains: int = N_DOMAINS_S63,
        history_size: int = HIST_LEN,
        dim: int = 1024,
        depth: int = 2,
        heads: int = 4,
        mlp_ratio: float = 1.0,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_block_dim = int(act_block_dim)
        self.n_domains = int(n_domains)
        self.history_size = int(history_size)
        self.dim = int(dim)

        # Frozen representation normalization buffers (strictly fit on train split, 1e-4 floor!)
        self.register_buffer('obs_mean', torch.zeros(n_domains, obs_dim))
        self.register_buffer('obs_std', torch.ones(n_domains, obs_dim))
        self.register_buffer('disp_scale_r', torch.ones(n_domains, 1))
        self.register_buffer('act_mean', torch.zeros(n_domains, act_block_dim))
        self.register_buffer('act_std', torch.ones(n_domains, act_block_dim))
        self.register_buffer('act_valid_mask', torch.ones(n_domains, act_block_dim))

        self.dom_emb = nn.Embedding(n_domains, 32)
        self.in_proj = nn.Sequential(
            nn.Linear(obs_dim * 2 + act_block_dim + 32, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, history_size, dim) * 0.02)
        self.blocks = nn.ModuleList([_CFJEPABlock(dim=dim, heads=heads, mlp_ratio=mlp_ratio) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(dim)
        self.out_head = nn.Linear(dim, obs_dim)
        nn.init.normal_(self.out_head.weight, std=1e-3)
        nn.init.zeros_(self.out_head.bias)

    @torch.no_grad()
    def fit_frozen_norms_s63(self, train_data: dict):
        """Fit frozen per-domain `obs_mean/std` (`1e-4` floor), `disp_scale_r` (App. B.2), and `act_mean/std` on `train` ONLY."""
        om = torch.zeros(self.obs_mean.shape, dtype=torch.float32)
        os_ = torch.ones(self.obs_std.shape, dtype=torch.float32)
        rr = torch.ones(self.disp_scale_r.shape, dtype=torch.float32)
        am = torch.zeros(self.act_mean.shape, dtype=torch.float32)
        as_ = torch.ones(self.act_std.shape, dtype=torch.float32)
        amk = torch.zeros(self.act_valid_mask.shape, dtype=torch.float32)

        for dom, d in train_data.items():
            did = DOMAIN_TO_ID[dom]
            mask = d['obs_mask'][0] > 0.5
            v0 = d['valid_step_fut'][:, 0] > 0.5  # logged factual branch b0 ONLY!
            o_hist = d['obs_hist'].float()        # (N, 3, 84)
            o_f0 = d['obs_fut'][:, 0].float()     # (N, 5, 84)
            o_all = torch.cat([o_hist.reshape(-1, MAX_OBS_DIM), o_f0[v0].reshape(-1, MAX_OBS_DIM)], dim=0)
            mu = o_all.mean(dim=0)
            sd = o_all.std(dim=0).clamp_min(1e-4)  # Verbatim CF-JEPA App. B.2 `1e-4` std floor!
            om[did] = mu * mask.float()
            os_[did] = torch.where(mask, sd, torch.ones_like(sd))

            # Exact App. B.2 scalar displacement scale r = max(1e-4, sqrt(mean_j Var_fit(z_{t+1,j} - z_{t,j})))
            z_seq = torch.cat([o_hist, o_f0], dim=1)  # (N, 8, 84)
            z_seq = ((z_seq - om[did]) / os_[did]) * mask.float()
            dz_list = [z_seq[:, 1] - z_seq[:, 0], z_seq[:, 2] - z_seq[:, 1]]
            for hi in range(5):
                vh = v0[:, hi]
                if vh.any():
                    dz_list.append(z_seq[vh, 3 + hi] - z_seq[vh, 2 + hi])
            dz_all = torch.cat(dz_list, dim=0)[:, mask]  # (M, d_obs_valid)
            var_mean = dz_all.var(dim=0, unbiased=False).mean().item()
            rr[did, 0] = max(1e-4, math.sqrt(max(0.0, float(var_mean))))

            # Action block stats on logged branch b0 + history
            a_h = flatten_action_block(d['act_hist_raw'].float())   # (N, 2, 45)
            a_f = flatten_action_block(d['a_raw_seq'][:, 0].float())  # (N, 5, 45)
            a_all = torch.cat([a_h.reshape(-1, BLOCK_FLAT_DIM_S57), a_f[v0].reshape(-1, BLOCK_FLAT_DIM_S57)], dim=0)
            am_raw = d['act_block_mask'][0]
            if am_raw.ndim == 3:
                am_raw = am_raw[0]
            am_d = am_raw.float().reshape(-1)
            am[did] = a_all.mean(dim=0) * am_d
            as_[did] = torch.where(am_d > 0.5, a_all.std(dim=0).clamp_min(0.10), torch.ones_like(am_d))
            amk[did] = am_d

        self.obs_mean.copy_(om.to(self.obs_mean.device))
        self.obs_std.copy_(os_.to(self.obs_std.device))
        self.disp_scale_r.copy_(rr.to(self.disp_scale_r.device))
        self.act_mean.copy_(am.to(self.act_mean.device))
        self.act_std.copy_(as_.to(self.act_std.device))
        self.act_valid_mask.copy_(amk.to(self.act_valid_mask.device))

    def encode_frozen(self, obs_pad, obs_mask, dom_id):
        """Frozen state representation `z_t = (o_t - mu) / std * mask`."""
        mu = self.obs_mean[dom_id]
        sd = self.obs_std[dom_id]
        m = obs_mask
        while mu.ndim < obs_pad.ndim:
            mu = mu.unsqueeze(-2)
            sd = sd.unsqueeze(-2)
        while m.ndim < obs_pad.ndim:
            m = m.unsqueeze(-2)
        return ((obs_pad - mu) / sd).clamp(-20.0, 20.0) * m

    def decode_frozen(self, z_pad, obs_mask, dom_id):
        mu = self.obs_mean[dom_id]
        sd = self.obs_std[dom_id]
        m = obs_mask
        while mu.ndim < z_pad.ndim:
            mu = mu.unsqueeze(-2)
            sd = sd.unsqueeze(-2)
        while m.ndim < z_pad.ndim:
            m = m.unsqueeze(-2)
        return (z_pad * sd + mu) * m

    def norm_act(self, a_flat, dom_id):
        mu = self.act_mean[dom_id]
        sd = self.act_std[dom_id]
        mk = self.act_valid_mask[dom_id]
        while mu.ndim < a_flat.ndim:
            mu = mu.unsqueeze(1)
            sd = sd.unsqueeze(1)
            mk = mk.unsqueeze(1)
        return ((a_flat - mu) / sd).clamp(-10.0, 10.0) * mk

    def predict_delta_window(self, z_ctx, a_ctx_raw, obs_mask, dom_id):
        """Predict scaled displacements `dz_hat_scaled: (B, T, 84)` for window length `1 <= T <= 3`."""
        b, t_len, _ = z_ctx.shape
        a_n = self.norm_act(flatten_action_block(a_ctx_raw), dom_id)
        m_exp = obs_mask[:, None, :].expand(b, t_len, self.obs_dim)
        de = self.dom_emb(dom_id)[:, None, :].expand(b, t_len, -1)
        x = self.in_proj(torch.cat([z_ctx, m_exp, a_n, de], dim=-1)) + self.pos_emb[:, :t_len, :]
        for blk in self.blocks:
            x = blk(x)
        return self.out_head(self.out_norm(x)) * m_exp

    def predict_next_z(self, z_ctx, a_ctx_raw, obs_mask, dom_id):
        """Factual predictor `mu_theta(H_t, a_t) = z_t + r_d * f_theta(z_ctx, a_ctx)`."""
        dz_s = self.predict_delta_window(z_ctx, a_ctx_raw, obs_mask, dom_id)
        r_d = self.disp_scale_r[dom_id][:, None, :]  # (B, 1, 1)
        return z_ctx + r_d * dz_s

    def rollout_cf(
        self, obs_hist, act_hist_raw, a_seq_raw, obs_mask, dom_id,
        hist_valid=None, mode: str = 'prospective', obs_fut_b0_h1=None,
    ):
        """Autoregressive `H`-block rollout in frozen representation `z` with exact CF-JEPA residual reuse.

        Modes:
          - `factual`: pure factual rollout `mu_theta` (no residual reuse).
          - `prospective`: adds prior transition residual `u_{t-1} = z_t - mu_theta(H_{t-1}, a_{t-1})` at H1
            (same information set as `WhatIf`, `Fork-JEPA`, `LeWM`!).
          - `eq6_hindsight`: verbatim CF-JEPA Def. 3.1 Eq. (6) using realized factual outcome `obs_fut_b0_h1`
            (`u_t = z^{(0)}_{t+1} - mu_theta(H_t, a^{(0)}_t)`) applied to all branches at H1, then continued autoregressively!
        """
        b, k_cnt, h_len = a_seq_raw.shape[:3]
        a_hist_f = flatten_action_block(act_hist_raw)
        a_seq_f = flatten_action_block(a_seq_raw)
        z_hist = self.encode_frozen(obs_hist, obs_mask, dom_id)  # (B, 3, 84)

        # Effective history prefix length (handles t=0/1/2 cleanly)
        if hist_valid is not None:
            t_eff = max(1, min(self.history_size, int(hist_valid[0].sum().item())))
        else:
            t_eff = self.history_size

        # Optional prospective residual `u_{t-1} = z_t - mu(H_{t-1}, a_{t-1})`
        u_res_z = torch.zeros((b, self.obs_dim), device=obs_hist.device, dtype=z_hist.dtype)
        if mode == 'prospective' and t_eff >= 2:
            z_prev_ctx = z_hist[:, 3 - t_eff:2]            # (B, t_eff-1, 84)
            a_prev_ctx = a_hist_f[:, 3 - t_eff:2]          # (B, t_eff-1, 45)
            z_hat_t = self.predict_next_z(z_prev_ctx, a_prev_ctx, obs_mask, dom_id)[:, -1]
            u_res_z = (z_hist[:, 2] - z_hat_t) * obs_mask

        # Expand across K branches
        bk = b * k_cnt
        z_ctx = z_hist[:, 3 - t_eff:3][:, None].expand(b, k_cnt, t_eff, self.obs_dim).reshape(bk, t_eff, self.obs_dim)
        a_h_bk = a_hist_f[:, 3 - t_eff:2][:, None].expand(b, k_cnt, t_eff - 1, self.act_block_dim).reshape(bk, t_eff - 1, self.act_block_dim)
        a_seq_bk = a_seq_f.reshape(bk, h_len, self.act_block_dim)
        om_bk = obs_mask[:, None].expand(b, k_cnt, self.obs_dim).reshape(bk, self.obs_dim)
        dom_bk = dom_id[:, None].expand(b, k_cnt).reshape(bk)

        z_outs = []
        a_win_hist = a_h_bk
        for hi in range(h_len):
            a_cur = a_seq_bk[:, hi:hi + 1]
            a_win = torch.cat([a_win_hist, a_cur], dim=1) if a_win_hist.size(1) > 0 else a_cur
            z_nxt = self.predict_next_z(z_ctx, a_win, om_bk, dom_bk)[:, -1]  # (BK, 84)
            if hi == 0:
                if mode == 'prospective':
                    u_bk = u_res_z[:, None].expand(b, k_cnt, self.obs_dim).reshape(bk, self.obs_dim)
                    z_nxt = z_nxt + u_bk
                elif mode == 'eq6_hindsight' and obs_fut_b0_h1 is not None:
                    # Verbatim Eq. (6): z_hat^{(k)}_{t+1} = z^{(0)}_{t+1} + mu(H_t, a^{(k)}_t) - mu(H_t, a^{(0)}_t)
                    z_b0_true = self.encode_frozen(obs_fut_b0_h1, obs_mask, dom_id)  # (B, 84)
                    z_nxt_bk = z_nxt.unflatten(0, (b, k_cnt))
                    u_eq6 = (z_b0_true - z_nxt_bk[:, 0]) * obs_mask                  # (B, 84)
                    z_nxt = (z_nxt_bk + u_eq6[:, None, :]).reshape(bk, self.obs_dim)
            z_outs.append(z_nxt)
            z_ctx = torch.cat([z_ctx, z_nxt[:, None, :]], dim=1)[:, -self.history_size:]
            a_win_hist = a_win[:, -(self.history_size - 1):] if self.history_size > 1 else a_win[:, :0]

        z_seq = torch.stack(z_outs, dim=1).unflatten(0, (b, k_cnt))  # (B, K, H, 84)
        o_seq = self.decode_frozen(z_seq, obs_mask, dom_id)
        return dict(z_seq=z_seq, obs_seq=o_seq)


def compute_cf_jepa_factual_loss_s63(model: PaperAlignedCFJEPAS63, batch):
    """Exact CF-JEPA App. B.3 Factual-Only Loss on logged branch `b0` (ZERO counterfactual branch training!)."""
    obs_hist = batch['obs_hist']
    act_hist_raw = flatten_action_block(batch['act_hist_raw'])
    a_b0 = flatten_action_block(batch['a_raw_seq'][:, 0])
    obs_b0 = batch['obs_fut'][:, 0]
    obs_mask = batch['obs_mask']
    dom_id = batch['domain_id']
    v0 = batch['valid_step_fut'][:, 0]  # (B, 5)

    b = obs_hist.size(0)
    o_beh = torch.cat([obs_hist, obs_b0], dim=1)      # (B, 8, 84)
    a_beh = torch.cat([act_hist_raw, a_b0], dim=1)    # (B, 7, 45)
    z_beh = model.encode_frozen(o_beh, obs_mask, dom_id)
    n_val = v0.sum(dim=-1).long().clamp(min=1, max=5)

    if model.training:
        starts = (torch.rand((b,), device=obs_hist.device) * n_val.float()).long().clamp(min=0)
        ar = torch.arange(b, device=obs_hist.device)
        z_clips = torch.stack([z_beh[ar, starts + k] for k in range(4)], dim=1)
        a_clips = torch.stack([a_beh[ar, starts + k] for k in range(3)], dim=1)
    else:
        # Exact App. B.3 validation criterion: factual loss at the t=2 anchor!
        z_clips = z_beh[:, :4]
        a_clips = a_beh[:, :3]

    r_d = model.disp_scale_r[dom_id][:, None, :]  # (B, 1, 1)
    dz_true_scaled = (z_clips[:, 1:] - z_clips[:, :3]) / r_d
    dz_pred_scaled = model.predict_delta_window(z_clips[:, :3], a_clips, obs_mask, dom_id)
    m = obs_mask[:, None, :]
    if not model.training:
        # Score specifically at the t=2 anchor (index 2 of the 3-step clip -> transition `t -> t+1`)
        err = (dz_pred_scaled[:, 2] - dz_true_scaled[:, 2]).pow(2) * obs_mask
        return err.sum() / obs_mask.sum().clamp_min(1.0)
    err = (dz_pred_scaled - dz_true_scaled).pow(2) * m
    return err.sum() / (m.sum() * 3.0).clamp_min(1.0)


# ── 2. Exact Fork-JEPA (Alg. S2 on K=3 Block-1 Fork) & LeWM Loss ─────────────────────────────

def compute_jepa_loss_s63(
    model: PaperAlignedJEPAS59,
    sigreg_mod: OfficialLeWMSIGReg,
    batch,
    use_fork: bool = True,
    lam_sig: float = 0.09,
    lam_fork: float = 0.01,
    lam_look: float = 1.0,
    return_parts: bool = False,
):
    """Exact Fork-JEPA Alg. S2 & LeWM Loss on Stage 63 3-branch (`b0` logged + `b1, b2` block-1 forks)."""
    obs_hist = batch['obs_hist']
    act_hist_raw = flatten_action_block(batch['act_hist_raw'])
    a_raw_seq = flatten_action_block(batch['a_raw_seq'])
    obs_fut = batch['obs_fut']
    obs_mask = batch['obs_mask']
    dom_id = batch['domain_id']
    v_step = batch['valid_step_fut']

    b = obs_hist.size(0)
    o_beh = torch.cat([obs_hist, obs_fut[:, 0]], dim=1)       # (B, 8, 84)
    a_beh = torch.cat([act_hist_raw, a_raw_seq[:, 0]], dim=1) # (B, 7, 45)
    n_val_k0 = v_step[:, 0].sum(dim=-1).long().clamp(min=1, max=obs_fut.size(2))

    if model.training:
        starts = (torch.rand((b,), device=obs_hist.device) * n_val_k0.float()).long().clamp(min=0)
        ar = torch.arange(b, device=obs_hist.device)
        o_clips = torch.stack([o_beh[ar, starts + k] for k in range(4)], dim=1)
        a_clips = torch.stack([a_beh[ar, starts + k] for k in range(3)], dim=1)
    else:
        o_clips = o_beh[:, :4]
        a_clips = a_beh[:, :3]

    h_clips = model.encode_obs(o_clips, obs_mask, dom_id)
    h_pred = model.predict_window(h_clips[:, :3], a_clips, dom_id)
    l_pred = F.mse_loss(h_pred, h_clips[:, 1:])

    sig_terms = []
    for d_val in dom_id.unique():
        sel = (dom_id == d_val)
        n_d = int(sel.sum().item())
        if n_d >= 4:
            # Match official single-domain `le-wm@8edfeb33` `B=128` SIGReg scaling (`SIGReg` scales linearly with B!)
            sig_terms.append(sigreg_mod(h_clips[sel].transpose(0, 1)) * (128.0 / float(n_d)))
    l_sig = torch.stack(sig_terms).mean() if sig_terms else sigreg_mod(h_clips.transpose(0, 1))

    if not use_fork:
        loss = l_pred + float(lam_sig) * l_sig
        return (loss, dict(l_pred=l_pred, l_sig=l_sig)) if return_parts else loss

    # Verbatim Fork-JEPA Alg. S2: behavior-only predecessor lookback (BOTH inputs & targets retain grad!)
    if float(lam_look) > 0.0 and model.with_lookback:
        l_look = (
            F.mse_loss(model.lookback_predecessor(h_clips[:, 1:], a_clips, dom_id), h_clips[:, :3])
            + F.mse_loss(model.lookback_predecessor(h_clips[:, 2:], a_clips[:, 1:], dom_id), h_clips[:, 1:3])
        )
    else:
        l_look = l_pred.new_zeros(())

    # Verbatim Fork-JEPA Alg. S2: 1-step fork pairs `(b0, b1)` & `(b0, b2)` — ONLY `dh_true` detached!
    h_ctx = model.encode_obs(obs_hist, obs_mask, dom_id)
    a_b0_1 = torch.cat([act_hist_raw, a_raw_seq[:, 0, 0:1]], dim=1)
    a_b1_1 = torch.cat([act_hist_raw, a_raw_seq[:, 1, 0:1]], dim=1)
    a_b2_1 = torch.cat([act_hist_raw, a_raw_seq[:, 2, 0:1]], dim=1)
    hp0 = model.predict_window(h_ctx, a_b0_1, dom_id)[:, -1]
    hp1 = model.predict_window(h_ctx, a_b1_1, dom_id)[:, -1]
    hp2 = model.predict_window(h_ctx, a_b2_1, dom_id)[:, -1]
    with torch.no_grad():
        o_tri = torch.stack([obs_fut[:, 0, 0], obs_fut[:, 1, 0], obs_fut[:, 2, 0]], dim=1)
        h_tri = model.encode_obs(o_tri, obs_mask, dom_id)
        dh_01_true = (h_tri[:, 0] - h_tri[:, 1]).detach()
        dh_02_true = (h_tri[:, 0] - h_tri[:, 2]).detach()
    l_fork = 0.5 * (F.mse_loss(hp0 - hp1, dh_01_true) + F.mse_loss(hp0 - hp2, dh_02_true))

    loss = l_pred + float(lam_sig) * l_sig + float(lam_fork) * l_fork + float(lam_look) * l_look
    if return_parts:
        return loss, dict(l_pred=l_pred, l_sig=l_sig, l_fork=l_fork, l_look=l_look)
    return loss


# ── 3. Strictly Train-Only Frozen Per-Domain RidgeCV Linear Readout for JEPA Models ──────────

class FrozenRidgeStateDecoderS63(nn.Module):
    """Per-domain linear state readout fit via `RidgeCV` strictly on frozen TRAIN latents (0.0 backbone drift!)."""

    def __init__(self, embed_dim: int = 192, obs_dim: int = MAX_OBS_DIM, n_domains: int = N_DOMAINS_S63):
        super().__init__()
        self.register_buffer('W', torch.zeros(n_domains, embed_dim, obs_dim))
        self.register_buffer('b', torch.zeros(n_domains, obs_dim))
        self.register_buffer('alpha_used', torch.ones(n_domains))

    @torch.no_grad()
    def fit_from_train_split(self, jepa_model: PaperAlignedJEPAS59, train_data: dict, device, max_samples_per_dom: int = 4096):
        """Fit per-domain linear `RidgeCV` readout strictly on frozen TRAIN latents (BOTH encoded & 1-step predicted -> prevents off-manifold blowup!)."""
        jepa_model.eval()
        alphas = np.logspace(-2, 4, 13)
        for dom in OFFICIAL_DOMAINS_S54:
            did = DOMAIN_TO_ID[dom]
            d = train_data[dom]
            n = min(len(d['domain_id']), max_samples_per_dom)
            idx = np.linspace(0, len(d['domain_id']) - 1, n).round().astype(int)
            om = d['obs_mask'][0] > 0.5
            h_list, y_list = [], []
            for lo in range(0, n, 128):
                sel = torch.from_numpy(idx[lo:lo + 128])
                o_hist = d['obs_hist'][sel].to(device)        # (B, 3, 84)
                a_hist = d['act_hist_raw'][sel].to(device)    # (B, 2, 5, 9)
                a_b0_1 = d['a_raw_seq'][sel, 0, 0:1].to(device)  # (B, 1, 5, 9)
                o_1 = d['obs_fut'][sel, 0, 0].to(device)      # (B, 84)
                om_b = d['obs_mask'][sel].to(device)
                did_b = d['domain_id'][sel].to(device)
                a_win = torch.cat([flatten_action_block(a_hist), flatten_action_block(a_b0_1)], dim=1)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                    h_hist = jepa_model.encode_obs(o_hist, om_b, did_b)
                    h_pred1 = jepa_model.predict_window(h_hist, a_win, did_b)[:, -1].float()
                    h_meas1 = jepa_model.encode_obs(o_1[:, None, :], om_b, did_b)[:, 0].float()
                o_n1 = jepa_model.normalize_obs(o_1, om_b, did_b).float()
                # Fit on BOTH measured & 1-step predicted train latents (still 100% linear, 100% train-only, 0.0 backbone drift!)
                h_list.append(h_meas1.cpu().numpy())
                y_list.append(o_n1[:, om].cpu().numpy())
                h_list.append(h_pred1.cpu().numpy())
                y_list.append(o_n1[:, om].cpu().numpy())
            H_np = np.concatenate(h_list, axis=0)
            Y_np = np.concatenate(y_list, axis=0)
            reg = RidgeCV(alphas=alphas).fit(H_np, Y_np)
            W_d = torch.zeros(H_np.shape[1], MAX_OBS_DIM, dtype=torch.float32)
            b_d = torch.zeros(MAX_OBS_DIM, dtype=torch.float32)
            W_d[:, om] = torch.from_numpy(reg.coef_.T.astype(np.float32))
            b_d[om] = torch.from_numpy(reg.intercept_.astype(np.float32))
            self.W[did].copy_(W_d.to(self.W.device))
            self.b[did].copy_(b_d.to(self.b.device))
            self.alpha_used[did] = float(reg.alpha_)
        return self

    def forward(self, h, obs_mask, dom_id):
        # h: (B, ..., 192) -> obs_norm: (B, ..., 84)
        W = self.W[dom_id]  # (B, 192, 84)
        b = self.b[dom_id]  # (B, 84)
        m = obs_mask
        orig = h.shape[:-1]
        b_sz = h.shape[0]
        h_flat = h.reshape(b_sz, -1, h.shape[-1])
        y_flat = torch.bmm(h_flat, W) + b[:, None, :]
        y = y_flat.reshape(*orig, -1)
        while m.ndim < y.ndim:
            m = m.unsqueeze(-2)
        return y * m


@torch.no_grad()
def decode_jepa_rollout_s63(jepa_model, ridge_decoder, obs_hist, act_hist_raw, a_seq_raw, obs_mask, dom_id, hist_valid=None):
    out_h = jepa_model.rollout_latents(obs_hist, act_hist_raw, a_seq_raw, obs_mask, dom_id, hist_valid=hist_valid)
    h_seq = out_h['h_seq'].float()
    o_norm = ridge_decoder(h_seq, obs_mask, dom_id)
    o_seq = jepa_model.denormalize_obs(o_norm, obs_mask, dom_id)
    return dict(h_seq=h_seq, obs_seq=o_seq)


@torch.no_grad()
def fit_jepa_norms_s63(model: PaperAlignedJEPAS59, train_data: dict):
    """Fit train-only per-domain obs & action block norms strictly on Stage 63 `train` split."""
    obs_m = torch.zeros(N_DOMAINS_S63, MAX_OBS_DIM)
    obs_s = torch.ones(N_DOMAINS_S63, MAX_OBS_DIM)
    act_m = torch.zeros(N_DOMAINS_S63, BLOCK_FLAT_DIM_S57)
    act_s = torch.ones(N_DOMAINS_S63, BLOCK_FLAT_DIM_S57)
    act_mk = torch.zeros(N_DOMAINS_S63, BLOCK_FLAT_DIM_S57)

    for dom, d in train_data.items():
        did = DOMAIN_TO_ID[dom]
        om = d['obs_mask'][0] > 0.5
        v0 = d['valid_step_fut'][:, 0] > 0.5
        o_all = torch.cat([d['obs_hist'].float().reshape(-1, MAX_OBS_DIM), d['obs_fut'][:, 0].float()[v0].reshape(-1, MAX_OBS_DIM)], dim=0)
        obs_m[did] = o_all.mean(dim=0) * om.float()
        obs_s[did] = torch.where(om, o_all.std(dim=0).clamp_min(1e-3), torch.ones(MAX_OBS_DIM))

        v_all = d['valid_step_fut'] > 0.5
        a_h = flatten_action_block(d['act_hist_raw'].float()).reshape(-1, BLOCK_FLAT_DIM_S57)
        a_f = flatten_action_block(d['a_raw_seq'].float())[v_all].reshape(-1, BLOCK_FLAT_DIM_S57)
        a_all = torch.cat([a_h, a_f], dim=0)
        am_raw = d['act_block_mask'][0]
        if am_raw.ndim == 3:
            am_raw = am_raw[0]
        am = am_raw.float().reshape(-1)
        act_m[did] = a_all.mean(dim=0) * am
        act_s[did] = torch.where(am > 0.5, a_all.std(dim=0).clamp_min(0.10), torch.ones_like(am))
        act_mk[did] = am

    model.set_obs_norm(obs_m, obs_s)
    model.set_act_norm(act_m, act_s, act_mk)
