"""Stage 52 Repaired, Permutation-Equivariant, Capacity-Matched (~2.88M Active Params) WM Baselines.

Fixes ALL verified Stage 51 world-model baseline defects without touching historical Stage 51 files:
  1. `LeWMAdaLNARPredictorS52` (`lewm_adaln_ar`, `cf_jepa_adaln`, `fork_jepa_adaln`):
     - Removes fixed-index `slot_emb` -> strictly permutation-equivariant across arbitrary OOD slots.
     - Encodes FULL `T_f=6` factual trajectory `fact[:, 0..T_f-1]` + `fa` + `d['widths']` via
       per-node temporal attention pooling (no longer drops intermediate contact frames!).
     - Capacity matched to `~2.89M` active parameters (`dim=160, depth=6, heads=8`), 0 dead params.
     - Zero graph adjacency, zero explicit relative geometry (`x_j - x_i`), zero bilinear operators.
  2. `DINOWMStateTokenPredictor` (`dino_wm_state`, Zhou et al. ICLR 2025 — state-space adaptation):
     - Completely replaces non-equivariant 6-slot flattening with shared per-entity spatiotemporal
       tokens `(T_hist + T_rollout) * N` and block-causal temporal attention + `key_padding_mask`.
     - Explicitly injects `d['widths']` time-step features (`log1p(w/8), elap`).
     - Capacity matched to `~2.89M` active parameters, 0 dead params.
     - Adaptation note: state-space adaptation without frozen DINOv2 ViT image encoder.
  3. `SlotSSMPredictorS52` (`slot_ssm`, Jiang et al. ICML 2024 — Modular Selective SSM):
     - Injects real `d['widths']` time-step features during factual history encoding too (aligning
       history and rollout time channels).
     - Strictly permutation-equivariant, capacity matched to `~2.89M` active params, 0 dead params.
  4. `OfficialEGNNVelPredictor` (`official_egnn_vel`, Satorras et al. ICML 2021):
     - Directly wraps unmodified upstream `work/stage48/upstream/egnn/models/gcl.py:E_GCL_vel`
       (commit `e9ca6c0`) with genuine E(3)-equivariant 3D velocity + 3D action impulse vector!
     - Strictly masks edges to `valid_i & valid_j` (ZERO edges touching invalid padding nodes ->
       padding coordinate changes have 0.00e+00 effect on valid nodes!).
     - Disables `norm_diff=True, tanh=True` & `pos_scale=0.25` clamping; feeds full `(fact, fa, widths)`;
       capacity matched to `~2.89M` active params, 0 dead params.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from whatif.effects.collect import ROOT
from whatif.neural_scm.model import extract_generic, symlog

EGNN_UPSTREAM_DIR = ROOT / 'work' / 'stage48' / 'upstream' / 'egnn'
if str(EGNN_UPSTREAM_DIR) not in sys.path:
    sys.path.insert(0, str(EGNN_UPSTREAM_DIR))
from models.gcl import E_GCL_vel  # noqa: E402  (unmodified upstream commit e9ca6c0)


class _AdaLNZeroBlock(nn.Module):
    """Exact LeWM / DiT AdaLN-Zero Transformer block (zero-initialized 6-way modulation)."""

    def __init__(self, dim=160, heads=8, mlp_ratio=4.0, dropout=0.05):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, dim),
            nn.Dropout(dropout),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim, bias=True),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    @staticmethod
    def _modulate(x, shift, scale):
        return x * (1.0 + scale) + shift

    def forward(self, x, c, key_padding_mask=None, attn_mask=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        h1 = self._modulate(self.norm1(x), shift_msa, scale_msa)
        a_out, _ = self.attn(h1, h1, h1, key_padding_mask=key_padding_mask, attn_mask=attn_mask, need_weights=False)
        x = x + gate_msa * a_out
        h2 = self._modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp * self.mlp(h2)
        return x


def _history_time_feats(widths, t_f):
    """Build per-frame `(log1p(w/8), elap)` for `t_f` factual frames aligned with rollout `widths`."""
    b, t_w = widths.shape
    w_sum = widths.sum(dim=1, keepdim=True).clamp_min(1e-4)
    elap_w = widths.cumsum(dim=1) / w_sum
    w_log_w = torch.log1p(widths / 8.0)
    # Frame 0 is start state (w=0, elap=0); frames 1..t_f-1 align with widths[:, :t_f-1]
    zeros = widths.new_zeros((b, 1))
    if t_f - 1 == t_w:
        w_log = torch.cat([zeros, w_log_w], dim=1)
        elap = torch.cat([zeros, elap_w], dim=1)
    else:
        elap = torch.linspace(0.0, 1.0, t_f, device=widths.device, dtype=widths.dtype)[None].expand(b, -1)
        w_mean = w_log_w.mean(dim=1, keepdim=True).expand(b, t_f - 1)
        w_log = torch.cat([zeros, w_mean], dim=1)
    return torch.stack([w_log, elap], dim=-1)  # (B, T_f, 2)


class LeWMAdaLNARPredictorS52(nn.Module):
    """Repaired Permutation-Equivariant LeWM-Aligned AdaLN-Zero AR Transformer (~2.89M active params).

    - Strictly permutation-equivariant (ZERO fixed slot_emb!).
    - Encodes ALL `T_f=6` factual frames + velocities + `fa` + `widths` via temporal attention pool.
    - Pure graphless, zero-relative-geometry, zero-bilinear-operator standard Transformer.
    """

    def __init__(self, state_dim=9, attr_dim=17, action_dim=7, dim=160, depth=6, heads=8,
                 mlp_ratio=4.0, dropout=0.05, with_lookback=False):
        super().__init__()
        self.state_dim = state_dim
        self.attr_dim = attr_dim
        self.action_dim = action_dim
        self.dim = dim
        self.with_lookback = bool(with_lookback)

        # Full T_f=6 factual trajectory encoder per entity (permutation-equivariant across slots!)
        self.hist_step = nn.Sequential(
            nn.Linear(2 * state_dim + attr_dim + action_dim + 2, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.hist_att = nn.Linear(dim, 1)

        # Current state + pooled factual history + factual endpoint/vel summary -> token dim
        self.tok_enc = nn.Sequential(
            nn.Linear(state_dim * 3 + attr_dim + action_dim + dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.act_cond = nn.Sequential(
            nn.Linear(action_dim + 2, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.blocks = nn.ModuleList([
            _AdaLNZeroBlock(dim=dim, heads=heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        self.head = nn.Linear(dim, state_dim)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

        if self.with_lookback:
            self.lookback = nn.Sequential(
                nn.Linear(2 * state_dim + attr_dim + dim, dim),
                nn.GELU(),
                nn.Linear(dim, action_dim),
            )

    def _encode_history(self, fact, fa, attr, widths, valid):
        b, t_f, n, _ = fact.shape
        df = torch.cat([torch.zeros_like(fact[:, :1]), fact[:, 1:] - fact[:, :-1]], dim=1)
        tf = _history_time_feats(widths, t_f)[:, :, None, :].expand(b, t_f, n, 2)
        hi_in = torch.cat([
            symlog(fact),
            symlog(df),
            attr[:, None].expand(b, t_f, n, -1),
            fa[:, None].expand(b, t_f, n, -1),
            tf,
        ], dim=-1)
        h_seq = self.hist_step(hi_in)  # (B, T_f, N, D)
        att_w = self.hist_att(h_seq).softmax(dim=1)
        return (h_seq * att_w).sum(dim=1) * valid[..., None]  # (B, N, D)

    def forward(self, d, soft=0.0, **_kw):
        g = extract_generic(d, self.attr_dim)
        x0, attr, valid, fact, fa, act, rst = g['x'], g['attr'], g['valid'], g['fact'], g['fa'], g['a'], g['reset']
        b, k, n, _ = act.shape
        t_steps = d['widths'].size(1)

        hist_ctx = self._encode_history(fact, fa, attr, d['widths'], valid)  # (B, N, D)
        hist_bk = hist_ctx[:, None].expand(b, k, n, -1).flatten(0, 1)
        f_end = fact[:, -1:].expand(b, k, n, -1).flatten(0, 1)
        f_v = (fact[:, -1] - fact[:, -2])[:, None].expand(b, k, n, -1).flatten(0, 1)
        fa_bk = fa[:, None].expand(b, k, n, -1).flatten(0, 1)
        attr_bk = attr[:, None].expand(b, k, n, -1).flatten(0, 1)
        act_bk = act.flatten(0, 1)
        valid_bk = valid[:, None].expand(b, k, n).flatten(0, 1)
        kpm = valid_bk < 0.5

        w_t = d['widths'][:, None].expand(b, k, t_steps).flatten(0, 1)
        elap = w_t.cumsum(dim=1) / w_t.sum(dim=1, keepdim=True).clamp_min(1e-4)

        pose = (x0[:, None] + rst).flatten(0, 1)
        preds = []
        for ti in range(t_steps):
            h = self.tok_enc(torch.cat([
                symlog(pose), symlog(f_end), symlog(f_v), attr_bk, fa_bk, hist_bk,
            ], dim=-1))
            t_feat = torch.stack([torch.log1p(w_t[:, ti] / 8.0), elap[:, ti]], dim=-1)[:, None, :].expand(-1, n, -1)
            c = self.act_cond(torch.cat([act_bk, t_feat], dim=-1))
            for blk in self.blocks:
                h = blk(h, c, key_padding_mask=kpm)
            sh, sc = self.final_adaLN(c).chunk(2, dim=-1)
            h_fin = self.final_norm(h) * (1.0 + sc) + sh
            delta = self.head(h_fin) * valid_bk[..., None]
            pose = pose + delta
            preds.append(pose)

        pose_seq = torch.stack(preds, dim=1).unflatten(0, (b, k))
        out = dict(pose=pose_seq)
        if self.with_lookback:
            x_init = x0[:, None] + rst
            lb_in = torch.cat([
                symlog(x_init), symlog(pose_seq[:, :, -1] - x_init),
                attr[:, None].expand(b, k, n, -1),
                hist_ctx[:, None].expand(b, k, n, -1),
            ], dim=-1)
            out['lookback_a'] = self.lookback(lb_in) * valid[:, None, :, None]
        return out


class DINOWMStateTokenPredictor(nn.Module):
    """Repaired Permutation-Equivariant DINO-WM-State (Zhou et al., ICLR 2025 state adaptation, ~2.89M params).

    - Shared per-entity token projection across arbitrary slot counts `N` (ZERO fixed slot flattening!).
    - Block-causal spatiotemporal self-attention across `(T_hist + T_rollout) * N` tokens with strict
      `key_padding_mask` over invalid slots & explicit `d['widths']` time features.
    - Pure graphless, zero-relative-geometry, zero-bilinear-operator standard causal Transformer.
    """

    def __init__(self, state_dim=9, attr_dim=17, action_dim=7, d_model=224, nhead=8,
                 num_layers=5, dim_ff=768, dropout=0.05):
        super().__init__()
        self.state_dim = state_dim
        self.attr_dim = attr_dim
        self.action_dim = action_dim
        self.d_model = d_model

        # Per-entity token encoder: symlog(x)[9] + attr[17] + action[7] + time[2] + phase[1] = 36
        self.tok_enc = nn.Sequential(
            nn.Linear(state_dim + attr_dim + action_dim + 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # Temporal step embedding ONLY (shared identically across all entities at step t -> 100% permutation-equivariant!)
        self.time_emb = nn.Parameter(torch.randn(1, 16, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, state_dim)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def _block_causal_mask(t_len, n_nodes, device):
        """Block-causal mask over `(t_len * n_nodes)` tokens: frame `t` attends to all entities in frames `<= t`."""
        t_idx = torch.arange(t_len, device=device).repeat_interleave(n_nodes)
        return t_idx[:, None] < t_idx[None, :]  # True = masked out (future frame)

    def forward(self, d, soft=0.0, **_kw):
        g = extract_generic(d, self.attr_dim)
        x0, attr, valid, fact, fa, act, rst = g['x'], g['attr'], g['valid'], g['fact'], g['fa'], g['a'], g['reset']
        b, k, n, _ = act.shape
        t_f = fact.size(1)
        t_steps = d['widths'].size(1)

        # 1. Encode historical factual frames (B, T_f, N, D) -> broadcast to (BK, T_f, N, D)
        tf_hist = _history_time_feats(d['widths'], t_f)[:, :, None, :].expand(b, t_f, n, 2)
        ph_hist = fact.new_zeros((b, t_f, n, 1))
        hist_in = torch.cat([
            symlog(fact),
            attr[:, None].expand(b, t_f, n, -1),
            fa[:, None].expand(b, t_f, n, -1),
            tf_hist,
            ph_hist,
        ], dim=-1)
        hist_tok = self.tok_enc(hist_in) + self.time_emb[:, :t_f, :, :]  # (B, T_f, N, D)
        seq = hist_tok[:, None].expand(b, k, t_f, n, -1).flatten(0, 1)  # (BK, T_f, N, D)

        attr_bk = attr[:, None].expand(b, k, n, -1).flatten(0, 1)
        act_bk = act.flatten(0, 1)
        valid_bk = valid[:, None].expand(b, k, n).flatten(0, 1)
        kpm_frame = valid_bk < 0.5  # (BK, N)
        w_t = d['widths'][:, None].expand(b, k, t_steps).flatten(0, 1)
        elap = w_t.cumsum(dim=1) / w_t.sum(dim=1, keepdim=True).clamp_min(1e-4)

        pose = (x0[:, None] + rst).flatten(0, 1)
        preds = []
        ph_roll = pose.new_ones((b * k, n, 1))
        for ti in range(t_steps):
            t_feat = torch.stack([torch.log1p(w_t[:, ti] / 8.0), elap[:, ti]], dim=-1)[:, None, :].expand(-1, n, -1)
            cur_tok = self.tok_enc(torch.cat([symlog(pose), attr_bk, act_bk, t_feat, ph_roll], dim=-1))
            cur_tok = cur_tok + self.time_emb[:, t_f + ti, 0, :].unsqueeze(1)
            seq = torch.cat([seq, cur_tok[:, None, :, :]], dim=1)  # (BK, T_cur, N, D)
            t_cur = seq.size(1)
            seq_flat = seq.reshape(b * k, t_cur * n, self.d_model)
            kpm_all = kpm_frame[:, None, :].expand(b * k, t_cur, n).reshape(b * k, t_cur * n)
            cmask = self._block_causal_mask(t_cur, n, pose.device)
            h_all = self.tr(seq_flat, mask=cmask, src_key_padding_mask=kpm_all)
            h_last = self.out_norm(h_all[:, -n:, :])
            delta = self.head(h_last) * valid_bk[..., None]
            pose = pose + delta
            preds.append(pose)

        return dict(pose=torch.stack(preds, dim=1).unflatten(0, (b, k)))


class _SelectiveSSMCell(nn.Module):
    """Input-dependent gated diagonal Selective State-Space (Mamba-style) block per slot."""

    def __init__(self, d_model=216, d_state=64, dropout=0.05):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * d_model)
        self.dt_proj = nn.Linear(d_model, d_state)
        self.b_proj = nn.Linear(d_model, d_state)
        self.c_proj = nn.Linear(d_model, d_state)
        self.u_proj = nn.Linear(d_model, d_state)
        self.a_log = nn.Parameter(torch.log(torch.linspace(0.5, 4.0, d_state)))
        self.out_proj = nn.Sequential(
            nn.Linear(d_state, d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x, h_ssm):
        xn = self.norm(x)
        v, gate = self.in_proj(xn).chunk(2, dim=-1)
        dt = F.softplus(self.dt_proj(v)).clamp(1e-3, 2.0)
        a_bar = torch.exp(-dt * self.a_log.exp())
        b_u = dt * self.b_proj(v) * self.u_proj(v)
        h_next = a_bar * h_ssm + b_u
        y = self.out_proj(h_next * self.c_proj(v).sigmoid()) * F.silu(gate)
        return x + y, h_next


class SlotSSMPredictorS52(nn.Module):
    """Repaired Slot-SSM (Jiang et al., ICML 2024, ~2.89M active params) with aligned history `widths`."""

    def __init__(self, state_dim=9, attr_dim=17, action_dim=7, d_model=216, d_state=64,
                 n_layers=4, nhead=8, dropout=0.05):
        super().__init__()
        self.state_dim = state_dim
        self.attr_dim = attr_dim
        self.action_dim = action_dim
        self.d_model = d_model
        self.d_state = d_state
        self.n_layers = n_layers

        self.in_enc = nn.Sequential(
            nn.Linear(state_dim + attr_dim + action_dim + 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.ssm_layers = nn.ModuleList([_SelectiveSSMCell(d_model, d_state, dropout) for _ in range(n_layers)])
        self.attn_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.attns = nn.ModuleList([nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True) for _ in range(n_layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 3), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 3, d_model))
            for _ in range(n_layers)
        ])
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, state_dim))

    def _step_layers(self, x_tok, h_list, kpm):
        h_new = []
        h = x_tok
        for l_idx in range(self.n_layers):
            h, hs = self.ssm_layers[l_idx](h, h_list[l_idx])
            h_new.append(hs)
            hn = self.attn_norms[l_idx](h)
            ao, _ = self.attns[l_idx](hn, hn, hn, key_padding_mask=kpm, need_weights=False)
            h = h + ao
            h = h + self.ffns[l_idx](h)
        return h, h_new

    def forward(self, d, soft=0.0, **_kw):
        g = extract_generic(d, self.attr_dim)
        x0, attr, valid, fact, fa, act, rst = g['x'], g['attr'], g['valid'], g['fact'], g['fa'], g['a'], g['reset']
        b, k, n, _ = act.shape
        t_f = fact.size(1)
        t_steps = d['widths'].size(1)

        # 1. Encode factual history WITH real `d['widths']` time features!
        kpm_b = valid < 0.5
        h_list = [x0.new_zeros((b, n, self.d_state)) for _ in range(self.n_layers)]
        tf_hist = _history_time_feats(d['widths'], t_f)  # (B, T_f, 2)
        ph_h = x0.new_zeros((b, n, 1))
        for fi in range(t_f):
            t_feat = tf_hist[:, fi, None, :].expand(b, n, 2)
            tok = self.in_enc(torch.cat([symlog(fact[:, fi]), attr, fa, t_feat, ph_h], dim=-1))
            _, h_list = self._step_layers(tok, h_list, kpm_b)

        # 2. Roll out counterfactual actions
        h_bk = [h[:, None].expand(b, k, n, -1).flatten(0, 1) for h in h_list]
        pose = (x0[:, None] + rst).flatten(0, 1)
        attr_bk = attr[:, None].expand(b, k, n, -1).flatten(0, 1)
        act_bk = act.flatten(0, 1)
        valid_bk = valid[:, None].expand(b, k, n).flatten(0, 1)
        kpm_bk = valid_bk < 0.5
        w_t = d['widths'][:, None].expand(b, k, t_steps).flatten(0, 1)
        elap = w_t.cumsum(dim=1) / w_t.sum(dim=1, keepdim=True).clamp_min(1e-4)
        ph_r = pose.new_ones((b * k, n, 1))

        preds = []
        for ti in range(t_steps):
            t_feat = torch.stack([torch.log1p(w_t[:, ti] / 8.0), elap[:, ti]], dim=-1)[:, None, :].expand(-1, n, -1)
            tok = self.in_enc(torch.cat([symlog(pose), attr_bk, act_bk, t_feat, ph_r], dim=-1))
            h_out, h_bk = self._step_layers(tok, h_bk, kpm_bk)
            delta = self.head(h_out) * valid_bk[..., None]
            pose = pose + delta
            preds.append(pose)

        return dict(pose=torch.stack(preds, dim=1).unflatten(0, (b, k)))


class OfficialEGNNVelPredictor(nn.Module):
    """Repaired Official EGNN_vel Dynamics Predictor directly wrapping unmodified upstream `E_GCL_vel`
    (`vgsatorras/egnn @ e9ca6c0`, Satorras et al., ICML 2021, ~2.89M active params).

    Fixes ALL 6 verified defects of Stage 48/49 `OfficialEGNNPredictor`:
      1. Uses upstream `E_GCL_vel` with E(3)-equivariant 3D velocity + 3D action impulse vector channel.
      2. Strictly masks graph edges to `(valid_i & valid_j)` — ZERO edges touch invalid padding nodes!
      3. Disables `norm_diff=True, tanh=True` & `pos_scale=0.25` clamping (`coords_weight=1.0`).
      4. Feeds complete factual history `(fact[0..5], fa)` + `d['widths']` time features.
      5. Capacity matched to `~2.89M` active params, 0 dead params.
      6. Trained identically on full 13 domains with Stage 52 fair equal-exposure protocol.
    """

    def __init__(self, state_dim=9, attr_dim=17, action_dim=7, hidden_nf=304, n_layers=4, dropout=0.05):
        super().__init__()
        self.state_dim = state_dim
        self.attr_dim = attr_dim
        self.action_dim = action_dim
        self.hidden_nf = hidden_nf
        self.n_layers = n_layers

        # Full T_f=6 factual trajectory summary per entity (permutation-equivariant)
        self.hist_step = nn.Sequential(
            nn.Linear(2 * state_dim + attr_dim + action_dim + 2, hidden_nf // 2),
            nn.LayerNorm(hidden_nf // 2),
            nn.SiLU(),
            nn.Linear(hidden_nf // 2, hidden_nf // 2),
        )
        self.hist_att = nn.Linear(hidden_nf // 2, 1)

        # Node embedding for E_GCL_vel: vel(3) + rot6(6) + attr(17) + act(7) + fa(7) + t_feat(2) + hist(hidden_nf//2)
        in_node_nf = 3 + 6 + attr_dim + action_dim + action_dim + 2 + hidden_nf // 2
        self.node_emb = nn.Sequential(
            nn.Linear(in_node_nf, hidden_nf),
            nn.LayerNorm(hidden_nf),
            nn.SiLU(),
            nn.Linear(hidden_nf, hidden_nf),
        )
        # Learnable equivariant vector mixing weight combining current velocity + 3D action vector
        self.act_vec_gain = nn.Parameter(torch.tensor(0.5))
        self.vel_vec_gain = nn.Parameter(torch.tensor(1.0))

        # Unmodified upstream `E_GCL_vel` layers (norm_diff=False, tanh=False, attention=True, recurrent=True)
        self.layers = nn.ModuleList([
            E_GCL_vel(
                input_nf=hidden_nf,
                output_nf=hidden_nf,
                hidden_nf=hidden_nf,
                edges_in_d=0,
                act_fn=nn.SiLU(),
                recurrent=True,
                coords_weight=1.0,
                attention=True,
                norm_diff=False,
                tanh=False,
            )
            for _ in range(n_layers)
        ])
        self.rot_head = nn.Sequential(
            nn.LayerNorm(hidden_nf),
            nn.SiLU(),
            nn.Linear(hidden_nf, 6),
        )

    @staticmethod
    def _build_valid_edges(valid_bk):
        """Build directed edges ONLY between valid nodes `(valid_i & valid_j & i != j)` (ZERO padding edges!)."""
        bk, n = valid_bk.shape
        dev = valid_bk.device
        v = valid_bk > 0.5  # (BK, N)
        eye = torch.eye(n, device=dev, dtype=torch.bool)[None]
        pair_ok = v[:, :, None] & v[:, None, :] & (~eye)  # (BK, N, N)
        idx = pair_ok.nonzero(as_tuple=False)  # (E, 3): [batch_idx, i, j]
        if idx.numel() == 0:
            z = torch.zeros((0,), device=dev, dtype=torch.long)
            return [z, z]
        row = idx[:, 0] * n + idx[:, 1]
        col = idx[:, 0] * n + idx[:, 2]
        return [row, col]

    def forward(self, d, soft=0.0, **_kw):
        g = extract_generic(d, self.attr_dim)
        x0, attr, valid, fact, fa, act, rst = g['x'], g['attr'], g['valid'], g['fact'], g['fa'], g['a'], g['reset']
        b, k, n, _ = act.shape
        t_f = fact.size(1)
        t_steps = d['widths'].size(1)

        # Encode full T_f=6 factual trajectory + fa + widths (mask invalid padding slots BEFORE Linear -> 0.00e+00 pad leak!)
        v_fact = valid[:, None, :, None]
        fact_m = fact * v_fact
        fa_m = fa * valid[..., None]
        attr_m = attr * valid[..., None]
        df = torch.cat([torch.zeros_like(fact_m[:, :1]), fact_m[:, 1:] - fact_m[:, :-1]], dim=1)
        tf_h = _history_time_feats(d['widths'], t_f)[:, :, None, :].expand(b, t_f, n, 2)
        h_in = torch.cat([
            symlog(fact_m), symlog(df),
            attr_m[:, None].expand(b, t_f, n, -1),
            fa_m[:, None].expand(b, t_f, n, -1),
            tf_h,
        ], dim=-1)
        hs = self.hist_step(h_in)
        hist_ctx = (hs * self.hist_att(hs).softmax(dim=1)).sum(dim=1) * valid[..., None]

        bk = b * k
        cur = (x0[:, None] + rst).flatten(0, 1)  # (BK, N, 9)
        vel = (fact_m[:, -1, :, :3] - fact_m[:, -2, :, :3])[:, None].expand(b, k, n, 3).flatten(0, 1)
        attr_bk = attr_m[:, None].expand(b, k, n, -1).flatten(0, 1)
        fa_bk = fa_m[:, None].expand(b, k, n, -1).flatten(0, 1)
        act_bk = act.flatten(0, 1)
        hist_bk = hist_ctx[:, None].expand(b, k, n, -1).flatten(0, 1)
        valid_bk = valid[:, None].expand(b, k, n).flatten(0, 1)
        v_mask = valid_bk[..., None]

        w_t = d['widths'][:, None].expand(b, k, t_steps).flatten(0, 1)
        elap = w_t.cumsum(dim=1) / w_t.sum(dim=1, keepdim=True).clamp_min(1e-4)
        edges = self._build_valid_edges(valid_bk)

        # Zero out padded node coords/vels/features completely (and since 0 edges touch padded nodes,
        # padded nodes are 100% mathematically isolated from valid nodes!)
        act_xyz = (act_bk[..., 0:1] * act_bk[..., 1:4]) * v_mask
        poses = []
        for ti in range(t_steps):
            pos = cur[..., :3] * v_mask
            rot = cur[..., 3:9] * v_mask
            t_feat = torch.stack([torch.log1p(w_t[:, ti] / 8.0), elap[:, ti]], dim=-1)[:, None, :].expand(-1, n, -1)
            h_feat = self.node_emb(torch.cat([
                symlog(vel * v_mask), rot, attr_bk, act_bk, fa_bk, t_feat, hist_bk,
            ], dim=-1)) * v_mask

            # Equivariant 3D vector combining current velocity & applied 3D action impulse
            vel_eq = (self.vel_vec_gain * vel + self.act_vec_gain * act_xyz) * v_mask

            h_flat = h_feat.reshape(bk * n, self.hidden_nf)
            x_flat = pos.reshape(bk * n, 3).clone()
            v_flat = vel_eq.reshape(bk * n, 3)
            for layer in self.layers:
                h_flat, x_flat, _ = layer(h_flat, edges, x_flat, v_flat, edge_attr=None)

            next_pos = x_flat.reshape(bk, n, 3) * v_mask
            d_pos = (next_pos - pos) * v_mask
            next_rot = (rot + 0.1 * self.rot_head(h_flat.reshape(bk, n, self.hidden_nf))) * v_mask
            vel = d_pos
            cur = torch.cat([next_pos, next_rot], dim=-1)
            poses.append(cur)

        return dict(pose=torch.stack(poses, dim=1).unflatten(0, (b, k)))
