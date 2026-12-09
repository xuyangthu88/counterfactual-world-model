"""Stage 51 Graphless Standard Transformer & 2024-2026 Classic World-Model Baselines.

Strictly replaces self-constructed `CF-JEPA Dense` / `Fork-JEPA Dense` with pure graphless,
zero-relative-geometry, zero-bilinear-operator standard dynamics predictors aligned to
2024-2026 literature:

  1. `LeWMAdaLNARPredictor` (`lewm_adaln_ar`, `cf_jepa_adaln`, `fork_jepa_adaln`):
     - Directly aligned to LeWorldModel (LeWM, Maes/LeCun et al., 2026) autoregressive
       latent dynamics predictor: 6-layer Transformer, 16 heads, dim=192 (~4.3M params),
       strictly zero-initialized AdaLN-Zero action conditioning (`SiLU -> Linear(d, 6d)`),
       causal rollout over steps `t=1..5`, ZERO graph adjacency, ZERO explicit relative
       geometry (`x_j - x_i`), ZERO bilinear outer-product operators.
     - `cf_jepa_adaln`: verbatim CF-JEPA Eq. 2 linear factual residual reuse on `lewm_adaln_ar`.
     - `fork_jepa_adaln`: verbatim Fork-JEPA multi-branch action-contrastive + action-lookback
       objective trained on `lewm_adaln_ar`.

  2. `DINOWMStatePredictor` (`dino_wm_state`, Zhou et al., ICLR 2025 — state-space adaptation):
     - Standard causal Transformer dynamics predictor that concatenates multi-step state
       history tokens and action tokens along a flat causal sequence (no frozen DINOv2
       image encoder, no graph, no relative geometry, ~3.4M params).

  3. `SlotSSMPredictor` (`slot_ssm`, Jiang et al., ICML 2024 — Modular Selective State-Space Model):
     - Per-slot gated diagonal Selective State-Space (Mamba-style) temporal recurrence +
       standard cross-slot self-attention, ZERO explicit graph edge gating, ZERO relative
       geometry or bilinear action-displacement operators (~2.9M params).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from whatif.neural_scm.model import extract_generic, symlog


class _AdaLNZeroBlock(nn.Module):
    """Exact LeWM / DiT AdaLN-Zero Transformer block (zero-initialized 6-way modulation)."""

    def __init__(self, dim=192, heads=16, mlp_ratio=4.0, dropout=0.05):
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
        # Strictly zero-initialized AdaLN-Zero conditioning: (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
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


class LeWMAdaLNARPredictor(nn.Module):
    """LeWM-aligned AdaLN-Zero Autoregressive Transformer Predictor (6L, 16H, dim=192, ~4.3M params).

    Pure graphless, zero-relative-geometry, zero-bilinear-operator standard Transformer:
      - Encodes each entity's factual history sequence & current state via linear/MLP projection.
      - Conditions every Transformer layer strictly via zero-initialized AdaLN-Zero action+time
        embeddings (aligned with LeWorldModel, Maes et al., 2026).
      - Autoregressively predicts `t = 1..5` state increments.
      - Optional `with_lookback=True` attaches Fork-JEPA's inverse action-lookback head.
    """

    def __init__(self, state_dim=9, attr_dim=17, action_dim=7, dim=192, depth=6, heads=16,
                 mlp_ratio=4.0, dropout=0.05, with_lookback=False):
        super().__init__()
        self.state_dim = state_dim
        self.attr_dim = attr_dim
        self.action_dim = action_dim
        self.dim = dim
        self.with_lookback = bool(with_lookback)

        # Pure per-token input projection (ZERO pairwise relative geometry, ZERO bilinear outer product!)
        # Concatenates current pose(9) + attr(17) + factual start/end/vel summary(27) + factual action(7) = 60
        self.tok_enc = nn.Sequential(
            nn.Linear(state_dim * 4 + attr_dim + action_dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        # Action + step-time conditioning embedding for AdaLN-Zero
        self.act_cond = nn.Sequential(
            nn.Linear(action_dim + 2, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.slot_emb = nn.Parameter(torch.randn(1, 16, dim) * 0.02)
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
                nn.Linear(2 * state_dim + attr_dim, dim),
                nn.GELU(),
                nn.Linear(dim, action_dim),
            )

    def forward(self, d, soft=0.0, **_kw):
        g = extract_generic(d, self.attr_dim)
        x0 = g['x']                                           # (B, N, 9)
        attr = g['attr']                                      # (B, N, 17)
        valid = g['valid']                                    # (B, N)
        fact = g['fact']                                      # (B, T_f+1, N, 9)
        fa = g['fa']                                          # (B, N, 7)
        act = g['a']                                          # (B, K, N, 7)
        rst = g['reset']                                      # (B, K, N, 9)
        b, k, n, _ = act.shape
        t_steps = d['widths'].size(1)

        # Broadcast to (B*K, N, ...)
        pose = (x0[:, None] + rst).flatten(0, 1)              # (BK, N, 9)
        f_start = fact[:, 0:1].expand(b, k, n, -1).flatten(0, 1)
        f_end = fact[:, -1:].expand(b, k, n, -1).flatten(0, 1)
        f_v = (fact[:, -1] - fact[:, -2])[:, None].expand(b, k, n, -1).flatten(0, 1)
        fa_bk = fa[:, None].expand(b, k, n, -1).flatten(0, 1)
        attr_bk = attr[:, None].expand(b, k, n, -1).flatten(0, 1)
        act_bk = act.flatten(0, 1)                            # (BK, N, 7)
        valid_bk = valid[:, None].expand(b, k, n).flatten(0, 1)
        kpm = valid_bk < 0.5                                  # True = pad
        w_t = d['widths'][:, None].expand(b, k, t_steps).flatten(0, 1)
        w_sum = w_t.sum(dim=1, keepdim=True).clamp_min(1e-4)
        elap = w_t.cumsum(dim=1) / w_sum

        slot_e = self.slot_emb[:, :n, :]
        preds = []
        # Autoregressive rollout over t = 0 .. t_steps - 1
        for ti in range(t_steps):
            h = self.tok_enc(torch.cat([
                symlog(pose), symlog(f_start), symlog(f_end), symlog(f_v), attr_bk, fa_bk,
            ], dim=-1)) + slot_e
            t_feat = torch.stack([
                torch.log1p(w_t[:, ti] / 8.0), elap[:, ti],
            ], dim=-1)[:, None, :].expand(-1, n, -1)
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
            x_init = (x0[:, None] + rst)
            lb_in = torch.cat([
                symlog(x_init), symlog(pose_seq[:, :, -1] - x_init),
                attr[:, None].expand(b, k, n, -1),
            ], dim=-1)
            out['lookback_a'] = self.lookback(lb_in) * valid[:, None, :, None]
        return out


class DINOWMStatePredictor(nn.Module):
    """DINO-WM-State (Zhou et al., ICLR 2025 — state-space adaptation without frozen DINOv2 encoder).

    Standard causal Transformer world model: concatenates historical factual state frames +
    step-wise action tokens into a causal temporal sequence, applying standard multi-head
    causal attention across time & entities (ZERO graph structure, ZERO relative geometry,
    ZERO bilinear operators; ~3.4M params).
    """

    def __init__(self, state_dim=9, attr_dim=17, action_dim=7, d_model=256, nhead=8,
                 num_layers=4, dim_ff=768, dropout=0.05):
        super().__init__()
        self.state_dim = state_dim
        self.attr_dim = attr_dim
        self.action_dim = action_dim
        self.d_model = d_model

        # Frame-level flattened token encoder (concatenates state + action per frame, DINO-WM style)
        # Uses fixed max_n=6 slots projected per frame so causal temporal attention runs over T_hist + T_pred frames!
        self.max_n = 6
        frame_in = self.max_n * (state_dim + attr_dim + action_dim)
        self.frame_enc = nn.Sequential(
            nn.Linear(frame_in, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, self.max_n * state_dim)

    def _pad_n(self, t):
        n = t.size(-2)
        if n == self.max_n:
            return t
        if n > self.max_n:
            return t[..., :self.max_n, :]
        pad = t.new_zeros(*t.shape[:-2], self.max_n - n, t.size(-1))
        return torch.cat([t, pad], dim=-2)

    def forward(self, d, soft=0.0, **_kw):
        g = extract_generic(d, self.attr_dim)
        x0, attr, valid, fact, fa, act, rst = g['x'], g['attr'], g['valid'], g['fact'], g['fa'], g['a'], g['reset']
        b, k, n, _ = act.shape
        t_f = fact.size(1)                                    # typically 6 (t_0..t_5)
        t_steps = d['widths'].size(1)                         # 5

        attr_p = self._pad_n(attr)[:, None].expand(b, k, -1, -1).flatten(0, 1)
        fa_p = self._pad_n(fa)[:, None].expand(b, k, -1, -1).flatten(0, 1)
        act_p = self._pad_n(act.flatten(0, 1))
        valid_bk = valid[:, None].expand(b, k, n).flatten(0, 1)

        # Build historical context frame tokens (frames 0..t_f-1 conditioned on factual action fa)
        hist_toks = []
        fact_bk = self._pad_n(fact[:, None].expand(b, k, t_f, n, -1).flatten(0, 1))
        for fi in range(t_f):
            ft = torch.cat([symlog(fact_bk[:, fi]), attr_p, fa_p], dim=-1).flatten(-2)
            hist_toks.append(self.frame_enc(ft))
        seq = torch.stack(hist_toks, dim=1)                   # (BK, T_f, D)

        pose = (x0[:, None] + rst).flatten(0, 1)
        preds = []
        # Autoregressive causal prediction over rollout steps ti = 0..t_steps-1
        for ti in range(t_steps):
            cur_p = self._pad_n(pose)
            cur_tok = self.frame_enc(torch.cat([symlog(cur_p), attr_p, act_p], dim=-1).flatten(-2))[:, None, :]
            seq_in = torch.cat([seq, cur_tok], dim=1)
            l_seq = seq_in.size(1)
            causal_mask = torch.triu(torch.ones((l_seq, l_seq), device=pose.device, dtype=torch.bool), diagonal=1)
            h_seq = self.tr(seq_in + self.pos_emb[:, :l_seq], mask=causal_mask)
            h_last = self.out_norm(h_seq[:, -1])
            delta = self.head(h_last).view(b * k, self.max_n, self.state_dim)[:, :n, :] * valid_bk[..., None]
            pose = pose + delta
            preds.append(pose)
            seq = seq_in

        return dict(pose=torch.stack(preds, dim=1).unflatten(0, (b, k)))


class _SelectiveSSMCell(nn.Module):
    """Input-dependent gated diagonal Selective State-Space (Mamba-style) block per slot."""

    def __init__(self, d_model=192, d_state=64, dropout=0.05):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * d_model)
        # Input-dependent discretization step Delta, B, C (selective SSM core)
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
        # x: (BK, N, D), h_ssm: (BK, N, d_state)
        xn = self.norm(x)
        v, gate = self.in_proj(xn).chunk(2, dim=-1)
        dt = F.softplus(self.dt_proj(v)).clamp(1e-3, 2.0)
        a_bar = torch.exp(-dt * self.a_log.exp())
        b_u = dt * self.b_proj(v) * self.u_proj(v)
        h_next = a_bar * h_ssm + b_u
        y = self.out_proj(h_next * self.c_proj(v).sigmoid()) * F.silu(gate)
        return x + y, h_next


class SlotSSMPredictor(nn.Module):
    """Slot-SSM (Jiang et al., ICML 2024): Modular Selective State-Space Object-Centric World Model.

    Combines per-slot selective SSM temporal recurrence (reading factual history then rolling out
    counterfactual actions) with standard cross-slot self-attention (ZERO explicit causal graph
    gating, ZERO relative geometry `x_j - x_i`, ZERO bilinear action-displacement operators; ~2.9M params).
    """

    def __init__(self, state_dim=9, attr_dim=17, action_dim=7, d_model=192, d_state=64,
                 n_layers=3, nhead=6, dropout=0.05):
        super().__init__()
        self.state_dim = state_dim
        self.attr_dim = attr_dim
        self.action_dim = action_dim
        self.d_model = d_model
        self.d_state = d_state
        self.n_layers = n_layers

        self.in_enc = nn.Sequential(
            nn.Linear(state_dim + attr_dim + action_dim + 2, d_model),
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

        # 1. Encode factual history through per-slot Selective SSM ONCE (B, N, d_state)
        kpm_b = valid < 0.5
        h_list = [x0.new_zeros((b, n, self.d_state)) for _ in range(self.n_layers)]
        t_zero = x0.new_zeros((b, n, 2))
        for fi in range(t_f):
            t_feat = t_zero.clone()
            t_feat[..., 1] = float(fi) / max(1, t_f - 1)
            tok = self.in_enc(torch.cat([symlog(fact[:, fi]), attr, fa, t_feat], dim=-1))
            _, h_list = self._step_layers(tok, h_list, kpm_b)

        # 2. Tile hidden SSM states to (B*K, N, d_state) and roll out counterfactual actions
        h_bk = [h[:, None].expand(b, k, n, -1).flatten(0, 1) for h in h_list]
        pose = (x0[:, None] + rst).flatten(0, 1)
        attr_bk = attr[:, None].expand(b, k, n, -1).flatten(0, 1)
        act_bk = act.flatten(0, 1)
        valid_bk = valid[:, None].expand(b, k, n).flatten(0, 1)
        kpm_bk = valid_bk < 0.5
        w_t = d['widths'][:, None].expand(b, k, t_steps).flatten(0, 1)
        elap = w_t.cumsum(dim=1) / w_t.sum(dim=1, keepdim=True).clamp_min(1e-4)

        preds = []
        for ti in range(t_steps):
            t_feat = torch.stack([torch.log1p(w_t[:, ti] / 8.0), elap[:, ti]], dim=-1)[:, None, :].expand(-1, n, -1)
            tok = self.in_enc(torch.cat([symlog(pose), attr_bk, act_bk, t_feat], dim=-1))
            h_out, h_bk = self._step_layers(tok, h_bk, kpm_bk)
            delta = self.head(h_out) * valid_bk[..., None]
            pose = pose + delta
            preds.append(pose)

        return dict(pose=torch.stack(preds, dim=1).unflatten(0, (b, k)))
