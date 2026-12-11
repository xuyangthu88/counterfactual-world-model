"""Stage 55 Primary-Source Verified Local State-Space Reproduction of Fork-JEPA (arXiv:2611.28350) & LeWM (arXiv:2603.19312).

Locally re-implemented against pinned LeWM (`https://github.com/lucas-maes/le-wm`, commit
`8edfeb336732b5f3ce7b8b210d0ba370a09e2cac`) module definitions (`SIGReg`, `ARPredictor`, `ConditionalBlock`,
`MLP` with `BatchNorm1d`, `Embedder`) and Fork-JEPA (`arXiv:2611.28350`) Algorithm S2
& Appendix B.1 / A.6 rules (local re-implementation, NOT imported from an upstream vision package).

Explicit State-Space Interface Boundary (per user instruction excluding raw images & ViT-Tiny):
  - Replaces ViT-Tiny pixel encoder with a monolithic MLP state encoder mapping train-standardized
    `official_obs (84D + obs_mask + domain_emb)` -> `192D` followed by official LeWM `BatchNorm1d` projector.
  - Strict TWO-PHASE Training Separation:
      Phase 1 (`PaperAlignedJEPA`): trained with **ZERO** state decoder/probe parameters or probe loss!
        * LeWM (`use_fork=False`):
            `L = L_pred + 0.09 * SIGReg(h.transpose(0, 1))`
            (targets retain gradients, verbatim `lucas-maes/le-wm@8edfeb33/train.py`!)
        * Fork-JEPA (`use_fork=True`):
            `L = L_pred + 0.09 * SIGReg(h.transpose(0, 1)) + lam_fork * L_fork + 1.0 * L_look`
            - `L_pred = mse(F(h[:, :3], a), h[:, 1:])` on logged behavior clips (`k=1`); targets RETAIN grad.
            - `L_look = mse(R(h[:, 1:], a), h[:, :3]) + mse(R(h[:, 2:], a[:, 1:]), h[:, 1:3])` ONLY on
              logged behavior clips (`k=1`; ZERO fork-branch lookback per App. A.6!); BOTH inputs and
              targets RETAIN grad (verbatim App. B.1 & Alg. S2!).
            - `L_fork = mse(dh_pred, dh)` on ONE-STEP fork pair `(k=1, k=2)` where `h_ctx = E(o_ctx)`
              RETAINS grad and **ONLY** `dh = (E(o_next) - E(o_alt)).detach()` is detached (verbatim App. B.1 & Alg. S2!).
            - `lam_sig = 0.09`, `lam_look = 1.0`, `lam_fork = 0.01` (verbatim Table S2 PushT & Cube manipulation setting).
      Phase 2 (`PostHocStateReadoutS55`): strictly separate module trained ONLY AFTER freezing all
        parameters of `(E, F, R)` (`requires_grad=False`, `eval()`, verified `0.0` parameter drift),
        mapping frozen latent `h_t` -> `obs_norm` solely so latent rollouts can be scored by official
        simulator rewards and evaluated for physical-state `R^2`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from whatif.stage55.official_rewards_s55 import (
    HIST_LEN,
    MAX_ACT_DIM,
    MAX_OBS_DIM,
    OFFICIAL_DOMAINS_S54,
)

N_DOMAINS = len(OFFICIAL_DOMAINS_S54)


def _modulate(x, shift, scale):
    """Exact AdaLN-Zero modulation (`lucas-maes/le-wm@8edfeb33/module.py:6-8`)."""
    return x * (1.0 + scale) + shift


class OfficialLeWMSIGReg(nn.Module):
    """Verbatim `SIGReg` from `lucas-maes/le-wm@8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/module.py:11-36`."""

    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = int(num_proj)
        t = torch.linspace(0.0, 3.0, int(knots), dtype=torch.float32)
        dt = 3.0 / (int(knots) - 1)
        weights = torch.full((int(knots),), 2.0 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer('t', t)
        self.register_buffer('phi', window)
        self.register_buffer('weights', weights * window)

    def forward(self, proj):
        """Step-wise SIGReg on `proj: (T, B, D)` (exact official signature)."""
        pf = proj.float()
        a_mat = torch.randn(pf.size(-1), self.num_proj, device=pf.device, dtype=torch.float32)
        a_mat = a_mat.div_(a_mat.norm(p=2, dim=0).clamp_min(1e-8))
        x_t = (pf @ a_mat).unsqueeze(-1) * self.t  # (T, B, M, K)
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()  # (T, M, K)
        statistic = (err @ self.weights) * float(pf.size(-2))  # (T, M)
        return statistic.mean()


class _LeWMFeedForward(nn.Module):
    """Verbatim `FeedForward` from `lucas-maes/le-wm@8edfeb33/module.py:38-53`."""

    def __init__(self, dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class _LeWMCausalAttention(nn.Module):
    """Verbatim `Attention` from `lucas-maes/le-wm@8edfeb33/module.py:56-85`."""

    def __init__(self, dim, heads=16, dim_head=64, dropout=0.1):
        super().__init__()
        inner_dim = int(dim_head) * int(heads)
        project_out = not (int(heads) == 1 and int(dim_head) == int(dim))
        self.heads = int(heads)
        self.dim_head = int(dim_head)
        self.dropout = float(dropout)
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out else nn.Identity()
        )

    def forward(self, x, causal=True):
        b, t, _ = x.shape
        x = self.norm(x)
        drop = self.dropout if self.training else 0.0
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.heads, self.dim_head).transpose(1, 2)
        k = k.view(b, t, self.heads, self.dim_head).transpose(1, 2)
        v = v.view(b, t, self.heads, self.dim_head).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=causal)
        out = out.transpose(1, 2).contiguous().view(b, t, self.heads * self.dim_head)
        return self.to_out(out)


class _LeWMConditionalBlock(nn.Module):
    """Verbatim AdaLN-Zero `ConditionalBlock` from `lucas-maes/le-wm@8edfeb33/module.py:88-112`."""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.1):
        super().__init__()
        self.attn = _LeWMCausalAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = _LeWMFeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c):
        sh_msa, sc_msa, g_msa, sh_mlp, sc_mlp, g_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + g_msa * self.attn(_modulate(self.norm1(x), sh_msa, sc_msa), causal=True)
        x = x + g_mlp * self.mlp(_modulate(self.norm2(x), sh_mlp, sc_mlp))
        return x


class _LeWMBNProjector(nn.Module):
    """Verbatim `MLP(..., norm_fn=BatchNorm1d)` projector from `lucas-maes/le-wm@8edfeb33/module.py:173-191`."""

    def __init__(self, input_dim=192, hidden_dim=2048, output_dim=192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        orig = x.shape[:-1]
        y = self.net(x.reshape(-1, x.size(-1)))
        return y.reshape(*orig, -1)


class _LeWMActionEmbedder(nn.Module):
    """Verbatim `Embedder` from `lucas-maes/le-wm@8edfeb33/module.py:148-170`."""

    def __init__(self, input_dim, emb_dim=192, mlp_scale=4):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, input_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(
            nn.Linear(input_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    def forward(self, x):
        # x: (B, T, A)
        xf = x.transpose(1, 2)
        xf = self.patch_embed(xf).transpose(1, 2)
        return self.embed(xf)


class PaperAlignedJEPA(nn.Module):
    """Pure-Latent State-Space LeWM (`arXiv:2603.19312`) & Fork-JEPA (`arXiv:2611.28350`).

    Contains ZERO state decoder/probe parameters! Only `(E, projector, action_encoder, ARPredictor,
    pred_proj)` (plus training-only `reverse_head` when `with_lookback=True`) exist in this model.
    """

    def __init__(
        self,
        obs_dim=MAX_OBS_DIM,
        act_dim=MAX_ACT_DIM,
        n_domains=N_DOMAINS,
        history_size=HIST_LEN,
        embed_dim=192,
        depth=6,
        heads=16,
        dim_head=64,
        mlp_dim=2048,
        proj_hidden=2048,
        dropout=0.1,
        with_lookback=False,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.n_domains = int(n_domains)
        self.history_size = int(history_size)
        self.embed_dim = int(embed_dim)
        self.with_lookback = bool(with_lookback)

        # Train-only per-domain z-score normalization buffers (fit strictly on train split; zero val/test leak!)
        self.register_buffer('obs_mean', torch.zeros(n_domains, obs_dim))
        self.register_buffer('obs_std', torch.ones(n_domains, obs_dim))

        # Monolithic state encoder (replaces ViT-Tiny per user no-vision instruction) + official LeWM BN projector!
        self.dom_emb = nn.Embedding(n_domains, 32)
        self.state_backbone = nn.Sequential(
            nn.Linear(obs_dim * 2 + 32, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
            nn.LayerNorm(embed_dim),  # Matches ViT final LN immediately before BN projector (LeWM Sec 3.1!)
        )
        self.projector = _LeWMBNProjector(embed_dim, proj_hidden, embed_dim)

        # Official LeWM action embedder (flat raw official action + domain embedding)
        self.action_encoder = _LeWMActionEmbedder(act_dim + 32, emb_dim=embed_dim, mlp_scale=4)

        # Official LeWM ARPredictor (AdaLN-Zero causal Transformer, depth=6, heads=16, dim_head=64, mlp_dim=2048)
        self.pos_embedding = nn.Parameter(torch.randn(1, history_size, embed_dim) * 0.02)
        self.blocks = nn.ModuleList([
            _LeWMConditionalBlock(embed_dim, heads, dim_head, mlp_dim, dropout=dropout)
            for _ in range(depth)
        ])
        self.pred_norm = nn.LayerNorm(embed_dim)
        self.pred_proj = _LeWMBNProjector(embed_dim, proj_hidden, embed_dim)

        # Exact Fork-JEPA training-only reverse head R_psi(h_{t+1}, a_t) -> h_hat_t (Sec 3.5 & Alg. S2)
        if self.with_lookback:
            self.reverse_head = nn.Sequential(
                nn.Linear(embed_dim + act_dim + 32, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Linear(512, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Linear(512, embed_dim),
            )

    def set_obs_norm(self, obs_mean, obs_std):
        self.obs_mean.copy_(obs_mean.to(self.obs_mean.device, self.obs_mean.dtype))
        self.obs_std.copy_(obs_std.to(self.obs_std.device, self.obs_std.dtype).clamp_min(1e-3))

    def normalize_obs(self, obs_pad, obs_mask, dom_id):
        mu = self.obs_mean[dom_id]
        sd = self.obs_std[dom_id]
        while mu.ndim < obs_pad.ndim:
            mu = mu.unsqueeze(-2)
            sd = sd.unsqueeze(-2)
        m = obs_mask
        while m.ndim < obs_pad.ndim:
            m = m.unsqueeze(-2)
        return ((obs_pad - mu) / sd).clamp(-15.0, 15.0) * m

    def denormalize_obs(self, obs_norm, obs_mask, dom_id):
        mu = self.obs_mean[dom_id]
        sd = self.obs_std[dom_id]
        while mu.ndim < obs_norm.ndim:
            mu = mu.unsqueeze(-2)
            sd = sd.unsqueeze(-2)
        m = obs_mask
        while m.ndim < obs_norm.ndim:
            m = m.unsqueeze(-2)
        return (obs_norm * sd + mu) * m

    def encode_obs(self, obs_pad, obs_mask, dom_id):
        """Encode raw official obs `(..., 84)` -> monolithic scene latent `h (..., 192)` via BN projector."""
        de = self.dom_emb(dom_id)
        while de.ndim < obs_pad.ndim:
            de = de.unsqueeze(-2)
        de = de.expand(*obs_pad.shape[:-1], -1)
        m = obs_mask
        while m.ndim < obs_pad.ndim:
            m = m.unsqueeze(-2)
        m = m.expand_as(obs_pad)
        o_n = self.normalize_obs(obs_pad, obs_mask, dom_id)
        feat = self.state_backbone(torch.cat([o_n, m, de], dim=-1))
        return self.projector(feat)

    def predict_window(self, h_ctx, a_ctx, dom_id):
        """Official LeWM `ARPredictor` + `pred_proj`: `(B, T, 192), (B, T, 9) -> (B, T, 192)` for `1 <= T <= L`."""
        b, t_len, _ = h_ctx.shape
        de = self.dom_emb(dom_id)[:, None, :].expand(b, t_len, -1)
        c = self.action_encoder(torch.cat([a_ctx, de], dim=-1))
        x = h_ctx + self.pos_embedding[:, :t_len, :]
        for blk in self.blocks:
            x = blk(x, c)
        x = self.pred_norm(x)
        return self.pred_proj(x)

    def lookback_predecessor(self, h_next, a_t, dom_id):
        """Exact Fork-JEPA reverse head `R_psi(h_{t+1}, a_t) -> h_hat_t` (Alg. S2 L1386-1387)."""
        de = self.dom_emb(dom_id)
        while de.ndim < h_next.ndim:
            de = de.unsqueeze(-2)
        de = de.expand(*h_next.shape[:-1], -1)
        return self.reverse_head(torch.cat([h_next, a_t, de], dim=-1))

    def rollout_latents(self, obs_hist, act_hist_raw, a_seq_raw, obs_mask, dom_id, hist_valid=None):
        """Autoregressively unroll `H` steps in monolithic 192D latent space (matching `le-wm@8edfeb33/jepa.py:55-100`).

        Cleanly handles `t=0` (`hist_valid=[0,0,1]`), `t=1` (`[0,1,1]`), and `t>=2` (`[1,1,1]`) without
        zero-padding dummy tokens by feeding the exact available prefix length `T_eff in {1, 2, 3}`
        into the causal `ARPredictor`, matching official `jepa.py` `emb[:, -HS:]`!
        """
        b, k_cnt, h_len, _ = a_seq_raw.shape
        # Check if all rows share the same valid history length (always true in batch_envs & dataset eval!)
        if hist_valid is not None:
            t_lens = (hist_valid > 0.5).sum(dim=-1).clamp(1, self.history_size)
            same_t = bool((t_lens == t_lens[0]).all().item())
            t_init = int(t_lens[0].item()) if same_t else self.history_size
        else:
            same_t = True
            t_init = self.history_size

        if same_t and t_init < self.history_size:
            o_init = obs_hist[:, -t_init:]                    # (B, t_init, 84)
            h_init = self.encode_obs(o_init, obs_mask, dom_id)  # (B, t_init, D)
            a_init = act_hist_raw[:, -(t_init - 1):] if t_init > 1 else act_hist_raw[:, :0]
        else:
            h_init = self.encode_obs(obs_hist, obs_mask, dom_id)  # (B, L, D)
            a_init = act_hist_raw
            t_init = self.history_size

        h_buf = h_init[:, None].expand(b, k_cnt, t_init, self.embed_dim).reshape(b * k_cnt, t_init, self.embed_dim)
        a_prev = a_init[:, None].expand(b, k_cnt, t_init - 1, self.act_dim).reshape(b * k_cnt, t_init - 1, self.act_dim)
        dom_bk = dom_id[:, None].expand(b, k_cnt).reshape(b * k_cnt)
        a_flat = a_seq_raw.reshape(b * k_cnt, h_len, self.act_dim)

        h_preds = []
        for hi in range(h_len):
            a_cur = a_flat[:, hi:hi + 1]  # (BK, 1, 9)
            a_win = torch.cat([a_prev, a_cur], dim=1)[:, -self.history_size:]  # (BK, T_cur, 9)
            h_win = h_buf[:, -self.history_size:]                              # (BK, T_cur, D)
            h_next = self.predict_window(h_win, a_win, dom_bk)[:, -1]          # (BK, D)
            h_preds.append(h_next)
            h_buf = torch.cat([h_buf, h_next[:, None]], dim=1)[:, -self.history_size:]
            a_prev = torch.cat([a_prev, a_cur], dim=1)[:, -(self.history_size - 1):]

        h_seq = torch.stack(h_preds, dim=1)  # (BK, H, D)
        return dict(
            h_seq=h_seq.unflatten(0, (b, k_cnt)),  # (B, K, H, D)
            h_t=h_init[:, -1],                     # (B, D) current root latent
        )


class PostHocStateReadoutS55(nn.Module):
    """Strictly Separate Phase-2 Post-Hoc State Readout Adapter (`D_phi(h_frozen) -> obs_norm`).

    Trained ONLY AFTER Phase 1 JEPA training is finished and all parameters of `PaperAlignedJEPA`
    are frozen (`requires_grad=False`, `eval()`). Never part of Phase 1 loss, optimizer, or grad-clip!
    """

    def __init__(self, embed_dim=192, obs_dim=MAX_OBS_DIM, n_domains=N_DOMAINS, hidden_dim=512):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.obs_dim = int(obs_dim)
        self.dom_emb = nn.Embedding(n_domains, 32)
        self.net = nn.Sequential(
            nn.Linear(embed_dim + 32, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, obs_dim),
        )

    def forward(self, h, obs_mask, dom_id):
        de = self.dom_emb(dom_id)
        while de.ndim < h.ndim:
            de = de.unsqueeze(-2)
        de = de.expand(*h.shape[:-1], -1)
        m = obs_mask
        while m.ndim < h.ndim:
            m = m.unsqueeze(-2)
        return self.net(torch.cat([h, de], dim=-1)) * m


def decode_rollout_with_readout(jepa_model, readout_head, obs_hist, act_hist_raw, a_seq_raw, obs_mask, dom_id, hist_valid=None):
    """Roll out frozen `PaperAlignedJEPA` latents and decode to official obs via post-hoc `PostHocStateReadoutS55`."""
    ro = jepa_model.rollout_latents(obs_hist, act_hist_raw, a_seq_raw, obs_mask, dom_id, hist_valid=hist_valid)
    h_seq = ro['h_seq']  # (B, K, H, D)
    h_t = ro['h_t']      # (B, D)
    # State-anchored delta readout: o_norm(t) + D_phi(h_hat_{t+h}) - D_phi(h_t)
    # ensures exact zero static offset at h=0 while using strictly post-hoc frozen latents!
    o_t_norm = jepa_model.normalize_obs(obs_hist[:, -1], obs_mask, dom_id)  # (B, 84)
    d_0 = readout_head(h_t, obs_mask, dom_id)[:, None, None, :]             # (B, 1, 1, 84)
    d_f = readout_head(h_seq, obs_mask, dom_id)                             # (B, K, H, 84)
    obs_norm_seq = o_t_norm[:, None, None, :] + (d_f - d_0)
    obs_seq = jepa_model.denormalize_obs(obs_norm_seq, obs_mask, dom_id)
    return dict(h_seq=h_seq, h_t=h_t, obs_norm_seq=obs_norm_seq, obs_seq=obs_seq)


def compute_paper_aligned_jepa_loss(
    model,
    sigreg_mod,
    batch,
    use_fork=True,
    lam_sig=0.09,
    lam_fork=0.01,
    lam_look=1.0,
    return_parts=False,
):
    """EXACT Verbatim Algorithm S2 (`arXiv:2611.28350`) & LeWM (`lucas-maes/le-wm@8edfeb33/train.py`) Loss!

    ZERO state-readout / decoder loss anywhere in this function!
      - Behavior batch: samples 1 independent contiguous 4-frame clip `(o_{s:s+4}, a_{s:s+3})` per
        logged trajectory `k=1` (matching Alg. S2 `o, a = D.sample(B)` without 5x correlated duplicates!).
        * `L_pred = mse(F(h[:, :3], a), h[:, 1:])`  (targets `h[:, 1:]` RETAIN gradients!)
        * `L_sig  = mean_d OfficialLeWMSIGReg(h_d.transpose(0, 1))` (exact official step-wise `SIGReg`
          computed per domain so EVERY domain matches isotropic `N(0, I)` without within-domain collapse!)
        * If `use_fork=False` (LeWM): `loss = L_pred + 0.09 * L_sig`.
      - Fork-JEPA (`use_fork=True`):
        * `L_look = mse(R(h[:, 1:], a), h[:, :3]) + mse(R(h[:, 2:], a[:, 1:]), h[:, 1:3])`
          (ONLY on logged behavior trajectory `k=1` per App. A.6; BOTH inputs & targets RETAIN gradients!)
        * One-step fork pair `(k=1, k=2)` from root `o_ctx = obs_hist`, `a_ctx = act_hist_raw`:
          - `h_ctx = E(o_ctx)` (encoded separately, retains gradients!)
          - `dh_pred = F(h_ctx, cat(a_ctx, a_1))[:, -1] - F(h_ctx, cat(a_ctx, a_2))[:, -1]`
          - `dh = (E(o_next_1) - E(o_next_2)).detach()` (**ONLY `dh` detached!**)
          - `L_fork = mse(dh_pred, dh)`
        * `loss = L_pred + 0.09 * L_sig + lam_fork * L_fork + 1.0 * L_look`.
    """
    obs_hist = batch['obs_hist']          # (B, 3, 84)
    act_hist_raw = batch['act_hist_raw']  # (B, 2, 9)
    a_raw_seq = batch['a_raw_seq']        # (B, 4, 5, 9)
    obs_fut = batch['obs_fut']            # (B, 4, 5, 84)
    obs_mask = batch['obs_mask']          # (B, 84)
    dom_id = batch['domain_id']           # (B,)

    b = obs_hist.size(0)
    # Contiguous 8-frame logged behavior trajectory `k = 1`
    o_beh = torch.cat([obs_hist, obs_fut[:, 1]], dim=1)          # (B, 8, 84)
    a_beh = torch.cat([act_hist_raw, a_raw_seq[:, 1]], dim=1)    # (B, 7, 9)

    # Sample 1 i.i.d. contiguous 4-frame clip `(B, 4, 84)` and 3-action clip `(B, 3, 9)` per episode
    # (deterministic `s=0` in eval() for zero-variance validation; uniform `s in 0..4` in train()!)
    n_clips = o_beh.size(1) - 3  # 5 possible starts
    if model.training:
        starts = torch.randint(0, n_clips, (b,), device=obs_hist.device)
        ar = torch.arange(b, device=obs_hist.device)
        o_clips = torch.stack([o_beh[ar, starts + k] for k in range(4)], dim=1)  # (B, 4, 84)
        a_clips = torch.stack([a_beh[ar, starts + k] for k in range(3)], dim=1)  # (B, 3, 9)
    else:
        o_clips = o_beh[:, :4]
        a_clips = a_beh[:, :3]

    h_clips = model.encode_obs(o_clips, obs_mask, dom_id)  # (B, 4, 192)

    # 1. Exact LeWM / Fork-JEPA Algorithm S2 behavior prediction loss (targets RETAIN gradients!)
    h_pred = model.predict_window(h_clips[:, :3], a_clips, dom_id)  # (B, 3, 192)
    l_pred = F.mse_loss(h_pred, h_clips[:, 1:])

    # 2. Exact Official LeWM step-wise SIGReg computed PER DOMAIN on `(T=4, B_dom, D=192)`
    #    (prevents multi-domain models from satisfying global Gaussianity via domain separation while collapsing within-domain!)
    sig_terms = []
    for d_val in dom_id.unique():
        sel = (dom_id == d_val)
        if int(sel.sum().item()) >= 4:
            sig_terms.append(sigreg_mod(h_clips[sel].transpose(0, 1)))
    l_sig = torch.stack(sig_terms).mean() if sig_terms else sigreg_mod(h_clips.transpose(0, 1))

    if not use_fork:
        loss = l_pred + float(lam_sig) * l_sig
        if return_parts:
            return loss, dict(l_pred=l_pred, l_sig=l_sig)
        return loss

    # 3. Exact Fork-JEPA Algorithm S2 Behavior Lookback (behavior k=1 ONLY; BOTH inputs & targets RETAIN gradients!)
    if float(lam_look) > 0.0 and model.with_lookback:
        l_look = (
            F.mse_loss(model.lookback_predecessor(h_clips[:, 1:], a_clips, dom_id), h_clips[:, :3])
            + F.mse_loss(model.lookback_predecessor(h_clips[:, 2:], a_clips[:, 1:], dom_id), h_clips[:, 1:3])
        )
    else:
        l_look = l_pred.new_zeros(())

    # 4. Exact Fork-JEPA Algorithm S2 One-Step Fork-Pair Loss (ONLY `dh` detached; `h_ctx` retains gradients!)
    # Encode `o_ctx = obs_hist` separately (Alg. S2 L1390) so BatchNorm stats never leak future `obs_fut` into `h_ctx`!
    h_ctx = model.encode_obs(obs_hist, obs_mask, dom_id)  # root clip o_{t-2:t}, gradient KEPT!
    a_logged_1 = torch.cat([act_hist_raw, a_raw_seq[:, 1, 0:1]], dim=1)  # (B, 3, 9)
    a_alt_1 = torch.cat([act_hist_raw, a_raw_seq[:, 2, 0:1]], dim=1)     # (B, 3, 9)
    dh_pred = (
        model.predict_window(h_ctx, a_logged_1, dom_id)[:, -1]
        - model.predict_window(h_ctx, a_alt_1, dom_id)[:, -1]
    )
    # Measured 1-step fork difference: ONLY this target is detached (`stop-gradient`, Alg. S2 L1392)!
    # Encode both `o_next` (k=1) and `o_alt` (k=2) together in one `no_grad` call for symmetric BN stats & exact stop-grad!
    with torch.no_grad():
        o_pair_1 = torch.stack([obs_fut[:, 1, 0], obs_fut[:, 2, 0]], dim=1)  # (B, 2, 84)
        h_pair_1 = model.encode_obs(o_pair_1, obs_mask, dom_id)              # (B, 2, 192)
        dh_true = (h_pair_1[:, 0] - h_pair_1[:, 1]).detach()
    l_fork = F.mse_loss(dh_pred, dh_true)

    loss = l_pred + float(lam_sig) * l_sig + float(lam_fork) * l_fork + float(lam_look) * l_look
    if return_parts:
        return loss, dict(l_pred=l_pred, l_sig=l_sig, l_fork=l_fork, l_look=l_look)
    return loss
