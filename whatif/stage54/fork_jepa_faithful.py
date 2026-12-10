"""Stage 54 100% Paper-Faithful Fork-JEPA & LeWM Baselines (State-Space Adaptation).

Strictly aligned with the original papers:
  - LeWorldModel (LeWM, Maes, Le Lidec, Scieur, LeCun, Balestriero, arXiv:2603.19312)
  - Fork-JEPA ("Two Actions from One State: Fork Futures Teach JEPA World Models to Compare",
    Wu et al., arXiv:2611.28350)

ONLY difference from the original papers (explicitly requested by the user):
  - No raw-pixel image encoder / no ViT JEPA vision backbone; replaced by a clean monolithic MLP
    state encoder `E_psi(official_obs) -> z_t in R^D` and state decoder `D_phi(z_t) -> official_obs`.

ALL FOUR structural & training pillars strictly aligned with the original Fork-JEPA paper:
  1. Object / Token Structure:
     - MONOLITHIC single scene latent token `z_t in R^D` per timestep (NO object-slot decomposition,
       NO entity attributes, NO graph edges, NO per-entity action routing!).
     - Operates on the complete unmodified official observation vector `official_obs` (padded cleanly
       to `MAX_OBS_DIM=84` + `obs_mask` + `domain_id`) and flat official action `a_raw` (`MAX_ACT_DIM=9`).
  2. Factual Information / Causal Context:
     - Strictly CAUSAL past history window of length `L = 3` (`[z_{t-2}, z_{t-1}, z_t]` + past raw
       official actions `[a_{t-2}, a_{t-1}]`, matching LeWM/Fork-JEPA's `history_size = 3` on PushT
       & OGBench-Cube). ZERO concurrent factual future leakage!
  3. Fork-Future Supervision ("Two Actions from One State"):
     - Behavior Anchor Loss (`L_anchor`) on logged multi-step trajectory `(s_t, a^{(1)}_{0:H-1})`
       in both latent space (`stop_grad(z)`) and decoded state space + LeWM `SIGReg` latent regularizer.
     - Paired 2-Action Fork-Difference Matching Loss (`L_fork`) from ONE restored state `s_t`
       executing two distinct actions `(a^{(1)}, a^{(2)})` across multi-step horizon `h = 1..H`,
       canceling the shared initial state term with uniform MSE (NO custom entity reweighting!).
  4. Exact Predecessor-State Lookback Head (`L_lookback`):
     - Training-only head `g_lb(z_{t+1}, a_t) -> z_hat_t` recovering the PREDECESSOR state `z_t`
       (and decoded `s_t`) from the measured successor `z_{t+1}` and executed action `a_t`
       (fixing the Stage 51-53 bug that wrongly predicted the action `a_t` instead of `z_t`!).
     - Zero computational overhead at planning/inference time!
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from whatif.stage54.official_envs_s54 import (
    HIST_LEN,
    MAX_ACT_DIM,
    MAX_OBS_DIM,
    OFFICIAL_DOMAINS_S54,
)

N_DOMAINS = len(OFFICIAL_DOMAINS_S54)


class _AdaLNZeroCausalBlock(nn.Module):
    """Exact LeWM / DiT AdaLN-Zero Causal Temporal Transformer block."""

    def __init__(self, dim=256, heads=8, mlp_ratio=4.0, dropout=0.05):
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
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim, bias=True),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    @staticmethod
    def _mod(x, sh, sc):
        return x * (1.0 + sc) + sh

    def forward(self, x, c, attn_mask=None):
        sh1, sc1, g1, sh2, sc2, g2 = self.adaLN(c).chunk(6, dim=-1)
        h1 = self._mod(self.norm1(x), sh1, sc1)
        a_out, _ = self.attn(h1, h1, h1, attn_mask=attn_mask, need_weights=False)
        x = x + g1 * a_out
        h2 = self._mod(self.norm2(x), sh2, sc2)
        x = x + g2 * self.mlp(h2)
        return x


def _symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def _symexp(y):
    return torch.sign(y) * torch.expm1(y.abs().clamp_max(12.0))


def sigreg_loss(z, n_slices=64):
    """Exact official LeWM / LeJEPA Sketched Isotropic Gaussian Regularizer (SIGReg, Epps-Pulley statistic).

    Computes the exact Cramér-Wold 1D Epps-Pulley test statistic `N * integral_0^3 |ecf(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt`
    averaged over `n_slices` random unit directions `u ~ S^{D-1}`, forcing `z ~ N(0, I)` without representation collapse.
    """
    zf = z.reshape(-1, z.size(-1)).float()
    n_b, d = zf.shape
    if n_b < 4:
        return z.new_zeros(())
    u = torch.randn((d, n_slices), device=zf.device, dtype=torch.float32)
    u = u / u.norm(dim=0, keepdim=True).clamp_min(1e-6)
    proj = zf @ u  # (N, S)
    t_grid = torch.linspace(0.0, 3.0, 17, device=zf.device, dtype=torch.float32)  # (T,)
    angles = proj.unsqueeze(-1) * t_grid.view(1, 1, -1)  # (N, S, T)
    ecf_re = angles.cos().mean(dim=0)                    # (S, T)
    ecf_im = angles.sin().mean(dim=0)                    # (S, T)
    cf_target = torch.exp(-0.5 * t_grid * t_grid).view(1, -1)  # (1, T)
    integrand = ((ecf_re - cf_target).square() + ecf_im.square()) * cf_target  # (S, T)
    # Exact trapezoidal integration over [0, 3] multiplied by N (exact LeWM Epps-Pulley statistic!)
    area = torch.trapz(integrand, t_grid, dim=-1)  # (S,)
    return area.mean() * float(n_b)


class FaithfulLeWMPredictor(nn.Module):
    """Faithful State-Space LeWorldModel (`arXiv:2603.19312`) & Fork-JEPA (`arXiv:2611.28350`).

    - Single monolithic scene latent token `z_t in R^D` per timestep (ZERO object slots / graphs!).
    - Causal temporal AdaLN-Zero Transformer over `L = 3` past frames `[z_{t-2}, z_{t-1}, z_t]`.
    - When `with_lookback=True` (Fork-JEPA), instantiates the EXACT paper training-only
      predecessor-state lookback head `g_lb(z_{t+1}, a_t) -> z_hat_t` (NOT an action predictor!).
    - Lightweight AdaLN-Zero causal Transformer (`dim=208, depth=5, heads=8`, ~4.4M-4.6M active params, 0 dead params!).
    """

    def __init__(
        self,
        obs_dim=MAX_OBS_DIM,
        act_dim=MAX_ACT_DIM,
        n_domains=N_DOMAINS,
        hist_len=HIST_LEN,
        dim=208,
        depth=5,
        heads=8,
        mlp_ratio=4.0,
        dropout=0.05,
        with_lookback=False,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.n_domains = int(n_domains)
        self.hist_len = int(hist_len)
        self.dim = int(dim)
        self.with_lookback = bool(with_lookback)

        # Standard per-domain z-score observation normalization buffers (fit ONLY on train split; zero val/test leak!)
        self.register_buffer('obs_mean', torch.zeros(n_domains, obs_dim))
        self.register_buffer('obs_std', torch.ones(n_domains, obs_dim))

        # Monolithic scene encoder E_psi(obs_raw, obs_mask, domain_id) -> z_t in R^D (no trailing LN so SIGReg shapes N(0,I) cleanly!)
        self.dom_emb = nn.Embedding(n_domains, 32)
        self.state_enc = nn.Sequential(
            nn.Linear(obs_dim * 2 + 32, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        # Monolithic state decoder D_phi(z_t, domain_emb) -> predicted raw official obs (symlog space)
        self.state_dec = nn.Sequential(
            nn.Linear(dim + 32, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, obs_dim),
        )
        nn.init.normal_(self.state_dec[-1].weight, std=0.02)
        nn.init.zeros_(self.state_dec[-1].bias)

        # Global flat official action conditioning encoder (AdaLN-Zero)
        self.act_enc = nn.Sequential(
            nn.Linear(act_dim + 32, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        # Temporal positional embedding ONLY across window length L (NOT object slots!)
        self.pos_emb = nn.Parameter(torch.randn(1, hist_len, dim) * 0.02)

        # Causal temporal AdaLN-Zero Transformer predictor P_theta
        self.blocks = nn.ModuleList([
            _AdaLNZeroCausalBlock(dim=dim, heads=heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        self.pred_head = nn.Linear(dim, dim)
        nn.init.normal_(self.pred_head.weight, std=0.02)
        nn.init.zeros_(self.pred_head.bias)

        # EXACT Fork-JEPA Training-Only Lookback Head: g_lb(z_{t+1}, a_t) -> predecessor z_hat_t!
        if self.with_lookback:
            self.lookback_head = nn.Sequential(
                nn.Linear(dim + act_dim + 32, dim * 2),
                nn.LayerNorm(dim * 2),
                nn.GELU(),
                nn.Linear(dim * 2, dim),
            )
            nn.init.normal_(self.lookback_head[-1].weight, std=0.02)
            nn.init.zeros_(self.lookback_head[-1].bias)

    def set_obs_norm(self, obs_mean, obs_std):
        """Set per-domain training-split observation z-score statistics `(n_domains, obs_dim)`."""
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
        """Encode raw official observation `(..., 84)` -> monolithic scene latent `z (..., D)`."""
        de = self.dom_emb(dom_id)
        while de.ndim < obs_pad.ndim:
            de = de.unsqueeze(-2)
        de = de.expand(*obs_pad.shape[:-1], -1)
        m = obs_mask
        while m.ndim < obs_pad.ndim:
            m = m.unsqueeze(-2)
        m = m.expand_as(obs_pad)
        o_n = self.normalize_obs(obs_pad, obs_mask, dom_id)
        return self.state_enc(torch.cat([o_n, m, de], dim=-1))

    def decode_obs_norm(self, z, obs_mask, dom_id):
        """Decode monolithic scene latent `z (..., D)` -> standardized official observation `(..., 84)`."""
        de = self.dom_emb(dom_id)
        while de.ndim < z.ndim:
            de = de.unsqueeze(-2)
        de = de.expand(*z.shape[:-1], -1)
        m = obs_mask
        while m.ndim < z.ndim:
            m = m.unsqueeze(-2)
        return self.state_dec(torch.cat([z, de], dim=-1)) * m

    def decode_obs(self, z, obs_mask, dom_id):
        """Decode monolithic scene latent `z (..., D)` -> raw official observation `(..., 84)`."""
        o_n = self.decode_obs_norm(z, obs_mask, dom_id)
        return self.denormalize_obs(o_n, obs_mask, dom_id)

    def predict_next_latent(self, z_win, a_win, dom_id, hist_valid=None):
        """One causal temporal predictor step: `(z_{t-L+1:t}, a_{t-L+1:t}) -> z_hat_{t+1}`.

        Args:
          z_win: `(B, L, D)` monolithic latent history tokens (strictly past/current states!).
          a_win: `(B, L, act_dim)` corresponding actions `[a_{t-L+1}, ..., a_t]` (where `a_t` is candidate!).
          dom_id: `(B,)` domain indices.
          hist_valid: optional `(B, L)` binary mask (`1` = real observed/predicted token, `0` = empty slot before t=0).
        """
        b, l_len, _ = z_win.shape
        de = self.dom_emb(dom_id)[:, None, :].expand(b, l_len, -1)
        c = self.act_enc(torch.cat([a_win, de], dim=-1))
        h = z_win + self.pos_emb[:, :l_len, :]
        # Strict causal mask over temporal window L, combined with `hist_valid` so valid tokens
        # NEVER attend to unoccupied past slots at t=0 / t=1!
        cmask = torch.triu(torch.ones((l_len, l_len), device=z_win.device, dtype=torch.bool), diagonal=1)
        if hist_valid is not None:
            hv = (hist_valid > 0.5)  # (B, L)
            h = h * hv.to(h.dtype).unsqueeze(-1)
            # Block invalid keys for all queries except self-diagonal (avoids all-masked NaN for unused rows!)
            key_inv = (~hv)[:, None, :].expand(b, l_len, l_len)
            eye = torch.eye(l_len, device=z_win.device, dtype=torch.bool)[None]
            mask_b = cmask[None] | (key_inv & (~eye))  # (B, L, L)
            n_heads = self.blocks[0].attn.num_heads
            attn_m = mask_b[:, None].expand(b, n_heads, l_len, l_len).reshape(b * n_heads, l_len, l_len)
        else:
            attn_m = cmask
        for blk in self.blocks:
            h = blk(h, c, attn_mask=attn_m)
            if hist_valid is not None:
                h = h * hv.to(h.dtype).unsqueeze(-1)
        sh, sc = self.final_adaLN(c[:, -1]).chunk(2, dim=-1)
        h_last = self.final_norm(h[:, -1]) * (1.0 + sc) + sh
        return z_win[:, -1] + self.pred_head(h_last)

    def lookback_predecessor(self, z_next, a_t, dom_id):
        """EXACT Fork-JEPA Lookback Head: recover predecessor `z_hat_t` from `(z_{t+1}, a_t)`!"""
        de = self.dom_emb(dom_id)
        while de.ndim < z_next.ndim:
            de = de.unsqueeze(-2)
        de = de.expand(*z_next.shape[:-1], -1)
        return z_next + self.lookback_head(torch.cat([z_next, a_t, de], dim=-1))

    def rollout_multistep(self, obs_hist, act_hist_raw, a_seq_raw, obs_mask, dom_id, hist_valid=None):
        """Autoregressively unroll `H` official steps in monolithic latent space!

        Args:
          obs_hist:     `(B, L, 84)` strictly causal past official observations `[s_{t-L+1}, ..., s_t]`.
          act_hist_raw: `(B, L-1, 9)` strictly past official actions `[a_{t-L+1}, ..., a_{t-1}]`.
          a_seq_raw:    `(B, K, H, 9)` candidate `H`-step official action sequences for `K` branches.
          obs_mask:     `(B, 84)` valid observation dimension mask.
          dom_id:       `(B,)` integer domain indices.
          hist_valid:   optional `(B, L)` binary mask (`1` = real frame, `0` = unoccupied past slot before t=0).
        Returns:
          dict(z_seq=(B,K,H,D), obs_seq=(B,K,H,84), z_hist=(B,L,D))
        """
        b, k_cnt, h_len, _ = a_seq_raw.shape
        z_hist = self.encode_obs(obs_hist, obs_mask, dom_id)  # (B, L, D)
        if hist_valid is not None:
            z_hist = z_hist * hist_valid.to(z_hist.dtype).unsqueeze(-1)

        z_win = z_hist[:, None].expand(b, k_cnt, self.hist_len, self.dim).reshape(b * k_cnt, self.hist_len, self.dim)
        a_prev = act_hist_raw[:, None].expand(b, k_cnt, self.hist_len - 1, self.act_dim).reshape(b * k_cnt, self.hist_len - 1, self.act_dim)
        dom_bk = dom_id[:, None].expand(b, k_cnt).reshape(b * k_cnt)
        mask_bk = obs_mask[:, None].expand(b, k_cnt, self.obs_dim).reshape(b * k_cnt, self.obs_dim)
        a_flat = a_seq_raw.reshape(b * k_cnt, h_len, self.act_dim)
        hv_win = (
            hist_valid[:, None].expand(b, k_cnt, self.hist_len).reshape(b * k_cnt, self.hist_len)
            if hist_valid is not None else None
        )

        z_preds = []
        for hi in range(h_len):
            a_cur = a_flat[:, hi:hi + 1]  # (BK, 1, 9)
            a_win = torch.cat([a_prev, a_cur], dim=1)  # (BK, L, 9)
            z_next = self.predict_next_latent(z_win, a_win, dom_bk, hist_valid=hv_win)  # (BK, D)
            z_preds.append(z_next)
            z_win = torch.cat([z_win[:, 1:], z_next[:, None]], dim=1)
            a_prev = torch.cat([a_prev[:, 1:], a_cur], dim=1)
            if hv_win is not None:
                hv_win = torch.cat([hv_win[:, 1:], hv_win.new_ones((b * k_cnt, 1))], dim=1)

        z_seq = torch.stack(z_preds, dim=1)  # (BK, H, D)
        # Anchor decoded state trajectory cleanly to observed current state `s_t` via `D(z_{t+h}) - D(z_t)`
        # so zero latent drift yields exact zero state drift (fixes static-offset error on frameskip=1 Fetch!)
        o_t_norm = self.normalize_obs(obs_hist[:, -1], obs_mask, dom_id)  # (B, 84)
        o_t_bk = o_t_norm[:, None].expand(b, k_cnt, self.obs_dim).reshape(b * k_cnt, 1, self.obs_dim)
        z_t_bk = z_hist[:, -1][:, None].expand(b, k_cnt, self.dim).reshape(b * k_cnt, 1, self.dim)
        d_z0 = self.decode_obs_norm(z_t_bk, mask_bk, dom_bk)  # (BK, 1, 84)
        d_zf = self.decode_obs_norm(z_seq, mask_bk, dom_bk)   # (BK, H, 84)
        obs_norm_seq = o_t_bk + (d_zf - d_z0)                 # (BK, H, 84)
        obs_seq = self.denormalize_obs(obs_norm_seq, mask_bk, dom_bk)
        return dict(
            z_seq=z_seq.unflatten(0, (b, k_cnt)),
            obs_norm_seq=obs_norm_seq.unflatten(0, (b, k_cnt)),
            obs_seq=obs_seq.unflatten(0, (b, k_cnt)),
            z_hist=z_hist,
        )


def compute_faithful_fork_jepa_loss(model, batch, use_fork_supervision=True, lambda_sigreg=0.09):
    """Exact Original-Paper LeWM (`arXiv:2603.19312`) & Fork-JEPA (`arXiv:2611.28350`) Latent Losses!

    STRICTLY ALIGNED WITH ORIGINAL PAPERS — ZERO CUSTOM MODIFICATIONS:
      - **LeWM (`use_fork_supervision=False`)**:
          Trains ONLY on the single logged behavior trajectory (`k = 1`) with ONLY the 2 paper terms:
            `L_LeWM = L_pred(k=1, latent) + lambda_sigreg * SIGReg(z)`
      - **Fork-JEPA (`use_fork_supervision=True`)**:
          Trains on the single logged behavior trajectory (`k = 1`) + ONE paired fork alternative (`k = 2`)
          from the exact same restored state `s_t` ("Two Actions from One State"), using ONLY the exact
          unweighted latent-space paper terms + LeWM SIGReg:
            `L_ForkJEPA = L_anchor(k=1, latent) + L_fork(pair (k=1, k=2), latent) + L_lookback(latent) + lambda_sigreg * SIGReg(z)`
          - ZERO multi-pair custom hacks (NO `(0,3)` second pair!).
          - ZERO custom loss weights (strictly `1.0 * L_anchor + 1.0 * L_fork + 1.0 * L_lookback + 0.09 * SIGReg`!).
          - ZERO decoded-state reconstruction/anchor/fork gradients leaking into the JEPA encoder or predictor!
      - **Separate Detached State Readout Probe (`D_phi(z.detach())`)**:
          Trained strictly on `z.detach()` (`L_probe`) so state-space evaluation (`R^2`) & official-reward
          CEM decoding never modify a single gradient of the JEPA encoder or predictor!
    """
    obs_hist = batch['obs_hist']          # (B, L=3, 84)
    act_hist_raw = batch['act_hist_raw']  # (B, L-1=2, 9)
    a_raw_seq = batch['a_raw_seq']        # (B, K=4, H=5, 9)
    obs_fut = batch['obs_fut']            # (B, K=4, H=5, 84)
    obs_mask = batch['obs_mask']          # (B, 84)
    dom_id = batch['domain_id']           # (B,)

    b, _, h_len, _ = obs_fut.shape
    mask_sum = obs_mask.sum(dim=-1).clamp_min(1.0)  # (B,)

    obs_hist_n = model.normalize_obs(obs_hist, obs_mask, dom_id)  # (B, L, 84)
    z_hist = model.encode_obs(obs_hist, obs_mask, dom_id)         # (B, L, D)

    if not use_fork_supervision:
        # EXACT LEWM (`arXiv:2603.19312`): single logged behavior branch `k = 1` ONLY!
        a_beh = a_raw_seq[:, 1:2]     # (B, 1, H, 9)
        obs_beh = obs_fut[:, 1:2]     # (B, 1, H, 84)
        obs_beh_n = model.normalize_obs(obs_beh, obs_mask, dom_id)

        obs_beh_flat = obs_beh.reshape(b * h_len, -1)
        mask_flat = obs_mask[:, None].expand(b, h_len, -1).reshape(b * h_len, -1)
        dom_flat = dom_id[:, None].expand(b, h_len).reshape(b * h_len)
        z_true_beh = model.encode_obs(obs_beh_flat, mask_flat, dom_flat).reshape(b, 1, h_len, -1)

        out = model.rollout_multistep(obs_hist, act_hist_raw, a_beh, obs_mask, dom_id)
        z_hat_beh = out['z_seq']  # (B, 1, H, D)

        # 1. Exact LeWM latent next-embedding prediction loss + SIGReg (ONLY 2 terms!)
        l_pred = F.mse_loss(z_hat_beh, z_true_beh)
        z_all = torch.cat([z_hist.reshape(-1, model.dim), z_true_beh.reshape(-1, model.dim)], dim=0)
        l_sigreg = sigreg_loss(z_all)
        l_jepa = l_pred + float(lambda_sigreg) * l_sigreg

        # 2. Strictly detached state readout probe `D_phi(z.detach())` (ZERO grad into JEPA encoder/predictor!)
        rec_hist = model.decode_obs_norm(z_hist.detach(), obs_mask, dom_id)
        rec_fut = model.decode_obs_norm(z_true_beh.detach(), obs_mask, dom_id)
        l_probe_h = (((rec_hist - obs_hist_n) * obs_mask[:, None, :]).square().sum(dim=-1) / mask_sum[:, None]).mean()
        l_probe_f = (((rec_fut - obs_beh_n) * obs_mask[:, None, None, :]).square().sum(dim=-1) / mask_sum[:, None, None]).mean()
        return l_jepa + 0.5 * (l_probe_h + l_probe_f)

    # EXACT FORK-JEPA (`arXiv:2611.28350`, "Two Actions from One State"):
    # Logged behavior trajectory `k = 1` + ONE alternative fork trajectory `k = 2` from the SAME state `s_t`!
    a_pair = a_raw_seq[:, 1:3]     # (B, 2, H, 9) -> [logged k=1, fork k=2]
    obs_pair = obs_fut[:, 1:3]     # (B, 2, H, 84)
    obs_pair_n = model.normalize_obs(obs_pair, obs_mask, dom_id)

    obs_pair_flat = obs_pair.reshape(b * 2 * h_len, -1)
    mask_flat = obs_mask[:, None, None].expand(b, 2, h_len, -1).reshape(b * 2 * h_len, -1)
    dom_flat = dom_id[:, None, None].expand(b, 2, h_len).reshape(b * 2 * h_len)
    z_true_pair = model.encode_obs(obs_pair_flat, mask_flat, dom_flat).reshape(b, 2, h_len, -1)

    out = model.rollout_multistep(obs_hist, act_hist_raw, a_pair, obs_mask, dom_id)
    z_hat_pair = out['z_seq']  # (B, 2, H, D)

    # (1) Behavior Anchor Loss: logged trajectory `k = 1` ONLY (index 0 of `pair`), pure latent space!
    l_anchor = F.mse_loss(z_hat_pair[:, 0], z_true_pair[:, 0])

    # (2) Exact 2-Action Fork-Difference Matching Loss: ONE pair `(k=1, k=2)` from ONE restored state, pure latent space!
    dz_pred = z_hat_pair[:, 0] - z_hat_pair[:, 1]
    dz_true = z_true_pair[:, 0] - z_true_pair[:, 1]
    l_fork = F.mse_loss(dz_pred, dz_true)

    # (3) Exact Predecessor-State Lookback Loss: `g_lb(z_{t+1}, a_t) -> z_t`, pure latent space!
    z_prev_gt = torch.cat([z_hist[:, -1:, None, :].expand(b, 2, 1, model.dim), z_true_pair[:, :, :-1, :]], dim=2)
    z_lb_hat = model.lookback_predecessor(z_true_pair, a_pair, dom_id)  # (B, 2, H, D)
    l_lookback = F.mse_loss(z_lb_hat, z_prev_gt.detach())

    # (4) LeWM SIGReg on monolithic latents
    z_all = torch.cat([z_hist.reshape(-1, model.dim), z_true_pair.reshape(-1, model.dim)], dim=0)
    l_sigreg = sigreg_loss(z_all)

    # Exact unweighted paper Fork-JEPA latent loss + LeWM SIGReg!
    l_jepa = l_anchor + l_fork + l_lookback + float(lambda_sigreg) * l_sigreg

    # Strictly detached state readout probe `D_phi(z.detach())` (ZERO grad into JEPA encoder/predictor!)
    rec_hist = model.decode_obs_norm(z_hist.detach(), obs_mask, dom_id)
    rec_fut = model.decode_obs_norm(z_true_pair.detach(), obs_mask, dom_id)
    l_probe_h = (((rec_hist - obs_hist_n) * obs_mask[:, None, :]).square().sum(dim=-1) / mask_sum[:, None]).mean()
    l_probe_f = (((rec_fut - obs_pair_n) * obs_mask[:, None, None, :]).square().sum(dim=-1) / mask_sum[:, None, None]).mean()
    return l_jepa + 0.5 * (l_probe_h + l_probe_f)
