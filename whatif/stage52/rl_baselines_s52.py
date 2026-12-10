"""Stage 52 Repaired 2025 RL Baselines (`SimBa-SAC` & `MR.Q`) + Zero-Variance-Safe Obs Normalizers.

Fixes ALL verified Stage 51 RL implementation defects:
  1. `SafeRSNorm` & `SafeObsNormWrapper` & `SafeEmpiricalNorm`:
     - Fixes `_RSNorm.m2` init (`zeros` not `ones`) and protects ID zero-variance slots
       (`var < 1e-6 -> scale = 1.0`, `std.clamp_min(0.1)`, clipped to `[-10.0, 10.0]`),
       eliminating the 31x-169x OOD normalization explosion on `ogbench_cube` and `tworoom`!
  2. `train_simba_sac_s52` (Lee et al., ICLR 2025 — faithful paper-aligned local PyTorch adaptation):
     - Stores RAW unnormalized observations in replay and normalizes LIVE on sample()!
     - Uses `mult=4` residual blocks, `UTD=2` updates/step, `batch_size=256`, and AdamW parameter
       groups applying `weight_decay=1e-2` strictly to Linear weights (NOT LayerNorm / bias!).
  3. `train_mrq_s52` (Fujimoto et al., ICLR 2025 — faithful paper-aligned local PyTorch adaptation):
     - Stores RAW unnormalized observations + contiguous episode step indexing for H=5 unrolled
       latent dynamics!
     - Implements parameter-free `AvgL1Norm`, H=5 multi-step latent dynamics + Two-Hot Symlog
       distributional reward prediction (`num_bins=65`), and PERIODIC HARD SYNC of
       `(enc, actor, q1, q2) -> target` every `target_update_freq=200` updates (eliminating live
       vs lagging Polyak encoder representation drift!).
     - Transparency note: neither official `sfujim/MRQ` nor official `SimBa` repo is cloned locally;
       both are clearly documented as faithful paper-aligned local PyTorch adaptations.
"""
import copy
import math

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SafeRSNorm:
    """Zero-variance-safe Welford running observation normalizer (prevents OOD slot explosion)."""

    def __init__(self, dim, eps_var=1e-6, min_std=0.1, clip=10.0):
        self.dim = int(dim)
        self.eps_var = float(eps_var)
        self.min_std = float(min_std)
        self.clip = float(clip)
        self.n = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            self.n += 1
            delta = x - self.mean
            self.mean += delta / self.n
            self.m2 += delta * (x - self.mean)
        else:
            for row in x:
                self.update(row)

    def _safe_std(self):
        if self.n < 2:
            return np.ones(self.dim, dtype=np.float64)
        var = self.m2 / max(self.n - 1, 1)
        # Zero-variance ID dimensions keep unit scale 1.0 instead of dividing by 0.01 (100x explosion!)
        return np.where(var < self.eps_var, 1.0, np.maximum(np.sqrt(np.maximum(var, 0.0)), self.min_std))

    def normalize(self, x):
        x_a = np.asarray(x, dtype=np.float64)
        std = self._safe_std()
        return np.clip((x_a - self.mean) / std, -self.clip, self.clip).astype(np.float32)


class SafeObsNormWrapper(gym.ObservationWrapper):
    """Gymnasium wrapper providing zero-variance-safe running obs normalization for SB3 PPO / CrossQ."""

    def __init__(self, env, clip=10.0, training=True):
        super().__init__(env)
        dim = int(env.observation_space.shape[0])
        self.rs = SafeRSNorm(dim, clip=clip)
        self.training = bool(training)
        self.observation_space = gym.spaces.Box(-clip, clip, shape=(dim,), dtype=np.float32)

    def observation(self, obs):
        if self.training:
            self.rs.update(obs)
        return self.rs.normalize(obs)


class SafeEmpiricalNorm(nn.Module):
    """Wraps FastTD3 `EmpiricalNormalization` with zero-variance ID slot protection & [-10, 10] clip."""

    def __init__(self, inner_norm, min_std=0.1, eps_var=1e-6, clip=10.0):
        super().__init__()
        self.inner = inner_norm
        self.min_std = float(min_std)
        self.eps_var = float(eps_var)
        self.clip = float(clip)

    @torch.no_grad()
    def forward(self, x, update=True):
        if self.training and update:
            self.inner.update(x)
        mean = self.inner._mean
        var = self.inner._var
        std = self.inner._std
        # Zero-variance dimensions (e.g. inactive ID cube/obstacle slots) get scale 1.0, never 100x!
        safe_std = torch.where(var < self.eps_var, torch.ones_like(std), std.clamp_min(self.min_std))
        return ((x - mean) / safe_std).clamp(-self.clip, self.clip)


def _adamw_param_groups(modules, lr, weight_decay=1e-2):
    """Apply weight decay ONLY to 2D+ Linear weights; exclude LayerNorm & biases (SimBa ICLR 2025)."""
    decay, no_decay = [], []
    seen = set()
    for mod in modules:
        for name, p in mod.named_parameters():
            if (not p.requires_grad) or (id(p) in seen):
                continue
            seen.add(id(p))
            if p.ndim < 2 or 'ln' in name.lower() or 'norm' in name.lower() or name.endswith('.bias'):
                no_decay.append(p)
            else:
                decay.append(p)
    return [
        {'params': decay, 'weight_decay': weight_decay, 'lr': lr},
        {'params': no_decay, 'weight_decay': 0.0, 'lr': lr},
    ]


class _RawObsReplay:
    """Replay buffer storing RAW unnormalized observations + episode boundaries for sequence sampling."""

    def __init__(self, cap, obs_dim, act_dim):
        self.cap = int(cap)
        self.s = np.zeros((cap, obs_dim), np.float32)
        self.a = np.zeros((cap, act_dim), np.float32)
        self.r = np.zeros((cap,), np.float32)
        self.ns = np.zeros((cap, obs_dim), np.float32)
        self.term = np.zeros((cap,), np.float32)
        self.ep_end = np.zeros((cap,), np.bool_)
        self.ptr = 0
        self.size = 0

    def add(self, s_raw, a, r, ns_raw, term, ep_end):
        self.s[self.ptr] = s_raw
        self.a[self.ptr] = a
        self.r[self.ptr] = r
        self.ns[self.ptr] = ns_raw
        self.term[self.ptr] = float(term)
        self.ep_end[self.ptr] = bool(ep_end)
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.cap, self.size + 1)

    def sample(self, bs, rs, dev):
        ix = np.random.randint(0, self.size, size=bs)
        s_n = rs.normalize(self.s[ix])
        ns_n = rs.normalize(self.ns[ix])
        return (
            torch.as_tensor(s_n, device=dev),
            torch.as_tensor(self.a[ix], device=dev),
            torch.as_tensor(self.r[ix], device=dev),
            torch.as_tensor(ns_n, device=dev),
            torch.as_tensor(self.term[ix], device=dev),
        )

    def sample_horizon(self, bs, horizon, rs, dev):
        """Sample H-step contiguous trajectories (stopping mask cleanly at episode ends) for MR.Q."""
        max_start = max(1, self.size - horizon)
        ix0 = np.random.randint(0, max_start, size=bs)
        s0 = torch.as_tensor(rs.normalize(self.s[ix0]), device=dev)
        acts, rews, next_s, terms, masks = [], [], [], [], []
        alive = np.ones(bs, dtype=np.float32)
        for h in range(horizon):
            idx = (ix0 + h) % self.size
            acts.append(self.a[idx])
            rews.append(self.r[idx])
            next_s.append(rs.normalize(self.ns[idx]))
            terms.append(self.term[idx])
            masks.append(alive.copy())
            alive = alive * (1.0 - self.ep_end[idx].astype(np.float32))
        return (
            s0,
            torch.as_tensor(np.stack(acts, axis=1), device=dev),
            torch.as_tensor(np.stack(rews, axis=1), device=dev),
            torch.as_tensor(np.stack(next_s, axis=1), device=dev),
            torch.as_tensor(np.stack(terms, axis=1), device=dev),
            torch.as_tensor(np.stack(masks, axis=1), device=dev),
        )


# =============================================================================
# 1. Repaired SimBa-SAC (Lee et al., ICLR 2025 — paper-aligned local PyTorch adaptation)
# =============================================================================
class _SimBaBlock(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * mult)
        self.fc2 = nn.Linear(dim * mult, dim)
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity='relu')
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_normal_(self.fc2.weight, nonlinearity='relu')
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return x + self.fc2(F.relu(self.fc1(self.ln(x))))


class _SimBaActor(nn.Module):
    def __init__(self, obs_dim, act_dim, hid=128, n_blocks=1, mult=4):
        super().__init__()
        self.in_fc = nn.Linear(obs_dim, hid)
        nn.init.orthogonal_(self.in_fc.weight, gain=math.sqrt(2))
        self.blocks = nn.Sequential(*[_SimBaBlock(hid, mult=mult) for _ in range(n_blocks)])
        self.ln_out = nn.LayerNorm(hid)
        self.mu = nn.Linear(hid, act_dim)
        self.log_std = nn.Linear(hid, act_dim)

    def forward(self, x):
        h = self.ln_out(self.blocks(self.in_fc(x)))
        return self.mu(h), self.log_std(h).clamp(-5.0, 2.0)

    def sample(self, x, deterministic=False):
        mu, ls = self(x)
        if deterministic:
            return torch.tanh(mu), None
        dist = torch.distributions.Normal(mu, ls.exp())
        u = dist.rsample()
        a = torch.tanh(u)
        lp = dist.log_prob(u).sum(-1) - torch.log((1.0 - a.square()).clamp_min(1e-6)).sum(-1)
        return a, lp


class _SimBaCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hid=256, n_blocks=2, mult=4):
        super().__init__()
        self.in_fc = nn.Linear(obs_dim + act_dim, hid)
        nn.init.orthogonal_(self.in_fc.weight, gain=math.sqrt(2))
        self.blocks = nn.Sequential(*[_SimBaBlock(hid, mult=mult) for _ in range(n_blocks)])
        self.ln_out = nn.LayerNorm(hid)
        self.q = nn.Linear(hid, 1)

    def forward(self, s, a):
        return self.q(self.ln_out(self.blocks(self.in_fc(torch.cat([s, a], dim=-1))))).squeeze(-1)


def train_simba_sac_s52(env, total_steps, device='cuda', seed=20261210, gamma=0.92, utd=2, batch_size=256):
    """Repaired SimBa-SAC (Lee et al., ICLR 2025): raw-obs replay + live SafeRSNorm + mult=4 + UTD=2."""
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(device)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    act_low = env.action_space.low.astype(np.float32)
    act_high = env.action_space.high.astype(np.float32)
    act_mid = 0.5 * (act_high + act_low)
    act_rad = 0.5 * (act_high - act_low)

    rs = SafeRSNorm(obs_dim)
    actor = _SimBaActor(obs_dim, act_dim, hid=128, n_blocks=1, mult=4).to(dev)
    q1 = _SimBaCritic(obs_dim, act_dim, hid=256, n_blocks=2, mult=4).to(dev)
    q2 = _SimBaCritic(obs_dim, act_dim, hid=256, n_blocks=2, mult=4).to(dev)
    q1_t = copy.deepcopy(q1).eval()
    q2_t = copy.deepcopy(q2).eval()

    opt_a = torch.optim.AdamW(_adamw_param_groups([actor], lr=3e-4, weight_decay=1e-2))
    opt_q = torch.optim.AdamW(_adamw_param_groups([q1, q2], lr=3e-4, weight_decay=1e-2))
    log_alpha = torch.zeros(1, device=dev, requires_grad=True)
    opt_al = torch.optim.Adam([log_alpha], lr=3e-4)
    tgt_ent = -float(act_dim)

    buf = _RawObsReplay(max(10000, total_steps + 64), obs_dim, act_dim)
    warmup = min(120, max(48, total_steps // 10))
    o_raw, _ = env.reset()
    rs.update(o_raw)

    for st in range(total_steps):
        if st < warmup:
            a_norm = np.random.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)
        else:
            with torch.no_grad():
                o_n = rs.normalize(o_raw)
                a_t, _ = actor.sample(torch.as_tensor(o_n, device=dev).unsqueeze(0), deterministic=False)
                a_norm = a_t[0].cpu().numpy()
        a_env = act_mid + act_rad * a_norm
        no_raw, r, term, trunc, _ = env.step(a_env)
        rs.update(no_raw)
        # Store RAW unnormalized observations; term=False on finite-horizon truncation preserves bootstrap!
        buf.add(o_raw, a_norm, float(r), no_raw, bool(term), bool(term or trunc))
        if term or trunc:
            o_raw, _ = env.reset()
            rs.update(o_raw)
        else:
            o_raw = no_raw

        if buf.size >= max(64, warmup):
            bs_now = min(batch_size, buf.size)
            for _u in range(utd):
                s_b, a_b, r_b, ns_b, d_b = buf.sample(bs_now, rs, dev)
                alpha = log_alpha.exp().detach()
                with torch.no_grad():
                    na, nlp = actor.sample(ns_b, deterministic=False)
                    qt = torch.minimum(q1_t(ns_b, na), q2_t(ns_b, na)) - alpha * nlp
                    y = r_b + gamma * (1.0 - d_b) * qt
                lq = F.mse_loss(q1(s_b, a_b), y) + F.mse_loss(q2(s_b, a_b), y)
                opt_q.zero_grad(); lq.backward(); torch.nn.utils.clip_grad_norm_(list(q1.parameters()) + list(q2.parameters()), 5.0); opt_q.step()

                pa, plp = actor.sample(s_b, deterministic=False)
                la = (alpha * plp - torch.minimum(q1(s_b, pa), q2(s_b, pa))).mean()
                opt_a.zero_grad(); la.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0); opt_a.step()

                lal = -(log_alpha * (plp.detach() + tgt_ent)).mean()
                opt_al.zero_grad(); lal.backward(); opt_al.step()

                with torch.no_grad():
                    for p, pt in zip(q1.parameters(), q1_t.parameters()):
                        pt.data.mul_(0.995).add_(p.data, alpha=0.005)
                    for p, pt in zip(q2.parameters(), q2_t.parameters()):
                        pt.data.mul_(0.995).add_(p.data, alpha=0.005)

    actor.eval()

    @torch.no_grad()
    def act_fn(obs_v, _t):
        on = rs.normalize(obs_v)
        a_t, _ = actor.sample(torch.as_tensor(on, device=dev).unsqueeze(0), deterministic=True)
        return act_mid + act_rad * a_t[0].cpu().numpy()

    return act_fn


# =============================================================================
# 2. Repaired MR.Q (Fujimoto et al., ICLR 2025 — paper-aligned local PyTorch adaptation)
# =============================================================================
def _avg_l1_norm(x, eps=1e-7):
    """Parameter-free AvgL1Norm from MR.Q / TD7 (prevents latent representation collapse)."""
    return x / x.abs().mean(dim=-1, keepdim=True).clamp_min(eps)


def _symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def _two_hot_encode(y, bins):
    """Encode scalar targets `y` onto `bins` via exact two-hot linear interpolation in symlog space."""
    ys = _symlog(y).clamp(bins[0], bins[-1])
    idx_hi = torch.searchsorted(bins, ys.contiguous()).clamp(1, len(bins) - 1)
    idx_lo = idx_hi - 1
    b_lo, b_hi = bins[idx_lo], bins[idx_hi]
    w_hi = (ys - b_lo) / (b_hi - b_lo).clamp_min(1e-6)
    w_lo = 1.0 - w_hi
    out = y.new_zeros((*y.shape, len(bins)))
    out.scatter_(-1, idx_lo.unsqueeze(-1), w_lo.unsqueeze(-1))
    out.scatter_(-1, idx_hi.unsqueeze(-1), w_hi.unsqueeze(-1))
    return out


class _MRQEncoderS52(nn.Module):
    """MR.Q Encoder with AvgL1Norm + H-step latent dynamics + Two-Hot Symlog distributional reward."""

    def __init__(self, obs_dim, act_dim, z_dim=256, num_bins=65):
        super().__init__()
        self.z_dim = z_dim
        self.num_bins = num_bins
        self.zs1 = nn.Linear(obs_dim, z_dim)
        self.zs2 = nn.Linear(z_dim, z_dim)
        self.zs3 = nn.Linear(z_dim, z_dim)

        self.zsa1 = nn.Linear(z_dim + act_dim, z_dim)
        self.zsa2 = nn.Linear(z_dim, z_dim)
        self.zsa3 = nn.Linear(z_dim, z_dim)

        self.dyn_head = nn.Linear(z_dim, z_dim)
        self.rew_head = nn.Linear(z_dim, num_bins)
        self.register_buffer('bins', torch.linspace(-10.0, 10.0, num_bins))

    def zs(self, s):
        h = F.elu(self.zs1(s))
        h = F.elu(self.zs2(h))
        return _avg_l1_norm(self.zs3(h))

    def zsa(self, zs, a):
        h = F.elu(self.zsa1(torch.cat([zs, a], dim=-1)))
        h = F.elu(self.zsa2(h))
        return self.zsa3(h)

    def predict_next_and_rew(self, zsa):
        next_zs = _avg_l1_norm(self.dyn_head(zsa))
        rew_logits = self.rew_head(zsa)
        return next_zs, rew_logits


def train_mrq_s52(env, total_steps, device='cuda', seed=20261210, gamma=0.92, utd=2, batch_size=256,
                  horizon=5, target_update_freq=200):
    """Repaired MR.Q (Fujimoto et al., ICLR 2025): raw-obs replay, AvgL1Norm, H=5 dynamics,
    Two-Hot Symlog rewards, and periodic hard encoder/target synchronization."""
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(device)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    act_low = env.action_space.low.astype(np.float32)
    act_high = env.action_space.high.astype(np.float32)
    act_mid = 0.5 * (act_high + act_low)
    act_rad = 0.5 * (act_high - act_low)

    z_dim = 256
    rs = SafeRSNorm(obs_dim)
    enc = _MRQEncoderS52(obs_dim, act_dim, z_dim=z_dim, num_bins=65).to(dev)
    enc_t = copy.deepcopy(enc).eval()
    actor = nn.Sequential(
        nn.Linear(z_dim, 256), nn.ELU(),
        nn.Linear(256, 256), nn.ELU(),
        nn.Linear(256, act_dim), nn.Tanh(),
    ).to(dev)
    actor_t = copy.deepcopy(actor).eval()
    q1 = nn.Sequential(nn.Linear(z_dim, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 1)).to(dev)
    q2 = nn.Sequential(nn.Linear(z_dim, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 1)).to(dev)
    q1_t = copy.deepcopy(q1).eval()
    q2_t = copy.deepcopy(q2).eval()

    opt_enc = torch.optim.AdamW(enc.parameters(), lr=3e-4, weight_decay=1e-4)
    opt_a = torch.optim.AdamW(actor.parameters(), lr=3e-4, weight_decay=1e-4)
    opt_q = torch.optim.AdamW(list(q1.parameters()) + list(q2.parameters()), lr=3e-4, weight_decay=1e-4)

    buf = _RawObsReplay(max(10000, total_steps + 64), obs_dim, act_dim)
    warmup = min(120, max(48, total_steps // 10))
    o_raw, _ = env.reset()
    rs.update(o_raw)
    upd_cnt = 0

    for st in range(total_steps):
        if st < warmup:
            a_norm = np.random.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)
        else:
            with torch.no_grad():
                zs = enc_t.zs(torch.as_tensor(rs.normalize(o_raw), device=dev).unsqueeze(0))
                a_norm = (actor(zs)[0].cpu().numpy() + np.random.normal(0.0, 0.15, size=act_dim)).clip(-1.0, 1.0).astype(np.float32)
        a_env = act_mid + act_rad * a_norm
        no_raw, r, term, trunc, _ = env.step(a_env)
        rs.update(no_raw)
        buf.add(o_raw, a_norm, float(r), no_raw, bool(term), bool(term or trunc))
        if term or trunc:
            o_raw, _ = env.reset()
            rs.update(o_raw)
        else:
            o_raw = no_raw

        if buf.size >= max(64, warmup):
            bs_now = min(batch_size, buf.size)
            for _u in range(utd):
                upd_cnt += 1
                # 1. H=5 Multi-step unrolled latent dynamics + Two-Hot Symlog reward loss
                s0, a_seq, r_seq, ns_seq, _, m_seq = buf.sample_horizon(bs_now, horizon, rs, dev)
                zs_cur = enc.zs(s0)
                l_dyn = 0.0
                l_rew = 0.0
                for h_i in range(horizon):
                    w_h = m_seq[:, h_i]
                    zsa_h = enc.zsa(zs_cur, a_seq[:, h_i])
                    nzs_pred, r_logits = enc.predict_next_and_rew(zsa_h)
                    with torch.no_grad():
                        nzs_tgt = enc_t.zs(ns_seq[:, h_i])
                        r_twohot = _two_hot_encode(r_seq[:, h_i], enc.bins)
                    denom = w_h.sum().clamp_min(1.0)
                    l_dyn = l_dyn + ((nzs_pred - nzs_tgt).square().mean(-1) * w_h).sum() / denom
                    l_rew = l_rew + (-(r_twohot * F.log_softmax(r_logits, dim=-1)).sum(-1) * w_h).sum() / denom
                    zs_cur = nzs_pred
                l_enc = (l_dyn + 0.5 * l_rew) / float(horizon)
                opt_enc.zero_grad(); l_enc.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 5.0); opt_enc.step()

                # 2. Clipped double-Q update strictly on frozen synchronized target encoder `enc_t`!
                s_b, a_b, r_b, ns_b, d_b = buf.sample(bs_now, rs, dev)
                with torch.no_grad():
                    zs_d = enc_t.zs(s_b)
                    zsa_d = enc_t.zsa(zs_d, a_b)
                    nzs_d = enc_t.zs(ns_b)
                    noise = (torch.randn_like(a_b) * 0.2).clamp(-0.3, 0.3)
                    na = (actor_t(nzs_d) + noise).clamp(-1.0, 1.0)
                    nzsa_t = enc_t.zsa(nzs_d, na)
                    qt = torch.minimum(q1_t(nzsa_t), q2_t(nzsa_t)).squeeze(-1)
                    y = r_b + gamma * (1.0 - d_b) * qt
                lq = F.smooth_l1_loss(q1(zsa_d).squeeze(-1), y) + F.smooth_l1_loss(q2(zsa_d).squeeze(-1), y)
                opt_q.zero_grad(); lq.backward(); torch.nn.utils.clip_grad_norm_(list(q1.parameters()) + list(q2.parameters()), 5.0); opt_q.step()

                # 3. Delayed actor update (through frozen enc_t -> consistent latent space!)
                if upd_cnt % 2 == 0:
                    pa = actor(zs_d)
                    pzsa = enc_t.zsa(zs_d, pa)
                    la = -0.5 * (q1(pzsa) + q2(pzsa)).mean()
                    opt_a.zero_grad(); la.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0); opt_a.step()

                # 4. Periodic HARD synchronization (MR.Q ICLR 2025 core stability mechanism!)
                if upd_cnt % target_update_freq == 0:
                    enc_t.load_state_dict(enc.state_dict())
                    actor_t.load_state_dict(actor.state_dict())
                    q1_t.load_state_dict(q1.state_dict())
                    q2_t.load_state_dict(q2.state_dict())

    # Final hard sync so evaluation uses latest learned encoder consistently
    enc_t.load_state_dict(enc.state_dict())
    enc_t.eval(); actor.eval()

    @torch.no_grad()
    def act_fn(obs_v, _t):
        on = rs.normalize(obs_v)
        zs = enc_t.zs(torch.as_tensor(on, device=dev).unsqueeze(0))
        return act_mid + act_rad * actor(zs)[0].cpu().numpy()

    return act_fn
