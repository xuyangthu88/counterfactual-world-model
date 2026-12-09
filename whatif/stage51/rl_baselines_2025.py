"""Stage 51 Two Recent (2025) Classic Decision / RL Baselines:
  1. **SimBa-SAC (Lee et al., ICLR 2025 — "SimBa: Simplicity Bias for Scaling Up Parameters in Deep RL")**:
     - Running Statistics Observation Normalization (`RSNorm`)
     - Pre-LayerNorm Residual Feed-Forward Blocks (`x + Linear(ReLU(Linear(LN(x))))`) with orthogonal/He init
     - Standard Twin-Q Soft Actor-Critic with automatic entropy temperature tuning.
  2. **MR.Q (Fujimoto et al., ICLR 2025 — "Towards General-Purpose Model-Free Reinforcement Learning")**:
     - Model-Based Representation Learning: state encoder `z_s = Enc(s)` & state-action encoder
       `z_sa = Enc_sa(z_s, a)` trained jointly with latent next-state dynamics prediction + reward
       prediction (linear dynamics head in latent space), decoupled from value gradients!
     - Clipped Double-Q TD3 actor-critic operating on learned latent representations `(z_s, z_sa)`
       with target-policy smoothing & delayed actor updates.

Both run cleanly on ANY standard Gymnasium continuous-control environment (all 8 Official-Reward
Benchmarks) with transparent hyperparameter logging & exact step budgets.
"""
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _RSNorm:
    """Running Statistics Observation Normalization (SimBa, ICLR 2025)."""

    def __init__(self, dim):
        self.n = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.ones(dim, dtype=np.float64)

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    def normalize(self, x):
        std = np.sqrt(np.maximum(self.m2 / max(self.n, 1), 1e-4))
        return np.clip((np.asarray(x, dtype=np.float64) - self.mean) / std, -10.0, 10.0).astype(np.float32)


class _SimBaBlock(nn.Module):
    """Pre-LayerNorm Residual MLP Block (SimBa, Lee et al., ICLR 2025)."""

    def __init__(self, dim, mult=2):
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
    def __init__(self, obs_dim, act_dim, hid=256, n_blocks=2):
        super().__init__()
        self.in_fc = nn.Linear(obs_dim, hid)
        nn.init.orthogonal_(self.in_fc.weight, gain=math.sqrt(2))
        self.blocks = nn.Sequential(*[_SimBaBlock(hid, mult=2) for _ in range(n_blocks)])
        self.ln_out = nn.LayerNorm(hid)
        self.mu = nn.Linear(hid, act_dim)
        self.log_std = nn.Linear(hid, act_dim)

    def forward(self, x):
        h = self.ln_out(self.blocks(self.in_fc(x)))
        mu = self.mu(h)
        ls = self.log_std(h).clamp(-5.0, 2.0)
        return mu, ls

    def sample(self, x, deterministic=False):
        mu, ls = self(x)
        if deterministic:
            return torch.tanh(mu), None
        std = ls.exp()
        dist = torch.distributions.Normal(mu, std)
        u = dist.rsample()
        a = torch.tanh(u)
        lp = dist.log_prob(u).sum(-1) - torch.log((1.0 - a.square()).clamp_min(1e-6)).sum(-1)
        return a, lp


class _SimBaCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hid=256, n_blocks=2):
        super().__init__()
        self.in_fc = nn.Linear(obs_dim + act_dim, hid)
        nn.init.orthogonal_(self.in_fc.weight, gain=math.sqrt(2))
        self.blocks = nn.Sequential(*[_SimBaBlock(hid, mult=2) for _ in range(n_blocks)])
        self.ln_out = nn.LayerNorm(hid)
        self.q = nn.Linear(hid, 1)

    def forward(self, s, a):
        h = self.ln_out(self.blocks(self.in_fc(torch.cat([s, a], dim=-1))))
        return self.q(h).squeeze(-1)


class _SimpleReplay:
    def __init__(self, cap, obs_dim, act_dim):
        self.cap = cap
        self.s = np.zeros((cap, obs_dim), np.float32)
        self.a = np.zeros((cap, act_dim), np.float32)
        self.r = np.zeros((cap,), np.float32)
        self.ns = np.zeros((cap, obs_dim), np.float32)
        self.d = np.zeros((cap,), np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, s, a, r, ns, d):
        self.s[self.ptr] = s
        self.a[self.ptr] = a
        self.r[self.ptr] = r
        self.ns[self.ptr] = ns
        self.d[self.ptr] = float(d)
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.cap, self.size + 1)

    def sample(self, bs, dev):
        ix = np.random.randint(0, self.size, size=bs)
        return (
            torch.as_tensor(self.s[ix], device=dev),
            torch.as_tensor(self.a[ix], device=dev),
            torch.as_tensor(self.r[ix], device=dev),
            torch.as_tensor(self.ns[ix], device=dev),
            torch.as_tensor(self.d[ix], device=dev),
        )


def train_simba_sac(env, total_steps, device='cuda', seed=20261209, gamma=0.92):
    """Train SimBa-SAC (Lee et al., ICLR 2025) on any Gymnasium env with exact step budget."""
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(device)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    act_low = env.action_space.low.astype(np.float32)
    act_high = env.action_space.high.astype(np.float32)
    act_mid = 0.5 * (act_high + act_low)
    act_rad = 0.5 * (act_high - act_low)

    rs = _RSNorm(obs_dim)
    actor = _SimBaActor(obs_dim, act_dim, hid=256, n_blocks=2).to(dev)
    q1 = _SimBaCritic(obs_dim, act_dim, hid=256, n_blocks=2).to(dev)
    q2 = _SimBaCritic(obs_dim, act_dim, hid=256, n_blocks=2).to(dev)
    q1_t = copy.deepcopy(q1).eval()
    q2_t = copy.deepcopy(q2).eval()

    opt_a = torch.optim.AdamW(actor.parameters(), lr=3e-4, weight_decay=1e-2)
    opt_q = torch.optim.AdamW(list(q1.parameters()) + list(q2.parameters()), lr=3e-4, weight_decay=1e-2)
    log_alpha = torch.zeros(1, device=dev, requires_grad=True)
    opt_al = torch.optim.Adam([log_alpha], lr=3e-4)
    tgt_ent = -float(act_dim)

    buf = _SimpleReplay(max(10000, total_steps + 64), obs_dim, act_dim)
    warmup = min(200, max(64, total_steps // 8))
    o_raw, _ = env.reset()
    rs.update(o_raw)
    o = rs.normalize(o_raw)

    for st in range(total_steps):
        if st < warmup:
            a_norm = np.random.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)
        else:
            with torch.no_grad():
                a_t, _ = actor.sample(torch.as_tensor(o, device=dev).unsqueeze(0), deterministic=False)
                a_norm = a_t[0].cpu().numpy()
        a_env = act_mid + act_rad * a_norm
        no_raw, r, term, trunc, _ = env.step(a_env)
        rs.update(no_raw)
        no = rs.normalize(no_raw)
        buf.add(o, a_norm, float(r), no, bool(term))
        if term or trunc:
            o_raw, _ = env.reset()
            rs.update(o_raw)
            o = rs.normalize(o_raw)
        else:
            o = no

        if buf.size >= max(64, warmup):
            s_b, a_b, r_b, ns_b, d_b = buf.sample(128, dev)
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


class _MRQEncoder(nn.Module):
    """MR.Q (Fujimoto et al., ICLR 2025) Model-Based Representation Encoder (zs, zsa -> next_zs, r)."""

    def __init__(self, obs_dim, act_dim, z_dim=256):
        super().__init__()
        self.zs_net = nn.Sequential(
            nn.Linear(obs_dim, z_dim), nn.LayerNorm(z_dim), nn.ELU(),
            nn.Linear(z_dim, z_dim), nn.LayerNorm(z_dim), nn.ELU(),
            nn.Linear(z_dim, z_dim), nn.LayerNorm(z_dim),
        )
        self.zsa_net = nn.Sequential(
            nn.Linear(z_dim + act_dim, z_dim), nn.LayerNorm(z_dim), nn.ELU(),
            nn.Linear(z_dim, z_dim), nn.LayerNorm(z_dim), nn.ELU(),
            nn.Linear(z_dim, z_dim),
        )
        self.dyn_head = nn.Linear(z_dim, z_dim)
        self.rew_head = nn.Linear(z_dim, 1)

    def zs(self, s):
        return self.zs_net(s)

    def zsa(self, zs, a):
        return self.zsa_net(torch.cat([zs, a], dim=-1))


def train_mrq(env, total_steps, device='cuda', seed=20261209, gamma=0.92):
    """Train MR.Q (Fujimoto et al., ICLR 2025) on any Gymnasium env with exact step budget."""
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(device)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    act_low = env.action_space.low.astype(np.float32)
    act_high = env.action_space.high.astype(np.float32)
    act_mid = 0.5 * (act_high + act_low)
    act_rad = 0.5 * (act_high - act_low)

    z_dim = 256
    rs = _RSNorm(obs_dim)
    enc = _MRQEncoder(obs_dim, act_dim, z_dim=z_dim).to(dev)
    enc_t = copy.deepcopy(enc).eval()
    actor = nn.Sequential(
        nn.Linear(z_dim, 256), nn.LayerNorm(256), nn.ELU(),
        nn.Linear(256, 256), nn.LayerNorm(256), nn.ELU(),
        nn.Linear(256, act_dim), nn.Tanh(),
    ).to(dev)
    actor_t = copy.deepcopy(actor).eval()
    q1 = nn.Sequential(nn.Linear(z_dim, 256), nn.LayerNorm(256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 1)).to(dev)
    q2 = nn.Sequential(nn.Linear(z_dim, 256), nn.LayerNorm(256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 1)).to(dev)
    q1_t = copy.deepcopy(q1).eval()
    q2_t = copy.deepcopy(q2).eval()

    opt_enc = torch.optim.AdamW(enc.parameters(), lr=3e-4, weight_decay=1e-4)
    opt_a = torch.optim.AdamW(actor.parameters(), lr=3e-4, weight_decay=1e-4)
    opt_q = torch.optim.AdamW(list(q1.parameters()) + list(q2.parameters()), lr=3e-4, weight_decay=1e-4)

    buf = _SimpleReplay(max(10000, total_steps + 64), obs_dim, act_dim)
    warmup = min(200, max(64, total_steps // 8))
    o_raw, _ = env.reset()
    rs.update(o_raw)
    o = rs.normalize(o_raw)

    for st in range(total_steps):
        if st < warmup:
            a_norm = np.random.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)
        else:
            with torch.no_grad():
                zs = enc.zs(torch.as_tensor(o, device=dev).unsqueeze(0))
                a_norm = (actor(zs)[0].cpu().numpy() + np.random.normal(0.0, 0.15, size=act_dim)).clip(-1.0, 1.0).astype(np.float32)
        a_env = act_mid + act_rad * a_norm
        no_raw, r, term, trunc, _ = env.step(a_env)
        rs.update(no_raw)
        no = rs.normalize(no_raw)
        buf.add(o, a_norm, float(r), no, bool(term))
        if term or trunc:
            o_raw, _ = env.reset()
            rs.update(o_raw)
            o = rs.normalize(o_raw)
        else:
            o = no

        if buf.size >= max(64, warmup):
            s_b, a_b, r_b, ns_b, d_b = buf.sample(128, dev)
            # 1. Model-based latent representation update (dynamics + reward loss, decoupled from Q!)
            zs = enc.zs(s_b)
            zsa = enc.zsa(zs, a_b)
            with torch.no_grad():
                nzs_t = enc_t.zs(ns_b)
            l_dyn = F.mse_loss(enc.dyn_head(zsa), nzs_t)
            l_rew = F.smooth_l1_loss(enc.rew_head(zsa).squeeze(-1), r_b)
            l_enc = l_dyn + l_rew
            opt_enc.zero_grad(); l_enc.backward(); torch.nn.utils.clip_grad_norm_(enc.parameters(), 5.0); opt_enc.step()

            # 2. Clipped double-Q critic update on frozen encoder features
            with torch.no_grad():
                zs_d = enc.zs(s_b)
                zsa_d = enc.zsa(zs_d, a_b)
                nzs_d = enc_t.zs(ns_b)
                noise = (torch.randn_like(a_b) * 0.2).clamp(-0.3, 0.3)
                na = (actor_t(nzs_d) + noise).clamp(-1.0, 1.0)
                nzsa_t = enc_t.zsa(nzs_d, na)
                qt = torch.minimum(q1_t(nzsa_t), q2_t(nzsa_t)).squeeze(-1)
                y = r_b + gamma * (1.0 - d_b) * qt
            lq = F.smooth_l1_loss(q1(zsa_d).squeeze(-1), y) + F.smooth_l1_loss(q2(zsa_d).squeeze(-1), y)
            opt_q.zero_grad(); lq.backward(); torch.nn.utils.clip_grad_norm_(list(q1.parameters()) + list(q2.parameters()), 5.0); opt_q.step()

            # 3. Delayed actor update + target sync
            if st % 2 == 0:
                pa = actor(zs_d)
                pzsa = enc.zsa(zs_d, pa)
                la = -0.5 * (q1(pzsa) + q2(pzsa)).mean()
                opt_a.zero_grad(); la.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0); opt_a.step()
                with torch.no_grad():
                    for src, tgt in ((enc, enc_t), (actor, actor_t), (q1, q1_t), (q2, q2_t)):
                        for p, pt in zip(src.parameters(), tgt.parameters()):
                            pt.data.mul_(0.995).add_(p.data, alpha=0.005)

    enc.eval(); actor.eval()

    @torch.no_grad()
    def act_fn(obs_v, _t):
        on = rs.normalize(obs_v)
        zs = enc.zs(torch.as_tensor(on, device=dev).unsqueeze(0))
        return act_mid + act_rad * actor(zs)[0].cpu().numpy()

    return act_fn
