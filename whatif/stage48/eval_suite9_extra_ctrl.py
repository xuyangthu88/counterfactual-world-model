"""Stage 48 Extension: Evaluate Official 2024-2026 Baselines (`Fork-JEPA`, `Official EGNN`,
`Official CrossQ`, `Official TQC`, `Official FastTD3`) on ALL 9 Existing OOD Benchmarks (`Suite-9`)
under the EXACT SAME seeds (`TRAIN_SEED_BASE=700000`, `EVAL_SEED_BASE=850000`, `n_eval=32`) and
256-episode real training budget as Stage 47 `Simple Pure-Util CF-CAPPO (+0.7881)`.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from sb3_contrib import CrossQ, TQC

from whatif.cf_control.policy import build_action_tensor
from whatif.cf_control.sim_bridge import VectorControlEnv, pack_obs_batch
from whatif.cf_control.sim_worker import ALL_CTRL_DOMAINS, HORIZON
from whatif.cf_control.train_and_eval import EVAL_SEED_BASE, TRAIN_SEED_BASE, _clone_obs_with_next_traj
from whatif.effects.collect import ROOT
from .control_whatif_and_jepa import Stage48WMAdapter

FASTTD3_ROOT = ROOT / 'work/stage48/upstream/FastTD3'
if str(FASTTD3_ROOT) not in sys.path:
    sys.path.insert(0, str(FASTTD3_ROOT))
from fast_td3.fast_td3 import Actor as FastTD3Actor, Critic as FastTD3Critic  # noqa: E402

OUT_S48 = ROOT / 'results/stage48'


@torch.no_grad()
def _eval_s9_mb(domain, venv, adapter, dev, n_eval=32, pop=48, m_ref=36, elite=8, gamma=0.92):
    bs = venv.num_envs
    n_batches = math.ceil(n_eval / bs)
    h = HORIZON[domain]
    rets, colls, harms, init_ds, final_ds = [], [], [], [], []
    for bi in range(n_batches):
        lo = bi * bs
        hi = min(n_eval, lo + bs)
        seeds = [EVAL_SEED_BASE + s for s in range(lo, hi)]
        obs_list = venv.reset_batch(domain, 'transfer', seeds)
        ep_ret = np.zeros(len(seeds), dtype=np.float64)
        ep_coll = np.zeros(len(seeds), dtype=np.float64)
        last_infos = None
        for t in range(h):
            obs_b = pack_obs_batch(obs_list, dev)
            b, n = obs_b['x'].shape[:2]
            row = torch.arange(b, device=dev)
            ctrl = obs_b['ctrl_mask']
            act_scale = obs_b['act_scale']
            np_p = ctrl / ctrl.sum(dim=-1, keepdim=True).clamp_min(1.0)
            a_zero = obs_b['x'].new_zeros((b, 1, n, 7))
            gen = torch.Generator(device=dev); gen.manual_seed(200 + t)
            do_2 = (t + 1 < h)

            n1 = torch.multinomial(np_p, pop, replacement=True, generator=gen)
            u1 = 0.72 * torch.randn((b, pop, 6), device=dev, generator=gen)
            c1 = torch.cat([build_action_tensor(n1, torch.tanh(u1) * act_scale[:, None], n, False), a_zero], dim=1)
            if not do_2:
                s1 = adapter.evaluate_candidates(obs_b, c1)['util']
                _, ei = s1[:, :pop].topk(elite, dim=-1)
                eu, en = u1[row[:, None], ei], n1[row[:, None], ei]
                mu, sd = eu.mean(1), eu.std(1, unbiased=False).clamp(0.10, 0.58)
                u_r = mu[:, None] + sd[:, None] * torch.randn((b, m_ref, 6), device=dev, generator=gen); u_r[:, :4] = eu[:, :4]
                n_r = torch.multinomial(np_p, m_ref, replacement=True, generator=gen); n_r[:, :4] = en[:, :4]
                c_r = torch.cat([build_action_tensor(n_r, torch.tanh(u_r) * act_scale[:, None], n, False), a_zero], dim=1)
                s_r = adapter.evaluate_candidates(obs_b, c_r)['util']
                all_c, all_s = torch.cat([c1, c_r], dim=1), torch.cat([s1, s_r], dim=1)
                act = all_c[row, all_s.argmax(dim=-1)]
            else:
                def eval_2(c_f, n_s, u_s):
                    m = c_f.size(1)
                    r1 = adapter.evaluate_candidates(obs_b, c_f)
                    nxt = _clone_obs_with_next_traj(obs_b, r1['pose_seq'], c_f)
                    c2 = build_action_tensor(n_s.reshape(b * m, 1), (torch.tanh(u_s) * act_scale[:, None]).reshape(b * m, 1, 6), n, False)
                    r2 = adapter.evaluate_candidates(nxt, c2)
                    return r1['util'] + gamma * torch.maximum(r2['util'][:, 0], r2['util_zero']).view(b, m)

                n2_i = torch.multinomial(np_p, pop + 1, replacement=True, generator=gen)
                u2_i = 0.72 * torch.randn((b, pop + 1, 6), device=dev, generator=gen)
                j1 = eval_2(c1, n2_i, u2_i)
                _, ei = j1[:, :pop].topk(elite, dim=-1)
                eu1, en1 = u1[row[:, None], ei], n1[row[:, None], ei]
                eu2, en2 = u2_i[row[:, None], ei], n2_i[row[:, None], ei]
                mu1, sd1 = eu1.mean(1), eu1.std(1, unbiased=False).clamp(0.10, 0.58)
                mu2, sd2 = eu2.mean(1), eu2.std(1, unbiased=False).clamp(0.10, 0.58)
                u1_r = mu1[:, None] + sd1[:, None] * torch.randn((b, m_ref, 6), device=dev, generator=gen); u1_r[:, :4] = eu1[:, :4]
                u2_r = mu2[:, None] + sd2[:, None] * torch.randn((b, m_ref, 6), device=dev, generator=gen); u2_r[:, :4] = eu2[:, :4]
                n1_r = torch.multinomial(np_p, m_ref, replacement=True, generator=gen); n1_r[:, :4] = en1[:, :4]
                n2_r = torch.multinomial(np_p, m_ref, replacement=True, generator=gen); n2_r[:, :4] = en2[:, :4]
                c1_r = build_action_tensor(n1_r, torch.tanh(u1_r) * act_scale[:, None], n, False)
                j2 = eval_2(c1_r, n2_r, u2_r)
                act = torch.cat([c1, c1_r], dim=1)[row, torch.cat([j1, j2], dim=1).argmax(dim=-1)]

            step_res = venv.step_batch(act.detach().cpu().numpy())
            obs_list = [r[0] for r in step_res]
            ep_ret += np.array([r[1] for r in step_res], dtype=np.float64)
            ep_coll += np.array([r[3]['collateral'] for r in step_res], dtype=np.float64)
            last_infos = [r[3] for r in step_res]
        for i, inf in enumerate(last_infos):
            rets.append(float(ep_ret[i]))
            colls.append(float(ep_coll[i]))
            harms.append(float(inf['harm']))
            init_ds.append(float(inf['init_dist']))
            final_ds.append(float(inf['dist_next']))
    mi, mf = float(np.mean(init_ds)), float(np.mean(final_ds))
    return dict(
        n_eval=len(rets),
        mean_return=round(float(np.mean(rets)), 4),
        agg_gdr_pct=round(100.0 * (mi - mf) / max(mi, 1e-4), 2),
        harm_rate_pct=round(100.0 * float(np.mean(harms)), 2),
        ret_over_d0=round(float(np.mean(rets)) / max(mi, 1e-4), 4),
    )


class Suite9SingleGymEnv(gym.Env):
    """Gymnasium adapter over VectorControlEnv(num_envs=1) for official SB3-Contrib CrossQ/TQC/FastTD3 on Suite-9."""

    def __init__(self, domain, split='train', seed_base=TRAIN_SEED_BASE):
        super().__init__()
        self.domain = domain
        self.split = split
        self.seed_base = int(seed_base)
        self.ep_idx = 0
        self.venv = VectorControlEnv(num_envs=1)
        obs0 = self.venv.reset_batch(domain, split, [seed_base])[0]
        self.n_slots = obs0['x'].shape[0]
        self.obs_dim = len(self._flatten(obs0))
        self.ctrl_indices = np.where(obs0['ctrl_mask'] > 0.5)[0].tolist()
        # Action: [node_sel_scalar, u(6)] in [-1, 1]^7
        self.action_space = spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
        self.observation_space = spaces.Box(-20.0, 20.0, shape=(self.obs_dim,), dtype=np.float32)
        self.last_obs = obs0

    def _flatten(self, o):
        v_est = (o['fact'][-1, :, :3] - o['fact'][-2, :, :3]).reshape(-1)
        t_pos = o['x'][o['target_idx'], :3]
        g_rel = o['goal'][:3] - t_pos
        return np.clip(
            np.concatenate([o['x'].reshape(-1), v_est, o['role'].reshape(-1), o['goal'], g_rel, o['ctrl_mask'], o['coll_mask']]),
            -20.0, 20.0,
        ).astype(np.float32)

    def reset(self, seed=None, options=None):
        sd = int(seed) if seed is not None else (self.seed_base + self.ep_idx)
        self.ep_idx += 1
        self.last_obs = self.venv.reset_batch(self.domain, self.split, [sd])[0]
        self.ctrl_indices = np.where(self.last_obs['ctrl_mask'] > 0.5)[0].tolist()
        return self._flatten(self.last_obs), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        act7 = np.zeros((self.n_slots, 7), dtype=np.float32)
        if self.ctrl_indices:
            k = int(np.clip(math.floor((a[0] + 1.0) * 0.5 * len(self.ctrl_indices)), 0, len(self.ctrl_indices) - 1))
            nid = self.ctrl_indices[k]
            act7[nid, 0] = 1.0
            act7[nid, 1:7] = a[1:7] * self.last_obs['act_scale']
        obs_n, r, done, info = self.venv.step_batch(act7[None])[0]
        self.last_obs = obs_n
        return self._flatten(obs_n), float(r), bool(done), False, info

    def close(self):
        self.venv.close()


def _eval_s9_gym_policy(domain, act_fn, n_eval=32):
    env = Suite9SingleGymEnv(domain, split='transfer', seed_base=EVAL_SEED_BASE)
    rets, harms, init_ds, final_ds = [], [], [], []
    try:
        for i in range(n_eval):
            obs, _ = env.reset(seed=EVAL_SEED_BASE + i)
            ep_r, done, info = 0.0, False, {}
            while not done:
                obs, r, term, trunc, info = env.step(act_fn(obs))
                ep_r += float(r)
                done = term or trunc
            rets.append(ep_r)
            harms.append(float(info['harm']))
            init_ds.append(float(info['init_dist']))
            final_ds.append(float(info['dist_next']))
    finally:
        env.close()
    mi, mf = float(np.mean(init_ds)), float(np.mean(final_ds))
    return dict(
        n_eval=len(rets),
        mean_return=round(float(np.mean(rets)), 4),
        agg_gdr_pct=round(100.0 * (mi - mf) / max(mi, 1e-4), 2),
        harm_rate_pct=round(100.0 * float(np.mean(harms)), 2),
        ret_over_d0=round(float(np.mean(rets)) / max(mi, 1e-4), 4),
    )


def run_suite9_extra(methods, device='cuda'):
    dev = torch.device(device)
    OUT_S48.mkdir(parents=True, exist_ok=True)
    mb_specs = {
        'fork_jepa_2s':    ('fork_jepa',       OUT_S48 / 'wm_suite9_fork_jepa.pt'),
        'fork_jepa_tr_2s': ('fork_jepa_trans', OUT_S48 / 'wm_suite9_fork_jepa_trans.pt'),
        'egnn_2s':         ('official_egnn',   OUT_S48 / 'wm_suite9_official_egnn.pt'),
    }

    for m in methods:
        out_p = OUT_S48 / f'suite9_ctrl_{m}.json'
        res = json.loads(out_p.read_text()) if out_p.exists() else {}
        if m in mb_specs:
            mk, ck = mb_specs[m]
            ad = Stage48WMAdapter(mk, ck, dev)
            venv = VectorControlEnv(num_envs=16)
            try:
                for dom in ALL_CTRL_DOMAINS:
                    if dom in res:
                        continue
                    t0 = time.monotonic()
                    res[dom] = _eval_s9_mb(dom, venv, ad, dev)
                    out_p.write_text(json.dumps(res, indent=2) + '\n')
                    r = res[dom]
                    print(f'[S9:{m:15s}] {dom:13s} ({time.monotonic()-t0:4.1f}s) | ret={r["mean_return"]:+.4f} | aGDR={r["agg_gdr_pct"]:+6.2f}% | harm={r["harm_rate_pct"]:5.2f}%', flush=True)
            finally:
                venv.close()
        else:
            for dom in ALL_CTRL_DOMAINS:
                if dom in res:
                    continue
                t0 = time.monotonic()
                h = HORIZON[dom]
                total_steps = 256 * h
                env = Suite9SingleGymEnv(dom, split='train', seed_base=TRAIN_SEED_BASE)
                try:
                    if m in ('official_crossq', 'official_tqc'):
                        cls = CrossQ if m == 'official_crossq' else TQC
                        model = cls('MlpPolicy', env, learning_rate=3e-4, batch_size=128, buffer_size=max(4096, total_steps * 2),
                                    learning_starts=min(64, total_steps // 8), train_freq=1, gradient_steps=2, gamma=0.92,
                                    seed=20261127, device=device, verbose=0)
                        model.learn(total_timesteps=total_steps)
                        r = _eval_s9_gym_policy(dom, lambda o, md=model: md.predict(o, deterministic=True)[0])
                    elif m == 'official_fasttd3':
                        obs_d, act_d = env.observation_space.shape[0], env.action_space.shape[0]
                        actor = FastTD3Actor(
                            n_obs=obs_d, n_act=act_d, num_envs=1, init_scale=0.01, hidden_dim=256,
                            std_min=0.05, std_max=0.35, sim_type='sim_both', sim_dimension=8, seq_len=8, device=dev,
                        )
                        critic = FastTD3Critic(
                            n_obs=obs_d, n_act=act_d, num_atoms=101, v_min=-5.0, v_max=5.0,
                            hidden_dim=256, sim_type='sim_both', sim_dimension=8, seq_len=8, device=dev,
                        )
                        critic_t = FastTD3Critic(
                            n_obs=obs_d, n_act=act_d, num_atoms=101, v_min=-5.0, v_max=5.0,
                            hidden_dim=256, sim_type='sim_both', sim_dimension=8, seq_len=8, device=dev,
                        )
                        critic_t.load_state_dict(critic.state_dict())
                        oa = torch.optim.Adam(actor.parameters(), lr=3e-4)
                        oc = torch.optim.Adam(critic.parameters(), lr=3e-4)
                        buf = []
                        torch.manual_seed(20261127); np.random.seed(20261127)
                        for ep in range(256):
                            obs, _ = env.reset(seed=TRAIN_SEED_BASE + ep)
                            for _ in range(h):
                                if len(buf) < 64:
                                    a = np.random.uniform(-1, 1, act_d).astype(np.float32)
                                else:
                                    with torch.no_grad():
                                        a = (actor(torch.as_tensor(obs, device=dev)[None])[0].cpu().numpy() + np.random.normal(0, 0.2, act_d)).clip(-1, 1).astype(np.float32)
                                nxt, rw, done, _, _ = env.step(a)
                                buf.append((obs.copy(), a.copy(), float(rw), float(done), nxt.copy()))
                                obs = nxt
                                if len(buf) >= 128:
                                    for ui in range(3):
                                        idx = np.random.choice(len(buf), 128, replace=False)
                                        sb = torch.as_tensor(np.stack([buf[i][0] for i in idx]), device=dev, dtype=torch.float32)
                                        ab = torch.as_tensor(np.stack([buf[i][1] for i in idx]), device=dev, dtype=torch.float32)
                                        rb = torch.as_tensor([buf[i][2] for i in idx], device=dev, dtype=torch.float32)
                                        db = torch.as_tensor([buf[i][3] for i in idx], device=dev, dtype=torch.float32)
                                        nb = torch.as_tensor(np.stack([buf[i][4] for i in idx]), device=dev, dtype=torch.float32)
                                        with torch.no_grad():
                                            na = (actor(nb) + (0.15 * torch.randn_like(ab)).clamp(-0.3, 0.3)).clamp(-1, 1)
                                            tq1, tq2 = critic_t.projection(nb, na, rb, 1.0 - db, torch.full_like(rb, 0.92))
                                            tp = 0.5 * (tq1 + tq2)
                                        q1, q2 = critic(sb, ab)
                                        cl = -(tp * torch.log_softmax(q1, -1)).sum(-1).mean() - (tp * torch.log_softmax(q2, -1)).sum(-1).mean()
                                        oc.zero_grad(); cl.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0); oc.step()
                                        if ui % 2 == 0:
                                            pa = actor(sb); pq1, pq2 = critic(sb, pa)
                                            al = -0.5 * (critic.get_value(pq1.softmax(-1)) + critic.get_value(pq2.softmax(-1))).mean()
                                            oa.zero_grad(); al.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0); oa.step()
                                            with torch.no_grad():
                                                for p, pt in zip(critic.parameters(), critic_t.parameters()):
                                                    pt.data.mul_(0.98).add_(0.02 * p.data)
                                if done:
                                    break
                        actor.eval()
                        r = _eval_s9_gym_policy(dom, lambda o: actor(torch.as_tensor(o, device=dev, dtype=torch.float32)[None])[0].detach().cpu().numpy())
                finally:
                    env.close()
                res[dom] = r
                out_p.write_text(json.dumps(res, indent=2) + '\n')
                print(f'[S9:{m:15s}] {dom:13s} ({time.monotonic()-t0:4.1f}s) | ret={r["mean_return"]:+.4f} | aGDR={r["agg_gdr_pct"]:+6.2f}% | harm={r["harm_rate_pct"]:5.2f}%', flush=True)

        mr = np.mean([res[d]['mean_return'] for d in ALL_CTRL_DOMAINS])
        mg = np.mean([res[d]['agg_gdr_pct'] for d in ALL_CTRL_DOMAINS])
        mh = np.mean([res[d]['harm_rate_pct'] for d in ALL_CTRL_DOMAINS])
        print(f'=== SUMMARY [S9:{m:15s}] ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}% ===', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--methods', nargs='+', default=['fork_jepa_2s', 'fork_jepa_tr_2s', 'egnn_2s', 'official_crossq', 'official_tqc', 'official_fasttd3'])
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    run_suite9_extra(args.methods, args.device)
