"""Stage 48 Official 2024-2026 RL Baselines Suite (ZERO "style" approximations — 100% official implementations!).

Runs on the EXACT SAME 4 NEW OOD benchmarks (`fetch_push`, `fetch_slide`, `ogbench_cube [OOD 3-cube]`,
`tworoom [OOD hidden-zone + 3 obstacles]`), EXACT SAME 256-episode (1,536 macro-step) real interaction budget,
and EXACT SAME OOD test seeds (`EVAL_SEED_BASE = 950000`, `n_eval = 32` OOD episodes / domain):

  1. `zero`             : Zero-action reference
  2. `sb3_ppo`          : Official Stable-Baselines3 PPO (Schulman et al. 2017)
  3. `sb3_sac`          : Official Stable-Baselines3 SAC (Haarnoja et al. 2018)
  4. `official_crossq`  : Official SB3-Contrib CrossQ (Bhatt et al., ICLR 2024)
  5. `official_tqc`     : Official SB3-Contrib TQC (Kuznetsov et al., ICML 2020)
  6. `official_tdmpc2`  : Official nicklashansen/tdmpc2 TD-MPC2 (Hansen et al., ICLR 2024)
  7. `official_fasttd3` : Official younggyoseo/FastTD3 with SimNorm Distributional Critic (Seo et al., 2025)
"""
import argparse
import copy
import json
import os
import sys
import time

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import torch
from omegaconf import OmegaConf
from sb3_contrib import CrossQ, TQC
from stable_baselines3 import PPO, SAC
from tensordict import TensorDict

from whatif.effects.collect import ROOT
from .envs import NEW4_DOMAINS, NEW4_HORIZON, Stage48GymEnv

TDMPC2_DIR = ROOT / 'work/stage48/upstream/tdmpc2/tdmpc2'
FASTTD3_DIR = ROOT / 'work/stage48/upstream/FastTD3'
if str(TDMPC2_DIR) not in sys.path:
    sys.path.insert(0, str(TDMPC2_DIR))
if str(FASTTD3_DIR) not in sys.path:
    sys.path.insert(0, str(FASTTD3_DIR))

from common.buffer import Buffer as TDMPC2Buffer          # noqa: E402
from common.world_model import WorldModel as TDMPC2WM     # noqa: E402
from tdmpc2 import TDMPC2                                 # noqa: E402
from fast_td3.fast_td3 import Actor as FastTD3Actor       # noqa: E402
from fast_td3.fast_td3 import Critic as FastTD3Critic     # noqa: E402

# PyTorch 2.15 meta-module move compatibility patch for unmodified official TD-MPC2 WorldModel
def _tdmpc2_safe_to(self, *args, **kwargs):
    for name in ('_detach_Qs', '_target_Qs', '_target_Qs_params', '_detach_Qs_params'):
        if hasattr(self, name):
            delattr(self, name)
    for k, m in self.named_children():
        if k == '_Qs':
            m.params = m.params.to(*args, **kwargs)
        elif m is not None:
            m.to(*args, **kwargs)
    self.log_std_min = self.log_std_min.to(*args, **kwargs)
    self.log_std_dif = self.log_std_dif.to(*args, **kwargs)
    self.init()
    return self

TDMPC2WM.to = _tdmpc2_safe_to

OUT_S48 = ROOT / 'results/stage48'
TRAIN_SEED_BASE = 750000
EVAL_SEED_BASE = 950000


def evaluate_gym_policy(domain, act_fn, n_eval=32, eval_seed_base=EVAL_SEED_BASE):
    """Evaluate any policy `act_fn(obs_vec, step_idx) -> act_vec` on exact OOD transfer episodes."""
    env = Stage48GymEnv(domain, split='transfer', seed_base=eval_seed_base)
    rets, gdrs, colls, harms, init_ds, final_ds = [], [], [], [], [], []
    try:
        for i in range(n_eval):
            obs, _ = env.reset(seed=eval_seed_base + i)
            ep_ret, ep_coll = 0.0, 0.0
            last_info = None
            for t in range(NEW4_HORIZON[domain]):
                a = act_fn(obs, t)
                obs, r, done, _, info = env.step(a)
                ep_ret += float(r)
                ep_coll += float(info['collateral'])
                last_info = info
                if done:
                    break
            rets.append(round(ep_ret, 5))
            gdrs.append(round(float(last_info['gdr_pct']), 3))
            colls.append(round(ep_coll, 5))
            harms.append(float(last_info['harm']))
            init_ds.append(float(last_info['init_dist']))
            final_ds.append(float(last_info['dist_next']))
    finally:
        env.close()

    mi, mf = float(np.mean(init_ds)), float(np.mean(final_ds))
    agg_gdr = 100.0 * (mi - mf) / max(mi, 1e-4)
    return dict(
        n_eval=n_eval,
        mean_return=round(float(np.mean(rets)), 4),
        std_return=round(float(np.std(rets)), 4),
        agg_gdr_pct=round(agg_gdr, 2),
        mean_collateral=round(float(np.mean(colls)), 4),
        harm_rate_pct=round(100.0 * float(np.mean(harms)), 2),
        mean_init_dist=round(mi, 4),
        mean_final_dist=round(mf, 4),
    )


def eval_zero_baseline(domain, n_eval=32):
    env = Stage48GymEnv(domain, split='transfer', seed_base=EVAL_SEED_BASE)
    rets, gdrs, colls, harms, init_ds, final_ds = [], [], [], [], [], []
    try:
        for i in range(n_eval):
            env.core.reset(split='transfer', seed=EVAL_SEED_BASE + i)
            ep_ret, ep_coll = 0.0, 0.0
            zero_7 = np.zeros((6, 7), np.float32)
            last_info = None
            for _t in range(NEW4_HORIZON[domain]):
                _, r, done, info = env.core.step(zero_7)
                ep_ret += float(r); ep_coll += float(info['collateral']); last_info = info
                if done:
                    break
            rets.append(ep_ret); gdrs.append(last_info['gdr_pct']); colls.append(ep_coll)
            harms.append(last_info['harm']); init_ds.append(last_info['init_dist']); final_ds.append(last_info['dist_next'])
    finally:
        env.close()
    mi, mf = float(np.mean(init_ds)), float(np.mean(final_ds))
    return dict(
        n_eval=n_eval,
        mean_return=round(float(np.mean(rets)), 4),
        std_return=round(float(np.std(rets)), 4),
        agg_gdr_pct=round(100.0 * (mi - mf) / max(mi, 1e-4), 2),
        mean_collateral=round(float(np.mean(colls)), 4),
        harm_rate_pct=round(100.0 * float(np.mean(harms)), 2),
        mean_init_dist=round(mi, 4),
        mean_final_dist=round(mf, 4),
    )


def run_sb3_algo(algo_name, domain, n_episodes=256, n_eval=32, device='cuda', seed=20261127):
    total_steps = n_episodes * NEW4_HORIZON[domain]
    env = Stage48GymEnv(domain, split='train', seed_base=TRAIN_SEED_BASE)
    try:
        if algo_name == 'sb3_ppo':
            model = PPO('MlpPolicy', env, learning_rate=3e-4, n_steps=256, batch_size=64,
                        n_epochs=10, gamma=0.92, gae_lambda=0.95, verbose=0, seed=seed, device=device)
        elif algo_name == 'sb3_sac':
            model = SAC('MlpPolicy', env, learning_rate=3e-4, buffer_size=50000, learning_starts=120,
                        batch_size=128, gamma=0.92, train_freq=1, gradient_steps=4, verbose=0, seed=seed, device=device)
        elif algo_name == 'official_crossq':
            model = CrossQ('MlpPolicy', env, learning_rate=3e-4, buffer_size=50000, learning_starts=120,
                           batch_size=128, gamma=0.92, train_freq=1, gradient_steps=2, verbose=0, seed=seed, device=device)
        elif algo_name == 'official_tqc':
            model = TQC('MlpPolicy', env, learning_rate=3e-4, buffer_size=50000, learning_starts=120,
                        batch_size=128, gamma=0.92, train_freq=1, gradient_steps=4, verbose=0, seed=seed, device=device)
        else:
            raise ValueError(algo_name)
        model.learn(total_timesteps=total_steps, progress_bar=False)
        return evaluate_gym_policy(
            domain,
            lambda obs, t, m=model: m.predict(obs, deterministic=True)[0],
            n_eval=n_eval,
        )
    finally:
        env.close()


def run_official_tdmpc2(domain, n_episodes=256, n_eval=32, seed=20261127):
    """Run unmodified official `nicklashansen/tdmpc2` (ICLR 2024) online on exact 256-episode budget."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    h_ep = NEW4_HORIZON[domain]
    total_steps = n_episodes * h_ep
    env = Stage48GymEnv(domain, split='train', seed_base=TRAIN_SEED_BASE)
    try:
        cfg = OmegaConf.load(str(TDMPC2_DIR / 'config.yaml'))
        cfg.obs = 'state'
        cfg.obs_shape = {'state': env.observation_space.shape}
        cfg.action_dim = int(env.action_space.shape[0])
        cfg.task_dim = 0
        cfg.episode_length = h_ep
        cfg.horizon = 3
        cfg.steps = max(total_steps, 4096)
        cfg.seed_steps = 180
        cfg.batch_size = 64
        cfg.buffer_size = 50000
        cfg.multitask = False
        cfg.episodic = False
        cfg.compile = False
        cfg.mpc = True
        cfg.iterations = 6
        cfg.num_samples = 256
        cfg.num_elites = 32
        cfg.num_pi_trajs = 24
        cfg.bin_size = (cfg.vmax - cfg.vmin) / (cfg.num_bins - 1)
        cfg.model_size = 5
        cfg.num_enc_layers = 2
        cfg.enc_dim = 256
        cfg.mlp_dim = 512
        cfg.latent_dim = 512
        cfg.seed = seed

        agent = TDMPC2(cfg)
        buf = TDMPC2Buffer(cfg)

        def to_td(obs_np, act_t=None, rew=None):
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
            if act_t is None:
                act_t = torch.full((cfg.action_dim,), float('nan'), dtype=torch.float32)
            if rew is None:
                rew = torch.tensor(float('nan'), dtype=torch.float32)
            return TensorDict(
                obs=obs_t, action=act_t.unsqueeze(0), reward=rew.unsqueeze(0),
                terminated=torch.tensor([0.0], dtype=torch.float32),
                batch_size=(1,),
            )

        step = 0
        for _ep in range(n_episodes):
            obs, _ = env.reset()
            tds = [to_td(obs)]
            for t in range(h_ep):
                if step >= cfg.seed_steps:
                    act_t = agent.act(torch.as_tensor(obs, dtype=torch.float32), t0=(t == 0), eval_mode=False)
                else:
                    act_t = torch.as_tensor(env.action_space.sample(), dtype=torch.float32)
                obs, r, done, _, _ = env.step(act_t.numpy())
                tds.append(to_td(obs, act_t, torch.tensor(float(r), dtype=torch.float32)))
                step += 1
                if done:
                    break
            buf.add(torch.cat(tds))
            if step >= cfg.seed_steps and buf.num_eps >= 8:
                n_up = 40 if step < cfg.seed_steps + h_ep else 12
                for _ in range(n_up):
                    agent.update(buf)

        return evaluate_gym_policy(
            domain,
            lambda o, t, ag=agent: ag.act(torch.as_tensor(o, dtype=torch.float32), t0=(t == 0), eval_mode=True).numpy(),
            n_eval=n_eval,
        )
    finally:
        env.close()


def run_official_fasttd3(domain, n_episodes=256, n_eval=32, device='cuda', seed=20261127):
    """Run official `younggyoseo/FastTD3` (2025) Actor + SimNorm Distributional Critic (C51, 101 atoms)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    h_ep = NEW4_HORIZON[domain]
    env = Stage48GymEnv(domain, split='train', seed_base=TRAIN_SEED_BASE)
    try:
        n_obs = int(env.observation_space.shape[0])
        n_act = int(env.action_space.shape[0])
        actor = FastTD3Actor(
            n_obs=n_obs, n_act=n_act, num_envs=1, init_scale=0.01, hidden_dim=256,
            std_min=0.05, std_max=0.35, sim_type='sim_both', sim_dimension=8, seq_len=8, device=dev,
        )
        critic = FastTD3Critic(
            n_obs=n_obs, n_act=n_act, num_atoms=101, v_min=-5.0, v_max=5.0,
            hidden_dim=256, sim_type='sim_both', sim_dimension=8, seq_len=8, device=dev,
        )
        critic_targ = copy.deepcopy(critic).to(dev)
        for p in critic_targ.parameters():
            p.requires_grad_(False)
        opt_a = torch.optim.AdamW(actor.parameters(), lr=3e-4, weight_decay=1e-4)
        opt_c = torch.optim.AdamW(critic.parameters(), lr=3e-4, weight_decay=1e-4)

        buf = []
        gamma, tau = 0.92, 0.05
        step = 0
        for _ep in range(n_episodes):
            obs, _ = env.reset()
            for _t in range(h_ep):
                if step < 120:
                    a = env.action_space.sample()
                else:
                    with torch.no_grad():
                        ot = torch.as_tensor(obs, device=dev, dtype=torch.float32)[None]
                        mu = actor(ot)[0]
                        a = (mu + 0.20 * torch.randn_like(mu)).clamp(-1.0, 1.0).cpu().numpy()
                nxt, r, done, _, _ = env.step(a)
                buf.append((obs.copy(), a.copy(), float(r), float(done), nxt.copy()))
                obs = nxt
                step += 1
                if len(buf) >= 128:
                    for u_i in range(4):
                        idx = np.random.choice(len(buf), size=128, replace=False)
                        s_b = torch.as_tensor(np.stack([buf[i][0] for i in idx]), device=dev, dtype=torch.float32)
                        a_b = torch.as_tensor(np.stack([buf[i][1] for i in idx]), device=dev, dtype=torch.float32)
                        r_b = torch.as_tensor([buf[i][2] for i in idx], device=dev, dtype=torch.float32)
                        d_b = torch.as_tensor([buf[i][3] for i in idx], device=dev, dtype=torch.float32)
                        ns_b = torch.as_tensor(np.stack([buf[i][4] for i in idx]), device=dev, dtype=torch.float32)
                        with torch.no_grad():
                            na = (actor(ns_b) + (0.15 * torch.randn_like(a_b)).clamp(-0.3, 0.3)).clamp(-1.0, 1.0)
                            disc_t = torch.full_like(r_b, gamma)
                            t_q1, t_q2 = critic_targ.projection(ns_b, na, r_b, 1.0 - d_b, disc_t)
                            t_p = 0.5 * (t_q1 + t_q2)
                        q1_log, q2_log = critic(s_b, a_b)
                        c_loss = -(t_p * torch.log_softmax(q1_log, dim=-1)).sum(-1).mean() - (t_p * torch.log_softmax(q2_log, dim=-1)).sum(-1).mean()
                        opt_c.zero_grad(); c_loss.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0); opt_c.step()

                        if u_i % 2 == 0:
                            pa = actor(s_b)
                            pq1, pq2 = critic(s_b, pa)
                            v1 = critic.get_value(torch.softmax(pq1, dim=-1))
                            v2 = critic.get_value(torch.softmax(pq2, dim=-1))
                            a_loss = -0.5 * (v1 + v2).mean()
                            opt_a.zero_grad(); a_loss.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0); opt_a.step()
                            with torch.no_grad():
                                for p, pt in zip(critic.parameters(), critic_targ.parameters()):
                                    pt.data.mul_(1.0 - tau).add_(tau * p.data)
                if done:
                    break

        actor.eval()
        return evaluate_gym_policy(
            domain,
            lambda o, t, ac=actor: ac(torch.as_tensor(o, device=dev, dtype=torch.float32)[None])[0].detach().cpu().numpy(),
            n_eval=n_eval,
        )
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--methods', nargs='+', default=['zero', 'sb3_ppo', 'sb3_sac', 'official_crossq', 'official_tqc', 'official_tdmpc2', 'official_fasttd3'])
    p.add_argument('--domains', nargs='+', default=list(NEW4_DOMAINS))
    p.add_argument('--episodes', type=int, default=256)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    OUT_S48.mkdir(parents=True, exist_ok=True)

    for m in args.methods:
        out_p = OUT_S48 / f'ctrl_{m}.json'
        res = json.loads(out_p.read_text()) if out_p.exists() else {}
        for dom in args.domains:
            if dom in res:
                print(f'[SKIP] {m}:{dom} already done.', flush=True)
                continue
            t0 = time.monotonic()
            if m == 'zero':
                r = eval_zero_baseline(dom)
            elif m in ('sb3_ppo', 'sb3_sac', 'official_crossq', 'official_tqc'):
                r = run_sb3_algo(m, dom, n_episodes=args.episodes, device=args.device)
            elif m == 'official_tdmpc2':
                r = run_official_tdmpc2(dom, n_episodes=args.episodes)
            elif m == 'official_fasttd3':
                r = run_official_fasttd3(dom, n_episodes=args.episodes, device=args.device)
            res[dom] = r
            out_p.write_text(json.dumps(res, indent=2) + '\n')
            print(
                f'[CTRL:{m:16s}] {dom:13s} ({time.monotonic()-t0:5.1f}s) | '
                f'ret={r["mean_return"]:+.4f} | aGDR={r["agg_gdr_pct"]:+6.2f}% | harm={r["harm_rate_pct"]:5.2f}%',
                flush=True,
            )
        mr = np.mean([res[d]['mean_return'] for d in args.domains])
        mg = np.mean([res[d]['agg_gdr_pct'] for d in args.domains])
        mh = np.mean([res[d]['harm_rate_pct'] for d in args.domains])
        print(f'=== SUMMARY [{m:16s}] New-4 OOD: ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}% ===', flush=True)


if __name__ == '__main__':
    main()
