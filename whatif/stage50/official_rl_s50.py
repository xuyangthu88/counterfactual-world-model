"""Stage 50 Audited Official RL Baselines Runner on Full-State Replayable `val` & Frozen `confirm` Manifests.

Explicit Upstream Attribution & Local Adaptation Scope (every component itemized honestly):
  - `official_fasttd3` (`younggyoseo/FastTD3` @ commit `229ed59`):
      * Reused verbatim from upstream: `Actor`, `Critic` (C51 101-atom distributional critic + `projection()`
        + `get_value()` + clipped double Q), `SimpleReplayBuffer`, `EmpiricalNormalization`, `actor.explore()`,
        AdamW + `CosineAnnealingLR`, delayed `policy_frequency=2`, `torch._foreach_mul_` soft target updates.
      * Local adaptation: thin `FastTD3VecEnvBridgeS50` (16 parallel `Stage50ManifestGymEnv` instances) and
        local training driver `run_official_fasttd3_s50` (NOT unmodified upstream `fast_td3/train.py` CLI entry,
        because upstream CLI targets IsaacLab/Playground GPU-vectorized tasks).
  - `official_tdmpc2` (`nicklashansen/tdmpc2` @ commit `332f19e`):
      * Reused verbatim: `TDMPC2`, `Buffer`, `agent.act()`, `agent.update(buf)`.
      * Local adaptation: PyTorch TensorDict `.to(device)` compatibility patch + `Stage50ManifestGymEnv` wrapper.
  - `official_crossq` / `official_tqc` (`sb3-contrib == 2.9.2`): unmodified `CrossQ.learn()` / `TQC.learn()`.
  - `sb3_ppo` / `sb3_sac` (`stable-baselines3 == 2.9.2`): unmodified `PPO.learn()` / `SAC.learn()`.

Logs exact online episodes, exact online macro-steps, wall-clock training seconds, per-step decision latency
(`plan_ms_per_step`), full-state SHA-256 manifest hash, universal return, AND direct env-API metrics!
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from sb3_contrib import CrossQ, TQC
from stable_baselines3 import PPO, SAC
from tensordict import TensorDict

from whatif.effects.collect import ROOT
from whatif.stage48.envs import NEW4_DOMAINS, NEW4_HORIZON
from whatif.stage49.official_rl_suite import (
    TDMPC2,
    TDMPC2_DIR,
    TDMPC2Buffer,
    FastTD3Actor,
    FastTD3Critic,
    EmpiricalNormalization,
    SimpleReplayBuffer,
    TRAIN_SEED_BASE,
)
from .manifest_s50 import (
    OUT_S50,
    Stage50ManifestGymEnv,
    evaluate_gym_on_manifest_s50,
    load_manifest_s50,
)


class FastTD3VecEnvBridgeS50:
    def __init__(self, domain, num_envs=16, seed_base=TRAIN_SEED_BASE, device='cuda'):
        self.domain = domain
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.envs = [
            Stage50ManifestGymEnv(domain, split='train', seed_base=seed_base + i * 10000)
            for i in range(self.num_envs)
        ]
        self.num_obs = int(self.envs[0].observation_space.shape[0])
        self.num_actions = int(self.envs[0].action_space.shape[0])
        self.max_episode_steps = NEW4_HORIZON[domain]

    def reset(self):
        return torch.as_tensor(np.stack([e.reset()[0] for e in self.envs], axis=0), device=self.device, dtype=torch.float32)

    def step(self, actions_t):
        acts_np = actions_t.detach().cpu().numpy()
        next_obs, raw_next_obs, rews, dones, truncs = [], [], [], [], []
        for i, e in enumerate(self.envs):
            o, r, term, trunc, _ = e.step(acts_np[i])
            done = bool(term or trunc)
            raw_next_obs.append(o)
            next_obs.append(e.reset()[0] if done else o)
            rews.append(float(r))
            dones.append(float(done))
            truncs.append(float(trunc))
        return (
            torch.as_tensor(np.stack(next_obs, axis=0), device=self.device, dtype=torch.float32),
            torch.as_tensor(rews, device=self.device, dtype=torch.float32),
            torch.as_tensor(dones, device=self.device, dtype=torch.float32),
            {
                'time_outs': torch.as_tensor(truncs, device=self.device, dtype=torch.float32),
                'observations': {'raw': {'obs': torch.as_tensor(np.stack(raw_next_obs, axis=0), device=self.device, dtype=torch.float32)}},
            },
        )

    def close(self):
        for e in self.envs:
            e.close()


def _train_fasttd3(domain, n_episodes, device, seed):
    dev = torch.device(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_envs = 16
    h_ep = NEW4_HORIZON[domain]
    total_vec_steps = max(20, (n_episodes * h_ep) // num_envs)
    total_macro_steps = total_vec_steps * num_envs

    envs = FastTD3VecEnvBridgeS50(domain, num_envs=num_envs, seed_base=TRAIN_SEED_BASE, device=device)
    try:
        n_obs, n_act = envs.num_obs, envs.num_actions
        gamma, tau, policy_noise, noise_clip = 0.92, 0.1, 0.05, 0.3
        obs_normalizer = EmpiricalNormalization(shape=n_obs, device=dev)
        actor = FastTD3Actor(
            n_obs=n_obs, n_act=n_act, num_envs=num_envs, device=dev,
            init_scale=0.01, hidden_dim=512, std_min=0.001, std_max=0.4,
            sim_type='', sim_dimension=64, seq_len=8,
        )
        qnet = FastTD3Critic(
            n_obs=n_obs, n_act=n_act, num_atoms=101, v_min=-10.0, v_max=10.0,
            hidden_dim=512, device=dev, sim_type='', sim_dimension=64, seq_len=8,
        )
        qnet_target = FastTD3Critic(
            n_obs=n_obs, n_act=n_act, num_atoms=101, v_min=-10.0, v_max=10.0,
            hidden_dim=512, device=dev, sim_type='', sim_dimension=64, seq_len=8,
        )
        qnet_target.load_state_dict(qnet.state_dict())
        q_opt = torch.optim.AdamW(list(qnet.parameters()), lr=3e-4, weight_decay=0.1)
        a_opt = torch.optim.AdamW(list(actor.parameters()), lr=3e-4, weight_decay=0.1)
        q_sch = torch.optim.lr_scheduler.CosineAnnealingLR(q_opt, T_max=total_vec_steps, eta_min=1e-4)
        a_sch = torch.optim.lr_scheduler.CosineAnnealingLR(a_opt, T_max=total_vec_steps, eta_min=1e-4)
        rb = SimpleReplayBuffer(
            n_env=num_envs, buffer_size=max(2048, total_vec_steps + 64),
            n_obs=n_obs, n_act=n_act, n_critic_obs=n_obs,
            asymmetric_obs=False, playground_mode=False, n_steps=1, gamma=gamma, device=dev,
        )

        @torch.no_grad()
        def soft_update(src, tgt, tau_v):
            s_p = [p.data for p in src.parameters()]
            t_p = [p.data for p in tgt.parameters()]
            torch._foreach_mul_(t_p, 1.0 - tau_v)
            torch._foreach_add_(t_p, s_p, alpha=tau_v)

        obs = envs.reset()
        dones = None
        for gs in range(total_vec_steps):
            with torch.no_grad():
                actions = actor.explore(obs=obs_normalizer(obs), dones=dones)
            next_obs, rewards, dones, infos = envs.step(actions.float())
            truncs = infos['time_outs']
            true_next = torch.where(dones[:, None] > 0, infos['observations']['raw']['obs'], next_obs)
            rb.extend(TensorDict(
                {
                    'observations': obs,
                    'actions': actions.float(),
                    'next': {'observations': true_next, 'rewards': rewards.float(), 'truncations': truncs.long(), 'dones': dones.long()},
                },
                batch_size=(num_envs,),
                device=dev,
            ))
            obs = next_obs
            if gs >= 10:
                for ui in range(4):
                    data = rb.sample(max(1, 256 // num_envs))
                    s_b = obs_normalizer(data['observations'])
                    ns_b = obs_normalizer(data['next']['observations'])
                    a_b = data['actions']
                    r_b = data['next']['rewards']
                    boot = (data['next']['truncations'].bool() | ~data['next']['dones'].bool()).float()
                    disc = gamma ** data['next']['effective_n_steps']
                    with torch.no_grad():
                        na = (actor(ns_b) + (torch.randn_like(a_b) * policy_noise).clamp(-noise_clip, noise_clip)).clamp(-1.0, 1.0)
                        p1, p2 = qnet_target.projection(ns_b, na, r_b, boot, disc)
                        v1, v2 = qnet_target.get_value(p1), qnet_target.get_value(p2)
                        tdist = torch.where(v1.unsqueeze(1) < v2.unsqueeze(1), p1, p2)
                    q1, q2 = qnet(s_b, a_b)
                    ql = -(tdist * F.log_softmax(q1, dim=1)).sum(1).mean() - (tdist * F.log_softmax(q2, dim=1)).sum(1).mean()
                    q_opt.zero_grad(set_to_none=True); ql.backward(); q_opt.step()
                    if ui % 2 == 1:
                        pa = actor(s_b)
                        pq1, pq2 = qnet(s_b, pa)
                        al = -0.5 * (qnet.get_value(F.softmax(pq1, dim=1)) + qnet.get_value(F.softmax(pq2, dim=1))).mean()
                        a_opt.zero_grad(set_to_none=True); al.backward(); a_opt.step()
                        soft_update(qnet, qnet_target, tau)
            q_sch.step()
            a_sch.step()
    finally:
        envs.close()

    actor.eval()
    obs_normalizer.eval()

    @torch.no_grad()
    def act_fn(obs_v, _t):
        ot = torch.as_tensor(obs_v, dtype=torch.float32, device=dev).unsqueeze(0)
        return actor(obs_normalizer(ot))[0].cpu().numpy()

    return act_fn, total_macro_steps


def _train_tdmpc2(domain, n_episodes, device, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = Stage50ManifestGymEnv(domain, split='train', seed_base=TRAIN_SEED_BASE)
    h_ep = NEW4_HORIZON[domain]
    total_macro_steps = n_episodes * h_ep
    try:
        cfg = OmegaConf.load(str(TDMPC2_DIR / 'config.yaml'))
        cfg.obs = 'state'
        cfg.obs_shape = {'state': env.observation_space.shape}
        cfg.action_dim = int(env.action_space.shape[0])
        cfg.task_dim = 0
        cfg.episode_length = h_ep
        cfg.horizon = min(3, h_ep)
        cfg.steps = max(total_macro_steps, 4096)
        cfg.seed_steps = min(300, max(120, total_macro_steps // 10))
        cfg.batch_size = 64
        cfg.buffer_size = 100000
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

        steps_done = 0
        for _ in range(n_episodes):
            o, _ = env.reset()
            tds = [to_td(o)]
            for t in range(h_ep):
                if steps_done >= cfg.seed_steps:
                    act_t = agent.act(torch.as_tensor(o, dtype=torch.float32), t0=(t == 0), eval_mode=False)
                else:
                    act_t = torch.as_tensor(env.action_space.sample(), dtype=torch.float32)
                o, r, term, trunc, _ = env.step(act_t.numpy())
                tds.append(to_td(o, act_t, torch.tensor(float(r), dtype=torch.float32)))
                steps_done += 1
                if term or trunc:
                    break
            buf.add(torch.cat(tds))
            if steps_done >= cfg.seed_steps and buf.num_eps >= 8:
                n_up = 30 if steps_done < cfg.seed_steps + h_ep else (6 if n_episodes >= 1000 else 12)
                for _u in range(n_up):
                    agent.update(buf)
    finally:
        env.close()

    def act_fn(obs_v, t):
        return agent.act(torch.as_tensor(obs_v, dtype=torch.float32), t0=(t == 0), eval_mode=True).numpy()

    return act_fn, total_macro_steps


def _train_sb3(method, domain, n_episodes, device, seed):
    env = Stage50ManifestGymEnv(domain, split='train', seed_base=TRAIN_SEED_BASE)
    total_macro_steps = n_episodes * NEW4_HORIZON[domain]
    try:
        if method == 'sb3_ppo':
            m = PPO('MlpPolicy', env, learning_rate=3e-4, n_steps=min(256, total_macro_steps), batch_size=64,
                    gamma=0.92, seed=seed, device='cpu', verbose=0)
        elif method == 'sb3_sac':
            m = SAC('MlpPolicy', env, learning_rate=3e-4, batch_size=128, buffer_size=max(10000, total_macro_steps),
                    learning_starts=min(256, total_macro_steps // 4), gamma=0.92, seed=seed, device=device, verbose=0)
        elif method == 'official_tqc':
            m = TQC('MlpPolicy', env, learning_rate=3e-4, batch_size=128, buffer_size=max(10000, total_macro_steps),
                    learning_starts=min(256, total_macro_steps // 4), gamma=0.92, seed=seed, device=device, verbose=0)
        elif method == 'official_crossq':
            m = CrossQ('MlpPolicy', env, learning_rate=3e-4, batch_size=128, buffer_size=max(10000, total_macro_steps),
                       learning_starts=min(256, total_macro_steps // 4), gamma=0.92, seed=seed, device=device, verbose=0)
        else:
            raise ValueError(method)
        m.learn(total_timesteps=total_macro_steps, progress_bar=False)
    finally:
        env.close()

    def act_fn(obs_v, _t):
        return m.predict(obs_v, deterministic=True)[0]

    return act_fn, total_macro_steps


def run_official_rl_s50(methods, episodes=(256, 2000), splits=('confirm',), domains=NEW4_DOMAINS,
                        device='cuda', seed=20261127, force=False):
    OUT_S50.mkdir(parents=True, exist_ok=True)
    manifests = {sp: load_manifest_s50(sp) for sp in splits}

    for method in methods:
        ep_list = [0] if method == 'zero' else list(episodes)
        for n_ep in ep_list:
            tag = 'zero' if method == 'zero' else f'{method}_ep{n_ep}'
            out_p = OUT_S50 / f'ctrl_{tag}.json'
            res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
            for dom in domains:
                if dom in res and all(sp in res[dom] for sp in splits):
                    print(f'[SKIP] {tag}:{dom} already has {splits}.', flush=True)
                    continue
                t0 = time.monotonic()
                if method == 'zero':
                    env_tmp = Stage50ManifestGymEnv(dom)
                    act_dim = env_tmp.action_space.shape[0]
                    env_tmp.close()
                    act_fn = lambda _o, _t, d=act_dim: np.zeros(d, dtype=np.float32)
                    macro_steps = 0
                elif method == 'official_fasttd3':
                    act_fn, macro_steps = _train_fasttd3(dom, n_ep, device, seed)
                elif method == 'official_tdmpc2':
                    act_fn, macro_steps = _train_tdmpc2(dom, n_ep, device, seed)
                else:
                    act_fn, macro_steps = _train_sb3(method, dom, n_ep, device, seed)
                train_sec = round(time.monotonic() - t0, 1)
                res.setdefault(dom, {})
                for sp in splits:
                    res[dom][sp] = evaluate_gym_on_manifest_s50(dom, act_fn, manifests[sp][dom])
                res[dom]['budget'] = dict(
                    offline_wm_scenes=0,
                    online_episodes=int(n_ep),
                    online_macro_steps=int(macro_steps),
                    train_sec=train_sec,
                )
                out_p.write_text(json.dumps(res, indent=2) + '\n')
                parts = ' | '.join(
                    f'{sp.upper()}={res[dom][sp]["mean_return"]:+.4f}(succ={res[dom][sp]["goal_thresh_success_pct"]:4.1f}%,{res[dom][sp]["plan_ms_per_step"]:.2f}ms)'
                    for sp in splits
                )
                print(f'[S50-RL:{tag:24s}] {dom:13s} ({train_sec:5.1f}s, {macro_steps:5d} steps) | {parts}', flush=True)
            if all(d in res and all(sp in res[d] for sp in splits) for d in NEW4_DOMAINS):
                for sp in splits:
                    mr = np.mean([res[d][sp]['mean_return'] for d in NEW4_DOMAINS])
                    mg = np.mean([res[d][sp]['agg_gdr_pct'] for d in NEW4_DOMAINS])
                    ms = np.mean([res[d][sp]['goal_thresh_success_pct'] for d in NEW4_DOMAINS])
                    ml = np.mean([res[d][sp]['plan_ms_per_step'] for d in NEW4_DOMAINS])
                    print(f'=== SUMMARY [{tag:24s}:{sp:7s}] ret={mr:+.4f} | aGDR={mg:+.2f}% | thresh_succ={ms:.2f}% | {ml:.2f}ms/step ===', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--methods', nargs='+', default=['zero', 'official_tqc', 'sb3_ppo', 'sb3_sac', 'official_tdmpc2', 'official_fasttd3', 'official_crossq'])
    p.add_argument('--episodes', type=int, nargs='+', default=[256, 2000])
    p.add_argument('--splits', nargs='+', default=['confirm'], choices=['val', 'confirm'])
    p.add_argument('--domains', nargs='+', default=list(NEW4_DOMAINS))
    p.add_argument('--device', default='cuda')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    run_official_rl_s50(args.methods, episodes=args.episodes, splits=tuple(args.splits), domains=args.domains, device=args.device, force=args.force)
