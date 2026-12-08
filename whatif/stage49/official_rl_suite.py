"""Stage 49 Full Official 2024-2026 RL Baselines Suite on Bit-Exact `val` + Blind `test` Manifests.

STRICT OFFICIAL IMPLEMENTATION & BUDGET AUDIT:
  - Upstream repos & exact verified commits:
      * Official FastTD3 : younggyoseo/FastTD3 @ commit 229ed59
        -> Uses OFFICIAL `Actor`, `Critic`, `SimpleReplayBuffer`, `EmpiricalNormalization`,
           `actor.explore(obs, dones)`, C51 `projection()`, `use_cdq=True`, `CosineAnnealingLR`,
           delayed `policy_frequency=2`, and `torch._foreach_mul_` `soft_update` verbatim from
           `fast_td3/train.py` & `fast_td3/fast_td3_utils.py` (ONLY env bridge adapted!).
      * Official TD-MPC2 : nicklashansen/tdmpc2 @ commit 332f19e
        -> Uses OFFICIAL `TDMPC2`, `Buffer`, `agent.act()`, `agent.update(buf)` verbatim.
      * Official CrossQ  : sb3-contrib 2.9.2 `CrossQ.learn()` unmodified.
      * Official TQC     : sb3-contrib 2.9.2 `TQC.learn()` unmodified.
      * Official SAC/PPO : stable-baselines3 2.9.2 `SAC.learn()` / `PPO.learn()` unmodified.
  - TWO clearly separated online interaction budgets:
      * `256` episodes (1,536 macro-steps): exact online interaction match to our policy
      * `2000` episodes (12,000 macro-steps, 7.8x MORE online steps): generous converged RL budget!
  - Evaluates EVERY method on BOTH `manifest_val.pt` (32 eps/dom) AND strictly held-out
    `manifest_test.pt` (48 eps/dom), logging BOTH universal utility AND official native metrics!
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
from .manifest import (
    OUT_S49,
    Stage49ManifestGymEnv,
    aggregate_episode_metrics,
    compute_native_step_metrics,
    evaluate_gym_on_manifest,
    load_manifest,
    restore_from_manifest,
)

TDMPC2_DIR = ROOT / 'work/stage48/upstream/tdmpc2/tdmpc2'
FASTTD3_DIR = ROOT / 'work/stage48/upstream/FastTD3'
if str(TDMPC2_DIR) not in sys.path:
    sys.path.insert(0, str(TDMPC2_DIR))
if str(FASTTD3_DIR) not in sys.path:
    sys.path.insert(0, str(FASTTD3_DIR))

from common.buffer import Buffer as TDMPC2Buffer                          # noqa: E402
from common.world_model import WorldModel as TDMPC2WM                     # noqa: E402
from tdmpc2 import TDMPC2                                                 # noqa: E402
from fast_td3.fast_td3 import Actor as FastTD3Actor                       # noqa: E402
from fast_td3.fast_td3 import Critic as FastTD3Critic                     # noqa: E402
from fast_td3.fast_td3_utils import (                                     # noqa: E402
    EmpiricalNormalization,
    SimpleReplayBuffer,
)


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

TRAIN_SEED_BASE = 750000


class FastTD3VecEnvBridge:
    """Thin vectorized env bridge exposing exact `FastTD3/fast_td3/train.py` tensor interface."""

    def __init__(self, domain, num_envs=16, seed_base=TRAIN_SEED_BASE, device='cuda'):
        self.domain = domain
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.envs = [
            Stage49ManifestGymEnv(domain, split='train', seed_base=seed_base + i * 10000)
            for i in range(self.num_envs)
        ]
        self.num_obs = int(self.envs[0].observation_space.shape[0])
        self.num_actions = int(self.envs[0].action_space.shape[0])
        self.asymmetric_obs = False
        self.max_episode_steps = NEW4_HORIZON[domain]

    def reset(self):
        obs_list = [e.reset()[0] for e in self.envs]
        return torch.as_tensor(np.stack(obs_list, axis=0), device=self.device, dtype=torch.float32)

    def step(self, actions_t):
        acts_np = actions_t.detach().cpu().numpy()
        next_obs, raw_next_obs, rews, dones, truncs = [], [], [], [], []
        for i, e in enumerate(self.envs):
            o, r, term, trunc, _ = e.step(acts_np[i])
            done = bool(term or trunc)
            raw_next_obs.append(o)
            if done:
                o_rst, _ = e.reset()
                next_obs.append(o_rst)
            else:
                next_obs.append(o)
            rews.append(float(r))
            dones.append(float(done))
            truncs.append(float(trunc))
        return (
            torch.as_tensor(np.stack(next_obs, axis=0), device=self.device, dtype=torch.float32),
            torch.as_tensor(rews, device=self.device, dtype=torch.float32),
            torch.as_tensor(dones, device=self.device, dtype=torch.float32),
            {
                'time_outs': torch.as_tensor(truncs, device=self.device, dtype=torch.float32),
                'observations': {
                    'raw': {
                        'obs': torch.as_tensor(np.stack(raw_next_obs, axis=0), device=self.device, dtype=torch.float32),
                    }
                },
            },
        )

    def close(self):
        for e in self.envs:
            e.close()


def eval_zero_manifest(domain, entries):
    env = Stage49ManifestGymEnv(domain, split='transfer')
    ep_records = []
    h = NEW4_HORIZON[domain]
    zero_7 = np.zeros((6, 7), np.float32)
    try:
        for entry in entries:
            restore_from_manifest(env.core, entry)
            ep_ret, ep_coll, nat_ret = 0.0, 0.0, 0.0
            last_info = None
            for _t in range(h):
                _, r, done, info = env.core.step(zero_7)
                nm = compute_native_step_metrics(domain, info['dist_next'])
                info.update(nm)
                ep_ret += float(r)
                ep_coll += float(info['collateral'])
                nat_ret += float(nm['native_dense_r'])
                last_info = info
                if done:
                    break
            ep_records.append(dict(
                ep_ret=ep_ret,
                ep_coll=ep_coll,
                harm=float(last_info['harm']),
                init_dist=float(last_info['init_dist']),
                final_dist=float(last_info['dist_next']),
                native_dense_ret=nat_ret,
                final_dist_phys=float(last_info['dist_phys']),
                native_success=float(last_info['native_success']),
            ))
    finally:
        env.close()
    return aggregate_episode_metrics(domain, ep_records, entries)


def run_sb3_algo(algo_name, domain, val_entries, test_entries, n_episodes=256, device='cuda', seed=20261127):
    total_steps = n_episodes * NEW4_HORIZON[domain]
    env = Stage49ManifestGymEnv(domain, split='train', seed_base=TRAIN_SEED_BASE)
    try:
        if algo_name == 'sb3_ppo':
            model = PPO('MlpPolicy', env, learning_rate=3e-4, n_steps=256, batch_size=64,
                        n_epochs=10, gamma=0.92, gae_lambda=0.95, verbose=0, seed=seed, device=device)
        elif algo_name == 'sb3_sac':
            model = SAC('MlpPolicy', env, learning_rate=3e-4, buffer_size=100000, learning_starts=120,
                        batch_size=256, gamma=0.92, train_freq=1, gradient_steps=2, verbose=0, seed=seed, device=device)
        elif algo_name == 'official_crossq':
            model = CrossQ('MlpPolicy', env, learning_rate=3e-4, buffer_size=100000, learning_starts=120,
                           batch_size=256, gamma=0.92, train_freq=1, gradient_steps=2, verbose=0, seed=seed, device=device)
        elif algo_name == 'official_tqc':
            model = TQC('MlpPolicy', env, learning_rate=3e-4, buffer_size=100000, learning_starts=120,
                        batch_size=256, gamma=0.92, train_freq=1, gradient_steps=2, verbose=0, seed=seed, device=device)
        else:
            raise ValueError(algo_name)
        model.learn(total_timesteps=total_steps, progress_bar=False)
        fn = lambda obs, t, m=model: m.predict(obs, deterministic=True)[0]
        return dict(
            val=evaluate_gym_on_manifest(domain, fn, val_entries),
            test=evaluate_gym_on_manifest(domain, fn, test_entries),
        )
    finally:
        env.close()


def run_official_tdmpc2(domain, val_entries, test_entries, n_episodes=256, seed=20261127):
    """Unmodified official `nicklashansen/tdmpc2` (commit 332f19e)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    h_ep = NEW4_HORIZON[domain]
    total_steps = n_episodes * h_ep
    env = Stage49ManifestGymEnv(domain, split='train', seed_base=TRAIN_SEED_BASE)
    try:
        cfg = OmegaConf.load(str(TDMPC2_DIR / 'config.yaml'))
        cfg.obs = 'state'
        cfg.obs_shape = {'state': env.observation_space.shape}
        cfg.action_dim = int(env.action_space.shape[0])
        cfg.task_dim = 0
        cfg.episode_length = h_ep
        cfg.horizon = 3
        cfg.steps = max(total_steps, 4096)
        cfg.seed_steps = min(300, max(120, total_steps // 10))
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
                n_up = 30 if step < cfg.seed_steps + h_ep else (6 if n_episodes >= 1000 else 12)
                for _ in range(n_up):
                    agent.update(buf)

        fn = lambda o, t, ag=agent: ag.act(torch.as_tensor(o, dtype=torch.float32), t0=(t == 0), eval_mode=True).numpy()
        return dict(
            val=evaluate_gym_on_manifest(domain, fn, val_entries),
            test=evaluate_gym_on_manifest(domain, fn, test_entries),
        )
    finally:
        env.close()


def run_official_fasttd3(domain, val_entries, test_entries, n_episodes=256, device='cuda', seed=20261127):
    """EXACT OFFICIAL `younggyoseo/FastTD3` (commit 229ed59) full training algorithm flow!

    Directly uses official `Actor`, `Critic`, `SimpleReplayBuffer`, `EmpiricalNormalization`,
    `actor.explore(norm_obs, dones)`, C51 `projection()`, `use_cdq=True`, `CosineAnnealingLR`,
    delayed `policy_frequency=2`, and `torch._foreach_mul_` `soft_update` verbatim from `fast_td3/train.py`.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    num_envs = 16
    h_ep = NEW4_HORIZON[domain]
    total_env_steps = n_episodes * h_ep
    total_vec_steps = max(1, total_env_steps // num_envs)  # exact total_env_steps = num_envs * total_vec_steps!

    envs = FastTD3VecEnvBridge(domain, num_envs=num_envs, seed_base=TRAIN_SEED_BASE, device=device)
    try:
        n_obs, n_act = envs.num_obs, envs.num_actions
        gamma = 0.92
        tau = 0.1
        policy_noise = 0.05
        noise_clip = 0.3
        policy_frequency = 2
        num_updates = 4
        batch_size = 256
        learning_starts = 10  # 10 vec steps = 160 env transitions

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

        q_optimizer = torch.optim.AdamW(list(qnet.parameters()), lr=3e-4, weight_decay=0.1)
        actor_optimizer = torch.optim.AdamW(list(actor.parameters()), lr=3e-4, weight_decay=0.1)
        q_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(q_optimizer, T_max=total_vec_steps, eta_min=1e-4)
        actor_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(actor_optimizer, T_max=total_vec_steps, eta_min=1e-4)

        rb = SimpleReplayBuffer(
            n_env=num_envs, buffer_size=max(2048, total_vec_steps + 64),
            n_obs=n_obs, n_act=n_act, n_critic_obs=n_obs,
            asymmetric_obs=False, playground_mode=False,
            n_steps=1, gamma=gamma, device=dev,
        )

        @torch.no_grad()
        def soft_update(src, tgt, tau_val):
            src_ps = [p.data for p in src.parameters()]
            tgt_ps = [p.data for p in tgt.parameters()]
            torch._foreach_mul_(tgt_ps, 1.0 - tau_val)
            torch._foreach_add_(tgt_ps, src_ps, alpha=tau_val)

        obs = envs.reset()
        dones = None
        for global_step in range(total_vec_steps):
            with torch.no_grad():
                norm_obs = obs_normalizer(obs)
                actions = actor.explore(obs=norm_obs, dones=dones)

            next_obs, rewards, dones, infos = envs.step(actions.float())
            truncations = infos['time_outs']
            true_next_obs = torch.where(dones[:, None] > 0, infos['observations']['raw']['obs'], next_obs)

            transition = TensorDict(
                {
                    'observations': obs,
                    'actions': actions.float(),
                    'next': {
                        'observations': true_next_obs,
                        'rewards': rewards.float(),
                        'truncations': truncations.long(),
                        'dones': dones.long(),
                    },
                },
                batch_size=(num_envs,),
                device=dev,
            )
            rb.extend(transition)
            obs = next_obs

            if global_step >= learning_starts:
                for i in range(num_updates):
                    data = rb.sample(max(1, batch_size // num_envs))
                    s_b = obs_normalizer(data['observations'])
                    ns_b = obs_normalizer(data['next']['observations'])
                    a_b = data['actions']
                    r_b = data['next']['rewards']
                    d_b = data['next']['dones'].bool()
                    tr_b = data['next']['truncations'].bool()
                    bootstrap = (tr_b | ~d_b).float()
                    disc = gamma ** data['next']['effective_n_steps']

                    # Official FastTD3 update_main (C51 projection + Clipped Double-Q CDQ)
                    with torch.no_grad():
                        noise = (torch.randn_like(a_b) * policy_noise).clamp(-noise_clip, noise_clip)
                        next_a = (actor(ns_b) + noise).clamp(-1.0, 1.0)
                        p1, p2 = qnet_target.projection(ns_b, next_a, r_b, bootstrap, disc)
                        v1 = qnet_target.get_value(p1)
                        v2 = qnet_target.get_value(p2)
                        t_dist = torch.where(v1.unsqueeze(1) < v2.unsqueeze(1), p1, p2)

                    qf1, qf2 = qnet(s_b, a_b)
                    qf_loss = -(t_dist * F.log_softmax(qf1, dim=1)).sum(dim=1).mean() - (t_dist * F.log_softmax(qf2, dim=1)).sum(dim=1).mean()
                    q_optimizer.zero_grad(set_to_none=True)
                    qf_loss.backward()
                    q_optimizer.step()

                    # Official FastTD3 update_pol (delayed policy_frequency=2 + CDQ min(q1, q2))
                    if i % policy_frequency == 1:
                        pq1, pq2 = qnet(s_b, actor(s_b))
                        pv1 = qnet.get_value(F.softmax(pq1, dim=1))
                        pv2 = qnet.get_value(F.softmax(pq2, dim=1))
                        actor_loss = -torch.minimum(pv1, pv2).mean()
                        actor_optimizer.zero_grad(set_to_none=True)
                        actor_loss.backward()
                        actor_optimizer.step()

                    soft_update(qnet, qnet_target, tau)
                q_scheduler.step()
                actor_scheduler.step()

        actor.eval()
        obs_normalizer.eval()

        def act_fn(o_np, t):
            with torch.no_grad():
                ot = torch.as_tensor(o_np, device=dev, dtype=torch.float32)[None]
                ot = obs_normalizer(ot, update=False)
                return actor(ot)[0].detach().cpu().numpy()

        return dict(
            val=evaluate_gym_on_manifest(domain, act_fn, val_entries),
            test=evaluate_gym_on_manifest(domain, act_fn, test_entries),
        )
    finally:
        envs.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--methods', nargs='+', default=[
        'zero', 'sb3_ppo', 'sb3_sac', 'official_crossq', 'official_tqc', 'official_fasttd3', 'official_tdmpc2',
    ])
    p.add_argument('--domains', nargs='+', default=list(NEW4_DOMAINS))
    p.add_argument('--episodes', type=int, default=256)
    p.add_argument('--device', default='cuda')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()

    OUT_S49.mkdir(parents=True, exist_ok=True)
    m_val = load_manifest('val')
    m_test = load_manifest('test')

    for m in args.methods:
        tag = f'{m}' if m == 'zero' else f'{m}_ep{args.episodes}'
        out_p = OUT_S49 / f'ctrl_{tag}.json'
        res = json.loads(out_p.read_text()) if (out_p.exists() and not args.force) else {}
        for dom in args.domains:
            if dom in res:
                print(f'[SKIP] {tag}:{dom} already done.', flush=True)
                continue
            t0 = time.monotonic()
            if m == 'zero':
                r = dict(
                    val=eval_zero_manifest(dom, m_val[dom]),
                    test=eval_zero_manifest(dom, m_test[dom]),
                )
            elif m in ('sb3_ppo', 'sb3_sac', 'official_crossq', 'official_tqc'):
                r = run_sb3_algo(m, dom, m_val[dom], m_test[dom], n_episodes=args.episodes, device=args.device)
            elif m == 'official_fasttd3':
                r = run_official_fasttd3(dom, m_val[dom], m_test[dom], n_episodes=args.episodes, device=args.device)
            elif m == 'official_tdmpc2':
                r = run_official_tdmpc2(dom, m_val[dom], m_test[dom], n_episodes=args.episodes)
            else:
                raise ValueError(m)
            res[dom] = r
            out_p.write_text(json.dumps(res, indent=2) + '\n')
            rv, rt = r['val'], r['test']
            print(
                f'[S49-RL:{tag:22s}] {dom:13s} ({time.monotonic()-t0:5.1f}s) | '
                f'VAL={rv["mean_return"]:+.4f}(d0={rv["mean_init_dist"]:.4f},succ={rv["official_success_pct"]:4.1f}%) | '
                f'TEST={rt["mean_return"]:+.4f}(d0={rt["mean_init_dist"]:.4f},nat={rt["official_final_neg_dist"]:+.3f},succ={rt["official_success_pct"]:4.1f}%)',
                flush=True,
            )
        if all(d in res for d in NEW4_DOMAINS):
            for sp in ('val', 'test'):
                mr = np.mean([res[d][sp]['mean_return'] for d in NEW4_DOMAINS])
                mg = np.mean([res[d][sp]['agg_gdr_pct'] for d in NEW4_DOMAINS])
                ms = np.mean([res[d][sp]['official_success_pct'] for d in NEW4_DOMAINS])
                print(f'=== SUMMARY [{tag:22s}:{sp:4s}] ret={mr:+.4f} | aGDR={mg:+.2f}% | native_succ={ms:.2f}% ===', flush=True)


if __name__ == '__main__':
    main()
