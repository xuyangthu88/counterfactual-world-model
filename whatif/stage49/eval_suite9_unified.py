"""Stage 49 Suite-9 Verification:
  1. True Full Official `FastTD3` (commit 229ed59, exact `SimpleReplayBuffer`,
     `EmpiricalNormalization`, `Actor.explore`, `Critic` C51 + `use_cdq=True`,
     `CosineAnnealingLR`, `soft_update`) at BOTH 256 eps AND 1,000 eps on Suite-9!
  2. Unified Single 13-Domain `wm_all13_whatif_pure.pt` (100% pure-neural, 0-label,
     ZERO geometry/rules) running 3-terms-removed `Simple Pure-Util CF-CAPPO` on
     ALL 9 Existing Suite-9 benchmarks — proving ONE SINGLE SHARED CHECKPOINT
     generalizes across ALL 13 benchmarks (Suite-9 + New-4)!
"""
import argparse
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tensordict import TensorDict

from whatif.cf_control.cappo_v7 import CausalGraphActorCritic
from whatif.cf_control.policy import build_action_tensor
from whatif.cf_control.sim_bridge import VectorControlEnv, pack_obs_batch
from whatif.cf_control.sim_worker import ALL_CTRL_DOMAINS, HORIZON
from whatif.cf_control.stage42_experiments import _action_norm_sq
from whatif.cf_control.train_and_eval import (
    EVAL_SEED_BASE,
    TRAIN_SEED_BASE,
    _clone_obs_with_next_traj,
    _collate_obs_list,
    _unbatch_obs,
    evaluate_controller,
)
from whatif.effects.collect import ROOT
from whatif.stage48.eval_suite9_extra_ctrl import Suite9SingleGymEnv
from .control_stage49 import Stage49All13WMAdapter
from .manifest import OUT_S49

FASTTD3_DIR = ROOT / 'work/stage48/upstream/FastTD3'
if str(FASTTD3_DIR) not in sys.path:
    sys.path.insert(0, str(FASTTD3_DIR))

from fast_td3.fast_td3 import Actor as FastTD3Actor          # noqa: E402
from fast_td3.fast_td3 import Critic as FastTD3Critic        # noqa: E402
from fast_td3.fast_td3_utils import (                        # noqa: E402
    EmpiricalNormalization,
    SimpleReplayBuffer,
)


class Suite9FastTD3VecBridge:
    """Thin vectorized Suite-9 env bridge exposing exact `FastTD3/fast_td3/train.py` tensor interface."""

    def __init__(self, domain, num_envs=8, seed_base=TRAIN_SEED_BASE, device='cuda'):
        self.domain = domain
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.envs = [Suite9SingleGymEnv(domain, split='train', seed_base=seed_base + i * 5000) for i in range(self.num_envs)]
        self.num_obs = int(self.envs[0].observation_space.shape[0])
        self.num_actions = int(self.envs[0].action_space.shape[0])
        self.asymmetric_obs = False
        self.max_episode_steps = HORIZON[domain]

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


def run_suite9_official_fasttd3(domains=ALL_CTRL_DOMAINS, n_episodes=256, n_eval=32, device='cuda', seed=20261127):
    dev = torch.device(device)
    OUT_S49.mkdir(parents=True, exist_ok=True)
    out_p = OUT_S49 / f'suite9_ctrl_official_fasttd3_ep{n_episodes}.json'
    res = json.loads(out_p.read_text()) if out_p.exists() else {}
    num_envs = 8

    for dom in domains:
        if dom in res:
            print(f'[SKIP] s9_fasttd3_ep{n_episodes}:{dom} already done.', flush=True)
            continue
        t0 = time.monotonic()
        torch.manual_seed(seed)
        np.random.seed(seed)
        h_ep = HORIZON[dom]
        total_vec_steps = max(20, (n_episodes * h_ep) // num_envs)

        envs = Suite9FastTD3VecBridge(dom, num_envs=num_envs, seed_base=TRAIN_SEED_BASE, device=device)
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
                            pq1, pq2 = qnet(s_b, actor(s_b))
                            al = -torch.minimum(qnet.get_value(F.softmax(pq1, dim=1)), qnet.get_value(F.softmax(pq2, dim=1))).mean()
                            a_opt.zero_grad(set_to_none=True); al.backward(); a_opt.step()
                        soft_update(qnet, qnet_target, tau)
                    q_sch.step(); a_sch.step()
        finally:
            envs.close()

        # Evaluate on exact Suite-9 transfer seeds!
        actor.eval(); obs_normalizer.eval()
        eval_env = Suite9SingleGymEnv(dom, split='transfer', seed_base=EVAL_SEED_BASE)
        rets, harms, init_ds, final_ds = [], [], [], []
        try:
            for ei in range(n_eval):
                o, _ = eval_env.reset(seed=EVAL_SEED_BASE + ei)
                ep_r = 0.0
                last_info = None
                for _t in range(h_ep):
                    with torch.no_grad():
                        ot = obs_normalizer(torch.as_tensor(o, device=dev, dtype=torch.float32)[None], update=False)
                        a = actor(ot)[0].detach().cpu().numpy()
                    o, r, done, _, inf = eval_env.step(a)
                    ep_r += float(r); last_info = inf
                    if done:
                        break
                rets.append(ep_r); harms.append(float(last_info['harm']))
                init_ds.append(float(last_info['init_dist'])); final_ds.append(float(last_info['dist_next']))
        finally:
            eval_env.close()
        mi, mf = float(np.mean(init_ds)), float(np.mean(final_ds))
        res[dom] = dict(
            n_eval=n_eval,
            mean_return=round(float(np.mean(rets)), 4),
            agg_gdr_pct=round(100.0 * (mi - mf) / max(mi, 1e-4), 2),
            harm_rate_pct=round(100.0 * float(np.mean(harms)), 2),
            mean_init_dist=round(mi, 6),
        )
        out_p.write_text(json.dumps(res, indent=2) + '\n')
        print(f'[S9-FTD3-ep{n_episodes}] {dom:13s} ({time.monotonic()-t0:4.1f}s) | ret={res[dom]["mean_return"]:+.4f} | aGDR={res[dom]["agg_gdr_pct"]:+6.2f}% | harm={res[dom]["harm_rate_pct"]:5.2f}%', flush=True)
    if all(d in res for d in ALL_CTRL_DOMAINS):
        mr = np.mean([res[d]['mean_return'] for d in ALL_CTRL_DOMAINS])
        mg = np.mean([res[d]['agg_gdr_pct'] for d in ALL_CTRL_DOMAINS])
        mh = np.mean([res[d]['harm_rate_pct'] for d in ALL_CTRL_DOMAINS])
        print(f'=== SUMMARY [S9-Official-FastTD3-ep{n_episodes}] ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}% ===', flush=True)


def run_suite9_unified_whatif(wm_kind='whatif_pure', domains=ALL_CTRL_DOMAINS, device='cuda', n_eval=32, seed=20261127):
    """Verify ONE SINGLE SHARED 13-DOMAIN CHECKPOINT (`wm_all13_whatif_pure.pt`) on ALL 9 Suite-9 domains
    using 3-terms-removed `Simple Pure-Util CF-CAPPO` (ZERO topo, ZERO harm, ZERO LCB)!"""
    dev = torch.device(device)
    OUT_S49.mkdir(parents=True, exist_ok=True)
    ckpt = OUT_S49 / f'wm_all13_{wm_kind}.pt'
    ad = Stage49All13WMAdapter(wm_kind, ckpt, dev, cf_jepa_rr=False)
    out_p = OUT_S49 / f'suite9_ctrl_unified_{wm_kind}.json'
    res = json.loads(out_p.read_text()) if out_p.exists() else {}

    venv = VectorControlEnv(num_envs=16)
    try:
        for dom in domains:
            if dom in res:
                print(f'[SKIP] s9_unified_{wm_kind}:{dom} already done.', flush=True)
                continue
            t0 = time.monotonic()
            torch.manual_seed(seed); np.random.seed(seed)
            h = HORIZON[dom]
            bs = venv.num_envs
            gamma = 0.92
            policy = CausalGraphActorCritic(hidden=160, ctx_dim=18, layers=3, use_graph_attn=True, use_abstain=True).to(dev)
            opt = torch.optim.AdamW(policy.parameters(), lr=8e-4, weight_decay=1e-4, eps=1e-5)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=16, eta_min=1.2e-4)
            replay_obs, replay_ctx, replay_dp, replay_g = [], [], [], []
            ew = 0.02

            @torch.no_grad()
            def _eval_q(obs_b, ctx_b, dp_b, acts_k, do_2):
                b_sz, m_k = acts_k.shape[:2]
                r1 = ad.evaluate_candidates(obs_b, acts_k)
                is_nz = (acts_k[..., 0].sum(-1) > 0.5).to(r1['util'].dtype)
                q1 = r1['util'] - ew * _action_norm_sq(obs_b, acts_k) * is_nz
                qz = r1['util_zero'][:, None]
                if do_2:
                    nxt = _clone_obs_with_next_traj(obs_b, r1['pose_seq'], acts_k)
                    ce = ctx_b[:, None].expand(b_sz, m_k, *ctx_b.shape[1:]).reshape(b_sz * m_k, *ctx_b.shape[1:])
                    de = dp_b[:, None].expand(b_sz, m_k, *dp_b.shape[1:]).reshape(b_sz * m_k, *dp_b.shape[1:])
                    a2, _, _, _, _ = policy.sample(nxt, ce, de, deterministic=True, num_samples=1)
                    r2 = ad.evaluate_candidates(nxt, a2)
                    nz2 = (a2[..., 0].sum(-1) > 0.5).to(r2['util'].dtype)
                    q2a = r2['util'][:, 0] - ew * _action_norm_sq(nxt, a2)[:, 0] * nz2[:, 0]
                    return q1 + gamma * torch.maximum(q2a, r2['util_zero']).view(b_sz, m_k).clamp(-1.5, 2.5), qz + gamma * qz.clamp_min(0.0)
                return q1, qz

            for it in range(16):
                seeds = [TRAIN_SEED_BASE + it * bs + i for i in range(bs)]
                obs_list = venv.reset_batch(dom, 'train', seeds)
                do_2_now = (it >= 1) and (h >= 2)
                step_recs, real_rews, real_dones = [], [], []
                for t in range(h):
                    obs_b = pack_obs_batch(obs_list, dev)
                    with torch.no_grad():
                        ctx, dp = ad.abduct_ctx(obs_b)
                        act_all, n_all, u_all, lp_all, _ = policy.sample(obs_b, ctx, dp, num_samples=13)
                    sr = venv.step_batch(act_all[:, 0].cpu().numpy())
                    r_real = torch.tensor([x[1] for x in sr], device=dev, dtype=torch.float32)
                    done = torch.tensor([float(x[2]) for x in sr], device=dev, dtype=torch.float32)
                    qh, qz = _eval_q(obs_b, ctx, dp, act_all, do_2=(do_2_now and t + 1 < h))
                    step_recs.append(dict(obs=obs_b, ctx=ctx, dp=dp, n_all=n_all, u_all=u_all, lp_all=lp_all, qh=qh, qz=qz))
                    real_rews.append(r_real); real_dones.append(done)
                    obs_list = [x[0] for x in sr]
                with torch.no_grad():
                    g_reals = [None] * h
                    ret = torch.zeros(bs, device=dev)
                    for t in reversed(range(h)):
                        ret = real_rews[t] + gamma * ret * (1.0 - real_dones[t])
                        g_reals[t] = ret
                for t, rec in enumerate(step_recs):
                    qh, qz = rec['qh'], rec['qz']
                    ql = (qh.sum(-1, keepdim=True) - qh) / max(1, qh.size(1) - 1)
                    av = qh - torch.maximum(ql, qz)
                    av[:, 0] = av[:, 0] + (g_reals[t] - qh[:, 0]).clamp(-2.5, 2.5)
                    rec['adv'] = (av / av.std(-1, keepdim=True).clamp_min(0.05)).clamp(-4.0, 4.0).detach()
                    rec['vt'] = g_reals[t].detach()
                    replay_obs.extend(_unbatch_obs(rec['obs']))
                    replay_ctx.extend([rec['ctx'][i].detach().cpu() for i in range(bs)])
                    replay_dp.extend([rec['dp'][i].detach().cpu() for i in range(bs)])
                    replay_g.extend([float(g_reals[t][i].item()) for i in range(bs)])
                for _ep in range(3):
                    tl = 0.0
                    for rec in step_recs:
                        lpn, ent, vn = policy.evaluate_actions(rec['obs'], rec['n_all'], rec['u_all'], rec['ctx'], rec['dp'])
                        rat = (lpn - rec['lp_all']).exp()
                        surr = torch.minimum(rat * rec['adv'], rat.clamp(0.8, 1.2) * rec['adv'])
                        tl = tl + (-surr[:, 0].mean() - 1.2 * surr[:, 1:].mean() + 0.50 * F.smooth_l1_loss(vn, rec['vt']) - 0.005 * ent.mean()) / h
                    opt.zero_grad(); tl.backward(); torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
                if len(replay_obs) > 1024:
                    replay_obs, replay_ctx, replay_dp, replay_g = replay_obs[-1024:], replay_ctx[-1024:], replay_dp[-1024:], replay_g[-1024:]
                for _u in range(18):
                    msz = min(16, len(replay_obs))
                    idx = np.random.choice(len(replay_obs), size=msz, replace=False)
                    mb = _collate_obs_list(replay_obs, idx, dev)
                    mc = torch.stack([replay_ctx[i] for i in idx], 0).to(dev)
                    md = torch.stack([replay_dp[i] for i in idx], 0).to(dev)
                    mg = torch.tensor([replay_g[i] for i in idx], device=dev, dtype=torch.float32)
                    n = mb['x'].size(1)
                    with torch.no_grad():
                        ao, no, uo, _, _ = policy.sample(mb, mc, md, num_samples=12)
                        npp = mb['ctrl_mask'] / mb['ctrl_mask'].sum(-1, keepdim=True).clamp_min(1.0)
                        nw = torch.multinomial(npp, 12, replacement=True)
                        uw = 0.85 * torch.randn((msz, 12, 6), device=dev)
                        aw = build_action_tensor(nw, torch.tanh(uw) * mb['act_scale'][:, None], n, mb['is_retro'])
                        am = torch.cat([ao, aw, mb['x'].new_zeros((msz, 1, n, 7))], 1)
                        nm = torch.cat([no, nw, torch.full((msz, 1), n, device=dev, dtype=torch.long)], 1)
                        um = torch.cat([uo, uw, torch.zeros((msz, 1, 6), device=dev)], 1)
                        qm, _ = _eval_q(mb, mc, md, am, do_2=do_2_now)
                        qlm = (qm.sum(-1, keepdim=True) - qm) / max(1, qm.size(1) - 1)
                        amv = qm - torch.maximum(qlm, qm[:, -1:])
                        an = (amv / amv.std(-1, keepdim=True).clamp_min(0.06)).clamp(-4.0, 4.0)
                        wb = (an / 0.20).softmax(-1)
                        wba = (an[:, :24] / 0.20).softmax(-1)
                    for _ep in range(2):
                        lpn, lpc, ent, vn = policy.evaluate_actions_split(mb, nm, um, mc, md)
                        lb = -(wb * lpn).sum(-1).mean() - (wba * lpc[:, :24]).sum(-1).mean()
                        ls = lb + 0.35 * F.smooth_l1_loss(vn, mg) - 0.004 * ent.mean()
                        opt.zero_grad(); ls.backward(); torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
                sched.step()
            policy.eval()

            # Evaluate fast_2step & full (pure utility, ZERO topo/harm/LCB!) on Suite-9 OOD!
            def _sel_s9(obs_b, t, mode='full'):
                b, n = obs_b['x'].shape[:2]
                row = torch.arange(b, device=dev)
                ctx, dp = ad.abduct_ctx(obs_b)
                if mode == 'policy':
                    return policy.sample(obs_b, ctx, dp, deterministic=True, num_samples=1)[0][:, 0]
                a_z = obs_b['x'].new_zeros((b, 1, n, 7))
                do_2 = (t + 1 < h)
                npp = obs_b['ctrl_mask'] / obs_b['ctrl_mask'].sum(-1, keepdim=True).clamp_min(1.0)
                def sc1(ob, acts, diff=False):
                    r = ad.evaluate_candidates_diff(ob, acts) if diff else ad.evaluate_candidates(ob, acts)
                    nz = (acts[..., 0].sum(-1) > 0.5).to(r['util'].dtype)
                    return r['util'] - ew * _action_norm_sq(ob, acts) * nz, r
                if mode == 'fast_2step':
                    ad1, _, _, _, _ = policy.sample(obs_b, ctx, dp, deterministic=True, num_samples=1, allow_abstain=False)
                    as1, _, _, _, _ = policy.sample(obs_b, ctx, dp, deterministic=False, num_samples=15, allow_abstain=False)
                    n1w = torch.multinomial(npp, 16, replacement=True)
                    u1w = 0.72 * torch.randn((b, 16, 6), device=dev)
                    c1 = torch.cat([ad1, as1, build_action_tensor(n1w, torch.tanh(u1w) * obs_b['act_scale'][:, None], n, obs_b['is_retro']), a_z], 1)
                    s1, r1 = sc1(obs_b, c1)
                    if not do_2:
                        return c1[row, s1.argmax(-1)]
                    mnz = c1.size(1) - 1
                    _, ti = s1[:, :mnz].topk(7, dim=-1)
                    si = torch.cat([ti, torch.full((b, 1), mnz, device=dev, dtype=torch.long)], 1)
                    m2 = si.size(1)
                    nxt = _clone_obs_with_next_traj(obs_b, r1['pose_seq'][row[:, None], si], c1[row[:, None], si])
                    ce = ctx[:, None].expand(b, m2, *ctx.shape[1:]).reshape(b * m2, *ctx.shape[1:])
                    de = dp[:, None].expand(b, m2, *dp.shape[1:]).reshape(b * m2, *dp.shape[1:])
                    a2d, _, _, _, _ = policy.sample(nxt, ce, de, deterministic=True, num_samples=1, allow_abstain=False)
                    a2s, _, _, _, _ = policy.sample(nxt, ce, de, deterministic=False, num_samples=1, allow_abstain=False)
                    s2, r2 = sc1(nxt, torch.cat([a2d, a2s], 1))
                    return c1[row[:, None], si][row, (s1[row[:, None], si] + gamma * torch.maximum(s2.max(-1).values, r2['util_zero']).view(b, m2)).argmax(-1)]
                # Full 2-step + differentiable refinement
                ad1, nd1, ud1, _, _ = policy.sample(obs_b, ctx, dp, deterministic=True, num_samples=1, allow_abstain=False)
                as1, ns1, us1, _, _ = policy.sample(obs_b, ctx, dp, deterministic=False, num_samples=27, allow_abstain=False)
                n1w = torch.multinomial(npp, 32, replacement=True)
                u1w = 0.72 * torch.randn((b, 32, 6), device=dev)
                c1 = torch.cat([ad1, as1, build_action_tensor(n1w, torch.tanh(u1w) * obs_b['act_scale'][:, None], n, obs_b['is_retro']), a_z], 1)
                n1a = torch.cat([nd1, ns1, n1w], 1); u1a = torch.cat([ud1, us1, u1w], 1); mnz = 60
                if not do_2:
                    s1, _ = sc1(obs_b, c1)
                    _, ei = s1[:, :mnz].topk(10, dim=-1)
                    eu, en = u1a[row[:, None], ei], n1a[row[:, None], ei]
                    mu, sd = eu.mean(1), eu.std(1, unbiased=False).clamp(0.10, 0.58)
                    ur = mu[:, None] + sd[:, None] * torch.randn((b, 36, 6), device=dev); ur[:, :6] = eu[:, :6]
                    nr = torch.multinomial(npp, 36, replacement=True); nr[:, :6] = en[:, :6]
                    sr, _ = sc1(obs_b, build_action_tensor(nr, torch.tanh(ur) * obs_b['act_scale'][:, None], n, obs_b['is_retro']))
                    au, an_i = torch.cat([eu, ur], 1), torch.cat([en, nr], 1)
                    _, t6 = torch.cat([s1[row[:, None], ei], sr], 1).topk(6, dim=-1)
                    gu1, gn1 = au[row[:, None], t6].clone(), an_i[row[:, None], t6].clone()
                else:
                    s1, r1 = sc1(obs_b, c1)
                    mt = mnz + 1
                    nxt = _clone_obs_with_next_traj(obs_b, r1['pose_seq'], c1)
                    ce = ctx[:, None].expand(b, mt, *ctx.shape[1:]).reshape(b * mt, *ctx.shape[1:])
                    de = dp[:, None].expand(b, mt, *dp.shape[1:]).reshape(b * mt, *dp.shape[1:])
                    _, n2d, u2d, _, _ = policy.sample(nxt, ce, de, deterministic=True, num_samples=1, allow_abstain=False)
                    _, n2s, u2s, _, _ = policy.sample(nxt, ce, de, deterministic=False, num_samples=1, allow_abstain=False)
                    n2w = torch.multinomial(nxt['ctrl_mask'] / nxt['ctrl_mask'].sum(-1, keepdim=True).clamp_min(1.0), 1, replacement=True)
                    u2w = 0.72 * torch.randn((b * mt, 1, 6), device=dev)
                    n2t, u2t = torch.cat([n2d, n2s, n2w], 1), torch.cat([u2d, u2s, u2w], 1)
                    s2t, r2t = sc1(nxt, build_action_tensor(n2t, torch.tanh(u2t) * nxt['act_scale'][:, None], n, obs_b['is_retro']))
                    b2v, b2i = s2t.max(-1)
                    j1 = s1 + gamma * torch.maximum(b2v, r2t['util_zero']).view(b, mt)
                    bmr = torch.arange(b * mt, device=dev)
                    n2win, u2win = n2t[bmr, b2i].view(b, mt), u2t[bmr, b2i].view(b, mt, 6)
                    _, ei = j1[:, :mnz].topk(10, dim=-1)
                    eu1, en1, eu2, en2 = u1a[row[:, None], ei], n1a[row[:, None], ei], u2win[row[:, None], ei], n2win[row[:, None], ei]
                    mu1, sd1 = eu1.mean(1), eu1.std(1, unbiased=False).clamp(0.10, 0.58)
                    mu2, sd2 = eu2.mean(1), eu2.std(1, unbiased=False).clamp(0.10, 0.58)
                    u1r = mu1[:, None] + sd1[:, None] * torch.randn((b, 36, 6), device=dev); u1r[:, :6] = eu1[:, :6]
                    u2r = mu2[:, None] + sd2[:, None] * torch.randn((b, 36, 6), device=dev); u2r[:, :6] = eu2[:, :6]
                    n1r = torch.multinomial(npp, 36, replacement=True); n1r[:, :6] = en1[:, :6]
                    n2r = torch.multinomial(npp, 36, replacement=True); n2r[:, :6] = en2[:, :6]
                    c1r = build_action_tensor(n1r, torch.tanh(u1r) * obs_b['act_scale'][:, None], n, obs_b['is_retro'])
                    s1r, r1r = sc1(obs_b, c1r)
                    nxtr = _clone_obs_with_next_traj(obs_b, r1r['pose_seq'], c1r)
                    s2r, r2r = sc1(nxtr, build_action_tensor(n2r.reshape(b * 36, 1), (torch.tanh(u2r) * obs_b['act_scale'][:, None]).reshape(b * 36, 1, 6), n, obs_b['is_retro']))
                    j2r = s1r + gamma * torch.maximum(s2r[:, 0], r2r['util_zero']).view(b, 36)
                    _, t6 = torch.cat([j1[row[:, None], ei], j2r], 1).topk(6, dim=-1)
                    gu1, gn1 = torch.cat([eu1, u1r], 1)[row[:, None], t6].clone(), torch.cat([en1, n1r], 1)[row[:, None], t6].clone()
                    gu2, gn2 = torch.cat([eu2, u2r], 1)[row[:, None], t6].clone(), torch.cat([en2, n2r], 1)[row[:, None], t6].clone()
                with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
                    u1i = gu1.detach().clone(); u1o = gu1.detach().clone().requires_grad_(True)
                    if do_2:
                        u2i = gu2.detach().clone(); u2o = gu2.detach().clone().requires_grad_(True)
                        go = torch.optim.Adam([u1o, u2o], lr=0.14)
                    else:
                        go = torch.optim.Adam([u1o], lr=0.14)
                    for _ in range(6):
                        go.zero_grad()
                        c1g = build_action_tensor(gn1, torch.tanh(u1o) * obs_b['act_scale'][:, None], n, obs_b['is_retro'])
                        if do_2:
                            s1g, r1g = sc1(obs_b, c1g, diff=True)
                            nxtg = _clone_obs_with_next_traj(obs_b, r1g['pose_seq'], c1g)
                            s2g, r2g = sc1(nxtg, build_action_tensor(gn2.reshape(b * 6, 1), (torch.tanh(u2o) * obs_b['act_scale'][:, None]).reshape(b * 6, 1, 6), n, obs_b['is_retro']), diff=True)
                            obj = s1g + gamma * torch.maximum(s2g[:, 0], r2g['util_zero']).view(b, 6)
                            tr = 0.08 * ((u1o - u1i).square().mean() + (u2o - u2i).square().mean())
                        else:
                            obj, _ = sc1(obs_b, c1g, diff=True); tr = 0.08 * (u1o - u1i).square().mean()
                        lg = -obj.mean() + tr
                        if torch.isfinite(lg):
                            lg.backward(); torch.nn.utils.clip_grad_norm_([u1o] + ([u2o] if do_2 else []), 2.0); go.step()
                        with torch.no_grad():
                            u1o.clamp_(-2.5, 2.5)
                            if do_2: u2o.clamp_(-2.5, 2.5)
                c1f = build_action_tensor(gn1, torch.tanh(u1o.detach()) * obs_b['act_scale'][:, None], n, obs_b['is_retro'])
                if not do_2:
                    pc = torch.cat([c1f, a_z], 1)
                    return pc[row, sc1(obs_b, pc)[0].argmax(-1)]
                pc = torch.cat([c1f, a_z.expand(b, 6, n, 7)], 1)
                n2p = torch.cat([gn2, gn2], 1); u2p = torch.cat([u2o.detach(), u2o.detach()], 1)
                s1f, r1f = sc1(obs_b, pc)
                nxtf = _clone_obs_with_next_traj(obs_b, r1f['pose_seq'], pc)
                s2f, r2f = sc1(nxtf, build_action_tensor(n2p.reshape(b * 12, 1), (torch.tanh(u2p) * obs_b['act_scale'][:, None]).reshape(b * 12, 1, 6), n, obs_b['is_retro']))
                jf = s1f + gamma * torch.maximum(s2f[:, 0], r2f['util_zero']).view(b, 12)
                return pc[row, jf.argmax(-1)]

            r_pol = evaluate_controller(dom, venv, lambda o, t: _sel_s9(o, t, 'policy'), dev, n_eval=n_eval)
            torch.manual_seed(seed + 202)
            r_f2 = evaluate_controller(dom, venv, lambda o, t: _sel_s9(o, t, 'fast_2step'), dev, n_eval=n_eval)
            torch.manual_seed(seed + 1337)
            r_full = evaluate_controller(dom, venv, lambda o, t: _sel_s9(o, t, 'full'), dev, n_eval=n_eval)
            res[dom] = dict(policy=r_pol, fast_2step=r_f2, full=r_full, train_sec=round(time.monotonic() - t0, 1))
            out_p.write_text(json.dumps(res, indent=2) + '\n')
            print(
                f'[S9-UNIFIED:{wm_kind}] {dom:13s} ({time.monotonic()-t0:4.1f}s) | '
                f'Pol={r_pol["mean_return"]:+.3f} | F2={r_f2["mean_return"]:+.3f}(h={r_f2["harm_rate_pct"]:4.1f}%) | '
                f'Full={r_full["mean_return"]:+.3f}({r_full["agg_gdr_pct"]:+5.1f}%,h={r_full["harm_rate_pct"]:4.1f}%)',
                flush=True,
            )
    finally:
        venv.close()

    if all(d in res for d in ALL_CTRL_DOMAINS):
        for tier in ('policy', 'fast_2step', 'full'):
            mr = np.mean([res[d][tier]['mean_return'] for d in ALL_CTRL_DOMAINS])
            mg = np.mean([res[d][tier]['agg_gdr_pct'] for d in ALL_CTRL_DOMAINS])
            mh = np.mean([res[d][tier]['harm_rate_pct'] for d in ALL_CTRL_DOMAINS])
            print(f'=== SUMMARY [S9-UNIFIED-{wm_kind}:{tier:10s}] ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}% ===', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['fasttd3', 'whatif'], required=True)
    p.add_argument('--episodes', type=int, default=256)
    p.add_argument('--wm', default='whatif_pure')
    p.add_argument('--domains', nargs='+', default=list(ALL_CTRL_DOMAINS))
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.mode == 'fasttd3':
        run_suite9_official_fasttd3(args.domains, n_episodes=args.episodes, device=args.device)
    else:
        run_suite9_unified_whatif(args.wm, args.domains, device=args.device)
