"""Stage 50 Matched Single-13-Domain-Weight Suite-9 Evaluation.

Directly addresses Stage 49 root audit Point #4:
  - Evaluates ALL Stage 50 unified 13-domain v3 models (`whatif_v3_neural_exo`, `dense_wm_v3`,
    `fork_jepa_v3`, `fork_jepa_trans_v3`, `cf_jepa_dense_v3`, `cf_jepa_trans_v3`) on ALL 9 Suite-9
    real-physics OOD benchmarks using the EXACT SAME single 13-domain checkpoints and EXACT SAME
    2-step CEM planning protocol (0 online eps) + logs wall-clock `plan_ms_per_step`!
  - Also evaluates matched 256-online-ep `Simple Pure-Util` (`Policy`, `Fast-2S`, `Full`) on
    `whatif_v3_neural_exo` AND matched `dense_wm_v3` across all 9 Suite-9 domains!
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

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
)
from .control_stage50 import Stage50WMAdapter
from .manifest_s50 import OUT_S50


@torch.no_grad()
def _cem_plan_2step_s9(adapter, obs_batch, step_idx, pop=48, m_ref=36, elite=8, gamma=0.92, seed=0):
    """Exact matched-budget 2-step CEM planner on Suite-9 (supports both active & retro domains!)."""
    h = HORIZON[obs_batch['domain']]
    b, n = obs_batch['x'].shape[:2]
    dev = obs_batch['x'].device
    row = torch.arange(b, device=dev)
    ctrl = obs_batch['ctrl_mask']
    act_scale = obs_batch['act_scale']
    is_retro = bool(obs_batch['is_retro'])
    np_p = ctrl / ctrl.sum(dim=-1, keepdim=True).clamp_min(1.0)
    a_zero = obs_batch['x'].new_zeros((b, 1, n, 7))
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    do_2 = (step_idx + 1 < h) and (not is_retro)

    n1 = torch.multinomial(np_p, pop, replacement=True, generator=gen)
    u1 = 0.72 * torch.randn((b, pop, 6), device=dev, generator=gen)
    c1 = torch.cat([build_action_tensor(n1, torch.tanh(u1) * act_scale[:, None], n, is_retro), a_zero], dim=1)

    if not do_2:
        s1 = adapter.evaluate_candidates(obs_batch, c1)['util']
        _, ei = s1[:, :pop].topk(elite, dim=-1)
        eu, en = u1[row[:, None], ei], n1[row[:, None], ei]
        mu, sd = eu.mean(1), eu.std(1, unbiased=False).clamp(0.10, 0.58)
        u_r = mu[:, None] + sd[:, None] * torch.randn((b, m_ref, 6), device=dev, generator=gen); u_r[:, :4] = eu[:, :4]
        n_r = torch.multinomial(np_p, m_ref, replacement=True, generator=gen); n_r[:, :4] = en[:, :4]
        c_r = torch.cat([build_action_tensor(n_r, torch.tanh(u_r) * act_scale[:, None], n, is_retro), a_zero], dim=1)
        s_r = adapter.evaluate_candidates(obs_batch, c_r)['util']
        all_c, all_s = torch.cat([c1, c_r], dim=1), torch.cat([s1, s_r], dim=1)
        return all_c[row, all_s.argmax(dim=-1)]

    def eval_2(c_first, n_sec, u_sec):
        m = c_first.size(1)
        r1 = adapter.evaluate_candidates(obs_batch, c_first)
        nxt = _clone_obs_with_next_traj(obs_batch, r1['pose_seq'], c_first)
        c2 = build_action_tensor(n_sec.reshape(b * m, 1), (torch.tanh(u_sec) * act_scale[:, None]).reshape(b * m, 1, 6), n, False)
        r2 = adapter.evaluate_candidates(nxt, c2)
        s2_best = torch.maximum(r2['util'][:, 0], r2['util_zero']).view(b, m)
        return r1['util'] + gamma * s2_best

    n2_init = torch.multinomial(np_p, pop + 1, replacement=True, generator=gen)
    u2_init = 0.72 * torch.randn((b, pop + 1, 6), device=dev, generator=gen)
    j1 = eval_2(c1, n2_init, u2_init)
    _, ei = j1[:, :pop].topk(elite, dim=-1)
    eu1, en1 = u1[row[:, None], ei], n1[row[:, None], ei]
    eu2, en2 = u2_init[row[:, None], ei], n2_init[row[:, None], ei]
    mu1, sd1 = eu1.mean(1), eu1.std(1, unbiased=False).clamp(0.10, 0.58)
    mu2, sd2 = eu2.mean(1), eu2.std(1, unbiased=False).clamp(0.10, 0.58)
    u1_r = mu1[:, None] + sd1[:, None] * torch.randn((b, m_ref, 6), device=dev, generator=gen); u1_r[:, :4] = eu1[:, :4]
    u2_r = mu2[:, None] + sd2[:, None] * torch.randn((b, m_ref, 6), device=dev, generator=gen); u2_r[:, :4] = eu2[:, :4]
    n1_r = torch.multinomial(np_p, m_ref, replacement=True, generator=gen); n1_r[:, :4] = en1[:, :4]
    n2_r = torch.multinomial(np_p, m_ref, replacement=True, generator=gen); n2_r[:, :4] = en2[:, :4]
    c1_r = build_action_tensor(n1_r, torch.tanh(u1_r) * act_scale[:, None], n, False)
    j2 = eval_2(c1_r, n2_r, u2_r)
    all_c = torch.cat([c1, c1_r], dim=1)
    all_j = torch.cat([j1, j2], dim=1)
    return all_c[row, all_j.argmax(dim=-1)]


@torch.no_grad()
def _eval_s9_with_latency(domain, venv, select_fn, dev, n_eval=32, eval_seed_base=EVAL_SEED_BASE):
    bs = venv.num_envs
    n_batches = math.ceil(n_eval / bs)
    h = HORIZON[domain]
    rets, colls, harms, init_ds, final_ds, plan_ms = [], [], [], [], [], []
    for bi in range(n_batches):
        lo = bi * bs
        hi = min(n_eval, lo + bs)
        seeds = [eval_seed_base + s for s in range(lo, hi)]
        obs_list = venv.reset_batch(domain, 'transfer', seeds)
        m = len(seeds)
        ep_ret = np.zeros(m, dtype=np.float64)
        ep_coll = np.zeros(m, dtype=np.float64)
        last_infos = None
        for t in range(h):
            obs_b = pack_obs_batch(obs_list, dev)
            if dev.type == 'cuda':
                torch.cuda.synchronize(dev)
            ts = time.perf_counter()
            act = select_fn(obs_b, t)
            if dev.type == 'cuda':
                torch.cuda.synchronize(dev)
            plan_ms.append(((time.perf_counter() - ts) * 1000.0) / max(1, m))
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
        std_return=round(float(np.std(rets)), 4),
        agg_gdr_pct=round(100.0 * (mi - mf) / max(mi, 1e-4), 2),
        mean_collateral=round(float(np.mean(colls)), 4),
        harm_rate_pct=round(100.0 * float(np.mean(harms)), 2),
        mean_init_dist=round(mi, 4),
        mean_final_dist=round(mf, 4),
        plan_ms_per_step=round(float(np.mean(plan_ms)), 3),
    )


def run_suite9_cem_matched(methods, domains=ALL_CTRL_DOMAINS, device='cuda', n_eval=32, force=False):
    dev = torch.device(device)
    OUT_S50.mkdir(parents=True, exist_ok=True)
    specs = {
        's9_v3_cem_whatif_dualrung_cayley': ('whatif_v3_dualrung_cayley', OUT_S50 / 'wm_all13_whatif_v3_dualrung_cayley.pt', False),
        's9_v3_cem_whatif_dualrung': ('whatif_v3_dualrung',  OUT_S50 / 'wm_all13_whatif_v3_dualrung.pt',   False),
        's9_v3_cem_whatif_unconstr': ('whatif_v3_unconstr',  OUT_S50 / 'wm_all13_whatif_v3_unconstr.pt',   False),
        's9_v3_cem_whatif_neural':   ('whatif_v3_neural_exo', OUT_S50 / 'wm_all13_whatif_v3_neural_exo.pt', False),
        's9_v3_cem_whatif_rule':     ('whatif_v3_rule_exo',  OUT_S50 / 'wm_all13_whatif_v3_rule_exo.pt',   False),
        's9_v3_cem_whatif_no_exo':   ('whatif_v3_no_exo',    OUT_S50 / 'wm_all13_whatif_v3_no_exo.pt',     False),
        's9_v3_cem_dense':           ('dense_wm_v3',         OUT_S50 / 'wm_all13_dense_wm_v3.pt',          False),
        's9_v3_cem_cf_jepa_dense':   ('dense_wm_v3',         OUT_S50 / 'wm_all13_dense_wm_v3.pt',          True),
        's9_v3_cem_cf_jepa_trans':   ('dense_trans_v3',      OUT_S50 / 'wm_all13_dense_trans_v3.pt',       True),
        's9_v3_cem_fork_dense':      ('fork_jepa_v3',        OUT_S50 / 'wm_all13_fork_jepa_v3.pt',         False),
        's9_v3_cem_fork_trans':      ('fork_jepa_trans_v3',  OUT_S50 / 'wm_all13_fork_jepa_trans_v3.pt',   False),
    }
    venv = VectorControlEnv(num_envs=8)
    try:
        for m in methods:
            mk, ck, is_cfj = specs[m]
            ad = Stage50WMAdapter(mk, ck, dev, cf_jepa_rr=is_cfj)
            out_p = OUT_S50 / f'suite9_ctrl_{m}.json'
            res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
            for dom in domains:
                if dom in res:
                    print(f'[SKIP] {m}:{dom} already done.', flush=True)
                    continue
                t0 = time.monotonic()
                fn = lambda obs, t, a=ad: _cem_plan_2step_s9(a, obs, t, pop=48, m_ref=36, elite=8, seed=200 + t)
                r = _eval_s9_with_latency(dom, venv, fn, dev, n_eval=n_eval)
                res[dom] = r
                out_p.write_text(json.dumps(res, indent=2) + '\n')
                print(f'[S50-S9-CEM:{m:23s}] {dom:13s} ({time.monotonic()-t0:4.1f}s) | ret={r["mean_return"]:+.4f} aGDR={r["agg_gdr_pct"]:+6.2f}% harm={r["harm_rate_pct"]:5.1f}% ({r["plan_ms_per_step"]:.1f}ms)', flush=True)
            if all(d in res for d in ALL_CTRL_DOMAINS):
                mr = np.mean([res[d]['mean_return'] for d in ALL_CTRL_DOMAINS])
                mg = np.mean([res[d]['agg_gdr_pct'] for d in ALL_CTRL_DOMAINS])
                mh = np.mean([res[d]['harm_rate_pct'] for d in ALL_CTRL_DOMAINS])
                ml = np.mean([res[d]['plan_ms_per_step'] for d in ALL_CTRL_DOMAINS])
                print(f'=== SUMMARY [S9:{m:23s}] ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}% | {ml:.2f}ms/step ===', flush=True)
    finally:
        venv.close()


def run_suite9_spu_matched(wm_kind='whatif_v3_neural_exo', domains=ALL_CTRL_DOMAINS, device='cuda', n_eval=32, seed=20261127, grad_steps=0, out_tag=None, force=False):
    """Exact matched 256-online-ep `Simple Pure-Util` on Suite-9 (supports BOTH ours AND Dense/Fork v3!)."""
    dev = torch.device(device)
    OUT_S50.mkdir(parents=True, exist_ok=True)
    ad = Stage50WMAdapter(wm_kind, OUT_S50 / f'wm_all13_{wm_kind}.pt', dev, cf_jepa_rr=False)
    tag = out_tag or f'spu_{wm_kind}'
    out_p = OUT_S50 / f'suite9_ctrl_{tag}.json'
    res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}

    venv = VectorControlEnv(num_envs=16)
    try:
        for dom in domains:
            if dom in res:
                print(f'[SKIP] s9_spu_{wm_kind}:{dom} already done.', flush=True)
                continue
            t0 = time.monotonic()
            torch.manual_seed(seed); np.random.seed(seed)
            h = HORIZON[dom]
            bs = venv.num_envs
            gamma, ew = 0.92, 0.02
            # Detect ctx_dim dynamically (18 for WhatIf/Dense-Op with abduction, 26 for fallback)
            probe_obs = pack_obs_batch(venv.reset_batch(dom, 'train', [TRAIN_SEED_BASE]), dev)
            c0, _ = ad.abduct_ctx(probe_obs)
            ctx_dim = int(c0.size(-1))
            policy = CausalGraphActorCritic(hidden=160, ctx_dim=ctx_dim, layers=3, use_graph_attn=True, use_abstain=True).to(dev)
            opt = torch.optim.AdamW(policy.parameters(), lr=8e-4, weight_decay=1e-4, eps=1e-5)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=16, eta_min=1.2e-4)
            replay_obs, replay_ctx, replay_dp, replay_g = [], [], [], []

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
                    cr = build_action_tensor(nr, torch.tanh(ur) * obs_b['act_scale'][:, None], n, obs_b['is_retro'])
                    sr, _ = sc1(obs_b, cr)
                    all_c, all_s = torch.cat([c1, cr], 1), torch.cat([s1, sr], 1)
                    if grad_steps <= 0:
                        return all_c[row, all_s.argmax(-1)]
                    au, an_i = torch.cat([eu, ur], 1), torch.cat([en, nr], 1)
                    _, t6 = torch.cat([s1[row[:, None], ei], sr], 1).topk(6, dim=-1)
                    gu1, gn1 = au[row[:, None], t6].clone(), an_i[row[:, None], t6].clone()
                else:
                    def _ev2_s9(c_in):
                        m_k = c_in.size(1)
                        s_1, r_1 = sc1(obs_b, c_in)
                        nxt = _clone_obs_with_next_traj(obs_b, r_1['pose_seq'], c_in)
                        ce = ctx[:, None].expand(b, m_k, *ctx.shape[1:]).reshape(b * m_k, *ctx.shape[1:])
                        de = dp[:, None].expand(b, m_k, *dp.shape[1:]).reshape(b * m_k, *dp.shape[1:])
                        _, n2d, u2d, _, _ = policy.sample(nxt, ce, de, deterministic=True, num_samples=1, allow_abstain=False)
                        _, n2s, u2s, _, _ = policy.sample(nxt, ce, de, deterministic=False, num_samples=1, allow_abstain=False)
                        n2w = torch.multinomial(nxt['ctrl_mask'] / nxt['ctrl_mask'].sum(-1, keepdim=True).clamp_min(1.0), 1, replacement=True)
                        u2w = 0.72 * torch.randn((b * m_k, 1, 6), device=dev)
                        n2t, u2t = torch.cat([n2d, n2s, n2w], 1), torch.cat([u2d, u2s, u2w], 1)
                        s2t, r2t = sc1(nxt, build_action_tensor(n2t, torch.tanh(u2t) * nxt['act_scale'][:, None], n, obs_b['is_retro']))
                        b2v, b2i = s2t.max(-1)
                        j_tot = s_1 + gamma * torch.maximum(b2v, r2t['util_zero']).view(b, m_k)
                        bmr = torch.arange(b * m_k, device=dev)
                        return j_tot, n2t[bmr, b2i].view(b, m_k), u2t[bmr, b2i].view(b, m_k, 6)

                    j1, n2win, u2win = _ev2_s9(c1)
                    _, ei = j1[:, :mnz].topk(10, dim=-1)
                    eu1, en1, eu2, en2 = u1a[row[:, None], ei], n1a[row[:, None], ei], u2win[row[:, None], ei], n2win[row[:, None], ei]
                    mu1, sd1 = eu1.mean(1), eu1.std(1, unbiased=False).clamp(0.10, 0.58)
                    u1r = mu1[:, None] + sd1[:, None] * torch.randn((b, 36, 6), device=dev); u1r[:, :6] = eu1[:, :6]
                    n1r = torch.multinomial(npp, 36, replacement=True); n1r[:, :6] = en1[:, :6]
                    c1r = build_action_tensor(n1r, torch.tanh(u1r) * obs_b['act_scale'][:, None], n, obs_b['is_retro'])
                    j2r, n2r_w, u2r_w = _ev2_s9(c1r)
                    all_c, all_j = torch.cat([c1, c1r], 1), torch.cat([j1, j2r], 1)
                    if grad_steps <= 0:
                        return all_c[row, all_j.argmax(-1)]
                    _, t6 = torch.cat([j1[row[:, None], ei], j2r], 1).topk(6, dim=-1)
                    gu1, gn1 = torch.cat([eu1, u1r], 1)[row[:, None], t6].clone(), torch.cat([en1, n1r], 1)[row[:, None], t6].clone()
                    gu2, gn2 = torch.cat([eu2, u2r_w], 1)[row[:, None], t6].clone(), torch.cat([en2, n2r_w], 1)[row[:, None], t6].clone()
                with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
                    u1i = gu1.detach().clone(); u1o = gu1.detach().clone().requires_grad_(True)
                    if do_2:
                        u2i = gu2.detach().clone(); u2o = gu2.detach().clone().requires_grad_(True)
                        go = torch.optim.Adam([u1o, u2o], lr=0.14)
                    else:
                        go = torch.optim.Adam([u1o], lr=0.14)
                    for _ in range(grad_steps):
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
                    pc = torch.cat([all_c, c1f], 1)
                    return pc[row, torch.cat([all_s, sc1(obs_b, c1f)[0]], 1).argmax(-1)]
                jf, _, _ = _ev2_s9(c1f)
                pc = torch.cat([all_c, c1f], 1)
                return pc[row, torch.cat([all_j, jf], 1).argmax(-1)]

            rp = _eval_s9_with_latency(dom, venv, lambda o, t: _sel_s9(o, t, 'policy'), dev, n_eval=n_eval)
            torch.manual_seed(seed + 202)
            r2 = _eval_s9_with_latency(dom, venv, lambda o, t: _sel_s9(o, t, 'fast_2step'), dev, n_eval=n_eval)
            torch.manual_seed(seed + 1337)
            rf = _eval_s9_with_latency(dom, venv, lambda o, t: _sel_s9(o, t, 'full'), dev, n_eval=n_eval)
            res[dom] = dict(policy=rp, fast_2step=r2, full=rf, train_sec=round(time.monotonic() - t0, 1))
            out_p.write_text(json.dumps(res, indent=2) + '\n')
            print(
                f'[S50-S9-SPU:{wm_kind:20s}] {dom:13s} ({time.monotonic()-t0:4.1f}s) | '
                f'Pol={rp["mean_return"]:+.3f} F2={r2["mean_return"]:+.3f} Full={rf["mean_return"]:+.3f}(aGDR={rf["agg_gdr_pct"]:+5.1f}%,harm={rf["harm_rate_pct"]:4.1f}%,{rf["plan_ms_per_step"]:.1f}ms)',
                flush=True,
            )
    finally:
        venv.close()
    if all(d in res for d in ALL_CTRL_DOMAINS):
        for tr in ('policy', 'fast_2step', 'full'):
            mr = np.mean([res[d][tr]['mean_return'] for d in ALL_CTRL_DOMAINS])
            mg = np.mean([res[d][tr]['agg_gdr_pct'] for d in ALL_CTRL_DOMAINS])
            mh = np.mean([res[d][tr]['harm_rate_pct'] for d in ALL_CTRL_DOMAINS])
            ml = np.mean([res[d][tr]['plan_ms_per_step'] for d in ALL_CTRL_DOMAINS])
            print(f'=== SUMMARY [S9-SPU:{wm_kind}:{tr:10s}] ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}% | {ml:.2f}ms/step ===', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['cem', 'spu'], required=True)
    p.add_argument('--methods', nargs='+', default=['s9_v3_cem_whatif_neural', 's9_v3_cem_dense', 's9_v3_cem_fork_dense', 's9_v3_cem_fork_trans'])
    p.add_argument('--wm', default='whatif_v3_neural_exo')
    p.add_argument('--domains', nargs='+', default=list(ALL_CTRL_DOMAINS))
    p.add_argument('--grad_steps', type=int, default=0)
    p.add_argument('--out_tag', default=None)
    p.add_argument('--device', default='cuda')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    if args.mode == 'cem':
        run_suite9_cem_matched(args.methods, domains=args.domains, device=args.device, force=args.force)
    else:
        run_suite9_spu_matched(args.wm, domains=args.domains, device=args.device, grad_steps=args.grad_steps, out_tag=args.out_tag, force=args.force)
