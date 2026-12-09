"""Stage 51 Matched Single-13-Domain-Weight Suite-9 Evaluation (Cached Abduction + Recurrent Memory).

Evaluates Stage 51 v4 unified 13-domain models (`whatif_v4_mem`, `whatif_v4_no_exo`, `whatif_v4_nomem`,
`dense_wm_v4`, `fork_jepa_v4`, `fork_jepa_trans_v4`, `cf_jepa_dense_v4`, `cf_jepa_trans_v4`) on ALL 9
Suite-9 real-physics OOD benchmarks using the EXACT SAME single 13-domain checkpoints and EXACT SAME
cached 2-step CEM (0 online eps) AND matched 256-online-ep `Simple Pure-Util` (`g0`), logging wall-clock
`plan_ms_per_step` and fair baseline EMA history!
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
from .control_stage51 import Stage51CachedAdapter
from .manifest_s51 import OUT_S51


@torch.no_grad()
def _cem_plan_2step_s9_cached(ad, obs_batch, step_idx, pop=48, m_ref=36, elite=8, gamma=0.92,
                              s2_topk1=16, s2_topk2=12, seed=0):
    """Matched cached 2-step CEM on Suite-9 (supports BOTH active & retrospective domains!)."""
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

    cache, _, _ = ad.abduct_step(obs_batch, update_memory=True)

    n1 = torch.multinomial(np_p, pop, replacement=True, generator=gen)
    u1 = 0.72 * torch.randn((b, pop, 6), device=dev, generator=gen)
    c1 = torch.cat([build_action_tensor(n1, torch.tanh(u1) * act_scale[:, None], n, is_retro), a_zero], dim=1)

    def _score_round(c_in, topk_s2):
        r1 = ad.evaluate_candidates_cached(obs_batch, c_in, cache=cache)
        s1 = r1['util']
        if not do_2:
            return s1
        m_tot = c_in.size(1)
        if topk_s2 > 0 and topk_s2 < m_tot:
            _, ti = s1.topk(topk_s2, dim=-1)
            c_sub = c_in[row[:, None], ti]
            p_sub = r1['pose_seq'][row[:, None], ti]
            m_k = topk_s2
            nxt = _clone_obs_with_next_traj(obs_batch, p_sub, c_sub)
            n2 = torch.multinomial(np_p, m_k * 2, replacement=True, generator=gen).view(b * m_k, 2)
            u2 = 0.72 * torch.randn((b * m_k, 2, 6), device=dev, generator=gen)
            c2 = build_action_tensor(n2, torch.tanh(u2) * act_scale[:, None].expand(b, m_k, 6).reshape(b * m_k, 1, 6), n, False)
            c_s2 = ad.expand_cache(cache, m_k)
            r2 = ad.evaluate_candidates_cached(nxt, c2, cache=c_s2)
            s2_best = torch.maximum(r2['util'].amax(dim=-1), r2['util_zero']).view(b, m_k)
            j_out = torch.full_like(s1, -1e9)
            j_out.scatter_(1, ti, s1[row[:, None], ti] + gamma * s2_best)
            return j_out
        nxt = _clone_obs_with_next_traj(obs_batch, r1['pose_seq'], c_in)
        n2 = torch.multinomial(np_p, m_tot, replacement=True, generator=gen).view(b * m_tot, 1)
        u2 = 0.72 * torch.randn((b * m_tot, 1, 6), device=dev, generator=gen)
        c2 = build_action_tensor(n2, torch.tanh(u2) * act_scale[:, None].expand(b, m_tot, 6).reshape(b * m_tot, 1, 6), n, False)
        c_s2 = ad.expand_cache(cache, m_tot)
        r2 = ad.evaluate_candidates_cached(nxt, c2, cache=c_s2)
        s2_best = torch.maximum(r2['util'][:, 0], r2['util_zero']).view(b, m_tot)
        return s1 + gamma * s2_best

    j1 = _score_round(c1, s2_topk1)
    _, ei = j1[:, :pop].topk(elite, dim=-1)
    eu1, en1 = u1[row[:, None], ei], n1[row[:, None], ei]
    mu1, sd1 = eu1.mean(1), eu1.std(1, unbiased=False).clamp(0.10, 0.58)
    u1_r = mu1[:, None] + sd1[:, None] * torch.randn((b, m_ref, 6), device=dev, generator=gen); u1_r[:, :4] = eu1[:, :4]
    n1_r = torch.multinomial(np_p, m_ref, replacement=True, generator=gen); n1_r[:, :4] = en1[:, :4]
    c1_r = build_action_tensor(n1_r, torch.tanh(u1_r) * act_scale[:, None], n, is_retro)
    j2 = _score_round(c1_r, s2_topk2)

    all_c = torch.cat([c1, c1_r], dim=1)
    all_j = torch.cat([j1, j2], dim=1)
    return all_c[row, all_j.argmax(dim=-1)]


@torch.no_grad()
def _eval_s9_with_latency(domain, venv, ad, select_fn, dev, n_eval=32, eval_seed_base=EVAL_SEED_BASE):
    bs = venv.num_envs
    n_batches = math.ceil(n_eval / bs)
    h = HORIZON[domain]
    rets, colls, harms, init_ds, final_ds, plan_ms = [], [], [], [], [], []
    for bi in range(n_batches):
        lo = bi * bs
        hi = min(n_eval, lo + bs)
        seeds = [eval_seed_base + s for s in range(lo, hi)]
        obs_list = venv.reset_batch(domain, 'transfer', seeds)
        ad.reset_memory()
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


def run_suite9_cem_s51(methods, domains=ALL_CTRL_DOMAINS, device='cuda', n_eval=32, force=False):
    dev = torch.device(device)
    OUT_S51.mkdir(parents=True, exist_ok=True)
    specs = {
        's9_v4_cem_whatif_mem':      ('whatif_v4_mem',      OUT_S51 / 'wm_all13_whatif_v4_mem.pt',      False, True,  0.0),
        's9_v4_cem_whatif_no_exo':   ('whatif_v4_no_exo',   OUT_S51 / 'wm_all13_whatif_v4_no_exo.pt',   False, True,  0.0),
        's9_v4_cem_whatif_nomem':    ('whatif_v4_nomem',    OUT_S51 / 'wm_all13_whatif_v4_nomem.pt',    False, False, 0.0),
        's9_v4_cem_dense':           ('dense_wm_v4',        OUT_S51 / 'wm_all13_dense_wm_v4.pt',        False, False, 0.0),
        's9_v4_cem_dense_abduct':    ('dense_wm_v4_abduct', OUT_S51 / 'wm_all13_dense_wm_v4_abduct.pt', False, False, 0.0),
        's9_v4_cem_dense_abduct_ema':('dense_wm_v4_abduct', OUT_S51 / 'wm_all13_dense_wm_v4_abduct.pt', False, False, 0.5),
        's9_v4_cem_fork_dense':      ('fork_jepa_v4',       OUT_S51 / 'wm_all13_fork_jepa_v4.pt',       False, False, 0.0),
        's9_v4_cem_fork_trans':      ('fork_jepa_trans_v4', OUT_S51 / 'wm_all13_fork_jepa_trans_v4.pt', False, False, 0.0),
        's9_v4_cem_cf_jepa_dense':   ('dense_wm_v4',        OUT_S51 / 'wm_all13_dense_wm_v4.pt',        True,  False, 0.0),
        's9_v4_cem_cf_jepa_trans':   ('dense_trans_v4',     OUT_S51 / 'wm_all13_dense_trans_v4.pt',     True,  False, 0.0),
    }
    venv = VectorControlEnv(num_envs=8)
    try:
        for m in methods:
            mk, ck, is_cfj, umem, bema = specs[m]
            ad = Stage51CachedAdapter(mk, ck, dev, cf_jepa_rr=is_cfj, use_cache=True, use_mem=umem, baseline_ema=bema)
            out_p = OUT_S51 / f'suite9_ctrl_{m}.json'
            res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}
            for dom in domains:
                if dom in res:
                    print(f'[SKIP] {m}:{dom} already done.', flush=True)
                    continue
                t0 = time.monotonic()
                fn = lambda obs, t, a=ad: _cem_plan_2step_s9_cached(a, obs, t, pop=48, m_ref=36, elite=8, seed=200 + t)
                r = _eval_s9_with_latency(dom, venv, ad, fn, dev, n_eval=n_eval)
                res[dom] = r
                out_p.write_text(json.dumps(res, indent=2) + '\n')
                print(f'[S51-S9-CEM:{m:24s}] {dom:13s} ({time.monotonic()-t0:4.1f}s) | ret={r["mean_return"]:+.4f} aGDR={r["agg_gdr_pct"]:+6.2f}% harm={r["harm_rate_pct"]:5.1f}% ({r["plan_ms_per_step"]:.1f}ms)', flush=True)
            if all(d in res for d in ALL_CTRL_DOMAINS):
                mr = np.mean([res[d]['mean_return'] for d in ALL_CTRL_DOMAINS])
                mg = np.mean([res[d]['agg_gdr_pct'] for d in ALL_CTRL_DOMAINS])
                mh = np.mean([res[d]['harm_rate_pct'] for d in ALL_CTRL_DOMAINS])
                ml = np.mean([res[d]['plan_ms_per_step'] for d in ALL_CTRL_DOMAINS])
                print(f'=== SUMMARY [S9:{m:24s}] ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}% | {ml:.2f}ms/step ===', flush=True)
    finally:
        venv.close()


def run_suite9_spu_s51(wm_kind='whatif_v4_mem', domains=ALL_CTRL_DOMAINS, device='cuda', n_eval=32,
                       seed=20261209, use_mem=True, baseline_ema=0.0, s2_topk1=16, s2_topk2=12,
                       out_tag=None, force=False):
    """Exact matched 256-online-ep Cached `Simple Pure-Util` (`g0`) on Suite-9 (ours AND Dense/Fork v4!)."""
    dev = torch.device(device)
    OUT_S51.mkdir(parents=True, exist_ok=True)
    ad = Stage51CachedAdapter(
        wm_kind, OUT_S51 / f'wm_all13_{wm_kind}.pt', dev,
        cf_jepa_rr=False, use_cache=True, use_mem=use_mem, baseline_ema=baseline_ema,
    )
    tag = out_tag or f'spu_{wm_kind}'
    out_p = OUT_S51 / f'suite9_ctrl_{tag}.json'
    res = json.loads(out_p.read_text()) if (out_p.exists() and not force) else {}

    venv = VectorControlEnv(num_envs=16)
    try:
        for dom in domains:
            if dom in res:
                print(f'[SKIP] s9_{tag}:{dom} already done.', flush=True)
                continue
            t0 = time.monotonic()
            torch.manual_seed(seed); np.random.seed(seed)
            h = HORIZON[dom]
            bs = venv.num_envs
            gamma, ew = 0.92, 0.02
            ad.reset_memory()
            probe = pack_obs_batch(venv.reset_batch(dom, 'train', [TRAIN_SEED_BASE]), dev)
            _, c0, _ = ad.abduct_step(probe, update_memory=False)
            ctx_dim = int(c0.size(-1))
            policy = CausalGraphActorCritic(hidden=160, ctx_dim=ctx_dim, layers=3, use_graph_attn=True, use_abstain=True).to(dev)
            opt = torch.optim.AdamW(policy.parameters(), lr=8e-4, weight_decay=1e-4, eps=1e-5)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=16, eta_min=1.2e-4)
            replay_obs, replay_ctx, replay_dp, replay_g = [], [], [], []

            @torch.no_grad()
            def _eval_q(obs_b, cache, ctx_b, dp_b, acts_k, do_2):
                b_sz, m_k = acts_k.shape[:2]
                r1 = ad.evaluate_candidates_cached(obs_b, acts_k, cache=cache)
                is_nz = (acts_k[..., 0].sum(-1) > 0.5).to(r1['util'].dtype)
                q1 = r1['util'] - ew * _action_norm_sq(obs_b, acts_k) * is_nz
                qz = r1['util_zero'][:, None]
                if do_2:
                    nxt = _clone_obs_with_next_traj(obs_b, r1['pose_seq'], acts_k)
                    ce = ctx_b[:, None].expand(b_sz, m_k, *ctx_b.shape[1:]).reshape(b_sz * m_k, *ctx_b.shape[1:])
                    de = dp_b[:, None].expand(b_sz, m_k, *dp_b.shape[1:]).reshape(b_sz * m_k, *dp_b.shape[1:])
                    a2, _, _, _, _ = policy.sample(nxt, ce, de, deterministic=True, num_samples=1)
                    r2 = ad.evaluate_candidates_cached(nxt, a2, cache=ad.expand_cache(cache, m_k))
                    nz2 = (a2[..., 0].sum(-1) > 0.5).to(r2['util'].dtype)
                    q2a = r2['util'][:, 0] - ew * _action_norm_sq(nxt, a2)[:, 0] * nz2[:, 0]
                    return q1 + gamma * torch.maximum(q2a, r2['util_zero']).view(b_sz, m_k).clamp(-1.5, 2.5), qz + gamma * qz.clamp_min(0.0)
                return q1, qz

            for it in range(16):
                seeds = [TRAIN_SEED_BASE + it * bs + i for i in range(bs)]
                obs_list = venv.reset_batch(dom, 'train', seeds)
                ad.reset_memory()
                do_2_now = (it >= 1) and (h >= 2)
                step_recs, real_rews, real_dones = [], [], []
                for t in range(h):
                    obs_b = pack_obs_batch(obs_list, dev)
                    with torch.no_grad():
                        cache, ctx, dp = ad.abduct_step(obs_b, update_memory=True)
                        act_all, n_all, u_all, lp_all, _ = policy.sample(obs_b, ctx, dp, num_samples=13)
                    sr = venv.step_batch(act_all[:, 0].cpu().numpy())
                    r_real = torch.tensor([x[1] for x in sr], device=dev, dtype=torch.float32)
                    done = torch.tensor([float(x[2]) for x in sr], device=dev, dtype=torch.float32)
                    qh, qz = _eval_q(obs_b, cache, ctx, dp, act_all, do_2=(do_2_now and t + 1 < h))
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
                        mb_cache, _, _ = ad.abduct_step(mb, update_memory=False)
                        ao, no, uo, _, _ = policy.sample(mb, mc, md, num_samples=12)
                        npp = mb['ctrl_mask'] / mb['ctrl_mask'].sum(-1, keepdim=True).clamp_min(1.0)
                        nw = torch.multinomial(npp, 12, replacement=True)
                        uw = 0.85 * torch.randn((msz, 12, 6), device=dev)
                        aw = build_action_tensor(nw, torch.tanh(uw) * mb['act_scale'][:, None], n, mb['is_retro'])
                        am = torch.cat([ao, aw, mb['x'].new_zeros((msz, 1, n, 7))], 1)
                        nm = torch.cat([no, nw, torch.full((msz, 1), n, device=dev, dtype=torch.long)], 1)
                        um = torch.cat([uo, uw, torch.zeros((msz, 1, 6), device=dev)], 1)
                        qm, _ = _eval_q(mb, mb_cache, mc, md, am, do_2=do_2_now)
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

            @torch.no_grad()
            def _sel_s9(obs_b, t, mode='full'):
                b, n = obs_b['x'].shape[:2]
                row = torch.arange(b, device=dev)
                cache, ctx, dp = ad.abduct_step(obs_b, update_memory=True)
                if mode == 'policy':
                    return policy.sample(obs_b, ctx, dp, deterministic=True, num_samples=1)[0][:, 0]
                a_z = obs_b['x'].new_zeros((b, 1, n, 7))
                do_2 = (t + 1 < h) and (not bool(obs_b['is_retro']))
                npp = obs_b['ctrl_mask'] / obs_b['ctrl_mask'].sum(-1, keepdim=True).clamp_min(1.0)

                def sc1(ob, acts, c_obj):
                    r = ad.evaluate_candidates_cached(ob, acts, cache=c_obj)
                    nz = (acts[..., 0].sum(-1) > 0.5).to(r['util'].dtype)
                    return r['util'] - ew * _action_norm_sq(ob, acts) * nz, r

                def _ev2_s9(c_in, topk_s2):
                    s_1, r_1 = sc1(obs_b, c_in, cache)
                    if not do_2:
                        return s_1
                    m_tot = c_in.size(1)
                    if topk_s2 > 0 and topk_s2 < m_tot:
                        _, ti = s_1.topk(topk_s2, dim=-1)
                        c_sub = c_in[row[:, None], ti]
                        p_sub = r_1['pose_seq'][row[:, None], ti]
                        m_k = topk_s2
                    else:
                        ti, c_sub, p_sub, m_k = None, c_in, r_1['pose_seq'], m_tot
                    nxt = _clone_obs_with_next_traj(obs_b, p_sub, c_sub)
                    ce = ctx[:, None].expand(b, m_k, *ctx.shape[1:]).reshape(b * m_k, *ctx.shape[1:])
                    de = dp[:, None].expand(b, m_k, *dp.shape[1:]).reshape(b * m_k, *dp.shape[1:])
                    _, n2d, u2d, _, _ = policy.sample(nxt, ce, de, deterministic=True, num_samples=1, allow_abstain=False)
                    _, n2s, u2s, _, _ = policy.sample(nxt, ce, de, deterministic=False, num_samples=1, allow_abstain=False)
                    n2w = torch.multinomial(nxt['ctrl_mask'] / nxt['ctrl_mask'].sum(-1, keepdim=True).clamp_min(1.0), 1, replacement=True)
                    u2w = 0.72 * torch.randn((b * m_k, 1, 6), device=dev)
                    n2t, u2t = torch.cat([n2d, n2s, n2w], 1), torch.cat([u2d, u2s, u2w], 1)
                    s2t, r2t = sc1(nxt, build_action_tensor(n2t, torch.tanh(u2t) * nxt['act_scale'][:, None], n, obs_b['is_retro']), ad.expand_cache(cache, m_k))
                    s2_best = torch.maximum(s2t.max(-1).values, r2t['util_zero']).view(b, m_k)
                    if ti is None:
                        return s_1 + gamma * s2_best
                    j_out = torch.full_like(s_1, -1e9)
                    j_out.scatter_(1, ti, s_1[row[:, None], ti] + gamma * s2_best)
                    return j_out

                if mode == 'fast_2step':
                    ad1, _, _, _, _ = policy.sample(obs_b, ctx, dp, deterministic=True, num_samples=1, allow_abstain=False)
                    as1, _, _, _, _ = policy.sample(obs_b, ctx, dp, deterministic=False, num_samples=15, allow_abstain=False)
                    n1w = torch.multinomial(npp, 16, replacement=True)
                    u1w = 0.72 * torch.randn((b, 16, 6), device=dev)
                    c1 = torch.cat([ad1, as1, build_action_tensor(n1w, torch.tanh(u1w) * obs_b['act_scale'][:, None], n, obs_b['is_retro']), a_z], 1)
                    j = _ev2_s9(c1, topk_s2=8)
                    return c1[row, j.argmax(-1)]

                ad1, nd1, ud1, _, _ = policy.sample(obs_b, ctx, dp, deterministic=True, num_samples=1, allow_abstain=False)
                as1, ns1, us1, _, _ = policy.sample(obs_b, ctx, dp, deterministic=False, num_samples=27, allow_abstain=False)
                n1w = torch.multinomial(npp, 32, replacement=True)
                u1w = 0.72 * torch.randn((b, 32, 6), device=dev)
                c1 = torch.cat([ad1, as1, build_action_tensor(n1w, torch.tanh(u1w) * obs_b['act_scale'][:, None], n, obs_b['is_retro']), a_z], 1)
                n1a = torch.cat([nd1, ns1, n1w], 1); u1a = torch.cat([ud1, us1, u1w], 1); mnz = 60
                j1 = _ev2_s9(c1, topk_s2=s2_topk1)
                _, ei = j1[:, :mnz].topk(10, dim=-1)
                eu1, en1 = u1a[row[:, None], ei], n1a[row[:, None], ei]
                mu1, sd1 = eu1.mean(1), eu1.std(1, unbiased=False).clamp(0.10, 0.58)
                u1r = mu1[:, None] + sd1[:, None] * torch.randn((b, 36, 6), device=dev); u1r[:, :6] = eu1[:, :6]
                n1r = torch.multinomial(npp, 36, replacement=True); n1r[:, :6] = en1[:, :6]
                c1r = build_action_tensor(n1r, torch.tanh(u1r) * obs_b['act_scale'][:, None], n, obs_b['is_retro'])
                j2r = _ev2_s9(c1r, topk_s2=s2_topk2)
                all_c, all_j = torch.cat([c1, c1r], 1), torch.cat([j1, j2r], 1)
                return all_c[row, all_j.argmax(-1)]

            rp = _eval_s9_with_latency(dom, venv, ad, lambda o, t: _sel_s9(o, t, 'policy'), dev, n_eval=n_eval)
            torch.manual_seed(seed + 202)
            r2 = _eval_s9_with_latency(dom, venv, ad, lambda o, t: _sel_s9(o, t, 'fast_2step'), dev, n_eval=n_eval)
            torch.manual_seed(seed + 1337)
            rf = _eval_s9_with_latency(dom, venv, ad, lambda o, t: _sel_s9(o, t, 'full'), dev, n_eval=n_eval)
            res[dom] = dict(policy=rp, fast_2step=r2, full=rf, train_sec=round(time.monotonic() - t0, 1))
            out_p.write_text(json.dumps(res, indent=2) + '\n')
            print(
                f'[S51-S9-SPU:{tag:24s}] {dom:13s} ({time.monotonic()-t0:4.1f}s) | '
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
            print(f'=== SUMMARY [S9-SPU:{tag}:{tr:10s}] ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}% | {ml:.2f}ms/step ===', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['cem', 'spu'], required=True)
    p.add_argument('--methods', nargs='+', default=['s9_v4_cem_whatif_mem', 's9_v4_cem_dense', 's9_v4_cem_fork_dense'])
    p.add_argument('--wm', default='whatif_v4_mem')
    p.add_argument('--domains', nargs='+', default=list(ALL_CTRL_DOMAINS))
    p.add_argument('--no_mem', action='store_true')
    p.add_argument('--baseline_ema', type=float, default=0.0)
    p.add_argument('--out_tag', default=None)
    p.add_argument('--device', default='cuda')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    if args.mode == 'cem':
        run_suite9_cem_s51(args.methods, domains=args.domains, device=args.device, force=args.force)
    else:
        run_suite9_spu_s51(
            args.wm, domains=args.domains, device=args.device,
            use_mem=(not args.no_mem), baseline_ema=args.baseline_ema,
            out_tag=args.out_tag, force=args.force,
        )
