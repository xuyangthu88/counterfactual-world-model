"""Stage 43: ICML 2027 Oral Final Knockout Suite:
  Part A (`multiseed`): 3-Seed Disjoint-OOD Statistical Significance across ALL 9 Real Benchmarks
      (3 seeds x 32 OOD eps x 9 domains = 864 real OOD episodes per method, saving per-episode arrays
       for exact paired t-test / Wilcoxon p-values and 95% bootstrap CIs!).
  Part B (`zeroshot`) : True Cross-Engine Zero-Shot Control (`Entire-PyMunk Zero-Shot`!):
      Evaluates frozen `dnop_unseen_pusht6-calibrated` (Native Directed) vs `nop_unseen_pusht6-calibrated`
      (Undirected) — trained ONLY on 6 PyBullet/CausalWorld domains, NEVER seeing PyMunk or Picking —
      on completely unseen PyMunk (`pusht`, `multipush2d`) & `picking` in BOTH:
        (i) Pure 0-Episode Zero-Shot Control (0 real interactions on unseen engine!)
       (ii) Frozen Unseen-Engine WM + Online CF-CAPPO Policy Adaptation!

100% pure-neural, zero domain-specific tricks, zero privileged physics formulas.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

from .policy import ObjectCentricActorCritic, build_action_tensor
from .sim_bridge import VectorControlEnv, pack_obs_batch
from .sim_worker import ALL_CTRL_DOMAINS, HORIZON
from .stage42_experiments import train_cf_cappo_v6
from .train_and_eval import (
    OUT,
    _clone_obs_with_next_traj,
    cem_plan,
    cf_cappo_select_rerank,
    train_cf_cappo,
)
from .wm_adapters import NeuralSCMAdapter

SEED_SPECS = [
    (20261127, 850000),
    (20270101, 860000),
    (20270515, 870000),
]
UNSEEN_DOMAINS = ('pusht', 'multipush2d', 'picking')


@torch.no_grad()
def evaluate_controller_detailed(domain, venv, select_fn, dev, n_eval=32, split='transfer', eval_seed_base=850000):
    """Same exact protocol as `evaluate_controller`, also returning per-episode arrays for paired tests."""
    bs = venv.num_envs
    n_batches = math.ceil(n_eval / bs)
    returns, gdrs, colls, harms, init_ds, final_ds = [], [], [], [], [], []

    for bi in range(n_batches):
        lo = bi * bs
        hi = min(n_eval, lo + bs)
        seeds = [eval_seed_base + s for s in range(lo, hi)]
        obs_list = venv.reset_batch(domain, split, seeds)
        ep_ret = np.zeros(len(seeds), dtype=np.float64)
        ep_coll = np.zeros(len(seeds), dtype=np.float64)
        h = HORIZON[domain]
        last_infos = None
        for t in range(h):
            obs_b = pack_obs_batch(obs_list, dev)
            act = select_fn(obs_b, t)
            step_res = venv.step_batch(act.detach().cpu().numpy())
            obs_list = [r[0] for r in step_res]
            ep_ret += np.array([r[1] for r in step_res], dtype=np.float64)
            ep_coll += np.array([r[3]['collateral'] for r in step_res], dtype=np.float64)
            last_infos = [r[3] for r in step_res]
        for i, inf in enumerate(last_infos):
            returns.append(round(float(ep_ret[i]), 5))
            gdrs.append(round(float(inf['gdr_pct']), 3))
            colls.append(round(float(ep_coll[i]), 5))
            harms.append(float(inf['harm']))
            init_ds.append(float(inf['init_dist']))
            final_ds.append(float(inf['dist_next']))

    mean_init = float(np.mean(init_ds))
    mean_final = float(np.mean(final_ds))
    agg_gdr = 100.0 * (mean_init - mean_final) / max(mean_init, 1e-4)
    return dict(
        n_eval=len(returns),
        mean_return=round(float(np.mean(returns)), 4),
        std_return=round(float(np.std(returns)), 4),
        agg_gdr_pct=round(agg_gdr, 2),
        mean_gdr_pct=round(float(np.mean(gdrs)), 2),
        mean_collateral=round(float(np.mean(colls)), 4),
        harm_rate_pct=round(100.0 * float(np.mean(harms)), 2),
        mean_init_dist=round(mean_init, 4),
        mean_final_dist=round(mean_final, 4),
        ep_returns=returns,
        ep_harms=harms,
    )


@torch.no_grad()
def cem_plan_2step(adapter, obs_batch, step_idx, pop=48, m_ref=36, elite=8, gamma=0.92, seed=0):
    """Matched-budget non-causal 2-step CEM baseline using exact `_clone_obs_with_next_traj`."""
    h = HORIZON[obs_batch['domain']]
    if h <= 1 or step_idx + 1 >= h:
        return cem_plan(adapter, obs_batch, iters=3, pop=32, elite=8, seed=seed)

    b, n = obs_batch['x'].shape[:2]
    dev = obs_batch['x'].device
    row = torch.arange(b, device=dev)
    ctrl = obs_batch['ctrl_mask']
    act_scale = obs_batch['act_scale']
    is_retro = obs_batch['is_retro']
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    np_p = ctrl / ctrl.sum(dim=-1, keepdim=True).clamp_min(1.0)
    a_zero = obs_batch['x'].new_zeros((b, 1, n, 7))

    def eval_2(c1, n2, u2):
        m = c1.size(1)
        r1 = adapter.evaluate_candidates(obs_batch, c1)
        nxt = _clone_obs_with_next_traj(obs_batch, r1['pose_seq'], c1)
        c2 = build_action_tensor(
            n2.reshape(b * m, 1),
            (torch.tanh(u2) * act_scale[:, None]).reshape(b * m, 1, 6),
            n, is_retro,
        )
        r2 = adapter.evaluate_candidates(nxt, c2)
        s2_best = torch.maximum(r2['util'][:, 0], r2['util_zero']).view(b, m)
        return r1['util'] + gamma * s2_best

    # Round 1: wide 2-step coverage
    n1 = torch.multinomial(np_p, pop, replacement=True, generator=gen)
    u1 = 0.75 * torch.randn((b, pop, 6), device=dev, generator=gen)
    c1 = torch.cat([build_action_tensor(n1, torch.tanh(u1) * act_scale[:, None], n, is_retro), a_zero], dim=1)
    n2_r1 = torch.multinomial(np_p, pop + 1, replacement=True, generator=gen)
    u2_r1 = 0.75 * torch.randn((b, pop + 1, 6), device=dev, generator=gen)
    j1 = eval_2(c1, n2_r1, u2_r1)

    # Round 2: elite 2-step refit
    _, e_idx = j1[:, :pop].topk(elite, dim=-1)
    eu1, en1 = u1[row[:, None], e_idx], n1[row[:, None], e_idx]
    eu2, en2 = u2_r1[row[:, None], e_idx], n2_r1[row[:, None], e_idx]
    mu1, sd1 = eu1.mean(1), eu1.std(1, unbiased=False).clamp(0.12, 0.75)
    mu2, sd2 = eu2.mean(1), eu2.std(1, unbiased=False).clamp(0.12, 0.75)
    u1_r = mu1[:, None] + sd1[:, None] * torch.randn((b, m_ref, 6), device=dev, generator=gen)
    u2_r = mu2[:, None] + sd2[:, None] * torch.randn((b, m_ref, 6), device=dev, generator=gen)
    u1_r[:, :4] = eu1[:, :4]; u2_r[:, :4] = eu2[:, :4]
    p1 = (F.one_hot(en1, n).float().sum(1) + 0.2 * ctrl) * ctrl
    p1 = p1 / p1.sum(-1, keepdim=True).clamp_min(1e-6)
    p2 = (F.one_hot(en2, n).float().sum(1) + 0.2 * ctrl) * ctrl
    p2 = p2 / p2.sum(-1, keepdim=True).clamp_min(1e-6)
    n1_r = torch.multinomial(p1, m_ref, replacement=True, generator=gen); n1_r[:, :4] = en1[:, :4]
    n2_r = torch.multinomial(p2, m_ref, replacement=True, generator=gen); n2_r[:, :4] = en2[:, :4]
    c1_r = build_action_tensor(n1_r, torch.tanh(u1_r) * act_scale[:, None], n, is_retro)
    j2 = eval_2(c1_r, n2_r, u2_r)

    all_c1 = torch.cat([c1, c1_r], dim=1)
    all_j = torch.cat([j1, j2], dim=1)
    return all_c1[row, all_j.argmax(dim=-1)]


def run_zeroshot(device='cuda', n_eval=32, num_envs=16, seed=20261127, inv_2step=False):
    """Part B: Entire-PyMunk Cross-Engine Zero-Shot Control on unseen (`pusht`, `multipush2d`, `picking`)."""
    dev = torch.device(device)
    OUT.mkdir(parents=True, exist_ok=True)
    venv = VectorControlEnv(num_envs=num_envs)
    results = {}
    t_all = time.monotonic()

    configs = [
        ('zs_dir', 'dnop_unseen_pusht6-calibrated', True),
        ('zs_undir', 'nop_unseen_pusht6-calibrated', False),
    ]
    try:
        for name, wm_name, _is_dir in configs:
            ad = NeuralSCMAdapter(wm_name, dev)
            results[name] = {}
            for dom in UNSEEN_DOMAINS:
                t0 = time.monotonic()
                # 1) Pure 0-Episode Zero-Shot Control (untrained uniform prior + frozen unseen-engine WM!)
                torch.manual_seed(seed)
                untrained = ObjectCentricActorCritic(hidden=128, use_abducted_ctx=True, rich_policy=False).to(dev)
                untrained.eval()
                r_0ep = evaluate_controller_detailed(
                    dom, venv,
                    lambda obs, t, p=untrained, a=ad: cf_cappo_select_rerank(
                        p, a, obs, t, m_policy=8, m_wide=52, m_ref=36, grad_steps=6,
                        lambda_topo=0.30, lambda_harm=0.30, beta_lcb=0.60, inv_2step=inv_2step,
                    ),
                    dev, n_eval=n_eval, eval_seed_base=850000,
                )
                # 2) Frozen Unseen-Engine WM + Online CF-CAPPO Adaptation (16 iters)
                pol, _curve = train_cf_cappo_v6(
                    dom, venv, ad, dev, n_iters=16, log_curve=False, seed=seed,
                )
                r_pol = evaluate_controller_detailed(
                    dom, venv,
                    lambda obs, t, p=pol, a=ad: p.sample(
                        obs, abducted_ctx=a.abduct_context(obs), deterministic=True, num_samples=1
                    )[0][:, 0],
                    dev, n_eval=n_eval, eval_seed_base=850000,
                )
                r_full = evaluate_controller_detailed(
                    dom, venv,
                    lambda obs, t, p=pol, a=ad: cf_cappo_select_rerank(
                        p, a, obs, t, m_policy=28, m_wide=32, m_ref=36, grad_steps=6,
                        lambda_topo=0.30, lambda_harm=0.30, beta_lcb=0.60, inv_2step=inv_2step,
                    ),
                    dev, n_eval=n_eval, eval_seed_base=850000,
                )
                results[name][dom] = dict(zero_ep=r_0ep, policy=r_pol, full=r_full)
                print(
                    f'[{name:10s}] {dom:12s} ({time.monotonic()-t0:5.1f}s) | '
                    f'0-ep ZS: ret={r_0ep["mean_return"]:+.3f} aGDR={r_0ep["agg_gdr_pct"]:+5.1f}% harm={r_0ep["harm_rate_pct"]:4.1f}% | '
                    f'Pol: ret={r_pol["mean_return"]:+.3f} aGDR={r_pol["agg_gdr_pct"]:+5.1f}% | '
                    f'Full: ret={r_full["mean_return"]:+.3f} aGDR={r_full["agg_gdr_pct"]:+5.1f}% harm={r_full["harm_rate_pct"]:4.1f}%',
                    flush=True,
                )
                (OUT / 'eval_stage43_zeroshot_pymunk.json').write_text(json.dumps(results, indent=2) + '\n')
    finally:
        venv.close()

    print(f'\n=== CROSS-ENGINE ZERO-SHOT SUMMARY ({time.monotonic()-t_all:.1f}s) ===', flush=True)
    for name in ('zs_dir', 'zs_undir'):
        for sub in ('zero_ep', 'policy', 'full'):
            mr = np.mean([results[name][d][sub]['mean_return'] for d in UNSEEN_DOMAINS])
            mg = np.mean([results[name][d][sub]['agg_gdr_pct'] for d in UNSEEN_DOMAINS])
            mh = np.mean([results[name][d][sub]['harm_rate_pct'] for d in UNSEEN_DOMAINS])
            print(f'  {name:8s}_{sub:7s} | Unseen-3 ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}%', flush=True)


def run_multiseed_worker(method, seed_idx, domains, device='cuda', n_eval=32, num_envs=16, inv_2step=False):
    """Part A: Run one (method, seed_idx) across all 9 real OOD benchmarks with per-episode logging."""
    dev = torch.device(device)
    OUT.mkdir(parents=True, exist_ok=True)
    tr_seed, eval_base = SEED_SPECS[seed_idx]
    out_path = OUT / f'eval_ms_{method}_s{seed_idx}.json'
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text())
            if all(d in existing for d in domains):
                print(f'[SKIP] {out_path.name} already complete ({len(domains)} domains).', flush=True)
                return
        except Exception:
            pass
    lock_path = out_path.with_suffix('.lock')
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f'pid={os.getpid()}\n'.encode())
        os.close(fd)
    except FileExistsError:
        print(f'[SKIP-LOCKED] {out_path.name} is already being computed by another GPU worker.', flush=True)
        return

    venv = VectorControlEnv(num_envs=num_envs)
    wm_cache = {}

    def get_wm(name):
        if name not in wm_cache:
            wm_cache[name] = NeuralSCMAdapter(name, dev)
        return wm_cache[name]

    results = {}
    t_all = time.monotonic()

    try:
        for dom in domains:
            t0 = time.monotonic()
            torch.manual_seed(tr_seed)
            np.random.seed(tr_seed)
            if method == 'zero':
                res = evaluate_controller_detailed(
                    dom, venv, lambda obs, t: obs['x'].new_zeros((obs['x'].size(0), obs['x'].size(1), 7)),
                    dev, n_eval=n_eval, eval_seed_base=eval_base,
                )
                results[dom] = res
            elif method == 'dense_1step':
                ad = get_wm('nop_dense9-calibrated')
                res = evaluate_controller_detailed(
                    dom, venv, lambda obs, t, a=ad: cem_plan(a, obs, iters=3, pop=24, elite=6, seed=tr_seed + t * 97),
                    dev, n_eval=n_eval, eval_seed_base=eval_base,
                )
                results[dom] = res
            elif method == 'dense_2step':
                ad = get_wm('nop_dense9-calibrated')
                res = evaluate_controller_detailed(
                    dom, venv, lambda obs, t, a=ad: cem_plan_2step(a, obs, t, seed=tr_seed + t * 97),
                    dev, n_eval=n_eval, eval_seed_base=eval_base,
                )
                results[dom] = res
            elif method in ('cf_cappo_dir', 'cf_cappo_unsup', 'cf_cappo_undir', 'cf_cappo_no_frontier'):
                wm_map = {
                    'cf_cappo_dir': 'dnop_shared9_free-calibrated',
                    'cf_cappo_unsup': 'dnop_shared9_unsup-calibrated',
                    'cf_cappo_undir': 'nop_shared9_s1-calibrated',
                    'cf_cappo_no_frontier': 'dnop_shared9_free-calibrated',
                }
                ad = get_wm(wm_map[method])
                is_ab = (method == 'cf_cappo_no_frontier')
                lam_topo = 0.0 if is_ab else 0.75
                lam_harm = 0.0 if is_ab else 0.30
                b_lcb = 0.0 if is_ab else 0.45
                path_w = 0.0 if is_ab else 0.25
                g_steps = 0 if is_ab else 6
                # Reuse existing Stage 41 v4 checkpoints on seed 0 if present, train fresh on seeds 1 & 2!
                ckpt_prefix = {
                    'cf_cappo_dir': 'cf_cappo_v4',
                    'cf_cappo_unsup': 'cf_cappo_unsup_v4',
                    'cf_cappo_undir': 'cf_cappo_undir_v4',
                    'cf_cappo_no_frontier': 'cf_cappo_no_frontier_v4',
                }[method]
                s0_ckpt = OUT / f'{ckpt_prefix}_{dom}.pt'
                if seed_idx == 0 and s0_ckpt.exists():
                    pol = ObjectCentricActorCritic(hidden=128, use_abducted_ctx=True).to(dev)
                    pol.load_state_dict(torch.load(s0_ckpt, map_location=dev))
                    pol.eval()
                else:
                    pol = train_cf_cappo(
                        dom, venv, ad, dev, n_iters=16, k_cf=24, cf_replay_updates=7,
                        lambda_topo=lam_topo, lambda_harm=lam_harm, beta_lcb=b_lcb,
                        path_w=path_w, seed=tr_seed,
                    )
                    torch.save(pol.state_dict(), OUT / f'ms_{method}_s{seed_idx}_{dom}.pt')

                res_pol = evaluate_controller_detailed(
                    dom, venv,
                    lambda obs, t, p=pol, a=ad: p.sample(
                        obs, abducted_ctx=a.abduct_context(obs), deterministic=True, num_samples=1
                    )[0][:, 0],
                    dev, n_eval=n_eval, eval_seed_base=eval_base,
                )
                torch.manual_seed(tr_seed + 1337)
                res_full = evaluate_controller_detailed(
                    dom, venv,
                    lambda obs, t, p=pol, a=ad: cf_cappo_select_rerank(
                        p, a, obs, t, m_policy=28, m_wide=32, m_ref=36, grad_steps=g_steps,
                        lambda_topo=0.40 * lam_topo, lambda_harm=lam_harm,
                        beta_lcb=0.60 if b_lcb > 0 else 0.0, inv_2step=inv_2step,
                    ),
                    dev, n_eval=n_eval, eval_seed_base=eval_base,
                )
                results[dom] = dict(policy=res_pol, full=res_full)
            else:
                raise ValueError(method)

            dt = time.monotonic() - t0
            if method.startswith('cf_cappo'):
                rf = results[dom]['full']
                print(f'[ms:{method:19s} s{seed_idx}] {dom:12s} ({dt:4.1f}s) | ret={rf["mean_return"]:+.3f} aGDR={rf["agg_gdr_pct"]:+5.1f}% harm={rf["harm_rate_pct"]:4.1f}%', flush=True)
            else:
                r = results[dom]
                print(f'[ms:{method:19s} s{seed_idx}] {dom:12s} ({dt:4.1f}s) | ret={r["mean_return"]:+.3f} aGDR={r["agg_gdr_pct"]:+5.1f}% harm={r["harm_rate_pct"]:4.1f}%', flush=True)
            out_path.write_text(json.dumps(results, indent=2) + '\n')
    finally:
        venv.close()
        try:
            lock_path.unlink()
        except OSError:
            pass

    if method.startswith('cf_cappo'):
        mr = np.mean([results[d]['full']['mean_return'] for d in domains])
        mg = np.mean([results[d]['full']['agg_gdr_pct'] for d in domains])
        mh = np.mean([results[d]['full']['harm_rate_pct'] for d in domains])
    else:
        mr = np.mean([results[d]['mean_return'] for d in domains])
        mg = np.mean([results[d]['agg_gdr_pct'] for d in domains])
        mh = np.mean([results[d]['harm_rate_pct'] for d in domains])
    print(f'=== DONE [ms:{method} s{seed_idx}] ({time.monotonic()-t_all:.1f}s) | All-{len(domains)} ret={mr:+.4f} aGDR={mg:+.2f}% harm={mh:.2f}% ===', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('task', choices=('zeroshot', 'multiseed'))
    p.add_argument('--method', default='cf_cappo_dir')
    p.add_argument('--seed-idx', type=int, default=0)
    p.add_argument('--domains', nargs='+', default=list(ALL_CTRL_DOMAINS))
    p.add_argument('--device', default='cuda')
    p.add_argument('--n-eval', type=int, default=32)
    p.add_argument('--num-envs', type=int, default=16)
    p.add_argument('--inv-2step', action='store_true')
    args = p.parse_args()
    if args.task == 'zeroshot':
        run_zeroshot(args.device, args.n_eval, args.num_envs, inv_2step=args.inv_2step)
    else:
        run_multiseed_worker(args.method, args.seed_idx, args.domains, args.device, args.n_eval, args.num_envs, inv_2step=args.inv_2step)
