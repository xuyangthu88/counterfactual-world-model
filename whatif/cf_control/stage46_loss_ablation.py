"""Stage 46 Part A: Systematic Loss-Term & Component Ablation + Minimalist Simplification of CF-CAPPO v7.1.

Evaluates 8 controlled Leave-One-Out & Minimalist variants across ALL 9 real OOD benchmarks using our
100% Unsupervised Native Directed world model (`dnop_shared9_unsup-calibrated`, 0 graph labels):
  - `full_v71`       : Complete CF-CAPPO v7.1 (reference)
  - `wo_pathwise`    : Removes differentiable world-model pathwise gradient (`path_w=0.0`)
  - `wo_clip_anchor` : Removes clipped on-policy anchor in replay (`clip_w=0.0`)
  - `wo_online_dr`   : Removes online real-trajectory doubly-robust PPO (`online_w=0.0`)
  - `wo_boltz`       : Replaces Boltzmann M-step with standard clipped PPO on all siblings (`boltz_w=0.0, clip_w=1.0`)
  - `wo_topo_harm`   : Removes Directed Causal-Frontier, Analytical Harm Lock & Coupled-LCB (`lam_topo=lam_harm=b_lcb=0`)
  - `wo_graph_attn`  : Removes abducted directed causal graph matrix `(P_{i->j}, P_{j->i})` from actor attention
  - `wo_abstain`     : Removes Explicit Pearl Causal Abstention `do(empty)`
  - `minimal_2term`  : Cleanest 2-term loss: ONLY Online DR-PPO + Decoupled Boltzmann CF M-Step
                       (`path_w=0.0`, `clip_w=0.0` in replay — ZERO world-model backprop during training!)

Logs ALL 3 latency tiers (`policy` 65ms, `fast_2step` 328ms, `full`) per variant so reviewers see the
exact effect of every single loss term on BOTH zero-search pure PPO AND test-time search!
"""
import argparse
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from .cappo_v7 import (
    CausalGraphActorCritic,
    abduct_graph_ctx,
    cappo_v7_select_fast,
    cappo_v7_select_rerank,
)
from .policy import build_action_tensor
from .sim_bridge import VectorControlEnv, pack_obs_batch
from .sim_worker import ALL_CTRL_DOMAINS, HORIZON
from .stage42_experiments import _action_norm_sq
from .train_and_eval import (
    EVAL_SEED_BASE,
    OUT,
    TRAIN_SEED_BASE,
    _clone_obs_with_next_traj,
    _collate_obs_list,
    _directed_frontier_score,
    _unbatch_obs,
    evaluate_controller,
)
from .wm_adapters import NeuralSCMAdapter


VARIANTS = {
    'full_v71':       dict(boltz_w=1.0, clip_w=0.35, path_w=0.55, online_w=1.0, lam_topo=0.65, lam_harm=0.35, b_lcb=0.55, use_ga=True,  use_abs=True),
    'wo_pathwise':    dict(boltz_w=1.0, clip_w=0.35, path_w=0.00, online_w=1.0, lam_topo=0.65, lam_harm=0.35, b_lcb=0.55, use_ga=True,  use_abs=True),
    'wo_clip_anchor': dict(boltz_w=1.0, clip_w=0.00, path_w=0.55, online_w=1.0, lam_topo=0.65, lam_harm=0.35, b_lcb=0.55, use_ga=True,  use_abs=True),
    'wo_online_dr':   dict(boltz_w=1.0, clip_w=0.35, path_w=0.55, online_w=0.0, lam_topo=0.65, lam_harm=0.35, b_lcb=0.55, use_ga=True,  use_abs=True),
    'wo_boltz':       dict(boltz_w=0.0, clip_w=1.00, path_w=0.55, online_w=1.0, lam_topo=0.65, lam_harm=0.35, b_lcb=0.55, use_ga=True,  use_abs=True),
    'wo_topo_harm':   dict(boltz_w=1.0, clip_w=0.35, path_w=0.55, online_w=1.0, lam_topo=0.00, lam_harm=0.00, b_lcb=0.00, use_ga=True,  use_abs=True),
    'wo_graph_attn':  dict(boltz_w=1.0, clip_w=0.35, path_w=0.55, online_w=1.0, lam_topo=0.65, lam_harm=0.35, b_lcb=0.55, use_ga=False, use_abs=True),
    'wo_abstain':     dict(boltz_w=1.0, clip_w=0.35, path_w=0.55, online_w=1.0, lam_topo=0.65, lam_harm=0.35, b_lcb=0.55, use_ga=True,  use_abs=False),
    'minimal_2term':  dict(boltz_w=1.0, clip_w=0.00, path_w=0.00, online_w=1.0, lam_topo=0.65, lam_harm=0.35, b_lcb=0.55, use_ga=True,  use_abs=True),
}


def train_ablation_variant(domain, venv, wm_adapter, dev, cfg, n_iters=16, replay_updates=22, seed=20261127):
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy = CausalGraphActorCritic(
        hidden=160, ctx_dim=18, layers=3,
        use_graph_attn=cfg['use_ga'], use_abstain=cfg['use_abs'],
    ).to(dev)
    opt = torch.optim.AdamW(policy.parameters(), lr=8e-4, weight_decay=1e-4, eps=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_iters), eta_min=1.2e-4)

    gamma = 0.92
    k_on, k_wide = 12, 12
    tau_boltz = 0.20
    alpha_tgt, alpha_coll, harm_eps = 0.28, 0.12, 0.48
    lam_topo, lam_harm, b_lcb = cfg['lam_topo'], cfg['lam_harm'], cfg['b_lcb']
    bs = venv.num_envs
    h = HORIZON[domain]
    replay_obs, replay_ctx, replay_dirp = [], [], []

    def _eval_q_k(obs_b, ctx_b, dirp_b, acts_k, do_2, diff=False):
        b_sz, m_k = acts_k.shape[:2]
        wm_r = wm_adapter.evaluate_candidates_diff(obs_b, acts_k) if diff else wm_adapter.evaluate_candidates(obs_b, acts_k)
        is_nz = (acts_k[..., 0].sum(dim=-1) > 0.5).to(wm_r['util'].dtype)
        u_sq = _action_norm_sq(obs_b, acts_k)
        q1 = wm_r['util'] - b_lcb * wm_r['coupled_sd'] * is_nz - 0.025 * u_sq * is_nz
        q_zero = wm_r['util_zero'][:, None]
        if do_2:
            nxt = _clone_obs_with_next_traj(obs_b, wm_r['pose_seq'], acts_k)
            ctx_e = ctx_b[:, None].expand(b_sz, m_k, *ctx_b.shape[1:]).reshape(b_sz * m_k, *ctx_b.shape[1:])
            dp_e = dirp_b[:, None].expand(b_sz, m_k, *dirp_b.shape[1:]).reshape(b_sz * m_k, *dirp_b.shape[1:])
            if diff:
                a2, _, _, _, _ = policy.sample(nxt, ctx_e, dp_e, deterministic=True, num_samples=1, allow_abstain=False)
                wm_2 = wm_adapter.evaluate_candidates_diff(nxt, a2)
            else:
                with torch.no_grad():
                    a2, _, _, _, _ = policy.sample(nxt, ctx_e, dp_e, deterministic=True, num_samples=1)
                    wm_2 = wm_adapter.evaluate_candidates(nxt, a2)
            is_nz2 = (a2[..., 0].sum(dim=-1) > 0.5).to(wm_2['util'].dtype)
            u2_sq = _action_norm_sq(nxt, a2)
            q2_a = wm_2['util'][:, 0] - (1.15 * b_lcb) * wm_2['coupled_sd'][:, 0] * is_nz2[:, 0] - 0.025 * u2_sq[:, 0] * is_nz2[:, 0]
            q2_best = torch.maximum(q2_a, wm_2['util_zero']).view(b_sz, m_k).clamp(-1.5, 2.5)
            return q1 + gamma * q2_best, q_zero + gamma * q_zero.clamp_min(0.0), wm_r
        return q1, q_zero, wm_r

    for it in range(n_iters):
        seeds = [TRAIN_SEED_BASE + it * bs + i for i in range(bs)]
        obs_list = venv.reset_batch(domain, 'train', seeds)
        do_2_now = (h > 1 and it >= 1)

        step_records, real_rews, real_dones = [], [], []
        for t in range(h):
            obs_b = pack_obs_batch(obs_list, dev)
            with torch.no_grad():
                ctx, dir_p = abduct_graph_ctx(wm_adapter, obs_b)
                act_all, n_all, u_all, lp_all, _ = policy.sample(obs_b, ctx, dir_p, num_samples=1 + k_on)
            replay_obs.extend(_unbatch_obs(obs_b))
            replay_ctx.extend([ctx[i].detach().cpu() for i in range(bs)])
            replay_dirp.extend([dir_p[i].detach().cpu() for i in range(bs)])

            step_res = venv.step_batch(act_all[:, 0].cpu().numpy())
            r_real = torch.tensor([r[1] for r in step_res], device=dev, dtype=torch.float32)
            done = torch.tensor([float(r[2]) for r in step_res], device=dev, dtype=torch.float32)

            if cfg['online_w'] > 0.0:
                with torch.no_grad():
                    q_hat, q_zref, wm_res = _eval_q_k(obs_b, ctx, dir_p, act_all, do_2=(do_2_now and t + 1 < h), diff=False)
                    phi_dir = _directed_frontier_score(obs_b, wm_res, alpha_tgt=alpha_tgt, alpha_coll=alpha_coll, training=True)
                    is_nz = (act_all[..., 0].sum(dim=-1) > 0.5).to(q_hat.dtype)
                    harm_pen = (wm_res['harm_prob'] - harm_eps).clamp_min(0.0) * is_nz
                step_records.append(dict(
                    obs=obs_b, ctx=ctx, dir_p=dir_p, n_all=n_all, u_all=u_all, lp_all=lp_all,
                    q_hat=q_hat, q_zref=q_zref, phi_dir=phi_dir, harm_pen=harm_pen,
                ))
            real_rews.append(r_real)
            real_dones.append(done)
            obs_list = [r[0] for r in step_res]

        if cfg['online_w'] > 0.0:
            with torch.no_grad():
                last_obs = pack_obs_batch(obs_list, dev)
                last_ctx, last_dp = abduct_graph_ctx(wm_adapter, last_obs)
                _, _, _, _, nv = policy.sample(last_obs, last_ctx, last_dp, deterministic=True, num_samples=1)
                g_reals = [None] * h
                ret = nv
                for t in reversed(range(h)):
                    ret = real_rews[t] + gamma * ret * (1.0 - real_dones[t])
                    g_reals[t] = ret
            for t, rec in enumerate(step_records):
                q_hat, q_zref, phi, h_pen = rec['q_hat'], rec['q_zref'], rec['phi_dir'], rec['harm_pen']
                m_tot = q_hat.size(1)
                q_loo = (q_hat.sum(dim=-1, keepdim=True) - q_hat) / max(1, m_tot - 1)
                b_safe = torch.maximum(q_loo, q_zref)
                adv_val = q_hat - b_safe
                adv_val[:, 0] = adv_val[:, 0] + (g_reals[t] - q_hat[:, 0]).clamp(-2.0, 2.0)
                phi_loo = (phi.sum(dim=-1, keepdim=True) - phi) / max(1, m_tot - 1)
                adv_total = adv_val + lam_topo * (phi - phi_loo) - lam_harm * h_pen
                rec['adv'] = (adv_total / adv_total.std(dim=-1, keepdim=True).clamp_min(0.05)).clamp(-4.0, 4.0).detach()
                rec['v_target'] = (0.5 * g_reals[t] + 0.5 * q_hat.mean(dim=-1)).detach()

            for _ep in range(3):
                total_loss = 0.0
                for rec in step_records:
                    lp_new, ent, val_new = policy.evaluate_actions(rec['obs'], rec['n_all'], rec['u_all'], rec['ctx'], rec['dir_p'])
                    ratio = (lp_new - rec['lp_all']).exp()
                    adv = rec['adv']
                    surr = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
                    p_loss = -surr[:, 0].mean() - 1.2 * surr[:, 1:].mean()
                    v_loss = F.smooth_l1_loss(val_new, rec['v_target'])
                    total_loss = total_loss + cfg['online_w'] * (p_loss + 0.45 * v_loss - 0.005 * ent.mean()) / h
                opt.zero_grad(); total_loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()

        if len(replay_obs) > 1024:
            replay_obs, replay_ctx, replay_dirp = replay_obs[-1024:], replay_ctx[-1024:], replay_dirp[-1024:]

        for u_step in range(replay_updates):
            mb_sz = min(16, len(replay_obs))
            idx = np.random.choice(len(replay_obs), size=mb_sz, replace=False)
            mb = _collate_obs_list(replay_obs, idx, dev)
            mb_ctx = torch.stack([replay_ctx[i] for i in idx], dim=0).to(dev)
            mb_dp = torch.stack([replay_dirp[i] for i in idx], dim=0).to(dev)
            n = mb['x'].size(1)

            with torch.no_grad():
                a_on, n_on, u_on, lp_on, _ = policy.sample(mb, mb_ctx, mb_dp, num_samples=k_on)
                np_p = mb['ctrl_mask'] / mb['ctrl_mask'].sum(dim=-1, keepdim=True).clamp_min(1.0)
                n_w = torch.multinomial(np_p, k_wide, replacement=True)
                u_w = 0.85 * torch.randn((mb_sz, k_wide, 6), device=dev)
                a_w = build_action_tensor(n_w, torch.tanh(u_w) * mb['act_scale'][:, None], n, mb['is_retro'])
                if cfg['use_abs']:
                    n_abs = torch.full((mb_sz, 1), n, device=dev, dtype=torch.long)
                    u_abs = torch.zeros((mb_sz, 1, 6), device=dev)
                    a_abs = mb['x'].new_zeros((mb_sz, 1, n, 7))
                    a_mix = torch.cat([a_on, a_w, a_abs], dim=1)
                    n_mix = torch.cat([n_on, n_w, n_abs], dim=1)
                    u_mix = torch.cat([u_on, u_w, u_abs], dim=1)
                else:
                    a_mix, n_mix, u_mix = torch.cat([a_on, a_w], dim=1), torch.cat([n_on, n_w], dim=1), torch.cat([u_on, u_w], dim=1)

                q_mix, q_zref, wm_r = _eval_q_k(mb, mb_ctx, mb_dp, a_mix, do_2=do_2_now, diff=False)
                phi_mix = _directed_frontier_score(mb, wm_r, alpha_tgt=alpha_tgt, alpha_coll=alpha_coll, training=False)
                is_nz_m = (a_mix[..., 0].sum(dim=-1) > 0.5).to(q_mix.dtype)
                h_pen_m = (wm_r['harm_prob'] - harm_eps).clamp_min(0.0) * is_nz_m

                m_all = q_mix.size(1)
                q_loo_m = (q_mix.sum(dim=-1, keepdim=True) - q_mix) / max(1, m_all - 1)
                b_safe_m = torch.maximum(q_loo_m, q_zref)
                phi_loo_m = (phi_mix.sum(dim=-1, keepdim=True) - phi_mix) / max(1, m_all - 1)
                adv_m = (q_mix - b_safe_m) + (0.45 * lam_topo) * (phi_mix - phi_loo_m) - lam_harm * h_pen_m
                adv_norm = (adv_m / adv_m.std(dim=-1, keepdim=True).clamp_min(0.06)).clamp(-4.0, 4.0)

                w_boltz = (adv_norm / tau_boltz).softmax(dim=-1)
                n_act_m = k_on + k_wide
                w_boltz_act = (adv_norm[:, :n_act_m] / tau_boltz).softmax(dim=-1)
                v_targ_m = q_mix.max(dim=-1).values.detach()

            for _ep in range(2):
                lp_node, lp_cont, ent, val_new = policy.evaluate_actions_split(mb, n_mix, u_mix, mb_ctx, mb_dp)
                is_act_m = (n_mix < n).to(lp_node.dtype)
                lp_new = lp_node + is_act_m * lp_cont
                loss = 0.30 * F.smooth_l1_loss(val_new, v_targ_m) - 0.004 * ent.mean()
                if cfg['boltz_w'] > 0.0:
                    if cfg['use_abs']:
                        l_b = -(w_boltz * lp_node).sum(dim=-1).mean() - (w_boltz_act * lp_cont[:, :n_act_m]).sum(dim=-1).mean()
                    else:
                        l_b = -(w_boltz * lp_new).sum(dim=-1).mean()
                    loss = loss + cfg['boltz_w'] * l_b
                if cfg['clip_w'] > 0.0:
                    rat_on = (lp_new[:, :k_on] - lp_on).exp()
                    a_on_n = adv_norm[:, :k_on]
                    l_c = -torch.minimum(rat_on * a_on_n, rat_on.clamp(0.8, 1.2) * a_on_n).mean()
                    loss = loss + cfg['clip_w'] * l_c
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()

            if cfg['path_w'] > 0.0 and (u_step % 2 == 0):
                with torch.backends.cudnn.flags(enabled=False):
                    a_p, _, _, _, _ = policy.sample(mb, mb_ctx, mb_dp, deterministic=False, num_samples=2, allow_abstain=False)
                    q_p, _, wm_p = _eval_q_k(mb, mb_ctx, mb_dp, a_p, do_2=do_2_now, diff=True)
                    phi_p = _directed_frontier_score(mb, wm_p, alpha_tgt=alpha_tgt, alpha_coll=alpha_coll, training=False)
                    hp_p = (wm_p['harm_prob'] - harm_eps).clamp_min(0.0)
                    loss_path = -cfg['path_w'] * (q_p + (0.30 * lam_topo) * phi_p - lam_harm * hp_p).mean()
                    if torch.isfinite(loss_path):
                        opt.zero_grad(); loss_path.backward()
                        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0); opt.step()
        sched.step()

    policy.eval()
    return policy


def run_ablation(variant_names, domains=ALL_CTRL_DOMAINS, device='cuda', n_eval=32, num_envs=16, seed=20261127):
    dev = torch.device(device)
    OUT.mkdir(parents=True, exist_ok=True)
    ad = NeuralSCMAdapter('dnop_shared9_unsup-calibrated', dev)
    venv = VectorControlEnv(num_envs=num_envs)
    try:
        for vname in variant_names:
            cfg = VARIANTS[vname]
            out_p = OUT / f'eval_s46_abl_{vname}.json'
            results = json.loads(out_p.read_text()) if out_p.exists() else {}
            if all(d in results for d in domains):
                print(f'[SKIP] {out_p.name} already complete.', flush=True)
                continue
            t_v = time.monotonic()
            lt_eval = 0.30 if cfg['lam_topo'] > 0 else 0.0
            lh_eval = 0.30 if cfg['lam_harm'] > 0 else 0.0
            bl_eval = 0.60 if cfg['b_lcb'] > 0 else 0.0
            for dom in domains:
                if dom in results:
                    print(f'[SKIP] {vname}:{dom} already done.', flush=True)
                    continue
                t0 = time.monotonic()
                pol = train_ablation_variant(dom, venv, ad, dev, cfg, n_iters=16, replay_updates=22, seed=seed)
                r_pol = evaluate_controller(
                    dom, venv,
                    lambda obs, t, p=pol: p.sample(obs, *abduct_graph_ctx(ad, obs), deterministic=True, num_samples=1)[0][:, 0],
                    dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE,
                )
                torch.manual_seed(seed + 202)
                r_f2 = evaluate_controller(
                    dom, venv,
                    lambda obs, t, p=pol: cappo_v7_select_fast(
                        p, ad, obs, t, two_step=True, lambda_topo=lt_eval, lambda_harm=lh_eval, beta_lcb=bl_eval,
                    ),
                    dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE,
                )
                torch.manual_seed(seed + 1337)
                r_full = evaluate_controller(
                    dom, venv,
                    lambda obs, t, p=pol: cappo_v7_select_rerank(
                        p, ad, obs, t, m_policy=28, m_wide=32, m_ref=36, grad_steps=6,
                        lambda_topo=lt_eval, lambda_harm=lh_eval, beta_lcb=bl_eval,
                    ),
                    dev, n_eval=n_eval, eval_seed_base=EVAL_SEED_BASE,
                )
                results[dom] = dict(policy=r_pol, fast_2step=r_f2, full=r_full, train_sec=round(time.monotonic() - t0, 1))
                print(
                    f'[abl:{vname:14s}] {dom:12s} ({time.monotonic()-t0:5.1f}s) | '
                    f'Pol={r_pol["mean_return"]:+.3f}({r_pol["agg_gdr_pct"]:+5.1f}%,h={r_pol["harm_rate_pct"]:4.1f}%) | '
                    f'F2={r_f2["mean_return"]:+.3f} | Full={r_full["mean_return"]:+.3f}({r_full["agg_gdr_pct"]:+5.1f}%,h={r_full["harm_rate_pct"]:4.1f}%)',
                    flush=True,
                )
                out_p.write_text(json.dumps(results, indent=2) + '\n')
            print(f'=== DONE [abl:{vname}] ({time.monotonic()-t_v:.1f}s) ===', flush=True)
            for tier in ('policy', 'fast_2step', 'full'):
                mr = np.mean([results[d][tier]['mean_return'] for d in domains])
                mg = np.mean([results[d][tier]['agg_gdr_pct'] for d in domains])
                mh = np.mean([results[d][tier]['harm_rate_pct'] for d in domains])
                print(f'  {tier:10s} | All-{len(domains)} ret={mr:+.4f} | aGDR={mg:+.2f}% | harm={mh:.2f}%', flush=True)
    finally:
        venv.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--variants', nargs='+', default=list(VARIANTS.keys()))
    p.add_argument('--domains', nargs='+', default=list(ALL_CTRL_DOMAINS))
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    run_ablation(args.variants, args.domains, args.device)
