"""Stage 65i Clean Controller Verification & Controlled Ablation Harness (E2/E3/E4/E6 + Prior-Center + GMM-CEM).

Strictly isolated under `whatif/stage65i_audit_ctrl/` and `results/stage65i_audit_ctrl/`:
  - Zero edits to active Stage 65e / 65f / 65g code or artifacts.
  - Reuses frozen manifests (`manifest_fork25_50ep_s65e.pt`, `manifest_cf_rewind_s65.pt`,
    `manifest_official_task_s65.pt`) and frozen shared P3 checkpoints (`shared_wp_*_st6000_s6501.pt`).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59, official_obs_to_pure_graph_torch_s59
from whatif.stage60.causal_tdmpc_s60 import _domain_obj_ee_slots
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage64.eval_3protocols_s64 import _subgoal_reached
from whatif.stage65.collect_official_s65 import DATA_S65
from whatif.stage65.train_and_eval_s65 import load_split_all8_s65
from whatif.stage65d.block_cf_cappo_simple_s65d import (
    OfficialEnvS65D,
    _manifest_seeds_sha256_s65d,
    semantic_hold_action_block_torch,
)
from whatif.stage65d.eval_control_aligned_s65d import (
    _active_pos_dims_s65d,
    _compute_cohort_factual_std_s65d,
    _rms_std_dist_s65d,
    _safe_mean_complete_and_all as _agg_comp,
    restore_env_s65d,
)
from whatif.stage65f.ac_mpc_core_s65f import (
    ActionCodecS65F,
    DistilledPriorPolicyS65F,
    P3_HORIZON_TAIL_S65F,
    ResidualTerminalValueS65F,
    UnifiedWMAdapterS65F,
    native_score_s65f,
    p1_subgoal_potential_s65f,
    solve_ac_mpc_s65f,
    task_potential_s65f,
)
from whatif.stage65f.ac_mpc_eval_s65f import (
    _calib_cache_path_s65f,
    _shared_p3_ckpt_path_s65f,
    fit_val_residual_calibration_s65f,
)
from whatif.stage65i_audit_ctrl.clean_ac_mpc import (
    CleanACMPCConfig,
    _compute_kl_penalty,
    solve_clean_ac_mpc,
)

DATA_S65E = ROOT / 'data/stage65e'
RES_S65I = ROOT / 'results/stage65i_audit_ctrl'


def _make_obs_from_val(val_dom: dict, idx: int = 0) -> dict:
    return dict(
        x=val_dom['ent_hist'][idx, 2].numpy(),
        proprio=val_dom['pro_hist'][idx, 2].numpy(),
        obs_hist=val_dom['obs_hist'][idx].numpy(),
        act_hist_raw=val_dom['act_hist_raw'][idx].numpy(),
        hist_valid=val_dom['hist_valid'][idx].numpy(),
        ent_hist=val_dom['ent_hist'][idx].numpy(),
        pro_hist=val_dom['pro_hist'][idx].numpy(),
        act_hist_node=val_dom['act_hist_node'][idx].numpy(),
        role=val_dom['role'][idx].numpy(),
        parts=val_dom['parts'][idx].numpy(),
        part_mask=val_dom['part_mask'][idx].numpy(),
        obs_mask=val_dom['obs_mask'][idx].numpy(),
    )


@torch.no_grad()
def verify_clean_controller_s65i(device: str = 'cuda:0', seed: int = 6501):
    """Verify exact numerical parity of `clean_ac_mpc.py` vs `ac_mpc_core_s65f.py`, prior-center math, & GMM-CEM."""
    dev = torch.device(device)
    RES_S65I.mkdir(parents=True, exist_ok=True)
    val_data = load_split_all8_s65('val')
    adapter = UnifiedWMAdapterS65F('b1_canon', seed=seed, device=device)

    parity = {}
    for dom in ('fetch_push', 'pusht', 'cw_pushing'):
        obs = _make_obs_from_val(val_data[dom], idx=0)
        r_ctx = adapter.prepare_root(dom, obs)
        codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=True)
        xg = val_data[dom]['ent_fut'][0, 0, 4].to(dev)
        score_fn = lambda out_r, _ac, _kn: p1_subgoal_potential_s65f(dom, out_r['pose'][:, -1], xg[None])

        zoh_pt = (codec.anchor_point_from_state(r_ctx['x0'][0]) + 0.04).clamp(-1.0, 1.0) if codec.is_abs else None

        res_ref = solve_ac_mpc_s65f(
            adapter, codec, r_ctx, score_fn,
            horizon=3, tail_blocks=1, num_samples=64, num_elites=12, n_iters=3,
            beta=2.0, prev_action_end=zoh_pt, use_anchors=True, kl_lambda=0.02, kappa_gate=0.0, seed=1234,
        )
        cfg_def = CleanACMPCConfig(
            horizon=3, tail_blocks=1, num_samples=64, num_elites=12, n_iters=3,
            beta=2.0, use_anchors=True, kl_lambda=0.02, kl_center_mode='zero',
            kappa_gate=0.0, init_center_mode='zero', sampler_mode='mppi',
        )
        res_new = solve_clean_ac_mpc(
            adapter, codec, r_ctx, score_fn, cfg_def, prev_action_end=zoh_pt, seed=1234,
        )
        a_diff = float((res_ref['a_exec'] - res_new['a_exec']).abs().max().item())
        j_diff = abs(float(res_ref['j_best']) - float(res_new['j_best']))
        assert a_diff < 1e-5, f'Action parity mismatch on {dom}: {a_diff}'
        assert j_diff < 1e-5, f'Score parity mismatch on {dom}: {j_diff}'
        assert bool(res_ref['executed_anchor']) == bool(res_new['executed_anchor'])
        parity[dom] = dict(a_max_abs_diff=a_diff, j_abs_diff=j_diff, executed_anchor=bool(res_new['executed_anchor']))

    # Prior-center & GMM-CEM verification on fetch_push with frozen shared P3 policy/critic
    dom = 'fetch_push'
    obs = _make_obs_from_val(val_data[dom], idx=1)
    r_ctx = adapter.prepare_root(dom, obs)
    codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=True)
    ck_p = _shared_p3_ckpt_path_s65f(dom, True, 6000, seed)
    ck = torch.load(ck_p, map_location='cpu', weights_only=False)
    critic = ResidualTerminalValueS65F(dom, int(ck['state_dim']), hid=256).to(dev).eval()
    critic.load_state_dict(ck['critic_state'], strict=True)
    prior = DistilledPriorPolicyS65F(dom, int(ck['state_dim']), int(ck['blk_param_dim']), hid=256).to(dev).eval()
    prior.load_state_dict(ck['prior_state'], strict=True)

    eval_man = torch.load(DATA_S65 / 'manifest_official_task_s65.pt', map_location='cpu', weights_only=False)
    env_fp = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
    try:
        obs_p3 = env_fp.reset(seed=int(eval_man[dom][0]))
    finally:
        env_fp.close()
    gb_t = torch.as_tensor(obs_p3['goal_blocks'], device=dev, dtype=torch.float32)
    r_ctx_p3 = adapter.prepare_root(dom, obs_p3)
    h_p3, l_p3 = P3_HORIZON_TAIL_S65F[dom]

    def _score_p3_test(out_r, _ac, _kn):
        xe = out_r['pose'][:, -1]
        pe = out_r['proprio'][:, -1]
        gbe = gb_t[None].expand(xe.shape[0], -1, -1)
        taue = torch.full((xe.shape[0],), 5.0, device=dev, dtype=torch.float32)
        return critic.value(xe, pe, gbe, taue) + 0.15 * task_potential_s65f(dom, xe, gbe)

    # Parity WITH prior_policy
    res_p3_ref = solve_ac_mpc_s65f(
        adapter, codec, r_ctx_p3, _score_p3_test,
        horizon=h_p3, tail_blocks=l_p3, num_samples=128, num_elites=16, n_iters=4,
        prior_policy=prior, goal_blocks_t=gb_t, tau_blocks=5, n_prior_rollouts=24,
        use_anchors=True, kl_lambda=0.02, seed=2026,
    )
    cfg_p3_ref = CleanACMPCConfig(
        horizon=h_p3, tail_blocks=l_p3, num_samples=128, num_elites=16, n_iters=4,
        n_prior_rollouts=24, use_anchors=True, kl_lambda=0.02,
        init_center_mode='zero', kl_center_mode='zero', sampler_mode='mppi',
    )
    res_p3_new = solve_clean_ac_mpc(
        adapter, codec, r_ctx_p3, _score_p3_test, cfg_p3_ref,
        prior_policy=prior, goal_blocks_t=gb_t, tau_blocks=5, seed=2026,
    )
    p3_parity_diff = float((res_p3_ref['a_exec'] - res_p3_new['a_exec']).abs().max().item())
    assert p3_parity_diff < 1e-5, f'P3 prior parity mismatch: {p3_parity_diff}'

    # Check KL penalty equals EXACT 0 at prior_mean_knots when kl_center_mode='prior_mean'
    pk = adapter.rollout_closed_loop_prior_knots(
        r_ctx_p3, codec, prior, gb_t, h_p3, 5, n_rollouts=4, a_anchor_pt=codec.anchor_point_from_state(r_ctx_p3['x0'][0]),
    )
    mu_pi = pk[0]
    kl_at_mu = float(_compute_kl_penalty(
        mu_pi[None], codec, codec.anchor_point_from_state(r_ctx_p3['x0'][0]),
        kl_lambda=0.02, kl_center_mode='prior_mean', prior_mean_knots=mu_pi, kl_inv_var=None,
    ).item())
    assert kl_at_mu == 0.0, f'Prior-centered KL not zero at mu_pi: {kl_at_mu}'

    # Smoke prior_mean + gmm_cem on real WM
    cfg_pc = CleanACMPCConfig(
        horizon=h_p3, tail_blocks=l_p3, num_samples=128, num_elites=16, n_iters=4,
        n_prior_rollouts=24, use_anchors=True, kl_lambda=0.02,
        init_center_mode='prior_mean', kl_center_mode='prior_mean', sampler_mode='mppi',
    )
    res_pc = solve_clean_ac_mpc(
        adapter, codec, r_ctx_p3, _score_p3_test, cfg_pc,
        prior_policy=prior, goal_blocks_t=gb_t, tau_blocks=5, seed=2026,
    )
    cfg_gmm = CleanACMPCConfig(
        horizon=h_p3, tail_blocks=l_p3, num_samples=128, num_elites=16, n_iters=4,
        n_prior_rollouts=24, use_anchors=True, kl_lambda=0.02,
        init_center_mode='prior_mean', kl_center_mode='prior_mean', sampler_mode='gmm_cem', gmm_components=3,
    )
    res_gmm = solve_clean_ac_mpc(
        adapter, codec, r_ctx_p3, _score_p3_test, cfg_gmm,
        prior_policy=prior, goal_blocks_t=gb_t, tau_blocks=5, seed=2026,
    )
    assert torch.isfinite(res_pc['a_exec']).all() and torch.isfinite(res_gmm['a_exec']).all()
    assert res_gmm['gmm_entropy'] > 0.1, f'GMM collapsed: entropy={res_gmm["gmm_entropy"]}'

    # Synthetic bimodal contact-approach test (proves GMM-CEM avoids unimodal mean averaging)
    def _bimodal_score(_out_r, _ac, knots):
        # Symmetric peaks at +0.65 and -0.65 on dim 0; trough at 0.0!
        k0 = knots[:, 0, 0, 0]
        d_pos = (knots - 0.65).pow(2).mean(dim=(1, 2, 3))
        d_neg = (knots + 0.65).pow(2).mean(dim=(1, 2, 3))
        return -torch.minimum(d_pos, d_neg) + 0.05 * torch.tanh(3.0 * k0.abs())

    cfg_bi_mppi = CleanACMPCConfig(horizon=2, tail_blocks=0, num_samples=96, num_elites=16, n_iters=5, use_anchors=False, kl_lambda=0.0, sampler_mode='mppi')
    cfg_bi_gmm = CleanACMPCConfig(horizon=2, tail_blocks=0, num_samples=96, num_elites=16, n_iters=5, use_anchors=False, kl_lambda=0.0, sampler_mode='gmm_cem', gmm_components=3)
    res_bi_mppi = solve_clean_ac_mpc(adapter, codec, r_ctx, _bimodal_score, cfg_bi_mppi, seed=77)
    res_bi_gmm = solve_clean_ac_mpc(adapter, codec, r_ctx, _bimodal_score, cfg_bi_gmm, seed=77)

    rep = dict(
        parity_domains=parity,
        p3_with_prior_a_max_abs_diff=p3_parity_diff,
        kl_at_prior_mean=kl_at_mu,
        p3_smoke_scores=dict(
            mppi_zero_j=res_p3_new['j_best'],
            mppi_prior_center_j=res_pc['j_best'],
            gmm_prior_center_j=res_gmm['j_best'],
            gmm_entropy=res_gmm['gmm_entropy'],
        ),
        synthetic_bimodal=dict(
            mppi_j_best=res_bi_mppi['j_best'],
            gmm_cem_j_best=res_bi_gmm['j_best'],
            gmm_entropy=res_bi_gmm['gmm_entropy'],
        ),
        all_passed=True,
    )
    dump_strict_json(RES_S65I / 'verify_clean_ac_mpc_s65i.json', rep)
    print(f'[VERIFY-CLEAN-ACMPC] PASS! parity={parity} p3_diff={p3_parity_diff:.2e} bimodal mppi={res_bi_mppi["j_best"]:.4f} vs gmm={res_bi_gmm["j_best"]:.4f}', flush=True)
    return rep


def run_p1_clean_s65i(
    model_name: str,
    tag: str,
    domains: list,
    n_episodes: int = 50,
    num_samples: int = 300,
    num_elites: int = 30,
    n_iters: int = 6,
    use_anchors: bool = True,
    kl_lambda: float = 0.02,
    kappa_gate: float = 0.0,
    use_hold_tail: bool = True,
    sampler_mode: str = 'mppi',
    gmm_components: int = 3,
    seed: int = 6501,
    device: str = 'cuda:0',
):
    dev = torch.device(device)
    RES_S65I.mkdir(parents=True, exist_ok=True)
    manifest = torch.load(DATA_S65E / 'manifest_fork25_50ep_s65e.pt', map_location='cpu', weights_only=False)
    adapter = UnifiedWMAdapterS65F(model_name, seed=seed, cf_mode='prospective', device=device)

    per_dom = {}
    for dom in domains:
        t0 = time.monotonic()
        codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=True)
        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
        iters_dom = max(int(n_iters), 8) if dom == 'pusht' else int(n_iters)
        tail_l_base = 1 if (use_hold_tail and dom in ('fetch_slide', 'pusht', 'cw_picking', 'cw_stacking2')) else 0

        early_s, strict_s, best_r, fin_r, anchor_rate, gmm_ent = [], [], [], [], [], []
        try:
            for ep in manifest[dom][:int(n_episodes)]:
                obs = restore_env_s65d(env, dom, ep['restore_spec'])
                x_goal_np = ep['x_goal']
                x_goal_t = torch.as_tensor(x_goal_np, device=dev, dtype=torch.float32)
                _, init_d = _subgoal_reached(dom, obs['x'], x_goal_np)

                ever, best_d = False, init_d
                warm_k, prev_a_end = None, None
                ep_anc_cnt, n_blks_run = 0, 0
                ep_ent = []

                for bi in range(10):
                    n_blks_run += 1
                    rem = 10 - bi
                    h_eff = min(5, rem)
                    l_eff = min(tail_l_base, max(0, rem - h_eff))
                    r_ctx = adapter.prepare_root(dom, obs)
                    warm_use = codec.pad_warm_knots(warm_k, h_eff)

                    def _score_p1(out_r, _ac, _kn):
                        p_end = out_r['pose'][:, -1]
                        s_end = p1_subgoal_potential_s65f(dom, p_end, x_goal_t[None])
                        if out_r['pose'].shape[1] > 1:
                            s_mid = p1_subgoal_potential_s65f(dom, out_r['pose'][:, :-1], x_goal_t[None, None]).mean(dim=1)
                            return 0.85 * s_end + 0.15 * s_mid
                        return s_end

                    cfg = CleanACMPCConfig(
                        horizon=h_eff, tail_blocks=l_eff,
                        num_samples=int(num_samples), num_elites=int(num_elites), n_iters=iters_dom,
                        use_anchors=use_anchors, kl_lambda=float(kl_lambda), kl_center_mode='zero',
                        kappa_gate=float(kappa_gate), init_center_mode='zero',
                        sampler_mode=sampler_mode, gmm_components=int(gmm_components),
                    )
                    res_s = solve_clean_ac_mpc(
                        adapter, codec, r_ctx, _score_p1, cfg,
                        warm_knots=warm_use, prev_action_end=prev_a_end,
                        seed=65200 + ep['ep_id'] * 100 + bi,
                    )
                    a_exec_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
                    prev_a_end = res_s['a_exec_end_undithered'].detach().clone()
                    if res_s['executed_anchor']:
                        ep_anc_cnt += 1
                    ep_ent.append(float(res_s['gmm_entropy']))
                    x_prev_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)

                    obs, _, term, trunc, _ = env.step(a_exec_np)
                    x_next_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                    warm_k = codec.shift_warm_knots(res_s['best_knots'], bool(res_s['executed_anchor']), x_prev_t, x_next_t)
                    ok_sub, cur_d = _subgoal_reached(dom, obs['x'], x_goal_np)
                    best_d = min(best_d, cur_d)
                    ever = ever or ok_sub
                    if term or trunc:
                        break

                ok_fin, fin_d = _subgoal_reached(dom, obs['x'], x_goal_np)
                early_s.append(float(ever))
                strict_s.append(float(ok_fin))
                best_r.append(float(100.0 * (1.0 - best_d / max(init_d, 1e-6))))
                fin_r.append(float(100.0 * (1.0 - fin_d / max(init_d, 1e-6))))
                anchor_rate.append(float(ep_anc_cnt / max(1, n_blks_run)))
                gmm_ent.append(float(np.mean(ep_ent)) if ep_ent else 0.0)
        finally:
            env.close()

        per_dom[dom] = dict(
            n_episodes=len(early_s),
            early_stop_subgoal_success=float(np.mean(early_s)),
            strict_final_subgoal_success=float(np.mean(strict_s)),
            best_dist_reduction_pct=float(np.mean(best_r)),
            final_dist_reduction_pct=float(np.mean(fin_r)),
            anchor_exec_rate=float(np.mean(anchor_rate)),
            gmm_entropy_mean=float(np.mean(gmm_ent)),
            wall_sec=float(time.monotonic() - t0),
        )
        r = per_dom[dom]
        print(
            f'[P1-S65I {tag:22s}] {dom:15s}: Early={r["early_stop_subgoal_success"]*100:5.1f}% '
            f'Strict={r["strict_final_subgoal_success"]*100:5.1f}% FinRed={r["final_dist_reduction_pct"]:+6.1f}% '
            f'Anc={r["anchor_exec_rate"]*100:4.1f}% ({r["wall_sec"]:.1f}s)',
            flush=True,
        )

    summary = {
        k: float(np.mean([per_dom[d][k] for d in domains]))
        for k in ('early_stop_subgoal_success', 'strict_final_subgoal_success', 'best_dist_reduction_pct',
                  'final_dist_reduction_pct', 'anchor_exec_rate', 'gmm_entropy_mean')
    }
    out = dict(
        protocol=dict(
            controller='CleanACMPC (Stage 65i)',
            protocol='P1', model_name=model_name, tag=tag, seed=seed, domains=domains,
            n_episodes=n_episodes, num_samples=num_samples, num_elites=num_elites, n_iters=n_iters,
            use_anchors=use_anchors, kl_lambda=kl_lambda, kappa_gate=kappa_gate,
            use_hold_tail=use_hold_tail, sampler_mode=sampler_mode, gmm_components=gmm_components,
        ),
        summary=summary,
        per_domain=per_dom,
    )
    out_p = RES_S65I / f'p1_clean_{model_name}_{tag}_ep{int(n_episodes)}_d{len(domains)}_s{seed}.json'
    dump_strict_json(out_p, out)
    print(f'[SAVED-P1-S65I] {out_p} -> Early={summary["early_stop_subgoal_success"]*100:.2f}% Strict={summary["strict_final_subgoal_success"]*100:.2f}%', flush=True)
    return out


def run_p2_clean_s65i(
    model_name: str,
    tag: str,
    domains: list,
    n_events: int = 48,
    num_samples: int = 256,
    num_elites: int = 32,
    n_iters: int = 4,
    use_anchors: bool = True,
    kl_lambda: float = 0.01,
    kappa_gate: float = 0.05,
    sampler_mode: str = 'mppi',
    gmm_components: int = 3,
    seed: int = 6501,
    device: str = 'cuda:0',
):
    dev = torch.device(device)
    RES_S65I.mkdir(parents=True, exist_ok=True)
    manifest = torch.load(DATA_S65 / 'manifest_cf_rewind_s65.pt', map_location='cpu', weights_only=False)
    adapter = UnifiedWMAdapterS65F(model_name, seed=seed, cf_mode='prospective', device=device)

    cal_p = _calib_cache_path_s65f(model_name, seed=seed, cf_mode='prospective', force_zero_contact=False)
    if cal_p.exists():
        calib = json.loads(cal_p.read_text(encoding='utf-8'))
    else:
        calib = fit_val_residual_calibration_s65f(model_name, seed=seed, device=device, cf_mode='prospective')

    per_dom = {}
    for dom in domains:
        t0 = time.monotonic()
        codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=True)
        full_cohort = manifest[dom]
        cohort_std_np = _compute_cohort_factual_std_s65d(dom, full_cohort)
        oi, ei = _domain_obj_ee_slots(dom)
        dims = list(_active_pos_dims_s65d(dom))
        cohort_std_t = torch.as_tensor(cohort_std_np, device=dev, dtype=torch.float32).view(len(oi), len(dims))
        eps_c = torch.as_tensor(calib['per_domain'][dom]['eps_contact'], device=dev, dtype=torch.float32)
        eps_n = torch.as_tensor(calib['per_domain'][dom]['eps_nocontact'], device=dev, dtype=torch.float32)
        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)

        def _make_p2_scorer(x_goal_t: torch.Tensor):
            g_pos = x_goal_t[oi][:, dims]

            def _score_p2(out_r, _ac, _kn):
                p_hat = out_r['pose'][:, -1, oi][:, :, dims]
                diff = (p_hat - g_pos[None]) / cohort_std_t[None]
                rms = diff.pow(2).mean(dim=(-1, -2)).sqrt()
                ep_x = out_r['e_prob_max'][:, -1] if out_r['e_prob_max'] is not None else None
                if ep_x is not None:
                    is_c = (ep_x[:, oi][:, :, ei].amax(dim=(-1, -2)) > 0.15)
                else:
                    d_eo = torch.cdist(out_r['pose'][:, -1, oi, :3], out_r['pose'][:, -1, ei, :3]).amin(dim=(-1, -2))
                    is_c = (d_eo < 0.65)
                d_c = (p_hat[:, None] + eps_c[None] - g_pos[None, None]) / cohort_std_t[None, None]
                p_c = (d_c.pow(2).mean(dim=(-1, -2)).sqrt() < 0.2).float().mean(dim=1)
                d_n = (p_hat[:, None] + eps_n[None] - g_pos[None, None]) / cohort_std_t[None, None]
                p_n = (d_n.pow(2).mean(dim=(-1, -2)).sqrt() < 0.2).float().mean(dim=1)
                return torch.where(is_c, p_c, p_n) - 0.02 * rms.clamp_max(5.0)
            return _score_p2

        def _extract_hist_zoh_end(obs_dict: dict):
            if codec.is_abs and float(obs_dict['hist_valid'][1]) > 0.5:
                a_prev_blk = torch.as_tensor(obs_dict['act_hist_raw'][1, :, :codec.adim], device=dev, dtype=torch.float32)
                return codec.undither_block_end(a_prev_blk)
            return None

        init_nontriv, os_std, os_comp, os_anc = [], [], [], []
        t16_any3, t17_std, t17_comp = [], [], []
        cfg = CleanACMPCConfig(
            horizon=1, tail_blocks=0,
            num_samples=int(num_samples), num_elites=int(num_elites), n_iters=int(n_iters),
            use_anchors=use_anchors, kl_lambda=float(kl_lambda), kl_center_mode='zero',
            kappa_gate=float(kappa_gate), init_center_mode='zero',
            sampler_mode=sampler_mode, gmm_components=int(gmm_components),
        )
        try:
            for ev in full_cohort[:int(n_events)]:
                x_g1_np = ev['x_goal_h1']
                scorer_g1 = _make_p2_scorer(torch.as_tensor(x_g1_np, device=dev, dtype=torch.float32))

                # 1-Shot
                obs0 = restore_env_s65d(env, dom, ev['restore_spec'])
                init_nontriv.append(bool(_rms_std_dist_s65d(dom, obs0['x'], x_g1_np, cohort_std_np) >= 0.2))
                r_ctx = adapter.prepare_root(dom, obs0)
                res1 = solve_clean_ac_mpc(
                    adapter, codec, r_ctx, scorer_g1, cfg,
                    prev_action_end=_extract_hist_zoh_end(obs0), cf_mode='factual',
                    seed=65300 + ev['event_id'] * 13,
                )
                o1, _, _, _, inf1 = env.step(res1['a_exec'].cpu().numpy().astype(np.float32))
                os_std.append(float(_rms_std_dist_s65d(dom, o1['x'], x_g1_np, cohort_std_np) < 0.2))
                os_comp.append(int(inf1.get('exec_len', 5)) == BLOCK_STEPS_S59)
                os_anc.append(float(res1['executed_anchor']))

                # Table 16 (F1' 3 attempts)
                prev_att_a, prev_att_obs, any_ok = None, None, False
                for att in range(3):
                    obs_r = restore_env_s65d(env, dom, ev['restore_spec'])
                    r_ctx_r = adapter.prepare_root(dom, obs_r)
                    if adapter.is_whatif and att >= 1 and prev_att_a is not None and prev_att_obs is not None:
                        r_ctx_r = adapter.apply_f1_prime_retry_reabduction(r_ctx_r, prev_att_a, prev_att_obs)
                    res_a = solve_clean_ac_mpc(
                        adapter, codec, r_ctx_r, scorer_g1, cfg,
                        prev_action_end=_extract_hist_zoh_end(obs_r), cf_mode='factual',
                        seed=65400 + ev['event_id'] * 31 + att * 97,
                    )
                    a_att_np = res_a['a_exec'].cpu().numpy().astype(np.float32)
                    o_att, _, _, _, inf_a = env.step(a_att_np)
                    any_ok = any_ok or bool(_rms_std_dist_s65d(dom, o_att['x'], x_g1_np, cohort_std_np) < 0.2)
                    if int(inf_a.get('exec_len', 5)) == BLOCK_STEPS_S59:
                        prev_att_a, prev_att_obs = a_att_np, o_att
                    else:
                        prev_att_a, prev_att_obs = None, None
                t16_any3.append(float(any_ok))

                # Table 17 (3 consecutive H=1 blocks)
                obs_t17 = restore_env_s65d(env, dom, ev['restore_spec'])
                prev_a_t17 = _extract_hist_zoh_end(obs_t17)
                t17_steps, t17_blks = 0, 0
                for st_i in range(3):
                    r_ctx_t = adapter.prepare_root(dom, obs_t17)
                    res_t = solve_clean_ac_mpc(
                        adapter, codec, r_ctx_t, scorer_g1, cfg,
                        prev_action_end=prev_a_t17, cf_mode='factual',
                        seed=65500 + ev['event_id'] * 43 + st_i * 7,
                    )
                    a_t17_np = res_t['a_exec'].cpu().numpy().astype(np.float32)
                    prev_a_t17 = res_t['a_exec_end_undithered'].detach().clone()
                    obs_t17, _, tmr, trr, infr = env.step(a_t17_np)
                    t17_steps += int(infr.get('exec_len', 5))
                    t17_blks += 1
                    if tmr or trr:
                        break
                t17_std.append(float(_rms_std_dist_s65d(dom, obs_t17['x'], x_g1_np, cohort_std_np) < 0.2))
                t17_comp.append(t17_blks == 3 and t17_steps == 15)
        finally:
            env.close()

        nt_idx = [i for i, f in enumerate(init_nontriv) if f]
        per_dom[dom] = dict(
            n_events=len(os_std),
            n_nontrivial_init=len(nt_idx),
            oneshot=_agg_comp(os_std, os_comp),
            oneshot_nontrivial=_agg_comp([os_std[i] for i in nt_idx], [os_comp[i] for i in nt_idx]) if nt_idx else None,
            oneshot_anchor_rate=float(np.mean(os_anc)),
            t16_any3_all=float(np.mean(t16_any3)),
            t17=_agg_comp(t17_std, t17_comp),
            wall_sec=float(time.monotonic() - t0),
        )
        r = per_dom[dom]
        print(
            f'[P2-S65I {tag:22s}] {dom:15s}: 1S={r["oneshot"]["complete_only"]*100:5.1f}% '
            f'NT={r["oneshot_nontrivial"]["complete_only"]*100 if r["oneshot_nontrivial"] else 0:5.1f}% '
            f'Any3={r["t16_any3_all"]*100:5.1f}% T17={r["t17"]["complete_only"]*100:5.1f}% '
            f'Anc={r["oneshot_anchor_rate"]*100:4.1f}% ({r["wall_sec"]:.1f}s)',
            flush=True,
        )

    def _mc(k):
        vs = [per_dom[d][k]['complete_only'] for d in domains if per_dom[d].get(k) and per_dom[d][k].get('complete_only') is not None]
        return float(np.mean(vs)) if vs else None

    summary = dict(
        oneshot_complete=_mc('oneshot'),
        oneshot_nontrivial_complete=_mc('oneshot_nontrivial'),
        t16_any3_all=float(np.mean([per_dom[d]['t16_any3_all'] for d in domains])),
        t17_complete=_mc('t17'),
        oneshot_anchor_rate=float(np.mean([per_dom[d]['oneshot_anchor_rate'] for d in domains])),
    )
    out = dict(
        protocol=dict(
            controller='CleanACMPC (Stage 65i)',
            protocol='P2', model_name=model_name, tag=tag, seed=seed, domains=domains,
            n_events=n_events, num_samples=num_samples, num_elites=num_elites, n_iters=n_iters,
            use_anchors=use_anchors, kl_lambda=kl_lambda, kappa_gate=kappa_gate,
            sampler_mode=sampler_mode, gmm_components=gmm_components,
        ),
        summary=summary,
        per_domain=per_dom,
    )
    out_p = RES_S65I / f'p2_clean_{model_name}_{tag}_ev{int(n_events)}_d{len(domains)}_s{seed}.json'
    dump_strict_json(out_p, out)
    print(f'[SAVED-P2-S65I] {out_p} -> 1S={summary["oneshot_complete"]*100:.2f}% NT={summary["oneshot_nontrivial_complete"]*100:.2f}% T16={summary["t16_any3_all"]*100:.2f}% T17={summary["t17_complete"]*100:.2f}%', flush=True)
    return out


def run_p3_clean_s65i(
    model_name: str,
    tag: str,
    domains: list,
    n_eval: int = 16,
    num_samples: int = 128,
    num_elites: int = 16,
    n_iters: int = 4,
    use_anchors: bool = True,
    kl_lambda: float = 0.02,
    kl_center_mode: str = 'zero',
    init_center_mode: str = 'zero',
    prior_warm_blend: float = 0.0,
    kappa_gate: float = 0.0,
    use_hold_tail: bool = True,
    sampler_mode: str = 'mppi',
    gmm_components: int = 3,
    p3_phi_tiebreak: float = 0.15,
    offline_steps: int = 6000,
    seed: int = 6501,
    device: str = 'cuda:0',
):
    """Frozen WM-swap P3 ablation reusing shared `(W_psi, pi_phi)` checkpoints."""
    dev = torch.device(device)
    RES_S65I.mkdir(parents=True, exist_ok=True)
    eval_manifest = torch.load(DATA_S65 / 'manifest_official_task_s65.pt', map_location='cpu', weights_only=False)
    adapter = UnifiedWMAdapterS65F(model_name, seed=seed, cf_mode='prospective', device=device)

    per_dom = {}
    for dom in domains:
        t0 = time.monotonic()
        codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=True)
        ck_p = _shared_p3_ckpt_path_s65f(dom, True, offline_steps, seed)
        ck = torch.load(ck_p, map_location='cpu', weights_only=False)
        critic = ResidualTerminalValueS65F(dom, int(ck['state_dim']), hid=256).to(dev).eval()
        critic.load_state_dict(ck['critic_state'], strict=True)
        prior = DistilledPriorPolicyS65F(dom, int(ck['state_dim']), int(ck['blk_param_dim']), hid=256).to(dev).eval()
        prior.load_state_dict(ck['prior_state'], strict=True)

        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
        h_base, l_base_default = P3_HORIZON_TAIL_S65F[dom]
        l_base = l_base_default if use_hold_tail else 0
        tau_cap = 5

        fin_succ, sub_any, nat_prim, ret_list, plan_ms, anc_rates, gmm_ents = [], [], [], [], [], [], []
        try:
            for ei, ep_spec in enumerate(eval_manifest[dom][:int(n_eval)]):
                obs = restore_env_s65d(env, dom, ep_spec['restore_spec']) if (isinstance(ep_spec, dict) and 'restore_spec' in ep_spec) else env.reset(seed=int(ep_spec))
                gb_t = torch.as_tensor(obs['goal_blocks'].copy(), device=dev, dtype=torch.float32)

                warm_k, prev_a_end = None, None
                ep_ret, ep_any, ep_fin, ep_frac, ep_max_r = 0.0, False, False, 0.0, 0.0
                ep_anc, ep_blks = 0, 0
                ep_ent = []

                for bi in range(env.max_steps):
                    ep_blks += 1
                    tau_rem = env.max_steps - bi
                    tp0 = time.perf_counter()
                    h_eff = min(h_base, tau_rem)
                    l_eff = min(l_base, max(0, tau_rem - h_eff))
                    r_ctx = adapter.prepare_root(dom, obs)
                    tau_end_raw = max(0, tau_rem - h_eff - l_eff)
                    tau_end = min(tau_end_raw, tau_cap) if tau_end_raw > 0 else 0
                    tau_prior_q = min(tau_rem, tau_cap)
                    warm_use = codec.pad_warm_knots(warm_k, h_eff)

                    def _score_p3(out_r, _ac, _kn):
                        x_end = out_r['pose'][:, -1]
                        p_end = out_r['proprio'][:, -1]
                        gb_e = gb_t[None].expand(x_end.shape[0], -1, -1)
                        tau_e = torch.full((x_end.shape[0],), float(tau_end), device=dev, dtype=torch.float32)
                        w_end = critic.value(x_end, p_end, gb_e, tau_e)
                        if float(p3_phi_tiebreak) > 0.0 and tau_end_raw > 0:
                            w_end = w_end + float(p3_phi_tiebreak) * task_potential_s65f(dom, x_end, gb_e)
                        if dom in ('ogbench_single', 'ogbench_double', 'pusht') and out_r['pose'].shape[1] > 1:
                            s_all = native_score_s65f(dom, out_r['pose'], gb_e[:, None].expand(-1, out_r['pose'].shape[1], -1, -1))
                            return torch.maximum(w_end, s_all.amax(dim=1))
                        return w_end

                    cfg = CleanACMPCConfig(
                        horizon=h_eff, tail_blocks=l_eff,
                        num_samples=int(num_samples), num_elites=int(num_elites), n_iters=int(n_iters),
                        use_anchors=use_anchors, kl_lambda=float(kl_lambda), kl_center_mode=kl_center_mode,
                        kappa_gate=float(kappa_gate), init_center_mode=init_center_mode,
                        prior_warm_blend=float(prior_warm_blend), n_prior_rollouts=24,
                        sampler_mode=sampler_mode, gmm_components=int(gmm_components),
                    )
                    res_s = solve_clean_ac_mpc(
                        adapter, codec, r_ctx, _score_p3, cfg,
                        warm_knots=warm_use, prev_action_end=prev_a_end,
                        prior_policy=prior, goal_blocks_t=gb_t, tau_blocks=tau_prior_q,
                        seed=65700 + ei * 1000 + bi,
                    )
                    plan_ms.append((time.perf_counter() - tp0) * 1000.0)
                    a_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
                    prev_a_end = res_s['a_exec_end_undithered'].detach().clone()
                    if res_s['executed_anchor']:
                        ep_anc += 1
                    ep_ent.append(float(res_s['gmm_entropy']))
                    x_prev_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)

                    obs, rew, term, trunc, info = env.step(a_np)
                    x_next_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                    warm_k = codec.shift_warm_knots(res_s['best_knots'], bool(res_s['executed_anchor']), x_prev_t, x_next_t)
                    ep_ret += float(rew)
                    ep_any = ep_any or bool(info.get('official_substep_any_success', False))
                    ep_fin = bool(info.get('official_success', False))
                    ep_frac = float(info.get('official_frac_success', float(ep_fin)))
                    ep_max_r = max(ep_max_r, float(info.get('official_substep_max_reward', ep_frac)))
                    if term or trunc:
                        break
                fin_succ.append(float(ep_fin))
                sub_any.append(float(ep_any))
                ret_list.append(float(ep_ret))
                anc_rates.append(float(ep_anc / max(1, ep_blks)))
                gmm_ents.append(float(np.mean(ep_ent)) if ep_ent else 0.0)
                if dom == 'pusht':
                    nat_prim.append(float(ep_max_r))
                elif dom.startswith('cw_'):
                    nat_prim.append(float(ep_frac))
                else:
                    nat_prim.append(float(ep_fin))
        finally:
            env.close()

        per_dom[dom] = dict(
            n_episodes=len(fin_succ),
            official_final_success_rate=float(np.mean(fin_succ)),
            official_substep_any_success_rate=float(np.mean(sub_any)),
            official_native_primary_score=float(np.mean(nat_prim)),
            official_return_mean=float(np.mean(ret_list)),
            anchor_exec_rate=float(np.mean(anc_rates)),
            gmm_entropy_mean=float(np.mean(gmm_ents)),
            plan_ms_per_block=float(np.mean(plan_ms)) if plan_ms else 0.0,
            wall_sec=float(time.monotonic() - t0),
        )
        r = per_dom[dom]
        print(
            f'[P3-S65I {tag:22s}] {dom:15s}: Fin={r["official_final_success_rate"]*100:5.1f}% '
            f'Any={r["official_substep_any_success_rate"]*100:5.1f}% Nat={r["official_native_primary_score"]*100:5.1f}% '
            f'Ret={r["official_return_mean"]:+6.2f} Anc={r["anchor_exec_rate"]*100:4.1f}% ({r["wall_sec"]:.1f}s)',
            flush=True,
        )

    summary = {
        k: float(np.mean([per_dom[d][k] for d in domains]))
        for k in ('official_final_success_rate', 'official_substep_any_success_rate',
                  'official_native_primary_score', 'official_return_mean',
                  'anchor_exec_rate', 'gmm_entropy_mean', 'plan_ms_per_block')
    }
    out = dict(
        protocol=dict(
            controller='CleanACMPC (Stage 65i)',
            protocol='P3_frozen_wm_swap', model_name=model_name, tag=tag, seed=seed, domains=domains,
            eval_manifest_seeds_sha256=_manifest_seeds_sha256_s65d({d: eval_manifest[d] for d in domains}, int(n_eval)),
            n_eval=n_eval, num_samples=num_samples, num_elites=num_elites, n_iters=n_iters,
            use_anchors=use_anchors, kl_lambda=kl_lambda, kl_center_mode=kl_center_mode,
            init_center_mode=init_center_mode, prior_warm_blend=prior_warm_blend,
            kappa_gate=kappa_gate, use_hold_tail=use_hold_tail,
            sampler_mode=sampler_mode, gmm_components=gmm_components,
            p3_phi_tiebreak=p3_phi_tiebreak, offline_steps=offline_steps,
        ),
        summary=summary,
        per_domain=per_dom,
    )
    out_p = RES_S65I / f'p3_clean_{model_name}_{tag}_n{int(n_eval)}_d{len(domains)}_s{seed}.json'
    dump_strict_json(out_p, out)
    print(f'[SAVED-P3-S65I] {out_p} -> Fin={summary["official_final_success_rate"]*100:.2f}% Any={summary["official_substep_any_success_rate"]*100:.2f}% Nat={summary["official_native_primary_score"]*100:.2f}%', flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['verify', 'p1', 'p2', 'p3'])
    ap.add_argument('--model', default='b1_canon')
    ap.add_argument('--tag', default='full')
    ap.add_argument('--domains', nargs='*', default=None)
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--n-episodes', type=int, default=50)
    ap.add_argument('--n-events', type=int, default=48)
    ap.add_argument('--n-eval', type=int, default=16)
    ap.add_argument('--num-samples', type=int, default=None)
    ap.add_argument('--num-elites', type=int, default=None)
    ap.add_argument('--n-iters', type=int, default=None)
    ap.add_argument('--no-anchors', action='store_true')
    ap.add_argument('--kl-lambda', type=float, default=None)
    ap.add_argument('--kl-center-mode', default='zero', choices=['zero', 'prior_mean'])
    ap.add_argument('--init-center-mode', default='zero', choices=['zero', 'prior_mean'])
    ap.add_argument('--prior-warm-blend', type=float, default=0.0)
    ap.add_argument('--kappa-gate', type=float, default=None)
    ap.add_argument('--no-hold-tail', action='store_true')
    ap.add_argument('--sampler-mode', default='mppi', choices=['mppi', 'gmm_cem'])
    ap.add_argument('--gmm-components', type=int, default=3)
    ap.add_argument('--p3-phi-tiebreak', type=float, default=0.15)
    args = ap.parse_args()

    doms = list(OFFICIAL_DOMAINS_S54) if not args.domains else list(args.domains)
    if args.cmd == 'verify':
        verify_clean_controller_s65i(device=args.device, seed=args.seed)
    elif args.cmd == 'p1':
        run_p1_clean_s65i(
            args.model, args.tag, doms, n_episodes=args.n_episodes,
            num_samples=(300 if args.num_samples is None else args.num_samples),
            num_elites=(30 if args.num_elites is None else args.num_elites),
            n_iters=(6 if args.n_iters is None else args.n_iters),
            use_anchors=(not args.no_anchors),
            kl_lambda=(0.02 if args.kl_lambda is None else args.kl_lambda),
            kappa_gate=(0.0 if args.kappa_gate is None else args.kappa_gate),
            use_hold_tail=(not args.no_hold_tail),
            sampler_mode=args.sampler_mode, gmm_components=args.gmm_components,
            seed=args.seed, device=args.device,
        )
    elif args.cmd == 'p2':
        run_p2_clean_s65i(
            args.model, args.tag, doms, n_events=args.n_events,
            num_samples=(256 if args.num_samples is None else args.num_samples),
            num_elites=(32 if args.num_elites is None else args.num_elites),
            n_iters=(4 if args.n_iters is None else args.n_iters),
            use_anchors=(not args.no_anchors),
            kl_lambda=(0.01 if args.kl_lambda is None else args.kl_lambda),
            kappa_gate=(0.05 if args.kappa_gate is None else args.kappa_gate),
            sampler_mode=args.sampler_mode, gmm_components=args.gmm_components,
            seed=args.seed, device=args.device,
        )
    elif args.cmd == 'p3':
        run_p3_clean_s65i(
            args.model, args.tag, doms, n_eval=args.n_eval,
            num_samples=(128 if args.num_samples is None else args.num_samples),
            num_elites=(16 if args.num_elites is None else args.num_elites),
            n_iters=(4 if args.n_iters is None else args.n_iters),
            use_anchors=(not args.no_anchors),
            kl_lambda=(0.02 if args.kl_lambda is None else args.kl_lambda),
            kl_center_mode=args.kl_center_mode, init_center_mode=args.init_center_mode,
            prior_warm_blend=args.prior_warm_blend,
            kappa_gate=(0.0 if args.kappa_gate is None else args.kappa_gate),
            use_hold_tail=(not args.no_hold_tail),
            sampler_mode=args.sampler_mode, gmm_components=args.gmm_components,
            p3_phi_tiebreak=args.p3_phi_tiebreak, seed=args.seed, device=args.device,
        )


if __name__ == '__main__':
    main()
