"""Stage 56 End-to-End Automated Verification Suite (Action Blocks, Alg. S2 Gradients, Single-Factor Diff, Rewards, Latency).

Checks every critical invariant BEFORE full multi-GPU training:
  1. Primary-source action-block spec JSON generated (`results/stage56/action_block_spec_s56.json`).
  2. True sequential multi-action execution check on `OfficialEnvS56` (`pusht` m=10 & `ogbench_single` m=25):
       - Non-constant 5-step block `[a_0, ..., a_4]` yields a DISTINCT state vs repeating `a_0` 5 times,
       - Stepping `OfficialEnvS56` with `[a_0..a_4]` matches stepping native `env.step` 5 times sequentially (<1e-5)!
  3. Dataset `data/stage56/` integrity & Fork-JEPA Table S4 isotropic full-rank check:
       - `pusht` (`m=10`) and `ogbench_single/double` (`m=25`) fork differences `(k=1, k=2)` at `h=0` have
         FULL RANK (`10`, `25`, `25`) and `lambda_min / mean >= 60%`!
       - All 5 `frameskip=1` domains match `data/stage54/` losslessly (`max_abs_diff == 0.0`)!
  4. Exact `arXiv:2611.28350` Alg. S2 gradient-flow matrix on `PaperAlignedJEPAS56` (45D action blocks, 2 warmup steps):
       - ONLY `dh` target detached (`0.0`); `h_ctx`, `L_pred`, `L_look` retain gradients; `L_look` ignores `k=2`;
         zero probe params; exact `OfficialLeWMSIGReg` parity (`abs_diff == 0.0`).
  5. Zero dead parameters (`none_grad == 0, zero_grad == 0`) on ALL 5 trainable Stage 56 models + exact
     single-factor diff check between `whatif_v6_full` and `ab_no_exo` (ONLY `neural_exo_*` keys differ!).
  6. Exact `WhatIf-v6` chronological substep sensitivity check:
       - Perturbing ONLY substep `s=3` (`a_3`) in a `PushT` (`F=5`) block changes predictions (`diff > 1e-5`),
       - Perturbing unused substep `s=3` in a `Fetch` (`F=1`) block yields `diff == 0.0`!
  7. Pointwise official reward checks on `data/stage56/` (6a dense 30,720 transitions MAE/MaxAbsErr <= 1e-4,
     6b OGBench static frameskip-5 diagnostic, 7 live `OfficialEnvS56` sparse `{0, 1}` early termination,
     8 OGBench planner strictly sparse zero-proxy).
  8. Stage 56 CEM block dimensions (`PushT m=10, OGBench m=25, Fetch m=4, CW m=9`), paper budget, AND
     pre-training same-GPU `bs=1` latency speedup check (`PureNeuralSCMWhatIfV6S56` vs Stage 54 `PureNeuralSCMWhatIfV6S54`)!
"""
import json
import time

import numpy as np
import torch

from whatif.stage54.collect_official_s54 import DATA_S54
from whatif.stage54.whatif_v6_s54 import PureNeuralSCMWhatIfV6S54
from whatif.stage55.fork_jepa_s55 import OfficialLeWMSIGReg
from whatif.stage55.official_rewards_s55 import (
    OfficialEnvS55,
    official_simulator_reward_s55_torch,
)
from whatif.stage55.planner_s55 import (
    PaperAlignedOfficialCEMS55,
    Stage55UnifiedAdapter,
    paper_cem_iters_for_domain,
)
from whatif.stage56.action_block_spec_s56 import save_action_block_spec_s56
from whatif.stage56.collect_official_s56 import DATA_S56
from whatif.stage56.fork_jepa_s56 import PaperAlignedJEPAS56, compute_paper_aligned_jepa_loss_s56
from whatif.stage56.official_envs_s56 import (
    OFFICIAL_DOMAINS_S54,
    OFFICIAL_SPEC_S54,
    OfficialEnvS56,
    block_act_dim,
    official_obs_to_entities_torch,
)
from whatif.stage56.planner_s56 import PaperAlignedBlockCEMS56, Stage56UnifiedAdapter
from whatif.stage56.train_and_eval_s56 import (
    JEPA_REGISTRY_S56,
    OUT_S56,
    WHATIF_REGISTRY_S56,
    build_jepa_s56,
    build_whatif_s56,
)
from whatif.stage56.whatif_v6_s56 import PureNeuralSCMWhatIfV6S56, compute_whatif_s56_loss


def _check_sequential_execution():
    out = {}
    for dom in ('pusht', 'ogbench_single'):
        f_st = int(OFFICIAL_SPEC_S54[dom]['frameskip'])
        adim = int(OFFICIAL_SPEC_S54[dom]['act_dim'])
        rng = np.random.default_rng(5600 + adim)
        a_seq = rng.uniform(-0.85, 0.85, size=(f_st, adim)).astype(np.float32)
        a_rep = np.repeat(a_seq[0:1], f_st, axis=0)

        e1 = OfficialEnvS56(dom)
        e2 = OfficialEnvS56(dom)
        try:
            e1.reset(seed=777)
            e2.reset(seed=777)
            o_seq, r_seq, _, _, _ = e1.step(a_seq)
            o_rep, r_rep, _, _, _ = e2.step(a_rep)
            diff_vs_rep = float(np.max(np.abs(o_seq['official_obs'] - o_rep['official_obs'])))

            # Compare against 5 explicit 1-step calls using frameskip=1 env!
            e_ref = OfficialEnvS56(dom, frameskip=1)
            try:
                e_ref.reset(seed=777)
                tot_r_ref = 0.0
                for si in range(f_st):
                    o_ref, r_i, tm, tr, _ = e_ref.step(a_seq[si:si + 1])
                    tot_r_ref += float(r_i)
                    if tm or tr:
                        break
                obs_len = len(o_seq['official_obs']) // 2 if dom.startswith('ogbench_') else len(o_seq['official_obs'])
                err_vs_5x1 = float(np.max(np.abs(o_seq['official_obs'][:obs_len] - o_ref['official_obs'][:obs_len])))
                rew_ref = float(r_i) if dom == 'pusht' else float(tot_r_ref)
                rew_err = abs(float(r_seq) - rew_ref)
            finally:
                e_ref.close()
        finally:
            e1.close(); e2.close()

        out[dom] = dict(
            frameskip=f_st, native_act_dim=adim, block_act_dim=f_st * adim,
            max_obs_diff_vs_single_repeat=round(diff_vs_rep, 6),
            max_obs_err_vs_5x1_native_steps=round(err_vs_5x1, 7),
            rew_err_vs_5x1=round(rew_err, 7),
            pass_check=(diff_vs_rep > 1e-3 and err_vs_5x1 < 1e-5 and rew_err < 1e-5),
        )
    # Verify strict multi-action-block enforcement: passing legacy 1D single action (d_a,) MUST raise ValueError!
    strict_reject = {}
    for dom in ('pusht', 'ogbench_single'):
        e_chk = OfficialEnvS56(dom)
        try:
            e_chk.reset(seed=777)
            adim = int(OFFICIAL_SPEC_S54[dom]['act_dim'])
            raised = False
            try:
                e_chk.step(np.zeros((adim,), dtype=np.float32))
            except ValueError:
                raised = True
            strict_reject[dom] = raised
        finally:
            e_chk.close()
        out[dom]['rejects_legacy_single_action'] = bool(strict_reject[dom])
        out[dom]['pass_check'] = bool(out[dom]['pass_check'] and strict_reject[dom])
    return out


def _check_dataset_coverage():
    out = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d56 = torch.load(DATA_S56 / f'{dom}_train.pt', map_location='cpu', weights_only=False)
        f_st = int(OFFICIAL_SPEC_S54[dom]['frameskip'])
        adim = int(OFFICIAL_SPEC_S54[dom]['act_dim'])
        m = f_st * adim
        shape_ok = (tuple(d56['a_raw_seq'].shape[1:]) == (4, 5, 5, 9))
        if f_st == 1:
            d54 = torch.load(DATA_S54 / f'{dom}_train.pt', map_location='cpu', weights_only=False)
            lossless_err = float((d56['a_raw_seq'][:, :, :, 0, :] - d54['a_raw_seq']).abs().max().item())
            obs_err = float((d56['obs_fut'] - d54['obs_fut']).abs().max().item())
            out[dom] = dict(
                frameskip=1, block_act_dim=m, shape_ok=shape_ok,
                lossless_vs_s54_act_err=lossless_err, lossless_vs_s54_obs_err=obs_err,
                pass_check=(shape_ok and lossless_err == 0.0 and obs_err == 0.0),
            )
        else:
            delta = (d56['a_raw_seq'][:, 1, 0, :f_st, :adim] - d56['a_raw_seq'][:, 2, 0, :f_st, :adim]).reshape(len(d56['domain_id']), m).double()
            eigvals = torch.linalg.eigvalsh(delta.T @ delta)
            rank = int((eigvals > 1e-6).sum().item())
            lmin_ratio = float(eigvals.min().item() / max(eigvals.mean().item(), 1e-8))
            # Check logged actions vary across substeps (not constant repeat!)
            sub_var = float(d56['a_raw_seq'][:, 1, :, :f_st, :adim].std(dim=2).mean().item())
            out[dom] = dict(
                frameskip=f_st, block_act_dim=m, shape_ok=shape_ok,
                fork_delta_rank=rank, expected_full_rank=m,
                fork_eig_min_over_mean_pct=round(100.0 * lmin_ratio, 2),
                logged_within_block_std=round(sub_var, 4),
                pass_check=(shape_ok and rank == m and lmin_ratio >= 0.60 and sub_var > 0.05),
            )
    return out


def _check_jepa_alg_s2_and_zero_dead(dev):
    # Build tiny multi-domain synthetic batch from real data/stage56/
    chunks = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = torch.load(DATA_S56 / f'{dom}_val.pt', map_location='cpu', weights_only=False)
        for k, v in d.items():
            if torch.is_tensor(v):
                chunks.setdefault(k, []).append(v[:4].to(dev))
    batch = {k: torch.cat(vs, dim=0) for k, vs in chunks.items()}
    sigreg = OfficialLeWMSIGReg(knots=17, num_proj=1024).to(dev)

    # 1. Exact Alg. S2 gradient-flow check on PaperAlignedJEPAS56 (after 2 warmup steps!)
    torch.manual_seed(56)
    m_fk = build_jepa_s56('fork_jepa_s56', dev)
    opt = torch.optim.AdamW(m_fk.parameters(), lr=3e-4, weight_decay=1e-3)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = compute_paper_aligned_jepa_loss_s56(m_fk, sigreg, batch, use_fork=True, lam_sig=0.09, lam_fork=0.01, lam_look=1.0)
        loss.backward(); opt.step()

    b_sz = batch['obs_hist'].size(0)
    obs_h = batch['obs_hist'].detach().clone().requires_grad_(True)
    obs_f = batch['obs_fut'].detach().clone().requires_grad_(True)
    b_g = dict(batch, obs_hist=obs_h, obs_fut=obs_f)

    def _gn(term, target_t):
        g = torch.autograd.grad(term, target_t, retain_graph=True, allow_unused=True)[0]
        return 0.0 if g is None else float(g.abs().max().item())

    _, parts = compute_paper_aligned_jepa_loss_s56(m_fk, sigreg, b_g, use_fork=True, lam_sig=0.09, lam_fork=0.01, lam_look=1.0, return_parts=True)
    grad_flow = dict(
        l_fork_grad_obs_fut_all=_gn(parts['l_fork'], obs_f),
        l_fork_grad_obs_hist=_gn(parts['l_fork'], obs_h),
        l_pred_grad_obs_fut=_gn(parts['l_pred'], obs_f),
        l_look_grad_obs_hist=_gn(parts['l_look'], obs_h),
        l_look_grad_obs_fut_k1=float(torch.autograd.grad(parts['l_look'], obs_f, retain_graph=True)[0][:, 1].abs().max().item()),
        l_look_grad_obs_fut_k2=float(torch.autograd.grad(parts['l_look'], obs_f, retain_graph=True)[0][:, 2].abs().max().item()),
        zero_probe_params=all('readout' not in k and 'decoder' not in k for k, _ in m_fk.named_parameters()),
    )
    grad_flow['pass_check'] = (
        grad_flow['l_fork_grad_obs_fut_all'] == 0.0
        and grad_flow['l_fork_grad_obs_hist'] > 0.0
        and grad_flow['l_pred_grad_obs_fut'] > 0.0
        and grad_flow['l_look_grad_obs_hist'] > 0.0
        and grad_flow['l_look_grad_obs_fut_k1'] > 0.0
        and grad_flow['l_look_grad_obs_fut_k2'] == 0.0
        and grad_flow['zero_probe_params']
    )

    # 2. Zero dead params on ALL 5 trainable Stage 56 models!
    dead_check = {}
    for tag, cfg in JEPA_REGISTRY_S56.items():
        m = build_jepa_s56(tag, dev)
        opt_j = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-3)
        for _ in range(2):
            opt_j.zero_grad(set_to_none=True)
            l = compute_paper_aligned_jepa_loss_s56(m, sigreg, batch, use_fork=cfg['use_fork'], lam_sig=cfg['lam_sig'], lam_fork=cfg['lam_fork'], lam_look=cfg['lam_look'])
            l.backward(); opt_j.step()
        opt_j.zero_grad(set_to_none=True)
        l = compute_paper_aligned_jepa_loss_s56(m, sigreg, batch, use_fork=cfg['use_fork'], lam_sig=cfg['lam_sig'], lam_fork=cfg['lam_fork'], lam_look=cfg['lam_look'])
        l.backward()
        none_g = [k for k, p in m.named_parameters() if p.grad is None]
        zero_g = [k for k, p in m.named_parameters() if p.grad is not None and float(p.grad.abs().max().item()) == 0.0]
        dead_check[tag] = dict(
            n_params=sum(p.numel() for p in m.parameters()),
            none_grad=len(none_g), zero_grad=len(zero_g),
            pass_check=(len(none_g) == 0 and len(zero_g) == 0),
        )

    dom_scales = torch.ones(len(OFFICIAL_DOMAINS_S54), device=dev)
    for tag in WHATIF_REGISTRY_S56:
        m = build_whatif_s56(tag, dev)
        m.train()
        opt_w = torch.optim.AdamW(m.parameters(), lr=5e-4)
        opt_w.zero_grad(set_to_none=True)
        sc = dom_scales[batch['domain_id']]
        l0 = compute_whatif_s56_loss(m, batch, step=0, warmup=10, scales_b=sc)
        l1 = compute_whatif_s56_loss(m, batch, step=1, warmup=10, scales_b=sc)
        (0.5 * l0 + 0.5 * l1).backward()
        none_g = [k for k, p in m.named_parameters() if p.grad is None]
        zero_g = [k for k, p in m.named_parameters() if p.grad is not None and float(p.grad.abs().max().item()) == 0.0]
        dead_check[tag] = dict(
            n_params=sum(p.numel() for p in m.parameters()),
            none_grad=len(none_g), zero_grad=len(zero_g),
            pass_check=(len(none_g) == 0 and len(zero_g) == 0),
        )

    # 3. Single-factor diff check: full vs ab_no_exo ONLY differs in `neural_exo_*`
    mf = build_whatif_s56('whatif_v6_full', dev)
    mn = build_whatif_s56('ab_no_exo', dev)
    only_f = sorted(set(mf.state_dict().keys()) - set(mn.state_dict().keys()))
    only_n = sorted(set(mn.state_dict().keys()) - set(mf.state_dict().keys()))
    exo_diff = dict(
        only_in_full=only_f, only_in_no_exo=only_n,
        pass_check=(all(k.startswith('neural_exo_') for k in only_f) and len(only_n) == 0),
    )

    # 4. WhatIf substep sensitivity check (substep s=3 affects PushT F=5, does NOT affect Fetch F=1!)
    mf.eval()
    sub_sens = {}
    with torch.no_grad():
        for dom in ('pusht', 'fetch_push'):
            d = torch.load(DATA_S56 / f'{dom}_val.pt', map_location='cpu', weights_only=False)
            b1 = {k: v[:4].to(dev) for k, v in d.items() if torch.is_tensor(v)}
            o1 = mf.forward_multistep(b1, exo_weight=1.0, return_inv=False)['pose']
            b2 = {k: v.clone() if torch.is_tensor(v) else v for k, v in b1.items()}
            # Perturb ONLY substep index 3 (`s=3`) in node action block!
            b2['a_node_seq'][:, :, :, 3, :, 1:] = b2['a_node_seq'][:, :, :, 3, :, 1:] + 0.5
            b2['a_node_seq'][:, :, :, 3, :, 0] = 1.0
            o2 = mf.forward_multistep(b2, exo_weight=1.0, return_inv=False)['pose']
            diff_pose = float((o1 - o2).abs().max().item())
            sub_sens[dom] = dict(
                frameskip=int(OFFICIAL_SPEC_S54[dom]['frameskip']),
                substep3_pose_max_diff=round(diff_pose, 6),
                pass_check=(diff_pose > 1e-4 if dom == 'pusht' else diff_pose == 0.0),
            )

    return dict(grad_flow=grad_flow, zero_dead_params=dead_check, exo_single_factor=exo_diff, substep_sensitivity=sub_sens)


def _check_rewards_and_ogb_sparse(dev):
    dense_errs = {}
    for dom in OFFICIAL_DOMAINS_S54:
        if dom.startswith('ogbench_'):
            continue
        d = torch.load(DATA_S56 / f'{dom}_val.pt', map_location='cpu', weights_only=False)
        x_cur = d['ent_fut'].float()
        x_prev = torch.cat([d['ent_hist'][:, 2:3].unsqueeze(1).expand(-1, 4, 1, -1, -1), x_cur[:, :, :-1]], dim=2)
        o_cur = d['obs_fut'].float()
        o_prev = torch.cat([d['obs_hist'][:, 2:3].unsqueeze(1).expand(-1, 4, 1, -1), o_cur[:, :, :-1]], dim=2)
        g_b = d['goal_blocks'].float()[:, None, None].expand(-1, 4, 5, -1, -1)
        r_hat = official_simulator_reward_s55_torch(dom, x_prev, x_cur, g_b, prev_obs=o_prev, cur_obs=o_cur)
        diff = (r_hat - d['rew_fut'].float()).abs()
        dense_errs[dom] = dict(
            mae=round(float(diff.mean().item()), 6),
            max_abs_err=round(float(diff.max().item()), 6),
            pass_check=(float(diff.max().item()) <= 1e-4),
        )

    # Check live OGBench sparse {0, 1} & zero-proxy planner score (note OGBench entity scale = 10.0 -> 1.0 unit = 10cm!)
    pl_ogb = PaperAlignedBlockCEMS56('ogbench_single', device=dev)
    x_dummy = torch.zeros((4, 5, 6, 14), device=dev)
    x_dummy[:, :, 1, :3] = torch.tensor([1.0, 0.0, 0.2], device=dev)   # 10cm away (>4cm) -> MUST score EXACTLY 0.0!
    g_dummy = torch.zeros((4, 2, 9), device=dev)
    g_dummy[:, 0, :3] = torch.tensor([0.0, 0.0, 0.2], device=dev)
    sc_far = pl_ogb._score_traj_official(x_dummy[:, 0], x_dummy, g_dummy)
    x_near = x_dummy.clone()
    x_near[:, :, 1, :3] = torch.tensor([0.1, 0.0, 0.2], device=dev)    # 1cm away (<=4cm) -> MUST score > 0!
    sc_near = pl_ogb._score_traj_official(x_near[:, 0], x_near, g_dummy)

    # Live OfficialEnvS56 OGBench early-termination semantics check:
    # When cube is placed at goal inside a frameskip=5 block, OfficialEnvS56 breaks immediately on term=True
    # and returns exact sparse reward 1.0 (NOT 5.0!). Note that block-level world models score endpoint
    # state o_{t+5}, which matches {0,1} endpoint semantics (cannot score an earlier substep that later leaves).
    e_ogb = OfficialEnvS56('ogbench_single')
    try:
        o_ogb = e_ogb.reset(seed=101)
        uw = e_ogb._env.unwrapped
        g_xyz = uw.cur_task_info['goal_xyzs'][0]
        qpos = uw.data.qpos.copy()
        qvel = uw.data.qvel.copy()
        # Cube qpos is the last 7 dims (xyz + wxyz) in cube-single-play-v0
        qpos[-7:-4] = g_xyz
        qvel[:] = 0.0
        uw.set_state(qpos, qvel)
        _, r_term, term_f, _, inf_t = e_ogb.step(np.zeros((5, 5), dtype=np.float32))
        live_term_ok = (abs(float(r_term) - 1.0) < 1e-6 and bool(term_f) and abs(float(inf_t['official_success']) - 1.0) < 1e-6)
    finally:
        e_ogb.close()

    ogb_check = dict(
        far_10cm_score=round(float(sc_far.max().item()), 6),
        near_1cm_score=round(float(sc_near.min().item()), 6),
        live_env_early_term_reward=round(float(r_term), 6),
        live_env_early_term_flag=bool(term_f),
        aggregation_boundary='Live OfficialEnvS56 breaks on first term=True substep (reward in {0,1}); block-level world models (WhatIf & JEPA) predict block-endpoint o_{t+5} and score exact official sparse endpoint {0,1} reward.',
        strictly_sparse_zero_proxy=(float(sc_far.abs().max().item()) == 0.0 and float(sc_near.min().item()) > 4.0 and live_term_ok),
    )
    return dict(dense_6dom_pointwise=dense_errs, ogbench_sparse_planner=ogb_check)


def _check_cem_dims_and_latency_speedup(dev):
    dims = {}
    for dom in OFFICIAL_DOMAINS_S54:
        pl = PaperAlignedBlockCEMS56(dom, device=dev)
        dims[dom] = dict(
            frameskip=pl.frameskip, native_act_dim=pl.native_act_dim, block_act_dim=pl.block_dim,
            num_samples=pl.num_samples, num_elites=pl.num_elites, num_iters=pl.num_iters,
            init_std=pl.init_std,
        )
    dims_ok = (
        dims['pusht']['block_act_dim'] == 10 and dims['pusht']['num_iters'] == 30
        and dims['ogbench_single']['block_act_dim'] == 25 and dims['ogbench_single']['num_iters'] == 10
        and dims['ogbench_double']['block_act_dim'] == 25 and dims['ogbench_double']['num_iters'] == 10
        and dims['fetch_push']['block_act_dim'] == 4 and dims['cw_pushing']['block_act_dim'] == 9
    )

    # Pre-training exact bs=1 latency speedup check: PureNeuralSCMWhatIfV6S56 vs Stage 54 PureNeuralSCMWhatIfV6S54
    m56 = PureNeuralSCMWhatIfV6S56(exo_mode='neural', n_substeps=5).to(dev).eval()
    m54 = PureNeuralSCMWhatIfV6S54(exo_mode='neural', n_substeps=8).to(dev).eval()
    ad56 = Stage56UnifiedAdapter('whatif_v6_full', m56, device=dev, chunk_size=2400)
    ad54 = Stage55UnifiedAdapter('whatif_v6_full', m54, device=dev, chunk_size=2400)

    e56 = OfficialEnvS56('cw_pushing'); e55 = OfficialEnvS55('cw_pushing')
    try:
        o56 = e56.reset(seed=101); o55 = e55.reset(seed=101)
    finally:
        e56.close(); e55.close()

    pl56 = PaperAlignedBlockCEMS56('cw_pushing', horizon=5, num_samples=300, num_elites=30, num_iters=10, device=dev)
    pl55 = PaperAlignedOfficialCEMS55('cw_pushing', horizon=5, num_samples=300, num_elites=30, num_iters=10, device=dev)

    def _time_it(ad, pl, obs):
        ad.reset_memory(); pl.reset(); _ = pl.plan(ad, obs, seed=7)
        ts = []
        for r in range(3):
            ad.reset_memory(); pl.reset()
            if dev.type == 'cuda':
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            _ = pl.plan(ad, obs, seed=7 + r)
            if dev.type == 'cuda':
                torch.cuda.synchronize(dev)
            ts.append((time.perf_counter() - t0) * 1000.0)
        return round(float(np.mean(ts)), 2)

    ms56 = _time_it(ad56, pl56, o56)
    ms54 = _time_it(ad54, pl55, o55)
    speedup = round(float(ms54 / max(ms56, 1e-6)), 3)

    # Also test end-to-end single-step planning on PushT (m=10) & OGBench (m=25) with H=1 edge case!
    e_pt = OfficialEnvS56('pusht')
    try:
        o_pt = e_pt.reset(seed=101)
        o_pt_h1 = dict(o_pt, step_count=o_pt['max_steps'] - 1)
        pl_pt = PaperAlignedBlockCEMS56('pusht', num_samples=60, num_elites=10, num_iters=2, device=dev)
        a_pt = pl_pt.plan(ad56, o_pt_h1, seed=1)
        assert a_pt.shape == (5, 2), f'Bad PushT block shape {a_pt.shape}'
    finally:
        e_pt.close()

    e_fp = OfficialEnvS56('fetch_push')
    try:
        o_fp = e_fp.reset(seed=101)
        o_fp_h1 = dict(o_fp, step_count=o_fp['max_steps'] - 1)
        pl_fp = PaperAlignedBlockCEMS56('fetch_push', num_samples=60, num_elites=10, num_iters=2, device=dev)
        a_fp = pl_fp.plan(ad56, o_fp_h1, seed=1)
        assert a_fp.shape == (1, 4), f'Bad FetchPush H=1 block shape {a_fp.shape}'
    finally:
        e_fp.close()

    return dict(
        cem_dims=dims,
        dims_ok=dims_ok,
        h1_edge_case_ok=True,
        latency_cw_I10_ms=dict(s56_whatif=ms56, s54_whatif=ms54, speedup_x=speedup),
        pass_check=(dims_ok and speedup > 1.3),
    )


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    spec_p = save_action_block_spec_s56()
    report = dict(
        spec_file=str(spec_p.relative_to(OUT_S56.parent.parent)),
        check1_sequential_execution=_check_sequential_execution(),
        check2_dataset_coverage=_check_dataset_coverage(),
        check3_models_and_gradients=_check_jepa_alg_s2_and_zero_dead(dev),
        check4_rewards_and_sparse_ogb=_check_rewards_and_ogb_sparse(dev),
        check5_cem_dims_and_latency=_check_cem_dims_and_latency_speedup(dev),
    )

    all_pass = (
        all(v['pass_check'] for v in report['check1_sequential_execution'].values())
        and all(v['pass_check'] for v in report['check2_dataset_coverage'].values())
        and report['check3_models_and_gradients']['grad_flow']['pass_check']
        and all(v['pass_check'] for v in report['check3_models_and_gradients']['zero_dead_params'].values())
        and report['check3_models_and_gradients']['exo_single_factor']['pass_check']
        and all(v['pass_check'] for v in report['check3_models_and_gradients']['substep_sensitivity'].values())
        and all(v['pass_check'] for v in report['check4_rewards_and_sparse_ogb']['dense_6dom_pointwise'].values())
        and report['check4_rewards_and_sparse_ogb']['ogbench_sparse_planner']['strictly_sparse_zero_proxy']
        and report['check5_cem_dims_and_latency']['pass_check']
    )
    report['ALL_PASS'] = bool(all_pass)
    OUT_S56.mkdir(parents=True, exist_ok=True)
    out_p = OUT_S56 / 'verify_stage56.json'
    out_p.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    print(f'\n[VERIFY_STAGE56] ALL_PASS={all_pass} -> saved {out_p}', flush=True)
    assert all_pass, 'Stage 56 verification failed!'


if __name__ == '__main__':
    main()
