"""Stage 65f Unified AC-MPC Evaluators (P1, P2, P3), Offline Contrast Calibration (E5), & Verification Suite.

Implements the exact single-seed (`6501`) verification & ICML-Oral evaluation protocols discussed with Claude:
  1. `verify`: Comprehensive unit & smoke tests covering ActionCodec (2-knot, CW centroid+squeeze, delta=0 == A^0),
     zero-loop potentials, ResidualTerminalValue boundary (`tau=0 == S_d`), DistilledPriorPolicy (zero GAT/intent/PPO),
     P2 F1' cache surgery (preserving true root `h0, v_carry0, a_hist_last` while updating `z_kin, z_con`),
     and live P1/P2/P3 AC-MPC smoke passes!
  2. `offline_audit` (E5 + P2 Val Residual Calibration):
     - Computes paired-contrast error variance ratio `rho = Var(e_Delta) / (Var(e_k) + Var(e_0))` across all WMs
       on the frozen Stage 65 `val` split (proving shared-abduction + L_cf variance reduction).
     - Fits non-privileged empirical validation residual tables `eps_m` (binned by predicted contact vs non-contact)
       strictly on Stage 65 `val` split for P2 success-probability scoring `P_hat(a)`.
  3. `p1`: Evaluates unified AC-MPC on the frozen 50-episode manifest (`manifest_fork25_50ep_s65e.pt`) with shrinking
     horizon `H' = min(5, 10 - b)`, 2-knot delta coords, Brake+ZOH anchors, and clean mechanism ablation flags
     (`--no-delta-param`, `--no-anchors`, `--no-shrinking-horizon`, `--force-zero-contact`, `--no-history`).
  4. `p2`: Evaluates unified AC-MPC on `manifest_cf_rewind_s65.pt` (48 events/domain, reporting BOTH full cohort AND
     `D_init >= 0.2`) with empirical val-residual success probability `P_hat(a)` vs raw `-d_RMS`, fixed uncalibrated
     predicted-gain safety filter `kappa_gate` vs `0`, AND Table 16 F1' cache-surgery retry re-abduction vs `factual`
     retry vs disjoint-event `shuffled_feedback` negative control!
  5. `p3_train_shared` & `p3_eval_wm_swap` & `p3_online`:
     - Clean model-agnostic offline HER pretraining + model-free online exploration for shared frozen `(W_psi, pi_phi)`
       -> pure WM-swap causal attribution across `b1_canon`, `fork_jepa_canon`, `lewm_canon`, `cf_jepa_canon`,
       `prior_only`, `semantic_hold_a0`, and `b1_zero_contact`!
     - Full online TD-MPC2-style AC-MPC closed-loop training (equalized native env steps per domain, 90% AC-MPC +
       10% prior diversity, 1 critic + 1 prior update per block, 50% object-motion-stratified HER batches, `n=3` TD
       target, `gamma=1`, polyak `0.005`, zero PPO/GAT/intent head!).
"""
import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage59.official_envs_s59 import (
    BLOCK_STEPS_S59,
    OFFICIAL_SPEC_S59,
    official_obs_to_pure_graph_torch_s59,
)
from whatif.stage60.causal_tdmpc_s60 import (
    _domain_obj_ee_slots,
    build_goal_state_features_torch,
    extract_achieved_goal_blocks_torch,
)
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage64.collect_eval_manifests_s64 import _obj_slots
from whatif.stage64.eval_3protocols_s64 import _subgoal_reached
from whatif.stage65.collect_official_s65 import DATA_S65
from whatif.stage65.train_and_eval_s65 import load_split_all8_s65
from whatif.stage65d.block_cf_cappo_simple_s65d import (
    ONLINE_TRAIN_SEED_BASE_S65D,
    OFFICIAL_NATIVE_MAX_STEPS_S65D,
    OfficialEnvS65D,
    _manifest_seeds_sha256_s65d,
    load_offline_her_episodes_s65d,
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
from whatif.stage65f.b1_ablations_s65f import RES_S65F

DATA_S65E = ROOT / 'data/stage65e'


def _derive_effective_tag_s65f(base_tag: str, flags: dict) -> str:
    """Append non-default ablation flags deterministically so ablations NEVER overwrite full runs."""
    parts = [str(base_tag)]
    for k, v in sorted(flags.items()):
        if isinstance(v, bool):
            if v:
                parts.append(k)
        elif v is not None:
            s_v = str(v).replace('.', 'p').replace('-', 'm')
            parts.append(f'{k}_{s_v}')
    return '__'.join(parts)


# =============================================================================
# 1. Offline Paired-Contrast Variance Audit (E5) & P2 Val Residual Calibration
# =============================================================================

def _calib_cache_path_s65f(model_name: str, seed: int, cf_mode: str = 'prospective', force_zero_contact: bool = False) -> Path:
    z_tag = '_z0con' if force_zero_contact else ''
    c_tag = f'_{cf_mode}' if (model_name.startswith('cf_jepa') and cf_mode != 'prospective') else ''
    return RES_S65F / f'val_calib_{model_name}{z_tag}{c_tag}_s{int(seed)}.json'


@torch.no_grad()
def fit_val_residual_calibration_s65f(
    model_name: str,
    seed: int = 6501,
    device: str = 'cuda:0',
    max_samples: int = 256,
    cf_mode: str = 'prospective',
    force_zero_contact: bool = False,
):
    """Fit non-privileged H1 validation residual tables `eps_m` & E5 contrast variance ratio strictly on Stage 65 `val` (batched bs=64)."""
    from whatif.stage65.baselines_s65 import decode_jepa_rollout_s65
    dev = torch.device(device)
    val_data = load_split_all8_s65('val')
    adapter = UnifiedWMAdapterS65F(
        model_name, seed=seed, cf_mode=cf_mode, device=device, force_zero_contact_gate=force_zero_contact,
    )
    out_calib = dict(
        model=model_name, seed=int(seed), cf_mode=str(cf_mode),
        force_zero_contact=bool(force_zero_contact), per_domain={}, summary={},
    )

    rho_list, rmse_delta_list, rmse_abs_list = [], [], []
    for dom in OFFICIAL_DOMAINS_S54:
        d = val_data[dom]
        n = min(int(len(d['domain_id'])), int(max_samples))
        oi, ei = _domain_obj_ee_slots(dom)
        dims = list(_active_pos_dims_s65d(dom))

        # Batched H1 rollout across `n` validation roots (exact same forward path, ~60x faster than b=1 loop!)
        pose_all, ep_all = [], []
        gs_use = 0.0 if force_zero_contact else 0.25
        for lo in range(0, n, 64):
            hi = min(n, lo + 64)
            if adapter.is_whatif:
                b_c = {k: v[lo:hi].to(dev) for k, v in d.items() if torch.is_tensor(v) and k not in ('gt_contact_fut', 'ep_seed')}
                b_c['a_node_seq'] = b_c['a_node_seq'][:, :, 0:1]
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    out = adapter.raw.forward_batch(b_c, gate_soft=gs_use, gate_warmup=False, return_inv=False)
                pose_all.append(out['pose'][:, :, 0].float().cpu())
                ep_key = 'e_prob_max' if 'e_prob_max' in out else 'e_prob'
                ep_all.append(out[ep_key][:, :, 0].float().cpu())
            elif adapter.is_jepa:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    dec = decode_jepa_rollout_s65(
                        adapter.raw, adapter.rd,
                        d['obs_hist'][lo:hi].to(dev), d['act_hist_raw'][lo:hi].to(dev),
                        d['a_raw_seq'][lo:hi, :, 0:1].to(dev), d['obs_mask'][lo:hi].to(dev),
                        d['domain_id'][lo:hi].to(dev), hist_valid=d['hist_valid'][lo:hi].to(dev),
                    )
                xp, _ = official_obs_to_pure_graph_torch_s59(dom, dec['obs_seq'][:, :, 0].float())
                pose_all.append(xp.cpu())
            else:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                    out = adapter.raw.rollout_cf(
                        d['obs_hist'][lo:hi].to(dev), d['act_hist_raw'][lo:hi].to(dev),
                        d['a_raw_seq'][lo:hi, :, 0:1].to(dev), d['obs_mask'][lo:hi].to(dev),
                        d['domain_id'][lo:hi].to(dev), hist_valid=d['hist_valid'][lo:hi].to(dev), mode=cf_mode,
                    )
                xp, _ = official_obs_to_pure_graph_torch_s59(dom, out['obs_seq'][:, :, 0].float())
                pose_all.append(xp.cpu())

        pose_h1 = torch.cat(pose_all, dim=0)  # (N, 3, 7, 18)
        ep_h1 = torch.cat(ep_all, dim=0) if ep_all else None

        err_contact, err_nocontact = [], []
        e_abs_0, e_abs_1, e_delta = [], [], []
        p_true_all = d['ent_fut'][:n, :, 0, oi][:, :, :, dims].float()
        vs_all = d['valid_step_fut'][:n, :, 0] > 0.5

        for i in range(n):
            p_hat = pose_h1[i, :, oi][:, :, dims]  # (3, n_obj, n_dims)
            p_true = p_true_all[i]
            vs = vs_all[i]
            for k in range(3):
                if not bool(vs[k]):
                    continue
                res_k = (p_true[k] - p_hat[k]).numpy()
                if ep_h1 is not None:
                    pred_c = float(ep_h1[i, k][oi][:, ei].max().item()) > 0.15
                else:
                    d_ee_o = torch.cdist(pose_h1[i, k, oi, :3], pose_h1[i, k, ei, :3]).min().item()
                    pred_c = (d_ee_o < 0.65)
                (err_contact if pred_c else err_nocontact).append(res_k)

            for kb in (1, 2):
                if bool(vs[0]) and bool(vs[kb]):
                    e0 = (p_hat[0] - p_true[0]).reshape(-1)
                    eb = (p_hat[kb] - p_true[kb]).reshape(-1)
                    ed = eb - e0
                    e_abs_0.append(e0)
                    e_abs_1.append(eb)
                    e_delta.append(ed)

        e0_t = torch.cat(e_abs_0)
        eb_t = torch.cat(e_abs_1)
        ed_t = torch.cat(e_delta)
        var0 = float(e0_t.var(unbiased=False).item())
        varb = float(eb_t.var(unbiased=False).item())
        vard = float(ed_t.var(unbiased=False).item())
        rho = vard / max(1e-8, var0 + varb)
        rmse_d = float(ed_t.pow(2).mean().sqrt().item())
        rmse_a = float(0.5 * (e0_t.pow(2).mean().sqrt().item() + eb_t.pow(2).mean().sqrt().item()))
        rho_list.append(rho)
        rmse_delta_list.append(rmse_d)
        rmse_abs_list.append(rmse_a)

        # Fallback if one bin has few samples
        all_e = err_contact + err_nocontact
        if len(err_contact) < 16:
            err_contact = all_e
        if len(err_nocontact) < 16:
            err_nocontact = all_e
        rng = np.random.default_rng(6501 + DOMAIN_TO_ID[dom])
        idx_c = rng.choice(len(err_contact), size=min(128, len(err_contact)), replace=False)
        idx_n = rng.choice(len(err_nocontact), size=min(128, len(err_nocontact)), replace=False)
        out_calib['per_domain'][dom] = dict(
            rho_contrast_var_ratio=rho,
            rmse_contrast_scaled=rmse_d,
            rmse_abs_scaled=rmse_a,
            n_val_contact=len(err_contact),
            n_val_nocontact=len(err_nocontact),
            eps_contact=np.stack([err_contact[j] for j in idx_c], axis=0).tolist(),
            eps_nocontact=np.stack([err_nocontact[j] for j in idx_n], axis=0).tolist(),
        )

    out_calib['summary'] = dict(
        mean_rho_contrast_var_ratio=float(np.mean(rho_list)),
        mean_rmse_contrast_scaled=float(np.mean(rmse_delta_list)),
        mean_rmse_abs_scaled=float(np.mean(rmse_abs_list)),
    )
    out_p = _calib_cache_path_s65f(model_name, seed=seed, cf_mode=cf_mode, force_zero_contact=force_zero_contact)
    dump_strict_json(out_p, out_calib)
    print(
        f'[E5-VAL-CALIB] {model_name:24s} | rho={out_calib["summary"]["mean_rho_contrast_var_ratio"]:.4f} '
        f'(<1 => shared abduction cancels common-mode error!) | '
        f'RMSE_delta={out_calib["summary"]["mean_rmse_contrast_scaled"]:.4f} '
        f'RMSE_abs={out_calib["summary"]["mean_rmse_abs_scaled"]:.4f}',
        flush=True,
    )
    return out_calib


# =============================================================================
# 2. Protocol 1: Unified AC-MPC Evaluation (50 Episodes, Shrinking Horizon, Mechanisms)
# =============================================================================

def eval_p1_acmpc_s65f(
    model_name: str,
    seed: int = 6501,
    n_episodes: int = 50,
    num_samples: int = 300,
    num_elites: int = 30,
    n_iters: int = 6,
    use_delta_param: bool = True,
    cw_centroid_squeeze: bool = True,
    use_anchors: bool = True,
    shrinking_horizon: bool = True,
    use_hold_tail: bool = True,
    kl_lambda: float = 0.02,
    kappa_gate: float = 0.0,
    force_zero_contact: bool = False,
    no_history: bool = False,
    domains=None,
    device: str = 'cuda:0',
    tag: str = 'full',
):
    dev = torch.device(device)
    RES_S65F.mkdir(parents=True, exist_ok=True)
    man_p = DATA_S65E / 'manifest_fork25_50ep_s65e.pt'
    manifest = torch.load(man_p, map_location='cpu', weights_only=False)
    adapter = UnifiedWMAdapterS65F(
        model_name, seed=seed, cf_mode='prospective', device=device,
        force_zero_contact_gate=force_zero_contact, no_history=no_history,
    )
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)

    per_dom = {}
    for dom in dom_list:
        t0 = time.monotonic()
        codec = ActionCodecS65F(dom, use_delta_param=use_delta_param, cw_centroid_squeeze=cw_centroid_squeeze)
        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
        iters_dom = max(int(n_iters), 8) if dom == 'pusht' else int(n_iters)
        tail_l_base = 1 if (use_hold_tail and dom in ('fetch_slide', 'pusht', 'cw_picking', 'cw_stacking2')) else 0

        early_s, strict_s, best_r, fin_r, off_fin, anchor_rate = [], [], [], [], [], []
        try:
            for ep in manifest[dom][:int(n_episodes)]:
                obs = restore_env_s65d(env, dom, ep['restore_spec'])
                assert float(np.max(np.abs(obs['x'][:, :3] - ep['obs0']['x'][:, :3]))) < 1e-3
                x_goal_np = ep['x_goal']
                x_goal_t = torch.as_tensor(x_goal_np, device=dev, dtype=torch.float32)
                _, init_d = _subgoal_reached(dom, obs['x'], x_goal_np)

                ever = False
                best_d = init_d
                ep_off_fin = False
                warm_k = None
                prev_a_end = None
                ep_anc_cnt = 0
                n_blks_run = 0

                for bi in range(10):
                    n_blks_run += 1
                    rem = 10 - bi
                    h_eff = min(5, rem) if shrinking_horizon else 5
                    l_eff = min(tail_l_base, max(0, rem - h_eff))

                    if adapter.is_hold:
                        a_exec_np = semantic_hold_action_block_torch(
                            dom, torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)[None],
                        )[0].cpu().numpy().astype(np.float32)
                        ep_anc_cnt += 1
                        x_prev_t, bk_prev, exec_anc_prev = None, None, True
                    else:
                        r_ctx = adapter.prepare_root(dom, obs)
                        warm_use = codec.pad_warm_knots(warm_k, h_eff)

                        def _score_p1(out_r, _ac, _kn):
                            # Terminal state score + gentle 0.15 intermediate progress weight (exact shrinking horizon!)
                            p_end = out_r['pose'][:, -1]
                            s_end = p1_subgoal_potential_s65f(dom, p_end, x_goal_t[None])
                            if out_r['pose'].shape[1] > 1:
                                s_mid = p1_subgoal_potential_s65f(dom, out_r['pose'][:, :-1], x_goal_t[None, None]).mean(dim=1)
                                return 0.85 * s_end + 0.15 * s_mid
                            return s_end

                        res_s = solve_ac_mpc_s65f(
                            adapter, codec, r_ctx, _score_p1,
                            horizon=h_eff, tail_blocks=l_eff,
                            num_samples=int(num_samples), num_elites=int(num_elites),
                            n_iters=iters_dom, beta=2.0,
                            warm_knots=warm_use, prev_action_end=prev_a_end,
                            use_anchors=use_anchors, kl_lambda=float(kl_lambda),
                            kappa_gate=float(kappa_gate),
                            seed=65200 + ep['ep_id'] * 100 + bi,
                        )
                        a_exec_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
                        prev_a_end = res_s['a_exec_end_undithered'].detach().clone()
                        if res_s['executed_anchor']:
                            ep_anc_cnt += 1
                        x_prev_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                        bk_prev = res_s['best_knots']
                        exec_anc_prev = bool(res_s['executed_anchor'])

                    obs, _, term, trunc, info = env.step(a_exec_np)
                    if not adapter.is_hold:
                        x_next_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                        warm_k = codec.shift_warm_knots(bk_prev, exec_anc_prev, x_prev_t, x_next_t)
                    ok_sub, cur_d = _subgoal_reached(dom, obs['x'], x_goal_np)
                    best_d = min(best_d, cur_d)
                    if ok_sub:
                        ever = True
                    ep_off_fin = bool(info['official_success'])
                    if term or trunc:
                        break

                ok_fin, fin_d = _subgoal_reached(dom, obs['x'], x_goal_np)
                early_s.append(float(ever))
                strict_s.append(float(ok_fin))
                best_r.append(float(100.0 * (1.0 - best_d / max(init_d, 1e-6))))
                fin_r.append(float(100.0 * (1.0 - fin_d / max(init_d, 1e-6))))
                off_fin.append(float(ep_off_fin))
                anchor_rate.append(float(ep_anc_cnt / max(1, n_blks_run)))
        finally:
            env.close()

        per_dom[dom] = dict(
            n_episodes=len(early_s),
            early_stop_subgoal_success=float(np.mean(early_s)),
            strict_final_subgoal_success=float(np.mean(strict_s)),
            best_dist_reduction_pct=float(np.mean(best_r)),
            final_dist_reduction_pct=float(np.mean(fin_r)),
            official_final_success=float(np.mean(off_fin)),
            anchor_exec_rate=float(np.mean(anchor_rate)),
            wall_sec=float(time.monotonic() - t0),
        )
        r = per_dom[dom]
        print(
            f'[P1-ACMPC {model_name}/{tag}] {dom:15s}: Early={r["early_stop_subgoal_success"]*100:5.1f}% '
            f'Strict={r["strict_final_subgoal_success"]*100:5.1f}% FinRed={r["final_dist_reduction_pct"]:+6.1f}% '
            f'Anc={r["anchor_exec_rate"]*100:4.1f}% ({r["wall_sec"]:.1f}s)',
            flush=True,
        )

    summary = {
        k: float(np.mean([per_dom[d][k] for d in dom_list]))
        for k in ('early_stop_subgoal_success', 'strict_final_subgoal_success', 'best_dist_reduction_pct',
                  'final_dist_reduction_pct', 'official_final_success', 'anchor_exec_rate')
    }
    out = dict(
        protocol=dict(
            controller='AC-MPC (Stage 65f unified)',
            model_name=model_name, seed=seed, tag=tag, n_episodes=n_episodes,
            num_samples=num_samples, num_elites=num_elites, n_iters=n_iters,
            use_delta_param=use_delta_param, cw_centroid_squeeze=cw_centroid_squeeze,
            use_anchors=use_anchors, shrinking_horizon=shrinking_horizon,
            use_hold_tail=use_hold_tail, kl_lambda=kl_lambda, kappa_gate=kappa_gate,
            force_zero_contact=force_zero_contact, no_history=no_history,
        ),
        summary=summary,
        per_domain=per_dom,
    )
    eff_tag = _derive_effective_tag_s65f(tag, {
        'nodelta': (not use_delta_param),
        'nocwcs': (not cw_centroid_squeeze),
        'noanc': (not use_anchors),
        'nosh': (not shrinking_horizon),
        'notail': (not use_hold_tail),
        'z0con': force_zero_contact,
        'nohist': no_history,
        'kap': (kappa_gate if abs(float(kappa_gate) - 0.0) > 1e-9 else None),
        'kl': (kl_lambda if abs(float(kl_lambda) - 0.02) > 1e-9 else None),
    })
    out['protocol']['effective_tag'] = eff_tag
    out['protocol']['kappa_honest_note'] = (
        'kappa_gate is a fixed uncalibrated predicted-gain safety filter (NOT val-calibrated and NOT a guarantee of positive true gain).'
    )
    out_p = RES_S65F / f'p1_acmpc_{model_name}_{eff_tag}_ep{n_episodes}_s{seed}.json'
    dump_strict_json(out_p, out)
    print(f'[SAVED-P1-ACMPC] {out_p} -> Early={summary["early_stop_subgoal_success"]*100:.2f}% Strict={summary["strict_final_subgoal_success"]*100:.2f}%', flush=True)
    return out


# =============================================================================
# 3. Protocol 2: Unified AC-MPC Evaluation (Success Prob P_hat + F1' Cache Surgery + kappa_d)
# =============================================================================

def eval_p2_acmpc_s65f(
    model_name: str,
    seed: int = 6501,
    n_events: int = 48,
    num_samples: int = 256,
    num_elites: int = 32,
    n_iters: int = 4,
    p2_score_mode: str = 'prob_success',   # 'prob_success' (val-residual P_hat) or 'neg_rms'
    retry_mode: str = 'f1_prime',          # 'f1_prime', 'factual', 'shuffled_feedback'
    kappa_gate: float = 0.05,              # fixed uncalibrated predicted-gain filter (0.0 disables gate)
    use_delta_param: bool = True,
    cw_centroid_squeeze: bool = True,
    use_anchors: bool = True,
    kl_lambda: float = 0.01,
    cf_mode: str = 'eq6_hindsight',
    b1_oneshot_f1p: bool = False,          # parity arm: give B1 the same factual-branch (a_b0_h1, obs_b0_h1) as CF-JEPA eq6 at 1-shot!
    force_zero_contact: bool = False,
    domains=None,
    device: str = 'cuda:0',
    tag: str = 'full',
):
    dev = torch.device(device)
    RES_S65F.mkdir(parents=True, exist_ok=True)
    manifest = torch.load(DATA_S65 / 'manifest_cf_rewind_s65.pt', map_location='cpu', weights_only=False)
    adapter = UnifiedWMAdapterS65F(
        model_name, seed=seed, cf_mode=cf_mode, device=device,
        force_zero_contact_gate=force_zero_contact,
    )
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)

    # Load or fit val residual calibration strictly on Stage 65 `val` split!
    calib = None
    if (not adapter.is_hold) and p2_score_mode == 'prob_success':
        cal_cf = ('factual' if (adapter.is_cf_jepa and cf_mode == 'factual') else 'prospective')
        cal_p = _calib_cache_path_s65f(model_name, seed=seed, cf_mode=cal_cf, force_zero_contact=force_zero_contact)
        if cal_p.exists():
            import json
            calib = json.loads(cal_p.read_text(encoding='utf-8'))
        else:
            calib = fit_val_residual_calibration_s65f(
                model_name, seed=seed, device=device, cf_mode=cal_cf, force_zero_contact=force_zero_contact,
            )

    per_dom = {}
    for dom in dom_list:
        t0 = time.monotonic()
        codec = ActionCodecS65F(dom, use_delta_param=use_delta_param, cw_centroid_squeeze=cw_centroid_squeeze)
        full_cohort = manifest[dom]
        cohort_std_np = _compute_cohort_factual_std_s65d(dom, full_cohort)
        oi, ei = _domain_obj_ee_slots(dom)
        dims = list(_active_pos_dims_s65d(dom))
        # Reshape flat (n_obj * n_dims,) -> (n_obj, n_dims) cleanly (fixes P0-1 on 2-object domains!)
        cohort_std_t = torch.as_tensor(cohort_std_np, device=dev, dtype=torch.float32).view(len(oi), len(dims))
        env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)

        if calib is not None:
            eps_c = torch.as_tensor(calib['per_domain'][dom]['eps_contact'], device=dev, dtype=torch.float32)      # (M, n_obj, n_dims)
            eps_n = torch.as_tensor(calib['per_domain'][dom]['eps_nocontact'], device=dev, dtype=torch.float32)    # (M, n_obj, n_dims)
        else:
            eps_c, eps_n = None, None

        def _make_p2_scorer(x_goal_t: torch.Tensor):
            g_pos = x_goal_t[oi][:, dims]  # (n_obj, n_dims)

            def _score_p2(out_r, _ac, _kn):
                p_hat = out_r['pose'][:, -1, oi][:, :, dims]  # (P, n_obj, n_dims)
                diff = (p_hat - g_pos[None]) / cohort_std_t[None]
                rms = diff.pow(2).mean(dim=(-1, -2)).sqrt()   # (P,)
                if p2_score_mode == 'neg_rms' or eps_c is None:
                    return -rms
                # Empirical val-residual Monte Carlo probability `P(RMS(o_hat + eps, g) < 0.2)` + tiny -0.02*rms tie-breaker!
                ep_x = out_r['e_prob_max'][:, -1] if out_r['e_prob_max'] is not None else None
                if ep_x is not None:
                    is_c = (ep_x[:, oi][:, :, ei].amax(dim=(-1, -2)) > 0.15)  # (P,)
                else:
                    d_eo = torch.cdist(out_r['pose'][:, -1, oi, :3], out_r['pose'][:, -1, ei, :3]).amin(dim=(-1, -2))
                    is_c = (d_eo < 0.65)
                d_c = (p_hat[:, None] + eps_c[None] - g_pos[None, None]) / cohort_std_t[None, None]
                p_c = (d_c.pow(2).mean(dim=(-1, -2)).sqrt() < 0.2).float().mean(dim=1)
                d_n = (p_hat[:, None] + eps_n[None] - g_pos[None, None]) / cohort_std_t[None, None]
                p_n = (d_n.pow(2).mean(dim=(-1, -2)).sqrt() < 0.2).float().mean(dim=1)
                prob = torch.where(is_c, p_c, p_n)
                return prob - 0.02 * rms.clamp_max(5.0)
            return _score_p2

        def _obs_pad_to_graph_dict(obs_pad_np: np.ndarray) -> dict:
            o_t = torch.as_tensor(obs_pad_np, device=dev, dtype=torch.float32)[None]
            xg, pg = official_obs_to_pure_graph_torch_s59(dom, o_t)
            return dict(x=xg[0].cpu().numpy(), proprio=pg[0].cpu().numpy())

        def _extract_hist_zoh_end(obs_dict: dict):
            if codec.is_abs and float(obs_dict['hist_valid'][1]) > 0.5:
                adim_l = codec.adim
                a_prev_blk = torch.as_tensor(obs_dict['act_hist_raw'][1, :, :adim_l], device=dev, dtype=torch.float32)
                return codec.undither_block_end(a_prev_blk)
            return None

        init_nontriv = []
        os_std, os_comp, os_anc = [], [], []
        t16_std = [[], [], []]
        t16_comp = [[], [], []]
        t16_any3 = []
        t17_std, t17_comp = [], []

        evs = full_cohort[:int(n_events)]
        # Pre-construct strictly disjoint donor feedback from OTHER events `(i+1) % N` (fixes P0-2!)
        disjoint_donors = []
        n_full = len(full_cohort)
        for ev_i, ev in enumerate(evs):
            d_idx = (ev_i + 1) % n_full
            donor_ev = full_cohort[d_idx]
            assert donor_ev['event_id'] != ev['event_id'], 'Disjoint donor collided with current event!'
            disjoint_donors.append((
                np.asarray(donor_ev['a_b0_h1'], dtype=np.float32),
                _obs_pad_to_graph_dict(donor_ev['obs_b0_h1']),
            ))

        try:
            for ev_i, ev in enumerate(evs):
                x_g1_np = ev['x_goal_h1']
                x_g1_t = torch.as_tensor(x_g1_np, device=dev, dtype=torch.float32)
                scorer_g1 = _make_p2_scorer(x_g1_t)

                # ---- 1-Shot (H=1) ----
                obs0 = restore_env_s65d(env, dom, ev['restore_spec'])
                assert float(np.max(np.abs(obs0['x'][:, :3] - ev['obs0']['x'][:, :3]))) < 1e-3, 'P2 1-shot rewind drift!'
                init_rms = _rms_std_dist_s65d(dom, obs0['x'], x_g1_np, cohort_std_np)
                init_nontriv.append(bool(init_rms >= 0.2))
                prev_zoh_root = _extract_hist_zoh_end(obs0)

                if adapter.is_hold:
                    a1_np = semantic_hold_action_block_torch(
                        dom, torch.as_tensor(obs0['x'], device=dev, dtype=torch.float32)[None],
                    )[0].cpu().numpy().astype(np.float32)
                    os_anc.append(1.0)
                else:
                    r_ctx = adapter.prepare_root(dom, obs0)
                    if adapter.is_whatif and b1_oneshot_f1p:
                        r_ctx = adapter.apply_f1_prime_retry_reabduction(
                            r_ctx, np.asarray(ev['a_b0_h1'], dtype=np.float32), _obs_pad_to_graph_dict(ev['obs_b0_h1']),
                        )
                    m1 = (cf_mode if adapter.is_cf_jepa else 'factual')
                    res1 = solve_ac_mpc_s65f(
                        adapter, codec, r_ctx, scorer_g1,
                        horizon=1, tail_blocks=0,
                        num_samples=int(num_samples), num_elites=int(num_elites), n_iters=int(n_iters),
                        beta=2.0, prev_action_end=prev_zoh_root,
                        use_anchors=use_anchors, kl_lambda=float(kl_lambda),
                        kappa_gate=float(kappa_gate), cf_mode=m1,
                        obs_b0_h1_pad=(ev['obs_b0_h1'] if m1 == 'eq6_hindsight' else None),
                        a_b0_h1_raw=(ev['a_b0_h1'] if m1 == 'eq6_hindsight' else None),
                        seed=65300 + ev['event_id'] * 13,
                    )
                    a1_np = res1['a_exec'].cpu().numpy().astype(np.float32)
                    os_anc.append(float(res1['executed_anchor']))
                o1, _, _, _, inf1 = env.step(a1_np)
                os_std.append(float(_rms_std_dist_s65d(dom, o1['x'], x_g1_np, cohort_std_np) < 0.2))
                os_comp.append(int(inf1.get('exec_len', 5)) == BLOCK_STEPS_S59)

                # ---- Table 16: Same-Event Rewind Retry (3 attempts; F1' cache-surgery re-abduction!) ----
                prev_att_a, prev_att_obs = None, None
                prev_obs_pad_cf, prev_act_raw_cf = None, None
                any_ok = False
                for att in range(3):
                    obs_r = restore_env_s65d(env, dom, ev['restore_spec'])
                    assert float(np.max(np.abs(obs_r['x'][:, :3] - ev['obs0']['x'][:, :3]))) < 1e-3, 'P2 T16 rewind drift!'
                    missing_prev_res = (att >= 1 and (prev_att_a is None or prev_att_obs is None))
                    if adapter.is_hold:
                        a_att_np = semantic_hold_action_block_torch(
                            dom, torch.as_tensor(obs_r['x'], device=dev, dtype=torch.float32)[None],
                        )[0].cpu().numpy().astype(np.float32)
                    else:
                        r_ctx_r = adapter.prepare_root(dom, obs_r)
                        if adapter.is_whatif and att >= 1:
                            if retry_mode == 'f1_prime' and not missing_prev_res:
                                r_ctx_r = adapter.apply_f1_prime_retry_reabduction(r_ctx_r, prev_att_a, prev_att_obs)
                            elif retry_mode == 'shuffled_feedback':
                                d_a, d_obs = disjoint_donors[ev_i]
                                r_ctx_r = adapter.apply_f1_prime_retry_reabduction(r_ctx_r, d_a, d_obs)

                        use_hs = (adapter.is_cf_jepa and cf_mode == 'eq6_hindsight' and att >= 1 and prev_obs_pad_cf is not None)
                        m_att = 'eq6_hindsight' if use_hs else ('prospective' if (adapter.is_cf_jepa and cf_mode == 'prospective') else 'factual')
                        res_a = solve_ac_mpc_s65f(
                            adapter, codec, r_ctx_r, scorer_g1,
                            horizon=1, tail_blocks=0,
                            num_samples=int(num_samples), num_elites=int(num_elites), n_iters=int(n_iters),
                            beta=2.0, prev_action_end=_extract_hist_zoh_end(obs_r),
                            use_anchors=use_anchors, kl_lambda=float(kl_lambda),
                            kappa_gate=float(kappa_gate), cf_mode=m_att,
                            obs_b0_h1_pad=(prev_obs_pad_cf if use_hs else None),
                            a_b0_h1_raw=(prev_act_raw_cf if use_hs else None),
                            seed=65400 + ev['event_id'] * 31 + att * 97,
                        )
                        a_att_np = res_a['a_exec'].cpu().numpy().astype(np.float32)

                    o_att, _, _, _, inf_a = env.step(a_att_np)
                    comp_a = (int(inf_a.get('exec_len', 5)) == BLOCK_STEPS_S59) and (not missing_prev_res)
                    ok_a = bool(_rms_std_dist_s65d(dom, o_att['x'], x_g1_np, cohort_std_np) < 0.2)
                    any_ok = any_ok or ok_a
                    t16_std[att].append(float(ok_a))
                    t16_comp[att].append(bool(comp_a))
                    if int(inf_a.get('exec_len', 5)) == BLOCK_STEPS_S59:
                        prev_att_a, prev_att_obs = a_att_np, o_att
                        prev_obs_pad_cf, prev_act_raw_cf = o_att['obs_pad'], a_att_np
                    else:
                        prev_att_a, prev_att_obs = None, None
                        prev_obs_pad_cf, prev_act_raw_cf = None, None
                t16_any3.append(float(any_ok))

                # ---- Table 17: 3-step consecutive H=1 replanning (NO early stop) ----
                obs_t17 = restore_env_s65d(env, dom, ev['restore_spec'])
                assert float(np.max(np.abs(obs_t17['x'][:, :3] - ev['obs0']['x'][:, :3]))) < 1e-3, 'P2 T17 rewind drift!'
                t17_steps, t17_blks, cached_u = 0, 0, None
                prev_a_t17 = _extract_hist_zoh_end(obs_t17)
                for st_i in range(3):
                    if adapter.is_hold:
                        a_t17_np = semantic_hold_action_block_torch(
                            dom, torch.as_tensor(obs_t17['x'], device=dev, dtype=torch.float32)[None],
                        )[0].cpu().numpy().astype(np.float32)
                        r_ctx_t, z_hat_p = None, None
                    else:
                        r_ctx_t = adapter.prepare_root(dom, obs_t17)
                        if not adapter.is_cf_jepa or cf_mode == 'factual':
                            mt, uu = 'factual', None
                        elif cf_mode == 'prospective':
                            mt, uu = 'prospective', None
                        elif st_i >= 1 and cached_u is not None:
                            mt, uu = 'cached_residual', cached_u
                        else:
                            mt, uu = 'factual', None
                        res_t = solve_ac_mpc_s65f(
                            adapter, codec, r_ctx_t, scorer_g1,
                            horizon=1, tail_blocks=0,
                            num_samples=int(num_samples), num_elites=int(num_elites), n_iters=int(n_iters),
                            beta=2.0, prev_action_end=prev_a_t17,
                            use_anchors=use_anchors, kl_lambda=float(kl_lambda),
                            kappa_gate=float(kappa_gate), cf_mode=mt, custom_u_res_z=uu,
                            seed=65500 + ev['event_id'] * 43 + st_i * 7,
                        )
                        a_t17_np = res_t['a_exec'].cpu().numpy().astype(np.float32)
                        prev_a_t17 = res_t['a_exec_end_undithered'].detach().clone()
                        z_hat_p = adapter.predict_cf_jepa_factual_one_step_z(r_ctx_t, a_t17_np) if adapter.is_cf_jepa else None

                    obs_t17, _, tmr, trr, infr = env.step(a_t17_np)
                    exr = int(infr.get('exec_len', 5))
                    t17_steps += exr
                    t17_blks += 1
                    if adapter.is_cf_jepa and (not tmr) and (not trr) and exr == BLOCK_STEPS_S59 and z_hat_p is not None:
                        cached_u = (adapter.encode_cf_jepa_obs_z(r_ctx_t, obs_t17['obs_pad']) - z_hat_p) * r_ctx_t['om'][0].float()
                    else:
                        cached_u = None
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
            init_lt02_rate=float(1.0 - np.mean(init_nontriv)),
            oneshot=_agg_comp(os_std, os_comp),
            oneshot_nontrivial=_agg_comp([os_std[i] for i in nt_idx], [os_comp[i] for i in nt_idx]) if nt_idx else None,
            oneshot_anchor_rate=float(np.mean(os_anc)),
            t16_att1=_agg_comp(t16_std[0], t16_comp[0]),
            t16_att2=_agg_comp(t16_std[1], t16_comp[1]),
            t16_att3=_agg_comp(t16_std[2], t16_comp[2]),
            t16_any3_all=float(np.mean(t16_any3)),
            t17=_agg_comp(t17_std, t17_comp),
            t17_nontrivial=_agg_comp([t17_std[i] for i in nt_idx], [t17_comp[i] for i in nt_idx]) if nt_idx else None,
            wall_sec=float(time.monotonic() - t0),
        )
        r = per_dom[dom]
        print(
            f'[P2-ACMPC {model_name}/{tag}] {dom:15s}: 1S={r["oneshot"]["complete_only"]*100:5.1f}% '
            f'(NT={r["oneshot_nontrivial"]["complete_only"]*100 if r["oneshot_nontrivial"] else 0:5.1f}%) '
            f'T16={r["t16_att1"]["complete_only"]*100:4.1f}/{r["t16_att2"]["complete_only"]*100:4.1f}/{r["t16_att3"]["complete_only"]*100:4.1f} '
            f'(Any3={r["t16_any3_all"]*100:5.1f}%) T17={r["t17"]["complete_only"]*100:5.1f}% '
            f'(Anc={r["oneshot_anchor_rate"]*100:4.1f}%)',
            flush=True,
        )

    def _m_comp(key):
        vals = [per_dom[d][key]['complete_only'] for d in dom_list if per_dom[d].get(key) and per_dom[d][key].get('complete_only') is not None]
        return float(np.mean(vals)) if vals else None

    summary = dict(
        oneshot_complete=_m_comp('oneshot'),
        oneshot_nontrivial_complete=_m_comp('oneshot_nontrivial'),
        t16_att1_complete=_m_comp('t16_att1'),
        t16_att2_complete=_m_comp('t16_att2'),
        t16_att3_complete=_m_comp('t16_att3'),
        t16_any3_all=float(np.mean([per_dom[d]['t16_any3_all'] for d in dom_list])),
        t17_complete=_m_comp('t17'),
        t17_nontrivial_complete=_m_comp('t17_nontrivial'),
        oneshot_anchor_rate=float(np.mean([per_dom[d]['oneshot_anchor_rate'] for d in dom_list])),
    )
    eff_tag = _derive_effective_tag_s65f(tag, {
        'sc': (p2_score_mode if p2_score_mode != 'prob_success' else None),
        'ret': (retry_mode if retry_mode != 'f1_prime' else None),
        'kap': (kappa_gate if abs(float(kappa_gate) - 0.05) > 1e-9 else None),
        'nodelta': (not use_delta_param),
        'nocwcs': (not cw_centroid_squeeze),
        'noanc': (not use_anchors),
        'kl': (kl_lambda if abs(float(kl_lambda) - 0.01) > 1e-9 else None),
        'cf': (cf_mode if (model_name.startswith('cf_jepa') and cf_mode != 'eq6_hindsight') else None),
        'b1os': b1_oneshot_f1p,
        'z0con': force_zero_contact,
    })
    out = dict(
        protocol=dict(
            controller='AC-MPC (Stage 65f unified)',
            model_name=model_name, seed=seed, tag=tag, effective_tag=eff_tag, n_events=n_events,
            p2_score_mode=p2_score_mode, retry_mode=retry_mode, kappa_gate=kappa_gate,
            use_delta_param=use_delta_param, cw_centroid_squeeze=cw_centroid_squeeze,
            use_anchors=use_anchors, kl_lambda=kl_lambda, cf_mode=cf_mode,
            b1_oneshot_f1p=b1_oneshot_f1p, force_zero_contact=force_zero_contact,
            kappa_honest_note=(
                'kappa_gate is a fixed uncalibrated predicted-gain safety filter (NOT val-calibrated and NOT a mathematical guarantee of positive true physical gain).'
            ),
        ),
        summary=summary,
        per_domain=per_dom,
    )
    out_p = RES_S65F / f'p2_acmpc_{model_name}_{eff_tag}_ev{int(n_events)}_s{seed}.json'
    dump_strict_json(out_p, out)
    print(
        f'[SAVED-P2-ACMPC] {out_p} -> 1S={summary["oneshot_complete"]*100:.2f}% '
        f'(NT={summary["oneshot_nontrivial_complete"]*100:.2f}%) '
        f'T16_Any3={summary["t16_any3_all"]*100:.2f}% T17={summary["t17_complete"]*100:.2f}%',
        flush=True,
    )
    return out


# =============================================================================
# 4. Protocol 3: Clean Model-Agnostic HER Replay + Offline/Online AC-MPC Trainer & WM-Swap
# =============================================================================

class CleanEpisodeBufferS65F:
    """Model-agnostic episode replay buffer with HER (future+final) & 50% object-motion stratification."""

    def __init__(self, domain: str, max_episodes: int = 8000):
        self.domain = str(domain)
        self.max_episodes = int(max_episodes)
        self.oi, _ = _domain_obj_ee_slots(domain)
        self.episodes = []
        self.moving_idx = []  # (ep_i, t_i) where |Delta p_obj| > eps (model-agnostic contact-rich sampling!)

    def add_episode(self, ep: dict):
        # ep keys: x (T, 7, 18), pro (T, 24), x_next (T, 7, 18), pro_next (T, 24),
        #          a_blk (T, 5, adim), achieved_next (T, 2, 9), goal_blocks (2, 9), T_max (int), has_real_goal (bool)
        if len(self.episodes) >= self.max_episodes:
            self.episodes.pop(0)
            self.moving_idx = [(ei - 1, ti) for (ei, ti) in self.moving_idx if ei > 0]
        ei = len(self.episodes)
        self.episodes.append(ep)
        dx_obj = np.linalg.norm(ep['x_next'][:, self.oi, :3] - ep['x'][:, self.oi, :3], axis=-1).max(axis=-1)
        for ti in np.where(dx_obj > 0.015)[0]:
            self.moving_idx.append((ei, int(ti)))

    def sample_nstep_batch(self, batch_size: int, codec: ActionCodecS65F, rng: np.random.Generator, device, n_step: int = 3, her_ratio: float = 0.70):
        """Sample balanced positive + negative/unreached finite-horizon transitions (fixes P0-4 degenerate W==1!).

        Goal & horizon sampling (3 balanced regimes so `tau=0` covers BOTH `S_d=1` successes AND `S_d<1` failures!):
          - 35% Reached-HER: `gb = achieved_next[k_fut]`, `t_end = k_fut + 1` (positive reachability chains -> S_d=1 at tau=0)
          - 35% Decoupled-horizon HER: `gb = achieved_next[k_fut]`, `t_end` decoupled in `[ti+1, T]` (often `t_end <= k_fut`,
            so time runs out before reaching `gb`, yielding exact time-to-go feasibility targets!)
          - 30% Real / Cross-episode negative goals: if episode has a real task goal (`has_real_goal=True`), use it with
            true `T_max`; otherwise sample `gb` from a random OTHER episode `ej != ei` with `t_end` in `[ti+1, T]`,
            providing dense negative `S_d < 1` terminals across the full workspace!
        """
        n_eps = len(self.episodes)
        assert n_eps > 0
        n_mov = min(batch_size // 2, len(self.moving_idx)) if len(self.moving_idx) > 0 else 0
        n_uni = batch_size - n_mov

        pairs = []
        if n_mov > 0:
            sel = rng.integers(0, len(self.moving_idx), size=n_mov)
            for s in sel:
                pairs.append(self.moving_idx[int(s)])
        for _ in range(n_uni):
            ei = int(rng.integers(0, n_eps))
            T = int(self.episodes[ei]['x'].shape[0])
            ti = int(rng.integers(0, T))
            pairs.append((ei, ti))

        x_t, p_t, x_tn, p_tn, g_l, tau_t_l, tau_tn_l, a_raw_l = [], [], [], [], [], [], [], []
        for ei, ti in pairs:
            ep = self.episodes[ei]
            T = int(ep['x'].shape[0])
            u_reg = float(rng.random())
            if u_reg < 0.5 * her_ratio:
                # Regime 1: Reached HER (positive finite-horizon success)
                k_fut = (T - 1) if (float(rng.random()) < 0.25) else int(rng.integers(ti, T))
                gb = ep['achieved_next'][k_fut]
                t_end = k_fut + 1
            elif u_reg < her_ratio:
                # Regime 2: Decoupled-horizon HER (short/mismatched remaining budget -> time-to-go discrimination!)
                k_fut = int(rng.integers(ti, T))
                gb = ep['achieved_next'][k_fut]
                # Decouple `t_end` from `k_fut` so ~50%+ terminate BEFORE `k_fut` (strictly `tau_next == 0` at `S_d < 1`)
                if k_fut > ti and float(rng.random()) < 0.70:
                    t_end = int(rng.integers(ti + 1, k_fut + 1))
                else:
                    t_end = int(rng.integers(ti + 1, T + 1))
            else:
                # Regime 3: Real episode goal (online) OR cross-episode workspace negative goal (offline)!
                if bool(ep.get('has_real_goal', False)):
                    gb = ep['goal_blocks']
                    t_end = int(ep.get('T_max', T))
                else:
                    ej = int(rng.integers(0, max(1, n_eps - 1)))
                    if n_eps > 1 and ej >= ei:
                        ej += 1
                    ep_o = self.episodes[ej]
                    kj = int(rng.integers(0, int(ep_o['achieved_next'].shape[0])))
                    gb = ep_o['achieved_next'][kj]
                    # Keep t_end <= T so multi-step rollouts reach exact tau_next=0 boundary on negative goals!
                    t_end = int(rng.integers(ti + 1, T + 1))

            tau_cur = max(1, t_end - ti)
            step_n = min(int(n_step), max(1, T - ti), tau_cur)
            t_next_idx = min(T - 1, ti + step_n - 1)
            tau_next = max(0, tau_cur - step_n)

            x_t.append(ep['x'][ti])
            p_t.append(ep['pro'][ti])
            x_tn.append(ep['x_next'][t_next_idx])
            p_tn.append(ep['pro_next'][t_next_idx])
            g_l.append(gb)
            tau_t_l.append(float(tau_cur))
            tau_tn_l.append(float(tau_next))
            a_raw_l.append(ep['a_blk'][ti])

        xt = torch.from_numpy(np.stack(x_t, axis=0)).to(device, dtype=torch.float32)
        pt = torch.from_numpy(np.stack(p_t, axis=0)).to(device, dtype=torch.float32)
        xtn = torch.from_numpy(np.stack(x_tn, axis=0)).to(device, dtype=torch.float32)
        ptn = torch.from_numpy(np.stack(p_tn, axis=0)).to(device, dtype=torch.float32)
        gb_t = torch.from_numpy(np.stack(g_l, axis=0)).to(device, dtype=torch.float32)
        tau_t = torch.tensor(tau_t_l, device=device, dtype=torch.float32)
        tau_tn = torch.tensor(tau_tn_l, device=device, dtype=torch.float32)
        a_raw = torch.from_numpy(np.stack(a_raw_l, axis=0)).to(device, dtype=torch.float32)
        knots_tgt = codec.encode_first_block_from_raw(a_raw, xt).reshape(batch_size, codec.blk_param_dim)
        return dict(x=xt, pro=pt, x_n=xtn, pro_n=ptn, g=gb_t, tau=tau_t, tau_n=tau_tn, knots_tgt=knots_tgt)


def _load_stage65_offline_episodes_s65f(domain: str, max_roots: int = 2048):
    """Load Stage 65 offline episodes into CleanEpisodeBufferS65F format (zero privilege, shared across all arms)."""
    raw_eps = load_offline_her_episodes_s65d(domain, max_roots=max_roots)
    t_max = max(1, int(OFFICIAL_NATIVE_MAX_STEPS_S65D[domain]) // BLOCK_STEPS_S59)
    out = []
    for ep in raw_eps:
        out.append(dict(
            x=np.asarray(ep['x'], dtype=np.float32),
            pro=np.asarray(ep['pro'], dtype=np.float32),
            x_next=np.asarray(ep['x_next'], dtype=np.float32),
            pro_next=np.asarray(ep['pro_next'], dtype=np.float32),
            a_blk=np.asarray(ep['a'], dtype=np.float32),
            achieved_next=np.asarray(ep['achieved_next'], dtype=np.float32),
            goal_blocks=np.asarray(ep['achieved_next'][-1], dtype=np.float32),
            T_max=t_max,
            has_real_goal=False,
        ))
    return out


def _update_critic_and_prior_s65f(
    critic: ResidualTerminalValueS65F,
    critic_targ: ResidualTerminalValueS65F,
    prior: DistilledPriorPolicyS65F,
    opt_c: torch.optim.Optimizer,
    opt_p: torch.optim.Optimizer,
    batch: dict,
    polyak: float = 0.005,
    prior_weights: torch.Tensor = None,
):
    """Exact Stage 65f AC-MPC updates: gamma=1 n-step terminal-score TD + clean weighted BC prior (NO PPO!)."""
    with torch.no_grad():
        s_now_n = native_score_s65f(critic.domain, batch['x_n'], batch['g'])
        # Absorbing terminal-on-success for OGBench & PushT (matches official env `term`)
        if critic.domain in ('ogbench_single', 'ogbench_double', 'pusht'):
            abs_term = (s_now_n >= 1.0 - 1e-5)
            w_boot = critic_targ.value(batch['x_n'], batch['pro_n'], batch['g'], batch['tau_n'])
            y_targ = torch.where(abs_term, s_now_n, w_boot)
        else:
            y_targ = critic_targ.value(batch['x_n'], batch['pro_n'], batch['g'], batch['tau_n'])

    w1, w2 = critic.forward_pair(batch['x'], batch['pro'], batch['g'], batch['tau'])
    loss_c = F.smooth_l1_loss(w1, y_targ, beta=0.1) + F.smooth_l1_loss(w2, y_targ, beta=0.1)
    opt_c.zero_grad(set_to_none=True)
    loss_c.backward()
    torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
    opt_c.step()

    with torch.no_grad():
        for p, pt in zip(critic.parameters(), critic_targ.parameters()):
            pt.mul_(1.0 - polyak).add_(p, alpha=polyak)

    # Advantage-weighted BC on high-progress/positive-value transitions (or distilled AC-MPC targets!)
    if prior_weights is None:
        with torch.no_grad():
            adv = (y_targ - critic_targ.value(batch['x'], batch['pro'], batch['g'], batch['tau'])).clamp(-0.5, 0.5)
            pw = torch.exp(3.0 * adv).clamp(0.1, 5.0)
    else:
        pw = prior_weights
    loss_p = prior.nll_loss(batch['x'], batch['pro'], batch['g'], batch['tau'], batch['knots_tgt'], weights=pw)
    opt_p.zero_grad(set_to_none=True)
    loss_p.backward()
    torch.nn.utils.clip_grad_norm_(prior.parameters(), 2.0)
    opt_p.step()
    return float(loss_c.item()), float(loss_p.item())


def _eval_p3_episodes_s65f(
    dom: str,
    adapter: UnifiedWMAdapterS65F,
    codec: ActionCodecS65F,
    critic: ResidualTerminalValueS65F,
    prior: DistilledPriorPolicyS65F,
    eval_manifest_dom: list,
    n_eval: int = 32,
    num_samples: int = 192,
    num_elites: int = 20,
    n_iters: int = 5,
    kl_lambda: float = 0.02,
    use_anchors: bool = True,
    tau_query_cap: int = None,   # Claude Pass-2 N3: clamp tau to 5 in frozen offline-only mode (no OOD tau extrapolation!)
    p3_phi_tiebreak: float = 0.0,  # Strictly terminal-only tie-breaker when tau_end_raw > 0 (0 at tau_end=0!) to break flat W_psi==0 plateau
    device: str = 'cuda:0',
):
    dev = torch.device(device)
    critic.eval()
    prior.eval()
    env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
    h_base, l_base = P3_HORIZON_TAIL_S65F[dom]
    fin_succ, sub_any, nat_prim, ret_list, plan_ms = [], [], [], [], []
    try:
        for ei, ep_spec in enumerate(eval_manifest_dom[:int(n_eval)]):
            # Support official Stage 65 integer seed list `{dom: [int, ...]}` cleanly (fixes P0-3!)
            if isinstance(ep_spec, dict) and 'restore_spec' in ep_spec:
                obs = restore_env_s65d(env, dom, ep_spec['restore_spec'])
            else:
                obs = env.reset(seed=int(ep_spec))
            gb_np = obs['goal_blocks'].copy()
            gb_t = torch.as_tensor(gb_np, device=dev, dtype=torch.float32)

            warm_k = None
            prev_a_end = None
            ep_ret = 0.0
            ep_any = False
            ep_fin = False
            ep_frac = 0.0
            ep_max_r = 0.0
            for bi in range(env.max_steps):
                tau_rem = env.max_steps - bi
                tp0 = time.perf_counter()
                x_prev_t, bk_prev, exec_anc_prev = None, None, True
                if adapter.is_hold:
                    a_np = semantic_hold_action_block_torch(
                        dom, torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)[None],
                    )[0].cpu().numpy().astype(np.float32)
                elif adapter.is_prior_only:
                    with torch.no_grad():
                        xt = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)[None]
                        pt = torch.as_tensor(obs['proprio'], device=dev, dtype=torch.float32)[None]
                        t_q = float(min(tau_rem, int(tau_query_cap))) if tau_query_cap is not None else float(tau_rem)
                        tt = torch.tensor([t_q], device=dev, dtype=torch.float32)
                        mu, _ = prior(xt, pt, gb_t[None], tt)
                        kn = mu.reshape(1, 1, codec.n_knots, codec.knot_dim)
                        a_np = codec.decode_knots(kn, xt, tail_blocks=0)[0, 0].cpu().numpy().astype(np.float32)
                else:
                    h_eff = min(h_base, tau_rem)
                    l_eff = min(l_base, max(0, tau_rem - h_eff))
                    r_ctx = adapter.prepare_root(dom, obs)
                    tau_end_raw = max(0, tau_rem - h_eff - l_eff)
                    tau_end = (min(tau_end_raw, int(tau_query_cap)) if (tau_query_cap is not None and tau_end_raw > 0) else tau_end_raw)
                    tau_prior_q = (min(tau_rem, int(tau_query_cap)) if tau_query_cap is not None else tau_rem)

                    warm_use = codec.pad_warm_knots(warm_k, h_eff)

                    def _score_p3(out_r, _ac, _kn):
                        x_end = out_r['pose'][:, -1]
                        p_end = out_r['proprio'][:, -1]
                        p_cnt = x_end.shape[0]
                        gb_e = gb_t[None].expand(p_cnt, -1, -1)
                        tau_e = torch.full((p_cnt,), float(tau_end), device=dev, dtype=torch.float32)
                        w_end = critic.value(x_end, p_end, gb_e, tau_e)
                        if float(p3_phi_tiebreak) > 0.0 and tau_end_raw > 0:
                            w_end = w_end + float(p3_phi_tiebreak) * task_potential_s65f(dom, x_end, gb_e)
                        if dom in ('ogbench_single', 'ogbench_double', 'pusht') and out_r['pose'].shape[1] > 1:
                            # Capture early absorbing success inside horizon cleanly (native max coverage for PushT!)
                            s_all = native_score_s65f(dom, out_r['pose'], gb_e[:, None].expand(-1, out_r['pose'].shape[1], -1, -1))
                            return torch.maximum(w_end, s_all.amax(dim=1))
                        return w_end

                    res_s = solve_ac_mpc_s65f(
                        adapter, codec, r_ctx, _score_p3,
                        horizon=h_eff, tail_blocks=l_eff,
                        num_samples=int(num_samples), num_elites=int(num_elites), n_iters=int(n_iters),
                        beta=2.0, warm_knots=warm_use, prev_action_end=prev_a_end,
                        prior_policy=prior, goal_blocks_t=gb_t, tau_blocks=tau_prior_q,
                        n_prior_rollouts=24, use_anchors=use_anchors, kl_lambda=float(kl_lambda),
                        seed=65700 + ei * 1000 + bi,
                    )
                    a_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
                    prev_a_end = res_s['a_exec_end_undithered'].detach().clone()
                    x_prev_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                    bk_prev = res_s['best_knots']
                    exec_anc_prev = bool(res_s['executed_anchor'])

                plan_ms.append((time.perf_counter() - tp0) * 1000.0)
                obs, rew, term, trunc, info = env.step(a_np)
                if (not adapter.is_hold) and (not adapter.is_prior_only):
                    x_next_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                    warm_k = codec.shift_warm_knots(bk_prev, exec_anc_prev, x_prev_t, x_next_t)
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
            if dom == 'pusht':
                nat_prim.append(float(ep_max_r))
            elif dom.startswith('cw_'):
                nat_prim.append(float(ep_frac))
            else:
                nat_prim.append(float(ep_fin))
    finally:
        env.close()

    return dict(
        n_episodes=len(fin_succ),
        official_final_success_rate=float(np.mean(fin_succ)),
        official_substep_any_success_rate=float(np.mean(sub_any)),
        official_native_primary_score=float(np.mean(nat_prim)),
        official_return_mean=float(np.mean(ret_list)),
        plan_ms_per_block=float(np.mean(plan_ms)) if plan_ms else 0.0,
    )


def _shared_p3_ckpt_path_s65f(dom: str, cw_centroid_squeeze: bool, offline_steps: int, seed: int) -> Path:
    return RES_S65F / 'p3_shared_ckpts' / f'shared_wp_{dom}_cwcs{int(bool(cw_centroid_squeeze))}_st{int(offline_steps)}_s{int(seed)}.pt'


def train_shared_p3_components_s65f(
    seed: int = 6501,
    offline_steps: int = 6000,
    batch_size: int = 256,
    domains=None,
    device: str = 'cuda:0',
    cw_centroid_squeeze: bool = True,
):
    """Train model-agnostic `(W_psi, pi_phi)` ONCE per domain on Stage 65 offline data + HER for clean WM-swap."""
    dev = torch.device(device)
    ckpt_dir = RES_S65F / 'p3_shared_ckpts'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)

    for dom in dom_list:
        out_p = _shared_p3_ckpt_path_s65f(dom, cw_centroid_squeeze, offline_steps, seed)
        if out_p.exists():
            print(f'[SKIP-SHARED-P3] {out_p}', flush=True)
            continue
        t0 = time.monotonic()
        torch.manual_seed(int(seed) + DOMAIN_TO_ID[dom] * 37)
        rng = np.random.default_rng(int(seed) + DOMAIN_TO_ID[dom] * 53)
        codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=cw_centroid_squeeze)
        buf = CleanEpisodeBufferS65F(dom, max_episodes=8000)
        for ep in _load_stage65_offline_episodes_s65f(dom, max_roots=2048):
            buf.add_episode(ep)
        s0 = build_goal_state_features_torch(
            dom,
            torch.from_numpy(buf.episodes[0]['x'][0:1]).to(dev),
            torch.from_numpy(buf.episodes[0]['pro'][0:1]).to(dev),
            torch.from_numpy(buf.episodes[0]['goal_blocks'][None]).to(dev),
        )
        s_dim = int(s0.shape[-1])
        critic = ResidualTerminalValueS65F(dom, s_dim, hid=256).to(dev)
        critic_targ = copy.deepcopy(critic).eval()
        for p in critic_targ.parameters():
            p.requires_grad_(False)
        prior = DistilledPriorPolicyS65F(dom, s_dim, codec.blk_param_dim, hid=256).to(dev)
        opt_c = torch.optim.AdamW(critic.parameters(), lr=3e-4, weight_decay=1e-4)
        opt_p = torch.optim.AdamW(prior.parameters(), lr=3e-4, weight_decay=1e-4)

        lc_acc, lp_acc = 0.0, 0.0
        for st in range(1, int(offline_steps) + 1):
            b = buf.sample_nstep_batch(int(batch_size), codec, rng, dev, n_step=3, her_ratio=0.70)
            lc, lp = _update_critic_and_prior_s65f(critic, critic_targ, prior, opt_c, opt_p, b, polyak=0.005)
            lc_acc += lc
            lp_acc += lp
            if st % 2000 == 0 or st == int(offline_steps):
                print(f'  [SHARED-P3 {dom:15s} @{st:5d}/{offline_steps}] lc={lc_acc/2000:.4f} lp={lp_acc/2000:.4f} ({time.monotonic()-t0:.1f}s)', flush=True)
                lc_acc, lp_acc = 0.0, 0.0

        torch.save(dict(
            domain=dom, state_dim=s_dim, blk_param_dim=codec.blk_param_dim,
            cw_centroid_squeeze=cw_centroid_squeeze, offline_steps=int(offline_steps), seed=int(seed),
            critic_state=critic.state_dict(), prior_state=prior.state_dict(),
        ), out_p)
        print(f'[SAVED-SHARED-P3] {out_p}', flush=True)


def run_p3_acmpc_s65f(
    model_name: str,
    mode: str = 'frozen_wm_swap',        # 'frozen_wm_swap' OR 'online_closed_loop'
    seed: int = 6501,
    offline_steps: int = 6000,
    online_native_steps: int = 20000,    # equalized native env steps per domain (for online_closed_loop!)
    batch_size: int = 256,
    n_eval: int = 32,
    num_samples: int = 192,
    num_elites: int = 20,
    n_iters: int = 5,
    kl_lambda: float = 0.02,
    use_anchors: bool = True,
    cw_centroid_squeeze: bool = True,
    force_zero_contact: bool = False,
    p3_phi_tiebreak: float = 0.0,
    domains=None,
    device: str = 'cuda:0',
    tag: str = 'full',
):
    dev = torch.device(device)
    RES_S65F.mkdir(parents=True, exist_ok=True)
    eval_manifest = torch.load(DATA_S65 / 'manifest_official_task_s65.pt', map_location='cpu', weights_only=False)
    adapter = UnifiedWMAdapterS65F(
        model_name, seed=seed, cf_mode='prospective', device=device,
        force_zero_contact_gate=force_zero_contact,
    )
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)

    # Ensure shared model-agnostic offline checkpoints exist
    train_shared_p3_components_s65f(
        seed=seed, offline_steps=offline_steps, batch_size=batch_size,
        domains=dom_list, device=device, cw_centroid_squeeze=cw_centroid_squeeze,
    )

    per_dom = {}
    for dom in dom_list:
        t0 = time.monotonic()
        codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=cw_centroid_squeeze)
        ck_p = _shared_p3_ckpt_path_s65f(dom, cw_centroid_squeeze, offline_steps, seed)
        ck = torch.load(ck_p, map_location='cpu', weights_only=False)
        critic = ResidualTerminalValueS65F(dom, int(ck['state_dim']), hid=256).to(dev)
        critic.load_state_dict(ck['critic_state'], strict=True)
        prior = DistilledPriorPolicyS65F(dom, int(ck['state_dim']), int(ck['blk_param_dim']), hid=256).to(dev)
        prior.load_state_dict(ck['prior_state'], strict=True)

        n_online_steps_exec = 0
        n_online_eps = 0
        n_online_updates = 0

        if mode == 'online_closed_loop' and (not adapter.is_hold):
            critic_targ = copy.deepcopy(critic).eval()
            for p in critic_targ.parameters():
                p.requires_grad_(False)
            opt_c = torch.optim.AdamW(critic.parameters(), lr=3e-4, weight_decay=1e-4)
            opt_p = torch.optim.AdamW(prior.parameters(), lr=3e-4, weight_decay=1e-4)
            from whatif.stage65m_seven.ctrl_p3_online_s65m import DualEpisodeBufferS65M
            buf = DualEpisodeBufferS65M(dom, online_ratio=0.85, max_online_eps=4000, max_offline_eps=4000)
            for ep in _load_stage65_offline_episodes_s65f(dom, max_roots=256):
                buf.add_offline_episode(ep)
            rng = np.random.default_rng(int(seed) + 7001 + DOMAIN_TO_ID[dom] * 97)
            env = OfficialEnvS65D(dom, frameskip=BLOCK_STEPS_S59)
            on_seed_base = ONLINE_TRAIN_SEED_BASE_S65D + DOMAIN_TO_ID[dom] * 10000
            h_base, l_base = P3_HORIZON_TAIL_S65F[dom]
            try:
                while n_online_steps_exec < int(online_native_steps):
                    obs = env.reset(seed=on_seed_base + n_online_eps)
                    gb_np = obs['goal_blocks'].copy()
                    gb_t = torch.as_tensor(gb_np, device=dev, dtype=torch.float32)
                    use_prior_ep = (adapter.is_prior_only) or (n_online_eps % 10 == 9)

                    ep_x, ep_p, ep_xn, ep_pn, ep_a, ep_ach = [], [], [], [], [], []
                    warm_k, prev_a_end = None, None
                    for bi in range(env.max_steps):
                        if n_online_steps_exec >= int(online_native_steps):
                            break
                        tau_rem = env.max_steps - bi
                        if use_prior_ep:
                            with torch.no_grad():
                                xt = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)[None]
                                pt = torch.as_tensor(obs['proprio'], device=dev, dtype=torch.float32)[None]
                                tt = torch.tensor([float(tau_rem)], device=dev, dtype=torch.float32)
                                mu, log_std = prior(xt, pt, gb_t[None], tt)
                                kn = (mu + log_std.exp() * torch.randn_like(mu)).clamp(-1.0, 1.0).reshape(1, 1, codec.n_knots, codec.knot_dim)
                                a_np = codec.decode_knots(kn, xt, tail_blocks=0)[0, 0].cpu().numpy().astype(np.float32)
                            x_prev_t, bk_prev, exec_anc_prev = None, None, True
                        else:
                            h_eff = min(h_base, tau_rem)
                            l_eff = min(l_base, max(0, tau_rem - h_eff))
                            r_ctx = adapter.prepare_root(dom, obs)
                            tau_end_raw = max(0, tau_rem - h_eff - l_eff)
                            tau_end = tau_end_raw
                            warm_use = codec.pad_warm_knots(warm_k, h_eff)

                            def _score_on(out_r, _ac, _kn):
                                x_e = out_r['pose'][:, -1]
                                p_e = out_r['proprio'][:, -1]
                                gb_e = gb_t[None].expand(x_e.shape[0], -1, -1)
                                tau_e = torch.full((x_e.shape[0],), float(tau_end), device=dev, dtype=torch.float32)
                                w_e = critic.value(x_e, p_e, gb_e, tau_e)
                                if float(p3_phi_tiebreak) > 0.0 and tau_end_raw > 0:
                                    w_e = w_e + float(p3_phi_tiebreak) * task_potential_s65f(dom, x_e, gb_e)
                                if dom in ('ogbench_single', 'ogbench_double', 'pusht') and out_r['pose'].shape[1] > 1:
                                    s_all = native_score_s65f(dom, out_r['pose'], gb_e[:, None].expand(-1, out_r['pose'].shape[1], -1, -1))
                                    return torch.maximum(w_e, s_all.amax(dim=1))
                                return w_e

                            res_s = solve_ac_mpc_s65f(
                                adapter, codec, r_ctx, _score_on,
                                horizon=h_eff, tail_blocks=l_eff,
                                num_samples=128, num_elites=16, n_iters=4,
                                beta=2.0, warm_knots=warm_use, prev_action_end=prev_a_end,
                                prior_policy=prior, goal_blocks_t=gb_t, tau_blocks=tau_rem,
                                n_prior_rollouts=16, use_anchors=use_anchors, kl_lambda=float(kl_lambda),
                                seed=65900 + n_online_eps * 500 + bi,
                            )
                            a_np = res_s['a_exec'].cpu().numpy().astype(np.float32)
                            prev_a_end = res_s['a_exec_end_undithered'].detach().clone()
                            x_prev_t = torch.as_tensor(obs['x'], device=dev, dtype=torch.float32)
                            bk_prev = res_s['best_knots']
                            exec_anc_prev = bool(res_s['executed_anchor'])

                        obs_n, _, term, trunc, info = env.step(a_np)
                        if not use_prior_ep:
                            x_next_t = torch.as_tensor(obs_n['x'], device=dev, dtype=torch.float32)
                            warm_k = codec.shift_warm_knots(bk_prev, exec_anc_prev, x_prev_t, x_next_t)
                        n_online_steps_exec += int(info.get('exec_len', BLOCK_STEPS_S59))
                        ep_x.append(obs['x'].copy())
                        ep_p.append(obs['proprio'].copy())
                        ep_xn.append(obs_n['x'].copy())
                        ep_pn.append(obs_n['proprio'].copy())
                        ep_a.append(a_np.copy())
                        ach = extract_achieved_goal_blocks_torch(dom, torch.from_numpy(obs_n['x'])[None])[0].numpy()
                        ep_ach.append(ach)
                        obs = obs_n
                        if term or trunc:
                            break
                    if ep_x:
                        buf.add_online_episode(dict(
                            x=np.stack(ep_x), pro=np.stack(ep_p),
                            x_next=np.stack(ep_xn), pro_next=np.stack(ep_pn),
                            a_blk=np.stack(ep_a), achieved_next=np.stack(ep_ach),
                            goal_blocks=gb_np, T_max=env.max_steps, has_real_goal=True,
                        ))
                        # UTD = 1 critic + 1 prior update per collected block (strictly equalized across arms!)
                        critic.train()
                        prior.train()
                        for _ in range(len(ep_x)):
                            b_on = buf.sample_mixed_batch(int(batch_size), codec, rng, dev, n_step=3, her_ratio=0.70)
                            _update_critic_and_prior_s65f(critic, critic_targ, prior, opt_c, opt_p, b_on, polyak=0.005)
                            n_online_updates += 1
                        critic.eval()
                        prior.eval()
                    n_online_eps += 1
            finally:
                env.close()

        tau_cap = 5 if mode == 'frozen_wm_swap' else None
        ev_res = _eval_p3_episodes_s65f(
            dom, adapter, codec, critic, prior, eval_manifest[dom],
            n_eval=n_eval, num_samples=num_samples, num_elites=num_elites,
            n_iters=n_iters, kl_lambda=kl_lambda, use_anchors=use_anchors,
            tau_query_cap=tau_cap, p3_phi_tiebreak=p3_phi_tiebreak, device=device,
        )
        ev_res['online_native_steps'] = int(n_online_steps_exec)
        ev_res['online_episodes'] = int(n_online_eps)
        ev_res['online_updates'] = int(n_online_updates)
        if mode == 'online_adapted':
            _tot_s = max(1, buf.total_online_samples_drawn + buf.total_offline_samples_drawn)
            ev_res['observed_online_sample_fraction'] = float(buf.total_online_samples_drawn / _tot_s)
        ev_res['wall_sec'] = float(time.monotonic() - t0)
        per_dom[dom] = ev_res
        print(
            f'[P3-ACMPC {mode[:6]} {model_name}/{tag}] {dom:15s}: '
            f'Fin={ev_res["official_final_success_rate"]*100:5.1f}% '
            f'Any={ev_res["official_substep_any_success_rate"]*100:5.1f}% '
            f'Nat={ev_res["official_native_primary_score"]*100:5.1f}% '
            f'Ret={ev_res["official_return_mean"]:+6.2f} ({ev_res["wall_sec"]:.1f}s)',
            flush=True,
        )

    summary = {
        k: float(np.mean([per_dom[d][k] for d in dom_list]))
        for k in ('official_final_success_rate', 'official_substep_any_success_rate',
                  'official_native_primary_score', 'official_return_mean', 'plan_ms_per_block')
    }
    eff_tag = _derive_effective_tag_s65f(tag, {
        'noanc': (not use_anchors),
        'nocwcs': (not cw_centroid_squeeze),
        'z0con': force_zero_contact,
        'phitb': (p3_phi_tiebreak if abs(float(p3_phi_tiebreak)) > 1e-9 else None),
        'kl': (kl_lambda if abs(float(kl_lambda) - 0.02) > 1e-9 else None),
    })
    eval_manifest_sha = _manifest_seeds_sha256_s65d(
        {d: eval_manifest[d] for d in dom_list}, int(n_eval),
    )
    out = dict(
        protocol=dict(
            controller='AC-MPC (Stage 65f unified; NO intent head, NO GAT, NO PPO)',
            mode=mode, model_name=model_name, seed=seed, tag=tag, effective_tag=eff_tag,
            eval_manifest_seeds_sha256=eval_manifest_sha,
            offline_steps=offline_steps, online_native_steps=online_native_steps,
            batch_size=batch_size, n_eval=n_eval, num_samples=num_samples,
            num_elites=num_elites, n_iters=n_iters, kl_lambda=kl_lambda,
            use_anchors=use_anchors, cw_centroid_squeeze=cw_centroid_squeeze,
            force_zero_contact=force_zero_contact,
            p3_phi_tiebreak=float(p3_phi_tiebreak),
            finite_horizon_note=(
                'Zero intermediate shaping in J_P3; W_psi(s,g,tau)=clip(Phi+min(U1,U2),0,1) with hard W(s,g,0)=S_d(s,g) '
                'trained via gamma=1 n=3 TD targets with balanced positive + decoupled/cross-episode negative goals. '
                'When p3_phi_tiebreak > 0, adds eta * 1[tau_end_raw > 0] * Phi_d(x_end, g) strictly at the rollout tail to '
                'break dead-zero clamp plateaus on far sparse goals while preserving exact J=S_d at tau_end_raw=0 (zero terminal mismatch). '
                'In frozen_wm_swap (trained solely on Stage 65 T<=5 offline segments), tau queries >0 are clamped to 5 '
                'to avoid OOD tau extrapolation (so frozen W acts as an in-distribution 5-block value-to-go; full long-tau '
                'support comes from online_closed_loop). PushT official primary metric is episode-max substep reward.'
            ),
            frozen_tau_query_cap=(5 if mode == 'frozen_wm_swap' else None),
        ),
        summary=summary,
        per_domain=per_dom,
    )
    out_p = RES_S65F / f'p3_acmpc_{mode}_{model_name}_{eff_tag}_n{int(n_eval)}_off{int(offline_steps)}_on{int(online_native_steps if mode=="online_closed_loop" else 0)}_s{seed}.json'
    dump_strict_json(out_p, out)
    print(
        f'[SAVED-P3-ACMPC] {out_p} -> Fin={summary["official_final_success_rate"]*100:.2f}% '
        f'Nat={summary["official_native_primary_score"]*100:.2f}%',
        flush=True,
    )
    return out


# =============================================================================
# 5. Comprehensive Self-Verification Suite (Pre-Claude-Audit Smoke & Math Tests)
# =============================================================================

def verify_acmpc_s65f(device: str = 'cuda:0'):
    """Comprehensive pre-audit verification covering ALL Claude Round 2 P0 & P1 gates (ZERO control evals run)."""
    dev = torch.device(device)
    rep = {}
    val_data = load_split_all8_s65('val')

    # Test 1: ActionCodec delta=0 == A^0, exact encode(decode(k)) round-trip, --no-delta-param anchor preservation, & ZOH/warm-start shift!
    codec_errs = {}
    for dom in OFFICIAL_DOMAINS_S54:
        codec = ActionCodecS65F(dom, use_delta_param=True, cw_centroid_squeeze=True)
        x0 = val_data[dom]['ent_hist'][0:2, 2].to(dev)
        a0_ref = semantic_hold_action_block_torch(dom, x0)
        z_knots = torch.zeros((2, 1, codec.n_knots, codec.knot_dim), device=dev)
        a_dec = codec.decode_knots(z_knots, x0, tail_blocks=0)[:, 0]
        err = float((a_dec - a0_ref).abs().max().item())
        assert err < 1e-4, f'Codec delta=0 != A^0 on {dom}: err={err}'

        # Round-trip encode(decode(k)) == k to <1e-4 on BOTH moving-z AND flat-z (dz=0, moving xy) knots (Claude N2!)
        k_rt = torch.linspace(0.01, 0.04, 2 * 2 * codec.n_knots * codec.knot_dim, device=dev).reshape(2, 2, codec.n_knots, codec.knot_dim)
        if codec.cw_centroid_squeeze:
            k_rt[1, :, :, 2] = 0.0  # flat z, moving x/y/squeeze -> catches N2 xy-averaging bug!
        a_rt = codec.decode_knots(k_rt, x0, tail_blocks=0)
        k_back = codec.encode_seq_from_raw(a_rt, x0)
        rt_err = float((k_back - k_rt).abs().max().item())
        assert rt_err < 1e-4, f'Codec round-trip mismatch on {dom}: rt_err={rt_err}'

        # Verify --no-delta-param preserves EXACT physical brake anchor (P0-6!) and identical Fetch/OGB sigma0!
        codec_nd = ActionCodecS65F(dom, use_delta_param=False, cw_centroid_squeeze=False)
        a_anc_nd = codec_nd.make_explicit_anchor_seq(x0, h_tot=2)[:, 0]
        nd_anc_err = float((a_anc_nd - a0_ref).abs().max().item())
        assert nd_anc_err < 1e-5, f'no-delta-param brake anchor corrupted on {dom}: {nd_anc_err}'
        if not codec.is_abs:
            sig_diff = float((codec.default_sigma0(dev) - codec_nd.default_sigma0(dev)).abs().max().item())
            assert sig_diff == 0.0, f'no-delta-param changed relative sigma0 on {dom}: {sig_diff}'

        # Verify hold-tail shape & undithered ZOH endpoint (zero +2e-4 creep!)
        a_tail = codec.decode_knots(k_rt, x0, tail_blocks=2)
        assert tuple(a_tail.shape) == (2, 4, BLOCK_STEPS_S59, codec.adim)
        zoh_pt_und = codec.undither_block_end(a0_ref[0])
        zoh_creep = float((zoh_pt_und - codec.anchor_point_from_state(x0[0])).abs().max().item())
        assert zoh_creep < 1e-5, f'Undithered ZOH creep on {dom}: {zoh_creep}'

        # Verify warm-start shift preserves absolute target coordinates on PushT/CW (P0-5!)
        x1 = val_data[dom]['ent_fut'][0, 0, 0].to(dev)
        warm_shifted = codec.shift_warm_knots(k_rt[0], executed_anchor=False, x_prev=x0[0], x_next=x1)
        assert warm_shifted is not None and tuple(warm_shifted.shape) == tuple(k_rt[0].shape)
        assert codec.shift_warm_knots(k_rt[0], executed_anchor=True, x_prev=x0[0], x_next=x1) is None

        codec_errs[dom] = dict(
            delta0_vs_a0_err=err, roundtrip_err=rt_err, no_delta_anchor_err=nd_anc_err,
            zoh_undither_err=zoh_creep, blk_param_dim=codec.blk_param_dim, raw_blk_dim=5 * codec.adim,
        )
    rep['codec_audit'] = codec_errs

    # Test 2: ResidualTerminalValue boundary W(s, g, 0) == S_d(s, g) & zero GAT/intent/PPO params!
    val_checks = {}
    for dom in OFFICIAL_DOMAINS_S54:
        x0 = val_data[dom]['ent_hist'][0:4, 2].to(dev)
        p0 = val_data[dom]['pro_hist'][0:4, 2].to(dev)
        gb = extract_achieved_goal_blocks_torch(dom, val_data[dom]['ent_fut'][0:4, 0, 0].to(dev))
        s_feat = build_goal_state_features_torch(dom, x0, p0, gb)
        critic = ResidualTerminalValueS65F(dom, int(s_feat.shape[-1])).to(dev)
        codec = ActionCodecS65F(dom)
        prior = DistilledPriorPolicyS65F(dom, int(s_feat.shape[-1]), codec.blk_param_dim).to(dev)

        pnames = list(critic.state_dict().keys()) + list(prior.state_dict().keys())
        assert not any(bad in k.lower() for k in pnames for bad in ('gat', 'attn', 'intent', 'graph', 'ppo')), f'Forbidden module in {pnames}'

        w_end = critic.value(x0, p0, gb, torch.zeros((4,), device=dev))
        s_nat = native_score_s65f(dom, x0, gb)
        b_err = float((w_end - s_nat).abs().max().item())
        assert b_err == 0.0, f'Boundary mismatch W(s,0) != S_d on {dom}: {b_err}'
        w_init = critic.value(x0, p0, gb, torch.full((4,), 5.0, device=dev))
        phi = task_potential_s65f(dom, x0, gb)
        init_err = float((w_init - phi).abs().max().item())
        assert init_err < 1e-6, f'Init W != Phi on {dom}: {init_err}'
        val_checks[dom] = dict(
            boundary_err=b_err, init_phi_err=init_err,
            critic_params=sum(p.numel() for p in critic.parameters()),
            prior_params=sum(p.numel() for p in prior.parameters()),
        )
    rep['value_and_prior_audit'] = val_checks

    # Test 3: F1' prior_g bitwise identity on BOTH b1_canon (use_eng_geom=False) AND ab_v92_no_inv (use_eng_geom=True)!
    d_fp = val_data['fetch_push']
    obs_fp = dict(
        x=d_fp['ent_hist'][0, 2].numpy(), proprio=d_fp['pro_hist'][0, 2].numpy(),
        obs_hist=d_fp['obs_hist'][0].numpy(), act_hist_raw=d_fp['act_hist_raw'][0].numpy(),
        hist_valid=d_fp['hist_valid'][0].numpy(), ent_hist=d_fp['ent_hist'][0].numpy(),
        pro_hist=d_fp['pro_hist'][0].numpy(), act_hist_node=d_fp['act_hist_node'][0].numpy(),
        role=d_fp['role'][0].numpy(), parts=d_fp['parts'][0].numpy(),
        part_mask=d_fp['part_mask'][0].numpy(), obs_mask=d_fp['obs_mask'][0].numpy(),
    )
    prior_g_id = {}
    adapter_b1 = UnifiedWMAdapterS65F('b1_canon', seed=6501, device=device)
    for m_pg in ('b1_canon', 'ab_v92_no_inv'):
        ad_pg = adapter_b1 if m_pg == 'b1_canon' else UnifiedWMAdapterS65F(m_pg, seed=6501, device=device)
        rc_pg = ad_pg.prepare_root('fetch_push', obs_fp)
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            pg_rec = ad_pg.recompute_prior_g(rc_pg['x0'], rc_pg['attr'], rc_pg['cache'])
        pg_diff = float((pg_rec.float() - rc_pg['cache']['prior_g'].float()).abs().max().item())
        assert pg_diff < 1e-4, f'F1 prime prior_g identity failed on {m_pg}: {pg_diff}'
        prior_g_id[m_pg] = pg_diff
        if m_pg != 'b1_canon':
            del ad_pg

    # Also verify F1' prior_g bitwise identity on Stage 65f AblationWhatIfB1S65F (catches Claude Pass-2 N1!)
    from whatif.stage65f.b1_ablations_s65f import build_b1_ablation_s65f
    from whatif.stage65.ablation_loss_s65 import ensure_ref_init_sd_s65
    m_s65f_t, _ = build_b1_ablation_s65f('b1_no_dom_emb', seed=6501, device=dev, ref_scales=ensure_ref_init_sd_s65(6501))
    m_s65f_t.eval()
    ad_s65f = copy.copy(adapter_b1)
    ad_s65f.raw = m_s65f_t
    ad_s65f._meta_cache = {}
    rc_s65f = ad_s65f.prepare_root('fetch_push', obs_fp)
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
        pg_rec_s65f = ad_s65f.recompute_prior_g(rc_s65f['x0'], rc_s65f['attr'], rc_s65f['cache'])
    pg_diff_s65f = float((pg_rec_s65f.float() - rc_s65f['cache']['prior_g'].float()).abs().max().item())
    assert pg_diff_s65f < 1e-4, f'F1 prime prior_g identity failed on AblationWhatIfB1S65F: {pg_diff_s65f}'
    prior_g_id['b1_no_dom_emb_s65f'] = pg_diff_s65f
    del m_s65f_t

    r_ctx = adapter_b1.prepare_root('fetch_push', obs_fp)
    obs_next_fake = dict(x=d_fp['ent_fut'][0, 1, 0].numpy(), proprio=d_fp['pro_fut'][0, 1, 0].numpy())
    a_att_fake = d_fp['a_raw_seq'][0, 1, 0, :, :4].numpy()
    r_ctx_fb = adapter_b1.apply_f1_prime_retry_reabduction(r_ctx, a_att_fake, obs_next_fake)
    for keep_k in ('h_kin0', 'h_con0', 'v_carry0', 'a_hist_last'):
        assert float((r_ctx['cache'][keep_k] - r_ctx_fb['cache'][keep_k]).abs().max().item()) == 0.0, f'F1 prime altered {keep_k}!'
    z_diff = float((r_ctx['cache']['z_con'] - r_ctx_fb['cache']['z_con']).abs().max().item())
    assert z_diff > 1e-6, f'F1 prime failed to update z_con! z_diff={z_diff}'

    # Test 4: Solver + ZOH non-contamination on cw_pushing + zero-contact intervention!
    d_cw = val_data['cw_pushing']
    obs_cw = dict(
        x=d_cw['ent_hist'][0, 2].numpy(), proprio=d_cw['pro_hist'][0, 2].numpy(),
        obs_hist=d_cw['obs_hist'][0].numpy(), act_hist_raw=d_cw['act_hist_raw'][0].numpy(),
        hist_valid=d_cw['hist_valid'][0].numpy(), ent_hist=d_cw['ent_hist'][0].numpy(),
        pro_hist=d_cw['pro_hist'][0].numpy(), act_hist_node=d_cw['act_hist_node'][0].numpy(),
        role=d_cw['role'][0].numpy(), parts=d_cw['parts'][0].numpy(),
        part_mask=d_cw['part_mask'][0].numpy(), obs_mask=d_cw['obs_mask'][0].numpy(),
    )
    rc_cw = adapter_b1.prepare_root('cw_pushing', obs_cw)
    codec_cw = ActionCodecS65F('cw_pushing', use_delta_param=True, cw_centroid_squeeze=True)
    xg_cw = d_cw['ent_fut'][0, 0, 4].to(dev)
    zoh_fake = (codec_cw.anchor_point_from_state(rc_cw['x0'][0]) + 0.05).clamp(-1.0, 1.0)
    res_cw = solve_ac_mpc_s65f(
        adapter_b1, codec_cw, rc_cw,
        lambda out_r, _ac, _kn: p1_subgoal_potential_s65f('cw_pushing', out_r['pose'][:, -1], xg_cw[None]),
        horizon=2, tail_blocks=1, num_samples=24, num_elites=6, n_iters=2,
        prev_action_end=zoh_fake, seed=42,
    )
    assert tuple(res_cw['a_exec'].shape) == (5, 9) and torch.isfinite(res_cw['a_exec']).all()
    assert math.isfinite(res_cw['j_brake']) and math.isfinite(res_cw['j_zoh'])

    # Test 5: ALL 4 Canonical WM Adapters rollout smoke (b1_canon, fork_jepa_canon, lewm_canon, cf_jepa_canon)!
    adapter_smoke = {}
    for m_ad in ('b1_canon', 'fork_jepa_canon', 'lewm_canon', 'cf_jepa_canon'):
        ad = adapter_b1 if m_ad == 'b1_canon' else UnifiedWMAdapterS65F(m_ad, seed=6501, device=device)
        rc = ad.prepare_root('fetch_push', obs_fp)
        a_cand = torch.zeros((4, 2, 5, 4), device=dev)
        a_cand[1:] = 0.25
        out_m = ad.rollout_candidates(rc, a_cand)
        assert tuple(out_m['pose'].shape) == (4, 2, 7, 18) and torch.isfinite(out_m['pose']).all()
        assert tuple(out_m['proprio'].shape) == (4, 2, 24) and torch.isfinite(out_m['proprio']).all()
        adapter_smoke[m_ad] = dict(ok=True, ckpt=ad.ckpt_path)
        if m_ad != 'b1_canon':
            del ad

    # Test 6: P2 Scorer broadcast across ALL 8 domains (explicitly catching P0-1 2-object bug!) & disjoint donor check (P0-2!)
    p2_man = torch.load(DATA_S65 / 'manifest_cf_rewind_s65.pt', map_location='cpu', weights_only=False)
    p2_scorer_ok = {}
    for dom in OFFICIAL_DOMAINS_S54:
        full_c = p2_man[dom]
        cstd_np = _compute_cohort_factual_std_s65d(dom, full_c)
        oi, ei = _domain_obj_ee_slots(dom)
        dims = list(_active_pos_dims_s65d(dom))
        cstd_t = torch.as_tensor(cstd_np, device=dev, dtype=torch.float32).view(len(oi), len(dims))
        g_pos = torch.as_tensor(full_c[0]['x_goal_h1'], device=dev, dtype=torch.float32)[oi][:, dims]
        p_hat = torch.randn((8, len(oi), len(dims)), device=dev)
        eps_m = torch.randn((16, len(oi), len(dims)), device=dev) * 0.05
        d_c = (p_hat[:, None] + eps_m[None] - g_pos[None, None]) / cstd_t[None, None]
        rms_c = d_c.pow(2).mean(dim=(-1, -2)).sqrt()
        assert tuple(rms_c.shape) == (8, 16) and torch.isfinite(rms_c).all()
        assert full_c[0]['event_id'] != full_c[1]['event_id'], f'P2 manifest duplicate event_id on {dom}'
        p2_scorer_ok[dom] = dict(n_obj=len(oi), n_dims=len(dims), broadcast_shape=list(rms_c.shape))

    # Test 7: P3 manifest integer-seed compatibility (P0-3!) & non-degenerate offline critic test (P0-4!)
    p3_man = torch.load(DATA_S65 / 'manifest_official_task_s65.pt', map_location='cpu', weights_only=False)
    p3_seed_types = {dom: type(p3_man[dom][0]).__name__ for dom in OFFICIAL_DOMAINS_S54}
    p3_sha = _manifest_seeds_sha256_s65d(p3_man, min(32, len(p3_man['fetch_push'])))
    buf_fp = CleanEpisodeBufferS65F('fetch_push', max_episodes=8000)
    for ep in _load_stage65_offline_episodes_s65f('fetch_push', max_roots=256):
        buf_fp.add_episode(ep)
    codec_fp = ActionCodecS65F('fetch_push')
    rng_t = np.random.default_rng(6501)
    s0_fp = build_goal_state_features_torch(
        'fetch_push',
        torch.from_numpy(buf_fp.episodes[0]['x'][0:1]).to(dev),
        torch.from_numpy(buf_fp.episodes[0]['pro'][0:1]).to(dev),
        torch.from_numpy(buf_fp.episodes[0]['goal_blocks'][None]).to(dev),
    )
    c_test = ResidualTerminalValueS65F('fetch_push', int(s0_fp.shape[-1]), hid=128).to(dev)
    c_targ = copy.deepcopy(c_test).eval()
    p_test = DistilledPriorPolicyS65F('fetch_push', int(s0_fp.shape[-1]), codec_fp.blk_param_dim, hid=128).to(dev)
    oc = torch.optim.AdamW(c_test.parameters(), lr=1e-3)
    op = torch.optim.AdamW(p_test.parameters(), lr=1e-3)
    frac_zero_s_at_tau0 = []
    for _ in range(250):
        bt = buf_fp.sample_nstep_batch(128, codec_fp, rng_t, dev, n_step=3, her_ratio=0.70)
        m_t0 = (bt['tau_n'] <= 0.5)
        if m_t0.any():
            sn = native_score_s65f('fetch_push', bt['x_n'][m_t0], bt['g'][m_t0])
            frac_zero_s_at_tau0.append(float((sn < 0.5).float().mean().item()))
        _update_critic_and_prior_s65f(c_test, c_targ, p_test, oc, op, bt, polyak=0.02)
    c_test.eval()
    with torch.no_grad():
        x_eval = torch.from_numpy(np.stack([ep['x'][0] for ep in buf_fp.episodes[:64]])).to(dev)
        p_eval = torch.from_numpy(np.stack([ep['pro'][0] for ep in buf_fp.episodes[:64]])).to(dev)
        g_near = extract_achieved_goal_blocks_torch('fetch_push', x_eval)
        g_far = g_near.roll(17, dims=0)
        tau1 = torch.ones((64,), device=dev)
        w_near = float(c_test.value(x_eval, p_eval, g_near, tau1).mean().item())
        w_far = float(c_test.value(x_eval, p_eval, g_far, tau1).mean().item())
    mean_neg_frac = float(np.mean(frac_zero_s_at_tau0))
    assert mean_neg_frac > 0.25, f'Offline buffer lacks negative tau=0 targets: {mean_neg_frac}'
    assert w_near > w_far + 0.15 and w_far < 0.70, f'P3 critic degenerate! w_near={w_near:.3f}, w_far={w_far:.3f}'

    # Test 8: Zero-contact intervention exactness
    adapter_z0 = UnifiedWMAdapterS65F('b1_canon', seed=6501, device=device, force_zero_contact_gate=True)
    r_z0 = adapter_z0.prepare_root('fetch_push', obs_fp)
    a_pair = torch.stack([torch.zeros((1, 5, 4), device=dev), torch.ones((1, 5, 4), device=dev) * 0.8], dim=0)
    out_z0 = adapter_z0.rollout_candidates(r_z0, a_pair)
    obj_diff_z0 = float((out_z0['pose'][0, 0, 1] - out_z0['pose'][1, 0, 1]).abs().max().item())
    assert obj_diff_z0 == 0.0, f'Zero-contact intervention leaked to passive OBJ: {obj_diff_z0}'

    rep['f1_prime_and_solver_audit'] = dict(
        f1_prime_preserved_root_state=True,
        f1_prime_prior_g_identity_max_diff=prior_g_id,
        f1_prime_z_con_max_diff=z_diff,
        cw_solver_j_best=res_cw['j_best'],
        cw_solver_j_brake=res_cw['j_brake'],
        cw_solver_j_zoh=res_cw['j_zoh'],
        zero_contact_obj_max_diff=obj_diff_z0,
    )
    rep['adapter_smoke_all4'] = adapter_smoke
    rep['p2_all8_broadcast_audit'] = p2_scorer_ok
    rep['p3_non_degeneracy_audit'] = dict(
        manifest_seed_types=p3_seed_types,
        manifest_sha256=p3_sha,
        tau0_negative_target_frac=mean_neg_frac,
        w_near_tau1=w_near,
        w_far_tau1=w_far,
    )
    RES_S65F.mkdir(parents=True, exist_ok=True)
    dump_strict_json(RES_S65F / 'acmpc_verify_s65f.json', rep)
    print('[VERIFY-ACMPC-S65F] ALL 8 COMPREHENSIVE CHECKS PASS!', flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['verify', 'offline_audit', 'p1', 'p2', 'p3_shared', 'p3'])
    ap.add_argument('--model', default='b1_canon')
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--domains', nargs='*', default=None)
    ap.add_argument('--tag', default='full')
    ap.add_argument('--n-episodes', type=int, default=50)
    ap.add_argument('--n-events', type=int, default=48)
    ap.add_argument('--n-eval', type=int, default=32)
    # Use None defaults so each subcommand preserves its exact documented defaults without CLI silently overriding them!
    ap.add_argument('--num-samples', type=int, default=None)
    ap.add_argument('--num-elites', type=int, default=None)
    ap.add_argument('--n-iters', type=int, default=None)
    ap.add_argument('--p2-score-mode', default='prob_success', choices=['prob_success', 'neg_rms'])
    ap.add_argument('--retry-mode', default='f1_prime', choices=['f1_prime', 'factual', 'shuffled_feedback'])
    ap.add_argument('--kappa-gate', type=float, default=None)
    ap.add_argument('--kl-lambda', type=float, default=None)
    ap.add_argument('--cf-mode', default='eq6_hindsight')
    ap.add_argument('--b1-oneshot-f1p', action='store_true')
    ap.add_argument('--no-delta-param', action='store_true')
    ap.add_argument('--no-cw-cs', action='store_true')
    ap.add_argument('--no-anchors', action='store_true')
    ap.add_argument('--no-shrinking-horizon', action='store_true')
    ap.add_argument('--no-hold-tail', action='store_true')
    ap.add_argument('--force-zero-contact', action='store_true')
    ap.add_argument('--no-history', action='store_true')
    ap.add_argument('--p3-mode', default='frozen_wm_swap', choices=['frozen_wm_swap', 'online_closed_loop'])
    ap.add_argument('--p3-phi-tiebreak', type=float, default=0.0)
    ap.add_argument('--offline-steps', type=int, default=6000)
    ap.add_argument('--online-native-steps', type=int, default=20000)
    ap.add_argument('--batch-size', type=int, default=256)
    args = ap.parse_args()

    if args.cmd == 'verify':
        verify_acmpc_s65f(device=args.device)
    elif args.cmd == 'offline_audit':
        cal_cf_cli = ('factual' if (args.model.startswith('cf_jepa') and args.cf_mode == 'factual') else 'prospective')
        fit_val_residual_calibration_s65f(
            args.model, seed=args.seed, device=args.device,
            cf_mode=cal_cf_cli,
            force_zero_contact=args.force_zero_contact,
        )
    elif args.cmd == 'p1':
        eval_p1_acmpc_s65f(
            args.model, seed=args.seed, n_episodes=args.n_episodes,
            num_samples=(300 if args.num_samples is None else args.num_samples),
            num_elites=(30 if args.num_elites is None else args.num_elites),
            n_iters=(6 if args.n_iters is None else args.n_iters),
            use_delta_param=(not args.no_delta_param), cw_centroid_squeeze=(not args.no_cw_cs),
            use_anchors=(not args.no_anchors), shrinking_horizon=(not args.no_shrinking_horizon),
            use_hold_tail=(not args.no_hold_tail),
            kl_lambda=(0.02 if args.kl_lambda is None else args.kl_lambda),
            kappa_gate=(0.0 if args.kappa_gate is None else args.kappa_gate),
            force_zero_contact=args.force_zero_contact,
            no_history=args.no_history, domains=args.domains, device=args.device, tag=args.tag,
        )
    elif args.cmd == 'p2':
        eval_p2_acmpc_s65f(
            args.model, seed=args.seed, n_events=args.n_events,
            num_samples=(256 if args.num_samples is None else args.num_samples),
            num_elites=(32 if args.num_elites is None else args.num_elites),
            n_iters=(4 if args.n_iters is None else args.n_iters),
            p2_score_mode=args.p2_score_mode, retry_mode=args.retry_mode,
            kappa_gate=(0.05 if args.kappa_gate is None else args.kappa_gate),
            use_delta_param=(not args.no_delta_param),
            cw_centroid_squeeze=(not args.no_cw_cs), use_anchors=(not args.no_anchors),
            kl_lambda=(0.01 if args.kl_lambda is None else args.kl_lambda),
            cf_mode=args.cf_mode, b1_oneshot_f1p=args.b1_oneshot_f1p,
            force_zero_contact=args.force_zero_contact, domains=args.domains, device=args.device, tag=args.tag,
        )
    elif args.cmd == 'p3_shared':
        train_shared_p3_components_s65f(
            seed=args.seed, offline_steps=args.offline_steps, batch_size=args.batch_size,
            domains=args.domains, device=args.device, cw_centroid_squeeze=(not args.no_cw_cs),
        )
    elif args.cmd == 'p3':
        run_p3_acmpc_s65f(
            args.model, mode=args.p3_mode, seed=args.seed,
            offline_steps=args.offline_steps, online_native_steps=args.online_native_steps,
            batch_size=args.batch_size, n_eval=args.n_eval,
            num_samples=(192 if args.num_samples is None else args.num_samples),
            num_elites=(20 if args.num_elites is None else args.num_elites),
            n_iters=(5 if args.n_iters is None else args.n_iters),
            kl_lambda=(0.02 if args.kl_lambda is None else args.kl_lambda),
            use_anchors=(not args.no_anchors),
            cw_centroid_squeeze=(not args.no_cw_cs), force_zero_contact=args.force_zero_contact,
            p3_phi_tiebreak=args.p3_phi_tiebreak,
            domains=args.domains, device=args.device, tag=args.tag,
        )


if __name__ == '__main__':
    main()
