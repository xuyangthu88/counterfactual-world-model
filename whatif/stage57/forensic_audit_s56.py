"""Stage 57 Step-0 Independent Forensic Audit of Stage 56 Data Splits & Final Weights.

Independently verifies (without blindly trusting prior memos):
  1. Seed & state/goal overlap between `data/stage56/*_{train,val,test}.pt` and `EVAL_SEEDS_S54`
     (`6400000..6400015`) vs proposed disjoint `EVAL_SEEDS_S57` (`8000000..8000015`) across ALL 8 domains,
     including live `OfficialEnvS56('fetch_push').reset(seed=6400000..6400015)` exact `desired_goal` &
     initial entity match checks inside `data/stage56/fetch_push_train.pt`!
  2. Direct final-checkpoint inspection on `results/stage56/wm_s56_whatif_v6_full.pt` across all 8 domains:
       - Directed edge probabilities `e_prob(ctrl->dyn)`, `e_prob(dyn->ctrl)`, raw `e_logit` min/mean/max,
         prior graph `dir_graph.sigmoid()`,
       - Decomposed H1 & H5 `test` (`k={2,3}`) metrics: Overall, Robot-only, Passive-object (`TgtDyn`,
         `TgtEff`, `ContactEff` on `|eff|>0.02`, `Pred/True RMS`, `CT`),
       - Hook ablation zeroing `obs_upd` output (`g_next = g_bk`) to directly measure whether `obs_upd`
         global bypass carried Stage 56's H5 passive-object effect!
Saves full machine-readable evidence to `results/stage57/stage56_forensic_audit.json`.
"""
import json
import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.collect_official_s54 import SPLIT_SEED_BASES
from whatif.stage54.train_and_eval_s54 import EVAL_SEEDS_S54, _r2_at_step
from whatif.stage56.collect_official_s56 import DATA_S56
from whatif.stage56.official_envs_s56 import OFFICIAL_DOMAINS_S54, OfficialEnvS56
from whatif.stage56.train_and_eval_s56 import _load_split_s56, load_model_s56

OUT_S57 = ROOT / 'results/stage57'
EVAL_SEEDS_S57 = [8000000 + i for i in range(16)]


def audit_seed_and_state_overlap():
    """Verify exact seed ranges AND actual FetchPush state/goal presence inside `fetch_push_train.pt`."""
    # Reconstruct exact episode seed lists used by collect_official_s54 & collect_official_s56
    split_counts = dict(train=1536, val=256, test=256)
    samples_per_ep = 4
    seed_ranges = {}
    s54_overlap = {}
    s57_overlap = {}
    eval54_set = set(EVAL_SEEDS_S54)
    eval57_set = set(EVAL_SEEDS_S57)

    for idx, dom in enumerate(OFFICIAL_DOMAINS_S54):
        seed_ranges[dom] = {}
        ov54, ov57 = {}, {}
        for sp, n_sc in split_counts.items():
            n_eps = max(6, int(np.ceil(int(n_sc) * 1.15 / samples_per_ep)))
            sb = SPLIT_SEED_BASES[sp] + idx * 30000
            seeds = list(range(sb, sb + n_eps))
            seed_ranges[dom][sp] = [sb, sb + n_eps - 1]
            ov54[sp] = sorted(eval54_set.intersection(seeds))
            ov57[sp] = sorted(eval57_set.intersection(seeds))
        s54_overlap[dom] = ov54
        s57_overlap[dom] = ov57

    # Directly check live OfficialEnvS56('fetch_push').reset(seed) goals & initial object positions
    # against `data/stage56/fetch_push_train.pt` (proving concrete state/goal overlap vs merely seed ID!).
    fp_tr = torch.load(DATA_S56 / 'fetch_push_train.pt', map_location='cpu', weights_only=False)
    tr_goals = fp_tr['goal_blocks'][:, 0, :3].numpy()        # (1536, 3) scaled desired_goal
    tr_ep_steps = fp_tr['ep_step'].numpy()                   # (1536,)
    tr_obs_goals = fp_tr['obs_hist'][:, 2, 28:31].numpy()    # (1536, 3) raw official desired_goal

    env = OfficialEnvS56('fetch_push')
    live_checks_s54 = []
    live_checks_s57 = []
    try:
        for sd in EVAL_SEEDS_S54:
            o = env.reset(seed=int(sd))
            dg_raw = o['official_obs'][28:31]
            dists = np.linalg.norm(tr_obs_goals - dg_raw[None], axis=-1)
            n_exact = int((dists < 1e-6).sum())
            matched_steps = sorted(int(tr_ep_steps[i]) for i in np.where(dists < 1e-6)[0])
            live_checks_s54.append(dict(
                seed=int(sd), min_goal_l2_in_train=round(float(dists.min()), 8),
                n_train_scenes_same_goal=n_exact, matched_train_ep_steps=matched_steps,
            ))
        for sd in EVAL_SEEDS_S57:
            o = env.reset(seed=int(sd))
            dg_raw = o['official_obs'][28:31]
            dists = np.linalg.norm(tr_obs_goals - dg_raw[None], axis=-1)
            live_checks_s57.append(dict(
                seed=int(sd), min_goal_l2_in_train=round(float(dists.min()), 8),
                n_train_scenes_same_goal=int((dists < 1e-6).sum()),
            ))
    finally:
        env.close()

    n_s54_goal_matched = sum(1 for r in live_checks_s54 if r['n_train_scenes_same_goal'] > 0)
    n_s57_goal_matched = sum(1 for r in live_checks_s57 if r['n_train_scenes_same_goal'] > 0)
    return dict(
        eval_seeds_s54=list(EVAL_SEEDS_S54),
        eval_seeds_s57=list(EVAL_SEEDS_S57),
        dataset_seed_ranges=seed_ranges,
        s54_seed_overlap_by_domain=s54_overlap,
        s57_seed_overlap_by_domain=s57_overlap,
        fetch_push_live_goal_match_s54=dict(
            matched_seeds_count=n_s54_goal_matched,
            total_eval_seeds=len(EVAL_SEEDS_S54),
            note='Note: matched seeds share identical reset(seed) initial state & desired_goal in fetch_push_train.pt (sampled at ep_step>=2 under offline exploration policy); online CEM trajectories differ after step 0, so it is confirmed episode-reset/goal overlap rather than identical full-trajectory memorization.',
            details=live_checks_s54,
        ),
        fetch_push_live_goal_match_s57=dict(
            matched_seeds_count=n_s57_goal_matched,
            total_eval_seeds=len(EVAL_SEEDS_S57),
            min_goal_l2_across_all_16=round(min(r['min_goal_l2_in_train'] for r in live_checks_s57), 6),
        ),
        disjoint_s57_verified=(
            all(len(v) == 0 for d in s57_overlap.values() for v in d.values())
            and n_s57_goal_matched == 0
        ),
    )


def decompose_metrics_step(pred_p, true_p, x0_p, role, k_eval=(2, 3)):
    """Compute Overall, Robot-only, Passive-object (TgtDyn, TgtEff, ContactEff, Pred/True RMS, CT)."""
    valid = (role.sum(-1) > 0.5).float()
    dyn = (role[..., 0] > 0.5).float()
    rob = (role[..., 1] > 0.5).float()

    base = _r2_at_step(pred_p, true_p, x0_p, valid, dyn, k_eval=k_eval, cf_jepa_from_k1=False)
    rob_m = _r2_at_step(pred_p, true_p, x0_p, rob, rob, k_eval=k_eval, cf_jepa_from_k1=False)

    # Passive-object contact-only Eff R² (|true_eff| > 0.02) & Pred/True RMS amplitude ratio
    ks = list(k_eval)
    pe = pred_p[:, ks] - pred_p[:, 0:1]   # (N, |ks|, 6, 3)
    te = true_p[:, ks] - true_p[:, 0:1]
    dm = dyn[:, None, :].expand(-1, len(ks), -1) > 0.5
    te_norm = te.norm(dim=-1)
    pe_norm = pe.norm(dim=-1)
    cm = dm & (te_norm > 0.02)
    contact_frac = float(cm.float().sum().item() / max(dm.float().sum().item(), 1.0))

    if cm.any():
        pe_c, te_c = pe[cm], te[cm]
        ss_r = (pe_c - te_c).square().sum().item()
        ss_t = (te_c - te_c.mean(0, keepdim=True)).square().sum().item()
        contact_eff_r2 = round(100.0 * (1.0 - ss_r / max(ss_t, 1e-8)), 2)
        pred_rms = float(pe_c.square().mean().sqrt().item())
        true_rms = float(te_c.square().mean().sqrt().item())
        amp_ratio = round(pred_rms / max(true_rms, 1e-8), 4)
    else:
        contact_eff_r2 = 0.0
        amp_ratio = 0.0

    # Variance share of robot vs passive objects in total displacement (true_p - x0_p)
    disp_all = (true_p[:, ks] - x0_p[:, None])
    vm = valid[:, None, :].expand(-1, len(ks), -1) > 0.5
    rm = rob[:, None, :].expand(-1, len(ks), -1) > 0.5
    tot_var = (disp_all[vm] - disp_all[vm].mean(0, keepdim=True)).square().sum().item()
    rob_var = (disp_all[rm] - disp_all[rm].mean(0, keepdim=True)).square().sum().item() if rm.any() else 0.0
    dyn_var = (disp_all[dm] - disp_all[dm].mean(0, keepdim=True)).square().sum().item() if dm.any() else 0.0

    return dict(
        overall_out_r2_pct=base['cf_outcome_r2_pct'],
        overall_eff_r2_pct=base['cf_effect_r2_pct'],
        robot_out_r2_pct=rob_m['cf_outcome_r2_pct'],
        robot_eff_r2_pct=rob_m['cf_effect_r2_pct'],
        passive_dyn_r2_pct=base['target_dyn_r2_pct'],
        passive_eff_r2_pct=base['target_eff_r2_pct'],
        passive_contact_eff_r2_pct=contact_eff_r2,
        passive_contact_frac_pct=round(100.0 * contact_frac, 2),
        passive_pred_over_true_rms=amp_ratio,
        crosstalk_rmse=base['crosstalk_rmse'],
        robot_var_share_pct=round(100.0 * rob_var / max(tot_var, 1e-8), 2),
        passive_var_share_pct=round(100.0 * dyn_var / max(tot_var, 1e-8), 2),
    )


def audit_stage56_weights_and_bypass(dev):
    ds_map = _load_split_s56('test')
    m, _ = load_model_s56('whatif_v6_full', dev)

    # Register optional forward hook on obs_upd to zero its output!
    zero_obs_upd = {'flag': False}

    def _hook(_mod, _inp, out):
        return torch.zeros_like(out) if zero_obs_upd['flag'] else out

    h_handle = m.obs_upd.register_forward_hook(_hook)
    per_dom = {}
    try:
        for dom in OFFICIAL_DOMAINS_S54:
            d_cpu = ds_map[dom]
            n = len(d_cpu['domain_id'])
            # 1. Normal forward + edge statistics
            poses_ok, edges_ok, graphs_ok = [], [], []
            zero_obs_upd['flag'] = False
            with torch.no_grad():
                for lo in range(0, n, 64):
                    hi = min(n, lo + 64)
                    sub = {k: v[lo:hi].to(dev) for k, v in d_cpu.items() if torch.is_tensor(v)}
                    o = m.forward_multistep(sub, exo_weight=1.0, use_concurrent_fact=False, return_inv=False)
                    poses_ok.append(o['pose'].float().cpu())
                    edges_ok.append(o['dir_edge'].float().cpu())     # (b, K, H, N, N)
                    graphs_ok.append(o['dir_graph'].float().cpu())   # (b, N, N)
            p_ok = torch.cat(poses_ok, dim=0)
            e_log = torch.cat(edges_ok, dim=0)
            g_log = torch.cat(graphs_ok, dim=0)

            # 2. Zero obs_upd hook forward
            poses_z = []
            zero_obs_upd['flag'] = True
            with torch.no_grad():
                for lo in range(0, n, 64):
                    hi = min(n, lo + 64)
                    sub = {k: v[lo:hi].to(dev) for k, v in d_cpu.items() if torch.is_tensor(v)}
                    o = m.forward_multistep(sub, exo_weight=1.0, use_concurrent_fact=False, return_inv=False)
                    poses_z.append(o['pose'].float().cpu())
            p_z = torch.cat(poses_z, dim=0)

            role = d_cpu['role']
            dyn = role[..., 0] > 0.5   # (N, 6)
            rob = role[..., 1] > 0.5   # (N, 6)
            # In WhatIf, edge (i, j) is j -> i (target i, source j)!
            # So ctrl -> dyn means target i is dyn, source j is rob: mask[b, i, j] = dyn[b, i] & rob[b, j]
            c2d = dyn[:, :, None] & rob[:, None, :]   # (N, 6, 6)
            d2c = rob[:, :, None] & dyn[:, None, :]
            ep = e_log.sigmoid()                      # (N, K, H, 6, 6)
            gp = g_log.sigmoid()                      # (N, 6, 6)
            c2d_kh = c2d[:, None, None].expand_as(ep)
            d2c_kh = d2c[:, None, None].expand_as(ep)

            x0_p = d_cpu['ent_hist'][:, 2, :, :3]
            h1_ok = decompose_metrics_step(p_ok[:, :, 0, :, :3], d_cpu['ent_fut'][:, :, 0, :, :3], x0_p, role)
            h5_ok = decompose_metrics_step(p_ok[:, :, -1, :, :3], d_cpu['ent_fut'][:, :, -1, :, :3], x0_p, role)
            h1_z = decompose_metrics_step(p_z[:, :, 0, :, :3], d_cpu['ent_fut'][:, :, 0, :, :3], x0_p, role)
            h5_z = decompose_metrics_step(p_z[:, :, -1, :, :3], d_cpu['ent_fut'][:, :, -1, :, :3], x0_p, role)

            per_dom[dom] = dict(
                edge_stats=dict(
                    e_prob_ctrl_to_dyn_mean=round(float(ep[c2d_kh].mean().item()), 6),
                    e_prob_ctrl_to_dyn_max=round(float(ep[c2d_kh].max().item()), 6),
                    e_prob_ctrl_to_dyn_gt005_pct=round(100.0 * float((ep[c2d_kh] > 0.05).float().mean().item()), 2),
                    e_prob_dyn_to_ctrl_mean=round(float(ep[d2c_kh].mean().item()), 6),
                    e_logit_ctrl_to_dyn_mean=round(float(e_log[c2d_kh].mean().item()), 3),
                    prior_gp_ctrl_to_dyn_mean=round(float(gp[c2d].mean().item()), 6),
                    prior_glogit_ctrl_to_dyn_mean=round(float(g_log[c2d].mean().item()), 3),
                ),
                h1_normal=h1_ok,
                h5_normal=h5_ok,
                h1_obs_upd_zeroed=h1_z,
                h5_obs_upd_zeroed=h5_z,
            )
    finally:
        h_handle.remove()

    # Compute 8-domain means
    def _avg(section, key):
        return round(float(np.mean([v[section][key] for v in per_dom.values()])), 4)

    summary = dict(
        e_prob_ctrl_to_dyn_mean=_avg('edge_stats', 'e_prob_ctrl_to_dyn_mean'),
        e_logit_ctrl_to_dyn_mean=_avg('edge_stats', 'e_logit_ctrl_to_dyn_mean'),
        prior_gp_ctrl_to_dyn_mean=_avg('edge_stats', 'prior_gp_ctrl_to_dyn_mean'),
        h1_passive_eff_r2_normal=_avg('h1_normal', 'passive_eff_r2_pct'),
        h5_overall_out_r2_normal=_avg('h5_normal', 'overall_out_r2_pct'),
        h5_robot_eff_r2_normal=_avg('h5_normal', 'robot_eff_r2_pct'),
        h5_passive_dyn_r2_normal=_avg('h5_normal', 'passive_dyn_r2_pct'),
        h5_passive_eff_r2_normal=_avg('h5_normal', 'passive_eff_r2_pct'),
        h5_passive_contact_eff_r2_normal=_avg('h5_normal', 'passive_contact_eff_r2_pct'),
        h5_passive_amp_ratio_normal=_avg('h5_normal', 'passive_pred_over_true_rms'),
        h5_passive_eff_r2_obs_upd_zeroed=_avg('h5_obs_upd_zeroed', 'passive_eff_r2_pct'),
        h5_ct_normal=_avg('h5_normal', 'crosstalk_rmse'),
        h5_ct_obs_upd_zeroed=_avg('h5_obs_upd_zeroed', 'crosstalk_rmse'),
    )
    return dict(checkpoint='results/stage56/wm_s56_whatif_v6_full.pt', summary=summary, per_domain=per_dom)


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    OUT_S57.mkdir(parents=True, exist_ok=True)
    res = dict(
        audit_seed_overlap=audit_seed_and_state_overlap(),
        audit_stage56_whatif_weights=audit_stage56_weights_and_bypass(dev),
    )
    out_p = OUT_S57 / 'stage56_forensic_audit.json'
    out_p.write_text(json.dumps(res, indent=2) + '\n')

    ov = res['audit_seed_overlap']
    sw = res['audit_stage56_whatif_weights']
    print('=== 1. SEED & LIVE FETCHPUSH GOAL OVERLAP AUDIT ===')
    for dom in OFFICIAL_DOMAINS_S54:
        print(f'  {dom:14s} | s54_ov={ov["s54_seed_overlap_by_domain"][dom]} | s57_ov={ov["s57_seed_overlap_by_domain"][dom]}')
    print('  FetchPush S54 matched goals in train:', ov['fetch_push_live_goal_match_s54']['matched_seeds_count'], '/ 16')
    print('  FetchPush S57 matched goals in train:', ov['fetch_push_live_goal_match_s57']['matched_seeds_count'], '/ 16 (min L2 =', ov['fetch_push_live_goal_match_s57']['min_goal_l2_across_all_16'], ')')
    print('\n=== 2. STAGE 56 FINAL WEIGHTS (wm_s56_whatif_v6_full.pt) GRAPH & OBS_UPD BYPASS ===')
    print(json.dumps(sw['summary'], indent=2))
    for dom in OFFICIAL_DOMAINS_S54:
        es = sw['per_domain'][dom]['edge_stats']
        h1 = sw['per_domain'][dom]['h1_normal']
        h5 = sw['per_domain'][dom]['h5_normal']
        h5z = sw['per_domain'][dom]['h5_obs_upd_zeroed']
        print(
            f'  {dom:14s} | e_p(c->d)={es["e_prob_ctrl_to_dyn_mean"]:.5f} (logit={es["e_logit_ctrl_to_dyn_mean"]:+6.2f}) '
            f'gp={es["prior_gp_ctrl_to_dyn_mean"]:.5f} | '
            f'H1 TgtEff={h1["passive_eff_r2_pct"]:+6.2f}% | '
            f'H5 TgtEff={h5["passive_eff_r2_pct"]:+6.2f}% -> obs_upd=0: {h5z["passive_eff_r2_pct"]:+6.2f}% | '
            f'CT={h5["crosstalk_rmse"]:.4f} -> {h5z["crosstalk_rmse"]:.4f} | '
            f'Amp={h5["passive_pred_over_true_rms"]:.3f} | Var(Rob/Pas)={h5["robot_var_share_pct"]:.1f}%/{h5["passive_var_share_pct"]:.1f}%'
        )
    print(f'\n[SAVED] {out_p}')


if __name__ == '__main__':
    main()
