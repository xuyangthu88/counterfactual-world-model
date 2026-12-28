"""Stage 65m Task 1: Deconfounded Physical Abduction Evaluator (Fixes `eval_abduct_5x_s65l.py` Confounded Donor).

Resolves the confounding flaw in Stage 65l's `eval_abduct_5x_s65l.py` (where sampling a donor `j` from a different
episode simultaneously changed root pose, velocity, contact phase, AND physical parameters, so `posthoc - wrong_phys`
could NOT be purely attributed to physical identification!).

Provides TWO complementary, strictly deconfounded evaluation protocols:

  1. **Protocol 1A — Exact Same-Root Kinematics-Matched Physics-Twin Counterfactual (`phys_twin_eval_s65m.pt`)**:
       - Collects `128` roots/domain x 8 domains = `1,024` paired simulator physics twins on strictly disjoint test seeds.
       - At every root `s_t`, BOTH the true physics `psi_true` and opposite-regime twin wrong physics `psi_twin != psi_true`
         share the **EXACT SAME simulator snapshot `s_t`** (verified via live physics-engine state readback AND
         independent unrestored vs restored simulator null-twin replay diff `== 0.0`), pre-root history `H_t`,
         AND factual action block `a_0`, differing **EXCLUSIVELY** in the episode physics parameters
         (passive-object mass/inertia + contact-pair friction `psi_true` vs `psi_twin`) when executing `a_0`!
       - Abducts `z_true^{(0)} = A_theta(H_t, a_0, s_{t+1}^{(0, true)})` vs
         `z_twin^{(0)} = A_theta(H_t, a_0, s_{t+1}^{(0, twin)})` (with consistent `prior_g` recomputation at `x_t`),
         and scores ONLY unobserved branches `b in {1, 2}` under `psi_true`!
       - Also verifies an exact Null-Twin sanity check (`psi_twin == psi_true => max_abs_diff == 0.0`) and reports
         both `all_roots` and `phys_excited_f0` (roots where `||p_obj^{(0,true)} - p_obj^{(0,twin)}|| > tau_exc`,
         guaranteeing the factual transition carried genuine physical identifiability!).

  2. **Protocol 1B — Kinematics-Matched Same-Physics vs Diff-Physics Donor Decomposition on Any `test_phys_*` Split**:
       - For existing/new `test_phys_id` and `test_phys_ood` splits (where re-simulation is not available), pairs each
         root `i` with TWO kinematics-and-contact-phase-matched donors (`j_same_phys` with matched physics, and
         `j_diff_phys` with genuinely different physics `||dp||_inf > min_phys_linf` caliper-matched in kinematic distance!).
       - Explicitly decomposes:
           * `kin_confound_gap = Score(self_posthoc) - Score(same_phys_kin_matched_donor)` (pure kinematic/phase mismatch!)
           * `net_pure_phys_gap = Score(same_phys_kin_matched_donor) - Score(diff_phys_kin_matched_donor)` (net physical attribution!)
           * `legacy_confounded_gap = Score(self_posthoc) - Score(unmatched_diff_ep_donor)` (old Stage 65l metric for contrast!).
"""
import argparse
import fcntl
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage57.official_envs_s57 import (
    ACT_DIM_NODE_S57,
    N_SLOTS_S57,
    PROPRIO_DIM_S57,
    STATE_DIM_S57,
    block_raw_to_pure_graph_node_action,
    pad_act_block_s57,
)
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage59.collect_official_s59 import _sample_action_block_s59
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59, GOAL_TOL_PHYS_S59, OFFICIAL_SPEC_S59
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage63.collect_official_s63 import _sample_block1_forks
from whatif.stage63.train_and_eval_s63 import _r2_flat
from whatif.stage65g.collect_physrand_1m_s65g import _sample_behavior_block_s65g
from whatif.stage65g.train_scale_phys_s65g import load_stage65g_eval_split
from whatif.stage65l_abduct_ctrl.abduct_loss_s65l import (
    PROSPECTIVE_INPUT_WHITELIST_S65L,
    abduct_posthoc_factual_cache_s65l,
    recompute_prior_g_s65l,
    rollout_cross_branch_given_f_s65l,
)
from whatif.stage65l_abduct_ctrl.eval_abduct_5x_s65l import (
    _select_wrong_physics_donor_indices_s65l,
    load_any_eval_model_s65l,
)
from whatif.stage65l_abduct_ctrl.gpu_health_s65l import resolve_and_assert_cuda_gpu_s65l
from whatif.stage65m_seven import DATA_S65M, HIST_FRAMES_6_S65M, HIST_STEPS_6_S65M, RES_S65M
from whatif.stage65m_seven.collect_wide_phys_6hist_s65m import (
    OfficialEnvWidePhysS65M,
    SEED_BASES_S65M,
    _build_6step_history_window,
    sample_wide_physics_s65m,
)

PHYS_TWIN_EVAL_PATH_S65M = DATA_S65M / 'eval_splits' / 'phys_twin_eval_s65m.pt'


def _make_opposite_twin_physics_s65m(domain: str, phys_true: dict, rng: np.random.Generator) -> dict:
    """Construct a physically opposite hidden-physics twin `psi_twin` strictly separated from `psi_true`."""
    ms_t = float(phys_true['mass_scale'])
    fs_t = float(phys_true['friction_scale'])
    mr_t = float(phys_true['moment_ratio'])
    pf_t = float(phys_true['pusht_friction'])

    # Map low-mass -> high-mass and high-mass -> low-mass inside wide physics support so ||dp|| is substantial!
    def _log_u(lo, hi):
        return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))

    ms_w = _log_u(3.2, 5.0) if ms_t < 1.6 else _log_u(0.50, 0.75)
    if domain == 'pusht':
        mr_w = _log_u(1.5, 2.0) if mr_t < 1.0 else _log_u(0.50, 0.70)
        pf_w = float(rng.uniform(0.24, 0.35)) if pf_t < 0.16 else float(rng.uniform(0.02, 0.08))
        return dict(mass_scale=ms_w, friction_scale=1.0, moment_ratio=mr_w, pusht_friction=pf_w, is_nominal=False)

    if domain == 'fetch_slide':
        fs_w = _log_u(1.7, 2.5) if fs_t < 1.0 else _log_u(0.35, 0.55)
    else:
        fs_w = _log_u(1.5, 2.2) if fs_t < 1.0 else _log_u(0.35, 0.55)
    return dict(mass_scale=ms_w, friction_scale=fs_w, moment_ratio=1.0, pusht_friction=0.0, is_nominal=False)


def _worker_collect_phys_twin_s65m(args):
    domain, seeds, n_target = args
    h_len = 5
    adim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
    dom_id = DOMAIN_TO_ID[domain]
    env = OfficialEnvWidePhysS65M(domain, frameskip=BLOCK_STEPS_S59)
    recs = []
    try:
        for s in seeds:
            if len(recs) >= n_target:
                break
            rng = np.random.default_rng(int(s) * 23 + 65101)
            phys_true = sample_wide_physics_s65m(domain, 'id_rand', rng)
            phys_twin = _make_opposite_twin_physics_s65m(domain, phys_true, rng)
            obs = env.reset_with_physics_s65m(int(s), phys_true)

            max_fork_t = max(2, env.max_steps - h_len)
            cand_ts = list(range(2, min(max_fork_t + 1, 18)))
            rng.shuffle(cand_ts)
            chosen_ts = sorted(cand_ts[:min(4, len(cand_ts))])

            cur_t = 0
            ep_done = False
            ep_style = int(rng.integers(0, 3))
            obs_buf = [env._last_obs.copy()]
            ent_buf = [obs['x'].copy()]
            pro_buf = [obs['proprio'].copy()]
            act_buf = []

            for tgt_t in chosen_ts:
                if len(recs) >= n_target:
                    break
                while cur_t < tgt_t:
                    a_blk = _sample_behavior_block_s65g(domain, obs, rng, cur_t, use_expert=True, style=ep_style)
                    obs, _, term, trunc, info = env.step(a_blk)
                    if term or trunc or int(info.get('exec_len', BLOCK_STEPS_S59)) < BLOCK_STEPS_S59:
                        ep_done = True
                        break
                    cur_t += 1
                    obs_buf.append(env._last_obs.copy())
                    ent_buf.append(obs['x'].copy())
                    pro_buf.append(obs['proprio'].copy())
                    act_buf.append(a_blk)
                if ep_done or cur_t < 2 or env.step_count > env.max_steps - h_len:
                    break

                # Capture EXACT root snapshot `s_t` + LIVE physics-engine state (NEVER cached `_last_ent`!)
                snap_root = env.snapshot()
                live_state_root = env.readback_live_sim_state()
                obs_b0 = obs
                a_f0_list = []
                for hi in range(h_len):
                    a_h = _sample_behavior_block_s65g(domain, obs_b0, rng, cur_t + hi, use_expert=True, style=ep_style)
                    a_f0_list.append(a_h)
                    if hi < h_len - 1:
                        obs_b0, _, tm0, tr0, _ = env.step(a_h)
                        if tm0 or tr0:
                            for _ in range(hi + 1, h_len):
                                a_f0_list.append(a_h.copy())
                            break
                env.restore(snap_root)
                a_f0 = np.stack(a_f0_list, axis=0).astype(np.float32)
                a1_blk0, _ = _sample_block1_forks(a_f0[0], None, rng, domain)
                a2_blk0 = _sample_action_block_s59(
                    domain, obs, rng, mode=('contact' if float(rng.random()) < 0.70 else 'uniform'),
                    style=(ep_style + 1) % 3,
                ).astype(np.float32)
                a_f1, a_f2 = a_f0.copy(), a_f0.copy()
                a_f1[0], a_f2[0] = a1_blk0, a2_blk0
                a_seqs = np.stack([a_f0, a_f1, a_f2], axis=0)  # (3, 5, 5, adim)

                # 1. Execute K=3 sibling forks under TRUE physics `psi_true`
                _, ent_fut_true, pro_fut_true, _, _, _, _, val_fut_true, gtc_fut_true = env.rollout_fork_trajectories(a_seqs)
                if float(val_fut_true[:, 0].min()) < 0.5:
                    continue

                # 2. REAL Simulator Null-Twin Replay Check: restore root `s_t`, read LIVE physics-engine state directly
                #    (NOT cached `_last_ent`!), re-apply TRUE physics `psi_true`, execute EXACT same `a_f0[0]`, and check replay!
                env.restore(snap_root)
                live_after_restore_null = env.readback_live_sim_state()
                root_restore_diff = float(np.max(np.abs(live_after_restore_null - live_state_root)))
                assert root_restore_diff == 0.0, f'{domain}: LIVE sim state restore diff={root_restore_diff}'
                env.apply_physics_inplace_no_reset(phys_true)
                obs_null_next, _, tm_nu, tr_nu, info_null = env.step(a_f0[0])
                if int(info_null.get('exec_len', 0)) != BLOCK_STEPS_S59 or tm_nu or tr_nu:
                    env.restore(snap_root)
                    env.apply_physics_inplace_no_reset(phys_true)
                    continue
                sim_null_twin_f0_diff = float(np.max(np.abs(obs_null_next['x'].astype(np.float32) - ent_fut_true[0, 0])))
                assert sim_null_twin_f0_diff < 1e-4, f'{domain}: simulator null-twin replay diff too large: {sim_null_twin_f0_diff}'

                # 3. Restore EXACT SAME root snapshot `s_t`, verify LIVE state again, swap physics IN PLACE to `psi_twin != psi_true`
                #    (passive mass/inertia + contact-pair friction), and execute the EXACT SAME factual block `a_f0[0]`!
                env.restore(snap_root)
                live_before_swap = env.readback_live_sim_state()
                root_restore_diff = max(root_restore_diff, float(np.max(np.abs(live_before_swap - live_state_root))))
                assert root_restore_diff == 0.0, f'{domain}: LIVE sim state pre-swap diff={root_restore_diff}'
                env.apply_physics_inplace_no_reset(phys_twin)
                obs_twin_next, _, tm_tw, tr_tw, info_twin = env.step(a_f0[0])
                ent_fut_twin_f0 = obs_twin_next['x'].astype(np.float32).copy()
                pro_fut_twin_f0 = obs_twin_next['proprio'].astype(np.float32).copy()
                # Strictly check actual `exec_len == BLOCK_STEPS_S59` and non-truncated! (Never accept truncated blocks!)
                twin_full_block_ok = (int(info_twin.get('exec_len', 0)) == BLOCK_STEPS_S59) and (not tm_tw) and (not tr_tw)

                # Restore back to true physics & root snapshot so episode continuation remains clean under `psi_true`!
                env.restore(snap_root)
                env.apply_physics_inplace_no_reset(phys_true)
                if not twin_full_block_ok:
                    continue

                _, ent_h7, pro_h7, act_h6, h_val7 = _build_6step_history_window(obs_buf, ent_buf, pro_buf, act_buf, adim)
                a_hist_node = block_raw_to_pure_graph_node_action(domain, act_h6)
                a_node_seq = block_raw_to_pure_graph_node_action(domain, a_seqs)
                is_obj = obs['role'][:, 0] > 0.5
                twin_f0_obj_diff = float(np.linalg.norm(ent_fut_true[0, 0, is_obj, :3] - ent_fut_twin_f0[is_obj, :3], axis=-1).max())

                recs.append(dict(
                    ent_hist=ent_h7.astype(np.float32),
                    pro_hist=pro_h7.astype(np.float32),
                    act_hist_node=a_hist_node.astype(np.float32),
                    hist_valid=h_val7.astype(np.float32),
                    a_node_seq=a_node_seq.astype(np.float32),
                    ent_fut=ent_fut_true.astype(np.float32),
                    pro_fut=pro_fut_true.astype(np.float32),
                    valid_step_fut=val_fut_true.astype(np.float32),
                    gt_contact_fut=gtc_fut_true.astype(np.float32),
                    # Exact same-root physics-twin factual block-0 response under `psi_twin`:
                    ent_fut_twin_f0=ent_fut_twin_f0,
                    pro_fut_twin_f0=pro_fut_twin_f0,
                    twin_f0_obj_diff_scaled=float(twin_f0_obj_diff),
                    root_restore_diff=float(root_restore_diff),
                    sim_null_twin_f0_diff=float(sim_null_twin_f0_diff),
                    role=obs['role'].astype(np.float32),
                    parts=obs['parts'].astype(np.float32),
                    part_mask=obs['part_mask'].astype(np.float32),
                    domain_id=int(dom_id),
                    ep_seed=int(s),
                    ep_step=int(cur_t),
                    phys_params_true=np.array([
                        phys_true['mass_scale'], phys_true['friction_scale'],
                        phys_true['moment_ratio'], phys_true['pusht_friction'],
                    ], dtype=np.float32),
                    phys_params_twin=np.array([
                        phys_twin['mass_scale'], phys_twin['friction_scale'],
                        phys_twin['moment_ratio'], phys_twin['pusht_friction'],
                    ], dtype=np.float32),
                ))
    finally:
        env.close()
    return recs


def collect_phys_twin_eval_s65m(n_per_dom: int = 128, n_workers: int = 32, force: bool = False) -> Path:
    """Collect frozen Exact Same-Root Physics-Twin Evaluation Suite across all 8 domains."""
    PHYS_TWIN_EVAL_PATH_S65M.parent.mkdir(parents=True, exist_ok=True)
    if PHYS_TWIN_EVAL_PATH_S65M.exists() and not force:
        d = torch.load(PHYS_TWIN_EVAL_PATH_S65M, map_location='cpu', weights_only=False)
        if all(dom in d and int(len(d[dom]['domain_id'])) == int(n_per_dom) for dom in OFFICIAL_DOMAINS_S54):
            print(f'[SKIP-PHYS-TWIN] {PHYS_TWIN_EVAL_PATH_S65M} (n={n_per_dom}/dom)', flush=True)
            return PHYS_TWIN_EVAL_PATH_S65M

    t0 = time.monotonic()
    out = {}
    for dom in OFFICIAL_DOMAINS_S54:
        s_base = SEED_BASES_S65M['phys_twin_eval'] + DOMAIN_TO_ID[dom] * 100_000
        n_eps = int(n_per_dom) * 2 + 64
        all_seeds = list(range(s_base, s_base + n_eps))
        n_w = min(int(n_workers), 16)
        chunks = [all_seeds[i::n_w] for i in range(n_w)]
        per_w = int(math.ceil(n_per_dom / n_w)) + 2
        recs = []
        with ProcessPoolExecutor(max_workers=n_w) as ex:
            for part in ex.map(_worker_collect_phys_twin_s65m, [(dom, ch, per_w) for ch in chunks if ch]):
                recs.extend(part)
        recs.sort(key=lambda r: (r['ep_seed'], r['ep_step']))
        assert len(recs) >= int(n_per_dom), f'{dom}: collected only {len(recs)}/{n_per_dom} twins'
        chosen = recs[:int(n_per_dom)]
        packed = {}
        for k in chosen[0].keys():
            if isinstance(chosen[0][k], int):
                packed[k] = torch.tensor([r[k] for r in chosen], dtype=torch.long)
            elif isinstance(chosen[0][k], float):
                packed[k] = torch.tensor([r[k] for r in chosen], dtype=torch.float32)
            else:
                packed[k] = torch.from_numpy(np.stack([r[k] for r in chosen], axis=0))
        out[dom] = packed
        sc_p = float(GOAL_TOL_PHYS_S59[dom]['scale_to_phys'])
        d_phys = packed['twin_f0_obj_diff_scaled'].numpy() * sc_p
        tau_exc = 3.0 if dom == 'pusht' else 0.005  # 3px or 5mm physical response divergence
        exc_rate = float((d_phys >= tau_exc).mean())
        print(
            f'[PHYS-TWIN-S65M] {dom:14s}: N={n_per_dom} excited_f0(>={tau_exc})={exc_rate*100:5.1f}% '
            f'med_diff={np.median(d_phys):.4f} max_diff={np.max(d_phys):.4f}',
            flush=True,
        )

    tmp_p = PHYS_TWIN_EVAL_PATH_S65M.with_name(f'{PHYS_TWIN_EVAL_PATH_S65M.name}.pid{os.getpid()}.tmp')
    torch.save(out, tmp_p)
    os.replace(tmp_p, PHYS_TWIN_EVAL_PATH_S65M)
    print(f'[SAVED-PHYS-TWIN] {PHYS_TWIN_EVAL_PATH_S65M} ({time.monotonic()-t0:.1f}s)', flush=True)
    return PHYS_TWIN_EVAL_PATH_S65M


def _slice_hist_for_model(d_batch: dict, model) -> dict:
    """Adapt 6-step (7-frame) eval tensors cleanly to either 2-step (3-frame) or 6-step (7-frame) models."""
    want_steps = int(getattr(model, 'hist_steps', 2))
    want_frames = want_steps + 1
    cur_frames = int(d_batch['ent_hist'].shape[1])
    if cur_frames == want_frames:
        return d_batch
    assert cur_frames >= want_frames, f'Dataset has only {cur_frames} hist frames, model requires {want_frames}!'
    b2 = dict(d_batch)
    b2['ent_hist'] = d_batch['ent_hist'][:, -want_frames:]
    b2['pro_hist'] = d_batch['pro_hist'][:, -want_frames:]
    b2['act_hist_node'] = d_batch['act_hist_node'][:, -want_steps:]
    if 'hist_valid' in d_batch:
        b2['hist_valid'] = d_batch['hist_valid'][:, -want_frames:]
    return b2


def _posthoc_abduct_one_f0(model, b_sub: dict, x_f0_next: torch.Tensor, pro_f0_next: torch.Tensor):
    """Unified post-hoc factual-branch-0 abduction supporting both Stage 65l B1 models and Stage 65m (6-hist / PWSB) models!"""
    if hasattr(model, 'abduct_posthoc_factual_cache_s65m'):
        attr, valid = extract_attr_s57(b_sub)
        cache_pre = model.abduct_cached(
            b_sub['ent_hist'], b_sub['pro_hist'], b_sub['act_hist_node'], attr, valid, b_sub['domain_id'],
            prev_mem=None, hist_valid=b_sub.get('hist_valid', None),
        )
        fact_v = b_sub['valid_step_fut'][:, 0, 0].to(b_sub['ent_hist'].dtype)
        cache_f = model.abduct_posthoc_factual_cache_s65m(
            x_root=b_sub['ent_hist'][:, -1], pro_root=b_sub['pro_hist'][:, -1],
            x_fact_next=x_f0_next, pro_fact_next=pro_f0_next,
            a_fact_blk0=b_sub['a_node_seq'][:, 0, 0], fact_valid=fact_v,
            attr=attr, valid=valid, dom_id=b_sub['domain_id'], cache_pre=cache_pre,
        )
        return cache_pre, cache_f, attr, valid

    # Legacy Stage 65l `AblationWhatIfB1S65F` path
    attr, valid = extract_attr_s57(b_sub)
    cache_pre = model.abduct_cached(
        b_sub['ent_hist'], b_sub['pro_hist'], b_sub['act_hist_node'], attr, valid, b_sub['domain_id'],
        prev_mem=None, hist_valid=b_sub.get('hist_valid', None),
    )
    fact_v = b_sub['valid_step_fut'][:, 0, 0].to(b_sub['ent_hist'].dtype)
    cache_f = abduct_posthoc_factual_cache_s65l(
        model,
        x_root=b_sub['ent_hist'][:, -1], pro_root=b_sub['pro_hist'][:, -1],
        x_fact_next=x_f0_next, pro_fact_next=pro_f0_next,
        a_fact_blk0=b_sub['a_node_seq'][:, 0, 0], fact_valid=fact_v,
        attr=attr, valid=valid, dom_id=b_sub['domain_id'], cache_pre=cache_pre,
    )
    return cache_pre, cache_f, attr, valid


def _score_b12_modes(pose_modes: Dict[str, torch.Tensor], x0: torch.Tensor, pt: torch.Tensor,
                     vs: torch.Tensor, vf0: torch.Tensor, is_obj: torch.Tensor, is_ee: torch.Tensor,
                     subset_mask: Optional[torch.Tensor] = None) -> dict:
    """Compute standardized H1 & H5 displacement and counterfactual effect metrics on unobserved branches b in {1, 2}."""
    out = {}
    for h_idx, h_tag in ((0, 'H1'), (4, 'H5')):
        v_h = vs[:, :, h_idx] & vf0[:, None]
        v_pair = vs[:, 0, h_idx] & vs[:, 1, h_idx] & vf0
        if subset_mask is not None:
            v_h = v_h & subset_mask[:, None]
            v_pair = v_pair & subset_mask
        n_pairs = int(v_pair.sum().item())
        rec = dict(n_valid_unobs_pairs=n_pairs)
        if n_pairs < 2:
            out[h_tag] = rec
            continue
        for mname, pp in pose_modes.items():
            dp_p = (pp[:, :, h_idx, is_obj, :3] - x0[:, :, is_obj, :3])[v_h]
            dp_t = (pt[:, :, h_idx, is_obj, :3] - x0[:, :, is_obj, :3])[v_h]
            ee_p = (pp[:, :, h_idx, is_ee, :3] - x0[:, :, is_ee, :3])[v_h]
            ee_t = (pt[:, :, h_idx, is_ee, :3] - x0[:, :, is_ee, :3])[v_h]
            ef_p = (pp[:, 0, h_idx, is_obj, :3] - pp[:, 1, h_idx, is_obj, :3])[v_pair]
            ef_t = (pt[:, 0, h_idx, is_obj, :3] - pt[:, 1, h_idx, is_obj, :3])[v_pair]
            rec[mname] = dict(
                obj_disp_rmse=float((dp_p - dp_t).pow(2).mean().sqrt().item()),
                obj_disp_r2=float(_r2_flat(dp_p, dp_t)),
                ee_disp_rmse=float((ee_p - ee_t).pow(2).mean().sqrt().item()),
                obj_eff_rmse=float((ef_p - ef_t).pow(2).mean().sqrt().item()),
                obj_eff_r2=float(_r2_flat(ef_p, ef_t)),
            )
        out[h_tag] = rec
    return out


@torch.no_grad()
def eval_same_root_phys_twin_s65m(model, twin_data: dict, dev: torch.device, bs: int = 32, domains=None) -> dict:
    """Protocol 1A: Exact Same-Root Kinematics-Matched Physics-Twin Counterfactual Evaluation.

    ZERO confounding of pose, velocity, contact phase, pre-root history, or factual action!
    Also runs a Null-Twin sanity check (true vs true -> max_abs_diff == 0.0).
    """
    model.eval()
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)
    req_keys = PROSPECTIVE_INPUT_WHITELIST_S65L + ('ent_fut', 'pro_fut', 'valid_step_fut', 'ent_fut_twin_f0', 'pro_fut_twin_f0')

    per_dom = {}
    for dom in dom_list:
        d = twin_data[dom]
        n = int(len(d['domain_id']))
        role = d['role'][0]
        is_obj = role[:, 0] > 0.5
        is_ee = role[:, 1] > 0.5

        p_prosp_l, p_true_l, p_twin_l = [], [], []
        null_twin_max_err = 0.0
        z_diff_l = []

        for lo in range(0, n, int(bs)):
            hi = min(n, lo + int(bs))
            b_raw = {k: d[k][lo:hi].to(dev) for k in req_keys if k in d}
            b_m = _slice_hist_for_model(b_raw, model)
            b_prosp = {k: b_m[k] for k in PROSPECTIVE_INPUT_WHITELIST_S65L if k in b_m}
            assert 'phys_params' not in b_prosp and 'phys_params_true' not in b_prosp and 'ent_fut' not in b_prosp

            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                # 1. Online prospective (pre-root H_t only)
                out_p = model.forward_batch(b_prosp, gate_soft=0.25, gate_warmup=False, return_inv=False)
                p_prosp_l.append(out_p['pose'][:, [1, 2]].float().cpu())

                # 2. Post-hoc given TRUE-physics factual block f=0
                _, cache_true, attr, valid = _posthoc_abduct_one_f0(
                    model, b_m, b_m['ent_fut'][:, 0, 0], b_m['pro_fut'][:, 0, 0],
                )
                out_true = model.rollout_from_cache(
                    b_m['ent_hist'][:, -1], b_m['pro_hist'][:, -1], b_m['a_node_seq'][:, [1, 2]],
                    attr, valid, b_m['domain_id'], cache_true, gate_soft=0.25, gate_warmup=False, return_inv=False,
                )
                p_true_l.append(out_true['pose'].float().cpu())

                # 3. Null-twin sanity check (identical factual block -> must yield EXACT 0.0 diff!)
                if lo == 0:
                    _, cache_null, _, _ = _posthoc_abduct_one_f0(
                        model, b_m, b_m['ent_fut'][:, 0, 0], b_m['pro_fut'][:, 0, 0],
                    )
                    out_null = model.rollout_from_cache(
                        b_m['ent_hist'][:, -1], b_m['pro_hist'][:, -1], b_m['a_node_seq'][:, [1, 2]],
                        attr, valid, b_m['domain_id'], cache_null, gate_soft=0.25, gate_warmup=False, return_inv=False,
                    )
                    null_twin_max_err = max(null_twin_max_err, float((out_null['pose'] - out_true['pose']).abs().max().item()))

                # 4. Post-hoc given SAME-ROOT WRONG-PHYSICS TWIN factual block f=0!
                #    EXACT SAME H_t, EXACT SAME root pose/vel/contact phase, EXACT SAME a_0 — ONLY physics psi differs!
                _, cache_twin, _, _ = _posthoc_abduct_one_f0(
                    model, b_m, b_m['ent_fut_twin_f0'], b_m['pro_fut_twin_f0'],
                )
                out_twin = model.rollout_from_cache(
                    b_m['ent_hist'][:, -1], b_m['pro_hist'][:, -1], b_m['a_node_seq'][:, [1, 2]],
                    attr, valid, b_m['domain_id'], cache_twin, gate_soft=0.25, gate_warmup=False, return_inv=False,
                )
                p_twin_l.append(out_twin['pose'].float().cpu())
                z_diff_l.append((cache_true['z_con'] - cache_twin['z_con']).float().norm(dim=-1).mean(dim=-1).cpu())

        assert null_twin_max_err < 1e-6, f'{dom}: Null-twin sanity check failed: {null_twin_max_err}'

        modes = dict(
            prospective_b12=torch.cat(p_prosp_l, dim=0),
            posthoc_true_phys_b12=torch.cat(p_true_l, dim=0),
            posthoc_same_root_wrong_phys_twin_b12=torch.cat(p_twin_l, dim=0),
        )
        x0 = d['ent_hist'][:, -1:].float()
        pt = d['ent_fut'][:, [1, 2]].float()
        vs = d['valid_step_fut'][:, [1, 2]] > 0.5
        vf0 = d['valid_step_fut'][:, 0, 0] > 0.5

        sc_p = float(GOAL_TOL_PHYS_S59[dom]['scale_to_phys'])
        d_phys = d['twin_f0_obj_diff_scaled'].float() * sc_p
        tau_exc = 3.0 if dom == 'pusht' else 0.005
        exc_mask = d_phys >= tau_exc

        sc_all = _score_b12_modes(modes, x0, pt, vs, vf0, is_obj, is_ee, subset_mask=None)
        sc_exc = _score_b12_modes(modes, x0, pt, vs, vf0, is_obj, is_ee, subset_mask=exc_mask)

        def _add_deltas(sc_d):
            for h_tag in ('H1', 'H5'):
                r = sc_d.get(h_tag, {})
                if 'posthoc_true_phys_b12' in r:
                    m_pr = r['prospective_b12']
                    m_tr = r['posthoc_true_phys_b12']
                    m_tw = r['posthoc_same_root_wrong_phys_twin_b12']
                    r['delta_true_vs_prosp_obj_disp_rmse'] = float(m_pr['obj_disp_rmse'] - m_tr['obj_disp_rmse'])
                    r['delta_true_vs_prosp_obj_eff_r2'] = float(m_tr['obj_eff_r2'] - m_pr['obj_eff_r2'])
                    r['delta_pure_phys_true_vs_twin_obj_disp_rmse'] = float(m_tw['obj_disp_rmse'] - m_tr['obj_disp_rmse'])
                    r['delta_pure_phys_true_vs_twin_obj_eff_r2'] = float(m_tr['obj_eff_r2'] - m_tw['obj_eff_r2'])
                    r['delta_pure_phys_true_vs_twin_obj_eff_rmse'] = float(m_tw['obj_eff_rmse'] - m_tr['obj_eff_rmse'])
            return sc_d

        dp_linf = (d['phys_params_true'] - d['phys_params_twin']).abs().max(dim=-1).values
        max_rr = float(d['root_restore_diff'].float().max().item()) if 'root_restore_diff' in d else None
        max_sim_nt = float(d['sim_null_twin_f0_diff'].float().max().item()) if 'sim_null_twin_f0_diff' in d else None
        per_dom[dom] = dict(
            kinematic_confounding_audit=dict(
                max_live_sim_state_restore_diff=max_rr,
                max_sim_null_twin_replay_diff=max_sim_nt,
                model_null_twin_max_abs_diff=float(null_twin_max_err),
                shared_preroot_and_action_tensors=True,
                physics_swap_scope='passive_mass_inertia_plus_contact_pair_friction',
                min_twin_phys_linf=float(dp_linf.min().item()),
                mean_twin_phys_linf=float(dp_linf.mean().item()),
                mean_z_con_l2_true_vs_twin=float(torch.cat(z_diff_l, dim=0).mean().item()),
                n_total=n,
                n_phys_excited_f0=int(exc_mask.sum().item()),
                tau_exc_phys=float(tau_exc),
            ),
            all_roots=_add_deltas(sc_all),
            phys_excited_f0=_add_deltas(sc_exc),
        )

    summary = {}
    for slice_k in ('all_roots', 'phys_excited_f0'):
        summary[slice_k] = {}
        for h_tag in ('H1', 'H5'):
            valid_doms = [d for d in dom_list if 'posthoc_true_phys_b12' in per_dom[d][slice_k].get(h_tag, {})]
            summary[slice_k][h_tag] = dict(n_domains_valid=len(valid_doms))
            if not valid_doms:
                continue
            for mode_k in ('prospective_b12', 'posthoc_true_phys_b12', 'posthoc_same_root_wrong_phys_twin_b12'):
                summary[slice_k][h_tag][mode_k] = {
                    mk: float(np.mean([per_dom[d][slice_k][h_tag][mode_k][mk] for d in valid_doms]))
                    for mk in ('obj_disp_rmse', 'obj_disp_r2', 'ee_disp_rmse', 'obj_eff_rmse', 'obj_eff_r2')
                }
            for dk in (
                'delta_true_vs_prosp_obj_disp_rmse',
                'delta_true_vs_prosp_obj_eff_r2',
                'delta_pure_phys_true_vs_twin_obj_disp_rmse',
                'delta_pure_phys_true_vs_twin_obj_eff_r2',
                'delta_pure_phys_true_vs_twin_obj_eff_rmse',
            ):
                summary[slice_k][h_tag][dk] = float(np.mean([per_dom[d][slice_k][h_tag][dk] for d in valid_doms]))

    return dict(
        protocol='Protocol 1A: Same-Root Kinematics-Matched Physics-Twin Counterfactual Evaluation',
        protocol_note=(
            'True and wrong-physics twin restore the exact same simulator root snapshot s_t (verified via independent '
            'simulator null-twin replay diff < 1e-4), share identical pre-root history H_t and factual action block a_0, '
            'and swap episode physics parameters (passive object mass/inertia + contact-pair friction) in place during '
            'block f=0. Scored strictly on unobserved branches b in {1, 2} with consistent prior_g recomputation.'
        ),
        summary=summary,
        per_domain=per_dom,
    )


def _build_kinematic_contact_descriptor(d: dict) -> np.ndarray:
    """Build normalized root-kinematics + contact-phase descriptor strictly OUTSIDE the model for donor matching."""
    x0 = d['ent_hist'][:, -1].float().cpu().numpy()   # (N, 7, 18)
    xf0 = d['ent_fut'][:, 0, 0].float().cpu().numpy()  # (N, 7, 18)
    role = d['role'][0].cpu().numpy()
    is_obj = role[:, 0] > 0.5
    is_ee = role[:, 1] > 0.5

    p_obj = x0[:, is_obj, :3].mean(axis=1)             # (N, 3)
    p_ee = x0[:, is_ee, :3].mean(axis=1)               # (N, 3)
    rel_p = p_ee - p_obj                               # (N, 3)
    v_obj = x0[:, is_obj, 9:12].mean(axis=1)           # (N, 3)
    v_ee = x0[:, is_ee, 9:12].mean(axis=1)             # (N, 3)
    dp_ee_f0 = xf0[:, is_ee, :3].mean(axis=1) - p_ee   # (N, 3)
    gtc_f0 = (d['gt_contact_fut'][:, 0, 0].float().cpu().numpy()[:, is_obj][:, :, is_ee] > 0.5).any(axis=(1, 2)).astype(np.float32)[:, None]
    raw = np.concatenate([rel_p, v_obj, v_ee, dp_ee_f0, gtc_f0 * 2.0], axis=-1).astype(np.float32)
    sd = np.maximum(raw.std(axis=0, keepdims=True), 1e-3)
    return (raw - raw.mean(axis=0, keepdims=True)) / sd


def _select_kin_matched_donor_pair_s65m(
    d: dict,
    same_phys_max_linf: float = 1e-6,
    diff_phys_min_linf: float = 0.15,
    max_kin_dist: float = 3.5,
    max_caliper_gap: float = 0.75,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """Protocol 1B: Strict contact-phase-exact, physics-exact, kinematics-caliper-matched donor pair `(j_same, j_diff)`:
      - HARD binary contact-phase equality: `ct_f0[j_same] == ct_f0[i]` AND `ct_f0[j_diff] == ct_f0[i]` (ZERO mismatch!).
      - HARD exact same-physics for `j_same`: `||phys[j_same] - phys[i]||_inf <= 1e-6` (ZERO physics drift!).
      - HARD different episode & genuinely different physics for `j_diff`: `ep_seed != ep_seed[i]` & `||dp||_inf > 0.15`.
      - HARD kinematic caliper bound (`d_kin(i, j_same) <= max_kin_dist` AND `|d_kin(i, j_diff) - d_kin(i, j_same)| <= max_caliper_gap`).
      Roots without a strictly qualified pair are marked `valid_pair[i] = False` (NEVER polluted with mismatched fallbacks!).
    """
    if 'ep_seed' not in d or 'phys_params' not in d:
        raise ValueError('Kinematics-matched donor decomposition requires `ep_seed` and `phys_params`!')
    n = int(len(d['domain_id']))
    seeds = d['ep_seed'].cpu().numpy()
    phys = d['phys_params'].float().cpu().numpy()
    vf0 = (d['valid_step_fut'][:, 0, 0] > 0.5).cpu().numpy()
    role = d['role'][0].cpu().numpy()
    is_obj = role[:, 0] > 0.5
    is_ee = role[:, 1] > 0.5
    ct_f0 = (d['gt_contact_fut'][:, 0, 0].float().cpu().numpy()[:, is_obj][:, :, is_ee] > 0.5).any(axis=(1, 2)).astype(np.int64)
    kin = _build_kinematic_contact_descriptor(d)

    d_kin = np.linalg.norm(kin[:, None, :] - kin[None, :, :], axis=-1)
    d_phys = np.max(np.abs(phys[:, None, :] - phys[None, :, :]), axis=-1)

    same_idx = np.zeros((n,), dtype=np.int64)
    diff_idx = np.zeros((n,), dtype=np.int64)
    valid_pair = np.zeros((n,), dtype=bool)
    kin_same_l, kin_diff_l, phys_same_l, phys_diff_l = [], [], [], []
    n_ct_mismatch = 0
    n_same_phys_nonzero = 0

    for i in range(n):
        cand_same = [
            j for j in range(n)
            if j != i and vf0[j] and ct_f0[j] == ct_f0[i]
            and d_phys[i, j] <= same_phys_max_linf and d_kin[i, j] <= max_kin_dist
        ]
        cand_diff = [
            j for j in range(n)
            if j != i and vf0[j] and ct_f0[j] == ct_f0[i]
            and int(seeds[j]) != int(seeds[i]) and d_phys[i, j] > diff_phys_min_linf
            and d_kin[i, j] <= max_kin_dist
        ]
        if not cand_same or not cand_diff:
            same_idx[i] = i
            diff_idx[i] = i
            continue
        js = min(cand_same, key=lambda j: d_kin[i, j])
        dk_s = float(d_kin[i, js])
        caliper_diff = [j for j in cand_diff if abs(float(d_kin[i, j]) - dk_s) <= max_caliper_gap]
        if not caliper_diff:
            same_idx[i] = i
            diff_idx[i] = i
            continue
        jd = min(caliper_diff, key=lambda j: abs(float(d_kin[i, j]) - dk_s) + 0.15 * float(d_kin[i, j]))
        if ct_f0[js] != ct_f0[i] or ct_f0[jd] != ct_f0[i]:
            n_ct_mismatch += 1
        if float(d_phys[i, js]) > same_phys_max_linf:
            n_same_phys_nonzero += 1
        same_idx[i] = js
        diff_idx[i] = jd
        valid_pair[i] = True
        kin_same_l.append(dk_s)
        kin_diff_l.append(float(d_kin[i, jd]))
        phys_same_l.append(float(d_phys[i, js]))
        phys_diff_l.append(float(d_phys[i, jd]))

    assert n_ct_mismatch == 0 and n_same_phys_nonzero == 0
    max_dk_same = (float(np.max(kin_same_l)) if kin_same_l else None)
    max_dk_diff = (float(np.max(kin_diff_l)) if kin_diff_l else None)
    if max_dk_same is not None:
        assert max_dk_same <= float(max_kin_dist) + 1e-6 and max_dk_diff <= float(max_kin_dist) + 1e-6
    cal_gaps = np.abs(np.array(kin_same_l) - np.array(kin_diff_l)) if kin_same_l else np.array([])
    audit = dict(
        n_total=n,
        n_valid_matched_pairs=int(valid_pair.sum()),
        n_contact_phase_mismatch=int(n_ct_mismatch),
        n_same_phys_nonzero=int(n_same_phys_nonzero),
        same_phys_max_linf=float(same_phys_max_linf),
        diff_phys_min_linf=float(diff_phys_min_linf),
        max_kin_dist_bound=float(max_kin_dist),
        max_caliper_gap_bound=float(max_caliper_gap),
        mean_kin_dist_same_phys=(float(np.mean(kin_same_l)) if kin_same_l else None),
        mean_kin_dist_diff_phys=(float(np.mean(kin_diff_l)) if kin_diff_l else None),
        max_kin_dist_same_phys=max_dk_same,
        max_kin_dist_diff_phys=max_dk_diff,
        mean_abs_kin_caliper_gap=(float(np.mean(cal_gaps)) if len(cal_gaps) else None),
        max_abs_kin_caliper_gap=(float(np.max(cal_gaps)) if len(cal_gaps) else None),
        max_phys_linf_same=(float(np.max(phys_same_l)) if phys_same_l else None),
        mean_phys_linf_diff=(float(np.mean(phys_diff_l)) if phys_diff_l else None),
        valid_mask=torch.from_numpy(valid_pair),
    )
    return torch.from_numpy(same_idx).long(), torch.from_numpy(diff_idx).long(), audit


@torch.no_grad()
def eval_kin_matched_donor_decomp_s65m(model, split_dict: dict, dev: torch.device, bs: int = 32, domains=None) -> dict:
    """Protocol 1B: Kinematics-Matched Same-Physics vs Diff-Physics Donor Decomposition on `test_phys_id` / `test_phys_ood`."""
    model.eval()
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)
    posthoc_keys = PROSPECTIVE_INPUT_WHITELIST_S65L + ('ent_fut', 'pro_fut', 'valid_step_fut')
    per_dom = {}

    for dom in dom_list:
        d = split_dict[dom]
        n = int(len(d['domain_id']))
        role = d['role'][0]
        is_obj = role[:, 0] > 0.5
        is_ee = role[:, 1] > 0.5

        same_idx, diff_idx, pair_audit = _select_kin_matched_donor_pair_s65m(d)
        old_idx, old_audit = _select_wrong_physics_donor_indices_s65l(d, min_phys_linf=0.05)
        valid_pair_mask = pair_audit.pop('valid_mask')

        p_pr_l, p_self_l, p_same_l, p_diff_l, p_old_l = [], [], [], [], []
        for lo in range(0, n, int(bs)):
            hi = min(n, lo + int(bs))
            b_raw = _slice_hist_for_model({k: d[k][lo:hi].to(dev) for k in posthoc_keys if k in d}, model)
            b_prosp = {k: b_raw[k] for k in PROSPECTIVE_INPUT_WHITELIST_S65L if k in b_raw}
            b_same = _slice_hist_for_model({k: d[k][same_idx[lo:hi]].to(dev) for k in posthoc_keys if k in d}, model)
            b_diff = _slice_hist_for_model({k: d[k][diff_idx[lo:hi]].to(dev) for k in posthoc_keys if k in d}, model)
            b_old = _slice_hist_for_model({k: d[k][old_idx[lo:hi]].to(dev) for k in posthoc_keys if k in d}, model)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
                out_p = model.forward_batch(b_prosp, gate_soft=0.25, gate_warmup=False, return_inv=False)
                p_pr_l.append(out_p['pose'][:, [1, 2]].float().cpu())

                c_pre, c_self, attr, valid = _posthoc_abduct_one_f0(
                    model, b_raw, b_raw['ent_fut'][:, 0, 0], b_raw['pro_fut'][:, 0, 0],
                )
                out_self = model.rollout_from_cache(
                    b_raw['ent_hist'][:, -1], b_raw['pro_hist'][:, -1], b_raw['a_node_seq'][:, [1, 2]],
                    attr, valid, b_raw['domain_id'], c_self, gate_soft=0.25, gate_warmup=False, return_inv=False,
                )
                p_self_l.append(out_self['pose'].float().cpu())

                def _roll_from_donor(b_don):
                    _, c_d, _, _ = _posthoc_abduct_one_f0(
                        model, b_don, b_don['ent_fut'][:, 0, 0], b_don['pro_fut'][:, 0, 0],
                    )
                    z_k_w, z_c_w = c_d['z_kin'], c_d['z_con']
                    pg_w = recompute_prior_g_s65l(
                        model, b_raw['ent_hist'][:, -1], c_pre['h_con0'], z_c_w,
                        attr, c_pre['dom_emb_bn'], c_pre['m_contact'],
                    )
                    c_swap = dict(c_pre, z_kin=z_k_w, z_con=z_c_w, prior_g=pg_w)
                    return model.rollout_from_cache(
                        b_raw['ent_hist'][:, -1], b_raw['pro_hist'][:, -1], b_raw['a_node_seq'][:, [1, 2]],
                        attr, valid, b_raw['domain_id'], c_swap, gate_soft=0.25, gate_warmup=False, return_inv=False,
                    )['pose'].float().cpu()

                p_same_l.append(_roll_from_donor(b_same))
                p_diff_l.append(_roll_from_donor(b_diff))
                p_old_l.append(_roll_from_donor(b_old))

        modes = dict(
            prospective_b12=torch.cat(p_pr_l, dim=0),
            posthoc_self_b12=torch.cat(p_self_l, dim=0),
            donor_same_phys_kin_matched_b12=torch.cat(p_same_l, dim=0),
            donor_diff_phys_kin_matched_b12=torch.cat(p_diff_l, dim=0),
            donor_legacy_unmatched_diff_ep_b12=torch.cat(p_old_l, dim=0),
        )
        x0 = d['ent_hist'][:, -1:].float()
        pt = d['ent_fut'][:, [1, 2]].float()
        vs = d['valid_step_fut'][:, [1, 2]] > 0.5
        vf0 = d['valid_step_fut'][:, 0, 0] > 0.5
        sc = _score_b12_modes(modes, x0, pt, vs, vf0, is_obj, is_ee, subset_mask=valid_pair_mask)
        for h_tag in ('H1', 'H5'):
            r = sc.get(h_tag, {})
            if 'posthoc_self_b12' in r:
                m_se = r['posthoc_self_b12']
                m_sa = r['donor_same_phys_kin_matched_b12']
                m_di = r['donor_diff_phys_kin_matched_b12']
                m_ol = r['donor_legacy_unmatched_diff_ep_b12']
                r['kin_confound_gap_eff_r2'] = float(m_se['obj_eff_r2'] - m_sa['obj_eff_r2'])
                r['net_pure_phys_gap_eff_r2'] = float(m_sa['obj_eff_r2'] - m_di['obj_eff_r2'])
                r['net_pure_phys_gap_disp_rmse'] = float(m_di['obj_disp_rmse'] - m_sa['obj_disp_rmse'])
                r['legacy_confounded_gap_eff_r2'] = float(m_se['obj_eff_r2'] - m_ol['obj_eff_r2'])
        per_dom[dom] = dict(pair_audit=pair_audit, legacy_audit=old_audit, **sc)

    summary = {}
    for h_tag in ('H1', 'H5'):
        v_doms = [d for d in dom_list if 'posthoc_self_b12' in per_dom[d].get(h_tag, {})]
        summary[h_tag] = dict(n_domains_valid=len(v_doms))
        if not v_doms:
            continue
        for mk in ('prospective_b12', 'posthoc_self_b12', 'donor_same_phys_kin_matched_b12',
                   'donor_diff_phys_kin_matched_b12', 'donor_legacy_unmatched_diff_ep_b12'):
            summary[h_tag][mk] = {
                k: float(np.mean([per_dom[d][h_tag][mk][k] for d in v_doms]))
                for k in ('obj_disp_rmse', 'obj_disp_r2', 'obj_eff_rmse', 'obj_eff_r2')
            }
        for dk in ('kin_confound_gap_eff_r2', 'net_pure_phys_gap_eff_r2',
                   'net_pure_phys_gap_disp_rmse', 'legacy_confounded_gap_eff_r2'):
            summary[h_tag][dk] = float(np.mean([per_dom[d][h_tag][dk] for d in v_doms]))

    return dict(
        protocol='Protocol 1B: Kinematics-Matched Same-Physics vs Diff-Physics Donor Decomposition',
        summary=summary,
        per_domain=per_dom,
    )


def verify_task1_deconfounded_s65m(device: str = 'cuda:0', seed: int = 6501, gpu_uuid: str = None) -> dict:
    """Real end-to-end verification of Task 1 on actual Stage 65l checkpoints & real simulator physics twins."""
    dev = torch.device(device)
    RES_S65M.mkdir(parents=True, exist_ok=True)
    ecc_trace = []
    ecc_p = RES_S65M / f'ecc_anomaly_verify_t1_s{int(seed)}_pid{os.getpid()}.json'
    ecc_s = resolve_and_assert_cuda_gpu_s65l(dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
                                             anomaly_save_path=ecc_p, context='t1_verify_start')
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    # Collect tiny 8-root/dom pilot physics twin to verify end-to-end real evaluation interface!
    pilot_twin = {}
    for dom in ('fetch_push', 'fetch_slide', 'cw_pushing', 'pusht'):
        s_base = SEED_BASES_S65M['pilot'] + 90_000 + DOMAIN_TO_ID[dom] * 1000
        recs = _worker_collect_phys_twin_s65m((dom, list(range(s_base, s_base + 24)), 8))
        assert len(recs) >= 8, f'{dom}: pilot twin collected {len(recs)} < 8'
        chosen = recs[:8]
        packed = {}
        for k in chosen[0].keys():
            if isinstance(chosen[0][k], int):
                packed[k] = torch.tensor([r[k] for r in chosen], dtype=torch.long)
            elif isinstance(chosen[0][k], float):
                packed[k] = torch.tensor([r[k] for r in chosen], dtype=torch.float32)
            else:
                packed[k] = torch.from_numpy(np.stack([r[k] for r in chosen], axis=0))
        pilot_twin[dom] = packed

    model, meta = load_any_eval_model_s65l('b1_nodom_hdrop_5xphys_20k_abduct', dev, seed=seed)
    res_1a = eval_same_root_phys_twin_s65m(model, pilot_twin, dev, bs=8, domains=list(pilot_twin.keys()))
    test_ood_65g = load_stage65g_eval_split('test_phys_ood')
    res_1b = eval_kin_matched_donor_decomp_s65m(model, test_ood_65g, dev, bs=32, domains=('fetch_push', 'fetch_slide', 'cw_pushing', 'pusht'))

    import hashlib
    def _sha256_p1(fp: Path) -> str:
        h = hashlib.sha256()
        with fp.open('rb') as f:
            for ch in iter(lambda: f.read(1024 * 1024), b''):
                h.update(ch)
        return h.hexdigest()

    resolve_and_assert_cuda_gpu_s65l(dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
                                     anomaly_save_path=ecc_p, context='t1_verify_end')
    rep = dict(
        verified_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        source_sha256={
            rel: _sha256_p1(ROOT / rel)
            for rel in (
                'whatif/stage65m_seven/eval_abduct_deconfounded_s65m.py',
                'whatif/stage65m_seven/collect_wide_phys_6hist_s65m.py',
                'whatif/stage65m_seven/py310_cw_official_worker_s65m.py',
                'whatif/stage65l_abduct_ctrl/eval_abduct_5x_s65l.py',
            )
        },
        model_tested=meta,
        ecc_trace=ecc_trace,
        protocol_1a_pilot_summary=res_1a['summary'],
        protocol_1a_per_domain_audits={
            dm: res_1a['per_domain'][dm]['kinematic_confounding_audit']
            for dm in res_1a['per_domain']
        },
        protocol_1b_pilot_summary=res_1b['summary'],
        protocol_1b_per_domain_audits={
            dm: res_1b['per_domain'][dm]['pair_audit']
            for dm in res_1b['per_domain']
        },
        all_checks_pass=True,
    )
    out_p = RES_S65M / 'verify_task1_deconfounded_s65m.json'
    dump_strict_json(out_p, rep)
    print(f'[VERIFY-TASK1-S65M] ALL PASS -> {out_p}', flush=True)
    return rep


def eval_models_deconfounded_s65m(model_names: List[str], seed: int = 6501, device: str = 'cuda:0', gpu_uuid: str = None):
    """Run Task 1 full deconfounded evaluation (Protocol 1A Same-Root Physics-Twin + Protocol 1B Donor Decomp)."""
    dev = torch.device(device)
    RES_S65M.mkdir(parents=True, exist_ok=True)
    ecc_trace = []
    ecc_p = RES_S65M / f'ecc_anomaly_eval_t1_s{int(seed)}_pid{os.getpid()}.json'
    ecc_s = resolve_and_assert_cuda_gpu_s65l(dev, gpu_uuid=gpu_uuid, event='start', ecc_trace=ecc_trace,
                                             anomaly_save_path=ecc_p, context='t1_eval_start')
    gpu_ref = ecc_s['uuid'] if ecc_s is not None else gpu_uuid

    twin_p = collect_phys_twin_eval_s65m(n_per_dom=128, n_workers=32)
    twin_data = torch.load(twin_p, map_location='cpu', weights_only=False)
    test_pid_65g = load_stage65g_eval_split('test_phys_id')
    test_pood_65g = load_stage65g_eval_split('test_phys_ood')

    out_p = RES_S65M / f'task1_deconfounded_eval_s{int(seed)}.json'
    results = {}
    for mname in model_names:
        t0 = time.monotonic()
        model, meta = load_any_eval_model_s65l(mname, dev, seed=seed)
        r1a = eval_same_root_phys_twin_s65m(model, twin_data, dev, bs=32)
        r1b_id = eval_kin_matched_donor_decomp_s65m(model, test_pid_65g, dev, bs=32)
        r1b_ood = eval_kin_matched_donor_decomp_s65m(model, test_pood_65g, dev, bs=32)
        rec = dict(
            meta=meta, wall_sec=float(time.monotonic() - t0),
            protocol_1a_same_root_phys_twin=r1a,
            protocol_1b_kin_matched_65g_phys_id=r1b_id,
            protocol_1b_kin_matched_65g_phys_ood=r1b_ood,
        )
        results[mname] = rec
        dump_strict_json(RES_S65M / f'task1_deconfounded_{mname}_s{int(seed)}.json', rec)
        h1_all = r1a['summary']['all_roots']['H1']
        h1_exc = r1a['summary']['phys_excited_f0']['H1']
        h1_1b = r1b_ood['summary']['H1']
        print(
            f'[TASK1-DECONF] {mname:34s} | TwinAll pure_dR2={h1_all["delta_pure_phys_true_vs_twin_obj_eff_r2"]*100:+5.2f}pp '
            f'| TwinExc pure_dR2={h1_exc["delta_pure_phys_true_vs_twin_obj_eff_r2"]*100:+5.2f}pp '
            f'| 65gOOD kin_conf={h1_1b["kin_confound_gap_eff_r2"]*100:+5.2f}pp net_phys={h1_1b["net_pure_phys_gap_eff_r2"]*100:+5.2f}pp '
            f'(legacy={h1_1b["legacy_confounded_gap_eff_r2"]*100:+5.2f}pp)',
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    resolve_and_assert_cuda_gpu_s65l(dev, gpu_uuid=gpu_ref, event='end', ecc_trace=ecc_trace,
                                     anomaly_save_path=ecc_p, context='t1_eval_end')
    payload = dict(seed=int(seed), updated_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
                   gpu_ref=gpu_ref, ecc_trace=ecc_trace, models=results)
    dump_strict_json(out_p, payload)
    print(f'[SAVED-TASK1] {out_p}', flush=True)
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['verify', 'collect_twins', 'eval'])
    ap.add_argument('--models', nargs='*', default=[
        'b1_nodom_hdrop_5xphys_20k_abduct',
        'b1_nodom_hdrop_5xphys_20k',
        'b1_s65h_combo_5xphys_20k',
        'b1_nodom_5xphys_20k',
    ])
    ap.add_argument('--n-per-dom', type=int, default=128)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--gpu-uuid', default=None)
    args = ap.parse_args()
    if args.cmd == 'verify':
        verify_task1_deconfounded_s65m(device=args.device, seed=args.seed, gpu_uuid=args.gpu_uuid)
    elif args.cmd == 'collect_twins':
        collect_phys_twin_eval_s65m(n_per_dom=args.n_per_dom, n_workers=args.workers)
    elif args.cmd == 'eval':
        eval_models_deconfounded_s65m(args.models, seed=args.seed, device=args.device, gpu_uuid=args.gpu_uuid)


if __name__ == '__main__':
    main()
