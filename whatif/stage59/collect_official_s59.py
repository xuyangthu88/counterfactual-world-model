"""Stage 59 Bug-Fixed Unified `frameskip=5` 4-Branch Dataset & Disjoint 25-Step Goal-State Collector.

Fixes EVERY data-collection & environment bug identified in `background_audit_20261214_041339_report.json`:
  1. Uses `OfficialEnvS59`:
       - Exact Fetch official Euler convention (`R_x @ R_y @ R_z`) + world-frame object linear velocity!
       - Official CausalWorld default `skip_frame=10` (`dt=0.04s`, 5-step block = `0.20s`, resolving the
         Stage 54->57 `skip_frame=50 × frameskip=5 = 1.00s` double-frameskip artifact!).
       - Exact PushT substep reward summation (`tot_r` across all executed substeps).
       - Exact FetchSlide physical scale (`1/4 = 0.25`, programmatic across all 8 domains).
  2. Strict Early-Termination Hygiene (`ZERO` post-termination roots or labels!):
       - Immediately breaks out of episode warmup if `term or trunc` occurs (NEVER forks from a terminated state!).
       - Records `valid_step_fut (4, H)` and `exec_len_fut (4, H)` per branch/block; rejects any root where
         any branch terminates prematurely during `H1` (`valid_step_fut[:, 0].min() < 0.5`).
       - Saves read-only simulator ground-truth contact tensor `gt_contact_fut (4, H, 7, 7)` strictly for
         post-hoc causal graph AUROC/AP evaluation (NEVER exposed to models or training losses!).
  3. Strict Split Isolation & Non-Trivial 256-Episode Disjoint Goal Manifest (`eval_goals_s59.pt`):
       - `train`: `6400000 + idx*30000 + ep_i`, `val`: `7400000 + ...`, `test`: `7800000 + ...`,
         `eval_goals`: `9000000..9000031` (0 overlap verified!).
       - `MIN_GOAL_OBJ_DISP_S59 * scale_to_phys > pos_tol` on ALL 8 domains (`0/256` trivial initial goals!).
       - `act_norm_stats_s59.pt` fit strictly on `train` split valid transitions only!
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import DOMAIN_TO_ID, OFFICIAL_DOMAINS_S54
from whatif.stage57.collect_official_s57 import (
    HORIZON_S57,
    SPLIT_SEED_BASES_S57,
    _isotropic_fork_block_s57,
    _obj_indices_for_domain,
    _sample_action_block_s57,
    _sample_block_seq_s57,
    _sample_single_native_action_s57,
)
from whatif.stage59.official_envs_s59 import (
    BLOCK_STEPS_S59,
    EVAL_SEEDS_S59_DISJOINT,
    GOAL_TOL_PHYS_S59,
    OFFICIAL_SPEC_S59,
    OfficialEnvS59,
    block_raw_to_pure_graph_node_action,
    pad_act_block_s57,
)

DATA_S59 = ROOT / 'data/stage59'
HORIZON_S59 = HORIZON_S57

# Guaranteed non-trivial displacement thresholds STRICTLY EXCEEDING physical goal tolerances on ALL 8 domains!
MIN_GOAL_OBJ_DISP_S59 = {
    'fetch_push':     0.30,   # >= 6.00 cm (scale=5.0, tol=5.0 cm)
    'fetch_slide':    0.25,   # >= 6.25 cm (scale=4.0, tol=5.0 cm)
    'ogbench_single': 0.45,   # >= 4.50 cm (scale=10.0, tol=4.0 cm)
    'ogbench_double': 0.45,   # >= 4.50 cm (scale=10.0, tol=4.0 cm)
    'pusht':          0.30,   # >= 30.0 px (scale=0.01, tol=20.0 px)
    'cw_pushing':     0.55,   # >= 3.58 cm (scale=1/0.065, tol=3.0 cm)
    'cw_picking':     0.55,   # >= 3.58 cm (scale=1/0.065, tol=3.0 cm)
    'cw_stacking2':   0.55,   # >= 3.58 cm (scale=1/0.065, tol=3.0 cm)
}


def _sample_action_block_s59(domain, obs, rng, mode='contact', style=0):
    """Sample one 5-step independent native action block `(5, d_a)` (smooth 25Hz trajectories on CW `skip_frame=10`)."""
    if domain.startswith('cw_') and mode != 'uniform':
        adim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
        a0 = _sample_single_native_action_s57(domain, obs, rng, mode='contact', style=style)
        seq = [a0]
        for _ in range(1, BLOCK_STEPS_S59):
            a_n = seq[-1].copy()
            if style == 1:
                for fi in range(3):
                    a_n[3 * fi + 2] = np.clip(a_n[3 * fi + 2] + rng.uniform(0.01, 0.05), -1.0, 1.0)
                    a_n[3 * fi:3 * fi + 2] = np.clip(a_n[3 * fi:3 * fi + 2] + rng.normal(0.0, 0.04, size=2), -1.0, 1.0)
            else:
                a_n = np.clip(0.88 * a_n + rng.normal(0.0, 0.11, size=(adim,)), -1.0, 1.0).astype(np.float32)
            seq.append(a_n.astype(np.float32))
        return np.stack(seq, axis=0).astype(np.float32)
    return _sample_action_block_s57(domain, obs, rng, mode=mode, style=style)


def _sample_block_seq_s59(domain, obs, rng, h_len=HORIZON_S59, mode='contact', style=0):
    if domain.startswith('cw_') and mode != 'uniform':
        adim = int(OFFICIAL_SPEC_S59[domain]['act_dim'])
        blks = [_sample_action_block_s59(domain, obs, rng, mode=mode, style=style)]
        for _ in range(1, h_len):
            cur = blks[-1][-1].copy()
            sub = []
            for _s in range(BLOCK_STEPS_S59):
                if style == 1:
                    for fi in range(3):
                        cur[3 * fi + 2] = np.clip(cur[3 * fi + 2] + rng.uniform(0.01, 0.04), -1.0, 1.0)
                        cur[3 * fi:3 * fi + 2] = np.clip(cur[3 * fi:3 * fi + 2] + rng.normal(0.0, 0.04, size=2), -1.0, 1.0)
                else:
                    cur = np.clip(0.86 * cur + rng.normal(0.0, 0.12, size=(adim,)), -1.0, 1.0).astype(np.float32)
                sub.append(cur.copy())
            blks.append(np.stack(sub, axis=0))
        return np.stack(blks, axis=0).astype(np.float32)
    return _sample_block_seq_s57(domain, obs, rng, h_len=h_len, mode=mode, style=style)


def _worker_collect_s59(args):
    domain, seeds, samples_per_ep, h_len = args
    env = OfficialEnvS59(domain, frameskip=BLOCK_STEPS_S59)
    dom_id = DOMAIN_TO_ID[domain]
    adim = env.act_dim
    recs = []
    try:
        for s in seeds:
            rng = np.random.default_rng(int(s) + 5901)
            obs = env.reset(seed=int(s))
            max_fork_t = max(2, env.max_steps - h_len)
            cand_ts = list(range(2, max_fork_t + 1))
            if len(cand_ts) <= samples_per_ep:
                target_ts = cand_ts
            else:
                edges = np.linspace(2, max_fork_t, samples_per_ep + 1).astype(int)
                target_ts = sorted(set(
                    int(rng.integers(edges[i], max(edges[i] + 1, edges[i + 1] + 1)))
                    for i in range(samples_per_ep)
                ))

            ep_style = int(rng.integers(0, 3))
            cur_t = 0
            ep_done = False
            for tgt_t in target_ts:
                while cur_t < tgt_t:
                    if cur_t % 4 == 0:
                        ep_style = int(rng.integers(0, 3))
                    m_step = 'contact' if rng.random() < 0.85 else 'uniform'
                    a_blk = _sample_action_block_s59(domain, obs, rng, mode=m_step, style=ep_style)
                    obs, _, term, trunc, info = env.step(a_blk)
                    cur_t += 1
                    if term or trunc or int(info.get('exec_len', BLOCK_STEPS_S59)) < BLOCK_STEPS_S59:
                        ep_done = True
                        break
                # STRICT: NEVER create a fork root at or after native episode termination/truncation!
                if ep_done or cur_t < 2 or env.step_count > env.max_steps - h_len:
                    break

                st0 = int(rng.integers(0, 3))
                st1 = (st0 + 1 + int(rng.integers(0, 2))) % 3
                st2 = (st0 + 2) % 3
                seq_k0 = _sample_block_seq_s59(domain, obs, rng, h_len=h_len, mode='contact', style=st0)
                seq_k1 = _sample_block_seq_s59(domain, obs, rng, h_len=h_len, mode='contact', style=st1)
                seq_k1[0] = _isotropic_fork_block_s57(seq_k0[0], rng)
                seq_k2 = _sample_block_seq_s59(domain, obs, rng, h_len=h_len, mode='contact', style=st2)
                seq_k3 = _sample_block_seq_s59(domain, obs, rng, h_len=h_len, mode='uniform')

                a_seqs = np.stack([seq_k0, seq_k1, seq_k2, seq_k3], axis=0).astype(np.float32)
                obs_fut, ent_fut, pro_fut, rew_fut, _, _, exec_len_fut, valid_step_fut, gt_c_fut = env.rollout_fork_trajectories(a_seqs)

                # Require all 4 branches to execute complete H1 (`5/5` native steps) cleanly
                if float(valid_step_fut[:, 0].min()) < 0.5:
                    continue

                a_raw_pad, _ = pad_act_block_s57(a_seqs, adim, flat=False)
                a_node_seq = block_raw_to_pure_graph_node_action(domain, a_seqs)

                recs.append(dict(
                    obs_hist=obs['obs_hist'].astype(np.float32),
                    ent_hist=obs['ent_hist'].astype(np.float32),
                    pro_hist=obs['pro_hist'].astype(np.float32),
                    act_hist_raw=obs['act_hist_raw'].astype(np.float32),
                    act_hist_node=obs['act_hist_node'].astype(np.float32),
                    hist_valid=obs['hist_valid'].astype(np.float32),
                    a_raw_seq=a_raw_pad.astype(np.float32),
                    a_node_seq=a_node_seq.astype(np.float32),
                    obs_fut=obs_fut.astype(np.float32),
                    ent_fut=ent_fut.astype(np.float32),
                    pro_fut=pro_fut.astype(np.float32),
                    rew_fut=rew_fut.astype(np.float32),
                    exec_len_fut=exec_len_fut.astype(np.int32),
                    valid_step_fut=valid_step_fut.astype(np.float32),
                    gt_contact_fut=gt_c_fut.astype(np.float32),   # Read-only post-hoc eval metadata ONLY!
                    obs_mask=obs['obs_mask'].astype(np.float32),
                    act_block_mask=obs['act_block_mask'].astype(np.float32),
                    role=obs['role'].astype(np.float32),
                    parts=obs['parts'].astype(np.float32),
                    part_mask=obs['part_mask'].astype(np.float32),
                    goal_blocks=obs['goal_blocks'].astype(np.float32),
                    domain_id=int(dom_id),
                    block_steps=int(BLOCK_STEPS_S59),
                    target_idx=0 if (domain == 'pusht' or domain.startswith('cw_')) else 1,
                    ep_step=int(cur_t),
                    ep_seed=int(s),
                ))
    finally:
        env.close()
    return recs


def collect_split_s59(domains=OFFICIAL_DOMAINS_S54, split='train', n_scenes=1536, samples_per_ep=3,
                      horizon=HORIZON_S59, workers=32, force=False):
    DATA_S59.mkdir(parents=True, exist_ok=True)
    for idx, dom in enumerate(domains):
        out_p = DATA_S59 / f'{dom}_{split}.pt'
        if out_p.exists() and not force:
            print(f'[SKIP] {out_p.name} already exists.', flush=True)
            continue
        t0 = time.monotonic()
        spe = min(samples_per_ep, max(1, OFFICIAL_SPEC_S59[dom]['max_steps'] - horizon - 1))
        # Over-provision episodes by 25% to compensate for any rejected early-terminating roots, then slice exact `n_scenes`
        n_eps = int(np.ceil((n_scenes * 1.25) / spe)) + 8
        base = SPLIT_SEED_BASES_S57[split] + idx * 30000
        all_seeds = [base + i for i in range(n_eps)]
        n_w = min(workers, max(1, len(all_seeds)))
        chunks = [all_seeds[i::n_w] for i in range(n_w)]
        tasks = [(dom, ch, spe, horizon) for ch in chunks if ch]

        all_recs = []
        with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
            for part in ex.map(_worker_collect_s59, tasks):
                all_recs.extend(part)
        all_recs.sort(key=lambda r: (r['ep_seed'], r['ep_step']))
        assert len(all_recs) >= n_scenes, f'Insufficient clean roots on {dom} {split}: {len(all_recs)} < {n_scenes}'
        all_recs = all_recs[:n_scenes]

        packed = {}
        for k in all_recs[0].keys():
            if isinstance(all_recs[0][k], (int, float)):
                dt = torch.long if isinstance(all_recs[0][k], int) else torch.float32
                packed[k] = torch.tensor([r[k] for r in all_recs], dtype=dt)
            else:
                packed[k] = torch.from_numpy(np.stack([r[k] for r in all_recs], axis=0))
        torch.save(packed, out_p)

        x0 = packed['ent_hist'][:, 2]
        xf = packed['ent_fut'][:, :, 0]
        is_obj = packed['role'][0, :, 0] > 0.5
        v_h1 = packed['valid_step_fut'][:, :, 0]
        v_h5 = packed['valid_step_fut'][:, :, 4]
        gt_c_h1 = packed['gt_contact_fut'][:, 1:4, 0]  # (N, 3, 7, 7)
        c_any = (gt_c_h1.sum(dim=(-1, -2)) > 0.5).float().mean().item() * 100.0
        move_h1 = ((xf[:, :, is_obj, :3] - x0[:, None, is_obj, :3]).norm(dim=-1) > 0.02).float().mean().item() * 100.0
        print(
            f'  [S59 {split:5s}] {dom:15s}: N={len(all_recs):4d} | H1_valid={v_h1.mean()*100:5.1f}% '
            f'H5_valid={v_h5.mean()*100:5.1f}% | obj_move={move_h1:4.1f}% | gt_contact={c_any:4.1f}% | dt={time.monotonic()-t0:.1f}s',
            flush=True,
        )


def compute_and_save_act_norm_stats_s59():
    """Fit per-domain standardized action block stats STRICTLY on Stage 59 TRAIN valid blocks (ZERO leakage!)."""
    stats = {}
    for dom in OFFICIAL_DOMAINS_S54:
        d = torch.load(DATA_S59 / f'{dom}_train.pt', map_location='cpu', weights_only=False)
        adim = int(OFFICIAL_SPEC_S59[dom]['act_dim'])
        a = d['a_raw_seq'][..., :adim].float()       # (N, 4, H, 5, d_a)
        v = d['valid_step_fut'] > 0.5                # (N, 4, H)
        a_flat = a[v].reshape(-1, BLOCK_STEPS_S59 * adim)
        mu = a_flat.mean(dim=0)
        sd = a_flat.std(dim=0).clamp_min(0.10)
        stats[dom] = dict(mean=mu, std=sd, act_dim=adim, block_dim=BLOCK_STEPS_S59 * adim, n_valid_blocks=int(a_flat.shape[0]))
    out_p = DATA_S59 / 'act_norm_stats_s59.pt'
    torch.save(stats, out_p)
    print(f'[SAVED] {out_p}', flush=True)
    return stats


def _worker_collect_eval_goals_s59(args):
    domain, seeds, goal_blocks_ahead = args
    env = OfficialEnvS59(domain, frameskip=BLOCK_STEPS_S59)
    oi = _obj_indices_for_domain(domain)
    min_disp = float(MIN_GOAL_OBJ_DISP_S59[domain])
    sc_phys = float(GOAL_TOL_PHYS_S59[domain]['scale_to_phys'])
    pos_tol = float(GOAL_TOL_PHYS_S59[domain]['pos_tol'])
    eps = []
    try:
        for s in seeds:
            best_ep = None
            best_disp = -1.0
            for attempt in range(120):
                rng = np.random.default_rng(int(s) * 97 + attempt * 31 + 5909)
                obs0 = env.reset(seed=int(s))
                warmup_blks = []
                bad = False
                # OGBench starts with arm high above cubes; 3 approach blocks (15 native steps) position arm near cube
                if domain in ('ogbench_single', 'ogbench_double'):
                    for _w in range(3):
                        wb = _sample_action_block_s59(domain, obs0, rng, mode='contact', style=0)
                        obs0, _, term, trunc, info = env.step(wb)
                        warmup_blks.append(wb.astype(np.float32))
                        if term or trunc or int(info.get('exec_len', 5)) < 5:
                            bad = True
                            break
                if bad:
                    continue

                o_init = obs0['obs_pad'].copy()
                x_init = obs0['x'].copy()
                pro_init = obs0['proprio'].copy()

                wit_blks = []
                obs_cur = obs0
                style = int(attempt % 3)
                for _b in range(goal_blocks_ahead):
                    ab = _sample_action_block_s59(domain, obs_cur, rng, mode='contact', style=style)
                    obs_cur, _, term, trunc, info = env.step(ab)
                    wit_blks.append(ab.astype(np.float32))
                    if term or trunc or int(info.get('exec_len', 5)) < 5:
                        bad = True
                        break
                if bad:
                    continue

                o_goal = obs_cur['obs_pad'].copy()
                x_goal = obs_cur['x'].copy()
                pro_goal = obs_cur['proprio'].copy()
                disp = float(max(np.linalg.norm(x_goal[i, :3] - x_init[i, :3]) for i in oi))
                if disp > best_disp:
                    best_disp = disp
                    best_ep = dict(
                        domain=domain,
                        seed=int(s),
                        goal_blocks_ahead=int(goal_blocks_ahead),
                        warmup_actions=warmup_blks,
                        witness_actions=wit_blks,
                        o_init=o_init,
                        x_init=x_init,
                        pro_init=pro_init,
                        o_goal=o_goal,
                        x_goal=x_goal,
                        pro_goal=pro_goal,
                        target_obj_disp=disp,
                        target_obj_disp_phys=disp * sc_phys,
                    )
                if disp >= min_disp:
                    break
            assert best_ep is not None and best_disp >= min_disp, (
                f'Failed non-trivial S59 goal on {domain} seed={s}: best_disp={best_disp:.3f} < {min_disp:.3f}'
            )
            assert best_disp * sc_phys > pos_tol, (
                f'Trivial initial goal on {domain} seed={s}: {best_disp * sc_phys:.4f} <= tol {pos_tol:.4f}'
            )
            eps.append(best_ep)
    finally:
        env.close()
    return eps


def collect_eval_goals_s59(domains=OFFICIAL_DOMAINS_S54, goal_blocks_ahead=HORIZON_S59, workers=16, force=False):
    DATA_S59.mkdir(parents=True, exist_ok=True)
    out_p = DATA_S59 / 'eval_goals_s59.pt'
    if out_p.exists() and not force:
        print(f'[SKIP] {out_p} already exists.', flush=True)
        return torch.load(out_p, map_location='cpu', weights_only=False)

    manifest = {}
    for dom in domains:
        t0 = time.monotonic()
        seeds = list(EVAL_SEEDS_S59_DISJOINT)
        n_w = min(workers, len(seeds))
        chunks = [seeds[i::n_w] for i in range(n_w)]
        eps = []
        with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
            for part in ex.map(_worker_collect_eval_goals_s59, [(dom, ch, goal_blocks_ahead) for ch in chunks if ch]):
                eps.extend(part)
        eps.sort(key=lambda r: r['seed'])
        manifest[dom] = eps
        disps = [e['target_obj_disp_phys'] for e in eps]
        unit = GOAL_TOL_PHYS_S59[dom]['unit']
        mul = 100.0 if unit == 'm' else 1.0
        u_str = 'cm' if unit == 'm' else unit
        print(
            f'  [S59 GOALS] {dom:15s}: n={len(eps):2d}, mean_disp={np.mean(disps)*mul:5.2f}{u_str}, '
            f'min_disp={np.min(disps)*mul:5.2f}{u_str}, dt={time.monotonic()-t0:.1f}s',
            flush=True,
        )
    torch.save(manifest, out_p)
    print(f'[SAVED] {out_p}', flush=True)
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    ap.add_argument('--n_train', type=int, default=1536)
    ap.add_argument('--n_eval', type=int, default=256)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--goals', action='store_true')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    for sp in args.splits:
        n_sc = args.n_train if sp == 'train' else args.n_eval
        collect_split_s59(split=sp, n_scenes=n_sc, workers=args.workers, force=args.force)
    if 'train' in args.splits:
        compute_and_save_act_norm_stats_s59()
    if args.goals:
        collect_eval_goals_s59(workers=min(args.workers, 16), force=args.force)


if __name__ == '__main__':
    main()
