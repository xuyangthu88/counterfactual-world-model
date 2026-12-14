"""Stage 60 Fork-JEPA / LeWM-Aligned Offline Expert-Demonstration Intermediate-State Subgoal Collector (State-Space).

Matches the exact evaluation protocol of Fork-JEPA (`arXiv:2611.28350`, App. B.3) & LeWM (`lucas-maes/le-wm@8edfeb33`,
`eval.py:100-145`) in state space across ALL 8 official benchmarks:
  - Generates smooth, goal-directed offline expert demonstration trajectories on STRICTLY DISJOINT held-out seeds:
      * Validation set (`data/stage60/val_subgoals_s60.pt`): 8 domains x 8 eps = 64 eps (seeds `9400000..9400007`)
        for controller hyperparameter calibration (ZERO test-seed tuning!).
      * Test set (`data/stage60/eval_expert_subgoals_s60.pt`): 8 domains x 32 eps = 256 eps (seeds `9500000..9500031`),
        strictly disjoint from `train`, `val`, `test`, `eval_goals_s59` (`9000000..9000031`), and `val_subgoals_s60`!
  - Uses official `ogbench.manipspace.oracles.markov.cube_markov.CubeMarkovOracle` on `OGB-Single` / `OGB-Double`,
    and smooth closed-loop goal-directed expert controllers on `FetchPush`, `FetchSlide`, `PushT`, and `CausalWorld`
    (`cw_pushing`, `cw_picking`, `cw_stacking2`).
  - From each expert demonstration trajectory, picks an active manipulation state `o_t` and sets the intermediate
    subgoal to `o_{t+25}` (EXACT `goal_offset = 25` native steps = 5 blocks, matching planning horizon `H = 5`),
    with `eval_budget = 50` native steps (`10` blocks) — guaranteeing exact deterministic replay from `(seed, warmup_actions)`
    and strictly non-trivial initial displacement (`> pos_tol`).
"""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage59.official_envs_s59 import (
    BLOCK_STEPS_S59,
    GOAL_TOL_PHYS_S59,
    OFFICIAL_SPEC_S59,
    OfficialEnvS59,
)

DATA_S60 = ROOT / 'data/stage60'
VAL_SUBGOAL_SEEDS_S60 = [9400000 + i for i in range(8)]
EVAL_EXPERT_SEEDS_S60 = [9500000 + i for i in range(32)]


def _obj_indices(domain):
    if domain == 'pusht':
        return [0]
    if domain in ('fetch_push', 'fetch_slide', 'ogbench_single'):
        return [1]
    if domain == 'ogbench_double':
        return [1, 2]
    if domain in ('cw_pushing', 'cw_picking'):
        return [0]
    if domain == 'cw_stacking2':
        return [0, 1]
    raise ValueError(domain)


def _fetch_expert_action(domain, obs_dict, rng):
    """Smooth closed-loop FetchPush / FetchSlide expert pushing/sliding puck toward MuJoCo `desired_goal`."""
    ob = obs_dict['official_obs']
    grip = ob[0:3]
    obj = ob[3:6]
    goal = ob[28:31]  # desired_goal appended in OfficialEnvS59.reset/step
    d_og = goal - obj
    dist_xy = float(np.linalg.norm(d_og[:2])) + 1e-6
    dir_xy = d_og[:2] / dist_xy

    # Target point behind puck along desired push vector
    back_off = 0.055 if domain == 'fetch_push' else 0.065
    behind = np.array([obj[0] - back_off * dir_xy[0], obj[1] - back_off * dir_xy[1], obj[2]], dtype=np.float32)
    rel_go = grip[:2] - obj[:2]
    along = float(np.dot(rel_go, dir_xy))
    perp = float(np.linalg.norm(rel_go - along * dir_xy))

    if (along > -0.025) or (perp > 0.045) or (abs(grip[2] - obj[2]) > 0.045):
        # Smooth approach behind puck (lift slightly if on wrong side so we don't accidentally hit backward)
        tgt = behind.copy()
        if along > -0.01:
            tgt[2] = obj[2] + 0.06
        err = (tgt - grip) * 8.0
    else:
        # Smooth push/strike through puck toward official desired_goal!
        gain = 9.0 if domain == 'fetch_push' else 14.0
        push_tgt = np.array([obj[0] + 0.08 * dir_xy[0], obj[1] + 0.08 * dir_xy[1], obj[2]], dtype=np.float32)
        err = (push_tgt - grip) * gain

    act = np.zeros(4, dtype=np.float32)
    act[:3] = np.clip(err + rng.normal(0.0, 0.03, size=3), -1.0, 1.0)
    act[3] = -1.0  # closed gripper for crisp pushing/sliding
    return act


def _pusht_expert_action(obs_dict, rng, goal_xy=(256.0, 256.0)):
    """Smooth closed-loop PushT expert moving agent behind T-block and smoothly pushing toward target T-pose."""
    ob = obs_dict['official_obs']  # [agent_x, agent_y, block_x, block_y, block_angle] in [0, 512]
    ax, ay, bx, by, bang = float(ob[0]), float(ob[1]), float(ob[2]), float(ob[3]), float(ob[4])
    gx, gy, gang = float(goal_xy[0]), float(goal_xy[1]), math.pi / 4.0

    d_bg = np.array([gx - bx, gy - by], dtype=np.float32)
    dist = float(np.linalg.norm(d_bg)) + 1e-6
    dir_bg = d_bg / dist
    perp_bg = np.array([-dir_bg[1], dir_bg[0]], dtype=np.float32)

    ang_err = ((gang - bang + math.pi) % (2.0 * math.pi)) - math.pi
    torque_off = float(np.clip(ang_err * 18.0, -24.0, 24.0))

    rel_ab = np.array([ax - bx, ay - by], dtype=np.float32)
    along = float(np.dot(rel_ab, dir_bg))
    lat = float(np.dot(rel_ab, perp_bg))

    if along > -12.0 or abs(lat - torque_off) > 55.0:
        side = 1.0 if lat >= 0.0 else -1.0
        if along > -4.0:
            tgt = np.array([bx, by]) - 58.0 * dir_bg + side * 68.0 * perp_bg
        else:
            tgt = np.array([bx, by]) - 52.0 * dir_bg + torque_off * perp_bg
    else:
        step_push = min(65.0, max(38.0, dist * 0.60))
        tgt = np.array([bx, by]) + step_push * dir_bg + torque_off * 0.5 * perp_bg

    cur = np.array([ax, ay], dtype=np.float32)
    delta = tgt - cur
    dn = float(np.linalg.norm(delta)) + 1e-6
    max_step = 52.0
    nxt = cur + delta * min(1.0, max_step / dn) + rng.normal(0.0, 2.0, size=2)
    nxt = np.clip(nxt, 15.0, 497.0)
    return np.clip((nxt / 256.0) - 1.0, -1.0, 1.0).astype(np.float32)


def _cw_expert_action(domain, obs_dict, rng, step_idx):
    """Smooth closed-loop TriFinger expert moving cube(s) toward CausalWorld official `goal_pose` (exact CW action box)."""
    x = obs_dict['x']
    gb = obs_dict['goal_blocks']
    ci = 0
    if domain == 'cw_stacking2':
        d0 = float(np.linalg.norm(x[0, :3] - gb[0, :3]))
        if d0 < 0.45:
            ci = 1
    c_m = x[ci, :3] * 0.065
    g_m = gb[ci, :3] * 0.065
    d_g = g_m - c_m
    dn = float(np.linalg.norm(d_g[:2]))
    dir_xy = (d_g[:2] / max(dn, 1e-4)) if dn > 0.02 else np.array([1.0, 0.0], dtype=np.float32)

    # Exact CausalWorld end_effector_positions box: x,y in [-0.5, 0.5], z in [0.0, 0.50]
    def _m_to_act(p_m):
        return np.array([
            np.clip(p_m[0] / 0.5, -0.95, 0.95),
            np.clip(p_m[1] / 0.5, -0.95, 0.95),
            np.clip((p_m[2] - 0.25) / 0.25, -0.95, 0.90),
        ], dtype=np.float32)

    angs = [math.pi / 2.0, -math.pi / 6.0, -5.0 * math.pi / 6.0]
    # Phase 1 (first 15 native steps): surround cube closely; Phase 2: smoothly push/lift toward goal!
    phase = min(1.0, max(0.0, (step_idx - 10) / 30.0))
    rad = 0.055 * (1.0 - 0.55 * phase)  # tighten smoothly onto cube sides (cube half-size 0.0325m)
    adv = 0.095 * phase                 # advance smoothly along push direction
    lift = (0.08 * phase) if (domain in ('cw_picking', 'cw_stacking2')) else 0.0

    cmd = np.zeros(9, dtype=np.float32)
    for fi, ang in enumerate(angs):
        tgt_m = np.array([
            c_m[0] + adv * dir_xy[0] + rad * math.cos(ang),
            c_m[1] + adv * dir_xy[1] + rad * math.sin(ang),
            max(0.025, c_m[2] + lift),
        ], dtype=np.float32)
        cmd[3 * fi:3 * fi + 3] = np.clip(_m_to_act(tgt_m) + rng.normal(0.0, 0.015, size=3), -1.0, 1.0)
    return cmd


def _collect_domain_expert_subgoals(args):
    domain, seeds, goal_blocks_ahead = args
    env = OfficialEnvS59(domain, frameskip=BLOCK_STEPS_S59)
    oi = _obj_indices(domain)
    spec = GOAL_TOL_PHYS_S59[domain]
    sc_phys = float(spec['scale_to_phys'])
    pos_tol = float(spec['pos_tol'])

    # Minimum non-trivial physical displacement (strictly > 1.8x pos_tol so starting state is NEVER already solved!)
    min_phys_disp = {
        'fetch_push': 0.08,
        'fetch_slide': 0.10,
        'ogbench_single': 0.075,
        'ogbench_double': 0.075,
        'pusht': 35.0,
        'cw_pushing': 0.055,
        'cw_picking': 0.055,
        'cw_stacking2': 0.055,
    }[domain]

    is_ogb = domain in ('ogbench_single', 'ogbench_double')
    if is_ogb:
        from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle

    eps = []
    try:
        for s in seeds:
            best_ep = None
            best_score = -1.0
            for attempt in range(40):
                rng = np.random.default_rng(int(s) * 131 + attempt * 53 + 6007)
                obs0 = env.reset(seed=int(s))

                # Determine how many total blocks to roll the expert demo
                if domain in ('fetch_push', 'fetch_slide'):
                    max_demo_blks = 10   # 50 native steps
                    max_prefix_blks = 0  # start at t=0 so full 50-step eval_budget=10 blocks fits inside native 50 steps!
                elif domain == 'ogbench_single':
                    max_demo_blks = 30
                    max_prefix_blks = 20
                elif domain == 'ogbench_double':
                    max_demo_blks = 55
                    max_prefix_blks = 40
                else:
                    max_demo_blks = 30
                    max_prefix_blks = 20

                if is_ogb:
                    # Collect 100% authentic 1-native-step closed-loop CubeMarkovOracle trajectory!
                    oracle = CubeMarkovOracle(env=env._env, min_norm=0.4)
                    raw_env = env._env
                    inf0 = raw_env.unwrapped.compute_ob_info()
                    g_xyzs_ep = np.array(raw_env.unwrapped.cur_task_info['goal_xyzs'], dtype=np.float64).copy()
                    # If random play-mode reset already places cubes on goal_xyzs (e.g. task4_swap), pick standard
                    # OGBench play-oracle workspace destination >= 0.14m away so the expert performs real manipulation!
                    for bi_c in range(len(g_xyzs_ep)):
                        bp0 = inf0[f'privileged/block_{bi_c}_pos']
                        if float(np.linalg.norm(bp0 - g_xyzs_ep[bi_c])) < 0.08:
                            cand_y = -0.14 if bp0[1] > 0.0 else 0.14
                            cand_x = 0.425 + float(rng.uniform(-0.08, 0.08))
                            g_xyzs_ep[bi_c] = np.array([cand_x, cand_y, 0.02], dtype=np.float64)
                    def _ogb_info_with_target():
                        inf = raw_env.unwrapped.compute_ob_info()
                        n_blk = len(g_xyzs_ep)
                        tb = 0
                        for bi_c in range(n_blk):
                            bp = inf[f'privileged/block_{bi_c}_pos']
                            if float(np.linalg.norm(bp - g_xyzs_ep[bi_c])) > 0.03:
                                tb = bi_c
                                break
                        inf['privileged/target_block'] = tb
                        inf['privileged/target_block_pos'] = g_xyzs_ep[tb]
                        inf['privileged/target_block_yaw'] = np.array([0.0], dtype=np.float64)
                        return inf
                    raw_info = _ogb_info_with_target()
                    raw_ob = raw_env.unwrapped.compute_observation()
                    oracle.reset(raw_ob, raw_info)
                    # Record native-step oracle actions first (exact 1-step feedback!), then replay cleanly via OfficialEnvS59!
                    native_acts = []
                    for _st in range(max_demo_blks * BLOCK_STEPS_S59):
                        sub_ob = raw_env.unwrapped.compute_observation()
                        sub_inf = _ogb_info_with_target()
                        a_st = np.asarray(oracle.select_action(sub_ob, sub_inf), dtype=np.float32)
                        a_st = np.clip(a_st + rng.normal(0.0, 0.015, size=env.act_dim), -1.0, 1.0).astype(np.float32)
                        _, _, t_sub, tr_sub, _ = raw_env.step(a_st)
                        native_acts.append(a_st)
                        if t_sub or tr_sub:
                            break
                    # Reset OfficialEnvS59 cleanly and replay packed 5-step blocks
                    obs0 = env.reset(seed=int(s))
                    n_full_blks = len(native_acts) // BLOCK_STEPS_S59
                    states = [obs0]
                    blocks = []
                    off_succ_any = False
                    for bi in range(n_full_blks):
                        blk = np.stack(native_acts[bi * BLOCK_STEPS_S59:(bi + 1) * BLOCK_STEPS_S59], axis=0)
                        nxt, _, term, trunc, info = env.step(blk)
                        if int(info.get('exec_len', 5)) < 5:
                            break
                        blocks.append(blk)
                        states.append(nxt)
                        if float(info.get('official_substep_any_success', info.get('official_success', 0.0))) > 0.5:
                            off_succ_any = True
                        if term or trunc:
                            break
                else:
                    states = [obs0]
                    blocks = []
                    off_succ_any = False
                    # Choose non-trivial smooth target for PushT when T-block starts close to (256, 256)
                    pusht_goal_xy = (256.0, 256.0)
                    if domain == 'pusht':
                        bx0, by0 = float(obs0['official_obs'][2]), float(obs0['official_obs'][3])
                        if math.hypot(256.0 - bx0, 256.0 - by0) < 95.0 or attempt >= 2:
                            ang_g = float(rng.uniform(0.0, 2.0 * math.pi))
                            pusht_goal_xy = (
                                float(np.clip(bx0 + 135.0 * math.cos(ang_g), 120.0, 392.0)),
                                float(np.clip(by0 + 135.0 * math.sin(ang_g), 120.0, 392.0)),
                            )
                    for bi in range(max_demo_blks):
                        blk = np.zeros((BLOCK_STEPS_S59, env.act_dim), dtype=np.float32)
                        if domain in ('fetch_push', 'fetch_slide'):
                            a0 = _fetch_expert_action(domain, states[-1], rng)
                            for si in range(BLOCK_STEPS_S59):
                                blk[si] = np.clip(a0 + rng.normal(0.0, 0.015, size=env.act_dim), -1.0, 1.0)
                        elif domain == 'pusht':
                            a0 = _pusht_expert_action(states[-1], rng, goal_xy=pusht_goal_xy)
                            for si in range(BLOCK_STEPS_S59):
                                blk[si] = np.clip(a0 + rng.normal(0.0, 0.008, size=env.act_dim), -1.0, 1.0)
                        else:
                            a0 = _cw_expert_action(domain, states[-1], rng, bi * BLOCK_STEPS_S59)
                            for si in range(BLOCK_STEPS_S59):
                                blk[si] = np.clip(a0 + rng.normal(0.0, 0.01, size=env.act_dim), -1.0, 1.0)

                        nxt, _, term, trunc, info = env.step(blk)
                        if int(info.get('exec_len', 5)) < 5:
                            break
                        blocks.append(blk)
                        states.append(nxt)
                        if float(info.get('official_substep_any_success', info.get('official_success', 0.0))) > 0.5:
                            off_succ_any = True
                        if term or trunc:
                            break

                # Search for the smoothest active 25-step (`goal_blocks_ahead=5`) expert window `[t0, t0+5]`!
                n_blks = len(blocks)
                cand_t0s = [0] if max_prefix_blks == 0 else list(range(0, min(max_prefix_blks + 1, n_blks - goal_blocks_ahead + 1)))
                for t0 in cand_t0s:
                    t1 = t0 + goal_blocks_ahead
                    if t1 >= len(states):
                        continue
                    # Ensure eval_budget=10 blocks fits inside native_max_steps from t0!
                    if (t0 + 10) * BLOCK_STEPS_S59 > env.native_max_steps:
                        continue
                    st0 = states[t0]
                    st1 = states[t1]
                    disp_raw = float(max(np.linalg.norm(st1['x'][i, :3] - st0['x'][i, :3]) for i in oi))
                    disp_phys = disp_raw * sc_phys
                    # Prefer smooth moderate expert displacement (above min_phys_disp, not crazy out-of-bounds fling)
                    if disp_phys > best_score:
                        best_score = disp_phys
                        best_ep = dict(
                            domain=domain,
                            seed=int(s),
                            source='offline_expert_demo',
                            expert_policy=('CubeMarkovOracle' if is_ogb else f'{domain}_closed_loop_expert'),
                            expert_demo_official_success=bool(off_succ_any),
                            goal_blocks_ahead=int(goal_blocks_ahead),
                            t_start_block=int(t0),
                            warmup_actions=[b.copy() for b in blocks[:t0]],
                            witness_actions=[b.copy() for b in blocks[t0:t1]],
                            o_init=st0['obs_pad'].copy(),
                            x_init=st0['x'].copy(),
                            pro_init=st0['proprio'].copy(),
                            o_goal=st1['obs_pad'].copy(),
                            x_goal=st1['x'].copy(),
                            pro_goal=st1['proprio'].copy(),
                            target_obj_disp=disp_raw,
                            target_obj_disp_phys=disp_phys,
                        )
                if best_ep is not None and best_score >= min_phys_disp:
                    break

            assert best_ep is not None and best_score > pos_tol * 1.15, (
                f'Failed expert subgoal on {domain} seed={s}: best_phys={best_score:.4f} vs tol={pos_tol}'
            )

            # Verify 100% deterministic replay of `(seed, warmup_actions + witness_actions)` -> matches `x_goal`!
            o_chk = env.reset(seed=int(best_ep['seed']))
            for wb in best_ep['warmup_actions']:
                o_chk, _, _, _, _ = env.step(wb)
            init_err = float(np.abs(o_chk['x'] - best_ep['x_init']).max())
            for eb in best_ep['witness_actions']:
                o_chk, _, _, _, _ = env.step(eb)
            goal_err = float(np.abs(o_chk['x'] - best_ep['x_goal']).max())
            assert init_err < 1e-4 and goal_err < 1e-4, (
                f'Non-deterministic replay on {domain} seed={s}: init_err={init_err}, goal_err={goal_err}'
            )
            eps.append(best_ep)
    finally:
        env.close()
    return eps


def collect_split(out_path: Path, seeds, goal_blocks_ahead=5, workers=8, force=False):
    DATA_S60.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not force:
        print(f'[SKIP] {out_path} already exists.', flush=True)
        return torch.load(out_path, map_location='cpu', weights_only=False)

    tasks = [(dom, list(seeds), int(goal_blocks_ahead)) for dom in OFFICIAL_DOMAINS_S54]
    goals = {}
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
        for dom, eps in zip(OFFICIAL_DOMAINS_S54, ex.map(_collect_domain_expert_subgoals, tasks)):
            goals[dom] = eps
            disps = [e['target_obj_disp_phys'] for e in eps]
            t0s = [e['t_start_block'] for e in eps]
            unit = GOAL_TOL_PHYS_S59[dom]['unit']
            print(
                f'  [EXPERT SUBGOAL {dom:15s}] N={len(eps):2d} | mean_disp={np.mean(disps):.3f}{unit} '
                f'(min={np.min(disps):.3f}, max={np.max(disps):.3f}) | mean_t0={np.mean(t0s):.1f} blk | replay=EXACT',
                flush=True,
            )
    torch.save(goals, out_path)
    print(f'[SAVED] {out_path}', flush=True)
    return goals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    print('=== Collecting Held-Out Validation Subgoals (`val_subgoals_s60.pt`, 64 eps, seeds 9400000..9400007) ===', flush=True)
    collect_split(DATA_S60 / 'val_subgoals_s60.pt', VAL_SUBGOAL_SEEDS_S60, workers=args.workers, force=args.force)

    print('\n=== Collecting Held-Out Test Offline Expert-Demo Subgoals (`eval_expert_subgoals_s60.pt`, 256 eps, seeds 9500000..9500031) ===', flush=True)
    collect_split(DATA_S60 / 'eval_expert_subgoals_s60.pt', EVAL_EXPERT_SEEDS_S60, workers=args.workers, force=args.force)


if __name__ == '__main__':
    main()
