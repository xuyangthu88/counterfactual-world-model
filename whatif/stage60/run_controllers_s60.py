"""Stage 60 Unified Controller Runner: Track A (`Causal-MPPI+Diff` on Expert & Random Subgoals) & Track B (`Causal-TDMPC` Official Full-Horizon).

Supports clean sharding across healthy 0-ECC GPUs (`0, 1, 3, 6, 7, 9`), strict `val`-only hyperparameter calibration
(`val_subgoals_s60.pt`), and symmetric upgraded `Colored-MPPI` for JEPA baselines (`LeWM`, `Fork-JEPA`, `CF-JEPA`)!
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage59.collect_official_s59 import DATA_S59
from whatif.stage59.train_and_eval_s59 import load_model_s59
from whatif.stage60.causal_mppi_diff_s60 import (
    Stage60TrajectoryAdapter,
    evaluate_subgoal_control_s60,
)
from whatif.stage60.causal_tdmpc_s60 import run_track_b_domain_s60
from whatif.stage60.collect_expert_subgoals_s60 import DATA_S60
from whatif.stage60.train_and_eval_s60 import RES_S60, WHATIF_CONFIGS_S60, load_model_s60


def _load_any_model(model_kind, device, load_readout=False):
    if model_kind == 'random_ref':
        return None, None, None
    if model_kind in WHATIF_CONFIGS_S60 or model_kind.startswith('val_ab_'):
        return load_model_s60(model_kind, device, load_readout=False)
    return load_model_s59(model_kind, device, load_readout=load_readout)


def run_track_a(
    model_kind: str,
    goal_set: str = 'expert',
    domains=None,
    out_path=None,
    batch_envs: int = 8,
    diff_steps: int = 3,
    w_rot: float = 0.60,
    w_vel: float = 0.45,
    w_app: float = 0.06,
    w_ee: float = 0.12,
    use_compile: bool = True,
    device: str = 'cuda',
):
    RES_S60.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    if goal_set == 'expert':
        goals = torch.load(DATA_S60 / 'eval_expert_subgoals_s60.pt', map_location='cpu', weights_only=False)
    elif goal_set == 'val':
        goals = torch.load(DATA_S60 / 'val_subgoals_s60.pt', map_location='cpu', weights_only=False)
    elif goal_set == 'random_s59':
        goals = torch.load(DATA_S59 / 'eval_goals_s59.pt', map_location='cpu', weights_only=False)
    else:
        raise ValueError(f'Unknown goal_set={goal_set}')

    act_stats = torch.load(DATA_S59 / 'act_norm_stats_s59.pt', map_location='cpu', weights_only=False)
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)

    m, _, _ = _load_any_model(model_kind, dev, load_readout=False)
    adapter = Stage60TrajectoryAdapter(
        model_kind, m, device=dev,
        cf_jepa_prosp=(model_kind == 'cf_jepa_s59'),
        use_fast_sparse=True, use_compile=use_compile,
        w_rot=w_rot, w_vel=w_vel, w_app=w_app, w_ee=w_ee,
    )

    per_domain = {}
    for dom in dom_list:
        t0 = time.monotonic()
        res = evaluate_subgoal_control_s60(
            dom, adapter, goals[dom], act_stats[dom]['mean'], act_stats[dom]['std'],
            eval_blocks=10, horizon=5, num_samples=300, num_elites=30, num_iters=None,
            diff_steps=(diff_steps if adapter.is_whatif else 0),
            batch_envs=batch_envs, device=dev,
        )
        per_domain[dom] = res
        print(
            f'  [TRACK-A:{goal_set:10s} {model_kind:24s} | {dom:15s}] '
            f'earlyStop={res["subgoal_early_stop_success_rate"]*100:5.1f}% '
            f'blkAny={res["block_any_success_rate"]*100:5.1f}% '
            f'finHold={res["final_success_rate"]*100:5.1f}% '
            f'red={res["mean_dist_reduction_pct"]:+5.1f}% '
            f'ang={res["mean_final_ang_deg"]:4.1f}d '
            f'| ms={res["plan_ms_per_block"]:5.1f} dt={time.monotonic()-t0:.1f}s',
            flush=True,
        )

    def _avg(k):
        return float(np.mean([per_domain[d][k] for d in dom_list]))

    out = dict(
        summary=dict(
            model=model_kind, goal_set=goal_set, n_domains=len(dom_list),
            controller=('Causal-MPPI+Diff' if adapter.is_whatif and diff_steps > 0 else 'Colored-MPPI'),
            w_rot=w_rot, w_vel=w_vel, w_app=w_app, w_ee=w_ee, diff_steps=diff_steps,
            mean_subgoal_early_stop_success_rate=_avg('subgoal_early_stop_success_rate'),
            mean_block_any_success_rate=_avg('block_any_success_rate'),
            mean_final_success_rate=_avg('final_success_rate'),
            mean_dist_reduction_pct=_avg('mean_dist_reduction_pct'),
            mean_best_dist_reduction_pct=_avg('mean_best_dist_reduction_pct'),
            mean_official_env_final_success_rate=_avg('official_env_final_success_rate'),
            mean_official_env_substep_any_success_rate=_avg('official_env_substep_any_success_rate'),
            mean_plan_ms_per_block=_avg('plan_ms_per_block'),
        ),
        per_domain=per_domain,
    )
    out_p = Path(out_path) if out_path else (RES_S60 / f'track_a_{goal_set}_{model_kind}.json')
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    print(
        f'[SAVED] {out_p} | 8D earlyStop={out["summary"]["mean_subgoal_early_stop_success_rate"]*100:.1f}% '
        f'finHold={out["summary"]["mean_final_success_rate"]*100:.1f}% red={out["summary"]["mean_dist_reduction_pct"]:+.1f}%',
        flush=True,
    )


def merge_track_a(model_kind: str, goal_set: str, shard_paths):
    per_domain = {}
    meta_s = None
    for sp in shard_paths:
        obj = json.loads(Path(sp).read_text())
        per_domain.update(obj['per_domain'])
        if meta_s is None:
            meta_s = obj['summary']
    assert set(per_domain.keys()) == set(OFFICIAL_DOMAINS_S54)
    ordered = {dom: per_domain[dom] for dom in OFFICIAL_DOMAINS_S54}
    def _avg(k):
        return float(np.mean([ordered[d][k] for d in OFFICIAL_DOMAINS_S54]))
    out = dict(
        summary=dict(
            model=model_kind, goal_set=goal_set, n_domains=8,
            controller=meta_s.get('controller', 'Causal-MPPI+Diff'),
            w_rot=meta_s.get('w_rot', 0.60), w_vel=meta_s.get('w_vel', 0.45),
            w_app=meta_s.get('w_app', 0.06), w_ee=meta_s.get('w_ee', 0.12),
            diff_steps=meta_s.get('diff_steps', 3),
            mean_subgoal_early_stop_success_rate=_avg('subgoal_early_stop_success_rate'),
            mean_block_any_success_rate=_avg('block_any_success_rate'),
            mean_final_success_rate=_avg('final_success_rate'),
            mean_dist_reduction_pct=_avg('mean_dist_reduction_pct'),
            mean_best_dist_reduction_pct=_avg('mean_best_dist_reduction_pct'),
            mean_official_env_final_success_rate=_avg('official_env_final_success_rate'),
            mean_official_env_substep_any_success_rate=_avg('official_env_substep_any_success_rate'),
            mean_plan_ms_per_block=_avg('plan_ms_per_block'),
        ),
        per_domain=ordered,
    )
    out_p = RES_S60 / f'track_a_{goal_set}_{model_kind}.json'
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    for sp in shard_paths:
        Path(sp).unlink(missing_ok=True)
    print(
        f'[MERGED] {out_p} | earlyStop={out["summary"]["mean_subgoal_early_stop_success_rate"]*100:.1f}% '
        f'finHold={out["summary"]["mean_final_success_rate"]*100:.1f}% red={out["summary"]["mean_dist_reduction_pct"]:+.1f}%',
        flush=True,
    )


def run_track_b(
    arm_name: str,
    domains=None,
    online_episodes: int = 128,
    offline_steps: int = 600,
    out_path=None,
    device: str = 'cuda',
):
    RES_S60.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)

    if arm_name == 'sac_her':
        wm_m, wm_ro = None, None
    else:
        wm_m, wm_ro, _ = _load_any_model(arm_name, dev, load_readout=(not (arm_name.startswith('whatif_') or arm_name.startswith('ab_'))))

    per_domain = {}
    for dom in dom_list:
        per_domain[dom] = run_track_b_domain_s60(
            dom, arm_name, wm_model=wm_m, wm_readout=wm_ro, data_dir=DATA_S59,
            online_episodes=online_episodes, offline_steps=offline_steps, device=dev,
        )

    def _avg(k):
        return float(np.mean([per_domain[d][k] for d in dom_list]))

    out = dict(
        summary=dict(
            arm=arm_name, n_domains=len(dom_list), online_episodes=int(online_episodes),
            offline_steps=int(offline_steps),
            mean_official_final_success_rate=_avg('official_final_success_rate'),
            mean_official_block_any_success_rate=_avg('official_block_any_success_rate'),
            mean_official_substep_any_success_rate=_avg('official_substep_any_success_rate'),
            mean_plan_ms_per_block=_avg('plan_ms_per_block'),
        ),
        per_domain=per_domain,
    )
    out_p = Path(out_path) if out_path else (RES_S60 / f'track_b_official_{arm_name}.json')
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    print(
        f'[SAVED] {out_p} | offSubAny={out["summary"]["mean_official_substep_any_success_rate"]*100:.1f}% '
        f'offFin={out["summary"]["mean_official_final_success_rate"]*100:.1f}%',
        flush=True,
    )


def merge_track_b(arm_name: str, shard_paths):
    per_domain = {}
    meta_s = None
    for sp in shard_paths:
        obj = json.loads(Path(sp).read_text())
        per_domain.update(obj['per_domain'])
        if meta_s is None:
            meta_s = obj['summary']
    assert set(per_domain.keys()) == set(OFFICIAL_DOMAINS_S54)
    ordered = {dom: per_domain[dom] for dom in OFFICIAL_DOMAINS_S54}
    def _avg(k):
        return float(np.mean([ordered[d][k] for d in OFFICIAL_DOMAINS_S54]))
    out = dict(
        summary=dict(
            arm=arm_name, n_domains=8,
            online_episodes=meta_s.get('online_episodes', 128),
            offline_steps=meta_s.get('offline_steps', 600),
            mean_official_final_success_rate=_avg('official_final_success_rate'),
            mean_official_block_any_success_rate=_avg('official_block_any_success_rate'),
            mean_official_substep_any_success_rate=_avg('official_substep_any_success_rate'),
            mean_plan_ms_per_block=_avg('plan_ms_per_block'),
        ),
        per_domain=ordered,
    )
    out_p = RES_S60 / f'track_b_official_{arm_name}.json'
    out_p.write_text(json.dumps(out, indent=2) + '\n')
    for sp in shard_paths:
        Path(sp).unlink(missing_ok=True)
    print(
        f'[MERGED] {out_p} | offSubAny={out["summary"]["mean_official_substep_any_success_rate"]*100:.1f}% '
        f'offFin={out["summary"]["mean_official_final_success_rate"]*100:.1f}%',
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['track_a', 'merge_track_a', 'track_b', 'merge_track_b'])
    ap.add_argument('--model', type=str, required=True)
    ap.add_argument('--goal_set', type=str, default='expert', choices=['expert', 'val', 'random_s59'])
    ap.add_argument('--domains', nargs='+', default=None)
    ap.add_argument('--out', type=str, default=None)
    ap.add_argument('--shards', nargs='+', default=None)
    ap.add_argument('--batch_envs', type=int, default=8)
    ap.add_argument('--diff_steps', type=int, default=3)
    ap.add_argument('--w_rot', type=float, default=0.60)
    ap.add_argument('--w_vel', type=float, default=0.45)
    ap.add_argument('--w_app', type=float, default=0.06)
    ap.add_argument('--w_ee', type=float, default=0.12)
    ap.add_argument('--no_compile', action='store_true')
    ap.add_argument('--online_episodes', type=int, default=128)
    ap.add_argument('--offline_steps', type=int, default=600)
    ap.add_argument('--device', type=str, default='cuda')
    args = ap.parse_args()

    if args.mode == 'track_a':
        run_track_a(
            args.model, goal_set=args.goal_set, domains=args.domains, out_path=args.out,
            batch_envs=args.batch_envs, diff_steps=args.diff_steps,
            w_rot=args.w_rot, w_vel=args.w_vel, w_app=args.w_app, w_ee=args.w_ee,
            use_compile=(not args.no_compile), device=args.device,
        )
    elif args.mode == 'merge_track_a':
        merge_track_a(args.model, args.goal_set, args.shards)
    elif args.mode == 'track_b':
        run_track_b(
            args.model, domains=args.domains, online_episodes=args.online_episodes,
            offline_steps=args.offline_steps, out_path=args.out, device=args.device,
        )
    elif args.mode == 'merge_track_b':
        merge_track_b(args.model, args.shards)


if __name__ == '__main__':
    main()
