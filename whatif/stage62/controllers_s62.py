"""Stage 62 Bug-Fixed Track A (`Colored-MPPI`), Track B (`Causal-TDMPC-S62`) & Same-GPU `bs=1` Latency Runner.

Fixes Audit Bug #2 cleanly:
  - `Stage62TrajectoryAdapter.prepare_step_batch` ALWAYS calls `abduct_cached(..., prev_mem=None)` on the
    exact 2-transition sliding window (`ent_hist`, `pro_hist`, `act_hist_node`, `hist_valid`), strictly
    matching training and eliminating the Stage 60/61 recurrent-memory double-counting bug across EVERY
    WhatIf variant (`v8.6`, `v8.5`, `v8.4`, `v8.3.1`)!
  - All Track A, Track B, and latency outputs are saved as strict RFC-8259 JSON (`dump_strict_json`).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage57.whatif_v8_s57 import extract_attr_s57
from whatif.stage59.collect_official_s59 import DATA_S59
from whatif.stage59.official_envs_s59 import BLOCK_STEPS_S59
from whatif.stage60.causal_mppi_diff_s60 import (
    CausalMPPIDiffPlannerS60,
    Stage60TrajectoryAdapter,
    evaluate_subgoal_control_s60,
)
from whatif.stage60.collect_expert_subgoals_s60 import DATA_S60
from whatif.stage61.fast_whatif_v85_s61 import FastSparseWhatIfV85
from whatif.stage61.whatif_v85_s61 import PureNeuralSCMWhatIfV85
from whatif.stage62.causal_tdmpc_s62 import run_track_b_domain_s62
from whatif.stage62.fast_whatif_v86_s62 import FastSparseWhatIfV86
from whatif.stage62.official_rewards_s62 import RES_S62, OfficialEnvS62, dump_strict_json
from whatif.stage62.train_and_eval_s62 import load_model_s62
from whatif.stage62.whatif_v86_s62 import PureNeuralSCMWhatIfV86


class Stage62TrajectoryAdapter(Stage60TrajectoryAdapter):
    """Track A trajectory adapter fixing Audit Bug #2 (`prev_mem=None` sliding window — zero double-counting!)."""

    def __init__(self, model_kind, model, device='cuda', use_fast_sparse=True, use_compile=True, **kwargs):
        self._is_v86 = isinstance(model, PureNeuralSCMWhatIfV86)
        self._is_v85 = isinstance(model, PureNeuralSCMWhatIfV85)
        if self._is_v86 or self._is_v85:
            super().__init__(model_kind, model=None, device=device, use_fast_sparse=False, use_compile=False, **kwargs)
            model = model.eval()
            self.raw_model = model
            if use_fast_sparse:
                fast_cls = FastSparseWhatIfV86 if self._is_v86 else FastSparseWhatIfV85
                self.model = fast_cls(model, use_compile=use_compile, compile_mode='reduce-overhead').to(self.device)
                self.diff_model = fast_cls(model, use_compile=False).to(self.device)
                self.diff_model.freeze_weights_for_diff()
            else:
                self.model = model
                self.diff_model = model
            self.use_mem = False  # Strictly sliding 2-transition window (`prev_mem=None`), matching training!
        else:
            super().__init__(model_kind, model=model, device=device, use_fast_sparse=use_fast_sparse, use_compile=use_compile, **kwargs)
            self.use_mem = False  # Fix double-counting identically for v8.4 / v8.3.1 fair comparisons too!

    @torch.no_grad()
    def prepare_step_batch(self, obs_list, env_ids, update_memory=True):
        if not (self._is_v86 or self._is_v85):
            return super().prepare_step_batch(obs_list, env_ids, update_memory=False)
        self._step_cache_batch = None
        self._cfj_delta_h_batch = None
        db = self._to_batch_tensors(obs_list)
        attr, valid = extract_attr_s57(db)
        # Strictly `prev_mem=None` matching training (Audit Bug #2 FIXED: zero history double-counting!)
        c = self.model.abduct_cached(
            db['ent_hist'], db['pro_hist'], db['act_hist_node'],
            attr, valid, db['domain_id'], prev_mem=None, hist_valid=db['hist_valid'],
        )
        self._step_cache_batch = c


def run_track_a_s62(model_kind, manifest='expert_s60', domains=None, out_path=None, batch_envs=8, device='cuda'):
    RES_S62.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    if manifest == 'expert_s60':
        goals = torch.load(DATA_S60 / 'eval_expert_subgoals_s60.pt', map_location='cpu', weights_only=False)
    elif manifest == 'random_s59':
        goals = torch.load(DATA_S59 / 'eval_goals_s59.pt', map_location='cpu', weights_only=False)
    else:
        raise ValueError(manifest)
    act_stats = torch.load(DATA_S59 / 'act_norm_stats_s59.pt', map_location='cpu', weights_only=False)
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)

    m, _, _ = load_model_s62(model_kind, dev, load_readout=False)
    adapter = Stage62TrajectoryAdapter(
        model_kind, m, device=dev, use_fast_sparse=True, use_compile=True,
        w_rot=0.60, w_vel=0.45, w_app=0.06, w_ee=0.12,
    )

    per_dom = {}
    for dom in dom_list:
        t0 = time.monotonic()
        res_d = evaluate_subgoal_control_s60(
            dom, adapter, goals[dom], act_stats[dom]['mean'], act_stats[dom]['std'],
            eval_blocks=10, horizon=5, num_samples=300, num_elites=30, num_iters=None,
            diff_steps=0, batch_envs=batch_envs, device=dev,
        )
        res_d['wall_sec'] = float(time.monotonic() - t0)
        per_dom[dom] = res_d
        print(
            f'  [TRACK-A-S62 {manifest:10s} {model_kind:20s}] {dom:15s}: '
            f'early={res_d["subgoal_early_stop_success_rate"]*100:5.1f}% fin={res_d["final_success_rate"]*100:5.1f}% '
            f'blk={res_d["block_any_success_rate"]*100:5.1f}% red={res_d["mean_dist_reduction_pct"]:+5.1f}% '
            f'({res_d["plan_ms_per_block"]:5.1f} ms/blk)',
            flush=True,
        )

    summary = dict(
        model=model_kind,
        manifest=manifest,
        history_mode='sliding_window_prev_mem_none_s62_fixed',
        n_domains=len(per_dom),
        mean_subgoal_early_stop_success_rate=float(np.mean([v['subgoal_early_stop_success_rate'] for v in per_dom.values()])),
        mean_final_success_rate=float(np.mean([v['final_success_rate'] for v in per_dom.values()])),
        mean_block_any_success_rate=float(np.mean([v['block_any_success_rate'] for v in per_dom.values()])),
        mean_dist_reduction_pct=float(np.mean([v['mean_dist_reduction_pct'] for v in per_dom.values()])),
        mean_best_dist_reduction_pct=float(np.mean([v['mean_best_dist_reduction_pct'] for v in per_dom.values()])),
        mean_plan_ms_per_block=float(np.mean([v['plan_ms_per_block'] for v in per_dom.values()])),
    )
    out = dict(summary=summary, per_domain=per_dom)
    out_p = Path(out_path) if out_path else (RES_S62 / f'track_a_s62_{manifest}_{model_kind}.json')
    dump_strict_json(out_p, out)
    print(
        f'[TRACK-A-S62 DONE] {manifest} {model_kind}: early={summary["mean_subgoal_early_stop_success_rate"]*100:.2f}% '
        f'fin={summary["mean_final_success_rate"]*100:.2f}% blk={summary["mean_block_any_success_rate"]*100:.2f}% '
        f'red={summary["mean_dist_reduction_pct"]:+.1f}%',
        flush=True,
    )
    return out


def run_track_b_s62(arm_name='whatif_v86_full', domains=None, online_episodes=128, offline_steps=600, n_eval=32, device='cuda', out_path=None):
    RES_S62.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    dom_list = list(OFFICIAL_DOMAINS_S54) if not domains else list(domains)
    if arm_name == 'sac_her':
        m, ro = None, None
    else:
        need_ro = arm_name in ('fork_jepa_s59', 'fork_jepa_s59_forks_only', 'lewm_s59', 'cf_jepa_s59')
        m, ro, _ = load_model_s62(arm_name, dev, load_readout=need_ro)

    per_dom = {}
    for dom in dom_list:
        per_dom[dom] = run_track_b_domain_s62(
            dom, arm_name, wm_model=m, wm_readout=ro,
            online_episodes=online_episodes, offline_steps=offline_steps, n_eval=n_eval, device=device,
        )
    summary = dict(
        arm=arm_name,
        protocol='Stage62_Causal_TDMPC_All5BugsFixed_TruePro_ExactOfflineHER_ExactCWdt_TermMask_Strat75_25',
        n_domains=len(per_dom),
        online_episodes=int(online_episodes),
        offline_steps=int(offline_steps),
        mean_official_final_success_rate=float(np.mean([v['official_final_success_rate'] for v in per_dom.values()])),
        mean_official_block_any_success_rate=float(np.mean([v['official_block_any_success_rate'] for v in per_dom.values()])),
        mean_official_substep_any_success_rate=float(np.mean([v['official_substep_any_success_rate'] for v in per_dom.values()])),
        mean_plan_ms_per_block=float(np.mean([v['plan_ms_per_block'] for v in per_dom.values()])),
    )
    out = dict(summary=summary, per_domain=per_dom)
    out_p = Path(out_path) if out_path else (RES_S62 / f'track_b_s62_{arm_name}.json')
    dump_strict_json(out_p, out)
    print(
        f'[TRACK-B-S62 DONE] {arm_name}: SubAny={summary["mean_official_substep_any_success_rate"]*100:.2f}% '
        f'Fin={summary["mean_official_final_success_rate"]*100:.2f}% ({summary["mean_plan_ms_per_block"]:.1f} ms/blk)',
        flush=True,
    )
    return out


def merge_track_b_s62(arm_name, shard_paths):
    per_domain = {}
    online_eps, offline_steps = 128, 600
    for sp in shard_paths:
        d = json.loads(Path(sp).read_text())
        online_eps = d['summary'].get('online_episodes', online_eps)
        offline_steps = d['summary'].get('offline_steps', offline_steps)
        per_domain.update(d['per_domain'])
    assert set(per_domain.keys()) == set(OFFICIAL_DOMAINS_S54)
    ordered = {dom: per_domain[dom] for dom in OFFICIAL_DOMAINS_S54}
    summary = dict(
        arm=arm_name,
        protocol='Stage62_Causal_TDMPC_All5BugsFixed_TruePro_ExactOfflineHER_ExactCWdt_TermMask_Strat75_25',
        n_domains=8,
        online_episodes=int(online_eps),
        offline_steps=int(offline_steps),
        mean_official_final_success_rate=float(np.mean([ordered[d]['official_final_success_rate'] for d in OFFICIAL_DOMAINS_S54])),
        mean_official_block_any_success_rate=float(np.mean([ordered[d]['official_block_any_success_rate'] for d in OFFICIAL_DOMAINS_S54])),
        mean_official_substep_any_success_rate=float(np.mean([ordered[d]['official_substep_any_success_rate'] for d in OFFICIAL_DOMAINS_S54])),
        mean_plan_ms_per_block=float(np.mean([ordered[d]['plan_ms_per_block'] for d in OFFICIAL_DOMAINS_S54])),
    )
    out = dict(summary=summary, per_domain=ordered)
    out_p = RES_S62 / f'track_b_s62_{arm_name}.json'
    dump_strict_json(out_p, out)
    for sp in shard_paths:
        Path(sp).unlink(missing_ok=True)
    print(
        f'[MERGED-S62] {out_p} | offSubAny={summary["mean_official_substep_any_success_rate"]*100:.2f}% '
        f'offFin={summary["mean_official_final_success_rate"]*100:.2f}%',
        flush=True,
    )
    return out


def bench_latency_bs1_same_gpu_s62(device='cuda', out_path=None):
    """Single-GPU idle `bs=1` end-to-end `Colored-MPPI` latency (`P=300, H=5, I=10`) on `ogbench_single`."""
    dev = torch.device(device)
    goals = torch.load(DATA_S59 / 'eval_goals_s59.pt', map_location='cpu', weights_only=False)
    act_stats = torch.load(DATA_S59 / 'act_norm_stats_s59.pt', map_location='cpu', weights_only=False)
    dom = 'ogbench_single'
    env = OfficialEnvS62(dom, frameskip=BLOCK_STEPS_S59)
    ep0 = goals[dom][0]
    obs0 = env.reset(seed=int(ep0['seed']))
    for wb in ep0.get('warmup_actions', []):
        obs0, _, _, _, _ = env.step(wb)
    env.close()

    specs = [
        ('whatif_v86_full_dense_orig', 'whatif_v86_full', False, False),
        ('whatif_v86_full_fast_compile', 'whatif_v86_full', True, True),
        ('whatif_v86_no_exo_fast_compile', 'whatif_v86_no_exo', True, True),
        ('whatif_v86_no_graph_fast_compile', 'whatif_v86_no_graph', True, True),
        ('whatif_v85_full_fast_compile', 'whatif_v85_full', True, True),
        ('lewm_s59', 'lewm_s59', False, False),
        ('fork_jepa_s59', 'fork_jepa_s59', False, False),
        ('cf_jepa_s59', 'cf_jepa_s59', False, False),
    ]
    results = {}
    for label, mk, use_fs, use_comp in specs:
        try:
            m, _, ck = load_model_s62(mk, dev, load_readout=False)
        except FileNotFoundError:
            continue
        ad = Stage62TrajectoryAdapter(
            mk, m, device=dev, cf_jepa_prosp=(mk == 'cf_jepa_s59'),
            use_fast_sparse=use_fs, use_compile=use_comp,
        )
        pl = CausalMPPIDiffPlannerS60(
            dom, act_stats[dom]['mean'], act_stats[dom]['std'],
            horizon=5, num_samples=300, num_elites=30, num_iters=10,
            diff_steps=0, device=dev,
        )
        for _ in range(3):
            pl.reset(); ad.reset_memory(); ad.prepare_goals_batch(dom, [obs0], [ep0['o_goal']], [int(ep0['seed'])])
            pl.plan_batch(ad, [obs0], [int(ep0['seed'])], rng_seed=0)
        torch.cuda.synchronize(dev)
        ts = []
        for rep in range(5):
            pl.reset(); ad.reset_memory(); ad.prepare_goals_batch(dom, [obs0], [ep0['o_goal']], [int(ep0['seed'])])
            torch.cuda.synchronize(dev)
            t0 = time.monotonic()
            pl.plan_batch(ad, [obs0], [int(ep0['seed'])], rng_seed=rep + 1)
            torch.cuda.synchronize(dev)
            ts.append((time.monotonic() - t0) * 1000.0)
        results[label] = dict(
            model=mk,
            n_params=int(ck['n_params']) if isinstance(ck, dict) and 'n_params' in ck else int(sum(p.numel() for p in m.parameters())),
            ms_mean=float(np.mean(ts)),
            ms_std=float(np.std(ts)),
        )
        print(f'  [LAT-S62 bs=1] {label:34s}: {np.mean(ts):7.1f} +- {np.std(ts):4.1f} ms', flush=True)
        del ad, pl, m
        torch.cuda.empty_cache()

    out = dict(
        domain=dom,
        gpu_name=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu',
        budget='P=300,H=5,I=10,bs=1,Colored-MPPI',
        models=results,
    )
    out_p = Path(out_path) if out_path else (RES_S62 / 'latency_bs1_same_gpu_s62.json')
    dump_strict_json(out_p, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['track_a', 'track_b', 'merge_track_b', 'latency'])
    ap.add_argument('--model', default='whatif_v86_full')
    ap.add_argument('--manifest', default='expert_s60')
    ap.add_argument('--domains', nargs='*', default=None)
    ap.add_argument('--online-episodes', type=int, default=128)
    ap.add_argument('--offline-steps', type=int, default=600)
    ap.add_argument('--n-eval', type=int, default=32)
    ap.add_argument('--batch-envs', type=int, default=8)
    ap.add_argument('--shards', nargs='+', default=None)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    if args.cmd == 'track_a':
        run_track_a_s62(args.model, manifest=args.manifest, domains=args.domains, out_path=args.out, batch_envs=args.batch_envs, device=args.device)
    elif args.cmd == 'track_b':
        run_track_b_s62(args.model, domains=args.domains, online_episodes=args.online_episodes, offline_steps=args.offline_steps, n_eval=args.n_eval, device=args.device, out_path=args.out)
    elif args.cmd == 'merge_track_b':
        merge_track_b_s62(args.model, args.shards)
    elif args.cmd == 'latency':
        bench_latency_bs1_same_gpu_s62(device=args.device, out_path=args.out)


if __name__ == '__main__':
    main()
