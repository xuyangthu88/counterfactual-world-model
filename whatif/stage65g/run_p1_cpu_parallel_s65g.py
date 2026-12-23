"""Stage 65g Part 1: Domain-Parallel CPU Runner (`CUDA_VISIBLE_DEVICES=""`) for Zero-GPU-Contention Execution.

Runs all 8 domains for a given `(model, score_mode)` pair in parallel on CPU (fixed `OMP_NUM_THREADS` per
worker so wall-clock / ms-per-block comparisons across paired arms are strictly apples-to-apples!), and
merges the 8 verified per-domain JSONs cleanly into the canonical 8-domain `p1_s65g_{model}_{score_mode}_paired_ep{N}_s{seed}.json`.

Never runs unless `results/stage65g/claude_part1_gate.json` has `passed == True` and `smoke_verified == True`!
"""
import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage62.official_rewards_s62 import dump_strict_json

RES_S65G = ROOT / 'results/stage65g'
PYTHON_BIN = '/tmp/whatif-s65-venv/bin/python'
PY310_BIN = '/tmp/whatif-py310-venv/bin/python'


def _run_one_domain_cpu(args):
    model, score_mode, dom, seed, n_episodes, tag, threads = args
    shard_dir = RES_S65G / 'p1_shards'
    shard_dir.mkdir(parents=True, exist_ok=True)
    log_dir = RES_S65G / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)

    # Expected per-domain filename emitted by `latent_subgoal_s65g.py`
    dom_file = RES_S65G / f'p1_s65g_{model}_{score_mode}_{tag}__doms_{dom}_ep{int(n_episodes)}_s{int(seed)}.json'
    if dom_file.exists():
        return dom, str(dom_file), 0.0

    t0 = time.monotonic()
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = ''
    env['WHATIF_PY310_PYTHON'] = PY310_BIN
    env['PYTHONPATH'] = f'/tmp/whatif-s65d-sim-overlay:{ROOT}'
    env['OMP_NUM_THREADS'] = str(int(threads))
    env['MKL_NUM_THREADS'] = str(int(threads))
    env['OPENBLAS_NUM_THREADS'] = str(int(threads))

    cmd = [
        'nice', '-n', '10', PYTHON_BIN, '-u', '-m', 'whatif.stage65g.latent_subgoal_s65g', 'eval_p1',
        '--model', model, '--score-mode', score_mode, '--seed', str(seed),
        '--n-episodes', str(n_episodes), '--domains', dom, '--device', 'cpu', '--tag', tag,
    ]
    log_p = log_dir / f'p1_cpu_{model}_{score_mode}_{dom}_ep{int(n_episodes)}_s{int(seed)}.log'
    with log_p.open('wb') as lfp:
        r = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=lfp, stderr=lfp)
    if r.returncode != 0:
        raise RuntimeError(f'Domain {dom} failed for {model}/{score_mode} (rc={r.returncode}); see {log_p}')
    assert dom_file.exists(), f'Expected output missing: {dom_file}'
    return dom, str(dom_file), float(time.monotonic() - t0)


def run_arm_cpu_parallel(
    model: str,
    score_mode: str,
    seed: int = 6501,
    n_episodes: int = 50,
    tag: str = 'paired',
    max_workers: int = 8,
    threads_per_worker: int = 8,
):
    gate_p = RES_S65G / 'claude_part1_gate.json'
    assert gate_p.exists(), 'Claude Part 1 gate file missing!'
    gate = json.loads(gate_p.read_text(encoding='utf-8'))
    assert gate.get('passed') and gate.get('smoke_verified'), f'Part 1 gate not fully cleared: {gate}'

    merged_p = RES_S65G / f'p1_s65g_{model}_{score_mode}_{tag}_ep{int(n_episodes)}_s{int(seed)}.json'
    if merged_p.exists():
        print(f'[SKIP-MERGED] {merged_p}', flush=True)
        return merged_p

    t0 = time.monotonic()
    tasks = [
        (model, score_mode, dom, seed, n_episodes, tag, threads_per_worker)
        for dom in OFFICIAL_DOMAINS_S54
    ]
    dom_paths = {}
    with ProcessPoolExecutor(max_workers=min(int(max_workers), 8)) as ex:
        futs = [ex.submit(_run_one_domain_cpu, t) for t in tasks]
        for fut in as_completed(futs):
            dom, dp, dt = fut.result()
            dom_paths[dom] = dp
            print(f'[P1-CPU-DONE {model}/{score_mode}] {dom:15s} ({dt:.1f}s)', flush=True)

    # Merge strictly in canonical 8-domain order
    first = json.loads(Path(dom_paths[OFFICIAL_DOMAINS_S54[0]]).read_text(encoding='utf-8'))
    per_dom = {}
    val_cal = {} if first.get('val_calibration') is not None else None
    enc_params_tot = 0
    enc_fit_tot = 0.0

    for dom in OFFICIAL_DOMAINS_S54:
        d = json.loads(Path(dom_paths[dom]).read_text(encoding='utf-8'))
        per_dom[dom] = d['per_domain'][dom]
        if val_cal is not None and d.get('val_calibration'):
            val_cal[dom] = d['val_calibration'][dom]
        enc_params_tot += int(d['summary'].get('encoder_params_eval_domains', 0))
        enc_fit_tot += float(d['summary'].get('encoder_fit_sec_eval_domains', 0.0))

    summary = {
        k: float(np.mean([per_dom[d][k] for d in OFFICIAL_DOMAINS_S54]))
        for k in (
            'early_stop_subgoal_success', 'strict_final_subgoal_success',
            'best_dist_reduction_pct', 'final_dist_reduction_pct',
            'official_final_success_p1_window', 'official_primary_score_p1_window',
            'subgoal_native_final_score', 'anchor_exec_rate', 'plan_ms_per_block_incl_goal_enc',
        )
    }
    excl0 = [per_dom[d]['plan_ms_per_block_excl_ep0'] for d in OFFICIAL_DOMAINS_S54 if per_dom[d].get('plan_ms_per_block_excl_ep0') is not None]
    summary['plan_ms_per_block_excl_ep0'] = float(np.mean(excl0)) if excl0 else None
    summary['total_wall_sec_sum_domains'] = float(sum(per_dom[d]['wall_sec'] for d in OFFICIAL_DOMAINS_S54))
    summary['parallel_wall_sec'] = float(time.monotonic() - t0)
    summary['encoder_params_eval_domains'] = int(enc_params_tot)
    summary['encoder_fit_sec_eval_domains'] = float(enc_fit_tot)

    proto = dict(first['protocol'])
    proto['domains'] = list(OFFICIAL_DOMAINS_S54)
    proto['effective_tag'] = str(tag)
    proto['execution_hardware'] = f'cpu_8dom_parallel_{threads_per_worker}t_per_dom'

    merged = dict(
        protocol=proto,
        val_calibration=val_cal,
        summary=summary,
        per_domain=per_dom,
    )
    dump_strict_json(merged_p, merged)
    print(
        f'[MERGED-P1-S65G] {merged_p} -> Early={summary["early_stop_subgoal_success"]*100:.2f}% '
        f'Strict={summary["strict_final_subgoal_success"]*100:.2f}% '
        f'OffPrim={summary["official_primary_score_p1_window"]:.4f} '
        f'PlanExcl0={summary["plan_ms_per_block_excl_ep0"]:.1f}ms/blk ({summary["parallel_wall_sec"]:.1f}s wall)',
        flush=True,
    )
    return merged_p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', required=True, help='List of model:score_mode pairs')
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--n-episodes', type=int, default=50)
    ap.add_argument('--tag', default='paired')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()
    for item in args.arms:
        model, smode = item.split(':', 1)
        run_arm_cpu_parallel(
            model, smode, seed=args.seed, n_episodes=args.n_episodes, tag=args.tag,
            max_workers=args.workers, threads_per_worker=args.threads,
        )


if __name__ == '__main__':
    main()
