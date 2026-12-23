"""Stage 65g Part 1: Domain-Parallel CPU Runner (`CUDA_VISIBLE_DEVICES=""`) for Zero-GPU-Contention Execution.

Runs all 8 domains for a given `(model, score_mode)` pair in parallel on CPU (fixed `OMP_NUM_THREADS` per
worker so wall-clock / ms-per-block comparisons across paired arms are strictly apples-to-apples!), and
merges the 8 verified per-domain JSONs cleanly into the canonical 8-domain `p1_s65g_{model}_{score_mode}_paired_ep{N}_s{seed}.json`.

Never runs unless Stage 65g Part 1 functional verification (`results/stage65g/part1_latent_verify_s65g.json`
invariants + verified empirical smoke artifacts / `results/stage65g/part1_functional_gate.json`) passes!
Does NOT depend on future Claude calls (completed historical Claude Pass 2 audit `claude_part1_gate.json` is
preserved read-only as an archival record only).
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


def _verify_part1_functional_gate_local() -> dict:
    """Lightweight pure-Python Part 1 functional & smoke gate (NO torch import, NO future Claude dependency)."""
    vp = RES_S65G / 'part1_latent_verify_s65g.json'
    assert vp.exists(), f'Part 1 functional verification artifact missing: {vp}'
    rep = json.loads(vp.read_text(encoding='utf-8'))
    assert rep.get('physical_tol_identical') is True, 'physical_tol_identical check failed!'
    ha = rep.get('horizon_sampler_audit', {})
    assert all(float(ha.get(f'dt{h}', 0.0)) > 0.17 for h in range(1, 6)), f'Horizon sampler audit failed: {ha}'
    for d in OFFICIAL_DOMAINS_S54:
        iz = rep.get('identity_zero_err', {}).get(d, {})
        assert float(iz.get('self_raw', 1.0)) == 0.0 and float(iz.get('self_valw', 1.0)) == 0.0 and float(iz.get('diff_mean', 0.0)) > 0.0, f'identity_zero_err failed: {d}'
        vs = rep.get('val_episode_split_audit', {}).get(d, {})
        assert int(vs.get('ep_overlap', -1)) == 0 and int(vs.get('n_fit_roots', 0)) > 0 and int(vs.get('n_eval_roots', 0)) > 0, f'val_episode_split_audit failed: {d}'
    b1p = rep.get('b1_obj_xy_blindness_proof', {})
    assert float(b1p.get('obj_xy_shift_con_enc_diff', 1.0)) == 0.0 and float(b1p.get('ee_xy_shift_con_enc_diff', 0.0)) > 1e-3, 'b1_obj_xy_blindness_proof failed!'
    for jm in ('fork_jepa_canon', 'lewm_canon'):
        for d in OFFICIAL_DOMAINS_S54:
            jb = rep.get('jepa_noncircular_bypass_all8', {}).get(jm, {}).get(d, {})
            assert float(jb.get('full_111', 1.0)) == 0.0 and float(jb.get('part_011', 1.0)) == 0.0, f'jepa_noncircular_bypass failed: {jm}/{d}'
            jc = rep.get('jepa_val_local_calibration_all8', {}).get(jm, {}).get(d, {})
            assert float(jc.get('kl_parity_scale', 0.0)) > 0.0, f'jepa_val_local_calibration failed: {jm}/{d}'

    smoke_candidates = []
    fgp = RES_S65G / 'part1_functional_gate.json'
    if fgp.exists():
        fg = json.loads(fgp.read_text(encoding='utf-8'))
        assert fg.get('functional_verified') is True and fg.get('smoke_verified') is True, f'Functional gate not verified: {fg}'
        for sp in fg.get('smoke_artifacts', []):
            smoke_candidates.append(Path(sp) if Path(sp).is_absolute() else (ROOT / sp))
    if not smoke_candidates:
        smoke_candidates = sorted(RES_S65G.glob('p1_s65g_*smoke*.json'))
    valid_smoke = 0
    for sp in smoke_candidates:
        if sp.exists():
            sd = json.loads(sp.read_text(encoding='utf-8'))
            if isinstance(sd.get('summary'), dict) and isinstance(sd.get('per_domain'), dict) and len(sd['per_domain']) >= 2:
                valid_smoke += 1
    assert valid_smoke >= 1, 'No valid Part 1 multi-domain smoke artifact found!'
    return dict(functional_verified=True, valid_smoke_count=valid_smoke, no_claude_dependency=True)


def run_arm_cpu_parallel(
    model: str,
    score_mode: str,
    seed: int = 6501,
    n_episodes: int = 50,
    tag: str = 'paired',
    max_workers: int = 8,
    threads_per_worker: int = 8,
):
    _verify_part1_functional_gate_local()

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
