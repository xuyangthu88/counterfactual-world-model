"""Stage 65m Persistent Detached Multi-GPU Dependency DAG Orchestrator (`pipeline_queue_s65m.py`).

Executes ALL 7 authorized Stage 65m tasks end-to-end across all healthy available GPUs without depending
on SSH or the main assistant session remaining connected:
  - Enforces strict Codex PASS gates (`R_A`: Tasks 1&2, `R_B`: Tasks 3/4/5/7, `R_C`: Task 6) BEFORE launching formal runs.
  - Enforces 2026-12-26 GPU & ECC policy: GPU 8 STRICTLY FORBIDDEN; active ECC-fault GPUs (e.g. GPU 2) strictly skipped;
    never kills other users' jobs; dynamically checks live free VRAM & ECC every tick (`15s`).
  - Atomically updates `/home/kailais/whatif_review_20261124/agy_seven_exp_20261229_launch_manifest.json`
    and `/home/kailais/whatif_review_20261124/agy_seven_exp_20261229_progress.md` (in Chinese!) on every transition.
  - Single-instance lock (`fcntl.flock`) + checkpoint/resume recovery on any job interruption.
"""
import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import math
from whatif.stage65l_abduct_ctrl.gpu_health_s65l import query_all_gpus_s65l
from whatif.stage65m_seven import (
    CKPT_DIR_S65M,
    DATA_S65M,
    LOG_DIR_S65M,
    MANIFEST_PATH_S65M,
    PROGRESS_MD_PATH_S65M,
    RES_S65M,
    ROOT,
    SINGLE_DOMAINS_4_S65M,
)


def sanitize_strict_json(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_strict_json(v) for v in obj]
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    return obj


def ckpt_path_s65m(arm_name: str, seed: int = 6501) -> Path:
    return CKPT_DIR_S65M / f'wm_s65m_{arm_name}_s{int(seed)}.pt'


EXPECTED_TRAIN_STEPS_S65M = {
    't3_base_combo_wide5x_20k': 20000,
    't3_actor_substep_abd_20k': 20000,
    't4_hist6_actor_abd_20k': 20000,
    't7_pwsb_dp8_abd_20k': 20000,
    't5_single_cw_pushing_20k': 20000,
    't5_single_cw_picking_20k': 20000,
    't5_single_cw_stacking2_20k': 20000,
    't5_single_fetch_slide_20k': 20000,
}

ADDENDUM_GMM6_20261229_SPEC = {
    'source_file': '/home/kailais/whatif_review_20261124/agy_seven_exp_20261229_addendum6.txt',
    'user_directive_doc': '/NFS/T5/kailais/others/WM/whatif-pushing/USER_ADDENDUM_GMM6_20261229.md',
    'enforced': True,
    'scope': [
        'exp6_anchor_unified_penalty',
        'exp6_online_data_ratio_and_prefill_dilution',
        'exp6_L0_tail_ablation',
        'exp6_cw_pushing_online_policy_plus_wm',
    ],
    'required_solver_module': 'whatif.stage65l_abduct_ctrl.clean_ac_mpc_v2_s65l',
    'required_solver_fn': 'solve_clean_ac_mpc_v2',
    'required_sampler_mode': 'gmm_cem',
    'required_gmm_components': 3,
    'required_invariants': {
        'warm_start_primary_component': True,
        'sampling_center_mode': 'warm',
        'weak_prior_candidates_only': True,
        'decoupled_sampling_and_reg_centers': True,
        'symmetric_candidate_and_anchor_scoring': True,
        'max_rollout_blocks_cap': 5,
    },
    'forbidden_legacy_entrypoints': [
        'whatif.stage65f.ac_mpc_core_s65f.solve_ac_mpc_s65f',
        'whatif.stage65i_audit_ctrl.clean_ac_mpc.solve_clean_ac_mpc',
    ],
    'codex_entrypoint_audit_required': True,
    'invalid_arm_policy': 'mark_disqualified_no_mixing_stop_only_erroneous_arm_and_rerun_with_fixed_gmm_cem',
}

DISQUALIFIED_LEGACY_T6_RUNS = [
    {
        'legacy_job_id': 'T6_cwp_frozen_wm_online_pol',
        'pid': 2233268,
        'gpu_index': 5,
        'status': 'DISQUALIFIED',
        'reason': 'Launched prior to absorbing USER_ADDENDUM_GMM6_20261229.md; called legacy clean_ac_mpc.py::solve_clean_ac_mpc instead of clean_ac_mpc_v2_s65l.py::solve_clean_ac_mpc_v2. Stopped cleanly without disturbing other tasks; strictly excluded from all tables/plots.',
        'stopped_at': '2026-12-29 01:16 +08',
    },
    {
        'legacy_job_id': 'T6_cwp_online_wm_plus_pol',
        'pid': 2233282,
        'gpu_index': 5,
        'status': 'DISQUALIFIED',
        'reason': 'Launched prior to absorbing USER_ADDENDUM_GMM6_20261229.md; called legacy clean_ac_mpc.py::solve_clean_ac_mpc instead of clean_ac_mpc_v2_s65l.py::solve_clean_ac_mpc_v2. Stopped cleanly without disturbing other tasks; strictly excluded from all tables/plots.',
        'stopped_at': '2026-12-29 01:16 +08',
    },
    {
        'legacy_job_id': 'T6_p3_all8_any_L0',
        'pid': 2233284,
        'gpu_index': 3,
        'status': 'DISQUALIFIED',
        'reason': 'Launched prior to absorbing USER_ADDENDUM_GMM6_20261229.md; called legacy clean_ac_mpc.py::solve_clean_ac_mpc instead of clean_ac_mpc_v2_s65l.py::solve_clean_ac_mpc_v2. Stopped cleanly without disturbing other tasks; strictly excluded from all tables/plots.',
        'stopped_at': '2026-12-29 01:16 +08',
    },
    {
        'legacy_job_id': 'T6_p3_all8_any_Ldef',
        'pid': 2233290,
        'gpu_index': 9,
        'status': 'DISQUALIFIED',
        'reason': 'Launched prior to absorbing USER_ADDENDUM_GMM6_20261229.md; called legacy clean_ac_mpc.py::solve_clean_ac_mpc instead of clean_ac_mpc_v2_s65l.py::solve_clean_ac_mpc_v2. Stopped cleanly without disturbing other tasks; strictly excluded from all tables/plots.',
        'stopped_at': '2026-12-29 01:16 +08',
    },
]

LEGACY_T6_IDS = {r['legacy_job_id'] for r in DISQUALIFIED_LEGACY_T6_RUNS}


CANONICAL_ALL8_DOMAINS_S65M = [
    'fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double',
    'pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2',
]

ALLOWED_T6_VALUE_FLAGS = {
    '--model', '--ckpt-override', '--tag', '--domains', '--online-native-steps', '--n-eval',
    '--num-samples', '--num-elites', '--n-iters', '--beta', '--sampler-mode', '--gmm-components',
    '--sampling-center-mode', '--reg-center-mode', '--reg-lambda', '--n-prior-rollouts',
    '--online-ratio', '--offline-prefill-roots', '--wm-lr', '--wm-updates-per-ep',
    '--seed', '--device', '--gpu-uuid',
}
ALLOWED_T6_BOOL_FLAGS = {'--use-hold-tail', '--no-any-bellman', '--diluted-legacy-single-buf', '--online-wm-update'}


def _preflight_assert_t6_gmmv2_cmd(cmd: list, job: Optional[dict] = None):
    """Exact whitelist parsed-token Queue Preflight Gate enforcing USER_ADDENDUM_GMM6_20261229.md."""
    toks = [str(x) for x in cmd]
    assert 'whatif.stage65m_seven.ctrl_p3_online_s65m' in toks and 'run_p3' in toks, f'Invalid Task 6 module/cmd: {toks}'
    assert not any('solve_ac_mpc_s65f' in t or 'clean_ac_mpc.py' in t for t in toks), f'Forbidden legacy entrypoint: {toks}'
    assert isinstance(job, dict) and isinstance(job.get('expected_t6_contract'), dict) and len(job['expected_t6_contract']) > 0, (
        'Task 6 preflight requires a non-empty per-arm expected_t6_contract!'
    )
    ct = job['expected_t6_contract']

    parsed = {}
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.startswith('-'):
            if t in ('-u', '-m'):
                i += 2 if t == '-m' else 1
                continue
            assert t in ALLOWED_T6_VALUE_FLAGS or t in ALLOWED_T6_BOOL_FLAGS, (
                f'Unknown or abbreviated CLI flag {t!r} rejected by strict whitelist preflight: {toks}'
            )
            assert t not in parsed, f'Duplicate CLI flag {t!r} rejected by preflight: {toks}'
            if t in ALLOWED_T6_BOOL_FLAGS:
                parsed[t] = True
                i += 1
            elif t == '--domains':
                vals = []
                i += 1
                while i < len(toks) and not toks[i].startswith('-'):
                    vals.append(toks[i])
                    i += 1
                assert len(vals) >= 1, f'Empty --domains value: {toks}'
                parsed[t] = vals
            else:
                assert i + 1 < len(toks) and not toks[i + 1].startswith('-'), f'Missing value for {t!r}: {toks}'
                parsed[t] = toks[i + 1]
                i += 2
        else:
            i += 1

    exact_req = {
        '--model': 'b1_canon',
        '--sampler-mode': 'gmm_cem',
        '--gmm-components': '3',
        '--sampling-center-mode': 'warm',
        '--reg-center-mode': 'brake',
        '--n-prior-rollouts': '16',
        '--num-samples': '128',
        '--num-elites': '16',
        '--n-iters': '4',
        '--beta': '2.0',
        '--online-native-steps': '20000',
        '--n-eval': '32',
        '--seed': '6501',
        '--device': 'cuda:0',
    }
    for fk, fv in exact_req.items():
        assert parsed.get(fk) == fv, f'Task 6 exact preflight failed: {fk}={parsed.get(fk)!r} != {fv!r}'
    assert '--ckpt-override' not in parsed, f'Task 6 must not override b1_canon checkpoint: {parsed}'
    assert not parsed.get('--no-any-bellman', False), 'Task 6 must not pass --no-any-bellman!'
    assert isinstance(parsed.get('--gpu-uuid'), str) and len(parsed['--gpu-uuid']) > 0, 'Missing physical --gpu-uuid!'

    # Lock exact domain list against per-arm contract (default when omitted is canonical all-8 domains)
    cmd_doms = parsed.get('--domains', list(CANONICAL_ALL8_DOMAINS_S65M))
    assert list(cmd_doms) == list(ct['domains']), f'Domain list mismatch: {cmd_doms} != {ct["domains"]}'

    # Lock positive unified regularization lambda against contract (default 0.02 in ctrl_p3_online_s65m.py)
    cmd_reg = float(parsed.get('--reg-lambda', '0.02'))
    assert cmd_reg > 0.0 and abs(cmd_reg - float(ct['reg_lambda'])) < 1e-9, (
        f'reg_lambda mismatch or zero: {cmd_reg} != {ct["reg_lambda"]}'
    )

    # Lock per-arm contract flags and WM learning-rate / update-count parity
    assert parsed.get('--tag') == ct['tag'], f'Tag mismatch: {parsed.get("--tag")} != {ct["tag"]}'
    assert bool(parsed.get('--use-hold-tail', False)) == bool(ct['use_hold_tail'])
    assert bool(parsed.get('--diluted-legacy-single-buf', False)) == bool(ct['diluted_legacy_single_buf'])
    assert bool(parsed.get('--online-wm-update', False)) == bool(ct['online_wm_update'])
    assert int(parsed.get('--offline-prefill-roots', '-1')) == int(ct['offline_prefill_roots'])
    if ct['diluted_legacy_single_buf']:
        if '--online-ratio' in parsed:
            assert abs(float(parsed['--online-ratio']) - float(ct['online_ratio'])) < 1e-6
    else:
        assert abs(float(parsed.get('--online-ratio', '-1')) - float(ct['online_ratio'])) < 1e-6

    if ct['online_wm_update']:
        assert parsed.get('--online-ratio') == '1.0' and parsed.get('--offline-prefill-roots') == '0', (
            f'6D online_wm_update requires 100% pure-online (--online-ratio 1.0 --offline-prefill-roots 0), got {parsed}'
        )
        assert '--wm-lr' in parsed, '6D online_wm_update requires explicit --wm-lr!'
        wm_lr_v = float(parsed['--wm-lr'])
        assert wm_lr_v > 0.0 and abs(wm_lr_v - float(ct['wm_lr'])) < 1e-9, (
            f'6D online_wm_update requires positive matching --wm-lr={ct["wm_lr"]}, got {wm_lr_v}'
        )
        wm_upd_v = int(parsed.get('--wm-updates-per-ep', '0'))
        assert wm_upd_v > 0 and wm_upd_v == int(ct['wm_updates_per_ep']), (
            f'6D online_wm_update requires --wm-updates-per-ep={ct["wm_updates_per_ep"]}, got {wm_upd_v}'
        )
    else:
        assert '--wm-lr' not in parsed and '--wm-updates-per-ep' not in parsed, (
            f'Frozen-WM arm must not specify --wm-lr or --wm-updates-per-ep: {parsed}'
        )


PYTHON_BIN = '/tmp/whatif-s65-venv/bin/python'
PY310_BIN = '/tmp/whatif-py310-venv/bin/python'
QUEUE_LOCK_PATH_S65M = RES_S65M / 'pipeline_queue_s65m.lock'


def _pid_alive(pid: Optional[int]) -> bool:
    if pid is None or int(pid) <= 0:
        return False
    try:
        os.kill(int(pid), 0)
        stat_p = Path(f'/proc/{int(pid)}/stat')
        if stat_p.exists():
            txt = stat_p.read_text(encoding='utf-8', errors='ignore')
            rp = txt.rfind(')')
            if rp != -1 and len(txt) > rp + 2 and txt[rp + 2] == 'Z':
                return False
        return True
    except OSError:
        return False


def _base_env(gpu_uuid: Optional[str], omp_threads: int = 4) -> dict:
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = '' if gpu_uuid is None else str(gpu_uuid)
    env['OMP_NUM_THREADS'] = str(omp_threads)
    env['MKL_NUM_THREADS'] = str(omp_threads)
    env['OPENBLAS_NUM_THREADS'] = str(omp_threads)
    env['MUJOCO_GL'] = 'egl'
    env['WHATIF_PY310_PYTHON'] = PY310_BIN
    env['PYTHONPATH'] = f'/tmp/whatif-s65d-sim-overlay:{ROOT}'
    env['TMPDIR'] = '/tmp'
    mpl_dir = Path('/tmp/mplconfig_kailais')
    mpl_dir.mkdir(parents=True, exist_ok=True)
    env['MPLCONFIGDIR'] = str(mpl_dir)
    return env


def _build_jobs_s65m(seed: int = 6501) -> List[dict]:
    """Complete ordered 7-task DAG (26 modular jobs covering collection, training, eval, control, and reporting)."""
    jobs = [
        # ==================== STAGE A: Independent Tasks 1, 2, 6 (Start Immediately After Codex PASS!) ====================
        # Task 1: Deconfounded Physics-Twin Collection & Eval on Existing Stage 65l Models
        dict(
            id='T1_collect_phys_twins', task='T1', priority=1, kind='cpu_collect',
            needs_gpu=False, min_free_mib=0, depends_on=[], codex_gate='R_A',
            expected_artifact=str(DATA_S65M / 'eval_splits' / 'phys_twin_eval_s65m.pt'),
            log_file=str(LOG_DIR_S65M / 't1_collect_phys_twins.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.eval_abduct_deconfounded_s65m',
                'collect_twins', '--n-per-dom', '128', '--workers', '32',
            ],
        ),
        dict(
            id='T1_eval_existing_models', task='T1', priority=2, kind='eval',
            needs_gpu=True, min_free_mib=3000, depends_on=['T1_collect_phys_twins'], codex_gate='R_A',
            expected_artifact=str(RES_S65M / f'task1_deconfounded_eval_s{seed}.json'),
            log_file=str(LOG_DIR_S65M / 't1_eval_existing_models.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.eval_abduct_deconfounded_s65m',
                'eval', '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),

        # Task 2: Wide-Physics 5x Dataset (327,680 roots) + 6-Step Eval Splits + 4 Single-Domain Ext Shards (65,536/dom)
        dict(
            id='T2_collect_eval_splits', task='T2', priority=1, kind='cpu_collect',
            needs_gpu=False, min_free_mib=0, depends_on=[], codex_gate='R_A',
            expected_artifact=str(DATA_S65M / 'eval_splits' / 'cw_stacking2_test_phys_ood.pt'),
            log_file=str(LOG_DIR_S65M / 't2_collect_eval_splits.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.collect_wide_phys_6hist_s65m',
                'collect_eval', '--workers', '80',
            ],
        ),
        dict(
            id='T2_collect_wide5x_all8', task='T2', priority=2, kind='cpu_collect',
            needs_gpu=False, min_free_mib=0, depends_on=['T2_collect_eval_splits'], codex_gate='R_A',
            expected_artifact=str(DATA_S65M / 'train_wide5x' / 'cw_stacking2_shard4.pt'),
            log_file=str(LOG_DIR_S65M / 't2_collect_wide5x_all8.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.collect_wide_phys_6hist_s65m',
                'collect_wide5x', '--workers', '80',
            ],
        ),
        dict(
            id='T2_collect_single_ext4', task='T2', priority=3, kind='cpu_collect',
            needs_gpu=False, min_free_mib=0, depends_on=[], codex_gate='R_A',
            expected_artifact=str(DATA_S65M / 'train_single_ext' / 'fetch_slide_shard7.pt'),
            log_file=str(LOG_DIR_S65M / 't2_collect_single_ext4.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.collect_wide_phys_6hist_s65m',
                'collect_single_ext', '--workers', '64',
            ],
        ),

        # Task 6: Fixed GMM-CEM v2 (`solve_clean_ac_mpc_v2`, K=3; USER_ADDENDUM_GMM6_20261229.md!)
        # All 6 arms share identical GMM-CEM v2 solver & exact 128/16/4/beta=2.0/16/20k/32/seed=6501 budget!
        # - 6B Anti-Dilution: diluted3072 (1024 roots single-buf) vs frozen_wm_online_pol (1024 roots dual-85%) vs pure_online_off0 (0 roots 100%).
        # - 6D Pure-Online Policy+WM: pure_online_off0 (100% pure online, frozen WM) vs online_wm_plus_pol (100% pure online, policy + WM)!
        # - 6C L=0 Ablation: all8_gmmv2_any_L0 vs all8_gmmv2_any_Ldef (identical dual-85%, 1024 roots).
        dict(
            id='T6_cwp_gmmv2_frozen_wm_online_pol', task='T6', priority=3, kind='ctrl',
            needs_gpu=True, min_free_mib=2500, depends_on=[], codex_gate='R_C',
            expected_tag='t6_cwp_gmmv2_frozen_wm_L0', expected_domains=['cw_pushing'],
            expected_t6_contract=dict(
                tag='t6_cwp_gmmv2_frozen_wm_L0', domains=['cw_pushing'],
                use_hold_tail=False, reg_lambda=0.02, online_ratio=0.85, offline_prefill_roots=1024,
                diluted_legacy_single_buf=False, online_wm_update=False, wm_lr=0.0, wm_updates_per_ep=0,
            ),
            expected_artifact=str(RES_S65M / f'task6_p3_t6_cwp_gmmv2_frozen_wm_L0_b1_canon_n32_d1_s{seed}.json'),
            log_file=str(LOG_DIR_S65M / 't6_cwp_gmmv2_frozen_wm_online_pol.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.ctrl_p3_online_s65m', 'run_p3',
                '--model', 'b1_canon', '--tag', 't6_cwp_gmmv2_frozen_wm_L0', '--domains', 'cw_pushing',
                '--sampler-mode', 'gmm_cem', '--gmm-components', '3',
                '--sampling-center-mode', 'warm', '--reg-center-mode', 'brake', '--n-prior-rollouts', '16',
                '--num-samples', '128', '--num-elites', '16', '--n-iters', '4', '--beta', '2.0',
                '--online-ratio', '0.85', '--offline-prefill-roots', '1024',
                '--online-native-steps', '20000', '--n-eval', '32', '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),
        dict(
            id='T6_cwp_gmmv2_online_wm_plus_pol', task='T6', priority=4, kind='ctrl',
            needs_gpu=True, min_free_mib=3500, depends_on=[], codex_gate='R_C',
            expected_tag='t6_cwp_gmmv2_online_wm_L0', expected_domains=['cw_pushing'],
            expected_t6_contract=dict(
                tag='t6_cwp_gmmv2_online_wm_L0', domains=['cw_pushing'],
                use_hold_tail=False, reg_lambda=0.02, online_ratio=1.0, offline_prefill_roots=0,
                diluted_legacy_single_buf=False, online_wm_update=True, wm_lr=5e-5, wm_updates_per_ep=8,
            ),
            expected_artifact=str(RES_S65M / f'task6_p3_t6_cwp_gmmv2_online_wm_L0_b1_canon_n32_d1_s{seed}.json'),
            log_file=str(LOG_DIR_S65M / 't6_cwp_gmmv2_online_wm_plus_pol.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.ctrl_p3_online_s65m', 'run_p3',
                '--model', 'b1_canon', '--tag', 't6_cwp_gmmv2_online_wm_L0', '--domains', 'cw_pushing',
                '--sampler-mode', 'gmm_cem', '--gmm-components', '3',
                '--sampling-center-mode', 'warm', '--reg-center-mode', 'brake', '--n-prior-rollouts', '16',
                '--num-samples', '128', '--num-elites', '16', '--n-iters', '4', '--beta', '2.0',
                '--online-ratio', '1.0', '--offline-prefill-roots', '0',
                '--online-wm-update', '--wm-lr', '5e-5', '--wm-updates-per-ep', '8',
                '--online-native-steps', '20000', '--n-eval', '32', '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),
        dict(
            id='T6_cwp_gmmv2_diluted3072_ctrl', task='T6', priority=5, kind='ctrl',
            needs_gpu=True, min_free_mib=2500, depends_on=[], codex_gate='R_C',
            expected_tag='t6_cwp_gmmv2_diluted3072_L0', expected_domains=['cw_pushing'],
            expected_t6_contract=dict(
                tag='t6_cwp_gmmv2_diluted3072_L0', domains=['cw_pushing'],
                use_hold_tail=False, reg_lambda=0.02, online_ratio=0.85, offline_prefill_roots=1024,
                diluted_legacy_single_buf=True, online_wm_update=False, wm_lr=0.0, wm_updates_per_ep=0,
            ),
            expected_artifact=str(RES_S65M / f'task6_p3_t6_cwp_gmmv2_diluted3072_L0_b1_canon_n32_d1_s{seed}.json'),
            log_file=str(LOG_DIR_S65M / 't6_cwp_gmmv2_diluted3072_ctrl.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.ctrl_p3_online_s65m', 'run_p3',
                '--model', 'b1_canon', '--tag', 't6_cwp_gmmv2_diluted3072_L0', '--domains', 'cw_pushing',
                '--sampler-mode', 'gmm_cem', '--gmm-components', '3',
                '--sampling-center-mode', 'warm', '--reg-center-mode', 'brake', '--n-prior-rollouts', '16',
                '--num-samples', '128', '--num-elites', '16', '--n-iters', '4', '--beta', '2.0',
                '--diluted-legacy-single-buf', '--offline-prefill-roots', '1024',
                '--online-native-steps', '20000', '--n-eval', '32', '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),
        dict(
            id='T6_cwp_gmmv2_pure_online_off0', task='T6', priority=6, kind='ctrl',
            needs_gpu=True, min_free_mib=2500, depends_on=[], codex_gate='R_C',
            expected_tag='t6_cwp_gmmv2_pure_online_L0', expected_domains=['cw_pushing'],
            expected_t6_contract=dict(
                tag='t6_cwp_gmmv2_pure_online_L0', domains=['cw_pushing'],
                use_hold_tail=False, reg_lambda=0.02, online_ratio=1.0, offline_prefill_roots=0,
                diluted_legacy_single_buf=False, online_wm_update=False, wm_lr=0.0, wm_updates_per_ep=0,
            ),
            expected_artifact=str(RES_S65M / f'task6_p3_t6_cwp_gmmv2_pure_online_L0_b1_canon_n32_d1_s{seed}.json'),
            log_file=str(LOG_DIR_S65M / 't6_cwp_gmmv2_pure_online_off0.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.ctrl_p3_online_s65m', 'run_p3',
                '--model', 'b1_canon', '--tag', 't6_cwp_gmmv2_pure_online_L0', '--domains', 'cw_pushing',
                '--sampler-mode', 'gmm_cem', '--gmm-components', '3',
                '--sampling-center-mode', 'warm', '--reg-center-mode', 'brake', '--n-prior-rollouts', '16',
                '--num-samples', '128', '--num-elites', '16', '--n-iters', '4', '--beta', '2.0',
                '--online-ratio', '1.0', '--offline-prefill-roots', '0',
                '--online-native-steps', '20000', '--n-eval', '32', '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),
        dict(
            id='T6_p3_all8_gmmv2_any_L0', task='T6', priority=7, kind='ctrl',
            needs_gpu=True, min_free_mib=2500, depends_on=[], codex_gate='R_C',
            expected_tag='t6_all8_gmmv2_any_L0', expected_domains=list(CANONICAL_ALL8_DOMAINS_S65M),
            expected_t6_contract=dict(
                tag='t6_all8_gmmv2_any_L0', domains=list(CANONICAL_ALL8_DOMAINS_S65M),
                use_hold_tail=False, reg_lambda=0.02, online_ratio=0.85, offline_prefill_roots=1024,
                diluted_legacy_single_buf=False, online_wm_update=False, wm_lr=0.0, wm_updates_per_ep=0,
            ),
            expected_artifact=str(RES_S65M / f'task6_p3_t6_all8_gmmv2_any_L0_b1_canon_n32_d8_s{seed}.json'),
            log_file=str(LOG_DIR_S65M / 't6_p3_all8_gmmv2_any_L0.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.ctrl_p3_online_s65m', 'run_p3',
                '--model', 'b1_canon', '--tag', 't6_all8_gmmv2_any_L0',
                '--sampler-mode', 'gmm_cem', '--gmm-components', '3',
                '--sampling-center-mode', 'warm', '--reg-center-mode', 'brake', '--n-prior-rollouts', '16',
                '--num-samples', '128', '--num-elites', '16', '--n-iters', '4', '--beta', '2.0',
                '--online-ratio', '0.85', '--offline-prefill-roots', '1024',
                '--online-native-steps', '20000', '--n-eval', '32', '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),
        dict(
            id='T6_p3_all8_gmmv2_any_Ldef', task='T6', priority=8, kind='ctrl',
            needs_gpu=True, min_free_mib=2500, depends_on=[], codex_gate='R_C',
            expected_tag='t6_all8_gmmv2_any_Ldef', expected_domains=list(CANONICAL_ALL8_DOMAINS_S65M),
            expected_t6_contract=dict(
                tag='t6_all8_gmmv2_any_Ldef', domains=list(CANONICAL_ALL8_DOMAINS_S65M),
                use_hold_tail=True, reg_lambda=0.02, online_ratio=0.85, offline_prefill_roots=1024,
                diluted_legacy_single_buf=False, online_wm_update=False, wm_lr=0.0, wm_updates_per_ep=0,
            ),
            expected_artifact=str(RES_S65M / f'task6_p3_t6_all8_gmmv2_any_Ldef_b1_canon_n32_d8_s{seed}.json'),
            log_file=str(LOG_DIR_S65M / 't6_p3_all8_gmmv2_any_Ldef.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.ctrl_p3_online_s65m', 'run_p3',
                '--model', 'b1_canon', '--tag', 't6_all8_gmmv2_any_Ldef', '--use-hold-tail',
                '--sampler-mode', 'gmm_cem', '--gmm-components', '3',
                '--sampling-center-mode', 'warm', '--reg-center-mode', 'brake', '--n-prior-rollouts', '16',
                '--num-samples', '128', '--num-elites', '16', '--n-iters', '4', '--beta', '2.0',
                '--online-ratio', '0.85', '--offline-prefill-roots', '1024',
                '--online-native-steps', '20000', '--n-eval', '32', '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),

        # ==================== STAGE B: Multi-Domain 20k World Models (Tasks 3, 4, 7 — All Parallel!) ====================
        dict(
            id='T3_train_actor_substep_abd_20k', task='T3', priority=10, kind='train',
            arm='t3_actor_substep_abd_20k', needs_gpu=True, min_free_mib=11000, min_free_mib_lo=7200,
            bs_hi=4, ga_hi=4, bs_lo=2, ga_lo=8,
            depends_on=['T2_collect_eval_splits', 'T2_collect_wide5x_all8'], codex_gate='R_B',
            expected_artifact=str(ckpt_path_s65m('t3_actor_substep_abd_20k', seed)),
            log_file=str(LOG_DIR_S65M / 't3_train_actor_substep_abd_20k.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.train_seven_s65m', 'train',
                '--arm', 't3_actor_substep_abd_20k', '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),
        dict(
            id='T7_train_pwsb_dp8_abd_20k', task='T7', priority=11, kind='train',
            arm='t7_pwsb_dp8_abd_20k', needs_gpu=True, min_free_mib=11000, min_free_mib_lo=7200,
            bs_hi=4, ga_hi=4, bs_lo=2, ga_lo=8,
            depends_on=['T2_collect_eval_splits', 'T2_collect_wide5x_all8'], codex_gate='R_B',
            expected_artifact=str(ckpt_path_s65m('t7_pwsb_dp8_abd_20k', seed)),
            log_file=str(LOG_DIR_S65M / 't7_train_pwsb_dp8_abd_20k.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.train_seven_s65m', 'train',
                '--arm', 't7_pwsb_dp8_abd_20k', '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),
        dict(
            id='T4_train_hist6_actor_abd_20k', task='T4', priority=12, kind='train',
            arm='t4_hist6_actor_abd_20k', needs_gpu=True, min_free_mib=12500, min_free_mib_lo=8000,
            bs_hi=4, ga_hi=4, bs_lo=2, ga_lo=8,
            depends_on=['T2_collect_eval_splits', 'T2_collect_wide5x_all8'], codex_gate='R_B',
            expected_artifact=str(ckpt_path_s65m('t4_hist6_actor_abd_20k', seed)),
            log_file=str(LOG_DIR_S65M / 't4_train_hist6_actor_abd_20k.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.train_seven_s65m', 'train',
                '--arm', 't4_hist6_actor_abd_20k', '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),
        dict(
            id='T3_train_base_combo_wide5x_20k', task='T3', priority=13, kind='train',
            arm='t3_base_combo_wide5x_20k', needs_gpu=True, min_free_mib=10500, min_free_mib_lo=7000,
            bs_hi=4, ga_hi=4, bs_lo=2, ga_lo=8,
            depends_on=['T2_collect_eval_splits', 'T2_collect_wide5x_all8'], codex_gate='R_B',
            expected_artifact=str(ckpt_path_s65m('t3_base_combo_wide5x_20k', seed)),
            log_file=str(LOG_DIR_S65M / 't3_train_base_combo_wide5x_20k.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.train_seven_s65m', 'train',
                '--arm', 't3_base_combo_wide5x_20k', '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),
    ]

    # ==================== STAGE C: Task 5 Four Single-Domain 20k Models (65,536 roots each!) ====================
    for idx_d, dom in enumerate(SINGLE_DOMAINS_4_S65M):
        arm = f't5_single_{dom}_20k'
        jobs.append(dict(
            id=f'T5_train_{dom}_20k', task='T5', priority=14 + idx_d, kind='train',
            arm=arm, needs_gpu=True, min_free_mib=11000, min_free_mib_lo=7200,
            bs_hi=32, ga_hi=4, bs_lo=16, ga_lo=8,
            depends_on=['T2_collect_eval_splits', 'T2_collect_wide5x_all8', 'T2_collect_single_ext4'],
            codex_gate='R_B',
            expected_artifact=str(ckpt_path_s65m(arm, seed)),
            log_file=str(LOG_DIR_S65M / f't5_train_{dom}_20k.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.train_seven_s65m', 'train',
                '--arm', arm, '--seed', str(seed), '--device', 'cuda:0',
            ],
        ))

    # ==================== STAGE D: Post-Training Full Prediction Evals + Task 5 Single-Domain P1/P2/P3 Control ====================
    multi_arm_pairs = [
        ('T3_train_actor_substep_abd_20k', 't3_actor_substep_abd_20k', 'T3', 20),
        ('T7_train_pwsb_dp8_abd_20k', 't7_pwsb_dp8_abd_20k', 'T7', 21),
        ('T4_train_hist6_actor_abd_20k', 't4_hist6_actor_abd_20k', 'T4', 22),
        ('T3_train_base_combo_wide5x_20k', 't3_base_combo_wide5x_20k', 'T3', 23),
    ]
    for dep_id, arm, tk, prio in multi_arm_pairs:
        jobs.append(dict(
            id=f'EVAL_{arm}', task=tk, priority=prio, kind='eval',
            needs_gpu=True, min_free_mib=3500, depends_on=[dep_id, 'T1_collect_phys_twins'], codex_gate='R_B',
            expected_artifact=str(RES_S65M / f'eval_wm_{arm}_s{seed}.json'),
            log_file=str(LOG_DIR_S65M / f'eval_{arm}.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.eval_seven_s65m', 'eval_wm',
                '--arm', arm, '--seed', str(seed), '--device', 'cuda:0',
            ],
        ))

    for idx_d, dom in enumerate(SINGLE_DOMAINS_4_S65M):
        arm = f't5_single_{dom}_20k'
        dep_tr = f'T5_train_{dom}_20k'
        jobs.append(dict(
            id=f'EVAL_{arm}', task='T5', priority=24 + idx_d, kind='eval',
            needs_gpu=True, min_free_mib=3000, depends_on=[dep_tr, 'T1_collect_phys_twins'], codex_gate='R_B',
            expected_artifact=str(RES_S65M / f'eval_wm_{arm}_s{seed}.json'),
            log_file=str(LOG_DIR_S65M / f'eval_{arm}.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.eval_seven_s65m', 'eval_wm',
                '--arm', arm, '--seed', str(seed), '--device', 'cuda:0',
            ],
        ))
        jobs.append(dict(
            id=f'T5_ctrl_{dom}', task='T5', priority=28 + idx_d, kind='ctrl',
            needs_gpu=True, min_free_mib=2500, depends_on=[dep_tr], codex_gate='R_B',
            expected_artifact=str(RES_S65M / f'task5_ctrl_{dom}_n32_s{seed}.json'),
            log_file=str(LOG_DIR_S65M / f't5_ctrl_{dom}.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65m_seven.eval_seven_s65m', 'ctrl_t5',
                '--domain', dom, '--online-native-steps', '20000', '--n-eval', '32',
                '--seed', str(seed), '--device', 'cuda:0',
            ],
        ))

    return jobs


def _load_manifest() -> dict:
    if MANIFEST_PATH_S65M.exists():
        return json.loads(MANIFEST_PATH_S65M.read_text(encoding='utf-8'))
    return dict(
        created_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        updated_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        seed=6501,
        codex_reviews={},
        gpu_snapshot=[],
        queue_pid=None,
        jobs={},
    )


def _save_manifest(m: dict):
    m['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
    m['addendum_gmm6_20261229'] = ADDENDUM_GMM6_20261229_SPEC
    m['disqualified_legacy_runs'] = DISQUALIFIED_LEGACY_T6_RUNS
    MANIFEST_PATH_S65M.parent.mkdir(parents=True, exist_ok=True)
    RES_S65M.mkdir(parents=True, exist_ok=True)
    clean = sanitize_strict_json(m)
    txt = json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    for dst in (MANIFEST_PATH_S65M, RES_S65M / 'launch_manifest.json'):
        tmp_p = dst.with_name(f'{dst.name}.pid{os.getpid()}.tmp')
        tmp_p.write_text(txt, encoding='utf-8')
        os.replace(tmp_p, dst)


def _parse_latest_step_from_log(log_file: str) -> Optional[str]:
    p = Path(log_file)
    if not p.exists():
        return None
    try:
        txt = p.read_text(encoding='utf-8', errors='ignore')[-4000:]
    except OSError:
        return None
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if any(tag in ln for tag in ('[VAL-S65M', '@', '[COLLECT-S65M', '[TASK6-P3', '[TASK5-CTRL', '[EVAL-S65M', '[TASK1-DECONF', '[PHYS-TWIN-S65M')):
            return ln[:140]
    return lines[-1][:140] if lines else None


def _artifact_is_valid(job: dict, seed: int) -> bool:
    art_p = Path(job['expected_artifact'])
    if not art_p.exists():
        return False
    kind = job.get('kind')
    if kind == 'train':
        arm = job['arm']
        ecc_p = RES_S65M / f'ecc_trace_{arm}_s{int(seed)}.json'
        if not ecc_p.exists():
            return False
        try:
            ed = json.loads(ecc_p.read_text(encoding='utf-8'))
            tr = ed.get('ecc_trace', [])
            if not tr or not all(r.get('usable') is True and int(r.get('ecc_uncorr_volatile', 1)) == 0 for r in tr):
                return False
            import torch
            ck = torch.load(art_p, map_location='cpu', weights_only=False)
            return int(ck.get('actual_optimizer_updates', -1)) == int(EXPECTED_TRAIN_STEPS_S65M[arm])
        except Exception:
            return False
    if str(art_p).endswith('.json'):
        try:
            doc = json.loads(art_p.read_text(encoding='utf-8'))
            if job.get('task') == 'T6':
                proto = doc.get('protocol')
                pdom = doc.get('per_domain')
                ecc = doc.get('ecc_trace')
                ct = job.get('expected_t6_contract')
                if not isinstance(ct, dict) or not ct:
                    return False
                if not isinstance(proto, dict) or not isinstance(pdom, dict) or not isinstance(ecc, list) or len(ecc) < 2:
                    return False
                if ecc[0].get('event') != 'start' or ecc[-1].get('event') != 'end':
                    return False
                uuids = {r.get('uuid') for r in ecc}
                if len(uuids) != 1 or not next(iter(uuids)):
                    return False
                _ecc_int_req = (
                    'ecc_corr_volatile', 'ecc_uncorr_volatile',
                    'ecc_corr_aggregate', 'ecc_uncorr_aggregate',
                    'remapped_rows_correctable', 'remapped_rows_uncorrectable',
                )
                for r in ecc:
                    for ek in _ecc_int_req:
                        ev = r.get(ek)
                        if isinstance(ev, bool) or not isinstance(ev, int) or ev < 0:
                            return False
                    if not (
                        r.get('usable') is True
                        and r.get('ecc_healthy') is True
                        and r.get('user_forbidden') is False
                        and int(r['ecc_uncorr_volatile']) == 0
                        and r.get('remapped_rows_pending') == 'No'
                        and r.get('remapped_rows_failure') == 'No'
                    ):
                        return False
                if doc.get('addendum_gmm6_20261229_compliant') is not True:
                    return False
                if doc.get('solver_entrypoint_qualname') != 'whatif.stage65l_abduct_ctrl.clean_ac_mpc_v2_s65l.solve_clean_ac_mpc_v2':
                    return False
                if doc.get('online_collect_solver_entrypoint_qualname') != 'whatif.stage65l_abduct_ctrl.clean_ac_mpc_v2_s65l.solve_clean_ac_mpc_v2':
                    return False
                if doc.get('sampler_mode') != 'gmm_cem' or int(doc.get('gmm_components', 0)) != 3:
                    return False
                if doc.get('sampling_center_mode') != 'warm' or doc.get('reg_center_mode') != 'brake':
                    return False
                if int(doc.get('n_prior_rollouts', 0)) != 16:
                    return False
                if doc.get('anchor_reg_symmetric') is not True or float(doc.get('max_anchor_sym_err_observed', 1.0)) >= 1e-5:
                    return False
                if float(doc.get('gmm_entropy_mean', 0.0)) <= 0.0 or float(doc.get('online_gmm_entropy_mean', 0.0)) <= 0.0:
                    return False
                if int(doc.get('max_rollout_blocks_observed', 99)) > 5 or int(doc.get('online_prior_direct_calls', 1)) != 0:
                    return False
                # Full cross-validation between expected_t6_contract, top-level doc, protocol, and every per_domain record
                _req_solver = 'whatif.stage65l_abduct_ctrl.clean_ac_mpc_v2_s65l.solve_clean_ac_mpc_v2'
                if proto.get('solver_entrypoint_qualname') != _req_solver:
                    return False
                if proto.get('online_collect_solver_entrypoint_qualname') != _req_solver:
                    return False
                if proto.get('sampler_mode') != 'gmm_cem' or int(proto.get('gmm_components', 0)) != 3:
                    return False
                if proto.get('sampling_center_mode') != 'warm' or proto.get('reg_center_mode') != 'brake':
                    return False
                proto_max_h = int(proto.get('max_rollout_blocks', 99))
                if int(proto.get('n_prior_rollouts', 0)) != 16 or not (1 <= proto_max_h <= 5):
                    return False
                if proto.get('gpu_ref') != next(iter(uuids)):
                    return False
                if not (isinstance(proto.get('eval_manifest_seeds_sha256'), str) and len(proto['eval_manifest_seeds_sha256']) == 64):
                    return False
                if proto.get('model_name') != 'b1_canon' or proto.get('ckpt_override_path') is not None:
                    return False
                if proto.get('tag') != ct['tag']:
                    return False
                if list(proto.get('domains', [])) != list(ct['domains']) or list(pdom.keys()) != list(ct['domains']):
                    return False
                if proto.get('any_target_bellman') is not True or proto.get('use_anchors') is not True or proto.get('anchor_reg_symmetric') is not True:
                    return False
                if float(proto.get('reg_lambda', 0.0)) <= 0.0 or abs(float(proto.get('reg_lambda', 0.0)) - float(ct['reg_lambda'])) > 1e-9:
                    return False
                if bool(proto.get('use_hold_tail')) != bool(ct['use_hold_tail']):
                    return False
                if bool(proto.get('diluted_legacy_single_buf')) != bool(ct['diluted_legacy_single_buf']):
                    return False
                if int(proto.get('offline_prefill_roots', -1)) != int(ct['offline_prefill_roots']):
                    return False
                if abs(float(proto.get('online_ratio', -1.0)) - float(ct['online_ratio'])) > 1e-6:
                    return False
                if bool(proto.get('online_wm_update')) != bool(ct['online_wm_update']):
                    return False
                if bool(proto.get('online_wm_pure_online_only')) != bool(ct['online_wm_update']):
                    return False
                if int(proto.get('wm_updates_per_ep', -1)) != int(ct['wm_updates_per_ep']):
                    return False
                if abs(float(proto.get('wm_lr', -1.0)) - float(ct['wm_lr'])) > 1e-9:
                    return False
                if ct['online_wm_update'] and float(proto.get('wm_lr', 0.0)) <= 0.0:
                    return False
                if int(proto.get('online_native_steps', 0)) != 20000 or int(proto.get('n_eval', 0)) != 32:
                    return False
                if int(proto.get('num_samples', 0)) != 128 or int(proto.get('num_elites', 0)) != 16 or int(proto.get('n_iters', 0)) != 4:
                    return False
                if abs(float(proto.get('beta', 0.0)) - 2.0) > 1e-6 or int(proto.get('seed', -1)) != int(seed):
                    return False
                for dr in pdom.values():
                    if dr.get('addendum_gmm6_20261229_compliant') is not True:
                        return False
                    # Cross-check ALL 7 per-domain solver identity fields against top-level & protocol
                    if dr.get('solver_entrypoint_qualname') != _req_solver:
                        return False
                    if dr.get('online_collect_solver_entrypoint_qualname') != _req_solver:
                        return False
                    if dr.get('sampler_mode') != 'gmm_cem' or int(dr.get('gmm_components', 0)) != 3:
                        return False
                    if dr.get('sampling_center_mode') != 'warm' or dr.get('reg_center_mode') != 'brake':
                        return False
                    if int(dr.get('n_prior_rollouts', 0)) != 16:
                        return False
                    if dr.get('anchor_reg_symmetric') is not True or float(dr.get('max_anchor_sym_err_observed', 1.0)) >= 1e-5:
                        return False
                    dr_h = int(dr.get('max_rollout_blocks_observed', 99))
                    if not (1 <= dr_h <= proto_max_h <= 5):
                        return False
                    if float(dr.get('gmm_entropy_mean', 0.0)) <= 0.0 or float(dr.get('online_gmm_entropy_mean', 0.0)) <= 0.0:
                        return False
                    if int(dr.get('n_episodes', 0)) != 32 or int(dr.get('online_updates', 0)) != 4000:
                        return False
                    if int(dr.get('online_native_steps', 0)) != 20000:
                        return False
                    if int(dr.get('online_gmmv2_calls', -1)) != int(dr.get('online_env_blocks', -2)) or int(dr.get('online_env_blocks', 0)) <= 0:
                        return False
                    if int(dr.get('eval_gmmv2_calls', -1)) != int(dr.get('eval_env_blocks', -2)) or int(dr.get('eval_env_blocks', 0)) <= 0:
                        return False
                    if int(dr.get('online_prior_direct_calls', 1)) != 0 or int(dr.get('eval_prior_direct_calls', 1)) != 0:
                        return False
                    if bool(dr.get('diluted_legacy_single_buf')) != bool(ct['diluted_legacy_single_buf']):
                        return False
                    if bool(dr.get('online_wm_update')) != bool(ct['online_wm_update']):
                        return False
                    if abs(float(dr.get('reg_lambda', 0.0)) - float(ct['reg_lambda'])) > 1e-9:
                        return False
                    if abs(float(dr.get('wm_lr', -1.0)) - float(ct['wm_lr'])) > 1e-9:
                        return False
                    if int(dr.get('wm_updates_per_ep', -1)) != int(ct['wm_updates_per_ep']):
                        return False
                    if int(ct['offline_prefill_roots']) == 0:
                        if int(dr.get('offline_prefill_episodes', -1)) != 0:
                            return False
                    else:
                        if int(dr.get('offline_prefill_episodes', 0)) <= 0:
                            return False
                    ofrac = float(dr.get('observed_online_sample_fraction', -1.0))
                    if ct['diluted_legacy_single_buf']:
                        if not (0.0 < ofrac < 0.35):
                            return False
                    elif abs(float(ct['online_ratio']) - 1.0) < 1e-6:
                        if abs(ofrac - 1.0) > 1e-6:
                            return False
                    else:
                        if not (float(ct['online_ratio']) - 0.05 <= ofrac <= float(ct['online_ratio']) + 0.05):
                            return False
                    if not ct['use_hold_tail'] and int(dr.get('tail_blocks', -1)) != 0:
                        return False
                    if ct['online_wm_update']:
                        if not (
                            int(dr.get('online_wm_updates', 0)) > 0
                            and dr.get('joint_online_pure_online_only') is True
                            and dr.get('online_wm_pure_online_only') is True
                            and int(dr.get('offline_prefill_episodes', -1)) == 0
                            and abs(ofrac - 1.0) < 1e-6
                        ):
                            return False
                    else:
                        if int(dr.get('online_wm_updates', -1)) != 0 or dr.get('online_wm_pure_online_only') is not False:
                            return False
                # Top-level aggregate vs per_domain exact cross-consistency
                obs_max_h = max(int(dr['max_rollout_blocks_observed']) for dr in pdom.values())
                if int(doc.get('max_rollout_blocks_observed', -1)) != obs_max_h or obs_max_h > proto_max_h:
                    return False
                tot_on_c = sum(int(dr['online_gmmv2_calls']) for dr in pdom.values())
                tot_on_b = sum(int(dr['online_env_blocks']) for dr in pdom.values())
                tot_ev_c = sum(int(dr['eval_gmmv2_calls']) for dr in pdom.values())
                tot_ev_b = sum(int(dr['eval_env_blocks']) for dr in pdom.values())
                if doc.get('online_gmmv2_call_coverage') != f'{tot_on_c}/{tot_on_b}':
                    return False
                if doc.get('eval_gmmv2_call_coverage') != f'{tot_ev_c}/{tot_ev_b}':
                    return False
                exp_tail = ({d: int(pdom[d]['tail_blocks']) for d in ct['domains']} if len(ct['domains']) > 1 else int(pdom[ct['domains'][0]]['tail_blocks']))
                if doc.get('tail_blocks') != exp_tail:
                    return False
                exp_off = ({d: int(pdom[d]['offline_prefill_episodes']) for d in ct['domains']} if len(ct['domains']) > 1 else int(pdom[ct['domains'][0]]['offline_prefill_episodes']))
                if doc.get('offline_prefill_episodes') != exp_off:
                    return False
                if abs(float(doc.get('max_anchor_sym_err_observed', 1.0)) - max(float(dr['max_anchor_sym_err_observed']) for dr in pdom.values())) > 1e-12:
                    return False
                if ct['use_hold_tail']:
                    if not any(int(dr.get('tail_blocks', 0)) >= 1 for dr in pdom.values()):
                        return False
            return True
        except Exception:
            return False
    return art_p.stat().st_size > 1024


def _render_progress_md_zh(m: dict):
    """Render live Chinese progress report to `/home/kailais/whatif_review_20261124/agy_seven_exp_20261229_progress.md`."""
    now = time.strftime('%Y-%m-%d %H:%M:%S +08')
    jobs = m.get('jobs', {})
    n_done = sum(1 for j in jobs.values() if j.get('status') == 'DONE')
    n_run = sum(1 for j in jobs.values() if j.get('status') == 'RUNNING')
    n_pend = sum(1 for j in jobs.values() if j.get('status') == 'PENDING')
    n_fail = sum(1 for j in jobs.values() if j.get('status') == 'FAILED')
    n_tot = len(jobs)

    lines = [
        '# Stage 65m 七项授权实验实时进度报告（中文）',
        '',
        f'- **最近更新时间**：`{now}`',
        f'- **常驻后台队列 PID**：`{m.get("queue_pid")}`（存活：`{_pid_alive(m.get("queue_pid"))}`）',
        f'- **公共清单文件**：`{MANIFEST_PATH_S65M}`',
        f'- **总体作业统计**：总计 `{n_tot}` 项 | 已完成 `{n_done}` | 运行中 `{n_run}` | 等待中 `{n_pend}` | 失败 `{n_fail}`',
        '',
        '## 1. 服务器 Codex 审查记录（精确模型 `gpt-6.3-astra / xhigh`，仅审查正确性）',
        '',
        '| 审查批次 | 覆盖任务 | 实际模型与推理档 | 审查状态 | 审查报告路径 |',
        '|---|---|---|---|---|',
    ]
    for rk, rv in sorted(m.get('codex_reviews', {}).items()):
        lines.append(
            f'| `{rk}` | {rv.get("scope", "")} | `{rv.get("model", "gpt-6.3-astra")}` / `{rv.get("reasoning_effort", "xhigh")}` '
            f'| **{rv.get("verdict", "PENDING")}** | `{rv.get("report_path", "")}` |'
        )
    lines += [
        '',
        '## 1.5 用户最新硬要求补遗（`USER_ADDENDUM_GMM6_20261229`：第 6 项强制修复后 GMM-CEM v2）',
        '',
        '- **强制求解器入口**：`whatif.stage65l_abduct_ctrl.clean_ac_mpc_v2_s65l.solve_clean_ac_mpc_v2`（`CleanACMPCConfigV2`，`sampler_mode="gmm_cem"`，$K=3$，`sampling_center_mode="warm"`，`reg_center_mode="brake"`，`n_prior_rollouts=16`，统一对称评分 $J=S-R$，视野硬锁 $H_{\\mathrm{eff}}+L_{\\mathrm{eff}}\\le 5$）。',
        '- **已停止且标注 `DISQUALIFIED` 的 4 个早期非合规第 6 项运行**（在吸收补遗前误调旧 `clean_ac_mpc.py::solve_clean_ac_mpc`，已精准终止，绝不与合规 GMM-CEM v2 臂混表）：`T6_cwp_frozen_wm_online_pol (PID 2233268)`、`T6_cwp_online_wm_plus_pol (PID 2233282)`、`T6_p3_all8_any_L0 (PID 2233284)`、`T6_p3_all8_any_Ldef (PID 2233290)`。',
        '',
        '## 2. 实时 GPU 健康与 ECC 状态（严格禁用 GPU 8，跳过 ECC 异常卡 GPU 2）',
        '',
        '| GPU | UUID | 已用显存 (MiB) | 空闲显存 (MiB) | Volatile 未纠正 ECC | Pending 重映射行 | 调度状态 |',
        '|---:|---|---:|---:|---:|---|---|',
    ]
    for g in m.get('gpu_snapshot', []):
        st = '可用' if g.get('usable') else f'跳过（{g.get("skip_reason")}）'
        lines.append(
            f'| {g.get("index")} | `{g.get("uuid")}` | {g.get("mem_used_mib")} | {g.get("mem_free_mib")} '
            f'| {g.get("ecc_uncorr_volatile")} | {g.get("remapped_rows_pending")} | {st} |'
        )

    lines += [
        '',
        '## 3. 全量 7 项任务依赖作业状态（实时 PID / GPU / 最新进度）',
        '',
        '| 作业 ID | 任务 | 状态 | PID | 绑定 GPU | 依赖 | 最新日志摘要 |',
        '|---|---|---|---|---|---|---|',
    ]
    for jid, j in sorted(jobs.items(), key=lambda kv: (kv[1].get('priority', 99), kv[0])):
        deps = ', '.join(j.get('depends_on', [])) or '无'
        gpu_s = f'GPU {j.get("gpu_index")}' if j.get('gpu_index') is not None else ('CPU' if not j.get('needs_gpu') else '-')
        prog = j.get('latest_progress') or ('已完成' if j.get('status') == 'DONE' else '-')
        prog = str(prog).replace('|', '/')
        lines.append(
            f'| `{jid}` | {j.get("task")} | **{j.get("status")}** | `{j.get("pid") or "-"}` | {gpu_s} | {deps} | `{prog}` |'
        )

    lines += [
        '',
        '## 4. 剩余工作与交付说明',
        '',
        '- 队列进程脱离终端会话常驻运行（`start_new_session=True`），每 15 秒刷新 GPU 健康与作业状态并自动推进下游依赖作业。',
        '- 所有模型检查点每 2,000 步原子落盘 `.resume.pt`，支持异常恢复；所有测试指标完整图表与中文分阶段报告将落盘至 `reports/stage65m_seven/` 并推送 GitHub。',
        '',
    ]
    tmp_p = PROGRESS_MD_PATH_S65M.with_name(f'{PROGRESS_MD_PATH_S65M.name}.pid{os.getpid()}.tmp')
    tmp_p.write_text('\n'.join(lines), encoding='utf-8')
    os.replace(tmp_p, PROGRESS_MD_PATH_S65M)


def _acquire_lock():
    QUEUE_LOCK_PATH_S65M.parent.mkdir(parents=True, exist_ok=True)
    lf = QUEUE_LOCK_PATH_S65M.open('a+', encoding='utf-8')
    try:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        lf.close()
        raise RuntimeError(f'Another pipeline_queue_s65m instance holds {QUEUE_LOCK_PATH_S65M}: {exc}') from exc
    lf.seek(0)
    lf.truncate()
    lf.write(f'{os.getpid()}\n')
    lf.flush()
    return lf


def init_manifest_s65m(seed: int = 6501) -> dict:
    RES_S65M.mkdir(parents=True, exist_ok=True)
    LOG_DIR_S65M.mkdir(parents=True, exist_ok=True)
    CKPT_DIR_S65M.mkdir(parents=True, exist_ok=True)
    m = _load_manifest()
    m['seed'] = int(seed)
    m['addendum_gmm6_20261229'] = ADDENDUM_GMM6_20261229_SPEC
    m['disqualified_legacy_runs'] = DISQUALIFIED_LEGACY_T6_RUNS
    m['gpu_snapshot'] = query_all_gpus_s65l()
    m.setdefault('codex_reviews', {})
    m.setdefault('jobs', {})
    for leg_id in LEGACY_T6_IDS:
        m['jobs'].pop(leg_id, None)
    for spec in _build_jobs_s65m(seed=seed):
        jid = spec['id']
        if jid not in m['jobs']:
            rec = dict(spec, status='PENDING', pid=None, gpu_index=None, gpu_uuid=None,
                       started_at=None, finished_at=None, latest_progress=None, exit_note=None)
            if _artifact_is_valid(rec, seed):
                rec['status'] = 'DONE'
            m['jobs'][jid] = rec
        else:
            # Refresh immutable spec fields without losing live status
            for k in ('priority', 'depends_on', 'codex_gate', 'expected_artifact', 'expected_tag', 'expected_domains',
                      'expected_t6_contract', 'log_file', 'cmd_template', 'needs_gpu', 'min_free_mib', 'min_free_mib_lo',
                      'bs_hi', 'ga_hi', 'bs_lo', 'ga_lo'):
                if k in spec:
                    m['jobs'][jid][k] = spec[k]
    _save_manifest(m)
    _render_progress_md_zh(m)
    return m


def set_codex_review_s65m(gate: str, scope: str, verdict: str, report_path: str, model: str = 'gpt-6.3-astra',
                          reasoning_effort: str = 'xhigh', session_id: str = ''):
    m = _load_manifest()
    m.setdefault('codex_reviews', {})
    m['codex_reviews'][gate] = dict(
        scope=scope, verdict=verdict, report_path=report_path,
        model=model, reasoning_effort=reasoning_effort, session_id=session_id,
        updated_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
    )
    _save_manifest(m)
    _render_progress_md_zh(m)


def run_queue_loop_s65m(seed: int = 6501, poll_sec: float = 15.0):
    lf = _acquire_lock()
    try:
        m = init_manifest_s65m(seed=seed)
        m['queue_pid'] = int(os.getpid())
        _save_manifest(m)
        _render_progress_md_zh(m)
        print(f'[QUEUE-S65M] Started detached orchestrator PID={os.getpid()} (jobs={len(m["jobs"])})', flush=True)

        last_md_t = time.monotonic()
        while True:
            # Reload manifest so external `set_codex_pass` updates are picked up immediately!
            m = _load_manifest()
            m['queue_pid'] = int(os.getpid())
            gpus = query_all_gpus_s65l()
            m['gpu_snapshot'] = gpus
            jobs = m['jobs']
            codex_rev = m.get('codex_reviews', {})
            changed = False

            # 1. Reconcile RUNNING jobs
            for jid, jr in jobs.items():
                if jr['status'] == 'RUNNING':
                    jr['latest_progress'] = _parse_latest_step_from_log(jr['log_file'])
                    if not _pid_alive(jr.get('pid')):
                        if _artifact_is_valid(jr, seed):
                            jr['status'] = 'DONE'
                            jr['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                            jr['exit_note'] = 'completed_verified'
                            print(f'[QUEUE-S65M] DONE: {jid}', flush=True)
                        else:
                            jr['status'] = 'FAILED'
                            jr['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                            jr['exit_note'] = 'exited_without_valid_artifact'
                            print(f'[QUEUE-S65M] FAILED: {jid} (see {jr["log_file"]})', flush=True)
                        changed = True
                elif jr['status'] == 'PENDING' and _artifact_is_valid(jr, seed):
                    jr['status'] = 'DONE'
                    jr['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                    jr['exit_note'] = 'preexisting_valid_artifact'
                    changed = True

            # 2. Compute current per-GPU usage by our own running jobs
            gpu_train_cnt = {g['uuid']: 0 for g in gpus}
            gpu_other_cnt = {g['uuid']: 0 for g in gpus}
            gpu_reserved_mib = {g['uuid']: 0 for g in gpus}
            cpu_collect_running = 0
            for jr in jobs.values():
                if jr['status'] == 'RUNNING':
                    if not jr.get('needs_gpu', True):
                        if jr.get('kind') == 'cpu_collect':
                            cpu_collect_running += 1
                    else:
                        gu = jr.get('gpu_uuid')
                        if gu in gpu_train_cnt:
                            if jr.get('kind') == 'train':
                                gpu_train_cnt[gu] += 1
                                gpu_reserved_mib[gu] += 4000
                            else:
                                gpu_other_cnt[gu] += 1
                                gpu_reserved_mib[gu] += 1500

            # 3. Schedule ready PENDING jobs in priority order
            ready = []
            for jid, jr in jobs.items():
                if jr['status'] != 'PENDING':
                    continue
                gate = jr.get('codex_gate')
                if gate and codex_rev.get(gate, {}).get('verdict') != 'PASS':
                    continue
                if any(jobs[dep]['status'] != 'DONE' for dep in jr.get('depends_on', [])):
                    continue
                ready.append(jr)
            ready.sort(key=lambda r: (int(r.get('priority', 99)), r['id']))

            for jr in ready:
                jid = jr['id']
                if not jr.get('needs_gpu', True):
                    # Allow up to 2 concurrent CPU collectors across 512 cores (e.g., T1 twins + T2 shards!)
                    if jr.get('kind') == 'cpu_collect' and cpu_collect_running >= 2:
                        continue
                    cmd = list(jr['cmd_template'])
                    log_p = Path(jr['log_file'])
                    log_p.parent.mkdir(parents=True, exist_ok=True)
                    with log_p.open('a', encoding='utf-8') as lf_out:
                        lf_out.write(f'\n=== [LAUNCH {time.strftime("%Y-%m-%d %H:%M:%S +08")}] CMD: {" ".join(cmd)} ===\n')
                        lf_out.flush()
                        proc = subprocess.Popen(
                            cmd, stdin=subprocess.DEVNULL, stdout=lf_out, stderr=subprocess.STDOUT,
                            env=_base_env(None, omp_threads=1), cwd=str(ROOT), start_new_session=True,
                        )
                    jr['status'] = 'RUNNING'
                    jr['pid'] = int(proc.pid)
                    jr['gpu_index'] = None
                    jr['gpu_uuid'] = None
                    jr['started_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                    cpu_collect_running += 1
                    changed = True
                    print(f'[QUEUE-S65M] LAUNCH CPU {jid} -> PID={proc.pid}', flush=True)
                    continue

                # Select best healthy usable GPU (NEVER GPU 8, NEVER active ECC fault!)
                usable_gpus = [g for g in gpus if g.get('usable') is True]
                # Sort by highest effective free VRAM
                usable_gpus.sort(key=lambda g: int(g['mem_free_mib']) - gpu_reserved_mib.get(g['uuid'], 0), reverse=True)
                chosen_g = None
                use_lo_bs = False

                for g in usable_gpus:
                    gu = g['uuid']
                    eff_free = int(g['mem_free_mib']) - gpu_reserved_mib.get(gu, 0)
                    if jr.get('kind') == 'train':
                        # Never stack two heavy 20k trainers on the same GPU
                        if gpu_train_cnt[gu] >= 1:
                            continue
                        if eff_free >= int(jr['min_free_mib']):
                            chosen_g = g
                            use_lo_bs = False
                            break
                        if jr.get('min_free_mib_lo') and eff_free >= int(jr['min_free_mib_lo']):
                            chosen_g = g
                            use_lo_bs = True
                            break
                    else:
                        # Light eval/ctrl jobs: max 2 per GPU and avoid crowding an active heavy trainer unless >16 GiB free
                        if gpu_other_cnt[gu] >= 2:
                            continue
                        if gpu_train_cnt[gu] >= 1 and eff_free < 14000:
                            continue
                        if eff_free >= int(jr['min_free_mib']) + 1500:
                            chosen_g = g
                            break

                if chosen_g is None:
                    continue

                cmd = list(jr['cmd_template']) + ['--gpu-uuid', str(chosen_g['uuid'])]
                if jr.get('task') == 'T6':
                    _preflight_assert_t6_gmmv2_cmd(cmd, job=jr)
                if jr.get('kind') == 'train':
                    bs_u = jr['bs_lo'] if use_lo_bs else jr['bs_hi']
                    ga_u = jr['ga_lo'] if use_lo_bs else jr['ga_hi']
                    cmd += ['--bs-per-dom', str(bs_u), '--grad-accum', str(ga_u)]

                log_p = Path(jr['log_file'])
                log_p.parent.mkdir(parents=True, exist_ok=True)
                with log_p.open('a', encoding='utf-8') as lf_out:
                    lf_out.write(
                        f'\n=== [LAUNCH {time.strftime("%Y-%m-%d %H:%M:%S +08")}] GPU={chosen_g["index"]} '
                        f'UUID={chosen_g["uuid"]} CMD: {" ".join(cmd)} ===\n'
                    )
                    lf_out.flush()
                    proc = subprocess.Popen(
                        cmd, stdin=subprocess.DEVNULL, stdout=lf_out, stderr=subprocess.STDOUT,
                        env=_base_env(chosen_g['uuid'], omp_threads=4), cwd=str(ROOT), start_new_session=True,
                    )
                jr['status'] = 'RUNNING'
                jr['pid'] = int(proc.pid)
                jr['gpu_index'] = int(chosen_g['index'])
                jr['gpu_uuid'] = str(chosen_g['uuid'])
                jr['started_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                if jr.get('kind') == 'train':
                    gpu_train_cnt[chosen_g['uuid']] += 1
                    gpu_reserved_mib[chosen_g['uuid']] += int(jr['min_free_mib_lo'] if use_lo_bs else jr['min_free_mib'])
                else:
                    gpu_other_cnt[chosen_g['uuid']] += 1
                    gpu_reserved_mib[chosen_g['uuid']] += int(jr['min_free_mib'])
                changed = True
                print(
                    f'[QUEUE-S65M] LAUNCH {jid} -> GPU {chosen_g["index"]} ({chosen_g["uuid"]}) PID={proc.pid}',
                    flush=True,
                )

            if changed or (time.monotonic() - last_md_t >= 60.0):
                _save_manifest(m)
                _render_progress_md_zh(m)
                last_md_t = time.monotonic()

            all_done = all(jr['status'] == 'DONE' for jr in jobs.values())
            if all_done:
                print('[QUEUE-S65M] ALL 7-TASK JOBS COMPLETE! Exiting cleanly.', flush=True)
                m['queue_pid'] = None
                _save_manifest(m)
                _render_progress_md_zh(m)
                break

            time.sleep(float(poll_sec))
    finally:
        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        lf.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['init', 'set_codex', 'run', 'status', 'reset_failed'])
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--poll-sec', type=float, default=15.0)
    ap.add_argument('--gate', default='R_A')
    ap.add_argument('--scope', default='')
    ap.add_argument('--verdict', default='PASS')
    ap.add_argument('--report-path', default='')
    ap.add_argument('--session-id', default='')
    ap.add_argument('--jobs', nargs='*', default=None)
    args = ap.parse_args()

    if args.cmd == 'init':
        init_manifest_s65m(seed=args.seed)
        print(f'[INIT-QUEUE-S65M] {MANIFEST_PATH_S65M}', flush=True)
    elif args.cmd == 'set_codex':
        set_codex_review_s65m(args.gate, args.scope, args.verdict, args.report_path, session_id=args.session_id)
        print(f'[CODEX-GATE-S65M] {args.gate} -> {args.verdict}', flush=True)
    elif args.cmd == 'run':
        run_queue_loop_s65m(seed=args.seed, poll_sec=args.poll_sec)
    elif args.cmd == 'status':
        m = _load_manifest()
        for jid, j in sorted(m.get('jobs', {}).items(), key=lambda kv: (kv[1].get('priority', 99), kv[0])):
            print(f'{jid:34s} | {j["status"]:8s} | pid={str(j.get("pid")):7s} | gpu={str(j.get("gpu_index")):4s} | {j.get("latest_progress") or ""}')
    elif args.cmd == 'reset_failed':
        m = _load_manifest()
        targets = args.jobs if args.jobs else [jid for jid, j in m['jobs'].items() if j['status'] == 'FAILED']
        for jid in targets:
            if m['jobs'][jid]['status'] == 'FAILED':
                m['jobs'][jid]['status'] = 'PENDING'
                m['jobs'][jid]['pid'] = None
                m['jobs'][jid]['exit_note'] = None
        _save_manifest(m)
        _render_progress_md_zh(m)


if __name__ == '__main__':
    main()
