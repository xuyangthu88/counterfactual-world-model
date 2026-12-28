"""Stage 65l Persistent Detached Multi-GPU Orchestrator (`pipeline_queue_s65l.py`).

Manages the full post-Codex-approval execution lifecycle across all 3 workstreams:
  - Workstream 1: ExpB_v2 pre-root contact/sliding excitation re-evaluation of existing models (+ new WS3 models upon completion).
  - Workstream 2: CW3 P3 official-aligned GMM-CEM controller (Baseline 4-DoF vs Scheme 1 9-DoF Native vs Scheme 2 4-DoF + 9-DoF Residual)
                  on completed 20k world model `b1_nodom_5xphys_20k` (best@18000).
  - Workstream 3: Three new 5x phys-rand 20k training arms (PRIORITY #1: `b1_nodom_hdrop_5xphys_20k_abduct`,
                  matched baseline `b1_nodom_hdrop_5xphys_20k`, and `b1_s65h_combo_5xphys_20k`) + automatic post-training
                  comprehensive evaluation (Nominal, Unified Contact, Phys-ID, Phys-OOD, Post-Hoc Cross-Branch, ExpB_v2 Pre-Root).

Hardware & Coordination Policy (2026-12-26 User Directive):
  - GPU 8 is STRICTLY FORBIDDEN.
  - Any GPU with `ecc_uncorr_volatile > 0`, `remapped_rows_pending == 'Yes'`, or `remapped_rows_failure == 'Yes'`
    (currently GPU 2 & GPU 8) is NEVER forced to run and is transparently recorded in `launch_manifest.json`.
  - Respects free VRAM margins (`min_free_mib` + safety headroom) and NEVER kills other users' or existing Stage 65g/65i processes.
  - Runs completely detached (`start_new_session=True`), surviving main terminal exit cleanly.
"""
import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from whatif.effects.collect import ROOT
from whatif.stage62.official_rewards_s62 import dump_strict_json, sanitize_strict_json
from whatif.stage65l_abduct_ctrl.gpu_health_s65l import query_all_gpus_s65l
from whatif.stage65l_abduct_ctrl.train_abduct_5x_s65l import (
    ARMS_S65L,
    CKPT_DIR_S65L,
    LOG_DIR_S65L,
    RES_S65L,
    ckpt_path_s65l,
)

RUNROOT = Path('/home/kailais/whatif_review_20261124')
MANIFEST_PATH_S65L = RES_S65L / 'launch_manifest.json'
QUEUE_LOCK_PATH_S65L = RES_S65L / 'pipeline_queue_s65l.lock'
PROGRESS_MD_PATH_S65L = RUNROOT / 'agy_abduct_control_20261226_progress.md'
PYTHON_BIN = '/tmp/whatif-s65-venv/bin/python'
PY310_BIN = '/tmp/whatif-py310-venv/bin/python'


def _pid_alive(pid: Optional[int]) -> bool:
    if pid is None or int(pid) <= 0:
        return False
    try:
        os.kill(int(pid), 0)
        # Check zombie state
        stat_p = Path(f'/proc/{int(pid)}/stat')
        if stat_p.exists():
            txt = stat_p.read_text(encoding='utf-8', errors='ignore')
            rp = txt.rfind(')')
            if rp != -1 and len(txt) > rp + 2 and txt[rp + 2] == 'Z':
                return False
        return True
    except OSError:
        return False


def _base_env(gpu_uuid: Optional[str]) -> dict:
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = '' if gpu_uuid is None else str(gpu_uuid)
    env['OMP_NUM_THREADS'] = '4'
    env['MKL_NUM_THREADS'] = '4'
    env['OPENBLAS_NUM_THREADS'] = '4'
    env['MUJOCO_GL'] = 'egl'
    env['WHATIF_PY310_PYTHON'] = PY310_BIN
    env['PYTHONPATH'] = f'/tmp/whatif-s65d-sim-overlay:{ROOT}'
    env['TMPDIR'] = '/tmp'
    mpl_dir = Path('/tmp/mplconfig_kailais')
    mpl_dir.mkdir(parents=True, exist_ok=True)
    env['MPLCONFIGDIR'] = str(mpl_dir)
    return env


def _build_default_jobs_s65l(seed: int = 6501) -> List[dict]:
    """Ordered job DAG across WS1, WS2, WS3 (priority: WS3 abduction first, WS2/WS3 parallel)."""
    return [
        # ---- Workstream 3: Priority #1 Abduction Arm (5x Phys-Rand, 20k) ----
        dict(
            id='WS3_train_abduct_20k',
            workstream='WS3',
            priority=1,
            kind='train',
            arm='b1_nodom_hdrop_5xphys_20k_abduct',
            min_free_mib=10500,
            prefer_high_vram=True,
            bs_per_dom_hi=4, grad_accum_hi=4,
            bs_per_dom_lo=2, grad_accum_lo=8,
            min_free_mib_lo=7500,
            depends_on=[],
            codex_gate='WS3',
            expected_artifact=str(ckpt_path_s65l('b1_nodom_hdrop_5xphys_20k_abduct', seed)),
            log_file=str(LOG_DIR_S65L / 'ws3_train_b1_nodom_hdrop_5xphys_20k_abduct.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65l_abduct_ctrl.train_abduct_5x_s65l', 'train',
                '--arm', 'b1_nodom_hdrop_5xphys_20k_abduct', '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),
        # ---- Workstream 1: ExpB_v2 Pre-Root Re-Evaluation of Existing Models (Fast ~2 min!) ----
        dict(
            id='WS1_eval_expB_preroot_existing',
            workstream='WS1',
            priority=2,
            kind='eval',
            min_free_mib=2500,
            depends_on=[],
            codex_gate='WS1',
            expected_artifact=str(RES_S65L / f'ws1_expB_v2_preroot_eval_s{seed}.json'),
            log_file=str(LOG_DIR_S65L / 'ws1_eval_expB_preroot_existing.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65l_abduct_ctrl.eval_expB_preroot_s65l', 'eval',
                '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),
        # ---- Workstream 2: Official CW Critic/Priors (~2 min) + 3 Parallel CW3 P3 Schemes (~700 MiB each!) ----
        dict(
            id='WS2_train_cw_official_wp',
            workstream='WS2',
            priority=3,
            kind='train_wp',
            min_free_mib=2500,
            depends_on=[],
            codex_gate='WS2',
            expected_artifact=str(RES_S65L / 'cw_official_wp_ckpts' / f'official_cw_wp_cw_stacking2_st6000_s{seed}.pt'),
            log_file=str(LOG_DIR_S65L / 'ws2_train_cw_official_wp.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65l_abduct_ctrl.cw_p3_schemes_s65l', 'train_wp',
                '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),
        dict(
            id='WS2_p3_cw_9dof_native',
            workstream='WS2',
            priority=4,
            kind='ctrl_p3',
            scheme='cw_9dof_native',
            min_free_mib=2000,
            depends_on=['WS2_train_cw_official_wp'],
            codex_gate='WS2',
            expected_artifact=str(RES_S65L / f'ws2_p3_cw_9dof_native_b1_nodom_5xphys_20k_full_n32_s{seed}.json'),
            log_file=str(LOG_DIR_S65L / 'ws2_p3_cw_9dof_native.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65l_abduct_ctrl.cw_p3_schemes_s65l', 'eval_p3',
                '--scheme', 'cw_9dof_native', '--n-eval', '32', '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),
        dict(
            id='WS2_p3_cw_4dof_plus_9dof_res',
            workstream='WS2',
            priority=5,
            kind='ctrl_p3',
            scheme='cw_4dof_plus_9dof_res',
            min_free_mib=2000,
            depends_on=['WS2_train_cw_official_wp'],
            codex_gate='WS2',
            expected_artifact=str(RES_S65L / f'ws2_p3_cw_4dof_plus_9dof_res_b1_nodom_5xphys_20k_full_n32_s{seed}.json'),
            log_file=str(LOG_DIR_S65L / 'ws2_p3_cw_4dof_plus_9dof_res.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65l_abduct_ctrl.cw_p3_schemes_s65l', 'eval_p3',
                '--scheme', 'cw_4dof_plus_9dof_res', '--n-eval', '32', '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),
        dict(
            id='WS2_p3_cw_4dof_fixed',
            workstream='WS2',
            priority=6,
            kind='ctrl_p3',
            scheme='cw_4dof_fixed',
            min_free_mib=2000,
            depends_on=['WS2_train_cw_official_wp'],
            codex_gate='WS2',
            expected_artifact=str(RES_S65L / f'ws2_p3_cw_4dof_fixed_b1_nodom_5xphys_20k_full_n32_s{seed}.json'),
            log_file=str(LOG_DIR_S65L / 'ws2_p3_cw_4dof_fixed.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65l_abduct_ctrl.cw_p3_schemes_s65l', 'eval_p3',
                '--scheme', 'cw_4dof_fixed', '--n-eval', '32', '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),
        # ---- Workstream 3: Arm 2 (Matched nodom_hdrop 20k Baseline) & Arm 3 (s65h Combo 20k) ----
        dict(
            id='WS3_train_nodom_hdrop_20k',
            workstream='WS3',
            priority=7,
            kind='train',
            arm='b1_nodom_hdrop_5xphys_20k',
            min_free_mib=9500,
            prefer_high_vram=True,
            bs_per_dom_hi=4, grad_accum_hi=4,
            bs_per_dom_lo=2, grad_accum_lo=8,
            min_free_mib_lo=6800,
            depends_on=[],
            codex_gate='WS3',
            expected_artifact=str(ckpt_path_s65l('b1_nodom_hdrop_5xphys_20k', seed)),
            log_file=str(LOG_DIR_S65L / 'ws3_train_b1_nodom_hdrop_5xphys_20k.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65l_abduct_ctrl.train_abduct_5x_s65l', 'train',
                '--arm', 'b1_nodom_hdrop_5xphys_20k', '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),
        dict(
            id='WS3_train_s65h_combo_20k',
            workstream='WS3',
            priority=8,
            kind='train',
            arm='b1_s65h_combo_5xphys_20k',
            min_free_mib=9500,
            prefer_high_vram=True,
            bs_per_dom_hi=4, grad_accum_hi=4,
            bs_per_dom_lo=2, grad_accum_lo=8,
            min_free_mib_lo=6800,
            depends_on=[],
            codex_gate='WS3',
            expected_artifact=str(ckpt_path_s65l('b1_s65h_combo_5xphys_20k', seed)),
            log_file=str(LOG_DIR_S65L / 'ws3_train_b1_s65h_combo_5xphys_20k.log'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65l_abduct_ctrl.train_abduct_5x_s65l', 'train',
                '--arm', 'b1_s65h_combo_5xphys_20k', '--seed', str(seed), '--device', 'cuda:0',
            ],
        ),
        # ---- Workstream 3 Post-Training Full Evaluations (Auto-Chained as Each Arm Completes!) ----
        dict(
            id='WS3_eval_abduct_20k',
            workstream='WS3',
            priority=9,
            kind='eval',
            min_free_mib=3000,
            depends_on=['WS3_train_abduct_20k'],
            codex_gate='WS3',
            expected_artifact=str(RES_S65L / f'ws3_eval_done_b1_nodom_hdrop_5xphys_20k_abduct_s{seed}.flag'),
            log_file=str(LOG_DIR_S65L / 'ws3_eval_b1_nodom_hdrop_5xphys_20k_abduct.log'),
            cmd_template=[
                'bash', '-c',
                f'{PYTHON_BIN} -u -m whatif.stage65l_abduct_ctrl.eval_abduct_5x_s65l --arms b1_nodom_hdrop_5xphys_20k_abduct --seed {seed} --device cuda:0 && '
                f'{PYTHON_BIN} -u -m whatif.stage65l_abduct_ctrl.eval_expB_preroot_s65l eval --models b1_nodom_hdrop_5xphys_20k_abduct --seed {seed} --device cuda:0 && '
                f'date > {RES_S65L}/ws3_eval_done_b1_nodom_hdrop_5xphys_20k_abduct_s{seed}.flag',
            ],
        ),
        dict(
            id='WS3_eval_nodom_hdrop_20k',
            workstream='WS3',
            priority=10,
            kind='eval',
            min_free_mib=3000,
            depends_on=['WS3_train_nodom_hdrop_20k'],
            codex_gate='WS3',
            expected_artifact=str(RES_S65L / f'ws3_eval_done_b1_nodom_hdrop_5xphys_20k_s{seed}.flag'),
            log_file=str(LOG_DIR_S65L / 'ws3_eval_b1_nodom_hdrop_5xphys_20k.log'),
            cmd_template=[
                'bash', '-c',
                f'{PYTHON_BIN} -u -m whatif.stage65l_abduct_ctrl.eval_abduct_5x_s65l --arms b1_nodom_hdrop_5xphys_20k --seed {seed} --device cuda:0 && '
                f'{PYTHON_BIN} -u -m whatif.stage65l_abduct_ctrl.eval_expB_preroot_s65l eval --models b1_nodom_hdrop_5xphys_20k --seed {seed} --device cuda:0 && '
                f'date > {RES_S65L}/ws3_eval_done_b1_nodom_hdrop_5xphys_20k_s{seed}.flag',
            ],
        ),
        dict(
            id='WS3_eval_s65h_combo_20k',
            workstream='WS3',
            priority=11,
            kind='eval',
            min_free_mib=3000,
            depends_on=['WS3_train_s65h_combo_20k'],
            codex_gate='WS3',
            expected_artifact=str(RES_S65L / f'ws3_eval_done_b1_s65h_combo_5xphys_20k_s{seed}.flag'),
            log_file=str(LOG_DIR_S65L / 'ws3_eval_b1_s65h_combo_5xphys_20k.log'),
            cmd_template=[
                'bash', '-c',
                f'{PYTHON_BIN} -u -m whatif.stage65l_abduct_ctrl.eval_abduct_5x_s65l --arms b1_s65h_combo_5xphys_20k --seed {seed} --device cuda:0 && '
                f'{PYTHON_BIN} -u -m whatif.stage65l_abduct_ctrl.eval_expB_preroot_s65l eval --models b1_s65h_combo_5xphys_20k --seed {seed} --device cuda:0 && '
                f'date > {RES_S65L}/ws3_eval_done_b1_s65h_combo_5xphys_20k_s{seed}.flag',
            ],
        ),
        # ---- Final Automatic Chinese Figures & Report Generation (CPU-Only, Runs Once All 3 WS3 Evals Finish!) ----
        dict(
            id='S65L_build_final_report_zh',
            workstream='WS3',
            priority=12,
            kind='report',
            min_free_mib=0,
            depends_on=['WS3_eval_abduct_20k', 'WS3_eval_nodom_hdrop_20k', 'WS3_eval_s65h_combo_20k'],
            codex_gate='WS3',
            expected_artifact=str(RES_S65L / f'ws3_final_report_done_s{seed}.flag'),
            log_file=str(LOG_DIR_S65L / 's65l_build_final_report_zh.log'),
            cmd_template=[
                'bash', '-c',
                f'{PYTHON_BIN} -u -m whatif.stage65l_abduct_ctrl.plot_stage65l_zh --final-report --seed {seed} && '
                f'date > {RES_S65L}/ws3_final_report_done_s{seed}.flag',
            ],
        ),
    ]


def _load_manifest() -> dict:
    if MANIFEST_PATH_S65L.exists():
        return json.loads(MANIFEST_PATH_S65L.read_text(encoding='utf-8'))
    return dict(
        created_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        updated_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        seed=6501,
        codex_reviews={},
        gpu_snapshot=[],
        queue_pid=None,
        jobs={},
    )


def _validate_ecc_trace_complete_healthy(ecc_path: Path) -> bool:
    if not ecc_path.exists():
        return False
    try:
        ed = json.loads(ecc_path.read_text(encoding='utf-8'))
    except Exception:
        return False
    tr = ed.get('ecc_trace')
    if not isinstance(tr, list) or len(tr) < 2:
        return False
    events = {x.get('event') for x in tr if isinstance(x, dict)}
    if 'start' not in events or 'end' not in events:
        return False
    for rec in tr:
        if not isinstance(rec, dict):
            return False
        if rec.get('usable') is not True:
            return False
        if int(rec.get('ecc_uncorr_volatile', 1)) != 0:
            return False
        if str(rec.get('remapped_rows_pending', 'Yes')) != 'No':
            return False
        if str(rec.get('remapped_rows_failure', 'Yes')) != 'No':
            return False
    return True


def _artifact_is_valid(job: dict, seed: int) -> bool:
    """Strictly verify expected completion artifact (never relies solely on file existence for train/report)."""
    art_p = Path(job['expected_artifact'])
    if not art_p.exists():
        return False
    kind = job.get('kind')
    if kind == 'train':
        arm = job.get('arm')
        if arm not in ARMS_S65L:
            return False
        ecc_p = RES_S65L / f'ecc_trace_{arm}_s{int(seed)}.json'
        if not _validate_ecc_trace_complete_healthy(ecc_p):
            return False
        try:
            import torch
            ck = torch.load(art_p, map_location='cpu', weights_only=False)
        except Exception:
            return False
        if int(ck.get('actual_optimizer_updates', -1)) != int(ARMS_S65L[arm]['steps']):
            return False
        if int(ck.get('n_train_roots', -1)) != 327680:
            return False
        if not isinstance(ck.get('state_dict'), dict) or not ck['state_dict']:
            return False
        return True
    if kind == 'report':
        rep_dir = ROOT / 'reports' / 'stage65l_abduct_ctrl'
        req_rep = [
            rep_dir / 'stage65l_final_full_report_zh.md',
            rep_dir / 'fig_ws1_expB_preroot_zh.png',
            rep_dir / 'fig_ws2_cw_p3_schemes_zh.png',
            rep_dir / 'fig_ws3_5x_20k_abduct_zh.png',
        ]
        return all(p.exists() and p.stat().st_size > 4000 for p in req_rep)
    return True


def _save_manifest(m: dict):
    m['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
    MANIFEST_PATH_S65L.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_strict_json(m)
    txt = json.dumps(clean, indent=2, allow_nan=False) + '\n'
    tmp_p = MANIFEST_PATH_S65L.with_name(f'{MANIFEST_PATH_S65L.name}.pid{os.getpid()}.tmp')
    tmp_p.write_text(txt, encoding='utf-8')
    os.replace(tmp_p, MANIFEST_PATH_S65L)


def _pid_is_stage65l_queue(pid: Optional[int]) -> bool:
    if not _pid_alive(pid) or int(pid) == os.getpid():
        return False
    cmd_p = Path(f'/proc/{int(pid)}/cmdline')
    if not cmd_p.exists():
        return False
    try:
        raw = cmd_p.read_bytes().decode('utf-8', errors='ignore')
    except OSError:
        return False
    return 'pipeline_queue_s65l' in raw


def _acquire_queue_singleton_lock():
    """Enforce single-instance queue execution via non-blocking exclusive flock + legacy PID guard."""
    QUEUE_LOCK_PATH_S65L.parent.mkdir(parents=True, exist_ok=True)
    lf = QUEUE_LOCK_PATH_S65L.open('a+', encoding='utf-8')
    try:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        lf.close()
        raise RuntimeError(f'Another pipeline_queue_s65l instance already holds {QUEUE_LOCK_PATH_S65L}: {exc}') from exc

    # Guard against pre-lock legacy queue daemon (e.g., started before flock was introduced)
    if MANIFEST_PATH_S65L.exists():
        prev_m = _load_manifest()
        old_pid = prev_m.get('queue_pid')
        if _pid_is_stage65l_queue(old_pid):
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
            lf.close()
            raise RuntimeError(
                f'Legacy pipeline_queue_s65l process PID={old_pid} is still alive; '
                f'stop PID {old_pid} before starting a new queue instance!'
            )

    lf.seek(0)
    lf.truncate()
    lf.write(f'{os.getpid()}\n')
    lf.flush()
    return lf


def _reset_failed_jobs_in_manifest(manifest: dict, job_ids: List[str], spec_by_id: dict):
    """Safely reset ONLY explicitly specified FAILED jobs back to PENDING, archiving prior logs & attempt records.

    NEVER modifies DONE jobs or alive RUNNING jobs.
    """
    ts_tag = time.strftime('%Y%m%d_%H%M%S')
    for jid in job_ids:
        if jid not in spec_by_id or jid not in manifest.get('jobs', {}):
            raise ValueError(f'Unknown job id in --reset-failed-jobs: {jid}')
        jr = manifest['jobs'][jid]
        if jr.get('status') == 'DONE':
            print(f'[QUEUE-S65L] SKIP reset {jid}: already DONE (preserved untouched)', flush=True)
            continue
        if jr.get('status') == 'RUNNING' and _pid_alive(jr.get('pid')):
            raise RuntimeError(f'Refusing to reset RUNNING job {jid} with alive pid={jr.get("pid")}')
        if jr.get('status') != 'FAILED':
            print(f'[QUEUE-S65L] SKIP reset {jid}: current status={jr.get("status")}', flush=True)
            continue

        archived_log = None
        log_p = Path(jr['log_file'])
        if log_p.exists() and log_p.stat().st_size > 0:
            archived_log_p = log_p.with_name(f'{log_p.stem}.failed_{ts_tag}{log_p.suffix}')
            shutil.move(str(log_p), str(archived_log_p))
            archived_log = str(archived_log_p)

        prev_rec = dict(
            pid=jr.get('pid'),
            gpu_index=jr.get('gpu_index'),
            gpu_uuid=jr.get('gpu_uuid'),
            started_at=jr.get('started_at'),
            finished_at=jr.get('finished_at'),
            exit_code=jr.get('exit_code'),
            archived_log_file=archived_log,
            reset_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        )
        jr.setdefault('previous_attempts', []).append(prev_rec)
        jr['status'] = 'PENDING'
        jr['pid'] = None
        jr['gpu_index'] = None
        jr['gpu_uuid'] = None
        jr['started_at'] = None
        jr['finished_at'] = None
        jr['exit_code'] = None
        jr['gpu_start_ecc'] = None
        jr['cmd'] = None
        print(f'[QUEUE-S65L] RESET FAILED -> PENDING: {jid} (archived_log={archived_log})', flush=True)


def _pick_gpu_for_job(job: dict, gpus: List[dict], active_by_gpu: Dict[int, List[dict]]) -> Optional[tuple]:
    """Select the healthiest usable GPU with enough free VRAM & zero same-GPU train contention.
    Returns `(gpu_info, use_low_bs)` or `None`.
    """
    usable = [g for g in gpus if g['usable']]
    # Sort by free memory descending (preferring GPU with fewest active s65l jobs!)
    usable.sort(key=lambda g: (len(active_by_gpu.get(g['index'], [])), -g['mem_free_mib']))

    # Avoid packing 2 heavy 20k training jobs on a GPU with < 20 GiB free, and never >1 train per GPU unless >= 21 GiB free
    is_train = (job['kind'] == 'train')
    for g in usable:
        act_list = active_by_gpu.get(g['index'], [])
        n_train_here = sum(1 for a in act_list if a['kind'] == 'train')
        # Reserve headroom for already-launched s65l jobs that might still be ramping VRAM!
        reserved = sum(
            (9000 if a['kind'] == 'train' else 1500)
            for a in act_list
            if (time.monotonic() - float(a.get('started_mono', 0.0))) < 120.0
        )
        eff_free = g['mem_free_mib'] - reserved
        if is_train and n_train_here >= 1 and eff_free < 13000:
            continue
        if eff_free >= int(job['min_free_mib']):
            return g, False
        if is_train and 'min_free_mib_lo' in job and eff_free >= int(job['min_free_mib_lo']):
            return g, True
    return None


def _render_live_progress_md(manifest: dict):
    """Update public Chinese progress file atomically without clobbering manual sections."""
    lines = [
        '# Stage 65l 公开执行进度（`agy_abduct_control_20261226`）',
        '',
        f'- **更新时间**：`{manifest.get("updated_at")}`',
        f'- **队列守护 PID**：`{manifest.get("queue_pid")}`（后台持久运行，主终端退出不影响）',
        f'- **随机种子**：`{manifest.get("seed", 6501)}`',
        f'- **启动清单（Manifest）**：[launch_manifest.json](file://{MANIFEST_PATH_S65L})',
        '',
        '## 一、Codex（`gpt-6.3-astra` / `xhigh`）监督审查状态',
        '',
        '| 支线 | 精确模型与档位 | 结论 | 审查日志 |',
        '| :--- | :--- | :--- | :--- |',
    ]
    for ws in ('WS3', 'WS1', 'WS2'):
        cr = manifest.get('codex_reviews', {}).get(ws, {})
        verdict = cr.get('verdict', 'PENDING')
        model_s = cr.get('model_verified', 'gpt-6.3-astra / xhigh')
        rpath = cr.get('review_path', '')
        rlink = f'[{Path(rpath).name}](file://{rpath})' if rpath else '待生成'
        lines.append(f'| {ws} | `{model_s}` | **{verdict}** | {rlink} |')

    lines.extend([
        '',
        '## 二、GPU 健康与 ECC 巡检快照（除 8 号卡外均已核查，异常卡不强行运行）',
        '',
        '| GPU | UUID | 显存已用/空闲 (MiB) | 易失未纠正 ECC | 待重映射行 | 可用性说明 |',
        '| ---: | :--- | :--- | ---: | :--- | :--- |',
    ])
    for g in manifest.get('gpu_snapshot', []):
        st = '可用' if g.get('usable') else f'跳过（`{g.get("skip_reason")}`）'
        lines.append(
            f'| {g["index"]} | `{g["uuid"]}` | {g["mem_used_mib"]} / {g["mem_free_mib"]} | '
            f'{g["ecc_uncorr_volatile"]} | {g["remapped_rows_pending"]} | {st} |'
        )

    lines.extend([
        '',
        '## 三、三支线作业实时状态',
        '',
        '| 作业 ID | 支线 | 状态 | GPU | PID | 启动/完成时间 | 预期产物 |',
        '| :--- | :--- | :--- | :--- | :--- | :--- | :--- |',
    ])
    for jid, jr in manifest.get('jobs', {}).items():
        gpu_s = f'GPU {jr["gpu_index"]}' if jr.get('gpu_index') is not None else '-'
        pid_s = str(jr.get('pid') or '-')
        ts_s = jr.get('finished_at') or jr.get('started_at') or '-'
        art = jr.get('expected_artifact', '')
        art_s = f'`{Path(art).name}`' if art else '-'
        lines.append(f'| `{jid}` | {jr.get("workstream")} | **{jr.get("status")}** | {gpu_s} | `{pid_s}` | `{ts_s}` | {art_s} |')

    lines.append('')
    content = '\n'.join(lines) + '\n'
    # Mirror to NFS results directory first so progress is always preserved even if /home runs tight
    nfs_prog = RES_S65L / 'progress_live_s65l.md'
    nfs_tmp = nfs_prog.with_name(f'{nfs_prog.name}.pid{os.getpid()}.tmp')
    nfs_tmp.write_text(content, encoding='utf-8')
    os.replace(nfs_tmp, nfs_prog)
    try:
        tmp_p = PROGRESS_MD_PATH_S65L.with_name(f'{PROGRESS_MD_PATH_S65L.name}.pid{os.getpid()}.tmp')
        tmp_p.write_text(content, encoding='utf-8')
        os.replace(tmp_p, PROGRESS_MD_PATH_S65L)
    except OSError as exc:
        print(f'[QUEUE-S65L] WARN failed writing {PROGRESS_MD_PATH_S65L}: {exc} (mirrored at {nfs_prog})', flush=True)


def run_queue_loop(
    seed: int = 6501,
    poll_sec: int = 20,
    allowed_gates: Optional[List[str]] = None,
    reset_failed_jobs: Optional[List[str]] = None,
):
    RES_S65L.mkdir(parents=True, exist_ok=True)
    LOG_DIR_S65L.mkdir(parents=True, exist_ok=True)
    lock_fh = _acquire_queue_singleton_lock()
    job_specs = _build_default_jobs_s65l(seed=seed)
    spec_by_id = {j['id']: j for j in job_specs}

    try:
        manifest = _load_manifest()
        manifest['queue_pid'] = os.getpid()
        manifest['seed'] = int(seed)
        for j in job_specs:
            if j['id'] not in manifest['jobs']:
                manifest['jobs'][j['id']] = dict(
                    id=j['id'],
                    workstream=j['workstream'],
                    kind=j['kind'],
                    status='PENDING',
                    gpu_index=None,
                    gpu_uuid=None,
                    pid=None,
                    started_at=None,
                    finished_at=None,
                    log_file=j['log_file'],
                    expected_artifact=j['expected_artifact'],
                )
        if reset_failed_jobs:
            _reset_failed_jobs_in_manifest(manifest, list(reset_failed_jobs), spec_by_id)
        _save_manifest(manifest)

        procs: Dict[str, subprocess.Popen] = {}
        started_mono: Dict[str, float] = {}

        while True:
            manifest = _load_manifest()
            manifest['queue_pid'] = os.getpid()
            gpus = query_all_gpus_s65l()
            manifest['gpu_snapshot'] = gpus

            # 1. Reconcile running / completed jobs (NEVER auto-promote FAILED jobs based on file presence!)
            active_by_gpu: Dict[int, List[dict]] = {}
            for j in job_specs:
                jid = j['id']
                jr = manifest['jobs'][jid]
                if jr['status'] in ('DONE', 'FAILED'):
                    continue
                art_valid = _artifact_is_valid(j, seed=seed)
                if art_valid and jid not in procs and not _pid_alive(jr.get('pid')):
                    jr['status'] = 'DONE'
                    jr['finished_at'] = jr.get('finished_at') or time.strftime('%Y-%m-%d %H:%M:%S +08')
                    continue

                if jid in procs:
                    rc = procs[jid].poll()
                    if rc is not None:
                        procs.pop(jid)
                        if rc == 0 and _artifact_is_valid(j, seed=seed):
                            jr['status'] = 'DONE'
                            jr['exit_code'] = 0
                            jr['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                            print(f'[QUEUE-S65L] DONE {jid} (rc=0)', flush=True)
                        else:
                            jr['status'] = 'FAILED'
                            jr['exit_code'] = int(rc)
                            jr['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                            print(f'[QUEUE-S65L] FAILED {jid} (rc={rc}, art_valid={_artifact_is_valid(j, seed=seed)})', flush=True)
                    else:
                        gidx = jr.get('gpu_index')
                        if gidx is not None:
                            active_by_gpu.setdefault(gidx, []).append(
                                dict(id=jid, kind=j['kind'], started_mono=started_mono.get(jid, 0.0))
                            )
                elif jr['status'] == 'RUNNING':
                    if _pid_alive(jr.get('pid')):
                        gidx = jr.get('gpu_index')
                        if gidx is not None:
                            active_by_gpu.setdefault(gidx, []).append(
                                dict(id=jid, kind=j['kind'], started_mono=started_mono.get(jid, 0.0))
                            )
                    else:
                        if art_valid:
                            jr['status'] = 'DONE'
                            jr['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                        else:
                            jr['status'] = 'PENDING'
                            jr['pid'] = None

            # 2. Launch ready jobs whose Codex gate is PASS and dependencies are DONE
            codex_reviews = manifest.get('codex_reviews', {})
            for j in sorted(job_specs, key=lambda x: x['priority']):
                jid = j['id']
                jr = manifest['jobs'][jid]
                if jr['status'] != 'PENDING':
                    continue
                gate = j['codex_gate']
                if allowed_gates is not None and gate not in allowed_gates:
                    continue
                if codex_reviews.get(gate, {}).get('verdict') != 'PASS':
                    continue
                if not all(manifest['jobs'][dep]['status'] == 'DONE' for dep in j['depends_on']):
                    continue

                cmd = list(j['cmd_template'])
                if j['kind'] == 'report':
                    g_sel = None
                    use_lo = False
                else:
                    choice = _pick_gpu_for_job(j, gpus, active_by_gpu)
                    if choice is None:
                        continue
                    g_sel, use_lo = choice
                    if j['kind'] == 'train':
                        bs = j['bs_per_dom_lo'] if use_lo else j['bs_per_dom_hi']
                        ga = j['grad_accum_lo'] if use_lo else j['grad_accum_hi']
                        cmd.extend(['--bs-per-dom', str(bs), '--grad-accum', str(ga), '--gpu-uuid', g_sel['uuid']])
                    elif j['kind'] in ('ctrl_p3', 'eval', 'train_wp'):
                        if cmd[0] == 'bash':
                            cmd[2] = cmd[2].replace(
                                '--device cuda:0',
                                f'--device cuda:0 --gpu-uuid {g_sel["uuid"]}',
                            )
                        else:
                            cmd.extend(['--gpu-uuid', g_sel['uuid']])

                log_p = Path(j['log_file'])
                log_p.parent.mkdir(parents=True, exist_ok=True)
                lf = log_p.open('a', encoding='utf-8')
                p = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT),
                    env=_base_env(None if g_sel is None else g_sel['uuid']),
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                lf.close()
                procs[jid] = p
                started_mono[jid] = time.monotonic()
                jr['status'] = 'RUNNING'
                jr['pid'] = int(p.pid)
                jr['gpu_index'] = (None if g_sel is None else int(g_sel['index']))
                jr['gpu_uuid'] = (None if g_sel is None else g_sel['uuid'])
                jr['cmd'] = cmd
                jr['started_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                jr['gpu_start_ecc'] = (
                    None if g_sel is None else dict(
                        ecc_uncorr_volatile=g_sel['ecc_uncorr_volatile'],
                        ecc_uncorr_aggregate=g_sel['ecc_uncorr_aggregate'],
                        remapped_rows_pending=g_sel['remapped_rows_pending'],
                    )
                )
                if g_sel is not None:
                    active_by_gpu.setdefault(g_sel['index'], []).append(
                        dict(id=jid, kind=j['kind'], started_mono=started_mono[jid])
                    )
                    print(
                        f'[QUEUE-S65L] LAUNCH {jid} on GPU {g_sel["index"]} ({g_sel["uuid"]}) '
                        f'pid={p.pid} free={g_sel["mem_free_mib"]}MiB low_bs={use_lo}',
                        flush=True,
                    )
                else:
                    print(f'[QUEUE-S65L] LAUNCH {jid} on CPU pid={p.pid}', flush=True)

            _save_manifest(manifest)
            _render_live_progress_md(manifest)

            # Exit cleanly when all jobs are DONE/FAILED, or when nothing is RUNNING and remaining PENDING jobs are blocked on FAILED deps
            statuses = [manifest['jobs'][j['id']]['status'] for j in job_specs]
            if all(s in ('DONE', 'FAILED') for s in statuses):
                print(f'[QUEUE-S65L] ALL JOBS FINISHED: {statuses}', flush=True)
                break
            if not any(s == 'RUNNING' for s in statuses):
                def _has_failed_ancestor(jid_cur: str, seen=None) -> bool:
                    seen = set() if seen is None else seen
                    for dep_id in spec_by_id[jid_cur]['depends_on']:
                        if dep_id in seen:
                            continue
                        seen.add(dep_id)
                        if manifest['jobs'][dep_id]['status'] == 'FAILED' or _has_failed_ancestor(dep_id, seen):
                            return True
                    return False

                pending_ids = [j['id'] for j in job_specs if manifest['jobs'][j['id']]['status'] == 'PENDING']
                if pending_ids and all(_has_failed_ancestor(pid_j) for pid_j in pending_ids):
                    print(f'[QUEUE-S65L] EXITING: remaining PENDING jobs {pending_ids} blocked by FAILED upstream', flush=True)
                    break
            time.sleep(int(poll_sec))
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fh.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--poll-sec', type=int, default=20)
    ap.add_argument('--reset-failed-jobs', nargs='*', default=None)
    args = ap.parse_args()
    run_queue_loop(seed=args.seed, poll_sec=args.poll_sec, reset_failed_jobs=args.reset_failed_jobs)


if __name__ == '__main__':
    main()
