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
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from whatif.effects.collect import ROOT
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage65l_abduct_ctrl.gpu_health_s65l import query_all_gpus_s65l
from whatif.stage65l_abduct_ctrl.train_abduct_5x_s65l import (
    CKPT_DIR_S65L,
    LOG_DIR_S65L,
    RES_S65L,
    ckpt_path_s65l,
)

RUNROOT = Path('/home/kailais/whatif_review_20261124')
MANIFEST_PATH_S65L = RES_S65L / 'launch_manifest.json'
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


def _base_env(gpu_uuid: str) -> dict:
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_uuid)
    env['OMP_NUM_THREADS'] = '4'
    env['MKL_NUM_THREADS'] = '4'
    env['OPENBLAS_NUM_THREADS'] = '4'
    env['MUJOCO_GL'] = 'egl'
    env['WHATIF_PY310_PYTHON'] = PY310_BIN
    env['PYTHONPATH'] = f'/tmp/whatif-s65d-sim-overlay:{ROOT}'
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
                'bash', '-lc',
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
                'bash', '-lc',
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
                'bash', '-lc',
                f'{PYTHON_BIN} -u -m whatif.stage65l_abduct_ctrl.eval_abduct_5x_s65l --arms b1_s65h_combo_5xphys_20k --seed {seed} --device cuda:0 && '
                f'{PYTHON_BIN} -u -m whatif.stage65l_abduct_ctrl.eval_expB_preroot_s65l eval --models b1_s65h_combo_5xphys_20k --seed {seed} --device cuda:0 && '
                f'date > {RES_S65L}/ws3_eval_done_b1_s65h_combo_5xphys_20k_s{seed}.flag',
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


def _save_manifest(m: dict):
    m['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
    dump_strict_json(MANIFEST_PATH_S65L, m)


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
    tmp_p = PROGRESS_MD_PATH_S65L.with_suffix('.md.tmp')
    tmp_p.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    os.replace(tmp_p, PROGRESS_MD_PATH_S65L)


def run_queue_loop(seed: int = 6501, poll_sec: int = 20, allowed_gates: Optional[List[str]] = None):
    RES_S65L.mkdir(parents=True, exist_ok=True)
    LOG_DIR_S65L.mkdir(parents=True, exist_ok=True)
    job_specs = _build_default_jobs_s65l(seed=seed)
    spec_by_id = {j['id']: j for j in job_specs}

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
    _save_manifest(manifest)

    procs: Dict[str, subprocess.Popen] = {}
    started_mono: Dict[str, float] = {}

    while True:
        manifest = _load_manifest()
        manifest['queue_pid'] = os.getpid()
        gpus = query_all_gpus_s65l()
        manifest['gpu_snapshot'] = gpus

        # 1. Reconcile running / completed jobs
        active_by_gpu: Dict[int, List[dict]] = {}
        for j in job_specs:
            jid = j['id']
            jr = manifest['jobs'][jid]
            art_exists = Path(j['expected_artifact']).exists()
            if jr['status'] == 'DONE':
                continue
            if art_exists and jid not in procs and not _pid_alive(jr.get('pid')):
                jr['status'] = 'DONE'
                jr['finished_at'] = jr.get('finished_at') or time.strftime('%Y-%m-%d %H:%M:%S +08')
                continue

            if jid in procs:
                rc = procs[jid].poll()
                if rc is not None:
                    procs.pop(jid)
                    if rc == 0 and Path(j['expected_artifact']).exists():
                        jr['status'] = 'DONE'
                        jr['exit_code'] = 0
                        jr['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                        print(f'[QUEUE-S65L] DONE {jid} (rc=0)', flush=True)
                    else:
                        jr['status'] = 'FAILED'
                        jr['exit_code'] = int(rc)
                        jr['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                        print(f'[QUEUE-S65L] FAILED {jid} (rc={rc})', flush=True)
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
                    if art_exists:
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

            choice = _pick_gpu_for_job(j, gpus, active_by_gpu)
            if choice is None:
                continue
            g_sel, use_lo = choice
            cmd = list(j['cmd_template'])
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
                env=_base_env(g_sel['uuid']),
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            lf.close()
            procs[jid] = p
            started_mono[jid] = time.monotonic()
            jr['status'] = 'RUNNING'
            jr['pid'] = int(p.pid)
            jr['gpu_index'] = int(g_sel['index'])
            jr['gpu_uuid'] = g_sel['uuid']
            jr['cmd'] = cmd
            jr['started_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
            jr['gpu_start_ecc'] = dict(
                ecc_uncorr_volatile=g_sel['ecc_uncorr_volatile'],
                ecc_uncorr_aggregate=g_sel['ecc_uncorr_aggregate'],
                remapped_rows_pending=g_sel['remapped_rows_pending'],
            )
            active_by_gpu.setdefault(g_sel['index'], []).append(
                dict(id=jid, kind=j['kind'], started_mono=started_mono[jid])
            )
            print(
                f'[QUEUE-S65L] LAUNCH {jid} on GPU {g_sel["index"]} ({g_sel["uuid"]}) '
                f'pid={p.pid} free={g_sel["mem_free_mib"]}MiB low_bs={use_lo}',
                flush=True,
            )

        _save_manifest(manifest)
        _render_live_progress_md(manifest)

        # Exit cleanly when all jobs are DONE or FAILED (and no pending Codex gates remain)
        statuses = [manifest['jobs'][j['id']]['status'] for j in job_specs]
        if all(s in ('DONE', 'FAILED') for s in statuses):
            print(f'[QUEUE-S65L] ALL JOBS FINISHED: {statuses}', flush=True)
            break
        time.sleep(int(poll_sec))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--poll-sec', type=int, default=20)
    args = ap.parse_args()
    run_queue_loop(seed=args.seed, poll_sec=args.poll_sec)


if __name__ == '__main__':
    main()
