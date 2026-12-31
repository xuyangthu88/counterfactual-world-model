"""Stage 65o Persistent Detached Multi-GPU + CPU Dependency DAG Orchestrator (`pipeline_queue_s65o.py`).

Survives AGY & SSH disconnects via `setsid` (`start_new_session=True`) and automatically executes the entire
Stage 65o 87-job DAG end-to-end (data collection, WM training/eval, P1/P2/P3 control, 4 staged Chinese reports &
verified GitHub pushes) with:
  - Strict live all-GPU ECC health policy (`gpu_health_s65o.py`, NO static GPU-8 ban; active ECC-fault cards
    2/5/8 skipped dynamically; never kills other users' or other projects' processes).
  - Strict Codex `gpt-6.3-astra / xhigh` cryptographic gate verification (`G_P2`, `G_DATA`, `G_WM`, `G_CTRL`)
    bound to exact live source SHA-256 and verification JSONs.
  - Singleton `fcntl` lock, atomic queue state persistence, crash/preemption recovery (resuming WM training and
    P3 online control from `.resume.pt` checkpoints with full optimizer/EMA/RNG/step integrity), deep artifact
    validation, and live Chinese progress reporting to `PROGRESS_MD_PATH_S65O`.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from whatif.effects.collect import ROOT
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage65o_t4_ablate_sd_ctrl import (
    CKPT_DIR_S65O,
    CODEX_DIR_S65O,
    CTRL_SHARD_DIR_S65O,
    CTRL_TARGET_DOMAINS_S65O,
    CW_DOMAINS_S65O,
    DATA_S65O,
    LOG_DIR_S65O,
    MANIFEST_PATH_S65O,
    PROGRESS_MD_PATH_S65O,
    RES_S65O,
    SINGLE_DOMAINS_S65O,
    T4_HIST6_CKPT_S65M,
    TOTAL_SD196K_ROOTS_PER_DOM,
)
from whatif.stage65o_t4_ablate_sd_ctrl.gpu_health_s65o import (
    ecc_trace_valid_s65o,
    query_all_gpus_s65o,
)

PYTHON_BIN = '/tmp/whatif-s65-venv/bin/python'
PY310_BIN = '/tmp/whatif-py310-venv/bin/python'
QUEUE_LOCK_PATH_S65O = RES_S65O / 'pipeline_queue_s65o.lock'
STATE_PATH_S65O = RES_S65O / 'queue_state_s65o.json'
CODEX_GATES_PATH_S65O = CODEX_DIR_S65O / 'codex_gates_s65o.json'

GATE_SOURCE_FILES_S65O = {
    'G_P2': [
        'whatif/stage65o_t4_ablate_sd_ctrl/__init__.py',
        'whatif/stage65o_t4_ablate_sd_ctrl/gpu_health_s65o.py',
        'whatif/stage65o_t4_ablate_sd_ctrl/p2_ablate_s65o.py',
    ],
    'G_DATA': [
        'whatif/stage65o_t4_ablate_sd_ctrl/__init__.py',
        'whatif/stage65o_t4_ablate_sd_ctrl/py310_worker_s65o.py',
        'whatif/stage65o_t4_ablate_sd_ctrl/collect_sd196k_s65o.py',
    ],
    'G_WM': [
        'whatif/stage65o_t4_ablate_sd_ctrl/__init__.py',
        'whatif/stage65o_t4_ablate_sd_ctrl/gpu_health_s65o.py',
        'whatif/stage65o_t4_ablate_sd_ctrl/train_wm_s65o.py',
        'whatif/stage65o_t4_ablate_sd_ctrl/eval_wm_s65o.py',
    ],
    'G_CTRL': [
        'whatif/stage65o_t4_ablate_sd_ctrl/__init__.py',
        'whatif/stage65o_t4_ablate_sd_ctrl/gpu_health_s65o.py',
        'whatif/stage65o_t4_ablate_sd_ctrl/ctrl_s65o.py',
    ],
}

GATE_VERIFY_FILES_S65O = {
    'G_P2': 'results/stage65o_t4_ablate_sd_ctrl/verify_p2_s65o.json',
    'G_DATA': 'results/stage65o_t4_ablate_sd_ctrl/verify_data_s65o.json',
    'G_WM': 'results/stage65o_t4_ablate_sd_ctrl/verify_wm_s65o.json',
    'G_CTRL': 'results/stage65o_t4_ablate_sd_ctrl/verify_ctrl_s65o.json',
}


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for ch in iter(lambda: f.read(1024 * 1024), b''):
            h.update(ch)
    return h.hexdigest()


def _atomic_write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.pid{os.getpid()}.tmp')
    dump_strict_json(tmp, obj)
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.pid{os.getpid()}.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)


def _base_env(gpu_uuid: Optional[str], omp_threads: int = 4, job_token: Optional[str] = None) -> dict:
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = '' if gpu_uuid is None else str(gpu_uuid)
    env['OMP_NUM_THREADS'] = str(omp_threads)
    env['MKL_NUM_THREADS'] = str(omp_threads)
    env['OPENBLAS_NUM_THREADS'] = str(omp_threads)
    env['MUJOCO_GL'] = 'egl'
    env['WHATIF_PY310_PYTHON'] = PY310_BIN
    env['PYTHONPATH'] = f'/tmp/whatif-s65d-sim-overlay:{ROOT}'
    env['TMPDIR'] = '/tmp'
    if job_token:
        env['S65O_JOB_TOKEN'] = str(job_token)
    mpl_dir = Path('/tmp/mplconfig_kailais')
    mpl_dir.mkdir(parents=True, exist_ok=True)
    env['MPLCONFIGDIR'] = str(mpl_dir)
    return env


def _pid_alive_with_token(pid: Optional[int], token: Optional[str]) -> bool:
    if pid is None or int(pid) <= 0:
        return False
    try:
        os.kill(int(pid), 0)
        stat_txt = Path(f'/proc/{int(pid)}/stat').read_text(encoding='utf-8', errors='ignore')
        rp = stat_txt.rfind(')')
        if rp != -1 and stat_txt[rp + 2:].split()[0] == 'Z':
            return False
        if token:
            raw_env = Path(f'/proc/{int(pid)}/environ').read_bytes()
            if f'S65O_JOB_TOKEN={token}'.encode('utf-8') not in raw_env.split(b'\x00'):
                return False
        return True
    except OSError:
        return False


def _tail_log_line(log_path: str) -> str:
    p = Path(log_path)
    if not p.exists():
        return ''
    try:
        lines = [ln.strip() for ln in p.read_text(encoding='utf-8', errors='ignore').splitlines() if ln.strip()]
        return lines[-1][:160] if lines else ''
    except Exception:
        return ''


def _load_codex_gates() -> dict:
    if not CODEX_GATES_PATH_S65O.exists():
        return {}
    try:
        return json.loads(CODEX_GATES_PATH_S65O.read_text(encoding='utf-8'))
    except Exception:
        return {}


def _gate_passed(gates: dict, gate_spec) -> bool:
    if not gate_spec:
        return True
    gnames = [gate_spec] if isinstance(gate_spec, str) else list(gate_spec)
    for gn in gnames:
        g = gates.get(gn, {})
        if (
            str(g.get('verdict', '')).upper() != 'PASS'
            or str(g.get('actual_model', '')) != 'gpt-6.3-astra'
            or str(g.get('actual_effort', '')) != 'xhigh'
        ):
            return False
        approved = g.get('source_sha256', {})
        for rel in GATE_SOURCE_FILES_S65O.get(gn, []):
            fp = ROOT / rel
            if not fp.exists() or approved.get(rel) != _sha256_file(fp):
                return False
        vp = ROOT / GATE_VERIFY_FILES_S65O[gn]
        if not vp.exists():
            return False
        if g.get('verify_json_sha256') and g.get('verify_json_sha256') != _sha256_file(vp):
            return False
    return True


def build_dag_jobs_s65o() -> List[dict]:
    jobs: List[dict] = []

    def _add(jid, kind, cmd, artifact, deps=None, gate=None, gpu_req=1, min_vram=4000, priority=30, exclusive=False):
        jobs.append(dict(
            id=jid,
            kind=kind,
            cmd=cmd,
            artifact=str(artifact),
            deps=list(deps or []),
            gate=gate,
            gpu_req=int(gpu_req),
            min_vram_mib=int(min_vram),
            priority=int(priority),
            exclusive_gpu=bool(exclusive),
        ))

    # --- STAGE 1: P2 Zero-Retrain 6 Arms (Theme 1 & Theme 2) ---
    p2_arms = [
        'p2_old_k005_l001',
        'p2_aligned_k000_l002',
        'p2_no_anchor_k000_l002',
        'p2_no_rolling_k000_l002',
        'p2_no_anchor_no_rolling_k000_l002',
        'p2_no_anchor_no_rolling_l001',
    ]
    p2_ids = []
    for pa in p2_arms:
        jid = f'S1_{pa}'
        p2_ids.append(jid)
        out_p = RES_S65O / f'ctrl_{pa}_ev48_d8_s6501.json'
        _add(
            jid, 'p2',
            [PYTHON_BIN, '-u', '-m', 'whatif.stage65o_t4_ablate_sd_ctrl.p2_ablate_s65o',
             '--mode', 'run', '--arm', pa, '--n-events', '48', '--seed', '6501',
             '--device', 'cuda:0', '--gpu-uuid', '{GPU_UUID}', '--out', str(out_p)],
            out_p, deps=[], gate='G_P2', gpu_req=1, min_vram=3800, priority=10,
        )
    _add(
        'REPORT_stage1_p2', 'report',
        [PYTHON_BIN, '-u', '-m', 'whatif.stage65o_t4_ablate_sd_ctrl.report_and_push_s65o', '--stage', 'stage1_p2', '--push'],
        RES_S65O / 'report_stage1_p2_pushed.json',
        deps=p2_ids, gate='G_P2', gpu_req=0, min_vram=0, priority=5,
    )

    # --- STAGE 2: Theme 3 T4_hist6 4-Switch Leave-One-Out + Unified Anchor ---
    t3_arms = [
        's65o_t4_anchor_all4_20k',
        's65o_t4_no_graph_hist_20k',
        's65o_t4_no_actor_hist_20k',
        's65o_t4_no_substep_seq_20k',
        's65o_t4_no_abduct_loss_20k',
    ]
    t3_eval_ids = []
    for an in t3_arms:
        tr_id = f'S2_train_{an}'
        ev_id = f'S2_eval_{an}'
        t3_eval_ids.append(ev_id)
        ck_p = CKPT_DIR_S65O / f'wm_s65o_{an}_s6501.pt'
        ev_p = RES_S65O / f'eval_wm_{an}_s6501.json'
        _add(
            tr_id, 'train_wm',
            [PYTHON_BIN, '-u', '-m', 'whatif.stage65o_t4_ablate_sd_ctrl.train_wm_s65o',
             '--mode', 'train', '--arm', an, '--seed', '6501', '--device', 'cuda:0', '--gpu-uuid', '{GPU_UUID}'],
            ck_p, deps=[], gate='G_WM', gpu_req=1, min_vram=6500, priority=18, exclusive=True,
        )
        _add(
            ev_id, 'eval_wm',
            [PYTHON_BIN, '-u', '-m', 'whatif.stage65o_t4_ablate_sd_ctrl.eval_wm_s65o',
             '--arm', an, '--seed', '6501', '--device', 'cuda:0', '--gpu-uuid', '{GPU_UUID}', '--out', str(ev_p)],
            ev_p, deps=[tr_id], gate='G_WM', gpu_req=1, min_vram=3800, priority=12,
        )
    _add(
        'REPORT_stage2_t4_ablate', 'report',
        [PYTHON_BIN, '-u', '-m', 'whatif.stage65o_t4_ablate_sd_ctrl.report_and_push_s65o', '--stage', 'stage2_t4_ablate', '--push'],
        RES_S65O / 'report_stage2_t4_ablate_pushed.json',
        deps=t3_eval_ids, gate='G_WM', gpu_req=0, min_vram=0, priority=5,
    )

    # --- STAGE 3: Theme 4 Single-Domain 196k Official Data + WMs + P1/P2/P3 (CW 9D) ---
    s3_deps = []
    # Run uniform Stage 65o `C0_orig_p3_9d` across ALL 5 target domains (including fetch_slide & pusht!)
    # so C0, G2, and single-domain P3 share the EXACT same isolated Stage 65o offline initializer (zero init confounding)!
    c0_all5_ids = []
    for dom in CTRL_TARGET_DOMAINS_S65O:
        jid = f'S3_ctrl_C0_orig_p3_9d_t4_{dom}'
        c0_all5_ids.append(jid)
        s3_deps.append(jid)
        out_p = CTRL_SHARD_DIR_S65O / f'p3_C0_orig_p3_9d_t4_hist6_{dom}_on20000_n32_s6501.json'
        _add(
            jid, 'ctrl_p3',
            [PYTHON_BIN, '-u', '-m', 'whatif.stage65o_t4_ablate_sd_ctrl.ctrl_s65o',
             '--mode', 'p3', '--arm', 'C0_orig_p3_9d', '--domain', dom,
             '--ckpt', str(T4_HIST6_CKPT_S65M), '--wm-label', 't4_hist6',
             '--online-steps', '20000', '--n-eval', '32', '--seed', '6501',
             '--device', 'cuda:0', '--gpu-uuid', '{GPU_UUID}', '--out', str(out_p)],
            out_p, deps=[], gate='G_CTRL', gpu_req=1, min_vram=3800, priority=22,
        )

    for dom in SINGLE_DOMAINS_S65O:
        d_id = f'S3_data_sd196k_{dom}'
        d_art = DATA_S65O / f'manifest_{dom}_sd196k_s65o.json'
        _add(
            d_id, 'collect_data',
            [PYTHON_BIN, '-u', '-m', 'whatif.stage65o_t4_ablate_sd_ctrl.collect_sd196k_s65o',
             '--mode', 'collect', '--domain', dom, '--workers', '16'],
            d_art, deps=[], gate='G_DATA', gpu_req=0, min_vram=0, priority=10,
        )
        wm_arm = f's65o_sd196k_{dom}_20k'
        tr_id = f'S3_train_{wm_arm}'
        ev_id = f'S3_eval_{wm_arm}'
        ck_p = CKPT_DIR_S65O / f'wm_s65o_{wm_arm}_s6501.pt'
        ev_p = RES_S65O / f'eval_wm_{wm_arm}_s6501.json'
        _add(
            tr_id, 'train_wm',
            [PYTHON_BIN, '-u', '-m', 'whatif.stage65o_t4_ablate_sd_ctrl.train_wm_s65o',
             '--mode', 'train', '--arm', wm_arm, '--seed', '6501', '--device', 'cuda:0', '--gpu-uuid', '{GPU_UUID}'],
            ck_p, deps=[d_id], gate='G_WM', gpu_req=1, min_vram=6500, priority=20, exclusive=True,
        )
        _add(
            ev_id, 'eval_wm',
            [PYTHON_BIN, '-u', '-m', 'whatif.stage65o_t4_ablate_sd_ctrl.eval_wm_s65o',
             '--arm', wm_arm, '--seed', '6501', '--device', 'cuda:0', '--gpu-uuid', '{GPU_UUID}', '--out', str(ev_p)],
            ev_p, deps=[tr_id], gate='G_WM', gpu_req=1, min_vram=3800, priority=14,
        )
        # Single-domain P1, P2, P3 (CW P3 TRUE 9D!)
        p1_id = f'S3_sd_p1_{dom}'
        p1_out = CTRL_SHARD_DIR_S65O / f'p1_sd196k_{dom}_{dom}_ep50_s6501.json'
        _add(
            p1_id, 'ctrl_p1',
            [PYTHON_BIN, '-u', '-m', 'whatif.stage65o_t4_ablate_sd_ctrl.ctrl_s65o',
             '--mode', 'sd_p1', '--domain', dom, '--ckpt', str(ck_p), '--wm-label', f'sd196k_{dom}',
             '--seed', '6501', '--device', 'cuda:0', '--gpu-uuid', '{GPU_UUID}', '--out', str(p1_out)],
            p1_out, deps=[tr_id], gate='G_CTRL', gpu_req=1, min_vram=3800, priority=24,
        )
        p2_id = f'S3_sd_p2_{dom}'
        p2_out = CTRL_SHARD_DIR_S65O / f'p2_sd196k_{dom}_{dom}_ev48_s6501.json'
        _add(
            p2_id, 'ctrl_p2',
            [PYTHON_BIN, '-u', '-m', 'whatif.stage65o_t4_ablate_sd_ctrl.ctrl_s65o',
             '--mode', 'sd_p2', '--domain', dom, '--ckpt', str(ck_p), '--wm-label', f'sd196k_{dom}',
             '--seed', '6501', '--device', 'cuda:0', '--gpu-uuid', '{GPU_UUID}', '--out', str(p2_out)],
            p2_out, deps=[tr_id], gate='G_CTRL', gpu_req=1, min_vram=3800, priority=24,
        )
        p3_id = f'S3_sd_p3_{dom}'
        p3_out = CTRL_SHARD_DIR_S65O / f'p3_C0_orig_p3_9d_sd196k_{dom}_{dom}_on20000_n32_s6501.json'
        _add(
            p3_id, 'ctrl_p3',
            [PYTHON_BIN, '-u', '-m', 'whatif.stage65o_t4_ablate_sd_ctrl.ctrl_s65o',
             '--mode', 'p3', '--arm', 'C0_orig_p3_9d', '--domain', dom,
             '--ckpt', str(ck_p), '--wm-label', f'sd196k_{dom}',
             '--online-steps', '20000', '--n-eval', '32', '--seed', '6501',
             '--device', 'cuda:0', '--gpu-uuid', '{GPU_UUID}', '--out', str(p3_out)],
            p3_out, deps=[tr_id], gate='G_CTRL', gpu_req=1, min_vram=3800, priority=25,
        )
        s3_deps.extend([ev_id, p1_id, p2_id, p3_id])

    _add(
        'REPORT_stage3_sd196k', 'report',
        [PYTHON_BIN, '-u', '-m', 'whatif.stage65o_t4_ablate_sd_ctrl.report_and_push_s65o', '--stage', 'stage3_sd196k', '--push'],
        RES_S65O / 'report_stage3_sd196k_pushed.json',
        deps=s3_deps + ['S1_p2_aligned_k000_l002'], gate=['G_DATA', 'G_WM', 'G_CTRL'], gpu_req=0, min_vram=0, priority=5,
    )

    # --- STAGE 4: Theme 5 Controller Comparison (G1 Pure CEM+TD vs G2 Phi TermHold + L0/ZOH/lam0, ALL CW 9D!) ---
    s4_ids = list(c0_all5_ids)
    # Priority: Group 2 & Group 1 baselines first (priority 28), then single-factor L0/ZOH/lam0 (priority 35)!
    for arm, prio in [
        ('G2_base', 28), ('G1_base', 28),
        ('G2_L0', 34), ('G2_zoh', 34), ('G2_lam0', 34),
        ('G1_L0', 36), ('G1_zoh', 36), ('G1_lam0', 36),
    ]:
        for dom in CTRL_TARGET_DOMAINS_S65O:
            jid = f'S4_ctrl_{arm}_{dom}'
            s4_ids.append(jid)
            out_p = CTRL_SHARD_DIR_S65O / f'p3_{arm}_t4_hist6_{dom}_on20000_n32_s6501.json'
            _add(
                jid, 'ctrl_p3',
                [PYTHON_BIN, '-u', '-m', 'whatif.stage65o_t4_ablate_sd_ctrl.ctrl_s65o',
                 '--mode', 'p3', '--arm', arm, '--domain', dom,
                 '--ckpt', str(T4_HIST6_CKPT_S65M), '--wm-label', 't4_hist6',
                 '--online-steps', '20000', '--n-eval', '32', '--seed', '6501',
                 '--device', 'cuda:0', '--gpu-uuid', '{GPU_UUID}', '--out', str(out_p)],
                out_p, deps=[], gate='G_CTRL', gpu_req=1, min_vram=3800, priority=prio,
            )

    _add(
        'REPORT_final_all', 'report',
        [PYTHON_BIN, '-u', '-m', 'whatif.stage65o_t4_ablate_sd_ctrl.report_and_push_s65o', '--stage', 'final_all', '--push'],
        RES_S65O / 'report_final_all_pushed.json',
        deps=s4_ids + ['REPORT_stage1_p2', 'REPORT_stage2_t4_ablate', 'REPORT_stage3_sd196k'],
        gate=['G_P2', 'G_DATA', 'G_WM', 'G_CTRL'], gpu_req=0, min_vram=0, priority=5,
    )
    return jobs


def _artifact_valid(job: dict) -> bool:
    p = Path(job['artifact'])
    if not p.exists() or p.stat().st_size == 0:
        return False
    kind = job['kind']
    try:
        if kind == 'train_wm':
            import torch
            ck = torch.load(p, map_location='cpu', weights_only=False)
            return (
                int(ck.get('actual_optimizer_updates', -1)) == int(ck.get('steps', 0)) == 20000
                and ecc_trace_valid_s65o(ck.get('ecc_trace'), expected_final_uuid=ck.get('gpu_ref'))
            )
        d = json.loads(p.read_text(encoding='utf-8'))
        if kind == 'collect_data':
            return int(d.get('total_roots', 0)) == TOTAL_SD196K_ROOTS_PER_DOM
        if kind == 'p2':
            return (
                int(d.get('protocol', {}).get('n_events', 0)) == 48
                and len(d.get('per_domain', {})) == 8
                and d.get('summary', {}).get('t16_att1_all') is not None
                and ecc_trace_valid_s65o(d.get('ecc_trace'), expected_final_uuid=d.get('protocol', {}).get('gpu_ref'))
            )
        if kind == 'eval_wm':
            hl = d.get('headline_summary', {})
            return (
                hl.get('wide_phys_id', {}).get('contact_H1_mean_ap') is not None
                and hl.get('wide_phys_id', {}).get('contact_H1_mean_auroc') is not None
                and ecc_trace_valid_s65o(d.get('ecc_trace'), expected_final_uuid=d.get('gpu_ref'))
            )
        if kind in ('ctrl_p1', 'ctrl_p2', 'ctrl_p3'):
            pr = d.get('protocol', {})
            if kind == 'ctrl_p3' and int(d.get('metrics', {}).get('online_native_steps', 0)) != 20000:
                return False
            return ecc_trace_valid_s65o(d.get('ecc_trace'), expected_final_uuid=pr.get('gpu_ref'))
        if kind == 'report':
            return bool(d.get('verified_remote_match', False))
    except Exception:
        return False
    return False


def _render_progress_md(jobs: List[dict], state: dict, gpus: List[dict], gates: dict, daemon_pid: int):
    now_s = time.strftime('%Y-%m-%d %H:%M:%S +08')
    counts = {}
    for j in jobs:
        st = state.get(j['id'], {}).get('status', 'PENDING')
        counts[st] = counts.get(st, 0) + 1
    tot = len(jobs)

    gpu_rows = []
    for g in gpus:
        st_s = '可用(健康)' if g['usable'] else f'跳过({g["skip_reason"]})'
        gpu_rows.append(
            f'| GPU {g["index"]} | `{g["uuid"]}` | `{g["mem_used_mib"]}/{g["mem_total_mib"]} MiB` (空闲 `{g["mem_free_mib"]} MiB`) | '
            f'`{g["util_pct"]}%` | `{g["ecc_uncorr_volatile"]}` / pending=`{g["remapped_rows_pending"]}` | {st_s} |'
        )

    gate_rows = []
    for gn in ('G_P2', 'G_DATA', 'G_WM', 'G_CTRL'):
        g = gates.get(gn, {})
        ok = _gate_passed(gates, gn)
        gate_rows.append(
            f'| `{gn}` | `{g.get("actual_model", "—")}` / `{g.get("actual_effort", "—")}` | '
            f'**{"PASS (已校验哈希)" if ok else g.get("verdict", "PENDING")}** | `{g.get("reviewed_at", "—")}` |'
        )

    running_rows, done_rows, pending_rows, failed_rows = [], [], [], []
    for j in jobs:
        s = state.get(j['id'], {})
        st = s.get('status', 'PENDING')
        if st == 'RUNNING':
            running_rows.append(
                f'| `{j["id"]}` | `{j["kind"]}` | PID `{s.get("pid")}` | `{s.get("gpu_label", "CPU")}` | '
                f'`{s.get("started_at", "")}` | `{_tail_log_line(s.get("log_path", ""))}` |'
            )
        elif st == 'DONE':
            done_rows.append(f'| `{j["id"]}` | `{j["kind"]}` | `{s.get("gpu_label", "CPU")}` | `{s.get("finished_at", "")}` | `{Path(j["artifact"]).name}` |')
        elif st == 'FAILED':
            failed_rows.append(f'| `{j["id"]}` | `{j["kind"]}` | retries=`{s.get("retries", 0)}` | `{s.get("last_error", "")}` |')
        else:
            pending_rows.append(j['id'])

    md = f"""# Stage 65o 实时进度日志（`agy_t4_ablate_singledomain_ctrl_20261231`）

> **更新时间**：`{now_s}` | **守护队列 PID**：`{daemon_pid}`（`setsid` 脱离会话运行）
> **任务总进度**：`DONE={counts.get("DONE", 0)}/{tot}` | `RUNNING={counts.get("RUNNING", 0)}` | `PENDING={counts.get("PENDING", 0)}` | `FAILED={counts.get("FAILED", 0)}`
> **实验矩阵清单**：[agy_t4_ablate_singledomain_ctrl_20261231_launch_manifest.json](file://{MANIFEST_PATH_S65O})

## 1. Codex（`gpt-6.3-astra` / `xhigh`）门禁状态

| 门禁 | 监督模型/档位 | 状态 | 审查时间 |
|---|---|---|---|
{chr(10).join(gate_rows)}

## 2. 实时 GPU 健康与显存快照（无历史 8 号禁令，纯实时 ECC 筛选）

| 卡号 | 物理 UUID | 显存占用 | 利用率 | 未纠正 ECC / 待重映射 | 调度状态 |
|---|---|---|---|---|---|
{chr(10).join(gpu_rows)}

## 3. 当前运行中作业（{len(running_rows)} 项）

| 作业 ID | 类型 | 真实 PID | 绑定设备 | 启动时间 | 最新日志进度 |
|---|---|---|---|---|---|
{chr(10).join(running_rows) if running_rows else '| — | 无 | — | — | — | — |'}

## 4. 失败 / 阻塞作业（{len(failed_rows)} 项）

| 作业 ID | 类型 | 重试次数 | 错误信息 |
|---|---|---|---|
{chr(10).join(failed_rows) if failed_rows else '| — | 无 | — | — |'}

## 5. 已完成验收作业（{len(done_rows)} / {tot} 项）

| 作业 ID | 类型 | 设备 | 完成时间 | 产物文件 |
|---|---|---|---|---|
{chr(10).join(done_rows) if done_rows else '| — | 暂无 | — | — | — |'}
"""
    _atomic_write_text(PROGRESS_MD_PATH_S65O, md)


def run_queue_loop(poll_sec: int = 15, max_cpu_collect: int = 2):
    RES_S65O.mkdir(parents=True, exist_ok=True)
    LOG_DIR_S65O.mkdir(parents=True, exist_ok=True)
    lock_fd = open(QUEUE_LOCK_PATH_S65O, 'w')
    try:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('[QUEUE-S65O] Another queue daemon already holds the lock. Exiting.', flush=True)
        return

    daemon_pid = os.getpid()
    jobs = build_dag_jobs_s65o()
    state: Dict[str, dict] = {}
    if STATE_PATH_S65O.exists():
        try:
            state = json.loads(STATE_PATH_S65O.read_text(encoding='utf-8'))
        except Exception:
            state = {}

    for j in jobs:
        jid = j['id']
        if jid not in state:
            state[jid] = dict(status='PENDING', retries=0)
        # Re-verify existing artifacts on boot
        if state[jid].get('status') != 'DONE' and _artifact_valid(j):
            state[jid]['status'] = 'DONE'
            state[jid]['finished_at'] = state[jid].get('finished_at') or time.strftime('%Y-%m-%d %H:%M:%S +08')
        elif state[jid].get('status') == 'RUNNING':
            if not _pid_alive_with_token(state[jid].get('pid'), state[jid].get('token')):
                if _artifact_valid(j):
                    state[jid]['status'] = 'DONE'
                    state[jid]['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                else:
                    state[jid]['status'] = 'PENDING'
                    state[jid]['pid'] = None

    print(f'[QUEUE-S65O] Daemon started PID={daemon_pid}, total_jobs={len(jobs)}', flush=True)

    while True:
        gates = _load_codex_gates()
        gpus = query_all_gpus_s65o()

        # 1. Reap finished / crashed RUNNING jobs
        for j in jobs:
            jid = j['id']
            s = state[jid]
            if s.get('status') != 'RUNNING':
                continue
            if _pid_alive_with_token(s.get('pid'), s.get('token')):
                continue
            # Process finished; verify exit sentinel & artifact
            exit_p = LOG_DIR_S65O / f'{jid}.exit.json'
            rc = None
            if exit_p.exists():
                try:
                    rc = int(json.loads(exit_p.read_text(encoding='utf-8')).get('rc', -1))
                except Exception:
                    rc = -1
            if _artifact_valid(j) and (rc in (0, None)):
                s['status'] = 'DONE'
                s['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                s['pid'] = None
                print(f'[DONE-JOB] {jid} ({s.get("gpu_label", "CPU")})', flush=True)
            else:
                s['retries'] = int(s.get('retries', 0)) + 1
                s['pid'] = None
                s['last_error'] = f'exit_rc={rc}, artifact_valid={_artifact_valid(j)}, tail={_tail_log_line(s.get("log_path", ""))}'
                if s['retries'] >= 3:
                    s['status'] = 'FAILED'
                    print(f'[FAILED-JOB] {jid}: {s["last_error"]}', flush=True)
                else:
                    s['status'] = 'PENDING'
                    print(f'[RETRY-JOB {s["retries"]}/3] {jid}: {s["last_error"]}', flush=True)

        # 2. Compute current device occupancy by OUR Stage 65o running jobs
        our_gpu_jobs: Dict[str, List[dict]] = {}
        our_cpu_collect_cnt = 0
        for j in jobs:
            s = state[j['id']]
            if s.get('status') == 'RUNNING':
                gu = s.get('gpu_uuid')
                if gu:
                    our_gpu_jobs.setdefault(gu, []).append(j)
                if j['kind'] == 'collect_data':
                    our_cpu_collect_cnt += 1

        # 3. Find runnable jobs ordered by priority
        runnable = []
        for j in jobs:
            jid = j['id']
            if state[jid].get('status') != 'PENDING':
                continue
            if not all(state.get(dep, {}).get('status') == 'DONE' for dep in j['deps']):
                continue
            if not _gate_passed(gates, j['gate']):
                continue
            runnable.append(j)
        runnable.sort(key=lambda x: (x['priority'], x['id']))

        # 4. Launch runnable jobs across CPU & healthy GPUs
        for j in runnable:
            jid = j['id']
            chosen_gpu = None
            if j['gpu_req'] == 0:
                if j['kind'] == 'collect_data' and our_cpu_collect_cnt >= int(max_cpu_collect):
                    continue
                if j['kind'] == 'collect_data':
                    our_cpu_collect_cnt += 1
            else:
                # Pick best healthy GPU with enough live free VRAM and respecting exclusive WM training!
                cands = []
                for g in gpus:
                    if not g['usable']:
                        continue
                    gu = g['uuid']
                    hosted = our_gpu_jobs.get(gu, [])
                    # Reserve VRAM accounting for any just-launched jobs on this GPU in this cycle
                    est_used_new = sum(int(h['min_vram_mib']) for h in hosted if state[h['id']].get('just_launched'))
                    eff_free = int(g['mem_free_mib']) - est_used_new
                    if eff_free < int(j['min_vram_mib']):
                        continue
                    if j['exclusive_gpu']:
                        if len(hosted) > 0:
                            continue  # Exclusive GPU for slow WM training!
                    else:
                        # Do not crowd a GPU already running an exclusive WM training job unless >= 12 GiB free
                        if any(h['exclusive_gpu'] for h in hosted) and eff_free < 12000:
                            continue
                        if len(hosted) >= 2:
                            continue
                    # Prefer GPUs with ZERO hosted Stage 65o jobs and highest free VRAM
                    cands.append((len(hosted), -eff_free, g))
                if not cands:
                    continue
                cands.sort(key=lambda x: (x[0], x[1]))
                chosen_gpu = cands[0][2]

            token = f's65o_{jid}_{int(time.time())}_{os.getpid()}'
            log_p = LOG_DIR_S65O / f'{jid}.log'
            exit_p = LOG_DIR_S65O / f'{jid}.exit.json'
            if exit_p.exists():
                exit_p.unlink(missing_ok=True)

            gu_str = chosen_gpu['uuid'] if chosen_gpu is not None else None
            gpu_lbl = f'GPU {chosen_gpu["index"]} ({chosen_gpu["uuid"][:14]})' if chosen_gpu is not None else 'CPU'
            cmd_resolved = [c.replace('{GPU_UUID}', gu_str or '') for c in j['cmd']]
            cmd_shell = ' '.join(shlex.quote(c) for c in cmd_resolved)
            wrapper_cmd = (
                f'{cmd_shell}; rc=$?; '
                f'printf \'{{"rc": %d, "ended_at": "%s"}}\' "$rc" "$(date "+%Y-%m-%d %H:%M:%S +08")" > {shlex.quote(str(exit_p))}; '
                f'exit $rc'
            )
            env = _base_env(gu_str, omp_threads=(2 if j['kind'] == 'collect_data' else 4), job_token=token)
            lf = open(log_p, 'a', encoding='utf-8')
            lf.write(f'\n=== LAUNCH {jid} at {time.strftime("%Y-%m-%d %H:%M:%S +08")} on {gpu_lbl} ===\n')
            lf.flush()
            proc = subprocess.Popen(
                ['/bin/bash', '-lc', wrapper_cmd],
                cwd=str(ROOT),
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            lf.close()
            state[jid] = dict(
                status='RUNNING',
                pid=int(proc.pid),
                token=token,
                gpu_uuid=gu_str,
                gpu_label=gpu_lbl,
                log_path=str(log_p),
                started_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
                retries=int(state[jid].get('retries', 0)),
                just_launched=True,
            )
            if gu_str:
                our_gpu_jobs.setdefault(gu_str, []).append(j)
            print(f'[LAUNCH-JOB] {jid} PID={proc.pid} on {gpu_lbl}', flush=True)

        # Clear transient `just_launched` flag before persisting
        for s in state.values():
            s.pop('just_launched', None)

        _atomic_write_json(STATE_PATH_S65O, state)
        _render_progress_md(jobs, state, gpus, gates, daemon_pid)

        all_terminal = all(state[j['id']].get('status') in ('DONE', 'FAILED') for j in jobs)
        if all_terminal:
            print('[QUEUE-S65O] ALL JOBS TERMINAL! Exiting cleanly.', flush=True)
            break

        time.sleep(int(poll_sec))


def launch_detached_daemon():
    RES_S65O.mkdir(parents=True, exist_ok=True)
    LOG_DIR_S65O.mkdir(parents=True, exist_ok=True)
    daemon_log = LOG_DIR_S65O / 'pipeline_queue_s65o_daemon.log'
    lf = open(daemon_log, 'a', encoding='utf-8')
    env = _base_env(None)
    proc = subprocess.Popen(
        [PYTHON_BIN, '-u', '-m', 'whatif.stage65o_t4_ablate_sd_ctrl.pipeline_queue_s65o', '--run-daemon'],
        cwd=str(ROOT),
        env=env,
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    lf.close()
    print(f'[DETACHED-DAEMON] Launched pipeline_queue_s65o PID={proc.pid}, log={daemon_log}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--launch-daemon', action='store_true')
    ap.add_argument('--run-daemon', action='store_true')
    ap.add_argument('--poll-sec', type=int, default=15)
    ap.add_argument('--max-cpu-collect', type=int, default=2)
    args = ap.parse_args()
    if args.launch_daemon:
        launch_detached_daemon()
    elif args.run_daemon:
        run_queue_loop(poll_sec=args.poll_sec, max_cpu_collect=args.max_cpu_collect)
    else:
        jobs = build_dag_jobs_s65o()
        print(f'Total Stage 65o DAG jobs: {len(jobs)}')
        for j in jobs:
            print(f'  [{j["priority"]:2d}] {j["id"]:38s} kind={j["kind"]:12s} gate={str(j["gate"]):18s} deps={len(j["deps"])}')


if __name__ == '__main__':
    main()
