"""Detached Multi-GPU Sharded Control Evaluation Queue for Stage 65i Fixed Baselines (Seed 6501).

Coordinates ALL 5 fixed arms across P1 (50ep), P2 (48ev; both prospective & eq6_hindsight for CF-JEPA),
and P3 (32ep frozen_wm_swap) using allowed GPUs `{0, 6, 5}` (strictly forbidding `{2, 4, 8}`).
Zero interference with PID 500548 or active Stage 65f / 65g jobs.
Logs full GPU 5 ECC telemetry at start, every shard sync, and end (fail-closed on active ECC errors).
Automatically merges completed shards atomically via `merge_control_shards_s65i` and syncs progress
to `/home/kailais/whatif_review_20261124/agy_alignment_finish_20261226_progress.{md,json}`.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from whatif.effects.collect import ROOT
from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage65i_audit_ctrl.aligned_baselines_fix_s65i import RES_S65I_FIX
from whatif.stage65i_audit_ctrl.eval_aligned_baselines_s65i import (
    CTRL_DIR_S65I,
    FIVE_ARMS_S65I,
    METRICS_DIR_S65I,
    _domain_list_tag_s65i,
    dump_strict_json_atomic_s65i,
    merge_control_shards_s65i,
    query_gpu_ecc_snapshot_s65i,
)

LOGS_DIR = RES_S65I_FIX / 'logs'
STATE_FILE = LOGS_DIR / 'ctrl_queue_state_s65i.json'
RUNROOT = Path('/home/kailais/whatif_review_20261124')
PROG_MD = RUNROOT / 'agy_alignment_finish_20261226_progress.md'
PROG_JSON = RUNROOT / 'agy_alignment_finish_20261226_progress.json'

PY_BIN = '/tmp/whatif-s65-venv/bin/python'
SIM_PYTHONPATH = f'/tmp/whatif-s65d-sim-overlay:{ROOT}'

# Allowed GPU pool ordered by preference (0-ECC GPU 0 & 6 first, then user-authorized GPU 5 with strict ECC guard)
GPU_POOL = [
    dict(id=0, uuid='GPU-6df20086-cca1-dced-616d-455161fbe4f3', max_slots=3, min_free_mib=4000),
    dict(id=6, uuid='GPU-ba67fc32-b2d5-504b-7df3-db1bae99d3a0', max_slots=3, min_free_mib=4000),
    dict(id=5, uuid='GPU-7f3d7620-e87d-6784-603e-20fef856e737', max_slots=2, min_free_mib=4000),
]

P12_SHARDS = [
    ('gA', ['fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double']),
    ('gB', ['pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2']),
]

# LPT-ordered P3 shards (heaviest domains first to eliminate tail stragglers!)
P3_SHARDS = [
    ('p3e', ['cw_stacking2']),
    ('p3d', ['cw_pushing', 'cw_picking']),
    ('p3c', ['pusht']),
    ('p3b', ['ogbench_double']),
    ('p3a', ['fetch_push', 'fetch_slide', 'ogbench_single']),
]


def _now_sg() -> str:
    return datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S +08')


def build_task_plan(seed: int = 6501) -> Tuple[List[dict], List[dict]]:
    """Build deterministic list of all 49 shards + 17 canonical 8-domain merge targets."""
    shards = []
    groups = []

    # 1. P1 (5 arms x 2 shards = 10 shards)
    for v in FIVE_ARMS_S65I:
        g_id = f'p1__{v}'
        g_paths = []
        for stag, doms in P12_SHARDS:
            dtag = _domain_list_tag_s65i(doms)
            out_p = CTRL_DIR_S65I / f'p1_aligned_{v}_{stag}_ep50_{dtag}_s{seed}.json'
            g_paths.append(str(out_p))
            shards.append(dict(
                job_id=f'p1_{v}_{stag}',
                group_id=g_id,
                protocol='P1',
                variant=v,
                cf_mode=None,
                shard_tag=stag,
                domains=doms,
                out_path=str(out_p),
                cmd=[
                    PY_BIN, '-u', '-m', 'whatif.stage65i_audit_ctrl.eval_aligned_baselines_s65i',
                    'p1', '--variant', v, '--seed', str(seed), '--n-episodes', '50',
                    '--shard-tag', stag, '--device', 'cuda:0', '--domains', *doms,
                ],
            ))
        groups.append(dict(
            group_id=g_id,
            protocol='P1',
            variant=v,
            cf_mode=None,
            shard_paths=g_paths,
            merged_path=str(CTRL_DIR_S65I / f'p1_aligned_{v}_merged_all8_ep50_s{seed}.json'),
        ))

    # 2. P2 (3 JEPA + 2 CF x 2 modes = 7 runs x 2 shards = 14 shards)
    p2_specs = []
    for v in FIVE_ARMS_S65I:
        if v.startswith('cf_'):
            p2_specs.append((v, 'prospective'))
            p2_specs.append((v, 'eq6_hindsight'))
        else:
            p2_specs.append((v, 'prospective'))

    for v, cm in p2_specs:
        is_cf = v.startswith('cf_')
        mode_sfx = f'__{cm}' if is_cf else ''
        g_id = f'p2__{v}{mode_sfx}'
        g_paths = []
        for stag, doms in P12_SHARDS:
            dtag = _domain_list_tag_s65i(doms)
            out_p = CTRL_DIR_S65I / f'p2_aligned_{v}{mode_sfx}_{stag}_ev48_{dtag}_s{seed}.json'
            g_paths.append(str(out_p))
            shards.append(dict(
                job_id=f'p2_{v}{mode_sfx}_{stag}',
                group_id=g_id,
                protocol='P2',
                variant=v,
                cf_mode=(cm if is_cf else 'jepa_factual'),
                shard_tag=stag,
                domains=doms,
                out_path=str(out_p),
                cmd=[
                    PY_BIN, '-u', '-m', 'whatif.stage65i_audit_ctrl.eval_aligned_baselines_s65i',
                    'p2', '--variant', v, '--cf-mode', cm, '--seed', str(seed), '--n-events', '48',
                    '--shard-tag', stag, '--device', 'cuda:0', '--domains', *doms,
                ],
            ))
        groups.append(dict(
            group_id=g_id,
            protocol='P2',
            variant=v,
            cf_mode=(cm if is_cf else 'jepa_factual'),
            shard_paths=g_paths,
            merged_path=str(CTRL_DIR_S65I / f'p2_aligned_{v}{mode_sfx}_merged_all8_ev48_s{seed}.json'),
        ))

    # 3. P3 frozen_wm_swap (5 arms x 5 LPT shards = 25 shards; ordered LPT across arms!)
    p3_group_map = {}
    for v in FIVE_ARMS_S65I:
        g_id = f'p3__{v}'
        p3_group_map[v] = dict(
            group_id=g_id,
            protocol='P3',
            variant=v,
            cf_mode=None,
            shard_paths=[],
            merged_path=str(CTRL_DIR_S65I / f'p3_aligned_{v}_merged_all8_n32_s{seed}.json'),
        )
    # Interleave heaviest P3 shards across all 5 arms first so heavy domains run in parallel!
    for stag, doms in P3_SHARDS:
        dtag = _domain_list_tag_s65i(doms)
        for v in FIVE_ARMS_S65I:
            out_p = CTRL_DIR_S65I / f'p3_aligned_{v}_{stag}_n32_{dtag}_s{seed}.json'
            p3_group_map[v]['shard_paths'].append(str(out_p))
            shards.append(dict(
                job_id=f'p3_{v}_{stag}',
                group_id=f'p3__{v}',
                protocol='P3',
                variant=v,
                cf_mode=None,
                shard_tag=stag,
                domains=doms,
                out_path=str(out_p),
                cmd=[
                    PY_BIN, '-u', '-m', 'whatif.stage65i_audit_ctrl.eval_aligned_baselines_s65i',
                    'p3', '--variant', v, '--seed', str(seed), '--n-eval', '32',
                    '--shard-tag', stag, '--device', 'cuda:0', '--domains', *doms,
                ],
            ))
    for v in FIVE_ARMS_S65I:
        groups.append(p3_group_map[v])

    return shards, groups


def _is_valid_json_file(p: str) -> bool:
    fp = Path(p)
    if not fp.exists() or fp.stat().st_size < 100:
        return False
    try:
        d = json.loads(fp.read_text(encoding='utf-8'))
        return isinstance(d, dict) and 'summary' in d and 'per_domain' in d
    except Exception:
        return False


def _sync_progress_files(state: dict, shards: List[dict], groups: List[dict], ecc_snap: Optional[dict]):
    """Write live state + runroot progress.md & progress.json atomically."""
    dump_strict_json_atomic_s65i(STATE_FILE, state)

    done_s = sum(1 for s in shards if _is_valid_json_file(s['out_path']))
    tot_s = len(shards)
    done_g = sum(1 for g in groups if _is_valid_json_file(g['merged_path']))
    tot_g = len(groups)
    done_p1 = sum(1 for g in groups if g['protocol'] == 'P1' and _is_valid_json_file(g['merged_path']))
    done_p2 = sum(1 for g in groups if g['protocol'] == 'P2' and _is_valid_json_file(g['merged_path']))
    done_p3 = sum(1 for g in groups if g['protocol'] == 'P3' and _is_valid_json_file(g['merged_path']))

    running_list = [
        f'{jid}@GPU{info["gpu_id"]}(pid={info["pid"]})'
        for jid, info in sorted(state.get('running', {}).items())
    ]
    failed_list = sorted(state.get('failed', {}).keys())

    # Update runroot progress JSON
    try:
        cur_p = json.loads(PROG_JSON.read_text(encoding='utf-8')) if PROG_JSON.exists() else {}
    except Exception:
        cur_p = {}
    cur_p.update(dict(
        task_id='agy_alignment_finish_20261226',
        stage='stage65i_baseline_alignment_eval',
        status=('ctrl_queue_completed' if (done_g == tot_g and not failed_list) else ('ctrl_queue_error' if failed_list else 'in_progress')),
        phase='phase4_p1_p2_p3_control_eval_queue',
        seed=6501,
        updated_at=_now_sg(),
        allowed_gpus=[0, 5, 6],
        forbidden_gpus=[2, 4, 8],
        gpu5_user_authorized=True,
        no_claude_policy=True,
        queue_pid=os.getpid(),
        gpu_ecc_latest=ecc_snap,
        gpu5_ecc_history_count=len(state.get('gpu5_ecc_log', [])),
        ctrl_queue_progress=dict(
            shards_done=done_s,
            shards_total=tot_s,
            merged_groups_done=done_g,
            merged_groups_total=tot_g,
            p1_merged=f'{done_p1}/5',
            p2_merged=f'{done_p2}/7',
            p3_merged=f'{done_p3}/5',
            running=running_list,
            failed=failed_list,
        ),
        eval_progress=dict(
            selftest_v2_and_adapter='done',
            codex_v2_supervision='done',
            offline_pred_contact_mid_calib='done',
            p1_control_5arms=('done' if done_p1 == 5 else 'in_progress'),
            p2_control_5arms=('done' if done_p2 == 7 else ('in_progress' if done_p1 > 0 or done_p2 > 0 else 'pending')),
            p3_control_5arms=('done' if done_p3 == 5 else ('in_progress' if done_p3 > 0 or any(j.startswith('p3_') for j in state.get('running', {})) else 'pending')),
            plots_report_github='pending',
        ),
    ))
    PROG_JSON.write_text(json.dumps(cur_p, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    gpu5_str = '未获取'
    if ecc_snap and 'gpus' in ecc_snap and 'gpu5' in ecc_snap['gpus']:
        g5 = ecc_snap['gpus']['gpu5']
        gpu5_str = (
            f'volatile(corr/uncorr)={g5["ecc_corr_volatile"]}/{g5["ecc_uncorr_volatile"]}, '
            f'aggregate={g5["ecc_corr_aggregate"]}/{g5["ecc_uncorr_aggregate"]}, '
            f'remapped_uncorr={g5["remapped_rows_uncorrectable"]}, pending={g5["remapped_rows_pending"]}, '
            f'free_vram={g5["mem_free_mib"]} MiB'
        )

    md_lines = [
        '# Stage 65i 基线对齐修复评测与监督收尾公开进度（`agy_alignment_finish_20261226`）',
        '',
        f'- **更新时间**：`{_now_sg()}`',
        f'- **当前阶段**：`阶段 4 / 6 — 五臂统一口径 P1 / P2 / P3 后台分离控制长评测（队列 PID {os.getpid()}）`',
        f'- **队列完成度**：分片 `{done_s}/{tot_s}`，8 域原子合并 `{done_g}/{tot_g}`（P1 `{done_p1}/5` ｜ P2 `{done_p2}/7` ｜ P3 `{done_p3}/5`）',
        f'- **当前在跑任务**：`{", ".join(running_list) if running_list else "无"}`',
        f'- **失败任务**：`{", ".join(failed_list) if failed_list else "无"}`',
        f'- **GPU 5 运行时 ECC 溯源**：`{gpu5_str}`（允许 `{{0,5,6}}`，永久禁用 `{{2,4,8}}`，零干扰 PID 500548 及 Stage 65f/65g）',
        '- **已完成离线五臂实测**：`results/stage65i_audit_ctrl/baseline_fixes/metrics/unified_offline_contact_eval_s65i_s6501.json`',
        '  - `fork_s2_shared_fixed`: H1/H5 `PosEff = -66.42% / -3.61%`（较旧版 `-735.02%` 暴涨 `+668.60 pp`）',
        '  - `fork_h1_pairmix`: H1/H5 `PosEff = -52.81% / -1.82%`（较旧版 `+682.21 pp`，`AnySw = -4.15%`）',
        '  - `lewm_shared_fixed`: H1/H5 `PosEff = -204.49% / -7.08%`，`ProxEO H1 = 51.19% / 77.90%`',
        '  - `cf_shared_balanced_5k`: H1/H5 `PosEff = -17.02% / -11.03% (prosp) / -8.08% (eq6)`，干净 `Disp = +11.33% / +24.86% (eq6)`，`AnySw = +7.99%`',
        '  - `cf_official_k1_20k`: H1/H5 `PosEff = -28.95% / -5.83% (prosp) / -5.25% (eq6)`（较旧 20k `+15.50 / +6.13 pp`），`AnySw = +13.68%`，干净 H5 `Disp = +27.53% / +28.87%`',
        '- **Codex `gpt-6.3-astra xhigh` 只读监督状态**：v2 复审（`01a2ae84`）+ v3 整改复审（`01a2ae94`）+ 最终两项边缘防护（缺失键拒合并、GPU 5 非数值 `N/A` 失败关闭）均已闭合通过自测。',
        '',
        '## 已完成合并的 8 域控制结果',
    ]
    for g in groups:
        if _is_valid_json_file(g['merged_path']):
            d = json.loads(Path(g['merged_path']).read_text(encoding='utf-8'))
            sm = d['summary']
            if g['protocol'] == 'P1':
                md_lines.append(
                    f'- `P1 {g["variant"]}`: Early=`{sm["early_stop_subgoal_success"]*100:.2f}%`, Strict=`{sm["strict_final_subgoal_success"]*100:.2f}%`, FinRed=`{sm["final_dist_reduction_pct"]:+.2f}%`'
                )
            elif g['protocol'] == 'P2':
                md_lines.append(
                    f'- `P2 {g["variant"]} ({g["cf_mode"]})`: 1S=`{sm["oneshot_complete"]*100:.2f}%`, NT=`{sm["oneshot_nontrivial_complete"]*100:.2f}%`, Any3=`{sm["t16_any3_all"]*100:.2f}%`, T17=`{sm["t17_complete"]*100:.2f}%`'
                )
            else:
                md_lines.append(
                    f'- `P3 {g["variant"]}`: Fin=`{sm["official_final_success_rate"]*100:.2f}%`, Any=`{sm["official_substep_any_success_rate"]*100:.2f}%`, Nat=`{sm["official_native_primary_score"]*100:.2f}%`'
                )
    PROG_MD.write_text('\n'.join(md_lines) + '\n', encoding='utf-8')


def run_queue(seed: int = 6501, poll_sec: int = 15, max_retries: int = 2):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    CTRL_DIR_S65I.mkdir(parents=True, exist_ok=True)
    shards, groups = build_task_plan(seed=seed)
    shard_by_id = {s['job_id']: s for s in shards}

    ecc_init = query_gpu_ecc_snapshot_s65i(None)
    state = dict(
        started_at=_now_sg(),
        pid=os.getpid(),
        seed=int(seed),
        running={},
        completed=[],
        failed={},
        retries={},
        merged=[],
        gpu5_ecc_log=[ecc_init['gpus']['gpu5']],
        gpu5_paused=False,
    )
    active_procs: Dict[str, dict] = {}
    print(f'[{_now_sg()}] START Stage 65i control queue: {len(shards)} shards -> {len(groups)} merged 8-dom JSONs', flush=True)
    _sync_progress_files(state, shards, groups, ecc_init)

    while True:
        # 1. Poll running children
        finished_ids = []
        for jid, info in list(active_procs.items()):
            rc = info['proc'].poll()
            if rc is not None:
                info['log_fh'].close()
                s = shard_by_id[jid]
                elapsed = time.monotonic() - info['t0']
                if rc == 0 and _is_valid_json_file(s['out_path']):
                    print(f'[{_now_sg()}] DONE {jid} on GPU {info["gpu_id"]} ({elapsed:.1f}s)', flush=True)
                    if jid not in state['completed']:
                        state['completed'].append(jid)
                    state['failed'].pop(jid, None)
                else:
                    n_ret = int(state['retries'].get(jid, 0)) + 1
                    state['retries'][jid] = n_ret
                    print(f'[{_now_sg()}] FAIL {jid} on GPU {info["gpu_id"]} rc={rc} retry={n_ret}/{max_retries}', flush=True)
                    if n_ret > max_retries:
                        state['failed'][jid] = dict(rc=int(rc), gpu_id=info['gpu_id'], log=info['log_path'])
                finished_ids.append(jid)
        for jid in finished_ids:
            active_procs.pop(jid, None)
            state['running'].pop(jid, None)

        # 2. Check & merge any newly completed 8-domain groups
        for g in groups:
            if _is_valid_json_file(g['merged_path']):
                if g['group_id'] not in state['merged']:
                    state['merged'].append(g['group_id'])
                continue
            if all(_is_valid_json_file(p) for p in g['shard_paths']):
                try:
                    merge_control_shards_s65i([Path(p) for p in g['shard_paths']], Path(g['merged_path']))
                    state['merged'].append(g['group_id'])
                    print(f'[{_now_sg()}] MERGED {g["group_id"]} -> {Path(g["merged_path"]).name}', flush=True)
                except Exception as exc:
                    print(f'[{_now_sg()}] MERGE ERROR {g["group_id"]}: {exc}', flush=True)
                    state['failed'][f'merge_{g["group_id"]}'] = dict(error=str(exc))

        # 3. Query live GPU 0/5/6 VRAM & fail-closed ECC status
        ecc_snap = None
        gpu5_ok = True
        try:
            ecc_snap = query_gpu_ecc_snapshot_s65i(None)
            g5 = ecc_snap['gpus']['gpu5']
            if not state['gpu5_ecc_log'] or state['gpu5_ecc_log'][-1]['timestamp'][:16] != g5['timestamp'][:16]:
                state['gpu5_ecc_log'].append(g5)
        except Exception as exc:
            print(f'[{_now_sg()}] ECC GUARD ALERT: {exc} — pausing GPU 5 scheduling!', flush=True)
            gpu5_ok = False
            state['gpu5_paused'] = True
            # Still query 0 and 6 independently
            try:
                g0 = query_gpu_ecc_snapshot_s65i(0)
                g6 = query_gpu_ecc_snapshot_s65i(6)
                ecc_snap = dict(timestamp=_now_sg(), gpus=dict(gpu0=g0, gpu6=g6))
            except Exception as exc2:
                print(f'[{_now_sg()}] GPU 0/6 ECC query error: {exc2}', flush=True)

        # 4. Launch pending shards onto available GPU slots respecting VRAM headroom
        pending = [
            s for s in shards
            if (not _is_valid_json_file(s['out_path']))
            and (s['job_id'] not in active_procs)
            and (s['job_id'] not in state['failed'])
        ]

        if pending and ecc_snap and 'gpus' in ecc_snap:
            for gcfg in GPU_POOL:
                gid = gcfg['id']
                if gid == 5 and (not gpu5_ok or state['gpu5_paused']):
                    continue
                gkey = f'gpu{gid}'
                if gkey not in ecc_snap['gpus']:
                    continue
                cur_slots = sum(1 for info in active_procs.values() if info['gpu_id'] == gid)
                free_mib = int(ecc_snap['gpus'][gkey]['mem_free_mib'])
                # Reserve 1200 MiB per newly launched worker during this tick so we never overshoot free VRAM
                avail_free = free_mib
                while pending and cur_slots < gcfg['max_slots'] and avail_free >= gcfg['min_free_mib']:
                    s = pending.pop(0)
                    env = os.environ.copy()
                    env['CUDA_VISIBLE_DEVICES'] = gcfg['uuid']
                    env['PYTHONPATH'] = SIM_PYTHONPATH
                    env['OMP_NUM_THREADS'] = '4'
                    env['MKL_NUM_THREADS'] = '4'
                    env['MUJOCO_GL'] = 'egl'
                    env['WHATIF_PY310_PYTHON'] = '/tmp/whatif-py310-venv/bin/python'
                    env['SDL_VIDEODRIVER'] = 'dummy'
                    log_p = LOGS_DIR / f'shard_{s["job_id"]}.log'
                    lf = open(log_p, 'w', encoding='utf-8')
                    proc = subprocess.Popen(
                        s['cmd'], cwd=str(ROOT), env=env,
                        stdout=lf, stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    active_procs[s['job_id']] = dict(
                        proc=proc, gpu_id=gid, gpu_uuid=gcfg['uuid'],
                        t0=time.monotonic(), log_fh=lf, log_path=str(log_p),
                    )
                    state['running'][s['job_id']] = dict(
                        pid=proc.pid, gpu_id=gid, started_at=_now_sg(), log_path=str(log_p),
                    )
                    print(f'[{_now_sg()}] LAUNCH {s["job_id"]} on GPU {gid} (free={avail_free}MiB, pid={proc.pid})', flush=True)
                    cur_slots += 1
                    avail_free -= 1500

        _sync_progress_files(state, shards, groups, ecc_snap)

        # 5. Exit condition: no active processes and no eligible pending shards
        if not active_procs and not pending:
            break
        time.sleep(max(5, int(poll_sec)))

    ecc_end = query_gpu_ecc_snapshot_s65i(None)
    state['finished_at'] = _now_sg()
    state['ecc_end'] = ecc_end
    state['gpu5_ecc_log'].append(ecc_end['gpus']['gpu5'])
    _sync_progress_files(state, shards, groups, ecc_end)
    n_fail = len(state['failed'])
    print(f'[{_now_sg()}] FINISHED Stage 65i control queue: merged={len(state["merged"])}/{len(groups)}, failed={n_fail}', flush=True)
    if n_fail > 0:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--poll-sec', type=int, default=15)
    ap.add_argument('--max-retries', type=int, default=2)
    args = ap.parse_args()
    run_queue(seed=args.seed, poll_sec=args.poll_sec, max_retries=args.max_retries)


if __name__ == '__main__':
    main()
