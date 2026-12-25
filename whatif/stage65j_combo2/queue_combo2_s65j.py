"""Stage 65j Combo 2: Polite GPU-Coordinated Detached Background Queue (`queue_combo2_s65j.py`).

Safety & Coordination Guarantees:
  1. Strictly allows user-authorized GPUs `{0, 5, 6}` — GPUs `{2, 4, 8}` are permanently forbidden!
     Prefers GPU `5` (explicitly authorized by user on 2026-12-25) when healthy (`ecc_uncorr_volatile == 0`,
     `remapped_rows.pending != 'Yes'`, `remapped_rows.failure != 'Yes'`), free VRAM >= `min_free_mib`,
     and zero competing `whatif` trainers are on that card.
  2. Never terminates other users' jobs or restarts active Stage 65f/65g/65i trainings.
  3. Runs under module path `whatif.stage65j_combo2.combo2_b1_s65j` (containing `'whatif.stage65'`), so
     Stage 65g's running queue automatically yields our active GPU and avoids double occupation.
  4. Records runtime GPU ECC telemetry at every probe, launch, periodic sync, and finish for traceability.
  5. Automatically chains: 5,000-step training -> full 6-arm FP32 evaluation -> Chinese plots & report +
     runroot `_progress.json/.md` & `_answer.md` sync -> safe isolated GitHub commit & push!
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from whatif.effects.collect import ROOT
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage65j_combo2.combo2_b1_s65j import (
    LOG_DIR_S65J,
    RES_S65J,
    VARIANT_NAME_S65J,
    ckpt_path_combo2_s65j,
    query_gpu_ecc_snapshot,
)
from whatif.stage65j_combo2.report_and_plot_s65j import generate_report_and_sync_s65j

PYTHON_BIN = '/tmp/whatif-s65-venv/bin/python'

ALLOWED_GPU_UUIDS = {
    0: 'GPU-6df20086-cca1-dced-616d-455161fbe4f3',
    5: 'GPU-7f3d7620-e87d-6784-603e-20fef856e737',
    6: 'GPU-ba67fc32-b2d5-504b-7df3-db1bae99d3a0',
}
FORBIDDEN_GPUS = (2, 4, 8)
TRAIN_CONFLICT_TOKENS = (
    'train_scale_phys_s65g',
    'b1_ablations_s65f',
    'combo_b1_s65h',
    'combo2_b1_s65j',
    'aligned_baselines_fix_s65i',
    'train_and_eval_s65',
    'canonical_baselines_s65e',
    'train_and_eval_s63',
)


def _read_cmdline(pid: int) -> str:
    try:
        return Path(f'/proc/{int(pid)}/cmdline').read_bytes().replace(b'\x00', b' ').decode('utf-8', errors='ignore')
    except Exception:
        return ''


def _stage65g_claimed_gpus() -> set:
    claimed = set()
    p = ROOT / 'results/stage65g/queue_state_s65g.json'
    if p.exists():
        try:
            st = json.loads(p.read_text(encoding='utf-8'))
            for j in st.get('jobs', []):
                if j.get('status') == 'running' and j.get('gpu') is not None:
                    pid = j.get('pid')
                    if pid and Path(f'/proc/{int(pid)}').exists():
                        claimed.add(int(j['gpu']))
        except Exception:
            pass
    return claimed


def probe_allowed_gpus_s65j() -> dict:
    """Inspect user-authorized GPUs `{0, 5, 6}` with full volatile+aggregate ECC & active process audit."""
    gpu_info = {}
    out = subprocess.check_output(
        [
            'nvidia-smi',
            '--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu,'
            'ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total,'
            'ecc.errors.corrected.aggregate.total,ecc.errors.uncorrected.aggregate.total,'
            'remapped_rows.uncorrectable,remapped_rows.pending,remapped_rows.failure',
            '--format=csv,noheader,nounits',
        ],
        text=True,
    )
    uuid_to_idx = {}
    s65g_claimed = _stage65g_claimed_gpus()
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(',')]
        idx = int(parts[0])
        if idx not in ALLOWED_GPU_UUIDS:
            continue
        uuid = parts[1]
        def _si(pos):
            try:
                return int(parts[pos]) if len(parts) > pos else 0
            except ValueError:
                return 0
        ecc_cv, ecc_uv = _si(5), _si(6)
        ecc_ca, ecc_ua = _si(7), _si(8)
        rm_u = _si(9)
        rm_p = parts[10] if len(parts) > 10 else 'No'
        rm_f = parts[11] if len(parts) > 11 else 'No'
        uuid_to_idx[uuid] = idx
        gpu_info[idx] = dict(
            index=idx,
            uuid=uuid,
            mem_used_mib=int(parts[2]),
            mem_free_mib=int(parts[3]),
            util_pct=int(parts[4]),
            ecc_corr_volatile=ecc_cv,
            ecc_uncorr_volatile=ecc_uv,
            ecc_corr_aggregate=ecc_ca,
            ecc_uncorr_aggregate=ecc_ua,
            remapped_rows_uncorrectable=rm_u,
            remapped_rows_pending=rm_p,
            remapped_rows_failure=rm_f,
            ecc_healthy=(ecc_uv == 0 and rm_p != 'Yes' and rm_f != 'Yes'),
            stage65g_training_claimed=(idx in s65g_claimed),
            whatif_train_pids=[],
            whatif_eval_pids=[],
            all_pids=[],
        )

    apps = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'],
        text=True,
    )
    for line in apps.strip().splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(',')]
        uuid, pid = parts[0], int(parts[1])
        if uuid not in uuid_to_idx:
            continue
        idx = uuid_to_idx[uuid]
        cmd = _read_cmdline(pid)
        gpu_info[idx]['all_pids'].append(pid)
        if any(tok in cmd for tok in TRAIN_CONFLICT_TOKENS):
            gpu_info[idx]['whatif_train_pids'].append(dict(pid=pid, cmd=cmd[:160]))
        elif 'whatif.stage65' in cmd or 'whatif/stage65' in cmd:
            gpu_info[idx]['whatif_eval_pids'].append(dict(pid=pid, cmd=cmd[:160]))
    return gpu_info


def safe_git_push_s65j(commit_msg: str, include_gpu_policy: bool = False) -> dict:
    """Stage ONLY isolated `stage65j_combo2` code/JSON/plots/report (and optionally synced GPU5 policy files), commit & push."""
    paths_to_add = [
        'whatif/stage65j_combo2',
        'reports/stage65j_combo2',
        'results/stage65j_combo2/verify_combo2_s65j.json',
        'results/stage65j_combo2/eval_6arm_combo2_s65j.json',
        'results/stage65j_combo2/train_progress_s65j.json',
        'results/stage65j_combo2/train_provenance_s65j.json',
        'results/stage65j_combo2/queue_state_s65j.json',
    ]
    if include_gpu_policy:
        paths_to_add.extend([
            'AGENTS.md',
            'whatif/stage65g/gpu_queue_s65g.py',
            'results/stage65g/gpu_policy_s65g.json',
        ])
    existing = [p for p in paths_to_add if (ROOT / p).exists()]
    res = dict(ok=False, committed=False, pushed=False, message=commit_msg, note='')
    if not existing:
        res['note'] = 'no_files_to_add'
        return res
    try:
        subprocess.run(['git', 'add', '--'] + existing, cwd=str(ROOT), check=True, capture_output=True, text=True)
        diff = subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=str(ROOT))
        if diff.returncode == 0:
            res['ok'] = True
            res['note'] = 'nothing_new_to_commit'
            return res
        subprocess.run(['git', 'commit', '-m', commit_msg], cwd=str(ROOT), check=True, capture_output=True, text=True)
        res['committed'] = True
        p1 = subprocess.run(['git', 'push', 'origin', 'main'], cwd=str(ROOT), capture_output=True, text=True)
        if p1.returncode != 0:
            subprocess.run(['git', 'pull', '--rebase', 'origin', 'main'], cwd=str(ROOT), check=True, capture_output=True, text=True)
            subprocess.run(['git', 'push', 'origin', 'main'], cwd=str(ROOT), check=True, capture_output=True, text=True)
        head = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=str(ROOT), text=True).strip()
        res['ok'] = True
        res['pushed'] = True
        res['commit_sha'] = head
    except Exception as e:
        res['note'] = repr(e)
    return res


def run_queue_s65j(seed: int = 6501, poll_sec: int = 30, min_free_mib: int = 9500, prefer_gpu: int = 5, auto_push: bool = True):
    RES_S65J.mkdir(parents=True, exist_ok=True)
    LOG_DIR_S65J.mkdir(parents=True, exist_ok=True)
    lock_p = RES_S65J / 'queue_combo2.lock'
    state_p = RES_S65J / 'queue_state_s65j.json'

    if lock_p.exists():
        old_pid = int(lock_p.read_text().strip() or '0')
        if old_pid > 0 and Path(f'/proc/{old_pid}').exists():
            print(f'[QUEUE-S65J] Already running under PID {old_pid}', flush=True)
            return
    lock_p.write_text(str(os.getpid()))

    state = dict(
        daemon_pid=os.getpid(),
        variant=VARIANT_NAME_S65J,
        seed=int(seed),
        allowed_gpus=list(ALLOWED_GPU_UUIDS.keys()),
        forbidden_gpus=list(FORBIDDEN_GPUS),
        prefer_gpu=int(prefer_gpu),
        quarantined_gpus=[],
        min_free_mib=int(min_free_mib),
        status='waiting_for_gpu',
        active_gpu=None,
        train_pid=None,
        attempts=0,
        gpu5_ecc_snapshot=query_gpu_ecc_snapshot(gpu_idx=5),
        started_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        updated_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        events=[],
    )

    def _save():
        state['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
        state['gpu5_ecc_snapshot'] = query_gpu_ecc_snapshot(gpu_idx=5)
        dump_strict_json(state_p, state)

    def _safe_sync():
        try:
            generate_report_and_sync_s65j(queue_state=state)
        except Exception as e:
            print(f'[QUEUE-S65J] Non-fatal report sync warning: {e!r}', flush=True)

    # Check if an existing training process is already running
    existing_train_pid = None
    existing_gpu = None
    if state_p.exists():
        try:
            prev = json.loads(state_p.read_text(encoding='utf-8'))
            p_pid = prev.get('train_pid')
            if p_pid and Path(f'/proc/{int(p_pid)}').exists() and 'combo2_b1_s65j' in _read_cmdline(int(p_pid)):
                existing_train_pid = int(p_pid)
                existing_gpu = prev.get('active_gpu')
                state['attempts'] = int(prev.get('attempts', 1))
                state['events'] = list(prev.get('events', []))
                state['events'].append(f'{time.strftime("%F %T")} ATTACH existing train PID={existing_train_pid} on GPU {existing_gpu}')
                state['status'] = 'training'
                state['active_gpu'] = existing_gpu
                state['train_pid'] = existing_train_pid
        except Exception:
            pass

    _save()
    print(
        f'[QUEUE-S65J] Started PID={os.getpid()} | allowed GPUs={list(ALLOWED_GPU_UUIDS.keys())} '
        f'| prefer_gpu={prefer_gpu} | min_free_mib={min_free_mib} | attached_pid={existing_train_pid}',
        flush=True,
    )

    try:
        ckpt_p = ckpt_path_combo2_s65j(seed=seed)
        quarantined = set()
        train_log = LOG_DIR_S65J / f'train_{VARIANT_NAME_S65J}_s{seed}.log'

        if existing_train_pid is not None:
            print(f'[QUEUE-S65J] Monitoring attached live train PID={existing_train_pid} on GPU {existing_gpu}...', flush=True)
            last_sync = 0.0
            while Path(f'/proc/{existing_train_pid}').exists():
                if time.monotonic() - last_sync >= 120.0:
                    _save()
                    _safe_sync()
                    last_sync = time.monotonic()
                time.sleep(15)
            state['train_pid'] = None
            state['events'].append(f'{time.strftime("%F %T")} ATTACHED_PID_EXITED PID={existing_train_pid}')
            _save()

        while True:
            if ckpt_p.exists():
                import torch
                ck_check = torch.load(ckpt_p, map_location='cpu', weights_only=False)
                if int(ck_check.get('actual_optimizer_updates', -1)) == 5000:
                    print(f'[QUEUE-S65J] Verified completed checkpoint: {ckpt_p}', flush=True)
                    break

            gpus = probe_allowed_gpus_s65j()
            chosen = None
            candidates = []
            for g_idx, gi in gpus.items():
                if g_idx in quarantined:
                    continue
                if not gi['ecc_healthy']:
                    quarantined.add(g_idx)
                    state['quarantined_gpus'] = sorted(quarantined)
                    state['events'].append(
                        f'{time.strftime("%F %T")} QUARANTINE GPU {g_idx} (vol_uncorr={gi["ecc_uncorr_volatile"]}, pending={gi["remapped_rows_pending"]})'
                    )
                    _save()
                    continue
                if gi['stage65g_training_claimed'] or len(gi['whatif_train_pids']) > 0:
                    continue
                if gi['mem_free_mib'] < int(min_free_mib):
                    continue
                # Score: prefer `prefer_gpu` (GPU 5), then zero whatif evals, then largest free VRAM
                candidates.append((
                    0 if int(g_idx) == int(prefer_gpu) else 1,
                    0 if len(gi['whatif_eval_pids']) == 0 else 1,
                    -gi['mem_free_mib'],
                    g_idx,
                    gi,
                ))

            if candidates:
                candidates.sort()
                _, _, _, chosen, chosen_info = candidates[0]

            if chosen is None:
                state['status'] = 'waiting_for_gpu'
                state['active_gpu'] = None
                state['train_pid'] = None
                _save()
                _safe_sync()
                print(
                    f'[QUEUE-S65J] Waiting for authorized GPU in {{0,5,6}} (min_free={min_free_mib} MiB, no whatif trainer): '
                    + ', '.join(
                        f'GPU{g}:free={gi["mem_free_mib"]}MiB/tr={len(gi["whatif_train_pids"])}/ev={len(gi["whatif_eval_pids"])}/ecc_vol={gi["ecc_uncorr_volatile"]}'
                        for g, gi in sorted(gpus.items())
                    ),
                    flush=True,
                )
                time.sleep(max(10, int(poll_sec)))
                continue

            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = ALLOWED_GPU_UUIDS[chosen]
            env['OMP_NUM_THREADS'] = '4'
            env['MKL_NUM_THREADS'] = '4'
            env['PYTHONPATH'] = str(ROOT)
            cmd = [
                PYTHON_BIN, '-u', '-m', 'whatif.stage65j_combo2.combo2_b1_s65j', 'train',
                '--steps', '5000', '--bs-per-dom', '4', '--grad-accum', '4',
                '--seed', str(seed), '--device', 'cuda:0',
            ]
            state['attempts'] += 1
            state['status'] = 'training'
            state['active_gpu'] = int(chosen)
            state['events'].append(
                f'{time.strftime("%F %T")} LAUNCH train on GPU {chosen} '
                f'(free={chosen_info["mem_free_mib"]}MiB, ecc_vol={chosen_info["ecc_uncorr_volatile"]}, ecc_agg={chosen_info["ecc_uncorr_aggregate"]})'
            )
            lfp = train_log.open('ab', buffering=0)
            proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL, stdout=lfp, stderr=lfp, start_new_session=True)
            state['train_pid'] = int(proc.pid)
            _save()
            _safe_sync()
            print(f'[QUEUE-S65J] LAUNCH train PID={proc.pid} on GPU {chosen} (free={chosen_info["mem_free_mib"]} MiB)', flush=True)

            last_sync = time.monotonic()
            while True:
                rc = proc.poll()
                if rc is not None:
                    break
                if time.monotonic() - last_sync >= 120.0:
                    _save()
                    _safe_sync()
                    last_sync = time.monotonic()
                time.sleep(15)
            lfp.close()

            if rc == 0:
                state['events'].append(f'{time.strftime("%F %T")} TRAIN_DONE on GPU {chosen} rc=0')
                state['train_pid'] = None
                _save()
                print(f'[QUEUE-S65J] Training exited rc=0 on GPU {chosen}!', flush=True)
                break
            else:
                tail = train_log.read_text(encoding='utf-8', errors='ignore')[-4000:] if train_log.exists() else ''
                if 'CUDA_ERROR_ECC_UNCORRECTABLE' in tail or 'cudaErrorECCUncorrectable' in tail:
                    quarantined.add(int(chosen))
                    state['quarantined_gpus'] = sorted(quarantined)
                    state['events'].append(f'{time.strftime("%F %T")} ECC_ERROR on GPU {chosen}; quarantined & requeuing')
                    print(f'[QUEUE-S65J] ECC error on GPU {chosen}; quarantined!', flush=True)
                elif 'OutOfMemoryError' in tail or 'CUDA out of memory' in tail:
                    state['events'].append(f'{time.strftime("%F %T")} OOM on GPU {chosen}; waiting & retrying')
                    print(f'[QUEUE-S65J] OOM on GPU {chosen}; waiting before retry...', flush=True)
                else:
                    state['status'] = 'failed'
                    state['events'].append(f'{time.strftime("%F %T")} TRAIN_FAILED rc={rc} on GPU {chosen}')
                    _save()
                    _safe_sync()
                    raise RuntimeError(f'Training failed with rc={rc}; see {train_log}')
                state['active_gpu'] = None
                state['train_pid'] = None
                _save()
                time.sleep(60)

        # Step 2: Run full 6-arm FP32 evaluation (combo2 + ensure l4 + reused 4 arms)
        state['status'] = 'evaluating'
        _save()
        eval_log = LOG_DIR_S65J / f'eval_6arm_s{seed}.log'
        eval_gpu = state.get('active_gpu')
        ev_env = os.environ.copy()
        ev_env['OMP_NUM_THREADS'] = '8'
        ev_env['MKL_NUM_THREADS'] = '8'
        ev_env['PYTHONPATH'] = str(ROOT)
        if eval_gpu is not None and eval_gpu in ALLOWED_GPU_UUIDS and eval_gpu not in quarantined:
            ev_env['CUDA_VISIBLE_DEVICES'] = ALLOWED_GPU_UUIDS[eval_gpu]
            ev_dev = 'cuda:0'
        else:
            ev_env['CUDA_VISIBLE_DEVICES'] = ''
            ev_dev = 'cpu'

        print(f'[QUEUE-S65J] Running full 6-arm FP32 evaluation on {ev_dev} (gpu={eval_gpu})...', flush=True)
        with eval_log.open('ab', buffering=0) as efp:
            ev_rc = subprocess.run(
                [PYTHON_BIN, '-u', '-m', 'whatif.stage65j_combo2.eval_combo2_6arm_s65j',
                 '--seed', str(seed), '--device', ev_dev],
                cwd=str(ROOT), env=ev_env, stdin=subprocess.DEVNULL, stdout=efp, stderr=efp,
            ).returncode
        if ev_rc != 0 and ev_dev != 'cpu':
            print(f'[QUEUE-S65J] GPU eval rc={ev_rc}; falling back to CPU eval...', flush=True)
            ev_env['CUDA_VISIBLE_DEVICES'] = ''
            with eval_log.open('ab', buffering=0) as efp:
                ev_rc = subprocess.run(
                    [PYTHON_BIN, '-u', '-m', 'whatif.stage65j_combo2.eval_combo2_6arm_s65j',
                     '--seed', str(seed), '--device', 'cpu'],
                    cwd=str(ROOT), env=ev_env, stdin=subprocess.DEVNULL, stdout=efp, stderr=efp,
                ).returncode
        if ev_rc != 0:
            raise RuntimeError(f'6-arm evaluation failed rc={ev_rc}; see {eval_log}')

        state['status'] = 'completed'
        state['active_gpu'] = None
        state['train_pid'] = None
        state['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
        state['events'].append(f'{time.strftime("%F %T")} EVAL_6ARM_DONE & REPORT_SYNC')
        _save()

        # Step 3: Regenerate final Chinese plots, report, and runroot progress/answer
        generate_report_and_sync_s65j(queue_state=state)

        # Step 4: Safe GitHub commit & push
        if auto_push:
            push_res = safe_git_push_s65j(
                'stage65j_combo2(final): complete b1_no_dom_emb_hdrop_l4_true4loss 5k training, 6-arm FP32 eval, Chinese plots & report'
            )
            state['final_git_push'] = push_res
            _save()
            print(f'[QUEUE-S65J] Git push result: {push_res}', flush=True)

        print('[QUEUE-S65J] ALL DONE cleanly!', flush=True)
    finally:
        if lock_p.exists() and lock_p.read_text().strip() == str(os.getpid()):
            lock_p.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['probe', 'status', 'run', 'daemon'])
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--poll-sec', type=int, default=30)
    ap.add_argument('--min-free-mib', type=int, default=9500)
    ap.add_argument('--prefer-gpu', type=int, default=5)
    ap.add_argument('--no-auto-push', action='store_true')
    args = ap.parse_args()

    if args.action == 'probe':
        print(json.dumps(probe_allowed_gpus_s65j(), indent=2))
    elif args.action == 'status':
        sp = RES_S65J / 'queue_state_s65j.json'
        print(sp.read_text(encoding='utf-8') if sp.exists() else '{"status":"not_initialized"}')
    elif args.action == 'daemon':
        RES_S65J.mkdir(parents=True, exist_ok=True)
        LOG_DIR_S65J.mkdir(parents=True, exist_ok=True)
        log_p = LOG_DIR_S65J / 'queue_runner_s65j.log'
        cmd = [
            PYTHON_BIN, '-u', '-m', 'whatif.stage65j_combo2.queue_combo2_s65j', 'run',
            '--seed', str(args.seed), '--poll-sec', str(args.poll_sec),
            '--min-free-mib', str(args.min_free_mib), '--prefer-gpu', str(args.prefer_gpu),
        ]
        if args.no_auto_push:
            cmd.append('--no-auto-push')
        with log_p.open('ab', buffering=0) as fp:
            p = subprocess.Popen(
                cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=fp, stderr=fp, start_new_session=True,
            )
        print(json.dumps({'daemon_pid': p.pid, 'log': str(log_p)}))
    else:
        run_queue_s65j(
            seed=args.seed, poll_sec=args.poll_sec, min_free_mib=args.min_free_mib,
            prefer_gpu=args.prefer_gpu, auto_push=(not args.no_auto_push),
        )


if __name__ == '__main__':
    main()
