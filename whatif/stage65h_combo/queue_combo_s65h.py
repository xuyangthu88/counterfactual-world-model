"""Stage 65h Combo: Polite GPU-Coordinated Detached Background Queue (`queue_combo_s65h.py`).

Safety & Coordination Guarantees:
  1. Strictly allows ONLY zero-ECC healthy GPUs `{0, 5, 6}` — GPUs `{2, 4, 8}` are permanently forbidden,
     AND live `ecc.errors.uncorrected.volatile.total == 0` is enforced before every launch.
  2. Reads live `nvidia-smi` compute PIDs, `/proc/<pid>/cmdline`, AND `results/stage65g/queue_state_s65g.json`
     so we NEVER share a GPU with ANY running `whatif` training job (`train_scale_phys_s65g`,
     `b1_ablations_s65f`, `combo_b1_s65h`, `train_and_eval_s65`, etc.).
  3. Enforces minimum free VRAM threshold (`min_free_mib = 9500` MiB for `bs_per_dom=4, grad_accum=4`)
     so co-resident lightweight `stage65f` eval jobs (~700 MiB) retain ample headroom and zero OOM/deadlock.
  4. Runs under module path `whatif.stage65h_combo.combo_b1_s65h` (which contains `'whatif.stage65'`), so
     Stage 65g's `gpu_queue_s65g.py` automatically detects our job and never schedules a competing trainer
     on the same card!
  5. Single-instance PID lock prevents double occupation.
  6. Automatically catches ECC errors (quarantining that GPU) or transient OOMs, waits politely for healthy
     resources, and resumes deterministically from `.resume.pt`.
  7. Upon 5,000-step training completion, automatically runs full 4-arm evaluation (`eval_combo_4arm_s65h.py`),
     regenerates plots & Chinese report (`report_and_plot_s65h.py`), syncs `runroot` `_progress.json/.md`
     & `_answer.md`, and safely commits & pushes ONLY `stage65h_combo` artifacts to GitHub!
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from whatif.effects.collect import ROOT
from whatif.stage62.official_rewards_s62 import dump_strict_json
from whatif.stage65h_combo.combo_b1_s65h import (
    LOG_DIR_S65H,
    RES_S65H,
    VARIANT_NAME_S65H,
    ckpt_path_combo_s65h,
)
from whatif.stage65h_combo.report_and_plot_s65h import generate_report_and_sync

PYTHON_BIN = '/tmp/whatif-s65-venv/bin/python'
PY310_BIN = '/tmp/whatif-py310-venv/bin/python'

ALLOWED_GPU_UUIDS = {
    0: 'GPU-6df20086-cca1-dced-616d-455161fbe4f3',
    5: 'GPU-7f3d7620-e87d-6784-603e-20fef856e737',
    6: 'GPU-ba67fc32-b2d5-504b-7df3-db1bae99d3a0',
}
FORBIDDEN_GPUS = (2, 4, 8)
TRAIN_CONFLICT_TOKENS = (
    'train_scale_phys_s65g',
    'b1_ablations_s65f train',
    'b1_ablations_s65f',
    'combo_b1_s65h',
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


def probe_allowed_gpus_s65h() -> dict:
    """Inspect ONLY allowed zero-ECC GPUs `{0, 5, 6}`."""
    gpu_info = {}
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu,ecc.errors.uncorrected.volatile.total', '--format=csv,noheader,nounits'],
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
        try:
            ecc_v = int(parts[5])
        except (IndexError, ValueError):
            ecc_v = 0
        uuid_to_idx[uuid] = idx
        gpu_info[idx] = dict(
            index=idx,
            uuid=uuid,
            mem_used_mib=int(parts[2]),
            mem_free_mib=int(parts[3]),
            util_pct=int(parts[4]),
            ecc_uncorr_volatile=ecc_v,
            ecc_healthy=(ecc_v == 0),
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


def safe_git_push_s65h(commit_msg: str) -> dict:
    """Stage ONLY isolated `stage65h_combo` code/JSON/plots/report, commit if changed, and push cleanly."""
    paths_to_add = [
        'whatif/stage65h_combo',
        'reports/stage65h_combo',
        'results/stage65h_combo/verify_combo_s65h.json',
        'results/stage65h_combo/eval_4arm_combo_s65h.json',
        'results/stage65h_combo/train_progress_s65h.json',
        'results/stage65h_combo/train_provenance_s65h.json',
        'results/stage65h_combo/queue_state_s65h.json',
    ]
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
        # Push (with one pull --rebase fallback in case stage65f/65g pushed meanwhile)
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


def run_queue_s65h(seed: int = 6501, poll_sec: int = 30, min_free_mib: int = 9500, auto_push: bool = True):
    RES_S65H.mkdir(parents=True, exist_ok=True)
    LOG_DIR_S65H.mkdir(parents=True, exist_ok=True)
    lock_p = RES_S65H / 'queue_combo.lock'
    state_p = RES_S65H / 'queue_state_s65h.json'

    if lock_p.exists():
        old_pid = int(lock_p.read_text().strip() or '0')
        if old_pid > 0 and Path(f'/proc/{old_pid}').exists():
            print(f'[QUEUE-S65H] Already running under PID {old_pid}', flush=True)
            return
    lock_p.write_text(str(os.getpid()))

    state = dict(
        daemon_pid=os.getpid(),
        variant=VARIANT_NAME_S65H,
        seed=int(seed),
        allowed_gpus=list(ALLOWED_GPU_UUIDS.keys()),
        forbidden_gpus=list(FORBIDDEN_GPUS),
        quarantined_gpus=[2],
        min_free_mib=int(min_free_mib),
        status='waiting_for_gpu',
        active_gpu=None,
        train_pid=None,
        attempts=0,
        started_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        updated_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        events=[],
    )

    def _save():
        state['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
        dump_strict_json(state_p, state)

    def _safe_sync():
        try:
            generate_report_and_sync(queue_state=state)
        except Exception as e:
            print(f'[QUEUE-S65H] Non-fatal report sync warning: {e!r}', flush=True)

    # Check if an existing training process from a previous daemon instance is already running!
    existing_train_pid = None
    existing_gpu = None
    if state_p.exists():
        try:
            prev = json.loads(state_p.read_text(encoding='utf-8'))
            p_pid = prev.get('train_pid')
            if p_pid and Path(f'/proc/{int(p_pid)}').exists() and 'combo_b1_s65h' in _read_cmdline(int(p_pid)):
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
    print(f'[QUEUE-S65H] Started PID={os.getpid()} | allowed GPUs={list(ALLOWED_GPU_UUIDS.keys())} | min_free_mib={min_free_mib} | attached_pid={existing_train_pid}', flush=True)

    try:
        # Step 1: Ensure training finishes (`actual_optimizer_updates == 5000`)
        ckpt_p = ckpt_path_combo_s65h(seed=seed)
        quarantined = {2}
        train_log = LOG_DIR_S65H / f'train_{VARIANT_NAME_S65H}_s{seed}.log'

        if existing_train_pid is not None:
            print(f'[QUEUE-S65H] Monitoring attached live train PID={existing_train_pid} on GPU {existing_gpu}...', flush=True)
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
                    print(f'[QUEUE-S65H] Verified completed checkpoint: {ckpt_p}', flush=True)
                    break

            gpus = probe_allowed_gpus_s65h()
            chosen = None
            # Prefer GPUs with zero whatif training AND highest free VRAM (among >= min_free_mib)
            candidates = []
            for g_idx, gi in gpus.items():
                if g_idx in quarantined:
                    continue
                if not gi['ecc_healthy']:
                    quarantined.add(g_idx)
                    state['quarantined_gpus'] = sorted(quarantined)
                    state['events'].append(f'{time.strftime("%F %T")} QUARANTINE GPU {g_idx} (ECC={gi["ecc_uncorr_volatile"]})')
                    _save()
                    continue
                if gi['stage65g_training_claimed'] or len(gi['whatif_train_pids']) > 0:
                    continue
                if gi['mem_free_mib'] < int(min_free_mib):
                    continue
                # Score: prefer zero whatif evals first, then largest free VRAM
                candidates.append((0 if len(gi['whatif_eval_pids']) == 0 else 1, -gi['mem_free_mib'], g_idx, gi))

            if candidates:
                candidates.sort()
                _, _, chosen, chosen_info = candidates[0]

            if chosen is None:
                state['status'] = 'waiting_for_gpu'
                state['active_gpu'] = None
                state['train_pid'] = None
                _save()
                _safe_sync()
                print(
                    f'[QUEUE-S65H] Waiting for healthy GPU in {{0,5,6}} (min_free={min_free_mib} MiB, no whatif trainer): '
                    + ', '.join(f'GPU{g}:free={gi["mem_free_mib"]}MiB/tr={len(gi["whatif_train_pids"])}/ev={len(gi["whatif_eval_pids"])}/ecc={gi["ecc_uncorr_volatile"]}' for g, gi in sorted(gpus.items())),
                    flush=True,
                )
                time.sleep(max(10, int(poll_sec)))
                continue

            # Launch training subprocess on `chosen`
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = ALLOWED_GPU_UUIDS[chosen]
            env['OMP_NUM_THREADS'] = '4'
            env['MKL_NUM_THREADS'] = '4'
            env['PYTHONPATH'] = str(ROOT)
            cmd = [
                PYTHON_BIN, '-u', '-m', 'whatif.stage65h_combo.combo_b1_s65h', 'train',
                '--steps', '5000', '--bs-per-dom', '4', '--grad-accum', '4',
                '--seed', str(seed), '--device', 'cuda:0',
            ]
            state['attempts'] += 1
            state['status'] = 'training'
            state['active_gpu'] = int(chosen)
            state['events'].append(f'{time.strftime("%F %T")} LAUNCH train on GPU {chosen} (free={chosen_info["mem_free_mib"]}MiB)')
            lfp = train_log.open('ab', buffering=0)
            proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL, stdout=lfp, stderr=lfp, start_new_session=True)
            state['train_pid'] = int(proc.pid)
            _save()
            _safe_sync()
            print(f'[QUEUE-S65H] LAUNCH train PID={proc.pid} on GPU {chosen} (free={chosen_info["mem_free_mib"]} MiB)', flush=True)

            # Monitor subprocess and periodically refresh runroot progress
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
                print(f'[QUEUE-S65H] Training exited rc=0 on GPU {chosen}!', flush=True)
                break
            else:
                tail = train_log.read_text(encoding='utf-8', errors='ignore')[-4000:] if train_log.exists() else ''
                if 'CUDA_ERROR_ECC_UNCORRECTABLE' in tail or 'cudaErrorECCUncorrectable' in tail:
                    quarantined.add(int(chosen))
                    state['quarantined_gpus'] = sorted(quarantined)
                    state['events'].append(f'{time.strftime("%F %T")} ECC_ERROR on GPU {chosen}; quarantined & requeuing')
                    print(f'[QUEUE-S65H] ECC error on GPU {chosen}; quarantined!', flush=True)
                elif 'OutOfMemoryError' in tail or 'CUDA out of memory' in tail:
                    state['events'].append(f'{time.strftime("%F %T")} OOM on GPU {chosen}; waiting & retrying')
                    print(f'[QUEUE-S65H] OOM on GPU {chosen}; waiting before retry...', flush=True)
                else:
                    state['status'] = 'failed'
                    state['events'].append(f'{time.strftime("%F %T")} TRAIN_FAILED rc={rc} on GPU {chosen}')
                    _save()
                    generate_report_and_sync(queue_state=state)
                    raise RuntimeError(f'Training failed with rc={rc}; see {train_log}')
                state['active_gpu'] = None
                state['train_pid'] = None
                _save()
                time.sleep(60)

        # Step 2: Run full 4-arm evaluation (uses the finished GPU if healthy, else CPU)
        state['status'] = 'evaluating'
        _save()
        eval_log = LOG_DIR_S65H / f'eval_4arm_s{seed}.log'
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

        print(f'[QUEUE-S65H] Running full 4-arm evaluation on {ev_dev} (gpu={eval_gpu})...', flush=True)
        with eval_log.open('ab', buffering=0) as efp:
            ev_rc = subprocess.run(
                [PYTHON_BIN, '-u', '-m', 'whatif.stage65h_combo.eval_combo_4arm_s65h',
                 '--seed', str(seed), '--device', ev_dev],
                cwd=str(ROOT), env=ev_env, stdin=subprocess.DEVNULL, stdout=efp, stderr=efp,
            ).returncode
        if ev_rc != 0 and ev_dev != 'cpu':
            print(f'[QUEUE-S65H] GPU eval rc={ev_rc}; falling back to CPU eval...', flush=True)
            ev_env['CUDA_VISIBLE_DEVICES'] = ''
            with eval_log.open('ab', buffering=0) as efp:
                ev_rc = subprocess.run(
                    [PYTHON_BIN, '-u', '-m', 'whatif.stage65h_combo.eval_combo_4arm_s65h',
                     '--seed', str(seed), '--device', 'cpu'],
                    cwd=str(ROOT), env=ev_env, stdin=subprocess.DEVNULL, stdout=efp, stderr=efp,
                ).returncode
        if ev_rc != 0:
            raise RuntimeError(f'4-arm evaluation failed rc={ev_rc}; see {eval_log}')

        state['status'] = 'completed'
        state['active_gpu'] = None
        state['train_pid'] = None
        state['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
        state['events'].append(f'{time.strftime("%F %T")} EVAL_4ARM_DONE & REPORT_SYNC')
        _save()

        # Step 3: Generate final 4-arm plots, Chinese report, and update runroot progress & answer
        generate_report_and_sync(queue_state=state)

        # Step 4: Safe GitHub commit & push
        if auto_push:
            push_res = safe_git_push_s65h(
                'stage65h_combo(final): complete b1_numerics_min_no_dom_emb_hdrop 5k training, 4-arm frozen eval, plots & Chinese report'
            )
            state['final_git_push'] = push_res
            _save()
            print(f'[QUEUE-S65H] Git push result: {push_res}', flush=True)

        print('[QUEUE-S65H] ALL DONE cleanly!', flush=True)
    finally:
        if lock_p.exists() and lock_p.read_text().strip() == str(os.getpid()):
            lock_p.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['probe', 'status', 'run', 'daemon'])
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--poll-sec', type=int, default=30)
    ap.add_argument('--min-free-mib', type=int, default=9500)
    ap.add_argument('--no-auto-push', action='store_true')
    args = ap.parse_args()

    if args.action == 'probe':
        print(json.dumps(probe_allowed_gpus_s65h(), indent=2))
    elif args.action == 'status':
        sp = RES_S65H / 'queue_state_s65h.json'
        print(sp.read_text(encoding='utf-8') if sp.exists() else '{"status":"not_initialized"}')
    elif args.action == 'daemon':
        RES_S65H.mkdir(parents=True, exist_ok=True)
        LOG_DIR_S65H.mkdir(parents=True, exist_ok=True)
        log_p = LOG_DIR_S65H / 'queue_runner_s65h.log'
        cmd = [
            PYTHON_BIN, '-u', '-m', 'whatif.stage65h_combo.queue_combo_s65h', 'run',
            '--seed', str(args.seed), '--poll-sec', str(args.poll_sec),
            '--min-free-mib', str(args.min_free_mib),
        ]
        if args.no_auto_push:
            cmd.append('--no-auto-push')
        with log_p.open('ab', buffering=0) as fp:
            p = subprocess.Popen(
                cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=fp, stderr=fp, start_new_session=True,
            )
        print(json.dumps({'daemon_pid': p.pid, 'log': str(log_p)}))
    else:
        run_queue_s65h(
            seed=args.seed, poll_sec=args.poll_sec, min_free_mib=args.min_free_mib,
            auto_push=(not args.no_auto_push),
        )


if __name__ == '__main__':
    main()
