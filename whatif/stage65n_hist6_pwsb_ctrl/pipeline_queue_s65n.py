"""Stage 65n Persistent Detached Multi-GPU Dependency DAG Orchestrator (`pipeline_queue_s65n.py`).

Executes ALL Stage 65n authorized experiments end-to-end across healthy available GPUs even across SSH disconnects:
  - Enforces strict Codex `gpt-6.3-astra / xhigh` PASS gates (`R_PRED`, `R_CTRL`) cryptographically bound to ALL live
    source files (`__init__.py`, `model_s65n.py`, `train_s65n.py`, `eval_s65n.py`, `ctrl_s65n.py`, `pipeline_queue_s65n.py`,
    `report_and_push_s65n.py`) AND verified `verify_models_s65n.json` / `verify_ctrl_s65n.json` / `verify_queue_s65n.json`
    (which embeds BOTH `queue_source_sha256` AND `report_source_sha256`)!
  - Enforces 2026-12-26 GPU & ECC policy with WHOLE-JOB ownership verification (covering BOTH `pgid` AND any child
    that called `setsid` while retaining `S65N_JOB_TOKEN` in `/proc/<pid>/environ`!):
      * GPU 8 STRICTLY FORBIDDEN; active ECC-fault GPUs (e.g. GPU 2) strictly skipped;
      * 4-state leader PID inspection + 5-state `/proc/<pid>/environ` check: NEVER silently skips unreadable own-UID
        `/proc` errors as exited — returns `'UNCONFIRMED'`, retains ALL tracking metadata, and refuses re-scheduling!
      * After wrapper exits, NEVER blind-`killpg` without verifying every member of `pgid` matches `S65N_JOB_TOKEN`;
      * NEVER silently ignores quarantine `OSError`; quarantines any unverified pre-existing artifact before launch
        and passes `--no-skip-existing` to `train_s65n.py` to prevent indirect bypass of exit-sentinel proof!
  - Pre-spawn atomic state persistence (`LAUNCHING` -> `RUNNING`) with full crash recovery via token scan + exit sentinel,
    token-bound `rc == 0` exit sentinel verification on adoption & `DONE` re-checks, and fixed-point recursive invalidation
    of historical `DONE` downstream jobs.
  - Deep per-kind `_artifact_valid` (exact `eval_wm` 8-domain + 1A/1B `future_donor_audit` conservation + causal-past-only;
    full P1/P2/P3 merger-required fields + recomputed official manifest SHA + `merged_shard_sha256` binding; report receipt
    binding) and strict segment-ordered 7-int ECC validation (rejecting bare `start->start->end` and missing `gpu_ref`).
  - Comprehensive 14-scenario `verify-queue` self-test exercising real production code paths!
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
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from whatif.stage54.official_envs_s54 import OFFICIAL_DOMAINS_S54
from whatif.stage65l_abduct_ctrl.gpu_health_s65l import query_all_gpus_s65l
from whatif.stage65n_hist6_pwsb_ctrl import (
    CKPT_DIR_S65N,
    CODEX_DIR_S65N,
    CTRL_SHARD_DIR_S65N,
    LOG_DIR_S65N,
    MANIFEST_PATH_S65N,
    PROGRESS_MD_PATH_S65N,
    RES_S65N,
    ROOT,
    T4_HIST6_CKPT_S65M,
)

PYTHON_BIN = '/tmp/whatif-s65-venv/bin/python'
PY310_BIN = '/tmp/whatif-py310-venv/bin/python'
QUEUE_LOCK_PATH_S65N = RES_S65N / 'pipeline_queue_s65n.lock'
CODEX_GATES_PATH_S65N = CODEX_DIR_S65N / 'codex_gates_s65n.json'
STATE_PATH_S65N = RES_S65N / 'queue_state_s65n.json'

HEAVY_FIRST_DOMAINS_S65N = [
    'cw_stacking2', 'ogbench_double', 'pusht', 'cw_pushing',
    'cw_picking', 'ogbench_single', 'fetch_slide', 'fetch_push',
]

EXPECTED_PRED_ARMS_S65N = (
    's65n_e1a_hist6_kin2passive_20k',
    's65n_e1b_hist6_zkin8_20k',
    's65n_e2a_hist6_pwsb_base_20k',
    's65n_e2b_actor_substep_hist6_pwsb_20k',
)

GATE_SOURCE_FILES_S65N = dict(
    R_PRED=[
        'whatif/stage65n_hist6_pwsb_ctrl/__init__.py',
        'whatif/stage65n_hist6_pwsb_ctrl/model_s65n.py',
        'whatif/stage65n_hist6_pwsb_ctrl/train_s65n.py',
        'whatif/stage65n_hist6_pwsb_ctrl/eval_s65n.py',
        'whatif/stage65n_hist6_pwsb_ctrl/pipeline_queue_s65n.py',
        'whatif/stage65n_hist6_pwsb_ctrl/report_and_push_s65n.py',
    ],
    R_CTRL=[
        'whatif/stage65n_hist6_pwsb_ctrl/__init__.py',
        'whatif/stage65n_hist6_pwsb_ctrl/ctrl_s65n.py',
        'whatif/stage65n_hist6_pwsb_ctrl/pipeline_queue_s65n.py',
        'whatif/stage65n_hist6_pwsb_ctrl/report_and_push_s65n.py',
    ],
)

_CKPT_SHA_CACHE_S65N: Dict[Tuple[str, int, int], Tuple[str, str]] = {}
_P3_EVAL_MANIFEST_CACHE_S65N: Optional[dict] = None


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for ch in iter(lambda: f.read(1024 * 1024), b''):
            h.update(ch)
    return h.hexdigest()


def _finite_num(v) -> bool:
    """Strictly numeric finite real (rejects strings like '-1.0', booleans, None, NaN/inf — R7-02!)."""
    return (not isinstance(v, bool)) and isinstance(v, (int, float)) and math.isfinite(float(v))


def _nonneg_int(v) -> bool:
    return (not isinstance(v, bool)) and isinstance(v, int) and v >= 0


def _sanitize_json(obj):
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    return obj


def _atomic_write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.pid{os.getpid()}.tmp')
    tmp.write_text(json.dumps(_sanitize_json(obj), indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.pid{os.getpid()}.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)


# =============================================================================
# Whole-Job & Process-Group Identity + Safe Verified Termination (R3-01 / B05)
# =============================================================================

def _parse_proc_stat(pid: int) -> Optional[Tuple[str, int, int]]:
    """Return `(state_char, pgrp, starttime_ticks)` from `/proc/<pid>/stat`, or None if unparseable.
    Propagates `OSError` so callers can distinguish `FileNotFoundError`/`ProcessLookupError` vs unreadable errors!"""
    stat_p = Path(f'/proc/{int(pid)}/stat')
    txt = stat_p.read_text(encoding='utf-8', errors='ignore')
    rp = txt.rfind(')')
    if rp == -1:
        return None
    fields = txt[rp + 2:].split()
    if len(fields) < 20:
        return None
    return fields[0], int(fields[2]), int(fields[19])


def _read_proc_identity(pid: Optional[int]) -> Optional[Tuple[int, str, str]]:
    if pid is None or int(pid) <= 0:
        return None
    try:
        os.kill(int(pid), 0)
        parsed = _parse_proc_stat(int(pid))
        if parsed is None:
            return None
        state_ch, _, starttime = parsed
        if state_ch == 'Z':
            return None
        raw_cmd = Path(f'/proc/{int(pid)}/cmdline').read_bytes().replace(b'\x00', b' ').decode('utf-8', errors='ignore').strip()
        return starttime, state_ch, raw_cmd
    except (OSError, ValueError):
        return None


def _pid_alive(pid: Optional[int]) -> bool:
    return _read_proc_identity(pid) is not None


def _read_proc_environ_bytes(pid: int) -> bytes:
    """Isolated helper so unit/fault-injection tests can simulate `/proc/<pid>/environ` OSError deterministically."""
    return Path(f'/proc/{int(pid)}/environ').read_bytes()


def _pid_has_job_token_env_state(
    pid: int,
    expected_token: Optional[str],
    env_reader: Callable[[int], bytes] = _read_proc_environ_bytes,
) -> str:
    """5-state environ verification for `pid`:
      - 'MATCH': confirmed own process carrying exact `S65N_JOB_TOKEN=<expected_token>`
      - 'NO_MATCH': confirmed readable environ without our token
      - 'GONE': process vanished (`FileNotFoundError`/`ProcessLookupError`)
      - 'OTHER_UID': process confirmed owned by a different OS UID (NEVER ours, NEVER signal)
      - 'UNREADABLE': own-UID process whose environ failed to read (MUST NOT be treated as exited!)
    """
    if not expected_token or int(pid) <= 0:
        return 'UNREADABLE'
    try:
        st_uid = os.stat(f'/proc/{int(pid)}').st_uid
    except (FileNotFoundError, ProcessLookupError):
        return 'GONE'
    except OSError:
        return 'UNREADABLE'
    if st_uid != os.getuid():
        return 'OTHER_UID'
    try:
        raw = env_reader(int(pid))
        needle = f'S65N_JOB_TOKEN={expected_token}'.encode('utf-8')
        return 'MATCH' if needle in raw.split(b'\x00') else 'NO_MATCH'
    except (FileNotFoundError, ProcessLookupError):
        return 'GONE'
    except OSError:
        return 'UNREADABLE'


def _scan_live_pgid_procs(pgid: Optional[int]) -> Tuple[Optional[List[int]], bool]:
    """Return `(live_pids_in_pgid, had_unreadable_own_proc)`.
    If `/proc` is unreadable or `pgid` invalid, returns `(None, True)`."""
    if pgid is None or int(pgid) <= 0:
        return None, True
    try:
        entries = os.listdir('/proc')
    except OSError:
        return None, True
    my_uid = os.getuid()
    target_pgid = int(pgid)
    live = []
    had_unreadable = False
    for nm in entries:
        if not nm.isdigit():
            continue
        pid_i = int(nm)
        try:
            parsed = _parse_proc_stat(pid_i)
            if parsed is None:
                try:
                    if os.stat(f'/proc/{pid_i}').st_uid == my_uid:
                        had_unreadable = True
                except OSError:
                    pass
                continue
            state_ch, pgrp_i, _ = parsed
            if state_ch != 'Z' and pgrp_i == target_pgid:
                live.append(pid_i)
        except (FileNotFoundError, ProcessLookupError):
            continue
        except (OSError, ValueError):
            try:
                if os.stat(f'/proc/{pid_i}').st_uid == my_uid:
                    had_unreadable = True
            except (FileNotFoundError, ProcessLookupError):
                pass
            except OSError:
                had_unreadable = True
            continue
    return sorted(live), had_unreadable


def _parse_proc_stat_ppid(pid: int) -> Optional[int]:
    """Return integer `ppid` from `/proc/<pid>/stat`, or None if unparseable."""
    stat_p = Path(f'/proc/{int(pid)}/stat')
    txt = stat_p.read_text(encoding='utf-8', errors='ignore')
    rp = txt.rfind(')')
    if rp == -1:
        return None
    fields = txt[rp + 2:].split()
    if len(fields) < 20:
        return None
    return int(fields[1])


def _is_unforgeable_root_privsep_child(
    pid: int,
    stat_fn: Callable[[str], os.stat_result] = os.stat,
    ppid_reader: Callable[[int], Optional[int]] = _parse_proc_stat_ppid,
    my_uid_override: Optional[int] = None,
) -> bool:
    """Return True ONLY when running non-root (`my_uid != 0`) AND `pid` is a direct child of a non-init (`ppid > 1`)
    root-owned process (`stat(/proc/<ppid>).st_uid == 0`) whose `/proc/<pid>/environ` is ALSO root-owned
    (`stat(/proc/<pid>/environ).st_uid == 0`, e.g., kernel `PR_SET_DUMPABLE=0` after privilege drop in `sshd: user@pts/N`).
    No non-root job or `setsid` descendant can ever reparent to a non-init root PID (`ppid > 1`), so this check cannot
    be forged by any worker spawned under our non-root UID."""
    my_uid = os.getuid() if my_uid_override is None else int(my_uid_override)
    if my_uid == 0 or int(pid) <= 1:
        return False
    try:
        env_st = stat_fn(f'/proc/{int(pid)}/environ')
        if int(env_st.st_uid) != 0:
            return False
        ppid = ppid_reader(int(pid))
        if ppid is None or int(ppid) <= 1:
            return False
        p_st = stat_fn(f'/proc/{int(ppid)}')
        return int(p_st.st_uid) == 0
    except OSError:
        return False


def _find_live_pids_by_job_token(
    expected_token: Optional[str],
    min_starttime: Optional[int] = None,
    env_reader: Callable[[int], bytes] = _read_proc_environ_bytes,
    privsep_checker: Callable[[int], bool] = _is_unforgeable_root_privsep_child,
) -> Tuple[Optional[List[int]], bool]:
    """Scan `/proc` for ALL live non-zombie processes carrying `S65N_JOB_TOKEN=<expected_token>` (even across `setsid`!).
    Skips zombies (`Z`), unrelated pre-existing processes with `starttime < min_starttime`, AND unforgeable non-init
    root-parented privilege-separation children (e.g. `sshd: user@pts/N` with root-owned `/proc/<pid>/environ` and
    `ppid > 1` owned by root); flags `had_unreadable=True` if ANY eligible own-UID process cannot be read!"""
    if not expected_token:
        return None, True
    try:
        entries = os.listdir('/proc')
    except OSError:
        return None, True
    my_uid = os.getuid()
    hits = []
    had_unreadable = False
    for nm in entries:
        if not nm.isdigit():
            continue
        pid_i = int(nm)
        try:
            st_uid = os.stat(f'/proc/{pid_i}').st_uid
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError:
            had_unreadable = True
            continue
        if st_uid != my_uid:
            continue
        try:
            parsed = _parse_proc_stat(pid_i)
        except (FileNotFoundError, ProcessLookupError):
            continue
        except (OSError, ValueError):
            had_unreadable = True
            continue
        if parsed is None:
            had_unreadable = True
            continue
        state_ch, _, st_ticks = parsed
        if state_ch == 'Z':
            continue
        if min_starttime is not None and int(st_ticks) < int(min_starttime):
            continue
        ev_st = _pid_has_job_token_env_state(pid_i, expected_token, env_reader=env_reader)
        if ev_st == 'UNREADABLE':
            if privsep_checker(pid_i):
                continue
            had_unreadable = True
            continue
        if ev_st == 'MATCH':
            hits.append(pid_i)
    return sorted(hits), had_unreadable


def _inspect_job_pid_state(
    pid: Optional[int],
    expected_starttime: Optional[int],
    expected_token: Optional[str],
) -> str:
    """Explicit 4-state leader PID check (`IDENTITY_UNKNOWN` / `EXITED` / `VERIFIED_ALIVE` / `UNVERIFIED_OR_RECYCLED`)."""
    if pid is None or int(pid) <= 0 or expected_starttime is None or not expected_token:
        return 'IDENTITY_UNKNOWN'
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return 'EXITED'
    except PermissionError:
        return 'UNVERIFIED_OR_RECYCLED'
    except OSError:
        return 'IDENTITY_UNKNOWN'

    try:
        parsed = _parse_proc_stat(int(pid))
        if parsed is None:
            return 'IDENTITY_UNKNOWN'
        state_ch, _, starttime = parsed
        if state_ch == 'Z':
            return 'EXITED'
        raw_cmd = Path(f'/proc/{int(pid)}/cmdline').read_bytes().replace(b'\x00', b' ').decode('utf-8', errors='ignore').strip()
        if int(starttime) == int(expected_starttime) and str(expected_token) in raw_cmd:
            return 'VERIFIED_ALIVE'
        return 'UNVERIFIED_OR_RECYCLED'
    except FileNotFoundError:
        try:
            os.kill(int(pid), 0)
            return 'IDENTITY_UNKNOWN'
        except ProcessLookupError:
            return 'EXITED'
        except PermissionError:
            return 'UNVERIFIED_OR_RECYCLED'
        except OSError:
            return 'IDENTITY_UNKNOWN'
    except (OSError, ValueError):
        return 'IDENTITY_UNKNOWN'


def _is_verified_our_job_pid(
    pid: Optional[int],
    expected_starttime: Optional[int],
    expected_token: Optional[str],
) -> bool:
    return _inspect_job_pid_state(pid, expected_starttime, expected_token) == 'VERIFIED_ALIVE'


def _inspect_job_group_state(
    p_obj: Optional[subprocess.Popen],
    pid: Optional[int],
    pgid: Optional[int],
    expected_starttime: Optional[int],
    expected_token: Optional[str],
    env_reader: Callable[[int], bytes] = _read_proc_environ_bytes,
    scan_min_starttime: Optional[int] = None,
) -> Tuple[str, List[int]]:
    """Whole-job liveness check covering wrapper leader, original `pgid`, AND any `setsid`-detached child retaining
    `S65N_JOB_TOKEN` — on BOTH live-`Popen` and restored paths!
    MEMBER-FIRST SAFETY INVARIANT (R6-01 / R6-02): If ANY live own-UID member in `pg_live` has `NO_MATCH` or
    `UNREADABLE` environ (EVEN while wrapper is alive or another member matches!), immediately return `UNCONFIRMED`!
    R10-03 / R11-01 INVARIANT: Global token scan uses ONLY job-wide `scan_min_starttime` (`min_launch_starttime`) and
    NEVER falls back to leader PID identity `expected_starttime` (`proc_starttime`). When `scan_min_starttime is None`,
    the scan runs with NO starttime cutoff (detecting every earlier-started matching worker if readable, or returning
    `UNCONFIRMED` if any own-UID process is unreadable — NEVER false `EXITED`)!"""
    eff_pgid = pgid if pgid is not None else (int(p_obj.pid) if p_obj is not None else pid)
    eff_scan_min = scan_min_starttime

    pg_live, pg_unr = _scan_live_pgid_procs(eff_pgid)
    tok_live, tok_unr = _find_live_pids_by_job_token(expected_token, min_starttime=eff_scan_min, env_reader=env_reader)

    # First verify EVERY live process currently in `pg_live` BEFORE any `ALIVE` return!
    pg_ours = []
    if pg_live:
        for cp in pg_live:
            es = _pid_has_job_token_env_state(cp, expected_token, env_reader=env_reader)
            if es == 'MATCH':
                pg_ours.append(cp)
            elif es in ('UNREADABLE', 'NO_MATCH'):
                return 'UNCONFIRMED', []

    if p_obj is not None:
        wrapper_alive = (p_obj.poll() is None)
        if pg_live is None or tok_live is None or pg_unr or tok_unr:
            return 'UNCONFIRMED', []
        if wrapper_alive or tok_live or pg_ours:
            active = sorted(set(pg_ours + tok_live + ([int(p_obj.pid)] if wrapper_alive else [])))
            return 'ALIVE', active
        return 'EXITED', []

    # Restored daemon path (no Popen handle)
    l_state = _inspect_job_pid_state(pid, expected_starttime, expected_token)
    if l_state == 'IDENTITY_UNKNOWN':
        return 'UNCONFIRMED', []
    if pg_live is None or tok_live is None or pg_unr or tok_unr:
        return 'UNCONFIRMED', []
    if l_state == 'VERIFIED_ALIVE' or tok_live or pg_ours:
        active = sorted(set(pg_ours + tok_live + ([int(pid)] if l_state == 'VERIFIED_ALIVE' else [])))
        return 'ALIVE', active
    return 'EXITED', []


def _safe_terminate_verified_job(
    p_obj: Optional[subprocess.Popen],
    pid: Optional[int],
    pgid: Optional[int],
    expected_starttime: Optional[int],
    expected_token: Optional[str],
    wait_timeout_sec: float = 15.0,
    env_reader: Callable[[int], bytes] = _read_proc_environ_bytes,
    scan_min_starttime: Optional[int] = None,
) -> Tuple[bool, str]:
    """Terminate ONLY our OS/token-verified child job, its strictly 100%-token-verified `pgid`, AND any
    `setsid`-detached token-verified workers, and WAIT until ALL are confirmed gone! NEVER sends `killpg` unless
    EVERY live member of `pgid` independently verifies `MATCH` (R6-01 / R6-02 / R10-03 / R11-01), and NEVER falls
    back `scan_min_starttime` to leader `expected_starttime`!"""
    eff_pgid = pgid if pgid is not None else (int(p_obj.pid) if p_obj is not None else pid)
    eff_scan_min = scan_min_starttime
    st0, _ = _inspect_job_group_state(
        p_obj, pid, eff_pgid, expected_starttime, expected_token,
        env_reader=env_reader, scan_min_starttime=eff_scan_min,
    )
    if st0 == 'EXITED':
        return True, 'already_exited'
    if st0 == 'UNCONFIRMED':
        return False, 'identity_unconfirmed'

    def _signal_verified(sig: int):
        pg_live, pg_unr = _scan_live_pgid_procs(eff_pgid)
        # Unconditional member-by-member verification before EVER invoking `os.killpg`!
        can_killpg = bool(
            eff_pgid is not None and int(eff_pgid) > 0 and (not pg_unr) and pg_live
            and all(_pid_has_job_token_env_state(cp, expected_token, env_reader=env_reader) == 'MATCH' for cp in pg_live)
        )
        if can_killpg:
            try:
                os.killpg(int(eff_pgid), sig)
            except OSError:
                pass
        tok_live, _ = _find_live_pids_by_job_token(expected_token, min_starttime=eff_scan_min, env_reader=env_reader)
        for cp in (tok_live or []):
            try:
                os.kill(int(cp), sig)
            except OSError:
                pass
        if p_obj is not None and p_obj.poll() is None and _pid_has_job_token_env_state(int(p_obj.pid), expected_token, env_reader=env_reader) == 'MATCH':
            try:
                if sig == signal.SIGKILL:
                    p_obj.kill()
                else:
                    p_obj.terminate()
            except OSError:
                pass

    _signal_verified(signal.SIGTERM)
    deadline = time.monotonic() + float(wait_timeout_sec)
    while time.monotonic() < deadline:
        st_cur, _ = _inspect_job_group_state(
            p_obj, pid, eff_pgid, expected_starttime, expected_token,
            env_reader=env_reader, scan_min_starttime=eff_scan_min,
        )
        if st_cur == 'EXITED':
            return True, 'sigterm_confirmed_exited'
        if st_cur == 'UNCONFIRMED':
            return False, 'unconfirmed_during_sigterm'
        time.sleep(0.2)

    _signal_verified(signal.SIGKILL)
    kill_deadline = time.monotonic() + 5.0
    while time.monotonic() < kill_deadline:
        st_cur, _ = _inspect_job_group_state(
            p_obj, pid, eff_pgid, expected_starttime, expected_token,
            env_reader=env_reader, scan_min_starttime=eff_scan_min,
        )
        if st_cur == 'EXITED':
            return True, 'sigkill_confirmed_exited'
        if st_cur == 'UNCONFIRMED':
            return False, 'unconfirmed_during_sigkill'
        time.sleep(0.2)

    st_fin, rem_pids = _inspect_job_group_state(
        p_obj, pid, eff_pgid, expected_starttime, expected_token,
        env_reader=env_reader, scan_min_starttime=eff_scan_min,
    )
    if st_fin == 'EXITED':
        return True, 'sigkill_confirmed_exited'
    return False, f'still_alive_after_sigkill:{rem_pids}'


def _tail_log_line(log_path: str) -> str:
    p = Path(log_path)
    if not p.exists():
        return ''
    try:
        lines = [ln.strip() for ln in p.read_text(encoding='utf-8', errors='ignore').splitlines() if ln.strip()]
        return lines[-1][:180] if lines else ''
    except Exception:
        return ''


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
        env['S65N_JOB_TOKEN'] = str(job_token)
    mpl_dir = Path('/tmp/mplconfig_kailais')
    mpl_dir.mkdir(parents=True, exist_ok=True)
    env['MPLCONFIGDIR'] = str(mpl_dir)
    return env


def _load_codex_gates() -> dict:
    if not CODEX_GATES_PATH_S65N.exists():
        return {}
    try:
        return json.loads(CODEX_GATES_PATH_S65N.read_text(encoding='utf-8'))
    except Exception:
        return {}


def _gate_passed(gates: dict, gate_spec, res_dir: Path = RES_S65N, root_dir: Path = ROOT) -> bool:
    """Strictly verify Codex PASS gate(s) bound to exact model/effort, ALL live source SHA-256 (incl. report_and_push_s65n.py!),
    AND verified JSONs (`verify_queue_s65n.json`, `verify_models_s65n.json` / `verify_ctrl_s65n.json`)!"""
    if not gate_spec:
        return True
    gate_names = [gate_spec] if isinstance(gate_spec, str) else list(gate_spec)
    for gate_name in gate_names:
        g = gates.get(gate_name, {})
        if (
            str(g.get('verdict', '')).upper() != 'PASS'
            or str(g.get('actual_model', '')) != 'gpt-6.3-astra'
            or str(g.get('actual_effort', '')) != 'xhigh'
        ):
            return False

        approved_src = g.get('source_sha256', {})
        req_files = GATE_SOURCE_FILES_S65N.get(gate_name, [])
        if not isinstance(approved_src, dict) or not req_files:
            return False
        for rel in req_files:
            fp = root_dir / rel
            if not fp.exists() or approved_src.get(rel) != _sha256_file(fp):
                return False

        vq_p = res_dir / 'verify_queue_s65n.json'
        if not vq_p.exists() or g.get('verify_queue_json_sha256') != _sha256_file(vq_p):
            return False
        try:
            vqd = json.loads(vq_p.read_text(encoding='utf-8'))
            if (
                vqd.get('all_checks_pass') is not True
                or vqd.get('queue_source_sha256') != approved_src.get('whatif/stage65n_hist6_pwsb_ctrl/pipeline_queue_s65n.py')
                or vqd.get('report_source_sha256') != approved_src.get('whatif/stage65n_hist6_pwsb_ctrl/report_and_push_s65n.py')
            ):
                return False
        except Exception:
            return False

        ver_p = res_dir / ('verify_models_s65n.json' if gate_name == 'R_PRED' else 'verify_ctrl_s65n.json')
        if not ver_p.exists() or g.get('verify_json_sha256') != _sha256_file(ver_p):
            return False
        try:
            vd = json.loads(ver_p.read_text(encoding='utf-8'))
        except Exception:
            return False
        if vd.get('all_checks_pass') is not True:
            return False
        if gate_name == 'R_PRED':
            v_src = vd.get('source_sha256', {})
            for rel in (
                'whatif/stage65n_hist6_pwsb_ctrl/__init__.py',
                'whatif/stage65n_hist6_pwsb_ctrl/model_s65n.py',
                'whatif/stage65n_hist6_pwsb_ctrl/train_s65n.py',
                'whatif/stage65n_hist6_pwsb_ctrl/eval_s65n.py',
            ):
                if v_src.get(rel) != approved_src.get(rel):
                    return False
            arms_d = vd.get('arms', {})
            if set(arms_d.keys()) != set(EXPECTED_PRED_ARMS_S65N):
                return False
            for anm in EXPECTED_PRED_ARMS_S65N:
                cga = arms_d[anm].get('cudagraph_audit', {})
                if cga.get('captured_ok') is not True or float(cga.get('speedup_x', 0.0)) <= 1.0:
                    return False
            if 'protocol_1b_live_audit' not in vd or 'resume_rng_order_parity' not in vd:
                return False
            if vd['resume_rng_order_parity'].get('final_ckpt_reuse_binding_verified') is not True:
                return False
        elif gate_name == 'R_CTRL':
            if vd.get('source_sha256') != approved_src.get('whatif/stage65n_hist6_pwsb_ctrl/ctrl_s65n.py'):
                return False
            if vd.get('cudagraph_stats', {}).get('active') is not True:
                return False
            if vd.get('b05_merger_positive_8dom_verified') is not True or 'formal_p1_p2_smoke' not in vd:
                return False
            if vd.get('r34_multidom_cg_dedup_verified') is not True:
                return False
    return True


def _ecc_trace_clean(
    trace,
    expected_final_uuid: Optional[str] = None,
    require_all_segments_closed: bool = True,
    require_final_uuid: bool = True,
    require_checkpoint: bool = False,
) -> bool:
    """Strict segment-ordered ECC trace validator (R3-05 / B03-2):
      - All 7 non-bool non-negative int fields incl. `remapped_rows_correctable` & `remapped_rows_uncorrectable`
      - Full GPU UUID (`GPU-...`, len >= 12), never GPU 8, zero volatile uncorr ECC, Pending/Failure == 'No'
      - Exact segment order: `start` first, `end` last, per-segment `(index, uuid)` lock, prior resumed segments
        MUST have at least one `checkpoint`/`end` after `start` (rejects bare `start->start->end`!),
        and mandatory `expected_final_uuid` binding whenever `require_final_uuid=True`!
    """
    if not isinstance(trace, list) or len(trace) < 2:
        return False
    req_int = (
        'index', 'ecc_corr_volatile', 'ecc_uncorr_volatile', 'ecc_corr_aggregate', 'ecc_uncorr_aggregate',
        'remapped_rows_correctable', 'remapped_rows_uncorrectable',
    )
    if not isinstance(trace[0], dict) or trace[0].get('event') != 'start':
        return False
    if not isinstance(trace[-1], dict) or trace[-1].get('event') != 'end':
        return False
    segments = []
    cur_seg = None
    for e in trace:
        if not isinstance(e, dict):
            return False
        ev = e.get('event')
        if ev not in ('start', 'checkpoint', 'end'):
            return False
        uid = e.get('uuid')
        if not isinstance(uid, str) or not uid.startswith('GPU-') or len(uid) < 12:
            return False
        for ik in req_int:
            v = e.get(ik)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                return False
        if int(e['index']) == 8 or int(e['ecc_uncorr_volatile']) != 0:
            return False
        if e.get('remapped_rows_pending') != 'No' or e.get('remapped_rows_failure') != 'No':
            return False
        if e.get('ecc_healthy') is not True or e.get('usable') is not True:
            return False
        if ev == 'checkpoint':
            sv = e.get('step')
            if isinstance(sv, bool) or not isinstance(sv, int) or sv <= 0:
                return False
        if ev == 'start':
            cur_seg = [e]
            segments.append(cur_seg)
        else:
            if cur_seg is None or cur_seg[-1].get('event') == 'end':
                return False
            if e['uuid'] != cur_seg[0]['uuid'] or int(e['index']) != int(cur_seg[0]['index']):
                return False
            cur_seg.append(e)
    if not segments:
        return False
    if require_all_segments_closed:
        if any(len(seg) < 2 or seg[-1]['event'] != 'end' for seg in segments):
            return False
    else:
        for seg in segments[:-1]:
            if len(seg) < 2 or seg[-1]['event'] not in ('checkpoint', 'end'):
                return False
        if len(segments[-1]) < 2 or segments[-1][-1]['event'] != 'end':
            return False
    if require_final_uuid:
        if not isinstance(expected_final_uuid, str) or not expected_final_uuid.startswith('GPU-') or len(expected_final_uuid) < 12:
            return False
        if segments[-1][-1]['uuid'] != expected_final_uuid:
            return False
    elif expected_final_uuid is not None and segments[-1][-1]['uuid'] != str(expected_final_uuid):
        return False
    if require_checkpoint and not any(e.get('event') == 'checkpoint' for e in trace):
        return False
    return True


def _cached_ckpt_hashes(ck_path: Path) -> Tuple[str, str]:
    st = ck_path.stat()
    key = (str(ck_path), int(st.st_size), int(st.st_mtime_ns))
    if key in _CKPT_SHA_CACHE_S65N:
        return _CKPT_SHA_CACHE_S65N[key]
    import torch
    from whatif.stage65f.b1_ablations_s65f import _state_dict_sha256
    fsha = _sha256_file(ck_path)
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    sd = ck.get('state_dict', ck.get('model_state'))
    ssha = _state_dict_sha256(sd)
    _CKPT_SHA_CACHE_S65N[key] = (fsha, ssha)
    return fsha, ssha


def _get_p3_eval_manifest() -> dict:
    global _P3_EVAL_MANIFEST_CACHE_S65N
    if _P3_EVAL_MANIFEST_CACHE_S65N is None:
        import torch
        from whatif.stage65.collect_official_s65 import DATA_S65
        _P3_EVAL_MANIFEST_CACHE_S65N = torch.load(DATA_S65 / 'manifest_official_task_s65.pt', map_location='cpu', weights_only=False)
    return _P3_EVAL_MANIFEST_CACHE_S65N


SCHED_GOV_REL_VERIFY_QUEUE = 'results/stage65n_hist6_pwsb_ctrl/verify_queue_s65n.json'
SCHED_GOV_REL_CODEX_GATES = 'results/stage65n_hist6_pwsb_ctrl/codex_reviews/codex_gates_s65n.json'
SCHED_GOV_ALLOWED_RELS = (SCHED_GOV_REL_VERIFY_QUEUE, SCHED_GOV_REL_CODEX_GATES)


def _validate_report_input_shas_s65n(
    in_shas: dict,
    gates: Optional[dict] = None,
    root_dir: Path = ROOT,
    res_dir: Path = RES_S65N,
) -> bool:
    """Validate every `(rel_in, sha_in)` in a report receipt's `input_artifacts_sha256`.

    - Every scientific/result/model/ctrl/report artifact MUST strictly match its live on-disk SHA-256.
    - For the two scheduler/gate governance metadata files (`verify_queue_s65n.json` & `codex_gates_s65n.json`),
      either ALL present entries match live on-disk files, OR ALL present entries jointly match ONE archived
      `superseded_history` entry in a cryptographically valid live `codex_gates_s65n.json`, whose archived
      files exist verbatim on disk and prove every non-queue source file (`__init__`, `model`, `train`, `eval`,
      `ctrl`, `report`) plus `verify_models` & `verify_ctrl` remain byte-identical to live files!
    """
    if not isinstance(in_shas, dict) or len(in_shas) == 0:
        return False
    gov_present = {}
    for rel_in, sha_in in in_shas.items():
        if not isinstance(rel_in, str) or not isinstance(sha_in, str) or len(sha_in) != 64:
            return False
        if rel_in in SCHED_GOV_ALLOWED_RELS:
            gov_present[rel_in] = sha_in
            continue
        fp_in = root_dir / rel_in
        if not fp_in.exists() or _sha256_file(fp_in) != sha_in:
            return False

    if set(gov_present.keys()) != set(SCHED_GOV_ALLOWED_RELS):
        return False

    # Fast path: both governance metadata files match live files directly
    all_live_match = True
    for rel_g, sha_g in gov_present.items():
        fp_g = root_dir / rel_g
        if not fp_g.exists() or _sha256_file(fp_g) != sha_g:
            all_live_match = False
            break
    if all_live_match:
        return True

    # Historical scheduler-only revision path: require cryptographically valid live gates + verbatim archived pair
    live_gates = _load_codex_gates() if gates is None else gates
    if not isinstance(live_gates, dict):
        return False
    if not _gate_passed(live_gates, ['R_PRED', 'R_CTRL'], res_dir=res_dir, root_dir=root_dir):
        return False
    hist_list = live_gates.get('superseded_history')
    if not isinstance(hist_list, list) or len(hist_list) == 0:
        return False

    root_resolved = root_dir.resolve()
    for ent in hist_list:
        if not isinstance(ent, dict):
            continue
        arch_cg_rel = ent.get('codex_gates_json_path')
        arch_cg_sha = ent.get('codex_gates_json_sha256')
        arch_vq_rel = ent.get('verify_queue_json_path')
        arch_vq_sha = ent.get('verify_queue_json_sha256')
        if not all(isinstance(x, str) and x for x in (arch_cg_rel, arch_cg_sha, arch_vq_rel, arch_vq_sha)):
            continue
        expected_map = {
            SCHED_GOV_REL_CODEX_GATES: arch_cg_sha,
            SCHED_GOV_REL_VERIFY_QUEUE: arch_vq_sha,
        }
        if any(gov_present[k] != expected_map[k] for k in gov_present):
            continue
        arch_cg_p = (root_dir / arch_cg_rel).resolve()
        arch_vq_p = (root_dir / arch_vq_rel).resolve()
        try:
            arch_cg_p.relative_to(root_resolved)
            arch_vq_p.relative_to(root_resolved)
        except ValueError:
            continue
        if (not arch_cg_p.exists()) or (not arch_vq_p.exists()):
            continue
        if _sha256_file(arch_cg_p) != arch_cg_sha or _sha256_file(arch_vq_p) != arch_vq_sha:
            continue
        try:
            arch_g = json.loads(arch_cg_p.read_text(encoding='utf-8'))
            arch_vq = json.loads(arch_vq_p.read_text(encoding='utf-8'))
        except Exception:
            continue
        if not isinstance(arch_g, dict) or not isinstance(arch_vq, dict):
            continue
        if arch_vq.get('all_checks_pass') is not True:
            continue
        pair_ok = True
        for gn in ('R_PRED', 'R_CTRL'):
            ag = arch_g.get(gn, {})
            lg = live_gates.get(gn, {})
            if (
                str(ag.get('verdict', '')).upper() != 'PASS'
                or str(ag.get('actual_model', '')) != 'gpt-6.3-astra'
                or str(ag.get('actual_effort', '')) != 'xhigh'
                or ag.get('verify_queue_json_sha256') != arch_vq_sha
                or ag.get('verify_json_sha256') != lg.get('verify_json_sha256')
            ):
                pair_ok = False
                break
            a_src = ag.get('source_sha256', {})
            l_src = lg.get('source_sha256', {})
            if (
                not isinstance(a_src, dict)
                or not isinstance(l_src, dict)
                or arch_vq.get('queue_source_sha256') != a_src.get('whatif/stage65n_hist6_pwsb_ctrl/pipeline_queue_s65n.py')
                or arch_vq.get('report_source_sha256') != a_src.get('whatif/stage65n_hist6_pwsb_ctrl/report_and_push_s65n.py')
            ):
                pair_ok = False
                break
            for rel_f in GATE_SOURCE_FILES_S65N[gn]:
                if rel_f == 'whatif/stage65n_hist6_pwsb_ctrl/pipeline_queue_s65n.py':
                    continue
                fp_f = root_dir / rel_f
                if (
                    not fp_f.exists()
                    or a_src.get(rel_f) != l_src.get(rel_f)
                    or a_src.get(rel_f) != _sha256_file(fp_f)
                ):
                    pair_ok = False
                    break
            if not pair_ok:
                break
        if pair_ok:
            return True
    return False


def _artifact_valid(job: dict, jobs_by_id: Optional[Dict[str, dict]] = None, gates: Optional[dict] = None) -> bool:
    """Deep structural, provenance, full 8-domain metric, manifest SHA, shard/report input SHA, and ECC validator."""
    p = Path(job['expected_artifact'])
    if not p.exists() or p.stat().st_size == 0:
        return False
    kind = job['kind']
    try:
        if kind == 'train_wm':
            import torch
            from whatif.stage65n_hist6_pwsb_ctrl.train_s65n import (
                _final_ckpt_reusable_s65n,
                expected_train_fingerprint_s65n,
            )
            ck = torch.load(p, map_location='cpu', weights_only=False)
            arm = job.get('expected_arm')
            seed = int(job.get('expected_seed', 6501))
            steps = int(job.get('expected_steps', 20000))
            exp_fp = expected_train_fingerprint_s65n(arm, seed=seed, steps=steps)
            return _final_ckpt_reusable_s65n(ck, arm, seed, steps, exp_fp) and _ecc_trace_clean(
                ck.get('ecc_trace'), expected_final_uuid=ck.get('gpu_ref'),
                require_all_segments_closed=False, require_final_uuid=True,
            )

        d = json.loads(p.read_text(encoding='utf-8'))
        if not isinstance(d, dict) or len(d) == 0:
            return False

        if kind == 'eval_wm':
            from whatif.stage65n_hist6_pwsb_ctrl.report_and_push_s65n import (
                _eval_wm_identity_ok_s65n,
                _validate_eval_wm_metrics_8dom_s65n,
            )
            arm = job.get('expected_arm')
            seed = int(job.get('expected_seed', 6501))
            is_ref = bool(job.get('is_ref_stage65m', False))
            # R8-03C: Shared exact identity check (`arm_name`, exact int `seed`, `is_ref_stage65m`) matching report!
            if not _eval_wm_identity_ok_s65n(d, arm, seed, expect_ref=is_ref):
                return False
            ckp = d.get('ckpt_provenance', {})
            actual_ck_p = (
                Path(job['override_ckpt_path']) if job.get('override_ckpt_path') else (
                    ROOT / 'results/stage65m_seven/checkpoints' / f'wm_s65m_{arm}_s{seed}.pt'
                    if is_ref else CKPT_DIR_S65N / f'wm_s65n_{arm}_s{seed}.pt'
                )
            )
            if not actual_ck_p.exists():
                return False
            act_fsha, act_ssha = _cached_ckpt_hashes(actual_ck_p)
            if ckp.get('file_sha256') != act_fsha or ckp.get('state_dict_sha256') != act_ssha:
                return False
            # Shared single-source-of-truth 8-domain deep metric validator (R6-04)!
            if not _validate_eval_wm_metrics_8dom_s65n(d, require_extended=True):
                return False
            # Strict eval + train ECC traces with mandatory final UUID lock!
            if not _ecc_trace_clean(d.get('ecc_trace'), expected_final_uuid=d.get('gpu_ref'), require_all_segments_closed=True, require_final_uuid=True):
                return False
            if not is_ref and not _ecc_trace_clean(d.get('train_ecc_trace'), expected_final_uuid=d.get('train_gpu_ref'), require_all_segments_closed=False, require_final_uuid=True):
                return False
            return True

        if kind == 'calib':
            from whatif.stage65n_hist6_pwsb_ctrl.ctrl_s65n import (
                APPROVED_T4_HIST6_LOCK_S65N,
                _file_sha256 as _csha,
                _validate_ckpt_provenance_lock_s65n,
                _validate_p2_calib_payload_s65n,
            )
            from whatif.stage65.collect_official_s65 import DATA_S65
            _validate_ckpt_provenance_lock_s65n(d.get('ckpt_provenance', {}), 'calib')
            exp_fp = dict(
                ckpt_file_sha256=APPROVED_T4_HIST6_LOCK_S65N['file_sha256'],
                ckpt_state_dict_sha256=APPROVED_T4_HIST6_LOCK_S65N['state_dict_sha256'],
                seed=int(job.get('expected_seed', 6501)),
                protocol='stage65f_canonical_max256_sample128_pool16',
                max_val_roots=256, max_res_per_class=128, min_class_samples=16,
                val_files_sha256={dom: _csha(DATA_S65 / f'{dom}_val.pt') for dom in OFFICIAL_DOMAINS_S54},
            )
            return _validate_p2_calib_payload_s65n(d, exp_fp) and _ecc_trace_clean(
                d.get('ecc_trace'), expected_final_uuid=d.get('fit_gpu_ref'),
                require_all_segments_closed=True, require_final_uuid=True,
            )

        if kind in ('ctrl', 'cpu_merge'):
            from whatif.stage65d.block_cf_cappo_simple_s65d import _manifest_seeds_sha256_s65d
            from whatif.stage65n_hist6_pwsb_ctrl.ctrl_s65n import (
                REQUIRED_SOLVER_QUALNAME_S65M,
                TRAIN_HORIZON_CAP_S65L,
                _exact_int,
                _validate_canonical_tag_contract_s65n,
                _validate_ckpt_provenance_lock_s65n,
                _validate_ctrl_cudagraph_stats_s65n,
                _validate_ctrl_per_domain_metrics_s65n,
                _validate_ctrl_protocol_fields_s65n,
                compute_ctrl_summary_s65n,
            )
            _validate_ckpt_provenance_lock_s65n(d.get('ckpt_provenance', {}), job['id'])
            proto = d.get('protocol', {})
            pk = job.get('protocol_kind', 'P3')
            # R5-02 / R6-02 / R7-01..03: Enforce 100% IDENTICAL shared protocol, CG stats, & per-domain contract as `merge_ctrl_shards_s65n`!
            _validate_ctrl_protocol_fields_s65n(pk, proto, label=job['id'])
            _validate_ctrl_cudagraph_stats_s65n(d.get('cudagraph_rollout_stats'), label=job['id'])
            exp_seed = int(job.get('expected_seed', 6501))
            if not _exact_int(proto.get('seed'), exp_seed):
                return False
            if proto.get('solver_entrypoint_qualname') != REQUIRED_SOLVER_QUALNAME_S65M:
                return False
            if job.get('expected_tag') and proto.get('tag') != job['expected_tag']:
                return False
            # R10-01: Authoritative unique domain list (rejects duplicates in `protocol.domains`!)
            auth_doms = list(OFFICIAL_DOMAINS_S54) if kind == 'cpu_merge' else list(job.get('expected_domains', []))
            exp_doms = set(auth_doms)
            if len(auth_doms) == 0 or len(auth_doms) != len(exp_doms):
                return False
            proto_doms = proto.get('domains')
            pd = d.get('per_domain', {})
            if (
                not isinstance(proto_doms, list)
                or len(proto_doms) != len(set(proto_doms))
                or set(proto_doms) != exp_doms
                or not isinstance(pd, dict)
                or set(pd.keys()) != exp_doms
            ):
                return False
            _validate_canonical_tag_contract_s65n(
                pk, proto.get('tag', ''),
                n_episodes=proto.get('n_episodes'), n_events=proto.get('n_events'), n_eval=proto.get('n_eval'),
                online_native_steps=proto.get('online_native_steps_per_domain'),
                online_updates=proto.get('online_updates_per_domain'),
                num_samples=proto.get('num_samples'), num_elites=proto.get('num_elites'),
                n_iters=proto.get('n_iters'), pusht_n_iters=proto.get('pusht_n_iters'),
                beta=proto.get('beta'), reg_lambda=proto.get('reg_lambda'), kappa_gate=proto.get('kappa_gate'),
                use_hold_tail=proto.get('use_hold_tail'), p1_budget_aligned=proto.get('p1_budget_aligned'),
                p3_phi_tiebreak=proto.get('p3_phi_tiebreak'), n_prior_rollouts=proto.get('n_prior_rollouts'),
                online_ratio=proto.get('online_ratio'), offline_prefill_roots=proto.get('offline_prefill_roots'),
            )
            summ = d.get('summary', {})
            if not isinstance(summ, dict) or len(summ) == 0:
                return False
            if pk == 'P1':
                for dm in auth_doms:
                    _validate_ctrl_per_domain_metrics_s65n('P1', dm, pd[dm], proto, label=job['id'])
            elif pk == 'P2':
                for dm in auth_doms:
                    _validate_ctrl_per_domain_metrics_s65n('P2', dm, pd[dm], proto, label=job['id'])
            elif pk == 'P3':
                if float(proto.get('kappa_gate', 1.0)) != 0.0 or proto.get('use_hold_tail') is not True:
                    return False
                exp_steps = int(job['expected_online_steps'])
                if not _exact_int(proto.get('online_native_steps_per_domain'), exp_steps):
                    return False
                man = _get_p3_eval_manifest()
                exp_man_sha = _manifest_seeds_sha256_s65d({dm: man[dm] for dm in auth_doms}, int(proto['n_eval']))
                if proto.get('eval_manifest_seeds_sha256') != exp_man_sha:
                    return False
                for dm in auth_doms:
                    _validate_ctrl_per_domain_metrics_s65n('P3', dm, pd[dm], proto, label=job['id'])
            # R10-02: For `cpu_merge`, single-read EVERY upstream shard for live SHA AND rebuild unique 8-domain
            # `per_domain`, verifying exact equality (`pd == rebuilt_pd`) BEFORE recomputing official summary!
            summary_src_pd = pd
            if kind == 'cpu_merge':
                m_shas = proto.get('merged_shard_sha256')
                if not isinstance(m_shas, dict) or len(m_shas) == 0:
                    return False
                if jobs_by_id is not None:
                    exp_dep_paths = {
                        str(Path(jobs_by_id[dep_id]['expected_artifact']).resolve())
                        for dep_id in job.get('depends_on', []) if dep_id in jobs_by_id
                    }
                    if set(m_shas.keys()) != exp_dep_paths:
                        return False
                rebuilt_pd: Dict[str, dict] = {}
                for sp_str, sp_sha in m_shas.items():
                    sp_p = Path(sp_str)
                    if not sp_p.exists():
                        return False
                    raw_b = sp_p.read_bytes()
                    if hashlib.sha256(raw_b).hexdigest() != sp_sha:
                        return False
                    sh_d = json.loads(raw_b.decode('utf-8'))
                    sh_pd = sh_d.get('per_domain')
                    if not isinstance(sh_pd, dict) or len(sh_pd) == 0:
                        return False
                    for dm_k, dm_v in sh_pd.items():
                        if dm_k in rebuilt_pd:
                            return False
                        rebuilt_pd[dm_k] = dm_v
                if set(rebuilt_pd.keys()) != exp_doms or pd != rebuilt_pd:
                    return False
                summary_src_pd = rebuilt_pd
            # R9-03 / R10-01 / R10-02: Recompute FULL official summary via shared pure function using authoritative `auth_doms`
            # and verified upstream `summary_src_pd`!
            exp_summ = compute_ctrl_summary_s65n(pk, summary_src_pd, auth_doms)
            for sk, exp_v in exp_summ.items():
                got_v = summ.get(sk)
                if isinstance(exp_v, int) and not isinstance(exp_v, bool):
                    if not _exact_int(got_v, exp_v):
                        return False
                elif sk == 'max_anchor_sym_err_observed':
                    if (not _finite_num(got_v)) or float(got_v) != float(exp_v):
                        return False
                else:
                    if (not _finite_num(got_v)) or abs(float(got_v) - float(exp_v)) > 1e-12:
                        return False
            return _ecc_trace_clean(
                d.get('ecc_trace'),
                expected_final_uuid=(None if kind == 'cpu_merge' else proto.get('gpu_ref')),
                require_all_segments_closed=(pk != 'P3'),
                require_final_uuid=(kind != 'cpu_merge'),
                require_checkpoint=(pk == 'P3' and int(proto.get('online_native_steps_per_domain', 0)) >= 20000),
            )

        if kind == 'report':
            if not (
                d.get('stage') == job.get('expected_stage')
                and d.get('verified_match') is True
                and isinstance(d.get('local_head'), str) and len(d['local_head']) == 40
                and d.get('local_head') == d.get('remote_head')
            ):
                return False
            rep_rel = d.get('report_path')
            rep_sha = d.get('report_sha256')
            in_shas = d.get('input_artifacts_sha256')
            if not isinstance(rep_rel, str) or not rep_sha or not isinstance(in_shas, dict) or len(in_shas) == 0:
                return False
            rep_p = ROOT / rep_rel
            if not rep_p.exists() or _sha256_file(rep_p) != rep_sha:
                return False
            if not _validate_report_input_shas_s65n(in_shas, gates=gates, root_dir=ROOT, res_dir=RES_S65N):
                return False
            if jobs_by_id is not None:
                for dep_id in job.get('depends_on', []):
                    dep_j = jobs_by_id.get(dep_id)
                    if dep_j and dep_j.get('kind') != 'report':
                        dep_rel = str(Path(dep_j['expected_artifact']).relative_to(ROOT))
                        if dep_rel not in in_shas:
                            return False
            return True
    except Exception:
        return False
    return False


def _launch_pgid_path(exit_sentinel_path: Path) -> Path:
    return exit_sentinel_path.with_name(f'{exit_sentinel_path.name}.pgid.json')


def _launch_with_exit_sentinel(
    cmd: List[str],
    log_path: Path,
    exit_sentinel_path: Path,
    env: dict,
    job_token: str,
) -> Tuple[subprocess.Popen, Optional[int]]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pgid_path = _launch_pgid_path(exit_sentinel_path)
    for stale_p in (exit_sentinel_path, pgid_path):
        if stale_p.exists():
            stale_p.unlink()
    env_use = dict(env)
    env_use['S65N_JOB_TOKEN'] = str(job_token)
    quoted_cmd = ' '.join(shlex.quote(tok) for tok in cmd)
    tmp_p = str(pgid_path) + '.tmp'
    tmp_s = str(exit_sentinel_path) + '.tmp'
    # R7-02 / R8-02B: Persist wrapper PGID (`$$`) atomically as a MANDATORY PRECONDITION (`|| exit 97`) BEFORE
    # executing `quoted_cmd`, AND inside exit sentinel, so child processes NEVER start without persisted `pgid`!
    wrapper = (
        f'# {job_token}\n'
        f'(printf \'{{"pgid": %d, "token": "%s"}}\\n\' "$$" {shlex.quote(job_token)} > {shlex.quote(tmp_p)} && mv -f {shlex.quote(tmp_p)} {shlex.quote(str(pgid_path))}) || exit 97\n'
        f'{quoted_cmd}\n'
        f'RC=$?\n'
        f'printf \'{{"rc": %d, "pgid": %d, "finished_at": "%s", "token": "%s"}}\\n\' "$RC" "$$" "$(date \'+%Y-%m-%d %H:%M:%S +08\')" {shlex.quote(job_token)} > {shlex.quote(tmp_s)} && mv -f {shlex.quote(tmp_s)} {shlex.quote(str(exit_sentinel_path))}\n'
        f'exit $RC\n'
    )
    f_log = log_path.open('a', encoding='utf-8')
    p = subprocess.Popen(
        ['/bin/bash', '-c', wrapper, job_token],
        stdout=f_log, stderr=subprocess.STDOUT, env=env_use, cwd=str(ROOT), start_new_session=True,
    )
    f_log.close()
    ident = _read_proc_identity(p.pid)
    st_ticks = ident[0] if ident is not None else None
    return p, st_ticks


def _read_launch_pgid(exit_sentinel_path: Path, expected_token: Optional[str]) -> Optional[int]:
    """Read token-verified wrapper PGID persisted either before child launch (`.pgid.json`) or in exit sentinel (R7-02)."""
    if not expected_token:
        return None
    for cand in (_launch_pgid_path(exit_sentinel_path), exit_sentinel_path):
        if not cand.exists():
            continue
        try:
            d = json.loads(cand.read_text(encoding='utf-8'))
            if d.get('token') != str(expected_token):
                continue
            pg = d.get('pgid')
            if (not isinstance(pg, bool)) and isinstance(pg, int) and pg > 0:
                return int(pg)
        except Exception:
            continue
    return None


def _read_exit_sentinel(exit_sentinel_path: Path, expected_token: Optional[str]) -> Optional[int]:
    """Strictly require non-empty `expected_token` matching the sentinel's recorded `token`!"""
    if not expected_token or not exit_sentinel_path.exists():
        return None
    try:
        d = json.loads(exit_sentinel_path.read_text(encoding='utf-8'))
        if d.get('token') != str(expected_token):
            return None
        rc = d.get('rc')
        if isinstance(rc, bool) or not isinstance(rc, int):
            return None
        return int(rc)
    except Exception:
        return None


def _build_jobs_s65n(seed: int = 6501) -> List[dict]:
    jobs = []

    pred_arms = [
        ('E1a', 's65n_e1a_hist6_kin2passive_20k', 1),
        ('E1b', 's65n_e1b_hist6_zkin8_20k', 2),
        ('E2a', 's65n_e2a_hist6_pwsb_base_20k', 3),
        ('E2b', 's65n_e2b_actor_substep_hist6_pwsb_20k', 4),
    ]
    eval_ids = []
    for task_lbl, arm, prio in pred_arms:
        tr_id = f'{task_lbl}_train_{arm}'
        ev_id = f'{task_lbl}_eval_{arm}'
        eval_ids.append(ev_id)
        jobs.append(dict(
            id=tr_id, task=task_lbl, priority=prio, kind='train_wm',
            needs_gpu=True, min_free_mib=5600, est_vram_mib=4600, depends_on=[], codex_gate='R_PRED',
            expected_arm=arm, expected_seed=seed, expected_steps=20000,
            expected_artifact=str(CKPT_DIR_S65N / f'wm_s65n_{arm}_s{seed}.pt'),
            log_file=str(LOG_DIR_S65N / f'{tr_id}.log'),
            exit_sentinel=str(LOG_DIR_S65N / f'{tr_id}.exit.json'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65n_hist6_pwsb_ctrl.train_s65n',
                'train', '--arm', arm, '--bs-per-dom', '2', '--grad-accum', '8', '--no-skip-existing',
                '--seed', str(seed), '--device', 'cuda:0', '--gpu-uuid', '{GPU_UUID}',
            ],
        ))
        jobs.append(dict(
            id=ev_id, task=task_lbl, priority=prio, kind='eval_wm', is_ref_stage65m=False,
            needs_gpu=True, min_free_mib=3800, est_vram_mib=2500, depends_on=[tr_id], codex_gate='R_PRED',
            expected_arm=arm, expected_seed=seed,
            expected_artifact=str(RES_S65N / f'eval_wm_{arm}_s{seed}.json'),
            log_file=str(LOG_DIR_S65N / f'{ev_id}.log'),
            exit_sentinel=str(LOG_DIR_S65N / f'{ev_id}.exit.json'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65n_hist6_pwsb_ctrl.eval_s65n',
                '--arm', arm, '--seed', str(seed), '--device', 'cuda:0', '--gpu-uuid', '{GPU_UUID}',
            ],
        ))

    ref_arms = [
        't4_hist6_actor_abd_20k',
        't7_pwsb_dp8_abd_20k',
        't3_actor_substep_abd_20k',
        't3_base_combo_wide5x_20k',
    ]
    ref_eval_ids = []
    for r_i, r_arm in enumerate(ref_arms):
        rid = f'REF_eval_{r_arm}'
        ref_eval_ids.append(rid)
        jobs.append(dict(
            id=rid, task='REF', priority=12 + r_i, kind='eval_wm', is_ref_stage65m=True,
            needs_gpu=True, min_free_mib=3800, est_vram_mib=2500, depends_on=[], codex_gate='R_PRED',
            expected_arm=r_arm, expected_seed=seed,
            expected_artifact=str(RES_S65N / 'ref_evals' / f'eval_wm_{r_arm}_s{seed}.json'),
            log_file=str(LOG_DIR_S65N / f'{rid}.log'),
            exit_sentinel=str(LOG_DIR_S65N / f'{rid}.exit.json'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65n_hist6_pwsb_ctrl.eval_s65n',
                '--arm', r_arm, '--ref-stage65m', '--seed', str(seed), '--device', 'cuda:0', '--gpu-uuid', '{GPU_UUID}',
            ],
        ))

    dom_halves = [
        ('h0', ['fetch_push', 'fetch_slide', 'ogbench_single', 'ogbench_double']),
        ('h1', ['pusht', 'cw_pushing', 'cw_picking', 'cw_stacking2']),
    ]
    p1_sh_ids, p1_sh_paths = [], []
    for hi, (hlbl, d_sub) in enumerate(dom_halves):
        jid = f'CTRL_P1_hist6_{hlbl}'
        sp = CTRL_SHARD_DIR_S65N / f'ctrl_p1_hist6_gmmv2_{hlbl}_s{seed}.json'
        p1_sh_ids.append(jid)
        p1_sh_paths.append(str(sp))
        jobs.append(dict(
            id=jid, task='C3_P1', priority=5 + hi, kind='ctrl', protocol_kind='P1',
            needs_gpu=True, min_free_mib=3500, est_vram_mib=2500, depends_on=[], codex_gate='R_CTRL',
            expected_domains=d_sub, expected_tag='p1_hist6_gmmv2', expected_seed=seed,
            expected_artifact=str(sp),
            log_file=str(LOG_DIR_S65N / f'{jid}.log'),
            exit_sentinel=str(LOG_DIR_S65N / f'{jid}.exit.json'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65n_hist6_pwsb_ctrl.ctrl_s65n',
                'p1', '--tag', 'p1_hist6_gmmv2', '--domains', *d_sub,
                '--n-episodes', '50', '--num-samples', '300', '--num-elites', '30', '--n-iters', '6', '--pusht-n-iters', '8',
                '--seed', str(seed), '--device', 'cuda:0', '--gpu-uuid', '{GPU_UUID}', '--out-path', str(sp),
            ],
        ))
    p1_merged = RES_S65N / f'ctrl_p1_hist6_gmmv2_ep50_d8_s{seed}.json'
    jobs.append(dict(
        id='CTRL_P1_hist6_merge', task='C3_P1', priority=5, kind='cpu_merge', protocol_kind='P1',
        needs_gpu=False, min_free_mib=0, est_vram_mib=0, depends_on=p1_sh_ids, codex_gate='R_CTRL',
        expected_domains=list(OFFICIAL_DOMAINS_S54), expected_tag='p1_hist6_gmmv2', expected_seed=seed,
        expected_artifact=str(p1_merged),
        log_file=str(LOG_DIR_S65N / 'CTRL_P1_hist6_merge.log'),
        exit_sentinel=str(LOG_DIR_S65N / 'CTRL_P1_hist6_merge.exit.json'),
        cmd_template=[
            PYTHON_BIN, '-u', '-m', 'whatif.stage65n_hist6_pwsb_ctrl.ctrl_s65n',
            'merge', '--tag', 'p1_hist6_gmmv2', '--protocol-kind', 'P1',
            '--shards', *p1_sh_paths, '--out-path', str(p1_merged),
        ],
    ))

    calib_p = RES_S65N / 'calib' / f'p2_val_calib_hist6_a91ce306806e_s{seed}.json'
    jobs.append(dict(
        id='CTRL_P2_hist6_calib', task='C3_P2', priority=6, kind='calib',
        needs_gpu=True, min_free_mib=3200, est_vram_mib=2200, depends_on=[], codex_gate='R_CTRL',
        expected_seed=seed, expected_artifact=str(calib_p),
        log_file=str(LOG_DIR_S65N / 'CTRL_P2_hist6_calib.log'),
        exit_sentinel=str(LOG_DIR_S65N / 'CTRL_P2_hist6_calib.exit.json'),
        cmd_template=[
            PYTHON_BIN, '-u', '-m', 'whatif.stage65n_hist6_pwsb_ctrl.ctrl_s65n',
            'calib', '--seed', str(seed), '--device', 'cuda:0', '--gpu-uuid', '{GPU_UUID}',
        ],
    ))

    p2_sh_ids, p2_sh_paths = [], []
    for hi, (hlbl, d_sub) in enumerate(dom_halves):
        jid = f'CTRL_P2_hist6_{hlbl}'
        sp = CTRL_SHARD_DIR_S65N / f'ctrl_p2_hist6_gmmv2_{hlbl}_s{seed}.json'
        p2_sh_ids.append(jid)
        p2_sh_paths.append(str(sp))
        jobs.append(dict(
            id=jid, task='C3_P2', priority=7 + hi, kind='ctrl', protocol_kind='P2',
            needs_gpu=True, min_free_mib=3500, est_vram_mib=2500, depends_on=['CTRL_P2_hist6_calib'], codex_gate='R_CTRL',
            expected_domains=d_sub, expected_tag='p2_hist6_gmmv2', expected_seed=seed,
            expected_artifact=str(sp),
            log_file=str(LOG_DIR_S65N / f'{jid}.log'),
            exit_sentinel=str(LOG_DIR_S65N / f'{jid}.exit.json'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65n_hist6_pwsb_ctrl.ctrl_s65n',
                'p2', '--tag', 'p2_hist6_gmmv2', '--domains', *d_sub,
                '--n-events', '48', '--num-samples', '256', '--num-elites', '32', '--n-iters', '4',
                '--seed', str(seed), '--device', 'cuda:0', '--gpu-uuid', '{GPU_UUID}', '--out-path', str(sp),
            ],
        ))
    p2_merged = RES_S65N / f'ctrl_p2_hist6_gmmv2_ev48_d8_s{seed}.json'
    jobs.append(dict(
        id='CTRL_P2_hist6_merge', task='C3_P2', priority=7, kind='cpu_merge', protocol_kind='P2',
        needs_gpu=False, min_free_mib=0, est_vram_mib=0, depends_on=p2_sh_ids, codex_gate='R_CTRL',
        expected_domains=list(OFFICIAL_DOMAINS_S54), expected_tag='p2_hist6_gmmv2', expected_seed=seed,
        expected_artifact=str(p2_merged),
        log_file=str(LOG_DIR_S65N / 'CTRL_P2_hist6_merge.log'),
        exit_sentinel=str(LOG_DIR_S65N / 'CTRL_P2_hist6_merge.exit.json'),
        cmd_template=[
            PYTHON_BIN, '-u', '-m', 'whatif.stage65n_hist6_pwsb_ctrl.ctrl_s65n',
            'merge', '--tag', 'p2_hist6_gmmv2', '--protocol-kind', 'P2',
            '--shards', *p2_sh_paths, '--out-path', str(p2_merged),
        ],
    ))

    p3_configs = [
        dict(
            task='C3_P3_20k', tag='p3_hist6_noE4_6B_Ldef_on20k', base_prio=20,
            online_steps=20000, num_samples=128, num_elites=16, n_iters=4, pusht_n_iters=4, p1_aligned=False,
        ),
        dict(
            task='C4a_P3_P1bud', tag='p3_hist6_p1budget_noE4_6B_Ldef_on20k', base_prio=35,
            online_steps=20000, num_samples=300, num_elites=30, n_iters=6, pusht_n_iters=8, p1_aligned=True,
        ),
        dict(
            task='C4b_P3_50k', tag='p3_hist6_noE4_6B_Ldef_on50k', base_prio=50,
            online_steps=50000, num_samples=128, num_elites=16, n_iters=4, pusht_n_iters=4, p1_aligned=False,
        ),
    ]
    p3_merge_ids = {}
    for cfg in p3_configs:
        sh_ids, sh_paths = [], []
        for di, dom in enumerate(HEAVY_FIRST_DOMAINS_S65N):
            jid = f'CTRL_{cfg["task"]}_{dom}'
            sp = CTRL_SHARD_DIR_S65N / f'ctrl_{cfg["tag"]}_{dom}_s{seed}.json'
            sh_ids.append(jid)
            sh_paths.append(str(sp))
            cmd = [
                PYTHON_BIN, '-u', '-m', 'whatif.stage65n_hist6_pwsb_ctrl.ctrl_s65n',
                'p3', '--tag', cfg['tag'], '--domains', dom,
                '--online-native-steps', str(cfg['online_steps']), '--n-eval', '32',
                '--num-samples', str(cfg['num_samples']), '--num-elites', str(cfg['num_elites']),
                '--n-iters', str(cfg['n_iters']), '--pusht-n-iters', str(cfg['pusht_n_iters']),
                '--seed', str(seed), '--device', 'cuda:0', '--gpu-uuid', '{GPU_UUID}', '--out-path', str(sp),
            ]
            if cfg['p1_aligned']:
                cmd.append('--p1-budget-aligned')
            jobs.append(dict(
                id=jid, task=cfg['task'], priority=cfg['base_prio'] + di, kind='ctrl', protocol_kind='P3',
                needs_gpu=True, min_free_mib=(4200 if cfg['p1_aligned'] else 3400),
                est_vram_mib=(3200 if cfg['p1_aligned'] else 2400),
                depends_on=[], codex_gate='R_CTRL',
                expected_domains=[dom], expected_tag=cfg['tag'], expected_online_steps=cfg['online_steps'], expected_seed=seed,
                expected_artifact=str(sp),
                log_file=str(LOG_DIR_S65N / f'{jid}.log'),
                exit_sentinel=str(LOG_DIR_S65N / f'{jid}.exit.json'),
                cmd_template=cmd,
            ))
        mid = f'CTRL_{cfg["task"]}_merge'
        p3_merge_ids[cfg['task']] = mid
        merged_p = RES_S65N / f'ctrl_{cfg["tag"]}_n32_d8_s{seed}.json'
        jobs.append(dict(
            id=mid, task=cfg['task'], priority=cfg['base_prio'], kind='cpu_merge', protocol_kind='P3',
            needs_gpu=False, min_free_mib=0, est_vram_mib=0, depends_on=sh_ids, codex_gate='R_CTRL',
            expected_domains=list(OFFICIAL_DOMAINS_S54), expected_tag=cfg['tag'], expected_online_steps=cfg['online_steps'], expected_seed=seed,
            expected_artifact=str(merged_p),
            log_file=str(LOG_DIR_S65N / f'{mid}.log'),
            exit_sentinel=str(LOG_DIR_S65N / f'{mid}.exit.json'),
            cmd_template=[
                PYTHON_BIN, '-u', '-m', 'whatif.stage65n_hist6_pwsb_ctrl.ctrl_s65n',
                'merge', '--tag', cfg['tag'], '--protocol-kind', 'P3',
                '--shards', *sh_paths, '--out-path', str(merged_p),
            ],
        ))

    jobs.append(dict(
        id='REPORT_stage1_pred_abduct', task='REP1', priority=90, kind='report', expected_stage='stage1',
        needs_gpu=False, min_free_mib=0, est_vram_mib=0,
        depends_on=eval_ids + ref_eval_ids, codex_gate='R_PRED',
        expected_artifact=str(RES_S65N / 'report_stage1_pushed.json'),
        log_file=str(LOG_DIR_S65N / 'REPORT_stage1_pred_abduct.log'),
        exit_sentinel=str(LOG_DIR_S65N / 'REPORT_stage1_pred_abduct.exit.json'),
        cmd_template=[
            PYTHON_BIN, '-u', '-m', 'whatif.stage65n_hist6_pwsb_ctrl.report_and_push_s65n',
            'stage1', '--push',
        ],
    ))
    jobs.append(dict(
        id='REPORT_stage2_ctrl_item3', task='REP2', priority=92, kind='report', expected_stage='stage2',
        needs_gpu=False, min_free_mib=0, est_vram_mib=0,
        depends_on=['CTRL_P1_hist6_merge', 'CTRL_P2_hist6_merge', p3_merge_ids['C3_P3_20k']], codex_gate='R_CTRL',
        expected_artifact=str(RES_S65N / 'report_stage2_pushed.json'),
        log_file=str(LOG_DIR_S65N / 'REPORT_stage2_ctrl_item3.log'),
        exit_sentinel=str(LOG_DIR_S65N / 'REPORT_stage2_ctrl_item3.exit.json'),
        cmd_template=[
            PYTHON_BIN, '-u', '-m', 'whatif.stage65n_hist6_pwsb_ctrl.report_and_push_s65n',
            'stage2', '--push',
        ],
    ))
    jobs.append(dict(
        id='REPORT_final_all_items1to4', task='REP_FIN', priority=95, kind='report', expected_stage='final',
        needs_gpu=False, min_free_mib=0, est_vram_mib=0,
        depends_on=['REPORT_stage1_pred_abduct', 'REPORT_stage2_ctrl_item3', p3_merge_ids['C4a_P3_P1bud'], p3_merge_ids['C4b_P3_50k']],
        codex_gate=['R_PRED', 'R_CTRL'],
        expected_artifact=str(RES_S65N / 'report_final_pushed.json'),
        log_file=str(LOG_DIR_S65N / 'REPORT_final_all_items1to4.log'),
        exit_sentinel=str(LOG_DIR_S65N / 'REPORT_final_all_items1to4.exit.json'),
        cmd_template=[
            PYTHON_BIN, '-u', '-m', 'whatif.stage65n_hist6_pwsb_ctrl.report_and_push_s65n',
            'final', '--push',
        ],
    ))
    return jobs


def _write_manifest_and_progress(jobs: List[dict], state: dict, gpus: list, gates: dict, daemon_pid: Optional[int]):
    now_str = time.strftime('%Y-%m-%d %H:%M:%S +08')
    counts = {'DONE': 0, 'RUNNING': 0, 'PENDING': 0, 'FAILED': 0, 'BLOCKED_BY_UPSTREAM': 0}
    job_rows = {}
    for j in jobs:
        st = state.get(j['id'], {})
        s = st.get('status', 'PENDING')
        counts[s] = counts.get(s, 0) + 1
        job_rows[j['id']] = dict(
            task=j['task'],
            kind=j['kind'],
            status=s,
            pid=st.get('pid'),
            pgid=st.get('pgid'),
            gpu_index=st.get('gpu_index'),
            gpu_uuid=st.get('gpu_uuid'),
            retries=int(st.get('retries', 0)),
            codex_gate=j.get('codex_gate'),
            depends_on=j['depends_on'],
            expected_artifact=j['expected_artifact'],
            log_file=j['log_file'],
            started_at=st.get('started_at'),
            finished_at=st.get('finished_at'),
            last_rc=st.get('last_rc'),
            termination_unconfirmed=bool(st.get('termination_unconfirmed', False)),
            quarantine_failed=bool(st.get('quarantine_failed', False)),
            last_log=_tail_log_line(j['log_file']),
        )

    gate_status = {
        gn: dict(gates.get(gn, {}), cryptographically_verified=_gate_passed(gates, gn))
        for gn in ('R_PRED', 'R_CTRL')
    }
    manifest = dict(
        run_id='agy_hist6_pwsb_ctrl_20261229',
        updated_at=now_str,
        daemon_pid=daemon_pid,
        daemon_alive=_pid_alive(daemon_pid),
        seed=6501,
        models=dict(
            agy_model='gemini-4-neon-xhigh',
            codex_supervisor_model='gpt-6.3-astra',
            codex_supervisor_effort='xhigh',
            claude_invoked=False,
        ),
        hist6_controller_checkpoint=str(T4_HIST6_CKPT_S65M),
        codex_reviews=gate_status,
        counts=counts,
        gpus=gpus,
        jobs=job_rows,
    )
    _atomic_write_json(MANIFEST_PATH_S65N, manifest)

    md = [
        '# Stage 65n 新批次实验实时进度报告（中文）',
        '',
        f'- **最近更新时间**：`{now_str}`',
        f'- **常驻后台队列 PID**：`{daemon_pid}`（存活：`{_pid_alive(daemon_pid)}`）',
        f'- **公共清单文件**：`{MANIFEST_PATH_S65N}`',
        f'- **总体作业统计**：总计 `{len(jobs)}` 项 | 已完成 `{counts["DONE"]}` | 运行中 `{counts["RUNNING"]}` | 等待中 `{counts["PENDING"]}` | 失败 `{counts["FAILED"]}` | 上游阻断 `{counts["BLOCKED_BY_UPSTREAM"]}`',
        '',
        '## 1. 服务器 Codex 审查门禁（精确 `gpt-6.3-astra / xhigh`，强绑定源码与验证 SHA-256）',
        '',
        '| 审查批次 | 覆盖范围 | 实际模型 / 推理档 | 审查状态 | 源码/验证摘要绑定 | 审查报告 |',
        '|---|---|---|---|---|---|',
    ]
    for gname in ('R_PRED', 'R_CTRL'):
        g = gate_status.get(gname, {})
        md.append(
            f'| `{gname}` | {g.get("scope", "-")} | `{g.get("actual_model", "-")}` / `{g.get("actual_effort", "-")}` | '
            f'**{g.get("verdict", "PENDING")}** | `{"OK" if g.get("cryptographically_verified") else "UNVERIFIED"}` | `{g.get("report_path", "-")}` |'
        )
    md += [
        '',
        '## 2. 实时 GPU 健康与 ECC 状态（严格禁用 GPU 8，自动跳过 ECC 异常卡并实时监控在轨作业）',
        '',
        '| GPU | UUID | 已用显存 (MiB) | 空闲显存 (MiB) | Volatile 未纠正 ECC | Pending 重映射行 | 调度状态 |',
        '|---:|---|---:|---:|---:|---|---|',
    ]
    for g in gpus:
        ok = (int(g['index']) != 8) and bool(g.get('usable', False)) and bool(g.get('ecc_healthy', False))
        reason = '可用' if ok else f'跳过（{g.get("skip_reason", "forbidden/ecc")}）'
        md.append(
            f'| {g["index"]} | `{g["uuid"]}` | {g["mem_used_mib"]} | {g["mem_free_mib"]} | '
            f'{g["ecc_uncorr_volatile"]} | {g["remapped_rows_pending"]} | {reason} |'
        )
    md += [
        '',
        '## 3. 全量依赖作业状态（实时 PID / GPU / 最新日志）',
        '',
        '| 作业 ID | 任务 | 状态 | PID | GPU | 依赖 | 最新日志摘要 |',
        '|---|---|---|---|---|---|---|',
    ]
    for j in jobs:
        r = job_rows[j['id']]
        g_str = f'GPU {r["gpu_index"]}' if r['gpu_index'] is not None else ('CPU' if not j['needs_gpu'] else '-')
        dep_s = ', '.join(j['depends_on'][:3]) + ('...' if len(j['depends_on']) > 3 else '') if j['depends_on'] else '无'
        log_s = r['last_log'].replace('|', '/').replace('`', "'")[:130]
        md.append(f'| `{j["id"]}` | {j["task"]} | **{r["status"]}** | `{r["pid"] or "-"}` | {g_str} | {dep_s} | `{log_s}` |')

    _atomic_write_text(PROGRESS_MD_PATH_S65N, '\n'.join(md) + '\n')


def _quarantine_artifact(path: Path, reason: str, replace_fn: Callable = os.replace) -> Tuple[bool, Optional[str]]:
    if not path.exists():
        return True, None
    dst = path.with_name(f'{path.name}.quarantine_{reason}_{int(time.time())}')
    try:
        replace_fn(path, dst)
        return True, None
    except OSError as exc:
        return False, repr(exc)


def _handle_gpu_ecc_abort_for_job(
    j: dict,
    st: dict,
    procs: dict,
    reason: str,
    snapshot,
    max_retries: int,
    anomaly_dir: Path,
    replace_fn: Callable = os.replace,
    env_reader: Callable[[int], bytes] = _read_proc_environ_bytes,
):
    jid = j['id']
    anom_p = anomaly_dir / f'ecc_runtime_abort_{jid}_pid{st.get("pid")}_{int(time.time())}.json'
    _atomic_write_json(anom_p, dict(
        event='runtime_ecc_abort_by_queue',
        reason=reason,
        timestamp=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        job_id=jid,
        pid=st.get('pid'),
        pgid=st.get('pgid'),
        proc_starttime=st.get('proc_starttime'),
        proc_token=st.get('proc_token'),
        gpu_uuid=st.get('gpu_uuid'),
        gpu_snapshot=snapshot,
    ))
    p_obj = procs.get(jid)
    exited, term_detail = _safe_terminate_verified_job(
        p_obj, st.get('pid'), st.get('pgid'), st.get('proc_starttime'), st.get('proc_token'),
        wait_timeout_sec=15.0, env_reader=env_reader, scan_min_starttime=st.get('min_launch_starttime'),
    )
    q_ok, q_err = (True, None) if j.get('kind') == 'calib' else _quarantine_artifact(Path(j['expected_artifact']), 'ecc_abort', replace_fn=replace_fn)
    retries = int(st.get('retries', 0)) + 1
    st['retries'] = retries
    st['aborted_on_ecc'] = True
    st['last_err'] = f'{reason}:exited={exited}({term_detail}):quarantine={q_ok}({q_err})'

    if not exited:
        st['termination_unconfirmed'] = True
        st['status'] = 'FAILED'
        st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
    else:
        procs.pop(jid, None)
        st['termination_unconfirmed'] = False
        st['pid'] = None
        st['pgid'] = None
        st['proc_starttime'] = None
        st['proc_token'] = None
        st['gpu_index'] = None
        st['gpu_uuid'] = None
        if not q_ok:
            st['quarantine_failed'] = True
            st['status'] = 'FAILED'
            st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
        elif retries > int(max_retries):
            st['status'] = 'FAILED'
            st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
        else:
            st['status'] = 'PENDING'
    print(f'[QUEUE-S65N ECC ABORT] {jid} reason={reason} exited={exited}({term_detail}) q_ok={q_ok} status={st["status"]} -> {anom_p}', flush=True)


def _tick_query_gpus_or_abort(
    jobs: List[dict],
    state: dict,
    procs: dict,
    max_retries: int,
    anomaly_dir: Path,
    query_fn: Callable = query_all_gpus_s65l,
) -> Tuple[Optional[list], Optional[Path]]:
    try:
        return query_fn(), None
    except Exception as exc:
        anom_q = anomaly_dir / f'ecc_query_anomaly_{int(time.time())}.json'
        _atomic_write_json(anom_q, dict(
            event='gpu_ecc_query_exception',
            timestamp=time.strftime('%Y-%m-%d %H:%M:%S +08'),
            error=repr(exc),
        ))
        print(f'[QUEUE-S65N QUERY EXCEPTION] {exc!r} -> {anom_q}; aborting owned GPU jobs safely!', flush=True)
        for j in jobs:
            st = state[j['id']]
            if st['status'] in ('RUNNING', 'LAUNCHING') and j['needs_gpu']:
                _handle_gpu_ecc_abort_for_job(j, st, procs, f'ecc_query_err:{exc!r}', None, max_retries, anomaly_dir)
        return None, anom_q


def _current_boot_jiffies() -> Optional[int]:
    """Read our own process's `/proc/self/stat` starttime as a safe monotonic floor before spawning a child."""
    try:
        p = _parse_proc_stat(os.getpid())
        return int(p[2]) if p is not None else None
    except OSError:
        return None


def _quarantine_failed_job_artifacts_s65n(
    j: dict,
    rc: Optional[int],
    replace_fn: Callable = os.replace,
) -> Tuple[bool, Optional[str]]:
    """Quarantine unverified/failed final artifacts (never touching immutable fitted `calib` cache!) AND immediately
    quarantine any unrecoverable/corrupt `.resume.pt` after a non-zero `train_wm` failure (R7-01/R8-01/§5.3)."""
    if j.get('kind') == 'calib':
        return True, None
    q_ok, q_err = _quarantine_artifact(Path(j['expected_artifact']), f'rc_{rc}', replace_fn=replace_fn)
    if q_ok and j.get('kind') == 'train_wm':
        res_fail_p = Path(j['expected_artifact']).with_suffix('.resume.pt')
        if res_fail_p.exists():
            try:
                import torch as _torch_rf
                from whatif.stage65n_hist6_pwsb_ctrl.train_s65n import (
                    _resume_ckpt_valid_for_launch_s65n,
                    expected_train_fingerprint_s65n,
                )
                _rk_f = _torch_rf.load(res_fail_p, map_location='cpu', weights_only=False)
                _fp_f = expected_train_fingerprint_s65n(
                    j.get('expected_arm'), seed=int(j.get('expected_seed', 6501)), steps=int(j.get('expected_steps', 20000)),
                )
                if not _resume_ckpt_valid_for_launch_s65n(
                    _rk_f, _fp_f, int(j.get('expected_steps', 20000)), allow_full_step=False, require_cuda_rng=True,
                ):
                    q_ok, q_err = _quarantine_artifact(res_fail_p, f'fail_invalid_resume_rc_{rc}', replace_fn=replace_fn)
            except Exception:
                q_ok, q_err = _quarantine_artifact(res_fail_p, f'fail_corrupt_resume_rc_{rc}', replace_fn=replace_fn)
    return q_ok, q_err


def _recover_launching_job(
    j: dict,
    st: dict,
    gates: dict,
    jobs_by_id: Dict[str, dict],
    max_retries: int = 6,
    artifact_validator: Callable = _artifact_valid,
    gate_validator: Callable = _gate_passed,
    env_reader: Callable[[int], bytes] = _read_proc_environ_bytes,
    stat_reader: Callable[[int], Optional[Tuple[str, int, int]]] = _parse_proc_stat,
    token_scanner: Optional[Callable] = None,
):
    """Cleanly recover a job interrupted in pre-spawn `LAUNCHING` state across daemon crash (R3-06/R5-03/R7-02/R8-02/R8-04):
      1) ALWAYS read & audit persisted original `launch_pgid` (G_0) FIRST — BEFORE token scan — so even if a `setsid`
         worker in G_1 holds the token, ANY live `NO_MATCH`/`UNREADABLE` member in G_0 immediately fails conservatively!
      2) When adopting `RUNNING` from `token_scanner`, preserve original `pgid = launch_pgid` (G_0) so G_0 is NEVER
         overwritten by detached G_1!
      3) Retries token scan on vanish-race (`FileNotFoundError`/`ProcessLookupError`) so an exited clean job adopts `DONE`.
    """
    tok = st.get('proc_token')
    ex_p = Path(j['exit_sentinel'])
    launch_pgid = _read_launch_pgid(ex_p, tok)
    pg_live0: List[int] = []
    if launch_pgid is not None:
        pg_l, pg_u = _scan_live_pgid_procs(launch_pgid)
        if pg_l is None or pg_u:
            st['termination_unconfirmed'] = True
            st['pgid'] = int(launch_pgid)
            st['status'] = 'FAILED'
            st['last_err'] = 'launching_recovery_pgid_scan_unreadable'
            st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
            return
        pg_live0 = list(pg_l)
        for cp in pg_live0:
            es = _pid_has_job_token_env_state(cp, tok, env_reader=env_reader)
            if es in ('NO_MATCH', 'UNREADABLE'):
                st['termination_unconfirmed'] = True
                st['pgid'] = int(launch_pgid)
                st['status'] = 'FAILED'
                st['last_err'] = f'launching_recovery_pgid_unknown_member:{es}'
                st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                return

    scan_fn = token_scanner if token_scanner is not None else (
        lambda: _find_live_pids_by_job_token(tok, min_starttime=st.get('min_launch_starttime'), env_reader=env_reader)
    )
    for _attempt in range(3):
        tok_pids, tok_unr = scan_fn()
        if tok_unr or tok_pids is None:
            st['termination_unconfirmed'] = True
            if launch_pgid is not None:
                st['pgid'] = int(launch_pgid)
            st['status'] = 'FAILED'
            st['last_err'] = 'launching_recovery_proc_unreadable'
            st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
            return
        if not tok_pids:
            break
        lead = tok_pids[0]
        try:
            parsed = stat_reader(lead)
        except (FileNotFoundError, ProcessLookupError):
            continue
        except (OSError, ValueError):
            st['termination_unconfirmed'] = True
            if launch_pgid is not None:
                st['pgid'] = int(launch_pgid)
            st['status'] = 'FAILED'
            st['last_err'] = 'launching_recovery_stat_unreadable'
            st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
            return
        if parsed is None:
            st['termination_unconfirmed'] = True
            if launch_pgid is not None:
                st['pgid'] = int(launch_pgid)
            st['status'] = 'FAILED'
            st['last_err'] = 'launching_recovery_stat_unparseable'
            st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
            return
        if parsed[0] == 'Z':
            continue
        # R9-01 / R9-02: NEVER infer original `pgid` from a detached token-matched process when `launch_pgid` is missing!
        if launch_pgid is None:
            launch_pgid = _read_launch_pgid(ex_p, tok)
            if launch_pgid is None and (not ex_p.exists()) and (not _launch_pgid_path(ex_p).exists()):
                time.sleep(0.05)
                launch_pgid = _read_launch_pgid(ex_p, tok)
            if launch_pgid is None:
                st['termination_unconfirmed'] = True
                st['status'] = 'FAILED'
                st['last_err'] = 'launching_recovery_missing_verified_pgid_with_live_token'
                st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                return
        # Re-verify original G_0 hasn't gained an unknown member before marking RUNNING; ALWAYS keep pgid = G_0!
        pg_l2, pg_u2 = _scan_live_pgid_procs(launch_pgid)
        if pg_l2 is None or pg_u2 or any(
            _pid_has_job_token_env_state(cp, tok, env_reader=env_reader) in ('NO_MATCH', 'UNREADABLE') for cp in pg_l2
        ):
            st['termination_unconfirmed'] = True
            st['pgid'] = int(launch_pgid)
            st['status'] = 'FAILED'
            st['last_err'] = 'launching_recovery_pgid_unknown_member_recheck'
            st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
            return
        st['status'] = 'RUNNING'
        st['pid'] = int(lead)
        st['pgid'] = int(launch_pgid)
        st['proc_starttime'] = int(parsed[2])
        return
    else:
        st['termination_unconfirmed'] = True
        if launch_pgid is not None:
            st['pgid'] = int(launch_pgid)
        st['status'] = 'FAILED'
        st['last_err'] = 'launching_recovery_race_exhausted'
        st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
        return

    # Token scan returned empty: re-check original G_0 (or fail if sentinel/.pgid exists without valid pgid!)
    if launch_pgid is not None:
        pg_l3, pg_u3 = _scan_live_pgid_procs(launch_pgid)
        if pg_l3 is None or pg_u3 or pg_l3:
            st['termination_unconfirmed'] = True
            st['pgid'] = int(launch_pgid)
            st['status'] = 'FAILED'
            st['last_err'] = 'launching_recovery_pgid_still_active_or_unreadable'
            st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
            return
    elif ex_p.exists() or _launch_pgid_path(ex_p).exists():
        st['termination_unconfirmed'] = True
        st['status'] = 'FAILED'
        st['last_err'] = 'launching_recovery_missing_verified_pgid'
        st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
        return

    rc = _read_exit_sentinel(ex_p, tok)
    if rc == 0 and gate_validator(gates, j.get('codex_gate')) and artifact_validator(j, jobs_by_id):
        st['status'] = 'DONE'
        st['last_rc'] = 0
        st['invalidated_reason'] = None
        st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
        return

    q_ok, q_err = _quarantine_failed_job_artifacts_s65n(j, rc)
    retries = int(st.get('retries', 0)) + 1
    st['retries'] = retries
    st['last_rc'] = rc
    st['pid'] = None
    st['pgid'] = None
    st['proc_starttime'] = None
    st['proc_token'] = None
    st['gpu_index'] = None
    st['gpu_uuid'] = None
    if (not q_ok) or retries > int(max_retries):
        st['quarantine_failed'] = (not q_ok)
        st['status'] = 'FAILED'
        st['last_err'] = f'launching_recovery_failed:rc={rc}:q_ok={q_ok}({q_err})'
        st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
    else:
        st['status'] = 'PENDING'


def _reconcile_downstream_and_adoption(
    jobs: List[dict],
    state: dict,
    gates: dict,
    jobs_by_id: Dict[str, dict],
    artifact_validator: Callable = _artifact_valid,
    gate_validator: Callable = _gate_passed,
):
    """Enforce DAG consistency (R3-06 / R5-03):
      1) Validate every `DONE` job's `invalidated_reason is None`, gate, token-bound `rc == 0` sentinel, AND deep artifact.
      2) Recursively invalidate ANY `DONE` downstream whose upstream dependency is NOT `DONE`!
      3) Recursively block ANY `PENDING` downstream whose upstream is `FAILED` or `BLOCKED_BY_UPSTREAM`.
      4) Adopt pre-existing `PENDING` artifacts ONLY when `invalidated_reason is None`, gate passes, all deps `DONE`,
         never failed/aborted, persisted `proc_token` matches a `rc == 0` exit sentinel on disk, AND deep artifact valid!
    """
    for j in jobs:
        st = state[j['id']]
        if st.get('status') == 'DONE':
            sent_rc = _read_exit_sentinel(Path(j['exit_sentinel']), st.get('proc_token'))
            if (
                st.get('invalidated_reason') is not None
                or sent_rc != 0
                or (not gate_validator(gates, j.get('codex_gate')))
                or (not artifact_validator(j, jobs_by_id))
            ):
                st['status'] = 'PENDING'
                st['finished_at'] = None
                st['invalidated_reason'] = st.get('invalidated_reason') or 'self_gate_sentinel_or_artifact_invalid'

    changed = True
    while changed:
        changed = False
        for j in jobs:
            st = state[j['id']]
            if st.get('status') == 'DONE':
                bad_deps = [dep for dep in j['depends_on'] if state.get(dep, {}).get('status') != 'DONE']
                if bad_deps:
                    st['status'] = 'PENDING'
                    st['finished_at'] = None
                    st['invalidated_reason'] = f'upstream_not_done:{",".join(bad_deps)}'
                    changed = True

    changed = True
    while changed:
        changed = False
        for j in jobs:
            st = state[j['id']]
            if st.get('status') == 'PENDING':
                if any(state.get(dep, {}).get('status') in ('FAILED', 'BLOCKED_BY_UPSTREAM') for dep in j['depends_on']):
                    st['status'] = 'BLOCKED_BY_UPSTREAM'
                    st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                    changed = True

    for j in jobs:
        st = state[j['id']]
        if st.get('status') != 'PENDING':
            continue
        if st.get('invalidated_reason') is not None:
            continue
        if int(st.get('retries', 0)) > 0 or st.get('aborted_on_ecc') is True or st.get('last_rc') not in (None, 0):
            continue
        if not gate_validator(gates, j.get('codex_gate')):
            continue
        if not all(state.get(dep, {}).get('status') == 'DONE' for dep in j['depends_on']):
            continue
        tok = st.get('proc_token')
        if not tok or _read_exit_sentinel(Path(j['exit_sentinel']), tok) != 0:
            continue
        if artifact_validator(j, jobs_by_id):
            st['status'] = 'DONE'
            st['last_rc'] = 0
            st['finished_at'] = st.get('finished_at') or time.strftime('%Y-%m-%d %H:%M:%S +08')


def _prelaunch_quarantine_if_present(j: dict, st: dict, replace_fn: Callable = os.replace) -> bool:
    """Quarantine any unverified pre-existing final artifact (AND any stale full-step `.resume.pt` >= target steps!)
    before spawning a fresh run (closes B04-3 & R5-04 indirect reuse while preserving legitimate mid-training resume!)."""
    if j.get('kind') == 'calib':
        return True
    art_p = Path(j['expected_artifact'])
    if art_p.exists():
        q_ok, q_err = _quarantine_artifact(art_p, 'prelaunch_unverified', replace_fn=replace_fn)
        if not q_ok:
            st['quarantine_failed'] = True
            st['status'] = 'FAILED'
            st['last_err'] = f'prelaunch_quarantine_failed:{q_err}'
            st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
            return False
    if j.get('kind') == 'train_wm':
        res_p = art_p.with_suffix('.resume.pt')
        if res_p.exists():
            try:
                import torch
                from whatif.stage65n_hist6_pwsb_ctrl.train_s65n import (
                    _resume_ckpt_valid_for_launch_s65n,
                    expected_train_fingerprint_s65n,
                )
                rk = torch.load(res_p, map_location='cpu', weights_only=False)
                arm_nm = j.get('expected_arm')
                exp_seed = int(j.get('expected_seed', 6501))
                exp_steps = int(j.get('expected_steps', 20000))
                exp_fp = j.get('_override_expected_fp') or expected_train_fingerprint_s65n(arm_nm, seed=exp_seed, steps=exp_steps)
                if not _resume_ckpt_valid_for_launch_s65n(rk, exp_fp, exp_steps, allow_full_step=False, require_cuda_rng=True):
                    q_ok, q_err = _quarantine_artifact(res_p, 'prelaunch_invalid_resume', replace_fn=replace_fn)
                    if not q_ok:
                        st['quarantine_failed'] = True
                        st['status'] = 'FAILED'
                        st['last_err'] = f'prelaunch_resume_quarantine_failed:{q_err}'
                        st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                        return False
            except Exception:
                q_ok, q_err = _quarantine_artifact(res_p, 'prelaunch_corrupt_resume', replace_fn=replace_fn)
                if not q_ok:
                    st['quarantine_failed'] = True
                    st['status'] = 'FAILED'
                    st['last_err'] = f'prelaunch_corrupt_resume_quarantine_failed:{q_err}'
                    st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                    return False
    return True


def _select_best_gpu_for_job_s65n(
    job: dict,
    gpus: List[dict],
    our_jobs_per_gpu: Dict[str, int],
    train_wm_gpus: set,
    recent_gpu_resv: Dict[str, List[Tuple[float, float]]],
) -> Optional[dict]:
    """Select the healthiest, least-contended GPU for `job`.
    - Strictly excludes GPU 8 (confirmed hardware CUDA_ERROR_ECC_UNCORRECTABLE=214 on live probe) and any ECC-fault GPU
      (e.g., GPU 2 with volatile_uncorr>0 / pending remapped rows).
    - Keeps `train_wm` strictly exclusive among Stage 65n jobs (`max_ours_on_card=1`) and prefers lowest `util_pct` then
      highest free VRAM.
    - For non-`train_wm` jobs (`eval_wm`, `ctrl`, `calib`), strictly prefers GPUs NOT running `train_wm` first, then
      fewest our jobs, lowest `util_pct`, and highest free VRAM.
    """
    cands = []
    for g in gpus:
        if int(g['index']) == 8 or (not bool(g.get('usable', False))) or (not bool(g.get('ecc_healthy', False))):
            continue
        u = g['uuid']
        soft_resv = sum(mb for (_, mb) in recent_gpu_resv.get(u, []))
        eff_free = float(g['mem_free_mib']) - float(soft_resv)
        n_ours = our_jobs_per_gpu.get(u, 0)
        max_ours_on_card = 1 if job['kind'] == 'train_wm' else 2
        if eff_free >= float(job['min_free_mib']) and n_ours < max_ours_on_card:
            has_train = 1 if (job['kind'] != 'train_wm' and u in train_wm_gpus) else 0
            util_i = int(g.get('util_pct', 0))
            cands.append((has_train, n_ours, util_i, -eff_free, g))
    if not cands:
        return None
    cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    return cands[0][4]


def _read_exit_sentinel_finished_at(exit_sentinel_path: Path, expected_token: Optional[str]) -> Optional[str]:
    """Read token-verified `finished_at` string from exit sentinel JSON, or None if unavailable."""
    if not expected_token or not exit_sentinel_path.exists():
        return None
    try:
        d = json.loads(exit_sentinel_path.read_text(encoding='utf-8'))
        if d.get('token') != str(expected_token):
            return None
        fa = d.get('finished_at')
        return str(fa) if isinstance(fa, str) and fa.strip() else None
    except Exception:
        return None


def _recover_unconfirmed_failed_jobs(
    jobs: List[dict],
    state: dict,
    gates: dict,
    jobs_by_id: Dict[str, dict],
    artifact_validator: Callable = _artifact_valid,
    gate_validator: Callable = _gate_passed,
    env_reader: Callable[[int], bytes] = _read_proc_environ_bytes,
) -> dict:
    """Re-audit historical `FAILED` + `termination_unconfirmed=True` jobs (excluding ECC aborts) on daemon startup:
      - Strictly requires full verified identity BEFORE inspection: non-empty `proc_token`, positive int `pid`,
        positive int `proc_starttime`, AND verified original `pgid` (from persisted positive int `st['pgid']`, or
        token-bound `_read_launch_pgid(exit_sentinel, tok)` — NEVER falls back `pgid` to detached `pid`!).
      - If whole-job identity now verifies `ALIVE`: restore `RUNNING` tracking (so active GPUs are counted and never
        overbooked!) while clearing `termination_unconfirmed`/`last_err`/`finished_at`.
      - If whole-job identity verifies `EXITED`: check token-bound exit sentinel (`rc == 0`), Codex gate, and deep
        artifact validator -> adopt `DONE` cleanly (using exit sentinel's real `finished_at`, never stale failed ts!);
        otherwise retain `FAILED` (never silently re-spawn!).
      - If identity incomplete or still `UNCONFIRMED`: strictly retain `FAILED` + `termination_unconfirmed=True`!
    """
    summary = dict(restored_running=[], adopted_done=[], exited_failed=[], still_unconfirmed=[])
    for j in jobs:
        jid = j['id']
        st = state.get(jid)
        if not isinstance(st, dict):
            continue
        if st.get('status') != 'FAILED' or st.get('termination_unconfirmed') is not True:
            continue
        if st.get('aborted_on_ecc') is True:
            continue
        tok = st.get('proc_token')
        pid_v = st.get('pid')
        pst_v = st.get('proc_starttime')
        if (
            not isinstance(tok, str) or not tok
            or isinstance(pid_v, bool) or not isinstance(pid_v, int) or pid_v <= 0
            or isinstance(pst_v, bool) or not isinstance(pst_v, int) or pst_v <= 0
        ):
            summary['still_unconfirmed'].append(jid)
            continue
        pg_v = st.get('pgid')
        ex_p = Path(j['exit_sentinel'])
        if (not isinstance(pg_v, bool)) and isinstance(pg_v, int) and pg_v > 0:
            eff_pgid = int(pg_v)
        else:
            eff_pgid = _read_launch_pgid(ex_p, tok)
            if eff_pgid is None:
                summary['still_unconfirmed'].append(jid)
                print(
                    f'[QUEUE-S65N RECOVER MISSING-PGID] {jid} missing verified original pgid -> keeping FAILED + termination_unconfirmed=True',
                    flush=True,
                )
                continue
        grp_state, active_pids = _inspect_job_group_state(
            None, int(pid_v), int(eff_pgid), int(pst_v), tok,
            env_reader=env_reader, scan_min_starttime=st.get('min_launch_starttime'),
        )
        if grp_state == 'ALIVE':
            st['status'] = 'RUNNING'
            st['pgid'] = int(eff_pgid)
            st['termination_unconfirmed'] = False
            st['last_err'] = None
            st['finished_at'] = None
            summary['restored_running'].append(jid)
            print(
                f'[QUEUE-S65N RECOVER ALIVE] {jid} pid={pid_v} pgid={eff_pgid} active={active_pids} gpu={st.get("gpu_index")} -> RUNNING',
                flush=True,
            )
        elif grp_state == 'EXITED':
            rc = _read_exit_sentinel(ex_p, tok)
            if rc == 0 and gate_validator(gates, j.get('codex_gate')) and artifact_validator(j, jobs_by_id):
                st['status'] = 'DONE'
                st['pgid'] = int(eff_pgid)
                st['last_rc'] = 0
                st['termination_unconfirmed'] = False
                st['quarantine_failed'] = False
                st['invalidated_reason'] = None
                st['last_err'] = None
                st['finished_at'] = _read_exit_sentinel_finished_at(ex_p, tok) or time.strftime('%Y-%m-%d %H:%M:%S +08')
                summary['adopted_done'].append(jid)
                print(f'[QUEUE-S65N RECOVER DONE] {jid} rc=0 finished_at={st["finished_at"]} artifact_valid=True -> DONE', flush=True)
            else:
                st['pgid'] = int(eff_pgid)
                st['last_rc'] = rc
                st['termination_unconfirmed'] = False
                st['last_err'] = f'recovered_exited_invalid_or_nonzero:rc={rc}'
                summary['exited_failed'].append(jid)
                print(f'[QUEUE-S65N RECOVER EXITED-FAIL] {jid} rc={rc} -> keeping FAILED', flush=True)
        else:
            summary['still_unconfirmed'].append(jid)
            print(f'[QUEUE-S65N RECOVER STILL-UNCONFIRMED] {jid} -> keeping FAILED + termination_unconfirmed=True', flush=True)
    return summary


def run_queue_loop(seed: int = 6501, poll_sec: int = 15, max_retries: int = 6):
    RES_S65N.mkdir(parents=True, exist_ok=True)
    LOG_DIR_S65N.mkdir(parents=True, exist_ok=True)
    CTRL_SHARD_DIR_S65N.mkdir(parents=True, exist_ok=True)

    lock_f = QUEUE_LOCK_PATH_S65N.open('w')
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('[QUEUE-S65N] Another instance already holds lock; exiting cleanly.', flush=True)
        return

    jobs = _build_jobs_s65n(seed=seed)
    jobs_by_id = {j['id']: j for j in jobs}
    state = json.loads(STATE_PATH_S65N.read_text(encoding='utf-8')) if STATE_PATH_S65N.exists() else {}
    gates0 = _load_codex_gates()
    for j in jobs:
        st = state.setdefault(j['id'], dict(status='PENDING', retries=0))
        if st.get('status') == 'BLOCKED_BY_UPSTREAM':
            st['status'] = 'PENDING'
        if st.get('status') == 'LAUNCHING':
            _recover_launching_job(j, st, gates0, jobs_by_id, max_retries=max_retries)

    _recover_unconfirmed_failed_jobs(jobs, state, gates0, jobs_by_id)
    _reconcile_downstream_and_adoption(jobs, state, gates0, jobs_by_id)

    procs = {}
    recent_gpu_resv = {}
    daemon_pid = os.getpid()

    while True:
        gates = _load_codex_gates()
        now_t = time.monotonic()

        gpus, _ = _tick_query_gpus_or_abort(jobs, state, procs, max_retries, RES_S65N)
        if gpus is None:
            _atomic_write_json(STATE_PATH_S65N, state)
            time.sleep(int(poll_sec))
            continue

        gpu_by_uuid = {g['uuid']: g for g in gpus}
        for u in list(recent_gpu_resv.keys()):
            recent_gpu_resv[u] = [(t0, mb) for (t0, mb) in recent_gpu_resv[u] if (now_t - t0) < 75.0]

        for j in jobs:
            jid = j['id']
            st = state[jid]
            if st['status'] == 'RUNNING' and j['needs_gpu'] and st.get('gpu_uuid'):
                g_live = gpu_by_uuid.get(st['gpu_uuid'])
                bad_gpu = (
                    g_live is None
                    or int(g_live['index']) == 8
                    or (not bool(g_live.get('usable', False)))
                    or (not bool(g_live.get('ecc_healthy', False)))
                )
                if bad_gpu:
                    _handle_gpu_ecc_abort_for_job(j, st, procs, f'gpu_unhealthy:{st.get("gpu_uuid")}', g_live, max_retries, RES_S65N)

        for j in jobs:
            jid = j['id']
            st = state[jid]
            if st['status'] != 'RUNNING':
                continue
            p_obj = procs.get(jid)
            grp_state, _ = _inspect_job_group_state(
                p_obj, st.get('pid'), st.get('pgid'), st.get('proc_starttime'), st.get('proc_token'),
                scan_min_starttime=st.get('min_launch_starttime'),
            )
            if grp_state == 'ALIVE':
                continue
            if grp_state == 'UNCONFIRMED':
                st['termination_unconfirmed'] = True
                st['status'] = 'FAILED'
                st['last_err'] = 'process_identity_unconfirmed_during_reconcile'
                st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                print(f'[QUEUE-S65N UNCONFIRMED] {jid}: identity unconfirmed, refusing to clear or retry!', flush=True)
                continue

            rc = p_obj.returncode if (p_obj is not None and p_obj.poll() is not None) else _read_exit_sentinel(Path(j['exit_sentinel']), st.get('proc_token'))
            procs.pop(jid, None)
            if rc == 0 and _gate_passed(gates, j.get('codex_gate')) and _artifact_valid(j, jobs_by_id):
                st['status'] = 'DONE'
                st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                st['last_rc'] = 0
                st['aborted_on_ecc'] = False
                st['termination_unconfirmed'] = False
                st['quarantine_failed'] = False
                st['invalidated_reason'] = None
            else:
                q_ok, q_err = (True, None)
                if rc != 0:
                    q_ok, q_err = _quarantine_failed_job_artifacts_s65n(j, rc)
                retries = int(st.get('retries', 0)) + 1
                log_tail = _tail_log_line(j['log_file'])
                st['retries'] = retries
                st['last_rc'] = rc
                st['last_err'] = f'{log_tail} | quarantine={q_ok}({q_err})' if not q_ok else log_tail
                st['pid'] = None
                st['pgid'] = None
                st['proc_starttime'] = None
                st['proc_token'] = None
                st['gpu_index'] = None
                st['gpu_uuid'] = None
                if (not q_ok) or retries > int(max_retries):
                    st['quarantine_failed'] = (not q_ok)
                    st['status'] = 'FAILED'
                    st['finished_at'] = time.strftime('%Y-%m-%d %H:%M:%S +08')
                    print(f'[QUEUE-S65N FAILED] {jid} rc={rc} q_ok={q_ok} tail={log_tail}', flush=True)
                else:
                    st['status'] = 'PENDING'
                    print(f'[QUEUE-S65N RETRY {retries}/{max_retries}] {jid} rc={rc} tail={log_tail}', flush=True)

        _reconcile_downstream_and_adoption(jobs, state, gates, jobs_by_id)

        n_running_cpu = sum(1 for j in jobs if (not j['needs_gpu']) and state[j['id']]['status'] == 'RUNNING')
        our_jobs_per_gpu = {}
        train_wm_gpus = set()
        for j in jobs:
            st = state[j['id']]
            if st['status'] == 'RUNNING' and st.get('gpu_uuid'):
                our_jobs_per_gpu[st['gpu_uuid']] = our_jobs_per_gpu.get(st['gpu_uuid'], 0) + 1
                if j['kind'] == 'train_wm':
                    train_wm_gpus.add(st['gpu_uuid'])

        ready_jobs = []
        for j in sorted(jobs, key=lambda x: x['priority']):
            st = state[j['id']]
            if st['status'] != 'PENDING':
                continue
            if not _gate_passed(gates, j.get('codex_gate')):
                continue
            if not all(state.get(dep, {}).get('status') == 'DONE' for dep in j['depends_on']):
                continue
            ready_jobs.append(j)

        for j in ready_jobs:
            jid = j['id']
            token = f'S65N_JOB_{jid}_try{int(state[jid].get("retries", 0))}_{int(time.time())}'
            if not j['needs_gpu']:
                if n_running_cpu >= 2:
                    continue
                launch_floor = _current_boot_jiffies()
                if launch_floor is None:
                    print(f'[QUEUE-S65N LAUNCH DEFER CPU] {jid} cannot read /proc/self/stat boot jiffies; deferring safely.', flush=True)
                    continue
                if not _prelaunch_quarantine_if_present(j, state[jid]):
                    _atomic_write_json(STATE_PATH_S65N, state)
                    continue
                state[jid].update(
                    status='LAUNCHING', proc_token=token, min_launch_starttime=int(launch_floor),
                    gpu_index=None, gpu_uuid=None,
                    aborted_on_ecc=False, invalidated_reason=None,
                    started_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
                )
                _atomic_write_json(STATE_PATH_S65N, state)
                env = _base_env(None, omp_threads=4, job_token=token)
                p, st_ticks = _launch_with_exit_sentinel(list(j['cmd_template']), Path(j['log_file']), Path(j['exit_sentinel']), env, token)
                procs[jid] = p
                state[jid].update(status='RUNNING', pid=int(p.pid), pgid=int(p.pid), proc_starttime=st_ticks)
                _atomic_write_json(STATE_PATH_S65N, state)
                n_running_cpu += 1
                print(f'[QUEUE-S65N LAUNCH CPU] {jid} pid={p.pid}', flush=True)
                continue

            chosen = _select_best_gpu_for_job_s65n(j, gpus, our_jobs_per_gpu, train_wm_gpus, recent_gpu_resv)
            if chosen is None:
                continue
            gpu_uuid = chosen['uuid']
            gpu_idx = int(chosen['index'])

            launch_floor = _current_boot_jiffies()
            if launch_floor is None:
                print(f'[QUEUE-S65N LAUNCH DEFER GPU {gpu_idx}] {jid} cannot read /proc/self/stat boot jiffies; deferring safely.', flush=True)
                continue
            if not _prelaunch_quarantine_if_present(j, state[jid]):
                _atomic_write_json(STATE_PATH_S65N, state)
                continue
            state[jid].update(
                status='LAUNCHING', proc_token=token, min_launch_starttime=int(launch_floor),
                gpu_index=gpu_idx, gpu_uuid=gpu_uuid,
                aborted_on_ecc=False, invalidated_reason=None,
                started_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
            )
            _atomic_write_json(STATE_PATH_S65N, state)
            env = _base_env(gpu_uuid, omp_threads=4, job_token=token)
            cmd = [gpu_uuid if tok == '{GPU_UUID}' else tok for tok in j['cmd_template']]
            p, st_ticks = _launch_with_exit_sentinel(cmd, Path(j['log_file']), Path(j['exit_sentinel']), env, token)
            procs[jid] = p
            state[jid].update(status='RUNNING', pid=int(p.pid), pgid=int(p.pid), proc_starttime=st_ticks)
            _atomic_write_json(STATE_PATH_S65N, state)
            recent_gpu_resv.setdefault(gpu_uuid, []).append((now_t, float(j['est_vram_mib'])))
            our_jobs_per_gpu[gpu_uuid] = our_jobs_per_gpu.get(gpu_uuid, 0) + 1
            if j['kind'] == 'train_wm':
                train_wm_gpus.add(gpu_uuid)
            print(f'[QUEUE-S65N LAUNCH GPU {gpu_idx}] {jid} pid={p.pid} free={chosen["mem_free_mib"]}MiB', flush=True)

        _atomic_write_json(STATE_PATH_S65N, state)
        _write_manifest_and_progress(jobs, state, gpus, gates, daemon_pid)

        all_term = all(state[j['id']]['status'] in ('DONE', 'FAILED', 'BLOCKED_BY_UPSTREAM') for j in jobs)
        if all_term:
            _write_manifest_and_progress(jobs, state, gpus, gates, None)
            print('[QUEUE-S65N] ALL JOBS TERMINAL — EXITING CLEANLY.', flush=True)
            break
        time.sleep(int(poll_sec))


# =============================================================================
# Comprehensive 14-Scenario Queue & Report Safety Self-Test (`verify-queue`)
# =============================================================================

def verify_queue_s65n() -> dict:
    """Dynamically verify ALL 14 queue + report safety invariants on actual production helpers!"""
    RES_S65N.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # 1. PID ownership positive/negative + IDENTITY_UNKNOWN never treated as exited
        tok1 = 'S65N_VERIFY_OWNERSHIP_1'
        p1, st1 = _launch_with_exit_sentinel(['/bin/sleep', '30'], td_p / 's1.log', td_p / 's1.exit.json', dict(os.environ), tok1)
        assert st1 is not None
        assert _inspect_job_pid_state(p1.pid, st1, tok1) == 'VERIFIED_ALIVE'
        assert _inspect_job_pid_state(p1.pid, st1 + 99999, tok1) == 'UNVERIFIED_OR_RECYCLED'
        assert _inspect_job_pid_state(p1.pid, st1, 'WRONG_TOKEN') == 'UNVERIFIED_OR_RECYCLED'
        assert _inspect_job_pid_state(p1.pid, None, tok1) == 'IDENTITY_UNKNOWN'
        ok_unk, rsn_unk = _safe_terminate_verified_job(None, p1.pid, p1.pid, None, tok1, wait_timeout_sec=1.0, scan_min_starttime=st1)
        assert ok_unk is False and rsn_unk == 'identity_unconfirmed'
        # 3. Lost-Popen (restored daemon) termination branch
        ok_r3, _ = _safe_terminate_verified_job(None, p1.pid, p1.pid, st1, tok1, wait_timeout_sec=10.0, scan_min_starttime=st1)
        p1.wait(timeout=5.0)
        assert ok_r3 is True and _scan_live_pgid_procs(p1.pid)[0] == []

        # 2a. Wrapper exits immediately while child worker keeps running in same pgid
        tok2 = 'S65N_VERIFY_PGID_CHILD_ALIVE'
        p2, st2 = _launch_with_exit_sentinel(
            ['/bin/bash', '-c', '/bin/sleep 30 </dev/null >/dev/null 2>&1 & exit 0'],
            td_p / 's2.log', td_p / 's2.exit.json', dict(os.environ), tok2,
        )
        p2.wait(timeout=5.0)
        time.sleep(0.2)
        grp_st2, act2 = _inspect_job_group_state(p2, p2.pid, p2.pid, st2, tok2, scan_min_starttime=st2)
        assert grp_st2 == 'ALIVE' and len(act2) >= 1
        ok_t2, _ = _safe_terminate_verified_job(None, p2.pid, p2.pid, st2, tok2, wait_timeout_sec=10.0, scan_min_starttime=st2)
        assert ok_t2 is True and _scan_live_pgid_procs(p2.pid)[0] == [] and _find_live_pids_by_job_token(tok2, min_starttime=st2)[0] == []

        # 2b (R3-01 / B05-1): Child worker calls `setsid` (ESCAPES original pgid!) while keeping `S65N_JOB_TOKEN`!
        tok2b = 'S65N_VERIFY_SETSID_ESCAPE'
        p2b, st2b = _launch_with_exit_sentinel(
            [PYTHON_BIN, '-c', 'import subprocess; subprocess.Popen(["/bin/sleep", "30"], start_new_session=True)'],
            td_p / 's2b.log', td_p / 's2b.exit.json', dict(os.environ), tok2b,
        )
        p2b.wait(timeout=5.0)
        time.sleep(0.2)
        # Original pgid is EMPTY, yet held-Popen `_inspect_job_group_state` MUST still detect the setsid child as ALIVE!
        assert _scan_live_pgid_procs(p2b.pid)[0] == []
        grp_st2b, act2b = _inspect_job_group_state(p2b, p2b.pid, p2b.pid, st2b, tok2b, scan_min_starttime=st2b)
        assert grp_st2b == 'ALIVE' and len(act2b) >= 1, f'Failed to detect setsid-escaped child with held Popen: {grp_st2b}, {act2b}'
        ok_t2b, _ = _safe_terminate_verified_job(p2b, p2b.pid, p2b.pid, st2b, tok2b, wait_timeout_sec=10.0, scan_min_starttime=st2b)
        assert ok_t2b is True and _find_live_pids_by_job_token(tok2b, min_starttime=st2b)[0] == []

        # 6b (R3-01 / B05-2): Injected `/proc/<pid>/environ` OSError on own-UID child MUST return UNCONFIRMED (NEVER EXITED!)
        tok6b = 'S65N_VERIFY_PROC_ENVIRON_ERR'
        p6b, st6b = _launch_with_exit_sentinel(
            ['/bin/bash', '-c', '/bin/sleep 30 </dev/null >/dev/null 2>&1 & exit 0'],
            td_p / 's6b.log', td_p / 's6b.exit.json', dict(os.environ), tok6b,
        )
        p6b.wait(timeout=5.0)
        time.sleep(0.2)
        def _boom_env(_pid: int) -> bytes:
            raise OSError('simulated_proc_environ_eio')
        st_err_held, _ = _inspect_job_group_state(p6b, p6b.pid, p6b.pid, st6b, tok6b, env_reader=_boom_env, scan_min_starttime=st6b)
        st_err_rest, _ = _inspect_job_group_state(None, p6b.pid, p6b.pid, st6b, tok6b, env_reader=_boom_env, scan_min_starttime=st6b)
        assert st_err_held == 'UNCONFIRMED' and st_err_rest == 'UNCONFIRMED', (
            f'Unreadable /proc environ was wrongly treated as exited: held={st_err_held}, rest={st_err_rest}'
        )
        ok_c6b, _ = _safe_terminate_verified_job(None, p6b.pid, p6b.pid, st6b, tok6b, wait_timeout_sec=10.0, scan_min_starttime=st6b)
        assert ok_c6b is True

        # 4. Real `query_all_gpus_s65l()` exception injection -> anomaly JSON + abort + quarantine
        tok4 = 'S65N_VERIFY_QUERY_EXC'
        p4, st4 = _launch_with_exit_sentinel(['/bin/sleep', '30'], td_p / 's4.log', td_p / 's4.exit.json', dict(os.environ), tok4)
        art4 = td_p / 'art4.json'; art4.write_text('{"partial": true}', encoding='utf-8')
        j4 = dict(id='J4_GPU', needs_gpu=True, expected_artifact=str(art4))
        st_map4 = {'J4_GPU': dict(status='RUNNING', pid=int(p4.pid), pgid=int(p4.pid), proc_starttime=st4, min_launch_starttime=st4, proc_token=tok4, gpu_uuid='GPU-00000000-0000-0000-0000-000000000001', retries=0)}
        procs4 = {'J4_GPU': p4}
        def _boom_query():
            raise RuntimeError('simulated_nvml_timeout')
        gpus_out4, anom_q4 = _tick_query_gpus_or_abort([j4], st_map4, procs4, max_retries=2, anomaly_dir=td_p, query_fn=_boom_query)
        assert gpus_out4 is None and anom_q4 is not None and anom_q4.exists()
        assert st_map4['J4_GPU']['status'] == 'PENDING' and st_map4['J4_GPU']['retries'] == 1
        assert _scan_live_pgid_procs(p4.pid)[0] == [] and not art4.exists()

        # 5. `max_retries` exhaustion + quarantine `OSError` -> FAILED (`quarantine_failed=True`)
        tok5a = 'S65N_VERIFY_MAX_RETRIES'
        p5a, st5a = _launch_with_exit_sentinel(['/bin/sleep', '30'], td_p / 's5a.log', td_p / 's5a.exit.json', dict(os.environ), tok5a)
        art5a = td_p / 'art5a.json'; art5a.write_text('{}', encoding='utf-8')
        st_5a = dict(status='RUNNING', pid=int(p5a.pid), pgid=int(p5a.pid), proc_starttime=st5a, min_launch_starttime=st5a, proc_token=tok5a, gpu_uuid='GPU-00000000-0000-0000-0000-000000000001', retries=2)
        _handle_gpu_ecc_abort_for_job(dict(id='J5A', expected_artifact=str(art5a)), st_5a, {'J5A': p5a}, 'sim_ecc', None, max_retries=2, anomaly_dir=td_p)
        assert st_5a['status'] == 'FAILED' and st_5a['retries'] == 3

        tok5b = 'S65N_VERIFY_QUARANTINE_ERR'
        p5b, st5b = _launch_with_exit_sentinel(['/bin/sleep', '30'], td_p / 's5b.log', td_p / 's5b.exit.json', dict(os.environ), tok5b)
        art5b = td_p / 'art5b.json'; art5b.write_text('{}', encoding='utf-8')
        st_5b = dict(status='RUNNING', pid=int(p5b.pid), pgid=int(p5b.pid), proc_starttime=st5b, min_launch_starttime=st5b, proc_token=tok5b, gpu_uuid='GPU-00000000-0000-0000-0000-000000000001', retries=0)
        def _fail_replace(_a, _b):
            raise PermissionError('simulated_ro_fs')
        _handle_gpu_ecc_abort_for_job(dict(id='J5B', expected_artifact=str(art5b)), st_5b, {'J5B': p5b}, 'sim_ecc', None, max_retries=6, anomaly_dir=td_p, replace_fn=_fail_replace)
        assert st_5b['status'] == 'FAILED' and st_5b.get('quarantine_failed') is True

        # 6a. Unconfirmed termination retains pid/pgid/token/gpu_uuid & marks FAILED
        tok6 = 'S65N_VERIFY_UNCONFIRMED_KEEP'
        p6, st6 = _launch_with_exit_sentinel(['/bin/sleep', '30'], td_p / 's6.log', td_p / 's6.exit.json', dict(os.environ), tok6)
        st_6 = dict(status='RUNNING', pid=int(p6.pid), pgid=int(p6.pid), proc_starttime=None, min_launch_starttime=st6, proc_token=tok6, gpu_index=3, gpu_uuid='GPU-00000000-0000-0000-0000-000000000003', retries=0)
        _handle_gpu_ecc_abort_for_job(dict(id='J6', expected_artifact=str(td_p / 'no6.json')), st_6, {}, 'sim_ecc', None, max_retries=6, anomaly_dir=td_p)
        assert st_6['status'] == 'FAILED' and st_6.get('termination_unconfirmed') is True
        assert st_6['pid'] == int(p6.pid) and st_6['pgid'] == int(p6.pid) and st_6['proc_token'] == tok6 and st_6['gpu_uuid'] is not None
        ok_c6, _ = _safe_terminate_verified_job(p6, p6.pid, p6.pid, st6, tok6, wait_timeout_sec=10.0, scan_min_starttime=st6)
        assert ok_c6 is True

        # 7 & 8a. Recursive downstream invalidation + strict token-bound exit-sentinel adoption + non-re-adoption of invalidated jobs!
        ex_ok = td_p / 'up.exit.json'; ex_ok.write_text(json.dumps(dict(rc=0, pgid=99999999, token='T_OK')), encoding='utf-8')
        ex_bad = td_p / 'bad.exit.json'; ex_bad.write_text(json.dumps(dict(rc=7, pgid=99999998, token='T_BAD')), encoding='utf-8')
        ex_miss = td_p / 'miss.exit.json'
        mini_jobs = [
            dict(id='UP', kind='train_wm', depends_on=[], codex_gate=None, exit_sentinel=str(ex_ok), expected_artifact=str(td_p / 'up.pt')),
            dict(id='MID', kind='eval_wm', depends_on=['UP'], codex_gate=None, exit_sentinel=str(ex_ok), expected_artifact=str(td_p / 'mid.json')),
            dict(id='LEAF', kind='report', depends_on=['MID'], codex_gate=None, exit_sentinel=str(ex_ok), expected_artifact=str(td_p / 'leaf.json')),
            dict(id='BAD_ADOPT', kind='eval_wm', depends_on=[], codex_gate=None, exit_sentinel=str(ex_bad), expected_artifact=str(td_p / 'bad.json')),
            dict(id='MISS_ADOPT', kind='eval_wm', depends_on=[], codex_gate=None, exit_sentinel=str(ex_miss), expected_artifact=str(td_p / 'miss.json')),
            dict(id='NOTOK_ADOPT', kind='eval_wm', depends_on=[], codex_gate=None, exit_sentinel=str(ex_ok), expected_artifact=str(td_p / 'notok.json')),
            dict(id='INV_ADOPT', kind='cpu_merge', depends_on=[], codex_gate=None, exit_sentinel=str(ex_ok), expected_artifact=str(td_p / 'inv.json')),
            dict(id='OK_ADOPT', kind='eval_wm', depends_on=[], codex_gate=None, exit_sentinel=str(ex_ok), expected_artifact=str(td_p / 'ok.json')),
        ]
        mini_by_id = {x['id']: x for x in mini_jobs}
        mini_st = {
            'UP': dict(status='FAILED', retries=7, proc_token='T_OK'),
            'MID': dict(status='DONE', retries=0, proc_token='T_OK'),
            'LEAF': dict(status='DONE', retries=0, proc_token='T_OK'),
            'BAD_ADOPT': dict(status='PENDING', retries=0, proc_token='T_BAD'),
            'MISS_ADOPT': dict(status='PENDING', retries=0, proc_token='T_MISS'),
            'NOTOK_ADOPT': dict(status='PENDING', retries=0, proc_token=None),  # Missing token MUST NOT adopt!
            'INV_ADOPT': dict(status='PENDING', retries=0, proc_token='T_OK', invalidated_reason='upstream_not_done:X'),  # Invalidated MUST NOT re-adopt!
            'OK_ADOPT': dict(status='PENDING', retries=0, proc_token='T_OK'),
        }
        _reconcile_downstream_and_adoption(mini_jobs, mini_st, {}, mini_by_id, artifact_validator=lambda _j, _m=None: True, gate_validator=lambda _g, _s: True)
        assert mini_st['MID']['status'] == 'BLOCKED_BY_UPSTREAM' and mini_st['LEAF']['status'] == 'BLOCKED_BY_UPSTREAM'
        assert mini_st['BAD_ADOPT']['status'] == 'PENDING'
        assert mini_st['MISS_ADOPT']['status'] == 'PENDING'
        assert mini_st['NOTOK_ADOPT']['status'] == 'PENDING', 'Untokenized PENDING job MUST NOT adopt sentinel!'
        assert mini_st['INV_ADOPT']['status'] == 'PENDING', 'Invalidated job MUST NOT re-adopt old artifact!'
        assert mini_st['OK_ADOPT']['status'] == 'DONE'

        # 8b (R3-06 / B04-3): `LAUNCHING` crash recovery (`rc=0` -> DONE; `rc=7` -> quarantine & retry) + pre-launch quarantine!
        _min_st_now = _current_boot_jiffies()
        st_l_ok = dict(status='LAUNCHING', retries=0, proc_token='T_OK', min_launch_starttime=_min_st_now)
        _recover_launching_job(mini_by_id['OK_ADOPT'], st_l_ok, {}, mini_by_id, artifact_validator=lambda _j, _m=None: True, gate_validator=lambda _g, _s: True)
        assert st_l_ok['status'] == 'DONE' and st_l_ok['last_rc'] == 0
        art_l_bad = td_p / 'l_bad.pt'; art_l_bad.write_text('stale', encoding='utf-8')
        j_l_bad = dict(id='LB', kind='train_wm', exit_sentinel=str(ex_bad), expected_artifact=str(art_l_bad), codex_gate=None)
        st_l_bad = dict(status='LAUNCHING', retries=0, proc_token='T_BAD', min_launch_starttime=_min_st_now)
        _recover_launching_job(j_l_bad, st_l_bad, {}, {'LB': j_l_bad}, artifact_validator=lambda _j, _m=None: True, gate_validator=lambda _g, _s: True)
        assert st_l_bad['status'] == 'PENDING' and st_l_bad['retries'] == 1 and not art_l_bad.exists()
        # Pre-launch quarantine removes stale unverified final checkpoint BEFORE spawning train_s65n!
        stale_fin = td_p / 'stale_fin.pt'; stale_fin.write_text('unverified_ckpt', encoding='utf-8')
        st_pre = dict(status='PENDING', retries=0)
        assert _prelaunch_quarantine_if_present(dict(id='TR_PRE', kind='train_wm', expected_artifact=str(stale_fin)), st_pre) is True
        assert not stale_fin.exists()

        # Real launcher exit sentinel exact rc=0 and rc=7
        tok_r0 = 'S65N_VERIFY_EXIT_OK'
        p_r0, _ = _launch_with_exit_sentinel(['/bin/true'], td_p / 'ok.log', td_p / 'ok.exit.json', dict(os.environ), tok_r0)
        p_r0.wait(timeout=5.0)
        assert _read_exit_sentinel(td_p / 'ok.exit.json', tok_r0) == 0
        assert _read_exit_sentinel(td_p / 'ok.exit.json', None) is None
        assert _read_exit_sentinel(td_p / 'ok.exit.json', 'WRONG') is None
        tok_r7 = 'S65N_VERIFY_EXIT_FAIL'
        p_r7, _ = _launch_with_exit_sentinel(['/bin/bash', '-c', 'exit 7'], td_p / 'f7.log', td_p / 'f7.exit.json', dict(os.environ), tok_r7)
        p_r7.wait(timeout=5.0)
        assert _read_exit_sentinel(td_p / 'f7.exit.json', tok_r7) == 7

        # 9. Strict `_ecc_trace_clean` positive (incl. real `checkpoint` event & resumed segment) + ALL negative rejections!
        u_good = 'GPU-098268f7-b638-0cf1-f10b-455f44a0e93d'
        u_other = 'GPU-ba67fc32-b2d5-504b-7df3-db1bae99d3a0'
        e_start = dict(
            event='start', index=3, uuid=u_good,
            ecc_corr_volatile=0, ecc_uncorr_volatile=0, ecc_corr_aggregate=0, ecc_uncorr_aggregate=0,
            remapped_rows_correctable=0, remapped_rows_uncorrectable=0,
            remapped_rows_pending='No', remapped_rows_failure='No', ecc_healthy=True, usable=True,
        )
        e_ckpt = dict(e_start, event='checkpoint', step=1000)
        e_end = dict(e_start, event='end')
        e_other_s = dict(e_start, index=6, uuid=u_other)
        e_other_c = dict(e_other_s, event='checkpoint', step=500)
        assert _ecc_trace_clean([e_start, e_ckpt, e_end], expected_final_uuid=u_good) is True
        assert _ecc_trace_clean([e_other_s, e_other_c, e_start, e_end], expected_final_uuid=u_good, require_all_segments_closed=False) is True
        assert _ecc_trace_clean([e_other_s, e_start, e_end], expected_final_uuid=u_good, require_all_segments_closed=False) is False  # bare start->start->end rejected!
        assert _ecc_trace_clean([e_start, e_end], expected_final_uuid=None, require_final_uuid=True) is False  # missing gpu_ref rejected!
        assert _ecc_trace_clean([e_start]) is False
        assert _ecc_trace_clean([e_end, e_start]) is False
        assert _ecc_trace_clean([dict(e_start, uuid='GPU-1'), dict(e_end, uuid='GPU-1')], expected_final_uuid='GPU-1') is False
        assert _ecc_trace_clean([{k: v for k, v in e_start.items() if k != 'remapped_rows_correctable'}, e_end], expected_final_uuid=u_good) is False
        assert _ecc_trace_clean([dict(e_start, ecc_corr_volatile=False), e_end], expected_final_uuid=u_good) is False
        assert _ecc_trace_clean([e_start, dict(e_end, uuid=u_other)], expected_final_uuid=u_other) is False

        # 10a. Cryptographic `_gate_passed` tamper + dual-gate + embedded report_source_sha256 checks
        fake_res = td_p / 'fake_res'; fake_res.mkdir()
        q_sha = _sha256_file(ROOT / 'whatif/stage65n_hist6_pwsb_ctrl/pipeline_queue_s65n.py')
        r_sha = _sha256_file(ROOT / 'whatif/stage65n_hist6_pwsb_ctrl/report_and_push_s65n.py')
        vq_fake = fake_res / 'verify_queue_s65n.json'
        vq_fake.write_text(json.dumps(dict(all_checks_pass=True, queue_source_sha256=q_sha, report_source_sha256=r_sha)), encoding='utf-8')
        pred_src_map = {rel: _sha256_file(ROOT / rel) for rel in GATE_SOURCE_FILES_S65N['R_PRED']}
        ctrl_src_map = {rel: _sha256_file(ROOT / rel) for rel in GATE_SOURCE_FILES_S65N['R_CTRL']}
        vm_fake = fake_res / 'verify_models_s65n.json'
        vm_fake.write_text(json.dumps(dict(
            all_checks_pass=True,
            source_sha256={k: pred_src_map[k] for k in ('whatif/stage65n_hist6_pwsb_ctrl/__init__.py', 'whatif/stage65n_hist6_pwsb_ctrl/model_s65n.py', 'whatif/stage65n_hist6_pwsb_ctrl/train_s65n.py', 'whatif/stage65n_hist6_pwsb_ctrl/eval_s65n.py')},
            arms={a: dict(cudagraph_audit=dict(captured_ok=True, speedup_x=7.5)) for a in EXPECTED_PRED_ARMS_S65N},
            protocol_1b_live_audit=dict(ok=True),
            resume_rng_order_parity=dict(final_ckpt_reuse_binding_verified=True),
        )), encoding='utf-8')
        vc_fake = fake_res / 'verify_ctrl_s65n.json'
        vc_fake.write_text(json.dumps(dict(
            all_checks_pass=True,
            source_sha256=ctrl_src_map['whatif/stage65n_hist6_pwsb_ctrl/ctrl_s65n.py'],
            cudagraph_stats=dict(active=True),
            b05_merger_positive_8dom_verified=True,
            r34_multidom_cg_dedup_verified=True,
            formal_p1_p2_smoke=dict(p1_n_episodes=1),
        )), encoding='utf-8')
        g_valid = dict(
            R_PRED=dict(verdict='PASS', actual_model='gpt-6.3-astra', actual_effort='xhigh', source_sha256=pred_src_map, verify_json_sha256=_sha256_file(vm_fake), verify_queue_json_sha256=_sha256_file(vq_fake)),
            R_CTRL=dict(verdict='PASS', actual_model='gpt-6.3-astra', actual_effort='xhigh', source_sha256=ctrl_src_map, verify_json_sha256=_sha256_file(vc_fake), verify_queue_json_sha256=_sha256_file(vq_fake)),
        )
        assert _gate_passed(g_valid, ['R_PRED', 'R_CTRL'], res_dir=fake_res) is True
        assert _gate_passed({'R_PRED': g_valid['R_PRED']}, ['R_PRED', 'R_CTRL'], res_dir=fake_res) is False
        assert _gate_passed({'R_CTRL': g_valid['R_CTRL']}, ['R_PRED', 'R_CTRL'], res_dir=fake_res) is False
        g_bad_src = json.loads(json.dumps(g_valid)); g_bad_src['R_PRED']['source_sha256']['whatif/stage65n_hist6_pwsb_ctrl/report_and_push_s65n.py'] = '0' * 64
        assert _gate_passed(g_bad_src, 'R_PRED', res_dir=fake_res) is False
        g_bad_ver = json.loads(json.dumps(g_valid)); g_bad_ver['R_CTRL']['verify_json_sha256'] = '1' * 64
        assert _gate_passed(g_bad_ver, 'R_CTRL', res_dir=fake_res) is False

        # 10b (B04-1 & B04-2): REAL `eval_wm` 8-domain positive & negative validation matching exact `eval_s65n.py` schema!
        ref_ck_real = T4_HIST6_CKPT_S65M
        real_fsha, real_ssha = _cached_ckpt_hashes(ref_ck_real)
        doms8 = list(OFFICIAL_DOMAINS_S54)
        _sp_block = dict(
            summary=dict(H1=dict(Passive_PosEff_R2=0.8), H5=dict(Passive_PosEff_R2=0.6)),
            per_domain={dm: dict(H1=dict(Passive_PosEff_R2=0.8, Passive_PosDisp_R2=0.85, Passive_PosEff_RMSE=0.1, Passive_PosDisp_RMSE=0.1), H5=dict(Passive_PosEff_R2=0.6, Passive_PosDisp_R2=0.7, Passive_PosEff_RMSE=0.2, Passive_PosDisp_RMSE=0.2)) for dm in doms8},
        )
        _mid_m_base = dict(
            n_active_full_dims=12, n_active_ego_dims=3, n_active_obj_dims=3,
            n_active_delta_full_dims=12, n_active_delta_ego_dims=3, n_active_delta_obj_dims=3,
            M_ID_FullObs_R2=0.9, M_ID_DELTA_FullObs_R2=0.7, M_ID_EgoPos3_R2=0.95,
            M_ID_DELTA_EgoPos3_R2=0.85, M_ID_PassivePos3_R2=0.88, M_ID_DELTA_PassivePos3_R2=0.65,
        )
        _mid_m_pusht_h5 = dict(_mid_m_base, n_active_delta_ego_dims=0, M_ID_DELTA_EgoPos3_R2=None)
        _mid_block = dict(
            summary=dict(H1=dict(_mid_m_base), H5=dict(_mid_m_base)),
            per_domain={dm: dict(H1=dict(_mid_m_base), H5=(dict(_mid_m_pusht_h5) if dm == 'pusht' else dict(_mid_m_base))) for dm in doms8},
        )
        _uc_block = dict(
            summary=dict(H1_mean_ee_to_obj_ap=0.9, H1_max_ee_to_obj_auroc=0.95),
            union_edge_summary=dict(H1_mean_ee_to_obj_ap=0.9, H1_max_ee_to_obj_auroc=0.95),
            per_domain={dm: dict(H1_mean=dict(ee_to_obj_ap=0.9), H1_max=dict(ee_to_obj_auroc=0.95)) for dm in doms8},
            union_edge_per_domain={dm: dict(H1_mean=dict(ee_to_obj_ap=0.9), H1_max=dict(ee_to_obj_auroc=0.95)) for dm in doms8},
        )
        _p1a_block = dict(
            summary=dict(all_roots=dict(H1=dict(delta_pure_phys_true_vs_twin_obj_eff_r2=0.02), H5=dict(delta_pure_phys_true_vs_twin_obj_eff_r2=0.01)), phys_excited_f0=dict(H1=dict(delta_pure_phys_true_vs_twin_obj_eff_r2=0.05), H5=dict(delta_pure_phys_true_vs_twin_obj_eff_r2=0.03))),
            per_domain={dm: dict(all_roots=dict(H1=dict(delta_pure_phys_true_vs_twin_obj_eff_r2=0.02), H5=dict(delta_pure_phys_true_vs_twin_obj_eff_r2=0.01)), phys_excited_f0=dict(H1=dict(delta_pure_phys_true_vs_twin_obj_eff_r2=0.05), H5=dict(delta_pure_phys_true_vs_twin_obj_eff_r2=0.03))) for dm in doms8},
        )
        # Load REAL 8-domain canonical_future_donor_audit from `verify_models_s65n.json` if present (B04-1 real data!)
        _vm_real_p = RES_S65N / 'verify_models_s65n.json'
        if _vm_real_p.exists():
            _fda_real = json.loads(_vm_real_p.read_text(encoding='utf-8')).get('protocol_1b_live_audit', {}).get('canonical_future_donor_audit')
        else:
            _fda_real = None
        if not isinstance(_fda_real, dict) or 'total_valid_pairs' not in _fda_real:
            _fda_real = dict(
                disclosure='offline_donor_diagnostic_allows_same_ep_future_donors_for_stage65m_comparability',
                total_valid_pairs=80, total_same_ep_future_or_eq_donors=40, total_same_ep_past_donors=40, total_diff_ep_same_phys_donors=0,
                per_domain={dm: dict(n_valid_pairs=10, n_same_ep_future_or_eq_donors=5, n_same_ep_past_donors=5, n_diff_ep_same_phys_donors=0) for dm in doms8},
            )
        _p1b_c_block = dict(
            summary=dict(H1=dict(net_pure_phys_gap_eff_r2=0.08), H5=dict(net_pure_phys_gap_eff_r2=0.06)),
            per_domain={dm: dict(H1=dict(net_pure_phys_gap_eff_r2=0.08), H5=dict(net_pure_phys_gap_eff_r2=0.06)) for dm in doms8},
            future_donor_audit=_fda_real,
        )
        _p1b_cp_block = dict(
            causal_past_only_enforced=True,
            summary=dict(H1=dict(n_domains_valid=8, net_pure_phys_gap_eff_r2=0.04), H5=dict(n_domains_valid=8, net_pure_phys_gap_eff_r2=0.02)),
            per_domain={dm: dict(pair_audit=dict(n_valid_matched_pairs=10, n_same_ep_future_donors=0), H1=dict(net_pure_phys_gap_eff_r2=0.04), H5=dict(net_pure_phys_gap_eff_r2=0.02)) for dm in doms8},
        )
        _no_vel = {'ogbench_single', 'ogbench_double', 'pusht'}
        _ep_probe_block = dict(
            summary=dict(within_episode_variance_ratio=0.5, probe_r2_log_mass=0.1, probe_r2_friction=0.2, probe_r2_transient_v_root=0.3, probe_r2_transient_dp_root=0.5),
            per_domain={
                dm: dict(
                    has_vel=(dm not in _no_vel),
                    within_episode_variance_ratio=0.5,
                    linear_probe_r2=dict(
                        log_mass=0.1, friction=0.2,
                        transient_v_root=(None if dm in _no_vel else 0.3),
                        transient_dp_root=0.5,
                    ),
                ) for dm in doms8
            },
        )
        ev_good = dict(
            arm_name='t4_hist6_actor_abd_20k', seed=6501, is_ref_stage65m=True,
            ckpt_provenance=dict(file_sha256=real_fsha, state_dict_sha256=real_ssha),
            gpu_ref=u_good, ecc_trace=[e_start, e_end],
            nominal_test=_sp_block, wide_phys_id_test=_sp_block, wide_phys_ood_test=_sp_block,
            nominal_mid_probes=_mid_block, wide_phys_id_mid_probes=_mid_block, wide_phys_ood_mid_probes=_mid_block,
            nominal_unified_contact=_uc_block, wide_phys_id_unified_contact=_uc_block, wide_phys_ood_unified_contact=_uc_block,
            protocol_1a_same_root_phys_twin=_p1a_block,
            protocol_1b_kin_matched_wide_ood=_p1b_c_block,
            protocol_1b_causal_past_only_wide_ood=_p1b_cp_block,
            episode_persistence_and_probe_id=_ep_probe_block,
            episode_persistence_and_probe_ood=_ep_probe_block,
        )
        j_ev = dict(id='t_ev_ok', kind='eval_wm', is_ref_stage65m=True, expected_arm='t4_hist6_actor_abd_20k', expected_seed=6501)
        ev_ok_f = td_p / 'ev_ok.json'; ev_ok_f.write_text(json.dumps(ev_good), encoding='utf-8')
        assert _artifact_valid(dict(j_ev, expected_artifact=str(ev_ok_f))) is True, 'Valid eval_wm failed _artifact_valid!'
        # Negative: broken conservation in future_donor_audit MUST fail!
        ev_bad_fda = json.loads(json.dumps(ev_good)); ev_bad_fda['protocol_1b_kin_matched_wide_ood']['future_donor_audit']['total_valid_pairs'] = 999
        ev_bf_f = td_p / 'ev_bf.json'; ev_bf_f.write_text(json.dumps(ev_bad_fda), encoding='utf-8')
        assert _artifact_valid(dict(j_ev, expected_artifact=str(ev_bf_f))) is False
        # Negative (R5-01 R_PRED): deleting per-domain H5 from canonical Protocol 1B MUST fail!
        ev_no_h5 = json.loads(json.dumps(ev_good)); del ev_no_h5['protocol_1b_kin_matched_wide_ood']['per_domain']['fetch_push']['H5']
        ev_nh5_f = td_p / 'ev_nh5.json'; ev_nh5_f.write_text(json.dumps(ev_no_h5), encoding='utf-8')
        assert _artifact_valid(dict(j_ev, expected_artifact=str(ev_nh5_f))) is False
        # Negative: empty per_domain OR float `0.5` future donor count in causal-past-only companion MUST fail!
        ev_bad_cp = json.loads(json.dumps(ev_good)); ev_bad_cp['protocol_1b_causal_past_only_wide_ood']['per_domain'] = {}
        ev_bc_f = td_p / 'ev_bc.json'; ev_bc_f.write_text(json.dumps(ev_bad_cp), encoding='utf-8')
        assert _artifact_valid(dict(j_ev, expected_artifact=str(ev_bc_f))) is False
        ev_flt_cp = json.loads(json.dumps(ev_good)); ev_flt_cp['protocol_1b_causal_past_only_wide_ood']['per_domain']['fetch_push']['pair_audit']['n_same_ep_future_donors'] = 0.5
        ev_fc_f = td_p / 'ev_fc.json'; ev_fc_f.write_text(json.dumps(ev_flt_cp), encoding='utf-8')
        assert _artifact_valid(dict(j_ev, expected_artifact=str(ev_fc_f))) is False

        # 10c (R5-02): Deep `ctrl` & `cpu_merge` positive/negative checks WITH direct compatibility through production `merge_ctrl_shards_s65n`!
        from whatif.stage65n_hist6_pwsb_ctrl.ctrl_s65n import (
            APPROVED_T4_HIST6_LOCK_S65N,
            REQUIRED_SOLVER_QUALNAME_S65M,
            compute_ctrl_summary_s65n,
            merge_ctrl_shards_s65n,
        )
        from whatif.stage65d.block_cf_cappo_simple_s65d import _manifest_seeds_sha256_s65d
        man = _get_p3_eval_manifest()
        ckp_ok = dict(
            identity_lock_verified=True,
            arm_name=APPROVED_T4_HIST6_LOCK_S65N['arm_name'],
            file_sha256=APPROVED_T4_HIST6_LOCK_S65N['file_sha256'],
            state_dict_sha256=APPROVED_T4_HIST6_LOCK_S65N['state_dict_sha256'],
            n_params=APPROVED_T4_HIST6_LOCK_S65N['n_params'],
            steps=APPROVED_T4_HIST6_LOCK_S65N['steps'],
            actual_optimizer_updates=APPROVED_T4_HIST6_LOCK_S65N['actual_optimizer_updates'],
            best_step=APPROVED_T4_HIST6_LOCK_S65N['best_step'],
            seed=APPROVED_T4_HIST6_LOCK_S65N['seed'],
            hist_steps=APPROVED_T4_HIST6_LOCK_S65N['hist_steps'],
            model_cfg=dict(APPROVED_T4_HIST6_LOCK_S65N['required_model_cfg']),
        )
        p3_dom_full = dict(
            n_episodes=32, online_native_steps=20000, online_updates=4000, n_iters_dom=4,
            official_substep_any_success_rate=0.5, official_final_success_rate=0.4,
            official_native_primary_score=0.4, official_return_mean=-1.0,
            anchor_exec_rate=0.05, gmm_entropy_mean=0.6, online_gmm_entropy_mean=0.6,
            observed_online_sample_fraction=0.85, plan_ms_per_block=50.0,
            max_rollout_blocks_observed=5, max_anchor_sym_err_observed=1e-8,
            online_env_blocks=4000, online_gmmv2_calls=4000, eval_env_blocks=320, eval_gmmv2_calls=320,
        )
        def _mk_p3_sh_full(dm_nm: str) -> dict:
            return dict(
                ckpt_provenance=ckp_ok,
                cudagraph_rollout_stats=dict(active=True, n_graphs_captured=2, n_cg_replay_calls=10, n_eager_fallback_calls=0),
                ecc_trace=[e_start, e_ckpt, e_end],
                protocol=dict(
                    protocol='P3_online_closed_loop', tag='p3_hist6_noE4_6B_Ldef_on20k', seed=6501, domains=[dm_nm],
                    solver_entrypoint_qualname=REQUIRED_SOLVER_QUALNAME_S65M,
                    eval_manifest_seeds_sha256=_manifest_seeds_sha256_s65d({dm_nm: man[dm_nm]}, 32),
                    online_native_steps_per_domain=20000, online_updates_per_domain=4000, n_eval=32,
                    num_samples=128, num_elites=16, n_iters=4, pusht_n_iters=4, beta=2.0,
                    sampler_mode='gmm_cem', gmm_components=3, use_anchors=True,
                    sampling_center_mode='warm', reg_center_mode='brake',
                    reg_lambda=0.02, kappa_gate=0.0, use_hold_tail=True, max_rollout_blocks=5,
                    any_target_bellman=True, p1_budget_aligned=False,
                    p3_phi_tiebreak=0.15, n_prior_rollouts=16, online_ratio=0.85, offline_prefill_roots=1024,
                    diluted_legacy_single_buf=False, per_domain_independent_training=True,
                    gpu_ref=u_good,
                ),
                summary=compute_ctrl_summary_s65n('P3', {dm_nm: dict(p3_dom_full)}, [dm_nm]),
                per_domain={dm_nm: dict(p3_dom_full)},
            )
        p3_good = _mk_p3_sh_full('fetch_push')
        j_p3 = dict(id='t_p3', kind='ctrl', protocol_kind='P3', expected_domains=['fetch_push'], expected_tag='p3_hist6_noE4_6B_Ldef_on20k', expected_online_steps=20000)
        p3_f = td_p / 'p3_ok.json'; p3_f.write_text(json.dumps(p3_good), encoding='utf-8')
        assert _artifact_valid(dict(j_p3, expected_artifact=str(p3_f))) is True
        # Missing any shared merger-required protocol field (`protocol` or `beta`) MUST fail `_artifact_valid`!
        p3_no_proto = json.loads(json.dumps(p3_good)); del p3_no_proto['protocol']['protocol']
        p3_np_f = td_p / 'p3_np.json'; p3_np_f.write_text(json.dumps(p3_no_proto), encoding='utf-8')
        assert _artifact_valid(dict(j_p3, expected_artifact=str(p3_np_f))) is False
        # R6-02 negative tests: wrong protocol.seed (6502), float per-domain online_updates (4000.5), and string beta ("2.0") MUST all fail!
        p3_bad_seed = json.loads(json.dumps(p3_good)); p3_bad_seed['protocol']['seed'] = 6502
        p3_bs_f = td_p / 'p3_bs.json'; p3_bs_f.write_text(json.dumps(p3_bad_seed), encoding='utf-8')
        assert _artifact_valid(dict(j_p3, expected_seed=6501, expected_artifact=str(p3_bs_f))) is False
        p3_flt_upd = json.loads(json.dumps(p3_good)); p3_flt_upd['per_domain']['fetch_push']['online_updates'] = 4000.5
        p3_fu_f = td_p / 'p3_fu.json'; p3_fu_f.write_text(json.dumps(p3_flt_upd), encoding='utf-8')
        assert _artifact_valid(dict(j_p3, expected_seed=6501, expected_artifact=str(p3_fu_f))) is False
        p3_str_beta = json.loads(json.dumps(p3_good)); p3_str_beta['protocol']['beta'] = '2.0'
        p3_sb_f = td_p / 'p3_sb.json'; p3_sb_f.write_text(json.dumps(p3_str_beta), encoding='utf-8')
        assert _artifact_valid(dict(j_p3, expected_seed=6501, expected_artifact=str(p3_sb_f))) is False
        # R7-01 / R7-02 / R7-03 (R_CTRL): exact float equality (2.0000005 / 0.0000005), null CG stats, string metric,
        # rollout horizon > 5, and online/eval GMM-v2 call-count mismatches MUST ALL fail `_artifact_valid`!
        for mut_nm, mut_fn in (
            ('eps_beta', lambda x: x['protocol'].__setitem__('beta', 2.0000005)),
            ('eps_kappa', lambda x: x['protocol'].__setitem__('kappa_gate', 0.0000005)),
            ('null_cg', lambda x: x.__setitem__('cudagraph_rollout_stats', None)),
            ('cg_domains', lambda x: x['cudagraph_rollout_stats'].__setitem__('domains', ['fetch_push'])),
            ('cg_gpu_ref', lambda x: x['cudagraph_rollout_stats'].__setitem__('gpu_ref', u_good)),
            ('str_ret', lambda x: x['per_domain']['fetch_push'].__setitem__('official_return_mean', '-1.0')),
            ('roll6', lambda x: x['per_domain']['fetch_push'].__setitem__('max_rollout_blocks_observed', 6)),
            ('on_calls', lambda x: x['per_domain']['fetch_push'].__setitem__('online_gmmv2_calls', 3999)),
            ('on_blk_low', lambda x: (x['per_domain']['fetch_push'].__setitem__('online_env_blocks', 3999), x['per_domain']['fetch_push'].__setitem__('online_gmmv2_calls', 3999))),
            ('ev_calls', lambda x: x['per_domain']['fetch_push'].__setitem__('eval_gmmv2_calls', 319)),
            ('ev_blk_hi', lambda x: (x['per_domain']['fetch_push'].__setitem__('eval_env_blocks', 321), x['per_domain']['fetch_push'].__setitem__('eval_gmmv2_calls', 321))),
            ('ev_blk_lo', lambda x: (x['per_domain']['fetch_push'].__setitem__('eval_env_blocks', 31), x['per_domain']['fetch_push'].__setitem__('eval_gmmv2_calls', 31))),
            ('p3_no_ckpt', lambda x: x.__setitem__('ecc_trace', [e_start, e_end])),
        ):
            p3_m_x = json.loads(json.dumps(p3_good)); mut_fn(p3_m_x)
            p3_mx_f = td_p / f'p3_r7_{mut_nm}.json'; p3_mx_f.write_text(json.dumps(p3_m_x), encoding='utf-8')
            assert _artifact_valid(dict(j_p3, expected_seed=6501, expected_artifact=str(p3_mx_f))) is False, f'Queue admitted {mut_nm}!'
        # R8-01 / R8-03 (R_CTRL): P1 shard negatives (`kappa_gate=0.0000005`, wrong `protocol`, `max_rollout_blocks_observed=6`)!
        p1_good = dict(
            ckpt_provenance=ckp_ok, ecc_trace=[e_start, e_end],
            cudagraph_rollout_stats=dict(active=True, n_graphs_captured=2, n_cg_replay_calls=10, n_eager_fallback_calls=0),
            protocol=dict(
                protocol='P1', tag='p1_hist6_gmmv2', seed=6501, domains=['fetch_push'],
                solver_entrypoint_qualname=REQUIRED_SOLVER_QUALNAME_S65M,
                n_episodes=50, num_samples=300, num_elites=30, n_iters=6, pusht_n_iters=8,
                use_anchors=True, reg_lambda=0.02, kappa_gate=0.0, use_hold_tail=True, max_rollout_blocks=5,
                sampler_mode='gmm_cem', gmm_components=3, gpu_ref=u_good,
            ),
            summary=dict(early_stop_subgoal_success=0.8, strict_final_subgoal_success=0.7, best_dist_reduction_pct=50.0, final_dist_reduction_pct=45.0, anchor_exec_rate=0.05, gmm_entropy_mean=0.6, plan_ms_per_block=40.0),
            per_domain=dict(fetch_push=dict(n_episodes=50, early_stop_subgoal_success=0.8, strict_final_subgoal_success=0.7, best_dist_reduction_pct=50.0, final_dist_reduction_pct=45.0, anchor_exec_rate=0.05, gmm_entropy_mean=0.6, plan_ms_per_block=40.0, n_iters_dom=6, max_rollout_blocks_observed=5)),
        )
        j_p1_v = dict(id='t_p1', kind='ctrl', protocol_kind='P1', expected_domains=['fetch_push'], expected_tag='p1_hist6_gmmv2', expected_seed=6501)
        p1_ok_f = td_p / 'p1_ok.json'; p1_ok_f.write_text(json.dumps(p1_good), encoding='utf-8')
        assert _artifact_valid(dict(j_p1_v, expected_artifact=str(p1_ok_f))) is True
        for p1_nm, p1_fn in (
            ('p1_kap', lambda x: x['protocol'].__setitem__('kappa_gate', 0.0000005)),
            ('p1_proto', lambda x: x['protocol'].__setitem__('protocol', 'P1_bad')),
            ('p1_roll6', lambda x: x['per_domain']['fetch_push'].__setitem__('max_rollout_blocks_observed', 6)),
        ):
            p1_mx = json.loads(json.dumps(p1_good)); p1_fn(p1_mx)
            p1_mxf = td_p / f'{p1_nm}.json'; p1_mxf.write_text(json.dumps(p1_mx), encoding='utf-8')
            assert _artifact_valid(dict(j_p1_v, expected_artifact=str(p1_mxf))) is False, f'Queue admitted {p1_nm}!'
        # Direct end-to-end 8-domain compatibility: ALL 8 queue-valid shards -> production `merge_ctrl_shards_s65n` -> queue `cpu_merge` validation + tamper rejection!
        sh_paths_8, sh_jobs_8 = [], {}
        for dm_8 in OFFICIAL_DOMAINS_S54:
            sp8 = td_p / f'p3_sh_{dm_8}.json'
            sp8.write_text(json.dumps(_mk_p3_sh_full(dm_8)), encoding='utf-8')
            j_d8 = dict(id=f'sh_{dm_8}', kind='ctrl', protocol_kind='P3', expected_domains=[dm_8], expected_tag='p3_hist6_noE4_6B_Ldef_on20k', expected_online_steps=20000, expected_artifact=str(sp8))
            assert _artifact_valid(j_d8) is True
            sh_paths_8.append(sp8)
            sh_jobs_8[j_d8['id']] = j_d8
        merged_out_8 = td_p / 'p3_merged_8.json'
        merge_ctrl_shards_s65n('p3_hist6_noE4_6B_Ldef_on20k', 'P3', sh_paths_8, merged_out_8)
        j_m8 = dict(id='m_p3', kind='cpu_merge', protocol_kind='P3', depends_on=list(sh_jobs_8.keys()), expected_domains=list(OFFICIAL_DOMAINS_S54), expected_tag='p3_hist6_noE4_6B_Ldef_on20k', expected_online_steps=20000, expected_seed=6501, expected_artifact=str(merged_out_8))
        assert _artifact_valid(j_m8, sh_jobs_8) is True, 'Production merged 8-dom P3 failed cpu_merge validation!'
        # R8-03 (R_CTRL): Zeroed merged summary totals MUST fail `cpu_merge` conservation check even with valid shards!
        m8_zero = json.loads(merged_out_8.read_text(encoding='utf-8'))
        for zk in ('total_online_env_blocks', 'total_online_gmmv2_calls', 'total_eval_env_blocks', 'total_eval_gmmv2_calls'):
            m8_zero['summary'][zk] = 0
        m8_zero_f = td_p / 'p3_merged_zero_sum.json'; m8_zero_f.write_text(json.dumps(m8_zero), encoding='utf-8')
        assert _artifact_valid(dict(j_m8, expected_artifact=str(m8_zero_f)), sh_jobs_8) is False, 'Zeroed merged summary totals passed cpu_merge!'
        # R9-03 (R_CTRL): Inflated merged macro-average (`official_final_success_rate: 0.4 -> 1.0`) with untouched shards MUST fail!
        m8_fake_avg = json.loads(merged_out_8.read_text(encoding='utf-8'))
        m8_fake_avg['summary']['official_final_success_rate'] = 1.0
        m8_fa_f = td_p / 'p3_merged_fake_avg.json'; m8_fa_f.write_text(json.dumps(m8_fake_avg), encoding='utf-8')
        assert _artifact_valid(dict(j_m8, expected_artifact=str(m8_fa_f)), sh_jobs_8) is False, 'Tampered merged macro-average passed cpu_merge!'
        # R10-01 (R_CTRL): Duplicate domain in `protocol.domains` (9 elements with scaled counts 36000/2880) MUST fail!
        m8_dup = json.loads(merged_out_8.read_text(encoding='utf-8'))
        m8_dup['protocol']['domains'].append('fetch_push')
        for zk, zv in (('total_online_env_blocks', 36000), ('total_online_gmmv2_calls', 36000), ('total_eval_env_blocks', 2880), ('total_eval_gmmv2_calls', 2880)):
            m8_dup['summary'][zk] = zv
        m8_dup_f = td_p / 'p3_merged_dup_dom.json'; m8_dup_f.write_text(json.dumps(m8_dup), encoding='utf-8')
        assert _artifact_valid(dict(j_m8, expected_artifact=str(m8_dup_f)), sh_jobs_8) is False, 'Duplicate domain passed cpu_merge!'
        # R10-02 (R_CTRL): Synchronously mutating merged `per_domain` + `summary` (`0.5 -> 1.0` & `0.5 -> 0.5625`) with untouched shards MUST fail!
        m8_sync = json.loads(merged_out_8.read_text(encoding='utf-8'))
        m8_sync['per_domain']['fetch_push']['official_substep_any_success_rate'] = 1.0
        m8_sync['summary']['official_substep_any_success_rate'] = 0.5625
        m8_sync_f = td_p / 'p3_merged_sync_tamper.json'; m8_sync_f.write_text(json.dumps(m8_sync), encoding='utf-8')
        assert _artifact_valid(dict(j_m8, expected_artifact=str(m8_sync_f)), sh_jobs_8) is False, 'Synchronously tampered merged per_domain+summary passed cpu_merge!'
        # Mutate 1 upstream shard on disk -> `cpu_merge` MUST immediately fail live SHA binding!
        sh_paths_8[0].write_text(sh_paths_8[0].read_text(encoding='utf-8') + ' ', encoding='utf-8')
        assert _artifact_valid(j_m8, sh_jobs_8) is False, 'Mutated upstream shard was not detected by cpu_merge validation!'

        # Missing merger-required field (`online_env_blocks`) MUST fail!
        p3_miss_m = json.loads(json.dumps(p3_good)); del p3_miss_m['per_domain']['fetch_push']['online_env_blocks']
        p3_mm_f = td_p / 'p3_mm.json'; p3_mm_f.write_text(json.dumps(p3_miss_m), encoding='utf-8')
        assert _artifact_valid(dict(j_p3, expected_artifact=str(p3_mm_f))) is False
        # Wrong manifest SHA MUST fail!
        p3_bad_man = json.loads(json.dumps(p3_good)); p3_bad_man['protocol']['eval_manifest_seeds_sha256'] = 'deadbeef'
        p3_bm_f = td_p / 'p3_bm.json'; p3_bm_f.write_text(json.dumps(p3_bad_man), encoding='utf-8')
        assert _artifact_valid(dict(j_p3, expected_artifact=str(p3_bm_f))) is False
        # Missing `gpu_ref` on single-shard ctrl MUST fail!
        p3_no_gpu = json.loads(json.dumps(p3_good)); p3_no_gpu['protocol']['gpu_ref'] = None
        p3_ng_f = td_p / 'p3_ng.json'; p3_ng_f.write_text(json.dumps(p3_no_gpu), encoding='utf-8')
        assert _artifact_valid(dict(j_p3, expected_artifact=str(p3_ng_f))) is False
        # P2 missing `n_iters_dom` MUST fail!
        p2_no_it = dict(
            ckpt_provenance=ckp_ok, ecc_trace=[e_start, e_end],
            cudagraph_rollout_stats=dict(active=True, n_graphs_captured=2, n_cg_replay_calls=10, n_eager_fallback_calls=0),
            protocol=dict(protocol='P2', tag='p2_hist6_gmmv2', seed=6501, domains=['fetch_push'], solver_entrypoint_qualname=REQUIRED_SOLVER_QUALNAME_S65M, n_events=48, num_samples=256, num_elites=32, n_iters=4, reg_lambda=0.01, kappa_gate=0.05, sampler_mode='gmm_cem', gmm_components=3, use_anchors=True, f1_prime_retry_reabduction=True, gpu_ref=u_good),
            summary=dict(oneshot_complete=0.9, oneshot_nontrivial_complete=0.8, t16_any3_all=0.9, t17_complete=0.7, oneshot_anchor_rate=0.05, plan_ms_per_block=40.0),
            per_domain=dict(fetch_push=dict(n_events=48, oneshot=dict(complete_only=0.9), oneshot_nontrivial=dict(complete_only=0.8), t16_any3_all=0.9, t17=dict(complete_only=0.7), oneshot_anchor_rate=0.05, plan_ms_per_block=40.0)),
        )
        p2_ni_f = td_p / 'p2_ni.json'; p2_ni_f.write_text(json.dumps(p2_no_it), encoding='utf-8')
        assert _artifact_valid(dict(id='t_p2', kind='ctrl', protocol_kind='P2', expected_domains=['fetch_push'], expected_tag='p2_hist6_gmmv2', expected_artifact=str(p2_ni_f))) is False

        # 10d (F06-2 / F06-3 / R5-01 / R5-03 / B04-4):
        #   - Report 1-event ECC fault preservation + empty-JSON rejection
        #   - Original pgid live NO_MATCH member -> UNCONFIRMED (NEVER EXITED!)
        #   - DONE with non-null `invalidated_reason` -> demoted to PENDING!
        #   - `LAUNCHING` race (process vanishes between scan & stat read) -> recovers cleanly to DONE!
        #   - Full-step `.resume.pt` quarantined by `_prelaunch_quarantine_if_present`!
        from whatif.stage65n_hist6_pwsb_ctrl.report_and_push_s65n import _ecc_trace_summary_s65n, _is_valid_eval_payload_s65n
        s_ok, s_un, s_g8 = _ecc_trace_summary_s65n([dict(e_start, index=8, ecc_uncorr_volatile=2)], expected_final_uuid=u_good)
        assert s_ok is False and s_un == 2 and s_g8 == 1
        s_nostep, _, _ = _ecc_trace_summary_s65n([e_start, dict(e_start, event='checkpoint'), e_end], expected_final_uuid=u_good)
        assert s_nostep is False, 'Report ECC summary must reject checkpoint missing positive int step!'
        assert _is_valid_eval_payload_s65n({}, require_extended=True) is False
        assert _is_valid_eval_payload_s65n(ev_good, require_extended=True) is True
        # R6-04 / R7-03: Report completion validator MUST reject missing domain, missing PushT H5 key, missing causal-past H5,
        # OR missing episode_persistence_and_probe_ood (100% parity with queue)!
        for mut_path in (
            ('protocol_1b_kin_matched_wide_ood', 'per_domain', 'fetch_push'),
            ('protocol_1a_same_root_phys_twin', 'per_domain', 'fetch_push'),
            ('nominal_unified_contact', 'union_edge_per_domain', 'fetch_push'),
        ):
            ev_m = json.loads(json.dumps(ev_good))
            del ev_m[mut_path[0]][mut_path[1]][mut_path[2]]
            assert _is_valid_eval_payload_s65n(ev_m, require_extended=True) is False, f'Report accepted missing {mut_path}!'
        ev_del_pt = json.loads(json.dumps(ev_good))
        del ev_del_pt['nominal_mid_probes']['per_domain']['pusht']['H5']['M_ID_DELTA_EgoPos3_R2']
        assert _is_valid_eval_payload_s65n(ev_del_pt, require_extended=True) is False, 'Deleted PushT H5 metric key MUST be rejected!'
        ev_no_ep = json.loads(json.dumps(ev_good)); del ev_no_ep['episode_persistence_and_probe_ood']
        assert _is_valid_eval_payload_s65n(ev_no_ep, require_extended=True) is False
        # R8-03A/B/C: deleted per-domain `linear_probe_r2`, zeroed causal-past `n_valid_matched_pairs`, & flipped `is_ref_stage65m` MUST fail!
        ev_no_lp = json.loads(json.dumps(ev_good)); del ev_no_lp['episode_persistence_and_probe_ood']['per_domain']['fetch_push']['linear_probe_r2']
        assert _is_valid_eval_payload_s65n(ev_no_lp, require_extended=True) is False
        ev_zero_cp = json.loads(json.dumps(ev_good))
        ev_zero_cp['protocol_1b_causal_past_only_wide_ood']['per_domain']['fetch_push']['pair_audit']['n_valid_matched_pairs'] = 0
        del ev_zero_cp['protocol_1b_causal_past_only_wide_ood']['per_domain']['fetch_push']['H1']
        del ev_zero_cp['protocol_1b_causal_past_only_wide_ood']['per_domain']['fetch_push']['H5']
        assert _is_valid_eval_payload_s65n(ev_zero_cp, require_extended=True) is False
        ev_flip_ref = json.loads(json.dumps(ev_good)); ev_flip_ref['is_ref_stage65m'] = False
        ev_flip_f = td_p / 'ev_flip_ref.json'; ev_flip_f.write_text(json.dumps(ev_flip_ref), encoding='utf-8')
        assert _artifact_valid(dict(j_ev, expected_artifact=str(ev_flip_f))) is False, 'Queue accepted ref eval with is_ref_stage65m=False!'
        ev_no_cph5 = json.loads(json.dumps(ev_good)); del ev_no_cph5['protocol_1b_causal_past_only_wide_ood']['per_domain']['fetch_push']['H5']
        assert _is_valid_eval_payload_s65n(ev_no_cph5, require_extended=True) is False
        ev_empty_dom = json.loads(json.dumps(ev_good)); ev_empty_dom['nominal_test']['per_domain']['fetch_push'] = {}
        assert _is_valid_eval_payload_s65n(ev_empty_dom, require_extended=True) is False
        # Active non-pusht domain MUST reject n_active=0 / None metric!
        ev_bad_zero_act = json.loads(json.dumps(ev_good))
        ev_bad_zero_act['nominal_mid_probes']['per_domain']['fetch_push']['H5']['n_active_delta_ego_dims'] = 0
        ev_bad_zero_act['nominal_mid_probes']['per_domain']['fetch_push']['H5']['M_ID_DELTA_EgoPos3_R2'] = None
        assert _is_valid_eval_payload_s65n(ev_bad_zero_act, require_extended=True) is False
        # R6-04 / R7-03: Direct `_load_eval_map` completion-count test (valid new arm included; missing-domain, wrong is_ref/arm_name, & empty `{}` excluded!)
        import whatif.stage65n_hist6_pwsb_ctrl.report_and_push_s65n as _rep_mod
        rep_load_d = td_p / 'rep_load_test'
        rep_load_d.mkdir(parents=True, exist_ok=True)
        ev_e1a_ok = json.loads(json.dumps(ev_good)); ev_e1a_ok['arm_name'] = 's65n_e1a_hist6_kin2passive_20k'; ev_e1a_ok['is_ref_stage65m'] = False
        ev_e1b_miss = json.loads(json.dumps(ev_good)); ev_e1b_miss['arm_name'] = 's65n_e1b_hist6_zkin8_20k'; ev_e1b_miss['is_ref_stage65m'] = False
        del ev_e1b_miss['protocol_1b_kin_matched_wide_ood']['per_domain']['fetch_push']
        ev_e2b_wrong_ref = json.loads(json.dumps(ev_good)); ev_e2b_wrong_ref['arm_name'] = 's65n_e2b_actor_substep_hist6_pwsb_20k'; ev_e2b_wrong_ref['is_ref_stage65m'] = True
        (rep_load_d / 'eval_wm_s65n_e1a_hist6_kin2passive_20k_s6501.json').write_text(json.dumps(ev_e1a_ok), encoding='utf-8')
        (rep_load_d / 'eval_wm_s65n_e1b_hist6_zkin8_20k_s6501.json').write_text(json.dumps(ev_e1b_miss), encoding='utf-8')
        (rep_load_d / 'eval_wm_s65n_e2a_hist6_pwsb_base_20k_s6501.json').write_text('{}', encoding='utf-8')
        (rep_load_d / 'eval_wm_s65n_e2b_actor_substep_hist6_pwsb_20k_s6501.json').write_text(json.dumps(ev_e2b_wrong_ref), encoding='utf-8')
        _orig_rep_res, _orig_rep_root, _orig_rep_src = _rep_mod.RES_S65N, _rep_mod.ROOT, _rep_mod.SRC_JSON_DIR
        try:
            _rep_mod.RES_S65N = rep_load_d
            _rep_mod.ROOT = td_p
            _rep_mod.SRC_JSON_DIR = td_p / 'rep_src_json_tmp'
            _ev_loaded, _, _ = _rep_mod._load_eval_map(seed=6501)
            _loaded_new = [k for k in ('s65n_e1a_hist6_kin2passive_20k', 's65n_e1b_hist6_zkin8_20k', 's65n_e2a_hist6_pwsb_base_20k', 's65n_e2b_actor_substep_hist6_pwsb_20k') if k in _ev_loaded]
            assert _loaded_new == ['s65n_e1a_hist6_kin2passive_20k'], f'_load_eval_map admitted incomplete/empty payload: {_loaded_new}'
        finally:
            _rep_mod.RES_S65N = _orig_rep_res
            _rep_mod.ROOT = _orig_rep_root
            _rep_mod.SRC_JSON_DIR = _orig_rep_src

        # R6-01 (R_CTRL) & R6-02 (R_PRED):
        # (a) Wrapper ALIVE + NO_MATCH child in same pgid -> UNCONFIRMED & `_safe_terminate_verified_job` refuses `killpg`!
        tok_alive_nm = 'S65N_VERIFY_ALIVE_WRAPPER_NOMATCH'
        p_anm, st_anm = _launch_with_exit_sentinel(
            ['/bin/bash', '-c', 'env -u S65N_JOB_TOKEN /bin/sleep 30 </dev/null >/dev/null 2>&1 & echo $! > ' + shlex.quote(str(td_p / 'anm.pid')) + '; /bin/sleep 30'],
            td_p / 'anm.log', td_p / 'anm.exit.json', dict(os.environ), tok_alive_nm,
        )
        time.sleep(0.3)
        anm_child_pid = int((td_p / 'anm.pid').read_text(encoding='utf-8').strip())
        try:
            st_anm_h, _ = _inspect_job_group_state(p_anm, p_anm.pid, p_anm.pid, st_anm, tok_alive_nm, scan_min_starttime=st_anm)
            st_anm_r, _ = _inspect_job_group_state(None, p_anm.pid, p_anm.pid, st_anm, tok_alive_nm, scan_min_starttime=st_anm)
            assert st_anm_h == 'UNCONFIRMED' and st_anm_r == 'UNCONFIRMED', f'Alive wrapper + NO_MATCH child not UNCONFIRMED: {st_anm_h}, {st_anm_r}'
            ok_anm, rsn_anm = _safe_terminate_verified_job(p_anm, p_anm.pid, p_anm.pid, st_anm, tok_alive_nm, wait_timeout_sec=1.0, scan_min_starttime=st_anm)
            assert ok_anm is False and rsn_anm == 'identity_unconfirmed'
            assert _pid_alive(anm_child_pid), 'NO_MATCH child MUST NOT be signaled by killpg!'
        finally:
            for kill_p in (anm_child_pid, p_anm.pid):
                try:
                    os.kill(kill_p, signal.SIGKILL)
                except OSError:
                    pass
            try:
                os.killpg(p_anm.pid, signal.SIGKILL)
            except OSError:
                pass
            p_anm.wait(timeout=5.0)

        # (b) Wrapper EXITED + MIXED members (member A keeps token + member B stripped token) -> UNCONFIRMED on BOTH paths!
        tok_mix = 'S65N_VERIFY_MIXED_PGID'
        p_mix, st_mix = _launch_with_exit_sentinel(
            ['/bin/bash', '-c', '/bin/sleep 30 </dev/null >/dev/null 2>&1 & A=$!; env -u S65N_JOB_TOKEN /bin/sleep 30 </dev/null >/dev/null 2>&1 & B=$!; echo "$A $B" > ' + shlex.quote(str(td_p / 'mix.pids')) + '; exit 0'],
            td_p / 'mix.log', td_p / 'mix.exit.json', dict(os.environ), tok_mix,
        )
        p_mix.wait(timeout=5.0)
        time.sleep(0.3)
        mix_a, mix_b = [int(x) for x in (td_p / 'mix.pids').read_text(encoding='utf-8').strip().split()]
        try:
            st_mx_h, _ = _inspect_job_group_state(p_mix, p_mix.pid, p_mix.pid, st_mix, tok_mix, scan_min_starttime=st_mix)
            st_mx_r, _ = _inspect_job_group_state(None, p_mix.pid, p_mix.pid, st_mix, tok_mix, scan_min_starttime=st_mix)
            assert st_mx_h == 'UNCONFIRMED' and st_mx_r == 'UNCONFIRMED', f'Mixed pgid members bypassed UNCONFIRMED: {st_mx_h}, {st_mx_r}'
        finally:
            for kp in (mix_a, mix_b):
                try:
                    os.kill(kp, signal.SIGKILL)
                except OSError:
                    pass

        # (c) Wrapper EXITED + lone NO_MATCH child -> UNCONFIRMED (NOT EXITED)!
        tok_nm = 'S65N_VERIFY_PGID_NOMATCH'
        p_nm, st_nm = _launch_with_exit_sentinel(
            ['/bin/bash', '-c', 'env -u S65N_JOB_TOKEN /bin/sleep 30 </dev/null >/dev/null 2>&1 & echo $! > ' + shlex.quote(str(td_p / 'nm.pid')) + '; exit 0'],
            td_p / 'nm.log', td_p / 'nm.exit.json', dict(os.environ), tok_nm,
        )
        p_nm.wait(timeout=5.0)
        time.sleep(0.25)
        nm_child_pid = int((td_p / 'nm.pid').read_text(encoding='utf-8').strip())
        try:
            st_nm_held, _ = _inspect_job_group_state(p_nm, p_nm.pid, p_nm.pid, st_nm, tok_nm, scan_min_starttime=st_nm)
            st_nm_rest, _ = _inspect_job_group_state(None, p_nm.pid, p_nm.pid, st_nm, tok_nm, scan_min_starttime=st_nm)
            assert st_nm_held == 'UNCONFIRMED' and st_nm_rest == 'UNCONFIRMED', f'NO_MATCH pgid member wrongly treated as EXITED: {st_nm_held}, {st_nm_rest}'
        finally:
            try:
                os.kill(nm_child_pid, signal.SIGKILL)
            except OSError:
                pass

        # R5-03 (R_PRED): DONE with non-null invalidated_reason MUST be demoted!
        st_done_inv = {'OK_ADOPT': dict(status='DONE', retries=0, proc_token='T_OK', invalidated_reason='stale_flag')}
        _reconcile_downstream_and_adoption([mini_by_id['OK_ADOPT']], st_done_inv, {}, mini_by_id, artifact_validator=lambda _j, _m=None: True, gate_validator=lambda _g, _s: True)
        assert st_done_inv['OK_ADOPT']['status'] == 'PENDING'

        # R5-03 (R_CTRL): LAUNCHING vanish-race between token scan and stat read -> recovers cleanly to DONE!
        _scan_calls = [0]
        def _race_scan():
            _scan_calls[0] += 1
            return ([99999991], False) if _scan_calls[0] == 1 else ([], False)
        def _race_stat(_pid: int):
            raise FileNotFoundError('process vanished mid-recovery')
        st_l_race = dict(status='LAUNCHING', retries=0, proc_token='T_OK', min_launch_starttime=_min_st_now)
        _recover_launching_job(
            mini_by_id['OK_ADOPT'], st_l_race, {}, mini_by_id,
            artifact_validator=lambda _j, _m=None: True, gate_validator=lambda _g, _s: True,
            stat_reader=_race_stat, token_scanner=_race_scan,
        )
        assert st_l_race['status'] == 'DONE' and st_l_race['last_rc'] == 0 and _scan_calls[0] == 2

        # R7-02 (R_PRED): `LAUNCHING` crash recovery BEFORE pid/pgid persisted, when wrapper exited `rc=0` leaving a
        # token-stripped (`NO_MATCH`) child alive in its original pgid -> MUST fail conservatively (`UNCONFIRMED`)!
        tok_l_nm = 'S65N_VERIFY_LAUNCHING_NOMATCH'
        ex_l_nm = td_p / 'l_nm.exit.json'
        p_l_nm, _ = _launch_with_exit_sentinel(
            ['/bin/bash', '-c', 'env -u S65N_JOB_TOKEN /bin/sleep 30 </dev/null >/dev/null 2>&1 & echo $! > ' + shlex.quote(str(td_p / 'l_nm.pid')) + '; exit 0'],
            td_p / 'l_nm.log', ex_l_nm, dict(os.environ), tok_l_nm,
        )
        p_l_nm.wait(timeout=5.0)
        time.sleep(0.25)
        l_nm_child = int((td_p / 'l_nm.pid').read_text(encoding='utf-8').strip())
        try:
            j_l_nm = dict(id='L_NM', kind='eval_wm', exit_sentinel=str(ex_l_nm), expected_artifact=str(td_p / 'l_nm.json'), codex_gate=None)
            st_l_nm = dict(status='LAUNCHING', retries=0, proc_token=tok_l_nm, min_launch_starttime=_min_st_now)
            _recover_launching_job(j_l_nm, st_l_nm, {}, {'L_NM': j_l_nm}, artifact_validator=lambda _j, _m=None: True, gate_validator=lambda _g, _s: True)
            assert st_l_nm['status'] == 'FAILED' and st_l_nm.get('termination_unconfirmed') is True, f'LAUNCHING recovery missed NO_MATCH pgid member: {st_l_nm}'
        finally:
            try:
                os.kill(l_nm_child, signal.SIGKILL)
            except OSError:
                pass
        # R8-02A / R8-04: 3-way combo: wrapper in G_0 spawns BOTH a `setsid` token-keeping worker B in G_1 AND an
        # `env -u S65N_JOB_TOKEN` worker A in G_0, exits rc=0 -> `_recover_launching_job` MUST audit G_0 FIRST and fail conservatively!
        tok_3way = 'S65N_VERIFY_LAUNCHING_3WAY'
        ex_3way = td_p / 'l_3way.exit.json'
        p_3way, _ = _launch_with_exit_sentinel(
            [
                '/bin/bash', '-c',
                'env -u S65N_JOB_TOKEN /bin/sleep 30 </dev/null >/dev/null 2>&1 & A=$!; '
                'setsid /bin/sleep 30 </dev/null >/dev/null 2>&1 & B=$!; '
                'echo "$A $B" > ' + shlex.quote(str(td_p / 'l_3way.pids')) + '; exit 0',
            ],
            td_p / 'l_3way.log', ex_3way, dict(os.environ), tok_3way,
        )
        p_3way.wait(timeout=5.0)
        time.sleep(0.3)
        tw_a, tw_b = [int(x) for x in (td_p / 'l_3way.pids').read_text(encoding='utf-8').strip().split()]
        try:
            j_3w = dict(id='L_3W', kind='eval_wm', exit_sentinel=str(ex_3way), expected_artifact=str(td_p / 'l_3w.json'), codex_gate=None)
            st_3w = dict(status='LAUNCHING', retries=0, proc_token=tok_3way, min_launch_starttime=_min_st_now)
            _recover_launching_job(j_3w, st_3w, {}, {'L_3W': j_3w}, artifact_validator=lambda _j, _m=None: True, gate_validator=lambda _g, _s: True)
            assert st_3w['status'] == 'FAILED' and st_3w.get('termination_unconfirmed') is True and st_3w.get('pgid') == int(p_3way.pid), f'3-way LAUNCHING recovery missed G_0 NO_MATCH: {st_3w}'
        finally:
            for kp in (tw_a, tw_b):
                try:
                    os.kill(kp, signal.SIGKILL)
                except OSError:
                    pass
        # Also verify detached `setsid` worker B in G_1 with clean G_0 recovers `RUNNING` while preserving `pgid == G_0`!
        tok_det = 'S65N_VERIFY_LAUNCHING_KEEP_G0'
        ex_det = td_p / 'l_det.exit.json'
        p_det, _ = _launch_with_exit_sentinel(
            ['/bin/bash', '-c', 'setsid /bin/sleep 30 </dev/null >/dev/null 2>&1 & echo $! > ' + shlex.quote(str(td_p / 'l_det.pid')) + '; exit 0'],
            td_p / 'l_det.log', ex_det, dict(os.environ), tok_det,
        )
        p_det.wait(timeout=5.0)
        time.sleep(0.3)
        det_b = int((td_p / 'l_det.pid').read_text(encoding='utf-8').strip())
        try:
            j_det = dict(id='L_DET', kind='eval_wm', exit_sentinel=str(ex_det), expected_artifact=str(td_p / 'l_det.json'), codex_gate=None)
            st_det = dict(status='LAUNCHING', retries=0, proc_token=tok_det, min_launch_starttime=_min_st_now)
            _recover_launching_job(j_det, st_det, {}, {'L_DET': j_det}, artifact_validator=lambda _j, _m=None: True, gate_validator=lambda _g, _s: True)
            assert st_det['status'] == 'RUNNING' and st_det.get('pgid') == int(p_det.pid) and st_det.get('pid') == det_b, f'LAUNCHING recovery overwrote G_0 with G_1: {st_det}'
        finally:
            try:
                os.kill(det_b, signal.SIGKILL)
            except OSError:
                pass
        # Section 5.3: `calib` job failure MUST NOT quarantine existing fitted calibration cache!
        cal_keep = td_p / 'keep_calib.json'; cal_keep.write_text('{"keep": true}', encoding='utf-8')
        q_cal_ok, _ = _quarantine_failed_job_artifacts_s65n(dict(id='CAL_KEEP', kind='calib', expected_artifact=str(cal_keep)), 1)
        assert q_cal_ok is True and cal_keep.exists(), 'Failed calib job must never quarantine fitted cache!'

        # Also verify legacy exit sentinel without `pgid` under LAUNCHING fails conservatively (`termination_unconfirmed=True`)!
        ex_nopg = td_p / 'nopg.exit.json'; ex_nopg.write_text(json.dumps(dict(rc=0, token='T_NOPG')), encoding='utf-8')
        j_nopg = dict(id='L_NOPG', kind='eval_wm', exit_sentinel=str(ex_nopg), expected_artifact=str(td_p / 'nopg.json'), codex_gate=None)
        st_nopg = dict(status='LAUNCHING', retries=0, proc_token='T_NOPG', min_launch_starttime=_min_st_now)
        _recover_launching_job(j_nopg, st_nopg, {}, {'L_NOPG': j_nopg}, artifact_validator=lambda _j, _m=None: True, gate_validator=lambda _g, _s: True)
        assert st_nopg['status'] == 'FAILED' and st_nopg.get('termination_unconfirmed') is True
        # R9-01 / R9-02: Missing/corrupt `.pgid.json` + legacy sentinel (no pgid) + live NO_MATCH A in G_0 + live `setsid` B in G_1
        # -> MUST fail conservatively (`termination_unconfirmed=True`), NEVER infer `pgid = G_1`!
        tok_r9 = 'S65N_VERIFY_LAUNCHING_MISSING_PGID_COMBO'
        ex_r9 = td_p / 'l_r9.exit.json'
        p_r9, _ = _launch_with_exit_sentinel(
            [
                '/bin/bash', '-c',
                'env -u S65N_JOB_TOKEN /bin/sleep 30 </dev/null >/dev/null 2>&1 & A=$!; '
                'setsid /bin/sleep 30 </dev/null >/dev/null 2>&1 & B=$!; '
                'echo "$A $B" > ' + shlex.quote(str(td_p / 'l_r9.pids')) + '; exit 0',
            ],
            td_p / 'l_r9.log', ex_r9, dict(os.environ), tok_r9,
        )
        p_r9.wait(timeout=5.0)
        time.sleep(0.3)
        r9_a, r9_b = [int(x) for x in (td_p / 'l_r9.pids').read_text(encoding='utf-8').strip().split()]
        try:
            # Remove `.pgid.json` and strip `pgid` from exit sentinel to simulate corrupt/legacy missing pgid!
            if _launch_pgid_path(ex_r9).exists():
                _launch_pgid_path(ex_r9).unlink()
            ex_r9.write_text(json.dumps(dict(rc=0, token=tok_r9)), encoding='utf-8')
            j_r9 = dict(id='L_R9', kind='eval_wm', exit_sentinel=str(ex_r9), expected_artifact=str(td_p / 'l_r9.json'), codex_gate=None)
            st_r9 = dict(status='LAUNCHING', retries=0, proc_token=tok_r9, min_launch_starttime=_min_st_now)
            _recover_launching_job(j_r9, st_r9, {}, {'L_R9': j_r9}, artifact_validator=lambda _j, _m=None: True, gate_validator=lambda _g, _s: True)
            assert st_r9['status'] == 'FAILED' and st_r9.get('termination_unconfirmed') is True, f'Missing-pgid combo adopted G_1: {st_r9}'
        finally:
            for kp in (r9_a, r9_b):
                try:
                    os.kill(kp, signal.SIGKILL)
                except OSError:
                    pass
        # Clean pre-spawn crash (no live token proc, no `.pgid.json`, no exit sentinel) -> safely retries to PENDING!
        j_clean_pre = dict(id='L_CPRE', kind='eval_wm', exit_sentinel=str(td_p / 'never_started.exit.json'), expected_artifact=str(td_p / 'never_started.json'), codex_gate=None)
        st_clean_pre = dict(status='LAUNCHING', retries=0, proc_token='T_NEVER_STARTED', min_launch_starttime=_min_st_now)
        _recover_launching_job(j_clean_pre, st_clean_pre, {}, {'L_CPRE': j_clean_pre}, artifact_validator=lambda _j, _m=None: True, gate_validator=lambda _g, _s: True)
        assert st_clean_pre['status'] == 'PENDING' and st_clean_pre['retries'] == 1
        # R10-03 (R_CTRL): Earlier-started detached worker A (`starttime_A < starttime_B`) MUST still be detected &
        # terminated after later-started tracked leader B (`proc_starttime = starttime_B`) exits, via preserved `min_launch_starttime`!
        tok_r10 = 'S65N_VERIFY_R10_EARLIER_STARTTIME'
        _min_r10 = _current_boot_jiffies()
        env_r10 = dict(os.environ, S65N_JOB_TOKEN=tok_r10)
        p_r10_a = subprocess.Popen(['/bin/sleep', '30'], env=env_r10, start_new_session=True)
        time.sleep(0.15)
        p_r10_b = subprocess.Popen(['/bin/sleep', '30'], env=env_r10, start_new_session=True)
        try:
            st_r10_a = _parse_proc_stat(p_r10_a.pid)[2]
            st_r10_b = _parse_proc_stat(p_r10_b.pid)[2]
            assert st_r10_a < st_r10_b, f'Expected strictly increasing starttimes: {st_r10_a} vs {st_r10_b}'
            p_r10_b.kill(); p_r10_b.wait(timeout=5.0)
            st_grp_r10, pids_r10 = _inspect_job_group_state(
                None, p_r10_b.pid, 99999997, expected_starttime=st_r10_b,
                expected_token=tok_r10, scan_min_starttime=_min_r10,
            )
            assert st_grp_r10 == 'ALIVE' and int(p_r10_a.pid) in pids_r10, f'Earlier-started worker A missed when scan_min_starttime preserved: {st_grp_r10}, {pids_r10}'
            ok_r10_kill, rsn_r10_kill = _safe_terminate_verified_job(
                None, p_r10_b.pid, 99999997, expected_starttime=st_r10_b,
                expected_token=tok_r10, wait_timeout_sec=10.0, scan_min_starttime=_min_r10,
            )
            assert ok_r10_kill is True and not _pid_alive(p_r10_a.pid), f'Failed to terminate earlier-started worker A: {ok_r10_kill}, {rsn_r10_kill}'
        finally:
            for pp in (p_r10_a, p_r10_b):
                try:
                    pp.kill(); pp.wait(timeout=2.0)
                except Exception:
                    pass

        # R11-01 (R_PRED & R_CTRL): Missing `min_launch_starttime=None` MUST NEVER fall back to restored leader's
        # `proc_starttime` (`starttime_B > starttime_A`)! Covers full `_recover_launching_job` with inverted PID/starttime
        # order (`[B, A]`), leader B exit, empty original G_0, real OS `/proc` + ECC abort tracking retention, AND
        # readable-`/proc` full detection & termination of earlier-started worker A!
        tok_r11 = 'S65N_VERIFY_R11_NONE_MIN_STARTTIME'
        env_r11 = dict(os.environ, S65N_JOB_TOKEN=tok_r11)
        ex_r11 = td_p / 'r11_none.exit.json'
        _launch_pgid_path(ex_r11).write_text(json.dumps(dict(pgid=99999996, token=tok_r11)), encoding='utf-8')
        p_r11_a = subprocess.Popen(['/bin/sleep', '30'], env=env_r11, start_new_session=True)
        time.sleep(0.15)
        p_r11_b = subprocess.Popen(['/bin/sleep', '30'], env=env_r11, start_new_session=True)
        try:
            st_r11_a = _parse_proc_stat(p_r11_a.pid)[2]
            st_r11_b = _parse_proc_stat(p_r11_b.pid)[2]
            assert st_r11_a < st_r11_b, f'Expected strictly increasing starttimes: {st_r11_a} vs {st_r11_b}'
            j_r11 = dict(id='L_R11', kind='eval_wm', exit_sentinel=str(ex_r11), expected_artifact=str(td_p / 'r11_none.json'), codex_gate=None)
            st_r11 = dict(
                status='LAUNCHING', retries=0, proc_token=tok_r11, min_launch_starttime=None,
                gpu_index=3, gpu_uuid=u_good,
            )
            # Force `[B, A]` order to reproduce PID-wraparound where later-started B is selected as tracked leader!
            _recover_launching_job(
                j_r11, st_r11, {}, {'L_R11': j_r11},
                artifact_validator=lambda _j, _m=None: True, gate_validator=lambda _g, _s: True,
                token_scanner=lambda: ([int(p_r11_b.pid), int(p_r11_a.pid)], False),
            )
            assert (
                st_r11['status'] == 'RUNNING'
                and st_r11['pid'] == int(p_r11_b.pid)
                and st_r11['pgid'] == 99999996
                and st_r11['proc_starttime'] == int(st_r11_b)
                and st_r11.get('min_launch_starttime') is None
            ), f'Unexpected R11 recovery state: {st_r11}'
            p_r11_b.kill(); p_r11_b.wait(timeout=5.0)
            # (a) Real OS `/proc` with `scan_min_starttime=None`: MUST NEVER return `EXITED` or `already_exited` while A lives!
            st_r11_os_grp, _ = _inspect_job_group_state(
                None, st_r11['pid'], st_r11['pgid'], st_r11['proc_starttime'], tok_r11,
                scan_min_starttime=st_r11.get('min_launch_starttime'),
            )
            assert st_r11_os_grp in ('ALIVE', 'UNCONFIRMED'), f'R11-01 regression: earlier worker A missed under real /proc: {st_r11_os_grp}'
            st_r11_abort = dict(st_r11)
            _handle_gpu_ecc_abort_for_job(j_r11, st_r11_abort, {}, 'sim_ecc_r11_none', None, max_retries=6, anomaly_dir=td_p)
            if _pid_alive(p_r11_a.pid):
                # Host had unreadable pre-existing own-UID proc -> MUST fail conservatively, retain ALL tracking, never retry!
                assert (
                    st_r11_abort['status'] == 'FAILED'
                    and st_r11_abort.get('termination_unconfirmed') is True
                    and st_r11_abort['pid'] == int(p_r11_b.pid)
                    and st_r11_abort['pgid'] == 99999996
                    and st_r11_abort['proc_token'] == tok_r11
                    and st_r11_abort['gpu_uuid'] == u_good
                ), f'R11-01 regression: tracking lost or retried while A still alive: {st_r11_abort}'
                # (b) Clean readable-`/proc` env with `scan_min_starttime=None`: proves `expected_starttime=st_r11_b` is NOT used
                # as scan floor — earlier-started worker A is directly detected (`ALIVE`) and actively terminated!
                def _readable_env_r11(pid_i: int) -> bytes:
                    try:
                        return _read_proc_environ_bytes(pid_i)
                    except PermissionError:
                        return b''
                st_r11_clean, pids_r11_clean = _inspect_job_group_state(
                    None, st_r11['pid'], st_r11['pgid'], st_r11['proc_starttime'], tok_r11,
                    env_reader=_readable_env_r11, scan_min_starttime=None,
                )
                assert st_r11_clean == 'ALIVE' and int(p_r11_a.pid) in pids_r11_clean, (
                    f'R11-01 regression: readable-proc None scan missed A: {st_r11_clean}, {pids_r11_clean}'
                )
                ok_r11_k, rsn_r11_k = _safe_terminate_verified_job(
                    None, st_r11['pid'], st_r11['pgid'], st_r11['proc_starttime'], tok_r11,
                    wait_timeout_sec=10.0, env_reader=_readable_env_r11, scan_min_starttime=None,
                )
                assert ok_r11_k is True and rsn_r11_k != 'already_exited' and not _pid_alive(p_r11_a.pid), (
                    f'R11-01 regression: readable-proc termination failed or returned already_exited: {ok_r11_k}, {rsn_r11_k}'
                )
            else:
                # If all own-UID host procs were readable, abort MUST have actively terminated A (never falsely `already_exited`)!
                assert st_r11_abort['status'] == 'PENDING' and not _pid_alive(p_r11_a.pid)
        finally:
            for pp in (p_r11_a, p_r11_b):
                try:
                    pp.kill(); pp.wait(timeout=2.0)
                except Exception:
                    pass

        # R6-01 / R7-01 (R_PRED): Pre-launch quarantine removes `{}`, partial `{"step": 6000}`, missing `opt_state['param_groups']`,
        # placeholder `{'w': 1}`, missing CUDA RNG, CPU-as-CUDA RNG, AND full-step `step=20000`, while preserving ONLY
        # a genuinely recoverable real CPU `WhatIfS65N` + real `AdamW` + real NumPy/CPU/16B-CUDA RNG mid-training `.resume.pt`!
        import copy as _copy_vq
        import numpy as _np_vq
        import torch
        from whatif.stage65n_hist6_pwsb_ctrl.model_s65n import WhatIfS65N
        from whatif.stage65n_hist6_pwsb_ctrl.train_s65n import expected_train_fingerprint_s65n
        fin_tr = td_p / 'tr_r601.pt'
        res_p_v = fin_tr.with_suffix('.resume.pt')
        real_fp_v = expected_train_fingerprint_s65n('s65n_e1a_hist6_kin2passive_20k', seed=6501, steps=20000)
        j_tr_v = dict(id='TR601', kind='train_wm', expected_arm='s65n_e1a_hist6_kin2passive_20k', expected_seed=6501, expected_steps=20000, expected_artifact=str(fin_tr))
        st_tr_pre = dict(status='PENDING', retries=0)
        m_vq = WhatIfS65N(**real_fp_v['model_cfg'])
        opt_vq = torch.optim.AdamW(m_vq.get_param_groups(lr=real_fp_v['lr'], wd_kin=real_fp_v['wd_kin'], wd_con=real_fp_v['wd_con']))
        for p_v in m_vq.parameters():
            if p_v.requires_grad:
                p_v.grad = torch.zeros_like(p_v)
        opt_vq.step()
        real_sd_vq = {k: v.detach().cpu().clone() for k, v in m_vq.state_dict().items()}
        real_opt_vq = _copy_vq.deepcopy(opt_vq.state_dict())
        valid_mid_rk = dict(
            resume_fingerprint=real_fp_v, step=1, actual_optimizer_updates=1,
            cumulative_wall_sec=1.5, best_score=0.5, best_step=1, best_src='ema', best_sd=_copy_vq.deepcopy(real_sd_vq),
            model_state=_copy_vq.deepcopy(real_sd_vq), ema_state=_copy_vq.deepcopy(real_sd_vq), opt_state=real_opt_vq,
            rng_tr_state=_np_vq.random.default_rng(6501).bit_generator.state,
            rng_hd_state=_np_vq.random.default_rng(6502).bit_generator.state,
            torch_cpu_rng_state=torch.get_rng_state(),
            torch_cuda_rng_state=torch.zeros(16, dtype=torch.uint8),
            history=[dict(step=1)], ecc_trace=[e_start, dict(e_start, event='checkpoint', step=1)],
            cudagraph_history=[dict(active=True)],
        )
        _fk_vq = next(iter(valid_mid_rk['opt_state']['state'].keys()))
        bad_no_pg = _copy_vq.deepcopy(valid_mid_rk); del bad_no_pg['opt_state']['param_groups']
        bad_no_betas = _copy_vq.deepcopy(valid_mid_rk); del bad_no_betas['opt_state']['param_groups'][0]['betas']
        bad_no_ea = _copy_vq.deepcopy(valid_mid_rk); del bad_no_ea['opt_state']['state'][_fk_vq]['exp_avg']
        bad_miss_p = _copy_vq.deepcopy(valid_mid_rk); del bad_miss_p['opt_state']['state'][_fk_vq]
        bad_nc_cpu = _copy_vq.deepcopy(valid_mid_rk); bad_nc_cpu['torch_cpu_rng_state'] = torch.stack([torch.get_rng_state(), torch.get_rng_state()], dim=1)[:, 0]
        bad_wall = _copy_vq.deepcopy(valid_mid_rk); bad_wall['cumulative_wall_sec'] = None
        bad_cgh = _copy_vq.deepcopy(valid_mid_rk); bad_cgh['cudagraph_history'] = None
        bad_stub = _copy_vq.deepcopy(valid_mid_rk); bad_stub['model_state'] = {'w': 1}
        bad_no_cuda = _copy_vq.deepcopy(valid_mid_rk); bad_no_cuda['torch_cuda_rng_state'] = None
        bad_cpu_cuda = _copy_vq.deepcopy(valid_mid_rk); bad_cpu_cuda['torch_cuda_rng_state'] = torch.get_rng_state()
        bad_no_bsd = _copy_vq.deepcopy(valid_mid_rk); bad_no_bsd['best_sd'] = None
        bad_full = _copy_vq.deepcopy(valid_mid_rk); bad_full['step'] = 20000; bad_full['actual_optimizer_updates'] = 20000
        for bad_rk in ({}, dict(step=6000), bad_no_pg, bad_no_betas, bad_no_ea, bad_miss_p, bad_nc_cpu, bad_wall, bad_cgh, bad_stub, bad_no_cuda, bad_cpu_cuda, bad_no_bsd, bad_full):
            torch.save(bad_rk, res_p_v)
            assert _prelaunch_quarantine_if_present(j_tr_v, st_tr_pre) is True and (not res_p_v.exists()), 'Corrupt/unrecoverable/full-step resume was not quarantined!'
        # R8-01: Also verify non-zero training failure path immediately quarantines `bad_no_betas` `.resume.pt`!
        torch.save(bad_no_betas, res_p_v)
        q_rf_ok, _ = _quarantine_failed_job_artifacts_s65n(j_tr_v, 1)
        assert q_rf_ok is True and (not res_p_v.exists()), 'Post-failure quarantine failed to remove corrupt `.resume.pt`!'
        torch.save(valid_mid_rk, res_p_v)
        assert _prelaunch_quarantine_if_present(j_tr_v, st_tr_pre) is True and res_p_v.exists(), 'Genuine recoverable mid-training resume checkpoint must be preserved!'

        # Scenario 20: Unforgeable root-parented privsep filter (`sshd: user@pts/N`) & train-priority GPU selection!
        class _FakeSt:
            def __init__(self, uid):
                self.st_uid = uid
        # Positive: non-root runner, root-owned environ, non-init ppid>1 owned by root -> skipped cleanly
        assert _is_unforgeable_root_privsep_child(
            2418001,
            stat_fn=lambda path: _FakeSt(0) if path in ('/proc/2418001/environ', '/proc/2417901') else _FakeSt(1007),
            ppid_reader=lambda _p: 2417901,
            my_uid_override=1007,
        ) is True
        # Negative 1: reparented setsid orphan (`ppid == 1`) with root environ -> MUST return False (never skip!)
        assert _is_unforgeable_root_privsep_child(
            99901,
            stat_fn=lambda _path: _FakeSt(0),
            ppid_reader=lambda _p: 1,
            my_uid_override=1007,
        ) is False
        # Negative 2: own-UID parent (`ppid > 1`, uid=1007) -> MUST return False (never skip!)
        assert _is_unforgeable_root_privsep_child(
            99902,
            stat_fn=lambda path: _FakeSt(0) if path.endswith('/environ') else _FakeSt(1007),
            ppid_reader=lambda _p: 88802,
            my_uid_override=1007,
        ) is False
        # Negative 3: own-UID environ -> MUST return False!
        assert _is_unforgeable_root_privsep_child(
            99903,
            stat_fn=lambda path: _FakeSt(1007) if path.endswith('/environ') else _FakeSt(0),
            ppid_reader=lambda _p: 88803,
            my_uid_override=1007,
        ) is False
        # GPU selection: exclude GPU 2 (ECC fault) & GPU 8 (HW ECC error), pick low-util GPU 6 for train_wm,
        # and keep eval_wm/ctrl off train_wm GPUs when a healthy non-train GPU exists!
        mock_gpus = [
            dict(index=2, uuid='GPU-2', mem_free_mib=45000, util_pct=0, usable=False, ecc_healthy=False),
            dict(index=8, uuid='GPU-8', mem_free_mib=45000, util_pct=0, usable=True, ecc_healthy=True),
            dict(index=9, uuid='GPU-9', mem_free_mib=30000, util_pct=95, usable=True, ecc_healthy=True),
            dict(index=6, uuid='GPU-6', mem_free_mib=38000, util_pct=5, usable=True, ecc_healthy=True),
            dict(index=5, uuid='GPU-5', mem_free_mib=25000, util_pct=10, usable=True, ecc_healthy=True),
        ]
        sel_tr = _select_best_gpu_for_job_s65n(dict(kind='train_wm', min_free_mib=5600), mock_gpus, {}, set(), {})
        assert sel_tr is not None and sel_tr['index'] == 6, f'Expected low-util GPU 6 for train_wm, got {sel_tr}'
        sel_ev = _select_best_gpu_for_job_s65n(
            dict(kind='eval_wm', min_free_mib=3800), mock_gpus, {'GPU-6': 1}, {'GPU-6'}, {},
        )
        assert sel_ev is not None and sel_ev['index'] == 5, f'Expected non-train GPU 5 for eval_wm, got {sel_ev}'

        # Scenario 21a (B01): Historical scheduler-only governance snapshot validation for already-pushed reports!
        b01_root = td_p / 'b01_root'
        b01_res = b01_root / 'results/stage65n_hist6_pwsb_ctrl'
        b01_hist = b01_res / 'codex_reviews/history_r12'
        b01_src = b01_root / 'whatif/stage65n_hist6_pwsb_ctrl'
        b01_hist.mkdir(parents=True, exist_ok=True)
        b01_src.mkdir(parents=True, exist_ok=True)
        for rel_b in (
            'whatif/stage65n_hist6_pwsb_ctrl/__init__.py',
            'whatif/stage65n_hist6_pwsb_ctrl/model_s65n.py',
            'whatif/stage65n_hist6_pwsb_ctrl/train_s65n.py',
            'whatif/stage65n_hist6_pwsb_ctrl/eval_s65n.py',
            'whatif/stage65n_hist6_pwsb_ctrl/ctrl_s65n.py',
            'whatif/stage65n_hist6_pwsb_ctrl/report_and_push_s65n.py',
        ):
            (b01_root / rel_b).write_text(f'# stub {rel_b}\n', encoding='utf-8')
        q_v1_sha = hashlib.sha256(b'# queue v1\n').hexdigest()
        (b01_root / 'whatif/stage65n_hist6_pwsb_ctrl/pipeline_queue_s65n.py').write_text('# queue v2\n', encoding='utf-8')
        q_v2_sha = _sha256_file(b01_root / 'whatif/stage65n_hist6_pwsb_ctrl/pipeline_queue_s65n.py')
        r_b01_sha = _sha256_file(b01_root / 'whatif/stage65n_hist6_pwsb_ctrl/report_and_push_s65n.py')
        b01_src_v1 = {rel_b: _sha256_file(b01_root / rel_b) for rel_b in set(GATE_SOURCE_FILES_S65N['R_PRED'] + GATE_SOURCE_FILES_S65N['R_CTRL'])}
        b01_src_v1['whatif/stage65n_hist6_pwsb_ctrl/pipeline_queue_s65n.py'] = q_v1_sha
        b01_src_v2 = dict(b01_src_v1, **{'whatif/stage65n_hist6_pwsb_ctrl/pipeline_queue_s65n.py': q_v2_sha})
        b01_vm = b01_res / 'verify_models_s65n.json'
        b01_vm.write_text(json.dumps(dict(
            all_checks_pass=True,
            source_sha256={k: b01_src_v2[k] for k in ('whatif/stage65n_hist6_pwsb_ctrl/__init__.py', 'whatif/stage65n_hist6_pwsb_ctrl/model_s65n.py', 'whatif/stage65n_hist6_pwsb_ctrl/train_s65n.py', 'whatif/stage65n_hist6_pwsb_ctrl/eval_s65n.py')},
            arms={a: dict(cudagraph_audit=dict(captured_ok=True, speedup_x=5.0)) for a in EXPECTED_PRED_ARMS_S65N},
            protocol_1b_live_audit=dict(ok=True),
            resume_rng_order_parity=dict(final_ckpt_reuse_binding_verified=True),
        )), encoding='utf-8')
        b01_vc = b01_res / 'verify_ctrl_s65n.json'
        b01_vc.write_text(json.dumps(dict(
            all_checks_pass=True,
            source_sha256=b01_src_v2['whatif/stage65n_hist6_pwsb_ctrl/ctrl_s65n.py'],
            cudagraph_stats=dict(active=True),
            b05_merger_positive_8dom_verified=True,
            r34_multidom_cg_dedup_verified=True,
            formal_p1_p2_smoke=dict(p1_n_episodes=1),
        )), encoding='utf-8')
        arch_vq_f = b01_hist / 'verify_queue_s65n_r12.json'
        arch_vq_f.write_text(json.dumps(dict(all_checks_pass=True, queue_source_sha256=q_v1_sha, report_source_sha256=r_b01_sha)), encoding='utf-8')
        arch_cg_f = b01_hist / 'codex_gates_s65n_r12.json'
        arch_cg_obj = dict(
            R_PRED=dict(verdict='PASS', actual_model='gpt-6.3-astra', actual_effort='xhigh', source_sha256={k: b01_src_v1[k] for k in GATE_SOURCE_FILES_S65N['R_PRED']}, verify_json_sha256=_sha256_file(b01_vm), verify_queue_json_sha256=_sha256_file(arch_vq_f)),
            R_CTRL=dict(verdict='PASS', actual_model='gpt-6.3-astra', actual_effort='xhigh', source_sha256={k: b01_src_v1[k] for k in GATE_SOURCE_FILES_S65N['R_CTRL']}, verify_json_sha256=_sha256_file(b01_vc), verify_queue_json_sha256=_sha256_file(arch_vq_f)),
        )
        arch_cg_f.write_text(json.dumps(arch_cg_obj), encoding='utf-8')
        live_vq_f = b01_res / 'verify_queue_s65n.json'
        live_vq_f.write_text(json.dumps(dict(all_checks_pass=True, queue_source_sha256=q_v2_sha, report_source_sha256=r_b01_sha)), encoding='utf-8')
        live_cg_obj = dict(
            R_PRED=dict(verdict='PASS', actual_model='gpt-6.3-astra', actual_effort='xhigh', source_sha256={k: b01_src_v2[k] for k in GATE_SOURCE_FILES_S65N['R_PRED']}, verify_json_sha256=_sha256_file(b01_vm), verify_queue_json_sha256=_sha256_file(live_vq_f)),
            R_CTRL=dict(verdict='PASS', actual_model='gpt-6.3-astra', actual_effort='xhigh', source_sha256={k: b01_src_v2[k] for k in GATE_SOURCE_FILES_S65N['R_CTRL']}, verify_json_sha256=_sha256_file(b01_vc), verify_queue_json_sha256=_sha256_file(live_vq_f)),
            superseded_history=[dict(
                codex_gates_json_path='results/stage65n_hist6_pwsb_ctrl/codex_reviews/history_r12/codex_gates_s65n_r12.json',
                codex_gates_json_sha256=_sha256_file(arch_cg_f),
                verify_queue_json_path='results/stage65n_hist6_pwsb_ctrl/codex_reviews/history_r12/verify_queue_s65n_r12.json',
                verify_queue_json_sha256=_sha256_file(arch_vq_f),
            )],
        )
        live_cg_f = b01_res / 'codex_reviews/codex_gates_s65n.json'
        live_cg_f.write_text(json.dumps(live_cg_obj), encoding='utf-8')
        b01_ctrl_art = b01_res / 'ctrl_p1.json'; b01_ctrl_art.write_text('{"ok": true}', encoding='utf-8')
        b01_in_shas_hist = {
            'results/stage65n_hist6_pwsb_ctrl/ctrl_p1.json': _sha256_file(b01_ctrl_art),
            SCHED_GOV_REL_CODEX_GATES: _sha256_file(arch_cg_f),
            SCHED_GOV_REL_VERIFY_QUEUE: _sha256_file(arch_vq_f),
        }
        assert _validate_report_input_shas_s65n(b01_in_shas_hist, gates=live_cg_obj, root_dir=b01_root, res_dir=b01_res) is True
        # Negative 1: mixing live codex_gates + archived verify_queue MUST fail!
        b01_mixed = dict(b01_in_shas_hist, **{SCHED_GOV_REL_CODEX_GATES: _sha256_file(live_cg_f)})
        assert _validate_report_input_shas_s65n(b01_mixed, gates=live_cg_obj, root_dir=b01_root, res_dir=b01_res) is False
        # Negative 2: tampering ctrl artifact MUST fail!
        b01_bad_art = dict(b01_in_shas_hist, **{'results/stage65n_hist6_pwsb_ctrl/ctrl_p1.json': '0' * 64})
        assert _validate_report_input_shas_s65n(b01_bad_art, gates=live_cg_obj, root_dir=b01_root, res_dir=b01_res) is False
        # Negative 3: archived gate with different method file SHA (ctrl_s65n.py changed!) MUST fail!
        arch_cg_diff_m = json.loads(json.dumps(arch_cg_obj))
        arch_cg_diff_m['R_CTRL']['source_sha256']['whatif/stage65n_hist6_pwsb_ctrl/ctrl_s65n.py'] = 'f' * 64
        arch_cg_bad_f = b01_hist / 'codex_gates_bad_method.json'
        arch_cg_bad_f.write_text(json.dumps(arch_cg_diff_m), encoding='utf-8')
        live_cg_bad_h = json.loads(json.dumps(live_cg_obj))
        live_cg_bad_h['superseded_history'][0]['codex_gates_json_path'] = 'results/stage65n_hist6_pwsb_ctrl/codex_reviews/history_r12/codex_gates_bad_method.json'
        live_cg_bad_h['superseded_history'][0]['codex_gates_json_sha256'] = _sha256_file(arch_cg_bad_f)
        b01_in_bad_m = dict(b01_in_shas_hist, **{SCHED_GOV_REL_CODEX_GATES: _sha256_file(arch_cg_bad_f)})
        assert _validate_report_input_shas_s65n(b01_in_bad_m, gates=live_cg_bad_h, root_dir=b01_root, res_dir=b01_res) is False
        # Negative 4/5/6 (B01-R1): Missing verify_queue, missing codex_gates, or missing BOTH governance SHAs MUST ALL fail!
        b01_only_cg = {k: v for k, v in b01_in_shas_hist.items() if k != SCHED_GOV_REL_VERIFY_QUEUE}
        b01_only_vq = {k: v for k, v in b01_in_shas_hist.items() if k != SCHED_GOV_REL_CODEX_GATES}
        b01_no_gov = {k: v for k, v in b01_in_shas_hist.items() if k not in SCHED_GOV_ALLOWED_RELS}
        assert _validate_report_input_shas_s65n(b01_only_cg, gates=live_cg_obj, root_dir=b01_root, res_dir=b01_res) is False
        assert _validate_report_input_shas_s65n(b01_only_vq, gates=live_cg_obj, root_dir=b01_root, res_dir=b01_res) is False
        assert _validate_report_input_shas_s65n(b01_no_gov, gates=live_cg_obj, root_dir=b01_root, res_dir=b01_res) is False
        # Positive live pair check: both live governance SHAs match -> True
        b01_in_live = {
            'results/stage65n_hist6_pwsb_ctrl/ctrl_p1.json': _sha256_file(b01_ctrl_art),
            SCHED_GOV_REL_CODEX_GATES: _sha256_file(live_cg_f),
            SCHED_GOV_REL_VERIFY_QUEUE: _sha256_file(live_vq_f),
        }
        assert _validate_report_input_shas_s65n(b01_in_live, gates=live_cg_obj, root_dir=b01_root, res_dir=b01_res) is True

        # Scenario 21b (B02 + B02-R1): Startup recovery of historical `FAILED + termination_unconfirmed=True` jobs,
        # including detached `setsid` worker with missing original `pgid` + live `NO_MATCH` member in G_0!
        tok_b02_alive = 'S65N_VERIFY_B02_ALIVE'
        p_b02_a, st_b02_a = _launch_with_exit_sentinel(['/bin/sleep', '30'], td_p / 'b02a.log', td_p / 'b02a.exit.json', dict(os.environ), tok_b02_alive)
        tok_b02_done = 'S65N_VERIFY_B02_DONE'
        p_b02_d, st_b02_d = _launch_with_exit_sentinel(['/bin/true'], td_p / 'b02d.log', td_p / 'b02d.exit.json', dict(os.environ), tok_b02_done)
        p_b02_d.wait(timeout=5.0)
        b02d_real_fa = _read_exit_sentinel_finished_at(td_p / 'b02d.exit.json', tok_b02_done)
        assert b02d_real_fa is not None
        tok_b02_fail = 'S65N_VERIFY_B02_FAIL'
        p_b02_f, st_b02_f = _launch_with_exit_sentinel(['/bin/bash', '-c', 'exit 7'], td_p / 'b02f.log', td_p / 'b02f.exit.json', dict(os.environ), tok_b02_fail)
        p_b02_f.wait(timeout=5.0)
        # B02-R1 counterexample: wrapper in G_0 spawns NO_MATCH child A in G_0 and detached setsid worker B in G_1 that exits rc=0;
        # persisted state tracks detached B (`pid=B`, `pgid=None`)!
        tok_b02_det = 'S65N_VERIFY_B02_R1_DETACHED_NOPGID'
        ex_b02_det = td_p / 'b02_det.exit.json'
        p_b02_det, _ = _launch_with_exit_sentinel(
            [
                '/bin/bash', '-c',
                'env -u S65N_JOB_TOKEN /bin/sleep 30 </dev/null >/dev/null 2>&1 & A=$!; '
                'setsid /bin/sleep 0.2 </dev/null >/dev/null 2>&1 & B=$!; '
                'echo "$A $B" > ' + shlex.quote(str(td_p / 'b02_det.pids')) + '; exit 0',
            ],
            td_p / 'b02_det.log', ex_b02_det, dict(os.environ), tok_b02_det,
        )
        p_b02_det.wait(timeout=5.0)
        time.sleep(0.4)
        b02_det_a, b02_det_b = [int(x) for x in (td_p / 'b02_det.pids').read_text(encoding='utf-8').strip().split()]
        try:
            b02_jobs = [
                dict(id='B02_ALIVE', kind='train_wm', depends_on=[], codex_gate=None, exit_sentinel=str(td_p / 'b02a.exit.json'), expected_artifact=str(td_p / 'b02a.pt')),
                dict(id='B02_DONE', kind='ctrl', depends_on=[], codex_gate=None, exit_sentinel=str(td_p / 'b02d.exit.json'), expected_artifact=str(td_p / 'b02d.json')),
                dict(id='B02_FAIL', kind='ctrl', depends_on=[], codex_gate=None, exit_sentinel=str(td_p / 'b02f.exit.json'), expected_artifact=str(td_p / 'b02f.json')),
                dict(id='B02_UNCONF', kind='train_wm', depends_on=[], codex_gate=None, exit_sentinel=str(td_p / 'b02a.exit.json'), expected_artifact=str(td_p / 'b02u.pt')),
                dict(id='B02_ECC', kind='train_wm', depends_on=[], codex_gate=None, exit_sentinel=str(td_p / 'b02a.exit.json'), expected_artifact=str(td_p / 'b02e.pt')),
                dict(id='B02_DET_PGID_VIA_RECORD', kind='ctrl', depends_on=[], codex_gate=None, exit_sentinel=str(ex_b02_det), expected_artifact=str(td_p / 'b02det1.json')),
                dict(id='B02_DET_MISSING_ALL_PGID', kind='ctrl', depends_on=[], codex_gate=None, exit_sentinel=str(td_p / 'b02_det_nopg.exit.json'), expected_artifact=str(td_p / 'b02det2.json')),
            ]
            # Legacy sentinel without `pgid` and without `.pgid.json`
            (td_p / 'b02_det_nopg.exit.json').write_text(json.dumps(dict(rc=0, token=tok_b02_det)), encoding='utf-8')
            b02_by_id = {x['id']: x for x in b02_jobs}
            b02_state = {
                'B02_ALIVE': dict(status='FAILED', termination_unconfirmed=True, aborted_on_ecc=False, pid=int(p_b02_a.pid), pgid=int(p_b02_a.pid), proc_starttime=st_b02_a, min_launch_starttime=st_b02_a, proc_token=tok_b02_alive, gpu_index=1, gpu_uuid=u_good),
                'B02_DONE': dict(status='FAILED', termination_unconfirmed=True, aborted_on_ecc=False, pid=int(p_b02_d.pid), pgid=int(p_b02_d.pid), proc_starttime=st_b02_d, min_launch_starttime=st_b02_d, proc_token=tok_b02_done, gpu_index=5, gpu_uuid=u_other, finished_at='2026-12-30 00:00:00 +08'),
                'B02_FAIL': dict(status='FAILED', termination_unconfirmed=True, aborted_on_ecc=False, pid=int(p_b02_f.pid), pgid=int(p_b02_f.pid), proc_starttime=st_b02_f, min_launch_starttime=st_b02_f, proc_token=tok_b02_fail, gpu_index=5, gpu_uuid=u_other),
                'B02_UNCONF': dict(status='FAILED', termination_unconfirmed=True, aborted_on_ecc=False, pid=int(p_b02_a.pid), pgid=int(p_b02_a.pid), proc_starttime=None, min_launch_starttime=st_b02_a, proc_token=tok_b02_alive, gpu_index=3, gpu_uuid=u_good),
                'B02_ECC': dict(status='FAILED', termination_unconfirmed=True, aborted_on_ecc=True, pid=int(p_b02_a.pid), pgid=int(p_b02_a.pid), proc_starttime=st_b02_a, min_launch_starttime=st_b02_a, proc_token=tok_b02_alive, gpu_index=9, gpu_uuid=u_good),
                'B02_DET_PGID_VIA_RECORD': dict(status='FAILED', termination_unconfirmed=True, aborted_on_ecc=False, pid=b02_det_b, pgid=None, proc_starttime=st_b02_d, min_launch_starttime=st_b02_d, proc_token=tok_b02_det, gpu_index=5, gpu_uuid=u_other),
                'B02_DET_MISSING_ALL_PGID': dict(status='FAILED', termination_unconfirmed=True, aborted_on_ecc=False, pid=b02_det_b, pgid=None, proc_starttime=st_b02_d, min_launch_starttime=st_b02_d, proc_token=tok_b02_det, gpu_index=5, gpu_uuid=u_other),
            }
            b02_rec = _recover_unconfirmed_failed_jobs(
                b02_jobs, b02_state, {}, b02_by_id,
                artifact_validator=lambda _j, _m=None: True, gate_validator=lambda _g, _s: True,
            )
            assert b02_state['B02_ALIVE']['status'] == 'RUNNING' and b02_state['B02_ALIVE']['termination_unconfirmed'] is False
            assert b02_state['B02_DONE']['status'] == 'DONE' and b02_state['B02_DONE']['last_rc'] == 0 and b02_state['B02_DONE']['termination_unconfirmed'] is False
            assert b02_state['B02_DONE']['finished_at'] == b02d_real_fa and b02_state['B02_DONE']['finished_at'] != '2026-12-30 00:00:00 +08'
            assert b02_state['B02_FAIL']['status'] == 'FAILED' and b02_state['B02_FAIL']['last_rc'] == 7
            assert b02_state['B02_UNCONF']['status'] == 'FAILED' and b02_state['B02_UNCONF']['termination_unconfirmed'] is True
            assert b02_state['B02_ECC']['status'] == 'FAILED' and b02_state['B02_ECC']['termination_unconfirmed'] is True
            # Both B02-R1 cases MUST stay FAILED + termination_unconfirmed=True (NEVER falsely adopted as DONE!)
            assert b02_state['B02_DET_PGID_VIA_RECORD']['status'] == 'FAILED' and b02_state['B02_DET_PGID_VIA_RECORD']['termination_unconfirmed'] is True
            assert b02_state['B02_DET_MISSING_ALL_PGID']['status'] == 'FAILED' and b02_state['B02_DET_MISSING_ALL_PGID']['termination_unconfirmed'] is True
            assert b02_rec['restored_running'] == ['B02_ALIVE'] and b02_rec['adopted_done'] == ['B02_DONE']
        finally:
            try:
                os.kill(b02_det_a, signal.SIGKILL)
            except OSError:
                pass
            ok_b02_k, _ = _safe_terminate_verified_job(p_b02_a, p_b02_a.pid, p_b02_a.pid, st_b02_a, tok_b02_alive, wait_timeout_sec=10.0, scan_min_starttime=st_b02_a)
            assert ok_b02_k is True

    rep = dict(
        verified_at=time.strftime('%Y-%m-%d %H:%M:%S +08'),
        queue_source_sha256=_sha256_file(ROOT / 'whatif/stage65n_hist6_pwsb_ctrl/pipeline_queue_s65n.py'),
        report_source_sha256=_sha256_file(ROOT / 'whatif/stage65n_hist6_pwsb_ctrl/report_and_push_s65n.py'),
        pid_ownership_and_identity_unknown_verified=True,
        pgid_orphan_child_worker_detection_and_kill_verified=True,
        pgid_nomatch_member_alive_mixed_and_lone_returns_unconfirmed_verified=True,
        setsid_escaped_child_detection_and_kill_verified=True,
        proc_environ_unreadable_returns_unconfirmed_verified=True,
        lost_popen_restored_termination_verified=True,
        gpu_query_exception_injection_and_abort_verified=True,
        max_retries_and_quarantine_error_failure_verified=True,
        unconfirmed_termination_retains_tracking_verified=True,
        recursive_downstream_done_invalidation_verified=True,
        done_invalidated_reason_demotion_verified=True,
        token_bound_exit_sentinel_and_launching_race_recovery_verified=True,
        prelaunch_corrupt_and_fullstep_resume_quarantine_verified=True,
        strict_ecc_7int_checkpoint_and_bare_segment_verified=True,
        cryptographic_gate_tamper_and_report_sha_binding_verified=True,
        eval_wm_8dom_h1_h5_and_merger_e2e_seed_type_compat_verified=True,
        report_shared_8dom_validator_and_ecc_fault_verified=True,
        root_privsep_child_filter_and_train_gpu_isolation_verified=True,
        historical_scheduler_governance_receipt_and_unconfirmed_recovery_verified=True,
        all_checks_pass=True,
    )
    out_p = RES_S65N / 'verify_queue_s65n.json'
    _atomic_write_json(out_p, rep)
    print(f'[VERIFY-QUEUE-S65N] ALL 21 FAULT-INJECTION & COMPAT SCENARIOS PASS -> {out_p}', flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'status', 'verify-queue'])
    ap.add_argument('--seed', type=int, default=6501)
    ap.add_argument('--poll-sec', type=int, default=15)
    args = ap.parse_args()
    if args.cmd == 'run':
        run_queue_loop(seed=args.seed, poll_sec=args.poll_sec)
    elif args.cmd == 'status':
        jobs = _build_jobs_s65n(seed=args.seed)
        state = json.loads(STATE_PATH_S65N.read_text(encoding='utf-8')) if STATE_PATH_S65N.exists() else {}
        gpus = query_all_gpus_s65l()
        gates = _load_codex_gates()
        _write_manifest_and_progress(jobs, state, gpus, gates, None)
        print(f'Updated {MANIFEST_PATH_S65N} and {PROGRESS_MD_PATH_S65N}')
    elif args.cmd == 'verify-queue':
        verify_queue_s65n()


if __name__ == '__main__':
    main()
